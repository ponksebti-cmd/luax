// luax — numeric checks for the spiking language model.
//
//   make test
//
// Three things are checked:
//
//   1. BPTT correctness. Hard spikes are step functions: differentiable
//      nowhere, so a finite-difference gradient check on the trained network
//      would be meaningless. The same code path in `soft` mode replaces Θ with
//      the smooth σ whose derivative is exactly the surrogate λ used in hard
//      mode, so the analytic gradient must match a numeric one there. This
//      validates the unrolled reset/leak/recurrent backward pass.
//   2. Hard mode really is spiking: every state value is 0 or 1, and the
//      network is neither silent (0%) nor saturated (100%).
//   3. Checkpoints and sampling behave (round trip, state carried forward).
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "spiking.hpp"
#include "tensor.hpp"  // adam_step, clip_grad_norm

using namespace luax;

// The full training objective in double: cross entropy plus the firing-rate
// penalty (when configured), so the probe differentiates what backward does.
static double eval_loss(SpikingLM& m, const int* idx, const int* tgt, int B, int T) {
    m.forward(idx, B, T);

    const int V = m.cfg.vocab;
    const int N = B * T;
    double loss = 0.0;
    for (int n = 0; n < N; ++n) {
        const float* lg = m.cache.logits.data() + (size_t)n * V;
        double mx = -1e30;
        for (int v = 0; v < V; ++v) mx = std::max(mx, (double)lg[v]);
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
        loss += (mx + std::log(sum)) - (double)lg[tgt[n]];
    }
    if (m.cfg.sparsity > 0.0f) {
        double rate = 0.0;
        for (int l = 0; l < m.cfg.n_layer; ++l)
            for (float x : m.cache.s[l]) rate += x;
        rate /= (double)m.cfg.n_layer * (double)N * (double)m.cfg.hidden;
        loss += (double)m.cfg.sparsity * rate * (double)N;
    }
    return loss / (double)N;
}

// ---------------------------------------------------------------------------
// 1. Gradient check on the smooth (soft-spike) network
// ---------------------------------------------------------------------------
static int check_gradients() {
    SpikingConfig c;
    c.vocab = 16;
    c.n_layer = 2;
    c.hidden = 8;
    c.beta = 0.9f;
    c.theta = 0.5f;
    c.soft = true;  // the only mode with a derivative that exists
    c.sparsity = 0.25f;  // exercise the firing-rate penalty path too

    const int T = 6, B = 2, period = 7;
    std::vector<int> idx((size_t)B * T), tgt((size_t)B * T);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const int pos = b * 3 + t;
            idx[(size_t)b * T + t] = pos % period;
            tgt[(size_t)b * T + t] = (pos + 1) % period;
        }
    }

    SpikingLM model(c, 7);

    model.zero_grad();
    model.forward_backward(idx.data(), tgt.data(), B, T);
    const double fwd = eval_loss(model, idx.data(), tgt.data(), B, T);
    printf("--- gradient check (soft spikes) ---\n");
    printf("loss = %.4f (ln vocab = %.4f), params = %zu\n\n", fwd, std::log((double)c.vocab),
           model.num_params());

    std::vector<Param*> ps = model.params();
    std::vector<std::vector<float>> analytic(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) analytic[i] = ps[i]->g;

    const float eps = 3e-3f;
    int checks = 0, failures = 0;
    double worst = 0.0;
    std::string worst_name;

    printf("%-8s %7s %13s %13s %10s  %s\n", "param", "checks", "analytic", "numeric", "worst rel",
           "verdict");
    for (size_t pi = 0; pi < ps.size(); ++pi) {
        Param* p = ps[pi];
        const int n = p->size();
        int local = 0, local_fail = 0;
        double local_worst = 0.0;
        float first_ana = 0.0f, first_num = 0.0f;

        for (int k = 0; k < n; ++k) {
            const float orig = p->v[k];
            p->v[k] = orig + eps;
            const double lp = eval_loss(model, idx.data(), tgt.data(), B, T);
            p->v[k] = orig - eps;
            const double lm = eval_loss(model, idx.data(), tgt.data(), B, T);
            p->v[k] = orig;

            const float numeric = (float)((lp - lm) / (2.0 * (double)eps));
            const float ana = analytic[pi][k];
            const float scale = std::max(std::fabs(numeric), std::fabs(ana));
            const float err = std::fabs(numeric - ana);
            if (!(err <= 2e-3f + 0.05f * scale)) {
                ++local_fail;
                ++failures;
            }

            if (local == 0) {
                first_ana = ana;
                first_num = numeric;
            }
            const double rel = (double)err / (double)std::max(1e-6f, scale);
            local_worst = std::max(local_worst, rel);
            ++local;
        }

        checks += local;
        worst = std::max(worst, local_worst);
        if (local_fail) worst_name = p->name;
        printf("%-8s %7d %13.6f %13.6f %9.2f%%  %s\n", p->name.c_str(), local, first_ana, first_num,
               100.0 * local_worst, local_fail == 0 ? "ok" : "MISMATCH");
    }

    // Small gradients (the firing-rate penalty keeps them near 1e-3) carry a
    // larger *relative* probe error than large ones, so the pass/fail decision
    // above uses an absolute-plus-relative tolerance; the percentage printed is
    // the worst relative error seen and is informational.
    if (worst_name.empty())
        printf("\n%d of %d partial derivatives agree (worst relative error %.2f%%)\n", checks,
               checks, 100.0 * worst);
    else
        printf("\n%d of %d partial derivatives agree (worst offender: %s)\n",
               checks - failures, checks, worst_name.c_str());
    return failures;
}

// ---------------------------------------------------------------------------
// 2. Hard spikes: binary states, non-degenerate firing rate
// ---------------------------------------------------------------------------
static int check_hard_spikes() {
    SpikingConfig c;
    c.vocab = 256;
    c.n_layer = 2;
    c.hidden = 64;
    c.beta = 0.9f;
    c.theta = 1.0f;
    c.soft = false;

    SpikingLM model(c, 11);

    const int T = 24, B = 4;
    std::vector<int> idx((size_t)B * T);
    std::mt19937 rng(3);
    // ASCII-ish text so the input distribution resembles the real corpus.
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)(rng() % 26) + 'a';

    model.forward(idx.data(), B, T);
    const std::vector<float> rate = model.firing_rate();

    int non_binary = 0;
    for (int l = 0; l < c.n_layer; ++l)
        for (float x : model.cache.s[l])
            if (x != 0.0f && x != 1.0f) ++non_binary;

    bool ok = non_binary == 0 && (int)rate.size() == c.n_layer;
    printf("\n--- hard spikes ---\n");
    for (int l = 0; l < c.n_layer; ++l) {
        printf("layer %d firing rate %.1f%%\n", l, 100.0f * rate[l]);
        if (!(rate[l] > 0.0f && rate[l] < 1.0f)) ok = false;
    }
    printf("binary states: %d non-binary values  %s\n", non_binary, non_binary == 0 ? "ok" : "FAILED");
    printf("firing rate in (0,1): %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// 3. Checkpoint round trip and sampling
// ---------------------------------------------------------------------------
static int check_checkpoint_and_sampling() {
    SpikingConfig c;
    c.vocab = 256;
    c.n_layer = 2;
    c.hidden = 32;
    c.theta = 1.0f;
    c.beta = 0.85f;
    c.slope = 4.0f;        // non-default dynamics must survive the round trip
    c.input_bytes = 2;

    SpikingLM model(c, 5);
    const int T = 8, B = 2;
    std::vector<int> idx((size_t)B * T, 'a');
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)('a' + (i * 7) % 26);
    model.forward(idx.data(), B, T);
    const std::vector<float> before = model.cache.logits;

    const std::string path = "/tmp/snncheck_luax.bin";
    const bool saved = model.save(path, "snncheck");

    SpikingLM loaded;
    std::string note;
    const bool ok_load = loaded.load(path, &note);
    const bool same_cfg = loaded.cfg.hidden == c.hidden && loaded.cfg.n_layer == c.n_layer &&
                          loaded.cfg.vocab == c.vocab && std::fabs(loaded.cfg.beta - c.beta) < 1e-6f &&
                          std::fabs(loaded.cfg.theta - c.theta) < 1e-6f &&
                          std::fabs(loaded.cfg.slope - c.slope) < 1e-6f &&
                          loaded.cfg.input_bytes == c.input_bytes && note == "snncheck";

    loaded.forward(idx.data(), B, T);
    const bool same_logits = loaded.cache.logits == before;

    std::mt19937 rng(1);
    const std::vector<int> greedy = model.generate({(int)'t'}, 12, 0.0f, 0, rng);
    const bool sampled = greedy.size() == 13 && greedy[0] == (int)'t';
    std::remove(path.c_str());

    const bool ok = saved && ok_load && same_cfg && same_logits && sampled;
    printf("\n--- checkpoint and sampling ---\n");
    printf("save/load: %s\n", (saved && ok_load) ? "ok" : "FAILED");
    printf("config restored: %s\n", same_cfg ? "ok" : "FAILED");
    printf("logits identical after reload: %s\n", same_logits ? "ok" : "FAILED");
    printf("sampling (13 bytes, prompt kept): %s\n", sampled ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// 4. Can it actually learn? A 26-way "copy the byte you were just shown" task
//    is solvable in a few hundred steps; if this stalls, BPTT is broken even
//    though the gradient check passes.
// ---------------------------------------------------------------------------
static int check_learning() {
    SpikingConfig c;
    c.vocab = 256;
    c.n_layer = 2;
    c.hidden = 128;
    c.theta = 1.0f;
    c.beta = 0.9f;
    c.sparsity = 0.05f;

    SpikingLM model(c, 1);
    const int T = 32, B = 4;
    std::vector<int> idx((size_t)B * T), tgt((size_t)B * T);
    std::mt19937 rng(7);
    for (size_t i = 0; i < idx.size(); ++i) {
        idx[i] = (int)(rng() % 26) + 'a';
        tgt[i] = idx[i];  // identity mapping
    }

    std::vector<Param*> ps = model.params();
    float loss = 0.0f;
    for (int step = 0; step < 150; ++step) {
        const float lr = 2e-3f * std::min(1.0f, (float)(step + 1) / 30.0f);
        model.zero_grad();
        loss = model.forward_backward(idx.data(), tgt.data(), B, T);
        clip_grad_norm(ps, 1.0f);
        adam_step(ps, lr, step + 1, 0.9f, 0.999f, 1e-8f, 0.0f);
    }
    const double bits = loss / 0.6931472;
    const bool ok = bits < 0.5;
    printf("\n--- learning (copy task, 150 steps) ---\n");
    printf("train loss %.4f nats = %.2f bits/byte (ln 26 = %.2f)  %s\n", loss, bits,
           std::log(26.0), ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

int main() {
    const int failures = check_gradients();
    const int bad_spikes = check_hard_spikes();
    const int bad_state = check_checkpoint_and_sampling();
    const int bad_learning = check_learning();

    if (failures == 0 && bad_spikes == 0 && bad_state == 0 && bad_learning == 0) {
        printf("\nSNN checks PASSED\n");
        return 0;
    }
    printf("\nSNN checks FAILED (%d wrong derivatives)\n", failures);
    return 1;
}
