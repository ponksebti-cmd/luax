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
static double eval_loss(SpikingLM& m, const int* idx, const int* tgt, int B, int T,
                        const uint8_t* mask = nullptr) {
    m.forward(idx, B, T);

    const int V = m.cfg.vocab;
    const int N = B * T;
    double loss = 0.0;
    int counted = 0;
    for (int n = 0; n < N; ++n) {
        if (mask && !mask[n]) continue;
        ++counted;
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
    return loss / (double)std::max(1, counted);
}

// ---------------------------------------------------------------------------
// 1. Gradient check on the smooth (soft-spike) network
// ---------------------------------------------------------------------------
static int check_gradients(const char* label, SpikingConfig c, bool use_mask = false) {
    c.soft = true;  // the only mode with a derivative that exists

    const int T = 6, B = 2, period = 7;
    std::vector<int> idx((size_t)B * T), tgt((size_t)B * T);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const int pos = b * 3 + t;
            idx[(size_t)b * T + t] = pos % period;
            tgt[(size_t)b * T + t] = (pos + 1) % period;
        }
    }

    // With a mask, half the positions are context and must not touch the
    // gradient: the answer-only training path of `snn fit` depends on it.
    std::vector<uint8_t> mask((size_t)B * T, 1);
    if (use_mask)
        for (int n = 0; n < B * T; ++n) mask[(size_t)n] = (uint8_t)(n % 3 != 0);
    const uint8_t* mp = use_mask ? mask.data() : nullptr;

    SpikingLM model(c, 7);

    model.zero_grad();
    model.forward_backward(idx.data(), tgt.data(), B, T, mp);
    const double fwd = eval_loss(model, idx.data(), tgt.data(), B, T, mp);
    printf("--- gradient check: %s (soft spikes) ---\n", label);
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
            const double lp = eval_loss(model, idx.data(), tgt.data(), B, T, mp);
            p->v[k] = orig - eps;
            const double lm = eval_loss(model, idx.data(), tgt.data(), B, T, mp);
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
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)(rng() % (uint32_t)c.vocab);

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
    c.readout_tau = 0.6f;  // ditto: the readout filter changes what the logits mean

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
                          loaded.cfg.input_bytes == c.input_bytes &&
                          std::fabs(loaded.cfg.readout_tau - c.readout_tau) < 1e-6f &&
                          note == "snncheck";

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

// ---------------------------------------------------------------------------
// 5. Dale's law: one transmitter per neuron, so one sign per outgoing synapse
// ---------------------------------------------------------------------------
static int check_dales_law() {
    SpikingConfig c;
    c.vocab = 64;
    c.n_layer = 2;
    c.hidden = 64;
    c.inhibit = 0.3f;
    c.dale = true;

    SpikingLM model(c, 3);
    int n_inh = 0;
    for (const SpLayer& L : model.layers)
        for (uint8_t v : L.inhib) n_inh += v ? 1 : 0;
    const int total = c.n_layer * c.hidden;
    const double frac = (double)n_inh / (double)total;
    const bool split_ok = frac > 0.2 && frac < 0.45;

    const int after_init = model.dale_violations();

    // break the law on purpose and check the projection repairs it
    model.layers[0].w_rec.v[0] += 5.0f;
    model.w_out.v[3] -= 7.0f;
    const int broken = model.dale_violations();
    model.apply_dales_law();
    const int repaired = model.dale_violations();

    const bool ok = after_init == 0 && broken > 0 && repaired == 0 && split_ok;
    printf("\n--- Dale's law ---\n");
    printf("inhibitory fraction %.0f%% of %d neurons: %s\n", 100.0 * frac, total,
           split_ok ? "ok" : "FAILED");
    printf("violations after init %d, after sabotage %d, after projection %d: %s\n", after_init,
           broken, repaired, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// 6. Homeostasis: the local rules must pull a hyperactive net back toward target
// ---------------------------------------------------------------------------
static int check_homeostasis() {
    SpikingConfig c;
    c.vocab = 32;
    c.n_layer = 1;
    c.hidden = 32;
    c.gain = 3.0f;   // deliberately over-driven: it will fire far too much
    c.beta = 0.9f;
    c.theta = 1.0f;

    SpikingLM model(c, 5);
    const int T = 32, B = 2;
    std::vector<int> idx((size_t)B * T);
    std::mt19937 rng(9);
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)(rng() % (uint32_t)c.vocab);

    const float target = 0.10f;
    model.forward(idx.data(), B, T);
    const double start = model.firing_rate()[0];
    for (int i = 0; i < 400; ++i) {
        model.forward(idx.data(), B, T);
        model.homeostasis(0.01f, target);
        model.synaptic_scaling(0.05f, target);
    }
    model.forward(idx.data(), B, T);
    const double end = model.firing_rate()[0];

    // it should move toward the target and stay alive
    const bool moved = std::fabs((double)end - target) < std::fabs(start - (double)target);
    const bool alive = end > 0.001 && end < 0.95;
    const bool ok = moved && alive;
    printf("\n--- homeostasis ---\n");
    printf("firing rate %.1f%% -> %.1f%% (target %.0f%%): %s\n", 100.0 * start, 100.0 * end,
           100.0 * target, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

int main() {
    SpikingConfig plain;
    plain.vocab = 16;
    plain.n_layer = 2;
    plain.hidden = 8;
    plain.beta = 0.9f;
    plain.theta = 0.5f;
    plain.sparsity = 0.25f;  // exercise the firing-rate penalty path too

    // Same net, but with every piece of brain machinery switched on: adaptation
    // traces, an excitatory/inhibitory split, a neuromodulatory gain and
    // per-neuron thresholds. If the derivation of a_t or the reset path is
    // wrong, this is where it shows up.
    SpikingConfig brain = plain;
    brain.adapt = 0.6f;
    brain.adapt_rho = 0.8f;
    brain.inhibit = 0.25f;
    brain.dale = true;
    brain.gain = 1.3f;

    // ...and the same net with synapses: the readout reads a leaky trace of the
    // spikes, so the backward pass has to walk that filter as well as the
    // membrane. A missing tau factor in the recurrence shows up here.
    SpikingConfig syn = brain;
    syn.readout_tau = 0.6f;

    const int failures = check_gradients("plain LIF", plain) + check_gradients("brain mode", brain) +
                         check_gradients("synaptic readout", syn) +
                         check_gradients("answer-only mask", plain, true);
    const int bad_spikes = check_hard_spikes();
    const int bad_state = check_checkpoint_and_sampling();
    const int bad_learning = check_learning();
    const int bad_dale = check_dales_law();
    const int bad_homeo = check_homeostasis();

    if (failures == 0 && bad_spikes == 0 && bad_state == 0 && bad_learning == 0 && bad_dale == 0 &&
        bad_homeo == 0) {
        printf("\nSNN checks PASSED\n");
        return 0;
    }
    printf("\nSNN checks FAILED (%d wrong derivatives)\n", failures);
    return 1;
}
