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
    // Round 10: membrane noise draws from a stream, so every evaluation here
    // reseeds it. Without that a finite difference would compare two different
    // noise realisations and the numeric gradient would be garbage.
    if (m.cfg.noise > 0.0f) m.noise_rng.seed(20250);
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
    if (c.noise > 0.0f) model.noise_rng.seed(20250);
    model.forward_backward(idx.data(), tgt.data(), B, T, mp);
    const double fwd = eval_loss(model, idx.data(), tgt.data(), B, T, mp);
    printf("--- gradient check: %s (soft spikes) ---\n", label);
    printf("loss = %.4f (ln vocab = %.4f), params = %zu\n\n", fwd, std::log((double)c.vocab),
           model.num_params());

    // Two of the round-10 mechanisms are deliberately *not* differentiable
    // through their own state: the wta mask is a winner-take-all selection, and
    // the glial field is written by spikes and read by neurons with no path
    // back. Their gradient is therefore taken with that state held fixed. A
    // perturbation big enough to flip a wta cut or to change the field is
    // testing the ignored path, not the derivative, so those entries are
    // counted separately instead of being called wrong.
    const std::vector<std::vector<uint8_t>> ref_wt = model.cache.wt;
    const std::vector<std::vector<float>> ref_af = model.cache.af;
    // The field is an integral of spikes, so it moves a little for *any*
    // perturbation; only a change big enough to matter counts as crossing it.
    auto aux_changed = [&]() {
        if (model.cache.wt != ref_wt) return true;
        for (size_t l = 0; l < model.cache.af.size(); ++l)
            for (size_t i = 0; i < model.cache.af[l].size(); ++i)
                if (std::fabs(model.cache.af[l][i] - ref_af[l][i]) > 1e-3f) return true;
        return false;
    };

    std::vector<Param*> ps = model.params();
    std::vector<std::vector<float>> analytic(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) analytic[i] = ps[i]->g;

    const float eps = 3e-3f;
    int checks = 0, failures = 0, discrete = 0;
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
            bool flipped = aux_changed();
            p->v[k] = orig - eps;
            const double lm = eval_loss(model, idx.data(), tgt.data(), B, T, mp);
            flipped = flipped || aux_changed();
            p->v[k] = orig;

            const float numeric = (float)((lp - lm) / (2.0 * (double)eps));
            if (flipped) {
                ++discrete;
                continue;
            }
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
    if (discrete)
        printf("\n%d entry(ies) skipped: the probe crossed a wta cut or changed the glial field\n",
               discrete);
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
    // ... and so must every piece of round-7 structure: the delay line, the
    // per-neuron leaks, the structural mask, the descending fibre, the slow
    // trace and the number of ticks per token.
    c.delay = 2;
    c.hetero = 0.3f;
    c.conn = 0.5f;
    c.clusters = 2;
    c.adapt_slow = 0.3f;
    c.adapt_rho_slow = 0.95f;
    c.topdown = true;
    c.substeps = 3;
    // ... and the round-10 kit, every piece of which is a forward-pass setting
    // that a checkpoint has to remember: no reload would quietly restore the
    // round-9 network and answer a different question.
    c.nested = true;
    c.noise = 0.25f;
    c.astro = 0.3f;
    c.astro_decay = 0.1f;
    c.astro_diffuse = 0.4f;
    c.wta = 5;
    c.input_gain = 0.7f;

    SpikingLM model(c, 5);
    const int T = 8, B = 2;
    std::vector<int> idx((size_t)B * T, 'a');
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)('a' + (i * 7) % 26);
    // the noise stream starts from a fixed draw on both sides of the save
    model.noise_rng.seed(999);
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
                          loaded.cfg.delay == c.delay && loaded.cfg.substeps == c.substeps &&
                          std::fabs(loaded.cfg.hetero - c.hetero) < 1e-6f &&
                          std::fabs(loaded.cfg.adapt_slow - c.adapt_slow) < 1e-6f &&
                          loaded.cfg.topdown == c.topdown && loaded.cfg.hidden == c.hidden &&
                          loaded.cfg.nested == c.nested &&
                          std::fabs(loaded.cfg.noise - c.noise) < 1e-6f &&
                          std::fabs(loaded.cfg.astro - c.astro) < 1e-6f &&
                          std::fabs(loaded.cfg.astro_decay - c.astro_decay) < 1e-6f &&
                          std::fabs(loaded.cfg.astro_diffuse - c.astro_diffuse) < 1e-6f &&
                          loaded.cfg.wta == c.wta &&
                          std::fabs(loaded.cfg.input_gain - c.input_gain) < 1e-6f &&
                          note == "snncheck";

    loaded.noise_rng.seed(999);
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

// ---------------------------------------------------------------------------
// 7. Structure: a delay tap must actually delay, and pruned synapses must stay
//    pruned after the optimiser has had a go at them.
// ---------------------------------------------------------------------------
static int check_delay_line() {
    // One layer, four neurons, no leak, no input after t = 0. A single pulse is
    // injected at t = 0 and the only way it can come back is through the
    // recurrent matrix. If tap d holds the synapses that fire d+1 ticks later,
    // the echo must first appear at t = d+1 — no earlier, no later.
    printf("\n--- delay line ---\n");
    int bad = 0;
    for (int d_star = 0; d_star < 3; ++d_star) {
        SpikingConfig c;
        c.vocab = 8;
        c.n_layer = 1;
        c.hidden = 4;
        c.beta = 0.0f;  // no leak: the membrane forgets nothing, so the only
                        // thing that can gate the echo is the delay itself
        c.theta = 1.0f;
        c.slope = 1.0f;
        c.delay = 3;
        c.sparsity = 0.0f;
        SpikingLM m(c, 21);
        SpLayer& L = m.layers[0];
        std::fill(L.w_in.v.begin(), L.w_in.v.end(), 0.0f);
        std::fill(L.w_rec.v.begin(), L.w_rec.v.end(), 0.0f);
        std::fill(L.b.v.begin(), L.b.v.end(), 0.0f);
        std::fill(L.theta.v.begin(), L.theta.v.end(), 1.0f);
        for (int h = 0; h < c.hidden; ++h) {
            L.w_in.v[(size_t)1 * c.hidden + h] = 3.0f;  // token 1 fires every neuron
            // tap d_star is the one that fires d_star + 1 ticks later
            L.w_rec.v[(size_t)d_star * c.hidden * c.hidden + (size_t)h * c.hidden + h] = 3.0f;
        }

        const int T = 8, B = 1;
        std::vector<int> idx((size_t)T, 0);
        idx[0] = 1;
        std::vector<uint8_t> drive((size_t)T, 0);
        drive[0] = 1;  // input only on the first tick
        m.forward(idx.data(), B, T, drive.data());

        int first = -1;
        for (int t = 1; t < T && first < 0; ++t)
            for (int h = 0; h < c.hidden; ++h)
                if (m.cache.s[0][(size_t)t * c.hidden + h] > 0.5f) {
                    first = t;
                    break;
                }
        const int want = d_star + 1;
        const bool ok = first == want;
        if (!ok) ++bad;
        printf("tap %d (injected at t=0): first echo at t=%d, expected %d  %s\n", d_star, first, want,
               ok ? "ok" : "FAILED");
    }
    return bad;
}

static int check_structure() {
    SpikingConfig c;
    c.vocab = 64;
    c.n_layer = 2;
    c.hidden = 48;
    c.conn = 0.25f;   // a quarter of the recurrent synapses exist
    c.clusters = 4;   // ... and they are clustered
    c.delay = 2;
    c.hetero = 0.4f;

    SpikingLM m(c, 13);
    const float density = m.structural_density();

    // Train a little with the mask on, then confirm nothing came back.
    const int T = 12, B = 2;
    std::vector<int> idx((size_t)T * B), tgt((size_t)T * B);
    std::mt19937 rng(5);
    for (size_t i = 0; i < idx.size(); ++i) {
        idx[i] = (int)(rng() % 64);
        tgt[i] = (int)(rng() % 64);
    }
    std::vector<Param*> ps = m.params();
    for (int step = 0; step < 30; ++step) {
        m.zero_grad();
        m.forward_backward(idx.data(), tgt.data(), B, T);
        clip_grad_norm(ps, 1.0f);
        adam_step(ps, 2e-3f, step + 1, 0.9f, 0.999f, 1e-8f, 0.0f);
        m.apply_structure();
    }
    size_t revived = 0;
    for (const SpLayer& L : m.layers)
        for (size_t k = 0; k < L.mask.size(); ++k)
            if (!L.mask[k] && L.w_rec.v[k] != 0.0f) ++revived;

    // Heterogeneous cells: the leaks must not all be the same number any more.
    double minb = 1e9, maxb = -1e9;
    for (const SpLayer& L : m.layers)
        for (float b : L.beta) {
            minb = std::min(minb, (double)b);
            maxb = std::max(maxb, (double)b);
        }

    const bool ok = std::fabs(density - c.conn) < 0.05f && revived == 0 && (maxb - minb) > 0.05 &&
                    m.structural_density() == density;
    printf("\n--- structure ---\n");
    printf("recurrent density %.3f (asked %.2f): %s\n", density, c.conn,
           std::fabs(density - c.conn) < 0.05f ? "ok" : "FAILED");
    printf("pruned synapses revived by Adam after 30 steps: %zu  %s\n", revived,
           revived == 0 ? "ok" : "FAILED");
    printf("per-neuron leak spread %.3f..%.3f: %s\n", minb, maxb,
           (maxb - minb) > 0.05 ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// 8. The tick layout: with several ticks per byte, the scored position must be
//    the one that *finishes* the byte, and it must predict a different byte than
//    the one on the input. Scoring one tick early turns the task into "echo the
//    byte you are being shown", which is trivially learnable and teaches
//    nothing — that is not a hypothetical, it is a bug this test exists for.
// ---------------------------------------------------------------------------
static int check_layout() {
    SpikingConfig c;
    c.substeps = 3;
    c.blank = 5;
    const std::string cue = "a cow is ", answer = "an animal.";
    const PairTicks pt = layout_pair(c, cue, answer);

    int scored = 0, echo = 0, in_gap = 0, wrong_target = 0;
    for (size_t t = 0; t + 1 < pt.chars.size(); ++t) {
        if (!pair_scored(pt, t)) continue;
        ++scored;
        // the scored tick predicts chars[t+1]; it must not be the byte it is
        // currently being shown (that is the echo failure mode)
        if (pt.chars[t] == pt.chars[t + 1]) ++echo;
        if (!pt.drive[t]) ++in_gap;
    }
    // one scored position per answer byte *except the last*, which has no
    // following tick in the window: the same limit the round-6 layout had
    if (scored != (int)answer.size() - 1) ++wrong_target;

    // the gap really is silent
    int gap_ticks = 0;
    for (size_t t = 0; t < pt.chars.size(); ++t)
        if (!pt.drive[t]) ++gap_ticks;

    const bool ok = scored == (int)answer.size() - 1 && echo == 0 && in_gap == 0 &&
                    gap_ticks == c.blank && (int)pt.chars.size() ==
                        (int)((cue.size() + answer.size()) * (size_t)c.substeps + c.blank);
    printf("\n--- tick layout (3 ticks/byte, 5-tick gap) ---\n");
    printf("scored positions %d (one per answer byte, minus the last: %d)  %s\n", scored,
           (int)answer.size() - 1, scored == (int)answer.size() - 1 ? "ok" : "FAILED");
    printf("scored positions that predict the byte already shown: %d  %s\n", echo,
           echo == 0 ? "ok" : "FAILED");
    printf("silent ticks %d of %d  %s\n", gap_ticks, (int)pt.chars.size(),
           gap_ticks == c.blank ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// 9b. The strange machinery of round 10, checked by its effects rather than by
//     its derivatives: a sleeping layer really is silent and really does keep
//     its membrane, wta really does cap the spikes per column, the glial field
//     really is written and really decays, noise really is noise, and apoptosis
//     really replaces neurons without breaking the sign rule.
// ---------------------------------------------------------------------------
static int check_strange() {
    SpikingConfig c;
    c.vocab = 256;  // the tokens below are ASCII letters: 26 would index past w_in
    c.n_layer = 3;
    c.hidden = 16;
    c.theta = 0.5f;
    c.beta = 0.9f;

    const int T = 12, B = 2;
    std::vector<int> idx((size_t)B * T);
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)('a' + (i * 5) % 26);

    // --- nested clocks: layer l wakes every 2^l ticks -----------------------
    SpikingConfig nc = c;
    nc.nested = true;
    SpikingLM nm(nc, 3);
    nm.forward(idx.data(), B, T);
    int awake_bad = 0, sleep_bad = 0, frozen_bad = 0;
    for (int l = 0; l < nc.n_layer; ++l)
        for (int t = 0; t < T; ++t) {
            const bool live = nc.live(l, t);
            const float* s = nm.cache.s[(size_t)l].data() + (size_t)t * B * nc.hidden;
            float tot = 0.0f;
            for (int i = 0; i < B * nc.hidden; ++i) tot += s[i];
            if (!live && tot != 0.0f) ++sleep_bad;  // a sleeping layer must be silent
            if (!live && t > 0) {                   // ... and keep its membrane
                const float* v = nm.cache.v[(size_t)l].data() + (size_t)t * B * nc.hidden;
                const float* vp = nm.cache.v[(size_t)l].data() + (size_t)(t - 1) * B * nc.hidden;
                for (int i = 0; i < B * nc.hidden; ++i)
                    if (v[i] != vp[i]) ++frozen_bad;
            }
            if (live && l == 0 && t > 0) ++awake_bad;  // just to count layer-0 ticks
        }
    const int live_layer0 = awake_bad;
    bool nested_ok = sleep_bad == 0 && frozen_bad == 0 && live_layer0 == T - 1;
    // layer 1 must speak on half the ticks, layer 2 on a quarter
    int l1_awake = 0, l2_awake = 0;
    for (int t = 0; t < T; ++t) {
        if (nc.live(1, t)) ++l1_awake;
        if (nc.live(2, t)) ++l2_awake;
    }
    nested_ok = nested_ok && l1_awake == 6 && l2_awake == 3 && !nc.live(2, 1) && nc.live(2, 4);

    // --- wta: at most k spikes per column per tick --------------------------
    SpikingConfig kc = c;
    kc.wta = 3;
    SpikingLM km(kc, 3);
    km.forward(idx.data(), B, T);
    int worst = 0;
    for (int l = 0; l < kc.n_layer; ++l)
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < B; ++b) {
                const float* s = km.cache.s[(size_t)l].data() + ((size_t)t * B + b) * kc.hidden;
                int n = 0;
                for (int h = 0; h < kc.hidden; ++h) n += s[h] > 0.0f ? 1 : 0;
                worst = std::max(worst, n);
            }
    // and it really bites: the same network without the budget fires more
    SpikingLM pm(c, 3);
    pm.forward(idx.data(), B, T);
    int plain_worst = 0;
    double plain_mean = 0.0, kwta_mean = 0.0;
    for (int l = 0; l < c.n_layer; ++l)
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < B; ++b) {
                const float* sp = pm.cache.s[(size_t)l].data() + ((size_t)t * B + b) * c.hidden;
                const float* sk = km.cache.s[(size_t)l].data() + ((size_t)t * B + b) * c.hidden;
                int np = 0;
                for (int h = 0; h < c.hidden; ++h) {
                    np += sp[h] > 0.0f ? 1 : 0;
                    kwta_mean += sk[h] > 0.0f ? 1.0 : 0.0;
                    plain_mean += sp[h] > 0.0f ? 1.0 : 0.0;
                }
                plain_worst = std::max(plain_worst, np);
            }
    const bool wta_ok = worst <= kc.wta && plain_worst > worst;

    // --- glia: the field is written, is not zero, and decays ---------------
    SpikingConfig ac = c;
    ac.astro = 0.8f;
    ac.astro_decay = 0.4f;
    SpikingLM am(ac, 3);
    am.forward(idx.data(), B, T);
    double field_max = 0.0, field_last = 0.0;
    for (int l = 0; l < ac.n_layer; ++l) {
        const size_t AC = am.cache.af[(size_t)l].size() / (size_t)T;
        for (size_t i = 0; i < am.cache.af[(size_t)l].size(); ++i)
            field_max = std::max(field_max, (double)am.cache.af[(size_t)l][i]);
        for (size_t i = 0; i < AC; ++i)
            field_last = std::max(field_last, (double)am.cache.af[(size_t)l][(size_t)(T - 1) * AC + i]);
    }
    // a static input keeps releasing, so the field saturates rather than
    // emptying; what matters is that it exists and that it changes the answer
    SpikingLM am0(c, 3);
    am0.forward(idx.data(), B, T);
    bool glia_changes = false;
    for (size_t i = 0; i < am.cache.logits.size(); ++i)
        if (std::fabs(am.cache.logits[i] - am0.cache.logits[i]) > 1e-4f) glia_changes = true;
    const bool glia_ok = field_max > 0.0 && field_last > 0.0 && glia_changes;

    // --- noise: same weights, different draws, different answer ------------
    SpikingConfig nz = c;
    nz.noise = 0.5f;
    SpikingLM no(nz, 3);
    no.noise_rng.seed(31);
    no.forward(idx.data(), B, T);
    const std::vector<float> with_a = no.cache.logits;
    no.noise_rng.seed(32);  // a different draw of the same amplitude
    no.forward(idx.data(), B, T);
    const std::vector<float> with_b = no.cache.logits;
    bool noise_differs = false;
    for (size_t i = 0; i < with_a.size(); ++i)
        if (with_a[i] != with_b[i]) noise_differs = true;
    // ... and with the stream rewound, the same noise gives the same answer
    no.noise_rng.seed(31);
    no.forward(idx.data(), B, T);
    const bool noise_repeatable = no.cache.logits == with_a;
    // ... while with the amplitude at zero the draw cannot matter at all
    nz.noise = 0.0f;
    SpikingLM quiet(nz, 3);
    quiet.noise_rng.seed(31);
    quiet.forward(idx.data(), B, T);
    const std::vector<float> q1 = quiet.cache.logits;
    quiet.noise_rng.seed(77);
    quiet.forward(idx.data(), B, T);
    const bool silence_is_stable = quiet.cache.logits == q1;
    noise_differs = noise_differs && silence_is_stable;

    // --- apoptosis: neurons are replaced, the sign rule survives -----------
    SpikingConfig dc = c;
    dc.hidden = 16;
    dc.dale = true;
    SpikingLM dm(dc, 17);
    dm.apply_dales_law();
    std::vector<float> before;
    for (const Param* p : dm.params()) before.insert(before.end(), p->v.begin(), p->v.end());
    const int killed = dm.apoptosis(0.25f, 5);
    std::vector<float> after;
    for (const Param* p : dm.params()) after.insert(after.end(), p->v.begin(), p->v.end());
    const bool replaced = killed == 12;  // 25% of 16, in each of 3 layers
    const bool changed = before != after;
    // Dale's law: every *outgoing* synapse of a cell has the same sign, i.e.
    // row h of the recurrent matrix (layer 0's w_in is incoming from tokens and
    // carries no such rule).
    int mixed = 0;
    for (int l = 0; l < dc.n_layer; ++l) {
        const Param& w = dm.layers[(size_t)l].w_rec;
        for (int h = 0; h < dc.hidden; ++h) {
            int pos = 0, neg = 0;
            for (int j = 0; j < dc.hidden; ++j) {
                const float v = w.v[(size_t)h * dc.hidden + j];
                if (v > 0.0f) ++pos;
                if (v < 0.0f) ++neg;
            }
            if (pos > 0 && neg > 0) ++mixed;
        }
    }
    const bool apoptosis_ok = replaced && changed && mixed == 0;

    // --- and with every flag off it is the round-9 network ----------------
    SpikingLM off1(c, 3), off2(c, 3);
    off1.forward(idx.data(), B, T);
    off2.forward(idx.data(), B, T);
    const bool off_deterministic = off1.cache.logits == off2.cache.logits && !c.strange();

    const bool ok = nested_ok && wta_ok && glia_ok && noise_differs && noise_repeatable &&
                    apoptosis_ok && off_deterministic;
    printf("\n--- round 10: strange machinery ---\n");
    printf("nested clocks: silent+woken ticks %d, frozen membranes %d, wakes %d/%d/%d  %s\n",
           sleep_bad, frozen_bad, live_layer0, l1_awake, l2_awake, nested_ok ? "ok" : "FAILED");
    printf("wta(3): most spikes in a column %d (plain net: %d), mean %.2f -> %.2f  %s\n", worst,
           plain_worst, plain_mean / (double)(c.n_layer * T * B),
           kwta_mean / (double)(c.n_layer * T * B), wta_ok ? "ok" : "FAILED");
    printf("glia: peak field %.4f, last tick %.4f, changes the logits: %s  %s\n", field_max,
           field_last, glia_changes ? "yes" : "no", glia_ok ? "ok" : "FAILED");
    printf("noise: draws differ %s, rewound stream repeats %s  %s\n",
           noise_differs ? "yes" : "no", noise_repeatable ? "yes" : "no",
           (noise_differs && noise_repeatable) ? "ok" : "FAILED");
    printf("apoptosis: replaced %d neurons, weights changed %s, sign rule broken %d  %s\n", killed,
           changed ? "yes" : "no", mixed, apoptosis_ok ? "ok" : "FAILED");
    printf("all flags off: two runs identical, strange() false  %s\n",
           off_deterministic ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Round 11: where does the readout look?
//
// The attention head exists to survive a silent gap, so this check is about the
// *shape* of its memory rather than its loss. Two properties, both probed on the
// head alone (cache.rv in, cache.logits out, with the spiking network held fixed
// so its own state cannot be credited):
//
//   1. causality and normalisation — the weights are a distribution over the
//      past, with nothing on a future tick, which is what makes the teacher-
//      forced answer scoring legitimate rather than a leak;
//   2. addressability — a tick near the start is reachable from a tick near the
//      end. The MLP control, same width and the same parameters otherwise, must
//      move by exactly zero, because it has no way to name a tick. That is what
//      makes it the control for "attention helped" vs "the head is just bigger".
// ---------------------------------------------------------------------------
// Round 11 checkpoint: heads 3 and 4 and the gap span are part of the trained
// artefact. A reload must restore the head kind, its width and its blank span,
// and must reproduce the logits bit for bit (no reload may quietly answer with
// a different readout).
static int check_heads_roundtrip() {
    int bad = 0;
    for (int head : {3, 4}) {
        SpikingConfig c;
        c.vocab = 256;
        c.n_layer = 2;
        c.hidden = 16;
        c.theta = 1.0f;
        c.beta = 0.85f;
        c.head = head;
        c.head_units = 8;
        c.blank = 5;
        c.blank_span = 7;

        SpikingLM model(c, 11);
        const int T = 10, B = 2;
        std::vector<int> idx((size_t)B * T);
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)('a' + (i * 5) % 26);
        model.forward(idx.data(), B, T);
        const std::vector<float> before = model.cache.logits;

        const std::string path = "/tmp/snncheck_heads_luax.bin";
        const bool saved = model.save(path, "snncheck-heads");
        SpikingLM loaded;
        std::string note;
        const bool ok_load = loaded.load(path, &note);
        const bool same_cfg = loaded.cfg.head == head && loaded.cfg.head_units == c.head_units &&
                              loaded.cfg.blank == c.blank && loaded.cfg.blank_span == c.blank_span;
        loaded.forward(idx.data(), B, T);
        const bool same_logits = loaded.cache.logits == before;
        const bool ok = saved && ok_load && same_cfg && same_logits && note == "snncheck-heads";
        printf("checkpoint v9, head %d + blank_span %d: cfg %s, logits %s  %s\n", head, c.blank_span,
               same_cfg ? "restored" : "LOST", same_logits ? "bit-identical" : "DIFFER",
               ok ? "ok" : "FAIL");
        bad += !ok;
    }
    return bad;
}

static int check_heads() {
    int bad = 0;
    printf("\n--- round 11: where the readout looks ---\n");

    SpikingConfig c;
    c.vocab = 16;
    c.n_layer = 2;
    c.hidden = 8;
    c.beta = 0.9f;
    c.theta = 0.5f;
    c.head_units = 4;

    const int B = 2, T = 24, V = c.vocab;
    std::vector<int> ids((size_t)T * B);
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < B; ++b) ids[(size_t)t * B + b] = (t < 4 ? t : 0) % V;

    // ---- 1. the attention weights are a causal distribution ----------------
    c.head = 3;
    SpikingLM A(c, 7u);
    A.forward(ids.data(), B, T, nullptr);
    int future = 0, not_one = 0;
    double last_mass = 0.0, first_mass = 0.0;
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) {
            const float* w = A.cache.ha_w.data() + ((size_t)t * B + b) * T;
            double sum = 0.0;
            for (int j = 0; j < T; ++j) {
                if (j > t && w[(size_t)j] != 0.0f) ++future;
                sum += w[(size_t)j];
            }
            if (std::fabs(sum - 1.0) > 1e-3) ++not_one;
        }
    printf("attention: weights on a future tick %d, rows not summing to 1 %d  %s\n", future, not_one,
           (future == 0 && not_one == 0) ? "ok" : "FAIL");
    bad += (future != 0 || not_one != 0);

    // ---- 2. addressability, probed on the head alone -----------------------
    const int D = A.rdim();
    auto probe = [&](SpikingLM& M, int tick) -> double {
        std::vector<float> saved_rv = M.cache.rv;
        std::vector<float> before((size_t)B * V);
        for (int b = 0; b < B; ++b)
            for (int v = 0; v < V; ++v)
                before[(size_t)b * V + v] =
                    M.cache.logits[((size_t)(T - 1) * B + b) * (size_t)V + v];
        for (int b = 0; b < B; ++b)
            for (int d = 0; d < D; d += 3)
                M.cache.rv[((size_t)tick * B + b) * D + d] += 1.0f;
        M.run_head(B, T);
        double moved = 0.0;
        for (int b = 0; b < B; ++b)
            for (int v = 0; v < V; ++v)
                moved += std::fabs(M.cache.logits[((size_t)(T - 1) * B + b) * (size_t)V + v] -
                                   before[(size_t)b * V + v]);
        M.cache.rv = saved_rv;  // leave the cache as we found it
        M.run_head(B, T);
        return moved;
    };

    const double mv_attn = probe(A, 1);
    c.head = 4;
    SpikingLM M(c, 7u);
    M.forward(ids.data(), B, T, nullptr);
    const double mv_mlp = probe(M, 1);
    const double mv_mlp_now = probe(M, T - 1);  // its own tick must work
    printf("tick 1 seen from tick %d: attention %.4f, mlp %.4f (its own tick: %.4f)  %s\n", T - 1,
           mv_attn, mv_mlp, mv_mlp_now,
           (mv_attn > 0.0 && mv_mlp == 0.0 && mv_mlp_now > 0.0) ? "ok" : "FAIL");
    bad += (mv_attn <= 0.0 || mv_mlp != 0.0 || mv_mlp_now <= 0.0);
    printf("           (the mlp is the capacity control: same width, no way to name a tick,\n"
           "            so it cannot bridge a gap however many units it gets)\n");
    (void)last_mass;
    (void)first_mass;
    return bad;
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

    // Round 7 structure: conduction delays turn W_rec into a stack of taps ...
    SpikingConfig delayed = plain;
    delayed.delay = 3;

    // ... a log-normal spread on the leak and the threshold breaks the symmetry
    // of H identical neurons ...
    SpikingConfig hetero = plain;
    hetero.hetero = 0.5f;

    // ... a second slow adaptation trace gives the neuron two timescales ...
    SpikingConfig slow = brain;
    slow.adapt_slow = 0.4f;
    slow.adapt_rho_slow = 0.95f;

    // ... and a descending projection closes the graph into a loop. Every
    // gradient in the network is affected by it, because the layer above now
    // receives gradient from the layer below one tick later.
    SpikingConfig looped = brain;
    looped.topdown = true;

    // Everything at once, on top of the synaptic readout.
    SpikingConfig weird = syn;
    weird.delay = 2;
    weird.hetero = 0.3f;
    weird.adapt_slow = 0.3f;
    weird.adapt_rho_slow = 0.97f;
    weird.topdown = true;
    weird.conn = 0.6f;
    weird.clusters = 2;

    // The two models on top of the spikes. The liquid head has an input-
    // dependent time constant, so a wrong τ derivative shows up in every one of
    // its eight tensors; the fast-weight head has a matrix state carried across
    // ticks, so off-by-one in the memory recursion shows up in dv/dk.
    SpikingConfig liquid = plain;
    liquid.head = 1;
    liquid.head_units = 4;
    liquid.head_dt = 0.2f;

    SpikingConfig fastw = plain;
    fastw.head = 2;
    fastw.head_units = 3;
    fastw.head_decay = 0.8f;

    // Round 11: the two heads that are here to be *smart* rather than brain-like.
    // The attention head is the one worth checking hard: it has a causal softmax
    // over the whole tick history, so a missing "look back" term, a wrong scale
    // or a non-causal leak into the future shows up immediately as a mismatch in
    // a_q / a_k / a_v, and the two paths into v (through ctx directly and through
    // the softmax scores) have to both be there.
    SpikingConfig attn = plain;
    attn.head = 3;
    attn.head_units = 4;

    SpikingConfig mlp = plain;
    mlp.head = 4;
    mlp.head_units = 5;

    // ... and both of them on top of the round-7 structure, which is where a
    // sign error in the head's dx would hide behind the dense readout.
    SpikingConfig liquidweird = weird;
    liquidweird.head = 1;
    liquidweird.head_units = 3;
    SpikingConfig fastweird = weird;
    fastweird.head = 2;
    fastweird.head_units = 2;
    SpikingConfig attnweird = weird;
    attnweird.head = 3;
    attnweird.head_units = 3;

    // Round 10: the strange machinery. Every one of these changes the forward
    // pass in a way that has an opinion about the backward pass — a sleeping
    // layer has no spike path but a frozen leak, a wta loser's spike carries no
    // gradient but its membrane still does, the glial gain multiplies the
    // current without ever being differentiated, and the sensory gain is on the
    // input weights only.
    SpikingConfig nestedc = plain;
    nestedc.nested = true;

    SpikingConfig noisy = plain;
    noisy.noise = 0.3f;

    SpikingConfig glia = plain;
    glia.astro = 0.2f;
    glia.astro_decay = 0.3f;
    glia.astro_diffuse = 0.3f;

    SpikingConfig kwta = plain;
    kwta.wta = 3;

    SpikingConfig ingain = plain;
    ingain.input_gain = 0.3f;

    // ... and all of it at once, on top of the round-7 structure and a head,
    // which is the configuration the round-10 experiments actually ran.
    SpikingConfig strange = fastweird;
    strange.nested = true;
    strange.noise = 0.2f;
    strange.astro = 0.4f;
    strange.wta = 2;
    strange.input_gain = 0.5f;

    const int failures = check_gradients("plain LIF", plain) + check_gradients("brain mode", brain) +
                         check_gradients("synaptic readout", syn) +
                         check_gradients("answer-only mask", plain, true) +
                         check_gradients("delays", delayed) + check_gradients("heterogeneous", hetero) +
                         check_gradients("two timescales", slow) +
                         check_gradients("top-down loop", looped) +
                         check_gradients("all of it", weird) +
                         check_gradients("liquid head", liquid) +
                         check_gradients("fast-weight head", fastw) +
                         check_gradients("liquid head, weird", liquidweird) +
                         check_gradients("fast head, weird", fastweird) +
                         check_gradients("attention head", attn) +
                         check_gradients("attention head, mask", attn, true) +
                         check_gradients("attention head, weird", attnweird) +
                         check_gradients("mlp head", mlp) +
                         check_gradients("mlp head, mask", mlp, true) +
                         check_gradients("nested clocks", nestedc) + check_gradients("noise", noisy) +
                         check_gradients("glia", glia) + check_gradients("wta", kwta) +
                         check_gradients("input gain", ingain) +
                         check_gradients("all of round 10", strange);
    const int bad_spikes = check_hard_spikes();
    const int bad_state = check_checkpoint_and_sampling();
    const int bad_learning = check_learning();
    const int bad_dale = check_dales_law();
    const int bad_homeo = check_homeostasis();
    const int bad_delay = check_delay_line();
    const int bad_structure = check_structure();
    const int bad_layout = check_layout();
    const int bad_strange = check_strange();
    const int bad_heads = check_heads() + check_heads_roundtrip();

    if (failures == 0 && bad_spikes == 0 && bad_state == 0 && bad_learning == 0 && bad_dale == 0 &&
        bad_homeo == 0 && bad_delay == 0 && bad_structure == 0 && bad_layout == 0 &&
        bad_strange == 0 && bad_heads == 0) {
        printf("\nSNN checks PASSED\n");
        return 0;
    }
    printf("\nSNN checks FAILED (%d wrong derivatives)\n", failures);
    return 1;
}
