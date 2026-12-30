// luax — numeric gradient check for the hand-written backward pass, plus
// checkpoint and sampling smoke tests.
//
//   make test
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "model.hpp"

using namespace luax;

// Cross entropy accumulated in double: keeps the finite-difference probe from
// drowning in float32 summation error.
static double eval_loss(GPT& m, const int* idx, const int* tgt, int B, int T, bool train) {
    if (train)
        m.forward_training(idx, B, T);
    else
        m.forward(idx, B, T);

    const int V = m.cfg.vocab;
    const int N = B * T;
    double loss = 0.0;
    for (int n = 0; n < N; ++n) {
        const float* lg = m.act.logits.data() + (size_t)n * V;
        double mx = -1e30;
        for (int v = 0; v < V; ++v) mx = std::max(mx, (double)lg[v]);
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
        loss += (mx + std::log(sum)) - (double)lg[tgt[n]];
    }
    return loss / (double)N;
}

// Analytic vs numeric gradient for one configured model. Returns failures.
static int check_model(GPT& model, const char* label, bool training_mode) {
    const Config c = model.cfg;
    const int T = c.block_size;
    const int B = 2;
    const int period = 7;

    // A simple periodic task ("0 1 2 3 4 5 6 0 1 ..."): the loss is low enough
    // that every layer receives a meaningful gradient.
    std::vector<int> idx((size_t)B * T), tgt((size_t)B * T);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const int pos = b * 3 + t;  // different phase per sequence
            idx[(size_t)b * T + t] = pos % period;
            tgt[(size_t)b * T + t] = (pos + 1) % period;
        }
    }

    std::vector<Param*> ps = model.params();
    // At initialisation attention is almost uniform, so q/k gradients are ~1e-6
    // -- below the float32 noise floor of a finite-difference probe. Sharpening
    // the query/key projections gives every parameter a measurable gradient.
    for (Param* p : ps)
        if (p->name == "wq" || p->name == "wk")
            for (float& x : p->v) x *= 16.0f;

    model.zero_grad();
    const float loss = model.forward_backward(idx.data(), tgt.data(), B, T);
    printf("--- %s ---\nloss = %.4f (ln vocab = %.4f)\n\n", label, loss,
           std::log((double)c.vocab));

    std::vector<std::vector<float>> analytic(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) analytic[i] = ps[i]->g;

    const float eps = 3e-3f;
    int checks = 0, failures = 0, mismatches_shown = 0;
    double worst = 0.0;
    std::string worst_name;

    printf("%-10s %8s %14s %14s %10s\n", "param", "checks", "analytic", "numeric", "worst rel");
    for (size_t pi = 0; pi < ps.size(); ++pi) {
        Param* p = ps[pi];
        const int n = p->size();

        std::vector<int> ks;
        if (p->name == "wte" || p->name == "lmhead") {
            for (int r = 0; r < period; ++r) ks.push_back(r * p->cols + (r % p->cols));
        } else {
            for (int k = 0; k < n; k += std::max(1, n / 5)) ks.push_back(k);
        }

        int local_checks = 0;
        double local_worst = 0.0;
        float first_ana = 0.0f, first_num = 0.0f;

        for (int k : ks) {
            const float orig = p->v[k];
            p->v[k] = orig + eps;
            const double lp = eval_loss(model, idx.data(), tgt.data(), B, T, training_mode);
            p->v[k] = orig - eps;
            const double lm = eval_loss(model, idx.data(), tgt.data(), B, T, training_mode);
            p->v[k] = orig;

            const float numeric = (float)((lp - lm) / (2.0 * (double)eps));
            const float ana = analytic[pi][k];
            const float scale = std::max(std::fabs(numeric), std::fabs(ana));
            const float err = std::fabs(numeric - ana);
            const bool ok = err <= 1e-3f + 0.05f * scale;
            const double rel = (double)err / (double)std::max(1e-6f, scale);

            if (local_checks == 0) {
                first_ana = ana;
                first_num = numeric;
            }
            ++checks;
            ++local_checks;
            if (rel > local_worst) local_worst = rel;
            if (rel > worst) {
                worst = rel;
                worst_name = p->name;
            }
            if (!ok) {
                ++failures;
                if (++mismatches_shown <= 10)
                    printf("  MISMATCH %s[%d]: analytic %+.6e numeric %+.6e\n", p->name.c_str(), k,
                           ana, numeric);
            }
        }
        printf("%-10s %8d %+14.6e %+14.6e %9.2e\n", p->name.c_str(), local_checks,
               (double)first_ana, (double)first_num, local_worst);
    }
    printf("\nchecked %d partials, %d failures (worst rel.err %.2e on %s)\n\n", checks, failures,
           worst, worst_name.c_str());
    return failures;
}

int main() {
    Config cfg;
    cfg.vocab = 32;
    cfg.block_size = 12;
    cfg.n_layer = 2;
    cfg.n_head = 2;
    cfg.n_embd = 16;

    GPT plain(cfg, 42);
    int failures = check_model(plain, "dropout off", false);

    Config drop_cfg = cfg;
    drop_cfg.dropout = 0.2f;
    GPT dropped(drop_cfg, 42);
    dropped.debug_fixed_masks(true);  // same mask every forward, so numeric works
    failures += check_model(dropped, "dropout 0.2, frozen masks", true);

    // ---- checkpoint round trip -------------------------------------------
    GPT& model = plain;
    const std::string path = "/tmp/luax_gradcheck.bin";
    const bool save_ok = model.save(path, "gradcheck");
    GPT loaded;
    std::string note;
    const bool load_ok = loaded.load(path, &note);

    bool same = save_ok && load_ok;
    if (same) {
        std::vector<Param*> a = model.params();
        std::vector<Param*> b = loaded.params();
        same = a.size() == b.size() && loaded.cfg.n_layer == model.cfg.n_layer &&
               loaded.cfg.n_embd == model.cfg.n_embd && loaded.cfg.n_head == model.cfg.n_head &&
               loaded.cfg.block_size == model.cfg.block_size &&
               loaded.cfg.vocab == model.cfg.vocab && note == "gradcheck";
        for (size_t i = 0; same && i < a.size(); ++i) same = (a[i]->v == b[i]->v);
    }
    printf("checkpoint round trip: %s\n", same ? "ok" : "FAILED");

    // ---- sampling smoke test ---------------------------------------------
    std::mt19937 rng(1);
    const std::vector<int> greedy = model.generate({0}, 8, 0.0f, 0, rng);
    const bool sampled = greedy.size() == 9;
    printf("greedy sampling: %s\n", sampled ? "ok" : "FAILED");

    if (failures == 0 && same && sampled) {
        printf("\ngradient check PASSED\n");
        return 0;
    }
    printf("\ngradient check FAILED\n");
    return 1;
}
