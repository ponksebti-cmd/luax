// luax — command line driver.
//
//   ./llm train data.txt
//   ./llm prompt "hello"
//   ./llm info
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "model.hpp"
#include "spiking.hpp"
#include "tokenizer.hpp"

using namespace luax;

namespace {

// ---------------------------------------------------------------------------
// Tiny argument parser: positional args plus "--key value" / "--key=value".
// ---------------------------------------------------------------------------
struct Args {
    std::vector<std::string> pos;
    std::map<std::string, std::string> opt;

    static Args parse(int argc, char** argv, int from) {
        Args a;
        for (int i = from; i < argc; ++i) {
            std::string s = argv[i];
            if (s.size() > 2 && s[0] == '-' && s[1] == '-') {
                const size_t eq = s.find('=');
                if (eq != std::string::npos) {
                    a.opt[s.substr(2, eq - 2)] = s.substr(eq + 1);
                } else if (i + 1 < argc && argv[i + 1][0] != '-') {
                    a.opt[s.substr(2)] = argv[++i];
                } else {
                    a.opt[s.substr(2)] = "1";
                }
            } else {
                a.pos.push_back(s);
            }
        }
        return a;
    }

    bool has(const std::string& k) const { return opt.count(k) > 0; }

    std::string str(const std::string& k, const std::string& def) const {
        auto it = opt.find(k);
        return it == opt.end() ? def : it->second;
    }

    int i(const std::string& k, int def) const {
        auto it = opt.find(k);
        return it == opt.end() ? def : atoi(it->second.c_str());
    }

    float f(const std::string& k, float def) const {
        auto it = opt.find(k);
        return it == opt.end() ? def : (float)atof(it->second.c_str());
    }

    // Extra safety: report flags the command does not know about.
    void warn_unknown(const std::vector<std::string>& known) const {
        for (const auto& kv : opt) {
            if (std::find(known.begin(), known.end(), kv.first) == known.end())
                fprintf(stderr, "luax: warning: ignoring unknown flag --%s\n", kv.first.c_str());
        }
    }
};

int omp_threads_hint() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

std::string human_bytes(double n) {
    char buf[64];
    const char* units[] = {"B", "KB", "MB", "GB"};
    int u = 0;
    while (n >= 1024.0 && u < 3) {
        n /= 1024.0;
        ++u;
    }
    snprintf(buf, sizeof(buf), (n < 10 && u > 0) ? "%.1f %s" : "%.0f %s", n, units[u]);
    return buf;
}

std::string read_file(const std::string& path, bool* ok) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        *ok = false;
        return {};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    *ok = true;
    return ss.str();
}

void print_usage() {
    printf(
        "luax - a small GPT-style language model written from scratch in C++\n"
        "\n"
        "usage:\n"
        "  ./llm train <file.txt> [options]     train a model on a text file\n"
        "  ./llm prompt [text] [options]        continue a prompt with the model\n"
        "  ./llm eval <file.txt> [options]      score the model on any text\n"
        "  ./llm snn train|prompt|eval|info     spiking neural network (LIF+surrogate)\n"
        "  ./llm info [options]                 show what is inside a checkpoint\n"
        "  ./llm help                           this message\n"
        "\n"
        "train options:\n"
        "  --steps N         optimisation steps            (default 1200)\n"
        "  --batch N         sequences per step            (default 12)\n"
        "  --ctx N           context length in tokens      (default 64)\n"
        "  --layers N        transformer blocks            (default 2)\n"
        "  --heads N         attention heads               (default 4)\n"
        "  --dmodel N        embedding width               (default 64)\n"
        "  --lr X            peak learning rate            (default 3e-3)\n"
        "  --warmup N        warmup steps                  (default 60)\n"
        "  --weight-decay X  AdamW decoupled decay         (default 0.01)\n"
        "  --dropout X       residual-branch dropout       (default 0.10)\n"
        "  --clip X          global gradient-norm clip     (default 1.0, 0 = off)\n"
        "  --patience N      early stop after N bad evals  (default 0 = off)\n"
        "  --resume FILE     continue training from a checkpoint\n"
        "  --out FILE        checkpoint path               (default model.bin)\n"
        "  --seed N          random seed                   (default 1337)\n"
        "  --log-every N     print every N steps           (default 10)\n"
        "  --eval-every N    validation loss every N steps (default 100)\n"
        "  --no-sample       do not print a sample at the end\n"
        "\n"
        "prompt options:\n"
        "  --model FILE      checkpoint to load            (default model.bin)\n"
        "  --len N           tokens to generate            (default 240)\n"
        "  --temp X          sampling temperature, 0=greedy (default 0.85)\n"
        "  --topk N          keep the k best candidates     (default 40)\n"
        "  --seed N          sampling seed                 (default 7)\n"
        "\n"
        "eval options:\n"
        "  --model FILE      checkpoint to load            (default model.bin)\n"
        "  --stride N        evaluation window step        (default = context)\n"
        "  --skip N          start at byte N               (default 0)\n"
        "  --limit N         stop at byte N                (default end of file)\n"
        "\n"
        "snn options (recurrent leaky integrate-and-fire language model):\n"
        "  ./llm snn train <file> --hidden 128 --layers 2 --beta 0.9 --theta 1.0\n"
        "  ./llm snn prompt \"hello\" --model snn.bin --len 240\n"
        "  ./llm snn eval <file> --model snn.bin\n"
        "  ./llm snn stats <file> --model snn.bin    rates, rhythm, criticality, energy\n"
        "  ./llm snn prompt \"\" --dream --model snn.bin   sample with the input cut\n"
        "  --brain           adaptation + 25%% inhibition + Dale's law + homeostasis\n"
        "  --lang            same tissue, language first: mild adaptation, loose\n"
        "                    homeostat (target 0.35), readout on a synaptic trace\n"
        "  --readout-tau X   readout filters spikes: r_t = X*r_{t-1} + s_t  (lang: 0.6)\n"
        "  --adapt X         spike-frequency adaptation    (brain: 1.5)\n"
        "  --inhibit X       fraction of inhibitory neurons (brain: 0.25)\n"
        "  --dale 0/1        Dale's law sign projection     (brain: 1)\n"
        "  --gain X          global excitability            (default 1.0)\n"
        "  --homeo X         threshold homeostasis rate     (brain: 0.005)\n"
        "  --scaling X       synaptic scaling rate          (brain: 0.02)\n"
        "  --target-rate X   rate the homeostats defend     (brain: 0.15)\n"
        "  --sparsity X      firing-rate penalty           (default 0.05)\n"
        "  --input-bytes N   bytes summed into layer 0     (default 1)\n"
        "  --slope X         surrogate sharpness           (default 1.0)\n"
        "  --delay N         recurrent conduction delays 1..N (default 1)\n"
        "  --hetero X        log-normal spread of leak/threshold (default 0)\n"
        "  --connect X       fraction of recurrent synapses kept (default 1)\n"
        "  --clusters N      group neurons; within-group wiring is denser\n"
        "  --cluster-boost X within-group odds multiplier   (default 4)\n"
        "  --adapt-slow X    second, slower adaptation trace (default 0)\n"
        "  --adapt-rho-slow X its decay                      (default 0.99)\n"
        "  --topdown 0/1     descending layer l+1 -> l fibre (default 0)\n"
        "  --substeps N      ticks each input byte is held  (default 1)\n"
        "  --blank N         silent ticks between cue and answer (snn fit/qa)\n"
        "  --head X          what sits on top of the spikes: linear | liquid | fast\n"
        "  --head-units N    liquid units / fast-weight key dim (32 / 8)\n"
        "  --head-dt X       liquid Euler step             (default 0.1)\n"
        "  --head-decay X    fast-weight memory decay λ    (default 0.95)\n"
        "\n"
        "examples:\n"
        "  ./llm train data/tiny.txt\n"
        "  ./llm prompt \"hello\" --len 200 --temp 0.8\n"
        "  ./llm train data/tiny.txt --steps 4000 --layers 4 --dmodel 96 --out big.bin\n");
}

// Mean cross entropy (nats/token) of `tokens[from..to)` predicted with
// non-overlapping windows of `ctx` tokens. Used for validation and by
// `./llm eval`.
double eval_range(GPT& model, const std::vector<int>& tokens, int from, int to, int ctx,
                  int max_windows = 64) {
    const int V = model.cfg.vocab;
    const int span = to - from;
    if (span < 2) return -1.0;
    int stride = ctx;
    const int windows = span / ctx;
    if (windows > max_windows) stride = ctx * (windows / max_windows + 1);

    double ce = 0.0;
    long count = 0;
    for (int start = from; start + 1 < to; start += stride) {
        const int T = std::min(ctx, to - 1 - start);
        model.forward(tokens.data() + start, 1, T);
        for (int t = 0; t < T; ++t) {
            const float* lg = model.act.logits.data() + (size_t)t * V;
            const int tgt = tokens[start + t + 1];
            double mx = -1e30;
            for (int v = 0; v < V; ++v) mx = std::max(mx, (double)lg[v]);
            double sum = 0.0;
            for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
            ce += (mx + std::log(sum)) - (double)lg[tgt];
            ++count;
        }
    }
    return count ? ce / (double)count : -1.0;
}

// ---------------------------------------------------------------------------
// train
// ---------------------------------------------------------------------------
int cmd_train(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 2);
    a.warn_unknown({"steps", "batch", "ctx", "layers", "heads", "dmodel", "lr", "warmup",
                    "weight-decay", "out", "seed", "log-every", "eval-every", "no-sample",
                    "dropout", "clip", "patience", "resume"});

    if (a.pos.empty()) {
        fprintf(stderr, "luax: train needs a text file, e.g. ./llm train data/tiny.txt\n");
        return 2;
    }

    const std::string path = a.pos[0];
    bool ok = false;
    const std::string text = read_file(path, &ok);
    if (!ok) {
        fprintf(stderr, "luax: cannot read '%s'\n", path.c_str());
        return 1;
    }
    if (text.size() < 64) {
        fprintf(stderr, "luax: '%s' is only %zu bytes; give me a bit more text (>= 64)\n",
                path.c_str(), text.size());
        return 1;
    }

    const float dropout = a.f("dropout", 0.1f);
    const std::string resume = a.str("resume", "");

    Config cfg;
    cfg.vocab = ByteTokenizer::vocab_size;
    cfg.block_size = a.i("ctx", 64);
    cfg.n_layer = a.i("layers", 2);
    cfg.n_head = a.i("heads", 4);
    cfg.n_embd = a.i("dmodel", 64);
    cfg.dropout = dropout;

    std::string err;
    if (!cfg.valid(&err)) {
        fprintf(stderr, "luax: bad model size: %s\n", err.c_str());
        return 2;
    }

    const int steps = a.i("steps", 1200);
    const int batch = a.i("batch", 12);
    const int warmup = a.i("warmup", 60);
    const int log_every = a.i("log-every", 10);
    const int eval_every = a.i("eval-every", 100);
    const int patience = a.i("patience", 0);  // 0 = train to the end
    const float clip = a.f("clip", 1.0f);     // global gradient-norm clip (0 = off)
    const float lr = a.f("lr", 3e-3f);
    const float weight_decay = a.f("weight-decay", 0.01f);
    const std::string out = a.str("out", "model.bin");
    const uint32_t seed = (uint32_t)a.i("seed", 1337);
    const bool do_sample = !a.has("no-sample");

    const std::vector<int> tokens = ByteTokenizer::encode(text);
    const int n = (int)tokens.size();
    if (n < cfg.block_size + 2) {
        fprintf(stderr,
                "luax: the corpus is %d tokens but the context is %d; lower --ctx (e.g. --ctx %d)\n",
                n, cfg.block_size, std::max(8, n / 2));
        return 1;
    }

    // Hold out the last 10% for validation.
    const int n_train = std::max(cfg.block_size + 2, (int)(n * 0.9));
    const int n_val = n - n_train;
    const bool have_val = n_val >= cfg.block_size + 2;

    // --resume continues training from an existing checkpoint (keeping its
    // architecture) instead of starting from random weights.
    GPT model;
    if (!resume.empty()) {
        std::string note;
        if (!model.load(resume, &note)) {
            fprintf(stderr, "luax: cannot resume from '%s'\n", resume.c_str());
            return 1;
        }
        cfg = model.cfg;
        cfg.dropout = dropout;
        printf("  resuming   %s (%s)\n", resume.c_str(), note.c_str());
    } else {
        model.init(cfg, seed);
    }
    for (Param* p : model.params()) p->zero_grad();

    printf("luax - from-scratch GPT trainer\n");
    printf("  corpus     %s  (%s, %d tokens)\n", path.c_str(), human_bytes((double)n).c_str(), n);
    printf("  model      %d layers, %d heads, %d dims, ctx %d, vocab %d\n", cfg.n_layer, cfg.n_head,
           cfg.n_embd, cfg.block_size, cfg.vocab);
    printf("  params     %zu (%s fp32)\n", model.num_params(),
           human_bytes((double)model.num_params() * 4).c_str());
    printf("  training   %d steps, batch %d, lr %.1e, weight decay %.3f, dropout %.2f, clip %.2f\n",
           steps, batch, lr, weight_decay, dropout, clip);
    printf("  device     CPU, %d thread(s)\n", omp_threads_hint());
    printf("\n");

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> train_pos(0, n_train - cfg.block_size - 1);

    std::vector<int> idx((size_t)batch * cfg.block_size);
    std::vector<int> tgt((size_t)batch * cfg.block_size);


    auto lr_at = [&](int step) {
        if (warmup > 0 && step < warmup) return lr * (float)(step + 1) / (float)warmup;
        const float progress = (float)(step - warmup) / (float)std::max(1, steps - warmup);
        const float floor_frac = 0.1f;  // cosine decay down to 10% of peak
        return lr * (floor_frac + (1.0f - floor_frac) * 0.5f * (1.0f + cosf(3.14159265f * std::min(1.0f, progress))));
    };

    std::vector<Param*> ps = model.params();
    // Snapshot of the weights at the best validation loss seen so far: the last
    // step is usually not the best one once the model starts to overfit.
    std::vector<std::vector<float>> best_snapshot;
    int best_step = 0;

    const auto t0 = std::chrono::steady_clock::now();
    float last_loss = 0.0f;
    float best_val = 1e9f;
    double tokens_seen = 0.0;
    int steps_done = 0;

    for (int step = 0; step < steps; ++step) {
        for (int b = 0; b < batch; ++b) {
            const int off = train_pos(rng);
            for (int t = 0; t < cfg.block_size; ++t) {
                idx[(size_t)b * cfg.block_size + t] = tokens[off + t];
                tgt[(size_t)b * cfg.block_size + t] = tokens[off + t + 1];
            }
        }

        model.zero_grad();
        last_loss = model.forward_backward(idx.data(), tgt.data(), batch, cfg.block_size);
        clip_grad_norm(ps, clip);
        adam_step(ps, lr_at(step), step + 1, 0.9f, 0.999f, 1e-8f, weight_decay);
        tokens_seen += (double)batch * cfg.block_size;
        steps_done = step + 1;

        float val_loss = -1.0f;
        if (have_val && eval_every > 0 && ((step + 1) % eval_every == 0 || step == steps - 1)) {
            // Score the whole held-out split, not one lucky window.
            val_loss = (float)eval_range(model, tokens, n_train, n, cfg.block_size);
            if (val_loss < best_val) {
                best_val = val_loss;
                best_step = step + 1;
                best_snapshot.resize(ps.size());
                for (size_t i = 0; i < ps.size(); ++i) best_snapshot[i] = ps[i]->v;
            }
            if (patience > 0 && step + 1 - best_step >= patience) {
                printf("\n  early stop: no improvement for %d steps\n", patience);
                break;
            }
        }
        const bool log_now = (step % log_every == 0) || (step == steps - 1) || val_loss >= 0.0f;

        if (log_now) {
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const float ppl = expf(last_loss);
            char line[256];
            int k = snprintf(line, sizeof(line), "  step %4d/%d | loss %.3f | ppl %6.1f | lr %.2e",
                             step + 1, steps, last_loss, ppl, lr_at(step));
            if (val_loss >= 0.0f)
                k += snprintf(line + k, sizeof(line) - k, " | val %.3f (%.2f bits/byte)", val_loss,
                              val_loss / 0.6931472f);
            snprintf(line + k, sizeof(line) - k, " | %5.0f tok/s", tokens_seen / std::max(1e-6, secs));
            printf("%s\n", line);
            fflush(stdout);
        }
    }

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("\n  done in %.1fs (%d steps, %.0f tokens seen, %.2f bits/byte train)\n", secs,
           steps_done, tokens_seen, last_loss / 0.6931472f);
    if (have_val && best_val < 1e9f && !best_snapshot.empty()) {
        for (size_t i = 0; i < ps.size(); ++i) ps[i]->v = best_snapshot[i];
        printf("  restored the best weights: val %.3f nats (%.2f bits/byte) at step %d\n", best_val,
               best_val / 0.6931472f, best_step);
    }

    char note[256];
    if (have_val && best_val < 1e9f)
        snprintf(note, sizeof(note), "corpus=%s steps=%d batch=%d loss=%.4f val=%.4f seed=%u",
                 path.c_str(), steps, batch, last_loss, best_val, seed);
    else
        snprintf(note, sizeof(note), "corpus=%s steps=%d batch=%d loss=%.4f seed=%u",
                 path.c_str(), steps, batch, last_loss, seed);
    if (!model.save(out, note)) {
        fprintf(stderr, "luax: could not write '%s'\n", out.c_str());
        return 1;
    }
    printf("  saved %s (%s)\n", out.c_str(),
           human_bytes((double)model.num_params() * 4 + 64).c_str());

    if (do_sample) {
        std::mt19937 srng(seed + 1);
        std::vector<int> sample = model.generate({'\n'}, 160, 0.85f, 40, srng);
        printf("\n  sample:\n  ----------------------------------------\n");
        const std::string s = ByteTokenizer::decode(sample);
        // indent for readability
        printf("  ");
        for (char ch : s) {
            putchar(ch);
            if (ch == '\n') printf("  ");
        }
        printf("\n  ----------------------------------------\n");
    }
    return 0;
}

// ---------------------------------------------------------------------------
// prompt
// ---------------------------------------------------------------------------
static std::vector<std::string> load_candidates(const Args& a);
static int score_qa(const std::string& test_path, const std::string& label, int max_new, bool show,
                    const std::function<std::string(const std::string&)>& answer);
static int score_qa_choices(const std::string& test_path, const std::string& label,
                            const std::vector<std::string>& candidates,
                            const std::function<double(const std::string&, const std::string&)>& logprob,
                            bool show);


// ./llm qa — the same concept test, on the dense transformer. Exists so the
// spiking answers can be compared with a model that has attention to copy with.
int cmd_qa(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 2);
    a.warn_unknown({"model", "len", "show", "sample", "candidates"});

    GPT model;
    const std::string model_path = a.str("model", "model.bin");
    if (!model.load(model_path)) {
        fprintf(stderr, "luax: could not load '%s'\n", model_path.c_str());
        return 1;
    }
    if (a.pos.empty()) {
        fprintf(stderr, "luax: qa needs a test file, e.g. data/concepts_test.txt\n");
        return 2;
    }
    const int max_new = a.i("len", 40);
    std::mt19937 rng(1234);
    const int V = ByteTokenizer::vocab_size;
    auto logprob = [&](const std::string& prompt, const std::string& cand) {
        const std::vector<int> ids = ByteTokenizer::encode(prompt + cand);
        const int T = (int)ids.size();
        model.forward(ids.data(), 1, T);
        double lp = 0.0;
        for (int t = (int)prompt.size(); t < T; ++t) {
            const float* lg = model.act.logits.data() + (size_t)(t - 1) * V;
            double mx = -1e30, sum = 0.0;
            for (int v = 0; v < V; ++v) mx = std::max(mx, (double)lg[v]);
            for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
            lp += (double)lg[ids[(size_t)t]] - (mx + std::log(sum));
        }
        return lp;
    };
    if (a.has("sample"))
        return score_qa(a.pos[0], model_path, max_new, a.has("show"), [&](const std::string& prompt) {
            std::vector<int> out =
                model.generate(ByteTokenizer::encode(prompt), max_new, 0.0f, 0, rng);
            return ByteTokenizer::decode(out);
        });
    const std::vector<std::string> cands = load_candidates(a);
    if (cands.empty()) return 2;
    return score_qa_choices(a.pos[0], model_path, cands, logprob, a.has("show"));
}

int cmd_prompt(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 2);
    a.warn_unknown({"model", "len", "temp", "topk", "seed", "raw"});

    const std::string model_path = a.str("model", "model.bin");
    const int len = a.i("len", 240);
    const float temp = a.f("temp", 0.85f);
    const int topk = a.i("topk", 40);
    const uint32_t seed = (uint32_t)a.i("seed", 7);

    // Join positional args so unquoted prompts work too.
    std::string prompt;
    for (size_t i = 0; i < a.pos.size(); ++i) {
        if (i) prompt += " ";
        prompt += a.pos[i];
    }

    if (len <= 0) {
        fprintf(stderr, "luax: --len must be > 0\n");
        return 2;
    }

    GPT model;
    std::string note;
    if (!model.load(model_path, &note)) {
        fprintf(stderr, "luax: could not load '%s'.\n", model_path.c_str());
        fprintf(stderr, "      train a model first: ./llm train data/tiny.txt\n");
        return 1;
    }

    fprintf(stderr, "luax: %d layers, %d heads, %d dims, ctx %d (%zu params)%s%s\n",
            model.cfg.n_layer, model.cfg.n_head, model.cfg.n_embd, model.cfg.block_size,
            model.num_params(), note.empty() ? "" : " | ", note.c_str());

    if ((int)prompt.size() > model.cfg.block_size) {
        fprintf(stderr,
                "luax: note: the prompt is longer than the %d-token context; "
                "only its tail conditions the model\n",
                model.cfg.block_size);
    }

    std::mt19937 rng(seed);
    const std::vector<int> out = model.generate(ByteTokenizer::encode(prompt), len, temp, topk, rng);

    if (a.has("raw"))
        fwrite(out.data(), 1, out.size(), stdout);
    else
        printf("%s", ByteTokenizer::decode(out).c_str());
    printf("\n");
    return 0;
}

// ---------------------------------------------------------------------------
// eval — score the model on any text file
// ---------------------------------------------------------------------------
int cmd_eval(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 2);
    a.warn_unknown({"model", "stride", "skip", "limit"});

    if (a.pos.empty()) {
        fprintf(stderr, "luax: eval needs a text file, e.g. ./llm eval data/tiny.txt\n");
        return 2;
    }
    const std::string path = a.pos[0];
    const std::string model_path = a.str("model", "model.bin");

    bool ok = false;
    const std::string text = read_file(path, &ok);
    if (!ok) {
        fprintf(stderr, "luax: cannot read '%s'\n", path.c_str());
        return 1;
    }

    GPT model;
    if (!model.load(model_path)) {
        fprintf(stderr, "luax: could not load '%s'\n", model_path.c_str());
        return 1;
    }
    const int V = model.cfg.vocab;
    const int ctx = model.cfg.block_size;
    std::vector<int> tokens = ByteTokenizer::encode(text);
    const int begin = std::max(0, a.i("skip", 0));
    int end = a.i("limit", (int)tokens.size());
    end = std::min(end, (int)tokens.size());
    if (end - begin < 2) {
        fprintf(stderr, "luax: nothing to evaluate (need at least 2 bytes)\n");
        return 1;
    }
    tokens = std::vector<int>(tokens.begin() + begin, tokens.begin() + end);
    const int n = (int)tokens.size();

    // Default: enough positions for a stable estimate (at most 2000
    // predictions), each with up to ctx tokens of context.
    int stride = a.i("stride", 0);
    if (stride <= 0) stride = std::max(1, (n - 1) / 2000);

    // Predict token i+1 from the window that ends at token i, so every
    // prediction sees up to ctx tokens of context and none is counted twice.
    double ce = 0.0;
    long count = 0, top1 = 0, top5 = 0;
    for (int i = 0; i + 1 < n; i += stride) {
        const int start = std::max(0, i + 1 - ctx);
        const int T = i + 1 - start;  // window length
        model.forward(tokens.data() + start, 1, T);
        const float* lg = model.act.logits.data() + (size_t)(T - 1) * V;
        const int tgt = tokens[i + 1];

        double mx = -1e30;
        for (int v = 0; v < V; ++v) mx = std::max(mx, (double)lg[v]);
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
        ce += (mx + std::log(sum)) - (double)lg[tgt];

        int rank = 1;  // 1 = the model's favourite
        for (int v = 0; v < V; ++v)
            if (lg[v] > lg[tgt]) ++rank;
        if (rank == 1) ++top1;
        if (rank <= 5) ++top5;
        ++count;
    }
    if (count == 0) {
        fprintf(stderr, "luax: nothing to evaluate\n");
        return 1;
    }

    const double mean_ce = ce / (double)count;
    printf("file        %s\n", path.c_str());
    if (begin > 0 || end < (int)tokens.size() + begin)
        printf("range       bytes %d..%d\n", begin, end);
    printf("bytes       %d\n", n);
    printf("predicted   %ld tokens, context %d (stride %d)\n", count, ctx, stride);
    printf("loss        %.4f nats\n", mean_ce);
    printf("bits/byte   %.4f\n", mean_ce / 0.6931472);
    printf("perplexity  %.2f\n", std::exp(mean_ce));
    printf("top-1       %.1f%%  (%ld/%ld)\n", 100.0 * (double)top1 / (double)count, top1, count);
    printf("top-5       %.1f%%  (%ld/%ld)\n", 100.0 * (double)top5 / (double)count, top5, count);
    return 0;
}

// ---------------------------------------------------------------------------
// info
// ---------------------------------------------------------------------------
int cmd_info(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 2);
    a.warn_unknown({"model"});
    const std::string model_path = a.str("model", a.pos.empty() ? "model.bin" : a.pos[0]);

    GPT model;
    std::string note;
    if (!model.load(model_path, &note)) {
        fprintf(stderr, "luax: could not load '%s'\n", model_path.c_str());
        return 1;
    }
    printf("checkpoint  %s\n", model_path.c_str());
    printf("layers      %d\n", model.cfg.n_layer);
    printf("heads       %d\n", model.cfg.n_head);
    printf("dims        %d\n", model.cfg.n_embd);
    printf("context     %d\n", model.cfg.block_size);
    printf("vocab       %d (byte level)\n", model.cfg.vocab);
    printf("params      %zu (%s fp32)\n", model.num_params(),
           human_bytes((double)model.num_params() * 4).c_str());
    if (!note.empty()) printf("trained     %s\n", note.c_str());
    return 0;
}


// ---------------------------------------------------------------------------
// spiking neural network: ./llm snn <train|prompt|eval|info>
// ---------------------------------------------------------------------------

// Mean cross entropy (nats/byte) of tokens[from..to) with non-overlapping
// windows, for spiking models.
double eval_range_snn(SpikingLM& m, const std::vector<int>& tokens, int from, int to, int ctx,
                      int max_windows = 32, int substeps = 1) {
    const int V = m.cfg.vocab;
    const int span = to - from;
    if (span < 2) return -1.0;
    int stride = ctx;
    const int windows = span / ctx;
    if (windows > max_windows) stride = ctx * (windows / max_windows + 1);

    double ce = 0.0;
    long count = 0;
    for (int start = from; start + 1 < to; start += stride) {
        const int T = std::min(ctx, to - 1 - start);
        m.forward(tokens.data() + start, 1, T);
        for (int t = 0; t < T; ++t) {
            // with sub-steps only the last tick of a token predicts the next
            // one, so that is the only tick the loss may look at
            if (substeps > 1 && (start + t) % substeps != substeps - 1) continue;
            const float* lg = m.cache.logits.data() + (size_t)t * V;
            const int tgt = tokens[start + t + 1];
            float mx = -1e30f;
            for (int v = 0; v < V; ++v) mx = std::max(mx, lg[v]);
            double sum = 0.0;
            for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
            ce += (mx + std::log(sum)) - (double)lg[tgt];
            ++count;
        }
    }
    return count ? (float)(ce / (double)count) : -1.0;
}

// Round-7 structure flags, shared by every command that can create a model, so
// that `snn train` and `snn fit` mean the same thing by --delay or --topdown.
// The two models that can sit on top of the spikes (round 8).
static void set_head_flags(const Args& a, SpikingConfig& c) {
    const std::string h = a.str("head", "linear");
    int id = 0;
    if (h == "liquid" || h == "ltc" || h == "1") id = 1;
    else if (h == "fast" || h == "fastweights" || h == "fw" || h == "2") id = 2;
    else if (h == "attn" || h == "attention" || h == "3") id = 3;
    else if (h == "mlp" || h == "4") id = 4;
    else if (h != "linear" && h != "readout" && h != "0")
        fprintf(stderr, "luax: unknown --head '%s' (linear | liquid | fast | attn | mlp)\n",
                h.c_str());
    c.head = id;
    c.head_units = a.i("head-units", id == 2 ? 8 : 32);
    c.head_dt = a.f("head-dt", 0.1f);
    c.head_decay = a.f("head-decay", 0.95f);
}

// Round 10: the strange machinery. Nothing here is on by default, and with
// every flag off the network is tick-for-tick the round-9 network.
static void set_strange_flags(const Args& a, SpikingConfig& c) {
    c.nested = a.has("nested") ? a.i("nested", 1) != 0 : false;
    c.noise = a.f("noise", 0.0f);
    c.astro = a.f("astro", 0.0f);
    c.astro_decay = a.f("astro-decay", 0.02f);
    c.astro_diffuse = a.f("astro-diffuse", 0.25f);
    c.wta = a.i("wta", 0);
    c.input_gain = a.f("in-gain", 1.0f);
}

static void set_structure_flags(const Args& a, SpikingConfig& c) {
    c.delay = a.i("delay", 1);
    c.hetero = a.f("hetero", 0.0f);
    c.conn = a.f("connect", 1.0f);
    c.clusters = a.i("clusters", 0);
    c.cluster_boost = a.f("cluster-boost", 4.0f);
    c.adapt_slow = a.f("adapt-slow", 0.0f);
    c.adapt_rho_slow = a.f("adapt-rho-slow", 0.99f);
    c.topdown = a.has("topdown") ? a.i("topdown", 1) != 0 : false;
    c.substeps = a.i("substeps", 1);
    c.blank = a.i("blank", 0);
}

int snn_train(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"steps", "batch", "ctx", "layers", "hidden", "beta", "theta", "lr", "warmup",
                    "weight-decay", "clip", "out", "seed", "log-every", "eval-every", "patience",
                    "no-sample", "resume", "sparsity", "slope", "input-bytes", "brain", "adapt",
                    "adapt-rho", "inhibit", "dale", "gain", "homeo", "target-rate", "scaling",
                    "lang", "readout-tau", "delay", "hetero", "connect", "clusters",
                    "cluster-boost", "adapt-slow", "adapt-rho-slow", "topdown", "substeps", "head",
                    "head-units", "head-dt", "head-decay", "nested", "noise", "astro",
                    "astro-decay", "astro-diffuse", "wta", "in-gain", "apoptosis-every",
                    "apoptosis-frac"});

    if (a.pos.empty()) {
        fprintf(stderr, "luax: snn train needs a text file, e.g. ./llm snn train data/tiny.txt\n");
        return 2;
    }
    const std::string path = a.pos[0];
    bool ok = false;
    const std::string text = read_file(path, &ok);
    if (!ok) {
        fprintf(stderr, "luax: cannot read '%s'\n", path.c_str());
        return 1;
    }

    // --brain turns on the whole biological kit at once; every individual flag
    // still wins if you pass it explicitly. --lang keeps the tissue but lets the
    // language back in front: same E/I split and Dale's law, milder adaptation, a
    // looser homeostatic target, and a synaptic filter on the readout.
    const bool brain = a.has("brain");
    const bool lang = a.has("lang");
    const bool tissue = brain || lang;
    auto fdef = [&](const char* k, float def) { return a.has(k) ? a.f(k, def) : def; };

    SpikingConfig sc;
    sc.vocab = ByteTokenizer::vocab_size;
    sc.n_layer = a.i("layers", 2);
    sc.hidden = a.i("hidden", 128);
    sc.beta = a.f("beta", 0.9f);
    sc.theta = a.f("theta", 1.0f);
    sc.sparsity = fdef("sparsity", tissue ? 0.0f : 0.05f);
    sc.slope = a.f("slope", 1.0f);
    sc.input_bytes = a.i("input-bytes", 1);
    sc.adapt = fdef("adapt", brain ? 1.5f : (lang ? 0.5f : 0.0f));
    sc.adapt_rho = fdef("adapt-rho", 0.9f);
    sc.inhibit = fdef("inhibit", tissue ? 0.25f : 0.0f);
    sc.dale = a.has("dale") ? a.i("dale", 1) != 0 : tissue;
    sc.gain = fdef("gain", 1.0f);
    sc.readout_tau = fdef("readout-tau", lang ? 0.6f : 0.0f);
    set_structure_flags(a, sc);
    set_head_flags(a, sc);
    set_strange_flags(a, sc);
    const float homeo = fdef("homeo", brain ? 0.005f : (lang ? 0.002f : 0.0f));
    const float scaling = fdef("scaling", brain ? 0.02f : (lang ? 0.01f : 0.0f));
    const float target_rate = a.f("target-rate", brain ? 0.15f : (lang ? 0.35f : 0.05f));

    const int ctx = a.i("ctx", 64);
    const int batch = a.i("batch", 8);
    const int steps = a.i("steps", 800);
    const int warmup = a.i("warmup", 50);
    const int log_every = a.i("log-every", 20);
    const int eval_every = a.i("eval-every", 100);
    const int patience = a.i("patience", 0);
    const float lr = a.f("lr", 2e-3f);
    const float weight_decay = a.f("weight-decay", 0.0f);
    const float clip = a.f("clip", 1.0f);
    const std::string out = a.str("out", "snn.bin");
    const std::string resume = a.str("resume", "");
    const uint32_t seed = (uint32_t)a.i("seed", 1337);
    const bool do_sample = !a.has("no-sample");
    const int apoptosis_every = a.i("apoptosis-every", 0);
    const float apoptosis_frac = a.f("apoptosis-frac", 0.02f);

    std::string err;
    if (!sc.valid(&err)) {
        fprintf(stderr, "luax: bad spiking config: %s\n", err.c_str());
        return 2;
    }

    const std::vector<int> tokens = ByteTokenizer::encode(text);
    // Sub-steps: each byte is held for S ticks, so the tick stream is the token
    // stream with every element repeated. The clock inside the network is the
    // tick; the corpus is still bytes.
    std::vector<int> stream = tokens;
    if (sc.substeps > 1) {
        stream.clear();
        stream.reserve(tokens.size() * (size_t)sc.substeps);
        for (int tok : tokens)
            for (int k = 0; k < sc.substeps; ++k) stream.push_back(tok);
    }
    const int n = (int)stream.size();
    if (n < ctx + 2) {
        fprintf(stderr, "luax: corpus is %d tokens (%d ticks) but --ctx is %d\n",
                (int)tokens.size(), n, ctx);
        return 1;
    }
    const int n_train = std::max(ctx + 2, (int)(n * 0.9));
    const int n_val = n - n_train;
    const bool have_val = n_val >= ctx + 2;

    SpikingLM model;
    if (!resume.empty()) {
        std::string note;
        if (!model.load(resume, &note)) {
            fprintf(stderr, "luax: cannot resume from '%s'\n", resume.c_str());
            return 1;
        }
        sc = model.cfg;
        printf("  resuming   %s (%s)\n", resume.c_str(), note.c_str());
    } else {
        model.init(sc, seed);
    }

    printf("luax - spiking neural network trainer (LIF, surrogate gradients)\n");
    printf("  corpus     %s  (%s, %d tokens)\n", path.c_str(), human_bytes((double)n).c_str(), n);
    printf("  network    %d recurrent LIF layers x %d neurons, beta %.2f, theta %.2f, ctx %d\n",
           sc.n_layer, sc.hidden, sc.beta, sc.theta, ctx);
    printf("  sparsity   firing-rate penalty %.3f\n", sc.sparsity);
    if (sc.brainy() || homeo > 0.0f) {
        int n_inh = 0;
        for (const SpLayer& L : model.layers)
            for (uint8_t v : L.inhib) n_inh += v ? 1 : 0;
        printf("  profile    %s\n", brain ? "brain (language demoted)" : "lang (language first)");
        printf("  readout    %s\n",
               sc.readout_tau > 0.0f ? "leaky synaptic trace of spikes" : "instantaneous spikes");
        printf("  brain      adaptation %.2f (rho %.2f), gain %.2f, %d inhibitory neurons (%.0f%%)",
               sc.adapt, sc.adapt_rho, sc.gain, n_inh,
               100.0 * (double)n_inh / (double)(sc.n_layer * sc.hidden));
        if (sc.dale) printf(", Dale's law enforced");
        printf("\n");
        if (homeo > 0.0f || scaling > 0.0f)
            printf("             homeostasis: threshold eta %.3f, synaptic scaling eta %.3f, "
                   "target %.1f%%\n",
                   homeo, scaling, 100.0f * target_rate);
    }
    if (sc.slope != 1.0f) printf("  surrogate  slope %.1f (λ(0) = %.2f)\n", sc.slope, 0.25f * sc.slope);
    printf("  params     %zu (%s fp32)\n", model.num_params(),
           human_bytes((double)model.num_params() * 4).c_str());
    printf("  training   %d steps, batch %d, lr %.1e, clip %.2f\n", steps, batch, lr, clip);
    printf("  device     CPU, %d thread(s)\n\n", omp_threads_hint());

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> train_pos(0, n_train - ctx - 1);
    std::vector<int> idx((size_t)batch * ctx), tgt((size_t)batch * ctx);
    std::vector<uint8_t> tick_mask((size_t)batch * ctx, 1);

    std::vector<Param*> ps = model.params();          // everything (snapshots)
    std::vector<Param*> ps_train = model.trainable();  // thresholds excluded
    for (Param* p : ps) p->zero_grad();
    std::vector<std::vector<float>> best_snapshot;
    int best_step = 0;
    float best_val = 1e9f, last_loss = 0.0f, last_rate = 0.0f;
    int steps_done = 0;
    double tokens_seen = 0.0;

    auto lr_at = [&](int step) {
        if (warmup > 0 && step < warmup) return lr * (float)(step + 1) / (float)warmup;
        const float p = (float)(step - warmup) / (float)std::max(1, steps - warmup);
        return lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * std::min(1.0f, p))));
    };

    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < steps; ++step) {
        for (int b = 0; b < batch; ++b) {
            int off = train_pos(rng);
            // keep every window phase-aligned with the token boundaries, or a
            // byte would sometimes predict itself and sometimes the next one
            if (sc.substeps > 1) off = (off / sc.substeps) * sc.substeps;
            for (int t = 0; t < ctx; ++t) {
                idx[(size_t)b * ctx + t] = stream[off + t];
                tgt[(size_t)b * ctx + t] = stream[off + t + 1];
                tick_mask[(size_t)b * ctx + t] =
                    (uint8_t)(sc.substeps > 1 ? ((off + t) % sc.substeps == sc.substeps - 1) : 1);
            }
        }
        model.zero_grad();
        last_loss = model.forward_backward(idx.data(), tgt.data(), batch, ctx,
                                           sc.substeps > 1 ? tick_mask.data() : nullptr);
        clip_grad_norm(ps_train, clip);
        adam_step(ps_train, lr_at(step), step + 1, 0.9f, 0.999f, 1e-8f, weight_decay);
        // projected gradient descent: keep every synapse on the right side of
        // zero for the transmitter its presynaptic neuron uses
        if (sc.dale) model.apply_dales_law();
        // structural plasticity: a synapse that does not exist cannot be grown
        // back by gradient descent. Adam would happily revive every pruned
        // weight (its gradient is not zero at zero), so the mask is a
        // projection, not an initialisation.
        model.apply_structure();
        // intrinsic plasticity: a local rule, not a gradient, run on the spikes
        // of the batch we just saw
        if (homeo > 0.0f) model.homeostasis(homeo, target_rate, 0.05f);
        if (scaling > 0.0f) model.synaptic_scaling(scaling, target_rate, 0.05f);
        if (apoptosis_every > 0 && step % apoptosis_every == 0) {
            const int replaced = model.apoptosis(apoptosis_frac, (uint32_t)(step * 7919));
            printf("  step %4d/%d | apoptosis: replaced %d neuron(s) (%.1f%% per layer)\n", step,
                   steps, replaced, 100.0 * apoptosis_frac);
        }
        const std::vector<float> rates = model.firing_rate();
        last_rate = rates.empty() ? 0.0f : rates.back();
        tokens_seen += (double)batch * ctx;
        steps_done = step + 1;

        float val_loss = -1.0f;
        if (have_val && eval_every > 0 && ((step + 1) % eval_every == 0 || step == steps - 1)) {
            val_loss = eval_range_snn(model, stream, n_train, n, ctx, 32, sc.substeps);
            if (val_loss > 0.0f && val_loss < best_val) {
                best_val = val_loss;
                best_step = step + 1;
                best_snapshot.resize(ps.size());
                for (size_t i = 0; i < ps.size(); ++i) best_snapshot[i] = ps[i]->v;
            }
            if (patience > 0 && step + 1 - best_step >= patience) {
                printf("\n  early stop: no improvement for %d steps\n", patience);
                break;
            }
        }

        if ((step % log_every == 0) || (step == steps - 1) || val_loss >= 0.0f) {
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            char line[320];
            int k = snprintf(line, sizeof(line),
                             "  step %4d/%d | loss %.3f | ppl %6.1f | lr %.2e | spikes %.1f%%",
                             step + 1, steps, last_loss, expf(last_loss), lr_at(step),
                             100.0f * last_rate);
            if (val_loss >= 0.0f)
                k += snprintf(line + k, sizeof(line) - k, " | val %.3f (%.2f bits/byte)", val_loss,
                              val_loss / 0.6931472f);
            snprintf(line + k, sizeof(line) - k, " | %4.0f tok/s",
                     tokens_seen / std::max(1e-6, secs));
            printf("%s\n", line);
            fflush(stdout);
        }
    }

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("\n  done in %.1fs (%d steps, %.0f tokens seen, %.2f bits/byte train)\n", secs,
           steps_done, tokens_seen, last_loss / 0.6931472f);
    if (have_val && best_val < 1e9f && !best_snapshot.empty()) {
        for (size_t i = 0; i < ps.size(); ++i) ps[i]->v = best_snapshot[i];
        printf("  restored the best weights: val %.3f nats (%.2f bits/byte) at step %d\n", best_val,
               best_val / 0.6931472f, best_step);
    }

    char note[256];
    snprintf(note, sizeof(note), "snn corpus=%s steps=%d hidden=%d layers=%d loss=%.4f", 
             path.c_str(), steps_done, sc.hidden, sc.n_layer, last_loss);
    if (!model.save(out, note)) {
        fprintf(stderr, "luax: could not write '%s'\n", out.c_str());
        return 1;
    }
    printf("  saved %s (%s)\n", out.c_str(),
           human_bytes((double)model.num_params() * 4 + 64).c_str());

    if (do_sample) {
        std::mt19937 srng(seed + 1);
        const std::vector<int> sample = model.generate({'\n'}, 160, 0.8f, 40, srng);
        printf("\n  sample:\n  ----------------------------------------\n  ");
        for (char ch : ByteTokenizer::decode(sample)) {
            putchar(ch);
            if (ch == '\n') printf("  ");
        }
        printf("\n  ----------------------------------------\n");
    }
    return 0;
}

int snn_prompt(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"model", "len", "temp", "topk", "seed", "dream", "blank"});

    const std::string model_path = a.str("model", "snn.bin");
    const int len = a.i("len", 240);
    const float temp = a.f("temp", 0.85f);
    const int topk = a.i("topk", 40);
    const uint32_t seed = (uint32_t)a.i("seed", 7);

    std::string prompt;
    for (size_t i = 0; i < a.pos.size(); ++i) {
        if (i) prompt += " ";
        prompt += a.pos[i];
    }

    SpikingLM model;
    std::string note;
    if (!model.load(model_path, &note)) {
        fprintf(stderr, "luax: could not load '%s'.\n", model_path.c_str());
        fprintf(stderr, "      train one first: ./llm snn train data/tiny.txt\n");
        return 1;
    }
    fprintf(stderr, "luax snn: %d LIF layers x %d neurons, beta %.2f theta %.2f (%zu params)%s%s\n",
            model.cfg.n_layer, model.cfg.hidden, model.cfg.beta, model.cfg.theta,
            model.num_params(), note.empty() ? "" : " | ", note.c_str());

    // --dream: cut the sensory input and let the network talk to itself.
    // Nothing it "sees" drives it; the bytes below come out of spontaneous
    // activity plus the readout.
    const bool dream = a.has("dream");
    if (dream)
        fprintf(stderr, "luax snn: dreaming (input cut, sampling from spontaneous activity)\n");

    std::mt19937 rng(seed);
    // a model trained with a silent gap is asked its question with the same gap
    const int gap = a.has("blank") ? a.i("blank", model.cfg.blank) : model.cfg.blank;
    const std::vector<int> out =
        model.generate(dream ? std::vector<int>() : ByteTokenizer::encode(prompt), len, temp, topk,
                       rng, dream ? 0.0f : 1.0f, dream ? 0 : gap);
    printf("%s\n", ByteTokenizer::decode(out).c_str());
    return 0;
}

int snn_eval(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"model", "stride", "skip", "limit"});

    if (a.pos.empty()) {
        fprintf(stderr, "luax: snn eval needs a text file\n");
        return 2;
    }
    const std::string path = a.pos[0];
    bool ok = false;
    const std::string text = read_file(path, &ok);
    if (!ok) {
        fprintf(stderr, "luax: cannot read '%s'\n", path.c_str());
        return 1;
    }

    SpikingLM model;
    if (!model.load(a.str("model", "snn.bin"))) {
        fprintf(stderr, "luax: could not load model\n");
        return 1;
    }
    const int V = model.cfg.vocab;
    const int ctx = a.i("ctx", 64);

    const int begin = std::max(0, a.i("skip", 0));
    int end = std::min(a.i("limit", (int)text.size()), (int)text.size());
    if (end - begin < 2) {
        fprintf(stderr, "luax: nothing to evaluate\n");
        return 1;
    }
    std::vector<int> tokens = ByteTokenizer::encode(text);
    tokens = std::vector<int>(tokens.begin() + begin, tokens.begin() + end);
    const int n = (int)tokens.size();

    int stride = a.i("stride", 0);
    if (stride <= 0) stride = std::max(1, (n - 1) / 2000);

    double ce = 0.0;
    long count = 0, top1 = 0, top5 = 0;
    double rate_sum = 0.0;
    long rate_n = 0;
    for (int i = 0; i + 1 < n; i += stride) {
        const int start = std::max(0, i + 1 - ctx);
        const int T = i + 1 - start;
        model.forward(tokens.data() + start, 1, T);
        const float* lg = model.cache.logits.data() + (size_t)(T - 1) * V;
        const int tgt = tokens[i + 1];

        float mx = -1e30f;
        for (int v = 0; v < V; ++v) mx = std::max(mx, lg[v]);
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
        ce += (mx + std::log(sum)) - (double)lg[tgt];

        int rank = 1;
        for (int v = 0; v < V; ++v)
            if (lg[v] > lg[tgt]) ++rank;
        if (rank == 1) ++top1;
        if (rank <= 5) ++top5;
        ++count;

        const std::vector<float> rates = model.firing_rate();
        for (float r : rates) rate_sum += r;
        rate_n += (long)rates.size();
    }
    if (count == 0) {
        fprintf(stderr, "luax: nothing to evaluate\n");
        return 1;
    }
    const double mean_ce = ce / (double)count;
    printf("file        %s\n", path.c_str());
    if (begin > 0 || end < (int)text.size()) printf("range       bytes %d..%d\n", begin, end);
    printf("predicted   %ld tokens, context %d (stride %d)\n", count, ctx, stride);
    printf("loss        %.4f nats\n", mean_ce);
    printf("bits/byte   %.4f\n", mean_ce / 0.6931472);
    printf("perplexity  %.2f\n", std::exp(mean_ce));
    printf("top-1       %.1f%%  (%ld/%ld)\n", 100.0 * (double)top1 / (double)count, top1, count);
    printf("top-5       %.1f%%  (%ld/%ld)\n", 100.0 * (double)top5 / (double)count, top5, count);
    printf("spikes      %.1f%% of neurons fire per step\n",
           rate_n ? 100.0 * rate_sum / (double)rate_n : 0.0);
    return 0;
}

int snn_info(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"model"});
    const std::string model_path = a.str("model", a.pos.empty() ? "snn.bin" : a.pos[0]);

    SpikingLM model;
    std::string note;
    if (!model.load(model_path, &note)) {
        fprintf(stderr, "luax: could not load '%s'\n", model_path.c_str());
        return 1;
    }
    printf("checkpoint  %s\n", model_path.c_str());
    printf("type        spiking (recurrent LIF, surrogate gradients)\n");
    printf("layers      %d\n", model.cfg.n_layer);
    printf("neurons     %d per layer\n", model.cfg.hidden);
    printf("beta        %.2f (membrane leak)\n", model.cfg.beta);
    printf("theta       %.2f (firing threshold)\n", model.cfg.theta);
    printf("vocab       %d (byte level)\n", model.cfg.vocab);
    printf("params      %zu (%s fp32)\n", model.num_params(),
           human_bytes((double)model.num_params() * 4).c_str());
    if (!model.cfg.soft) printf("inference   binary spikes\n");
    else printf("inference   soft spikes (debug mode)\n");
    if (!note.empty()) printf("trained     %s\n", note.c_str());
    return 0;
}

// ---------------------------------------------------------------------------
// ./llm snn stats — does this network behave like a piece of tissue?
//
// Measurements, all standard in the neuroscience literature:
//   • firing statistics: rates, excitatory/inhibitory balance, irregularity (CV)
//   • rhythm: the power spectrum of the population rate
//   • criticality: cut the sensory input and watch what the network does on its
//     own — does activity die, persist, or explode? (branching ratio, decay
//     time, avalanche size/duration distributions)
//   • a gain sweep, which is the cheapest way to see the same weights cross
//     from "dies when you stop talking to it" to "cannot be stopped"
// plus an energy estimate, the one number neuromorphic hardware exists to make
// small.
// ---------------------------------------------------------------------------
namespace {

struct Probe {
    std::vector<double> driven_A, silent_A;
    std::vector<std::vector<double>> neuron_fires;
    std::vector<int> av_size, av_dur;
    double driven_rate = 0.0;  // spikes per step, all layers
    double cv = 0.0;
    double sigma = 0.0, sigma_err = 0.0;
    double tau = 0.0;
    int last_active = 0;
    bool sustained = false;

    void finish(int silent) {
        // NOTE: sigma is accumulated per trial (see run_probe); computing it on
        // the trial-averaged trace silently gives 1.00 +/- 0.00, because
        // averaging over trials flattens every fluctuation.
        double mean = 0.0;
        for (double x : driven_A) mean += x;
        mean /= (double)std::max<size_t>(1, driven_A.size());
        double var = 0.0;
        for (double x : driven_A) var += (x - mean) * (x - mean);
        var /= (double)std::max<size_t>(1, driven_A.size());
        driven_rate = mean;
        cv = mean > 0 ? std::sqrt(var) / mean : 0.0;

        last_active = silent - 1;
        while (last_active > 0 && silent_A[(size_t)last_active] < 0.05) --last_active;
        sustained = last_active >= silent - 2 && silent_A.empty() == false &&
                    silent_A[0] > 1.0;

        // exponential decay fit over the steps that still have activity
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int m = 0;
        for (int t = 0; t <= last_active && t < silent; ++t) {
            if (silent_A[(size_t)t] <= 0.05) continue;
            const double y = std::log(silent_A[(size_t)t]);
            sx += t;
            sy += y;
            sxx += (double)t * t;
            sxy += t * y;
            ++m;
        }
        tau = 0.0;
        if (m > 2 && !sustained) {
            const double denom = m * sxx - sx * sx;
            if (std::fabs(denom) > 1e-9) {
                const double slope = (m * sxy - sx * sy) / denom;
                if (slope < -1e-6) tau = -1.0 / slope;
            }
        }

    }
};

// Drive the network with text for `warmup` steps, then cut the input and watch.
static Probe run_probe(SpikingLM& m, const std::vector<int>& text, int trials, int warmup,
                       int silent, uint32_t seed, int begin) {
    const int H = m.cfg.hidden, L = m.cfg.n_layer;
    const int T = warmup + silent;
    Probe pr;
    pr.neuron_fires.assign((size_t)L, std::vector<double>((size_t)H, 0.0));
    pr.silent_A.assign((size_t)silent, 0.0);

    std::vector<uint8_t> drive((size_t)T, 1);
    for (int t = warmup; t < T; ++t) drive[(size_t)t] = 0;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(begin, (int)text.size() - T - 2);

    double ratio_sum = 0.0, ratio_sq = 0.0;
    int ratio_n = 0;
    std::vector<double> trial_A((size_t)silent, 0.0);

    for (int trial = 0; trial < trials; ++trial) {
        const int start = pick(rng);
        m.forward(text.data() + start, 1, T, drive.data());
        for (int t = 0; t < T; ++t) {
            double A = 0.0;
            for (int l = 0; l < L; ++l) {
                const float* srow = m.cache.s[l].data() + (size_t)t * H;
                for (int h = 0; h < H; ++h) {
                    A += srow[h];
                    if (t < warmup) pr.neuron_fires[(size_t)l][(size_t)h] += srow[h];
                }
            }
            if (t < warmup) {
                pr.driven_A.push_back(A);
            } else {
                pr.silent_A[(size_t)(t - warmup)] += A / (double)trials;
                trial_A[(size_t)(t - warmup)] = A;
            }
        }
        // branching ratio, per trial: A_{t+1}/A_t wherever the network is alive
        for (int t = 1; t < silent; ++t) {
            if (trial_A[(size_t)t - 1] <= 0.05) continue;
            const double r = trial_A[(size_t)t] / trial_A[(size_t)t - 1];
            ratio_sum += r;
            ratio_sq += r * r;
            ++ratio_n;
        }

        int size = 0, dur = 0;
        for (int t = 0; t < silent; ++t) {
            double A = 0.0;
            for (int l = 0; l < L; ++l) {
                const float* srow = m.cache.s[l].data() + (size_t)(warmup + t) * H;
                for (int h = 0; h < H; ++h) A += srow[h];
            }
            if (A > 0.0) {
                size += (int)A;
                ++dur;
            } else if (dur > 0) {
                pr.av_size.push_back(size);
                pr.av_dur.push_back(dur);
                size = 0;
                dur = 0;
            }
        }
        if (dur > 0) {
            pr.av_size.push_back(size);
            pr.av_dur.push_back(dur);
        }
    }
    pr.finish(silent);
    if (ratio_n > 1) {
        pr.sigma = ratio_sum / (double)ratio_n;
        const double sd = std::sqrt(std::max(0.0, ratio_sq / (double)ratio_n - pr.sigma * pr.sigma));
        pr.sigma_err = sd / std::sqrt((double)ratio_n);
    }
    return pr;
}

// Slope of a log-log histogram: counts ~ value^-alpha
static double avalanche_exponent(const std::vector<int>& vals, double* r2) {
    int mx = 1;
    for (int v : vals) mx = std::max(mx, v);
    const int nb = 8;
    std::vector<double> bin((size_t)nb, 0.0);
    for (int v : vals)
        bin[(size_t)std::min(nb - 1, (int)((double)(v - 1) / (double)std::max(1, mx) * nb))] += 1.0;

    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int n = 0;
    for (int b = 0; b < nb; ++b) {
        if (bin[(size_t)b] < 3) continue;
        const double x = std::log((double)b + 1.5);
        const double y = std::log(bin[(size_t)b]);
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        ++n;
    }
    *r2 = 0.0;
    if (n < 3) return 0.0;
    const double denom = n * sxx - sx * sx;
    if (std::fabs(denom) < 1e-9) return 0.0;
    const double slope = (n * sxy - sx * sy) / denom;
    const double c = (sy - slope * sx) / n;
    const double ybar = sy / n;
    double ss_res = 0, ss_tot = 0;
    for (int b = 0; b < nb; ++b) {
        if (bin[(size_t)b] < 3) continue;
        const double x = std::log((double)b + 1.5);
        const double pred = c + slope * x;
        const double y = std::log(bin[(size_t)b]);
        ss_res += (y - pred) * (y - pred);
        ss_tot += (y - ybar) * (y - ybar);
    }
    if (ss_tot > 1e-12) *r2 = 1.0 - ss_res / ss_tot;
    return -slope;
}

}  // namespace

int snn_stats(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"model", "ctx", "trials", "warmup", "silent", "seed", "skip", "sweep"});

    SpikingLM model;
    const std::string model_path = a.str("model", "snn.bin");
    if (!model.load(model_path)) {
        fprintf(stderr, "luax: could not load '%s'\n", model_path.c_str());
        return 1;
    }
    const SpikingConfig c = model.cfg;
    const int H = c.hidden, L = c.n_layer;

    const int trials = a.i("trials", 24);
    const int warmup = a.i("ctx", 256);
    const int silent = a.i("silent", 192);
    const uint32_t seed = (uint32_t)a.i("seed", 7);

    std::vector<int> text;
    std::string src = "synthetic bytes";
    if (!a.pos.empty()) {
        bool ok = false;
        const std::string raw = read_file(a.pos[0], &ok);
        if (!ok) {
            fprintf(stderr, "luax: cannot read '%s'\n", a.pos[0].c_str());
            return 1;
        }
        text.assign(raw.begin(), raw.end());
        src = a.pos[0];
    } else {
        std::mt19937 rng(seed);
        text.resize(200000);
        for (size_t i = 0; i < text.size(); ++i) text[i] = (int)(rng() % 26) + 'a';
    }
    const int begin = std::max(0, a.i("skip", 0));
    if ((int)text.size() - begin < warmup + silent + 2) {
        fprintf(stderr, "luax: corpus too small for a %d + %d step protocol\n", warmup, silent);
        return 1;
    }

    const Probe pr = run_probe(model, text, trials, warmup, silent, seed, begin);

    int n_inh = 0;
    for (const SpLayer& Lp : model.layers)
        for (uint8_t v : Lp.inhib) n_inh += v ? 1 : 0;
    printf("brain state   %s\n", model_path.c_str());
    printf("dynamics      %d LIF layers x %d neurons, beta %.2f, theta %.2f, gain %.2f\n", L, H,
           c.beta, c.theta, c.gain);
    if (c.adapt > 0.0f)
        printf("adaptation    alpha %.2f, rho %.2f (spike-frequency adaptation on)\n", c.adapt,
               c.adapt_rho);
    printf("populations   %d excitatory / %d inhibitory (%.0f%% I)%s\n", L * H - n_inh, n_inh,
           100.0 * (double)n_inh / (double)(L * H), c.dale ? ", Dale's law enforced" : "");
    printf("stimulus      %s, %d trials of %d driven + %d silent steps\n\n", src.c_str(), trials,
           warmup, silent);

    // ---- firing statistics -------------------------------------------------
    printf("firing\n");
    for (int l = 0; l < L; ++l) {
        double e_sum = 0, i_sum = 0;
        int e_n = 0, i_n = 0, quiet = 0;
        for (int h = 0; h < H; ++h) {
            const double r = pr.neuron_fires[(size_t)l][(size_t)h] /
                             (double)std::max(1L, (long)trials * warmup);
            if (model.layers[(size_t)l].inhib[(size_t)h]) {
                i_sum += r;
                ++i_n;
            } else {
                e_sum += r;
                ++e_n;
            }
            if (r < 1e-4) ++quiet;
        }
        printf("  layer %-8d %5.1f%% of neurons spike", l, 100.0 * (e_sum + i_sum) / (double)H);
        if (i_n) printf("   E %5.1f%%   I %5.1f%%", 100.0 * (e_n ? e_sum / e_n : 0.0),
                        100.0 * i_sum / i_n);
        printf("   silent %2d/%d\n", quiet, H);
    }
    printf("  population %.1f spikes per step, CV %.2f (0 = metronome, 1 = Poisson)\n",
           pr.driven_rate, pr.cv);

    // ---- rhythm: power spectrum of the population rate ---------------------
    const int nfft = (int)pr.driven_A.size();
    int peak_bin = 0;
    double peak_power = 0.0, mean_power = 0.0;
    {
        // detrend with a running mean: otherwise "the dominant frequency" is
        // just the slow ramp of activity across the window
        std::vector<double> det((size_t)nfft, 0.0);
        const int half = 7;
        for (int t = 0; t < nfft; ++t) {
            double acc = 0.0;
            int n = 0;
            for (int u = std::max(0, t - half); u <= std::min(nfft - 1, t + half); ++u) {
                acc += pr.driven_A[(size_t)u];
                ++n;
            }
            det[(size_t)t] = pr.driven_A[(size_t)t] - acc / (double)n;
        }
        for (int k = 2; k < nfft / 2; ++k) {
            double sr = 0.0, si = 0.0;
            for (int t = 0; t < nfft; ++t) {
                const double ang = -2.0 * 3.14159265358979 * (double)k * (double)t / (double)nfft;
                sr += det[(size_t)t] * std::cos(ang);
                si += det[(size_t)t] * std::sin(ang);
            }
            const double p = sr * sr + si * si;
            mean_power += p;
            if (p > peak_power) {
                peak_power = p;
                peak_bin = k;
            }
        }
        mean_power /= (double)std::max(1, nfft / 2 - 2);
    }
    const double f_cycles = (double)peak_bin / (double)nfft;
    printf("\nrhythm\n");
    printf("  dominant frequency %.4f cycles/step", f_cycles);
    if (f_cycles > 0) printf("  (= %.1f Hz if a step is 10 ms)", 100.0 * f_cycles);
    printf("\n  peak power %.1fx the average of the spectrum\n",
           mean_power > 0 ? peak_power / mean_power : 0.0);

    // ---- criticality: cut the input ----------------------------------------
    printf("\ncriticality (input cut after %d steps)\n", warmup);
    printf("  activity right after the cut  %.1f spikes/step\n", pr.silent_A.empty() ? 0.0 : pr.silent_A[0]);
    if (pr.sustained)
        printf("  decay time constant           none: activity persists, the network has an\n"
               "                                intrinsic up state (spontaneous activity)\n");
    else
        printf("  decay time constant           %.1f steps%s\n", pr.tau,
               pr.last_active < silent - 2 ? "  (activity died out)" : "");
    if (pr.sigma > 0)
        printf("  branching ratio sigma         %.2f +/- %.2f  (1 = critical, <1 dies, >1 grows)\n",
               pr.sigma, pr.sigma_err);
    if ((int)pr.av_size.size() >= 20 && !pr.sustained) {
        double r2s = 0, r2d = 0;
        const double alpha = avalanche_exponent(pr.av_size, &r2s);
        const double beta = avalanche_exponent(pr.av_dur, &r2d);
        printf("  avalanches                    n = %zu, size exponent %.2f (R^2 %.2f), "
               "duration exponent %.2f (R^2 %.2f)\n",
               pr.av_size.size(), alpha, r2s, beta, r2d);
    } else {
        printf("  avalanches                    not measurable: only %zu avalanches, because the "
               "network\n                                never goes silent between them\n",
               pr.av_size.size());
    }

    // ---- the same weights, swept across the bifurcation --------------------
    const std::vector<float> gains = {0.1f, 0.25f, 0.4f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f};
    printf("\ngain sweep (same synapses, only the neuromodulatory gain changes)\n");
    printf("  %-6s %12s %12s %14s  %s\n", "gain", "driven rate", "sigma", "after the cut", "");
    for (float g : gains) {
        SpikingLM probe_model;
        probe_model.load(model_path);
        probe_model.cfg.gain = g;
        const Probe q = run_probe(probe_model, text, std::max(6, trials / 2), warmup, silent, seed,
                                  begin);
        char verdict[64];
        if (q.sustained)
            snprintf(verdict, sizeof(verdict), "keeps firing");
        else if (q.last_active <= 1)
            snprintf(verdict, sizeof(verdict), "dies at once");
        else
            snprintf(verdict, sizeof(verdict), "decays in ~%.0f steps", q.tau);
        printf("  %-6.2f %11.1f%% %11.2f  %s\n", g, 100.0 * q.driven_rate / (double)(L * H), q.sigma,
               verdict);
    }

    // ---- energy ------------------------------------------------------------
    // Two constants, because the honest answer is a range: ~1 pJ is what
    // event-driven silicon costs in the best published cases, ~24 pJ is what
    // Loihi 1 actually costs per synaptic event.
    const double spike_energy_best = pr.driven_rate * 0.9;
    const double spike_energy_real = pr.driven_rate * 24.0;
    const double dense_macs = 2.0 * 875264.0;         // the round-2 transformer, per byte
    const double dense_energy = dense_macs * 4.6e-3;  // nJ per byte at 4.6 pJ per MAC (45 nm)
    printf("\nenergy (estimate, not measured on silicon)\n");
    printf("  spikes            %.1f per byte  (%.0f%% of all neurons per step)\n", pr.driven_rate,
           100.0 * pr.driven_rate / (double)(L * H));
    printf("  spiking           %.0f pJ/byte at 0.9 pJ per spike (best case), %.0f pJ/byte at\n"
           "                    24 pJ per spike (Loihi 1's measured cost per synaptic event)\n",
           spike_energy_best, spike_energy_real);
    printf("  transformer       %.0f nJ/byte  at %.0f MACs x 4.6 pJ  (%.0fx to %.0fx more)\n",
           dense_energy, dense_macs, dense_energy * 1000.0 / std::max(1e-9, spike_energy_best),
           dense_energy * 1000.0 / std::max(1e-9, spike_energy_real));
    return 0;
}

// ---------------------------------------------------------------------------
// ./llm snn qa — ask the model questions and mark its answers
//
// The test file is one question per line:
//
//     what is a dog?\ta dog is an animal.\tretrieve_seen:animal
//
// Each question is fed as a prompt, the model answers greedily (temperature 0),
// and the text up to the first full stop is compared with the expected answer.
// Accuracy is reported per tag, because the interesting number is the gap
// between questions about subjects whose questions appeared in training
// ("seen") and subjects that only ever appeared in statements ("heldout").
// ---------------------------------------------------------------------------
// The answers this project's concept corpus can produce. `--candidates FILE`
// overrides it; tools/make_concepts.py writes one answer per line so that a
// corpus with more categories gets a candidate set of the right size.
static std::vector<std::string> load_candidates(const Args& a) {
    std::vector<std::string> out;
    const std::string path = a.str("candidates", "");
    if (!path.empty()) {
        bool ok = false;
        const std::string raw = read_file(path, &ok);
        if (!ok) {
            fprintf(stderr, "luax: cannot read candidates '%s'\n", path.c_str());
            return out;
        }
        size_t pos = 0;
        while (pos <= raw.size()) {
            size_t nl = raw.find('\n', pos);
            if (nl == std::string::npos) nl = raw.size();
            std::string line = raw.substr(pos, nl - pos);
            pos = nl + 1;
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty()) out.push_back(line);
        }
        return out;
    }
    return {"an animal.", "a fruit.", "a colour.", "a number.", "a vehicle.", "a body part.",
            "yes.", "no."};
}

// Multiple-choice scoring. Greedy sampling is the wrong instrument on a small
// model: it collapses to the most frequent byte and reports 0% even when the
// conditional distribution is right. Instead, teacher-force the model on
// "prompt + candidate" and sum the log-probability it assigns to the candidate
// bytes; the candidate it likes best is its answer. That is a direct test of
// what the network knows, independent of whether sampling can walk it out.
static int score_qa_choices(const std::string& test_path, const std::string& label,
                            const std::vector<std::string>& candidates,
                            const std::function<double(const std::string&, const std::string&)>& logprob,
                            bool show) {
    bool ok = false;
    const std::string raw = read_file(test_path, &ok);
    if (!ok) {
        fprintf(stderr, "luax: cannot read '%s'\n", test_path.c_str());
        return 1;
    }

    std::map<std::string, std::pair<int, int>> by_tag;
    int correct = 0, total = 0;
    double margin_sum = 0.0;

    size_t pos = 0;
    while (pos <= raw.size()) {
        size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) nl = raw.size();
        const std::string line = raw.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.empty()) continue;
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        const size_t t2 = line.find('\t', t1 + 1);
        const std::string question = line.substr(0, t1);
        const std::string expected = line.substr(t1 + 1, (t2 == std::string::npos ? line.size() : t2) - t1 - 1);
        const std::string tag = t2 == std::string::npos ? "?" : line.substr(t2 + 1);

        std::string prompt = question;
        if (prompt.empty() || prompt.back() != ' ') prompt += ' ';

        double best = -1e30, second = -1e30;
        std::string picked;
        for (const std::string& c : candidates) {
            const double lp = logprob(prompt, c);
            if (lp > best) {
                second = best;
                best = lp;
                picked = c;
            } else if (lp > second) {
                second = lp;
            }
        }

        auto norm = [](std::string x) {
            for (char& c : x) c = (char)std::tolower((unsigned char)c);
            while (!x.empty() && (x.back() == ' ' || x.back() == '\n')) x.pop_back();
            if (!x.empty() && x.back() != '.') x += '.';
            return x;
        };
        const bool hit = norm(picked) == norm(expected);
        correct += hit ? 1 : 0;
        ++total;
        margin_sum += best - second;

        std::string group = tag;
        const size_t colon = group.find(':');
        if (colon != std::string::npos) group = group.substr(0, colon);
        auto& cell = by_tag[group];
        cell.second += 1;
        cell.first += hit ? 1 : 0;

        if (show)
            printf("%s  %-30s -> %-18s %s\n", hit ? "ok  " : "MISS", question.c_str(), picked.c_str(),
                   hit ? "" : ("expected: " + expected).c_str());
    }

    printf("\n%s: %d/%d correct (%.0f%%), mean margin %.2f nats\n", label.c_str(), correct, total,
           total ? 100.0 * (double)correct / (double)total : 0.0, total ? margin_sum / total : 0.0);
    for (const auto& kv : by_tag)
        printf("  %-18s %3d/%-3d  %5.0f%%\n", kv.first.c_str(), kv.second.first, kv.second.second,
               kv.second.second ? 100.0 * (double)kv.second.first / (double)kv.second.second : 0.0);
    return 0;
}

// Shared by `./llm qa` and `./llm snn qa`: read the test file, ask, mark.
// `answer(prompt)` returns the model's continuation *including* the prompt
// bytes, because that is what both generate() calls produce.
static int score_qa(const std::string& test_path, const std::string& label, int max_new, bool show,
                    const std::function<std::string(const std::string&)>& answer) {
    bool ok = false;
    const std::string raw = read_file(test_path, &ok);
    if (!ok) {
        fprintf(stderr, "luax: cannot read '%s'\n", test_path.c_str());
        return 1;
    }

    std::map<std::string, std::pair<int, int>> by_tag;
    int correct = 0, total = 0;
    size_t pos = 0;
    while (pos <= raw.size()) {
        size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) nl = raw.size();
        const std::string line = raw.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.empty()) continue;

        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        const size_t t2 = line.find('\t', t1 + 1);
        const std::string question = line.substr(0, t1);
        const std::string expected = line.substr(t1 + 1, (t2 == std::string::npos ? line.size() : t2) - t1 - 1);
        const std::string tag = t2 == std::string::npos ? "?" : line.substr(t2 + 1);

        // the model reads the question followed by a space, as in training
        std::string prompt = question;
        if (prompt.empty() || prompt.back() != ' ') prompt += ' ';

        std::string got = answer(prompt);
        if (got.size() >= prompt.size() && got.compare(0, prompt.size(), prompt) == 0)
            got = got.substr(prompt.size());

        // cut at the first sentence end: "yes." / "an animal."
        const size_t dot = got.find('.');
        if (dot != std::string::npos) got = got.substr(0, dot + 1);
        while (!got.empty() && (got.back() == '\n' || got.back() == ' ')) got.pop_back();

        auto norm = [](std::string x) {
            for (char& c : x) c = (char)std::tolower((unsigned char)c);
            while (!x.empty() && (x.back() == ' ' || x.back() == '\n')) x.pop_back();
            if (!x.empty() && x.back() != '.') x += '.';
            return x;
        };
        const bool hit = !got.empty() && norm(got) == norm(expected);
        correct += hit ? 1 : 0;
        ++total;

        std::string group = tag;  // "retrieve_heldout:animal" -> "retrieve_heldout"
        const size_t colon = group.find(':');
        if (colon != std::string::npos) group = group.substr(0, colon);
        auto& cell = by_tag[group];
        cell.second += 1;
        cell.first += hit ? 1 : 0;

        if (show)
            printf("%s  %-34s -> %-30s %s\n", hit ? "ok  " : "MISS", question.c_str(), got.c_str(),
                   hit ? "" : ("expected: " + expected).c_str());
    }

    printf("\n%s: %d/%d answered correctly (%.0f%%)\n", label.c_str(), correct, total,
           total ? 100.0 * (double)correct / (double)total : 0.0);
    for (const auto& kv : by_tag)
        printf("  %-18s %3d/%-3d  %5.0f%%\n", kv.first.c_str(), kv.second.first, kv.second.second,
               kv.second.second ? 100.0 * (double)kv.second.first / (double)kv.second.second : 0.0);
    return 0;
}

int snn_qa(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"model", "len", "show", "sample", "candidates", "blank", "debias"});

    SpikingLM model;
    const std::string model_path = a.str("model", "snn.bin");
    if (!model.load(model_path)) {
        fprintf(stderr, "luax: could not load '%s'\n", model_path.c_str());
        return 1;
    }
    if (a.pos.empty()) {
        fprintf(stderr, "luax: snn qa needs a test file, e.g. data/concepts_test.txt\n");
        return 2;
    }
    if (a.has("blank")) model.cfg.blank = a.i("blank", 0);
    if (model.cfg.blank > 0 || model.cfg.substeps > 1)
        fprintf(stderr, "luax snn qa: %d silent tick(s) between cue and answer, %d tick(s) per byte\n",
                model.cfg.blank, model.cfg.substeps);
    const int max_new = a.i("len", 40);
    std::mt19937 rng(1234);
    if (a.has("sample"))
        return score_qa(a.pos[0], model_path, max_new, a.has("show"), [&](const std::string& prompt) {
            std::vector<int> out = model.generate(ByteTokenizer::encode(prompt), max_new, 0.0f, 0,
                                                  rng, 1.0f, model.cfg.blank);
            return ByteTokenizer::decode(out);
        });

    // Round 11: --debias subtracts the *cue-free* score of the same answer, which
    // is the marginal shortcut measured directly. The diagnosis from round 10 was
    // that a model trained with a gap answers from the answer distribution rather
    // than the cue: logp(answer | cue) and logp(answer) were nearly the same
    // number, so the ranking was decided by which categories are popular.
    // Subtracting the second from the first leaves only what the cue contributed.
    // It is cached per candidate (the cue-free score does not depend on the cue),
    // so it costs one extra pass per distinct answer, once.
    const float debias = a.f("debias", 0.0f);
    std::map<std::string, double> cueless;
    std::mutex cueless_mu;
    std::function<double(const std::string&, const std::string&)> raw;

    // Teacher-force the candidate on the same tick layout `fit` used: the cue,
    // the silent gap (if the model was trained with one) and then the bytes.
    const int V = model.cfg.vocab;
    raw = [&](const std::string& prompt, const std::string& cand) {
        const PairTicks pt = layout_pair(model.cfg, prompt, cand);
        const int T = (int)pt.chars.size();
        std::vector<int> ids((size_t)T);
        for (int t = 0; t < T; ++t) ids[(size_t)t] = (unsigned char)pt.chars[(size_t)t];
        model.forward(ids.data(), 1, T, pt.drive.data());
        double lp = 0.0;
        for (int t = 1; t < T; ++t) {
            if (!pt.ans_start[(size_t)t] || !pt.ans_end[(size_t)(t - 1)]) continue;
            const float* lg = model.cache.logits.data() + (size_t)(t - 1) * V;
            double mx = -1e30, sum = 0.0;
            for (int v = 0; v < V; ++v) mx = std::max(mx, (double)lg[v]);
            for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
            lp += (double)lg[ids[(size_t)t]] - (mx + std::log(sum));
        }
        return lp;
    };
    auto logprob = [&](const std::string& prompt, const std::string& cand) -> double {
        double lp = raw(prompt, cand);
        if (debias > 0.0f) {
            std::lock_guard<std::mutex> lk(cueless_mu);
            auto it = cueless.find(cand);
            if (it == cueless.end())
                it = cueless.emplace(cand, raw("", cand)).first;  // cue removed
            lp -= (double)debias * it->second;
        }
        return lp;
    };
    const std::vector<std::string> cands = load_candidates(a);
    if (cands.empty()) return 2;
    return score_qa_choices(a.pos[0], model_path, cands, logprob, a.has("show"));
}

// ---------------------------------------------------------------------------
// ./llm snn encode — dump the population code for each line of a file
//
// One line per input line: "label<TAB>v1,v2,..." where the vector is the mean
// filtered spike rate of every neuron in the chosen layer while reading the
// text. tools/concept_probe.py turns that into the clustering numbers.
// ---------------------------------------------------------------------------
int snn_encode(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"model", "layer"});

    SpikingLM model;
    const std::string model_path = a.str("model", "snn.bin");
    if (!model.load(model_path)) {
        fprintf(stderr, "luax: could not load '%s'\n", model_path.c_str());
        return 1;
    }
    if (a.pos.empty()) {
        fprintf(stderr, "luax: snn encode needs a file of lines\n");
        return 2;
    }
    bool ok = false;
    const std::string raw = read_file(a.pos[0], &ok);
    if (!ok) {
        fprintf(stderr, "luax: cannot read '%s'\n", a.pos[0].c_str());
        return 1;
    }
    const int L = model.cfg.n_layer, H = model.cfg.hidden;
    const int layer = std::max(0, std::min(L - 1, a.i("layer", L - 1)));

    size_t pos = 0;
    while (pos <= raw.size()) {
        size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) nl = raw.size();
        const std::string line = raw.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.empty()) continue;

        std::string label = line, text = line;
        const size_t tab = line.find('\t');
        if (tab != std::string::npos) {
            label = line.substr(0, tab);
            text = line.substr(tab + 1);
        }
        if (text.empty()) continue;

        std::vector<int> idx = ByteTokenizer::encode(text);
        if (model.cfg.substeps > 1) {  // the model reads ticks, not bytes
            std::vector<int> ticks;
            ticks.reserve(idx.size() * (size_t)model.cfg.substeps);
            for (int tok : idx)
                for (int k = 0; k < model.cfg.substeps; ++k) ticks.push_back(tok);
            idx.swap(ticks);
        }
        model.forward(idx.data(), 1, (int)idx.size());
        std::vector<double> mean((size_t)H, 0.0);
        for (int t = 0; t < (int)idx.size(); ++t) {
            const float* r = model.cache.r[(size_t)layer].data() + (size_t)t * H;
            for (int h = 0; h < H; ++h) mean[(size_t)h] += r[h];
        }
        printf("%s\t", label.c_str());
        for (int h = 0; h < H; ++h)
            printf("%.4f%c", mean[(size_t)h] / (double)idx.size(), h + 1 == H ? '\n' : ',');
    }
    return 0;
}

// ---------------------------------------------------------------------------
// ./llm snn noise — stochastic resonance, measured
//
// The membrane noise is not regularisation here: it is the signal. Take a
// *static* input (one byte held for every tick, so there is no temporal
// structure at all to be detected), turn the sensory gain down until the
// network barely fires, and ask how well two different held bytes can be told
// apart from the population response. At zero noise the difference is
// sub-threshold and d' is near zero. At enormous noise the response is
// dominated by the noise. In between — if this is a real effect and not a
// story — d' peaks.
//
// d' is the standard one: distance between the two mean population vectors,
// divided by their spread measured along the very direction that separates
// them (and averaged over trials). Chance level is d' = 0; d' = 1 is a weak
// but real separation.
// ---------------------------------------------------------------------------
int snn_noise(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"model", "sigmas", "trials", "ticks", "in-gain", "layer", "inputs",
                    "theta-scale", "gain"});
    (void)argc;
    (void)argv;

    SpikingLM model;
    const std::string model_path = a.str("model", "snn.bin");
    if (!model.load(model_path)) {
        fprintf(stderr, "luax: could not load '%s'\n", model_path.c_str());
        return 1;
    }
    const int H = model.cfg.hidden, L = model.cfg.n_layer;
    const int layer = std::max(0, std::min(L - 1, a.i("layer", L - 1)));
    const int T = a.i("ticks", 64);
    const int trials = a.i("trials", 8);
    const float in_gain = a.f("in-gain", 0.1f);
    const std::string inputs = a.str("inputs", "abcdefgh");

    std::vector<float> sigmas;
    {
        const std::string list = a.str("sigmas", "0,0.05,0.1,0.2,0.35,0.5,0.8,1.2");
        size_t pos = 0;
        while (pos <= list.size()) {
            size_t c = list.find(',', pos);
            if (c == std::string::npos) c = list.size();
            const std::string one = list.substr(pos, c - pos);
            if (!one.empty()) sigmas.push_back((float)atof(one.c_str()));
            pos = c + 1;
        }
    }
    if (sigmas.empty() || inputs.size() < 2) {
        fprintf(stderr, "luax: snn noise needs at least two --inputs and one sigma\n");
        return 2;
    }

    // The SR question only has an answer in a sub-threshold regime, and a model
    // trained on a task sits well above threshold. These overrides are the
    // probe's knobs, not part of the model: raise the threshold until the
    // static input alone produces almost nothing, then let noise do the work.
    model.cfg.input_gain = in_gain;
    model.cfg.noise = 0.0f;
    model.cfg.gain = a.f("gain", model.cfg.gain);
    // Thresholds are per-neuron tensors drawn at birth, not a config scalar, so
    // the probe scales them in place.
    const float theta_scale = a.f("theta-scale", 1.0f);
    if (theta_scale != 1.0f)
        for (SpLayer& Lp : model.layers)
            for (float& th : Lp.theta.v) th *= theta_scale;

    std::vector<int> idx((size_t)T, 0);
    std::vector<uint8_t> drive((size_t)T, 1);

    // one feature vector per (input, trial): the mean filtered spike rate of the
    // chosen layer over the second half of the trial, after the transient
    const int K = (int)inputs.size();
    auto feature = [&](int which, std::vector<float>* out) {
        const int tok = (unsigned char)inputs[(size_t)which];
        std::fill(idx.begin(), idx.end(), tok);
        model.forward(idx.data(), 1, T, drive.data());
        out->assign((size_t)H, 0.0f);
        const int from = T / 2;
        for (int t = from; t < T; ++t) {
            const float* r = model.cache.r[(size_t)layer].data() + (size_t)t * H;
            for (int h = 0; h < H; ++h) (*out)[(size_t)h] += r[h];
        }
        const float inv = 1.0f / (float)std::max(1, T - from);
        for (int h = 0; h < H; ++h) (*out)[(size_t)h] *= inv;
    };

    printf("luax snn noise: %s, layer %d, %d hidden, %d ticks, %d trial(s), input gain %.3f\n",
           model_path.c_str(), layer, H, T, trials, in_gain);
    printf("                 probe overrides: threshold x%.2f, gain %.2f\n", theta_scale,
           model.cfg.gain);
    printf("                 inputs \"%s\" held constant — a static stimulus with no timing to learn\n",
           inputs.c_str());
    printf("   sigma  spikes/tick   silence      d'     (pairwise, mean over %d pairs)\n",
           K * (K - 1) / 2);

    for (float sigma : sigmas) {
        model.cfg.noise = sigma;
        std::vector<std::vector<std::vector<float>>> f(
            (size_t)K, std::vector<std::vector<float>>((size_t)trials, std::vector<float>((size_t)H)));
        double rate = 0.0;
        long steps = 0;
        long quiet = 0;
        for (int k = 0; k < K; ++k)
            for (int r = 0; r < trials; ++r) {
                // the same draw for every sigma: only the amplitude changes
                model.noise_rng.seed((uint32_t)(1000 * (k + 1) + 17 * r + 1));
                feature(k, &f[(size_t)k][(size_t)r]);
                for (int t = 0; t < T; ++t) {
                    double sp = 0.0;
                    const float* s = model.cache.s[(size_t)layer].data() + (size_t)t * H;
                    for (int h = 0; h < H; ++h) sp += s[h] > 0.0f ? 1.0 : 0.0;
                    rate += sp / (double)H;
                    ++steps;
                    if (sp == 0.0) ++quiet;
                }
            }
        // mean feature per input, then pairwise d'
        std::vector<std::vector<float>> mu((size_t)K, std::vector<float>((size_t)H, 0.0f));
        for (int k = 0; k < K; ++k)
            for (int r = 0; r < trials; ++r)
                for (int h = 0; h < H; ++h)
                    mu[(size_t)k][(size_t)h] += f[(size_t)k][(size_t)r][(size_t)h] / (float)trials;

        double dsum = 0.0;
        int npair = 0;
        for (int i = 0; i < K; ++i)
            for (int j = i + 1; j < K; ++j) {
                std::vector<float> u((size_t)H, 0.0f);
                double norm2 = 0.0;
                for (int h = 0; h < H; ++h) {
                    u[(size_t)h] = mu[(size_t)i][(size_t)h] - mu[(size_t)j][(size_t)h];
                    norm2 += (double)u[(size_t)h] * u[(size_t)h];
                }
                const double delta = std::sqrt(norm2);
                if (delta < 1e-9) {  // indistinguishable means: d' = 0
                    ++npair;
                    continue;
                }
                for (int h = 0; h < H; ++h) u[(size_t)h] = (float)(u[(size_t)h] / delta);
                // spread of each class along the separating direction
                double va = 0.0, vb = 0.0;
                for (int r = 0; r < trials; ++r) {
                    double pa = 0.0, pb = 0.0;
                    for (int h = 0; h < H; ++h) {
                        pa += (double)u[(size_t)h] * f[(size_t)i][(size_t)r][(size_t)h];
                        pb += (double)u[(size_t)h] * f[(size_t)j][(size_t)r][(size_t)h];
                    }
                    va += (pa - 0.5 * delta) * (pa - 0.5 * delta);
                    vb += (pb + 0.5 * delta) * (pb + 0.5 * delta);
                }
                const double var = 0.5 * (va + vb) / (double)std::max(1, trials);
                dsum += delta / std::sqrt(var + 1e-12);
                ++npair;
            }
        printf("  %5.2f   %10.3f   %6.1f%%   %6.2f\n", sigma,
               rate / (double)std::max(1L, steps), 100.0 * (double)quiet / (double)std::max(1L, steps),
               npair ? dsum / npair : 0.0);
    }
    model.cfg.noise = 0.0f;
    return 0;
}

// ---------------------------------------------------------------------------
// ./llm snn fit — train the spiking network on the task instead of on a byte
// stream. Input is one pair per line:
//
//     what is a cow?	an animal.
//
// The question is context; only the answer bytes carry loss (forward_backward's
// mask). Training on raw text teaches the model to predict the *question* too,
// which is where most of its capacity went in round 5: on a corpus of 56
// subjects it could not answer a single one of 45 questions it had been trained
// on. This is the same network, the same data, a different objective.
// ---------------------------------------------------------------------------
int snn_fit(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"model", "out", "steps", "batch", "ctx", "lr", "clip", "warmup", "log-every",
                    "eval-every", "hidden", "layers", "beta", "theta", "adapt", "adapt-rho",
                    "inhibit", "dale", "gain", "homeo", "scaling", "target-rate", "sparsity",
                    "slope", "seed", "readout-tau", "patience", "lang", "brain", "no-sample",
                    "delay", "hetero", "connect", "clusters", "cluster-boost", "adapt-slow",
                    "adapt-rho-slow", "topdown", "substeps", "blank", "head", "head-units",
                    "head-dt", "head-decay", "blank-span", "nested", "noise", "astro", "astro-decay",
                    "astro-diffuse", "wta", "in-gain", "apoptosis-every", "apoptosis-frac"});

    if (a.pos.empty()) {
        fprintf(stderr, "luax: snn fit needs a question/answer file, e.g. data/concepts_qa.txt\n");
        return 2;
    }
    bool ok = false;
    const std::string raw = read_file(a.pos[0], &ok);
    if (!ok) {
        fprintf(stderr, "luax: cannot read '%s'\n", a.pos[0].c_str());
        return 1;
    }

    std::vector<std::string> questions, answers;
    {
        size_t pos = 0;
        while (pos <= raw.size()) {
            size_t nl = raw.find('\n', pos);
            if (nl == std::string::npos) nl = raw.size();
            const std::string line = raw.substr(pos, nl - pos);
            pos = nl + 1;
            const size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            questions.push_back(line.substr(0, tab));
            answers.push_back(line.substr(tab + 1));
        }
    }
    if (questions.size() < 8) {
        fprintf(stderr, "luax: need at least a few question/answer lines\n");
        return 1;
    }

    SpikingLM model;
    const std::string base = a.str("model", "");
    if (!base.empty()) {
        if (!model.load(base)) {
            fprintf(stderr, "luax: could not load '%s'\n", base.c_str());
            return 1;
        }
    } else {
        const bool brain = a.has("brain");
        const bool lang = a.has("lang") || !brain;
        auto fdef = [&](const char* k, float def) { return a.has(k) ? a.f(k, def) : def; };
        SpikingConfig c;
        c.vocab = ByteTokenizer::vocab_size;
        c.n_layer = a.i("layers", 2);
        c.hidden = a.i("hidden", 128);
        c.beta = a.f("beta", 0.9f);
        c.theta = a.f("theta", 1.0f);
        c.sparsity = fdef("sparsity", 0.0f);
        c.slope = a.f("slope", 1.0f);
        c.adapt = fdef("adapt", brain ? 1.5f : 0.5f);
        c.adapt_rho = fdef("adapt-rho", 0.9f);
        c.inhibit = fdef("inhibit", 0.25f);
        c.dale = a.has("dale") ? a.i("dale", 1) != 0 : true;
        c.gain = fdef("gain", 1.0f);
        c.readout_tau = fdef("readout-tau", lang ? 0.6f : 0.0f);
        c.cluster_boost = 4.0f;
        set_structure_flags(a, c);
        set_head_flags(a, c);
        set_strange_flags(a, c);
        std::string err;
        if (!c.valid(&err)) {
            fprintf(stderr, "luax: bad config: %s\n", err.c_str());
            return 2;
        }
        model.init(c, (uint32_t)a.i("seed", 1337));
    }

    const int H = model.cfg.hidden, L = model.cfg.n_layer;
    const int T = a.i("ctx", 64);
    const int B = a.i("batch", 16);
    const int steps = a.i("steps", 1500);
    const int warmup = a.i("warmup", 30);
    const int log_every = a.i("log-every", 100);
    const int eval_every = a.i("eval-every", 250);
    const float lr = a.f("lr", 2e-3f);
    const float clip = a.f("clip", 1.0f);
    // No homeostat by default here: the answer loss is the only pressure, and
    // round 4 showed the two controllers fight the task.
    const float homeo = a.f("homeo", 0.0f);
    const float scaling = a.f("scaling", 0.0f);
    const float target_rate = a.f("target-rate", 0.35f);
    const std::string out = a.str("out", "snn_qa.bin");
    // Apoptosis: kill the least-driven neurons of every layer and regrow them.
    // Off by default (0), and it does not need the gradient to know who to kill.
    const int apoptosis_every = a.i("apoptosis-every", 0);
    const float apoptosis_frac = a.f("apoptosis-frac", 0.02f);
    // Round 11: train the gap away. With --blank-span N every sampled pair gets
    // a gap drawn uniformly from [blank, blank+N] instead of the one fixed gap,
    // so "answer at tick ans_start - 24" stops being a strategy and the only way
    // to lower the loss is to read the cue. Validation always asks with the
    // nominal gap, so the curve stays comparable across runs.
    const int blank_span = std::max(0, a.i("blank-span", 0));
    model.cfg.blank_span = blank_span;

    // last 10% of the pairs is validation
    const size_t n_all = questions.size();
    const size_t n_val = std::max<size_t>(4, n_all / 10);
    const size_t n_train = n_all - n_val;

    std::vector<int> idx((size_t)T * B), tgt((size_t)T * B);
    std::vector<uint8_t> mask((size_t)T * B), drive((size_t)T * B, 1);
    std::mt19937 rng((uint32_t)a.i("seed", 1337));
    std::uniform_int_distribution<size_t> pick(0, n_train - 1);

    // A pair longer than the window would be truncated, and a truncated pair is
    // an all-zero mask: a silent step that teaches nothing. Say so instead.
    int longest = 0;
    for (size_t i = 0; i < n_all; ++i) {
        const PairTicks pt =
            layout_pair(model.cfg, questions[i] + " ", answers[i], model.cfg.blank + blank_span);
        longest = std::max(longest, (int)pt.chars.size());
    }
    if (longest > T) {
        fprintf(stderr,
                "luax: the longest pair needs %d ticks but --ctx is %d; raise --ctx\n",
                longest, T);
        return 2;
    }

    // Layouts are built lazily and cached per (pair, gap): with a gap span the
    // same pair is asked differently at every step.
    std::vector<std::vector<PairTicks>> layouts(n_all);
    auto layout_of = [&](size_t i, int gap) -> const PairTicks& {
        if (layouts[i].empty()) {
            layouts[i].resize((size_t)blank_span + 1);
            for (int j = 0; j <= blank_span; ++j)
                layouts[i][(size_t)j] =
                    layout_pair(model.cfg, questions[i] + " ", answers[i], model.cfg.blank + j);
        }
        return layouts[i][(size_t)gap];
    };
    std::uniform_int_distribution<int> gapd(0, blank_span);

    auto encode_pairs = [&](size_t first, size_t count, int b0, int gap) {
        // fill column b0 of the batch from pair `first`
        const PairTicks& pt = layout_of(first, gap);
        const int len = (int)pt.chars.size();
        for (int t = 0; t < T; ++t) {
            const size_t at = (size_t)t * B + b0;
            const bool inside = t < len;
            idx[at] = inside ? (unsigned char)pt.chars[(size_t)t] : '\n';
            const int nt = t + 1;
            tgt[at] = nt < len ? (unsigned char)pt.chars[(size_t)nt] : '\n';
            mask[at] = (uint8_t)pair_scored(pt, (size_t)t);
            drive[at] = inside ? pt.drive[(size_t)t] : 1;
        }
        (void)count;
    };

    std::vector<Param*> ps_train = model.trainable();
    for (Param* p : ps_train) {
        p->m.assign(p->v.size(), 0.0f);
        p->s.assign(p->v.size(), 0.0f);
    }

    fprintf(stderr, "luax snn fit: %zu pairs (%zu train / %zu val), T=%d B=%d, %d steps\n",
            n_all, n_train, n_val, T, B, steps);
    fprintf(stderr, "             layout: %d tick(s) per byte, %d silent tick(s) between cue and answer,"
                    " longest pair %d ticks%s\n",
            model.cfg.substeps, model.cfg.blank, longest,
            blank_span > 0 ? ", training gap randomised over that span" : "");
    if (model.cfg.head != 0) {
        const char* nm = model.cfg.head == 1   ? "liquid time-constant"
                        : model.cfg.head == 2   ? "fast weights"
                        : model.cfg.head == 3   ? "attention over the trace"
                                                : "mlp on the trace";
        const char* note = model.cfg.head == 1   ? ""
                          : model.cfg.head == 2   ? " (key dim, decaying key-value memory)"
                          : model.cfg.head == 3   ? " (queries the spike trace of every past tick)"
                                                  : " (hidden width, no memory at all)";
        fprintf(stderr, "             head: %s, %d unit(s)%s\n", nm, model.cfg.head_units, note);
    }
    if (model.cfg.strange())
        fprintf(stderr,
                "             strange: nested clocks %s, noise %.3f, glia %.2f (decay %.2f, "
                "diffuse %.2f), wta %d, input gain %.2f\n",
                model.cfg.nested ? "on" : "off", model.cfg.noise, model.cfg.astro,
                model.cfg.astro_decay, model.cfg.astro_diffuse, model.cfg.wta,
                model.cfg.input_gain);
    if (model.cfg.structured())
        fprintf(stderr,
                "             structure: delay %d, hetero %.2f, recurrent density %.2f%s, "
                "slow adaptation %.2f, top-down %s\n",
                model.cfg.delay, model.cfg.hetero, model.structural_density(),
                model.cfg.clusters > 0 ? " (clustered)" : "", model.cfg.adapt_slow,
                model.cfg.topdown ? "on" : "off");

    float best_val = 1e9f;
    std::vector<float> best_state;
    for (int step = 1; step <= steps; ++step) {
        for (int b = 0; b < B; ++b) encode_pairs(pick(rng), 1, b, gapd(rng));

        model.zero_grad();
        const float loss =
            model.forward_backward(idx.data(), tgt.data(), B, T, mask.data(), drive.data());
        clip_grad_norm(ps_train, clip);
        const float cur_lr = lr * std::min(1.0f, (float)step / (float)std::max(1, warmup)) *
                             (1.0f - 0.9f * (float)step / (float)steps);
        adam_step(ps_train, cur_lr, step);

        if (model.cfg.dale) model.apply_dales_law();
        model.apply_structure();
        if (homeo > 0.0f) model.homeostasis(homeo, target_rate, 0.05f);
        if (scaling > 0.0f) model.synaptic_scaling(scaling, target_rate, 0.05f);
        if (apoptosis_every > 0 && step % apoptosis_every == 0) {
            const int replaced = model.apoptosis(apoptosis_frac, (uint32_t)(step * 7919));
            printf("  step %4d/%d | apoptosis: replaced %d neuron(s) (%.1f%% per layer)\n", step,
                   steps, replaced, 100.0 * apoptosis_frac);
        }

        if (step % log_every == 0)
            printf("  step %4d/%d | answer loss %.3f | ppl %5.1f | lr %.2e | spikes %.1f%%\n", step,
                   steps, loss, std::exp(loss), cur_lr, 100.0 * model.firing_rate()[0]);

        if (step % eval_every == 0 || step == steps) {
            // validation: the held-out pairs, batched
            double total = 0.0;
            int counted = 0;
            for (size_t i = n_train; i < n_all; i += (size_t)B) {
                for (int b = 0; b < B; ++b)
                    encode_pairs(std::min(n_all - 1, i + (size_t)b), 1, b, 0);
                model.forward(idx.data(), B, T, drive.data());
                for (int t = 0; t < T; ++t)
                    for (int b = 0; b < B; ++b) {
                        if (!mask[(size_t)t * B + b]) continue;
                        const float* lg = model.cache.logits.data() + (size_t)(t * B + b) *
                                              model.cfg.vocab;
                        const int V = model.cfg.vocab;
                        float mx = -1e30f;
                        for (int v = 0; v < V; ++v) mx = std::max(mx, lg[v]);
                        double sum = 0.0;
                        for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
                        total += (mx + std::log(sum)) - (double)lg[tgt[(size_t)t * B + b]];
                        ++counted;
                    }
            }
            const float val = (float)(total / std::max(1, counted));
            const float bits = val / std::log(2.0f);
            printf("  val   %4d/%d | answer loss %.3f | %.2f bits/byte\n", step, steps, val, bits);
            if (val < best_val) {
                best_val = val;
                best_state.clear();
                for (Param* p : ps_train) best_state.insert(best_state.end(), p->v.begin(), p->v.end());
            }
        }
    }

    // restore the best weights
    if (!best_state.empty()) {
        size_t at = 0;
        for (Param* p : ps_train) {
            std::copy(best_state.begin() + (long)at, best_state.begin() + (long)(at + p->size()),
                      p->v.begin());
            at += p->size();
        }
    }
    char note[160];
    snprintf(note, sizeof(note), "snn fit %s steps=%d T=%d B=%d best=%.3f bits/byte",
             a.pos[0].c_str(), steps, T, B, best_val / std::log(2.0f));
    if (model.save(out, note))
        printf("  saved %s (%.0f KB)\n", out.c_str(), (double)model.num_params() * 4.0 / 1024.0);
    else
        fprintf(stderr, "luax: could not write '%s'\n", out.c_str());
    (void)H;
    (void)L;
    return 0;
}

int cmd_snn(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: ./llm snn <train|fit|prompt|eval|info|stats|qa|encode> ...\n"
                "  ./llm snn train data/tiny.txt --hidden 128 --steps 800\n"
                "  ./llm snn train data/tiny.txt --brain          brain preset (see below)\n"
                "  ./llm snn train data/shakespeare.txt --lang    language preset\n"
                "  ./llm snn prompt \"hello\" --model snn.bin\n"
                "  ./llm snn stats data/tiny.txt --model snn.bin  rates, rhythm, criticality\n"
                "  ./llm snn prompt \"\" --dream --model snn.bin    sample with the input cut\n"
                "  ./llm snn fit data/concepts_qa.txt --out qa.bin train on cue->answer pairs\n"
                "  ./llm snn qa data/concepts_test.txt --model qa.bin --candidates data/concepts_candidates.txt\n"
                "  ./llm snn encode data/concepts_probe.txt --model qa.bin --layer 1\n"
                "  ./llm snn noise --model qa.bin --sigmas 0,.1,.2,.5,1  stochastic resonance (d' vs sigma)\n"
                "  structure: --delay N --hetero X --connect X --clusters N --adapt-slow X\n"
                "             --topdown --substeps N  (see README, round 7)\n"
                "  round 10: --nested, --noise X, --astro X, --wta K, --in-gain X,\n"
                "            --apoptosis-every N --apoptosis-frac X\n"
                "  --brain adds adaptation, 25%% inhibition, Dale's law and homeostasis;\n"
                "  --adapt/--inhibit/--dale/--gain/--homeo/--scaling/--target-rate override it\n");
        return 2;
    }
    const std::string sub = argv[2];
    if (sub == "train") return snn_train(argc, argv);
    if (sub == "prompt" || sub == "generate") return snn_prompt(argc, argv);
    if (sub == "eval") return snn_eval(argc, argv);
    if (sub == "qa") return snn_qa(argc, argv);
    if (sub == "fit") return snn_fit(argc, argv);
    if (sub == "noise") return snn_noise(argc, argv);
    if (sub == "encode") return snn_encode(argc, argv);
    if (sub == "info") return snn_info(argc, argv);
    if (sub == "stats") return snn_stats(argc, argv);
    fprintf(stderr, "luax: unknown snn command '%s'\n", sub.c_str());
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "train") return cmd_train(argc, argv);
    if (cmd == "prompt" || cmd == "generate" || cmd == "sample") return cmd_prompt(argc, argv);
    if (cmd == "eval") return cmd_eval(argc, argv);
    if (cmd == "qa") return cmd_qa(argc, argv);
    if (cmd == "snn") return cmd_snn(argc, argv);
    if (cmd == "info") return cmd_info(argc, argv);
    if (cmd == "help" || cmd == "-h" || cmd == "--help") {
        print_usage();
        return 0;
    }
    fprintf(stderr, "luax: unknown command '%s'\n\n", cmd.c_str());
    print_usage();
    return 2;
}
