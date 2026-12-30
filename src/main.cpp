// luax — command line driver.
//
//   ./llm train data.txt
//   ./llm prompt "hello"
//   ./llm info
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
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
        "  --sparsity X      firing-rate penalty           (default 0.05)\n"
        "  --input-bytes N   bytes summed into layer 0     (default 1)\n"
        "  --slope X         surrogate sharpness           (default 1.0)\n"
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
    const std::vector<int> out =
        model.generate(ByteTokenizer::encode(prompt), len, temp, topk, rng);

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
                      int max_windows = 32) {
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

int snn_train(int argc, char** argv) {
    Args a = Args::parse(argc, argv, 3);
    a.warn_unknown({"steps", "batch", "ctx", "layers", "hidden", "beta", "theta", "lr", "warmup",
                    "weight-decay", "clip", "out", "seed", "log-every", "eval-every", "patience",
                    "no-sample", "resume", "sparsity", "slope", "input-bytes"});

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

    SpikingConfig sc;
    sc.vocab = ByteTokenizer::vocab_size;
    sc.n_layer = a.i("layers", 2);
    sc.hidden = a.i("hidden", 128);
    sc.beta = a.f("beta", 0.9f);
    sc.theta = a.f("theta", 1.0f);
    sc.sparsity = a.f("sparsity", 0.05f);
    sc.slope = a.f("slope", 1.0f);
    sc.input_bytes = a.i("input-bytes", 1);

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

    std::string err;
    if (!sc.valid(&err)) {
        fprintf(stderr, "luax: bad spiking config: %s\n", err.c_str());
        return 2;
    }

    const std::vector<int> tokens = ByteTokenizer::encode(text);
    const int n = (int)tokens.size();
    if (n < ctx + 2) {
        fprintf(stderr, "luax: corpus is %d tokens but --ctx is %d\n", n, ctx);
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
    if (sc.slope != 1.0f) printf("  surrogate  slope %.1f (λ(0) = %.2f)\n", sc.slope, 0.25f * sc.slope);
    printf("  params     %zu (%s fp32)\n", model.num_params(),
           human_bytes((double)model.num_params() * 4).c_str());
    printf("  training   %d steps, batch %d, lr %.1e, clip %.2f\n", steps, batch, lr, clip);
    printf("  device     CPU, %d thread(s)\n\n", omp_threads_hint());

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> train_pos(0, n_train - ctx - 1);
    std::vector<int> idx((size_t)batch * ctx), tgt((size_t)batch * ctx);

    std::vector<Param*> ps = model.params();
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
            const int off = train_pos(rng);
            for (int t = 0; t < ctx; ++t) {
                idx[(size_t)b * ctx + t] = tokens[off + t];
                tgt[(size_t)b * ctx + t] = tokens[off + t + 1];
            }
        }
        model.zero_grad();
        last_loss = model.forward_backward(idx.data(), tgt.data(), batch, ctx);
        clip_grad_norm(ps, clip);
        adam_step(ps, lr_at(step), step + 1, 0.9f, 0.999f, 1e-8f, weight_decay);
        const std::vector<float> rates = model.firing_rate();
        last_rate = rates.empty() ? 0.0f : rates.back();
        tokens_seen += (double)batch * ctx;
        steps_done = step + 1;

        float val_loss = -1.0f;
        if (have_val && eval_every > 0 && ((step + 1) % eval_every == 0 || step == steps - 1)) {
            val_loss = eval_range_snn(model, tokens, n_train, n, ctx);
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
    a.warn_unknown({"model", "len", "temp", "topk", "seed"});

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

    std::mt19937 rng(seed);
    const std::vector<int> out =
        model.generate(ByteTokenizer::encode(prompt), len, temp, topk, rng);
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

int cmd_snn(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: ./llm snn <train|prompt|eval|info> ...\n"
                "  ./llm snn train data/tiny.txt --hidden 128 --steps 800\n"
                "  ./llm snn prompt \"hello\" --model snn.bin\n");
        return 2;
    }
    const std::string sub = argv[2];
    if (sub == "train") return snn_train(argc, argv);
    if (sub == "prompt" || sub == "generate") return snn_prompt(argc, argv);
    if (sub == "eval") return snn_eval(argc, argv);
    if (sub == "info") return snn_info(argc, argv);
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
