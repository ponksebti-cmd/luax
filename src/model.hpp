// luax — a small GPT-style transformer, implemented from scratch.
//
// Architecture (pre-norm, GPT-2 style, causal):
//
//   tokens ──► wte[token] + wpe[pos]
//                │
//                ├─► LayerNorm ─► multi-head causal self-attention ─► + residual
//                │
//                ├─► LayerNorm ─► Linear(4C) ─► GELU ─► Linear(C)  ─► + residual
//                │            (repeated n_layer times)
//                ▼
//            LayerNorm ─► lm_head ─► logits over the vocabulary
//
// Training is plain Adam on the mean cross-entropy of next-token prediction.
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "tensor.hpp"

namespace luax {

struct Config {
    int vocab = 256;       // byte-level tokeniser => 256
    int block_size = 64;   // context length
    int n_layer = 2;       // transformer blocks
    int n_head = 4;        // attention heads
    int n_embd = 64;       // embedding width
    float dropout = 0.0f;  // residual-branch dropout (0 = off)

    // Returns false and fills err when the configuration makes no sense.
    bool valid(std::string* err = nullptr) const;
};

// One transformer block.
struct Layer {
    Param ln1_g, ln1_b;
    Param wq, bq, wk, bk, wv, bv, wo, bo;
    Param ln2_g, ln2_b;
    Param w1, b1, w2, b2;
};

// Everything the backward pass needs from one block.
struct LayerCache {
    std::vector<float> xin;         // [B*T*C] block input
    std::vector<float> ln1;         // [B*T*C]
    std::vector<float> mu1, rstd1;  // [B*T]
    std::vector<float> q, k, v;     // [B*T*C]
    std::vector<float> probs;       // [B*H*T*T] post-softmax attention weights
    std::vector<float> attn;        // [B*T*C] attention output, before Wo
    std::vector<float> proj;        // [B*T*C] after Wo + bo
    std::vector<float> xmid;        // [B*T*C] after the first residual
    std::vector<float> ln2;         // [B*T*C]
    std::vector<float> mu2, rstd2;  // [B*T]
    std::vector<float> pre;         // [B*T*4C] pre-GELU
    std::vector<float> gelu;        // [B*T*4C] post-GELU
    std::vector<float> mlp;         // [B*T*C] after w2 + b2
    std::vector<float> mask_proj;   // [B*T*C] dropout mask (empty when p == 0)
    std::vector<float> mask_mlp;    // [B*T*C]
};

class GPT {
public:
    Config cfg;
    Param wte, wpe, lnf_g, lnf_b, lmhead;
    std::vector<Layer> layers;

    GPT() = default;
    explicit GPT(const Config& c, uint32_t seed = 1337) { init(c, seed); }

    void init(const Config& c, uint32_t seed = 1337);

    // Dropout is only active while forward_backward() runs; forward() alone is
    // always deterministic (used for validation and sampling).
    bool training() const { return training_; }

    // Test hooks: run forward() with dropout on, and freeze the masks so that a
    // finite-difference gradient check can see the same function twice.
    void forward_training(const int* idx, int B, int T);
    void debug_fixed_masks(bool on) { fixed_masks_ = on; }

    std::vector<Param*> params();
    std::vector<const Param*> params() const;
    size_t num_params() const;

    void zero_grad();

    // Runs the network for a batch of B sequences of length T.
    // idx: B*T token ids. Caches everything needed for backward().
    void forward(const int* idx, int B, int T);

    // Mean cross-entropy of the cached logits against `targets` (B*T).
    float cross_entropy(const int* targets, int B, int T) const;

    // Fills act.dlogits with d(loss)/d(logits).
    float cross_entropy_grad(const int* targets, int B, int T);

    // forward + backward; returns the loss. Does not touch the optimiser.
    float forward_backward(const int* idx, const int* targets, int B, int T);

    // Autoregressive sampling from `prompt` (byte ids).
    std::vector<int> generate(const std::vector<int>& prompt, int max_new, float temperature,
                              int top_k, std::mt19937& rng);

    bool save(const std::string& path, const std::string& note = "") const;
    bool load(const std::string& path, std::string* note = nullptr);

    // Activation / gradient scratch space. Public so tests can poke at it.
    struct Acts {
        int B = 0, T = 0;
        std::vector<float> x;       // [B*T*C] embeddings
        std::vector<float> hfinal;  // [B*T*C] last hidden state (input to ln_f)
        std::vector<float> xf;      // [B*T*C] ln_f output
        std::vector<float> mu_f, rstd_f;
        std::vector<float> logits;  // [B*T*V]
        std::vector<float> dlogits; // [B*T*V]
        std::vector<float> dx;      // [B*T*C] gradient of the final hidden state
        std::vector<float> dtmp;    // [B*T*C] scratch for masked gradients
        std::vector<float> mask_emb;  // [B*T*C] embedding dropout mask
        std::vector<LayerCache> layers;
    } act;

private:
    bool training_ = false;
    bool fixed_masks_ = false;
    std::mt19937 drop_rng_;
};

}  // namespace luax
