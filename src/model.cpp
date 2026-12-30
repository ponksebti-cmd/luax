// luax — forward pass, hand-derived backward pass, sampling and checkpoints.
#include "model.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace luax {

bool Config::valid(std::string* err) const {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (vocab <= 0) return fail("vocab must be > 0");
    if (block_size <= 0) return fail("block_size must be > 0");
    if (n_layer <= 0) return fail("n_layer must be > 0");
    if (n_head <= 0) return fail("n_head must be > 0");
    if (n_embd <= 0) return fail("n_embd must be > 0");
    if (n_embd % n_head != 0) return fail("n_embd must be divisible by n_head");
    return true;
}

// ---------------------------------------------------------------------------
// Parameter creation
// ---------------------------------------------------------------------------
void GPT::init(const Config& c, uint32_t seed) {
    std::string err;
    if (!c.valid(&err)) {
        fprintf(stderr, "luax: invalid config: %s\n", err.c_str());
        std::abort();
    }
    cfg = c;
    std::mt19937 rng(seed);
    drop_rng_.seed(seed ^ 0x9e3779b9u);
    training_ = false;

    const int C = cfg.n_embd;
    const float std_emb = 0.02f;
    // GPT-2 scales the residual-branch initialisation down by sqrt(2 * n_layer)
    // so that activations do not blow up with depth.
    const float std_res = 0.02f / sqrtf((float)(2 * cfg.n_layer));
    const float std_ln = 1.0f;

    wte.init("wte", cfg.vocab, C, rng, std_emb);
    wpe.init("wpe", cfg.block_size, C, rng, std_emb);
    layers.assign(cfg.n_layer, Layer{});
    for (int l = 0; l < cfg.n_layer; ++l) {
        Layer& L = layers[l];
        L.ln1_g.init("ln1_g", 1, C, rng, std_ln, true, 1.0f);
        L.ln1_b.init("ln1_b", 1, C, rng, std_ln, true, 0.0f);
        L.wq.init("wq", C, C, rng, std_res);
        L.bq.init("bq", 1, C, rng, 0.0f, true, 0.0f);
        L.wk.init("wk", C, C, rng, std_res);
        L.bk.init("bk", 1, C, rng, 0.0f, true, 0.0f);
        L.wv.init("wv", C, C, rng, std_res);
        L.bv.init("bv", 1, C, rng, 0.0f, true, 0.0f);
        L.wo.init("wo", C, C, rng, std_res);
        L.bo.init("bo", 1, C, rng, 0.0f, true, 0.0f);
        L.ln2_g.init("ln2_g", 1, C, rng, std_ln, true, 1.0f);
        L.ln2_b.init("ln2_b", 1, C, rng, std_ln, true, 0.0f);
        L.w1.init("w1", C, 4 * C, rng, std_res);
        L.b1.init("b1", 1, 4 * C, rng, 0.0f, true, 0.0f);
        L.w2.init("w2", 4 * C, C, rng, std_res);
        L.b2.init("b2", 1, C, rng, 0.0f, true, 0.0f);
    }
    lnf_g.init("lnf_g", 1, C, rng, std_ln, true, 1.0f);
    lnf_b.init("lnf_b", 1, C, rng, std_ln, true, 0.0f);
    lmhead.init("lmhead", C, cfg.vocab, rng, std_emb);
}

std::vector<Param*> GPT::params() {
    std::vector<Param*> ps;
    ps.reserve(3 + 16 * layers.size() + 2);
    ps.push_back(&wte);
    ps.push_back(&wpe);
    for (Layer& L : layers) {
        ps.push_back(&L.ln1_g); ps.push_back(&L.ln1_b);
        ps.push_back(&L.wq); ps.push_back(&L.bq);
        ps.push_back(&L.wk); ps.push_back(&L.bk);
        ps.push_back(&L.wv); ps.push_back(&L.bv);
        ps.push_back(&L.wo); ps.push_back(&L.bo);
        ps.push_back(&L.ln2_g); ps.push_back(&L.ln2_b);
        ps.push_back(&L.w1); ps.push_back(&L.b1);
        ps.push_back(&L.w2); ps.push_back(&L.b2);
    }
    ps.push_back(&lnf_g);
    ps.push_back(&lnf_b);
    ps.push_back(&lmhead);
    return ps;
}

std::vector<const Param*> GPT::params() const {
    GPT* self = const_cast<GPT*>(this);
    std::vector<Param*> ps = self->params();
    return std::vector<const Param*>(ps.begin(), ps.end());
}

size_t GPT::num_params() const {
    size_t n = 0;
    for (const Param* p : params()) n += (size_t)p->size();
    return n;
}

void GPT::zero_grad() {
    for (Param* p : params()) p->zero_grad();
}

// ---------------------------------------------------------------------------
// Multi-head causal self-attention
// ---------------------------------------------------------------------------
// q,k,v : [B*T*C]; probs : [B*H*T*T]; out : [B*T*C]
static void attention_fwd(const float* q, const float* k, const float* v, float* probs, float* out,
                          int B, int T, int C, int H) {
    const int hd = C / H;
    const float scale = 1.0f / sqrtf((float)hd);
    std::fill(out, out + (size_t)B * T * C, 0.0f);

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            float* pb = probs + (size_t)(b * H + h) * T * T;
            for (int t = 0; t < T; ++t) {
                const float* qv = q + ((size_t)b * T + t) * C + h * hd;
                float mx = -std::numeric_limits<float>::infinity();
                for (int s = 0; s <= t; ++s) {
                    const float* kv = k + ((size_t)b * T + s) * C + h * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qv[d] * kv[d];
                    dot *= scale;
                    pb[(size_t)t * T + s] = dot;
                    if (dot > mx) mx = dot;
                }
                for (int s = t + 1; s < T; ++s) pb[(size_t)t * T + s] = 0.0f;  // masked

                float sum = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    const float e = expf(pb[(size_t)t * T + s] - mx);
                    pb[(size_t)t * T + s] = e;
                    sum += e;
                }
                const float inv = 1.0f / sum;
                for (int s = 0; s <= t; ++s) pb[(size_t)t * T + s] *= inv;

                float* ov = out + ((size_t)b * T + t) * C + h * hd;
                for (int d = 0; d < hd; ++d) {
                    float acc = 0.0f;
                    for (int s = 0; s <= t; ++s)
                        acc += pb[(size_t)t * T + s] * v[((size_t)b * T + s) * C + h * hd + d];
                    ov[d] = acc;
                }
            }
        }
    }
}

// dq, dk, dv are accumulated into (zero them first). dprobs is scratch of T*T.
static void attention_bwd(const float* q, const float* k, const float* v, const float* probs,
                          const float* dout, float* dq, float* dk, float* dv, int B, int T, int C,
                          int H, std::vector<float>& dprobs) {
    const int hd = C / H;
    const float scale = 1.0f / sqrtf((float)hd);
    dprobs.resize((size_t)T * T);

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const float* pb = probs + (size_t)(b * H + h) * T * T;

            // dprobs[t][s] = <dout[t], v[s]>
            for (int t = 0; t < T; ++t) {
                const float* dot_ = dout + ((size_t)b * T + t) * C + h * hd;
                for (int s = 0; s <= t; ++s) {
                    const float* vs = v + ((size_t)b * T + s) * C + h * hd;
                    float acc = 0.0f;
                    for (int d = 0; d < hd; ++d) acc += dot_[d] * vs[d];
                    dprobs[(size_t)t * T + s] = acc;
                }
            }

            // softmax backward, then push into q / k / v
            for (int t = 0; t < T; ++t) {
                float sum = 0.0f;
                for (int s = 0; s <= t; ++s) sum += pb[(size_t)t * T + s] * dprobs[(size_t)t * T + s];

                const float* qv = q + ((size_t)b * T + t) * C + h * hd;
                const float* dout_t = dout + ((size_t)b * T + t) * C + h * hd;
                float* dqv = dq + ((size_t)b * T + t) * C + h * hd;
                for (int s = 0; s <= t; ++s) {
                    const float p = pb[(size_t)t * T + s];
                    const float ds = p * (dprobs[(size_t)t * T + s] - sum);
                    const float* kv = k + ((size_t)b * T + s) * C + h * hd;
                    float* dkv = dk + ((size_t)b * T + s) * C + h * hd;
                    float* dvv = dv + ((size_t)b * T + s) * C + h * hd;
                    for (int d = 0; d < hd; ++d) {
                        dqv[d] += ds * scale * kv[d];
                        dkv[d] += ds * scale * qv[d];
                        dvv[d] += p * dout_t[d];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dropout (inverted: surviving units are scaled by 1/(1-p))
// ---------------------------------------------------------------------------
// `fixed` keeps every unit (but still applies the 1/(1-p) scaling) so tests can
// validate the mask plumbing with a deterministic mask.
static void dropout_mask(std::vector<float>& mask, size_t n, float p, std::mt19937& rng,
                         bool fixed) {
    if (p <= 0.0f) {
        mask.clear();
        return;
    }
    mask.resize(n);
    const float keep = 1.0f / (1.0f - p);
    if (fixed) {
        std::fill(mask.begin(), mask.end(), keep);
        return;
    }
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) mask[i] = (u(rng) < p) ? 0.0f : keep;
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
void GPT::forward(const int* idx, int B, int T) {
    const int C = cfg.n_embd, V = cfg.vocab, H = cfg.n_head;
    const int N = B * T;
    assert(T <= cfg.block_size);

    act.B = B;
    act.T = T;

    // token + position embeddings
    act.x.resize((size_t)N * C);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const int tok = idx[b * T + t];
            const float* te = wte.v.data() + (size_t)tok * C;
            const float* pe = wpe.v.data() + (size_t)t * C;
            float* xr = act.x.data() + ((size_t)b * T + t) * C;
            for (int c = 0; c < C; ++c) xr[c] = te[c] + pe[c];
        }
    }

    // embedding dropout
    const float p_drop = training_ ? cfg.dropout : 0.0f;
    dropout_mask(act.mask_emb, (size_t)N * C, p_drop, drop_rng_, fixed_masks_);
    if (!act.mask_emb.empty())
        for (size_t i = 0; i < act.x.size(); ++i) act.x[i] *= act.mask_emb[i];

    std::vector<float> h = act.x;  // current hidden state
    act.layers.resize(cfg.n_layer);

    for (int l = 0; l < cfg.n_layer; ++l) {
        Layer& L = layers[l];
        LayerCache& lc = act.layers[l];

        lc.xin = h;
        lc.ln1.resize((size_t)N * C);
        lc.mu1.resize(N);
        lc.rstd1.resize(N);
        layernorm_fwd(lc.xin.data(), lc.ln1.data(), lc.mu1.data(), lc.rstd1.data(), L.ln1_g.v.data(),
                      L.ln1_b.v.data(), N, C);

        lc.q.resize((size_t)N * C);
        lc.k.resize((size_t)N * C);
        lc.v.resize((size_t)N * C);
        linear_fwd(lc.ln1.data(), L.wq, L.bq, lc.q.data(), N, C, C);
        linear_fwd(lc.ln1.data(), L.wk, L.bk, lc.k.data(), N, C, C);
        linear_fwd(lc.ln1.data(), L.wv, L.bv, lc.v.data(), N, C, C);

        lc.probs.assign((size_t)B * H * T * T, 0.0f);
        lc.attn.assign((size_t)N * C, 0.0f);
        attention_fwd(lc.q.data(), lc.k.data(), lc.v.data(), lc.probs.data(), lc.attn.data(), B, T,
                      C, H);

        lc.proj.resize((size_t)N * C);
        linear_fwd(lc.attn.data(), L.wo, L.bo, lc.proj.data(), N, C, C);
        dropout_mask(lc.mask_proj, (size_t)N * C, p_drop, drop_rng_, fixed_masks_);
        if (!lc.mask_proj.empty())
            for (size_t i = 0; i < lc.proj.size(); ++i) lc.proj[i] *= lc.mask_proj[i];

        lc.xmid.resize((size_t)N * C);
        for (int i = 0; i < N * C; ++i) lc.xmid[i] = lc.xin[i] + lc.proj[i];

        lc.ln2.resize((size_t)N * C);
        lc.mu2.resize(N);
        lc.rstd2.resize(N);
        layernorm_fwd(lc.xmid.data(), lc.ln2.data(), lc.mu2.data(), lc.rstd2.data(), L.ln2_g.v.data(),
                      L.ln2_b.v.data(), N, C);

        lc.pre.resize((size_t)N * 4 * C);
        lc.gelu.resize((size_t)N * 4 * C);
        linear_fwd(lc.ln2.data(), L.w1, L.b1, lc.pre.data(), N, C, 4 * C);
        for (size_t i = 0; i < lc.pre.size(); ++i) lc.gelu[i] = gelu_fwd(lc.pre[i]);

        lc.mlp.resize((size_t)N * C);
        linear_fwd(lc.gelu.data(), L.w2, L.b2, lc.mlp.data(), N, 4 * C, C);
        dropout_mask(lc.mask_mlp, (size_t)N * C, p_drop, drop_rng_, fixed_masks_);
        if (!lc.mask_mlp.empty())
            for (size_t i = 0; i < lc.mlp.size(); ++i) lc.mlp[i] *= lc.mask_mlp[i];

        std::vector<float> hnext((size_t)N * C);
        for (int i = 0; i < N * C; ++i) hnext[i] = lc.xmid[i] + lc.mlp[i];
        h.swap(hnext);
    }

    act.hfinal = h;
    act.xf.resize((size_t)N * C);
    act.mu_f.resize(N);
    act.rstd_f.resize(N);
    layernorm_fwd(act.hfinal.data(), act.xf.data(), act.mu_f.data(), act.rstd_f.data(),
                  lnf_g.v.data(), lnf_b.v.data(), N, C);

    act.logits.resize((size_t)N * V);
    matmul(act.xf.data(), lmhead.v.data(), act.logits.data(), N, C, V);
}

void GPT::forward_training(const int* idx, int B, int T) {
    training_ = true;
    forward(idx, B, T);
    training_ = false;
}

// ---------------------------------------------------------------------------
// Loss
// ---------------------------------------------------------------------------
float GPT::cross_entropy(const int* targets, int B, int T) const {
    const int V = cfg.vocab;
    const int N = B * T;
    float loss = 0.0f;
    for (int n = 0; n < N; ++n) {
        const float* lg = act.logits.data() + (size_t)n * V;
        float mx = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < V; ++v) mx = std::max(mx, lg[v]);
        float sum = 0.0f;
        for (int v = 0; v < V; ++v) sum += expf(lg[v] - mx);
        loss += (mx + logf(sum)) - lg[targets[n]];
    }
    return loss / (float)N;
}

float GPT::cross_entropy_grad(const int* targets, int B, int T) {
    const int V = cfg.vocab;
    const int N = B * T;
    act.dlogits.resize((size_t)N * V);
    float loss = 0.0f;
    for (int n = 0; n < N; ++n) {
        const float* lg = act.logits.data() + (size_t)n * V;
        float* dl = act.dlogits.data() + (size_t)n * V;
        float mx = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < V; ++v) mx = std::max(mx, lg[v]);
        float sum = 0.0f;
        for (int v = 0; v < V; ++v) {
            dl[v] = expf(lg[v] - mx);
            sum += dl[v];
        }
        const float inv = 1.0f / sum;
        for (int v = 0; v < V; ++v) dl[v] *= inv;
        dl[targets[n]] -= 1.0f;
        loss += (mx + logf(sum)) - lg[targets[n]];
    }
    const float scale = 1.0f / (float)N;
    for (size_t i = 0; i < act.dlogits.size(); ++i) act.dlogits[i] *= scale;
    return loss * scale;
}

// ---------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------
float GPT::forward_backward(const int* idx, const int* targets, int B, int T) {
    training_ = true;  // dropout on; reset before returning
    forward(idx, B, T);
    training_ = false;
    const float loss = cross_entropy_grad(targets, B, T);

    const int C = cfg.n_embd, V = cfg.vocab, H = cfg.n_head;
    const int N = B * T;
    const int C4 = 4 * C;

    // logits = xf @ lmhead
    act.dx.assign((size_t)N * C, 0.0f);
    matmul_dB(act.xf.data(), act.dlogits.data(), lmhead.g.data(), N, C, V);
    matmul_dA(act.dlogits.data(), lmhead.v.data(), act.dx.data(), N, C, V);

    // ln_f
    std::vector<float> dhn((size_t)N * C);
    layernorm_bwd(act.hfinal.data(), act.dx.data(), act.mu_f.data(), act.rstd_f.data(),
                  lnf_g.v.data(), dhn.data(), lnf_g.g.data(), lnf_b.g.data(), N, C);

    std::vector<float> dx = std::move(dhn);
    std::vector<float> dln((size_t)N * C);
    std::vector<float> dmid((size_t)N * C);
    std::vector<float> dq((size_t)N * C), dk((size_t)N * C), dv((size_t)N * C);
    std::vector<float> dgelu((size_t)N * C4), dpre((size_t)N * C4);
    std::vector<float> dscratch((size_t)N * C);
    std::vector<float> dprobs;

    for (int l = cfg.n_layer - 1; l >= 0; --l) {
        Layer& L = layers[l];
        LayerCache& lc = act.layers[l];

        // --- MLP branch -----------------------------------------------------
        // h_out = xmid + mlp ; d/dxmid from the residual is dx
        const float* dmlp = dx.data();
        if (!lc.mask_mlp.empty()) {  // undo the dropout on the branch gradient
            act.dtmp.resize((size_t)N * C);
            for (size_t i = 0; i < (size_t)N * C; ++i) act.dtmp[i] = dx[i] * lc.mask_mlp[i];
            dmlp = act.dtmp.data();
        }
        linear_bwd(lc.gelu.data(), L.w2, dmlp, dgelu.data(), L.w2, L.b2, N, C4, C);
        for (size_t i = 0; i < dgelu.size(); ++i) dpre[i] = dgelu[i] * gelu_bwd(lc.pre[i]);
        linear_bwd(lc.ln2.data(), L.w1, dpre.data(), dln.data(), L.w1, L.b1, N, C, C4);

        layernorm_bwd(lc.xmid.data(), dln.data(), lc.mu2.data(), lc.rstd2.data(), L.ln2_g.v.data(),
                      dmid.data(), L.ln2_g.g.data(), L.ln2_b.g.data(), N, C);
        for (int i = 0; i < N * C; ++i) dmid[i] += dx[i];  // residual

        // --- attention branch ----------------------------------------------
        // xmid = xin + proj ; dmid is the gradient of xmid
        const float* dproj_in = dmid.data();
        if (!lc.mask_proj.empty()) {
            act.dtmp.resize((size_t)N * C);
            for (size_t i = 0; i < (size_t)N * C; ++i) act.dtmp[i] = dmid[i] * lc.mask_proj[i];
            dproj_in = act.dtmp.data();
        }
        linear_bwd(lc.attn.data(), L.wo, dproj_in, dscratch.data(), L.wo, L.bo, N, C, C);
        std::fill(dq.begin(), dq.end(), 0.0f);
        std::fill(dk.begin(), dk.end(), 0.0f);
        std::fill(dv.begin(), dv.end(), 0.0f);
        attention_bwd(lc.q.data(), lc.k.data(), lc.v.data(), lc.probs.data(), dscratch.data(),
                      dq.data(), dk.data(), dv.data(), B, T, C, H, dprobs);

        // scatter the q/k/v gradients into their projections and into ln1
        std::fill(dln.begin(), dln.end(), 0.0f);
        auto qkv_bwd = [&](Param& W, Param& b, const std::vector<float>& dproj) {
            matmul_dB(lc.ln1.data(), dproj.data(), W.g.data(), N, C, C);
            for (int m = 0; m < N; ++m) {
                const float* drow = dproj.data() + (size_t)m * C;
                for (int n = 0; n < C; ++n) b.g[n] += drow[n];
            }
            matmul_dA(dproj.data(), W.v.data(), dln.data(), N, C, C);
        };
        qkv_bwd(L.wq, L.bq, dq);
        qkv_bwd(L.wk, L.bk, dk);
        qkv_bwd(L.wv, L.bv, dv);

        // ln1 backward -> gradient of the block input
        std::vector<float> dxin((size_t)N * C);
        layernorm_bwd(lc.xin.data(), dln.data(), lc.mu1.data(), lc.rstd1.data(), L.ln1_g.v.data(),
                      dxin.data(), L.ln1_g.g.data(), L.ln1_b.g.data(), N, C);
        for (int i = 0; i < N * C; ++i) dx[i] = dmid[i] + dxin[i];

        // Gradient w.r.t. the *previous* layer's output is dxin + residual of
        // this block -- which is exactly what we just computed into dx.
    }

    // embeddings: scatter the gradient of the first hidden state
    if (!act.mask_emb.empty())
        for (size_t i = 0; i < dx.size(); ++i) dx[i] *= act.mask_emb[i];
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const int tok = idx[b * T + t];
            const float* drow = dx.data() + ((size_t)b * T + t) * C;
            float* dte = wte.g.data() + (size_t)tok * C;
            float* dpe = wpe.g.data() + (size_t)t * C;
            for (int c = 0; c < C; ++c) {
                dte[c] += drow[c];
                dpe[c] += drow[c];
            }
        }
    }
    return loss;
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------
std::vector<int> GPT::generate(const std::vector<int>& prompt, int max_new, float temperature,
                               int top_k, std::mt19937& rng) {
    const int V = cfg.vocab;
    std::vector<int> ids = prompt;
    if (ids.empty()) ids.push_back('\n');

    for (int step = 0; step < max_new; ++step) {
        const int start = std::max(0, (int)ids.size() - cfg.block_size);
        const int T = (int)ids.size() - start;
        forward(ids.data() + start, 1, T);

        const float* lg = act.logits.data() + (size_t)(T - 1) * V;
        int next = 0;

        if (temperature <= 0.0f) {
            // greedy
            next = (int)(std::max_element(lg, lg + V) - lg);
        } else {
            // top-k truncation + temperature + multinomial sampling
            int k = (top_k <= 0 || top_k > V) ? V : top_k;
            std::vector<int> order(V);
            for (int v = 0; v < V; ++v) order[v] = v;
            std::partial_sort(order.begin(), order.begin() + k, order.end(),
                              [&](int a, int b) { return lg[a] > lg[b]; });

            std::vector<float> w(k);
            float mx = lg[order[0]];
            float sum = 0.0f;
            for (int i = 0; i < k; ++i) {
                w[i] = expf((lg[order[i]] - mx) / temperature);
                sum += w[i];
            }
            std::uniform_real_distribution<float> uni(0.0f, sum);
            float r = uni(rng);
            int pick = k - 1;
            for (int i = 0; i < k; ++i) {
                r -= w[i];
                if (r <= 0.0f) {
                    pick = i;
                    break;
                }
            }
            next = order[pick];
        }
        ids.push_back(next);
    }
    return ids;
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------
static const char kMagic[8] = {'L', 'U', 'A', 'X', 'X', 'L', 'M', '1'};

bool GPT::save(const std::string& path, const std::string& note) const {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;

    std::vector<const Param*> ps = params();
    int64_t nfloats = 0;
    for (const Param* p : ps) nfloats += p->size();

    int32_t version = 2;
    int32_t hdr[5] = {cfg.vocab, cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd};
    float drop = cfg.dropout;
    int32_t ntensors = (int32_t)ps.size();
    int32_t note_len = (int32_t)note.size();

    bool ok = true;
    ok &= fwrite(kMagic, 1, 8, f) == 8;
    ok &= fwrite(&version, sizeof(int32_t), 1, f) == 1;
    ok &= fwrite(hdr, sizeof(int32_t), 5, f) == 5;
    ok &= fwrite(&ntensors, sizeof(int32_t), 1, f) == 1;
    ok &= fwrite(&nfloats, sizeof(int64_t), 1, f) == 1;
    ok &= fwrite(&drop, sizeof(float), 1, f) == 1;
    ok &= fwrite(&note_len, sizeof(int32_t), 1, f) == 1;
    if (note_len > 0) ok &= fwrite(note.data(), 1, (size_t)note_len, f) == (size_t)note_len;
    for (const Param* p : ps)
        ok &= fwrite(p->v.data(), sizeof(float), (size_t)p->size(), f) == (size_t)p->size();

    ok &= fclose(f) == 0;
    return ok;
}

bool GPT::load(const std::string& path, std::string* note) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;

    char magic[8];
    int32_t version = 0, ntensors = 0, note_len = 0;
    int32_t hdr[5] = {0, 0, 0, 0, 0};
    int64_t nfloats = 0;
    float drop = 0.0f;

    bool ok = fread(magic, 1, 8, f) == 8;
    ok = ok && memcmp(magic, kMagic, 8) == 0;
    ok = ok && fread(&version, sizeof(int32_t), 1, f) == 1;
    ok = ok && (version == 1 || version == 2);
    ok = ok && fread(hdr, sizeof(int32_t), 5, f) == 5;
    ok = ok && fread(&ntensors, sizeof(int32_t), 1, f) == 1;
    ok = ok && fread(&nfloats, sizeof(int64_t), 1, f) == 1;
    if (version >= 2) ok = ok && fread(&drop, sizeof(float), 1, f) == 1;
    ok = ok && fread(&note_len, sizeof(int32_t), 1, f) == 1;

    std::string n;
    if (ok && note_len > 0) {
        n.resize((size_t)note_len);
        ok = fread(&n[0], 1, (size_t)note_len, f) == (size_t)note_len;
    }
    if (!ok) {
        fclose(f);
        return false;
    }

    Config c;
    c.vocab = hdr[0];
    c.block_size = hdr[1];
    c.n_layer = hdr[2];
    c.n_head = hdr[3];
    c.n_embd = hdr[4];
    c.dropout = drop;
    if (!c.valid(nullptr)) {
        fclose(f);
        return false;
    }
    init(c, 1234);  // allocate; values are overwritten below

    std::vector<Param*> ps = params();
    if ((int32_t)ps.size() != ntensors) {
        fclose(f);
        return false;
    }
    int64_t total = 0;
    for (Param* p : ps) total += p->size();
    if (total != nfloats) {
        fclose(f);
        return false;
    }
    for (Param* p : ps) {
        if (fread(p->v.data(), sizeof(float), (size_t)p->size(), f) != (size_t)p->size()) {
            fclose(f);
            return false;
        }
    }
    fclose(f);
    if (note) *note = n;
    return true;
}

}  // namespace luax
