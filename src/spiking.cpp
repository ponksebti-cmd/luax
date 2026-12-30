// luax — spiking neural network language model (LIF neurons, BPTT with a
// surrogate gradient). See src/spiking.hpp for the equations.
#include "spiking.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace luax {

bool SpikingConfig::valid(std::string* err) const {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (vocab <= 0) return fail("vocab must be > 0");
    if (n_layer <= 0) return fail("n_layer must be > 0");
    if (hidden <= 0) return fail("hidden must be > 0");
    if (!(beta > 0.0f && beta <= 1.0f)) return fail("beta must be in (0, 1]");
    if (!(theta > 0.0f)) return fail("theta must be > 0");
    return true;
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------
void SpikingLM::init(const SpikingConfig& c, uint32_t seed) {
    std::string err;
    if (!c.valid(&err)) {
        fprintf(stderr, "luax: invalid spiking config: %s\n", err.c_str());
        std::abort();
    }
    cfg = c;
    std::mt19937 rng(seed);

    const int H = cfg.hidden, V = cfg.vocab;
    layers.assign(cfg.n_layer, SpLayer{});
    for (int l = 0; l < cfg.n_layer; ++l) {
        SpLayer& L = layers[l];
        const int in = (l == 0) ? V : H;
        // Enough drive that a fresh network actually fires (~10% of neurons),
        // small enough that it does not saturate at 100%.
        L.w_in.init("w_in", in, H, rng, l == 0 ? 0.6f : 0.5f / sqrtf((float)H));
        L.w_rec.init("w_rec", H, H, rng, 0.9f / sqrtf((float)H));
        L.b.init("b", 1, H, rng, 0.0f, true, 0.0f);
    }
    // The readout sees the spikes of *every* layer (a skip path): the top layer
    // alone has to compress the whole past into one binary code, while the
    // bottom layer still carries the current byte almost directly.
    w_out.init("w_out", cfg.n_layer * H, V, rng, 1.0f / sqrtf((float)H));
    b_out.init("b_out", 1, V, rng, 0.0f, true, 0.0f);
}

std::vector<Param*> SpikingLM::params() {
    std::vector<Param*> ps;
    ps.push_back(&w_out);
    ps.push_back(&b_out);
    for (SpLayer& L : layers) {
        ps.push_back(&L.w_in);
        ps.push_back(&L.w_rec);
        ps.push_back(&L.b);
    }
    return ps;
}

std::vector<const Param*> SpikingLM::params() const {
    SpikingLM* self = const_cast<SpikingLM*>(this);
    std::vector<Param*> ps = self->params();
    return std::vector<const Param*>(ps.begin(), ps.end());
}

size_t SpikingLM::num_params() const {
    size_t n = 0;
    for (const Param* p : params()) n += (size_t)p->size();
    return n;
}

void SpikingLM::zero_grad() {
    for (Param* p : params()) p->zero_grad();
}

// ---------------------------------------------------------------------------
// Forward: one time step per byte, layers evaluated one after another
// ---------------------------------------------------------------------------
void SpikingLM::forward(const int* idx, int B, int T) {
    const int V = cfg.vocab, H = cfg.hidden, L = cfg.n_layer;
    const size_t NB = (size_t)B;
    const size_t N = (size_t)T * B;

    cache.B = B;
    cache.T = T;
    cache.idx.assign(idx, idx + N);
    cache.s.assign(L, std::vector<float>());
    cache.v.assign(L, std::vector<float>());
    for (int l = 0; l < L; ++l) {
        cache.s[l].assign(N * H, 0.0f);
        cache.v[l].assign(N * H, 0.0f);
    }
    cache.logits.assign(N * V, 0.0f);

    for (int l = 0; l < L; ++l) {
        SpLayer& Lp = layers[l];
        for (int t = 0; t < T; ++t) {
            float* v = cache.v[l].data() + (size_t)t * B * H;
            float* s = cache.s[l].data() + (size_t)t * B * H;

            // membrane: leak + subtractive reset, or a fresh start at t = 0
            if (t == 0) {
                std::fill(v, v + NB * H, 0.0f);
            } else {
                const float* vp = cache.v[l].data() + (size_t)(t - 1) * B * H;
                const float* sp = cache.s[l].data() + (size_t)(t - 1) * B * H;
                for (size_t i = 0; i < NB * H; ++i) v[i] = cfg.beta * vp[i] - cfg.theta * sp[i];
            }

            // input current: layer 0 reads the one-hot byte, deeper layers the
            // spikes of the layer below at the same time step
            if (l == 0) {
                // Input window: the current byte, plus the previous one when the
                // window allows it. Layer 1 can then form "byte pair ∈ S" cells by
                // thresholding the sum of two layer-0 spike groups, which a single
                // linear input current could never do.
                for (int b = 0; b < B; ++b) {
                    float* vb = v + (size_t)b * H;
                    const int tok = idx[(size_t)t * B + b];
                    const float* row = Lp.w_in.v.data() + (size_t)tok * H;
                    for (int h = 0; h < H; ++h) vb[h] += row[h];
                    if (cfg.input_bytes > 1 && t > 0) {
                        const int prev = idx[(size_t)(t - 1) * B + b];
                        const float* prow = Lp.w_in.v.data() + (size_t)prev * H;
                        for (int h = 0; h < H; ++h) vb[h] += prow[h];
                    }
                }
            } else {
                gemm_accum(cache.s[l - 1].data() + (size_t)t * B * H, Lp.w_in.v.data(), v, B, H, H);
            }

            // recurrent current from the previous time step
            if (t > 0)
                gemm_accum(cache.s[l].data() + (size_t)(t - 1) * B * H, Lp.w_rec.v.data(), v, B, H,
                           H);

            // bias current, threshold, spike. The bias belongs to the membrane
            // equation (I_t = W_in x_t + W_rec s_{t-1} + b), so it is added to
            // v here and inherited by later steps through the leak -- which is
            // also what makes dB = sum_t dv_t the correct bias gradient.
            for (int b = 0; b < B; ++b) {
                float* vb = v + (size_t)b * H;
                float* sb = s + (size_t)b * H;
                for (int h = 0; h < H; ++h) {
                    vb[h] += Lp.b.v[h];
                    const float x = vb[h] - cfg.theta;
                    sb[h] = cfg.soft ? spike_smooth(x, cfg.slope) : spike_hard(x);
                }
            }
        }
    }

    // readout from the spikes of every layer at this time step
    for (int t = 0; t < T; ++t) {
        float* lg = cache.logits.data() + (size_t)t * B * V;
        for (int l = 0; l < L; ++l)
            gemm_accum(cache.s[l].data() + (size_t)t * B * H, w_out.v.data() + (size_t)l * H * V,
                       lg, B, H, V);
        for (int b = 0; b < B; ++b) {
            float* lgb = lg + (size_t)b * V;
            for (int v = 0; v < V; ++v) lgb[v] += b_out.v[v];
        }
    }
}

float SpikingLM::cross_entropy(const int* targets, int B, int T) const {
    const int V = cfg.vocab;
    const int N = T * B;
    double loss = 0.0;
    for (int n = 0; n < N; ++n) {
        const float* lg = cache.logits.data() + (size_t)n * V;
        float mx = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < V; ++v) mx = std::max(mx, lg[v]);
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
        loss += (mx + std::log(sum)) - (double)lg[targets[n]];
    }
    return (float)(loss / (double)N);
}

// ---------------------------------------------------------------------------
// Backward: backpropagation through time with the surrogate spike derivative
// ---------------------------------------------------------------------------
float SpikingLM::forward_backward(const int* idx, const int* targets, int B, int T) {
    forward(idx, B, T);
    const int V = cfg.vocab, H = cfg.hidden, L = cfg.n_layer;
    const int N = T * B;

    // --- cross entropy over every time step ---------------------------------
    cache.dlogits.assign((size_t)N * V, 0.0f);
    double total = 0.0;
    for (int n = 0; n < N; ++n) {
        const float* lg = cache.logits.data() + (size_t)n * V;
        float* dl = cache.dlogits.data() + (size_t)n * V;
        float mx = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < V; ++v) mx = std::max(mx, lg[v]);
        double sum = 0.0;
        for (int v = 0; v < V; ++v) {
            dl[v] = (float)std::exp((double)lg[v] - mx);
            sum += dl[v];
        }
        const float inv = (float)(1.0 / sum);
        for (int v = 0; v < V; ++v) dl[v] *= inv;
        dl[targets[n]] -= 1.0f;
        total += (mx + std::log(sum)) - (double)lg[targets[n]];
    }
    const float scale = 1.0f / (float)N;
    for (size_t i = 0; i < cache.dlogits.size(); ++i) cache.dlogits[i] *= scale;
    const float loss = (float)(total * (double)scale);

    // --- readout ------------------------------------------------------------
    for (int l = 0; l < L; ++l)
        matmul_dB(cache.s[l].data(), cache.dlogits.data(), w_out.g.data() + (size_t)l * H * V, N, H,
                  V);
    for (int n = 0; n < N; ++n) {
        const float* dl = cache.dlogits.data() + (size_t)n * V;
        for (int v = 0; v < V; ++v) b_out.g[v] += dl[v];
    }
    cache.ds_out.assign((size_t)L * N * H, 0.0f);
    for (int l = 0; l < L; ++l)
        matmul_dA(cache.dlogits.data(), w_out.v.data() + (size_t)l * H * V,
                  cache.ds_out.data() + (size_t)l * N * H, N, H, V);

    // --- per-layer gradient buffers ----------------------------------------
    cache.ds.assign(L, std::vector<float>());
    cache.dv.assign(L, std::vector<float>());
    for (int l = 0; l < L; ++l) {
        cache.ds[l].assign((size_t)N * H, 0.0f);
        cache.dv[l].assign((size_t)N * H, 0.0f);
    }
    for (int l = 0; l < L; ++l)
        for (size_t i = 0; i < (size_t)N * H; ++i) cache.ds[l][i] += cache.ds_out[(size_t)l * N * H + i];

    // Firing-rate penalty: loss += λ·mean over layers of mean(s), so every
    // spike also pays a small price. Without it a cross-entropy-trained LIF
    // network drifts to ~75% of neurons firing at every step, which is not a
    // sparse code.
    if (cfg.sparsity > 0.0f) {
        const float w = cfg.sparsity / (float)((size_t)L * (size_t)N * H);
        for (int l = 0; l < L; ++l)
            for (size_t i = 0; i < (size_t)N * H; ++i) cache.ds[l][i] += w;
    }

    for (int l = L - 1; l >= 0; --l) {
        SpLayer& Lp = layers[l];
        float* ds = cache.ds[l].data();
        float* dv = cache.dv[l].data();
        const float* v = cache.v[l].data();

        for (int t = T - 1; t >= 0; --t) {
            float* dst = ds + (size_t)t * B * H;
            float* dvt = dv + (size_t)t * B * H;
            const float* vt = v + (size_t)t * B * H;

            // spike -> membrane, through the surrogate derivative
            for (int i = 0; i < B * H; ++i) dvt[i] += dst[i] * spike_surrogate(vt[i] - cfg.theta, cfg.slope);

            // dI_t goes into the input weights
            if (l == 0) {
                for (int b = 0; b < B; ++b) {
                    const float* dvb = dvt + (size_t)b * H;
                    const int tok = cache.idx[(size_t)t * B + b];
                    float* row = Lp.w_in.g.data() + (size_t)tok * H;
                    for (int h = 0; h < H; ++h) row[h] += dvb[h];
                    if (cfg.input_bytes > 1 && t > 0) {
                        const int prev = cache.idx[(size_t)(t - 1) * B + b];
                        float* prow = Lp.w_in.g.data() + (size_t)prev * H;
                        for (int h = 0; h < H; ++h) prow[h] += dvb[h];
                    }
                }
            } else {
                matmul_dB(cache.s[l - 1].data() + (size_t)t * B * H, dvt, Lp.w_in.g.data(), B, H,
                          H);
                // gradient flows into the spikes of the layer below
                matmul_dA(dvt, Lp.w_in.v.data(), cache.ds[l - 1].data() + (size_t)t * B * H, B, H,
                          H);
            }

            // dI_t also goes into the recurrent weights and the bias
            if (t > 0) {
                matmul_dB(cache.s[l].data() + (size_t)(t - 1) * B * H, dvt, Lp.w_rec.g.data(), B, H,
                          H);
            }
            for (int b = 0; b < B; ++b) {
                const float* dvb = dvt + (size_t)b * H;
                for (int h = 0; h < H; ++h) Lp.b.g[h] += dvb[h];
            }

            // v_t = β·v_{t-1} + W_rec s_{t-1} + ... - θ·s_{t-1}
            if (t > 0) {
                float* dsp = ds + (size_t)(t - 1) * B * H;
                float* dvp = dv + (size_t)(t - 1) * B * H;
                matmul_dA(dvt, Lp.w_rec.v.data(), dsp, B, H, H);
                for (int i = 0; i < B * H; ++i) {
                    dsp[i] -= cfg.theta * dvt[i];  // subtractive reset
                    dvp[i] += cfg.beta * dvt[i];   // membrane leak
                }
            }
        }
    }
    return loss;
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------
static int sample_from(const float* lg, int V, float temperature, int top_k, std::mt19937& rng) {
    if (temperature <= 0.0f) return (int)(std::max_element(lg, lg + V) - lg);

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
    return order[pick];
}

std::vector<int> SpikingLM::generate(const std::vector<int>& prompt, int max_new,
                                     float temperature, int top_k, std::mt19937& rng) {
    const int H = cfg.hidden, L = cfg.n_layer, V = cfg.vocab;
    std::vector<std::vector<float>> v(L, std::vector<float>(H, 0.0f));
    std::vector<std::vector<float>> s(L, std::vector<float>(H, 0.0f));
    std::vector<int> ids = prompt;
    if (ids.empty()) ids.push_back('\n');

    std::vector<float> logits(V, 0.0f), nv(H, 0.0f);
    int prev_tok = -1;  // for the byte-pair input window (unused at window length 1)

    // Advance the network by one byte and leave the next-byte logits in logits.
    auto step = [&](int tok) {
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < H; ++h)
                nv[h] = cfg.beta * v[l][h] - cfg.theta * s[l][h] + layers[l].b.v[h];
            if (l == 0) {
                const float* row = layers[0].w_in.v.data() + (size_t)tok * H;
                for (int h = 0; h < H; ++h) nv[h] += row[h];
                if (cfg.input_bytes > 1 && prev_tok >= 0) {
                    const float* prow = layers[0].w_in.v.data() + (size_t)prev_tok * H;
                    for (int h = 0; h < H; ++h) nv[h] += prow[h];
                }
            } else {
                for (int i = 0; i < H; ++i) {
                    const float a = s[l - 1][i];
                    if (a == 0.0f) continue;
                    const float* wr = layers[l].w_in.v.data() + (size_t)i * H;
                    for (int h = 0; h < H; ++h) nv[h] += a * wr[h];
                }
            }
            for (int i = 0; i < H; ++i) {
                const float a = s[l][i];
                if (a == 0.0f) continue;
                const float* wr = layers[l].w_rec.v.data() + (size_t)i * H;
                for (int h = 0; h < H; ++h) nv[h] += a * wr[h];
            }
            for (int h = 0; h < H; ++h) {
                const float x = nv[h] - cfg.theta;
                s[l][h] = cfg.soft ? spike_smooth(x, cfg.slope) : spike_hard(x);
            }
            v[l].swap(nv);
        }
        prev_tok = tok;
        for (int c = 0; c < V; ++c) logits[c] = b_out.v[c];
        for (int l = 0; l < L; ++l)
            for (int i = 0; i < H; ++i) {
                const float a = s[l][i];
                if (a == 0.0f) continue;
                const float* wo = w_out.v.data() + ((size_t)l * H + i) * V;
                for (int c = 0; c < V; ++c) logits[c] += a * wo[c];
            }
    };

    for (int tok : ids) step(tok);  // prime on the prompt
    for (int i = 0; i < max_new; ++i) {
        const int next = sample_from(logits.data(), V, temperature, top_k, rng);
        ids.push_back(next);
        step(next);
    }
    return ids;
}

std::vector<float> SpikingLM::firing_rate() const {
    std::vector<float> rates(cfg.n_layer, 0.0f);
    for (int l = 0; l < cfg.n_layer; ++l) {
        if (cache.s[l].empty()) continue;
        double sum = 0.0;
        for (float x : cache.s[l]) sum += x;
        rates[l] = (float)(sum / (double)cache.s[l].size());
    }
    return rates;
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------
static const char kSpikeMagic[8] = {'L', 'U', 'A', 'X', 'X', 'S', 'N', '1'};

bool SpikingLM::save(const std::string& path, const std::string& note) const {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;

    std::vector<const Param*> ps = params();
    int64_t nfloats = 0;
    for (const Param* p : ps) nfloats += p->size();

    // v2 adds the surrogate slope and the input window to the header: both
    // change the forward pass, so a checkpoint without them would silently
    // generate with the wrong dynamics. v1 files still load (slope 1, 1 byte).
    int32_t version = 2;
    int32_t hdr[3] = {cfg.vocab, cfg.n_layer, cfg.hidden};
    float hp[5] = {cfg.beta, cfg.theta, cfg.soft ? 1.0f : 0.0f, cfg.slope,
                   (float)cfg.input_bytes};
    int32_t ntensors = (int32_t)ps.size();
    int32_t note_len = (int32_t)note.size();

    bool ok = true;
    ok &= fwrite(kSpikeMagic, 1, 8, f) == 8;
    ok &= fwrite(&version, sizeof(int32_t), 1, f) == 1;
    ok &= fwrite(hdr, sizeof(int32_t), 3, f) == 3;
    ok &= fwrite(hp, sizeof(float), 5, f) == 5;
    ok &= fwrite(&ntensors, sizeof(int32_t), 1, f) == 1;
    ok &= fwrite(&nfloats, sizeof(int64_t), 1, f) == 1;
    ok &= fwrite(&note_len, sizeof(int32_t), 1, f) == 1;
    if (note_len > 0) ok &= fwrite(note.data(), 1, (size_t)note_len, f) == (size_t)note_len;
    for (const Param* p : ps)
        ok &= fwrite(p->v.data(), sizeof(float), (size_t)p->size(), f) == (size_t)p->size();
    ok &= fclose(f) == 0;
    return ok;
}

bool SpikingLM::load(const std::string& path, std::string* note) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;

    char magic[8];
    int32_t version = 0, ntensors = 0, note_len = 0;
    int32_t hdr[3] = {0, 0, 0};
    float hp[5] = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f};
    int64_t nfloats = 0;

    bool ok = fread(magic, 1, 8, f) == 8;
    ok = ok && memcmp(magic, kSpikeMagic, 8) == 0;
    ok = ok && fread(&version, sizeof(int32_t), 1, f) == 1 && (version == 1 || version == 2);
    ok = ok && fread(hdr, sizeof(int32_t), 3, f) == 3;
    ok = ok && fread(hp, sizeof(float), (size_t)(version >= 2 ? 5 : 3), f) == (size_t)(version >= 2 ? 5 : 3);
    ok = ok && fread(&ntensors, sizeof(int32_t), 1, f) == 1;
    ok = ok && fread(&nfloats, sizeof(int64_t), 1, f) == 1;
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

    SpikingConfig c;
    c.vocab = hdr[0];
    c.n_layer = hdr[1];
    c.hidden = hdr[2];
    c.beta = hp[0];
    c.theta = hp[1];
    c.soft = hp[2] != 0.0f;
    c.slope = hp[3];
    c.input_bytes = (int)hp[4];
    if (!c.valid(nullptr)) {
        fclose(f);
        return false;
    }
    init(c, 1234);

    std::vector<Param*> ps = params();
    int64_t total = 0;
    for (Param* p : ps) total += p->size();
    if ((int32_t)ps.size() != ntensors || total != nfloats) {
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
