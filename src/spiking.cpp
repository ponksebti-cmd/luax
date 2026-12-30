// luax — spiking neural network: LIF dynamics, surrogate BPTT, and the
// "brain" machinery (adaptation, E/I populations, Dale's law, homeostasis).
#include "spiking.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace luax {

bool SpikingConfig::valid(std::string* err) const {
    auto fail = [&](const char* msg) {
        if (err) *err = msg;
        return false;
    };
    if (vocab < 2 || vocab > 65536) return fail("vocab out of range");
    if (n_layer < 1 || n_layer > 16) return fail("n_layer out of range");
    if (hidden < 1 || hidden > 8192) return fail("hidden out of range");
    if (beta < 0.0f || beta > 1.0f) return fail("beta must be in [0,1]");
    if (theta <= 0.0f) return fail("theta must be positive");
    if (sparsity < 0.0f) return fail("sparsity must be >= 0");
    if (slope <= 0.0f) return fail("slope must be positive");
    if (input_bytes < 1 || input_bytes > 8) return fail("input_bytes out of range");
    if (adapt < 0.0f) return fail("adapt must be >= 0");
    if (adapt_rho < 0.0f || adapt_rho >= 1.0f) return fail("adapt_rho must be in [0,1)");
    if (inhibit < 0.0f || inhibit >= 1.0f) return fail("inhibit must be in [0,1)");
    if (gain <= 0.0f) return fail("gain must be positive");
    return true;
}

// ---------------------------------------------------------------------------
// Construction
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
        // Per-neuron threshold. Inhibitory cells get a lower threshold, exactly
        // as fast-spiking interneurons do: they are easier to recruit, which is
        // what makes feedback inhibition fast enough to matter.
        L.theta.init("theta", 1, H, rng, 0.0f, true, cfg.theta);
        L.inhib.assign((size_t)H, 0);
        for (int h = 0; h < H; ++h) {
            L.inhib[(size_t)h] = sp_is_inhibitory(l, h, cfg.inhibit) ? 1 : 0;
            if (L.inhib[(size_t)h]) L.theta.v[(size_t)h] = 0.8f * cfg.theta;
        }
    }
    w_out.init("w_out", cfg.n_layer * H, V, rng, 1.0f / sqrtf((float)H));
    b_out.init("b_out", 1, V, rng, 0.0f, true, 0.0f);

    rate_ema.assign((size_t)cfg.n_layer, std::vector<float>((size_t)H, -1.0f));
    cache = Cache{};
    if (cfg.dale) apply_dales_law();
}

std::vector<Param*> SpikingLM::params() {
    std::vector<Param*> ps;
    ps.reserve((size_t)cfg.n_layer * 4 + 2);
    for (SpLayer& L : layers) {
        ps.push_back(&L.w_in);
        ps.push_back(&L.w_rec);
        ps.push_back(&L.b);
        ps.push_back(&L.theta);
    }
    ps.push_back(&w_out);
    ps.push_back(&b_out);
    return ps;
}

std::vector<const Param*> SpikingLM::params() const {
    SpikingLM* self = const_cast<SpikingLM*>(this);
    std::vector<Param*> ps = self->params();
    return std::vector<const Param*>(ps.begin(), ps.end());
}

std::vector<Param*> SpikingLM::trainable() {
    std::vector<Param*> ps = params();
    ps.erase(std::remove_if(ps.begin(), ps.end(),
                            [](Param* p) { return p->name == "theta"; }),
             ps.end());
    return ps;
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
// Brain housekeeping
// ---------------------------------------------------------------------------
void SpikingLM::apply_dales_law() {
    const int H = cfg.hidden, V = cfg.vocab, L = cfg.n_layer;
    for (int l = 0; l < L; ++l) {
        SpLayer& Lp = layers[l];
        for (int i = 0; i < H; ++i) {
            const bool inh = Lp.inhib[(size_t)i] != 0;
            // outgoing synapses: this neuron's row of the recurrent matrix, its
            // row of the next layer's input matrix, and its slice of the readout
            float* wr = Lp.w_rec.v.data() + (size_t)i * H;
            for (int j = 0; j < H; ++j) wr[j] = inh ? std::min(wr[j], 0.0f) : std::max(wr[j], 0.0f);
            if (l + 1 < L) {
                float* wi = layers[l + 1].w_in.v.data() + (size_t)i * H;
                for (int j = 0; j < H; ++j) wi[j] = inh ? std::min(wi[j], 0.0f) : std::max(wi[j], 0.0f);
            }
            float* wo = w_out.v.data() + ((size_t)l * H + i) * (size_t)V;
            for (int v = 0; v < V; ++v) wo[v] = inh ? std::min(wo[v], 0.0f) : std::max(wo[v], 0.0f);
        }
    }
}

int SpikingLM::dale_violations() const {
    const int H = cfg.hidden, V = cfg.vocab, L = cfg.n_layer;
    int bad = 0;
    for (int l = 0; l < L; ++l) {
        const SpLayer& Lp = layers[l];
        for (int i = 0; i < H; ++i) {
            const bool inh = Lp.inhib[(size_t)i] != 0;
            for (int j = 0; j < H; ++j) {
                const float w = Lp.w_rec.v[(size_t)i * H + j];
                if (inh ? (w > 0.0f) : (w < 0.0f)) ++bad;
                if (l + 1 < L) {
                    const float u = layers[l + 1].w_in.v[(size_t)i * H + j];
                    if (inh ? (u > 0.0f) : (u < 0.0f)) ++bad;
                }
            }
            for (int v = 0; v < V; ++v) {
                const float w = w_out.v[((size_t)l * H + i) * (size_t)V + v];
                if (inh ? (w > 0.0f) : (w < 0.0f)) ++bad;
            }
        }
    }
    return bad;
}

void SpikingLM::homeostasis(float eta, float target, float dt) {
    const int L = cfg.n_layer, H = cfg.hidden;
    const int B = cache.B, T = cache.T;
    if (B <= 0 || T <= 0 || eta <= 0.0f) return;
    const size_t N = (size_t)T * (size_t)B;

    for (int l = 0; l < L; ++l) {
        if (cache.s[l].empty()) continue;
        SpLayer& Lp = layers[l];
        for (int h = 0; h < H; ++h) {
            double sum = 0.0;
            for (size_t n = 0; n < N; ++n) sum += cache.s[l][n * H + (size_t)h];
            const float rate = (float)(sum / (double)N);
            float& ema = rate_ema[(size_t)l][(size_t)h];
            if (ema < 0.0f) ema = rate;  // bootstrap on the first call
            ema += dt * (rate - ema);
            // Threshold follows the error: too much firing -> raise it. The
            // band is deliberately narrow (a quarter to four times the initial
            // threshold): a runaway threshold kills the network, and a network
            // that cannot fire cannot recover, because a silent neuron's
            // surrogate gradient is exactly zero.
            const float th = Lp.theta.v[(size_t)h] + eta * (ema - target);
            Lp.theta.v[(size_t)h] = std::max(0.25f * cfg.theta, std::min(4.0f * cfg.theta, th));
        }
    }
}

void SpikingLM::synaptic_scaling(float eta, float target, float dt) {
    const int L = cfg.n_layer, H = cfg.hidden;
    const int B = cache.B, T = cache.T;
    if (B <= 0 || T <= 0 || eta <= 0.0f) return;
    const size_t N = (size_t)T * (size_t)B;

    for (int l = 0; l < L; ++l) {
        if (cache.s[l].empty()) continue;
        SpLayer& Lp = layers[l];
        const int in = Lp.w_in.rows;
        for (int h = 0; h < H; ++h) {
            double sum = 0.0;
            for (size_t n = 0; n < N; ++n) sum += cache.s[l][n * H + (size_t)h];
            const float rate = (float)(sum / (double)N);
            float& ema = rate_ema[(size_t)l][(size_t)h];
            if (ema < 0.0f) ema = rate;
            ema += dt * (rate - ema);
            // >1 when the neuron is too quiet, <1 when it fires too much
            float factor = 1.0f - eta * (ema - target);
            factor = std::max(0.98f, std::min(1.02f, factor));
            for (int i = 0; i < in; ++i) Lp.w_in.v[(size_t)i * H + h] *= factor;
            for (int i = 0; i < H; ++i) Lp.w_rec.v[(size_t)i * H + h] *= factor;
            Lp.b.v[(size_t)h] *= factor;
        }
    }
}

// ---------------------------------------------------------------------------
// Forward: one time step per byte, layers evaluated one after another
// ---------------------------------------------------------------------------
void SpikingLM::forward(const int* idx, int B, int T, const uint8_t* drive) {
    const int V = cfg.vocab, H = cfg.hidden, L = cfg.n_layer;
    const size_t NB = (size_t)B;
    const size_t N = (size_t)T * B;
    const float g = cfg.gain;

    cache.B = B;
    cache.T = T;
    cache.idx.assign(idx, idx + N);
    cache.s.assign(L, std::vector<float>());
    cache.v.assign(L, std::vector<float>());
    cache.a.assign(L, std::vector<float>());
    cache.r.assign(L, std::vector<float>());
    for (int l = 0; l < L; ++l) {
        cache.s[l].assign(N * (size_t)H, 0.0f);
        cache.v[l].assign(N * (size_t)H, 0.0f);
        cache.a[l].assign(N * (size_t)H, 0.0f);
        cache.r[l].assign(N * (size_t)H, 0.0f);
    }
    cache.logits.assign(N * (size_t)V, 0.0f);

    std::vector<float> cur(NB * (size_t)H, 0.0f);  // synaptic current, B*H per step

    for (int l = 0; l < L; ++l) {
        SpLayer& Lp = layers[l];
        const float* theta = Lp.theta.v.data();
        for (int t = 0; t < T; ++t) {
            float* v = cache.v[l].data() + (size_t)t * B * H;
            float* s = cache.s[l].data() + (size_t)t * B * H;
            float* a = cache.a[l].data() + (size_t)t * B * H;

            // adaptation trace: a_t = rho·a_{t-1} + s_{t-1}  (a_0 = 0)
            if (t > 0) {
                const float* ap = cache.a[l].data() + (size_t)(t - 1) * B * H;
                const float* sp = cache.s[l].data() + (size_t)(t - 1) * B * H;
                for (size_t i = 0; i < NB * H; ++i) a[i] = cfg.adapt_rho * ap[i] + sp[i];
            } else {
                std::fill(a, a + NB * H, 0.0f);
            }

            // membrane: leak and subtractive reset, or a fresh start at t = 0
            if (t == 0) {
                std::fill(v, v + NB * H, 0.0f);
            } else {
                const float* vp = cache.v[l].data() + (size_t)(t - 1) * B * H;
                const float* sp = cache.s[l].data() + (size_t)(t - 1) * B * H;
                for (size_t i = 0; i < NB * H; ++i)
                    v[i] = cfg.beta * vp[i] - theta[i % (size_t)H] * sp[i];
            }

            // synaptic current: layer 0 reads the one-hot byte, deeper layers
            // read the spikes of the layer below at the same time step
            std::fill(cur.begin(), cur.end(), 0.0f);
            if (l == 0) {
                // drive[t] == 0 means no sensory input at this step: the layer
                // gets no current at all and has to rely on its own recurrence
                for (int b = 0; b < B && (!drive || drive[t]); ++b) {
                    float* cb = cur.data() + (size_t)b * H;
                    const int tok = idx[(size_t)t * B + b];
                    const float* row = Lp.w_in.v.data() + (size_t)tok * H;
                    for (int h = 0; h < H; ++h) cb[h] += row[h];
                    if (cfg.input_bytes > 1 && t > 0) {
                        const int prev = idx[(size_t)(t - 1) * B + b];
                        const float* prow = Lp.w_in.v.data() + (size_t)prev * H;
                        for (int h = 0; h < H; ++h) cb[h] += prow[h];
                    }
                }
            } else {
                gemm_accum(cache.s[l - 1].data() + (size_t)t * B * H, Lp.w_in.v.data(), cur.data(),
                           B, H, H);
            }
            if (t > 0)
                gemm_accum(cache.s[l].data() + (size_t)(t - 1) * B * H, Lp.w_rec.v.data(),
                           cur.data(), B, H, H);

            // gain (neuromodulation), bias, threshold + adaptation, spike
            for (int b = 0; b < B; ++b) {
                float* vb = v + (size_t)b * H;
                float* sb = s + (size_t)b * H;
                const float* ab = a + (size_t)b * H;
                const float* cb = cur.data() + (size_t)b * H;
                for (int h = 0; h < H; ++h) {
                    vb[h] += g * cb[h] + Lp.b.v[(size_t)h];
                    const float x = vb[h] - theta[h] - cfg.adapt * ab[h];
                    sb[h] = cfg.soft ? spike_smooth(x, cfg.slope) : spike_hard(x);
                }
            }
        }
    }

    // Readout from a leaky trace of every layer's spikes. With readout_tau = 0
    // this is the instantaneous binary code (r == s), the round-3/4 behaviour;
    // above 0 it is a postsynaptic current, i.e. the synapse integrating what
    // the axon actually delivered.
    for (int t = 0; t < T; ++t) {
        float* lg = cache.logits.data() + (size_t)t * B * V;
        for (int l = 0; l < L; ++l) {
            float* r = cache.r[l].data() + (size_t)t * B * H;
            const float* srow = cache.s[l].data() + (size_t)t * B * H;
            if (t > 0 && cfg.readout_tau > 0.0f) {
                const float* rp = cache.r[l].data() + (size_t)(t - 1) * B * H;
                for (size_t i = 0; i < NB * H; ++i) r[i] = cfg.readout_tau * rp[i] + srow[i];
            } else {
                for (size_t i = 0; i < NB * H; ++i) r[i] = srow[i];
            }
            gemm_accum(r, w_out.v.data() + (size_t)l * H * V, lg, B, H, V);
        }
        for (int b = 0; b < B; ++b) {
            float* lgb = lg + (size_t)b * V;
            for (int v = 0; v < V; ++v) lgb[v] += b_out.v[v];
        }
    }
}

float SpikingLM::cross_entropy(const int* targets, int B, int T, const uint8_t* mask) const {
    const int V = cfg.vocab;
    const int N = T * B;
    double loss = 0.0;
    int counted = 0;
    for (int n = 0; n < N; ++n) {
        if (mask && !mask[n]) continue;
        ++counted;
        const float* lg = cache.logits.data() + (size_t)n * V;
        float mx = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < V; ++v) mx = std::max(mx, lg[v]);
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
        loss += (mx + std::log(sum)) - (double)lg[targets[n]];
    }
    return (float)(loss / (double)std::max(1, counted));
}

// ---------------------------------------------------------------------------
// Backward: backpropagation through time with the surrogate spike derivative.
//
// With per-neuron thresholds and adaptation the forward is
//
//     v_t = β·v_{t-1} + g·I_t + b − θ_i·s_{t-1}
//     x_t = v_t − θ_i − α·a_t ,   s_t = Θ(x_t) ,   a_{t+1} = ρ·a_t + s_t
//
// so with g_t = ∂L/∂x_t (the surrogate term) the reverse pass is
//
//     ∂L/∂v_t      = g_t + β·∂L/∂v_{t+1}
//     ∂L/∂θ_i      = −Σ_t g_t − Σ_{t>0} s_{t-1}·∂L/∂v_t          (two paths: x and reset)
//     ∂L/∂a_t      = −α·g_t + ρ·∂L/∂a_{t+1}
//     ∂L/∂s_{t-1} += ∂L/∂a_t − θ_i·∂L/∂v_t + (feedforward + W_rec paths)
// ---------------------------------------------------------------------------
float SpikingLM::forward_backward(const int* idx, const int* targets, int B, int T,
                                  const uint8_t* mask) {
    forward(idx, B, T);
    const int V = cfg.vocab, H = cfg.hidden, L = cfg.n_layer;
    const int N = T * B;
    const float g = cfg.gain, alpha = cfg.adapt, rho = cfg.adapt_rho;

    // --- cross entropy over every time step ---------------------------------
    cache.dlogits.assign((size_t)N * V, 0.0f);
    double total = 0.0;
    int counted = 0;
    for (int n = 0; n < N; ++n) {
        if (mask && !mask[n]) continue;  // context positions carry no loss
        ++counted;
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
    const float scale = 1.0f / (float)std::max(1, counted);
    for (size_t i = 0; i < cache.dlogits.size(); ++i) cache.dlogits[i] *= scale;
    const float loss = (float)(total * (double)scale);

    // --- readout ------------------------------------------------------------
    for (int l = 0; l < L; ++l)
        matmul_dB(cache.r[l].data(), cache.dlogits.data(), w_out.g.data() + (size_t)l * H * V, N, H,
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
    cache.da.assign(L, std::vector<float>());
    for (int l = 0; l < L; ++l) {
        cache.ds[l].assign((size_t)N * H, 0.0f);
        cache.dv[l].assign((size_t)N * H, 0.0f);
        cache.da[l].assign((size_t)N * H, 0.0f);
    }
    // ds_out holds ∂L/∂r; push it back through the synaptic filter
    // r_t = tau·r_{t-1} + s_t before it reaches the spikes.
    for (int l = 0; l < L; ++l) {
        float* dr = cache.ds_out.data() + (size_t)l * N * H;
        float* ds = cache.ds[l].data();
        for (int t = T - 1; t >= 0; --t) {
            float* drt = dr + (size_t)t * B * H;
            float* dst = ds + (size_t)t * B * H;
            for (size_t i = 0; i < (size_t)B * H; ++i) dst[i] += drt[i];
            if (t > 0 && cfg.readout_tau > 0.0f) {
                float* drp = dr + (size_t)(t - 1) * B * H;
                for (size_t i = 0; i < (size_t)B * H; ++i) drp[i] += cfg.readout_tau * drt[i];
            }
        }
    }

    // Firing-rate penalty: loss += λ·mean over layers of mean(s), so every
    // spike also pays a small price. Without it a cross-entropy-trained LIF
    // network drifts to ~75% of neurons firing at every step, which is not a
    // sparse code.
    if (cfg.sparsity > 0.0f) {
        // The penalty is a mean over all positions, then the whole loss is
        // divided by the number of *counted* positions, so with a mask its
        // gradient scales by N/counted as well. (Identical when unmasked.)
        const float w = cfg.sparsity / ((float)std::max(1, counted) * (float)((size_t)L * (size_t)H));
        for (int l = 0; l < L; ++l)
            for (size_t i = 0; i < (size_t)N * H; ++i) cache.ds[l][i] += w;
    }

    std::vector<float> dg((size_t)B * H, 0.0f);   // gain-scaled ∂L/∂v_t
    std::vector<float> da_cur((size_t)B * H, 0.0f), da_next((size_t)B * H, 0.0f);

    for (int l = L - 1; l >= 0; --l) {
        SpLayer& Lp = layers[l];
        float* ds = cache.ds[l].data();
        float* dv = cache.dv[l].data();
        float* da = cache.da[l].data();
        const float* v = cache.v[l].data();
        const float* a = cache.a[l].data();
        const float* theta = Lp.theta.v.data();

        std::fill(da_next.begin(), da_next.end(), 0.0f);
        for (int t = T - 1; t >= 0; --t) {
            float* dst = ds + (size_t)t * B * H;
            float* dvt = dv + (size_t)t * B * H;
            float* dat = da + (size_t)t * B * H;
            const float* vt = v + (size_t)t * B * H;
            const float* at = a + (size_t)t * B * H;

            // spike -> pre-threshold voltage, through the surrogate derivative
            for (int i = 0; i < B * H; ++i) {
                const int h = i % H;
                const float x = vt[i] - theta[h] - alpha * at[i];
                const float gi = dst[i] * spike_surrogate(x, cfg.slope);
                dvt[i] += gi;
                Lp.theta.g[(size_t)h] -= gi;  // path through x_t
            }

            // ∂L/∂a_t = -α·g_t + ρ·∂L/∂a_{t+1}; a_t feeds s_{t-1}
            for (int i = 0; i < B * H; ++i) {
                const int h = i % H;
                const float x = vt[i] - theta[h] - alpha * at[i];
                const float gi = dst[i] * spike_surrogate(x, cfg.slope);
                dat[i] = -alpha * gi + rho * da_next[i];
            }
            if (t > 0) {
                float* dsp = ds + (size_t)(t - 1) * B * H;
                for (int i = 0; i < B * H; ++i) dsp[i] += dat[i];
            }

            // the current is scaled by the gain, so weight gradients are too
            for (int i = 0; i < B * H; ++i) dg[(size_t)i] = g * dvt[i];

            // dI_t goes into the input weights
            if (l == 0) {
                for (int b = 0; b < B; ++b) {
                    const float* dvb = dg.data() + (size_t)b * H;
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
                matmul_dB(cache.s[l - 1].data() + (size_t)t * B * H, dg.data(), Lp.w_in.g.data(), B,
                          H, H);
                // gradient flows into the spikes of the layer below
                matmul_dA(dg.data(), Lp.w_in.v.data(), cache.ds[l - 1].data() + (size_t)t * B * H,
                          B, H, H);
            }

            // dI_t also goes into the recurrent weights and the bias
            if (t > 0)
                matmul_dB(cache.s[l].data() + (size_t)(t - 1) * B * H, dg.data(), Lp.w_rec.g.data(),
                          B, H, H);
            // the bias is added to the membrane directly, so it is *not*
            // scaled by the gain: use the raw ∂L/∂v_t here, not dg
            for (int b = 0; b < B; ++b) {
                const float* dvb = dvt + (size_t)b * H;
                for (int h = 0; h < H; ++h) Lp.b.g[(size_t)h] += dvb[h];
            }

            // v_t = β·v_{t-1} + g·I_t + b − θ_i·s_{t-1}
            if (t > 0) {
                float* dsp = ds + (size_t)(t - 1) * B * H;
                float* dvp = dv + (size_t)(t - 1) * B * H;
                const float* sp = cache.s[l].data() + (size_t)(t - 1) * B * H;
                matmul_dA(dg.data(), Lp.w_rec.v.data(), dsp, B, H, H);
                for (int i = 0; i < B * H; ++i) {
                    const int h = i % H;
                    dsp[i] -= theta[h] * dvt[i];              // subtractive reset
                    Lp.theta.g[(size_t)h] -= sp[i] * dvt[i];   // reset also depends on θ_i
                    dvp[i] += cfg.beta * dvt[i];               // membrane leak
                }
            }

            for (int i = 0; i < B * H; ++i) da_next[(size_t)i] = dat[i];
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
    std::vector<int> order((size_t)V);
    for (int v = 0; v < V; ++v) order[(size_t)v] = v;
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int a, int b) { return lg[a] > lg[b]; });

    std::vector<float> w((size_t)k);
    float mx = lg[order[0]];
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        w[(size_t)i] = expf((lg[order[(size_t)i]] - mx) / temperature);
        sum += w[(size_t)i];
    }
    std::uniform_real_distribution<float> uni(0.0f, sum);
    float r = uni(rng);
    int pick = k - 1;
    for (int i = 0; i < k; ++i) {
        r -= w[(size_t)i];
        if (r <= 0.0f) {
            pick = i;
            break;
        }
    }
    return order[(size_t)pick];
}

std::vector<int> SpikingLM::generate(const std::vector<int>& prompt, int max_new,
                                     float temperature, int top_k, std::mt19937& rng,
                                     float input_scale) {
    const int H = cfg.hidden, L = cfg.n_layer, V = cfg.vocab;
    std::vector<std::vector<float>> v((size_t)L, std::vector<float>((size_t)H, 0.0f));
    std::vector<std::vector<float>> s((size_t)L, std::vector<float>((size_t)H, 0.0f));
    std::vector<std::vector<float>> a((size_t)L, std::vector<float>((size_t)H, 0.0f));
    std::vector<std::vector<float>> r((size_t)L, std::vector<float>((size_t)H, 0.0f));
    std::vector<int> ids = prompt;
    if (ids.empty()) ids.push_back('\n');

    std::vector<float> logits((size_t)V, 0.0f), nv((size_t)H, 0.0f);
    int prev_tok = -1;  // for the byte-pair input window (unused at window length 1)

    // Advance the network by one byte and leave the next-byte logits in logits.
    auto step = [&](int tok) {
        std::vector<float> cur((size_t)H, 0.0f);
        for (int l = 0; l < L; ++l) {
            const float* theta = layers[l].theta.v.data();
            std::vector<float>& vl = v[(size_t)l];
            std::vector<float>& sl = s[(size_t)l];
            std::vector<float>& al = a[(size_t)l];

            // synaptic current from the layer below (already updated this step)
            std::fill(cur.begin(), cur.end(), 0.0f);
            if (l == 0 && input_scale > 0.0f) {
                const float* row = layers[0].w_in.v.data() + (size_t)tok * H;
                for (int h = 0; h < H; ++h) cur[(size_t)h] += input_scale * row[h];
                if (cfg.input_bytes > 1 && prev_tok >= 0) {
                    const float* prow = layers[0].w_in.v.data() + (size_t)prev_tok * H;
                    for (int h = 0; h < H; ++h) cur[(size_t)h] += input_scale * prow[h];
                }
            } else if (l > 0) {
                for (int i = 0; i < H; ++i) {
                    const float sp = s[(size_t)(l - 1)][(size_t)i];
                    if (sp == 0.0f) continue;
                    const float* wr = layers[l].w_in.v.data() + (size_t)i * H;
                    for (int h = 0; h < H; ++h) cur[(size_t)h] += sp * wr[h];
                }
            }
            // recurrent current from the previous step
            for (int i = 0; i < H; ++i) {
                const float sp = sl[(size_t)i];
                if (sp == 0.0f) continue;
                const float* wr = layers[l].w_rec.v.data() + (size_t)i * H;
                for (int h = 0; h < H; ++h) cur[(size_t)h] += sp * wr[h];
            }

            // membrane, gain, adapted threshold, spike
            for (int h = 0; h < H; ++h) {
                const float membrane =
                    cfg.beta * vl[(size_t)h] - theta[h] * sl[(size_t)h] + layers[l].b.v[(size_t)h];
                nv[(size_t)h] = membrane + cfg.gain * cur[(size_t)h];
                const float x = nv[(size_t)h] - theta[h] - cfg.adapt * al[(size_t)h];
                sl[(size_t)h] = cfg.soft ? spike_smooth(x, cfg.slope) : spike_hard(x);
            }
            vl.swap(nv);
            // adaptation trace picks up the spike it just emitted
            for (int h = 0; h < H; ++h) al[(size_t)h] = cfg.adapt_rho * al[(size_t)h] + sl[(size_t)h];
        }
        prev_tok = tok;

        for (int c = 0; c < V; ++c) logits[(size_t)c] = b_out.v[(size_t)c];
        for (int l = 0; l < L; ++l) {
            std::vector<float>& rl = r[(size_t)l];
            for (int i = 0; i < H; ++i)
                rl[(size_t)i] = (cfg.readout_tau > 0.0f ? cfg.readout_tau * rl[(size_t)i] : 0.0f) +
                                s[(size_t)l][(size_t)i];
        }
        for (int l = 0; l < L; ++l)
            for (int i = 0; i < H; ++i) {
                const float sp = r[(size_t)l][(size_t)i];
                if (sp == 0.0f) continue;
                const float* wo = w_out.v.data() + ((size_t)l * H + i) * (size_t)V;
                for (int c = 0; c < V; ++c) logits[(size_t)c] += sp * wo[c];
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
    std::vector<float> rates((size_t)cfg.n_layer, 0.0f);
    for (int l = 0; l < cfg.n_layer; ++l) {
        if (cache.s[l].empty()) continue;
        double sum = 0.0;
        for (float x : cache.s[l]) sum += x;
        rates[(size_t)l] = (float)(sum / (double)cache.s[l].size());
    }
    return rates;
}

std::vector<std::vector<float>> SpikingLM::neuron_rates() const {
    std::vector<std::vector<float>> out(
        (size_t)cfg.n_layer, std::vector<float>((size_t)cfg.hidden, 0.0f));
    const int H = cfg.hidden;
    const size_t N = (size_t)cache.B * (size_t)cache.T;
    if (N == 0) return out;
    for (int l = 0; l < cfg.n_layer; ++l) {
        if (cache.s[l].empty()) continue;
        for (size_t n = 0; n < N; ++n)
            for (int h = 0; h < H; ++h) out[(size_t)l][(size_t)h] += cache.s[l][n * H + (size_t)h];
        for (int h = 0; h < H; ++h) out[(size_t)l][(size_t)h] /= (float)N;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------
static const char kSpikeMagic[8] = {'L', 'U', 'A', 'X', 'X', 'S', 'N', '1'};

static std::vector<Param*> legacy_params(SpikingLM& m) {
    // v1/v2 checkpoints predate per-neuron thresholds: same tensors, minus theta
    std::vector<Param*> ps;
    for (SpLayer& L : m.layers) {
        ps.push_back(&L.w_in);
        ps.push_back(&L.w_rec);
        ps.push_back(&L.b);
    }
    ps.push_back(&m.w_out);
    ps.push_back(&m.b_out);
    return ps;
}

bool SpikingLM::save(const std::string& path, const std::string& note) const {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;

    std::vector<const Param*> ps = params();
    int64_t nfloats = 0;
    for (const Param* p : ps) nfloats += p->size();

    // v3 adds the brain machinery to the header: adaptation, E/I split, Dale's
    // law and the gain all change the forward pass, so a checkpoint without
    // them would silently generate with the wrong dynamics. v1/v2 still load.
    int32_t version = 4;
    int32_t hdr[3] = {cfg.vocab, cfg.n_layer, cfg.hidden};
    float hp[11] = {cfg.beta,
                    cfg.theta,
                    cfg.soft ? 1.0f : 0.0f,
                    cfg.slope,
                    (float)cfg.input_bytes,
                    cfg.adapt,
                    cfg.adapt_rho,
                    cfg.inhibit,
                    cfg.dale ? 1.0f : 0.0f,
                    cfg.gain,
                    cfg.readout_tau};
    int32_t ntensors = (int32_t)ps.size();
    int32_t note_len = (int32_t)note.size();

    bool ok = true;
    ok &= fwrite(kSpikeMagic, 1, 8, f) == 8;
    ok &= fwrite(&version, sizeof(int32_t), 1, f) == 1;
    ok &= fwrite(hdr, sizeof(int32_t), 3, f) == 3;
    ok &= fwrite(hp, sizeof(float), 11, f) == 11;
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
    float hp[11] = {0.9f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.9f, 0.0f, 0.0f, 1.0f, 0.0f};
    int64_t nfloats = 0;

    bool ok = fread(magic, 1, 8, f) == 8;
    ok = ok && memcmp(magic, kSpikeMagic, 8) == 0;
    ok = ok && fread(&version, sizeof(int32_t), 1, f) == 1 && version >= 1 && version <= 4;
    ok = ok && fread(hdr, sizeof(int32_t), 3, f) == 3;
    const size_t nhp = version >= 4 ? 11 : (version >= 3 ? 10 : (version >= 2 ? 5 : 3));
    ok = ok && fread(hp, sizeof(float), nhp, f) == nhp;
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
    if (version >= 3) {
        c.adapt = hp[5];
        c.adapt_rho = hp[6];
        c.inhibit = hp[7];
        c.dale = hp[8] != 0.0f;
        c.gain = hp[9];
    }
    if (version >= 4) c.readout_tau = hp[10];
    if (!c.valid(nullptr)) {
        fclose(f);
        return false;
    }
    init(c, 1234);

    std::vector<Param*> ps = version >= 3 ? params() : legacy_params(*this);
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
