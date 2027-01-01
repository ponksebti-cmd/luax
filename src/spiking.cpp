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
    if (delay < 1 || delay > 16) return fail("delay must be in [1,16]");
    if (hetero < 0.0f || hetero > 3.0f) return fail("hetero must be in [0,3]");
    if (conn <= 0.0f || conn > 1.0f) return fail("conn must be in (0,1]");
    if (clusters < 0 || clusters > 4096) return fail("clusters out of range");
    if (cluster_boost < 1.0f) return fail("cluster_boost must be >= 1");
    if (adapt_slow < 0.0f) return fail("adapt_slow must be >= 0");
    if (adapt_rho_slow < 0.0f || adapt_rho_slow >= 1.0f) return fail("adapt_rho_slow must be in [0,1)");
    if (substeps < 1 || substeps > 64) return fail("substeps must be in [1,64]");
    if (head < 0 || head > 4)
        return fail("head must be 0 (linear), 1 (liquid), 2 (fast weights), 3 (attention) or "
                    "4 (mlp)");
    if (head_units < 1 || head_units > 256) return fail("head_units must be in [1,256]");
    if (head_dt <= 0.0f || head_dt > 1.0f) return fail("head_dt must be in (0,1]");
    if (head_decay < 0.0f || head_decay >= 1.0f) return fail("head_decay must be in [0,1)");
    if (noise < 0.0f || noise > 10.0f) return fail("noise must be in [0,10]");
    if (astro < 0.0f || astro > 1.0f) return fail("astro must be in [0,1]");
    if (astro_decay <= 0.0f || astro_decay >= 1.0f) return fail("astro_decay must be in (0,1)");
    if (astro_diffuse < 0.0f || astro_diffuse > 0.5f) return fail("astro_diffuse must be in [0,0.5]");
    if (wta < 0 || wta > 8192) return fail("wta out of range");
    if (input_gain < 0.0f || input_gain > 100.0f) return fail("input_gain must be in [0,100]");
    return true;
}

// Keep a synapse matrix's structural zeros at zero: the mask is applied to both
// the value and the gradient, so Adam's moments for a pruned synapse decay
// instead of pushing it back to life.
static void mask_param(Param& p, const std::vector<uint8_t>& mask) {
    if (mask.empty()) return;
    for (size_t k = 0; k < mask.size() && k < p.v.size(); ++k) {
        if (!mask[k]) {
            p.v[k] = 0.0f;
            p.g[k] = 0.0f;
        }
    }
}

// Cluster assignment: a deterministic hash, so a config always rebuilds the same
// clusters and a checkpoint needs to store only the mask.
static int sp_cluster_of(int layer, int neuron, int clusters) {
    if (clusters <= 0) return 0;
    uint32_t h = (uint32_t)neuron * 2246822519u ^ (uint32_t)layer * 3266489917u;
    h ^= h >> 15;
    h *= 0x27d4eb2du;
    h ^= h >> 13;
    return (int)(h % (uint32_t)clusters);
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

    const int H = cfg.hidden, V = cfg.vocab, D = cfg.delay;
    layers.assign(cfg.n_layer, SpLayer{});
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int l = 0; l < cfg.n_layer; ++l) {
        SpLayer& L = layers[l];
        const int in = (l == 0) ? V : H;
        // Enough drive that a fresh network actually fires (~10% of neurons),
        // small enough that it does not saturate at 100%.
        L.w_in.init("w_in", in, H, rng, l == 0 ? 0.6f : 0.5f / sqrtf((float)H));
        // With D delay taps each tap carries 1/sqrt(D) of the drive, so the
        // total recurrent input is unchanged when you add delays: the network
        // gets *slower*, not louder.
        L.w_rec.init("w_rec", D * H, H, rng, 0.9f / sqrtf((float)H * (float)D));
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

        // Heterogeneous cells: log-normal spread on the leak and the threshold.
        // Identical neurons with identical drives fire identically, which is
        // how you end up with H copies of one detector.
        L.beta.assign((size_t)H, cfg.beta);
        L.cluster.assign((size_t)H, 0);
        for (int h = 0; h < H; ++h) {
            if (cfg.hetero > 0.0f) {
                const float jitter = cfg.hetero * nd(rng);
                L.beta[(size_t)h] = std::max(0.0f, std::min(0.999f, cfg.beta * expf(jitter * 0.5f)));
                L.theta.v[(size_t)h] *= expf(jitter);
            }
            L.cluster[(size_t)h] = sp_cluster_of(l, h, cfg.clusters);
        }

        // Structured sparsity: which recurrent synapses exist at all.
        L.mask.clear();
        if (cfg.conn < 1.0f || cfg.clusters > 0) {
            L.mask.assign((size_t)D * H * H, 0);
            // Inside a cluster a synapse is cluster_boost times more likely;
            // p_out is chosen so the overall density stays exactly cfg.conn.
            const float K = (float)std::max(1, cfg.clusters);
            const float boost = cfg.clusters > 0 ? cfg.cluster_boost : 1.0f;
            const float p_out = cfg.conn / (1.0f + (boost - 1.0f) / K);
            const float p_in = std::min(1.0f, p_out * boost);
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            for (int d = 0; d < D; ++d)
                for (int i = 0; i < H; ++i) {
                    for (int j = 0; j < H; ++j) {
                        const bool in_cluster =
                            cfg.clusters > 0 && L.cluster[(size_t)i] == L.cluster[(size_t)j];
                        const float p = in_cluster ? p_in : p_out;
                        L.mask[(size_t)d * H * H + (size_t)i * H + (size_t)j] =
                            uni(rng) < p ? 1 : 0;
                    }
                }
        }
    }
    w_out.init("w_out", cfg.n_layer * H, V, rng, 1.0f / sqrtf((float)H));
    b_out.init("b_out", 1, V, rng, 0.0f, true, 0.0f);

    // Descending projections: one [H, H] matrix per adjacent layer pair.
    w_top.clear();
    if (cfg.topdown && cfg.n_layer > 1) {
        w_top.resize((size_t)cfg.n_layer - 1);
        for (int l = 0; l + 1 < cfg.n_layer; ++l) {
            w_top[(size_t)l].init("w_top", H, H, rng, 0.5f / sqrtf((float)H));
            if (cfg.dale) {
                // a descending fibre from an inhibitory source is inhibitory
                Param& w = w_top[(size_t)l];
                for (int i = 0; i < H; ++i) {
                    const bool inh = layers[(size_t)l + 1].inhib[(size_t)i] != 0;
                    for (int j = 0; j < H; ++j) {
                        float& x = w.v[(size_t)i * H + (size_t)j];
                        x = inh ? std::min(x, 0.0f) : std::max(x, 0.0f);
                    }
                }
            }
        }
    }

    // --- round 8: the head -------------------------------------------------
    const int DR = cfg.n_layer * H, U = cfg.head_units;
    if (cfg.head == 1) {
        // Liquid time-constant units. Small init on the gate and target legs so
        // a fresh head starts near a plain leaky integrator, and a positive
        // floor on the time-constant leg so no unit starts with τ > 1.
        const float sx = 0.5f / sqrtf((float)DR), sz = 0.4f / sqrtf((float)U);
        h_fx.init("h_fx", DR, U, rng, sz);
        h_fi.init("h_fi", DR, U, rng, sx);
        h_ax.init("h_ax", DR, U, rng, sz);
        h_ai.init("h_ai", DR, U, rng, sx);
        h_tau.init("h_tau", DR, U, rng, 0.0f, true, 0.0f);
        h_bf.init("h_bf", 1, U, rng, 0.0f, true, 0.0f);
        h_ba.init("h_ba", 1, U, rng, 0.0f, true, 0.0f);
        h_wo.init("h_wo", U, V, rng, 1.0f / sqrtf((float)U));
    } else if (cfg.head == 2) {
        // Fast weights: keys and queries are tanh-bounded, values are linear.
        const float sx = 0.5f / sqrtf((float)DR);
        g_k.init("g_k", DR, U, rng, sx);
        g_v.init("g_v", DR, V, rng, 0.5f / sqrtf((float)DR));
        g_q.init("g_q", DR, U, rng, sx);
    } else if (cfg.head == 3) {
        // Attention over the trace. The query and key legs start small so the
        // scores begin near zero: a fresh head attends almost uniformly, which
        // is a mean over the whole trace, and has to *learn* to point.
        const float sx = 0.5f / sqrtf((float)DR);
        a_q.init("a_q", DR, U, rng, sx);
        a_k.init("a_k", DR, U, rng, sx);
        a_v.init("a_v", DR, U, rng, sx);
        a_o.init("a_o", U, V, rng, 1.0f / sqrtf((float)U));
    } else if (cfg.head == 4) {
        // MLP on the trace: capacity and nothing else.
        m_h.init("m_h", DR, U, rng, 0.7f / sqrtf((float)DR));
        m_b.init("m_b", 1, U, rng, 0.05f);
        m_o.init("m_o", U, V, rng, 1.0f / sqrtf((float)U));
    }

    // The noise source and the glial grid are both derived from the seed, so a
    // run is reproducible without saving either.
    noise_rng.seed(seed ^ 0x9e3779b9u);

    rate_ema.assign((size_t)cfg.n_layer, std::vector<float>((size_t)H, -1.0f));
    cache = Cache{};
    if (cfg.dale) apply_dales_law();
    apply_structure();
}

std::vector<Param*> SpikingLM::params() {
    std::vector<Param*> ps;
    ps.reserve((size_t)cfg.n_layer * 4 + w_top.size() + 10);
    for (SpLayer& L : layers) {
        ps.push_back(&L.w_in);
        ps.push_back(&L.w_rec);
        ps.push_back(&L.b);
        ps.push_back(&L.theta);
    }
    for (Param& w : w_top) ps.push_back(&w);
    // only the head that exists is a parameter
    if (cfg.head == 1) {
        for (Param* p : {&h_fx, &h_fi, &h_ax, &h_ai, &h_tau, &h_bf, &h_ba, &h_wo}) ps.push_back(p);
    } else if (cfg.head == 2) {
        for (Param* p : {&g_k, &g_v, &g_q}) ps.push_back(p);
    } else if (cfg.head == 3) {
        for (Param* p : {&a_q, &a_k, &a_v, &a_o}) ps.push_back(p);
    } else if (cfg.head == 4) {
        for (Param* p : {&m_h, &m_b, &m_o}) ps.push_back(p);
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
            for (int d = 0; d < cfg.delay; ++d) {
                float* wr = Lp.w_rec.v.data() + (size_t)d * H * H + (size_t)i * H;
                for (int j = 0; j < H; ++j)
                    wr[j] = inh ? std::min(wr[j], 0.0f) : std::max(wr[j], 0.0f);
            }
            if (l + 1 < L) {
                float* wi = layers[l + 1].w_in.v.data() + (size_t)i * H;
                for (int j = 0; j < H; ++j) wi[j] = inh ? std::min(wi[j], 0.0f) : std::max(wi[j], 0.0f);
            }
            float* wo = w_out.v.data() + ((size_t)l * H + i) * (size_t)V;
            for (int v = 0; v < V; ++v) wo[v] = inh ? std::min(wo[v], 0.0f) : std::max(wo[v], 0.0f);
        }
    }
    // Descending projections follow the transmitter of their *source* neuron,
    // which lives in the layer above.
    for (size_t l = 0; l < w_top.size(); ++l) {
        Param& w = w_top[l];
        const SpLayer& src = layers[l + 1];
        for (int i = 0; i < H; ++i) {
            const bool inh = src.inhib[(size_t)i] != 0;
            float* row = w.v.data() + (size_t)i * H;
            for (int j = 0; j < H; ++j) row[j] = inh ? std::min(row[j], 0.0f) : std::max(row[j], 0.0f);
        }
    }
}

void SpikingLM::apply_structure() {
    // Decided by the masks themselves, not by cfg.conn: a reloaded checkpoint
    // carries its own connectivity, and that is what has to be enforced.
    for (SpLayer& L : layers) mask_param(L.w_rec, L.mask);
}

float SpikingLM::structural_density() const {
    const int H = cfg.hidden, D = cfg.delay;
    size_t kept = 0, total = 0;
    for (const SpLayer& L : layers) {
        if (L.mask.empty()) {
            kept += (size_t)D * H * H;
        } else {
            for (uint8_t m : L.mask) kept += m ? 1 : 0;
        }
        total += (size_t)D * H * H;
    }
    return total ? (float)((double)kept / (double)total) : 1.0f;
}

int SpikingLM::dale_violations() const {
    const int H = cfg.hidden, V = cfg.vocab, L = cfg.n_layer;
    int bad = 0;
    for (int l = 0; l < L; ++l) {
        const SpLayer& Lp = layers[l];
        for (int i = 0; i < H; ++i) {
            const bool inh = Lp.inhib[(size_t)i] != 0;
            for (int d = 0; d < cfg.delay; ++d)
                for (int j = 0; j < H; ++j) {
                    const float w = Lp.w_rec.v[(size_t)d * H * H + (size_t)i * H + j];
                    if (inh ? (w > 0.0f) : (w < 0.0f)) ++bad;
                }
            for (int j = 0; j < H; ++j) {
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
            for (int d = 0; d < cfg.delay; ++d)
                for (int i = 0; i < H; ++i)
                    Lp.w_rec.v[(size_t)d * H * H + (size_t)i * H + h] *= factor;
            // incoming descending fibres (source in the layer above) too
            if (l + 1 < L && l < (int)w_top.size())
                for (int i = 0; i < H; ++i) w_top[(size_t)l].v[(size_t)i * H + h] *= factor;
            Lp.b.v[(size_t)h] *= factor;
        }
    }
}

// ---------------------------------------------------------------------------
// Apoptosis: kill the least-driven neurons and grow replacements.
//
// The proxy for "least driven" is the L2 norm of the neuron's incoming weights
// — a neuron nobody has pushed anywhere is one the corpus never needed. The
// replacement gets fresh random incoming weights, a clean threshold and no
// outgoing connections until gradient descent gives it some.
// ---------------------------------------------------------------------------
int SpikingLM::apoptosis(float fraction, uint32_t seed) {
    if (fraction <= 0.0f) return 0;
    std::mt19937 rng(seed);
    const int H = cfg.hidden, V = cfg.vocab, L = cfg.n_layer;
    const int in0 = V;
    int killed = 0;
    for (int l = 0; l < L; ++l) {
        SpLayer& Lp = layers[l];
        const int in = (l == 0) ? in0 : H;
        std::vector<std::pair<float, int>> power((size_t)H);
        for (int h = 0; h < H; ++h) {
            double q = 0.0;
            for (int j = 0; j < in; ++j) q += (double)Lp.w_in.v[(size_t)j * H + h] * Lp.w_in.v[(size_t)j * H + h];
            for (int d = 0; d < cfg.delay; ++d)
                for (int j = 0; j < H; ++j) q += (double)Lp.w_rec.v[(size_t)d * H * H + (size_t)j * H + h] *
                                                 Lp.w_rec.v[(size_t)d * H * H + (size_t)j * H + h];
            power[(size_t)h] = {(float)q, h};
        }
        std::sort(power.begin(), power.end());
        const int n_kill = std::max(1, (int)(fraction * (float)H));
        std::normal_distribution<float> nd(0.0f, 0.5f / sqrtf((float)H));
        for (int k = 0; k < n_kill; ++k) {
            const int h = power[(size_t)k].second;
            for (int j = 0; j < in; ++j) Lp.w_in.v[(size_t)j * H + h] = nd(rng);
            for (int d = 0; d < cfg.delay; ++d)
                for (int j = 0; j < H; ++j)
                    Lp.w_rec.v[(size_t)d * H * H + (size_t)j * H + h] = nd(rng);
            Lp.b.v[(size_t)h] = 0.0f;
            Lp.theta.v[(size_t)h] = cfg.theta;
            ++killed;
        }
    }
    if (cfg.dale) apply_dales_law();
    apply_structure();
    return killed;
}

// ---------------------------------------------------------------------------
// Forward: one time step per byte, layers evaluated one after another
// ---------------------------------------------------------------------------
void SpikingLM::forward(const int* idx, int B, int T, const uint8_t* drive) {
    const int V = cfg.vocab, H = cfg.hidden, L = cfg.n_layer, D = cfg.delay;
    const size_t NB = (size_t)B;
    const size_t N = (size_t)T * B;
    const size_t BH = NB * (size_t)H;
    const float g = cfg.gain;

    cache.B = B;
    cache.T = T;
    cache.idx.assign(idx, idx + N);
    cache.s.assign(L, std::vector<float>());
    cache.v.assign(L, std::vector<float>());
    cache.a.assign(L, std::vector<float>());
    cache.a2.assign(L, std::vector<float>());
    cache.r.assign(L, std::vector<float>());
    for (int l = 0; l < L; ++l) {
        cache.s[l].assign(N * (size_t)H, 0.0f);
        cache.v[l].assign(N * (size_t)H, 0.0f);
        cache.a[l].assign(N * (size_t)H, 0.0f);
        cache.r[l].assign(N * (size_t)H, 0.0f);
        if (cfg.adapt_slow > 0.0f) cache.a2[l].assign(N * (size_t)H, 0.0f);
    }
    // round 9 scratch: glial fields per tick (tiny) and the wta survivor mask
    cache.af.assign(L, std::vector<float>());
    cache.wt.assign(L, std::vector<uint8_t>());
    const size_t AC = (size_t)astro_cw * (size_t)astro_ch;
    if (cfg.astro > 0.0f)
        for (int l = 0; l < L; ++l) cache.af[l].assign((size_t)T * AC, 0.0f);
    if (cfg.wta > 0)
        for (int l = 0; l < L; ++l) cache.wt[l].assign(N * (size_t)H, 1);
    cache.logits.assign(N * (size_t)V, 0.0f);

    std::vector<float> cur(BH, 0.0f);  // synaptic current, B*H per step
    std::vector<float> xbuf((size_t)H, 0.0f);  // pre-threshold voltage, one column

    // Time is the outer loop. That is not an accident: a descending fibre from
    // layer l+1 at t-1 and a feed-forward fibre from layer l-1 at t both have to
    // be readable when layer l is evaluated, so *every* layer is advanced before
    // the clock moves on. It is also the only order in which the backward pass
    // can see both edges (see forward_backward).
    for (int t = 0; t < T; ++t) {
        for (int l = 0; l < L; ++l) {
            SpLayer& Lp = layers[l];
            const float* theta = Lp.theta.v.data();
            const float* beta = Lp.beta.data();
            float* v = cache.v[l].data() + (size_t)t * BH;
            float* s = cache.s[l].data() + (size_t)t * BH;
            float* a = cache.a[l].data() + (size_t)t * BH;

            // Nested clocks: a layer that is not awake on this tick does not
            // update at all. Its membrane freezes (beta = 1, no reset) and it
            // emits nothing, so the layers above it see it every 2^l ticks and
            // silence in between.
            const bool awake = cfg.live(l, t);

            // adaptation traces: a_t = rho·a_{t-1} + s_{t-1}  (a_0 = 0)
            if (t > 0) {
                const float* ap = cache.a[l].data() + (size_t)(t - 1) * BH;
                const float* sp = cache.s[l].data() + (size_t)(t - 1) * BH;
                for (size_t i = 0; i < BH; ++i) a[i] = cfg.adapt_rho * ap[i] + sp[i];
                if (cfg.adapt_slow > 0.0f) {
                    float* a2 = cache.a2[l].data() + (size_t)t * BH;
                    const float* a2p = cache.a2[l].data() + (size_t)(t - 1) * BH;
                    for (size_t i = 0; i < BH; ++i) a2[i] = cfg.adapt_rho_slow * a2p[i] + sp[i];
                }
            } else {
                std::fill(a, a + BH, 0.0f);
            }

            // membrane: leak and subtractive reset, or a fresh start at t = 0
            if (t == 0) {
                std::fill(v, v + BH, 0.0f);
            } else {
                const float* vp = cache.v[l].data() + (size_t)(t - 1) * BH;
                const float* sp = cache.s[l].data() + (size_t)(t - 1) * BH;
                for (int b = 0; b < B; ++b) {
                    float* vb = v + (size_t)b * H;
                    const float* vpb = vp + (size_t)b * H;
                    const float* spb = sp + (size_t)b * H;
                    if (!awake) {
                        for (int h = 0; h < H; ++h) vb[h] = vpb[h];  // frozen solid
                    } else {
                        for (int h = 0; h < H; ++h) vb[h] = beta[h] * vpb[h] - theta[h] * spb[h];
                    }
                }
            }
            if (!awake) {
                std::fill(s, s + BH, 0.0f);
                if (cfg.astro > 0.0f && t > 0)  // the field holds while a layer sleeps
                    std::copy(cache.af[l].begin() + (size_t)(t - 1) * AC,
                              cache.af[l].begin() + (size_t)t * AC,
                              cache.af[l].begin() + (size_t)t * AC);
                continue;
            }

            // synaptic current: sensory input (or the layer below, same tick) ...
            std::fill(cur.begin(), cur.end(), 0.0f);
            if (l == 0) {
                // drive[t] == 0 means no sensory input at this step: the layer
                // gets no current at all and has to rely on its own recurrence
                for (int b = 0; b < B; ++b) {
                    if (drive && !drive[(size_t)t * B + b]) continue;
                    float* cb = cur.data() + (size_t)b * H;
                    const int tok = idx[(size_t)t * B + b];
                    const float ig = cfg.input_gain;
                    const float* row = Lp.w_in.v.data() + (size_t)tok * H;
                    for (int h = 0; h < H; ++h) cb[h] += ig * row[h];
                    if (cfg.input_bytes > 1 && t > 0) {
                        const int prev = idx[(size_t)(t - 1) * B + b];
                        const float* prow = Lp.w_in.v.data() + (size_t)prev * H;
                        for (int h = 0; h < H; ++h) cb[h] += ig * prow[h];
                    }
                }
            } else {
                gemm_accum(cache.s[l - 1].data() + (size_t)t * BH, Lp.w_in.v.data(), cur.data(),
                           B, H, H);
            }
            // ... own spikes over the last `delay` ticks (delay line) ...
            for (int d = 0; d < D; ++d) {
                const int tt = t - 1 - d;
                if (tt < 0) break;
                gemm_accum(cache.s[l].data() + (size_t)tt * BH,
                           Lp.w_rec.v.data() + (size_t)d * H * H, cur.data(), B, H, H);
            }
            // ... and, if enabled, the layer above one tick late.
            if (cfg.topdown && l + 1 < L && t > 0) {
                gemm_accum(cache.s[l + 1].data() + (size_t)(t - 1) * BH,
                           w_top[(size_t)l].v.data(), cur.data(), B, H, H);
            }

            // gain (neuromodulation), bias, threshold + adaptation, spike
            std::normal_distribution<float> gauss(0.0f, 1.0f);
            float* gfield = cfg.astro > 0.0f ? cache.af[l].data() + (size_t)t * AC : nullptr;
            const float* gprev =
                cfg.astro > 0.0f && t > 0 ? cache.af[l].data() + (size_t)(t - 1) * AC : nullptr;
            uint8_t* wt = cfg.wta > 0 ? cache.wt[l].data() + (size_t)t * BH : nullptr;
            for (int b = 0; b < B; ++b) {
                float* vb = v + (size_t)b * H;
                float* sb = s + (size_t)b * H;
                const float* ab = a + (size_t)b * H;
                const float* cb = cur.data() + (size_t)b * H;
                const float* a2b = cfg.adapt_slow > 0.0f
                                       ? cache.a2[l].data() + (size_t)t * BH + (size_t)b * H
                                       : nullptr;
                for (int h = 0; h < H; ++h) {
                    // the glia: transmitter under this neuron scales the incoming
                    // current, so a patch that just burst is briefly harder to drive
                    float gl = 1.0f;
                    if (gfield) {
                        const size_t c = (size_t)(h * (int)AC / H);
                        gl = 1.0f - cfg.astro * tanhf(gprev ? gprev[c] : 0.0f);
                        if (gl < 0.0f) gl = 0.0f;
                    }
                    vb[h] += gl * g * cb[h] + Lp.b.v[(size_t)h];
                    if (cfg.noise > 0.0f) vb[h] += cfg.noise * gauss(noise_rng);
                    float x = vb[h] - theta[h] - cfg.adapt * ab[h];
                    if (a2b) x -= cfg.adapt_slow * a2b[h];
                    xbuf[(size_t)h] = x;
                    sb[h] = cfg.soft ? spike_smooth(x, cfg.slope) : spike_hard(x);
                }
                // k-winner-take-all: only the k most excited neurons of this
                // column speak on this tick. Everyone else is silenced however
                // far above threshold they were — the layer has a budget.
                if (wt) {
                    const int k = std::min(cfg.wta, H);
                    if (k < H) {
                        std::vector<float> xs(xbuf.begin(), xbuf.begin() + H);
                        std::nth_element(xs.begin(), xs.begin() + (H - k), xs.end());
                        const float cut = xs[(size_t)(H - k)];
                        for (int h = 0; h < H; ++h) {
                            const bool keep = xbuf[(size_t)h] >= cut;
                            wt[(size_t)b * H + h] = keep ? 1 : 0;
                            if (!keep) sb[h] = 0.0f;
                        }
                    } else {
                        for (int h = 0; h < H; ++h) wt[(size_t)b * H + h] = 1;
                    }
                }
            }

            // the glia react to this tick's spikes: release where the layer
            // fired, decay everywhere, and diffuse to the neighbouring cells
            if (gfield) {
                const size_t cw = (size_t)astro_cw, ch = (size_t)astro_ch;
                for (size_t c = 0; c < AC; ++c) {
                    gfield[c] = (t > 0 ? gprev[c] : 0.0f) * (1.0f - cfg.astro_decay);
                }
                for (int b = 0; b < B; ++b)
                    for (int h = 0; h < H; ++h) {
                        const size_t c = (size_t)(h * (int)AC / H);
                        gfield[c] += s[(size_t)b * H + h] / (float)B;
                    }
                // 5-point Laplacian, one sweep, in place (Gauss-Seidel: the
                // cells to the left and above have already moved). Nothing is
                // differentiated through here, so asymmetry costs nothing.
                for (size_t cy = 0; cy < ch; ++cy)
                    for (size_t cx = 0; cx < cw; ++cx) {
                        const size_t c = cy * cw + cx;
                        float nb = 0.0f;
                        int n = 0;
                        if (cx > 0) { nb += gfield[c - 1]; ++n; }
                        if (cx + 1 < cw) { nb += gfield[c + 1]; ++n; }
                        if (cy > 0) { nb += gfield[c - cw]; ++n; }
                        if (cy + 1 < ch) { nb += gfield[c + cw]; ++n; }
                        if (n) gfield[c] += cfg.astro_diffuse * (nb / (float)n - gfield[c]);
                    }
            }
        }
    }

    // Readout from a leaky trace of every layer's spikes. With readout_tau = 0
    // this is the instantaneous binary code (r == s), the round-3/4 behaviour;
    // above 0 it is a postsynaptic current, i.e. the synapse integrating what
    // the axon actually delivered.
    const int DR = L * H;
    cache.rv.assign(N * (size_t)DR, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int l = 0; l < L; ++l) {
            float* r = cache.r[l].data() + (size_t)t * BH;
            const float* srow = cache.s[l].data() + (size_t)t * BH;
            if (t > 0 && cfg.readout_tau > 0.0f) {
                const float* rp = cache.r[l].data() + (size_t)(t - 1) * BH;
                for (size_t i = 0; i < BH; ++i) r[i] = cfg.readout_tau * rp[i] + srow[i];
            } else {
                for (size_t i = 0; i < BH; ++i) r[i] = srow[i];
            }
            // the head reads one concatenated [L*H] vector per tick
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < H; ++h)
                    cache.rv[((size_t)t * B + b) * DR + (size_t)l * H + h] = r[(size_t)b * H + h];
        }
    }
    run_head(B, T);
}

// ---------------------------------------------------------------------------
// The head: whatever sits on top of the spikes.
//
// Both heads read x_t = cache.rv[t] (the concatenated spike trace, width D) and
// write cache.logits[t]. They differ in *where the memory is*: the liquid head
// keeps it in a vector of leaky units whose leak the input modulates, the
// fast-weight head keeps it in a V×d matrix of synapses written by outer
// products. Neither is a lookup table over the trace.
// ---------------------------------------------------------------------------
void SpikingLM::run_head(int B, int T) {
    const int V = cfg.vocab, L = cfg.n_layer, H = cfg.hidden;
    const int D = L * H, U = cfg.head_units;
    const int N = T * B;
    if (cfg.head == 0) {
        // the round-3..7 readout, exactly: every layer's trace into one logit row
        for (int t = 0; t < T; ++t) {
            float* lg = cache.logits.data() + (size_t)t * B * V;
            std::fill(lg, lg + (size_t)B * V, 0.0f);
            for (int l = 0; l < L; ++l)
                gemm_accum(cache.r[l].data() + (size_t)t * B * H,
                           w_out.v.data() + (size_t)l * H * V, lg, B, H, V);
        }
        for (int n = 0; n < N; ++n) {
            float* lgn = cache.logits.data() + (size_t)n * V;
            for (int v = 0; v < V; ++v) lgn[v] += b_out.v[(size_t)v];
        }
        return;
    }

    cache.logits.assign((size_t)N * V, 0.0f);
    // Every column of the batch is its own sequence, so the head keeps one
    // state per column — not one per tick shared across the batch.
    if (cfg.head == 1) {
        const float dt = cfg.head_dt;
        cache.hz.assign((size_t)N * U, 0.0f);
        std::vector<float> z((size_t)B * U, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < B; ++b) {
                const float* x = cache.rv.data() + ((size_t)t * B + b) * D;
                float* zb = z.data() + (size_t)b * U;
                float* zn = cache.hz.data() + ((size_t)t * B + b) * U;
                // the legs that read the input do not depend on the unit index
                // of the *state*, only on this unit's weights
                for (int i = 0; i < U; ++i) {
                    float gx = 0.0f, ax = 0.0f, sx = 0.0f;
                    for (int j = 0; j < D; ++j) {
                        const float xj = x[j];
                        gx += h_fi.v[(size_t)j * U + i] * xj;
                        ax += h_ai.v[(size_t)j * U + i] * xj;
                        sx += h_tau.v[(size_t)j * U + i] * xj;
                    }
                    float gz = 0.0f, az = 0.0f;
                    for (int j = 0; j < U; ++j) {
                        gz += h_fx.v[(size_t)j * U + i] * zb[(size_t)j];
                        az += h_ax.v[(size_t)j * U + i] * zb[(size_t)j];
                    }
                    const float f = 1.0f / (1.0f + expf(-(-(gz + gx + h_bf.v[(size_t)i]))));
                    const float A = tanhf(az + ax + h_ba.v[(size_t)i]);
                    const float den = 1.0f + dt * ((1.0f + sx) + f);
                    zn[(size_t)i] = (zb[(size_t)i] + dt * f * A) / den;
                }
                float* lg = cache.logits.data() + ((size_t)t * B + b) * V;
                for (int v = 0; v < V; ++v) lg[v] = b_out.v[(size_t)v];
                for (int i = 0; i < U; ++i) {
                    const float zi = zn[(size_t)i];
                    const float* w = h_wo.v.data() + (size_t)i * V;
                    for (int v = 0; v < V; ++v) lg[v] += zi * w[v];
                }
                for (int i = 0; i < U; ++i) zb[(size_t)i] = zn[(size_t)i];
            }
        }
        return;
    }

    if (cfg.head == 4) {
        // MLP on the trace: one hidden layer over the current tick, no state.
        // The activation is tanh, not relu: relu's dead-unit sparsity buys
        // nothing at 32 units, and its kink makes the gradient discontinuous
        // exactly where the probe's epsilon can straddle it — which is a way to
        // fail a gradient check without any bug in it. hm_h holds the
        // PRE-activation so the backward can recompute the tanh derivative.
        cache.hm_h.assign((size_t)N * U, 0.0f);
        for (int n = 0; n < N; ++n) {
            const float* x = cache.rv.data() + (size_t)n * D;
            float* pre = cache.hm_h.data() + (size_t)n * U;
            for (int i = 0; i < U; ++i) pre[(size_t)i] = m_b.v[(size_t)i];
            for (int j = 0; j < D; ++j) {
                const float xj = x[j];
                if (xj == 0.0f) continue;
                const float* w = m_h.v.data() + (size_t)j * U;
                for (int i = 0; i < U; ++i) pre[(size_t)i] += xj * w[(size_t)i];
            }
            float* lg = cache.logits.data() + (size_t)n * V;
            for (int v = 0; v < V; ++v) lg[v] = b_out.v[(size_t)v];
            for (int i = 0; i < U; ++i) {
                const float hi = tanhf(pre[(size_t)i]);
                if (hi == 0.0f) continue;
                const float* w = m_o.v.data() + (size_t)i * V;
                for (int v = 0; v < V; ++v) lg[v] += hi * w[v];
            }
        }
        return;
    }

    if (cfg.head == 3) {
        // Attention over the trace. The window is causal (j <= t): a tick may
        // look back, never forward, which is what makes the teacher-forced answer
        // scoring legitimate. Uniform at init, because the scores start near zero
        // — the head has to learn to point.
        const float scale = 1.0f / sqrtf((float)U);
        cache.ha_q.assign((size_t)N * U, 0.0f);
        cache.ha_k.assign((size_t)N * U, 0.0f);
        cache.ha_v.assign((size_t)N * U, 0.0f);
        for (int n = 0; n < N; ++n) {
            const float* x = cache.rv.data() + (size_t)n * D;
            float* q = cache.ha_q.data() + (size_t)n * U;
            float* k = cache.ha_k.data() + (size_t)n * U;
            float* val = cache.ha_v.data() + (size_t)n * U;
            for (int j = 0; j < D; ++j) {
                const float xj = x[j];
                if (xj == 0.0f) continue;
                const float* wq = a_q.v.data() + (size_t)j * U;
                const float* wk = a_k.v.data() + (size_t)j * U;
                const float* wv = a_v.v.data() + (size_t)j * U;
                for (int i = 0; i < U; ++i) {
                    q[(size_t)i] += xj * wq[(size_t)i];
                    k[(size_t)i] += xj * wk[(size_t)i];
                    val[(size_t)i] += xj * wv[(size_t)i];
                }
            }
            for (int i = 0; i < U; ++i) {
                q[(size_t)i] = tanhf(q[(size_t)i]);
                k[(size_t)i] = tanhf(k[(size_t)i]);
            }
        }

        cache.ha_w.assign((size_t)N * T, 0.0f);
        std::vector<float> sc((size_t)T), ctx((size_t)U);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const float* qt = cache.ha_q.data() + ((size_t)t * B + b) * U;
                float mx = -1e30f;
                for (int j = 0; j <= t; ++j) {
                    const float* kj = cache.ha_k.data() + ((size_t)j * B + b) * U;
                    float d = 0.0f;
                    for (int i = 0; i < U; ++i) d += qt[(size_t)i] * kj[(size_t)i];
                    sc[(size_t)j] = d * scale;
                    mx = std::max(mx, sc[(size_t)j]);
                }
                float sum = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    sc[(size_t)j] = expf(sc[(size_t)j] - mx);
                    sum += sc[(size_t)j];
                }
                const float inv = 1.0f / sum;
                std::fill(ctx.begin(), ctx.end(), 0.0f);
                float* wb = cache.ha_w.data() + ((size_t)t * B + b) * T;
                for (int j = 0; j <= t; ++j) {
                    const float w = sc[(size_t)j] * inv;
                    wb[(size_t)j] = w;
                    const float* vj = cache.ha_v.data() + ((size_t)j * B + b) * U;
                    for (int i = 0; i < U; ++i) ctx[(size_t)i] += w * vj[(size_t)i];
                }
                float* lg = cache.logits.data() + ((size_t)t * B + b) * V;
                for (int v = 0; v < V; ++v) lg[v] = b_out.v[(size_t)v];
                for (int i = 0; i < U; ++i) {
                    const float ci = ctx[(size_t)i];
                    if (ci == 0.0f) continue;
                    const float* w = a_o.v.data() + (size_t)i * V;
                    for (int v = 0; v < V; ++v) lg[v] += ci * w[v];
                }
            }
        }
        return;
    }

    // head 2: fast weights. A decaying outer-product memory, queried linearly.
    const float lam = cfg.head_decay;
    const size_t MV = (size_t)V * (size_t)U;
    cache.hm.assign((size_t)N * MV, 0.0f);
    std::vector<float> M((size_t)B * MV, 0.0f);
    std::vector<float> key((size_t)U), val((size_t)V), qry((size_t)U);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < B; ++b) {
            const float* x = cache.rv.data() + ((size_t)t * B + b) * D;
            float* Mb = M.data() + (size_t)b * MV;
            for (int i = 0; i < U; ++i) {
                float a = 0.0f, q = 0.0f;
                for (int j = 0; j < D; ++j) {
                    a += g_k.v[(size_t)j * U + i] * x[j];
                    q += g_q.v[(size_t)j * U + i] * x[j];
                }
                key[(size_t)i] = tanhf(a);
                qry[(size_t)i] = tanhf(q);
            }
            for (int v = 0; v < V; ++v) {
                float a = 0.0f;
                for (int j = 0; j < D; ++j) a += g_v.v[(size_t)j * V + v] * x[j];
                val[(size_t)v] = a;
            }
            // read with the memory as it stood *before* this tick's write, so
            // the input can never be its own answer
            float* lg = cache.logits.data() + ((size_t)t * B + b) * V;
            for (int v = 0; v < V; ++v) {
                float a = b_out.v[(size_t)v];
                const float* row = Mb + (size_t)v * U;
                for (int i = 0; i < U; ++i) a += row[(size_t)i] * qry[(size_t)i];
                lg[v] = a;
            }
            for (size_t k = 0; k < MV; ++k) Mb[k] *= lam;
            for (int v = 0; v < V; ++v)
                for (int i = 0; i < U; ++i)
                    Mb[(size_t)v * U + i] += val[(size_t)v] * key[(size_t)i];
            std::copy(Mb, Mb + MV, cache.hm.data() + ((size_t)t * B + b) * MV);
        }
    }
}

// ---------------------------------------------------------------------------
// Backward through the head. Produces ∂L/∂x_t for every tick (the gradient the
// spiking network receives) and the head's own weight gradients.
// ---------------------------------------------------------------------------
void SpikingLM::backward_head(int B, int T) {
    const int V = cfg.vocab, L = cfg.n_layer, H = cfg.hidden;
    const int D = L * H, U = cfg.head_units;
    const int N = T * B;
    // ∂L/∂x_t for every tick, and then one slice of it per layer
    std::vector<float> dx((size_t)N * (size_t)D, 0.0f);

    if (cfg.head == 0) {
        for (int l = 0; l < L; ++l)
            matmul_dB(cache.r[l].data(), cache.dlogits.data(), w_out.g.data() + (size_t)l * H * V, N,
                      H, V);
        for (int n = 0; n < N; ++n) {
            const float* dl = cache.dlogits.data() + (size_t)n * V;
            for (int v = 0; v < V; ++v) b_out.g[v] += dl[v];
        }
        cache.ds_out.assign((size_t)L * N * (size_t)H, 0.0f);
        for (int l = 0; l < L; ++l)
            matmul_dA(cache.dlogits.data(), w_out.v.data() + (size_t)l * H * V,
                      cache.ds_out.data() + (size_t)l * N * H, N, H, V);
        return;
    }

    for (int n = 0; n < N; ++n) {
        const float* dl = cache.dlogits.data() + (size_t)n * V;
        for (int v = 0; v < V; ++v) b_out.g[v] += dl[v];
    }

    if (cfg.head == 4) {
        // ---- mlp on the trace: one relu layer, no state --------------------
        std::vector<float> dpre((size_t)U);
        for (int n = 0; n < N; ++n) {
            const float* dl = cache.dlogits.data() + (size_t)n * V;
            const float* pre = cache.hm_h.data() + (size_t)n * U;
            const float* x = cache.rv.data() + (size_t)n * D;
            float* dxb = dx.data() + (size_t)n * D;
            for (int i = 0; i < U; ++i) {
                const float hi = tanhf(pre[(size_t)i]);
                const float* w = m_o.v.data() + (size_t)i * V;
                float dot = 0.0f;
                for (int v = 0; v < V; ++v) dot += dl[v] * w[v];
                dpre[(size_t)i] = dot * (1.0f - hi * hi);  // d tanh
                if (hi == 0.0f) continue;
                for (int v = 0; v < V; ++v) m_o.g[(size_t)i * V + v] += hi * dl[v];
            }
            for (int i = 0; i < U; ++i) {
                const float dp = dpre[(size_t)i];
                if (dp == 0.0f) continue;
                m_b.g[(size_t)i] += dp;
                for (int j = 0; j < D; ++j) {
                    const float xj = x[j];
                    if (xj == 0.0f) continue;
                    m_h.g[(size_t)j * U + i] += xj * dp;
                    dxb[j] += dp * m_h.v[(size_t)j * U + i];
                }
            }
        }
    } else if (cfg.head == 3) {
        // ---- attention over the trace --------------------------------------
        // logits = b_out + ctx·a_o, ctx_t = Σ_{j<=t} a_tj v_j, a = softmax(causal).
        // Softmax backward in the usual form d(pre)_tj = a_tj·(g_j − Σ_k a_tk g_k)
        // with g_j = <dctx_t, v_j>; v then carries two paths (directly through
        // ctx, and through the scores).
        const float scale = 1.0f / sqrtf((float)U);
        std::vector<float> dctx((size_t)N * U, 0.0f), ctx((size_t)U), g((size_t)T);
        for (int n = 0; n < N; ++n) {
            const float* dl = cache.dlogits.data() + (size_t)n * V;
            float* dc = dctx.data() + (size_t)n * U;
            for (int i = 0; i < U; ++i) {
                const float* w = a_o.v.data() + (size_t)i * V;
                float dot = 0.0f;
                for (int v = 0; v < V; ++v) dot += dl[v] * w[v];
                dc[(size_t)i] = dot;
            }
        }
        // a_o's gradient needs ctx again: recompute it from the cached weights.
        std::vector<float> ct((size_t)U);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const float* wb = cache.ha_w.data() + ((size_t)t * B + b) * T;
                std::fill(ct.begin(), ct.end(), 0.0f);
                for (int j = 0; j <= t; ++j) {
                    if (wb[(size_t)j] == 0.0f) continue;
                    const float* vj = cache.ha_v.data() + ((size_t)j * B + b) * U;
                    for (int i = 0; i < U; ++i) ct[(size_t)i] += wb[(size_t)j] * vj[(size_t)i];
                }
                const float* dl = cache.dlogits.data() + ((size_t)t * B + b) * V;
                for (int i = 0; i < U; ++i) {
                    const float ci = ct[(size_t)i];
                    if (ci == 0.0f) continue;
                    float* wo = a_o.g.data() + (size_t)i * V;
                    for (int v = 0; v < V; ++v) wo[v] += ci * dl[v];
                }
            }
        }

        std::vector<float> dq((size_t)N * U, 0.0f), dkk((size_t)N * U, 0.0f),
                       dvv((size_t)N * U, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const float* wb = cache.ha_w.data() + ((size_t)t * B + b) * T;
                const float* dct = dctx.data() + ((size_t)t * B + b) * U;
                double wsum = 0.0;
                for (int j = 0; j <= t; ++j) {
                    const float* vj = cache.ha_v.data() + ((size_t)j * B + b) * U;
                    float dot = 0.0f;
                    for (int i = 0; i < U; ++i) dot += dct[(size_t)i] * vj[(size_t)i];
                    g[(size_t)j] = dot;
                    wsum += (double)wb[(size_t)j] * dot;
                }
                const float* qt = cache.ha_q.data() + ((size_t)t * B + b) * U;
                float* dqt = dq.data() + ((size_t)t * B + b) * U;
                for (int j = 0; j <= t; ++j) {
                    const float a = wb[(size_t)j];
                    const float d = a * (g[(size_t)j] - (float)wsum);
                    float* dvt = dvv.data() + ((size_t)j * B + b) * U;
                    const float* kj = cache.ha_k.data() + ((size_t)j * B + b) * U;
                    float* dkt = dkk.data() + ((size_t)j * B + b) * U;
                    for (int i = 0; i < U; ++i) {
                        dvt[(size_t)i] += a * dct[(size_t)i];
                        if (d == 0.0f) continue;
                        dqt[(size_t)i] += d * kj[(size_t)i] * scale;
                        dkt[(size_t)i] += d * qt[(size_t)i] * scale;
                    }
                }
            }
        }

        // tanh backward on q and k, then the three projections into the trace
        std::vector<float> dqp((size_t)U), dkp((size_t)U);
        for (int n = 0; n < N; ++n) {
            const float* x = cache.rv.data() + (size_t)n * D;
            float* dxb = dx.data() + (size_t)n * D;
            for (int i = 0; i < U; ++i) {
                const float qi = cache.ha_q.data()[(size_t)n * U + i];
                const float ki = cache.ha_k.data()[(size_t)n * U + i];
                dqp[(size_t)i] = dq[(size_t)n * U + i] * (1.0f - qi * qi);
                dkp[(size_t)i] = dkk[(size_t)n * U + i] * (1.0f - ki * ki);
            }
            const float* dvp = dvv.data() + (size_t)n * U;
            for (int j = 0; j < D; ++j) {
                const float xj = x[j];
                if (xj == 0.0f) continue;
                for (int i = 0; i < U; ++i) {
                    const float p = dqp[(size_t)i], q2 = dkp[(size_t)i], r = dvp[(size_t)i];
                    a_q.g[(size_t)j * U + i] += xj * p;
                    a_k.g[(size_t)j * U + i] += xj * q2;
                    a_v.g[(size_t)j * U + i] += xj * r;
                    dxb[j] += p * a_q.v[(size_t)j * U + i] + q2 * a_k.v[(size_t)j * U + i] +
                              r * a_v.v[(size_t)j * U + i];
                }
            }
        }
    } else if (cfg.head == 1) {
        // ---- liquid: BPTT through the units --------------------------------
        const float dt = cfg.head_dt;
        std::vector<float> dzin((size_t)B * U, 0.0f), dzout((size_t)B * U, 0.0f);
        std::vector<float> dz((size_t)U), fbuf((size_t)U), abuf((size_t)U), sbuf((size_t)U);
        for (int t = T - 1; t >= 0; --t) {
            std::fill(dzout.begin(), dzout.end(), 0.0f);
            for (int b = 0; b < B; ++b) {
                const float* x = cache.rv.data() + ((size_t)t * B + b) * D;
                const float* zprev =
                    t > 0 ? cache.hz.data() + ((size_t)(t - 1) * B + b) * U : nullptr;
                const float* zcur = cache.hz.data() + ((size_t)t * B + b) * U;
                const float* dl = cache.dlogits.data() + ((size_t)t * B + b) * V;
                float* dxb = dx.data() + ((size_t)t * B + b) * D;

                // logits read the post-update state
                for (int i = 0; i < U; ++i) {
                    float a = dzin[(size_t)b * U + i];
                    const float* w = h_wo.v.data() + (size_t)i * V;
                    for (int v = 0; v < V; ++v) {
                        a += w[v] * dl[v];
                        h_wo.g[(size_t)i * V + v] += zcur[(size_t)i] * dl[v];
                    }
                    dz[(size_t)i] = a;
                }
                // recompute the terms the forward pass used this tick
                for (int i = 0; i < U; ++i) {
                    float gx = 0.0f, ax = 0.0f, sx = 0.0f, gz = 0.0f, az = 0.0f;
                    for (int j = 0; j < D; ++j) {
                        const float xj = x[j];
                        gx += h_fi.v[(size_t)j * U + i] * xj;
                        ax += h_ai.v[(size_t)j * U + i] * xj;
                        sx += h_tau.v[(size_t)j * U + i] * xj;
                    }
                    if (zprev)
                        for (int j = 0; j < U; ++j) {
                            gz += h_fx.v[(size_t)j * U + i] * zprev[(size_t)j];
                            az += h_ax.v[(size_t)j * U + i] * zprev[(size_t)j];
                        }
                    fbuf[(size_t)i] = 1.0f / (1.0f + expf(gz + gx + h_bf.v[(size_t)i]));
                    abuf[(size_t)i] = tanhf(az + ax + h_ba.v[(size_t)i]);
                    sbuf[(size_t)i] = 1.0f + sx;
                }
                for (int i = 0; i < U; ++i) {
                    const float f = fbuf[(size_t)i], A = abuf[(size_t)i], sg = sbuf[(size_t)i];
                    const float zp = zprev ? zprev[(size_t)i] : 0.0f;
                    const float den = 1.0f + dt * (sg + f);
                    const float num = zp + dt * f * A;
                    const float dnum = dz[(size_t)i] / den;
                    const float dden = -dz[(size_t)i] * num / (den * den);
                    dzout[(size_t)b * U + i] += dnum;  // num = z_{t-1} + dt·f·A
                    const float df = dnum * dt * A + dden * dt;
                    const float dA = dnum * dt * f;
                    const float ds = dden * dt;
                    // f = σ(−(gz+gx+b_f)), so df/du = −f(1−f)
                    const float du = -df * f * (1.0f - f);
                    const float dv = dA * (1.0f - A * A);  // A = tanh
                    if (zprev)
                        for (int j = 0; j < U; ++j) {
                            dzout[(size_t)b * U + j] += du * h_fx.v[(size_t)j * U + i] +
                                                        dv * h_ax.v[(size_t)j * U + i];
                            h_fx.g[(size_t)j * U + i] += du * zprev[(size_t)j];
                            h_ax.g[(size_t)j * U + i] += dv * zprev[(size_t)j];
                        }
                    for (int j = 0; j < D; ++j) {
                        dxb[j] += du * h_fi.v[(size_t)j * U + i] + dv * h_ai.v[(size_t)j * U + i] +
                                  ds * h_tau.v[(size_t)j * U + i];
                        h_fi.g[(size_t)j * U + i] += du * x[j];
                        h_ai.g[(size_t)j * U + i] += dv * x[j];
                        h_tau.g[(size_t)j * U + i] += ds * x[j];
                    }
                    h_bf.g[(size_t)i] += du;
                    h_ba.g[(size_t)i] += dv;
                }
            }
            dzin.swap(dzout);
        }
    } else {
        // ---- fast weights: walk the memory backwards -----------------------
        //   M_t = λ·M_{t-1} + v_t k_tᵀ ,  logits_t = M_{t-1}·q_t
        // so with GM_t = ∂L/∂M_t
        //   dq_t    = M_{t-1}ᵀ·dl_t
        //   GM_{t-1}= dl_t⊗q_t + λ·GM_t
        //   dv_t    = GM_t·k_t ,  dk_t = GM_tᵀ·v_t
        const float lam = cfg.head_decay;
        const size_t MV = (size_t)V * (size_t)U;
        std::vector<float> GM((size_t)B * MV, 0.0f), GMnext((size_t)B * MV, 0.0f);
        std::vector<float> key((size_t)U), val((size_t)V), qry((size_t)U);
        std::vector<float> dkey((size_t)U), dval((size_t)V), dqry((size_t)U);
        for (int t = T - 1; t >= 0; --t) {
            for (int b = 0; b < B; ++b) {
                const float* x = cache.rv.data() + ((size_t)t * B + b) * D;
                float* dxb = dx.data() + ((size_t)t * B + b) * D;
                const float* dl = cache.dlogits.data() + ((size_t)t * B + b) * V;
                const float* Mprev =
                    t > 0 ? cache.hm.data() + ((size_t)(t - 1) * B + b) * MV : nullptr;
                const float* gm = GM.data() + (size_t)b * MV;
                float* gmn = GMnext.data() + (size_t)b * MV;

                // recompute this tick's keys, values, queries
                for (int i = 0; i < U; ++i) {
                    float a = 0.0f, q = 0.0f;
                    for (int j = 0; j < D; ++j) {
                        a += g_k.v[(size_t)j * U + i] * x[j];
                        q += g_q.v[(size_t)j * U + i] * x[j];
                    }
                    key[(size_t)i] = tanhf(a);
                    qry[(size_t)i] = tanhf(q);
                }
                for (int v = 0; v < V; ++v) {
                    float a = 0.0f;
                    for (int j = 0; j < D; ++j) a += g_v.v[(size_t)j * V + v] * x[j];
                    val[(size_t)v] = a;
                }

                // dq_t = M_{t-1}ᵀ·dl_t
                std::fill(dqry.begin(), dqry.end(), 0.0f);
                if (Mprev)
                    for (int v = 0; v < V; ++v)
                        for (int i = 0; i < U; ++i)
                            dqry[(size_t)i] += Mprev[(size_t)v * U + i] * dl[v];
                // dv_t, dk_t from GM_t
                std::fill(dval.begin(), dval.end(), 0.0f);
                std::fill(dkey.begin(), dkey.end(), 0.0f);
                for (int v = 0; v < V; ++v)
                    for (int i = 0; i < U; ++i) {
                        const float g = gm[(size_t)v * U + i];
                        dval[(size_t)v] += g * key[(size_t)i];
                        dkey[(size_t)i] += g * val[(size_t)v];
                    }
                // into the three projections and into x
                for (int i = 0; i < U; ++i) {
                    const float dk = dkey[(size_t)i] * (1.0f - key[(size_t)i] * key[(size_t)i]);
                    const float dq = dqry[(size_t)i] * (1.0f - qry[(size_t)i] * qry[(size_t)i]);
                    for (int j = 0; j < D; ++j) {
                        dxb[j] += dk * g_k.v[(size_t)j * U + i] + dq * g_q.v[(size_t)j * U + i];
                        g_k.g[(size_t)j * U + i] += dk * x[j];
                        g_q.g[(size_t)j * U + i] += dq * x[j];
                    }
                }
                for (int v = 0; v < V; ++v)
                    for (int j = 0; j < D; ++j) {
                        dxb[j] += dval[(size_t)v] * g_v.v[(size_t)j * V + v];
                        g_v.g[(size_t)j * V + v] += dval[(size_t)v] * x[j];
                    }
                // carry ∂L/∂M_{t-1} to the previous tick
                for (size_t k = 0; k < MV; ++k) gmn[k] = lam * gm[k];
                for (int v = 0; v < V; ++v)
                    for (int i = 0; i < U; ++i)
                        gmn[(size_t)v * U + i] += dl[v] * qry[(size_t)i];
            }
            GM.swap(GMnext);
        }
    }

    // hand ∂L/∂x_t back to the spiking network, one layer's slice at a time
    cache.ds_out.assign((size_t)L * N * (size_t)H, 0.0f);
    for (int l = 0; l < L; ++l)
        for (int n = 0; n < N; ++n)
            for (int h = 0; h < H; ++h)
                cache.ds_out[(size_t)l * N * H + (size_t)n * H + h] = dx[(size_t)n * D + l * H + h];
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
//     v_t = β_i·v_{t-1} + g·I_t + b − θ_i·s_{t-1}
//     x_t = v_t − θ_i − α_f·a_t − α_s·a2_t ,   s_t = Θ(x_t)
//     a_{t+1}  = ρ_f·a_t  + s_t ,   a2_{t+1} = ρ_s·a2_t + s_t
//
// so with g_t = ∂L/∂x_t (the surrogate term) the reverse pass is
//
//     ∂L/∂v_t      = g_t + β_i·∂L/∂v_{t+1}
//     ∂L/∂θ_i      = −Σ_t g_t − Σ_{t>0} s_{t-1}·∂L/∂v_t          (two paths: x and reset)
//     ∂L/∂a_t      = −α_f·g_t + ρ_f·∂L/∂a_{t+1}
//     ∂L/∂a2_t     = −α_s·g_t + ρ_s·∂L/∂a2_{t+1}
//     ∂L/∂s_{t-1} += ∂L/∂a_t + ∂L/∂a2_t − θ_i·∂L/∂v_t + (feedforward + delay taps + feedback)
//
// The loops run *time on the outside, layers on the inside*. That is what makes
// the descending projection differentiable: a spike of layer l+1 at t-1 reaches
// layer l at t, so layer l's gradient has a term pointing at (l+1, t-1). With
// layers on the outside, (l+1, t-1) would already have been consumed by the
// time layer l is reached; with time on the outside it has not — block t-1 comes
// later than block t, exactly where that term belongs.
// ---------------------------------------------------------------------------
float SpikingLM::forward_backward(const int* idx, const int* targets, int B, int T,
                                  const uint8_t* mask, const uint8_t* drive) {
    forward(idx, B, T, drive);
    const int V = cfg.vocab, H = cfg.hidden, L = cfg.n_layer, D = cfg.delay;
    const int N = T * B;
    const size_t BH = (size_t)B * (size_t)H;
    const float g = cfg.gain, alpha = cfg.adapt, rho = cfg.adapt_rho;
    const float alpha_s = cfg.adapt_slow, rho_s = cfg.adapt_rho_slow;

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

    // --- readout / head -----------------------------------------------------
    backward_head(B, T);

    // --- per-layer gradient buffers ----------------------------------------
    cache.ds.assign(L, std::vector<float>());
    cache.dv.assign(L, std::vector<float>());
    cache.da.assign(L, std::vector<float>());
    cache.da2.assign(L, std::vector<float>());
    for (int l = 0; l < L; ++l) {
        cache.ds[l].assign((size_t)N * H, 0.0f);
        cache.dv[l].assign((size_t)N * H, 0.0f);
        cache.da[l].assign((size_t)N * H, 0.0f);
        if (alpha_s > 0.0f) cache.da2[l].assign((size_t)N * H, 0.0f);
    }
    // ds_out holds ∂L/∂r; push it back through the synaptic filter
    // r_t = tau·r_{t-1} + s_t before it reaches the spikes.
    for (int l = 0; l < L; ++l) {
        float* dr = cache.ds_out.data() + (size_t)l * N * H;
        float* ds = cache.ds[l].data();
        for (int t = T - 1; t >= 0; --t) {
            float* drt = dr + (size_t)t * BH;
            float* dst = ds + (size_t)t * BH;
            for (size_t i = 0; i < BH; ++i) dst[i] += drt[i];
            if (t > 0 && cfg.readout_tau > 0.0f) {
                float* drp = dr + (size_t)(t - 1) * BH;
                for (size_t i = 0; i < BH; ++i) drp[i] += cfg.readout_tau * drt[i];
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

    const size_t AC = (size_t)astro_cw * (size_t)astro_ch;
    std::vector<float> dg(BH, 0.0f);                      // gain-scaled ∂L/∂v_t
    std::vector<float> da_next((size_t)L * BH, 0.0f);     // ∂L/∂a_{t+1}, per layer
    std::vector<float> da2_next((size_t)L * BH, 0.0f);    // ∂L/∂a2_{t+1}, per layer

    for (int t = T - 1; t >= 0; --t) {
        for (int l = L - 1; l >= 0; --l) {
            SpLayer& Lp = layers[l];
            float* ds = cache.ds[l].data();
            float* dv = cache.dv[l].data();
            float* da = cache.da[l].data();
            const float* v = cache.v[l].data();
            const float* a = cache.a[l].data();
            const float* a2 = alpha_s > 0.0f ? cache.a2[l].data() : nullptr;
            const float* theta = Lp.theta.v.data();
            const float* beta = Lp.beta.data();

            float* dst = ds + (size_t)t * BH;
            float* dvt = dv + (size_t)t * BH;
            float* dat = da + (size_t)t * BH;
            float* da2t = alpha_s > 0.0f ? cache.da2[l].data() + (size_t)t * BH : nullptr;
            const float* vt = v + (size_t)t * BH;
            const float* at = a + (size_t)t * BH;
            const float* a2t = alpha_s > 0.0f ? a2 + (size_t)t * BH : nullptr;
            const float* dan = da_next.data() + (size_t)l * BH;
            const float* dan2 = da2_next.data() + (size_t)l * BH;

            // round 10: a sleeping layer (nested clocks) emitted nothing, so its
            // spikes carry no gradient this tick; the membrane was frozen, so
            // dL/dv goes straight through. The wta layer also dropped the spikes
            // of the losers, so those carry no gradient either.
            const bool awake = cfg.live(l, t);
            const uint8_t* wt = cfg.wta > 0 ? cache.wt[l].data() + (size_t)t * BH : nullptr;

            // spike -> pre-threshold voltage, through the surrogate derivative
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < H; ++h) {
                    const size_t i = (size_t)b * H + (size_t)h;
                    const bool spoke = awake && (!wt || wt[i]);
                    float x = vt[i] - theta[h] - alpha * at[i];
                    if (a2t) x -= alpha_s * a2t[i];
                    const float gi = spoke ? dst[i] * spike_surrogate(x, cfg.slope) : 0.0f;
                    dvt[i] += gi;
                    Lp.theta.g[(size_t)h] -= gi;  // path through x_t
                    // ∂L/∂a_t and ∂L/∂a2_t; both feed s_{t-1}
                    dat[i] = -alpha * gi + rho * dan[i];
                    if (da2t) da2t[i] = -alpha_s * gi + rho_s * dan2[i];
                }
            if (t > 0) {
                float* dsp = ds + (size_t)(t - 1) * BH;
                for (size_t i = 0; i < BH; ++i) dsp[i] += dat[i];
                if (da2t)
                    for (size_t i = 0; i < BH; ++i) dsp[i] += da2t[i];
            }

            // The current is scaled by the gain (and by the glial gain, which has
            // no gradient of its own — the glia only listen), so weight
            // gradients are too. A sleeping layer drew no current at all.
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < H; ++h) {
                    const size_t i = (size_t)b * H + (size_t)h;
                    float gl = 1.0f;
                    if (cfg.astro > 0.0f && t > 0) {
                        const float* gp = cache.af[l].data() + (size_t)(t - 1) * AC;
                        gl = 1.0f - cfg.astro * tanhf(gp[(size_t)(h * (int)AC / H)]);
                        if (gl < 0.0f) gl = 0.0f;
                    }
                    dg[i] = awake ? g * gl * dvt[i] : 0.0f;
                }
            }

            // dI_t goes into the input weights
            if (l == 0) {
                // the sensory current carries the input gain; the recurrent
                // and descending currents do not
                const float ig = cfg.input_gain;
                for (int b = 0; b < B; ++b) {
                    const float* dvb = dg.data() + (size_t)b * H;
                    const int tok = cache.idx[(size_t)t * B + b];
                    float* row = Lp.w_in.g.data() + (size_t)tok * H;
                    for (int h = 0; h < H; ++h) row[h] += ig * dvb[h];
                    if (cfg.input_bytes > 1 && t > 0) {
                        const int prev = cache.idx[(size_t)(t - 1) * B + b];
                        float* prow = Lp.w_in.g.data() + (size_t)prev * H;
                        for (int h = 0; h < H; ++h) prow[h] += ig * dvb[h];
                    }
                }
            } else {
                matmul_dB(cache.s[l - 1].data() + (size_t)t * BH, dg.data(), Lp.w_in.g.data(), B,
                          H, H);
                // gradient flows into the spikes of the layer below
                matmul_dA(dg.data(), Lp.w_in.v.data(), cache.ds[l - 1].data() + (size_t)t * BH,
                          B, H, H);
            }

            // dI_t also goes into every delay tap of the recurrent matrix
            for (int d = 0; d < D; ++d) {
                const int tt = t - 1 - d;
                if (tt < 0) break;
                matmul_dB(cache.s[l].data() + (size_t)tt * BH, dg.data(),
                          Lp.w_rec.g.data() + (size_t)d * H * H, B, H, H);
                matmul_dA(dg.data(), Lp.w_rec.v.data() + (size_t)d * H * H,
                          ds + (size_t)tt * BH, B, H, H);
            }

            // the descending fibre: gradient for its synapses, and for the
            // spikes it reads (layer l+1 at t-1)
            if (cfg.topdown && l + 1 < L && t > 0) {
                Param& wt = w_top[(size_t)l];
                const float* src = cache.s[l + 1].data() + (size_t)(t - 1) * BH;
                matmul_dB(src, dg.data(), wt.g.data(), B, H, H);
                matmul_dA(dg.data(), wt.v.data(), cache.ds[l + 1].data() + (size_t)(t - 1) * BH, B,
                          H, H);
            }

            // the bias is added to the membrane directly, so it is *not*
            // scaled by the gain: use the raw ∂L/∂v_t here, not dg
            if (awake)
                for (int b = 0; b < B; ++b) {
                    const float* dvb = dvt + (size_t)b * H;
                    for (int h = 0; h < H; ++h) Lp.b.g[(size_t)h] += dvb[h];
                }

            // v_t = β_i·v_{t-1} + g·I_t + b − θ_i·s_{t-1}
            if (t > 0) {
                float* dsp = ds + (size_t)(t - 1) * BH;
                float* dvp = dv + (size_t)(t - 1) * BH;
                const float* sp = cache.s[l].data() + (size_t)(t - 1) * BH;
                for (int b = 0; b < B; ++b)
                    for (int h = 0; h < H; ++h) {
                        const size_t i = (size_t)b * H + (size_t)h;
                        if (!awake) {
                            dvp[i] += dvt[i];  // frozen solid: the membrane carried over
                            continue;
                        }
                        dsp[i] -= theta[h] * dvt[i];              // subtractive reset
                        Lp.theta.g[(size_t)h] -= sp[i] * dvt[i];  // reset also depends on θ_i
                        dvp[i] += beta[h] * dvt[i];               // membrane leak
                    }
            }

            for (size_t i = 0; i < BH; ++i) {
                da_next[(size_t)l * BH + i] = dat[i];
                if (da2t) da2_next[(size_t)l * BH + i] = da2t[i];
            }
        }
    }
    return loss;
}

// ---------------------------------------------------------------------------
// Task layout
// ---------------------------------------------------------------------------
PairTicks layout_pair(const SpikingConfig& c, const std::string& cue, const std::string& answer,
                      int blank_override) {
    const int S = std::max(1, c.substeps);
    const int BLANK = blank_override >= 0 ? blank_override : c.blank;
    PairTicks p;
    auto add = [&](char ch, bool live, bool end, bool start) {
        p.chars.push_back(ch);
        p.drive.push_back((uint8_t)(live ? 1 : 0));
        p.ans_end.push_back((uint8_t)(end ? 1 : 0));
        p.ans_start.push_back((uint8_t)(start ? 1 : 0));
    };
    for (char ch : cue)
        for (int k = 0; k < S; ++k) add(ch, true, false, false);
    for (int k = 0; k < BLANK; ++k) add('\n', false, false, false);
    for (char ch : answer)
        for (int k = 0; k < S; ++k) add(ch, true, k == S - 1, k == 0);
    return p;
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
                                     float input_scale, int silent) {
    const int H = cfg.hidden, L = cfg.n_layer, V = cfg.vocab, D = cfg.delay, K = cfg.substeps;
    std::vector<std::vector<float>> v((size_t)L, std::vector<float>((size_t)H, 0.0f));
    std::vector<std::vector<float>> s((size_t)L, std::vector<float>((size_t)H, 0.0f));
    std::vector<std::vector<float>> a((size_t)L, std::vector<float>((size_t)H, 0.0f));
    std::vector<std::vector<float>> a2((size_t)L, std::vector<float>((size_t)H, 0.0f));
    std::vector<std::vector<float>> r((size_t)L, std::vector<float>((size_t)H, 0.0f));
    // Delay line: sh[l][0] is the spike of layer l one tick ago, sh[l][1] two
    // ticks ago, and so on. Sampling has to carry exactly the same history the
    // forward pass does, or a delayed network would generate under different
    // rules than it was trained under.
    std::vector<std::vector<std::vector<float>>> sh(
        (size_t)L, std::vector<std::vector<float>>((size_t)D, std::vector<float>((size_t)H, 0.0f)));
    std::vector<int> ids = prompt;
    if (ids.empty()) ids.push_back('\n');

    std::vector<float> logits((size_t)V, 0.0f), nv((size_t)H, 0.0f);
    // head state for sampling (one sequence at a time)
    std::vector<float> hz((size_t)cfg.head_units, 0.0f), hzn((size_t)cfg.head_units, 0.0f);
    std::vector<float> hM((size_t)V * (size_t)cfg.head_units, 0.0f);
    // the attention head's memory while sampling is simply the list of past ticks
    std::vector<std::vector<float>> hk, hv;

    // Advance the network by one tick and leave the next-tick logits in logits.
    auto step = [&](int tok) {
        std::vector<float> cur((size_t)H, 0.0f);
        for (int l = 0; l < L; ++l) {
            const float* theta = layers[l].theta.v.data();
            const float* beta = layers[l].beta.data();
            std::vector<float>& vl = v[(size_t)l];
            std::vector<float>& sl = s[(size_t)l];
            std::vector<float>& al = a[(size_t)l];
            std::vector<float>& a2l = a2[(size_t)l];

            // synaptic current from the layer below (already updated this tick)
            std::fill(cur.begin(), cur.end(), 0.0f);
            if (l == 0 && input_scale > 0.0f) {
                const float* row = layers[0].w_in.v.data() + (size_t)tok * H;
                for (int h = 0; h < H; ++h) cur[(size_t)h] += input_scale * row[h];
            } else if (l > 0) {
                for (int i = 0; i < H; ++i) {
                    const float sp = s[(size_t)(l - 1)][(size_t)i];
                    if (sp == 0.0f) continue;
                    const float* wr = layers[l].w_in.v.data() + (size_t)i * H;
                    for (int h = 0; h < H; ++h) cur[(size_t)h] += sp * wr[h];
                }
            }
            // recurrent input from the last `delay` ticks
            for (int d = 0; d < D; ++d) {
                const float* hist = sh[(size_t)l][(size_t)d].data();
                const float* wr = layers[l].w_rec.v.data() + (size_t)d * H * H;
                for (int i = 0; i < H; ++i) {
                    const float sp = hist[(size_t)i];
                    if (sp == 0.0f) continue;
                    const float* row = wr + (size_t)i * H;
                    for (int h = 0; h < H; ++h) cur[(size_t)h] += sp * row[h];
                }
            }
            // descending input from the layer above, one tick late
            if (cfg.topdown && l + 1 < L) {
                const float* src = sh[(size_t)(l + 1)][0].data();
                const float* wt = w_top[(size_t)l].v.data();
                for (int i = 0; i < H; ++i) {
                    const float sp = src[(size_t)i];
                    if (sp == 0.0f) continue;
                    const float* row = wt + (size_t)i * H;
                    for (int h = 0; h < H; ++h) cur[(size_t)h] += sp * row[h];
                }
            }

            // membrane, gain, adapted threshold, spike
            for (int h = 0; h < H; ++h) {
                const float membrane =
                    beta[h] * vl[(size_t)h] - theta[h] * sl[(size_t)h] + layers[l].b.v[(size_t)h];
                nv[(size_t)h] = membrane + cfg.gain * cur[(size_t)h];
                float x = nv[(size_t)h] - theta[h] - cfg.adapt * al[(size_t)h];
                if (cfg.adapt_slow > 0.0f) x -= cfg.adapt_slow * a2l[(size_t)h];
                sl[(size_t)h] = cfg.soft ? spike_smooth(x, cfg.slope) : spike_hard(x);
            }
            vl.swap(nv);
            // traces pick up the spike it just emitted
            for (int h = 0; h < H; ++h) {
                al[(size_t)h] = cfg.adapt_rho * al[(size_t)h] + sl[(size_t)h];
                if (cfg.adapt_slow > 0.0f)
                    a2l[(size_t)h] = cfg.adapt_rho_slow * a2l[(size_t)h] + sl[(size_t)h];
            }
        }
        // push this tick's spikes into every layer's delay line
        for (int l = 0; l < L; ++l)
            for (int d = D - 1; d > 0; --d) sh[(size_t)l][(size_t)d] = sh[(size_t)l][(size_t)(d - 1)];
        for (int l = 0; l < L; ++l) sh[(size_t)l][0] = s[(size_t)l];

        for (int l = 0; l < L; ++l) {
            std::vector<float>& rl = r[(size_t)l];
            for (int i = 0; i < H; ++i)
                rl[(size_t)i] = (cfg.readout_tau > 0.0f ? cfg.readout_tau * rl[(size_t)i] : 0.0f) +
                                s[(size_t)l][(size_t)i];
        }
        // the head has to run while sampling too, or a model with a liquid or a
        // fast-weight head would generate under different rules than it trained
        for (int c = 0; c < V; ++c) logits[(size_t)c] = b_out.v[(size_t)c];
        if (cfg.head == 0) {
            for (int l = 0; l < L; ++l)
                for (int i = 0; i < H; ++i) {
                    const float sp = r[(size_t)l][(size_t)i];
                    if (sp == 0.0f) continue;
                    const float* wo = w_out.v.data() + ((size_t)l * H + i) * (size_t)V;
                    for (int c = 0; c < V; ++c) logits[(size_t)c] += sp * wo[c];
                }
        } else if (cfg.head == 1) {
            const int U = cfg.head_units, DR = L * H;
            const float dt = cfg.head_dt;
            for (int i = 0; i < U; ++i) {
                float gx = 0.0f, ax = 0.0f, sx = 0.0f, gz = 0.0f, az = 0.0f;
                for (int l = 0; l < L; ++l)
                    for (int j = 0; j < H; ++j) {
                        const float xj = r[(size_t)l][(size_t)j];
                        const int k = l * H + j;
                        gx += h_fi.v[(size_t)k * U + i] * xj;
                        ax += h_ai.v[(size_t)k * U + i] * xj;
                        sx += h_tau.v[(size_t)k * U + i] * xj;
                    }
                for (int j = 0; j < U; ++j) {
                    gz += h_fx.v[(size_t)j * U + i] * hz[(size_t)j];
                    az += h_ax.v[(size_t)j * U + i] * hz[(size_t)j];
                }
                const float f = 1.0f / (1.0f + expf(gz + gx + h_bf.v[(size_t)i]));
                const float A = tanhf(az + ax + h_ba.v[(size_t)i]);
                const float den = 1.0f + dt * ((1.0f + sx) + f);
                hzn[(size_t)i] = (hz[(size_t)i] + dt * f * A) / den;
            }
            for (int i = 0; i < U; ++i) {
                const float zi = hzn[(size_t)i];
                const float* w = h_wo.v.data() + (size_t)i * V;
                for (int c = 0; c < V; ++c) logits[(size_t)c] += zi * w[c];
                hz[(size_t)i] = zi;
            }
            (void)DR;
        } else if (cfg.head == 4) {
            // mlp on the trace: stateless, so sampling uses exactly the training
            // rule and there is nothing to carry between ticks
            const int U = cfg.head_units;
            std::vector<float> h((size_t)U);
            for (int i = 0; i < U; ++i) h[(size_t)i] = m_b.v[(size_t)i];
            for (int l = 0; l < L; ++l)
                for (int j = 0; j < H; ++j) {
                    const float xj = r[(size_t)l][(size_t)j];
                    if (xj == 0.0f) continue;
                    const float* w = m_h.v.data() + (size_t)(l * H + j) * U;
                    for (int i = 0; i < U; ++i) h[(size_t)i] += xj * w[(size_t)i];
                }
            for (int i = 0; i < U; ++i) {
                const float hi = tanhf(h[(size_t)i]);
                if (hi == 0.0f) continue;
                const float* w = m_o.v.data() + (size_t)i * V;
                for (int c = 0; c < V; ++c) logits[(size_t)c] += hi * w[c];
            }
        } else if (cfg.head == 3) {
            // attention over the trace: the memory is the list of past ticks, so
            // sampling keeps exactly what training had
            const int U = cfg.head_units;
            std::vector<float> q((size_t)U, 0.0f), k((size_t)U, 0.0f), val((size_t)U, 0.0f);
            for (int l = 0; l < L; ++l)
                for (int j = 0; j < H; ++j) {
                    const float xj = r[(size_t)l][(size_t)j];
                    if (xj == 0.0f) continue;
                    const int kk = l * H + j;
                    const float* wq = a_q.v.data() + (size_t)kk * U;
                    const float* wk = a_k.v.data() + (size_t)kk * U;
                    const float* wv = a_v.v.data() + (size_t)kk * U;
                    for (int i = 0; i < U; ++i) {
                        q[(size_t)i] += xj * wq[(size_t)i];
                        k[(size_t)i] += xj * wk[(size_t)i];
                        val[(size_t)i] += xj * wv[(size_t)i];
                    }
                }
            for (int i = 0; i < U; ++i) {
                q[(size_t)i] = tanhf(q[(size_t)i]);
                k[(size_t)i] = tanhf(k[(size_t)i]);
            }
            hk.push_back(k);
            hv.push_back(val);
            const float scale = 1.0f / sqrtf((float)U);
            const int nh = (int)hk.size();
            std::vector<float> sc((size_t)nh);
            float mx = -1e30f;
            for (int j = 0; j < nh; ++j) {
                float d = 0.0f;
                for (int i = 0; i < U; ++i) d += q[(size_t)i] * hk[(size_t)j][(size_t)i];
                sc[(size_t)j] = d * scale;
                mx = std::max(mx, sc[(size_t)j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < nh; ++j) {
                sc[(size_t)j] = expf(sc[(size_t)j] - mx);
                sum += sc[(size_t)j];
            }
            const float inv = 1.0f / sum;
            for (int j = 0; j < nh; ++j) {
                const float w = sc[(size_t)j] * inv;
                if (w == 0.0f) continue;
                for (int i = 0; i < U; ++i) {
                    const float ci = w * hv[(size_t)j][(size_t)i];
                    if (ci == 0.0f) continue;
                    const float* wo = a_o.v.data() + (size_t)i * V;
                    for (int c = 0; c < V; ++c) logits[(size_t)c] += ci * wo[c];
                }
            }
        } else {
            const int U = cfg.head_units;
            std::vector<float> key((size_t)U), val((size_t)V), qry((size_t)U);
            for (int i = 0; i < U; ++i) {
                float a = 0.0f, q = 0.0f;
                for (int l = 0; l < L; ++l)
                    for (int j = 0; j < H; ++j) {
                        const float xj = r[(size_t)l][(size_t)j];
                        const int k = l * H + j;
                        a += g_k.v[(size_t)k * U + i] * xj;
                        q += g_q.v[(size_t)k * U + i] * xj;
                    }
                key[(size_t)i] = tanhf(a);
                qry[(size_t)i] = tanhf(q);
            }
            for (int c = 0; c < V; ++c) {
                float a = 0.0f;
                for (int l = 0; l < L; ++l)
                    for (int j = 0; j < H; ++j)
                        a += g_v.v[(size_t)(l * H + j) * V + c] * r[(size_t)l][(size_t)j];
                val[(size_t)c] = a;
            }
            for (int c = 0; c < V; ++c) {
                const float* row = hM.data() + (size_t)c * U;
                for (int i = 0; i < U; ++i) logits[(size_t)c] += row[(size_t)i] * qry[(size_t)i];
            }
            for (size_t k = 0; k < hM.size(); ++k) hM[k] *= cfg.head_decay;
            for (int c = 0; c < V; ++c)
                for (int i = 0; i < U; ++i) hM[(size_t)c * U + i] += val[(size_t)c] * key[(size_t)i];
        }
    };

    // Each token is held for cfg.substeps ticks; the next token is read off the
    // last of them. With substeps = 1 this is exactly the old clock.
    auto hold = [&](int tok) {
        for (int k = 0; k < K; ++k) step(tok);
    };
    for (int tok : ids) hold(tok);  // prime on the prompt
    if (silent > 0) {
        // the gap: ticks with the sensory input cut, exactly as in training
        const float saved = input_scale;
        input_scale = 0.0f;
        for (int k = 0; k < silent; ++k) step('\n');
        input_scale = saved;
    }
    for (int i = 0; i < max_new; ++i) {
        const int next = sample_from(logits.data(), V, temperature, top_k, rng);
        ids.push_back(next);
        hold(next);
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
    // them would silently generate with the wrong dynamics. v4 adds the readout
    // filter. v5 adds the structure of round 7 (delays, heterogeneity, the
    // structural mask, the slow adaptation trace, the descending projection,
    // the number of sub-steps per token) plus the per-neuron leaks, which are
    // drawn at init and can therefore not be rebuilt from the config alone.
    // v1..v4 still load.
    // v9 adds the round-11 task axis (the gap *span* the model was trained on)
    // and the two new heads, which ride in the existing head id / head units
    // floats: 3 is attention over the trace, 4 is an mlp on it.
    // v8 adds the strange machinery of round 10: nested clocks, membrane
    // noise, the glial field, and the k-winner-take-all budget. All of it
    // changes the forward pass, so all of it travels in the header.
    int32_t version = 9;
    int32_t hdr[3] = {cfg.vocab, cfg.n_layer, cfg.hidden};
    float hp[32] = {cfg.beta,
                    cfg.theta,
                    cfg.soft ? 1.0f : 0.0f,
                    cfg.slope,
                    (float)cfg.input_bytes,
                    cfg.adapt,
                    cfg.adapt_rho,
                    cfg.inhibit,
                    cfg.dale ? 1.0f : 0.0f,
                    cfg.gain,
                    cfg.readout_tau,
                    cfg.hetero,
                    cfg.adapt_slow,
                    cfg.adapt_rho_slow,
                    (float)cfg.clusters,
                    (float)cfg.substeps,
                    cfg.topdown ? 1.0f : 0.0f,
                    cfg.conn,
                    (float)cfg.blank,
                    (float)cfg.head,
                    (float)cfg.head_units,
                    cfg.head_dt,
                    cfg.head_decay,
                    cfg.nested ? 1.0f : 0.0f,
                    cfg.noise,
                    cfg.astro,
                    cfg.astro_decay,
                    cfg.astro_diffuse,
                    (float)cfg.wta,
                    cfg.input_gain,
                    (float)cfg.blank_span,
                    0.0f};
    int32_t delay = cfg.delay;
    int32_t ntensors = (int32_t)ps.size();
    int32_t note_len = (int32_t)note.size();

    bool ok = true;
    ok &= fwrite(kSpikeMagic, 1, 8, f) == 8;
    ok &= fwrite(&version, sizeof(int32_t), 1, f) == 1;
    ok &= fwrite(hdr, sizeof(int32_t), 3, f) == 3;
    ok &= fwrite(hp, sizeof(float), 32, f) == 32;
    ok &= fwrite(&delay, sizeof(int32_t), 1, f) == 1;
    ok &= fwrite(&ntensors, sizeof(int32_t), 1, f) == 1;
    ok &= fwrite(&nfloats, sizeof(int64_t), 1, f) == 1;
    ok &= fwrite(&note_len, sizeof(int32_t), 1, f) == 1;
    if (note_len > 0) ok &= fwrite(note.data(), 1, (size_t)note_len, f) == (size_t)note_len;
    for (const Param* p : ps)
        ok &= fwrite(p->v.data(), sizeof(float), (size_t)p->size(), f) == (size_t)p->size();
    for (const SpLayer& L : layers)
        ok &= fwrite(L.beta.data(), sizeof(float), (size_t)L.beta.size(), f) == L.beta.size();
    // The structural mask itself: it is drawn at init, so it cannot be rebuilt
    // from a density, and a model that grew synapses from a different seed
    // would not be the same network.
    const int32_t mask_bytes = (int32_t)layers[0].mask.size();
    ok &= fwrite(&mask_bytes, sizeof(int32_t), 1, f) == 1;
    if (mask_bytes > 0)
        for (const SpLayer& L : layers)
            ok &= fwrite(L.mask.data(), 1, L.mask.size(), f) == L.mask.size();
    ok &= fclose(f) == 0;
    return ok;
}

bool SpikingLM::load(const std::string& path, std::string* note) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;

    char magic[8];
    int32_t version = 0, ntensors = 0, note_len = 0;
    int32_t hdr[3] = {0, 0, 0};
    float hp[32] = {0.9f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.9f, 0.0f, 0.0f, 1.0f, 0.0f,
                    0.0f, 0.0f, 0.99f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 32.0f, 0.1f, 0.95f,
                    0.0f, 0.0f, 0.0f, 0.02f, 0.25f, 0.0f, 1.0f, 0.0f, 0.0f};
    int64_t nfloats = 0;
    int32_t delay = 1;

    bool ok = fread(magic, 1, 8, f) == 8;
    ok = ok && memcmp(magic, kSpikeMagic, 8) == 0;
    ok = ok && fread(&version, sizeof(int32_t), 1, f) == 1 && version >= 1 && version <= 9;
    ok = ok && fread(hdr, sizeof(int32_t), 3, f) == 3;
    const size_t nhp = version >= 9 ? 32
                       : version >= 8 ? 30
                       : version >= 7 ? 23
                       : version >= 6 ? 19
                       : version >= 5 ? 18
                       : version >= 4 ? 11
                       : version >= 3 ? 10
                       : version >= 2 ? 5
                                     : 3;
    ok = ok && fread(hp, sizeof(float), nhp, f) == nhp;
    if (version >= 5) ok = ok && fread(&delay, sizeof(int32_t), 1, f) == 1;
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
    if (version >= 5) {
        c.hetero = hp[11];
        c.adapt_slow = hp[12];
        c.adapt_rho_slow = hp[13];
        c.clusters = (int)hp[14];
        c.substeps = (int)hp[15];
        c.topdown = hp[16] != 0.0f;
        c.conn = hp[17];
        c.blank = version >= 6 ? (int)hp[18] : 0;
        if (version >= 7) {
            c.head = (int)hp[19];
            c.head_units = (int)hp[20];
            c.head_dt = hp[21];
            c.head_decay = hp[22];
        }
        if (version >= 9) c.blank_span = (int)hp[30];
        if (version >= 8) {
            c.nested = hp[23] != 0.0f;
            c.noise = hp[24];
            c.astro = hp[25];
            c.astro_decay = hp[26];
            c.astro_diffuse = hp[27];
            c.wta = (int)hp[28];
            c.input_gain = hp[29];
        }
        c.delay = delay;
        // The structural mask is written to the file as well (see below): which
        // synapses exist depends on the seed the model was born with, so it is
        // not derivable from the config. init() draws its own mask — needed to
        // size the tensors — and the file's mask replaces it before the model
        // runs again.
    }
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
    if (version >= 5) {
        for (SpLayer& L : layers)
            if (fread(L.beta.data(), sizeof(float), (size_t)L.beta.size(), f) != L.beta.size()) {
                fclose(f);
                return false;
            }
        int32_t mask_bytes = 0;
        if (fread(&mask_bytes, sizeof(int32_t), 1, f) != 1) {
            fclose(f);
            return false;
        }
        if (mask_bytes > 0) {
            for (SpLayer& L : layers) {
                L.mask.assign((size_t)mask_bytes, 0);
                if (fread(L.mask.data(), 1, L.mask.size(), f) != L.mask.size()) {
                    fclose(f);
                    return false;
                }
            }
        }
    }
    fclose(f);
    // reapply both projections: the file may carry weights that violate them
    if (cfg.dale) apply_dales_law();
    apply_structure();
    if (note) *note = n;
    return true;
}

}  // namespace luax
