// luax — a spiking neural network that tries to behave like a piece of brain.
//
// Two personalities live in this file:
//
//   plain SNN (round 3)  — leaky integrate-and-fire neurons, one time step per
//                          byte, trained by BPTT with a surrogate gradient.
//   `brain` mode (round 4) — same substrate, but with the machinery a real
//                          network needs to keep itself alive: per-neuron
//                          thresholds, spike-frequency adaptation, separate
//                          excitatory and inhibitory populations obeying Dale's
//                          law, and homeostatic threshold plasticity. Language
//                          quality is explicitly *not* the goal here; the goal
//                          is dynamics that look like neural tissue.
//
// Dynamics, per layer l and time step t:
//
//     I_t   = W_in·x_t + Σ_d W_rec[d]·s_{t-1-d} + W_top·s^l+1_{t-1}
//     v_t   = β_i·v_{t-1} + g·I_t + b − θ_i·s_{t-1}        (leak, gain, reset)
//     x_t   = v_t − θ_i − α_f·a_t − α_s·a2_t              (threshold + adaptation)
//     s_t   = Θ(x_t)                                       (spike: 0 or 1)
//     a_{t+1}  = ρ_f·a_t  + s_t                            (fast adaptation)
//     a2_{t+1} = ρ_s·a2_t + s_t                            (slow adaptation)
//     y_t   = W_out·[r_t^0 ; … ; r_t^{L-1}] + b_out        (linear readout)
//
// Round 7 replaces the three boring parts of that picture — one scalar leak for
// every neuron, a dense random recurrent matrix, one time step per byte — with
// the structure a piece of tissue actually has: conduction delays (W_rec is a
// stack of taps, one per lag), per-neuron leak and threshold, a structurally
// sparse and clustered recurrent matrix, a second slow adaptation trace, a
// descending projection that closes the stack into a loop, and any number of
// ticks per input byte. Every one of them is off by default: with delay = 1,
// hetero = 0, conn = 1, clusters = 0, adapt_slow = 0, topdown = false and
// substeps = 1 the network is bit-for-bit the round-3..6 network.
//
// New in brain mode:
//
//   • θ_i is a *per-neuron* threshold (a learned/adaptive parameter, not a
//     constant), so neurons can be individually excitable or reluctant.
//   • α > 0 raises a neuron's threshold after it fires (adaptation): a neuron
//     that just fired is harder to fire again, which is what produces bursts,
//     pauses and irregular spike trains instead of a metronome.
//   • A fraction of neurons is inhibitory. With `dale` on, every outgoing
//     synapse of an inhibitory neuron is forced negative and every outgoing
//     synapse of an excitatory neuron positive — Dale's law, i.e. a neuron has
//     one transmitter. Feedback inhibition from the I population is what makes
//     an E/I network oscillate.
//   • Homeostatic threshold plasticity (see `homeostasis()`): each neuron's
//     threshold drifts so that its long-run firing rate approaches a target.
//     This is a *local* rule, not gradient descent, and it is what keeps a
//     network from either dying or seizing up.
//
// `soft` mode replaces Θ with the smooth σ(x) = ½ + ½·x/(1+|x|), whose
// derivative ½/(1+|x|)² is exactly the surrogate used in hard mode. Soft mode
// exists so the gradient check can compare analytic and numeric gradients of a
// genuinely differentiable function: it validates the BPTT code, while hard
// mode is what actually runs.
#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "tensor.hpp"

namespace luax {

struct SpikingConfig {
    int vocab = 256;      // byte-level
    int n_layer = 2;      // recurrent LIF layers
    int hidden = 128;     // neurons per layer
    float beta = 0.9f;    // membrane leak (1 = no leak)
    float theta = 1.0f;   // initial firing threshold (per-neuron after init)
    float sparsity = 0.0f;  // firing-rate penalty (nats per unit of mean spike rate)
    float slope = 1.0f;     // surrogate sharpness: λ(0) = slope/4, soft spike sees slope·x
    int input_bytes = 1;    // bytes summed into the layer-0 current (2 = also the previous byte)

    // --- brain machinery ---------------------------------------------------
    float adapt = 0.0f;      // α: how much a spike raises that neuron's threshold
    float adapt_rho = 0.9f;  // ρ: how fast the adaptation trace decays
    float inhibit = 0.0f;    // fraction of neurons that are inhibitory (0 = none)
    bool dale = false;       // enforce Dale's law (sign-constrained synapses)
    float gain = 1.0f;       // neuromodulatory gain on the synaptic current
    // Synapses filter spikes. With readout_tau > 0 the readout sees the leaky
    // trace r_t = tau·r_{t-1} + s_t (a postsynaptic current) instead of the
    // instantaneous binary code. 0 keeps the round-3/4 behaviour exactly.
    float readout_tau = 0.0f;

    // --- structure (round 7): make the wiring and the clock less boring -----
    //
    // delay > 1 gives every recurrent synapse a conduction delay drawn from
    // 1..delay, so W_rec becomes a stack of delay taps and activity can travel
    // instead of appearing everywhere at once. This is the single change that
    // puts time *inside* the recurrent matrix.
    int delay = 1;
    // hetero > 0 draws each neuron's membrane leak (and its threshold) from a
    // log-normal instead of giving all H neurons the same beta. Cortical cells
    // are heterogeneous; identical units produce redundant codes.
    float hetero = 0.0f;
    // conn is the fraction of recurrent synapses that exist at init; the rest
    // are structurally zero and stay that way (see apply_structure()).
    float conn = 1.0f;
    // clusters > 0 groups neurons and multiplies the within-group synapse
    // probability by cluster_boost — a cheap stand-in for cortical clusters.
    int clusters = 0;
    float cluster_boost = 4.0f;
    // a second, slower adaptation trace (round 7). adapt/adapt_rho stay the fast
    // one, so a neuron can fatigue over ~10 ticks and *also* over ~100.
    float adapt_slow = 0.0f;
    float adapt_rho_slow = 0.99f;
    // a descending projection from layer l+1 back onto layer l, one tick
    // delayed. Closes the graph into a loop instead of a stack.
    bool topdown = false;
    // ticks each input token is held for (round 7). 1 is the round-3..6 clock;
    // above 1 the network runs several steps *inside* one character, which is
    // what turns spikes into events in time rather than one per byte.
    int substeps = 1;
    // --- heads (round 8): what sits *on top* of the spikes -------------------
    //
    // 0  linear readout             logits = W_out·[r^0 ; … ; r^{L-1}] + b
    // 1  liquid (LTC)               a liquid time-constant network: every unit
    //                               has its own leak, and that leak is set by
    //                               the input, so the *time constant* is a
    //                               function of what the network is reading.
    //                               State in the units.
    // 2  fast weights               a decaying key-value memory written by the
    //                               spikes and read by them: memory in a matrix
    //                               of weights, not in a membrane. State in the
    //                               synapses — the thing round 7 said was
    //                               missing.
    // 3  attention over the trace  the readout may look *back*: at every tick it
    //                               queries the spike traces of every tick up to
    //                               and including this one, so a cue that fired
    //                               24 ticks ago is still readable. The memory is
    //                               the attention weights.
    // 4  mlp on the trace          logits = W_o tanh(W_h x_t + b): one hidden
    //                               layer over the *current* trace. Pure
    //                               capacity, no memory at all — the control for
    //                               "did attention help, or is it just bigger?".
    int head = 0;
    int head_units = 32;       // liquid units U, the key dimension d, the hidden width
    float head_dt = 0.1f;      // liquid Euler step
    float head_decay = 0.95f;  // fast-weight memory decay λ per tick

    // --- round 10: strange machinery ---------------------------------------
    //
    // nested   layer l only updates every 2^l ticks: layer 0 every tick, layer 1
    //          every second, layer 2 every fourth. A hierarchy of clocks instead
    //          of a stack of layers; between its ticks a layer's membrane simply
    //          freezes (beta = 1, no reset, no spike).
    // noise    Gaussian noise on the membrane, every tick. Not for
    //          regularisation: at the right amplitude it makes a sub-threshold
    //          stimulus *detectable* (stochastic resonance), which `snn noise`
    //          measures as a d' curve with a maximum in the middle.
    // astro    a gliotransmitter field over the neuron grid. Bursts release it,
    //          it diffuses to its neighbours and decays slowly, and it
    //          multiplicatively gates the neurons under it — a third element
    //          with its own slow physics. One-way: the glia listen, and no
    //          gradient flows back through them.
    // wta      only the k most excited neurons of a layer may fire on a tick.
    // input_gain  a plain gain on the sensory current alone (layer 0). At 1.0 it
    //          is the identity; turned down it makes the stimulus sub-threshold,
    //          which is the only regime in which noise has anything to help.
    bool nested = false;
    float noise = 0.0f;
    float astro = 0.0f;
    float astro_decay = 0.02f;
    float astro_diffuse = 0.25f;
    int wta = 0;
    float input_gain = 1.0f;
    // silent ticks between a cue and its answer (round 7). Part of the *task*,
    // not of the network, but a checkpoint that does not record how its task
    // was laid out cannot be asked the same question again, so it travels in
    // the header with everything else.
    int blank = 0;
    // round 11: train with a *random* gap in [blank, blank + blank_span] instead
    // of one fixed gap. A model trained at exactly 24 learns when to look rather
    // than what to look at, and its accuracy is a peak at 24 that falls off on
    // both sides; a model trained on a range has to be gap-invariant. 0 keeps the
    // round-7..10 behaviour exactly.
    int blank_span = 0;

    bool soft = false;    // debug: smooth spikes (differentiable end to end)

    bool brainy() const { return adapt > 0.0f || inhibit > 0.0f; }
    // Is layer l awake on tick t? Without nested clocks every layer is awake on
    // every tick, which is the round-3..8 clock.
    bool live(int layer, int t) const {
        if (!nested) return true;
        const int sh = layer < 5 ? layer : 5;
        return (t & ((1 << sh) - 1)) == 0;
    }
    bool strange() const {
        return nested || noise > 0.0f || astro > 0.0f || wta > 0 || input_gain != 1.0f;
    }
    bool structured() const {
        return delay > 1 || hetero > 0.0f || conn < 1.0f || clusters > 0 || adapt_slow > 0.0f ||
               topdown;
    }
    bool valid(std::string* err = nullptr) const;
};

// One recurrent LIF layer.
struct SpLayer {
    Param w_in;   // [in, H]  (in = vocab for layer 0, else H)
    Param w_rec;  // [delay*H, H] — tap d (rows d*H..) is the synapse s_{t-1-d} -> h
    Param b;      // [1, H]
    Param theta;  // [1, H]  per-neuron threshold

    std::vector<uint8_t> inhib;  // per-neuron transmitter: 1 = inhibitory
    std::vector<uint8_t> mask;   // [delay*H, H] 1 = synapse exists; empty when dense
    std::vector<float> beta;     // [H] per-neuron membrane leak
    std::vector<int> cluster;    // [H] which cluster the neuron belongs to (0 if none)
};

class SpikingLM {
public:
    SpikingConfig cfg;
    std::vector<SpLayer> layers;
    Param w_out;  // [n_layer*H, vocab] — readout reads every layer's spikes
    Param b_out;  // [1, vocab]

    // Descending projections (round 7), one per adjacent layer pair: w_top[l] is
    // [H, H], source = layer l+1 at t-1, destination = layer l at t. Empty
    // unless cfg.topdown.
    std::vector<Param> w_top;

    // --- round 8: the model on top of the spikes ----------------------------
    // Only the head named by cfg.head is allocated; the others stay empty and
    // cost nothing. D = n_layer*H is the width of the spike trace the head reads.
    //
    // Liquid (head 1). Per unit i and tick t:
    //     f_i = σ(−(w_fx_i·z + w_fi_i·x + b_f_i))      (a gate)
    //     A_i = tanh(w_ax_i·z + w_aI_i·x + b_a_i)      (a target)
    //     s_i = 1 + w_τi·x                             (= 1/τ_i, input-dependent!)
    //     z_i ← (z_i + dt·f_i·A_i) / (1 + dt·(s_i + f_i))
    // The semi-implicit form keeps the denominator ≥ 1, so the head cannot blow
    // up whatever the input does. τ is not a parameter: it is computed from x.
    Param h_fx, h_fi, h_ax, h_ai, h_tau, h_bf, h_ba, h_wo;  // [D,U] / [1,U] / [U,V]
    // Fast weights (head 2). Per tick: k = tanh(W_k·x), v = W_v·x, q = tanh(W_q·x)
    // and M ← λ·M + v⊗k, logits = M_{t-1}·q. The memory is a V×d matrix of
    // synapses updated by outer products — Hebbian on the way in, linear on the
    // way out, with a decay λ that is the only thing between it and a tape.
    Param g_k, g_v, g_q;  // [D,d], [D,V], [D,d]

    // Attention over the trace (head 3). Per tick t, with the causal window
    // j <= t and scale c = 1/sqrt(U):
    //     q_t = tanh(W_q x_t)   k_t = tanh(W_k x_t)   v_t = W_v x_t
    //     a_tj = softmax_j( c · q_t · k_j )
    //     ctx_t = Σ_j a_tj v_j ,      logits_t = W_o ctx_t + b_out
    // The memory is not in a membrane and not in a decaying matrix: it is the
    // attention weights, which can point at a tick 24 steps back as easily as at
    // the previous one. That is the one property the gap needs.
    Param a_q, a_k, a_v;  // [D,U]
    Param a_o;            // [U,V]
    // MLP on the trace (head 4): logits = W_o relu(W_h x_t + b_h) + b_out.
    // No state of any kind — same tick in, same tick out.
    Param m_h, m_b, m_o;  // [D,U], [1,U], [U,V]

    // Slow homeostatic state: exponential moving average of each neuron's
    // firing rate. Not a parameter, not saved: it re-learns in a few hundred
    // steps, and a checkpoint should describe the weights, not the mood.
    std::vector<std::vector<float>> rate_ema;

    SpikingLM() = default;
    explicit SpikingLM(const SpikingConfig& c, uint32_t seed = 1337) { init(c, seed); }

    void init(const SpikingConfig& c, uint32_t seed = 1337);

    std::vector<Param*> params();
    std::vector<const Param*> params() const;

    // Everything the optimiser is allowed to touch. Per-neuron thresholds are
    // *not* in here: they are excitability variables set by intrinsic plasticity
    // (homeostasis), not graded parameters. Letting Adam push them as well just
    // creates a tug of war the homeostat always loses, because the loss can
    // always grow the drive faster than the threshold grows.
    std::vector<Param*> trainable();
    size_t num_params() const;
    void zero_grad();

    // `drive` (optional, length T) lets a caller cut the sensory input for
    // individual time steps: drive[t] == 0 means the layer-0 current is skipped
    // and the network has to run on its own recurrent activity. That is how the
    // "cut the input and watch it die" experiment works.
    // `drive` (optional, length T*B, indexed [t*B+b]) cuts the sensory input for
    // individual ticks and individual columns: drive == 0 means the layer-0
    // current is skipped, so the network has to run on its own recurrent
    // activity. That is how the "cut the input and watch it die" experiment
    // works, and how `snn fit --blank` inserts a silent gap between a cue and
    // its answer.
    void forward(const int* idx, int B, int T, const uint8_t* drive = nullptr);
    // `mask` (optional, length B*T) selects which positions contribute to the
    // loss. That is what turns a byte-stream trainer into a question answering
    // one: the question is context, only the answer is a target.
    float cross_entropy(const int* targets, int B, int T, const uint8_t* mask = nullptr) const;
    float forward_backward(const int* idx, const int* targets, int B, int T,
                           const uint8_t* mask = nullptr, const uint8_t* drive = nullptr);

    // Autoregressive sampling, carrying the membrane state forward.
    // `input_scale` = 0 cuts the sensory input entirely: the network then talks
    // to itself, which is what "dreaming" means here.
    // `silent` extra ticks are run with the input cut after the prompt, which is
    // how a model trained with a blank gap is asked a question.
    std::vector<int> generate(const std::vector<int>& prompt, int max_new, float temperature,
                              int top_k, std::mt19937& rng, float input_scale = 1.0f,
                              int silent = 0);

    // Mean firing rate of the cached forward pass (fraction of neurons that
    // spiked), per layer. The "only spikes" claim lives or dies here.
    std::vector<float> firing_rate() const;

    int rdim() const { return cfg.n_layer * cfg.hidden; }

    // Run the head over the cached spike trace: fills cache.logits from
    // cache.rv. Called by forward().
    void run_head(int B, int T);
    // Gradient of the loss w.r.t. the spike trace, given dlogits. Leaves the
    // per-layer slices in cache.ds_out and accumulates the head's own weights.
    void backward_head(int B, int T);

    // Per-neuron firing rate of the cached forward pass, [layer][neuron].
    std::vector<std::vector<float>> neuron_rates() const;

    // Project every synapse onto the sign its presynaptic neuron is allowed to
    // have (Dale's law). No-op unless cfg.dale. Call after each optimiser step.
    void apply_dales_law();

    // Zero every synapse that does not structurally exist (cfg.conn/clusters),
    // in both the value and the gradient, so Adam cannot resurrect it. Works on
    // the recurrent matrix and the descending projections. No-op when dense.
    void apply_structure();

    // Fraction of the recurrent matrix that is structurally nonzero.
    float structural_density() const;

    // Homeostatic intrinsic plasticity: pull each neuron's threshold toward the
    // value that makes it fire at `target`. Local rule; uses the cached spikes.
    void homeostasis(float eta, float target, float dt = 0.01f);

    // Synaptic scaling (Turrigiano): multiply each neuron's *incoming* weights
    // by a factor that pushes its firing rate toward `target`. Multiplicative
    // and local, so it preserves the sign of every synapse -- which means it
    // composes with Dale's law instead of fighting it. This is the half of
    // homeostasis that actually holds a rate: threshold adaptation alone runs
    // out of range and either saturates or kills the cell.
    void synaptic_scaling(float eta, float target, float dt = 0.01f);

    // --- round 9 ------------------------------------------------------------
    // Glial fields, one per layer: a coarse grid of transmitter concentration
    // that the spikes write into and the neurons read. Not a parameter, and
    // deliberately not differentiated.
    int astro_cw = 8, astro_ch = 4;  // the grid the field lives on, per layer
    // The noise source, seeded with the model so a run is reproducible.
    std::mt19937 noise_rng;

    // Kill the `fraction` least-driven neurons of every layer and grow new ones
    // with fresh incoming weights. Returns how many neurons were replaced.
    int apoptosis(float fraction, uint32_t seed);

    // How many synapses currently violate Dale's law (0 when the projection ran).
    int dale_violations() const;

    bool save(const std::string& path, const std::string& note = "") const;
    bool load(const std::string& path, std::string* note = nullptr);

    // Cached forward pass, kept for backward().
    struct Cache {
        int B = 0, T = 0;
        std::vector<int> idx;                        // [T*B] input bytes
        std::vector<std::vector<float>> s, v, a;     // per layer [T*B*H]
        std::vector<std::vector<float>> a2;          // per layer: slow adaptation trace
        std::vector<std::vector<float>> r;           // filtered spikes, same shape
        std::vector<std::vector<float>> ds, dv, da;  // per layer gradients [T*B*H]
        std::vector<std::vector<float>> da2;         // slow-trace gradient
        std::vector<float> logits;                   // [T*B*V]
        std::vector<float> dlogits;                  // [T*B*V]
        std::vector<float> ds_out;                   // [L*T*B*H] readout -> each layer
        // round 8 head state, kept for the backward pass
        std::vector<float> rv;   // [T*B*D] the spike trace the head reads
        std::vector<float> hz;   // [T*B*U] liquid state, post-update
        std::vector<float> hm;   // [T*B*V*d] fast-weight memory, post-update
        // round 9: what the strange machinery needs to replay itself backwards
        std::vector<std::vector<float>> af;    // per layer [T*cw*ch] glial field
        std::vector<std::vector<uint8_t>> wt;  // per layer [T*B*H] wta survivors
        // round 11: the attention / mlp heads
        std::vector<float> ha_q, ha_k, ha_v;  // [T*B*U] queries, keys, values
        std::vector<float> ha_w;              // [T*B*T] causal softmax weights
        std::vector<float> hm_h;              // [T*B*U] mlp hidden, pre-activation
    } cache;
};

// How a cue/answer pair is laid out on the tick clock.
//
//   cue bytes     each held for cfg.substeps ticks, input present
//   cfg.blank     ticks with the input *cut* — a real gap, not a filler byte
//   answer bytes  each held for cfg.substeps ticks, input present
//
// The prediction target of a tick t is the byte at tick t+1, so the only useful
// tick to score is one that *finishes* a byte: at the last tick of a byte the
// next tick is a different byte. `ans_end[t]` marks those and `ans_start[t]`
// marks the first tick of an answer byte, so the set of scored positions is
// exactly { t : ans_end[t] and ans_start[t+1] } — one per answer byte, whatever
// the number of sub-steps. (With substeps = 1 every tick is both, which is the
// round-3..6 layout.)
struct PairTicks {
    std::string chars;             // one character per tick
    std::vector<uint8_t> drive;    // 1 = input present at this tick
    std::vector<uint8_t> ans_end;  // 1 = last tick of an answer byte
    std::vector<uint8_t> ans_start;// 1 = first tick of an answer byte
};

// `blank_override` >= 0 replaces cfg.blank for this one layout, which is how
// training draws a different gap for every pair at every step.
PairTicks layout_pair(const SpikingConfig& c, const std::string& cue, const std::string& answer,
                      int blank_override = -1);

// Is position t a scored position: the tick finishes a byte and the next tick
// begins an answer byte?
inline bool pair_scored(const PairTicks& p, size_t t) {
    return t + 1 < p.chars.size() && p.ans_end[t] && p.ans_start[t + 1];
}

// λ(x) = ½·s/(1+s|x|)² — derivative of the smooth spike, used as the surrogate
// in the backward pass. `s` is the sharpness: at s = 1 the maximum slope is 0.5,
// which gives a very weak learning signal through a hard threshold; larger s
// sharpens it toward the step function while staying usable.
inline float spike_surrogate(float x, float s = 1.0f) {
    const float d = 1.0f + s * std::fabs(x);
    return 0.5f * s / (d * d);
}

// Smooth spike (soft mode), integral of spike_surrogate.
inline float spike_smooth(float x, float s = 1.0f) {
    const float ax = s * std::fabs(x);
    return 0.5f + 0.5f * s * x / (1.0f + ax);
}

inline float spike_hard(float x) { return x > 0.0f ? 1.0f : 0.0f; }

// Which side of the fence a neuron is on. Deterministic pseudo-random so that
// the same config always produces the same excitatory/inhibitory assignment and
// a checkpoint needs no extra bookkeeping.
inline bool sp_is_inhibitory(int layer, int neuron, float fraction) {
    if (fraction <= 0.0f) return false;
    if (fraction >= 1.0f) return true;
    uint32_t h = (uint32_t)neuron * 2654435761u ^ (uint32_t)layer * 40503u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return (h % 10000u) < (uint32_t)(fraction * 10000.0f);
}

}  // namespace luax
