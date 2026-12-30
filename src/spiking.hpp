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
//     I_t   = W_in·x_t + W_rec·s_{t-1}                    (synaptic current)
//     v_t   = β·v_{t-1} + g·I_t + b − θ_i·s_{t-1}          (leak, gain, reset)
//     x_t   = v_t − θ_i − α·a_t                            (threshold + adaptation)
//     s_t   = Θ(x_t)                                       (spike: 0 or 1)
//     a_{t+1} = ρ·a_t + s_t                                (adaptation trace)
//     y_t   = W_out·[s_t^0 ; … ; s_t^{L-1}] + b_out        (linear readout)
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

    bool soft = false;    // debug: smooth spikes (differentiable end to end)

    bool brainy() const { return adapt > 0.0f || inhibit > 0.0f; }
    bool valid(std::string* err = nullptr) const;
};

// One recurrent LIF layer.
struct SpLayer {
    Param w_in;   // [in, H]  (in = vocab for layer 0, else H)
    Param w_rec;  // [H, H]
    Param b;      // [1, H]
    Param theta;  // [1, H]  per-neuron threshold

    std::vector<uint8_t> inhib;  // per-neuron transmitter: 1 = inhibitory
};

class SpikingLM {
public:
    SpikingConfig cfg;
    std::vector<SpLayer> layers;
    Param w_out;  // [n_layer*H, vocab] — readout reads every layer's spikes
    Param b_out;  // [1, vocab]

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
    void forward(const int* idx, int B, int T, const uint8_t* drive = nullptr);
    // `mask` (optional, length B*T) selects which positions contribute to the
    // loss. That is what turns a byte-stream trainer into a question answering
    // one: the question is context, only the answer is a target.
    float cross_entropy(const int* targets, int B, int T, const uint8_t* mask = nullptr) const;
    float forward_backward(const int* idx, const int* targets, int B, int T,
                           const uint8_t* mask = nullptr);

    // Autoregressive sampling, carrying the membrane state forward.
    // `input_scale` = 0 cuts the sensory input entirely: the network then talks
    // to itself, which is what "dreaming" means here.
    std::vector<int> generate(const std::vector<int>& prompt, int max_new, float temperature,
                              int top_k, std::mt19937& rng, float input_scale = 1.0f);

    // Mean firing rate of the cached forward pass (fraction of neurons that
    // spiked), per layer. The "only spikes" claim lives or dies here.
    std::vector<float> firing_rate() const;

    // Per-neuron firing rate of the cached forward pass, [layer][neuron].
    std::vector<std::vector<float>> neuron_rates() const;

    // Project every synapse onto the sign its presynaptic neuron is allowed to
    // have (Dale's law). No-op unless cfg.dale. Call after each optimiser step.
    void apply_dales_law();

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

    // How many synapses currently violate Dale's law (0 when the projection ran).
    int dale_violations() const;

    bool save(const std::string& path, const std::string& note = "") const;
    bool load(const std::string& path, std::string* note = nullptr);

    // Cached forward pass, kept for backward().
    struct Cache {
        int B = 0, T = 0;
        std::vector<int> idx;                        // [T*B] input bytes
        std::vector<std::vector<float>> s, v, a;     // per layer [T*B*H]
        std::vector<std::vector<float>> r;           // filtered spikes, same shape
        std::vector<std::vector<float>> ds, dv, da;  // per layer gradients [T*B*H]
        std::vector<float> logits;                   // [T*B*V]
        std::vector<float> dlogits;                  // [T*B*V]
        std::vector<float> ds_out;                   // [L*T*B*H] readout -> each layer
    } cache;
};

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
