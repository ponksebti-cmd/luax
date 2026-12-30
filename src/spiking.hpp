// luax — a spiking neural network language model.
//
// Same job as the transformer (predict the next byte), different substrate:
//
//   • neurons are leaky integrate-and-fire (LIF) units that communicate with
//     binary spikes, not floats
//   • the network is recurrent over the *text*: one time step per byte
//   • the readout is linear over the spikes of every layer
//   • training uses a surrogate gradient (the spike is a step function, so its
//     true derivative is zero almost everywhere; a smooth pseudo-derivative is
//     substituted in the backward pass and the forward pass stays spiking)
//
// Dynamics, per layer l and time step t (hard-spike mode):
//
//     I_t   = W_in x_t + W_rec s_{t-1} + b
//     v_t   = β·v_{t-1} + I_t - θ·s_{t-1}          (subtractive reset)
//     s_t   = Θ(v_t - θ)                           (Θ = Heaviside)
//     y_t   = W_out s_t^(L-1) + b_out              (logits over the vocabulary)
//
// `soft` mode replaces Θ with the smooth σ(x) = ½ + ½·x/(1+|x|), whose
// derivative ½/(1+|x|)² is exactly the surrogate used in hard mode. Soft mode
// exists so the gradient check can compare analytic and numeric gradients of a
// genuinely differentiable function: it validates the BPTT code, while hard
// mode is what actually trains.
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
    float theta = 1.0f;   // firing threshold
    float sparsity = 0.0f;  // firing-rate penalty (nats per unit of mean spike rate)
    float slope = 1.0f;     // surrogate sharpness: λ(0) = slope/4, soft spike sees slope·x
    int input_bytes = 1;    // bytes summed into the layer-0 current (2 = also the previous byte)
    bool soft = false;    // debug: smooth spikes (differentiable end to end)

    bool valid(std::string* err = nullptr) const;
};

// One recurrent LIF layer.
struct SpLayer {
    Param w_in;   // [in, H]  (in = vocab for layer 0, else H)
    Param w_rec;  // [H, H]
    Param b;      // [1, H]
};

class SpikingLM {
public:
    SpikingConfig cfg;
    std::vector<SpLayer> layers;
    Param w_out;  // [n_layer*H, vocab] — readout reads every layer's spikes
    Param b_out;  // [1, vocab]

    SpikingLM() = default;
    explicit SpikingLM(const SpikingConfig& c, uint32_t seed = 1337) { init(c, seed); }

    void init(const SpikingConfig& c, uint32_t seed = 1337);

    std::vector<Param*> params();
    std::vector<const Param*> params() const;
    size_t num_params() const;
    void zero_grad();

    void forward(const int* idx, int B, int T);
    float cross_entropy(const int* targets, int B, int T) const;
    float forward_backward(const int* idx, const int* targets, int B, int T);

    // Autoregressive sampling, carrying the membrane state forward.
    std::vector<int> generate(const std::vector<int>& prompt, int max_new, float temperature,
                              int top_k, std::mt19937& rng);

    // Mean firing rate of the cached forward pass (fraction of neurons that
    // spiked), per layer. The "only spikes" claim lives or dies here.
    std::vector<float> firing_rate() const;

    bool save(const std::string& path, const std::string& note = "") const;
    bool load(const std::string& path, std::string* note = nullptr);

    // Cached forward pass, kept for backward().
    struct Cache {
        int B = 0, T = 0;
        std::vector<int> idx;                        // [T*B] input bytes
        std::vector<std::vector<float>> s, v;        // per layer [T*B*H]
        std::vector<std::vector<float>> ds, dv;      // per layer gradients [T*B*H]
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

}  // namespace luax
