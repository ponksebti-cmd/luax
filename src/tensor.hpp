// luax — tiny tensors & raw matrix kernels.
//
// Everything here is deliberately simple: flat row-major float buffers and a
// handful of hand written loops. No BLAS, no Eigen, no dependencies.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace luax {

// A trainable tensor, stored row-major as [rows][cols].
//
// For a linear layer the weight matrix is [in_features][out_features], so the
// forward pass is simply y = x * W + b.
struct Param {
    std::string name;
    int rows = 0;
    int cols = 0;

    std::vector<float> v;  // values
    std::vector<float> g;  // gradient of the loss w.r.t. v
    std::vector<float> m;  // Adam first moment
    std::vector<float> s;  // Adam second moment

    int size() const { return rows * cols; }

    void init(const std::string& name_, int r, int c, std::mt19937& rng, float stddev,
              bool constant = false, float value = 0.0f) {
        name = name_;
        rows = r;
        cols = c;
        const size_t n = (size_t)r * (size_t)c;
        v.assign(n, value);
        g.assign(n, 0.0f);
        m.assign(n, 0.0f);
        s.assign(n, 0.0f);
        if (!constant) {
            std::normal_distribution<float> nd(0.0f, stddev);
            for (size_t i = 0; i < n; ++i) v[i] = nd(rng);
        }
    }

    void zero_grad() { std::fill(g.begin(), g.end(), 0.0f); }
};

// ---------------------------------------------------------------------------
// Matrix kernels. All matrices are row-major. These are plain triple loops, but
// blocked four rows at a time so the inner loop streams B from cache instead of
// re-reading it per row; that is worth several times the throughput of the
// naive form.
// ---------------------------------------------------------------------------

// C[M,N] += A[M,K] * B[K,N]   (does not zero C)
inline void gemm_accum(const float* A, const float* B, float* C, int M, int K, int N) {
    const int M4 = M & ~3;  // batches are multiples of 4, so the tail is rare
#ifdef _OPENMP
#pragma omp parallel for if (M4 >= 128) schedule(static)
#endif
    for (int m = 0; m < M4; m += 4) {
        float* c0 = C + (size_t)m * N;
        float* c1 = c0 + N;
        float* c2 = c1 + N;
        float* c3 = c2 + N;
        const float* a0 = A + (size_t)m * K;
        const float* a1 = a0 + K;
        const float* a2 = a1 + K;
        const float* a3 = a2 + K;
        for (int k = 0; k < K; ++k) {
            const float* b = B + (size_t)k * N;
            const float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
            if (x0 == 0.0f && x1 == 0.0f && x2 == 0.0f && x3 == 0.0f) continue;
            for (int n = 0; n < N; ++n) {
                c0[n] += x0 * b[n];
                c1[n] += x1 * b[n];
                c2[n] += x2 * b[n];
                c3[n] += x3 * b[n];
            }
        }
    }
    for (int m = M4; m < M; ++m) {
        const float* a = A + (size_t)m * K;
        float* c = C + (size_t)m * N;
        for (int k = 0; k < K; ++k) {
            const float x = a[k];
            if (x == 0.0f) continue;
            const float* b = B + (size_t)k * N;
            for (int n = 0; n < N; ++n) c[n] += x * b[n];
        }
    }
}

// C[M,N] = A[M,K] * B[K,N]
inline void matmul(const float* A, const float* B, float* C, int M, int K, int N) {
    std::fill(C, C + (size_t)M * N, 0.0f);
    gemm_accum(A, B, C, M, K, N);
}

// dA[M,K] += dC[M,N] * B[K,N]^T      (gradient w.r.t. the left operand)
//
// B is transposed first: reading column n of B directly costs one cache line
// per float, which made this kernel the single slowest part of a step.
inline void matmul_dA(const float* dC, const float* B, float* dA, int M, int K, int N) {
    static thread_local std::vector<float> Bt;
    Bt.resize((size_t)N * K);
    for (int k = 0; k < K; ++k) {
        const float* brow = B + (size_t)k * N;
        for (int n = 0; n < N; ++n) Bt[(size_t)n * K + k] = brow[n];
    }
    gemm_accum(dC, Bt.data(), dA, M, N, K);
}

// dB[K,N] += A[M,K]^T * dC[M,N]      (gradient w.r.t. the right operand)
//
// Split over rows with one partial matrix per thread: every thread then reads
// dC once instead of K times, and the partials are summed at the end.
inline void matmul_dB(const float* A, const float* dC, float* dB, int M, int K, int N) {
    int nth = 1;
#ifdef _OPENMP
    nth = std::min(omp_get_max_threads(), std::max(1, M / 256));
#endif
    if (nth <= 1) {
        for (int m = 0; m < M; ++m) {
            const float* a = A + (size_t)m * K;
            const float* d = dC + (size_t)m * N;
            for (int k = 0; k < K; ++k) {
                const float x = a[k];
                if (x == 0.0f) continue;
                float* brow = dB + (size_t)k * N;
                for (int n = 0; n < N; ++n) brow[n] += x * d[n];
            }
        }
        return;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
    {
        std::vector<float> partial((size_t)K * N, 0.0f);
#pragma omp for schedule(static)
        for (int m = 0; m < M; ++m) {
            const float* a = A + (size_t)m * K;
            const float* d = dC + (size_t)m * N;
            for (int k = 0; k < K; ++k) {
                const float x = a[k];
                if (x == 0.0f) continue;
                float* brow = partial.data() + (size_t)k * N;
                for (int n = 0; n < N; ++n) brow[n] += x * d[n];
            }
        }
#pragma omp critical
        {
            for (int i = 0; i < K * N; ++i) dB[i] += partial[i];
        }
    }
#endif
}

// y[m,n] = x[m,:] . W[:,n] + b[n]
inline void linear_fwd(const float* x, const Param& W, const Param& b, float* y, int M, int K,
                       int N) {
    matmul(x, W.v.data(), y, M, K, N);
#ifdef _OPENMP
#pragma omp parallel for if (M >= 64)
#endif
    for (int m = 0; m < M; ++m) {
        float* yr = y + (size_t)m * N;
        for (int n = 0; n < N; ++n) yr[n] += b.v[n];
    }
}

// Backward of linear_fwd: accumulates into W.g / b.g and *overwrites* dx
// (if non-null) with the gradient w.r.t. the input.
inline void linear_bwd(const float* x, const Param& W, const float* dy, float* dx, Param& Wgrad,
                       Param& bgrad, int M, int K, int N) {
    matmul_dB(x, dy, Wgrad.g.data(), M, K, N);
    // db[n] += sum_m dy[m,n]  (serial: N is small, and this avoids a race)
    for (int m = 0; m < M; ++m) {
        const float* drow = dy + (size_t)m * N;
        for (int n = 0; n < N; ++n) bgrad.g[n] += drow[n];
    }
    if (dx != nullptr) {
        std::fill(dx, dx + (size_t)M * K, 0.0f);
        matmul_dA(dy, W.v.data(), dx, M, K, N);
    }
}

// ---------------------------------------------------------------------------
// LayerNorm (per row, over the C trailing elements)
// ---------------------------------------------------------------------------
inline void layernorm_fwd(const float* x, float* y, float* mu_out, float* rstd_out, const float* g,
                          const float* b, int rows, int C, float eps = 1e-5f) {
#ifdef _OPENMP
#pragma omp parallel for if (rows >= 32)
#endif
    for (int i = 0; i < rows; ++i) {
        const float* xr = x + (size_t)i * C;
        float* yr = y + (size_t)i * C;
        float mu = 0.0f;
        for (int c = 0; c < C; ++c) mu += xr[c];
        mu /= (float)C;
        float var = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float d = xr[c] - mu;
            var += d * d;
        }
        var /= (float)C;
        const float rstd = 1.0f / sqrtf(var + eps);
        mu_out[i] = mu;
        rstd_out[i] = rstd;
        for (int c = 0; c < C; ++c) yr[c] = (xr[c] - mu) * rstd * g[c] + b[c];
    }
}

// dx = f(x, dy); dg / db are accumulated. Runs serially because every row
// contributes to the same dg / db vectors.
inline void layernorm_bwd(const float* x, const float* dy, const float* mu, const float* rstd,
                          const float* g, float* dx, float* dg, float* db, int rows, int C) {
    for (int i = 0; i < rows; ++i) {
        const float* xr = x + (size_t)i * C;
        const float* dyr = dy + (size_t)i * C;
        float* dxr = dx + (size_t)i * C;
        const float m = mu[i], rs = rstd[i];

        // Two reductions are enough: no need to materialise dxhat.
        float mean1 = 0.0f, mean2 = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float dxh = dyr[c] * g[c];
            const float xh = (xr[c] - m) * rs;
            mean1 += dxh;
            mean2 += dxh * xh;
        }
        mean1 /= (float)C;
        mean2 /= (float)C;

        for (int c = 0; c < C; ++c) {
            const float xh = (xr[c] - m) * rs;
            const float dxh = dyr[c] * g[c];
            dxr[c] = rs * (dxh - mean1 - xh * mean2);
            dg[c] += dyr[c] * xh;
            db[c] += dyr[c];
        }
    }
}

// ---------------------------------------------------------------------------
// GELU (tanh approximation, the one GPT-2 uses)
// ---------------------------------------------------------------------------
inline float gelu_fwd(float x) {
    const float k = 0.7978845608f;  // sqrt(2/pi)
    const float u = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(u));
}

inline float gelu_bwd(float x) {
    const float k = 0.7978845608f;
    const float x3 = x * x * x;
    const float u = k * (x + 0.044715f * x3);
    const float t = tanhf(u);
    const float du = k * (1.0f + 3.0f * 0.044715f * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
}

// Scales every gradient by a common factor so the global L2 norm stays under
// `max_norm`. Returns the norm before clipping. Keeps transformer training from
// exploding, and lets us use a higher learning rate.
inline float clip_grad_norm(const std::vector<Param*>& ps, float max_norm) {
    double sum = 0.0;
    for (const Param* p : ps)
        for (float g : p->g) sum += (double)g * (double)g;
    const double norm = std::sqrt(sum);
    if (max_norm > 0.0f && norm > (double)max_norm && norm > 0.0) {
        const float scale = (float)((double)max_norm / norm);
        for (Param* p : ps)
            for (float& g : p->g) g *= scale;
    }
    return (float)norm;
}

// ---------------------------------------------------------------------------
// Optimiser: Adam with bias correction.
// ---------------------------------------------------------------------------
inline void adam_step(const std::vector<Param*>& ps, float lr, int step, float beta1 = 0.9f,
                      float beta2 = 0.999f, float eps = 1e-8f, float weight_decay = 0.0f,
                      bool decay_weights_only = true) {
    const float bc1 = 1.0f - powf(beta1, (float)step);
    const float bc2 = 1.0f - powf(beta2, (float)step);
    for (Param* p : ps) {
        const bool is_matrix = (p->rows > 1 && p->cols > 1);
        const float wd = (weight_decay > 0.0f && (!decay_weights_only || is_matrix)) ? weight_decay
                                                                                     : 0.0f;
        float* __restrict v = p->v.data();
        const float* __restrict g = p->g.data();
        float* __restrict m = p->m.data();
        float* __restrict s = p->s.data();
        const int n = p->size();
#ifdef _OPENMP
#pragma omp parallel for if (n >= 4096)
#endif
        for (int i = 0; i < n; ++i) {
            m[i] = beta1 * m[i] + (1.0f - beta1) * g[i];
            s[i] = beta2 * s[i] + (1.0f - beta2) * g[i] * g[i];
            const float mhat = m[i] / bc1;
            const float shat = s[i] / bc2;
            v[i] -= lr * (mhat / (sqrtf(shat) + eps) + wd * v[i]);
        }
    }
}

}  // namespace luax
