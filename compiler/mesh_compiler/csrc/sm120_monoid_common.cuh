// SPDX-License-Identifier: Apache-2.0
// Canonical SM120 CUDA device primitives for associative reductions and
// ALG_C1_LIFTED monoids (online LSE, online softmax, unnormalized (m, l),
// and Chan parallel Welford).

#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr float kSm120Ln2 = 0.69314718055994530942f;
static constexpr float kSm120Log2E = 1.44269504088896340736f;

__device__ __forceinline__ bool sm120_is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000U) != 0x7F800000U;
}

__device__ __forceinline__ float sm120_neg_inf_f32() {
    return __uint_as_float(0xFF800000U);
}

// ============================================================================
// Sub-warp, Warp, and CTA Block Reductions
// ============================================================================

__device__ __forceinline__ float sm120_quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float sm120_quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float sm120_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float sm120_warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// CTA-wide sum reduction broadcast to all threads. Caller provides smem with
// at least (THREADS / 32) floats. Safe for back-to-back reuse of smem.
template <int THREADS>
__device__ __forceinline__ float sm120_block_reduce_sum(float v, float* smem) {
    static_assert(THREADS >= 32 && THREADS <= 1024 && (THREADS % 32) == 0,
                  "THREADS must be a warp multiple in [32, 1024]");
    constexpr int kWarps = THREADS / 32;
    v = sm120_warp_reduce_sum(v);
    if constexpr (kWarps == 1) {
        (void)smem;
        return v;
    } else {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) smem[warp] = v;
        __syncthreads();
        float wv = (lane < kWarps) ? smem[lane] : 0.0f;
        wv = sm120_warp_reduce_sum(wv);
        __syncthreads();
        return wv;
    }
}

// CTA-wide max reduction broadcast to all threads. Caller provides smem with
// at least (THREADS / 32) floats. Safe for back-to-back reuse of smem.
template <int THREADS>
__device__ __forceinline__ float sm120_block_reduce_max(float v, float* smem) {
    static_assert(THREADS >= 32 && THREADS <= 1024 && (THREADS % 32) == 0,
                  "THREADS must be a warp multiple in [32, 1024]");
    constexpr int kWarps = THREADS / 32;
    v = sm120_warp_reduce_max(v);
    if constexpr (kWarps == 1) {
        (void)smem;
        return v;
    } else {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) smem[warp] = v;
        __syncthreads();
        float wv = (lane < kWarps) ? smem[lane] : sm120_neg_inf_f32();
        wv = sm120_warp_reduce_max(wv);
        __syncthreads();
        return wv;
    }
}

// ============================================================================
// ALG_C1_LIFTED Online-LSE, Online-Softmax, and Unnormalized (m, l) Monoids
// ============================================================================

// Empty-partition-safe (-inf identity) associative log-sum-exp combine.
__device__ __forceinline__ float sm120_online_lse_combine(
    float la, float lb, bool base_e) {
    const bool valid_a = sm120_is_finite_f32(la);
    const bool valid_b = sm120_is_finite_f32(lb);
    if (!valid_a && !valid_b) return sm120_neg_inf_f32();
    if (valid_a && !valid_b) return la;
    if (!valid_a && valid_b) return lb;

    const float a_e = base_e ? la : (la * kSm120Ln2);
    const float b_e = base_e ? lb : (lb * kSm120Ln2);
    const float m = fmaxf(a_e, b_e);
    const float diff = fabsf(a_e - b_e);
    const float lse_e = m + log1pf(expf(-diff));
    return base_e ? lse_e : (lse_e * kSm120Log2E);
}

// Empty-partition-safe (-inf identity) online-softmax normalized merge weights
// and combined LSE: O_merged = wa * O_a + wb * O_b.
__device__ __forceinline__ void sm120_online_softmax_weights(
    float la,
    float lb,
    bool base_e,
    float& wa,
    float& wb,
    float& merged_lse) {
    const bool valid_a = sm120_is_finite_f32(la);
    const bool valid_b = sm120_is_finite_f32(lb);
    if (!valid_a && !valid_b) {
        wa = 0.0f;
        wb = 0.0f;
        merged_lse = sm120_neg_inf_f32();
        return;
    }
    if (valid_a && !valid_b) {
        wa = 1.0f;
        wb = 0.0f;
        merged_lse = la;
        return;
    }
    if (!valid_a && valid_b) {
        wa = 0.0f;
        wb = 1.0f;
        merged_lse = lb;
        return;
    }

    const float a_e = base_e ? la : (la * kSm120Ln2);
    const float b_e = base_e ? lb : (lb * kSm120Ln2);
    const float m = fmaxf(a_e, b_e);
    const float ea = expf(a_e - m);
    const float eb = expf(b_e - m);
    const float denom = ea + eb;
    if (denom > 0.0f) {
        const float inv_d = 1.0f / denom;
        wa = ea * inv_d;
        wb = eb * inv_d;
        const float lse_e = m + logf(denom);
        merged_lse = base_e ? lse_e : (lse_e * kSm120Log2E);
    } else {
        wa = 0.0f;
        wb = 0.0f;
        merged_lse = sm120_neg_inf_f32();
    }
}

// Unnormalized (m, l) online-softmax monoid combine returning rescaling
// factors alpha = exp(ma - m_out), beta = exp(mb - m_out) with empty-partition
// safety (m <= -1e20 or !finite or l <= 0 treated as identity).
__device__ __forceinline__ void sm120_online_ml_combine(
    float ma, float la,
    float mb, float lb,
    float& m_out, float& l_out,
    float& alpha_out, float& beta_out) {
    const bool valid_a = sm120_is_finite_f32(ma) && (ma > -1.0e20f) && (la > 0.0f);
    const bool valid_b = sm120_is_finite_f32(mb) && (mb > -1.0e20f) && (lb > 0.0f);
    if (!valid_a && !valid_b) {
        m_out = -1.0e30f;
        l_out = 0.0f;
        alpha_out = 0.0f;
        beta_out = 0.0f;
        return;
    }
    if (valid_a && !valid_b) {
        m_out = ma;
        l_out = la;
        alpha_out = 1.0f;
        beta_out = 0.0f;
        return;
    }
    if (!valid_a && valid_b) {
        m_out = mb;
        l_out = lb;
        alpha_out = 0.0f;
        beta_out = 1.0f;
        return;
    }
    const float mn = fmaxf(ma, mb);
    const float al = expf(ma - mn);
    const float bt = expf(mb - mn);
    m_out = mn;
    l_out = fmaf(la, al, lb * bt);
    alpha_out = al;
    beta_out = bt;
}

__device__ __forceinline__ float sm120_ml_to_lse(float m, float l) {
    return m + logf(fmaxf(l, 1e-12f));
}

// ============================================================================
// Chan Parallel Welford Monoid (n, mean, M2)
// ============================================================================

__device__ __forceinline__ void sm120_welford_combine(
    float na, float ma, float m2a,
    float nb, float mb, float m2b,
    float& n_out, float& m_out, float& m2_out) {
    const float n = na + nb;
    if (n <= 0.0f) {
        n_out = 0.0f;
        m_out = 0.0f;
        m2_out = 0.0f;
        return;
    }
    if (na <= 0.0f) {
        n_out = nb;
        m_out = mb;
        m2_out = m2b;
        return;
    }
    if (nb <= 0.0f) {
        n_out = na;
        m_out = ma;
        m2_out = m2a;
        return;
    }
    const float inv_n = 1.0f / n;
    const float delta = mb - ma;
    n_out = n;
    m_out = fmaf(delta, nb * inv_n, ma);
    m2_out = fmaf(delta * delta, (na * inv_n) * nb, m2a + m2b);
}
