// SPDX-License-Identifier: Apache-2.0
// Canonical SM120 CUDA device primitives for associative reductions,
// ALG_C1_LIFTED / ALG_C2_INTERVAL monoids (online LSE, online softmax,
// unnormalized (m, l), Chan parallel Welford, affine scan), FWHT-64, and
// BF16 / FP8 / NVFP4 pack/conversion helpers.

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

__device__ __forceinline__ void sm120_warp_argmax_pair(float& mv, unsigned int& mi) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
        const unsigned int oi = __shfl_xor_sync(0xffffffffu, mi, mask);
        if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
        }
    }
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

__device__ __forceinline__ float sm120_online_lse_base2_to_ln(float m_log2, float l) {
    return m_log2 * kSm120Ln2 + logf(fmaxf(l, 1.0e-12f));
}

// Online-LSE combine that also returns whether operand b strictly wins argmax.
__device__ __forceinline__ void sm120_online_lse_combine_with_pick(
    float la, float lb, bool base_e, float& merged_lse, bool& pick_b) {
    const bool valid_a = sm120_is_finite_f32(la);
    const bool valid_b = sm120_is_finite_f32(lb);
    merged_lse = sm120_online_lse_combine(la, lb, base_e);
    if (!valid_a && !valid_b) {
        pick_b = false;
    } else if (valid_a && !valid_b) {
        pick_b = false;
    } else if (!valid_a && valid_b) {
        pick_b = true;
    } else {
        pick_b = (lb > la);
    }
}

// ============================================================================
// Chan Parallel Welford Monoid (n, mean, M2) & ALG_C2_INTERVAL Affine Scan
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

__device__ __forceinline__ void sm120_welford_combine_weights(
    float na, float ma, float m2a,
    float nb, float mb, float m2b,
    float& n_out, float& m_out, float& m2_out,
    float& wa_out, float& wb_out) {
    sm120_welford_combine(na, ma, m2a, nb, mb, m2b, n_out, m_out, m2_out);
    if (n_out <= 0.0f) {
        wa_out = 0.0f;
        wb_out = 0.0f;
    } else if (na <= 0.0f) {
        wa_out = 0.0f;
        wb_out = 1.0f;
    } else if (nb <= 0.0f) {
        wa_out = 1.0f;
        wb_out = 0.0f;
    } else {
        const float inv_n = 1.0f / n_out;
        wa_out = na * inv_n;
        wb_out = nb * inv_n;
    }
}

// Associative non-commutative C2 affine scan combine:
//   local_left == false: peer (+) local = (a_peer * a_loc, a_peer * b_loc + b_peer)
//   local_left == true:  local (+) peer = (a_loc * a_peer, a_loc * b_peer + b_loc)
__device__ __forceinline__ void sm120_affine_scan_combine(
    float a_loc, float b_loc,
    float a_peer, float b_peer,
    bool local_left,
    float& a_out, float& b_out) {
    a_out = local_left ? (a_loc * a_peer) : (a_peer * a_loc);
    b_out = local_left ? fmaf(a_loc, b_peer, b_loc) : fmaf(a_peer, b_loc, b_peer);
}

// ============================================================================
// Orthonormal Block-64 Walsh-Hadamard Transform (FWHT-64) + Rademacher-Walsh
// ============================================================================

static constexpr uint64_t kSm120RadSignMask64 = 0xD2C7A5B961E348F1ULL;

__device__ __forceinline__ float sm120_rad_walsh_sign64(
    unsigned int j, uint32_t walsh_row) {
    const unsigned int idx = j & 63U;
    const unsigned int base_bit =
        static_cast<unsigned int>((kSm120RadSignMask64 >> idx) & 1ULL);
    const unsigned int walsh_bit =
        static_cast<unsigned int>(__popc(walsh_row & idx) & 1);
    return ((base_bit ^ walsh_bit) != 0U) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void sm120_fwht64_warp_pair(
    float& a, float& b, unsigned int lane) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
    #pragma unroll
    for (unsigned int mask = 1U; mask <= 16U; mask <<= 1U) {
        const float oa = __shfl_xor_sync(0xFFFFFFFFU, a, static_cast<int>(mask));
        const float ob = __shfl_xor_sync(0xFFFFFFFFU, b, static_cast<int>(mask));
        const bool hi = (lane & mask) != 0U;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

// ============================================================================
// BF16 / FP8 E4M3 / NVFP4 E2M1 Pack & Conversion Primitives (Zero FP16 Compute)
// ============================================================================

__device__ __forceinline__ uint32_t sm120_pack_bf16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint16_t sm120_pack_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ int32_t sm120_e2m1x4_to_i8x4(uint32_t u) {
    const uint32_t sel = u & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t s =
        ((u & 0x0008u) >> 3) | ((u & 0x0080u) << 1) |
        ((u & 0x0800u) << 5) | ((u & 0x8000u) << 9);
    const uint32_t mask = s * 0xFFu;
    return static_cast<int32_t>((pos & ~mask) | (neg & mask));
}
