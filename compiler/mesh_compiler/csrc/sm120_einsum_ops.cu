// SPDX-License-Identifier: Apache-2.0
// Strictly-Library-Dtype Blackwell SM120 (sm_120a) Einsum, Gather-GQA,
// Chunked Online-LSE CE, and Fused Optimizer Kernels.
//
// ZERO non-library FP16 compute: strictly canonical library atoms:
//   - BF16 MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) + FP32 accum
//   - FP8_E4M3 MMA (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32) + FP32 accum
//     with DYNAMIC_PO2_GAUGE power-of-2 scaling
//   - FP32 for accumulators, online softmax / LSE, norms, and optimizer moments.

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int64_t kAlignBytes = 256;
constexpr int32_t kPadMultiple = 64;
constexpr int32_t kMaxNSSteps = 16;
constexpr int32_t kAdamWBlockElems = 4096;
constexpr float kNegInf = -1.0e30f;

__host__ __device__ __forceinline__ int64_t align_up_i64(int64_t v, int64_t a) {
    return (v <= 0) ? 0 : (((v + a - 1) / a) * a);
}
__host__ __device__ __forceinline__ int32_t align_up_i32(int32_t v, int32_t a) {
    return (v <= 0) ? 0 : (((v + a - 1) / a) * a);
}

// ============================================================================
// SM120 PTX Primitives (BF16 MMA, FP8 E4M3 MMA, ldmatrix, cp.async, warp ops)
// ============================================================================

__device__ __forceinline__ uint32_t cvta_shared_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async_16B(void* dst, const void* src) {
    uint32_t s = cvta_shared_u32(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t s = cvta_shared_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t s = cvta_shared_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ void block_sum_atomic(float v, float* out) {
    v = warp_sum(v);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) s += sm[w];
        atomicAdd(out, s);
    }
}
__device__ __forceinline__ void block_max_pos_atomic(float v, float* out) {
    v = warp_max(v);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) m = fmaxf(m, sm[w]);
        atomicMax(reinterpret_cast<uint32_t*>(out), __float_as_uint(m));
    }
}
__device__ __forceinline__ float po2_gauge_scale(float amax) {
    return (amax <= 1e-12f) ? 1.0f : exp2f(ceilf(log2f(amax / 448.0f)));
}
__device__ __forceinline__ float apply_act(float v, float softcap, int act) {
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    if (act == 1) return v / (1.0f + expf(-v));
    if (act == 2) return 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    if (act == 3) return fmaxf(v, 0.0f);
    if (act == 4) return tanhf(v);
    return v;
}
__device__ __forceinline__ float compute_clip_scale(const float* gnsq, float max_gn) {
    if (gnsq == nullptr || max_gn <= 0.0f) return 1.0f;
    float gn = sqrtf(fmaxf(*gnsq, 0.0f));
    return (gn > max_gn) ? (max_gn / (gn + 1e-6f)) : 1.0f;
}

// Shared 64x64x32 BF16 MMA step: sA[64][32] @ sB[64][32]^T -> acc[2][4][4] (4 warps = 2x2)
__device__ __forceinline__ void mma_64x64x32_bf16(
    const uint4* sA, const uint4* sB, float acc[2][4][4], int wm, int wn, int lane) {
    const int a_r = lane & 15, a_c = lane >> 4;
    const int b_mat = lane >> 3, b_r = (b_mat >> 1) * 8 + (lane & 7), b_c = b_mat & 1;
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        uint32_t ra[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r = wm * 32 + mi * 16 + a_r;
            ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &sA[r * 4 + ((kt * 2 + a_c) ^ (r & 3))]);
        }
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            int r = wn * 32 + np * 16 + b_r;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &sB[r * 4 + ((kt * 2 + b_c) ^ (r & 3))]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                mma_bf16_m16n8k16(acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3],
                                  ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);
                mma_bf16_m16n8k16(acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3],
                                  ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);
            }
        }
    }
}

template <bool TRANS>
__device__ __forceinline__ void load_bf16_64x32_smem(
    uint4* smem, const __nv_bfloat16* src, int32_t rows, int32_t K, int64_t ld,
    int32_t r0, int32_t k0, int tid) {
    const bool fast = (!TRANS) && ((ld & 7) == 0);
    for (int idx = tid; idx < 64 * 4; idx += 128) {
        const int r = idx >> 2, c16 = idx & 3;
        uint4* dst = &smem[r * 4 + (c16 ^ (r & 3))];
        const int rg = r0 + r, kg = k0 + c16 * 8;
        if (fast && rg < rows && kg + 7 < K) {
            cp_async_16B(dst, src + static_cast<int64_t>(rg) * ld + kg);
        } else {
            __nv_bfloat16 t[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int kc = kg + u;
                if (rg < rows && kc < K) {
                    t[u] = TRANS ? src[static_cast<int64_t>(kc) * ld + rg]
                                 : src[static_cast<int64_t>(rg) * ld + kc];
                } else {
                    t[u] = __float2bfloat16(0.0f);
                }
            }
            *dst = *reinterpret_cast<const uint4*>(t);
        }
    }
}

// ============================================================================
// CONTRACT 1: Generalized Library-Dtype Einsum GEMM (BF16 + FP8_E4M3)
//             & Fused Polar-Express / Newton-Schulz (SYRK + Update-X)
// ============================================================================

template <bool SYM_UPPER, bool HAS_C>
__device__ __forceinline__ void store_64x64_tile_bf16(
    const float acc[2][4][4], const __nv_bfloat16* Cb, __nv_bfloat16* Ob,
    int32_t M, int32_t N, int64_t ldc, int64_t ldo, int bm, int bn, int wm, int wn,
    int gid, int tid4, float alpha, float beta, float softcap, int32_t act_kind) {
    const int m0 = bm * 64, n0 = bn * 64;
    auto put = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        float ov = alpha * v;
        if constexpr (HAS_C) ov = fmaf(beta, __bfloat162float(Cb[static_cast<int64_t>(r) * ldc + c]), ov);
        __nv_bfloat16 bv = __float2bfloat16(apply_act(ov, softcap, act_kind));
        Ob[static_cast<int64_t>(r) * ldo + c] = bv;
        if constexpr (SYM_UPPER) { if (bm < bn && c < M && r < N) Ob[static_cast<int64_t>(c) * ldo + r] = bv; }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm * 32 + mi * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c0 = n0 + wn * 32 + nj * 8 + tid4 * 2;
            put(r0, c0, acc[mi][nj][0]); put(r0, c0 + 1, acc[mi][nj][1]);
            put(r1, c0, acc[mi][nj][2]); put(r1, c0 + 1, acc[mi][nj][3]);
        }
    }
}

template <bool TRANS_A, bool TRANS_B, bool SYM_UPPER, bool HAS_C>
__global__ void __launch_bounds__(128, 2)
sm120_einsum_gemm_bf16_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ C, __nv_bfloat16* __restrict__ O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int64_t ba, int64_t bb, int64_t bc, int64_t bo, float alpha, float beta, float softcap, int32_t act_kind) {
    const int bm = static_cast<int>(blockIdx.y), bn = static_cast<int>(blockIdx.x);
    if constexpr (SYM_UPPER) { if (bm > bn) return; }
    if (bm * 64 >= M || bn * 64 >= N) return;
    const int64_t b_idx = static_cast<int64_t>(blockIdx.z);
    const __nv_bfloat16 *Ab = A + b_idx * ba, *Bb = B + b_idx * bb, *Cb = HAS_C ? (C + b_idx * bc) : nullptr;
    __nv_bfloat16* Ob = O + b_idx * bo;
    __shared__ __align__(128) uint4 sA[64 * 4], sB[64 * 4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp >> 1, wn = warp & 1;
    float acc[2][4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 32) {
        load_bf16_64x32_smem<TRANS_A>(sA, Ab, M, K, lda, bm * 64, k0, tid);
        load_bf16_64x32_smem<!TRANS_B>(sB, Bb, N, K, ldb, bn * 64, k0, tid);
        cp_async_commit(); cp_async_wait<0>(); __syncthreads();
        mma_64x64x32_bf16(sA, sB, acc, wm, wn, lane);
        __syncthreads();
    }
    store_64x64_tile_bf16<SYM_UPPER, HAS_C>(acc, Cb, Ob, M, N, ldc, ldo, bm, bn, wm, wn, lane >> 2, lane & 3, alpha, beta, softcap, act_kind);
}

template <bool SYM_UPPER, bool HAS_C>
__global__ void __launch_bounds__(128, 2)
sm120_einsum_gemm_fp8_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ sa_ptr, const float* __restrict__ sb_ptr,
    const __nv_bfloat16* __restrict__ C, __nv_bfloat16* __restrict__ O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo, float alpha, float beta) {
    const int bm = static_cast<int>(blockIdx.y), bn = static_cast<int>(blockIdx.x);
    if constexpr (SYM_UPPER) { if (bm > bn) return; }
    const int m0 = bm * 64, n0 = bn * 64;
    if (m0 >= M || n0 >= N) return;
    __shared__ __align__(128) uint4 sA[64 * 4], sB[64 * 4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp >> 1, wn = warp & 1;
    const int a_r = lane & 15, a_c = lane >> 4, b_mat = lane >> 3, b_r = (b_mat >> 1) * 8 + (lane & 7), b_c = b_mat & 1;
    float acc[2][4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 64) {
        for (int idx = tid; idx < 64 * 4; idx += 128) {
            const int r = idx >> 2, c16 = idx & 3, rg = m0 + r, ng = n0 + r, kg = k0 + c16 * 16;
            uint4 *da = &sA[r * 4 + (c16 ^ (r & 3))], *db = &sB[r * 4 + (c16 ^ (r & 3))];
            if (rg < M && kg + 15 < K && !(lda & 15)) cp_async_16B(da, A_fp8 + static_cast<int64_t>(rg) * lda + kg);
            else { uint8_t t[16]; for (int u = 0; u < 16; ++u) t[u] = (rg < M && kg + u < K) ? A_fp8[static_cast<int64_t>(rg) * lda + kg + u] : 0; *da = *reinterpret_cast<const uint4*>(t); }
            if (ng < N && kg + 15 < K && !(ldb & 15)) cp_async_16B(db, B_fp8 + static_cast<int64_t>(ng) * ldb + kg);
            else { uint8_t t[16]; for (int u = 0; u < 16; ++u) t[u] = (ng < N && kg + u < K) ? B_fp8[static_cast<int64_t>(ng) * ldb + kg + u] : 0; *db = *reinterpret_cast<const uint4*>(t); }
        }
        cp_async_commit(); cp_async_wait<0>(); __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) { int r = wm * 32 + mi * 16 + a_r; ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &sA[r * 4 + ((kt * 2 + a_c) ^ (r & 3))]); }
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                int r = wn * 32 + np * 16 + b_r; uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &sB[r * 4 + ((kt * 2 + b_c) ^ (r & 3))]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_fp8_m16n8k32(acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);
                    mma_fp8_m16n8k32(acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);
                }
            }
        }
        __syncthreads();
    }
    const float eff_a = alpha * (sa_ptr ? *sa_ptr : 1.0f) * (sb_ptr ? *sb_ptr : 1.0f);
    store_64x64_tile_bf16<SYM_UPPER, HAS_C>(acc, C, O, M, N, ldc, ldo, bm, bn, wm, wn, lane >> 2, lane & 3, eff_a, beta, 0.0f, 0);
}

__global__ void sm120_absmax_bf16_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ amax_out, int64_t numel) {
    float mx = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        mx = fmaxf(mx, fabsf(__bfloat162float(src[i])));
    }
    block_max_pos_atomic(mx, amax_out);
}

__global__ void sm120_quantize_bf16_to_fp8_po2_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst,
    const float* __restrict__ amax_in, float* __restrict__ scale_out,
    int32_t M, int32_t K, int32_t K_pad) {
    const float sc = po2_gauge_scale(*amax_in);
    const float inv_sc = 1.0f / sc;
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = sc;
    const int64_t pairs = static_cast<int64_t>(M) * (K_pad >> 1);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < pairs; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t r = static_cast<int32_t>(idx / (K_pad >> 1));
        const int32_t c = static_cast<int32_t>((idx % (K_pad >> 1)) << 1);
        float v0 = (c < K) ? (__bfloat162float(src[static_cast<int64_t>(r) * K_pad + c]) * inv_sc) : 0.0f;
        float v1 = (c + 1 < K) ? (__bfloat162float(src[static_cast<int64_t>(r) * K_pad + c + 1]) * inv_sc) : 0.0f;
        reinterpret_cast<uint16_t*>(dst)[idx] = pack_e4m3x2(v0, v1);
    }
}

template <int MODE>
__global__ void sm120_ns_prep_norm_kernel(
    const __nv_bfloat16* __restrict__ g, __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ gnsq, float* __restrict__ norm_sq,
    float mom, float max_gn, int64_t numel) {
    const float clip = compute_clip_scale(gnsq, max_gn);
    float acc = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float gv = __bfloat162float(g[i]) * clip, v = gv;
        if constexpr (MODE > 0) {
            float bv = fmaf(mom, __bfloat162float(buf[i]), gv);
            buf[i] = __float2bfloat16(bv);
            v = (MODE == 2) ? fmaf(mom, bv, gv) : bv;
        }
        acc = fmaf(v, v, acc);
    }
    block_sum_atomic(acc, norm_sq);
}

template <int MODE>
__global__ void sm120_ns_pack_x0_kernel(
    const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ buf,
    const float* __restrict__ norm_sq, const float* __restrict__ gnsq,
    __nv_bfloat16* __restrict__ x0, float mom, float max_gn, float eps,
    int32_t M, int32_t N, int32_t N_pad, int32_t transposed) {
    const float clip = compute_clip_scale(gnsq, max_gn);
    const float inv_n = 1.0f / (sqrtf(fmaxf(*norm_sq, 0.0f)) + eps);
    const int64_t tot = static_cast<int64_t>(M) * N_pad;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < tot; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t r = static_cast<int32_t>(idx / N_pad), c = static_cast<int32_t>(idx % N_pad);
        if (c >= N) { x0[idx] = __float2bfloat16(0.0f); continue; }
        const int64_t si = transposed ? (static_cast<int64_t>(c) * M + r) : (static_cast<int64_t>(r) * N + c);
        float gv = __bfloat162float(g[si]) * clip, v = gv;
        if constexpr (MODE == 1) v = __bfloat162float(buf[si]);
        else if constexpr (MODE == 2) v = fmaf(mom, __bfloat162float(buf[si]), gv);
        x0[idx] = __float2bfloat16(v * inv_n);
    }
}

template <bool IS_UPD, bool ZERO_G>
__global__ void sm120_ns_finish_kernel(
    __nv_bfloat16* __restrict__ dst, __nv_bfloat16* __restrict__ grad,
    const __nv_bfloat16* __restrict__ x_fin, float decay, float step_sc,
    int32_t M, int32_t N, int32_t N_pad, int32_t transposed) {
    const int64_t tot = static_cast<int64_t>(M) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < tot; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t r = static_cast<int32_t>(idx / N), c = static_cast<int32_t>(idx % N);
        const int64_t di = transposed ? (static_cast<int64_t>(c) * M + r) : (static_cast<int64_t>(r) * N + c);
        float xv = __bfloat162float(x_fin[static_cast<int64_t>(r) * N_pad + c]);
        if constexpr (IS_UPD) {
            dst[di] = __float2bfloat16(fmaf(-step_sc, xv, __bfloat162float(dst[di]) * decay));
            if constexpr (ZERO_G) grad[di] = __float2bfloat16(0.0f);
        } else {
            dst[di] = __float2bfloat16(xv);
        }
    }
}

struct NSScratchLayout {
    __nv_bfloat16 *x0, *x1, *a, *b;
    uint8_t *fp8_a, *fp8_b;
    float *norm_sq, *amax, *scale;  // distinct pointers -> zero race!
};

inline NSScratchLayout bind_ns_scratch(void* ptr, int32_t Mp, int32_t Np) {
    uint8_t* p = reinterpret_cast<uint8_t*>(ptr);
    const int64_t xb = align_up_i64(static_cast<int64_t>(Mp) * Np * 2, kAlignBytes);
    const int64_t ab = align_up_i64(static_cast<int64_t>(Mp) * Mp * 2, kAlignBytes);
    const int64_t fa = align_up_i64(static_cast<int64_t>(Mp) * Np, kAlignBytes);
    const int64_t fb = align_up_i64(static_cast<int64_t>(Mp) * Mp, kAlignBytes);
    NSScratchLayout s{};
    s.x0 = reinterpret_cast<__nv_bfloat16*>(p); p += xb;
    s.x1 = reinterpret_cast<__nv_bfloat16*>(p); p += xb;
    s.a = reinterpret_cast<__nv_bfloat16*>(p); p += ab;
    s.b = reinterpret_cast<__nv_bfloat16*>(p); p += ab;
    s.fp8_a = p; p += fa;
    s.fp8_b = p; p += fb;
    float* meta = reinterpret_cast<float*>(p);
    s.norm_sq = meta; s.amax = meta + 1; s.scale = meta + 3;
    return s;
}

void resolve_ns_coeffs(int32_t steps, const float* user_abc, float out[kMaxNSSteps][3]) {
    static const float pe3[3][3] = {
        {7.49282252f, -20.91639868f, 15.03421161f},
        {3.81528045f, -3.12256096f, 0.67222959f},
        {2.69008443f, -2.00605884f, 0.45810482f},
    };
    static const float pe5[5][3] = {
        {7.49282252f, -20.91639868f, 15.03421161f},
        {4.11994231f, -3.47715443f, 0.75562985f},
        {3.21602224f, -2.42973236f, 0.50975850f},
        {2.19904298f, -1.55580524f, 0.39519118f},
        {1.89016945f, -1.27176970f, 0.38158923f},
    };
    for (int i = 0; i < steps; ++i) {
        const float* src = user_abc ? (user_abc + 3 * i) : (steps == 3 ? pe3[i] : (steps == 5 ? pe5[i] : nullptr));
        out[i][0] = src ? src[0] : 3.4445f;
        out[i][1] = src ? src[1] : -4.7750f;
        out[i][2] = src ? src[2] : 2.0315f;
    }
}

cudaError_t run_polar_iters(
    const NSScratchLayout& sc, int32_t M, int32_t N, int32_t Mp, int32_t Np,
    int32_t steps, const float coeffs[kMaxNSSteps][3], int32_t use_fp8,
    cudaStream_t st, __nv_bfloat16** x_fin) {
    dim3 g_mm((M + 63) / 64, (M + 63) / 64, 1), g_mn((N + 63) / 64, (M + 63) / 64, 1);
    __nv_bfloat16 *xc = sc.x0, *xn = sc.x1;
    for (int s = 0; s < steps; ++s) {
        const float a = coeffs[s][0], b = coeffs[s][1], c = coeffs[s][2];
        if (use_fp8) {
            cudaMemsetAsync(sc.amax, 0, 2 * sizeof(float), st);
            int qb = static_cast<int>(std::min<int64_t>(512, (static_cast<int64_t>(M) * Np + 255) / 256));
            sm120_absmax_bf16_kernel<<<qb, 256, 0, st>>>(xc, sc.amax, static_cast<int64_t>(M) * Np);
            sm120_quantize_bf16_to_fp8_po2_kernel<<<qb, 256, 0, st>>>(xc, sc.fp8_a, sc.amax, sc.scale, M, N, Np);
            sm120_einsum_gemm_fp8_kernel<true, false><<<g_mm, 128, 0, st>>>(
                sc.fp8_a, sc.fp8_a, sc.scale, sc.scale, nullptr, sc.a, M, M, Np, Np, Np, Mp, Mp, 1.0f, 0.0f);
            int ab = static_cast<int>(std::min<int64_t>(512, (static_cast<int64_t>(M) * Mp + 255) / 256));
            sm120_absmax_bf16_kernel<<<ab, 256, 0, st>>>(sc.a, sc.amax + 1, static_cast<int64_t>(M) * Mp);
            sm120_quantize_bf16_to_fp8_po2_kernel<<<ab, 256, 0, st>>>(sc.a, sc.fp8_b, sc.amax + 1, sc.scale + 1, M, M, Mp);
            sm120_einsum_gemm_fp8_kernel<true, true><<<g_mm, 128, 0, st>>>(
                sc.fp8_b, sc.fp8_b, sc.scale + 1, sc.scale + 1, sc.a, sc.b, M, M, Mp, Mp, Mp, Mp, Mp, c, b);
        } else {
            sm120_einsum_gemm_bf16_kernel<false, true, true, false><<<g_mm, 128, 0, st>>>(
                xc, xc, nullptr, sc.a, M, M, N, Np, Np, Mp, Mp, 0, 0, 0, 0, 1.0f, 0.0f, 0.0f, 0);
            sm120_einsum_gemm_bf16_kernel<false, true, true, true><<<g_mm, 128, 0, st>>>(
                sc.a, sc.a, sc.a, sc.b, M, M, M, Mp, Mp, Mp, Mp, 0, 0, 0, 0, c, b, 0.0f, 0);
        }
        sm120_einsum_gemm_bf16_kernel<false, false, false, true><<<g_mn, 128, 0, st>>>(
            sc.b, xc, xc, xn, M, N, M, Mp, Np, Np, Np, 0, 0, 0, 0, 1.0f, a, 0.0f, 0);
        __nv_bfloat16* t = xc; xc = xn; xn = t;
    }
    *x_fin = xc;
    return cudaGetLastError();
}

// ============================================================================
// CONTRACT 2: StreamingSoftmaxContract with IndexGatherSpec
//             (Gather-GQA Fwd + Bwd + BwdCtx for D in {64, 128, 256, 512})
// ============================================================================

__device__ __forceinline__ int64_t load_slot(const void* ptr, int64_t idx, int is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[idx]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}
__device__ __forceinline__ bool draft_ok(int q_slot, int kd, int mode, int sb) {
    return (mode == 1) ? (kd <= q_slot) : ((mode == 2) ? ((kd / sb) <= (q_slot / sb)) : true);
}

template <int HEAD_DIM, int BN>
__device__ __forceinline__ void gqa_load_kv(
    __nv_bfloat16* sKV, const __nv_bfloat16* pool, const __nv_bfloat16* draft,
    const void* ctx_idx, const uint8_t* ctx_val, int64_t ps0, int64_t ps1,
    int64_t ds0, int64_t ds1, int64_t ds2, int64_t ci_s0,
    int b, int h, int n_len, int base, bool is_draft, int i64, int tid) {
    constexpr int d_vec = HEAD_DIM >> 3;
    for (int idx = tid; idx < BN * d_vec; idx += 128) {
        const int r = idx / d_vec, c8 = idx % d_vec;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < n_len) {
            if (is_draft) {
                v = *reinterpret_cast<const uint4*>(draft + b * ds0 + h * ds1 + (base + r) * ds2 + c8 * 8);
            } else {
                const int64_t p = static_cast<int64_t>(b) * ci_s0 + base + r;
                if (ctx_val[p] != 0) v = *reinterpret_cast<const uint4*>(pool + load_slot(ctx_idx, p, i64) * ps0 + h * ps1 + c8 * 8);
            }
        }
        reinterpret_cast<uint4*>(sKV + r * HEAD_DIM)[c8] = v;
    }
}

// Warp-sliced [16, HEAD_DIM] @ [BN, HEAD_DIM]^T -> sRed[4][16][BN]
template <int HEAD_DIM, int BN>
__device__ __forceinline__ void gqa_qk_mma(
    const __nv_bfloat16* sA, const __nv_bfloat16* sB, float* sRed, int warp, int lane) {
    constexpr int DPW = HEAD_DIM / 4, K16 = DPW / 16, BN8 = BN / 8;
    const int d_off = warp * DPW, gid = lane >> 2, tid4 = lane & 3;
    const int a_r = lane & 15, a_c8 = (lane >> 4) * 8;
    const int bm = lane >> 3, b_r = (bm >> 1) * 8 + (lane & 7), b_c8 = (bm & 1) * 8;
    float rT[BN8][4] = {};
    #pragma unroll
    for (int kt = 0; kt < K16; ++kt) {
        const int kd = d_off + kt * 16;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, sA + a_r * HEAD_DIM + kd + a_c8);
        #pragma unroll
        for (int np = 0; np < BN8 / 2; ++np) {
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, sB + (np * 16 + b_r) * HEAD_DIM + kd + b_c8);
            mma_bf16_m16n8k16(rT[2 * np][0], rT[2 * np][1], rT[2 * np][2], rT[2 * np][3], a0, a1, a2, a3, b0, b1);
            mma_bf16_m16n8k16(rT[2 * np + 1][0], rT[2 * np + 1][1], rT[2 * np + 1][2], rT[2 * np + 1][3], a0, a1, a2, a3, b2, b3);
        }
    }
    float* sw = sRed + warp * (16 * BN);
    #pragma unroll
    for (int n = 0; n < BN8; ++n) {
        sw[gid * BN + n * 8 + tid4 * 2] = rT[n][0]; sw[gid * BN + n * 8 + tid4 * 2 + 1] = rT[n][1];
        sw[(gid + 8) * BN + n * 8 + tid4 * 2] = rT[n][2]; sw[(gid + 8) * BN + n * 8 + tid4 * 2 + 1] = rT[n][3];
    }
}

// Warp-sliced [16, BN] @ [BN, HEAD_DIM] -> rOut[DPW/8][4]
template <int HEAD_DIM, int BN>
__device__ __forceinline__ void gqa_pv_mma(
    const __nv_bfloat16* sP, const __nv_bfloat16* sV, float rOut[HEAD_DIM / 32][4], int warp, int lane) {
    constexpr int DPW = HEAD_DIM / 4, DN8 = DPW / 8, BNK16 = BN / 16;
    const int d_off = warp * DPW, a_r = lane & 15, a_c8 = (lane >> 4) * 8;
    #pragma unroll
    for (int ks = 0; ks < BNK16; ++ks) {
        uint32_t p0, p1, p2, p3;
        ldmatrix_x4(p0, p1, p2, p3, sP + a_r * BN + ks * 16 + a_c8);
        #pragma unroll
        for (int dp = 0; dp < DN8 / 2; ++dp) {
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4_trans(b0, b1, b2, b3, sV + (ks * 16 + a_r) * HEAD_DIM + d_off + dp * 16 + a_c8);
            mma_bf16_m16n8k16(rOut[2 * dp][0], rOut[2 * dp][1], rOut[2 * dp][2], rOut[2 * dp][3], p0, p1, p2, p3, b0, b1);
            mma_bf16_m16n8k16(rOut[2 * dp + 1][0], rOut[2 * dp + 1][1], rOut[2 * dp + 1][2], rOut[2 * dp + 1][3], p0, p1, p2, p3, b2, b3);
        }
    }
}

template <int HEAD_DIM>
__global__ void __launch_bounds__(128, 2)
sm120_gather_gqa_fwd_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool, const __nv_bfloat16* __restrict__ k_draft,
    const __nv_bfloat16* __restrict__ v_draft, const void* __restrict__ ctx_idx,
    const uint8_t* __restrict__ ctx_val, const float* __restrict__ far_bias,
    __nv_bfloat16* __restrict__ out_ptr, float* __restrict__ lse_ptr,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3,
    int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2,
    int64_t os0, int64_t os1, int64_t os2, int64_t os3,
    int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3,
    int64_t ci_s0, int64_t fb_sb, int64_t fb_sh,
    float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk,
    int32_t k_ctx, int32_t k_base, int32_t k_far, int32_t mask_mode, int32_t sub_blk,
    int32_t fb_mode, int32_t ctx_i64) {
    constexpr int BN = (HEAD_DIM >= 512) ? 16 : 32;
    constexpr int DPW = HEAD_DIM / 4, DN8 = DPW / 8;
    const int b = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), mt = static_cast<int>(blockIdx.z);
    const int m_q = G * blk, m0 = mt * 16;
    if (m0 >= m_q) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int d_off = warp * DPW;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sKV = sQ + 16 * HEAD_DIM;
    float* sRed = reinterpret_cast<float*>(sKV + BN * HEAD_DIM);
    __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(sRed + 4 * 16 * BN);
    __shared__ float sM[16], sL[16], sAlpha[16];

    for (int idx = tid; idx < 16 * (HEAD_DIM >> 3); idx += 128) {
        const int r = idx / (HEAD_DIM >> 3), c8 = idx % (HEAD_DIM >> 3), mg = m0 + r;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (mg < m_q) v = *reinterpret_cast<const uint4*>(q_ptr + b * qs0 + h * qs1 + (mg / blk) * qs2 + (mg % blk) * qs3 + c8 * 8);
        reinterpret_cast<uint4*>(sQ + r * HEAD_DIM)[c8] = v;
    }
    if (tid < 16) { sM[tid] = kNegInf; sL[tid] = 0.0f; sAlpha[tid] = 1.0f; }
    __syncthreads();

    float rO[DN8][4] = {};
    auto step_tile = [&](int n_len, bool is_draft, int base) {
        gqa_load_kv<HEAD_DIM, BN>(sKV, k_pool, k_draft, ctx_idx, ctx_val, kps0, kps1, kds0, kds1, kds2, ci_s0, b, h, n_len, base, is_draft, ctx_i64, tid);
        __syncthreads();
        gqa_qk_mma<HEAD_DIM, BN>(sQ, sKV, sRed, warp, lane);
        __syncthreads();
        if (tid < 16) {
            const int r = tid, mg = m0 + r, gi = (mg < m_q) ? (mg / blk) : 0, qs = (mg < m_q) ? (mg % blk) : 0;
            float rs[BN], mb = kNegInf;
            #pragma unroll
            for (int c = 0; c < BN; ++c) {
                bool ok = (mg < m_q) && (c < n_len) && (is_draft ? draft_ok(qs, base + c, mask_mode, sub_blk) : (ctx_val[static_cast<int64_t>(b) * ci_s0 + base + c] != 0));
                if (ok) {
                    float v = (sRed[r * BN + c] + sRed[16 * BN + r * BN + c] + sRed[32 * BN + r * BN + c] + sRed[48 * BN + r * BN + c]) * scale;
                    if (!is_draft && fb_mode != 0 && far_bias != nullptr) {
                        int kn = base + c;
                        if (fb_mode == 1) v += far_bias[b * fb_sb + (h * G + gi) * fb_sh + kn];
                        else if (fb_mode == 2 && kn >= k_base && (kn - k_base) < k_far) v += far_bias[b * fb_sb + (kn - k_base)];
                    }
                    rs[c] = v; mb = fmaxf(mb, v);
                } else rs[c] = kNegInf;
            }
            float mo = sM[r], mn = fmaxf(mo, mb);
            float al = (mn > -1e20f && mo > -1e20f) ? expf(mo - mn) : 0.0f, lb = 0.0f;
            #pragma unroll
            for (int c = 0; c < BN; ++c) {
                float p = (rs[c] > -1e20f && mn > -1e20f) ? expf(rs[c] - mn) : 0.0f;
                lb += p; sP[r * BN + c] = __float2bfloat16(p);
            }
            sAlpha[r] = al; sL[r] = sL[r] * al + lb; sM[r] = mn;
        }
        __syncthreads();
        const float a0 = sAlpha[gid], a1 = sAlpha[gid + 8];
        #pragma unroll
        for (int d = 0; d < DN8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; rO[d][2] *= a1; rO[d][3] *= a1; }
        gqa_load_kv<HEAD_DIM, BN>(sKV, v_pool, v_draft, ctx_idx, ctx_val, vps0, vps1, vds0, vds1, vds2, ci_s0, b, h, n_len, base, is_draft, ctx_i64, tid);
        __syncthreads();
        gqa_pv_mma<HEAD_DIM, BN>(sP, sKV, rO, warp, lane);
        __syncthreads();
    };
    for (int k0 = 0; k0 < k_ctx; k0 += BN) step_tile(min(BN, k_ctx - k0), false, k0);
    for (int d0 = 0; d0 < blk; d0 += BN) step_tile(min(BN, blk - d0), true, d0);

    auto store_row = [&](int r, int di, float v0, float v1) {
        const int mg = m0 + r;
        if (mg >= m_q) return;
        const float il = 1.0f / fmaxf(sL[r], 1e-12f);
        *reinterpret_cast<uint32_t*>(out_ptr + b * os0 + h * os1 + (mg / blk) * os2 + (mg % blk) * os3 + d_off + di) = pack_bf16x2(v0 * il, v1 * il);
    };
    #pragma unroll
    for (int d = 0; d < DN8; ++d) {
        store_row(gid, d * 8 + tid4 * 2, rO[d][0], rO[d][1]);
        store_row(gid + 8, d * 8 + tid4 * 2, rO[d][2], rO[d][3]);
    }
    if (tid < 16 && (m0 + tid) < m_q) {
        int mg = m0 + tid;
        lse_ptr[b * ls0 + h * ls1 + (mg / blk) * ls2 + (mg % blk) * ls3] = sM[tid] + logf(fmaxf(sL[tid], 1e-12f));
    }
}

template <int HEAD_DIM>
__global__ void __launch_bounds__(128, 1)
sm120_gather_gqa_bwd_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, const __nv_bfloat16* __restrict__ o_ptr,
    const __nv_bfloat16* __restrict__ do_ptr, const float* __restrict__ lse_ptr,
    const __nv_bfloat16* __restrict__ k_pool, const __nv_bfloat16* __restrict__ v_pool,
    const __nv_bfloat16* __restrict__ k_draft, const __nv_bfloat16* __restrict__ v_draft,
    const void* __restrict__ ctx_idx, const uint8_t* __restrict__ ctx_val,
    const float* __restrict__ far_bias, __nv_bfloat16* __restrict__ dq_ptr,
    float* __restrict__ dkd_f32, float* __restrict__ dvd_f32,
    float* __restrict__ dfb_ptr, float* __restrict__ dck_ptr, float* __restrict__ dcv_ptr,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3,
    int64_t os0, int64_t os1, int64_t os2, int64_t os3,
    int64_t dos0, int64_t dos1, int64_t dos2, int64_t dos3,
    int64_t dqs0, int64_t dqs1, int64_t dqs2, int64_t dqs3,
    int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3,
    int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2,
    int64_t dcks0, int64_t dcks1, int64_t dcvs0, int64_t dcvs1,
    int64_t ci_s0, int64_t fb_sb, int64_t fb_sh,
    float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk,
    int32_t k_ctx, int32_t k_base, int32_t k_far, int32_t mask_mode, int32_t sub_blk,
    int32_t fb_mode, int32_t ctx_i64, int32_t need_ctx_grad) {
    constexpr int BN = (HEAD_DIM >= 512) ? 16 : 32;
    constexpr int DPW = HEAD_DIM / 4, DN8 = DPW / 8, BNK16 = BN / 16;
    const int b = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), mt = static_cast<int>(blockIdx.z);
    const int m_q = G * blk, m0 = mt * 16;
    if (m0 >= m_q) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int d_off = warp * DPW, v_r = lane & 15, v_c8 = (lane >> 4) * 8;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sDO = sQ + 16 * HEAD_DIM;
    __nv_bfloat16* sKV = sDO + 16 * HEAD_DIM;
    float* sRed = reinterpret_cast<float*>(sKV + BN * HEAD_DIM);
    __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(sRed + 4 * 16 * BN);
    __nv_bfloat16* sDS = sP + 16 * BN;
    float* sDP = reinterpret_cast<float*>(sDS + 16 * BN);
    __shared__ float sLSE[16], sDelta[16];

    for (int idx = tid; idx < 16 * (HEAD_DIM >> 3); idx += 128) {
        const int r = idx / (HEAD_DIM >> 3), c8 = idx % (HEAD_DIM >> 3), mg = m0 + r;
        uint4 vq = make_uint4(0, 0, 0, 0), vdo = make_uint4(0, 0, 0, 0);
        if (mg < m_q) {
            int gi = mg / blk, bi = mg % blk;
            vq = *reinterpret_cast<const uint4*>(q_ptr + b * qs0 + h * qs1 + gi * qs2 + bi * qs3 + c8 * 8);
            vdo = *reinterpret_cast<const uint4*>(do_ptr + b * dos0 + h * dos1 + gi * dos2 + bi * dos3 + c8 * 8);
        }
        reinterpret_cast<uint4*>(sQ + r * HEAD_DIM)[c8] = vq;
        reinterpret_cast<uint4*>(sDO + r * HEAD_DIM)[c8] = vdo;
    }
    if (tid < 16) {
        int mg = m0 + tid;
        if (mg < m_q) {
            int gi = mg / blk, bi = mg % blk;
            sLSE[tid] = lse_ptr[b * ls0 + h * ls1 + gi * ls2 + bi * ls3];
            float dl = 0.0f;
            const __nv_bfloat16* orow = o_ptr + b * os0 + h * os1 + gi * os2 + bi * os3;
            const __nv_bfloat16* dorow = do_ptr + b * dos0 + h * dos1 + gi * dos2 + bi * dos3;
            for (int d = 0; d < HEAD_DIM; ++d) dl = fmaf(__bfloat162float(orow[d]), __bfloat162float(dorow[d]), dl);
            sDelta[tid] = dl;
        } else { sLSE[tid] = 0.0f; sDelta[tid] = 0.0f; }
    }
    __syncthreads();

    float rDQ[DN8][4] = {};
    auto step_bwd = [&](int n_len, bool is_draft, int base) {
        // 1) V -> dP = dO @ V^T
        gqa_load_kv<HEAD_DIM, BN>(sKV, v_pool, v_draft, ctx_idx, ctx_val, vps0, vps1, vds0, vds1, vds2, ci_s0, b, h, n_len, base, is_draft, ctx_i64, tid);
        __syncthreads();
        gqa_qk_mma<HEAD_DIM, BN>(sDO, sKV, sRed, warp, lane);
        __syncthreads();
        for (int idx = tid; idx < 16 * BN; idx += 128) sDP[idx] = sRed[idx] + sRed[16 * BN + idx] + sRed[32 * BN + idx] + sRed[48 * BN + idx];
        __syncthreads();

        // 2) K -> S = Q @ K^T (K stays resident in sKV for dQ!)
        gqa_load_kv<HEAD_DIM, BN>(sKV, k_pool, k_draft, ctx_idx, ctx_val, kps0, kps1, kds0, kds1, kds2, ci_s0, b, h, n_len, base, is_draft, ctx_i64, tid);
        __syncthreads();
        gqa_qk_mma<HEAD_DIM, BN>(sQ, sKV, sRed, warp, lane);
        __syncthreads();

        for (int idx = tid; idx < 16 * BN; idx += 128) {
            const int r = idx / BN, c = idx % BN, mg = m0 + r;
            bool ok = (mg < m_q) && (c < n_len);
            const int gi = ok ? (mg / blk) : 0, qs = ok ? (mg % blk) : 0;
            if (ok) ok = is_draft ? draft_ok(qs, base + c, mask_mode, sub_blk) : (ctx_val[static_cast<int64_t>(b) * ci_s0 + base + c] != 0);
            float p = 0.0f, ds = 0.0f;
            if (ok) {
                float sv = (sRed[idx] + sRed[16 * BN + idx] + sRed[32 * BN + idx] + sRed[48 * BN + idx]) * scale;
                if (!is_draft && fb_mode != 0 && far_bias != nullptr) {
                    int kn = base + c;
                    if (fb_mode == 1) sv += far_bias[b * fb_sb + (h * G + gi) * fb_sh + kn];
                    else if (fb_mode == 2 && kn >= k_base && (kn - k_base) < k_far) sv += far_bias[b * fb_sb + (kn - k_base)];
                }
                p = expf(sv - sLSE[r]);
                ds = p * (sDP[idx] - sDelta[r]);
                if (!is_draft && fb_mode != 0 && dfb_ptr != nullptr) {
                    int kn = base + c;
                    if (fb_mode == 1) atomicAdd(dfb_ptr + b * fb_sb + (h * G + gi) * fb_sh + kn, ds);
                    else if (fb_mode == 2 && kn >= k_base && (kn - k_base) < k_far) atomicAdd(dfb_ptr + b * fb_sb + (kn - k_base), ds);
                }
            }
            sP[idx] = __float2bfloat16(p);
            sDS[idx] = __float2bfloat16(ds * scale);
        }
        __syncthreads();

        // 3) dQ += (dS * scale) @ K
        gqa_pv_mma<HEAD_DIM, BN>(sDS, sKV, rDQ, warp, lane);

        // 4) dK = (dS * scale)^T @ Q and dV = P^T @ dO
        if (is_draft || need_ctx_grad) {
            #pragma unroll
            for (int kb = 0; kb < BNK16; ++kb) {
                float rDK[DN8][4] = {}, rDV[DN8][4] = {};
                auto pack_t = [&](const __nv_bfloat16* m, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
                    int r0 = kb * 16 + gid, r1 = r0 + 8, k0 = tid4 * 2, k2 = k0 + 8;
                    a0 = pack_bf16x2(__bfloat162float(m[k0 * BN + r0]), __bfloat162float(m[(k0 + 1) * BN + r0]));
                    a1 = pack_bf16x2(__bfloat162float(m[k0 * BN + r1]), __bfloat162float(m[(k0 + 1) * BN + r1]));
                    a2 = pack_bf16x2(__bfloat162float(m[k2 * BN + r0]), __bfloat162float(m[(k2 + 1) * BN + r0]));
                    a3 = pack_bf16x2(__bfloat162float(m[k2 * BN + r1]), __bfloat162float(m[(k2 + 1) * BN + r1]));
                };
                uint32_t dsa0, dsa1, dsa2, dsa3, pa0, pa1, pa2, pa3;
                pack_t(sDS, dsa0, dsa1, dsa2, dsa3);
                pack_t(sP, pa0, pa1, pa2, pa3);
                #pragma unroll
                for (int dp = 0; dp < DN8 / 2; ++dp) {
                    uint32_t q0, q1, q2, q3, do0, do1, do2, do3;
                    ldmatrix_x4_trans(q0, q1, q2, q3, sQ + v_r * HEAD_DIM + d_off + dp * 16 + v_c8);
                    ldmatrix_x4_trans(do0, do1, do2, do3, sDO + v_r * HEAD_DIM + d_off + dp * 16 + v_c8);
                    mma_bf16_m16n8k16(rDK[2 * dp][0], rDK[2 * dp][1], rDK[2 * dp][2], rDK[2 * dp][3], dsa0, dsa1, dsa2, dsa3, q0, q1);
                    mma_bf16_m16n8k16(rDK[2 * dp + 1][0], rDK[2 * dp + 1][1], rDK[2 * dp + 1][2], rDK[2 * dp + 1][3], dsa0, dsa1, dsa2, dsa3, q2, q3);
                    mma_bf16_m16n8k16(rDV[2 * dp][0], rDV[2 * dp][1], rDV[2 * dp][2], rDV[2 * dp][3], pa0, pa1, pa2, pa3, do0, do1);
                    mma_bf16_m16n8k16(rDV[2 * dp + 1][0], rDV[2 * dp + 1][1], rDV[2 * dp + 1][2], rDV[2 * dp + 1][3], pa0, pa1, pa2, pa3, do2, do3);
                }
                auto scatter = [&](int rl, int di, float k0, float k1, float v0, float v1) {
                    if (rl >= n_len) return;
                    if (is_draft) {
                        int64_t o = ((static_cast<int64_t>(b) * h_kv + h) * blk + (base + rl)) * HEAD_DIM + d_off + di;
                        atomicAdd(dkd_f32 + o, k0); atomicAdd(dkd_f32 + o + 1, k1);
                        atomicAdd(dvd_f32 + o, v0); atomicAdd(dvd_f32 + o + 1, v1);
                    } else if (dck_ptr && dcv_ptr) {
                        int64_t p = static_cast<int64_t>(b) * ci_s0 + base + rl;
                        if (ctx_val[p] != 0) {
                            int64_t sl = load_slot(ctx_idx, p, ctx_i64);
                            int64_t ok = sl * dcks0 + h * dcks1 + d_off + di, ov = sl * dcvs0 + h * dcvs1 + d_off + di;
                            atomicAdd(dck_ptr + ok, k0); atomicAdd(dck_ptr + ok + 1, k1);
                            atomicAdd(dcv_ptr + ov, v0); atomicAdd(dcv_ptr + ov + 1, v1);
                        }
                    }
                };
                #pragma unroll
                for (int d = 0; d < DN8; ++d) {
                    scatter(kb * 16 + gid, d * 8 + tid4 * 2, rDK[d][0], rDK[d][1], rDV[d][0], rDV[d][1]);
                    scatter(kb * 16 + gid + 8, d * 8 + tid4 * 2, rDK[d][2], rDK[d][3], rDV[d][2], rDV[d][3]);
                }
            }
        }
        __syncthreads();
    };
    for (int k0 = 0; k0 < k_ctx; k0 += BN) step_bwd(min(BN, k_ctx - k0), false, k0);
    for (int d0 = 0; d0 < blk; d0 += BN) step_bwd(min(BN, blk - d0), true, d0);

    auto store_dq = [&](int r, int di, float v0, float v1) {
        const int mg = m0 + r;
        if (mg >= m_q) return;
        *reinterpret_cast<uint32_t*>(dq_ptr + b * dqs0 + h * dqs1 + (mg / blk) * dqs2 + (mg % blk) * dqs3 + d_off + di) = pack_bf16x2(v0, v1);
    };
    #pragma unroll
    for (int d = 0; d < DN8; ++d) {
        store_dq(gid, d * 8 + tid4 * 2, rDQ[d][0], rDQ[d][1]);
        store_dq(gid + 8, d * 8 + tid4 * 2, rDQ[d][2], rDQ[d][3]);
    }
}

__global__ void sm120_cast_draft_kv_grad_kernel(
    const float* __restrict__ dkd_f, const float* __restrict__ dvd_f,
    __nv_bfloat16* __restrict__ dkd, __nv_bfloat16* __restrict__ dvd,
    int64_t dkds0, int64_t dkds1, int64_t dkds2, int64_t dvds0, int64_t dvds1, int64_t dvds2,
    int32_t nb, int32_t h_kv, int32_t blk, int32_t D) {
    const int64_t tot = static_cast<int64_t>(nb) * h_kv * blk * D;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int32_t d = static_cast<int32_t>(i % D), bi = static_cast<int32_t>((i / D) % blk);
        int64_t t = i / (static_cast<int64_t>(D) * blk);
        int32_t h = static_cast<int32_t>(t % h_kv), b = static_cast<int32_t>(t / h_kv);
        dkd[b * dkds0 + h * dkds1 + bi * dkds2 + d] = __float2bfloat16(dkd_f[i]);
        dvd[b * dvds0 + h * dvds1 + bi * dvds2 + d] = __float2bfloat16(dvd_f[i]);
    }
}

// ============================================================================
// CONTRACT 3: ChunkedOnlineLSEContract (Zero-[N,V] HBM Streaming LM-Head CE)
//             Strictly BF16 MMA + FP32 Online LSE (zero non-library FP16)
// ============================================================================

inline int choose_lm_v_chunk(int32_t N, int32_t D, int32_t V) {
    int vc = (N > 1024) ? 1024 : ((N > 512) ? 2048 : ((N > 256) ? 4096 : 8192));
    if (D > 0) vc = min(vc, max(64, ((64 * 1024 * 1024) / (2 * D) / 64) * 64));
    if (vc > V) vc = align_up_i32(V, 64);
    return max(64, vc);
}

__global__ void __launch_bounds__(128, 2)
sm120_lm_chunk_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ H, const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ w_chunk, float* __restrict__ tile_m, float* __restrict__ tile_l,
    int32_t N, int32_t D, int32_t V, int32_t v0, int32_t v_len, int32_t v_chunk, int32_t num_bn, float softcap) {
    const int bm = static_cast<int>(blockIdx.x), bn = static_cast<int>(blockIdx.y);
    const int m0 = bm * 64, n0 = bn * 64;
    if (m0 >= N || n0 >= v_len) return;

    __shared__ __align__(128) uint4 sA[64 * 4];
    __shared__ __align__(128) uint4 sB[64 * 4];
    __shared__ float sRowM[64][2], sRowL[64][2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;

    float acc[2][4][4] = {};
    for (int k0 = 0; k0 < D; k0 += 32) {
        load_bf16_64x32_smem<false>(sA, H, N, D, D, m0, k0, tid);
        load_bf16_64x32_smem<false>(sB, W + static_cast<int64_t>(v0) * D, V - v0, D, D, n0, k0, tid);
        cp_async_commit(); cp_async_wait<0>(); __syncthreads();
        mma_64x64x32_bf16(sA, sB, acc, wm, wn, lane);
        __syncthreads();
    }

    const bool use_sc = (softcap > 0.0f);
    const float inv_sc = use_sc ? (1.0f / softcap) : 0.0f;
    float s2[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0l = wm * 32 + mi * 16 + gid, r1l = r0l + 8;
        float rm0 = kNegInf, rm1 = kNegInf;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c0 = n0 + wn * 32 + nj * 8 + tid4 * 2;
            const bool ok0 = (c0 < v_len), ok1 = (c0 + 1 < v_len);
            auto cap = [&](float& u, float& sc2, bool ok) {
                if (!ok) { u = kNegInf; sc2 = 0.0f; return; }
                if (use_sc) { float t = tanhf(u * inv_sc); u = softcap * t; sc2 = fmaf(-t, t, 1.0f); }
                else sc2 = 1.0f;
            };
            cap(acc[mi][nj][0], s2[mi][nj][0], ok0); cap(acc[mi][nj][1], s2[mi][nj][1], ok1);
            cap(acc[mi][nj][2], s2[mi][nj][2], ok0); cap(acc[mi][nj][3], s2[mi][nj][3], ok1);
            rm0 = fmaxf(rm0, fmaxf(acc[mi][nj][0], acc[mi][nj][1]));
            rm1 = fmaxf(rm1, fmaxf(acc[mi][nj][2], acc[mi][nj][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
        if (tid4 == 0) { sRowM[r0l][wn] = rm0; sRowM[r1l][wn] = rm1; }
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0l = wm * 32 + mi * 16 + gid, r1l = r0l + 8, r0g = m0 + r0l, r1g = m0 + r1l;
        const float tm0 = fmaxf(sRowM[r0l][0], sRowM[r0l][1]), tm1 = fmaxf(sRowM[r1l][0], sRowM[r1l][1]);
        float rl0 = 0.0f, rl1 = 0.0f;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c0 = n0 + wn * 32 + nj * 8 + tid4 * 2;
            float p00 = (acc[mi][nj][0] > -1e20f) ? expf(acc[mi][nj][0] - tm0) : 0.0f;
            float p01 = (acc[mi][nj][1] > -1e20f) ? expf(acc[mi][nj][1] - tm0) : 0.0f;
            float p10 = (acc[mi][nj][2] > -1e20f) ? expf(acc[mi][nj][2] - tm1) : 0.0f;
            float p11 = (acc[mi][nj][3] > -1e20f) ? expf(acc[mi][nj][3] - tm1) : 0.0f;
            rl0 += p00 + p01; rl1 += p10 + p11;
            if (r0g < N && c0 + 1 < v_chunk)
                *reinterpret_cast<uint32_t*>(w_chunk + static_cast<int64_t>(r0g) * v_chunk + c0) = pack_bf16x2(p00 * s2[mi][nj][0], p01 * s2[mi][nj][1]);
            if (r1g < N && c0 + 1 < v_chunk)
                *reinterpret_cast<uint32_t*>(w_chunk + static_cast<int64_t>(r1g) * v_chunk + c0) = pack_bf16x2(p10 * s2[mi][nj][2], p11 * s2[mi][nj][3]);
        }
        rl0 += __shfl_xor_sync(0xffffffff, rl0, 1); rl0 += __shfl_xor_sync(0xffffffff, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffff, rl1, 1); rl1 += __shfl_xor_sync(0xffffffff, rl1, 2);
        if (tid4 == 0) { sRowL[r0l][wn] = rl0; sRowL[r1l][wn] = rl1; }
    }
    __syncthreads();
    if (wn == 0 && tid4 == 0) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0l = wm * 32 + mi * 16 + gid, r1l = r0l + 8;
            if (m0 + r0l < N) {
                tile_m[static_cast<int64_t>(m0 + r0l) * num_bn + bn] = fmaxf(sRowM[r0l][0], sRowM[r0l][1]);
                tile_l[static_cast<int64_t>(m0 + r0l) * num_bn + bn] = sRowL[r0l][0] + sRowL[r0l][1];
            }
            if (m0 + r1l < N) {
                tile_m[static_cast<int64_t>(m0 + r1l) * num_bn + bn] = fmaxf(sRowM[r1l][0], sRowM[r1l][1]);
                tile_l[static_cast<int64_t>(m0 + r1l) * num_bn + bn] = sRowL[r1l][0] + sRowL[r1l][1];
            }
        }
    }
}

__global__ void sm120_lm_chunk_lse_merge_kernel(
    const float* __restrict__ tm, const float* __restrict__ tl,
    float* __restrict__ acc_m, float* __restrict__ acc_l, float* __restrict__ beta_p,
    __nv_bfloat16* __restrict__ w_chunk, float* __restrict__ dh_acc,
    int32_t N, int32_t D, int32_t v_len, int32_t v_chunk, int32_t num_bn, int32_t is_first) {
    const int r = static_cast<int>(blockIdx.x), tid = threadIdx.x;
    if (r >= N) return;
    const float* tmr = tm + static_cast<int64_t>(r) * num_bn;
    const float* tlr = tl + static_cast<int64_t>(r) * num_bn;
    __shared__ float sm[8], s_alpha;

    float mc = kNegInf;
    for (int b = tid; b < num_bn; b += blockDim.x) mc = fmaxf(mc, tmr[b]);
    mc = warp_max(mc);
    if ((tid & 31) == 0) sm[tid >> 5] = mc;
    __syncthreads();
    if (tid == 0) { float g = kNegInf; for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]); sm[0] = g; }
    __syncthreads();
    mc = sm[0];

    float lc = 0.0f;
    for (int b = tid; b < num_bn; b += blockDim.x) lc += tlr[b] * expf(tmr[b] - mc);
    lc = warp_sum(lc);
    if ((tid & 31) == 0) sm[tid >> 5] = lc;
    __syncthreads();
    if (tid == 0) {
        float sl = 0.0f; for (int w = 0; w < 8; ++w) sl += sm[w];
        if (is_first) { acc_m[r] = mc; acc_l[r] = sl; beta_p[r] = 1.0f; s_alpha = 0.0f; }
        else {
            float mo = acc_m[r], mn = fmaxf(mo, mc), al = expf(mo - mn), bt = expf(mc - mn);
            acc_m[r] = mn; acc_l[r] = acc_l[r] * al + sl * bt; beta_p[r] = bt; s_alpha = al;
        }
    }
    __syncthreads();
    __nv_bfloat16* wr = w_chunk + static_cast<int64_t>(r) * v_chunk;
    for (int c = tid; c < v_len; c += blockDim.x) wr[c] = __float2bfloat16(__bfloat162float(wr[c]) * expf(tmr[c >> 6] - mc));
    float* dhr = dh_acc + static_cast<int64_t>(r) * D;
    const float al = s_alpha;
    for (int d = tid; d < D; d += blockDim.x) dhr[d] = is_first ? 0.0f : (dhr[d] * al);
}

__global__ void __launch_bounds__(128, 2)
sm120_lm_chunk_bwd_dh_bf16_kernel(
    const __nv_bfloat16* __restrict__ w_chunk, const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ beta_p, float* __restrict__ dh_acc,
    int32_t N, int32_t D, int32_t V, int32_t v0, int32_t v_len, int32_t v_chunk, int32_t split_k) {
    const int m0 = static_cast<int>(blockIdx.x) * 64, d0 = static_cast<int>(blockIdx.y) * 64, sk = static_cast<int>(blockIdx.z);
    if (m0 >= N || d0 >= D) return;
    const int nk = (v_len + 31) / 32, kps = (nk + split_k - 1) / split_k;
    const int k_beg = sk * kps * 32, k_end = min(v_len, (sk + 1) * kps * 32);
    if (k_beg >= k_end) return;

    __shared__ __align__(128) uint4 sA[64 * 4];
    __shared__ __align__(128) uint4 sB[32 * 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int wm = warp >> 1, wn = warp & 1, a_r = lane & 15, a_c = lane >> 4;
    const bool fast_w = ((D & 7) == 0);

    float acc[2][4][4] = {};
    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        load_bf16_64x32_smem<false>(sA, w_chunk, N, v_len, v_chunk, m0, k0, tid);
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int r = idx >> 3, c16 = idx & 7, kg = k0 + r, dg = d0 + c16 * 8;
            uint4* db = &sB[r * 8 + (c16 ^ (r & 7))];
            if (fast_w && kg < v_len && v0 + kg < V && dg + 7 < D) cp_async_16B(db, W + static_cast<int64_t>(v0 + kg) * D + dg);
            else {
                __nv_bfloat16 t[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) t[u] = (kg < v_len && v0 + kg < V && dg + u < D) ? W[static_cast<int64_t>(v0 + kg) * D + dg + u] : __float2bfloat16(0.0f);
                *db = *reinterpret_cast<const uint4*>(t);
            }
        }
        cp_async_commit(); cp_async_wait<0>(); __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm * 32 + mi * 16 + a_r;
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &sA[r * 4 + ((kt * 2 + a_c) ^ (r & 3))]);
            }
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                int r = kt * 16 + a_r, c = wn * 4 + np * 2 + a_c;
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, &sB[r * 8 + (c ^ (r & 7))]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_bf16_m16n8k16(acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);
                    mma_bf16_m16n8k16(acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);
                }
            }
        }
        __syncthreads();
    }
    auto add_o = [&](int r, int c, float v) {
        if (r >= N || c >= D) return;
        float val = beta_p[r] * v;
        if (split_k > 1) atomicAdd(dh_acc + static_cast<int64_t>(r) * D + c, val);
        else dh_acc[static_cast<int64_t>(r) * D + c] += val;
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm * 32 + mi * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int c0 = d0 + wn * 32 + nj * 8 + tid4 * 2;
            add_o(r0, c0, acc[mi][nj][0]); add_o(r0, c0 + 1, acc[mi][nj][1]);
            add_o(r1, c0, acc[mi][nj][2]); add_o(r1, c0 + 1, acc[mi][nj][3]);
        }
    }
}

__global__ void sm120_lm_topk_epilogue_kernel(
    const __nv_bfloat16* __restrict__ H, const __nv_bfloat16* __restrict__ W,
    const void* __restrict__ tids_p, const float* __restrict__ tp_p, const float* __restrict__ rw_p,
    const float* __restrict__ acc_m, const float* __restrict__ acc_l, const float* __restrict__ dh_acc,
    float* __restrict__ tok_ce, __nv_bfloat16* __restrict__ d_hidden, float* __restrict__ lse_out,
    int32_t N, int32_t D, int32_t V, int32_t K, float softcap, int32_t tids_i64) {
    const int r = static_cast<int>(blockIdx.x), tid = threadIdx.x;
    if (r >= N) return;
    const float rw = rw_p[r], lse = acc_m[r] + logf(fmaxf(acc_l[r], 1e-12f));
    if (tid == 0 && lse_out) lse_out[r] = lse;
    const bool use_sc = (softcap > 0.0f);
    const float inv_sc = use_sc ? (1.0f / softcap) : 0.0f, inv_l = 1.0f / fmaxf(acc_l[r], 1e-12f);

    const __nv_bfloat16* hr = H + static_cast<int64_t>(r) * D;
    const float* tpr = tp_p + static_cast<int64_t>(r) * K;
    const float* dhr = dh_acc + static_cast<int64_t>(r) * D;
    __nv_bfloat16* out_r = d_hidden + static_cast<int64_t>(r) * D;

    __shared__ float sm[8], s_sw[256], s_bulk;
    __shared__ int64_t s_ids[256];
    float ce_acc = 0.0f, tmass = 0.0f;
    const int k_cap = min(K, 256);
    for (int j = 0; j < k_cap; ++j) {
        int64_t id_j = load_slot(tids_p, static_cast<int64_t>(r) * K + j, tids_i64);
        float dot = 0.0f;
        if (id_j >= 0 && id_j < V) {
            const __nv_bfloat16* wr = W + id_j * D;
            for (int d = tid; d < D; d += blockDim.x) dot = fmaf(__bfloat162float(hr[d]), __bfloat162float(wr[d]), dot);
        }
        dot = warp_sum(dot);
        if ((tid & 31) == 0) sm[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) {
            float u = 0.0f; for (int w = 0; w < 8; ++w) u += sm[w];
            float tp = tpr[j]; tmass += tp;
            if (id_j >= 0 && id_j < V) {
                float z = u, s2 = 1.0f;
                if (use_sc) { float t = tanhf(u * inv_sc); z = softcap * t; s2 = fmaf(-t, t, 1.0f); }
                ce_acc += tp * (lse - z); s_ids[j] = id_j; s_sw[j] = rw * tp * s2;
            } else { s_ids[j] = -1; s_sw[j] = 0.0f; }
        }
        __syncthreads();
    }
    if (tid == 0) { tok_ce[r] = rw * ce_acc; s_bulk = rw * tmass * inv_l; }
    __syncthreads();
    const float bsc = s_bulk;
    for (int d = tid; d < D; d += blockDim.x) {
        float g = bsc * dhr[d];
        for (int j = 0; j < k_cap; ++j) if (s_ids[j] >= 0) g = fmaf(-s_sw[j], __bfloat162float(W[s_ids[j] * D + d]), g);
        out_r[d] = __float2bfloat16(g);
    }
}

// ============================================================================
// CONTRACT 4: StateUpdateContract (Single-Launch Vectorized AdamW & Polyak EMA)
// ============================================================================

__global__ void sm120_grad_norm_sq_flat_bf16_kernel(
    const __nv_bfloat16* __restrict__ g, float* __restrict__ out_sq, int64_t numel) {
    float acc = 0.0f;
    const int64_t n8 = numel >> 3;
    const uint4* gv = reinterpret_cast<const uint4*>(g);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 v = gv[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(b[q]); acc = fmaf(f.x, f.x, fmaf(f.y, f.y, acc)); }
    }
    if (blockIdx.x == 0) for (int64_t i = (n8 << 3) + threadIdx.x; i < numel; i += blockDim.x) { float x = __bfloat162float(g[i]); acc = fmaf(x, x, acc); }
    block_sum_atomic(acc, out_sq);
}

__global__ void sm120_grad_norm_sq_multi_bf16_kernel(
    const uint64_t* __restrict__ g_ptrs, const int64_t* __restrict__ numels,
    const int32_t* __restrict__ b2t, const int64_t* __restrict__ boff,
    const uint8_t* __restrict__ is_fp32, float* __restrict__ out_sq, int32_t num_blocks) {
    float acc = 0.0f;
    for (int blk = static_cast<int>(blockIdx.x); blk < num_blocks; blk += static_cast<int>(gridDim.x)) {
        const int t = b2t[blk];
        const uint64_t gp = g_ptrs[t];
        if (!gp) continue;
        const int64_t s = boff[blk], e = min(numels[t], s + kAdamWBlockElems);
        if (is_fp32[t]) {
            const float* g = reinterpret_cast<const float*>(gp);
            for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x) acc = fmaf(g[i], g[i], acc);
        } else {
            const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(gp);
            for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x) { float x = __bfloat162float(g[i]); acc = fmaf(x, x, acc); }
        }
    }
    block_sum_atomic(acc, out_sq);
}

template <bool MOM_BF16, bool ZERO_G>
__device__ __forceinline__ void adamw_elem_bf16(
    __nv_bfloat16* p, __nv_bfloat16* g, void* mp, void* vp, int64_t i,
    float clip, float decay, float lr, float b1, float b2, float omb1, float omb2,
    float eps, float bc1, float bc2) {
    float pv = __bfloat162float(p[i]), gv = __bfloat162float(g[i]) * clip;
    float m = MOM_BF16 ? __bfloat162float(reinterpret_cast<__nv_bfloat16*>(mp)[i]) : reinterpret_cast<float*>(mp)[i];
    float v = MOM_BF16 ? __bfloat162float(reinterpret_cast<__nv_bfloat16*>(vp)[i]) : reinterpret_cast<float*>(vp)[i];
    m = fmaf(b1, m, omb1 * gv); v = fmaf(b2, v, omb2 * gv * gv);
    p[i] = __float2bfloat16(fmaf(-lr, (m * bc1) / (sqrtf(v * bc2) + eps), pv * decay));
    if constexpr (MOM_BF16) { reinterpret_cast<__nv_bfloat16*>(mp)[i] = __float2bfloat16(m); reinterpret_cast<__nv_bfloat16*>(vp)[i] = __float2bfloat16(v); }
    else { reinterpret_cast<float*>(mp)[i] = m; reinterpret_cast<float*>(vp)[i] = v; }
    if constexpr (ZERO_G) g[i] = __float2bfloat16(0.0f);
}

template <bool MOM_BF16, bool ZERO_G>
__global__ void sm120_fused_adamw_flat_bf16_kernel(
    __nv_bfloat16* __restrict__ param, __nv_bfloat16* __restrict__ grad,
    void* __restrict__ mp, void* __restrict__ vp, const float* __restrict__ gnsq,
    float max_gn, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, int64_t numel) {
    const float clip = compute_clip_scale(gnsq, max_gn), decay = 1.0f - lr * wd, omb1 = 1.0f - b1, omb2 = 1.0f - b2;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        adamw_elem_bf16<MOM_BF16, ZERO_G>(param, grad, mp, vp, i, clip, decay, lr, b1, b2, omb1, omb2, eps, bc1, bc2);
}

template <bool MOM_BF16, bool ZERO_G>
__global__ void sm120_fused_adamw_multi_bf16_kernel(
    const uint64_t* __restrict__ p_ptrs, const uint64_t* __restrict__ g_ptrs,
    const uint64_t* __restrict__ m_ptrs, const uint64_t* __restrict__ v_ptrs,
    const int64_t* __restrict__ numels, const int32_t* __restrict__ b2t,
    const int64_t* __restrict__ boff, const uint8_t* __restrict__ is_fp32,
    const float* __restrict__ gnsq, float max_gn, float lr, float b1, float b2,
    float eps, float wd, float bc1, float bc2, int32_t num_blocks) {
    const float clip = compute_clip_scale(gnsq, max_gn), decay = 1.0f - lr * wd, omb1 = 1.0f - b1, omb2 = 1.0f - b2;
    for (int blk = static_cast<int>(blockIdx.x); blk < num_blocks; blk += static_cast<int>(gridDim.x)) {
        const int t = b2t[blk];
        const uint64_t gp = g_ptrs[t];
        if (!gp) continue;
        const int64_t s = boff[blk], e = min(numels[t], s + kAdamWBlockElems);
        if (is_fp32[t]) {
            float *p = reinterpret_cast<float*>(p_ptrs[t]), *g = reinterpret_cast<float*>(gp);
            float *m = reinterpret_cast<float*>(m_ptrs[t]), *v = reinterpret_cast<float*>(v_ptrs[t]);
            for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x) {
                float gv = g[i] * clip, mv = fmaf(b1, m[i], omb1 * gv), vv = fmaf(b2, v[i], omb2 * gv * gv);
                p[i] = fmaf(-lr, (mv * bc1) / (sqrtf(vv * bc2) + eps), p[i] * decay);
                m[i] = mv; v[i] = vv;
                if constexpr (ZERO_G) g[i] = 0.0f;
            }
        } else {
            for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x)
                adamw_elem_bf16<MOM_BF16, ZERO_G>(reinterpret_cast<__nv_bfloat16*>(p_ptrs[t]),
                    reinterpret_cast<__nv_bfloat16*>(gp), reinterpret_cast<void*>(m_ptrs[t]),
                    reinterpret_cast<void*>(v_ptrs[t]), i, clip, decay, lr, b1, b2, omb1, omb2, eps, bc1, bc2);
        }
    }
}

__global__ void sm120_polyak_ema_multi_bf16_kernel(
    const uint64_t* __restrict__ sh_ptrs, const uint64_t* __restrict__ sr_ptrs,
    const int64_t* __restrict__ numels, const int32_t* __restrict__ b2t,
    const int64_t* __restrict__ boff, float decay, int32_t num_blocks) {
    const float om = 1.0f - decay;
    for (int blk = static_cast<int>(blockIdx.x); blk < num_blocks; blk += static_cast<int>(gridDim.x)) {
        const int t = b2t[blk];
        __nv_bfloat16* sh = reinterpret_cast<__nv_bfloat16*>(sh_ptrs[t]);
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(sr_ptrs[t]);
        const int64_t s = boff[blk], e = min(numels[t], s + kAdamWBlockElems);
        for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x)
            sh[i] = __float2bfloat16(fmaf(decay, __bfloat162float(sh[i]), om * __bfloat162float(sr[i])));
    }
}

}  // namespace

// ============================================================================
// C ABI Entrypoints (dlopen / ctypes from sm120_einsum_backend.py)
// ============================================================================

extern "C" {

int64_t sm120_muon_ns_scratch_bytes(int32_t rows, int32_t cols) {
    if (rows <= 0 || cols <= 0) return kAlignBytes;
    const int32_t Mp = align_up_i32((rows < cols) ? rows : cols, kPadMultiple);
    const int32_t Np = align_up_i32((rows < cols) ? cols : rows, kPadMultiple);
    return 2 * align_up_i64(static_cast<int64_t>(Mp) * Np * 2, kAlignBytes)
         + 2 * align_up_i64(static_cast<int64_t>(Mp) * Mp * 2, kAlignBytes)
         + align_up_i64(static_cast<int64_t>(Mp) * Np, kAlignBytes)
         + align_up_i64(static_cast<int64_t>(Mp) * Mp, kAlignBytes) + kAlignBytes;
}

int64_t sm120_lm_head_topk_ce_bwd_scratch_bytes(int32_t N, int32_t D, int32_t V) {
    if (N <= 0 || D <= 0 || V <= 0) return kAlignBytes;
    const int vc = choose_lm_v_chunk(N, D, V), nbn = (vc + 63) / 64;
    return align_up_i64(static_cast<int64_t>(N) * vc * 2, kAlignBytes)
         + align_up_i64(static_cast<int64_t>(N) * D * 4, kAlignBytes)
         + 2 * align_up_i64(static_cast<int64_t>(N) * nbn * 4, kAlignBytes)
         + align_up_i64(static_cast<int64_t>(N) * 3 * 4, kAlignBytes);
}

int64_t sm120_draft_gather_gqa_bwd_scratch_bytes(int32_t nb, int32_t h_kv, int32_t blk, int32_t D) {
    return 2 * align_up_i64(static_cast<int64_t>(nb) * h_kv * blk * D * 4, kAlignBytes) + kAlignBytes;
}

int sm120_einsum_gemm_bf16(
    const void* A, const void* B, const void* C, void* O,
    int32_t batch, int32_t M, int32_t N, int32_t K,
    int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int64_t ba, int64_t bb, int64_t bc, int64_t bo,
    int32_t ta, int32_t tb, int32_t sym, float alpha, float beta, float softcap, int32_t act, void* stream_ptr) {
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return 0;
    dim3 grid((N + 63) / 64, (M + 63) / 64, batch);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool hc = (C != nullptr && beta != 0.0f);
    #define LEG(TA, TB, SYM, HC) sm120_einsum_gemm_bf16_kernel<TA, TB, SYM, HC><<<grid, 128, 0, st>>>( \
        (const __nv_bfloat16*)A, (const __nv_bfloat16*)B, (const __nv_bfloat16*)C, (__nv_bfloat16*)O, \
        M, N, K, lda, ldb, ldc, ldo, ba, bb, bc, bo, alpha, beta, softcap, act)
    #define DHC(TA, TB, SYM) do { if (hc) { LEG(TA, TB, SYM, true); } else { LEG(TA, TB, SYM, false); } } while (0)
    #define DSYM(TA, TB) do { if (sym) { DHC(TA, TB, true); } else { DHC(TA, TB, false); } } while (0)
    if (!ta && !tb) { DSYM(false, false); } else if (!ta && tb) { DSYM(false, true); }
    else if (ta && !tb) { DSYM(true, false); } else { DSYM(true, true); }
    #undef DSYM
    #undef DHC
    #undef LEG
    return static_cast<int>(cudaGetLastError());
}

int sm120_einsum_gemm_fp8_e4m3(
    const void* A, const void* B, const void* sa, const void* sb, const void* C, void* O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int32_t sym, float alpha, float beta, void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    dim3 grid((N + 63) / 64, (M + 63) / 64, 1);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool hc = (C != nullptr && beta != 0.0f);
    if (sym && hc) sm120_einsum_gemm_fp8_kernel<true, true><<<grid, 128, 0, st>>>((const uint8_t*)A, (const uint8_t*)B, (const float*)sa, (const float*)sb, (const __nv_bfloat16*)C, (__nv_bfloat16*)O, M, N, K, lda, ldb, ldc, ldo, alpha, beta);
    else if (sym) sm120_einsum_gemm_fp8_kernel<true, false><<<grid, 128, 0, st>>>((const uint8_t*)A, (const uint8_t*)B, (const float*)sa, (const float*)sb, nullptr, (__nv_bfloat16*)O, M, N, K, lda, ldb, ldc, ldo, alpha, beta);
    else if (hc) sm120_einsum_gemm_fp8_kernel<false, true><<<grid, 128, 0, st>>>((const uint8_t*)A, (const uint8_t*)B, (const float*)sa, (const float*)sb, (const __nv_bfloat16*)C, (__nv_bfloat16*)O, M, N, K, lda, ldb, ldc, ldo, alpha, beta);
    else sm120_einsum_gemm_fp8_kernel<false, false><<<grid, 128, 0, st>>>((const uint8_t*)A, (const uint8_t*)B, (const float*)sa, (const float*)sb, nullptr, (__nv_bfloat16*)O, M, N, K, lda, ldb, ldc, ldo, alpha, beta);
    return static_cast<int>(cudaGetLastError());
}

static int launch_ns_core(
    void* dst_ptr, void* grad_ptr, void* buf_ptr, const void* gnsq,
    void* scratch_ptr, int64_t scratch_bytes, int32_t rows, int32_t cols,
    int32_t steps, const void* coeffs_abc, float lr, float momentum, float wd,
    float rms_scale, float max_gn, float eps, int32_t nesterov, int32_t zero_g,
    int32_t use_fp8, bool is_update, void* stream_ptr) {
    if (rows <= 0 || cols <= 0) return 0;
    if (steps <= 0 || steps > kMaxNSSteps || !dst_ptr || !grad_ptr || (is_update && !buf_ptr) ||
        !scratch_ptr || scratch_bytes < sm120_muon_ns_scratch_bytes(rows, cols))
        return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int32_t tr = (rows > cols) ? 1 : 0, M = tr ? cols : rows, N = tr ? rows : cols;
    const int32_t Mp = align_up_i32(M, kPadMultiple), Np = align_up_i32(N, kPadMultiple);
    const NSScratchLayout sc = bind_ns_scratch(scratch_ptr, Mp, Np);
    cudaMemsetAsync(sc.norm_sq, 0, sizeof(float), st);
    const int64_t tot = static_cast<int64_t>(rows) * cols;
    int blks = static_cast<int>(std::min<int64_t>(512, (tot + 255) / 256));
    int pblks = static_cast<int>(std::min<int64_t>(512, (static_cast<int64_t>(M) * Np + 255) / 256));
    if (!is_update) {
        sm120_ns_prep_norm_kernel<0><<<blks, 256, 0, st>>>((const __nv_bfloat16*)grad_ptr, nullptr, nullptr, sc.norm_sq, 0.0f, 0.0f, tot);
        sm120_ns_pack_x0_kernel<0><<<pblks, 256, 0, st>>>((const __nv_bfloat16*)grad_ptr, nullptr, sc.norm_sq, nullptr, sc.x0, 0.0f, 0.0f, eps, M, N, Np, tr);
    } else if (nesterov) {
        sm120_ns_prep_norm_kernel<2><<<blks, 256, 0, st>>>((const __nv_bfloat16*)grad_ptr, (__nv_bfloat16*)buf_ptr, (const float*)gnsq, sc.norm_sq, momentum, max_gn, tot);
        sm120_ns_pack_x0_kernel<2><<<pblks, 256, 0, st>>>((const __nv_bfloat16*)grad_ptr, (const __nv_bfloat16*)buf_ptr, sc.norm_sq, (const float*)gnsq, sc.x0, momentum, max_gn, eps, M, N, Np, tr);
    } else {
        sm120_ns_prep_norm_kernel<1><<<blks, 256, 0, st>>>((const __nv_bfloat16*)grad_ptr, (__nv_bfloat16*)buf_ptr, (const float*)gnsq, sc.norm_sq, momentum, max_gn, tot);
        sm120_ns_pack_x0_kernel<1><<<pblks, 256, 0, st>>>((const __nv_bfloat16*)grad_ptr, (const __nv_bfloat16*)buf_ptr, sc.norm_sq, (const float*)gnsq, sc.x0, momentum, max_gn, eps, M, N, Np, tr);
    }
    float coeffs[kMaxNSSteps][3];
    resolve_ns_coeffs(steps, reinterpret_cast<const float*>(coeffs_abc), coeffs);
    __nv_bfloat16* x_fin = nullptr;
    cudaError_t err = run_polar_iters(sc, M, N, Mp, Np, steps, coeffs, use_fp8, st, &x_fin);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (!is_update) {
        sm120_ns_finish_kernel<false, false><<<blks, 256, 0, st>>>((__nv_bfloat16*)dst_ptr, nullptr, x_fin, 1.0f, 1.0f, M, N, Np, tr);
    } else {
        const float eff_rms = (rms_scale > 0.0f) ? rms_scale : (sqrtf(fmaxf(1.0f, static_cast<float>(rows) / static_cast<float>(cols))) * 0.2f);
        const float decay = 1.0f - lr * wd, step_sc = lr * eff_rms;
        if (zero_g) sm120_ns_finish_kernel<true, true><<<blks, 256, 0, st>>>((__nv_bfloat16*)dst_ptr, (__nv_bfloat16*)grad_ptr, x_fin, decay, step_sc, M, N, Np, tr);
        else sm120_ns_finish_kernel<true, false><<<blks, 256, 0, st>>>((__nv_bfloat16*)dst_ptr, (__nv_bfloat16*)grad_ptr, x_fin, decay, step_sc, M, N, Np, tr);
    }
    return static_cast<int>(cudaGetLastError());
}

int sm120_polar_express_bf16(
    const void* g_ptr, void* out_ptr, void* scratch_ptr, int64_t scratch_bytes,
    int32_t rows, int32_t cols, int32_t steps, const void* coeffs_abc,
    float eps, int32_t use_fp8, void* stream_ptr) {
    return launch_ns_core(out_ptr, const_cast<void*>(g_ptr), nullptr, nullptr, scratch_ptr, scratch_bytes,
                          rows, cols, steps, coeffs_abc, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, eps, 0, 0, use_fp8, false, stream_ptr);
}

int sm120_fused_muon_ns_step_bf16(
    void* param_ptr, void* grad_ptr, void* buf_ptr, const void* global_gnsq,
    void* scratch_ptr, int64_t scratch_bytes, int32_t rows, int32_t cols,
    int32_t steps, const void* coeffs_abc, float lr, float momentum, float weight_decay,
    float rms_scale, float max_grad_norm, float eps, int32_t nesterov,
    int32_t zero_grad_after, int32_t use_fp8, void* stream_ptr) {
    return launch_ns_core(param_ptr, grad_ptr, buf_ptr, global_gnsq, scratch_ptr, scratch_bytes,
                          rows, cols, steps, coeffs_abc, lr, momentum, weight_decay, rms_scale,
                          max_grad_norm, eps, nesterov, zero_grad_after, use_fp8, true, stream_ptr);
}

int sm120_fused_muon_ns_batched_bf16(
    const uint64_t* p_host, const uint64_t* g_host, const uint64_t* b_host,
    const int32_t* rows_host, const int32_t* cols_host, int32_t num_tensors,
    const void* gnsq, void* scratch_ptr, int64_t scratch_bytes,
    int32_t steps, const void* coeffs_abc, float lr, float momentum, float wd,
    float rms_scale, float max_gn, float eps, int32_t nesterov, int32_t zero_g, int32_t use_fp8, void* stream_ptr) {
    for (int32_t i = 0; i < num_tensors; ++i) {
        if (!g_host[i]) continue;
        int rc = sm120_fused_muon_ns_step_bf16(
            reinterpret_cast<void*>(p_host[i]), reinterpret_cast<void*>(g_host[i]), reinterpret_cast<void*>(b_host[i]),
            gnsq, scratch_ptr, scratch_bytes, rows_host[i], cols_host[i], steps, coeffs_abc,
            lr, momentum, wd, rms_scale, max_gn, eps, nesterov, zero_g, use_fp8, stream_ptr);
        if (rc != 0) return rc;
    }
    return 0;
}

int sm120_draft_gather_gqa_fwd_bf16(
    const void* q, const void* kp, const void* vp, const void* kd, const void* vd,
    const void* ci, const void* cv, const void* fb, void* out, void* lse,
    void* scratch, int64_t scratch_b,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3,
    int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2,
    int64_t os0, int64_t os1, int64_t os2, int64_t os3,
    int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3,
    int64_t ci_s0, int64_t fb_sb, int64_t fb_sh,
    float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk, int32_t D,
    int32_t k_ctx, int32_t k_base, int32_t k_far, int32_t mm, int32_t sb, int32_t fbm, int32_t ci64, void* stream_ptr) {
    (void)scratch; (void)scratch_b;
    if (nb <= 0 || h_kv <= 0 || G <= 0 || blk <= 0) return 0;
    dim3 grid(nb, h_kv, (G * blk + 15) / 16);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int esb = (sb < 1) ? 1 : sb;
    #define LGF(HD) do { \
        constexpr int BNT = ((HD) >= 512) ? 16 : 32; \
        constexpr size_t SMB = (16 * (HD) + BNT * (HD)) * 2 + 4 * 16 * BNT * 4 + 16 * BNT * 2 + 256; \
        static bool _i = false; \
        if (!_i && SMB > 48 * 1024) { cudaFuncSetAttribute(sm120_gather_gqa_fwd_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB); _i = true; } \
        sm120_gather_gqa_fwd_kernel<HD><<<grid, 128, SMB, st>>>((const __nv_bfloat16*)q, (const __nv_bfloat16*)kp, (const __nv_bfloat16*)vp, (const __nv_bfloat16*)kd, (const __nv_bfloat16*)vd, ci, (const uint8_t*)cv, (const float*)fb, (__nv_bfloat16*)out, (float*)lse, qs0, qs1, qs2, qs3, kps0, kps1, vps0, vps1, kds0, kds1, kds2, vds0, vds1, vds2, os0, os1, os2, os3, ls0, ls1, ls2, ls3, ci_s0, fb_sb, fb_sh, scale, nb, h_kv, G, blk, k_ctx, k_base, k_far, mm, esb, fbm, ci64); \
    } while (0)
    if (D == 64) { LGF(64); } else if (D == 128) { LGF(128); } else if (D == 256) { LGF(256); } else if (D == 512) { LGF(512); }
    else return static_cast<int>(cudaErrorInvalidValue);
    #undef LGF
    return static_cast<int>(cudaGetLastError());
}

int sm120_draft_gather_gqa_bwd_bf16(
    const void* q, const void* o, const void* g_o, const void* lse,
    const void* kp, const void* vp, const void* kd, const void* vd,
    const void* ci, const void* cv, const void* fb,
    void* dq, void* dkd, void* dvd, void* dfb, void* dck, void* dcv,
    void* scratch, int64_t scratch_b,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3, int64_t os0, int64_t os1, int64_t os2, int64_t os3,
    int64_t dos0, int64_t dos1, int64_t dos2, int64_t dos3, int64_t dqs0, int64_t dqs1, int64_t dqs2, int64_t dqs3,
    int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3, int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2,
    int64_t dkds0, int64_t dkds1, int64_t dkds2, int64_t dvds0, int64_t dvds1, int64_t dvds2,
    int64_t dcks0, int64_t dcks1, int64_t dcvs0, int64_t dcvs1, int64_t ci_s0, int64_t fb_sb, int64_t fb_sh,
    float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk, int32_t D,
    int32_t k_ctx, int32_t k_base, int32_t k_far, int32_t mm, int32_t sb, int32_t fbm, int32_t ci64, int32_t ncg, void* stream_ptr) {
    if (nb <= 0 || h_kv <= 0 || G <= 0 || blk <= 0) return 0;
    const int64_t kv_b = align_up_i64(static_cast<int64_t>(nb) * h_kv * blk * D * 4, kAlignBytes);
    if (!scratch || scratch_b < 2 * kv_b) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* dkd_f = reinterpret_cast<float*>(scratch);
    float* dvd_f = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + kv_b);
    cudaMemsetAsync(scratch, 0, static_cast<size_t>(2 * kv_b), st);
    dim3 grid(nb, h_kv, (G * blk + 15) / 16);
    const int esb = (sb < 1) ? 1 : sb;
    #define LGB(HD) do { \
        constexpr int BNT = ((HD) >= 512) ? 16 : 32; \
        constexpr size_t SMB = (32 * (HD) + BNT * (HD)) * 2 + 5 * 16 * BNT * 4 + 2 * 16 * BNT * 2 + 256; \
        static bool _i = false; \
        if (!_i && SMB > 48 * 1024) { cudaFuncSetAttribute(sm120_gather_gqa_bwd_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB); _i = true; } \
        sm120_gather_gqa_bwd_kernel<HD><<<grid, 128, SMB, st>>>((const __nv_bfloat16*)q, (const __nv_bfloat16*)o, (const __nv_bfloat16*)g_o, (const float*)lse, (const __nv_bfloat16*)kp, (const __nv_bfloat16*)vp, (const __nv_bfloat16*)kd, (const __nv_bfloat16*)vd, ci, (const uint8_t*)cv, (const float*)fb, (__nv_bfloat16*)dq, dkd_f, dvd_f, (float*)dfb, (float*)dck, (float*)dcv, qs0, qs1, qs2, qs3, os0, os1, os2, os3, dos0, dos1, dos2, dos3, dqs0, dqs1, dqs2, dqs3, ls0, ls1, ls2, ls3, kps0, kps1, vps0, vps1, kds0, kds1, kds2, vds0, vds1, vds2, dcks0, dcks1, dcvs0, dcvs1, ci_s0, fb_sb, fb_sh, scale, nb, h_kv, G, blk, k_ctx, k_base, k_far, mm, esb, fbm, ci64, ncg); \
    } while (0)
    if (D == 64) { LGB(64); } else if (D == 128) { LGB(128); } else if (D == 256) { LGB(256); } else if (D == 512) { LGB(512); }
    else return static_cast<int>(cudaErrorInvalidValue);
    #undef LGB
    int cblks = static_cast<int>(std::min<int64_t>(512, (static_cast<int64_t>(nb) * h_kv * blk * D + 255) / 256));
    sm120_cast_draft_kv_grad_kernel<<<cblks, 256, 0, st>>>(dkd_f, dvd_f, (__nv_bfloat16*)dkd, (__nv_bfloat16*)dvd, dkds0, dkds1, dkds2, dvds0, dvds1, dvds2, nb, h_kv, blk, D);
    return static_cast<int>(cudaGetLastError());
}

int sm120_lm_head_topk_ce_bwd_bf16(
    const void* h_ptr, const void* w_ptr, const void* tids_ptr, const void* tprobs_ptr,
    const void* row_w_ptr, void* tok_ce_ptr, void* d_hidden_ptr, void* lse_out_ptr,
    void* scratch_ptr, int64_t scratch_bytes, int32_t N, int32_t D, int32_t V, int32_t K,
    float softcap, int32_t tids_is_i64, void* stream_ptr) {
    if (N <= 0 || D <= 0 || V <= 0 || K <= 0) return 0;
    if (!scratch_ptr || scratch_bytes < sm120_lm_head_topk_ce_bwd_scratch_bytes(N, D, V)) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int vc = choose_lm_v_chunk(N, D, V), max_bn = (vc + 63) / 64;
    uint8_t* p = reinterpret_cast<uint8_t*>(scratch_ptr);
    auto* w_chunk = reinterpret_cast<__nv_bfloat16*>(p); p += align_up_i64(static_cast<int64_t>(N) * vc * 2, kAlignBytes);
    auto* dh_acc = reinterpret_cast<float*>(p); p += align_up_i64(static_cast<int64_t>(N) * D * 4, kAlignBytes);
    auto* tile_m = reinterpret_cast<float*>(p); p += align_up_i64(static_cast<int64_t>(N) * max_bn * 4, kAlignBytes);
    auto* tile_l = reinterpret_cast<float*>(p); p += align_up_i64(static_cast<int64_t>(N) * max_bn * 4, kAlignBytes);
    float *acc_m = reinterpret_cast<float*>(p), *acc_l = acc_m + N, *beta = acc_m + 2 * N;

    const int n_m = (N + 63) / 64, n_d = (D + 63) / 64, sk = max(1, min(8, 340 / max(1, n_m * n_d)));
    for (int v0 = 0, is_first = 1; v0 < V; v0 += vc, is_first = 0) {
        const int v_len = min(vc, V - v0), nbn = (v_len + 63) / 64, esk = min(sk, max(1, (v_len + 31) / 32));
        sm120_lm_chunk_fwd_bf16_kernel<<<dim3(n_m, nbn), 128, 0, st>>>((const __nv_bfloat16*)h_ptr, (const __nv_bfloat16*)w_ptr, w_chunk, tile_m, tile_l, N, D, V, v0, v_len, vc, nbn, softcap);
        sm120_lm_chunk_lse_merge_kernel<<<N, 256, 0, st>>>(tile_m, tile_l, acc_m, acc_l, beta, w_chunk, dh_acc, N, D, v_len, vc, nbn, is_first);
        sm120_lm_chunk_bwd_dh_bf16_kernel<<<dim3(n_m, n_d, esk), 128, 0, st>>>(w_chunk, (const __nv_bfloat16*)w_ptr, beta, dh_acc, N, D, V, v0, v_len, vc, esk);
    }
    sm120_lm_topk_epilogue_kernel<<<N, 256, 0, st>>>((const __nv_bfloat16*)h_ptr, (const __nv_bfloat16*)w_ptr, tids_ptr, (const float*)tprobs_ptr, (const float*)row_w_ptr, acc_m, acc_l, dh_acc, (float*)tok_ce_ptr, (__nv_bfloat16*)d_hidden_ptr, (float*)lse_out_ptr, N, D, V, K, softcap, tids_is_i64);
    return static_cast<int>(cudaGetLastError());
}

int sm120_grad_norm_sq_flat_bf16(const void* g_ptr, void* out_sq, int64_t numel, void* stream_ptr) {
    if (!out_sq) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(out_sq, 0, sizeof(float), st);
    if (numel <= 0 || !g_ptr) return 0;
    int blks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(1024, ((numel >> 3) + 255) / 256)));
    sm120_grad_norm_sq_flat_bf16_kernel<<<blks, 256, 0, st>>>((const __nv_bfloat16*)g_ptr, (float*)out_sq, numel);
    return static_cast<int>(cudaGetLastError());
}

int sm120_grad_norm_sq_multi_bf16(
    const void* g_ptrs, const void* numels, const void* b2t, const void* boff,
    const void* is_fp32, void* out_sq, int32_t num_tensors, int32_t num_blocks, void* stream_ptr) {
    if (!out_sq) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(out_sq, 0, sizeof(float), st);
    if (num_tensors <= 0 || num_blocks <= 0) return 0;
    sm120_grad_norm_sq_multi_bf16_kernel<<<min(num_blocks, 680), 256, 0, st>>>((const uint64_t*)g_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (float*)out_sq, num_blocks);
    return static_cast<int>(cudaGetLastError());
}

int sm120_fused_adamw_flat_bf16(
    void* param, void* grad, void* m, void* v, const void* gnsq,
    float max_gn, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2,
    int32_t mom_bf16, int32_t zero_g, int64_t numel, void* stream_ptr) {
    if (numel <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    int blks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(1360, (numel + 255) / 256)));
    if (!mom_bf16 && !zero_g) sm120_fused_adamw_flat_bf16_kernel<false, false><<<blks, 256, 0, st>>>((__nv_bfloat16*)param, (__nv_bfloat16*)grad, m, v, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, numel);
    else if (!mom_bf16) sm120_fused_adamw_flat_bf16_kernel<false, true><<<blks, 256, 0, st>>>((__nv_bfloat16*)param, (__nv_bfloat16*)grad, m, v, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, numel);
    else if (!zero_g) sm120_fused_adamw_flat_bf16_kernel<true, false><<<blks, 256, 0, st>>>((__nv_bfloat16*)param, (__nv_bfloat16*)grad, m, v, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, numel);
    else sm120_fused_adamw_flat_bf16_kernel<true, true><<<blks, 256, 0, st>>>((__nv_bfloat16*)param, (__nv_bfloat16*)grad, m, v, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, numel);
    return static_cast<int>(cudaGetLastError());
}

int sm120_fused_adamw_multi_bf16(
    const void* p_ptrs, const void* g_ptrs, const void* m_ptrs, const void* v_ptrs,
    const void* numels, const void* b2t, const void* boff, const void* is_fp32,
    const void* gnsq, float max_gn, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2,
    int32_t mom_bf16, int32_t zero_g, int32_t num_tensors, int32_t num_blocks, void* stream_ptr) {
    if (num_tensors <= 0 || num_blocks <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    int blks = min(num_blocks, 680);
    if (!mom_bf16 && !zero_g) sm120_fused_adamw_multi_bf16_kernel<false, false><<<blks, 256, 0, st>>>((const uint64_t*)p_ptrs, (const uint64_t*)g_ptrs, (const uint64_t*)m_ptrs, (const uint64_t*)v_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, num_blocks);
    else if (!mom_bf16) sm120_fused_adamw_multi_bf16_kernel<false, true><<<blks, 256, 0, st>>>((const uint64_t*)p_ptrs, (const uint64_t*)g_ptrs, (const uint64_t*)m_ptrs, (const uint64_t*)v_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, num_blocks);
    else if (!zero_g) sm120_fused_adamw_multi_bf16_kernel<true, false><<<blks, 256, 0, st>>>((const uint64_t*)p_ptrs, (const uint64_t*)g_ptrs, (const uint64_t*)m_ptrs, (const uint64_t*)v_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, num_blocks);
    else sm120_fused_adamw_multi_bf16_kernel<true, true><<<blks, 256, 0, st>>>((const uint64_t*)p_ptrs, (const uint64_t*)g_ptrs, (const uint64_t*)m_ptrs, (const uint64_t*)v_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, num_blocks);
    return static_cast<int>(cudaGetLastError());
}

int sm120_polyak_ema_multi_bf16(
    const void* sh_ptrs, const void* sr_ptrs, const void* numels, const void* b2t,
    const void* boff, float decay, int32_t num_tensors, int32_t num_blocks, void* stream_ptr) {
    if (num_tensors <= 0 || num_blocks <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    sm120_polyak_ema_multi_bf16_kernel<<<min(num_blocks, 680), 256, 0, st>>>((const uint64_t*)sh_ptrs, (const uint64_t*)sr_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, decay, num_blocks);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
