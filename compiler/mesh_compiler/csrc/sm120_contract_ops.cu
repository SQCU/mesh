// SPDX-License-Identifier: Apache-2.0
// Strictly-Library-Dtype Blackwell SM120 (sm_120a) Roofline Contraction, Gather-GQA,
// Chunked Online-LSE CE, and Fused Optimizer Kernels.
//
// ZERO non-library FP16 compute: strictly canonical library atoms:
//   - BF16 MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) + FP32 accum
//   - FP8_E4M3 MMA (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32) + FP32 accum
//     with DYNAMIC_PO2_GAUGE power-of-2 scaling
//   - FP32 for accumulators, online softmax / LSE, norms, and optimizer moments.

#include <algorithm>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int64_t kAlignBytes = 256;
constexpr int64_t kMaxSplitKBytes = 32LL * 1024 * 1024;
constexpr int64_t kPersistentScratchBytes = 64LL * 1024 * 1024;
constexpr int32_t kPadMultiple = 64;
constexpr int32_t kMaxNSSteps = 16;
constexpr int32_t kAdamWBlockElems = 4096;
constexpr float kNegInf = -1.0e30f;

__host__ __device__ __forceinline__ int64_t align_up_i64(int64_t v, int64_t a) { return (v <= 0) ? 0 : (((v + a - 1) / a) * a); }
__host__ __device__ __forceinline__ int32_t align_up_i32(int32_t v, int32_t a) { return (v <= 0) ? 0 : (((v + a - 1) / a) * a); }
// ============================================================================
// SM120 PTX Primitives (BF16 MMA, FP8 E4M3 MMA, ldmatrix, cp.async, 0-conflict swz)
// ============================================================================
__device__ __forceinline__ uint32_t cvta_shared_u32(const void* ptr) { return static_cast<uint32_t>(__cvta_generic_to_shared(ptr)); }
__device__ __forceinline__ int swz64(int r, int c16) { return c16 ^ ((r >> 1) & 3); }
__device__ __forceinline__ int swz128(int r, int c16) { return c16 ^ (r & 7); }

__device__ __forceinline__ void cp_async_16B(void* dst, const void* src) {
    uint32_t s = cvta_shared_u32(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t addr = cvta_shared_u32(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = cvta_shared_u32(mbar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = cvta_shared_u32(mbar);
    asm volatile(
        "{\n.reg .pred P1;\nMBAR_W_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "@!P1 bra MBAR_W_%=;\n}\n" :: "r"(addr), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1) {
    uint32_t dst = cvta_shared_u32(smem_dst), mb = cvta_shared_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(dst), "l"(tmap), "r"(mb), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t s = cvta_shared_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t s = cvta_shared_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
    if (threadIdx.x == 0) { float s = 0.0f; for (int w = 0; w < (blockDim.x >> 5); ++w) s += sm[w]; atomicAdd(out, s); }
}
__device__ __forceinline__ void block_max_pos_atomic(float v, float* out) {
    v = warp_max(v);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) { float m = 0.0f; for (int w = 0; w < (blockDim.x >> 5); ++w) m = fmaxf(m, sm[w]); atomicMax(reinterpret_cast<uint32_t*>(out), __float_as_uint(m)); }
}
__device__ __forceinline__ float po2_gauge_scale(float amax) { return (amax <= 1e-12f) ? 1.0f : exp2f(ceilf(log2f(amax / 448.0f))); }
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
__device__ __forceinline__ void swizzle_cta_group_m8(int& bm, int& bn, int gm, int gn) {
    const int linear = static_cast<int>(blockIdx.y) * gn + static_cast<int>(blockIdx.x);
    const int grp_sz = 8 * gn, grp_id = linear / grp_sz, first_m = grp_id * 8;
    const int grp_m = (gm - first_m < 8) ? (gm - first_m) : 8, in_grp = linear % grp_sz;
    bm = first_m + (in_grp % grp_m);
    bn = in_grp / grp_m;
}

template <int ROWS, int THREADS, bool TRANS>
__device__ __forceinline__ void load_bf16_tile32_smem(
    uint4* smem, const __nv_bfloat16* src, int32_t max_rows, int32_t max_k, int64_t ld, int32_t r0, int32_t k0, int tid) {
    const bool fast = (!TRANS) && ((ld & 7) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15) == 0);
    #pragma unroll
    for (int idx = tid; idx < ROWS * 4; idx += THREADS) {
        const int r = idx >> 2, c16 = idx & 3, rg = r0 + r, kg = k0 + c16 * 8;
        uint4* dst = &smem[r * 4 + swz64(r, c16)];
        if (fast && rg < max_rows && kg + 7 < max_k) {
            cp_async_16B(dst, src + static_cast<int64_t>(rg) * ld + kg);
        } else {
            __nv_bfloat16 t[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int kc = kg + u;
                t[u] = (rg < max_rows && kc < max_k)
                    ? (TRANS ? src[static_cast<int64_t>(kc) * ld + rg] : src[static_cast<int64_t>(rg) * ld + kc])
                    : __float2bfloat16(0.0f);
            }
            *dst = *reinterpret_cast<const uint4*>(t);
        }
    }
}

template <int ROWS, int THREADS>
__device__ __forceinline__ void load_fp8_tile64_smem(
    uint4* smem, const uint8_t* src, int32_t max_rows, int32_t max_k, int64_t ld, int32_t r0, int32_t k0, int tid) {
    const bool fast = ((ld & 15) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15) == 0);
    #pragma unroll
    for (int idx = tid; idx < ROWS * 4; idx += THREADS) {
        const int r = idx >> 2, c16 = idx & 3, rg = r0 + r, kg = k0 + c16 * 16;
        uint4* dst = &smem[r * 4 + swz64(r, c16)];
        if (fast && rg < max_rows && kg + 15 < max_k) {
            cp_async_16B(dst, src + static_cast<int64_t>(rg) * ld + kg);
        } else {
            uint8_t t[16];
            #pragma unroll
            for (int u = 0; u < 16; ++u) t[u] = (rg < max_rows && kg + u < max_k) ? src[static_cast<int64_t>(rg) * ld + kg + u] : 0;
            *dst = *reinterpret_cast<const uint4*>(t);
        }
    }
}

template <int WARP_M16, int WARP_N16, bool IS_FP8>
__device__ __forceinline__ void mma_warp_tile_k2(
    const uint4* sA, const uint4* sB, float acc[WARP_M16][WARP_N16 * 2][4], int m_off, int n_off, int lane) {
    const int a_r = lane & 15, a_c = lane >> 4;
    const int b_mat = lane >> 3, b_r = (b_mat >> 1) * 8 + (lane & 7), b_c = b_mat & 1;
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        uint32_t ra[WARP_M16][4];
        #pragma unroll
        for (int mi = 0; mi < WARP_M16; ++mi) {
            int r = m_off + mi * 16 + a_r;
            ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &sA[r * 4 + swz64(r, kt * 2 + a_c)]);
        }
        #pragma unroll
        for (int np = 0; np < WARP_N16; ++np) {
            int r = n_off + np * 16 + b_r;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &sB[r * 4 + swz64(r, kt * 2 + b_c)]);
            #pragma unroll
            for (int mi = 0; mi < WARP_M16; ++mi) {
                if constexpr (IS_FP8) {
                    mma_fp8_m16n8k32(acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);
                    mma_fp8_m16n8k32(acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);
                } else {
                    mma_bf16_m16n8k16(acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);
                    mma_bf16_m16n8k16(acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);
                }
            }
        }
    }
}

template <int WARP_M16, int WARP_N16, bool SYM_UPPER, bool HAS_C>
__device__ __forceinline__ void store_warp_tile_bf16(
    const float acc[WARP_M16][WARP_N16 * 2][4], const __nv_bfloat16* Cb, __nv_bfloat16* Ob,
    int32_t M, int32_t N, int64_t ldc, int64_t ldo, int bm, int bn, int m_base, int n_base,
    int gid, int tid4, float alpha, float beta, float softcap, int32_t act_kind) {
    const bool vec_o = (!SYM_UPPER) && ((ldo & 1) == 0) && ((reinterpret_cast<uintptr_t>(Ob) & 3) == 0);
    auto ep = [&](int r, int c, float v) -> float {
        float ov = alpha * v;
        if constexpr (HAS_C) ov = fmaf(beta, __bfloat162float(Cb[static_cast<int64_t>(r) * ldc + c]), ov);
        return apply_act(ov, softcap, act_kind);
    };
    auto put_pair = [&](int r, int c0, float v0, float v1) {
        if (r >= M || c0 >= N) return;
        if (vec_o && c0 + 1 < N) { *reinterpret_cast<uint32_t*>(Ob + static_cast<int64_t>(r) * ldo + c0) = pack_bf16x2(ep(r, c0, v0), ep(r, c0 + 1, v1)); return; }
        __nv_bfloat16 b0 = __float2bfloat16(ep(r, c0, v0));
        Ob[static_cast<int64_t>(r) * ldo + c0] = b0;
        if constexpr (SYM_UPPER) { if (bm < bn && c0 < M && r < N) Ob[static_cast<int64_t>(c0) * ldo + r] = b0; }
        if (c0 + 1 < N) {
            __nv_bfloat16 b1 = __float2bfloat16(ep(r, c0 + 1, v1));
            Ob[static_cast<int64_t>(r) * ldo + c0 + 1] = b1;
            if constexpr (SYM_UPPER) { if (bm < bn && (c0 + 1) < M && r < N) Ob[static_cast<int64_t>(c0 + 1) * ldo + r] = b1; }
        }
    };
    #pragma unroll
    for (int mi = 0; mi < WARP_M16; ++mi) {
        const int r0 = m_base + mi * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {
            const int c0 = n_base + nj * 8 + tid4 * 2;
            put_pair(r0, c0, acc[mi][nj][0], acc[mi][nj][1]);
            put_pair(r1, c0, acc[mi][nj][2], acc[mi][nj][3]);
        }
    }
}

template <int WARP_M16, int WARP_N16, int BK>
__device__ __forceinline__ void mma_warp_tile_fp8_bk(
    const uint4* sA, const uint4* sB, float acc[WARP_M16][WARP_N16 * 2][4], int m_off, int n_off, int lane) {
    constexpr int ROW_V4 = BK / 16;
    constexpr int K_STEPS = BK / 32;
    const int a_r = lane & 15, a_c = lane >> 4;
    const int b_mat = lane >> 3, b_r = (b_mat >> 1) * 8 + (lane & 7), b_c = b_mat & 1;
    #pragma unroll
    for (int kt = 0; kt < K_STEPS; ++kt) {
        uint32_t ra[WARP_M16][4];
        uint32_t rb[2][4];
        #pragma unroll
        for (int mi = 0; mi < WARP_M16; ++mi) {
            const int r = m_off + mi * 16 + a_r;
            const int c16 = kt * 2 + a_c;
            const int sc = (BK == 128) ? swz128(r, c16) : swz64(r, c16);
            ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &sA[r * ROW_V4 + sc]);
        }
        {
            const int r0 = n_off + b_r;
            const int c16 = kt * 2 + b_c;
            const int sc = (BK == 128) ? swz128(r0, c16) : swz64(r0, c16);
            ldmatrix_x4(rb[0][0], rb[0][1], rb[0][2], rb[0][3], &sB[r0 * ROW_V4 + sc]);
        }
        #pragma unroll
        for (int np = 0; np < WARP_N16; ++np) {
            const int cur = np & 1, nxt = cur ^ 1;
            if (np + 1 < WARP_N16) {
                const int rn = n_off + (np + 1) * 16 + b_r;
                const int c16 = kt * 2 + b_c;
                const int sc = (BK == 128) ? swz128(rn, c16) : swz64(rn, c16);
                ldmatrix_x4(rb[nxt][0], rb[nxt][1], rb[nxt][2], rb[nxt][3], &sB[rn * ROW_V4 + sc]);
            }
            #pragma unroll
            for (int mi = 0; mi < WARP_M16; ++mi) {
                mma_fp8_m16n8k32(acc[mi][2 * np][0], acc[mi][2 * np][1], acc[mi][2 * np][2], acc[mi][2 * np][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[cur][0], rb[cur][1]);
                mma_fp8_m16n8k32(acc[mi][2 * np + 1][0], acc[mi][2 * np + 1][1], acc[mi][2 * np + 1][2], acc[mi][2 * np + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[cur][2], rb[cur][3]);
            }
        }
    }
}

template <int WARP_M16, int WARP_N16, bool HAS_EPILOGUE, bool HAS_C>
__device__ __forceinline__ void store_warp_tile_bf16_clean(
    const float acc[WARP_M16][WARP_N16 * 2][4], const __nv_bfloat16* Cb, __nv_bfloat16* Ob,
    int32_t M, int32_t N, int64_t ldc, int64_t ldo, int m_base, int n_base,
    int gid, int tid4, float alpha, float beta, float softcap, int32_t act_kind) {
    const bool vec_o = ((ldo & 1) == 0) && ((reinterpret_cast<uintptr_t>(Ob) & 3) == 0);
    auto put_pair = [&](int r, int c0, float v0, float v1) {
        if (r >= M || c0 >= N) return;
        float o0 = alpha * v0, o1 = alpha * v1;
        if constexpr (HAS_C) {
            o0 = fmaf(beta, __bfloat162float(Cb[static_cast<int64_t>(r) * ldc + c0]), o0);
            if (c0 + 1 < N) o1 = fmaf(beta, __bfloat162float(Cb[static_cast<int64_t>(r) * ldc + c0 + 1]), o1);
        }
        if constexpr (HAS_EPILOGUE) {
            o0 = apply_act(o0, softcap, act_kind);
            if (c0 + 1 < N) o1 = apply_act(o1, softcap, act_kind);
        }
        if (vec_o && c0 + 1 < N) {
            *reinterpret_cast<uint32_t*>(Ob + static_cast<int64_t>(r) * ldo + c0) = pack_bf16x2(o0, o1);
        } else {
            Ob[static_cast<int64_t>(r) * ldo + c0] = __float2bfloat16(o0);
            if (c0 + 1 < N) Ob[static_cast<int64_t>(r) * ldo + c0 + 1] = __float2bfloat16(o1);
        }
    };
    #pragma unroll
    for (int mi = 0; mi < WARP_M16; ++mi) {
        const int r0 = m_base + mi * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {
            const int c0 = n_base + nj * 8 + tid4 * 2;
            put_pair(r0, c0, acc[mi][nj][0], acc[mi][nj][1]);
            put_pair(r1, c0, acc[mi][nj][2], acc[mi][nj][3]);
        }
    }
}

template <int WARP_M16, int WARP_N16>
__device__ __forceinline__ void store_warp_tile_partial_f32(
    const float acc[WARP_M16][WARP_N16 * 2][4], float* partial_base, int32_t M, int32_t N, int m_base, int n_base, int gid, int tid4) {
    const bool vec_p = ((N & 1) == 0);
    auto st2 = [&](int r, int c0, float v0, float v1) {
        if (r >= M || c0 >= N) return;
        if (vec_p && c0 + 1 < N) *reinterpret_cast<float2*>(partial_base + static_cast<int64_t>(r) * N + c0) = make_float2(v0, v1);
        else { partial_base[static_cast<int64_t>(r) * N + c0] = v0; if (c0 + 1 < N) partial_base[static_cast<int64_t>(r) * N + c0 + 1] = v1; }
    };
    #pragma unroll
    for (int mi = 0; mi < WARP_M16; ++mi) {
        const int r0 = m_base + mi * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {
            const int c0 = n_base + nj * 8 + tid4 * 2;
            st2(r0, c0, acc[mi][nj][0], acc[mi][nj][1]);
            st2(r1, c0, acc[mi][nj][2], acc[mi][nj][3]);
        }
    }
}
// ============================================================================
// CONTRACT 1: 3 Roofline-Driven GEMM Families + Polar-Express / Muon-NS
// ============================================================================
template <bool HAS_C>
__global__ void sm120_splitk_reduce_bf16_kernel(
    const float* __restrict__ partial, const __nv_bfloat16* __restrict__ C, __nv_bfloat16* __restrict__ O,
    int32_t batch, int32_t M, int32_t N, int32_t split_k, int64_t ldc, int64_t ldo, int64_t bc, int64_t bo,
    float alpha, float beta, float softcap, int32_t act_kind) {
    const int64_t mn = static_cast<int64_t>(M) * N;
    const bool vec = ((N & 1) == 0) && ((ldo & 1) == 0) && ((bo & 1) == 0) && ((reinterpret_cast<uintptr_t>(O) & 3) == 0)
        && (!HAS_C || (((ldc & 1) == 0) && ((bc & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 3) == 0)));
    if (vec) {
        const int32_t n2 = N >> 1;
        const int64_t tot2 = static_cast<int64_t>(batch) * M * n2;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot2; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t c = static_cast<int32_t>(i % n2) << 1;
            const int64_t rb = i / n2;
            const int32_t r = static_cast<int32_t>(rb % M), b = static_cast<int32_t>(rb / M);
            const float* pb = partial + (static_cast<int64_t>(b) * split_k) * mn + static_cast<int64_t>(r) * N + c;
            float s0 = 0.0f, s1 = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) { float2 v = *reinterpret_cast<const float2*>(pb + static_cast<int64_t>(sk) * mn); s0 += v.x; s1 += v.y; }
            s0 *= alpha; s1 *= alpha;
            if constexpr (HAS_C) {
                float2 cv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(C + static_cast<int64_t>(b) * bc + static_cast<int64_t>(r) * ldc + c));
                s0 = fmaf(beta, cv.x, s0); s1 = fmaf(beta, cv.y, s1);
            }
            *reinterpret_cast<uint32_t*>(O + static_cast<int64_t>(b) * bo + static_cast<int64_t>(r) * ldo + c) =
                pack_bf16x2(apply_act(s0, softcap, act_kind), apply_act(s1, softcap, act_kind));
        }
        return;
    }
    const int64_t tot = static_cast<int64_t>(batch) * mn;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t c = static_cast<int32_t>(i % N);
        const int64_t rb = i / N;
        const int32_t r = static_cast<int32_t>(rb % M), b = static_cast<int32_t>(rb / M);
        const float* pb = partial + (static_cast<int64_t>(b) * split_k) * mn + static_cast<int64_t>(r) * N + c;
        float s = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) s += pb[static_cast<int64_t>(sk) * mn];
        float ov = alpha * s;
        if constexpr (HAS_C) ov = fmaf(beta, __bfloat162float(C[static_cast<int64_t>(b) * bc + static_cast<int64_t>(r) * ldc + c]), ov);
        O[static_cast<int64_t>(b) * bo + static_cast<int64_t>(r) * ldo + c] = __float2bfloat16(apply_act(ov, softcap, act_kind));
    }
}

// Family 1A: High-BW Skinny Split-K GEMV/GEMM (M <= 16, trans_b=true, 1 warp/col, uint4 streaming)
template <int MAX_M, bool HAS_C>
__global__ void __launch_bounds__(256, 4)
sm120_gemm_skinny_nt_bf16_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ C, __nv_bfloat16* __restrict__ O, float* __restrict__ partial,
    int32_t M, int32_t N, int32_t K, int32_t split_k, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int64_t ba, int64_t bb, int64_t bc, int64_t bo, float alpha, float beta, float softcap, int32_t act_kind) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = static_cast<int>(blockIdx.x) * 8 + warp;
    const int64_t b_idx = static_cast<int64_t>(blockIdx.z) / split_k;
    const int32_t sk = static_cast<int32_t>(blockIdx.z % split_k);
    const int chunks = (K + 255) / 256, cps = (chunks + split_k - 1) / split_k;
    const int k_beg = sk * cps * 256, k_end = min(K, (sk + 1) * cps * 256);
    const __nv_bfloat16 *Ab = A + b_idx * ba, *Bb = B + b_idx * bb, *Cb = HAS_C ? (C + b_idx * bc) : nullptr;
    __nv_bfloat16* Ob = O + b_idx * bo;
    const bool fast_a = ((lda & 7) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & 15) == 0);
    const bool fast_b = ((ldb & 7) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & 15) == 0);

    __shared__ __align__(128) uint4 sA[MAX_M][32];
    float acc[MAX_M] = {};
    const __nv_bfloat16* Brow = (col < N) ? (Bb + static_cast<int64_t>(col) * ldb) : nullptr;
    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        for (int idx = tid; idx < M * 32; idx += 256) {
            const int m = idx >> 5, c = idx & 31, kg = k0 + c * 8;
            if (fast_a && kg + 7 < k_end) sA[m][c] = *reinterpret_cast<const uint4*>(Ab + static_cast<int64_t>(m) * lda + kg);
            else { __nv_bfloat16 t[8]; for (int u = 0; u < 8; ++u) t[u] = (kg + u < k_end) ? Ab[static_cast<int64_t>(m) * lda + kg + u] : __float2bfloat16(0.0f); sA[m][c] = *reinterpret_cast<const uint4*>(t); }
        }
        __syncthreads();
        if (col < N) {
            const int kg = k0 + lane * 8;
            uint4 bv;
            if (fast_b && kg + 7 < k_end) bv = __ldg(reinterpret_cast<const uint4*>(Brow + kg));
            else { __nv_bfloat16 t[8]; for (int u = 0; u < 8; ++u) t[u] = (kg + u < k_end) ? Brow[kg + u] : __float2bfloat16(0.0f); bv = *reinterpret_cast<const uint4*>(t); }
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            const float2 b0 = __bfloat1622float2(bp[0]), b1 = __bfloat1622float2(bp[1]), b2 = __bfloat1622float2(bp[2]), b3 = __bfloat1622float2(bp[3]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) if (m < M) {
                const uint4 av = sA[m][lane];
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                const float2 a0 = __bfloat1622float2(ap[0]), a1 = __bfloat1622float2(ap[1]), a2 = __bfloat1622float2(ap[2]), a3 = __bfloat1622float2(ap[3]);
                acc[m] = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a1.x, b1.x, fmaf(a1.y, b1.y,
                         fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc[m]))))))));
            }
        }
        __syncthreads();
    }
    if (col < N) {
        const int64_t p_off = (b_idx * split_k + sk) * static_cast<int64_t>(M) * N + col;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) {
                if (partial != nullptr) partial[p_off + static_cast<int64_t>(m) * N] = v;
                else {
                    float ov = alpha * v;
                    if constexpr (HAS_C) ov = fmaf(beta, __bfloat162float(Cb[static_cast<int64_t>(m) * ldc + col]), ov);
                    Ob[static_cast<int64_t>(m) * ldo + col] = __float2bfloat16(apply_act(ov, softcap, act_kind));
                }
            }
        }
    }
}

// Family 1B: High-BW Skinny Split-K GEMV/GEMM (M <= 16, trans_b=false, BN=64 coalesced along N)
template <int MAX_M, bool HAS_C>
__global__ void __launch_bounds__(256, 4)
sm120_gemm_skinny_nn_bf16_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ C, __nv_bfloat16* __restrict__ O, float* __restrict__ partial,
    int32_t M, int32_t N, int32_t K, int32_t split_k, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int64_t ba, int64_t bb, int64_t bc, int64_t bo, float alpha, float beta, float softcap, int32_t act_kind) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n0 = static_cast<int>(blockIdx.x) * 64, c0 = n0 + lane * 2;
    const int64_t b_idx = static_cast<int64_t>(blockIdx.z) / split_k;
    const int32_t sk = static_cast<int32_t>(blockIdx.z % split_k);
    const int chunks = (K + 31) / 32, cps = (chunks + split_k - 1) / split_k;
    const int k_beg = sk * cps * 32, k_end = min(K, (sk + 1) * cps * 32);
    const __nv_bfloat16 *Ab = A + b_idx * ba, *Bb = B + b_idx * bb, *Cb = HAS_C ? (C + b_idx * bc) : nullptr;
    __nv_bfloat16* Ob = O + b_idx * bo;
    const bool vec_b = ((ldb & 1) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & 3) == 0);

    __shared__ float sA[MAX_M][32], sRed[8][64];
    float acc0[MAX_M] = {}, acc1[MAX_M] = {};
    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        for (int idx = tid; idx < M * 32; idx += 256) {
            int m = idx >> 5, kl = idx & 31;
            sA[m][kl] = (k0 + kl < k_end) ? __bfloat162float(Ab[static_cast<int64_t>(m) * lda + k0 + kl]) : 0.0f;
        }
        __syncthreads();
        if (c0 < N) {
            for (int kl = warp; kl < 32 && k0 + kl < k_end; kl += 8) {
                float b0 = 0.0f, b1 = 0.0f;
                const __nv_bfloat16* bp = Bb + static_cast<int64_t>(k0 + kl) * ldb + c0;
                if (vec_b && c0 + 1 < N) { float2 bf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(bp))); b0 = bf.x; b1 = bf.y; }
                else { b0 = __bfloat162float(bp[0]); if (c0 + 1 < N) b1 = __bfloat162float(bp[1]); }
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) if (m < M) { float a = sA[m][kl]; acc0[m] = fmaf(a, b0, acc0[m]); acc1[m] = fmaf(a, b1, acc1[m]); }
            }
        }
        __syncthreads();
    }
    const int64_t p_base = (b_idx * split_k + sk) * static_cast<int64_t>(M) * N;
    for (int m = 0; m < M; ++m) {
        sRed[warp][lane * 2] = acc0[m]; sRed[warp][lane * 2 + 1] = acc1[m];
        __syncthreads();
        if (tid < 64 && n0 + tid < N) {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) v += sRed[w][tid];
            const int col = n0 + tid;
            if (partial != nullptr) partial[p_base + static_cast<int64_t>(m) * N + col] = v;
            else {
                float ov = alpha * v;
                if constexpr (HAS_C) ov = fmaf(beta, __bfloat162float(Cb[static_cast<int64_t>(m) * ldc + col]), ov);
                Ob[static_cast<int64_t>(m) * ldo + col] = __float2bfloat16(apply_act(ov, softcap, act_kind));
            }
        }
        __syncthreads();
    }
}

// Unified Families 2 & 3 (BF16): 64x32/64x64 2-Stage Split-K & 128x128 3-Stage Ridge MMA
template <int BM, int BN, int STAGES, int THREADS, bool TRANS_A, bool TRANS_B, bool SYM_UPPER, bool HAS_C>
__global__ void __launch_bounds__(THREADS, (THREADS == 256) ? 2 : 4)
sm120_gemm_bf16_mma_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ C, __nv_bfloat16* __restrict__ O, float* __restrict__ partial,
    int32_t M, int32_t N, int32_t K, int32_t split_k, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int64_t ba, int64_t bb, int64_t bc, int64_t bo, float alpha, float beta, float softcap, int32_t act_kind) {
    constexpr int WN_CNT = (THREADS == 256) ? 4 : 2;
    constexpr int WM_TILE = BM / 2, WN_TILE = BN / WN_CNT;
    constexpr int WARP_M16 = WM_TILE / 16, WARP_N16 = WN_TILE / 16;
    const int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int bm = static_cast<int>(blockIdx.y), bn = static_cast<int>(blockIdx.x);
    if constexpr (SYM_UPPER) { if (bm > bn) return; }
    else { swizzle_cta_group_m8(bm, bn, gm, gn); }
    const int m0 = bm * BM, n0 = bn * BN;
    if (m0 >= M || n0 >= N) return;

    const int64_t b_idx = static_cast<int64_t>(blockIdx.z) / split_k;
    const int32_t sk = static_cast<int32_t>(blockIdx.z % split_k);
    const int nk_tot = (K + 31) / 32, kps = (nk_tot + split_k - 1) / split_k;
    const int k_beg = sk * kps * 32, k_end = min(K, (sk + 1) * kps * 32);
    const __nv_bfloat16 *Ab = A + b_idx * ba, *Bb = B + b_idx * bb, *Cb = HAS_C ? (C + b_idx * bc) : nullptr;
    __nv_bfloat16* Ob = O + b_idx * bo;

    __shared__ __align__(128) uint4 sA[STAGES][BM * 4], sB[STAGES][BN * 4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = (WN_CNT == 4) ? (warp >> 2) : (warp >> 1), wn = warp & (WN_CNT - 1);
    float acc[WARP_M16][WARP_N16 * 2][4] = {};

    const int num_k = (k_end > k_beg) ? ((k_end - k_beg + 31) / 32) : 0;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) {
            load_bf16_tile32_smem<BM, THREADS, TRANS_A>(sA[s], Ab, M, k_end, lda, m0, k_beg + s * 32, tid);
            load_bf16_tile32_smem<BN, THREADS, !TRANS_B>(sB[s], Bb, N, k_end, ldb, n0, k_beg + s * 32, tid);
        }
        cp_async_commit();
    }
    for (int kt = 0; kt < num_k; ++kt) {
        const int rd_s = kt % STAGES, wr_kt = kt + (STAGES - 1);
        if (wr_kt < num_k) {
            const int wr_s = wr_kt % STAGES;
            load_bf16_tile32_smem<BM, THREADS, TRANS_A>(sA[wr_s], Ab, M, k_end, lda, m0, k_beg + wr_kt * 32, tid);
            load_bf16_tile32_smem<BN, THREADS, !TRANS_B>(sB[wr_s], Bb, N, k_end, ldb, n0, k_beg + wr_kt * 32, tid);
        }
        cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();
        mma_warp_tile_k2<WARP_M16, WARP_N16, false>(sA[rd_s], sB[rd_s], acc, wm * WM_TILE, wn * WN_TILE, lane);
        __syncthreads();
    }
    if (partial != nullptr) {
        store_warp_tile_partial_f32<WARP_M16, WARP_N16>(acc, partial + (b_idx * split_k + sk) * static_cast<int64_t>(M) * N,
                                                        M, N, m0 + wm * WM_TILE, n0 + wn * WN_TILE, lane >> 2, lane & 3);
    } else {
        store_warp_tile_bf16<WARP_M16, WARP_N16, SYM_UPPER, HAS_C>(acc, Cb, Ob, M, N, ldc, ldo, bm, bn,
                                                                   m0 + wm * WM_TILE, n0 + wn * WN_TILE, lane >> 2, lane & 3,
                                                                   alpha, beta, softcap, act_kind);
    }
}

// Unified Families 2 & 3 (FP8_E4M3): 64x64x64 2-Stage Split-K & 128x128x64 3-Stage Ridge MMA
template <int BM, int BN, int STAGES, int THREADS, bool SYM_UPPER, bool HAS_C>
__global__ void __launch_bounds__(THREADS, (THREADS == 256) ? 2 : 4)
sm120_gemm_fp8_mma_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ sa_ptr, const float* __restrict__ sb_ptr,
    const __nv_bfloat16* __restrict__ C, __nv_bfloat16* __restrict__ O, float* __restrict__ partial,
    int32_t M, int32_t N, int32_t K, int32_t split_k, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    float alpha, float beta, float softcap, int32_t act_kind) {
    constexpr int WN_CNT = (THREADS == 256) ? 4 : 2;
    constexpr int WM_TILE = BM / 2, WN_TILE = BN / WN_CNT;
    constexpr int WARP_M16 = WM_TILE / 16, WARP_N16 = WN_TILE / 16;
    const int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int bm = static_cast<int>(blockIdx.y), bn = static_cast<int>(blockIdx.x);
    if constexpr (SYM_UPPER) { if (bm > bn) return; }
    else { swizzle_cta_group_m8(bm, bn, gm, gn); }
    const int m0 = bm * BM, n0 = bn * BN;
    if (m0 >= M || n0 >= N) return;

    const int32_t sk = static_cast<int32_t>(blockIdx.z);
    const int nk_tot = (K + 63) / 64, kps = (nk_tot + split_k - 1) / split_k;
    const int k_beg = sk * kps * 64, k_end = min(K, (sk + 1) * kps * 64);

    __shared__ __align__(128) uint4 sA[STAGES][BM * 4], sB[STAGES][BN * 4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = (WN_CNT == 4) ? (warp >> 2) : (warp >> 1), wn = warp & (WN_CNT - 1);
    float acc[WARP_M16][WARP_N16 * 2][4] = {};

    const int num_k = (k_end > k_beg) ? ((k_end - k_beg + 63) / 64) : 0;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) {
            load_fp8_tile64_smem<BM, THREADS>(sA[s], A_fp8, M, k_end, lda, m0, k_beg + s * 64, tid);
            load_fp8_tile64_smem<BN, THREADS>(sB[s], B_fp8, N, k_end, ldb, n0, k_beg + s * 64, tid);
        }
        cp_async_commit();
    }
    for (int kt = 0; kt < num_k; ++kt) {
        const int rd_s = kt % STAGES, wr_kt = kt + (STAGES - 1);
        if (wr_kt < num_k) {
            const int wr_s = wr_kt % STAGES;
            load_fp8_tile64_smem<BM, THREADS>(sA[wr_s], A_fp8, M, k_end, lda, m0, k_beg + wr_kt * 64, tid);
            load_fp8_tile64_smem<BN, THREADS>(sB[wr_s], B_fp8, N, k_end, ldb, n0, k_beg + wr_kt * 64, tid);
        }
        cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();
        mma_warp_tile_k2<WARP_M16, WARP_N16, true>(sA[rd_s], sB[rd_s], acc, wm * WM_TILE, wn * WN_TILE, lane);
        __syncthreads();
    }
    const float sc = (sa_ptr ? *sa_ptr : 1.0f) * (sb_ptr ? *sb_ptr : 1.0f);
    if (partial != nullptr) {
        #pragma unroll
        for (int mi = 0; mi < WARP_M16; ++mi)
            #pragma unroll
            for (int nj = 0; nj < WARP_N16 * 2; ++nj)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][nj][q] *= sc;
        store_warp_tile_partial_f32<WARP_M16, WARP_N16>(acc, partial + static_cast<int64_t>(sk) * M * N,
                                                        M, N, m0 + wm * WM_TILE, n0 + wn * WN_TILE, lane >> 2, lane & 3);
    } else {
        store_warp_tile_bf16<WARP_M16, WARP_N16, SYM_UPPER, HAS_C>(acc, C, O, M, N, ldc, ldo, bm, bn,
                                                                   m0 + wm * WM_TILE, n0 + wn * WN_TILE, lane >> 2, lane & 3,
                                                                   alpha * sc, beta, softcap, act_kind);
    }
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t bits) {
    __nv_fp8x2_e4m3 v;
    v.__x = bits;
    return static_cast<float2>(v);
}

// High-BW Skinny Split-K FP8_E4M3 GEMV/GEMM (M <= 16, 1 warp/col, 8 cols/CTA, uint4 streaming)
template <int MAX_M, bool HAS_C>
__global__ void __launch_bounds__(256, 4)
sm120_gemm_skinny_nt_fp8_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const float* __restrict__ sa_ptr, const float* __restrict__ sb_ptr,
    const __nv_bfloat16* __restrict__ C, __nv_bfloat16* __restrict__ O, float* __restrict__ partial,
    int32_t M, int32_t N, int32_t K, int32_t split_k, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    float alpha, float beta, float softcap, int32_t act_kind) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = static_cast<int>(blockIdx.x) * 8 + warp;
    const int32_t sk = static_cast<int32_t>(blockIdx.z);
    const int chunks = (K + 511) / 512, cps = (chunks + split_k - 1) / split_k;
    const int k_beg = sk * cps * 512, k_end = min(K, (sk + 1) * cps * 512);
    const bool fast_a = ((lda & 15) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0);
    const bool fast_b = ((ldb & 15) == 0) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0);

    __shared__ __align__(128) uint4 sA[MAX_M][32];
    float acc[MAX_M] = {};
    const uint8_t* Brow = (col < N) ? (B + static_cast<int64_t>(col) * ldb) : nullptr;
    for (int k0 = k_beg; k0 < k_end; k0 += 512) {
        for (int idx = tid; idx < M * 32; idx += 256) {
            const int m = idx >> 5, c = idx & 31, kg = k0 + c * 16;
            if (fast_a && kg + 15 < k_end) sA[m][c] = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * lda + kg);
            else {
                uint8_t t[16];
                #pragma unroll
                for (int u = 0; u < 16; ++u) t[u] = (kg + u < k_end) ? A[static_cast<int64_t>(m) * lda + kg + u] : 0u;
                sA[m][c] = *reinterpret_cast<const uint4*>(t);
            }
        }
        __syncthreads();
        if (col < N) {
            const int kg = k0 + lane * 16;
            uint4 bv;
            if (fast_b && kg + 15 < k_end) bv = __ldg(reinterpret_cast<const uint4*>(Brow + kg));
            else {
                uint8_t t[16];
                #pragma unroll
                for (int u = 0; u < 16; ++u) t[u] = (kg + u < k_end) ? __ldg(Brow + kg + u) : 0u;
                bv = *reinterpret_cast<const uint4*>(t);
            }
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(&bv);
            const float2 b0 = fp8x2_to_f32x2(bp[0]), b1 = fp8x2_to_f32x2(bp[1]);
            const float2 b2 = fp8x2_to_f32x2(bp[2]), b3 = fp8x2_to_f32x2(bp[3]);
            const float2 b4 = fp8x2_to_f32x2(bp[4]), b5 = fp8x2_to_f32x2(bp[5]);
            const float2 b6 = fp8x2_to_f32x2(bp[6]), b7 = fp8x2_to_f32x2(bp[7]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) if (m < M) {
                const uint4 av = sA[m][lane];
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(&av);
                const float2 a0 = fp8x2_to_f32x2(ap[0]), a1 = fp8x2_to_f32x2(ap[1]);
                const float2 a2 = fp8x2_to_f32x2(ap[2]), a3 = fp8x2_to_f32x2(ap[3]);
                const float2 a4 = fp8x2_to_f32x2(ap[4]), a5 = fp8x2_to_f32x2(ap[5]);
                const float2 a6 = fp8x2_to_f32x2(ap[6]), a7 = fp8x2_to_f32x2(ap[7]);
                acc[m] = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a1.x, b1.x, fmaf(a1.y, b1.y,
                         fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, fmaf(a3.y, b3.y,
                         fmaf(a4.x, b4.x, fmaf(a4.y, b4.y, fmaf(a5.x, b5.x, fmaf(a5.y, b5.y,
                         fmaf(a6.x, b6.x, fmaf(a6.y, b6.y, fmaf(a7.x, b7.x, fmaf(a7.y, b7.y, acc[m]))))))))))))))));
            }
        }
        __syncthreads();
    }
    if (col < N) {
        const float sc = (sa_ptr ? *sa_ptr : 1.0f) * (sb_ptr ? *sb_ptr : 1.0f);
        const int64_t p_off = static_cast<int64_t>(sk) * M * N + col;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) if (m < M) {
            const float v = warp_sum(acc[m]) * sc;
            if (lane == 0) {
                if (partial != nullptr) partial[p_off + static_cast<int64_t>(m) * N] = v;
                else {
                    float ov = alpha * v;
                    if constexpr (HAS_C) ov = fmaf(beta, __bfloat162float(C[static_cast<int64_t>(m) * ldc + col]), ov);
                    O[static_cast<int64_t>(m) * ldo + col] = __float2bfloat16(apply_act(ov, softcap, act_kind));
                }
            }
        }
    }
}

// TileMonoidIR Multi-Way TMA FP8_E4M3 GEMM (UTMALDG.2D + mbarrier + 0-conflict swizzle + QMMA.16832)
// Zero scalar LDG.E.U8, zero OOB branches, zero MUFU.TANH when HAS_EPILOGUE=false, 1 sync per K-tile.
template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, int MIN_CTAS, bool HAS_EPILOGUE, bool HAS_C>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_CTAS)
sm120_gemm_fp8_tma_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const float* __restrict__ sa_ptr,
    const float* __restrict__ sb_ptr,
    const __nv_bfloat16* __restrict__ C,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ partial,
    int32_t M, int32_t N, int32_t K, int32_t split_k,
    int64_t ldc, int64_t ldo,
    float alpha, float beta, float softcap, int32_t act_kind) {
    constexpr int WM_TILE = BM / WARPS_M, WN_TILE = BN / WARPS_N;
    constexpr int WARP_M16 = WM_TILE / 16, WARP_N16 = WN_TILE / 16;
    constexpr int kStageA4 = BM * (BK / 16);
    constexpr int kStageB4 = BN * (BK / 16);
    constexpr uint32_t kTxBytes = static_cast<uint32_t>((BM + BN) * BK);

    const int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int bm = static_cast<int>(blockIdx.y), bn = static_cast<int>(blockIdx.x);
    swizzle_cta_group_m8(bm, bn, gm, gn);
    const int m0 = bm * BM, n0 = bn * BN;
    if (m0 >= M || n0 >= N) return;

    const int32_t sk = static_cast<int32_t>(blockIdx.z);
    const int nk_tot = (K + BK - 1) / BK;
    const int kps = (nk_tot + split_k - 1) / split_k;
    const int kt_beg = sk * kps;
    const int kt_end = (kt_beg + kps < nk_tot) ? (kt_beg + kps) : nk_tot;
    const int num_k = (kt_end > kt_beg) ? (kt_end - kt_beg) : 0;
    const int k_beg = kt_beg * BK;

    extern __shared__ uint8_t smem_raw[];
    uint4* sA = reinterpret_cast<uint4*>(smem_raw);
    uint4* sB = sA + STAGES * kStageA4;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(sB + STAGES * kStageB4);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbar_init(&mbar[s], 1);
    }
    __syncthreads();

    const int preload = (num_k < STAGES - 1) ? num_k : (STAGES - 1);
    if (tid == 0) {
        for (int s = 0; s < preload; ++s) {
            mbar_expect_tx(&mbar[s], kTxBytes);
            tma_load_2d(sA + s * kStageA4, &tmap_a, &mbar[s], k_beg + s * BK, m0);
            tma_load_2d(sB + s * kStageB4, &tmap_b, &mbar[s], k_beg + s * BK, n0);
        }
    }

    float acc[WARP_M16][WARP_N16 * 2][4] = {};
    for (int kt = 0; kt < num_k; ++kt) {
        const int rd_s = kt % STAGES;
        const uint32_t phase = static_cast<uint32_t>((kt / STAGES) & 1);
        mbar_wait_parity(&mbar[rd_s], phase);
        const int wr_kt = kt + (STAGES - 1);
        if (tid == 0 && wr_kt < num_k) {
            const int wr_s = wr_kt % STAGES;
            mbar_expect_tx(&mbar[wr_s], kTxBytes);
            tma_load_2d(sA + wr_s * kStageA4, &tmap_a, &mbar[wr_s], k_beg + wr_kt * BK, m0);
            tma_load_2d(sB + wr_s * kStageB4, &tmap_b, &mbar[wr_s], k_beg + wr_kt * BK, n0);
        }
        mma_warp_tile_fp8_bk<WARP_M16, WARP_N16, BK>(
            sA + rd_s * kStageA4, sB + rd_s * kStageB4, acc, wm * WM_TILE, wn * WN_TILE, lane);
        __syncthreads();
    }

    const float sc = (sa_ptr ? *sa_ptr : 1.0f) * (sb_ptr ? *sb_ptr : 1.0f);
    if (partial != nullptr) {
        #pragma unroll
        for (int mi = 0; mi < WARP_M16; ++mi)
            #pragma unroll
            for (int nj = 0; nj < WARP_N16 * 2; ++nj)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][nj][q] *= sc;
        store_warp_tile_partial_f32<WARP_M16, WARP_N16>(
            acc, partial + static_cast<int64_t>(sk) * M * N, M, N,
            m0 + wm * WM_TILE, n0 + wn * WN_TILE, lane >> 2, lane & 3);
    } else {
        store_warp_tile_bf16_clean<WARP_M16, WARP_N16, HAS_EPILOGUE, HAS_C>(
            acc, C, O, M, N, ldc, ldo, m0 + wm * WM_TILE, n0 + wn * WN_TILE,
            lane >> 2, lane & 3, alpha * sc, beta, softcap, act_kind);
    }
}

struct Tma2dCacheEntry {
    const void* ptr;
    int32_t rows, cols, box_r, box_c;
    int64_t ld;
    CUtensorMap tmap;
    bool valid;
};

static bool build_tma_2d_fp8(
    const void* ptr, int32_t rows, int32_t cols, int64_t ld, int32_t box_r, int32_t box_c, CUtensorMap& out) {
    if (!ptr || rows <= 0 || cols < 16 || ld < cols) return false;
    if (((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0) || ((static_cast<uint64_t>(ld) & 15u) != 0)) return false;
    static Tma2dCacheEntry cache[32]{};
    static int next_slot = 0;
    for (int i = 0; i < 32; ++i) {
        if (cache[i].valid && cache[i].ptr == ptr && cache[i].rows == rows && cache[i].cols == cols
            && cache[i].ld == ld && cache[i].box_r == box_r && cache[i].box_c == box_c) {
            out = cache[i].tmap;
            return true;
        }
    }
    uint64_t gdim[2] = {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)};
    uint64_t gstr[1] = {static_cast<uint64_t>(ld)};
    uint32_t bdim[2] = {static_cast<uint32_t>(box_c), static_cast<uint32_t>(box_r)};
    uint32_t estr[2] = {1u, 1u};
    CUtensorMapSwizzle swz = (box_c == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    CUresult r = cuTensorMapEncodeTiled(
        &out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return false;
    cache[next_slot] = {ptr, rows, cols, box_r, box_c, ld, out, true};
    next_slot = (next_slot + 1) & 31;
    return true;
}

template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, int MIN_CTAS>
static int launch_fp8_tma_way(
    const void* A, const void* B, const float* sa, const float* sb,
    const __nv_bfloat16* C, __nv_bfloat16* O, float* partial,
    int32_t M, int32_t N, int32_t K, int32_t split_k, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    float alpha, float beta, float softcap, int32_t act, bool hc, cudaStream_t st) {
    CUtensorMap ta{}, tb{};
    if (!build_tma_2d_fp8(A, M, K, lda, BM, BK, ta) || !build_tma_2d_fp8(B, N, K, ldb, BN, BK, tb)) return -1;
    constexpr size_t kSmem = static_cast<size_t>(STAGES) * (BM + BN) * BK + static_cast<size_t>(STAGES) * sizeof(uint64_t);
    constexpr int kThreads = WARPS_M * WARPS_N * 32;
    const bool has_ep = (softcap > 0.0f || act != 0);
    const bool use_c = hc && (partial == nullptr);
    dim3 g((N + BN - 1) / BN, (M + BM - 1) / BM, split_k);
    #define LAUNCH_TMA_CFG(EP, HC) do { \
        auto fn = sm120_gemm_fp8_tma_kernel<BM, BN, BK, STAGES, WARPS_M, WARPS_N, MIN_CTAS, EP, HC>; \
        static bool _init = false; \
        if (!_init && kSmem > 48 * 1024) { \
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)); \
            _init = true; \
        } \
        fn<<<g, kThreads, kSmem, st>>>(ta, tb, sa, sb, HC ? C : nullptr, O, partial, M, N, K, split_k, ldc, ldo, alpha, beta, softcap, act); \
    } while (0)
    if (!has_ep && !use_c) { LAUNCH_TMA_CFG(false, false); }
    else if (!has_ep && use_c) { LAUNCH_TMA_CFG(false, true); }
    else if (has_ep && !use_c) { LAUNCH_TMA_CFG(true, false); }
    else { LAUNCH_TMA_CFG(true, true); }
    #undef LAUNCH_TMA_CFG
    return static_cast<int>(cudaGetLastError());
}

void* get_persistent_gemm_scratch(int64_t need_bytes, cudaStream_t st, int64_t* cap_out) {
    static void* s_buf[8] = {};
    static int64_t s_cap[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    if (s_buf[dev] && s_cap[dev] >= need_bytes) { *cap_out = s_cap[dev]; return s_buf[dev]; }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) { *cap_out = s_cap[dev]; return s_buf[dev]; }
    if (s_buf[dev] != nullptr) { *cap_out = s_cap[dev]; return s_buf[dev]; }
    int64_t alloc_b = align_up_i64(std::max<int64_t>(need_bytes, kPersistentScratchBytes), kAlignBytes);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, static_cast<size_t>(alloc_b)) == cudaSuccess) { s_buf[dev] = ptr; s_cap[dev] = alloc_b; }
    *cap_out = s_cap[dev];
    return s_buf[dev];
}

enum GemmFamily : int32_t { FAM_SKINNY_NT = 0, FAM_SKINNY_NN = 1, FAM_MED_64x32 = 2, FAM_MED_64x64 = 3, FAM_RIDGE_128 = 4 };
struct GemmPlan { GemmFamily fam; int32_t split_k; };

inline double eval_bf16_cost_us(int32_t batch, int32_t M, int32_t N, int32_t K, int32_t BM, int32_t BN, int32_t sk) {
    const int64_t total_ctas = static_cast<int64_t>(batch) * ((M + BM - 1) / BM) * ((N + BN - 1) / BN) * sk;
    const int64_t max_per_sm = (total_ctas + 169) / 170;
    const int32_t k_per_sk = (((K + 31) / 32 + sk - 1) / sk) * 32;
    const double t_comp = static_cast<double>(max_per_sm) * (2.0 * BM * BN * k_per_sk) / (218.0e3 / 170.0);
    const double bw_eff = 1.792 * std::min(1.0, static_cast<double>(total_ctas) / 128.0);
    const double bytes_main = 2.0 * batch * (static_cast<double>(M) * K + static_cast<double>(N) * K)
        + (sk > 1 ? 4.0 * batch * sk * static_cast<double>(M) * N : 2.0 * batch * static_cast<double>(M) * N);
    const double t_mem = (bytes_main * 1e-3) / std::max(0.05, bw_eff);
    const double t_red = (sk > 1) ? (((4.0 * sk + 2.0) * batch * static_cast<double>(M) * N * 1e-3) / 1.792 + 2.5) : 0.0;
    return std::max(t_comp, t_mem) + t_red;
}
inline GemmPlan solve_bf16_gemm_plan(int32_t batch, int32_t M, int32_t N, int32_t K, int32_t ta, int32_t tb, int32_t sym, int64_t max_scratch) {
    const int64_t out_f32 = static_cast<int64_t>(batch) * M * N * 4;
    const int32_t max_sk_buf = (out_f32 > 0 && max_scratch >= out_f32 * 2) ? static_cast<int32_t>(std::min<int64_t>(8, max_scratch / out_f32)) : 1;
    if (M <= 16 && !ta && !sym) {
        const int64_t base = static_cast<int64_t>(batch) * (tb ? ((N + 7) / 8) : ((N + 63) / 64));
        const int32_t kblk = tb ? 256 : 32;
        int32_t sk = (base < 256 && K >= (tb ? 512 : 256) && max_sk_buf > 1)
            ? std::min(max_sk_buf, std::min(std::max(1, (K + kblk - 1) / kblk), static_cast<int32_t>((340 + base - 1) / base))) : 1;
        return {tb ? FAM_SKINNY_NT : FAM_SKINNY_NN, std::max(1, sk)};
    }
    const int64_t ctas_128 = static_cast<int64_t>(batch) * ((M + 127) / 128) * ((N + 127) / 128);
    if ((sym && M >= 256) || (M > 256 && N >= 256 && ctas_128 >= 120)) return {FAM_RIDGE_128, 1};
    if (sym) return {FAM_MED_64x64, 1};
    const int32_t sk_lim = std::min(max_sk_buf, std::max(1, (K + 31) / 32));
    GemmPlan best = {FAM_MED_64x64, 1};
    double best_t = 1e30;
    for (int fi = 0; fi < 2; ++fi) {
        const int32_t bn = (fi == 0) ? 32 : 64;
        for (int32_t sk = 1; sk <= sk_lim; ++sk) {
            double t = eval_bf16_cost_us(batch, M, N, K, 64, bn, sk);
            if (t < best_t) { best_t = t; best = {(fi == 0) ? FAM_MED_64x32 : FAM_MED_64x64, sk}; }
        }
    }
    return best;
}

template <bool TRANS>
__global__ void sm120_absmax_bf16_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ amax_out, int32_t R, int32_t K, int64_t ld) {
    float mx = 0.0f;
    const bool fast_vec = (!TRANS) && (ld == K) && ((reinterpret_cast<uintptr_t>(src) & 15) == 0);
    const int64_t numel = static_cast<int64_t>(R) * K;
    if (fast_vec) {
        const int64_t n8 = numel >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            uint4 v = sv[i];
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(b[q]); mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y))); }
        }
        if (blockIdx.x == 0) for (int64_t i = (n8 << 3) + threadIdx.x; i < numel; i += blockDim.x) mx = fmaxf(mx, fabsf(__bfloat162float(src[i])));
    } else {
        for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < numel; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int32_t r = static_cast<int32_t>(idx / K), k = static_cast<int32_t>(idx % K);
            mx = fmaxf(mx, fabsf(__bfloat162float(src[TRANS ? (static_cast<int64_t>(k) * ld + r) : (static_cast<int64_t>(r) * ld + k)])));
        }
    }
    block_max_pos_atomic(mx, amax_out);
}

template <bool TRANS>
__global__ void sm120_quantize_bf16_to_fp8_po2_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst,
    const float* __restrict__ amax_in, float* __restrict__ scale_out, int32_t R, int32_t K, int32_t K_pad, int64_t ld) {
    const float sc = po2_gauge_scale(*amax_in), inv_sc = 1.0f / sc;
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = sc;
    const bool fast_vec = (!TRANS) && (K == K_pad) && (ld == K_pad) && ((K_pad & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(src) & 15) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 7) == 0);
    if (fast_vec) {
        const int64_t n8 = (static_cast<int64_t>(R) * K_pad) >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint2* dv = reinterpret_cast<uint2*>(dst);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            uint4 v = sv[i];
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
            float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]), f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
            uint16_t p0 = pack_e4m3x2(f0.x * inv_sc, f0.y * inv_sc), p1 = pack_e4m3x2(f1.x * inv_sc, f1.y * inv_sc);
            uint16_t p2 = pack_e4m3x2(f2.x * inv_sc, f2.y * inv_sc), p3 = pack_e4m3x2(f3.x * inv_sc, f3.y * inv_sc);
            dv[i] = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16), static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        }
        return;
    }
    const int64_t pairs = static_cast<int64_t>(R) * (K_pad >> 1);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < pairs; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t r = static_cast<int32_t>(idx / (K_pad >> 1)), k = static_cast<int32_t>((idx % (K_pad >> 1)) << 1);
        auto rd = [&](int32_t kk) -> float {
            if (kk >= K) return 0.0f;
            return __bfloat162float(src[TRANS ? (static_cast<int64_t>(kk) * ld + r) : (static_cast<int64_t>(r) * ld + kk)]) * inv_sc;
        };
        reinterpret_cast<uint16_t*>(dst)[idx] = pack_e4m3x2(rd(k), rd(k + 1));
    }
}

template <int MODE>
__global__ void sm120_ns_prep_norm_kernel(
    const __nv_bfloat16* __restrict__ g, __nv_bfloat16* __restrict__ buf, const float* __restrict__ gnsq,
    float* __restrict__ norm_sq, float mom, float max_gn, int64_t numel) {
    const float clip = compute_clip_scale(gnsq, max_gn);
    float acc = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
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
    const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ buf, const float* __restrict__ norm_sq,
    const float* __restrict__ gnsq, __nv_bfloat16* __restrict__ x0, float mom, float max_gn, float eps,
    int32_t M, int32_t N, int32_t N_pad, int32_t transposed) {
    const float clip = compute_clip_scale(gnsq, max_gn), inv_n = 1.0f / (sqrtf(fmaxf(*norm_sq, 0.0f)) + eps);
    const int64_t tot = static_cast<int64_t>(M) * N_pad;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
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
    __nv_bfloat16* __restrict__ dst, __nv_bfloat16* __restrict__ grad, const __nv_bfloat16* __restrict__ x_fin,
    float decay, float step_sc, int32_t M, int32_t N, int32_t N_pad, int32_t transposed) {
    const int64_t tot = static_cast<int64_t>(M) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t r = static_cast<int32_t>(idx / N), c = static_cast<int32_t>(idx % N);
        const int64_t di = transposed ? (static_cast<int64_t>(c) * M + r) : (static_cast<int64_t>(r) * N + c);
        float xv = __bfloat162float(x_fin[static_cast<int64_t>(r) * N_pad + c]);
        if constexpr (IS_UPD) { dst[di] = __float2bfloat16(fmaf(-step_sc, xv, __bfloat162float(dst[di]) * decay)); if constexpr (ZERO_G) grad[di] = __float2bfloat16(0.0f); }
        else dst[di] = __float2bfloat16(xv);
    }
}

struct NSScratchLayout { __nv_bfloat16 *x0, *x1, *a, *b; uint8_t *fp8_a, *fp8_b; float *norm_sq, *amax, *scale; };

inline NSScratchLayout bind_ns_scratch(void* ptr, int32_t Mp, int32_t Np) {
    uint8_t* p = reinterpret_cast<uint8_t*>(ptr);
    const int64_t xb = align_up_i64(static_cast<int64_t>(Mp) * Np * 2, kAlignBytes), ab = align_up_i64(static_cast<int64_t>(Mp) * Mp * 2, kAlignBytes);
    const int64_t fa = align_up_i64(static_cast<int64_t>(Mp) * Np, kAlignBytes), fb = align_up_i64(static_cast<int64_t>(Mp) * Mp, kAlignBytes);
    NSScratchLayout s{};
    s.x0 = reinterpret_cast<__nv_bfloat16*>(p); p += xb; s.x1 = reinterpret_cast<__nv_bfloat16*>(p); p += xb;
    s.a = reinterpret_cast<__nv_bfloat16*>(p); p += ab; s.b = reinterpret_cast<__nv_bfloat16*>(p); p += ab;
    s.fp8_a = p; p += fa; s.fp8_b = p; p += fb;
    float* meta = reinterpret_cast<float*>(p);
    s.norm_sq = meta; s.amax = meta + 1; s.scale = meta + 3;
    return s;
}

void resolve_ns_coeffs(int32_t steps, const float* user_abc, float out[kMaxNSSteps][3]) {
    static const float pe3[3][3] = {{7.49282252f, -20.91639868f, 15.03421161f}, {3.81528045f, -3.12256096f, 0.67222959f}, {2.69008443f, -2.00605884f, 0.45810482f}};
    static const float pe5[5][3] = {{7.49282252f, -20.91639868f, 15.03421161f}, {4.11994231f, -3.47715443f, 0.75562985f}, {3.21602224f, -2.42973236f, 0.50975850f}, {2.19904298f, -1.55580524f, 0.39519118f}, {1.89016945f, -1.27176970f, 0.38158923f}};
    for (int i = 0; i < steps; ++i) {
        const float* src = user_abc ? (user_abc + 3 * i) : (steps == 3 ? pe3[i] : (steps == 5 ? pe5[i] : nullptr));
        out[i][0] = src ? src[0] : 3.4445f; out[i][1] = src ? src[1] : -4.7750f; out[i][2] = src ? src[2] : 2.0315f;
    }
}

cudaError_t run_polar_iters(
    const NSScratchLayout& sc, int32_t M, int32_t N, int32_t Mp, int32_t Np,
    int32_t steps, const float coeffs[kMaxNSSteps][3], int32_t use_fp8, cudaStream_t st, __nv_bfloat16** x_fin) {
    const bool use128 = (M >= 256);
    dim3 g_mm64((M + 63) / 64, (M + 63) / 64, 1), g_mn64((N + 63) / 64, (M + 63) / 64, 1);
    dim3 g_mm128((M + 127) / 128, (M + 127) / 128, 1), g_mn128((N + 127) / 128, (M + 127) / 128, 1);
    __nv_bfloat16 *xc = sc.x0, *xn = sc.x1;
    for (int s = 0; s < steps; ++s) {
        const float a = coeffs[s][0], b = coeffs[s][1], c = coeffs[s][2];
        if (use_fp8) {
            cudaMemsetAsync(sc.amax, 0, 2 * sizeof(float), st);
            int qb = static_cast<int>(std::min<int64_t>(512, (static_cast<int64_t>(M) * Np + 255) / 256));
            sm120_absmax_bf16_kernel<false><<<qb, 256, 0, st>>>(xc, sc.amax, M, Np, Np);
            sm120_quantize_bf16_to_fp8_po2_kernel<false><<<qb, 256, 0, st>>>(xc, sc.fp8_a, sc.amax, sc.scale, M, N, Np, Np);
            if (use128) sm120_gemm_fp8_mma_kernel<128, 128, 3, 256, true, false><<<g_mm128, 256, 0, st>>>(sc.fp8_a, sc.fp8_a, sc.scale, sc.scale, nullptr, sc.a, nullptr, M, M, Np, 1, Np, Np, Mp, Mp, 1.0f, 0.0f, 0.0f, 0);
            else sm120_gemm_fp8_mma_kernel<64, 64, 2, 128, true, false><<<g_mm64, 128, 0, st>>>(sc.fp8_a, sc.fp8_a, sc.scale, sc.scale, nullptr, sc.a, nullptr, M, M, Np, 1, Np, Np, Mp, Mp, 1.0f, 0.0f, 0.0f, 0);
            int ab = static_cast<int>(std::min<int64_t>(512, (static_cast<int64_t>(M) * Mp + 255) / 256));
            sm120_absmax_bf16_kernel<false><<<ab, 256, 0, st>>>(sc.a, sc.amax + 1, M, M, Mp);
            sm120_quantize_bf16_to_fp8_po2_kernel<false><<<ab, 256, 0, st>>>(sc.a, sc.fp8_b, sc.amax + 1, sc.scale + 1, M, M, Mp, Mp);
            if (use128) sm120_gemm_fp8_mma_kernel<128, 128, 3, 256, true, true><<<g_mm128, 256, 0, st>>>(sc.fp8_b, sc.fp8_b, sc.scale + 1, sc.scale + 1, sc.a, sc.b, nullptr, M, M, Mp, 1, Mp, Mp, Mp, Mp, c, b, 0.0f, 0);
            else sm120_gemm_fp8_mma_kernel<64, 64, 2, 128, true, true><<<g_mm64, 128, 0, st>>>(sc.fp8_b, sc.fp8_b, sc.scale + 1, sc.scale + 1, sc.a, sc.b, nullptr, M, M, Mp, 1, Mp, Mp, Mp, Mp, c, b, 0.0f, 0);
        } else if (use128) {
            sm120_gemm_bf16_mma_kernel<128, 128, 3, 256, false, true, true, false><<<g_mm128, 256, 0, st>>>(xc, xc, nullptr, sc.a, nullptr, M, M, N, 1, Np, Np, Mp, Mp, 0, 0, 0, 0, 1.0f, 0.0f, 0.0f, 0);
            sm120_gemm_bf16_mma_kernel<128, 128, 3, 256, false, true, true, true><<<g_mm128, 256, 0, st>>>(sc.a, sc.a, sc.a, sc.b, nullptr, M, M, M, 1, Mp, Mp, Mp, Mp, 0, 0, 0, 0, c, b, 0.0f, 0);
        } else {
            sm120_gemm_bf16_mma_kernel<64, 64, 2, 128, false, true, true, false><<<g_mm64, 128, 0, st>>>(xc, xc, nullptr, sc.a, nullptr, M, M, N, 1, Np, Np, Mp, Mp, 0, 0, 0, 0, 1.0f, 0.0f, 0.0f, 0);
            sm120_gemm_bf16_mma_kernel<64, 64, 2, 128, false, true, true, true><<<g_mm64, 128, 0, st>>>(sc.a, sc.a, sc.a, sc.b, nullptr, M, M, M, 1, Mp, Mp, Mp, Mp, 0, 0, 0, 0, c, b, 0.0f, 0);
        }
        if (use128 && N >= 256) sm120_gemm_bf16_mma_kernel<128, 128, 3, 256, false, false, false, true><<<g_mn128, 256, 0, st>>>(sc.b, xc, xc, xn, nullptr, M, N, M, 1, Mp, Np, Np, Np, 0, 0, 0, 0, 1.0f, a, 0.0f, 0);
        else sm120_gemm_bf16_mma_kernel<64, 64, 2, 128, false, false, false, true><<<g_mn64, 128, 0, st>>>(sc.b, xc, xc, xn, nullptr, M, N, M, 1, Mp, Np, Np, Np, 0, 0, 0, 0, 1.0f, a, 0.0f, 0);
        __nv_bfloat16* t = xc; xc = xn; xn = t;
    }
    *x_fin = xc;
    return cudaGetLastError();
}
// ============================================================================
// CONTRACT 2: StreamingSoftmaxContract with IndexGatherSpec (Gather-GQA)
// ============================================================================
__device__ __forceinline__ int64_t load_slot(const void* ptr, int64_t idx, int is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[idx] : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}
__device__ __forceinline__ bool draft_ok(int q_slot, int kd, int mode, int sb) {
    return (mode == 1) ? (kd <= q_slot) : ((mode == 2) ? ((kd / sb) <= (q_slot / sb)) : true);
}

template <int HEAD_DIM, int BN>
__device__ __forceinline__ void gqa_load_kv(
    __nv_bfloat16* sKV, const __nv_bfloat16* pool, const __nv_bfloat16* draft, const void* ctx_idx, const uint8_t* ctx_val,
    int64_t ps0, int64_t ps1, int64_t ds0, int64_t ds1, int64_t ds2, int64_t ci_s0, int b, int h, int n_len, int base, bool is_draft, int i64, int tid) {
    constexpr int d_vec = HEAD_DIM >> 3;
    for (int idx = tid; idx < BN * d_vec; idx += 128) {
        const int r = idx / d_vec, c8 = idx % d_vec;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < n_len) {
            if (is_draft) v = *reinterpret_cast<const uint4*>(draft + b * ds0 + h * ds1 + (base + r) * ds2 + c8 * 8);
            else { const int64_t p = static_cast<int64_t>(b) * ci_s0 + base + r; if (ctx_val[p] != 0) v = *reinterpret_cast<const uint4*>(pool + load_slot(ctx_idx, p, i64) * ps0 + h * ps1 + c8 * 8); }
        }
        reinterpret_cast<uint4*>(sKV + r * HEAD_DIM)[c8] = v;
    }
}

template <int HEAD_DIM, int BN>
__device__ __forceinline__ void gqa_qk_mma(const __nv_bfloat16* sA, const __nv_bfloat16* sB, float* sRed, int warp, int lane) {
    constexpr int DPW = HEAD_DIM / 4, K16 = DPW / 16, BN8 = BN / 8;
    const int d_off = warp * DPW, gid = lane >> 2, tid4 = lane & 3, a_r = lane & 15, a_c8 = (lane >> 4) * 8;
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

template <int HEAD_DIM, int BN>
__device__ __forceinline__ void gqa_pv_mma(const __nv_bfloat16* sP, const __nv_bfloat16* sV, float rOut[HEAD_DIM / 32][4], int warp, int lane) {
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
    const __nv_bfloat16* __restrict__ q_ptr, const __nv_bfloat16* __restrict__ k_pool, const __nv_bfloat16* __restrict__ v_pool,
    const __nv_bfloat16* __restrict__ k_draft, const __nv_bfloat16* __restrict__ v_draft, const void* __restrict__ ctx_idx,
    const uint8_t* __restrict__ ctx_val, const float* __restrict__ far_bias, __nv_bfloat16* __restrict__ out_ptr, float* __restrict__ lse_ptr,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3, int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2,
    int64_t os0, int64_t os1, int64_t os2, int64_t os3, int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3,
    int64_t ci_s0, int64_t fb_sb, int64_t fb_sh, float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk,
    int32_t k_ctx, int32_t k_base, int32_t k_far, int32_t mask_mode, int32_t sub_blk, int32_t fb_mode, int32_t ctx_i64) {
    constexpr int BN = (HEAD_DIM >= 512) ? 16 : 32, DPW = HEAD_DIM / 4, DN8 = DPW / 8;
    const int b = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), mt = static_cast<int>(blockIdx.z), m_q = G * blk, m0 = mt * 16;
    if (m0 >= m_q) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3, d_off = warp * DPW;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16 *sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw), *sKV = sQ + 16 * HEAD_DIM;
    float* sRed = reinterpret_cast<float*>(sKV + BN * HEAD_DIM);
    __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(sRed + 4 * 16 * BN);
    __shared__ float sM[16], sL[16], sAlpha[16];

    for (int idx = tid; idx < 16 * (HEAD_DIM >> 3); idx += 128) {
        const int r = idx / (HEAD_DIM >> 3), c8 = idx % (HEAD_DIM >> 3), mg = m0 + r;
        uint4 v = (mg < m_q) ? *reinterpret_cast<const uint4*>(q_ptr + b * qs0 + h * qs1 + (mg / blk) * qs2 + (mg % blk) * qs3 + c8 * 8) : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(sQ + r * HEAD_DIM)[c8] = v;
    }
    if (tid < 16) { sM[tid] = kNegInf; sL[tid] = 0.0f; sAlpha[tid] = 1.0f; }
    __syncthreads();

    float rO[DN8][4] = {};
    auto step_tile = [&](int n_len, bool is_draft, int base) {
        gqa_load_kv<HEAD_DIM, BN>(sKV, k_pool, k_draft, ctx_idx, ctx_val, kps0, kps1, kds0, kds1, kds2, ci_s0, b, h, n_len, base, is_draft, ctx_i64, tid);
        __syncthreads(); gqa_qk_mma<HEAD_DIM, BN>(sQ, sKV, sRed, warp, lane); __syncthreads();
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
            float mo = sM[r], mn = fmaxf(mo, mb), al = (mn > -1e20f && mo > -1e20f) ? expf(mo - mn) : 0.0f, lb = 0.0f;
            #pragma unroll
            for (int c = 0; c < BN; ++c) { float p = (rs[c] > -1e20f && mn > -1e20f) ? expf(rs[c] - mn) : 0.0f; lb += p; sP[r * BN + c] = __float2bfloat16(p); }
            sAlpha[r] = al; sL[r] = sL[r] * al + lb; sM[r] = mn;
        }
        __syncthreads();
        const float a0 = sAlpha[gid], a1 = sAlpha[gid + 8];
        #pragma unroll
        for (int d = 0; d < DN8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; rO[d][2] *= a1; rO[d][3] *= a1; }
        gqa_load_kv<HEAD_DIM, BN>(sKV, v_pool, v_draft, ctx_idx, ctx_val, vps0, vps1, vds0, vds1, vds2, ci_s0, b, h, n_len, base, is_draft, ctx_i64, tid);
        __syncthreads(); gqa_pv_mma<HEAD_DIM, BN>(sP, sKV, rO, warp, lane); __syncthreads();
    };
    for (int k0 = 0; k0 < k_ctx; k0 += BN) step_tile(min(BN, k_ctx - k0), false, k0);
    for (int d0 = 0; d0 < blk; d0 += BN) step_tile(min(BN, blk - d0), true, d0);

    auto store_row = [&](int r, int di, float v0, float v1) {
        const int mg = m0 + r; if (mg >= m_q) return;
        const float il = 1.0f / fmaxf(sL[r], 1e-12f);
        *reinterpret_cast<uint32_t*>(out_ptr + b * os0 + h * os1 + (mg / blk) * os2 + (mg % blk) * os3 + d_off + di) = pack_bf16x2(v0 * il, v1 * il);
    };
    #pragma unroll
    for (int d = 0; d < DN8; ++d) { store_row(gid, d * 8 + tid4 * 2, rO[d][0], rO[d][1]); store_row(gid + 8, d * 8 + tid4 * 2, rO[d][2], rO[d][3]); }
    if (tid < 16 && (m0 + tid) < m_q) { int mg = m0 + tid; lse_ptr[b * ls0 + h * ls1 + (mg / blk) * ls2 + (mg % blk) * ls3] = sM[tid] + logf(fmaxf(sL[tid], 1e-12f)); }
}

template <int HEAD_DIM>
__global__ void __launch_bounds__(128, 1)
sm120_gather_gqa_bwd_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, const __nv_bfloat16* __restrict__ o_ptr, const __nv_bfloat16* __restrict__ do_ptr, const float* __restrict__ lse_ptr,
    const __nv_bfloat16* __restrict__ k_pool, const __nv_bfloat16* __restrict__ v_pool, const __nv_bfloat16* __restrict__ k_draft, const __nv_bfloat16* __restrict__ v_draft,
    const void* __restrict__ ctx_idx, const uint8_t* __restrict__ ctx_val, const float* __restrict__ far_bias, __nv_bfloat16* __restrict__ dq_ptr,
    float* __restrict__ dkd_f32, float* __restrict__ dvd_f32, float* __restrict__ dfb_ptr, float* __restrict__ dck_ptr, float* __restrict__ dcv_ptr,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3, int64_t os0, int64_t os1, int64_t os2, int64_t os3,
    int64_t dos0, int64_t dos1, int64_t dos2, int64_t dos3, int64_t dqs0, int64_t dqs1, int64_t dqs2, int64_t dqs3,
    int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3, int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2,
    int64_t dcks0, int64_t dcks1, int64_t dcvs0, int64_t dcvs1, int64_t ci_s0, int64_t fb_sb, int64_t fb_sh,
    float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk, int32_t k_ctx, int32_t k_base, int32_t k_far,
    int32_t mask_mode, int32_t sub_blk, int32_t fb_mode, int32_t ctx_i64, int32_t need_ctx_grad) {
    constexpr int BN = (HEAD_DIM >= 512) ? 16 : 32, DPW = HEAD_DIM / 4, DN8 = DPW / 8, BNK16 = BN / 16;
    const int b = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), mt = static_cast<int>(blockIdx.z), m_q = G * blk, m0 = mt * 16;
    if (m0 >= m_q) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3, d_off = warp * DPW, v_r = lane & 15, v_c8 = (lane >> 4) * 8;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16 *sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw), *sDO = sQ + 16 * HEAD_DIM, *sKV = sDO + 16 * HEAD_DIM;
    float* sRed = reinterpret_cast<float*>(sKV + BN * HEAD_DIM);
    __nv_bfloat16 *sP = reinterpret_cast<__nv_bfloat16*>(sRed + 4 * 16 * BN), *sDS = sP + 16 * BN;
    float* sDP = reinterpret_cast<float*>(sDS + 16 * BN);
    __shared__ float sLSE[16], sDelta[16];

    for (int idx = tid; idx < 16 * (HEAD_DIM >> 3); idx += 128) {
        const int r = idx / (HEAD_DIM >> 3), c8 = idx % (HEAD_DIM >> 3), mg = m0 + r;
        uint4 vq = make_uint4(0, 0, 0, 0), vdo = make_uint4(0, 0, 0, 0);
        if (mg < m_q) { int gi = mg / blk, bi = mg % blk; vq = *reinterpret_cast<const uint4*>(q_ptr + b * qs0 + h * qs1 + gi * qs2 + bi * qs3 + c8 * 8); vdo = *reinterpret_cast<const uint4*>(do_ptr + b * dos0 + h * dos1 + gi * dos2 + bi * dos3 + c8 * 8); }
        reinterpret_cast<uint4*>(sQ + r * HEAD_DIM)[c8] = vq; reinterpret_cast<uint4*>(sDO + r * HEAD_DIM)[c8] = vdo;
    }
    if (tid < 16) {
        int mg = m0 + tid;
        if (mg < m_q) {
            int gi = mg / blk, bi = mg % blk;
            sLSE[tid] = lse_ptr[b * ls0 + h * ls1 + gi * ls2 + bi * ls3];
            float dl = 0.0f;
            const __nv_bfloat16 *orow = o_ptr + b * os0 + h * os1 + gi * os2 + bi * os3, *dorow = do_ptr + b * dos0 + h * dos1 + gi * dos2 + bi * dos3;
            for (int d = 0; d < HEAD_DIM; ++d) dl = fmaf(__bfloat162float(orow[d]), __bfloat162float(dorow[d]), dl);
            sDelta[tid] = dl;
        } else { sLSE[tid] = 0.0f; sDelta[tid] = 0.0f; }
    }
    __syncthreads();

    float rDQ[DN8][4] = {};
    auto step_bwd = [&](int n_len, bool is_draft, int base) {
        gqa_load_kv<HEAD_DIM, BN>(sKV, v_pool, v_draft, ctx_idx, ctx_val, vps0, vps1, vds0, vds1, vds2, ci_s0, b, h, n_len, base, is_draft, ctx_i64, tid);
        __syncthreads(); gqa_qk_mma<HEAD_DIM, BN>(sDO, sKV, sRed, warp, lane); __syncthreads();
        for (int idx = tid; idx < 16 * BN; idx += 128) sDP[idx] = sRed[idx] + sRed[16 * BN + idx] + sRed[32 * BN + idx] + sRed[48 * BN + idx];
        __syncthreads();
        gqa_load_kv<HEAD_DIM, BN>(sKV, k_pool, k_draft, ctx_idx, ctx_val, kps0, kps1, kds0, kds1, kds2, ci_s0, b, h, n_len, base, is_draft, ctx_i64, tid);
        __syncthreads(); gqa_qk_mma<HEAD_DIM, BN>(sQ, sKV, sRed, warp, lane); __syncthreads();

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
                p = expf(sv - sLSE[r]); ds = p * (sDP[idx] - sDelta[r]);
                if (!is_draft && fb_mode != 0 && dfb_ptr != nullptr) {
                    int kn = base + c;
                    if (fb_mode == 1) atomicAdd(dfb_ptr + b * fb_sb + (h * G + gi) * fb_sh + kn, ds);
                    else if (fb_mode == 2 && kn >= k_base && (kn - k_base) < k_far) atomicAdd(dfb_ptr + b * fb_sb + (kn - k_base), ds);
                }
            }
            sP[idx] = __float2bfloat16(p); sDS[idx] = __float2bfloat16(ds * scale);
        }
        __syncthreads();
        gqa_pv_mma<HEAD_DIM, BN>(sDS, sKV, rDQ, warp, lane);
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
                pack_t(sDS, dsa0, dsa1, dsa2, dsa3); pack_t(sP, pa0, pa1, pa2, pa3);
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
                        atomicAdd(dkd_f32 + o, k0); atomicAdd(dkd_f32 + o + 1, k1); atomicAdd(dvd_f32 + o, v0); atomicAdd(dvd_f32 + o + 1, v1);
                    } else if (dck_ptr && dcv_ptr) {
                        int64_t p = static_cast<int64_t>(b) * ci_s0 + base + rl;
                        if (ctx_val[p] != 0) {
                            int64_t sl = load_slot(ctx_idx, p, ctx_i64), ok = sl * dcks0 + h * dcks1 + d_off + di, ov = sl * dcvs0 + h * dcvs1 + d_off + di;
                            atomicAdd(dck_ptr + ok, k0); atomicAdd(dck_ptr + ok + 1, k1); atomicAdd(dcv_ptr + ov, v0); atomicAdd(dcv_ptr + ov + 1, v1);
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
        const int mg = m0 + r; if (mg >= m_q) return;
        *reinterpret_cast<uint32_t*>(dq_ptr + b * dqs0 + h * dqs1 + (mg / blk) * dqs2 + (mg % blk) * dqs3 + d_off + di) = pack_bf16x2(v0, v1);
    };
    #pragma unroll
    for (int d = 0; d < DN8; ++d) { store_dq(gid, d * 8 + tid4 * 2, rDQ[d][0], rDQ[d][1]); store_dq(gid + 8, d * 8 + tid4 * 2, rDQ[d][2], rDQ[d][3]); }
}
__global__ void sm120_cast_draft_kv_grad_kernel(
    const float* __restrict__ dkd_f, const float* __restrict__ dvd_f, __nv_bfloat16* __restrict__ dkd, __nv_bfloat16* __restrict__ dvd,
    int64_t dkds0, int64_t dkds1, int64_t dkds2, int64_t dvds0, int64_t dvds1, int64_t dvds2, int32_t nb, int32_t h_kv, int32_t blk, int32_t D) {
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
// CONTRACT 3: ChunkedOnlineLSEContract (3-Stage 128x64 High-BW Streaming CE)
// ============================================================================
inline int choose_lm_v_chunk(int32_t N, int32_t D, int32_t V) {
    (void)D;
    int vc = (N > 1024) ? 2048 : ((N > 512) ? 4096 : ((N > 256) ? 8192 : 16384));
    if (vc > V) vc = align_up_i32(V, 64);
    return max(64, vc);
}
__global__ void __launch_bounds__(256, 2)
sm120_lm_chunk_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ H, const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ w_chunk, float* __restrict__ tile_m, float* __restrict__ tile_l,
    int32_t N, int32_t D, int32_t V, int32_t v0, int32_t v_len, int32_t v_chunk, int32_t num_bn, float softcap) {
    constexpr int STAGES = 3;
    const int bm = static_cast<int>(blockIdx.x), bn = static_cast<int>(blockIdx.y), m0 = bm * 128, n0 = bn * 64;
    if (m0 >= N || n0 >= v_len) return;
    __shared__ __align__(128) uint4 sA[STAGES][128 * 4], sB[STAGES][64 * 4];
    __shared__ float sRowM[128][2], sRowL[128][2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3, wm = warp >> 1, wn = warp & 1;
    const __nv_bfloat16* Wc = W + static_cast<int64_t>(v0) * D;
    const int32_t v_rem = V - v0;

    float acc[2][4][4] = {};
    const int num_k = (D + 31) / 32;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) { load_bf16_tile32_smem<128, 256, false>(sA[s], H, N, D, D, m0, s * 32, tid); load_bf16_tile32_smem<64, 256, false>(sB[s], Wc, v_rem, D, D, n0, s * 32, tid); }
        cp_async_commit();
    }
    for (int kt = 0; kt < num_k; ++kt) {
        const int rd_s = kt % STAGES, wr_kt = kt + (STAGES - 1);
        if (wr_kt < num_k) {
            const int wr_s = wr_kt % STAGES;
            load_bf16_tile32_smem<128, 256, false>(sA[wr_s], H, N, D, D, m0, wr_kt * 32, tid);
            load_bf16_tile32_smem<64, 256, false>(sB[wr_s], Wc, v_rem, D, D, n0, wr_kt * 32, tid);
        }
        cp_async_commit(); cp_async_wait<STAGES - 1>(); __syncthreads();
        mma_warp_tile_k2<2, 2, false>(sA[rd_s], sB[rd_s], acc, wm * 32, wn * 32, lane);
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
                if (use_sc) { float t = tanhf(u * inv_sc); u = softcap * t; sc2 = fmaf(-t, t, 1.0f); } else sc2 = 1.0f;
            };
            cap(acc[mi][nj][0], s2[mi][nj][0], ok0); cap(acc[mi][nj][1], s2[mi][nj][1], ok1);
            cap(acc[mi][nj][2], s2[mi][nj][2], ok0); cap(acc[mi][nj][3], s2[mi][nj][3], ok1);
            rm0 = fmaxf(rm0, fmaxf(acc[mi][nj][0], acc[mi][nj][1])); rm1 = fmaxf(rm1, fmaxf(acc[mi][nj][2], acc[mi][nj][3]));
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
            float p00 = (acc[mi][nj][0] > -1e20f) ? expf(acc[mi][nj][0] - tm0) : 0.0f, p01 = (acc[mi][nj][1] > -1e20f) ? expf(acc[mi][nj][1] - tm0) : 0.0f;
            float p10 = (acc[mi][nj][2] > -1e20f) ? expf(acc[mi][nj][2] - tm1) : 0.0f, p11 = (acc[mi][nj][3] > -1e20f) ? expf(acc[mi][nj][3] - tm1) : 0.0f;
            rl0 += p00 + p01; rl1 += p10 + p11;
            if (r0g < N && c0 + 1 < v_chunk) *reinterpret_cast<uint32_t*>(w_chunk + static_cast<int64_t>(r0g) * v_chunk + c0) = pack_bf16x2(p00 * s2[mi][nj][0], p01 * s2[mi][nj][1]);
            if (r1g < N && c0 + 1 < v_chunk) *reinterpret_cast<uint32_t*>(w_chunk + static_cast<int64_t>(r1g) * v_chunk + c0) = pack_bf16x2(p10 * s2[mi][nj][2], p11 * s2[mi][nj][3]);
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
            if (m0 + r0l < N) { tile_m[static_cast<int64_t>(m0 + r0l) * num_bn + bn] = fmaxf(sRowM[r0l][0], sRowM[r0l][1]); tile_l[static_cast<int64_t>(m0 + r0l) * num_bn + bn] = sRowL[r0l][0] + sRowL[r0l][1]; }
            if (m0 + r1l < N) { tile_m[static_cast<int64_t>(m0 + r1l) * num_bn + bn] = fmaxf(sRowM[r1l][0], sRowM[r1l][1]); tile_l[static_cast<int64_t>(m0 + r1l) * num_bn + bn] = sRowL[r1l][0] + sRowL[r1l][1]; }
        }
    }
}
__global__ void sm120_lm_chunk_lse_merge_kernel(
    const float* __restrict__ tm, const float* __restrict__ tl, float* __restrict__ acc_m, float* __restrict__ acc_l,
    float* __restrict__ beta_p, __nv_bfloat16* __restrict__ w_chunk, float* __restrict__ dh_acc,
    int32_t N, int32_t D, int32_t v_len, int32_t v_chunk, int32_t num_bn, int32_t is_first) {
    const int r = static_cast<int>(blockIdx.x), tid = threadIdx.x;
    if (r >= N) return;
    const float *tmr = tm + static_cast<int64_t>(r) * num_bn, *tlr = tl + static_cast<int64_t>(r) * num_bn;
    __shared__ float sm[8], s_alpha, sScale[256];

    float mc = kNegInf;
    for (int b = tid; b < num_bn; b += blockDim.x) mc = fmaxf(mc, tmr[b]);
    mc = warp_max(mc); if ((tid & 31) == 0) sm[tid >> 5] = mc;
    __syncthreads();
    if (tid == 0) { float g = kNegInf; for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]); sm[0] = g; }
    __syncthreads();
    mc = sm[0];

    float lc = 0.0f;
    for (int b = tid; b < num_bn; b += blockDim.x) { float sc = expf(tmr[b] - mc); if (b < 256) sScale[b] = sc; lc += tlr[b] * sc; }
    lc = warp_sum(lc); if ((tid & 31) == 0) sm[tid >> 5] = lc;
    __syncthreads();
    if (tid == 0) {
        float sl = 0.0f; for (int w = 0; w < 8; ++w) sl += sm[w];
        if (is_first) { acc_m[r] = mc; acc_l[r] = sl; beta_p[r] = 1.0f; s_alpha = 0.0f; }
        else { float mo = acc_m[r], mn = fmaxf(mo, mc), al = expf(mo - mn), bt = expf(mc - mn); acc_m[r] = mn; acc_l[r] = acc_l[r] * al + sl * bt; beta_p[r] = bt; s_alpha = al; }
    }
    __syncthreads();

    __nv_bfloat16* wr = w_chunk + static_cast<int64_t>(r) * v_chunk;
    __nv_bfloat162* wr2 = reinterpret_cast<__nv_bfloat162*>(wr);
    for (int c2 = tid; c2 < (v_len >> 1); c2 += blockDim.x) {
        int bn = (c2 << 1) >> 6;
        float sc = (bn < 256) ? sScale[bn] : expf(tmr[bn] - mc);
        float2 fv = __bfloat1622float2(wr2[c2]);
        wr2[c2] = __floats2bfloat162_rn(fv.x * sc, fv.y * sc);
    }
    if ((v_len & 1) && tid == 0) { int bn = (v_len - 1) >> 6; wr[v_len - 1] = __float2bfloat16(__bfloat162float(wr[v_len - 1]) * ((bn < 256) ? sScale[bn] : expf(tmr[bn] - mc))); }
    float* dhr = dh_acc + static_cast<int64_t>(r) * D;
    const float al = s_alpha;
    for (int d = tid; d < D; d += blockDim.x) dhr[d] = is_first ? 0.0f : (dhr[d] * al);
}
__global__ void __launch_bounds__(256, 2)
sm120_lm_chunk_bwd_dh_bf16_kernel(
    const __nv_bfloat16* __restrict__ w_chunk, const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ beta_p, float* __restrict__ dh_acc,
    int32_t N, int32_t D, int32_t V, int32_t v0, int32_t v_len, int32_t v_chunk, int32_t split_k) {
    constexpr int STAGES = 3;
    const int m0 = static_cast<int>(blockIdx.x) * 128, d0 = static_cast<int>(blockIdx.y) * 64, sk = static_cast<int>(blockIdx.z);
    if (m0 >= N || d0 >= D) return;
    const int nk_tot = (v_len + 31) / 32, kps = (nk_tot + split_k - 1) / split_k;
    const int k_beg = sk * kps * 32, k_end = min(v_len, (sk + 1) * kps * 32);
    if (k_beg >= k_end) return;

    __shared__ __align__(128) uint4 sA[STAGES][128 * 4], sB[STAGES][32 * 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int wm = warp >> 1, wn = warp & 1, a_r = lane & 15, a_c = lane >> 4;
    const bool fast_w = ((D & 7) == 0) && ((reinterpret_cast<uintptr_t>(W) & 15) == 0);
    auto load_w32 = [&](uint4* sb, int k0) {
        const int r = tid >> 3, c16 = tid & 7, kg = k0 + r, dg = d0 + c16 * 8;
        uint4* db = &sb[r * 8 + swz128(r, c16)];
        if (fast_w && kg < k_end && v0 + kg < V && dg + 7 < D) cp_async_16B(db, W + static_cast<int64_t>(v0 + kg) * D + dg);
        else { __nv_bfloat16 t[8]; for (int u = 0; u < 8; ++u) t[u] = (kg < k_end && v0 + kg < V && dg + u < D) ? W[static_cast<int64_t>(v0 + kg) * D + dg + u] : __float2bfloat16(0.0f); *db = *reinterpret_cast<const uint4*>(t); }
    };

    float acc[2][4][4] = {};
    const int num_k = (k_end - k_beg + 31) / 32;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) { load_bf16_tile32_smem<128, 256, false>(sA[s], w_chunk, N, k_end, v_chunk, m0, k_beg + s * 32, tid); load_w32(sB[s], k_beg + s * 32); }
        cp_async_commit();
    }
    for (int kt = 0; kt < num_k; ++kt) {
        const int rd_s = kt % STAGES, wr_kt = kt + (STAGES - 1);
        if (wr_kt < num_k) {
            const int wr_s = wr_kt % STAGES;
            load_bf16_tile32_smem<128, 256, false>(sA[wr_s], w_chunk, N, k_end, v_chunk, m0, k_beg + wr_kt * 32, tid);
            load_w32(sB[wr_s], k_beg + wr_kt * 32);
        }
        cp_async_commit(); cp_async_wait<STAGES - 1>(); __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) { int r = wm * 32 + mi * 16 + a_r; ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &sA[rd_s][r * 4 + swz64(r, ks * 2 + a_c)]); }
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                int r = ks * 16 + a_r, c = wn * 4 + np * 2 + a_c;
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, &sB[rd_s][r * 8 + swz128(r, c)]);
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
        if (split_k > 1) atomicAdd(dh_acc + static_cast<int64_t>(r) * D + c, val); else dh_acc[static_cast<int64_t>(r) * D + c] += val;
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
    const float *tpr = tp_p + static_cast<int64_t>(r) * K, *dhr = dh_acc + static_cast<int64_t>(r) * D;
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
        dot = warp_sum(dot); if ((tid & 31) == 0) sm[tid >> 5] = dot;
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
__global__ void sm120_grad_norm_sq_flat_bf16_kernel(const __nv_bfloat16* __restrict__ g, float* __restrict__ out_sq, int64_t numel) {
    float acc = 0.0f;
    const int64_t n8 = numel >> 3;
    const uint4* gv = reinterpret_cast<const uint4*>(g);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 v = gv[i]; const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(b[q]); acc = fmaf(f.x, f.x, fmaf(f.y, f.y, acc)); }
    }
    if (blockIdx.x == 0) for (int64_t i = (n8 << 3) + threadIdx.x; i < numel; i += blockDim.x) { float x = __bfloat162float(g[i]); acc = fmaf(x, x, acc); }
    block_sum_atomic(acc, out_sq);
}
__global__ void sm120_grad_norm_sq_multi_bf16_kernel(
    const uint64_t* __restrict__ g_ptrs, const int64_t* __restrict__ numels, const int32_t* __restrict__ b2t,
    const int64_t* __restrict__ boff, const uint8_t* __restrict__ is_fp32, float* __restrict__ out_sq, int32_t num_blocks) {
    float acc = 0.0f;
    for (int blk = static_cast<int>(blockIdx.x); blk < num_blocks; blk += static_cast<int>(gridDim.x)) {
        const int t = b2t[blk]; const uint64_t gp = g_ptrs[t]; if (!gp) continue;
        const int64_t s = boff[blk], e = min(numels[t], s + kAdamWBlockElems);
        if (is_fp32[t]) { const float* g = reinterpret_cast<const float*>(gp); for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x) acc = fmaf(g[i], g[i], acc); }
        else { const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(gp); for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x) { float x = __bfloat162float(g[i]); acc = fmaf(x, x, acc); } }
    }
    block_sum_atomic(acc, out_sq);
}

template <bool MOM_BF16, bool ZERO_G>
__device__ __forceinline__ void adamw_elem_bf16(
    __nv_bfloat16* p, __nv_bfloat16* g, void* mp, void* vp, int64_t i,
    float clip, float decay, float lr, float b1, float b2, float omb1, float omb2, float eps, float bc1, float bc2) {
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
    __nv_bfloat16* __restrict__ param, __nv_bfloat16* __restrict__ grad, void* __restrict__ mp, void* __restrict__ vp,
    const float* __restrict__ gnsq, float max_gn, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, int64_t numel) {
    const float clip = compute_clip_scale(gnsq, max_gn), decay = 1.0f - lr * wd, omb1 = 1.0f - b1, omb2 = 1.0f - b2;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        adamw_elem_bf16<MOM_BF16, ZERO_G>(param, grad, mp, vp, i, clip, decay, lr, b1, b2, omb1, omb2, eps, bc1, bc2);
}

template <bool MOM_BF16, bool ZERO_G>
__global__ void sm120_fused_adamw_multi_bf16_kernel(
    const uint64_t* __restrict__ p_ptrs, const uint64_t* __restrict__ g_ptrs, const uint64_t* __restrict__ m_ptrs, const uint64_t* __restrict__ v_ptrs,
    const int64_t* __restrict__ numels, const int32_t* __restrict__ b2t, const int64_t* __restrict__ boff, const uint8_t* __restrict__ is_fp32,
    const float* __restrict__ gnsq, float max_gn, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, int32_t num_blocks) {
    const float clip = compute_clip_scale(gnsq, max_gn), decay = 1.0f - lr * wd, omb1 = 1.0f - b1, omb2 = 1.0f - b2;
    for (int blk = static_cast<int>(blockIdx.x); blk < num_blocks; blk += static_cast<int>(gridDim.x)) {
        const int t = b2t[blk]; const uint64_t gp = g_ptrs[t]; if (!gp) continue;
        const int64_t s = boff[blk], e = min(numels[t], s + kAdamWBlockElems);
        if (is_fp32[t]) {
            float *p = reinterpret_cast<float*>(p_ptrs[t]), *g = reinterpret_cast<float*>(gp), *m = reinterpret_cast<float*>(m_ptrs[t]), *v = reinterpret_cast<float*>(v_ptrs[t]);
            for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x) {
                float gv = g[i] * clip, mv = fmaf(b1, m[i], omb1 * gv), vv = fmaf(b2, v[i], omb2 * gv * gv);
                p[i] = fmaf(-lr, (mv * bc1) / (sqrtf(vv * bc2) + eps), p[i] * decay); m[i] = mv; v[i] = vv;
                if constexpr (ZERO_G) g[i] = 0.0f;
            }
        } else {
            for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x)
                adamw_elem_bf16<MOM_BF16, ZERO_G>(reinterpret_cast<__nv_bfloat16*>(p_ptrs[t]), reinterpret_cast<__nv_bfloat16*>(gp),
                    reinterpret_cast<void*>(m_ptrs[t]), reinterpret_cast<void*>(v_ptrs[t]), i, clip, decay, lr, b1, b2, omb1, omb2, eps, bc1, bc2);
        }
    }
}
__global__ void sm120_polyak_ema_multi_bf16_kernel(
    const uint64_t* __restrict__ sh_ptrs, const uint64_t* __restrict__ sr_ptrs, const int64_t* __restrict__ numels,
    const int32_t* __restrict__ b2t, const int64_t* __restrict__ boff, float decay, int32_t num_blocks) {
    const float om = 1.0f - decay;
    for (int blk = static_cast<int>(blockIdx.x); blk < num_blocks; blk += static_cast<int>(gridDim.x)) {
        const int t = b2t[blk];
        __nv_bfloat16* sh = reinterpret_cast<__nv_bfloat16*>(sh_ptrs[t]);
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(sr_ptrs[t]);
        const int64_t s = boff[blk], e = min(numels[t], s + kAdamWBlockElems);
        for (int64_t i = s + threadIdx.x; i < e; i += blockDim.x) sh[i] = __float2bfloat16(fmaf(decay, __bfloat162float(sh[i]), om * __bfloat162float(sr[i])));
    }
}

}  // namespace
// ============================================================================
// C ABI Entrypoints (dlopen / ctypes from sm120_backend.py & sm120_graph_exec.cu)
// ============================================================================
extern "C" {
int64_t sm120_contract_gemm_scratch_bytes(int32_t batch, int32_t M, int32_t N, int32_t K, int32_t ta, int32_t tb, int32_t sym) {
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return 0;
    const GemmPlan plan = solve_bf16_gemm_plan(batch, M, N, K, ta, tb, sym, kMaxSplitKBytes);
    return (plan.split_k <= 1) ? 0 : align_up_i64(static_cast<int64_t>(batch) * plan.split_k * M * N * 4, kAlignBytes);
}
int64_t sm120_muon_ns_scratch_bytes(int32_t rows, int32_t cols) {
    if (rows <= 0 || cols <= 0) return kAlignBytes;
    const int32_t Mp = align_up_i32((rows < cols) ? rows : cols, kPadMultiple), Np = align_up_i32((rows < cols) ? cols : rows, kPadMultiple);
    return 2 * align_up_i64(static_cast<int64_t>(Mp) * Np * 2, kAlignBytes) + 2 * align_up_i64(static_cast<int64_t>(Mp) * Mp * 2, kAlignBytes)
         + align_up_i64(static_cast<int64_t>(Mp) * Np, kAlignBytes) + align_up_i64(static_cast<int64_t>(Mp) * Mp, kAlignBytes) + kAlignBytes;
}
int64_t sm120_lm_head_topk_ce_bwd_scratch_bytes(int32_t N, int32_t D, int32_t V) {
    if (N <= 0 || D <= 0 || V <= 0) return kAlignBytes;
    const int vc = choose_lm_v_chunk(N, D, V), nbn = (vc + 63) / 64;
    return align_up_i64(static_cast<int64_t>(N) * vc * 2, kAlignBytes) + align_up_i64(static_cast<int64_t>(N) * D * 4, kAlignBytes)
         + 2 * align_up_i64(static_cast<int64_t>(N) * nbn * 4, kAlignBytes) + align_up_i64(static_cast<int64_t>(N) * 3 * 4, kAlignBytes);
}
int64_t sm120_draft_gather_gqa_bwd_scratch_bytes(int32_t nb, int32_t h_kv, int32_t blk, int32_t D) {
    return 2 * align_up_i64(static_cast<int64_t>(nb) * h_kv * blk * D * 4, kAlignBytes) + kAlignBytes;
}
int sm120_contract_gemm_bf16_ex(
    const void* A, const void* B, const void* C, void* O, int32_t batch, int32_t M, int32_t N, int32_t K,
    int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo, int64_t ba, int64_t bb, int64_t bc, int64_t bo,
    int32_t ta, int32_t tb, int32_t sym, float alpha, float beta, float softcap, int32_t act,
    void* scratch_ptr, int64_t scratch_bytes, void* stream_ptr) {
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool hc = (C != nullptr && beta != 0.0f);
    GemmPlan plan = solve_bf16_gemm_plan(batch, M, N, K, ta, tb, sym, (scratch_ptr != nullptr) ? scratch_bytes : kMaxSplitKBytes);
    float* partial = nullptr;
    if (plan.split_k > 1) {
        const int64_t need = align_up_i64(static_cast<int64_t>(batch) * plan.split_k * M * N * 4, kAlignBytes);
        if (scratch_ptr != nullptr && scratch_bytes >= need) partial = reinterpret_cast<float*>(scratch_ptr);
        else { int64_t cap = 0; void* p = get_persistent_gemm_scratch(need, st, &cap); if (p && cap >= need) partial = reinterpret_cast<float*>(p); else plan.split_k = 1; }
    }
    const auto *Ap = (const __nv_bfloat16*)A, *Bp = (const __nv_bfloat16*)B, *Cp = (const __nv_bfloat16*)C;
    auto *Op = (__nv_bfloat16*)O;

    if (plan.fam == FAM_SKINNY_NT) {
        dim3 g((N + 7) / 8, 1, batch * plan.split_k);
        #define LSNT(MM, HC) sm120_gemm_skinny_nt_bf16_kernel<MM, HC><<<g, 256, 0, st>>>(Ap, Bp, Cp, Op, partial, M, N, K, plan.split_k, lda, ldb, ldc, ldo, ba, bb, bc, bo, alpha, beta, softcap, act)
        #define DSNT(MM) do { if (hc && !partial) { LSNT(MM, true); } else { LSNT(MM, false); } } while (0)
        if (M == 1) { DSNT(1); } else if (M <= 4) { DSNT(4); } else if (M <= 8) { DSNT(8); } else { DSNT(16); }
        #undef DSNT
        #undef LSNT
    } else if (plan.fam == FAM_SKINNY_NN) {
        dim3 g((N + 63) / 64, 1, batch * plan.split_k);
        #define LSNN(MM, HC) sm120_gemm_skinny_nn_bf16_kernel<MM, HC><<<g, 256, 0, st>>>(Ap, Bp, Cp, Op, partial, M, N, K, plan.split_k, lda, ldb, ldc, ldo, ba, bb, bc, bo, alpha, beta, softcap, act)
        #define DSNN(MM) do { if (hc && !partial) { LSNN(MM, true); } else { LSNN(MM, false); } } while (0)
        if (M == 1) { DSNN(1); } else if (M <= 4) { DSNN(4); } else if (M <= 8) { DSNN(8); } else { DSNN(16); }
        #undef DSNN
        #undef LSNN
    } else if (plan.fam == FAM_RIDGE_128) {
        dim3 g((N + 127) / 128, (M + 127) / 128, batch);
        #define L128(TA, TB, SYM, HC) sm120_gemm_bf16_mma_kernel<128, 128, 3, 256, TA, TB, SYM, HC><<<g, 256, 0, st>>>(Ap, Bp, Cp, Op, nullptr, M, N, K, 1, lda, ldb, ldc, ldo, ba, bb, bc, bo, alpha, beta, softcap, act)
        #define D128H(TA, TB, SYM) do { if (hc) { L128(TA, TB, SYM, true); } else { L128(TA, TB, SYM, false); } } while (0)
        #define D128S(TA, TB) do { if (sym) { D128H(TA, TB, true); } else { D128H(TA, TB, false); } } while (0)
        if (!ta && !tb) { D128S(false, false); } else if (!ta && tb) { D128S(false, true); } else if (ta && !tb) { D128S(true, false); } else { D128S(true, true); }
        #undef D128S
        #undef D128H
        #undef L128
    } else if (plan.fam == FAM_MED_64x32) {
        dim3 g((N + 31) / 32, (M + 63) / 64, batch * plan.split_k);
        #define L32(TA, TB, HC) sm120_gemm_bf16_mma_kernel<64, 32, 2, 128, TA, TB, false, HC><<<g, 128, 0, st>>>(Ap, Bp, Cp, Op, partial, M, N, K, plan.split_k, lda, ldb, ldc, ldo, ba, bb, bc, bo, alpha, beta, softcap, act)
        #define D32H(TA, TB) do { if (hc && !partial) { L32(TA, TB, true); } else { L32(TA, TB, false); } } while (0)
        if (!ta && !tb) { D32H(false, false); } else if (!ta && tb) { D32H(false, true); } else if (ta && !tb) { D32H(true, false); } else { D32H(true, true); }
        #undef D32H
        #undef L32
    } else {
        dim3 g((N + 63) / 64, (M + 63) / 64, batch * plan.split_k);
        #define L64(TA, TB, SYM, HC) sm120_gemm_bf16_mma_kernel<64, 64, 2, 128, TA, TB, SYM, HC><<<g, 128, 0, st>>>(Ap, Bp, Cp, Op, partial, M, N, K, plan.split_k, lda, ldb, ldc, ldo, ba, bb, bc, bo, alpha, beta, softcap, act)
        #define D64H(TA, TB, SYM) do { if (hc && !partial) { L64(TA, TB, SYM, true); } else { L64(TA, TB, SYM, false); } } while (0)
        #define D64S(TA, TB) do { if (sym) { D64H(TA, TB, true); } else { D64H(TA, TB, false); } } while (0)
        if (!ta && !tb) { D64S(false, false); } else if (!ta && tb) { D64S(false, true); } else if (ta && !tb) { D64S(true, false); } else { D64S(true, true); }
        #undef D64S
        #undef D64H
        #undef L64
    }
    if (partial != nullptr) {
        const int64_t work = ((N & 1) == 0) ? (static_cast<int64_t>(batch) * M * (N >> 1)) : (static_cast<int64_t>(batch) * M * N);
        const int rblks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(1024, (work + 255) / 256)));
        if (hc) sm120_splitk_reduce_bf16_kernel<true><<<rblks, 256, 0, st>>>(partial, Cp, Op, batch, M, N, plan.split_k, ldc, ldo, bc, bo, alpha, beta, softcap, act);
        else sm120_splitk_reduce_bf16_kernel<false><<<rblks, 256, 0, st>>>(partial, nullptr, Op, batch, M, N, plan.split_k, ldc, ldo, bc, bo, alpha, beta, softcap, act);
    }
    return static_cast<int>(cudaGetLastError());
}
int sm120_contract_gemm_bf16(
    const void* A, const void* B, const void* C, void* O, int32_t batch, int32_t M, int32_t N, int32_t K,
    int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo, int64_t ba, int64_t bb, int64_t bc, int64_t bo,
    int32_t ta, int32_t tb, int32_t sym, float alpha, float beta, float softcap, int32_t act, void* stream_ptr) {
    return sm120_contract_gemm_bf16_ex(A, B, C, O, batch, M, N, K, lda, ldb, ldc, ldo, ba, bb, bc, bo, ta, tb, sym, alpha, beta, softcap, act, nullptr, 0, stream_ptr);
}
int sm120_contract_gemm_fp8_e4m3_way(
    const void* A, const void* B, const void* sa, const void* sb, const void* C, void* O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int32_t way_id, int32_t split_k_req, float alpha, float beta, float softcap, int32_t act,
    void* scratch_ptr, int64_t scratch_bytes, void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (way_id == 6 && M > 16) return -1;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool hc = (C != nullptr && beta != 0.0f);
    const auto *Ap = (const uint8_t*)A, *Bp = (const uint8_t*)B;
    const auto *sap = (const float*)sa, *sbp = (const float*)sb;
    const auto *Cp = (const __nv_bfloat16*)C; auto *Op = (__nv_bfloat16*)O;

    const int32_t bk_way = (way_id == 6) ? 512 : ((way_id == 3) ? 128 : 64);
    const int64_t out_f32 = static_cast<int64_t>(M) * N * 4;
    const int64_t avail = (scratch_ptr != nullptr) ? scratch_bytes : kMaxSplitKBytes;
    int32_t sk = 1;
    if (split_k_req > 1) {
        sk = split_k_req;
    } else if (split_k_req <= 0) {
        int64_t base_ctas = 1;
        if (way_id == 6) base_ctas = (N + 7) / 8;
        else if (way_id == 0) base_ctas = static_cast<int64_t>((M + 63) / 64) * ((N + 63) / 64);
        else if (way_id == 1) base_ctas = static_cast<int64_t>((M + 127) / 128) * ((N + 63) / 64);
        else if (way_id == 2) base_ctas = static_cast<int64_t>((M + 63) / 64) * ((N + 127) / 128);
        else if (way_id == 4) base_ctas = static_cast<int64_t>((M + 63) / 64) * ((N + 255) / 256);
        else base_ctas = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
        const int32_t target = (way_id == 6) ? 340 : 256;
        const int32_t min_k = (way_id == 6) ? 1024 : 512;
        if (base_ctas < ((way_id == 6) ? 340 : 170) && K >= min_k && out_f32 > 0 && avail >= out_f32 * 2) {
            const int32_t max_sk_mem = static_cast<int32_t>(std::min<int64_t>((way_id == 6) ? 16 : 8, avail / out_f32));
            sk = std::min(max_sk_mem, static_cast<int32_t>((target + base_ctas - 1) / base_ctas));
        }
    }
    if (sk > 1) {
        const int32_t nk_tot = (K + bk_way - 1) / bk_way;
        sk = std::max(1, std::min(sk, nk_tot));
    }
    float* partial = nullptr;
    if (sk > 1) {
        const int64_t need = align_up_i64(static_cast<int64_t>(sk) * out_f32, kAlignBytes);
        if (scratch_ptr != nullptr && scratch_bytes >= need) partial = reinterpret_cast<float*>(scratch_ptr);
        else {
            int64_t cap = 0; void* p = get_persistent_gemm_scratch(need, st, &cap);
            if (p && cap >= need) partial = reinterpret_cast<float*>(p); else sk = 1;
        }
    }

    int rc = -1;
    switch (way_id) {
        case 0: rc = launch_fp8_tma_way<64, 64, 64, 3, 2, 2, 4>(A, B, sap, sbp, Cp, Op, partial, M, N, K, sk, lda, ldb, ldc, ldo, alpha, beta, softcap, act, hc, st); break;
        case 1: rc = launch_fp8_tma_way<128, 64, 64, 3, 2, 2, 2>(A, B, sap, sbp, Cp, Op, partial, M, N, K, sk, lda, ldb, ldc, ldo, alpha, beta, softcap, act, hc, st); break;
        case 2: rc = launch_fp8_tma_way<64, 128, 64, 3, 2, 2, 2>(A, B, sap, sbp, Cp, Op, partial, M, N, K, sk, lda, ldb, ldc, ldo, alpha, beta, softcap, act, hc, st); break;
        case 3: rc = launch_fp8_tma_way<128, 128, 128, 3, 2, 4, 1>(A, B, sap, sbp, Cp, Op, partial, M, N, K, sk, lda, ldb, ldc, ldo, alpha, beta, softcap, act, hc, st); break;
        case 4: rc = launch_fp8_tma_way<64, 256, 64, 4, 2, 4, 1>(A, B, sap, sbp, Cp, Op, partial, M, N, K, sk, lda, ldb, ldc, ldo, alpha, beta, softcap, act, hc, st); break;
        case 5: rc = launch_fp8_tma_way<128, 128, 64, 3, 2, 4, 2>(A, B, sap, sbp, Cp, Op, partial, M, N, K, sk, lda, ldb, ldc, ldo, alpha, beta, softcap, act, hc, st); break;
        case 6: {
            dim3 g((N + 7) / 8, 1, sk);
            #define LFP8G(MM, HC) sm120_gemm_skinny_nt_fp8_kernel<MM, HC><<<g, 256, 0, st>>>(Ap, Bp, sap, sbp, Cp, Op, partial, M, N, K, sk, lda, ldb, ldc, ldo, alpha, beta, softcap, act)
            #define DFP8G(MM) do { if (hc && !partial) { LFP8G(MM, true); } else { LFP8G(MM, false); } } while (0)
            if (M == 1) { DFP8G(1); } else if (M <= 4) { DFP8G(4); } else if (M <= 8) { DFP8G(8); } else { DFP8G(16); }
            #undef DFP8G
            #undef LFP8G
            rc = static_cast<int>(cudaGetLastError());
            break;
        }
        default: rc = -1; break;
    }
    if (rc < 0) return rc;
    if (partial != nullptr) {
        const int64_t work = ((N & 1) == 0) ? (static_cast<int64_t>(M) * (N >> 1)) : (static_cast<int64_t>(M) * N);
        const int rblks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(1024, (work + 255) / 256)));
        if (hc) sm120_splitk_reduce_bf16_kernel<true><<<rblks, 256, 0, st>>>(partial, Cp, Op, 1, M, N, sk, ldc, ldo, 0, 0, alpha, beta, softcap, act);
        else sm120_splitk_reduce_bf16_kernel<false><<<rblks, 256, 0, st>>>(partial, nullptr, Op, 1, M, N, sk, ldc, ldo, 0, 0, alpha, beta, softcap, act);
        return static_cast<int>(cudaGetLastError());
    }
    return rc;
}

int sm120_contract_gemm_fp8_e4m3_ex(
    const void* A, const void* B, const void* sa, const void* sb, const void* C, void* O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int32_t sym, float alpha, float beta, float softcap, int32_t act, void* scratch_ptr, int64_t scratch_bytes, void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool hc = (C != nullptr && beta != 0.0f);
    const auto *Ap = (const uint8_t*)A, *Bp = (const uint8_t*)B;
    const auto *sap = (const float*)sa, *sbp = (const float*)sb;
    const auto *Cp = (const __nv_bfloat16*)C; auto *Op = (__nv_bfloat16*)O;

    // High-occupancy FP8 GEMV fast path (M <= 16: saturates all 170 SMs via 1 warp/col + optional Split-K)
    if (!sym && M <= 16) {
        int rc = sm120_contract_gemm_fp8_e4m3_way(
            A, B, sa, sb, C, O, M, N, K, lda, ldb, ldc, ldo, 6, 0,
            alpha, beta, softcap, act, scratch_ptr, scratch_bytes, stream_ptr);
        if (rc >= 0) return rc;
    }

    // Fast path: Blackwell SM120 TMA Multi-Way QMMA.16832 (0 scalar LDG, 0 OOB branches, 1 sync/K)
    if (!sym && (((reinterpret_cast<uintptr_t>(A) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
        && ((lda & 15) == 0) && ((ldb & 15) == 0) && K >= 16)) {
        const int64_t ctas_128x128 = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
        const int64_t ctas_64x128  = static_cast<int64_t>((M + 63) / 64)   * ((N + 127) / 128);
        const int64_t ctas_128x64  = static_cast<int64_t>((M + 127) / 128) * ((N + 63) / 64);
        const int64_t ctas_64x256  = static_cast<int64_t>((M + 63) / 64)   * ((N + 255) / 256);
        const int64_t ctas_64x64   = static_cast<int64_t>((M + 63) / 64)   * ((N + 63) / 64);
        int32_t way = 0;
        int32_t sk = 1;
        if (M >= 512 && N >= 512 && ctas_128x128 >= 170) {
            way = (K >= 256) ? 3 : 5;  // 128x128x128 3-stage 128B TMA or 128x128x64 3-stage TMA
        } else if (N >= 2 * M && ctas_64x256 >= 170) {
            way = 4;  // 64x256x64 4-stage TMA
        } else if (ctas_64x128 >= 170 && N >= M) {
            way = 2;  // 64x128x64 3-stage TMA (2 CTAs/SM, saturates all 170 SMs with sk=1)
        } else if (ctas_128x64 >= 170 && M > N) {
            way = 1;  // 128x64x64 3-stage TMA (2 CTAs/SM)
        } else {
            // Sub-170-CTA regime (e.g., M=256, N=4096 -> ctas_64x128=128): pair with Split-K to saturate all 170 SMs!
            way = (N >= M && ctas_64x128 >= 32) ? 2 : ((M > N && ctas_128x64 >= 32) ? 1 : 0);
            const int64_t base_ctas = (way == 2) ? ctas_64x128 : ((way == 1) ? ctas_128x64 : ctas_64x64);
            if (base_ctas < 170 && K >= 512) {
                const int64_t out_f32 = static_cast<int64_t>(M) * N * 4;
                const int64_t avail = (scratch_ptr != nullptr) ? scratch_bytes : kMaxSplitKBytes;
                const int32_t max_sk = (out_f32 > 0 && avail >= out_f32 * 2) ? static_cast<int32_t>(std::min<int64_t>(8, avail / out_f32)) : 1;
                sk = std::max(1, std::min(max_sk, std::min(std::max(1, (K + 63) / 64), static_cast<int32_t>((256 + base_ctas - 1) / base_ctas))));
            }
        }
        int rc = sm120_contract_gemm_fp8_e4m3_way(
            A, B, sa, sb, C, O, M, N, K, lda, ldb, ldc, ldo, way, sk,
            alpha, beta, softcap, act, scratch_ptr, scratch_bytes, stream_ptr);
        if (rc >= 0) return rc;
    }

    const int64_t ctas128 = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
    if ((sym && M >= 256) || (M >= 512 && N >= 512 && ctas128 >= 170)) {
        dim3 g((N + 127) / 128, (M + 127) / 128, 1);
        if (sym && hc) sm120_gemm_fp8_mma_kernel<128, 128, 3, 256, true, true><<<g, 256, 0, st>>>(Ap, Bp, sap, sbp, Cp, Op, nullptr, M, N, K, 1, lda, ldb, ldc, ldo, alpha, beta, softcap, act);
        else if (sym) sm120_gemm_fp8_mma_kernel<128, 128, 3, 256, true, false><<<g, 256, 0, st>>>(Ap, Bp, sap, sbp, nullptr, Op, nullptr, M, N, K, 1, lda, ldb, ldc, ldo, alpha, beta, softcap, act);
        else if (hc) sm120_gemm_fp8_mma_kernel<128, 128, 3, 256, false, true><<<g, 256, 0, st>>>(Ap, Bp, sap, sbp, Cp, Op, nullptr, M, N, K, 1, lda, ldb, ldc, ldo, alpha, beta, softcap, act);
        else sm120_gemm_fp8_mma_kernel<128, 128, 3, 256, false, false><<<g, 256, 0, st>>>(Ap, Bp, sap, sbp, nullptr, Op, nullptr, M, N, K, 1, lda, ldb, ldc, ldo, alpha, beta, softcap, act);
        return static_cast<int>(cudaGetLastError());
    }
    const int64_t base64 = static_cast<int64_t>((M + 63) / 64) * ((N + 63) / 64);
    int32_t sk = 1; float* partial = nullptr;
    if (!sym && base64 < 170 && K >= 512) {
        const int64_t out_f32 = static_cast<int64_t>(M) * N * 4, avail = (scratch_ptr != nullptr) ? scratch_bytes : kMaxSplitKBytes;
        const int32_t max_sk = (out_f32 > 0 && avail >= out_f32 * 2) ? static_cast<int32_t>(std::min<int64_t>(8, avail / out_f32)) : 1;
        sk = std::min(max_sk, std::min(std::max(1, (K + 63) / 64), static_cast<int32_t>((340 + base64 - 1) / base64)));
        if (sk > 1) {
            const int64_t need = align_up_i64(static_cast<int64_t>(sk) * out_f32, kAlignBytes);
            if (scratch_ptr != nullptr && scratch_bytes >= need) partial = reinterpret_cast<float*>(scratch_ptr);
            else { int64_t cap = 0; void* p = get_persistent_gemm_scratch(need, st, &cap); if (p && cap >= need) partial = reinterpret_cast<float*>(p); else sk = 1; }
        }
    }
    dim3 g((N + 63) / 64, (M + 63) / 64, sk);
    if (sym && hc) sm120_gemm_fp8_mma_kernel<64, 64, 2, 128, true, true><<<g, 128, 0, st>>>(Ap, Bp, sap, sbp, Cp, Op, nullptr, M, N, K, 1, lda, ldb, ldc, ldo, alpha, beta, softcap, act);
    else if (sym) sm120_gemm_fp8_mma_kernel<64, 64, 2, 128, true, false><<<g, 128, 0, st>>>(Ap, Bp, sap, sbp, nullptr, Op, nullptr, M, N, K, 1, lda, ldb, ldc, ldo, alpha, beta, softcap, act);
    else if (hc && !partial) sm120_gemm_fp8_mma_kernel<64, 64, 2, 128, false, true><<<g, 128, 0, st>>>(Ap, Bp, sap, sbp, Cp, Op, nullptr, M, N, K, 1, lda, ldb, ldc, ldo, alpha, beta, softcap, act);
    else sm120_gemm_fp8_mma_kernel<64, 64, 2, 128, false, false><<<g, 128, 0, st>>>(Ap, Bp, sap, sbp, nullptr, Op, partial, M, N, K, sk, lda, ldb, ldc, ldo, alpha, beta, softcap, act);
    if (partial != nullptr) {
        const int64_t work = ((N & 1) == 0) ? (static_cast<int64_t>(M) * (N >> 1)) : (static_cast<int64_t>(M) * N);
        const int rblks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(1024, (work + 255) / 256)));
        if (hc) sm120_splitk_reduce_bf16_kernel<true><<<rblks, 256, 0, st>>>(partial, Cp, Op, 1, M, N, sk, ldc, ldo, 0, 0, alpha, beta, softcap, act);
        else sm120_splitk_reduce_bf16_kernel<false><<<rblks, 256, 0, st>>>(partial, nullptr, Op, 1, M, N, sk, ldc, ldo, 0, 0, alpha, beta, softcap, act);
    }
    return static_cast<int>(cudaGetLastError());
}
int sm120_contract_gemm_fp8_e4m3(
    const void* A, const void* B, const void* sa, const void* sb, const void* C, void* O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo, int32_t sym, float alpha, float beta, void* stream_ptr) {
    return sm120_contract_gemm_fp8_e4m3_ex(A, B, sa, sb, C, O, M, N, K, lda, ldb, ldc, ldo, sym, alpha, beta, 0.0f, 0, nullptr, 0, stream_ptr);
}
int sm120_contract_gemm_bf16_to_fp8_e4m3(
    const void* A, const void* B, const void* C, void* O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int32_t ta, int32_t tb, int32_t sym, float alpha, float beta, float softcap, int32_t act, void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int32_t Kp = align_up_i32(K, 64);
    const int64_t ab = align_up_i64(static_cast<int64_t>(M) * Kp, kAlignBytes), bb = align_up_i64(static_cast<int64_t>(N) * Kp, kAlignBytes), need = ab + bb + kAlignBytes;
    int64_t cap = 0; void* buf = get_persistent_gemm_scratch(need, st, &cap);
    if (!buf || cap < need) return sm120_contract_gemm_bf16(A, B, C, O, 1, M, N, K, lda, ldb, ldc, ldo, 0, 0, 0, 0, ta, tb, sym, alpha, beta, softcap, act, stream_ptr);
    uint8_t *fa = reinterpret_cast<uint8_t*>(buf), *fb = fa + ab;
    float* meta = reinterpret_cast<float*>(fb + bb);
    cudaMemsetAsync(meta, 0, 2 * sizeof(float), st);
    const int ba_blk = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(512, (static_cast<int64_t>(M) * Kp + 255) / 256)));
    const int bb_blk = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(512, (static_cast<int64_t>(N) * Kp + 255) / 256)));
    const auto *Ap = (const __nv_bfloat16*)A, *Bp = (const __nv_bfloat16*)B;
    if (ta) { sm120_absmax_bf16_kernel<true><<<ba_blk, 256, 0, st>>>(Ap, meta, M, K, lda); sm120_quantize_bf16_to_fp8_po2_kernel<true><<<ba_blk, 256, 0, st>>>(Ap, fa, meta, meta + 2, M, K, Kp, lda); }
    else { sm120_absmax_bf16_kernel<false><<<ba_blk, 256, 0, st>>>(Ap, meta, M, K, lda); sm120_quantize_bf16_to_fp8_po2_kernel<false><<<ba_blk, 256, 0, st>>>(Ap, fa, meta, meta + 2, M, K, Kp, lda); }
    if (!tb) { sm120_absmax_bf16_kernel<true><<<bb_blk, 256, 0, st>>>(Bp, meta + 1, N, K, ldb); sm120_quantize_bf16_to_fp8_po2_kernel<true><<<bb_blk, 256, 0, st>>>(Bp, fb, meta + 1, meta + 3, N, K, Kp, ldb); }
    else { sm120_absmax_bf16_kernel<false><<<bb_blk, 256, 0, st>>>(Bp, meta + 1, N, K, ldb); sm120_quantize_bf16_to_fp8_po2_kernel<false><<<bb_blk, 256, 0, st>>>(Bp, fb, meta + 1, meta + 3, N, K, Kp, ldb); }
    return sm120_contract_gemm_fp8_e4m3_ex(fa, fb, meta + 2, meta + 3, C, O, M, N, Kp, Kp, Kp, ldc, ldo, sym, alpha, beta, softcap, act, reinterpret_cast<uint8_t*>(buf) + need, cap - need, stream_ptr);
}

static int launch_ns_core(
    void* dst_ptr, void* grad_ptr, void* buf_ptr, const void* gnsq, void* scratch_ptr, int64_t scratch_bytes,
    int32_t rows, int32_t cols, int32_t steps, const void* coeffs_abc, float lr, float momentum, float wd,
    float rms_scale, float max_gn, float eps, int32_t nesterov, int32_t zero_g, int32_t use_fp8, bool is_update, void* stream_ptr) {
    if (rows <= 0 || cols <= 0) return 0;
    if (steps <= 0 || steps > kMaxNSSteps || !dst_ptr || !grad_ptr || (is_update && !buf_ptr) || !scratch_ptr || scratch_bytes < sm120_muon_ns_scratch_bytes(rows, cols))
        return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int32_t tr = (rows > cols) ? 1 : 0, M = tr ? cols : rows, N = tr ? rows : cols;
    const int32_t Mp = align_up_i32(M, kPadMultiple), Np = align_up_i32(N, kPadMultiple);
    const NSScratchLayout sc = bind_ns_scratch(scratch_ptr, Mp, Np);
    cudaMemsetAsync(sc.norm_sq, 0, sizeof(float), st);
    const int64_t tot = static_cast<int64_t>(rows) * cols;
    int blks = static_cast<int>(std::min<int64_t>(512, (tot + 255) / 256)), pblks = static_cast<int>(std::min<int64_t>(512, (static_cast<int64_t>(M) * Np + 255) / 256));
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
    float coeffs[kMaxNSSteps][3]; resolve_ns_coeffs(steps, reinterpret_cast<const float*>(coeffs_abc), coeffs);
    __nv_bfloat16* x_fin = nullptr;
    cudaError_t err = run_polar_iters(sc, M, N, Mp, Np, steps, coeffs, use_fp8, st, &x_fin);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (!is_update) sm120_ns_finish_kernel<false, false><<<blks, 256, 0, st>>>((__nv_bfloat16*)dst_ptr, nullptr, x_fin, 1.0f, 1.0f, M, N, Np, tr);
    else {
        const float eff_rms = (rms_scale > 0.0f) ? rms_scale : (sqrtf(fmaxf(1.0f, static_cast<float>(rows) / static_cast<float>(cols))) * 0.2f);
        const float decay = 1.0f - lr * wd, step_sc = lr * eff_rms;
        if (zero_g) sm120_ns_finish_kernel<true, true><<<blks, 256, 0, st>>>((__nv_bfloat16*)dst_ptr, (__nv_bfloat16*)grad_ptr, x_fin, decay, step_sc, M, N, Np, tr);
        else sm120_ns_finish_kernel<true, false><<<blks, 256, 0, st>>>((__nv_bfloat16*)dst_ptr, (__nv_bfloat16*)grad_ptr, x_fin, decay, step_sc, M, N, Np, tr);
    }
    return static_cast<int>(cudaGetLastError());
}
int sm120_polar_express_bf16(const void* g_ptr, void* out_ptr, void* scratch_ptr, int64_t scratch_bytes, int32_t rows, int32_t cols, int32_t steps, const void* coeffs_abc, float eps, int32_t use_fp8, void* stream_ptr) {
    return launch_ns_core(out_ptr, const_cast<void*>(g_ptr), nullptr, nullptr, scratch_ptr, scratch_bytes, rows, cols, steps, coeffs_abc, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, eps, 0, 0, use_fp8, false, stream_ptr);
}
int sm120_fused_muon_ns_step_bf16(
    void* param_ptr, void* grad_ptr, void* buf_ptr, const void* global_gnsq, void* scratch_ptr, int64_t scratch_bytes,
    int32_t rows, int32_t cols, int32_t steps, const void* coeffs_abc, float lr, float momentum, float weight_decay,
    float rms_scale, float max_grad_norm, float eps, int32_t nesterov, int32_t zero_grad_after, int32_t use_fp8, void* stream_ptr) {
    return launch_ns_core(param_ptr, grad_ptr, buf_ptr, global_gnsq, scratch_ptr, scratch_bytes, rows, cols, steps, coeffs_abc, lr, momentum, weight_decay, rms_scale, max_grad_norm, eps, nesterov, zero_grad_after, use_fp8, true, stream_ptr);
}
int sm120_fused_muon_ns_batched_bf16(
    const uint64_t* p_host, const uint64_t* g_host, const uint64_t* b_host, const int32_t* rows_host, const int32_t* cols_host, int32_t num_tensors,
    const void* gnsq, void* scratch_ptr, int64_t scratch_bytes, int32_t steps, const void* coeffs_abc, float lr, float momentum, float wd,
    float rms_scale, float max_gn, float eps, int32_t nesterov, int32_t zero_g, int32_t use_fp8, void* stream_ptr) {
    for (int32_t i = 0; i < num_tensors; ++i) {
        if (!g_host[i]) continue;
        int rc = sm120_fused_muon_ns_step_bf16((void*)p_host[i], (void*)g_host[i], (void*)b_host[i], gnsq, scratch_ptr, scratch_bytes, rows_host[i], cols_host[i], steps, coeffs_abc, lr, momentum, wd, rms_scale, max_gn, eps, nesterov, zero_g, use_fp8, stream_ptr);
        if (rc != 0) return rc;
    }
    return 0;
}
int sm120_draft_gather_gqa_fwd_bf16(
    const void* q, const void* kp, const void* vp, const void* kd, const void* vd, const void* ci, const void* cv, const void* fb, void* out, void* lse, void* scratch, int64_t scratch_b,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3, int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2, int64_t os0, int64_t os1, int64_t os2, int64_t os3,
    int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3, int64_t ci_s0, int64_t fb_sb, int64_t fb_sh,
    float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk, int32_t D, int32_t k_ctx, int32_t k_base, int32_t k_far, int32_t mm, int32_t sb, int32_t fbm, int32_t ci64, void* stream_ptr) {
    (void)scratch; (void)scratch_b;
    if (nb <= 0 || h_kv <= 0 || G <= 0 || blk <= 0) return 0;
    dim3 grid(nb, h_kv, (G * blk + 15) / 16);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int esb = (sb < 1) ? 1 : sb;
    #define LGF(HD) do { constexpr int BNT = ((HD) >= 512) ? 16 : 32; constexpr size_t SMB = (16 * (HD) + BNT * (HD)) * 2 + 4 * 16 * BNT * 4 + 16 * BNT * 2 + 256; static bool _i = false; if (!_i && SMB > 48 * 1024) { cudaFuncSetAttribute(sm120_gather_gqa_fwd_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB); _i = true; } sm120_gather_gqa_fwd_kernel<HD><<<grid, 128, SMB, st>>>((const __nv_bfloat16*)q, (const __nv_bfloat16*)kp, (const __nv_bfloat16*)vp, (const __nv_bfloat16*)kd, (const __nv_bfloat16*)vd, ci, (const uint8_t*)cv, (const float*)fb, (__nv_bfloat16*)out, (float*)lse, qs0, qs1, qs2, qs3, kps0, kps1, vps0, vps1, kds0, kds1, kds2, vds0, vds1, vds2, os0, os1, os2, os3, ls0, ls1, ls2, ls3, ci_s0, fb_sb, fb_sh, scale, nb, h_kv, G, blk, k_ctx, k_base, k_far, mm, esb, fbm, ci64); } while (0)
    if (D == 64) { LGF(64); } else if (D == 128) { LGF(128); } else if (D == 256) { LGF(256); } else if (D == 512) { LGF(512); } else return static_cast<int>(cudaErrorInvalidValue);
    #undef LGF
    return static_cast<int>(cudaGetLastError());
}
int sm120_draft_gather_gqa_bwd_bf16(
    const void* q, const void* o, const void* g_o, const void* lse, const void* kp, const void* vp, const void* kd, const void* vd,
    const void* ci, const void* cv, const void* fb, void* dq, void* dkd, void* dvd, void* dfb, void* dck, void* dcv, void* scratch, int64_t scratch_b,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3, int64_t os0, int64_t os1, int64_t os2, int64_t os3,
    int64_t dos0, int64_t dos1, int64_t dos2, int64_t dos3, int64_t dqs0, int64_t dqs1, int64_t dqs2, int64_t dqs3,
    int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3, int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2,
    int64_t dkds0, int64_t dkds1, int64_t dkds2, int64_t dvds0, int64_t dvds1, int64_t dvds2,
    int64_t dcks0, int64_t dcks1, int64_t dcvs0, int64_t dcvs1, int64_t ci_s0, int64_t fb_sb, int64_t fb_sh,
    float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk, int32_t D, int32_t k_ctx, int32_t k_base, int32_t k_far, int32_t mm, int32_t sb, int32_t fbm, int32_t ci64, int32_t ncg, void* stream_ptr) {
    if (nb <= 0 || h_kv <= 0 || G <= 0 || blk <= 0) return 0;
    const int64_t kv_b = align_up_i64(static_cast<int64_t>(nb) * h_kv * blk * D * 4, kAlignBytes);
    if (!scratch || scratch_b < 2 * kv_b) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    float *dkd_f = reinterpret_cast<float*>(scratch), *dvd_f = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + kv_b);
    cudaMemsetAsync(scratch, 0, static_cast<size_t>(2 * kv_b), st);
    dim3 grid(nb, h_kv, (G * blk + 15) / 16);
    const int esb = (sb < 1) ? 1 : sb;
    #define LGB(HD) do { constexpr int BNT = ((HD) >= 512) ? 16 : 32; constexpr size_t SMB = (32 * (HD) + BNT * (HD)) * 2 + 5 * 16 * BNT * 4 + 2 * 16 * BNT * 2 + 256; static bool _i = false; if (!_i && SMB > 48 * 1024) { cudaFuncSetAttribute(sm120_gather_gqa_bwd_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB); _i = true; } sm120_gather_gqa_bwd_kernel<HD><<<grid, 128, SMB, st>>>((const __nv_bfloat16*)q, (const __nv_bfloat16*)o, (const __nv_bfloat16*)g_o, (const float*)lse, (const __nv_bfloat16*)kp, (const __nv_bfloat16*)vp, (const __nv_bfloat16*)kd, (const __nv_bfloat16*)vd, ci, (const uint8_t*)cv, (const float*)fb, (__nv_bfloat16*)dq, dkd_f, dvd_f, (float*)dfb, (float*)dck, (float*)dcv, qs0, qs1, qs2, qs3, os0, os1, os2, os3, dos0, dos1, dos2, dos3, dqs0, dqs1, dqs2, dqs3, ls0, ls1, ls2, ls3, kps0, kps1, vps0, vps1, kds0, kds1, kds2, vds0, vds1, vds2, dcks0, dcks1, dcvs0, dcvs1, ci_s0, fb_sb, fb_sh, scale, nb, h_kv, G, blk, k_ctx, k_base, k_far, mm, esb, fbm, ci64, ncg); } while (0)
    if (D == 64) { LGB(64); } else if (D == 128) { LGB(128); } else if (D == 256) { LGB(256); } else if (D == 512) { LGB(512); } else return static_cast<int>(cudaErrorInvalidValue);
    #undef LGB
    int cblks = static_cast<int>(std::min<int64_t>(512, (static_cast<int64_t>(nb) * h_kv * blk * D + 255) / 256));
    sm120_cast_draft_kv_grad_kernel<<<cblks, 256, 0, st>>>(dkd_f, dvd_f, (__nv_bfloat16*)dkd, (__nv_bfloat16*)dvd, dkds0, dkds1, dkds2, dvds0, dvds1, dvds2, nb, h_kv, blk, D);
    return static_cast<int>(cudaGetLastError());
}
int sm120_lm_head_topk_ce_bwd_bf16(
    const void* h_ptr, const void* w_ptr, const void* tids_ptr, const void* tprobs_ptr, const void* row_w_ptr,
    void* tok_ce_ptr, void* d_hidden_ptr, void* lse_out_ptr, void* scratch_ptr, int64_t scratch_bytes,
    int32_t N, int32_t D, int32_t V, int32_t K, float softcap, int32_t tids_is_i64, void* stream_ptr) {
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
    const int n_m = (N + 127) / 128, n_d = (D + 63) / 64, sk = max(1, min(8, (340 + max(1, n_m * n_d) - 1) / max(1, n_m * n_d)));
    for (int v0 = 0, is_first = 1; v0 < V; v0 += vc, is_first = 0) {
        const int v_len = min(vc, V - v0), nbn = (v_len + 63) / 64, esk = min(sk, max(1, (v_len + 31) / 32));
        sm120_lm_chunk_fwd_bf16_kernel<<<dim3(n_m, nbn), 256, 0, st>>>((const __nv_bfloat16*)h_ptr, (const __nv_bfloat16*)w_ptr, w_chunk, tile_m, tile_l, N, D, V, v0, v_len, vc, nbn, softcap);
        sm120_lm_chunk_lse_merge_kernel<<<N, 256, 0, st>>>(tile_m, tile_l, acc_m, acc_l, beta, w_chunk, dh_acc, N, D, v_len, vc, nbn, is_first);
        sm120_lm_chunk_bwd_dh_bf16_kernel<<<dim3(n_m, n_d, esk), 256, 0, st>>>(w_chunk, (const __nv_bfloat16*)w_ptr, beta, dh_acc, N, D, V, v0, v_len, vc, esk);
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
int sm120_grad_norm_sq_multi_bf16(const void* g_ptrs, const void* numels, const void* b2t, const void* boff, const void* is_fp32, void* out_sq, int32_t num_tensors, int32_t num_blocks, void* stream_ptr) {
    if (!out_sq) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(out_sq, 0, sizeof(float), st);
    if (num_tensors <= 0 || num_blocks <= 0) return 0;
    sm120_grad_norm_sq_multi_bf16_kernel<<<min(num_blocks, 680), 256, 0, st>>>((const uint64_t*)g_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (float*)out_sq, num_blocks);
    return static_cast<int>(cudaGetLastError());
}
int sm120_fused_adamw_flat_bf16(void* param, void* grad, void* m, void* v, const void* gnsq, float max_gn, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, int32_t mom_bf16, int32_t zero_g, int64_t numel, void* stream_ptr) {
    if (numel <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    int blks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(1360, (numel + 255) / 256)));
    if (!mom_bf16 && !zero_g) sm120_fused_adamw_flat_bf16_kernel<false, false><<<blks, 256, 0, st>>>((__nv_bfloat16*)param, (__nv_bfloat16*)grad, m, v, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, numel);
    else if (!mom_bf16) sm120_fused_adamw_flat_bf16_kernel<false, true><<<blks, 256, 0, st>>>((__nv_bfloat16*)param, (__nv_bfloat16*)grad, m, v, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, numel);
    else if (!zero_g) sm120_fused_adamw_flat_bf16_kernel<true, false><<<blks, 256, 0, st>>>((__nv_bfloat16*)param, (__nv_bfloat16*)grad, m, v, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, numel);
    else sm120_fused_adamw_flat_bf16_kernel<true, true><<<blks, 256, 0, st>>>((__nv_bfloat16*)param, (__nv_bfloat16*)grad, m, v, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, numel);
    return static_cast<int>(cudaGetLastError());
}
int sm120_fused_adamw_multi_bf16(const void* p_ptrs, const void* g_ptrs, const void* m_ptrs, const void* v_ptrs, const void* numels, const void* b2t, const void* boff, const void* is_fp32, const void* gnsq, float max_gn, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, int32_t mom_bf16, int32_t zero_g, int32_t num_tensors, int32_t num_blocks, void* stream_ptr) {
    if (num_tensors <= 0 || num_blocks <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    int blks = min(num_blocks, 680);
    if (!mom_bf16 && !zero_g) sm120_fused_adamw_multi_bf16_kernel<false, false><<<blks, 256, 0, st>>>((const uint64_t*)p_ptrs, (const uint64_t*)g_ptrs, (const uint64_t*)m_ptrs, (const uint64_t*)v_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, num_blocks);
    else if (!mom_bf16) sm120_fused_adamw_multi_bf16_kernel<false, true><<<blks, 256, 0, st>>>((const uint64_t*)p_ptrs, (const uint64_t*)g_ptrs, (const uint64_t*)m_ptrs, (const uint64_t*)v_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, num_blocks);
    else if (!zero_g) sm120_fused_adamw_multi_bf16_kernel<true, false><<<blks, 256, 0, st>>>((const uint64_t*)p_ptrs, (const uint64_t*)g_ptrs, (const uint64_t*)m_ptrs, (const uint64_t*)v_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, num_blocks);
    else sm120_fused_adamw_multi_bf16_kernel<true, true><<<blks, 256, 0, st>>>((const uint64_t*)p_ptrs, (const uint64_t*)g_ptrs, (const uint64_t*)m_ptrs, (const uint64_t*)v_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, (const uint8_t*)is_fp32, (const float*)gnsq, max_gn, lr, b1, b2, eps, wd, bc1, bc2, num_blocks);
    return static_cast<int>(cudaGetLastError());
}
int sm120_polyak_ema_multi_bf16(const void* sh_ptrs, const void* sr_ptrs, const void* numels, const void* b2t, const void* boff, float decay, int32_t num_tensors, int32_t num_blocks, void* stream_ptr) {
    if (num_tensors <= 0 || num_blocks <= 0) return 0;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    sm120_polyak_ema_multi_bf16_kernel<<<min(num_blocks, 680), 256, 0, st>>>((const uint64_t*)sh_ptrs, (const uint64_t*)sr_ptrs, (const int64_t*)numels, (const int32_t*)b2t, (const int64_t*)boff, decay, num_blocks);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
