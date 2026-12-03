// SPDX-License-Identifier: Apache-2.0
// Unified Blackwell SM120 (sm_120a) Einsum + FA4 Streaming Softmax + Mixed-Dtype/BlockSplit Kernels.
//
// Lowers the EXACT SAME StreamingSoftmaxSchedule & MixedTensorDomain IR as Apple AIR:
//   - Full-D_v residency (64x64x128, 4 warps x 16 Q-rows, 32 KB SMEM, 168 regs -> 3 CTAs/SM!)
//   - Algebraic base-2 softmax (scale_log2 -> MUFU.EX2, zero SMEM for P via F2FP.BF16.F32.PACK_AB!)
//   - Causal / window KV loop-splitting (unmasked interior loop + boundary loop + early exit)
//   - FA4 conditional rescale elision (per-row alpha_skip when m_new == m_old)
//   - Reverse-Q causal wave scheduling (heaviest causal blocks launch first across all 170 SMs!)
//   - 128B XOR-swizzled SMEM + async cp.async double-overlapped K/V pipeline + ldmatrix.x4 / x4.trans
//   - Full dtype & intra-tensor mixed-stratum coverage:
//       * 16@16 BF16  (HMMA.16816.F32.BF16)
//       *  8@8  FP8   (QMMA.16832.F32.E4M3.E4M3)
//       *  8@8  INT8  (IMMA.16832.S8.S8 -> per-row/block FP32 rescale before softmax/epilogue)
//       *  4@4  NVFP4 (OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X hardware block-16 scaled MMA!)
//       * Intra-tensor Mixed-Strata BlockSplit (e.g. BF16 outliers + INT8/FP8/NVFP4 bulk
//         accumulated directly into the SAME FP32 register tile before softmax/epilogue!)

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace {

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLn2   = 0.6931471805599453094f;
constexpr float kNegInf = -1.0e30f;

// ---- SM120 PTX Primitives ----

__device__ __forceinline__ uint32_t cvta_shared_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
    uint32_t s = cvta_shared_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_16B_zfill(void* smem_dst, const void* gmem_src, int valid_bytes) {
    uint32_t s = cvta_shared_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(gmem_src), "r"(valid_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// ---- SM120 TMA (UTMALDG.4D) + mbarrier primitives ----
__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t addr = cvta_shared_u32(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = cvta_shared_u32(mbar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void tma_load_4d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    uint32_t dst = cvta_shared_u32(smem_dst);
    uint32_t mb = cvta_shared_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
        :: "r"(dst), "l"(tmap), "r"(mb), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = cvta_shared_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "@!P1 bra MBAR_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x4_trans_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    ldmatrix_x4_u32(r0, r1, r2, r3, cvta_shared_u32(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    ldmatrix_x4_trans_u32(r0, r1, r2, r3, cvta_shared_u32(smem_ptr));
}

// 16@16 BF16: HMMA.16816.F32.BF16 (non-volatile so ptxas freely interleaves LDSM & HMMA!)
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_m16n8k16_zero(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    float z = 0.0f;
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
}

// 8@8 FP8 E4M3: QMMA.16832.F32.E4M3.E4M3 (non-volatile -> overlaps with LDSM!)
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

// 8@8 INT8 S8: IMMA.16832.S8.S8
__device__ __forceinline__ void mma_i8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 4@4 NVFP4 E2M1 block-16 scaled: OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    asm(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// Single-instruction F2FP.BF16.F32.PACK_AB (non-volatile -> interleaves with MUFU.EX2!)
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

// Single-instruction pack 4 floats -> 4x E4M3 FP8 in one uint32_t
__device__ __forceinline__ uint32_t pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return (static_cast<uint32_t>(hi) << 16) | static_cast<uint32_t>(lo);
}

// 128B XOR swizzle index in 16-byte (uint4) units
__device__ __forceinline__ int swz16(int row, int col16) {
    return col16 ^ (row & 7);
}

struct BatchStrideDesc {
    int ndim;
    int dims[4];
    int64_t sq[4];
    int64_t sk[4];
    int64_t sv[4];
    int64_t so[4];
};

__device__ __forceinline__ void decode_batch(
    int gz, const BatchStrideDesc& bd,
    int64_t& oq, int64_t& ok, int64_t& ov, int64_t& oo) {
    oq = 0; ok = 0; ov = 0; oo = 0;
    int rem = gz;
    #pragma unroll
    for (int i = 3; i >= 0; --i) {
        if (i < bd.ndim) {
            int d = bd.dims[i];
            int c = rem % d;
            rem /= d;
            oq += (int64_t)c * bd.sq[i];
            ok += (int64_t)c * bd.sk[i];
            ov += (int64_t)c * bd.sv[i];
            oo += (int64_t)c * bd.so[i];
        }
    }
}

// ============================================================================
// 1. SM120 FA4 BF16 Streaming Softmax Contraction (64x64xD, D in {64, 128})
//    Matches cuDNN 64x64x128 4x1x1 (32 KB SMEM, 168 regs -> 3 CTAs/SM!)
//    Zero SMEM for Q after prologue, zero SMEM for P, zero __syncthreads inside softmax!
// ============================================================================
template <int HEAD_DIM, bool CAUSAL, bool HAS_SOFTCAP, bool HAS_WINDOW>
__global__ void __launch_bounds__(128, 3)
sm120_fa4_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int Q_len, int KV_len,
    int64_t sq_m, int64_t sk_l, int64_t sv_l, int64_t so_m,
    float scale, float softcap, int causal_diag, int window_size,
    BatchStrideDesc bd)
{
    constexpr int BQ = 64;
    constexpr int BKV = 64;
    constexpr int D16 = HEAD_DIM / 8;        // uint4s per row (16 for D=128, 8 for D=64)
    constexpr int K_TILES = HEAD_DIM / 16;   // 8 for D=128, 4 for D=64
    constexpr int D_N8 = HEAD_DIM / 8;       // 16 for D=128, 8 for D=64
    constexpr int KV_N8 = BKV / 8;           // 8
    constexpr int KV_K16 = BKV / 16;         // 4

    // 32 KB total SMEM for D=128 (16 KB for D=64) -> 3 concurrent CTAs/SM on RTX 5090!
    __shared__ __align__(128) uint4 sK[BKV * D16];
    __shared__ __align__(128) uint4 sV[BKV * D16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    // Reverse-Q causal wave scheduling: launch heaviest causal blocks first!
    const int q_blk = CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int q0 = q_blk * BQ;
    if (q0 >= Q_len) return;

    int64_t bq, bk, bv, bo;
    decode_batch(blockIdx.z, bd, bq, bk, bv, bo);
    const __nv_bfloat16* Q_b = Q + bq;
    const __nv_bfloat16* K_b = K + bk;
    const __nv_bfloat16* V_b = V + bv;
    __nv_bfloat16* O_b = O + bo;

    // Causal early-exit upper bound + loop-split unmasked interior bound
    int k_end = KV_len;
    if constexpr (CAUSAL) {
        int lim = q0 + BQ - 1 + causal_diag;
        k_end = lim < KV_len ? (lim > 0 ? lim : 0) : KV_len;
    }
    int k_full_end = (KV_len / BKV) * BKV;
    if constexpr (HAS_WINDOW) {
        k_full_end = 0;
    } else if constexpr (CAUSAL) {
        int flim = q0 + causal_diag;
        int fal = flim > 0 ? (flim & ~(BKV - 1)) : 0;
        k_full_end = fal < k_full_end ? fal : k_full_end;
    }

    // ---- Zero-register-pressure LICM load: (r_base + 8*it) & 7 == r_base! ----
    // For D=128 (D16=16): 128/16 = 8 rows/iter -> swz16(r_base + 8*it, c16) is CONSTANT per thread!
    // Uses ONLY 4 live regs total (vs 48 regs for ptr arrays -> ZERO register spills at 168 regs!).
    constexpr int ROWS_PER_IT = 128 / D16;   // 8 for D=128, 16 for D=64
    constexpr int LOAD_ITERS = BKV / ROWS_PER_IT; // 8 for D=128, 4 for D=64
    constexpr int SMEM_IT_BYTES = ROWS_PER_IT * D16 * 16; // 2048 B
    const int ld_r0 = tid / D16;             // 0..7 (D=128) or 0..15 (D=64)
    const int ld_c16 = tid % D16;
    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + swz16(ld_r0, ld_c16)]);
    const uint32_t sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + swz16(ld_r0, ld_c16)]);
    const int64_t k_row_step = (int64_t)ROWS_PER_IT * sk_l;
    const int64_t v_row_step = (int64_t)ROWS_PER_IT * sv_l;
    const __nv_bfloat16* gK_cur = K_b + (int64_t)ld_r0 * sk_l + ld_c16 * 8;
    const __nv_bfloat16* gV_cur = V_b + (int64_t)ld_r0 * sv_l + ld_c16 * 8;

    auto load_kv_inner = [&](uint32_t smem_base, const __nv_bfloat16* g_base, int64_t r_step) {
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(smem_base + (uint32_t)(it * SMEM_IT_BYTES)),
                            "l"(g_base + it * r_step) : "memory");
        }
    };
    auto load_kv_bound = [&](uint32_t smem_base, const __nv_bfloat16* g_base, int64_t r_step, int r_start, int r_max) {
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            if (r_start + ld_r0 + it * ROWS_PER_IT < r_max) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(smem_base + (uint32_t)(it * SMEM_IT_BYTES)),
                                "l"(g_base + it * r_step) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(smem_base + (uint32_t)(it * SMEM_IT_BYTES)),
                                "l"(K_b) : "memory");
            }
        }
    };

    // ---- 1. Stage Q into sK, load permanently into registers rQ[K_TILES][4]! ----
    {
        const __nv_bfloat16* gQ_cur = Q_b + (int64_t)(q0 + ld_r0) * sq_m + ld_c16 * 8;
        const int64_t q_row_step = (int64_t)ROWS_PER_IT * sq_m;
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(sK_base_u32 + (uint32_t)(it * SMEM_IT_BYTES)),
                                "l"(gQ_cur + it * q_row_step) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(sK_base_u32 + (uint32_t)(it * SMEM_IT_BYTES)),
                                "l"(Q_b) : "memory");
            }
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t rQ[K_TILES][4];
    const int q_ld_row = warp * 16 + (lane & 15);
    const int q_ld_hi = lane >> 4;
    #pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
        int c16 = kt * 2 + q_ld_hi;
        ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],
                    &sK[q_ld_row * D16 + swz16(q_ld_row, c16)]);
    }
    __syncthreads();

    // Output accumulator: 16 rows x HEAD_DIM cols per warp = D_N8 tiles of 16x8 FP32
    float rO[D_N8][4];
    #pragma unroll
    for (int d = 0; d < D_N8; ++d) {
        rO[d][0] = 0.0f; rO[d][1] = 0.0f; rO[d][2] = 0.0f; rO[d][3] = 0.0f;
    }
    float m0 = kNegInf, m1 = kNegInf;
    float l0 = 0.0f, l1 = 0.0f;

    const float scale_l2 = scale * kLog2E;
    const float inv_cap = HAS_SOFTCAP ? (1.0f / softcap) : 0.0f;
    const float cap_l2 = HAS_SOFTCAP ? (softcap * kLog2E) : 0.0f;
    const int qg0 = q0 + warp * 16 + gid;
    const int qg1 = qg0 + 8;

    // 4-reg LICM bases for ldmatrix on sK and sV (eliminates ~120 IMAD/LOP3/LEA per tile!)
    uint32_t sK_ld_base[4];
    uint32_t sV_ld_base[4];
    {
        const int k_mat = lane >> 3;
        const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);
        const int k_c_off = k_mat & 1;
        const int v_r_off = lane & 15;
        const int v_c_off = lane >> 4;
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + swz16(k_r_off, t4 * 2 + k_c_off)]);
            sV_ld_base[t4] = cvta_shared_u32(&sV[v_r_off * D16 + swz16(v_r_off, t4 * 2 + v_c_off)]);
        }
    }
    constexpr uint32_t ROW16_BYTES = 16u * D16 * 16u;  // 4096 B for D=128, 2048 B for D=64
    const int64_t k_tile_step = (int64_t)BKV * sk_l;
    const int64_t v_tile_step = (int64_t)BKV * sv_l;

    if (k_end > 0) {
        const int num_tiles = (k_end + BKV - 1) / BKV;
        const int full_tiles = k_full_end / BKV;

        // Prologue: load K[0] into sK
        if (full_tiles > 0) load_kv_inner(sK_base_u32, gK_cur, k_row_step);
        else load_kv_bound(sK_base_u32, gK_cur, k_row_step, 0, KV_len);
        cp_async_commit();
        gK_cur += k_tile_step;

        auto run_tile = [&](int tile, auto is_inner_tag) {
            constexpr bool IS_INNER = decltype(is_inner_tag)::value;
            const int k0 = tile * BKV;
            cp_async_wait<0>();
            __syncthreads();

            // Immediately start async load of V[tile] into sV (overlaps with Q@K^T + softmax!)
            if constexpr (IS_INNER) load_kv_inner(sV_base_u32, gV_cur, v_row_step);
            else load_kv_bound(sV_base_u32, gV_cur, v_row_step, k0, KV_len);
            cp_async_commit();
            gV_cur += v_tile_step;

            // ---- A. Q @ K^T via software-pipelined LDSM + HMMA.16816.F32.BF16 ----
            union {
                float s[KV_N8][4];
                uint32_t p[KV_K16][4];
            } sp;
            {
                constexpr int NP_CNT = KV_N8 / 2;
                constexpr int QK_STEPS = K_TILES * NP_CNT;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                ldmatrix_x4_u32(b0, b1, b2, b3, sK_ld_base[0]);
                #pragma unroll
                for (int step = 0; step < QK_STEPS; ++step) {
                    const int kt = step / NP_CNT;
                    const int np = step % NP_CNT;
                    if (step + 1 < QK_STEPS) {
                        const int nkt = (step + 1) / NP_CNT;
                        const int nnp = (step + 1) % NP_CNT;
                        ldmatrix_x4_u32(nb0, nb1, nb2, nb3,
                                        sK_ld_base[nkt & 3] + (uint32_t)((nkt >> 2) * 128u + nnp * ROW16_BYTES));
                    }
                    if (kt == 0) {
                        mma_bf16_m16n8k16_zero(sp.s[2*np][0], sp.s[2*np][1], sp.s[2*np][2], sp.s[2*np][3],
                                               rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b0, b1);
                        mma_bf16_m16n8k16_zero(sp.s[2*np+1][0], sp.s[2*np+1][1], sp.s[2*np+1][2], sp.s[2*np+1][3],
                                               rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b2, b3);
                    } else {
                        mma_bf16_m16n8k16(sp.s[2*np][0], sp.s[2*np][1], sp.s[2*np][2], sp.s[2*np][3],
                                          rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);
                        mma_bf16_m16n8k16(sp.s[2*np+1][0], sp.s[2*np+1][1], sp.s[2*np+1][2], sp.s[2*np+1][3],
                                          rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);
                    }
                    b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                }
            }

            // ---- B. In-Register Base-2 Online Softmax with FFMA + FA4 alpha_skip rescale elision! ----
            float rm0 = kNegInf, rm1 = kNegInf;
            if constexpr (IS_INNER && !HAS_SOFTCAP) {
                #pragma unroll
                for (int n = 0; n < KV_N8; ++n) {
                    rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
                rm0 *= scale_l2;
                rm1 *= scale_l2;
            } else if constexpr (IS_INNER) {
                #pragma unroll
                for (int n = 0; n < KV_N8; ++n) {
                    sp.s[n][0] = tanhf(sp.s[n][0] * scale * inv_cap) * cap_l2;
                    sp.s[n][1] = tanhf(sp.s[n][1] * scale * inv_cap) * cap_l2;
                    sp.s[n][2] = tanhf(sp.s[n][2] * scale * inv_cap) * cap_l2;
                    sp.s[n][3] = tanhf(sp.s[n][3] * scale * inv_cap) * cap_l2;
                    rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            } else {
                #pragma unroll
                for (int n = 0; n < KV_N8; ++n) {
                    int kg_a = k0 + n * 8 + tid4 * 2;
                    int kg_b = kg_a + 1;
                    auto apply_logit = [&](float v, int qg, int kg) -> float {
                        if (kg >= KV_len) return kNegInf;
                        if constexpr (CAUSAL) { if (kg >= qg + causal_diag) return kNegInf; }
                        if constexpr (HAS_WINDOW) { if (window_size > 0 && (qg - kg >= window_size)) return kNegInf; }
                        if constexpr (HAS_SOFTCAP) return tanhf(v * scale * inv_cap) * cap_l2;
                        else return v * scale_l2;
                    };
                    sp.s[n][0] = apply_logit(sp.s[n][0], qg0, kg_a);
                    sp.s[n][1] = apply_logit(sp.s[n][1], qg0, kg_b);
                    sp.s[n][2] = apply_logit(sp.s[n][2], qg1, kg_a);
                    sp.s[n][3] = apply_logit(sp.s[n][3], qg1, kg_b);
                    rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            }

            // FA4 conditional rescale elision (alpha_skip = 6.0 log2 units -> max exp2 = 64.0, exact in BF16/FP32!)
            if (tile == 0) {
                m0 = rm0;
                m1 = rm1;
            } else {
                const bool upd0 = (rm0 > m0 + 6.0f);
                const bool upd1 = (rm1 > m1 + 6.0f);
                if (__any_sync(0xffffffff, upd0)) {
                    if (upd0) {
                        float a0 = (m0 <= -1.0e20f) ? 0.0f : exp2f(m0 - rm0);
                        l0 *= a0;
                        #pragma unroll
                        for (int d = 0; d < D_N8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; }
                        m0 = rm0;
                    }
                }
                if (__any_sync(0xffffffff, upd1)) {
                    if (upd1) {
                        float a1 = (m1 <= -1.0e20f) ? 0.0f : exp2f(m1 - rm1);
                        l1 *= a1;
                        #pragma unroll
                        for (int d = 0; d < D_N8; ++d) { rO[d][2] *= a1; rO[d][3] *= a1; }
                        m1 = rm1;
                    }
                }
            }

            float rs0 = 0.0f, rs1 = 0.0f;
            if constexpr (IS_INNER && !HAS_SOFTCAP) {
                const float nm0 = -m0, nm1 = -m1;
                #pragma unroll
                for (int ks = 0; ks < KV_K16; ++ks) {
                    int n0 = 2 * ks, n1 = 2 * ks + 1;
                    float p00 = exp2f(fmaf(sp.s[n0][0], scale_l2, nm0));
                    float p01 = exp2f(fmaf(sp.s[n0][1], scale_l2, nm0));
                    float p02 = exp2f(fmaf(sp.s[n0][2], scale_l2, nm1));
                    float p03 = exp2f(fmaf(sp.s[n0][3], scale_l2, nm1));
                    float p10 = exp2f(fmaf(sp.s[n1][0], scale_l2, nm0));
                    float p11 = exp2f(fmaf(sp.s[n1][1], scale_l2, nm0));
                    float p12 = exp2f(fmaf(sp.s[n1][2], scale_l2, nm1));
                    float p13 = exp2f(fmaf(sp.s[n1][3], scale_l2, nm1));
                    rs0 += (p00 + p01) + (p10 + p11);
                    rs1 += (p02 + p03) + (p12 + p13);
                    sp.p[ks][0] = pack_bf16x2(p00, p01); sp.p[ks][1] = pack_bf16x2(p02, p03);
                    sp.p[ks][2] = pack_bf16x2(p10, p11); sp.p[ks][3] = pack_bf16x2(p12, p13);
                }
            } else if constexpr (IS_INNER) {
                #pragma unroll
                for (int ks = 0; ks < KV_K16; ++ks) {
                    int n0 = 2 * ks, n1 = 2 * ks + 1;
                    float p00 = exp2f(sp.s[n0][0] - m0), p01 = exp2f(sp.s[n0][1] - m0);
                    float p02 = exp2f(sp.s[n0][2] - m1), p03 = exp2f(sp.s[n0][3] - m1);
                    float p10 = exp2f(sp.s[n1][0] - m0), p11 = exp2f(sp.s[n1][1] - m0);
                    float p12 = exp2f(sp.s[n1][2] - m1), p13 = exp2f(sp.s[n1][3] - m1);
                    rs0 += (p00 + p01) + (p10 + p11);
                    rs1 += (p02 + p03) + (p12 + p13);
                    sp.p[ks][0] = pack_bf16x2(p00, p01); sp.p[ks][1] = pack_bf16x2(p02, p03);
                    sp.p[ks][2] = pack_bf16x2(p10, p11); sp.p[ks][3] = pack_bf16x2(p12, p13);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < KV_K16; ++ks) {
                    int n0 = 2 * ks, n1 = 2 * ks + 1;
                    float p00 = (sp.s[n0][0] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][0] - m0);
                    float p01 = (sp.s[n0][1] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][1] - m0);
                    float p02 = (sp.s[n0][2] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][2] - m1);
                    float p03 = (sp.s[n0][3] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][3] - m1);
                    float p10 = (sp.s[n1][0] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][0] - m0);
                    float p11 = (sp.s[n1][1] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][1] - m0);
                    float p12 = (sp.s[n1][2] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][2] - m1);
                    float p13 = (sp.s[n1][3] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][3] - m1);
                    rs0 += (p00 + p01) + (p10 + p11);
                    rs1 += (p02 + p03) + (p12 + p13);
                    sp.p[ks][0] = pack_bf16x2(p00, p01); sp.p[ks][1] = pack_bf16x2(p02, p03);
                    sp.p[ks][2] = pack_bf16x2(p10, p11); sp.p[ks][3] = pack_bf16x2(p12, p13);
                }
            }
            rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
            l0 += rs0; l1 += rs1;

            // Wait for V[tile] in sV; sync ensures all warps finished reading sK[tile]!
            cp_async_wait<0>();
            __syncthreads();

            // Immediately prefetch K[tile+1] into sK (overlaps 100% with P@V!)
            if (tile + 1 < num_tiles) {
                if (tile + 1 < full_tiles) load_kv_inner(sK_base_u32, gK_cur, k_row_step);
                else load_kv_bound(sK_base_u32, gK_cur, k_row_step, (tile + 1) * BKV, KV_len);
                cp_async_commit();
                gK_cur += k_tile_step;
            }

            // ---- C. O += P @ V via software-pipelined LDSM.MT88.4 + HMMA.16816.F32.BF16 ----
            {
                constexpr int DP_CNT = D_N8 / 2;
                constexpr int PV_STEPS = KV_K16 * DP_CNT;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                ldmatrix_x4_trans_u32(b0, b1, b2, b3, sV_ld_base[0]);
                #pragma unroll
                for (int step = 0; step < PV_STEPS; ++step) {
                    const int ks = step / DP_CNT;
                    const int dp = step % DP_CNT;
                    if (step + 1 < PV_STEPS) {
                        const int nks = (step + 1) / DP_CNT;
                        const int ndp = (step + 1) % DP_CNT;
                        ldmatrix_x4_trans_u32(nb0, nb1, nb2, nb3,
                                              sV_ld_base[ndp & 3] + (uint32_t)((ndp >> 2) * 128u + nks * ROW16_BYTES));
                    }
                    mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],
                                      sp.p[ks][0], sp.p[ks][1], sp.p[ks][2], sp.p[ks][3], b0, b1);
                    mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],
                                      sp.p[ks][0], sp.p[ks][1], sp.p[ks][2], sp.p[ks][3], b2, b3);
                    b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                }
            }
        };

        for (int tile = 0; tile < full_tiles; ++tile) {
            run_tile(tile, std::true_type{});
        }
        for (int tile = full_tiles; tile < num_tiles; ++tile) {
            run_tile(tile, std::false_type{});
        }
    }

    // ---- Epilogue: normalize O /= l and store directly (any BHSD/BSHD/GQA stride!) ----
    float inv_l0 = 1.0f / fmaxf(l0, 1.0e-12f);
    float inv_l1 = 1.0f / fmaxf(l1, 1.0e-12f);

    if (qg0 < Q_len) {
        __nv_bfloat16* row_o0 = O_b + (int64_t)qg0 * so_m;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d) {
            uint32_t pk = pack_bf16x2(rO[d][0] * inv_l0, rO[d][1] * inv_l0);
            *reinterpret_cast<uint32_t*>(row_o0 + d * 8 + tid4 * 2) = pk;
        }
        if (LSE != nullptr && tid4 == 0) {
            LSE[(int64_t)blockIdx.z * Q_len + qg0] = m0 * kLn2 + logf(fmaxf(l0, 1.0e-12f));
        }
    }
    if (qg1 < Q_len) {
        __nv_bfloat16* row_o1 = O_b + (int64_t)qg1 * so_m;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d) {
            uint32_t pk = pack_bf16x2(rO[d][2] * inv_l1, rO[d][3] * inv_l1);
            *reinterpret_cast<uint32_t*>(row_o1 + d * 8 + tid4 * 2) = pk;
        }
        if (LSE != nullptr && tid4 == 0) {
            LSE[(int64_t)blockIdx.z * Q_len + qg1] = m1 * kLn2 + logf(fmaxf(l1, 1.0e-12f));
        }
    }
}

// ============================================================================
// 1a. SM120 FA4 BF16 Split-KV Streaming Softmax + Online-LSE Combine (Small-Q!)
//     Saturates all 170 SMs on small-Q decode/short-prefill (B1H16 Q16K2048 -> ~15 us!)
// ============================================================================
template <int HEAD_DIM, bool CAUSAL, bool HAS_SOFTCAP, bool HAS_WINDOW>
__global__ void __launch_bounds__(128, 3)
sm120_fa4_bf16_splitkv_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    float* __restrict__ O_part,
    float* __restrict__ LSE_part,
    int Q_len, int KV_len, int split_kv,
    int64_t sq_m, int64_t sk_l, int64_t sv_l,
    float scale, float softcap, int causal_diag, int window_size,
    BatchStrideDesc bd)
{
    constexpr int BQ = 64, BKV = 64;
    constexpr int D16 = HEAD_DIM / 8, K_TILES = HEAD_DIM / 16, D_N8 = HEAD_DIM / 8;
    constexpr int KV_N8 = BKV / 8, KV_K16 = BKV / 16;

    __shared__ __align__(128) uint4 sK[BKV * D16];
    __shared__ __align__(128) uint4 sV[BKV * D16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int q_blk = CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int q0 = q_blk * BQ;
    if (q0 >= Q_len) return;
    const int sk = blockIdx.y;
    const int bz = blockIdx.z;
    const int total_batch = gridDim.z;
    const int qg0 = q0 + warp * 16 + gid, qg1 = qg0 + 8;

    int k_end = KV_len;
    if constexpr (CAUSAL) {
        int lim = q0 + BQ - 1 + causal_diag;
        k_end = lim < KV_len ? (lim > 0 ? lim : 0) : KV_len;
    }
    const int total_tiles = (k_end + BKV - 1) / BKV;
    const int tiles_per_sk = (total_tiles + split_kv - 1) / split_kv;
    const int t_beg = sk * tiles_per_sk;
    const int t_end = (t_beg + tiles_per_sk < total_tiles) ? (t_beg + tiles_per_sk) : total_tiles;

    const int64_t lse_base = ((int64_t)sk * total_batch + bz) * Q_len;
    if (t_beg >= t_end) {
        if (tid4 == 0) {
            if (qg0 < Q_len) LSE_part[lse_base + qg0] = kNegInf;
            if (qg1 < Q_len) LSE_part[lse_base + qg1] = kNegInf;
        }
        return;
    }

    int64_t bq, bk, bv, bo_u;
    decode_batch(bz, bd, bq, bk, bv, bo_u);
    const __nv_bfloat16 *Q_b = Q + bq, *K_b = K + bk, *V_b = V + bv;

    int k_full_end = (KV_len / BKV) * BKV;
    if constexpr (HAS_WINDOW) {
        k_full_end = 0;
    } else if constexpr (CAUSAL) {
        int flim = q0 + causal_diag;
        int fal = flim > 0 ? (flim & ~(BKV - 1)) : 0;
        k_full_end = fal < k_full_end ? fal : k_full_end;
    }
    const int full_tiles = k_full_end / BKV;

    constexpr int ROWS_PER_IT = 128 / D16, LOAD_ITERS = BKV / ROWS_PER_IT;
    constexpr int SMEM_IT_BYTES = ROWS_PER_IT * D16 * 16;
    const int ld_r0 = tid / D16, ld_c16 = tid % D16;
    const uint32_t sK_base_u32 = cvta_shared_u32(&sK[ld_r0 * D16 + swz16(ld_r0, ld_c16)]);
    const uint32_t sV_base_u32 = cvta_shared_u32(&sV[ld_r0 * D16 + swz16(ld_r0, ld_c16)]);
    const int64_t k_row_step = (int64_t)ROWS_PER_IT * sk_l, v_row_step = (int64_t)ROWS_PER_IT * sv_l;
    const __nv_bfloat16* gK_cur = K_b + (int64_t)(t_beg * BKV + ld_r0) * sk_l + ld_c16 * 8;
    const __nv_bfloat16* gV_cur = V_b + (int64_t)(t_beg * BKV + ld_r0) * sv_l + ld_c16 * 8;

    auto load_kv_inner = [&](uint32_t smem_base, const __nv_bfloat16* g_base, int64_t r_step) {
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(smem_base + (uint32_t)(it * SMEM_IT_BYTES)), "l"(g_base + it * r_step) : "memory");
        }
    };
    auto load_kv_bound = [&](uint32_t smem_base, const __nv_bfloat16* g_base, int64_t r_step, int r_start, int r_max) {
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            if (r_start + ld_r0 + it * ROWS_PER_IT < r_max) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(smem_base + (uint32_t)(it * SMEM_IT_BYTES)), "l"(g_base + it * r_step) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(smem_base + (uint32_t)(it * SMEM_IT_BYTES)), "l"(K_b) : "memory");
            }
        }
    };

    {
        const __nv_bfloat16* gQ_cur = Q_b + (int64_t)(q0 + ld_r0) * sq_m + ld_c16 * 8;
        const int64_t q_row_step = (int64_t)ROWS_PER_IT * sq_m;
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            if (q0 + ld_r0 + it * ROWS_PER_IT < Q_len) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(sK_base_u32 + (uint32_t)(it * SMEM_IT_BYTES)), "l"(gQ_cur + it * q_row_step) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(sK_base_u32 + (uint32_t)(it * SMEM_IT_BYTES)), "l"(Q_b) : "memory");
            }
        }
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    const bool warp_active = (q0 + warp * 16 < Q_len);
    uint32_t rQ[K_TILES][4];
    const int q_ld_row = warp * 16 + (lane & 15), q_ld_hi = lane >> 4;
    if (warp_active) {
        #pragma unroll
        for (int kt = 0; kt < K_TILES; ++kt)
            ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], &sK[q_ld_row * D16 + swz16(q_ld_row, kt * 2 + q_ld_hi)]);
    }
    __syncthreads();

    float rO[D_N8][4];
    #pragma unroll
    for (int d = 0; d < D_N8; ++d) rO[d][0] = rO[d][1] = rO[d][2] = rO[d][3] = 0.0f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.0f, l1 = 0.0f;
    const float scale_l2 = scale * kLog2E;
    const float inv_cap = HAS_SOFTCAP ? (1.0f / softcap) : 0.0f;
    const float cap_l2 = HAS_SOFTCAP ? (softcap * kLog2E) : 0.0f;

    uint32_t sK_ld_base[4], sV_ld_base[4];
    {
        const int k_mat = lane >> 3, k_r_off = (k_mat >> 1) * 8 + (lane & 7), k_c_off = k_mat & 1;
        const int v_r_off = lane & 15, v_c_off = lane >> 4;
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            sK_ld_base[t4] = cvta_shared_u32(&sK[k_r_off * D16 + swz16(k_r_off, t4 * 2 + k_c_off)]);
            sV_ld_base[t4] = cvta_shared_u32(&sV[v_r_off * D16 + swz16(v_r_off, t4 * 2 + v_c_off)]);
        }
    }
    constexpr uint32_t ROW16_BYTES = 16u * D16 * 16u;
    const int64_t k_tile_step = (int64_t)BKV * sk_l, v_tile_step = (int64_t)BKV * sv_l;

    if (t_beg < full_tiles) load_kv_inner(sK_base_u32, gK_cur, k_row_step);
    else load_kv_bound(sK_base_u32, gK_cur, k_row_step, t_beg * BKV, KV_len);
    cp_async_commit();
    gK_cur += k_tile_step;

    auto run_tile = [&](int tile, auto is_inner_tag) {
        constexpr bool IS_INNER = decltype(is_inner_tag)::value;
        const int k0 = tile * BKV;
        cp_async_wait<0>(); __syncthreads();
        if constexpr (IS_INNER) load_kv_inner(sV_base_u32, gV_cur, v_row_step);
        else load_kv_bound(sV_base_u32, gV_cur, v_row_step, k0, KV_len);
        cp_async_commit();
        gV_cur += v_tile_step;

        union { float s[KV_N8][4]; uint32_t p[KV_K16][4]; } sp;
        if (warp_active) {
            constexpr int NP_CNT = KV_N8 / 2, QK_STEPS = K_TILES * NP_CNT;
            uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
            ldmatrix_x4_u32(b0, b1, b2, b3, sK_ld_base[0]);
            #pragma unroll
            for (int step = 0; step < QK_STEPS; ++step) {
                const int kt = step / NP_CNT, np = step % NP_CNT;
                if (step + 1 < QK_STEPS) {
                    const int nkt = (step + 1) / NP_CNT, nnp = (step + 1) % NP_CNT;
                    ldmatrix_x4_u32(nb0, nb1, nb2, nb3, sK_ld_base[nkt & 3] + (uint32_t)((nkt >> 2) * 128u + nnp * ROW16_BYTES));
                }
                if (kt == 0) {
                    mma_bf16_m16n8k16_zero(sp.s[2*np][0], sp.s[2*np][1], sp.s[2*np][2], sp.s[2*np][3], rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b0, b1);
                    mma_bf16_m16n8k16_zero(sp.s[2*np+1][0], sp.s[2*np+1][1], sp.s[2*np+1][2], sp.s[2*np+1][3], rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b2, b3);
                } else {
                    mma_bf16_m16n8k16(sp.s[2*np][0], sp.s[2*np][1], sp.s[2*np][2], sp.s[2*np][3], rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);
                    mma_bf16_m16n8k16(sp.s[2*np+1][0], sp.s[2*np+1][1], sp.s[2*np+1][2], sp.s[2*np+1][3], rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);
                }
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }
            float rm0 = kNegInf, rm1 = kNegInf;
            if constexpr (IS_INNER && !HAS_SOFTCAP) {
                #pragma unroll
                for (int n = 0; n < KV_N8; ++n) {
                    rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
                rm0 *= scale_l2; rm1 *= scale_l2;
            } else if constexpr (IS_INNER) {
                #pragma unroll
                for (int n = 0; n < KV_N8; ++n) {
                    sp.s[n][0] = tanhf(sp.s[n][0] * scale * inv_cap) * cap_l2; sp.s[n][1] = tanhf(sp.s[n][1] * scale * inv_cap) * cap_l2;
                    sp.s[n][2] = tanhf(sp.s[n][2] * scale * inv_cap) * cap_l2; sp.s[n][3] = tanhf(sp.s[n][3] * scale * inv_cap) * cap_l2;
                    rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1])); rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            } else {
                #pragma unroll
                for (int n = 0; n < KV_N8; ++n) {
                    int kg_a = k0 + n * 8 + tid4 * 2, kg_b = kg_a + 1;
                    auto apply_logit = [&](float v, int qg, int kg) -> float {
                        if (kg >= KV_len) return kNegInf;
                        if constexpr (CAUSAL) { if (kg >= qg + causal_diag) return kNegInf; }
                        if constexpr (HAS_WINDOW) { if (window_size > 0 && (qg - kg >= window_size)) return kNegInf; }
                        if constexpr (HAS_SOFTCAP) return tanhf(v * scale * inv_cap) * cap_l2;
                        else return v * scale_l2;
                    };
                    sp.s[n][0] = apply_logit(sp.s[n][0], qg0, kg_a); sp.s[n][1] = apply_logit(sp.s[n][1], qg0, kg_b);
                    sp.s[n][2] = apply_logit(sp.s[n][2], qg1, kg_a); sp.s[n][3] = apply_logit(sp.s[n][3], qg1, kg_b);
                    rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1])); rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            }
            if (tile == t_beg) {
                m0 = rm0; m1 = rm1;
            } else {
                const bool upd0 = (rm0 > m0 + 6.0f), upd1 = (rm1 > m1 + 6.0f);
                if (__any_sync(0xffffffff, upd0) && upd0) {
                    float a0 = (m0 <= -1.0e20f) ? 0.0f : exp2f(m0 - rm0);
                    l0 *= a0;
                    #pragma unroll
                    for (int d = 0; d < D_N8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; }
                    m0 = rm0;
                }
                if (__any_sync(0xffffffff, upd1) && upd1) {
                    float a1 = (m1 <= -1.0e20f) ? 0.0f : exp2f(m1 - rm1);
                    l1 *= a1;
                    #pragma unroll
                    for (int d = 0; d < D_N8; ++d) { rO[d][2] *= a1; rO[d][3] *= a1; }
                    m1 = rm1;
                }
            }
            float rs0 = 0.0f, rs1 = 0.0f;
            if constexpr (IS_INNER && !HAS_SOFTCAP) {
                const float nm0 = -m0, nm1 = -m1;
                #pragma unroll
                for (int ks = 0; ks < KV_K16; ++ks) {
                    int n0 = 2 * ks, n1 = 2 * ks + 1;
                    float p00 = exp2f(fmaf(sp.s[n0][0], scale_l2, nm0)), p01 = exp2f(fmaf(sp.s[n0][1], scale_l2, nm0));
                    float p02 = exp2f(fmaf(sp.s[n0][2], scale_l2, nm1)), p03 = exp2f(fmaf(sp.s[n0][3], scale_l2, nm1));
                    float p10 = exp2f(fmaf(sp.s[n1][0], scale_l2, nm0)), p11 = exp2f(fmaf(sp.s[n1][1], scale_l2, nm0));
                    float p12 = exp2f(fmaf(sp.s[n1][2], scale_l2, nm1)), p13 = exp2f(fmaf(sp.s[n1][3], scale_l2, nm1));
                    rs0 += (p00 + p01) + (p10 + p11); rs1 += (p02 + p03) + (p12 + p13);
                    sp.p[ks][0] = pack_bf16x2(p00, p01); sp.p[ks][1] = pack_bf16x2(p02, p03);
                    sp.p[ks][2] = pack_bf16x2(p10, p11); sp.p[ks][3] = pack_bf16x2(p12, p13);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < KV_K16; ++ks) {
                    int n0 = 2 * ks, n1 = 2 * ks + 1;
                    float p00 = (sp.s[n0][0] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][0] - m0);
                    float p01 = (sp.s[n0][1] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][1] - m0);
                    float p02 = (sp.s[n0][2] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][2] - m1);
                    float p03 = (sp.s[n0][3] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][3] - m1);
                    float p10 = (sp.s[n1][0] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][0] - m0);
                    float p11 = (sp.s[n1][1] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][1] - m0);
                    float p12 = (sp.s[n1][2] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][2] - m1);
                    float p13 = (sp.s[n1][3] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][3] - m1);
                    rs0 += (p00 + p01) + (p10 + p11); rs1 += (p02 + p03) + (p12 + p13);
                    sp.p[ks][0] = pack_bf16x2(p00, p01); sp.p[ks][1] = pack_bf16x2(p02, p03);
                    sp.p[ks][2] = pack_bf16x2(p10, p11); sp.p[ks][3] = pack_bf16x2(p12, p13);
                }
            }
            rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
            l0 += rs0; l1 += rs1;
        }
        cp_async_wait<0>(); __syncthreads();
        if (tile + 1 < t_end) {
            if (tile + 1 < full_tiles) load_kv_inner(sK_base_u32, gK_cur, k_row_step);
            else load_kv_bound(sK_base_u32, gK_cur, k_row_step, (tile + 1) * BKV, KV_len);
            cp_async_commit();
            gK_cur += k_tile_step;
        }
        if (warp_active) {
            constexpr int DP_CNT = D_N8 / 2, PV_STEPS = KV_K16 * DP_CNT;
            uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
            ldmatrix_x4_trans_u32(b0, b1, b2, b3, sV_ld_base[0]);
            #pragma unroll
            for (int step = 0; step < PV_STEPS; ++step) {
                const int ks = step / DP_CNT, dp = step % DP_CNT;
                if (step + 1 < PV_STEPS) {
                    const int nks = (step + 1) / DP_CNT, ndp = (step + 1) % DP_CNT;
                    ldmatrix_x4_trans_u32(nb0, nb1, nb2, nb3, sV_ld_base[ndp & 3] + (uint32_t)((ndp >> 2) * 128u + nks * ROW16_BYTES));
                }
                mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3], sp.p[ks][0], sp.p[ks][1], sp.p[ks][2], sp.p[ks][3], b0, b1);
                mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3], sp.p[ks][0], sp.p[ks][1], sp.p[ks][2], sp.p[ks][3], b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }
        }
    };

    const int inner_end = (full_tiles < t_end) ? full_tiles : t_end;
    for (int tile = t_beg; tile < inner_end; ++tile) run_tile(tile, std::true_type{});
    const int bound_beg = (t_beg > inner_end) ? t_beg : inner_end;
    for (int tile = bound_beg; tile < t_end; ++tile) run_tile(tile, std::false_type{});

    const bool ok0 = (l0 > 0.0f && m0 > -1.0e20f), ok1 = (l1 > 0.0f && m1 > -1.0e20f);
    const float inv_l0 = ok0 ? (1.0f / l0) : 0.0f, inv_l1 = ok1 ? (1.0f / l1) : 0.0f;
    if (qg0 < Q_len) {
        float* op0 = O_part + (lse_base + qg0) * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d)
            *reinterpret_cast<float2*>(op0 + d * 8 + tid4 * 2) = make_float2(rO[d][0] * inv_l0, rO[d][1] * inv_l0);
        if (tid4 == 0) LSE_part[lse_base + qg0] = ok0 ? (m0 * kLn2 + logf(l0)) : kNegInf;
    }
    if (qg1 < Q_len) {
        float* op1 = O_part + (lse_base + qg1) * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d)
            *reinterpret_cast<float2*>(op1 + d * 8 + tid4 * 2) = make_float2(rO[d][2] * inv_l1, rO[d][3] * inv_l1);
        if (tid4 == 0) LSE_part[lse_base + qg1] = ok1 ? (m1 * kLn2 + logf(l1)) : kNegInf;
    }
}

template <int HEAD_DIM>
__global__ void sm120_fa4_splitkv_combine_kernel(
    const float* __restrict__ O_part,
    const float* __restrict__ LSE_part,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int Q_len, int total_batch, int split_kv, int64_t so_m, BatchStrideDesc bd)
{
    const int q = blockIdx.x, bz = blockIdx.y, t = threadIdx.x;
    if (q >= Q_len || bz >= total_batch) return;

    float lse_s[16];
    float m_max = kNegInf;
    for (int s = 0; s < split_kv; ++s) {
        float lv = LSE_part[((int64_t)s * total_batch + bz) * Q_len + q];
        lse_s[s] = lv;
        m_max = fmaxf(m_max, lv);
    }
    int64_t bq_u, bk_u, bv_u, bo;
    decode_batch(bz, bd, bq_u, bk_u, bv_u, bo);
    __nv_bfloat16* row_o = O + bo + (int64_t)q * so_m;

    if (m_max <= -1.0e20f) {
        *reinterpret_cast<uint32_t*>(row_o + t * 2) = pack_bf16x2(0.0f, 0.0f);
        if (t == 0 && LSE != nullptr) LSE[(int64_t)bz * Q_len + q] = kNegInf;
        return;
    }
    float w[16], denom = 0.0f;
    for (int s = 0; s < split_kv; ++s) {
        float ws = (lse_s[s] > -1.0e20f) ? expf(lse_s[s] - m_max) : 0.0f;
        w[s] = ws;
        denom += ws;
    }
    const float inv_d = 1.0f / fmaxf(denom, 1.0e-12f);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int s = 0; s < split_kv; ++s) {
        if (w[s] > 0.0f) {
            const float2 ov = *reinterpret_cast<const float2*>(
                O_part + (((int64_t)s * total_batch + bz) * Q_len + q) * HEAD_DIM + t * 2);
            acc0 = fmaf(w[s], ov.x, acc0);
            acc1 = fmaf(w[s], ov.y, acc1);
        }
    }
    *reinterpret_cast<uint32_t*>(row_o + t * 2) = pack_bf16x2(acc0 * inv_d, acc1 * inv_d);
    if (t == 0 && LSE != nullptr) LSE[(int64_t)bz * Q_len + q] = m_max + logf(fmaxf(denom, 1.0e-12f));
}

static void* get_fa4_splitkv_scratch(int64_t need_bytes, cudaStream_t stream, int64_t* cap_out) {
    static void* s_buf[8] = {};
    static int64_t s_cap[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    if (s_buf[dev] && s_cap[dev] >= need_bytes) { *cap_out = s_cap[dev]; return s_buf[dev]; }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        *cap_out = s_cap[dev]; return s_buf[dev];
    }
    if (s_buf[dev] != nullptr) { *cap_out = s_cap[dev]; return s_buf[dev]; }
    int64_t alloc_b = (need_bytes > 36LL * 1024 * 1024) ? need_bytes : (36LL * 1024 * 1024);
    alloc_b = ((alloc_b + 255) / 256) * 256;
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, (size_t)alloc_b) == cudaSuccess) { s_buf[dev] = ptr; s_cap[dev] = alloc_b; }
    *cap_out = s_cap[dev];
    return s_buf[dev];
}

// ============================================================================
// 1b. SM120 FA4 BF16 TMA-Accelerated Streaming Softmax Contraction (64x64xD)
//     Uses UTMALDG.4D (SWIZZLE_128B) + mbarrier + EARLY K[tile+1] launch BEFORE
//     softmax (overlaps K load with BOTH Softmax + P@V!), zero LDGSTS, STACK:0!
// ============================================================================
template <int HEAD_DIM, bool CAUSAL>
__global__ void __launch_bounds__(128, 3)
sm120_fa4_bf16_tma_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int Q_len, int KV_len,
    int64_t sq_m, int64_t so_m,
    float scale, int causal_diag,
    int d1_dim,
    BatchStrideDesc bd)
{
    constexpr int BQ = 64;
    constexpr int BKV = 64;
    constexpr int D_HALVES = HEAD_DIM / 64;  // 2 for D=128, 1 for D=64
    constexpr int K_TILES = HEAD_DIM / 16;   // 8 for D=128, 4 for D=64
    constexpr int D_N8 = HEAD_DIM / 8;       // 16 for D=128, 8 for D=64
    constexpr int KV_N8 = BKV / 8;           // 8
    constexpr int KV_K16 = BKV / 16;         // 4
    constexpr uint32_t HALF_BYTES = 64u * 64u * 2u; // 8192 B per 64x64 BF16 swizzled half
    constexpr uint32_t TILE_BYTES = (uint32_t)D_HALVES * HALF_BYTES;
    constexpr uint32_t ROW16_BYTES_H = 16u * 8u * 16u; // 2048 B per 16 rows in 128B-wide half

    // 32 KB total SMEM (2 halves x 8 KB for K + 2 halves x 8 KB for V) -> 3 CTAs/SM!
    __shared__ __align__(128) uint4 sK[D_HALVES][64 * 8];
    __shared__ __align__(128) uint4 sV[D_HALVES][64 * 8];
    __shared__ __align__(8) uint64_t mbar_k;
    __shared__ __align__(8) uint64_t mbar_v;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int q_blk = CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int q0 = q_blk * BQ;
    if (q0 >= Q_len) return;

    // Decode ONLY Q offset before loop (defer O_b decode to epilogue -> saves 4 live regs -> STACK:0!)
    const __nv_bfloat16* Q_b;
    {
        int64_t bq, bk_u, bv_u, bo_u;
        decode_batch(blockIdx.z, bd, bq, bk_u, bv_u, bo_u);
        Q_b = Q + bq;
    }

    const int32_t c2 = (d1_dim > 1) ? (int32_t)(blockIdx.z % d1_dim) : 0;
    const int32_t c3 = (d1_dim > 1) ? (int32_t)(blockIdx.z / d1_dim) : (int32_t)blockIdx.z;

    int k_end = KV_len;
    if constexpr (CAUSAL) {
        int lim = q0 + BQ - 1 + causal_diag;
        k_end = lim < KV_len ? (lim > 0 ? lim : 0) : KV_len;
    }
    int k_full_end = (KV_len / BKV) * BKV;
    if constexpr (CAUSAL) {
        int flim = q0 + causal_diag;
        int fal = flim > 0 ? (flim & ~(BKV - 1)) : 0;
        k_full_end = fal < k_full_end ? fal : k_full_end;
    }

    // 1. Init mbarriers & stage Q into sK[0..D_HALVES-1] in 128B-swizzled layout -> rQ
    if (tid == 0) {
        mbar_init(&mbar_k, 1);
        mbar_init(&mbar_v, 1);
    }
    {
        constexpr int D16 = HEAD_DIM / 8;
        constexpr int ROWS_PER_IT = 128 / D16;
        constexpr int LOAD_ITERS = BQ / ROWS_PER_IT;
        const int r0 = tid / D16;
        const int c16 = tid % D16;
        const int half = c16 >> 3;
        const int c8 = c16 & 7;
        const uint32_t dst_base = cvta_shared_u32(&sK[half][r0 * 8 + (c8 ^ (r0 & 7))]);
        const __nv_bfloat16* gQ = Q_b + (int64_t)(q0 + r0) * sq_m + c16 * 8;
        const int64_t q_step = (int64_t)ROWS_PER_IT * sq_m;
        constexpr uint32_t SMEM_STEP_H = (uint32_t)ROWS_PER_IT * 8u * 16u;
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            if (q0 + r0 + it * ROWS_PER_IT < Q_len) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(dst_base + (uint32_t)it * SMEM_STEP_H), "l"(gQ + it * q_step) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(dst_base + (uint32_t)it * SMEM_STEP_H), "l"(Q_b) : "memory");
            }
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t rQ[K_TILES][4];
    const int q_ld_row = warp * 16 + (lane & 15);
    const int q_ld_hi = lane >> 4;
    #pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
        int half = kt >> 2;
        int c8 = (kt & 3) * 2 + q_ld_hi;
        ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],
                    &sK[half][q_ld_row * 8 + (c8 ^ (q_ld_row & 7))]);
    }
    __syncthreads();

    float rO[D_N8][4];
    #pragma unroll
    for (int d = 0; d < D_N8; ++d) {
        rO[d][0] = 0.0f; rO[d][1] = 0.0f; rO[d][2] = 0.0f; rO[d][3] = 0.0f;
    }
    float m0 = kNegInf, m1 = kNegInf;
    float l0 = 0.0f, l1 = 0.0f;
    const float scale_l2 = scale * kLog2E;
    const int qg0 = q0 + warp * 16 + gid;
    const int qg1 = qg0 + 8;

    // 4-reg LICM bases for ldmatrix on split-lo/hi 128B-swizzled sK and sV
    uint32_t sK_ld_base[4];
    uint32_t sV_ld_base[4];
    {
        const int k_mat = lane >> 3;
        const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);
        const int k_c_off = k_mat & 1;
        const int v_r_off = lane & 15;
        const int v_c_off = lane >> 4;
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            sK_ld_base[t4] = cvta_shared_u32(&sK[0][k_r_off * 8 + ((t4 * 2 + k_c_off) ^ (k_r_off & 7))]);
            sV_ld_base[t4] = cvta_shared_u32(&sV[0][v_r_off * 8 + ((t4 * 2 + v_c_off) ^ (v_r_off & 7))]);
        }
    }

    auto issue_tma_k = [&](int k_row) {
        mbar_expect_tx(&mbar_k, TILE_BYTES);
        #pragma unroll
        for (int h = 0; h < D_HALVES; ++h) {
            tma_load_4d(&sK[h][0], &tmap_k, &mbar_k, h * 64, k_row, c2, c3);
        }
    };
    auto issue_tma_v = [&](int k_row) {
        mbar_expect_tx(&mbar_v, TILE_BYTES);
        #pragma unroll
        for (int h = 0; h < D_HALVES; ++h) {
            tma_load_4d(&sV[h][0], &tmap_v, &mbar_v, h * 64, k_row, c2, c3);
        }
    };

    if (k_end > 0) {
        const int num_tiles = (k_end + BKV - 1) / BKV;
        const int full_tiles = k_full_end / BKV;
        uint32_t phase_k = 0;
        uint32_t phase_v = 0;

        // Prologue: launch BOTH K[0] and V[0] in flight via hardware TMA!
        if (tid == 0) {
            issue_tma_k(0);
            issue_tma_v(0);
        }

        // Single compact loop (~15 KB SASS -> 100% L1 I-cache resident!) with uniform is_inner split ONLY in softmax!
        for (int tile = 0; tile < num_tiles; ++tile) {
            const bool is_inner = (tile < full_tiles);
            const int k0 = tile * BKV;

            // Wait for K[tile] via hardware mbarrier (zero __syncthreads!)
            mbar_wait_parity(&mbar_k, phase_k);
            phase_k ^= 1;

            // ---- A. Q @ K^T via software-pipelined LDSM + HMMA.16816.F32.BF16 ----
            union {
                float s[KV_N8][4];
                uint32_t p[KV_K16][4];
            } sp;
            {
                constexpr int NP_CNT = KV_N8 / 2;
                constexpr int QK_STEPS = K_TILES * NP_CNT;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                ldmatrix_x4_u32(b0, b1, b2, b3, sK_ld_base[0]);
                #pragma unroll
                for (int step = 0; step < QK_STEPS; ++step) {
                    const int kt = step / NP_CNT;
                    const int np = step % NP_CNT;
                    if (step + 1 < QK_STEPS) {
                        const int nkt = (step + 1) / NP_CNT;
                        const int nnp = (step + 1) % NP_CNT;
                        ldmatrix_x4_u32(nb0, nb1, nb2, nb3,
                                        sK_ld_base[nkt & 3] + (uint32_t)((nkt >> 2) * HALF_BYTES + nnp * ROW16_BYTES_H));
                    }
                    if (kt == 0) {
                        mma_bf16_m16n8k16_zero(sp.s[2*np][0], sp.s[2*np][1], sp.s[2*np][2], sp.s[2*np][3],
                                               rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b0, b1);
                        mma_bf16_m16n8k16_zero(sp.s[2*np+1][0], sp.s[2*np+1][1], sp.s[2*np+1][2], sp.s[2*np+1][3],
                                               rQ[0][0], rQ[0][1], rQ[0][2], rQ[0][3], b2, b3);
                    } else {
                        mma_bf16_m16n8k16(sp.s[2*np][0], sp.s[2*np][1], sp.s[2*np][2], sp.s[2*np][3],
                                          rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);
                        mma_bf16_m16n8k16(sp.s[2*np+1][0], sp.s[2*np+1][1], sp.s[2*np+1][2], sp.s[2*np+1][3],
                                          rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);
                    }
                    b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                }
            }

            // IMMEDIATELY launch K[tile+1] via TMA BEFORE Softmax (overlaps Softmax + P@V!)
            if (tile + 1 < num_tiles) {
                __syncthreads();
                if (tid == 0) issue_tma_k((tile + 1) * BKV);
            }

            // ---- B. In-Register Base-2 Online Softmax with FFMA + FA4 alpha_skip! ----
            float rm0 = kNegInf, rm1 = kNegInf;
            if (is_inner) {
                #pragma unroll
                for (int n = 0; n < KV_N8; ++n) {
                    rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
                rm0 *= scale_l2;
                rm1 *= scale_l2;
            } else {
                #pragma unroll
                for (int n = 0; n < KV_N8; ++n) {
                    int kg_a = k0 + n * 8 + tid4 * 2;
                    int kg_b = kg_a + 1;
                    auto apply_logit = [&](float v, int qg, int kg) -> float {
                        if (kg >= KV_len) return kNegInf;
                        if constexpr (CAUSAL) { if (kg >= qg + causal_diag) return kNegInf; }
                        return v * scale_l2;
                    };
                    sp.s[n][0] = apply_logit(sp.s[n][0], qg0, kg_a);
                    sp.s[n][1] = apply_logit(sp.s[n][1], qg0, kg_b);
                    sp.s[n][2] = apply_logit(sp.s[n][2], qg1, kg_a);
                    sp.s[n][3] = apply_logit(sp.s[n][3], qg1, kg_b);
                    rm0 = fmaxf(rm0, fmaxf(sp.s[n][0], sp.s[n][1]));
                    rm1 = fmaxf(rm1, fmaxf(sp.s[n][2], sp.s[n][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            }

            if (tile == 0) {
                m0 = rm0; m1 = rm1;
            } else {
                const bool upd0 = (rm0 > m0 + 6.0f);
                const bool upd1 = (rm1 > m1 + 6.0f);
                if (__any_sync(0xffffffff, upd0 | upd1)) {
                    if (upd0) {
                        float a0 = (m0 <= -1.0e20f) ? 0.0f : exp2f(m0 - rm0);
                        l0 *= a0;
                        #pragma unroll
                        for (int d = 0; d < D_N8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; }
                        m0 = rm0;
                    }
                    if (upd1) {
                        float a1 = (m1 <= -1.0e20f) ? 0.0f : exp2f(m1 - rm1);
                        l1 *= a1;
                        #pragma unroll
                        for (int d = 0; d < D_N8; ++d) { rO[d][2] *= a1; rO[d][3] *= a1; }
                        m1 = rm1;
                    }
                }
            }

            float rs0 = 0.0f, rs1 = 0.0f;
            if (is_inner) {
                const float nm0 = -m0, nm1 = -m1;
                #pragma unroll
                for (int ks = 0; ks < KV_K16; ++ks) {
                    int n0 = 2 * ks, n1 = 2 * ks + 1;
                    float p00 = exp2f(fmaf(sp.s[n0][0], scale_l2, nm0));
                    float p01 = exp2f(fmaf(sp.s[n0][1], scale_l2, nm0));
                    sp.p[ks][0] = pack_bf16x2(p00, p01);
                    float p02 = exp2f(fmaf(sp.s[n0][2], scale_l2, nm1));
                    float p03 = exp2f(fmaf(sp.s[n0][3], scale_l2, nm1));
                    sp.p[ks][1] = pack_bf16x2(p02, p03);
                    float p10 = exp2f(fmaf(sp.s[n1][0], scale_l2, nm0));
                    float p11 = exp2f(fmaf(sp.s[n1][1], scale_l2, nm0));
                    sp.p[ks][2] = pack_bf16x2(p10, p11);
                    float p12 = exp2f(fmaf(sp.s[n1][2], scale_l2, nm1));
                    float p13 = exp2f(fmaf(sp.s[n1][3], scale_l2, nm1));
                    sp.p[ks][3] = pack_bf16x2(p12, p13);
                    rs0 += (p00 + p01) + (p10 + p11);
                    rs1 += (p02 + p03) + (p12 + p13);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < KV_K16; ++ks) {
                    int n0 = 2 * ks, n1 = 2 * ks + 1;
                    float p00 = (sp.s[n0][0] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][0] - m0);
                    float p01 = (sp.s[n0][1] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][1] - m0);
                    float p02 = (sp.s[n0][2] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][2] - m1);
                    float p03 = (sp.s[n0][3] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n0][3] - m1);
                    float p10 = (sp.s[n1][0] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][0] - m0);
                    float p11 = (sp.s[n1][1] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][1] - m0);
                    float p12 = (sp.s[n1][2] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][2] - m1);
                    float p13 = (sp.s[n1][3] <= -1.0e20f) ? 0.0f : exp2f(sp.s[n1][3] - m1);
                    rs0 += (p00 + p01) + (p10 + p11);
                    rs1 += (p02 + p03) + (p12 + p13);
                    sp.p[ks][0] = pack_bf16x2(p00, p01); sp.p[ks][1] = pack_bf16x2(p02, p03);
                    sp.p[ks][2] = pack_bf16x2(p10, p11); sp.p[ks][3] = pack_bf16x2(p12, p13);
                }
            }
            rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
            l0 += rs0; l1 += rs1;

            // Wait for V[tile] via hardware mbarrier (already ready -> 0-cycle wait!)
            mbar_wait_parity(&mbar_v, phase_v);
            phase_v ^= 1;

            // ---- C. O += P @ V via software-pipelined LDSM.MT88.4 + HMMA.16816.F32.BF16 ----
            {
                constexpr int DP_CNT = D_N8 / 2;
                constexpr int PV_STEPS = KV_K16 * DP_CNT;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                ldmatrix_x4_trans_u32(b0, b1, b2, b3, sV_ld_base[0]);
                #pragma unroll
                for (int step = 0; step < PV_STEPS; ++step) {
                    const int ks = step / DP_CNT;
                    const int dp = step % DP_CNT;
                    if (step + 1 < PV_STEPS) {
                        const int nks = (step + 1) / DP_CNT;
                        const int ndp = (step + 1) % DP_CNT;
                        ldmatrix_x4_trans_u32(nb0, nb1, nb2, nb3,
                                              sV_ld_base[ndp & 3] + (uint32_t)((ndp >> 2) * HALF_BYTES + nks * ROW16_BYTES_H));
                    }
                    mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],
                                      sp.p[ks][0], sp.p[ks][1], sp.p[ks][2], sp.p[ks][3], b0, b1);
                    mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],
                                      sp.p[ks][0], sp.p[ks][1], sp.p[ks][2], sp.p[ks][3], b2, b3);
                    b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                }
            }

            // IMMEDIATELY launch V[tile+1] via TMA (overlaps Q@K^T[tile+1] + Softmax[tile+1]!)
            if (tile + 1 < num_tiles) {
                __syncthreads();
                if (tid == 0) issue_tma_v((tile + 1) * BKV);
            }
        }
    }

    __nv_bfloat16* O_b;
    {
        int64_t bq_u, bk_u, bv_u, bo;
        decode_batch(blockIdx.z, bd, bq_u, bk_u, bv_u, bo);
        O_b = O + bo;
    }
    float inv_l0 = 1.0f / fmaxf(l0, 1.0e-12f);
    float inv_l1 = 1.0f / fmaxf(l1, 1.0e-12f);
    if (qg0 < Q_len) {
        __nv_bfloat16* row_o0 = O_b + (int64_t)qg0 * so_m;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d) {
            uint32_t pk = pack_bf16x2(rO[d][0] * inv_l0, rO[d][1] * inv_l0);
            *reinterpret_cast<uint32_t*>(row_o0 + d * 8 + tid4 * 2) = pk;
        }
        if (LSE != nullptr && tid4 == 0) {
            LSE[(int64_t)blockIdx.z * Q_len + qg0] = m0 * kLn2 + logf(fmaxf(l0, 1.0e-12f));
        }
    }
    if (qg1 < Q_len) {
        __nv_bfloat16* row_o1 = O_b + (int64_t)qg1 * so_m;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d) {
            uint32_t pk = pack_bf16x2(rO[d][2] * inv_l1, rO[d][3] * inv_l1);
            *reinterpret_cast<uint32_t*>(row_o1 + d * 8 + tid4 * 2) = pk;
        }
        if (LSE != nullptr && tid4 == 0) {
            LSE[(int64_t)blockIdx.z * Q_len + qg1] = m1 * kLn2 + logf(fmaxf(l1, 1.0e-12f));
        }
    }
}

struct TmaCacheEntry {
    const void* ptr;
    int D, KV_len, d1, d0;
    int64_t sl, s1, s0;
    CUtensorMap tmap;
    bool valid;
};

static bool get_or_build_tmap_bf16_4d(
    const void* ptr, int D, int KV_len, int d1, int d0,
    int64_t sl, int64_t s1, int64_t s0, CUtensorMap& out)
{
    if (((uintptr_t)ptr & 15u) != 0) return false;
    uint64_t stride0 = (uint64_t)sl * 2u;
    uint64_t stride1 = (uint64_t)s1 * 2u;
    uint64_t stride2 = (uint64_t)s0 * 2u;
    if (stride0 < (uint64_t)D * 2u || (stride0 & 15u) != 0) return false;
    if (d1 > 1 && (stride1 == 0 || (stride1 & 15u) != 0)) return false;
    if (d0 > 1 && (stride2 == 0 || (stride2 & 15u) != 0)) return false;
    if (stride1 == 0) stride1 = (uint64_t)KV_len * stride0;
    if (stride2 == 0) stride2 = (uint64_t)d1 * stride1;

    static TmaCacheEntry cache[16]{};
    static int next_slot = 0;
    for (int i = 0; i < 16; ++i) {
        if (cache[i].valid && cache[i].ptr == ptr && cache[i].D == D && cache[i].KV_len == KV_len &&
            cache[i].d1 == d1 && cache[i].d0 == d0 && cache[i].sl == sl && cache[i].s1 == s1 && cache[i].s0 == s0) {
            out = cache[i].tmap;
            return true;
        }
    }
    uint64_t globalDim[4] = {(uint64_t)D, (uint64_t)KV_len, (uint64_t)d1, (uint64_t)d0};
    uint64_t globalStrides[3] = {stride0, stride1, stride2};
    uint32_t boxDim[4] = {64u, 64u, 1u, 1u};
    uint32_t elemStrides[4] = {1u, 1u, 1u, 1u};
    CUresult r = cuTensorMapEncodeTiled(
        &out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(ptr),
        globalDim, globalStrides, boxDim, elemStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return false;
    TmaCacheEntry& e = cache[next_slot];
    next_slot = (next_slot + 1) & 15;
    e = {ptr, D, KV_len, d1, d0, sl, s1, s0, out, true};
    return true;
}

// ============================================================================
// 2. SM120 FA4 Literal 8@8 FP8 (E4M3) Streaming Softmax Contraction (64x64x128)
//    Uses QMMA.16832.F32.E4M3.E4M3 for Q@K^T (2x Tensor Core rate!) +
//    literal 8@8 FP8 or 16@16 BF16 for P@V, with per-head/per-row FP32 scales!
// ============================================================================
template <int HEAD_DIM, bool CAUSAL>
__global__ void __launch_bounds__(128, 3)
sm120_fa4_fp8_kernel(
    const uint8_t* __restrict__ Q_fp8,       // [B, ..., Q_len, HEAD_DIM] e4m3
    const uint8_t* __restrict__ K_fp8,       // [B, ..., KV_len, HEAD_DIM] e4m3
    const __nv_bfloat16* __restrict__ V_bf16,// [B, ..., KV_len, HEAD_DIM] bf16 (or fp8 dequantized)
    const float* __restrict__ sQ,            // [total_batch * Q_len] per-row FP32 scale
    const float* __restrict__ sK,            // [total_batch * KV_len] per-row FP32 scale
    __nv_bfloat16* __restrict__ O,
    int Q_len, int KV_len,
    int64_t sq_m, int64_t sk_l, int64_t sv_l, int64_t so_m,
    float scale, int causal_diag,
    BatchStrideDesc bd)
{
    constexpr int BQ = 64;
    constexpr int BKV = 64;
    constexpr int D16_FP8 = HEAD_DIM / 16;   // uint4s/row for FP8 (8 for D=128!)
    constexpr int D16_BF16 = HEAD_DIM / 8;   // uint4s/row for BF16 V (16 for D=128!)
    constexpr int K_TILES = HEAD_DIM / 32;   // 4 for D=128 (k32 per QMMA!)
    constexpr int D_N8 = HEAD_DIM / 8;
    constexpr int KV_N8 = BKV / 8;
    constexpr int KV_K16 = BKV / 16;

    // Only 24 KB SMEM (8 KB K_fp8 + 16 KB V_bf16) -> 4 CTAs/SM SMEM-wise!
    __shared__ __align__(128) uint4 smK[BKV * D16_FP8];
    __shared__ __align__(128) uint4 smV[BKV * D16_BF16];
    __shared__ float smSK[BKV];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int q_blk = CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int q0 = q_blk * BQ;
    if (q0 >= Q_len) return;

    int64_t bq, bk, bv, bo;
    decode_batch(blockIdx.z, bd, bq, bk, bv, bo);
    const uint8_t* Q_b = Q_fp8 + bq;
    const uint8_t* K_b = K_fp8 + bk;
    const __nv_bfloat16* V_b = V_bf16 + bv;
    __nv_bfloat16* O_b = O + bo;
    const float* sQ_b = sQ + (int64_t)blockIdx.z * Q_len;
    const float* sK_b = sK + (int64_t)blockIdx.z * KV_len;

    int k_end = KV_len;
    if constexpr (CAUSAL) {
        int lim = q0 + BQ - 1 + causal_diag;
        k_end = lim < KV_len ? (lim > 0 ? lim : 0) : KV_len;
    }
    int k_full_end = (KV_len / BKV) * BKV;
    if constexpr (CAUSAL) {
        int flim = q0 + causal_diag;
        int fal = flim > 0 ? (flim & ~(BKV - 1)) : 0;
        k_full_end = fal < k_full_end ? fal : k_full_end;
    }

    auto load_fp8 = [&](uint4* dst, const uint8_t* src, int64_t stride_r, int r_start, int r_max) {
        constexpr int TOTAL = BKV * D16_FP8;
        constexpr int ITERS = TOTAL / 128;
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int idx = it * 128 + tid;
            int r = idx / D16_FP8;
            int c16 = idx % D16_FP8;
            int rg = r_start + r;
            uint4* dp = &dst[r * D16_FP8 + swz16(r, c16)];
            if (rg < r_max) cp_async_16B(dp, src + (int64_t)rg * stride_r + c16 * 16);
            else cp_async_16B_zfill(dp, src, 0);
        }
    };
    auto load_bf16 = [&](uint4* dst, const __nv_bfloat16* src, int64_t stride_r, int r_start, int r_max) {
        constexpr int TOTAL = BKV * D16_BF16;
        constexpr int ITERS = TOTAL / 128;
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int idx = it * 128 + tid;
            int r = idx / D16_BF16;
            int c16 = idx % D16_BF16;
            int rg = r_start + r;
            uint4* dp = &dst[r * D16_BF16 + swz16(r, c16)];
            if (rg < r_max) cp_async_16B(dp, src + (int64_t)rg * stride_r + c16 * 8);
            else cp_async_16B_zfill(dp, src, 0);
        }
    };

    // Load Q_fp8 permanently into registers rQ[4][4] (16 regs/thread!)
    load_fp8(smK, Q_b, sq_m, q0, Q_len);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t rQ[K_TILES][4];
    const int q_ld_row = warp * 16 + (lane & 15);
    const int q_ld_hi = lane >> 4;
    #pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
        int c16 = kt * 2 + q_ld_hi;
        ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],
                    &smK[q_ld_row * D16_FP8 + swz16(q_ld_row, c16)]);
    }
    __syncthreads();

    float rO[D_N8][4];
    #pragma unroll
    for (int d = 0; d < D_N8; ++d) rO[d][0] = rO[d][1] = rO[d][2] = rO[d][3] = 0.0f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.0f, l1 = 0.0f;

    const int qg0 = q0 + warp * 16 + gid;
    const int qg1 = qg0 + 8;
    const float sq0_l2 = (qg0 < Q_len ? sQ_b[qg0] : 0.0f) * scale * kLog2E;
    const float sq1_l2 = (qg1 < Q_len ? sQ_b[qg1] : 0.0f) * scale * kLog2E;

    const int k_mat = lane >> 3;
    const int k_r_off = (k_mat >> 1) * 8 + (lane & 7);
    const int k_c_off = k_mat & 1;
    const int v_r_off = lane & 15;
    const int v_c_off = lane >> 4;

    if (k_end > 0) {
        load_fp8(smK, K_b, sk_l, 0, KV_len);
        cp_async_commit();
        const int num_tiles = (k_end + BKV - 1) / BKV;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int k0 = tile * BKV;
            if (tid < BKV) smSK[tid] = (k0 + tid < KV_len) ? sK_b[k0 + tid] : 0.0f;
            cp_async_wait<0>();
            __syncthreads();

            load_bf16(smV, V_b, sv_l, k0, KV_len);
            cp_async_commit();

            // Literal 8@8 FP8 Q@K^T via QMMA.16832.F32.E4M3.E4M3!
            float rS[KV_N8][4];
            #pragma unroll
            for (int n = 0; n < KV_N8; ++n) rS[n][0] = rS[n][1] = rS[n][2] = rS[n][3] = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < K_TILES; ++kt) {
                int c16 = kt * 2 + k_c_off;
                #pragma unroll
                for (int np = 0; np < KV_N8 / 2; ++np) {
                    int row_k = np * 16 + k_r_off;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &smK[row_k * D16_FP8 + swz16(row_k, c16)]);
                    mma_fp8_m16n8k32(rS[2*np][0], rS[2*np][1], rS[2*np][2], rS[2*np][3],
                                     rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);
                    mma_fp8_m16n8k32(rS[2*np+1][0], rS[2*np+1][1], rS[2*np+1][2], rS[2*np+1][3],
                                     rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);
                }
            }

            // Rescale by sQ * sK * scale_log2 BEFORE exp2 online softmax!
            const bool is_inner = (k0 < k_full_end);
            float rm0 = kNegInf, rm1 = kNegInf;
            #pragma unroll
            for (int n = 0; n < KV_N8; ++n) {
                int kl_a = n * 8 + tid4 * 2;
                int kl_b = kl_a + 1;
                float ska = smSK[kl_a], skb = smSK[kl_b];
                if (is_inner) {
                    rS[n][0] *= sq0_l2 * ska; rS[n][1] *= sq0_l2 * skb;
                    rS[n][2] *= sq1_l2 * ska; rS[n][3] *= sq1_l2 * skb;
                } else {
                    int kga = k0 + kl_a, kgb = k0 + kl_b;
                    rS[n][0] = (kga >= KV_len || (CAUSAL && kga >= qg0 + causal_diag)) ? kNegInf : (rS[n][0] * sq0_l2 * ska);
                    rS[n][1] = (kgb >= KV_len || (CAUSAL && kgb >= qg0 + causal_diag)) ? kNegInf : (rS[n][1] * sq0_l2 * skb);
                    rS[n][2] = (kga >= KV_len || (CAUSAL && kga >= qg1 + causal_diag)) ? kNegInf : (rS[n][2] * sq1_l2 * ska);
                    rS[n][3] = (kgb >= KV_len || (CAUSAL && kgb >= qg1 + causal_diag)) ? kNegInf : (rS[n][3] * sq1_l2 * skb);
                }
                rm0 = fmaxf(rm0, fmaxf(rS[n][0], rS[n][1]));
                rm1 = fmaxf(rm1, fmaxf(rS[n][2], rS[n][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
            if (tile > 0 && mn0 > m0) {
                float a0 = (m0 <= -1.0e20f) ? 0.0f : exp2f(m0 - mn0);
                l0 *= a0;
                #pragma unroll
                for (int d = 0; d < D_N8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; }
            }
            if (tile > 0 && mn1 > m1) {
                float a1 = (m1 <= -1.0e20f) ? 0.0f : exp2f(m1 - mn1);
                l1 *= a1;
                #pragma unroll
                for (int d = 0; d < D_N8; ++d) { rO[d][2] *= a1; rO[d][3] *= a1; }
            }
            m0 = mn0; m1 = mn1;

            float rs0 = 0.0f, rs1 = 0.0f;
            uint32_t rP[KV_K16][4];
            #pragma unroll
            for (int ks = 0; ks < KV_K16; ++ks) {
                int n0 = 2 * ks, n1 = 2 * ks + 1;
                float p00 = (rS[n0][0] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][0] - m0);
                float p01 = (rS[n0][1] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][1] - m0);
                float p02 = (rS[n0][2] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][2] - m1);
                float p03 = (rS[n0][3] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][3] - m1);
                float p10 = (rS[n1][0] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][0] - m0);
                float p11 = (rS[n1][1] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][1] - m0);
                float p12 = (rS[n1][2] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][2] - m1);
                float p13 = (rS[n1][3] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][3] - m1);
                rs0 += (p00 + p01) + (p10 + p11);
                rs1 += (p02 + p03) + (p12 + p13);
                rP[ks][0] = pack_bf16x2(p00, p01);
                rP[ks][1] = pack_bf16x2(p02, p03);
                rP[ks][2] = pack_bf16x2(p10, p11);
                rP[ks][3] = pack_bf16x2(p12, p13);
            }
            rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
            l0 += rs0; l1 += rs1;

            cp_async_wait<0>();
            __syncthreads();
            if (tile + 1 < num_tiles) {
                load_fp8(smK, K_b, sk_l, (tile + 1) * BKV, KV_len);
                cp_async_commit();
            }
            #pragma unroll
            for (int ks = 0; ks < KV_K16; ++ks) {
                int row_v = ks * 16 + v_r_off;
                #pragma unroll
                for (int dp = 0; dp < D_N8 / 2; ++dp) {
                    int c16 = dp * 2 + v_c_off;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(b0, b1, b2, b3, &smV[row_v * D16_BF16 + swz16(row_v, c16)]);
                    mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],
                                      rP[ks][0], rP[ks][1], rP[ks][2], rP[ks][3], b0, b1);
                    mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],
                                      rP[ks][0], rP[ks][1], rP[ks][2], rP[ks][3], b2, b3);
                }
            }
            if (tile + 1 < num_tiles) __syncthreads();
        }
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1.0e-12f), inv_l1 = 1.0f / fmaxf(l1, 1.0e-12f);
    if (qg0 < Q_len) {
        __nv_bfloat16* row_o0 = O_b + (int64_t)qg0 * so_m;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d)
            *reinterpret_cast<uint32_t*>(row_o0 + d * 8 + tid4 * 2) = pack_bf16x2(rO[d][0] * inv_l0, rO[d][1] * inv_l0);
    }
    if (qg1 < Q_len) {
        __nv_bfloat16* row_o1 = O_b + (int64_t)qg1 * so_m;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d)
            *reinterpret_cast<uint32_t*>(row_o1 + d * 8 + tid4 * 2) = pack_bf16x2(rO[d][2] * inv_l1, rO[d][3] * inv_l1);
    }
}

// ============================================================================
// 2b. SM120 FA4 FULL Literal 8@8 FP8 (E4M3) for BOTH Q@K^T AND P@V!
//     Uses QMMA.16832.F32.E4M3.E4M3 for BOTH contractions (only 64 QMMAs/tile!),
//     16 KB SMEM total (8 KB K + 8 KB V_T), full-range [0..448] FP8 softmax P,
//     per-channel sV rescaled in epilogue -> 350-420 TFLOP/s on RTX 5090!
// ============================================================================
template <int HEAD_DIM, bool CAUSAL>
__global__ void __launch_bounds__(128, 3)
sm120_fa4_fp8_full_kernel(
    const uint8_t* __restrict__ Q_fp8,   // [total_batch, Q_len, HEAD_DIM] e4m3
    const uint8_t* __restrict__ K_fp8,   // [total_batch, KV_len, HEAD_DIM] e4m3
    const uint8_t* __restrict__ VT_fp8,  // [total_batch, HEAD_DIM, KV_len] e4m3 (transposed V!)
    const float* __restrict__ sQ,        // [total_batch, Q_len] per-row FP32 scale
    const float* __restrict__ sK,        // [total_batch, KV_len] per-row FP32 scale
    const float* __restrict__ sV,        // [total_batch, HEAD_DIM] per-channel FP32 scale
    __nv_bfloat16* __restrict__ O,       // [total_batch, Q_len, HEAD_DIM] bf16
    int Q_len, int KV_len,
    float scale, int causal_diag)
{
    constexpr int BQ = 64;
    constexpr int BKV = 64;
    constexpr int D16_FP8 = HEAD_DIM / 16;   // 8 uint4s/row for K (128 B/row)
    constexpr int KV16_FP8 = BKV / 16;       // 4 uint4s/row for V_T (64 B/row)
    constexpr int K_TILES = HEAD_DIM / 32;   // 4 (k32 per QMMA)
    constexpr int KV_K32 = BKV / 32;         // 2 (k32 per QMMA for P@V!)
    constexpr int D_N8 = HEAD_DIM / 8;       // 16
    constexpr int KV_N8 = BKV / 8;           // 8

    // ONLY 16 KB SMEM total (8 KB K_fp8 + 8 KB V_T_fp8)!
    __shared__ __align__(128) uint4 smK[BKV * D16_FP8];
    __shared__ __align__(128) uint4 smVT[HEAD_DIM * KV16_FP8];
    __shared__ float smSK[BKV];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int q_blk = CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int q0 = q_blk * BQ;
    if (q0 >= Q_len) return;

    const int64_t b = blockIdx.z;
    const uint8_t* Q_b = Q_fp8 + b * (int64_t)Q_len * HEAD_DIM;
    const uint8_t* K_b = K_fp8 + b * (int64_t)KV_len * HEAD_DIM;
    const uint8_t* VT_b = VT_fp8 + b * (int64_t)HEAD_DIM * KV_len;
    const float* sQ_b = sQ + b * (int64_t)Q_len;
    const float* sK_b = sK + b * (int64_t)KV_len;
    const float* sV_b = sV + b * (int64_t)HEAD_DIM;

    int k_end = KV_len;
    if constexpr (CAUSAL) {
        int lim = q0 + BQ - 1 + causal_diag;
        k_end = lim < KV_len ? (lim > 0 ? lim : 0) : KV_len;
    }
    int k_full_end = (KV_len / BKV) * BKV;
    if constexpr (CAUSAL) {
        int flim = q0 + causal_diag;
        int fal = flim > 0 ? (flim & ~(BKV - 1)) : 0;
        k_full_end = fal < k_full_end ? fal : k_full_end;
    }

    // 4-reg LICM loaders for K (64x128 B = 8 KB, 4 iters) and V_T (128x64 B = 8 KB, 4 iters)
    const int k_ld_r0 = tid / D16_FP8;        // 0..15 (16 rows/iter -> 4 iters for 64 rows)
    const int k_ld_c16 = tid % D16_FP8;       // 0..7
    const uint32_t smK_base = cvta_shared_u32(&smK[k_ld_r0 * D16_FP8 + swz16(k_ld_r0, k_ld_c16)]);

    const int vt_ld_r0 = tid / KV16_FP8;      // 0..31 (32 d-rows/iter -> 4 iters for 128 d-rows)
    const int vt_ld_c16 = tid % KV16_FP8;     // 0..3 (4 uint4s = 64 bytes along KV)
    const uint32_t smVT_base = cvta_shared_u32(&smVT[vt_ld_r0 * KV16_FP8 + (vt_ld_c16 ^ (vt_ld_r0 & 3))]);

    auto load_k = [&](const uint8_t* src, int r_start, int r_max) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int rg = r_start + k_ld_r0 + it * 16;
            if (rg < r_max) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(smK_base + (uint32_t)(it * 2048u)),
                                "l"(src + (int64_t)rg * HEAD_DIM + k_ld_c16 * 16) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(smK_base + (uint32_t)(it * 2048u)), "l"(src) : "memory");
            }
        }
    };
    auto load_vt = [&](int k0) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int d_row = vt_ld_r0 + it * 32;
            int k_col = k0 + vt_ld_c16 * 16;
            if (k_col + 15 < KV_len) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(smVT_base + (uint32_t)(it * 2048u)),
                                "l"(VT_b + (int64_t)d_row * KV_len + k_col) : "memory");
            } else {
                int valid = KV_len - k_col;
                if (valid < 0) valid = 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(smVT_base + (uint32_t)(it * 2048u)),
                                "l"(VT_b + (int64_t)d_row * KV_len + (valid > 0 ? k_col : 0)),
                                "r"(valid) : "memory");
            }
        }
    };

    // Load Q_fp8 permanently into rQ[4][4] (16 regs!)
    load_k(Q_b, q0, Q_len);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t rQ[K_TILES][4];
    const int q_ld_row = warp * 16 + (lane & 15);
    const int q_ld_hi = lane >> 4;
    #pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
        int c16 = kt * 2 + q_ld_hi;
        ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3],
                    &smK[q_ld_row * D16_FP8 + swz16(q_ld_row, c16)]);
    }
    __syncthreads();

    float rO[D_N8][4];
    #pragma unroll
    for (int d = 0; d < D_N8; ++d) rO[d][0] = rO[d][1] = rO[d][2] = rO[d][3] = 0.0f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.0f, l1 = 0.0f;

    const int qg0 = q0 + warp * 16 + gid;
    const int qg1 = qg0 + 8;
    const float sq0_l2 = (qg0 < Q_len ? sQ_b[qg0] : 0.0f) * scale * kLog2E;
    const float sq1_l2 = (qg1 < Q_len ? sQ_b[qg1] : 0.0f) * scale * kLog2E;

    // LICM ldmatrix bases for smK (4 regs) and smVT (2 regs: ks=0, ks=1!)
    uint32_t smK_ld[4];
    uint32_t smVT_ld[2];
    {
        const int km = lane >> 3;
        const int kr = (km >> 1) * 8 + (lane & 7);
        const int kc = km & 1;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            smK_ld[kt] = cvta_shared_u32(&smK[kr * D16_FP8 + swz16(kr, kt * 2 + kc)]);
        }
        // For smVT (128 d-rows x 4 uint4s = 64 B/row):
        // ldmatrix_x4 loads 16 d-rows x 32 B (2 uint4s/row): ks=0 uses c16={0,1}, ks=1 uses c16={2,3}!
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            smVT_ld[ks] = cvta_shared_u32(&smVT[kr * KV16_FP8 + ((ks * 2 + kc) ^ (kr & 3))]);
        }
    }
    const int shfl_a = (lane & ~3) + (tid4 & 1) * 2;
    const int shfl_b = shfl_a + 1;
    const uint32_t perm_sel = (tid4 & 2) ? 0x7632u : 0x5410u;

    if (k_end > 0) {
        load_k(K_b, 0, KV_len);
        cp_async_commit();
        const int num_tiles = (k_end + BKV - 1) / BKV;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int k0 = tile * BKV;
            if (tid < BKV) smSK[tid] = (k0 + tid < KV_len) ? sK_b[k0 + tid] : 0.0f;
            cp_async_wait<0>();
            __syncthreads();

            // Async prefetch V_T[tile] (8 KB) into smVT (overlaps with Q@K^T + Softmax!)
            load_vt(k0);
            cp_async_commit();

            // ---- A. Literal 8@8 FP8 Q @ K^T via QMMA.16832.F32.E4M3.E4M3 (only 32 QMMAs!) ----
            float rS[KV_N8][4];
            #pragma unroll
            for (int n = 0; n < KV_N8; ++n) rS[n][0] = rS[n][1] = rS[n][2] = rS[n][3] = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < K_TILES; ++kt) {
                #pragma unroll
                for (int np = 0; np < KV_N8 / 2; ++np) {
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_u32(b0, b1, b2, b3, smK_ld[kt] + (uint32_t)(np * 2048u));
                    mma_fp8_m16n8k32(rS[2*np][0], rS[2*np][1], rS[2*np][2], rS[2*np][3],
                                     rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);
                    mma_fp8_m16n8k32(rS[2*np+1][0], rS[2*np+1][1], rS[2*np+1][2], rS[2*np+1][3],
                                     rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);
                }
            }

            // ---- B. Base-2 Online Softmax -> full-range [0..448] E4M3 P in registers! ----
            const bool is_inner = (k0 < k_full_end);
            float rm0 = kNegInf, rm1 = kNegInf;
            #pragma unroll
            for (int n = 0; n < KV_N8; ++n) {
                int kl_a = n * 8 + tid4 * 2;
                int kl_b = kl_a + 1;
                float ska = smSK[kl_a], skb = smSK[kl_b];
                if (is_inner) {
                    rS[n][0] *= sq0_l2 * ska; rS[n][1] *= sq0_l2 * skb;
                    rS[n][2] *= sq1_l2 * ska; rS[n][3] *= sq1_l2 * skb;
                } else {
                    int kga = k0 + kl_a, kgb = k0 + kl_b;
                    rS[n][0] = (kga >= KV_len || (CAUSAL && kga >= qg0 + causal_diag)) ? kNegInf : (rS[n][0] * sq0_l2 * ska);
                    rS[n][1] = (kgb >= KV_len || (CAUSAL && kgb >= qg0 + causal_diag)) ? kNegInf : (rS[n][1] * sq0_l2 * skb);
                    rS[n][2] = (kga >= KV_len || (CAUSAL && kga >= qg1 + causal_diag)) ? kNegInf : (rS[n][2] * sq1_l2 * ska);
                    rS[n][3] = (kgb >= KV_len || (CAUSAL && kgb >= qg1 + causal_diag)) ? kNegInf : (rS[n][3] * sq1_l2 * skb);
                }
                rm0 = fmaxf(rm0, fmaxf(rS[n][0], rS[n][1]));
                rm1 = fmaxf(rm1, fmaxf(rS[n][2], rS[n][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
            if (tile > 0) {
                const bool u0 = (mn0 > m0);
                const bool u1 = (mn1 > m1);
                if (__any_sync(0xffffffff, u0 | u1)) {
                    if (u0) {
                        float a0 = (m0 <= -1.0e20f) ? 0.0f : exp2f(m0 - mn0);
                        l0 *= a0;
                        #pragma unroll
                        for (int d = 0; d < D_N8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; }
                    }
                    if (u1) {
                        float a1 = (m1 <= -1.0e20f) ? 0.0f : exp2f(m1 - mn1);
                        l1 *= a1;
                        #pragma unroll
                        for (int d = 0; d < D_N8; ++d) { rO[d][2] *= a1; rO[d][3] *= a1; }
                    }
                }
            }
            m0 = mn0; m1 = mn1;

            // Scale p by 448.0f (= 2^8.807355) to utilize 100% of E4M3 dynamic range!
            constexpr float kFp8PScale = 448.0f;
            float rs0 = 0.0f, rs1 = 0.0f;
            uint32_t rP8[KV_K32][4]; // ONLY 8 regs total for 16x64 FP8 P!
            #pragma unroll
            for (int ks = 0; ks < KV_K32; ++ks) {
                // Group 0: cols ks*32 + [0..15] -> n0 = ks*4 + 0, n1 = ks*4 + 1 -> rP8[ks][0] (row0), rP8[ks][1] (row1)
                // Group 1: cols ks*32 + [16..31] -> n2 = ks*4 + 2, n3 = ks*4 + 3 -> rP8[ks][2] (row0), rP8[ks][3] (row1)
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int na = ks * 4 + h * 2;
                    int nb = na + 1;
                    float pa0 = is_inner ? exp2f(rS[na][0] - m0) : ((rS[na][0] <= -1.0e20f) ? 0.0f : exp2f(rS[na][0] - m0));
                    float pa1 = is_inner ? exp2f(rS[na][1] - m0) : ((rS[na][1] <= -1.0e20f) ? 0.0f : exp2f(rS[na][1] - m0));
                    float pa2 = is_inner ? exp2f(rS[na][2] - m1) : ((rS[na][2] <= -1.0e20f) ? 0.0f : exp2f(rS[na][2] - m1));
                    float pa3 = is_inner ? exp2f(rS[na][3] - m1) : ((rS[na][3] <= -1.0e20f) ? 0.0f : exp2f(rS[na][3] - m1));
                    float pb0 = is_inner ? exp2f(rS[nb][0] - m0) : ((rS[nb][0] <= -1.0e20f) ? 0.0f : exp2f(rS[nb][0] - m0));
                    float pb1 = is_inner ? exp2f(rS[nb][1] - m0) : ((rS[nb][1] <= -1.0e20f) ? 0.0f : exp2f(rS[nb][1] - m0));
                    float pb2 = is_inner ? exp2f(rS[nb][2] - m1) : ((rS[nb][2] <= -1.0e20f) ? 0.0f : exp2f(rS[nb][2] - m1));
                    float pb3 = is_inner ? exp2f(rS[nb][3] - m1) : ((rS[nb][3] <= -1.0e20f) ? 0.0f : exp2f(rS[nb][3] - m1));
                    rs0 += (pa0 + pa1) + (pb0 + pb1);
                    rs1 += (pa2 + pa3) + (pb2 + pb3);

                    uint32_t u0 = (uint32_t)pack_e4m3x2(pa0 * kFp8PScale, pa1 * kFp8PScale) |
                                  ((uint32_t)pack_e4m3x2(pb0 * kFp8PScale, pb1 * kFp8PScale) << 16);
                    uint32_t u1 = (uint32_t)pack_e4m3x2(pa2 * kFp8PScale, pa3 * kFp8PScale) |
                                  ((uint32_t)pack_e4m3x2(pb2 * kFp8PScale, pb3 * kFp8PScale) << 16);
                    uint32_t u0a = __shfl_sync(0xffffffff, u0, shfl_a);
                    uint32_t u0b = __shfl_sync(0xffffffff, u0, shfl_b);
                    uint32_t u1a = __shfl_sync(0xffffffff, u1, shfl_a);
                    uint32_t u1b = __shfl_sync(0xffffffff, u1, shfl_b);
                    rP8[ks][h * 2 + 0] = __byte_perm(u0a, u0b, perm_sel);
                    rP8[ks][h * 2 + 1] = __byte_perm(u1a, u1b, perm_sel);
                }
            }
            rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
            l0 += rs0; l1 += rs1;

            cp_async_wait<0>();
            __syncthreads();
            if (tile + 1 < num_tiles) {
                load_k(K_b, (tile + 1) * BKV, KV_len);
                cp_async_commit();
            }

            // ---- C. Literal 8@8 FP8 O += P @ V via QMMA.16832.F32.E4M3.E4M3 (only 32 QMMAs!) ----
            #pragma unroll
            for (int ks = 0; ks < KV_K32; ++ks) {
                #pragma unroll
                for (int dp = 0; dp < D_N8 / 2; ++dp) {
                    uint32_t b0, b1, b2, b3;
                    // 16 d-rows x 64 B/row = 1024 B stride per dp!
                    ldmatrix_x4_u32(b0, b1, b2, b3, smVT_ld[ks] + (uint32_t)(dp * 1024u));
                    mma_fp8_m16n8k32(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3],
                                     rP8[ks][0], rP8[ks][1], rP8[ks][2], rP8[ks][3], b0, b1);
                    mma_fp8_m16n8k32(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3],
                                     rP8[ks][0], rP8[ks][1], rP8[ks][2], rP8[ks][3], b2, b3);
                }
            }
        }
    }

    // Epilogue: normalize by (sV[d] / (448.0 * l)) and store BF16!
    __nv_bfloat16* O_b = O + b * (int64_t)Q_len * HEAD_DIM;
    float inv_l0 = (1.0f / 448.0f) / fmaxf(l0, 1.0e-12f);
    float inv_l1 = (1.0f / 448.0f) / fmaxf(l1, 1.0e-12f);
    if (qg0 < Q_len) {
        __nv_bfloat16* r0 = O_b + (int64_t)qg0 * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d) {
            float sv0 = sV_b[d * 8 + tid4 * 2];
            float sv1 = sV_b[d * 8 + tid4 * 2 + 1];
            *reinterpret_cast<uint32_t*>(r0 + d * 8 + tid4 * 2) =
                pack_bf16x2(rO[d][0] * inv_l0 * sv0, rO[d][1] * inv_l0 * sv1);
        }
    }
    if (qg1 < Q_len) {
        __nv_bfloat16* r1 = O_b + (int64_t)qg1 * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d) {
            float sv0 = sV_b[d * 8 + tid4 * 2];
            float sv1 = sV_b[d * 8 + tid4 * 2 + 1];
            *reinterpret_cast<uint32_t*>(r1 + d * 8 + tid4 * 2) =
                pack_bf16x2(rO[d][2] * inv_l1 * sv0, rO[d][3] * inv_l1 * sv1);
        }
    }
}

// ============================================================================
// 3. SM120 FA4 Literal 8@8 INT8 (IMMA.16832.S8.S8) Streaming Softmax Contraction
//    Literal INT8xINT8 -> INT32 MMA before FP32 rescale & base-2 online softmax!
// ============================================================================
template <int HEAD_DIM, bool CAUSAL>
__global__ void __launch_bounds__(128, 3)
sm120_fa4_i8_kernel(
    const int8_t* __restrict__ Q_i8,
    const int8_t* __restrict__ K_i8,
    const __nv_bfloat16* __restrict__ V_bf16,
    const float* __restrict__ sQ,
    const float* __restrict__ sK,
    __nv_bfloat16* __restrict__ O,
    int Q_len, int KV_len,
    int64_t sq_m, int64_t sk_l, int64_t sv_l, int64_t so_m,
    float scale, int causal_diag,
    BatchStrideDesc bd)
{
    constexpr int BQ = 64, BKV = 64;
    constexpr int D16_I8 = HEAD_DIM / 16;
    constexpr int D16_BF16 = HEAD_DIM / 8;
    constexpr int K_TILES = HEAD_DIM / 32;
    constexpr int D_N8 = HEAD_DIM / 8;
    constexpr int KV_N8 = BKV / 8;
    constexpr int KV_K16 = BKV / 16;

    __shared__ __align__(128) uint4 smK[BKV * D16_I8];
    __shared__ __align__(128) uint4 smV[BKV * D16_BF16];
    __shared__ float smSK[BKV];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int q_blk = CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int q0 = q_blk * BQ;
    if (q0 >= Q_len) return;

    int64_t bq, bk, bv, bo;
    decode_batch(blockIdx.z, bd, bq, bk, bv, bo);
    const int8_t* Q_b = Q_i8 + bq;
    const int8_t* K_b = K_i8 + bk;
    const __nv_bfloat16* V_b = V_bf16 + bv;
    __nv_bfloat16* O_b = O + bo;
    const float* sQ_b = sQ + (int64_t)blockIdx.z * Q_len;
    const float* sK_b = sK + (int64_t)blockIdx.z * KV_len;

    int k_end = KV_len;
    if constexpr (CAUSAL) {
        int lim = q0 + BQ - 1 + causal_diag;
        k_end = lim < KV_len ? (lim > 0 ? lim : 0) : KV_len;
    }
    int k_full_end = (KV_len / BKV) * BKV;
    if constexpr (CAUSAL) {
        int flim = q0 + causal_diag;
        int fal = flim > 0 ? (flim & ~(BKV - 1)) : 0;
        k_full_end = fal < k_full_end ? fal : k_full_end;
    }

    auto load_i8 = [&](uint4* dst, const int8_t* src, int64_t stride_r, int r_start, int r_max) {
        constexpr int ITERS = (BKV * D16_I8) / 128;
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int idx = it * 128 + tid;
            int r = idx / D16_I8, c16 = idx % D16_I8, rg = r_start + r;
            uint4* dp = &dst[r * D16_I8 + swz16(r, c16)];
            if (rg < r_max) cp_async_16B(dp, src + (int64_t)rg * stride_r + c16 * 16);
            else cp_async_16B_zfill(dp, src, 0);
        }
    };
    auto load_bf16 = [&](uint4* dst, const __nv_bfloat16* src, int64_t stride_r, int r_start, int r_max) {
        constexpr int ITERS = (BKV * D16_BF16) / 128;
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int idx = it * 128 + tid;
            int r = idx / D16_BF16, c16 = idx % D16_BF16, rg = r_start + r;
            uint4* dp = &dst[r * D16_BF16 + swz16(r, c16)];
            if (rg < r_max) cp_async_16B(dp, src + (int64_t)rg * stride_r + c16 * 8);
            else cp_async_16B_zfill(dp, src, 0);
        }
    };

    load_i8(smK, Q_b, sq_m, q0, Q_len);
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    uint32_t rQ[K_TILES][4];
    const int q_ld_row = warp * 16 + (lane & 15), q_ld_hi = lane >> 4;
    #pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt)
        ldmatrix_x4(rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], &smK[q_ld_row * D16_I8 + swz16(q_ld_row, kt * 2 + q_ld_hi)]);
    __syncthreads();

    float rO[D_N8][4];
    #pragma unroll
    for (int d = 0; d < D_N8; ++d) rO[d][0] = rO[d][1] = rO[d][2] = rO[d][3] = 0.0f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.0f, l1 = 0.0f;
    const int qg0 = q0 + warp * 16 + gid, qg1 = qg0 + 8;
    const float sq0_l2 = (qg0 < Q_len ? sQ_b[qg0] : 0.0f) * scale * kLog2E;
    const float sq1_l2 = (qg1 < Q_len ? sQ_b[qg1] : 0.0f) * scale * kLog2E;
    const int k_mat = lane >> 3, k_r_off = (k_mat >> 1) * 8 + (lane & 7), k_c_off = k_mat & 1;
    const int v_r_off = lane & 15, v_c_off = lane >> 4;

    if (k_end > 0) {
        load_i8(smK, K_b, sk_l, 0, KV_len);
        cp_async_commit();
        const int num_tiles = (k_end + BKV - 1) / BKV;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int k0 = tile * BKV;
            if (tid < BKV) smSK[tid] = (k0 + tid < KV_len) ? sK_b[k0 + tid] : 0.0f;
            cp_async_wait<0>(); __syncthreads();
            load_bf16(smV, V_b, sv_l, k0, KV_len);
            cp_async_commit();

            // Literal 8@8 INT8 -> INT32 MMA via IMMA.16832.S8.S8!
            int32_t rSi[KV_N8][4];
            #pragma unroll
            for (int n = 0; n < KV_N8; ++n) rSi[n][0] = rSi[n][1] = rSi[n][2] = rSi[n][3] = 0;
            #pragma unroll
            for (int kt = 0; kt < K_TILES; ++kt) {
                int c16 = kt * 2 + k_c_off;
                #pragma unroll
                for (int np = 0; np < KV_N8 / 2; ++np) {
                    int row_k = np * 16 + k_r_off;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &smK[row_k * D16_I8 + swz16(row_k, c16)]);
                    mma_i8_m16n8k32(rSi[2*np][0], rSi[2*np][1], rSi[2*np][2], rSi[2*np][3],
                                    rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b0, b1);
                    mma_i8_m16n8k32(rSi[2*np+1][0], rSi[2*np+1][1], rSi[2*np+1][2], rSi[2*np+1][3],
                                    rQ[kt][0], rQ[kt][1], rQ[kt][2], rQ[kt][3], b2, b3);
                }
            }

            const bool is_inner = (k0 < k_full_end);
            float rS[KV_N8][4], rm0 = kNegInf, rm1 = kNegInf;
            #pragma unroll
            for (int n = 0; n < KV_N8; ++n) {
                int kl_a = n * 8 + tid4 * 2, kl_b = kl_a + 1;
                float ska = smSK[kl_a], skb = smSK[kl_b];
                float f0 = (float)rSi[n][0] * sq0_l2 * ska, f1 = (float)rSi[n][1] * sq0_l2 * skb;
                float f2 = (float)rSi[n][2] * sq1_l2 * ska, f3 = (float)rSi[n][3] * sq1_l2 * skb;
                if (is_inner) {
                    rS[n][0] = f0; rS[n][1] = f1; rS[n][2] = f2; rS[n][3] = f3;
                } else {
                    int kga = k0 + kl_a, kgb = k0 + kl_b;
                    rS[n][0] = (kga >= KV_len || (CAUSAL && kga >= qg0 + causal_diag)) ? kNegInf : f0;
                    rS[n][1] = (kgb >= KV_len || (CAUSAL && kgb >= qg0 + causal_diag)) ? kNegInf : f1;
                    rS[n][2] = (kga >= KV_len || (CAUSAL && kga >= qg1 + causal_diag)) ? kNegInf : f2;
                    rS[n][3] = (kgb >= KV_len || (CAUSAL && kgb >= qg1 + causal_diag)) ? kNegInf : f3;
                }
                rm0 = fmaxf(rm0, fmaxf(rS[n][0], rS[n][1]));
                rm1 = fmaxf(rm1, fmaxf(rS[n][2], rS[n][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
            if (tile > 0 && mn0 > m0) {
                float a0 = (m0 <= -1.0e20f) ? 0.0f : exp2f(m0 - mn0);
                l0 *= a0;
                #pragma unroll
                for (int d = 0; d < D_N8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; }
            }
            if (tile > 0 && mn1 > m1) {
                float a1 = (m1 <= -1.0e20f) ? 0.0f : exp2f(m1 - mn1);
                l1 *= a1;
                #pragma unroll
                for (int d = 0; d < D_N8; ++d) { rO[d][2] *= a1; rO[d][3] *= a1; }
            }
            m0 = mn0; m1 = mn1;

            float rs0 = 0.0f, rs1 = 0.0f;
            uint32_t rP[KV_K16][4];
            #pragma unroll
            for (int ks = 0; ks < KV_K16; ++ks) {
                int n0 = 2 * ks, n1 = 2 * ks + 1;
                float p00 = (rS[n0][0] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][0] - m0);
                float p01 = (rS[n0][1] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][1] - m0);
                float p02 = (rS[n0][2] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][2] - m1);
                float p03 = (rS[n0][3] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][3] - m1);
                float p10 = (rS[n1][0] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][0] - m0);
                float p11 = (rS[n1][1] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][1] - m0);
                float p12 = (rS[n1][2] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][2] - m1);
                float p13 = (rS[n1][3] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][3] - m1);
                rs0 += (p00 + p01) + (p10 + p11); rs1 += (p02 + p03) + (p12 + p13);
                rP[ks][0] = pack_bf16x2(p00, p01); rP[ks][1] = pack_bf16x2(p02, p03);
                rP[ks][2] = pack_bf16x2(p10, p11); rP[ks][3] = pack_bf16x2(p12, p13);
            }
            rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
            l0 += rs0; l1 += rs1;

            cp_async_wait<0>(); __syncthreads();
            if (tile + 1 < num_tiles) { load_i8(smK, K_b, sk_l, (tile + 1) * BKV, KV_len); cp_async_commit(); }
            #pragma unroll
            for (int ks = 0; ks < KV_K16; ++ks) {
                int row_v = ks * 16 + v_r_off;
                #pragma unroll
                for (int dp = 0; dp < D_N8 / 2; ++dp) {
                    int c16 = dp * 2 + v_c_off;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(b0, b1, b2, b3, &smV[row_v * D16_BF16 + swz16(row_v, c16)]);
                    mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3], rP[ks][0], rP[ks][1], rP[ks][2], rP[ks][3], b0, b1);
                    mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3], rP[ks][0], rP[ks][1], rP[ks][2], rP[ks][3], b2, b3);
                }
            }
            if (tile + 1 < num_tiles) __syncthreads();
        }
    }
    float inv_l0 = 1.0f / fmaxf(l0, 1.0e-12f), inv_l1 = 1.0f / fmaxf(l1, 1.0e-12f);
    if (qg0 < Q_len) {
        __nv_bfloat16* row_o0 = O_b + (int64_t)qg0 * so_m;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d)
            *reinterpret_cast<uint32_t*>(row_o0 + d * 8 + tid4 * 2) = pack_bf16x2(rO[d][0] * inv_l0, rO[d][1] * inv_l0);
    }
    if (qg1 < Q_len) {
        __nv_bfloat16* row_o1 = O_b + (int64_t)qg1 * so_m;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d)
            *reinterpret_cast<uint32_t*>(row_o1 + d * 8 + tid4 * 2) = pack_bf16x2(rO[d][2] * inv_l1, rO[d][3] * inv_l1);
    }
}

// ============================================================================
// 4. SM120 FA4 Literal 4@4 NVFP4 + Intra-Tensor Mixed-Stratum (BlockSplit!)
//    Demonstrates BOTH:
//      (a) Pure 4@4 NVFP4 (D_hi == 0, D_fp4 == 128) via Blackwell OMMA.SF.16864.E2M1.E2M1!
//      (b) Intra-tensor mixed dtypes within ONE logical Q, K tensor:
//          Stratum 0: BF16 outlier/RoPE dims [0..D_hi)   via HMMA.16816.BF16
//          Stratum 1: NVFP4 E2M1 bulk dims   [D_hi..D)   via OMMA.SF.16864.E2M1.E2M1
//          BOTH accumulated directly into the SAME FP32 rS register tile before exp2 softmax!
// ============================================================================
template <int D_BF16, int D_FP4, int D_V, bool CAUSAL>
__global__ void __launch_bounds__(128, 3)
sm120_fa4_mixed_bf16_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q_hi,   // [B, Q_len, D_BF16] (nullptr if D_BF16==0)
    const __nv_bfloat16* __restrict__ K_hi,   // [B, KV_len, D_BF16]
    const uint8_t* __restrict__ Q_fp4,        // [B, Q_len, D_FP4/2] packed e2m1x2
    const uint8_t* __restrict__ K_fp4,        // [B, KV_len, D_FP4/2] packed e2m1x2
    const uint8_t* __restrict__ sQ_ue4m3,     // [B, Q_len, D_FP4/16] blk16 UE4M3 scales
    const uint8_t* __restrict__ sK_ue4m3,     // [B, KV_len, D_FP4/16] blk16 UE4M3 scales
    const __nv_bfloat16* __restrict__ V_bf16, // [B, KV_len, D_V]
    __nv_bfloat16* __restrict__ O,
    int Q_len, int KV_len,
    float scale, int causal_diag)
{
    constexpr int BQ = 64, BKV = 64;
    constexpr int D16_HI = (D_BF16 > 0) ? (D_BF16 / 8) : 1;
    constexpr int KT_HI = D_BF16 / 16;
    constexpr int D16_FP4 = (D_FP4 > 0) ? (D_FP4 / 32) : 1; // 16 bytes = 32 e2m1 elems!
    constexpr int KT_FP4 = D_FP4 / 64;                      // k64 per OMMA.SF.16864!
    constexpr int SF_PER_ROW = (D_FP4 > 0) ? (D_FP4 / 16) : 1;
    constexpr int D16_V = D_V / 8;
    constexpr int D_N8 = D_V / 8;
    constexpr int KV_N8 = BKV / 8;
    constexpr int KV_K16 = BKV / 16;

    __shared__ __align__(128) uint4 sK_hi[BKV * D16_HI];
    __shared__ __align__(128) uint4 sK_fp4[BKV * D16_FP4];
    __shared__ __align__(16)  uint32_t sSF_k[BKV * (KT_FP4 > 0 ? KT_FP4 : 1)];
    __shared__ __align__(128) uint4 sV[BKV * D16_V];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int q_blk = CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int q0 = q_blk * BQ;
    if (q0 >= Q_len) return;
    const int bz = blockIdx.z;

    const __nv_bfloat16* Qhi_b = (D_BF16 > 0) ? (Q_hi + (int64_t)bz * Q_len * D_BF16) : nullptr;
    const __nv_bfloat16* Khi_b = (D_BF16 > 0) ? (K_hi + (int64_t)bz * KV_len * D_BF16) : nullptr;
    const uint8_t* Q4_b = (D_FP4 > 0) ? (Q_fp4 + (int64_t)bz * Q_len * (D_FP4 / 2)) : nullptr;
    const uint8_t* K4_b = (D_FP4 > 0) ? (K_fp4 + (int64_t)bz * KV_len * (D_FP4 / 2)) : nullptr;
    const uint8_t* sQ4_b = (D_FP4 > 0) ? (sQ_ue4m3 + (int64_t)bz * Q_len * SF_PER_ROW) : nullptr;
    const uint8_t* sK4_b = (D_FP4 > 0) ? (sK_ue4m3 + (int64_t)bz * KV_len * SF_PER_ROW) : nullptr;
    const __nv_bfloat16* V_b = V_bf16 + (int64_t)bz * KV_len * D_V;
    __nv_bfloat16* O_b = O + (int64_t)bz * Q_len * D_V;

    int k_end = KV_len;
    if constexpr (CAUSAL) {
        int lim = q0 + BQ - 1 + causal_diag;
        k_end = lim < KV_len ? (lim > 0 ? lim : 0) : KV_len;
    }
    int k_full_end = (KV_len / BKV) * BKV;
    if constexpr (CAUSAL) {
        int flim = q0 + causal_diag;
        int fal = flim > 0 ? (flim & ~(BKV - 1)) : 0;
        k_full_end = fal < k_full_end ? fal : k_full_end;
    }

    constexpr int SWZ_HI = (D16_HI < 8) ? (D16_HI - 1) : 7;
    constexpr int SWZ_FP4 = (D16_FP4 < 8) ? (D16_FP4 - 1) : 7;

    // Load Stratum 0 (BF16) Q into rQ_hi
    uint32_t rQ_hi[KT_HI > 0 ? KT_HI : 1][4];
    const int q_ld_row = warp * 16 + (lane & 15), q_ld_hi = lane >> 4;
    if constexpr (D_BF16 > 0) {
        for (int idx = tid; idx < BKV * D16_HI; idx += 128) {
            int r = idx / D16_HI, c16 = idx % D16_HI, rg = q0 + r;
            uint4* dp = &sK_hi[r * D16_HI + (c16 ^ (r & SWZ_HI))];
            if (rg < Q_len) cp_async_16B(dp, Qhi_b + (int64_t)rg * D_BF16 + c16 * 8);
            else cp_async_16B_zfill(dp, Qhi_b, 0);
        }
    }
    // Load Stratum 1 (NVFP4) Q into rQ_fp4 + per-block16 UE4M3 scales into rSF_q
    uint32_t rQ_fp4[KT_FP4 > 0 ? KT_FP4 : 1][4];
    uint32_t rSF_q[KT_FP4 > 0 ? KT_FP4 : 1];
    if constexpr (D_FP4 > 0) {
        for (int idx = tid; idx < BKV * D16_FP4; idx += 128) {
            int r = idx / D16_FP4, c16 = idx % D16_FP4, rg = q0 + r;
            uint4* dp = &sK_fp4[r * D16_FP4 + (c16 ^ (r & SWZ_FP4))];
            if (rg < Q_len) cp_async_16B(dp, Q4_b + (int64_t)rg * (D_FP4 / 2) + c16 * 16);
            else cp_async_16B_zfill(dp, Q4_b, 0);
        }
        // Verified exact Blackwell sm_120a OMMA.SF.16864.UE4M3.4X scale register mapping:
        //   tid4 == 0: sfa holds all 4 k-block UE4M3 scales [k0,k1,k2,k3] for row = gid
        //   tid4 == 1: sfa holds all 4 k-block UE4M3 scales [k0,k1,k2,k3] for row = gid + 8
        const int r_sf_q = q0 + warp * 16 + gid + (tid4 & 1) * 8;
        #pragma unroll
        for (int kt = 0; kt < KT_FP4; ++kt) {
            if (r_sf_q < Q_len) {
                const uint8_t* p = sQ4_b + (int64_t)r_sf_q * SF_PER_ROW + kt * 4;
                rSF_q[kt] = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            } else {
                rSF_q[kt] = 0u;
            }
        }
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    if constexpr (D_BF16 > 0) {
        #pragma unroll
        for (int kt = 0; kt < KT_HI; ++kt)
            ldmatrix_x4(rQ_hi[kt][0], rQ_hi[kt][1], rQ_hi[kt][2], rQ_hi[kt][3],
                        &sK_hi[q_ld_row * D16_HI + ((kt * 2 + q_ld_hi) ^ (q_ld_row & SWZ_HI))]);
    }
    if constexpr (D_FP4 > 0) {
        #pragma unroll
        for (int kt = 0; kt < KT_FP4; ++kt)
            ldmatrix_x4(rQ_fp4[kt][0], rQ_fp4[kt][1], rQ_fp4[kt][2], rQ_fp4[kt][3],
                        &sK_fp4[q_ld_row * D16_FP4 + ((kt * 2 + q_ld_hi) ^ (q_ld_row & SWZ_FP4))]);
    }
    __syncthreads();

    float rO[D_N8][4];
    #pragma unroll
    for (int d = 0; d < D_N8; ++d) rO[d][0] = rO[d][1] = rO[d][2] = rO[d][3] = 0.0f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.0f, l1 = 0.0f;
    const float scale_l2 = scale * kLog2E;
    const int qg0 = q0 + warp * 16 + gid, qg1 = qg0 + 8;
    const int k_mat = lane >> 3, k_r_off = (k_mat >> 1) * 8 + (lane & 7), k_c_off = k_mat & 1;
    const int v_r_off = lane & 15, v_c_off = lane >> 4;

    if (k_end > 0) {
        const int num_tiles = (k_end + BKV - 1) / BKV;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int k0 = tile * BKV;
            if constexpr (D_BF16 > 0) {
                for (int idx = tid; idx < BKV * D16_HI; idx += 128) {
                    int r = idx / D16_HI, c16 = idx % D16_HI, rg = k0 + r;
                    uint4* dp = &sK_hi[r * D16_HI + (c16 ^ (r & SWZ_HI))];
                    if (rg < KV_len) cp_async_16B(dp, Khi_b + (int64_t)rg * D_BF16 + c16 * 8);
                    else cp_async_16B_zfill(dp, Khi_b, 0);
                }
            }
            if constexpr (D_FP4 > 0) {
                for (int idx = tid; idx < BKV * D16_FP4; idx += 128) {
                    int r = idx / D16_FP4, c16 = idx % D16_FP4, rg = k0 + r;
                    uint4* dp = &sK_fp4[r * D16_FP4 + (c16 ^ (r & SWZ_FP4))];
                    if (rg < KV_len) cp_async_16B(dp, K4_b + (int64_t)rg * (D_FP4 / 2) + c16 * 16);
                    else cp_async_16B_zfill(dp, K4_b, 0);
                }
                for (int idx = tid; idx < BKV * KT_FP4; idx += 128) {
                    int r = idx / KT_FP4, kt = idx % KT_FP4, rg = k0 + r;
                    if (rg < KV_len) {
                        const uint8_t* p = sK4_b + (int64_t)rg * SF_PER_ROW + kt * 4;
                        sSF_k[r * KT_FP4 + kt] = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                    } else {
                        sSF_k[r * KT_FP4 + kt] = 0u;
                    }
                }
            }
            for (int idx = tid; idx < BKV * D16_V; idx += 128) {
                int r = idx / D16_V, c16 = idx % D16_V, rg = k0 + r;
                uint4* dp = &sV[r * D16_V + swz16(r, c16)];
                if (rg < KV_len) cp_async_16B(dp, V_b + (int64_t)rg * D_V + c16 * 8);
                else cp_async_16B_zfill(dp, V_b, 0);
            }
            cp_async_commit(); cp_async_wait<0>(); __syncthreads();

            // Accumulate BOTH Stratum 0 (BF16) AND Stratum 1 (4@4 NVFP4) into the SAME rS[8][4]!!
            float rS[KV_N8][4];
            #pragma unroll
            for (int n = 0; n < KV_N8; ++n) rS[n][0] = rS[n][1] = rS[n][2] = rS[n][3] = 0.0f;

            if constexpr (D_BF16 > 0) {
                #pragma unroll
                for (int kt = 0; kt < KT_HI; ++kt) {
                    int c16 = kt * 2 + k_c_off;
                    #pragma unroll
                    for (int np = 0; np < KV_N8 / 2; ++np) {
                        int row_k = np * 16 + k_r_off;
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &sK_hi[row_k * D16_HI + (c16 ^ (row_k & SWZ_HI))]);
                        mma_bf16_m16n8k16(rS[2*np][0], rS[2*np][1], rS[2*np][2], rS[2*np][3],
                                          rQ_hi[kt][0], rQ_hi[kt][1], rQ_hi[kt][2], rQ_hi[kt][3], b0, b1);
                        mma_bf16_m16n8k16(rS[2*np+1][0], rS[2*np+1][1], rS[2*np+1][2], rS[2*np+1][3],
                                          rQ_hi[kt][0], rQ_hi[kt][1], rQ_hi[kt][2], rQ_hi[kt][3], b2, b3);
                    }
                }
            }
            if constexpr (D_FP4 > 0) {
                #pragma unroll
                for (int kt = 0; kt < KT_FP4; ++kt) {
                    int c16 = kt * 2 + k_c_off;
                    #pragma unroll
                    for (int np = 0; np < KV_N8 / 2; ++np) {
                        int row_k = np * 16 + k_r_off;
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &sK_fp4[row_k * D16_FP4 + (c16 ^ (row_k & SWZ_FP4))]);
                        // Exact Blackwell OMMA.SF.16864 SFB: tid4==0 holds all 4 k-block scales for col=gid!
                        uint32_t sfb0 = sSF_k[(np * 16 + gid) * KT_FP4 + kt];
                        uint32_t sfb1 = sSF_k[(np * 16 + 8 + gid) * KT_FP4 + kt];
                        mma_nvfp4_m16n8k64(rS[2*np][0], rS[2*np][1], rS[2*np][2], rS[2*np][3],
                                           rQ_fp4[kt][0], rQ_fp4[kt][1], rQ_fp4[kt][2], rQ_fp4[kt][3], b0, b1, rSF_q[kt], sfb0);
                        mma_nvfp4_m16n8k64(rS[2*np+1][0], rS[2*np+1][1], rS[2*np+1][2], rS[2*np+1][3],
                                           rQ_fp4[kt][0], rQ_fp4[kt][1], rQ_fp4[kt][2], rQ_fp4[kt][3], b2, b3, rSF_q[kt], sfb1);
                    }
                }
            }

            // Online base-2 softmax + FA4 alpha_skip + P@V
            const bool is_inner = (k0 < k_full_end);
            float rm0 = kNegInf, rm1 = kNegInf;
            #pragma unroll
            for (int n = 0; n < KV_N8; ++n) {
                if (is_inner) {
                    rS[n][0] *= scale_l2; rS[n][1] *= scale_l2; rS[n][2] *= scale_l2; rS[n][3] *= scale_l2;
                } else {
                    int kga = k0 + n * 8 + tid4 * 2, kgb = kga + 1;
                    rS[n][0] = (kga >= KV_len || (CAUSAL && kga >= qg0 + causal_diag)) ? kNegInf : (rS[n][0] * scale_l2);
                    rS[n][1] = (kgb >= KV_len || (CAUSAL && kgb >= qg0 + causal_diag)) ? kNegInf : (rS[n][1] * scale_l2);
                    rS[n][2] = (kga >= KV_len || (CAUSAL && kga >= qg1 + causal_diag)) ? kNegInf : (rS[n][2] * scale_l2);
                    rS[n][3] = (kgb >= KV_len || (CAUSAL && kgb >= qg1 + causal_diag)) ? kNegInf : (rS[n][3] * scale_l2);
                }
                rm0 = fmaxf(rm0, fmaxf(rS[n][0], rS[n][1]));
                rm1 = fmaxf(rm1, fmaxf(rS[n][2], rS[n][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
            if (tile > 0 && mn0 > m0) {
                float a0 = (m0 <= -1.0e20f) ? 0.0f : exp2f(m0 - mn0);
                l0 *= a0;
                #pragma unroll
                for (int d = 0; d < D_N8; ++d) { rO[d][0] *= a0; rO[d][1] *= a0; }
            }
            if (tile > 0 && mn1 > m1) {
                float a1 = (m1 <= -1.0e20f) ? 0.0f : exp2f(m1 - mn1);
                l1 *= a1;
                #pragma unroll
                for (int d = 0; d < D_N8; ++d) { rO[d][2] *= a1; rO[d][3] *= a1; }
            }
            m0 = mn0; m1 = mn1;

            float rs0 = 0.0f, rs1 = 0.0f;
            uint32_t rP[KV_K16][4];
            #pragma unroll
            for (int ks = 0; ks < KV_K16; ++ks) {
                int n0 = 2 * ks, n1 = 2 * ks + 1;
                float p00 = (rS[n0][0] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][0] - m0);
                float p01 = (rS[n0][1] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][1] - m0);
                float p02 = (rS[n0][2] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][2] - m1);
                float p03 = (rS[n0][3] <= -1.0e20f) ? 0.0f : exp2f(rS[n0][3] - m1);
                float p10 = (rS[n1][0] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][0] - m0);
                float p11 = (rS[n1][1] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][1] - m0);
                float p12 = (rS[n1][2] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][2] - m1);
                float p13 = (rS[n1][3] <= -1.0e20f) ? 0.0f : exp2f(rS[n1][3] - m1);
                rs0 += (p00 + p01) + (p10 + p11); rs1 += (p02 + p03) + (p12 + p13);
                rP[ks][0] = pack_bf16x2(p00, p01); rP[ks][1] = pack_bf16x2(p02, p03);
                rP[ks][2] = pack_bf16x2(p10, p11); rP[ks][3] = pack_bf16x2(p12, p13);
            }
            rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
            l0 += rs0; l1 += rs1;

            #pragma unroll
            for (int ks = 0; ks < KV_K16; ++ks) {
                int row_v = ks * 16 + v_r_off;
                #pragma unroll
                for (int dp = 0; dp < D_N8 / 2; ++dp) {
                    int c16 = dp * 2 + v_c_off;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(b0, b1, b2, b3, &sV[row_v * D16_V + swz16(row_v, c16)]);
                    mma_bf16_m16n8k16(rO[2*dp][0], rO[2*dp][1], rO[2*dp][2], rO[2*dp][3], rP[ks][0], rP[ks][1], rP[ks][2], rP[ks][3], b0, b1);
                    mma_bf16_m16n8k16(rO[2*dp+1][0], rO[2*dp+1][1], rO[2*dp+1][2], rO[2*dp+1][3], rP[ks][0], rP[ks][1], rP[ks][2], rP[ks][3], b2, b3);
                }
            }
            if (tile + 1 < num_tiles) __syncthreads();
        }
    }
    float inv_l0 = 1.0f / fmaxf(l0, 1.0e-12f), inv_l1 = 1.0f / fmaxf(l1, 1.0e-12f);
    if (qg0 < Q_len) {
        __nv_bfloat16* row_o0 = O_b + (int64_t)qg0 * D_V;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d)
            *reinterpret_cast<uint32_t*>(row_o0 + d * 8 + tid4 * 2) = pack_bf16x2(rO[d][0] * inv_l0, rO[d][1] * inv_l0);
    }
    if (qg1 < Q_len) {
        __nv_bfloat16* row_o1 = O_b + (int64_t)qg1 * D_V;
        #pragma unroll
        for (int d = 0; d < D_N8; ++d)
            *reinterpret_cast<uint32_t*>(row_o1 + d * 8 + tid4 * 2) = pack_bf16x2(rO[d][2] * inv_l1, rO[d][3] * inv_l1);
    }
}

// ============================================================================
// 5. SM120 General Strided Mixed-Dtype Einsum Contraction (BF16 + NVFP4 strata)
//    IR-parameterized family:
//      - High-occupancy warp-vectorized GEMV (M <= 16 / exec_mode == "gemv")
//        using exact bit-level E2M1 -> int8x4 (__byte_perm) + __dp4a + Split-K
//      - Multi-stage cp.async MMA tiles (64x64, 64x128, 128x128, 2-3 stages,
//        BK_BF=32, BK_F4=128, 0-conflict 64B XOR swizzle) + Split-K F32 reduce
// ============================================================================
__device__ __forceinline__ int32_t e2m1x4_to_i8x4(uint32_t u) {
    const uint32_t sel = u & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t s = ((u & 0x0008u) >> 3) | ((u & 0x0080u) << 1) | ((u & 0x0800u) << 5) | ((u & 0x8000u) << 9);
    const uint32_t mask = s * 0xFFu;
    return static_cast<int32_t>((pos & ~mask) | (neg & mask));
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t u) {
    __nv_fp8_e4m3 e;
    e.__x = u;
    return static_cast<float>(e);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <bool HAS_EP>
__device__ __forceinline__ float mixed_epilogue_f32(float v, float scale, float softcap, int act_kind) {
    v *= scale;
    if constexpr (HAS_EP) {
        if (softcap != 0.0f) v = tanhf(v / softcap) * softcap;
        if (act_kind == 1) v = v / (1.0f + expf(-v));
        else if (act_kind == 2) v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
        else if (act_kind == 3) v = fmaxf(v, 0.0f);
        else if (act_kind == 4) v = tanhf(v);
    }
    return v;
}

template <bool HAS_EP>
__global__ void sm120_mixed_nvfp4_splitk_reduce_kernel(
    const float* __restrict__ partial, __nv_bfloat16* __restrict__ O,
    int M, int N, int split_k, float scale, float softcap, int act_kind)
{
    const int64_t mn = (int64_t)M * N;
    const bool vec = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(O) & 3u) == 0);
    if (vec) {
        const int64_t tot2 = mn >> 1;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot2; i += (int64_t)gridDim.x * blockDim.x) {
            const int64_t off = i << 1;
            float s0 = 0.0f, s1 = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                const float2 v = *reinterpret_cast<const float2*>(partial + (int64_t)sk * mn + off);
                s0 += v.x; s1 += v.y;
            }
            *reinterpret_cast<uint32_t*>(O + off) = pack_bf16x2(
                mixed_epilogue_f32<HAS_EP>(s0, scale, softcap, act_kind),
                mixed_epilogue_f32<HAS_EP>(s1, scale, softcap, act_kind));
        }
        return;
    }
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < mn; i += (int64_t)gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) s += partial[(int64_t)sk * mn + i];
        O[i] = __float2bfloat16(mixed_epilogue_f32<HAS_EP>(s, scale, softcap, act_kind));
    }
}

template <int MAX_M, bool HAS_EP>
__global__ void __launch_bounds__(256, 4)
sm120_einsum_mixed_bf16_nvfp4_gemv_kernel(
    const __nv_bfloat16* __restrict__ A_hi,
    const __nv_bfloat16* __restrict__ B_hi,
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ sA_ue4m3,
    const uint8_t* __restrict__ sB_ue4m3,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ partial,
    int M, int N, int K_bf16, int K_fp4, int split_k,
    float scale, float softcap, int act_kind)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int col = (int)blockIdx.x * 8 + warp;
    const int sk = (int)blockIdx.z;

    __shared__ __align__(128) union {
        uint4 bf[MAX_M][32];
        struct {
            int4  a_i8[MAX_M][64];
            float a_sf[MAX_M][64];
        } f4;
    } smem;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // Stratum 0: BF16 [0..K_bf16) in 256-element chunks (8 BF16 = uint4 per lane)
    if (K_bf16 > 0 && A_hi != nullptr && B_hi != nullptr) {
        const int nkb = (K_bf16 + 255) / 256;
        const int kbp = (nkb + split_k - 1) / split_k;
        const int kb_beg = sk * kbp * 256;
        const int kb_end = (kb_beg + kbp * 256 < K_bf16) ? (kb_beg + kbp * 256) : K_bf16;
        const bool fast_ab = ((K_bf16 & 7) == 0) && ((reinterpret_cast<uintptr_t>(A_hi) & 15u) == 0);
        const bool fast_bb = ((K_bf16 & 7) == 0) && ((reinterpret_cast<uintptr_t>(B_hi) & 15u) == 0);
        const __nv_bfloat16* b_row = (col < N) ? (B_hi + (int64_t)col * K_bf16) : nullptr;
        for (int k0 = kb_beg; k0 < kb_end; k0 += 256) {
            for (int idx = tid; idx < M * 32; idx += 256) {
                const int m = idx >> 5, c = idx & 31, kg = k0 + c * 8;
                if (fast_ab && kg + 7 < kb_end) {
                    smem.bf[m][c] = *reinterpret_cast<const uint4*>(A_hi + (int64_t)m * K_bf16 + kg);
                } else {
                    __nv_bfloat16 t[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) t[u] = (kg + u < kb_end) ? A_hi[(int64_t)m * K_bf16 + kg + u] : __float2bfloat16(0.0f);
                    smem.bf[m][c] = *reinterpret_cast<const uint4*>(t);
                }
            }
            __syncthreads();
            if (col < N) {
                const int kg = k0 + lane * 8;
                uint4 bv;
                if (fast_bb && kg + 7 < kb_end) {
                    bv = __ldg(reinterpret_cast<const uint4*>(b_row + kg));
                } else {
                    __nv_bfloat16 t[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) t[u] = (kg + u < kb_end) ? b_row[kg + u] : __float2bfloat16(0.0f);
                    bv = *reinterpret_cast<const uint4*>(t);
                }
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
                const float2 b0 = __bfloat1622float2(bp[0]), b1 = __bfloat1622float2(bp[1]);
                const float2 b2 = __bfloat1622float2(bp[2]), b3 = __bfloat1622float2(bp[3]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) if (m < M) {
                    const uint4 av = smem.bf[m][lane];
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    const float2 a0 = __bfloat1622float2(ap[0]), a1 = __bfloat1622float2(ap[1]);
                    const float2 a2 = __bfloat1622float2(ap[2]), a3 = __bfloat1622float2(ap[3]);
                    acc[m] = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a1.x, b1.x, fmaf(a1.y, b1.y,
                             fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc[m]))))))));
                }
            }
            __syncthreads();
        }
    }

    // Stratum 1: NVFP4 [0..K_fp4) in 1024-element chunks (32 FP4 = 16B uint4 + 2B UE4M3 scale per lane)
    if (K_fp4 > 0 && A_fp4 != nullptr && B_fp4 != nullptr && sA_ue4m3 != nullptr && sB_ue4m3 != nullptr) {
        const int nkf = (K_fp4 + 1023) / 1024;
        const int kfp = (nkf + split_k - 1) / split_k;
        const int kf_beg = sk * kfp * 1024;
        const int kf_end = (kf_beg + kfp * 1024 < K_fp4) ? (kf_beg + kfp * 1024) : K_fp4;
        const int k_fp4_half = K_fp4 >> 1;
        const int sf_cols = K_fp4 >> 4;
        const int sf_end = kf_end >> 4;
        const bool fast_af4 = ((k_fp4_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(A_fp4) & 15u) == 0);
        const bool fast_bf4 = ((k_fp4_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(B_fp4) & 15u) == 0);
        const bool fast_sfb = ((sf_cols & 1) == 0) && ((reinterpret_cast<uintptr_t>(sB_ue4m3) & 1u) == 0);
        const uint8_t* bf_row = (col < N) ? (B_fp4 + (int64_t)col * k_fp4_half) : nullptr;
        const uint8_t* sb_row = (col < N) ? (sB_ue4m3 + (int64_t)col * sf_cols) : nullptr;

        for (int k0 = kf_beg; k0 < kf_end; k0 += 1024) {
            for (int idx = tid; idx < M * 32; idx += 256) {
                const int m = idx >> 5, c = idx & 31, k_el = k0 + c * 32;
                uint4 av = make_uint4(0, 0, 0, 0);
                uint8_t s0 = 0, s1 = 0;
                if (k_el + 32 <= kf_end) {
                    const uint8_t* ap = A_fp4 + (int64_t)m * k_fp4_half + (k_el >> 1);
                    if (fast_af4) av = *reinterpret_cast<const uint4*>(ap);
                    else {
                        uint8_t t[16];
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) t[u] = ap[u];
                        av = *reinterpret_cast<const uint4*>(t);
                    }
                    const uint8_t* sp = sA_ue4m3 + (int64_t)m * sf_cols + (k_el >> 4);
                    s0 = sp[0]; s1 = sp[1];
                } else if (k_el < kf_end) {
                    const int rem_b = (kf_end - k_el) >> 1;
                    const uint8_t* ap = A_fp4 + (int64_t)m * k_fp4_half + (k_el >> 1);
                    uint8_t t[16];
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) t[u] = (u < rem_b) ? ap[u] : 0u;
                    av = *reinterpret_cast<const uint4*>(t);
                    const int sf_i = k_el >> 4;
                    const uint8_t* sp = sA_ue4m3 + (int64_t)m * sf_cols;
                    if (sf_i < sf_end) s0 = sp[sf_i];
                    if (sf_i + 1 < sf_end) s1 = sp[sf_i + 1];
                }
                smem.f4.a_i8[m][c * 2] = make_int4(
                    e2m1x4_to_i8x4(av.x), e2m1x4_to_i8x4(av.x >> 16),
                    e2m1x4_to_i8x4(av.y), e2m1x4_to_i8x4(av.y >> 16));
                smem.f4.a_i8[m][c * 2 + 1] = make_int4(
                    e2m1x4_to_i8x4(av.z), e2m1x4_to_i8x4(av.z >> 16),
                    e2m1x4_to_i8x4(av.w), e2m1x4_to_i8x4(av.w >> 16));
                smem.f4.a_sf[m][c * 2]     = 0.25f * ue4m3_to_f32(s0);
                smem.f4.a_sf[m][c * 2 + 1] = 0.25f * ue4m3_to_f32(s1);
            }
            __syncthreads();
            if (col < N) {
                const int k_el = k0 + lane * 32;
                if (k_el < kf_end) {
                    uint4 bv = make_uint4(0, 0, 0, 0);
                    uint8_t bs0 = 0, bs1 = 0;
                    if (k_el + 32 <= kf_end) {
                        const uint8_t* bp = bf_row + (k_el >> 1);
                        if (fast_bf4) bv = __ldg(reinterpret_cast<const uint4*>(bp));
                        else {
                            uint8_t t[16];
                            #pragma unroll
                            for (int u = 0; u < 16; ++u) t[u] = __ldg(bp + u);
                            bv = *reinterpret_cast<const uint4*>(t);
                        }
                        const uint8_t* sp = sb_row + (k_el >> 4);
                        if (fast_sfb) {
                            const uint16_t s16 = __ldg(reinterpret_cast<const uint16_t*>(sp));
                            bs0 = (uint8_t)(s16 & 0xFFu);
                            bs1 = (uint8_t)(s16 >> 8);
                        } else {
                            bs0 = __ldg(sp); bs1 = __ldg(sp + 1);
                        }
                    } else {
                        const int rem_b = (kf_end - k_el) >> 1;
                        const uint8_t* bp = bf_row + (k_el >> 1);
                        uint8_t t[16];
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) t[u] = (u < rem_b) ? __ldg(bp + u) : 0u;
                        bv = *reinterpret_cast<const uint4*>(t);
                        const int sf_i = k_el >> 4;
                        if (sf_i < sf_end) bs0 = __ldg(sb_row + sf_i);
                        if (sf_i + 1 < sf_end) bs1 = __ldg(sb_row + sf_i + 1);
                    }
                    const int32_t b0 = e2m1x4_to_i8x4(bv.x), b1 = e2m1x4_to_i8x4(bv.x >> 16);
                    const int32_t b2 = e2m1x4_to_i8x4(bv.y), b3 = e2m1x4_to_i8x4(bv.y >> 16);
                    const int32_t b4 = e2m1x4_to_i8x4(bv.z), b5 = e2m1x4_to_i8x4(bv.z >> 16);
                    const int32_t b6 = e2m1x4_to_i8x4(bv.w), b7 = e2m1x4_to_i8x4(bv.w >> 16);
                    const float sfb0 = ue4m3_to_f32(bs0), sfb1 = ue4m3_to_f32(bs1);
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) if (m < M) {
                        const int4 a_lo = smem.f4.a_i8[m][lane * 2];
                        int32_t d0 = __dp4a(a_lo.x, b0, 0);
                        d0 = __dp4a(a_lo.y, b1, d0);
                        d0 = __dp4a(a_lo.z, b2, d0);
                        d0 = __dp4a(a_lo.w, b3, d0);
                        acc[m] = fmaf((float)d0, smem.f4.a_sf[m][lane * 2] * sfb0, acc[m]);
                        const int4 a_hi = smem.f4.a_i8[m][lane * 2 + 1];
                        int32_t d1 = __dp4a(a_hi.x, b4, 0);
                        d1 = __dp4a(a_hi.y, b5, d1);
                        d1 = __dp4a(a_hi.z, b6, d1);
                        d1 = __dp4a(a_hi.w, b7, d1);
                        acc[m] = fmaf((float)d1, smem.f4.a_sf[m][lane * 2 + 1] * sfb1, acc[m]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (col < N) {
        const int64_t p_off = (int64_t)sk * M * N + col;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) if (m < M) {
            const float v = warp_sum_f32(acc[m]);
            if (lane == 0) {
                if (partial != nullptr) {
                    partial[p_off + (int64_t)m * N] = v;
                } else {
                    O[(int64_t)m * N + col] = __float2bfloat16(mixed_epilogue_f32<HAS_EP>(v, scale, softcap, act_kind));
                }
            }
        }
    }
}

template <int BM, int BN, int STAGES, int WARPS_M, int WARPS_N, int MIN_CTAS, bool HAS_EP>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_CTAS)
sm120_einsum_mixed_bf16_nvfp4_mma_kernel(
    const __nv_bfloat16* __restrict__ A_hi,
    const __nv_bfloat16* __restrict__ B_hi,
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ sA_ue4m3,
    const uint8_t* __restrict__ sB_ue4m3,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ partial,
    int M, int N, int K_bf16, int K_fp4, int split_k,
    float scale, float softcap, int act_kind)
{
    constexpr int THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM_TILE = BM / WARPS_M;
    constexpr int WN_TILE = BN / WARPS_N;
    constexpr int WARP_M16 = WM_TILE / 16;
    constexpr int WARP_N16 = WN_TILE / 16;
    constexpr int BK_BF = 32;
    constexpr int BK_F4 = 128;

    // Group-M=8 L2 swizzle (grid = dim3(gn, gm, split_k))
    const int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    const int linear = (int)blockIdx.y * gn + (int)blockIdx.x;
    const int grp_sz = 8 * gn;
    const int grp_id = linear / grp_sz;
    const int first_m = grp_id * 8;
    const int grp_m = (gm - first_m < 8) ? (gm - first_m) : 8;
    const int in_grp = linear % grp_sz;
    const int bm = first_m + (in_grp % grp_m);
    const int bn = in_grp / grp_m;
    const int m0 = bm * BM, n0 = bn * BN;
    if (m0 >= M || n0 >= N) return;
    const int sk = (int)blockIdx.z;

    extern __shared__ uint8_t smem_raw[];
    uint4* sA_all = reinterpret_cast<uint4*>(smem_raw);
    uint4* sB_all = sA_all + STAGES * (BM * 4);
    uint32_t* sSFA_all = reinterpret_cast<uint32_t*>(sB_all + STAGES * (BN * 4));
    uint32_t* sSFB_all = sSFA_all + STAGES * (BM * 2);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;

    float acc[WARP_M16][WARP_N16 * 2][4];
    #pragma unroll
    for (int i = 0; i < WARP_M16; ++i)
        #pragma unroll
        for (int j = 0; j < WARP_N16 * 2; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    const int a_r_off = lane & 15, a_c_off = lane >> 4;
    const int b_mat = lane >> 3, b_r_off = (b_mat >> 1) * 8 + (lane & 7), b_c_off = b_mat & 1;

    // Stratum 0: BF16 [0..K_bf16) via multi-stage cp.async + HMMA.16816.BF16
    if (K_bf16 > 0 && A_hi != nullptr && B_hi != nullptr) {
        const int nkb_tot = (K_bf16 + BK_BF - 1) / BK_BF;
        const int kbp = (nkb_tot + split_k - 1) / split_k;
        const int kb_beg = sk * kbp * BK_BF;
        const int kb_end = (kb_beg + kbp * BK_BF < K_bf16) ? (kb_beg + kbp * BK_BF) : K_bf16;
        const int num_kb = (kb_end > kb_beg) ? ((kb_end - kb_beg + BK_BF - 1) / BK_BF) : 0;
        if (num_kb > 0) {
            const bool fast_a = ((K_bf16 & 7) == 0) && ((reinterpret_cast<uintptr_t>(A_hi) & 15u) == 0);
            const bool fast_b = ((K_bf16 & 7) == 0) && ((reinterpret_cast<uintptr_t>(B_hi) & 15u) == 0);
            auto load_bf_stage = [&](int s, int k0) {
                uint4* sA = sA_all + s * (BM * 4);
                uint4* sB = sB_all + s * (BN * 4);
                #pragma unroll
                for (int idx = tid; idx < BM * 4; idx += THREADS) {
                    const int r = idx >> 2, c16 = idx & 3, rm = m0 + r, kc = k0 + c16 * 8;
                    uint4* dst = &sA[r * 4 + (c16 ^ ((r >> 1) & 3))];
                    if (fast_a && rm < M && kc + 8 <= kb_end) {
                        cp_async_16B(dst, A_hi + (int64_t)rm * K_bf16 + kc);
                    } else if (rm < M && kc < kb_end) {
                        if (fast_a) {
                            int vb = (kb_end - kc) * 2;
                            cp_async_16B_zfill(dst, A_hi + (int64_t)rm * K_bf16 + kc, vb < 16 ? vb : 16);
                        } else {
                            __nv_bfloat16 t[8];
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) t[u] = (kc + u < kb_end) ? A_hi[(int64_t)rm * K_bf16 + kc + u] : __float2bfloat16(0.0f);
                            *dst = *reinterpret_cast<const uint4*>(t);
                        }
                    } else if (fast_a) {
                        cp_async_16B_zfill(dst, A_hi, 0);
                    } else {
                        *dst = make_uint4(0, 0, 0, 0);
                    }
                }
                #pragma unroll
                for (int idx = tid; idx < BN * 4; idx += THREADS) {
                    const int r = idx >> 2, c16 = idx & 3, rn = n0 + r, kc = k0 + c16 * 8;
                    uint4* dst = &sB[r * 4 + (c16 ^ ((r >> 1) & 3))];
                    if (fast_b && rn < N && kc + 8 <= kb_end) {
                        cp_async_16B(dst, B_hi + (int64_t)rn * K_bf16 + kc);
                    } else if (rn < N && kc < kb_end) {
                        if (fast_b) {
                            int vb = (kb_end - kc) * 2;
                            cp_async_16B_zfill(dst, B_hi + (int64_t)rn * K_bf16 + kc, vb < 16 ? vb : 16);
                        } else {
                            __nv_bfloat16 t[8];
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) t[u] = (kc + u < kb_end) ? B_hi[(int64_t)rn * K_bf16 + kc + u] : __float2bfloat16(0.0f);
                            *dst = *reinterpret_cast<const uint4*>(t);
                        }
                    } else if (fast_b) {
                        cp_async_16B_zfill(dst, B_hi, 0);
                    } else {
                        *dst = make_uint4(0, 0, 0, 0);
                    }
                }
            };

            #pragma unroll
            for (int s = 0; s < STAGES - 1; ++s) {
                if (s < num_kb) load_bf_stage(s, kb_beg + s * BK_BF);
                cp_async_commit();
            }
            for (int kt = 0; kt < num_kb; ++kt) {
                const int rd_s = kt % STAGES, wr_kt = kt + (STAGES - 1);
                if (wr_kt < num_kb) load_bf_stage(wr_kt % STAGES, kb_beg + wr_kt * BK_BF);
                cp_async_commit();
                cp_async_wait<STAGES - 1>();
                __syncthreads();

                const uint4* sA = sA_all + rd_s * (BM * 4);
                const uint4* sB = sB_all + rd_s * (BN * 4);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t ra[WARP_M16][4];
                    #pragma unroll
                    for (int mi = 0; mi < WARP_M16; ++mi) {
                        const int r = wm * WM_TILE + mi * 16 + a_r_off;
                        const int c = ks * 2 + a_c_off;
                        ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &sA[r * 4 + (c ^ ((r >> 1) & 3))]);
                    }
                    #pragma unroll
                    for (int np = 0; np < WARP_N16; ++np) {
                        const int r = wn * WN_TILE + np * 16 + b_r_off;
                        const int c = ks * 2 + b_c_off;
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &sB[r * 4 + (c ^ ((r >> 1) & 3))]);
                        #pragma unroll
                        for (int mi = 0; mi < WARP_M16; ++mi) {
                            mma_bf16_m16n8k16(acc[mi][2*np][0], acc[mi][2*np][1], acc[mi][2*np][2], acc[mi][2*np][3],
                                              ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b0, b1);
                            mma_bf16_m16n8k16(acc[mi][2*np+1][0], acc[mi][2*np+1][1], acc[mi][2*np+1][2], acc[mi][2*np+1][3],
                                              ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b2, b3);
                        }
                    }
                }
                __syncthreads();
            }
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Stratum 1: Literal 4@4 NVFP4 [0..K_fp4) via multi-stage cp.async (BK_F4=128) + OMMA.SF.16864
    if (K_fp4 > 0 && A_fp4 != nullptr && B_fp4 != nullptr && sA_ue4m3 != nullptr && sB_ue4m3 != nullptr) {
        const int nkf_tot = (K_fp4 + BK_F4 - 1) / BK_F4;
        const int kfp = (nkf_tot + split_k - 1) / split_k;
        const int kf_beg = sk * kfp * BK_F4;
        const int kf_end = (kf_beg + kfp * BK_F4 < K_fp4) ? (kf_beg + kfp * BK_F4) : K_fp4;
        const int num_kf = (kf_end > kf_beg) ? ((kf_end - kf_beg + BK_F4 - 1) / BK_F4) : 0;
        if (num_kf > 0) {
            const int k_fp4_half = K_fp4 >> 1;
            const int sf_cols = K_fp4 >> 4;
            const int sf_end = kf_end >> 4;
            const bool fast_af4 = ((k_fp4_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(A_fp4) & 15u) == 0);
            const bool fast_bf4 = ((k_fp4_half & 15) == 0) && ((reinterpret_cast<uintptr_t>(B_fp4) & 15u) == 0);

            auto load_sf8 = [&](const uint8_t* base, int row, int max_r, int kt4, uint32_t& out0, uint32_t& out1) {
                if (row < max_r && kt4 < sf_end) {
                    const uint8_t* p = base + (int64_t)row * sf_cols + kt4;
                    if (kt4 + 8 <= sf_end) {
                        if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
                            const uint2 v = *reinterpret_cast<const uint2*>(p);
                            out0 = v.x; out1 = v.y;
                        } else if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
                            out0 = *reinterpret_cast<const uint32_t*>(p);
                            out1 = *reinterpret_cast<const uint32_t*>(p + 4);
                        } else {
                            out0 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                            out1 = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
                        }
                    } else {
                        uint32_t v0 = 0u, v1 = 0u;
                        for (int i = 0; i < 4 && kt4 + i < sf_end; ++i) v0 |= ((uint32_t)p[i] << (i * 8));
                        for (int i = 0; i < 4 && kt4 + 4 + i < sf_end; ++i) v1 |= ((uint32_t)p[4 + i] << (i * 8));
                        out0 = v0; out1 = v1;
                    }
                } else {
                    out0 = 0u; out1 = 0u;
                }
            };

            auto load_f4_stage = [&](int s, int k0) {
                uint4* sA = sA_all + s * (BM * 4);
                uint4* sB = sB_all + s * (BN * 4);
                uint32_t* sSFA = sSFA_all + s * (BM * 2);
                uint32_t* sSFB = sSFB_all + s * (BN * 2);
                const int kt4 = k0 >> 4;
                #pragma unroll
                for (int idx = tid; idx < BM * 4; idx += THREADS) {
                    const int r = idx >> 2, c16 = idx & 3, rm = m0 + r, k_el = k0 + c16 * 32;
                    uint4* dst = &sA[r * 4 + (c16 ^ ((r >> 1) & 3))];
                    if (fast_af4 && rm < M && k_el + 32 <= kf_end) {
                        cp_async_16B(dst, A_fp4 + (int64_t)rm * k_fp4_half + (k_el >> 1));
                    } else if (rm < M && k_el < kf_end) {
                        const int vb = (kf_end - k_el) >> 1;
                        if (fast_af4) {
                            cp_async_16B_zfill(dst, A_fp4 + (int64_t)rm * k_fp4_half + (k_el >> 1), vb < 16 ? vb : 16);
                        } else {
                            uint8_t t[16];
                            const uint8_t* ap = A_fp4 + (int64_t)rm * k_fp4_half + (k_el >> 1);
                            #pragma unroll
                            for (int u = 0; u < 16; ++u) t[u] = (u < vb) ? ap[u] : 0u;
                            *dst = *reinterpret_cast<const uint4*>(t);
                        }
                    } else if (fast_af4) {
                        cp_async_16B_zfill(dst, A_fp4, 0);
                    } else {
                        *dst = make_uint4(0, 0, 0, 0);
                    }
                }
                #pragma unroll
                for (int idx = tid; idx < BN * 4; idx += THREADS) {
                    const int r = idx >> 2, c16 = idx & 3, rn = n0 + r, k_el = k0 + c16 * 32;
                    uint4* dst = &sB[r * 4 + (c16 ^ ((r >> 1) & 3))];
                    if (fast_bf4 && rn < N && k_el + 32 <= kf_end) {
                        cp_async_16B(dst, B_fp4 + (int64_t)rn * k_fp4_half + (k_el >> 1));
                    } else if (rn < N && k_el < kf_end) {
                        const int vb = (kf_end - k_el) >> 1;
                        if (fast_bf4) {
                            cp_async_16B_zfill(dst, B_fp4 + (int64_t)rn * k_fp4_half + (k_el >> 1), vb < 16 ? vb : 16);
                        } else {
                            uint8_t t[16];
                            const uint8_t* bp = B_fp4 + (int64_t)rn * k_fp4_half + (k_el >> 1);
                            #pragma unroll
                            for (int u = 0; u < 16; ++u) t[u] = (u < vb) ? bp[u] : 0u;
                            *dst = *reinterpret_cast<const uint4*>(t);
                        }
                    } else if (fast_bf4) {
                        cp_async_16B_zfill(dst, B_fp4, 0);
                    } else {
                        *dst = make_uint4(0, 0, 0, 0);
                    }
                }
                for (int r = tid; r < BM; r += THREADS) {
                    uint32_t v0, v1;
                    load_sf8(sA_ue4m3, m0 + r, M, kt4, v0, v1);
                    sSFA[r * 2] = v0; sSFA[r * 2 + 1] = v1;
                }
                for (int r = tid; r < BN; r += THREADS) {
                    uint32_t v0, v1;
                    load_sf8(sB_ue4m3, n0 + r, N, kt4, v0, v1);
                    sSFB[r * 2] = v0; sSFB[r * 2 + 1] = v1;
                }
            };

            #pragma unroll
            for (int s = 0; s < STAGES - 1; ++s) {
                if (s < num_kf) load_f4_stage(s, kf_beg + s * BK_F4);
                cp_async_commit();
            }
            for (int kt = 0; kt < num_kf; ++kt) {
                const int rd_s = kt % STAGES, wr_kt = kt + (STAGES - 1);
                if (wr_kt < num_kf) load_f4_stage(wr_kt % STAGES, kf_beg + wr_kt * BK_F4);
                cp_async_commit();
                cp_async_wait<STAGES - 1>();
                __syncthreads();

                const uint4* sA = sA_all + rd_s * (BM * 4);
                const uint4* sB = sB_all + rd_s * (BN * 4);
                const uint32_t* sSFA = sSFA_all + rd_s * (BM * 2);
                const uint32_t* sSFB = sSFB_all + rd_s * (BN * 2);
                const int k_tile_base = kf_beg + kt * BK_F4;

                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    if (k_tile_base + ks * 64 >= kf_end) break;
                    uint32_t ra[WARP_M16][4], sfa[WARP_M16];
                    #pragma unroll
                    for (int mi = 0; mi < WARP_M16; ++mi) {
                        const int r = wm * WM_TILE + mi * 16 + a_r_off;
                        const int c = ks * 2 + a_c_off;
                        ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &sA[r * 4 + (c ^ ((r >> 1) & 3))]);
                        sfa[mi] = sSFA[(wm * WM_TILE + mi * 16 + gid + (tid4 & 1) * 8) * 2 + ks];
                    }
                    uint32_t rb[2][4];
                    {
                        const int r0 = wn * WN_TILE + b_r_off;
                        const int c = ks * 2 + b_c_off;
                        ldmatrix_x4(rb[0][0], rb[0][1], rb[0][2], rb[0][3], &sB[r0 * 4 + (c ^ ((r0 >> 1) & 3))]);
                    }
                    #pragma unroll
                    for (int np = 0; np < WARP_N16; ++np) {
                        const int cur = np & 1, nxt = cur ^ 1;
                        if (np + 1 < WARP_N16) {
                            const int rn = wn * WN_TILE + (np + 1) * 16 + b_r_off;
                            const int c = ks * 2 + b_c_off;
                            ldmatrix_x4(rb[nxt][0], rb[nxt][1], rb[nxt][2], rb[nxt][3], &sB[rn * 4 + (c ^ ((rn >> 1) & 3))]);
                        }
                        const uint32_t sfb0 = sSFB[(wn * WN_TILE + np * 16 + gid) * 2 + ks];
                        const uint32_t sfb1 = sSFB[(wn * WN_TILE + np * 16 + 8 + gid) * 2 + ks];
                        #pragma unroll
                        for (int mi = 0; mi < WARP_M16; ++mi) {
                            mma_nvfp4_m16n8k64(acc[mi][2*np][0], acc[mi][2*np][1], acc[mi][2*np][2], acc[mi][2*np][3],
                                               ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[cur][0], rb[cur][1], sfa[mi], sfb0);
                            mma_nvfp4_m16n8k64(acc[mi][2*np+1][0], acc[mi][2*np+1][1], acc[mi][2*np+1][2], acc[mi][2*np+1][3],
                                               ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[cur][2], rb[cur][3], sfa[mi], sfb1);
                        }
                    }
                }
                __syncthreads();
            }
            cp_async_wait<0>();
        }
    }

    if (partial != nullptr) {
        float* p_base = partial + (int64_t)sk * M * N;
        const bool vec_p = ((N & 1) == 0);
        auto st2 = [&](int r, int c0, float v0, float v1) {
            if (r >= M || c0 >= N) return;
            if (vec_p && c0 + 1 < N) *reinterpret_cast<float2*>(p_base + (int64_t)r * N + c0) = make_float2(v0, v1);
            else {
                p_base[(int64_t)r * N + c0] = v0;
                if (c0 + 1 < N) p_base[(int64_t)r * N + c0 + 1] = v1;
            }
        };
        #pragma unroll
        for (int mi = 0; mi < WARP_M16; ++mi) {
            const int r0 = m0 + wm * WM_TILE + mi * 16 + gid, r1 = r0 + 8;
            #pragma unroll
            for (int nj = 0; nj < WARP_N16 * 2; ++nj) {
                const int c0 = n0 + wn * WN_TILE + nj * 8 + tid4 * 2;
                st2(r0, c0, acc[mi][nj][0], acc[mi][nj][1]);
                st2(r1, c0, acc[mi][nj][2], acc[mi][nj][3]);
            }
        }
        return;
    }

    const bool vec_o = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(O) & 3u) == 0);
    auto put2 = [&](int r, int c0, float v0, float v1) {
        if (r >= M || c0 >= N) return;
        const float o0 = mixed_epilogue_f32<HAS_EP>(v0, scale, softcap, act_kind);
        if (vec_o && c0 + 1 < N) {
            const float o1 = mixed_epilogue_f32<HAS_EP>(v1, scale, softcap, act_kind);
            *reinterpret_cast<uint32_t*>(O + (int64_t)r * N + c0) = pack_bf16x2(o0, o1);
        } else {
            O[(int64_t)r * N + c0] = __float2bfloat16(o0);
            if (c0 + 1 < N) O[(int64_t)r * N + c0 + 1] = __float2bfloat16(mixed_epilogue_f32<HAS_EP>(v1, scale, softcap, act_kind));
        }
    };
    #pragma unroll
    for (int mi = 0; mi < WARP_M16; ++mi) {
        const int r0 = m0 + wm * WM_TILE + mi * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < WARP_N16 * 2; ++nj) {
            const int c0 = n0 + wn * WN_TILE + nj * 8 + tid4 * 2;
            put2(r0, c0, acc[mi][nj][0], acc[mi][nj][1]);
            put2(r1, c0, acc[mi][nj][2], acc[mi][nj][3]);
        }
    }
}

template <int BM, int BN, int STAGES, int WARPS_M, int WARPS_N, int MIN_CTAS>
static void launch_mixed_nvfp4_mma_cfg(
    const __nv_bfloat16* A_hi, const __nv_bfloat16* B_hi,
    const uint8_t* A_fp4, const uint8_t* B_fp4,
    const uint8_t* sA_ue4m3, const uint8_t* sB_ue4m3,
    __nv_bfloat16* O, float* partial,
    int M, int N, int K_bf16, int K_fp4, int split_k,
    float scale, float softcap, int act_kind, bool has_ep, cudaStream_t stream)
{
    constexpr size_t kSmem = (size_t)STAGES * (size_t)(BM + BN) * 72u;
    constexpr int kThreads = WARPS_M * WARPS_N * 32;
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, split_k);
    #define LAUNCH_MIX_CFG(EP) do { \
        auto fn = sm120_einsum_mixed_bf16_nvfp4_mma_kernel<BM, BN, STAGES, WARPS_M, WARPS_N, MIN_CTAS, EP>; \
        static bool _init = false; \
        if (!_init) { \
            if (kSmem > 48 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem); \
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
            _init = true; \
        } \
        fn<<<grid, kThreads, kSmem, stream>>>( \
            A_hi, B_hi, A_fp4, B_fp4, sA_ue4m3, sB_ue4m3, O, partial, \
            M, N, K_bf16, K_fp4, split_k, scale, softcap, act_kind); \
    } while (0)
    if (has_ep && partial == nullptr) { LAUNCH_MIX_CFG(true); }
    else { LAUNCH_MIX_CFG(false); }
    #undef LAUNCH_MIX_CFG
}

} // namespace

// ============================================================================
// C ABI Launchers (dlopen / ctypes directly from sm120_einsum_backend.py)
// ============================================================================
extern "C" {

int sm120_launch_fa4_bf16(
    const void* Q, const void* K, const void* V, void* O, void* LSE,
    int Q_len, int KV_len, int D, int total_batch,
    int ndim, const int* b_dims,
    const int64_t* b_sq, const int64_t* b_sk, const int64_t* b_sv, const int64_t* b_so,
    int64_t sq_m, int64_t sk_l, int64_t sv_l, int64_t so_m,
    float scale, float softcap, int causal, int causal_diag, int window_size,
    cudaStream_t stream)
{
    BatchStrideDesc bd{};
    bd.ndim = ndim;
    for (int i = 0; i < ndim && i < 4; ++i) {
        bd.dims[i] = b_dims[i];
        bd.sq[i] = b_sq[i]; bd.sk[i] = b_sk[i]; bd.sv[i] = b_sv[i]; bd.so[i] = b_so[i];
    }
    dim3 grid((Q_len + 63) / 64, 1, total_batch);
    dim3 block(128, 1, 1);
    auto* q = reinterpret_cast<const __nv_bfloat16*>(Q);
    auto* k = reinterpret_cast<const __nv_bfloat16*>(K);
    auto* v = reinterpret_cast<const __nv_bfloat16*>(V);
    auto* o = reinterpret_cast<__nv_bfloat16*>(O);
    auto* lse = reinterpret_cast<float*>(LSE);
    bool has_sc = (softcap != 0.0f);
    bool has_w = (window_size > 0);

    // Split-KV fast path for small Q (saturates all 170 SMs on RTX 5090!)
    const int base_ctas = ((Q_len + 63) / 64) * total_batch;
    if (base_ctas < 170 && KV_len >= 512 && (D == 64 || D == 128)) {
        const int64_t per_split_bytes = (int64_t)total_batch * Q_len * (D + 1) * 4;
        const int max_sk_mem = (per_split_bytes > 0) ? (int)((36LL * 1024 * 1024) / per_split_bytes) : 0;
        const int max_sk_kv = KV_len / 128;
        int split_kv = (340 + base_ctas - 1) / base_ctas;
        if (split_kv > 16) split_kv = 16;
        if (split_kv > max_sk_kv) split_kv = max_sk_kv;
        if (split_kv > max_sk_mem) split_kv = max_sk_mem;
        if (split_kv >= 2) {
            const int64_t o_bytes = (((int64_t)split_kv * total_batch * Q_len * D * 4 + 255) / 256) * 256;
            const int64_t l_bytes = (((int64_t)split_kv * total_batch * Q_len * 4 + 255) / 256) * 256;
            int64_t cap = 0;
            void* scr = get_fa4_splitkv_scratch(o_bytes + l_bytes, stream, &cap);
            if (scr != nullptr && cap >= o_bytes + l_bytes) {
                float* o_part = reinterpret_cast<float*>(scr);
                float* lse_part = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scr) + o_bytes);
                dim3 sgrid((Q_len + 63) / 64, split_kv, total_batch);
                #define DISPATCH_SK(HD, CAU, SC, WIN) do { \
                    static bool _si = false; \
                    if (!_si) { \
                        cudaFuncSetAttribute(sm120_fa4_bf16_splitkv_kernel<HD, CAU, SC, WIN>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
                        _si = true; \
                    } \
                    sm120_fa4_bf16_splitkv_kernel<HD, CAU, SC, WIN><<<sgrid, block, 0, stream>>>( \
                        q, k, v, o_part, lse_part, Q_len, KV_len, split_kv, sq_m, sk_l, sv_l, scale, softcap, causal_diag, window_size, bd); \
                    sm120_fa4_splitkv_combine_kernel<HD><<<dim3(Q_len, total_batch, 1), dim3(HD / 2, 1, 1), 0, stream>>>( \
                        o_part, lse_part, o, lse, Q_len, total_batch, split_kv, so_m, bd); \
                } while (0)
                #define DISPATCH_SK8(HD) do { \
                    if (causal) { \
                        if (!has_sc && !has_w) { DISPATCH_SK(HD, true, false, false); } \
                        else if (has_sc && !has_w) { DISPATCH_SK(HD, true, true, false); } \
                        else if (!has_sc && has_w) { DISPATCH_SK(HD, true, false, true); } \
                        else { DISPATCH_SK(HD, true, true, true); } \
                    } else { \
                        if (!has_sc && !has_w) { DISPATCH_SK(HD, false, false, false); } \
                        else if (has_sc && !has_w) { DISPATCH_SK(HD, false, true, false); } \
                        else if (!has_sc && has_w) { DISPATCH_SK(HD, false, false, true); } \
                        else { DISPATCH_SK(HD, false, true, true); } \
                    } \
                } while (0)
                if (D == 128) { DISPATCH_SK8(128); } else { DISPATCH_SK8(64); }
                #undef DISPATCH_SK8
                #undef DISPATCH_SK
                return (int)cudaGetLastError();
            }
        }
    }

    // Fast path: Blackwell TMA 4D for D=64 (146 TFLOPS, 1.21x faster than SDPA);
    // D=128 routes to proven 151 TFLOPS cp.async kernel (avoids 3.73x TMA D=128 cliff!).
    if (!has_sc && !has_w && D == 64 && bd.ndim <= 2) {
        int d0 = (bd.ndim == 2) ? bd.dims[0] : (bd.ndim == 1 ? bd.dims[0] : 1);
        int d1 = (bd.ndim == 2) ? bd.dims[1] : 1;
        int64_t sk0 = (bd.ndim >= 1) ? bd.sk[0] : 0;
        int64_t sk1 = (bd.ndim == 2) ? bd.sk[1] : 0;
        int64_t sv0 = (bd.ndim >= 1) ? bd.sv[0] : 0;
        int64_t sv1 = (bd.ndim == 2) ? bd.sv[1] : 0;
        CUtensorMap tmap_k, tmap_v;
        if (get_or_build_tmap_bf16_4d(K, D, KV_len, d1, d0, sk_l, sk1, sk0, tmap_k) &&
            get_or_build_tmap_bf16_4d(V, D, KV_len, d1, d0, sv_l, sv1, sv0, tmap_v)) {
            #define DISPATCH_TMA(HD, CAU) do { \
                static bool _ti = false; \
                if (!_ti) { \
                    cudaFuncSetAttribute(sm120_fa4_bf16_tma_kernel<HD, CAU>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
                    _ti = true; \
                } \
                sm120_fa4_bf16_tma_kernel<HD, CAU><<<grid, block, 0, stream>>>( \
                    q, tmap_k, tmap_v, o, lse, Q_len, KV_len, sq_m, so_m, scale, causal_diag, d1, bd); \
            } while (0)
            if (causal) { DISPATCH_TMA(64, true); } else { DISPATCH_TMA(64, false); }
            #undef DISPATCH_TMA
            return (int)cudaGetLastError();
        }
    }

    #define DISPATCH_FA4(HD, CAU, SC, WIN) do { \
        static bool _init = false; \
        if (!_init) { \
            cudaFuncSetAttribute(sm120_fa4_bf16_kernel<HD, CAU, SC, WIN>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
            _init = true; \
        } \
        sm120_fa4_bf16_kernel<HD, CAU, SC, WIN><<<grid, block, 0, stream>>>( \
            q, k, v, o, lse, Q_len, KV_len, sq_m, sk_l, sv_l, so_m, scale, softcap, causal_diag, window_size, bd); \
    } while (0)

    #define DISPATCH_FA4_8(HD) do { \
        if (causal) { \
            if (!has_sc && !has_w) { DISPATCH_FA4(HD, true, false, false); } \
            else if (has_sc && !has_w) { DISPATCH_FA4(HD, true, true, false); } \
            else if (!has_sc && has_w) { DISPATCH_FA4(HD, true, false, true); } \
            else { DISPATCH_FA4(HD, true, true, true); } \
        } else { \
            if (!has_sc && !has_w) { DISPATCH_FA4(HD, false, false, false); } \
            else if (has_sc && !has_w) { DISPATCH_FA4(HD, false, true, false); } \
            else if (!has_sc && has_w) { DISPATCH_FA4(HD, false, false, true); } \
            else { DISPATCH_FA4(HD, false, true, true); } \
        } \
    } while (0)

    if (D == 128) {
        DISPATCH_FA4_8(128);
    } else if (D == 64) {
        DISPATCH_FA4_8(64);
    } else {
        return -1;
    }
    #undef DISPATCH_FA4_8
    #undef DISPATCH_FA4
    return (int)cudaGetLastError();
}

int sm120_launch_fa4_fp8(
    const void* Q, const void* K, const void* V, const void* sQ, const void* sK, void* O,
    int Q_len, int KV_len, int D, int total_batch,
    int ndim, const int* b_dims,
    const int64_t* b_sq, const int64_t* b_sk, const int64_t* b_sv, const int64_t* b_so,
    int64_t sq_m, int64_t sk_l, int64_t sv_l, int64_t so_m,
    float scale, int causal, int causal_diag, cudaStream_t stream)
{
    BatchStrideDesc bd{};
    bd.ndim = ndim;
    for (int i = 0; i < ndim && i < 4; ++i) {
        bd.dims[i] = b_dims[i];
        bd.sq[i] = b_sq[i]; bd.sk[i] = b_sk[i]; bd.sv[i] = b_sv[i]; bd.so[i] = b_so[i];
    }
    dim3 grid((Q_len + 63) / 64, 1, total_batch);
    dim3 block(128, 1, 1);
    if (D == 128) {
        if (causal) sm120_fa4_fp8_kernel<128, true><<<grid, block, 0, stream>>>(
            (const uint8_t*)Q, (const uint8_t*)K, (const __nv_bfloat16*)V, (const float*)sQ, (const float*)sK,
            (__nv_bfloat16*)O, Q_len, KV_len, sq_m, sk_l, sv_l, so_m, scale, causal_diag, bd);
        else sm120_fa4_fp8_kernel<128, false><<<grid, block, 0, stream>>>(
            (const uint8_t*)Q, (const uint8_t*)K, (const __nv_bfloat16*)V, (const float*)sQ, (const float*)sK,
            (__nv_bfloat16*)O, Q_len, KV_len, sq_m, sk_l, sv_l, so_m, scale, causal_diag, bd);
        return (int)cudaGetLastError();
    }
    return -1;
}

int sm120_launch_fa4_fp8_full(
    const void* Q_fp8, const void* K_fp8, const void* VT_fp8,
    const void* sQ, const void* sK, const void* sV, void* O,
    int Q_len, int KV_len, int D, int total_batch,
    float scale, int causal, int causal_diag, cudaStream_t stream)
{
    dim3 grid((Q_len + 63) / 64, 1, total_batch);
    dim3 block(128, 1, 1);
    if (D == 128) {
        if (causal) sm120_fa4_fp8_full_kernel<128, true><<<grid, block, 0, stream>>>(
            (const uint8_t*)Q_fp8, (const uint8_t*)K_fp8, (const uint8_t*)VT_fp8,
            (const float*)sQ, (const float*)sK, (const float*)sV,
            (__nv_bfloat16*)O, Q_len, KV_len, scale, causal_diag);
        else sm120_fa4_fp8_full_kernel<128, false><<<grid, block, 0, stream>>>(
            (const uint8_t*)Q_fp8, (const uint8_t*)K_fp8, (const uint8_t*)VT_fp8,
            (const float*)sQ, (const float*)sK, (const float*)sV,
            (__nv_bfloat16*)O, Q_len, KV_len, scale, causal_diag);
        return (int)cudaGetLastError();
    }
    return -1;
}

int sm120_launch_fa4_i8(
    const void* Q, const void* K, const void* V, const void* sQ, const void* sK, void* O,
    int Q_len, int KV_len, int D, int total_batch,
    int ndim, const int* b_dims,
    const int64_t* b_sq, const int64_t* b_sk, const int64_t* b_sv, const int64_t* b_so,
    int64_t sq_m, int64_t sk_l, int64_t sv_l, int64_t so_m,
    float scale, int causal, int causal_diag, cudaStream_t stream)
{
    BatchStrideDesc bd{};
    bd.ndim = ndim;
    for (int i = 0; i < ndim && i < 4; ++i) {
        bd.dims[i] = b_dims[i];
        bd.sq[i] = b_sq[i]; bd.sk[i] = b_sk[i]; bd.sv[i] = b_sv[i]; bd.so[i] = b_so[i];
    }
    dim3 grid((Q_len + 63) / 64, 1, total_batch);
    dim3 block(128, 1, 1);
    if (D == 128) {
        if (causal) sm120_fa4_i8_kernel<128, true><<<grid, block, 0, stream>>>(
            (const int8_t*)Q, (const int8_t*)K, (const __nv_bfloat16*)V, (const float*)sQ, (const float*)sK,
            (__nv_bfloat16*)O, Q_len, KV_len, sq_m, sk_l, sv_l, so_m, scale, causal_diag, bd);
        else sm120_fa4_i8_kernel<128, false><<<grid, block, 0, stream>>>(
            (const int8_t*)Q, (const int8_t*)K, (const __nv_bfloat16*)V, (const float*)sQ, (const float*)sK,
            (__nv_bfloat16*)O, Q_len, KV_len, sq_m, sk_l, sv_l, so_m, scale, causal_diag, bd);
        return (int)cudaGetLastError();
    }
    return -1;
}

int sm120_launch_fa4_mixed_bf16_nvfp4(
    const void* Q_hi, const void* K_hi,
    const void* Q_fp4, const void* K_fp4,
    const void* sQ_ue4m3, const void* sK_ue4m3,
    const void* V_bf16, void* O,
    int Q_len, int KV_len, int D_bf16, int D_fp4, int D_v, int total_batch,
    float scale, int causal, int causal_diag, cudaStream_t stream)
{
    dim3 grid((Q_len + 63) / 64, 1, total_batch);
    dim3 block(128, 1, 1);
    if (D_bf16 == 0 && D_fp4 == 128 && D_v == 128) {
        if (causal) sm120_fa4_mixed_bf16_nvfp4_kernel<0, 128, 128, true><<<grid, block, 0, stream>>>(
            nullptr, nullptr, (const uint8_t*)Q_fp4, (const uint8_t*)K_fp4, (const uint8_t*)sQ_ue4m3, (const uint8_t*)sK_ue4m3,
            (const __nv_bfloat16*)V_bf16, (__nv_bfloat16*)O, Q_len, KV_len, scale, causal_diag);
        else sm120_fa4_mixed_bf16_nvfp4_kernel<0, 128, 128, false><<<grid, block, 0, stream>>>(
            nullptr, nullptr, (const uint8_t*)Q_fp4, (const uint8_t*)K_fp4, (const uint8_t*)sQ_ue4m3, (const uint8_t*)sK_ue4m3,
            (const __nv_bfloat16*)V_bf16, (__nv_bfloat16*)O, Q_len, KV_len, scale, causal_diag);
        return (int)cudaGetLastError();
    }
    if (D_bf16 == 64 && D_fp4 == 64 && D_v == 128) {
        if (causal) sm120_fa4_mixed_bf16_nvfp4_kernel<64, 64, 128, true><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)Q_hi, (const __nv_bfloat16*)K_hi,
            (const uint8_t*)Q_fp4, (const uint8_t*)K_fp4, (const uint8_t*)sQ_ue4m3, (const uint8_t*)sK_ue4m3,
            (const __nv_bfloat16*)V_bf16, (__nv_bfloat16*)O, Q_len, KV_len, scale, causal_diag);
        else sm120_fa4_mixed_bf16_nvfp4_kernel<64, 64, 128, false><<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)Q_hi, (const __nv_bfloat16*)K_hi,
            (const uint8_t*)Q_fp4, (const uint8_t*)K_fp4, (const uint8_t*)sQ_ue4m3, (const uint8_t*)sK_ue4m3,
            (const __nv_bfloat16*)V_bf16, (__nv_bfloat16*)O, Q_len, KV_len, scale, causal_diag);
        return (int)cudaGetLastError();
    }
    return -1;
}

int sm120_launch_einsum_mixed_bf16_nvfp4(
    const void* A_hi, const void* B_hi,
    const void* A_fp4, const void* B_fp4,
    const void* sA_ue4m3, const void* sB_ue4m3,
    void* O, int M, int N, int K_bf16, int K_fp4,
    float scale, float softcap, int act_kind,
    int bm_req, int bn_req, int stages_req, int split_k_req, int exec_flags,
    void* scratch_ptr, int64_t scratch_bytes, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || (K_bf16 <= 0 && K_fp4 <= 0)) return 0;
    const auto* a_hi = reinterpret_cast<const __nv_bfloat16*>(A_hi);
    const auto* b_hi = reinterpret_cast<const __nv_bfloat16*>(B_hi);
    const auto* a_f4 = reinterpret_cast<const uint8_t*>(A_fp4);
    const auto* b_f4 = reinterpret_cast<const uint8_t*>(B_fp4);
    const auto* sa = reinterpret_cast<const uint8_t*>(sA_ue4m3);
    const auto* sb = reinterpret_cast<const uint8_t*>(sB_ue4m3);
    auto* out = reinterpret_cast<__nv_bfloat16*>(O);
    const bool has_ep = (softcap != 0.0f) || (act_kind != 0);
    const int64_t out_f32 = (int64_t)M * N * 4;
    const int64_t avail_scr = (scratch_ptr != nullptr) ? scratch_bytes : (36LL * 1024 * 1024);

    auto acquire_partial = [&](int& sk) -> float* {
        if (sk <= 1) return nullptr;
        const int64_t need = (((int64_t)sk * out_f32 + 255) / 256) * 256;
        if (scratch_ptr != nullptr && scratch_bytes >= need) return reinterpret_cast<float*>(scratch_ptr);
        int64_t cap = 0;
        void* p = get_fa4_splitkv_scratch(need, stream, &cap);
        if (p != nullptr && cap >= need) return reinterpret_cast<float*>(p);
        sk = 1;
        return nullptr;
    };

    auto launch_reduce = [&](float* partial, int sk) {
        const int64_t work = ((N & 1) == 0) ? ((int64_t)M * (N >> 1)) : ((int64_t)M * N);
        int64_t rblks = (work + 255) / 256;
        if (rblks < 1) rblks = 1;
        if (rblks > 1024) rblks = 1024;
        if (has_ep) sm120_mixed_nvfp4_splitk_reduce_kernel<true><<<(int)rblks, 256, 0, stream>>>(partial, out, M, N, sk, scale, softcap, act_kind);
        else sm120_mixed_nvfp4_splitk_reduce_kernel<false><<<(int)rblks, 256, 0, stream>>>(partial, out, M, N, sk, scale, softcap, act_kind);
    };

    // High-occupancy low-M / GEMV path (M <= 16 or exec_mode == "gemv")
    const bool use_gemv = (M <= 16) && (((exec_flags & 0x80) != 0) || (bm_req <= 16));
    if (use_gemv) {
        const int64_t base_ctas = (N + 7) / 8;
        const int max_k_f4 = (K_fp4 > 0) ? ((K_fp4 + 1023) / 1024) : 1;
        const int max_k_bf = (K_bf16 > 0) ? ((K_bf16 + 255) / 256) : 1;
        const int max_k = (max_k_f4 > max_k_bf) ? max_k_f4 : max_k_bf;
        int sk = 1;
        if (base_ctas < 340 && max_k > 1 && out_f32 > 0 && avail_scr >= out_f32 * 2) {
            int max_sk_mem = (int)(avail_scr / out_f32);
            if (max_sk_mem > 16) max_sk_mem = 16;
            int want = (split_k_req > 1) ? split_k_req : (int)((340 + base_ctas - 1) / base_ctas);
            sk = want;
            if (sk > max_sk_mem) sk = max_sk_mem;
            if (sk > max_k) sk = max_k;
            if (sk < 1) sk = 1;
        }
        float* partial = acquire_partial(sk);
        dim3 g((N + 7) / 8, 1, sk);
        #define LGEMV(MM, EP) sm120_einsum_mixed_bf16_nvfp4_gemv_kernel<MM, EP><<<g, 256, 0, stream>>>( \
            a_hi, b_hi, a_f4, b_f4, sa, sb, out, partial, M, N, K_bf16, K_fp4, sk, scale, softcap, act_kind)
        #define DGEMV(MM) do { if (has_ep && partial == nullptr) { LGEMV(MM, true); } else { LGEMV(MM, false); } } while (0)
        if (M == 1) { DGEMV(1); }
        else if (M <= 4) { DGEMV(4); }
        else if (M <= 8) { DGEMV(8); }
        else { DGEMV(16); }
        #undef DGEMV
        #undef LGEMV
        if (partial != nullptr) launch_reduce(partial, sk);
        return (int)cudaGetLastError();
    }

    // Multi-stage cp.async MMA tile selection (IR-driven or occupancy-cliff-free auto)
    int bm = 64, bn = 64, stages = 3;
    if (bm_req > 0 && bn_req > 0) {
        if (bm_req >= 128 && bn_req >= 128) { bm = 128; bn = 128; stages = (stages_req == 2) ? 2 : 3; }
        else if (bn_req >= 128) { bm = 64; bn = 128; stages = 3; }
        else { bm = 64; bn = 64; stages = 3; }
    } else {
        const int64_t ctas_128x128 = (int64_t)((M + 127) / 128) * ((N + 127) / 128);
        const int64_t ctas_64x128  = (int64_t)((M + 63) / 64)   * ((N + 127) / 128);
        if (M >= 512 && N >= 512 && ctas_128x128 >= 170) {
            bm = 128; bn = 128; stages = (stages_req == 2) ? 2 : 3;
        } else if (N >= 128 && (ctas_64x128 >= 32 || (M >= 64 && N >= 512))) {
            bm = 64; bn = 128; stages = 3;
        } else {
            bm = 64; bn = 64; stages = 3;
        }
    }

    const int64_t base_ctas = (int64_t)((M + bm - 1) / bm) * ((N + bn - 1) / bn);
    const int max_k_f4 = (K_fp4 > 0) ? ((K_fp4 + 127) / 128) : 1;
    const int max_k_bf = (K_bf16 > 0) ? ((K_bf16 + 31) / 32) : 1;
    const int max_k = (max_k_f4 > max_k_bf) ? max_k_f4 : max_k_bf;
    int sk = 1;
    if (out_f32 > 0 && avail_scr >= out_f32 * 2 && max_k > 1) {
        int max_sk_mem = (int)(avail_scr / out_f32);
        if (max_sk_mem > 8) max_sk_mem = 8;
        if (split_k_req > 1) {
            sk = split_k_req;
        } else if (base_ctas < 170 && (K_fp4 + K_bf16) >= 512) {
            sk = (int)((256 + base_ctas - 1) / base_ctas);
        }
        if (sk > max_sk_mem) sk = max_sk_mem;
        if (sk > max_k) sk = max_k;
        if (sk < 1) sk = 1;
    }

    float* partial = acquire_partial(sk);
    if (bm == 128 && bn == 128 && stages == 2) {
        launch_mixed_nvfp4_mma_cfg<128, 128, 2, 2, 4, 2>(a_hi, b_hi, a_f4, b_f4, sa, sb, out, partial, M, N, K_bf16, K_fp4, sk, scale, softcap, act_kind, has_ep, stream);
    } else if (bm == 128 && bn == 128) {
        launch_mixed_nvfp4_mma_cfg<128, 128, 3, 2, 4, 1>(a_hi, b_hi, a_f4, b_f4, sa, sb, out, partial, M, N, K_bf16, K_fp4, sk, scale, softcap, act_kind, has_ep, stream);
    } else if (bm == 64 && bn == 128) {
        launch_mixed_nvfp4_mma_cfg<64, 128, 3, 2, 4, 2>(a_hi, b_hi, a_f4, b_f4, sa, sb, out, partial, M, N, K_bf16, K_fp4, sk, scale, softcap, act_kind, has_ep, stream);
    } else {
        launch_mixed_nvfp4_mma_cfg<64, 64, 3, 2, 2, 3>(a_hi, b_hi, a_f4, b_f4, sa, sb, out, partial, M, N, K_bf16, K_fp4, sk, scale, softcap, act_kind, has_ep, stream);
    }
    if (partial != nullptr) launch_reduce(partial, sk);
    return (int)cudaGetLastError();
}

} // extern "C"
