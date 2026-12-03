// SPDX-License-Identifier: Apache-2.0
// Native SM120 (sm_120a) Tensor-Core (MMA m16n8k16 + cp.async + ldmatrix) CUDA
// kernels for factorized speculative draft training & serving:
//   1. sm120_draft_gather_gqa_fwd_bf16  (MG_OP_DRAFT_GATHER_GQA_FWD = 115)
//   2. sm120_draft_gather_gqa_bwd_bf16  (MG_OP_DRAFT_GATHER_GQA_BWD = 116 / 118)
//   3. sm120_lm_head_topk_ce_bwd_bf16   (MG_OP_LM_HEAD_TOPK_CE_BWD  = 117)
//
// Zero Triton, zero PyTorch C++ ABI dependency, zero dynamic allocations per step.
// Compile for RTX 5090 (SM120):
//   nvcc -O3 --use_fast_math -arch=sm_120a --shared -Xcompiler -fPIC \
//       sm120_draft_kernels.cu -o libsm120_draft_kernels.so

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "sm120_newton_schulz.cuh"

namespace {

constexpr int kMaskParallel = 0;
constexpr int kMaskCausal = 1;
constexpr int kMaskBlockRecurrent = 2;

constexpr int kFarBiasNone = 0;
constexpr int kFarBiasPerHeadFull = 1;  // [nb, H_q, K_ctx]
constexpr int kFarBiasSharedTail = 2;   // [nb, K_far] starting at k_base

constexpr int kAlignBytes = 256;

__host__ __device__ __forceinline__ int64_t align_up_i64(int64_t v, int64_t a) {
    return (v <= 0) ? 0 : ((v + a - 1) / a) * a;
}

__host__ __device__ __forceinline__ bool draft_pair_valid(
    int dk,
    int q_slot,
    int mask_mode,
    int sub_block_size) {
    if (mask_mode == kMaskParallel) {
        return true;
    }
    if (mask_mode == kMaskCausal) {
        return dk <= q_slot;
    }
    const int sb = (sub_block_size > 0) ? sub_block_size : 1;
    return (dk / sb) <= (q_slot / sb);
}

__device__ __forceinline__ uint32_t pack_bf16_u32(
    const __nv_bfloat16 a,
    const __nv_bfloat16 b) {
    const uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    const uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ uint32_t load_bf16x2_u32(const __nv_bfloat16* ptr) {
    return *reinterpret_cast<const uint32_t*>(ptr);
}

__device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    return static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(ptr));
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_ptr,
    const void* glob_ptr,
    bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = smem_u32_addr(smem_ptr);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(sa), "l"(glob_ptr), "r"(src_bytes));
#else
    *reinterpret_cast<uint4*>(smem_ptr) =
        pred ? *reinterpret_cast<const uint4*>(glob_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = smem_u32_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(sa));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1,
    const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = smem_u32_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(sa));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1,
    const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = smem_u32_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(sa));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// Lossless (for |x| in [6e-5, 65504]) 3-instruction bf16x2 -> fp16x2 conversion
__device__ __forceinline__ uint32_t bf16x2_to_fp16x2(uint32_t u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t lo = u << 16;
    const uint32_t hi = u & 0xffff0000u;
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "r"(hi), "r"(lo));
    return out;
#else
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f = __bfloat1622float2(b);
    const __half2 h = __float22half2_rn(f);
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

// 502 TFLOPS SM120 FP16-accumulate Tensor Core MMA (2.0x BF16->F32 rate on RTX 5090!)
__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1;
#endif
}

__device__ __forceinline__ uint32_t pack_fp16_u32(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float tanh_approx_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

// XOR swizzle for 16-byte chunks (8 bf16 elements): row stride >= 64 bf16
__device__ __forceinline__ int swizzle_col_bf16(int row, int col) {
    return col ^ ((row & 7) << 3);
}

// XOR swizzle for 16-byte chunks when row stride == 32 bf16 (4 chunks of 8)
__device__ __forceinline__ int swizzle_col_32(int row, int col) {
    return col ^ ((row & 3) << 3);
}

__device__ __forceinline__ int64_t read_ctx_slot(
    const void* ctx_idx_ptr,
    int64_t offset,
    int ctx_idx_is_i64) {
    if (ctx_idx_is_i64) {
        return reinterpret_cast<const int64_t*>(ctx_idx_ptr)[offset];
    }
    return static_cast<int64_t>(
        reinterpret_cast<const int32_t*>(ctx_idx_ptr)[offset]);
}

__device__ __forceinline__ float load_far_bias_val(
    const float* far_bias,
    int far_bias_mode,
    int b,
    int h_q,
    int n_pos,
    int k_base,
    int k_far,
    int64_t fb_stride_b,
    int64_t fb_stride_h) {
    if (far_bias == nullptr || far_bias_mode == kFarBiasNone) {
        return 0.0f;
    }
    if (far_bias_mode == kFarBiasPerHeadFull) {
        return far_bias[b * fb_stride_b + h_q * fb_stride_h + n_pos];
    }
    const int far_pos = n_pos - k_base;
    if (far_pos >= 0 && far_pos < k_far) {
        return far_bias[b * fb_stride_b + far_pos];
    }
    return 0.0f;
}

__device__ __forceinline__ float warp_group_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float warp_group_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float warp_all_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_all_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// ============================================================================
// 1. SM120 DRAFT GATHER-GQA FORWARD (MMA + cp.async + ldmatrix + Split-K)
// ============================================================================

inline int choose_gqa_num_splits(
    int nb, int H_kv, int M_Q, int K_ctx, int D) {
    const int n_m_tiles = (M_Q + 15) / 16;
    const int base_ctas = nb * H_kv * n_m_tiles;
    // Never pay split-K reduction overhead for small K_ctx <= 256!
    if (K_ctx <= 256 || base_ctas >= 170) {
        return 1;
    }
    const int min_k_per_split = (D >= 512) ? 256 : 128;
    int max_splits = K_ctx / min_k_per_split;
    if (max_splits < 1) max_splits = 1;
    // Cap D=512 at 4 splits (balances SM occupancy vs partial_o HBM traffic)
    const int hard_cap = (D >= 512) ? 4 : 8;
    if (max_splits > hard_cap) max_splits = hard_cap;
    int desired = (256 + base_ctas - 1) / base_ctas;
    if (desired < 1) desired = 1;
    if (desired > max_splits) desired = max_splits;
    return desired;
}

template <int HEAD_DIM>
__global__ void sm120_draft_gather_gqa_fwd_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_pool_ptr,
    const __nv_bfloat16* __restrict__ v_pool_ptr,
    const __nv_bfloat16* __restrict__ k_draft_ptr,
    const __nv_bfloat16* __restrict__ v_draft_ptr,
    const void* __restrict__ ctx_idx_ptr,
    const uint8_t* __restrict__ ctx_valid_ptr,
    const float* __restrict__ far_bias_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ lse_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_lse_ptr,
    int64_t q_sb, int64_t q_shkv, int64_t q_sg, int64_t q_ss,
    int64_t kp_sc, int64_t kp_sh,
    int64_t vp_sc, int64_t vp_sh,
    int64_t kd_sb, int64_t kd_sh, int64_t kd_ss,
    int64_t vd_sb, int64_t vd_sh, int64_t vd_ss,
    int64_t o_sb, int64_t o_shkv, int64_t o_sg, int64_t o_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int64_t ci_sb,
    int64_t fb_sb, int64_t fb_sh,
    float scale,
    int nb, int H_kv, int G, int B_draft,
    int K_ctx, int k_base, int k_far,
    int mask_mode, int sub_block_size,
    int far_bias_mode, int ctx_idx_is_i64,
    int num_splits) {
    constexpr int kWarps = 4;
    constexpr int kBlockM = 16;
    constexpr int kBlockN = 32;
    constexpr int kDPerWarp = HEAD_DIM / kWarps;
    constexpr int kNTilesPerWarp = kDPerWarp / 8;

    const int b = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int combined_z = blockIdx.z;
    const int split_id = combined_z % num_splits;
    const int m_tile = combined_z / num_splits;

    const int M_Q = G * B_draft;
    const int m0 = m_tile * kBlockM;
    if (m0 >= M_Q) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t_in_g = lane & 3;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sKV = sQ + kBlockM * HEAD_DIM;
    __nv_bfloat16* sP = sKV + kBlockN * HEAD_DIM;
    float* sRed = reinterpret_cast<float*>(sP + kBlockM * kBlockN);
    int64_t* sSlots = reinterpret_cast<int64_t*>(sRed + kBlockM * kWarps);
    uint8_t* sValid = reinterpret_cast<uint8_t*>(sSlots + kBlockN);

    constexpr int kVecPerRow = HEAD_DIM / 8;
    const int total_q_vecs = kBlockM * kVecPerRow;
    for (int idx = tid; idx < total_q_vecs; idx += 128) {
        const int r = idx / kVecPerRow;
        const int c8 = (idx % kVecPerRow) * 8;
        const int m_idx = m0 + r;
        const int sw_c = swizzle_col_bf16(r, c8);
        const bool valid_m = (m_idx < M_Q);
        const int g_idx = valid_m ? (m_idx / B_draft) : 0;
        const int s_idx = valid_m ? (m_idx - g_idx * B_draft) : 0;
        const __nv_bfloat16* src = q_ptr + b * q_sb + h_kv * q_shkv +
                                   g_idx * q_sg + s_idx * q_ss + c8;
        cp_async_cg_16_pred(&sQ[r * HEAD_DIM + sw_c], src, valid_m);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float m_i0 = -1.0e30f;
    float m_i1 = -1.0e30f;
    float l_i0 = 0.0f;
    float l_i1 = 0.0f;

    float o_acc[kNTilesPerWarp][4];
    #pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    const int m_row0 = m0 + group;
    const int m_row1 = m0 + group + 8;
    const int g_row0 = (m_row0 < M_Q) ? (m_row0 / B_draft) : 0;
    const int s_row0 = (m_row0 < M_Q) ? (m_row0 - g_row0 * B_draft) : 0;
    const int g_row1 = (m_row1 < M_Q) ? (m_row1 / B_draft) : 0;
    const int s_row1 = (m_row1 < M_Q) ? (m_row1 - g_row1 * B_draft) : 0;
    const int hq_row0 = h_kv * G + g_row0;
    const int hq_row1 = h_kv * G + g_row1;

    const int total_n_tiles = (K_ctx + kBlockN - 1) / kBlockN;
    const int tiles_per_split = (total_n_tiles + num_splits - 1) / num_splits;
    const int n_tile_start = split_id * tiles_per_split;
    int n_tile_end = n_tile_start + tiles_per_split;
    if (n_tile_end > total_n_tiles) n_tile_end = total_n_tiles;

    const __nv_bfloat16* kp_h = k_pool_ptr + h_kv * kp_sh;
    const __nv_bfloat16* vp_h = v_pool_ptr + h_kv * vp_sh;
    const int64_t ci_row_off = b * ci_sb;
    const uint8_t* cv_row = ctx_valid_ptr + ci_row_off;
    constexpr int total_kv_vecs = kBlockN * kVecPerRow;

    // Precompute ldmatrix lane indices
    const int ld_a_row = lane & 15;
    const int ld_a_col8 = (lane >> 4) << 3;
    const int ld_b_row = warp_id * 8 + (lane & 7);
    const int ld_b_col8 = ((lane >> 3) & 1) << 3;
    const int ld_vt_row = lane & 15;
    const int d_warp_base = warp_id * kDPerWarp;
    const int n_col0 = warp_id * 8 + t_in_g * 2;
    const int n_col1 = n_col0 + 1;

    // ---- Stage 1: Stream gathered context KV tiles ----
    for (int nt_k = n_tile_start; nt_k < n_tile_end; ++nt_k) {
        const int n0 = nt_k * kBlockN;
        if (tid < kBlockN) {
            const int n_pos = n0 + tid;
            uint8_t vflag = 0;
            int64_t slot = 0;
            if (n_pos < K_ctx) {
                vflag = cv_row[n_pos];
                if (vflag != 0) {
                    slot = read_ctx_slot(ctx_idx_ptr, ci_row_off + n_pos, ctx_idx_is_i64);
                }
            }
            sValid[tid] = vflag;
            sSlots[tid] = slot;
        }
        __syncthreads();

        // cp.async gather K[32, HEAD_DIM] into sKV
        for (int idx = tid; idx < total_kv_vecs; idx += 128) {
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_bf16(r, c8);
            const bool v = (sValid[r] != 0);
            const __nv_bfloat16* src = kp_h + sSlots[r] * kp_sc + c8;
            cp_async_cg_16_pred(&sKV[r * HEAD_DIM + sw_c], src, v);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        // QK^T via ldmatrix_x4 + ldmatrix_x2 + mma_m16n8k16
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &sQ[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
            ldmatrix_x2(b0, b1, &sKV[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
            mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
        }

        // Start async V gather IMMEDIATELY after QK^T finishes (overlaps with softmax!)
        __syncthreads();
        for (int idx = tid; idx < total_kv_vecs; idx += 128) {
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_bf16(r, c8);
            const bool v = (sValid[r] != 0);
            const __nv_bfloat16* src = vp_h + sSlots[r] * vp_sc + c8;
            cp_async_cg_16_pred(&sKV[r * HEAD_DIM + sw_c], src, v);
        }
        cp_async_commit();

        const bool v0 = (sValid[n_col0] != 0);
        const bool v1 = (sValid[n_col1] != 0);
        s0 = v0 ? (s0 * scale + load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq_row0, n0 + n_col0, k_base, k_far, fb_sb, fb_sh)) : -1.0e30f;
        s1 = v1 ? (s1 * scale + load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq_row0, n0 + n_col1, k_base, k_far, fb_sb, fb_sh)) : -1.0e30f;
        s2 = v0 ? (s2 * scale + load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq_row1, n0 + n_col0, k_base, k_far, fb_sb, fb_sh)) : -1.0e30f;
        s3 = v1 ? (s3 * scale + load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq_row1, n0 + n_col1, k_base, k_far, fb_sb, fb_sh)) : -1.0e30f;

        const float wmax0 = warp_group_max(fmaxf(s0, s1));
        const float wmax1 = warp_group_max(fmaxf(s2, s3));
        if (t_in_g == 0) {
            sRed[group * kWarps + warp_id] = wmax0;
            sRed[(group + 8) * kWarps + warp_id] = wmax1;
        }
        __syncthreads();

        const float tmax0 = fmaxf(
            fmaxf(sRed[group * kWarps + 0], sRed[group * kWarps + 1]),
            fmaxf(sRed[group * kWarps + 2], sRed[group * kWarps + 3]));
        const float tmax1 = fmaxf(
            fmaxf(sRed[(group + 8) * kWarps + 0], sRed[(group + 8) * kWarps + 1]),
            fmaxf(sRed[(group + 8) * kWarps + 2], sRed[(group + 8) * kWarps + 3]));

        const float m_new0 = fmaxf(m_i0, tmax0);
        const float m_new1 = fmaxf(m_i1, tmax1);
        const float alpha0 = (m_new0 > -1.0e29f && m_i0 > -1.0e29f) ? __expf(m_i0 - m_new0) : 0.0f;
        const float alpha1 = (m_new1 > -1.0e29f && m_i1 > -1.0e29f) ? __expf(m_i1 - m_new1) : 0.0f;

        const float p0 = (v0 && m_new0 > -1.0e29f) ? __expf(s0 - m_new0) : 0.0f;
        const float p1 = (v1 && m_new0 > -1.0e29f) ? __expf(s1 - m_new0) : 0.0f;
        const float p2 = (v0 && m_new1 > -1.0e29f) ? __expf(s2 - m_new1) : 0.0f;
        const float p3 = (v1 && m_new1 > -1.0e29f) ? __expf(s3 - m_new1) : 0.0f;

        *reinterpret_cast<uint32_t*>(&sP[group * kBlockN + n_col0]) =
            pack_bf16_u32(__float2bfloat16_rn(p0), __float2bfloat16_rn(p1));
        *reinterpret_cast<uint32_t*>(&sP[(group + 8) * kBlockN + n_col0]) =
            pack_bf16_u32(__float2bfloat16_rn(p2), __float2bfloat16_rn(p3));

        const float wsum0 = warp_group_sum(p0 + p1);
        const float wsum1 = warp_group_sum(p2 + p3);
        __syncthreads();
        if (t_in_g == 0) {
            sRed[group * kWarps + warp_id] = wsum0;
            sRed[(group + 8) * kWarps + warp_id] = wsum1;
        }
        cp_async_wait<0>();
        __syncthreads();

        const float tsum0 = sRed[group * kWarps + 0] + sRed[group * kWarps + 1] +
                            sRed[group * kWarps + 2] + sRed[group * kWarps + 3];
        const float tsum1 = sRed[(group + 8) * kWarps + 0] + sRed[(group + 8) * kWarps + 1] +
                            sRed[(group + 8) * kWarps + 2] + sRed[(group + 8) * kWarps + 3];

        l_i0 = l_i0 * alpha0 + tsum0;
        l_i1 = l_i1 * alpha1 + tsum1;
        m_i0 = m_new0;
        m_i1 = m_new1;

        #pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;
        }

        // P[16, 32] @ V[32, D/4] via ldmatrix_x4 + ldmatrix_x2_trans + mma!
        #pragma unroll
        for (int k_step = 0; k_step < kBlockN; k_step += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sP[ld_a_row * kBlockN + k_step + ld_a_col8]);
            const int v_r = k_step + ld_vt_row;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                uint32_t b0, b1;
                const int d_c8 = d_warp_base + nt * 8;
                ldmatrix_x2_trans(b0, b1, &sKV[v_r * HEAD_DIM + swizzle_col_bf16(v_r, d_c8)]);
                mma_m16n8k16_bf16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // ---- Stage 2: Fuse local draft KV tokens on the last split ----
    if (split_id == num_splits - 1 && B_draft > 0) {
        const __nv_bfloat16* kd_bh = k_draft_ptr + b * kd_sb + h_kv * kd_sh;
        const __nv_bfloat16* vd_bh = v_draft_ptr + b * vd_sb + h_kv * vd_sh;
        for (int dk0 = 0; dk0 < B_draft; dk0 += kBlockN) {
            for (int idx = tid; idx < total_kv_vecs; idx += 128) {
                const int r = idx / kVecPerRow;
                const int c8 = (idx % kVecPerRow) * 8;
                const int sw_c = swizzle_col_bf16(r, c8);
                const bool v = (dk0 + r < B_draft);
                cp_async_cg_16_pred(&sKV[r * HEAD_DIM + sw_c], kd_bh + (dk0 + r) * kd_ss + c8, v);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &sQ[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
                ldmatrix_x2(b0, b1, &sKV[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
                mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
            }

            // Overlap async V_draft gather with draft softmax!
            __syncthreads();
            for (int idx = tid; idx < total_kv_vecs; idx += 128) {
                const int r = idx / kVecPerRow;
                const int c8 = (idx % kVecPerRow) * 8;
                const int sw_c = swizzle_col_bf16(r, c8);
                const bool v = (dk0 + r < B_draft);
                cp_async_cg_16_pred(&sKV[r * HEAD_DIM + sw_c], vd_bh + (dk0 + r) * vd_ss + c8, v);
            }
            cp_async_commit();

            const int dk_c0 = dk0 + n_col0;
            const int dk_c1 = dk0 + n_col1;
            const bool v00 = (dk_c0 < B_draft) && draft_pair_valid(dk_c0, s_row0, mask_mode, sub_block_size);
            const bool v01 = (dk_c1 < B_draft) && draft_pair_valid(dk_c1, s_row0, mask_mode, sub_block_size);
            const bool v10 = (dk_c0 < B_draft) && draft_pair_valid(dk_c0, s_row1, mask_mode, sub_block_size);
            const bool v11 = (dk_c1 < B_draft) && draft_pair_valid(dk_c1, s_row1, mask_mode, sub_block_size);

            s0 = v00 ? (s0 * scale) : -1.0e30f;
            s1 = v01 ? (s1 * scale) : -1.0e30f;
            s2 = v10 ? (s2 * scale) : -1.0e30f;
            s3 = v11 ? (s3 * scale) : -1.0e30f;

            const float wmax0 = warp_group_max(fmaxf(s0, s1));
            const float wmax1 = warp_group_max(fmaxf(s2, s3));
            if (t_in_g == 0) {
                sRed[group * kWarps + warp_id] = wmax0;
                sRed[(group + 8) * kWarps + warp_id] = wmax1;
            }
            __syncthreads();

            const float tmax0 = fmaxf(
                fmaxf(sRed[group * kWarps + 0], sRed[group * kWarps + 1]),
                fmaxf(sRed[group * kWarps + 2], sRed[group * kWarps + 3]));
            const float tmax1 = fmaxf(
                fmaxf(sRed[(group + 8) * kWarps + 0], sRed[(group + 8) * kWarps + 1]),
                fmaxf(sRed[(group + 8) * kWarps + 2], sRed[(group + 8) * kWarps + 3]));

            const float m_new0 = fmaxf(m_i0, tmax0);
            const float m_new1 = fmaxf(m_i1, tmax1);
            const float alpha0 = (m_new0 > -1.0e29f && m_i0 > -1.0e29f) ? __expf(m_i0 - m_new0) : 0.0f;
            const float alpha1 = (m_new1 > -1.0e29f && m_i1 > -1.0e29f) ? __expf(m_i1 - m_new1) : 0.0f;

            const float p0 = (v00 && m_new0 > -1.0e29f) ? __expf(s0 - m_new0) : 0.0f;
            const float p1 = (v01 && m_new0 > -1.0e29f) ? __expf(s1 - m_new0) : 0.0f;
            const float p2 = (v10 && m_new1 > -1.0e29f) ? __expf(s2 - m_new1) : 0.0f;
            const float p3 = (v11 && m_new1 > -1.0e29f) ? __expf(s3 - m_new1) : 0.0f;

            *reinterpret_cast<uint32_t*>(&sP[group * kBlockN + n_col0]) =
                pack_bf16_u32(__float2bfloat16_rn(p0), __float2bfloat16_rn(p1));
            *reinterpret_cast<uint32_t*>(&sP[(group + 8) * kBlockN + n_col0]) =
                pack_bf16_u32(__float2bfloat16_rn(p2), __float2bfloat16_rn(p3));

            const float wsum0 = warp_group_sum(p0 + p1);
            const float wsum1 = warp_group_sum(p2 + p3);
            __syncthreads();
            if (t_in_g == 0) {
                sRed[group * kWarps + warp_id] = wsum0;
                sRed[(group + 8) * kWarps + warp_id] = wsum1;
            }
            cp_async_wait<0>();
            __syncthreads();

            const float tsum0 = sRed[group * kWarps + 0] + sRed[group * kWarps + 1] +
                                sRed[group * kWarps + 2] + sRed[group * kWarps + 3];
            const float tsum1 = sRed[(group + 8) * kWarps + 0] + sRed[(group + 8) * kWarps + 1] +
                                sRed[(group + 8) * kWarps + 2] + sRed[(group + 8) * kWarps + 3];

            l_i0 = l_i0 * alpha0 + tsum0;
            l_i1 = l_i1 * alpha1 + tsum1;
            m_i0 = m_new0;
            m_i1 = m_new1;

            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }

            const int n_steps = (B_draft - dk0 > 16) ? 32 : 16;
            for (int k_step = 0; k_step < n_steps; k_step += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sP[ld_a_row * kBlockN + k_step + ld_a_col8]);
                const int v_r = k_step + ld_vt_row;
                #pragma unroll
                for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                    uint32_t b0, b1;
                    const int d_c8 = d_warp_base + nt * 8;
                    ldmatrix_x2_trans(b0, b1, &sKV[v_r * HEAD_DIM + swizzle_col_bf16(v_r, d_c8)]);
                    mma_m16n8k16_bf16(
                        o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                        a0, a1, a2, a3, b0, b1,
                        o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
                }
            }
            __syncthreads();
        }
    }

    // ---- Stage 3: Write normalized output or split-K partial ----
    const float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    const float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    const float lse0 = (l_i0 > 0.0f) ? (m_i0 + __logf(l_i0)) : -1.0e30f;
    const float lse1 = (l_i1 > 0.0f) ? (m_i1 + __logf(l_i1)) : -1.0e30f;

    if (num_splits == 1) {
        if (m_row0 < M_Q) {
            __nv_bfloat16* dst0 = out_ptr + b * o_sb + h_kv * o_shkv +
                                  g_row0 * o_sg + s_row0 * o_ss;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
                *reinterpret_cast<uint32_t*>(&dst0[d_c]) = pack_bf16_u32(
                    __float2bfloat16_rn(o_acc[nt][0] * inv_l0),
                    __float2bfloat16_rn(o_acc[nt][1] * inv_l0));
            }
            if (warp_id == 0 && t_in_g == 0) {
                lse_ptr[b * lse_sb + h_kv * lse_shkv + g_row0 * lse_sg + s_row0 * lse_ss] = lse0;
            }
        }
        if (m_row1 < M_Q) {
            __nv_bfloat16* dst1 = out_ptr + b * o_sb + h_kv * o_shkv +
                                  g_row1 * o_sg + s_row1 * o_ss;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
                *reinterpret_cast<uint32_t*>(&dst1[d_c]) = pack_bf16_u32(
                    __float2bfloat16_rn(o_acc[nt][2] * inv_l1),
                    __float2bfloat16_rn(o_acc[nt][3] * inv_l1));
            }
            if (warp_id == 0 && t_in_g == 0) {
                lse_ptr[b * lse_sb + h_kv * lse_shkv + g_row1 * lse_sg + s_row1 * lse_ss] = lse1;
            }
        }
    } else {
        const int64_t bh_base = (static_cast<int64_t>(b) * H_kv + h_kv) * M_Q;
        if (m_row0 < M_Q) {
            const int64_t ps_idx = (bh_base + m_row0) * num_splits + split_id;
            float* po0 = partial_o_ptr + ps_idx * HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
                po0[d_c] = o_acc[nt][0] * inv_l0;
                po0[d_c + 1] = o_acc[nt][1] * inv_l0;
            }
            if (warp_id == 0 && t_in_g == 0) {
                partial_lse_ptr[ps_idx] = lse0;
            }
        }
        if (m_row1 < M_Q) {
            const int64_t ps_idx = (bh_base + m_row1) * num_splits + split_id;
            float* po1 = partial_o_ptr + ps_idx * HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
                po1[d_c] = o_acc[nt][2] * inv_l1;
                po1[d_c + 1] = o_acc[nt][3] * inv_l1;
            }
            if (warp_id == 0 && t_in_g == 0) {
                partial_lse_ptr[ps_idx] = lse1;
            }
        }
    }
}

__global__ void sm120_draft_gqa_fwd_splitk_reduce_kernel(
    const float* __restrict__ partial_o_ptr,
    const float* __restrict__ partial_lse_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ lse_ptr,
    int64_t o_sb, int64_t o_shkv, int64_t o_sg, int64_t o_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int H_kv, int G, int B_draft, int D, int num_splits) {
    const int row_flat = blockIdx.x;
    const int M_Q = G * B_draft;
    const int m_idx = row_flat % M_Q;
    const int bh = row_flat / M_Q;
    const int h_kv = bh % H_kv;
    const int b = bh / H_kv;
    const int g_idx = m_idx / B_draft;
    const int s_idx = m_idx - g_idx * B_draft;

    const int tid = threadIdx.x;
    const int64_t base_s = static_cast<int64_t>(row_flat) * num_splits;

    float max_lse = -1.0e30f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_lse_ptr[base_s + s];
        if (ls > max_lse) max_lse = ls;
    }
    float sum_exp = 0.0f;
    float w_split[16];
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_lse_ptr[base_s + s];
        const float w = (max_lse > -1.0e29f && ls > -1.0e29f) ? __expf(ls - max_lse) : 0.0f;
        w_split[s] = w;
        sum_exp += w;
    }
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    const float final_lse = (sum_exp > 0.0f) ? (max_lse + __logf(sum_exp)) : -1.0e30f;

    if (tid == 0) {
        lse_ptr[b * lse_sb + h_kv * lse_shkv + g_idx * lse_sg + s_idx * lse_ss] = final_lse;
    }

    __nv_bfloat16* dst = out_ptr + b * o_sb + h_kv * o_shkv + g_idx * o_sg + s_idx * o_ss;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = w_split[s];
            if (ws > 0.0f) {
                acc += ws * partial_o_ptr[(base_s + s) * D + d];
            }
        }
        dst[d] = __float2bfloat16_rn(acc * inv_sum);
    }
}

// ============================================================================
// 2. SM120 DRAFT GATHER-GQA BACKWARD (MMA + cp.async + ldmatrix, zero atomics!)
// ============================================================================

__global__ void sm120_draft_gqa_bwd_delta_kernel(
    const __nv_bfloat16* __restrict__ out_ptr,
    const __nv_bfloat16* __restrict__ do_ptr,
    float* __restrict__ delta_ptr,
    int64_t o_sb, int64_t o_shkv, int64_t o_sg, int64_t o_ss,
    int64_t do_sb, int64_t do_shkv, int64_t do_sg, int64_t do_ss,
    int nb, int H_kv, int G, int B_draft, int D) {
    const int row_flat = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int M_Q = G * B_draft;
    const int total_rows = nb * H_kv * M_Q;
    if (row_flat >= total_rows) return;

    const int m_idx = row_flat % M_Q;
    const int bh = row_flat / M_Q;
    const int h_kv = bh % H_kv;
    const int b = bh / H_kv;
    const int g_idx = m_idx / B_draft;
    const int s_idx = m_idx - g_idx * B_draft;

    const __nv_bfloat16* o_row = out_ptr + b * o_sb + h_kv * o_shkv + g_idx * o_sg + s_idx * o_ss;
    const __nv_bfloat16* do_row = do_ptr + b * do_sb + h_kv * do_shkv + g_idx * do_sg + s_idx * do_ss;

    const int lane = threadIdx.x & 31;
    float sum = 0.0f;
    const int d_vecs = D >> 3;
    for (int i = lane; i < d_vecs; i += 32) {
        const uint4 vo = reinterpret_cast<const uint4*>(o_row)[i];
        const uint4 vdo = reinterpret_cast<const uint4*>(do_row)[i];
        const __nv_bfloat162* bo = reinterpret_cast<const __nv_bfloat162*>(&vo);
        const __nv_bfloat162* bdo = reinterpret_cast<const __nv_bfloat162*>(&vdo);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fo = __bfloat1622float2(bo[j]);
            const float2 fdo = __bfloat1622float2(bdo[j]);
            sum += fo.x * fdo.x + fo.y * fdo.y;
        }
    }
    sum = warp_all_sum(sum);
    if (lane == 0) {
        delta_ptr[row_flat] = sum;
    }
}

template <int HEAD_DIM>
__global__ void sm120_draft_gqa_bwd_dq_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ do_ptr,
    const float* __restrict__ lse_ptr,
    const float* __restrict__ delta_ptr,
    const __nv_bfloat16* __restrict__ k_pool_ptr,
    const __nv_bfloat16* __restrict__ v_pool_ptr,
    const __nv_bfloat16* __restrict__ k_draft_ptr,
    const __nv_bfloat16* __restrict__ v_draft_ptr,
    const void* __restrict__ ctx_idx_ptr,
    const uint8_t* __restrict__ ctx_valid_ptr,
    const float* __restrict__ far_bias_ptr,
    __nv_bfloat16* __restrict__ dq_ptr,
    float* __restrict__ partial_dq_ptr,
    float* __restrict__ d_far_bias_ptr,
    int64_t q_sb, int64_t q_shkv, int64_t q_sg, int64_t q_ss,
    int64_t do_sb, int64_t do_shkv, int64_t do_sg, int64_t do_ss,
    int64_t dq_sb, int64_t dq_shkv, int64_t dq_sg, int64_t dq_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int64_t kp_sc, int64_t kp_sh,
    int64_t vp_sc, int64_t vp_sh,
    int64_t kd_sb, int64_t kd_sh, int64_t kd_ss,
    int64_t vd_sb, int64_t vd_sh, int64_t vd_ss,
    int64_t ci_sb,
    int64_t fb_sb, int64_t fb_sh,
    float scale,
    int nb, int H_kv, int G, int B_draft,
    int K_ctx, int k_base, int k_far,
    int mask_mode, int sub_block_size,
    int far_bias_mode, int ctx_idx_is_i64,
    int num_splits) {
    constexpr int kWarps = 4;
    constexpr int kBlockM = 16;
    constexpr int kBlockN = 32;
    constexpr int kDPerWarp = HEAD_DIM / kWarps;
    constexpr int kNTilesPerWarp = kDPerWarp / 8;

    const int b = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int combined_z = blockIdx.z;
    const int split_id = combined_z % num_splits;
    const int m_tile = combined_z / num_splits;

    const int M_Q = G * B_draft;
    const int m0 = m_tile * kBlockM;
    if (m0 >= M_Q) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t_in_g = lane & 3;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sDO = sQ + kBlockM * HEAD_DIM;
    __nv_bfloat16* sKV = sDO + kBlockM * HEAD_DIM;
    __nv_bfloat16* sDS = sKV + kBlockN * HEAD_DIM;
    float* sDSf = reinterpret_cast<float*>(sDS + kBlockM * kBlockN);
    int64_t* sSlots = reinterpret_cast<int64_t*>(sDSf + kBlockM * kBlockN);
    uint8_t* sValid = reinterpret_cast<uint8_t*>(sSlots + kBlockN);

    constexpr int kVecPerRow = HEAD_DIM / 8;
    const int total_q_vecs = kBlockM * kVecPerRow;
    for (int idx = tid; idx < total_q_vecs; idx += 128) {
        const int r = idx / kVecPerRow;
        const int c8 = (idx % kVecPerRow) * 8;
        const int m_idx = m0 + r;
        const int sw_c = swizzle_col_bf16(r, c8);
        const bool valid_m = (m_idx < M_Q);
        const int g_idx = valid_m ? (m_idx / B_draft) : 0;
        const int s_idx = valid_m ? (m_idx - g_idx * B_draft) : 0;
        cp_async_cg_16_pred(
            &sQ[r * HEAD_DIM + sw_c],
            q_ptr + b * q_sb + h_kv * q_shkv + g_idx * q_sg + s_idx * q_ss + c8,
            valid_m);
        cp_async_cg_16_pred(
            &sDO[r * HEAD_DIM + sw_c],
            do_ptr + b * do_sb + h_kv * do_shkv + g_idx * do_sg + s_idx * do_ss + c8,
            valid_m);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int m_row0 = m0 + group;
    const int m_row1 = m0 + group + 8;
    const bool m0_valid = (m_row0 < M_Q);
    const bool m1_valid = (m_row1 < M_Q);
    const int g_row0 = m0_valid ? (m_row0 / B_draft) : 0;
    const int s_row0 = m0_valid ? (m_row0 - g_row0 * B_draft) : 0;
    const int g_row1 = m1_valid ? (m_row1 / B_draft) : 0;
    const int s_row1 = m1_valid ? (m_row1 - g_row1 * B_draft) : 0;
    const int hq_row0 = h_kv * G + g_row0;
    const int hq_row1 = h_kv * G + g_row1;

    const int64_t bh_base = (static_cast<int64_t>(b) * H_kv + h_kv) * M_Q;
    const float lse0 = m0_valid ? lse_ptr[b * lse_sb + h_kv * lse_shkv + g_row0 * lse_sg + s_row0 * lse_ss] : 0.0f;
    const float lse1 = m1_valid ? lse_ptr[b * lse_sb + h_kv * lse_shkv + g_row1 * lse_sg + s_row1 * lse_ss] : 0.0f;
    const float del0 = m0_valid ? delta_ptr[bh_base + m_row0] : 0.0f;
    const float del1 = m1_valid ? delta_ptr[bh_base + m_row1] : 0.0f;

    float dq_acc[kNTilesPerWarp][4];
    #pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        dq_acc[nt][0] = 0.0f; dq_acc[nt][1] = 0.0f; dq_acc[nt][2] = 0.0f; dq_acc[nt][3] = 0.0f;
    }

    const int total_n_tiles = (K_ctx + kBlockN - 1) / kBlockN;
    const int tiles_per_split = (total_n_tiles + num_splits - 1) / num_splits;
    const int n_tile_start = split_id * tiles_per_split;
    int n_tile_end = n_tile_start + tiles_per_split;
    if (n_tile_end > total_n_tiles) n_tile_end = total_n_tiles;

    const __nv_bfloat16* kp_h = k_pool_ptr + h_kv * kp_sh;
    const __nv_bfloat16* vp_h = v_pool_ptr + h_kv * vp_sh;
    const int64_t ci_row_off = b * ci_sb;
    const uint8_t* cv_row = ctx_valid_ptr + ci_row_off;
    constexpr int total_kv_vecs = kBlockN * kVecPerRow;
    const int d_warp_base = warp_id * kDPerWarp;
    const int n_col0 = warp_id * 8 + t_in_g * 2;
    const int n_col1 = n_col0 + 1;

    const int ld_a_row = lane & 15;
    const int ld_a_col8 = (lane >> 4) << 3;
    const int ld_b_row = warp_id * 8 + (lane & 7);
    const int ld_b_col8 = ((lane >> 3) & 1) << 3;
    const int ld_kt_row = lane & 15;

    // ---- Stage 1: Context KV tiles ----
    for (int nt_k = n_tile_start; nt_k < n_tile_end; ++nt_k) {
        const int n0 = nt_k * kBlockN;
        if (tid < kBlockN) {
            const int n_pos = n0 + tid;
            uint8_t vflag = 0;
            int64_t slot = 0;
            if (n_pos < K_ctx) {
                vflag = cv_row[n_pos];
                if (vflag != 0) {
                    slot = read_ctx_slot(ctx_idx_ptr, ci_row_off + n_pos, ctx_idx_is_i64);
                }
            }
            sValid[tid] = vflag;
            sSlots[tid] = slot;
        }
        __syncthreads();

        // 1a. cp.async gather V[32, D] into sKV -> dP = dO @ V^T
        for (int idx = tid; idx < total_kv_vecs; idx += 128) {
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_bf16(r, c8);
            cp_async_cg_16_pred(&sKV[r * HEAD_DIM + sw_c], vp_h + sSlots[r] * vp_sc + c8, sValid[r] != 0);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        #pragma unroll
        for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &sDO[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
            ldmatrix_x2(b0, b1, &sKV[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
            mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, a0, a1, a2, a3, b0, b1, dp0, dp1, dp2, dp3);
        }
        __syncthreads();

        // 1b. cp.async gather K[32, D] into sKV -> S = Q @ K^T -> dS -> dQ += dS @ K
        for (int idx = tid; idx < total_kv_vecs; idx += 128) {
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_bf16(r, c8);
            cp_async_cg_16_pred(&sKV[r * HEAD_DIM + sw_c], kp_h + sSlots[r] * kp_sc + c8, sValid[r] != 0);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &sQ[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
            ldmatrix_x2(b0, b1, &sKV[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
            mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
        }

        const bool v0 = (sValid[n_col0] != 0);
        const bool v1 = (sValid[n_col1] != 0);
        const float fb00 = v0 ? load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq_row0, n0 + n_col0, k_base, k_far, fb_sb, fb_sh) : 0.0f;
        const float fb01 = v1 ? load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq_row0, n0 + n_col1, k_base, k_far, fb_sb, fb_sh) : 0.0f;
        const float fb10 = v0 ? load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq_row1, n0 + n_col0, k_base, k_far, fb_sb, fb_sh) : 0.0f;
        const float fb11 = v1 ? load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq_row1, n0 + n_col1, k_base, k_far, fb_sb, fb_sh) : 0.0f;

        const float ds0 = (m0_valid && v0 && lse0 > -1.0e29f) ? (__expf(s0 * scale + fb00 - lse0) * (dp0 - del0)) : 0.0f;
        const float ds1 = (m0_valid && v1 && lse0 > -1.0e29f) ? (__expf(s1 * scale + fb01 - lse0) * (dp1 - del0)) : 0.0f;
        const float ds2 = (m1_valid && v0 && lse1 > -1.0e29f) ? (__expf(s2 * scale + fb10 - lse1) * (dp2 - del1)) : 0.0f;
        const float ds3 = (m1_valid && v1 && lse1 > -1.0e29f) ? (__expf(s3 * scale + fb11 - lse1) * (dp3 - del1)) : 0.0f;

        *reinterpret_cast<uint32_t*>(&sDS[group * kBlockN + n_col0]) =
            pack_bf16_u32(__float2bfloat16_rn(ds0), __float2bfloat16_rn(ds1));
        *reinterpret_cast<uint32_t*>(&sDS[(group + 8) * kBlockN + n_col0]) =
            pack_bf16_u32(__float2bfloat16_rn(ds2), __float2bfloat16_rn(ds3));

        if (d_far_bias_ptr != nullptr && far_bias_mode != kFarBiasNone) {
            sDSf[group * kBlockN + n_col0] = ds0;
            sDSf[group * kBlockN + n_col1] = ds1;
            sDSf[(group + 8) * kBlockN + n_col0] = ds2;
            sDSf[(group + 8) * kBlockN + n_col1] = ds3;
        }
        __syncthreads();

        if (d_far_bias_ptr != nullptr && far_bias_mode != kFarBiasNone && tid < kBlockN) {
            if (sValid[tid] != 0) {
                const int n_pos = n0 + tid;
                if (far_bias_mode == kFarBiasSharedTail) {
                    const int far_pos = n_pos - k_base;
                    if (far_pos >= 0 && far_pos < k_far) {
                        float sum_ds = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < kBlockM; ++r) sum_ds += sDSf[r * kBlockN + tid];
                        atomicAdd(&d_far_bias_ptr[b * fb_sb + far_pos], sum_ds);
                    }
                } else if (far_bias_mode == kFarBiasPerHeadFull) {
                    for (int r = 0; r < kBlockM; ++r) {
                        const int m_r = m0 + r;
                        if (m_r < M_Q) {
                            const int hq_r = h_kv * G + (m_r / B_draft);
                            atomicAdd(&d_far_bias_ptr[b * fb_sb + hq_r * fb_sh + n_pos], sDSf[r * kBlockN + tid]);
                        }
                    }
                }
            }
        }

        // dQ += dS[16, 32] @ K[32, D/4] via ldmatrix_x4 + ldmatrix_x2_trans!
        #pragma unroll
        for (int k_step = 0; k_step < kBlockN; k_step += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sDS[ld_a_row * kBlockN + k_step + ld_a_col8]);
            const int k_r = k_step + ld_kt_row;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                uint32_t b0, b1;
                const int d_c8 = d_warp_base + nt * 8;
                ldmatrix_x2_trans(b0, b1, &sKV[k_r * HEAD_DIM + swizzle_col_bf16(k_r, d_c8)]);
                mma_m16n8k16_bf16(
                    dq_acc[nt][0], dq_acc[nt][1], dq_acc[nt][2], dq_acc[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    dq_acc[nt][0], dq_acc[nt][1], dq_acc[nt][2], dq_acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // ---- Stage 2: Draft KV contribution to dQ (on last split) ----
    if (split_id == num_splits - 1 && B_draft > 0) {
        const __nv_bfloat16* kd_bh = k_draft_ptr + b * kd_sb + h_kv * kd_sh;
        const __nv_bfloat16* vd_bh = v_draft_ptr + b * vd_sb + h_kv * vd_sh;
        for (int dk0 = 0; dk0 < B_draft; dk0 += kBlockN) {
            for (int idx = tid; idx < total_kv_vecs; idx += 128) {
                const int r = idx / kVecPerRow;
                const int c8 = (idx % kVecPerRow) * 8;
                const int sw_c = swizzle_col_bf16(r, c8);
                cp_async_cg_16_pred(&sKV[r * HEAD_DIM + sw_c], vd_bh + (dk0 + r) * vd_ss + c8, dk0 + r < B_draft);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &sDO[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
                ldmatrix_x2(b0, b1, &sKV[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, a0, a1, a2, a3, b0, b1, dp0, dp1, dp2, dp3);
            }
            __syncthreads();

            for (int idx = tid; idx < total_kv_vecs; idx += 128) {
                const int r = idx / kVecPerRow;
                const int c8 = (idx % kVecPerRow) * 8;
                const int sw_c = swizzle_col_bf16(r, c8);
                cp_async_cg_16_pred(&sKV[r * HEAD_DIM + sw_c], kd_bh + (dk0 + r) * kd_ss + c8, dk0 + r < B_draft);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &sQ[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
                ldmatrix_x2(b0, b1, &sKV[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
                mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
            }

            const int dk_c0 = dk0 + n_col0;
            const int dk_c1 = dk0 + n_col1;
            const bool v00 = m0_valid && (dk_c0 < B_draft) && draft_pair_valid(dk_c0, s_row0, mask_mode, sub_block_size) && (lse0 > -1.0e29f);
            const bool v01 = m0_valid && (dk_c1 < B_draft) && draft_pair_valid(dk_c1, s_row0, mask_mode, sub_block_size) && (lse0 > -1.0e29f);
            const bool v10 = m1_valid && (dk_c0 < B_draft) && draft_pair_valid(dk_c0, s_row1, mask_mode, sub_block_size) && (lse1 > -1.0e29f);
            const bool v11 = m1_valid && (dk_c1 < B_draft) && draft_pair_valid(dk_c1, s_row1, mask_mode, sub_block_size) && (lse1 > -1.0e29f);

            const float ds0 = v00 ? (__expf(s0 * scale - lse0) * (dp0 - del0)) : 0.0f;
            const float ds1 = v01 ? (__expf(s1 * scale - lse0) * (dp1 - del0)) : 0.0f;
            const float ds2 = v10 ? (__expf(s2 * scale - lse1) * (dp2 - del1)) : 0.0f;
            const float ds3 = v11 ? (__expf(s3 * scale - lse1) * (dp3 - del1)) : 0.0f;

            *reinterpret_cast<uint32_t*>(&sDS[group * kBlockN + n_col0]) =
                pack_bf16_u32(__float2bfloat16_rn(ds0), __float2bfloat16_rn(ds1));
            *reinterpret_cast<uint32_t*>(&sDS[(group + 8) * kBlockN + n_col0]) =
                pack_bf16_u32(__float2bfloat16_rn(ds2), __float2bfloat16_rn(ds3));
            __syncthreads();

            const int n_steps = (B_draft - dk0 > 16) ? 32 : 16;
            for (int k_step = 0; k_step < n_steps; k_step += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sDS[ld_a_row * kBlockN + k_step + ld_a_col8]);
                const int k_r = k_step + ld_kt_row;
                #pragma unroll
                for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                    uint32_t b0, b1;
                    const int d_c8 = d_warp_base + nt * 8;
                    ldmatrix_x2_trans(b0, b1, &sKV[k_r * HEAD_DIM + swizzle_col_bf16(k_r, d_c8)]);
                    mma_m16n8k16_bf16(
                        dq_acc[nt][0], dq_acc[nt][1], dq_acc[nt][2], dq_acc[nt][3],
                        a0, a1, a2, a3, b0, b1,
                        dq_acc[nt][0], dq_acc[nt][1], dq_acc[nt][2], dq_acc[nt][3]);
                }
            }
            __syncthreads();
        }
    }

    if (num_splits == 1) {
        if (m0_valid) {
            __nv_bfloat16* dst0 = dq_ptr + b * dq_sb + h_kv * dq_shkv + g_row0 * dq_sg + s_row0 * dq_ss;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
                *reinterpret_cast<uint32_t*>(&dst0[d_c]) = pack_bf16_u32(
                    __float2bfloat16_rn(dq_acc[nt][0] * scale),
                    __float2bfloat16_rn(dq_acc[nt][1] * scale));
            }
        }
        if (m1_valid) {
            __nv_bfloat16* dst1 = dq_ptr + b * dq_sb + h_kv * dq_shkv + g_row1 * dq_sg + s_row1 * dq_ss;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
                *reinterpret_cast<uint32_t*>(&dst1[d_c]) = pack_bf16_u32(
                    __float2bfloat16_rn(dq_acc[nt][2] * scale),
                    __float2bfloat16_rn(dq_acc[nt][3] * scale));
            }
        }
    } else {
        if (m0_valid) {
            const int64_t ps_idx = (bh_base + m_row0) * num_splits + split_id;
            float* pdq0 = partial_dq_ptr + ps_idx * HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
                pdq0[d_c] = dq_acc[nt][0];
                pdq0[d_c + 1] = dq_acc[nt][1];
            }
        }
        if (m1_valid) {
            const int64_t ps_idx = (bh_base + m_row1) * num_splits + split_id;
            float* pdq1 = partial_dq_ptr + ps_idx * HEAD_DIM;
            #pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
                const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
                pdq1[d_c] = dq_acc[nt][2];
                pdq1[d_c + 1] = dq_acc[nt][3];
            }
        }
    }
}

__global__ void sm120_draft_gqa_bwd_dq_splitk_reduce_kernel(
    const float* __restrict__ partial_dq_ptr,
    __nv_bfloat16* __restrict__ dq_ptr,
    int64_t dq_sb, int64_t dq_shkv, int64_t dq_sg, int64_t dq_ss,
    float scale,
    int H_kv, int G, int B_draft, int D, int num_splits) {
    const int row_flat = blockIdx.x;
    const int M_Q = G * B_draft;
    const int m_idx = row_flat % M_Q;
    const int bh = row_flat / M_Q;
    const int h_kv = bh % H_kv;
    const int b = bh / H_kv;
    const int g_idx = m_idx / B_draft;
    const int s_idx = m_idx - g_idx * B_draft;

    const int64_t base_s = static_cast<int64_t>(row_flat) * num_splits;
    __nv_bfloat16* dst = dq_ptr + b * dq_sb + h_kv * dq_shkv + g_idx * dq_sg + s_idx * dq_ss;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            acc += partial_dq_ptr[(base_s + s) * D + d];
        }
        dst[d] = __float2bfloat16_rn(acc * scale);
    }
}

template <int HEAD_DIM>
__global__ void sm120_draft_gqa_bwd_dkv_draft_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ do_ptr,
    const float* __restrict__ lse_ptr,
    const float* __restrict__ delta_ptr,
    const __nv_bfloat16* __restrict__ k_draft_ptr,
    const __nv_bfloat16* __restrict__ v_draft_ptr,
    __nv_bfloat16* __restrict__ dk_draft_ptr,
    __nv_bfloat16* __restrict__ dv_draft_ptr,
    int64_t q_sb, int64_t q_shkv, int64_t q_sg, int64_t q_ss,
    int64_t do_sb, int64_t do_shkv, int64_t do_sg, int64_t do_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int64_t kd_sb, int64_t kd_sh, int64_t kd_ss,
    int64_t vd_sb, int64_t vd_sh, int64_t vd_ss,
    int64_t dkd_sb, int64_t dkd_sh, int64_t dkd_ss,
    int64_t dvd_sb, int64_t dvd_sh, int64_t dvd_ss,
    float scale,
    int H_kv, int G, int B_draft,
    int mask_mode, int sub_block_size) {
    constexpr int kWarps = 4;
    constexpr int kBlockM = 16;
    constexpr int kBlockN = 16;
    constexpr int kDPerWarp = HEAD_DIM / kWarps;
    constexpr int kNTilesPerWarp = kDPerWarp / 8;

    const int b = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int dk0 = blockIdx.z * kBlockN;
    if (dk0 >= B_draft) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t_in_g = lane & 3;
    const int M_Q = G * B_draft;
    const int d_warp_base = warp_id * kDPerWarp;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sV = sK + kBlockN * HEAD_DIM;
    __nv_bfloat16* sQ = sV + kBlockN * HEAD_DIM;
    __nv_bfloat16* sDO = sQ + kBlockM * HEAD_DIM;
    __nv_bfloat16* sPT = sDO + kBlockM * HEAD_DIM;
    __nv_bfloat16* sDST = sPT + kBlockN * kBlockM;

    constexpr int kVecPerRow = HEAD_DIM / 8;
    const __nv_bfloat16* kd_bh = k_draft_ptr + b * kd_sb + h_kv * kd_sh;
    const __nv_bfloat16* vd_bh = v_draft_ptr + b * vd_sb + h_kv * vd_sh;

    for (int idx = tid; idx < kBlockN * kVecPerRow; idx += 128) {
        const int r = idx / kVecPerRow;
        const int c8 = (idx % kVecPerRow) * 8;
        const int sw_c = swizzle_col_bf16(r, c8);
        const bool v = (dk0 + r < B_draft);
        cp_async_cg_16_pred(&sK[r * HEAD_DIM + sw_c], kd_bh + (dk0 + r) * kd_ss + c8, v);
        cp_async_cg_16_pred(&sV[r * HEAD_DIM + sw_c], vd_bh + (dk0 + r) * vd_ss + c8, v);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dk_acc[kNTilesPerWarp][4];
    float dv_acc[kNTilesPerWarp][4];
    #pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        dk_acc[nt][0] = 0.0f; dk_acc[nt][1] = 0.0f; dk_acc[nt][2] = 0.0f; dk_acc[nt][3] = 0.0f;
        dv_acc[nt][0] = 0.0f; dv_acc[nt][1] = 0.0f; dv_acc[nt][2] = 0.0f; dv_acc[nt][3] = 0.0f;
    }

    const int64_t bh_base = (static_cast<int64_t>(b) * H_kv + h_kv) * M_Q;
    const int ld_a_row = lane & 15;
    const int ld_a_col8 = (lane >> 4) << 3;
    const int ld_b_row = warp_id * 8 + (lane & 7);
    const int ld_b_col8 = ((lane >> 3) & 1) << 3;

    for (int m0 = 0; m0 < M_Q; m0 += kBlockM) {
        for (int idx = tid; idx < kBlockM * kVecPerRow; idx += 128) {
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_bf16(r, c8);
            const int m_idx = m0 + r;
            const bool valid_m = (m_idx < M_Q);
            const int g_idx = valid_m ? (m_idx / B_draft) : 0;
            const int s_idx = valid_m ? (m_idx - g_idx * B_draft) : 0;
            cp_async_cg_16_pred(
                &sQ[r * HEAD_DIM + sw_c],
                q_ptr + b * q_sb + h_kv * q_shkv + g_idx * q_sg + s_idx * q_ss + c8,
                valid_m);
            cp_async_cg_16_pred(
                &sDO[r * HEAD_DIM + sw_c],
                do_ptr + b * do_sb + h_kv * do_shkv + g_idx * do_sg + s_idx * do_ss + c8,
                valid_m);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        if (warp_id < 2) {
            const int n_off = warp_id * 8;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                uint32_t aq0, aq1, aq2, aq3, bk0, bk1;
                ldmatrix_x4(aq0, aq1, aq2, aq3, &sQ[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
                ldmatrix_x2(bk0, bk1, &sK[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
                mma_m16n8k16_bf16(s0, s1, s2, s3, aq0, aq1, aq2, aq3, bk0, bk1, s0, s1, s2, s3);

                uint32_t ao0, ao1, ao2, ao3, bv0, bv1;
                ldmatrix_x4(ao0, ao1, ao2, ao3, &sDO[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
                ldmatrix_x2(bv0, bv1, &sV[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, ao0, ao1, ao2, ao3, bv0, bv1, dp0, dp1, dp2, dp3);
            }

            const int m_r0 = m0 + group;
            const int m_r1 = m0 + group + 8;
            const bool mr0_v = (m_r0 < M_Q);
            const bool mr1_v = (m_r1 < M_Q);
            const int g_r0 = mr0_v ? (m_r0 / B_draft) : 0;
            const int s_r0 = mr0_v ? (m_r0 - g_r0 * B_draft) : 0;
            const int g_r1 = mr1_v ? (m_r1 / B_draft) : 0;
            const int s_r1 = mr1_v ? (m_r1 - g_r1 * B_draft) : 0;

            const float lse0 = mr0_v ? lse_ptr[b * lse_sb + h_kv * lse_shkv + g_r0 * lse_sg + s_r0 * lse_ss] : -1.0e30f;
            const float lse1 = mr1_v ? lse_ptr[b * lse_sb + h_kv * lse_shkv + g_r1 * lse_sg + s_r1 * lse_ss] : -1.0e30f;
            const float del0 = mr0_v ? delta_ptr[bh_base + m_r0] : 0.0f;
            const float del1 = mr1_v ? delta_ptr[bh_base + m_r1] : 0.0f;

            const int nc0 = n_off + t_in_g * 2;
            const int nc1 = nc0 + 1;
            const int dkc0 = dk0 + nc0;
            const int dkc1 = dk0 + nc1;

            const bool v00 = mr0_v && (dkc0 < B_draft) && draft_pair_valid(dkc0, s_r0, mask_mode, sub_block_size) && (lse0 > -1.0e29f);
            const bool v01 = mr0_v && (dkc1 < B_draft) && draft_pair_valid(dkc1, s_r0, mask_mode, sub_block_size) && (lse0 > -1.0e29f);
            const bool v10 = mr1_v && (dkc0 < B_draft) && draft_pair_valid(dkc0, s_r1, mask_mode, sub_block_size) && (lse1 > -1.0e29f);
            const bool v11 = mr1_v && (dkc1 < B_draft) && draft_pair_valid(dkc1, s_r1, mask_mode, sub_block_size) && (lse1 > -1.0e29f);

            const float p00 = v00 ? __expf(s0 * scale - lse0) : 0.0f;
            const float p01 = v01 ? __expf(s1 * scale - lse0) : 0.0f;
            const float p10 = v10 ? __expf(s2 * scale - lse1) : 0.0f;
            const float p11 = v11 ? __expf(s3 * scale - lse1) : 0.0f;

            sPT[nc0 * kBlockM + group] = __float2bfloat16_rn(p00);
            sPT[nc1 * kBlockM + group] = __float2bfloat16_rn(p01);
            sPT[nc0 * kBlockM + (group + 8)] = __float2bfloat16_rn(p10);
            sPT[nc1 * kBlockM + (group + 8)] = __float2bfloat16_rn(p11);

            sDST[nc0 * kBlockM + group] = __float2bfloat16_rn(v00 ? p00 * (dp0 - del0) : 0.0f);
            sDST[nc1 * kBlockM + group] = __float2bfloat16_rn(v01 ? p01 * (dp1 - del0) : 0.0f);
            sDST[nc0 * kBlockM + (group + 8)] = __float2bfloat16_rn(v10 ? p10 * (dp2 - del1) : 0.0f);
            sDST[nc1 * kBlockM + (group + 8)] = __float2bfloat16_rn(v11 ? p11 * (dp3 - del1) : 0.0f);
        }
        __syncthreads();

        uint32_t ap0, ap1, ap2, ap3, ad0, ad1, ad2, ad3;
        ldmatrix_x4(ap0, ap1, ap2, ap3, &sPT[ld_a_row * kBlockM + ld_a_col8]);
        ldmatrix_x4(ad0, ad1, ad2, ad3, &sDST[ld_a_row * kBlockM + ld_a_col8]);

        #pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const int d_c8 = d_warp_base + nt * 8;
            uint32_t bo0, bo1, bq0, bq1;
            ldmatrix_x2_trans(bo0, bo1, &sDO[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, d_c8)]);
            mma_m16n8k16_bf16(
                dv_acc[nt][0], dv_acc[nt][1], dv_acc[nt][2], dv_acc[nt][3],
                ap0, ap1, ap2, ap3, bo0, bo1,
                dv_acc[nt][0], dv_acc[nt][1], dv_acc[nt][2], dv_acc[nt][3]);

            ldmatrix_x2_trans(bq0, bq1, &sQ[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, d_c8)]);
            mma_m16n8k16_bf16(
                dk_acc[nt][0], dk_acc[nt][1], dk_acc[nt][2], dk_acc[nt][3],
                ad0, ad1, ad2, ad3, bq0, bq1,
                dk_acc[nt][0], dk_acc[nt][1], dk_acc[nt][2], dk_acc[nt][3]);
        }
        __syncthreads();
    }

    const int dk_r0 = dk0 + group;
    const int dk_r1 = dk0 + group + 8;
    if (dk_r0 < B_draft) {
        __nv_bfloat16* dkd0 = dk_draft_ptr + b * dkd_sb + h_kv * dkd_sh + dk_r0 * dkd_ss;
        __nv_bfloat16* dvd0 = dv_draft_ptr + b * dvd_sb + h_kv * dvd_sh + dk_r0 * dvd_ss;
        #pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
            *reinterpret_cast<uint32_t*>(&dkd0[d_c]) = pack_bf16_u32(
                __float2bfloat16_rn(dk_acc[nt][0] * scale),
                __float2bfloat16_rn(dk_acc[nt][1] * scale));
            *reinterpret_cast<uint32_t*>(&dvd0[d_c]) = pack_bf16_u32(
                __float2bfloat16_rn(dv_acc[nt][0]),
                __float2bfloat16_rn(dv_acc[nt][1]));
        }
    }
    if (dk_r1 < B_draft) {
        __nv_bfloat16* dkd1 = dk_draft_ptr + b * dkd_sb + h_kv * dkd_sh + dk_r1 * dkd_ss;
        __nv_bfloat16* dvd1 = dv_draft_ptr + b * dvd_sb + h_kv * dvd_sh + dk_r1 * dvd_ss;
        #pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
            *reinterpret_cast<uint32_t*>(&dkd1[d_c]) = pack_bf16_u32(
                __float2bfloat16_rn(dk_acc[nt][2] * scale),
                __float2bfloat16_rn(dk_acc[nt][3] * scale));
            *reinterpret_cast<uint32_t*>(&dvd1[d_c]) = pack_bf16_u32(
                __float2bfloat16_rn(dv_acc[nt][2]),
                __float2bfloat16_rn(dv_acc[nt][3]));
        }
    }
}

template <int HEAD_DIM>
__global__ void sm120_draft_gqa_bwd_dkv_ctx_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ do_ptr,
    const float* __restrict__ lse_ptr,
    const float* __restrict__ delta_ptr,
    const __nv_bfloat16* __restrict__ k_pool_ptr,
    const __nv_bfloat16* __restrict__ v_pool_ptr,
    const void* __restrict__ ctx_idx_ptr,
    const uint8_t* __restrict__ ctx_valid_ptr,
    const float* __restrict__ far_bias_ptr,
    float* __restrict__ d_ctx_k_ptr,
    float* __restrict__ d_ctx_v_ptr,
    int64_t q_sb, int64_t q_shkv, int64_t q_sg, int64_t q_ss,
    int64_t do_sb, int64_t do_shkv, int64_t do_sg, int64_t do_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int64_t kp_sc, int64_t kp_sh,
    int64_t vp_sc, int64_t vp_sh,
    int64_t dck_sc, int64_t dck_sh,
    int64_t dcv_sc, int64_t dcv_sh,
    int64_t ci_sb,
    int64_t fb_sb, int64_t fb_sh,
    float scale,
    int H_kv, int G, int B_draft,
    int K_ctx, int k_base, int k_far,
    int far_bias_mode, int ctx_idx_is_i64) {
    constexpr int kWarps = 4;
    constexpr int kBlockM = 16;
    constexpr int kBlockN = 16;
    constexpr int kDPerWarp = HEAD_DIM / kWarps;
    constexpr int kNTilesPerWarp = kDPerWarp / 8;

    const int b = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int n0 = blockIdx.z * kBlockN;
    if (n0 >= K_ctx) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t_in_g = lane & 3;
    const int M_Q = G * B_draft;
    const int d_warp_base = warp_id * kDPerWarp;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sV = sK + kBlockN * HEAD_DIM;
    __nv_bfloat16* sQ = sV + kBlockN * HEAD_DIM;
    __nv_bfloat16* sDO = sQ + kBlockM * HEAD_DIM;
    __nv_bfloat16* sPT = sDO + kBlockM * HEAD_DIM;
    __nv_bfloat16* sDST = sPT + kBlockN * kBlockM;
    int64_t* sSlots = reinterpret_cast<int64_t*>(sDST + kBlockN * kBlockM);
    uint8_t* sValid = reinterpret_cast<uint8_t*>(sSlots + kBlockN);

    const int64_t ci_row_off = b * ci_sb;
    if (tid < kBlockN) {
        const int n_pos = n0 + tid;
        uint8_t vf = 0;
        int64_t sl = 0;
        if (n_pos < K_ctx) {
            vf = ctx_valid_ptr[ci_row_off + n_pos];
            if (vf != 0) {
                sl = read_ctx_slot(ctx_idx_ptr, ci_row_off + n_pos, ctx_idx_is_i64);
            }
        }
        sValid[tid] = vf;
        sSlots[tid] = sl;
    }
    __syncthreads();

    constexpr int kVecPerRow = HEAD_DIM / 8;
    const __nv_bfloat16* kp_h = k_pool_ptr + h_kv * kp_sh;
    const __nv_bfloat16* vp_h = v_pool_ptr + h_kv * vp_sh;
    for (int idx = tid; idx < kBlockN * kVecPerRow; idx += 128) {
        const int r = idx / kVecPerRow;
        const int c8 = (idx % kVecPerRow) * 8;
        const int sw_c = swizzle_col_bf16(r, c8);
        const bool v = (sValid[r] != 0);
        cp_async_cg_16_pred(&sK[r * HEAD_DIM + sw_c], kp_h + sSlots[r] * kp_sc + c8, v);
        cp_async_cg_16_pred(&sV[r * HEAD_DIM + sw_c], vp_h + sSlots[r] * vp_sc + c8, v);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dk_acc[kNTilesPerWarp][4];
    float dv_acc[kNTilesPerWarp][4];
    #pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        dk_acc[nt][0] = 0.0f; dk_acc[nt][1] = 0.0f; dk_acc[nt][2] = 0.0f; dk_acc[nt][3] = 0.0f;
        dv_acc[nt][0] = 0.0f; dv_acc[nt][1] = 0.0f; dv_acc[nt][2] = 0.0f; dv_acc[nt][3] = 0.0f;
    }

    const int64_t bh_base = (static_cast<int64_t>(b) * H_kv + h_kv) * M_Q;
    const int ld_a_row = lane & 15;
    const int ld_a_col8 = (lane >> 4) << 3;
    const int ld_b_row = warp_id * 8 + (lane & 7);
    const int ld_b_col8 = ((lane >> 3) & 1) << 3;

    for (int m0 = 0; m0 < M_Q; m0 += kBlockM) {
        for (int idx = tid; idx < kBlockM * kVecPerRow; idx += 128) {
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_bf16(r, c8);
            const int m_idx = m0 + r;
            const bool valid_m = (m_idx < M_Q);
            const int g_idx = valid_m ? (m_idx / B_draft) : 0;
            const int s_idx = valid_m ? (m_idx - g_idx * B_draft) : 0;
            cp_async_cg_16_pred(
                &sQ[r * HEAD_DIM + sw_c],
                q_ptr + b * q_sb + h_kv * q_shkv + g_idx * q_sg + s_idx * q_ss + c8,
                valid_m);
            cp_async_cg_16_pred(
                &sDO[r * HEAD_DIM + sw_c],
                do_ptr + b * do_sb + h_kv * do_shkv + g_idx * do_sg + s_idx * do_ss + c8,
                valid_m);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        if (warp_id < 2) {
            const int n_off = warp_id * 8;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < HEAD_DIM; k0 += 16) {
                uint32_t aq0, aq1, aq2, aq3, bk0, bk1;
                ldmatrix_x4(aq0, aq1, aq2, aq3, &sQ[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
                ldmatrix_x2(bk0, bk1, &sK[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
                mma_m16n8k16_bf16(s0, s1, s2, s3, aq0, aq1, aq2, aq3, bk0, bk1, s0, s1, s2, s3);

                uint32_t ao0, ao1, ao2, ao3, bv0, bv1;
                ldmatrix_x4(ao0, ao1, ao2, ao3, &sDO[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, k0 + ld_a_col8)]);
                ldmatrix_x2(bv0, bv1, &sV[ld_b_row * HEAD_DIM + swizzle_col_bf16(ld_b_row, k0 + ld_b_col8)]);
                mma_m16n8k16_bf16(dp0, dp1, dp2, dp3, ao0, ao1, ao2, ao3, bv0, bv1, dp0, dp1, dp2, dp3);
            }

            const int m_r0 = m0 + group;
            const int m_r1 = m0 + group + 8;
            const bool mr0_v = (m_r0 < M_Q);
            const bool mr1_v = (m_r1 < M_Q);
            const int g_r0 = mr0_v ? (m_r0 / B_draft) : 0;
            const int s_r0 = mr0_v ? (m_r0 - g_r0 * B_draft) : 0;
            const int g_r1 = mr1_v ? (m_r1 / B_draft) : 0;
            const int s_r1 = mr1_v ? (m_r1 - g_r1 * B_draft) : 0;
            const int hq0 = h_kv * G + g_r0;
            const int hq1 = h_kv * G + g_r1;

            const float lse0 = mr0_v ? lse_ptr[b * lse_sb + h_kv * lse_shkv + g_r0 * lse_sg + s_r0 * lse_ss] : -1.0e30f;
            const float lse1 = mr1_v ? lse_ptr[b * lse_sb + h_kv * lse_shkv + g_r1 * lse_sg + s_r1 * lse_ss] : -1.0e30f;
            const float del0 = mr0_v ? delta_ptr[bh_base + m_r0] : 0.0f;
            const float del1 = mr1_v ? delta_ptr[bh_base + m_r1] : 0.0f;

            const int nc0 = n_off + t_in_g * 2;
            const int nc1 = nc0 + 1;
            const bool vn0 = (sValid[nc0] != 0);
            const bool vn1 = (sValid[nc1] != 0);

            const float fb00 = vn0 ? load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq0, n0 + nc0, k_base, k_far, fb_sb, fb_sh) : 0.0f;
            const float fb01 = vn1 ? load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq0, n0 + nc1, k_base, k_far, fb_sb, fb_sh) : 0.0f;
            const float fb10 = vn0 ? load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq1, n0 + nc0, k_base, k_far, fb_sb, fb_sh) : 0.0f;
            const float fb11 = vn1 ? load_far_bias_val(far_bias_ptr, far_bias_mode, b, hq1, n0 + nc1, k_base, k_far, fb_sb, fb_sh) : 0.0f;

            const float p00 = (mr0_v && vn0 && lse0 > -1.0e29f) ? __expf(s0 * scale + fb00 - lse0) : 0.0f;
            const float p01 = (mr0_v && vn1 && lse0 > -1.0e29f) ? __expf(s1 * scale + fb01 - lse0) : 0.0f;
            const float p10 = (mr1_v && vn0 && lse1 > -1.0e29f) ? __expf(s2 * scale + fb10 - lse1) : 0.0f;
            const float p11 = (mr1_v && vn1 && lse1 > -1.0e29f) ? __expf(s3 * scale + fb11 - lse1) : 0.0f;

            sPT[nc0 * kBlockM + group] = __float2bfloat16_rn(p00);
            sPT[nc1 * kBlockM + group] = __float2bfloat16_rn(p01);
            sPT[nc0 * kBlockM + (group + 8)] = __float2bfloat16_rn(p10);
            sPT[nc1 * kBlockM + (group + 8)] = __float2bfloat16_rn(p11);

            sDST[nc0 * kBlockM + group] = __float2bfloat16_rn(p00 * (dp0 - del0));
            sDST[nc1 * kBlockM + group] = __float2bfloat16_rn(p01 * (dp1 - del0));
            sDST[nc0 * kBlockM + (group + 8)] = __float2bfloat16_rn(p10 * (dp2 - del1));
            sDST[nc1 * kBlockM + (group + 8)] = __float2bfloat16_rn(p11 * (dp3 - del1));
        }
        __syncthreads();

        uint32_t ap0, ap1, ap2, ap3, ad0, ad1, ad2, ad3;
        ldmatrix_x4(ap0, ap1, ap2, ap3, &sPT[ld_a_row * kBlockM + ld_a_col8]);
        ldmatrix_x4(ad0, ad1, ad2, ad3, &sDST[ld_a_row * kBlockM + ld_a_col8]);

        #pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const int d_c8 = d_warp_base + nt * 8;
            uint32_t bo0, bo1, bq0, bq1;
            ldmatrix_x2_trans(bo0, bo1, &sDO[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, d_c8)]);
            mma_m16n8k16_bf16(
                dv_acc[nt][0], dv_acc[nt][1], dv_acc[nt][2], dv_acc[nt][3],
                ap0, ap1, ap2, ap3, bo0, bo1,
                dv_acc[nt][0], dv_acc[nt][1], dv_acc[nt][2], dv_acc[nt][3]);

            ldmatrix_x2_trans(bq0, bq1, &sQ[ld_a_row * HEAD_DIM + swizzle_col_bf16(ld_a_row, d_c8)]);
            mma_m16n8k16_bf16(
                dk_acc[nt][0], dk_acc[nt][1], dk_acc[nt][2], dk_acc[nt][3],
                ad0, ad1, ad2, ad3, bq0, bq1,
                dk_acc[nt][0], dk_acc[nt][1], dk_acc[nt][2], dk_acc[nt][3]);
        }
        __syncthreads();
    }

    if (sValid[group] != 0) {
        const int64_t sl0 = sSlots[group];
        float* dck0 = d_ctx_k_ptr + sl0 * dck_sc + h_kv * dck_sh;
        float* dcv0 = d_ctx_v_ptr + sl0 * dcv_sc + h_kv * dcv_sh;
        #pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
            atomicAdd(&dck0[d_c], dk_acc[nt][0] * scale);
            atomicAdd(&dck0[d_c + 1], dk_acc[nt][1] * scale);
            atomicAdd(&dcv0[d_c], dv_acc[nt][0]);
            atomicAdd(&dcv0[d_c + 1], dv_acc[nt][1]);
        }
    }
    if (sValid[group + 8] != 0) {
        const int64_t sl1 = sSlots[group + 8];
        float* dck1 = d_ctx_k_ptr + sl1 * dck_sc + h_kv * dck_sh;
        float* dcv1 = d_ctx_v_ptr + sl1 * dcv_sc + h_kv * dcv_sh;
        #pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const int d_c = d_warp_base + nt * 8 + t_in_g * 2;
            atomicAdd(&dck1[d_c], dk_acc[nt][2] * scale);
            atomicAdd(&dck1[d_c + 1], dk_acc[nt][3] * scale);
            atomicAdd(&dcv1[d_c], dv_acc[nt][2]);
            atomicAdd(&dcv1[d_c + 1], dv_acc[nt][3]);
        }
    }
}

// ============================================================================
// 3. SM120 L2-RESIDENT 1-PASS ONLINE LM-HEAD TOP-K CE + BWD
//    Wide-M Tensor Core MMA (BM=64 / 128 / 256) + cp.async double-buffered W
//    Stage A: Templated BM={64,128,256}, BN=64, BK={64,32} (1x W read!)
//    Stage B: Vectorized uint4/float4 LSE merge + in-place w_chunk rescale
//    Stage C: Templated BM={64,128,256}, BD=64, BK={64,32} + split-K (L2 W_c!)
//    Stage D: Vectorized uint4 top-K spike + tok_ce + bf16 d_hidden
//    Zero [N, V] HBM allocation! < 8 MiB bounded static scratch!
// ============================================================================

inline int choose_lm_v_chunk(int N, int D, int V) {
    // Keep W_c <= ~62 MiB (comfortably inside RTX 5090 96 MiB L2 so Stage C hits L2!)
    // and total scratch (w_chunk + dh_acc + tile_m/l) strictly < 8 MiB for N <= 256.
    int v_chunk = 10880;  // N<=128: 170*64 -> exact 170-SM full wave, W_c=61.3 MiB fits L2!
    if (N > 128) {
        // N=256 with BM=256, BN=64 -> v_chunk=9984 (156*64 -> 156 CTAs = 92% SM fill, 1x W read!)
        // w_chunk=4.875 MiB + dh_acc=2.75 MiB + tile_m/l=0.305 MiB = 7.93 MiB < 8.0 MiB!
        // W_c = 53.6 MiB (56% of 96 MiB L2 -> 100% L2 hit in Stage C!)
        v_chunk = 9984;
        if (N > 256) v_chunk = 4096;
        if (N > 512) v_chunk = 2048;
        if (N > 1024) v_chunk = 1024;
    }
    if (D > 0) {
        int max_l2_v = static_cast<int>((64LL * 1024LL * 1024LL) / (2LL * D));
        max_l2_v = (max_l2_v / 64) * 64;
        if (max_l2_v < 64) max_l2_v = 64;
        if (v_chunk > max_l2_v) v_chunk = max_l2_v;
    }
    if (v_chunk > V) {
        v_chunk = ((V + 63) / 64) * 64;
    }
    if (v_chunk < 64) v_chunk = 64;
    return v_chunk;
}

template <int STRIDE_BF16>
__device__ __forceinline__ int swizzle_col_stride(int row, int col) {
    if constexpr (STRIDE_BF16 >= 64) {
        return swizzle_col_bf16(row, col);
    } else {
        return swizzle_col_32(row, col);
    }
}

// Stage A: Templated Wide-M SM120 502-TFLOPS FP16-accum MMA (H @ W^T + softcap + tile LSE)
// Pure FP16 MMA accumulator -> ~84 regs (2-3 CTAs/SM!), zero spills, 1x W read!
// Stage D computes exact FP32 top-K logits, so tok_ce max_abs_diff stays << 1e-3!
template <int kBM, int kBN, int kBK, int kWarpsM, int kWarpsN>
__global__ void sm120_lm_head_chunk_fwd_w_kernel(
    const __nv_bfloat16* __restrict__ h_ptr,       // [N, D]
    const __nv_bfloat16* __restrict__ w_ptr,       // [V, D]
    __half* __restrict__ w_chunk_ptr,              // [N, V_CHUNK] fp16!
    float* __restrict__ tile_m_ptr,                // [N, num_bn_tiles]
    float* __restrict__ tile_l_ptr,                // [N, num_bn_tiles]
    int N, int D, int V,
    int v0, int v_len, int v_chunk_stride, int num_bn_tiles,
    float softcap) {
    constexpr int kWarps = kWarpsM * kWarpsN;
    constexpr int kThreads = kWarps * 32;
    constexpr int kWarpM = kBM / kWarpsM;
    constexpr int kWarpN = kBN / kWarpsN;
    constexpr int kMT = kWarpM / 16;
    constexpr int kNT = kWarpN / 8;
    constexpr int kVecPerRow = kBK / 8;
    constexpr int kHVecs = kBM * kVecPerRow;
    constexpr int kWVecs = kBN * kVecPerRow;
    static_assert(kHVecs % kThreads == 0, "kHVecs must divide kThreads");
    static_assert(kWVecs % kThreads == 0, "kWVecs must divide kThreads");
    static_assert(kWarpsN == 2, "kWarpsN must be 2");

    const int m0 = blockIdx.x * kBM;
    const int t_idx = blockIdx.y;
    const int n0_local = t_idx * kBN;
    if (m0 >= N || n0_local >= v_len) return;
    const int n0_global = v0 + n0_local;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t_in_g = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sH0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sH1 = sH0 + kBM * kBK;
    __nv_bfloat16* sW0 = sH1 + kBM * kBK;
    __nv_bfloat16* sW1 = sW0 + kBN * kBK;
    __nv_bfloat16* sH[2] = {sH0, sH1};
    __nv_bfloat16* sW[2] = {sW0, sW1};
    float* sMax = reinterpret_cast<float*>(smem_raw);
    float* sSum = sMax + kWarpsM * 16 * 2;

    uint32_t h_acc[kMT][kNT][2];
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            h_acc[mt][nt][0] = 0u;
            h_acc[mt][nt][1] = 0u;
        }
    }

    const bool d_aligned8 = ((D & 7) == 0);
    auto issue_load = [&](int buf, int k0) {
        #pragma unroll
        for (int i = 0; i < (kHVecs / kThreads); ++i) {
            const int idx = tid + i * kThreads;
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_stride<kBK>(r, c8);
            const bool h_ok = (m0 + r < N) && (k0 + c8 < D);
            if (d_aligned8 || k0 + c8 + 8 <= D) {
                cp_async_cg_16_pred(
                    &sH[buf][r * kBK + sw_c],
                    &h_ptr[static_cast<int64_t>(m0 + r) * D + k0 + c8],
                    h_ok);
            } else {
                __nv_bfloat16 th[8] = {};
                if (h_ok) {
                    for (int e = 0; e < 8 && k0 + c8 + e < D; ++e) {
                        th[e] = h_ptr[static_cast<int64_t>(m0 + r) * D + k0 + c8 + e];
                    }
                }
                *reinterpret_cast<uint4*>(&sH[buf][r * kBK + sw_c]) =
                    *reinterpret_cast<const uint4*>(th);
            }
        }
        #pragma unroll
        for (int i = 0; i < (kWVecs / kThreads); ++i) {
            const int idx = tid + i * kThreads;
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_stride<kBK>(r, c8);
            const int v_glob = n0_global + r;
            const bool w_ok = (n0_local + r < v_len) && (v_glob < V) && (k0 + c8 < D);
            if (d_aligned8 || k0 + c8 + 8 <= D) {
                cp_async_cg_16_pred(
                    &sW[buf][r * kBK + sw_c],
                    &w_ptr[static_cast<int64_t>(v_glob) * D + k0 + c8],
                    w_ok);
            } else {
                __nv_bfloat16 tw[8] = {};
                if (w_ok) {
                    for (int e = 0; e < 8 && k0 + c8 + e < D; ++e) {
                        tw[e] = w_ptr[static_cast<int64_t>(v_glob) * D + k0 + c8 + e];
                    }
                }
                *reinterpret_cast<uint4*>(&sW[buf][r * kBK + sw_c]) =
                    *reinterpret_cast<const uint4*>(tw);
            }
        }
        cp_async_commit();
    };

    const int n_k_tiles = (D + kBK - 1) / kBK;
    if (n_k_tiles > 0) issue_load(0, 0);

    const int ld_a_col8 = (lane >> 4) << 3;
    const int ld_b_col8 = ((lane >> 3) & 1) << 3;

    auto load_ab_ks = [&](int buf, int ks, uint32_t a[kMT][4], uint32_t b[kNT][2]) {
        #pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int ar = (warp_m * kMT + mt) * 16 + (lane & 15);
            ldmatrix_x4(
                a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                &sH[buf][ar * kBK + swizzle_col_stride<kBK>(ar, ks + ld_a_col8)]);
        }
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int wr = warp_n * kWarpN + nt * 8 + (lane & 7);
            ldmatrix_x2(
                b[nt][0], b[nt][1],
                &sW[buf][wr * kBK + swizzle_col_stride<kBK>(wr, ks + ld_b_col8)]);
        }
        #pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            a[mt][0] = bf16x2_to_fp16x2(a[mt][0]);
            a[mt][1] = bf16x2_to_fp16x2(a[mt][1]);
            a[mt][2] = bf16x2_to_fp16x2(a[mt][2]);
            a[mt][3] = bf16x2_to_fp16x2(a[mt][3]);
        }
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            b[nt][0] = bf16x2_to_fp16x2(b[nt][0]);
            b[nt][1] = bf16x2_to_fp16x2(b[nt][1]);
        }
    };

    for (int kt = 0; kt < n_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < n_k_tiles) {
            issue_load(nxt, (kt + 1) * kBK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Software-pipelined register double-buffering across ks (overlaps ldmatrix+cvt with MMA!)
        uint32_t a_reg[2][kMT][4];
        uint32_t b_reg[2][kNT][2];
        load_ab_ks(cur, 0, a_reg[0], b_reg[0]);

        constexpr int kSteps = kBK / 16;
        #pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int r_cur = s & 1;
            const int r_nxt = r_cur ^ 1;
            if (s + 1 < kSteps) {
                load_ab_ks(cur, (s + 1) * 16, a_reg[r_nxt], b_reg[r_nxt]);
            }
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    mma_m16n8k16_f16(
                        h_acc[mt][nt][0], h_acc[mt][nt][1],
                        a_reg[r_cur][mt][0], a_reg[r_cur][mt][1],
                        a_reg[r_cur][mt][2], a_reg[r_cur][mt][3],
                        b_reg[r_cur][nt][0], b_reg[r_cur][nt][1],
                        h_acc[mt][nt][0], h_acc[mt][nt][1]);
                }
            }
        }
        __syncthreads();
    }

    const bool use_sc = (softcap > 0.0f);
    const float inv_sc = use_sc ? (1.0f / softcap) : 1.0f;
    const int red_r0 = warp_m * 16 + group;
    const int red_r1 = red_r0 + 8;

    bool v_ok[kNT][2];
    #pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int col0 = n0_local + warp_n * kWarpN + nt * 8 + t_in_g * 2;
        const int col1 = col0 + 1;
        v_ok[nt][0] = (col0 < v_len) && (v0 + col0 < V);
        v_ok[nt][1] = (col1 < v_len) && (v0 + col1 < V);
    }

    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int row0_g = m0 + (warp_m * kMT + mt) * 16 + group;
        const int row1_g = row0_g + 8;

        float z0[kNT][2], z1[kNT][2];
        float wmax0 = -1.0e30f;
        float wmax1 = -1.0e30f;

        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h_acc[mt][nt][0]));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h_acc[mt][nt][1]));
            const bool ok0 = v_ok[nt][0];
            const bool ok1 = v_ok[nt][1];
            if (use_sc) {
                const float t00 = tanh_approx_f32(f01.x * inv_sc);
                const float t01 = tanh_approx_f32(f01.y * inv_sc);
                const float t10 = tanh_approx_f32(f23.x * inv_sc);
                const float t11 = tanh_approx_f32(f23.y * inv_sc);
                z0[nt][0] = ok0 ? (softcap * t00) : -1.0e30f;
                z0[nt][1] = ok1 ? (softcap * t01) : -1.0e30f;
                z1[nt][0] = ok0 ? (softcap * t10) : -1.0e30f;
                z1[nt][1] = ok1 ? (softcap * t11) : -1.0e30f;
            } else {
                z0[nt][0] = ok0 ? f01.x : -1.0e30f;
                z0[nt][1] = ok1 ? f01.y : -1.0e30f;
                z1[nt][0] = ok0 ? f23.x : -1.0e30f;
                z1[nt][1] = ok1 ? f23.y : -1.0e30f;
            }
            wmax0 = fmaxf(wmax0, fmaxf(z0[nt][0], z0[nt][1]));
            wmax1 = fmaxf(wmax1, fmaxf(z1[nt][0], z1[nt][1]));
        }

        wmax0 = warp_group_max(wmax0);
        wmax1 = warp_group_max(wmax1);
        if (t_in_g == 0) {
            sMax[red_r0 * 2 + warp_n] = wmax0;
            sMax[red_r1 * 2 + warp_n] = wmax1;
        }
        __syncthreads();

        const float tmax0 = fmaxf(sMax[red_r0 * 2 + 0], sMax[red_r0 * 2 + 1]);
        const float tmax1 = fmaxf(sMax[red_r1 * 2 + 0], sMax[red_r1 * 2 + 1]);

        float wsum0 = 0.0f;
        float wsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int col0 = n0_local + warp_n * kWarpN + nt * 8 + t_in_g * 2;
            const bool ok0 = v_ok[nt][0];
            const bool ok1 = v_ok[nt][1];
            const float e00 = (ok0 && tmax0 > -1.0e29f) ? __expf(z0[nt][0] - tmax0) : 0.0f;
            const float e01 = (ok1 && tmax0 > -1.0e29f) ? __expf(z0[nt][1] - tmax0) : 0.0f;
            const float e10 = (ok0 && tmax1 > -1.0e29f) ? __expf(z1[nt][0] - tmax1) : 0.0f;
            const float e11 = (ok1 && tmax1 > -1.0e29f) ? __expf(z1[nt][1] - tmax1) : 0.0f;
            wsum0 += e00 + e01;
            wsum1 += e10 + e11;

            float s2_00 = 1.0f, s2_01 = 1.0f, s2_10 = 1.0f, s2_11 = 1.0f;
            if (use_sc) {
                const float u00 = ok0 ? (z0[nt][0] * inv_sc) : 0.0f;
                const float u01 = ok1 ? (z0[nt][1] * inv_sc) : 0.0f;
                const float u10 = ok0 ? (z1[nt][0] * inv_sc) : 0.0f;
                const float u11 = ok1 ? (z1[nt][1] * inv_sc) : 0.0f;
                s2_00 = fmaf(-u00, u00, 1.0f);
                s2_01 = fmaf(-u01, u01, 1.0f);
                s2_10 = fmaf(-u10, u10, 1.0f);
                s2_11 = fmaf(-u11, u11, 1.0f);
            }

            if (row0_g < N && col0 < v_chunk_stride) {
                *reinterpret_cast<uint32_t*>(&w_chunk_ptr[static_cast<int64_t>(row0_g) * v_chunk_stride + col0]) =
                    pack_fp16_u32(e00 * s2_00, e01 * s2_01);
            }
            if (row1_g < N && col0 < v_chunk_stride) {
                *reinterpret_cast<uint32_t*>(&w_chunk_ptr[static_cast<int64_t>(row1_g) * v_chunk_stride + col0]) =
                    pack_fp16_u32(e10 * s2_10, e11 * s2_11);
            }
        }

        wsum0 = warp_group_sum(wsum0);
        wsum1 = warp_group_sum(wsum1);
        if (t_in_g == 0) {
            sSum[red_r0 * 2 + warp_n] = wsum0;
            sSum[red_r1 * 2 + warp_n] = wsum1;
        }
        __syncthreads();

        if (warp_n == 0 && t_in_g == 0) {
            if (row0_g < N) {
                tile_m_ptr[row0_g * num_bn_tiles + t_idx] = tmax0;
                tile_l_ptr[row0_g * num_bn_tiles + t_idx] =
                    sSum[red_r0 * 2 + 0] + sSum[red_r0 * 2 + 1];
            }
            if (row1_g < N) {
                tile_m_ptr[row1_g * num_bn_tiles + t_idx] = tmax1;
                tile_l_ptr[row1_g * num_bn_tiles + t_idx] =
                    sSum[red_r1 * 2 + 0] + sSum[red_r1 * 2 + 1];
            }
        }
        if (mt + 1 < kMT) __syncthreads();
    }
}

// Stage B: 1 CTA (256 threads) per row r in [0, N):
//   1. Reduces tile_m/tile_l -> chunk_m, acc_m, acc_l, alpha, beta + caches s_tile_sc[t]
//   2. Vectorized uint4 in-place rescale of FP16 w_chunk[r, 0..v_len-1]
//   3. Vectorized float4 zero / alpha-rescale of dh_acc[r, 0..D-1]
__global__ void sm120_lm_head_chunk_lse_reduce_and_prep_kernel(
    const float* __restrict__ tile_m_ptr,
    const float* __restrict__ tile_l_ptr,
    float* __restrict__ acc_m_ptr,
    float* __restrict__ acc_l_ptr,
    float* __restrict__ beta_ptr,
    __half* __restrict__ w_chunk_ptr,
    float* __restrict__ dh_acc_ptr,
    int N, int D, int v_len, int v_chunk_stride, int num_bn_tiles, int bn_shift, int is_first_chunk) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int tid = threadIdx.x;

    __shared__ float s_cm;
    __shared__ float s_alpha;
    __shared__ float s_tile_sc[512];

    const float* tm_row = tile_m_ptr + r * num_bn_tiles;
    const float* tl_row = tile_l_ptr + r * num_bn_tiles;

    if (tid < 32) {
        float cm = -1.0e30f;
        for (int t = tid; t < num_bn_tiles; t += 32) {
            cm = fmaxf(cm, tm_row[t]);
        }
        cm = warp_all_max(cm);

        float cl = 0.0f;
        for (int t = tid; t < num_bn_tiles; t += 32) {
            const float mt = tm_row[t];
            const float lt = tl_row[t];
            if (mt > -1.0e29f && cm > -1.0e29f) {
                cl += lt * __expf(mt - cm);
            }
        }
        cl = warp_all_sum(cl);

        if (tid == 0) {
            s_cm = cm;
            if (is_first_chunk) {
                acc_m_ptr[r] = cm;
                acc_l_ptr[r] = cl;
                s_alpha = 0.0f;
                beta_ptr[r] = 1.0f;
            } else {
                const float prev_m = acc_m_ptr[r];
                const float prev_l = acc_l_ptr[r];
                const float new_m = fmaxf(prev_m, cm);
                const float a = (new_m > -1.0e29f && prev_m > -1.0e29f) ? __expf(prev_m - new_m) : 0.0f;
                const float b = (new_m > -1.0e29f && cm > -1.0e29f) ? __expf(cm - new_m) : 0.0f;
                acc_m_ptr[r] = new_m;
                acc_l_ptr[r] = a * prev_l + b * cl;
                s_alpha = a;
                beta_ptr[r] = b;
            }
        }
    }
    __syncthreads();

    const float cm = s_cm;
    const bool use_smem_sc = (num_bn_tiles <= 512);
    if (use_smem_sc) {
        for (int t = tid; t < num_bn_tiles; t += blockDim.x) {
            const float mt = tm_row[t];
            s_tile_sc[t] = (mt > -1.0e29f && cm > -1.0e29f) ? __expf(mt - cm) : 0.0f;
        }
        __syncthreads();
    }

    __half* w_row = w_chunk_ptr + static_cast<int64_t>(r) * v_chunk_stride;
    const int n_vec8 = v_len >> 3;
    const int vec_shift = bn_shift - 3;
    uint4* w_vec = reinterpret_cast<uint4*>(w_row);
    for (int v8 = tid; v8 < n_vec8; v8 += blockDim.x) {
        const int t = v8 >> vec_shift;
        const float sc = use_smem_sc
            ? s_tile_sc[t]
            : ((tm_row[t] > -1.0e29f && cm > -1.0e29f) ? __expf(tm_row[t] - cm) : 0.0f);
        uint4 pack = w_vec[v8];
        __half2* h2 = reinterpret_cast<__half2*>(&pack);
        const __half2 sc2 = __float2half2_rn(sc);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            h2[j] = __hmul2(h2[j], sc2);
        }
        w_vec[v8] = pack;
    }
    const int tail_start = n_vec8 << 3;
    for (int col = tail_start + tid; col < v_len; col += blockDim.x) {
        const int t = col >> bn_shift;
        const float sc = use_smem_sc
            ? s_tile_sc[t]
            : ((tm_row[t] > -1.0e29f && cm > -1.0e29f) ? __expf(tm_row[t] - cm) : 0.0f);
        w_row[col] = __float2half_rn(__half2float(w_row[col]) * sc);
    }

    float* dh_row = dh_acc_ptr + static_cast<int64_t>(r) * D;
    const int d_vec4 = D >> 2;
    if (is_first_chunk) {
        float4* dh4 = reinterpret_cast<float4*>(dh_row);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int d4 = tid; d4 < d_vec4; d4 += blockDim.x) dh4[d4] = z4;
        for (int d = (d_vec4 << 2) + tid; d < D; d += blockDim.x) dh_row[d] = 0.0f;
    } else {
        const float a = s_alpha;
        float4* dh4 = reinterpret_cast<float4*>(dh_row);
        for (int d4 = tid; d4 < d_vec4; d4 += blockDim.x) {
            float4 v = dh4[d4];
            v.x *= a; v.y *= a; v.z *= a; v.w *= a;
            dh4[d4] = v;
        }
        for (int d = (d_vec4 << 2) + tid; d < D; d += blockDim.x) dh_row[d] *= a;
    }
}

// Stage C: Templated Wide-M 502-TFLOPS FP16-accum GEMM + Split-K (dh_acc += beta * (w_chunk @ W))
// Zero conversion on A (already FP16 in L2!), pure FP16 MMA accum (~80 regs, 2-3 CTAs/SM!), L2 W_c!
template <int kBM, int kBD, int kBK, int kWarpsM, int kWarpsD>
__global__ void sm120_lm_head_chunk_bwd_dh_kernel(
    const __half* __restrict__ w_chunk_ptr,         // [N, V_CHUNK] FP16 (pre-rescaled!)
    const __nv_bfloat16* __restrict__ w_ptr,        // [V, D] BF16
    const float* __restrict__ beta_ptr,             // [N]
    float* __restrict__ dh_acc_ptr,                 // [N, D] fp32 (pre-scaled by alpha)
    int N, int D, int V,
    int v0, int v_len, int v_chunk_stride, int num_k_tiles,
    int split_k_c) {
    constexpr int kWarps = kWarpsM * kWarpsD;
    constexpr int kThreads = kWarps * 32;
    constexpr int kWarpM = kBM / kWarpsM;
    constexpr int kWarpD = kBD / kWarpsD;
    constexpr int kMT = kWarpM / 16;
    constexpr int kNT = kWarpD / 8;
    constexpr int kAVecPerRow = kBK / 8;
    constexpr int kWVecPerRow = kBD / 8;
    constexpr int kAVecs = kBM * kAVecPerRow;
    constexpr int kWVecs = kBK * kWVecPerRow;
    static_assert(kAVecs % kThreads == 0, "kAVecs must divide kThreads");
    static_assert(kWVecs % kThreads == 0, "kWVecs must divide kThreads");
    static_assert(kBD == 64 || kBD == 128, "kBD must be 64 or 128");

    const int m0 = blockIdx.x * kBM;
    const int d0 = blockIdx.y * kBD;
    const int split_id = blockIdx.z;
    if (m0 >= N || d0 >= D) return;

    const int tiles_per_split = (num_k_tiles + split_k_c - 1) / split_k_c;
    const int t_start = split_id * tiles_per_split;
    int t_end = t_start + tiles_per_split;
    if (t_end > num_k_tiles) t_end = num_k_tiles;
    if (t_start >= t_end) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t_in_g = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_d = warp_id & 1;

    extern __shared__ uint8_t smem_raw[];
    __half* sA0 = reinterpret_cast<__half*>(smem_raw);
    __half* sA1 = sA0 + kBM * kBK;
    __nv_bfloat16* sW0 = reinterpret_cast<__nv_bfloat16*>(sA1 + kBM * kBK);
    __nv_bfloat16* sW1 = sW0 + kBK * kBD;
    __half* sA[2] = {sA0, sA1};
    __nv_bfloat16* sW[2] = {sW0, sW1};

    uint32_t h_acc[kMT][kNT][2];
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            h_acc[mt][nt][0] = 0u;
            h_acc[mt][nt][1] = 0u;
        }
    }

    const bool d_aligned8 = ((D & 7) == 0);
    auto issue_load = [&](int buf, int t_idx) {
        const int v_loc0 = t_idx * kBK;
        #pragma unroll
        for (int i = 0; i < (kAVecs / kThreads); ++i) {
            const int idx = tid + i * kThreads;
            const int r = idx / kAVecPerRow;
            const int c8 = (idx % kAVecPerRow) * 8;
            const int sw_c = swizzle_col_stride<kBK>(r, c8);
            const bool a_ok = (m0 + r < N) && (v_loc0 + c8 < v_chunk_stride);
            cp_async_cg_16_pred(
                &sA[buf][r * kBK + sw_c],
                &w_chunk_ptr[static_cast<int64_t>(m0 + r) * v_chunk_stride + v_loc0 + c8],
                a_ok);
        }
        #pragma unroll
        for (int i = 0; i < (kWVecs / kThreads); ++i) {
            const int idx = tid + i * kThreads;
            const int r = idx / kWVecPerRow;
            const int c8 = (idx % kWVecPerRow) * 8;
            const int sw_c = swizzle_col_bf16(r, c8);
            const int v_glob = v0 + v_loc0 + r;
            const bool w_ok = (v_loc0 + r < v_len) && (v_glob < V) && (d0 + c8 < D);
            if (d_aligned8 || d0 + c8 + 8 <= D) {
                cp_async_cg_16_pred(
                    &sW[buf][r * kBD + sw_c],
                    &w_ptr[static_cast<int64_t>(v_glob) * D + d0 + c8],
                    w_ok);
            } else {
                __nv_bfloat16 tw[8] = {};
                if (w_ok) {
                    for (int e = 0; e < 8 && d0 + c8 + e < D; ++e) {
                        tw[e] = w_ptr[static_cast<int64_t>(v_glob) * D + d0 + c8 + e];
                    }
                }
                *reinterpret_cast<uint4*>(&sW[buf][r * kBD + sw_c]) =
                    *reinterpret_cast<const uint4*>(tw);
            }
        }
        cp_async_commit();
    };

    const int n_t = t_end - t_start;
    issue_load(0, t_start);

    const int ld_a_col8 = (lane >> 4) << 3;
    const int ld_wt_row = lane & 15;

    auto load_ab_c_ks = [&](int buf, int ks, uint32_t a[kMT][4], uint32_t b[kNT][2]) {
        const int wr = ks + ld_wt_row;
        #pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int ar = (warp_m * kMT + mt) * 16 + (lane & 15);
            ldmatrix_x4(
                a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                &sA[buf][ar * kBK + swizzle_col_stride<kBK>(ar, ks + ld_a_col8)]);
        }
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int d_c8 = warp_d * kWarpD + nt * 8;
            ldmatrix_x2_trans(
                b[nt][0], b[nt][1],
                &sW[buf][wr * kBD + swizzle_col_bf16(wr, d_c8)]);
        }
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            b[nt][0] = bf16x2_to_fp16x2(b[nt][0]);
            b[nt][1] = bf16x2_to_fp16x2(b[nt][1]);
        }
    };

    for (int it = 0; it < n_t; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (it + 1 < n_t) {
            issue_load(nxt, t_start + it + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t a_reg[2][kMT][4];
        uint32_t b_reg[2][kNT][2];
        load_ab_c_ks(cur, 0, a_reg[0], b_reg[0]);

        constexpr int kSteps = kBK / 16;
        #pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int r_cur = s & 1;
            const int r_nxt = r_cur ^ 1;
            if (s + 1 < kSteps) {
                load_ab_c_ks(cur, (s + 1) * 16, a_reg[r_nxt], b_reg[r_nxt]);
            }
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    mma_m16n8k16_f16(
                        h_acc[mt][nt][0], h_acc[mt][nt][1],
                        a_reg[r_cur][mt][0], a_reg[r_cur][mt][1],
                        a_reg[r_cur][mt][2], a_reg[r_cur][mt][3],
                        b_reg[r_cur][nt][0], b_reg[r_cur][nt][1],
                        h_acc[mt][nt][0], h_acc[mt][nt][1]);
                }
            }
        }
        __syncthreads();
    }

    const bool use_atomic = (split_k_c > 1);
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int row0_g = m0 + (warp_m * kMT + mt) * 16 + group;
        const int row1_g = row0_g + 8;
        if (row0_g < N) {
            const float b0_f = beta_ptr[row0_g];
            float* dst0 = dh_acc_ptr + static_cast<int64_t>(row0_g) * D;
            #pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h_acc[mt][nt][0]));
                const int dc = d0 + warp_d * kWarpD + nt * 8 + t_in_g * 2;
                if (use_atomic) {
                    if (dc < D) atomicAdd(&dst0[dc], b0_f * f01.x);
                    if (dc + 1 < D) atomicAdd(&dst0[dc + 1], b0_f * f01.y);
                } else {
                    if (dc < D) dst0[dc] += b0_f * f01.x;
                    if (dc + 1 < D) dst0[dc + 1] += b0_f * f01.y;
                }
            }
        }
        if (row1_g < N) {
            const float b1_f = beta_ptr[row1_g];
            float* dst1 = dh_acc_ptr + static_cast<int64_t>(row1_g) * D;
            #pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h_acc[mt][nt][1]));
                const int dc = d0 + warp_d * kWarpD + nt * 8 + t_in_g * 2;
                if (use_atomic) {
                    if (dc < D) atomicAdd(&dst1[dc], b1_f * f23.x);
                    if (dc + 1 < D) atomicAdd(&dst1[dc + 1], b1_f * f23.y);
                } else {
                    if (dc < D) dst1[dc] += b1_f * f23.x;
                    if (dc + 1 < D) dst1[dc + 1] += b1_f * f23.y;
                }
            }
        }
    }
}

__global__ void sm120_lm_head_topk_ce_epilogue_kernel(
    const __nv_bfloat16* __restrict__ h_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const void* __restrict__ tids_ptr,
    const float* __restrict__ tprobs_ptr,
    const float* __restrict__ row_w_ptr,
    const float* __restrict__ acc_m_ptr,
    const float* __restrict__ acc_l_ptr,
    const float* __restrict__ dh_acc_ptr,
    float* __restrict__ tok_ce_ptr,
    __nv_bfloat16* __restrict__ d_hidden_ptr,
    int N, int D, int V, int K,
    float softcap, int tids_is_i64) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float rw = row_w_ptr[r];
    if (rw == 0.0f) {
        if (tid == 0) tok_ce_ptr[r] = 0.0f;
        __nv_bfloat16* dst = d_hidden_ptr + static_cast<int64_t>(r) * D;
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int d = tid; d < D; d += blockDim.x) dst[d] = z;
        return;
    }

    const float am = acc_m_ptr[r];
    const float al = acc_l_ptr[r];
    const float lse = (al > 0.0f) ? (am + __logf(al)) : 0.0f;
    const float inv_l = (al > 0.0f) ? (1.0f / al) : 0.0f;
    const bool use_sc = (softcap > 0.0f);
    const float inv_sc = use_sc ? (1.0f / softcap) : 1.0f;

    const __nv_bfloat16* h_row = h_ptr + static_cast<int64_t>(r) * D;
    const float* tp_row = tprobs_ptr + static_cast<int64_t>(r) * K;

    // Fast vectorized path: K <= 64, D <= 4096, D % 8 == 0 -> ONLY 2 __syncthreads() total!
    if (K <= 64 && D <= 4096 && ((D & 7) == 0)) {
        __shared__ int64_t s_ids[64];
        __shared__ float s_tp[64];
        __shared__ float s_spike_w[64];
        __shared__ float s_wdot[64][8];
        __shared__ float s_bulk_scale;

        if (tid < K) {
            int64_t id_j = tids_is_i64
                ? reinterpret_cast<const int64_t*>(tids_ptr)[static_cast<int64_t>(r) * K + tid]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(tids_ptr)[static_cast<int64_t>(r) * K + tid]);
            s_ids[tid] = (id_j >= 0 && id_j < V) ? id_j : -1;
            s_tp[tid] = tp_row[tid];
        }

        const int d_vecs = D >> 3;  // <= 512 -> at most 2 uint4 per thread (256 threads)
        const uint4* h_v = reinterpret_cast<const uint4*>(h_row);
        float hr[2][8];
        const bool has0 = (tid < d_vecs);
        const bool has1 = (tid + 256 < d_vecs);
        if (has0) {
            const uint4 vh = h_v[tid];
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bh[q]);
                hr[0][2 * q] = f.x;
                hr[0][2 * q + 1] = f.y;
            }
        }
        if (has1) {
            const uint4 vh = h_v[tid + 256];
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&vh);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(bh[q]);
                hr[1][2 * q] = f.x;
                hr[1][2 * q + 1] = f.y;
            }
        }
        __syncthreads();

        for (int j = 0; j < K; ++j) {
            const int64_t id_j = s_ids[j];
            float dot = 0.0f;
            if (id_j >= 0) {
                const uint4* w_v = reinterpret_cast<const uint4*>(w_ptr + id_j * D);
                if (has0) {
                    const uint4 vw = w_v[tid];
                    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __bfloat1622float2(bw[q]);
                        dot = fmaf(hr[0][2 * q], f.x, dot);
                        dot = fmaf(hr[0][2 * q + 1], f.y, dot);
                    }
                }
                if (has1) {
                    const uint4 vw = w_v[tid + 256];
                    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __bfloat1622float2(bw[q]);
                        dot = fmaf(hr[1][2 * q], f.x, dot);
                        dot = fmaf(hr[1][2 * q + 1], f.y, dot);
                    }
                }
            }
            dot = warp_all_sum(dot);
            if (lane == 0) s_wdot[j][warp_id] = dot;
        }
        __syncthreads();

        if (tid == 0) {
            float ce_acc = 0.0f;
            float tmass_acc = 0.0f;
            for (int j = 0; j < K; ++j) {
                float u_j = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) u_j += s_wdot[j][w];
                const float tp = s_tp[j];
                const int64_t id_j = s_ids[j];
                float z_j = u_j;
                float sech2_j = 1.0f;
                if (use_sc) {
                    const float tj = tanhf(u_j * inv_sc);
                    z_j = softcap * tj;
                    sech2_j = fmaf(-tj, tj, 1.0f);
                }
                s_spike_w[j] = (id_j >= 0) ? (rw * tp * sech2_j) : 0.0f;
                tmass_acc += tp;
                if (id_j >= 0) ce_acc += tp * (lse - z_j);
            }
            tok_ce_ptr[r] = rw * ce_acc;
            s_bulk_scale = rw * tmass_acc * inv_l;
        }
        __syncthreads();

        const float bulk_scale = s_bulk_scale;
        const float4* dh_bulk4 = reinterpret_cast<const float4*>(dh_acc_ptr + static_cast<int64_t>(r) * D);
        uint4* dst_v = reinterpret_cast<uint4*>(d_hidden_ptr + static_cast<int64_t>(r) * D);

        auto finish_vec = [&](int vi) {
            const float4 b0 = dh_bulk4[2 * vi];
            const float4 b1 = dh_bulk4[2 * vi + 1];
            float g[8] = {
                bulk_scale * b0.x, bulk_scale * b0.y, bulk_scale * b0.z, bulk_scale * b0.w,
                bulk_scale * b1.x, bulk_scale * b1.y, bulk_scale * b1.z, bulk_scale * b1.w
            };
            for (int j = 0; j < K; ++j) {
                const int64_t id_j = s_ids[j];
                if (id_j >= 0) {
                    const float sw = s_spike_w[j];
                    const uint4 vw = reinterpret_cast<const uint4*>(w_ptr + id_j * D)[vi];
                    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __bfloat1622float2(bw[q]);
                        g[2 * q] = fmaf(-sw, f.x, g[2 * q]);
                        g[2 * q + 1] = fmaf(-sw, f.y, g[2 * q + 1]);
                    }
                }
            }
            uint4 out_v;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                ob[q] = __floats2bfloat162_rn(g[2 * q], g[2 * q + 1]);
            }
            dst_v[vi] = out_v;
        };

        if (has0) finish_vec(tid);
        if (has1) finish_vec(tid + 256);
        return;
    }

    __shared__ int64_t s_ids[128];
    __shared__ float s_spike_w[128];
    __shared__ float s_wdot[8];
    __shared__ float s_ce_acc;
    __shared__ float s_tmass_acc;

    if (tid == 0) {
        s_ce_acc = 0.0f;
        s_tmass_acc = 0.0f;
    }
    __syncthreads();

    if (K <= 128) {
        for (int j = 0; j < K; ++j) {
            int64_t id_j = tids_is_i64
                ? reinterpret_cast<const int64_t*>(tids_ptr)[static_cast<int64_t>(r) * K + j]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(tids_ptr)[static_cast<int64_t>(r) * K + j]);
            const bool valid_id = (id_j >= 0 && id_j < V);
            float dot = 0.0f;
            if (valid_id) {
                const __nv_bfloat16* w_row = w_ptr + id_j * D;
                for (int d = tid; d < D; d += blockDim.x) {
                    dot += __bfloat162float(h_row[d]) * __bfloat162float(w_row[d]);
                }
            }
            dot = warp_all_sum(dot);
            if (lane == 0) s_wdot[warp_id] = dot;
            __syncthreads();
            if (tid == 0) {
                float u_j = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) u_j += s_wdot[w];
                const float tp = tp_row[j];
                float z_j = u_j;
                float sech2_j = 1.0f;
                if (use_sc) {
                    const float tj = tanhf(u_j * inv_sc);
                    z_j = softcap * tj;
                    sech2_j = 1.0f - tj * tj;
                }
                s_ids[j] = valid_id ? id_j : -1;
                s_spike_w[j] = valid_id ? (tp * sech2_j) : 0.0f;
                s_tmass_acc += tp;
                if (valid_id) s_ce_acc += tp * (lse - z_j);
            }
            __syncthreads();
        }
        if (tid == 0) tok_ce_ptr[r] = rw * s_ce_acc;
        const float bulk_scale = rw * s_tmass_acc * inv_l;
        const float* dh_bulk = dh_acc_ptr + static_cast<int64_t>(r) * D;
        __nv_bfloat16* dst = d_hidden_ptr + static_cast<int64_t>(r) * D;
        for (int d = tid; d < D; d += blockDim.x) {
            float g = bulk_scale * dh_bulk[d];
            float spike = 0.0f;
            for (int j = 0; j < K; ++j) {
                const int64_t id_j = s_ids[j];
                if (id_j >= 0) spike += s_spike_w[j] * __bfloat162float(w_ptr[id_j * D + d]);
            }
            dst[d] = __float2bfloat16_rn(g - rw * spike);
        }
        return;
    }

    float* dh_mut = const_cast<float*>(dh_acc_ptr) + static_cast<int64_t>(r) * D;
    if (tid == 0) {
        float tm = 0.0f;
        for (int j = 0; j < K; ++j) tm += tp_row[j];
        s_tmass_acc = tm;
    }
    __syncthreads();
    const float bulk_scale = rw * s_tmass_acc * inv_l;
    for (int d = tid; d < D; d += blockDim.x) dh_mut[d] *= bulk_scale;
    __syncthreads();

    for (int j0 = 0; j0 < K; j0 += 128) {
        const int j_cnt = ((K - j0) < 128) ? (K - j0) : 128;
        for (int jj = 0; jj < j_cnt; ++jj) {
            const int j = j0 + jj;
            int64_t id_j = tids_is_i64
                ? reinterpret_cast<const int64_t*>(tids_ptr)[static_cast<int64_t>(r) * K + j]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(tids_ptr)[static_cast<int64_t>(r) * K + j]);
            const bool valid_id = (id_j >= 0 && id_j < V);
            float dot = 0.0f;
            if (valid_id) {
                const __nv_bfloat16* w_row = w_ptr + id_j * D;
                for (int d = tid; d < D; d += blockDim.x)
                    dot += __bfloat162float(h_row[d]) * __bfloat162float(w_row[d]);
            }
            dot = warp_all_sum(dot);
            if (lane == 0) s_wdot[warp_id] = dot;
            __syncthreads();
            if (tid == 0) {
                float u_j = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) u_j += s_wdot[w];
                const float tp = tp_row[j];
                float z_j = u_j;
                float sech2_j = 1.0f;
                if (use_sc) {
                    const float tj = tanhf(u_j * inv_sc);
                    z_j = softcap * tj;
                    sech2_j = 1.0f - tj * tj;
                }
                s_ids[jj] = valid_id ? id_j : -1;
                s_spike_w[jj] = valid_id ? (rw * tp * sech2_j) : 0.0f;
                if (valid_id) s_ce_acc += tp * (lse - z_j);
            }
            __syncthreads();
        }
        for (int d = tid; d < D; d += blockDim.x) {
            float sp = 0.0f;
            for (int jj = 0; jj < j_cnt; ++jj) {
                const int64_t id_j = s_ids[jj];
                if (id_j >= 0) sp += s_spike_w[jj] * __bfloat162float(w_ptr[id_j * D + d]);
            }
            dh_mut[d] -= sp;
        }
        __syncthreads();
    }
    if (tid == 0) tok_ce_ptr[r] = rw * s_ce_acc;
    __nv_bfloat16* dst = d_hidden_ptr + static_cast<int64_t>(r) * D;
    for (int d = tid; d < D; d += blockDim.x) dst[d] = __float2bfloat16_rn(dh_mut[d]);
}

// ============================================================================
// 4. SINGLE-LAUNCH FUSED SM120 ADAMW + GLOBAL GRAD-NORM CLIP (MG_OP_OPT_ADAMW = 119)
//    - Vectorized 128-bit uint4/float4 HBM streaming (peak ~1.6 TB/s on RTX 5090!)
//    - Zero CPU-GPU synchronization (clip scale computed on-device from 4B scalar)
//    - Supports BOTH flat contiguous 256B-aligned buffers AND arbitrary multi-tensor
//      pointer tables, with exact FP32 moments (moments_bf16=0) or BF16 moments (=1).
// ============================================================================

constexpr int kAdamBlockElems = 4096;

__device__ __forceinline__ float adamw_compute_clip_scale(
    const float* grad_norm_sq_ptr,
    float max_grad_norm) {
    if (grad_norm_sq_ptr == nullptr || max_grad_norm <= 0.0f) {
        return 1.0f;
    }
    const float norm = sqrtf(*grad_norm_sq_ptr);
    const float coef = max_grad_norm / (norm + 1.0e-6f);
    return (coef < 1.0f) ? coef : 1.0f;
}

__device__ __forceinline__ void adamw_update_scalar(
    float& p,
    float g,
    float& m,
    float& v,
    float clip_scale,
    float decay_factor,
    float beta1,
    float one_minus_b1,
    float beta2,
    float one_minus_b2,
    float eps,
    float step_size,
    float bc2_inv) {
    g *= clip_scale;
    p *= decay_factor;
    m = fmaf(beta1, m, one_minus_b1 * g);
    v = fmaf(beta2, v, one_minus_b2 * g * g);
    const float denom = sqrtf(v * bc2_inv) + eps;
    p -= step_size * (m / denom);
}

__global__ void sm120_grad_norm_sq_flat_bf16_kernel(
    const __nv_bfloat16* __restrict__ grad_ptr,
    float* __restrict__ grad_norm_sq_ptr,
    int64_t total_numel) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t n_vec8 = total_numel >> 3;
    const uint4* g_vec = reinterpret_cast<const uint4*>(grad_ptr);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    float acc = 0.0f;
    for (; idx < n_vec8; idx += stride) {
        const uint4 vg = g_vec[idx];
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(bg[q]);
            acc = fmaf(f.x, f.x, acc);
            acc = fmaf(f.y, f.y, acc);
        }
    }

    if (blockIdx.x == 0) {
        const int64_t tail_start = n_vec8 << 3;
        for (int64_t i = tail_start + tid; i < total_numel; i += blockDim.x) {
            const float f = __bfloat162float(grad_ptr[i]);
            acc = fmaf(f, f, acc);
        }
    }

    acc = warp_all_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float bsum = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        bsum = warp_all_sum(bsum);
        if (lane == 0) atomicAdd(grad_norm_sq_ptr, bsum);
    }
}

__global__ void sm120_grad_norm_sq_multi_bf16_kernel(
    const uint64_t* __restrict__ grad_ptrs,
    const int64_t* __restrict__ numel_per_tensor,
    const int32_t* __restrict__ block_to_tensor,
    const int64_t* __restrict__ block_offsets,
    const uint8_t* __restrict__ param_is_fp32,
    float* __restrict__ grad_norm_sq_ptr,
    int32_t num_blocks) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float acc = 0.0f;
    for (int blk = blockIdx.x; blk < num_blocks; blk += gridDim.x) {
        const int t = block_to_tensor[blk];
        const uint64_t g_addr = grad_ptrs[t];
        if (g_addr == 0) continue;
        const int64_t total_n = numel_per_tensor[t];
        const int64_t off = block_offsets[blk];
        const int64_t rem = total_n - off;
        const int64_t cnt = (rem < kAdamBlockElems) ? rem : kAdamBlockElems;
        if (cnt <= 0) continue;

        const bool is_f32 = (param_is_fp32 != nullptr) && (param_is_fp32[t] != 0);
        if (!is_f32) {
            const __nv_bfloat16* g_base = reinterpret_cast<const __nv_bfloat16*>(g_addr) + off;
            const int64_t n_vec8 = cnt >> 3;
            const uint4* g_vec = reinterpret_cast<const uint4*>(g_base);
            for (int64_t v = tid; v < n_vec8; v += blockDim.x) {
                const uint4 vg = g_vec[v];
                const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f = __bfloat1622float2(bg[q]);
                    acc = fmaf(f.x, f.x, acc);
                    acc = fmaf(f.y, f.y, acc);
                }
            }
            const int64_t tail = n_vec8 << 3;
            for (int64_t i = tail + tid; i < cnt; i += blockDim.x) {
                const float f = __bfloat162float(g_base[i]);
                acc = fmaf(f, f, acc);
            }
        } else {
            const float* g_base = reinterpret_cast<const float*>(g_addr) + off;
            const int64_t n_vec4 = cnt >> 2;
            const float4* g_vec = reinterpret_cast<const float4*>(g_base);
            for (int64_t v = tid; v < n_vec4; v += blockDim.x) {
                const float4 f = g_vec[v];
                acc = fmaf(f.x, f.x, acc);
                acc = fmaf(f.y, f.y, acc);
                acc = fmaf(f.z, f.z, acc);
                acc = fmaf(f.w, f.w, acc);
            }
            const int64_t tail = n_vec4 << 2;
            for (int64_t i = tail + tid; i < cnt; i += blockDim.x) {
                const float f = g_base[i];
                acc = fmaf(f, f, acc);
            }
        }
    }

    acc = warp_all_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float bsum = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        bsum = warp_all_sum(bsum);
        if (lane == 0) atomicAdd(grad_norm_sq_ptr, bsum);
    }
}

template <bool kMomentsBf16, bool kZeroGrad>
__global__ void sm120_fused_adamw_flat_bf16_kernel(
    __nv_bfloat16* __restrict__ param_ptr,
    __nv_bfloat16* __restrict__ grad_ptr,
    void* __restrict__ m_ptr,
    void* __restrict__ v_ptr,
    const float* __restrict__ grad_norm_sq_ptr,
    float max_grad_norm,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    int64_t total_numel) {
    const float clip_scale = adamw_compute_clip_scale(grad_norm_sq_ptr, max_grad_norm);
    const float decay_factor = 1.0f - lr * weight_decay;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;

    const int64_t n_vec8 = total_numel >> 3;
    uint4* p_vec = reinterpret_cast<uint4*>(param_ptr);
    uint4* g_vec = reinterpret_cast<uint4*>(grad_ptr);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if constexpr (!kMomentsBf16) {
        float4* m_vec = reinterpret_cast<float4*>(m_ptr);
        float4* v_vec = reinterpret_cast<float4*>(v_ptr);
        for (; idx < n_vec8; idx += stride) {
            uint4 vp = p_vec[idx];
            const uint4 vg = g_vec[idx];
            float4 vm0 = m_vec[2 * idx];
            float4 vm1 = m_vec[2 * idx + 1];
            float4 vv0 = v_vec[2 * idx];
            float4 vv1 = v_vec[2 * idx + 1];

            __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&vp);
            const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
            float* mf0 = reinterpret_cast<float*>(&vm0);
            float* mf1 = reinterpret_cast<float*>(&vm1);
            float* vf0 = reinterpret_cast<float*>(&vv0);
            float* vf1 = reinterpret_cast<float*>(&vv1);

            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                float2 fp = __bfloat1622float2(bp[q]);
                const float2 fg = __bfloat1622float2(bg[q]);
                adamw_update_scalar(fp.x, fg.x, mf0[2 * q], vf0[2 * q], clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                adamw_update_scalar(fp.y, fg.y, mf0[2 * q + 1], vf0[2 * q + 1], clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                bp[q] = __floats2bfloat162_rn(fp.x, fp.y);
            }
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                float2 fp = __bfloat1622float2(bp[2 + q]);
                const float2 fg = __bfloat1622float2(bg[2 + q]);
                adamw_update_scalar(fp.x, fg.x, mf1[2 * q], vf1[2 * q], clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                adamw_update_scalar(fp.y, fg.y, mf1[2 * q + 1], vf1[2 * q + 1], clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                bp[2 + q] = __floats2bfloat162_rn(fp.x, fp.y);
            }

            p_vec[idx] = vp;
            m_vec[2 * idx] = vm0;
            m_vec[2 * idx + 1] = vm1;
            v_vec[2 * idx] = vv0;
            v_vec[2 * idx + 1] = vv1;
            if constexpr (kZeroGrad) {
                g_vec[idx] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (blockIdx.x == 0) {
            float* m_f = reinterpret_cast<float*>(m_ptr);
            float* v_f = reinterpret_cast<float*>(v_ptr);
            const int64_t tail = n_vec8 << 3;
            for (int64_t i = tail + threadIdx.x; i < total_numel; i += blockDim.x) {
                float p = __bfloat162float(param_ptr[i]);
                const float g = __bfloat162float(grad_ptr[i]);
                float m = m_f[i];
                float v = v_f[i];
                adamw_update_scalar(p, g, m, v, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                param_ptr[i] = __float2bfloat16_rn(p);
                m_f[i] = m;
                v_f[i] = v;
                if constexpr (kZeroGrad) grad_ptr[i] = __float2bfloat16_rn(0.0f);
            }
        }
    } else {
        uint4* m_vec = reinterpret_cast<uint4*>(m_ptr);
        uint4* v_vec = reinterpret_cast<uint4*>(v_ptr);
        for (; idx < n_vec8; idx += stride) {
            uint4 vp = p_vec[idx];
            const uint4 vg = g_vec[idx];
            uint4 vm = m_vec[idx];
            uint4 vv = v_vec[idx];

            __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&vp);
            const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
            __nv_bfloat162* bm = reinterpret_cast<__nv_bfloat162*>(&vm);
            __nv_bfloat162* bv = reinterpret_cast<__nv_bfloat162*>(&vv);

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 fp = __bfloat1622float2(bp[q]);
                const float2 fg = __bfloat1622float2(bg[q]);
                float2 fm = __bfloat1622float2(bm[q]);
                float2 fv = __bfloat1622float2(bv[q]);
                adamw_update_scalar(fp.x, fg.x, fm.x, fv.x, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                adamw_update_scalar(fp.y, fg.y, fm.y, fv.y, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                bp[q] = __floats2bfloat162_rn(fp.x, fp.y);
                bm[q] = __floats2bfloat162_rn(fm.x, fm.y);
                bv[q] = __floats2bfloat162_rn(fv.x, fv.y);
            }

            p_vec[idx] = vp;
            m_vec[idx] = vm;
            v_vec[idx] = vv;
            if constexpr (kZeroGrad) {
                g_vec[idx] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (blockIdx.x == 0) {
            __nv_bfloat16* m_b = reinterpret_cast<__nv_bfloat16*>(m_ptr);
            __nv_bfloat16* v_b = reinterpret_cast<__nv_bfloat16*>(v_ptr);
            const int64_t tail = n_vec8 << 3;
            for (int64_t i = tail + threadIdx.x; i < total_numel; i += blockDim.x) {
                float p = __bfloat162float(param_ptr[i]);
                const float g = __bfloat162float(grad_ptr[i]);
                float m = __bfloat162float(m_b[i]);
                float v = __bfloat162float(v_b[i]);
                adamw_update_scalar(p, g, m, v, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                param_ptr[i] = __float2bfloat16_rn(p);
                m_b[i] = __float2bfloat16_rn(m);
                v_b[i] = __float2bfloat16_rn(v);
                if constexpr (kZeroGrad) grad_ptr[i] = __float2bfloat16_rn(0.0f);
            }
        }
    }
}

template <bool kMomentsBf16, bool kZeroGrad>
__global__ void sm120_fused_adamw_multi_bf16_kernel(
    const uint64_t* __restrict__ param_ptrs,
    const uint64_t* __restrict__ grad_ptrs,
    const uint64_t* __restrict__ m_ptrs,
    const uint64_t* __restrict__ v_ptrs,
    const int64_t* __restrict__ numel_per_tensor,
    const int32_t* __restrict__ block_to_tensor,
    const int64_t* __restrict__ block_offsets,
    const uint8_t* __restrict__ param_is_fp32,
    const float* __restrict__ grad_norm_sq_ptr,
    float max_grad_norm,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    int32_t num_blocks) {
    const float clip_scale = adamw_compute_clip_scale(grad_norm_sq_ptr, max_grad_norm);
    const float decay_factor = 1.0f - lr * weight_decay;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const int tid = threadIdx.x;

    for (int blk = blockIdx.x; blk < num_blocks; blk += gridDim.x) {
        const int t = block_to_tensor[blk];
        const uint64_t g_addr = grad_ptrs[t];
        if (g_addr == 0) continue;
        const int64_t total_n = numel_per_tensor[t];
        const int64_t off = block_offsets[blk];
        const int64_t rem = total_n - off;
        const int64_t cnt = (rem < kAdamBlockElems) ? rem : kAdamBlockElems;
        if (cnt <= 0) continue;

        const bool is_f32 = (param_is_fp32 != nullptr) && (param_is_fp32[t] != 0);
        if (!is_f32) {
            __nv_bfloat16* p_base = reinterpret_cast<__nv_bfloat16*>(param_ptrs[t]) + off;
            __nv_bfloat16* g_base = reinterpret_cast<__nv_bfloat16*>(g_addr) + off;
            const int64_t n_vec8 = cnt >> 3;
            uint4* p_vec = reinterpret_cast<uint4*>(p_base);
            uint4* g_vec = reinterpret_cast<uint4*>(g_base);

            if constexpr (!kMomentsBf16) {
                float* m_base = reinterpret_cast<float*>(m_ptrs[t]) + off;
                float* v_base = reinterpret_cast<float*>(v_ptrs[t]) + off;
                float4* m_vec = reinterpret_cast<float4*>(m_base);
                float4* v_vec = reinterpret_cast<float4*>(v_base);

                for (int64_t idx = tid; idx < n_vec8; idx += blockDim.x) {
                    uint4 vp = p_vec[idx];
                    const uint4 vg = g_vec[idx];
                    float4 vm0 = m_vec[2 * idx];
                    float4 vm1 = m_vec[2 * idx + 1];
                    float4 vv0 = v_vec[2 * idx];
                    float4 vv1 = v_vec[2 * idx + 1];

                    __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&vp);
                    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
                    float* mf0 = reinterpret_cast<float*>(&vm0);
                    float* mf1 = reinterpret_cast<float*>(&vm1);
                    float* vf0 = reinterpret_cast<float*>(&vv0);
                    float* vf1 = reinterpret_cast<float*>(&vv1);

                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        float2 fp = __bfloat1622float2(bp[q]);
                        const float2 fg = __bfloat1622float2(bg[q]);
                        adamw_update_scalar(fp.x, fg.x, mf0[2 * q], vf0[2 * q], clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                        adamw_update_scalar(fp.y, fg.y, mf0[2 * q + 1], vf0[2 * q + 1], clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                        bp[q] = __floats2bfloat162_rn(fp.x, fp.y);
                    }
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        float2 fp = __bfloat1622float2(bp[2 + q]);
                        const float2 fg = __bfloat1622float2(bg[2 + q]);
                        adamw_update_scalar(fp.x, fg.x, mf1[2 * q], vf1[2 * q], clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                        adamw_update_scalar(fp.y, fg.y, mf1[2 * q + 1], vf1[2 * q + 1], clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                        bp[2 + q] = __floats2bfloat162_rn(fp.x, fp.y);
                    }

                    p_vec[idx] = vp;
                    m_vec[2 * idx] = vm0;
                    m_vec[2 * idx + 1] = vm1;
                    v_vec[2 * idx] = vv0;
                    v_vec[2 * idx + 1] = vv1;
                    if constexpr (kZeroGrad) g_vec[idx] = make_uint4(0u, 0u, 0u, 0u);
                }
                const int64_t tail = n_vec8 << 3;
                for (int64_t i = tail + tid; i < cnt; i += blockDim.x) {
                    float p = __bfloat162float(p_base[i]);
                    const float g = __bfloat162float(g_base[i]);
                    float m = m_base[i];
                    float v = v_base[i];
                    adamw_update_scalar(p, g, m, v, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                    p_base[i] = __float2bfloat16_rn(p);
                    m_base[i] = m;
                    v_base[i] = v;
                    if constexpr (kZeroGrad) g_base[i] = __float2bfloat16_rn(0.0f);
                }
            } else {
                __nv_bfloat16* m_base = reinterpret_cast<__nv_bfloat16*>(m_ptrs[t]) + off;
                __nv_bfloat16* v_base = reinterpret_cast<__nv_bfloat16*>(v_ptrs[t]) + off;
                uint4* m_vec = reinterpret_cast<uint4*>(m_base);
                uint4* v_vec = reinterpret_cast<uint4*>(v_base);

                for (int64_t idx = tid; idx < n_vec8; idx += blockDim.x) {
                    uint4 vp = p_vec[idx];
                    const uint4 vg = g_vec[idx];
                    uint4 vm = m_vec[idx];
                    uint4 vv = v_vec[idx];

                    __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&vp);
                    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
                    __nv_bfloat162* bm = reinterpret_cast<__nv_bfloat162*>(&vm);
                    __nv_bfloat162* bv = reinterpret_cast<__nv_bfloat162*>(&vv);

                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 fp = __bfloat1622float2(bp[q]);
                        const float2 fg = __bfloat1622float2(bg[q]);
                        float2 fm = __bfloat1622float2(bm[q]);
                        float2 fv = __bfloat1622float2(bv[q]);
                        adamw_update_scalar(fp.x, fg.x, fm.x, fv.x, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                        adamw_update_scalar(fp.y, fg.y, fm.y, fv.y, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                        bp[q] = __floats2bfloat162_rn(fp.x, fp.y);
                        bm[q] = __floats2bfloat162_rn(fm.x, fm.y);
                        bv[q] = __floats2bfloat162_rn(fv.x, fv.y);
                    }

                    p_vec[idx] = vp;
                    m_vec[idx] = vm;
                    v_vec[idx] = vv;
                    if constexpr (kZeroGrad) g_vec[idx] = make_uint4(0u, 0u, 0u, 0u);
                }
                const int64_t tail = n_vec8 << 3;
                for (int64_t i = tail + tid; i < cnt; i += blockDim.x) {
                    float p = __bfloat162float(p_base[i]);
                    const float g = __bfloat162float(g_base[i]);
                    float m = __bfloat162float(m_base[i]);
                    float v = __bfloat162float(v_base[i]);
                    adamw_update_scalar(p, g, m, v, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                    p_base[i] = __float2bfloat16_rn(p);
                    m_base[i] = __float2bfloat16_rn(m);
                    v_base[i] = __float2bfloat16_rn(v);
                    if constexpr (kZeroGrad) g_base[i] = __float2bfloat16_rn(0.0f);
                }
            }
        } else {
            // FP32 parameter tensor (moments always FP32 for FP32 params)
            float* p_base = reinterpret_cast<float*>(param_ptrs[t]) + off;
            float* g_base = reinterpret_cast<float*>(g_addr) + off;
            float* m_base = reinterpret_cast<float*>(m_ptrs[t]) + off;
            float* v_base = reinterpret_cast<float*>(v_ptrs[t]) + off;
            const int64_t n_vec4 = cnt >> 2;
            float4* p_vec = reinterpret_cast<float4*>(p_base);
            float4* g_vec = reinterpret_cast<float4*>(g_base);
            float4* m_vec = reinterpret_cast<float4*>(m_base);
            float4* v_vec = reinterpret_cast<float4*>(v_base);

            for (int64_t idx = tid; idx < n_vec4; idx += blockDim.x) {
                float4 fp = p_vec[idx];
                const float4 fg = g_vec[idx];
                float4 fm = m_vec[idx];
                float4 fv = v_vec[idx];
                adamw_update_scalar(fp.x, fg.x, fm.x, fv.x, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                adamw_update_scalar(fp.y, fg.y, fm.y, fv.y, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                adamw_update_scalar(fp.z, fg.z, fm.z, fv.z, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                adamw_update_scalar(fp.w, fg.w, fm.w, fv.w, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                p_vec[idx] = fp;
                m_vec[idx] = fm;
                v_vec[idx] = fv;
                if constexpr (kZeroGrad) g_vec[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const int64_t tail = n_vec4 << 2;
            for (int64_t i = tail + tid; i < cnt; i += blockDim.x) {
                float p = p_base[i];
                const float g = g_base[i];
                float m = m_base[i];
                float v = v_base[i];
                adamw_update_scalar(p, g, m, v, clip_scale, decay_factor, beta1, one_minus_b1, beta2, one_minus_b2, eps, step_size, bc2_inv);
                p_base[i] = p;
                m_base[i] = m;
                v_base[i] = v;
                if constexpr (kZeroGrad) g_base[i] = 0.0f;
            }
        }
    }
}

// ============================================================================
// Template Dispatch Helpers (one-time cached cudaFuncSetAttribute!)
// ============================================================================

template <int HEAD_DIM>
cudaError_t launch_fwd_impl(
    const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_pool_ptr,
    const __nv_bfloat16* v_pool_ptr,
    const __nv_bfloat16* k_draft_ptr,
    const __nv_bfloat16* v_draft_ptr,
    const void* ctx_idx_ptr,
    const uint8_t* ctx_valid_ptr,
    const float* far_bias_ptr,
    __nv_bfloat16* out_ptr,
    float* lse_ptr,
    void* scratch_ptr,
    int64_t scratch_bytes,
    int64_t q_sb, int64_t q_shkv, int64_t q_sg, int64_t q_ss,
    int64_t kp_sc, int64_t kp_sh,
    int64_t vp_sc, int64_t vp_sh,
    int64_t kd_sb, int64_t kd_sh, int64_t kd_ss,
    int64_t vd_sb, int64_t vd_sh, int64_t vd_ss,
    int64_t o_sb, int64_t o_shkv, int64_t o_sg, int64_t o_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int64_t ci_sb,
    int64_t fb_sb, int64_t fb_sh,
    float scale,
    int nb, int H_kv, int G, int B_draft,
    int K_ctx, int k_base, int k_far,
    int mask_mode, int sub_block_size,
    int far_bias_mode, int ctx_idx_is_i64,
    cudaStream_t stream) {
    const int M_Q = G * B_draft;
    const int n_m_tiles = (M_Q + 15) / 16;
    int num_splits = choose_gqa_num_splits(nb, H_kv, M_Q, K_ctx, HEAD_DIM);

    const int64_t total_rows = static_cast<int64_t>(nb) * H_kv * M_Q;
    const int64_t po_bytes = align_up_i64(total_rows * num_splits * HEAD_DIM * static_cast<int64_t>(sizeof(float)), kAlignBytes);
    const int64_t plse_bytes = align_up_i64(total_rows * num_splits * static_cast<int64_t>(sizeof(float)), kAlignBytes);
    if (num_splits > 1 && (scratch_ptr == nullptr || scratch_bytes < po_bytes + plse_bytes)) {
        num_splits = 1;
    }

    float* partial_o = (num_splits > 1) ? reinterpret_cast<float*>(scratch_ptr) : nullptr;
    float* partial_lse = (num_splits > 1)
        ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_ptr) + po_bytes)
        : nullptr;

    constexpr size_t smem_bytes =
        (16 * HEAD_DIM + 32 * HEAD_DIM + 16 * 32) * sizeof(__nv_bfloat16) +
        (16 * 4) * sizeof(float) +
        32 * sizeof(int64_t) +
        32 * sizeof(uint8_t);

    static bool attr_configured = false;
    if (!attr_configured) {
        cudaError_t aerr = cudaFuncSetAttribute(
            sm120_draft_gather_gqa_fwd_kernel<HEAD_DIM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (aerr != cudaSuccess) return aerr;
        attr_configured = true;
    }

    dim3 grid(nb, H_kv, n_m_tiles * num_splits);
    sm120_draft_gather_gqa_fwd_kernel<HEAD_DIM><<<grid, 128, smem_bytes, stream>>>(
        q_ptr, k_pool_ptr, v_pool_ptr, k_draft_ptr, v_draft_ptr,
        ctx_idx_ptr, ctx_valid_ptr, far_bias_ptr,
        out_ptr, lse_ptr, partial_o, partial_lse,
        q_sb, q_shkv, q_sg, q_ss,
        kp_sc, kp_sh, vp_sc, vp_sh,
        kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
        o_sb, o_shkv, o_sg, o_ss,
        lse_sb, lse_shkv, lse_sg, lse_ss,
        ci_sb, fb_sb, fb_sh,
        scale, nb, H_kv, G, B_draft,
        K_ctx, k_base, k_far,
        mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64,
        num_splits);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (num_splits > 1) {
        const int r_threads = (HEAD_DIM >= 256) ? 256 : 128;
        sm120_draft_gqa_fwd_splitk_reduce_kernel<<<static_cast<unsigned int>(total_rows), r_threads, 0, stream>>>(
            partial_o, partial_lse, out_ptr, lse_ptr,
            o_sb, o_shkv, o_sg, o_ss,
            lse_sb, lse_shkv, lse_sg, lse_ss,
            H_kv, G, B_draft, HEAD_DIM, num_splits);
        err = cudaGetLastError();
    }
    return err;
}

template <int HEAD_DIM>
cudaError_t launch_bwd_impl(
    const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* out_ptr,
    const __nv_bfloat16* do_ptr,
    const float* lse_ptr,
    const __nv_bfloat16* k_pool_ptr,
    const __nv_bfloat16* v_pool_ptr,
    const __nv_bfloat16* k_draft_ptr,
    const __nv_bfloat16* v_draft_ptr,
    const void* ctx_idx_ptr,
    const uint8_t* ctx_valid_ptr,
    const float* far_bias_ptr,
    __nv_bfloat16* dq_ptr,
    __nv_bfloat16* dk_draft_ptr,
    __nv_bfloat16* dv_draft_ptr,
    float* d_far_bias_ptr,
    float* d_ctx_k_ptr,
    float* d_ctx_v_ptr,
    void* scratch_ptr,
    int64_t scratch_bytes,
    int64_t q_sb, int64_t q_shkv, int64_t q_sg, int64_t q_ss,
    int64_t o_sb, int64_t o_shkv, int64_t o_sg, int64_t o_ss,
    int64_t do_sb, int64_t do_shkv, int64_t do_sg, int64_t do_ss,
    int64_t dq_sb, int64_t dq_shkv, int64_t dq_sg, int64_t dq_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int64_t kp_sc, int64_t kp_sh,
    int64_t vp_sc, int64_t vp_sh,
    int64_t kd_sb, int64_t kd_sh, int64_t kd_ss,
    int64_t vd_sb, int64_t vd_sh, int64_t vd_ss,
    int64_t dkd_sb, int64_t dkd_sh, int64_t dkd_ss,
    int64_t dvd_sb, int64_t dvd_sh, int64_t dvd_ss,
    int64_t dck_sc, int64_t dck_sh,
    int64_t dcv_sc, int64_t dcv_sh,
    int64_t ci_sb,
    int64_t fb_sb, int64_t fb_sh,
    float scale,
    int nb, int H_kv, int G, int B_draft,
    int K_ctx, int k_base, int k_far,
    int mask_mode, int sub_block_size,
    int far_bias_mode, int ctx_idx_is_i64,
    int need_ctx_grad,
    cudaStream_t stream) {
    const int M_Q = G * B_draft;
    const int n_m_tiles = (M_Q + 15) / 16;
    const int64_t total_rows = static_cast<int64_t>(nb) * H_kv * M_Q;

    const int64_t delta_bytes = align_up_i64(total_rows * static_cast<int64_t>(sizeof(float)), kAlignBytes);
    if (scratch_ptr == nullptr || scratch_bytes < delta_bytes) {
        return cudaErrorInvalidValue;
    }

    int num_splits = choose_gqa_num_splits(nb, H_kv, M_Q, K_ctx, HEAD_DIM);
    const int64_t pdq_bytes = align_up_i64(total_rows * num_splits * HEAD_DIM * static_cast<int64_t>(sizeof(float)), kAlignBytes);
    if (num_splits > 1 && scratch_bytes < delta_bytes + pdq_bytes) {
        num_splits = 1;
    }

    float* delta_ptr = reinterpret_cast<float*>(scratch_ptr);
    float* partial_dq_ptr = (num_splits > 1)
        ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_ptr) + delta_bytes)
        : nullptr;

    {
        const int warps_per_blk = 4;
        const int blocks = static_cast<int>((total_rows + warps_per_blk - 1) / warps_per_blk);
        sm120_draft_gqa_bwd_delta_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(
            out_ptr, do_ptr, delta_ptr,
            o_sb, o_shkv, o_sg, o_ss,
            do_sb, do_shkv, do_sg, do_ss,
            nb, H_kv, G, B_draft, HEAD_DIM);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    {
        constexpr size_t smem_dq =
            (16 * HEAD_DIM + 16 * HEAD_DIM + 32 * HEAD_DIM + 16 * 32) * sizeof(__nv_bfloat16) +
            (16 * 32) * sizeof(float) +
            32 * sizeof(int64_t) +
            32 * sizeof(uint8_t);
        static bool dq_attr_ok = false;
        if (!dq_attr_ok) {
            cudaError_t aerr = cudaFuncSetAttribute(
                sm120_draft_gqa_bwd_dq_kernel<HEAD_DIM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_dq));
            if (aerr != cudaSuccess) return aerr;
            dq_attr_ok = true;
        }

        dim3 grid(nb, H_kv, n_m_tiles * num_splits);
        sm120_draft_gqa_bwd_dq_kernel<HEAD_DIM><<<grid, 128, smem_dq, stream>>>(
            q_ptr, do_ptr, lse_ptr, delta_ptr,
            k_pool_ptr, v_pool_ptr, k_draft_ptr, v_draft_ptr,
            ctx_idx_ptr, ctx_valid_ptr, far_bias_ptr,
            dq_ptr, partial_dq_ptr, d_far_bias_ptr,
            q_sb, q_shkv, q_sg, q_ss,
            do_sb, do_shkv, do_sg, do_ss,
            dq_sb, dq_shkv, dq_sg, dq_ss,
            lse_sb, lse_shkv, lse_sg, lse_ss,
            kp_sc, kp_sh, vp_sc, vp_sh,
            kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
            ci_sb, fb_sb, fb_sh,
            scale, nb, H_kv, G, B_draft,
            K_ctx, k_base, k_far,
            mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64,
            num_splits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (num_splits > 1) {
            const int r_threads = (HEAD_DIM >= 256) ? 256 : 128;
            sm120_draft_gqa_bwd_dq_splitk_reduce_kernel<<<static_cast<unsigned int>(total_rows), r_threads, 0, stream>>>(
                partial_dq_ptr, dq_ptr,
                dq_sb, dq_shkv, dq_sg, dq_ss,
                scale, H_kv, G, B_draft, HEAD_DIM, num_splits);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
    }

    if (B_draft > 0) {
        constexpr size_t smem_dkv =
            (16 * HEAD_DIM * 4 + 16 * 16 * 2) * sizeof(__nv_bfloat16);
        static bool dkv_attr_ok = false;
        if (!dkv_attr_ok) {
            cudaError_t aerr = cudaFuncSetAttribute(
                sm120_draft_gqa_bwd_dkv_draft_kernel<HEAD_DIM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_dkv));
            if (aerr != cudaSuccess) return aerr;
            dkv_attr_ok = true;
        }

        dim3 grid(nb, H_kv, (B_draft + 15) / 16);
        sm120_draft_gqa_bwd_dkv_draft_kernel<HEAD_DIM><<<grid, 128, smem_dkv, stream>>>(
            q_ptr, do_ptr, lse_ptr, delta_ptr,
            k_draft_ptr, v_draft_ptr,
            dk_draft_ptr, dv_draft_ptr,
            q_sb, q_shkv, q_sg, q_ss,
            do_sb, do_shkv, do_sg, do_ss,
            lse_sb, lse_shkv, lse_sg, lse_ss,
            kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
            dkd_sb, dkd_sh, dkd_ss, dvd_sb, dvd_sh, dvd_ss,
            scale, H_kv, G, B_draft, mask_mode, sub_block_size);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    if (need_ctx_grad != 0 && K_ctx > 0 && d_ctx_k_ptr != nullptr && d_ctx_v_ptr != nullptr) {
        constexpr size_t smem_ctx =
            (16 * HEAD_DIM * 4 + 16 * 16 * 2) * sizeof(__nv_bfloat16) +
            16 * sizeof(int64_t) + 16 * sizeof(uint8_t);
        static bool ctx_attr_ok = false;
        if (!ctx_attr_ok) {
            cudaError_t aerr = cudaFuncSetAttribute(
                sm120_draft_gqa_bwd_dkv_ctx_kernel<HEAD_DIM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_ctx));
            if (aerr != cudaSuccess) return aerr;
            ctx_attr_ok = true;
        }

        dim3 grid(nb, H_kv, (K_ctx + 15) / 16);
        sm120_draft_gqa_bwd_dkv_ctx_kernel<HEAD_DIM><<<grid, 128, smem_ctx, stream>>>(
            q_ptr, do_ptr, lse_ptr, delta_ptr,
            k_pool_ptr, v_pool_ptr,
            ctx_idx_ptr, ctx_valid_ptr, far_bias_ptr,
            d_ctx_k_ptr, d_ctx_v_ptr,
            q_sb, q_shkv, q_sg, q_ss,
            do_sb, do_shkv, do_sg, do_ss,
            lse_sb, lse_shkv, lse_sg, lse_ss,
            kp_sc, kp_sh, vp_sc, vp_sh,
            dck_sc, dck_sh, dcv_sc, dcv_sh,
            ci_sb, fb_sb, fb_sh,
            scale, H_kv, G, B_draft,
            K_ctx, k_base, k_far, far_bias_mode, ctx_idx_is_i64);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    return cudaSuccess;
}

}  // namespace

// ============================================================================
// Pure C ABI Entrypoints
// ============================================================================

extern "C" {

int64_t sm120_draft_gather_gqa_fwd_scratch_bytes(
    int32_t nb, int32_t H_kv, int32_t G, int32_t B_draft, int32_t K_ctx, int32_t D) {
    const int M_Q = G * B_draft;
    const int num_splits = choose_gqa_num_splits(nb, H_kv, M_Q, K_ctx, D);
    if (num_splits <= 1) return 256;
    const int64_t total_rows = static_cast<int64_t>(nb) * H_kv * M_Q;
    const int64_t po_bytes = align_up_i64(total_rows * num_splits * D * static_cast<int64_t>(sizeof(float)), kAlignBytes);
    const int64_t plse_bytes = align_up_i64(total_rows * num_splits * static_cast<int64_t>(sizeof(float)), kAlignBytes);
    return po_bytes + plse_bytes;
}

int64_t sm120_draft_gather_gqa_bwd_scratch_bytes(
    int32_t nb, int32_t H_kv, int32_t G, int32_t B_draft, int32_t K_ctx, int32_t D) {
    const int M_Q = G * B_draft;
    const int num_splits = choose_gqa_num_splits(nb, H_kv, M_Q, K_ctx, D);
    const int64_t total_rows = static_cast<int64_t>(nb) * H_kv * M_Q;
    const int64_t delta_bytes = align_up_i64(total_rows * static_cast<int64_t>(sizeof(float)), kAlignBytes);
    if (num_splits <= 1) return delta_bytes;
    const int64_t pdq_bytes = align_up_i64(total_rows * num_splits * D * static_cast<int64_t>(sizeof(float)), kAlignBytes);
    return delta_bytes + pdq_bytes;
}

int64_t sm120_lm_head_topk_ce_bwd_scratch_bytes(
    int32_t N, int32_t D, int32_t V) {
    const int v_chunk = choose_lm_v_chunk(N, D, V);
    const int num_bn = (v_chunk + 63) / 64;
    const int64_t w_chunk_b = align_up_i64(static_cast<int64_t>(N) * v_chunk * 2, kAlignBytes);
    const int64_t dh_acc_b = align_up_i64(static_cast<int64_t>(N) * D * 4, kAlignBytes);
    const int64_t tile_m_b = align_up_i64(static_cast<int64_t>(N) * num_bn * 4, kAlignBytes);
    const int64_t tile_l_b = align_up_i64(static_cast<int64_t>(N) * num_bn * 4, kAlignBytes);
    const int64_t row_stats_b = align_up_i64(static_cast<int64_t>(N) * 3 * 4, kAlignBytes);
    return w_chunk_b + dh_acc_b + tile_m_b + tile_l_b + row_stats_b;
}

int sm120_draft_gather_gqa_fwd_bf16(
    const void* q_ptr,
    const void* k_pool_ptr,
    const void* v_pool_ptr,
    const void* k_draft_ptr,
    const void* v_draft_ptr,
    const void* ctx_idx_ptr,
    const void* ctx_valid_ptr,
    const void* far_bias_ptr,
    void* out_ptr,
    void* lse_ptr,
    void* scratch_ptr,
    int64_t scratch_bytes,
    int64_t q_sb, int64_t q_shkv, int64_t q_sg, int64_t q_ss,
    int64_t kp_sc, int64_t kp_sh,
    int64_t vp_sc, int64_t vp_sh,
    int64_t kd_sb, int64_t kd_sh, int64_t kd_ss,
    int64_t vd_sb, int64_t vd_sh, int64_t vd_ss,
    int64_t o_sb, int64_t o_shkv, int64_t o_sg, int64_t o_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int64_t ci_sb,
    int64_t fb_sb, int64_t fb_sh,
    float scale,
    int32_t nb, int32_t H_kv, int32_t G, int32_t B_draft, int32_t D,
    int32_t K_ctx, int32_t k_base, int32_t k_far,
    int32_t mask_mode, int32_t sub_block_size,
    int32_t far_bias_mode, int32_t ctx_idx_is_i64,
    void* stream_ptr) {
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* q = reinterpret_cast<const __nv_bfloat16*>(q_ptr);
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k_pool_ptr);
    const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v_pool_ptr);
    const auto* kd = reinterpret_cast<const __nv_bfloat16*>(k_draft_ptr);
    const auto* vd = reinterpret_cast<const __nv_bfloat16*>(v_draft_ptr);
    const auto* cv = reinterpret_cast<const uint8_t*>(ctx_valid_ptr);
    const auto* fb = reinterpret_cast<const float*>(far_bias_ptr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    auto* lse = reinterpret_cast<float*>(lse_ptr);

    switch (D) {
        case 64:
            return static_cast<int>(launch_fwd_impl<64>(
                q, kp, vp, kd, vd, ctx_idx_ptr, cv, fb, out, lse, scratch_ptr, scratch_bytes,
                q_sb, q_shkv, q_sg, q_ss, kp_sc, kp_sh, vp_sc, vp_sh,
                kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
                o_sb, o_shkv, o_sg, o_ss, lse_sb, lse_shkv, lse_sg, lse_ss,
                ci_sb, fb_sb, fb_sh, scale, nb, H_kv, G, B_draft,
                K_ctx, k_base, k_far, mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64, stream));
        case 128:
            return static_cast<int>(launch_fwd_impl<128>(
                q, kp, vp, kd, vd, ctx_idx_ptr, cv, fb, out, lse, scratch_ptr, scratch_bytes,
                q_sb, q_shkv, q_sg, q_ss, kp_sc, kp_sh, vp_sc, vp_sh,
                kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
                o_sb, o_shkv, o_sg, o_ss, lse_sb, lse_shkv, lse_sg, lse_ss,
                ci_sb, fb_sb, fb_sh, scale, nb, H_kv, G, B_draft,
                K_ctx, k_base, k_far, mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64, stream));
        case 256:
            return static_cast<int>(launch_fwd_impl<256>(
                q, kp, vp, kd, vd, ctx_idx_ptr, cv, fb, out, lse, scratch_ptr, scratch_bytes,
                q_sb, q_shkv, q_sg, q_ss, kp_sc, kp_sh, vp_sc, vp_sh,
                kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
                o_sb, o_shkv, o_sg, o_ss, lse_sb, lse_shkv, lse_sg, lse_ss,
                ci_sb, fb_sb, fb_sh, scale, nb, H_kv, G, B_draft,
                K_ctx, k_base, k_far, mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64, stream));
        case 512:
            return static_cast<int>(launch_fwd_impl<512>(
                q, kp, vp, kd, vd, ctx_idx_ptr, cv, fb, out, lse, scratch_ptr, scratch_bytes,
                q_sb, q_shkv, q_sg, q_ss, kp_sc, kp_sh, vp_sc, vp_sh,
                kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
                o_sb, o_shkv, o_sg, o_ss, lse_sb, lse_shkv, lse_sg, lse_ss,
                ci_sb, fb_sb, fb_sh, scale, nb, H_kv, G, B_draft,
                K_ctx, k_base, k_far, mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64, stream));
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
}

int sm120_draft_gather_gqa_bwd_bf16(
    const void* q_ptr,
    const void* out_ptr,
    const void* do_ptr,
    const void* lse_ptr,
    const void* k_pool_ptr,
    const void* v_pool_ptr,
    const void* k_draft_ptr,
    const void* v_draft_ptr,
    const void* ctx_idx_ptr,
    const void* ctx_valid_ptr,
    const void* far_bias_ptr,
    void* dq_ptr,
    void* dk_draft_ptr,
    void* dv_draft_ptr,
    void* d_far_bias_ptr,
    void* d_ctx_k_ptr,
    void* d_ctx_v_ptr,
    void* scratch_ptr,
    int64_t scratch_bytes,
    int64_t q_sb, int64_t q_shkv, int64_t q_sg, int64_t q_ss,
    int64_t o_sb, int64_t o_shkv, int64_t o_sg, int64_t o_ss,
    int64_t do_sb, int64_t do_shkv, int64_t do_sg, int64_t do_ss,
    int64_t dq_sb, int64_t dq_shkv, int64_t dq_sg, int64_t dq_ss,
    int64_t lse_sb, int64_t lse_shkv, int64_t lse_sg, int64_t lse_ss,
    int64_t kp_sc, int64_t kp_sh,
    int64_t vp_sc, int64_t vp_sh,
    int64_t kd_sb, int64_t kd_sh, int64_t kd_ss,
    int64_t vd_sb, int64_t vd_sh, int64_t vd_ss,
    int64_t dkd_sb, int64_t dkd_sh, int64_t dkd_ss,
    int64_t dvd_sb, int64_t dvd_sh, int64_t dvd_ss,
    int64_t dck_sc, int64_t dck_sh,
    int64_t dcv_sc, int64_t dcv_sh,
    int64_t ci_sb,
    int64_t fb_sb, int64_t fb_sh,
    float scale,
    int32_t nb, int32_t H_kv, int32_t G, int32_t B_draft, int32_t D,
    int32_t K_ctx, int32_t k_base, int32_t k_far,
    int32_t mask_mode, int32_t sub_block_size,
    int32_t far_bias_mode, int32_t ctx_idx_is_i64,
    int32_t need_ctx_grad,
    void* stream_ptr) {
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* q = reinterpret_cast<const __nv_bfloat16*>(q_ptr);
    const auto* o = reinterpret_cast<const __nv_bfloat16*>(out_ptr);
    const auto* d_o = reinterpret_cast<const __nv_bfloat16*>(do_ptr);
    const auto* lse = reinterpret_cast<const float*>(lse_ptr);
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k_pool_ptr);
    const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v_pool_ptr);
    const auto* kd = reinterpret_cast<const __nv_bfloat16*>(k_draft_ptr);
    const auto* vd = reinterpret_cast<const __nv_bfloat16*>(v_draft_ptr);
    const auto* cv = reinterpret_cast<const uint8_t*>(ctx_valid_ptr);
    const auto* fb = reinterpret_cast<const float*>(far_bias_ptr);
    auto* dq = reinterpret_cast<__nv_bfloat16*>(dq_ptr);
    auto* dkd = reinterpret_cast<__nv_bfloat16*>(dk_draft_ptr);
    auto* dvd = reinterpret_cast<__nv_bfloat16*>(dv_draft_ptr);
    auto* dfb = reinterpret_cast<float*>(d_far_bias_ptr);
    auto* dck = reinterpret_cast<float*>(d_ctx_k_ptr);
    auto* dcv = reinterpret_cast<float*>(d_ctx_v_ptr);

    switch (D) {
        case 64:
            return static_cast<int>(launch_bwd_impl<64>(
                q, o, d_o, lse, kp, vp, kd, vd, ctx_idx_ptr, cv, fb,
                dq, dkd, dvd, dfb, dck, dcv, scratch_ptr, scratch_bytes,
                q_sb, q_shkv, q_sg, q_ss, o_sb, o_shkv, o_sg, o_ss,
                do_sb, do_shkv, do_sg, do_ss, dq_sb, dq_shkv, dq_sg, dq_ss,
                lse_sb, lse_shkv, lse_sg, lse_ss, kp_sc, kp_sh, vp_sc, vp_sh,
                kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
                dkd_sb, dkd_sh, dkd_ss, dvd_sb, dvd_sh, dvd_ss,
                dck_sc, dck_sh, dcv_sc, dcv_sh, ci_sb, fb_sb, fb_sh,
                scale, nb, H_kv, G, B_draft, K_ctx, k_base, k_far,
                mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64, need_ctx_grad, stream));
        case 128:
            return static_cast<int>(launch_bwd_impl<128>(
                q, o, d_o, lse, kp, vp, kd, vd, ctx_idx_ptr, cv, fb,
                dq, dkd, dvd, dfb, dck, dcv, scratch_ptr, scratch_bytes,
                q_sb, q_shkv, q_sg, q_ss, o_sb, o_shkv, o_sg, o_ss,
                do_sb, do_shkv, do_sg, do_ss, dq_sb, dq_shkv, dq_sg, dq_ss,
                lse_sb, lse_shkv, lse_sg, lse_ss, kp_sc, kp_sh, vp_sc, vp_sh,
                kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
                dkd_sb, dkd_sh, dkd_ss, dvd_sb, dvd_sh, dvd_ss,
                dck_sc, dck_sh, dcv_sc, dcv_sh, ci_sb, fb_sb, fb_sh,
                scale, nb, H_kv, G, B_draft, K_ctx, k_base, k_far,
                mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64, need_ctx_grad, stream));
        case 256:
            return static_cast<int>(launch_bwd_impl<256>(
                q, o, d_o, lse, kp, vp, kd, vd, ctx_idx_ptr, cv, fb,
                dq, dkd, dvd, dfb, dck, dcv, scratch_ptr, scratch_bytes,
                q_sb, q_shkv, q_sg, q_ss, o_sb, o_shkv, o_sg, o_ss,
                do_sb, do_shkv, do_sg, do_ss, dq_sb, dq_shkv, dq_sg, dq_ss,
                lse_sb, lse_shkv, lse_sg, lse_ss, kp_sc, kp_sh, vp_sc, vp_sh,
                kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
                dkd_sb, dkd_sh, dkd_ss, dvd_sb, dvd_sh, dvd_ss,
                dck_sc, dck_sh, dcv_sc, dcv_sh, ci_sb, fb_sb, fb_sh,
                scale, nb, H_kv, G, B_draft, K_ctx, k_base, k_far,
                mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64, need_ctx_grad, stream));
        case 512:
            return static_cast<int>(launch_bwd_impl<512>(
                q, o, d_o, lse, kp, vp, kd, vd, ctx_idx_ptr, cv, fb,
                dq, dkd, dvd, dfb, dck, dcv, scratch_ptr, scratch_bytes,
                q_sb, q_shkv, q_sg, q_ss, o_sb, o_shkv, o_sg, o_ss,
                do_sb, do_shkv, do_sg, do_ss, dq_sb, dq_shkv, dq_sg, dq_ss,
                lse_sb, lse_shkv, lse_sg, lse_ss, kp_sc, kp_sh, vp_sc, vp_sh,
                kd_sb, kd_sh, kd_ss, vd_sb, vd_sh, vd_ss,
                dkd_sb, dkd_sh, dkd_ss, dvd_sb, dvd_sh, dvd_ss,
                dck_sc, dck_sh, dcv_sc, dcv_sh, ci_sb, fb_sb, fb_sh,
                scale, nb, H_kv, G, B_draft, K_ctx, k_base, k_far,
                mask_mode, sub_block_size, far_bias_mode, ctx_idx_is_i64, need_ctx_grad, stream));
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
}

int sm120_lm_head_topk_ce_bwd_bf16(
    const void* hidden_ptr,
    const void* weight_ptr,
    const void* tids_ptr,
    const void* tprobs_ptr,
    const void* row_w_ptr,
    void* tok_ce_ptr,
    void* d_hidden_ptr,
    void* scratch_ptr,
    int64_t scratch_bytes,
    int32_t N,
    int32_t D,
    int32_t V,
    int32_t K,
    float softcap,
    int32_t tids_is_i64,
    void* stream_ptr) {
    if (N <= 0 || D <= 0 || V <= 0 || K <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t need_bytes = sm120_lm_head_topk_ce_bwd_scratch_bytes(N, D, V);
    if (scratch_ptr == nullptr || scratch_bytes < need_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int v_chunk = choose_lm_v_chunk(N, D, V);
    // 3 optimal wide-M tile tiers matching RTX 5090 (170 SMs, 96 MiB L2, 1x W read!):
    //   tier 2 (N > 128):    Stage A BM=256,BN=64,BK=64 (80KB) + Stage C BM=256,BD=128,BK=64 (96KB, 154 CTAs = 1 wave!)
    //   tier 1 (64<N<=128):  Stage A BM=128,BN=64,BK=64 (48KB) + Stage C BM=128,BD=64,BK=64 (48KB, 170 CTAs)
    //   tier 0 (N <= 64):    Stage A BM=64, BN=64,BK=64 (32KB) + Stage C BM=64, BD=64,BK=64 (32KB, 3 CTAs/SM!)
    const int tier = (N > 128) ? 2 : ((N > 64) ? 1 : 0);
    const int bm_mode = (tier == 2) ? 256 : ((tier == 1) ? 128 : 64);
    const int bn_mode = 64;
    const int bn_shift = 6;
    const int bd_mode = (tier == 2) ? 128 : 64;
    const int max_bn = (v_chunk + bn_mode - 1) / bn_mode;

    uint8_t* base = reinterpret_cast<uint8_t*>(scratch_ptr);
    int64_t off = 0;
    auto* w_chunk_ptr = reinterpret_cast<__half*>(base + off);
    off += align_up_i64(static_cast<int64_t>(N) * v_chunk * 2, kAlignBytes);
    auto* dh_acc_ptr = reinterpret_cast<float*>(base + off);
    off += align_up_i64(static_cast<int64_t>(N) * D * 4, kAlignBytes);
    auto* tile_m_ptr = reinterpret_cast<float*>(base + off);
    off += align_up_i64(static_cast<int64_t>(N) * max_bn * 4, kAlignBytes);
    auto* tile_l_ptr = reinterpret_cast<float*>(base + off);
    off += align_up_i64(static_cast<int64_t>(N) * max_bn * 4, kAlignBytes);
    auto* row_stats = reinterpret_cast<float*>(base + off);
    float* acc_m_ptr = row_stats;
    float* acc_l_ptr = row_stats + N;
    float* beta_ptr = row_stats + 2 * N;

    const auto* h = reinterpret_cast<const __nv_bfloat16*>(hidden_ptr);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(weight_ptr);
    const auto* tp = reinterpret_cast<const float*>(tprobs_ptr);
    const auto* rw = reinterpret_cast<const float*>(row_w_ptr);
    auto* ce = reinterpret_cast<float*>(tok_ce_ptr);
    auto* dh = reinterpret_cast<__nv_bfloat16*>(d_hidden_ptr);

    const int n_m_blocks = (N + bm_mode - 1) / bm_mode;
    const int n_d_blocks = (D + bd_mode - 1) / bd_mode;
    const int base_c_ctas = n_m_blocks * n_d_blocks;
    // Tier 2 (96 KB SMEM, 1 CTA/SM): target <= 170 CTAs (22 * 7 = 154 CTAs = 1 full wave!)
    // Tier 0/1 (32-48 KB SMEM, 2-3 CTAs/SM): target <= 340 CTAs (2 waves)
    const int target_ctas = (tier == 2) ? 170 : 340;
    int split_k_c = target_ctas / base_c_ctas;
    if (split_k_c < 1) split_k_c = 1;
    if (split_k_c > 8) split_k_c = 8;

    static bool tier2_attr_ok = false;
    if (tier == 2 && !tier2_attr_ok) {
        cudaError_t a1 = cudaFuncSetAttribute(
            sm120_lm_head_chunk_fwd_w_kernel<256, 64, 64, 4, 2>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            81920);
        if (a1 != cudaSuccess) return static_cast<int>(a1);
        cudaError_t a2 = cudaFuncSetAttribute(
            sm120_lm_head_chunk_bwd_dh_kernel<256, 128, 64, 4, 2>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            98304);
        if (a2 != cudaSuccess) return static_cast<int>(a2);
        tier2_attr_ok = true;
    }

    int is_first = 1;
    for (int v0 = 0; v0 < V; v0 += v_chunk) {
        const int v_len = ((V - v0) < v_chunk) ? (V - v0) : v_chunk;
        const int num_bn = (v_len + bn_mode - 1) / bn_mode;
        const int num_k64 = (v_len + 63) / 64;
        const int eff_split_k = (split_k_c < num_k64) ? split_k_c : num_k64;

        // Stage A: Wide-M 502-TF FP16-accum MMA (H @ W^T + softcap + tile LSE)
        dim3 grid_a(n_m_blocks, num_bn);
        if (tier == 2) {
            constexpr size_t smem_a = 2 * (256 * 64 + 64 * 64) * sizeof(__half);
            sm120_lm_head_chunk_fwd_w_kernel<256, 64, 64, 4, 2><<<grid_a, 256, smem_a, stream>>>(
                h, w, w_chunk_ptr, tile_m_ptr, tile_l_ptr,
                N, D, V, v0, v_len, v_chunk, num_bn, softcap);
        } else if (tier == 1) {
            constexpr size_t smem_a = 2 * (128 * 64 + 64 * 64) * sizeof(__half);
            sm120_lm_head_chunk_fwd_w_kernel<128, 64, 64, 4, 2><<<grid_a, 256, smem_a, stream>>>(
                h, w, w_chunk_ptr, tile_m_ptr, tile_l_ptr,
                N, D, V, v0, v_len, v_chunk, num_bn, softcap);
        } else {
            constexpr size_t smem_a = 2 * (64 * 64 + 64 * 64) * sizeof(__half);
            sm120_lm_head_chunk_fwd_w_kernel<64, 64, 64, 2, 2><<<grid_a, 128, smem_a, stream>>>(
                h, w, w_chunk_ptr, tile_m_ptr, tile_l_ptr,
                N, D, V, v0, v_len, v_chunk, num_bn, softcap);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        // Stage B: Vectorized LSE merge + FP16 w_chunk in-place rescale + dh_acc zero/alpha-rescale
        sm120_lm_head_chunk_lse_reduce_and_prep_kernel<<<N, 256, 0, stream>>>(
            tile_m_ptr, tile_l_ptr, acc_m_ptr, acc_l_ptr,
            beta_ptr, w_chunk_ptr, dh_acc_ptr, N, D, v_len, v_chunk, num_bn, bn_shift, is_first);
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        // Stage C: Wide-M 502-TF FP16-accum GEMM + Split-K (L2-resident W_c!)
        dim3 grid_c(n_m_blocks, n_d_blocks, eff_split_k);
        if (tier == 2) {
            constexpr size_t smem_c = 2 * (256 * 64 + 64 * 128) * sizeof(__half);
            sm120_lm_head_chunk_bwd_dh_kernel<256, 128, 64, 4, 2><<<grid_c, 256, smem_c, stream>>>(
                w_chunk_ptr, w, beta_ptr, dh_acc_ptr,
                N, D, V, v0, v_len, v_chunk, num_k64, eff_split_k);
        } else if (tier == 1) {
            constexpr size_t smem_c = 2 * (128 * 64 + 64 * 64) * sizeof(__half);
            sm120_lm_head_chunk_bwd_dh_kernel<128, 64, 64, 4, 2><<<grid_c, 256, smem_c, stream>>>(
                w_chunk_ptr, w, beta_ptr, dh_acc_ptr,
                N, D, V, v0, v_len, v_chunk, num_k64, eff_split_k);
        } else {
            constexpr size_t smem_c = 2 * (64 * 64 + 64 * 64) * sizeof(__half);
            sm120_lm_head_chunk_bwd_dh_kernel<64, 64, 64, 2, 2><<<grid_c, 128, smem_c, stream>>>(
                w_chunk_ptr, w, beta_ptr, dh_acc_ptr,
                N, D, V, v0, v_len, v_chunk, num_k64, eff_split_k);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        is_first = 0;
    }

    // Stage D: Vectorized exact top-K spike + tok_ce + bf16 d_hidden
    sm120_lm_head_topk_ce_epilogue_kernel<<<N, 256, 0, stream>>>(
        h, w, tids_ptr, tp, rw, acc_m_ptr, acc_l_ptr, dh_acc_ptr,
        ce, dh, N, D, V, K, softcap, tids_is_i64);
    return static_cast<int>(cudaGetLastError());
}

int sm120_grad_norm_sq_flat_bf16(
    const void* grad_flat_ptr,
    void* grad_norm_sq_ptr,
    int64_t total_numel,
    void* stream_ptr) {
    if (grad_norm_sq_ptr == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaMemsetAsync(grad_norm_sq_ptr, 0, sizeof(float), stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (total_numel <= 0 || grad_flat_ptr == nullptr) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t n_vec8 = total_numel >> 3;
    int64_t blocks = (n_vec8 + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 1024) blocks = 1024;
    sm120_grad_norm_sq_flat_bf16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(grad_flat_ptr),
        reinterpret_cast<float*>(grad_norm_sq_ptr),
        total_numel);
    return static_cast<int>(cudaGetLastError());
}

int sm120_grad_norm_sq_multi_bf16(
    const void* grad_ptrs_dev,
    const void* numel_per_tensor,
    const void* block_to_tensor,
    const void* block_offsets,
    const void* param_is_fp32,
    void* grad_norm_sq_ptr,
    int32_t num_tensors,
    int32_t num_blocks,
    void* stream_ptr) {
    if (grad_norm_sq_ptr == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaMemsetAsync(grad_norm_sq_ptr, 0, sizeof(float), stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (num_tensors <= 0 || num_blocks <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    int blocks = num_blocks;
    if (blocks > 680) blocks = 680;
    sm120_grad_norm_sq_multi_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(grad_ptrs_dev),
        reinterpret_cast<const int64_t*>(numel_per_tensor),
        reinterpret_cast<const int32_t*>(block_to_tensor),
        reinterpret_cast<const int64_t*>(block_offsets),
        reinterpret_cast<const uint8_t*>(param_is_fp32),
        reinterpret_cast<float*>(grad_norm_sq_ptr),
        num_blocks);
    return static_cast<int>(cudaGetLastError());
}

int sm120_fused_adamw_flat_bf16(
    void* param_flat_ptr,
    void* grad_flat_ptr,
    void* m_flat_ptr,
    void* v_flat_ptr,
    const void* grad_norm_sq_ptr,
    float max_grad_norm,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    int32_t moments_bf16,
    int32_t zero_grad_after,
    int64_t total_numel,
    void* stream_ptr) {
    if (total_numel <= 0) return static_cast<int>(cudaSuccess);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t n_vec8 = total_numel >> 3;
    int64_t blocks = (n_vec8 + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 1360) blocks = 1360;
    auto* p = reinterpret_cast<__nv_bfloat16*>(param_flat_ptr);
    auto* g = reinterpret_cast<__nv_bfloat16*>(grad_flat_ptr);
    const auto* gnsq = reinterpret_cast<const float*>(grad_norm_sq_ptr);
    if (moments_bf16 == 0) {
        if (zero_grad_after == 0) {
            sm120_fused_adamw_flat_bf16_kernel<false, false><<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
                p, g, m_flat_ptr, v_flat_ptr, gnsq, max_grad_norm,
                lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv, total_numel);
        } else {
            sm120_fused_adamw_flat_bf16_kernel<false, true><<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
                p, g, m_flat_ptr, v_flat_ptr, gnsq, max_grad_norm,
                lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv, total_numel);
        }
    } else {
        if (zero_grad_after == 0) {
            sm120_fused_adamw_flat_bf16_kernel<true, false><<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
                p, g, m_flat_ptr, v_flat_ptr, gnsq, max_grad_norm,
                lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv, total_numel);
        } else {
            sm120_fused_adamw_flat_bf16_kernel<true, true><<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
                p, g, m_flat_ptr, v_flat_ptr, gnsq, max_grad_norm,
                lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv, total_numel);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int sm120_fused_adamw_multi_bf16(
    const void* param_ptrs_dev,
    const void* grad_ptrs_dev,
    const void* m_ptrs_dev,
    const void* v_ptrs_dev,
    const void* numel_per_tensor,
    const void* block_to_tensor,
    const void* block_offsets,
    const void* param_is_fp32,
    const void* grad_norm_sq_ptr,
    float max_grad_norm,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    int32_t moments_bf16,
    int32_t zero_grad_after,
    int32_t num_tensors,
    int32_t num_blocks,
    void* stream_ptr) {
    if (num_tensors <= 0 || num_blocks <= 0) return static_cast<int>(cudaSuccess);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int blocks = num_blocks;
    if (blocks > 1360) blocks = 1360;
    const auto* pp = reinterpret_cast<const uint64_t*>(param_ptrs_dev);
    const auto* gp = reinterpret_cast<const uint64_t*>(grad_ptrs_dev);
    const auto* mp = reinterpret_cast<const uint64_t*>(m_ptrs_dev);
    const auto* vp = reinterpret_cast<const uint64_t*>(v_ptrs_dev);
    const auto* ns = reinterpret_cast<const int64_t*>(numel_per_tensor);
    const auto* b2t = reinterpret_cast<const int32_t*>(block_to_tensor);
    const auto* boff = reinterpret_cast<const int64_t*>(block_offsets);
    const auto* pf32 = reinterpret_cast<const uint8_t*>(param_is_fp32);
    const auto* gnsq = reinterpret_cast<const float*>(grad_norm_sq_ptr);
    if (moments_bf16 == 0) {
        if (zero_grad_after == 0) {
            sm120_fused_adamw_multi_bf16_kernel<false, false><<<blocks, 256, 0, stream>>>(
                pp, gp, mp, vp, ns, b2t, boff, pf32, gnsq, max_grad_norm,
                lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv, num_blocks);
        } else {
            sm120_fused_adamw_multi_bf16_kernel<false, true><<<blocks, 256, 0, stream>>>(
                pp, gp, mp, vp, ns, b2t, boff, pf32, gnsq, max_grad_norm,
                lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv, num_blocks);
        }
    } else {
        if (zero_grad_after == 0) {
            sm120_fused_adamw_multi_bf16_kernel<true, false><<<blocks, 256, 0, stream>>>(
                pp, gp, mp, vp, ns, b2t, boff, pf32, gnsq, max_grad_norm,
                lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv, num_blocks);
        } else {
            sm120_fused_adamw_multi_bf16_kernel<true, true><<<blocks, 256, 0, stream>>>(
                pp, gp, mp, vp, ns, b2t, boff, pf32, gnsq, max_grad_norm,
                lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv, num_blocks);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// 5. SM120 502-TF FP16-MMA NEWTON-SCHULZ / POLAR EXPRESS MUON (MG_OP_OPT_MUON_NS = 120)
// ============================================================================

int64_t sm120_muon_ns_scratch_bytes(int32_t M_max, int32_t N_max) {
    return sm120_ns::scratch_bytes(M_max, N_max);
}

int sm120_polar_express_bf16(
    const void* g_ptr,
    void* out_ptr,
    void* scratch_ptr,
    int64_t scratch_bytes,
    int32_t rows,
    int32_t cols,
    int32_t steps,
    const float* coeffs_abc,
    float eps,
    void* stream_ptr) {
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return static_cast<int>(sm120_ns::launch_polar_express_bf16(
        reinterpret_cast<const __nv_bfloat16*>(g_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        scratch_ptr,
        scratch_bytes,
        rows,
        cols,
        steps,
        coeffs_abc,
        eps,
        stream));
}

int sm120_fused_muon_ns_step_bf16(
    void* param_ptr,
    void* grad_ptr,
    void* buf_ptr,
    const void* grad_norm_sq_ptr,
    void* scratch_ptr,
    int64_t scratch_bytes,
    int32_t rows,
    int32_t cols,
    int32_t steps,
    const float* coeffs_abc,
    float lr,
    float momentum,
    float weight_decay,
    float rms_scale,
    float max_grad_norm,
    float eps,
    int32_t nesterov,
    int32_t zero_grad_after,
    void* stream_ptr) {
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return static_cast<int>(sm120_ns::launch_fused_muon_ns_step_bf16(
        reinterpret_cast<__nv_bfloat16*>(param_ptr),
        reinterpret_cast<__nv_bfloat16*>(grad_ptr),
        reinterpret_cast<__nv_bfloat16*>(buf_ptr),
        reinterpret_cast<const float*>(grad_norm_sq_ptr),
        scratch_ptr,
        scratch_bytes,
        rows,
        cols,
        steps,
        coeffs_abc,
        lr,
        momentum,
        weight_decay,
        rms_scale,
        max_grad_norm,
        eps,
        nesterov,
        zero_grad_after,
        stream));
}

}  // extern "C"
