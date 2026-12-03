// SPDX-License-Identifier: Apache-2.0
// Reusable SM120 (sm_120a) 502-TFLOPS FP16-MMA Newton-Schulz / Polar Express
// orthogonalization & fused Muon optimizer header (MG_OP_OPT_MUON_NS = 120).
//
// Features:
//   - Zero Triton, zero PyTorch C++ ABI dependency, zero dynamic allocations.
//   - CUDA-graph-safe (all reductions & scalars stay strictly on-device).
//   - Constant power-of-2 FP16 dynamic range scaling (s_X=16, s_A=32, s_B=16):
//     zero underflow on large full-rank matrices AND >6.6x overflow headroom
//     even on worst-case rank-1 spiked matrices, with exact mantissa preservation.
//   - Symmetric upper-triangle SYRK (X @ X^T) and fused Gram polynomial
//     (b_k * A + c_k * A @ A^T) with SMEM-coalesced mirroring (2x fewer MMA ops!).
//   - Wide-tile 502-TF FP16-MMA Update-X (a_k * X + B @ X) with double-buffered
//     cp.async.cg + ldmatrix + fused epilogue (zero extra HBM pass for a_k * X).
//   - Coalesced 32x33 SMEM transpose on-the-fly for tall matrices (rows > cols).
//   - Supports arbitrary per-step (a_k, b_k, c_k) schedules (3-step Polar Express,
//     5-step Polar Express, and classic 5-step Muon quintic).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace sm120_ns {

constexpr int kAlignBytes = 256;
constexpr int kPadMultiple = 64;
constexpr int kMaxSteps = 16;

// Exact power-of-2 FP16 range scales (zero rounding loss, zero overflow/underflow)
constexpr float kScaleX = 16.0f;
constexpr float kInvScaleX = 1.0f / 16.0f;
constexpr float kScaleA = 32.0f;
constexpr float kScaleB = 16.0f;
constexpr float kInvScaleB = 1.0f / 16.0f;

// Syrk output scale: (X_tilde @ X_tilde^T) = (kScaleX^2) * A -> multiply by kScaleA / kScaleX^2 = 0.125f
constexpr float kSyrkOutScale = kScaleA / (kScaleX * kScaleX);
// GramPoly scales: B_hat = kScaleB * (b_k * A + c_k * A^2)
//   from A_hat = kScaleA * A and (A_hat @ A_hat^T) = kScaleA^2 * A^2
constexpr float kGramBetaScale = kScaleB / kScaleA;              // 0.5f
constexpr float kGramGammaScale = kScaleB / (kScaleA * kScaleA); // 1/64.0f

// Default 3-step Polar Express minimax coefficients (Amsel et al. 2025, l0=0.01, cushion=0.024, safety=1.01)
constexpr float kDefaultPE3[3][3] = {
    {7.49282252f, -20.91639868f, 15.03421161f},
    {3.81528045f, -3.12256096f, 0.67222959f},
    {2.69008443f, -2.00605884f, 0.45810482f},
};

// Default 5-step Polar Express minimax coefficients (l0=0.005, cushion=0.024, safety=1.01)
// Contracts [0.005, 1.0] -> [0.9995, 1.0005]
constexpr float kDefaultPE5[5][3] = {
    {7.49282252f, -20.91639868f, 15.03421161f},
    {4.11994231f, -3.47715443f, 0.75562985f},
    {3.21602224f, -2.42973236f, 0.50975850f},
    {2.19904298f, -1.55580524f, 0.39519118f},
    {1.89016945f, -1.27176970f, 0.38158923f},
};

// Classic 5-step Muon quintic coefficients (repeated per step)
constexpr float kClassicMuonQuintic[3] = {3.4445f, -4.7750f, 2.0315f};

__host__ __device__ __forceinline__ int64_t align_up_i64(int64_t v, int64_t a) {
    return (v <= 0) ? 0 : ((v + a - 1) / a) * a;
}

__host__ __device__ __forceinline__ int32_t align_up_i32(int32_t v, int32_t a) {
    return (v <= 0) ? 0 : ((v + a - 1) / a) * a;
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

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = smem_u32_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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

// 502 TFLOPS SM120 FP16-accumulate Tensor Core MMA (2.0x BF16->F32 throughput)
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

// Bank-conflict-free XOR swizzle for 16-byte chunks (8 fp16 elements)
__device__ __forceinline__ int swizzle_col_f16(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ int swizzle_col_32_f16(int row, int col) {
    return col ^ ((row & 3) << 3);
}

template <int STRIDE_F16>
__device__ __forceinline__ int swizzle_col_stride_f16(int row, int col) {
    if constexpr (STRIDE_F16 >= 64) {
        return swizzle_col_f16(row, col);
    } else {
        return swizzle_col_32_f16(row, col);
    }
}

__device__ __forceinline__ float warp_all_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float compute_clip_scale(
    const float* global_grad_norm_sq,
    float max_grad_norm) {
    if (global_grad_norm_sq == nullptr || max_grad_norm <= 0.0f) {
        return 1.0f;
    }
    const float norm = sqrtf(*global_grad_norm_sq);
    const float coef = max_grad_norm / (norm + 1.0e-6f);
    return (coef < 1.0f) ? coef : 1.0f;
}

// Decode 1D upper-triangle block index t in [0, n*(n+1)/2) -> (bi, bj) with 0 <= bi <= bj < n
__device__ __forceinline__ void decode_upper_tri(int t, int& bi, int& bj) {
    int row_l = static_cast<int>(
        (sqrtf(8.0f * static_cast<float>(t) + 1.0f) - 1.0f) * 0.5f);
    while ((row_l + 1) * (row_l + 2) / 2 <= t) ++row_l;
    while (row_l * (row_l + 1) / 2 > t) --row_l;
    const int col_l = t - row_l * (row_l + 1) / 2;
    bi = col_l;
    bj = row_l;
}

// ============================================================================
// Step 1A: Fused Nesterov Momentum Update + Frobenius Norm^2 (Zero Host Sync)
// ============================================================================

template <bool kNesterov>
__global__ void sm120_ns_nesterov_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ grad_ptr,
    __nv_bfloat16* __restrict__ buf_ptr,
    const float* __restrict__ global_grad_norm_sq,
    float* __restrict__ norm_sq_out,
    float momentum,
    float max_grad_norm,
    int64_t total_numel) {
    const float clip_scale = compute_clip_scale(global_grad_norm_sq, max_grad_norm);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t n_vec8 = total_numel >> 3;
    const uint4* g_vec = reinterpret_cast<const uint4*>(grad_ptr);
    uint4* b_vec = reinterpret_cast<uint4*>(buf_ptr);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    float acc = 0.0f;
    for (; idx < n_vec8; idx += stride) {
        const uint4 vg = g_vec[idx];
        uint4 vb = b_vec[idx];
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
        __nv_bfloat162* bb = reinterpret_cast<__nv_bfloat162*>(&vb);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 fg = __bfloat1622float2(bg[q]);
            const float2 fb = __bfloat1622float2(bb[q]);
            const float gx = fg.x * clip_scale;
            const float gy = fg.y * clip_scale;
            const float bx = fmaf(momentum, fb.x, gx);
            const float by = fmaf(momentum, fb.y, gy);
            bb[q] = __floats2bfloat162_rn(bx, by);
            const float ux = kNesterov ? fmaf(momentum, bx, gx) : bx;
            const float uy = kNesterov ? fmaf(momentum, by, gy) : by;
            acc = fmaf(ux, ux, acc);
            acc = fmaf(uy, uy, acc);
        }
        b_vec[idx] = vb;
    }

    if (blockIdx.x == 0) {
        const int64_t tail = n_vec8 << 3;
        for (int64_t i = tail + tid; i < total_numel; i += blockDim.x) {
            const float g = __bfloat162float(grad_ptr[i]) * clip_scale;
            const float b = fmaf(momentum, __bfloat162float(buf_ptr[i]), g);
            buf_ptr[i] = __float2bfloat16_rn(b);
            const float u = kNesterov ? fmaf(momentum, b, g) : b;
            acc = fmaf(u, u, acc);
        }
    }

    acc = warp_all_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float bsum = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        bsum = warp_all_sum(bsum);
        if (lane == 0) atomicAdd(norm_sq_out, bsum);
    }
}

// Pure Frobenius Norm^2 for standalone sm120_polar_express_bf16
__global__ void sm120_ns_frob_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ g_ptr,
    float* __restrict__ norm_sq_out,
    int64_t total_numel) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t n_vec8 = total_numel >> 3;
    const uint4* g_vec = reinterpret_cast<const uint4*>(g_ptr);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

    float acc = 0.0f;
    for (; idx < n_vec8; idx += stride) {
        const uint4 vg = g_vec[idx];
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 fg = __bfloat1622float2(bg[q]);
            acc = fmaf(fg.x, fg.x, acc);
            acc = fmaf(fg.y, fg.y, acc);
        }
    }
    if (blockIdx.x == 0) {
        const int64_t tail = n_vec8 << 3;
        for (int64_t i = tail + tid; i < total_numel; i += blockDim.x) {
            const float f = __bfloat162float(g_ptr[i]);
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
        if (lane == 0) atomicAdd(norm_sq_out, bsum);
    }
}

// ============================================================================
// Step 1B: Scale & Pack into Contiguous Zero-Padded FP16 X_0 [M_pad, N_pad]
//          (with coalesced 32x33 SMEM transpose when rows > cols)
// ============================================================================

// Mode 0: pure G -> X_0; Mode 1: buf -> X_0 (plain momentum); Mode 2: clip*g + m*buf -> X_0 (Nesterov)
template <int kMode>
__device__ __forceinline__ float load_u_elem(
    const __nv_bfloat16* g_ptr,
    const __nv_bfloat16* b_ptr,
    int64_t idx,
    float clip_scale,
    float momentum) {
    if constexpr (kMode == 0) {
        return __bfloat162float(g_ptr[idx]);
    } else if constexpr (kMode == 1) {
        return __bfloat162float(b_ptr[idx]);
    } else {
        const float g = __bfloat162float(g_ptr[idx]) * clip_scale;
        const float b = __bfloat162float(b_ptr[idx]);
        return fmaf(momentum, b, g);
    }
}

// Non-transposed pack: rows <= cols -> M = rows, N = cols
template <int kMode>
__global__ void sm120_ns_pack_x0_rowmajor_kernel(
    const __nv_bfloat16* __restrict__ g_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ norm_sq_ptr,
    const float* __restrict__ global_grad_norm_sq,
    __half* __restrict__ x0_ptr,
    float momentum,
    float max_grad_norm,
    float eps,
    int M, int N, int M_pad, int N_pad) {
    const float clip_scale = (kMode == 2) ? compute_clip_scale(global_grad_norm_sq, max_grad_norm) : 1.0f;
    const float inv_norm = kScaleX / (sqrtf(*norm_sq_ptr) + eps);

    const int n_vec8 = N_pad >> 3;
    const int64_t total_vec8 = static_cast<int64_t>(M_pad) * n_vec8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint4* x0_v = reinterpret_cast<uint4*>(x0_ptr);
    const bool n_aligned8 = ((N & 7) == 0);

    for (; v < total_vec8; v += stride) {
        const int r = static_cast<int>(v / n_vec8);
        const int c8 = static_cast<int>(v - static_cast<int64_t>(r) * n_vec8) << 3;
        if (r >= M || c8 >= N) {
            x0_v[v] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const int64_t base = static_cast<int64_t>(r) * N + c8;
        if (n_aligned8) {
            uint4 out_v;
            __half2* oh = reinterpret_cast<__half2*>(&out_v);
            if constexpr (kMode == 0) {
                const uint4 vg = *reinterpret_cast<const uint4*>(g_ptr + base);
                const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f = __bfloat1622float2(bg[q]);
                    oh[q] = __floats2half2_rn(f.x * inv_norm, f.y * inv_norm);
                }
            } else if constexpr (kMode == 1) {
                const uint4 vb = *reinterpret_cast<const uint4*>(b_ptr + base);
                const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&vb);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f = __bfloat1622float2(bb[q]);
                    oh[q] = __floats2half2_rn(f.x * inv_norm, f.y * inv_norm);
                }
            } else {
                const uint4 vg = *reinterpret_cast<const uint4*>(g_ptr + base);
                const uint4 vb = *reinterpret_cast<const uint4*>(b_ptr + base);
                const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
                const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&vb);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 fg = __bfloat1622float2(bg[q]);
                    const float2 fb = __bfloat1622float2(bb[q]);
                    const float ux = fmaf(momentum, fb.x, fg.x * clip_scale);
                    const float uy = fmaf(momentum, fb.y, fg.y * clip_scale);
                    oh[q] = __floats2half2_rn(ux * inv_norm, uy * inv_norm);
                }
            }
            x0_v[v] = out_v;
        } else {
            __half th[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (c8 + e < N) {
                    const float u = load_u_elem<kMode>(g_ptr, b_ptr, base + e, clip_scale, momentum);
                    th[e] = __float2half_rn(u * inv_norm);
                } else {
                    th[e] = __float2half_rn(0.0f);
                }
            }
            x0_v[v] = *reinterpret_cast<const uint4*>(th);
        }
    }
}

// Transposed pack: rows > cols -> M = cols, N = rows. Coalesced 32x33 SMEM transpose!
template <int kMode>
__global__ void sm120_ns_pack_x0_transposed_kernel(
    const __nv_bfloat16* __restrict__ g_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ norm_sq_ptr,
    const float* __restrict__ global_grad_norm_sq,
    __half* __restrict__ x0_ptr,
    float momentum,
    float max_grad_norm,
    float eps,
    int M, int N, int M_pad, int N_pad) {
    // Original layout: [rows=N, cols=M]; Target X_0 layout: [M_pad, N_pad]
    const float clip_scale = (kMode == 2) ? compute_clip_scale(global_grad_norm_sq, max_grad_norm) : 1.0f;
    const float inv_norm = kScaleX / (sqrtf(*norm_sq_ptr) + eps);

    __shared__ __half sT[32][33];
    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int m0 = blockIdx.x * 32;  // orig_c0
    const int n0 = blockIdx.y * 32;  // orig_r0

    const int orig_c = m0 + tx;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r_loc = ty + k * 8;
        const int orig_r = n0 + r_loc;
        __half val = __float2half_rn(0.0f);
        if (orig_r < N && orig_c < M) {
            const float u = load_u_elem<kMode>(
                g_ptr, b_ptr, static_cast<int64_t>(orig_r) * M + orig_c, clip_scale, momentum);
            val = __float2half_rn(u * inv_norm);
        }
        sT[r_loc][tx] = val;
    }
    __syncthreads();

    const int out_n = n0 + tx;
    if (out_n < N_pad) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int m_loc = ty + k * 8;
            const int out_m = m0 + m_loc;
            if (out_m < M_pad) {
                x0_ptr[static_cast<int64_t>(out_m) * N_pad + out_n] = sT[tx][m_loc];
            }
        }
    }
}

// ============================================================================
// Step 2A & 2B: Symmetric Upper-Triangle 502-TF FP16-MMA SYRK & Fused GramPoly
//   - kFusedGramPoly == false: A_hat [M, M] = kSyrkOutScale * (X [M, K] @ X^T [K, M])
//   - kFusedGramPoly == true:  B_hat [M, M] = beta_eff * A_hat + gamma_eff * (A_hat @ A_hat^T)
//   Computes ONLY upper triangle tiles (bi <= bj) and mirrors coalesced via SMEM!
// ============================================================================

template <int kBM, int kBK, int kWarpsM, int kWarpsN, int kMinBlocks, bool kFusedGramPoly>
__global__ void __launch_bounds__(kWarpsM * kWarpsN * 32, kMinBlocks)
sm120_ns_syrk_f16_kernel(
    const __half* __restrict__ in_ptr,   // [M_pad, K_pad] (X_tilde or A_hat)
    __half* __restrict__ out_ptr,        // [M_pad, M_pad] (A_hat or B_hat)
    int M, int M_pad, int K_pad,
    float scale_a,   // SYRK: kSyrkOutScale; GramPoly: beta_eff = b_k * (s_B / s_A)
    float scale_aa)  // SYRK: unused;        GramPoly: gamma_eff = c_k * (s_B / s_A^2)
{
    constexpr int kWarps = kWarpsM * kWarpsN;
    constexpr int kThreads = kWarps * 32;
    constexpr int kWarpM = kBM / kWarpsM;
    constexpr int kWarpN = kBM / kWarpsN;
    constexpr int kMT = kWarpM / 16;
    constexpr int kNT = kWarpN / 8;
    constexpr int kVecPerRow = kBK / 8;
    constexpr int kTileVecs = kBM * kVecPerRow;
    static_assert(kTileVecs % kThreads == 0, "kTileVecs must divide kThreads");
    static_assert((kNT & 1) == 0, "kNT must be even for ldmatrix.x4 on B");

    int bi = 0, bj = 0;
    decode_upper_tri(static_cast<int>(blockIdx.x), bi, bj);
    const int m0 = bi * kBM;
    const int n0 = bj * kBM;
    if (m0 >= M_pad || n0 >= M_pad) return;
    const bool is_diag = (bi == bj);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t_in_g = lane & 3;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;

    extern __shared__ uint8_t smem_raw[];
    __half* sA_base = reinterpret_cast<__half*>(smem_raw);
    __half* sB_base = sA_base + 2 * (kBM * kBK);

    uint32_t h_acc[kMT][kNT][2];
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            h_acc[mt][nt][0] = 0u;
            h_acc[mt][nt][1] = 0u;
        }
    }

    auto issue_load = [&](int buf, int k0) {
        __half* sA = sA_base + buf * (kBM * kBK);
        __half* sB = sB_base + buf * (kBM * kBK);
        #pragma unroll
        for (int i = 0; i < (kTileVecs / kThreads); ++i) {
            const int idx = tid + i * kThreads;
            const int r = idx / kVecPerRow;
            const int c8 = (idx % kVecPerRow) * 8;
            const int sw_c = swizzle_col_stride_f16<kBK>(r, c8);
            const bool a_ok = (m0 + r < M_pad);
            cp_async_cg_16_pred(
                &sA[r * kBK + sw_c],
                &in_ptr[static_cast<int64_t>(m0 + r) * K_pad + k0 + c8],
                a_ok);
        }
        if (!is_diag) {
            #pragma unroll
            for (int i = 0; i < (kTileVecs / kThreads); ++i) {
                const int idx = tid + i * kThreads;
                const int r = idx / kVecPerRow;
                const int c8 = (idx % kVecPerRow) * 8;
                const int sw_c = swizzle_col_stride_f16<kBK>(r, c8);
                const bool b_ok = (n0 + r < M_pad);
                cp_async_cg_16_pred(
                    &sB[r * kBK + sw_c],
                    &in_ptr[static_cast<int64_t>(n0 + r) * K_pad + k0 + c8],
                    b_ok);
            }
        }
        cp_async_commit();
    };

    const int n_k_tiles = K_pad / kBK;
    if (n_k_tiles > 0) issue_load(0, 0);

    const int ld_col8 = (lane >> 4) << 3;
    const int lr16 = lane & 15;

    for (int kt = 0; kt < n_k_tiles; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < n_k_tiles) {
            issue_load(cur ^ 1, (kt + 1) * kBK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const __half* src_a = sA_base + cur * (kBM * kBK);
        const __half* src_b = is_diag ? src_a : (sB_base + cur * (kBM * kBK));

        constexpr int kSteps = kBK / 16;
        #pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int ks = s * 16;
            uint32_t a_reg[kMT][4];
            uint32_t b_reg[kNT][2];
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                const int ar = (warp_m * kMT + mt) * 16 + lr16;
                ldmatrix_x4(
                    a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                    &src_a[ar * kBK + swizzle_col_stride_f16<kBK>(ar, ks + ld_col8)]);
            }
            #pragma unroll
            for (int np = 0; np < (kNT / 2); ++np) {
                const int br = (warp_n * (kNT / 2) + np) * 16 + lr16;
                uint32_t r0, r1, r2, r3;
                ldmatrix_x4(
                    r0, r1, r2, r3,
                    &src_b[br * kBK + swizzle_col_stride_f16<kBK>(br, ks + ld_col8)]);
                b_reg[2 * np][0] = r0;
                b_reg[2 * np][1] = r2;
                b_reg[2 * np + 1][0] = r1;
                b_reg[2 * np + 1][1] = r3;
            }
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    mma_m16n8k16_f16(
                        h_acc[mt][nt][0], h_acc[mt][nt][1],
                        a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                        b_reg[nt][0], b_reg[nt][1],
                        h_acc[mt][nt][0], h_acc[mt][nt][1]);
                }
            }
        }
        __syncthreads();
    }

    // Reuse SMEM as bank-conflict-free staging tile sOut[kBM][kBM + 8]
    // (128 * 136 * 2 = 34,816 B < 65,536 B; 64 * 72 * 2 = 9,216 B < 32,768 B)
    constexpr int kOutStride = kBM + 8;
    __half* sOut = reinterpret_cast<__half*>(smem_raw);

    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int r0_loc = (warp_m * kMT + mt) * 16 + group;
        const int r1_loc = r0_loc + 8;
        const int r0_g = m0 + r0_loc;
        const int r1_g = m0 + r1_loc;
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int c0_loc = (warp_n * kNT + nt) * 8 + t_in_g * 2;
            const int c0_g = n0 + c0_loc;

            const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&h_acc[mt][nt][0]));
            const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&h_acc[mt][nt][1]));

            float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
            if constexpr (!kFusedGramPoly) {
                o00 = (r0_g < M && c0_g < M) ? (scale_a * q0.x) : 0.0f;
                o01 = (r0_g < M && c0_g + 1 < M) ? (scale_a * q0.y) : 0.0f;
                o10 = (r1_g < M && c0_g < M) ? (scale_a * q1.x) : 0.0f;
                o11 = (r1_g < M && c0_g + 1 < M) ? (scale_a * q1.y) : 0.0f;
            } else {
                float2 a0 = make_float2(0.0f, 0.0f);
                float2 a1 = make_float2(0.0f, 0.0f);
                if (r0_g < M && c0_g < M_pad) {
                    const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(
                        &in_ptr[static_cast<int64_t>(r0_g) * M_pad + c0_g]);
                    a0 = __half22float2(*reinterpret_cast<const __half2*>(&raw0));
                }
                if (r1_g < M && c0_g < M_pad) {
                    const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(
                        &in_ptr[static_cast<int64_t>(r1_g) * M_pad + c0_g]);
                    a1 = __half22float2(*reinterpret_cast<const __half2*>(&raw1));
                }
                o00 = (r0_g < M && c0_g < M) ? fmaf(scale_a, a0.x, scale_aa * q0.x) : 0.0f;
                o01 = (r0_g < M && c0_g + 1 < M) ? fmaf(scale_a, a0.y, scale_aa * q0.y) : 0.0f;
                o10 = (r1_g < M && c0_g < M) ? fmaf(scale_a, a1.x, scale_aa * q1.x) : 0.0f;
                o11 = (r1_g < M && c0_g + 1 < M) ? fmaf(scale_a, a1.y, scale_aa * q1.y) : 0.0f;
            }

            *reinterpret_cast<uint32_t*>(&sOut[r0_loc * kOutStride + c0_loc]) = pack_fp16_u32(o00, o01);
            *reinterpret_cast<uint32_t*>(&sOut[r1_loc * kOutStride + c0_loc]) = pack_fp16_u32(o10, o11);
        }
    }
    __syncthreads();

    // Coalesced 128-bit uint4 store of upper-triangle tile out[m0.., n0..]
    constexpr int kOutVecsPerRow = kBM / 8;
    constexpr int kTotalOutVecs = kBM * kOutVecsPerRow;
    for (int idx = tid; idx < kTotalOutVecs; idx += kThreads) {
        const int r = idx / kOutVecsPerRow;
        const int c8 = (idx % kOutVecsPerRow) * 8;
        if (m0 + r < M_pad && n0 + c8 < M_pad) {
            if (is_diag) {
                // Bit-exact symmetrization on diagonal tiles
                __half sym[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float v0 = __half2float(sOut[r * kOutStride + c8 + e]);
                    const float v1 = __half2float(sOut[(c8 + e) * kOutStride + r]);
                    sym[e] = __float2half_rn(0.5f * (v0 + v1));
                }
                *reinterpret_cast<uint4*>(&out_ptr[static_cast<int64_t>(m0 + r) * M_pad + n0 + c8]) =
                    *reinterpret_cast<const uint4*>(sym);
            } else {
                *reinterpret_cast<uint4*>(&out_ptr[static_cast<int64_t>(m0 + r) * M_pad + n0 + c8]) =
                    *reinterpret_cast<const uint4*>(&sOut[r * kOutStride + c8]);
            }
        }
    }

    // Coalesced 128-bit uint4 mirrored store of lower-triangle tile out[n0.., m0..]
    if (!is_diag) {
        for (int idx = tid; idx < kTotalOutVecs; idx += kThreads) {
            const int r = idx / kOutVecsPerRow;   // row in mirrored tile (n0 + r)
            const int c8 = (idx % kOutVecsPerRow) * 8;  // col in mirrored tile (m0 + c8..c8+7)
            if (n0 + r < M_pad && m0 + c8 < M_pad) {
                __half tr[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    tr[e] = sOut[(c8 + e) * kOutStride + r];
                }
                *reinterpret_cast<uint4*>(&out_ptr[static_cast<int64_t>(n0 + r) * M_pad + m0 + c8]) =
                    *reinterpret_cast<const uint4*>(tr);
            }
        }
    }
}

// ============================================================================
// Step 2C: Wide-Tile 502-TF FP16-MMA Update-X
//   X_next [M_pad, N_pad] = a_k * X + kInvScaleB * (B_hat [M_pad, M_pad] @ X [M_pad, N_pad])
//   Fuses (+ a_k * X) directly in the epilogue (zero extra HBM pass)!
// ============================================================================

template <int kBM, int kBN, int kBK, int kWarpsM, int kWarpsN, int kMinBlocks>
__global__ void __launch_bounds__(kWarpsM * kWarpsN * 32, kMinBlocks)
sm120_ns_update_x_f16_kernel(
    const __half* __restrict__ b_ptr,       // [M_pad, M_pad] B_hat
    const __half* __restrict__ x_ptr,       // [M_pad, N_pad] X_tilde
    __half* __restrict__ x_next_ptr,        // [M_pad, N_pad] X_tilde_next
    int M, int N, int M_pad, int N_pad,
    float a_k,
    float bx_scale) {
    constexpr int kWarps = kWarpsM * kWarpsN;
    constexpr int kThreads = kWarps * 32;
    constexpr int kWarpM = kBM / kWarpsM;
    constexpr int kWarpN = kBN / kWarpsN;
    constexpr int kMT = kWarpM / 16;
    constexpr int kNT = kWarpN / 8;
    constexpr int kBVecPerRow = kBK / 8;
    constexpr int kXVecPerRow = kBN / 8;
    constexpr int kBVecs = kBM * kBVecPerRow;
    constexpr int kXVecs = kBK * kXVecPerRow;
    static_assert(kBVecs % kThreads == 0, "kBVecs must divide kThreads");
    static_assert(kXVecs % kThreads == 0, "kXVecs must divide kThreads");
    static_assert((kNT & 1) == 0, "kNT must be even for ldmatrix.x4.trans on X");

    const int m0 = blockIdx.x * kBM;
    const int n0 = blockIdx.y * kBN;
    if (m0 >= M_pad || n0 >= N_pad) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t_in_g = lane & 3;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;

    extern __shared__ uint8_t smem_raw[];
    __half* sB_base = reinterpret_cast<__half*>(smem_raw);
    __half* sX_base = sB_base + 2 * (kBM * kBK);

    uint32_t h_acc[kMT][kNT][2];
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            h_acc[mt][nt][0] = 0u;
            h_acc[mt][nt][1] = 0u;
        }
    }

    auto issue_load = [&](int buf, int k0) {
        __half* sB = sB_base + buf * (kBM * kBK);
        __half* sX = sX_base + buf * (kBK * kBN);
        #pragma unroll
        for (int i = 0; i < (kBVecs / kThreads); ++i) {
            const int idx = tid + i * kThreads;
            const int r = idx / kBVecPerRow;
            const int c8 = (idx % kBVecPerRow) * 8;
            const int sw_c = swizzle_col_stride_f16<kBK>(r, c8);
            const bool b_ok = (m0 + r < M_pad);
            cp_async_cg_16_pred(
                &sB[r * kBK + sw_c],
                &b_ptr[static_cast<int64_t>(m0 + r) * M_pad + k0 + c8],
                b_ok);
        }
        #pragma unroll
        for (int i = 0; i < (kXVecs / kThreads); ++i) {
            const int idx = tid + i * kThreads;
            const int r = idx / kXVecPerRow;
            const int c8 = (idx % kXVecPerRow) * 8;
            const int sw_c = swizzle_col_stride_f16<kBN>(r, c8);
            const bool x_ok = (k0 + r < M_pad) && (n0 + c8 < N_pad);
            cp_async_cg_16_pred(
                &sX[r * kBN + sw_c],
                &x_ptr[static_cast<int64_t>(k0 + r) * N_pad + n0 + c8],
                x_ok);
        }
        cp_async_commit();
    };

    const int n_k_tiles = M_pad / kBK;
    if (n_k_tiles > 0) issue_load(0, 0);

    const int ld_col8 = (lane >> 4) << 3;
    const int lr16 = lane & 15;

    for (int kt = 0; kt < n_k_tiles; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < n_k_tiles) {
            issue_load(cur ^ 1, (kt + 1) * kBK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const __half* sB = sB_base + cur * (kBM * kBK);
        const __half* sX = sX_base + cur * (kBK * kBN);

        constexpr int kSteps = kBK / 16;
        #pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int ks = s * 16;
            const int xr = ks + lr16;
            uint32_t a_reg[kMT][4];
            uint32_t b_reg[kNT][2];
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                const int ar = (warp_m * kMT + mt) * 16 + lr16;
                ldmatrix_x4(
                    a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                    &sB[ar * kBK + swizzle_col_stride_f16<kBK>(ar, ks + ld_col8)]);
            }
            #pragma unroll
            for (int np = 0; np < (kNT / 2); ++np) {
                const int xc8 = (warp_n * (kNT / 2) + np) * 16 + ld_col8;
                ldmatrix_x4_trans(
                    b_reg[2 * np][0], b_reg[2 * np][1],
                    b_reg[2 * np + 1][0], b_reg[2 * np + 1][1],
                    &sX[xr * kBN + swizzle_col_stride_f16<kBN>(xr, xc8)]);
            }
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    mma_m16n8k16_f16(
                        h_acc[mt][nt][0], h_acc[mt][nt][1],
                        a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                        b_reg[nt][0], b_reg[nt][1],
                        h_acc[mt][nt][0], h_acc[mt][nt][1]);
                }
            }
        }
        __syncthreads();
    }

    // Fused epilogue: X_next = a_k * X + bx_scale * (B_hat @ X)
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int row0 = m0 + (warp_m * kMT + mt) * 16 + group;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int col0 = n0 + (warp_n * kNT + nt) * 8 + t_in_g * 2;
            if (col0 < N_pad) {
                if (row0 < M_pad) {
                    uint32_t out0 = 0u;
                    if (row0 < M && col0 < N) {
                        const uint32_t xraw = *reinterpret_cast<const uint32_t*>(
                            &x_ptr[static_cast<int64_t>(row0) * N_pad + col0]);
                        const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&xraw));
                        const float2 bxf = __half22float2(*reinterpret_cast<const __half2*>(&h_acc[mt][nt][0]));
                        const float v0 = fmaf(a_k, xf.x, bx_scale * bxf.x);
                        const float v1 = (col0 + 1 < N) ? fmaf(a_k, xf.y, bx_scale * bxf.y) : 0.0f;
                        out0 = pack_fp16_u32(v0, v1);
                    }
                    *reinterpret_cast<uint32_t*>(&x_next_ptr[static_cast<int64_t>(row0) * N_pad + col0]) = out0;
                }
                if (row1 < M_pad) {
                    uint32_t out1 = 0u;
                    if (row1 < M && col0 < N) {
                        const uint32_t xraw = *reinterpret_cast<const uint32_t*>(
                            &x_ptr[static_cast<int64_t>(row1) * N_pad + col0]);
                        const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&xraw));
                        const float2 bxf = __half22float2(*reinterpret_cast<const __half2*>(&h_acc[mt][nt][1]));
                        const float v0 = fmaf(a_k, xf.x, bx_scale * bxf.x);
                        const float v1 = (col0 + 1 < N) ? fmaf(a_k, xf.y, bx_scale * bxf.y) : 0.0f;
                        out1 = pack_fp16_u32(v0, v1);
                    }
                    *reinterpret_cast<uint32_t*>(&x_next_ptr[static_cast<int64_t>(row1) * N_pad + col0]) = out1;
                }
            }
        }
    }
}

// ============================================================================
// Step 3: Fused Param Update (Decoupled WD + RMS Scale) / Standalone Unpack
// ============================================================================

template <bool kZeroGrad>
__global__ void sm120_ns_param_update_rowmajor_kernel(
    __nv_bfloat16* __restrict__ param_ptr,
    __nv_bfloat16* __restrict__ grad_ptr,
    const __half* __restrict__ x_final_ptr,
    float decay_factor,
    float step_scale,
    int M, int N, int N_pad) {
    const int n_vec8 = N >> 3;
    const int64_t total_vec8 = static_cast<int64_t>(M) * n_vec8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool n_aligned8 = ((N & 7) == 0);

    if (n_aligned8) {
        uint4* p_v = reinterpret_cast<uint4*>(param_ptr);
        uint4* g_v = reinterpret_cast<uint4*>(grad_ptr);
        const int x_vec8 = N_pad >> 3;
        const uint4* x_v = reinterpret_cast<const uint4*>(x_final_ptr);
        for (; v < total_vec8; v += stride) {
            const int r = static_cast<int>(v / n_vec8);
            const int c8 = static_cast<int>(v - static_cast<int64_t>(r) * n_vec8);
            uint4 vp = p_v[v];
            const uint4 vx = x_v[static_cast<int64_t>(r) * x_vec8 + c8];
            __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&vp);
            const __half2* hx = reinterpret_cast<const __half2*>(&vx);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 fp = __bfloat1622float2(bp[q]);
                const float2 fx = __half22float2(hx[q]);
                bp[q] = __floats2bfloat162_rn(
                    fmaf(decay_factor, fp.x, -step_scale * fx.x),
                    fmaf(decay_factor, fp.y, -step_scale * fx.y));
            }
            p_v[v] = vp;
            if constexpr (kZeroGrad) {
                g_v[v] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }

    const int64_t total = static_cast<int64_t>(M) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int r = static_cast<int>(idx / N);
        const int c = static_cast<int>(idx - static_cast<int64_t>(r) * N);
        const float p = __bfloat162float(param_ptr[idx]);
        const float x = __half2float(x_final_ptr[static_cast<int64_t>(r) * N_pad + c]);
        param_ptr[idx] = __float2bfloat16_rn(fmaf(decay_factor, p, -step_scale * x));
        if constexpr (kZeroGrad) {
            grad_ptr[idx] = __float2bfloat16_rn(0.0f);
        }
    }
}

template <bool kZeroGrad>
__global__ void sm120_ns_param_update_transposed_kernel(
    __nv_bfloat16* __restrict__ param_ptr,  // [rows=N, cols=M]
    __nv_bfloat16* __restrict__ grad_ptr,   // [rows=N, cols=M]
    const __half* __restrict__ x_final_ptr, // [M_pad, N_pad]
    float decay_factor,
    float step_scale,
    int M, int N, int N_pad) {
    __shared__ __half sT[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m0 = blockIdx.x * 32;  // orig_c0
    const int n0 = blockIdx.y * 32;  // orig_r0

    const int in_n = n0 + tx;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int m_loc = ty + k * 8;
        const int in_m = m0 + m_loc;
        __half val = __float2half_rn(0.0f);
        if (in_m < M && in_n < N) {
            val = x_final_ptr[static_cast<int64_t>(in_m) * N_pad + in_n];
        }
        sT[m_loc][tx] = val;
    }
    __syncthreads();

    const int orig_c = m0 + tx;
    if (orig_c < M) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n_loc = ty + k * 8;
            const int orig_r = n0 + n_loc;
            if (orig_r < N) {
                const int64_t idx = static_cast<int64_t>(orig_r) * M + orig_c;
                const float p = __bfloat162float(param_ptr[idx]);
                const float x = __half2float(sT[tx][n_loc]);
                param_ptr[idx] = __float2bfloat16_rn(fmaf(decay_factor, p, -step_scale * x));
                if constexpr (kZeroGrad) {
                    grad_ptr[idx] = __float2bfloat16_rn(0.0f);
                }
            }
        }
    }
}

// Standalone unpack: out [rows, cols] = kInvScaleX * X_final
__global__ void sm120_ns_unpack_bf16_rowmajor_kernel(
    const __half* __restrict__ x_final_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int M, int N, int N_pad) {
    const int n_vec8 = N >> 3;
    const int64_t total_vec8 = static_cast<int64_t>(M) * n_vec8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool n_aligned8 = ((N & 7) == 0);

    if (n_aligned8) {
        const int x_vec8 = N_pad >> 3;
        const uint4* x_v = reinterpret_cast<const uint4*>(x_final_ptr);
        uint4* o_v = reinterpret_cast<uint4*>(out_ptr);
        for (; v < total_vec8; v += stride) {
            const int r = static_cast<int>(v / n_vec8);
            const int c8 = static_cast<int>(v - static_cast<int64_t>(r) * n_vec8);
            const uint4 vx = x_v[static_cast<int64_t>(r) * x_vec8 + c8];
            uint4 vo;
            const __half2* hx = reinterpret_cast<const __half2*>(&vx);
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vo);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 fx = __half22float2(hx[q]);
                bo[q] = __floats2bfloat162_rn(fx.x * kInvScaleX, fx.y * kInvScaleX);
            }
            o_v[v] = vo;
        }
        return;
    }

    const int64_t total = static_cast<int64_t>(M) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int r = static_cast<int>(idx / N);
        const int c = static_cast<int>(idx - static_cast<int64_t>(r) * N);
        const float x = __half2float(x_final_ptr[static_cast<int64_t>(r) * N_pad + c]);
        out_ptr[idx] = __float2bfloat16_rn(x * kInvScaleX);
    }
}

__global__ void sm120_ns_unpack_bf16_transposed_kernel(
    const __half* __restrict__ x_final_ptr,  // [M_pad, N_pad]
    __nv_bfloat16* __restrict__ out_ptr,     // [rows=N, cols=M]
    int M, int N, int N_pad) {
    __shared__ __half sT[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m0 = blockIdx.x * 32;
    const int n0 = blockIdx.y * 32;

    const int in_n = n0 + tx;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int m_loc = ty + k * 8;
        const int in_m = m0 + m_loc;
        __half val = __float2half_rn(0.0f);
        if (in_m < M && in_n < N) {
            val = x_final_ptr[static_cast<int64_t>(in_m) * N_pad + in_n];
        }
        sT[m_loc][tx] = val;
    }
    __syncthreads();

    const int orig_c = m0 + tx;
    if (orig_c < M) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n_loc = ty + k * 8;
            const int orig_r = n0 + n_loc;
            if (orig_r < N) {
                const float x = __half2float(sT[tx][n_loc]);
                out_ptr[static_cast<int64_t>(orig_r) * M + orig_c] =
                    __float2bfloat16_rn(x * kInvScaleX);
            }
        }
    }
}

// ============================================================================
// Host Launch Helpers & Scratch Sizing
// ============================================================================

inline int64_t scratch_bytes(int32_t M_max, int32_t N_max) {
    if (M_max <= 0 || N_max <= 0) return kAlignBytes;
    const int32_t M = (M_max <= N_max) ? M_max : N_max;
    const int32_t N = (M_max <= N_max) ? N_max : M_max;
    const int64_t Mp = align_up_i64(M, kPadMultiple);
    const int64_t Np = align_up_i64(N, kPadMultiple);
    const int64_t x_b = align_up_i64(Mp * Np * static_cast<int64_t>(sizeof(__half)), kAlignBytes);
    const int64_t a_b = align_up_i64(Mp * Mp * static_cast<int64_t>(sizeof(__half)), kAlignBytes);
    return 2 * x_b + 2 * a_b + kAlignBytes;
}

inline cudaError_t ensure_smem_attrs() {
    static bool initialized = false;
    if (initialized) return cudaSuccess;
    cudaError_t err;
    err = cudaFuncSetAttribute(
        sm120_ns_syrk_f16_kernel<128, 64, 2, 2, 1, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        65536);
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        sm120_ns_syrk_f16_kernel<128, 64, 2, 2, 1, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        65536);
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        sm120_ns_update_x_f16_kernel<128, 128, 64, 2, 2, 1>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        65536);
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        sm120_ns_update_x_f16_kernel<64, 128, 64, 2, 2, 2>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        49152);
    if (err != cudaSuccess) return err;
    initialized = true;
    return cudaSuccess;
}

inline void resolve_coeffs(
    int32_t steps,
    const float* coeffs_abc,
    float out_abc[kMaxSteps][3]) {
    for (int s = 0; s < steps; ++s) {
        if (coeffs_abc != nullptr) {
            out_abc[s][0] = coeffs_abc[3 * s + 0];
            out_abc[s][1] = coeffs_abc[3 * s + 1];
            out_abc[s][2] = coeffs_abc[3 * s + 2];
        } else if (steps == 3) {
            out_abc[s][0] = kDefaultPE3[s][0];
            out_abc[s][1] = kDefaultPE3[s][1];
            out_abc[s][2] = kDefaultPE3[s][2];
        } else if (steps == 5) {
            out_abc[s][0] = kDefaultPE5[s][0];
            out_abc[s][1] = kDefaultPE5[s][1];
            out_abc[s][2] = kDefaultPE5[s][2];
        } else {
            out_abc[s][0] = kClassicMuonQuintic[0];
            out_abc[s][1] = kClassicMuonQuintic[1];
            out_abc[s][2] = kClassicMuonQuintic[2];
        }
    }
}

// Run K compiled SM120 502-TF FP16-MMA Newton-Schulz / Polar Express iterations
// starting from X_buf[0] [M_pad, N_pad], returning pointer to final X_buf[steps & 1].
inline cudaError_t run_ns_iterations(
    __half* x0_buf,
    __half* x1_buf,
    __half* a_buf,
    __half* b_buf,
    int32_t M,
    int32_t N,
    int32_t M_pad,
    int32_t N_pad,
    int32_t steps,
    const float coeffs[kMaxSteps][3],
    cudaStream_t stream,
    __half** x_final_out) {
    cudaError_t err = ensure_smem_attrs();
    if (err != cudaSuccess) return err;

    __half* x_cur = x0_buf;
    __half* x_nxt = x1_buf;
    const bool use_wide = (M_pad > 1024);

    for (int s = 0; s < steps; ++s) {
        const float a_k = coeffs[s][0];
        const float b_k = coeffs[s][1];
        const float c_k = coeffs[s][2];
        const float beta_eff = b_k * kGramBetaScale;
        const float gamma_eff = c_k * kGramGammaScale;

        // 2A: SYRK A_hat = kSyrkOutScale * (X_cur @ X_cur^T) (upper triangle + mirror)
        // 2B: GramPoly B_hat = beta_eff * A_hat + gamma_eff * (A_hat @ A_hat^T) (upper triangle + mirror)
        if (use_wide) {
            const int n_tiles = (M_pad + 127) / 128;
            const int num_tri = n_tiles * (n_tiles + 1) / 2;
            constexpr size_t smem_syrk = 2 * (128 * 64 + 128 * 64) * sizeof(__half);
            sm120_ns_syrk_f16_kernel<128, 64, 2, 2, 1, false><<<num_tri, 128, smem_syrk, stream>>>(
                x_cur, a_buf, M, M_pad, N_pad, kSyrkOutScale, 0.0f);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sm120_ns_syrk_f16_kernel<128, 64, 2, 2, 1, true><<<num_tri, 128, smem_syrk, stream>>>(
                a_buf, b_buf, M, M_pad, M_pad, beta_eff, gamma_eff);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            // 2C: UpdateX X_nxt = a_k * X_cur + kInvScaleB * (B_hat @ X_cur)
            const dim3 grid_u((M_pad + 127) / 128, (N_pad + 127) / 128);
            constexpr size_t smem_u = 2 * (128 * 64 + 64 * 128) * sizeof(__half);
            sm120_ns_update_x_f16_kernel<128, 128, 64, 2, 2, 1><<<grid_u, 128, smem_u, stream>>>(
                b_buf, x_cur, x_nxt, M, N, M_pad, N_pad, a_k, kInvScaleB);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        } else {
            const int n_tiles = (M_pad + 63) / 64;
            const int num_tri = n_tiles * (n_tiles + 1) / 2;
            constexpr size_t smem_syrk = 2 * (64 * 64 + 64 * 64) * sizeof(__half);
            sm120_ns_syrk_f16_kernel<64, 64, 2, 2, 3, false><<<num_tri, 128, smem_syrk, stream>>>(
                x_cur, a_buf, M, M_pad, N_pad, kSyrkOutScale, 0.0f);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            sm120_ns_syrk_f16_kernel<64, 64, 2, 2, 3, true><<<num_tri, 128, smem_syrk, stream>>>(
                a_buf, b_buf, M, M_pad, M_pad, beta_eff, gamma_eff);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            const dim3 grid_u((M_pad + 63) / 64, (N_pad + 127) / 128);
            constexpr size_t smem_u = 2 * (64 * 64 + 64 * 128) * sizeof(__half);
            sm120_ns_update_x_f16_kernel<64, 128, 64, 2, 2, 2><<<grid_u, 128, smem_u, stream>>>(
                b_buf, x_cur, x_nxt, M, N, M_pad, N_pad, a_k, kInvScaleB);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }

        __half* tmp = x_cur;
        x_cur = x_nxt;
        x_nxt = tmp;
    }

    *x_final_out = x_cur;
    return cudaSuccess;
}

// ============================================================================
// Public C++ Entrypoints (wrapped by extern "C" ABI in sm120_draft_kernels.cu)
// ============================================================================

inline cudaError_t launch_polar_express_bf16(
    const __nv_bfloat16* g_ptr,
    __nv_bfloat16* out_ptr,
    void* scratch_ptr,
    int64_t scratch_len,
    int32_t rows,
    int32_t cols,
    int32_t steps,
    const float* coeffs_abc,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return cudaSuccess;
    if (steps <= 0 || steps > kMaxSteps || g_ptr == nullptr || out_ptr == nullptr) {
        return cudaErrorInvalidValue;
    }
    const bool transposed = (rows > cols);
    const int32_t M = transposed ? cols : rows;
    const int32_t N = transposed ? rows : cols;
    const int32_t M_pad = align_up_i32(M, kPadMultiple);
    const int32_t N_pad = align_up_i32(N, kPadMultiple);
    const int64_t need = scratch_bytes(M, N);
    if (scratch_ptr == nullptr || scratch_len < need) {
        return cudaErrorInvalidValue;
    }

    uint8_t* base = reinterpret_cast<uint8_t*>(scratch_ptr);
    const int64_t x_b = align_up_i64(static_cast<int64_t>(M_pad) * N_pad * 2, kAlignBytes);
    const int64_t a_b = align_up_i64(static_cast<int64_t>(M_pad) * M_pad * 2, kAlignBytes);
    __half* x0_buf = reinterpret_cast<__half*>(base);
    __half* x1_buf = reinterpret_cast<__half*>(base + x_b);
    __half* a_buf = reinterpret_cast<__half*>(base + 2 * x_b);
    __half* b_buf = reinterpret_cast<__half*>(base + 2 * x_b + a_b);
    float* norm_sq = reinterpret_cast<float*>(base + 2 * x_b + 2 * a_b);

    cudaError_t err = cudaMemsetAsync(norm_sq, 0, sizeof(float), stream);
    if (err != cudaSuccess) return err;

    const int64_t total_numel = static_cast<int64_t>(rows) * cols;
    int64_t norm_blks = ((total_numel >> 3) + 255) / 256;
    if (norm_blks < 1) norm_blks = 1;
    if (norm_blks > 1024) norm_blks = 1024;
    sm120_ns_frob_norm_bf16_kernel<<<static_cast<unsigned int>(norm_blks), 256, 0, stream>>>(
        g_ptr, norm_sq, total_numel);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (!transposed) {
        int64_t pack_blks = ((static_cast<int64_t>(M_pad) * (N_pad >> 3)) + 255) / 256;
        if (pack_blks < 1) pack_blks = 1;
        if (pack_blks > 1360) pack_blks = 1360;
        sm120_ns_pack_x0_rowmajor_kernel<0><<<static_cast<unsigned int>(pack_blks), 256, 0, stream>>>(
            g_ptr, nullptr, norm_sq, nullptr, x0_buf, 0.0f, 0.0f, eps, M, N, M_pad, N_pad);
    } else {
        const dim3 grid_tr((M_pad + 31) / 32, (N_pad + 31) / 32);
        const dim3 blk_tr(32, 8);
        sm120_ns_pack_x0_transposed_kernel<0><<<grid_tr, blk_tr, 0, stream>>>(
            g_ptr, nullptr, norm_sq, nullptr, x0_buf, 0.0f, 0.0f, eps, M, N, M_pad, N_pad);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    float coeffs[kMaxSteps][3];
    resolve_coeffs(steps, coeffs_abc, coeffs);

    __half* x_final = nullptr;
    err = run_ns_iterations(
        x0_buf, x1_buf, a_buf, b_buf, M, N, M_pad, N_pad, steps, coeffs, stream, &x_final);
    if (err != cudaSuccess) return err;

    if (!transposed) {
        int64_t u_blks = (((N & 7) == 0 ? (total_numel >> 3) : total_numel) + 255) / 256;
        if (u_blks < 1) u_blks = 1;
        if (u_blks > 1360) u_blks = 1360;
        sm120_ns_unpack_bf16_rowmajor_kernel<<<static_cast<unsigned int>(u_blks), 256, 0, stream>>>(
            x_final, out_ptr, M, N, N_pad);
    } else {
        const dim3 grid_tr((M + 31) / 32, (N + 31) / 32);
        const dim3 blk_tr(32, 8);
        sm120_ns_unpack_bf16_transposed_kernel<<<grid_tr, blk_tr, 0, stream>>>(
            x_final, out_ptr, M, N, N_pad);
    }
    return cudaGetLastError();
}

inline cudaError_t launch_fused_muon_ns_step_bf16(
    __nv_bfloat16* param_ptr,
    __nv_bfloat16* grad_ptr,
    __nv_bfloat16* buf_ptr,
    const float* global_grad_norm_sq,
    void* scratch_ptr,
    int64_t scratch_len,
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
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return cudaSuccess;
    if (steps <= 0 || steps > kMaxSteps ||
        param_ptr == nullptr || grad_ptr == nullptr || buf_ptr == nullptr) {
        return cudaErrorInvalidValue;
    }
    const bool transposed = (rows > cols);
    const int32_t M = transposed ? cols : rows;
    const int32_t N = transposed ? rows : cols;
    const int32_t M_pad = align_up_i32(M, kPadMultiple);
    const int32_t N_pad = align_up_i32(N, kPadMultiple);
    const int64_t need = scratch_bytes(M, N);
    if (scratch_ptr == nullptr || scratch_len < need) {
        return cudaErrorInvalidValue;
    }

    uint8_t* base = reinterpret_cast<uint8_t*>(scratch_ptr);
    const int64_t x_b = align_up_i64(static_cast<int64_t>(M_pad) * N_pad * 2, kAlignBytes);
    const int64_t a_b = align_up_i64(static_cast<int64_t>(M_pad) * M_pad * 2, kAlignBytes);
    __half* x0_buf = reinterpret_cast<__half*>(base);
    __half* x1_buf = reinterpret_cast<__half*>(base + x_b);
    __half* a_buf = reinterpret_cast<__half*>(base + 2 * x_b);
    __half* b_buf = reinterpret_cast<__half*>(base + 2 * x_b + a_b);
    float* norm_sq = reinterpret_cast<float*>(base + 2 * x_b + 2 * a_b);

    cudaError_t err = cudaMemsetAsync(norm_sq, 0, sizeof(float), stream);
    if (err != cudaSuccess) return err;

    // Step 1A: Fused Nesterov momentum update + Frobenius norm^2
    const int64_t total_numel = static_cast<int64_t>(rows) * cols;
    int64_t norm_blks = ((total_numel >> 3) + 255) / 256;
    if (norm_blks < 1) norm_blks = 1;
    if (norm_blks > 1024) norm_blks = 1024;
    if (nesterov != 0) {
        sm120_ns_nesterov_norm_bf16_kernel<true><<<static_cast<unsigned int>(norm_blks), 256, 0, stream>>>(
            grad_ptr, buf_ptr, global_grad_norm_sq, norm_sq, momentum, max_grad_norm, total_numel);
    } else {
        sm120_ns_nesterov_norm_bf16_kernel<false><<<static_cast<unsigned int>(norm_blks), 256, 0, stream>>>(
            grad_ptr, buf_ptr, global_grad_norm_sq, norm_sq, momentum, max_grad_norm, total_numel);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    // Step 1B: Scale & pack (with coalesced transpose if rows > cols) into FP16 X_0 [M_pad, N_pad]
    if (!transposed) {
        int64_t pack_blks = ((static_cast<int64_t>(M_pad) * (N_pad >> 3)) + 255) / 256;
        if (pack_blks < 1) pack_blks = 1;
        if (pack_blks > 1360) pack_blks = 1360;
        if (nesterov != 0) {
            sm120_ns_pack_x0_rowmajor_kernel<2><<<static_cast<unsigned int>(pack_blks), 256, 0, stream>>>(
                grad_ptr, buf_ptr, norm_sq, global_grad_norm_sq, x0_buf,
                momentum, max_grad_norm, eps, M, N, M_pad, N_pad);
        } else {
            sm120_ns_pack_x0_rowmajor_kernel<1><<<static_cast<unsigned int>(pack_blks), 256, 0, stream>>>(
                grad_ptr, buf_ptr, norm_sq, global_grad_norm_sq, x0_buf,
                momentum, max_grad_norm, eps, M, N, M_pad, N_pad);
        }
    } else {
        const dim3 grid_tr((M_pad + 31) / 32, (N_pad + 31) / 32);
        const dim3 blk_tr(32, 8);
        if (nesterov != 0) {
            sm120_ns_pack_x0_transposed_kernel<2><<<grid_tr, blk_tr, 0, stream>>>(
                grad_ptr, buf_ptr, norm_sq, global_grad_norm_sq, x0_buf,
                momentum, max_grad_norm, eps, M, N, M_pad, N_pad);
        } else {
            sm120_ns_pack_x0_transposed_kernel<1><<<grid_tr, blk_tr, 0, stream>>>(
                grad_ptr, buf_ptr, norm_sq, global_grad_norm_sq, x0_buf,
                momentum, max_grad_norm, eps, M, N, M_pad, N_pad);
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    // Step 2: K iterations of 502-TF FP16-MMA Polar Express / Newton-Schulz
    float coeffs[kMaxSteps][3];
    resolve_coeffs(steps, coeffs_abc, coeffs);

    __half* x_final = nullptr;
    err = run_ns_iterations(
        x0_buf, x1_buf, a_buf, b_buf, M, N, M_pad, N_pad, steps, coeffs, stream, &x_final);
    if (err != cudaSuccess) return err;

    // Step 3: Fused param update + decoupled weight decay + aspect-ratio RMS scaling
    const float eff_rms = (rms_scale > 0.0f)
        ? rms_scale
        : (sqrtf(fmaxf(1.0f, static_cast<float>(rows) / static_cast<float>(cols))) * 0.2f);
    const float decay_factor = 1.0f - lr * weight_decay;
    const float step_scale = (lr * eff_rms) * kInvScaleX;

    if (!transposed) {
        int64_t u_blks = (((N & 7) == 0 ? (total_numel >> 3) : total_numel) + 255) / 256;
        if (u_blks < 1) u_blks = 1;
        if (u_blks > 1360) u_blks = 1360;
        if (zero_grad_after != 0) {
            sm120_ns_param_update_rowmajor_kernel<true><<<static_cast<unsigned int>(u_blks), 256, 0, stream>>>(
                param_ptr, grad_ptr, x_final, decay_factor, step_scale, M, N, N_pad);
        } else {
            sm120_ns_param_update_rowmajor_kernel<false><<<static_cast<unsigned int>(u_blks), 256, 0, stream>>>(
                param_ptr, grad_ptr, x_final, decay_factor, step_scale, M, N, N_pad);
        }
    } else {
        const dim3 grid_tr((M + 31) / 32, (N + 31) / 32);
        const dim3 blk_tr(32, 8);
        if (zero_grad_after != 0) {
            sm120_ns_param_update_transposed_kernel<true><<<grid_tr, blk_tr, 0, stream>>>(
                param_ptr, grad_ptr, x_final, decay_factor, step_scale, M, N, N_pad);
        } else {
            sm120_ns_param_update_transposed_kernel<false><<<grid_tr, blk_tr, 0, stream>>>(
                param_ptr, grad_ptr, x_final, decay_factor, step_scale, M, N, N_pad);
        }
    }
    return cudaGetLastError();
}

}  // namespace sm120_ns
