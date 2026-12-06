// SPDX-License-Identifier: Apache-2.0
// Whole-Graph Native C++ / CUDA-Graph Executor for Blackwell SM120 (sm_120a).
// Executes an entire MeshIRGraph schedule (Sm120OpDesc[]) in ONE native C++
// call (sm120_graph_run) with unified static GPU arena, zero-copy alias slots,
// static Split-K scratch, typed BlockSplit pack/FA4/mixed-NVFP4 ops, and
// optional native cudaGraphExec_t capture & replay.
// Strictly canonical library dtypes only: BF16, FP8_E4M3, NVFP4, INT8, FP32, INT32/INT64.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sm120_tile_abi.h"

extern "C" {
int64_t sm120_contract_gemm_scratch_bytes(int32_t batch, int32_t M, int32_t N, int32_t K, int32_t ta, int32_t tb, int32_t sym);
int sm120_contract_gemm_bf16_ex(
    const void* A, const void* B, const void* C, void* O, int32_t batch, int32_t M, int32_t N, int32_t K,
    int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo, int64_t ba, int64_t bb, int64_t bc, int64_t bo,
    int32_t ta, int32_t tb, int32_t sym, float alpha, float beta, float softcap, int32_t act,
    void* scratch_ptr, int64_t scratch_bytes, void* stream_ptr);
int sm120_contract_gemm_fp8_e4m3_ex(
    const void* A, const void* B, const void* sa, const void* sb, const void* C, void* O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int32_t sym, float alpha, float beta, float softcap, int32_t act,
    void* scratch_ptr, int64_t scratch_bytes, void* stream_ptr);
int sm120_contract_gemm_fp8_e4m3_way(
    const void* A, const void* B, const void* sa, const void* sb, const void* C, void* O,
    int32_t M, int32_t N, int32_t K, int64_t lda, int64_t ldb, int64_t ldc, int64_t ldo,
    int32_t way_id, int32_t split_k_req, float alpha, float beta, float softcap, int32_t act,
    void* scratch_ptr, int64_t scratch_bytes, void* stream_ptr);
int sm120_polar_express_bf16(
    const void* g_ptr, void* out_ptr, void* scratch_ptr, int64_t scratch_bytes,
    int32_t rows, int32_t cols, int32_t steps, const void* coeffs_abc, float eps, int32_t use_fp8, void* stream_ptr);
int sm120_fused_muon_ns_step_bf16(
    void* param_ptr, void* grad_ptr, void* buf_ptr, const void* global_gnsq,
    void* scratch_ptr, int64_t scratch_bytes, int32_t rows, int32_t cols,
    int32_t steps, const void* coeffs_abc, float lr, float momentum, float weight_decay,
    float rms_scale, float max_grad_norm, float eps, int32_t nesterov, int32_t zero_grad_after, int32_t use_fp8, void* stream_ptr);
int sm120_draft_gather_gqa_fwd_bf16(
    const void* q, const void* kp, const void* vp, const void* kd, const void* vd,
    const void* ci, const void* cv, const void* fb, void* out, void* lse, void* scratch, int64_t scratch_b,
    int64_t qs0, int64_t qs1, int64_t qs2, int64_t qs3, int64_t kps0, int64_t kps1, int64_t vps0, int64_t vps1,
    int64_t kds0, int64_t kds1, int64_t kds2, int64_t vds0, int64_t vds1, int64_t vds2,
    int64_t os0, int64_t os1, int64_t os2, int64_t os3, int64_t ls0, int64_t ls1, int64_t ls2, int64_t ls3,
    int64_t ci_s0, int64_t fb_sb, int64_t fb_sh, float scale, int32_t nb, int32_t h_kv, int32_t G, int32_t blk,
    int32_t D, int32_t k_ctx, int32_t k_base, int32_t k_far, int32_t mm, int32_t sb, int32_t fbm, int32_t ci64, void* stream_ptr);
int sm120_lm_head_topk_ce_bwd_bf16(
    const void* h_ptr, const void* w_ptr, const void* tids_ptr, const void* tprobs_ptr, const void* row_w_ptr,
    void* tok_ce_ptr, void* d_hidden_ptr, void* lse_out_ptr, void* scratch_ptr, int64_t scratch_bytes,
    int32_t N, int32_t D, int32_t V, int32_t K, float softcap, int32_t tids_is_i64, void* stream_ptr);
int sm120_fused_adamw_flat_bf16(
    void* param, void* grad, void* m, void* v, const void* gnsq,
    float max_gn, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2,
    int32_t mom_bf16, int32_t zero_g, int64_t numel, void* stream_ptr);
}  // extern "C"

typedef int (*Sm120Fa4Bf16Fn)(
    const void* Q, const void* K, const void* V, void* O, void* LSE,
    int Q_len, int KV_len, int D, int total_batch, int ndim, const int* b_dims,
    const int64_t* b_sq, const int64_t* b_sk, const int64_t* b_sv, const int64_t* b_so,
    int64_t sq_m, int64_t sk_l, int64_t sv_l, int64_t so_m,
    float scale, float softcap, int causal, int causal_diag, int window_size, void* stream);
typedef int (*Sm120Fa4Fp8FullFn)(
    const void* Q, const void* K, const void* Vt, const void* sQ, const void* sK, const void* sV, void* O,
    int Q_len, int KV_len, int D, int total_batch, float scale, int causal, int causal_diag, void* stream);
typedef int (*Sm120Fa4QuantFn)(
    const void* Q, const void* K, const void* V, const void* sQ, const void* sK, void* O,
    int Q_len, int KV_len, int D, int total_batch, int ndim, const int* b_dims,
    const int64_t* b_sq, const int64_t* b_sk, const int64_t* b_sv, const int64_t* b_so,
    int64_t sq_m, int64_t sk_l, int64_t sv_l, int64_t so_m, float scale, int causal, int causal_diag, void* stream);
typedef int (*Sm120Fa4MixedNvfp4Fn)(
    const void* Q_hi, const void* K_hi, const void* Q_fp4, const void* K_fp4,
    const void* sQ, const void* sK, const void* V, void* O,
    int Q_len, int KV_len, int D_bf16, int D_fp4, int D_v, int total_batch,
    float scale, int causal, int causal_diag, void* stream);
typedef int (*Sm120ContractMixedNvfp4Fn)(
    const void* A_hi, const void* B_hi, const void* A_fp4, const void* B_fp4,
    const void* sA, const void* sB, void* O,
    int M, int N, int K_bf16, int K_fp4, float scale, float softcap, int act_kind,
    int bm_req, int bn_req, int stages_req, int split_k_req, int exec_flags,
    void* scratch_ptr, int64_t scratch_bytes, void* stream);

typedef int (*Sm120TileTransportFn)(const void* desc_ptr, void* stream);
typedef int (*Sm120NicRailGraphOpFn)(const void* desc_ptr, void* stream);

struct Sm120Fa4FnTable {
    Sm120Fa4Bf16Fn fa4_bf16;
    Sm120Fa4QuantFn fa4_fp8;
    Sm120Fa4Fp8FullFn fa4_fp8_full;
    Sm120Fa4QuantFn fa4_i8;
    Sm120Fa4MixedNvfp4Fn fa4_mixed_nvfp4;
    Sm120ContractMixedNvfp4Fn contract_mixed_nvfp4;
    Sm120TileTransportFn tile_publish;
    Sm120TileTransportFn tile_await_fold;
};
static_assert(sizeof(Sm120Fa4FnTable) == 64, "Sm120Fa4FnTable ABI sizeof mismatch");

// Sm120NicRailGraphOpDesc, Sm120TilePublishDesc, Sm120TileAwaitFoldDesc,
// Sm120GraphOpKind, Sm120EwSubOp, and Sm120OpDesc are defined solely in "sm120_tile_abi.h".

namespace {

constexpr int64_t kGraphArenaAlign = 256;
constexpr int64_t kMaxFp8SplitKBytes = 32LL << 20;

__host__ __device__ __forceinline__ int64_t align_up_graph(int64_t v, int64_t a) {
    return (v <= 0) ? 0 : (((v + a - 1) / a) * a);
}
__device__ __forceinline__ float block_reduce_sum_256(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        sm[0] = tot;
    }
    __syncthreads();
    return sm[0];
}
__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float block_reduce_sum_512(float v) {
    v = warp_sum_f32(v);
    __shared__ float sm[16];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = (threadIdx.x < 16) ? sm[threadIdx.x] : 0.0f;
        x = warp_sum_f32(x);
        if (threadIdx.x == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}
__device__ __forceinline__ float block_reduce_max_512(float v) {
    v = warp_max_f32(v);
    __shared__ float sm[16];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = (threadIdx.x < 16) ? sm[threadIdx.x] : 0.0f;
        x = warp_max_f32(x);
        if (threadIdx.x == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}
__device__ __forceinline__ uint16_t pack_e4m3x2_graph(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}
__device__ __forceinline__ float gelu_tanh_f32(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float eval_ew_op(int32_t sub, float a, float b, float c0, float c1) {
    switch (sub) {
        case SM120_EW_ADD:        return a + b;
        case SM120_EW_MUL:
        case SM120_EW_MUL_SLICE:  return a * b;
        case SM120_EW_SCALE:      return a * c0;
        case SM120_EW_ADD_SCALE:  return (a + b) * c0;
        case SM120_EW_GELU:       return gelu_tanh_f32(a);
        case SM120_EW_SILU:       return silu_f32(a);
        case SM120_EW_RELU:       return fmaxf(a, 0.0f);
        case SM120_EW_COPY:       return a;
        case SM120_EW_RES_SCALE:  return fmaf(b, c0, a);
        case SM120_EW_TANH:       return tanhf(a);
        case SM120_EW_SOFTCAP:    return (c0 > 0.0f) ? (c0 * tanhf(a / c0)) : a;
        case SM120_EW_SIGMOID:    return 1.0f / (1.0f + expf(-a));
        case SM120_EW_SUB:        return a - b;
        case SM120_EW_ADD_CONST:  return a + c0;
        case SM120_EW_RSUB_CONST: return c0 - a;
        case SM120_EW_DIV:        return a / b;
        case SM120_EW_EXP:        return expf(a);
        case SM120_EW_RSQRT:      return rsqrtf(a + c0);
        case SM120_EW_NEG:        return -a;
        case SM120_EW_CLAMP:      return fminf(fmaxf(a, c0), c1);
        case SM120_EW_SILU_MUL:   return silu_f32(a) * b;
        case SM120_EW_GELU_MUL:   return gelu_tanh_f32(a) * b;
        default:                  return a;
    }
}
__device__ __forceinline__ float load_elem_f32(const void* ptr, int64_t idx, bool is_f32) {
    return is_f32 ? reinterpret_cast<const float*>(ptr)[idx] : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
}
__device__ __forceinline__ void store_elem_f32(void* ptr, int64_t idx, float v, bool is_f32) {
    if (is_f32) reinterpret_cast<float*>(ptr)[idx] = v;
    else reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(v);
}
__device__ __forceinline__ uint8_t f32_to_e2m1_nib(float v) {
    const float a = fabsf(v);
    const uint8_t idx = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.0f);
    return ((v < 0.0f) ? 8u : 0u) | idx;
}

// ============================================================================
// Native Strictly-Library-Dtype General FX & Typed Pack Kernels
// ============================================================================

__global__ void sm120_rms_norm_bf16_kernel(
    const void* __restrict__ x_ptr, const void* __restrict__ res_ptr,
    const void* __restrict__ w1_ptr, const void* __restrict__ scal_ptr,
    const void* __restrict__ w2_ptr, void* __restrict__ out1_ptr, void* __restrict__ out2_ptr,
    int64_t rows, int64_t dim, float eps, int32_t flags) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const bool gemma = (flags & 1) != 0, pre_add = (flags & 2) != 0;
    const bool w1_f32 = (flags & 4) != 0, w2_f32 = (flags & 8) != 0, io_f32 = (flags & 16) != 0, sc_f32 = (flags & 32) != 0;
    const int64_t base = r * dim;
    const float sc_val = scal_ptr ? load_elem_f32(scal_ptr, 0, sc_f32) : 1.0f;

    if (pre_add) {
        float ss = 0.0f;
        for (int64_t c = tid; c < dim; c += blockDim.x) {
            float hv = load_elem_f32(x_ptr, base + c, io_f32) + (res_ptr ? load_elem_f32(res_ptr, base + c, io_f32) : 0.0f);
            if (out2_ptr) store_elem_f32(out2_ptr, base + c, hv, io_f32);
            ss = fmaf(hv, hv, ss);
        }
        const float inv = rsqrtf(block_reduce_sum_256(ss) / static_cast<float>(dim) + eps);
        for (int64_t c = tid; c < dim; c += blockDim.x) {
            float hv = out2_ptr ? load_elem_f32(out2_ptr, base + c, io_f32)
                : (load_elem_f32(x_ptr, base + c, io_f32) + (res_ptr ? load_elem_f32(res_ptr, base + c, io_f32) : 0.0f));
            float w = w1_ptr ? load_elem_f32(w1_ptr, c, w1_f32) : (gemma ? 0.0f : 1.0f);
            store_elem_f32(out1_ptr, base + c, hv * inv * (gemma ? (w + 1.0f) : w), io_f32);
        }
        return;
    }
    float ss1 = 0.0f;
    for (int64_t c = tid; c < dim; c += blockDim.x) { float xv = load_elem_f32(x_ptr, base + c, io_f32); ss1 = fmaf(xv, xv, ss1); }
    const float inv1 = rsqrtf(block_reduce_sum_256(ss1) / static_cast<float>(dim) + eps);
    float ss2 = 0.0f;
    for (int64_t c = tid; c < dim; c += blockDim.x) {
        float xv = load_elem_f32(x_ptr, base + c, io_f32);
        float w1 = w1_ptr ? load_elem_f32(w1_ptr, c, w1_f32) : (gemma ? 0.0f : 1.0f);
        float y = xv * inv1 * (gemma ? (w1 + 1.0f) : w1);
        if (res_ptr) y = (y + load_elem_f32(res_ptr, base + c, io_f32)) * sc_val;
        store_elem_f32(out1_ptr, base + c, y, io_f32);
        if (out2_ptr) ss2 = fmaf(y, y, ss2);
    }
    if (out2_ptr) {
        const float inv2 = rsqrtf(block_reduce_sum_256(ss2) / static_cast<float>(dim) + eps);
        for (int64_t c = tid; c < dim; c += blockDim.x) {
            float hv = load_elem_f32(out1_ptr, base + c, io_f32);
            float w2 = w2_ptr ? load_elem_f32(w2_ptr, c, w2_f32) : (gemma ? 0.0f : 1.0f);
            store_elem_f32(out2_ptr, base + c, hv * inv2 * (gemma ? (w2 + 1.0f) : w2), io_f32);
        }
    }
}

__global__ void sm120_elementwise_bf16x2_kernel(
    const __nv_bfloat162* __restrict__ a, const __nv_bfloat162* __restrict__ b,
    __nv_bfloat162* __restrict__ out, int64_t n2, int32_t sub, float c0, float c1) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n2; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float2 fa = __bfloat1622float2(a[i]), fb = b ? __bfloat1622float2(b[i]) : make_float2(0.0f, 0.0f);
        out[i] = __floats2bfloat162_rn(eval_ew_op(sub, fa.x, fb.x, c0, c1), eval_ew_op(sub, fa.y, fb.y, c0, c1));
    }
}

__global__ void sm120_elementwise_general_kernel(
    const void* __restrict__ a_ptr, const void* __restrict__ b_ptr, void* __restrict__ out_ptr,
    int64_t numel, int32_t sub, int64_t u2, int64_t u3, float c0, float c1, int32_t flags) {
    const bool io_f32 = (flags & 1) != 0, b_f32 = ((flags & 2) != 0) || io_f32;
    const bool tile_slice = (flags & 4) != 0, tile_pad = (flags & 8) != 0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (sub == SM120_EW_CAST_BF16_F32) { reinterpret_cast<float*>(out_ptr)[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(a_ptr)[i]); continue; }
        if (sub == SM120_EW_CAST_F32_BF16) { reinterpret_cast<__nv_bfloat16*>(out_ptr)[i] = __float2bfloat16(reinterpret_cast<const float*>(a_ptr)[i]); continue; }
        if (sub == SM120_EW_COPY && tile_slice && u2 > 0 && u3 > 0) { store_elem_f32(out_ptr, i, load_elem_f32(a_ptr, (i / u2) * u3 + (i % u2), io_f32), io_f32); continue; }
        if (sub == SM120_EW_COPY && tile_pad && u2 > 0 && u3 > 0) {
            const int64_t row = i / u3, col = i % u3;
            store_elem_f32(out_ptr, i, (col < u2) ? load_elem_f32(a_ptr, row * u2 + col, io_f32) : 0.0f, io_f32);
            continue;
        }
        float av = load_elem_f32(a_ptr, i, io_f32), bv = 0.0f;
        if (b_ptr) bv = load_elem_f32(b_ptr, (u2 == 1) ? 0 : ((u2 > 1 && u2 < numel) ? (i % u2) : i), b_f32);
        store_elem_f32(out_ptr, i, eval_ew_op(sub, av, bv, c0, c1), io_f32);
    }
}

__global__ void sm120_embedding_bf16_kernel(
    const void* __restrict__ idx_ptr, const void* __restrict__ table_ptr, void* __restrict__ out_ptr,
    int64_t B, int64_t D, int64_t V, float scale, int32_t flags) {
    const bool idx_i64 = (flags & 1) != 0, val_f32 = (flags & 2) != 0;
    const bool vec_ok = (!val_f32) && (scale == 1.0f) && ((D & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(table_ptr) & 15) == 0) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0);
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < B; r += static_cast<int64_t>(gridDim.x)) {
        const int64_t id = idx_i64 ? reinterpret_cast<const int64_t*>(idx_ptr)[r] : static_cast<int64_t>(reinterpret_cast<const int32_t*>(idx_ptr)[r]);
        const bool ok = (id >= 0) && (V <= 0 || id < V);
        if (vec_ok) {
            const int64_t d8 = D >> 3;
            uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out_ptr) + r * D);
            const uint4* src = ok ? reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(table_ptr) + id * D) : nullptr;
            for (int64_t c = threadIdx.x; c < d8; c += blockDim.x) dst[c] = ok ? src[c] : make_uint4(0, 0, 0, 0);
        } else {
            for (int64_t c = threadIdx.x; c < D; c += blockDim.x)
                store_elem_f32(out_ptr, r * D + c, ok ? (load_elem_f32(table_ptr, id * D + c, val_f32) * scale) : 0.0f, val_f32);
        }
    }
}

__global__ void sm120_head_norm_rope_kv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_k, const void* __restrict__ pos_ptr, const float* __restrict__ freqs,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_cache, __nv_bfloat16* __restrict__ v_cache,
    int32_t B_tot, int32_t h_q, int32_t h_kv, int32_t head_dim,
    int32_t rope_mode, int32_t no_v_norm, int32_t q_len, int32_t max_seq, int32_t window,
    float eps, float log2_base, int32_t pos_i64) {
    const int bi = static_cast<int>(blockIdx.x), hi = static_cast<int>(blockIdx.y);
    if (bi >= B_tot || head_dim <= 0 || head_dim > 1024) return;
    const int tid = static_cast<int>(threadIdx.x), half = head_dim >> 1, ql = (q_len > 0) ? q_len : 1;
    const int64_t p0 = pos_ptr ? (pos_i64 ? reinterpret_cast<const int64_t*>(pos_ptr)[0] : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[0])) : 0;
    const int64_t p_val = p0 + (bi % ql), slot_lim = static_cast<int64_t>(max_seq - 1);
    const int64_t slot_idx = (window > 0) ? (p_val % max_seq) : ((p_val < slot_lim) ? p_val : slot_lim);
    const bool is_q = (hi < h_q), is_k = (!is_q) && (hi < h_q + h_kv), is_v = (!is_q) && (!is_k);
    if ((is_k || is_v) && (h_kv <= 0 || !k_cache || !v_cache)) return;
    const __nv_bfloat16* src = qkv + static_cast<int64_t>(bi) * (h_q + 2 * h_kv) * head_dim + static_cast<int64_t>(hi) * head_dim;
    __shared__ float sh[1024];

    if (is_v && no_v_norm) {
        __nv_bfloat16* dst = v_cache + ((static_cast<int64_t>(bi / ql) * h_kv + (hi - h_q - h_kv)) * max_seq + slot_idx) * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) dst[d] = src[d];
        return;
    }
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) { float v = __bfloat162float(src[d]); sh[d] = v; ss = fmaf(v, v, ss); }
    const float inv = rsqrtf(block_reduce_sum_256(ss) / static_cast<float>(head_dim) + eps);
    const __nv_bfloat16* wp = is_q ? w_q : (is_k ? w_k : nullptr);
    for (int d = tid; d < head_dim; d += blockDim.x) { float v = sh[d] * inv; sh[d] = wp ? (v * __bfloat162float(wp[d])) : v; }
    __syncthreads();
    if (is_v) {
        __nv_bfloat16* dst = v_cache + ((static_cast<int64_t>(bi / ql) * h_kv + (hi - h_q - h_kv)) * max_seq + slot_idx) * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) dst[d] = __float2bfloat16(sh[d]);
        return;
    }
    __nv_bfloat16* dst = is_q ? (q_out + (static_cast<int64_t>(bi) * h_q + hi) * head_dim)
                              : (k_cache + ((static_cast<int64_t>(bi / ql) * h_kv + (hi - h_q)) * max_seq + slot_idx) * head_dim);
    if (rope_mode == 0) { for (int d = tid; d < head_dim; d += blockDim.x) dst[d] = __float2bfloat16(sh[d]); return; }
    for (int j = tid; j < half; j += blockDim.x) {
        float inv_f = (rope_mode == 1) ? exp2f(-log2_base * (static_cast<float>(j) / static_cast<float>(half))) : (1.0f / freqs[j]);
        float theta = static_cast<float>(p_val) * inv_f, c = cosf(theta), s = sinf(theta), a = sh[j], b = sh[j + half];
        dst[j] = __float2bfloat16(fmaf(a, c, -b * s));
        dst[j + half] = __float2bfloat16(fmaf(a, s, b * c));
    }
}

__global__ void sm120_standalone_rope_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ cos_ptr, const void* __restrict__ sin_ptr,
    const __nv_bfloat16* __restrict__ w_norm, __nv_bfloat16* __restrict__ out,
    int32_t BH, int32_t S, int32_t D, float eps, int32_t cs_is_f32) {
    const int bh = static_cast<int>(blockIdx.x), s = static_cast<int>(blockIdx.y);
    if (bh >= BH || s >= S || D <= 0 || D > 1024) return;
    const int tid = static_cast<int>(threadIdx.x), half = D >> 1;
    const int64_t off = (static_cast<int64_t>(bh) * S + s) * D;
    __shared__ float sh[1024];
    if (w_norm) {
        float ss = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) { float v = __bfloat162float(x[off + d]); sh[d] = v; ss = fmaf(v, v, ss); }
        const float inv = rsqrtf(block_reduce_sum_256(ss) / static_cast<float>(D) + eps);
        for (int d = tid; d < D; d += blockDim.x) sh[d] = sh[d] * inv * __bfloat162float(w_norm[d]);
    } else {
        for (int d = tid; d < D; d += blockDim.x) sh[d] = __bfloat162float(x[off + d]);
    }
    __syncthreads();
    const int64_t cs_off = static_cast<int64_t>(s) * half;
    for (int j = tid; j < half; j += blockDim.x) {
        float c = load_elem_f32(cos_ptr, cs_off + j, cs_is_f32 != 0), sn = load_elem_f32(sin_ptr, cs_off + j, cs_is_f32 != 0);
        float a = sh[j], b = sh[j + half];
        out[off + j] = __float2bfloat16(fmaf(a, c, -b * sn));
        out[off + j + half] = __float2bfloat16(fmaf(a, sn, b * c));
    }
}

template <typename T>
__global__ void sm120_concat_typed_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out, int64_t M, int64_t K0, int64_t K1) {
    const int64_t K = K0 + K1, tot = M * K;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t r = i / K, c = i % K;
        out[i] = (c < K0) ? a[r * K0 + c] : b[r * K1 + (c - K0)];
    }
}

template <typename T>
__global__ void sm120_transpose_typed_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t batch, int64_t A, int64_t B, int64_t C) {
    const int64_t inner = A * B * C, tot = batch * inner;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t bt = i / inner, rem = i % inner, c = rem % C, t = rem / C;
        dst[((bt * B + (t % B)) * A + (t / B)) * C + c] = src[i];
    }
}

// Orthogonal Quantization Atom Trait (eliminates FP8 vs INT8 & fused vs unfused pack splatter)
template <int MODE>
struct PackAtomTrait;

template <>
struct PackAtomTrait<0> {  // FP8 E4M3
    static constexpr float kQMax = 448.0f;
    static __device__ __forceinline__ uint8_t quant(float v) {
        return static_cast<uint8_t>(__nv_cvt_float_to_fp8(
            fminf(fmaxf(v, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    }
};

template <>
struct PackAtomTrait<2> {  // INT8
    static constexpr float kQMax = 127.0f;
    static __device__ __forceinline__ uint8_t quant(float v) {
        return static_cast<uint8_t>(static_cast<int8_t>(
            static_cast<int>(rintf(fminf(fmaxf(v, -127.0f), 127.0f)))));
    }
};

__device__ __forceinline__ float compute_row_inv_rms_256(const __nv_bfloat16* row_ptr, int64_t K_raw, float eps) {
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < K_raw; c += blockDim.x) {
        const float v = __bfloat162float(row_ptr[c]);
        ss += v * v;
    }
    return rsqrtf(block_reduce_sum_256(ss) / static_cast<float>(K_raw > 0 ? K_raw : 1) + eps);
}

__device__ __forceinline__ float eval_pack_val(
    int32_t prod_mode, int32_t flags, const __nv_bfloat16* src0, const void* src1,
    const int32_t* perm, int64_t r, int64_t c, int64_t K_raw, float inv_rms) {
    if (c >= K_raw) return 0.0f;
    const int64_t sc = perm ? static_cast<int64_t>(perm[c]) : c;
    if (prod_mode == 0) return __bfloat162float(src0[r * K_raw + sc]);
    if (prod_mode == 1) {
        float v = __bfloat162float(src0[r * K_raw + sc]) * inv_rms;
        if (src1) {
            const float w = (flags & 8) ? reinterpret_cast<const float*>(src1)[sc]
                                        : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src1)[sc]);
            v *= (flags & 4) ? (w + 1.0f) : w;
        }
        return v;
    }
    const float g = __bfloat162float(src0[r * K_raw + sc]);
    const float u = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src1)[r * K_raw + sc]);
    return ((flags & 4) ? silu_f32(g) : gelu_tanh_f32(g)) * u;
}

// Unified Row Pack Combinator: PackAtomTrait<MODE>(eval_pack_val<FUSED>(src))
template <int MODE, bool FUSED>
__global__ void sm120_pack_row_op_kernel(
    const __nv_bfloat16* __restrict__ src0, const void* __restrict__ src1, const int32_t* __restrict__ perm,
    uint8_t* __restrict__ dst, float* __restrict__ sc_out,
    int64_t rows, int64_t K, int64_t K_raw, int32_t flags, float eps) {
    using Atom = PackAtomTrait<MODE>;
    if constexpr (!FUSED) {
        const int64_t r = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
        if (r >= rows) return;
        const int lane = threadIdx.x & 31;
        const __nv_bfloat16* rp = src0 + r * K;
        float am = 0.0f;
        for (int64_t c = lane; c < K; c += 32) am = fmaxf(am, fabsf(__bfloat162float(rp[c])));
        const float sc = fmaxf(warp_max_f32(am), 1e-8f) / Atom::kQMax, inv = 1.0f / sc;
        if (lane == 0) sc_out[r] = sc;
        uint8_t* dp = dst + r * K;
        for (int64_t c = lane; c < K; c += 32) dp[c] = Atom::quant(__bfloat162float(rp[c]) * inv);
    } else {
        const int64_t r = blockIdx.x;
        if (r >= rows) return;
        const int32_t prod_mode = flags & 3;
        const float inv_rms = (prod_mode == 1) ? compute_row_inv_rms_256(src0 + r * K_raw, K_raw, eps) : 1.0f;
        float am = 0.0f;
        for (int64_t c = threadIdx.x; c < K_raw; c += blockDim.x)
            am = fmaxf(am, fabsf(eval_pack_val(prod_mode, flags, src0, src1, perm, r, c, K_raw, inv_rms)));
        am = warp_max_f32(am);
        __shared__ float sm[8];
        if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = am;
        __syncthreads();
        if (threadIdx.x == 0) {
            float bm = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) bm = fmaxf(bm, sm[w]);
            sm[0] = fmaxf(bm, 1e-8f) / Atom::kQMax;
            sc_out[r] = sm[0];
        }
        __syncthreads();
        const float inv = 1.0f / sm[0];
        uint8_t* dp = dst + r * K;
        for (int64_t c = threadIdx.x; c < K; c += blockDim.x)
            dp[c] = Atom::quant(eval_pack_val(prod_mode, flags, src0, src1, perm, r, c, K_raw, inv_rms) * inv);
    }
}

__global__ void sm120_pack_col_vt_fp8_kernel(const __nv_bfloat16* __restrict__ v, uint8_t* __restrict__ vt, float* __restrict__ sv, int64_t batch, int64_t S, int64_t D) {
    const int64_t bd = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (bd >= batch * D) return;
    const int64_t b = bd / D, d = bd % D;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* vb = v + b * S * D + d;
    float am = 0.0f;
    for (int64_t s = lane; s < S; s += 32) am = fmaxf(am, fabsf(__bfloat162float(vb[s * D])));
    const float sc = fmaxf(warp_max_f32(am), 1e-8f) / 448.0f, inv = 1.0f / sc;
    if (lane == 0) sv[bd] = sc;
    uint8_t* dp = vt + bd * S;
    for (int64_t s = lane; s < S; s += 32) dp[s] = PackAtomTrait<0>::quant(__bfloat162float(vb[s * D]) * inv);
}

__global__ void sm120_pack_mixed_bf16_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src0, const void* __restrict__ src1, const int32_t* __restrict__ perm,
    __nv_bfloat16* __restrict__ hi, uint8_t* __restrict__ fp4, uint8_t* __restrict__ sf,
    int64_t rows, int64_t K, int64_t K_raw, int64_t k_bf16, int32_t flags, float eps) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t prod_mode = flags & 3;
    const float inv_rms = (prod_mode == 1) ? compute_row_inv_rms_256(src0 + r * K_raw, K_raw, eps) : 1.0f;
    if (hi && k_bf16 > 0) {
        __nv_bfloat16* hp = hi + r * k_bf16;
        for (int64_t c = threadIdx.x; c < k_bf16; c += blockDim.x)
            hp[c] = __float2bfloat16(eval_pack_val(prod_mode, flags, src0, src1, perm, r, c, K_raw, inv_rms));
    }
    const int64_t k_fp4 = K - k_bf16, nblk = k_fp4 >> 4;
    uint8_t *fp = fp4 + r * (k_fp4 >> 1), *sp = sf + r * nblk;
    for (int64_t blk = threadIdx.x; blk < nblk; blk += blockDim.x) {
        const int64_t c0 = k_bf16 + (blk << 4);
        float vals[16], am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = eval_pack_val(prod_mode, flags, src0, src1, perm, r, c0 + j, K_raw, inv_rms);
            am = fmaxf(am, fabsf(vals[j]));
        }
        const uint8_t sf_u8 = PackAtomTrait<0>::quant(fmaxf(am / 6.0f, 1e-8f));
        __nv_fp8_e4m3 sf_e; sf_e.__x = sf_u8;
        const float inv = 1.0f / fmaxf(static_cast<float>(sf_e), 1e-8f);
        sp[blk] = sf_u8;
        uint8_t* op = fp + (blk << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) op[j] = f32_to_e2m1_nib(vals[2 * j] * inv) | static_cast<uint8_t>(f32_to_e2m1_nib(vals[2 * j + 1] * inv) << 4);
    }
}

// Unified Tensor-FP8 Amax & Quant Combinators (FUSED=true/false instead of 4 copy-pasted kernels)
template <bool FUSED>
__global__ void sm120_pack_tensor_fp8_amax_op_kernel(
    const __nv_bfloat16* __restrict__ src0, const void* __restrict__ src1, const int32_t* __restrict__ perm,
    float* __restrict__ sc_out, int64_t rows, int64_t K_raw, int32_t flags, float eps) {
    float am = 0.0f;
    if constexpr (FUSED) {
        const int64_t r = blockIdx.x;
        if (r >= rows) return;
        const int32_t prod_mode = flags & 3;
        const float inv_rms = (prod_mode == 1) ? compute_row_inv_rms_256(src0 + r * K_raw, K_raw, eps) : 1.0f;
        for (int64_t c = threadIdx.x; c < K_raw; c += blockDim.x)
            am = fmaxf(am, fabsf(eval_pack_val(prod_mode, flags, src0, src1, perm, r, c, K_raw, inv_rms)));
    } else {
        const int64_t numel = rows * K_raw;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
            am = fmaxf(am, fabsf(__bfloat162float(src0[i])));
    }
    am = warp_max_f32(am);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = am;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) bm = fmaxf(bm, sm[w]);
        atomicMax(reinterpret_cast<int*>(sc_out), __float_as_int(fmaxf(bm, 1e-8f) / 448.0f));
    }
}

template <bool FUSED>
__global__ void sm120_pack_tensor_fp8_quant_op_kernel(
    const __nv_bfloat16* __restrict__ src0, const void* __restrict__ src1, const int32_t* __restrict__ perm,
    uint8_t* __restrict__ dst, const float* __restrict__ sc_ptr,
    int64_t rows, int64_t K, int64_t K_raw, int32_t flags, float eps) {
    const float inv = 1.0f / fmaxf(*sc_ptr, 1e-12f);
    if constexpr (FUSED) {
        const int64_t r = blockIdx.x;
        if (r >= rows) return;
        const int32_t prod_mode = flags & 3;
        const float inv_rms = (prod_mode == 1) ? compute_row_inv_rms_256(src0 + r * K_raw, K_raw, eps) : 1.0f;
        uint8_t* dp = dst + r * K;
        for (int64_t c = threadIdx.x; c < K; c += blockDim.x)
            dp[c] = PackAtomTrait<0>::quant(eval_pack_val(prod_mode, flags, src0, src1, perm, r, c, K_raw, inv_rms) * inv);
    } else {
        const int64_t numel = rows * K;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
            dst[i] = PackAtomTrait<0>::quant(__bfloat162float(src0[i]) * inv);
    }
}

// Single-block fused amax + scale + quant for quant_tensor_fp8 (M <= 16 or rows*K <= 65536).
// Eliminates cudaMemsetAsync + 2-kernel sync for all prod_mode in {0, 1, 2}, perm, and K_raw <= K.
__global__ void sm120_pack_tensor_fp8_single_block_kernel(
    const __nv_bfloat16* __restrict__ src0, const void* __restrict__ src1, const int32_t* __restrict__ perm,
    uint8_t* __restrict__ dst, float* __restrict__ sc_out,
    int64_t rows, int64_t K, int64_t K_raw, int32_t flags, float eps) {
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t prod_mode = flags & 3;
    const bool need_fused = (prod_mode != 0) || (perm != nullptr) || (K_raw != K);
    __shared__ float s_inv_rms[256];

    if (prod_mode == 1) {
        if (rows <= 16) {
            for (int64_t r = 0; r < rows; ++r) {
                const __nv_bfloat16* rp = src0 + r * K_raw;
                float ss = 0.0f;
                for (int64_t c = tid; c < K_raw; c += 512) {
                    const float v = __bfloat162float(rp[c]);
                    ss = fmaf(v, v, ss);
                }
                const float tot_ss = block_reduce_sum_512(ss);
                if (tid == 0) s_inv_rms[r] = rsqrtf(tot_ss / static_cast<float>(K_raw > 0 ? K_raw : 1) + eps);
            }
        } else {
            const int warp = tid >> 5, lane = tid & 31;
            for (int64_t r = warp; r < rows; r += 16) {
                const __nv_bfloat16* rp = src0 + r * K_raw;
                float ss = 0.0f;
                for (int64_t c = lane; c < K_raw; c += 32) {
                    const float v = __bfloat162float(rp[c]);
                    ss = fmaf(v, v, ss);
                }
                const float tot_ss = warp_sum_f32(ss);
                if (lane == 0) s_inv_rms[r] = rsqrtf(tot_ss / static_cast<float>(K_raw > 0 ? K_raw : 1) + eps);
            }
        }
        __syncthreads();
    }

    float am = 0.0f;
    if (!need_fused) {
        const int64_t tot = rows * K;
        if (((tot & 7) == 0) && ((reinterpret_cast<uintptr_t>(src0) & 15u) == 0)) {
            const int64_t n8 = tot >> 3;
            const uint4* sv = reinterpret_cast<const uint4*>(src0);
            for (int64_t i = tid; i < n8; i += 512) {
                const uint4 v = sv[i];
                const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f = __bfloat1622float2(b[q]);
                    am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
        } else {
            for (int64_t i = tid; i < tot; i += 512) am = fmaxf(am, fabsf(__bfloat162float(src0[i])));
        }
    } else {
        const int64_t tot_raw = rows * K_raw;
        for (int64_t idx = tid; idx < tot_raw; idx += 512) {
            const int64_t r = idx / K_raw, c = idx % K_raw;
            const float inv_rms = (prod_mode == 1) ? s_inv_rms[r] : 1.0f;
            am = fmaxf(am, fabsf(eval_pack_val(prod_mode, flags, src0, src1, perm, r, c, K_raw, inv_rms)));
        }
    }

    const float sc = fmaxf(block_reduce_max_512(am), 1e-8f) / 448.0f;
    if (tid == 0) *sc_out = sc;
    const float inv = 1.0f / fmaxf(sc, 1e-12f);

    const int64_t tot = rows * K;
    if (!need_fused) {
        if (((tot & 7) == 0) && ((reinterpret_cast<uintptr_t>(src0) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0)) {
            const int64_t n8 = tot >> 3;
            const uint4* sv = reinterpret_cast<const uint4*>(src0);
            uint2* dv = reinterpret_cast<uint2*>(dst);
            for (int64_t i = tid; i < n8; i += 512) {
                const uint4 v = sv[i];
                const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
                const float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
                const float2 f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
                const uint16_t p0 = pack_e4m3x2_graph(f0.x * inv, f0.y * inv);
                const uint16_t p1 = pack_e4m3x2_graph(f1.x * inv, f1.y * inv);
                const uint16_t p2 = pack_e4m3x2_graph(f2.x * inv, f2.y * inv);
                const uint16_t p3 = pack_e4m3x2_graph(f3.x * inv, f3.y * inv);
                dv[i] = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                   static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
            }
        } else {
            for (int64_t i = tid; i < tot; i += 512)
                dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(__bfloat162float(src0[i]) * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        }
    } else {
        for (int64_t idx = tid; idx < tot; idx += 512) {
            const int64_t r = idx / K, c = idx % K;
            const float inv_rms = (prod_mode == 1) ? s_inv_rms[r] : 1.0f;
            const float v = eval_pack_val(prod_mode, flags, src0, src1, perm, r, c, K_raw, inv_rms) * inv;
            dst[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// ============================================================================
// Whole-Graph Plan & Native C++ / CUDA-Graph Executor
// ============================================================================

constexpr int32_t kGraphMaxAuxStreams = SM120_GRAPH_MAX_AUX_STREAMS;

struct Sm120GraphPlan {
    Sm120OpDesc* ops;
    int32_t num_ops, num_slots, num_io;
    int64_t *slot_arena_off, *slot_alias_off, *aux_i64;
    int32_t *slot_alias_base;
    float   *aux_f32;
    void   **slot_ptrs, **last_io_ptrs;
    void    *arena_ptr, *scratch_ptr;
    int64_t arena_bytes, scratch_bytes;
    int32_t num_aux_i64, num_aux_f32, enable_cuda_graph, has_captured;
    Sm120Fa4FnTable fa4_tbl;
    Sm120NicRailGraphOpFn nic_publish;
    Sm120NicRailGraphOpFn nic_await_fold;
    cudaStream_t cap_stream;
    cudaStream_t aux_streams[kGraphMaxAuxStreams];
    cudaEvent_t  fork_ev;
    cudaEvent_t  join_evs[kGraphMaxAuxStreams];
    cudaGraphExec_t graph_exec;
};

inline bool is_valid_graph_op_kind(int32_t k) { return k >= SM120_GRAPH_OP_LINEAR && k <= SM120_GRAPH_OP_CU_FUNCTION; }
inline void* get_slot_ptr(const Sm120GraphPlan* p, int32_t s) { return (s >= 0 && s < p->num_slots) ? p->slot_ptrs[s] : nullptr; }

inline const Sm120CuFuncLaunchDesc* validate_cu_func_op(const Sm120OpDesc& op, int32_t num_slots) {
    if (op.u[0] == 0) return nullptr;
    const Sm120CuFuncLaunchDesc* ld = reinterpret_cast<const Sm120CuFuncLaunchDesc*>(
        static_cast<uintptr_t>(op.u[0]));
    if (!ld || ld->cu_func == 0 || ld->grid_x == 0 || ld->grid_y == 0 || ld->grid_z == 0 ||
        ld->block_x == 0 || ld->block_y == 0 || ld->block_z == 0) {
        return nullptr;
    }
    if ((op.flags & SM120_CU_FUNC_FLAG_BIND_SLOTS) != 0) {
        const int64_t nparams = op.u[3];
        if (nparams <= 0 || nparams > SM120_CU_FUNC_MAX_PARAMS || ld->kernel_params == 0) {
            return nullptr;
        }
        const uint64_t in_map = static_cast<uint64_t>(op.u[1]);
        for (int k = 0; k < 8; ++k) {
            const uint32_t pidx = static_cast<uint32_t>((in_map >> (k * 8)) & 0xFFu);
            if (pidx == 0xFFu) continue;
            if (pidx >= static_cast<uint32_t>(nparams)) return nullptr;
            if (op.in_slots[k] < 0 || op.in_slots[k] >= num_slots) return nullptr;
        }
        const uint64_t out_map = static_cast<uint64_t>(op.u[2]);
        for (int k = 0; k < 4; ++k) {
            const uint32_t pidx = static_cast<uint32_t>((out_map >> (k * 8)) & 0xFFu);
            if (pidx == 0xFFu) continue;
            if (pidx >= static_cast<uint32_t>(nparams)) return nullptr;
            if (op.out_slots[k] < 0 || op.out_slots[k] >= num_slots) return nullptr;
        }
    }
    return ld;
}

static void resolve_nic_rail_graph_fns(
    const Sm120Fa4FnTable& tbl,
    Sm120NicRailGraphOpFn& out_pub,
    Sm120NicRailGraphOpFn& out_await) {
    out_pub = nullptr;
    out_await = nullptr;
    const void* anchor = tbl.tile_publish
        ? reinterpret_cast<const void*>(tbl.tile_publish)
        : reinterpret_cast<const void*>(tbl.tile_await_fold);
    if (anchor != nullptr) {
        Dl_info info{};
        if (dladdr(anchor, &info) != 0 && info.dli_fname != nullptr) {
            void* h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
            if (h != nullptr) {
                out_pub = reinterpret_cast<Sm120NicRailGraphOpFn>(
                    dlsym(h, "sm120_nic_rail_publish_graph_op"));
                out_await = reinterpret_cast<Sm120NicRailGraphOpFn>(
                    dlsym(h, "sm120_nic_rail_await_fold_graph_op"));
                dlclose(h);
            }
        }
    }
    if (!out_pub) {
        out_pub = reinterpret_cast<Sm120NicRailGraphOpFn>(
            dlsym(RTLD_DEFAULT, "sm120_nic_rail_publish_graph_op"));
    }
    if (!out_await) {
        out_await = reinterpret_cast<Sm120NicRailGraphOpFn>(
            dlsym(RTLD_DEFAULT, "sm120_nic_rail_await_fold_graph_op"));
    }
}

inline int64_t estimate_fp8_splitk_scratch(
    int32_t M, int32_t N, int32_t K, int32_t sym,
    int32_t way_hint, int32_t sk_hint, bool has_hint, bool is_gemv) {
    if (sym || M <= 0 || N <= 0 || K <= 0) return 0;
    const int64_t out_f32 = static_cast<int64_t>(M) * N * 4;
    if (out_f32 <= 0) return 0;
    const int32_t bk_way = (is_gemv || way_hint == 6) ? 512 : ((has_hint && way_hint == 3) ? 128 : 64);
    if ((has_hint || is_gemv) && sk_hint > 1) {
        const int32_t sk = std::min(sk_hint, std::max(1, (K + bk_way - 1) / bk_way));
        return (sk > 1) ? align_up_graph(static_cast<int64_t>(sk) * out_f32, kGraphArenaAlign) : 0;
    }
    if (is_gemv || M <= 16) {
        const int64_t base = (N + 7) / 8;
        if (base >= 340 || K < 1024 || kMaxFp8SplitKBytes < out_f32 * 2) return 0;
        const int32_t max_sk = static_cast<int32_t>(std::min<int64_t>(16, kMaxFp8SplitKBytes / out_f32));
        const int32_t sk = std::min(max_sk, std::min(std::max(1, (K + 511) / 512), static_cast<int32_t>((340 + base - 1) / base)));
        return (sk > 1) ? align_up_graph(static_cast<int64_t>(sk) * out_f32, kGraphArenaAlign) : 0;
    }
    if (K < 512 || kMaxFp8SplitKBytes < out_f32 * 2) return 0;
    const int64_t ctas_128x128 = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
    const int64_t ctas_64x128  = static_cast<int64_t>((M + 63) / 64)   * ((N + 127) / 128);
    const int64_t ctas_128x64  = static_cast<int64_t>((M + 127) / 128) * ((N + 63) / 64);
    const int64_t ctas_64x64   = static_cast<int64_t>((M + 63) / 64)   * ((N + 63) / 64);
    int64_t base_ctas = ctas_64x64;
    if (has_hint && way_hint >= 0 && way_hint <= 5) {
        if (way_hint == 0) base_ctas = ctas_64x64;
        else if (way_hint == 1) base_ctas = ctas_128x64;
        else if (way_hint == 2) base_ctas = ctas_64x128;
        else if (way_hint == 4) base_ctas = static_cast<int64_t>((M + 63) / 64) * ((N + 255) / 256);
        else base_ctas = ctas_128x128;
    } else {
        if ((M >= 512 && N >= 512 && ctas_128x128 >= 170) || (ctas_64x128 >= 170 && N >= M) || (ctas_128x64 >= 170 && M > N)) return 0;
        base_ctas = (N >= M && ctas_64x128 >= 32) ? ctas_64x128 : ((M > N && ctas_128x64 >= 32) ? ctas_128x64 : ctas_64x64);
    }
    if (base_ctas >= 170) return 0;
    const int32_t max_sk = static_cast<int32_t>(std::min<int64_t>(8, kMaxFp8SplitKBytes / out_f32));
    const int32_t sk = std::min(max_sk, std::min(std::max(1, (K + bk_way - 1) / bk_way), static_cast<int32_t>((256 + base_ctas - 1) / base_ctas)));
    return (sk > 1) ? align_up_graph(static_cast<int64_t>(sk) * out_f32, kGraphArenaAlign) : 0;
}

inline int64_t estimate_mixed_nvfp4_splitk_scratch(
    int32_t M, int32_t N, int32_t K_bf16, int32_t K_fp4,
    int32_t bm_req, int32_t bn_req, int32_t sk_req, bool is_gemv) {
    if (M <= 0 || N <= 0 || (K_bf16 <= 0 && K_fp4 <= 0)) return 0;
    const int64_t out_f32 = static_cast<int64_t>(M) * N * 4;
    if (out_f32 <= 0) return 0;
    if (is_gemv || (M <= 16 && bm_req <= 16)) {
        const int64_t base = (N + 7) / 8;
        const int32_t max_k = std::max(1, std::max((K_fp4 + 1023) / 1024, (K_bf16 + 255) / 256));
        if (base >= 340 || max_k <= 1) return 0;
        const int32_t want = (sk_req > 1) ? sk_req : static_cast<int32_t>((340 + base - 1) / base);
        const int32_t sk = std::min(16, std::min(want, max_k));
        return (sk > 1) ? align_up_graph(static_cast<int64_t>(sk) * out_f32, kGraphArenaAlign) : 0;
    }
    const int32_t max_k = std::max(1, std::max((K_fp4 + 127) / 128, (K_bf16 + 31) / 32));
    if (sk_req > 1) {
        const int32_t sk = std::min(sk_req, max_k);
        return (sk > 1) ? align_up_graph(static_cast<int64_t>(sk) * out_f32, kGraphArenaAlign) : 0;
    }
    if ((K_fp4 + K_bf16) < 512 || max_k <= 1 || kMaxFp8SplitKBytes < out_f32 * 2) return 0;
    int32_t bm = 64, bn = 64;
    if (bm_req > 0 && bn_req > 0) {
        if (bm_req >= 128 && bn_req >= 128) { bm = 128; bn = 128; }
        else if (bn_req >= 128) { bm = 64; bn = 128; }
    } else {
        const int64_t c128 = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
        const int64_t c64_128 = static_cast<int64_t>((M + 63) / 64) * ((N + 127) / 128);
        if (M >= 512 && N >= 512 && c128 >= 170) { bm = 128; bn = 128; }
        else if (N >= 128 && (c64_128 >= 32 || (M >= 64 && N >= 512))) { bm = 64; bn = 128; }
    }
    const int64_t base_ctas = static_cast<int64_t>((M + bm - 1) / bm) * ((N + bn - 1) / bn);
    if (base_ctas >= 170) return 0;
    const int32_t max_sk = static_cast<int32_t>(std::min<int64_t>(8, kMaxFp8SplitKBytes / out_f32));
    const int32_t sk = std::min(max_sk, std::min(max_k, static_cast<int32_t>((256 + base_ctas - 1) / base_ctas)));
    return (sk > 1) ? align_up_graph(static_cast<int64_t>(sk) * out_f32, kGraphArenaAlign) : 0;
}

inline int launch_elementwise_op(
    const void* a, const void* b, void* out, int64_t numel, int32_t sub,
    int64_t u2, int64_t u3, float c0, float c1, int32_t flags, cudaStream_t st) {
    if (numel <= 0) return 0;
    const bool fast_x2 = (flags == 0) && (sub != SM120_EW_CAST_BF16_F32) && (sub != SM120_EW_CAST_F32_BF16)
        && ((numel & 1) == 0) && (u2 == 0 || u2 == numel)
        && ((reinterpret_cast<uintptr_t>(a) & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 3) == 0)
        && (!b || (reinterpret_cast<uintptr_t>(b) & 3) == 0);
    if (fast_x2) {
        const int64_t n2 = numel >> 1;
        const int blks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(2048, (n2 + 255) / 256)));
        sm120_elementwise_bf16x2_kernel<<<blks, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat162*>(a), reinterpret_cast<const __nv_bfloat162*>(b),
            reinterpret_cast<__nv_bfloat162*>(out), n2, sub, c0, c1);
    } else {
        const int blks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(2048, (numel + 255) / 256)));
        sm120_elementwise_general_kernel<<<blks, 256, 0, st>>>(a, b, out, numel, sub, u2, u3, c0, c1, flags);
    }
    return static_cast<int>(cudaGetLastError());
}

int sm120_graph_dispatch_ops(Sm120GraphPlan* p, cudaStream_t st) {
    void* st_vp = reinterpret_cast<void*>(st);
    auto sp = [&](int32_t s) -> void* { return get_slot_ptr(p, s); };
    uint32_t active_aux_mask = 0u;
    uint32_t forked_aux_mask = 0u;
    int32_t lane_out_slot[kGraphMaxAuxStreams];
    int32_t lane_aux_out_slot[kGraphMaxAuxStreams];
    for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
        lane_out_slot[k] = -1;
        lane_aux_out_slot[k] = -1;
    }
    auto join_aux_streams = [&](uint32_t mask) -> int {
        uint32_t to_join = active_aux_mask & mask;
        if (to_join == 0u) return 0;
        for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
            if ((to_join & (1u << k)) == 0u) continue;
            cudaError_t e1 = cudaEventRecord(p->join_evs[k], p->aux_streams[k]);
            if (e1 != cudaSuccess) return static_cast<int>(e1);
            cudaError_t e2 = cudaStreamWaitEvent(st, p->join_evs[k], 0);
            if (e2 != cudaSuccess) return static_cast<int>(e2);
            lane_out_slot[k] = -1;
            lane_aux_out_slot[k] = -1;
        }
        active_aux_mask &= ~to_join;
        forked_aux_mask &= ~to_join;
        return 0;
    };
    auto select_tile_stream = [&](int32_t lane, void*& out_st_vp) -> int {
        if (lane <= 0 || lane > kGraphMaxAuxStreams) {
            out_st_vp = st_vp;
            return 0;
        }
        const int idx = lane - 1;
        if (!p->aux_streams[idx]) {
            cudaError_t ce = cudaStreamCreateWithFlags(&p->aux_streams[idx], cudaStreamNonBlocking);
            if (ce != cudaSuccess) return static_cast<int>(ce);
        }
        if (!p->fork_ev) {
            cudaError_t ce = cudaEventCreateWithFlags(&p->fork_ev, cudaEventDisableTiming);
            if (ce != cudaSuccess) return static_cast<int>(ce);
        }
        if (!p->join_evs[idx]) {
            cudaError_t ce = cudaEventCreateWithFlags(&p->join_evs[idx], cudaEventDisableTiming);
            if (ce != cudaSuccess) return static_cast<int>(ce);
        }
        if ((forked_aux_mask & (1u << idx)) == 0u) {
            if (forked_aux_mask == 0u) {
                cudaError_t e1 = cudaEventRecord(p->fork_ev, st);
                if (e1 != cudaSuccess) return static_cast<int>(e1);
            }
            cudaError_t e2 = cudaStreamWaitEvent(p->aux_streams[idx], p->fork_ev, 0);
            if (e2 != cudaSuccess) return static_cast<int>(e2);
            forked_aux_mask |= (1u << idx);
        }
        active_aux_mask |= (1u << idx);
        out_st_vp = reinterpret_cast<void*>(p->aux_streams[idx]);
        return 0;
    };
    for (int32_t i = 0; i < p->num_ops; ++i) {
        const Sm120OpDesc& op = p->ops[i];
        int rc = 0;
        if (op.op_kind == SM120_GRAPH_OP_STREAM_JOIN) {
            const uint32_t jmask = (op.u[0] > 0) ? static_cast<uint32_t>(op.u[0]) : 0x7Fu;
            rc = join_aux_streams(jmask);
            if (rc != 0) return rc;
            continue;
        }
        const bool is_tile_op =
            (op.op_kind == SM120_GRAPH_OP_TILE_PUBLISH ||
             op.op_kind == SM120_GRAPH_OP_TILE_AWAIT_FOLD ||
             op.op_kind == SM120_GRAPH_OP_NIC_PUBLISH ||
             op.op_kind == SM120_GRAPH_OP_NIC_AWAIT_FOLD);
        const int32_t tile_lane = is_tile_op ? sm120_unpack_tile_stream_lane(op.flags) : 0;
        // Selectively join ONLY aux lanes whose output slot is referenced by op.in_slots.
        if (!is_tile_op && active_aux_mask != 0u) {
            uint32_t dep_mask = 0u;
            for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
                if ((active_aux_mask & (1u << k)) == 0u) continue;
                const int32_t s0 = lane_out_slot[k];
                const int32_t s1 = lane_aux_out_slot[k];
                if (s0 < 0 && s1 < 0) continue;
                for (int j = 0; j < 8; ++j) {
                    const int32_t in_s = op.in_slots[j];
                    if (in_s >= 0 && (in_s == s0 || in_s == s1)) {
                        dep_mask |= (1u << k);
                        break;
                    }
                }
            }
            if (dep_mask != 0u) {
                rc = join_aux_streams(dep_mask);
                if (rc != 0) return rc;
            }
        }
        switch (op.op_kind) {
            case SM120_GRAPH_OP_LINEAR:
            case SM120_GRAPH_OP_CONTRACT: {
                const void *A = sp(op.in_slots[0]), *B = sp(op.in_slots[1]), *C = sp(op.in_slots[2]);
                void* O = sp(op.out_slots[0]);
                const int32_t batch = static_cast<int32_t>(op.u[0] > 0 ? op.u[0] : 1);
                const int32_t M = static_cast<int32_t>(op.u[1]), N = static_cast<int32_t>(op.u[2]), K = static_cast<int32_t>(op.u[3]);
                const int64_t lda = op.u[4], ldb = op.u[5], ldc = op.u[6], ldo = op.u[7];
                const int32_t ta = (op.flags & 1), tb = (op.flags >> 1) & 1, sym = (op.flags >> 2) & 1, act = (op.flags >> 4) & 0xF;
                const bool has_1d_bias = ((op.flags >> 8) & 1) != 0, has_aux_bs = ((op.flags >> 9) & 1) != 0;
                int64_t ba = 0, bb = 0, bc = 0, bo = 0;
                if (has_aux_bs) {
                    const int32_t aoff = static_cast<int32_t>((static_cast<uint32_t>(op.flags) >> 12) & 0x7FFFFu);
                    if (aoff + 4 <= p->num_aux_i64) { ba = p->aux_i64[aoff]; bb = p->aux_i64[aoff + 1]; bc = p->aux_i64[aoff + 2]; bo = p->aux_i64[aoff + 3]; }
                } else if (batch > 1) {
                    ba = (ta ? static_cast<int64_t>(K) : static_cast<int64_t>(M)) * lda;
                    bb = (tb ? static_cast<int64_t>(N) : static_cast<int64_t>(K)) * ldb;
                    bo = static_cast<int64_t>(M) * ldo; bc = bo;
                }
                const float alpha = (op.f[0] != 0.0f) ? op.f[0] : 1.0f, beta = has_1d_bias ? 0.0f : op.f[1], softcap = op.f[2];
                rc = sm120_contract_gemm_bf16_ex(
                    A, B, has_1d_bias ? nullptr : C, O, batch, M, N, K, lda, ldb, ldc, ldo,
                    ba, bb, bc, bo, ta, tb, sym, alpha, beta, has_1d_bias ? 0.0f : softcap, has_1d_bias ? 0 : act,
                    p->scratch_ptr, p->scratch_bytes, st_vp);
                if (rc != 0) return rc;
                if (has_1d_bias && C != nullptr) {
                    const int64_t tot = static_cast<int64_t>(batch) * M * N;
                    rc = launch_elementwise_op(O, C, O, tot, SM120_EW_ADD, N, 0, 0.0f, 0.0f, 0, st);
                    if (rc != 0) return rc;
                    if (softcap > 0.0f) { rc = launch_elementwise_op(O, nullptr, O, tot, SM120_EW_SOFTCAP, 0, 0, softcap, 0.0f, 0, st); if (rc != 0) return rc; }
                    if (act > 0) rc = launch_elementwise_op(O, nullptr, O, tot, (act == 1) ? SM120_EW_SILU : ((act == 2) ? SM120_EW_GELU : ((act == 3) ? SM120_EW_RELU : SM120_EW_TANH)), 0, 0, 0.0f, 0.0f, 0, st);
                }
                break;
            }
            case SM120_GRAPH_OP_CONTRACT_FP8: {
                const void *A = sp(op.in_slots[0]), *B = sp(op.in_slots[1]), *sa = sp(op.in_slots[2]), *sb = sp(op.in_slots[3]), *C = sp(op.in_slots[4]);
                void* O = sp(op.out_slots[0]);
                const int32_t M = static_cast<int32_t>(op.u[1]), N = static_cast<int32_t>(op.u[2]), K = static_cast<int32_t>(op.u[3]);
                const int64_t lda = op.u[4], ldb = op.u[5], ldo = op.u[7];
                const int32_t sym = (op.flags >> 2) & 1, act = (op.flags >> 4) & 0xF;
                const bool has_hint = ((op.flags >> 8) & 1) != 0, is_gemv = ((op.flags >> 13) & 1) != 0;
                const int32_t way_hint = (op.flags >> 9) & 0xF;
                const int32_t sk_hint = (has_hint || is_gemv) ? static_cast<int32_t>(op.u[6]) : 0;
                const int64_t ldc = (has_hint || is_gemv) ? ldo : op.u[6];
                const float alpha = (op.f[0] != 0.0f) ? op.f[0] : 1.0f;
                rc = -1;
                if (!sym && (is_gemv || (has_hint && way_hint == 6)) && M <= 16) {
                    rc = sm120_contract_gemm_fp8_e4m3_way(A, B, sa, sb, C, O, M, N, K, lda, ldb, ldc, ldo, 6, sk_hint, alpha, op.f[1], op.f[2], act, p->scratch_ptr, p->scratch_bytes, st_vp);
                } else if (!sym && has_hint && way_hint >= 0 && way_hint <= 5
                    && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0)
                    && ((lda & 15) == 0) && ((ldb & 15) == 0) && K >= 16) {
                    rc = sm120_contract_gemm_fp8_e4m3_way(A, B, sa, sb, C, O, M, N, K, lda, ldb, ldc, ldo, way_hint, sk_hint, alpha, op.f[1], op.f[2], act, p->scratch_ptr, p->scratch_bytes, st_vp);
                }
                if (rc < 0) {
                    rc = sm120_contract_gemm_fp8_e4m3_ex(A, B, sa, sb, C, O, M, N, K, lda, ldb, ldc, ldo, sym, alpha, op.f[1], op.f[2], act, p->scratch_ptr, p->scratch_bytes, st_vp);
                }
                break;
            }
            case SM120_GRAPH_OP_GATE_UP_ACT: {
                const void *X = sp(op.in_slots[0]), *Wg = sp(op.in_slots[1]), *Wu = sp(op.in_slots[2]);
                void *Out = sp(op.out_slots[0]), *UpScr = sp(op.out_slots[1]), *sk_ptr = p->scratch_ptr;
                const int32_t M = static_cast<int32_t>(op.u[0]), N = static_cast<int32_t>(op.u[1]), K = static_cast<int32_t>(op.u[2]);
                int64_t sk_bytes = p->scratch_bytes;
                if (UpScr == nullptr) {
                    const int64_t up_off = align_up_graph(static_cast<int64_t>(M) * N * 2, kGraphArenaAlign);
                    if (!p->scratch_ptr || p->scratch_bytes < static_cast<int64_t>(M) * N * 2) return static_cast<int>(cudaErrorInvalidValue);
                    UpScr = p->scratch_ptr;
                    sk_ptr = (p->scratch_bytes > up_off) ? reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(p->scratch_ptr) + up_off) : nullptr;
                    sk_bytes = std::max<int64_t>(0, p->scratch_bytes - up_off);
                }
                const int64_t ldx = (op.u[4] > 0) ? op.u[4] : K, ldg = (op.u[5] > 0) ? op.u[5] : K, ldu = (op.u[6] > 0) ? op.u[6] : K;
                rc = sm120_contract_gemm_bf16_ex(X, Wg, nullptr, Out, 1, M, N, K, ldx, ldg, N, N, 0, 0, 0, 0, 0, op.flags & 1, 0, 1.0f, 0.0f, 0.0f, static_cast<int32_t>(op.u[3]), sk_ptr, sk_bytes, st_vp);
                if (rc != 0) return rc;
                rc = sm120_contract_gemm_bf16_ex(X, Wu, nullptr, UpScr, 1, M, N, K, ldx, ldu, N, N, 0, 0, 0, 0, 0, (op.flags >> 1) & 1, 0, 1.0f, 0.0f, 0.0f, 0, sk_ptr, sk_bytes, st_vp);
                if (rc != 0) return rc;
                rc = launch_elementwise_op(Out, UpScr, Out, static_cast<int64_t>(M) * N, SM120_EW_MUL, 0, 0, 0.0f, 0.0f, 0, st);
                break;
            }
            case SM120_GRAPH_OP_RMS_NORM:
            case SM120_GRAPH_OP_CROSSING_SUM_NORM:
                if (op.u[0] > 0 && op.u[1] > 0) {
                    sm120_rms_norm_bf16_kernel<<<static_cast<unsigned int>(op.u[0]), 256, 0, st>>>(
                        sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]), sp(op.in_slots[4]),
                        sp(op.out_slots[0]), sp(op.out_slots[1]), op.u[0], op.u[1], op.f[0], op.flags);
                    rc = static_cast<int>(cudaGetLastError());
                }
                break;
            case SM120_GRAPH_OP_HEAD_NORM_ROPE:
                if ((op.flags & 1) != 0) {
                    const int32_t B = static_cast<int32_t>(op.u[0]), H = static_cast<int32_t>(op.u[1]), S = static_cast<int32_t>(op.u[2]), D = static_cast<int32_t>(op.u[3]);
                    if (B > 0 && H > 0 && S > 0 && D > 0) {
                        sm120_standalone_rope_bf16_kernel<<<dim3(B * H, S, 1), 256, 0, st>>>(
                            reinterpret_cast<const __nv_bfloat16*>(sp(op.in_slots[0])), sp(op.in_slots[1]), sp(op.in_slots[2]),
                            reinterpret_cast<const __nv_bfloat16*>(sp(op.in_slots[3])), reinterpret_cast<__nv_bfloat16*>(sp(op.out_slots[0])), B * H, S, D, op.f[0], (op.flags >> 1) & 1);
                        rc = static_cast<int>(cudaGetLastError());
                    }
                } else {
                    const int32_t B_tot = static_cast<int32_t>(op.u[0]), h_q = static_cast<int32_t>(op.u[1]), h_kv = static_cast<int32_t>(op.u[2]);
                    const int32_t D = static_cast<int32_t>(op.u[4]), rpack = static_cast<int32_t>(op.u[5]), n_hd = h_q + 2 * h_kv;
                    if (B_tot > 0 && n_hd > 0 && D > 0) {
                        sm120_head_norm_rope_kv_bf16_kernel<<<dim3(B_tot, n_hd, 1), 256, 0, st>>>(
                            reinterpret_cast<const __nv_bfloat16*>(sp(op.in_slots[0])), reinterpret_cast<const __nv_bfloat16*>(sp(op.in_slots[1])),
                            reinterpret_cast<const __nv_bfloat16*>(sp(op.in_slots[2])), sp(op.in_slots[3]), reinterpret_cast<const float*>(sp(op.in_slots[4])),
                            reinterpret_cast<__nv_bfloat16*>(sp(op.out_slots[0])), reinterpret_cast<__nv_bfloat16*>(sp(op.out_slots[1])),
                            reinterpret_cast<__nv_bfloat16*>(sp(op.out_slots[2])), B_tot, h_q, h_kv, D, rpack & 0x7F, (rpack & 0x80) ? 1 : 0,
                            std::max<int32_t>(1, (rpack >> 8) & 0xFFFF), static_cast<int32_t>(op.u[6]), static_cast<int32_t>(op.u[7]), op.f[0], op.f[1], (op.flags >> 2) & 1);
                        rc = static_cast<int>(cudaGetLastError());
                    }
                }
                break;
            case SM120_GRAPH_OP_ELEMENTWISE:
                rc = launch_elementwise_op(sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.out_slots[0]), op.u[0], static_cast<int32_t>(op.u[1]), op.u[2], op.u[3], op.f[0], op.f[1], op.flags, st);
                break;
            case SM120_GRAPH_OP_EMBEDDING:
            case SM120_GRAPH_OP_GATHER_ROWS: {
                const bool is_emb = (op.op_kind == SM120_GRAPH_OP_EMBEDDING);
                const int64_t B = op.u[0], D = is_emb ? op.u[1] : op.u[2], V = is_emb ? op.u[2] : op.u[1];
                if (B > 0 && D > 0) {
                    sm120_embedding_bf16_kernel<<<static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(B, 65535))), 256, 0, st>>>(
                        sp(is_emb ? op.in_slots[0] : op.in_slots[1]), sp(is_emb ? op.in_slots[1] : op.in_slots[0]),
                        sp(op.out_slots[0]), B, D, V, (is_emb && op.f[0] != 0.0f) ? op.f[0] : 1.0f, op.flags);
                    rc = static_cast<int>(cudaGetLastError());
                }
                break;
            }
            case SM120_GRAPH_OP_CONCAT: {
                const int64_t M = op.u[0], K0 = op.u[1], K1 = op.u[2], eb = (op.u[3] > 0) ? op.u[3] : 2, tot = M * (K0 + K1);
                if (tot > 0) {
                    const int blks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(2048, (tot + 255) / 256)));
                    if (eb == 4) sm120_concat_typed_kernel<uint32_t><<<blks, 256, 0, st>>>(reinterpret_cast<const uint32_t*>(sp(op.in_slots[0])), reinterpret_cast<const uint32_t*>(sp(op.in_slots[1])), reinterpret_cast<uint32_t*>(sp(op.out_slots[0])), M, K0, K1);
                    else sm120_concat_typed_kernel<uint16_t><<<blks, 256, 0, st>>>(reinterpret_cast<const uint16_t*>(sp(op.in_slots[0])), reinterpret_cast<const uint16_t*>(sp(op.in_slots[1])), reinterpret_cast<uint16_t*>(sp(op.out_slots[0])), M, K0, K1);
                    rc = static_cast<int>(cudaGetLastError());
                }
                break;
            }
            case SM120_GRAPH_OP_TRANSPOSE: {
                const int64_t A = op.u[0], B = op.u[1], C = (op.u[2] > 0) ? op.u[2] : 1, eb = (op.u[3] > 0) ? op.u[3] : 2, bt = (op.u[4] > 0) ? op.u[4] : 1, tot = bt * A * B * C;
                if (tot > 0) {
                    const int blks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(2048, (tot + 255) / 256)));
                    if (eb == 4) sm120_transpose_typed_kernel<uint32_t><<<blks, 256, 0, st>>>(reinterpret_cast<const uint32_t*>(sp(op.in_slots[0])), reinterpret_cast<uint32_t*>(sp(op.out_slots[0])), bt, A, B, C);
                    else sm120_transpose_typed_kernel<uint16_t><<<blks, 256, 0, st>>>(reinterpret_cast<const uint16_t*>(sp(op.in_slots[0])), reinterpret_cast<uint16_t*>(sp(op.out_slots[0])), bt, A, B, C);
                    rc = static_cast<int>(cudaGetLastError());
                }
                break;
            }
            case SM120_GRAPH_OP_ZERO_F32: {
                void* dst = sp(op.out_slots[0]); const int64_t nb = op.u[0] * ((op.u[1] > 0) ? op.u[1] : 4);
                if (dst && nb > 0) rc = static_cast<int>(cudaMemsetAsync(dst, 0, static_cast<size_t>(nb), st));
                break;
            }
            case SM120_GRAPH_OP_FA4_BF16: {
                if (!p->fa4_tbl.fa4_bf16 || op.u[7] < 0 || op.u[7] + 25 > p->num_aux_i64) return static_cast<int>(cudaErrorInvalidValue);
                const int64_t* ax = p->aux_i64 + op.u[7];
                int b_dims[4] = { static_cast<int>(ax[1]), static_cast<int>(ax[2]), static_cast<int>(ax[3]), static_cast<int>(ax[4]) };
                rc = p->fa4_tbl.fa4_bf16(
                    sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.out_slots[0]), sp(op.out_slots[1]),
                    static_cast<int>(op.u[0]), static_cast<int>(op.u[1]), static_cast<int>(op.u[2]), static_cast<int>(op.u[3]),
                    static_cast<int>(ax[0]), b_dims, ax + 5, ax + 9, ax + 13, ax + 17, ax[21], ax[22], ax[23], ax[24],
                    op.f[0], op.f[1], op.flags & 1, static_cast<int>(op.u[5]), static_cast<int>(op.u[4]), st_vp);
                break;
            }
            case SM120_GRAPH_OP_PACK_DOMAIN: {
                const int32_t pk = static_cast<int32_t>(op.u[0]);
                const int64_t rows = op.u[1], K = op.u[2], k_bf16 = op.u[3], batch = op.u[4], seq = op.u[5];
                const int64_t K_raw = (op.u[6] > 0) ? op.u[6] : K;
                const int32_t prod_mode = op.flags & 3;
                const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(sp(op.in_slots[0]));
                const void* src1 = sp(op.in_slots[1]);
                const int32_t* perm = reinterpret_cast<const int32_t*>(sp(op.in_slots[2]));
                const float eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
                const bool need_fused = (prod_mode != 0) || (perm != nullptr) || (K_raw != K);
                if (pk == 0 || pk == 2) {
                    if (need_fused) {
                        if (pk == 0) sm120_pack_row_op_kernel<0, true><<<static_cast<unsigned int>(rows), 256, 0, st>>>(src, src1, perm, reinterpret_cast<uint8_t*>(sp(op.out_slots[0])), reinterpret_cast<float*>(sp(op.out_slots[1])), rows, K, K_raw, op.flags, eps);
                        else sm120_pack_row_op_kernel<2, true><<<static_cast<unsigned int>(rows), 256, 0, st>>>(src, src1, perm, reinterpret_cast<uint8_t*>(sp(op.out_slots[0])), reinterpret_cast<float*>(sp(op.out_slots[1])), rows, K, K_raw, op.flags, eps);
                    } else {
                        const int blks = static_cast<int>((rows + 7) / 8);
                        if (pk == 0) sm120_pack_row_op_kernel<0, false><<<blks, 256, 0, st>>>(src, nullptr, nullptr, reinterpret_cast<uint8_t*>(sp(op.out_slots[0])), reinterpret_cast<float*>(sp(op.out_slots[1])), rows, K, K, 0, eps);
                        else sm120_pack_row_op_kernel<2, false><<<blks, 256, 0, st>>>(src, nullptr, nullptr, reinterpret_cast<uint8_t*>(sp(op.out_slots[0])), reinterpret_cast<float*>(sp(op.out_slots[1])), rows, K, K, 0, eps);
                    }
                } else if (pk == 1) {
                    sm120_pack_col_vt_fp8_kernel<<<static_cast<int>((batch * K + 7) / 8), 256, 0, st>>>(src, reinterpret_cast<uint8_t*>(sp(op.out_slots[0])), reinterpret_cast<float*>(sp(op.out_slots[1])), batch, seq, K);
                } else if (pk == 3) {
                    sm120_pack_mixed_bf16_nvfp4_kernel<<<static_cast<unsigned int>(rows), 256, 0, st>>>(src, src1, perm, reinterpret_cast<__nv_bfloat16*>(sp(op.out_slots[0])), reinterpret_cast<uint8_t*>(sp(op.out_slots[1])), reinterpret_cast<uint8_t*>(sp(op.out_slots[2])), rows, K, K_raw, k_bf16, op.flags, eps);
                } else if (pk == 4) {
                    float* sc_p = reinterpret_cast<float*>(sp(op.out_slots[1]));
                    uint8_t* dst_p = reinterpret_cast<uint8_t*>(sp(op.out_slots[0]));
                    if (rows > 0 && K > 0 && (rows * K <= 16384) && (prod_mode != 1 || rows <= 256)) {
                        sm120_pack_tensor_fp8_single_block_kernel<<<1, 512, 0, st>>>(src, src1, perm, dst_p, sc_p, rows, K, K_raw, op.flags, eps);
                    } else {
                        cudaMemsetAsync(sc_p, 0, sizeof(float), st);
                        if (need_fused) {
                            sm120_pack_tensor_fp8_amax_op_kernel<true><<<static_cast<unsigned int>(rows), 256, 0, st>>>(src, src1, perm, sc_p, rows, K_raw, op.flags, eps);
                            sm120_pack_tensor_fp8_quant_op_kernel<true><<<static_cast<unsigned int>(rows), 256, 0, st>>>(src, src1, perm, dst_p, sc_p, rows, K, K_raw, op.flags, eps);
                        } else {
                            const int64_t tot = rows * K; const int blks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(512, (tot + 255) / 256)));
                            sm120_pack_tensor_fp8_amax_op_kernel<false><<<blks, 256, 0, st>>>(src, nullptr, nullptr, sc_p, rows, K, 0, eps);
                            sm120_pack_tensor_fp8_quant_op_kernel<false><<<blks, 256, 0, st>>>(src, nullptr, nullptr, dst_p, sc_p, rows, K, K, 0, eps);
                        }
                    }
                } else return static_cast<int>(cudaErrorInvalidValue);
                rc = static_cast<int>(cudaGetLastError());
                break;
            }
            case SM120_GRAPH_OP_FA4_TYPED: {
                const int32_t sub = (op.flags >> 4) & 0xF, causal = op.flags & 1;
                if (sub == 1) {
                    if (!p->fa4_tbl.fa4_fp8_full) return static_cast<int>(cudaErrorInvalidValue);
                    rc = p->fa4_tbl.fa4_fp8_full(sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]), sp(op.in_slots[4]), sp(op.in_slots[5]),
                        sp(op.out_slots[0]), static_cast<int>(op.u[0]), static_cast<int>(op.u[1]), static_cast<int>(op.u[2]), static_cast<int>(op.u[3]), op.f[0], causal, static_cast<int>(op.u[5]), st_vp);
                } else if (sub == 2 || sub == 3) {
                    Sm120Fa4QuantFn fn = (sub == 2) ? p->fa4_tbl.fa4_fp8 : p->fa4_tbl.fa4_i8;
                    if (!fn || op.u[7] < 0 || op.u[7] + 25 > p->num_aux_i64) return static_cast<int>(cudaErrorInvalidValue);
                    const int64_t* ax = p->aux_i64 + op.u[7];
                    int b_dims[4] = { static_cast<int>(ax[1]), static_cast<int>(ax[2]), static_cast<int>(ax[3]), static_cast<int>(ax[4]) };
                    rc = fn(sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]), sp(op.in_slots[4]), sp(op.out_slots[0]),
                        static_cast<int>(op.u[0]), static_cast<int>(op.u[1]), static_cast<int>(op.u[2]), static_cast<int>(op.u[3]),
                        static_cast<int>(ax[0]), b_dims, ax + 5, ax + 9, ax + 13, ax + 17, ax[21], ax[22], ax[23], ax[24], op.f[0], causal, static_cast<int>(op.u[5]), st_vp);
                } else if (sub == 4) {
                    if (!p->fa4_tbl.fa4_mixed_nvfp4) return static_cast<int>(cudaErrorInvalidValue);
                    rc = p->fa4_tbl.fa4_mixed_nvfp4(sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]), sp(op.in_slots[4]), sp(op.in_slots[5]), sp(op.in_slots[6]),
                        sp(op.out_slots[0]), static_cast<int>(op.u[0]), static_cast<int>(op.u[1]), static_cast<int>(op.u[4]), static_cast<int>(op.u[6]),
                        static_cast<int>(op.u[2]), static_cast<int>(op.u[3]), op.f[0], causal, static_cast<int>(op.u[5]), st_vp);
                } else return static_cast<int>(cudaErrorInvalidValue);
                break;
            }
            case SM120_GRAPH_OP_CONTRACT_MIXED_NVFP4:
                if (!p->fa4_tbl.contract_mixed_nvfp4) return static_cast<int>(cudaErrorInvalidValue);
                rc = p->fa4_tbl.contract_mixed_nvfp4(
                    sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]),
                    sp(op.in_slots[4]), sp(op.in_slots[5]), sp(op.out_slots[0]),
                    static_cast<int>(op.u[0]), static_cast<int>(op.u[1]), static_cast<int>(op.u[2]), static_cast<int>(op.u[3]),
                    (op.f[0] != 0.0f) ? op.f[0] : 1.0f, op.f[1], op.flags & 0xF,
                    static_cast<int>(op.u[4]), static_cast<int>(op.u[5]), static_cast<int>(op.u[7]), static_cast<int>(op.u[6]),
                    op.flags & 0x80, p->scratch_ptr, p->scratch_bytes, st_vp);
                break;
            case SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD: {
                const int32_t nb = static_cast<int32_t>(op.u[0]), blk = static_cast<int32_t>(op.u[1]), h_q = static_cast<int32_t>(op.u[2]), h_kv = static_cast<int32_t>(op.u[3]);
                const int32_t D = static_cast<int32_t>(op.u[4]), kctx = static_cast<int32_t>(op.u[5]), kbas = static_cast<int32_t>(op.u[6]), u7 = static_cast<int32_t>(op.u[7]);
                const int32_t G = (h_kv > 0) ? (h_q / h_kv) : 1;
                const bool has_fb = ((u7 & 4) != 0) && (op.in_slots[7] >= 0), fb_3d = ((op.flags >> 1) & 1) != 0;
                const int32_t fbm = has_fb ? (fb_3d ? 1 : 2) : 0, kfar = has_fb ? (fb_3d ? kctx : std::max<int32_t>(0, kctx - kbas)) : 0;
                const int64_t fb_sb = has_fb ? (fb_3d ? static_cast<int64_t>(h_q) * kctx : static_cast<int64_t>(kfar)) : 0, fb_sh = (has_fb && fb_3d) ? static_cast<int64_t>(kctx) : 0;
                const int64_t qs0 = static_cast<int64_t>(blk) * h_q * D, qs1 = static_cast<int64_t>(G) * D, qs3 = static_cast<int64_t>(h_q) * D;
                const int64_t kds0 = static_cast<int64_t>(blk) * h_kv * D, kds2 = static_cast<int64_t>(h_kv) * D, ls0 = static_cast<int64_t>(blk) * h_q;
                void* lse_p = sp(op.out_slots[1]); if (!lse_p) lse_p = p->scratch_ptr;
                rc = sm120_draft_gather_gqa_fwd_bf16(
                    sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]), sp(op.in_slots[4]),
                    sp(op.in_slots[5]), sp(op.in_slots[6]), has_fb ? sp(op.in_slots[7]) : nullptr, sp(op.out_slots[0]), lse_p,
                    p->scratch_ptr, p->scratch_bytes, qs0, qs1, D, qs3, kds2, D, kds2, D, kds0, D, kds2, kds0, D, kds2,
                    qs0, qs1, D, qs3, ls0, G, 1, h_q, kctx, fb_sb, fb_sh, op.f[0], nb, h_kv, G, blk, D, kctx, kbas, kfar,
                    u7 & 3, std::max<int32_t>(1, (u7 >> 8) & 0xFF), fbm, op.flags & 1, st_vp);
                break;
            }
            case SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD:
                rc = sm120_lm_head_topk_ce_bwd_bf16(
                    sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]), sp(op.in_slots[4]),
                    sp(op.out_slots[0]), sp(op.out_slots[1]), sp(op.out_slots[2]), p->scratch_ptr, p->scratch_bytes,
                    static_cast<int32_t>(op.u[0]), static_cast<int32_t>(op.u[1]), static_cast<int32_t>(op.u[2]), static_cast<int32_t>(op.u[3]), op.f[0], op.flags & 1, st_vp);
                break;
            case SM120_GRAPH_OP_OPT_ADAMW: {
                if (op.u[4] < 0 || op.u[4] + 8 > p->num_aux_f32) return static_cast<int>(cudaErrorInvalidValue);
                const float* fp = p->aux_f32 + op.u[4];
                rc = sm120_fused_adamw_flat_bf16(sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]), sp(op.in_slots[4]),
                    fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6], fp[7], static_cast<int32_t>(op.u[1]), static_cast<int32_t>(op.u[2]), op.u[0], st_vp);
                break;
            }
            case SM120_GRAPH_OP_OPT_MUON_NS: {
                const int32_t rows = static_cast<int32_t>(op.u[0]), cols = static_cast<int32_t>(op.u[1]), steps = static_cast<int32_t>(op.u[2] > 0 ? op.u[2] : 3);
                if ((op.flags & 1) != 0) {
                    rc = sm120_polar_express_bf16(sp(op.in_slots[0]), sp(op.out_slots[0]), p->scratch_ptr, p->scratch_bytes, rows, cols, steps, nullptr, op.f[0] > 0.0f ? op.f[0] : 1e-7f, static_cast<int32_t>(op.u[5]), st_vp);
                } else {
                    if (op.u[6] < 0 || op.u[6] + 6 > p->num_aux_f32) return static_cast<int>(cudaErrorInvalidValue);
                    const float* fp = p->aux_f32 + op.u[6];
                    rc = sm120_fused_muon_ns_step_bf16(sp(op.in_slots[0]), sp(op.in_slots[1]), sp(op.in_slots[2]), sp(op.in_slots[3]),
                        p->scratch_ptr, p->scratch_bytes, rows, cols, steps, nullptr, fp[0], fp[1], fp[2], fp[3], fp[4], fp[5],
                        static_cast<int32_t>(op.u[3]), static_cast<int32_t>(op.u[4]), static_cast<int32_t>(op.u[5]), st_vp);
                }
                break;
            }
            case SM120_GRAPH_OP_TILE_PUBLISH: {
                if (!p->fa4_tbl.tile_publish) return static_cast<int>(cudaErrorInvalidValue);
                void* op_st_vp = st_vp;
                rc = select_tile_stream(tile_lane, op_st_vp);
                if (rc != 0) return rc;
                Sm120TilePublishDesc d{};
                d.src = sp(op.in_slots[0]);
                d.local_dst = sp(op.out_slots[0]);
                d.peer_dst = sp(op.out_slots[1]);
                d.row_indices = sp(op.in_slots[1]);
                d.dev_row_count = sp(op.in_slots[2]);
                d.dev_seq = sp(op.in_slots[3]);
                d.dev_done = sp(op.in_slots[4]);
                d.peer_flag = sp(op.out_slots[2]);
                d.aux_src[0] = sp(op.in_slots[5]);
                d.aux_peer_dst[0] = sp(op.out_slots[3]);
                d.num_rows = op.u[0];
                d.row_elems = op.u[1];
                d.src_row_limit = op.u[2];
                d.aux_row_bytes[0] = op.u[3];
                d.num_aux = (d.aux_src[0] && d.aux_row_bytes[0] > 0) ? 1 : 0;
                const Sm120UnpackedTilePubFlags uf = sm120_unpack_tile_pub_flags(op.flags);
                d.wire_codec = uf.wire_codec;
                d.index_mode = uf.index_mode;
                d.vc_id = uf.vc_id;
                d.flags = uf.tile_flags;
                rc = p->fa4_tbl.tile_publish(&d, op_st_vp);
                if (rc == 0 && tile_lane > 0) {
                    if (uf.explicit_join) {
                        rc = join_aux_streams(1u << (tile_lane - 1));
                    } else {
                        lane_out_slot[tile_lane - 1] = op.out_slots[0];
                        lane_aux_out_slot[tile_lane - 1] = op.out_slots[1];
                    }
                }
                break;
            }
            case SM120_GRAPH_OP_TILE_AWAIT_FOLD: {
                if (!p->fa4_tbl.tile_await_fold) return static_cast<int>(cudaErrorInvalidValue);
                void* op_st_vp = st_vp;
                rc = select_tile_stream(tile_lane, op_st_vp);
                if (rc != 0) return rc;
                Sm120TileAwaitFoldDesc d{};
                d.out = sp(op.out_slots[0]);
                d.out_aux = sp(op.out_slots[1]);
                d.local_src = sp(op.in_slots[0]);
                d.peer_src = sp(op.in_slots[1]);
                d.local_aux = sp(op.in_slots[2]);
                d.peer_aux = sp(op.in_slots[3]);
                d.row_indices = sp(op.in_slots[4]);
                d.local_flag = sp(op.in_slots[5]);
                d.dev_seq = sp(op.in_slots[6]);
                d.num_rows = op.u[0];
                d.row_elems = op.u[1];
                const Sm120UnpackedTileFoldFlags uf = sm120_unpack_tile_fold_flags(op.flags);
                d.wire_codec = uf.wire_codec;
                d.index_mode = uf.index_mode;
                d.monoid_op = uf.monoid_op;
                d.vc_id = uf.vc_id;
                d.flags = uf.tile_flags;
                rc = p->fa4_tbl.tile_await_fold(&d, op_st_vp);
                if (rc == 0 && tile_lane > 0) {
                    if (uf.explicit_join) {
                        rc = join_aux_streams(1u << (tile_lane - 1));
                    } else {
                        lane_out_slot[tile_lane - 1] = op.out_slots[0];
                        lane_aux_out_slot[tile_lane - 1] = op.out_slots[1];
                    }
                }
                break;
            }
            case SM120_GRAPH_OP_NIC_PUBLISH:
            case SM120_GRAPH_OP_NIC_AWAIT_FOLD: {
                const bool is_pub = (op.op_kind == SM120_GRAPH_OP_NIC_PUBLISH);
                Sm120NicRailGraphOpFn fn = is_pub ? p->nic_publish : p->nic_await_fold;
                if (!fn) return static_cast<int>(cudaErrorInvalidValue);
                void* op_st_vp = st_vp;
                rc = select_tile_stream(tile_lane, op_st_vp);
                if (rc != 0) return rc;
                Sm120NicRailGraphOpDesc d{};
                d.nic_handle = (op.in_slots[3] >= 0)
                    ? sp(op.in_slots[3])
                    : reinterpret_cast<void*>(static_cast<uintptr_t>(op.u[4]));
                d.local_src = sp(op.in_slots[0]);
                d.local_aux = sp(op.in_slots[1]);
                d.row_indices = sp(op.in_slots[2]);
                d.out = sp(op.out_slots[0]);
                d.out_aux = sp(op.out_slots[1]);
                d.num_rows = op.u[0];
                d.row_elems = op.u[1];
                d.aux_row_bytes = op.u[2];
                d.rail_idx = static_cast<int32_t>(op.u[3]);
                const Sm120UnpackedTileFoldFlags uf = sm120_unpack_tile_fold_flags(op.flags);
                d.wire_codec = uf.wire_codec;
                d.index_mode = uf.index_mode;
                d.monoid_op = uf.monoid_op;
                d.vc_id = uf.vc_id;
                d.flags = uf.tile_flags;
                rc = fn(&d, op_st_vp);
                if (rc == 0 && tile_lane > 0) {
                    if (uf.explicit_join) {
                        rc = join_aux_streams(1u << (tile_lane - 1));
                    } else {
                        lane_out_slot[tile_lane - 1] = op.out_slots[0];
                        lane_aux_out_slot[tile_lane - 1] = op.out_slots[1];
                    }
                }
                break;
            }
            case SM120_GRAPH_OP_CU_FUNCTION: {
                const Sm120CuFuncLaunchDesc* ld = validate_cu_func_op(op, p->num_slots);
                if (!ld) return static_cast<int>(cudaErrorInvalidValue);
                void* local_params[SM120_CU_FUNC_MAX_PARAMS];
                void** launch_params = reinterpret_cast<void**>(static_cast<uintptr_t>(ld->kernel_params));
                if ((op.flags & SM120_CU_FUNC_FLAG_BIND_SLOTS) != 0) {
                    const int32_t nparams = static_cast<int32_t>(op.u[3]);
                    memcpy(local_params, launch_params, static_cast<size_t>(nparams) * sizeof(void*));
                    const uint64_t in_map = static_cast<uint64_t>(op.u[1]);
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t pidx = static_cast<uint32_t>((in_map >> (k * 8)) & 0xFFu);
                        if (pidx != 0xFFu) {
                            local_params[pidx] = &p->slot_ptrs[op.in_slots[k]];
                        }
                    }
                    const uint64_t out_map = static_cast<uint64_t>(op.u[2]);
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t pidx = static_cast<uint32_t>((out_map >> (k * 8)) & 0xFFu);
                        if (pidx != 0xFFu) {
                            local_params[pidx] = &p->slot_ptrs[op.out_slots[k]];
                        }
                    }
                    launch_params = local_params;
                }
                const CUresult cres = cuLaunchKernel(
                    reinterpret_cast<CUfunction>(static_cast<uintptr_t>(ld->cu_func)),
                    ld->grid_x, ld->grid_y, ld->grid_z,
                    ld->block_x, ld->block_y, ld->block_z,
                    ld->smem_bytes,
                    reinterpret_cast<CUstream>(st),
                    launch_params,
                    nullptr);
                rc = (cres == CUDA_SUCCESS) ? 0 : static_cast<int>(cres);
                break;
            }
            default: return static_cast<int>(cudaErrorInvalidValue);
        }
        if (rc != 0) return rc;
    }
    if (active_aux_mask != 0u) {
        int rc = join_aux_streams(0x7Fu);
        if (rc != 0) return rc;
    }
    return 0;
}

}  // namespace

// ============================================================================
// C ABI Entrypoints
// ============================================================================

extern "C" {

void sm120_graph_destroy(void* handle) {
    Sm120GraphPlan* p = reinterpret_cast<Sm120GraphPlan*>(handle);
    if (!p) return;
    if (p->graph_exec) cudaGraphExecDestroy(p->graph_exec);
    if (p->cap_stream) cudaStreamDestroy(p->cap_stream);
    if (p->fork_ev) cudaEventDestroy(p->fork_ev);
    for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
        if (p->aux_streams[k]) cudaStreamDestroy(p->aux_streams[k]);
        if (p->join_evs[k]) cudaEventDestroy(p->join_evs[k]);
    }
    if (p->arena_ptr) cudaFree(p->arena_ptr);
    if (p->scratch_ptr) cudaFree(p->scratch_ptr);
    free(p->ops); free(p->slot_arena_off); free(p->slot_alias_base); free(p->slot_alias_off);
    free(p->slot_ptrs); free(p->last_io_ptrs); free(p->aux_i64); free(p->aux_f32); free(p);
}

void* sm120_graph_create(
    const Sm120OpDesc* ops, int32_t num_ops, const int64_t* slot_bytes, int32_t num_slots, int32_t num_io,
    const int32_t* slot_alias_base, const int64_t* slot_alias_offset, int64_t scratch_bytes,
    int32_t enable_cuda_graph, void* fa4_bf16_fn,
    const int64_t* aux_i64, int32_t num_aux_i64, const float* aux_f32, int32_t num_aux_f32) {
    if (num_ops < 0 || num_slots < 0 || num_io < 0 || num_io > num_slots) return nullptr;
    if ((num_ops > 0 && !ops) || (num_slots > 0 && !slot_bytes)) return nullptr;

    int64_t need_scr = scratch_bytes;
    bool needs_nic_pub = false, needs_nic_await = false;
    for (int32_t i = 0; i < num_ops; ++i) {
        const Sm120OpDesc& op = ops[i];
        if (!is_valid_graph_op_kind(op.op_kind)) return nullptr;
        if (op.op_kind == SM120_GRAPH_OP_NIC_PUBLISH) needs_nic_pub = true;
        if (op.op_kind == SM120_GRAPH_OP_NIC_AWAIT_FOLD) needs_nic_await = true;
        if ((op.op_kind == SM120_GRAPH_OP_FA4_BF16 || op.op_kind == SM120_GRAPH_OP_FA4_TYPED || op.op_kind == SM120_GRAPH_OP_CONTRACT_MIXED_NVFP4 || op.op_kind == SM120_GRAPH_OP_TILE_PUBLISH || op.op_kind == SM120_GRAPH_OP_TILE_AWAIT_FOLD) && !fa4_bf16_fn) return nullptr;
        for (int k = 0; k < 8; ++k) if (op.in_slots[k] >= num_slots || op.in_slots[k] < -1) return nullptr;
        for (int k = 0; k < 4; ++k) if (op.out_slots[k] >= num_slots || op.out_slots[k] < -1) return nullptr;
        if (op.op_kind == SM120_GRAPH_OP_CU_FUNCTION) {
            if (!validate_cu_func_op(op, num_slots)) return nullptr;
        } else if (op.op_kind == SM120_GRAPH_OP_LINEAR || op.op_kind == SM120_GRAPH_OP_CONTRACT) {
            const int32_t bt = static_cast<int32_t>(op.u[0] > 0 ? op.u[0] : 1);
            need_scr = std::max(need_scr, sm120_contract_gemm_scratch_bytes(bt, static_cast<int32_t>(op.u[1]), static_cast<int32_t>(op.u[2]), static_cast<int32_t>(op.u[3]), op.flags & 1, (op.flags >> 1) & 1, (op.flags >> 2) & 1));
        } else if (op.op_kind == SM120_GRAPH_OP_GATE_UP_ACT) {
            const int32_t M = static_cast<int32_t>(op.u[0]), N = static_cast<int32_t>(op.u[1]), K = static_cast<int32_t>(op.u[2]);
            const int64_t up_off = (op.out_slots[1] < 0) ? align_up_graph(static_cast<int64_t>(M) * N * 2, kGraphArenaAlign) : 0;
            const int64_t gs = std::max(sm120_contract_gemm_scratch_bytes(1, M, N, K, 0, op.flags & 1, 0), sm120_contract_gemm_scratch_bytes(1, M, N, K, 0, (op.flags >> 1) & 1, 0));
            need_scr = std::max(need_scr, up_off + gs);
        } else if (op.op_kind == SM120_GRAPH_OP_CONTRACT_FP8) {
            const bool has_hint = ((op.flags >> 8) & 1) != 0, is_gemv = ((op.flags >> 13) & 1) != 0;
            const int32_t way_hint = (op.flags >> 9) & 0xF;
            const int32_t sk_hint = (has_hint || is_gemv) ? static_cast<int32_t>(op.u[6]) : 0;
            need_scr = std::max(need_scr, estimate_fp8_splitk_scratch(
                static_cast<int32_t>(op.u[1]), static_cast<int32_t>(op.u[2]), static_cast<int32_t>(op.u[3]),
                (op.flags >> 2) & 1, way_hint, sk_hint, has_hint, is_gemv));
        } else if (op.op_kind == SM120_GRAPH_OP_CONTRACT_MIXED_NVFP4) {
            need_scr = std::max(need_scr, estimate_mixed_nvfp4_splitk_scratch(
                static_cast<int32_t>(op.u[0]), static_cast<int32_t>(op.u[1]),
                static_cast<int32_t>(op.u[2]), static_cast<int32_t>(op.u[3]),
                static_cast<int32_t>(op.u[4]), static_cast<int32_t>(op.u[5]),
                static_cast<int32_t>(op.u[6]), (op.flags & 0x80) != 0));
        }
    }
    if (slot_alias_base) {
        for (int32_t s = 0; s < num_slots; ++s) {
            int32_t cur = slot_alias_base[s], hops = 0;
            while (cur >= 0) { if (cur >= num_slots || cur == s || ++hops > num_slots) return nullptr; cur = slot_alias_base[cur]; }
        }
    }

    Sm120GraphPlan* p = reinterpret_cast<Sm120GraphPlan*>(calloc(1, sizeof(Sm120GraphPlan)));
    if (!p) return nullptr;
    p->num_ops = num_ops; p->num_slots = num_slots; p->num_io = num_io; p->enable_cuda_graph = enable_cuda_graph ? 1 : 0;
    if (fa4_bf16_fn) p->fa4_tbl = *reinterpret_cast<const Sm120Fa4FnTable*>(fa4_bf16_fn);
    auto fail = [&]() -> void* { sm120_graph_destroy(p); return nullptr; };
    if (needs_nic_pub || needs_nic_await) {
        resolve_nic_rail_graph_fns(p->fa4_tbl, p->nic_publish, p->nic_await_fold);
        if ((needs_nic_pub && !p->nic_publish) || (needs_nic_await && !p->nic_await_fold)) {
            return fail();
        }
    }

    if (num_ops > 0) {
        p->ops = reinterpret_cast<Sm120OpDesc*>(malloc(static_cast<size_t>(num_ops) * sizeof(Sm120OpDesc)));
        if (!p->ops) return fail();
        memcpy(p->ops, ops, static_cast<size_t>(num_ops) * sizeof(Sm120OpDesc));
    }
    if (num_slots > 0) {
        p->slot_arena_off  = reinterpret_cast<int64_t*>(malloc(static_cast<size_t>(num_slots) * sizeof(int64_t)));
        p->slot_alias_base = reinterpret_cast<int32_t*>(malloc(static_cast<size_t>(num_slots) * sizeof(int32_t)));
        p->slot_alias_off  = reinterpret_cast<int64_t*>(malloc(static_cast<size_t>(num_slots) * sizeof(int64_t)));
        p->slot_ptrs       = reinterpret_cast<void**>(calloc(static_cast<size_t>(num_slots), sizeof(void*)));
        if (!p->slot_arena_off || !p->slot_alias_base || !p->slot_alias_off || !p->slot_ptrs) return fail();
        int64_t arena_cur = 0;
        for (int32_t s = 0; s < num_slots; ++s) {
            p->slot_alias_base[s] = slot_alias_base ? slot_alias_base[s] : -1;
            p->slot_alias_off[s]  = slot_alias_offset ? slot_alias_offset[s] : 0;
            if (s < num_io || p->slot_alias_base[s] >= 0) p->slot_arena_off[s] = -1;
            else { p->slot_arena_off[s] = arena_cur; arena_cur += std::max<int64_t>(kGraphArenaAlign, align_up_graph(slot_bytes[s], kGraphArenaAlign)); }
        }
        p->arena_bytes = arena_cur;
    }
    if (num_io > 0) { p->last_io_ptrs = reinterpret_cast<void**>(calloc(static_cast<size_t>(num_io), sizeof(void*))); if (!p->last_io_ptrs) return fail(); }
    if (num_aux_i64 > 0 && aux_i64) {
        p->aux_i64 = reinterpret_cast<int64_t*>(malloc(static_cast<size_t>(num_aux_i64) * sizeof(int64_t)));
        if (!p->aux_i64) return fail();
        memcpy(p->aux_i64, aux_i64, static_cast<size_t>(num_aux_i64) * sizeof(int64_t)); p->num_aux_i64 = num_aux_i64;
    }
    if (num_aux_f32 > 0 && aux_f32) {
        p->aux_f32 = reinterpret_cast<float*>(malloc(static_cast<size_t>(num_aux_f32) * sizeof(float)));
        if (!p->aux_f32) return fail();
        memcpy(p->aux_f32, aux_f32, static_cast<size_t>(num_aux_f32) * sizeof(float)); p->num_aux_f32 = num_aux_f32;
    }
    if (p->arena_bytes > 0 && cudaMalloc(&p->arena_ptr, static_cast<size_t>(p->arena_bytes)) != cudaSuccess) return fail();
    p->scratch_bytes = align_up_graph(need_scr, kGraphArenaAlign);
    if (p->scratch_bytes > 0 && cudaMalloc(&p->scratch_ptr, static_cast<size_t>(p->scratch_bytes)) != cudaSuccess) return fail();
    if (p->enable_cuda_graph && cudaStreamCreateWithFlags(&p->cap_stream, cudaStreamNonBlocking) != cudaSuccess) return fail();
    uint32_t needed_lanes = 0u;
    for (int32_t i = 0; i < num_ops; ++i) {
        if (ops[i].op_kind == SM120_GRAPH_OP_TILE_PUBLISH ||
            ops[i].op_kind == SM120_GRAPH_OP_TILE_AWAIT_FOLD ||
            ops[i].op_kind == SM120_GRAPH_OP_NIC_PUBLISH ||
            ops[i].op_kind == SM120_GRAPH_OP_NIC_AWAIT_FOLD) {
            const int32_t lane = sm120_unpack_tile_stream_lane(ops[i].flags);
            if (lane > 0 && lane <= kGraphMaxAuxStreams) needed_lanes |= (1u << (lane - 1));
        }
    }
    if (needed_lanes != 0u) {
        if (cudaEventCreateWithFlags(&p->fork_ev, cudaEventDisableTiming) != cudaSuccess) return fail();
        for (int k = 0; k < kGraphMaxAuxStreams; ++k) {
            if ((needed_lanes & (1u << k)) == 0u) continue;
            if (cudaStreamCreateWithFlags(&p->aux_streams[k], cudaStreamNonBlocking) != cudaSuccess) return fail();
            if (cudaEventCreateWithFlags(&p->join_evs[k], cudaEventDisableTiming) != cudaSuccess) return fail();
        }
    }
    return reinterpret_cast<void*>(p);
}

int sm120_graph_run(void* handle, void* const* io_ptrs, int32_t num_io, void* stream_ptr) {
    Sm120GraphPlan* p = reinterpret_cast<Sm120GraphPlan*>(handle);
    if (!p || num_io != p->num_io || (num_io > 0 && !io_ptrs)) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (p->enable_cuda_graph && p->has_captured && p->graph_exec) {
        if (num_io == 0 || memcmp(p->last_io_ptrs, io_ptrs, static_cast<size_t>(num_io) * sizeof(void*)) == 0)
            return static_cast<int>(cudaGraphLaunch(p->graph_exec, st));
    }
    uint8_t* arena_base = reinterpret_cast<uint8_t*>(p->arena_ptr);
    for (int32_t s = 0; s < p->num_slots; ++s) {
        if (p->slot_alias_base[s] >= 0) continue;
        p->slot_ptrs[s] = (s < num_io) ? io_ptrs[s] : (arena_base + p->slot_arena_off[s]);
    }
    for (int32_t s = 0; s < p->num_slots; ++s) {
        if (p->slot_alias_base[s] < 0) continue;
        int32_t root = s; int64_t off = 0;
        while (p->slot_alias_base[root] >= 0) { off += p->slot_alias_off[root]; root = p->slot_alias_base[root]; }
        uint8_t* rp = reinterpret_cast<uint8_t*>(p->slot_ptrs[root]);
        p->slot_ptrs[s] = rp ? (rp + off) : nullptr;
    }
    if (!p->enable_cuda_graph) return sm120_graph_dispatch_ops(p, st);
    if (p->graph_exec) { cudaGraphExecDestroy(p->graph_exec); p->graph_exec = nullptr; p->has_captured = 0; }
    cudaStream_t cap_st = p->cap_stream ? p->cap_stream : st;
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) return static_cast<int>(err);
    int rc = sm120_graph_dispatch_ops(p, cap_st);
    cudaError_t end_err = cudaStreamEndCapture(cap_st, &graph);
    if (rc != 0) { if (graph) cudaGraphDestroy(graph); return rc; }
    if (end_err != cudaSuccess) { if (graph) cudaGraphDestroy(graph); return static_cast<int>(end_err); }
#if CUDART_VERSION >= 12000
    err = cudaGraphInstantiate(&p->graph_exec, graph, 0);
#else
    err = cudaGraphInstantiate(&p->graph_exec, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (num_io > 0) memcpy(p->last_io_ptrs, io_ptrs, static_cast<size_t>(num_io) * sizeof(void*));
    p->has_captured = 1;
    return static_cast<int>(cudaGraphLaunch(p->graph_exec, st));
}

int64_t sm120_graph_arena_bytes(const void* handle) { const auto* p = reinterpret_cast<const Sm120GraphPlan*>(handle); return p ? p->arena_bytes : 0; }
int32_t sm120_graph_num_ops(const void* handle) { const auto* p = reinterpret_cast<const Sm120GraphPlan*>(handle); return p ? p->num_ops : 0; }
int32_t sm120_graph_is_captured(const void* handle) { const auto* p = reinterpret_cast<const Sm120GraphPlan*>(handle); return p ? p->has_captured : 0; }

}  // extern "C"
