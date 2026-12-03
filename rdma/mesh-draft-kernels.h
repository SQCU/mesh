#ifndef MESH_DRAFT_KERNELS_H
#define MESH_DRAFT_KERNELS_H

// ============================================================================
// Factorized Speculative Draft AOT Metal 4 Kernels
//
// Unified MeshIR opcodes:
//   - MG_OP_LINEAR_DW              = 30  (generic fallback for non-NAX shapes)
//   - MG_OP_DRAFT_GATHER_GQA_FWD   = 115 (gathered-context + intra-block GQA fwd)
//   - MG_OP_DRAFT_GATHER_GQA_BWD   = 116 (exact FP32 reverse-mode adjoint)
//   - MG_OP_LM_HEAD_TOPK_CE_BWD    = 117 (chunked-vocab top-k CE + d_hidden in SRAM)
//   - MG_OP_DRAFT_GATHER_GQA_BWD_CTX = 118 (SSA context KV adjoint for own_draft/hybrid)
//   - MG_OP_OPT_ADAMW              = 119 (decoupled FP32-moment AdamW on BF16 param)
//
// Zero eager PyTorch execution, zero [N, V] HBM logit allocation, exact FP32
// accumulators, and zero future-slot gradient leak under CAUSAL / BLOCK_RECURRENT.
// ============================================================================

#include <stdint.h>
#include <string>

namespace mesh_draft_kernels {

struct MgLinearDwGenericDesc {
  uint32_t N_out;
  uint32_t K_in;
  uint32_t M_red;
  uint32_t accum;
};

struct MgDraftGatherGqaDesc {
  uint32_t nb;
  uint32_t blk;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t D;
  uint32_t K_ctx;
  uint32_t C;
  uint32_t flags; // bits 0..1=mask_mode (0=PARALLEL,1=CAUSAL,2=BLOCK_RECURRENT), bit2=has_far_bias, bit3=far_bias_f32
  uint32_t sub_block_size;
  float scale;
};

struct MgLmHeadTopkCeDesc {
  uint32_t N;
  uint32_t D;
  uint32_t V;
  uint32_t K_top;
  uint32_t flags; // bit0=accum_dh, bit1=topk_probs_bf16
  float softcap;
};

struct MgOptAdamwDesc {
  uint32_t n_elems;
  uint32_t flags; // bit0=grad_is_bf16 (0: F32, 1: BF16), bit1=unaligned_scalar_path
  float beta1;
  float beta2;
  float eps;
  float weight_decay;
};

inline std::string build_draft_kernels_msl() {
  std::string s;
  s.reserve(34000);
  s += R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float draft_tanh_safe(float x) {
  if (x > 18.0f) return 1.0f;
  if (x < -18.0f) return -1.0f;
  return tanh(x);
}

inline bool draft_key_allowed(uint q_slot, uint dk, uint mask_mode, uint sub_blk) {
  if (mask_mode == 0u) return true;
  if (mask_mode == 1u) return dk <= q_slot;
  uint sb = max(sub_blk, 1u);
  return (dk / sb) <= (q_slot / sb);
}

inline void draft_atomic_add_f32(device atomic_float* addr, float val) {
  if (val != 0.0f) {
    atomic_fetch_add_explicit(addr, val, memory_order_relaxed);
  }
}

// ============================================================================
// 0. Generic FP32-accumulating dW[N_out, K_in] = dY[M_red, N_out]^T @ X[M_red, K_in]
//    Fallback for MG_OP_LINEAR_DW when shapes are not multiples of NAX tile sizes.
//    Grid: dispatchThreads(K_in, N_out, 1)
// ============================================================================
struct MgLinearDwGenericDesc {
  uint N_out, K_in, M_red, accum;
};

[[kernel]] void mg_draft_linear_dw_generic(
    const device bfloat* dy       [[buffer(0)]], // [M_red, N_out]
    const device bfloat* x        [[buffer(1)]], // [M_red, K_in]
    device float*        grad_w   [[buffer(2)]], // [N_out, K_in] f32
    constant MgLinearDwGenericDesc& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint k = gid.x;
  uint n = gid.y;
  if (n >= p.N_out || k >= p.K_in) return;
  float acc = p.accum ? grad_w[ulong(n) * p.K_in + k] : 0.0f;
  for (uint m = 0u; m < p.M_red; ++m) {
    acc = fma(float(dy[ulong(m) * p.N_out + n]), float(x[ulong(m) * p.K_in + k]), acc);
  }
  grad_w[ulong(n) * p.K_in + k] = acc;
}

// ============================================================================
// 1. MG_OP_DRAFT_GATHER_GQA_FWD (115):
//    Gathered-context + intra-block draft GQA forward with exact FP32 online LSE.
//    Supports mask_mode in {0=PARALLEL, 1=CAUSAL, 2=BLOCK_RECURRENT}, optional
//    far_bias [nb, H_q, K_ctx] (bf16 or f32), and K_ctx == 0 / all ctx_valid == 0.
//    Grid: (nb * blk * H_q, 1, 1), TG: (128, 1, 1)
// ============================================================================
struct MgDraftGatherGqaDesc {
  uint nb, blk, H_q, H_kv, D, K_ctx, C, flags, sub_block_size;
  float scale;
};

[[kernel]] void mg_draft_gather_gqa_fwd(
    const device bfloat* q           [[buffer(0)]], // [nb*blk, H_q, D]
    const device bfloat* ctx_k       [[buffer(1)]], // [C, H_kv, D]
    const device bfloat* ctx_v       [[buffer(2)]], // [C, H_kv, D]
    const device bfloat* k_draft     [[buffer(3)]], // [nb*blk, H_kv, D]
    const device bfloat* v_draft     [[buffer(4)]], // [nb*blk, H_kv, D]
    const device int*    ctx_idx     [[buffer(5)]], // [nb, K_ctx]
    const device int*    ctx_valid   [[buffer(6)]], // [nb, K_ctx]
    const device uchar*  far_bias_raw [[buffer(7)]], // [nb, H_q, K_ctx] (bf16 or f32)
    device bfloat*       out         [[buffer(8)]], // [nb*blk, H_q, D]
    device float*        lse_out     [[buffer(9)]], // [nb*blk, H_q]
    constant MgDraftGatherGqaDesc& p [[buffer(10)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint q_idx = tg_pos.x;
  const uint total_q = p.nb * p.blk * p.H_q;
  if (q_idx >= total_q) return;

  const uint hq = q_idx % p.H_q;
  const uint q_row = q_idx / p.H_q;
  const uint b = q_row / p.blk;
  const uint s = q_row % p.blk;
  const uint gqa = p.H_q / p.H_kv;
  const uint hkv = hq / gqa;
  const uint mask_mode = p.flags & 3u;
  const bool has_fb = ((p.flags & 4u) != 0u);
  const bool fb_is_f32 = ((p.flags & 8u) != 0u);
  const uint sub_blk = max(p.sub_block_size, 1u);

  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;

  threadgroup float sm_q[256];
  threadgroup float sm_m[4];
  threadgroup float sm_l[4];
  threadgroup float sm_o[4 * 256];

  const device bfloat* qp = q + (ulong(q_row) * p.H_q + hq) * p.D;
  for (uint d = tid; d < p.D; d += 128u) {
    sm_q[d] = float(qp[d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float q_reg[8];
  float acc[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    q_reg[r] = (d < p.D) ? sm_q[d] : 0.0f;
    acc[r] = 0.0f;
  }

  float sg_m = -1e30f;
  float sg_l = 0.0f;

  const device bfloat* fb_bf = reinterpret_cast<const device bfloat*>(far_bias_raw);
  const device float*  fb_f32 = reinterpret_cast<const device float*>(far_bias_raw);
  const ulong fb_base = (ulong(b) * p.H_q + hq) * p.K_ctx;

  // 1) Gathered context keys
  for (uint j = sg; j < p.K_ctx; j += 4u) {
    const ulong cj_off = ulong(b) * p.K_ctx + j;
    if (ctx_valid[cj_off] == 0) continue;
    int ci = ctx_idx[cj_off];
    if (ci < 0 || uint(ci) >= p.C) continue;

    const device bfloat* kp = ctx_k + (ulong(ci) * p.H_kv + hkv) * p.D;
    const device bfloat* vp = ctx_v + (ulong(ci) * p.H_kv + hkv) * p.D;
    float qk = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
      uint d = lane + r * 32u;
      if (d < p.D) qk = fma(q_reg[r], float(kp[d]), qk);
    }
    float score = simd_sum(qk) * p.scale;
    if (has_fb) {
      score += fb_is_f32 ? fb_f32[fb_base + j] : float(fb_bf[fb_base + j]);
    }
    if (sg_l == 0.0f) {
      sg_m = score;
      sg_l = 1.0f;
      for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < p.D) acc[r] = float(vp[d]);
      }
    } else {
      float mn = max(sg_m, score);
      float a = exp(sg_m - mn);
      float w = exp(score - mn);
      sg_l = fma(sg_l, a, w);
      sg_m = mn;
      for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < p.D) acc[r] = fma(w, float(vp[d]), acc[r] * a);
      }
    }
  }

  // 2) Intra-block draft keys
  for (uint dk = sg; dk < p.blk; dk += 4u) {
    if (!draft_key_allowed(s, dk, mask_mode, sub_blk)) continue;
    const uint d_row = b * p.blk + dk;
    const device bfloat* kp = k_draft + (ulong(d_row) * p.H_kv + hkv) * p.D;
    const device bfloat* vp = v_draft + (ulong(d_row) * p.H_kv + hkv) * p.D;
    float qk = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
      uint d = lane + r * 32u;
      if (d < p.D) qk = fma(q_reg[r], float(kp[d]), qk);
    }
    float score = simd_sum(qk) * p.scale;
    if (sg_l == 0.0f) {
      sg_m = score;
      sg_l = 1.0f;
      for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < p.D) acc[r] = float(vp[d]);
      }
    } else {
      float mn = max(sg_m, score);
      float a = exp(sg_m - mn);
      float w = exp(score - mn);
      sg_l = fma(sg_l, a, w);
      sg_m = mn;
      for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < p.D) acc[r] = fma(w, float(vp[d]), acc[r] * a);
      }
    }
  }

  if (lane == 0u) {
    sm_m[sg] = sg_m;
    sm_l[sg] = sg_l;
  }
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < p.D) sm_o[sg * 256u + d] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float g_m = -1e30f;
  for (uint u = 0u; u < 4u; ++u) {
    if (sm_l[u] > 0.0f) g_m = max(g_m, sm_m[u]);
  }
  float sw[4];
  float g_l = 0.0f;
  for (uint u = 0u; u < 4u; ++u) {
    if (sm_l[u] > 0.0f) {
      sw[u] = exp(sm_m[u] - g_m);
      g_l += sm_l[u] * sw[u];
    } else {
      sw[u] = 0.0f;
    }
  }
  float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

  device bfloat* op = out + (ulong(q_row) * p.H_q + hq) * p.D;
  for (uint d = tid; d < p.D; d += 128u) {
    float v = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      v = fma(sw[u], sm_o[u * 256u + d], v);
    }
    op[d] = bfloat(v * inv_l);
  }
  if (tid == 0u) {
    lse_out[ulong(q_row) * p.H_q + hq] = (g_l > 0.0f) ? (g_m + log(g_l)) : -1e30f;
  }
}

// ============================================================================
// 2a. MG_OP_DRAFT_GATHER_GQA_BWD (116) — Q-parallel atomic-free d_q kernel
//     Grid: (nb * blk * H_q, 1, 1), TG: (128, 1, 1)
// ============================================================================
[[kernel]] void mg_draft_gather_gqa_bwd_q(
    const device bfloat* d_out       [[buffer(0)]], // [nb*blk, H_q, D]
    const device bfloat* q           [[buffer(1)]], // [nb*blk, H_q, D]
    const device bfloat* out         [[buffer(2)]], // [nb*blk, H_q, D]
    const device float*  lse         [[buffer(3)]], // [nb*blk, H_q]
    const device bfloat* ctx_k       [[buffer(4)]], // [C, H_kv, D]
    const device bfloat* ctx_v       [[buffer(5)]], // [C, H_kv, D]
    const device bfloat* k_draft     [[buffer(6)]], // [nb*blk, H_kv, D]
    const device bfloat* v_draft     [[buffer(7)]], // [nb*blk, H_kv, D]
    const device int*    ctx_idx     [[buffer(8)]], // [nb, K_ctx]
    const device int*    ctx_valid   [[buffer(9)]], // [nb, K_ctx]
    const device uchar*  far_bias_raw [[buffer(10)]],
    device bfloat*       d_q_out     [[buffer(11)]], // [nb*blk, H_q, D]
    constant MgDraftGatherGqaDesc& p [[buffer(12)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint q_idx = tg_pos.x;
  if (q_idx >= p.nb * p.blk * p.H_q) return;

  const uint hq = q_idx % p.H_q;
  const uint q_row = q_idx / p.H_q;
  const uint b = q_row / p.blk;
  const uint s = q_row % p.blk;
  const uint gqa = p.H_q / p.H_kv;
  const uint hkv = hq / gqa;
  const uint mask_mode = p.flags & 3u;
  const bool has_fb = ((p.flags & 4u) != 0u);
  const bool fb_is_f32 = ((p.flags & 8u) != 0u);
  const uint sub_blk = max(p.sub_block_size, 1u);

  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;

  threadgroup float sm_q[256];
  threadgroup float sm_do[256];
  threadgroup float sm_red[4];
  threadgroup float sm_dq[4 * 256];

  const ulong qbase = (ulong(q_row) * p.H_q + hq) * p.D;
  float local_D = 0.0f;
  for (uint d = tid; d < p.D; d += 128u) {
    float qv = float(q[qbase + d]);
    float dov = float(d_out[qbase + d]);
    float ov = float(out[qbase + d]);
    sm_q[d] = qv;
    sm_do[d] = dov;
    local_D = fma(dov, ov, local_D);
  }
  local_D = simd_sum(local_D);
  if (lane == 0u) sm_red[sg] = local_D;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float D_sh = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
  const float q_lse = lse[ulong(q_row) * p.H_q + hq];

  float q_reg[8];
  float do_reg[8];
  float dq_acc[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    q_reg[r] = (d < p.D) ? sm_q[d] : 0.0f;
    do_reg[r] = (d < p.D) ? sm_do[d] : 0.0f;
    dq_acc[r] = 0.0f;
  }

  const device bfloat* fb_bf = reinterpret_cast<const device bfloat*>(far_bias_raw);
  const device float*  fb_f32 = reinterpret_cast<const device float*>(far_bias_raw);
  const ulong fb_base = (ulong(b) * p.H_q + hq) * p.K_ctx;

  // 1) Context keys contribution to dQ
  for (uint j = sg; j < p.K_ctx; j += 4u) {
    const ulong cj_off = ulong(b) * p.K_ctx + j;
    if (ctx_valid[cj_off] == 0) continue;
    int ci = ctx_idx[cj_off];
    if (ci < 0 || uint(ci) >= p.C) continue;

    const device bfloat* kp = ctx_k + (ulong(ci) * p.H_kv + hkv) * p.D;
    const device bfloat* vp = ctx_v + (ulong(ci) * p.H_kv + hkv) * p.D;
    float qk = 0.0f;
    float dp = 0.0f;
    float k_tmp[8];
    for (uint r = 0u; r < 8u; ++r) {
      uint d = lane + r * 32u;
      if (d < p.D) {
        float kv = float(kp[d]);
        k_tmp[r] = kv;
        qk = fma(q_reg[r], kv, qk);
        dp = fma(do_reg[r], float(vp[d]), dp);
      } else {
        k_tmp[r] = 0.0f;
      }
    }
    float score = simd_sum(qk) * p.scale;
    if (has_fb) {
      score += fb_is_f32 ? fb_f32[fb_base + j] : float(fb_bf[fb_base + j]);
    }
    float dP = simd_sum(dp);
    float prob = exp(score - q_lse);
    float s_ds = prob * (dP - D_sh) * p.scale;
    for (uint r = 0u; r < 8u; ++r) {
      dq_acc[r] = fma(s_ds, k_tmp[r], dq_acc[r]);
    }
  }

  // 2) Intra-block draft keys contribution to dQ
  for (uint dk = sg; dk < p.blk; dk += 4u) {
    if (!draft_key_allowed(s, dk, mask_mode, sub_blk)) continue;
    const uint d_row = b * p.blk + dk;
    const device bfloat* kp = k_draft + (ulong(d_row) * p.H_kv + hkv) * p.D;
    const device bfloat* vp = v_draft + (ulong(d_row) * p.H_kv + hkv) * p.D;
    float qk = 0.0f;
    float dp = 0.0f;
    float k_tmp[8];
    for (uint r = 0u; r < 8u; ++r) {
      uint d = lane + r * 32u;
      if (d < p.D) {
        float kv = float(kp[d]);
        k_tmp[r] = kv;
        qk = fma(q_reg[r], kv, qk);
        dp = fma(do_reg[r], float(vp[d]), dp);
      } else {
        k_tmp[r] = 0.0f;
      }
    }
    float score = simd_sum(qk) * p.scale;
    float dP = simd_sum(dp);
    float prob = exp(score - q_lse);
    float s_ds = prob * (dP - D_sh) * p.scale;
    for (uint r = 0u; r < 8u; ++r) {
      dq_acc[r] = fma(s_ds, k_tmp[r], dq_acc[r]);
    }
  }

  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < p.D) sm_dq[sg * 256u + d] = dq_acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint d = tid; d < p.D; d += 128u) {
    float val = sm_dq[d] + sm_dq[256u + d] + sm_dq[512u + d] + sm_dq[768u + d];
    d_q_out[qbase + d] = bfloat(val);
  }
}

// ============================================================================
// 2b. MG_OP_DRAFT_GATHER_GQA_BWD (116) — Draft-KV-parallel atomic-free d_k_draft, d_v_draft
//     Strictly obeys draft_key_allowed(s, dk, ...) -> exact 0.0 future-slot isolation!
//     Grid: (nb * blk * H_kv, 1, 1), TG: (128, 1, 1)
// ============================================================================
[[kernel]] void mg_draft_gather_gqa_bwd_draft_kv(
    const device bfloat* d_out        [[buffer(0)]], // [nb*blk, H_q, D]
    const device bfloat* q            [[buffer(1)]], // [nb*blk, H_q, D]
    const device bfloat* out          [[buffer(2)]], // [nb*blk, H_q, D]
    const device float*  lse          [[buffer(3)]], // [nb*blk, H_q]
    const device bfloat* k_draft      [[buffer(4)]], // [nb*blk, H_kv, D]
    const device bfloat* v_draft      [[buffer(5)]], // [nb*blk, H_kv, D]
    device bfloat*       d_k_draft    [[buffer(6)]], // [nb*blk, H_kv, D]
    device bfloat*       d_v_draft    [[buffer(7)]], // [nb*blk, H_kv, D]
    constant MgDraftGatherGqaDesc& p  [[buffer(8)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint k_idx = tg_pos.x;
  if (k_idx >= p.nb * p.blk * p.H_kv) return;

  const uint hkv = k_idx % p.H_kv;
  const uint k_row = k_idx / p.H_kv;
  const uint b = k_row / p.blk;
  const uint dk = k_row % p.blk;
  const uint gqa = p.H_q / p.H_kv;
  const uint mask_mode = p.flags & 3u;
  const uint sub_blk = max(p.sub_block_size, 1u);

  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;

  threadgroup float sm_k[256];
  threadgroup float sm_v[256];
  threadgroup float sm_buf[4 * 256];

  const ulong kbase = (ulong(k_row) * p.H_kv + hkv) * p.D;
  for (uint d = tid; d < p.D; d += 128u) {
    sm_k[d] = float(k_draft[kbase + d]);
    sm_v[d] = float(v_draft[kbase + d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float k_reg[8];
  float v_reg[8];
  float dk_acc[8];
  float dv_acc[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    k_reg[r] = (d < p.D) ? sm_k[d] : 0.0f;
    v_reg[r] = (d < p.D) ? sm_v[d] : 0.0f;
    dk_acc[r] = 0.0f;
    dv_acc[r] = 0.0f;
  }

  const uint total_pairs = p.blk * gqa;
  for (uint idx = sg; idx < total_pairs; idx += 4u) {
    const uint s = idx / gqa;
    if (!draft_key_allowed(s, dk, mask_mode, sub_blk)) continue;
    const uint g = idx % gqa;
    const uint hq = hkv * gqa + g;
    const uint q_row = b * p.blk + s;
    const ulong qbase = (ulong(q_row) * p.H_q + hq) * p.D;

    float q_tmp[8];
    float do_tmp[8];
    float qk = 0.0f;
    float dp = 0.0f;
    float dsh = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
      uint d = lane + r * 32u;
      if (d < p.D) {
        float qv = float(q[qbase + d]);
        float dov = float(d_out[qbase + d]);
        float ov = float(out[qbase + d]);
        q_tmp[r] = qv;
        do_tmp[r] = dov;
        qk = fma(qv, k_reg[r], qk);
        dp = fma(dov, v_reg[r], dp);
        dsh = fma(dov, ov, dsh);
      } else {
        q_tmp[r] = 0.0f;
        do_tmp[r] = 0.0f;
      }
    }
    float score = simd_sum(qk) * p.scale;
    float dP = simd_sum(dp);
    float D_sh = simd_sum(dsh);
    float prob = exp(score - lse[ulong(q_row) * p.H_q + hq]);
    float s_ds = prob * (dP - D_sh) * p.scale;
    for (uint r = 0u; r < 8u; ++r) {
      dk_acc[r] = fma(s_ds, q_tmp[r], dk_acc[r]);
      dv_acc[r] = fma(prob, do_tmp[r], dv_acc[r]);
    }
  }

  // Reduce and write d_k_draft
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < p.D) sm_buf[sg * 256u + d] = dk_acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = tid; d < p.D; d += 128u) {
    float val = sm_buf[d] + sm_buf[256u + d] + sm_buf[512u + d] + sm_buf[768u + d];
    d_k_draft[kbase + d] = bfloat(val);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce and write d_v_draft
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < p.D) sm_buf[sg * 256u + d] = dv_acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = tid; d < p.D; d += 128u) {
    float val = sm_buf[d] + sm_buf[256u + d] + sm_buf[512u + d] + sm_buf[768u + d];
    d_v_draft[kbase + d] = bfloat(val);
  }
}

// ============================================================================
// 2c. MG_OP_DRAFT_GATHER_GQA_BWD (116) — Atomic-free d_far_bias [nb, H_q, K_ctx]
//     Sums dS over all s in [0..blk-1] for each valid (b, hq, j).
//     Grid: ((nb * H_q * K_ctx + 3) / 4, 1, 1), TG: (128, 1, 1) (1 SG per entry)
// ============================================================================
[[kernel]] void mg_draft_gather_gqa_bwd_far_bias(
    const device bfloat* d_out        [[buffer(0)]], // [nb*blk, H_q, D]
    const device bfloat* q            [[buffer(1)]], // [nb*blk, H_q, D]
    const device bfloat* out          [[buffer(2)]], // [nb*blk, H_q, D]
    const device float*  lse          [[buffer(3)]], // [nb*blk, H_q]
    const device bfloat* ctx_k        [[buffer(4)]], // [C, H_kv, D]
    const device bfloat* ctx_v        [[buffer(5)]], // [C, H_kv, D]
    const device int*    ctx_idx      [[buffer(6)]], // [nb, K_ctx]
    const device int*    ctx_valid    [[buffer(7)]], // [nb, K_ctx]
    const device uchar*  far_bias_raw [[buffer(8)]], // [nb, H_q, K_ctx]
    device uchar*        d_fb_raw     [[buffer(9)]], // [nb, H_q, K_ctx]
    constant MgDraftGatherGqaDesc& p  [[buffer(10)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint flat = tg_pos.x * 4u + sg;
  const uint total = p.nb * p.H_q * p.K_ctx;
  if (flat >= total) return;

  const uint j = flat % p.K_ctx;
  const uint bh = flat / p.K_ctx;
  const uint hq = bh % p.H_q;
  const uint b = bh / p.H_q;
  const uint gqa = p.H_q / p.H_kv;
  const uint hkv = hq / gqa;
  const bool fb_is_f32 = ((p.flags & 8u) != 0u);

  const ulong cj_off = ulong(b) * p.K_ctx + j;
  int valid = ctx_valid[cj_off];
  int ci = ctx_idx[cj_off];
  if (valid == 0 || ci < 0 || uint(ci) >= p.C) {
    if (lane == 0u) {
      if (fb_is_f32) reinterpret_cast<device float*>(d_fb_raw)[flat] = 0.0f;
      else reinterpret_cast<device bfloat*>(d_fb_raw)[flat] = bfloat(0.0f);
    }
    return;
  }

  const float fb = fb_is_f32
      ? reinterpret_cast<const device float*>(far_bias_raw)[flat]
      : float(reinterpret_cast<const device bfloat*>(far_bias_raw)[flat]);

  const device bfloat* kp = ctx_k + (ulong(ci) * p.H_kv + hkv) * p.D;
  const device bfloat* vp = ctx_v + (ulong(ci) * p.H_kv + hkv) * p.D;
  float k_reg[8];
  float v_reg[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    k_reg[r] = (d < p.D) ? float(kp[d]) : 0.0f;
    v_reg[r] = (d < p.D) ? float(vp[d]) : 0.0f;
  }

  float d_fb_sum = 0.0f;
  for (uint s = 0u; s < p.blk; ++s) {
    const uint q_row = b * p.blk + s;
    const ulong qbase = (ulong(q_row) * p.H_q + hq) * p.D;
    float qk = 0.0f;
    float dp = 0.0f;
    float dsh = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
      uint d = lane + r * 32u;
      if (d < p.D) {
        float qv = float(q[qbase + d]);
        float dov = float(d_out[qbase + d]);
        float ov = float(out[qbase + d]);
        qk = fma(qv, k_reg[r], qk);
        dp = fma(dov, v_reg[r], dp);
        dsh = fma(dov, ov, dsh);
      }
    }
    float score = simd_sum(qk) * p.scale + fb;
    float dP = simd_sum(dp);
    float D_sh = simd_sum(dsh);
    if (lane == 0u) {
      float prob = exp(score - lse[ulong(q_row) * p.H_q + hq]);
      d_fb_sum += prob * (dP - D_sh);
    }
  }

  if (lane == 0u) {
    if (fb_is_f32) reinterpret_cast<device float*>(d_fb_raw)[flat] = d_fb_sum;
    else reinterpret_cast<device bfloat*>(d_fb_raw)[flat] = bfloat(d_fb_sum);
  }
}

// ============================================================================
// 3. MG_OP_DRAFT_GATHER_GQA_BWD_CTX (118) — SSA context KV adjoint (own_draft/hybrid)
//    Accumulates over all (s, g) in registers, then exact FP32 atomic scatter into
//    pre-zeroed page-table scratch -> cast to BF16 outputs (d_ctx_k, d_ctx_v).
//    Grid: ((nb * K_ctx * H_kv + 3) / 4, 1, 1), TG: (128, 1, 1) (1 SG per (b, j, hkv))
// ============================================================================
[[kernel]] void mg_draft_gather_gqa_bwd_ctx_scatter(
    const device bfloat* d_out        [[buffer(0)]], // [nb*blk, H_q, D]
    const device bfloat* q            [[buffer(1)]], // [nb*blk, H_q, D]
    const device bfloat* out          [[buffer(2)]], // [nb*blk, H_q, D]
    const device float*  lse          [[buffer(3)]], // [nb*blk, H_q]
    const device bfloat* ctx_k        [[buffer(4)]], // [C, H_kv, D]
    const device bfloat* ctx_v        [[buffer(5)]], // [C, H_kv, D]
    const device int*    ctx_idx      [[buffer(6)]], // [nb, K_ctx]
    const device int*    ctx_valid    [[buffer(7)]], // [nb, K_ctx]
    const device uchar*  far_bias_raw [[buffer(8)]], // optional [nb, H_q, K_ctx]
    device atomic_float* d_ctx_k_f32  [[buffer(9)]], // [C, H_kv, D] zeroed scratch
    device atomic_float* d_ctx_v_f32  [[buffer(10)]], // [C, H_kv, D] zeroed scratch
    constant MgDraftGatherGqaDesc& p  [[buffer(11)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint flat = tg_pos.x * 4u + sg;
  const uint total = p.nb * p.K_ctx * p.H_kv;
  if (flat >= total) return;

  const uint hkv = flat % p.H_kv;
  const uint bj = flat / p.H_kv;
  const uint j = bj % p.K_ctx;
  const uint b = bj / p.K_ctx;
  const uint gqa = p.H_q / p.H_kv;
  const bool has_fb = ((p.flags & 4u) != 0u);
  const bool fb_is_f32 = ((p.flags & 8u) != 0u);

  const ulong cj_off = ulong(b) * p.K_ctx + j;
  if (ctx_valid[cj_off] == 0) return;
  int ci = ctx_idx[cj_off];
  if (ci < 0 || uint(ci) >= p.C) return;

  const ulong cbase = (ulong(ci) * p.H_kv + hkv) * p.D;
  float k_reg[8];
  float v_reg[8];
  float dk_acc[8];
  float dv_acc[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    k_reg[r] = (d < p.D) ? float(ctx_k[cbase + d]) : 0.0f;
    v_reg[r] = (d < p.D) ? float(ctx_v[cbase + d]) : 0.0f;
    dk_acc[r] = 0.0f;
    dv_acc[r] = 0.0f;
  }

  const device bfloat* fb_bf = reinterpret_cast<const device bfloat*>(far_bias_raw);
  const device float*  fb_f32 = reinterpret_cast<const device float*>(far_bias_raw);

  for (uint s = 0u; s < p.blk; ++s) {
    const uint q_row = b * p.blk + s;
    for (uint g = 0u; g < gqa; ++g) {
      const uint hq = hkv * gqa + g;
      const ulong qbase = (ulong(q_row) * p.H_q + hq) * p.D;
      float q_tmp[8];
      float do_tmp[8];
      float qk = 0.0f;
      float dp = 0.0f;
      float dsh = 0.0f;
      for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < p.D) {
          float qv = float(q[qbase + d]);
          float dov = float(d_out[qbase + d]);
          float ov = float(out[qbase + d]);
          q_tmp[r] = qv;
          do_tmp[r] = dov;
          qk = fma(qv, k_reg[r], qk);
          dp = fma(dov, v_reg[r], dp);
          dsh = fma(dov, ov, dsh);
        } else {
          q_tmp[r] = 0.0f;
          do_tmp[r] = 0.0f;
        }
      }
      float score = simd_sum(qk) * p.scale;
      if (has_fb) {
        ulong fbo = (ulong(b) * p.H_q + hq) * p.K_ctx + j;
        score += fb_is_f32 ? fb_f32[fbo] : float(fb_bf[fbo]);
      }
      float dP = simd_sum(dp);
      float D_sh = simd_sum(dsh);
      float prob = exp(score - lse[ulong(q_row) * p.H_q + hq]);
      float s_ds = prob * (dP - D_sh) * p.scale;
      for (uint r = 0u; r < 8u; ++r) {
        dk_acc[r] = fma(s_ds, q_tmp[r], dk_acc[r]);
        dv_acc[r] = fma(prob, do_tmp[r], dv_acc[r]);
      }
    }
  }

  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < p.D) {
      draft_atomic_add_f32(&d_ctx_k_f32[cbase + d], dk_acc[r]);
      draft_atomic_add_f32(&d_ctx_v_f32[cbase + d], dv_acc[r]);
    }
  }
}

[[kernel]] void mg_draft_f32_to_bf16_pair(
    const device float*  src0 [[buffer(0)]],
    const device float*  src1 [[buffer(1)]],
    device bfloat*       dst0 [[buffer(2)]],
    device bfloat*       dst1 [[buffer(3)]],
    constant uint&       n    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  dst0[gid] = bfloat(src0[gid]);
  dst1[gid] = bfloat(src1[gid]);
}

// ============================================================================
// 4. MG_OP_LM_HEAD_TOPK_CE_BWD (117):
//    Chunked online-LSE top-k distillation CE + exact d_hidden in threadgroup SRAM!
//    ZERO [N, V] HBM allocation! Works for full V AND reduced d2t vocab V_draft.
//
//    Exact formula for row r:
//      u_v = dot(h_r, w_v)
//      z_v = (softcap > 0) ? softcap * tanh(u_v / softcap) : u_v
//      lse_r = logsumexp_v(z_v)
//      p_sum_r = sum_{j: 0 <= id_j < V} p_j
//      tok_ce[r] = row_weights[r] * sum_{j: 0 <= id_j < V} p_j * (lse_r - z_{id_j})
//      dL/dz_v = row_weights[r] * (p_sum_r * softmax(z)_v - sum_{j: id_j==v} p_j)
//      dL/du_v = dL/dz_v * ((softcap > 0) ? (1 - tanh(u_v / softcap)^2) : 1)
//      d_hidden[r] = sum_v (dL/du_v) * w_v  (FP32 SRAM accum -> BF16!)
//
//    Grid: (N, 1, 1), TG: (256, 1, 1) (8 simdgroups)
// ============================================================================
struct MgLmHeadTopkCeDesc {
  uint N, D, V, K_top, flags;
  float softcap;
};

[[kernel]] void mg_draft_lm_head_topk_ce_bwd(
    const device bfloat* hidden       [[buffer(0)]], // [N, D]
    const device bfloat* weight       [[buffer(1)]], // [V, D]
    const device int*    topk_ids     [[buffer(2)]], // [N, K_top]
    const device uchar*  topk_probs_r [[buffer(3)]], // [N, K_top] (f32 or bf16)
    const device float*  row_weights  [[buffer(4)]], // [N]
    device float*        tok_ce_out   [[buffer(5)]], // [N]
    device bfloat*       d_hidden_out [[buffer(6)]], // [N, D]
    constant MgLmHeadTopkCeDesc& p    [[buffer(7)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint r = tg_pos.x;
  if (r >= p.N) return;

  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const bool accum = ((p.flags & 1u) != 0u);
  const bool probs_bf16 = ((p.flags & 2u) != 0u);
  const float rw = row_weights[r];
  const ulong hbase = ulong(r) * p.D;

  if (rw == 0.0f) {
    if (tid == 0u) tok_ce_out[r] = 0.0f;
    if (!accum) {
      for (uint d = tid; d < p.D; d += 256u) d_hidden_out[hbase + d] = bfloat(0.0f);
    }
    return;
  }

  // 25.2 KB total threadgroup SRAM (fits easily inside 32 KB Apple Silicon SRAM for D <= 4096!)
  threadgroup bfloat sm_h[4096];
  threadgroup float  sm_dh[4096];
  threadgroup int    sm_tid[128];
  threadgroup float  sm_tp[128];
  threadgroup float  sm_red[24];

  const bool cache_h = (p.D <= 4096u);
  if (cache_h) {
    for (uint d = tid; d < p.D; d += 256u) {
      sm_h[d] = hidden[hbase + d];
      sm_dh[d] = accum ? float(d_hidden_out[hbase + d]) : 0.0f;
    }
  }

  const ulong tk_base = ulong(r) * p.K_top;
  const device float*  tp_f32 = reinterpret_cast<const device float*>(topk_probs_r);
  const device bfloat* tp_bf  = reinterpret_cast<const device bfloat*>(topk_probs_r);
  const bool cache_tk = (p.K_top <= 128u);
  if (cache_tk) {
    for (uint j = tid; j < p.K_top; j += 256u) {
      int idv = topk_ids[tk_base + j];
      float pv = probs_bf16 ? float(tp_bf[tk_base + j]) : tp_f32[tk_base + j];
      if (idv < 0 || uint(idv) >= p.V) {
        idv = -1;
        pv = 0.0f;
      }
      sm_tid[j] = idv;
      sm_tp[j] = pv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Compute p_sum across all valid top-k entries for this row
  float p_sum = 0.0f;
  if (cache_tk) {
    for (uint j = 0u; j < p.K_top; ++j) p_sum += sm_tp[j];
  } else {
    for (uint j = 0u; j < p.K_top; ++j) {
      int idv = topk_ids[tk_base + j];
      if (idv >= 0 && uint(idv) < p.V) {
        p_sum += probs_bf16 ? float(tp_bf[tk_base + j]) : tp_f32[tk_base + j];
      }
    }
  }

  const uint D4 = p.D >> 2u;
  const uint D_rem_start = D4 << 2u;
  const threadgroup vec<bfloat, 4>* h4_sm = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_h);
  const device vec<bfloat, 4>* h4_dev = reinterpret_cast<const device vec<bfloat, 4>*>(hidden + hbase);

  // Pass 1: exact online LSE + target weighted logit dot across all V rows
  float local_max = -1e30f;
  float local_sum = 0.0f;
  float local_tdot = 0.0f;

  for (uint v = sg; v < p.V; v += 8u) {
    const device bfloat* wrow = weight + ulong(v) * p.D;
    const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(wrow);
    float acc = 0.0f;
    if (cache_h) {
      for (uint d4 = lane; d4 < D4; d4 += 32u) {
        acc += dot(float4(h4_sm[d4]), float4(w4[d4]));
      }
      for (uint d = D_rem_start + lane; d < p.D; d += 32u) {
        acc = fma(float(sm_h[d]), float(wrow[d]), acc);
      }
    } else {
      for (uint d4 = lane; d4 < D4; d4 += 32u) {
        acc += dot(float4(h4_dev[d4]), float4(w4[d4]));
      }
      for (uint d = D_rem_start + lane; d < p.D; d += 32u) {
        acc = fma(float(hidden[hbase + d]), float(wrow[d]), acc);
      }
    }
    float raw_lg = simd_sum(acc);
    if (lane == 0u) {
      float lg = (p.softcap > 0.0f) ? (p.softcap * draft_tanh_safe(raw_lg / p.softcap)) : raw_lg;
      if (local_sum == 0.0f) {
        local_max = lg;
        local_sum = 1.0f;
      } else {
        float mn = max(local_max, lg);
        local_sum = local_sum * exp(local_max - mn) + exp(lg - mn);
        local_max = mn;
      }
      float p_match = 0.0f;
      if (cache_tk) {
        for (uint j = 0u; j < p.K_top; ++j) {
          if (sm_tid[j] == int(v)) p_match += sm_tp[j];
        }
      } else {
        for (uint j = 0u; j < p.K_top; ++j) {
          if (topk_ids[tk_base + j] == int(v)) {
            p_match += probs_bf16 ? float(tp_bf[tk_base + j]) : tp_f32[tk_base + j];
          }
        }
      }
      if (p_match != 0.0f) {
        local_tdot = fma(p_match, lg, local_tdot);
      }
    }
  }

  if (lane == 0u) {
    sm_red[sg] = local_max;
    sm_red[8u + sg] = local_sum;
    sm_red[16u + sg] = local_tdot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float g_max = -1e30f;
  for (uint s = 0u; s < 8u; ++s) {
    if (sm_red[8u + s] > 0.0f) g_max = max(g_max, sm_red[s]);
  }
  float g_sum = 0.0f;
  float g_tdot = 0.0f;
  for (uint s = 0u; s < 8u; ++s) {
    if (sm_red[8u + s] > 0.0f) {
      g_sum += sm_red[8u + s] * exp(sm_red[s] - g_max);
    }
    g_tdot += sm_red[16u + s];
  }
  const float lse = g_max + log(max(g_sum, 1e-30f));
  if (tid == 0u) {
    tok_ce_out[r] = rw * (p_sum * lse - g_tdot);
  }

  // Pass 2: exact d_hidden accumulation in SRAM (zero [N, V] HBM buffer, zero atomics!)
  threadgroup uint  sm_v[8];
  threadgroup float sm_dr[8];
  const uint n_chunks = (p.V + 7u) / 8u;
  if (cache_h) {
    for (uint ch = 0u; ch < n_chunks; ++ch) {
      uint v = ch * 8u + sg;
      float d_raw = 0.0f;
      if (v < p.V) {
        const device bfloat* wrow = weight + ulong(v) * p.D;
        const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(wrow);
        float acc = 0.0f;
        for (uint d4 = lane; d4 < D4; d4 += 32u) {
          acc += dot(float4(h4_sm[d4]), float4(w4[d4]));
        }
        for (uint d = D_rem_start + lane; d < p.D; d += 32u) {
          acc = fma(float(sm_h[d]), float(wrow[d]), acc);
        }
        float raw_lg = simd_sum(acc);
        if (lane == 0u) {
          float tv = (p.softcap > 0.0f) ? draft_tanh_safe(raw_lg / p.softcap) : 0.0f;
          float lg = (p.softcap > 0.0f) ? (p.softcap * tv) : raw_lg;
          float prob = exp(lg - lse);
          float p_match = 0.0f;
          if (cache_tk) {
            for (uint j = 0u; j < p.K_top; ++j) {
              if (sm_tid[j] == int(v)) p_match += sm_tp[j];
            }
          } else {
            for (uint j = 0u; j < p.K_top; ++j) {
              if (topk_ids[tk_base + j] == int(v)) {
                p_match += probs_bf16 ? float(tp_bf[tk_base + j]) : tp_f32[tk_base + j];
              }
            }
          }
          float d_lg = rw * (p_sum * prob - p_match);
          d_raw = d_lg * ((p.softcap > 0.0f) ? (1.0f - tv * tv) : 1.0f);
        }
      }
      if (lane == 0u) {
        sm_v[sg] = v;
        sm_dr[sg] = d_raw;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = 0u; k < 8u; ++k) {
        float dr = sm_dr[k];
        uint vk = sm_v[k];
        if (vk < p.V && dr != 0.0f) {
          const device bfloat* wk = weight + ulong(vk) * p.D;
          for (uint d = tid; d < p.D; d += 256u) {
            sm_dh[d] = fma(dr, float(wk[d]), sm_dh[d]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint d = tid; d < p.D; d += 256u) {
      d_hidden_out[hbase + d] = bfloat(sm_dh[d]);
    }
  } else {
    // Fallback for D > 4096: tile d_hidden in 4096-element strips using sm_dh
    for (uint d0 = 0u; d0 < p.D; d0 += 4096u) {
      const uint d_len = min(4096u, p.D - d0);
      for (uint dl = tid; dl < d_len; dl += 256u) {
        sm_dh[dl] = accum ? float(d_hidden_out[hbase + d0 + dl]) : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint v = ch * 8u + sg;
        float d_raw = 0.0f;
        if (v < p.V) {
          const device bfloat* wrow = weight + ulong(v) * p.D;
          const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(wrow);
          float acc = 0.0f;
          for (uint d4 = lane; d4 < D4; d4 += 32u) {
            acc += dot(float4(h4_dev[d4]), float4(w4[d4]));
          }
          for (uint d = D_rem_start + lane; d < p.D; d += 32u) {
            acc = fma(float(hidden[hbase + d]), float(wrow[d]), acc);
          }
          float raw_lg = simd_sum(acc);
          if (lane == 0u) {
            float tv = (p.softcap > 0.0f) ? draft_tanh_safe(raw_lg / p.softcap) : 0.0f;
            float lg = (p.softcap > 0.0f) ? (p.softcap * tv) : raw_lg;
            float prob = exp(lg - lse);
            float p_match = 0.0f;
            for (uint j = 0u; j < p.K_top; ++j) {
              if (topk_ids[tk_base + j] == int(v)) {
                p_match += probs_bf16 ? float(tp_bf[tk_base + j]) : tp_f32[tk_base + j];
              }
            }
            float d_lg = rw * (p_sum * prob - p_match);
            d_raw = d_lg * ((p.softcap > 0.0f) ? (1.0f - tv * tv) : 1.0f);
          }
        }
        if (lane == 0u) {
          sm_v[sg] = v;
          sm_dr[sg] = d_raw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 8u; ++k) {
          float dr = sm_dr[k];
          uint vk = sm_v[k];
          if (vk < p.V && dr != 0.0f) {
            const device bfloat* wk = weight + ulong(vk) * p.D + d0;
            for (uint dl = tid; dl < d_len; dl += 256u) {
              sm_dh[dl] = fma(dr, float(wk[dl]), sm_dh[dl]);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      for (uint dl = tid; dl < d_len; dl += 256u) {
        d_hidden_out[hbase + d0 + dl] = bfloat(sm_dh[dl]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 5. MG_OP_OPT_ADAMW (119):
//    Exact decoupled FP32-moment AdamW update on persistent BF16 param buffer
//    with F32 (from MG_OP_LINEAR_DW) or BF16 (from RMSNorm/bias) gradient and
//    16-byte dynamic opt_scalars = [lr, bc1_inv, bc2_inv, grad_scale].
//    Vectorized 4-element per thread for coalesced Apple Silicon bandwidth.
//    Grid: dispatchThreads((n_elems + 3) / 4, 1, 1)
// ============================================================================
struct MgOptAdamwDesc {
  uint n_elems, flags;
  float beta1, beta2, eps, weight_decay;
};

[[kernel]] void mg_draft_opt_adamw_bf16(
    device bfloat*       param       [[buffer(0)]], // [n_elems] bf16 (in-place)
    const device uchar*  grad_raw    [[buffer(1)]], // [n_elems] f32 or bf16
    device float*        m_f32       [[buffer(2)]], // [n_elems] f32 (in-place)
    device float*        v_f32       [[buffer(3)]], // [n_elems] f32 (in-place)
    const device float*  opt_scalars [[buffer(4)]], // [4] f32: [lr, bc1_inv, bc2_inv, grad_scale]
    constant MgOptAdamwDesc& p       [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  const uint base = gid * 4u;
  if (base >= p.n_elems) return;

  const float lr         = opt_scalars[0];
  const float bc1_inv    = opt_scalars[1];
  const float bc2_inv    = opt_scalars[2];
  const float grad_scale = opt_scalars[3];
  const float beta1      = p.beta1;
  const float beta2      = p.beta2;
  const float one_m_b1   = 1.0f - beta1;
  const float one_m_b2   = 1.0f - beta2;
  const float decay_mul  = 1.0f - lr * p.weight_decay;
  const float eps        = p.eps;
  const bool grad_bf16   = ((p.flags & 1u) != 0u);
  const bool unaligned   = ((p.flags & 2u) != 0u);

  const device float*  g_f32 = reinterpret_cast<const device float*>(grad_raw);
  const device bfloat* g_bf  = reinterpret_cast<const device bfloat*>(grad_raw);

  if (!unaligned && (base + 4u <= p.n_elems)) {
    device vec<bfloat, 4>* p4 = reinterpret_cast<device vec<bfloat, 4>*>(param + base);
    device float4*         m4 = reinterpret_cast<device float4*>(m_f32 + base);
    device float4*         v4 = reinterpret_cast<device float4*>(v_f32 + base);

    float4 pv = float4(*p4);
    float4 gv;
    if (grad_bf16) {
      const device vec<bfloat, 4>* gb4 = reinterpret_cast<const device vec<bfloat, 4>*>(g_bf + base);
      gv = float4(*gb4) * grad_scale;
    } else {
      const device float4* gf4 = reinterpret_cast<const device float4*>(g_f32 + base);
      gv = (*gf4) * grad_scale;
    }
    float4 mv = fma(float4(beta1), *m4, one_m_b1 * gv);
    float4 vv = fma(float4(beta2), *v4, one_m_b2 * (gv * gv));
    float4 m_hat = mv * bc1_inv;
    float4 v_hat = vv * bc2_inv;
    float4 p_new = pv * decay_mul - (lr * m_hat) / (sqrt(max(v_hat, float4(0.0f))) + eps);

    *p4 = vec<bfloat, 4>(p_new);
    *m4 = mv;
    *v4 = vv;
  } else {
    const uint end = min(base + 4u, p.n_elems);
    for (uint i = base; i < end; ++i) {
      float pv = float(param[i]);
      float gv = (grad_bf16 ? float(g_bf[i]) : g_f32[i]) * grad_scale;
      float mv = fma(beta1, m_f32[i], one_m_b1 * gv);
      float vv = fma(beta2, v_f32[i], one_m_b2 * (gv * gv));
      float m_hat = mv * bc1_inv;
      float v_hat = vv * bc2_inv;
      float p_new = pv * decay_mul - (lr * m_hat) / (sqrt(max(v_hat, 0.0f)) + eps);
      param[i] = bfloat(p_new);
      m_f32[i] = mv;
      v_f32[i] = vv;
    }
  }
}
)MSL";
  return s;
}

} // namespace mesh_draft_kernels

#endif // MESH_DRAFT_KERNELS_H
