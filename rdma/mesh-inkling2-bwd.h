#ifndef MESH_INKLING2_BWD_H
#define MESH_INKLING2_BWD_H

// ============================================================================
// Inkling-2-Mini AOT Metal 4 Backward & Dense-Attention Kernels
//
// Zero eager PyTorch runtime execution: every Inkling-2 forward & backward
// operation executes natively inside `libmesh-graph` static Metal 4 workspaces,
// reading resident NVFP4 / MXFP8 weights directly in registers (zero BF16
// expert weight materialization!).
// ============================================================================

#include <stdint.h>
#include <string>

namespace mesh_inkling2_bwd {

struct MgRmsNormBwdDesc {
  uint32_t M;
  uint32_t D;
  uint32_t has_weight;
  uint32_t accum;
  float eps;
};

struct MgAttnResBwdDesc {
  uint32_t num_blocks;
  uint32_t T;
  uint32_t D;
  uint32_t Q_streams;
  uint32_t flags; // bit0=has_nw, bit1=has_addend, bit2=norm_values, bit3=dy_fp32, bit4=accum
  float eps;
};

struct MgLoopGateBwdDesc {
  uint32_t T;
  uint32_t D;
  uint32_t flags; // bit0=accum_dest, bit1=accum_msg
  float eps;
};

struct MgSconvBwdDesc {
  uint32_t B;
  uint32_t T;
  uint32_t C;
  uint32_t H_dyn;
  uint32_t flags; // bit0=is_dyn, bit1=k_major, bit2=no_res, bit3=accum
  float inv_norm;
};

struct MgQkvrPrepBwdDesc {
  uint32_t T;
  uint32_t n_q_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t d_rel;
  uint32_t has_tau;
  float qk_clip_thresh;
  float rel_clip_thresh;
  float eps;
};

struct MgI2DenseAttnDesc {
  uint32_t T;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t D;
  uint32_t rel_extent;
  uint32_t sliding_window;
  uint32_t is_local;
  uint32_t flags; // bit0=write_ag_eff_w (fwd) / has_d_ag_eff_w (bwd)
  float scale;
};

struct MgMoeBwdRouteDesc {
  uint32_t M;
  uint32_t E;
  uint32_t top_k;
  uint32_t has_bias;
  float route_scale;
};

struct MgMoeBwdGemmDesc {
  uint64_t expert_w_data_stride;
  uint64_t expert_w_scale_stride;
  uint64_t expert_w_meta_stride;
  uint32_t M;
  uint32_t D;
  uint32_t inter_dim;
  uint32_t top_k;
  uint32_t flags; // bit0=has_global_meta, bit1=default_scale, bit2=accum_dx
  float gate_softcap;
  float up_softcap;
};

struct MgLmHeadCeDesc {
  uint32_t T;
  uint32_t D;
  uint32_t V;
  uint32_t accum;
  float softcap;
};

struct MgVocabGradTop1Desc {
  uint32_t T;
  uint32_t D;
  uint32_t V;
  uint32_t use_flu_gate;
  float min_lp;
  float softcap;
};

struct MgLinearDxGenericDesc {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t accum;
};

struct MgI2SplitAttnDesc {
  uint32_t P;
  uint32_t S;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t D;
  uint32_t rel_extent;
  uint32_t sliding_window;
  uint32_t is_local;
  uint32_t c_start;
  uint32_t c_end;
  uint32_t flags; // bit0=ag_eff, bit1=o_prem/d_o_prem, bit2=accum_kv_p
  float scale;
};

struct MgVocabBoltzmannDesc {
  uint32_t T;
  uint32_t D;
  uint32_t V;
  uint32_t flags; // bit0=has_grad, bit1=prev_h_shift, bit2=has_lse_prev
  float beta;
  float inv_temp_prior;
  float softcap;
  float grad_clip;
  uint32_t n_chunks;
};

inline std::string build_inkling2_bwd_msl() {
  std::string s;
  s.reserve(48000);
  s += R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MgRmsNormBwdDesc { uint M, D, has_weight, accum; float eps; };
struct MgAttnResBwdDesc { uint num_blocks, T, D, Q_streams, flags; float eps; };
struct MgLoopGateBwdDesc { uint T, D, flags; float eps; };
struct MgSconvBwdDesc { uint B, T, C, H_dyn, flags; float inv_norm; };
struct MgQkvrPrepBwdDesc { uint T, n_q_heads, n_kv_heads, head_dim, d_rel, has_tau; float qk_clip_thresh, rel_clip_thresh, eps; };
struct MgI2DenseAttnDesc { uint T, H_q, H_kv, D, rel_extent, sliding_window, is_local, flags; float scale; };
struct MgMoeBwdRouteDesc { uint M, E, top_k, has_bias; float route_scale; };
struct MgMoeBwdGemmDesc {
  ulong expert_w_data_stride, expert_w_scale_stride, expert_w_meta_stride;
  uint M, D, inter_dim, top_k, flags;
  float gate_softcap, up_softcap;
};
struct MgLmHeadCeDesc { uint T, D, V, accum; float softcap; };

inline float i2_tanh_safe(float x) {
  return tanh(clamp(x, -18.0f, 18.0f));
}

inline float i2_tg_sum(float v, uint lane, uint sg, uint n_sg, threadgroup float* sm) {
  float s = simd_sum(v);
  if (lane == 0u) sm[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float x = (lane < n_sg) ? sm[lane] : 0.0f;
    float tot = simd_sum(x);
    if (lane == 0u) sm[8] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = sm[8];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

// Exact FP8 E4M3FN & NVFP4 E2M1 decoders matching mesh-wcodec.h bit-for-bit.
inline float i2_e4m3_decode(uchar b) {
  uint sign = (uint(b) >> 7u) & 1u;
  uint exp  = (uint(b) >> 3u) & 0xFu;
  uint mant = uint(b) & 0x7u;
  float val;
  if (exp == 0u) {
    val = ldexp(float(mant), -9);
  } else if (exp == 15u && mant == 7u) {
    val = 0.0f;
  } else {
    val = ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
  }
  return sign ? -val : val;
}

inline float i2_e8m0_decode(uchar b) {
  return as_type<float>(uint(b) << 23u);
}

constant float I2_FP4_LUT[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
 -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

inline void i2_nvfp4_decode16(uint2 pk, float sc, thread float4& f0, thread float4& f1, thread float4& f2, thread float4& f3) {
  uint w0 = pk.x, w1 = pk.y;
  f0 = float4(I2_FP4_LUT[w0 & 15u], I2_FP4_LUT[(w0 >> 4u) & 15u], I2_FP4_LUT[(w0 >> 8u) & 15u], I2_FP4_LUT[(w0 >> 12u) & 15u]) * sc;
  f1 = float4(I2_FP4_LUT[(w0 >> 16u) & 15u], I2_FP4_LUT[(w0 >> 20u) & 15u], I2_FP4_LUT[(w0 >> 24u) & 15u], I2_FP4_LUT[(w0 >> 28u) & 15u]) * sc;
  f2 = float4(I2_FP4_LUT[w1 & 15u], I2_FP4_LUT[(w1 >> 4u) & 15u], I2_FP4_LUT[(w1 >> 8u) & 15u], I2_FP4_LUT[(w1 >> 12u) & 15u]) * sc;
  f3 = float4(I2_FP4_LUT[(w1 >> 16u) & 15u], I2_FP4_LUT[(w1 >> 20u) & 15u], I2_FP4_LUT[(w1 >> 24u) & 15u], I2_FP4_LUT[(w1 >> 28u) & 15u]) * sc;
}

// ============================================================================
// 1. MG_OP_RMS_NORM_BWD: exact backward of y = rms_norm(x, w, eps) -> dX
// Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel]] void mg_i2_rms_norm_bwd(
    const device bfloat* dY [[buffer(0)]],
    const device bfloat* X  [[buffer(1)]],
    const device bfloat* W  [[buffer(2)]],
    device bfloat* dX       [[buffer(3)]],
    constant MgRmsNormBwdDesc& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (m >= p.M) return;
  threadgroup float sm[16];
  const ulong base = ulong(m) * p.D;
  float ss = 0.0f;
  float dot_gx = 0.0f;
  for (uint d = tid; d < p.D; d += 256u) {
    float x = float(X[base + d]);
    float dy = float(dY[base + d]);
    float g = p.has_weight ? (dy * float(W[d])) : dy;
    ss += x * x;
    dot_gx += g * x;
  }
  float inv_rms = rsqrt(i2_tg_sum(ss, lane, sg, 8u, sm) / float(p.D) + p.eps);
  float c = i2_tg_sum(dot_gx, lane, sg, 8u, sm) * (inv_rms * inv_rms * inv_rms) / float(p.D);
  for (uint d = tid; d < p.D; d += 256u) {
    float x = float(X[base + d]);
    float dy = float(dY[base + d]);
    float g = p.has_weight ? (dy * float(W[d])) : dy;
    float dx = g * inv_rms - x * c;
    if (p.accum) dx += float(dX[base + d]);
    dX[base + d] = bfloat(dx);
  }
}

// ============================================================================
// 2. MG_OP_ATTN_RES_MIX_BWD: exact backward of Block Attention Residuals
// Grid: (T, 1, 1), TG: (256, 1, 1). Supports N <= 16, Q_streams <= 4.
// ============================================================================
[[kernel]] void mg_i2_attn_res_mix_bwd(
    const device bfloat* stack_in [[buffer(0)]],
    const device bfloat* last_in  [[buffer(1)]],
    const device bfloat* add_in   [[buffer(2)]],
    const device float* query     [[buffer(3)]], // [Q, D] (pre-scaled)
    const device bfloat* norm_w   [[buffer(4)]], // [Q, D]
    const device bfloat* dY_bf16  [[buffer(5)]], // [Q, T, D]
    const device float*  dY_f32   [[buffer(6)]], // [Q, T, D]
    device bfloat* d_stack        [[buffer(7)]], // [num_blocks, T, D]
    device bfloat* d_last         [[buffer(8)]], // [T, D]
    device bfloat* d_add          [[buffer(9)]], // [T, D]
    constant MgAttnResBwdDesc& p  [[buffer(10)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) return;
  const uint N = min(p.num_blocks + 1u, 16u);
  const uint Qs = min(p.Q_streams, 4u);
  const uint D = p.D;
  const bool has_nw = (p.flags & 1u) != 0u;
  const bool has_add = (p.flags & 2u) != 0u;
  const bool norm_vals = (p.flags & 4u) != 0u;
  const bool dy_f32 = (p.flags & 8u) != 0u;
  const bool accum = (p.flags & 16u) != 0u;

  threadgroup float sm_inv_rms[16];
  threadgroup float sm_probs[4 * 16];
  threadgroup float sm_mixed_rstd[4];
  threadgroup float sm_mixed_c[4];
  threadgroup float sm_dprob[4 * 16];
  threadgroup float sm_dlogit[4 * 16];
  threadgroup float sm_red[16];

  // Pass 1: recompute inv_rms[n] and softmax probs[q, n]
  for (uint n = 0u; n < N; ++n) {
    bool is_last = (n == p.num_blocks);
    ulong sbase = is_last ? (ulong(t) * D) : ((ulong(n) * p.T + t) * D);
    float ss = 0.0f;
    float qd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint d = tid; d < D; d += 256u) {
      float v = is_last ? (float(last_in[sbase + d]) + (has_add ? float(add_in[sbase + d]) : 0.0f))
                        : float(stack_in[sbase + d]);
      ss += v * v;
      for (uint q = 0u; q < Qs; ++q) qd[q] += query[ulong(q) * D + d] * v;
    }
    float ir = rsqrt(i2_tg_sum(ss, lane, sg, 8u, sm_red) / float(D) + p.eps);
    if (tid == 0u) sm_inv_rms[n] = ir;
    for (uint q = 0u; q < Qs; ++q) {
      float lg = i2_tg_sum(qd[q], lane, sg, 8u, sm_red) * ir;
      if (tid == 0u) sm_probs[q * 16u + n] = lg;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < Qs) {
    float mx = -1e30f;
    for (uint n = 0u; n < N; ++n) mx = max(mx, sm_probs[tid * 16u + n]);
    float den = 0.0f;
    for (uint n = 0u; n < N; ++n) {
      float e = exp(sm_probs[tid * 16u + n] - mx);
      sm_probs[tid * 16u + n] = e;
      den += e;
    }
    float inv_d = 1.0f / max(den, 1e-20f);
    for (uint n = 0u; n < N; ++n) sm_probs[tid * 16u + n] *= inv_d;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: if has_nw, compute mixed_rstd[q] and RMSNorm backward scalar c[q] = sum_d (g_d * mixed_d) * rstd^3 / D
  for (uint q = 0u; q < Qs; ++q) {
    float ss_m = 0.0f;
    float dot_gm = 0.0f;
    ulong ybase = (ulong(q) * p.T + t) * D;
    for (uint d = tid; d < D; d += 256u) {
      float mx = 0.0f;
      for (uint n = 0u; n < N; ++n) {
        bool is_last = (n == p.num_blocks);
        ulong sbase = is_last ? (ulong(t) * D) : ((ulong(n) * p.T + t) * D);
        float v = is_last ? (float(last_in[sbase + d]) + (has_add ? float(add_in[sbase + d]) : 0.0f))
                          : float(stack_in[sbase + d]);
        float val = norm_vals ? (v * sm_inv_rms[n]) : v;
        mx += sm_probs[q * 16u + n] * val;
      }
      if (has_nw) {
        float dy = dy_f32 ? dY_f32[ybase + d] : float(dY_bf16[ybase + d]);
        float g = dy * float(norm_w[ulong(q) * D + d]);
        ss_m += mx * mx;
        dot_gm += g * mx;
      }
    }
    if (has_nw) {
      float rstd = rsqrt(i2_tg_sum(ss_m, lane, sg, 8u, sm_red) / float(D) + p.eps);
      float c = i2_tg_sum(dot_gm, lane, sg, 8u, sm_red) * (rstd * rstd * rstd) / float(D);
      if (tid == 0u) { sm_mixed_rstd[q] = rstd; sm_mixed_c[q] = c; }
    } else if (tid == 0u) {
      sm_mixed_rstd[q] = 1.0f; sm_mixed_c[q] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 3: compute d_prob[q, n] = sum_d d_mixed[q, d] * val[n, d], then softmax backward -> d_logit[q, n]
  for (uint n = 0u; n < N; ++n) {
    bool is_last = (n == p.num_blocks);
    ulong sbase = is_last ? (ulong(t) * D) : ((ulong(n) * p.T + t) * D);
    float dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint d = tid; d < D; d += 256u) {
      // Recompute mixed[q] only if has_nw
      float mvec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (has_nw) {
        for (uint nn = 0u; nn < N; ++nn) {
          bool il = (nn == p.num_blocks);
          ulong sb = il ? (ulong(t) * D) : ((ulong(nn) * p.T + t) * D);
          float vv = il ? (float(last_in[sb + d]) + (has_add ? float(add_in[sb + d]) : 0.0f))
                        : float(stack_in[sb + d]);
          float vl = norm_vals ? (vv * sm_inv_rms[nn]) : vv;
          for (uint q = 0u; q < Qs; ++q) mvec[q] += sm_probs[q * 16u + nn] * vl;
        }
      }
      float v = is_last ? (float(last_in[sbase + d]) + (has_add ? float(add_in[sbase + d]) : 0.0f))
                        : float(stack_in[sbase + d]);
      float val_n = norm_vals ? (v * sm_inv_rms[n]) : v;
      for (uint q = 0u; q < Qs; ++q) {
        ulong ybase = (ulong(q) * p.T + t) * D;
        float dy = dy_f32 ? dY_f32[ybase + d] : float(dY_bf16[ybase + d]);
        float dm = has_nw ? (dy * float(norm_w[ulong(q) * D + d]) * sm_mixed_rstd[q] - mvec[q] * sm_mixed_c[q]) : dy;
        dp[q] += dm * val_n;
      }
    }
    for (uint q = 0u; q < Qs; ++q) {
      float s_dp = i2_tg_sum(dp[q], lane, sg, 8u, sm_red);
      if (tid == 0u) sm_dprob[q * 16u + n] = s_dp;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < Qs) {
    float dot_p = 0.0f;
    for (uint n = 0u; n < N; ++n) dot_p += sm_probs[tid * 16u + n] * sm_dprob[tid * 16u + n];
    for (uint n = 0u; n < N; ++n) {
      sm_dlogit[tid * 16u + n] = sm_probs[tid * 16u + n] * (sm_dprob[tid * 16u + n] - dot_p);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 4: for each source n, accumulate d_src_norm[n, d] -> backprop through RMSNorm(src[n]) -> write d_stack / d_last / d_add
  for (uint n = 0u; n < N; ++n) {
    bool is_last = (n == p.num_blocks);
    ulong sbase = is_last ? (ulong(t) * D) : ((ulong(n) * p.T + t) * D);
    float ir = sm_inv_rms[n];
    float dot_gx = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
      float mvec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (has_nw) {
        for (uint nn = 0u; nn < N; ++nn) {
          bool il = (nn == p.num_blocks);
          ulong sb = il ? (ulong(t) * D) : ((ulong(nn) * p.T + t) * D);
          float vv = il ? (float(last_in[sb + d]) + (has_add ? float(add_in[sb + d]) : 0.0f))
                        : float(stack_in[sb + d]);
          float vl = norm_vals ? (vv * sm_inv_rms[nn]) : vv;
          for (uint q = 0u; q < Qs; ++q) mvec[q] += sm_probs[q * 16u + nn] * vl;
        }
      }
      float v = is_last ? (float(last_in[sbase + d]) + (has_add ? float(add_in[sbase + d]) : 0.0f))
                        : float(stack_in[sbase + d]);
      float d_sn = 0.0f;
      for (uint q = 0u; q < Qs; ++q) {
        d_sn += sm_dlogit[q * 16u + n] * query[ulong(q) * D + d];
        if (norm_vals) {
          ulong ybase = (ulong(q) * p.T + t) * D;
          float dy = dy_f32 ? dY_f32[ybase + d] : float(dY_bf16[ybase + d]);
          float dm = has_nw ? (dy * float(norm_w[ulong(q) * D + d]) * sm_mixed_rstd[q] - mvec[q] * sm_mixed_c[q]) : dy;
          d_sn += sm_probs[q * 16u + n] * dm;
        }
      }
      dot_gx += d_sn * v;
    }
    float c_n = i2_tg_sum(dot_gx, lane, sg, 8u, sm_red) * (ir * ir * ir) / float(D);
    for (uint d = tid; d < D; d += 256u) {
      float mvec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (has_nw) {
        for (uint nn = 0u; nn < N; ++nn) {
          bool il = (nn == p.num_blocks);
          ulong sb = il ? (ulong(t) * D) : ((ulong(nn) * p.T + t) * D);
          float vv = il ? (float(last_in[sb + d]) + (has_add ? float(add_in[sb + d]) : 0.0f))
                        : float(stack_in[sb + d]);
          float vl = norm_vals ? (vv * sm_inv_rms[nn]) : vv;
          for (uint q = 0u; q < Qs; ++q) mvec[q] += sm_probs[q * 16u + nn] * vl;
        }
      }
      float v = is_last ? (float(last_in[sbase + d]) + (has_add ? float(add_in[sbase + d]) : 0.0f))
                        : float(stack_in[sbase + d]);
      float d_sn = 0.0f;
      float d_raw = 0.0f;
      for (uint q = 0u; q < Qs; ++q) {
        d_sn += sm_dlogit[q * 16u + n] * query[ulong(q) * D + d];
        ulong ybase = (ulong(q) * p.T + t) * D;
        float dy = dy_f32 ? dY_f32[ybase + d] : float(dY_bf16[ybase + d]);
        float dm = has_nw ? (dy * float(norm_w[ulong(q) * D + d]) * sm_mixed_rstd[q] - mvec[q] * sm_mixed_c[q]) : dy;
        if (norm_vals) d_sn += sm_probs[q * 16u + n] * dm;
        else d_raw += sm_probs[q * 16u + n] * dm;
      }
      float d_v = d_raw + d_sn * ir - v * c_n;
      if (is_last) {
        float dl = accum ? (float(d_last[sbase + d]) + d_v) : d_v;
        d_last[sbase + d] = bfloat(dl);
        if (has_add) {
          float da = accum ? (float(d_add[sbase + d]) + d_v) : d_v;
          d_add[sbase + d] = bfloat(da);
        }
      } else {
        float ds = accum ? (float(d_stack[sbase + d]) + d_v) : d_v;
        d_stack[sbase + d] = bfloat(ds);
      }
    }
  }
}

// ============================================================================
// 3. MG_OP_LOOP_GATE_NORM_BWD: exact backward of rms_norm((1-tanh(f))*dest + tanh(g)*msg, w)
// Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel]] void mg_i2_loop_gate_norm_bwd(
    const device bfloat* dY      [[buffer(0)]],
    const device bfloat* dest    [[buffer(1)]],
    const device bfloat* msg     [[buffer(2)]],
    const device bfloat* gain    [[buffer(3)]],
    const device bfloat* forget  [[buffer(4)]],
    const device bfloat* norm_w  [[buffer(5)]],
    device bfloat* d_dest        [[buffer(6)]],
    device bfloat* d_msg         [[buffer(7)]],
    device bfloat* d_gain        [[buffer(8)]],
    device bfloat* d_forget      [[buffer(9)]],
    constant MgLoopGateBwdDesc& p [[buffer(10)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) return;
  threadgroup float sm[16];
  const ulong base = ulong(t) * p.D;
  const bool accum_dest = (p.flags & 1u) != 0u;
  const bool accum_msg  = (p.flags & 2u) != 0u;
  float ss = 0.0f;
  float dot_gh = 0.0f;
  for (uint d = tid; d < p.D; d += 256u) {
    float dst = float(dest[base + d]);
    float m   = float(msg[base + d]);
    float tg  = i2_tanh_safe(float(gain[base + d]));
    float tf  = i2_tanh_safe(float(forget[base + d]));
    float h   = (1.0f - tf) * dst + tg * m;
    float g   = float(dY[base + d]) * float(norm_w[d]);
    ss += h * h;
    dot_gh += g * h;
  }
  float inv_rms = rsqrt(i2_tg_sum(ss, lane, sg, 8u, sm) / float(p.D) + p.eps);
  float c = i2_tg_sum(dot_gh, lane, sg, 8u, sm) * (inv_rms * inv_rms * inv_rms) / float(p.D);
  for (uint d = tid; d < p.D; d += 256u) {
    float dst = float(dest[base + d]);
    float m   = float(msg[base + d]);
    float tg  = i2_tanh_safe(float(gain[base + d]));
    float tf  = i2_tanh_safe(float(forget[base + d]));
    float h   = (1.0f - tf) * dst + tg * m;
    float g   = float(dY[base + d]) * float(norm_w[d]);
    float dh  = g * inv_rms - h * c;
    float dd  = dh * (1.0f - tf);
    float dm  = dh * tg;
    float dg  = dh * m * (1.0f - tg * tg);
    float df  = -dh * dst * (1.0f - tf * tf);
    d_dest[base + d]   = bfloat(accum_dest ? (float(d_dest[base + d]) + dd) : dd);
    d_msg[base + d]    = bfloat(accum_msg  ? (float(d_msg[base + d]) + dm)  : dm);
    d_gain[base + d]   = bfloat(dg);
    d_forget[base + d] = bfloat(df);
  }
}

// ============================================================================
// 4. MG_OP_SCONV_BWD: exact causal k=4 depthwise short-conv backward
// Static: y[t] = (x[t] + sw0*x[t-3] + sw1*x[t-2] + sw2*x[t-1] + sw3*x[t]) * inv_norm
// Dynamic: y[t] = (x[t] + (sw0+d0[t])*x[t] + (sw1+d1[t])*x[t-1] + (sw2+d2[t])*x[t-2] + (sw3+d3[t])*x[t-3]) * inv_norm
// Grid: threads (B * C, 1, 1) for dX; plus (B * T * H_dyn, 1, 1) for d_dyn_w
// ============================================================================
[[kernel]] void mg_i2_sconv_bwd_dx(
    const device bfloat* dY       [[buffer(0)]],
    const device bfloat* static_w [[buffer(1)]],
    const device bfloat* dyn_w    [[buffer(2)]],
    device bfloat* dX             [[buffer(3)]],
    constant MgSconvBwdDesc& p    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.B * p.C) return;
  uint b = gid / p.C;
  uint c = gid % p.C;
  bool is_dyn = (p.flags & 1u) != 0u;
  bool k_major = (p.flags & 2u) != 0u;
  bool no_res = (p.flags & 4u) != 0u;
  bool accum = (p.flags & 8u) != 0u;
  float sw0 = k_major ? float(static_w[0u * p.C + c]) : float(static_w[c * 4u + 0u]);
  float sw1 = k_major ? float(static_w[1u * p.C + c]) : float(static_w[c * 4u + 1u]);
  float sw2 = k_major ? float(static_w[2u * p.C + c]) : float(static_w[c * 4u + 2u]);
  float sw3 = k_major ? float(static_w[3u * p.C + c]) : float(static_w[c * 4u + 3u]);
  float inv_norm = (p.inv_norm > 0.0f) ? p.inv_norm : (no_res ? 1.0f : (is_dyn ? rsqrt(9.0f) : rsqrt(5.0f)));
  uint h_dyn = max(p.H_dyn, 1u);
  uint head_dim = max(p.C / h_dyn, 1u);
  uint dh = min(c / head_dim, h_dyn - 1u);

  for (uint t = 0u; t < p.T; ++t) {
    float acc = 0.0f;
    for (uint lag = 0u; lag < 4u; ++lag) {
      uint tp = t + lag;
      if (tp >= p.T) break;
      float dy = float(dY[(ulong(b) * p.T + tp) * p.C + c]) * inv_norm;
      float w;
      if (!is_dyn) {
        w = (lag == 0u) ? ((no_res ? 0.0f : 1.0f) + sw3)
          : (lag == 1u) ? sw2
          : (lag == 2u) ? sw1
                        : sw0;
      } else {
        ulong doff = ((ulong(b) * p.T + tp) * h_dyn + dh) * 4ul;
        float dw = float(dyn_w[doff + lag]);
        float sw = (lag == 0u) ? ((no_res ? 0.0f : 1.0f) + sw0)
                 : (lag == 1u) ? sw1
                 : (lag == 2u) ? sw2
                               : sw3;
        w = sw + dw;
      }
      acc += dy * w;
    }
    ulong xoff = (ulong(b) * p.T + t) * p.C + c;
    if (accum) acc += float(dX[xoff]);
    dX[xoff] = bfloat(acc);
  }
}

[[kernel]] void mg_i2_sconv_bwd_ddyn(
    const device bfloat* dY    [[buffer(0)]],
    const device bfloat* X     [[buffer(1)]],
    device bfloat* d_dyn_w     [[buffer(2)]],
    constant MgSconvBwdDesc& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  uint h_dyn = max(p.H_dyn, 1u);
  if (gid >= p.B * p.T * h_dyn) return;
  uint dh = gid % h_dyn;
  uint bt = gid / h_dyn;
  uint b = bt / p.T;
  uint t = bt % p.T;
  uint head_dim = p.C / h_dyn;
  uint c0 = dh * head_dim;
  bool no_res = (p.flags & 4u) != 0u;
  float inv_norm = (p.inv_norm > 0.0f) ? p.inv_norm : (no_res ? 1.0f : rsqrt(9.0f));
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  ulong ybase = (ulong(b) * p.T + t) * p.C + c0;
  for (uint j = 0u; j < head_dim; ++j) {
    float dy = float(dY[ybase + j]) * inv_norm;
    g0 += dy * float(X[ybase + j]);
    if (t >= 1u) g1 += dy * float(X[(ulong(b) * p.T + (t - 1u)) * p.C + c0 + j]);
    if (t >= 2u) g2 += dy * float(X[(ulong(b) * p.T + (t - 2u)) * p.C + c0 + j]);
    if (t >= 3u) g3 += dy * float(X[(ulong(b) * p.T + (t - 3u)) * p.C + c0 + j]);
  }
  ulong doff = ulong(gid) * 4ul;
  d_dyn_w[doff + 0u] = bfloat(g0);
  d_dyn_w[doff + 1u] = bfloat(g1);
  d_dyn_w[doff + 2u] = bfloat(g2);
  d_dyn_w[doff + 3u] = bfloat(g3);
}

// ============================================================================
// 5. MG_OP_INKLING2_QKVR_PREP_BWD: exact backward of Q/R scaled L2-clip, K L2-clip, V RMSNorm
// Grid: (T * stride_t, 1, 1), TG: (128, 1, 1)
// ============================================================================
[[kernel]] void mg_i2_qkvr_prep_bwd(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_in    [[buffer(1)]],
    const device bfloat* v_in    [[buffer(2)]],
    const device bfloat* r_in    [[buffer(3)]],
    const device bfloat* q_scale [[buffer(4)]],
    const device bfloat* r_scale [[buffer(5)]],
    const device float*  tau     [[buffer(6)]],
    const device bfloat* dQ_out  [[buffer(7)]],
    const device bfloat* dK_out  [[buffer(8)]],
    const device bfloat* dV_out  [[buffer(9)]],
    const device bfloat* dR_out  [[buffer(10)]],
    device bfloat* dQ_in         [[buffer(11)]],
    device bfloat* dK_in         [[buffer(12)]],
    device bfloat* dV_in         [[buffer(13)]],
    device bfloat* dR_in         [[buffer(14)]],
    constant MgQkvrPrepBwdDesc& c [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  uint stride_t = c.n_q_heads + 2u * c.n_kv_heads + ((c.d_rel > 0u) ? c.n_q_heads : 0u);
  uint t = tgid / stride_t;
  uint idx = tgid % stride_t;
  if (t >= c.T) return;
  threadgroup float sm[16];
  float tau_t = (c.has_tau != 0u) ? tau[t] : 1.0f;

  // Q head: u = q_in * q_scale, y = u * min(T / (||u|| + eps), 1) * tau_t
  if (idx < c.n_q_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_q_heads + h) * c.head_dim;
    const device bfloat* sc = q_scale + ulong(h) * c.head_dim;
    float ss = 0.0f, dot_gu = 0.0f;
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float u = float(q_in[base + d]) * float(sc[d]);
      float dy = float(dQ_out[base + d]) * tau_t;
      ss += u * u;
      dot_gu += dy * u;
    }
    float norm = sqrt(i2_tg_sum(ss, lane, sg, 4u, sm));
    float ratio = c.qk_clip_thresh / (norm + c.eps);
    float dgu = i2_tg_sum(dot_gu, lane, sg, 4u, sm);
    bool clipped = (ratio < 1.0f);
    float inv_n = clipped ? (ratio / max(norm * (norm + c.eps), 1e-12f)) : 0.0f;
    float mult = clipped ? ratio : 1.0f;
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float s_d = float(sc[d]);
      float u = float(q_in[base + d]) * s_d;
      float dy = float(dQ_out[base + d]) * tau_t;
      float du = dy * mult - (clipped ? (u * dgu * inv_n) : 0.0f);
      dQ_in[base + d] = bfloat(du * s_d);
    }
    return;
  }
  idx -= c.n_q_heads;
  // K head: L2-clip without scale
  if (idx < c.n_kv_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_kv_heads + h) * c.head_dim;
    float ss = 0.0f, dot_gu = 0.0f;
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float u = float(k_in[base + d]);
      float dy = float(dK_out[base + d]);
      ss += u * u;
      dot_gu += dy * u;
    }
    float norm = sqrt(i2_tg_sum(ss, lane, sg, 4u, sm));
    float ratio = c.qk_clip_thresh / (norm + c.eps);
    float dgu = i2_tg_sum(dot_gu, lane, sg, 4u, sm);
    bool clipped = (ratio < 1.0f);
    float inv_n = clipped ? (ratio / max(norm * (norm + c.eps), 1e-12f)) : 0.0f;
    float mult = clipped ? ratio : 1.0f;
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float u = float(k_in[base + d]);
      float dy = float(dK_out[base + d]);
      float du = dy * mult - (clipped ? (u * dgu * inv_n) : 0.0f);
      dK_in[base + d] = bfloat(du);
    }
    return;
  }
  idx -= c.n_kv_heads;
  // V head: weightless RMSNorm
  if (idx < c.n_kv_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_kv_heads + h) * c.head_dim;
    float ss = 0.0f, dot_gx = 0.0f;
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float x = float(v_in[base + d]);
      float dy = float(dV_out[base + d]);
      ss += x * x;
      dot_gx += dy * x;
    }
    float rstd = rsqrt(i2_tg_sum(ss, lane, sg, 4u, sm) / float(c.head_dim) + c.eps);
    float coeff = i2_tg_sum(dot_gx, lane, sg, 4u, sm) * (rstd * rstd * rstd) / float(c.head_dim);
    for (uint d = tid; d < c.head_dim; d += 128u) {
      dV_in[base + d] = bfloat(float(dV_out[base + d]) * rstd - float(v_in[base + d]) * coeff);
    }
    return;
  }
  idx -= c.n_kv_heads;
  // R head: scaled L2-clip (+ tau)
  if (c.d_rel > 0u && idx < c.n_q_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_q_heads + h) * c.d_rel;
    const device bfloat* sc = r_scale + ulong(h) * c.d_rel;
    float ss = 0.0f, dot_gu = 0.0f;
    for (uint d = tid; d < c.d_rel; d += 128u) {
      float u = float(r_in[base + d]) * float(sc[d]);
      float dy = float(dR_out[base + d]) * tau_t;
      ss += u * u;
      dot_gu += dy * u;
    }
    float norm = sqrt(i2_tg_sum(ss, lane, sg, 4u, sm));
    float ratio = c.rel_clip_thresh / (norm + c.eps);
    float dgu = i2_tg_sum(dot_gu, lane, sg, 4u, sm);
    bool clipped = (ratio < 1.0f);
    float inv_n = clipped ? (ratio / max(norm * (norm + c.eps), 1e-12f)) : 0.0f;
    float mult = clipped ? ratio : 1.0f;
    for (uint d = tid; d < c.d_rel; d += 128u) {
      float s_d = float(sc[d]);
      float u = float(r_in[base + d]) * s_d;
      float dy = float(dR_out[base + d]) * tau_t;
      float du = dy * mult - (clipped ? (u * dgu * inv_n) : 0.0f);
      dR_in[base + d] = bfloat(du * s_d);
    }
  }
}

// ============================================================================
// 6. MG_OP_INKLING2_DENSE_ATTN_FWD & BWD (causal relative-bias GQA + gate + sink + AG-graph grad!)
// Forward grid: (T * H_q, 1, 1), TG: (128, 1, 1) -> D=128 (1 dim per thread!)
// ============================================================================
[[kernel]] void mg_i2_dense_attn_fwd(
    const device bfloat* Q         [[buffer(0)]], // [T, H_q, D]
    const device bfloat* K         [[buffer(1)]], // [T, H_kv, D]
    const device bfloat* V         [[buffer(2)]], // [T, H_kv, D]
    const device bfloat* rel_table [[buffer(3)]], // [T, H_q, rel_extent]
    const device bfloat* gate      [[buffer(4)]], // [T, H_q, D]
    const device bfloat* sinks     [[buffer(5)]], // [T, H_q]
    device bfloat* gated_out       [[buffer(6)]], // [T, H_q, D]
    device float*  lse_out         [[buffer(7)]], // [T, H_q]
    device bfloat* ag_eff_w        [[buffer(8)]], // [H_q, T, T] (optional if flags&1)
    constant MgI2DenseAttnDesc& p  [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  uint t = tgid / p.H_q;
  uint h = tgid % p.H_q;
  if (t >= p.T) return;
  uint gqa = p.H_q / p.H_kv;
  uint hkv = h / gqa;
  threadgroup float sm[16];

  ulong qbase = (ulong(t) * p.H_q + h) * p.D;
  float q_d = (tid < p.D) ? float(Q[qbase + tid]) : 0.0f;
  ulong rbase = (ulong(t) * p.H_q + h) * p.rel_extent;
  uint s_start = (p.is_local != 0u && t >= p.sliding_window) ? (t + 1u - p.sliding_window) : 0u;

  // Online softmax over causal keys s in [s_start, t]
  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o_d = 0.0f;
  for (uint s = s_start; s <= t; ++s) {
    ulong kvbase = (ulong(s) * p.H_kv + hkv) * p.D;
    float prod = (tid < p.D) ? (q_d * float(K[kvbase + tid])) : 0.0f;
    float qk = i2_tg_sum(prod, lane, sg, 4u, sm) * p.scale;
    uint dist = t - s;
    float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
    float sc = qk + rb;
    float m_new = max(m_max, sc);
    float alpha = exp(m_max - m_new);
    float w_s = exp(sc - m_new);
    l_sum = l_sum * alpha + w_s;
    float v_d = (tid < p.D) ? float(V[kvbase + tid]) : 0.0f;
    o_d = o_d * alpha + w_s * v_d;
    m_max = m_new;
  }
  float lse = m_max + log(max(l_sum, 1e-20f));
  if (tid == 0u) lse_out[ulong(t) * p.H_q + h] = lse;

  float sink_v = float(sinks[ulong(t) * p.H_q + h]);
  float sg_val = 1.0f / (1.0f + exp(-(lse - sink_v)));
  if (tid < p.D) {
    float out_d = o_d / max(l_sum, 1e-20f);
    float g_d = 1.0f / (1.0f + exp(-float(gate[qbase + tid])));
    gated_out[qbase + tid] = bfloat(out_d * g_d * sg_val);
  }
  if ((p.flags & 1u) != 0u) {
    ulong ag_row = (ulong(h) * p.T + t) * p.T;
    for (uint s = tid; s < p.T; s += 128u) {
      if (s < s_start || s > t) {
        ag_eff_w[ag_row + s] = bfloat(0.0f);
      }
    }
    // Recompute exact scores for [s_start..t] to write eff_w = softmax(sc) * sg_val
    for (uint s = s_start; s <= t; ++s) {
      ulong kvbase = (ulong(s) * p.H_kv + hkv) * p.D;
      float prod = (tid < p.D) ? (q_d * float(K[kvbase + tid])) : 0.0f;
      float qk = i2_tg_sum(prod, lane, sg, 4u, sm) * p.scale;
      uint dist = t - s;
      float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
      if (tid == 0u) ag_eff_w[ag_row + s] = bfloat(exp(qk + rb - lse) * sg_val);
    }
  }
}

// Backward Q-parallel pass (100% atomic-free!): outputs dQ, d_rel_table, d_gate, d_sinks
// Grid: (T * H_q, 1, 1), TG: (128, 1, 1)
[[kernel]] void mg_i2_dense_attn_bwd_q(
    const device bfloat* Q         [[buffer(0)]],
    const device bfloat* K         [[buffer(1)]],
    const device bfloat* V         [[buffer(2)]],
    const device bfloat* rel_table [[buffer(3)]],
    const device bfloat* gate      [[buffer(4)]],
    const device bfloat* sinks     [[buffer(5)]],
    const device float*  lse_in    [[buffer(6)]],
    const device bfloat* d_gated   [[buffer(7)]],
    const device bfloat* d_ag_eff  [[buffer(8)]], // optional [H_q, T, T]
    device bfloat* dQ              [[buffer(9)]],
    device bfloat* d_rel_table     [[buffer(10)]],
    device bfloat* d_gate          [[buffer(11)]],
    device bfloat* d_sinks         [[buffer(12)]],
    constant MgI2DenseAttnDesc& p  [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  uint t = tgid / p.H_q;
  uint h = tgid % p.H_q;
  if (t >= p.T) return;
  uint gqa = p.H_q / p.H_kv;
  uint hkv = h / gqa;
  bool has_dag = (p.flags & 1u) != 0u;
  threadgroup float sm[16];

  ulong qbase = (ulong(t) * p.H_q + h) * p.D;
  ulong rbase = (ulong(t) * p.H_q + h) * p.rel_extent;
  float q_d = (tid < p.D) ? float(Q[qbase + tid]) : 0.0f;
  float lse = lse_in[ulong(t) * p.H_q + h];
  float sink_v = float(sinks[ulong(t) * p.H_q + h]);
  float sg_val = 1.0f / (1.0f + exp(-(lse - sink_v)));
  float g_raw = (tid < p.D) ? float(gate[qbase + tid]) : 0.0f;
  float sig_g = 1.0f / (1.0f + exp(-g_raw));
  float dg_out = (tid < p.D) ? float(d_gated[qbase + tid]) : 0.0f;
  uint s_start = (p.is_local != 0u && t >= p.sliding_window) ? (t + 1u - p.sliding_window) : 0u;

  // Zero d_rel_table row
  for (uint e = tid; e < p.rel_extent; e += 128u) d_rel_table[rbase + e] = bfloat(0.0f);

  // Pass 1: recompute out_d = sum_s w_s * v_s AND sum_s w_s * d_ag_eff[s]
  float out_d = 0.0f;
  float d_sg_from_ag = 0.0f;
  ulong ag_row = (ulong(h) * p.T + t) * p.T;
  for (uint s = s_start; s <= t; ++s) {
    ulong kvbase = (ulong(s) * p.H_kv + hkv) * p.D;
    float prod = (tid < p.D) ? (q_d * float(K[kvbase + tid])) : 0.0f;
    float qk = i2_tg_sum(prod, lane, sg, 4u, sm) * p.scale;
    uint dist = t - s;
    float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
    float w_s = exp(qk + rb - lse);
    float v_d = (tid < p.D) ? float(V[kvbase + tid]) : 0.0f;
    out_d += w_s * v_d;
    if (has_dag && tid == 0u) d_sg_from_ag += w_s * float(d_ag_eff[ag_row + s]);
  }

  // Gate & sink_gate gradients: gated = out * sig_g * sg_val
  float d_out_d = dg_out * sig_g * sg_val;
  if (tid < p.D) {
    d_gate[qbase + tid] = bfloat(dg_out * out_d * sg_val * sig_g * (1.0f - sig_g));
  }
  float d_sg_from_out = i2_tg_sum((tid < p.D) ? (dg_out * out_d * sig_g) : 0.0f, lane, sg, 4u, sm);
  if (tid == 0u) sm[9] = d_sg_from_out + d_sg_from_ag;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float d_sg = sm[9];
  float d_lse_minus_sink = d_sg * sg_val * (1.0f - sg_val);
  if (tid == 0u) d_sinks[ulong(t) * p.H_q + h] = bfloat(-d_lse_minus_sink);

  // Softmax backward constant D_dot = sum_s w_s * (d_w_s_out + d_w_s_ag)
  // Note: sum_s w_s * (d_out . v_s) = d_out . out, and sum_s w_s * (d_ag_eff * sg_val) = d_sg_from_ag * sg_val!
  float d_dot_out = i2_tg_sum((tid < p.D) ? (d_out_d * out_d) : 0.0f, lane, sg, 4u, sm);
  if (tid == 0u) sm[10] = d_dot_out + (has_dag ? (d_sg_from_ag * sg_val) : 0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float D_dot = sm[10];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: d_score[s] = w_s * (d_w[s] - D_dot + d_lse_minus_sink) -> accumulate dQ and write d_rel_table!
  float dq_d = 0.0f;
  for (uint s = s_start; s <= t; ++s) {
    ulong kvbase = (ulong(s) * p.H_kv + hkv) * p.D;
    float k_d = (tid < p.D) ? float(K[kvbase + tid]) : 0.0f;
    float v_d = (tid < p.D) ? float(V[kvbase + tid]) : 0.0f;
    float qk = i2_tg_sum(q_d * k_d, lane, sg, 4u, sm) * p.scale;
    float dw_out = i2_tg_sum(d_out_d * v_d, lane, sg, 4u, sm);
    uint dist = t - s;
    float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
    float w_s = exp(qk + rb - lse);
    float dw_ag = has_dag ? (float(d_ag_eff[ag_row + s]) * sg_val) : 0.0f;
    float d_sc = w_s * (dw_out + dw_ag - D_dot + d_lse_minus_sink);
    dq_d += d_sc * p.scale * k_d;
    if (tid == 0u && dist < p.rel_extent) d_rel_table[rbase + dist] = bfloat(d_sc);
  }
  if (tid < p.D) dQ[qbase + tid] = bfloat(dq_d);
}

// Backward KV-parallel pass (100% atomic-free!): outputs dK, dV
// Grid: (T * H_kv, 1, 1), TG: (128, 1, 1)
[[kernel]] void mg_i2_dense_attn_bwd_kv(
    const device bfloat* Q         [[buffer(0)]],
    const device bfloat* K         [[buffer(1)]],
    const device bfloat* V         [[buffer(2)]],
    const device bfloat* rel_table [[buffer(3)]],
    const device bfloat* gate      [[buffer(4)]],
    const device bfloat* sinks     [[buffer(5)]],
    const device float*  lse_in    [[buffer(6)]],
    const device bfloat* d_gated   [[buffer(7)]],
    const device bfloat* d_ag_eff  [[buffer(8)]],
    const device bfloat* gated_fwd [[buffer(9)]],  // [T, H_q, D] from fwd -> avoids recomputing out_d!
    device bfloat* dK              [[buffer(10)]],
    device bfloat* dV              [[buffer(11)]],
    constant MgI2DenseAttnDesc& p  [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  uint s = tgid / p.H_kv;
  uint hkv = tgid % p.H_kv;
  if (s >= p.T) return;
  uint gqa = p.H_q / p.H_kv;
  bool has_dag = (p.flags & 1u) != 0u;
  threadgroup float sm[16];

  ulong kvbase = (ulong(s) * p.H_kv + hkv) * p.D;
  float k_d = (tid < p.D) ? float(K[kvbase + tid]) : 0.0f;
  float v_d = (tid < p.D) ? float(V[kvbase + tid]) : 0.0f;
  float dk_d = 0.0f, dv_d = 0.0f;
  uint t_end = (p.is_local != 0u) ? min(p.T, s + p.sliding_window) : p.T;

  for (uint gh = 0u; gh < gqa; ++gh) {
    uint h = hkv * gqa + gh;
    for (uint t = s; t < t_end; ++t) {
      ulong qbase = (ulong(t) * p.H_q + h) * p.D;
      ulong rbase = (ulong(t) * p.H_q + h) * p.rel_extent;
      float q_d = (tid < p.D) ? float(Q[qbase + tid]) : 0.0f;
      float lse = lse_in[ulong(t) * p.H_q + h];
      float sink_v = float(sinks[ulong(t) * p.H_q + h]);
      float sg_val = 1.0f / (1.0f + exp(-(lse - sink_v)));
      float g_raw = (tid < p.D) ? float(gate[qbase + tid]) : 0.0f;
      float sig_g = 1.0f / (1.0f + exp(-g_raw));
      float dg_out = (tid < p.D) ? float(d_gated[qbase + tid]) : 0.0f;
      float gf_d = (tid < p.D) ? float(gated_fwd[qbase + tid]) : 0.0f;

      // Exact identity: dg_out * gated_fwd = (dg_out * sig_g * sg_val) * out_d = d_out_d * out_d!
      // And d_sg_from_out = (dg_out . gated_fwd) / sg_val!
      float d_dot_out = i2_tg_sum((tid < p.D) ? (dg_out * gf_d) : 0.0f, lane, sg, 4u, sm);
      float d_out_d = dg_out * sig_g * sg_val;
      float d_sg_from_ag = 0.0f;
      if (has_dag) {
        // Need sum_{s'} w_{t,s'} * d_ag_eff[t,s'] only when AG loss is active on this visit
        // Compute via quick pass over valid s' (only triggered on the 4 AG visits!)
        uint ss0 = (p.is_local != 0u && t >= p.sliding_window) ? (t + 1u - p.sliding_window) : 0u;
        ulong ag_row = (ulong(h) * p.T + t) * p.T;
        for (uint sp = ss0; sp <= t; ++sp) {
          float dag_sp = float(d_ag_eff[ag_row + sp]);
          if (dag_sp == 0.0f) continue;
          ulong kvb2 = (ulong(sp) * p.H_kv + hkv) * p.D;
          float qk2 = i2_tg_sum((tid < p.D) ? (q_d * float(K[kvb2 + tid])) : 0.0f, lane, sg, 4u, sm) * p.scale;
          uint d2 = t - sp;
          float rb2 = (d2 < p.rel_extent) ? float(rel_table[rbase + d2]) : 0.0f;
          if (tid == 0u) d_sg_from_ag += exp(qk2 + rb2 - lse) * dag_sp;
        }
        if (tid == 0u) sm[9] = d_sg_from_ag;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        d_sg_from_ag = sm[9];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      float d_sg = (d_dot_out / max(sg_val, 1e-12f)) + d_sg_from_ag;
      float d_lse_minus_sink = d_sg * sg_val * (1.0f - sg_val);
      float D_dot = d_dot_out + (has_dag ? (d_sg_from_ag * sg_val) : 0.0f);

      float qk = i2_tg_sum(q_d * k_d, lane, sg, 4u, sm) * p.scale;
      uint dist = t - s;
      float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
      float w_s = exp(qk + rb - lse);
      float dw_out = i2_tg_sum(d_out_d * v_d, lane, sg, 4u, sm);
      float dw_ag = has_dag ? (float(d_ag_eff[(ulong(h) * p.T + t) * p.T + s]) * sg_val) : 0.0f;
      float d_sc = w_s * (dw_out + dw_ag - D_dot + d_lse_minus_sink);
      dk_d += d_sc * p.scale * q_d;
      dv_d += w_s * d_out_d;
    }
  }
  if (tid < p.D) {
    dK[kvbase + tid] = bfloat(dk_d);
    dV[kvbase + tid] = bfloat(dv_d);
  }
}

// ============================================================================
// 7. MG_OP_MOE_GROUPED_WCODEC_BWD (Resident NVFP4 & MXFP8 Weights in Registers!)
//    Zero BF16 expert weight materialization! Works for arbitrary M (chunks of 16).
// ============================================================================

// Stage 1: Exact sigmoid top-k routing + CSR active-expert grouping for arbitrary M
// Grid: (1, 1, 1), TG: (256, 1, 1)
[[kernel]] void mg_i2_moe_bwd_route_group(
    const device bfloat* logits_bf [[buffer(0)]], // [M, E]
    const device float*  bias      [[buffer(1)]], // [E]
    device uint*  texp             [[buffer(2)]], // [M * top_k]
    device float* tw               [[buffer(3)]], // [M * top_k]
    device float* s_sum_out        [[buffer(4)]], // [M]
    device uint*  active_meta      [[buffer(5)]], // [1] = n_active
    device uint*  active_exp       [[buffer(6)]], // [E]
    device uint*  active_off       [[buffer(7)]], // [E + 1]
    device uint*  active_packed    [[buffer(8)]], // [M * top_k] -> (tok<<16)|gslot
    constant MgMoeBwdRouteDesc& p  [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]) {
  // Parallel per-token top-k selection
  for (uint m = tid; m < p.M; m += 256u) {
    float best_b[8];
    float best_s[8];
    uint  best_e[8];
    for (uint k = 0u; k < p.top_k; ++k) { best_b[k] = -1e30f; best_s[k] = 0.0f; best_e[k] = 0u; }
    ulong base = ulong(m) * p.E;
    for (uint e = 0u; e < p.E; ++e) {
      float sc = 1.0f / (1.0f + exp(-float(logits_bf[base + e])));
      float bv = p.has_bias ? (sc + bias[e]) : sc;
      // Find minimum slot
      uint min_k = 0u;
      float min_v = best_b[0];
      for (uint k = 1u; k < p.top_k; ++k) {
        if (best_b[k] < min_v) { min_v = best_b[k]; min_k = k; }
      }
      if (bv > min_v) { best_b[min_k] = bv; best_s[min_k] = sc; best_e[min_k] = e; }
    }
    float ss = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) ss += best_s[k];
    float denom = max(ss, 1e-12f);
    s_sum_out[m] = denom;
    for (uint k = 0u; k < p.top_k; ++k) {
      uint gs = m * p.top_k + k;
      texp[gs] = best_e[k];
      tw[gs] = (best_s[k] / denom) * p.route_scale;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  // Single-thread O(M*K + E) CSR grouping (M*K <= 4096 -> < 15 us)
  if (tid == 0u) {
    uint counts[256];
    uint pos_e[256];
    for (uint e = 0u; e < p.E; ++e) counts[e] = 0u;
    uint total = p.M * p.top_k;
    for (uint gs = 0u; gs < total; ++gs) counts[texp[gs]]++;
    uint na = 0u, cur = 0u;
    for (uint e = 0u; e < p.E; ++e) {
      if (counts[e] > 0u) {
        active_exp[na] = e;
        active_off[na] = cur;
        pos_e[e] = cur;
        cur += counts[e];
        na++;
      }
    }
    active_off[na] = cur;
    active_meta[0] = na;
    for (uint gs = 0u; gs < total; ++gs) {
      uint e = texp[gs];
      uint m = gs / p.top_k;
      active_packed[pos_e[e]++] = (m << 16u) | (gs & 0xFFFFu);
    }
  }
}

// Stage 2 (NVFP4): d_mid_act[gslot, j] = sum_d dY[tok, d] * W2[e, d, j]
// Grid: ((inter_dim + 63)/64, E, 1), TG: (64, 1, 1) -> 1 thread per j in 64-col tile!
[[kernel]] void mg_i2_moe_bwd_w2_nt_nvfp4(
    const device bfloat* dY          [[buffer(0)]],
    const device uint*   active_meta [[buffer(1)]],
    const device uint*   active_exp  [[buffer(2)]],
    const device uint*   active_off  [[buffer(3)]],
    const device uint*   active_pk   [[buffer(4)]],
    const device uchar*  w2_data     [[buffer(5)]],
    const device uchar*  w2_scale    [[buffer(6)]],
    const device float*  w2_meta     [[buffer(7)]],
    device bfloat*       d_mid_act   [[buffer(8)]], // [M * top_k, inter_dim]
    constant MgMoeBwdGemmDesc& p     [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  uint ai = group.y;
  if (ai >= active_meta[0]) return;
  uint e = active_exp[ai];
  uint s0 = active_off[ai];
  uint cnt = active_off[ai + 1u] - s0;
  uint j0 = group.x * 64u;
  uint j = j0 + tid;
  bool valid = (j < p.inter_dim);

  float rsc = ((p.flags & 2u) != 0u) ? (1.0f / 64.0f)
            : (((p.flags & 1u) != 0u) ? w2_meta[ulong(e) * (p.expert_w_meta_stride >> 2u)] : 1.0f);
  ulong n_blk16 = ulong(p.inter_dim >> 4u);
  const device uint2* w_base = reinterpret_cast<const device uint2*>(w2_data + ulong(e) * p.expert_w_data_stride);
  const device uchar* s_base = w2_scale + ulong(e) * p.expert_w_scale_stride;
  uint blk_j = j >> 4u;
  uint sub_j = j & 15u;

  threadgroup uint sm_tok[16];
  threadgroup uint sm_gs[16];
  for (uint c0 = 0u; c0 < cnt; c0 += 16u) {
    uint nc = min(16u, cnt - c0);
    if (tid < nc) {
      uint pk = active_pk[s0 + c0 + tid];
      sm_tok[tid] = pk >> 16u;
      sm_gs[tid] = pk & 0xFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      float acc[16];
      for (uint c = 0u; c < 16u; ++c) acc[c] = 0.0f;

      for (uint d = 0u; d < p.D; ++d) {
        uint2 pk_w = w_base[ulong(d) * n_blk16 + blk_j];
        float sc = i2_e4m3_decode(s_base[ulong(d) * n_blk16 + blk_j]);
        uint word = (sub_j < 8u) ? pk_w.x : pk_w.y;
        uint nib = (word >> ((sub_j & 7u) * 4u)) & 15u;
        float w_dj = I2_FP4_LUT[nib] * sc;
        for (uint c = 0u; c < nc; ++c) {
          acc[c] = fma(float(dY[ulong(sm_tok[c]) * p.D + d]), w_dj, acc[c]);
        }
      }
      for (uint c = 0u; c < nc; ++c) {
        d_mid_act[ulong(sm_gs[c]) * p.inter_dim + j] = bfloat(acc[c] * rsc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stage 2 (MXFP8): d_mid_act[gslot, j] = sum_d dY[tok, d] * W2[e, d, j]
[[kernel]] void mg_i2_moe_bwd_w2_nt_mxfp8(
    const device bfloat* dY          [[buffer(0)]],
    const device uint*   active_meta [[buffer(1)]],
    const device uint*   active_exp  [[buffer(2)]],
    const device uint*   active_off  [[buffer(3)]],
    const device uint*   active_pk   [[buffer(4)]],
    const device uchar*  w2_data     [[buffer(5)]],
    const device uchar*  w2_scale    [[buffer(6)]],
    device bfloat*       d_mid_act   [[buffer(7)]],
    constant MgMoeBwdGemmDesc& p     [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  uint ai = group.y;
  if (ai >= active_meta[0]) return;
  uint e = active_exp[ai];
  uint s0 = active_off[ai];
  uint cnt = active_off[ai + 1u] - s0;
  uint j = group.x * 64u + tid;
  bool valid = (j < p.inter_dim);

  const device uchar* w_base = w2_data + ulong(e) * p.expert_w_data_stride;
  const device uchar* s_base = w2_scale + ulong(e) * p.expert_w_scale_stride;
  ulong row_s = ulong(p.inter_dim >> 5u);
  uint blk_s = j >> 5u;

  threadgroup uint sm_tok[16];
  threadgroup uint sm_gs[16];
  for (uint c0 = 0u; c0 < cnt; c0 += 16u) {
    uint nc = min(16u, cnt - c0);
    if (tid < nc) {
      uint pk = active_pk[s0 + c0 + tid];
      sm_tok[tid] = pk >> 16u;
      sm_gs[tid] = pk & 0xFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      float acc[16];
      for (uint c = 0u; c < 16u; ++c) acc[c] = 0.0f;
      for (uint d = 0u; d < p.D; ++d) {
        float w_dj = i2_e4m3_decode(w_base[ulong(d) * p.inter_dim + j]) * i2_e8m0_decode(s_base[ulong(d) * row_s + blk_s]);
        for (uint c = 0u; c < nc; ++c) {
          acc[c] = fma(float(dY[ulong(sm_tok[c]) * p.D + d]), w_dj, acc[c]);
        }
      }
      for (uint c = 0u; c < nc; ++c) {
        d_mid_act[ulong(sm_gs[c]) * p.inter_dim + j] = bfloat(acc[c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stage 3 (NVFP4): recompute (gate, up) + analytical SwiGLU bwd -> d_gu[gslot, 2*inter] & atomic d_tw[gslot]
// Grid: ((inter_dim + 7)/8, E, 1), TG: (128, 1, 1) (matches mg_moe_grouped_nvfp4_gate_up_swiglu!)
[[kernel]] void mg_i2_moe_bwd_gu_swiglu_nvfp4(
    const device bfloat* X           [[buffer(0)]],
    const device bfloat* d_mid_act   [[buffer(1)]], // [M * top_k, inter]
    const device float*  tw          [[buffer(2)]], // [M * top_k]
    const device uint*   active_meta [[buffer(3)]],
    const device uint*   active_exp  [[buffer(4)]],
    const device uint*   active_off  [[buffer(5)]],
    const device uint*   active_pk   [[buffer(6)]],
    const device uchar*  w13_data    [[buffer(7)]],
    const device uchar*  w13_scale   [[buffer(8)]],
    const device float*  w13_meta    [[buffer(9)]],
    device bfloat*       d_gu_out    [[buffer(10)]], // [M * top_k, 2 * inter] (split: 0..N-1 gate, N..2N-1 up)
    device atomic_float* d_tw_out    [[buffer(11)]], // [M * top_k] (zeroed prior)
    constant MgMoeBwdGemmDesc& p     [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  uint ai = group.y;
  if (ai >= active_meta[0]) return;
  uint e = active_exp[ai];
  uint s0 = active_off[ai];
  uint cnt = active_off[ai + 1u] - s0;
  uint sub = lane >> 4u;
  uint kl = lane & 15u;
  uint n = group.x * 8u + sg * 2u + sub;
  if (n >= p.inter_dim) return;

  float rsc = ((p.flags & 2u) != 0u) ? (1.0f / 64.0f)
            : (((p.flags & 1u) != 0u) ? w13_meta[ulong(e) * (p.expert_w_meta_stride >> 2u)] : 1.0f);
  ulong n_blk16 = ulong(p.D >> 4u);
  const device uint2* w_base = reinterpret_cast<const device uint2*>(w13_data + ulong(e) * p.expert_w_data_stride);
  const device uchar* s_base = w13_scale + ulong(e) * p.expert_w_scale_stride;
  const device uint2* wg_row = w_base + ulong(n) * n_blk16;
  const device uchar* sg_row = s_base + ulong(n) * n_blk16;
  const device uint2* wu_row = w_base + ulong(p.inter_dim + n) * n_blk16;
  const device uchar* su_row = s_base + ulong(p.inter_dim + n) * n_blk16;

  for (uint c = 0u; c < cnt; ++c) {
    uint pk = active_pk[s0 + c];
    uint tok = pk >> 16u;
    uint gs = pk & 0xFFFFu;
    const device vec<bfloat, 4>* xp = reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(tok) * p.D);
    float ag = 0.0f, au = 0.0f;
    for (uint blk = kl; blk < uint(n_blk16); blk += 16u) {
      uint b4 = blk << 2u;
      float4 f0, f1, f2, f3;
      i2_nvfp4_decode16(wg_row[blk], i2_e4m3_decode(sg_row[blk]), f0, f1, f2, f3);
      ag += dot(f0, float4(xp[b4])) + dot(f1, float4(xp[b4 + 1u])) + dot(f2, float4(xp[b4 + 2u])) + dot(f3, float4(xp[b4 + 3u]));
      i2_nvfp4_decode16(wu_row[blk], i2_e4m3_decode(su_row[blk]), f0, f1, f2, f3);
      au += dot(f0, float4(xp[b4])) + dot(f1, float4(xp[b4 + 1u])) + dot(f2, float4(xp[b4 + 2u])) + dot(f3, float4(xp[b4 + 3u]));
    }
    // 16-lane sub-simd reduction
    ag += simd_shuffle_xor(ag, 8u); ag += simd_shuffle_xor(ag, 4u);
    ag += simd_shuffle_xor(ag, 2u); ag += simd_shuffle_xor(ag, 1u);
    au += simd_shuffle_xor(au, 8u); au += simd_shuffle_xor(au, 4u);
    au += simd_shuffle_xor(au, 2u); au += simd_shuffle_xor(au, 1u);
    if (kl == 0u) {
      float g = ag * rsc;
      float u = au * rsc;
      float sig_g = 1.0f / (1.0f + exp(-g));
      float tg = (p.gate_softcap > 0.0f) ? i2_tanh_safe(g / p.gate_softcap) : g;
      float fg = (p.gate_softcap > 0.0f) ? (p.gate_softcap * tg) : g;
      float f_val = fg * sig_g;
      float df_dg = ((p.gate_softcap > 0.0f) ? (1.0f - tg * tg) : 1.0f) * sig_g + fg * sig_g * (1.0f - sig_g);
      float tu = (p.up_softcap > 0.0f) ? i2_tanh_safe(u / p.up_softcap) : u;
      float u_val = (p.up_softcap > 0.0f) ? (p.up_softcap * tu) : u;
      float du_du = (p.up_softcap > 0.0f) ? (1.0f - tu * tu) : 1.0f;

      float dm = float(d_mid_act[ulong(gs) * p.inter_dim + n]);
      float w_g = tw[gs];
      atomic_fetch_add_explicit(&d_tw_out[gs], dm * (f_val * u_val), memory_order_relaxed);
      float dm_w = dm * w_g;
      ulong gbase = ulong(gs) * ulong(2u * p.inter_dim);
      d_gu_out[gbase + n] = bfloat(dm_w * u_val * df_dg);
      d_gu_out[gbase + p.inter_dim + n] = bfloat(dm_w * f_val * du_du);
    }
  }
}

// Stage 3 (MXFP8)
[[kernel]] void mg_i2_moe_bwd_gu_swiglu_mxfp8(
    const device bfloat* X           [[buffer(0)]],
    const device bfloat* d_mid_act   [[buffer(1)]],
    const device float*  tw          [[buffer(2)]],
    const device uint*   active_meta [[buffer(3)]],
    const device uint*   active_exp  [[buffer(4)]],
    const device uint*   active_off  [[buffer(5)]],
    const device uint*   active_pk   [[buffer(6)]],
    const device uchar*  w13_data    [[buffer(7)]],
    const device uchar*  w13_scale   [[buffer(8)]],
    device bfloat*       d_gu_out    [[buffer(9)]],
    device atomic_float* d_tw_out    [[buffer(10)]],
    constant MgMoeBwdGemmDesc& p     [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  uint ai = group.y;
  if (ai >= active_meta[0]) return;
  uint e = active_exp[ai];
  uint s0 = active_off[ai];
  uint cnt = active_off[ai + 1u] - s0;
  uint sub = lane >> 4u;
  uint kl = lane & 15u;
  uint n = group.x * 8u + sg * 2u + sub;
  if (n >= p.inter_dim) return;

  uint D4 = p.D >> 2u;
  ulong row_s = ulong(p.D >> 5u);
  const device uchar4* w_base = reinterpret_cast<const device uchar4*>(w13_data + ulong(e) * p.expert_w_data_stride);
  const device uchar*  s_base = w13_scale + ulong(e) * p.expert_w_scale_stride;
  const device uchar4* wg_row = w_base + ulong(n) * D4;
  const device uchar*  sg_row = s_base + ulong(n) * row_s;
  const device uchar4* wu_row = w_base + ulong(p.inter_dim + n) * D4;
  const device uchar*  su_row = s_base + ulong(p.inter_dim + n) * row_s;

  for (uint c = 0u; c < cnt; ++c) {
    uint pk = active_pk[s0 + c];
    uint tok = pk >> 16u;
    uint gs = pk & 0xFFFFu;
    const device vec<bfloat, 4>* xp = reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(tok) * p.D);
    float ag = 0.0f, au = 0.0f;
    for (uint i4 = kl; i4 < D4; i4 += 16u) {
      uchar4 wgw = wg_row[i4], wuw = wu_row[i4];
      float sgs = i2_e8m0_decode(sg_row[i4 >> 3u]);
      float sus = i2_e8m0_decode(su_row[i4 >> 3u]);
      float4 xv = float4(xp[i4]);
      float4 fg4 = float4(i2_e4m3_decode(wgw.x), i2_e4m3_decode(wgw.y), i2_e4m3_decode(wgw.z), i2_e4m3_decode(wgw.w)) * sgs;
      float4 fu4 = float4(i2_e4m3_decode(wuw.x), i2_e4m3_decode(wuw.y), i2_e4m3_decode(wuw.z), i2_e4m3_decode(wuw.w)) * sus;
      ag += dot(fg4, xv);
      au += dot(fu4, xv);
    }
    ag += simd_shuffle_xor(ag, 8u); ag += simd_shuffle_xor(ag, 4u);
    ag += simd_shuffle_xor(ag, 2u); ag += simd_shuffle_xor(ag, 1u);
    au += simd_shuffle_xor(au, 8u); au += simd_shuffle_xor(au, 4u);
    au += simd_shuffle_xor(au, 2u); au += simd_shuffle_xor(au, 1u);
    if (kl == 0u) {
      float g = ag, u = au;
      float sig_g = 1.0f / (1.0f + exp(-g));
      float tg = (p.gate_softcap > 0.0f) ? i2_tanh_safe(g / p.gate_softcap) : g;
      float fg = (p.gate_softcap > 0.0f) ? (p.gate_softcap * tg) : g;
      float f_val = fg * sig_g;
      float df_dg = ((p.gate_softcap > 0.0f) ? (1.0f - tg * tg) : 1.0f) * sig_g + fg * sig_g * (1.0f - sig_g);
      float tu = (p.up_softcap > 0.0f) ? i2_tanh_safe(u / p.up_softcap) : u;
      float u_val = (p.up_softcap > 0.0f) ? (p.up_softcap * tu) : u;
      float du_du = (p.up_softcap > 0.0f) ? (1.0f - tu * tu) : 1.0f;

      float dm = float(d_mid_act[ulong(gs) * p.inter_dim + n]);
      float w_g = tw[gs];
      atomic_fetch_add_explicit(&d_tw_out[gs], dm * (f_val * u_val), memory_order_relaxed);
      float dm_w = dm * w_g;
      ulong gbase = ulong(gs) * ulong(2u * p.inter_dim);
      d_gu_out[gbase + n] = bfloat(dm_w * u_val * df_dg);
      d_gu_out[gbase + p.inter_dim + n] = bfloat(dm_w * f_val * du_du);
    }
  }
}

// Stage 4 (NVFP4): dX_slot[gslot, k] = sum_{n<2*inter} d_gu[gslot, n] * W13[e, n, k]
// Grid: ((D + 63)/64, E, 1), TG: (64, 1, 1)
[[kernel]] void mg_i2_moe_bwd_w13_nt_nvfp4(
    const device bfloat* d_gu        [[buffer(0)]],
    const device uint*   active_meta [[buffer(1)]],
    const device uint*   active_exp  [[buffer(2)]],
    const device uint*   active_off  [[buffer(3)]],
    const device uint*   active_pk   [[buffer(4)]],
    const device uchar*  w13_data    [[buffer(5)]],
    const device uchar*  w13_scale   [[buffer(6)]],
    const device float*  w13_meta    [[buffer(7)]],
    device bfloat*       dX_slot     [[buffer(8)]], // [M * top_k, D]
    constant MgMoeBwdGemmDesc& p     [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  uint ai = group.y;
  if (ai >= active_meta[0]) return;
  uint e = active_exp[ai];
  uint s0 = active_off[ai];
  uint cnt = active_off[ai + 1u] - s0;
  uint k = group.x * 64u + tid;
  bool valid = (k < p.D);

  float rsc = ((p.flags & 2u) != 0u) ? (1.0f / 64.0f)
            : (((p.flags & 1u) != 0u) ? w13_meta[ulong(e) * (p.expert_w_meta_stride >> 2u)] : 1.0f);
  ulong n_blk16 = ulong(p.D >> 4u);
  const device uint2* w_base = reinterpret_cast<const device uint2*>(w13_data + ulong(e) * p.expert_w_data_stride);
  const device uchar* s_base = w13_scale + ulong(e) * p.expert_w_scale_stride;
  uint blk_k = k >> 4u;
  uint sub_k = k & 15u;
  uint N2 = 2u * p.inter_dim;

  threadgroup uint sm_gs[16];
  for (uint c0 = 0u; c0 < cnt; c0 += 16u) {
    uint nc = min(16u, cnt - c0);
    if (tid < nc) sm_gs[tid] = active_pk[s0 + c0 + tid] & 0xFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      float acc[16];
      for (uint c = 0u; c < 16u; ++c) acc[c] = 0.0f;
      for (uint n = 0u; n < N2; ++n) {
        uint2 pk_w = w_base[ulong(n) * n_blk16 + blk_k];
        float sc = i2_e4m3_decode(s_base[ulong(n) * n_blk16 + blk_k]);
        uint word = (sub_k < 8u) ? pk_w.x : pk_w.y;
        uint nib = (word >> ((sub_k & 7u) * 4u)) & 15u;
        float w_nk = I2_FP4_LUT[nib] * sc;
        for (uint c = 0u; c < nc; ++c) {
          acc[c] = fma(float(d_gu[ulong(sm_gs[c]) * N2 + n]), w_nk, acc[c]);
        }
      }
      for (uint c = 0u; c < nc; ++c) {
        dX_slot[ulong(sm_gs[c]) * p.D + k] = bfloat(acc[c] * rsc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stage 4 (MXFP8)
[[kernel]] void mg_i2_moe_bwd_w13_nt_mxfp8(
    const device bfloat* d_gu        [[buffer(0)]],
    const device uint*   active_meta [[buffer(1)]],
    const device uint*   active_exp  [[buffer(2)]],
    const device uint*   active_off  [[buffer(3)]],
    const device uint*   active_pk   [[buffer(4)]],
    const device uchar*  w13_data    [[buffer(5)]],
    const device uchar*  w13_scale   [[buffer(6)]],
    device bfloat*       dX_slot     [[buffer(7)]],
    constant MgMoeBwdGemmDesc& p     [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  uint ai = group.y;
  if (ai >= active_meta[0]) return;
  uint e = active_exp[ai];
  uint s0 = active_off[ai];
  uint cnt = active_off[ai + 1u] - s0;
  uint k = group.x * 64u + tid;
  bool valid = (k < p.D);

  const device uchar* w_base = w13_data + ulong(e) * p.expert_w_data_stride;
  const device uchar* s_base = w13_scale + ulong(e) * p.expert_w_scale_stride;
  ulong row_s = ulong(p.D >> 5u);
  uint blk_s = k >> 5u;
  uint N2 = 2u * p.inter_dim;

  threadgroup uint sm_gs[16];
  for (uint c0 = 0u; c0 < cnt; c0 += 16u) {
    uint nc = min(16u, cnt - c0);
    if (tid < nc) sm_gs[tid] = active_pk[s0 + c0 + tid] & 0xFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      float acc[16];
      for (uint c = 0u; c < 16u; ++c) acc[c] = 0.0f;
      for (uint n = 0u; n < N2; ++n) {
        float w_nk = i2_e4m3_decode(w_base[ulong(n) * p.D + k]) * i2_e8m0_decode(s_base[ulong(n) * row_s + blk_s]);
        for (uint c = 0u; c < nc; ++c) {
          acc[c] = fma(float(d_gu[ulong(sm_gs[c]) * N2 + n]), w_nk, acc[c]);
        }
      }
      for (uint c = 0u; c < nc; ++c) {
        dX_slot[ulong(sm_gs[c]) * p.D + k] = bfloat(acc[c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stage 5a: Reduce dX_slot[m*top_k + k, d] -> dX[m, d] (+= if accum)
// Grid: ((D + 255)/256, M, 1), TG: (256, 1, 1)
[[kernel]] void mg_i2_moe_bwd_reduce_dx(
    const device bfloat* dX_slot [[buffer(0)]],
    device bfloat*       dX      [[buffer(1)]],
    constant MgMoeBwdGemmDesc& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint m = gid.y;
  if (d >= p.D || m >= p.M) return;
  float acc = ((p.flags & 4u) != 0u) ? float(dX[ulong(m) * p.D + d]) : 0.0f;
  for (uint k = 0u; k < p.top_k; ++k) {
    acc += float(dX_slot[ulong(m * p.top_k + k) * p.D + d]);
  }
  dX[ulong(m) * p.D + d] = bfloat(acc);
}

// Stage 5b: Build router d_logits[M, E] from d_tw[M, top_k]
// Grid: (M, 1, 1), TG: (128, 1, 1)
[[kernel]] void mg_i2_moe_bwd_router_dlogits(
    const device bfloat* logits_bf [[buffer(0)]],
    const device uint*   texp      [[buffer(1)]],
    const device float*  tw        [[buffer(2)]],
    const device float*  d_tw      [[buffer(3)]],
    const device float*  s_sum     [[buffer(4)]],
    device bfloat*       d_logits  [[buffer(5)]], // [M, E]
    constant MgMoeBwdRouteDesc& p  [[buffer(6)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (m >= p.M) return;
  ulong base = ulong(m) * p.E;
  for (uint e = tid; e < p.E; e += 128u) d_logits[base + e] = bfloat(0.0f);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    float dot_ws = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
      uint gs = m * p.top_k + k;
      dot_ws += d_tw[gs] * tw[gs];
    }
    float inv_s = 1.0f / max(s_sum[m], 1e-12f);
    for (uint k = 0u; k < p.top_k; ++k) {
      uint gs = m * p.top_k + k;
      uint e = texp[gs];
      float sc = 1.0f / (1.0f + exp(-float(logits_bf[base + e])));
      float d_top_s = (d_tw[gs] * p.route_scale - dot_ws) * inv_s;
      d_logits[base + e] = bfloat(d_top_s * sc * (1.0f - sc));
    }
  }
}

// ============================================================================
// 8. MG_OP_LM_HEAD_CE_BWD: Fused chunked-vocab softcapped LM-head CE + d_final_h
// Never materializes a [T, 200058] FP32 gradient tensor!
// Pass 1: online max + sum_exp + target logit -> tok_ce[t] and lse[t]
// Pass 2: d_final_h[t, d] += sum_v (w_t * (prob_v - 1[v==y]) * sech^2(raw_v/cap)) * W[v, d]
// Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel]] void mg_i2_lm_head_ce_bwd(
    const device bfloat* final_h    [[buffer(0)]], // [T, D]
    const device bfloat* unembed_w  [[buffer(1)]], // [V, D]
    const device int*    target_ids [[buffer(2)]], // [T] (target for row t; <0 = ignore)
    const device float*  ce_weights [[buffer(3)]], // [T] (0 = eval only)
    device bfloat*       d_final_h  [[buffer(4)]], // [T, D]
    device float*        tok_ce_out [[buffer(5)]], // [T]
    device float*        lse_out    [[buffer(6)]], // [T] (exact LSE for vocab flu gate!)
    constant MgLmHeadCeDesc& p      [[buffer(7)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) return;
  int y_id = target_ids[t];
  float w_ce = ce_weights[t];
  if (y_id < 0 || uint(y_id) >= p.V) {
    if (tid == 0u) tok_ce_out[t] = 0.0f;
    if (!p.accum) {
      for (uint d = tid; d < p.D; d += 256u) d_final_h[ulong(t) * p.D + d] = bfloat(0.0f);
    }
    return;
  }

  // Cache h[t, 0..D-1] in threadgroup SRAM (2304 floats = 9.2 KB!)
  threadgroup float sm_h[2304];
  threadgroup float sm_dh[2304];
  threadgroup float sm_red[16];
  const ulong hbase = ulong(t) * p.D;
  for (uint d = tid; d < p.D; d += 256u) {
    sm_h[d] = float(final_h[hbase + d]);
    sm_dh[d] = p.accum ? float(d_final_h[hbase + d]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each of the 8 simdgroups processes 1 vocab row at a time (8 rows per step across D=2304)
  float local_max = -1e30f;
  float local_sum = 0.0f;
  float y_logit = 0.0f;
  const uint D4 = p.D >> 2u;
  const threadgroup float4* h4 = reinterpret_cast<const threadgroup float4*>(sm_h);

  // Pass 1: exact online LSE across all V rows
  for (uint v = sg; v < p.V; v += 8u) {
    const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(unembed_w + ulong(v) * p.D);
    float acc = 0.0f;
    for (uint d4 = lane; d4 < D4; d4 += 32u) {
      acc += dot(h4[d4], float4(w4[d4]));
    }
    float raw_lg = simd_sum(acc);
    if (lane == 0u) {
      float lg = (p.softcap > 0.0f) ? (p.softcap * i2_tanh_safe(raw_lg / p.softcap)) : raw_lg;
      if (int(v) == y_id) y_logit = lg;
      float mn = max(local_max, lg);
      local_sum = local_sum * exp(local_max - mn) + exp(lg - mn);
      local_max = mn;
    }
  }
  if (lane == 0u) { sm_red[sg] = local_max; sm_red[8u + sg] = y_logit; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g_max = -1e30f;
  for (uint s = 0u; s < 8u; ++s) g_max = max(g_max, sm_red[s]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) sm_red[sg] = local_sum * exp(local_max - g_max);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g_sum = 0.0f;
  for (uint s = 0u; s < 8u; ++s) g_sum += sm_red[s];
  float lse = g_max + log(max(g_sum, 1e-20f));
  if (tid == 0u) {
    float yl = 0.0f;
    for (uint s = 0u; s < 8u; ++s) yl += sm_red[8u + s];
    tok_ce_out[t] = lse - yl;
    lse_out[t] = lse;
  }

  // Pass 2: if w_ce != 0, accumulate d_final_h directly in SRAM (zero [T, V] buffer, zero atomics!)
  if (w_ce != 0.0f) {
    threadgroup uint  sm_v[8];
    threadgroup float sm_dr[8];
    const uint n_chunks = (p.V + 7u) / 8u;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
      uint v = ch * 8u + sg;
      float d_raw = 0.0f;
      if (v < p.V) {
        const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(unembed_w + ulong(v) * p.D);
        float acc = 0.0f;
        for (uint d4 = lane; d4 < D4; d4 += 32u) {
          acc += dot(h4[d4], float4(w4[d4]));
        }
        float raw_lg = simd_sum(acc);
        if (lane == 0u) {
          float tv = (p.softcap > 0.0f) ? i2_tanh_safe(raw_lg / p.softcap) : raw_lg;
          float lg = (p.softcap > 0.0f) ? (p.softcap * tv) : raw_lg;
          float prob = exp(lg - lse);
          float d_lg = w_ce * (prob - ((int(v) == y_id) ? 1.0f : 0.0f));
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
        if (vk < p.V && abs(dr) > 1e-10f) {
          const device bfloat* wk = unembed_w + ulong(vk) * p.D;
          for (uint d = tid; d < p.D; d += 256u) {
            sm_dh[d] = fma(dr, float(wk[d]), sm_dh[d]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint d = tid; d < p.D; d += 256u) {
    d_final_h[hbase + d] = bfloat(sm_dh[d]);
  }
}

// ============================================================================
// 9. MG_OP_VOCAB_GRAD_TOPK: Pure Metal 4 GCG hard-token proposal scorer!
// For each editable position t in [0..T-1] with mask[t]==1:
//   score(v) = -dot(grad_e[t], E_vocab[v]) + dot(grad_e[t], E_vocab[cur_id[t]])
// Filters by `allowed_vocab[v]` (uint8) and optional fluency log-prob threshold
// (`min_lp` using `final_h[t-1] @ unembed_w[v]` if `use_flu_gate != 0`), returning
// the exact top-1 best discrete replacement `(best_tok[t], best_gain[t])` in ONE pass!
// Zero [M, 200058] score matrix allocation!
// Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
struct MgVocabGradTop1Desc {
  uint T, D, V, use_flu_gate;
  float min_lp, softcap;
};

[[kernel]] void mg_i2_vocab_grad_top1(
    const device bfloat* grad_e        [[buffer(0)]], // [T, D]
    const device bfloat* embed_w       [[buffer(1)]], // [V, D]
    const device int*    cur_ids       [[buffer(2)]], // [T]
    const device uchar*  edit_mask     [[buffer(3)]], // [T] (1=editable)
    const device uchar*  allowed_vocab [[buffer(4)]], // [V] (1=allowed)
    const device bfloat* final_h       [[buffer(5)]], // [T, D] (for fluency gate)
    const device bfloat* unembed_w     [[buffer(6)]], // [V, D] (for fluency gate)
    const device float*  lse_prev      [[buffer(7)]], // [T] (optional precomputed lse[t-1])
    device int*          best_tok_out  [[buffer(8)]], // [T]
    device float*        best_gain_out [[buffer(9)]], // [T]
    constant MgVocabGradTop1Desc& p    [[buffer(10)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) return;
  if (edit_mask[t] == 0u) {
    if (tid == 0u) { best_tok_out[t] = cur_ids[t]; best_gain_out[t] = -1e30f; }
    return;
  }
  threadgroup float sm_g[2304];
  threadgroup float sm_h[2304];
  threadgroup float sm_best_v[8];
  threadgroup int   sm_best_id[8];
  threadgroup float sm_red[16];

  int cur_id = cur_ids[t];
  uint prev_t = (t > 0u) ? (t - 1u) : 0u;
  float base_dot = 0.0f;
  for (uint d = tid; d < p.D; d += 256u) {
    float g = float(grad_e[ulong(t) * p.D + d]);
    sm_g[d] = g;
    if (p.use_flu_gate != 0u) sm_h[d] = float(final_h[ulong(prev_t) * p.D + d]);
    if (cur_id >= 0 && uint(cur_id) < p.V) {
      base_dot += g * float(embed_w[ulong(cur_id) * p.D + d]);
    }
  }
  float g_dot_ecur = i2_tg_sum(base_dot, lane, sg, 8u, sm_red);
  float lse_p = (p.use_flu_gate != 0u) ? lse_prev[prev_t] : 0.0f;
  const uint D4 = p.D >> 2u;
  const threadgroup float4* g4 = reinterpret_cast<const threadgroup float4*>(sm_g);
  const threadgroup float4* h4 = reinterpret_cast<const threadgroup float4*>(sm_h);

  float best_sc = -1e30f;
  int   best_id = cur_id;
  for (uint v = sg; v < p.V; v += 8u) {
    if (int(v) == cur_id || allowed_vocab[v] == 0u) continue;
    const device vec<bfloat, 4>* e4 = reinterpret_cast<const device vec<bfloat, 4>*>(embed_w + ulong(v) * p.D);
    float acc = 0.0f;
    for (uint d4 = lane; d4 < D4; d4 += 32u) {
      acc += dot(g4[d4], float4(e4[d4]));
    }
    float g_dot_ev = simd_sum(acc);
    float sc = g_dot_ecur - g_dot_ev;
    if (sc <= best_sc) continue;
    if (p.use_flu_gate != 0u) {
      const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(unembed_w + ulong(v) * p.D);
      float hacc = 0.0f;
      for (uint d4 = lane; d4 < D4; d4 += 32u) {
        hacc += dot(h4[d4], float4(w4[d4]));
      }
      float raw_lg = simd_sum(hacc);
      float lg = (p.softcap > 0.0f) ? (p.softcap * i2_tanh_safe(raw_lg / p.softcap)) : raw_lg;
      if ((lg - lse_p) < p.min_lp) continue;
    }
    best_sc = sc;
    best_id = int(v);
  }
  if (lane == 0u) { sm_best_v[sg] = best_sc; sm_best_id[sg] = best_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float bv = -1e30f;
    int bi = cur_id;
    for (uint s = 0u; s < 8u; ++s) {
      if (sm_best_v[s] > bv) { bv = sm_best_v[s]; bi = sm_best_id[s]; }
    }
    best_tok_out[t] = bi;
    best_gain_out[t] = bv;
  }
}

// ============================================================================
// 10. Exact arbitrary-shape linear_dx fallback (when K % 64 != 0 or N < 32)
//     dX[m, n] = (accum ? dX[m, n] : 0) + sum_{k < K} dY[m, k] * W[k, n]
//     Grid: threads (N, M, 1)
// ============================================================================
struct MgLinearDxGenericDesc { uint M, N, K, accum; };

[[kernel]] void mg_i2_linear_dx_generic(
    const device bfloat* dY [[buffer(0)]],
    const device bfloat* W  [[buffer(1)]],
    device bfloat* dX       [[buffer(2)]],
    constant MgLinearDxGenericDesc& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint n = gid.x;
  uint m = gid.y;
  if (n >= p.N || m >= p.M) return;
  float acc = (p.accum != 0u) ? float(dX[ulong(m) * p.N + n]) : 0.0f;
  const device bfloat* dy_row = dY + ulong(m) * p.K;
  for (uint k = 0u; k < p.K; ++k) {
    acc = fma(float(dy_row[k]), float(W[ulong(k) * p.N + n]), acc);
  }
  dX[ulong(m) * p.N + n] = bfloat(acc);
}

// ============================================================================
// 11. MG_OP_INKLING2_SPLIT_ATTN_FWD / BWD_Q / BWD_KV
//     Split Primal/Adjoint KV-Cache primitive:
//       - Zero-copy read-only prefix KV (K_p[P, H_kv, D], V_p[P, H_kv, D])
//       - Suffix Q_s[S, H_q, D], K_s[S, H_kv, D], V_s[S, H_kv, D] at pos P..P+S-1
//       - Optional span-partitioned prefix OV output o_prem_g[S, H_q, D] for [c_start, c_end)
//       - Exact reverse-mode adjoints for (d_gated, d_ag_eff, d_o_prem) with
//         atomic-free accumulation (+=) directly into persistent (dK_p, dV_p)!
// ============================================================================
struct MgI2SplitAttnDesc {
  uint P, S, H_q, H_kv, D, rel_extent, sliding_window, is_local, c_start, c_end, flags;
  float scale;
};

[[kernel]] void mg_i2_split_attn_fwd(
    const device bfloat* Q_s       [[buffer(0)]], // [S, H_q, D]
    device bfloat*       K_p       [[buffer(1)]], // [P, H_kv, D] (written at cur_pos if flags&8)
    device bfloat*       V_p       [[buffer(2)]], // [P, H_kv, D] (written at cur_pos if flags&8)
    const device bfloat* K_s       [[buffer(3)]], // [S, H_kv, D]
    const device bfloat* V_s       [[buffer(4)]], // [S, H_kv, D]
    const device bfloat* rel_table [[buffer(5)]], // [S, H_q, rel_extent]
    const device bfloat* gate      [[buffer(6)]], // [S, H_q, D]
    const device bfloat* sinks     [[buffer(7)]], // [S, H_q]
    device bfloat* gated_out       [[buffer(8)]], // [S, H_q, D]
    device float*  lse_out         [[buffer(9)]], // [S, H_q]
    device bfloat* ag_eff_w        [[buffer(10)]], // [H_q, S, P+S] (opt flags&1)
    device bfloat* o_prem_out      [[buffer(11)]], // [S, H_q, D]   (opt flags&2)
    const device int* cur_pos_buf  [[buffer(12)]], // [1] (opt flags&8: S==1 decode step pos)
    constant MgI2SplitAttnDesc& p  [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  uint t_s = tgid / p.H_q;
  uint h = tgid % p.H_q;
  if (t_s >= p.S) return;
  uint gqa = p.H_q / p.H_kv;
  uint hkv = h / gqa;
  bool decode_mode = (p.flags & 8u) != 0u;
  uint L = p.P + p.S;
  uint eff_P = decode_mode ? uint(max(0, cur_pos_buf[0])) : p.P;
  uint t_abs = eff_P + t_s;
  uint c0 = p.c_start;
  uint c1 = (p.c_end > 0u && p.c_end <= eff_P) ? p.c_end : eff_P;
  bool write_ag = (p.flags & 1u) != 0u;
  bool write_op = (p.flags & 2u) != 0u;
  threadgroup float sm[16];

  // In S==1 decode mode, scatter-write K_s[0], V_s[0] into K_p[eff_P], V_p[eff_P] once per KV head (zero race!)
  if (decode_mode && t_s == 0u && (h % gqa) == 0u && eff_P < p.P && tid < p.D) {
    ulong dst_kv = (ulong(eff_P) * p.H_kv + hkv) * p.D + tid;
    ulong src_kv = ulong(hkv) * p.D + tid;
    K_p[dst_kv] = K_s[src_kv];
    V_p[dst_kv] = V_s[src_kv];
  }

  ulong qbase = (ulong(t_s) * p.H_q + h) * p.D;
  ulong rbase = (ulong(t_s) * p.H_q + h) * p.rel_extent;
  float q_d = (tid < p.D) ? float(Q_s[qbase + tid]) : 0.0f;
  uint s_start = (p.is_local != 0u && t_abs >= p.sliding_window) ? (t_abs + 1u - p.sliding_window) : 0u;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o_d = 0.0f;
  float op_d = 0.0f;
  for (uint s = s_start; s <= t_abs; ++s) {
    float k_d, v_d;
    if (s < eff_P) {
      ulong kvb = (ulong(s) * p.H_kv + hkv) * p.D;
      k_d = (tid < p.D) ? float(K_p[kvb + tid]) : 0.0f;
      v_d = (tid < p.D) ? float(V_p[kvb + tid]) : 0.0f;
    } else {
      ulong kvb = (ulong(s - eff_P) * p.H_kv + hkv) * p.D;
      k_d = (tid < p.D) ? float(K_s[kvb + tid]) : 0.0f;
      v_d = (tid < p.D) ? float(V_s[kvb + tid]) : 0.0f;
    }
    float qk = i2_tg_sum(q_d * k_d, lane, sg, 4u, sm) * p.scale;
    uint dist = t_abs - s;
    float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
    float sc = qk + rb;
    float m_new = max(m_max, sc);
    float alpha = exp(m_max - m_new);
    float w_s = exp(sc - m_new);
    l_sum = l_sum * alpha + w_s;
    o_d = o_d * alpha + w_s * v_d;
    if (write_op) {
      op_d = op_d * alpha + ((s >= c0 && s < c1) ? (w_s * v_d) : 0.0f);
    }
    m_max = m_new;
  }
  float lse = m_max + log(max(l_sum, 1e-20f));
  if (tid == 0u) lse_out[ulong(t_s) * p.H_q + h] = lse;

  float sink_v = float(sinks[ulong(t_s) * p.H_q + h]);
  float sg_val = 1.0f / (1.0f + exp(-(lse - sink_v)));
  if (tid < p.D) {
    float inv_l = 1.0f / max(l_sum, 1e-20f);
    float g_d = 1.0f / (1.0f + exp(-float(gate[qbase + tid])));
    float mult = inv_l * g_d * sg_val;
    gated_out[qbase + tid] = bfloat(o_d * mult);
    if (write_op) o_prem_out[qbase + tid] = bfloat(op_d * mult);
  }
  if (write_ag) {
    ulong ag_row = (ulong(h) * p.S + t_s) * L;
    for (uint s = tid; s < L; s += 128u) {
      if (s < s_start || s > t_abs) ag_eff_w[ag_row + s] = bfloat(0.0f);
    }
    for (uint s = s_start; s <= t_abs; ++s) {
      float k_d;
      if (s < eff_P) {
        k_d = (tid < p.D) ? float(K_p[(ulong(s) * p.H_kv + hkv) * p.D + tid]) : 0.0f;
      } else {
        k_d = (tid < p.D) ? float(K_s[(ulong(s - eff_P) * p.H_kv + hkv) * p.D + tid]) : 0.0f;
      }
      float qk = i2_tg_sum(q_d * k_d, lane, sg, 4u, sm) * p.scale;
      uint dist = t_abs - s;
      float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
      if (tid == 0u) ag_eff_w[ag_row + s] = bfloat(exp(qk + rb - lse) * sg_val);
    }
  }
}

[[kernel]] void mg_i2_split_attn_bwd_q(
    const device bfloat* Q_s       [[buffer(0)]],
    const device bfloat* K_p       [[buffer(1)]],
    const device bfloat* V_p       [[buffer(2)]],
    const device bfloat* K_s       [[buffer(3)]],
    const device bfloat* V_s       [[buffer(4)]],
    const device bfloat* rel_table [[buffer(5)]],
    const device bfloat* gate      [[buffer(6)]],
    const device bfloat* sinks     [[buffer(7)]],
    const device float*  lse_in    [[buffer(8)]],
    const device bfloat* d_gated   [[buffer(9)]],
    const device bfloat* d_ag_eff  [[buffer(10)]],
    const device bfloat* d_o_prem  [[buffer(11)]],
    device bfloat* dQ_s            [[buffer(12)]],
    device bfloat* d_rel_table     [[buffer(13)]],
    device bfloat* d_gate          [[buffer(14)]],
    device bfloat* d_sinks         [[buffer(15)]],
    constant MgI2SplitAttnDesc& p  [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  uint t_s = tgid / p.H_q;
  uint h = tgid % p.H_q;
  if (t_s >= p.S) return;
  uint gqa = p.H_q / p.H_kv;
  uint hkv = h / gqa;
  uint L = p.P + p.S;
  uint t_abs = p.P + t_s;
  uint c0 = p.c_start;
  uint c1 = (p.c_end > 0u && p.c_end <= p.P) ? p.c_end : p.P;
  bool has_dag = (p.flags & 1u) != 0u;
  bool has_dop = (p.flags & 2u) != 0u;
  threadgroup float sm[16];

  ulong qbase = (ulong(t_s) * p.H_q + h) * p.D;
  ulong rbase = (ulong(t_s) * p.H_q + h) * p.rel_extent;
  float q_d = (tid < p.D) ? float(Q_s[qbase + tid]) : 0.0f;
  float lse = lse_in[ulong(t_s) * p.H_q + h];
  float sink_v = float(sinks[ulong(t_s) * p.H_q + h]);
  float sg_val = 1.0f / (1.0f + exp(-(lse - sink_v)));
  float sig_g = (tid < p.D) ? (1.0f / (1.0f + exp(-float(gate[qbase + tid])))) : 0.0f;
  float dg_out = (tid < p.D) ? float(d_gated[qbase + tid]) : 0.0f;
  float dop_out = (has_dop && tid < p.D) ? float(d_o_prem[qbase + tid]) : 0.0f;
  uint s_start = (p.is_local != 0u && t_abs >= p.sliding_window) ? (t_abs + 1u - p.sliding_window) : 0u;

  for (uint e = tid; e < p.rel_extent; e += 128u) d_rel_table[rbase + e] = bfloat(0.0f);

  float out_d = 0.0f;
  float out_prem_d = 0.0f;
  float d_sg_from_ag = 0.0f;
  ulong ag_row = (ulong(h) * p.S + t_s) * L;
  for (uint s = s_start; s <= t_abs; ++s) {
    float k_d, v_d;
    if (s < p.P) {
      ulong kvb = (ulong(s) * p.H_kv + hkv) * p.D;
      k_d = (tid < p.D) ? float(K_p[kvb + tid]) : 0.0f;
      v_d = (tid < p.D) ? float(V_p[kvb + tid]) : 0.0f;
    } else {
      ulong kvb = (ulong(s - p.P) * p.H_kv + hkv) * p.D;
      k_d = (tid < p.D) ? float(K_s[kvb + tid]) : 0.0f;
      v_d = (tid < p.D) ? float(V_s[kvb + tid]) : 0.0f;
    }
    float qk = i2_tg_sum(q_d * k_d, lane, sg, 4u, sm) * p.scale;
    uint dist = t_abs - s;
    float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
    float w_s = exp(qk + rb - lse);
    out_d += w_s * v_d;
    if (has_dop && s >= c0 && s < c1) out_prem_d += w_s * v_d;
    if (has_dag && tid == 0u) d_sg_from_ag += w_s * float(d_ag_eff[ag_row + s]);
  }

  float d_out_whole = dg_out * sig_g * sg_val;
  float d_out_prem  = dop_out * sig_g * sg_val;
  float g_term = dg_out * out_d + (has_dop ? (dop_out * out_prem_d) : 0.0f);
  if (tid < p.D) {
    d_gate[qbase + tid] = bfloat(g_term * sg_val * sig_g * (1.0f - sig_g));
  }
  float d_sg_from_out = i2_tg_sum((tid < p.D) ? (g_term * sig_g) : 0.0f, lane, sg, 4u, sm);
  if (tid == 0u) {
    sm[9] = d_sg_from_out + d_sg_from_ag;
    sm[10] = d_sg_from_out * sg_val + (has_dag ? (d_sg_from_ag * sg_val) : 0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float d_sg = sm[9];
  float D_dot = sm[10];
  float d_lse_minus_sink = d_sg * sg_val * (1.0f - sg_val);
  if (tid == 0u) d_sinks[ulong(t_s) * p.H_q + h] = bfloat(-d_lse_minus_sink);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float dq_d = 0.0f;
  for (uint s = s_start; s <= t_abs; ++s) {
    float k_d, v_d;
    if (s < p.P) {
      ulong kvb = (ulong(s) * p.H_kv + hkv) * p.D;
      k_d = (tid < p.D) ? float(K_p[kvb + tid]) : 0.0f;
      v_d = (tid < p.D) ? float(V_p[kvb + tid]) : 0.0f;
    } else {
      ulong kvb = (ulong(s - p.P) * p.H_kv + hkv) * p.D;
      k_d = (tid < p.D) ? float(K_s[kvb + tid]) : 0.0f;
      v_d = (tid < p.D) ? float(V_s[kvb + tid]) : 0.0f;
    }
    float qk = i2_tg_sum(q_d * k_d, lane, sg, 4u, sm) * p.scale;
    float d_out_s = d_out_whole + ((has_dop && s >= c0 && s < c1) ? d_out_prem : 0.0f);
    float dw_out = i2_tg_sum(d_out_s * v_d, lane, sg, 4u, sm);
    uint dist = t_abs - s;
    float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
    float w_s = exp(qk + rb - lse);
    float dw_ag = has_dag ? (float(d_ag_eff[ag_row + s]) * sg_val) : 0.0f;
    float d_sc = w_s * (dw_out + dw_ag - D_dot + d_lse_minus_sink);
    dq_d += d_sc * p.scale * k_d;
    if (tid == 0u && dist < p.rel_extent) d_rel_table[rbase + dist] = bfloat(d_sc);
  }
  if (tid < p.D) dQ_s[qbase + tid] = bfloat(dq_d);
}

// Pre-pass for bwd_kv: computes exact (D_dot, d_lse_minus_sink) per (t_s, h) in O(S*(P+S)*D)
[[kernel]] void mg_i2_split_attn_bwd_kv_prep(
    const device bfloat* Q_s       [[buffer(0)]],
    const device bfloat* K_p       [[buffer(1)]],
    const device bfloat* V_p       [[buffer(2)]],
    const device bfloat* K_s       [[buffer(3)]],
    const device bfloat* V_s       [[buffer(4)]],
    const device bfloat* rel_table [[buffer(5)]],
    const device bfloat* gate      [[buffer(6)]],
    const device bfloat* sinks     [[buffer(7)]],
    const device float*  lse_in    [[buffer(8)]],
    const device bfloat* d_gated   [[buffer(9)]],
    const device bfloat* d_ag_eff  [[buffer(10)]],
    const device bfloat* d_o_prem  [[buffer(11)]],
    device float*  prep_out        [[buffer(12)]], // [S * H_q * 2] = (D_dot, d_lse_minus_sink)
    constant MgI2SplitAttnDesc& p  [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  uint t_s = tgid / p.H_q;
  uint h = tgid % p.H_q;
  if (t_s >= p.S) return;
  uint gqa = p.H_q / p.H_kv;
  uint hkv = h / gqa;
  uint L = p.P + p.S;
  uint t_abs = p.P + t_s;
  uint c0 = p.c_start;
  uint c1 = (p.c_end > 0u && p.c_end <= p.P) ? p.c_end : p.P;
  bool has_dag = (p.flags & 1u) != 0u;
  bool has_dop = (p.flags & 2u) != 0u;
  threadgroup float sm[16];

  ulong qbase = (ulong(t_s) * p.H_q + h) * p.D;
  ulong rbase = (ulong(t_s) * p.H_q + h) * p.rel_extent;
  float q_d = (tid < p.D) ? float(Q_s[qbase + tid]) : 0.0f;
  float lse = lse_in[ulong(t_s) * p.H_q + h];
  float sink_v = float(sinks[ulong(t_s) * p.H_q + h]);
  float sg_val = 1.0f / (1.0f + exp(-(lse - sink_v)));
  float sig_g = (tid < p.D) ? (1.0f / (1.0f + exp(-float(gate[qbase + tid])))) : 0.0f;
  float dg_out = (tid < p.D) ? float(d_gated[qbase + tid]) : 0.0f;
  float dop_out = (has_dop && tid < p.D) ? float(d_o_prem[qbase + tid]) : 0.0f;
  uint s_start = (p.is_local != 0u && t_abs >= p.sliding_window) ? (t_abs + 1u - p.sliding_window) : 0u;

  float out_d = 0.0f;
  float out_prem_d = 0.0f;
  float d_sg_from_ag = 0.0f;
  ulong ag_row = (ulong(h) * p.S + t_s) * L;
  for (uint s = s_start; s <= t_abs; ++s) {
    float k_d, v_d;
    if (s < p.P) {
      ulong kvb = (ulong(s) * p.H_kv + hkv) * p.D;
      k_d = (tid < p.D) ? float(K_p[kvb + tid]) : 0.0f;
      v_d = (tid < p.D) ? float(V_p[kvb + tid]) : 0.0f;
    } else {
      ulong kvb = (ulong(s - p.P) * p.H_kv + hkv) * p.D;
      k_d = (tid < p.D) ? float(K_s[kvb + tid]) : 0.0f;
      v_d = (tid < p.D) ? float(V_s[kvb + tid]) : 0.0f;
    }
    float qk = i2_tg_sum(q_d * k_d, lane, sg, 4u, sm) * p.scale;
    uint dist = t_abs - s;
    float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
    float w_s = exp(qk + rb - lse);
    out_d += w_s * v_d;
    if (has_dop && s >= c0 && s < c1) out_prem_d += w_s * v_d;
    if (has_dag && tid == 0u) d_sg_from_ag += w_s * float(d_ag_eff[ag_row + s]);
  }
  float g_term = dg_out * out_d + (has_dop ? (dop_out * out_prem_d) : 0.0f);
  float d_sg_from_out = i2_tg_sum((tid < p.D) ? (g_term * sig_g) : 0.0f, lane, sg, 4u, sm);
  if (tid == 0u) {
    float d_sg = d_sg_from_out + d_sg_from_ag;
    float D_dot = d_sg_from_out * sg_val + (has_dag ? (d_sg_from_ag * sg_val) : 0.0f);
    float d_lms = d_sg * sg_val * (1.0f - sg_val);
    ulong idx = (ulong(t_s) * p.H_q + h) * 2ul;
    prep_out[idx + 0u] = D_dot;
    prep_out[idx + 1u] = d_lms;
  }
}

// Atomic-free KV-parallel backward over all keys s in [0..P+S-1]
// Accumulates (+=) into dK_p, dV_p when flags&4!
[[kernel]] void mg_i2_split_attn_bwd_kv(
    const device bfloat* Q_s       [[buffer(0)]],
    const device bfloat* K_p       [[buffer(1)]],
    const device bfloat* V_p       [[buffer(2)]],
    const device bfloat* K_s       [[buffer(3)]],
    const device bfloat* V_s       [[buffer(4)]],
    const device bfloat* rel_table [[buffer(5)]],
    const device bfloat* gate      [[buffer(6)]],
    const device bfloat* sinks     [[buffer(7)]],
    const device float*  lse_in    [[buffer(8)]],
    const device bfloat* d_gated   [[buffer(9)]],
    const device bfloat* d_ag_eff  [[buffer(10)]],
    const device bfloat* d_o_prem  [[buffer(11)]],
    const device float*  prep_in   [[buffer(12)]], // [S * H_q * 2]
    device bfloat* dK_p            [[buffer(13)]], // [P, H_kv, D]
    device bfloat* dV_p            [[buffer(14)]], // [P, H_kv, D]
    device bfloat* dK_s            [[buffer(15)]], // [S, H_kv, D]
    device bfloat* dV_s            [[buffer(16)]], // [S, H_kv, D]
    constant MgI2SplitAttnDesc& p  [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  uint L = p.P + p.S;
  uint s = tgid / p.H_kv;
  uint hkv = tgid % p.H_kv;
  if (s >= L) return;
  uint gqa = p.H_q / p.H_kv;
  uint c0 = p.c_start;
  uint c1 = (p.c_end > 0u && p.c_end <= p.P) ? p.c_end : p.P;
  bool has_dag = (p.flags & 1u) != 0u;
  bool has_dop = (p.flags & 2u) != 0u;
  bool accum_p = (p.flags & 4u) != 0u;
  bool in_prem = (has_dop && s >= c0 && s < c1);
  threadgroup float sm[16];

  bool is_pref = (s < p.P);
  ulong kvb = (ulong(is_pref ? s : (s - p.P)) * p.H_kv + hkv) * p.D;
  float k_d = (tid < p.D) ? float(is_pref ? K_p[kvb + tid] : K_s[kvb + tid]) : 0.0f;
  float v_d = (tid < p.D) ? float(is_pref ? V_p[kvb + tid] : V_s[kvb + tid]) : 0.0f;

  uint t_s_start = is_pref ? 0u : (s - p.P);
  uint t_abs_end = (p.is_local != 0u) ? min(L, s + p.sliding_window) : L;
  uint t_s_end = (t_abs_end > p.P) ? (t_abs_end - p.P) : 0u;

  float dk_d = 0.0f;
  float dv_d = 0.0f;
  for (uint gh = 0u; gh < gqa; ++gh) {
    uint h = hkv * gqa + gh;
    for (uint t_s = t_s_start; t_s < t_s_end; ++t_s) {
      uint t_abs = p.P + t_s;
      ulong qbase = (ulong(t_s) * p.H_q + h) * p.D;
      ulong rbase = (ulong(t_s) * p.H_q + h) * p.rel_extent;
      float q_d = (tid < p.D) ? float(Q_s[qbase + tid]) : 0.0f;
      float lse = lse_in[ulong(t_s) * p.H_q + h];
      float sink_v = float(sinks[ulong(t_s) * p.H_q + h]);
      float sg_val = 1.0f / (1.0f + exp(-(lse - sink_v)));
      float sig_g = (tid < p.D) ? (1.0f / (1.0f + exp(-float(gate[qbase + tid])))) : 0.0f;
      float dg_out = (tid < p.D) ? float(d_gated[qbase + tid]) : 0.0f;
      float dop_out = (in_prem && tid < p.D) ? float(d_o_prem[qbase + tid]) : 0.0f;
      float d_out_s = (dg_out + dop_out) * sig_g * sg_val;

      ulong pidx = (ulong(t_s) * p.H_q + h) * 2ul;
      float D_dot = prep_in[pidx + 0u];
      float d_lms = prep_in[pidx + 1u];

      float qk = i2_tg_sum(q_d * k_d, lane, sg, 4u, sm) * p.scale;
      uint dist = t_abs - s;
      float rb = (dist < p.rel_extent) ? float(rel_table[rbase + dist]) : 0.0f;
      float w_s = exp(qk + rb - lse);
      float dw_out = i2_tg_sum(d_out_s * v_d, lane, sg, 4u, sm);
      float dw_ag = has_dag ? (float(d_ag_eff[(ulong(h) * p.S + t_s) * L + s]) * sg_val) : 0.0f;
      float d_sc = w_s * (dw_out + dw_ag - D_dot + d_lms);
      dk_d += d_sc * p.scale * q_d;
      dv_d += w_s * d_out_s;
    }
  }
  if (tid < p.D) {
    if (is_pref) {
      dK_p[kvb + tid] = bfloat(accum_p ? (float(dK_p[kvb + tid]) + dk_d) : dk_d);
      dV_p[kvb + tid] = bfloat(accum_p ? (float(dV_p[kvb + tid]) + dv_d) : dv_d);
    } else {
      dK_s[kvb + tid] = bfloat(dk_d);
      dV_s[kvb + tid] = bfloat(dv_d);
    }
  }
}

// ============================================================================
// 12. MG_OP_VOCAB_BOLTZMANN_SAMPLE:
//     Single-pass SRAM Gumbel-max on-policy / Discrete Langevin (GWG) sampler!
//     q(v | u, t) \propto 1[allowed(v)] * exp(inv_temp_prior * log pi(v | h_t)
//                                             - 0.5 * beta * <g_t, E_v - E_{u_t}>)
//     Zero [T, 200058] allocation; returns exact (prop_tok, prop_logq, cur_logq, prop_logp).
//     Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
struct MgVocabBoltzmannDesc {
  uint T, D, V, flags;
  float beta, inv_temp_prior, softcap, grad_clip;
  uint n_chunks;
};

static inline float i2_gumbel_from_key(ulong key) {
  // SplitMix64 hash -> open-interval uniform u in (1e-7, 1 - 1e-7) -> exact Gumbel
  ulong z = key + 0x9e3779b97f4a7c15ul;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
  z = z ^ (z >> 31);
  // Top 24 bits -> exact fp32 uniform in (2^-25, 1 - 2^-25)
  float u = (float(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
  u = clamp(u, 1e-7f, 1.0f - 1e-7f);
  return -log(-log(u));
}

[[kernel]] void mg_i2_vocab_boltzmann_sample(
    const device bfloat* grad_e        [[buffer(0)]], // [T, D] (opt if flags&1 == 0)
    const device bfloat* embed_w       [[buffer(1)]], // [V, D] (opt if flags&1 == 0)
    const device int*    cur_ids       [[buffer(2)]], // [T]
    const device uchar*  edit_mask     [[buffer(3)]], // [T]
    const device uchar*  allowed_vocab [[buffer(4)]], // [V]
    const device bfloat* final_h       [[buffer(5)]], // [T, D]
    const device bfloat* unembed_w     [[buffer(6)]], // [V, D]
    const device float*  lse_prev      [[buffer(7)]], // [T] (opt if flags&4 == 0)
    const device uint*   seed_buf      [[buffer(8)]], // [2] = {seed_lo, step_ctr}
    device int*          prop_tok_out  [[buffer(9)]], // [T]
    device float*        prop_logq_out [[buffer(10)]], // [T]
    device float*        cur_logq_out  [[buffer(11)]], // [T]
    device float*        prop_logp_out [[buffer(12)]], // [T]
    constant MgVocabBoltzmannDesc& p   [[buffer(13)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) return;
  int cur_id = cur_ids[t];
  if (edit_mask[t] == 0u) {
    if (tid == 0u) {
      prop_tok_out[t] = cur_id;
      prop_logq_out[t] = 0.0f;
      cur_logq_out[t] = 0.0f;
      prop_logp_out[t] = 0.0f;
    }
    return;
  }

  bool has_grad = ((p.flags & 1u) != 0u) && (p.beta != 0.0f);
  bool prev_shift = (p.flags & 2u) != 0u;
  bool has_lse = (p.flags & 4u) != 0u;
  uint h_t = (prev_shift && t > 0u) ? (t - 1u) : t;

  threadgroup float sm_g[2304];
  threadgroup float sm_h[2304];
  threadgroup float sm_red[16];
  threadgroup float sm_max[8];
  threadgroup float sm_sum[8];
  threadgroup float sm_gumb[8];
  threadgroup float sm_sc[8];
  threadgroup float sm_lp[8];
  threadgroup int   sm_id[8];
  threadgroup float sm_cur[8];

  float base_dot = 0.0f;
  for (uint d = tid; d < p.D; d += 256u) {
    sm_h[d] = float(final_h[ulong(h_t) * p.D + d]);
    if (has_grad) {
      float g = float(grad_e[ulong(t) * p.D + d]);
      sm_g[d] = g;
      if (cur_id >= 0 && uint(cur_id) < p.V) {
        base_dot += g * float(embed_w[ulong(cur_id) * p.D + d]);
      }
    }
  }
  float g_dot_ecur = has_grad ? i2_tg_sum(base_dot, lane, sg, 8u, sm_red) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float lse_p = has_lse ? lse_prev[h_t] : 0.0f;
  ulong seed_base = (ulong(seed_buf[0]) << 32) | ulong(seed_buf[1]);
  seed_base ^= ulong(t + 1u) * 0x517cc1b727220a95ul;

  const uint D4 = p.D >> 2u;
  const threadgroup float4* g4 = reinterpret_cast<const threadgroup float4*>(sm_g);
  const threadgroup float4* h4 = reinterpret_cast<const threadgroup float4*>(sm_h);

  float loc_max = -1e30f;
  float loc_sum = 0.0f;
  float best_gumb = -1e30f;
  float best_sc = -1e30f;
  float best_lp = -1e30f;
  int   best_id = cur_id;
  float cur_sc = -1e30f;

  for (uint v = sg; v < p.V; v += 8u) {
    if (allowed_vocab[v] == 0u) continue;
    const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(unembed_w + ulong(v) * p.D);
    float hacc = 0.0f;
    for (uint d4 = lane; d4 < D4; d4 += 32u) {
      hacc += dot(h4[d4], float4(w4[d4]));
    }
    float raw_lg = simd_sum(hacc);
    float g_dot_ev = 0.0f;
    if (has_grad) {
      const device vec<bfloat, 4>* e4 = reinterpret_cast<const device vec<bfloat, 4>*>(embed_w + ulong(v) * p.D);
      float gacc = 0.0f;
      for (uint d4 = lane; d4 < D4; d4 += 32u) {
        gacc += dot(g4[d4], float4(e4[d4]));
      }
      g_dot_ev = simd_sum(gacc);
    }
    if (lane == 0u) {
      float lg = (p.softcap > 0.0f) ? (p.softcap * i2_tanh_safe(raw_lg / p.softcap)) : raw_lg;
      float lp_v = lg - lse_p;
      float tilt = has_grad ? (-0.5f * p.beta * (g_dot_ev - g_dot_ecur)) : 0.0f;
      if (has_grad && p.grad_clip > 0.0f) {
        tilt = clamp(tilt, -p.grad_clip, p.grad_clip);
      }
      float sc = lp_v * p.inv_temp_prior + tilt;
      if (int(v) == cur_id) cur_sc = sc;
      float mn = max(loc_max, sc);
      loc_sum = loc_sum * exp(loc_max - mn) + exp(sc - mn);
      loc_max = mn;
      float gumb = sc + i2_gumbel_from_key(seed_base ^ (ulong(v) * 0x9e3779b97f4a7c15ul));
      if (gumb > best_gumb) {
        best_gumb = gumb;
        best_sc = sc;
        best_lp = lp_v;
        best_id = int(v);
      }
    }
  }
  if (lane == 0u) {
    sm_max[sg] = loc_max;
    sm_sum[sg] = loc_sum;
    sm_gumb[sg] = best_gumb;
    sm_sc[sg] = best_sc;
    sm_lp[sg] = best_lp;
    sm_id[sg] = best_id;
    sm_cur[sg] = cur_sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float g_max = -1e30f;
    float g_gumb = -1e30f;
    float g_sc = -1e30f;
    float g_lp = -1e30f;
    int   g_id = cur_id;
    float g_cur = -1e30f;
    for (uint s = 0u; s < 8u; ++s) {
      g_max = max(g_max, sm_max[s]);
      if (sm_gumb[s] > g_gumb) {
        g_gumb = sm_gumb[s];
        g_sc = sm_sc[s];
        g_lp = sm_lp[s];
        g_id = sm_id[s];
      }
      if (sm_cur[s] > g_cur) g_cur = sm_cur[s];
    }
    float g_sum = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      if (sm_max[s] > -1e20f) g_sum += sm_sum[s] * exp(sm_max[s] - g_max);
    }
    float logZ = g_max + log(max(g_sum, 1e-20f));
    prop_tok_out[t] = g_id;
    prop_logq_out[t] = g_sc - logZ;
    cur_logq_out[t] = (g_cur > -1e20f) ? (g_cur - logZ) : -1e30f;
    // If no precomputed lse_prev and pure prior (has_grad==0, inv_temp_prior==1), logZ IS exact lse!
    prop_logp_out[t] = (!has_lse && !has_grad && abs(p.inv_temp_prior - 1.0f) < 1e-6f) ? (g_lp - logZ) : g_lp;
  }
}

// Parallel-V split stage for low-T decode (grid = (T, n_chunks, 1), TG = (256, 1, 1))
// Writes 8 floats per (t, chunk): [max, sum, best_gumb, best_sc, best_lp, as_float(best_id), cur_sc, 0]
[[kernel]] void mg_i2_vocab_boltzmann_split(
    const device bfloat* grad_e        [[buffer(0)]],
    const device bfloat* embed_w       [[buffer(1)]],
    const device int*    cur_ids       [[buffer(2)]],
    const device uchar*  edit_mask     [[buffer(3)]],
    const device uchar*  allowed_vocab [[buffer(4)]],
    const device bfloat* final_h       [[buffer(5)]],
    const device bfloat* unembed_w     [[buffer(6)]],
    const device float*  lse_prev      [[buffer(7)]],
    const device uint*   seed_buf      [[buffer(8)]],
    device float*        part_out      [[buffer(9)]], // [T, n_chunks, 8]
    constant MgVocabBoltzmannDesc& p   [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]) {
  uint t = tgid.x;
  uint ch = tgid.y;
  if (t >= p.T || ch >= p.n_chunks) return;
  ulong pbase = (ulong(t) * p.n_chunks + ch) * 8ul;
  int cur_id = cur_ids[t];
  if (edit_mask[t] == 0u) {
    if (tid == 0u) {
      part_out[pbase + 0u] = -1e30f;
      part_out[pbase + 1u] = 0.0f;
      part_out[pbase + 2u] = -1e30f;
      part_out[pbase + 3u] = -1e30f;
      part_out[pbase + 4u] = 0.0f;
      part_out[pbase + 5u] = as_type<float>(cur_id);
      part_out[pbase + 6u] = -1e30f;
      part_out[pbase + 7u] = 0.0f;
    }
    return;
  }

  bool has_grad = ((p.flags & 1u) != 0u) && (p.beta != 0.0f);
  bool prev_shift = (p.flags & 2u) != 0u;
  bool has_lse = (p.flags & 4u) != 0u;
  uint h_t = (prev_shift && t > 0u) ? (t - 1u) : t;

  threadgroup float sm_g[2304];
  threadgroup float sm_h[2304];
  threadgroup float sm_red[16];
  threadgroup float sm_max[8];
  threadgroup float sm_sum[8];
  threadgroup float sm_gumb[8];
  threadgroup float sm_sc[8];
  threadgroup float sm_lp[8];
  threadgroup int   sm_id[8];
  threadgroup float sm_cur[8];

  float base_dot = 0.0f;
  for (uint d = tid; d < p.D; d += 256u) {
    sm_h[d] = float(final_h[ulong(h_t) * p.D + d]);
    if (has_grad) {
      float g = float(grad_e[ulong(t) * p.D + d]);
      sm_g[d] = g;
      if (cur_id >= 0 && uint(cur_id) < p.V) {
        base_dot += g * float(embed_w[ulong(cur_id) * p.D + d]);
      }
    }
  }
  float g_dot_ecur = has_grad ? i2_tg_sum(base_dot, lane, sg, 8u, sm_red) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float lse_p = has_lse ? lse_prev[h_t] : 0.0f;
  ulong seed_base = (ulong(seed_buf[0]) << 32) | ulong(seed_buf[1]);
  seed_base ^= ulong(t + 1u) * 0x517cc1b727220a95ul;

  const uint D4 = p.D >> 2u;
  const threadgroup float4* g4 = reinterpret_cast<const threadgroup float4*>(sm_g);
  const threadgroup float4* h4 = reinterpret_cast<const threadgroup float4*>(sm_h);

  uint v_per = (p.V + p.n_chunks - 1u) / p.n_chunks;
  uint v0 = ch * v_per;
  uint v1 = min(p.V, v0 + v_per);

  float loc_max = -1e30f;
  float loc_sum = 0.0f;
  float best_gumb = -1e30f;
  float best_sc = -1e30f;
  float best_lp = -1e30f;
  int   best_id = cur_id;
  float cur_sc = -1e30f;

  for (uint v = v0 + sg; v < v1; v += 8u) {
    if (allowed_vocab[v] == 0u) continue;
    const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(unembed_w + ulong(v) * p.D);
    float hacc = 0.0f;
    for (uint d4 = lane; d4 < D4; d4 += 32u) {
      hacc += dot(h4[d4], float4(w4[d4]));
    }
    float raw_lg = simd_sum(hacc);
    float g_dot_ev = 0.0f;
    if (has_grad) {
      const device vec<bfloat, 4>* e4 = reinterpret_cast<const device vec<bfloat, 4>*>(embed_w + ulong(v) * p.D);
      float gacc = 0.0f;
      for (uint d4 = lane; d4 < D4; d4 += 32u) {
        gacc += dot(g4[d4], float4(e4[d4]));
      }
      g_dot_ev = simd_sum(gacc);
    }
    if (lane == 0u) {
      float lg = (p.softcap > 0.0f) ? (p.softcap * i2_tanh_safe(raw_lg / p.softcap)) : raw_lg;
      float lp_v = lg - lse_p;
      float tilt = has_grad ? (-0.5f * p.beta * (g_dot_ev - g_dot_ecur)) : 0.0f;
      if (has_grad && p.grad_clip > 0.0f) {
        tilt = clamp(tilt, -p.grad_clip, p.grad_clip);
      }
      float sc = lp_v * p.inv_temp_prior + tilt;
      if (int(v) == cur_id) cur_sc = sc;
      float mn = max(loc_max, sc);
      loc_sum = loc_sum * exp(loc_max - mn) + exp(sc - mn);
      loc_max = mn;
      float gumb = sc + i2_gumbel_from_key(seed_base ^ (ulong(v) * 0x9e3779b97f4a7c15ul));
      if (gumb > best_gumb) {
        best_gumb = gumb;
        best_sc = sc;
        best_lp = lp_v;
        best_id = int(v);
      }
    }
  }
  if (lane == 0u) {
    sm_max[sg] = loc_max;
    sm_sum[sg] = loc_sum;
    sm_gumb[sg] = best_gumb;
    sm_sc[sg] = best_sc;
    sm_lp[sg] = best_lp;
    sm_id[sg] = best_id;
    sm_cur[sg] = cur_sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float g_max = -1e30f, g_gumb = -1e30f, g_sc = -1e30f, g_lp = -1e30f, g_cur = -1e30f;
    int g_id = cur_id;
    for (uint s = 0u; s < 8u; ++s) {
      g_max = max(g_max, sm_max[s]);
      if (sm_gumb[s] > g_gumb) { g_gumb = sm_gumb[s]; g_sc = sm_sc[s]; g_lp = sm_lp[s]; g_id = sm_id[s]; }
      if (sm_cur[s] > g_cur) g_cur = sm_cur[s];
    }
    float g_sum = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      if (sm_max[s] > -1e20f) g_sum += sm_sum[s] * exp(sm_max[s] - g_max);
    }
    part_out[pbase + 0u] = g_max;
    part_out[pbase + 1u] = g_sum;
    part_out[pbase + 2u] = g_gumb;
    part_out[pbase + 3u] = g_sc;
    part_out[pbase + 4u] = g_lp;
    part_out[pbase + 5u] = as_type<float>(g_id);
    part_out[pbase + 6u] = g_cur;
    part_out[pbase + 7u] = 0.0f;
  }
}

// Reduce n_chunks partials -> exact final outputs (grid = (T, 1, 1), TG = (1, 1, 1))
[[kernel]] void mg_i2_vocab_boltzmann_reduce(
    const device float* part_in       [[buffer(0)]],
    const device int*   cur_ids       [[buffer(1)]],
    const device uchar* edit_mask     [[buffer(2)]],
    device int*         prop_tok_out  [[buffer(3)]],
    device float*       prop_logq_out [[buffer(4)]],
    device float*       cur_logq_out  [[buffer(5)]],
    device float*       prop_logp_out [[buffer(6)]],
    constant MgVocabBoltzmannDesc& p  [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]]) {
  if (t >= p.T) return;
  int cur_id = cur_ids[t];
  if (edit_mask[t] == 0u) {
    prop_tok_out[t] = cur_id;
    prop_logq_out[t] = 0.0f;
    cur_logq_out[t] = 0.0f;
    prop_logp_out[t] = 0.0f;
    return;
  }
  bool has_grad = ((p.flags & 1u) != 0u) && (p.beta != 0.0f);
  bool has_lse = (p.flags & 4u) != 0u;
  float g_max = -1e30f, g_gumb = -1e30f, g_sc = -1e30f, g_lp = -1e30f, g_cur = -1e30f;
  int g_id = cur_id;
  for (uint ch = 0u; ch < p.n_chunks; ++ch) {
    ulong pb = (ulong(t) * p.n_chunks + ch) * 8ul;
    float mx = part_in[pb + 0u];
    float gb = part_in[pb + 2u];
    float cs = part_in[pb + 6u];
    g_max = max(g_max, mx);
    if (gb > g_gumb) {
      g_gumb = gb;
      g_sc = part_in[pb + 3u];
      g_lp = part_in[pb + 4u];
      g_id = as_type<int>(part_in[pb + 5u]);
    }
    if (cs > g_cur) g_cur = cs;
  }
  float g_sum = 0.0f;
  for (uint ch = 0u; ch < p.n_chunks; ++ch) {
    ulong pb = (ulong(t) * p.n_chunks + ch) * 8ul;
    float mx = part_in[pb + 0u];
    if (mx > -1e20f) g_sum += part_in[pb + 1u] * exp(mx - g_max);
  }
  float logZ = g_max + log(max(g_sum, 1e-20f));
  prop_tok_out[t] = g_id;
  prop_logq_out[t] = g_sc - logZ;
  cur_logq_out[t] = (g_cur > -1e20f) ? (g_cur - logZ) : -1e30f;
  prop_logp_out[t] = (!has_lse && !has_grad && abs(p.inv_temp_prior - 1.0f) < 1e-6f) ? (g_lp - logZ) : g_lp;
}
)MSL";
  return s;
}

} // namespace mesh_inkling2_bwd
#endif // MESH_INKLING2_BWD_H
