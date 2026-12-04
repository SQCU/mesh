#ifndef MESH_AGCACHE_H
#define MESH_AGCACHE_H

// Compiled Metal 4 kernels for:
//   - MG_OP_LOGITS_STATS_SAMPLE (124): exact FP32 lse/entropy/surprisal/Philox-sample/top-k
//   - MG_OP_PAGED_TOPP_AGCACHE  (126): exact zero-copy paged KV decode + literal top-p over {sink} U J
//                                      + unclamped int32 CSR packing + per-cut (K, g*V) FP16 readouts
//   - MG_OP_GRAPH_SINKHORN_COMPARE (127):
//       subop=0: exact coordinate-diff L2 + ping-pong stabilized log-domain Sinkhorn divergence
//                on X U {0} + gauge-invariant event/null witnesses + exact max marginal residual
//       subop=1: exact CSR literal-top-p h-hop WL propagation (native F16/F32 inputs)
//       subop=2: exact FP32 tensor parity reduction [dot, norm_a_sq, norm_b_sq, max_abs]

#include <cstdint>
#include <string>

struct MgLogitsStatsSampleDesc {
  uint32_t B;
  uint32_t V;
  uint32_t V_stride;
  uint32_t top_k;
  uint32_t is_f32;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};

struct MgPagedToppAgcacheDesc {
  uint32_t Q_len;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t D;
  uint32_t d_rel;
  uint32_t rel_extent;
  uint32_t page_size;
  uint32_t k_start;
  uint32_t n_vis;
  uint32_t prefix_len;
  uint32_t sliding_window;
  uint32_t flags;       // bit0: rel_clamp, bit1: compact_slots, bit2: ortho_cancelled, bit3: write_csr
  uint32_t stride_slot_bytes;
  uint32_t bs46_n_hi_blocks;
  uint32_t e_cap;
  uint32_t n_vis_stride;
  float    scale;
  float    top_p;
  float    _fpad0;
  float    _fpad1;
};

struct MgGraphSinkhornDesc {
  uint32_t C;
  uint32_t N_a;
  uint32_t N_b;
  uint32_t D;
  uint32_t n_iters;
  uint32_t in_dtype;    // 0=F32, 1=F16, 2=BF16
  uint32_t stride_c_ab; // float count per channel in scratch: (N_a+1)*(N_b+1)
  uint32_t stride_c_aa; // (N_a+1)*(N_a+1)
  uint32_t stride_c_bb; // (N_b+1)*(N_b+1)
  uint32_t stride_vec;  // max(N_a, N_b) + 1
  uint32_t _pad0;
  uint32_t _pad1;
  float    eps_scale;
  float    min_eps;
  float    _fpad0;
  float    _fpad1;
};

struct MgGraphWlPropDesc {
  uint32_t C;
  uint32_t N_q;
  uint32_t N_k;
  uint32_t D;
  uint32_t k_lo;
  uint32_t k_hi;
  uint32_t in_dtype;    // 0=F32, 1=F16, 2=BF16
  uint32_t edge_cap;
  float    alpha;
  float    _fpad0;
  float    _fpad1;
  float    _fpad2;
};

struct MgTensorParityDesc {
  uint32_t N;
  uint32_t a_dtype;     // 0=F32, 1=F16, 2=BF16
  uint32_t b_dtype;     // 0=F32, 1=F16, 2=BF16
  uint32_t _pad0;
};

static inline std::string mesh_agcache_metal_source() {
  return std::string(R"MSL(
// ============================================================================
// MG_OP_LOGITS_STATS_SAMPLE / MG_OP_PAGED_TOPP_AGCACHE / MG_OP_GRAPH_SINKHORN
// Appended onto lib_kvcodec so mg_decode_kv_block_to_smem & mg_kv_codec_slot_bytes_dev
// are shared bit-for-bit with mg_paged_mixed_flash_decode_split.
// ============================================================================

struct MgLogitsStatsSampleDesc {
  uint B;
  uint V;
  uint V_stride;
  uint top_k;
  uint is_f32;
  uint _pad0;
  uint _pad1;
  uint _pad2;
};

struct MgPagedToppAgcacheDesc {
  uint Q_len;
  uint H_q;
  uint H_kv;
  uint D;
  uint d_rel;
  uint rel_extent;
  uint page_size;
  uint k_start;
  uint n_vis;
  uint prefix_len;
  uint sliding_window;
  uint flags;
  uint stride_slot_bytes;
  uint bs46_n_hi_blocks;
  uint e_cap;
  uint n_vis_stride;
  float scale;
  float top_p;
  float _fpad0;
  float _fpad1;
};

struct MgGraphSinkhornDesc {
  uint C;
  uint N_a;
  uint N_b;
  uint D;
  uint n_iters;
  uint in_dtype;
  uint stride_c_ab;
  uint stride_c_aa;
  uint stride_c_bb;
  uint stride_vec;
  uint _pad0;
  uint _pad1;
  float eps_scale;
  float min_eps;
  float _fpad0;
  float _fpad1;
};

struct MgGraphWlPropDesc {
  uint C;
  uint N_q;
  uint N_k;
  uint D;
  uint k_lo;
  uint k_hi;
  uint in_dtype;
  uint edge_cap;
  float alpha;
  float _fpad0;
  float _fpad1;
  float _fpad2;
};

struct MgTensorParityDesc {
  uint N;
  uint a_dtype;
  uint b_dtype;
  uint _pad0;
};

static inline uint2 mg_ag_philox2x32(uint c0, uint c1, uint k0) {
  uint l = c0;
  uint r = c1;
  uint k = k0;
  for (uint round = 0u; round < 10u; ++round) {
    ulong prod = ulong(0xD256D193u) * ulong(l);
    uint hi = uint(prod >> 32u);
    uint lo = uint(prod);
    l = hi ^ k ^ r;
    r = lo;
    k += 0x9E3779B9u;
  }
  return uint2(l, r);
}

static inline float mg_ag_load_logit(const device uchar* raw, ulong idx, uint is_f32) {
  if (is_f32 != 0u) {
    return reinterpret_cast<const device float*>(raw)[idx];
  }
  return float(reinterpret_cast<const device bfloat*>(raw)[idx]);
}

static inline float mg_ag_load_typed(const device uchar* raw, ulong idx, uint dt) {
  if (dt == 1u) return float(reinterpret_cast<const device half*>(raw)[idx]);
  if (dt == 2u) return float(reinterpret_cast<const device bfloat*>(raw)[idx]);
  return reinterpret_cast<const device float*>(raw)[idx];
}

// Fast-math-proof IEEE-754 finiteness check (immune to -ffast-math assuming finite floats).
static inline bool mg_ag_is_finite(float x) {
  return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

// Fast-math-proof centered log-probability: prevents LLVM reassociation of (x - max_lg) - log_z into x - (max_lg + log_z).
static inline ulong mg_ag_sat_add_u64(ulong a, ulong b, ulong cap) {
  if (a >= cap) return cap;
  return (b >= cap - a) ? cap : (a + b);
}

static inline float mg_ag_centered_lp(float x, float max_lg, float log_z, uint lane) {
  if (!mg_ag_is_finite(x) || !mg_ag_is_finite(max_lg)) return -INFINITY;
  float dx = simd_shuffle(x - max_lg, lane);
  return dx - log_z;
}

// Exact two-step ldexp helper safe for large shifts (e.g., subnormal target_p shifts up to 195).
static inline float mg_ag_ldexp_safe(float x, int sh) {
  if (sh > 120) {
    int h = sh >> 1;
    return ldexp(ldexp(x, h), sh - h);
  }
  if (sh < -120) {
    int h = sh / 2;
    return ldexp(ldexp(x, h), sh - h);
  }
  return ldexp(x, sh);
}

// One threadgroup (256 threads) per batch row b in [0, B).
[[kernel]] void mg_logits_stats_sample(
    const device uchar* logits_raw   [[buffer(0)]],
    const device float* temps        [[buffer(1)]],
    const device int*   target_ids   [[buffer(2)]],
    const device uint*  seeds        [[buffer(3)]],
    device int*         sampled_tok  [[buffer(4)]],
    device float*       stats_out    [[buffer(5)]],
    device int*         top_ids      [[buffer(6)]],
    device float*       top_lps      [[buffer(7)]],
    constant MgLogitsStatsSampleDesc& d [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]) {
  const uint b = tgid;
  if (b >= d.B) return;
  const uint V = d.V;
  if (V == 0u) return;
  const ulong row_base = ulong(b) * ulong(d.V_stride);
  const float temp = temps[b];
  const uint seed0 = seeds[b * 2u];
  const uint seed1 = seeds[b * 2u + 1u];

  threadgroup float sm_f[8];
  threadgroup float sm_f2[8];
  threadgroup float sm_g[8];
  threadgroup int   sm_i[8];
  threadgroup float sm_bcast_f[4];
  threadgroup int   sm_bcast_i[4];
  threadgroup int   sm_chosen[64];

  // Pass 1: exact max logit & greedy argmax
  float local_max = -INFINITY;
  int local_arg = int(V);
  for (uint v = tid; v < V; v += 256u) {
    float x = mg_ag_load_logit(logits_raw, row_base + ulong(v), d.is_f32);
    if (local_arg == int(V) || x > local_max || (x == local_max && int(v) < local_arg)) {
      local_max = x;
      local_arg = int(v);
    }
  }
  for (uint off = 16u; off > 0u; off >>= 1u) {
    float om = simd_shuffle_down(local_max, off);
    int oa = simd_shuffle_down(local_arg, off);
    if (oa < int(V) && (local_arg == int(V) || om > local_max || (om == local_max && oa < local_arg))) {
      local_max = om;
      local_arg = oa;
    }
  }
  if (lane == 0u) {
    sm_f[sg] = local_max;
    sm_i[sg] = local_arg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gm = -INFINITY;
    int ga = int(V);
    for (uint s = 0u; s < 8u; ++s) {
      int sa = sm_i[s];
      float smv = sm_f[s];
      if (sa < int(V) && (ga == int(V) || smv > gm || (smv == gm && sa < ga))) {
        gm = smv;
        ga = sa;
      }
    }
    if (ga >= int(V)) ga = 0;
    sm_bcast_f[0] = gm;
    sm_bcast_i[0] = ga;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float max_lg = sm_bcast_f[0];
  const int greedy_tok = sm_bcast_i[0];
  const bool max_finite = mg_ag_is_finite(max_lg);

  // Pass 2: exact sum_exp, sum_xexp (centered, finite-safe), and batch-invariant Gumbel-max sampling
  // Decode temperature bitwise so Metal FTZ never flushes positive FP32 subnormals (e.g. 2^-130) to 0!
  const uint temp_bits = as_type<uint>(temp);
  const uint temp_exp_raw = (temp_bits >> 23u) & 0xFFu;
  const uint temp_frac_raw = temp_bits & 0x007FFFFFu;
  const bool temp_fin = (temp_exp_raw != 0xFFu);
  const bool temp_pos = ((temp_bits & 0x80000000u) == 0u) && ((temp_bits & 0x7FFFFFFFu) != 0u);
  const bool do_sample = temp_fin && temp_pos;
  int temp_exp = 0;
  float temp_mant = 1.0f;
  if (do_sample) {
    if (temp_exp_raw > 0u) {
      temp_exp = int(temp_exp_raw) - 126;
      temp_mant = as_type<float>(0x3F000000u | temp_frac_raw);
    } else {
      uint lz = clz(temp_frac_raw);
      uint sh = lz - 8u;
      uint norm_frac = (temp_frac_raw << sh) & 0x007FFFFFu;
      temp_exp = -125 - int(sh);
      temp_mant = as_type<float>(0x3F000000u | norm_frac);
    }
  }
  const float inv_temp_mant = 1.0f / temp_mant;
  const bool temp_ge_one = do_sample && (temp_exp >= 1);
  const float inv_t = (do_sample && !temp_ge_one && temp_exp_raw > 0u) ? (1.0f / temp) : 0.0f;
  const float max_lg_sc = (do_sample && max_finite) ? mg_ag_ldexp_safe(max_lg, -temp_exp) : 0.0f;
  const bool scale_operands = do_sample && (temp_ge_one || (max_finite && mg_ag_is_finite(max_lg_sc)));
  const uint max_lg_bits = as_type<uint>(max_lg);
  float loc_se = 0.0f;
  float loc_sxe = 0.0f;
  float loc_gbest = -INFINITY;
  int loc_gtok = int(V);

  for (uint v = tid; v < V; v += 256u) {
    float x = mg_ag_load_logit(logits_raw, row_base + ulong(v), d.is_f32);
    bool x_fin = max_finite && mg_ag_is_finite(x);
    float dx = x_fin ? simd_shuffle(x - max_lg, lane) : -INFINITY;
    bool dx_fin = x_fin && mg_ag_is_finite(dx);
    if (dx_fin) {
      float e = exp(dx);
      loc_se += e;
      loc_sxe += dx * e;
    }
    if (do_sample) {
      // Strictly batch-row-invariant Philox PRNG keyed ONLY by (v, seed1, seed0)
      uint2 rnd = mg_ag_philox2x32(v, seed1, seed0);
      // 23-bit open-interval uniform strictly in [2^-24, 1 - 2^-24] in IEEE-754 FP32
      float u = (float(rnd.x >> 9u) + 0.5f) * (1.0f / 8388608.0f);
      float gumbel = -log(-log(u));
      // Overflow-safe, FTZ-proof, fast-math-proof scaling across ALL positive FP32 temps [2^-149, FLT_MAX]:
      //  - When scale_operands is true (all temp >= 1.0f AND all tiny |max_lg| where ldexp(max_lg, -temp_exp)
      //    is finite), scale BOTH x and max_lg BEFORE subtracting so normal-vs-subnormal differences
      //    (e.g., 2^-126 vs 2^-126 + 2^-149 at T = 2^-149) are NEVER flushed to 0 by Metal FTZ!
      //  - Otherwise |max_lg| is large enough that ulp(max_lg) >> FLT_MIN, so x - max_lg is never subnormal
      //    for distinct logits; bitwise equality guards exact ties without FTZ ambiguity.
      float scaled_dx = -INFINITY;
      if (x_fin) {
        if (scale_operands) {
          float x_sc = mg_ag_ldexp_safe(x, -temp_exp);
          scaled_dx = mg_ag_is_finite(x_sc) ? (simd_shuffle(x_sc - max_lg_sc, lane) * inv_temp_mant) : -INFINITY;
        } else if (as_type<uint>(x) == max_lg_bits || (x == 0.0f && max_lg == 0.0f)) {
          scaled_dx = 0.0f;
        } else if (dx_fin) {
          if (temp_exp_raw > 0u && mg_ag_is_finite(inv_t)) {
            scaled_dx = dx * inv_t;
          } else {
            float dx_sc = mg_ag_ldexp_safe(dx, -temp_exp);
            scaled_dx = mg_ag_is_finite(dx_sc) ? (dx_sc * inv_temp_mant) : -INFINITY;
          }
        }
      }
      float score = (x_fin && mg_ag_is_finite(scaled_dx)) ? (scaled_dx + gumbel) : -INFINITY;
      if (loc_gtok == int(V) || score > loc_gbest || (score == loc_gbest && int(v) < loc_gtok)) {
        loc_gbest = score;
        loc_gtok = int(v);
      }
    }
  }
  loc_se = simd_sum(loc_se);
  loc_sxe = simd_sum(loc_sxe);
  for (uint off = 16u; off > 0u; off >>= 1u) {
    float og = simd_shuffle_down(loc_gbest, off);
    int ot = simd_shuffle_down(loc_gtok, off);
    if (ot < int(V) && (loc_gtok == int(V) || og > loc_gbest || (og == loc_gbest && ot < loc_gtok))) {
      loc_gbest = og;
      loc_gtok = ot;
    }
  }
  if (lane == 0u) {
    sm_f[sg] = loc_se;
    sm_f2[sg] = loc_sxe;
    sm_g[sg] = loc_gbest;
    sm_i[sg] = loc_gtok;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float sum_e = 0.0f;
    float sum_xe = 0.0f;
    float best_g = -INFINITY;
    int best_tok = int(V);
    for (uint s = 0u; s < 8u; ++s) {
      sum_e += sm_f[s];
      sum_xe += sm_f2[s];
      if (do_sample) {
        int st = sm_i[s];
        float sgv = sm_g[s];
        if (st < int(V) && (best_tok == int(V) || sgv > best_g || (sgv == best_g && st < best_tok))) {
          best_g = sgv;
          best_tok = st;
        }
      }
    }
    if (best_tok >= int(V)) best_tok = greedy_tok;
    float log_z = log(max(sum_e, 1e-30f));
    float lse = max_finite ? (max_lg + log_z) : -INFINITY;
    float ent = max(0.0f, log_z - (sum_xe / max(sum_e, 1e-30f)));
    int chosen = do_sample ? best_tok : greedy_tok;
    int tgt = target_ids[b];
    float tgt_lp = 0.0f;
    if (tgt >= 0 && uint(tgt) < V) {
      float tx = mg_ag_load_logit(logits_raw, row_base + ulong(uint(tgt)), d.is_f32);
      tgt_lp = mg_ag_centered_lp(tx, max_lg, log_z, lane);
    }
    float sx = mg_ag_load_logit(logits_raw, row_base + ulong(uint(chosen)), d.is_f32);
    float samp_lp = mg_ag_centered_lp(sx, max_lg, log_z, lane);
    sampled_tok[b] = chosen;
    stats_out[b * 4u + 0u] = lse;
    stats_out[b * 4u + 1u] = ent;
    stats_out[b * 4u + 2u] = tgt_lp;
    stats_out[b * 4u + 3u] = samp_lp;
    sm_bcast_f[1] = log_z;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float log_z_shared = sm_bcast_f[1];

  // Pass 3: optional exact top-K (K <= min(64, V))
  const uint K = min(min(d.top_k, 64u), V);
  if (K > 0u) {
    for (uint k = 0u; k < K; ++k) {
      float bval = -INFINITY;
      int bidx = int(V);
      for (uint v = tid; v < V; v += 256u) {
        bool used = false;
        for (uint p = 0u; p < k; ++p) {
          if (sm_chosen[p] == int(v)) { used = true; break; }
        }
        if (used) continue;
        float x = mg_ag_load_logit(logits_raw, row_base + ulong(v), d.is_f32);
        if (bidx == int(V) || x > bval || (x == bval && int(v) < bidx)) {
          bval = x;
          bidx = int(v);
        }
      }
      for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bval, off);
        int oi = simd_shuffle_down(bidx, off);
        if (oi < int(V) && (bidx == int(V) || ov > bval || (ov == bval && oi < bidx))) {
          bval = ov;
          bidx = oi;
        }
      }
      if (lane == 0u) {
        sm_f[sg] = bval;
        sm_i[sg] = bidx;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float gv = -INFINITY;
        int gi = int(V);
        for (uint s = 0u; s < 8u; ++s) {
          int si = sm_i[s];
          float sv = sm_f[s];
          if (si < int(V) && (gi == int(V) || sv > gv || (sv == gv && si < gi))) {
            gv = sv;
            gi = si;
          }
        }
        if (gi >= int(V)) gi = 0;
        sm_chosen[k] = gi;
        top_ids[ulong(b) * ulong(K) + ulong(k)] = gi;
        top_lps[ulong(b) * ulong(K) + ulong(k)] = mg_ag_centered_lp(gv, max_lg, log_z_shared, lane);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// MG_OP_PAGED_TOPP_AGCACHE (Pass 1):
//   Exact zero-copy decode of live compressed K pages -> exact scores + rel_bias
//   + causal/SWA mask + per-token sink -> exact probs_aug -> exact literal top-p
//   threshold over {sink} U J_{v,t} with:
//     1) Explicit U184 sink precedence: if top_p < 1.0 && sink_mass >= top_p -> 0 real-key edges
//     2) Exponent-normalized exact 64-bit + fractional accumulation over the entire FP32 domain (0, 1)
//
// Dispatch: threadgroups = (Q_len * H_q, 1, 1), threadsPerThreadgroup = (256, 1, 1).
// ============================================================================
[[kernel]] void mg_paged_topp_agcache_pass1(
    const device bfloat* q_in        [[buffer(0)]],  // [Q_len, H_q, D]
    const device bfloat* r_in        [[buffer(1)]],  // [Q_len, H_q, d_rel]
    const device bfloat* s_in        [[buffer(2)]],  // [Q_len, H_q]
    const device uchar*  k_pool      [[buffer(3)]],  // live visit K-half bytes
    const device uchar*  page_codecs [[buffer(4)]],  // [max_pages]
    const device long*   page_offs   [[buffer(5)]],  // [max_pages]
    const device int*    block_table [[buffer(6)]],  // [max_pages]
    const device bfloat* rel_proj    [[buffer(7)]],  // [d_rel, rel_extent]
    const device int*    q_positions [[buffer(8)]],  // [Q_len]
    device float*        ag_stats    [[buffer(9)]],  // [Q_len, H_q, 4]
    device float*        ag_tau      [[buffer(10)]], // [Q_len, H_q]
    device int*          ag_counts   [[buffer(11)]], // [Q_len, H_q]
    device float*        ag_probs    [[buffer(12)]], // [Q_len, H_q, n_vis]
    constant MgPagedToppAgcacheDesc& d [[buffer(13)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]) {
  const uint total_qh = d.Q_len * d.H_q;
  if (tgid >= total_qh) return;
  const uint qi = tgid / d.H_q;
  const uint hq = tgid % d.H_q;
  const uint gqa = max(1u, d.H_q / max(1u, d.H_kv));
  const uint hkv = hq / gqa;
  const uint D = d.D;
  const uint n_blks = D >> 6u;
  const int qpos = q_positions[qi];
  const bool rel_clamp = (d.flags & 1u) != 0u;
  const bool compact_slots = (d.flags & 2u) != 0u;
  const bool ortho_cancelled = (d.flags & 4u) != 0u;

  threadgroup float sm_q[128];       // D <= 128 enforced by host
  threadgroup float sm_r[32];        // d_rel <= 32 enforced by host
  threadgroup float sm_k[8 * 128];   // 8 simdgroups x D<=128 decoded keys in parallel
  threadgroup float sm_red[8];
  threadgroup float sm_self[8];
  threadgroup float sm_ent[8];
  threadgroup ulong sm_u64[8];
  threadgroup uint  sm_u32[8];
  threadgroup float sm_bcast_f[4];   // dedicated broadcast storage (zero aliasing with reductions!)
  threadgroup uint  sm_bcast_u[4];

  for (uint i = tid; i < D; i += 256u) {
    sm_q[i] = float(q_in[(ulong(qi) * ulong(d.H_q) + ulong(hq)) * ulong(D) + ulong(i)]) * d.scale;
  }
  for (uint i = tid; i < d.d_rel; i += 256u) {
    sm_r[i] = float(r_in[(ulong(qi) * ulong(d.H_q) + ulong(hq)) * ulong(d.d_rel) + ulong(i)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float sink_logit = float(s_in[ulong(qi) * ulong(d.H_q) + ulong(hq)]);
  const ulong prob_base = ulong(tgid) * ulong(d.n_vis_stride);

  // Pass 1a: decode each visible key (8 keys in parallel across the 8 simdgroups!) and write exact score into ag_probs
  float local_max = sink_logit;
  const uint n_vis = d.n_vis;
  const uint n_tiles = (n_vis + 7u) >> 3u;
  for (uint tile = 0u; tile < n_tiles; ++tile) {
    const uint j = tile * 8u + sg;
    if (j < n_vis) {
      const int kpos = int(d.k_start + j);
      const int dist = qpos - kpos;
      const bool valid = (dist >= 0) && (d.sliding_window == 0u || dist < int(d.sliding_window));
      if (valid) {
        const uint lp = uint(kpos) / d.page_size;
        const uint slot_in_p = uint(kpos) % d.page_size;
        const int pp = block_table[lp];
        const uint codec = uint(page_codecs[pp]);
        const ulong poff = ulong(page_offs[pp]);
        const uint ks = compact_slots
            ? mg_kv_codec_slot_bytes_dev(codec, D, d.bs46_n_hi_blocks, 0u, false)
            : d.stride_slot_bytes;
        const ulong k_off = poff + (ulong(hkv) * ulong(d.page_size) + ulong(slot_in_p)) * ulong(ks);
        for (uint blk = 0u; blk < n_blks; ++blk) {
          mg_decode_kv_block_to_smem(
              k_pool + k_off, codec, D, blk,
              d.bs46_n_hi_blocks, 0u, false, false, ortho_cancelled,
              nullptr, nullptr, nullptr, 1.0f,
              lane, sm_k + sg * D + blk * 64u);
        }
        // Fence decoded sm_k writes before cross-lane reads within the simdgroup
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float dot = 0.0f;
        for (uint i = lane; i < D; i += 32u) {
          dot += sm_q[i] * sm_k[sg * D + i];
        }
        dot = simd_sum(dot);
        if (lane == 0u) {
          float rb = 0.0f;
          if (d.d_rel > 0u && d.rel_extent > 0u) {
            if (rel_clamp || uint(dist) < d.rel_extent) {
              uint d_idx = min(uint(dist), d.rel_extent - 1u);
              for (uint rr = 0u; rr < d.d_rel; ++rr) {
                rb += sm_r[rr] * float(rel_proj[ulong(rr) * ulong(d.rel_extent) + ulong(d_idx)]);
              }
            }
          }
          float sc = dot + rb;
          ag_probs[prob_base + ulong(j)] = sc;
          if (sc > local_max) local_max = sc;
        }
      } else if (lane == 0u) {
        ag_probs[prob_base + ulong(j)] = -INFINITY;
      }
    }
  }

  // Reduce max score across threadgroup AND fence device writes to ag_probs before Pass 1b reads them!
  if (lane == 0u) sm_red[sg] = local_max;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gm = sink_logit;
    for (uint s = 0u; s < 8u; ++s) gm = max(gm, sm_red[s]);
    sm_bcast_f[0] = gm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float max_sc = sm_bcast_f[0];

  // Pass 1b: exact softmax normalization (sum_exp over {sink} U J)
  float loc_se = 0.0f;
  for (uint j = tid; j < n_vis; j += 256u) {
    float sc = ag_probs[prob_base + ulong(j)];
    float e = mg_ag_is_finite(sc) ? exp(sc - max_sc) : 0.0f;
    ag_probs[prob_base + ulong(j)] = e;
    loc_se += e;
  }
  loc_se = simd_sum(loc_se);
  if (lane == 0u) sm_red[sg] = loc_se;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float sink_e = (mg_ag_is_finite(sink_logit) && mg_ag_is_finite(max_sc)) ? exp(sink_logit - max_sc) : 0.0f;
    float total_z = sink_e;
    for (uint s = 0u; s < 8u; ++s) total_z += sm_red[s];
    float tz = max(total_z, 1e-30f);
    sm_bcast_f[1] = 1.0f / tz;
    sm_bcast_f[2] = sink_e / tz;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_z = sm_bcast_f[1];
  const float sink_mass = sm_bcast_f[2];

  // Pass 1c: normalize probs in-place + compute exact [prefix_mass, self_mass, sink_mass, attn_entropy]
  float loc_pref = 0.0f;
  float loc_self = 0.0f;
  float loc_ent = 0.0f;
  for (uint j = tid; j < n_vis; j += 256u) {
    float p = ag_probs[prob_base + ulong(j)] * inv_z;
    ag_probs[prob_base + ulong(j)] = p;
    int kpos = int(d.k_start + j);
    if (kpos < int(d.prefix_len)) loc_pref += p;
    if (kpos == qpos) loc_self += p;
    if (p > 0.0f) loc_ent -= p * log(max(p, 1e-30f));
  }
  loc_pref = simd_sum(loc_pref);
  loc_self = simd_sum(loc_self);
  loc_ent = simd_sum(loc_ent);
  if (lane == 0u) {
    sm_red[sg] = loc_pref;
    sm_self[sg] = loc_self;
    sm_ent[sg] = loc_ent;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float pm = 0.0f, sm = 0.0f, en = (sink_mass > 0.0f) ? (-sink_mass * log(max(sink_mass, 1e-30f))) : 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      pm += sm_red[s];
      sm += sm_self[s];
      en += sm_ent[s];
    }
    ag_stats[ulong(tgid) * 4ul + 0ul] = pm;
    ag_stats[ulong(tgid) * 4ul + 1ul] = sm;
    ag_stats[ulong(tgid) * 4ul + 2ul] = sink_mass;
    ag_stats[ulong(tgid) * 4ul + 3ul] = max(0.0f, en);
  }
  // Ensure tid==0 finishes reading sm_red[0..7] before Pass 1d reuses sm_red!
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 1d: EXACT literal top-p threshold tau over {sink} U J_{v,t} (U184 Sink Razor!)
  //   1) Explicit precedence: when top_p < 1.0f and sink_mass >= top_p, the sink alone
  //      reaches top_p -> 0 real-key edges (tau_bits = 0x3F800001u > 1.0f).
  //   2) Otherwise, exponent-normalized saturating 64-bit integer + fractional tail sum
  //      scaled by exact power-of-2 shift so target_scaled in [2^45, 2^46) is bit-exact
  //      and CANNOT overflow ulong for ANY key count or FP32 target in (0, 1)!
  uint tau_bits = 1u; // nextafter(0.0f, 1.0f): keeps all strictly positive keys when top_p >= 1.0f
  if (d.top_p < 1.0f) {
    if (sink_mass >= d.top_p) {
      tau_bits = 0x3F800001u; // > 1.0f -> 0 real-key edges!
    } else {
      const float target_p = d.top_p;
      const uint target_bits = as_type<uint>(target_p);
      int t_exp = 0;
      frexp(target_p, t_exp);
      const int shift = 46 - t_exp;
      const ulong target_u64 = ulong(mg_ag_ldexp_safe(target_p, shift));
      const ulong sat_cap = target_u64 + 1ul;
      const uint sink_bits = (sink_mass > 0.0f) ? as_type<uint>(sink_mass) : 0u;
      const float sink_sc = (sink_mass > 0.0f) ? mg_ag_ldexp_safe(sink_mass, shift) : 0.0f;
      const float sink_fl = floor(sink_sc);
      const ulong sink_u64 = (sink_fl >= float(sat_cap)) ? sat_cap : ulong(sink_fl);
      const float sink_frac = sink_sc - sink_fl;

      uint lo = 1u;
      uint hi = 0x3F800001u; // > 1.0f
      for (uint it = 0u; it < 31u; ++it) {
        if (lo + 1u >= hi) break;
        const uint mid = lo + ((hi - lo) >> 1u);
        ulong loc_sum = 0ul;
        float loc_frac = 0.0f;
        uint loc_any_ge = 0u;
        for (uint j = tid; j < n_vis; j += 256u) {
          float p = ag_probs[prob_base + ulong(j)];
          uint pb = (p > 0.0f) ? as_type<uint>(p) : 0u;
          if (pb >= mid) {
            if (pb >= target_bits) {
              loc_any_ge = 1u;
            } else {
              float ps = mg_ag_ldexp_safe(p, shift);
              float fl = floor(ps);
              ulong fl_u64 = (fl >= float(sat_cap)) ? sat_cap : ulong(fl);
              loc_sum = mg_ag_sat_add_u64(loc_sum, fl_u64, sat_cap);
              loc_frac += (ps - fl);
            }
          }
        }
        // Saturating SIMD reduction for ulong (2x uint32 shuffle) + frac + any_ge
        uint lo32 = uint(loc_sum);
        uint hi32 = uint(loc_sum >> 32u);
        for (uint off = 16u; off > 0u; off >>= 1u) {
          uint olo = simd_shuffle_down(lo32, off);
          uint ohi = simd_shuffle_down(hi32, off);
          ulong cur = (ulong(hi32) << 32u) | ulong(lo32);
          ulong oth = (ulong(ohi) << 32u) | ulong(olo);
          ulong tot = mg_ag_sat_add_u64(cur, oth, sat_cap);
          lo32 = uint(tot);
          hi32 = uint(tot >> 32u);
        }
        loc_frac = simd_sum(loc_frac);
        loc_any_ge = simd_or(loc_any_ge);
        if (lane == 0u) {
          sm_u64[sg] = (ulong(hi32) << 32u) | ulong(lo32);
          sm_red[sg] = loc_frac;
          sm_u32[sg] = loc_any_ge;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
          uint any_ge = 0u;
          ulong total = (sink_bits >= mid) ? sink_u64 : 0ul;
          float total_frac = (sink_bits >= mid) ? sink_frac : 0.0f;
          for (uint s = 0u; s < 8u; ++s) {
            total = mg_ag_sat_add_u64(total, sm_u64[s], sat_cap);
            total_frac += sm_red[s];
            any_ge |= sm_u32[s];
          }
          if (total_frac >= 1.0f) {
            float tf_fl = floor(total_frac);
            ulong tf_u64 = (tf_fl >= float(sat_cap)) ? sat_cap : ulong(tf_fl);
            total = mg_ag_sat_add_u64(total, tf_u64, sat_cap);
          }
          sm_bcast_u[0] = (any_ge != 0u || total >= target_u64) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm_bcast_u[0] != 0u) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      tau_bits = lo;
    }
  }

  // Count kept real-key edges (sink is dropped after prefix selection!)
  uint loc_cnt = 0u;
  for (uint j = tid; j < n_vis; j += 256u) {
    float p = ag_probs[prob_base + ulong(j)];
    if (p > 0.0f && as_type<uint>(p) >= tau_bits) {
      loc_cnt += 1u;
    }
  }
  loc_cnt = simd_sum(loc_cnt);
  if (lane == 0u) sm_u32[sg] = loc_cnt;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint total_cnt = 0u;
    for (uint s = 0u; s < 8u; ++s) total_cnt += sm_u32[s];
    ag_tau[tgid] = as_type<float>(tau_bits);
    ag_counts[tgid] = int(total_cnt);
  }
}

// ============================================================================
// MG_OP_PAGED_TOPP_AGCACHE (Pass 2):
//   1. Compacts literal top-p real-key edges into unclamped int32 CSR (ag_key_idx, ag_mass)
//   2. Decodes live compressed K & V pages via mg_decode_kv_block_to_smem and emits:
//      - cut_readouts[Q_len, H_q, 5, D] FP16 (native Apple Silicon half, ZERO CPU BF16!):
//          0: literal-top-p K readout over P keys (j < prefix_len)
//          1: literal-top-p g*V readout over P keys (j < prefix_len)
//          2: literal-top-p K readout over S keys (j >= prefix_len)
//          3: literal-top-p g*V readout over S keys (j >= prefix_len)
//          4: exact full-softmax g*(probs @ V) for exact verify_attn_g parity!
//      - aux_stats[Q_len, H_q, 4] F32:
//          [ov_prefix_norm, ov_prefix_signed, cut_mass_P, cut_mass_S]
//
// Dispatch: threadgroups = (Q_len * H_q, 1, 1), threadsPerThreadgroup = (256, 1, 1).
// ============================================================================
[[kernel]] void mg_paged_topp_agcache_pass2(
    const device float*  ag_probs     [[buffer(0)]],  // [Q_len, H_q, n_vis]
    const device float*  ag_tau       [[buffer(1)]],  // [Q_len, H_q]
    const device int*    ag_row_ptr   [[buffer(2)]],  // [Q_len * H_q] start offsets
    const device bfloat* gate_in      [[buffer(3)]],  // [Q_len, H_q, D] pre-sigmoid gate logits
    const device uchar*  k_pool       [[buffer(4)]],  // live visit K-half
    const device uchar*  v_pool       [[buffer(5)]],  // live visit V-half
    const device uchar*  page_codecs  [[buffer(6)]],
    const device long*   page_offs    [[buffer(7)]],
    const device int*    block_table  [[buffer(8)]],
    device int*          ag_key_idx   [[buffer(9)]],  // [e_cap]
    device float*        ag_mass      [[buffer(10)]], // [e_cap]
    device half*         cut_readouts [[buffer(11)]], // [Q_len, H_q, 5, D] FP16
    device float*        aux_stats    [[buffer(12)]], // [Q_len, H_q, 4]
    constant MgPagedToppAgcacheDesc& d [[buffer(13)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]) {
  const uint total_qh = d.Q_len * d.H_q;
  if (tgid >= total_qh) return;
  const uint qi = tgid / d.H_q;
  const uint hq = tgid % d.H_q;
  const uint gqa = max(1u, d.H_q / max(1u, d.H_kv));
  const uint hkv = hq / gqa;
  const uint D = d.D;
  const uint n_blks = D >> 6u;
  const bool compact_slots = (d.flags & 2u) != 0u;
  const bool ortho_cancelled = (d.flags & 4u) != 0u;
  const bool write_csr = (d.flags & 8u) != 0u;

  const ulong prob_base = ulong(tgid) * ulong(d.n_vis_stride);
  const uint tau_bits = as_type<uint>(ag_tau[tgid]);
  const int row_base_e = ag_row_ptr[tgid];

  threadgroup float sm_gate[128];
  threadgroup float sm_k_tile[4 * 128]; // 4 keys decoded at a time (sgs 0..3 -> K, sgs 4..7 -> V)
  threadgroup float sm_v_tile[4 * 128];
  threadgroup float sm_p_tile[4];
  threadgroup uint  sm_keep_tile[4];
  threadgroup int   sm_kpos_tile[4];
  threadgroup uint  sm_cursor;

  for (uint i = tid; i < D; i += 256u) {
    float g = float(gate_in[(ulong(qi) * ulong(d.H_q) + ulong(hq)) * ulong(D) + ulong(i)]);
    sm_gate[i] = 1.0f / (1.0f + exp(-g));
  }
  if (tid == 0u) sm_cursor = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Accumulate per-feature vectors across threads: each thread tid < D owns one dimension d_i = tid
  float acc_kp = 0.0f;
  float acc_vp = 0.0f;
  float acc_ks = 0.0f;
  float acc_vs = 0.0f;
  float acc_full_v = 0.0f;
  float acc_full_pref_v = 0.0f;
  float cut_mass_p = 0.0f;
  float cut_mass_s = 0.0f;

  const uint n_vis = d.n_vis;
  for (uint j0 = 0u; j0 < n_vis; j0 += 4u) {
    const uint cnt = min(4u, n_vis - j0);
    if (tid < cnt) {
      uint j = j0 + tid;
      float p = ag_probs[prob_base + ulong(j)];
      bool keep = (p > 0.0f && as_type<uint>(p) >= tau_bits);
      sm_p_tile[tid] = p;
      sm_keep_tile[tid] = keep ? 1u : 0u;
      sm_kpos_tile[tid] = int(d.k_start + j);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compact CSR edges in exact ascending key order (tid == 0 does 4 elements!)
    if (tid == 0u) {
      for (uint t = 0u; t < cnt; ++t) {
        if (sm_keep_tile[t] != 0u) {
          float p = sm_p_tile[t];
          int kpos = sm_kpos_tile[t];
          if (kpos < int(d.prefix_len)) cut_mass_p += p;
          else cut_mass_s += p;
          if (write_csr) {
            uint dst = uint(row_base_e) + sm_cursor;
            if (dst < d.e_cap) {
              ag_key_idx[dst] = kpos;
              ag_mass[dst] = p;
            }
            sm_cursor += 1u;
          }
        }
      }
    }

    // Decode K (simdgroups 0..3) and V (simdgroups 4..7) in parallel for any key with p > 0
    const uint slot_t = sg & 3u;
    const bool is_v_sg = (sg >= 4u);
    if (slot_t < cnt && sm_p_tile[slot_t] > 0.0f) {
      const int kpos = sm_kpos_tile[slot_t];
      const uint lp = uint(kpos) / d.page_size;
      const uint slot_in_p = uint(kpos) % d.page_size;
      const int pp = block_table[lp];
      const uint codec = uint(page_codecs[pp]);
      const ulong poff = ulong(page_offs[pp]);
      const uint stride_b = compact_slots
          ? mg_kv_codec_slot_bytes_dev(codec, D, d.bs46_n_hi_blocks, 0u, is_v_sg)
          : d.stride_slot_bytes;
      const ulong off = poff + (ulong(hkv) * ulong(d.page_size) + ulong(slot_in_p)) * ulong(stride_b);
      const device uchar* pool_ptr = is_v_sg ? (v_pool + off) : (k_pool + off);
      threadgroup float* dst_sm = is_v_sg ? (sm_v_tile + slot_t * D) : (sm_k_tile + slot_t * D);
      for (uint blk = 0u; blk < n_blks; ++blk) {
        mg_decode_kv_block_to_smem(
            pool_ptr, codec, D, blk,
            d.bs46_n_hi_blocks, 0u, is_v_sg, false, ortho_cancelled,
            nullptr, nullptr, nullptr, 1.0f,
            lane, dst_sm + blk * 64u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D) {
      for (uint t = 0u; t < cnt; ++t) {
        float p = sm_p_tile[t];
        if (p <= 0.0f) continue;
        float kv = sm_k_tile[t * D + tid];
        float vv = sm_v_tile[t * D + tid];
        int kpos = sm_kpos_tile[t];
        bool is_pref = (kpos < int(d.prefix_len));
        acc_full_v += p * vv;
        if (is_pref) acc_full_pref_v += p * vv;
        if (sm_keep_tile[t] != 0u) {
          if (is_pref) {
            acc_kp += p * kv;
            acc_vp += p * vv;
          } else {
            acc_ks += p * kv;
            acc_vs += p * vv;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write cut_readouts [Q_len, H_q, 5, D] FP16 and reduce exact ov_prefix_norm & ov_prefix_signed
  threadgroup float sm_n_pref[8];
  threadgroup float sm_n_full[8];
  threadgroup float sm_dot_pf[8];
  float my_np = 0.0f;
  float my_nf = 0.0f;
  float my_dpf = 0.0f;

  if (tid < D) {
    float g = sm_gate[tid];
    ulong out_base = ulong(tgid) * 5ul * ulong(D);
    cut_readouts[out_base + 0ul * ulong(D) + ulong(tid)] = half(clamp(acc_kp, -65504.0f, 65504.0f));
    cut_readouts[out_base + 1ul * ulong(D) + ulong(tid)] = half(clamp(acc_vp * g, -65504.0f, 65504.0f));
    cut_readouts[out_base + 2ul * ulong(D) + ulong(tid)] = half(clamp(acc_ks, -65504.0f, 65504.0f));
    cut_readouts[out_base + 3ul * ulong(D) + ulong(tid)] = half(clamp(acc_vs * g, -65504.0f, 65504.0f));
    cut_readouts[out_base + 4ul * ulong(D) + ulong(tid)] = half(clamp(acc_full_v * g, -65504.0f, 65504.0f));
    my_np = acc_full_pref_v * acc_full_pref_v;
    my_nf = acc_full_v * acc_full_v;
    my_dpf = acc_full_pref_v * acc_full_v;
  }
  my_np = simd_sum(my_np);
  my_nf = simd_sum(my_nf);
  my_dpf = simd_sum(my_dpf);
  if (lane == 0u) {
    sm_n_pref[sg] = my_np;
    sm_n_full[sg] = my_nf;
    sm_dot_pf[sg] = my_dpf;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float np = 0.0f, nf = 0.0f, dpf = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      np += sm_n_pref[s];
      nf += sm_n_full[s];
      dpf += sm_dot_pf[s];
    }
    float pref_norm = sqrt(max(np, 0.0f));
    float full_norm = max(sqrt(max(nf, 0.0f)), 1e-8f);
    aux_stats[ulong(tgid) * 4ul + 0ul] = pref_norm;
    aux_stats[ulong(tgid) * 4ul + 1ul] = dpf / full_norm;
    aux_stats[ulong(tgid) * 4ul + 2ul] = cut_mass_p;
    aux_stats[ulong(tgid) * 4ul + 3ul] = cut_mass_s;
  }
}

// ============================================================================
// MG_OP_GRAPH_SINKHORN_COMPARE (subop = 1): Exact CSR literal-top-p WL Hop
//   out[c, q, d] = alpha * cur_q[c, q, d] + (1 - alpha) * sum_{e in row(c, q), k in [k_lo, k_hi)} w_e * cur_k[c, k - k_lo, d]
//   Reads native F16 or F32 features without host casting; bounds-checks CSR edges.
// Dispatch: threadgroups = (C * N_q, 1, 1), threadsPerThreadgroup = (min(256, max(32, D)), 1, 1).
// ============================================================================
[[kernel]] void mg_graph_wl_prop(
    const device uchar* cur_q      [[buffer(0)]], // [C, N_q, D] F32 or F16
    const device uchar* cur_k      [[buffer(1)]], // [C, N_k, D] F32 or F16
    const device int*   row_ptr    [[buffer(2)]], // [C, N_q + 1]
    const device int*   key_idx    [[buffer(3)]], // [E]
    const device float* edge_mass  [[buffer(4)]], // [E]
    device float*       out_feat   [[buffer(5)]], // [C, N_q, D] F32
    constant MgGraphWlPropDesc& d  [[buffer(6)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint nt                        [[threads_per_threadgroup]]) {
  const uint total = d.C * d.N_q;
  if (tgid >= total) return;
  const uint c = tgid / d.N_q;
  const uint q = tgid % d.N_q;
  const ulong rp_base = ulong(c) * ulong(d.N_q + 1u);
  int e0 = row_ptr[rp_base + ulong(q)];
  int e1 = row_ptr[rp_base + ulong(q + 1u)];
  if (e0 < 0) e0 = 0;
  if (e1 < e0) e1 = e0;
  if (uint(e1) > d.edge_cap) e1 = int(d.edge_cap);
  const ulong q_off = (ulong(c) * ulong(d.N_q) + ulong(q)) * ulong(d.D);
  const ulong k_ch_off = ulong(c) * ulong(d.N_k) * ulong(d.D);
  const float beta = 1.0f - d.alpha;
  const uint dt_q = d.in_dtype & 3u;
  const uint dt_k = (d.in_dtype >= 4u) ? ((d.in_dtype >> 2u) & 3u) : dt_q;

  for (uint di = tid; di < d.D; di += nt) {
    float acc = d.alpha * mg_ag_load_typed(cur_q, q_off + ulong(di), dt_q);
    for (int e = e0; e < e1; ++e) {
      int kpos = key_idx[e];
      if (kpos >= int(d.k_lo) && kpos < int(d.k_hi)) {
        uint kl = uint(kpos - int(d.k_lo));
        if (kl < d.N_k) {
          acc += beta * edge_mass[e] * mg_ag_load_typed(cur_k, k_ch_off + ulong(kl) * ulong(d.D) + ulong(di), dt_k);
        }
      }
    }
    out_feat[q_off + ulong(di)] = acc;
  }
}

// ============================================================================
// MG_OP_GRAPH_SINKHORN_COMPARE (subop = 2): Exact FP32 Tensor Parity Reduction
//   Outputs [dot, norm_a_sq, norm_b_sq, max_abs] over N elements on Metal 4.
// Dispatch: threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1).
// ============================================================================
[[kernel]] void mg_tensor_parity_check(
    const device uchar* a_raw      [[buffer(0)]],
    const device uchar* b_raw      [[buffer(1)]],
    device float*       out_stats  [[buffer(2)]], // [4]: dot, norm_a_sq, norm_b_sq, max_abs
    constant MgTensorParityDesc& d [[buffer(3)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]) {
  float loc_dot = 0.0f;
  float loc_na = 0.0f;
  float loc_nb = 0.0f;
  float loc_ma = 0.0f;
  for (uint i = tid; i < d.N; i += 256u) {
    float av = mg_ag_load_typed(a_raw, ulong(i), d.a_dtype);
    float bv = mg_ag_load_typed(b_raw, ulong(i), d.b_dtype);
    loc_dot += av * bv;
    loc_na += av * av;
    loc_nb += bv * bv;
    loc_ma = max(loc_ma, fabs(av - bv));
  }
  loc_dot = simd_sum(loc_dot);
  loc_na = simd_sum(loc_na);
  loc_nb = simd_sum(loc_nb);
  loc_ma = simd_max(loc_ma);
  threadgroup float sm_dot[8];
  threadgroup float sm_na[8];
  threadgroup float sm_nb[8];
  threadgroup float sm_ma[8];
  if (lane == 0u) {
    sm_dot[sg] = loc_dot;
    sm_na[sg] = loc_na;
    sm_nb[sg] = loc_nb;
    sm_ma[sg] = loc_ma;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float td = 0.0f, tna = 0.0f, tnb = 0.0f, tma = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      td += sm_dot[s];
      tna += sm_na[s];
      tnb += sm_nb[s];
      tma = max(tma, sm_ma[s]);
    }
    out_stats[0] = td;
    out_stats[1] = tna;
    out_stats[2] = tnb;
    out_stats[3] = tma;
  }
}

// ============================================================================
// MG_OP_GRAPH_SINKHORN_COMPARE (subop = 0):
//   Exact coordinate-difference L2 cost (NO Gram cancellation!) + stabilized
//   log-domain Sinkhorn divergence on X U {0} across C channels in parallel!
//   Scratch layout per channel c (10 * stride_vec for race-free Newton-CG + ping-pong self-solves!):
//     C_ab[Ma*Mb], C_aa[Ma*Ma], C_bb[Mb*Mb],
//     log_a, log_b, f_ab, g_ab, f_aa_0, f_aa_1, f_bb_0, f_bb_1, extra0, extra1
//   Outputs:
//     div_out[C, 8]: [s_div_raw, ot_ab, mean_a, mean_b, max_marg_err, null_wit_a, null_wit_b, eps]
//     wit_a[C, N_a]: exact gauge-invariant debiased event witness on side A
//     wit_b[C, N_b]: exact gauge-invariant debiased event witness on side B
// Dispatch: threadgroups = (C, 1, 1), threadsPerThreadgroup = (128, 1, 1).
// ============================================================================
static inline void mg_sinkhorn_center_gauge(
    device const float* log_mu,
    device const float* log_nu,
    device float* f_vec,
    device float* g_vec,
    threadgroup float* sm_ctrl,
    uint M,
    uint N,
    uint tid,
    uint nt) {
  // Enforce mean(f) ~= mean(g) when drift exceeds 1.0 so (f + c, g - c) never drifts
  // to huge magnitudes without gratuitously re-rounding near-converged potentials.
  if (tid == 0u) {
    float sf = 0.0f;
    uint cf = 0u;
    for (uint i = 0u; i < M; ++i) {
      if (log_mu[i] > -1e20f) { sf += f_vec[i]; cf += 1u; }
    }
    float sg = 0.0f;
    uint cg = 0u;
    for (uint j = 0u; j < N; ++j) {
      if (log_nu[j] > -1e20f) { sg += g_vec[j]; cg += 1u; }
    }
    float mf = (cf > 0u) ? (sf / float(cf)) : 0.0f;
    float mg = (cg > 0u) ? (sg / float(cg)) : 0.0f;
    sm_ctrl[3] = 0.5f * (mf - mg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float shift = sm_ctrl[3];
  if (mg_ag_is_finite(shift) && fabs(shift) > 1.0f) {
    for (uint i = tid; i < M; i += nt) {
      if (log_mu[i] > -1e20f) f_vec[i] -= shift;
    }
    for (uint j = tid; j < N; j += nt) {
      if (log_nu[j] > -1e20f) g_vec[j] += shift;
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}

static inline void mg_sinkhorn_t_step(
    device const float* C_mat,
    device const float* log_mu,
    device const float* log_nu,
    device const float* g_in,
    device float* f_out,
    device float* g_out,
    threadgroup float* sm_ctrl,
    uint M,
    uint N,
    float eps,
    uint tid,
    uint nt) {
  const float inv_eps = 1.0f / eps;
  for (uint i = tid; i < M; i += nt) {
    if (log_mu[i] <= -1e20f) { f_out[i] = 0.0f; continue; }
    float mval = -INFINITY;
    for (uint j = 0u; j < N; ++j) {
      if (log_nu[j] <= -1e20f) continue;
      mval = max(mval, log_nu[j] + (g_in[j] - C_mat[ulong(i) * ulong(N) + ulong(j)]) * inv_eps);
    }
    float se = 0.0f;
    if (mg_ag_is_finite(mval)) {
      for (uint j = 0u; j < N; ++j) {
        if (log_nu[j] <= -1e20f) continue;
        se += exp(log_nu[j] + (g_in[j] - C_mat[ulong(i) * ulong(N) + ulong(j)]) * inv_eps - mval);
      }
      f_out[i] = -eps * (mval + log(max(se, 1e-30f)));
    } else {
      f_out[i] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint j = tid; j < N; j += nt) {
    if (log_nu[j] <= -1e20f) { g_out[j] = 0.0f; continue; }
    float mval = -INFINITY;
    for (uint i = 0u; i < M; ++i) {
      if (log_mu[i] <= -1e20f) continue;
      mval = max(mval, log_mu[i] + (f_out[i] - C_mat[ulong(i) * ulong(N) + ulong(j)]) * inv_eps);
    }
    float se = 0.0f;
    if (mg_ag_is_finite(mval)) {
      for (uint i = 0u; i < M; ++i) {
        if (log_mu[i] <= -1e20f) continue;
        se += exp(log_mu[i] + (f_out[i] - C_mat[ulong(i) * ulong(N) + ulong(j)]) * inv_eps - mval);
      }
      g_out[j] = -eps * (mval + log(max(se, 1e-30f)));
    } else {
      g_out[j] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  mg_sinkhorn_center_gauge(log_mu, log_nu, f_out, g_out, sm_ctrl, M, N, tid, nt);
}

static inline void mg_sinkhorn_f_star(
    device const float* C_mat,
    device const float* log_mu,
    device const float* log_nu,
    device const float* g_in,
    device float* f_out,
    uint M,
    uint N,
    float eps,
    uint tid,
    uint nt) {
  const float inv_eps = 1.0f / eps;
  for (uint i = tid; i < M; i += nt) {
    if (log_mu[i] <= -1e20f) { f_out[i] = 0.0f; continue; }
    float mval = -INFINITY;
    for (uint j = 0u; j < N; ++j) {
      if (log_nu[j] <= -1e20f) continue;
      mval = max(mval, log_nu[j] + (g_in[j] - C_mat[ulong(i) * ulong(N) + ulong(j)]) * inv_eps);
    }
    if (mg_ag_is_finite(mval)) {
      float se = 0.0f;
      for (uint j = 0u; j < N; ++j) {
        if (log_nu[j] <= -1e20f) continue;
        se += exp(log_nu[j] + (g_in[j] - C_mat[ulong(i) * ulong(N) + ulong(j)]) * inv_eps - mval);
      }
      f_out[i] = -eps * (mval + log(max(se, 1e-30f)));
    } else {
      f_out[i] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
}

static inline float mg_sinkhorn_dual_eval(
    device const float* log_mu,
    device const float* log_nu,
    device const float* f_in,
    device const float* g_in,
    threadgroup float* sm_sum,
    threadgroup float* sm_ctrl,
    uint M,
    uint N,
    uint tid,
    uint nt) {
  float loc = 0.0f;
  for (uint i = tid; i < M; i += nt) {
    float la = log_mu[i];
    if (la > -1e20f) loc += exp(la) * f_in[i];
  }
  for (uint j = tid; j < N; j += nt) {
    float lb = log_nu[j];
    if (lb > -1e20f) loc += exp(lb) * g_in[j];
  }
  sm_sum[tid] = loc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint k = 0u; k < nt; ++k) tot += sm_sum[k];
    sm_ctrl[2] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sm_ctrl[2];
}

// Globally monotone safeguarded Damped Newton-CG Sinkhorn solver on concave dual J(g).
// Uses Jacobi-preconditioned matrix-free CG on (-H(g) + damp*diag(nu)) with Armijo line search
// and exact Sinkhorn fallback/polish; jumps arbitrary multi-cluster C/eps cliffs in ~10-20 iters!
static inline void mg_sinkhorn_solve_log(
    device const float* C_mat,
    device const float* log_mu,
    device const float* log_nu,
    device float* f_vec,
    device float* g_vec,
    device float* col_buf,
    device float* x_cg,
    device float* r_cg,
    device float* p_cg,
    device float* Ap_cg,
    device float* u_cg,
    threadgroup float* sm_sum,
    threadgroup float* sm_err,
    threadgroup float* sm_ctrl,
    uint M,
    uint N,
    float eps,
    float max_c,
    uint n_iters,
    uint tid,
    uint nt) {
  const float inv_eps = 1.0f / eps;
  const float err_tol = min(1e-6f, 1e-6f / max(1.0f, max_c));
  const float max_step_mag = max(1e6f * eps, 2.0f * max(1.0f, max_c));
  for (uint i = tid; i < M; i += nt) f_vec[i] = 0.0f;
  for (uint j = tid; j < N; j += nt) g_vec[j] = 0.0f;
  threadgroup_barrier(mem_flags::mem_device);

  // 4 cheap exact Sinkhorn warm-up steps
  const uint n_warm = min(n_iters, 4u);
  for (uint w = 0u; w < n_warm; ++w) {
    mg_sinkhorn_t_step(C_mat, log_mu, log_nu, g_vec, f_vec, Ap_cg, sm_ctrl, M, N, eps, tid, nt);
    for (uint j = tid; j < N; j += nt) g_vec[j] = Ap_cg[j];
    threadgroup_barrier(mem_flags::mem_device);
  }

  float lam = 1e-4f;
  const uint max_outer = n_iters;
  const uint max_cg = min(N + 4u, 32u);
  bool converged_early = false;

  for (uint it = 0u; it < max_outer; ++it) {
    // 1. Exact f*(g), dual objective J_cur, column sums col_buf, and exact marginal error
    mg_sinkhorn_f_star(C_mat, log_mu, log_nu, g_vec, f_vec, M, N, eps, tid, nt);
    const float J_cur = mg_sinkhorn_dual_eval(log_mu, log_nu, f_vec, g_vec, sm_sum, sm_ctrl, M, N, tid, nt);

    float loc_max_err = 0.0f;
    float loc_l1_err = 0.0f;
    float loc_r0_n2 = 0.0f;
    for (uint j = tid; j < N; j += nt) {
      float lb = log_nu[j];
      if (lb <= -1e20f) { col_buf[j] = 0.0f; continue; }
      float cs = 0.0f;
      for (uint i = 0u; i < M; ++i) {
        float la = log_mu[i];
        if (la <= -1e20f) continue;
        float hc = 0.5f * C_mat[ulong(i) * ulong(N) + ulong(j)];
        float z = la + lb + ((f_vec[i] - hc) + (g_vec[j] - hc)) * inv_eps;
        cs += exp(min(z, 40.0f));
      }
      col_buf[j] = cs;
      float gr = exp(lb) - cs;
      float agr = fabs(gr);
      loc_max_err = max(loc_max_err, agr);
      loc_l1_err += agr;
      loc_r0_n2 += gr * gr;
    }
    sm_err[tid] = loc_l1_err;
    sm_sum[tid] = loc_r0_n2;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float l1 = 0.0f;
      float rn = 0.0f;
      for (uint k = 0u; k < nt; ++k) { l1 += sm_err[k]; rn += sm_sum[k]; }
      sm_ctrl[0] = l1;
      sm_ctrl[1] = rn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cur_l1 = sm_ctrl[0];
    const float r0_n2 = sm_ctrl[1];
    if (cur_l1 <= err_tol) {
      converged_early = true;
      break;
    }

    // 2. Jacobi-preconditioned matrix-free CG on (-H(g) + damp * diag(nu)) x = grad
    const float damp = max(1e-7f, lam) * inv_eps;
    float loc_rz = 0.0f;
    for (uint j = tid; j < N; j += nt) {
      float lb = log_nu[j];
      x_cg[j] = 0.0f;
      if (lb <= -1e20f) {
        r_cg[j] = 0.0f;
        p_cg[j] = 0.0f;
        continue;
      }
      float nu_j = exp(lb);
      float gr = nu_j - col_buf[j];
      float dm = max(col_buf[j] * inv_eps + damp * nu_j, 1e-12f);
      float zj = gr / dm;
      r_cg[j] = gr;
      p_cg[j] = zj;
      loc_rz += gr * zj;
    }
    sm_sum[tid] = loc_rz;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float s = 0.0f;
      for (uint k = 0u; k < nt; ++k) s += sm_sum[k];
      sm_ctrl[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rz = sm_ctrl[0];

    for (uint cg = 0u; cg < max_cg; ++cg) {
      if (!mg_ag_is_finite(rz) || rz <= 1e-34f) break;
      // u_i = sum_k (P_ik / mu_i) * p_k = sum_k exp(log_nu_k + (f_i + g_k - C_ik)/eps) * p_k
      for (uint i = tid; i < M; i += nt) {
        if (log_mu[i] <= -1e20f) { u_cg[i] = 0.0f; continue; }
        float ui = 0.0f;
        for (uint k = 0u; k < N; ++k) {
          float lk = log_nu[k];
          if (lk <= -1e20f) continue;
          float z = lk + (f_vec[i] + g_vec[k] - C_mat[ulong(i) * ulong(N) + ulong(k)]) * inv_eps;
          ui += exp(min(z, 40.0f)) * p_cg[k];
        }
        u_cg[i] = ui;
      }
      threadgroup_barrier(mem_flags::mem_device);

      // Ap_j = (col_j * p_j - sum_i P_ij * u_i) / eps + damp * nu_j * p_j
      float loc_pAp = 0.0f;
      for (uint j = tid; j < N; j += nt) {
        float lb = log_nu[j];
        if (lb <= -1e20f) { Ap_cg[j] = 0.0f; continue; }
        float nu_j = exp(lb);
        float ptu = 0.0f;
        for (uint i = 0u; i < M; ++i) {
          float la = log_mu[i];
          if (la <= -1e20f) continue;
          float z = la + lb + (f_vec[i] + g_vec[j] - C_mat[ulong(i) * ulong(N) + ulong(j)]) * inv_eps;
          ptu += exp(min(z, 40.0f)) * u_cg[i];
        }
        float ap = (col_buf[j] * p_cg[j] - ptu) * inv_eps + damp * nu_j * p_cg[j];
        Ap_cg[j] = ap;
        loc_pAp += p_cg[j] * ap;
      }
      sm_sum[tid] = loc_pAp;
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float s = 0.0f;
        for (uint k = 0u; k < nt; ++k) s += sm_sum[k];
        sm_ctrl[0] = s;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float pAp = sm_ctrl[0];
      if (!mg_ag_is_finite(pAp) || pAp <= 1e-34f) break;

      const float alpha = rz / pAp;
      float loc_rn2 = 0.0f;
      float loc_rz_new = 0.0f;
      for (uint j = tid; j < N; j += nt) {
        float lb = log_nu[j];
        if (lb <= -1e20f) continue;
        float nu_j = exp(lb);
        x_cg[j] += alpha * p_cg[j];
        float rj = r_cg[j] - alpha * Ap_cg[j];
        r_cg[j] = rj;
        loc_rn2 += rj * rj;
        float dm = max(col_buf[j] * inv_eps + damp * nu_j, 1e-12f);
        loc_rz_new += (rj * rj) / dm;
      }
      sm_err[tid] = loc_rn2;
      sm_sum[tid] = loc_rz_new;
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float sr = 0.0f;
        float sz = 0.0f;
        for (uint k = 0u; k < nt; ++k) { sr += sm_err[k]; sz += sm_sum[k]; }
        sm_ctrl[0] = sr;
        sm_ctrl[1] = sz;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float rn2 = sm_ctrl[0];
      const float rz_new = sm_ctrl[1];
      if (rn2 <= 1e-8f * r0_n2 || !mg_ag_is_finite(rz_new) || rz_new <= 1e-34f) break;

      const float beta = rz_new / rz;
      for (uint j = tid; j < N; j += nt) {
        float lb = log_nu[j];
        if (lb <= -1e20f) continue;
        float nu_j = exp(lb);
        float dm = max(col_buf[j] * inv_eps + damp * nu_j, 1e-12f);
        p_cg[j] = (r_cg[j] / dm) + beta * p_cg[j];
      }
      threadgroup_barrier(mem_flags::mem_device);
      rz = rz_new;
    }

    // 3. Safeguarded Armijo backtracking line search on exact concave dual J(g + step * x_cg)
    float loc_gx = 0.0f;
    float loc_mdx = 0.0f;
    for (uint j = tid; j < N; j += nt) {
      float lb = log_nu[j];
      if (lb <= -1e20f) continue;
      float gr = exp(lb) - col_buf[j];
      float xj = x_cg[j];
      loc_gx += gr * xj;
      loc_mdx = max(loc_mdx, fabs(xj));
    }
    sm_sum[tid] = loc_gx;
    sm_err[tid] = loc_mdx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float sg = 0.0f;
      float md = 0.0f;
      for (uint k = 0u; k < nt; ++k) { sg += sm_sum[k]; md = max(md, sm_err[k]); }
      sm_ctrl[0] = sg;
      sm_ctrl[1] = md;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_dot_x = sm_ctrl[0];
    const float max_dx = sm_ctrl[1];

    bool accepted = false;
    float accepted_step = 0.0f;
    const float j_noise = 2e-6f * max(1.0f, fabs(J_cur));
    if (mg_ag_is_finite(g_dot_x) && g_dot_x > 0.0f && mg_ag_is_finite(max_dx) && max_dx > 0.0f) {
      float step = (max_dx > max_step_mag) ? (max_step_mag / max_dx) : 1.0f;
      for (uint bt = 0u; bt < 16u; ++bt) {
        // Reuse Ap_cg as g_trial, u_cg as f_trial
        for (uint j = tid; j < N; j += nt) {
          Ap_cg[j] = (log_nu[j] > -1e20f) ? (g_vec[j] + step * x_cg[j]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device);
        mg_sinkhorn_f_star(C_mat, log_mu, log_nu, Ap_cg, u_cg, M, N, eps, tid, nt);
        const float J_tr = mg_sinkhorn_dual_eval(log_mu, log_nu, u_cg, Ap_cg, sm_sum, sm_ctrl, M, N, tid, nt);
        bool ok_step = mg_ag_is_finite(J_tr) && (J_tr >= J_cur + max(1e-4f * step * g_dot_x, j_noise));
        if (!ok_step && mg_ag_is_finite(J_tr) && J_tr >= J_cur - j_noise) {
          // Near the FP32 dual-objective ULP floor, require strict L1 marginal decrease
          // so FP32 summation noise in J_tr can never accept a step that degrades residuals!
          float loc_tr_l1 = 0.0f;
          for (uint j = tid; j < N; j += nt) {
            float lb = log_nu[j];
            if (lb <= -1e20f) continue;
            float cs = 0.0f;
            for (uint i = 0u; i < M; ++i) {
              float la = log_mu[i];
              if (la <= -1e20f) continue;
              float hc = 0.5f * C_mat[ulong(i) * ulong(N) + ulong(j)];
              float z = la + lb + ((u_cg[i] - hc) + (Ap_cg[j] - hc)) * inv_eps;
              cs += exp(min(z, 40.0f));
            }
            loc_tr_l1 += fabs(exp(lb) - cs);
          }
          sm_err[tid] = loc_tr_l1;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0u) {
            float tl = 0.0f;
            for (uint k = 0u; k < nt; ++k) tl += sm_err[k];
            sm_ctrl[0] = tl;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float l1_tr = sm_ctrl[0];
          if (mg_ag_is_finite(l1_tr) && l1_tr < cur_l1) {
            ok_step = true;
          }
        }
        if (ok_step) {
          for (uint i = tid; i < M; i += nt) f_vec[i] = u_cg[i];
          for (uint j = tid; j < N; j += nt) g_vec[j] = Ap_cg[j];
          threadgroup_barrier(mem_flags::mem_device);
          mg_sinkhorn_center_gauge(log_mu, log_nu, f_vec, g_vec, sm_ctrl, M, N, tid, nt);
          accepted = true;
          accepted_step = step;
          break;
        }
        step *= 0.5f;
      }
    }

    if (accepted) {
      lam = (accepted_step >= 0.5f) ? max(lam * 0.25f, 1e-7f) : min(lam * 2.0f, 1e2f);
    } else {
      // Exact Sinkhorn fallback step (always monotone even at FP32 dual-obj ulp floor!)
      mg_sinkhorn_t_step(C_mat, log_mu, log_nu, g_vec, f_vec, Ap_cg, sm_ctrl, M, N, eps, tid, nt);
      for (uint j = tid; j < N; j += nt) g_vec[j] = Ap_cg[j];
      threadgroup_barrier(mem_flags::mem_device);
      lam = min(lam * 10.0f, 1e2f);
    }
  }

  // Final 2 exact Sinkhorn polish steps when we did not already stop under err_tol
  if (!converged_early) {
    for (uint pol = 0u; pol < 2u; ++pol) {
      mg_sinkhorn_t_step(C_mat, log_mu, log_nu, g_vec, f_vec, Ap_cg, sm_ctrl, M, N, eps, tid, nt);
      for (uint j = tid; j < N; j += nt) g_vec[j] = Ap_cg[j];
      threadgroup_barrier(mem_flags::mem_device);
    }
  }
}

// Race-free ping-pong symmetric self-potential solve with epsilon-scaling warm-start & early stopping!
static inline device float* mg_sinkhorn_solve_sym(
    device const float* C_mat,
    device const float* log_mu,
    device float* buf0,
    device float* buf1,
    threadgroup float* sm_err,
    threadgroup float* sm_ctrl,
    uint M,
    float eps,
    float max_c,
    uint n_iters,
    uint tid,
    uint nt) {
  device float* cur = buf0;
  device float* nxt = buf1;
  for (uint i = tid; i < M; i += nt) {
    cur[i] = 0.0f;
    nxt[i] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_device);

  // Brief geometric epsilon-scaling warm-start for symmetric self-potential
  float e_cur = max(eps, max_c);
  uint stages = 0u;
  while (e_cur > eps * 1.05f && stages < 12u) {
    const float inv_e = 1.0f / e_cur;
    for (uint s = 0u; s < 6u; ++s) {
      for (uint i = tid; i < M; i += nt) {
        if (log_mu[i] <= -1e20f) { nxt[i] = 0.0f; continue; }
        float mval = -INFINITY;
        for (uint j = 0u; j < M; ++j) {
          if (log_mu[j] <= -1e20f) continue;
          mval = max(mval, log_mu[j] + (cur[j] - C_mat[ulong(i) * ulong(M) + ulong(j)]) * inv_e);
        }
        float se = 0.0f;
        if (mg_ag_is_finite(mval)) {
          for (uint j = 0u; j < M; ++j) {
            if (log_mu[j] <= -1e20f) continue;
            se += exp(log_mu[j] + (cur[j] - C_mat[ulong(i) * ulong(M) + ulong(j)]) * inv_e - mval);
          }
          float upd = -e_cur * (mval + log(max(se, 1e-30f)));
          nxt[i] = 0.5f * (cur[i] + upd);
        } else {
          nxt[i] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_device);
      device float* tmp = cur;
      cur = nxt;
      nxt = tmp;
    }
    e_cur = max(eps, e_cur * 0.5f);
    stages += 1u;
  }

  const float inv_eps = 1.0f / eps;
  if (tid == 0u) sm_ctrl[2] = 0.0f;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  for (uint it = 0u; it < n_iters; ++it) {
    float loc_delta = 0.0f;
    for (uint i = tid; i < M; i += nt) {
      if (log_mu[i] <= -1e20f) {
        nxt[i] = 0.0f;
        continue;
      }
      float mval = -INFINITY;
      for (uint j = 0u; j < M; ++j) {
        if (log_mu[j] <= -1e20f) continue;
        float z = log_mu[j] + (cur[j] - C_mat[ulong(i) * ulong(M) + ulong(j)]) * inv_eps;
        mval = max(mval, z);
      }
      float se = 0.0f;
      if (mg_ag_is_finite(mval)) {
        for (uint j = 0u; j < M; ++j) {
          if (log_mu[j] <= -1e20f) continue;
          float z = log_mu[j] + (cur[j] - C_mat[ulong(i) * ulong(M) + ulong(j)]) * inv_eps;
          se += exp(z - mval);
        }
        float upd = -eps * (mval + log(max(se, 1e-30f)));
        float nv = 0.5f * (cur[i] + upd);
        loc_delta = max(loc_delta, fabs(nv - cur[i]));
        nxt[i] = nv;
      } else {
        nxt[i] = 0.0f;
      }
    }
    sm_err[tid] = loc_delta;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    device float* tmp = cur;
    cur = nxt;
    nxt = tmp;
    if (tid == 0u) {
      float max_d = 0.0f;
      for (uint k = 0u; k < nt; ++k) max_d = max(max_d, sm_err[k]);
      const float sym_tol = min(1e-7f * eps, 1e-7f * eps / max(1.0f, max_c));
      sm_ctrl[2] = (it >= 2u && max_d <= sym_tol) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm_ctrl[2] > 0.5f) break;
  }
  return cur;
}

static inline float mg_ag_half_nofold(float v) {
  // Exact 0.5*v via IEEE-754 exponent decrement: immune to -ffast-math factoring
  // `0.5*a - 0.5*b` into `0.5*(a - b)` which overflows FLT_MAX for -2^127 vs +2^127!
  uint u = as_type<uint>(v);
  uint e = (u >> 23u) & 0xFFu;
  return (e > 1u && e < 0xFFu) ? as_type<float>(u - 0x00800000u) : (0.5f * v);
}

static inline float mg_ag_l2_diff(
    const device uchar* a_raw, ulong oa, uint dt_a,
    const device uchar* b_raw, ulong ob, uint dt_b,
    uint D, int out_shift) {
  int max_e = -1000;
  bool has_nz = false;
  for (uint k = 0u; k < D; ++k) {
    float va = mg_ag_load_typed(a_raw, oa + ulong(k), dt_a);
    float vb = mg_ag_load_typed(b_raw, ob + ulong(k), dt_b);
    float dv;
    int ds = 0;
    if (max(fabs(va), fabs(vb)) > 1e30f) {
      dv = mg_ag_half_nofold(va) - mg_ag_half_nofold(vb);
      ds = 1;
    } else {
      dv = va - vb;
    }
    if (!mg_ag_is_finite(dv)) return dv;
    float ad = fabs(dv);
    if (ad > 0.0f) {
      int ek = 0;
      (void)frexp(ad, ek);
      int eff_e = ek + ds;
      if (!has_nz || eff_e > max_e) max_e = eff_e;
      has_nz = true;
    }
  }
  if (!has_nz) return 0.0f;
  float ss = 0.0f;
  for (uint k = 0u; k < D; ++k) {
    float va = mg_ag_load_typed(a_raw, oa + ulong(k), dt_a);
    float vb = mg_ag_load_typed(b_raw, ob + ulong(k), dt_b);
    float dv;
    int ds = 0;
    if (max(fabs(va), fabs(vb)) > 1e30f) {
      dv = mg_ag_half_nofold(va) - mg_ag_half_nofold(vb);
      ds = 1;
    } else {
      dv = va - vb;
    }
    float s = mg_ag_ldexp_safe(dv, ds - max_e);
    ss += s * s;
  }
  return mg_ag_ldexp_safe(sqrt(ss), max_e + out_shift);
}

static inline float mg_ag_l2_norm(const device uchar* raw, ulong off, uint dt, uint D, int out_shift) {
  float max_a = 0.0f;
  for (uint k = 0u; k < D; ++k) {
    float v = mg_ag_load_typed(raw, off + ulong(k), dt);
    max_a = max(max_a, fabs(v));
  }
  if (max_a == 0.0f) return 0.0f;
  if (!mg_ag_is_finite(max_a)) return max_a;
  int em = 0;
  (void)frexp(max_a, em);
  float ss = 0.0f;
  for (uint k = 0u; k < D; ++k) {
    float v = mg_ag_load_typed(raw, off + ulong(k), dt);
    float s = mg_ag_ldexp_safe(v, -em);
    ss += s * s;
  }
  return mg_ag_ldexp_safe(sqrt(ss), em + out_shift);
}

[[kernel]] void mg_graph_sinkhorn_compare(
    const device uchar* feat_a    [[buffer(0)]], // [C, N_a, D]
    const device float* mass_a    [[buffer(1)]], // [C, N_a]
    const device uchar* feat_b    [[buffer(2)]], // [C, N_b, D]
    const device float* mass_b    [[buffer(3)]], // [C, N_b]
    device float*       scratch   [[buffer(4)]], // per-channel workspace
    device float*       div_out   [[buffer(5)]], // [C, 8]
    device float*       wit_a     [[buffer(6)]], // [C, N_a]
    device float*       wit_b     [[buffer(7)]], // [C, N_b]
    constant MgGraphSinkhornDesc& d [[buffer(8)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint nt                       [[threads_per_threadgroup]]) {
  const uint c = tgid;
  if (c >= d.C) return;
  const uint Na = d.N_a;
  const uint Nb = d.N_b;
  const uint Ma = Na + 1u;
  const uint Mb = Nb + 1u;
  const uint D = d.D;

  const ulong ch_stride = ulong(d.stride_c_ab) + ulong(d.stride_c_aa) + ulong(d.stride_c_bb) + 10ul * ulong(d.stride_vec);
  device float* base = scratch + ulong(c) * ch_stride;
  device float* C_ab = base;
  device float* C_aa = C_ab + ulong(d.stride_c_ab);
  device float* C_bb = C_aa + ulong(d.stride_c_aa);
  device float* log_a  = C_bb + ulong(d.stride_c_bb);
  device float* log_b  = log_a  + ulong(d.stride_vec);
  device float* f_ab   = log_b  + ulong(d.stride_vec);
  device float* g_ab   = f_ab   + ulong(d.stride_vec);
  device float* f_aa_0 = g_ab   + ulong(d.stride_vec);
  device float* f_aa_1 = f_aa_0 + ulong(d.stride_vec);
  device float* f_bb_0 = f_aa_1 + ulong(d.stride_vec);
  device float* f_bb_1 = f_bb_0 + ulong(d.stride_vec);
  device float* extra0 = f_bb_1 + ulong(d.stride_vec);
  device float* extra1 = extra0 + ulong(d.stride_vec);

  threadgroup float sm_mean_a;
  threadgroup float sm_mean_b;
  threadgroup float sm_eps;
  threadgroup float sm_max_c;
  threadgroup int   sm_c_exp;
  threadgroup int   sm_c_exp_extra;
  threadgroup float sm_null_wa;
  threadgroup float sm_null_wb;
  threadgroup float sm_sum[128];
  threadgroup float sm_l1[128];
  threadgroup float sm_l1_self[128];
  threadgroup uint  sm_cnt[128];
  threadgroup int   sm_span_e[128];
  threadgroup float sm_err[128];
  threadgroup float sm_ctrl[4];

  // 1. Build exact probability measures on X U {0} using fast-math-safe (simd_shuffle-guarded)
  //    Kahan deficit summation + exact active-support log-sum-exp renormalization so:
  //      - all-1.0 masses yield EXACTLY 0.0f null mass (zero spurious null atom!)
  //      - sum_i exp(log_a[i]) == sum_j exp(log_b[j]) == 1.0f to 1 ULP for arbitrary fractional lengths!
  //      - positive subnormals (< FLT_MIN) cannot trigger fast-math log(subnormal) = -inf.
  const uint dt_a = d.in_dtype & 3u;
  const uint dt_b = (d.in_dtype >= 4u) ? ((d.in_dtype >> 2u) & 3u) : dt_a;
  if (tid < 32u) {
    float sa = 0.0f, sa_c = 0.0f;
    float def_a = 0.0f, def_a_c = 0.0f;
    const float inv_na = 1.0f / float(max(1u, Na));
    for (uint i = 0u; i < Na; ++i) {
      float m = clamp(mass_a[ulong(c) * ulong(Na) + ulong(i)], 0.0f, 1.0f);
      float w = m * inv_na;
      float y = w - sa_c;
      float t = simd_shuffle(sa + y, 0u);
      sa_c = simd_shuffle(t - sa, 0u) - y;
      sa = t;
      float dw = (1.0f - m) * inv_na;
      float dy = dw - def_a_c;
      float dt = simd_shuffle(def_a + dy, 0u);
      def_a_c = simd_shuffle(dt - def_a, 0u) - dy;
      def_a = dt;
      if (tid == 0u) log_a[i] = (w >= 1.17549435e-38f) ? log(w) : -1e30f;
    }
    float null_a = max(0.0f, def_a);
    if (tid == 0u) {
      log_a[Na] = (null_a >= 1.17549435e-38f) ? log(null_a) : -1e30f;
      sm_mean_a = sa;
    }

    float sb = 0.0f, sb_c = 0.0f;
    float def_b = 0.0f, def_b_c = 0.0f;
    const float inv_nb = 1.0f / float(max(1u, Nb));
    for (uint j = 0u; j < Nb; ++j) {
      float m = clamp(mass_b[ulong(c) * ulong(Nb) + ulong(j)], 0.0f, 1.0f);
      float w = m * inv_nb;
      float y = w - sb_c;
      float t = simd_shuffle(sb + y, 0u);
      sb_c = simd_shuffle(t - sb, 0u) - y;
      sb = t;
      float dw = (1.0f - m) * inv_nb;
      float dy = dw - def_b_c;
      float dt = simd_shuffle(def_b + dy, 0u);
      def_b_c = simd_shuffle(dt - def_b, 0u) - dy;
      def_b = dt;
      if (tid == 0u) log_b[j] = (w >= 1.17549435e-38f) ? log(w) : -1e30f;
    }
    float null_b = max(0.0f, def_b);
    if (tid == 0u) {
      log_b[Nb] = (null_b >= 1.17549435e-38f) ? log(null_b) : -1e30f;
      sm_mean_b = sb;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Parallel active-support renormalization so sum(exp(log_a)) == sum(exp(log_b)) == 1.0f to 1 ULP
  // without ever activating zero-mass atoms (-1e30f stays -1e30f)!
  {
    float la_s = 0.0f;
    for (uint i = tid; i < Ma; i += nt) {
      if (log_a[i] > -1e20f) la_s += exp(log_a[i]);
    }
    float lb_s = 0.0f;
    for (uint j = tid; j < Mb; j += nt) {
      if (log_b[j] > -1e20f) lb_s += exp(log_b[j]);
    }
    sm_sum[tid] = la_s;
    sm_l1[tid] = lb_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float ta = 0.0f, tb = 0.0f;
      for (uint k = 0u; k < nt; ++k) { ta += sm_sum[k]; tb += sm_l1[k]; }
      sm_ctrl[0] = (ta > 0.0f) ? log(ta) : 0.0f;
      sm_ctrl[1] = (tb > 0.0f) ? log(tb) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float lza = sm_ctrl[0];
    const float lzb = sm_ctrl[1];
    if (mg_ag_is_finite(lza) && fabs(lza) > 0.0f) {
      for (uint i = tid; i < Ma; i += nt) {
        if (log_a[i] > -1e20f) log_a[i] -= lza;
      }
    }
    if (mg_ag_is_finite(lzb) && fabs(lzb) > 0.0f) {
      for (uint j = tid; j < Mb; j += nt) {
        if (log_b[j] > -1e20f) log_b[j] -= lzb;
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  // Fast path ONLY when BOTH traces have strictly zero active mass (100% null atom)
  if (sm_mean_a == 0.0f && sm_mean_b == 0.0f) {
    for (uint i = tid; i < Na; i += nt) wit_a[ulong(c) * ulong(Na) + ulong(i)] = 0.0f;
    for (uint j = tid; j < Nb; j += nt) wit_b[ulong(c) * ulong(Nb) + ulong(j)] = 0.0f;
    if (tid == 0u) {
      ulong db = ulong(c) * 8ul;
      for (uint k = 0u; k < 8u; ++k) div_out[db + ulong(k)] = 0.0f;
      div_out[db + 7ul] = d.min_eps;
    }
    return;
  }

  const ulong fa_ch = ulong(c) * ulong(Na) * ulong(D);
  const ulong fb_ch = ulong(c) * ulong(Nb) * ulong(D);

  // 2a. Exact O((Na+Nb)*D) per-coordinate span scan across active atoms (including null {0} ONLY when
  //     active): picks c_exp_in from the actual coordinate SPAN (mx - mn), NEVER from a large common
  //     offset that cancels! So A=(2^127, 0) vs B=(2^127, 1) gets c_exp_in=0 (exact dist=1.0), while
  //     A=(-2^127, 0) vs B=(+2^127, 0) gets c_exp_in=129 (zero overflow, exact scaled distances).
  {
    const bool has_null = (log_a[Na] > -1e20f) || (log_b[Nb] > -1e20f);
    int loc_max_span_e = -1000;
    for (uint k = tid; k < D; k += nt) {
      bool init = has_null;
      float mn = 0.0f;
      float mx = 0.0f;
      for (uint i = 0u; i < Na; ++i) {
        if (log_a[i] <= -1e20f) continue;
        float v = mg_ag_load_typed(feat_a, fa_ch + ulong(i) * ulong(D) + ulong(k), dt_a);
        if (!mg_ag_is_finite(v)) continue;
        if (!init) { mn = v; mx = v; init = true; }
        else { mn = min(mn, v); mx = max(mx, v); }
      }
      for (uint j = 0u; j < Nb; ++j) {
        if (log_b[j] <= -1e20f) continue;
        float v = mg_ag_load_typed(feat_b, fb_ch + ulong(j) * ulong(D) + ulong(k), dt_b);
        if (!mg_ag_is_finite(v)) continue;
        if (!init) { mn = v; mx = v; init = true; }
        else { mn = min(mn, v); mx = max(mx, v); }
      }
      if (init) {
        float sp;
        int sp_shift = 0;
        if (max(fabs(mn), fabs(mx)) > 1e30f) {
          sp = mg_ag_half_nofold(mx) - mg_ag_half_nofold(mn);
          sp_shift = 1;
        } else {
          sp = mx - mn;
        }
        if (sp > 0.0f && mg_ag_is_finite(sp)) {
          int ek = 0;
          (void)frexp(sp, ek);
          loc_max_span_e = max(loc_max_span_e, ek + sp_shift);
        }
      }
    }
    sm_span_e[tid] = loc_max_span_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      int max_se = -1000;
      for (uint k = 0u; k < nt; ++k) max_se = max(max_se, sm_span_e[k]);
      sm_c_exp = (max_se > 34) ? max_se : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int c_exp_in = sm_c_exp;
  const int out_shift = -c_exp_in;

  // 2b. Exact scaled coordinate-difference L2 costs (ZERO Gram cancellation, ZERO squaring overflow,
  //     ZERO FTZ erasure on shared huge offsets, and overflow-proof Welford running mean!)
  float loc_c_mean = 0.0f;
  float loc_c_max = 0.0f;
  uint  loc_c_cnt = 0u;

  for (uint idx = tid; idx < Ma * Mb; idx += nt) {
    uint i = idx / Mb;
    uint j = idx % Mb;
    if (log_a[i] <= -1e20f || log_b[j] <= -1e20f) {
      C_ab[idx] = 0.0f;
      continue;
    }
    float dist = 0.0f;
    if (i < Na && j < Nb) {
      dist = mg_ag_l2_diff(feat_a, fa_ch + ulong(i) * ulong(D), dt_a,
                           feat_b, fb_ch + ulong(j) * ulong(D), dt_b, D, out_shift);
    } else if (i < Na && j == Nb) {
      dist = mg_ag_l2_norm(feat_a, fa_ch + ulong(i) * ulong(D), dt_a, D, out_shift);
    } else if (i == Na && j < Nb) {
      dist = mg_ag_l2_norm(feat_b, fb_ch + ulong(j) * ulong(D), dt_b, D, out_shift);
    }
    C_ab[idx] = dist;
    if (dist > 0.0f) {
      loc_c_cnt += 1u;
      loc_c_mean += (dist - loc_c_mean) / float(loc_c_cnt);
      loc_c_max = max(loc_c_max, dist);
    }
  }

  for (uint idx = tid; idx < Ma * Ma; idx += nt) {
    uint i = idx / Ma;
    uint j = idx % Ma;
    if (i == j || log_a[i] <= -1e20f || log_a[j] <= -1e20f) {
      C_aa[idx] = 0.0f;
      continue;
    }
    float dist = 0.0f;
    if (i < Na && j < Na) {
      dist = mg_ag_l2_diff(feat_a, fa_ch + ulong(i) * ulong(D), dt_a,
                           feat_a, fa_ch + ulong(j) * ulong(D), dt_a, D, out_shift);
    } else {
      uint act = (i < Na) ? i : j;
      dist = mg_ag_l2_norm(feat_a, fa_ch + ulong(act) * ulong(D), dt_a, D, out_shift);
    }
    C_aa[idx] = dist;
    loc_c_max = max(loc_c_max, dist);
  }

  for (uint idx = tid; idx < Mb * Mb; idx += nt) {
    uint i = idx / Mb;
    uint j = idx % Mb;
    if (i == j || log_b[i] <= -1e20f || log_b[j] <= -1e20f) {
      C_bb[idx] = 0.0f;
      continue;
    }
    float dist = 0.0f;
    if (i < Nb && j < Nb) {
      dist = mg_ag_l2_diff(feat_b, fb_ch + ulong(i) * ulong(D), dt_b,
                           feat_b, fb_ch + ulong(j) * ulong(D), dt_b, D, out_shift);
    } else {
      uint act = (i < Nb) ? i : j;
      dist = mg_ag_l2_norm(feat_b, fb_ch + ulong(act) * ulong(D), dt_b, D, out_shift);
    }
    C_bb[idx] = dist;
    loc_c_max = max(loc_c_max, dist);
  }

  // Symmetric scale-invariant regularization eps + max_c across (a,b) via fast-math-safe
  // count-weighted Welford merge (warp-0 simd_shuffle barrier prevents LLVM fmul/fdiv reassociation
  // into ((sm_sum[k] - mean_c) * float(ck)) / float(tc) which overflows FLT_MAX for large dist & ck>=5!)
  sm_sum[tid] = loc_c_mean;
  sm_cnt[tid] = loc_c_cnt;
  sm_err[tid] = loc_c_max;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid < 32u) {
    float mean_c = 0.0f;
    float mc = 0.0f;
    uint tc = 0u;
    for (uint k = 0u; k < nt; ++k) {
      uint ck = sm_cnt[k];
      if (ck > 0u) {
        tc += ck;
        float w = simd_shuffle(float(ck) / float(tc), 0u);
        float diff = simd_shuffle(sm_sum[k] - mean_c, 0u);
        mean_c += diff * w;
      }
      mc = max(mc, sm_err[k]);
    }
    if (tid == 0u) {
      if (tc == 0u) mean_c = 1.0f;
      float raw_mc = max(mc, mean_c);
      float raw_eps = d.eps_scale * mean_c;
      int c_exp_extra = 0;
      if (raw_mc > 1e10f || !mg_ag_is_finite(raw_eps)) {
        if (mg_ag_is_finite(raw_mc) && raw_mc > 1e10f) {
          (void)frexp(raw_mc, c_exp_extra);
        } else if (!mg_ag_is_finite(raw_eps) && mg_ag_is_finite(d.eps_scale)) {
          (void)frexp(d.eps_scale, c_exp_extra);
        }
      }
      const int total_c_exp = c_exp_in + c_exp_extra;
      sm_c_exp = total_c_exp;
      sm_c_exp_extra = c_exp_extra;
      if (total_c_exp != 0) {
        float mean_n = (c_exp_extra != 0) ? mg_ag_ldexp_safe(mean_c, -c_exp_extra) : mean_c;
        float mc_n = (c_exp_extra != 0) ? mg_ag_ldexp_safe(raw_mc, -c_exp_extra) : raw_mc;
        float min_e_n = mg_ag_ldexp_safe(d.min_eps, -total_c_exp);
        // FTZ-proof floor at FLT_MIN (1.17549435e-38f) so inv_eps = 1/eps NEVER becomes +INF!
        sm_eps = max(1.17549435e-38f, max(min_e_n, d.eps_scale * mean_n));
        sm_max_c = max(mc_n, mean_n);
      } else {
        sm_eps = max(1.17549435e-38f, max(d.min_eps, raw_eps));
        sm_max_c = raw_mc;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int c_exp = sm_c_exp;
  const int c_exp_extra = sm_c_exp_extra;
  if (c_exp_extra != 0) {
    // Exact power-of-two extra cost normalization when eps_scale * mean_c overflows after pre-scaling!
    for (uint idx = tid; idx < Ma * Mb; idx += nt) C_ab[idx] = mg_ag_ldexp_safe(C_ab[idx], -c_exp_extra);
    for (uint idx = tid; idx < Ma * Ma; idx += nt) C_aa[idx] = mg_ag_ldexp_safe(C_aa[idx], -c_exp_extra);
    for (uint idx = tid; idx < Mb * Mb; idx += nt) C_bb[idx] = mg_ag_ldexp_safe(C_bb[idx], -c_exp_extra);
    threadgroup_barrier(mem_flags::mem_device);
  }
  const float eps = sm_eps;
  const float max_c = sm_max_c;
  const float inv_eps = 1.0f / eps;

  // 3. Solve Sinkhorn potentials cleanly: safeguarded Damped Newton-CG for (a,b)
  //    (reusing f_aa_0..extra1 as dedicated non-aliasing scratch!) + race-free ping-pong (a,a) & (b,b)
  mg_sinkhorn_solve_log(
      C_ab, log_a, log_b, f_ab, g_ab,
      f_aa_0, f_aa_1, f_bb_0, f_bb_1, extra0, extra1,
      sm_sum, sm_err, sm_ctrl, Ma, Mb, eps, max_c, d.n_iters, tid, nt);
  device float* f_aa = mg_sinkhorn_solve_sym(C_aa, log_a, f_aa_0, f_aa_1, sm_err, sm_ctrl, Ma, eps, max_c, d.n_iters, tid, nt);
  device float* f_bb = mg_sinkhorn_solve_sym(C_bb, log_b, f_bb_0, f_bb_1, sm_err, sm_ctrl, Mb, eps, max_c, d.n_iters, tid, nt);

  // 4. Exact gauge-invariant event witnesses + exact marginal & cost-sensitive error across (a,b), (a,a), (b,b)!
  //    For each i in [0, Ma):
  //      wit_a[i] = 0.5 * sum_j P_ab[i,j]*(f_ab[i]+g_ab[j]) - 0.5 * sum_k P_aa[i,k]*(f_aa[i]+f_aa[k])
  //    div_out[0] = sum_{i<Ma} wit_a[i] + sum_{j<Mb} wit_b[j] (exact additive decomposition!),
  //    and div_out[4] reports max(max_marg_err, cost_gap / max(1, |s_div|)) so huge-cost cliffs
  //    can NEVER falsely certify convergence on an unconverged marginal residual!
  float loc_max_err = 0.0f;
  float loc_l1_ab = 0.0f;
  float loc_l1_self = 0.0f;
  float loc_wit_sum = 0.0f;
  for (uint i = tid; i < Ma; i += nt) {
    float la = log_a[i];
    if (la <= -1e20f) {
      if (i < Na) wit_a[ulong(c) * ulong(Na) + ulong(i)] = 0.0f;
      else sm_null_wa = 0.0f;
      continue;
    }
    float wa = exp(la);
    float row_ab = 0.0f;
    float ot_ab_i = 0.0f;
    for (uint j = 0u; j < Mb; ++j) {
      float lb = log_b[j];
      if (lb <= -1e20f) continue;
      float fg = f_ab[i] + g_ab[j];
      float hc = 0.5f * C_ab[ulong(i) * ulong(Mb) + ulong(j)];
      float pij = exp(la + lb + ((f_ab[i] - hc) + (g_ab[j] - hc)) * inv_eps);
      row_ab += pij;
      ot_ab_i += pij * fg;
    }
    float row_aa = 0.0f;
    float ot_aa_i = 0.0f;
    for (uint k = 0u; k < Ma; ++k) {
      float lk = log_a[k];
      if (lk <= -1e20f) continue;
      float ff = f_aa[i] + f_aa[k];
      float pik = exp(la + lk + (ff - C_aa[ulong(i) * ulong(Ma) + ulong(k)]) * inv_eps);
      row_aa += pik;
      ot_aa_i += pik * ff;
    }
    float ea_ab = fabs(row_ab - wa);
    float ea_aa = fabs(row_aa - wa);
    loc_max_err = max(loc_max_err, max(ea_ab, ea_aa));
    loc_l1_ab += ea_ab;
    loc_l1_self += ea_aa;
    float wi = 0.5f * (ot_ab_i - ot_aa_i);
    loc_wit_sum += wi;
    float wi_out = (c_exp != 0) ? mg_ag_ldexp_safe(wi, c_exp) : wi;
    if (i < Na) wit_a[ulong(c) * ulong(Na) + ulong(i)] = wi_out;
    else sm_null_wa = wi_out;
  }

  for (uint j = tid; j < Mb; j += nt) {
    float lb = log_b[j];
    if (lb <= -1e20f) {
      if (j < Nb) wit_b[ulong(c) * ulong(Nb) + ulong(j)] = 0.0f;
      else sm_null_wb = 0.0f;
      continue;
    }
    float wb = exp(lb);
    float col_ab = 0.0f;
    float ot_ab_j = 0.0f;
    for (uint i = 0u; i < Ma; ++i) {
      float la = log_a[i];
      if (la <= -1e20f) continue;
      float fg = f_ab[i] + g_ab[j];
      float hc = 0.5f * C_ab[ulong(i) * ulong(Mb) + ulong(j)];
      float pij = exp(la + lb + ((f_ab[i] - hc) + (g_ab[j] - hc)) * inv_eps);
      col_ab += pij;
      ot_ab_j += pij * fg;
    }
    float col_bb = 0.0f;
    float ot_bb_j = 0.0f;
    for (uint k = 0u; k < Mb; ++k) {
      float lk = log_b[k];
      if (lk <= -1e20f) continue;
      float ff = f_bb[j] + f_bb[k];
      float pjk = exp(lb + lk + (ff - C_bb[ulong(j) * ulong(Mb) + ulong(k)]) * inv_eps);
      col_bb += pjk;
      ot_bb_j += pjk * ff;
    }
    float eb_ab = fabs(col_ab - wb);
    float eb_bb = fabs(col_bb - wb);
    loc_max_err = max(loc_max_err, max(eb_ab, eb_bb));
    loc_l1_ab += eb_ab;
    loc_l1_self += eb_bb;
    float wj = 0.5f * (ot_ab_j - ot_bb_j);
    loc_wit_sum += wj;
    float wj_out = (c_exp != 0) ? mg_ag_ldexp_safe(wj, c_exp) : wj;
    if (j < Nb) wit_b[ulong(c) * ulong(Nb) + ulong(j)] = wj_out;
    else sm_null_wb = wj_out;
  }

  sm_err[tid] = loc_max_err;
  sm_l1[tid] = loc_l1_ab;
  sm_l1_self[tid] = loc_l1_self;
  sm_sum[tid] = loc_wit_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float max_err = 0.0f;
    float tot_l1_ab = 0.0f;
    float tot_l1_self = 0.0f;
    float s_div_plan = 0.0f;
    for (uint k = 0u; k < nt; ++k) {
      max_err = max(max_err, sm_err[k]);
      tot_l1_ab += sm_l1[k];
      tot_l1_self += sm_l1_self[k];
      s_div_plan += sm_sum[k];
    }
    float l1_agg = max(0.5f * tot_l1_ab, 0.25f * tot_l1_self);

    float ot_ab = 0.0f;
    float ot_aa = 0.0f;
    float ot_bb = 0.0f;
    for (uint i = 0u; i < Ma; ++i) {
      if (log_a[i] > -1e20f) {
        float w = exp(log_a[i]);
        ot_ab += w * f_ab[i];
        ot_aa += w * (2.0f * f_aa[i]);
      }
    }
    for (uint j = 0u; j < Mb; ++j) {
      if (log_b[j] > -1e20f) {
        float w = exp(log_b[j]);
        ot_ab += w * g_ab[j];
        ot_bb += w * (2.0f * f_bb[j]);
      }
    }
    float s_div_dual = ot_ab - 0.5f * ot_aa - 0.5f * ot_bb;
    float agg_err = max(max_err, l1_agg);
    float cost_gap = max(fabs(s_div_plan - s_div_dual), agg_err * max_c);
    float one_scaled = (c_exp != 0) ? mg_ag_ldexp_safe(1.0f, -c_exp) : 1.0f;
    float cost_scale = max(one_scaled, max(fabs(s_div_plan), eps));
    float eff_err = max(agg_err, cost_gap / cost_scale);
    float s_div_out = (c_exp != 0) ? mg_ag_ldexp_safe(s_div_plan, c_exp) : s_div_plan;
    float ot_ab_out = (c_exp != 0) ? mg_ag_ldexp_safe(ot_ab, c_exp) : ot_ab;
    float eps_out = (c_exp != 0) ? mg_ag_ldexp_safe(eps, c_exp) : eps;
    if (!mg_ag_is_finite(eps_out)) eps_out = 3.4028234663852886e38f;
    if (!mg_ag_is_finite(eff_err) || !mg_ag_is_finite(s_div_out) || !mg_ag_is_finite(ot_ab_out)) {
      eff_err = INFINITY;
    }
    ulong db = ulong(c) * 8ul;
    div_out[db + 0ul] = s_div_out;
    div_out[db + 1ul] = ot_ab_out;
    div_out[db + 2ul] = sm_mean_a;
    div_out[db + 3ul] = sm_mean_b;
    div_out[db + 4ul] = eff_err;
    div_out[db + 5ul] = sm_null_wa;
    div_out[db + 6ul] = sm_null_wb;
    div_out[db + 7ul] = eps_out;
  }
}
)MSL");
}

#endif // MESH_AGCACHE_H
