#ifndef MESH_PORT_STATS_H
#define MESH_PORT_STATS_H

#include <cstdint>
#include <string>

// Host/MSL shared descriptors for MG_OP_UNIFORM_PORT_STATS (opcode 129).
struct MgPortNormDiagDesc {
  uint32_t C;
  uint32_t N;
  uint32_t N2;
  float    top_p;
};

struct MgPortTileGemmDesc {
  uint32_t M;
  uint32_t K;
  uint32_t row_start;
  uint32_t row_count;
};

struct MgTilePortInduceDesc {
  uint32_t M;
  uint32_t row_start;
  uint32_t row_count;
  uint32_t K_nbr;
  int32_t  max_visit;
  float    min_frob_sq;
  uint32_t _pad0;
  uint32_t _pad1;
};

struct MgMutualKnnDesc {
  uint32_t M;
  uint32_t K_nbr;
  uint32_t knn_k;
  float    min_mutual_cka;
  float    min_frob_sq;
  uint32_t _pad0;
};

struct MgCrossPoolTileDesc {
  uint32_t P;
  uint32_t M;
  uint32_t row_start;
  uint32_t row_count;
  uint32_t K_out;
  float    min_eff_rank;
  float    min_range;
  float    min_inv_cka;
};

struct MgDepthSoftmaxDesc {
  uint32_t B;
  uint32_t Q;
  uint32_t N_blk;
  uint32_t S;
};

struct MgMoeTopkDesc {
  uint32_t BS;
  uint32_t E;
  uint32_t K_exp;
  uint32_t bias_is_bf16;
  float    route_scale;
  uint32_t _pad0;
};

struct MgGatherEdgeCkaDesc {
  uint32_t P;
  uint32_t M;
  uint32_t N2;
  uint32_t E_sel;
};

struct MgKvHeadSpliceDesc {
  uint32_t V;
  uint32_t P;
  uint32_t H_kv;
  uint32_t d_h;
};

struct MgEvalObjDesc {
  uint32_t M;
  uint32_t N2;
  uint32_t E_obj;
  float    lambda_rank;
  float    lambda_inter;
  uint32_t _pad0;
};

struct MgSpdPrepRidgeDesc {
  uint32_t C;
  uint32_t d;
  float    ridge_frac;
  float    min_eps;
};

struct MgRelCovCompareDesc {
  uint32_t C;
  uint32_t dd;
  uint32_t _pad0;
  uint32_t _pad1;
};

static inline std::string mesh_port_stats_metal_source() {
  return std::string(R"MSL(
// ============================================================================
// MG_OP_UNIFORM_PORT_STATS (opcode 129): Streamed Zero-Copy All-Port Metal 4 Ops
// ============================================================================
#include <metal_simdgroup_matrix>

struct MgPortNormDiagDesc {
  uint  C;
  uint  N;
  uint  N2;
  float top_p;
};

struct MgPortTileGemmDesc {
  uint M;
  uint K;
  uint row_start;
  uint row_count;
};

struct MgTilePortInduceDesc {
  uint  M;
  uint  row_start;
  uint  row_count;
  uint  K_nbr;
  int   max_visit;
  float min_frob_sq;
  uint  _pad0;
  uint  _pad1;
};

struct MgMutualKnnDesc {
  uint  M;
  uint  K_nbr;
  uint  knn_k;
  float min_mutual_cka;
  float min_frob_sq;
  uint  _pad0;
};

struct MgCrossPoolTileDesc {
  uint  P;
  uint  M;
  uint  row_start;
  uint  row_count;
  uint  K_out;
  float min_eff_rank;
  float min_range;
  float min_inv_cka;
};

struct MgDepthSoftmaxDesc {
  uint B;
  uint Q;
  uint N_blk;
  uint S;
};

struct MgMoeTopkDesc {
  uint  BS;
  uint  E;
  uint  K_exp;
  uint  bias_is_bf16;
  float route_scale;
  uint  _pad0;
};

struct MgGatherEdgeCkaDesc {
  uint P;
  uint M;
  uint N2;
  uint E_sel;
};

struct MgKvHeadSpliceDesc {
  uint V;
  uint P;
  uint H_kv;
  uint d_h;
};

struct MgEvalObjDesc {
  uint  M;
  uint  N2;
  uint  E_obj;
  float lambda_rank;
  float lambda_inter;
  uint  _pad0;
};

struct MgSpdPrepRidgeDesc {
  uint  C;
  uint  d;
  float ridge_frac;
  float min_eps;
};

struct MgRelCovCompareDesc {
  uint C;
  uint dd;
  uint _pad0;
  uint _pad1;
};

// ----------------------------------------------------------------------------
// Subop 0: In-place unit-L2 normalization of 1D paged port kernel rows +
//          exact eff_rank / inter_frac + exact SRAM bitonic top-p active sites
// Dispatch: threadgroups = (C, 1, 1), threadsPerThreadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
[[kernel]] void mg_port_norm_and_diag(
    const device float* k_c          [[buffer(0)]], // [C, N2]
    const device float* k_inter      [[buffer(1)]], // [C, N2]
    const device float* diag_e       [[buffer(2)]], // [C, N]
    const device float* trace_kc     [[buffer(3)]], // [C]
    device float*       k_hat_all    [[buffer(4)]], // [C, N2]
    device float*       k_hat_inter  [[buffer(5)]], // [C, N2]
    device float*       port_base    [[buffer(6)]], // [C, 10]: frob_sq, inter_sq, eff_rank, inter_frac, active_cnt, q0..q4
    constant MgPortNormDiagDesc& d   [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]) {
  if (tg_id >= d.C) return;
  const ulong row_off = ulong(tg_id) * ulong(d.N2);
  const device float* kc_row = k_c + row_off;
  const device float* ki_row = k_inter + row_off;
  device float* ha_row = k_hat_all + row_off;
  device float* hi_row = k_hat_inter + row_off;

  float s_all = 0.0f;
  float s_int = 0.0f;
  for (uint j = tid; j < d.N2; j += 256u) {
    const float va = kc_row[j];
    const float vi = ki_row[j];
    s_all += va * va;
    s_int += vi * vi;
  }
  s_all = simd_sum(s_all);
  s_int = simd_sum(s_int);

  threadgroup float sm_all[8];
  threadgroup float sm_int[8];
  if (lane == 0u) {
    sm_all[sg] = s_all;
    sm_int[sg] = s_int;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float norms[4]; // frob_sq, inter_sq, inv_all, inv_int
  if (tid == 0u) {
    float fa = 0.0f, fi = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      fa += sm_all[s];
      fi += sm_int[s];
    }
    const float eps = 1e-18f;
    const float inv_a = (fa > eps) ? rsqrt(fa) : 0.0f;
    const float inv_i = (fi > eps) ? rsqrt(fi) : 0.0f;
    norms[0] = fa;
    norms[1] = fi;
    norms[2] = inv_a;
    norms[3] = inv_i;
    const float tr = max(0.0f, trace_kc[tg_id]);
    const float er = (fa > eps) ? ((tr * tr) / fa) : 0.0f;
    const float ifr = (fa > eps) ? (fi / fa) : 0.0f;
    port_base[ulong(tg_id) * 10u + 0u] = fa;
    port_base[ulong(tg_id) * 10u + 1u] = fi;
    port_base[ulong(tg_id) * 10u + 2u] = er;
    port_base[ulong(tg_id) * 10u + 3u] = ifr;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_a = norms[2];
  const float inv_i = norms[3];
  for (uint j = tid; j < d.N2; j += 256u) {
    ha_row[j] = kc_row[j] * inv_a;
    hi_row[j] = ki_row[j] * inv_i;
  }

  // Exact SRAM bitonic sort over diag_e[tg_id, 0..N-1] (supports N <= 1024)
  threadgroup float sm_diag[1024];
  uint n_pow2 = 1u;
  while (n_pow2 < d.N && n_pow2 < 1024u) n_pow2 <<= 1u;
  const uint n_clamped = min(d.N, 1024u);
  const device float* de_row = diag_e + ulong(tg_id) * ulong(d.N);
  for (uint i = tid; i < n_pow2; i += 256u) {
    sm_diag[i] = (i < n_clamped) ? max(0.0f, de_row[i]) : -1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Bitonic sort descending (valid >= 0 entries come first, sentinels -1 at end)
  for (uint k = 2u; k <= n_pow2; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      for (uint i = tid; i < n_pow2; i += 256u) {
        const uint ixj = i ^ j;
        if (ixj > i) {
          const bool desc = ((i & k) == 0u);
          const float a = sm_diag[i];
          const float b = sm_diag[ixj];
          if ((desc && a < b) || (!desc && a > b)) {
            sm_diag[i] = b;
            sm_diag[ixj] = a;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid == 0u) {
    float total = 0.0f;
    for (uint i = 0u; i < n_clamped; ++i) {
      const float v = sm_diag[i];
      if (v > 0.0f) total += v;
    }
    int cnt = 0;
    if (total > 0.0f) {
      const float target = d.top_p * total;
      float cum = 0.0f;
      for (uint i = 0u; i < n_clamped; ++i) {
        const float v = sm_diag[i];
        if (v <= 0.0f) break;
        cum += v;
        cnt = int(i + 1u);
        if (cum >= target) break;
      }
    }
    device float* pb = port_base + ulong(tg_id) * 10u;
    pb[4u] = float(cnt);
    // Descending order: idx 0 is max, idx (n_clamped-1) is min
    if (n_clamped > 0u) {
      const uint last = n_clamped - 1u;
      pb[5u] = sm_diag[last];
      pb[6u] = sm_diag[last - (n_clamped / 4u)];
      pb[7u] = sm_diag[last - (n_clamped / 2u)];
      pb[8u] = sm_diag[last - ((3u * n_clamped) / 4u)];
      pb[9u] = sm_diag[0u];
    } else {
      for (uint q = 5u; q < 10u; ++q) pb[q] = 0.0f;
    }
  }
}

// ----------------------------------------------------------------------------
// Streamed Zero-Copy Row-Tile GEMM: out_tile[row_count, M] = K_hat[row_start..] @ K_hat^T
// Uses Metal 4 simdgroup_float8x8 tensor cores (32x32x32 tiles, 4 simdgroups = 128 threads).
// Dispatch: threadgroups = (ceil(M/32), ceil(row_count/32), 1), threads = (128, 1, 1)
// ----------------------------------------------------------------------------
[[kernel]] void mg_port_tile_gemm_f32(
    const device float* k_hat       [[buffer(0)]], // [M, K]
    device float*       out_tile    [[buffer(1)]], // [row_count, M]
    constant MgPortTileGemmDesc& d  [[buffer(2)]],
    uint2 tg                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]]) {
  const uint row_blk = tg.y * 32u;
  const uint col_blk = tg.x * 32u;
  if (row_blk >= d.row_count || col_blk >= d.M) return;

  threadgroup float As[32][32];
  threadgroup float Bs[32][32]; // Bs[k_local][col_local]

  const uint sg_r = (sg >> 1u) * 16u; // 0 or 16
  const uint sg_c = (sg & 1u) * 16u;  // 0 or 16

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const ulong K_u = ulong(d.K);
  for (uint k0 = 0u; k0 < d.K; k0 += 32u) {
    // Cooperative load: 128 threads x 8 floats = 1024 floats (32x32)
    for (uint e = 0u; e < 8u; ++e) {
      const uint idx = tid + e * 128u;
      const uint r = idx >> 5u;
      const uint c = idx & 31u;
      const uint gr = d.row_start + row_blk + r;
      const uint gk = k0 + c;
      As[r][c] = (row_blk + r < d.row_count && gr < d.M && gk < d.K)
                     ? k_hat[ulong(gr) * K_u + ulong(gk)]
                     : 0.0f;
      // For B^T: Bs[kk][jj] = k_hat[col_blk + jj, k0 + kk]
      const uint gc = col_blk + r;
      Bs[c][r] = (gc < d.M && gk < d.K)
                     ? k_hat[ulong(gc) * K_u + ulong(gk)]
                     : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0u; ks < 32u; ks += 8u) {
      simdgroup_float8x8 a0, a1, b0, b1;
      simdgroup_load(a0, &As[sg_r + 0u][ks], 32u);
      simdgroup_load(a1, &As[sg_r + 8u][ks], 32u);
      simdgroup_load(b0, &Bs[ks][sg_c + 0u], 32u);
      simdgroup_load(b1, &Bs[ks][sg_c + 8u], 32u);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Stage output tile through As[32][32] for exact bounds-checked global store
  simdgroup_store(acc00, &As[sg_r + 0u][sg_c + 0u], 32u);
  simdgroup_store(acc01, &As[sg_r + 0u][sg_c + 8u], 32u);
  simdgroup_store(acc10, &As[sg_r + 8u][sg_c + 0u], 32u);
  simdgroup_store(acc11, &As[sg_r + 8u][sg_c + 8u], 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = 0u; e < 8u; ++e) {
    const uint idx = tid + e * 128u;
    const uint r = idx >> 5u;
    const uint c = idx & 31u;
    const uint lr = row_blk + r;
    const uint gc = col_blk + c;
    if (lr < d.row_count && gc < d.M) {
      out_tile[ulong(lr) * ulong(d.M) + ulong(gc)] = clamp(As[r][c], -1.0f, 1.0f);
    }
  }
}

// Helper: insert `(val, idx)` into a descending top-K list of length K (K <= 8)
static inline void mg_topk_insert(thread float* vals, thread int* idxs, uint K, float v, int idx) {
  if (v <= vals[K - 1u]) return;
  uint pos = K - 1u;
  while (pos > 0u && v > vals[pos - 1u]) {
    vals[pos] = vals[pos - 1u];
    idxs[pos] = idxs[pos - 1u];
    pos--;
  }
  vals[pos] = v;
  idxs[pos] = idx;
}

// Helper: merge two descending top-K lists in threadgroup SRAM (256 -> 1 binary tree)
static inline void mg_topk_reduce_slot(
    threadgroup float* sm_v, // [256 * 8]
    threadgroup int*   sm_i, // [256 * 8]
    uint tid,
    uint K,
    thread float* loc_v,
    thread int*   loc_i) {
  for (uint k = 0u; k < K; ++k) {
    sm_v[tid * 8u + k] = loc_v[k];
    sm_i[tid * 8u + k] = loc_i[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      float mv[8];
      int   mi[8];
      uint a = 0u, b = 0u;
      const uint base_a = tid * 8u;
      const uint base_b = (tid + stride) * 8u;
      for (uint k = 0u; k < K; ++k) {
        const float va = sm_v[base_a + a];
        const float vb = sm_v[base_b + b];
        if (va > vb || (va == vb && sm_i[base_a + a] < sm_i[base_b + b])) {
          mv[k] = va; mi[k] = sm_i[base_a + a]; a++;
        } else {
          mv[k] = vb; mi[k] = sm_i[base_b + b]; b++;
        }
      }
      for (uint k = 0u; k < K; ++k) {
        sm_v[base_a + k] = mv[k];
        sm_i[base_a + k] = mi[k];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ----------------------------------------------------------------------------
// Subop 1 (Pass 2): Streamed Row-Tile Port Induction on Hot L2 Tiles
// Consumes tile_all [row_count, M] and tile_inter [row_count, M], writes sparse outputs.
// Dispatch: threadgroups = (row_count, 1, 1), threadsPerThreadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
[[kernel]] void mg_tile_port_induce(
    const device float* tile_all     [[buffer(0)]], // [row_count, M]
    const device float* tile_inter   [[buffer(1)]], // [row_count, M]
    const device float* port_base    [[buffer(2)]], // [M, 4]
    const device int*   visits       [[buffer(3)]], // [M]
    device float*       port_metrics [[buffer(4)]], // [M, 10]
    device int*         topk_idx     [[buffer(5)]], // [M, 3, K_nbr]
    device float*       topk_val     [[buffer(6)]], // [M, 3, K_nbr]
    constant MgTilePortInduceDesc& d [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]) {
  if (tg_id >= d.row_count) return;
  const uint gi = d.row_start + tg_id;
  if (gi >= d.M) return;

  const uint K = min(d.K_nbr, 8u);
  const float frob_i = port_base[ulong(gi) * 10u + 0u];
  const float inter_sq_i = port_base[ulong(gi) * 10u + 1u];
  const float er_i = port_base[ulong(gi) * 10u + 2u];
  const float ifr_i = port_base[ulong(gi) * 10u + 3u];
  const int vi = visits[gi];
  const bool has_down = (vi < d.max_visit);
  const bool active_i = (frob_i > d.min_frob_sq);

  float v_all[8], v_crs[8], v_int[8];
  int   i_all[8], i_crs[8], i_int[8];
  for (uint k = 0u; k < 8u; ++k) {
    v_all[k] = -2.0f; i_all[k] = -1;
    v_crs[k] = -2.0f; i_crs[k] = -1;
    v_int[k] = -2.0f; i_int[k] = -1;
  }
  float max_down = -2.0f;
  int   best_down = -1;

  if (active_i) {
    const ulong off = ulong(tg_id) * ulong(d.M);
    const device float* ra = tile_all + off;
    const device float* ri = tile_inter + off;
    for (uint j = tid; j < d.M; j += 256u) {
      if (j == gi) continue;
      if (port_base[ulong(j) * 10u + 0u] <= d.min_frob_sq) continue;
      const float wa = ra[j];
      const float wi = ri[j];
      const int vj = visits[j];
      mg_topk_insert(v_all, i_all, K, wa, int(j));
      if (vj != vi) {
        mg_topk_insert(v_crs, i_crs, K, wa, int(j));
      }
      mg_topk_insert(v_int, i_int, K, wi, int(j));
      if (has_down && vj > vi && wa > max_down) {
        max_down = wa;
        best_down = int(j);
      }
    }
  }

  threadgroup float sm_v[256 * 8];
  threadgroup int   sm_i[256 * 8];

  // Slot 0: all off-diagonal
  mg_topk_reduce_slot(sm_v, sm_i, tid, K, v_all, i_all);
  float max_other = 0.0f;
  int   best_other = -1;
  if (tid == 0u) {
    max_other = (sm_i[0] >= 0) ? max(0.0f, sm_v[0]) : 0.0f;
    best_other = sm_i[0];
    const ulong o0 = (ulong(gi) * 3u + 0u) * ulong(d.K_nbr);
    for (uint k = 0u; k < K; ++k) {
      topk_idx[o0 + k] = sm_i[k];
      topk_val[o0 + k] = (sm_i[k] >= 0) ? sm_v[k] : 0.0f;
    }
  }

  // Slot 1: cross-visit off-diagonal
  mg_topk_reduce_slot(sm_v, sm_i, tid, K, v_crs, i_crs);
  if (tid == 0u) {
    const ulong o1 = (ulong(gi) * 3u + 1u) * ulong(d.K_nbr);
    for (uint k = 0u; k < K; ++k) {
      topk_idx[o1 + k] = sm_i[k];
      topk_val[o1 + k] = (sm_i[k] >= 0) ? sm_v[k] : 0.0f;
    }
  }

  // Slot 2: inter-rollout off-diagonal
  mg_topk_reduce_slot(sm_v, sm_i, tid, K, v_int, i_int);
  if (tid == 0u) {
    const ulong o2 = (ulong(gi) * 3u + 2u) * ulong(d.K_nbr);
    for (uint k = 0u; k < K; ++k) {
      topk_idx[o2 + k] = sm_i[k];
      topk_val[o2 + k] = (sm_i[k] >= 0) ? sm_v[k] : 0.0f;
    }
  }

  // Downstream max reduction (1-element reduction reusing sm_v/sm_i)
  sm_v[tid] = max_down;
  sm_i[tid] = best_down;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      if (sm_v[tid + stride] > sm_v[tid] ||
          (sm_v[tid + stride] == sm_v[tid] && sm_i[tid + stride] >= 0 &&
           (sm_i[tid] < 0 || sm_i[tid + stride] < sm_i[tid]))) {
        sm_v[tid] = sm_v[tid + stride];
        sm_i[tid] = sm_i[tid + stride];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    const float md = (has_down && sm_i[0] >= 0) ? max(0.0f, sm_v[0]) : -1.0f;
    const int bd = has_down ? sm_i[0] : -1;
    const float ref_c = (has_down && md >= 0.0f) ? md : max_other;
    const float iso = active_i ? (er_i * max(0.0f, 1.0f - ref_c)) : 0.0f;
    const float para = active_i ? (er_i * ifr_i) : 0.0f;
    device float* pm = port_metrics + ulong(gi) * 10u;
    pm[0] = frob_i;
    pm[1] = inter_sq_i;
    pm[2] = er_i;
    pm[3] = ifr_i;
    pm[4] = max_other;
    pm[5] = float(best_other);
    pm[6] = md;
    pm[7] = float(bd);
    pm[8] = iso;
    pm[9] = para;
  }
}

// ----------------------------------------------------------------------------
// Subop 2: GPU Mutual-Top-k Connected Components (Parallel Label Propagation)
// Pass A: init comp_id[i] = i (or -1 if no mutual neighbor)
// Pass B: iterative min-label relaxation (repeated in host CB)
// ----------------------------------------------------------------------------
[[kernel]] void mg_mutual_knn_init(
    const device int*   topk_idx [[buffer(0)]], // [M, 3, K_nbr]
    const device float* topk_val [[buffer(1)]], // [M, 3, K_nbr]
    const device float* port_base[[buffer(2)]], // [M, 4]
    device int*         comp_id  [[buffer(3)]], // [M]
    constant MgMutualKnnDesc& d  [[buffer(4)]],
    uint i                       [[thread_position_in_grid]]) {
  if (i >= d.M) return;
  if (port_base[ulong(i) * 10u + 0u] <= d.min_frob_sq) {
    comp_id[i] = -1;
    return;
  }
  const uint K = min(d.knn_k, d.K_nbr);
  const ulong base_i = (ulong(i) * 3u + 0u) * ulong(d.K_nbr);
  bool has_mut = false;
  int min_id = int(i);
  for (uint a = 0u; a < K; ++a) {
    const int j = topk_idx[base_i + a];
    const float w = topk_val[base_i + a];
    if (j < 0 || w < d.min_mutual_cka) continue;
    const ulong base_j = (ulong(j) * 3u + 0u) * ulong(d.K_nbr);
    for (uint b = 0u; b < K; ++b) {
      if (topk_idx[base_j + b] == int(i) && topk_val[base_j + b] >= d.min_mutual_cka) {
        has_mut = true;
        if (j < min_id) min_id = j;
        break;
      }
    }
  }
  comp_id[i] = has_mut ? min_id : -1;
}

[[kernel]] void mg_mutual_knn_step(
    const device int*   topk_idx [[buffer(0)]], // [M, 3, K_nbr]
    const device float* topk_val [[buffer(1)]], // [M, 3, K_nbr]
    const device int*   comp_in  [[buffer(2)]], // [M]
    device int*         comp_out [[buffer(3)]], // [M]
    constant MgMutualKnnDesc& d  [[buffer(4)]],
    uint i                       [[thread_position_in_grid]]) {
  if (i >= d.M) return;
  int cid = comp_in[i];
  if (cid < 0) {
    comp_out[i] = -1;
    return;
  }
  // Pointer jump once
  int jumped = comp_in[cid];
  if (jumped >= 0 && jumped < cid) cid = jumped;

  const uint K = min(d.knn_k, d.K_nbr);
  const ulong base_i = (ulong(i) * 3u + 0u) * ulong(d.K_nbr);
  for (uint a = 0u; a < K; ++a) {
    const int j = topk_idx[base_i + a];
    const float w = topk_val[base_i + a];
    if (j < 0 || w < d.min_mutual_cka) continue;
    const ulong base_j = (ulong(j) * 3u + 0u) * ulong(d.K_nbr);
    for (uint b = 0u; b < K; ++b) {
      if (topk_idx[base_j + b] == int(i) && topk_val[base_j + b] >= d.min_mutual_cka) {
        const int cj = comp_in[j];
        if (cj >= 0 && cj < cid) cid = cj;
        break;
      }
    }
  }
  comp_out[i] = cid;
}

// ----------------------------------------------------------------------------
// Subop 3: Streamed Row-Tile Cross-Pool Comparison across P <= 16 pools
// Pass A: consumes tiles_p [P, row_count, M] in L2 -> updates row_dots [M, P*P]
//         and extracts per-row top-K_out (0=raw contrastive, 1=cross-visit
//         rank-guarded contrastive, 2=pool-invariant min_cka).
// Pass B: sums row_dots [M, P*P] -> exact cosine sim_matrix [P, P].
// ----------------------------------------------------------------------------
[[kernel]] void mg_tile_cross_pool_reduce(
    const device float* tiles_p       [[buffer(0)]], // [P, row_count, M]
    const device float* eff_rank_p    [[buffer(1)]], // [P, M]
    const device int*   visits        [[buffer(2)]], // [M]
    device float*       row_dots      [[buffer(3)]], // [M, P*P]
    device int*         edge_idx      [[buffer(4)]], // [M, 3, K_out]
    device float*       edge_score    [[buffer(5)]], // [M, 3, K_out]
    constant MgCrossPoolTileDesc& d   [[buffer(6)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]) {
  if (tg_id >= d.row_count) return;
  const uint gi = d.row_start + tg_id;
  if (gi >= d.M) return;

  const uint P = min(d.P, 16u);
  const uint K = min(d.K_out, 8u);
  const int vi = visits[gi];
  const ulong tile_stride = ulong(d.row_count) * ulong(d.M);
  const ulong row_in_tile = ulong(tg_id) * ulong(d.M);

  // Check minimum eff_rank of port i across all pools
  float min_er_i = 1e30f;
  for (uint p = 0u; p < P; ++p) {
    min_er_i = min(min_er_i, eff_rank_p[ulong(p) * ulong(d.M) + ulong(gi)]);
  }
  const bool i_rank_ok = (min_er_i >= d.min_eff_rank);

  // Accumulate exact upper-triangular (j > gi) dot products across P pools
  float loc_dot[136]; // P*(P+1)/2 <= 16*17/2 = 136
  const uint n_tri = (P * (P + 1u)) >> 1u;
  for (uint t = 0u; t < n_tri; ++t) loc_dot[t] = 0.0f;

  float v_raw[8], v_xrk[8], v_inv[8];
  int   i_raw[8], i_xrk[8], i_inv[8];
  for (uint k = 0u; k < 8u; ++k) {
    v_raw[k] = -1.0f; i_raw[k] = -1;
    v_xrk[k] = -1.0f; i_xrk[k] = -1;
    v_inv[k] = -1.0f; i_inv[k] = -1;
  }

  const float inv_p = 1.0f / float(P);
  for (uint j = gi + 1u + tid; j < d.M; j += 256u) {
    float vals[16];
    float sum_v = 0.0f;
    float min_v = 1e30f;
    float max_v = -1e30f;
    for (uint p = 0u; p < P; ++p) {
      const float vp = tiles_p[ulong(p) * tile_stride + row_in_tile + ulong(j)];
      vals[p] = vp;
      sum_v += vp;
      min_v = min(min_v, vp);
      max_v = max(max_v, vp);
    }
    uint t = 0u;
    for (uint a = 0u; a < P; ++a) {
      const float va = vals[a];
      for (uint b = a; b < P; ++b) {
        loc_dot[t++] += va * vals[b];
      }
    }
    const float mean_v = sum_v * inv_p;
    float var_v = 0.0f;
    for (uint p = 0u; p < P; ++p) {
      const float diff = vals[p] - mean_v;
      var_v += diff * diff;
    }
    const float std_v = sqrt(var_v * inv_p);
    const float rng = max_v - min_v;

    if (rng > d.min_range) {
      mg_topk_insert(v_raw, i_raw, K, std_v, int(j));
      if (i_rank_ok && visits[j] != vi) {
        float min_er_j = 1e30f;
        for (uint p = 0u; p < P; ++p) {
          min_er_j = min(min_er_j, eff_rank_p[ulong(p) * ulong(d.M) + ulong(j)]);
        }
        if (min_er_j >= d.min_eff_rank) {
          mg_topk_insert(v_xrk, i_xrk, K, std_v, int(j));
        }
      }
    }
    if (min_v > d.min_inv_cka) {
      mg_topk_insert(v_inv, i_inv, K, min_v, int(j));
    }
  }

  // Reduce upper-triangular dot products across 256 threads
  threadgroup float sm_d[8];
  uint t_idx = 0u;
  for (uint a = 0u; a < P; ++a) {
    for (uint b = a; b < P; ++b) {
      float s = simd_sum(loc_dot[t_idx++]);
      if (lane == 0u) sm_d[sg] = s;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float tot = 0.0f;
        for (uint w = 0u; w < 8u; ++w) tot += sm_d[w];
        row_dots[ulong(gi) * ulong(P * P) + ulong(a * P + b)] = tot;
        row_dots[ulong(gi) * ulong(P * P) + ulong(b * P + a)] = tot;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup float sm_v[256 * 8];
  threadgroup int   sm_i[256 * 8];

  mg_topk_reduce_slot(sm_v, sm_i, tid, K, v_raw, i_raw);
  if (tid == 0u) {
    const ulong o0 = (ulong(gi) * 3u + 0u) * ulong(d.K_out);
    for (uint k = 0u; k < K; ++k) {
      edge_idx[o0 + k] = sm_i[k];
      edge_score[o0 + k] = (sm_i[k] >= 0) ? sm_v[k] : 0.0f;
    }
  }

  mg_topk_reduce_slot(sm_v, sm_i, tid, K, v_xrk, i_xrk);
  if (tid == 0u) {
    const ulong o1 = (ulong(gi) * 3u + 1u) * ulong(d.K_out);
    for (uint k = 0u; k < K; ++k) {
      edge_idx[o1 + k] = sm_i[k];
      edge_score[o1 + k] = (sm_i[k] >= 0) ? sm_v[k] : 0.0f;
    }
  }

  mg_topk_reduce_slot(sm_v, sm_i, tid, K, v_inv, i_inv);
  if (tid == 0u) {
    const ulong o2 = (ulong(gi) * 3u + 2u) * ulong(d.K_out);
    for (uint k = 0u; k < K; ++k) {
      edge_idx[o2 + k] = sm_i[k];
      edge_score[o2 + k] = (sm_i[k] >= 0) ? sm_v[k] : 0.0f;
    }
  }
}

[[kernel]] void mg_sim_matrix_finalize(
    const device float* row_dots [[buffer(0)]], // [M, P*P]
    device float*       sim_out  [[buffer(1)]], // [P, P]
    constant MgCrossPoolTileDesc& d [[buffer(2)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  const uint P = min(d.P, 16u);
  const uint PP = P * P;
  threadgroup float sm_dot[256];
  threadgroup float sm_red[8];

  for (uint idx = 0u; idx < PP; ++idx) {
    float acc = 0.0f;
    for (uint r = tid; r < d.M; r += 256u) {
      acc += row_dots[ulong(r) * ulong(PP) + ulong(idx)];
    }
    acc = simd_sum(acc);
    if (lane == 0u) sm_red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float tot = 0.0f;
      for (uint w = 0u; w < 8u; ++w) tot += sm_red[w];
      sm_dot[idx] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid < PP) {
    const uint a = tid / P;
    const uint b = tid % P;
    const float na = sm_dot[a * P + a];
    const float nb = sm_dot[b * P + b];
    const float denom = sqrt(max(0.0f, na) * max(0.0f, nb));
    sim_out[tid] = (denom > 1e-18f) ? clamp(sm_dot[tid] / denom, -1.0f, 1.0f) : 0.0f;
  }
}

// ----------------------------------------------------------------------------
// Subop 4: Exact GPU Softmax over N_blk for Depth/Loop Relation Logits
// Input/Output: [B, Q, N_blk, S] f32
// Dispatch: threads = (B * Q * S, 1, 1)
// ----------------------------------------------------------------------------
[[kernel]] void mg_depth_softmax_probs(
    const device float* logits    [[buffer(0)]],
    device float*       probs     [[buffer(1)]],
    constant MgDepthSoftmaxDesc& d[[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]) {
  const uint total = d.B * d.Q * d.S;
  if (gid >= total) return;
  const uint s = gid % d.S;
  const uint bq = gid / d.S;
  const ulong base = ulong(bq) * ulong(d.N_blk) * ulong(d.S) + ulong(s);

  float m = -1e30f;
  for (uint n = 0u; n < d.N_blk; ++n) {
    m = max(m, logits[base + ulong(n) * ulong(d.S)]);
  }
  float sum_e = 0.0f;
  for (uint n = 0u; n < d.N_blk; ++n) {
    const float e = exp(logits[base + ulong(n) * ulong(d.S)] - m);
    probs[base + ulong(n) * ulong(d.S)] = e;
    sum_e += e;
  }
  const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / float(max(1u, d.N_blk)));
  for (uint n = 0u; n < d.N_blk; ++n) {
    probs[base + ulong(n) * ulong(d.S)] *= inv;
  }
}

// ----------------------------------------------------------------------------
// Subop 5: Exact GPU Inkling-2 MoE Top-K SELECT + Discrete Frequency Histogram
// Matches _mesh_inkling2_moe_wcodec (sigmoid + gate_bias, top-k, route_scale)
// Dispatch: threads = (BS, 1, 1)
// ----------------------------------------------------------------------------
[[kernel]] void mg_moe_topk_select(
    const device float*       router_logits [[buffer(0)]], // [BS, E]
    const device uchar*       gate_bias_raw [[buffer(1)]], // [E] bf16 or f32
    device int*               expert_ids    [[buffer(2)]], // [BS, K]
    device float*             expert_weights[[buffer(3)]], // [BS, K]
    device float*             expert_scores [[buffer(4)]], // [BS, K]
    device atomic_uint*       expert_counts [[buffer(5)]], // [E]
    constant MgMoeTopkDesc&   d             [[buffer(6)]],
    uint row                                [[thread_position_in_grid]]) {
  if (row >= d.BS) return;
  const uint K = min(d.K_exp, 16u);
  const device float* lr = router_logits + ulong(row) * ulong(d.E);
  const device float* bias_f = reinterpret_cast<const device float*>(gate_bias_raw);
  const device bfloat* bias_b = reinterpret_cast<const device bfloat*>(gate_bias_raw);

  float top_sel[16];
  float top_sig[16];
  int   top_id[16];
  for (uint k = 0u; k < K; ++k) {
    top_sel[k] = -1e30f;
    top_sig[k] = 0.0f;
    top_id[k] = 0;
  }

  for (uint e = 0u; e < d.E; ++e) {
    const float sig = 1.0f / (1.0f + exp(-lr[e]));
    const float b = d.bias_is_bf16 ? float(bias_b[e]) : bias_f[e];
    const float sc = sig + b;
    if (sc > top_sel[K - 1u]) {
      uint pos = K - 1u;
      while (pos > 0u && sc > top_sel[pos - 1u]) {
        top_sel[pos] = top_sel[pos - 1u];
        top_sig[pos] = top_sig[pos - 1u];
        top_id[pos] = top_id[pos - 1u];
        pos--;
      }
      top_sel[pos] = sc;
      top_sig[pos] = sig;
      top_id[pos] = int(e);
    }
  }

  float denom = 0.0f;
  for (uint k = 0u; k < K; ++k) denom += top_sig[k];
  const float inv = (denom > 1e-20f) ? (d.route_scale / denom) : 0.0f;

  const ulong out_off = ulong(row) * ulong(K);
  for (uint k = 0u; k < K; ++k) {
    const int eid = top_id[k];
    expert_ids[out_off + k] = eid;
    expert_weights[out_off + k] = top_sig[k] * inv;
    expert_scores[out_off + k] = top_sel[k];
    atomic_fetch_add_explicit(&expert_counts[uint(eid)], 1u, memory_order_relaxed);
  }
}

[[kernel]] void mg_zero_u32_buf(
    device uint* buf [[buffer(0)]],
    constant uint& N [[buffer(1)]],
    uint i           [[thread_position_in_grid]]) {
  if (i < N) buf[i] = 0u;
}

// ----------------------------------------------------------------------------
// Subop 6: Exact GPU Edge-CKA Gather for Selected Pairs `(i, j)` Across P Pools
// Input: k_hat_pools [P, M, N2], edge_pairs [E_sel, 2] i32
// Output: edge_vals [P, E_sel] f32
// Dispatch: threadgroups = (E_sel, P, 1), threadsPerThreadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
[[kernel]] void mg_gather_edge_cka(
    const device float* k_hat_pools [[buffer(0)]], // [P, M, N2]
    const device int*   edge_pairs  [[buffer(1)]], // [E_sel, 2]
    device float*       edge_vals   [[buffer(2)]], // [P, E_sel]
    constant MgGatherEdgeCkaDesc& d [[buffer(3)]],
    uint2 tg                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
  const uint e = tg.x;
  const uint p = tg.y;
  if (e >= d.E_sel || p >= d.P) return;
  const uint i = uint(edge_pairs[ulong(e) * 2u + 0u]);
  const uint j = uint(edge_pairs[ulong(e) * 2u + 1u]);
  if (i >= d.M || j >= d.M) {
    if (tid == 0u) edge_vals[ulong(p) * ulong(d.E_sel) + ulong(e)] = 0.0f;
    return;
  }
  const ulong p_off = ulong(p) * ulong(d.M) * ulong(d.N2);
  const device float* ki = k_hat_pools + p_off + ulong(i) * ulong(d.N2);
  const device float* kj = k_hat_pools + p_off + ulong(j) * ulong(d.N2);
  float acc = 0.0f;
  for (uint k = tid; k < d.N2; k += 256u) {
    acc += ki[k] * kj[k];
  }
  acc = simd_sum(acc);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint w = 0u; w < 8u; ++w) tot += sm[w];
    edge_vals[ulong(p) * ulong(d.E_sel) + ulong(e)] = clamp(tot, -1.0f, 1.0f);
  }
}

// ----------------------------------------------------------------------------
// Subop 7: Zero-Copy Counterfactual KV-Head-Visit Splice / Knockout (raw u16)
// mask[v * H_kv + h]: 0 = keep base, 1 = transplant donor, 2 = knockout (zero)
// Dispatch: threads = (V * P * H_kv * d_h, 1, 1)
// ----------------------------------------------------------------------------
[[kernel]] void mg_kv_head_splice_u16(
    const device ushort* kv_base      [[buffer(0)]],
    const device ushort* kv_donor     [[buffer(1)]],
    const device int*    mask         [[buffer(2)]], // [V, H_kv]
    device ushort*       kv_out       [[buffer(3)]],
    constant MgKvHeadSpliceDesc& d    [[buffer(4)]],
    uint gid                          [[thread_position_in_grid]]) {
  const ulong total = ulong(d.V) * ulong(d.P) * ulong(d.H_kv) * ulong(d.d_h);
  if (ulong(gid) >= total) return;
  const uint hd = d.d_h;
  const uint h_kv = (gid / hd) % d.H_kv;
  const uint v = gid / (d.P * d.H_kv * hd);
  const int mode = mask[v * d.H_kv + h_kv];
  if (mode == 1) {
    kv_out[gid] = kv_donor[gid];
  } else if (mode == 2) {
    kv_out[gid] = ushort(0u);
  } else {
    kv_out[gid] = kv_base[gid];
  }
}

// ----------------------------------------------------------------------------
// Subop 8: Exact GPU Objective Discrepancy Evaluation D(stats(P'), O_A)
// Pass A: computes cand_edge_cka[e] = dot(k_hat[i_e], k_hat[j_e]) for e=0..E_obj-1
// Pass B: reduces [edge_mse, log_rank_mse, inter_mse, edge_cos, edge_mae, total_loss]
// ----------------------------------------------------------------------------
[[kernel]] void mg_eval_obj_edges(
    const device float* k_hat       [[buffer(0)]], // [M, N2]
    const device int*   edge_pairs  [[buffer(1)]], // [E_obj, 2]
    device float*       cand_cka    [[buffer(2)]], // [E_obj]
    constant MgEvalObjDesc& d       [[buffer(3)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
  if (tg_id >= d.E_obj) return;
  const uint i = uint(edge_pairs[ulong(tg_id) * 2u + 0u]);
  const uint j = uint(edge_pairs[ulong(tg_id) * 2u + 1u]);
  if (i >= d.M || j >= d.M) {
    if (tid == 0u) cand_cka[tg_id] = 0.0f;
    return;
  }
  const device float* ki = k_hat + ulong(i) * ulong(d.N2);
  const device float* kj = k_hat + ulong(j) * ulong(d.N2);
  float acc = 0.0f;
  for (uint k = tid; k < d.N2; k += 256u) acc += ki[k] * kj[k];
  acc = simd_sum(acc);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint w = 0u; w < 8u; ++w) tot += sm[w];
    cand_cka[tg_id] = clamp(tot, -1.0f, 1.0f);
  }
}

[[kernel]] void mg_eval_obj_reduce(
    const device float* cand_cka     [[buffer(0)]], // [E_obj]
    const device float* edge_targets [[buffer(1)]], // [E_obj]
    const device float* edge_weights [[buffer(2)]], // [E_obj]
    const device float* port_base    [[buffer(3)]], // [M, 10]
    const device float* port_targets [[buffer(4)]], // [M, 3]: target_er, target_ifr, weight
    device float*       out_scores   [[buffer(5)]], // [6]
    constant MgEvalObjDesc& d        [[buffer(6)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]) {
  float w_sum = 0.0f, e_mse = 0.0f, e_mae = 0.0f;
  float dot_ct = 0.0f, nc_sq = 0.0f, nt_sq = 0.0f;
  for (uint e = tid; e < d.E_obj; e += 256u) {
    const float w = edge_weights[e];
    const float c = cand_cka[e];
    const float t = edge_targets[e];
    const float diff = c - t;
    w_sum += w;
    e_mse += w * diff * diff;
    e_mae += w * abs(diff);
    dot_ct += w * c * t;
    nc_sq += w * c * c;
    nt_sq += w * t * t;
  }

  float pw_sum = 0.0f, r_mse = 0.0f, i_mse = 0.0f;
  for (uint p = tid; p < d.M; p += 256u) {
    const float pw = port_targets[ulong(p) * 3u + 2u];
    if (pw <= 0.0f) continue;
    const float er_c = max(0.0f, port_base[ulong(p) * 10u + 2u]);
    const float er_t = max(0.0f, port_targets[ulong(p) * 3u + 0u]);
    const float if_c = port_base[ulong(p) * 10u + 3u];
    const float if_t = port_targets[ulong(p) * 3u + 1u];
    const float dr = log(er_c + 1.0f) - log(er_t + 1.0f);
    const float di = if_c - if_t;
    pw_sum += pw;
    r_mse += pw * dr * dr;
    i_mse += pw * di * di;
  }

  float vals[9] = {w_sum, e_mse, e_mae, dot_ct, nc_sq, nt_sq, pw_sum, r_mse, i_mse};
  threadgroup float sm[9][8];
  for (uint k = 0u; k < 9u; ++k) {
    float s = simd_sum(vals[k]);
    if (lane == 0u) sm[k][sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot[9];
    for (uint k = 0u; k < 9u; ++k) {
      float acc = 0.0f;
      for (uint w = 0u; w < 8u; ++w) acc += sm[k][w];
      tot[k] = acc;
    }
    const float inv_ew = (tot[0] > 1e-12f) ? (1.0f / tot[0]) : 0.0f;
    const float inv_pw = (tot[6] > 1e-12f) ? (1.0f / tot[6]) : 0.0f;
    const float mse_e = tot[1] * inv_ew;
    const float mae_e = tot[2] * inv_ew;
    const float denom = sqrt(max(0.0f, tot[4]) * max(0.0f, tot[5]));
    const float cos_e = (denom > 1e-12f) ? clamp(tot[3] / denom, -1.0f, 1.0f) : 0.0f;
    const float mse_r = tot[7] * inv_pw;
    const float mse_i = tot[8] * inv_pw;
    out_scores[0] = mse_e;
    out_scores[1] = mse_r;
    out_scores[2] = mse_i;
    out_scores[3] = cos_e;
    out_scores[4] = mae_e;
    out_scores[5] = mse_e + d.lambda_rank * mse_r + d.lambda_inter * mse_i;
  }
}

// ----------------------------------------------------------------------------
// Subop 9: Prepare adaptive-ridge SPD matrix Y0 = (Sigma_bg + eps*I) / ||.||_F
//          and inv_sqrt_alpha = 1 / sqrt(||.||_F) for Newton-Schulz inv-sqrt.
// Input:  sigma_bg [C, d, d] f32
// Output: y0 [C, d, d] f32, inv_sqrt_alpha [C, 1, 1] f32 (or [C])
// Dispatch: threadgroups = (C, 1, 1), threadsPerThreadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------
[[kernel]] void mg_spd_prep_ridge(
    const device float* sigma_bg       [[buffer(0)]], // [C, d, d]
    device float*       y0_out         [[buffer(1)]], // [C, d, d]
    device float*       inv_sqrt_alpha [[buffer(2)]], // [C]
    constant MgSpdPrepRidgeDesc& d     [[buffer(3)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]) {
  if (tg_id >= d.C) return;
  const uint dim = d.d;
  const uint dd = dim * dim;
  const ulong base = ulong(tg_id) * ulong(dd);
  const device float* src = sigma_bg + base;
  device float* dst = y0_out + base;

  // 1. Exact trace(sigma_bg[tg_id])
  float loc_tr = 0.0f;
  for (uint i = tid; i < dim; i += 256u) {
    loc_tr += max(0.0f, src[i * dim + i]);
  }
  loc_tr = simd_sum(loc_tr);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = loc_tr;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float sh_eps;
  if (tid == 0u) {
    float tr = 0.0f;
    for (uint w = 0u; w < 8u; ++w) tr += sm[w];
    sh_eps = max(d.min_eps, d.ridge_frac * (tr / float(max(1u, dim))));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float eps = sh_eps;

  // 2. Frobenius norm of (sigma_bg + eps * I) (symmetrized)
  float loc_f2 = 0.0f;
  for (uint idx = tid; idx < dd; idx += 256u) {
    const uint r = idx / dim;
    const uint c = idx % dim;
    float v = 0.5f * (src[r * dim + c] + src[c * dim + r]);
    if (r == c) v += eps;
    loc_f2 += v * v;
  }
  loc_f2 = simd_sum(loc_f2);
  if (lane == 0u) sm[sg] = loc_f2;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float sh_inv_a;
  threadgroup float sh_inv_sqrt_a;
  if (tid == 0u) {
    float f2 = 0.0f;
    for (uint w = 0u; w < 8u; ++w) f2 += sm[w];
    const float alpha = sqrt(max(1e-24f, f2));
    sh_inv_a = 1.0f / alpha;
    sh_inv_sqrt_a = rsqrt(alpha);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_a = sh_inv_a;
  const float inv_sa = sh_inv_sqrt_a;

  // 3. Write Y0 = (sigma_bg + eps * I) / alpha and inv_sqrt_alpha_eye = inv_sa * I_d
  device float* dst_s = inv_sqrt_alpha + base;
  for (uint idx = tid; idx < dd; idx += 256u) {
    const uint r = idx / dim;
    const uint c = idx % dim;
    float v = 0.5f * (src[r * dim + c] + src[c * dim + r]);
    if (r == c) v += eps;
    dst[idx] = v * inv_a;
    dst_s[idx] = (r == c) ? inv_sa : 0.0f;
  }
}

// ----------------------------------------------------------------------------
// Subop 10: Exact GPU Background-Deflated Relative Covariance Comparison
// Inputs:  r_cand [C, dd], r_targ [C, dd], weights [C]
// Outputs: per_port [C, 4]: (dot, cand_n2, targ_n2, dist_n2)
//          global   [6]:    (dot_sum, cand_n2_sum, targ_n2_sum, dist_n2_sum, cos_global, rel_dist_global)
// Dispatch Pass A: (C, 1, 1) x 256; Pass B: (1, 1, 1) x 256
// ----------------------------------------------------------------------------
[[kernel]] void mg_rel_cov_compare_ports(
    const device float* r_cand         [[buffer(0)]], // [C, dd]
    const device float* r_targ         [[buffer(1)]], // [C, dd]
    device float*       per_port       [[buffer(2)]], // [C, 4]
    constant MgRelCovCompareDesc& d    [[buffer(3)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]) {
  if (tg_id >= d.C) return;
  const ulong off = ulong(tg_id) * ulong(d.dd);
  const device float* a = r_cand + off;
  const device float* b = r_targ + off;
  float ld = 0.0f, la = 0.0f, lb = 0.0f, ldf = 0.0f;
  for (uint k = tid; k < d.dd; k += 256u) {
    const float va = a[k];
    const float vb = b[k];
    const float df = va - vb;
    ld += va * vb;
    la += va * va;
    lb += vb * vb;
    ldf += df * df;
  }
  float vs[4] = {ld, la, lb, ldf};
  threadgroup float sm[4][8];
  for (uint m = 0u; m < 4u; ++m) {
    float s = simd_sum(vs[m]);
    if (lane == 0u) sm[m][sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    for (uint m = 0u; m < 4u; ++m) {
      float tot = 0.0f;
      for (uint w = 0u; w < 8u; ++w) tot += sm[m][w];
      per_port[ulong(tg_id) * 4u + m] = tot;
    }
  }
}

[[kernel]] void mg_rel_cov_compare_reduce(
    const device float* per_port       [[buffer(0)]], // [C, 4]
    const device float* weights        [[buffer(1)]], // [C]
    device float*       out_global     [[buffer(2)]], // [6]
    constant MgRelCovCompareDesc& d    [[buffer(3)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]) {
  float sd = 0.0f, sa = 0.0f, sb = 0.0f, sdf = 0.0f;
  for (uint c = tid; c < d.C; c += 256u) {
    const float w = weights[c];
    if (w <= 0.0f) continue;
    const ulong o = ulong(c) * 4u;
    sd  += w * per_port[o + 0u];
    sa  += w * per_port[o + 1u];
    sb  += w * per_port[o + 2u];
    sdf += w * per_port[o + 3u];
  }
  float vs[4] = {sd, sa, sb, sdf};
  threadgroup float sm[4][8];
  for (uint m = 0u; m < 4u; ++m) {
    float s = simd_sum(vs[m]);
    if (lane == 0u) sm[m][sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float t[4];
    for (uint m = 0u; m < 4u; ++m) {
      float acc = 0.0f;
      for (uint w = 0u; w < 8u; ++w) acc += sm[m][w];
      t[m] = acc;
    }
    const float denom = sqrt(max(0.0f, t[1]) * max(0.0f, t[2]));
    const float cos_g = (denom > 1e-18f) ? clamp(t[0] / denom, -1.0f, 1.0f) : 0.0f;
    const float rel_d = (t[2] > 1e-18f) ? (t[3] / t[2]) : 0.0f;
    out_global[0] = t[0];
    out_global[1] = t[1];
    out_global[2] = t[2];
    out_global[3] = t[3];
    out_global[4] = cos_g;
    out_global[5] = rel_d;
  }
}
)MSL");
}

#endif // MESH_PORT_STATS_H
