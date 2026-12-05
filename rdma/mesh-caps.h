#ifndef MESH_CAPS_H
#define MESH_CAPS_H

#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MG_TRANSPORT_AUTO        0u
#define MG_TRANSPORT_DB_GATHER   1u
#define MG_TRANSPORT_DIRECT_RING 2u

#define MESH_TILE_PLAN_AUTO      0u
#define MESH_TILE_PLAN_16x16_KS2 1u
#define MESH_TILE_PLAN_32x32_KS4 2u
#define MESH_TILE_PLAN_64x64_DB  3u

#define MESH_CAPS_MAX_RING_BUDGET 1024u
#define MESH_CAPS_MAX_STRIP_CANDS 20u

#define MESH_BF16_PATH_GEMV_SUBWARP 0u
#define MESH_BF16_PATH_SMALL_M_SIMD 1u
#define MESH_BF16_PATH_NAX_32       2u
#define MESH_BF16_PATH_NAX_64       3u
#define MESH_BF16_PATH_NAX_128      4u

#define MESH_BWD_GENERIC            0u
#define MESH_BWD_NAX_32_KS1         1u
#define MESH_BWD_NAX_64_OR_KS4      2u

#define MESH_MOE_ROUTER_FUSED_M1       0u
#define MESH_MOE_ROUTER_GEMV_TILED     1u
#define MESH_MOE_ROUTER_WIDE_SIMD      2u
#define MESH_MOE_ROUTER_INDIRECT_BATCH 3u

struct mesh_dma_caps {
  uint32_t page_bytes;         /* MESH_PAGE_BYTES (4096) */
  uint32_t bulk_stride_pages;  /* BULK8 contiguous extent (8) */
  uint32_t direct_ring_slots;  /* MESH_DIRECT_SLOTS (1024) */
  uint32_t gpu_ring_slots;     /* MESH_GPU_RING_SLOTS (1024) */
  uint32_t gen_slots;          /* pipelined CB generations (kGenSlots) */
  uint32_t desc_flush_entries; /* MESH_DESC_FLUSH (240) */
  uint32_t max_wrs_per_desc;   /* max signaled WR batch per desc page (30) */
  uint32_t lane_wr_depth;      /* per-port RDMA send-lane bulk8 WR credit depth */
  uint32_t max_row_strips;     /* counter_buf strip-arrival slot capacity (16) */
  float    hop_alpha_us;       /* per-hop RDMA wire latency (~3.5 us) */
  float    doorbell_alpha_us;  /* per-strip doorbell/push dispatch overhead (~1.2 us) */
  float    db_gather_alpha_us; /* host/switch DB_GATHER orchestration overhead (~8.0 us) */
  uint32_t gpu_cores;          /* physical GPU core count on local node */
  uint32_t gpu_sram_bytes;     /* usable threadgroup SRAM bytes per CU */
};

struct mesh_link_summary {
  uint32_t n_peers;             /* distinct destination peers in this crossing */
  uint32_t n_direct_peers;      /* destination peers with a 1-hop direct link */
  uint32_t n_relayed_peers;     /* destination peers requiring >= 2 hops */
  uint32_t max_hop;             /* maximum hop distance to any destination peer (1 = clique) */
  float    min_hop_bw_gbs;      /* bottleneck bandwidth along single min-hop path (GB/s) */
  float    multipath_bw_gbs;    /* aggregate disjoint-path max-flow bandwidth (GB/s) */
  uint32_t extra_mp_hops;       /* additional relay hops added when multipath is enabled */
  uint32_t active_direct_ports; /* active serving local ports carrying this crossing */
};

struct mesh_tile_plan {
  uint32_t tile_plan_id; /* 1: 16x16 ks2, 2: 32x32 ks4, 3: 64x64 db */
  uint32_t tile_m;
  uint32_t tile_n;
  uint32_t split_k;
  uint32_t n_sg;
  uint32_t sram_bytes;
  float    est_us;
};

struct mesh_crossing_spec {
  uint32_t pages_per_frame; /* F_c */
  uint32_t grid_x;          /* row-tile count ceil(M / tile_m) of producing op */
  uint32_t can_direct_ring; /* 1 iff structural preconditions hold for direct_rings */
  uint32_t can_strip;       /* 1 iff producing op supports row-strip streaming */
  float    compute_us;      /* estimated compute time T_comp(c) in us */
  struct mesh_link_summary link;
};

struct mesh_crossing_plan {
  uint32_t transport_mode; /* MG_TRANSPORT_DB_GATHER (1) or MG_TRANSPORT_DIRECT_RING (2) */
  uint32_t strip_count;    /* 1..max_row_strips */
  uint32_t multipath;      /* 0 or 1 */
  float    est_us;         /* minimized objective functional value in us */
};

struct mesh_tile_hw_geom {
  uint32_t tile_plan_id;
  uint32_t tile_m;
  uint32_t tile_n;
  uint32_t split_k;
  uint32_t n_sg;
  uint32_t sram_bytes;
  float    mma_ops_per_cycle_cu;
  float    inner_barriers_per_kb;
};

struct mesh_air_tile_cand {
  uint32_t bm;
  uint32_t bn;
  uint32_t ntg;
  float    est_us;
};

static inline float mesh_caps_unpack_ops_per_elem(uint32_t bpe) {
  if (bpe >= 16u) return 0.0f;
  if (bpe >= 8u) return 1.5f;
  return 4.5f;
}

static inline float mesh_caps_eval_air_tile_us(uint32_t gpu_cores, uint32_t sram_bytes,
                                               uint32_t M, uint32_t N, uint32_t K,
                                               uint32_t is_i8,
                                               uint32_t bm, uint32_t bn, uint32_t ntg) {
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  const uint32_t m_eff = M ? M : 1u;
  const uint32_t n_eff = N ? N : 1u;
  const uint32_t k_eff = K ? K : 64u;

  const uint32_t gx = (m_eff + bm - 1u) / bm;
  const uint32_t gy = (n_eff + bn - 1u) / bn;
  const uint64_t grid = (uint64_t)gx * (uint64_t)gy;

  const uint32_t nsg = (ntg >= 32u) ? (ntg / 32u) : 1u;
  const float eb = (is_i8 != 0u) ? 1.0f : 2.0f;

  const uint32_t tile_reg_bytes = bm * bn * 2u;
  uint32_t w_res_reg = sram / (tile_reg_bytes ? tile_reg_bytes : 1u);
  if (w_res_reg == 0u) w_res_reg = 1u;
  uint32_t w_res_sg = 16u / nsg;
  if (w_res_sg == 0u) w_res_sg = 1u;
  uint32_t w_res = (w_res_reg < w_res_sg) ? w_res_reg : w_res_sg;
  if (w_res > 8u) w_res = 8u;

  const uint64_t tgs_cu = (grid + (uint64_t)cores - 1u) / (uint64_t)cores;
  const uint32_t r_act = (tgs_cu < (uint64_t)w_res) ? (uint32_t)tgs_cu : w_res;
  const float active_sg = (float)(r_act * nsg);
  const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;

  const float occ_eff = active_sg / (active_sg + 1.0f);
  float sg_sat = (active_sg + 0.3f) * 0.5f;
  if (sg_sat > 1.0f) sg_sat = 1.0f;

  const float mma_cu = (is_i8 != 0u) ? 2300.0f : 1350.0f;
  const float l2_cu = 36.0f;
  const float dram_chip = (float)cores * 10.0f * f_core;

  const float flops_cu = (float)tgs_cu * 2.0f * (float)bm * (float)bn * (float)k_eff;
  const float l2_bytes_cu = (float)tgs_cu * (((float)(bm + bn) * (float)k_eff * eb) + 2.0f * (float)bm * (float)bn);
  const float dram_bytes_tot = ((float)m_eff * (float)k_eff + (float)n_eff * (float)k_eff) * eb
                             + (float)m_eff * (float)n_eff * 2.0f;

  const float t_mma = flops_cu / (mma_cu * sg_sat * occ_eff * 1000.0f);
  const float t_l2 = l2_bytes_cu / (l2_cu * occ_eff * 1000.0f);
  const float t_dram = dram_bytes_tot / (dram_chip * 1000.0f);

  float t_roof = t_mma;
  if (t_l2 > t_roof) t_roof = t_l2;
  if (t_dram > t_roof) t_roof = t_dram;
  return 2.0f + t_roof + 0.25f * t_l2 + 0.25f * (float)tgs_cu;
}

static inline void mesh_caps_rank_air_tiles(uint32_t gpu_cores, uint32_t sram_bytes,
                                            uint32_t M, uint32_t N, uint32_t K,
                                            uint32_t is_i8,
                                            struct mesh_air_tile_cand out_cands[4]) {
  static const uint32_t kTiles[4][3] = {
    { 128u, 64u, 128u },
    {  64u, 64u, 128u },
    {  32u, 64u,  64u },
    {  32u, 32u,  32u }
  };
  if (!out_cands) return;
  for (uint32_t i = 0u; i < 4u; ++i) {
    out_cands[i].bm = kTiles[i][0];
    out_cands[i].bn = kTiles[i][1];
    out_cands[i].ntg = kTiles[i][2];
    out_cands[i].est_us = mesh_caps_eval_air_tile_us(
        gpu_cores, sram_bytes, M, N, K, is_i8,
        kTiles[i][0], kTiles[i][1], kTiles[i][2]);
  }
  for (uint32_t i = 1u; i < 4u; ++i) {
    const struct mesh_air_tile_cand key = out_cands[i];
    uint32_t j = i;
    while (j > 0u && key.est_us < out_cands[j - 1u].est_us) {
      out_cands[j] = out_cands[j - 1u];
      --j;
    }
    out_cands[j] = key;
  }
}

static inline uint32_t mesh_caps_prefer_simd_gemv(uint32_t gpu_cores, uint32_t sram_bytes,
                                                  uint32_t M, uint32_t N, uint32_t K,
                                                  uint32_t bpe, uint32_t k_tile_align) {
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  const uint32_t m_eff = M ? M : 1u;
  const uint32_t n_eff = N ? N : 1u;
  const uint32_t k_eff = K ? K : 1u;
  const float bpe_f = bpe ? (float)bpe : 4.0f;
  const float unpack_ops = mesh_caps_unpack_ops_per_elem(bpe);

  const float alu_chip = (float)cores * 537.5f;
  const float mma_chip = (float)cores * 1350.0f;
  const float dram_chip = (float)cores * 10.0f;
  const float l2_chip = (float)cores * 36.0f;
  const float l2_bytes = (float)cores * 1200000.0f;

  const float w_bytes = (float)n_eff * (float)k_eff * (bpe_f * 0.125f);
  const float x_bytes = (float)m_eff * (float)k_eff * 2.0f;
  const float y_bytes = (float)m_eff * (float)n_eff * 2.0f;

  const uint32_t gemv_passes = (m_eff + 3u) / 4u;
  const uint32_t grid_gemv = (n_eff + 3u) / 4u;
  const float f_gemv = ((float)grid_gemv < (float)cores) ? ((float)grid_gemv / (float)cores) : 1.0f;
  const float l2_hit = (w_bytes > 1.0f && l2_bytes < w_bytes) ? (l2_bytes / w_bytes) : 1.0f;
  const float bw_reuse = dram_chip * (1.0f - l2_hit) + l2_chip * l2_hit;

  const float t_gemv_mem = (w_bytes + x_bytes + y_bytes) / (dram_chip * f_gemv * 1000.0f)
                         + ((float)(gemv_passes - 1u) * w_bytes) / (bw_reuse * f_gemv * 1000.0f);
  const float t_gemv_alu = (2.0f * (float)m_eff * (float)n_eff * (float)k_eff
                         + (float)gemv_passes * unpack_ops * (float)n_eff * (float)k_eff)
                         / (alu_chip * f_gemv * 1000.0f);
  const float t_gemv = (t_gemv_mem > t_gemv_alu) ? t_gemv_mem : t_gemv_alu;

  const uint32_t k_aligned = (k_tile_align == 0u || (k_eff % k_tile_align) == 0u) ? 1u : 0u;
  float t_nax;
  if (k_aligned != 0u) {
    const uint32_t m_d = 16u;
    const uint32_t n_d = 32u;
    const uint32_t m_tiles = (m_eff + m_d - 1u) / m_d;
    const uint32_t m_pad = m_tiles * m_d;
    const uint64_t grid_nax = (uint64_t)m_tiles * (uint64_t)((n_eff + n_d - 1u) / n_d);
    const float f_nax = ((float)grid_nax < (float)cores) ? ((float)grid_nax / (float)cores) : 1.0f;
    const uint32_t w_res_sram = (sram >= 16384u) ? (sram / 16384u) : 1u;
    const float sram_eff = (w_res_sram >= 2u) ? 1.0f : 0.85f;
    const float t_nax_mem = (w_bytes + x_bytes + y_bytes) / (dram_chip * f_nax * sram_eff * 1000.0f)
                          + ((float)(m_tiles - 1u) * w_bytes) / (bw_reuse * f_nax * sram_eff * 1000.0f);
    const float t_nax_unpack = ((float)m_tiles * (unpack_ops + 1.5f) * (float)n_eff * (float)k_eff)
                             / (alu_chip * f_nax * sram_eff * 1000.0f);
    const float t_nax_mma = (2.0f * (float)m_pad * (float)n_eff * (float)k_eff)
                          / (mma_chip * f_nax * sram_eff * 1000.0f);
    t_nax = t_nax_mem;
    if (t_nax_unpack > t_nax) t_nax = t_nax_unpack;
    if (t_nax_mma > t_nax) t_nax = t_nax_mma;
    t_nax += 0.8f;
  } else {
    const uint32_t m_d = 64u;
    const uint32_t n_d = 64u;
    const uint32_t m_tiles = (m_eff + m_d - 1u) / m_d;
    const uint32_t m_pad = m_tiles * m_d;
    const uint64_t grid_nax = (uint64_t)m_tiles * (uint64_t)((n_eff + n_d - 1u) / n_d);
    const float f_nax = ((float)grid_nax < (float)cores) ? ((float)grid_nax / (float)cores) : 1.0f;
    const float t_nax_mem = ((float)m_tiles * w_bytes + x_bytes + y_bytes) / (dram_chip * f_nax * 1000.0f);
    const float t_nax_unpack = ((float)m_tiles * (unpack_ops * 2.0f + 16.0f) * (float)n_eff * (float)k_eff)
                             / (alu_chip * f_nax * 1000.0f);
    const float t_nax_mma = (2.0f * (float)m_pad * (float)n_eff * (float)k_eff)
                          / (mma_chip * f_nax * 1000.0f);
    const uint64_t tgs_cu = (grid_nax + (uint64_t)cores - 1u) / (uint64_t)cores;
    const float t_bar = (float)tgs_cu * (float)((k_eff + 63u) / 64u) * 0.08f;
    t_nax = t_nax_mem;
    if (t_nax_unpack > t_nax) t_nax = t_nax_unpack;
    if (t_nax_mma > t_nax) t_nax = t_nax_mma;
    t_nax += t_bar + 2.0f;
  }
  return (t_gemv < t_nax) ? 1u : 0u;
}

static inline uint32_t mesh_caps_solve_gemv_sgs(uint32_t gpu_cores, uint32_t N, uint32_t rows_per_sg) {
  static const uint32_t kSgs[3] = { 1u, 2u, 4u };
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t rps = rows_per_sg ? rows_per_sg : 1u;
  const uint32_t n_eff = N ? N : 1u;
  uint32_t best_sg = 2u;
  float best_cost = INFINITY;

  for (uint32_t i = 0u; i < 3u; ++i) {
    const uint32_t sg = kSgs[i];
    const uint32_t rows_tg = sg * rps;
    const uint64_t grid = (uint64_t)((n_eff + rows_tg - 1u) / rows_tg);
    uint32_t max_tgs_cu = 16u / sg;
    if (max_tgs_cu > 8u) max_tgs_cu = 8u;
    const uint64_t tgs_cu = (grid + (uint64_t)cores - 1u) / (uint64_t)cores;
    const float avg_tgs = (float)grid / (float)cores;
    const float res_tgs = (avg_tgs < (float)max_tgs_cu) ? avg_tgs : (float)max_tgs_cu;
    const float r_eff = res_tgs * (float)sg;
    const float eff = r_eff / (r_eff + 4.0f);
    const float cost = ((float)tgs_cu * (float)rows_tg + 0.5f * (float)rows_tg) / eff + 0.15f * (float)tgs_cu;
    if (cost < best_cost) {
      best_cost = cost;
      best_sg = sg;
    }
  }
  return best_sg;
}

static inline uint32_t mesh_caps_solve_nax_tile_m(uint32_t gpu_cores, uint32_t sram_bytes,
                                                  uint32_t M, uint32_t N, uint32_t K,
                                                  uint32_t bpe,
                                                  uint32_t allow_16, uint32_t allow_32, uint32_t allow_64) {
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  const uint32_t m_eff = M ? M : 1u;
  const uint32_t n_eff = N ? N : 1u;
  const uint32_t k_eff = K ? K : 64u;
  const float bpe_f = bpe ? (float)bpe : 4.0f;
  const uint32_t is_i8_direct = (bpe == 8u && allow_16 == 0u) ? 1u : 0u;
  const float unpack_ops = (is_i8_direct != 0u) ? 0.0f : mesh_caps_unpack_ops_per_elem(bpe);

  const uint32_t allowed[3] = { allow_16, allow_32, allow_64 };
  const uint32_t tms[3]     = { 16u, 32u, 64u };
  const uint32_t tns[3]     = { 32u, 32u, 64u };
  const uint32_t kss[3]     = {  4u,  4u,  1u };
  const uint32_t sbs[3]     = { 16384u, 16384u, (is_i8_direct != 0u) ? 512u : 8192u };
  const float mma_sc[3]     = { 0.75f, 1.0f, 1.0f };
  const float ibars[3]      = { 0.0f, 0.0f, (is_i8_direct != 0u) ? 0.125f : 1.0f };

  const float mma_cu = (is_i8_direct != 0u) ? 2300.0f : 1350.0f;
  const float alu_cu = 537.5f;
  const float l2_cu = 36.0f;
  const float sram_b_us = 256.0f * 1.4f * 1000.0f;
  const float bar_us = 0.04f;
  const float x_eb = (is_i8_direct != 0u) ? 1.0f : 2.0f;

  uint32_t best_tm = (allow_32 != 0u) ? 32u : ((allow_64 != 0u) ? 64u : 16u);
  float best_us = INFINITY;

  for (uint32_t i = 0u; i < 3u; ++i) {
    if (allowed[i] == 0u) continue;
    const uint32_t tm = tms[i];
    const uint32_t tn = tns[i];
    const uint32_t ks = kss[i];
    const uint32_t sb = sbs[i];
    if (sb > sram && isfinite(best_us)) continue;

    const uint32_t gx = (m_eff + tm - 1u) / tm;
    const uint32_t gy = (n_eff + tn - 1u) / tn;
    const uint64_t grid = (uint64_t)gx * (uint64_t)gy;

    uint32_t w_res = sram / (sb ? sb : 1u);
    if (w_res == 0u) w_res = 1u;
    if (w_res > 4u) w_res = 4u;
    const uint64_t tgs_cu = (grid + (uint64_t)cores - 1u) / (uint64_t)cores;
    const uint32_t r_act = (tgs_cu < (uint64_t)w_res) ? (uint32_t)tgs_cu : w_res;

    const float avg_tgs = (float)grid / (float)cores;
    const float eff_tgs = (avg_tgs < (float)w_res) ? avg_tgs : (float)w_res;
    const float mlp = eff_tgs * sqrtf((float)ks);
    const float occ_eff = mlp / (mlp + 2.0f);

    const uint32_t kb_tot = (k_eff + 63u) / 64u;
    const uint32_t kb_sg = (kb_tot + ks - 1u) / ks;
    const float k_pad = (float)(kb_sg * ks * 64u);

    const float t_mma = (2.0f * (float)tm * (float)tn * k_pad) / (mma_cu * mma_sc[i] * 1000.0f);
    const float w_b = (float)tn * (float)k_eff * (bpe_f * 0.125f);
    const float x_b = (float)tm * (float)k_eff * x_eb;
    const float y_b = (float)tm * (float)tn * 2.0f;
    const float t_mem = (w_b + x_b + y_b) / (l2_cu * 1000.0f);
    const float t_unp = ((float)tn * k_pad * unpack_ops) / (alu_cu * 1000.0f);

    float t_roof = t_mma;
    if (t_mem > t_roof) t_roof = t_mem;
    if (t_unp > t_roof) t_roof = t_unp;

    const float bar_div = ((float)r_act * 0.5f > 1.0f) ? ((float)r_act * 0.5f) : 1.0f;
    const float t_bar = (ibars[i] * (float)kb_tot * bar_us) / bar_div;
    const float t_ks = (ks > 1u) ? (2.0f * bar_us + (3.0f * (float)tm * (float)tn * 4.0f) / sram_b_us) : 0.0f;
    const float est = 2.0f + (float)tgs_cu * ((t_roof / occ_eff) + t_bar + t_ks);
    if (est < best_us) {
      best_us = est;
      best_tm = tm;
    }
  }
  return best_tm;
}

static inline struct mesh_tile_hw_geom mesh_caps_tile_geom(uint32_t idx) {
  static const struct mesh_tile_hw_geom kGeoms[3] = {
    /* 1: mg_wcodec_stream_lut_i8_nax_16_ks2: sm_w[2][16*64] + sm_red[2][16*16]*4 + lut + scales */
    { MESH_TILE_PLAN_16x16_KS2, 16u, 16u, 2u, 2u, 4288u,  512.0f,  0.0f },
    /* 2: mg_wcodec_stream_lut_i8_nax_32_ks4: sm_w[4][32*64] + sm_red[4][32*32]*4 + lut + scales */
    { MESH_TILE_PLAN_32x32_KS4, 32u, 32u, 4u, 4u, 24896u, 2048.0f, 0.0f },
    /* 3: mg_wcodec_stream_lut_i8_nax_64:     sm_w[2][64*64] + lut + scales */
    { MESH_TILE_PLAN_64x64_DB,  64u, 64u, 1u, 4u, 8768u,  2048.0f, 1.0f }
  };
  return kGeoms[idx < 3u ? idx : 2u];
}

static inline float mesh_caps_eval_tile_us(const struct mesh_tile_hw_geom *g,
                                           uint32_t gpu_cores, uint32_t sram_bytes,
                                           uint32_t M, uint32_t N, uint32_t K, uint32_t b_bits) {
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  const uint32_t m_eff = M ? M : 1u;
  const uint32_t n_eff = N ? N : 1u;
  const uint32_t k_eff_in = K ? K : 64u;

  const uint32_t gx = (m_eff + g->tile_m - 1u) / g->tile_m;
  const uint32_t gy = (n_eff + g->tile_n - 1u) / g->tile_n;
  const uint64_t grid = (uint64_t)gx * (uint64_t)gy;

  uint32_t w_res_sram = sram / g->sram_bytes;
  uint32_t w_res_sg = 16u / g->n_sg;
  uint32_t w_res = w_res_sram < w_res_sg ? w_res_sram : w_res_sg;
  if (w_res > 8u) w_res = 8u;
  if (w_res == 0u) w_res = 1u;

  const uint64_t wave_cap = (uint64_t)cores * (uint64_t)w_res;
  const uint64_t waves = (grid + wave_cap - 1u) / wave_cap;
  const uint64_t tgs_cu = (grid + (uint64_t)cores - 1u) / (uint64_t)cores;
  const uint32_t r_act = (tgs_cu < (uint64_t)w_res) ? (uint32_t)tgs_cu : w_res;
  (void)waves;

  const uint32_t kb_total = (k_eff_in + 63u) / 64u;
  const uint32_t kb_sg = (kb_total + g->split_k - 1u) / g->split_k;
  const float k_padded = (float)(kb_sg * g->split_k * 64u);

  const float cu_ghz = 1.4f;
  const float dram_gbs_cu = 10.0f;
  const float alu_ops_cyc_cu = 512.0f;
  const float sram_b_cyc_cu = 256.0f;
  const float barrier_us = 0.04f;
  const float launch_alpha_us = 2.0f;

  const float tm = (float)g->tile_m;
  const float tn = (float)g->tile_n;
  const float nsg = (float)g->n_sg;
  const float ks = (float)g->split_k;

  const float t_mma = (2.0f * tm * tn * k_padded) / (g->mma_ops_per_cycle_cu * cu_ghz * 1000.0f);
  const float w_bytes = (tn * (float)k_eff_in * (float)b_bits) * 0.125f;
  const float x_bytes = tm * (float)k_eff_in;
  const float y_bytes = tm * tn * 2.0f;
  const float t_dram = (w_bytes + x_bytes + y_bytes) / (dram_gbs_cu * 1000.0f);
  const float has_lut = (b_bits != 0u) ? 1.0f : 0.0f;
  const float t_unpack = has_lut * (tn * k_padded * 2.0f) /
                         (alu_ops_cyc_cu * (nsg * 0.25f) * cu_ghz * 1000.0f);
  const float t_bar = g->inner_barriers_per_kb * (float)kb_total * barrier_us;
  const float has_ks_red = (g->split_k > 1u) ? 1.0f : 0.0f;
  const float t_ks_red = has_ks_red *
                         (barrier_us + (2.0f * ks * tm * tn * 4.0f) / (sram_b_cyc_cu * cu_ghz * 1000.0f));

  float t_roof = t_mma;
  if (t_dram > t_roof) t_roof = t_dram;
  if (t_unpack > t_roof) t_roof = t_unpack;

  float tile_us = t_roof + t_bar + t_ks_red;
  if (r_act > 1u) {
    tile_us /= (1.0f + 0.12f * (float)(r_act - 1u));
  }
  return launch_alpha_us + (float)tgs_cu * tile_us;
}

static inline struct mesh_tile_plan mesh_caps_tile_plan_for_id(uint32_t tile_plan_id,
                                                               uint32_t gpu_cores, uint32_t sram_bytes,
                                                               uint32_t M, uint32_t N, uint32_t K,
                                                               uint32_t b_bits) {
  const uint32_t idx = (tile_plan_id >= 1u && tile_plan_id <= 3u) ? (tile_plan_id - 1u) : 2u;
  const struct mesh_tile_hw_geom g = mesh_caps_tile_geom(idx);
  struct mesh_tile_plan out;
  out.tile_plan_id = g.tile_plan_id;
  out.tile_m = g.tile_m;
  out.tile_n = g.tile_n;
  out.split_k = g.split_k;
  out.n_sg = g.n_sg;
  out.sram_bytes = g.sram_bytes;
  out.est_us = mesh_caps_eval_tile_us(&g, gpu_cores, sram_bytes, M, N, K, b_bits);
  return out;
}

static inline struct mesh_tile_plan mesh_caps_solve_tile_plan(uint32_t gpu_cores, uint32_t sram_bytes,
                                                              uint32_t M, uint32_t N, uint32_t K,
                                                              uint32_t b_bits) {
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  struct mesh_tile_plan best;
  best.tile_plan_id = MESH_TILE_PLAN_64x64_DB;
  best.tile_m = 64u;
  best.tile_n = 64u;
  best.split_k = 1u;
  best.n_sg = 4u;
  best.sram_bytes = 8768u;
  best.est_us = INFINITY;

  for (uint32_t i = 0u; i < 3u; ++i) {
    const struct mesh_tile_hw_geom g = mesh_caps_tile_geom(i);
    if (g.sram_bytes > sram) continue;
    const float est = mesh_caps_eval_tile_us(&g, gpu_cores, sram, M, N, K, b_bits);
    if (est < best.est_us) {
      best.tile_plan_id = g.tile_plan_id;
      best.tile_m = g.tile_m;
      best.tile_n = g.tile_n;
      best.split_k = g.split_k;
      best.n_sg = g.n_sg;
      best.sram_bytes = g.sram_bytes;
      best.est_us = est;
    }
  }
  return best;
}

static inline float mesh_caps_wire_us(const struct mesh_dma_caps *caps,
                                      const struct mesh_link_summary *link,
                                      uint32_t pages, uint32_t multipath) {
  if (!caps || !link || pages == 0u || link->n_peers == 0u) return 0.0f;
  const float bytes = (float)pages * (float)(caps->page_bytes ? caps->page_bytes : 4096u);
  const float h_min = (float)(link->max_hop ? link->max_hop : 1u);
  const float hop_alpha = caps->hop_alpha_us;
  const float bw_mh = (link->min_hop_bw_gbs > 0.05f) ? link->min_hop_bw_gbs : 4.74f;
  const float bw_mp = (link->multipath_bw_gbs > 0.05f) ? link->multipath_bw_gbs : bw_mh;
  if (multipath != 0u) {
    return (h_min + (float)link->extra_mp_hops) * hop_alpha + bytes / (bw_mp * 1000.0f);
  }
  return h_min * hop_alpha + bytes / (bw_mh * 1000.0f);
}

static inline uint32_t mesh_caps_solve_multipath(const struct mesh_dma_caps *caps,
                                                 const struct mesh_link_summary *link,
                                                 uint32_t strip_pages) {
  if (!caps || !link || strip_pages == 0u || link->n_peers == 0u) return 0u;
  if (link->multipath_bw_gbs <= link->min_hop_bw_gbs) return 0u;
  const float t_minhop = mesh_caps_wire_us(caps, link, strip_pages, 0u);
  const float t_mp = mesh_caps_wire_us(caps, link, strip_pages, 1u);
  return (t_mp < t_minhop) ? 1u : 0u;
}

static inline int mesh_caps_verify_crossing_plan(const struct mesh_dma_caps *caps,
                                                 const struct mesh_crossing_spec *spec,
                                                 const struct mesh_crossing_plan *plan,
                                                 uint32_t graph_total_direct_pushes) {
  if (!caps || !spec || !plan) return -EINVAL;
  if (plan->multipath > 1u) return -EINVAL;
  if (plan->transport_mode == MG_TRANSPORT_DB_GATHER) {
    if (plan->strip_count > 1u) return -EINVAL;
    return 0;
  }
  if (plan->transport_mode != MG_TRANSPORT_DIRECT_RING) return -EINVAL;
  if (spec->can_direct_ring == 0u) return -EINVAL;

  const uint32_t s = (plan->strip_count == 0u) ? 1u : plan->strip_count;
  const uint32_t max_s = caps->max_row_strips ? caps->max_row_strips : 16u;
  if (s > max_s) return -EINVAL;

  /* Certificate 1: Ring-slot conservation across all in-flight generations. */
  const uint32_t gen_slots = caps->gen_slots ? caps->gen_slots : 1u;
  const uint32_t pushes = (graph_total_direct_pushes >= s) ? graph_total_direct_pushes : s;
  if ((uint64_t)gen_slots * (uint64_t)pushes >= (uint64_t)caps->direct_ring_slots) {
    return -EINVAL;
  }

  /* Certificate 3: Exact tile and bulk8 divisibility for multi-strip streaming. */
  const uint32_t bulk_stride = caps->bulk_stride_pages ? caps->bulk_stride_pages : 8u;
  const uint32_t ppf = spec->pages_per_frame;
  if (s > 1u) {
    if (spec->can_strip == 0u) return -EINVAL;
    if (spec->grid_x < s || (spec->grid_x % s) != 0u) return -EINVAL;
    if (ppf == 0u || (ppf % s) != 0u) return -EINVAL;
    if (((ppf / s) % bulk_stride) != 0u) return -EINVAL;
  }

  /* Certificate 2: Direct-clique or credit-safe RDMA send-lane WR depth. */
  const uint32_t f_s = (s > 1u) ? (ppf / s) : ppf;
  const uint32_t n_peers = spec->link.n_peers ? spec->link.n_peers : 1u;
  const uint32_t chunks_per_peer = (f_s + bulk_stride - 1u) / bulk_stride;
  const uint32_t total_wrs_per_strip = chunks_per_peer * n_peers;
  if (spec->link.max_hop > 1u) {
    const uint32_t rel = spec->link.n_relayed_peers > 0u ? spec->link.n_relayed_peers : 1u;
    const uint32_t wr_budget = caps->lane_wr_depth / (gen_slots * rel);
    if (total_wrs_per_strip > wr_budget) return -EINVAL;
  } else {
    const uint32_t ports = spec->link.active_direct_ports ? spec->link.active_direct_ports : 1u;
    const uint32_t wrs_per_port = (total_wrs_per_strip + ports - 1u) / ports;
    if (wrs_per_port > caps->lane_wr_depth) return -EINVAL;
  }
  return 0;
}

static inline float mesh_caps_crossing_est_us(const struct mesh_dma_caps *caps,
                                              const struct mesh_crossing_spec *spec,
                                              const struct mesh_crossing_plan *plan) {
  const float t_comp = spec->compute_us;
  if (plan->transport_mode == MG_TRANSPORT_DB_GATHER) {
    const uint32_t db_mp = (spec->link.multipath_bw_gbs > spec->link.min_hop_bw_gbs) ? 1u : 0u;
    const float t_wire = mesh_caps_wire_us(caps, &spec->link, spec->pages_per_frame, db_mp);
    return t_comp + t_wire + caps->db_gather_alpha_us;
  }
  const uint32_t s = (plan->strip_count == 0u) ? 1u : plan->strip_count;
  const float t_wire = mesh_caps_wire_us(caps, &spec->link, spec->pages_per_frame, plan->multipath);
  const float min_cw = (t_comp < t_wire) ? t_comp : t_wire;
  const float overlap = (s > 1u) ? (((float)(s - 1u) / (float)s) * min_cw) : 0.0f;
  return t_comp + t_wire + (float)s * caps->doorbell_alpha_us - overlap;
}

static inline int mesh_caps_solve_graph_transport(const struct mesh_dma_caps *caps,
                                                  const struct mesh_crossing_spec *specs,
                                                  const struct mesh_crossing_plan *pinned,
                                                  uint32_t n_crossings,
                                                  struct mesh_crossing_plan *out_plans) {
  if (n_crossings == 0u) return 0;
  if (!caps || !specs || !out_plans) return -EINVAL;

  const uint32_t gen_slots = caps->gen_slots ? caps->gen_slots : 1u;
  uint32_t r_budget = (caps->direct_ring_slots > 1u)
                          ? ((caps->direct_ring_slots - 1u) / gen_slots)
                          : 0u;
  if (r_budget > MESH_CAPS_MAX_RING_BUDGET) r_budget = MESH_CAPS_MAX_RING_BUDGET;
  const uint32_t max_s = caps->max_row_strips ? caps->max_row_strips : 16u;
  const uint32_t stride = r_budget + 1u;

  struct mesh_crossing_plan *cand_buf = (struct mesh_crossing_plan *)malloc(
      (size_t)n_crossings * MESH_CAPS_MAX_STRIP_CANDS * sizeof(*cand_buf));
  uint32_t *cand_cnt = (uint32_t *)malloc((size_t)n_crossings * sizeof(*cand_cnt));
  int32_t *choice = (int32_t *)malloc((size_t)n_crossings * (size_t)stride * sizeof(*choice));
  float *dp_cur = (float *)malloc((size_t)stride * sizeof(*dp_cur));
  float *dp_nxt = (float *)malloc((size_t)stride * sizeof(*dp_nxt));
  if (!cand_buf || !cand_cnt || !choice || !dp_cur || !dp_nxt) {
    free(cand_buf); free(cand_cnt); free(choice); free(dp_cur); free(dp_nxt);
    return -ENOMEM;
  }

  dp_cur[0] = 0.0f;
  for (uint32_t r = 1u; r <= r_budget; ++r) dp_cur[r] = INFINITY;

  int rc = 0;
  for (uint32_t c = 0u; c < n_crossings; ++c) {
    struct mesh_crossing_plan *cands = cand_buf + (size_t)c * MESH_CAPS_MAX_STRIP_CANDS;
    uint32_t nc = 0u;
    const int is_pinned = (pinned && pinned[c].transport_mode != MG_TRANSPORT_AUTO);

    if (is_pinned) {
      struct mesh_crossing_plan p = pinned[c];
      if (p.transport_mode == MG_TRANSPORT_DB_GATHER) {
        if (p.strip_count == 0u) p.strip_count = 1u;
      } else if (p.transport_mode == MG_TRANSPORT_DIRECT_RING) {
        if (p.strip_count == 0u) p.strip_count = 1u;
      }
      const uint32_t w = (p.transport_mode == MG_TRANSPORT_DIRECT_RING) ? p.strip_count : 0u;
      if (mesh_caps_verify_crossing_plan(caps, &specs[c], &p, w) != 0) {
        rc = -EINVAL;
        break;
      }
      p.est_us = mesh_caps_crossing_est_us(caps, &specs[c], &p);
      cands[nc++] = p;
    } else {
      struct mesh_crossing_plan db;
      db.transport_mode = MG_TRANSPORT_DB_GATHER;
      db.strip_count = 1u;
      db.multipath = 0u;
      db.est_us = mesh_caps_crossing_est_us(caps, &specs[c], &db);
      cands[nc++] = db;

      const uint32_t s_cap = (max_s < (MESH_CAPS_MAX_STRIP_CANDS - 1u))
                                 ? max_s
                                 : (MESH_CAPS_MAX_STRIP_CANDS - 1u);
      for (uint32_t s = 1u; s <= s_cap; ++s) {
        const uint32_t sp = (s > 1u && specs[c].pages_per_frame > 0u)
                                ? (specs[c].pages_per_frame / s)
                                : specs[c].pages_per_frame;
        struct mesh_crossing_plan dr;
        dr.transport_mode = MG_TRANSPORT_DIRECT_RING;
        dr.strip_count = s;
        dr.multipath = mesh_caps_solve_multipath(caps, &specs[c].link, sp);
        dr.est_us = 0.0f;
        if (mesh_caps_verify_crossing_plan(caps, &specs[c], &dr, s) == 0) {
          dr.est_us = mesh_caps_crossing_est_us(caps, &specs[c], &dr);
          cands[nc++] = dr;
        }
      }
    }
    cand_cnt[c] = nc;

    for (uint32_t r = 0u; r <= r_budget; ++r) {
      dp_nxt[r] = INFINITY;
      choice[(size_t)c * stride + r] = -1;
    }
    for (uint32_t k = 0u; k < nc; ++k) {
      const uint32_t w = (cands[k].transport_mode == MG_TRANSPORT_DIRECT_RING) ? cands[k].strip_count : 0u;
      const float cost = cands[k].est_us;
      for (uint32_t r = w; r <= r_budget; ++r) {
        const float prev = dp_cur[r - w];
        if (!isfinite(prev)) continue;
        const float tot = prev + cost;
        if (tot < dp_nxt[r]) {
          dp_nxt[r] = tot;
          choice[(size_t)c * stride + r] = (int32_t)k;
        }
      }
    }
    float *tmp = dp_cur;
    dp_cur = dp_nxt;
    dp_nxt = tmp;
  }

  if (rc == 0) {
    uint32_t best_r = 0u;
    float best_val = INFINITY;
    for (uint32_t r = 0u; r <= r_budget; ++r) {
      if (dp_cur[r] < best_val) {
        best_val = dp_cur[r];
        best_r = r;
      }
    }
    if (!isfinite(best_val)) {
      rc = -EINVAL;
    } else {
      uint32_t r = best_r;
      for (uint32_t i = n_crossings; i > 0u; --i) {
        const uint32_t c = i - 1u;
        const int32_t idx = choice[(size_t)c * stride + r];
        if (idx < 0 || (uint32_t)idx >= cand_cnt[c]) {
          rc = -EINVAL;
          break;
        }
        const struct mesh_crossing_plan chosen = cand_buf[(size_t)c * MESH_CAPS_MAX_STRIP_CANDS + (uint32_t)idx];
        out_plans[c] = chosen;
        const uint32_t w = (chosen.transport_mode == MG_TRANSPORT_DIRECT_RING) ? chosen.strip_count : 0u;
        r -= w;
      }
    }
  }

  if (rc == 0) {
    uint32_t total_pushes = 0u;
    for (uint32_t c = 0u; c < n_crossings; ++c) {
      if (out_plans[c].transport_mode == MG_TRANSPORT_DIRECT_RING) {
        total_pushes += (out_plans[c].strip_count ? out_plans[c].strip_count : 1u);
      }
    }
    for (uint32_t c = 0u; c < n_crossings; ++c) {
      if (mesh_caps_verify_crossing_plan(caps, &specs[c], &out_plans[c], total_pushes) != 0) {
        rc = -EINVAL;
        break;
      }
    }
  }

  free(cand_buf);
  free(cand_cnt);
  free(choice);
  free(dp_cur);
  free(dp_nxt);
  return rc;
}

static inline float mesh_caps_eval_bf16_nax_us(uint32_t gpu_cores, uint32_t sram_bytes,
                                               uint32_t M, uint32_t N, uint32_t K,
                                               uint32_t bm, uint32_t bn, uint32_t ks,
                                               uint32_t nsg, uint32_t sram_req) {
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  if (sram_req > sram) return INFINITY;

  const uint32_t m_eff = M ? M : 1u;
  const uint32_t n_eff = N ? N : 1u;
  const uint32_t k_eff = K ? K : 64u;
  const uint32_t ks_eff = ks ? ks : 1u;
  const uint32_t nsg_eff = nsg ? nsg : 1u;

  const uint32_t gx = (m_eff + bm - 1u) / bm;
  const uint32_t gy = (n_eff + bn - 1u) / bn;
  const uint64_t grid = (uint64_t)gx * (uint64_t)gy;
  const uint32_t m_pad = gx * bm;
  const uint32_t n_pad = gy * bn;

  uint32_t w_res_sram = (sram_req > 0u) ? (sram / sram_req) : 8u;
  if (w_res_sram == 0u) w_res_sram = 1u;
  uint32_t w_res_sg = 16u / nsg_eff;
  if (w_res_sg == 0u) w_res_sg = 1u;
  uint32_t w_res = (w_res_sram < w_res_sg) ? w_res_sram : w_res_sg;
  if (w_res > 8u) w_res = 8u;

  const uint64_t tgs_cu = (grid + (uint64_t)cores - 1u) / (uint64_t)cores;
  const uint32_t r_act = (tgs_cu < (uint64_t)w_res) ? (uint32_t)tgs_cu : w_res;
  const float active_sg = (float)(r_act * nsg_eff);
  const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;

  const float occ_eff = active_sg / (active_sg + 1.5f);
  float sg_sat = (active_sg + 0.5f) * 0.25f;
  if (sg_sat > 1.0f) sg_sat = 1.0f;

  const float mma_cu = 1350.0f;
  const float l2_cu = 36.0f;
  const float dram_chip = (float)cores * 10.0f;
  const float l2_chip = (float)cores * l2_cu;
  const float l2_bytes = (float)cores * 1200000.0f;
  const float sram_b_us = 256.0f * 1.4f * 1000.0f;
  const float bar_us = 0.04f;

  const uint32_t kb_tot = (k_eff + 63u) / 64u;
  const uint32_t kb_sg = (kb_tot + ks_eff - 1u) / ks_eff;
  const float k_pad = (float)(kb_sg * ks_eff * 64u);

  const float w_bytes = (float)n_eff * (float)k_eff * 2.0f;
  const float x_bytes = (float)m_eff * (float)k_eff * 2.0f;
  const float y_bytes = (float)m_eff * (float)n_eff * 2.0f;
  const float l2_hit = (w_bytes > 1.0f && l2_bytes < w_bytes) ? (l2_bytes / w_bytes) : 1.0f;
  const float bw_reuse = dram_chip * (1.0f - l2_hit) + l2_chip * l2_hit;

  const float flops_tot = 2.0f * (float)m_pad * (float)n_pad * k_pad;
  const float t_mma = flops_tot / ((float)cores * mma_cu * f_core * sg_sat * occ_eff * 1000.0f);
  const float l2_bytes_tot = (float)grid * (((float)(bm + bn) * (float)k_eff * 2.0f) + ((float)bm * (float)bn * 2.0f));
  const float t_l2 = l2_bytes_tot / ((float)cores * l2_cu * f_core * occ_eff * 1000.0f);
  const float t_dram = (w_bytes + x_bytes + y_bytes) / (dram_chip * f_core * 1000.0f)
                     + ((float)(gx - 1u) * w_bytes) / (bw_reuse * f_core * 1000.0f);
  const float t_ks = (ks_eff > 1u)
                         ? ((float)tgs_cu * (2.0f * bar_us + (2.0f * (float)(ks_eff - 1u) * (float)bm * (float)bn * 4.0f) / sram_b_us))
                         : 0.0f;

  float t_roof = t_mma;
  if (t_l2 > t_roof) t_roof = t_l2;
  if (t_dram > t_roof) t_roof = t_dram;
  return 2.0f + t_roof + 0.15f * t_l2 + t_ks;
}

static inline uint32_t mesh_caps_prefer_smallk_subwarp(uint32_t gpu_cores,
                                                       uint32_t M, uint32_t N, uint32_t K) {
  if (K == 0u || (K & 3u) != 0u) return 0u;
  if ((K % 32u) != 0u) return 1u;

  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t m_eff = M ? M : 1u;
  const uint32_t n_eff = N ? N : 1u;

  const float alu_chip = (float)cores * 358.0f;
  const float dram_chip = (float)cores * 10.0f;
  const float l2_chip = (float)cores * 36.0f;
  const float l2_bytes = (float)cores * 1200000.0f;
  const float w_bytes = (float)n_eff * (float)K * 2.0f;
  const float l2_hit = (w_bytes > 1.0f && l2_bytes < w_bytes) ? (l2_bytes / w_bytes) : 1.0f;
  const float bw_reuse = dram_chip * (1.0f - l2_hit) + l2_chip * l2_hit;

  const uint32_t iters_sk = (K + 31u) / 32u;
  const float util_sk = (K < 32u) ? ((float)K / 32.0f) : 1.0f;
  const uint64_t grid_sk = (uint64_t)((n_eff + 15u) / 16u) * (uint64_t)m_eff;
  const float f_sk = ((float)grid_sk < (float)cores) ? ((float)grid_sk / (float)cores) : 1.0f;
  const float row_cl = (float)K / 64.0f;
  const float burst_sk = 0.85f + 0.15f / ((row_cl > 1.0f) ? row_cl : 1.0f);
  const float t_sk_mem = w_bytes / (dram_chip * burst_sk * f_sk * 1000.0f)
                       + ((float)(m_eff - 1u) * w_bytes) / (bw_reuse * f_sk * 1000.0f);
  const float t_sk_alu = (2.0f * (float)m_eff * (float)n_eff * (float)(iters_sk * 32u))
                       / (alu_chip * f_sk * util_sk * 1000.0f);
  const float t_sk = ((t_sk_mem > t_sk_alu) ? t_sk_mem : t_sk_alu) + 0.06f;

  if (m_eff != 1u && m_eff != 2u) return 1u;
  const uint32_t iters_tr = (K + 127u) / 128u;
  const float util_tr = (K < 128u) ? ((float)K / 128.0f) : 1.0f;
  const uint64_t grid_tr = (uint64_t)((n_eff + 3u) / 4u);
  const float f_tr = ((float)grid_tr < (float)cores) ? ((float)grid_tr / (float)cores) : 1.0f;
  const float t_tr_mem = w_bytes / (dram_chip * f_tr * 1000.0f);
  const float t_tr_alu = (2.0f * (float)m_eff * (float)n_eff * (float)(iters_tr * 128u))
                       / (alu_chip * f_tr * util_tr * 1000.0f);
  const float t_tr = ((t_tr_mem > t_tr_alu) ? t_tr_mem : t_tr_alu) + 0.14f;
  return (t_sk < t_tr) ? 1u : 0u;
}

static inline uint32_t mesh_caps_solve_bf16_linear_path(uint32_t gpu_cores, uint32_t sram_bytes,
                                                        uint32_t M, uint32_t N, uint32_t K,
                                                        uint32_t inline_pub) {
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  const uint32_t m_eff = M ? M : 1u;
  const uint32_t n_eff = N ? N : 1u;
  const uint32_t k_eff = K ? K : 64u;

  const float alu_chip = (float)cores * 358.0f;
  const float dram_chip = (float)cores * 10.0f;
  const float l2_chip = (float)cores * 36.0f;
  const float l2_bytes = (float)cores * 1200000.0f;
  const float w_bytes = (float)n_eff * (float)k_eff * 2.0f;
  const float x_bytes = (float)m_eff * (float)k_eff * 2.0f;
  const float y_bytes = (float)m_eff * (float)n_eff * 2.0f;
  const float l2_hit = (w_bytes > 1.0f && l2_bytes < w_bytes) ? (l2_bytes / w_bytes) : 1.0f;
  const float bw_reuse = dram_chip * (1.0f - l2_hit) + l2_chip * l2_hit;

  float cost[5];
  for (uint32_t i = 0u; i < 5u; ++i) cost[i] = INFINITY;

  /* 0: GEMV_SUBWARP (tiled_rows for structural B in {1,2}, else subwarp small-K when !inline_pub) */
  if (m_eff == 1u || m_eff == 2u) {
    const uint64_t grid = (uint64_t)((n_eff + 3u) / 4u);
    const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;
    const float t_mem = (w_bytes + x_bytes + y_bytes) / (dram_chip * f_core * 1000.0f);
    const float t_alu = (2.0f * (float)m_eff * (float)n_eff * (float)k_eff) / (alu_chip * f_core * 1000.0f);
    cost[MESH_BF16_PATH_GEMV_SUBWARP] = 0.4f + ((t_mem > t_alu) ? t_mem : t_alu);
  } else if (inline_pub == 0u) {
    const uint64_t grid = (uint64_t)((n_eff + 15u) / 16u) * (uint64_t)m_eff;
    const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;
    const float t_mem = (w_bytes + x_bytes + y_bytes) / (dram_chip * f_core * 1000.0f)
                      + ((float)(m_eff - 1u) * w_bytes) / (bw_reuse * f_core * 1000.0f);
    const float t_alu = (2.0f * (float)m_eff * (float)n_eff * (float)k_eff) / (alu_chip * f_core * 1000.0f);
    cost[MESH_BF16_PATH_GEMV_SUBWARP] = 0.8f + ((t_mem > t_alu) ? t_mem : t_alu);
  }

  /* 1: SMALL_M_SIMD (gemm_rows_wide / gemm_publish_wide: structural NV in 2..8) */
  if (m_eff >= 2u) {
    const uint32_t passes = (m_eff + 7u) / 8u;
    const uint64_t grid = (uint64_t)passes * (uint64_t)((n_eff + 3u) / 4u);
    const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;
    const float alu_eff = (passes == 1u) ? 1.0f : 0.85f;
    const float t_mem = (w_bytes + x_bytes + y_bytes) / (dram_chip * f_core * 1000.0f)
                      + ((float)(passes - 1u) * w_bytes) / (bw_reuse * f_core * 1000.0f);
    const float t_alu = (2.0f * (float)m_eff * (float)n_eff * (float)k_eff)
                      / (alu_chip * alu_eff * f_core * 1000.0f);
    cost[MESH_BF16_PATH_SMALL_M_SIMD] = 0.7f + ((t_mem > t_alu) ? t_mem : t_alu);
  }

  /* 2..4: NAX tensor-op paths (structural N%32==0 && K%64==0) */
  if ((n_eff % 32u) == 0u && (k_eff % 64u) == 0u) {
    const uint32_t bm32 = (((m_eff + 15u) / 16u) == 1u) ? 16u : 32u;
    const uint32_t nax32_pub_ok = (inline_pub == 0u || m_eff == 16u || (m_eff % 32u) == 0u) ? 1u : 0u;
    if (nax32_pub_ok != 0u) {
      cost[MESH_BF16_PATH_NAX_32] = mesh_caps_eval_bf16_nax_us(
          cores, sram, m_eff, n_eff, k_eff, bm32, 32u, 4u, 4u, 3u * bm32 * 32u * 4u);
    }

    const uint32_t nax64_pub_ok = (inline_pub == 0u || (m_eff % 64u) == 0u) ? 1u : 0u;
    if (nax64_pub_ok != 0u) {
      const uint32_t ks64 = (inline_pub == 0u) ? 3u : 1u;
      const uint32_t sram64 = (ks64 > 1u) ? ((ks64 - 1u) * 64u * 32u * 4u) : 0u;
      cost[MESH_BF16_PATH_NAX_64] = mesh_caps_eval_bf16_nax_us(
          cores, sram, m_eff, n_eff, k_eff, 64u, 32u, ks64, 2u * ks64, sram64);
    }

    if (inline_pub == 0u && (m_eff % 64u) == 0u && (n_eff % 64u) == 0u) {
      cost[MESH_BF16_PATH_NAX_128] = mesh_caps_eval_bf16_nax_us(
          cores, sram, m_eff, n_eff, k_eff, 64u, 64u, 1u, 4u, 0u);
    } else if (inline_pub == 0u || (m_eff % 128u) == 0u) {
      cost[MESH_BF16_PATH_NAX_128] = mesh_caps_eval_bf16_nax_us(
          cores, sram, m_eff, n_eff, k_eff, 128u, 32u, 1u, 4u, 0u);
    }
  }

  uint32_t best = MESH_BF16_PATH_GEMV_SUBWARP;
  float best_us = cost[0];
  for (uint32_t i = 1u; i < 5u; ++i) {
    if (cost[i] < best_us) {
      best_us = cost[i];
      best = i;
    }
  }
  return best;
}

static inline uint32_t mesh_caps_prefer_nax_bwd(uint32_t gpu_cores, uint32_t sram_bytes,
                                                uint32_t M, uint32_t N, uint32_t K,
                                                uint32_t is_dw) {
  if (M == 0u || N == 0u || K == 0u || (M % 32u) != 0u || (N % 32u) != 0u || (K % 64u) != 0u) {
    return MESH_BWD_GENERIC;
  }
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  const float l2_cu = 36.0f;

  const uint64_t grid_gen = (uint64_t)((N + 63u) / 64u) * (uint64_t)M;
  const float f_gen = ((float)grid_gen < (float)cores) ? ((float)grid_gen / (float)cores) : 1.0f;
  const float t_gen_alu = (2.0f * (float)M * (float)N * (float)K) / ((float)cores * 128.0f * f_gen * 1000.0f);
  const float t_gen_l2 = ((float)M * (float)N * (float)K * 4.0f) / ((float)cores * l2_cu * f_gen * 1000.0f);
  const float t_gen = 0.5f + ((t_gen_alu > t_gen_l2) ? t_gen_alu : t_gen_l2);

  const float t_nax_32 = mesh_caps_eval_bf16_nax_us(cores, sram, M, N, K, 32u, 32u, 1u, 1u, 0u);
  float t_nax_hi = INFINITY;
  if (is_dw == 0u) {
    if ((M % 64u) == 0u && (N % 64u) == 0u) {
      t_nax_hi = mesh_caps_eval_bf16_nax_us(cores, sram, M, N, K, 64u, 64u, 1u, 4u, 0u);
    }
  } else {
    t_nax_hi = mesh_caps_eval_bf16_nax_us(cores, sram, M, N, K, 32u, 32u, 4u, 4u, 3u * 32u * 32u * 4u);
  }

  uint32_t best = MESH_BWD_GENERIC;
  float best_us = t_gen;
  if (t_nax_32 < best_us) {
    best_us = t_nax_32;
    best = MESH_BWD_NAX_32_KS1;
  }
  if (t_nax_hi < best_us) {
    best = MESH_BWD_NAX_64_OR_KS4;
  }
  return best;
}

static inline uint32_t mesh_caps_solve_reduce_sgs(uint32_t gpu_cores, uint32_t sram_bytes, uint32_t K) {
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  const uint32_t n_blk = (K + 63u) / 64u;
  const float l2_cu = 36.0f;
  const float bar_us = 0.04f;
  const float shuf_us = 0.015f;
  const float cu_scale = 1.0f / (1.0f + 0.002f * (float)cores);

  /* Candidate 1: 1 simdgroup/row (4 rows/TG, zero TG barriers, register cache capacity = 8 blocks/lane) */
  float cost_1 = INFINITY;
  if (n_blk <= 8u) {
    const float reg_occ_1 = 32.0f / (32.0f + (float)(n_blk * 2u));
    const float t_work_1 = ((float)n_blk * 192.0f) / (l2_cu * reg_occ_1 * 1000.0f) + (float)n_blk * shuf_us;
    cost_1 = 0.25f * (t_work_1 + shuf_us) * cu_scale;
  }

  /* Candidate 4: 4 simdgroups/row (1 row/TG, 1 TG barrier + 16B sg_max[4] SRAM) */
  const uint32_t blks_sg = (n_blk + 3u) / 4u;
  const uint32_t passes = (n_blk <= 16u) ? 1u : 2u;
  const uint32_t reg_blks = (blks_sg < 4u) ? blks_sg : 4u;
  const float reg_occ_4 = 32.0f / (32.0f + (float)(reg_blks * 2u));
  const float sram_occ_4 = (sram >= 16u) ? 1.0f : 0.5f;
  const float t_work_4 = ((float)blks_sg * (float)passes * 192.0f) / (l2_cu * reg_occ_4 * sram_occ_4 * 1000.0f)
                       + (float)blks_sg * shuf_us;
  const float cost_4 = (t_work_4 + shuf_us + bar_us) * cu_scale;

  return (cost_1 <= cost_4) ? 1u : 4u;
}

static inline uint32_t mesh_caps_solve_moe_router_path(uint32_t gpu_cores, uint32_t sram_bytes,
                                                       uint32_t M, uint32_t E, uint32_t D) {
  const uint32_t cores = gpu_cores ? gpu_cores : 1u;
  const uint32_t sram = sram_bytes ? sram_bytes : 32768u;
  const uint32_t m_eff = M ? M : 1u;
  const uint32_t e_eff = E ? E : 1u;
  const uint32_t d_eff = D ? D : 64u;

  const float alu_chip = (float)cores * 358.0f;
  const float dram_chip = (float)cores * 10.0f;
  const float l2_chip = (float)cores * 36.0f;
  const float l2_bytes = (float)cores * 1200000.0f;
  const float rw_bytes = (float)e_eff * (float)d_eff * 2.0f;
  const float l2_hit = (rw_bytes > 1.0f && l2_bytes < rw_bytes) ? (l2_bytes / rw_bytes) : 1.0f;
  const float bw_reuse = dram_chip * (1.0f - l2_hit) + l2_chip * l2_hit;

  /* Expected expert-stage cost: direct/smallm SIMD decode vs 1-launch indirect 64-row NAX grouped */
  const uint32_t top_k_est = (e_eff < 4u) ? e_eff : 4u;
  const uint32_t total_slots = m_eff * top_k_est;
  const float p_miss = powf(1.0f - 1.0f / (float)e_eff, (float)total_slots);
  const float active_exp_f = (float)e_eff * (1.0f - p_miss);
  const uint32_t active_exp = (active_exp_f >= 1.0f) ? (uint32_t)(active_exp_f + 0.5f) : 1u;
  const uint32_t m_exp = (total_slots + active_exp - 1u) / active_exp;
  const float exp_w_bytes = (float)d_eff * (float)d_eff * 0.5f;

  const float t_exp_simd_mem = ((float)total_slots * exp_w_bytes) / (dram_chip * 1000.0f);
  const float t_exp_simd_alu = (2.0f * (float)total_slots * (float)d_eff * (float)d_eff) / (alu_chip * 1000.0f);
  const float t_exp_simd = (t_exp_simd_mem > t_exp_simd_alu) ? t_exp_simd_mem : t_exp_simd_alu;

  const uint32_t tiles_m_exp = (m_exp + 63u) / 64u;
  const uint64_t grid_ind = (uint64_t)active_exp * (uint64_t)tiles_m_exp * (uint64_t)((d_eff + 63u) / 64u);
  const float f_ind = ((float)grid_ind < (float)cores) ? ((float)grid_ind / (float)cores) : 1.0f;
  const uint32_t w_res_sram = (sram >= 8192u) ? (sram / 8192u) : 1u;
  const float sram_eff = (w_res_sram >= 2u) ? 1.0f : 0.85f;
  const float mma_chip = (float)cores * 1350.0f;
  const float t_ind_mem = ((float)active_exp * (float)tiles_m_exp * exp_w_bytes) / (dram_chip * f_ind * sram_eff * 1000.0f);
  const float t_ind_mma = (2.0f * (float)active_exp * (float)(tiles_m_exp * 64u) * (float)d_eff * (float)d_eff)
                        / (mma_chip * f_ind * sram_eff * 1000.0f);
  const float t_compact = 6.0f + ((float)m_eff * (float)e_eff) / 256000.0f;
  const float t_exp_indirect = t_compact + ((t_ind_mem > t_ind_mma) ? t_ind_mem : t_ind_mma);

  float cost[4];
  for (uint32_t i = 0u; i < 4u; ++i) cost[i] = INFINITY;

  /* 0: FUSED_M1 (single-token fused multi-TG router GEMV + top-k, saves topk launch + barrier) */
  if (m_eff == 1u) {
    const uint64_t grid = (uint64_t)((e_eff + 1u) / 2u);
    const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;
    const float t_mem = rw_bytes / (dram_chip * f_core * 1000.0f);
    const float t_alu = (2.0f * (float)e_eff * (float)d_eff) / (alu_chip * f_core * 1000.0f);
    cost[MESH_MOE_ROUTER_FUSED_M1] = 0.4f + ((t_mem > t_alu) ? t_mem : t_alu) + t_exp_simd;
  }

  /* 1: GEMV_TILED (structural B in {1, 2}) */
  if (m_eff == 1u || m_eff == 2u) {
    const uint64_t grid = (uint64_t)((e_eff + 3u) / 4u);
    const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;
    const float t_mem = rw_bytes / (dram_chip * f_core * 1000.0f);
    const float t_alu = (2.0f * (float)m_eff * (float)e_eff * (float)d_eff) / (alu_chip * f_core * 1000.0f);
    cost[MESH_MOE_ROUTER_GEMV_TILED] = 2.6f + ((t_mem > t_alu) ? t_mem : t_alu) + t_exp_simd;
  }

  /* 2: WIDE_SIMD (gemm_rows_wide, structural NV in 2..8, plus direct/grouped small-M experts) */
  if (m_eff >= 2u) {
    const uint32_t passes = (m_eff + 7u) / 8u;
    const uint64_t grid = (uint64_t)passes * (uint64_t)((e_eff + 3u) / 4u);
    const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;
    const float t_mem = rw_bytes / (dram_chip * f_core * 1000.0f)
                      + ((float)(passes - 1u) * rw_bytes) / (bw_reuse * f_core * 1000.0f);
    const float t_alu = (2.0f * (float)m_eff * (float)e_eff * (float)d_eff) / (alu_chip * f_core * 1000.0f);
    cost[MESH_MOE_ROUTER_WIDE_SIMD] = 2.9f + ((t_mem > t_alu) ? t_mem : t_alu) + t_exp_simd;
  }

  /* 3: INDIRECT_BATCH (compacted indirect-dispatch NAX grouped experts) */
  {
    const uint64_t grid = (uint64_t)((e_eff + 3u) / 4u) * (uint64_t)m_eff;
    const float f_core = ((float)grid < (float)cores) ? ((float)grid / (float)cores) : 1.0f;
    const float t_rtr_mem = rw_bytes / (dram_chip * f_core * 1000.0f)
                          + ((float)(m_eff - 1u) * rw_bytes) / (bw_reuse * f_core * 1000.0f);
    const float t_rtr_alu = (2.0f * (float)m_eff * (float)e_eff * (float)d_eff) / (alu_chip * f_core * 1000.0f);
    const float t_rtr = (t_rtr_mem > t_rtr_alu) ? t_rtr_mem : t_rtr_alu;
    cost[MESH_MOE_ROUTER_INDIRECT_BATCH] = 2.0f + t_rtr + t_exp_indirect;
  }

  uint32_t best = MESH_MOE_ROUTER_INDIRECT_BATCH;
  float best_us = cost[MESH_MOE_ROUTER_INDIRECT_BATCH];
  for (uint32_t i = 0u; i < 3u; ++i) {
    if (cost[i] < best_us) {
      best_us = cost[i];
      best = i;
    }
  }
  return best;
}

static inline int mesh_caps_color_crossing_tx_slabs(
    uint32_t n_crossings,
    const uint32_t *first_op,
    const uint32_t *last_op,
    const uint32_t *slab_pages_per_gen,
    uint32_t gen_slots,
    uint32_t *out_color,
    uint32_t *out_color_max_pages,
    uint32_t *out_color_offset,
    uint32_t *out_n_colors,
    uint32_t *out_total_tx_pages) {
  if (!out_n_colors || !out_total_tx_pages) return -EINVAL;
  if (n_crossings == 0u) {
    *out_n_colors = 0u;
    *out_total_tx_pages = 0u;
    return 0;
  }
  if (!first_op || !last_op || !slab_pages_per_gen ||
      !out_color || !out_color_max_pages || !out_color_offset) {
    return -EINVAL;
  }

  const uint32_t gs = gen_slots ? gen_slots : 1u;
  uint32_t *order = (uint32_t *)malloc((size_t)n_crossings * sizeof(*order));
  uint32_t *color_end_op = (uint32_t *)malloc((size_t)n_crossings * sizeof(*color_end_op));
  if (!order || !color_end_op) {
    free(order);
    free(color_end_op);
    return -ENOMEM;
  }

  uint32_t n_active = 0u;
  for (uint32_t ci = 0u; ci < n_crossings; ++ci) {
    out_color[ci] = UINT32_MAX;
    if (slab_pages_per_gen[ci] > 0u) {
      order[n_active++] = ci;
    }
  }

  /* Sort active crossings by (first_op, last_op, index) ascending for exact chordal interval coloring. */
  for (uint32_t i = 1u; i < n_active; ++i) {
    const uint32_t key = order[i];
    const uint32_t kf = first_op[key];
    const uint32_t kl = (last_op[key] >= kf) ? last_op[key] : kf;
    uint32_t j = i;
    while (j > 0u) {
      const uint32_t prev = order[j - 1u];
      const uint32_t pf = first_op[prev];
      const uint32_t pl = (last_op[prev] >= pf) ? last_op[prev] : pf;
      if (kf < pf || (kf == pf && (kl < pl || (kl == pl && key < prev)))) {
        order[j] = prev;
        --j;
      } else {
        break;
      }
    }
    order[j] = key;
  }

  uint32_t n_colors = 0u;
  for (uint32_t i = 0u; i < n_active; ++i) {
    const uint32_t ci = order[i];
    const uint32_t f_op = first_op[ci];
    const uint32_t l_op = (last_op[ci] >= f_op) ? last_op[ci] : f_op;
    const uint32_t pages = slab_pages_per_gen[ci];

    uint32_t chosen = UINT32_MAX;
    for (uint32_t col = 0u; col < n_colors; ++col) {
      if (color_end_op[col] < f_op) {
        chosen = col;
        break;
      }
    }
    if (chosen == UINT32_MAX) {
      chosen = n_colors++;
      color_end_op[chosen] = l_op;
      out_color_max_pages[chosen] = pages;
    } else {
      color_end_op[chosen] = l_op;
      if (pages > out_color_max_pages[chosen]) {
        out_color_max_pages[chosen] = pages;
      }
    }
    out_color[ci] = chosen;
  }

  uint32_t off = 0u;
  for (uint32_t col = 0u; col < n_colors; ++col) {
    out_color_offset[col] = off;
    const uint64_t slot_pages = (uint64_t)out_color_max_pages[col] * (uint64_t)gs;
    if (slot_pages > (uint64_t)UINT32_MAX - (uint64_t)off) {
      free(order);
      free(color_end_op);
      return -ERANGE;
    }
    off += (uint32_t)slot_pages;
  }

  *out_n_colors = n_colors;
  *out_total_tx_pages = off;
  free(order);
  free(color_end_op);
  return 0;
}

static inline struct mesh_dma_caps mesh_dma_caps_m6_tb4_rdma(uint32_t gen_slots) {
  struct mesh_dma_caps c;
  c.page_bytes         = 4096u;
  c.bulk_stride_pages  = 8u;
  c.direct_ring_slots  = 1024u;
  c.gpu_ring_slots     = 1024u;
  c.gen_slots          = gen_slots ? gen_slots : 4u;
  c.desc_flush_entries = 240u;
  c.max_wrs_per_desc   = 30u;
  c.lane_wr_depth      = 64u;
  c.max_row_strips     = 16u;
  c.hop_alpha_us       = 3.0f;
  c.doorbell_alpha_us  = 1.2f;
  c.db_gather_alpha_us = 8.0f;
  c.gpu_cores          = 12u;
  c.gpu_sram_bytes     = 32768u;
  return c;
}

static inline struct mesh_dma_caps mesh_dma_caps_m6_tb4_ip(uint32_t gen_slots) {
  struct mesh_dma_caps c = mesh_dma_caps_m6_tb4_rdma(gen_slots);
  c.lane_wr_depth      = 256u;
  c.hop_alpha_us       = 44.3f;
  c.doorbell_alpha_us  = 12.0f;
  c.db_gather_alpha_us = 48.0f;
  return c;
}

static inline struct mesh_dma_caps mesh_dma_caps_m6_nhi_el1(uint32_t gen_slots) {
  struct mesh_dma_caps c = mesh_dma_caps_m6_tb4_rdma(gen_slots);
  c.lane_wr_depth      = 254u;
  c.hop_alpha_us       = 2.90f;
  c.doorbell_alpha_us  = 0.015f;
  c.db_gather_alpha_us = 2.0f;
  return c;
}

struct mesh_ctx;
int mesh_switch_query_link_summary(struct mesh_ctx *ctx, const uint32_t *dst_nodes, uint32_t n_dst,
                                   struct mesh_link_summary *out);
void mesh_switch_query_dma_caps(struct mesh_ctx *ctx, uint32_t gen_slots, uint32_t max_row_strips,
                                uint32_t gpu_cores, uint32_t gpu_sram_bytes,
                                struct mesh_dma_caps *out);

#ifdef __cplusplus
}
#endif
#endif
