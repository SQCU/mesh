#ifndef MESH_KVCODEC_H
#define MESH_KVCODEC_H

#include <cstdint>
#include <string>

#ifndef MG_CODEC_IDS_DEFINED
#define MG_CODEC_IDS_DEFINED
enum mg_codec_id : uint32_t {
  MG_CODEC_BF16              = 0u,
  MG_CODEC_HAD_INT4          = 1u,
  MG_CODEC_SEL2_HAD_INT4     = 2u,
  MG_CODEC_HAD_INT6          = 3u,
  MG_CODEC_HAD_INT8          = 4u,
  MG_CODEC_LUT4_16           = 5u,
  MG_CODEC_NVFP4             = 6u,
  MG_CODEC_MXFP8             = 7u,
  MG_CODEC_RVQ_27B           = 8u,
  MG_CODEC_BS46              = 9u,
  MG_CODEC_TURBOQUANT_4B     = 10u,
  MG_CODEC_INT4_RHT_ZP       = 11u,
  MG_CODEC_SEL2_HAD_INT6     = 12u,
  MG_CODEC_ROUTER_SUBSPACE_4B = 13u,
  MG_CODEC_ROUTER_SUBSPACE_6B = 14u
};
#endif

// ---- Flag bitmasks (shared verbatim with MSL) ----
enum mg_kv_store_flags : uint32_t {
  MG_KV_FLAG_K_EQ_V          = 1u << 0,
  MG_KV_FLAG_HAS_BOS_MASK    = 1u << 1,
  MG_KV_FLAG_PAGE_BYTE_OFF   = 1u << 2,
  MG_KV_FLAG_WRITE_SLOT_BOS  = 1u << 3,
  MG_KV_FLAG_RHT_ZP_NO_RHT   = 1u << 4,
  MG_KV_FLAG_PAGE_SLOT_BYTES = 1u << 5
};

enum mg_mixed_attn_flags : uint32_t {
  MG_ATTN_FLAG_K_EQ_V        = 1u << 0,
  MG_ATTN_FLAG_PAGE_BYTE_OFF = 1u << 1,
  MG_ATTN_FLAG_SLOT_BOS      = 1u << 2,
  MG_ATTN_FLAG_HAS_Q_POS     = 1u << 3,
  MG_ATTN_FLAG_SPARSE_IDX    = 1u << 4,
  MG_ATTN_FLAG_KEQV_ROPE     = 1u << 5,
  MG_ATTN_FLAG_RVQ_ADC_LUT   = 1u << 6,
  MG_ATTN_FLAG_RHT_ZP_NO_RHT = 1u << 7,
  MG_ATTN_FLAG_SINK_PER_HEAD = 1u << 8,
  MG_ATTN_FLAG_SINK_PER_TOK  = 1u << 9,
  MG_ATTN_FLAG_GATE_ATTN     = 1u << 10,
  MG_ATTN_FLAG_REL_CLAMP     = 1u << 11,
  MG_ATTN_FLAG_PAGE_SLOT_BYTES = 1u << 12,
  MG_ATTN_FLAG_SINK_BF16     = 1u << 13,
  MG_ATTN_FLAG_FAST_SINGLE_PASS = 1u << 14,
  MG_ATTN_FLAG_ORTHO_CANCELLED  = 1u << 15,
  MG_ATTN_FLAG_KEQV_K_NORM      = 1u << 16,
  MG_ATTN_FLAG_TREE_MASK        = 1u << 17
};

enum mg_sconv_flags : uint32_t {
  MG_SCONV_FLAG_DYNAMIC        = 1u << 0,
  MG_SCONV_FLAG_STATIC_K_MAJOR = 1u << 1,
  MG_SCONV_FLAG_NO_RESIDUAL    = 1u << 2
};

enum mg_attnres_flags : uint32_t {
  MG_ATTNRES_FLAG_HAS_ADDEND      = 1u << 0,
  MG_ATTNRES_FLAG_HAS_NORM_WEIGHT = 1u << 1,
  MG_ATTNRES_FLAG_NORM_VALUES     = 1u << 2,
  MG_ATTNRES_FLAG_OUT_FP32        = 1u << 3
};

enum mg_act_wire_flags : uint32_t {
  MG_WIRE_FLAG_FP32_IO    = 1u << 0,
  MG_WIRE_FLAG_NO_RAD_HAD = 1u << 1,
  MG_WIRE_FLAG_ACCUM_OUT  = 1u << 2
};

enum mg_sample_flags : uint32_t {
  MG_SAMPLE_FLAG_FP32_LOGITS  = 1u << 0,
  MG_SAMPLE_FLAG_WRITE_PROB   = 1u << 1,
  MG_SAMPLE_FLAG_BUMP_COUNTER = 1u << 2
};

enum mg_spec_verify_flags : uint32_t {
  MG_SPEC_FLAG_STOCHASTIC      = 1u << 0,
  MG_SPEC_FLAG_TREE            = 1u << 1,
  MG_SPEC_FLAG_FULL_DRAFT_PROB = 1u << 2,
  MG_SPEC_FLAG_FP32_LOGITS     = 1u << 3,
  MG_SPEC_FLAG_UNIT_DRAFT_PROB = 1u << 4,
  MG_SPEC_FLAG_WRITE_SCONV_CTRL = 1u << 5
};

// ---- Host/Device Constant Descriptor Structs ----
struct MgKvStoreDesc {
  uint32_t num_tokens;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t page_size;
  uint32_t stride_page_bytes;
  uint32_t stride_slot_bytes;
  uint32_t bs46_n_hi_blocks;
  uint32_t bs46_hi_block_mask;
  uint32_t flags;
  uint32_t _pad0;
};

struct MgMixedAttnDesc {
  uint32_t batch_size;
  uint32_t q_len;
  uint32_t n_q_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t page_size;
  uint32_t max_pages_per_seq;
  uint32_t num_splits;
  uint32_t stride_page_bytes;
  uint32_t stride_slot_bytes;
  uint32_t bs46_n_hi_blocks;
  uint32_t bs46_hi_block_mask;
  uint32_t sliding_window;
  uint32_t d_rel;
  uint32_t rel_extent;
  uint32_t sparse_len;
  uint32_t sparse_stride;
  uint32_t rope_half_dim;
  uint32_t rvq_words_per_row;
  uint32_t flags;
  float    scale;
  float    logit_softcap;
  float    rvq_body_std;
  float    k_norm_eps;
  uint32_t tree_mask_lo;
  uint32_t tree_mask_hi;
};

struct MgInkling2PrepDesc {
  uint32_t T;
  uint32_t n_q_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t d_rel;
  uint32_t has_tau;
  float    qk_clip_thresh;
  float    rel_clip_thresh;
  float    eps;
  float    tau_n_floor;
  float    tau_alpha;
  uint32_t _pad0;
};

struct MgSconvCommitDesc {
  uint32_t n_visits;
  uint32_t C;
  uint32_t T;
  uint32_t mode;
  uint32_t accept_scalar;
  uint32_t _pad0;
};

struct MgTransposeDesc {
  uint32_t A;
  uint32_t B;
  uint32_t C;
  uint32_t elem_bytes;
};

struct MgGatherRowsDesc {
  uint32_t M;
  uint32_t N;
  uint32_t D;
  uint32_t elem_bytes;
};

struct MgSconvDesc {
  uint32_t B;
  uint32_t T;
  uint32_t C;
  uint32_t H_dyn;
  uint32_t flags;
  float    inv_norm;
  uint32_t tree_parent_packed;
  uint32_t _pad_sc0;
};

struct MgAttnResDesc {
  uint32_t num_blocks;
  uint32_t T;
  uint32_t D;
  uint32_t Q_streams;
  uint32_t flags;
  float    eps;
};

struct MgActWireDesc {
  uint32_t codec_id;
  uint32_t total_blocks;
  uint32_t n_packets;
  uint32_t pkt_stride_bytes;
  uint32_t flags;
  uint32_t _pad0;
};

struct MgRouterSubspaceDesc {
  uint32_t N;
  uint32_t D;
  uint32_t E;
  uint32_t perp_codec_id;
  uint32_t n_packets;
  uint32_t pkt_row_bytes;
  uint32_t flags;
  uint32_t _pad0;
};

struct MgSampleDesc {
  uint32_t B;
  uint32_t V;
  uint32_t top_k;
  uint32_t seed_lo;
  uint32_t seed_hi;
  uint32_t step_counter;
  uint32_t flags;
  float    temperature;
  float    top_p;
  uint32_t _pad0;
};

struct MgSpecVerifyDesc {
  uint32_t K;
  uint32_t V;
  uint32_t D;
  uint32_t step_idx;
  uint32_t stats_stride;
  uint32_t seed_lo;
  uint32_t seed_hi;
  uint32_t flags;
  float    temperature;
  uint32_t _pad0;
};

static inline uint32_t mg_kv_codec_slot_bytes(
    uint32_t codec_id,
    uint32_t head_dim,
    uint32_t bs46_n_hi_blocks = 2u,
    bool is_value = false) {
  const uint32_t n_blks = head_dim / 64u;
  switch (codec_id) {
    case MG_CODEC_BF16:          return head_dim * 2u;
    case MG_CODEC_HAD_INT8:      return n_blks * 66u;
    case MG_CODEC_HAD_INT6:      return n_blks * 50u;
    case MG_CODEC_HAD_INT4:      return n_blks * 34u;
    case MG_CODEC_SEL2_HAD_INT4: return n_blks * 42u;
    case MG_CODEC_SEL2_HAD_INT6: return n_blks * 58u;
    case MG_CODEC_BS46: {
      const uint32_t nhi = (bs46_n_hi_blocks <= n_blks) ? bs46_n_hi_blocks : n_blks;
      return nhi * 48u + (n_blks - nhi) * 32u + n_blks * 2u;
    }
    case MG_CODEC_TURBOQUANT_4B: return is_value ? (head_dim / 2u + 4u) : (n_blks * 34u);
    case MG_CODEC_INT4_RHT_ZP:   return head_dim / 2u + 4u;
    case MG_CODEC_RVQ_27B: {
      const uint32_t vecs8 = head_dim / 8u;
      return ((vecs8 * 27u + 31u) / 32u) * 4u;
    }
    default: return head_dim * 2u;
  }
}

static inline uint32_t mg_act_wire_block_bytes(uint32_t codec_id) {
  switch (codec_id) {
    case MG_CODEC_HAD_INT8:      return 68u;
    case MG_CODEC_HAD_INT6:      return 52u;
    case MG_CODEC_HAD_INT4:      return 36u;
    case MG_CODEC_SEL2_HAD_INT4: return 42u;
    case MG_CODEC_SEL2_HAD_INT6: return 58u;
    default:                     return 68u;
  }
}

struct alignas(64) MgSpecCtrlPage {
  int32_t  done;
  int32_t  pos;
  int32_t  step_ver_len;
  uint32_t flags;        // bit 0 = use_in_cb, bit 1 = is_tree
  uint32_t tree_mask_lo;
  uint32_t tree_mask_hi;
  float    temperature;
  int32_t  k_verify;
  int32_t  block_toks[8];
  int32_t  tree_parent[8];
  int32_t  tree_depths[8];
  float    draft_probs[8];
  int32_t  _pad[24];
};
static_assert(sizeof(MgSpecCtrlPage) == 256, "MgSpecCtrlPage must be 256 bytes");

struct MgSpecTreePlanDesc {
  int32_t  anchor_tok;
  int32_t  pos;
  uint32_t b_lanes;
  uint32_t k_max;
  uint32_t k_draft;
  int32_t  k_verify_lin;    // >= 0: fixed linear k; < 0: compute Adaptive-K choose_verify_k ON GPU!
  uint32_t rem;
  uint32_t bucket_mask;     // bit v set if verify_v exists (e.g. (1<<3)|(1<<5)|(1<<8))
  uint32_t enable_tree;
  uint32_t use_in_cb;
  float    temperature;
  float    branch_p1_thresh;
  float    branch_p2_min;
  float    flat_p12_thresh;
  float    ema_dec_ms;
  uint32_t num_buckets;
  uint32_t bucket_vl[4];
  float    bucket_ver_ms[4];
};

struct MgKvTreeCompactDesc {
  uint32_t num_visits;
  uint32_t page_size;
  uint32_t n_kv_local;
  uint32_t stride_slot_bytes;
  uint32_t page_bytes;
  uint32_t side_bytes;
  uint32_t pos;
  uint32_t n_acc_plus_1;
  int32_t  acc_slots[8];
};

struct MgTapRingCommitDesc {
  uint32_t n_taps;
  uint32_t ver_len;
  uint32_t hidden_size;
  uint32_t ring_cap;
  uint32_t dst_pos;
  uint32_t n_commit;
  uint32_t _pad0;
  uint32_t _pad1;
  int32_t  acc_slots[8];
};

static inline std::string mesh_kvcodec_metal_source() {
  std::string s;
  s.reserve(56000);
  s += R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint MG_CODEC_BF16               = 0u;
constant uint MG_CODEC_HAD_INT4           = 1u;
constant uint MG_CODEC_SEL2_HAD_INT4      = 2u;
constant uint MG_CODEC_HAD_INT6           = 3u;
constant uint MG_CODEC_HAD_INT8           = 4u;
constant uint MG_CODEC_LUT4_16            = 5u;
constant uint MG_CODEC_NVFP4              = 6u;
constant uint MG_CODEC_MXFP8              = 7u;
constant uint MG_CODEC_RVQ_27B            = 8u;
constant uint MG_CODEC_BS46               = 9u;
constant uint MG_CODEC_TURBOQUANT_4B      = 10u;
constant uint MG_CODEC_INT4_RHT_ZP        = 11u;
constant uint MG_CODEC_SEL2_HAD_INT6      = 12u;
constant uint MG_CODEC_ROUTER_SUBSPACE_4B = 13u;
constant uint MG_CODEC_ROUTER_SUBSPACE_6B = 14u;

constant uint MG_KV_FLAG_K_EQ_V           = 1u << 0;
constant uint MG_KV_FLAG_HAS_BOS_MASK     = 1u << 1;
constant uint MG_KV_FLAG_PAGE_BYTE_OFF    = 1u << 2;
constant uint MG_KV_FLAG_WRITE_SLOT_BOS   = 1u << 3;
constant uint MG_KV_FLAG_RHT_ZP_NO_RHT    = 1u << 4;
constant uint MG_KV_FLAG_PAGE_SLOT_BYTES  = 1u << 5;

constant uint MG_ATTN_FLAG_K_EQ_V          = 1u << 0;
constant uint MG_ATTN_FLAG_PAGE_BYTE_OFF   = 1u << 1;
constant uint MG_ATTN_FLAG_SLOT_BOS        = 1u << 2;
constant uint MG_ATTN_FLAG_HAS_Q_POS       = 1u << 3;
constant uint MG_ATTN_FLAG_SPARSE_IDX      = 1u << 4;
constant uint MG_ATTN_FLAG_KEQV_ROPE       = 1u << 5;
constant uint MG_ATTN_FLAG_RVQ_ADC_LUT     = 1u << 6;
constant uint MG_ATTN_FLAG_RHT_ZP_NO_RHT   = 1u << 7;
constant uint MG_ATTN_FLAG_SINK_PER_HEAD   = 1u << 8;
constant uint MG_ATTN_FLAG_SINK_PER_TOK    = 1u << 9;
constant uint MG_ATTN_FLAG_GATE_ATTN       = 1u << 10;
constant uint MG_ATTN_FLAG_REL_CLAMP       = 1u << 11;
constant uint MG_ATTN_FLAG_PAGE_SLOT_BYTES = 1u << 12;
constant uint MG_ATTN_FLAG_SINK_BF16       = 1u << 13;
constant uint MG_ATTN_FLAG_FAST_SINGLE_PASS = 1u << 14;
constant uint MG_ATTN_FLAG_ORTHO_CANCELLED  = 1u << 15;
constant uint MG_ATTN_FLAG_KEQV_K_NORM      = 1u << 16;
constant uint MG_ATTN_FLAG_TREE_MASK        = 1u << 17;

constant uint MG_SCONV_FLAG_DYNAMIC        = 1u << 0;
constant uint MG_SCONV_FLAG_STATIC_K_MAJOR = 1u << 1;
constant uint MG_SCONV_FLAG_NO_RESIDUAL    = 1u << 2;

constant uint MG_ATTNRES_FLAG_HAS_ADDEND      = 1u << 0;
constant uint MG_ATTNRES_FLAG_HAS_NORM_WEIGHT = 1u << 1;
constant uint MG_ATTNRES_FLAG_NORM_VALUES     = 1u << 2;
constant uint MG_ATTNRES_FLAG_OUT_FP32        = 1u << 3;

constant uint MG_WIRE_FLAG_FP32_IO    = 1u << 0;
constant uint MG_WIRE_FLAG_NO_RAD_HAD = 1u << 1;
constant uint MG_WIRE_FLAG_ACCUM_OUT  = 1u << 2;

constant uint MG_SAMPLE_FLAG_FP32_LOGITS  = 1u << 0;
constant uint MG_SAMPLE_FLAG_WRITE_PROB   = 1u << 1;
constant uint MG_SAMPLE_FLAG_BUMP_COUNTER = 1u << 2;

constant uint MG_SPEC_FLAG_STOCHASTIC      = 1u << 0;
constant uint MG_SPEC_FLAG_TREE            = 1u << 1;
constant uint MG_SPEC_FLAG_FULL_DRAFT_PROB = 1u << 2;
constant uint MG_SPEC_FLAG_FP32_LOGITS     = 1u << 3;
constant uint MG_SPEC_FLAG_UNIT_DRAFT_PROB = 1u << 4;
constant uint MG_SPEC_FLAG_WRITE_SCONV_CTRL = 1u << 5;

constant ulong MG_RAD_MASK = 0x965a3c69a5c3695aul;

constant float MG_LLOYD_MAX_G16[16] = {
  -2.7326f, -2.0690f, -1.6180f, -1.2562f,
  -0.9424f, -0.6568f, -0.3881f, -0.1284f,
   0.1284f,  0.3881f,  0.6568f,  0.9424f,
   1.2562f,  1.6180f,  2.0690f,  2.7326f
};

constant float MG_LLOYD_MID_G16[15] = {
  -2.4008f, -1.8435f, -1.4371f, -1.0993f,
  -0.7996f, -0.52245f, -0.25825f, 0.0f,
   0.25825f, 0.52245f, 0.7996f,  1.0993f,
   1.4371f,  1.8435f,  2.4008f
};

struct MgKvStoreDesc {
  uint num_tokens;
  uint n_kv_heads;
  uint head_dim;
  uint page_size;
  uint stride_page_bytes;
  uint stride_slot_bytes;
  uint bs46_n_hi_blocks;
  uint bs46_hi_block_mask;
  uint flags;
  uint _pad0;
};

struct MgMixedAttnDesc {
  uint  batch_size;
  uint  q_len;
  uint  n_q_heads;
  uint  n_kv_heads;
  uint  head_dim;
  uint  page_size;
  uint  max_pages_per_seq;
  uint  num_splits;
  uint  stride_page_bytes;
  uint  stride_slot_bytes;
  uint  bs46_n_hi_blocks;
  uint  bs46_hi_block_mask;
  uint  sliding_window;
  uint  d_rel;
  uint  rel_extent;
  uint  sparse_len;
  uint  sparse_stride;
  uint  rope_half_dim;
  uint  rvq_words_per_row;
  uint  flags;
  float scale;
  float logit_softcap;
  float rvq_body_std;
  float k_norm_eps;
  uint  tree_mask_lo;
  uint  tree_mask_hi;
};

struct MgInkling2PrepDesc {
  uint  T;
  uint  n_q_heads;
  uint  n_kv_heads;
  uint  head_dim;
  uint  d_rel;
  uint  has_tau;
  float qk_clip_thresh;
  float rel_clip_thresh;
  float eps;
  float tau_n_floor;
  float tau_alpha;
  uint  _pad0;
};

struct MgSconvCommitDesc {
  uint n_visits;
  uint C;
  uint T;
  uint mode;
  uint accept_scalar;
  uint _pad0;
};

struct MgTransposeDesc {
  uint A;
  uint B;
  uint C;
  uint elem_bytes;
};

struct MgGatherRowsDesc {
  uint M;
  uint N;
  uint D;
  uint elem_bytes;
};

struct MgSconvDesc {
  uint  B;
  uint  T;
  uint  C;
  uint  H_dyn;
  uint  flags;
  float inv_norm;
  uint  tree_parent_packed;
  uint  _pad_sc0;
};

struct MgAttnResDesc {
  uint  num_blocks;
  uint  T;
  uint  D;
  uint  Q_streams;
  uint  flags;
  float eps;
};

struct MgActWireDesc {
  uint codec_id;
  uint total_blocks;
  uint n_packets;
  uint pkt_stride_bytes;
  uint flags;
  uint _pad0;
};

struct MgRouterSubspaceDesc {
  uint N;
  uint D;
  uint E;
  uint perp_codec_id;
  uint n_packets;
  uint pkt_row_bytes;
  uint flags;
  uint _pad0;
};

struct MgSampleDesc {
  uint  B;
  uint  V;
  uint  top_k;
  uint  seed_lo;
  uint  seed_hi;
  uint  step_counter;
  uint  flags;
  float temperature;
  float top_p;
  uint  _pad0;
};

struct MgSpecVerifyDesc {
  uint  K;
  uint  V;
  uint  D;
  uint  step_idx;
  uint  stats_stride;
  uint  seed_lo;
  uint  seed_hi;
  uint  flags;
  float temperature;
  uint  _pad0;
};

struct MgSpecCtrlPage {
  int   done;
  int   pos;
  int   step_ver_len;
  uint  flags;
  uint  tree_mask_lo;
  uint  tree_mask_hi;
  float temperature;
  int   k_verify;
  int   block_toks[8];
  int   tree_parent[8];
  int   tree_depths[8];
  float draft_probs[8];
  int   _pad[24];
};

struct MgSpecTreePlanDesc {
  int   anchor_tok;
  int   pos;
  uint  b_lanes;
  uint  k_max;
  uint  k_draft;
  int   k_verify_lin;
  uint  rem;
  uint  bucket_mask;
  uint  enable_tree;
  uint  use_in_cb;
  float temperature;
  float branch_p1_thresh;
  float branch_p2_min;
  float flat_p12_thresh;
  float ema_dec_ms;
  uint  num_buckets;
  uint  bucket_vl[4];
  float bucket_ver_ms[4];
};

struct MgKvTreeCompactDesc {
  uint num_visits;
  uint page_size;
  uint n_kv_local;
  uint stride_slot_bytes;
  uint page_bytes;
  uint side_bytes;
  uint pos;
  uint n_acc_plus_1;
  int  acc_slots[8];
};

struct MgTapRingCommitDesc {
  uint n_taps;
  uint ver_len;
  uint hidden_size;
  uint ring_cap;
  uint dst_pos;
  uint n_commit;
  uint _pad0;
  uint _pad1;
  int  acc_slots[8];
};

// ---- Shared SIMD, Math, Bit-Pack & PRNG Primitives ----

inline float mg_rad_sign(uint idx) {
  return ((MG_RAD_MASK >> (idx & 63u)) & 1ul) ? 1.0f : -1.0f;
}

inline void mg_fwht64_simd_pair(thread float& a, thread float& b, uint lane) {
  float s = a + b;
  float d = a - b;
  a = s;
  b = d;
  for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
    float oa = simd_shuffle_xor(a, ushort(mask));
    float ob = simd_shuffle_xor(b, ushort(mask));
    bool hi = (lane & mask) != 0u;
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }
  a *= 0.125f;
  b *= 0.125f;
}

inline void mg_simd_argmax_pair(thread float& val, thread uint& idx) {
  for (uint m = 16u; m >= 1u; m >>= 1u) {
    float ov = simd_shuffle_xor(val, ushort(m));
    uint oi = simd_shuffle_xor(idx, ushort(m));
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

inline float mg_tg_sum_f32(float v, uint lane, uint sg, uint n_sg, threadgroup float* scratch) {
  v = simd_sum(v);
  if (lane == 0u) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float x = (lane < n_sg) ? scratch[lane] : 0.0f;
    float tot = simd_sum(x);
    if (lane == 0u) scratch[8] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = scratch[8];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

inline float mg_tg_max_f32(float v, uint lane, uint sg, uint n_sg, threadgroup float* scratch) {
  v = simd_max(v);
  if (lane == 0u) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float x = (lane < n_sg) ? scratch[lane] : -INFINITY;
    float tot = simd_max(x);
    if (lane == 0u) scratch[8] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = scratch[8];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

inline float mg_tg_min_f32(float v, uint lane, uint sg, uint n_sg, threadgroup float* scratch) {
  v = simd_min(v);
  if (lane == 0u) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float x = (lane < n_sg) ? scratch[lane] : INFINITY;
    float tot = simd_min(x);
    if (lane == 0u) scratch[8] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = scratch[8];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

inline uint mg_tg_sum_u32(uint v, uint lane, uint sg, uint n_sg, threadgroup uint* scratch) {
  v = simd_sum(v);
  if (lane == 0u) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    uint x = (lane < n_sg) ? scratch[lane] : 0u;
    uint tot = simd_sum(x);
    if (lane == 0u) scratch[8] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint res = scratch[8];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

inline uint mg_load_u32_unaligned(const device uchar* p) {
  return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline void mg_store_u32_unaligned(device uchar* p, uint u) {
  p[0] = uchar(u & 0xFFu);
  p[1] = uchar((u >> 8u) & 0xFFu);
  p[2] = uchar((u >> 16u) & 0xFFu);
  p[3] = uchar((u >> 24u) & 0xFFu);
}

inline float mg_load_f32_unaligned(const device uchar* p) {
  return as_type<float>(mg_load_u32_unaligned(p));
}

inline void mg_store_f32_unaligned(device uchar* p, float v) {
  mg_store_u32_unaligned(p, as_type<uint>(v));
}

inline half mg_load_f16_unaligned(const device uchar* p) {
  ushort r = ushort(p[0]) | (ushort(p[1]) << 8u);
  return as_type<half>(r);
}

inline void mg_store_f16_unaligned(device uchar* p, half v) {
  ushort r = as_type<ushort>(v);
  p[0] = uchar(r & 0xFFu);
  p[1] = uchar((r >> 8u) & 0xFFu);
}

inline bfloat mg_load_bf16_unaligned(const device uchar* p) {
  ushort r = ushort(p[0]) | (ushort(p[1]) << 8u);
  return as_type<bfloat>(r);
}

inline void mg_store_bf16_unaligned(device uchar* p, bfloat v) {
  ushort r = as_type<ushort>(v);
  p[0] = uchar(r & 0xFFu);
  p[1] = uchar((r >> 8u) & 0xFFu);
}

inline uint mg_unpack_27b(const device uint* row_w, uint v) {
  uint bit_pos = v * 27u;
  uint w_idx = bit_pos >> 5u;
  uint sh = bit_pos & 31u;
  uint w_lo = row_w[w_idx];
  uint w_hi = (sh > 5u) ? row_w[w_idx + 1u] : 0u;
  return ((w_lo >> sh) | ((sh > 5u) ? (w_hi << (32u - sh)) : 0u)) & 0x7FFFFFFu;
}

inline uint mg_lloyd_max_g16_quant(float z) {
  uint idx = 0u;
  idx += (z >= MG_LLOYD_MID_G16[7]) ? 8u : 0u;
  idx += (z >= MG_LLOYD_MID_G16[idx + 3u]) ? 4u : 0u;
  idx += (z >= MG_LLOYD_MID_G16[idx + 1u]) ? 2u : 0u;
  idx += (z >= MG_LLOYD_MID_G16[idx]) ? 1u : 0u;
  return idx;
}

inline void mg_pack_int6_payload_u8(device uchar* out, float a, float b, float inv_s, uint lane) {
  uint ua = uint(clamp(int(rint(a * inv_s)), -31, 31) + 31);
  uint ub = uint(clamp(int(rint(b * inv_s)), -31, 31) + 31);
  uint u12 = (ua & 63u) | ((ub & 63u) << 6u);

  uint g = lane >> 3u;
  uint sub = lane & 7u;
  ushort b0 = ushort(g << 3u);

  uint v0 = simd_shuffle(u12, ushort(b0 + 0u));
  uint v1 = simd_shuffle(u12, ushort(b0 + 1u));
  uint v2 = simd_shuffle(u12, ushort(b0 + 2u));
  uint v3 = simd_shuffle(u12, ushort(b0 + 3u));
  uint v4 = simd_shuffle(u12, ushort(b0 + 4u));
  uint v5 = simd_shuffle(u12, ushort(b0 + 5u));
  uint v6 = simd_shuffle(u12, ushort(b0 + 6u));
  uint v7 = simd_shuffle(u12, ushort(b0 + 7u));

  uint woff = g * 12u;
  if (sub == 0u) {
    uint w = v0 | (v1 << 12u) | ((v2 & 0xFFu) << 24u);
    mg_store_u32_unaligned(out + woff + 0u, w);
  } else if (sub == 1u) {
    uint w = (v2 >> 8u) | (v3 << 4u) | (v4 << 16u) | ((v5 & 0xFu) << 28u);
    mg_store_u32_unaligned(out + woff + 4u, w);
  } else if (sub == 2u) {
    uint w = (v5 >> 4u) | (v6 << 8u) | (v7 << 20u);
    mg_store_u32_unaligned(out + woff + 8u, w);
  }
}

inline void mg_unpack_int6_pair_u8(const device uchar* p, uint lane, float scale, thread float& a, thread float& b) {
  uint bit = lane * 12u;
  uint word = bit >> 5u;
  uint sh = bit & 31u;
  uint lo = mg_load_u32_unaligned(p + word * 4u);
  uint hi = (sh > 20u) ? mg_load_u32_unaligned(p + (word + 1u) * 4u) : 0u;
  uint u12 = ((lo >> sh) | ((sh > 20u) ? (hi << (32u - sh)) : 0u)) & 0xFFFu;
  a = float(int(u12 & 63u) - 31) * scale;
  b = float(int((u12 >> 6u) & 63u) - 31) * scale;
}

inline void mg_extract_top2_outliers(
    thread float& a, thread float& b, uint lane,
    thread uint& idx0, thread float& val0,
    thread uint& idx1, thread float& val1) {
  uint ia = lane * 2u;
  uint ib = lane * 2u + 1u;

  float mv = (fabs(a) >= fabs(b)) ? fabs(a) : fabs(b);
  uint mi = (fabs(a) >= fabs(b)) ? ia : ib;
  mg_simd_argmax_pair(mv, mi);
  idx0 = mi;
  float v0_loc = (ia == idx0) ? a : ((ib == idx0) ? b : 0.0f);
  val0 = simd_shuffle(v0_loc, ushort(idx0 >> 1u));
  if (ia == idx0) a = 0.0f;
  if (ib == idx0) b = 0.0f;

  mv = (fabs(a) >= fabs(b)) ? fabs(a) : fabs(b);
  mi = (fabs(a) >= fabs(b)) ? ia : ib;
  mg_simd_argmax_pair(mv, mi);
  idx1 = mi;
  float v1_loc = (ia == idx1) ? a : ((ib == idx1) ? b : 0.0f);
  val1 = simd_shuffle(v1_loc, ushort(idx1 >> 1u));
  if (ia == idx1) a = 0.0f;
  if (ib == idx1) b = 0.0f;
}

inline void mg_store_top2_meta(device uchar* dst, uint idx0, float val0, uint idx1, float val1) {
  dst[0] = uchar(idx0 & 63u);
  dst[1] = uchar(idx1 & 63u);
  mg_store_bf16_unaligned(dst + 2u, bfloat(val0));
  mg_store_bf16_unaligned(dst + 4u, bfloat(val1));
}

inline void mg_add_top2_meta(const device uchar* src, uint ia, uint ib, thread float& a, thread float& b) {
  uint idx0 = uint(src[0]);
  uint idx1 = uint(src[1]);
  float v0 = float(mg_load_bf16_unaligned(src + 2u));
  float v1 = float(mg_load_bf16_unaligned(src + 4u));
  if (ia == idx0) a += v0;
  if (ib == idx0) b += v0;
  if (ia == idx1) a += v1;
  if (ib == idx1) b += v1;
}

inline uint mg_bs46_eff_mask(uint n_hi_blocks, uint hi_block_mask) {
  if (hi_block_mask != 0u) return hi_block_mask;
  return (n_hi_blocks >= 32u) ? 0xFFFFFFFFu : ((1u << n_hi_blocks) - 1u);
}

inline uint mg_kv_codec_slot_bytes_dev(uint codec_id, uint D, uint n_hi_blocks, uint hi_mask, bool is_val) {
  uint n_blks = D >> 6u;
  if (codec_id == MG_CODEC_BF16) return D * 2u;
  if (codec_id == MG_CODEC_HAD_INT8) return n_blks * 66u;
  if (codec_id == MG_CODEC_HAD_INT6) return n_blks * 50u;
  if (codec_id == MG_CODEC_HAD_INT4) return n_blks * 34u;
  if (codec_id == MG_CODEC_SEL2_HAD_INT4) return n_blks * 42u;
  if (codec_id == MG_CODEC_SEL2_HAD_INT6) return n_blks * 58u;
  if (codec_id == MG_CODEC_BS46) {
    uint em = mg_bs46_eff_mask(n_hi_blocks, hi_mask) & ((n_blks >= 32u) ? 0xFFFFFFFFu : ((1u << n_blks) - 1u));
    uint nhi = popcount(em);
    return nhi * 48u + (n_blks - nhi) * 32u + n_blks * 2u;
  }
  if (codec_id == MG_CODEC_TURBOQUANT_4B) return is_val ? ((D >> 1u) + 4u) : (n_blks * 34u);
  if (codec_id == MG_CODEC_INT4_RHT_ZP) return (D >> 1u) + 4u;
  if (codec_id == MG_CODEC_RVQ_27B) {
    uint vecs8 = D >> 3u;
    return ((vecs8 * 27u + 31u) >> 5u) * 4u;
  }
  return D * 2u;
}

inline uint4 mg_philox4x32(uint4 ctr, uint2 key) {
  const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
  const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
  for (uint r = 0u; r < 10u; ++r) {
    uint hi0 = mulhi(M0, ctr.x), lo0 = M0 * ctr.x;
    uint hi1 = mulhi(M1, ctr.z), lo1 = M1 * ctr.z;
    ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += W0;
    key.y += W1;
  }
  return ctr;
}

inline float mg_philox_u01(uint seed_lo, uint seed_hi, uint ctr0, uint ctr1) {
  uint4 u = mg_philox4x32(uint4(ctr0, ctr1, 0u, 0u), uint2(seed_lo, seed_hi));
  return (float(u.x) + 0.5f) * 2.3283064365386963e-10f;
}
)MSL";

  // =========================================================================
  // PART 1: Amortized Compressed-KV Paged Store + RVQ ADC LUT Builder +
  //         BlockSplit Mixed-Decode Paged Split-K FlashDecode Attention
  // =========================================================================
  s += R"MSL(
inline void mg_store_vec_codec(
    const device bfloat* src,
    device uchar* dst_slot,
    uint codec_id,
    uint D,
    uint bs46_n_hi,
    uint bs46_hi_mask,
    bool is_val,
    bool rht_zp_no_rht,
    uint sg,
    uint lane,
    threadgroup float* sm_red) {
  const uint n_blks = D >> 6u;
  if (codec_id == MG_CODEC_BF16) {
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint base = blk * 64u + lane * 2u;
      mg_store_bf16_unaligned(dst_slot + base * 2u, src[base]);
      mg_store_bf16_unaligned(dst_slot + (base + 1u) * 2u, src[base + 1u]);
    }
    return;
  }
  if (codec_id == MG_CODEC_HAD_INT8) {
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint base = blk * 64u + lane * 2u;
      float a = float(src[base]);
      float b = float(src[base + 1u]);
      mg_fwht64_simd_pair(a, b, lane);
      float amax = max(simd_max(max(fabs(a), fabs(b))), 1e-8f);
      half sc_h = half(amax / 127.0f);
      float inv_s = 1.0f / max(float(sc_h), 1e-8f);
      char qa = char(clamp(int(rint(a * inv_s)), -127, 127));
      char qb = char(clamp(int(rint(b * inv_s)), -127, 127));
      dst_slot[blk * 64u + lane * 2u] = uchar(qa);
      dst_slot[blk * 64u + lane * 2u + 1u] = uchar(qb);
      if (lane == 0u) mg_store_f16_unaligned(dst_slot + n_blks * 64u + blk * 2u, sc_h);
    }
    return;
  }
  if (codec_id == MG_CODEC_HAD_INT6) {
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint base = blk * 64u + lane * 2u;
      float a = float(src[base]);
      float b = float(src[base + 1u]);
      mg_fwht64_simd_pair(a, b, lane);
      float amax = max(simd_max(max(fabs(a), fabs(b))), 1e-8f);
      half sc_h = half(amax / 31.0f);
      float inv_s = 1.0f / max(float(sc_h), 1e-8f);
      mg_pack_int6_payload_u8(dst_slot + blk * 48u, a, b, inv_s, lane);
      if (lane == 0u) mg_store_f16_unaligned(dst_slot + n_blks * 48u + blk * 2u, sc_h);
    }
    return;
  }
  if (codec_id == MG_CODEC_HAD_INT4) {
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint base = blk * 64u + lane * 2u;
      float a = float(src[base]);
      float b = float(src[base + 1u]);
      mg_fwht64_simd_pair(a, b, lane);
      float amax = max(simd_max(max(fabs(a), fabs(b))), 1e-8f);
      half sc_h = half(amax / 7.0f);
      float inv_s = 1.0f / max(float(sc_h), 1e-8f);
      uint qa = uint(clamp(int(rint(a * inv_s)), -7, 7) + 8);
      uint qb = uint(clamp(int(rint(b * inv_s)), -7, 7) + 8);
      dst_slot[blk * 32u + lane] = uchar((qa & 0xFu) | ((qb & 0xFu) << 4u));
      if (lane == 0u) mg_store_f16_unaligned(dst_slot + n_blks * 32u + blk * 2u, sc_h);
    }
    return;
  }
  if (codec_id == MG_CODEC_SEL2_HAD_INT4) {
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint base = blk * 64u + lane * 2u;
      float a = float(src[base]);
      float b = float(src[base + 1u]);
      uint idx0 = 0u, idx1 = 0u;
      float val0 = 0.0f, val1 = 0.0f;
      mg_extract_top2_outliers(a, b, lane, idx0, val0, idx1, val1);
      a *= mg_rad_sign(lane * 2u);
      b *= mg_rad_sign(lane * 2u + 1u);
      mg_fwht64_simd_pair(a, b, lane);
      float amax = simd_max(max(fabs(a), fabs(b)));
      float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
      float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      uint qa = uint(clamp(int(rint(a * inv_s)), -7, 7) + 7);
      uint qb = uint(clamp(int(rint(b * inv_s)), -7, 7) + 7);
      device uchar* bp = dst_slot + blk * 42u;
      bp[lane] = uchar((qa & 0xFu) | ((qb & 0xFu) << 4u));
      if (lane == 0u) {
        mg_store_f32_unaligned(bp + 32u, sc);
        mg_store_top2_meta(bp + 36u, idx0, val0, idx1, val1);
      }
    }
    return;
  }
  if (codec_id == MG_CODEC_SEL2_HAD_INT6) {
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint base = blk * 64u + lane * 2u;
      float a = float(src[base]);
      float b = float(src[base + 1u]);
      uint idx0 = 0u, idx1 = 0u;
      float val0 = 0.0f, val1 = 0.0f;
      mg_extract_top2_outliers(a, b, lane, idx0, val0, idx1, val1);
      a *= mg_rad_sign(lane * 2u);
      b *= mg_rad_sign(lane * 2u + 1u);
      mg_fwht64_simd_pair(a, b, lane);
      float amax = simd_max(max(fabs(a), fabs(b)));
      float sc = (amax > 0.0f) ? (amax / 31.0f) : 0.0f;
      float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      device uchar* bp = dst_slot + blk * 58u;
      mg_pack_int6_payload_u8(bp, a, b, inv_s, lane);
      if (lane == 0u) {
        mg_store_f32_unaligned(bp + 48u, sc);
        mg_store_top2_meta(bp + 52u, idx0, val0, idx1, val1);
      }
    }
    return;
  }
  if (codec_id == MG_CODEC_BS46) {
    uint em = mg_bs46_eff_mask(bs46_n_hi, bs46_hi_mask) & ((n_blks >= 32u) ? 0xFFFFFFFFu : ((1u << n_blks) - 1u));
    uint n_hi = popcount(em);
    uint lo_off = n_hi * 48u;
    uint sc_off = lo_off + (n_blks - n_hi) * 32u;
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint base = blk * 64u + lane * 2u;
      float a = float(src[base]);
      float b = float(src[base + 1u]);
      mg_fwht64_simd_pair(a, b, lane);
      float amax = max(simd_max(max(fabs(a), fabs(b))), 1e-8f);
      bool is_hi = ((em >> blk) & 1u) != 0u;
      uint r_idx = popcount(em & ((1u << blk) - 1u));
      if (is_hi) {
        half sc_h = half(amax / 31.0f);
        float inv_s = 1.0f / max(float(sc_h), 1e-8f);
        mg_pack_int6_payload_u8(dst_slot + r_idx * 48u, a, b, inv_s, lane);
        if (lane == 0u) mg_store_f16_unaligned(dst_slot + sc_off + blk * 2u, sc_h);
      } else {
        uint n_idx = blk - r_idx;
        half sc_h = half(amax / 7.0f);
        float inv_s = 1.0f / max(float(sc_h), 1e-8f);
        uint qa = uint(clamp(int(rint(a * inv_s)), -7, 7) + 8);
        uint qb = uint(clamp(int(rint(b * inv_s)), -7, 7) + 8);
        dst_slot[lo_off + n_idx * 32u + lane] = uchar((qa & 0xFu) | ((qb & 0xFu) << 4u));
        if (lane == 0u) mg_store_f16_unaligned(dst_slot + sc_off + blk * 2u, sc_h);
      }
    }
    return;
  }
  if (codec_id == MG_CODEC_TURBOQUANT_4B) {
    if (!is_val) {
      for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 64u + lane * 2u;
        float a = float(src[base]) * mg_rad_sign(lane * 2u);
        float b = float(src[base + 1u]) * mg_rad_sign(lane * 2u + 1u);
        mg_fwht64_simd_pair(a, b, lane);
        float ss = simd_sum(a * a + b * b);
        float rms = max(sqrt(ss * (1.0f / 64.0f)), 1e-8f);
        half sc_h = half(rms);
        float inv_s = 1.0f / max(float(sc_h), 1e-8f);
        uint qa = mg_lloyd_max_g16_quant(a * inv_s);
        uint qb = mg_lloyd_max_g16_quant(b * inv_s);
        dst_slot[blk * 32u + lane] = uchar((qa & 0xFu) | ((qb & 0xFu) << 4u));
        if (lane == 0u) mg_store_f16_unaligned(dst_slot + n_blks * 32u + blk * 2u, sc_h);
      }
    } else {
      float lmin = INFINITY;
      float lmax = -INFINITY;
      for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 64u + lane * 2u;
        float a = float(src[base]);
        float b = float(src[base + 1u]);
        lmin = min(lmin, min(a, b));
        lmax = max(lmax, max(a, b));
      }
      float vmin = mg_tg_min_f32(lmin, lane, sg, 8u, sm_red);
      float vmax = mg_tg_max_f32(lmax, lane, sg, 8u, sm_red);
      float vscale = max((vmax - vmin) / 15.0f, 1e-8f);
      half sc_h = half(vscale);
      half mn_h = half(vmin);
      float inv_s = 1.0f / max(float(sc_h), 1e-8f);
      float mn_f = float(mn_h);
      for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 64u + lane * 2u;
        float a = float(src[base]);
        float b = float(src[base + 1u]);
        uint qa = uint(clamp(int(floor((a - mn_f) * inv_s + 0.5f)), 0, 15));
        uint qb = uint(clamp(int(floor((b - mn_f) * inv_s + 0.5f)), 0, 15));
        dst_slot[blk * 32u + lane] = uchar((qa & 0xFu) | ((qb & 0xFu) << 4u));
      }
      if (sg == 0u && lane == 0u) {
        mg_store_f16_unaligned(dst_slot + (D >> 1u), sc_h);
        mg_store_f16_unaligned(dst_slot + (D >> 1u) + 2u, mn_h);
      }
    }
    return;
  }
  if (codec_id == MG_CODEC_INT4_RHT_ZP) {
    float lmin = INFINITY;
    float lmax = -INFINITY;
    float ra0 = 0.0f, rb0 = 0.0f;
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint base = blk * 64u + lane * 2u;
      float a = float(src[base]);
      float b = float(src[base + 1u]);
      if (!rht_zp_no_rht) {
        a *= mg_rad_sign(lane * 2u);
        b *= mg_rad_sign(lane * 2u + 1u);
        mg_fwht64_simd_pair(a, b, lane);
      }
      if (blk == sg) {
        ra0 = a;
        rb0 = b;
      }
      lmin = min(lmin, min(a, b));
      lmax = max(lmax, max(a, b));
    }
    float vmin = mg_tg_min_f32(lmin, lane, sg, 8u, sm_red);
    float vmax = mg_tg_max_f32(lmax, lane, sg, 8u, sm_red);
    float scale = max((vmax - vmin) / 15.0f, 1e-6f);
    float zp_raw = -vmin / scale;
    int zp_i = clamp(int(zp_raw >= 0.0f ? (zp_raw + 0.5f) : (zp_raw - 0.5f)), 0, 15);
    uint scale_bits = as_type<uint>(scale);
    uint packed_sc_bits = (scale_bits & 0xFFFFFFF0u) | (uint(zp_i) & 0xFu);
    float eff_scale = as_type<float>(packed_sc_bits & 0xFFFFFFF0u);
    float inv_s = 1.0f / max(eff_scale, 1e-6f);
    float zp_f = float(zp_i);
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      float a, b;
      if (blk == sg) {
        a = ra0;
        b = rb0;
      } else {
        uint base = blk * 64u + lane * 2u;
        a = float(src[base]);
        b = float(src[base + 1u]);
        if (!rht_zp_no_rht) {
          a *= mg_rad_sign(lane * 2u);
          b *= mg_rad_sign(lane * 2u + 1u);
          mg_fwht64_simd_pair(a, b, lane);
        }
      }
      float sa = a * inv_s + zp_f;
      float sb = b * inv_s + zp_f;
      uint qa = uint(clamp(int(sa >= 0.0f ? (sa + 0.5f) : (sa - 0.5f)), 0, 15));
      uint qb = uint(clamp(int(sb >= 0.0f ? (sb + 0.5f) : (sb - 0.5f)), 0, 15));
      dst_slot[blk * 32u + lane] = uchar((qa & 0xFu) | ((qb & 0xFu) << 4u));
    }
    if (sg == 0u && lane == 0u) {
      mg_store_u32_unaligned(dst_slot + (D >> 1u), packed_sc_bits);
    }
    return;
  }
}

// Grid: (num_tokens * n_kv_heads, 1, 1), TG: (256, 1, 1)
[[kernel]] void mg_kv_compressed_store(
    const device bfloat* k_in          [[buffer(0)]],
    const device bfloat* v_in          [[buffer(1)]],
    device uchar* k_pool               [[buffer(2)]],
    device uchar* v_pool               [[buffer(3)]],
    const device long* slot_mapping    [[buffer(4)]],
    const device uchar* page_codec_id  [[buffer(5)]],
    const device ulong* page_byte_off  [[buffer(6)]],
    const device uint* page_slot_bytes [[buffer(7)]],
    const device uchar* bos_mask       [[buffer(8)]],
    device uchar* slot_bos_flags       [[buffer(9)]],
    constant MgKvStoreDesc& cfg        [[buffer(10)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]) {
  uint tok = tgid / cfg.n_kv_heads;
  uint kv_h = tgid % cfg.n_kv_heads;
  if (tok >= cfg.num_tokens) return;

  long slot = slot_mapping[tok];
  if (slot < 0l) return;

  ulong phys_page = ulong(slot) / ulong(cfg.page_size);
  ulong slot_in_page = ulong(slot) % ulong(cfg.page_size);

  bool is_bos = ((cfg.flags & MG_KV_FLAG_HAS_BOS_MASK) != 0u) && (bos_mask[tok] != 0u);
  if ((cfg.flags & MG_KV_FLAG_WRITE_SLOT_BOS) != 0u && kv_h == 0u && sg == 0u && lane == 0u) {
    slot_bos_flags[ulong(slot)] = is_bos ? uchar(1u) : uchar(0u);
  }

  uint codec = is_bos ? MG_CODEC_BF16 : uint(page_codec_id[phys_page]);
  bool k_eq_v = (cfg.flags & MG_KV_FLAG_K_EQ_V) != 0u;
  bool rht_no_rht = (cfg.flags & MG_KV_FLAG_RHT_ZP_NO_RHT) != 0u;

  ulong page_off = ((cfg.flags & MG_KV_FLAG_PAGE_BYTE_OFF) != 0u)
      ? page_byte_off[phys_page]
      : (phys_page * ulong(cfg.stride_page_bytes));
  uint slot_stride = ((cfg.flags & MG_KV_FLAG_PAGE_SLOT_BYTES) != 0u)
      ? page_slot_bytes[phys_page]
      : ((cfg.stride_slot_bytes != 0u)
          ? cfg.stride_slot_bytes
          : mg_kv_codec_slot_bytes_dev(codec, cfg.head_dim, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, false));
  ulong head_stride = ulong(cfg.page_size) * ulong(slot_stride);
  ulong dst_off = page_off + ulong(kv_h) * head_stride + slot_in_page * ulong(slot_stride);

  threadgroup float sm_red[16];
  const device bfloat* k_src = k_in + (ulong(tok) * cfg.n_kv_heads + kv_h) * cfg.head_dim;
  const bool block_indep = (codec == MG_CODEC_BF16 || codec == MG_CODEC_HAD_INT4 || codec == MG_CODEC_HAD_INT6 ||
                            codec == MG_CODEC_HAD_INT8 || codec == MG_CODEC_SEL2_HAD_INT4 ||
                            codec == MG_CODEC_SEL2_HAD_INT6 || codec == MG_CODEC_BS46);
  if (block_indep && !k_eq_v && cfg.head_dim == 128u) {
    // Parallel K (sg=0,1) + V (sg=2,3) simultaneous encode with ZERO TG barriers!
    if (sg < 2u) {
      mg_store_vec_codec(
          k_src, k_pool + dst_off, codec, 128u,
          cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, false, rht_no_rht, sg, lane, sm_red);
    } else if (sg < 4u) {
      uint v_slot_stride = ((cfg.flags & MG_KV_FLAG_PAGE_SLOT_BYTES) != 0u)
          ? page_slot_bytes[phys_page]
          : ((cfg.stride_slot_bytes != 0u)
              ? cfg.stride_slot_bytes
              : mg_kv_codec_slot_bytes_dev(codec, 128u, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true));
      ulong v_head_stride = ulong(cfg.page_size) * ulong(v_slot_stride);
      ulong v_dst_off = page_off + ulong(kv_h) * v_head_stride + slot_in_page * ulong(v_slot_stride);
      const device bfloat* v_src = v_in + (ulong(tok) * cfg.n_kv_heads + kv_h) * 128ul;
      mg_store_vec_codec(
          v_src, v_pool + v_dst_off, codec, 128u,
          cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true, rht_no_rht, sg - 2u, lane, sm_red);
    }
    return;
  }
  mg_store_vec_codec(
      k_src, k_pool + dst_off, codec, cfg.head_dim,
      cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, false, rht_no_rht, sg, lane, sm_red);

  if (!k_eq_v) {
    uint v_slot_stride = ((cfg.flags & MG_KV_FLAG_PAGE_SLOT_BYTES) != 0u)
        ? page_slot_bytes[phys_page]
        : ((cfg.stride_slot_bytes != 0u)
            ? cfg.stride_slot_bytes
            : mg_kv_codec_slot_bytes_dev(codec, cfg.head_dim, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true));
    ulong v_head_stride = ulong(cfg.page_size) * ulong(v_slot_stride);
    ulong v_dst_off = page_off + ulong(kv_h) * v_head_stride + slot_in_page * ulong(v_slot_stride);
    const device bfloat* v_src = v_in + (ulong(tok) * cfg.n_kv_heads + kv_h) * cfg.head_dim;
    mg_store_vec_codec(
        v_src, v_pool + v_dst_off, codec, cfg.head_dim,
        cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true, rht_no_rht, sg, lane, sm_red);
  }
}

// Precomputes Kalomaze 27-bit (6+7+7+7b) ADC LUT [B*q_len, H_q, vecs8, 448] in half.
// Grid: (vecs8, B * q_len * H_q, 1), TG: (256, 1, 1).
[[kernel]] void mg_rvq_27b_build_adc_lut(
    const device bfloat* Q             [[buffer(0)]],
    const device uchar* rvq_remap      [[buffer(1)]],
    const device half4* rvq_codebooks  [[buffer(2)]], // [4, 256, 2]
    const device half4* rvq_mu         [[buffer(3)]], // [vecs8 * 2]
    device half* adc_lut_out           [[buffer(4)]], // [B*q_len*H_q, vecs8, 448]
    constant MgMixedAttnDesc& cfg      [[buffer(5)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]) {
  uint v = tgid.x;
  uint row = tgid.y;
  uint vecs8 = cfg.head_dim >> 3u;
  uint total_rows = cfg.batch_size * cfg.q_len * cfg.n_q_heads;
  if (v >= vecs8 || row >= total_rows) return;

  const device bfloat* qp = Q + ulong(row) * cfg.head_dim + v * 8u;
  float4 qlo = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
  float4 qhi = float4(float(qp[4]), float(qp[5]), float(qp[6]), float(qp[7]));
  float4 mlo = float4(rvq_mu[v * 2u]);
  float4 mhi = float4(rvq_mu[v * 2u + 1u]);
  float q_dot_mu = dot(mlo, qlo) + dot(mhi, qhi);
  float4 qslo = qlo * cfg.rvq_body_std;
  float4 qshi = qhi * cfg.rvq_body_std;

  ulong rbase = ulong(v) * 448u;
  device half* out_v = adc_lut_out + (ulong(row) * vecs8 + v) * 448u;
  for (uint e = tid; e < 448u; e += 256u) {
    uint stage = (e < 64u) ? 0u : ((e < 192u) ? 1u : ((e < 320u) ? 2u : 3u));
    uint cid = uint(rvq_remap[rbase + e]);
    ulong cb_off = (ulong(stage) * 256u + cid) * 2u;
    float4 clo = float4(rvq_codebooks[cb_off]);
    float4 chi = float4(rvq_codebooks[cb_off + 1u]);
    float val = dot(clo, qslo) + dot(chi, qshi);
    if (stage == 0u) val += q_dot_mu;
    out_v[e] = half(val);
  }
}

// Helper: decode one 64-elem block `blk` of a KV slot into `sm_dst[0..63]`
inline void mg_decode_kv_block_to_smem(
    const device uchar* slot_ptr,
    uint codec_id,
    uint D,
    uint blk,
    uint bs46_n_hi,
    uint bs46_hi_mask,
    bool is_val,
    bool rht_no_rht,
    bool ortho_cancelled,
    const device uchar* rvq_remap,
    const device half4* rvq_codebooks,
    const device half4* rvq_mu,
    float rvq_body_std,
    uint lane,
    threadgroup float* sm_dst) {
  uint n_blks = D >> 6u;
  if (codec_id == MG_CODEC_BF16) {
    uint base = blk * 64u + lane * 2u;
    float a = float(mg_load_bf16_unaligned(slot_ptr + base * 2u));
    float b = float(mg_load_bf16_unaligned(slot_ptr + (base + 1u) * 2u));
    if (ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[lane * 2u] = a;
    sm_dst[lane * 2u + 1u] = b;
    return;
  }
  if (codec_id == MG_CODEC_HAD_INT8) {
    float s = float(mg_load_f16_unaligned(slot_ptr + n_blks * 64u + blk * 2u));
    float a = float(char(slot_ptr[blk * 64u + lane * 2u])) * s;
    float b = float(char(slot_ptr[blk * 64u + lane * 2u + 1u])) * s;
    if (!ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[lane * 2u] = a;
    sm_dst[lane * 2u + 1u] = b;
    return;
  }
  if (codec_id == MG_CODEC_HAD_INT6) {
    float s = float(mg_load_f16_unaligned(slot_ptr + n_blks * 48u + blk * 2u));
    float a, b;
    mg_unpack_int6_pair_u8(slot_ptr + blk * 48u, lane, s, a, b);
    if (!ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[lane * 2u] = a;
    sm_dst[lane * 2u + 1u] = b;
    return;
  }
  if (codec_id == MG_CODEC_HAD_INT4) {
    float s = float(mg_load_f16_unaligned(slot_ptr + n_blks * 32u + blk * 2u));
    uchar byte = slot_ptr[blk * 32u + lane];
    float a = float(int(byte & 0xFu) - 8) * s;
    float b = float(int((byte >> 4u) & 0xFu) - 8) * s;
    if (!ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[lane * 2u] = a;
    sm_dst[lane * 2u + 1u] = b;
    return;
  }
  if (codec_id == MG_CODEC_SEL2_HAD_INT4) {
    const device uchar* bp = slot_ptr + blk * 42u;
    float s = mg_load_f32_unaligned(bp + 32u);
    uchar byte = bp[lane];
    float a = float(int(byte & 0xFu) - 7) * s;
    float b = float(int((byte >> 4u) & 0xFu) - 7) * s;
    mg_fwht64_simd_pair(a, b, lane);
    uint ia = lane * 2u;
    uint ib = lane * 2u + 1u;
    a *= mg_rad_sign(ia);
    b *= mg_rad_sign(ib);
    mg_add_top2_meta(bp + 36u, ia, ib, a, b);
    if (ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[ia] = a;
    sm_dst[ib] = b;
    return;
  }
  if (codec_id == MG_CODEC_SEL2_HAD_INT6) {
    const device uchar* bp = slot_ptr + blk * 58u;
    float s = mg_load_f32_unaligned(bp + 48u);
    float a, b;
    mg_unpack_int6_pair_u8(bp, lane, s, a, b);
    mg_fwht64_simd_pair(a, b, lane);
    uint ia = lane * 2u;
    uint ib = lane * 2u + 1u;
    a *= mg_rad_sign(ia);
    b *= mg_rad_sign(ib);
    mg_add_top2_meta(bp + 52u, ia, ib, a, b);
    if (ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[ia] = a;
    sm_dst[ib] = b;
    return;
  }
  if (codec_id == MG_CODEC_BS46) {
    uint em = mg_bs46_eff_mask(bs46_n_hi, bs46_hi_mask) & ((n_blks >= 32u) ? 0xFFFFFFFFu : ((1u << n_blks) - 1u));
    uint n_hi = popcount(em);
    uint lo_off = n_hi * 48u;
    uint sc_off = lo_off + (n_blks - n_hi) * 32u;
    float s = float(mg_load_f16_unaligned(slot_ptr + sc_off + blk * 2u));
    bool is_hi = ((em >> blk) & 1u) != 0u;
    uint r_idx = popcount(em & ((1u << blk) - 1u));
    float a, b;
    if (is_hi) {
      mg_unpack_int6_pair_u8(slot_ptr + r_idx * 48u, lane, s, a, b);
    } else {
      uint n_idx = blk - r_idx;
      uchar byte = slot_ptr[lo_off + n_idx * 32u + lane];
      a = float(int(byte & 0xFu) - 8) * s;
      b = float(int((byte >> 4u) & 0xFu) - 8) * s;
    }
    if (!ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[lane * 2u] = a;
    sm_dst[lane * 2u + 1u] = b;
    return;
  }
  if (codec_id == MG_CODEC_TURBOQUANT_4B) {
    uchar byte = slot_ptr[blk * 32u + lane];
    float a, b;
    if (!is_val) {
      float s = float(mg_load_f16_unaligned(slot_ptr + n_blks * 32u + blk * 2u));
      a = MG_LLOYD_MAX_G16[byte & 0xFu] * s;
      b = MG_LLOYD_MAX_G16[(byte >> 4u) & 0xFu] * s;
      mg_fwht64_simd_pair(a, b, lane);
      a *= mg_rad_sign(lane * 2u);
      b *= mg_rad_sign(lane * 2u + 1u);
    } else {
      float s = float(mg_load_f16_unaligned(slot_ptr + (D >> 1u)));
      float mn = float(mg_load_f16_unaligned(slot_ptr + (D >> 1u) + 2u));
      a = float(byte & 0xFu) * s + mn;
      b = float((byte >> 4u) & 0xFu) * s + mn;
    }
    if (ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[lane * 2u] = a;
    sm_dst[lane * 2u + 1u] = b;
    return;
  }
  if (codec_id == MG_CODEC_INT4_RHT_ZP) {
    uint packed_bits = mg_load_u32_unaligned(slot_ptr + (D >> 1u));
    float zp = float(packed_bits & 0xFu);
    float s = as_type<float>(packed_bits & 0xFFFFFFF0u);
    uchar byte = slot_ptr[blk * 32u + lane];
    float a = (float(byte & 0xFu) - zp) * s;
    float b = (float((byte >> 4u) & 0xFu) - zp) * s;
    if (!rht_no_rht) {
      mg_fwht64_simd_pair(a, b, lane);
      a *= mg_rad_sign(lane * 2u);
      b *= mg_rad_sign(lane * 2u + 1u);
    }
    if (ortho_cancelled) {
      mg_fwht64_simd_pair(a, b, lane);
    }
    sm_dst[lane * 2u] = a;
    sm_dst[lane * 2u + 1u] = b;
    return;
  }
  if (codec_id == MG_CODEC_RVQ_27B) {
    uint lv = lane >> 2u;
    uint sub = lane & 3u;
    uint v = blk * 8u + lv;
    const device uint* row_w = reinterpret_cast<const device uint*>(slot_ptr);
    uint u27 = mg_unpack_27b(row_w, v);
    ulong rbase = ulong(v) * 448u;
    uint c0 = uint(rvq_remap[rbase + (u27 & 63u)]);
    uint c1 = uint(rvq_remap[rbase + 64u + ((u27 >> 6u) & 127u)]);
    uint c2 = uint(rvq_remap[rbase + 192u + ((u27 >> 13u) & 127u)]);
    uint c3 = uint(rvq_remap[rbase + 320u + ((u27 >> 20u) & 127u)]);
    uint hi_half = sub >> 1u;
    float4 sum4 = (float4(rvq_codebooks[(0u * 256u + c0) * 2u + hi_half])
                 + float4(rvq_codebooks[(1u * 256u + c1) * 2u + hi_half])
                 + float4(rvq_codebooks[(2u * 256u + c2) * 2u + hi_half])
                 + float4(rvq_codebooks[(3u * 256u + c3) * 2u + hi_half])) * rvq_body_std
                 + float4(rvq_mu[v * 2u + hi_half]);
    uint dst_i = lv * 8u + sub * 2u;
    if ((sub & 1u) == 0u) {
      sm_dst[dst_i] = sum4.x;
      sm_dst[dst_i + 1u] = sum4.y;
    } else {
      sm_dst[dst_i] = sum4.z;
      sm_dst[dst_i + 1u] = sum4.w;
    }
    return;
  }
}

// BlockSplit Mixed-Decode Paged Split-K FlashDecode Attention.
// Handles heterogeneous per-page codecs (BF16 BOS/hot, HAD_INT8/6/4, BS46,
// TURBOQUANT_4B, INT4_RHT_ZP, SEL2_HAD_INT4/6, RVQ_27B ADC LUT) inside ONE
// single online-softmax pass, amortized over q_len (up to 4/TG, >4 via grid.z) x GQA heads!
// Grid: (batch_size * n_kv_heads, num_splits, gqa_tiles * q_tiles), TG: (256, 1, 1)
// where gqa_tiles = ceil((n_q_heads / n_kv_heads) / 8), q_tiles = ceil(q_len / 4).
[[kernel]] void mg_paged_mixed_flash_decode_split(
    const device bfloat* Q             [[buffer(0)]],
    const device uchar* k_pool         [[buffer(1)]],
    const device uchar* v_pool         [[buffer(2)]],
    const device int* block_table      [[buffer(3)]],
    const device int* seq_lens         [[buffer(4)]],
    const device uchar* page_codec_id  [[buffer(5)]],
    const device ulong* page_byte_off  [[buffer(6)]],
    const device uint* page_slot_bytes [[buffer(7)]],
    const device uchar* slot_bos_flags [[buffer(8)]],
    const device bfloat* rel_q         [[buffer(9)]],
    const device bfloat* rel_logits_p  [[buffer(10)]],
    const device int* q_positions      [[buffer(11)]],
    const device int* sparse_indices   [[buffer(12)]],
    const device float* rope_cos       [[buffer(13)]],
    const device float* rope_sin       [[buffer(14)]],
    const device half* rvq_adc_lut     [[buffer(15)]],
    const device uchar* rvq_remap      [[buffer(16)]],
    const device half4* rvq_codebooks  [[buffer(17)]],
    const device half4* rvq_mu         [[buffer(18)]],
    device float* O_part               [[buffer(19)]],
    device float* m_part               [[buffer(20)]],
    device float* l_part               [[buffer(21)]],
    constant MgMixedAttnDesc& cfg      [[buffer(22)]],
    const device bfloat* k_norm_w      [[buffer(23)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]) {
  uint b = tgid.x / cfg.n_kv_heads;
  uint kv_h = tgid.x % cfg.n_kv_heads;
  uint split_id = tgid.y;
  if (b >= cfg.batch_size || split_id >= cfg.num_splits) return;

  uint gqa = cfg.n_q_heads / cfg.n_kv_heads;
  uint gqa_tiles = (gqa + 7u) >> 3u;
  uint gqa_tile = tgid.z % gqa_tiles;
  uint q_tile = tgid.z / gqa_tiles;
  uint q_base = q_tile * 4u;
  if (q_base >= cfg.q_len) return;
  uint q_cnt = min(4u, cfg.q_len - q_base);

  uint qh_in_kv = gqa_tile * 8u + sg;
  bool head_active = (qh_in_kv < gqa);
  uint qh = kv_h * gqa + (head_active ? qh_in_kv : 0u);

  uint D = cfg.head_dim;
  uint d_iters = (D + 31u) >> 5u; // <= 16 for D <= 512
  uint n_blks = D >> 6u;
  uint seq_len = uint(max(seq_lens[b], 0));

  bool k_eq_v = (cfg.flags & MG_ATTN_FLAG_K_EQ_V) != 0u;
  bool use_page_off = (cfg.flags & MG_ATTN_FLAG_PAGE_BYTE_OFF) != 0u;
  bool use_page_slot_b = (cfg.flags & MG_ATTN_FLAG_PAGE_SLOT_BYTES) != 0u;
  bool use_slot_bos = (cfg.flags & MG_ATTN_FLAG_SLOT_BOS) != 0u;
  bool use_keqv_rope = (cfg.flags & MG_ATTN_FLAG_KEQV_ROPE) != 0u;
  bool use_keqv_k_norm = (cfg.flags & MG_ATTN_FLAG_KEQV_K_NORM) != 0u;
  bool use_rvq_adc = (cfg.flags & MG_ATTN_FLAG_RVQ_ADC_LUT) != 0u;
  bool rht_no_rht = (cfg.flags & MG_ATTN_FLAG_RHT_ZP_NO_RHT) != 0u;
  bool ortho_cancelled = ((cfg.flags & MG_ATTN_FLAG_ORTHO_CANCELLED) != 0u) &&
      !use_keqv_rope && !use_keqv_k_norm && !use_rvq_adc && ((D & 63u) == 0u);

  float q_reg[4][16];
  float acc[4][16];
  float m_max[4];
  float l_sum[4];
  int q_pos_reg[4];
  float rq_reg[4];

  bool has_q_pos = (cfg.flags & MG_ATTN_FLAG_HAS_Q_POS) != 0u;
  bool use_rel = (cfg.d_rel > 0u && cfg.rel_extent > 0u);
  bool rel_clamp = (cfg.flags & MG_ATTN_FLAG_REL_CLAMP) != 0u;

  for (uint qi = 0u; qi < 4u; ++qi) {
    uint q_idx = q_base + min(qi, q_cnt - 1u);
    q_pos_reg[qi] = has_q_pos
        ? q_positions[b * cfg.q_len + q_idx]
        : (int(seq_len) - int(cfg.q_len) + int(q_idx));
    const device bfloat* qp = Q + (ulong(b * cfg.q_len + q_idx) * cfg.n_q_heads + qh) * D;
    for (uint i = 0u; i < 16u; ++i) {
      uint d = lane + i * 32u;
      q_reg[qi][i] = (head_active && d < D) ? float(qp[d]) : 0.0f;
      acc[qi][i] = 0.0f;
    }
    if (ortho_cancelled && head_active) {
      for (uint blk = 0u; blk < n_blks; ++blk) {
        float qa = q_reg[qi][blk * 2u];
        float qb = q_reg[qi][blk * 2u + 1u];
        mg_fwht64_simd_pair(qa, qb, lane);
        q_reg[qi][blk * 2u] = qa;
        q_reg[qi][blk * 2u + 1u] = qb;
      }
    }
    m_max[qi] = -INFINITY;
    l_sum[qi] = 0.0f;
    if (use_rel && head_active && lane < cfg.d_rel) {
      rq_reg[qi] = float(rel_q[(ulong(b * cfg.q_len + q_idx) * cfg.n_q_heads + qh) * cfg.d_rel + lane]);
    } else {
      rq_reg[qi] = 0.0f;
    }
  }

  bool use_sparse = (cfg.flags & MG_ATTN_FLAG_SPARSE_IDX) != 0u;
  uint w_start = 0u;
  if (!use_sparse && cfg.sliding_window > 0u) {
    int min_qpos = q_pos_reg[0];
    for (uint qi = 1u; qi < q_cnt; ++qi) min_qpos = min(min_qpos, q_pos_reg[qi]);
    int lo = min_qpos - int(cfg.sliding_window) + 1;
    if (lo > 0) w_start = uint(lo);
  }
  uint w_end = use_sparse ? cfg.sparse_len : seq_len;
  uint total_items = (w_end > w_start) ? (w_end - w_start) : 0u;
  uint items_per_split = (total_items + cfg.num_splits - 1u) / cfg.num_splits;
  uint i_start = w_start + split_id * items_per_split;
  uint i_end = min(i_start + items_per_split, w_end);

  threadgroup float sm_k[2 * 512];
  threadgroup float sm_v[2 * 512];
  threadgroup int sm_kpos[2];
  threadgroup uint sm_codec[2];
  threadgroup ulong sm_k_off[2];
  threadgroup ulong sm_v_off[2];

  const device int* btbl = block_table + ulong(b) * cfg.max_pages_per_seq;
  uint vecs8 = D >> 3u;

  for (uint t = i_start; t < i_end; t += 2u) {
    uint cnt = min(2u, i_end - t);
    if (sg == 0u && lane < cnt) {
      int kpos = use_sparse ? sparse_indices[ulong(b) * cfg.sparse_stride + (t + lane)] : int(t + lane);
      if (kpos < 0 || uint(kpos) >= seq_len) {
        sm_kpos[lane] = -1;
        sm_codec[lane] = MG_CODEC_BF16;
        sm_k_off[lane] = 0ul;
        sm_v_off[lane] = 0ul;
      } else {
        uint lp = uint(kpos) / cfg.page_size;
        uint slot_in_p = uint(kpos) % cfg.page_size;
        int pp_i = btbl[lp];
        if (pp_i < 0) {
          sm_kpos[lane] = -1;
          sm_codec[lane] = MG_CODEC_BF16;
          sm_k_off[lane] = 0ul;
          sm_v_off[lane] = 0ul;
        } else {
          ulong pp = ulong(pp_i);
          ulong phys_slot = pp * ulong(cfg.page_size) + ulong(slot_in_p);
          uint codec = (use_slot_bos && slot_bos_flags[phys_slot] != 0u)
              ? MG_CODEC_BF16 : uint(page_codec_id[pp]);
          ulong poff = use_page_off ? page_byte_off[pp] : (pp * ulong(cfg.stride_page_bytes));
          uint ks = use_page_slot_b ? page_slot_bytes[pp]
              : ((cfg.stride_slot_bytes != 0u)
                  ? cfg.stride_slot_bytes
                  : mg_kv_codec_slot_bytes_dev(codec, D, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, false));
          uint vs = use_page_slot_b ? page_slot_bytes[pp]
              : ((cfg.stride_slot_bytes != 0u)
                  ? cfg.stride_slot_bytes
                  : mg_kv_codec_slot_bytes_dev(codec, D, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true));
          sm_kpos[lane] = kpos;
          sm_codec[lane] = codec;
          sm_k_off[lane] = poff + (ulong(kv_h) * cfg.page_size + slot_in_p) * ks;
          sm_v_off[lane] = poff + (ulong(kv_h) * cfg.page_size + slot_in_p) * vs;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cooperative amortized KV tile decode into TG-SRAM across all 8 simdgroups!
    uint total_work = cnt * n_blks;
    for (uint work = sg; work < total_work; work += 8u) {
      uint ki = work / n_blks;
      uint blk = work % n_blks;
      if (sm_kpos[ki] < 0) continue;
      uint codec = sm_codec[ki];
      bool rvq_adc_skip_k = (codec == MG_CODEC_RVQ_27B) && use_rvq_adc;
      if (!rvq_adc_skip_k) {
        mg_decode_kv_block_to_smem(
            k_pool + sm_k_off[ki], codec, D, blk,
            cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, false, rht_no_rht, ortho_cancelled,
            rvq_remap, rvq_codebooks, rvq_mu, cfg.rvq_body_std,
            lane, sm_k + ki * D + blk * 64u);
      }
      if (!k_eq_v) {
        mg_decode_kv_block_to_smem(
            v_pool + sm_v_off[ki], codec, D, blk,
            cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true, rht_no_rht, ortho_cancelled,
            rvq_remap, rvq_codebooks, rvq_mu, cfg.rvq_body_std,
            lane, sm_v + ki * D + blk * 64u);
      } else if (rvq_adc_skip_k) {
        // k_eq_v + RVQ_27B ADC: K used ADC LUT, decode shared V into sm_v
        mg_decode_kv_block_to_smem(
            k_pool + sm_k_off[ki], codec, D, blk,
            cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true, rht_no_rht, ortho_cancelled,
            rvq_remap, rvq_codebooks, rvq_mu, cfg.rvq_body_std,
            lane, sm_v + ki * D + blk * 64u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Score & online-softmax accumulate across all q_cnt tokens x 8 GQA heads
    if (head_active) {
      for (uint ki = 0u; ki < cnt; ++ki) {
        int kpos = sm_kpos[ki];
        if (kpos < 0) continue;
        uint codec = sm_codec[ki];
        bool rvq_adc_k = (codec == MG_CODEC_RVQ_27B) && use_rvq_adc;
        const threadgroup float* kv_v_ptr = (k_eq_v && !rvq_adc_k) ? (sm_k + ki * D) : (sm_v + ki * D);
        const threadgroup float* kv_k_ptr = sm_k + ki * D;

        // Preload K/V slices into registers for reuse across all q_cnt query tokens
        float k_loc[16];
        float v_loc[16];
        if (!rvq_adc_k) {
          for (uint i = 0u; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            float kv = (d < D) ? kv_k_ptr[d] : 0.0f;
            k_loc[i] = kv;
            v_loc[i] = k_eq_v ? kv : ((d < D) ? kv_v_ptr[d] : 0.0f);
          }
          if (k_eq_v && use_keqv_k_norm) {
            float ss = 0.0f;
            for (uint i = 0u; i < d_iters; ++i) {
              uint d = lane + i * 32u;
              if (d < D) ss += k_loc[i] * k_loc[i];
            }
            float inv_rms = rsqrt(simd_sum(ss) / float(D) + cfg.k_norm_eps);
            for (uint i = 0u; i < d_iters; ++i) {
              uint d = lane + i * 32u;
              if (d < D) k_loc[i] = k_loc[i] * inv_rms * float(k_norm_w[d]);
            }
          }
          if (k_eq_v && use_keqv_rope && cfg.rope_half_dim > 0u) {
            uint rhd = cfg.rope_half_dim;
            uint r_iters = (rhd + 31u) >> 5u;
            uint h_off_iters = rhd >> 5u;
            for (uint ri = 0u; ri < r_iters; ++ri) {
              uint rd = lane + ri * 32u;
              if (rd < rhd && (ri + h_off_iters) < d_iters) {
                float c = rope_cos[ulong(kpos) * rhd + rd];
                float sn = rope_sin[ulong(kpos) * rhd + rd];
                float x0 = k_loc[ri];
                float x1 = k_loc[ri + h_off_iters];
                k_loc[ri] = x0 * c - x1 * sn;
                k_loc[ri + h_off_iters] = x1 * c + x0 * sn;
              }
            }
          }
        } else {
          for (uint i = 0u; i < d_iters; ++i) {
            uint d = lane + i * 32u;
            v_loc[i] = (d < D) ? kv_v_ptr[d] : 0.0f;
          }
        }

        // Unpack RVQ 27-bit codes once per token for ADC LUT across all q_cnt queries
        uint u27_0 = 0u, u27_1 = 0u;
        if (rvq_adc_k) {
          const device uint* row_w = reinterpret_cast<const device uint*>(k_pool + sm_k_off[ki]);
          if (lane < vecs8) u27_0 = mg_unpack_27b(row_w, lane);
          if (lane + 32u < vecs8) u27_1 = mg_unpack_27b(row_w, lane + 32u);
        }

        const bool use_tree_mask = ((cfg.flags & MG_ATTN_FLAG_TREE_MASK) != 0u) && ((cfg.tree_mask_lo | cfg.tree_mask_hi) != 0u);
        const ulong tree_mask = ulong(cfg.tree_mask_lo) | (ulong(cfg.tree_mask_hi) << 32ul);
        const int prefix_len = int(seq_len) - int(cfg.q_len);
        const int eff_kpos = (use_tree_mask && has_q_pos && kpos >= prefix_len && uint(kpos - prefix_len) < cfg.q_len)
            ? q_positions[b * cfg.q_len + uint(kpos - prefix_len)]
            : kpos;

        for (uint qi = 0u; qi < q_cnt; ++qi) {
          if (use_tree_mask && kpos >= prefix_len) {
            uint k_slot = uint(kpos - prefix_len);
            uint q_slot = q_base + qi;
            if (k_slot >= 8u || q_slot >= 8u || ((tree_mask >> (q_slot * 8u + k_slot)) & 1ul) == 0ul) continue;
          }
          int dist = q_pos_reg[qi] - eff_kpos;
          if (dist < 0) continue;
          if (cfg.sliding_window > 0u && uint(dist) >= cfg.sliding_window) continue;

          float qk_part = 0.0f;
          if (rvq_adc_k) {
            uint q_idx = q_base + qi;
            ulong q_row = ulong(b * cfg.q_len + q_idx) * cfg.n_q_heads + qh;
            const device half* lut = rvq_adc_lut + q_row * ulong(vecs8) * 448ul;
            if (lane < vecs8) {
              ulong lb = ulong(lane) * 448ul;
              qk_part += float(lut[lb + (u27_0 & 63u)])
                       + float(lut[lb + 64u + ((u27_0 >> 6u) & 127u)])
                       + float(lut[lb + 192u + ((u27_0 >> 13u) & 127u)])
                       + float(lut[lb + 320u + ((u27_0 >> 20u) & 127u)]);
            }
            if (lane + 32u < vecs8) {
              ulong lb = ulong(lane + 32u) * 448ul;
              qk_part += float(lut[lb + (u27_1 & 63u)])
                       + float(lut[lb + 64u + ((u27_1 >> 6u) & 127u)])
                       + float(lut[lb + 192u + ((u27_1 >> 13u) & 127u)])
                       + float(lut[lb + 320u + ((u27_1 >> 20u) & 127u)]);
            }
          } else {
            for (uint i = 0u; i < d_iters; ++i) {
              qk_part += float(q_reg[qi][i]) * k_loc[i];
            }
          }

          float rel_part = 0.0f;
          if (use_rel && lane < cfg.d_rel) {
            bool in_rel = uint(dist) < cfg.rel_extent;
            if (in_rel || rel_clamp) {
              uint ridx = min(uint(dist), cfg.rel_extent - 1u);
              rel_part = rq_reg[qi] * float(rel_logits_p[ulong(lane) * cfg.rel_extent + ridx]);
            }
          }

          float score = simd_sum(qk_part * cfg.scale + rel_part);
          if (cfg.logit_softcap > 0.0f) {
            score = cfg.logit_softcap * tanh(score / cfg.logit_softcap);
          }

          float m_new = max(m_max[qi], score);
          float alpha = exp(m_max[qi] - m_new);
          float p = exp(score - m_new);
          l_sum[qi] = l_sum[qi] * alpha + p;
          for (uint i = 0u; i < d_iters; ++i) {
            acc[qi][i] = acc[qi][i] * alpha + p * v_loc[i];
          }
          m_max[qi] = m_new;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (head_active) {
    for (uint qi = 0u; qi < q_cnt; ++qi) {
      uint q_idx = q_base + qi;
      ulong row_h = ulong(b * cfg.q_len + q_idx) * cfg.n_q_heads + qh;
      ulong sidx = row_h * cfg.num_splits + split_id;
      device float* op = O_part + sidx * D;
      for (uint i = 0u; i < d_iters; ++i) {
        uint d = lane + i * 32u;
        if (d < D) op[d] = acc[qi][i];
      }
      if (lane == 0u) {
        m_part[sidx] = m_max[qi];
        l_part[sidx] = l_sum[qi];
      }
    }
  }
}

template <uint Q_TILE>
static inline void mg_paged_mixed_flash_decode_split_d128_impl(
    const device bfloat* Q,
    const device uchar* k_pool,
    const device uchar* v_pool,
    const device int* block_table,
    const device int* seq_lens,
    const device uchar* page_codec_id,
    const device ulong* page_byte_off,
    const device uint* page_slot_bytes,
    const device uchar* slot_bos_flags,
    const device bfloat* rel_q,
    const device bfloat* rel_logits_p,
    const device int* q_positions,
    const device int* sparse_indices,
    const device uchar* rvq_remap,
    const device half4* rvq_codebooks,
    const device half4* rvq_mu,
    device float* O_part,
    device float* m_part,
    device float* l_part,
    const device float* attn_sink,
    const device bfloat* gate_attn,
    device bfloat* out_bf16,
    threadgroup float* sm_k,
    threadgroup float* sm_v,
    threadgroup int* sm_kpos,
    threadgroup uint* sm_codec,
    threadgroup ulong* sm_k_off,
    threadgroup ulong* sm_v_off,
    constant MgMixedAttnDesc& cfg,
    uint3 gid,
    uint tid) {
  uint kv_h = gid.x;
  uint split_id = gid.y;
  uint z = gid.z;
  uint gqa = max(1u, cfg.n_q_heads / max(1u, cfg.n_kv_heads));
  uint h_tiles = (gqa + 7u) >> 3u;
  uint q_tiles = (cfg.q_len + Q_TILE - 1u) / Q_TILE;
  uint b = z / (h_tiles * q_tiles);
  uint rem = z - b * (h_tiles * q_tiles);
  uint h_tile = rem / q_tiles;
  uint q_tile = rem - h_tile * q_tiles;
  if (b >= cfg.batch_size || kv_h >= cfg.n_kv_heads || split_id >= cfg.num_splits) return;

  uint sg = tid >> 5u;
  uint lane = tid & 31u;
  uint local_h = h_tile * 8u + sg;
  bool head_active = (local_h < gqa);
  uint qh = kv_h * gqa + min(local_h, gqa - 1u);
  uint q_base = q_tile * Q_TILE;
  uint q_cnt = min(Q_TILE, cfg.q_len - q_base);
  uint seq_len = uint(max(seq_lens[b], 0));

  float4 q_reg[Q_TILE];
  float4 acc[Q_TILE];
  float m_max[Q_TILE];
  float l_sum[Q_TILE];
  int q_pos_reg[Q_TILE];
  float rq_reg[Q_TILE];

  bool has_q_pos = (cfg.flags & MG_ATTN_FLAG_HAS_Q_POS) != 0u;
  bool use_rel = (cfg.d_rel > 0u && cfg.rel_extent > 0u);
  bool rel_clamp = (cfg.flags & MG_ATTN_FLAG_REL_CLAMP) != 0u;
  bool ortho_cancelled = ((cfg.flags & MG_ATTN_FLAG_ORTHO_CANCELLED) != 0u) &&
      ((cfg.flags & (MG_ATTN_FLAG_KEQV_ROPE | MG_ATTN_FLAG_KEQV_K_NORM | MG_ATTN_FLAG_RVQ_ADC_LUT)) == 0u);

  #pragma clang loop unroll(full)
  for (uint qi = 0u; qi < Q_TILE; ++qi) {
    uint q_idx = q_base + min(qi, q_cnt - 1u);
    q_pos_reg[qi] = has_q_pos
        ? q_positions[b * cfg.q_len + q_idx]
        : (int(seq_len) - int(cfg.q_len) + int(q_idx));
    const device bfloat* qp = Q + (ulong(b * cfg.q_len + q_idx) * cfg.n_q_heads + qh) * 128ul;
    q_reg[qi] = head_active
        ? float4(float(qp[lane]), float(qp[lane + 32u]), float(qp[lane + 64u]), float(qp[lane + 96u]))
        : float4(0.0f);
    if (ortho_cancelled && head_active) {
      float qa = q_reg[qi].x, qb = q_reg[qi].y;
      mg_fwht64_simd_pair(qa, qb, lane);
      q_reg[qi].x = qa; q_reg[qi].y = qb;
      float qc = q_reg[qi].z, qd = q_reg[qi].w;
      mg_fwht64_simd_pair(qc, qd, lane);
      q_reg[qi].z = qc; q_reg[qi].w = qd;
    }
    acc[qi] = float4(0.0f);
    m_max[qi] = -INFINITY;
    l_sum[qi] = 0.0f;
    rq_reg[qi] = (use_rel && head_active && lane < cfg.d_rel)
        ? float(rel_q[(ulong(b * cfg.q_len + q_idx) * cfg.n_q_heads + qh) * cfg.d_rel + lane])
        : 0.0f;
  }

  bool use_sparse = (cfg.flags & MG_ATTN_FLAG_SPARSE_IDX) != 0u;
  uint w_start = 0u;
  if (!use_sparse && cfg.sliding_window > 0u) {
    int min_qpos = q_pos_reg[0];
    #pragma clang loop unroll(full)
    for (uint qi = 1u; qi < Q_TILE; ++qi) {
      if (qi < q_cnt) min_qpos = min(min_qpos, q_pos_reg[qi]);
    }
    int lo = min_qpos - int(cfg.sliding_window) + 1;
    if (lo > 0) w_start = uint(lo);
  }
  uint w_end = use_sparse ? cfg.sparse_len : seq_len;
  uint total_items = (w_end > w_start) ? (w_end - w_start) : 0u;
  bool fast_single = (Q_TILE == 1u) && ((cfg.flags & MG_ATTN_FLAG_FAST_SINGLE_PASS) != 0u) && (total_items <= 256u);
  if (fast_single && split_id > 0u) return;
  uint items_per_split = fast_single ? total_items : ((total_items + cfg.num_splits - 1u) / cfg.num_splits);
  uint i_start = fast_single ? w_start : (w_start + split_id * items_per_split);
  uint i_end = fast_single ? w_end : min(i_start + items_per_split, w_end);

  bool k_eq_v = (cfg.flags & MG_ATTN_FLAG_K_EQ_V) != 0u;
  bool use_page_off = (cfg.flags & MG_ATTN_FLAG_PAGE_BYTE_OFF) != 0u;
  bool use_page_slot_b = (cfg.flags & MG_ATTN_FLAG_PAGE_SLOT_BYTES) != 0u;
  bool use_slot_bos = (cfg.flags & MG_ATTN_FLAG_SLOT_BOS) != 0u;
  bool rht_no_rht = (cfg.flags & MG_ATTN_FLAG_RHT_ZP_NO_RHT) != 0u;

  const device int* btbl = block_table + ulong(b) * cfg.max_pages_per_seq;

  for (uint t = i_start; t < i_end; t += 8u) {
    uint cnt = min(8u, i_end - t);
    if (sg == 0u && lane < cnt) {
      int kpos = use_sparse ? sparse_indices[ulong(b) * cfg.sparse_stride + (t + lane)] : int(t + lane);
      if (kpos < 0 || uint(kpos) >= seq_len) {
        sm_kpos[lane] = -1;
        sm_codec[lane] = MG_CODEC_BF16;
        sm_k_off[lane] = 0ul;
        sm_v_off[lane] = 0ul;
      } else {
        uint lp = uint(kpos) / cfg.page_size;
        uint slot_in_p = uint(kpos) % cfg.page_size;
        int pp_i = btbl[lp];
        if (pp_i < 0) {
          sm_kpos[lane] = -1;
          sm_codec[lane] = MG_CODEC_BF16;
          sm_k_off[lane] = 0ul;
          sm_v_off[lane] = 0ul;
        } else {
          ulong pp = ulong(pp_i);
          ulong phys_slot = pp * ulong(cfg.page_size) + ulong(slot_in_p);
          uint codec = (use_slot_bos && slot_bos_flags[phys_slot] != 0u)
              ? MG_CODEC_BF16 : uint(page_codec_id[pp]);
          ulong poff = use_page_off ? page_byte_off[pp] : (pp * ulong(cfg.stride_page_bytes));
          uint ks = use_page_slot_b ? page_slot_bytes[pp]
              : ((cfg.stride_slot_bytes != 0u)
                  ? cfg.stride_slot_bytes
                  : mg_kv_codec_slot_bytes_dev(codec, 128u, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, false));
          uint vs = use_page_slot_b ? page_slot_bytes[pp]
              : ((cfg.stride_slot_bytes != 0u)
                  ? cfg.stride_slot_bytes
                  : mg_kv_codec_slot_bytes_dev(codec, 128u, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true));
          sm_kpos[lane] = kpos;
          sm_codec[lane] = codec;
          sm_k_off[lane] = poff + (ulong(kv_h) * cfg.page_size + slot_in_p) * ks;
          sm_v_off[lane] = poff + (ulong(kv_h) * cfg.page_size + slot_in_p) * vs;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All 8 simdgroups cooperatively decode up to 8 KV tokens (2 blocks of 64 per token) into TG-SRAM!
    if (sg < cnt && sm_kpos[sg] >= 0) {
      uint codec = sm_codec[sg];
      const device uchar* kp = k_pool + sm_k_off[sg];
      const device uchar* vp = v_pool + sm_v_off[sg];
      threadgroup float* sk = sm_k + sg * 128u;
      threadgroup float* sv = sm_v + sg * 128u;
      if (codec == MG_CODEC_BF16 && !ortho_cancelled) {
        const device bfloat* kb = reinterpret_cast<const device bfloat*>(kp);
        sk[lane]       = float(kb[lane]);
        sk[lane + 32u] = float(kb[lane + 32u]);
        sk[lane + 64u] = float(kb[lane + 64u]);
        sk[lane + 96u] = float(kb[lane + 96u]);
        if (!k_eq_v) {
          const device bfloat* vb = reinterpret_cast<const device bfloat*>(vp);
          sv[lane]       = float(vb[lane]);
          sv[lane + 32u] = float(vb[lane + 32u]);
          sv[lane + 64u] = float(vb[lane + 64u]);
          sv[lane + 96u] = float(vb[lane + 96u]);
        }
      } else {
        mg_decode_kv_block_to_smem(
            kp, codec, 128u, 0u, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, false, rht_no_rht, ortho_cancelled,
            rvq_remap, rvq_codebooks, rvq_mu, cfg.rvq_body_std, lane, sk);
        mg_decode_kv_block_to_smem(
            kp, codec, 128u, 1u, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, false, rht_no_rht, ortho_cancelled,
            rvq_remap, rvq_codebooks, rvq_mu, cfg.rvq_body_std, lane, sk + 64u);
        if (!k_eq_v) {
          mg_decode_kv_block_to_smem(
              vp, codec, 128u, 0u, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true, rht_no_rht, ortho_cancelled,
              rvq_remap, rvq_codebooks, rvq_mu, cfg.rvq_body_std, lane, sv);
          mg_decode_kv_block_to_smem(
              vp, codec, 128u, 1u, cfg.bs46_n_hi_blocks, cfg.bs46_hi_block_mask, true, rht_no_rht, ortho_cancelled,
              rvq_remap, rvq_codebooks, rvq_mu, cfg.rvq_body_std, lane, sv + 64u);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (head_active) {
      for (uint ki = 0u; ki < cnt; ++ki) {
        int kpos = sm_kpos[ki];
        if (kpos < 0) continue;
        const threadgroup float* sk = sm_k + ki * 128u;
        const threadgroup float* sv = k_eq_v ? sk : (sm_v + ki * 128u);
        float4 k_loc = float4(sk[lane], sk[lane + 32u], sk[lane + 64u], sk[lane + 96u]);
        float4 v_loc = k_eq_v ? k_loc : float4(sv[lane], sv[lane + 32u], sv[lane + 64u], sv[lane + 96u]);

        const bool use_tree_mask = ((cfg.flags & MG_ATTN_FLAG_TREE_MASK) != 0u) && ((cfg.tree_mask_lo | cfg.tree_mask_hi) != 0u);
        const ulong tree_mask = ulong(cfg.tree_mask_lo) | (ulong(cfg.tree_mask_hi) << 32ul);
        const int prefix_len = int(seq_len) - int(cfg.q_len);
        const int eff_kpos = (use_tree_mask && has_q_pos && kpos >= prefix_len && uint(kpos - prefix_len) < cfg.q_len)
            ? q_positions[b * cfg.q_len + uint(kpos - prefix_len)]
            : kpos;

        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < Q_TILE; ++qi) {
          if (qi >= q_cnt) continue;
          if (use_tree_mask && kpos >= prefix_len) {
            uint k_slot = uint(kpos - prefix_len);
            uint q_slot = q_base + qi;
            if (k_slot >= 8u || q_slot >= 8u || ((tree_mask >> (q_slot * 8u + k_slot)) & 1ul) == 0ul) continue;
          }
          int dist = q_pos_reg[qi] - eff_kpos;
          if (dist < 0) continue;
          if (cfg.sliding_window > 0u && uint(dist) >= cfg.sliding_window) continue;

          float qk_part = dot(q_reg[qi], k_loc);
          float rel_part = 0.0f;
          if (use_rel && lane < cfg.d_rel) {
            bool in_rel = uint(dist) < cfg.rel_extent;
            if (in_rel || rel_clamp) {
              uint ridx = min(uint(dist), cfg.rel_extent - 1u);
              rel_part = rq_reg[qi] * float(rel_logits_p[ulong(lane) * cfg.rel_extent + ridx]);
            }
          }
          float score = simd_sum(qk_part * cfg.scale + rel_part);
          if (cfg.logit_softcap > 0.0f) {
            score = cfg.logit_softcap * tanh(score / cfg.logit_softcap);
          }
          float m_new = max(m_max[qi], score);
          float alpha = exp(m_max[qi] - m_new);
          float p = exp(score - m_new);
          l_sum[qi] = l_sum[qi] * alpha + p;
          acc[qi] = acc[qi] * alpha + p * v_loc;
          m_max[qi] = m_new;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (head_active) {
    if (fast_single) {
      ulong row_h = ulong(b * cfg.q_len + q_base) * cfg.n_q_heads + qh;
      float m_tot = m_max[0];
      float l_tot = l_sum[0];
      float denom = l_tot;
      if ((cfg.flags & (MG_ATTN_FLAG_SINK_PER_HEAD | MG_ATTN_FLAG_SINK_PER_TOK)) != 0u) {
        uint sidx = ((cfg.flags & MG_ATTN_FLAG_SINK_PER_TOK) != 0u) ? uint(row_h) : (uint(row_h) % cfg.n_q_heads);
        float sink_logit = ((cfg.flags & MG_ATTN_FLAG_SINK_BF16) != 0u)
            ? float(reinterpret_cast<const device bfloat*>(attn_sink)[sidx])
            : attn_sink[sidx];
        if (l_tot > 0.0f && isfinite(m_tot)) {
          denom = l_tot + exp(sink_logit - m_tot);
        }
      }
      float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
      float4 ov = acc[0] * inv_denom;
      if (ortho_cancelled) {
        float oa = ov.x, ob = ov.y;
        mg_fwht64_simd_pair(oa, ob, lane);
        ov.x = oa; ov.y = ob;
        float oc = ov.z, od = ov.w;
        mg_fwht64_simd_pair(oc, od, lane);
        ov.z = oc; ov.w = od;
      }
      device bfloat* dst = out_bf16 + row_h * 128ul;
      if ((cfg.flags & MG_ATTN_FLAG_GATE_ATTN) != 0u) {
        const device bfloat* gptr = gate_attn + row_h * 128ul;
        ov.x *= 1.0f / (1.0f + exp(-float(gptr[lane])));
        ov.y *= 1.0f / (1.0f + exp(-float(gptr[lane + 32u])));
        ov.z *= 1.0f / (1.0f + exp(-float(gptr[lane + 64u])));
        ov.w *= 1.0f / (1.0f + exp(-float(gptr[lane + 96u])));
      }
      dst[lane]       = bfloat(ov.x);
      dst[lane + 32u] = bfloat(ov.y);
      dst[lane + 64u] = bfloat(ov.z);
      dst[lane + 96u] = bfloat(ov.w);
    } else {
      #pragma clang loop unroll(full)
      for (uint qi = 0u; qi < Q_TILE; ++qi) {
        if (qi >= q_cnt) continue;
        uint q_idx = q_base + qi;
        ulong row_h = ulong(b * cfg.q_len + q_idx) * cfg.n_q_heads + qh;
        ulong sidx = row_h * cfg.num_splits + split_id;
        device float* op = O_part + sidx * 128ul;
        op[lane]       = acc[qi].x;
        op[lane + 32u] = acc[qi].y;
        op[lane + 64u] = acc[qi].z;
        op[lane + 96u] = acc[qi].w;
        if (lane == 0u) {
          m_part[sidx] = m_max[qi];
          l_part[sidx] = l_sum[qi];
        }
      }
    }
  }
}

[[kernel]] void mg_paged_mixed_flash_decode_split_d128_q1(
    const device bfloat* Q         [[buffer(0)]],
    const device uchar* k_pool     [[buffer(1)]],
    const device uchar* v_pool     [[buffer(2)]],
    const device int* block_table  [[buffer(3)]],
    const device int* seq_lens     [[buffer(4)]],
    const device uchar* page_codec_id [[buffer(5)]],
    const device ulong* page_byte_off [[buffer(6)]],
    const device uint* page_slot_bytes [[buffer(7)]],
    const device uchar* slot_bos_flags [[buffer(8)]],
    const device bfloat* rel_q     [[buffer(9)]],
    const device bfloat* rel_logits_p [[buffer(10)]],
    const device int* q_positions  [[buffer(11)]],
    const device int* sparse_indices [[buffer(12)]],
    const device uchar* rvq_remap  [[buffer(13)]],
    const device half4* rvq_codebooks [[buffer(14)]],
    const device half4* rvq_mu     [[buffer(15)]],
    const device half* rvq_adc_lut [[buffer(16)]],
    const device float* rope_cos   [[buffer(17)]],
    const device float* rope_sin   [[buffer(18)]],
    device float* O_part           [[buffer(19)]],
    device float* m_part           [[buffer(20)]],
    device float* l_part           [[buffer(21)]],
    constant MgMixedAttnDesc& cfg  [[buffer(22)]],
    const device float* attn_sink  [[buffer(23)]],
    const device bfloat* gate_attn [[buffer(24)]],
    device bfloat* out_bf16        [[buffer(25)]],
    uint3 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]) {
  (void)rvq_adc_lut; (void)rope_cos; (void)rope_sin;
  threadgroup float sm_k[8 * 128];
  threadgroup float sm_v[8 * 128];
  threadgroup int sm_kpos[8];
  threadgroup uint sm_codec[8];
  threadgroup ulong sm_k_off[8];
  threadgroup ulong sm_v_off[8];
  mg_paged_mixed_flash_decode_split_d128_impl<1u>(
      Q, k_pool, v_pool, block_table, seq_lens, page_codec_id, page_byte_off, page_slot_bytes,
      slot_bos_flags, rel_q, rel_logits_p, q_positions, sparse_indices, rvq_remap, rvq_codebooks,
      rvq_mu, O_part, m_part, l_part, attn_sink, gate_attn, out_bf16,
      sm_k, sm_v, sm_kpos, sm_codec, sm_k_off, sm_v_off, cfg, gid, tid);
}

[[kernel]] void mg_paged_mixed_flash_decode_split_d128_q4(
    const device bfloat* Q         [[buffer(0)]],
    const device uchar* k_pool     [[buffer(1)]],
    const device uchar* v_pool     [[buffer(2)]],
    const device int* block_table  [[buffer(3)]],
    const device int* seq_lens     [[buffer(4)]],
    const device uchar* page_codec_id [[buffer(5)]],
    const device ulong* page_byte_off [[buffer(6)]],
    const device uint* page_slot_bytes [[buffer(7)]],
    const device uchar* slot_bos_flags [[buffer(8)]],
    const device bfloat* rel_q     [[buffer(9)]],
    const device bfloat* rel_logits_p [[buffer(10)]],
    const device int* q_positions  [[buffer(11)]],
    const device int* sparse_indices [[buffer(12)]],
    const device uchar* rvq_remap  [[buffer(13)]],
    const device half4* rvq_codebooks [[buffer(14)]],
    const device half4* rvq_mu     [[buffer(15)]],
    const device half* rvq_adc_lut [[buffer(16)]],
    const device float* rope_cos   [[buffer(17)]],
    const device float* rope_sin   [[buffer(18)]],
    device float* O_part           [[buffer(19)]],
    device float* m_part           [[buffer(20)]],
    device float* l_part           [[buffer(21)]],
    constant MgMixedAttnDesc& cfg  [[buffer(22)]],
    const device float* attn_sink  [[buffer(23)]],
    const device bfloat* gate_attn [[buffer(24)]],
    device bfloat* out_bf16        [[buffer(25)]],
    uint3 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]) {
  (void)rvq_adc_lut; (void)rope_cos; (void)rope_sin;
  threadgroup float sm_k[8 * 128];
  threadgroup float sm_v[8 * 128];
  threadgroup int sm_kpos[8];
  threadgroup uint sm_codec[8];
  threadgroup ulong sm_k_off[8];
  threadgroup ulong sm_v_off[8];
  mg_paged_mixed_flash_decode_split_d128_impl<4u>(
      Q, k_pool, v_pool, block_table, seq_lens, page_codec_id, page_byte_off, page_slot_bytes,
      slot_bos_flags, rel_q, rel_logits_p, q_positions, sparse_indices, rvq_remap, rvq_codebooks,
      rvq_mu, O_part, m_part, l_part, attn_sink, gate_attn, out_bf16,
      sm_k, sm_v, sm_kpos, sm_codec, sm_k_off, sm_v_off, cfg, gid, tid);
}

[[kernel]] void mg_paged_mixed_flash_decode_split_d128_q8(
    const device bfloat* Q         [[buffer(0)]],
    const device uchar* k_pool     [[buffer(1)]],
    const device uchar* v_pool     [[buffer(2)]],
    const device int* block_table  [[buffer(3)]],
    const device int* seq_lens     [[buffer(4)]],
    const device uchar* page_codec_id [[buffer(5)]],
    const device ulong* page_byte_off [[buffer(6)]],
    const device uint* page_slot_bytes [[buffer(7)]],
    const device uchar* slot_bos_flags [[buffer(8)]],
    const device bfloat* rel_q     [[buffer(9)]],
    const device bfloat* rel_logits_p [[buffer(10)]],
    const device int* q_positions  [[buffer(11)]],
    const device int* sparse_indices [[buffer(12)]],
    const device uchar* rvq_remap  [[buffer(13)]],
    const device half4* rvq_codebooks [[buffer(14)]],
    const device half4* rvq_mu     [[buffer(15)]],
    const device half* rvq_adc_lut [[buffer(16)]],
    const device float* rope_cos   [[buffer(17)]],
    const device float* rope_sin   [[buffer(18)]],
    device float* O_part           [[buffer(19)]],
    device float* m_part           [[buffer(20)]],
    device float* l_part           [[buffer(21)]],
    constant MgMixedAttnDesc& cfg  [[buffer(22)]],
    const device float* attn_sink  [[buffer(23)]],
    const device bfloat* gate_attn [[buffer(24)]],
    device bfloat* out_bf16        [[buffer(25)]],
    uint3 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]) {
  (void)rvq_adc_lut; (void)rope_cos; (void)rope_sin;
  threadgroup float sm_k[8 * 128];
  threadgroup float sm_v[8 * 128];
  threadgroup int sm_kpos[8];
  threadgroup uint sm_codec[8];
  threadgroup ulong sm_k_off[8];
  threadgroup ulong sm_v_off[8];
  mg_paged_mixed_flash_decode_split_d128_impl<8u>(
      Q, k_pool, v_pool, block_table, seq_lens, page_codec_id, page_byte_off, page_slot_bytes,
      slot_bos_flags, rel_q, rel_logits_p, q_positions, sparse_indices, rvq_remap, rvq_codebooks,
      rvq_mu, O_part, m_part, l_part, attn_sink, gate_attn, out_bf16,
      sm_k, sm_v, sm_kpos, sm_codec, sm_k_off, sm_v_off, cfg, gid, tid);
}

// Split-K online-softmax reducer with fused attn_sink + gate_attn sigmoid gate.
// Grid: (B * q_len * n_q_heads, 1, 1), TG: (256, 1, 1)
[[kernel]] void mg_paged_mixed_flash_reduce(
    const device float* O_part     [[buffer(0)]],
    const device float* m_part     [[buffer(1)]],
    const device float* l_part     [[buffer(2)]],
    const device float* attn_sink  [[buffer(3)]], // [H_q] or [B*q_len*H_q]
    const device bfloat* gate_attn [[buffer(4)]], // [B*q_len, H_q, D]
    device bfloat* out_bf16        [[buffer(5)]], // [B*q_len, H_q, D]
    constant MgMixedAttnDesc& cfg  [[buffer(6)]],
    const device int* seq_lens     [[buffer(7)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]) {
  uint total_rows = cfg.batch_size * cfg.q_len * cfg.n_q_heads;
  if (row >= total_rows) return;
  if ((cfg.flags & MG_ATTN_FLAG_FAST_SINGLE_PASS) != 0u) {
    uint b = row / (cfg.q_len * cfg.n_q_heads);
    uint seq_len = uint(max(seq_lens[b], 0));
    uint vis = (cfg.sliding_window > 0u) ? min(seq_len, cfg.sliding_window) : seq_len;
    if (vis <= 256u) return;
  }

  uint S = cfg.num_splits;
  uint D = cfg.head_dim;
  ulong sbase = ulong(row) * S;

  float m_tot = -INFINITY;
  for (uint s = 0u; s < S; ++s) {
    m_tot = max(m_tot, m_part[sbase + s]);
  }
  float l_tot = 0.0f;
  for (uint s = 0u; s < S; ++s) {
    float ms = m_part[sbase + s];
    float ls = l_part[sbase + s];
    if (ls > 0.0f && isfinite(ms)) {
      l_tot += ls * exp(ms - m_tot);
    }
  }

  float denom = l_tot;
  if ((cfg.flags & (MG_ATTN_FLAG_SINK_PER_HEAD | MG_ATTN_FLAG_SINK_PER_TOK)) != 0u) {
    uint sidx = ((cfg.flags & MG_ATTN_FLAG_SINK_PER_TOK) != 0u) ? row : (row % cfg.n_q_heads);
    float sink_logit = ((cfg.flags & MG_ATTN_FLAG_SINK_BF16) != 0u)
        ? float(reinterpret_cast<const device bfloat*>(attn_sink)[sidx])
        : attn_sink[sidx];
    if (l_tot > 0.0f && isfinite(m_tot)) {
      denom = l_tot + exp(sink_logit - m_tot);
    }
  }
  float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  bool use_gate = (cfg.flags & MG_ATTN_FLAG_GATE_ATTN) != 0u;

  device bfloat* dst = out_bf16 + ulong(row) * D;
  const device bfloat* gptr = gate_attn + ulong(row) * D;
  bool ortho_cancelled = ((cfg.flags & MG_ATTN_FLAG_ORTHO_CANCELLED) != 0u) &&
      ((cfg.flags & (MG_ATTN_FLAG_KEQV_ROPE | MG_ATTN_FLAG_KEQV_K_NORM | MG_ATTN_FLAG_RVQ_ADC_LUT)) == 0u) &&
      ((D & 63u) == 0u);
  if (ortho_cancelled) {
    uint n_blks = D >> 6u;
    for (uint blk = sg; blk < n_blks; blk += 8u) {
      uint d0 = blk * 64u + lane;
      uint d1 = d0 + 32u;
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      for (uint s = 0u; s < S; ++s) {
        float ms = m_part[sbase + s];
        float ls = l_part[sbase + s];
        if (ls > 0.0f && isfinite(ms)) {
          float w = exp(ms - m_tot);
          acc0 += O_part[(sbase + s) * D + d0] * w;
          acc1 += O_part[(sbase + s) * D + d1] * w;
        }
      }
      float y0 = acc0 * inv_denom;
      float y1 = acc1 * inv_denom;
      mg_fwht64_simd_pair(y0, y1, lane);
      if (use_gate) {
        y0 *= 1.0f / (1.0f + exp(-float(gptr[d0])));
        y1 *= 1.0f / (1.0f + exp(-float(gptr[d1])));
      }
      dst[d0] = bfloat(y0);
      dst[d1] = bfloat(y1);
    }
  } else {
    for (uint d = tid; d < D; d += 256u) {
      float acc = 0.0f;
      for (uint s = 0u; s < S; ++s) {
        float ms = m_part[sbase + s];
        float ls = l_part[sbase + s];
        if (ls > 0.0f && isfinite(ms)) {
          acc += O_part[(sbase + s) * D + d] * exp(ms - m_tot);
        }
      }
      float y = acc * inv_denom;
      if (use_gate) {
        float gv = float(gptr[d]);
        y *= 1.0f / (1.0f + exp(-gv));
      }
      dst[d] = bfloat(y);
    }
  }
}

// Fused Inkling-2 Q/R scaled L2-clip (+ optional log-scaling tau), K L2-clip, V weightless RMSNorm.
// Grid: (T * (n_q_heads + 2*n_kv_heads + n_q_heads), 1, 1), TG: (128, 1, 1)
[[kernel]] void mg_inkling2_qkvr_prep(
    const device bfloat* q_in      [[buffer(0)]],
    const device bfloat* k_in      [[buffer(1)]],
    const device bfloat* v_in      [[buffer(2)]],
    const device bfloat* r_in      [[buffer(3)]],
    const device bfloat* q_scale   [[buffer(4)]], // [H_q, D]
    const device bfloat* r_scale   [[buffer(5)]], // [H_q, d_rel]
    const device float* tau        [[buffer(6)]], // [T] (optional)
    device bfloat* q_out           [[buffer(7)]],
    device bfloat* k_out           [[buffer(8)]],
    device bfloat* v_out           [[buffer(9)]],
    device bfloat* r_out           [[buffer(10)]],
    constant MgInkling2PrepDesc& c [[buffer(11)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]) {
  uint stride_t = c.n_q_heads + 2u * c.n_kv_heads + ((c.d_rel > 0u) ? c.n_q_heads : 0u);
  uint t = tgid / stride_t;
  uint idx = tgid % stride_t;
  if (t >= c.T) return;

  threadgroup float sm_red[16];
  float tau_t = 1.0f;
  if (c.has_tau == 1u) {
    tau_t = tau[t];
  } else if (c.has_tau == 2u) {
    const device long* slots = reinterpret_cast<const device long*>(tau);
    float ratio = max(1.0f, float(slots[t] + 1l) / max(c.tau_n_floor, 1.0f));
    tau_t = 1.0f + c.tau_alpha * log(ratio);
  }

  if (idx < c.n_q_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_q_heads + h) * c.head_dim;
    const device bfloat* sc = q_scale + ulong(h) * c.head_dim;
    float ss = 0.0f;
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float v = float(q_in[base + d]) * float(sc[d]);
      ss += v * v;
    }
    float norm = sqrt(mg_tg_sum_f32(ss, lane, sg, 4u, sm_red));
    float clip = min(c.qk_clip_thresh / (norm + c.eps), 1.0f);
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float y = float(q_in[base + d]) * float(sc[d]) * clip;
      if (c.has_tau != 0u) y = float(bfloat(y)) * tau_t;
      q_out[base + d] = bfloat(y);
    }
    return;
  }
  idx -= c.n_q_heads;
  if (idx < c.n_kv_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_kv_heads + h) * c.head_dim;
    float ss = 0.0f;
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float v = float(k_in[base + d]);
      ss += v * v;
    }
    float norm = sqrt(mg_tg_sum_f32(ss, lane, sg, 4u, sm_red));
    float clip = min(c.qk_clip_thresh / (norm + c.eps), 1.0f);
    for (uint d = tid; d < c.head_dim; d += 128u) {
      k_out[base + d] = bfloat(float(k_in[base + d]) * clip);
    }
    return;
  }
  idx -= c.n_kv_heads;
  if (idx < c.n_kv_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_kv_heads + h) * c.head_dim;
    float ss = 0.0f;
    for (uint d = tid; d < c.head_dim; d += 128u) {
      float v = float(v_in[base + d]);
      ss += v * v;
    }
    float rstd = rsqrt(mg_tg_sum_f32(ss, lane, sg, 4u, sm_red) / float(c.head_dim) + c.eps);
    for (uint d = tid; d < c.head_dim; d += 128u) {
      v_out[base + d] = bfloat(float(v_in[base + d]) * rstd);
    }
    return;
  }
  idx -= c.n_kv_heads;
  if (c.d_rel > 0u && idx < c.n_q_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_q_heads + h) * c.d_rel;
    const device bfloat* sc = r_scale + ulong(h) * c.d_rel;
    float ss = 0.0f;
    for (uint d = tid; d < c.d_rel; d += 128u) {
      float v = float(r_in[base + d]) * float(sc[d]);
      ss += v * v;
    }
    float norm = sqrt(mg_tg_sum_f32(ss, lane, sg, 4u, sm_red));
    float clip = min(c.rel_clip_thresh / (norm + c.eps), 1.0f);
    for (uint d = tid; d < c.d_rel; d += 128u) {
      float y = float(r_in[base + d]) * float(sc[d]) * clip;
      if (c.has_tau != 0u) y = float(bfloat(y)) * tau_t;
      r_out[base + d] = bfloat(y);
    }
  }
}

// Single-pass 1-simdgroup (TG=32) register-cached Q/K/V/R prep for head_dim==128 & d_rel<=32!
// Zero TG barriers and 1x DRAM read of each head.
[[kernel]] void mg_inkling2_qkvr_prep_d128(
    const device bfloat* q_in      [[buffer(0)]],
    const device bfloat* k_in      [[buffer(1)]],
    const device bfloat* v_in      [[buffer(2)]],
    const device bfloat* r_in      [[buffer(3)]],
    const device bfloat* q_scale   [[buffer(4)]],
    const device bfloat* r_scale   [[buffer(5)]],
    const device float* tau        [[buffer(6)]],
    device bfloat* q_out           [[buffer(7)]],
    device bfloat* k_out           [[buffer(8)]],
    device bfloat* v_out           [[buffer(9)]],
    device bfloat* r_out           [[buffer(10)]],
    constant MgInkling2PrepDesc& c [[buffer(11)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]) {
  uint stride_t = c.n_q_heads + 2u * c.n_kv_heads + ((c.d_rel > 0u) ? c.n_q_heads : 0u);
  uint t = tgid / stride_t;
  uint idx = tgid % stride_t;
  if (t >= c.T) return;
  float tau_t = 1.0f;
  if (c.has_tau == 1u) {
    tau_t = tau[t];
  } else if (c.has_tau == 2u) {
    const device long* slots = reinterpret_cast<const device long*>(tau);
    float ratio = max(1.0f, float(slots[t] + 1l) / max(c.tau_n_floor, 1.0f));
    tau_t = 1.0f + c.tau_alpha * log(ratio);
  }

  if (idx < c.n_q_heads) {
    uint h = idx;
    ulong base4 = (ulong(t) * c.n_q_heads + h) * 32ul;
    const device vec<bfloat, 4>* q4 = reinterpret_cast<const device vec<bfloat, 4>*>(q_in) + base4;
    const device vec<bfloat, 4>* s4 = reinterpret_cast<const device vec<bfloat, 4>*>(q_scale) + ulong(h) * 32ul;
    device vec<bfloat, 4>* o4 = reinterpret_cast<device vec<bfloat, 4>*>(q_out) + base4;
    float4 v = float4(q4[lane]) * float4(s4[lane]);
    float norm = sqrt(simd_sum(dot(v, v)));
    float clip = min(c.qk_clip_thresh / (norm + c.eps), 1.0f);
    float4 y = v * clip;
    if (c.has_tau != 0u) y = float4(vec<bfloat, 4>(y)) * tau_t;
    o4[lane] = vec<bfloat, 4>(y);
    return;
  }
  idx -= c.n_q_heads;
  if (idx < c.n_kv_heads) {
    uint h = idx;
    ulong base4 = (ulong(t) * c.n_kv_heads + h) * 32ul;
    const device vec<bfloat, 4>* k4 = reinterpret_cast<const device vec<bfloat, 4>*>(k_in) + base4;
    device vec<bfloat, 4>* o4 = reinterpret_cast<device vec<bfloat, 4>*>(k_out) + base4;
    float4 v = float4(k4[lane]);
    float norm = sqrt(simd_sum(dot(v, v)));
    float clip = min(c.qk_clip_thresh / (norm + c.eps), 1.0f);
    o4[lane] = vec<bfloat, 4>(v * clip);
    return;
  }
  idx -= c.n_kv_heads;
  if (idx < c.n_kv_heads) {
    uint h = idx;
    ulong base4 = (ulong(t) * c.n_kv_heads + h) * 32ul;
    const device vec<bfloat, 4>* v4 = reinterpret_cast<const device vec<bfloat, 4>*>(v_in) + base4;
    device vec<bfloat, 4>* o4 = reinterpret_cast<device vec<bfloat, 4>*>(v_out) + base4;
    float4 v = float4(v4[lane]);
    float rstd = rsqrt(simd_sum(dot(v, v)) / 128.0f + c.eps);
    o4[lane] = vec<bfloat, 4>(v * rstd);
    return;
  }
  idx -= c.n_kv_heads;
  if (c.d_rel > 0u && idx < c.n_q_heads) {
    uint h = idx;
    ulong base = (ulong(t) * c.n_q_heads + h) * c.d_rel;
    const device bfloat* sc = r_scale + ulong(h) * c.d_rel;
    float v = (lane < c.d_rel) ? (float(r_in[base + lane]) * float(sc[lane])) : 0.0f;
    float norm = sqrt(simd_sum(v * v));
    float clip = min(c.rel_clip_thresh / (norm + c.eps), 1.0f);
    if (lane < c.d_rel) {
      float y = v * clip;
      if (c.has_tau != 0u) y = float(bfloat(y)) * tau_t;
      r_out[base + lane] = bfloat(y);
    }
  }
}
)MSL";

  // =========================================================================
  // PART 2: Stateful Short-Conv (k=4 static/dynamic) & Block AttnRes
  // =========================================================================
  s += R"MSL(
// Stateful depthwise 1D causal short-conv (k=4), static [C,4] or dynamic [B,T,H_dyn,4].
// Updates persistent ring state [B, C, 3] in-place.
// Grid: (ceil(B * C / 256), 1, 1) -> dispatchThreads (B * C, 1, 1)
[[kernel]] void mg_sconv_update(
    const device bfloat* x_in      [[buffer(0)]], // [B, T, C]
    const device bfloat* static_w  [[buffer(1)]], // [C, 4] or [4, C] if STATIC_K_MAJOR
    const device bfloat* dyn_w     [[buffer(2)]], // [B, T, H_dyn, 4] (used if DYNAMIC)
    device bfloat* state_io        [[buffer(3)]], // [B, C, 3] (oldest..newest)
    device bfloat* y_out           [[buffer(4)]], // [B, T, C]
    constant MgSconvDesc& cfg      [[buffer(5)]],
    uint gid                       [[thread_position_in_grid]]) {
  uint total = cfg.B * cfg.C;
  if (gid >= total) return;

  uint b = gid / cfg.C;
  uint c = gid % cfg.C;
  bool is_dyn = (cfg.flags & MG_SCONV_FLAG_DYNAMIC) != 0u;
  bool k_major = (cfg.flags & MG_SCONV_FLAG_STATIC_K_MAJOR) != 0u;
  bool no_res = (cfg.flags & MG_SCONV_FLAG_NO_RESIDUAL) != 0u;

  float sw0, sw1, sw2, sw3;
  if (k_major) {
    sw0 = float(static_w[0u * cfg.C + c]);
    sw1 = float(static_w[1u * cfg.C + c]);
    sw2 = float(static_w[2u * cfg.C + c]);
    sw3 = float(static_w[3u * cfg.C + c]);
  } else {
    sw0 = float(static_w[c * 4u + 0u]);
    sw1 = float(static_w[c * 4u + 1u]);
    sw2 = float(static_w[c * 4u + 2u]);
    sw3 = float(static_w[c * 4u + 3u]);
  }

  float inv_norm = cfg.inv_norm;
  if (inv_norm <= 0.0f) {
    inv_norm = no_res ? 1.0f : (is_dyn ? rsqrt(9.0f) : rsqrt(5.0f));
  }

  ulong sbase = (ulong(b) * cfg.C + c) * 3ul;
  float s0 = float(state_io[sbase + 0u]); // x[t-3]
  float s1 = float(state_io[sbase + 1u]); // x[t-2]
  float s2 = float(state_io[sbase + 2u]); // x[t-1]

  uint h_dyn = max(cfg.H_dyn, 1u);
  uint head_dim = max(cfg.C / h_dyn, 1u);
  uint dh = min(c / head_dim, h_dyn - 1u);

  const uint tp_pk = cfg.tree_parent_packed;
  if (tp_pk != 0u && cfg.T <= 8u) {
    const float pre0 = s0, pre1 = s1, pre2 = s2;
    float hist[8];
    for (uint t = 0u; t < cfg.T; ++t) {
      ulong xoff = (ulong(b) * cfg.T + t) * cfg.C + c;
      float xt = float(x_in[xoff]);
      hist[t] = xt;
      int a1 = int((tp_pk >> (t * 4u)) & 0xFu) - 1;
      int a2 = (a1 >= 0 && uint(a1) < t) ? (int((tp_pk >> (uint(a1) * 4u)) & 0xFu) - 1) : -1;
      int a3 = (a2 >= 0 && uint(a2) < uint(a1)) ? (int((tp_pk >> (uint(a2) * 4u)) & 0xFu) - 1) : -1;
      float t2 = (a1 >= 0) ? hist[uint(a1)] : pre2;
      float t1 = (a1 >= 0) ? ((a2 >= 0) ? hist[uint(a2)] : pre2) : pre1;
      float t0 = (a1 >= 0) ? ((a2 >= 0) ? ((a3 >= 0) ? hist[uint(a3)] : pre2) : pre1) : pre0;
      float acc = no_res ? 0.0f : xt;
      if (!is_dyn) {
        acc += sw0 * t0 + sw1 * t1 + sw2 * t2 + sw3 * xt;
      } else {
        ulong doff = ((ulong(b) * cfg.T + t) * h_dyn + dh) * 4ul;
        float d0 = float(dyn_w[doff + 0u]);
        float d1 = float(dyn_w[doff + 1u]);
        float d2 = float(dyn_w[doff + 2u]);
        float d3 = float(dyn_w[doff + 3u]);
        acc += (sw0 + d0) * xt + (sw1 + d1) * t2 + (sw2 + d2) * t1 + (sw3 + d3) * t0;
      }
      y_out[xoff] = bfloat(acc * inv_norm);
      s0 = t1; s1 = t2; s2 = xt;
    }
  } else {
    for (uint t = 0u; t < cfg.T; ++t) {
      ulong xoff = (ulong(b) * cfg.T + t) * cfg.C + c;
      float xt = float(x_in[xoff]);
      float acc = no_res ? 0.0f : xt;
      if (!is_dyn) {
        // Static: oldest tap first (sw0 * s0 + sw1 * s1 + sw2 * s2 + sw3 * xt)
        acc += sw0 * s0 + sw1 * s1 + sw2 * s2 + sw3 * xt;
      } else {
        // Dynamic (newest tap first: lag=0 -> xt, lag=1 -> s2, lag=2 -> s1, lag=3 -> s0)
        ulong doff = ((ulong(b) * cfg.T + t) * h_dyn + dh) * 4ul;
        float d0 = float(dyn_w[doff + 0u]);
        float d1 = float(dyn_w[doff + 1u]);
        float d2 = float(dyn_w[doff + 2u]);
        float d3 = float(dyn_w[doff + 3u]);
        acc += (sw0 + d0) * xt + (sw1 + d1) * s2 + (sw2 + d2) * s1 + (sw3 + d3) * s0;
      }
      y_out[xoff] = bfloat(acc * inv_norm);
      s0 = s1;
      s1 = s2;
      s2 = xt;
    }
  }

  state_io[sbase + 0u] = bfloat(s0);
  state_io[sbase + 1u] = bfloat(s1);
  state_io[sbase + 2u] = bfloat(s2);
}

// Vectorized 4-channel-per-thread stateful causal short-conv (k=4), C % 4 == 0 and head_dim % 4 == 0!
// Coalesced vec<bfloat, 4> x_in/y_out, coalesced 3x bfloat4 state_io [B, C, 3], 4x fewer dyn_w loads!
[[kernel]] void mg_sconv_update_vec4(
    const device bfloat* x_in      [[buffer(0)]],
    const device bfloat* static_w  [[buffer(1)]],
    const device bfloat* dyn_w     [[buffer(2)]],
    device bfloat* state_io        [[buffer(3)]],
    device bfloat* y_out           [[buffer(4)]],
    constant MgSconvDesc& cfg      [[buffer(5)]],
    uint gid                       [[thread_position_in_grid]]) {
  const uint C4 = cfg.C >> 2u;
  if (gid >= cfg.B * C4) return;
  const uint b = gid / C4;
  const uint c4 = gid % C4;
  const bool is_dyn = (cfg.flags & MG_SCONV_FLAG_DYNAMIC) != 0u;
  const bool k_major = (cfg.flags & MG_SCONV_FLAG_STATIC_K_MAJOR) != 0u;
  const bool no_res = (cfg.flags & MG_SCONV_FLAG_NO_RESIDUAL) != 0u;

  float4 sw0, sw1, sw2, sw3;
  if (k_major) {
    const device vec<bfloat, 4>* sw4 = reinterpret_cast<const device vec<bfloat, 4>*>(static_w);
    sw0 = float4(sw4[0u * C4 + c4]);
    sw1 = float4(sw4[1u * C4 + c4]);
    sw2 = float4(sw4[2u * C4 + c4]);
    sw3 = float4(sw4[3u * C4 + c4]);
  } else {
    const device vec<bfloat, 4>* sw4 = reinterpret_cast<const device vec<bfloat, 4>*>(static_w) + ulong(c4) * 4ul;
    float4 w0 = float4(sw4[0]);
    float4 w1 = float4(sw4[1]);
    float4 w2 = float4(sw4[2]);
    float4 w3 = float4(sw4[3]);
    sw0 = float4(w0.x, w1.x, w2.x, w3.x);
    sw1 = float4(w0.y, w1.y, w2.y, w3.y);
    sw2 = float4(w0.z, w1.z, w2.z, w3.z);
    sw3 = float4(w0.w, w1.w, w2.w, w3.w);
  }

  float inv_norm = cfg.inv_norm;
  if (inv_norm <= 0.0f) {
    inv_norm = no_res ? 1.0f : (is_dyn ? rsqrt(9.0f) : rsqrt(5.0f));
  }

  device vec<bfloat, 4>* st4 = reinterpret_cast<device vec<bfloat, 4>*>(state_io) + (ulong(b) * C4 + c4) * 3ul;
  float4 p0 = float4(st4[0]); // [c0.s0, c0.s1, c0.s2, c1.s0]
  float4 p1 = float4(st4[1]); // [c1.s1, c1.s2, c2.s0, c2.s1]
  float4 p2 = float4(st4[2]); // [c2.s2, c3.s0, c3.s1, c3.s2]
  float4 s0 = float4(p0.x, p0.w, p1.z, p2.y);
  float4 s1 = float4(p0.y, p1.x, p1.w, p2.z);
  float4 s2 = float4(p0.z, p1.y, p2.x, p2.w);

  const uint h_dyn = max(cfg.H_dyn, 1u);
  const uint head_dim4 = max(C4 / h_dyn, 1u);
  const uint dh = min(c4 / head_dim4, h_dyn - 1u);

  const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(x_in);
  device vec<bfloat, 4>* y4 = reinterpret_cast<device vec<bfloat, 4>*>(y_out);
  const device vec<bfloat, 4>* dw4 = reinterpret_cast<const device vec<bfloat, 4>*>(dyn_w);

  const uint tp_pk = cfg.tree_parent_packed;
  if (tp_pk != 0u && cfg.T <= 8u) {
    const float4 pre0 = s0, pre1 = s1, pre2 = s2;
    float4 hist[8];
    for (uint t = 0u; t < cfg.T; ++t) {
      const ulong xoff4 = (ulong(b) * cfg.T + t) * C4 + c4;
      float4 xt = float4(x4[xoff4]);
      hist[t] = xt;
      int a1 = int((tp_pk >> (t * 4u)) & 0xFu) - 1;
      int a2 = (a1 >= 0 && uint(a1) < t) ? (int((tp_pk >> (uint(a1) * 4u)) & 0xFu) - 1) : -1;
      int a3 = (a2 >= 0 && uint(a2) < uint(a1)) ? (int((tp_pk >> (uint(a2) * 4u)) & 0xFu) - 1) : -1;
      float4 t2 = (a1 >= 0) ? hist[uint(a1)] : pre2;
      float4 t1 = (a1 >= 0) ? ((a2 >= 0) ? hist[uint(a2)] : pre2) : pre1;
      float4 t0 = (a1 >= 0) ? ((a2 >= 0) ? ((a3 >= 0) ? hist[uint(a3)] : pre2) : pre1) : pre0;
      float4 acc = no_res ? float4(0.0f) : xt;
      if (!is_dyn) {
        acc += sw0 * t0 + sw1 * t1 + sw2 * t2 + sw3 * xt;
      } else {
        float4 dw = float4(dw4[(ulong(b) * cfg.T + t) * h_dyn + dh]);
        acc += (sw0 + dw.x) * xt + (sw1 + dw.y) * t2 + (sw2 + dw.z) * t1 + (sw3 + dw.w) * t0;
      }
      y4[xoff4] = vec<bfloat, 4>(acc * inv_norm);
      s0 = t1; s1 = t2; s2 = xt;
    }
  } else {
    for (uint t = 0u; t < cfg.T; ++t) {
      const ulong xoff4 = (ulong(b) * cfg.T + t) * C4 + c4;
      float4 xt = float4(x4[xoff4]);
      float4 acc = no_res ? float4(0.0f) : xt;
      if (!is_dyn) {
        acc += sw0 * s0 + sw1 * s1 + sw2 * s2 + sw3 * xt;
      } else {
        float4 dw = float4(dw4[(ulong(b) * cfg.T + t) * h_dyn + dh]);
        acc += (sw0 + dw.x) * xt + (sw1 + dw.y) * s2 + (sw2 + dw.z) * s1 + (sw3 + dw.w) * s0;
      }
      y4[xoff4] = vec<bfloat, 4>(acc * inv_norm);
      s0 = s1;
      s1 = s2;
      s2 = xt;
    }
  }

  st4[0] = vec<bfloat, 4>(float4(s0.x, s1.x, s2.x, s0.y));
  st4[1] = vec<bfloat, 4>(float4(s1.y, s2.y, s0.z, s1.z));
  st4[2] = vec<bfloat, 4>(float4(s2.z, s0.w, s1.w, s2.w));
}

// Exact Block Attention Residuals (AttnRes) — template-specialized, zero-spill, batched-barrier, vectorized.
// Grid: (T, 1, 1), TG: (256, 1, 1). Supports num_blocks + 1 <= 64, Q_STREAMS in {1, 2, 3, 4, 8}.
template <uint Q_STREAMS>
[[kernel]] void mg_attn_res_mix_t(
    const device bfloat* stack_in     [[buffer(0)]], // [num_blocks, T, D]
    const device bfloat* last_in      [[buffer(1)]], // [T, D]
    const device bfloat* addend_in    [[buffer(2)]], // [T, D] (optional)
    const device float* query         [[buffer(3)]], // [Q_streams, D] (pre-scaled by D^-0.5)
    const device bfloat* norm_weight  [[buffer(4)]], // [Q_streams, D] (optional)
    device bfloat* out_bf16           [[buffer(5)]], // [Q_streams, T, D]
    device float* out_f32             [[buffer(6)]], // [Q_streams, T, D] (when OUT_FP32)
    constant MgAttnResDesc& cfg       [[buffer(7)]],
    uint t                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]]) {
  if (t >= cfg.T) return;

  const uint N = min(cfg.num_blocks + 1u, 64u);
  const uint Qs = min(cfg.Q_streams, Q_STREAMS);
  const uint D = cfg.D;
  const bool has_addend = (cfg.flags & MG_ATTNRES_FLAG_HAS_ADDEND) != 0u;
  const bool has_nw = (cfg.flags & MG_ATTNRES_FLAG_HAS_NORM_WEIGHT) != 0u;
  const bool norm_vals = (cfg.flags & MG_ATTNRES_FLAG_NORM_VALUES) != 0u;
  const bool out_fp32 = (cfg.flags & MG_ATTNRES_FLAG_OUT_FP32) != 0u;
  const bool vec4_ok = ((D & 3u) == 0u);
  const uint D4 = D >> 2u;

  threadgroup float sm_inv_rms[64];
  threadgroup float sm_probs[Q_STREAMS * 64];
  threadgroup float sm_rstd[Q_STREAMS];
  // Batched Pass-1 reduction slots: [8 simdgroups][64] for ss and [Q_STREAMS][64][8] for qdot
  threadgroup float sm_ss[64 * 8];
  threadgroup float sm_qd[Q_STREAMS * 64 * 8];

  // Pass 1: compute per-source ss and qdot[0..Q_STREAMS-1] with ZERO inner TG barriers!
  for (uint n = 0u; n < N; ++n) {
    const bool is_last = (n == cfg.num_blocks);
    const ulong sbase = is_last ? (ulong(t) * D) : ((ulong(n) * cfg.T + t) * D);
    float ss = 0.0f;
    float qdot[Q_STREAMS];
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) qdot[q] = 0.0f;

    if (vec4_ok) {
      const ulong sbase4 = sbase >> 2u;
      const device vec<bfloat, 4>* src4 = reinterpret_cast<const device vec<bfloat, 4>*>(is_last ? last_in : stack_in) + sbase4;
      const device vec<bfloat, 4>* add4 = reinterpret_cast<const device vec<bfloat, 4>*>(addend_in) + sbase4;
      const device float4* q4 = reinterpret_cast<const device float4*>(query);
      for (uint d4 = tid; d4 < D4; d4 += 256u) {
        float4 vf = float4(src4[d4]);
        if (is_last && has_addend) vf += float4(add4[d4]);
        ss += dot(vf, vf);
#pragma clang loop unroll(full)
        for (uint q = 0u; q < Q_STREAMS; ++q) {
          if (q < Qs) qdot[q] += dot(q4[ulong(q) * D4 + d4], vf);
        }
      }
    } else {
      for (uint d = tid; d < D; d += 256u) {
        float v = is_last
            ? (float(last_in[sbase + d]) + (has_addend ? float(addend_in[sbase + d]) : 0.0f))
            : float(stack_in[sbase + d]);
        ss += v * v;
#pragma clang loop unroll(full)
        for (uint q = 0u; q < Q_STREAMS; ++q) {
          if (q < Qs) qdot[q] += query[ulong(q) * D + d] * v;
        }
      }
    }

    float ss_sg = simd_sum(ss);
    if (lane == 0u) sm_ss[n * 8u + sg] = ss_sg;
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float qd_sg = simd_sum(qdot[q]);
        if (lane == 0u) sm_qd[(q * 64u + n) * 8u + sg] = qd_sg;
      }
    }
  }
  // Single TG barrier finishes ALL N * (1 + Q_STREAMS) reductions at once!
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce 8 simdgroup partials per n -> sm_inv_rms[n] and sm_probs[q * 64 + n]
  if (tid < N) {
    uint n = tid;
    float s_tot = 0.0f;
#pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) s_tot += sm_ss[n * 8u + s];
    float irms = rsqrt(s_tot / float(D) + cfg.eps);
    sm_inv_rms[n] = irms;
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float q_tot = 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) q_tot += sm_qd[(q * 64u + n) * 8u + s];
        sm_probs[q * 64u + n] = q_tot * irms;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Softmax over N for each query stream q (pre-multiply norm_vals inv_rms into weights!)
  if (tid < Qs) {
    uint q = tid;
    float mx = -INFINITY;
    for (uint n = 0u; n < N; ++n) mx = max(mx, sm_probs[q * 64u + n]);
    float sm = 0.0f;
    for (uint n = 0u; n < N; ++n) {
      float e = exp(sm_probs[q * 64u + n] - mx);
      sm_probs[q * 64u + n] = e;
      sm += e;
    }
    float inv_sm = 1.0f / max(sm, 1e-30f);
    for (uint n = 0u; n < N; ++n) {
      float w = sm_probs[q * 64u + n] * inv_sm;
      if (norm_vals) w *= sm_inv_rms[n];
      sm_probs[q * 64u + n] = w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: single-pass mix + register-cached post-RMSNorm (zero Pass-3 re-reads for D <= 6144!)
  if (vec4_ok && D4 <= 1536u) {
    constexpr uint MAX_IT = 6u; // 6 * 256 * 4 = 6144 elements (covers Mini D=2304 in 3 iters & Small D=4608 in 5 iters!)
    const uint n_it = (D4 + 255u) >> 8u;
    const device vec<bfloat, 4>* stk4 = reinterpret_cast<const device vec<bfloat, 4>*>(stack_in);
    const device vec<bfloat, 4>* lst4 = reinterpret_cast<const device vec<bfloat, 4>*>(last_in) + (ulong(t) * D4);
    const device vec<bfloat, 4>* add4 = reinterpret_cast<const device vec<bfloat, 4>*>(addend_in) + (ulong(t) * D4);
    const device vec<bfloat, 4>* nw4 = reinterpret_cast<const device vec<bfloat, 4>*>(norm_weight);
    device vec<bfloat, 4>* obf4 = reinterpret_cast<device vec<bfloat, 4>*>(out_bf16);
    device float4* of32_4 = reinterpret_cast<device float4*>(out_f32);

    if (!has_nw) {
      for (uint it = 0u; it < n_it; ++it) {
        const uint d4 = tid + it * 256u;
        if (d4 >= D4) break;
        float4 acc[Q_STREAMS];
#pragma clang loop unroll(full)
        for (uint q = 0u; q < Q_STREAMS; ++q) acc[q] = float4(0.0f);
        for (uint n = 0u; n < N; ++n) {
          float4 vf = (n == cfg.num_blocks)
              ? (float4(lst4[d4]) + (has_addend ? float4(add4[d4]) : float4(0.0f)))
              : float4(stk4[(ulong(n) * cfg.T + t) * D4 + d4]);
#pragma clang loop unroll(full)
          for (uint q = 0u; q < Q_STREAMS; ++q) {
            if (q < Qs) acc[q] += sm_probs[q * 64u + n] * vf;
          }
        }
#pragma clang loop unroll(full)
        for (uint q = 0u; q < Q_STREAMS; ++q) {
          if (q < Qs) {
            ulong o4 = (ulong(q) * cfg.T + t) * D4 + d4;
            if (out_fp32) of32_4[o4] = acc[q];
            else obf4[o4] = vec<bfloat, 4>(acc[q]);
          }
        }
      }
      return;
    }

    // has_nw == true: cache mixed vector in registers per q (only 24 floats/thread, ZERO spills & ZERO Pass-3!)
    // For Q_STREAMS == 1 (89/120 calls), executes once; for Q_STREAMS == 3 (8 global calls), processes 1 stream at a time cleanly in registers.
    if (Q_STREAMS == 1u) {
      float4 reg[MAX_IT];
      float mss = 0.0f;
#pragma clang loop unroll(full)
      for (uint it = 0u; it < MAX_IT; ++it) {
        const uint d4 = tid + it * 256u;
        if (d4 < D4) {
          float4 a = float4(0.0f);
          for (uint n = 0u; n < N; ++n) {
            float4 vf = (n == cfg.num_blocks)
                ? (float4(lst4[d4]) + (has_addend ? float4(add4[d4]) : float4(0.0f)))
                : float4(stk4[(ulong(n) * cfg.T + t) * D4 + d4]);
            a += sm_probs[n] * vf;
          }
          reg[it] = a;
          mss += dot(a, a);
        }
      }
      float mss_sg = simd_sum(mss);
      if (lane == 0u) sm_ss[sg] = mss_sg;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float tot = 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) tot += sm_ss[s];
        sm_rstd[0] = rsqrt(tot / float(D) + cfg.eps);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float rstd = sm_rstd[0];
#pragma clang loop unroll(full)
      for (uint it = 0u; it < MAX_IT; ++it) {
        const uint d4 = tid + it * 256u;
        if (d4 < D4) {
          float4 y = reg[it] * (rstd * float4(nw4[d4]));
          ulong o4 = ulong(t) * D4 + d4;
          if (out_fp32) of32_4[o4] = y;
          else obf4[o4] = vec<bfloat, 4>(y);
        }
      }
      return;
    }

    // Q_STREAMS > 1 with has_nw: compute all streams' mix_ss in one pass, cache in out_bf16/f32 or registers
    float mix_ss[Q_STREAMS];
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) mix_ss[q] = 0.0f;
    for (uint it = 0u; it < n_it; ++it) {
      const uint d4 = tid + it * 256u;
      if (d4 >= D4) break;
      float4 acc[Q_STREAMS];
#pragma clang loop unroll(full)
      for (uint q = 0u; q < Q_STREAMS; ++q) acc[q] = float4(0.0f);
      for (uint n = 0u; n < N; ++n) {
        float4 vf = (n == cfg.num_blocks)
            ? (float4(lst4[d4]) + (has_addend ? float4(add4[d4]) : float4(0.0f)))
            : float4(stk4[(ulong(n) * cfg.T + t) * D4 + d4]);
#pragma clang loop unroll(full)
        for (uint q = 0u; q < Q_STREAMS; ++q) {
          if (q < Qs) acc[q] += sm_probs[q * 64u + n] * vf;
        }
      }
#pragma clang loop unroll(full)
      for (uint q = 0u; q < Q_STREAMS; ++q) {
        if (q < Qs) {
          mix_ss[q] += dot(acc[q], acc[q]);
          ulong o4 = (ulong(q) * cfg.T + t) * D4 + d4;
          if (out_fp32) of32_4[o4] = acc[q];
          else obf4[o4] = vec<bfloat, 4>(acc[q]);
        }
      }
    }
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float ms_sg = simd_sum(mix_ss[q]);
        if (lane == 0u) sm_ss[q * 8u + sg] = ms_sg;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < Qs) {
      float tot = 0.0f;
#pragma clang loop unroll(full)
      for (uint s = 0u; s < 8u; ++s) tot += sm_ss[tid * 8u + s];
      sm_rstd[tid] = rsqrt(tot / float(D) + cfg.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0u; it < n_it; ++it) {
      const uint d4 = tid + it * 256u;
      if (d4 >= D4) break;
#pragma clang loop unroll(full)
      for (uint q = 0u; q < Q_STREAMS; ++q) {
        if (q < Qs) {
          ulong o4 = (ulong(q) * cfg.T + t) * D4 + d4;
          float4 v = out_fp32 ? of32_4[o4] : float4(obf4[o4]);
          float4 y = v * (sm_rstd[q] * float4(nw4[ulong(q) * D4 + d4]));
          if (out_fp32) of32_4[o4] = y;
          else obf4[o4] = vec<bfloat, 4>(y);
        }
      }
    }
    return;
  }

  // Generic scalar fallback (arbitrary D > 6144 or D % 4 != 0)
  float mix_ss[Q_STREAMS];
#pragma clang loop unroll(full)
  for (uint q = 0u; q < Q_STREAMS; ++q) mix_ss[q] = 0.0f;
  if (has_nw) {
    for (uint d = tid; d < D; d += 256u) {
      float acc[Q_STREAMS];
#pragma clang loop unroll(full)
      for (uint q = 0u; q < Q_STREAMS; ++q) acc[q] = 0.0f;
      for (uint n = 0u; n < N; ++n) {
        bool is_last = (n == cfg.num_blocks);
        ulong sbase = is_last ? (ulong(t) * D) : ((ulong(n) * cfg.T + t) * D);
        float v = is_last
            ? (float(last_in[sbase + d]) + (has_addend ? float(addend_in[sbase + d]) : 0.0f))
            : float(stack_in[sbase + d]);
#pragma clang loop unroll(full)
        for (uint q = 0u; q < Q_STREAMS; ++q) {
          if (q < Qs) acc[q] += sm_probs[q * 64u + n] * v;
        }
      }
#pragma clang loop unroll(full)
      for (uint q = 0u; q < Q_STREAMS; ++q) {
        if (q < Qs) mix_ss[q] += acc[q] * acc[q];
      }
    }
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float ms_sg = simd_sum(mix_ss[q]);
        if (lane == 0u) sm_ss[q * 8u + sg] = ms_sg;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < Qs) {
      float tot = 0.0f;
#pragma clang loop unroll(full)
      for (uint s = 0u; s < 8u; ++s) tot += sm_ss[tid * 8u + s];
      sm_rstd[tid] = rsqrt(tot / float(D) + cfg.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint d = tid; d < D; d += 256u) {
    float acc[Q_STREAMS];
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) acc[q] = 0.0f;
    for (uint n = 0u; n < N; ++n) {
      bool is_last = (n == cfg.num_blocks);
      ulong sbase = is_last ? (ulong(t) * D) : ((ulong(n) * cfg.T + t) * D);
      float v = is_last
          ? (float(last_in[sbase + d]) + (has_addend ? float(addend_in[sbase + d]) : 0.0f))
          : float(stack_in[sbase + d]);
#pragma clang loop unroll(full)
      for (uint q = 0u; q < Q_STREAMS; ++q) {
        if (q < Qs) acc[q] += sm_probs[q * 64u + n] * v;
      }
    }
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float y = acc[q];
        if (has_nw) y *= sm_rstd[q] * float(norm_weight[ulong(q) * D + d]);
        ulong ooff = (ulong(q) * cfg.T + t) * D + d;
        if (out_fp32) out_f32[ooff] = y;
        else out_bf16[ooff] = bfloat(y);
      }
    }
  }
}
template [[host_name("mg_attn_res_mix_q1")]] [[kernel]] void mg_attn_res_mix_t<1u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_q2")]] [[kernel]] void mg_attn_res_mix_t<2u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_q3")]] [[kernel]] void mg_attn_res_mix_t<3u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_q4")]] [[kernel]] void mg_attn_res_mix_t<4u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix")]] [[kernel]] void mg_attn_res_mix_t<8u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint);

// Single-pass register-cached AttnRes mix for T==1, D4 <= 1024 (D <= 4096), N <= 10!
// Loads stack_in, last_in, and query ONCE into registers — ZERO Pass-2 stack re-reads and ZERO N*query re-reads!
template <uint Q_STREAMS>
[[kernel]] void mg_attn_res_mix_fast_t(
    const device bfloat* stack_in     [[buffer(0)]],
    const device bfloat* last_in      [[buffer(1)]],
    const device bfloat* addend_in    [[buffer(2)]],
    const device float* query         [[buffer(3)]],
    const device bfloat* norm_weight  [[buffer(4)]],
    device bfloat* out_bf16           [[buffer(5)]],
    device float* out_f32             [[buffer(6)]],
    constant MgAttnResDesc& cfg       [[buffer(7)]],
    uint t                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint n_sg                         [[simdgroups_per_threadgroup]]) {
  if (t >= cfg.T) return;
  const uint N = min(cfg.num_blocks + 1u, 10u);
  const uint Qs = min(cfg.Q_streams, Q_STREAMS);
  const uint D = cfg.D;
  const uint D4 = D >> 2u;
  const bool has_addend = (cfg.flags & MG_ATTNRES_FLAG_HAS_ADDEND) != 0u;
  const bool has_nw = (cfg.flags & MG_ATTNRES_FLAG_HAS_NORM_WEIGHT) != 0u;
  const bool norm_vals = (cfg.flags & MG_ATTNRES_FLAG_NORM_VALUES) != 0u;
  const bool out_fp32 = (cfg.flags & MG_ATTNRES_FLAG_OUT_FP32) != 0u;
  const bool active = (tid < D4);

  const device float4* q4 = reinterpret_cast<const device float4*>(query);
  float4 q_reg[Q_STREAMS];
#pragma clang loop unroll(full)
  for (uint q = 0u; q < Q_STREAMS; ++q) {
    q_reg[q] = (active && q < Qs) ? q4[ulong(q) * D4 + tid] : float4(0.0f);
  }

  const device vec<bfloat, 4>* stk4 = reinterpret_cast<const device vec<bfloat, 4>*>(stack_in);
  const device vec<bfloat, 4>* lst4 = reinterpret_cast<const device vec<bfloat, 4>*>(last_in) + ulong(t) * D4;
  const device vec<bfloat, 4>* add4 = reinterpret_cast<const device vec<bfloat, 4>*>(addend_in) + ulong(t) * D4;

  // Compact TG-SRAM: max 32 simdgroups * 10 blocks
  threadgroup float sm_inv_rms[10];
  threadgroup float sm_probs[Q_STREAMS * 10];
  threadgroup float sm_ss[10 * 32];
  threadgroup float sm_qd[Q_STREAMS * 10 * 32];
  threadgroup float sm_rstd[Q_STREAMS];
  threadgroup float sm_post[32];

  // Pass 1: single L1/L2-warmed scan (zero stack spills, register-cached query!)
  for (uint n = 0u; n < N; ++n) {
    float4 vf = float4(0.0f);
    if (active) {
      if (n == cfg.num_blocks) {
        vf = float4(lst4[tid]) + (has_addend ? float4(add4[tid]) : float4(0.0f));
      } else {
        vf = float4(stk4[(ulong(n) * cfg.T + t) * D4 + tid]);
      }
    }
    float ss_sg = simd_sum(dot(vf, vf));
    if (lane == 0u) sm_ss[n * 32u + sg] = ss_sg;
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float qd_sg = simd_sum(dot(q_reg[q], vf));
        if (lane == 0u) sm_qd[(q * 10u + n) * 32u + sg] = qd_sg;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce n_sg partials per n -> sm_inv_rms[n] and sm_probs[q*10 + n]
  if (tid < N) {
    uint n = tid;
    float s_tot = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) s_tot += sm_ss[n * 32u + s];
    float irms = rsqrt(s_tot / float(D) + cfg.eps);
    sm_inv_rms[n] = irms;
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float q_tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) q_tot += sm_qd[(q * 10u + n) * 32u + s];
        sm_probs[q * 10u + n] = q_tot * irms;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < Qs) {
    uint q = tid;
    float mx = -INFINITY;
    for (uint n = 0u; n < N; ++n) mx = max(mx, sm_probs[q * 10u + n]);
    float sm = 0.0f;
    for (uint n = 0u; n < N; ++n) {
      float e = exp(sm_probs[q * 10u + n] - mx);
      sm_probs[q * 10u + n] = e;
      sm += e;
    }
    float inv_sm = 1.0f / max(sm, 1e-30f);
    for (uint n = 0u; n < N; ++n) {
      float w = sm_probs[q * 10u + n] * inv_sm;
      if (norm_vals) w *= sm_inv_rms[n];
      sm_probs[q * 10u + n] = w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: L1/L2-resident mix + fused post-RMSNorm (zero Pass-3 re-reads, zero stack spills!)
  const device vec<bfloat, 4>* nw4 = reinterpret_cast<const device vec<bfloat, 4>*>(norm_weight);
  device vec<bfloat, 4>* obf4 = reinterpret_cast<device vec<bfloat, 4>*>(out_bf16);
  device float4* of32_4 = reinterpret_cast<device float4*>(out_f32);

  float4 acc[Q_STREAMS];
#pragma clang loop unroll(full)
  for (uint q = 0u; q < Q_STREAMS; ++q) acc[q] = float4(0.0f);
  if (active) {
    for (uint n = 0u; n < N; ++n) {
      float4 vf = (n == cfg.num_blocks)
          ? (float4(lst4[tid]) + (has_addend ? float4(add4[tid]) : float4(0.0f)))
          : float4(stk4[(ulong(n) * cfg.T + t) * D4 + tid]);
#pragma clang loop unroll(full)
      for (uint q = 0u; q < Q_STREAMS; ++q) {
        if (q < Qs) acc[q] += sm_probs[q * 10u + n] * vf;
      }
    }
  }

  if (!has_nw) {
    if (active) {
#pragma clang loop unroll(full)
      for (uint q = 0u; q < Q_STREAMS; ++q) {
        if (q < Qs) {
          ulong o4 = (ulong(q) * cfg.T + t) * D4 + tid;
          if (out_fp32) of32_4[o4] = acc[q];
          else obf4[o4] = vec<bfloat, 4>(acc[q]);
        }
      }
    }
    return;
  }

#pragma clang loop unroll(full)
  for (uint q = 0u; q < Q_STREAMS; ++q) {
    if (q < Qs) {
      float mss = active ? dot(acc[q], acc[q]) : 0.0f;
      float sg_s = simd_sum(mss);
      if (lane == 0u) sm_post[sg] = sg_s;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += sm_post[s];
        sm_rstd[q] = rsqrt(tot / float(D) + cfg.eps);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (active) {
        float4 out_v = acc[q] * sm_rstd[q] * float4(nw4[ulong(q) * D4 + tid]);
        ulong o4 = (ulong(q) * cfg.T + t) * D4 + tid;
        if (out_fp32) of32_4[o4] = out_v;
        else obf4[o4] = vec<bfloat, 4>(out_v);
      }
      if (q + 1u < Qs) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("mg_attn_res_mix_fast_q1")]] [[kernel]] void mg_attn_res_mix_fast_t<1u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_fast_q2")]] [[kernel]] void mg_attn_res_mix_fast_t<2u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_fast_q3")]] [[kernel]] void mg_attn_res_mix_fast_t<3u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_fast_q4")]] [[kernel]] void mg_attn_res_mix_fast_t<4u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint, uint);

// Single-pass 2x-bfloat4 register-cached AttnRes mix for 4096 < D <= 8192 (e.g. 594B Small D=4608, D4=1152 -> TG=576)!
// Handles ALL T >= 1 (B=1, B=8 verify, B=16 prefill) with 1x stack load, 1x query load, ZERO Pass-2 DRAM re-reads!
template <uint Q_STREAMS>
[[kernel]] void mg_attn_res_mix_fast2_t(
    const device bfloat* stack_in     [[buffer(0)]],
    const device bfloat* last_in      [[buffer(1)]],
    const device bfloat* addend_in    [[buffer(2)]],
    const device float* query         [[buffer(3)]],
    const device bfloat* norm_weight  [[buffer(4)]],
    device bfloat* out_bf16           [[buffer(5)]],
    device float* out_f32             [[buffer(6)]],
    constant MgAttnResDesc& cfg       [[buffer(7)]],
    uint t                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tg_sz                        [[threads_per_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint n_sg                         [[simdgroups_per_threadgroup]]) {
  if (t >= cfg.T) return;
  const uint N = min(cfg.num_blocks + 1u, 10u);
  const uint Qs = min(cfg.Q_streams, Q_STREAMS);
  const uint D = cfg.D;
  const uint D4 = D >> 2u;
  const bool has_addend = (cfg.flags & MG_ATTNRES_FLAG_HAS_ADDEND) != 0u;
  const bool has_nw = (cfg.flags & MG_ATTNRES_FLAG_HAS_NORM_WEIGHT) != 0u;
  const bool norm_vals = (cfg.flags & MG_ATTNRES_FLAG_NORM_VALUES) != 0u;
  const bool out_fp32 = (cfg.flags & MG_ATTNRES_FLAG_OUT_FP32) != 0u;
  const uint i0 = tid;
  const uint i1 = tid + tg_sz;
  const bool a0 = (i0 < D4);
  const bool a1 = (i1 < D4);

  const device float4* q4 = reinterpret_cast<const device float4*>(query);
  float4 qr0[Q_STREAMS], qr1[Q_STREAMS];
#pragma clang loop unroll(full)
  for (uint q = 0u; q < Q_STREAMS; ++q) {
    qr0[q] = (a0 && q < Qs) ? q4[ulong(q) * D4 + i0] : float4(0.0f);
    qr1[q] = (a1 && q < Qs) ? q4[ulong(q) * D4 + i1] : float4(0.0f);
  }

  const device vec<bfloat, 4>* stk4 = reinterpret_cast<const device vec<bfloat, 4>*>(stack_in);
  const device vec<bfloat, 4>* lst4 = reinterpret_cast<const device vec<bfloat, 4>*>(last_in) + ulong(t) * D4;
  const device vec<bfloat, 4>* add4 = reinterpret_cast<const device vec<bfloat, 4>*>(addend_in) + ulong(t) * D4;

  threadgroup float sm_inv_rms[10];
  threadgroup float sm_probs[Q_STREAMS * 10];
  threadgroup float sm_ss[10 * 32];
  threadgroup float sm_qd[Q_STREAMS * 10 * 32];
  threadgroup float sm_rstd[Q_STREAMS];
  threadgroup float sm_post[32];

  // Zero-spill Pass 1 (register-cached query, L1/L2-warmed stack scan, <=40 regs/thread -> 1024 max TG!)
  for (uint n = 0u; n < N; ++n) {
    float4 v0 = float4(0.0f), v1 = float4(0.0f);
    if (n == cfg.num_blocks) {
      if (a0) v0 = float4(lst4[i0]) + (has_addend ? float4(add4[i0]) : float4(0.0f));
      if (a1) v1 = float4(lst4[i1]) + (has_addend ? float4(add4[i1]) : float4(0.0f));
    } else {
      const ulong sbase = (ulong(n) * cfg.T + t) * D4;
      if (a0) v0 = float4(stk4[sbase + i0]);
      if (a1) v1 = float4(stk4[sbase + i1]);
    }
    float ss_sg = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0u) sm_ss[n * 32u + sg] = ss_sg;
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float qd_sg = simd_sum(dot(qr0[q], v0) + dot(qr1[q], v1));
        if (lane == 0u) sm_qd[(q * 10u + n) * 32u + sg] = qd_sg;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < N) {
    uint n = tid;
    float s_tot = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) s_tot += sm_ss[n * 32u + s];
    float irms = rsqrt(s_tot / float(D) + cfg.eps);
    sm_inv_rms[n] = irms;
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float q_tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) q_tot += sm_qd[(q * 10u + n) * 32u + s];
        sm_probs[q * 10u + n] = q_tot * irms;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < Qs) {
    uint q = tid;
    float mx = -INFINITY;
    for (uint n = 0u; n < N; ++n) mx = max(mx, sm_probs[q * 10u + n]);
    float sm = 0.0f;
    for (uint n = 0u; n < N; ++n) {
      float e = exp(sm_probs[q * 10u + n] - mx);
      sm_probs[q * 10u + n] = e;
      sm += e;
    }
    float inv_sm = 1.0f / max(sm, 1e-30f);
    for (uint n = 0u; n < N; ++n) {
      float w = sm_probs[q * 10u + n] * inv_sm;
      if (norm_vals) w *= sm_inv_rms[n];
      sm_probs[q * 10u + n] = w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device vec<bfloat, 4>* nw4 = reinterpret_cast<const device vec<bfloat, 4>*>(norm_weight);
  device vec<bfloat, 4>* obf4 = reinterpret_cast<device vec<bfloat, 4>*>(out_bf16);
  device float4* of32_4 = reinterpret_cast<device float4*>(out_f32);

  float4 acc0[Q_STREAMS], acc1[Q_STREAMS];
#pragma clang loop unroll(full)
  for (uint q = 0u; q < Q_STREAMS; ++q) { acc0[q] = float4(0.0f); acc1[q] = float4(0.0f); }
  for (uint n = 0u; n < N; ++n) {
    float4 v0 = float4(0.0f), v1 = float4(0.0f);
    if (n == cfg.num_blocks) {
      if (a0) v0 = float4(lst4[i0]) + (has_addend ? float4(add4[i0]) : float4(0.0f));
      if (a1) v1 = float4(lst4[i1]) + (has_addend ? float4(add4[i1]) : float4(0.0f));
    } else {
      const ulong sbase = (ulong(n) * cfg.T + t) * D4;
      if (a0) v0 = float4(stk4[sbase + i0]);
      if (a1) v1 = float4(stk4[sbase + i1]);
    }
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        float w = sm_probs[q * 10u + n];
        acc0[q] += w * v0;
        acc1[q] += w * v1;
      }
    }
  }

  if (!has_nw) {
#pragma clang loop unroll(full)
    for (uint q = 0u; q < Q_STREAMS; ++q) {
      if (q < Qs) {
        ulong ob = (ulong(q) * cfg.T + t) * D4;
        if (a0) { if (out_fp32) of32_4[ob + i0] = acc0[q]; else obf4[ob + i0] = vec<bfloat, 4>(acc0[q]); }
        if (a1) { if (out_fp32) of32_4[ob + i1] = acc1[q]; else obf4[ob + i1] = vec<bfloat, 4>(acc1[q]); }
      }
    }
    return;
  }

#pragma clang loop unroll(full)
  for (uint q = 0u; q < Q_STREAMS; ++q) {
    if (q < Qs) {
      float mss = (a0 ? dot(acc0[q], acc0[q]) : 0.0f) + (a1 ? dot(acc1[q], acc1[q]) : 0.0f);
      float sg_s = simd_sum(mss);
      if (lane == 0u) sm_post[sg] = sg_s;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += sm_post[s];
        sm_rstd[q] = rsqrt(tot / float(D) + cfg.eps);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float rs = sm_rstd[q];
      ulong ob = (ulong(q) * cfg.T + t) * D4;
      ulong nwb = ulong(q) * D4;
      if (a0) {
        float4 ov = acc0[q] * rs * float4(nw4[nwb + i0]);
        if (out_fp32) of32_4[ob + i0] = ov; else obf4[ob + i0] = vec<bfloat, 4>(ov);
      }
      if (a1) {
        float4 ov = acc1[q] * rs * float4(nw4[nwb + i1]);
        if (out_fp32) of32_4[ob + i1] = ov; else obf4[ob + i1] = vec<bfloat, 4>(ov);
      }
      if (q + 1u < Qs) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("mg_attn_res_mix_fast2_q1")]] [[kernel]] void mg_attn_res_mix_fast2_t<1u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_fast2_q2")]] [[kernel]] void mg_attn_res_mix_fast2_t<2u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_fast2_q3")]] [[kernel]] void mg_attn_res_mix_fast2_t<3u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint, uint, uint);
template [[host_name("mg_attn_res_mix_fast2_q4")]] [[kernel]] void mg_attn_res_mix_fast2_t<4u>(const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device bfloat*, device bfloat*, device float*, constant MgAttnResDesc&, uint, uint, uint, uint, uint, uint);
)MSL";

  // =========================================================================
  // PART 3: FP32-Native Streaming Activation Wire Codecs &
  //         FP32RouterSubspaceCodec (INT12 QR-Subspace + FWHT-64 Complement)
  // =========================================================================
  s += R"MSL(
inline float mg_wire_load_elem(const device uchar* buf, ulong idx, bool is_f32) {
  if (is_f32) return reinterpret_cast<const device float*>(buf)[idx];
  return float(reinterpret_cast<const device bfloat*>(buf)[idx]);
}

inline void mg_wire_store_elem(device uchar* buf, ulong idx, float val, bool is_f32, bool accum) {
  if (is_f32) {
    device float* p = reinterpret_cast<device float*>(buf);
    p[idx] = accum ? (p[idx] + val) : val;
  } else {
    device bfloat* p = reinterpret_cast<device bfloat*>(buf);
    p[idx] = bfloat(accum ? (float(p[idx]) + val) : val);
  }
}

inline void mg_wire_pack_blk64(
    float a, float b, uint codec_id, bool use_had,
    uint lane, device uchar* out) {
  uint idx0 = 0u, idx1 = 0u;
  float val0 = 0.0f, val1 = 0.0f;
  bool with_top2 = (codec_id == MG_CODEC_SEL2_HAD_INT4 || codec_id == MG_CODEC_SEL2_HAD_INT6);
  if (with_top2) {
    mg_extract_top2_outliers(a, b, lane, idx0, val0, idx1, val1);
  }
  if (use_had) {
    a *= mg_rad_sign(lane * 2u);
    b *= mg_rad_sign(lane * 2u + 1u);
    mg_fwht64_simd_pair(a, b, lane);
  }
  float amax = simd_max(max(fabs(a), fabs(b)));
  if (codec_id == MG_CODEC_HAD_INT8) {
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    char qa = char(clamp(int(rint(a * inv_s)), -127, 127));
    char qb = char(clamp(int(rint(b * inv_s)), -127, 127));
    out[lane * 2u] = uchar(qa);
    out[lane * 2u + 1u] = uchar(qb);
    if (lane == 0u) mg_store_f32_unaligned(out + 64u, sc);
  } else if (codec_id == MG_CODEC_HAD_INT6 || codec_id == MG_CODEC_SEL2_HAD_INT6) {
    float sc = (amax > 0.0f) ? (amax / 31.0f) : 0.0f;
    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    mg_pack_int6_payload_u8(out, a, b, inv_s, lane);
    if (lane == 0u) {
      mg_store_f32_unaligned(out + 48u, sc);
      if (with_top2) mg_store_top2_meta(out + 52u, idx0, val0, idx1, val1);
    }
  } else {
    // HAD_INT4 / SEL2_HAD_INT4
    float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint qa = uint(clamp(int(rint(a * inv_s)), -7, 7) + 7);
    uint qb = uint(clamp(int(rint(b * inv_s)), -7, 7) + 7);
    out[lane] = uchar((qa & 0xFu) | ((qb & 0xFu) << 4u));
    if (lane == 0u) {
      mg_store_f32_unaligned(out + 32u, sc);
      if (with_top2) mg_store_top2_meta(out + 36u, idx0, val0, idx1, val1);
    }
  }
}

inline void mg_wire_decode_had_domain_blk64(
    const device uchar* pkt, uint codec_id, uint lane,
    thread float& a, thread float& b) {
  if (codec_id == MG_CODEC_HAD_INT8) {
    float s = mg_load_f32_unaligned(pkt + 64u);
    a = float(char(pkt[lane * 2u])) * s;
    b = float(char(pkt[lane * 2u + 1u])) * s;
  } else if (codec_id == MG_CODEC_HAD_INT6 || codec_id == MG_CODEC_SEL2_HAD_INT6) {
    float s = mg_load_f32_unaligned(pkt + 48u);
    mg_unpack_int6_pair_u8(pkt, lane, s, a, b);
  } else {
    float s = mg_load_f32_unaligned(pkt + 32u);
    uchar byte = pkt[lane];
    a = float(int(byte & 0xFu) - 7) * s;
    b = float(int((byte >> 4u) & 0xFu) - 7) * s;
  }
}

inline uint mg_wire_bpb_dev(uint codec_id) {
  if (codec_id == MG_CODEC_HAD_INT8) return 68u;
  if (codec_id == MG_CODEC_HAD_INT6) return 52u;
  if (codec_id == MG_CODEC_HAD_INT4) return 36u;
  if (codec_id == MG_CODEC_SEL2_HAD_INT4) return 42u;
  if (codec_id == MG_CODEC_SEL2_HAD_INT6) return 58u;
  return 68u;
}

// FP32-native (or BF16) streaming wire packer.
// Grid: (ceil(total_blocks / 4), 1, 1), TG: (128, 1, 1)
[[kernel]] void mg_act_wire_pack(
    const device uchar* x_in     [[buffer(0)]],
    device uchar* pkt_out        [[buffer(1)]],
    constant MgActWireDesc& cfg  [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]) {
  uint blk = tgid * 4u + sg;
  if (blk >= cfg.total_blocks) return;

  bool is_f32 = (cfg.flags & MG_WIRE_FLAG_FP32_IO) != 0u;
  bool use_had = (cfg.flags & MG_WIRE_FLAG_NO_RAD_HAD) == 0u;
  ulong base = ulong(blk) * 64ul;
  float a = mg_wire_load_elem(x_in, base + lane * 2u, is_f32);
  float b = mg_wire_load_elem(x_in, base + lane * 2u + 1u, is_f32);
  uint bpb = mg_wire_bpb_dev(cfg.codec_id);
  mg_wire_pack_blk64(a, b, cfg.codec_id, use_had, lane, pkt_out + ulong(blk) * bpb);
}

// FP32-native (or BF16) streaming wire unpacker + N-way linear Hadamard-domain sum.
// Grid: (ceil(total_blocks / 4), 1, 1), TG: (128, 1, 1)
[[kernel]] void mg_act_wire_unpack_sum(
    const device uchar* pkt_in   [[buffer(0)]], // n_packets packed buffers spaced by pkt_stride_bytes
    device uchar* y_out          [[buffer(1)]],
    constant MgActWireDesc& cfg  [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]) {
  uint blk = tgid * 4u + sg;
  if (blk >= cfg.total_blocks) return;

  bool is_f32 = (cfg.flags & MG_WIRE_FLAG_FP32_IO) != 0u;
  bool use_had = (cfg.flags & MG_WIRE_FLAG_NO_RAD_HAD) == 0u;
  bool accum = (cfg.flags & MG_WIRE_FLAG_ACCUM_OUT) != 0u;
  bool with_top2 = (cfg.codec_id == MG_CODEC_SEL2_HAD_INT4 || cfg.codec_id == MG_CODEC_SEL2_HAD_INT6);
  uint bpb = mg_wire_bpb_dev(cfg.codec_id);
  uint n_pkts = max(cfg.n_packets, 1u);

  float a = 0.0f, b = 0.0f;
  for (uint p = 0u; p < n_pkts; ++p) {
    const device uchar* pp = pkt_in + ulong(p) * cfg.pkt_stride_bytes + ulong(blk) * bpb;
    float pa, pb;
    mg_wire_decode_had_domain_blk64(pp, cfg.codec_id, lane, pa, pb);
    a += pa;
    b += pb;
  }

  uint ia = lane * 2u;
  uint ib = lane * 2u + 1u;
  if (use_had) {
    mg_fwht64_simd_pair(a, b, lane);
    a *= mg_rad_sign(ia);
    b *= mg_rad_sign(ib);
  }

  if (with_top2) {
    uint meta_off = (cfg.codec_id == MG_CODEC_SEL2_HAD_INT6) ? 52u : 36u;
    for (uint p = 0u; p < n_pkts; ++p) {
      const device uchar* pp = pkt_in + ulong(p) * cfg.pkt_stride_bytes + ulong(blk) * bpb;
      mg_add_top2_meta(pp + meta_off, ia, ib, a, b);
    }
  }

  ulong base = ulong(blk) * 64ul;
  mg_wire_store_elem(y_out, base + ia, a, is_f32, accum);
  mg_wire_store_elem(y_out, base + ib, b, is_f32, accum);
}

// Fused FP32RouterSubspaceCodec Packer:
//   1) c = x @ Q_r -> INT12 (int16_t [-2047, 2047]) + FP32 c_sc
//   2) perp = x - c @ Q_r^T -> FP16 perp_norm + FWHT-64 wire pack (HAD_INT4/6/8)
// Grid: (N, 1, 1), TG: (256, 1, 1). Supports E <= 512, arbitrary D % 64 == 0.
[[kernel]] void mg_router_subspace_pack(
    const device uchar* x_in            [[buffer(0)]], // [N, D] FP32 or BF16
    const device float* q_r             [[buffer(1)]], // [D, E] orthonormal columns
    device short* c_q_out               [[buffer(2)]], // [N, E] INT12 in int16_t
    device float* c_sc_out              [[buffer(3)]], // [N]
    device half* perp_norm_out          [[buffer(4)]], // [N]
    device uchar* perp_pkt_out          [[buffer(5)]], // [N, (D/64)*bpb]
    constant MgRouterSubspaceDesc& cfg  [[buffer(6)]],
    uint n                              [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]) {
  if (n >= cfg.N) return;

  bool is_f32 = (cfg.flags & MG_WIRE_FLAG_FP32_IO) != 0u;
  uint D = cfg.D;
  uint E = cfg.E;
  uint n_blks = D >> 6u;
  uint pcodec = cfg.perp_codec_id;
  if (pcodec == MG_CODEC_ROUTER_SUBSPACE_4B) pcodec = MG_CODEC_HAD_INT4;
  if (pcodec == MG_CODEC_ROUTER_SUBSPACE_6B) pcodec = MG_CODEC_HAD_INT6;
  uint bpb = mg_wire_bpb_dev(pcodec);
  ulong row_base = ulong(n) * D;

  threadgroup float sm_c[512];
  threadgroup float sm_x[256];
  threadgroup float sm_red[16];

  for (uint e = tid; e < E; e += 256u) sm_c[e] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Coalesced c[e] = sum_d x[n, d] * Q_r[d, e]
  for (uint d0 = 0u; d0 < D; d0 += 256u) {
    uint cnt = min(256u, D - d0);
    if (tid < cnt) sm_x[tid] = mg_wire_load_elem(x_in, row_base + d0 + tid, is_f32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < E; e += 256u) {
      float acc = sm_c[e];
      for (uint k = 0u; k < cnt; ++k) {
        acc += sm_x[k] * q_r[ulong(d0 + k) * E + e];
      }
      sm_c[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Quantize c to exact INT12 [-2047, 2047]
  float camax_loc = 0.0f;
  for (uint e = tid; e < E; e += 256u) camax_loc = max(camax_loc, fabs(sm_c[e]));
  float camax = mg_tg_max_f32(camax_loc, lane, sg, 8u, sm_red);
  float c_sc = max(camax / 2047.0f, 1e-12f);
  float inv_csc = 1.0f / c_sc;
  for (uint e = tid; e < E; e += 256u) {
    c_q_out[ulong(n) * E + e] = short(clamp(int(rint(sm_c[e] * inv_csc)), -2047, 2047));
  }
  if (tid == 0u) c_sc_out[n] = c_sc;

  // Compute orthogonal complement perp = x - c @ Q_r^T, norm, and FWHT-64 wire pack
  float pnorm_sq = 0.0f;
  device uchar* pkt_row = perp_pkt_out + ulong(n) * cfg.pkt_row_bytes;
  for (uint blk = sg; blk < n_blks; blk += 8u) {
    uint d_a = blk * 64u + lane * 2u;
    uint d_b = d_a + 1u;
    float pa = mg_wire_load_elem(x_in, row_base + d_a, is_f32);
    float pb = mg_wire_load_elem(x_in, row_base + d_b, is_f32);
    const device float* qa = q_r + ulong(d_a) * E;
    const device float* qb = q_r + ulong(d_b) * E;
    float proj_a = 0.0f, proj_b = 0.0f;
    for (uint e = 0u; e < E; ++e) {
      float ce = sm_c[e];
      proj_a += ce * qa[e];
      proj_b += ce * qb[e];
    }
    pa -= proj_a;
    pb -= proj_b;
    pnorm_sq += pa * pa + pb * pb;
    mg_wire_pack_blk64(pa, pb, pcodec, true, lane, pkt_row + ulong(blk) * bpb);
  }
  float tot_norm_sq = mg_tg_sum_f32(pnorm_sq, lane, sg, 8u, sm_red);
  if (tid == 0u) perp_norm_out[n] = half(sqrt(tot_norm_sq));
}

// Fused FP32RouterSubspaceCodec Unpacker & N-way Reducer:
//   Decodes perp_hat, re-orthogonalizes against Q_r, restores exact L2 norm, adds c_hat @ Q_r^T!
// Grid: (N, 1, 1), TG: (256, 1, 1). Supports E <= 512, fast TG-SRAM path for D <= 4096 + streaming fallback.
[[kernel]] void mg_router_subspace_unpack_sum(
    const device short* c_q_in          [[buffer(0)]], // [n_packets, N, E]
    const device float* c_sc_in         [[buffer(1)]], // [n_packets, N]
    const device half* perp_norm_in     [[buffer(2)]], // [n_packets, N]
    const device uchar* perp_pkt_in     [[buffer(3)]], // [n_packets, N, pkt_row_bytes]
    const device float* q_r             [[buffer(4)]], // [D, E]
    device uchar* y_out                 [[buffer(5)]], // [N, D] FP32 or BF16
    constant MgRouterSubspaceDesc& cfg  [[buffer(6)]],
    uint n                              [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]) {
  if (n >= cfg.N) return;

  bool is_f32 = (cfg.flags & MG_WIRE_FLAG_FP32_IO) != 0u;
  bool accum_out = (cfg.flags & MG_WIRE_FLAG_ACCUM_OUT) != 0u;
  uint D = cfg.D;
  uint E = cfg.E;
  uint n_blks = D >> 6u;
  uint pcodec = cfg.perp_codec_id;
  if (pcodec == MG_CODEC_ROUTER_SUBSPACE_4B) pcodec = MG_CODEC_HAD_INT4;
  if (pcodec == MG_CODEC_ROUTER_SUBSPACE_6B) pcodec = MG_CODEC_HAD_INT6;
  uint bpb = mg_wire_bpb_dev(pcodec);
  uint n_pkts = max(cfg.n_packets, 1u);
  ulong row_base = ulong(n) * D;

  threadgroup float sm_perp[4096];
  threadgroup float sm_c[512];
  threadgroup float sm_err[512];
  threadgroup float sm_red[16];

  if (D <= 4096u) {
    for (uint d = tid; d < D; d += 256u) {
      sm_perp[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = 0u; p < n_pkts; ++p) {
      ulong pn = ulong(p) * cfg.N + n;
      float csc = c_sc_in[pn];
      float target_norm = float(perp_norm_in[pn]);
      for (uint e = tid; e < E; e += 256u) {
        sm_c[e] = float(c_q_in[pn * E + e]) * csc;
        sm_err[e] = 0.0f;
      }
      const device uchar* pkt_row = perp_pkt_in + pn * cfg.pkt_row_bytes;

      // Decode perp_hat into sm_perp (reuse sm_perp per packet; accumulate final output to y_out)
      // Wait: to avoid clobbering accumulated output across n_pkts, write directly to y_out on last pass!
      for (uint blk = sg; blk < n_blks; blk += 8u) {
        float a, b;
        mg_wire_decode_had_domain_blk64(pkt_row + ulong(blk) * bpb, pcodec, lane, a, b);
        mg_fwht64_simd_pair(a, b, lane);
        uint ia = lane * 2u;
        uint ib = lane * 2u + 1u;
        a *= mg_rad_sign(ia);
        b *= mg_rad_sign(ib);
        if (pcodec == MG_CODEC_SEL2_HAD_INT4 || pcodec == MG_CODEC_SEL2_HAD_INT6) {
          uint moff = (pcodec == MG_CODEC_SEL2_HAD_INT6) ? 52u : 36u;
          mg_add_top2_meta(pkt_row + ulong(blk) * bpb + moff, ia, ib, a, b);
        }
        sm_perp[blk * 64u + ia] = a;
        sm_perp[blk * 64u + ib] = b;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Compute err = perp_hat @ Q_r (coalesced across e)
      for (uint e = tid; e < E; e += 256u) {
        float acc = 0.0f;
        for (uint d = 0u; d < D; ++d) {
          acc += sm_perp[d] * q_r[ulong(d) * E + e];
        }
        sm_err[e] = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Re-orthogonalize in-place & measure cur_norm
      float cur_sq = 0.0f;
      for (uint d = tid; d < D; d += 256u) {
        const device float* qd = q_r + ulong(d) * E;
        float err_proj = 0.0f;
        for (uint e = 0u; e < E; ++e) err_proj += sm_err[e] * qd[e];
        float v = sm_perp[d] - err_proj;
        sm_perp[d] = v;
        cur_sq += v * v;
      }
      float cur_norm = max(sqrt(mg_tg_sum_f32(cur_sq, lane, sg, 8u, sm_red)), 1e-12f);
      float nscale = target_norm / cur_norm;

      // Reconstruct c_hat @ Q_r^T + perp_hat * nscale and store/accum
      bool do_acc = accum_out || (p > 0u);
      for (uint d = tid; d < D; d += 256u) {
        const device float* qd = q_r + ulong(d) * E;
        float c_proj = 0.0f;
        for (uint e = 0u; e < E; ++e) c_proj += sm_c[e] * qd[e];
        float val = c_proj + sm_perp[d] * nscale;
        mg_wire_store_elem(y_out, row_base + d, val, is_f32, do_acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    // Streaming fallback for D > 4096 using sm_perp[0..511] as 512-float tile
    for (uint p = 0u; p < n_pkts; ++p) {
      ulong pn = ulong(p) * cfg.N + n;
      float csc = c_sc_in[pn];
      float target_norm = float(perp_norm_in[pn]);
      for (uint e = tid; e < E; e += 256u) {
        sm_c[e] = float(c_q_in[pn * E + e]) * csc;
        sm_err[e] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const device uchar* pkt_row = perp_pkt_in + pn * cfg.pkt_row_bytes;

      // Pass 1: err = perp_hat @ Q_r in 512-elem tiles
      for (uint b0 = 0u; b0 < n_blks; b0 += 8u) {
        uint bcnt = min(8u, n_blks - b0);
        if (sg < bcnt) {
          uint blk = b0 + sg;
          float a, b;
          mg_wire_decode_had_domain_blk64(pkt_row + ulong(blk) * bpb, pcodec, lane, a, b);
          mg_fwht64_simd_pair(a, b, lane);
          uint ia = lane * 2u;
          uint ib = lane * 2u + 1u;
          a *= mg_rad_sign(ia);
          b *= mg_rad_sign(ib);
          if (pcodec == MG_CODEC_SEL2_HAD_INT4 || pcodec == MG_CODEC_SEL2_HAD_INT6) {
            uint moff = (pcodec == MG_CODEC_SEL2_HAD_INT6) ? 52u : 36u;
            mg_add_top2_meta(pkt_row + ulong(blk) * bpb + moff, ia, ib, a, b);
          }
          sm_perp[sg * 64u + ia] = a;
          sm_perp[sg * 64u + ib] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dcnt = bcnt * 64u;
        uint dbase = b0 * 64u;
        for (uint e = tid; e < E; e += 256u) {
          float acc = sm_err[e];
          for (uint k = 0u; k < dcnt; ++k) {
            acc += sm_perp[k] * q_r[ulong(dbase + k) * E + e];
          }
          sm_err[e] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Pass 2: cur_norm after re-orthogonalization
      float cur_sq = 0.0f;
      for (uint blk = sg; blk < n_blks; blk += 8u) {
        float a, b;
        mg_wire_decode_had_domain_blk64(pkt_row + ulong(blk) * bpb, pcodec, lane, a, b);
        mg_fwht64_simd_pair(a, b, lane);
        uint ia = lane * 2u;
        uint ib = lane * 2u + 1u;
        a *= mg_rad_sign(ia);
        b *= mg_rad_sign(ib);
        if (pcodec == MG_CODEC_SEL2_HAD_INT4 || pcodec == MG_CODEC_SEL2_HAD_INT6) {
          uint moff = (pcodec == MG_CODEC_SEL2_HAD_INT6) ? 52u : 36u;
          mg_add_top2_meta(pkt_row + ulong(blk) * bpb + moff, ia, ib, a, b);
        }
        uint da = blk * 64u + ia;
        uint db = blk * 64u + ib;
        const device float* qa = q_r + ulong(da) * E;
        const device float* qb = q_r + ulong(db) * E;
        float ea = 0.0f, eb = 0.0f;
        for (uint e = 0u; e < E; ++e) {
          float ee = sm_err[e];
          ea += ee * qa[e];
          eb += ee * qb[e];
        }
        a -= ea;
        b -= eb;
        cur_sq += a * a + b * b;
      }
      float cur_norm = max(sqrt(mg_tg_sum_f32(cur_sq, lane, sg, 8u, sm_red)), 1e-12f);
      float nscale = target_norm / cur_norm;

      // Pass 3: reconstruct & write
      bool do_acc = accum_out || (p > 0u);
      for (uint blk = sg; blk < n_blks; blk += 8u) {
        float a, b;
        mg_wire_decode_had_domain_blk64(pkt_row + ulong(blk) * bpb, pcodec, lane, a, b);
        mg_fwht64_simd_pair(a, b, lane);
        uint ia = lane * 2u;
        uint ib = lane * 2u + 1u;
        a *= mg_rad_sign(ia);
        b *= mg_rad_sign(ib);
        if (pcodec == MG_CODEC_SEL2_HAD_INT4 || pcodec == MG_CODEC_SEL2_HAD_INT6) {
          uint moff = (pcodec == MG_CODEC_SEL2_HAD_INT6) ? 52u : 36u;
          mg_add_top2_meta(pkt_row + ulong(blk) * bpb + moff, ia, ib, a, b);
        }
        uint da = blk * 64u + ia;
        uint db = blk * 64u + ib;
        const device float* qa = q_r + ulong(da) * E;
        const device float* qb = q_r + ulong(db) * E;
        float ea = 0.0f, eb = 0.0f, ca = 0.0f, cb = 0.0f;
        for (uint e = 0u; e < E; ++e) {
          float ee = sm_err[e];
          float ce = sm_c[e];
          ea += ee * qa[e];
          eb += ee * qb[e];
          ca += ce * qa[e];
          cb += ce * qb[e];
        }
        float va = ca + (a - ea) * nscale;
        float vb = cb + (b - eb) * nscale;
        mg_wire_store_elem(y_out, row_base + da, va, is_f32, do_acc);
        mg_wire_store_elem(y_out, row_base + db, vb, is_f32, do_acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
)MSL";

  // =========================================================================
  // PART 4: In-GPU Philox Stochastic Sampling & DFly2/Saguaro Speculative Verify
  // =========================================================================
  s += R"MSL(
inline float mg_load_logit(const device uchar* buf, ulong idx, bool is_f32) {
  if (is_f32) return reinterpret_cast<const device float*>(buf)[idx];
  return float(reinterpret_cast<const device bfloat*>(buf)[idx]);
}

// In-GPU Philox4x32-10 Stochastic Sampler (greedy when temp <= 0, exact top-k / top-p).
// Grid: (B, 1, 1), TG: (256, 1, 1)
[[kernel]] void mg_stochastic_sample(
    const device uchar* logits     [[buffer(0)]], // [B, V] BF16 or FP32
    device int* out_tok            [[buffer(1)]], // [B]
    device float* out_prob         [[buffer(2)]], // [B] (written when WRITE_PROB)
    device uint* rng_counter_io    [[buffer(3)]], // [1] (optional counter bump)
    constant MgSampleDesc& cfg     [[buffer(4)]],
    uint b                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]) {
  if (b >= cfg.B) return;

  bool is_f32 = (cfg.flags & MG_SAMPLE_FLAG_FP32_LOGITS) != 0u;
  bool write_prob = (cfg.flags & MG_SAMPLE_FLAG_WRITE_PROB) != 0u;
  bool bump_ctr = (cfg.flags & MG_SAMPLE_FLAG_BUMP_COUNTER) != 0u;
  uint V = cfg.V;
  ulong row_base = ulong(b) * V;

  threadgroup float sm_val[16];
  threadgroup uint sm_idx[16];
  threadgroup float sm_prefix[16];

  // Greedy path (temp <= 0 or top_k == 1)
  if (cfg.temperature <= 0.0f || cfg.top_k == 1u) {
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint v = tid; v < V; v += 256u) {
      float lv = mg_load_logit(logits, row_base + v, is_f32);
      if (lv > best_v || (lv == best_v && v < best_i)) {
        best_v = lv;
        best_i = v;
      }
    }
    mg_simd_argmax_pair(best_v, best_i);
    if (lane == 0u) {
      sm_val[sg] = best_v;
      sm_idx[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float fv = (lane < 8u) ? sm_val[lane] : -INFINITY;
      uint fi = (lane < 8u) ? sm_idx[lane] : 0xFFFFFFFFu;
      mg_simd_argmax_pair(fv, fi);
      if (lane == 0u) {
        out_tok[b] = int(fi);
        if (write_prob) out_prob[b] = 1.0f;
        if (bump_ctr && b == 0u) rng_counter_io[0] = rng_counter_io[0] + 1u;
      }
    }
    return;
  }

  float inv_temp = 1.0f / cfg.temperature;
  float lmax_loc = -INFINITY;
  float lmin_loc = INFINITY;
  uint argmax_loc = 0u;
  for (uint v = tid; v < V; v += 256u) {
    float lv = mg_load_logit(logits, row_base + v, is_f32);
    if (lv > lmax_loc || (lv == lmax_loc && v < argmax_loc)) {
      lmax_loc = lv;
      argmax_loc = v;
    }
    lmin_loc = min(lmin_loc, lv);
  }
  float lmax = mg_tg_max_f32(lmax_loc, lane, sg, 8u, sm_val);
  float lmin = mg_tg_min_f32(lmin_loc, lane, sg, 8u, sm_val);

  // Step 1: exact top-k threshold via 24-iter binary search on [lmin, lmax]
  float tau_k = -INFINITY;
  uint tie_budget = V;
  bool use_topk = (cfg.top_k > 0u && cfg.top_k < V);
  if (use_topk) {
    float lo = lmin;
    float hi = lmax;
    for (uint iter = 0u; iter < 24u; ++iter) {
      float mid = 0.5f * (lo + hi);
      uint cnt_ge = 0u;
      for (uint v = tid; v < V; v += 256u) {
        float lv = mg_load_logit(logits, row_base + v, is_f32);
        cnt_ge += (lv >= mid) ? 1u : 0u;
      }
      uint tot_ge = mg_tg_sum_u32(cnt_ge, lane, sg, 8u, sm_idx);
      if (tot_ge >= cfg.top_k) lo = mid;
      else hi = mid;
    }
    tau_k = lo;
    uint cnt_gt = 0u;
    for (uint v = tid; v < V; v += 256u) {
      float lv = mg_load_logit(logits, row_base + v, is_f32);
      cnt_gt += (lv > tau_k) ? 1u : 0u;
    }
    uint tot_gt = mg_tg_sum_u32(cnt_gt, lane, sg, 8u, sm_idx);
    tie_budget = (cfg.top_k > tot_gt) ? (cfg.top_k - tot_gt) : 0u;
  }

  // Step 2: compute exact Z over top-k filtered tokens (respecting tie_budget)
  float z_loc = 0.0f;
  for (uint v = tid; v < V; v += 256u) {
    float lv = mg_load_logit(logits, row_base + v, is_f32);
    if (!use_topk || lv > tau_k) {
      z_loc += exp((lv - lmax) * inv_temp);
    }
  }
  float ev_tie = use_topk ? exp((tau_k - lmax) * inv_temp) : 0.0f;
  float Z_init = mg_tg_sum_f32(z_loc, lane, sg, 8u, sm_val) + (use_topk ? (float(tie_budget) * ev_tie) : 0.0f);
  Z_init = max(Z_init, 1e-30f);
  float Z = Z_init;

  // Step 3: exact top-p threshold in unnormalized exp space (ev >= p_thresh_ev)
  float p_thresh_ev = 0.0f;
  bool use_topp = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
  if (use_topp) {
    float lo = 0.0f;
    float hi = 1.0f / Z_init;
    for (uint iter = 0u; iter < 24u; ++iter) {
      float mid = 0.5f * (lo + hi);
      float mid_ev = mid * Z_init;
      float mass_loc = 0.0f;
      for (uint v = tid; v < V; v += 256u) {
        float lv = mg_load_logit(logits, row_base + v, is_f32);
        if (!use_topk || lv > tau_k) {
          float ev = exp((lv - lmax) * inv_temp);
          if (ev >= mid_ev) mass_loc += ev;
        }
      }
      float mass_ev = mg_tg_sum_f32(mass_loc, lane, sg, 8u, sm_val);
      if (use_topk && tie_budget > 0u && ev_tie >= mid_ev) {
        mass_ev += float(tie_budget) * ev_tie;
      }
      if ((mass_ev / Z_init) >= cfg.top_p) lo = mid;
      else hi = mid;
    }
    p_thresh_ev = lo * Z_init;
    float zp_loc = 0.0f;
    for (uint v = tid; v < V; v += 256u) {
      float lv = mg_load_logit(logits, row_base + v, is_f32);
      if (!use_topk || lv > tau_k) {
        float ev = exp((lv - lmax) * inv_temp);
        if (ev >= p_thresh_ev) zp_loc += ev;
      }
    }
    float Zp = mg_tg_sum_f32(zp_loc, lane, sg, 8u, sm_val);
    if (use_topk && tie_budget > 0u && ev_tie >= p_thresh_ev) {
      Zp += float(tie_budget) * ev_tie;
    }
    if (Zp > 0.0f) Z = Zp;
  }

  // Step 4: draw Philox4x32 u in (0, 1) and TG prefix-sum scan for first token >= u * Z
  uint ctr = bump_ctr ? rng_counter_io[0] : cfg.step_counter;
  float target_mass = mg_philox_u01(cfg.seed_lo, cfg.seed_hi, ctr, b) * Z;

  threadgroup uint sm_found_tok;
  threadgroup float sm_found_prob;
  if (tid == 0u) {
    sm_found_tok = 0xFFFFFFFFu;
    sm_found_prob = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float running = 0.0f;
  uint running_ties = 0u;
  for (uint base = 0u; base < V; base += 256u) {
    if (sm_found_tok != 0xFFFFFFFFu) break;
    uint v = base + tid;
    float w = 0.0f;
    uint is_tie = 0u;
    if (v < V) {
      float lv = mg_load_logit(logits, row_base + v, is_f32);
      if (!use_topk || lv > tau_k) {
        float ev = exp((lv - lmax) * inv_temp);
        if (!use_topp || ev >= p_thresh_ev) w = ev;
      } else if (lv == tau_k && tie_budget > 0u) {
        is_tie = 1u;
      }
    }
    if (use_topk && tie_budget > 0u) {
      uint tie_pre = simd_prefix_inclusive_sum(is_tie);
      if (lane == 31u) sm_idx[sg] = tie_pre;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint sg_tie_off = 0u;
      for (uint s = 0u; s < sg; ++s) sg_tie_off += sm_idx[s];
      uint tot_tie_chunk = 0u;
      for (uint s = 0u; s < 8u; ++s) tot_tie_chunk += sm_idx[s];
      uint my_tie_ord = running_ties + sg_tie_off + tie_pre;
      if (is_tie != 0u && my_tie_ord <= tie_budget && v < V) {
        if (!use_topp || ev_tie >= p_thresh_ev) w = ev_tie;
      }
      running_ties += tot_tie_chunk;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float sg_pre = simd_prefix_inclusive_sum(w);
    if (lane == 31u) sm_prefix[sg] = sg_pre;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sg_off = 0.0f;
    for (uint s = 0u; s < sg; ++s) sg_off += sm_prefix[s];
    float chunk_tot = 0.0f;
    for (uint s = 0u; s < 8u; ++s) chunk_tot += sm_prefix[s];

    float my_hi = running + sg_off + sg_pre;
    float my_lo = my_hi - w;
    if (w > 0.0f && my_lo <= target_mass && target_mass <= my_hi) {
      sm_found_tok = v;
      sm_found_prob = w / Z;
    }
    running += chunk_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fallback to argmax if rounding left target_mass just above running
  if (sm_found_tok == 0xFFFFFFFFu) {
    float fv = lmax_loc;
    uint fi = argmax_loc;
    mg_simd_argmax_pair(fv, fi);
    if (lane == 0u) {
      sm_val[sg] = fv;
      sm_idx[sg] = fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float bv = (lane < 8u) ? sm_val[lane] : -INFINITY;
      uint bi = (lane < 8u) ? sm_idx[lane] : 0u;
      mg_simd_argmax_pair(bv, bi);
      if (lane == 0u) {
        sm_found_tok = bi;
        sm_found_prob = 1.0f / Z;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    out_tok[b] = int(sm_found_tok);
    if (write_prob) out_prob[b] = sm_found_prob;
    if (bump_ctr && b == 0u) rng_counter_io[0] = rng_counter_io[0] + 1u;
  }
}

// In-GPU DFly2 / Saguaro Block & Tree Speculative Verification + Rollback Commit.
// Supports greedy verification (mode 0) and exact Leviathan stochastic rejection
// sampling + residual bonus distribution norm(max(0, p_target - q_draft)) (mode 1),
// plus optional tree parent traversal (MG_SPEC_FLAG_TREE).
// Grid: (1, 1, 1), TG: (256, 1, 1)
[[kernel]] void mg_spec_block_verify(
    const device int* targ_tok         [[buffer(0)]],  // [K + 1] greedy target tokens (used if !STOCHASTIC)
    device int* draft_tok              [[buffer(1)]],  // [K + 1] [anchor, d_0..d_{K-1}]
    const device uchar* targ_logits    [[buffer(2)]],  // [K + 1, V] BF16 or FP32 (used if STOCHASTIC)
    const device float* draft_probs    [[buffer(3)]],  // [K] scalar q(d_i) OR [K, V] full dist if FULL_DRAFT_PROB
    const device int* tree_parent      [[buffer(4)]],  // [K + 1] parent slot index (-1 for root 0) if TREE
    const device bfloat* targ_xn       [[buffer(5)]],  // [K + 1, D] target hidden states
    device int* pos_buf                [[buffer(6)]],  // [1] KV position (updated to p0 + n_acc + 1)
    device int* anchor_pos_buf         [[buffer(7)]],  // [1] anchor pos (updated to p0 + n_acc)
    device int* out_anchor_tok         [[buffer(8)]],  // [1] next anchor token t_star
    device bfloat* out_hidden          [[buffer(9)]],  // [D] selected hidden state at accepted slot
    device int* stats_out              [[buffer(10)]], // [steps, stats_stride]: [n_acc, t_star, acc_toks...]
    device int* out_accepted_slots     [[buffer(11)]], // [K + 1] accepted slot indices (for tree KV rollback)
    constant MgSpecVerifyDesc& cfg     [[buffer(12)]],
    device int* out_sconv_ctrl         [[buffer(13)]], // [3] last-3 accepted slot indices (or -1/-2 for pre_state)
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]) {
  uint K = cfg.K;
  uint V = cfg.V;
  uint D = cfg.D;
  bool is_stoch = (cfg.flags & MG_SPEC_FLAG_STOCHASTIC) != 0u;
  bool is_tree = (cfg.flags & MG_SPEC_FLAG_TREE) != 0u;
  bool full_draft = (cfg.flags & MG_SPEC_FLAG_FULL_DRAFT_PROB) != 0u;
  bool is_f32 = (cfg.flags & MG_SPEC_FLAG_FP32_LOGITS) != 0u;
  bool unit_draft = (cfg.flags & MG_SPEC_FLAG_UNIT_DRAFT_PROB) != 0u;

  threadgroup uint sm_n_acc;
  threadgroup uint sm_last_slot;
  threadgroup int sm_t_star;
  threadgroup int sm_acc_toks[64];
  threadgroup int sm_acc_slots[64];
  threadgroup float sm_red[16];
  threadgroup float sm_prefix[16];
  threadgroup uint sm_found_tok;

  if (!is_stoch) {
    // Fast lossless greedy block / tree verification
    if (tid == 0u) {
      uint n_acc = 0u;
      uint cur_slot = 0u;
      sm_acc_slots[0] = 0;
      if (!is_tree) {
        while (n_acc < K && targ_tok[n_acc] == draft_tok[n_acc + 1u]) {
          if (n_acc < 64u) sm_acc_toks[n_acc] = draft_tok[n_acc + 1u];
          n_acc++;
          cur_slot = n_acc;
          if (n_acc < 64u) sm_acc_slots[n_acc] = int(cur_slot);
        }
      } else {
        while (n_acc < K) {
          int want = targ_tok[cur_slot];
          uint matched = 0xFFFFFFFFu;
          for (uint child = cur_slot + 1u; child <= K; ++child) {
            if (tree_parent[child] == int(cur_slot) && draft_tok[child] == want) {
              matched = child;
              break;
            }
          }
          if (matched == 0xFFFFFFFFu) break;
          if (n_acc < 64u) sm_acc_toks[n_acc] = want;
          n_acc++;
          cur_slot = matched;
          if (n_acc < 64u) sm_acc_slots[n_acc] = int(cur_slot);
        }
      }
      sm_n_acc = n_acc;
      sm_last_slot = cur_slot;
      sm_t_star = targ_tok[cur_slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    // Exact probabilistic speculative verification (Leviathan et al. / DFly2 / Saguaro)
    float inv_temp = (cfg.temperature > 0.0f) ? (1.0f / cfg.temperature) : 1.0f;
    if (tid == 0u) {
      sm_n_acc = 0u;
      sm_last_slot = 0u;
      sm_acc_slots[0] = 0;
      sm_t_star = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool rejected = false;
    uint rej_draft_idx = 0u;
    int rej_cand_tok = 0;
    float rej_q_scalar = 0.0f;

    for (uint depth = 0u; depth < K; ++depth) {
      uint cur_slot = sm_last_slot;
      // Compute target softmax normalizer for row cur_slot
      ulong rbase = ulong(cur_slot) * V;
      float lmax_loc = -INFINITY;
      for (uint v = tid; v < V; v += 256u) {
        lmax_loc = max(lmax_loc, mg_load_logit(targ_logits, rbase + v, is_f32));
      }
      float lmax = mg_tg_max_f32(lmax_loc, lane, sg, 8u, sm_red);
      float z_loc = 0.0f;
      for (uint v = tid; v < V; v += 256u) {
        z_loc += exp((mg_load_logit(targ_logits, rbase + v, is_f32) - lmax) * inv_temp);
      }
      float Z = max(mg_tg_sum_f32(z_loc, lane, sg, 8u, sm_red), 1e-30f);

      if (!is_tree) {
        int cand = draft_tok[depth + 1u];
        float p_cand = exp((mg_load_logit(targ_logits, rbase + uint(cand), is_f32) - lmax) * inv_temp) / Z;
        float q_cand = unit_draft ? 1.0f : (full_draft ? draft_probs[ulong(depth) * V + uint(cand)] : draft_probs[depth]);
        float u = mg_philox_u01(cfg.seed_lo, cfg.seed_hi, cfg.step_idx, depth);
        if (u * q_cand <= p_cand) {
          if (tid == 0u) {
            if (depth < 64u) sm_acc_toks[depth] = cand;
            sm_n_acc = depth + 1u;
            sm_last_slot = depth + 1u;
            if (depth + 1u < 64u) sm_acc_slots[depth + 1u] = int(depth + 1u);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
          rejected = true;
          rej_draft_idx = depth;
          rej_cand_tok = cand;
          rej_q_scalar = q_cand;
          break;
        }
      } else {
        // Tree speculative step: test children of cur_slot sequentially
        uint accepted_child = 0xFFFFFFFFu;
        uint first_child = 0xFFFFFFFFu;
        for (uint child = cur_slot + 1u; child <= K; ++child) {
          if (tree_parent[child] != int(cur_slot)) continue;
          if (first_child == 0xFFFFFFFFu) first_child = child;
          int cand = draft_tok[child];
          float p_cand = exp((mg_load_logit(targ_logits, rbase + uint(cand), is_f32) - lmax) * inv_temp) / Z;
          float q_cand = unit_draft ? 1.0f : (full_draft ? draft_probs[ulong(child - 1u) * V + uint(cand)] : draft_probs[child - 1u]);
          float u = mg_philox_u01(cfg.seed_lo, cfg.seed_hi, cfg.step_idx, child);
          if (u * q_cand <= p_cand) {
            accepted_child = child;
            break;
          }
        }
        if (accepted_child != 0xFFFFFFFFu) {
          if (tid == 0u) {
            if (depth < 64u) sm_acc_toks[depth] = draft_tok[accepted_child];
            sm_n_acc = depth + 1u;
            sm_last_slot = accepted_child;
            if (depth + 1u < 64u) sm_acc_slots[depth + 1u] = int(accepted_child);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
          if (first_child != 0xFFFFFFFFu) {
            rejected = true;
            rej_draft_idx = first_child - 1u;
            rej_cand_tok = draft_tok[first_child];
            rej_q_scalar = full_draft ? draft_probs[ulong(rej_draft_idx) * V + uint(rej_cand_tok)] : draft_probs[rej_draft_idx];
          }
          break;
        }
      }
    }

    // Sample bonus token t_star from residual norm(max(0, p - q)) if rejected, else p_target[last_slot]
    uint bonus_slot = sm_last_slot;
    ulong rbase = ulong(bonus_slot) * V;
    float lmax_loc = -INFINITY;
    for (uint v = tid; v < V; v += 256u) {
      lmax_loc = max(lmax_loc, mg_load_logit(targ_logits, rbase + v, is_f32));
    }
    float lmax = mg_tg_max_f32(lmax_loc, lane, sg, 8u, sm_red);
    float z_loc = 0.0f;
    for (uint v = tid; v < V; v += 256u) {
      z_loc += exp((mg_load_logit(targ_logits, rbase + v, is_f32) - lmax) * inv_temp);
    }
    float Z = max(mg_tg_sum_f32(z_loc, lane, sg, 8u, sm_red), 1e-30f);

    float rz_loc = 0.0f;
    for (uint v = tid; v < V; v += 256u) {
      float pv = exp((mg_load_logit(targ_logits, rbase + v, is_f32) - lmax) * inv_temp) / Z;
      float w = pv;
      if (rejected) {
        if (full_draft) {
          w = max(0.0f, pv - draft_probs[ulong(rej_draft_idx) * V + v]);
        } else if (int(v) == rej_cand_tok) {
          w = max(0.0f, pv - rej_q_scalar);
        }
      }
      rz_loc += w;
    }
    float rZ = max(mg_tg_sum_f32(rz_loc, lane, sg, 8u, sm_red), 1e-30f);
    float u_bonus = mg_philox_u01(cfg.seed_lo, cfg.seed_hi, cfg.step_idx, K + 1u) * rZ;

    if (tid == 0u) sm_found_tok = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float running = 0.0f;
    for (uint base = 0u; base < V; base += 256u) {
      if (sm_found_tok != 0xFFFFFFFFu) break;
      uint v = base + tid;
      float w = 0.0f;
      if (v < V) {
        float pv = exp((mg_load_logit(targ_logits, rbase + v, is_f32) - lmax) * inv_temp) / Z;
        w = pv;
        if (rejected) {
          if (full_draft) {
            w = max(0.0f, pv - draft_probs[ulong(rej_draft_idx) * V + v]);
          } else if (int(v) == rej_cand_tok) {
            w = max(0.0f, pv - rej_q_scalar);
          }
        }
      }
      float sg_pre = simd_prefix_inclusive_sum(w);
      if (lane == 31u) sm_prefix[sg] = sg_pre;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float sg_off = 0.0f;
      for (uint s = 0u; s < sg; ++s) sg_off += sm_prefix[s];
      float chunk_tot = 0.0f;
      for (uint s = 0u; s < 8u; ++s) chunk_tot += sm_prefix[s];
      float my_hi = running + sg_off + sg_pre;
      float my_lo = my_hi - w;
      if (w > 0.0f && my_lo <= u_bonus && u_bonus <= my_hi) {
        sm_found_tok = v;
      }
      running += chunk_tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      sm_t_star = (sm_found_tok != 0xFFFFFFFFu) ? int(sm_found_tok) : targ_tok[bonus_slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Copy selected hidden state targ_xn[last_slot, 0..D-1] -> out_hidden[0..D-1]
  uint last_slot = sm_last_slot;
  for (uint d = tid; d < D; d += 256u) {
    out_hidden[d] = targ_xn[ulong(last_slot) * D + d];
  }

  // Commit rollback position, anchor token, round stats, and tree slot map
  if (tid == 0u) {
    uint n_acc = sm_n_acc;
    int t_star = sm_t_star;
    int p0 = pos_buf[0];
    if (cfg.stats_stride > 0u) {
      ulong sb = ulong(cfg.step_idx) * cfg.stats_stride;
      stats_out[sb + 0u] = int(n_acc);
      stats_out[sb + 1u] = t_star;
      for (uint j = 0u; j < K && (j + 2u) < cfg.stats_stride; ++j) {
        stats_out[sb + 2u + j] = (j < n_acc && j < 64u) ? sm_acc_toks[j] : draft_tok[j + 1u];
      }
    }
    if (is_tree) {
      for (uint j = 0u; j <= K; ++j) {
        out_accepted_slots[j] = (j <= n_acc && j < 64u) ? sm_acc_slots[j] : -1;
      }
    }
    if ((cfg.flags & MG_SPEC_FLAG_WRITE_SCONV_CTRL) != 0u) {
      out_sconv_ctrl[0] = (n_acc >= 2u && n_acc < 64u) ? sm_acc_slots[n_acc - 2u] : (int(n_acc) - 2);
      out_sconv_ctrl[1] = (n_acc >= 1u && n_acc < 64u) ? sm_acc_slots[n_acc - 1u] : (int(n_acc) - 1);
      out_sconv_ctrl[2] = (n_acc < 64u) ? sm_acc_slots[n_acc] : int(last_slot);
    }
    pos_buf[0] = p0 + int(n_acc) + 1;
    anchor_pos_buf[0] = p0 + int(n_acc);
    out_anchor_tok[0] = t_star;
    draft_tok[0] = t_star;
  }
}

[[kernel]] void mg_sconv_snapshot(
    const device bfloat* state_in  [[buffer(0)]],
    device bfloat* pre_out         [[buffer(1)]],
    constant MgSconvCommitDesc& d  [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]) {
  const ulong total = ulong(d.n_visits) * ulong(d.C) * 3ul;
  if (ulong(gid) >= total) return;
  pre_out[gid] = state_in[gid];
}

[[kernel]] void mg_sconv_commit(
    const device bfloat* pre_state [[buffer(0)]],
    const device bfloat* x_hist    [[buffer(1)]],
    const device int* ctrl_buf     [[buffer(2)]],
    device bfloat* state_io        [[buffer(3)]],
    constant MgSconvCommitDesc& d  [[buffer(4)]],
    uint gid                       [[thread_position_in_grid]]) {
  const ulong total = ulong(d.n_visits) * ulong(d.C);
  if (ulong(gid) >= total) return;
  const uint v = uint(ulong(gid) / ulong(d.C));
  const uint c = uint(ulong(gid) % ulong(d.C));
  const ulong sbase = (ulong(v) * ulong(d.C) + ulong(c)) * 3ul;
  const ulong xbase = ulong(v) * ulong(d.T) * ulong(d.C) + ulong(c);

  int slots[3];
  if (d.mode == 2u) {
    slots[0] = ctrl_buf[0];
    slots[1] = ctrl_buf[1];
    slots[2] = ctrl_buf[2];
  } else {
    const int acc = (d.mode == 1u) ? ctrl_buf[0] : int(d.accept_scalar);
    if (acc >= int(d.T) - 1) return;
    slots[0] = acc - 2;
    slots[1] = acc - 1;
    slots[2] = acc;
  }
  for (uint k = 0u; k < 3u; ++k) {
    int s = slots[k];
    bfloat val;
    if (s < 0) {
      int pi = clamp(3 + s, 0, 2);
      val = pre_state[sbase + uint(pi)];
    } else {
      uint ti = min(uint(s), d.T - 1u);
      val = x_hist[xbase + ulong(ti) * ulong(d.C)];
    }
    state_io[sbase + k] = val;
  }
}

[[kernel]] void mg_transpose_abc_bac(
    const device uchar* src        [[buffer(0)]],
    device uchar* dst              [[buffer(1)]],
    constant MgTransposeDesc& d    [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]) {
  const ulong total = ulong(d.A) * ulong(d.B) * ulong(d.C);
  if (ulong(gid) >= total) return;
  const uint c = uint(ulong(gid) % ulong(d.C));
  const ulong ab = ulong(gid) / ulong(d.C);
  const uint b = uint(ab % ulong(d.B));
  const uint a = uint(ab / ulong(d.B));
  const ulong soff = ((ulong(a) * ulong(d.B) + ulong(b)) * ulong(d.C) + ulong(c)) * ulong(d.elem_bytes);
  const ulong doff = ((ulong(b) * ulong(d.A) + ulong(a)) * ulong(d.C) + ulong(c)) * ulong(d.elem_bytes);
  for (uint k = 0u; k < d.elem_bytes; ++k) {
    dst[doff + k] = src[soff + k];
  }
}

[[kernel]] void mg_gather_rows(
    const device uchar* src        [[buffer(0)]],
    const device int* idx          [[buffer(1)]],
    device uchar* dst              [[buffer(2)]],
    constant MgGatherRowsDesc& d   [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]]) {
  const ulong row_bytes = ulong(d.D) * ulong(d.elem_bytes);
  const ulong total = ulong(d.M) * ulong(d.D);
  if (ulong(gid) >= total) return;
  const uint m = uint(ulong(gid) / ulong(d.D));
  const uint col = uint(ulong(gid) % ulong(d.D));
  const int r = clamp(idx[m], 0, int(d.N) - 1);
  const ulong soff = ulong(uint(r)) * row_bytes + ulong(col) * ulong(d.elem_bytes);
  const ulong doff = ulong(m) * row_bytes + ulong(col) * ulong(d.elem_bytes);
  for (uint k = 0u; k < d.elem_bytes; ++k) {
    dst[doff + k] = src[soff + k];
  }
}

// GPU-driven reactive speculative tree & linear block planner (zero Python, zero host .item()!).
[[kernel]] void mg_spec_tree_plan(
    const device int* tree_toks         [[buffer(0)]], // [B_lanes, K_max]
    const device int* tree_top8         [[buffer(1)]], // [B_lanes, K_max, 8]
    const device float* tree_probs      [[buffer(2)]], // [B_lanes, K_max, 8]
    device MgSpecCtrlPage* ctrl         [[buffer(3)]], // [1] 256B control page
    constant MgSpecTreePlanDesc& d      [[buffer(4)]],
    uint tid                            [[thread_position_in_grid]]) {
  if (tid != 0u) return;

  ctrl->done = 0;
  ctrl->pos = d.pos;
  ctrl->temperature = d.temperature;
  ctrl->tree_mask_lo = 0u;
  ctrl->tree_mask_hi = 0u;
  for (uint i = 0u; i < 8u; ++i) {
    ctrl->block_toks[i] = 0;
    ctrl->tree_parent[i] = int(i) - 1;
    ctrl->tree_depths[i] = int(i);
    ctrl->draft_probs[i] = 1.0f;
  }

  bool built_tree = false;
  if (d.enable_tree != 0u && d.temperature <= 0.0f && d.k_draft >= 2u && d.b_lanes >= 2u && d.rem >= 2u) {
    float p1_0 = tree_probs[0];
    float p2_0 = tree_probs[1];
    if (p1_0 < d.branch_p1_thresh && p2_0 >= d.branch_p2_min) {
      uint target_len = 0u;
      if ((p1_0 + p2_0) < d.flat_p12_thresh && ((d.bucket_mask >> 8u) & 1u) != 0u && d.k_draft >= 3u) {
        target_len = 8u;
      } else if (((d.bucket_mask >> 5u) & 1u) != 0u) {
        target_len = 5u;
      } else if (((d.bucket_mask >> 8u) & 1u) != 0u) {
        target_len = 8u;
      }
      if (target_len >= 4u) {
        int toks[8];
        int parents[8];
        int depths[8];
        toks[0] = d.anchor_tok;
        parents[0] = -1;
        depths[0] = 0;
        uint n_toks = 1u;

        // Candidate list (max 32 candidates; exact priority selection by max cum_p, min depth)
        float c_prob[32];
        int   c_depth[32];
        int   c_tok[32];
        int   c_parent[32];
        int   c_lane[32];
        int   c_step[32];
        uint  c_used[32];
        uint  n_cand = 0u;

        auto push_c = [&](float cp, int dp, int tk, int ps, int ln, int st) {
          if (tk < 0 || cp <= 1e-4f || n_cand >= 32u) return;
          for (uint j = 0u; j < n_cand; ++j) {
            if (c_parent[j] == ps && c_tok[j] == tk) return;
          }
          c_prob[n_cand] = cp;
          c_depth[n_cand] = dp;
          c_tok[n_cand] = tk;
          c_parent[n_cand] = ps;
          c_lane[n_cand] = ln;
          c_step[n_cand] = st;
          c_used[n_cand] = 0u;
          n_cand++;
        };

        uint seed_r = min(3u, d.b_lanes);
        for (uint r = 0u; r < seed_r; ++r) {
          push_c(tree_probs[r], 1, tree_top8[r], 0, int(r), 0);
        }
        if (tree_probs[3] >= 0.08f) {
          push_c(tree_probs[3], 1, tree_top8[3], 0, -1, 0);
        }

        while (n_toks < target_len) {
          int best = -1;
          for (uint j = 0u; j < n_cand; ++j) {
            if (c_used[j] != 0u) continue;
            if (best < 0 || c_prob[j] > c_prob[best] ||
                (c_prob[j] == c_prob[best] && c_depth[j] < c_depth[best])) {
              best = int(j);
            }
          }
          if (best < 0) break;
          c_used[best] = 1u;
          uint cur_slot = n_toks++;
          toks[cur_slot] = c_tok[best];
          parents[cur_slot] = c_parent[best];
          depths[cur_slot] = c_depth[best];
          float cum_p = c_prob[best];
          int ln = c_lane[best];
          uint nxt_s = uint(c_step[best] + 1);
          if (ln >= 0 && nxt_s < d.k_draft) {
            uint base8 = (uint(ln) * d.k_max + nxt_s) * 8u;
            float p_next0 = tree_probs[base8 + 0u];
            int tok_next0 = tree_toks[uint(ln) * d.k_max + nxt_s];
            push_c(cum_p * p_next0, depths[cur_slot] + 1, tok_next0, int(cur_slot), ln, int(nxt_s));
            float p_next1 = tree_probs[base8 + 1u];
            int tok_next1 = tree_top8[base8 + 1u];
            if (p_next1 >= 0.12f && tok_next1 != tok_next0) {
              push_c(cum_p * p_next1, depths[cur_slot] + 1, tok_next1, int(cur_slot), -1, int(nxt_s));
            }
          }
        }

        bool has_branch = false;
        for (uint i = 0u; i < n_toks; ++i) {
          if (parents[i] != int(i) - 1) has_branch = true;
        }
        if (n_toks == target_len && has_branch) {
          uint mlo = 0u, mhi = 0u;
          for (uint i = 0u; i < n_toks; ++i) {
            ctrl->block_toks[i] = toks[i];
            ctrl->tree_parent[i] = parents[i];
            ctrl->tree_depths[i] = depths[i];
            int cur = int(i);
            while (cur >= 0) {
              uint bit = i * 8u + uint(cur);
              if (bit < 32u) mlo |= (1u << bit);
              else mhi |= (1u << (bit - 32u));
              cur = parents[cur];
            }
          }
          ctrl->step_ver_len = int(n_toks);
          ctrl->k_verify = int(n_toks) - 1;
          ctrl->tree_mask_lo = mlo;
          ctrl->tree_mask_hi = mhi;
          ctrl->flags = (d.use_in_cb ? 1u : 0u) | 2u;
          built_tree = true;
        }
      }
    }
  }

  if (!built_tree) {
    uint kv = 0u;
    if (d.k_verify_lin >= 0) {
      kv = min(uint(d.k_verify_lin), d.k_draft);
    } else {
      // Adaptive-K choose_verify_k directly ON GPU inside draft_blk's SINGLE CB!
      float best_rate = 1.0f / max(d.ema_dec_ms, 0.1f);
      uint best_k = 0u;
      for (uint bi = 0u; bi < d.num_buckets && bi < 4u; ++bi) {
        uint k = d.bucket_vl[bi] - 1u;
        if (k > d.k_draft || k >= d.rem) continue;
        float etok = 1.0f;
        float prod = 1.0f;
        for (uint j = 0u; j < k; ++j) {
          float p = clamp(tree_probs[j * 8u], 0.01f, 0.995f);
          prod *= p;
          etok += prod;
        }
        float rate = etok / max(d.bucket_ver_ms[bi], 0.1f);
        if (rate > best_rate) {
          best_rate = rate;
          best_k = k;
        }
      }
      kv = best_k;
    }
    uint vl = (kv == 0u) ? 1u : (kv + 1u);
    ctrl->step_ver_len = int(vl);
    ctrl->k_verify = int(kv);
    ctrl->block_toks[0] = d.anchor_tok;
    for (uint i = 0u; i < kv; ++i) {
      ctrl->block_toks[i + 1u] = tree_toks[i];
      ctrl->draft_probs[i] = (d.temperature > 0.0f) ? tree_probs[i * 8u] : 1.0f;
    }
    ctrl->flags = (vl > 1u && d.use_in_cb != 0u) ? 1u : 0u;
  }
}

// GPU in-place KV cache compaction when a non-linear tree branch wins (zero host copy!).
[[kernel]] void mg_kv_tree_compact(
    device uchar* kv_pools              [[buffer(0)]], // [num_visits, 2 * side_bytes]
    constant MgKvTreeCompactDesc& d     [[buffer(1)]],
    uint3 gid                           [[thread_position_in_grid]]) {
  // grid = (stride_slot_bytes / 4, n_kv_local * 2, num_visits)
  uint w = gid.x;
  uint w_count = d.stride_slot_bytes >> 2;
  if (w >= w_count) return;
  uint hs = gid.y;
  uint side = hs / d.n_kv_local;
  uint h = hs % d.n_kv_local;
  uint vis = gid.z;
  if (side >= 2u || vis >= d.num_visits) return;

  ulong vbase = ulong(vis) * (ulong(d.side_bytes) * 2ul) + ulong(side) * ulong(d.side_bytes);
  for (uint k = 1u; k < d.n_acc_plus_1; ++k) {
    int s = d.acc_slots[k];
    if (s == int(k) || s < 0) continue;
    uint src_t = d.pos + uint(s);
    uint dst_t = d.pos + k;
    uint sp = src_t / d.page_size, ss = src_t % d.page_size;
    uint dp = dst_t / d.page_size, ds = dst_t % d.page_size;
    ulong soff = vbase + ulong(sp) * ulong(d.page_bytes) + ulong(h * d.page_size + ss) * ulong(d.stride_slot_bytes) + ulong(w) * 4ul;
    ulong doff = vbase + ulong(dp) * ulong(d.page_bytes) + ulong(h * d.page_size + ds) * ulong(d.stride_slot_bytes) + ulong(w) * 4ul;
    *reinterpret_cast<device uint*>(kv_pools + doff) = *reinterpret_cast<const device uint*>(kv_pools + soff);
  }
}

// GPU zero-copy committed tap ring write in native [n_taps, ring_cap, D] BF16 layout!
[[kernel]] void mg_tap_ring_commit(
    const device ushort* ver_taps       [[buffer(0)]], // [n_taps, ver_len, D]
    device ushort* tap_ring             [[buffer(1)]], // [n_taps, ring_cap, D]
    constant MgTapRingCommitDesc& d     [[buffer(2)]],
    uint3 gid                           [[thread_position_in_grid]]) {
  uint col = gid.x;
  uint j = gid.y;
  uint tp = gid.z;
  if (col >= d.hidden_size || j >= d.n_commit || tp >= d.n_taps) return;
  uint s = uint(max(0, d.acc_slots[j]));
  ulong soff = (ulong(tp) * ulong(d.ver_len) + ulong(s)) * ulong(d.hidden_size) + ulong(col);
  ulong doff = (ulong(tp) * ulong(d.ring_cap) + ulong(d.dst_pos + j)) * ulong(d.hidden_size) + ulong(col);
  tap_ring[doff] = ver_taps[soff];
}
)MSL";

  return s;
}

#endif // MESH_KVCODEC_H
