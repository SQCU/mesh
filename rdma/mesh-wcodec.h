#ifndef MESH_WCODEC_H
#define MESH_WCODEC_H

#include <stdint.h>
#include <string>

#include "mesh-fwht-traits.h"

enum mg_storage_codec : uint32_t {
  MG_CODEC_BF16 = 0,
  MG_CODEC_HAD_INT4 = 1,
  MG_CODEC_SEL2_HAD_INT4 = 2,
  MG_CODEC_HAD_INT6 = 3,
  MG_CODEC_HAD_INT8 = 4,
  MG_CODEC_LUT4_16 = 5,
  MG_CODEC_NVFP4 = 6,
  MG_CODEC_MXFP8 = 7,
  MG_CODEC_RVQ_27B = 8,
  MG_CODEC_BS46 = 9,
  MG_CODEC_TURBOQUANT_4B = 10,
  MG_CODEC_INT4_RHT_ZP = 11,
  MG_CODEC_SEL2_HAD_INT6 = 12,
  MG_CODEC_ROUTER_SUBSPACE_4B = 13,
  MG_CODEC_ROUTER_SUBSPACE_6B = 14,
  MG_CODEC_ZERO = 15,
  MG_CODEC_STREAM_LUT_I8 = 16
};

static constexpr uint32_t MG_CODEC_DESC_MAGIC = 0x80000000u;

enum mg_atom_id : uint32_t {
  MG_ATOM_BF16 = 0,
  MG_ATOM_INT4_SYM = 1,
  MG_ATOM_INT6_SYM = 2,
  MG_ATOM_INT8_SYM = 3,
  MG_ATOM_LUT4_16 = 4,
  MG_ATOM_FP4_E2M1 = 5,
  MG_ATOM_FP8_E4M3 = 6,
  MG_ATOM_INT4_ASYM_ZP = 7,
  MG_ATOM_RVQ_27B = 8,
  MG_ATOM_QJL_1B = 9,
  MG_ATOM_FP16 = 10,
  MG_ATOM_FP32 = 11,
  MG_ATOM_ZERO = 12,
  MG_ATOM_STREAM_LUT_I8 = 13
};

enum mg_scale_fmt : uint32_t {
  MG_SCALE_NONE = 0,
  MG_SCALE_BLK64_FP16 = 1,
  MG_SCALE_BLK16_FP8_E4M3 = 2,
  MG_SCALE_BLK32_E8M0 = 3,
  MG_SCALE_BLK64_FP16_ZP = 4,
  MG_SCALE_PER_ROW_FP32 = 5
};

enum mg_basis_kind : uint32_t {
  MG_BASIS_IDENTITY = 0,
  MG_BASIS_FWHT64 = 1,
  MG_BASIS_RHT64 = 2
};

enum mg_sparse_dt : uint32_t {
  MG_SPARSE_BF16 = 0,
  MG_SPARSE_FP16 = 1,
  MG_SPARSE_FP32 = 2,
  MG_SPARSE_INT8 = 3
};

enum mg_lut_kind : uint32_t {
  MG_LUT_NONE = 0,
  MG_LUT_16_F32 = 1,
  MG_LUT_NVFP4_GSCALE = 2,
  MG_LUT_I8_SRAM = 3
};

struct MgCodecDesc {
  uint32_t atom;
  uint32_t scale_fmt;
  uint32_t basis;
  uint32_t walsh_row;
  uint32_t sparse_k;
  uint32_t sparse_dt;
  uint32_t lut_kind;

  uint32_t pso_key(uint32_t variant, uint32_t tsm) const {
    return (atom & 0xFu)
         | ((scale_fmt & 0x7u) << 4u)
         | ((sparse_k & 0x7u) << 7u)
         | ((sparse_dt & 0x3u) << 10u)
         | ((lut_kind & 0x3u) << 12u)
         | ((variant & 0xFu) << 14u)
         | (((tsm == 32u) ? 1u : 0u) << 18u);
  }
};

static inline MgCodecDesc mg_codec_desc_decode(uint32_t raw_codec, uint32_t op_u6) {
  if ((raw_codec & MG_CODEC_DESC_MAGIC) != 0u) {
    return MgCodecDesc{
        raw_codec & 0xFu,
        (raw_codec >> 4u) & 0x7u,
        (raw_codec >> 7u) & 0x7u,
        (raw_codec >> 10u) & 0x3Fu,
        (raw_codec >> 16u) & 0x7u,
        (raw_codec >> 19u) & 0x3u,
        (raw_codec >> 21u) & 0x3u,
    };
  }
  const uint32_t wr = (op_u6 >> 16u) & 0x3Fu;
  switch (raw_codec) {
    case MG_CODEC_BF16:
      return MgCodecDesc{MG_ATOM_BF16, MG_SCALE_NONE, MG_BASIS_IDENTITY, 0u, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_HAD_INT4:
      return MgCodecDesc{MG_ATOM_INT4_SYM, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_SEL2_HAD_INT4:
      return MgCodecDesc{MG_ATOM_INT4_SYM, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 2u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_HAD_INT6:
      return MgCodecDesc{MG_ATOM_INT6_SYM, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_SEL2_HAD_INT6:
      return MgCodecDesc{MG_ATOM_INT6_SYM, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 2u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_HAD_INT8:
      return MgCodecDesc{MG_ATOM_INT8_SYM, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_LUT4_16:
      return MgCodecDesc{MG_ATOM_LUT4_16, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 0u, MG_SPARSE_BF16, MG_LUT_16_F32};
    case MG_CODEC_NVFP4:
      return MgCodecDesc{MG_ATOM_FP4_E2M1, MG_SCALE_BLK16_FP8_E4M3, MG_BASIS_IDENTITY, 0u, 0u, MG_SPARSE_BF16, MG_LUT_NVFP4_GSCALE};
    case MG_CODEC_MXFP8:
      return MgCodecDesc{MG_ATOM_FP8_E4M3, MG_SCALE_BLK32_E8M0, MG_BASIS_IDENTITY, 0u, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_INT4_RHT_ZP:
      return MgCodecDesc{MG_ATOM_INT4_ASYM_ZP, MG_SCALE_BLK64_FP16_ZP, MG_BASIS_RHT64, wr, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_RVQ_27B:
      return MgCodecDesc{MG_ATOM_RVQ_27B, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_ROUTER_SUBSPACE_4B:
      return MgCodecDesc{MG_ATOM_INT4_SYM, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_ROUTER_SUBSPACE_6B:
      return MgCodecDesc{MG_ATOM_INT6_SYM, MG_SCALE_BLK64_FP16, MG_BASIS_FWHT64, wr, 0u, MG_SPARSE_BF16, MG_LUT_NONE};
    case MG_CODEC_ZERO:
      return MgCodecDesc{MG_ATOM_ZERO, MG_SCALE_NONE, MG_BASIS_IDENTITY, 0u, 0u, MG_SPARSE_INT8, MG_LUT_NONE};
    case MG_CODEC_STREAM_LUT_I8:
      return MgCodecDesc{MG_ATOM_STREAM_LUT_I8, MG_SCALE_PER_ROW_FP32, MG_BASIS_FWHT64, wr, 2u, MG_SPARSE_INT8, MG_LUT_I8_SRAM};
    default:
      return MgCodecDesc{MG_ATOM_STREAM_LUT_I8, MG_SCALE_PER_ROW_FP32, MG_BASIS_FWHT64, wr, 2u, MG_SPARSE_INT8, MG_LUT_I8_SRAM};
  }
}

enum mg_exec_codomain : uint32_t {
  MG_EXEC_AUTO = 0,
  MG_EXEC_SIMD_GEMV = 1,
  MG_EXEC_MPP_I8 = 2,
  MG_EXEC_MPP_F16 = 3,
  MG_EXEC_ADC_LUT = 4
};

enum mg_wcodec_pack_flags : uint32_t {
  MG_PACK_SKIP_FWHT = 1u << 0,
  MG_PACK_IN_F32 = 1u << 1,
  MG_PACK_PRESET_ROW_SCALE = 1u << 2,
  MG_PACK_NVFP4_GLOBAL_SCALE = 1u << 3
};

enum mg_block_split_flags : uint32_t {
  MG_BS_IN_F32 = 1u << 0,
  MG_BS_HAS_PERM = 1u << 1,
  MG_BS_BULK_I8 = 1u << 2,
  MG_BS_BULK_F16 = 1u << 3,
  MG_BS_MID_FWHT = 1u << 4,
  MG_BS_MID_I8 = 1u << 5,
  MG_BS_MID_F16 = 1u << 6,
  MG_BS_HP_F32 = 1u << 7,
  MG_BS_BULK_NO_FWHT = 1u << 8,
  MG_BS_BULK_BF16 = 1u << 9,
  MG_BS_MID_BF16 = 1u << 10
};

enum mg_wire_had_flags : uint32_t {
  MG_WIRE_F32_SCALE = 1u << 0,
  MG_WIRE_WRITE_F16 = 1u << 1,
  MG_WIRE_USE_PAGE_TABLE = 1u << 2,
  MG_WIRE_TRAILER_SCALE = 1u << 3
};

enum mg_wcodec_gemm_flags : uint32_t {
  MG_GEMM_NVFP4_GLOBAL_SCALE = 1u << 0,
  MG_GEMM_ROTATE_X = 1u << 1,
  MG_GEMM_WSCALE_PER_ROW = 1u << 2,
  MG_GEMM_NVFP4_DEFAULT_SCALE = 1u << 3,
  MG_GEMM_W_FP32 = 1u << 4
};

enum mg_moe_route_flags : uint32_t {
  MG_MOE_ROUTE_HAS_BIAS = 1u << 0,
  MG_MOE_ROUTE_RENORM_TOPK = 1u << 1,
  MG_MOE_ROUTE_IN_BF16 = 1u << 2
};

enum mg_moe_gemm_flags : uint32_t {
  MG_MOE_NVFP4_GLOBAL_SCALE = 1u << 0,
  MG_MOE_ROTATE_X = 1u << 1,
  MG_MOE_GATHER_X = 1u << 2,
  MG_MOE_FUSED_SWIGLU = 1u << 3,
  MG_MOE_FUSED_GEGLU = 1u << 4,
  MG_MOE_ACCUM_OUT = 1u << 5,
  MG_MOE_NVFP4_DEFAULT_SCALE = 1u << 6
};

struct mg_wcodec_pack_params {
  uint32_t N;
  uint32_t K;
  uint32_t codec;
  uint32_t flags;
  float aux_f0;
  uint32_t _pad[3];
};

struct mg_block_split_params {
  uint32_t M;
  uint32_t K;
  uint32_t K_bulk;
  uint32_t K_mid;
  uint32_t K_hp;
  uint32_t flags;
  uint32_t _pad[2];
};

struct mg_wire_had_params {
  uint32_t M;
  uint32_t K;
  uint32_t wire_codec;
  uint32_t page_bytes;
  uint32_t blks_per_page;
  uint32_t flags;
  uint32_t _pad[2];
};

struct mg_wcodec_gemm_params {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t codec;
  uint32_t accum_out;
  uint32_t x_dtype;
  uint32_t out_dtype;
  uint32_t flags;
  float softcap;
  uint32_t _pad[3];
};

struct mg_moe_route_params {
  uint32_t M;
  uint32_t E;
  uint32_t top_k;
  uint32_t router_mode;
  uint32_t flags;
  uint32_t bm_tile;
  uint32_t n_tiles_0;
  uint32_t n_tiles_1;
  float route_scale;
  uint32_t _pad[3];
};

struct mg_moe_work_tile {
  uint32_t expert_id;
  uint32_t m_start;
  uint32_t m_count;
  uint32_t n_tile_base;
};

struct mg_indirect_dispatch_args {
  uint32_t x;
  uint32_t y;
  uint32_t z;
};

struct mg_moe_gemm_params {
  uint64_t expert_w_data_stride;
  uint64_t expert_w_scale_stride;
  uint64_t expert_w_meta_stride;
  uint32_t N;
  uint32_t K;
  uint32_t codec;
  uint32_t flags;
  uint32_t x_dtype;
  uint32_t out_dtype;
  float gate_softcap;
  float up_softcap;
};

struct mg_moe_scatter_params {
  uint32_t M;
  uint32_t D;
  uint32_t top_k;
  uint32_t accum_out;
  uint32_t in_dtype;
  uint32_t out_dtype;
  uint32_t _pad[2];
};

struct mg_recurrent_carry_params {
  uint32_t M;
  uint32_t D;
  uint32_t flags; /* bit0: has_decay, bit1: zero_carry_in */
  uint32_t _pad;
};

static inline uint32_t mg_wcodec_block64_data_bytes(uint32_t codec) {
  switch (codec) {
    case MG_CODEC_BF16: return 128u;
    case MG_CODEC_HAD_INT4:
    case MG_CODEC_SEL2_HAD_INT4:
    case MG_CODEC_LUT4_16:
    case MG_CODEC_NVFP4:
    case MG_CODEC_TURBOQUANT_4B:
    case MG_CODEC_INT4_RHT_ZP:
    case MG_CODEC_ROUTER_SUBSPACE_4B: return 32u;
    case MG_CODEC_HAD_INT6:
    case MG_CODEC_SEL2_HAD_INT6:
    case MG_CODEC_ROUTER_SUBSPACE_6B: return 48u;
    case MG_CODEC_HAD_INT8:
    case MG_CODEC_MXFP8: return 64u;
    case MG_CODEC_RVQ_27B: return 27u;
    case MG_CODEC_ZERO: return 0u;
    case MG_CODEC_STREAM_LUT_I8: return 16u;
    default: return 16u;
  }
}

static inline uint32_t mg_wcodec_select_exec_codomain(uint32_t codec, uint32_t M) {
  if (M <= 8u) return MG_EXEC_SIMD_GEMV;
  switch (codec) {
    case MG_CODEC_HAD_INT4:
    case MG_CODEC_HAD_INT6:
    case MG_CODEC_HAD_INT8:
    case MG_CODEC_LUT4_16:
    case MG_CODEC_RVQ_27B:
    case MG_CODEC_ROUTER_SUBSPACE_4B:
    case MG_CODEC_ROUTER_SUBSPACE_6B:
    case MG_CODEC_ZERO:
    case MG_CODEC_STREAM_LUT_I8:
      return MG_EXEC_MPP_I8;
    default:
      return MG_EXEC_MPP_F16;
  }
}

static inline std::string mesh_wcodec_metal_source() {
  return std::string(
      "#include <metal_stdlib>\n"
      "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
      "#pragma METAL internals : enable\n"
      "using namespace metal;\n") +
      MESH_FWHT_CORE_MSL_BODY +
      R"MSL(
#define MG_UNROLL _Pragma("clang loop unroll(full)")

constant uint MG_CODEC_BF16 = 0u;
constant uint MG_CODEC_HAD_INT4 = 1u;
constant uint MG_CODEC_SEL2_HAD_INT4 = 2u;
constant uint MG_CODEC_HAD_INT6 = 3u;
constant uint MG_CODEC_HAD_INT8 = 4u;
constant uint MG_CODEC_LUT4_16 = 5u;
constant uint MG_CODEC_NVFP4 = 6u;
constant uint MG_CODEC_MXFP8 = 7u;
constant uint MG_CODEC_RVQ_27B = 8u;
constant uint MG_CODEC_BS46 = 9u;
constant uint MG_CODEC_TURBOQUANT_4B = 10u;
constant uint MG_CODEC_INT4_RHT_ZP = 11u;
constant uint MG_CODEC_SEL2_HAD_INT6 = 12u;
constant uint MG_CODEC_ROUTER_SUBSPACE_4B = 13u;
constant uint MG_CODEC_ROUTER_SUBSPACE_6B = 14u;
constant uint MG_CODEC_ZERO = 15u;
constant uint MG_CODEC_STREAM_LUT_I8 = 16u;

constant uint MG_PACK_SKIP_FWHT = 1u << 0;
constant uint MG_PACK_IN_F32 = 1u << 1;
constant uint MG_PACK_PRESET_ROW_SCALE = 1u << 2;
constant uint MG_PACK_NVFP4_GLOBAL_SCALE = 1u << 3;

constant uint MG_BS_IN_F32 = 1u << 0;
constant uint MG_BS_HAS_PERM = 1u << 1;
constant uint MG_BS_BULK_I8 = 1u << 2;
constant uint MG_BS_BULK_F16 = 1u << 3;
constant uint MG_BS_MID_FWHT = 1u << 4;
constant uint MG_BS_MID_I8 = 1u << 5;
constant uint MG_BS_MID_F16 = 1u << 6;
constant uint MG_BS_HP_F32 = 1u << 7;
constant uint MG_BS_BULK_NO_FWHT = 1u << 8;
constant uint MG_BS_BULK_BF16 = 1u << 9;
constant uint MG_BS_MID_BF16 = 1u << 10;

constant uint MG_WIRE_F32_SCALE = 1u << 0;
constant uint MG_WIRE_WRITE_F16 = 1u << 1;
constant uint MG_WIRE_USE_PAGE_TABLE = 1u << 2;
constant uint MG_WIRE_TRAILER_SCALE = 1u << 3;

constant uint MG_GEMM_NVFP4_GLOBAL_SCALE = 1u << 0;
constant uint MG_GEMM_ROTATE_X = 1u << 1;
constant uint MG_GEMM_WSCALE_PER_ROW = 1u << 2;
constant uint MG_GEMM_NVFP4_DEFAULT_SCALE = 1u << 3;
constant uint MG_GEMM_W_FP32 = 1u << 4;

constant uint MG_MOE_ROUTE_HAS_BIAS = 1u << 0;
constant uint MG_MOE_ROUTE_RENORM_TOPK = 1u << 1;
constant uint MG_MOE_ROUTE_IN_BF16 = 1u << 2;

constant uint MG_MOE_NVFP4_GLOBAL_SCALE = 1u << 0;
constant uint MG_MOE_ROTATE_X = 1u << 1;
constant uint MG_MOE_GATHER_X = 1u << 2;
constant uint MG_MOE_FUSED_SWIGLU = 1u << 3;
constant uint MG_MOE_FUSED_GEGLU = 1u << 4;
constant uint MG_MOE_ACCUM_OUT = 1u << 5;
constant uint MG_MOE_NVFP4_DEFAULT_SCALE = 1u << 6;

struct MgWcodecPackParams {
  uint N;
  uint K;
  uint codec;
  uint flags;
  float aux_f0;
  uint _pad[3];
};

struct MgBlockSplitParams {
  uint M;
  uint K;
  uint K_bulk;
  uint K_mid;
  uint K_hp;
  uint flags;
  uint _pad[2];
};

struct MgWireHadParams {
  uint M;
  uint K;
  uint wire_codec;
  uint page_bytes;
  uint blks_per_page;
  uint flags;
  uint _pad[2];
};

struct MgWcodecGemmParams {
  uint M;
  uint N;
  uint K;
  uint codec;
  uint accum_out;
  uint x_dtype;
  uint out_dtype;
  uint flags;
  float softcap;
  uint _pad[3];
};

struct MgMoeRouteParams {
  uint M;
  uint E;
  uint top_k;
  uint router_mode;
  uint flags;
  uint bm_tile;
  uint n_tiles_0;
  uint n_tiles_1;
  float route_scale;
  uint _pad[3];
};

struct MgMoeWorkTile {
  uint expert_id;
  uint m_start;
  uint m_count;
  uint n_tile_base;
};

struct MgIndirectDispatchArgs {
  uint x;
  uint y;
  uint z;
};

struct MgMoeGemmParams {
  ulong expert_w_data_stride;
  ulong expert_w_scale_stride;
  ulong expert_w_meta_stride;
  uint N;
  uint K;
  uint codec;
  uint flags;
  uint x_dtype;
  uint out_dtype;
  float gate_softcap;
  float up_softcap;
};

struct MgMoeScatterParams {
  uint M;
  uint D;
  uint top_k;
  uint accum_out;
  uint in_dtype;
  uint out_dtype;
  uint _pad[2];
};

// ============================================================================
// 1. Bit-exact Rademacher-FWHT-64 & scalar codec primitives (matching SM120)
// ============================================================================

inline bool mg_is_finite_f32(float v) {
  return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

inline float mg_sanitize_f32(float v) {
  return mg_is_finite_f32(v) ? v : 0.0f;
}

inline float mg_tanh_safe(float x) {
  if (x > 10.0f) return 1.0f;
  if (x < -10.0f) return -1.0f;
  return tanh(x);
}

inline float mg_gelu_approx(float x) {
  float x3 = x * x * x;
  return 0.5f * x * (1.0f + mg_tanh_safe(0.7978845608f * (x + 0.044715f * x3)));
}

inline float mg_silu(float x) {
  return x / (1.0f + exp(-x));
}

inline float mg_rad_sign64(uint idx) {
  return fwht64_rad_sign(idx);
}

inline float mg_rad_sign64_walsh(uint idx, uint walsh_row) {
  return fwht64_rad_sign_walsh(idx, walsh_row);
}

inline void mg_rad_fwht64_simd(
    thread float& a,
    thread float& b,
    uint lane,
    bool apply_pre_sign,
    bool apply_post_sign,
    uint walsh_row = 0u) {
  fwht64_rad_simd_pair(a, b, lane, apply_pre_sign, apply_post_sign, walsh_row);
}

inline void mg_simd_argmax_pair(thread float& val, thread uint& idx) {
  MG_UNROLL for (uint m = 16u; m >= 1u; m >>= 1u) {
    float ov = simd_shuffle_xor(val, ushort(m));
    uint oi = simd_shuffle_xor(idx, ushort(m));
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

inline float mg_subblock16_max(float v) {
  v = max(v, simd_shuffle_xor(v, ushort(4u)));
  v = max(v, simd_shuffle_xor(v, ushort(2u)));
  v = max(v, simd_shuffle_xor(v, ushort(1u)));
  return v;
}

inline float mg_subblock32_max(float v) {
  v = max(v, simd_shuffle_xor(v, ushort(8u)));
  v = max(v, simd_shuffle_xor(v, ushort(4u)));
  v = max(v, simd_shuffle_xor(v, ushort(2u)));
  v = max(v, simd_shuffle_xor(v, ushort(1u)));
  return v;
}

inline float mg_e2m1_decode(uint nib) {
  uint mag2 = (0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu;
  float v = float(mag2) * 0.5f;
  return (nib & 8u) ? -v : v;
}

inline uint mg_e2m1_encode(float v) {
  v = mg_sanitize_f32(v);
  uint sign = (as_type<uint>(v) >> 28u) & 8u;
  float av = fabs(v);
  uint mag = 0u;
  if (av > 0.25f) mag = 1u;
  if (av >= 0.75f) mag = 2u;
  if (av > 1.25f) mag = 3u;
  if (av >= 1.75f) mag = 4u;
  if (av > 2.5f) mag = 5u;
  if (av >= 3.5f) mag = 6u;
  if (av > 5.0f) mag = 7u;
  return sign | mag;
}

inline float mg_e4m3_decode(uchar b) {
  uint u = uint(b);
  uint sign = (u & 0x80u) << 24u;
  uint exp = (u >> 3u) & 0xFu;
  uint man = u & 0x7u;
  if (exp == 0u) {
    float v = float(man) * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;
  uint fbits = sign | ((exp + 120u) << 23u) | (man << 20u);
  return as_type<float>(fbits);
}

inline uchar mg_e4m3_encode(float v) {
  v = mg_sanitize_f32(v);
  uint sign = (as_type<uint>(v) >> 24u) & 0x80u;
  float av = clamp(fabs(v), 0.0f, 448.0f);
  if (av < (1.0f / 64.0f)) {
    uint man = uint(clamp(int(rint(av * 512.0f)), 0, 8));
    if (man == 8u) return uchar(sign | (1u << 3u));
    return uchar(sign | man);
  }
  uint fb = as_type<uint>(av);
  int exp = int((fb >> 23u) & 0xFFu) - 120;
  uint man23 = fb & 0x7FFFFFu;
  uint man = man23 >> 20u;
  uint rem = man23 & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (man & 1u) != 0u)) {
    man++;
    if (man == 8u) {
      man = 0u;
      exp++;
    }
  }
  if (exp >= 15 && man >= 6u) {
    exp = 15;
    man = 6u;
  }
  return uchar(sign | (uint(exp) << 3u) | man);
}

inline float mg_e8m0_decode(uchar e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return as_type<float>(0x00400000u);
  return as_type<float>(uint(e) << 23u);
}

inline uchar mg_e8m0_encode(float amax) {
  amax = mg_sanitize_f32(amax);
  if (amax <= 0.0f) return uchar(127u);
  float req = max(amax * (1.0f / 448.0f), 1e-30f);
  uint fb = as_type<uint>(req);
  uint e = (fb >> 23u) & 0xFFu;
  if ((fb & 0x7FFFFFu) != 0u) e++;
  return uchar(clamp(e, 1u, 254u));
}

inline uint mg_unpack_u12(const device uint* w32, uint lane) {
  uint bit = lane * 12u;
  uint word = bit >> 5u;
  uint sh = bit & 31u;
  uint lo = w32[word];
  uint hi = (sh > 20u) ? w32[word + 1u] : 0u;
  return ((lo >> sh) | ((sh > 20u) ? (hi << (32u - sh)) : 0u)) & 0xFFFu;
}

inline float mg_load_typed(const device uchar* base, ulong idx, uint dtype) {
  if (dtype == 0u) return float(((const device bfloat*)base)[idx]);
  if (dtype == 1u) return float(((const device half*)base)[idx]);
  if (dtype == 2u) return ((const device float*)base)[idx];
  return float(((const device int8_t*)base)[idx]);
}

inline void mg_store_typed(device uchar* base, ulong idx, float val, uint dtype) {
  if (dtype == 0u) {
    ((device bfloat*)base)[idx] = bfloat(val);
  } else if (dtype == 1u) {
    ((device half*)base)[idx] = half(val);
  } else {
    ((device float*)base)[idx] = val;
  }
}

inline float mg_apply_out_epilogue(
    device uchar* y_base,
    ulong idx,
    float acc,
    uint accum_out,
    float softcap,
    uint out_dtype) {
  float v = acc;
  if (accum_out != 0u) {
    v += mg_load_typed(y_base, idx, out_dtype);
  }
  if (softcap > 0.0f) {
    v = softcap * mg_tanh_safe(v / softcap);
  }
  mg_store_typed(y_base, idx, v, out_dtype);
  return v;
}

// ============================================================================
// 2. Unified Weight Packer (BF16/FP32 W[N, K] -> all compressed weight codecs)
// ============================================================================

[[kernel]] void mg_wcodec_pack_bf16(
    const device uchar* w_src [[buffer(0)]],
    device uchar* w_data [[buffer(1)]],
    device uchar* w_scale [[buffer(2)]],
    device uchar* w_meta [[buffer(3)]],
    constant MgWcodecPackParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]]) {
  threadgroup float sm_cb[16];
  if (p.codec == MG_CODEC_LUT4_16 || p.codec == MG_CODEC_TURBOQUANT_4B) {
    if (tid < 16u) sm_cb[tid] = ((const device float*)w_meta)[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint kb_total = p.K >> 6u;
  ulong total_blocks = ulong(p.N) * ulong(kb_total);
  ulong blk = ulong(tg) * ulong(sg_per_tg) + ulong(sg);
  if (blk >= total_blocks) return;

  uint n = uint(blk / ulong(kb_total));
  uint kb = uint(blk % ulong(kb_total));
  ulong elem_base = blk * 64ul;
  uint in_dt = (p.flags & MG_PACK_IN_F32) ? 2u : 0u;
  float a = mg_sanitize_f32(mg_load_typed(w_src, elem_base + lane * 2u, in_dt));
  float b = mg_sanitize_f32(mg_load_typed(w_src, elem_base + lane * 2u + 1u, in_dt));

  bool is_had_codec = (p.codec == MG_CODEC_HAD_INT4 || p.codec == MG_CODEC_SEL2_HAD_INT4 ||
                       p.codec == MG_CODEC_HAD_INT6 || p.codec == MG_CODEC_SEL2_HAD_INT6 ||
                       p.codec == MG_CODEC_HAD_INT8 || p.codec == MG_CODEC_LUT4_16 ||
                       p.codec == MG_CODEC_TURBOQUANT_4B || p.codec == MG_CODEC_INT4_RHT_ZP ||
                       p.codec == MG_CODEC_ROUTER_SUBSPACE_4B || p.codec == MG_CODEC_ROUTER_SUBSPACE_6B);
  if (is_had_codec && ((p.flags & MG_PACK_SKIP_FWHT) == 0u)) {
    mg_rad_fwht64_simd(a, b, lane, true, false);
  }

  if (p.codec == MG_CODEC_BF16) {
    device bfloat* dst = (device bfloat*)w_data;
    dst[elem_base + lane * 2u] = bfloat(a);
    dst[elem_base + lane * 2u + 1u] = bfloat(b);
    return;
  }

  if (p.codec == MG_CODEC_SEL2_HAD_INT4 || p.codec == MG_CODEC_SEL2_HAD_INT6) {
    uint ia = lane * 2u;
    uint ib = ia + 1u;
    float mv = (fabs(a) >= fabs(b)) ? fabs(a) : fabs(b);
    uint mi = (fabs(a) >= fabs(b)) ? ia : ib;
    mg_simd_argmax_pair(mv, mi);
    uint idx0 = mi;
    float v0_loc = (ia == idx0) ? a : ((ib == idx0) ? b : 0.0f);
    float val0 = simd_shuffle(v0_loc, ushort(idx0 >> 1u));
    if (ia == idx0) a = 0.0f;
    if (ib == idx0) b = 0.0f;

    mv = (fabs(a) >= fabs(b)) ? fabs(a) : fabs(b);
    mi = (fabs(a) >= fabs(b)) ? ia : ib;
    mg_simd_argmax_pair(mv, mi);
    uint idx1 = mi;
    float v1_loc = (ia == idx1) ? a : ((ib == idx1) ? b : 0.0f);
    float val1 = simd_shuffle(v1_loc, ushort(idx1 >> 1u));
    if (ia == idx1) a = 0.0f;
    if (ib == idx1) b = 0.0f;

    if (lane == 0u) {
      device uchar* mp = w_meta + blk * 6ul;
      ushort r0 = as_type<ushort>(bfloat(val0));
      ushort r1 = as_type<ushort>(bfloat(val1));
      mp[0] = uchar(idx0 & 63u);
      mp[1] = uchar(idx1 & 63u);
      mp[2] = uchar(r0 & 0xFFu);
      mp[3] = uchar((r0 >> 8u) & 0xFFu);
      mp[4] = uchar(r1 & 0xFFu);
      mp[5] = uchar((r1 >> 8u) & 0xFFu);
    }
  }

  if (p.codec == MG_CODEC_HAD_INT4 || p.codec == MG_CODEC_SEL2_HAD_INT4 ||
      p.codec == MG_CODEC_ROUTER_SUBSPACE_4B) {
    float amax = simd_max(max(fabs(a), fabs(b)));
    half sc_h = half(max(amax, 1e-8f) * (1.0f / 7.0f));
    float sc = max(float(sc_h), 1e-8f);
    float inv_sc = 1.0f / sc;
    if (lane == 0u) ((device half*)w_scale)[blk] = sc_h;
    int qa = clamp(int(rint(a * inv_sc)), -7, 7) + 8;
    int qb = clamp(int(rint(b * inv_sc)), -7, 7) + 8;
    w_data[blk * 32ul + lane] = uchar((qa & 0xF) | ((qb & 0xF) << 4));
    return;
  }

  if (p.codec == MG_CODEC_INT4_RHT_ZP) {
    float vmin = simd_min(min(a, b));
    float vmax = simd_max(max(a, b));
    float span = max(vmax - vmin, 1e-8f);
    half sc_h = half(span * (1.0f / 15.0f));
    float sc = max(float(sc_h), 1e-8f);
    float zp_f = clamp(rint(-vmin / sc), 0.0f, 15.0f);
    half zp_h = half(zp_f);
    if (lane == 0u) ((device half2*)w_scale)[blk] = half2(sc_h, zp_h);
    uint qa = uint(clamp(int(rint(a / sc + float(zp_h))), 0, 15));
    uint qb = uint(clamp(int(rint(b / sc + float(zp_h))), 0, 15));
    w_data[blk * 32ul + lane] = uchar((qa & 0xFu) | ((qb & 0xFu) << 4u));
    return;
  }

  if (p.codec == MG_CODEC_HAD_INT6 || p.codec == MG_CODEC_SEL2_HAD_INT6 ||
      p.codec == MG_CODEC_ROUTER_SUBSPACE_6B) {
    float amax = simd_max(max(fabs(a), fabs(b)));
    half sc_h = half(max(amax, 1e-8f) * (1.0f / 31.0f));
    float sc = max(float(sc_h), 1e-8f);
    float inv_sc = 1.0f / sc;
    if (lane == 0u) ((device half*)w_scale)[blk] = sc_h;
    uint qa = uint(clamp(int(rint(a * inv_sc)), -31, 31) + 31);
    uint qb = uint(clamp(int(rint(b * inv_sc)), -31, 31) + 31);
    uint pair12 = (qa & 63u) | ((qb & 63u) << 6u);
    uint g = lane >> 3u;
    uint sub = lane & 7u;
    uint base_l = g << 3u;
    uint p0 = simd_shuffle(pair12, ushort(base_l + 0u));
    uint p1 = simd_shuffle(pair12, ushort(base_l + 1u));
    uint p2 = simd_shuffle(pair12, ushort(base_l + 2u));
    uint p3 = simd_shuffle(pair12, ushort(base_l + 3u));
    uint p4 = simd_shuffle(pair12, ushort(base_l + 4u));
    uint p5 = simd_shuffle(pair12, ushort(base_l + 5u));
    uint p6 = simd_shuffle(pair12, ushort(base_l + 6u));
    uint p7 = simd_shuffle(pair12, ushort(base_l + 7u));
    device uint* dst32 = (device uint*)(w_data + blk * 48ul) + g * 3u;
    if (sub == 0u) {
      dst32[0] = p0 | (p1 << 12u) | ((p2 & 0xFFu) << 24u);
      dst32[1] = (p2 >> 8u) | (p3 << 4u) | (p4 << 16u) | ((p5 & 0xFu) << 28u);
      dst32[2] = (p5 >> 4u) | (p6 << 8u) | (p7 << 20u);
    }
    return;
  }

  if (p.codec == MG_CODEC_HAD_INT8) {
    float amax = simd_max(max(fabs(a), fabs(b)));
    half sc_h = half(max(amax, 1e-8f) * (1.0f / 127.0f));
    float sc = max(float(sc_h), 1e-8f);
    float inv_sc = 1.0f / sc;
    if (lane == 0u) ((device half*)w_scale)[blk] = sc_h;
    device int8_t* dst8 = (device int8_t*)(w_data + blk * 64ul);
    dst8[lane * 2u] = int8_t(clamp(int(rint(a * inv_sc)), -127, 127));
    dst8[lane * 2u + 1u] = int8_t(clamp(int(rint(b * inv_sc)), -127, 127));
    return;
  }

  if (p.codec == MG_CODEC_LUT4_16 || p.codec == MG_CODEC_TURBOQUANT_4B) {
    float ss = simd_sum(a * a + b * b);
    float rms = sqrt(max(ss * (1.0f / 64.0f), 1e-12f));
    half sc_h = half(rms);
    float sc = max(float(sc_h), 1e-8f);
    float inv_sc = 1.0f / sc;
    if (lane == 0u) ((device half*)w_scale)[blk] = sc_h;
    float na = a * inv_sc;
    float nb = b * inv_sc;
    uint best_a = 0u, best_b = 0u;
    float best_da = 1e30f, best_db = 1e30f;
    MG_UNROLL for (uint i = 0u; i < 16u; i++) {
      float c = sm_cb[i];
      float da = fabs(na - c);
      float db = fabs(nb - c);
      if (da < best_da) { best_da = da; best_a = i; }
      if (db < best_db) { best_db = db; best_b = i; }
    }
    w_data[blk * 32ul + lane] = uchar((best_a & 0xFu) | ((best_b & 0xFu) << 4u));
    return;
  }

  if (p.codec == MG_CODEC_NVFP4) {
    float rsc = (p.aux_f0 > 0.0f) ? p.aux_f0 : (1.0f / 64.0f);
    if ((p.flags & MG_PACK_PRESET_ROW_SCALE) != 0u) {
      rsc = ((const device float*)w_meta)[(p.flags & MG_PACK_NVFP4_GLOBAL_SCALE) ? 0u : n];
      rsc = max(mg_sanitize_f32(rsc), 1e-12f);
    } else if (lane == 0u && kb == 0u) {
      if ((p.flags & MG_PACK_NVFP4_GLOBAL_SCALE) != 0u) {
        if (n == 0u) ((device float*)w_meta)[0] = rsc;
      } else {
        ((device float*)w_meta)[n] = rsc;
      }
    }
    float sb_amax = mg_subblock16_max(max(fabs(a), fabs(b)));
    float sf_target = clamp((sb_amax * (1.0f / 6.0f)) / rsc, 0.0f, 448.0f);
    uchar sf_u8 = mg_e4m3_encode(sf_target);
    float sf_val = mg_e4m3_decode(sf_u8) * rsc;
    float inv_q = (sf_val > 0.0f) ? (1.0f / sf_val) : 0.0f;
    uint fa = mg_e2m1_encode(a * inv_q);
    uint fb = mg_e2m1_encode(b * inv_q);
    w_data[blk * 32ul + lane] = uchar((fa & 0xFu) | ((fb & 0xFu) << 4u));
    if ((lane & 7u) == 0u) {
      w_scale[blk * 4ul + (lane >> 3u)] = sf_u8;
    }
    return;
  }

  if (p.codec == MG_CODEC_MXFP8) {
    float sb_amax = mg_subblock32_max(max(fabs(a), fabs(b)));
    uchar e8 = mg_e8m0_encode(sb_amax);
    float sc = mg_e8m0_decode(e8);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    w_data[blk * 64ul + lane * 2u] = mg_e4m3_encode(a * inv_sc);
    w_data[blk * 64ul + lane * 2u + 1u] = mg_e4m3_encode(b * inv_sc);
    if ((lane & 15u) == 0u) {
      w_scale[blk * 2ul + (lane >> 4u)] = e8;
    }
    return;
  }
}

// ============================================================================
// 3. 1-Pass Row-Independent BlockSplit Permute + FWHT-64 + Quant Prologue
//    Grid: (M, 1, 1), Threadgroup: (128, 1, 1) — zero cross-row coupling!
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_block_split_pack_bf16(
    const device uchar* x_in [[buffer(0)]],
    const device int* perm [[buffer(1)]],
    device int8_t* out_bulk_i8 [[buffer(2)]],
    device float* out_s_bulk [[buffer(3)]],
    device half* out_bulk_f16 [[buffer(4)]],
    device int8_t* out_mid_i8 [[buffer(5)]],
    device float* out_s_mid [[buffer(6)]],
    device half* out_mid_f16 [[buffer(7)]],
    device uchar* out_hp [[buffer(8)]],
    constant MgBlockSplitParams& p [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.M) return;

  threadgroup float tg_rot[4096];
  threadgroup float sg_max[4];

  const uint in_dt = (p.flags & MG_BS_IN_F32) ? 2u : 0u;
  const bool has_perm = (p.flags & MG_BS_HAS_PERM) != 0u;
  const bool bulk_i8 = (p.flags & MG_BS_BULK_I8) != 0u;
  const bool bulk_f16 = (p.flags & MG_BS_BULK_F16) != 0u;
  const bool bulk_bf16 = (p.flags & MG_BS_BULK_BF16) != 0u;
  const bool bulk_fwht = (p.flags & MG_BS_BULK_NO_FWHT) == 0u;
  const bool mid_fwht = (p.flags & MG_BS_MID_FWHT) != 0u;
  const bool mid_i8 = (p.flags & MG_BS_MID_I8) != 0u;
  const bool mid_f16 = (p.flags & MG_BS_MID_F16) != 0u;
  const bool mid_bf16 = (p.flags & MG_BS_MID_BF16) != 0u;
  const uint hp_dt = (p.flags & MG_BS_HP_F32) ? 2u : 0u;
  const uint walsh_row = (p.flags >> 16u) & 63u;

  const ulong row_in_base = ulong(row) * ulong(p.K);

  // ---- Bulk slice: [0 .. K_bulk) ----
  if (p.K_bulk > 0u) {
    const uint n_blk = p.K_bulk >> 6u;
    const bool use_tg = bulk_i8 && (p.K_bulk <= 4096u);
    float lmax = 0.0f;
    for (uint blk = sg; blk < n_blk; blk += 4u) {
      uint c0 = blk * 64u + lane * 2u;
      uint src0 = has_perm ? uint(perm[c0]) : c0;
      uint src1 = has_perm ? uint(perm[c0 + 1u]) : (c0 + 1u);
      float a = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src0, in_dt));
      float b = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src1, in_dt));
      if (bulk_fwht) {
        mg_rad_fwht64_simd(a, b, lane, true, false, walsh_row);
      }
      if (bulk_bf16) {
        ulong dst = ulong(row) * ulong(p.K_bulk) + c0;
        device bfloat* ob = reinterpret_cast<device bfloat*>(out_bulk_f16);
        ob[dst] = bfloat(a);
        ob[dst + 1u] = bfloat(b);
      } else if (bulk_f16) {
        ulong dst = ulong(row) * ulong(p.K_bulk) + c0;
        out_bulk_f16[dst] = half(a);
        out_bulk_f16[dst + 1u] = half(b);
      }
      if (bulk_i8) {
        if (use_tg) {
          tg_rot[c0] = a;
          tg_rot[c0 + 1u] = b;
        }
        float ab = max(fabs(a), fabs(b));
        if (mg_is_finite_f32(ab)) lmax = max(lmax, ab);
      }
    }
    if (bulk_i8) {
      lmax = simd_max(lmax);
      if (lane == 0u) sg_max[sg] = mg_is_finite_f32(lmax) ? lmax : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float amax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
      if (!mg_is_finite_f32(amax) || amax < 1e-8f) amax = 1e-8f;
      float sc = amax * (1.0f / 127.0f);
      float inv_sc = 127.0f / amax;
      if (tid == 0u) out_s_bulk[row] = sc;

      device char2* q2 = reinterpret_cast<device char2*>(out_bulk_i8 + ulong(row) * ulong(p.K_bulk));
      if (use_tg) {
        for (uint idx = tid; idx < (p.K_bulk >> 1u); idx += 128u) {
          float a = tg_rot[idx * 2u];
          float b = tg_rot[idx * 2u + 1u];
          q2[idx] = char2(
              char(clamp(int(rint(a * inv_sc)), -127, 127)),
              char(clamp(int(rint(b * inv_sc)), -127, 127)));
        }
      } else {
        for (uint blk = sg; blk < n_blk; blk += 4u) {
          uint c0 = blk * 64u + lane * 2u;
          uint src0 = has_perm ? uint(perm[c0]) : c0;
          uint src1 = has_perm ? uint(perm[c0 + 1u]) : (c0 + 1u);
          float a = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src0, in_dt));
          float b = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src1, in_dt));
          if (bulk_fwht) {
            mg_rad_fwht64_simd(a, b, lane, true, false, walsh_row);
          }
          q2[blk * 32u + lane] = char2(
              char(clamp(int(rint(a * inv_sc)), -127, 127)),
              char(clamp(int(rint(b * inv_sc)), -127, 127)));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // ---- Mid slice: [K_bulk .. K_bulk + K_mid) ----
  if (p.K_mid > 0u) {
    const uint base_mid = p.K_bulk;
    const bool use_tg = mid_i8 && (p.K_mid <= 4096u);
    float lmax = 0.0f;
    if (mid_fwht) {
      const uint n_blk = p.K_mid >> 6u;
      for (uint blk = sg; blk < n_blk; blk += 4u) {
        uint j0 = blk * 64u + lane * 2u;
        uint col0 = base_mid + j0;
        uint src0 = has_perm ? uint(perm[col0]) : col0;
        uint src1 = has_perm ? uint(perm[col0 + 1u]) : (col0 + 1u);
        float a = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src0, in_dt));
        float b = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src1, in_dt));
        mg_rad_fwht64_simd(a, b, lane, true, false, walsh_row);
        if (mid_bf16) {
          ulong dst = ulong(row) * ulong(p.K_mid) + j0;
          device bfloat* om = reinterpret_cast<device bfloat*>(out_mid_f16);
          om[dst] = bfloat(a);
          om[dst + 1u] = bfloat(b);
        } else if (mid_f16) {
          ulong dst = ulong(row) * ulong(p.K_mid) + j0;
          out_mid_f16[dst] = half(a);
          out_mid_f16[dst + 1u] = half(b);
        }
        if (mid_i8) {
          if (use_tg) {
            tg_rot[j0] = a;
            tg_rot[j0 + 1u] = b;
          }
          float ab = max(fabs(a), fabs(b));
          if (mg_is_finite_f32(ab)) lmax = max(lmax, ab);
        }
      }
    } else {
      for (uint j = tid; j < p.K_mid; j += 128u) {
        uint col = base_mid + j;
        uint src = has_perm ? uint(perm[col]) : col;
        float v = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src, in_dt));
        if (mid_bf16) {
          reinterpret_cast<device bfloat*>(out_mid_f16)[ulong(row) * ulong(p.K_mid) + j] = bfloat(v);
        } else if (mid_f16) {
          out_mid_f16[ulong(row) * ulong(p.K_mid) + j] = half(v);
        }
        if (mid_i8) {
          if (use_tg) tg_rot[j] = v;
          float av = fabs(v);
          if (mg_is_finite_f32(av)) lmax = max(lmax, av);
        }
      }
    }
    if (mid_i8) {
      lmax = simd_max(lmax);
      if (lane == 0u) sg_max[sg] = mg_is_finite_f32(lmax) ? lmax : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float amax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
      if (!mg_is_finite_f32(amax) || amax < 1e-8f) amax = 1e-8f;
      float sc = amax * (1.0f / 127.0f);
      float inv_sc = 127.0f / amax;
      if (tid == 0u) out_s_mid[row] = sc;

      device int8_t* dst = out_mid_i8 + ulong(row) * ulong(p.K_mid);
      if (use_tg) {
        for (uint j = tid; j < p.K_mid; j += 128u) {
          dst[j] = int8_t(clamp(int(rint(tg_rot[j] * inv_sc)), -127, 127));
        }
      } else if (mid_fwht) {
        const uint n_blk = p.K_mid >> 6u;
        for (uint blk = sg; blk < n_blk; blk += 4u) {
          uint j0 = blk * 64u + lane * 2u;
          uint col0 = base_mid + j0;
          uint src0 = has_perm ? uint(perm[col0]) : col0;
          uint src1 = has_perm ? uint(perm[col0 + 1u]) : (col0 + 1u);
          float a = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src0, in_dt));
          float b = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src1, in_dt));
          mg_rad_fwht64_simd(a, b, lane, true, false, walsh_row);
          dst[j0] = int8_t(clamp(int(rint(a * inv_sc)), -127, 127));
          dst[j0 + 1u] = int8_t(clamp(int(rint(b * inv_sc)), -127, 127));
        }
      } else {
        for (uint j = tid; j < p.K_mid; j += 128u) {
          uint col = base_mid + j;
          uint src = has_perm ? uint(perm[col]) : col;
          float v = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src, in_dt));
          dst[j] = int8_t(clamp(int(rint(v * inv_sc)), -127, 127));
        }
      }
    }
  }

  // ---- HP slice: [K_bulk + K_mid .. K) ----
  if (p.K_hp > 0u) {
    const uint base_hp = p.K_bulk + p.K_mid;
    const ulong hp_row_base = ulong(row) * ulong(p.K_hp);
    for (uint j = tid; j < p.K_hp; j += 128u) {
      uint col = base_hp + j;
      uint src = has_perm ? uint(perm[col]) : col;
      float v = mg_sanitize_f32(mg_load_typed(x_in, row_in_base + src, in_dt));
      mg_store_typed(out_hp, hp_row_base + j, v, hp_dt);
    }
  }
}

// ============================================================================
// 4. Direct /mesh0 Hadamard Wire-to-GEMM Passthrough (zero inverse/forward FWHT!)
//    Grid: (M, 1, 1), Threadgroup: (128, 1, 1)
// ============================================================================

inline void mg_decode_wire_had64_pair(
    const device uchar* wire_buf,
    const device uint* page_table,
    ulong blk_global,
    uint wire_codec,
    uint page_bytes,
    uint blks_per_page,
    uint flags,
    uint lane,
    thread float& a,
    thread float& b) {
  uint blk_bytes = (wire_codec == MG_CODEC_HAD_INT8) ? 68u
                 : ((wire_codec == MG_CODEC_HAD_INT6) ? 52u : 36u);
  ulong off = 0ul;
  if (page_bytes > 0u) {
    uint bpp = (blks_per_page > 0u)
                   ? blks_per_page
                   : ((wire_codec == MG_CODEC_HAD_INT8) ? 60u
                      : ((wire_codec == MG_CODEC_HAD_INT6) ? 78u : 113u));
    ulong pg = blk_global / ulong(bpp);
    ulong rem = blk_global % ulong(bpp);
    ulong phys_pg = ((flags & MG_WIRE_USE_PAGE_TABLE) != 0u) ? ulong(page_table[pg]) : pg;
    off = phys_pg * ulong(page_bytes) + rem * ulong(blk_bytes);
  } else {
    off = blk_global * ulong(blk_bytes);
  }

  const device uchar* blk_ptr = wire_buf + off;
  const bool trailer = (flags & MG_WIRE_TRAILER_SCALE) != 0u;
  if (wire_codec == MG_CODEC_HAD_INT8) {
    float sc = 0.0f;
    if (trailer) {
      uint bits = uint(blk_ptr[64]) | (uint(blk_ptr[65]) << 8u) | (uint(blk_ptr[66]) << 16u) | (uint(blk_ptr[67]) << 24u);
      sc = as_type<float>(bits);
    } else if ((flags & MG_WIRE_F32_SCALE) != 0u) {
      sc = ((const device float*)blk_ptr)[0];
    } else {
      const device half* sh = (const device half*)blk_ptr;
      sc = float(sh[lane >= 16u ? 1u : 0u]);
    }
    const device int8_t* q = (const device int8_t*)(blk_ptr + (trailer ? 0ul : 4ul));
    a = mg_sanitize_f32(float(q[lane * 2u]) * sc);
    b = mg_sanitize_f32(float(q[lane * 2u + 1u]) * sc);
  } else if (wire_codec == MG_CODEC_HAD_INT6) {
    float sc;
    if (trailer) {
      uint bits = uint(blk_ptr[48]) | (uint(blk_ptr[49]) << 8u) | (uint(blk_ptr[50]) << 16u) | (uint(blk_ptr[51]) << 24u);
      sc = as_type<float>(bits);
    } else {
      sc = ((const device float*)blk_ptr)[0];
    }
    uint u12 = mg_unpack_u12((const device uint*)(blk_ptr + (trailer ? 0ul : 4ul)), lane);
    a = mg_sanitize_f32(float(int(u12 & 63u) - 31) * sc);
    b = mg_sanitize_f32(float(int((u12 >> 6u) & 63u) - 31) * sc);
  } else {
    float sc;
    if (trailer) {
      uint bits = uint(blk_ptr[32]) | (uint(blk_ptr[33]) << 8u) | (uint(blk_ptr[34]) << 16u) | (uint(blk_ptr[35]) << 24u);
      sc = as_type<float>(bits);
    } else {
      sc = ((const device float*)blk_ptr)[0];
    }
    uchar byte = blk_ptr[(trailer ? 0ul : 4ul) + lane];
    int zp = trailer ? 7 : 8;
    a = mg_sanitize_f32(float(int(byte & 0xFu) - zp) * sc);
    b = mg_sanitize_f32(float(int((byte >> 4u) & 0xFu) - zp) * sc);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wire_had64_to_i8(
    const device uchar* wire_buf [[buffer(0)]],
    const device uint* page_table [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scale [[buffer(3)]],
    device half* out_f16 [[buffer(4)]],
    constant MgWireHadParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.M) return;

  threadgroup float tg_row[4096];
  threadgroup float sg_max[4];

  const uint n_blk = p.K >> 6u;
  const bool use_tg = (p.K <= 4096u);
  const bool write_f16 = (p.flags & MG_WIRE_WRITE_F16) != 0u;
  const ulong row_blk0 = ulong(row) * ulong(n_blk);

  float lmax = 0.0f;
  for (uint blk = sg; blk < n_blk; blk += 4u) {
    float a, b;
    mg_decode_wire_had64_pair(
        wire_buf, page_table, row_blk0 + blk, p.wire_codec,
        p.page_bytes, p.blks_per_page, p.flags, lane, a, b);
    uint c0 = blk * 64u + lane * 2u;
    if (write_f16) {
      ulong dst = ulong(row) * ulong(p.K) + c0;
      out_f16[dst] = half(a);
      out_f16[dst + 1u] = half(b);
    }
    if (use_tg) {
      tg_row[c0] = a;
      tg_row[c0 + 1u] = b;
    }
    lmax = max(lmax, max(fabs(a), fabs(b)));
  }

  lmax = simd_max(lmax);
  if (lane == 0u) sg_max[sg] = mg_is_finite_f32(lmax) ? lmax : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float amax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
  if (!mg_is_finite_f32(amax) || amax < 1e-8f) amax = 1e-8f;
  float sc = amax * (1.0f / 127.0f);
  float inv_sc = 127.0f / amax;
  if (tid == 0u) out_scale[row] = sc;

  device char2* q2 = reinterpret_cast<device char2*>(out_i8 + ulong(row) * ulong(p.K));
  if (use_tg) {
    for (uint idx = tid; idx < (p.K >> 1u); idx += 128u) {
      float a = tg_row[idx * 2u];
      float b = tg_row[idx * 2u + 1u];
      q2[idx] = char2(
          char(clamp(int(rint(a * inv_sc)), -127, 127)),
          char(clamp(int(rint(b * inv_sc)), -127, 127)));
    }
  } else {
    for (uint blk = sg; blk < n_blk; blk += 4u) {
      float a, b;
      mg_decode_wire_had64_pair(
          wire_buf, page_table, row_blk0 + blk, p.wire_codec,
          p.page_bytes, p.blks_per_page, p.flags, lane, a, b);
      q2[blk * 32u + lane] = char2(
          char(clamp(int(rint(a * inv_sc)), -127, 127)),
          char(clamp(int(rint(b * inv_sc)), -127, 127)));
    }
  }
}

// ============================================================================
// 5. Shared Weight Decompression Helpers (for SRAM-Amortized MPP & Register GEMV)
// ============================================================================

inline void mg_decompress_pair_f32(
    const device uchar* w_data,
    const device uchar* w_scale,
    const device uchar* w_meta,
    const threadgroup float* sm_lut16,
    const threadgroup half4* sm_rvq,
    bool use_tg_lut,
    bool use_tg_rvq,
    uint codec,
    uint flags,
    uint n_row,
    uint kb,
    uint kb_total,
    uint K,
    uint lane,
    thread float& a,
    thread float& b) {
  ulong blk = ulong(n_row) * ulong(kb_total) + ulong(kb);
  if (codec == MG_CODEC_BF16) {
    uint k0 = kb * 64u + lane * 2u;
    if ((flags & MG_GEMM_W_FP32) != 0u) {
      const device float* pf = (const device float*)w_data + ulong(n_row) * ulong(K);
      a = (k0 < K) ? pf[k0] : 0.0f;
      b = (k0 + 1u < K) ? pf[k0 + 1u] : 0.0f;
      return;
    }
    const device bfloat* p = (const device bfloat*)w_data + ulong(n_row) * ulong(K);
    a = (k0 < K) ? float(p[k0]) : 0.0f;
    b = (k0 + 1u < K) ? float(p[k0 + 1u]) : 0.0f;
    return;
  }
  if (codec == MG_CODEC_HAD_INT4 || codec == MG_CODEC_SEL2_HAD_INT4 ||
      codec == MG_CODEC_ROUTER_SUBSPACE_4B) {
    float sc = float(((const device half*)w_scale)[blk]);
    uchar byte = w_data[blk * 32ul + lane];
    a = float(int(byte & 0xFu) - 8) * sc;
    b = float(int((byte >> 4u) & 0xFu) - 8) * sc;
    if (codec == MG_CODEC_SEL2_HAD_INT4) {
      const device uchar* mp = w_meta + blk * 6ul;
      uint idx0 = uint(mp[0]);
      uint idx1 = uint(mp[1]);
      ushort r0 = ushort(mp[2]) | (ushort(mp[3]) << 8u);
      ushort r1 = ushort(mp[4]) | (ushort(mp[5]) << 8u);
      float v0 = float(as_type<bfloat>(r0));
      float v1 = float(as_type<bfloat>(r1));
      uint ia = lane * 2u;
      uint ib = ia + 1u;
      if (ia == idx0) a += v0;
      if (ib == idx0) b += v0;
      if (ia == idx1) a += v1;
      if (ib == idx1) b += v1;
    }
    return;
  }
  if (codec == MG_CODEC_INT4_RHT_ZP) {
    half2 sz = ((const device half2*)w_scale)[blk];
    float sc = float(sz.x);
    float zp = float(sz.y);
    uchar byte = w_data[blk * 32ul + lane];
    a = (float(int(byte & 0xFu)) - zp) * sc;
    b = (float(int((byte >> 4u) & 0xFu)) - zp) * sc;
    return;
  }
  if (codec == MG_CODEC_HAD_INT6 || codec == MG_CODEC_SEL2_HAD_INT6 ||
      codec == MG_CODEC_ROUTER_SUBSPACE_6B) {
    float sc = float(((const device half*)w_scale)[blk]);
    uint u12 = mg_unpack_u12((const device uint*)(w_data + blk * 48ul), lane);
    a = float(int(u12 & 63u) - 31) * sc;
    b = float(int((u12 >> 6u) & 63u) - 31) * sc;
    if (codec == MG_CODEC_SEL2_HAD_INT6) {
      const device uchar* mp = w_meta + blk * 6ul;
      uint idx0 = uint(mp[0]);
      uint idx1 = uint(mp[1]);
      ushort r0 = ushort(mp[2]) | (ushort(mp[3]) << 8u);
      ushort r1 = ushort(mp[4]) | (ushort(mp[5]) << 8u);
      float v0 = float(as_type<bfloat>(r0));
      float v1 = float(as_type<bfloat>(r1));
      uint ia = lane * 2u;
      uint ib = ia + 1u;
      if (ia == idx0) a += v0;
      if (ib == idx0) b += v0;
      if (ia == idx1) a += v1;
      if (ib == idx1) b += v1;
    }
    return;
  }
  if (codec == MG_CODEC_HAD_INT8) {
    float sc = float(((const device half*)w_scale)[blk]);
    const device int8_t* p8 = (const device int8_t*)(w_data + blk * 64ul);
    a = float(p8[lane * 2u]) * sc;
    b = float(p8[lane * 2u + 1u]) * sc;
    return;
  }
  if (codec == MG_CODEC_LUT4_16 || codec == MG_CODEC_TURBOQUANT_4B) {
    float sc = float(((const device half*)w_scale)[blk]);
    uchar byte = w_data[blk * 32ul + lane];
    uint ia = byte & 0xFu;
    uint ib = (byte >> 4u) & 0xFu;
    if (use_tg_lut) {
      a = sm_lut16[ia] * sc;
      b = sm_lut16[ib] * sc;
    } else {
      const device float* cb = (const device float*)w_meta;
      a = cb[ia] * sc;
      b = cb[ib] * sc;
    }
    return;
  }
  if (codec == MG_CODEC_NVFP4) {
    uchar byte = w_data[blk * 32ul + lane];
    uchar sf_u8 = w_scale[blk * 4ul + (lane >> 3u)];
    float rsc = ((flags & MG_GEMM_NVFP4_DEFAULT_SCALE) != 0u)
                    ? (1.0f / 64.0f)
                    : (((flags & MG_GEMM_NVFP4_GLOBAL_SCALE) != 0u)
                           ? ((const device float*)w_meta)[0]
                           : ((const device float*)w_meta)[n_row]);
    float sc = mg_e4m3_decode(sf_u8) * rsc;
    a = mg_e2m1_decode(byte & 0xFu) * sc;
    b = mg_e2m1_decode((byte >> 4u) & 0xFu) * sc;
    return;
  }
  if (codec == MG_CODEC_MXFP8) {
    const device uchar* p8 = w_data + blk * 64ul;
    uchar e8 = w_scale[blk * 2ul + (lane >> 4u)];
    float sc = mg_e8m0_decode(e8);
    a = mg_e4m3_decode(p8[lane * 2u]) * sc;
    b = mg_e4m3_decode(p8[lane * 2u + 1u]) * sc;
    return;
  }
  if (codec == MG_CODEC_RVQ_27B) {
    uint sub_v = lane >> 2u;
    uint vec_idx = kb * 8u + sub_v;
    uint words_per_row = ((K >> 3u) * 27u + 31u) >> 5u;
    const device uint* row_w = ((const device uint*)w_data) + ulong(n_row) * ulong(words_per_row);
    uint bit_pos = vec_idx * 27u;
    uint w_idx = bit_pos >> 5u;
    uint sh = bit_pos & 31u;
    uint w_lo = row_w[w_idx];
    uint w_hi = (sh > 5u) ? row_w[w_idx + 1u] : 0u;
    uint u27 = ((w_lo >> sh) | ((sh > 5u) ? (w_hi << (32u - sh)) : 0u)) & 0x7FFFFFFu;
    uint i0 = (u27 & 63u) << 1u;
    uint i1 = ((u27 >> 6u) & 127u) << 1u;
    uint i2 = ((u27 >> 13u) & 127u) << 1u;
    uint i3 = ((u27 >> 20u) & 127u) << 1u;
    uint half_sel = (lane >> 1u) & 1u;
    half4 v4;
    if (use_tg_rvq) {
      v4 = sm_rvq[0u * 256u + i0 + half_sel]
         + sm_rvq[1u * 256u + i1 + half_sel]
         + sm_rvq[2u * 256u + i2 + half_sel]
         + sm_rvq[3u * 256u + i3 + half_sel];
    } else {
      const device half4* cb = (const device half4*)w_meta;
      v4 = cb[0u * 256u + i0 + half_sel]
         + cb[1u * 256u + i1 + half_sel]
         + cb[2u * 256u + i2 + half_sel]
         + cb[3u * 256u + i3 + half_sel];
    }
    float sc = float(((const device half*)w_scale)[blk]);
    if ((lane & 1u) == 0u) {
      a = float(v4.x) * sc;
      b = float(v4.y) * sc;
    } else {
      a = float(v4.z) * sc;
      b = float(v4.w) * sc;
    }
    return;
  }
  a = 0.0f;
  b = 0.0f;
}

// ============================================================================
// 6. SRAM-Amortized Tiled MPP NAX Compressed-Weight GEMM (INT8 & FP16/BF16)
//    Grid: (ceil(M/64), ceil(N/64), 1), Threadgroup: (128, 1, 1)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_gemm_sram_i8_mpp(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device uchar* w_data [[buffer(2)]],
    const device uchar* w_scale [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 64u;
  const uint col_tg = group.y * 64u;
  if (row_tg >= M || col_tg >= N) return;

  threadgroup int8_t sm_w[64 * 64];
  threadgroup float sm_sw[64];
  threadgroup float sm_sx[64];

  if (tid < 64u) {
    sm_sx[tid] = (row_tg + tid < M) ? SX[row_tg + tid] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const uint row = row_tg + sg_r;
  const uint col = col_tg + sg_c;
  const bool in_b = (row < M && col < N);

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_i8_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;
  using tg_i8_t = metal::tensor<threadgroup int8_t, ext_t, metal::tensor_inline>;

  dev_i8_t tA((device int8_t*)X, ext_t(int(K), int(M)), str_t{1, int(K)});
  tg_i8_t tB(sm_w, ext_t(64, 64), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.slice<64, 32>(k, in_b ? int(row) : 0); };
  auto b_slice = [&]() { return tB.slice<64, 32>(0, int(sg_c)); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_f = op.get_destination_cooperative_tensor<a_t, b_t, float>();
  auto tile_i = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
  MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) acc_f[i] = 0.0f;

  const uint kb_total = K >> 6u;
  const bool wscale_per_row = (p.flags & MG_GEMM_WSCALE_PER_ROW) != 0u;
  for (uint kb = 0u; kb < kb_total; kb++) {
    for (uint r = sg; r < 64u; r += 4u) {
      uint n = col_tg + r;
      if (n < N) {
        ulong blk = ulong(n) * ulong(kb_total) + ulong(kb);
        if (lane == 0u) {
          sm_sw[r] = wscale_per_row
                         ? ((const device float*)w_scale)[n]
                         : float(((const device half*)w_scale)[blk]);
        }
        int8_t qa = 0, qb = 0;
        if (p.codec == MG_CODEC_HAD_INT4 || p.codec == MG_CODEC_ROUTER_SUBSPACE_4B) {
          uchar byte = w_data[blk * 32ul + lane];
          qa = int8_t(int(byte & 0xFu) - 8);
          qb = int8_t(int((byte >> 4u) & 0xFu) - 8);
        } else if (p.codec == MG_CODEC_HAD_INT6 || p.codec == MG_CODEC_ROUTER_SUBSPACE_6B) {
          uint u12 = mg_unpack_u12((const device uint*)(w_data + blk * 48ul), lane);
          qa = int8_t(int(u12 & 63u) - 31);
          qb = int8_t(int((u12 >> 6u) & 63u) - 31);
        } else {
          const device int8_t* p8 = (const device int8_t*)(w_data + blk * 64ul);
          qa = p8[lane * 2u];
          qb = p8[lane * 2u + 1u];
        }
        sm_w[r * 64u + lane * 2u] = qa;
        sm_w[r * 64u + lane * 2u + 1u] = qb;
      } else {
        if (lane == 0u) sm_sw[r] = 0.0f;
        sm_w[r * 64u + lane * 2u] = 0;
        sm_w[r * 64u + lane * 2u + 1u] = 0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (in_b) {
      auto ta = a_slice(int(kb * 64u));
      auto tb = b_slice();
      op.run(ta, tb, tile_i);
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) {
        auto idx = tile_i.get_multidimensional_index(i);
        acc_f[i] += float(tile_i[i]) * sm_sw[sg_c + uint(idx[0])];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (in_b) {
    MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) {
      if (acc_f.is_valid_element(i)) {
        auto idx = acc_f.get_multidimensional_index(i);
        uint r_loc = sg_r + uint(idx[1]);
        uint r_glob = row_tg + r_loc;
        uint c_glob = col_tg + sg_c + uint(idx[0]);
        if (r_glob < M && c_glob < N) {
          float val = acc_f[i] * sm_sx[r_loc];
          mg_apply_out_epilogue(
              Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
              val, p.accum_out, p.softcap, p.out_dtype);
        }
      }
    }
  }
}

template <typename XT>
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_gemm_sram_f16_impl(
    const device XT* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale [[buffer(2)]],
    const device uchar* w_meta [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 64u;
  const uint col_tg = group.y * 64u;
  if (row_tg >= M || col_tg >= N) return;

  threadgroup half sm_w[64 * 64];
  threadgroup float sm_lut16[16];
  threadgroup half4 sm_rvq[4 * 256];

  const bool is_lut = (p.codec == MG_CODEC_LUT4_16 || p.codec == MG_CODEC_TURBOQUANT_4B);
  const bool is_rvq = (p.codec == MG_CODEC_RVQ_27B);
  if (is_lut && tid < 16u) {
    sm_lut16[tid] = ((const device float*)w_meta)[tid];
  }
  if (is_rvq) {
    const device half4* cb = (const device half4*)w_meta;
    for (uint j = tid; j < 1024u; j += 128u) {
      sm_rvq[j] = cb[j];
    }
  }
  if (is_lut || is_rvq) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const uint row = row_tg + sg_r;
  const uint col = col_tg + sg_c;
  const bool in_b = (row < M && col < N);

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_x_t = metal::tensor<device XT, ext_t, metal::tensor_inline>;
  using tg_h_t = metal::tensor<threadgroup half, ext_t, metal::tensor_inline>;

  dev_x_t tA((device XT*)X, ext_t(int(K), int(M)), str_t{1, int(K)});
  tg_h_t tB(sm_w, ext_t(64, 64), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.template slice<64, 32>(k, in_b ? int(row) : 0); };
  auto b_slice = [&]() { return tB.template slice<64, 32>(0, int(sg_c)); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_f = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
  MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) acc_f[i] = 0.0f;

  const uint kb_total = (K + 63u) >> 6u;
  for (uint kb = 0u; kb < kb_total; kb++) {
    for (uint r = sg; r < 64u; r += 4u) {
      uint n = col_tg + r;
      float wa = 0.0f, wb = 0.0f;
      if (n < N) {
        mg_decompress_pair_f32(
            w_data, w_scale, w_meta, sm_lut16, sm_rvq,
            is_lut, is_rvq, p.codec, p.flags,
            n, kb, kb_total, K, lane, wa, wb);
      }
      sm_w[r * 64u + lane * 2u] = half(wa);
      sm_w[r * 64u + lane * 2u + 1u] = half(wb);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (in_b) {
      auto ta = a_slice(int(kb * 64u));
      auto tb = b_slice();
      op.run(ta, tb, acc_f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (in_b) {
    MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) {
      if (acc_f.is_valid_element(i)) {
        auto idx = acc_f.get_multidimensional_index(i);
        uint r_glob = row + uint(idx[1]);
        uint c_glob = col + uint(idx[0]);
        if (r_glob < M && c_glob < N) {
          mg_apply_out_epilogue(
              Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
              acc_f[i], p.accum_out, p.softcap, p.out_dtype);
        }
      }
    }
  }
}

template [[host_name("mg_wcodec_gemm_sram_f16_mpp")]] [[kernel]]
void mg_wcodec_gemm_sram_f16_impl<half>(
    const device half*, const device uchar*, const device uchar*, const device uchar*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint, uint2);

template [[host_name("mg_wcodec_gemm_sram_bf16_mpp")]] [[kernel]]
void mg_wcodec_gemm_sram_f16_impl<bfloat>(
    const device bfloat*, const device uchar*, const device uchar*, const device uchar*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint, uint2);

// ============================================================================
// 7. Zero-SRAM SIMD-Shuffle Register-Streaming GEMV (M <= 8, ALL codecs)
//    Grid: (ceil(N / sg_per_tg), 1, 1), Threadgroup: (128 or 256, 1, 1)
// ============================================================================

[[kernel]] void mg_wcodec_gemv_small_m(
    const device uchar* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device uchar* w_data [[buffer(2)]],
    const device uchar* w_scale [[buffer(3)]],
    const device uchar* w_meta [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    constant MgWcodecGemmParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]]) {
  const uint n = tg.x * sg_per_tg + sg;
  const uint m0 = tg.y * 8u;
  if (n >= p.N || m0 >= p.M) return;

  const uint M = min(p.M - m0, 8u);
  const uint K = p.K;
  const uint kb_total = (K + 63u) >> 6u;
  const bool rot_x = (p.flags & MG_GEMM_ROTATE_X) != 0u;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint kb = 0u; kb < kb_total; kb++) {
    float wa = 0.0f, wb = 0.0f;
    mg_decompress_pair_f32(
        w_data, w_scale, w_meta, nullptr, nullptr,
        false, false, p.codec, p.flags,
        n, kb, kb_total, K, lane, wa, wb);
    uint k0 = kb * 64u + lane * 2u;
    for (uint m = 0u; m < M; m++) {
      ulong xbase = ulong(m0 + m) * ulong(K);
      float xa = (k0 < K) ? mg_load_typed(X, xbase + k0, p.x_dtype) : 0.0f;
      float xb = (k0 + 1u < K) ? mg_load_typed(X, xbase + k0 + 1u, p.x_dtype) : 0.0f;
      if (rot_x) {
        mg_rad_fwht64_simd(xa, xb, lane, true, false);
      }
      acc[m] += xa * wa + xb * wb;
    }
  }

  for (uint m = 0u; m < M; m++) {
    float s = simd_sum(acc[m]);
    if (p.x_dtype == 3u) s *= SX[m0 + m];
    if (lane == 0u) {
      mg_apply_out_epilogue(
          Y, ulong(m0 + m) * ulong(p.N) + ulong(n),
          s, p.accum_out, p.softcap, p.out_dtype);
    }
  }
}

// ============================================================================
// 8. Indirect-Dispatch Ragged MoE Pipeline (128..512 experts, zero CPU sync!)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_moe_route_topk_compact(
    const device uchar* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* expert_counts [[buffer(2)]],
    device uint* expert_offsets [[buffer(3)]],
    device uint* sorted_tok_idx [[buffer(4)]],
    device float* sorted_weights [[buffer(5)]],
    device uint* tok_experts [[buffer(6)]],
    device float* tok_weights [[buffer(7)]],
    device uint* tok_to_slot [[buffer(8)]],
    device MgMoeWorkTile* work_tiles [[buffer(9)]],
    device MgIndirectDispatchArgs* indirect_args [[buffer(10)]],
    constant MgMoeRouteParams& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint tg_counts[512];
  threadgroup atomic_uint tg_cursors[512];
  threadgroup uint tg_offsets[512];
  threadgroup uint tg_tile_off[512];

  const uint E = min(p.E, 512u);
  const uint top_k = min(p.top_k, min(E, 16u));
  const uint bm = (p.bm_tile > 0u) ? p.bm_tile : 64u;
  const bool has_bias = (p.flags & MG_MOE_ROUTE_HAS_BIAS) != 0u;
  const bool renorm = (p.flags & MG_MOE_ROUTE_RENORM_TOPK) != 0u;
  const uint lg_dt = (p.flags & MG_MOE_ROUTE_IN_BF16) ? 0u : 2u;

  for (uint e = tid; e < E; e += 256u) {
    atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_chunks = (E + 31u) >> 5u;
  for (uint t = sg; t < p.M; t += 8u) {
    float lg[16];
    float prob[16];
    float sel[16];
    ulong row_off = ulong(t) * ulong(E);
    float lmax = -1e30f;

    for (uint r = 0u; r < n_chunks; r++) {
      uint e = r * 32u + lane;
      float v = -1e30f;
      if (e < E) {
        float raw = mg_load_typed(logits, row_off + e, lg_dt);
        v = mg_is_finite_f32(raw) ? clamp(raw, -1e10f, 1e10f) : -1e10f;
      }
      lg[r] = v;
      lmax = max(lmax, v);
    }

    if (p.router_mode == 0u) {
      float gmax = simd_max(lmax);
      float lsum = 0.0f;
      for (uint r = 0u; r < n_chunks; r++) {
        uint e = r * 32u + lane;
        float ev = (e < E) ? exp(lg[r] - gmax) : 0.0f;
        prob[r] = ev;
        lsum += ev;
      }
      float inv_sum = 1.0f / max(simd_sum(lsum), 1e-12f);
      for (uint r = 0u; r < n_chunks; r++) {
        uint e = r * 32u + lane;
        prob[r] *= inv_sum;
        float bv = (e < E && has_bias) ? mg_sanitize_f32(bias[e]) : 0.0f;
        sel[r] = (e < E) ? (prob[r] + bv) : -INFINITY;
      }
    } else {
      for (uint r = 0u; r < n_chunks; r++) {
        uint e = r * 32u + lane;
        float pv = (e < E) ? (1.0f / (1.0f + exp(-clamp(lg[r], -20.0f, 20.0f)))) : 0.0f;
        prob[r] = pv;
        float bv = (e < E && has_bias) ? mg_sanitize_f32(bias[e]) : 0.0f;
        sel[r] = (e < E) ? (pv + bv) : -INFINITY;
      }
    }

    uint picked_e[16];
    float picked_w[16];
    float w_sum = 0.0f;

    for (uint k = 0u; k < top_k; k++) {
      float best_s = -INFINITY;
      uint best_e = 0xFFFFFFFFu;
      uint best_r = 0u;
      for (uint r = 0u; r < n_chunks; r++) {
        uint e = r * 32u + lane;
        if (e < E && sel[r] > best_s) {
          best_s = sel[r];
          best_e = e;
          best_r = r;
        }
      }
      float gmax_s = simd_max(best_s);
      uint cand_e = (best_s == gmax_s) ? best_e : 0xFFFFFFFFu;
      uint win_e = simd_min(cand_e);
      float win_p_loc = (best_e == win_e) ? prob[best_r] : 0.0f;
      float win_p = (win_e < E) ? simd_shuffle(win_p_loc, ushort(win_e & 31u)) : 0.0f;
      if (best_e == win_e) {
        sel[best_r] = -INFINITY;
      }
      if (win_e >= E) {
        win_e = k;
        win_p = 0.0f;
      }
      picked_e[k] = win_e;
      picked_w[k] = win_p;
      w_sum += win_p;
    }

    if (lane == 0u) {
      float scale = (renorm ? (1.0f / max(w_sum, 1e-8f)) : 1.0f) * p.route_scale;
      ulong base = ulong(t) * ulong(top_k);
      for (uint k = 0u; k < top_k; k++) {
        uint e = picked_e[k];
        tok_experts[base + k] = e;
        tok_weights[base + k] = picked_w[k] * scale;
        atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    uint carry_tok = 0u;
    uint carry_tile = 0u;
    for (uint base = 0u; base < E; base += 32u) {
      uint e = base + lane;
      uint c = (e < E) ? atomic_load_explicit(&tg_counts[e], memory_order_relaxed) : 0u;
      uint tcnt = (c + bm - 1u) / bm;
      uint p_tok = simd_prefix_exclusive_sum(c);
      uint p_tile = simd_prefix_exclusive_sum(tcnt);
      if (e < E) {
        tg_offsets[e] = carry_tok + p_tok;
        tg_tile_off[e] = carry_tile + p_tile;
        expert_counts[e] = c;
        expert_offsets[e] = carry_tok + p_tok;
        atomic_store_explicit(&tg_cursors[e], carry_tok + p_tok, memory_order_relaxed);
      }
      carry_tok += simd_sum(c);
      carry_tile += simd_sum(tcnt);
    }
    if (lane == 0u) {
      expert_offsets[E] = carry_tok;
      indirect_args[0] = { carry_tile, p.n_tiles_0, 1u };
      indirect_args[1] = { carry_tile, p.n_tiles_1, 1u };
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < E; e += 256u) {
    uint c = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
    if (c == 0u) continue;
    uint off = tg_offsets[e];
    uint toff = tg_tile_off[e];
    uint nmt = (c + bm - 1u) / bm;
    for (uint mt = 0u; mt < nmt; mt++) {
      uint m0 = off + mt * bm;
      uint mc = min(bm, c - mt * bm);
      work_tiles[toff + mt] = { e, m0, mc, 0u };
    }
  }

  uint total_pairs = p.M * top_k;
  for (uint idx = tid; idx < total_pairs; idx += 256u) {
    uint e = tok_experts[idx];
    float w = tok_weights[idx];
    uint slot = atomic_fetch_add_explicit(&tg_cursors[e], 1u, memory_order_relaxed);
    sorted_tok_idx[slot] = idx / top_k;
    sorted_weights[slot] = w;
    tok_to_slot[idx] = slot;
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_moe_grouped_wcodec_indirect(
    const device uchar* X [[buffer(0)]],
    const device uint* sorted_tok_idx [[buffer(1)]],
    const device MgMoeWorkTile* work_tiles [[buffer(2)]],
    const device uchar* w_data_all [[buffer(3)]],
    const device uchar* w_scale_all [[buffer(4)]],
    const device uchar* w_meta_all [[buffer(5)]],
    device uchar* Y [[buffer(6)]],
    constant MgMoeGemmParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const MgMoeWorkTile wt = work_tiles[group.x];
  const uint e = wt.expert_id;
  const uint m_start = wt.m_start;
  const uint m_count = wt.m_count;
  const uint N = p.N;
  const uint K = p.K;
  const uint col_tg = (wt.n_tile_base + group.y) * 64u;
  if (m_count == 0u || col_tg >= N) return;

  threadgroup half sm_x[64 * 64];
  threadgroup half sm_w[64 * 64];
  threadgroup uint sm_tok[64];
  threadgroup float sm_lut16[16];

  const bool gather_x = (p.flags & MG_MOE_GATHER_X) != 0u;
  const bool rot_x = (p.flags & MG_MOE_ROTATE_X) != 0u;
  const bool fused_swiglu = (p.flags & MG_MOE_FUSED_SWIGLU) != 0u;
  const bool fused_geglu = (p.flags & MG_MOE_FUSED_GEGLU) != 0u;
  const bool fused_act = fused_swiglu || fused_geglu;
  const uint accum_out = (p.flags & MG_MOE_ACCUM_OUT) ? 1u : 0u;
  const uint gemm_flags = ((p.flags & MG_MOE_NVFP4_GLOBAL_SCALE) ? MG_GEMM_NVFP4_GLOBAL_SCALE : 0u) |
                          ((p.flags & MG_MOE_NVFP4_DEFAULT_SCALE) ? MG_GEMM_NVFP4_DEFAULT_SCALE : 0u);
  const bool is_lut = (p.codec == MG_CODEC_LUT4_16 || p.codec == MG_CODEC_TURBOQUANT_4B);

  const device uchar* w_data = w_data_all + ulong(e) * p.expert_w_data_stride;
  const device uchar* w_scale = w_scale_all + ulong(e) * p.expert_w_scale_stride;
  const device uchar* w_meta = w_meta_all + ulong(e) * p.expert_w_meta_stride;

  if (tid < 64u) {
    sm_tok[tid] = (tid < m_count) ? (gather_x ? sorted_tok_idx[m_start + tid] : (m_start + tid)) : 0u;
  }
  if (is_lut && tid < 16u) {
    sm_lut16[tid] = ((const device float*)w_meta)[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const bool in_b = (sg_r < m_count) && ((col_tg + sg_c) < N);

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using tg_h_t = metal::tensor<threadgroup half, ext_t, metal::tensor_inline>;

  tg_h_t tX(sm_x, ext_t(64, 64), str_t{1, 64});
  tg_h_t tW(sm_w, ext_t(64, 64), str_t{1, 64});
  auto x_slice = [&]() { return tX.slice<64, 32>(0, int(sg_r)); };
  auto w_slice = [&]() { return tW.slice<64, 32>(0, int(sg_c)); };
  using x_t = decltype(x_slice());
  using w_t = decltype(w_slice());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_gate = op.get_destination_cooperative_tensor<x_t, w_t, float>();
  auto acc_up = op.get_destination_cooperative_tensor<x_t, w_t, float>();
  MG_UNROLL for (uint16_t i = 0; i < acc_gate.get_capacity(); i++) {
    acc_gate[i] = 0.0f;
    acc_up[i] = 0.0f;
  }

  const uint kb_total = (K + 63u) >> 6u;
  for (uint kb = 0u; kb < kb_total; kb++) {
    uint k0 = kb * 64u + lane * 2u;
    for (uint r = sg; r < 64u; r += 4u) {
      float xa = 0.0f, xb = 0.0f;
      if (r < m_count) {
        ulong xbase = ulong(sm_tok[r]) * ulong(K);
        xa = (k0 < K) ? mg_load_typed(X, xbase + k0, p.x_dtype) : 0.0f;
        xb = (k0 + 1u < K) ? mg_load_typed(X, xbase + k0 + 1u, p.x_dtype) : 0.0f;
        if (rot_x) {
          mg_rad_fwht64_simd(xa, xb, lane, true, false);
        }
      }
      sm_x[r * 64u + lane * 2u] = half(xa);
      sm_x[r * 64u + lane * 2u + 1u] = half(xb);
    }

    for (uint r = sg; r < 64u; r += 4u) {
      uint n = col_tg + r;
      float wa = 0.0f, wb = 0.0f;
      if (n < N) {
        mg_decompress_pair_f32(
            w_data, w_scale, w_meta, sm_lut16, nullptr,
            is_lut, false, p.codec, gemm_flags,
            n, kb, kb_total, K, lane, wa, wb);
      }
      sm_w[r * 64u + lane * 2u] = half(wa);
      sm_w[r * 64u + lane * 2u + 1u] = half(wb);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (in_b) {
      auto tx = x_slice();
      auto tw = w_slice();
      op.run(tx, tw, acc_gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (fused_act) {
      for (uint r = sg; r < 64u; r += 4u) {
        uint n = col_tg + r;
        float wa = 0.0f, wb = 0.0f;
        if (n < N) {
          mg_decompress_pair_f32(
              w_data, w_scale, w_meta, sm_lut16, nullptr,
              is_lut, false, p.codec, gemm_flags,
              N + n, kb, kb_total, K, lane, wa, wb);
        }
        sm_w[r * 64u + lane * 2u] = half(wa);
        sm_w[r * 64u + lane * 2u + 1u] = half(wb);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (in_b) {
        auto tx = x_slice();
        auto tw = w_slice();
        op.run(tx, tw, acc_up);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (in_b) {
    MG_UNROLL for (uint16_t i = 0; i < acc_gate.get_capacity(); i++) {
      if (acc_gate.is_valid_element(i)) {
        auto idx = acc_gate.get_multidimensional_index(i);
        uint m_loc = sg_r + uint(idx[1]);
        uint c_glob = col_tg + sg_c + uint(idx[0]);
        if (m_loc < m_count && c_glob < N) {
          ulong dst = ulong(m_start + m_loc) * ulong(N) + ulong(c_glob);
          if (fused_act) {
            float g = acc_gate[i];
            float u = acc_up[i];
            float sig_g = 1.0f / (1.0f + exp(-g));
            if (p.gate_softcap > 0.0f) g = p.gate_softcap * mg_tanh_safe(g / p.gate_softcap);
            if (p.up_softcap > 0.0f) u = p.up_softcap * mg_tanh_safe(u / p.up_softcap);
            float act = fused_geglu ? mg_gelu_approx(g) : (g * sig_g);
            float val = act * u;
            if (accum_out != 0u) val += mg_load_typed(Y, dst, p.out_dtype);
            mg_store_typed(Y, dst, val, p.out_dtype);
          } else {
            mg_apply_out_epilogue(Y, dst, acc_gate[i], accum_out, p.gate_softcap, p.out_dtype);
          }
        }
      }
    }
  }
}

constant float kMgFp4E2m1Lut[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float mg_nvfp4_dot16_bf16(uint2 w16, const device vec<bfloat, 4>* xp4) {
  float4 x0 = float4(xp4[0]);
  float4 x1 = float4(xp4[1]);
  float4 x2 = float4(xp4[2]);
  float4 x3 = float4(xp4[3]);
  uint wlo = w16.x;
  uint whi = w16.y;
  float4 f0 = float4(kMgFp4E2m1Lut[wlo & 15u], kMgFp4E2m1Lut[(wlo >> 4u) & 15u],
                     kMgFp4E2m1Lut[(wlo >> 8u) & 15u], kMgFp4E2m1Lut[(wlo >> 12u) & 15u]);
  float4 f1 = float4(kMgFp4E2m1Lut[(wlo >> 16u) & 15u], kMgFp4E2m1Lut[(wlo >> 20u) & 15u],
                     kMgFp4E2m1Lut[(wlo >> 24u) & 15u], kMgFp4E2m1Lut[(wlo >> 28u) & 15u]);
  float4 f2 = float4(kMgFp4E2m1Lut[whi & 15u], kMgFp4E2m1Lut[(whi >> 4u) & 15u],
                     kMgFp4E2m1Lut[(whi >> 8u) & 15u], kMgFp4E2m1Lut[(whi >> 12u) & 15u]);
  float4 f3 = float4(kMgFp4E2m1Lut[(whi >> 16u) & 15u], kMgFp4E2m1Lut[(whi >> 20u) & 15u],
                     kMgFp4E2m1Lut[(whi >> 24u) & 15u], kMgFp4E2m1Lut[(whi >> 28u) & 15u]);
  return dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3);
}

inline float mg_sub16_sum(float v) {
  v += simd_shuffle_xor(v, ushort(8u));
  v += simd_shuffle_xor(v, ushort(4u));
  v += simd_shuffle_xor(v, ushort(2u));
  v += simd_shuffle_xor(v, ushort(1u));
  return v;
}

template <typename T>
inline void mg_wc_sys_write(device uchar* p, ulong idx, T v) {
  ((volatile coherent(system) device T*)p)[idx] = v;
}
inline void mg_wc_sys_fence() {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
}
inline void mg_wc_ring_pub(device ulong* db, uint slot, ulong seq) {
  mg_wc_sys_fence();
  ((volatile coherent(system) device ulong*)db)[ulong(slot) * 8ul] = seq;
  mg_wc_sys_fence();
}

// Lightweight small-batch (M <= 16) Top-K selection only (ZERO dead compaction/prefix-sum/indirect-args!).
// Paired with high-occupancy multi-TG tiled_rows router GEMV so router streams at full DRAM bandwidth!
// Grid: (M, 1, 1), TG: (32, 1, 1).
[[kernel]] void mg_moe_route_topk_fast(
    const device bfloat* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* tok_experts [[buffer(2)]],
    device float* tok_weights [[buffer(3)]],
    constant MgMoeRouteParams& p [[buffer(4)]],
    uint tok [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tok >= p.M) return;
  const uint E = min(p.E, 512u);
  const uint top_k = min(p.top_k, 16u);
  const bool has_bias = (p.flags & MG_MOE_ROUTE_HAS_BIAS) != 0u;
  const bool renorm = (p.flags & MG_MOE_ROUTE_RENORM_TOPK) != 0u;
  const uint n_chunks = (E + 31u) >> 5u;
  const ulong row_off = ulong(tok) * ulong(E);

  float lg[16];
  float prob[16];
  float sel[16];
  float lmax = -1e30f;

  for (uint r = 0u; r < n_chunks; r++) {
    uint e = r * 32u + lane;
    float v = -1e30f;
    if (e < E) {
      float raw = float(logits[row_off + e]);
      v = mg_is_finite_f32(raw) ? clamp(raw, -1e10f, 1e10f) : -1e10f;
    }
    lg[r] = v;
    lmax = max(lmax, v);
  }

  if (p.router_mode == 0u) {
    float gmax = simd_max(lmax);
    float lsum = 0.0f;
    for (uint r = 0u; r < n_chunks; r++) {
      uint e = r * 32u + lane;
      float ev = (e < E) ? exp(lg[r] - gmax) : 0.0f;
      prob[r] = ev;
      lsum += ev;
    }
    float inv_sum = 1.0f / max(simd_sum(lsum), 1e-12f);
    for (uint r = 0u; r < n_chunks; r++) {
      uint e = r * 32u + lane;
      prob[r] *= inv_sum;
      float bv = (e < E && has_bias) ? mg_sanitize_f32(bias[e]) : 0.0f;
      sel[r] = (e < E) ? (prob[r] + bv) : -INFINITY;
    }
  } else {
    for (uint r = 0u; r < n_chunks; r++) {
      uint e = r * 32u + lane;
      float pv = (e < E) ? (1.0f / (1.0f + exp(-clamp(lg[r], -20.0f, 20.0f)))) : 0.0f;
      prob[r] = pv;
      float bv = (e < E && has_bias) ? mg_sanitize_f32(bias[e]) : 0.0f;
      sel[r] = (e < E) ? (pv + bv) : -INFINITY;
    }
  }

  uint picked_e[16];
  float picked_w[16];
  float w_sum = 0.0f;
  for (uint k = 0u; k < top_k; k++) {
    float best_s = -INFINITY;
    uint best_e = 0xFFFFFFFFu;
    uint best_r = 0u;
    for (uint r = 0u; r < n_chunks; r++) {
      uint e = r * 32u + lane;
      if (e < E && sel[r] > best_s) {
        best_s = sel[r];
        best_e = e;
        best_r = r;
      }
    }
    float gmax_s = simd_max(best_s);
    uint cand_e = (best_s == gmax_s) ? best_e : 0xFFFFFFFFu;
    uint win_e = simd_min(cand_e);
    float win_p_loc = (best_e == win_e) ? prob[best_r] : 0.0f;
    float win_p = (win_e < E) ? simd_shuffle(win_p_loc, ushort(win_e & 31u)) : 0.0f;
    if (best_e == win_e) sel[best_r] = -INFINITY;
    if (win_e >= E) { win_e = k; win_p = 0.0f; }
    picked_e[k] = win_e;
    picked_w[k] = win_p;
    w_sum += win_p;
  }

  if (lane == 0u) {
    float scale = (renorm ? (1.0f / max(w_sum, 1e-8f)) : 1.0f) * p.route_scale;
    ulong base = ulong(tok) * ulong(top_k);
    for (uint k = 0u; k < top_k; k++) {
      tok_experts[base + k] = picked_e[k];
      tok_weights[base + k] = picked_w[k] * scale;
    }
  }
}

// High-occupancy fused multi-TG router GEMV + atomic-last-TG top-k for M==1!
// Eliminates the separate Stage-1 launch and full-GPU barrier completely.
// Grid: (E/2, 1, 1), TG: (128, 1, 1) (4 simdgroups = 2 rows/TG, 2 simdgroups K-split per row)
[[kernel]] void mg_moe_route_gemv_topk_multi(
    const device bfloat* x          [[buffer(0)]], // [1, D]
    const device bfloat* router_w   [[buffer(1)]], // [E, D]
    const device float* bias        [[buffer(2)]], // [E]
    volatile coherent(system) device float* logits_f32 [[buffer(3)]], // [E] scratch
    device uint* tok_experts        [[buffer(4)]], // [top_k]
    device float* tok_weights       [[buffer(5)]], // [top_k]
    device atomic_uint* done_cnt    [[buffer(6)]], // [1]
    constant MgMoeRouteParams& p    [[buffer(7)]],
    constant uint& D                [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint groups                     [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
  const uint E = min(p.E, 512u);
  const uint D4 = D >> 2u;
  const uint row_in_tg = sg >> 1u;
  const uint k_half = sg & 1u;
  const uint e = tg * 2u + row_in_tg;
  threadgroup float red[4];

  if (e < E) {
    const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(x);
    const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(router_w + ulong(e) * D);
    float acc = 0.0f;
    for (uint k4 = k_half * 32u + lane; k4 < D4; k4 += 64u) {
      acc += dot(float4(x4[k4]), float4(w4[k4]));
    }
    float s = simd_sum(acc);
    if (lane == 0u) red[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint e0 = tg * 2u;
    if (e0 < E) logits_f32[e0] = red[0] + red[1];
    if (e0 + 1u < E) logits_f32[e0 + 1u] = red[2] + red[3];
  }
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
  threadgroup_barrier(mem_flags::mem_device);
  threadgroup bool is_last;
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
    is_last = (atomic_fetch_add_explicit(done_cnt, 1u, memory_order_relaxed) == groups - 1u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!is_last) return;
  if (tid == 0u) atomic_store_explicit(done_cnt, 0u, memory_order_relaxed);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));

  if (sg == 0u) {
    const uint top_k = min(p.top_k, 16u);
    const bool has_bias = (p.flags & MG_MOE_ROUTE_HAS_BIAS) != 0u;
    const bool renorm = (p.flags & MG_MOE_ROUTE_RENORM_TOPK) != 0u;
    const uint n_chunks = (E + 31u) >> 5u;

    float lg[16], prob[16], sel[16];
    float lmax = -1e30f;
    for (uint r = 0u; r < n_chunks; r++) {
      uint ee = r * 32u + lane;
      float v = -1e30f;
      if (ee < E) {
        float raw = logits_f32[ee];
        v = mg_is_finite_f32(raw) ? clamp(raw, -1e10f, 1e10f) : -1e10f;
      }
      lg[r] = v;
      lmax = max(lmax, v);
    }
    if (p.router_mode == 0u) {
      float gmax = simd_max(lmax);
      float lsum = 0.0f;
      for (uint r = 0u; r < n_chunks; r++) {
        uint ee = r * 32u + lane;
        float ev = (ee < E) ? exp(lg[r] - gmax) : 0.0f;
        prob[r] = ev;
        lsum += ev;
      }
      float inv_sum = 1.0f / max(simd_sum(lsum), 1e-12f);
      for (uint r = 0u; r < n_chunks; r++) {
        uint ee = r * 32u + lane;
        prob[r] *= inv_sum;
        float bv = (ee < E && has_bias) ? mg_sanitize_f32(bias[ee]) : 0.0f;
        sel[r] = (ee < E) ? (prob[r] + bv) : -INFINITY;
      }
    } else {
      for (uint r = 0u; r < n_chunks; r++) {
        uint ee = r * 32u + lane;
        float pv = (ee < E) ? (1.0f / (1.0f + exp(-clamp(lg[r], -20.0f, 20.0f)))) : 0.0f;
        prob[r] = pv;
        float bv = (ee < E && has_bias) ? mg_sanitize_f32(bias[ee]) : 0.0f;
        sel[r] = (ee < E) ? (pv + bv) : -INFINITY;
      }
    }
    uint picked_e[16];
    float picked_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < top_k; k++) {
      float best_s = -INFINITY;
      uint best_e = 0xFFFFFFFFu;
      uint best_r = 0u;
      for (uint r = 0u; r < n_chunks; r++) {
        uint ee = r * 32u + lane;
        if (ee < E && sel[r] > best_s) {
          best_s = sel[r]; best_e = ee; best_r = r;
        }
      }
      float gmax_s = simd_max(best_s);
      uint cand_e = (best_s == gmax_s) ? best_e : 0xFFFFFFFFu;
      uint win_e = simd_min(cand_e);
      float win_p_loc = (best_e == win_e) ? prob[best_r] : 0.0f;
      float win_p = (win_e < E) ? simd_shuffle(win_p_loc, ushort(win_e & 31u)) : 0.0f;
      if (best_e == win_e) sel[best_r] = -INFINITY;
      if (win_e >= E) { win_e = k; win_p = 0.0f; }
      picked_e[k] = win_e;
      picked_w[k] = win_p;
      w_sum += win_p;
    }
    if (lane == 0u) {
      float scale = (renorm ? (1.0f / max(w_sum, 1e-8f)) : 1.0f) * p.route_scale;
      for (uint k = 0u; k < top_k; k++) {
        tok_experts[k] = picked_e[k];
        tok_weights[k] = picked_w[k] * scale;
      }
    }
  }
}

// Orthogonal Codec x PublishEpilogue traits for MoE decode (eliminates NVFP4/MXFP8 x store/publish copy-paste)
inline float mg_mxfp8_dot4_bf16(uchar4 w4, vec<bfloat, 4> x4) {
  float4 x = float4(x4);
  float4 w = float4(mg_e4m3_decode(w4.x), mg_e4m3_decode(w4.y),
                    mg_e4m3_decode(w4.z), mg_e4m3_decode(w4.w));
  return dot(x, w);
}

inline bfloat mg_moe_swiglu_bf16(float g, float u, constant MgMoeGemmParams& p) {
  float sig_g = 1.0f / (1.0f + exp(-g));
  if (p.gate_softcap > 0.0f) g = p.gate_softcap * mg_tanh_safe(g / p.gate_softcap);
  if (p.up_softcap > 0.0f) u = p.up_softcap * mg_tanh_safe(u / p.up_softcap);
  return bfloat((g * sig_g) * u);
}

inline void mg_wc_epilogue_barrier_pub(
    device ulong* db,
    device atomic_uint* done,
    constant uint* pub_cfg,
    uint tid,
    uint tot_groups) {
  const uint wmode = pub_cfg[3];
  const bool direct_push = (wmode & 0x8000u) != 0u;
  if (!direct_push && wmode >= 3u) return;
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    mg_wc_sys_fence();
    if (atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == (tot_groups - 1u)) {
      atomic_store_explicit(done, 0u, memory_order_relaxed);
      if (direct_push) {
        const uint cnt = pub_cfg[0];
        for (uint k = 0u; k < cnt; ++k) {
          const ulong tok = ulong(pub_cfg[5u + k * 3u]) | (ulong(pub_cfg[6u + k * 3u]) << 32);
          ((volatile coherent(system) device ulong*)db)[ulong(pub_cfg[4u + k * 3u])] = tok;
        }
        mg_wc_sys_fence();
      } else {
        ulong seq = ulong(pub_cfg[1]) | (ulong(pub_cfg[2]) << 32);
        ((volatile coherent(system) device ulong*)db)[ulong(pub_cfg[0]) * 8ul] = seq;
        mg_wc_sys_fence();
      }
    }
  }
}

struct MgMoeNvfp4Trait {
  static inline float row_scale(
      const device float* w_meta_all, uint e, uint row, uint flags, ulong meta_stride) {
    return ((flags & MG_MOE_NVFP4_DEFAULT_SCALE) != 0u)
               ? (1.0f / 64.0f)
               : (((flags & MG_MOE_NVFP4_GLOBAL_SCALE) != 0u)
                      ? w_meta_all[ulong(e) * (meta_stride >> 2u)]
                      : w_meta_all[ulong(e) * (meta_stride >> 2u) + row]);
  }
  static inline void dot_pair_16l(
      const device uchar* w_data_all, const device uchar* w_scale_all,
      uint e, uint n, uint N, uint K, ulong d_str, ulong s_str,
      const device vec<bfloat, 4>* x4, uint kl,
      thread float& acc_g, thread float& acc_u) {
    const ulong n_blk16 = ulong(K >> 4u);
    const device uint2* w_base = reinterpret_cast<const device uint2*>(w_data_all + ulong(e) * d_str);
    const device uchar* s_base = w_scale_all + ulong(e) * s_str;
    const device uint2* wg_row = w_base + ulong(n) * n_blk16;
    const device uchar* sg_row = s_base + ulong(n) * n_blk16;
    const device uint2* wu_row = w_base + ulong(N + n) * n_blk16;
    const device uchar* su_row = s_base + ulong(N + n) * n_blk16;
    for (uint blk = kl; blk < uint(n_blk16); blk += 16u) {
      const device vec<bfloat, 4>* xp4 = x4 + (blk << 2u);
      acc_g = fma(mg_nvfp4_dot16_bf16(wg_row[blk], xp4), mg_e4m3_decode(sg_row[blk]), acc_g);
      acc_u = fma(mg_nvfp4_dot16_bf16(wu_row[blk], xp4), mg_e4m3_decode(su_row[blk]), acc_u);
    }
  }
  static inline float dot_row_16l(
      const device uchar* w_data_all, const device uchar* w_scale_all,
      uint e, uint d, uint K, ulong d_str, ulong s_str,
      const device vec<bfloat, 4>* x4, uint kl) {
    const ulong n_blk16 = ulong(K >> 4u);
    const device uint2* wd_row = reinterpret_cast<const device uint2*>(w_data_all + ulong(e) * d_str) + ulong(d) * n_blk16;
    const device uchar* sd_row = w_scale_all + ulong(e) * s_str + ulong(d) * n_blk16;
    float acc = 0.0f;
    for (uint blk = kl; blk < uint(n_blk16); blk += 16u) {
      acc = fma(mg_nvfp4_dot16_bf16(wd_row[blk], x4 + (blk << 2u)), mg_e4m3_decode(sd_row[blk]), acc);
    }
    return acc;
  }
};

struct MgMoeMxfp8Trait {
  static inline float row_scale(
      const device float* w_meta_all, uint e, uint row, uint flags, ulong meta_stride) {
    (void)w_meta_all; (void)e; (void)row; (void)flags; (void)meta_stride;
    return 1.0f;
  }
  static inline void dot_pair_16l(
      const device uchar* w_data_all, const device uchar* w_scale_all,
      uint e, uint n, uint N, uint K, ulong d_str, ulong s_str,
      const device vec<bfloat, 4>* x4, uint kl,
      thread float& acc_g, thread float& acc_u) {
    const ulong row_w_u4 = ulong(K >> 2u);
    const ulong row_s_u8 = ulong(K >> 5u);
    const device uchar4* w_base = (const device uchar4*)(w_data_all + ulong(e) * d_str);
    const device uchar* s_base = w_scale_all + ulong(e) * s_str;
    const device uchar4* wg_row = w_base + ulong(n) * row_w_u4;
    const device uchar* sg_row = s_base + ulong(n) * row_s_u8;
    const device uchar4* wu_row = w_base + ulong(N + n) * row_w_u4;
    const device uchar* su_row = s_base + ulong(N + n) * row_s_u8;
    const uint K4 = K >> 2u;
    for (uint idx4 = kl; idx4 < K4; idx4 += 16u) {
      const uint idx_s = idx4 >> 3u;
      vec<bfloat, 4> xv = x4[idx4];
      acc_g = fma(mg_mxfp8_dot4_bf16(wg_row[idx4], xv), mg_e8m0_decode(sg_row[idx_s]), acc_g);
      acc_u = fma(mg_mxfp8_dot4_bf16(wu_row[idx4], xv), mg_e8m0_decode(su_row[idx_s]), acc_u);
    }
  }
  static inline float dot_row_16l(
      const device uchar* w_data_all, const device uchar* w_scale_all,
      uint e, uint d, uint K, ulong d_str, ulong s_str,
      const device vec<bfloat, 4>* x4, uint kl) {
    const ulong row_w_u4 = ulong(K >> 2u);
    const ulong row_s_u8 = ulong(K >> 5u);
    const device uchar4* wd_row = (const device uchar4*)(w_data_all + ulong(e) * d_str) + ulong(d) * row_w_u4;
    const device uchar* sd_row = w_scale_all + ulong(e) * s_str + ulong(d) * row_s_u8;
    const uint K4 = K >> 2u;
    float acc = 0.0f;
    for (uint idx4 = kl; idx4 < K4; idx4 += 16u) {
      acc = fma(mg_mxfp8_dot4_bf16(wd_row[idx4], x4[idx4]), mg_e8m0_decode(sd_row[idx4 >> 3u]), acc);
    }
    return acc;
  }
};

template <typename Codec>
[[kernel]] void mg_moe_decode_gate_up_swiglu_t(
    const device bfloat* X [[buffer(0)]],
    const device uint* tok_experts [[buffer(1)]],
    const device uchar* w_data_all [[buffer(2)]],
    const device uchar* w_scale_all [[buffer(3)]],
    const device float* w_meta_all [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant MgMoeGemmParams& p [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  const uint sub = lane >> 4u, kl = lane & 15u;
  const uint n = group.x * 8u + sg * 2u + sub;
  const uint slot = group.y, tok = group.z;
  const uint N = p.N, K = p.K;
  if (n >= N) return;
  const uint gslot = tok * top_k + slot;
  const uint e = tok_experts[gslot];
  const float rsc = Codec::row_scale(w_meta_all, e, n, p.flags, p.expert_w_meta_stride);
  const device vec<bfloat, 4>* X_tok4 = reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(tok) * ulong(K));
  float acc_g = 0.0f, acc_u = 0.0f;
  Codec::dot_pair_16l(w_data_all, w_scale_all, e, n, N, K, p.expert_w_data_stride, p.expert_w_scale_stride, X_tok4, kl, acc_g, acc_u);
  float g = mg_sub16_sum(acc_g) * rsc;
  float u = mg_sub16_sum(acc_u) * rsc;
  if (kl == 0u) {
    Y[ulong(gslot) * ulong(N) + ulong(n)] = mg_moe_swiglu_bf16(g, u, p);
  }
}

template <typename Codec>
inline float mg_moe_decode_down_sum(
    const device bfloat* mid_act, const device uint* tok_experts, const device float* tok_weights,
    const device uchar* w_data_all, const device uchar* w_scale_all, const device float* w_meta_all,
    constant MgMoeGemmParams& p, uint top_k, uint tok, uint d, uint kl) {
  const uint K = p.K;
  float y_lane = 0.0f;
  for (uint slot = 0u; slot < top_k; slot++) {
    const uint gslot = tok * top_k + slot;
    const uint e = tok_experts[gslot];
    const float rw = tok_weights[gslot];
    const float rsc = Codec::row_scale(w_meta_all, e, d, p.flags, p.expert_w_meta_stride);
    const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(mid_act + ulong(gslot) * ulong(K));
    float acc = Codec::dot_row_16l(w_data_all, w_scale_all, e, d, K, p.expert_w_data_stride, p.expert_w_scale_stride, x4, kl);
    y_lane = fma(rw * rsc, acc, y_lane);
  }
  return mg_sub16_sum(y_lane);
}

template <typename Codec>
[[kernel]] void mg_moe_decode_down_combine_t(
    const device bfloat* mid_act [[buffer(0)]],
    const device uint* tok_experts [[buffer(1)]],
    const device float* tok_weights [[buffer(2)]],
    const device uchar* w_data_all [[buffer(3)]],
    const device uchar* w_scale_all [[buffer(4)]],
    const device float* w_meta_all [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant MgMoeGemmParams& p [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint sub = lane >> 4u, kl = lane & 15u;
  const uint d = group.x * 8u + sg * 2u + sub, tok = group.y;
  if (d >= p.N) return;
  float y_tot = mg_moe_decode_down_sum<Codec>(mid_act, tok_experts, tok_weights, w_data_all, w_scale_all, w_meta_all, p, top_k, tok, d, kl);
  if (kl == 0u) out[ulong(tok) * ulong(p.N) + ulong(d)] = bfloat(y_tot);
}

template <typename Codec>
[[kernel]] void mg_moe_decode_down_combine_pub_t(
    const device bfloat* mid_act [[buffer(0)]],
    const device uint* tok_experts [[buffer(1)]],
    const device float* tok_weights [[buffer(2)]],
    const device uchar* w_data_all [[buffer(3)]],
    const device uchar* w_scale_all [[buffer(4)]],
    const device float* w_meta_all [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant MgMoeGemmParams& p [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    device uchar* send [[buffer(9)]],
    device ulong* db [[buffer(10)]],
    device atomic_uint* done [[buffer(11)]],
    constant uint* pub_cfg [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]]) {
  const uint sub = lane >> 4u, kl = lane & 15u;
  const uint d = group.x * 8u + sg * 2u + sub, tok = group.y;
  const uint wmode_raw = pub_cfg[3];
  const uint wmode = (wmode_raw == 0x8000u) ? 3u : (wmode_raw & 0x3fffu);
  if (d < p.N) {
    float y_tot = mg_moe_decode_down_sum<Codec>(mid_act, tok_experts, tok_weights, w_data_all, w_scale_all, w_meta_all, p, top_k, tok, d, kl);
    if (kl == 0u) {
      const bfloat v = bfloat(y_tot);
      const ulong at = ulong(tok) * ulong(p.N) + ulong(d);
      if (wmode_raw == 0x8000u) {
        mg_wc_sys_write<bfloat>((device uchar*)out, at, v);
      } else {
        out[at] = v;
        if (wmode == 1u) mg_wc_sys_write<float>(send, at, float(v));
        else if (wmode < 3u) mg_wc_sys_write<bfloat>(send, at, v);
      }
    }
  }
  mg_wc_epilogue_barrier_pub(db, done, pub_cfg, tid, groups.x * groups.y);
}

template [[host_name("mg_moe_decode_nvfp4_gate_up_swiglu")]] [[kernel]] void mg_moe_decode_gate_up_swiglu_t<MgMoeNvfp4Trait>(
    const device bfloat*, const device uint*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, constant uint&, uint, uint, uint3);
template [[host_name("mg_moe_decode_mxfp8_gate_up_swiglu")]] [[kernel]] void mg_moe_decode_gate_up_swiglu_t<MgMoeMxfp8Trait>(
    const device bfloat*, const device uint*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, constant uint&, uint, uint, uint3);
template [[host_name("mg_moe_decode_nvfp4_down_combine")]] [[kernel]] void mg_moe_decode_down_combine_t<MgMoeNvfp4Trait>(
    const device bfloat*, const device uint*, const device float*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, constant uint&, uint, uint, uint2);
template [[host_name("mg_moe_decode_mxfp8_down_combine")]] [[kernel]] void mg_moe_decode_down_combine_t<MgMoeMxfp8Trait>(
    const device bfloat*, const device uint*, const device float*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, constant uint&, uint, uint, uint2);
template [[host_name("mg_moe_decode_nvfp4_down_combine_publish")]] [[kernel]] void mg_moe_decode_down_combine_pub_t<MgMoeNvfp4Trait>(
    const device bfloat*, const device uint*, const device float*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, constant uint&, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint, uint, uint, uint2, uint2);
template [[host_name("mg_moe_decode_mxfp8_down_combine_publish")]] [[kernel]] void mg_moe_decode_down_combine_pub_t<MgMoeMxfp8Trait>(
    const device bfloat*, const device uint*, const device float*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, constant uint&, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint, uint, uint, uint2, uint2);

[[kernel]] void mg_moe_decode_gate_up_swiglu(
    const device uchar* X [[buffer(0)]],
    const device uint* tok_experts [[buffer(1)]],
    const device uchar* w_data_all [[buffer(2)]],
    const device uchar* w_scale_all [[buffer(3)]],
    const device uchar* w_meta_all [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    constant MgMoeGemmParams& p [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
  const uint n = group.x * 4u + sg;
  const uint slot = group.y;
  const uint tok = group.z;
  const uint N = p.N;
  const uint K = p.K;
  if (n >= N) return;

  const uint gslot = tok * top_k + slot;
  const uint e = tok_experts[gslot];
  const bool rot_x = (p.flags & MG_MOE_ROTATE_X) != 0u;
  const bool fused_geglu = (p.flags & MG_MOE_FUSED_GEGLU) != 0u;
  const uint gemm_flags = ((p.flags & MG_MOE_NVFP4_GLOBAL_SCALE) ? MG_GEMM_NVFP4_GLOBAL_SCALE : 0u) |
                          ((p.flags & MG_MOE_NVFP4_DEFAULT_SCALE) ? MG_GEMM_NVFP4_DEFAULT_SCALE : 0u);
  const device uchar* w_data = w_data_all + ulong(e) * p.expert_w_data_stride;
  const device uchar* w_scale = w_scale_all + ulong(e) * p.expert_w_scale_stride;
  const device uchar* w_meta = w_meta_all + ulong(e) * p.expert_w_meta_stride;
  const ulong x_tok_off = ulong(tok) * ulong(K);

  const uint kb_total = (K + 63u) >> 6u;
  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (uint kb = 0u; kb < kb_total; kb++) {
    const uint k0 = kb * 64u + lane * 2u;
    float xa = (k0 < K) ? mg_load_typed(X, x_tok_off + ulong(k0), p.x_dtype) : 0.0f;
    float xb = (k0 + 1u < K) ? mg_load_typed(X, x_tok_off + ulong(k0 + 1u), p.x_dtype) : 0.0f;
    if (rot_x) {
      mg_rad_fwht64_simd(xa, xb, lane, true, false);
    }
    float wga = 0.0f, wgb = 0.0f;
    mg_decompress_pair_f32(
        w_data, w_scale, w_meta, nullptr, nullptr,
        false, false, p.codec, gemm_flags,
        n, kb, kb_total, K, lane, wga, wgb);
    acc_g = fma(xa, wga, fma(xb, wgb, acc_g));

    float wua = 0.0f, wub = 0.0f;
    mg_decompress_pair_f32(
        w_data, w_scale, w_meta, nullptr, nullptr,
        false, false, p.codec, gemm_flags,
        N + n, kb, kb_total, K, lane, wua, wub);
    acc_u = fma(xa, wua, fma(xb, wub, acc_u));
  }
  float g = simd_sum(acc_g);
  float u = simd_sum(acc_u);
  if (lane == 0u) {
    float sig_g = 1.0f / (1.0f + exp(-g));
    if (p.gate_softcap > 0.0f) g = p.gate_softcap * mg_tanh_safe(g / p.gate_softcap);
    if (p.up_softcap > 0.0f) u = p.up_softcap * mg_tanh_safe(u / p.up_softcap);
    float act = fused_geglu ? mg_gelu_approx(g) : (g * sig_g);
    mg_store_typed(Y, ulong(gslot) * ulong(N) + ulong(n), act * u, p.out_dtype);
  }
}

[[kernel]] void mg_moe_decode_down_combine(
    const device uchar* mid_act [[buffer(0)]],
    const device uint* tok_experts [[buffer(1)]],
    const device float* tok_weights [[buffer(2)]],
    const device uchar* w_data_all [[buffer(3)]],
    const device uchar* w_scale_all [[buffer(4)]],
    const device uchar* w_meta_all [[buffer(5)]],
    device uchar* out [[buffer(6)]],
    constant MgMoeGemmParams& p [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint d = group.x * 4u + sg;
  const uint tok = group.y;
  const uint D = p.N;
  const uint K = p.K;
  if (d >= D) return;

  const bool rot_x = (p.flags & MG_MOE_ROTATE_X) != 0u;
  const uint gemm_flags = ((p.flags & MG_MOE_NVFP4_GLOBAL_SCALE) ? MG_GEMM_NVFP4_GLOBAL_SCALE : 0u) |
                          ((p.flags & MG_MOE_NVFP4_DEFAULT_SCALE) ? MG_GEMM_NVFP4_DEFAULT_SCALE : 0u);
  const uint kb_total = (K + 63u) >> 6u;
  float y_acc = 0.0f;

  for (uint slot = 0u; slot < top_k; slot++) {
    const uint gslot = tok * top_k + slot;
    const uint e = tok_experts[gslot];
    const float rw = tok_weights[gslot];
    const device uchar* w_data = w_data_all + ulong(e) * p.expert_w_data_stride;
    const device uchar* w_scale = w_scale_all + ulong(e) * p.expert_w_scale_stride;
    const device uchar* w_meta = w_meta_all + ulong(e) * p.expert_w_meta_stride;
    const ulong x_row = ulong(gslot) * ulong(K);
    float acc = 0.0f;
    for (uint kb = 0u; kb < kb_total; kb++) {
      const uint k0 = kb * 64u + lane * 2u;
      float xa = (k0 < K) ? mg_load_typed(mid_act, x_row + ulong(k0), p.x_dtype) : 0.0f;
      float xb = (k0 + 1u < K) ? mg_load_typed(mid_act, x_row + ulong(k0 + 1u), p.x_dtype) : 0.0f;
      if (rot_x) {
        mg_rad_fwht64_simd(xa, xb, lane, true, false);
      }
      float wa = 0.0f, wb = 0.0f;
      mg_decompress_pair_f32(
          w_data, w_scale, w_meta, nullptr, nullptr,
          false, false, p.codec, gemm_flags,
          d, kb, kb_total, K, lane, wa, wb);
      acc = fma(xa, wa, fma(xb, wb, acc));
    }
    y_acc += rw * simd_sum(acc);
  }
  if (lane == 0u) {
    mg_store_typed(out, ulong(tok) * ulong(D) + ulong(d), y_acc, p.out_dtype);
  }
}

[[kernel]] void mg_moe_scatter_combine(
    const device uchar* expert_out [[buffer(0)]],
    const device uint* tok_to_slot [[buffer(1)]],
    const device float* tok_weights [[buffer(2)]],
    device uchar* out [[buffer(3)]],
    constant MgMoeScatterParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint t = gid.y;
  if (d >= p.D || t >= p.M) return;

  const ulong out_idx = ulong(t) * ulong(p.D) + ulong(d);
  float acc = (p.accum_out != 0u) ? mg_load_typed(out, out_idx, p.out_dtype) : 0.0f;
  const ulong base = ulong(t) * ulong(p.top_k);
  for (uint k = 0u; k < p.top_k; k++) {
    uint slot = tok_to_slot[base + k];
    float w = tok_weights[base + k];
    acc += w * mg_load_typed(expert_out, ulong(slot) * ulong(p.D) + ulong(d), p.in_dtype);
  }
  mg_store_typed(out, out_idx, acc, p.out_dtype);
}

// =========================================================================
// Expert-Grouped Small-Batch (M = 2..16) MoE Kernels (Speculative Verify & Small Prefill!)
// Reads each unique activated expert's NVFP4/MXFP8 weights ONCE from DRAM across all M tokens.
// =========================================================================

// Stage 1: 8-warp (TG=256, Grid=1) parallel top-k router + unique-expert CSR grouping for M <= 16, M*top_k <= 256!
// Outputs:
//   tok_experts[M * top_k], tok_weights[M * top_k]
//   active_meta[0] = n_active_experts
//   active_exp[0..n_active-1] = unique expert ID
//   active_off[0..n_active]   = CSR offsets into active_packed[]
//   active_packed[k]          = (tok << 16) | gslot
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_moe_route_topk_group_smallm(
    const device bfloat* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* tok_experts [[buffer(2)]],
    device float* tok_weights [[buffer(3)]],
    device uint* active_meta [[buffer(4)]],
    device uint* active_exp [[buffer(5)]],
    device uint* active_off [[buffer(6)]],
    device uint* active_packed [[buffer(7)]],
    constant MgMoeRouteParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = min(p.M, 16u);
  const uint E = min(p.E, 512u);
  const uint top_k = min(p.top_k, 16u);
  const bool has_bias = (p.flags & MG_MOE_ROUTE_HAS_BIAS) != 0u;
  const bool renorm = (p.flags & MG_MOE_ROUTE_RENORM_TOPK) != 0u;
  const uint n_chunks = (E + 31u) >> 5u;

  threadgroup uint sm_texp[256];

  for (uint tok = sg; tok < M; tok += 8u) {
    const ulong row_off = ulong(tok) * ulong(E);
    float lg[16], prob[16], sel[16];
    float lmax = -1e30f;
    for (uint r = 0u; r < n_chunks; r++) {
      uint e = r * 32u + lane;
      float v = -1e30f;
      if (e < E) {
        float raw = float(logits[row_off + e]);
        v = mg_is_finite_f32(raw) ? clamp(raw, -1e10f, 1e10f) : -1e10f;
      }
      lg[r] = v;
      lmax = max(lmax, v);
    }
    if (p.router_mode == 0u) {
      float gmax = simd_max(lmax);
      float lsum = 0.0f;
      for (uint r = 0u; r < n_chunks; r++) {
        uint e = r * 32u + lane;
        float ev = (e < E) ? exp(lg[r] - gmax) : 0.0f;
        prob[r] = ev;
        lsum += ev;
      }
      float inv_sum = 1.0f / max(simd_sum(lsum), 1e-12f);
      for (uint r = 0u; r < n_chunks; r++) {
        uint e = r * 32u + lane;
        prob[r] *= inv_sum;
        float bv = (e < E && has_bias) ? mg_sanitize_f32(bias[e]) : 0.0f;
        sel[r] = (e < E) ? (prob[r] + bv) : -INFINITY;
      }
    } else {
      for (uint r = 0u; r < n_chunks; r++) {
        uint e = r * 32u + lane;
        float pv = (e < E) ? (1.0f / (1.0f + exp(-clamp(lg[r], -20.0f, 20.0f)))) : 0.0f;
        prob[r] = pv;
        float bv = (e < E && has_bias) ? mg_sanitize_f32(bias[e]) : 0.0f;
        sel[r] = (e < E) ? (pv + bv) : -INFINITY;
      }
    }
    uint picked_e[16];
    float picked_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < top_k; k++) {
      float best_s = -INFINITY;
      uint best_e = 0xFFFFFFFFu;
      uint best_r = 0u;
      for (uint r = 0u; r < n_chunks; r++) {
        uint e = r * 32u + lane;
        if (e < E && sel[r] > best_s) { best_s = sel[r]; best_e = e; best_r = r; }
      }
      float gmax_s = simd_max(best_s);
      uint cand_e = (best_s == gmax_s) ? best_e : 0xFFFFFFFFu;
      uint win_e = simd_min(cand_e);
      float win_p_loc = (best_e == win_e) ? prob[best_r] : 0.0f;
      float win_p = (win_e < E) ? simd_shuffle(win_p_loc, ushort(win_e & 31u)) : 0.0f;
      if (best_e == win_e) sel[best_r] = -INFINITY;
      if (win_e >= E) { win_e = k; win_p = 0.0f; }
      picked_e[k] = win_e;
      picked_w[k] = win_p;
      w_sum += win_p;
    }
    if (lane == 0u) {
      float scale = (renorm ? (1.0f / max(w_sum, 1e-8f)) : 1.0f) * p.route_scale;
      uint base = tok * top_k;
      for (uint k = 0u; k < top_k; k++) {
        sm_texp[base + k] = picked_e[k];
        tok_experts[base + k] = picked_e[k];
        tok_weights[base + k] = picked_w[k] * scale;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Group total_slots <= 256 pairs by unique expert ID using O(1) direct E-table in TG SRAM!
  threadgroup uint e_map[512];
  threadgroup uint uniq_e[256];
  threadgroup uint uniq_cnt[256];
  threadgroup uint write_pos[256];
  for (uint e = tid; e < E; e += 256u) e_map[e] = 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const uint total = M * top_k;
    uint n_uniq = 0u;
    for (uint gs = 0u; gs < total; ++gs) {
      uint e = sm_texp[gs];
      uint u = e_map[e];
      if (u == 0xFFFFFFFFu) {
        u = n_uniq++;
        e_map[e] = u;
        uniq_e[u] = e;
        uniq_cnt[u] = 1u;
      } else {
        uniq_cnt[u]++;
      }
    }
    uint cur = 0u;
    for (uint u = 0u; u < n_uniq; ++u) {
      active_exp[u] = uniq_e[u];
      active_off[u] = cur;
      write_pos[u] = cur;
      cur += uniq_cnt[u];
    }
    active_off[n_uniq] = cur;
    active_meta[0] = n_uniq;
    for (uint gs = 0u; gs < total; ++gs) {
      uint e = sm_texp[gs];
      uint u = e_map[e];
      uint tok = gs / top_k;
      active_packed[write_pos[u]++] = (tok << 16u) | (gs & 0xFFFFu);
    }
  }
}

inline void mg_nvfp4_decode16_scaled(uint2 w16, float s, thread float4& f0, thread float4& f1, thread float4& f2, thread float4& f3) {
  uint wlo = w16.x, whi = w16.y;
  f0 = float4(kMgFp4E2m1Lut[wlo & 15u], kMgFp4E2m1Lut[(wlo >> 4u) & 15u],
              kMgFp4E2m1Lut[(wlo >> 8u) & 15u], kMgFp4E2m1Lut[(wlo >> 12u) & 15u]) * s;
  f1 = float4(kMgFp4E2m1Lut[(wlo >> 16u) & 15u], kMgFp4E2m1Lut[(wlo >> 20u) & 15u],
              kMgFp4E2m1Lut[(wlo >> 24u) & 15u], kMgFp4E2m1Lut[(wlo >> 28u) & 15u]) * s;
  f2 = float4(kMgFp4E2m1Lut[whi & 15u], kMgFp4E2m1Lut[(whi >> 4u) & 15u],
              kMgFp4E2m1Lut[(whi >> 8u) & 15u], kMgFp4E2m1Lut[(whi >> 12u) & 15u]) * s;
  f3 = float4(kMgFp4E2m1Lut[(whi >> 16u) & 15u], kMgFp4E2m1Lut[(whi >> 20u) & 15u],
              kMgFp4E2m1Lut[(whi >> 24u) & 15u], kMgFp4E2m1Lut[(whi >> 28u) & 15u]) * s;
}

// Stage 2 (NVFP4): Sleek low-register expert-grouped gate_up + SwiGLU!
// Stage 2 & 3 (NVFP4 & MXFP8): Expert-grouped 4-token weight reuse parameterized by Codec trait
struct MgGroupedNvfp4Trait : MgMoeNvfp4Trait {
  static inline void dot_row_4tok(
      const device uchar* w_data_all, const device uchar* w_scale_all,
      uint e, uint row, uint K, ulong d_str, ulong s_str,
      const device vec<bfloat, 4>* xp0, const device vec<bfloat, 4>* xp1,
      const device vec<bfloat, 4>* xp2, const device vec<bfloat, 4>* xp3,
      uint nc, uint kl, thread float (&acc)[4]) {
    const ulong n_blk16 = ulong(K >> 4u);
    const device uint2* w_row = reinterpret_cast<const device uint2*>(w_data_all + ulong(e) * d_str) + ulong(row) * n_blk16;
    const device uchar* s_row = w_scale_all + ulong(e) * s_str + ulong(row) * n_blk16;
    for (uint blk = kl; blk < uint(n_blk16); blk += 16u) {
      const uint b4 = blk << 2u;
      float4 f0, f1, f2, f3;
      mg_nvfp4_decode16_scaled(w_row[blk], mg_e4m3_decode(s_row[blk]), f0, f1, f2, f3);
      acc[0] += dot(f0, float4(xp0[b4])) + dot(f1, float4(xp0[b4 + 1u])) + dot(f2, float4(xp0[b4 + 2u])) + dot(f3, float4(xp0[b4 + 3u]));
      if (nc > 1u) acc[1] += dot(f0, float4(xp1[b4])) + dot(f1, float4(xp1[b4 + 1u])) + dot(f2, float4(xp1[b4 + 2u])) + dot(f3, float4(xp1[b4 + 3u]));
      if (nc > 2u) acc[2] += dot(f0, float4(xp2[b4])) + dot(f1, float4(xp2[b4 + 1u])) + dot(f2, float4(xp2[b4 + 2u])) + dot(f3, float4(xp2[b4 + 3u]));
      if (nc > 3u) acc[3] += dot(f0, float4(xp3[b4])) + dot(f1, float4(xp3[b4 + 1u])) + dot(f2, float4(xp3[b4 + 2u])) + dot(f3, float4(xp3[b4 + 3u]));
    }
  }
};

struct MgGroupedMxfp8Trait : MgMoeMxfp8Trait {
  static inline void dot_row_4tok(
      const device uchar* w_data_all, const device uchar* w_scale_all,
      uint e, uint row, uint K, ulong d_str, ulong s_str,
      const device vec<bfloat, 4>* xp0, const device vec<bfloat, 4>* xp1,
      const device vec<bfloat, 4>* xp2, const device vec<bfloat, 4>* xp3,
      uint nc, uint kl, thread float (&acc)[4]) {
    const ulong row_w_u4 = ulong(K >> 2u), row_s_u8 = ulong(K >> 5u);
    const device uchar4* w_row = reinterpret_cast<const device uchar4*>(w_data_all + ulong(e) * d_str) + ulong(row) * row_w_u4;
    const device uchar* s_row = w_scale_all + ulong(e) * s_str + ulong(row) * row_s_u8;
    const uint K4 = K >> 2u;
    for (uint idx4 = kl; idx4 < K4; idx4 += 16u) {
      const uchar4 ww = w_row[idx4];
      const float ss = mg_e8m0_decode(s_row[idx4 >> 3u]);
      const float4 wf = float4(mg_e4m3_decode(ww.x), mg_e4m3_decode(ww.y), mg_e4m3_decode(ww.z), mg_e4m3_decode(ww.w)) * ss;
      acc[0] += dot(wf, float4(xp0[idx4]));
      if (nc > 1u) acc[1] += dot(wf, float4(xp1[idx4]));
      if (nc > 2u) acc[2] += dot(wf, float4(xp2[idx4]));
      if (nc > 3u) acc[3] += dot(wf, float4(xp3[idx4]));
    }
  }
};

template <typename Codec>
[[kernel]] void mg_moe_grouped_gate_up_swiglu_t(
    const device bfloat* X [[buffer(0)]],
    const device uint* active_meta [[buffer(1)]],
    const device uint* active_exp [[buffer(2)]],
    const device uint* active_off [[buffer(3)]],
    const device uint* active_packed [[buffer(4)]],
    const device uchar* w_data_all [[buffer(5)]],
    const device uchar* w_scale_all [[buffer(6)]],
    const device float* w_meta_all [[buffer(7)]],
    device bfloat* Y [[buffer(8)]],
    constant MgMoeGemmParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint ai = group.y;
  if (ai >= active_meta[0]) return;
  const uint e = active_exp[ai], s0 = active_off[ai];
  const uint cnt = min(active_off[ai + 1u] - s0, 16u);
  threadgroup uint sm_toks[16], sm_gslots[16];
  if (tid < cnt) {
    uint pk = active_packed[s0 + tid];
    sm_toks[tid] = pk >> 16u;
    sm_gslots[tid] = pk & 0xFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint sub = lane >> 4u, kl = lane & 15u;
  const uint n = group.x * 8u + sg * 2u + sub;
  const uint N = p.N, K = p.K;
  if (n >= N) return;
  const float rsc = Codec::row_scale(w_meta_all, e, n, p.flags, p.expert_w_meta_stride);
  for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
    const uint nc = min(4u, cnt - c0);
    const device vec<bfloat, 4>* xp0 = reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(sm_toks[c0]) * ulong(K));
    const device vec<bfloat, 4>* xp1 = (nc > 1u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(sm_toks[c0 + 1u]) * ulong(K)) : xp0;
    const device vec<bfloat, 4>* xp2 = (nc > 2u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(sm_toks[c0 + 2u]) * ulong(K)) : xp0;
    const device vec<bfloat, 4>* xp3 = (nc > 3u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(sm_toks[c0 + 3u]) * ulong(K)) : xp0;
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    Codec::dot_row_4tok(w_data_all, w_scale_all, e, n, K, p.expert_w_data_stride, p.expert_w_scale_stride, xp0, xp1, xp2, xp3, nc, kl, ag);
    Codec::dot_row_4tok(w_data_all, w_scale_all, e, N + n, K, p.expert_w_data_stride, p.expert_w_scale_stride, xp0, xp1, xp2, xp3, nc, kl, au);
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (k < nc) {
        float g = mg_sub16_sum(ag[k]) * rsc;
        float u = mg_sub16_sum(au[k]) * rsc;
        if (kl == 0u) Y[ulong(sm_gslots[c0 + k]) * ulong(N) + ulong(n)] = mg_moe_swiglu_bf16(g, u, p);
      }
    }
  }
}

template <typename Codec>
[[kernel]] void mg_moe_grouped_down_t(
    const device bfloat* mid_act [[buffer(0)]],
    const device uint* active_meta [[buffer(1)]],
    const device uint* active_exp [[buffer(2)]],
    const device uint* active_off [[buffer(3)]],
    const device uint* active_packed [[buffer(4)]],
    const device uchar* w_data_all [[buffer(5)]],
    const device uchar* w_scale_all [[buffer(6)]],
    const device float* w_meta_all [[buffer(7)]],
    device bfloat* exp_out [[buffer(8)]],
    constant MgMoeGemmParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint ai = group.y;
  if (ai >= active_meta[0]) return;
  const uint e = active_exp[ai], s0 = active_off[ai];
  const uint cnt = min(active_off[ai + 1u] - s0, 16u);
  threadgroup uint sm_gslots[16];
  if (tid < cnt) sm_gslots[tid] = active_packed[s0 + tid] & 0xFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint sub = lane >> 4u, kl = lane & 15u;
  const uint d = group.x * 8u + sg * 2u + sub;
  const uint D = p.N, K = p.K;
  if (d >= D) return;
  const float rsc = Codec::row_scale(w_meta_all, e, d, p.flags, p.expert_w_meta_stride);
  for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
    const uint nc = min(4u, cnt - c0);
    const device vec<bfloat, 4>* mp0 = reinterpret_cast<const device vec<bfloat, 4>*>(mid_act + ulong(sm_gslots[c0]) * ulong(K));
    const device vec<bfloat, 4>* mp1 = (nc > 1u) ? reinterpret_cast<const device vec<bfloat, 4>*>(mid_act + ulong(sm_gslots[c0 + 1u]) * ulong(K)) : mp0;
    const device vec<bfloat, 4>* mp2 = (nc > 2u) ? reinterpret_cast<const device vec<bfloat, 4>*>(mid_act + ulong(sm_gslots[c0 + 2u]) * ulong(K)) : mp0;
    const device vec<bfloat, 4>* mp3 = (nc > 3u) ? reinterpret_cast<const device vec<bfloat, 4>*>(mid_act + ulong(sm_gslots[c0 + 3u]) * ulong(K)) : mp0;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    Codec::dot_row_4tok(w_data_all, w_scale_all, e, d, K, p.expert_w_data_stride, p.expert_w_scale_stride, mp0, mp1, mp2, mp3, nc, kl, acc);
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (k < nc) {
        float v = mg_sub16_sum(acc[k]) * rsc;
        if (kl == 0u) exp_out[ulong(sm_gslots[c0 + k]) * ulong(D) + ulong(d)] = bfloat(v);
      }
    }
  }
}

template [[host_name("mg_moe_grouped_nvfp4_gate_up_swiglu")]] [[kernel]] void mg_moe_grouped_gate_up_swiglu_t<MgGroupedNvfp4Trait>(
    const device bfloat*, const device uint*, const device uint*, const device uint*, const device uint*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, uint, uint, uint, uint2);
template [[host_name("mg_moe_grouped_mxfp8_gate_up_swiglu")]] [[kernel]] void mg_moe_grouped_gate_up_swiglu_t<MgGroupedMxfp8Trait>(
    const device bfloat*, const device uint*, const device uint*, const device uint*, const device uint*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, uint, uint, uint, uint2);
template [[host_name("mg_moe_grouped_nvfp4_down")]] [[kernel]] void mg_moe_grouped_down_t<MgGroupedNvfp4Trait>(
    const device bfloat*, const device uint*, const device uint*, const device uint*, const device uint*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, uint, uint, uint, uint2);
template [[host_name("mg_moe_grouped_mxfp8_down")]] [[kernel]] void mg_moe_grouped_down_t<MgGroupedMxfp8Trait>(
    const device bfloat*, const device uint*, const device uint*, const device uint*, const device uint*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgMoeGemmParams&, uint, uint, uint, uint2);

// Stage 4: L2-resident weighted combine across top_k slots (+ optional fused /mesh0 publish)!
// Grid: ((D + 255)/256, M, 1), TG: (256, 1, 1)
[[kernel]] void mg_moe_weighted_reduce_publish(
    const device bfloat* exp_out [[buffer(0)]],
    const device float* tok_weights [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    device uchar* send [[buffer(3)]],
    device ulong* db [[buffer(4)]],
    device atomic_uint* done [[buffer(5)]],
    constant uint* cfg [[buffer(6)]], // M, D, top_k, db_slot, seq_lo, seq_hi, wmode
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]]) {
  const uint M = cfg[0], D = cfg[1], top_k = cfg[2], wmode_raw = cfg[6];
  const bool direct_push = (wmode_raw & 0x8000u) != 0u;
  const uint wmode = (wmode_raw == 0x8000u) ? 3u : (wmode_raw & 0x3fffu);
  const uint d = group.x * 256u + tid;
  const uint tok = group.y;
  if (tok < M && d < D) {
    float acc = 0.0f;
    const uint base = tok * top_k;
    for (uint k = 0u; k < top_k; ++k) {
      acc = fma(tok_weights[base + k], float(exp_out[ulong(base + k) * ulong(D) + ulong(d)]), acc);
    }
    const bfloat v = bfloat(acc);
    const ulong at = ulong(tok) * ulong(D) + ulong(d);
    if (wmode_raw == 0x8000u) {
      mg_wc_sys_write<bfloat>((device uchar*)out, at, v);
    } else {
      out[at] = v;
      if (wmode == 1u) mg_wc_sys_write<float>(send, at, float(v));
      else if (wmode < 3u) mg_wc_sys_write<bfloat>(send, at, v);
    }
  }
  if (!direct_push && wmode >= 3u) return;
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    mg_wc_sys_fence();
    uint tot_groups = groups.x * groups.y;
    if (atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == (tot_groups - 1u)) {
      atomic_store_explicit(done, 0u, memory_order_relaxed);
      if (direct_push) {
        const uint cnt = cfg[3];
        for (uint k = 0u; k < cnt; ++k) {
          const ulong tok_v = ulong(cfg[8u + k * 3u]) | (ulong(cfg[9u + k * 3u]) << 32);
          ((volatile coherent(system) device ulong*)db)[ulong(cfg[7u + k * 3u])] = tok_v;
        }
        mg_wc_sys_fence();
      } else {
        ulong seq = ulong(cfg[4]) | (ulong(cfg[5]) << 32);
        ((volatile coherent(system) device ulong*)db)[ulong(cfg[3]) * 8ul] = seq;
        mg_wc_sys_fence();
      }
    }
  }
}

// =========================================================================
// 9. Specialized High-Throughput NVFP4 Dense Kernels (GEMV, Fused Publish,
//    Fused Gate+Up+GeGLU/SwiGLU, and Zero-TG-Barrier Metal 4 MPP NAX GEMM!)
// =========================================================================

// 9a-9c. Parameterized NVFP4 Dense GEMV & Gate+Up+Act over Lanes (32 | 16) x Publish (false | true)
inline float mg_nvfp4_dense_scale(const device float* w_meta, uint n, uint flags) {
  return ((flags & MG_GEMM_NVFP4_DEFAULT_SCALE) != 0u)
             ? (1.0f / 64.0f)
             : (((flags & MG_GEMM_NVFP4_GLOBAL_SCALE) != 0u) ? w_meta[0] : w_meta[n]);
}

template <uint LANES>
inline float mg_nvfp4_lanes_sum(float v) {
  return (LANES == 32u) ? simd_sum(v) : mg_sub16_sum(v);
}

template <uint LANES, bool PUBLISH>
inline void mg_wcodec_nvfp4_gemv_body(
    const device bfloat* X, const device uchar* w_data, const device uchar* w_scale,
    const device float* w_meta, device bfloat* Y, constant MgWcodecGemmParams& p,
    device uchar* send, uint wmode, uint lane, uint sg, uint sg_per_tg, uint group) {
  const uint kl = (LANES == 32u) ? lane : (lane & 15u);
  const uint n = (LANES == 32u) ? (group * sg_per_tg + sg)
                                : (group * (sg_per_tg * 2u) + sg * 2u + (lane >> 4u));
  const uint M = p.M, N = p.N, K = p.K;
  if (n >= N) return;
  const float rsc = mg_nvfp4_dense_scale(w_meta, n, p.flags);
  const ulong n_blk16 = ulong(K >> 4u);
  const device uint2* w_row = reinterpret_cast<const device uint2*>(w_data) + ulong(n) * n_blk16;
  const device uchar* s_row = w_scale + ulong(n) * n_blk16;

  auto store_out = [&](ulong at, float v) {
    if (p.accum_out != 0u) v += float(Y[at]);
    if (p.softcap > 0.0f) v = p.softcap * mg_tanh_safe(v / p.softcap);
    bfloat bv = bfloat(v);
    Y[at] = bv;
    if (PUBLISH) {
      if (wmode == 1u) mg_wc_sys_write<float>(send, at, float(bv));
      else if (wmode < 3u) mg_wc_sys_write<bfloat>(send, at, bv);
    }
  };

  if (LANES == 32u || M == 1u) {
    const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(X);
    float acc = 0.0f;
    for (uint blk = kl; blk < uint(n_blk16); blk += LANES) {
      acc = fma(mg_nvfp4_dot16_bf16(w_row[blk], x4 + (blk << 2u)), mg_e4m3_decode(s_row[blk]), acc);
    }
    float v = mg_nvfp4_lanes_sum<LANES>(acc) * rsc;
    if (kl == 0u) store_out(ulong(n), v);
    return;
  }

  for (uint m0 = 0u; m0 < M; m0 += 4u) {
    const uint nm = min(4u, M - m0);
    const device vec<bfloat, 4>* x0 = reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0) * ulong(K));
    const device vec<bfloat, 4>* x1 = (nm > 1u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 1u) * ulong(K)) : x0;
    const device vec<bfloat, 4>* x2 = (nm > 2u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 2u) * ulong(K)) : x0;
    const device vec<bfloat, 4>* x3 = (nm > 3u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 3u) * ulong(K)) : x0;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = kl; blk < uint(n_blk16); blk += 16u) {
      const uint b4 = blk << 2u;
      float4 f0, f1, f2, f3;
      mg_nvfp4_decode16_scaled(w_row[blk], mg_e4m3_decode(s_row[blk]), f0, f1, f2, f3);
      acc[0] += dot(f0, float4(x0[b4])) + dot(f1, float4(x0[b4 + 1u])) + dot(f2, float4(x0[b4 + 2u])) + dot(f3, float4(x0[b4 + 3u]));
      if (nm > 1u) acc[1] += dot(f0, float4(x1[b4])) + dot(f1, float4(x1[b4 + 1u])) + dot(f2, float4(x1[b4 + 2u])) + dot(f3, float4(x1[b4 + 3u]));
      if (nm > 2u) acc[2] += dot(f0, float4(x2[b4])) + dot(f1, float4(x2[b4 + 1u])) + dot(f2, float4(x2[b4 + 2u])) + dot(f3, float4(x2[b4 + 3u]));
      if (nm > 3u) acc[3] += dot(f0, float4(x3[b4])) + dot(f1, float4(x3[b4 + 1u])) + dot(f2, float4(x3[b4 + 2u])) + dot(f3, float4(x3[b4 + 3u]));
    }
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (k < nm) {
        float v = mg_sub16_sum(acc[k]) * rsc;
        if (kl == 0u) store_out(ulong(m0 + k) * ulong(N) + ulong(n), v);
      }
    }
  }
}

template <uint LANES>
[[kernel]] void mg_wcodec_nvfp4_gemv_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale [[buffer(2)]],
    const device float* w_meta [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  mg_wcodec_nvfp4_gemv_body<LANES, false>(X, w_data, w_scale, w_meta, Y, p, nullptr, 3u, lane, sg, sg_per_tg, group);
}

template <uint LANES>
[[kernel]] void mg_wcodec_nvfp4_gemv_pub_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale [[buffer(2)]],
    const device float* w_meta [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    device uchar* send [[buffer(6)]],
    device ulong* db [[buffer(7)]],
    device atomic_uint* done [[buffer(8)]],
    constant uint* pub_cfg [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint groups [[threadgroups_per_grid]]) {
  const uint wm_raw = pub_cfg[3];
  const uint wm_body = (wm_raw == 0x8000u) ? 2u : (wm_raw & 0x3fffu);
  mg_wcodec_nvfp4_gemv_body<LANES, true>(X, w_data, w_scale, w_meta, Y, p, send, wm_body, lane, sg, sg_per_tg, group);
  mg_wc_epilogue_barrier_pub(db, done, pub_cfg, tid, groups);
}

template <uint LANES>
[[kernel]] void mg_wcodec_nvfp4_gate_up_act_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* wg_data [[buffer(1)]],
    const device uchar* wg_scale [[buffer(2)]],
    const device float* wg_meta [[buffer(3)]],
    const device uchar* wu_data [[buffer(4)]],
    const device uchar* wu_scale [[buffer(5)]],
    const device float* wu_meta [[buffer(6)]],
    device bfloat* Y [[buffer(7)]],
    constant MgWcodecGemmParams& p [[buffer(8)]],
    constant uint& act_mode [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint kl = (LANES == 32u) ? lane : (lane & 15u);
  const uint n = (LANES == 32u) ? (group * sg_per_tg + sg)
                                : (group * (sg_per_tg * 2u) + sg * 2u + (lane >> 4u));
  const uint M = p.M, N = p.N, K = p.K;
  if (n >= N) return;
  const float rsc_g = mg_nvfp4_dense_scale(wg_meta, n, p.flags);
  const float rsc_u = mg_nvfp4_dense_scale(wu_meta, n, p.flags);
  const ulong n_blk16 = ulong(K >> 4u);
  const device uint2* wg_row = reinterpret_cast<const device uint2*>(wg_data) + ulong(n) * n_blk16;
  const device uchar* sg_row = wg_scale + ulong(n) * n_blk16;
  const device uint2* wu_row = reinterpret_cast<const device uint2*>(wu_data) + ulong(n) * n_blk16;
  const device uchar* su_row = wu_scale + ulong(n) * n_blk16;

  if (LANES == 32u || M == 1u) {
    const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(X);
    float ag = 0.0f, au = 0.0f;
    for (uint blk = kl; blk < uint(n_blk16); blk += LANES) {
      const device vec<bfloat, 4>* xp = x4 + (blk << 2u);
      ag = fma(mg_nvfp4_dot16_bf16(wg_row[blk], xp), mg_e4m3_decode(sg_row[blk]), ag);
      au = fma(mg_nvfp4_dot16_bf16(wu_row[blk], xp), mg_e4m3_decode(su_row[blk]), au);
    }
    float g = mg_nvfp4_lanes_sum<LANES>(ag) * rsc_g;
    float u = mg_nvfp4_lanes_sum<LANES>(au) * rsc_u;
    if (kl == 0u) {
      float a = (act_mode == 2u) ? (g / (1.0f + exp(-g))) : mg_gelu_approx(g);
      Y[n] = bfloat(a * u);
    }
    return;
  }

  for (uint m0 = 0u; m0 < M; m0 += 4u) {
    const uint nm = min(4u, M - m0);
    const device vec<bfloat, 4>* x0 = reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0) * ulong(K));
    const device vec<bfloat, 4>* x1 = (nm > 1u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 1u) * ulong(K)) : x0;
    const device vec<bfloat, 4>* x2 = (nm > 2u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 2u) * ulong(K)) : x0;
    const device vec<bfloat, 4>* x3 = (nm > 3u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 3u) * ulong(K)) : x0;
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = kl; blk < uint(n_blk16); blk += 16u) {
      const uint b4 = blk << 2u;
      float4 f0, f1, f2, f3;
      mg_nvfp4_decode16_scaled(wg_row[blk], mg_e4m3_decode(sg_row[blk]), f0, f1, f2, f3);
      ag[0] += dot(f0, float4(x0[b4])) + dot(f1, float4(x0[b4 + 1u])) + dot(f2, float4(x0[b4 + 2u])) + dot(f3, float4(x0[b4 + 3u]));
      if (nm > 1u) ag[1] += dot(f0, float4(x1[b4])) + dot(f1, float4(x1[b4 + 1u])) + dot(f2, float4(x1[b4 + 2u])) + dot(f3, float4(x1[b4 + 3u]));
      if (nm > 2u) ag[2] += dot(f0, float4(x2[b4])) + dot(f1, float4(x2[b4 + 1u])) + dot(f2, float4(x2[b4 + 2u])) + dot(f3, float4(x2[b4 + 3u]));
      if (nm > 3u) ag[3] += dot(f0, float4(x3[b4])) + dot(f1, float4(x3[b4 + 1u])) + dot(f2, float4(x3[b4 + 2u])) + dot(f3, float4(x3[b4 + 3u]));
      mg_nvfp4_decode16_scaled(wu_row[blk], mg_e4m3_decode(su_row[blk]), f0, f1, f2, f3);
      au[0] += dot(f0, float4(x0[b4])) + dot(f1, float4(x0[b4 + 1u])) + dot(f2, float4(x0[b4 + 2u])) + dot(f3, float4(x0[b4 + 3u]));
      if (nm > 1u) au[1] += dot(f0, float4(x1[b4])) + dot(f1, float4(x1[b4 + 1u])) + dot(f2, float4(x1[b4 + 2u])) + dot(f3, float4(x1[b4 + 3u]));
      if (nm > 2u) au[2] += dot(f0, float4(x2[b4])) + dot(f1, float4(x2[b4 + 1u])) + dot(f2, float4(x2[b4 + 2u])) + dot(f3, float4(x2[b4 + 3u]));
      if (nm > 3u) au[3] += dot(f0, float4(x3[b4])) + dot(f1, float4(x3[b4 + 1u])) + dot(f2, float4(x3[b4 + 2u])) + dot(f3, float4(x3[b4 + 3u]));
    }
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (k < nm) {
        float g = mg_sub16_sum(ag[k]) * rsc_g;
        float u = mg_sub16_sum(au[k]) * rsc_u;
        if (kl == 0u) {
          float a = (act_mode == 2u) ? (g / (1.0f + exp(-g))) : mg_gelu_approx(g);
          Y[ulong(m0 + k) * ulong(N) + ulong(n)] = bfloat(a * u);
        }
      }
    }
  }
}

template [[host_name("mg_wcodec_nvfp4_gemv_32l_bf16")]] [[kernel]] void mg_wcodec_nvfp4_gemv_t<32u>(
    const device bfloat*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgWcodecGemmParams&, uint, uint, uint, uint);
template [[host_name("mg_wcodec_nvfp4_gemv_bf16")]] [[kernel]] void mg_wcodec_nvfp4_gemv_t<16u>(
    const device bfloat*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgWcodecGemmParams&, uint, uint, uint, uint);
template [[host_name("mg_wcodec_nvfp4_gemv_32l_publish_bf16")]] [[kernel]] void mg_wcodec_nvfp4_gemv_pub_t<32u>(
    const device bfloat*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgWcodecGemmParams&, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint, uint, uint, uint, uint, uint);
template [[host_name("mg_wcodec_nvfp4_gemv_publish_bf16")]] [[kernel]] void mg_wcodec_nvfp4_gemv_pub_t<16u>(
    const device bfloat*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgWcodecGemmParams&, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint, uint, uint, uint, uint, uint);
template [[host_name("mg_wcodec_nvfp4_gate_up_act_32l_bf16")]] [[kernel]] void mg_wcodec_nvfp4_gate_up_act_t<32u>(
    const device bfloat*, const device uchar*, const device uchar*, const device float*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgWcodecGemmParams&, constant uint&, uint, uint, uint, uint);
template [[host_name("mg_wcodec_nvfp4_gate_up_act_bf16")]] [[kernel]] void mg_wcodec_nvfp4_gate_up_act_t<16u>(
    const device bfloat*, const device uchar*, const device uchar*, const device float*, const device uchar*, const device uchar*, const device float*, device bfloat*, constant MgWcodecGemmParams&, constant uint&, uint, uint, uint, uint);

// 9d. Zero-TG-Barrier Metal 4 MPP NAX SRAM-Decompress GEMM (NVFP4 / MXFP8 / BF16 via orthogonal codec traits)
// 4 simdgroups (128 threads), EACH simdgroup owns its private 32x64 bfloat SRAM tile (16 KB total,
// ZERO threadgroup_barrier inside the K loop, hardware reduced_precision=true NAX, KS-split partial sum!).
// Template params: SN*KS == 4. Grid: ((M+TSM-1)/TSM, (N+SN*32-1)/(SN*32), 1), TG: (128, 1, 1).
struct MgNaxNvfp4Codec {
  static constexpr constant bool kNeedsScale = true;
  const device uint2* w_u2;
  const device uchar* w_scale;
  const device float* w_meta;
  ulong n_blk16;

  inline void decode16(uint n_glob, uint kb, uint b_loc, threadgroup vec<bfloat, 4>* d4) const {
    const ulong idx = ulong(n_glob) * n_blk16 + ulong(kb) * 4ul + ulong(b_loc);
    float4 f0, f1, f2, f3;
    mg_nvfp4_decode16_scaled(w_u2[idx], mg_e4m3_decode(w_scale[idx]), f0, f1, f2, f3);
    d4[0] = vec<bfloat, 4>(f0); d4[1] = vec<bfloat, 4>(f1);
    d4[2] = vec<bfloat, 4>(f2); d4[3] = vec<bfloat, 4>(f3);
  }

  inline bool has_uniform_scale(constant MgWcodecGemmParams& p) const {
    return ((p.flags & MG_GEMM_NVFP4_DEFAULT_SCALE) != 0u) ||
           ((p.flags & MG_GEMM_NVFP4_GLOBAL_SCALE) != 0u);
  }

  inline float uniform_scale(constant MgWcodecGemmParams& p) const {
    if ((p.flags & MG_GEMM_NVFP4_DEFAULT_SCALE) != 0u) return 1.0f / 64.0f;
    if ((p.flags & MG_GEMM_NVFP4_GLOBAL_SCALE) != 0u) return w_meta[0];
    return 1.0f;
  }

  inline float col_scale(uint c_glob, bool uni_sc, float g_rsc) const {
    return uni_sc ? g_rsc : w_meta[c_glob];
  }
};

struct MgNaxMxfp8Codec {
  static constexpr constant bool kNeedsScale = false;
  const device uchar4* w_u4;
  const device uchar* w_scale;
  ulong row_w4;
  ulong row_s;

  inline void decode16(uint n_glob, uint kb, uint b_loc, threadgroup vec<bfloat, 4>* d4) const {
    const ulong k4_off = ulong(kb) * 16ul + ulong(b_loc) * 4ul;
    const ulong ks_off = ulong(kb) * 2ul + ulong(b_loc >> 1u);
    const float sc = mg_e8m0_decode(w_scale[ulong(n_glob) * row_s + ks_off]);
    const ulong base4 = ulong(n_glob) * row_w4 + k4_off;
    MG_UNROLL for (uint j = 0u; j < 4u; ++j) {
      uchar4 qw = w_u4[base4 + j];
      float4 fw = float4(mg_e4m3_decode(qw.x), mg_e4m3_decode(qw.y),
                         mg_e4m3_decode(qw.z), mg_e4m3_decode(qw.w)) * sc;
      d4[j] = vec<bfloat, 4>(fw);
    }
  }

  inline bool has_uniform_scale(constant MgWcodecGemmParams&) const { return true; }
  inline float uniform_scale(constant MgWcodecGemmParams&) const { return 1.0f; }
  inline float col_scale(uint, bool, float) const { return 1.0f; }
};

struct MgNaxBf16Codec {
  static constexpr constant bool kNeedsScale = false;
  const device vec<bfloat, 4>* w4;
  ulong row_w4;

  inline void decode16(uint n_glob, uint kb, uint b_loc, threadgroup vec<bfloat, 4>* d4) const {
    const ulong base4 = ulong(n_glob) * row_w4 + ulong(kb) * 16ul + ulong(b_loc) * 4ul;
    d4[0] = w4[base4];
    d4[1] = w4[base4 + 1u];
    d4[2] = w4[base4 + 2u];
    d4[3] = w4[base4 + 3u];
  }

  inline bool has_uniform_scale(constant MgWcodecGemmParams&) const { return true; }
  inline float uniform_scale(constant MgWcodecGemmParams&) const { return 1.0f; }
  inline float col_scale(uint, bool, float) const { return 1.0f; }
};

template <int TSM, int SN, int KS, typename Codec>
inline void mg_wcodec_nax_exec(
    const Codec codec,
    const device bfloat* X,
    device uchar* Y,
    constant MgWcodecGemmParams& p,
    threadgroup bfloat* my_w,
    threadgroup float* partials,
    uint lane,
    uint sg_id,
    uint2 group) {
  constexpr int TSN = 32;
  constexpr int BK = 64;
  const uint M = p.M, N = p.N, K = p.K;
  const uint k_group = sg_id / uint(SN);
  const uint sn_idx = sg_id % uint(SN);
  const uint m_off = group.x * uint(TSM);
  const uint n_off = (group.y * uint(SN) + sn_idx) * uint(TSN);
  const bool in_bounds = (m_off < M && n_off < N);
  const int s_rows = in_bounds ? int(M - m_off) : 1;
  const int s_cols = in_bounds ? int(N - n_off) : 1;

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_x_t = metal::tensor<device bfloat, ext_t, metal::tensor_inline>;
  using tg_w_t = metal::tensor<threadgroup bfloat, ext_t, metal::tensor_inline>;

  dev_x_t tA((device bfloat*)(X + (in_bounds ? ulong(m_off) * ulong(K) : 0ul)), ext_t(int(K), s_rows), str_t{1, int(K)});
  tg_w_t tB(my_w, ext_t(BK, TSN), str_t{1, BK});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&]() { return tB.template slice<BK, TSN>(0, 0); };
  using a_t = decltype(a_chunk(0));
  using b_t = decltype(b_chunk());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      TSM, TSN, BK, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_f = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
  MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) acc_f[i] = 0.0f;

  const uint r_base = lane >> 2u;   // 0..7
  const uint b_loc = lane & 3u;     // 0..3
  const uint kb_total = K >> 6u;

  for (uint kb = k_group; kb < kb_total; kb += uint(KS)) {
    MG_UNROLL for (uint rr = 0u; rr < 32u; rr += 8u) {
      const uint r = rr + r_base;
      const uint n_glob = n_off + r;
      threadgroup vec<bfloat, 4>* d4 = reinterpret_cast<threadgroup vec<bfloat, 4>*>(my_w + r * 64u + b_loc * 16u);
      if (n_glob < N) {
        codec.decode16(n_glob, kb, b_loc, d4);
      } else {
        d4[0] = vec<bfloat, 4>(0); d4[1] = vec<bfloat, 4>(0);
        d4[2] = vec<bfloat, 4>(0); d4[3] = vec<bfloat, 4>(0);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (in_bounds) {
      auto ta = a_chunk(int(kb * 64u));
      auto tb = b_chunk();
      op.run(ta, tb, acc_f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (KS > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    using tg_p_t = metal::tensor<threadgroup float, ext_t, metal::tensor_inline>;
    constexpr int kBlockSize = TSM * TSN;
    if (k_group > 0u) {
      tg_p_t tP(partials + ((k_group - 1u) * uint(SN) + sn_idx) * uint(kBlockSize), ext_t(TSN, TSM), str_t{1, TSN});
      acc_f.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_group == 0u) {
      for (int g = 0; g < KS - 1; ++g) {
        tg_p_t tP(partials + (uint(g) * uint(SN) + sn_idx) * uint(kBlockSize), ext_t(TSN, TSM), str_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
        part.load(tP);
        MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) acc_f[i] += part[i];
      }
    }
  }

  if (k_group == 0u && in_bounds) {
    const bool uni_sc = codec.has_uniform_scale(p);
    const float g_rsc = codec.uniform_scale(p);
    if (p.out_dtype == 0u && p.accum_out == 0u && p.softcap <= 0.0f && uni_sc &&
        (m_off + uint(TSM) <= M) && (n_off + uint(TSN) <= N)) {
      auto Dout = op.template get_destination_cooperative_tensor<a_t, b_t, bfloat>();
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) {
        Dout[i] = bfloat(Codec::kNeedsScale ? (acc_f[i] * g_rsc) : acc_f[i]);
      }
      dev_x_t tD(reinterpret_cast<device bfloat*>(Y) + ulong(m_off) * ulong(N) + ulong(n_off), ext_t(s_cols, s_rows), str_t{1, int(N)});
      auto d = tD.template slice<TSN, TSM>(0, 0);
      Dout.store(d);
    } else {
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) {
        if (acc_f.is_valid_element(i)) {
          auto idx = acc_f.get_multidimensional_index(i);
          uint r_glob = m_off + uint(idx[1]);
          uint c_glob = n_off + uint(idx[0]);
          if (r_glob < M && c_glob < N) {
            const float val = Codec::kNeedsScale ? (acc_f[i] * codec.col_scale(c_glob, uni_sc, g_rsc)) : acc_f[i];
            mg_apply_out_epilogue(
                Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
                val, p.accum_out, p.softcap, p.out_dtype);
          }
        }
      }
    }
  }
}

template <int TSM, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_nvfp4_nax_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale [[buffer(2)]],
    const device float* w_meta [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  threadgroup union {
    bfloat sm_w[4][32 * 64];
    float partials[(KS > 1 ? KS - 1 : 1) * SN * TSM * 32];
  } sh;
  MgNaxNvfp4Codec codec{reinterpret_cast<const device uint2*>(w_data), w_scale, w_meta, ulong(p.K >> 4u)};
  mg_wcodec_nax_exec<TSM, SN, KS>(codec, X, Y, p, sh.sm_w[sg_id], sh.partials, lane, sg_id, group);
}

template [[host_name("mg_wcodec_nvfp4_nax_16_1_4")]] [[kernel]]
void mg_wcodec_nvfp4_nax_t<16, 1, 4>(
    const device bfloat*, const device uchar*, const device uchar*, const device float*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint2);

template [[host_name("mg_wcodec_nvfp4_nax_32_1_4")]] [[kernel]]
void mg_wcodec_nvfp4_nax_t<32, 1, 4>(
    const device bfloat*, const device uchar*, const device uchar*, const device float*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint2);

template <int TSM, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_mxfp8_nax_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale [[buffer(2)]],
    device uchar* Y [[buffer(3)]],
    constant MgWcodecGemmParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  threadgroup union {
    bfloat sm_w[4][32 * 64];
    float partials[(KS > 1 ? KS - 1 : 1) * SN * TSM * 32];
  } sh;
  MgNaxMxfp8Codec codec{reinterpret_cast<const device uchar4*>(w_data), w_scale, ulong(p.K >> 2u), ulong(p.K >> 5u)};
  mg_wcodec_nax_exec<TSM, SN, KS>(codec, X, Y, p, sh.sm_w[sg_id], sh.partials, lane, sg_id, group);
}

template [[host_name("mg_wcodec_mxfp8_nax_16_1_4")]] [[kernel]]
void mg_wcodec_mxfp8_nax_t<16, 1, 4>(
    const device bfloat*, const device uchar*, const device uchar*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint2);

template [[host_name("mg_wcodec_mxfp8_nax_32_1_4")]] [[kernel]]
void mg_wcodec_mxfp8_nax_t<32, 1, 4>(
    const device bfloat*, const device uchar*, const device uchar*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint2);

template <int TSM, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_bf16_nax_t(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device uchar* Y [[buffer(2)]],
    constant MgWcodecGemmParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  threadgroup union {
    bfloat sm_w[4][32 * 64];
    float partials[(KS > 1 ? KS - 1 : 1) * SN * TSM * 32];
  } sh;
  MgNaxBf16Codec codec{reinterpret_cast<const device vec<bfloat, 4>*>(W), ulong(p.K >> 2u)};
  mg_wcodec_nax_exec<TSM, SN, KS>(codec, X, Y, p, sh.sm_w[sg_id], sh.partials, lane, sg_id, group);
}

template [[host_name("mg_wcodec_bf16_nax_16_1_4")]] [[kernel]]
void mg_wcodec_bf16_nax_t<16, 1, 4>(
    const device bfloat*, const device bfloat*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint2);

template [[host_name("mg_wcodec_bf16_nax_32_1_4")]] [[kernel]]
void mg_wcodec_bf16_nax_t<32, 1, 4>(
    const device bfloat*, const device bfloat*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint2);

// 9e. High-M (M > 64) 64x64x64 Metal 4 MPP NAX NVFP4 SRAM-Decompress GEMM (2x weight decode reuse across M!)
// 128 threads decode 64x64 NVFP4 tile into 8 KB TG SRAM (max occupancy!), 4 simdgroups run 32x32x64
// hardware reduced_precision=true NAX MMA + vectorized Dout.store!
// Grid: ((M + 63)/64, (N + 63)/64, 1), TG: (128, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_nvfp4_gemm_sram_bf16_mpp(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale [[buffer(2)]],
    const device float* w_meta [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 64u;
  const uint col_tg = group.y * 64u;
  if (row_tg >= M || col_tg >= N) return;

  threadgroup bfloat sm_w[64 * 64];

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const uint row = row_tg + sg_r;
  const uint col = col_tg + sg_c;
  const bool in_b = (row < M && col < N);

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_x_t = metal::tensor<device bfloat, ext_t, metal::tensor_inline>;
  using tg_w_t = metal::tensor<threadgroup bfloat, ext_t, metal::tensor_inline>;

  dev_x_t tA((device bfloat*)X, ext_t(int(K), int(M)), str_t{1, int(K)});
  tg_w_t tB(sm_w, ext_t(64, 64), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.template slice<64, 32>(k, in_b ? int(row) : 0); };
  auto b_slice = [&]() { return tB.template slice<64, 32>(0, int(sg_c)); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_f = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
  MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) acc_f[i] = 0.0f;

  MgNaxNvfp4Codec codec{reinterpret_cast<const device uint2*>(w_data), w_scale, w_meta, ulong(K >> 4u)};
  const uint r_lo = tid >> 2u;
  const uint b_loc = tid & 3u;
  const uint kb_total = K >> 6u;

  for (uint kb = 0u; kb < kb_total; ++kb) {
    MG_UNROLL for (uint half_r = 0u; half_r < 2u; ++half_r) {
      const uint r = r_lo + half_r * 32u;
      const uint n_glob = col_tg + r;
      threadgroup vec<bfloat, 4>* d4 = reinterpret_cast<threadgroup vec<bfloat, 4>*>(sm_w + r * 64u + b_loc * 16u);
      if (n_glob < N) {
        codec.decode16(n_glob, kb, b_loc, d4);
      } else {
        d4[0] = vec<bfloat, 4>(0); d4[1] = vec<bfloat, 4>(0);
        d4[2] = vec<bfloat, 4>(0); d4[3] = vec<bfloat, 4>(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (in_b) {
      auto ta = a_slice(int(kb * 64u));
      auto tb = b_slice();
      op.run(ta, tb, acc_f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (in_b) {
    const bool uni_sc = codec.has_uniform_scale(p);
    const float g_rsc = codec.uniform_scale(p);
    if (p.out_dtype == 0u && p.accum_out == 0u && p.softcap <= 0.0f && uni_sc &&
        (row + 32u <= M) && (col + 32u <= N)) {
      auto Dout = op.template get_destination_cooperative_tensor<a_t, b_t, bfloat>();
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) Dout[i] = bfloat(acc_f[i] * g_rsc);
      dev_x_t tD(reinterpret_cast<device bfloat*>(Y) + ulong(row) * ulong(N) + ulong(col), ext_t(32, 32), str_t{1, int(N)});
      auto d = tD.template slice<32, 32>(0, 0);
      Dout.store(d);
    } else {
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) {
        if (acc_f.is_valid_element(i)) {
          auto idx = acc_f.get_multidimensional_index(i);
          uint r_glob = row + uint(idx[1]);
          uint c_glob = col + uint(idx[0]);
          if (r_glob < M && c_glob < N) {
            mg_apply_out_epilogue(
                Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
                acc_f[i] * codec.col_scale(c_glob, uni_sc, g_rsc),
                p.accum_out, p.softcap, p.out_dtype);
          }
        }
      }
    }
  }
}

// 9f. 16-lane sub-warp Dense GEMV (MXFP8 & BF16 via orthogonal codec traits, M = 1..4, BF16 IO)
inline void mg_wcodec_gemv16_store_bf16(
    device bfloat* Y, ulong at, float v, constant MgWcodecGemmParams& p) {
  if (p.accum_out != 0u) v += float(Y[at]);
  if (p.softcap > 0.0f) v = p.softcap * mg_tanh_safe(v / p.softcap);
  Y[at] = bfloat(v);
}

struct MgGemv16Mxfp8Codec {
  const device uchar4* w4_row;
  const device uchar* s_row;
  uint n_blks;

  inline void dot_m1(uint blk, const device vec<bfloat, 4>* x4, thread float& acc) const {
    const float sc = mg_e8m0_decode(s_row[blk]);
    const uint b8 = blk << 3u;
    float loc = 0.0f;
    MG_UNROLL for (uint j = 0u; j < 8u; ++j) {
      uchar4 qw = w4_row[b8 + j];
      float4 fw = float4(mg_e4m3_decode(qw.x), mg_e4m3_decode(qw.y),
                         mg_e4m3_decode(qw.z), mg_e4m3_decode(qw.w));
      loc += dot(fw, float4(x4[b8 + j]));
    }
    acc = fma(loc, sc, acc);
  }

  inline void dot_m4(
      uint blk, uint nm,
      const device vec<bfloat, 4>* x0, const device vec<bfloat, 4>* x1,
      const device vec<bfloat, 4>* x2, const device vec<bfloat, 4>* x3,
      thread float& a0, thread float& a1, thread float& a2, thread float& a3) const {
    const float sc = mg_e8m0_decode(s_row[blk]);
    const uint b8 = blk << 3u;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    MG_UNROLL for (uint j = 0u; j < 8u; ++j) {
      uchar4 qw = w4_row[b8 + j];
      float4 fw = float4(mg_e4m3_decode(qw.x), mg_e4m3_decode(qw.y),
                         mg_e4m3_decode(qw.z), mg_e4m3_decode(qw.w));
      l0 += dot(fw, float4(x0[b8 + j]));
      if (nm > 1u) l1 += dot(fw, float4(x1[b8 + j]));
      if (nm > 2u) l2 += dot(fw, float4(x2[b8 + j]));
      if (nm > 3u) l3 += dot(fw, float4(x3[b8 + j]));
    }
    a0 = fma(l0, sc, a0);
    if (nm > 1u) a1 = fma(l1, sc, a1);
    if (nm > 2u) a2 = fma(l2, sc, a2);
    if (nm > 3u) a3 = fma(l3, sc, a3);
  }
};

struct MgGemv16Bf16Codec {
  const device vec<bfloat, 4>* w4_row;
  uint n_blks;

  inline void dot_m1(uint blk, const device vec<bfloat, 4>* x4, thread float& acc) const {
    const uint b4 = blk << 2u;
    acc += dot(float4(w4_row[b4]), float4(x4[b4]))
         + dot(float4(w4_row[b4 + 1u]), float4(x4[b4 + 1u]))
         + dot(float4(w4_row[b4 + 2u]), float4(x4[b4 + 2u]))
         + dot(float4(w4_row[b4 + 3u]), float4(x4[b4 + 3u]));
  }

  inline void dot_m4(
      uint blk, uint nm,
      const device vec<bfloat, 4>* x0, const device vec<bfloat, 4>* x1,
      const device vec<bfloat, 4>* x2, const device vec<bfloat, 4>* x3,
      thread float& a0, thread float& a1, thread float& a2, thread float& a3) const {
    const uint b4 = blk << 2u;
    float4 f0 = float4(w4_row[b4]), f1 = float4(w4_row[b4 + 1u]);
    float4 f2 = float4(w4_row[b4 + 2u]), f3 = float4(w4_row[b4 + 3u]);
    a0 += dot(f0, float4(x0[b4])) + dot(f1, float4(x0[b4 + 1u]))
        + dot(f2, float4(x0[b4 + 2u])) + dot(f3, float4(x0[b4 + 3u]));
    if (nm > 1u) a1 += dot(f0, float4(x1[b4])) + dot(f1, float4(x1[b4 + 1u]))
                     + dot(f2, float4(x1[b4 + 2u])) + dot(f3, float4(x1[b4 + 3u]));
    if (nm > 2u) a2 += dot(f0, float4(x2[b4])) + dot(f1, float4(x2[b4 + 1u]))
                     + dot(f2, float4(x2[b4 + 2u])) + dot(f3, float4(x2[b4 + 3u]));
    if (nm > 3u) a3 += dot(f0, float4(x3[b4])) + dot(f1, float4(x3[b4 + 1u]))
                     + dot(f2, float4(x3[b4 + 2u])) + dot(f3, float4(x3[b4 + 3u]));
  }
};

template <typename Codec>
inline void mg_wcodec_gemv16_exec(
    const Codec codec,
    const device bfloat* X,
    device bfloat* Y,
    constant MgWcodecGemmParams& p,
    uint n,
    uint kl) {
  const uint M = p.M, N = p.N, K = p.K;
  if (M == 1u) {
    const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(X);
    float acc = 0.0f;
    for (uint blk = kl; blk < codec.n_blks; blk += 16u) {
      codec.dot_m1(blk, x4, acc);
    }
    float v = mg_sub16_sum(acc);
    if (kl == 0u) mg_wcodec_gemv16_store_bf16(Y, ulong(n), v, p);
    return;
  }

  for (uint m0 = 0u; m0 < M; m0 += 4u) {
    const uint nm = min(4u, M - m0);
    const device vec<bfloat, 4>* x0 = reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0) * ulong(K));
    const device vec<bfloat, 4>* x1 = (nm > 1u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 1u) * ulong(K)) : x0;
    const device vec<bfloat, 4>* x2 = (nm > 2u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 2u) * ulong(K)) : x0;
    const device vec<bfloat, 4>* x3 = (nm > 3u) ? reinterpret_cast<const device vec<bfloat, 4>*>(X + ulong(m0 + 3u) * ulong(K)) : x0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint blk = kl; blk < codec.n_blks; blk += 16u) {
      codec.dot_m4(blk, nm, x0, x1, x2, x3, a0, a1, a2, a3);
    }
    float acc[4] = {a0, a1, a2, a3};
    MG_UNROLL for (uint k = 0u; k < 4u; ++k) {
      if (k < nm) {
        float v = mg_sub16_sum(acc[k]);
        if (kl == 0u) mg_wcodec_gemv16_store_bf16(Y, ulong(m0 + k) * ulong(N) + ulong(n), v, p);
      }
    }
  }
}

template <typename Codec>
[[kernel]] void mg_wcodec_gemv16_bf16_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant MgWcodecGemmParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint n = group * (sg_per_tg * 2u) + sg * 2u + (lane >> 4u);
  if (n >= p.N) return;
  const ulong n_blk32 = ulong(p.K >> 5u);
  Codec codec{
      reinterpret_cast<const device uchar4*>(w_data) + ulong(n) * (n_blk32 << 3u),
      w_scale + ulong(n) * n_blk32,
      uint(n_blk32)};
  mg_wcodec_gemv16_exec(codec, X, Y, p, n, lane & 15u);
}

template <typename Codec>
[[kernel]] void mg_wcodec_gemv16_bf16_t(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant MgWcodecGemmParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint n = group * (sg_per_tg * 2u) + sg * 2u + (lane >> 4u);
  if (n >= p.N) return;
  const ulong n_blk16 = ulong(p.K >> 4u);
  Codec codec{
      reinterpret_cast<const device vec<bfloat, 4>*>(W) + ulong(n) * (n_blk16 << 2u),
      uint(n_blk16)};
  mg_wcodec_gemv16_exec(codec, X, Y, p, n, lane & 15u);
}

template [[host_name("mg_wcodec_mxfp8_gemv_bf16")]] [[kernel]]
void mg_wcodec_gemv16_bf16_t<MgGemv16Mxfp8Codec>(
    const device bfloat*, const device uchar*, const device uchar*, device bfloat*,
    constant MgWcodecGemmParams&, uint, uint, uint, uint);

template [[host_name("mg_wcodec_bf16_gemv_bf16")]] [[kernel]]
void mg_wcodec_gemv16_bf16_t<MgGemv16Bf16Codec>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant MgWcodecGemmParams&, uint, uint, uint, uint);

// ============================================================================
// 10. Fused Metal 4 DSpark Markov Recurrent Head + Folded Vocab Bias + Top-8
// ============================================================================

struct MgMarkovParams {
  uint B_fan;
  uint n_spec;
  uint V;
  uint R;
  uint step;
  uint P_v;
  uint write_logits;
  float softcap;
  float temperature;
  uint seed_lo;
  uint seed_hi;
  uint step_counter;
};

inline float mg_markov_philox_u01(uint seed_lo, uint seed_hi, uint step_c, uint lane_c) {
  uint c0 = step_c, c1 = lane_c, c2 = 0u, c3 = 0u;
  uint k0 = seed_lo, k1 = seed_hi;
  for (uint r = 0u; r < 10u; ++r) {
    ulong p0 = ulong(0xD2511F53u) * ulong(c0);
    ulong p1 = ulong(0xCD9E8D57u) * ulong(c2);
    uint hi0 = uint(p0 >> 32), lo0 = uint(p0);
    uint hi1 = uint(p1 >> 32), lo1 = uint(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return float(c0 >> 8) * (1.0f / 16777216.0f);
}

inline float mg_round_bf16_f32(float x) {
  return float(bfloat(x));
}

// 10a. RNN step: [state, markov_w1[prev]] @ rnn_w_step^T + ctx_proj -> new_state, latent
// Supports optional multi-parent tree expansion (p.write_logits & 8u):
//   tree_plan[step, b, 2] = (parent_lane, tok_rank) reading from prev_top8[parent_lane, tok_rank]
//   and state_in[parent_lane, :], writing double-buffered state_out[b, :].
// Grid: (B_fan, 1, 1), TG: (256, 1, 1) (supports R <= 256, R % 4 == 0)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_markov_rnn_step(
    const device bfloat* ctx_proj [[buffer(0)]],
    const device int* anchor_tok [[buffer(1)]],
    const device bfloat* markov_w1 [[buffer(2)]],
    const device bfloat* rnn_w_step [[buffer(3)]],
    device bfloat* state_buf [[buffer(4)]],
    device bfloat* latent_buf [[buffer(5)]],
    device int* prev_tok [[buffer(6)]],
    constant MgMarkovParams& p [[buffer(7)]],
    const device int* tree_plan [[buffer(8)]],
    const device int* prev_top8 [[buffer(9)]],
    device bfloat* state_out [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint b [[threadgroup_position_in_grid]]) {
  const uint R = p.R;
  if (b >= p.B_fan || tid >= R) return;
  threadgroup bfloat sm_in[512];

  const bool use_tree = ((p.write_logits & 8u) != 0u) && (p.step > 0u);
  uint src_b = b;
  int tok = 0;
  if (p.step == 0u) {
    tok = anchor_tok[((p.write_logits & 8u) != 0u) ? 0u : b];
    if (tid == 0u) prev_tok[b] = tok;
  } else if (use_tree) {
    const uint poff = (p.step * p.B_fan + b) * 2u;
    const int pb = clamp(tree_plan[poff], 0, int(p.B_fan) - 1);
    const int tr = clamp(tree_plan[poff + 1u], 0, 7);
    src_b = uint(pb);
    tok = prev_top8[src_b * 8u + uint(tr)];
    if (tid == 0u) prev_tok[b] = tok;
  } else {
    tok = prev_tok[b];
  }

  const bfloat st_val = (p.step == 0u) ? bfloat(0.0f) : state_buf[ulong(src_b) * ulong(R) + tid];
  sm_in[tid] = st_val;
  sm_in[R + tid] = markov_w1[ulong(max(tok, 0)) * ulong(R) + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint K2 = 2u * R;
  const uint K2_4 = K2 >> 2u;
  const threadgroup vec<bfloat, 4>* in4 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_in);
  const device vec<bfloat, 4>* w4_0 = reinterpret_cast<const device vec<bfloat, 4>*>(rnn_w_step + ulong(tid) * ulong(K2));
  const device vec<bfloat, 4>* w4_1 = reinterpret_cast<const device vec<bfloat, 4>*>(rnn_w_step + ulong(R + tid) * ulong(K2));
  const device vec<bfloat, 4>* w4_2 = reinterpret_cast<const device vec<bfloat, 4>*>(rnn_w_step + ulong(2u * R + tid) * ulong(K2));

  const ulong ctx_b = ((p.write_logits & 8u) != 0u) ? 0ul : ulong(b);
  const ulong ctx_base = (ctx_b * ulong(p.n_spec) + ulong(p.step)) * ulong(3u * R);
  float r0 = float(ctx_proj[ctx_base + tid]);
  float r1 = float(ctx_proj[ctx_base + R + tid]);
  float r2 = float(ctx_proj[ctx_base + 2u * R + tid]);

  for (uint j = 0u; j < K2_4; ++j) {
    float4 xv = float4(in4[j]);
    r0 += dot(xv, float4(w4_0[j]));
    r1 += dot(xv, float4(w4_1[j]));
    r2 += dot(xv, float4(w4_2[j]));
  }

  float g_in = mg_round_bf16_f32(r0);
  float c_in = mg_round_bf16_f32(r1);
  float o_in = mg_round_bf16_f32(r2);
  float gate = mg_round_bf16_f32(1.0f / (1.0f + exp(-g_in)));
  float cand = mg_round_bf16_f32(mg_tanh_safe(c_in));
  float keep = mg_round_bf16_f32(gate * float(st_val));
  float upd = mg_round_bf16_f32(mg_round_bf16_f32(1.0f - gate) * cand);
  state_out[ulong(b) * ulong(R) + tid] = bfloat(keep + upd);
  latent_buf[ulong(b) * ulong(R) + tid] = bfloat(mg_tanh_safe(o_in));
}

// 10b. Fused folded vocab bias + base_logits + top-8 partial reduction (1x fold_weight DRAM read across B_fan <= 8!)
// Grid: (P_v, 1, 1) where P_v = ceil(V / 256), TG: (128, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_markov_fold_bias_topk_parts(
    const device bfloat* base_logits [[buffer(0)]],
    const device bfloat* latent_buf [[buffer(1)]],
    const device bfloat* fold_weight [[buffer(2)]],
    const device bfloat* fold_bias [[buffer(3)]],
    device float* part_val [[buffer(4)]],
    device int* part_idx [[buffer(5)]],
    device bfloat* out_logits [[buffer(6)]],
    constant MgMarkovParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint B_fan = min(p.B_fan, 8u);
  const uint R = p.R;
  const uint V = p.V;

  threadgroup bfloat sm_lat[8][256];
  threadgroup float sm_tval[8][8][8];
  threadgroup int sm_tidx[8][8][8];

  for (uint b = 0u; b < B_fan; ++b) {
    for (uint c = tid; c < R; c += 128u) {
      sm_lat[b][c] = latent_buf[ulong(b) * ulong(R) + c];
    }
  }
  const uint sw = sg * 2u + (lane >> 4u);
  const uint kl = lane & 15u;
  if (kl == 0u) {
    for (uint b = 0u; b < B_fan; ++b) {
      MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
        sm_tval[b][sw][k] = -1e30f;
        sm_tidx[b][sw][k] = -1;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_w4 = ulong(R >> 2u);
  const uint n_blk16 = R >> 4u;
  const uint v_tg0 = group * 256u;

  if (B_fan == 1u && n_blk16 == 16u) {
    const uint b4 = kl << 2u;
    const threadgroup vec<bfloat, 4>* l4 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[0]);
    const float4 lx0 = float4(l4[b4]);
    const float4 lx1 = float4(l4[b4 + 1u]);
    const float4 lx2 = float4(l4[b4 + 2u]);
    const float4 lx3 = float4(l4[b4 + 3u]);
    const ulong lg_base = ulong(p.step) * ulong(V);
    for (uint it = 0u; it < 32u; ++it) {
      const uint v = v_tg0 + it * 8u + sw;
      if (v >= V) continue;
      const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(fold_weight) + ulong(v) * row_w4;
      float acc = dot(float4(w4[b4]), lx0)
                + dot(float4(w4[b4 + 1u]), lx1)
                + dot(float4(w4[b4 + 2u]), lx2)
                + dot(float4(w4[b4 + 3u]), lx3);
      float dv = mg_sub16_sum(acc);
      if (kl == 0u) {
        const ulong loff = lg_base + ulong(v);
        float sc = float(base_logits[loff]) + float(fold_bias[v]) + dv;
        if (!mg_is_finite_f32(sc)) sc = -1e30f;
        if ((p.write_logits & 1u) != 0u) {
          float wv = (p.softcap > 0.0f) ? (p.softcap * mg_tanh_safe(sc / p.softcap)) : sc;
          out_logits[loff] = bfloat(wv);
        }
        if (sc > sm_tval[0][sw][7]) {
          int pos_i = 7;
          while (pos_i > 0 && sc > sm_tval[0][sw][pos_i - 1]) {
            sm_tval[0][sw][pos_i] = sm_tval[0][sw][pos_i - 1];
            sm_tidx[0][sw][pos_i] = sm_tidx[0][sw][pos_i - 1];
            --pos_i;
          }
          sm_tval[0][sw][pos_i] = sc;
          sm_tidx[0][sw][pos_i] = int(v);
        }
      }
    }
  } else {
    const threadgroup vec<bfloat, 4>* l0 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[0]);
    const threadgroup vec<bfloat, 4>* l1 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[1]);
    const threadgroup vec<bfloat, 4>* l2 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[2]);
    const threadgroup vec<bfloat, 4>* l3 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[3]);
    const threadgroup vec<bfloat, 4>* l4 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[4]);
    const threadgroup vec<bfloat, 4>* l5 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[5]);
    const threadgroup vec<bfloat, 4>* l6 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[6]);
    const threadgroup vec<bfloat, 4>* l7 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[7]);

    for (uint it = 0u; it < 32u; ++it) {
      const uint v = v_tg0 + it * 8u + sw;
      if (v >= V) continue;

      const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(fold_weight) + ulong(v) * row_w4;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      for (uint blk = kl; blk < n_blk16; blk += 16u) {
        const uint b4 = blk << 2u;
        float4 f0 = float4(w4[b4]);
        float4 f1 = float4(w4[b4 + 1u]);
        float4 f2 = float4(w4[b4 + 2u]);
        float4 f3 = float4(w4[b4 + 3u]);
        a0 += dot(f0, float4(l0[b4])) + dot(f1, float4(l0[b4 + 1u])) + dot(f2, float4(l0[b4 + 2u])) + dot(f3, float4(l0[b4 + 3u]));
        if (B_fan > 1u) a1 += dot(f0, float4(l1[b4])) + dot(f1, float4(l1[b4 + 1u])) + dot(f2, float4(l1[b4 + 2u])) + dot(f3, float4(l1[b4 + 3u]));
        if (B_fan > 2u) a2 += dot(f0, float4(l2[b4])) + dot(f1, float4(l2[b4 + 1u])) + dot(f2, float4(l2[b4 + 2u])) + dot(f3, float4(l2[b4 + 3u]));
        if (B_fan > 3u) a3 += dot(f0, float4(l3[b4])) + dot(f1, float4(l3[b4 + 1u])) + dot(f2, float4(l3[b4 + 2u])) + dot(f3, float4(l3[b4 + 3u]));
        if (B_fan > 4u) a4 += dot(f0, float4(l4[b4])) + dot(f1, float4(l4[b4 + 1u])) + dot(f2, float4(l4[b4 + 2u])) + dot(f3, float4(l4[b4 + 3u]));
        if (B_fan > 5u) a5 += dot(f0, float4(l5[b4])) + dot(f1, float4(l5[b4 + 1u])) + dot(f2, float4(l5[b4 + 2u])) + dot(f3, float4(l5[b4 + 3u]));
        if (B_fan > 6u) a6 += dot(f0, float4(l6[b4])) + dot(f1, float4(l6[b4 + 1u])) + dot(f2, float4(l6[b4 + 2u])) + dot(f3, float4(l6[b4 + 3u]));
        if (B_fan > 7u) a7 += dot(f0, float4(l7[b4])) + dot(f1, float4(l7[b4 + 1u])) + dot(f2, float4(l7[b4 + 2u])) + dot(f3, float4(l7[b4 + 3u]));
      }

      const float fb = (kl == 0u) ? float(fold_bias[v]) : 0.0f;
      float dv_arr[8] = {
          mg_sub16_sum(a0),
          (B_fan > 1u) ? mg_sub16_sum(a1) : 0.0f,
          (B_fan > 2u) ? mg_sub16_sum(a2) : 0.0f,
          (B_fan > 3u) ? mg_sub16_sum(a3) : 0.0f,
          (B_fan > 4u) ? mg_sub16_sum(a4) : 0.0f,
          (B_fan > 5u) ? mg_sub16_sum(a5) : 0.0f,
          (B_fan > 6u) ? mg_sub16_sum(a6) : 0.0f,
          (B_fan > 7u) ? mg_sub16_sum(a7) : 0.0f,
      };
      if (kl == 0u) {
        MG_UNROLL for (uint b = 0u; b < 8u; ++b) {
          if (b < B_fan) {
            const ulong in_b = ((p.write_logits & 8u) != 0u) ? 0ul : ulong(b);
            const ulong loff_in = (in_b * ulong(p.n_spec) + ulong(p.step)) * ulong(V) + ulong(v);
            const ulong loff = (ulong(b) * ulong(p.n_spec) + ulong(p.step)) * ulong(V) + ulong(v);
            float sc = float(base_logits[loff_in]) + fb + dv_arr[b];
            if (!mg_is_finite_f32(sc)) sc = -1e30f;
            if ((p.write_logits & 1u) != 0u) {
              float wv = (p.softcap > 0.0f) ? (p.softcap * mg_tanh_safe(sc / p.softcap)) : sc;
              out_logits[loff] = bfloat(wv);
            }
            if (sc > sm_tval[b][sw][7]) {
              int pos_i = 7;
              while (pos_i > 0 && sc > sm_tval[b][sw][pos_i - 1]) {
                sm_tval[b][sw][pos_i] = sm_tval[b][sw][pos_i - 1];
                sm_tidx[b][sw][pos_i] = sm_tidx[b][sw][pos_i - 1];
                --pos_i;
              }
              sm_tval[b][sw][pos_i] = sc;
              sm_tidx[b][sw][pos_i] = int(v);
            }
          }
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < B_fan) {
    const uint b = tid;
    float mv[8];
    int mi[8];
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) { mv[k] = -1e30f; mi[k] = -1; }
    for (uint s = 0u; s < 8u; ++s) {
      for (uint k = 0u; k < 8u; ++k) {
        float sv = sm_tval[b][s][k];
        int si = sm_tidx[b][s][k];
        if (si >= 0 && sv > mv[7]) {
          int pos_i = 7;
          while (pos_i > 0 && sv > mv[pos_i - 1]) {
            mv[pos_i] = mv[pos_i - 1];
            mi[pos_i] = mi[pos_i - 1];
            --pos_i;
          }
          mv[pos_i] = sv;
          mi[pos_i] = si;
        }
      }
    }
    const ulong dst = (ulong(b) * ulong(p.P_v) + ulong(group)) * 8ul;
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
      part_val[dst + k] = mv[k];
      part_idx[dst + k] = mi[k];
    }
  }
}

// 10b-i8. INT8 per-row quantized folded vocab bias + base_logits + top-8 partial reduction
// Halves fold_weight DRAM traffic (103 MB BF16 -> 51.5 MB INT8 + 0.8 MB scale) across B_fan <= 8!
// Grid: (P_v, 1, 1) where P_v = ceil(V / 256), TG: (128, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_markov_fold_bias_topk_parts_i8(
    const device bfloat* base_logits [[buffer(0)]],
    const device bfloat* latent_buf [[buffer(1)]],
    const device char* fold_weight_i8 [[buffer(2)]],
    const device bfloat* fold_bias [[buffer(3)]],
    device float* part_val [[buffer(4)]],
    device int* part_idx [[buffer(5)]],
    device bfloat* out_logits [[buffer(6)]],
    constant MgMarkovParams& p [[buffer(7)]],
    const device float* fold_scale [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint B_fan = min(p.B_fan, 8u);
  const uint R = p.R;
  const uint V = p.V;

  threadgroup bfloat sm_lat[8][256];
  threadgroup float sm_tval[8][8][8];
  threadgroup int sm_tidx[8][8][8];

  for (uint b = 0u; b < B_fan; ++b) {
    for (uint c = tid; c < R; c += 128u) {
      sm_lat[b][c] = latent_buf[ulong(b) * ulong(R) + c];
    }
  }
  const uint sw = sg * 2u + (lane >> 4u);
  const uint kl = lane & 15u;
  if (kl == 0u) {
    for (uint b = 0u; b < B_fan; ++b) {
      MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
        sm_tval[b][sw][k] = -1e30f;
        sm_tidx[b][sw][k] = -1;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_w4 = ulong(R >> 2u);
  const uint n_blk16 = R >> 4u;
  const uint v_tg0 = group * 256u;

  if (B_fan == 1u && n_blk16 == 16u) {
    const uint b4 = kl << 2u;
    const threadgroup vec<bfloat, 4>* l4 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[0]);
    const float4 lx0 = float4(l4[b4]);
    const float4 lx1 = float4(l4[b4 + 1u]);
    const float4 lx2 = float4(l4[b4 + 2u]);
    const float4 lx3 = float4(l4[b4 + 3u]);
    const ulong lg_base = ulong(p.step) * ulong(V);
    for (uint it = 0u; it < 32u; ++it) {
      const uint v = v_tg0 + it * 8u + sw;
      if (v >= V) continue;
      const device char4* w4 = reinterpret_cast<const device char4*>(fold_weight_i8) + ulong(v) * row_w4;
      float acc = dot(float4(w4[b4]), lx0)
                + dot(float4(w4[b4 + 1u]), lx1)
                + dot(float4(w4[b4 + 2u]), lx2)
                + dot(float4(w4[b4 + 3u]), lx3);
      float dv = mg_sub16_sum(acc);
      if (kl == 0u) {
        const ulong loff = lg_base + ulong(v);
        float sc = float(base_logits[loff]) + float(fold_bias[v]) + dv * fold_scale[v];
        if (!mg_is_finite_f32(sc)) sc = -1e30f;
        if ((p.write_logits & 1u) != 0u) {
          float wv = (p.softcap > 0.0f) ? (p.softcap * mg_tanh_safe(sc / p.softcap)) : sc;
          out_logits[loff] = bfloat(wv);
        }
        if (sc > sm_tval[0][sw][7]) {
          int pos_i = 7;
          while (pos_i > 0 && sc > sm_tval[0][sw][pos_i - 1]) {
            sm_tval[0][sw][pos_i] = sm_tval[0][sw][pos_i - 1];
            sm_tidx[0][sw][pos_i] = sm_tidx[0][sw][pos_i - 1];
            --pos_i;
          }
          sm_tval[0][sw][pos_i] = sc;
          sm_tidx[0][sw][pos_i] = int(v);
        }
      }
    }
  } else {
    const threadgroup vec<bfloat, 4>* l0 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[0]);
    const threadgroup vec<bfloat, 4>* l1 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[1]);
    const threadgroup vec<bfloat, 4>* l2 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[2]);
    const threadgroup vec<bfloat, 4>* l3 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[3]);
    const threadgroup vec<bfloat, 4>* l4 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[4]);
    const threadgroup vec<bfloat, 4>* l5 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[5]);
    const threadgroup vec<bfloat, 4>* l6 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[6]);
    const threadgroup vec<bfloat, 4>* l7 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_lat[7]);

    for (uint it = 0u; it < 32u; ++it) {
      const uint v = v_tg0 + it * 8u + sw;
      if (v >= V) continue;

      const device char4* w4 = reinterpret_cast<const device char4*>(fold_weight_i8) + ulong(v) * row_w4;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      for (uint blk = kl; blk < n_blk16; blk += 16u) {
        const uint b4 = blk << 2u;
        float4 f0 = float4(w4[b4]);
        float4 f1 = float4(w4[b4 + 1u]);
        float4 f2 = float4(w4[b4 + 2u]);
        float4 f3 = float4(w4[b4 + 3u]);
        a0 += dot(f0, float4(l0[b4])) + dot(f1, float4(l0[b4 + 1u])) + dot(f2, float4(l0[b4 + 2u])) + dot(f3, float4(l0[b4 + 3u]));
        if (B_fan > 1u) a1 += dot(f0, float4(l1[b4])) + dot(f1, float4(l1[b4 + 1u])) + dot(f2, float4(l1[b4 + 2u])) + dot(f3, float4(l1[b4 + 3u]));
        if (B_fan > 2u) a2 += dot(f0, float4(l2[b4])) + dot(f1, float4(l2[b4 + 1u])) + dot(f2, float4(l2[b4 + 2u])) + dot(f3, float4(l2[b4 + 3u]));
        if (B_fan > 3u) a3 += dot(f0, float4(l3[b4])) + dot(f1, float4(l3[b4 + 1u])) + dot(f2, float4(l3[b4 + 2u])) + dot(f3, float4(l3[b4 + 3u]));
        if (B_fan > 4u) a4 += dot(f0, float4(l4[b4])) + dot(f1, float4(l4[b4 + 1u])) + dot(f2, float4(l4[b4 + 2u])) + dot(f3, float4(l4[b4 + 3u]));
        if (B_fan > 5u) a5 += dot(f0, float4(l5[b4])) + dot(f1, float4(l5[b4 + 1u])) + dot(f2, float4(l5[b4 + 2u])) + dot(f3, float4(l5[b4 + 3u]));
        if (B_fan > 6u) a6 += dot(f0, float4(l6[b4])) + dot(f1, float4(l6[b4 + 1u])) + dot(f2, float4(l6[b4 + 2u])) + dot(f3, float4(l6[b4 + 3u]));
        if (B_fan > 7u) a7 += dot(f0, float4(l7[b4])) + dot(f1, float4(l7[b4 + 1u])) + dot(f2, float4(l7[b4 + 2u])) + dot(f3, float4(l7[b4 + 3u]));
      }

      const float fb = (kl == 0u) ? float(fold_bias[v]) : 0.0f;
      const float fs = (kl == 0u) ? fold_scale[v] : 0.0f;
      float dv_arr[8] = {
          mg_sub16_sum(a0),
          (B_fan > 1u) ? mg_sub16_sum(a1) : 0.0f,
          (B_fan > 2u) ? mg_sub16_sum(a2) : 0.0f,
          (B_fan > 3u) ? mg_sub16_sum(a3) : 0.0f,
          (B_fan > 4u) ? mg_sub16_sum(a4) : 0.0f,
          (B_fan > 5u) ? mg_sub16_sum(a5) : 0.0f,
          (B_fan > 6u) ? mg_sub16_sum(a6) : 0.0f,
          (B_fan > 7u) ? mg_sub16_sum(a7) : 0.0f,
      };
      if (kl == 0u) {
        MG_UNROLL for (uint b = 0u; b < 8u; ++b) {
          if (b < B_fan) {
            const ulong in_b = ((p.write_logits & 8u) != 0u) ? 0ul : ulong(b);
            const ulong loff_in = (in_b * ulong(p.n_spec) + ulong(p.step)) * ulong(V) + ulong(v);
            const ulong loff = (ulong(b) * ulong(p.n_spec) + ulong(p.step)) * ulong(V) + ulong(v);
            float sc = float(base_logits[loff_in]) + fb + dv_arr[b] * fs;
            if (!mg_is_finite_f32(sc)) sc = -1e30f;
            if ((p.write_logits & 1u) != 0u) {
              float wv = (p.softcap > 0.0f) ? (p.softcap * mg_tanh_safe(sc / p.softcap)) : sc;
              out_logits[loff] = bfloat(wv);
            }
            if (sc > sm_tval[b][sw][7]) {
              int pos_i = 7;
              while (pos_i > 0 && sc > sm_tval[b][sw][pos_i - 1]) {
                sm_tval[b][sw][pos_i] = sm_tval[b][sw][pos_i - 1];
                sm_tidx[b][sw][pos_i] = sm_tidx[b][sw][pos_i - 1];
                --pos_i;
              }
              sm_tval[b][sw][pos_i] = sc;
              sm_tidx[b][sw][pos_i] = int(v);
            }
          }
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < B_fan) {
    const uint b = tid;
    float mv[8];
    int mi[8];
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) { mv[k] = -1e30f; mi[k] = -1; }
    for (uint s = 0u; s < 8u; ++s) {
      for (uint k = 0u; k < 8u; ++k) {
        float sv = sm_tval[b][s][k];
        int si = sm_tidx[b][s][k];
        if (si >= 0 && sv > mv[7]) {
          int pos_i = 7;
          while (pos_i > 0 && sv > mv[pos_i - 1]) {
            mv[pos_i] = mv[pos_i - 1];
            mi[pos_i] = mi[pos_i - 1];
            --pos_i;
          }
          mv[pos_i] = sv;
          mi[pos_i] = si;
        }
      }
    }
    const ulong dst = (ulong(b) * ulong(p.P_v) + ulong(group)) * 8ul;
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
      part_val[dst + k] = mv[k];
      part_idx[dst + k] = mi[k];
    }
  }
}

// 10c. Finalize global top-8 + write out_tokens[b, step], prev_tok[b], prev_top8[b, 8],
// and either out_conf[b, step] (write_logits & 2u) or full out_top_probs[b, step, 8] (write_logits & 4u).
// Grid: (B_fan, 1, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_markov_topk_finish(
    const device float* part_val [[buffer(0)]],
    const device int* part_idx [[buffer(1)]],
    device int* out_tokens [[buffer(2)]],
    device int* out_top_ids [[buffer(3)]],
    device int* prev_tok [[buffer(4)]],
    constant MgMarkovParams& p [[buffer(5)]],
    device float* out_conf [[buffer(6)]],
    device int* prev_top8 [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint b [[threadgroup_position_in_grid]]) {
  if (b >= p.B_fan) return;
  threadgroup float sm_v[256][8];
  threadgroup int sm_i[256][8];

  float lv[8];
  int li[8];
  MG_UNROLL for (uint k = 0u; k < 8u; ++k) { lv[k] = -1e30f; li[k] = -1; }

  const ulong base = ulong(b) * ulong(p.P_v) * 8ul;
  for (uint g = tid; g < p.P_v; g += 256u) {
    const ulong off = base + ulong(g) * 8ul;
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
      float sv = part_val[off + k];
      int si = part_idx[off + k];
      if (si >= 0 && sv > lv[7]) {
        int pos_i = 7;
        while (pos_i > 0 && sv > lv[pos_i - 1]) {
          lv[pos_i] = lv[pos_i - 1];
          li[pos_i] = li[pos_i - 1];
          --pos_i;
        }
        lv[pos_i] = sv;
        li[pos_i] = si;
      }
    }
  }

  MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
    sm_v[tid][k] = lv[k];
    sm_i[tid][k] = li[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stage 1: 8 threads merge 32 slots each
  if (tid < 8u) {
    float mv[8];
    int mi[8];
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) { mv[k] = -1e30f; mi[k] = -1; }
    for (uint s = tid * 32u; s < (tid + 1u) * 32u; ++s) {
      for (uint k = 0u; k < 8u; ++k) {
        float sv = sm_v[s][k];
        int si = sm_i[s][k];
        if (si >= 0 && sv > mv[7]) {
          int pos_i = 7;
          while (pos_i > 0 && sv > mv[pos_i - 1]) {
            mv[pos_i] = mv[pos_i - 1];
            mi[pos_i] = mi[pos_i - 1];
            --pos_i;
          }
          mv[pos_i] = sv;
          mi[pos_i] = si;
        }
      }
    }
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
      sm_v[tid][k] = mv[k];
      sm_i[tid][k] = mi[k];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stage 2: thread 0 merges 8 lists -> global top-8
  if (tid == 0u) {
    float mv[8];
    int mi[8];
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) { mv[k] = -1e30f; mi[k] = 0; }
    for (uint s = 0u; s < 8u; ++s) {
      for (uint k = 0u; k < 8u; ++k) {
        float sv = sm_v[s][k];
        int si = sm_i[s][k];
        if (si >= 0 && sv > mv[7]) {
          int pos_i = 7;
          while (pos_i > 0 && sv > mv[pos_i - 1]) {
            mv[pos_i] = mv[pos_i - 1];
            mi[pos_i] = mi[pos_i - 1];
            --pos_i;
          }
          mv[pos_i] = sv;
          mi[pos_i] = si;
        }
      }
    }
    const ulong slot = ulong(b) * ulong(p.n_spec) + ulong(p.step);
    MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
      out_top_ids[slot * 8ul + k] = mi[k];
      prev_top8[ulong(b) * 8ul + k] = mi[k];
    }
    const bool want_top8_probs = (p.write_logits & 4u) != 0u;
    const bool want_conf = (p.write_logits & 2u) != 0u;
    int chosen_tok = mi[0];
    float chosen_prob = 1.0f;
    float probs[8];
    if (p.temperature > 0.0f || want_top8_probs || want_conf) {
      const float inv_t = (p.temperature > 0.0f) ? (1.0f / p.temperature) : 1.0f;
      const float m0 = mv[0];
      float z = 0.0f;
      MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
        probs[k] = (mv[k] > -1e20f) ? exp((mv[k] - m0) * inv_t) : 0.0f;
        z += probs[k];
      }
      const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
      MG_UNROLL for (uint k = 0u; k < 8u; ++k) probs[k] *= inv_z;
      if (p.temperature > 0.0f) {
        const float u = mg_markov_philox_u01(p.seed_lo, p.seed_hi, p.step_counter, p.step * 8u + b);
        float cdf = 0.0f;
        uint pick = 0u;
        MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
          cdf += probs[k];
          if (u <= cdf) { pick = k; break; }
        }
        chosen_tok = mi[pick];
        chosen_prob = probs[pick];
      } else {
        chosen_prob = probs[0];
      }
    }
    out_tokens[slot] = chosen_tok;
    prev_tok[b] = chosen_tok;
    if (want_top8_probs) {
      MG_UNROLL for (uint k = 0u; k < 8u; ++k) {
        out_conf[slot * 8ul + k] = probs[k];
      }
    } else if (want_conf) {
      out_conf[slot] = chosen_prob;
    }
  }
}

struct MgRecurrentCarryParams {
  uint M;
  uint D;
  uint flags;
  uint _pad;
};

// Uniform decay-aware ΣΔ error-feedback carry kernel (Theorem 3):
//   s = a * (h_base + h_carry) + u
//   h_base_out  = bfloat(s)
//   h_carry_out = quant_i8_blk64(s - float(h_base_out))
// Works identically for ResNets (a == 1), minGRU (a == 1 - z), and diagonal SSMs.
[[kernel]] void mg_recurrent_carry_step_bf16_i8(
    const device bfloat* h_base [[buffer(0)]],
    const device char* h_carry_q [[buffer(1)]],
    const device half* h_carry_sc [[buffer(2)]],
    const device bfloat* u_in [[buffer(3)]],
    const device bfloat* decay_in [[buffer(4)]],
    device bfloat* out_base [[buffer(5)]],
    device char* out_carry_q [[buffer(6)]],
    device half* out_carry_sc [[buffer(7)]],
    constant MgRecurrentCarryParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint blk = tg.x;
  const uint row = tg.y;
  if (row >= p.M) return;
  const uint n_blk = (p.D + 63u) >> 6u;
  if (blk >= n_blk) return;

  const uint col = blk * 64u + tid;
  const bool valid = (col < p.D);
  const ulong idx = ulong(row) * ulong(p.D) + ulong(col);
  const ulong bidx = ulong(row) * ulong(n_blk) + ulong(blk);
  const bool has_decay = (p.flags & 1u) != 0u;
  const bool zero_carry = (p.flags & 2u) != 0u;
  const bool one_minus_z = (p.flags & 4u) != 0u;

  float rem = 0.0f;
  bfloat qb = bfloat(0.0f);
  if (valid) {
    const float hb = float(h_base[idx]);
    const float hc = zero_carry ? 0.0f : (float(h_carry_q[idx]) * float(h_carry_sc[bidx]));
    const float u = float(u_in[idx]);
    const float a = has_decay ? (one_minus_z ? (1.0f - float(decay_in[idx])) : float(decay_in[idx])) : 1.0f;
    const float s = fma(a, hb + hc, u);
    qb = bfloat(s);
    rem = s - float(qb);
    out_base[idx] = qb;
  }

  threadgroup float sm_max[2];
  float sg_m = simd_max(abs(rem));
  if ((tid & 31u) == 0u) {
    sm_max[sg] = sg_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float blk_max = max(sm_max[0], sm_max[1]);
  const float sc = max(blk_max / 127.0f, 1e-12f);
  if (valid) {
    const float qf = clamp(rint(rem / sc), -127.0f, 127.0f);
    out_carry_q[idx] = char(int(qf));
  }
  if (tid == 0u) {
    out_carry_sc[bidx] = half(sc);
  }
}

// ============================================================================
// 11. Compositional Metal 4 Function-Constant Block-64 GEMV (M=1..4) &
//     Zero-Barrier KS=4 MPP NAX GEMM (M>=5) for ALL (Atom x ScaleFmt x SparseK x LutKind)
//     (Zero hardcoded composite enums, zero MG_INST_BLK64 macro explosion!)
// ============================================================================

constant uint FC_ATOM      [[function_constant(0)]];
constant uint FC_SCALE_FMT [[function_constant(1)]];
constant uint FC_SPARSE_K  [[function_constant(2)]];
constant uint FC_SPARSE_DT [[function_constant(3)]];
constant uint FC_LUT_KIND  [[function_constant(4)]];

inline void mg_blk64_decode16_fc(
    const device uchar* w_data,
    const device uchar* w_scale_raw,
    const threadgroup float* sm_cb,
    ulong blk,
    uint n_row,
    uint sub,
    thread float4& f0,
    thread float4& f1,
    thread float4& f2,
    thread float4& f3) {
  if (FC_ATOM == 0u) {
    // BF16 terminal atom (128B/blk64)
    const device vec<bfloat, 4>* p4 = reinterpret_cast<const device vec<bfloat, 4>*>(w_data + blk * 128ul) + sub * 4u;
    f0 = float4(p4[0]); f1 = float4(p4[1]); f2 = float4(p4[2]); f3 = float4(p4[3]);
    return;
  }
  if (FC_ATOM == 5u) {
    // FP4_E2M1 (NVFP4: 32B/blk64 + 4x FP8 E4M3 blk16 scales + optional global scale in sm_cb[0])
    const float g_sc = (FC_LUT_KIND == 2u) ? sm_cb[0] : 1.0f;
    const float sc = mg_e4m3_decode(w_scale_raw[blk * 4ul + sub]) * g_sc;
    const uint2 w = reinterpret_cast<const device uint2*>(w_data + blk * 32ul)[sub];
    const uint a = w.x, b = w.y;
    f0 = float4(mg_e2m1_decode(a & 15u), mg_e2m1_decode((a >> 4u) & 15u),
                mg_e2m1_decode((a >> 8u) & 15u), mg_e2m1_decode((a >> 12u) & 15u)) * sc;
    f1 = float4(mg_e2m1_decode((a >> 16u) & 15u), mg_e2m1_decode((a >> 20u) & 15u),
                mg_e2m1_decode((a >> 24u) & 15u), mg_e2m1_decode((a >> 28u) & 15u)) * sc;
    f2 = float4(mg_e2m1_decode(b & 15u), mg_e2m1_decode((b >> 4u) & 15u),
                mg_e2m1_decode((b >> 8u) & 15u), mg_e2m1_decode((b >> 12u) & 15u)) * sc;
    f3 = float4(mg_e2m1_decode((b >> 16u) & 15u), mg_e2m1_decode((b >> 20u) & 15u),
                mg_e2m1_decode((b >> 24u) & 15u), mg_e2m1_decode((b >> 28u) & 15u)) * sc;
    return;
  }
  if (FC_ATOM == 6u) {
    // FP8_E4M3 (MXFP8: 64B/blk64 + 2x E8M0 blk32 scales)
    const float sc = mg_e8m0_decode(w_scale_raw[blk * 2ul + (sub >> 1u)]);
    const device uchar* p8 = w_data + blk * 64ul + sub * 16ul;
    f0 = float4(mg_e4m3_decode(p8[0]), mg_e4m3_decode(p8[1]), mg_e4m3_decode(p8[2]), mg_e4m3_decode(p8[3])) * sc;
    f1 = float4(mg_e4m3_decode(p8[4]), mg_e4m3_decode(p8[5]), mg_e4m3_decode(p8[6]), mg_e4m3_decode(p8[7])) * sc;
    f2 = float4(mg_e4m3_decode(p8[8]), mg_e4m3_decode(p8[9]), mg_e4m3_decode(p8[10]), mg_e4m3_decode(p8[11])) * sc;
    f3 = float4(mg_e4m3_decode(p8[12]), mg_e4m3_decode(p8[13]), mg_e4m3_decode(p8[14]), mg_e4m3_decode(p8[15])) * sc;
    return;
  }
  if (FC_ATOM == 7u) {
    // INT4_ASYM_ZP (32B/blk64 + (half scale, half zp) per blk64)
    const device half* sp = reinterpret_cast<const device half*>(w_scale_raw);
    const float sc = float(sp[blk * 2ul]);
    const float zp = float(sp[blk * 2ul + 1ul]);
    const uint2 w = reinterpret_cast<const device uint2*>(w_data + blk * 32ul)[sub];
    const uint a = w.x, b = w.y;
    f0 = float4(float(a & 15u), float((a >> 4u) & 15u), float((a >> 8u) & 15u), float((a >> 12u) & 15u)) * sc + zp;
    f1 = float4(float((a >> 16u) & 15u), float((a >> 20u) & 15u), float((a >> 24u) & 15u), float((a >> 28u) & 15u)) * sc + zp;
    f2 = float4(float(b & 15u), float((b >> 4u) & 15u), float((b >> 8u) & 15u), float((b >> 12u) & 15u)) * sc + zp;
    f3 = float4(float((b >> 16u) & 15u), float((b >> 20u) & 15u), float((b >> 24u) & 15u), float((b >> 28u) & 15u)) * sc + zp;
    return;
  }
  const float sc = (FC_SCALE_FMT == 5u)
      ? reinterpret_cast<const device float*>(w_scale_raw)[n_row]
      : float(reinterpret_cast<const device half*>(w_scale_raw)[blk]);
  if (FC_ATOM == 4u) {
    // LUT4_16 (4b index into 16-entry SRAM float codebook)
    const uint2 w = reinterpret_cast<const device uint2*>(w_data + blk * 32ul)[sub];
    const uint a = w.x, b = w.y;
    f0 = float4(sm_cb[a & 15u], sm_cb[(a >> 4u) & 15u],
                sm_cb[(a >> 8u) & 15u], sm_cb[(a >> 12u) & 15u]) * sc;
    f1 = float4(sm_cb[(a >> 16u) & 15u], sm_cb[(a >> 20u) & 15u],
                sm_cb[(a >> 24u) & 15u], sm_cb[(a >> 28u) & 15u]) * sc;
    f2 = float4(sm_cb[b & 15u], sm_cb[(b >> 4u) & 15u],
                sm_cb[(b >> 8u) & 15u], sm_cb[(b >> 12u) & 15u]) * sc;
    f3 = float4(sm_cb[(b >> 16u) & 15u], sm_cb[(b >> 20u) & 15u],
                sm_cb[(b >> 24u) & 15u], sm_cb[(b >> 28u) & 15u]) * sc;
  } else if (FC_ATOM == 1u) {
    // INT4_SYM (+8 offset)
    const uint2 w = reinterpret_cast<const device uint2*>(w_data + blk * 32ul)[sub];
    const uint a = w.x, b = w.y;
    f0 = float4(int(a & 15u) - 8, int((a >> 4u) & 15u) - 8,
                int((a >> 8u) & 15u) - 8, int((a >> 12u) & 15u) - 8) * sc;
    f1 = float4(int((a >> 16u) & 15u) - 8, int((a >> 20u) & 15u) - 8,
                int((a >> 24u) & 15u) - 8, int((a >> 28u) & 15u) - 8) * sc;
    f2 = float4(int(b & 15u) - 8, int((b >> 4u) & 15u) - 8,
                int((b >> 8u) & 15u) - 8, int((b >> 12u) & 15u) - 8) * sc;
    f3 = float4(int((b >> 16u) & 15u) - 8, int((b >> 20u) & 15u) - 8,
                int((b >> 24u) & 15u) - 8, int((b >> 28u) & 15u) - 8) * sc;
  } else if (FC_ATOM == 2u) {
    // INT6_SYM (48B/blk64, +31 offset)
    const device uint* p32 = reinterpret_cast<const device uint*>(w_data + blk * 48ul) + sub * 3u;
    const uint w0 = p32[0], w1 = p32[1], w2 = p32[2];
    f0 = float4(int(w0 & 63u) - 31, int((w0 >> 6u) & 63u) - 31,
                int((w0 >> 12u) & 63u) - 31, int((w0 >> 18u) & 63u) - 31) * sc;
    const uint e4 = (w0 >> 24u) & 63u;
    const uint e5 = ((w0 >> 30u) & 3u) | ((w1 & 15u) << 2u);
    const uint e6 = (w1 >> 4u) & 63u;
    const uint e7 = (w1 >> 10u) & 63u;
    f1 = float4(int(e4) - 31, int(e5) - 31, int(e6) - 31, int(e7) - 31) * sc;
    const uint e8 = (w1 >> 16u) & 63u;
    const uint e9 = (w1 >> 22u) & 63u;
    const uint e10 = ((w1 >> 28u) & 15u) | ((w2 & 3u) << 4u);
    const uint e11 = (w2 >> 2u) & 63u;
    f2 = float4(int(e8) - 31, int(e9) - 31, int(e10) - 31, int(e11) - 31) * sc;
    f3 = float4(int((w2 >> 8u) & 63u) - 31, int((w2 >> 14u) & 63u) - 31,
                int((w2 >> 20u) & 63u) - 31, int((w2 >> 26u) & 63u) - 31) * sc;
  } else {
    // INT8_SYM (64B/blk64)
    const device vec<int8_t, 4>* q4 = reinterpret_cast<const device vec<int8_t, 4>*>(w_data + blk * 64ul) + sub * 4u;
    f0 = float4(q4[0]) * sc;
    f1 = float4(q4[1]) * sc;
    f2 = float4(q4[2]) * sc;
    f3 = float4(q4[3]) * sc;
  }
}

inline float mg_read_sparse_val_fc(const device uchar* vp) {
  if (FC_SPARSE_DT == 0u) {
    return float(as_type<bfloat>(ushort(uint(vp[0]) | (uint(vp[1]) << 8u))));
  }
  if (FC_SPARSE_DT == 1u) {
    return float(as_type<half>(ushort(uint(vp[0]) | (uint(vp[1]) << 8u))));
  }
  return as_type<float>(uint(vp[0]) | (uint(vp[1]) << 8u) | (uint(vp[2]) << 16u) | (uint(vp[3]) << 24u));
}

// 11a. Inline Walsh-antithetic FWHT-64 prologue when basis was not hoisted in IR.
[[kernel]] void mg_wcodec_rot_x_bf16(
    const device bfloat* X_in [[buffer(0)]],
    device bfloat* X_out [[buffer(1)]],
    constant uint* cfg [[buffer(2)]], // [0]=M, [1]=K, [2]=walsh_row
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = cfg[0], K = cfg[1], walsh_row = cfg[2];
  const uint m = group.y;
  const uint kb = group.x * 4u + sg;
  if (m >= M || kb * 64u >= K) return;
  const ulong off = ulong(m) * ulong(K) + ulong(kb) * 64ul;
  float a = float(X_in[off + lane * 2u]);
  float b = float(X_in[off + lane * 2u + 1u]);
  mg_rad_fwht64_simd(a, b, lane, true, false, walsh_row);
  X_out[off + lane * 2u] = bfloat(a);
  X_out[off + lane * 2u + 1u] = bfloat(b);
}

// 11b. Function-Constant-Specialized Coalesced 4-lanes/block64 GEMV (M = 1..TM, single-pass, K % 64 == 0).
template <int TM>
[[kernel]] void mg_wcodec_blk64_gemv_fc_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale_raw [[buffer(2)]],
    const device uchar* w_meta [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint n = group * sg_per_tg + sg;
  const uint M = p.M, N = p.N, K = p.K;
  threadgroup float sm_cb[16];
  if (FC_LUT_KIND == 1u) {
    const uint tid_loc = sg * 32u + lane;
    if (tid_loc < 16u) sm_cb[tid_loc] = reinterpret_cast<const device float*>(w_meta)[tid_loc];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (FC_LUT_KIND == 2u) {
    if (sg == 0u && lane == 0u) sm_cb[0] = reinterpret_cast<const device float*>(w_meta)[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (n >= N) return;

  const uint kb_total = K >> 6u;
  const ulong row_blk0 = ulong(n) * ulong(kb_total);
  const uint b_loc = lane >> 2u;
  const uint sub = lane & 3u;

  const ulong hdr_b = (FC_LUT_KIND == 1u) ? 64ul : ((FC_LUT_KIND == 2u) ? 16ul : 0ul);
  const ulong val_b = (FC_SPARSE_DT == 2u) ? 4ul : 2ul;
  const ulong rec_b = ulong(FC_SPARSE_K) * (1ul + val_b);

  float acc[TM];
  const device bfloat* xr[TM];
  const device vec<bfloat, 4>* x4p[TM];
  MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
    acc[m] = 0.0f;
    const ulong mo = ulong(min(m, M - 1u)) * ulong(K);
    xr[m] = X + mo;
    x4p[m] = reinterpret_cast<const device vec<bfloat, 4>*>(X + mo);
  }
  for (uint kb = b_loc; kb < kb_total; kb += 8u) {
    const ulong blk = row_blk0 + ulong(kb);
    float4 f0, f1, f2, f3;
    mg_blk64_decode16_fc(w_data, w_scale_raw, sm_cb, blk, n, sub, f0, f1, f2, f3);
    const uint k4 = (kb << 4u) + (sub << 2u);
    MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
      const device vec<bfloat, 4>* x4 = x4p[m] + k4;
      acc[m] += dot(f0, float4(x4[0])) + dot(f1, float4(x4[1]))
              + dot(f2, float4(x4[2])) + dot(f3, float4(x4[3]));
    }
    if (FC_SPARSE_K > 0u && sub < FC_SPARSE_K) {
      const device uchar* mp = w_meta + hdr_b + blk * rec_b;
      for (uint si = sub; si < FC_SPARSE_K; si += 4u) {
        const uint col = (kb << 6u) + (uint(mp[si]) & 63u);
        const float sv = mg_read_sparse_val_fc(mp + FC_SPARSE_K + si * val_b);
        MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
          acc[m] = fma(sv, float(xr[m][col]), acc[m]);
        }
      }
    }
  }

  MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
    if (m < M) {
      float v = simd_sum(acc[m]);
      if (lane == 0u) {
        const ulong at = ulong(m) * ulong(N) + ulong(n);
        if (p.accum_out != 0u) v += float(Y[at]);
        if (p.softcap > 0.0f) v = p.softcap * mg_tanh_safe(v / p.softcap);
        Y[at] = bfloat(v);
      }
    }
  }
}

template [[host_name("mg_wcodec_blk64_gemv_fc")]] [[kernel]]
void mg_wcodec_blk64_gemv_fc_t<4>(
    const device bfloat*, const device uchar*, const device uchar*, const device uchar*,
    device bfloat*, constant MgWcodecGemmParams&, uint, uint, uint, uint);

template [[host_name("mg_wcodec_blk64_gemv_fc_m8")]] [[kernel]]
void mg_wcodec_blk64_gemv_fc_t<8>(
    const device bfloat*, const device uchar*, const device uchar*, const device uchar*,
    device bfloat*, constant MgWcodecGemmParams&, uint, uint, uint, uint);

// 11b2. Function-Constant-Specialized Fused Gate + Up + GeGLU/SwiGLU GEMV (M = 1..TM, K % 64 == 0).
template <int TM>
[[kernel]] void mg_wcodec_blk64_gate_up_act_fc_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* wg_data [[buffer(1)]],
    const device uchar* wg_scale [[buffer(2)]],
    const device uchar* wg_meta [[buffer(3)]],
    const device uchar* wu_data [[buffer(4)]],
    const device uchar* wu_scale [[buffer(5)]],
    const device uchar* wu_meta [[buffer(6)]],
    device bfloat* Y [[buffer(7)]],
    constant MgWcodecGemmParams& p [[buffer(8)]],
    constant uint& act_mode [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint n = group * sg_per_tg + sg;
  const uint M = p.M, N = p.N, K = p.K;
  threadgroup float sm_cb_g[16];
  threadgroup float sm_cb_u[16];
  if (FC_LUT_KIND == 1u) {
    const uint tid_loc = sg * 32u + lane;
    if (tid_loc < 16u) {
      sm_cb_g[tid_loc] = reinterpret_cast<const device float*>(wg_meta)[tid_loc];
      sm_cb_u[tid_loc] = reinterpret_cast<const device float*>(wu_meta)[tid_loc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (FC_LUT_KIND == 2u) {
    if (sg == 0u && lane == 0u) {
      sm_cb_g[0] = reinterpret_cast<const device float*>(wg_meta)[0];
      sm_cb_u[0] = reinterpret_cast<const device float*>(wu_meta)[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (n >= N) return;

  const uint kb_total = K >> 6u;
  const ulong row_blk0 = ulong(n) * ulong(kb_total);
  const uint b_loc = lane >> 2u;
  const uint sub = lane & 3u;

  const ulong hdr_b = (FC_LUT_KIND == 1u) ? 64ul : ((FC_LUT_KIND == 2u) ? 16ul : 0ul);
  const ulong val_b = (FC_SPARSE_DT == 2u) ? 4ul : 2ul;
  const ulong rec_b = ulong(FC_SPARSE_K) * (1ul + val_b);

  float ag[TM];
  float au[TM];
  const device bfloat* xr[TM];
  const device vec<bfloat, 4>* x4p[TM];
  MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
    ag[m] = 0.0f;
    au[m] = 0.0f;
    const ulong mo = ulong(min(m, M - 1u)) * ulong(K);
    xr[m] = X + mo;
    x4p[m] = reinterpret_cast<const device vec<bfloat, 4>*>(X + mo);
  }
  for (uint kb = b_loc; kb < kb_total; kb += 8u) {
    const ulong blk = row_blk0 + ulong(kb);
    const uint k4 = (kb << 4u) + (sub << 2u);
    float4 w0, w1, w2, w3;
    mg_blk64_decode16_fc(wg_data, wg_scale, sm_cb_g, blk, n, sub, w0, w1, w2, w3);
    MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
      const device vec<bfloat, 4>* x4 = x4p[m] + k4;
      ag[m] += dot(w0, float4(x4[0])) + dot(w1, float4(x4[1]))
             + dot(w2, float4(x4[2])) + dot(w3, float4(x4[3]));
    }
    mg_blk64_decode16_fc(wu_data, wu_scale, sm_cb_u, blk, n, sub, w0, w1, w2, w3);
    MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
      const device vec<bfloat, 4>* x4 = x4p[m] + k4;
      au[m] += dot(w0, float4(x4[0])) + dot(w1, float4(x4[1]))
             + dot(w2, float4(x4[2])) + dot(w3, float4(x4[3]));
    }
    if (FC_SPARSE_K > 0u && sub < FC_SPARSE_K) {
      const device uchar* mpg = wg_meta + hdr_b + blk * rec_b;
      const device uchar* mpu = wu_meta + hdr_b + blk * rec_b;
      for (uint si = sub; si < FC_SPARSE_K; si += 4u) {
        const uint colg = (kb << 6u) + (uint(mpg[si]) & 63u);
        const float svg = mg_read_sparse_val_fc(mpg + FC_SPARSE_K + si * val_b);
        const uint colu = (kb << 6u) + (uint(mpu[si]) & 63u);
        const float svu = mg_read_sparse_val_fc(mpu + FC_SPARSE_K + si * val_b);
        MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
          ag[m] = fma(svg, float(xr[m][colg]), ag[m]);
          au[m] = fma(svu, float(xr[m][colu]), au[m]);
        }
      }
    }
  }

  MG_UNROLL for (uint m = 0u; m < uint(TM); ++m) {
    if (m < M) {
      float g = simd_sum(ag[m]);
      float u = simd_sum(au[m]);
      if (lane == 0u) {
        float a = (act_mode == 2u) ? (g / (1.0f + exp(-g))) : mg_gelu_approx(g);
        Y[ulong(m) * ulong(N) + ulong(n)] = bfloat(a * u);
      }
    }
  }
}

template [[host_name("mg_wcodec_blk64_gate_up_act_fc")]] [[kernel]]
void mg_wcodec_blk64_gate_up_act_fc_t<4>(
    const device bfloat*, const device uchar*, const device uchar*, const device uchar*,
    const device uchar*, const device uchar*, const device uchar*,
    device bfloat*, constant MgWcodecGemmParams&, constant uint&, uint, uint, uint, uint);

template [[host_name("mg_wcodec_blk64_gate_up_act_fc_m8")]] [[kernel]]
void mg_wcodec_blk64_gate_up_act_fc_t<8>(
    const device bfloat*, const device uchar*, const device uchar*, const device uchar*,
    const device uchar*, const device uchar*, const device uchar*,
    device bfloat*, constant MgWcodecGemmParams&, constant uint&, uint, uint, uint, uint);

// 11c. Function-Constant-Specialized Zero-TG-Barrier KS=4 Metal 4 MPP NAX GEMM (M >= 5, K % 64 == 0).
template <int TSM, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_blk64_nax_fc_t(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale_raw [[buffer(2)]],
    const device uchar* w_meta [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  constexpr int TSN = 32;
  constexpr int BK = 64;
  const uint M = p.M, N = p.N, K = p.K;
  const uint k_group = sg_id / uint(SN);
  const uint sn_idx = sg_id % uint(SN);
  const uint m_off = group.x * uint(TSM);
  const uint n_off = (group.y * uint(SN) + sn_idx) * uint(TSN);
  const bool in_bounds = (m_off < M && n_off < N);
  const int s_rows = in_bounds ? int(M - m_off) : 1;
  const int s_cols = in_bounds ? int(N - n_off) : 1;

  threadgroup union {
    bfloat sm_w[4][32 * 64];
    float partials[(KS > 1 ? KS - 1 : 1) * SN * TSM * 32];
  } sh;
  threadgroup float sm_cb[16];
  if (FC_LUT_KIND == 1u) {
    const uint tid_loc = sg_id * 32u + lane;
    if (tid_loc < 16u) sm_cb[tid_loc] = reinterpret_cast<const device float*>(w_meta)[tid_loc];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (FC_LUT_KIND == 2u) {
    if (sg_id == 0u && lane == 0u) sm_cb[0] = reinterpret_cast<const device float*>(w_meta)[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup bfloat* my_w = sh.sm_w[sg_id];

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_x_t = metal::tensor<device bfloat, ext_t, metal::tensor_inline>;
  using tg_w_t = metal::tensor<threadgroup bfloat, ext_t, metal::tensor_inline>;

  dev_x_t tA((device bfloat*)(X + (in_bounds ? ulong(m_off) * ulong(K) : 0ul)), ext_t(int(K), s_rows), str_t{1, int(K)});
  tg_w_t tB(my_w, ext_t(BK, TSN), str_t{1, BK});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&]() { return tB.template slice<BK, TSN>(0, 0); };
  using a_t = decltype(a_chunk(0));
  using b_t = decltype(b_chunk());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      TSM, TSN, BK, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_f = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
  MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) acc_f[i] = 0.0f;

  const uint r_base = lane >> 2u;
  const uint sub = lane & 3u;
  const uint kb_total = K >> 6u;

  const ulong hdr_b = (FC_LUT_KIND == 1u) ? 64ul : ((FC_LUT_KIND == 2u) ? 16ul : 0ul);
  const ulong val_b = (FC_SPARSE_DT == 2u) ? 4ul : 2ul;
  const ulong rec_b = ulong(FC_SPARSE_K) * (1ul + val_b);

  for (uint kb = k_group; kb < kb_total; kb += uint(KS)) {
    MG_UNROLL for (uint rr = 0u; rr < 32u; rr += 8u) {
      const uint r = rr + r_base;
      const uint n_glob = n_off + r;
      threadgroup vec<bfloat, 4>* d4 = reinterpret_cast<threadgroup vec<bfloat, 4>*>(my_w + r * 64u + sub * 16u);
      if (n_glob < N) {
        const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
        float4 f0, f1, f2, f3;
        mg_blk64_decode16_fc(w_data, w_scale_raw, sm_cb, blk, n_glob, sub, f0, f1, f2, f3);
        d4[0] = vec<bfloat, 4>(f0); d4[1] = vec<bfloat, 4>(f1);
        d4[2] = vec<bfloat, 4>(f2); d4[3] = vec<bfloat, 4>(f3);
      } else {
        d4[0] = vec<bfloat, 4>(0); d4[1] = vec<bfloat, 4>(0);
        d4[2] = vec<bfloat, 4>(0); d4[3] = vec<bfloat, 4>(0);
      }
    }
    if (FC_SPARSE_K > 0u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint n_glob = n_off + lane;
      if (n_glob < N) {
        const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
        const device uchar* mp = w_meta + hdr_b + blk * rec_b;
        for (uint si = 0u; si < FC_SPARSE_K; ++si) {
          const uint c_loc = uint(mp[si]) & 63u;
          const float sv = mg_read_sparse_val_fc(mp + FC_SPARSE_K + si * val_b);
          my_w[lane * 64u + c_loc] = bfloat(float(my_w[lane * 64u + c_loc]) + sv);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (in_bounds) {
      auto ta = a_chunk(int(kb * 64u));
      auto tb = b_chunk();
      op.run(ta, tb, acc_f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (KS > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    using tg_p_t = metal::tensor<threadgroup float, ext_t, metal::tensor_inline>;
    constexpr int kBlockSize = TSM * TSN;
    if (k_group > 0u) {
      tg_p_t tP(sh.partials + ((k_group - 1u) * uint(SN) + sn_idx) * uint(kBlockSize), ext_t(TSN, TSM), str_t{1, TSN});
      acc_f.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_group == 0u) {
      for (int g = 0; g < KS - 1; ++g) {
        tg_p_t tP(sh.partials + (uint(g) * uint(SN) + sn_idx) * uint(kBlockSize), ext_t(TSN, TSM), str_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
        part.load(tP);
        MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) acc_f[i] += part[i];
      }
    }
  }

  if (k_group == 0u && in_bounds) {
    if (p.out_dtype == 0u && p.accum_out == 0u && p.softcap <= 0.0f &&
        (m_off + uint(TSM) <= M) && (n_off + uint(TSN) <= N)) {
      auto Dout = op.template get_destination_cooperative_tensor<a_t, b_t, bfloat>();
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) Dout[i] = bfloat(acc_f[i]);
      dev_x_t tD(reinterpret_cast<device bfloat*>(Y) + ulong(m_off) * ulong(N) + ulong(n_off), ext_t(s_cols, s_rows), str_t{1, int(N)});
      auto d = tD.template slice<TSN, TSM>(0, 0);
      Dout.store(d);
    } else {
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) {
        if (acc_f.is_valid_element(i)) {
          auto idx = acc_f.get_multidimensional_index(i);
          uint r_glob = m_off + uint(idx[1]);
          uint c_glob = n_off + uint(idx[0]);
          if (r_glob < M && c_glob < N) {
            mg_apply_out_epilogue(
                Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
                acc_f[i], p.accum_out, p.softcap, p.out_dtype);
          }
        }
      }
    }
  }
}

template [[host_name("mg_wcodec_blk64_nax_fc_16")]] [[kernel]]
void mg_wcodec_blk64_nax_fc_t<16, 1, 4>(
    const device bfloat*, const device uchar*, const device uchar*, const device uchar*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint2);

template [[host_name("mg_wcodec_blk64_nax_fc_32")]] [[kernel]]
void mg_wcodec_blk64_nax_fc_t<32, 1, 4>(
    const device bfloat*, const device uchar*, const device uchar*, const device uchar*,
    device uchar*, constant MgWcodecGemmParams&, uint, uint, uint2);

// 11d. Fused RMSNorm + Walsh-Antithetic FWHT-64 (1 pass, 0 intermediate DRAM/barrier).
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_rmsnorm_fwht64_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant uint* cfg [[buffer(3)]], // [0]=M, [1]=K, [2]=walsh_row, [3]=has_w
    constant float& eps [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint M = cfg[0], K = cfg[1], walsh_row = cfg[2], has_w = cfg[3];
  const uint m = group;
  if (m >= M) return;
  const uint kb_total = K >> 6u;
  const device bfloat* xr = X + ulong(m) * ulong(K);
  device bfloat* yr = Y + ulong(m) * ulong(K);

  threadgroup float sm_ss[8];
  float ss = 0.0f;
  for (uint kb = sg; kb < kb_total; kb += sg_per_tg) {
    const uint off = (kb << 6u) + (lane << 1u);
    float a = float(xr[off]);
    float b = float(xr[off + 1u]);
    ss = fma(a, a, fma(b, b, ss));
  }
  ss = simd_sum(ss);
  if (lane == 0u) sm_ss[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  if (sg == 0u) {
    float v = (lane < sg_per_tg) ? sm_ss[lane] : 0.0f;
    tot = simd_sum(v);
    if (lane == 0u) sm_ss[0] = rsqrt(tot / float(K) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = sm_ss[0];

  for (uint kb = sg; kb < kb_total; kb += sg_per_tg) {
    const uint off = (kb << 6u) + (lane << 1u);
    float a = float(xr[off]) * inv_rms * (has_w ? float(W[off]) : 1.0f);
    float b = float(xr[off + 1u]) * inv_rms * (has_w ? float(W[off + 1u]) : 1.0f);
    mg_rad_fwht64_simd(a, b, lane, true, false, walsh_row);
    yr[off] = bfloat(a);
    yr[off + 1u] = bfloat(b);
  }
}

// 11e. Coalesced [Optional FWHT-64] + Per-Row INT8 Activation Quantizer (BF16 -> int8_t + float SX[M]).
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_wcodec_rot_quant_x_i8(
    const device bfloat* X [[buffer(0)]],
    device int8_t* X_i8 [[buffer(1)]],
    device float* SX [[buffer(2)]],
    constant uint* cfg [[buffer(3)]], // [0]=M, [1]=K, [2]=walsh_row, [3]=do_rot
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sg_per_tg [[simdgroups_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
  const uint M = cfg[0], K = cfg[1], walsh_row = cfg[2], do_rot = cfg[3];
  const uint m = group;
  if (m >= M) return;
  const uint kb_total = K >> 6u;
  const device bfloat* xr = X + ulong(m) * ulong(K);
  device int8_t* yr = X_i8 + ulong(m) * ulong(K);

  threadgroup bfloat sm_buf[8192];
  threadgroup float sm_am[8];
  const bool use_sm = (K <= 8192u);
  float am = 0.0f;
  for (uint kb = sg; kb < kb_total; kb += sg_per_tg) {
    const uint off = (kb << 6u) + (lane << 1u);
    float a = float(xr[off]);
    float b = float(xr[off + 1u]);
    if (do_rot != 0u) mg_rad_fwht64_simd(a, b, lane, true, false, walsh_row);
    am = max(am, max(fabs(a), fabs(b)));
    if (use_sm) {
      sm_buf[off] = bfloat(a);
      sm_buf[off + 1u] = bfloat(b);
    }
  }
  am = simd_max(am);
  if (lane == 0u) sm_am[sg] = am;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < sg_per_tg) ? sm_am[lane] : 0.0f;
    float mx = simd_max(v);
    if (lane == 0u) {
      float sc = max(mx / 127.0f, 1e-8f);
      SX[m] = sc;
      sm_am[0] = 1.0f / sc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_sc = sm_am[0];
  for (uint kb = sg; kb < kb_total; kb += sg_per_tg) {
    const uint off = (kb << 6u) + (lane << 1u);
    float a, b;
    if (use_sm) {
      a = float(sm_buf[off]);
      b = float(sm_buf[off + 1u]);
    } else {
      a = float(xr[off]);
      b = float(xr[off + 1u]);
      if (do_rot != 0u) mg_rad_fwht64_simd(a, b, lane, true, false, walsh_row);
    }
    yr[off] = int8_t(clamp(rint(a * inv_sc), -127.0f, 127.0f));
    yr[off + 1u] = int8_t(clamp(rint(b * inv_sc), -127.0f, 127.0f));
  }
}

// 11f. Double-Buffered 64x64 2x2 Cooperative Compositional BF16 NAX (M >= 64, 2x weight reuse, 1 barrier/K-block).
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_blk64_nax_fc_64(
    const device bfloat* X [[buffer(0)]],
    const device uchar* w_data [[buffer(1)]],
    const device uchar* w_scale_raw [[buffer(2)]],
    const device uchar* w_meta [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 64u;
  const uint col_tg = group.y * 64u;
  if (row_tg >= M || col_tg >= N) return;

  threadgroup bfloat sm_w[2][64 * 64];
  threadgroup float sm_cb[16];
  if (FC_LUT_KIND == 1u) {
    if (tid < 16u) sm_cb[tid] = reinterpret_cast<const device float*>(w_meta)[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (FC_LUT_KIND == 2u) {
    if (tid == 0u) sm_cb[0] = reinterpret_cast<const device float*>(w_meta)[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const uint row = row_tg + sg_r;
  const uint col = col_tg + sg_c;
  const bool in_b = (row < M && col < N);
  const int s_rows = in_b ? int(M - row) : 1;
  const int s_cols = in_b ? int(N - col) : 1;

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_x_t = metal::tensor<device bfloat, ext_t, metal::tensor_inline>;
  using tg_w_t = metal::tensor<threadgroup bfloat, ext_t, metal::tensor_inline>;

  dev_x_t tA((device bfloat*)(X + (in_b ? ulong(row) * ulong(K) : 0ul)), ext_t(int(K), s_rows), str_t{1, int(K)});
  tg_w_t tB0(sm_w[0], ext_t(64, 64), str_t{1, 64});
  tg_w_t tB1(sm_w[1], ext_t(64, 64), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.slice<64, 32>(k, 0); };
  auto b_slice0 = [&]() { return tB0.slice<64, 32>(0, int(sg_c)); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice0());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_f = op.get_destination_cooperative_tensor<a_t, b_t, float>();
  MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) acc_f[i] = 0.0f;

  const uint r_base = lane >> 2u; // 0..7
  const uint sub = lane & 3u;     // 0..3
  const uint kb_total = K >> 6u;
  const ulong hdr_b = (FC_LUT_KIND == 1u) ? 64ul : ((FC_LUT_KIND == 2u) ? 16ul : 0ul);
  const ulong val_b = (FC_SPARSE_DT == 2u) ? 4ul : 2ul;
  const ulong rec_b = ulong(FC_SPARSE_K) * (1ul + val_b);

  auto decode_tile = [&](uint kb, uint buf) {
    threadgroup bfloat* dst_b = sm_w[buf];
    MG_UNROLL for (uint rr = 0u; rr < 16u; rr += 8u) {
      const uint r = sg * 16u + rr + r_base;
      const uint n_glob = col_tg + r;
      threadgroup vec<bfloat, 4>* d4 = reinterpret_cast<threadgroup vec<bfloat, 4>*>(dst_b + r * 64u + sub * 16u);
      if (n_glob < N) {
        const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
        float4 f0, f1, f2, f3;
        mg_blk64_decode16_fc(w_data, w_scale_raw, sm_cb, blk, n_glob, sub, f0, f1, f2, f3);
        d4[0] = vec<bfloat, 4>(f0); d4[1] = vec<bfloat, 4>(f1);
        d4[2] = vec<bfloat, 4>(f2); d4[3] = vec<bfloat, 4>(f3);
      } else {
        d4[0] = vec<bfloat, 4>(0); d4[1] = vec<bfloat, 4>(0);
        d4[2] = vec<bfloat, 4>(0); d4[3] = vec<bfloat, 4>(0);
      }
    }
    if (FC_SPARSE_K > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 64u) {
        const uint n_glob = col_tg + tid;
        if (n_glob < N) {
          const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
          const device uchar* mp = w_meta + hdr_b + blk * rec_b;
          for (uint si = 0u; si < FC_SPARSE_K; ++si) {
            const uint c_loc = uint(mp[si]) & 63u;
            const float sv = mg_read_sparse_val_fc(mp + FC_SPARSE_K + si * val_b);
            dst_b[tid * 64u + c_loc] = bfloat(float(dst_b[tid * 64u + c_loc]) + sv);
          }
        }
      }
    }
  };

  if (kb_total > 0u) {
    decode_tile(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint kb = 0u; kb < kb_total; ++kb) {
    const uint cur = kb & 1u;
    const uint nxt = cur ^ 1u;
    if (in_b) {
      auto ta = a_slice(int(kb * 64u));
      auto tb = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_c)) : tB1.slice<64, 32>(0, int(sg_c));
      op.run(ta, tb, acc_f);
    }
    if (kb + 1u < kb_total) {
      decode_tile(kb + 1u, nxt);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (in_b) {
    if (p.out_dtype == 0u && p.accum_out == 0u && p.softcap <= 0.0f &&
        (row + 32u <= M) && (col + 32u <= N)) {
      auto Dout = op.get_destination_cooperative_tensor<a_t, b_t, bfloat>();
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) Dout[i] = bfloat(acc_f[i]);
      dev_x_t tD(reinterpret_cast<device bfloat*>(Y) + ulong(row) * ulong(N) + ulong(col), ext_t(s_cols, s_rows), str_t{1, int(N)});
      auto d = tD.slice<32, 32>(0, 0);
      Dout.store(d);
    } else {
      MG_UNROLL for (uint16_t i = 0; i < acc_f.get_capacity(); i++) {
        if (acc_f.is_valid_element(i)) {
          auto idx = acc_f.get_multidimensional_index(i);
          uint r_glob = row + uint(idx[1]);
          uint c_glob = col + uint(idx[0]);
          if (r_glob < M && c_glob < N) {
            mg_apply_out_epilogue(
                Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
                acc_f[i], p.accum_out, p.softcap, p.out_dtype);
          }
        }
      }
    }
  }
}

// 11g. Zero-SRAM, Zero-Barrier 64x64 2x2 Direct INT8@INT8 NAX GEMM (Per-Row Scale -> ~140-165 dTOPS on M5 Ultra!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_i8_nax_direct_64(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device int8_t* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 64u;
  const uint col_tg = group.y * 64u;
  if (row_tg >= M || col_tg >= N) return;

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const uint row = row_tg + sg_r;
  const uint col = col_tg + sg_c;
  const bool in_b = (row < M && col < N);
  const int s_rows = in_b ? int(M - row) : 1;
  const int s_cols = in_b ? int(N - col) : 1;

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_i8_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;

  dev_i8_t tA((device int8_t*)(X + (in_b ? ulong(row) * ulong(K) : 0ul)), ext_t(int(K), s_rows), str_t{1, int(K)});
  dev_i8_t tB((device int8_t*)(W + (in_b ? ulong(col) * ulong(K) : 0ul)), ext_t(int(K), s_cols), str_t{1, int(K)});
  auto a_slice = [&](int k) { return tA.slice<64, 32>(k, 0); };
  auto b_slice = [&](int k) { return tB.slice<64, 32>(k, 0); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice(0));

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_i = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) acc_i[i] = 0;

  const uint kb_total = K >> 6u;
  for (uint kb = 0u; kb < kb_total; ++kb) {
    if ((kb & 7u) == 0u) threadgroup_barrier(mem_flags::mem_none);
    if (in_b) {
      auto ta = a_slice(int(kb * 64u));
      auto tb = b_slice(int(kb * 64u));
      op.run(ta, tb, acc_i);
    }
  }

  threadgroup float sm_sx[64];
  threadgroup float sm_sw[64];
  if (tid < 64u) {
    sm_sx[tid] = (row_tg + tid < M) ? SX[row_tg + tid] : 0.0f;
    sm_sw[tid] = (col_tg + tid < N) ? SW[col_tg + tid] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (in_b) {
    MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) {
      if (acc_i.is_valid_element(i)) {
        auto idx = acc_i.get_multidimensional_index(i);
        uint r_loc = sg_r + uint(idx[1]);
        uint c_loc = sg_c + uint(idx[0]);
        uint r_glob = row_tg + r_loc;
        uint c_glob = col_tg + c_loc;
        if (r_glob < M && c_glob < N) {
          float v = float(acc_i[i]) * sm_sx[r_loc] * sm_sw[c_loc];
          mg_apply_out_epilogue(
              Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
              v, p.accum_out, p.softcap, p.out_dtype);
        }
      }
    }
  }
}

// 11g2. Zero-Barrier KS=4 32x32 Direct INT8@INT8 NAX GEMM (high occupancy for small M=32..128 & fine-grained MoE N=768!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_i8_nax_direct_32(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device int8_t* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row = group.x * 32u;
  const uint col = group.y * 32u;
  if (row >= M || col >= N) return;

  const int s_rows = int(M - row);
  const int s_cols = int(N - col);

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_i8_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;

  dev_i8_t tA((device int8_t*)(X + ulong(row) * ulong(K)), ext_t(int(K), s_rows), str_t{1, int(K)});
  dev_i8_t tB((device int8_t*)(W + ulong(col) * ulong(K)), ext_t(int(K), s_cols), str_t{1, int(K)});
  auto a_slice = [&](int k) { return tA.slice<64, 32>(k, 0); };
  auto b_slice = [&](int k) { return tB.slice<64, 32>(k, 0); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice(0));

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_i = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) acc_i[i] = 0;

  const uint kb_total = K >> 6u;
  for (uint kb = sg; kb < kb_total; kb += 4u) {
    auto ta = a_slice(int(kb * 64u));
    auto tb = b_slice(int(kb * 64u));
    op.run(ta, tb, acc_i);
  }

  threadgroup int32_t sm_red[4][32 * 32];
  threadgroup float sm_sx[32];
  threadgroup float sm_sw[32];
  if (tid < 32u) {
    sm_sx[tid] = (row + tid < M) ? SX[row + tid] : 0.0f;
    sm_sw[tid] = (col + tid < N) ? SW[col + tid] : 0.0f;
  }
  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) {
    if (acc_i.is_valid_element(i)) {
      auto idx = acc_i.get_multidimensional_index(i);
      sm_red[sg][uint(idx[1]) * 32u + uint(idx[0])] = acc_i[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < 1024u; e += 128u) {
    const uint r_loc = e >> 5u;
    const uint c_loc = e & 31u;
    const uint r_glob = row + r_loc;
    const uint c_glob = col + c_loc;
    if (r_glob < M && c_glob < N) {
      int32_t tot = sm_red[0][e] + sm_red[1][e] + sm_red[2][e] + sm_red[3][e];
      float v = float(tot) * sm_sx[r_loc] * sm_sw[c_loc];
      mg_apply_out_epilogue(
          Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
          v, p.accum_out, p.softcap, p.out_dtype);
    }
  }
}

// 11h. Double-Buffered 64x64 2x2 Compositional INT8@INT8 NAX (INT4/INT6/INT8 -> int8_t SRAM, per-row or super-block BK=256).
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_i8_nax_fc_64(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device uchar* w_data [[buffer(2)]],
    const device uchar* w_scale [[buffer(3)]],
    device uchar* Y [[buffer(4)]],
    constant MgWcodecGemmParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 64u;
  const uint col_tg = group.y * 64u;
  if (row_tg >= M || col_tg >= N) return;

  threadgroup int8_t sm_w[2][64 * 64];
  threadgroup float sm_sx[64];
  threadgroup float sm_sw[64];
  if (tid < 64u) {
    sm_sx[tid] = (row_tg + tid < M) ? SX[row_tg + tid] : 0.0f;
    sm_sw[tid] = (col_tg + tid < N) ? reinterpret_cast<const device float*>(w_scale)[col_tg + tid] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const uint row = row_tg + sg_r;
  const uint col = col_tg + sg_c;
  const bool in_b = (row < M && col < N);
  const int s_rows = in_b ? int(M - row) : 1;

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_i8_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;
  using tg_i8_t = metal::tensor<threadgroup int8_t, ext_t, metal::tensor_inline>;

  dev_i8_t tA((device int8_t*)(X + (in_b ? ulong(row) * ulong(K) : 0ul)), ext_t(int(K), s_rows), str_t{1, int(K)});
  tg_i8_t tB0(sm_w[0], ext_t(64, 64), str_t{1, 64});
  tg_i8_t tB1(sm_w[1], ext_t(64, 64), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.slice<64, 32>(k, 0); };
  auto b_slice0 = [&]() { return tB0.slice<64, 32>(0, int(sg_c)); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice0());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_i = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) acc_i[i] = 0;

  const uint r_base = lane >> 2u; // 0..7
  const uint sub = lane & 3u;     // 0..3 (16 elems = 4 x char4)
  const uint kb_total = K >> 6u;
  auto unpack_i8_tile = [&](uint kb, uint buf) {
    threadgroup int8_t* dst_b = sm_w[buf];
    MG_UNROLL for (uint rr = 0u; rr < 16u; rr += 8u) {
      const uint r = sg * 16u + rr + r_base;
      const uint n_glob = col_tg + r;
      threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst_b + r * 64u + sub * 16u);
      if (n_glob < N) {
        const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
        if (FC_ATOM == 1u) {
          const uint2 w = reinterpret_cast<const device uint2*>(w_data + blk * 32ul)[sub];
          const uint a = w.x, b = w.y;
          d4[0] = char4(int(a & 15u) - 8, int((a >> 4u) & 15u) - 8,
                        int((a >> 8u) & 15u) - 8, int((a >> 12u) & 15u) - 8);
          d4[1] = char4(int((a >> 16u) & 15u) - 8, int((a >> 20u) & 15u) - 8,
                        int((a >> 24u) & 15u) - 8, int((a >> 28u) & 15u) - 8);
          d4[2] = char4(int(b & 15u) - 8, int((b >> 4u) & 15u) - 8,
                        int((b >> 8u) & 15u) - 8, int((b >> 12u) & 15u) - 8);
          d4[3] = char4(int((b >> 16u) & 15u) - 8, int((b >> 20u) & 15u) - 8,
                        int((b >> 24u) & 15u) - 8, int((b >> 28u) & 15u) - 8);
        } else if (FC_ATOM == 2u) {
          const device uint* p32 = reinterpret_cast<const device uint*>(w_data + blk * 48ul) + sub * 3u;
          const uint w0 = p32[0], w1 = p32[1], w2 = p32[2];
          d4[0] = char4(int(w0 & 63u) - 31, int((w0 >> 6u) & 63u) - 31,
                        int((w0 >> 12u) & 63u) - 31, int((w0 >> 18u) & 63u) - 31);
          const uint e4 = (w0 >> 24u) & 63u;
          const uint e5 = ((w0 >> 30u) & 3u) | ((w1 & 15u) << 2u);
          const uint e6 = (w1 >> 4u) & 63u;
          const uint e7 = (w1 >> 10u) & 63u;
          d4[1] = char4(int(e4) - 31, int(e5) - 31, int(e6) - 31, int(e7) - 31);
          const uint e8 = (w1 >> 16u) & 63u;
          const uint e9 = (w1 >> 22u) & 63u;
          const uint e10 = ((w1 >> 28u) & 15u) | ((w2 & 3u) << 4u);
          const uint e11 = (w2 >> 2u) & 63u;
          d4[2] = char4(int(e8) - 31, int(e9) - 31, int(e10) - 31, int(e11) - 31);
          d4[3] = char4(int((w2 >> 8u) & 63u) - 31, int((w2 >> 14u) & 63u) - 31,
                        int((w2 >> 20u) & 63u) - 31, int((w2 >> 26u) & 63u) - 31);
        } else {
          const device char4* p4 = reinterpret_cast<const device char4*>(w_data + blk * 64ul) + sub * 4u;
          d4[0] = p4[0]; d4[1] = p4[1]; d4[2] = p4[2]; d4[3] = p4[3];
        }
      } else {
        d4[0] = char4(0); d4[1] = char4(0); d4[2] = char4(0); d4[3] = char4(0);
      }
    }
  };

  if (kb_total > 0u) {
    unpack_i8_tile(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint kb = 0u; kb < kb_total; ++kb) {
    const uint cur = kb & 1u;
    const uint nxt = cur ^ 1u;
    if (in_b) {
      auto ta = a_slice(int(kb * 64u));
      auto tb = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_c)) : tB1.slice<64, 32>(0, int(sg_c));
      op.run(ta, tb, acc_i);
    }
    if (kb + 1u < kb_total) {
      unpack_i8_tile(kb + 1u, nxt);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (in_b) {
    MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) {
      if (acc_i.is_valid_element(i)) {
        auto idx = acc_i.get_multidimensional_index(i);
        uint r_loc = sg_r + uint(idx[1]);
        uint c_loc = sg_c + uint(idx[0]);
        uint r_glob = row_tg + r_loc;
        uint c_glob = col_tg + c_loc;
        if (r_glob < M && c_glob < N) {
          float v = float(acc_i[i]) * sm_sx[r_loc] * sm_sw[c_loc];
          mg_apply_out_epilogue(
              Y, ulong(r_glob) * ulong(N) + ulong(c_glob),
              v, p.accum_out, p.softcap, p.out_dtype);
        }
      }
    }
  }
}

// 11h. Bit-Width-Independent GF(2)^6 Register-Packed / SRAM LUT -> INT8@INT8 NAX GEMM.
// Function-constant FC_LUT_BITS (index 10) specializes b in {0 (ATOM_ZERO), 1, 2, 3, 4, 6}
// with ZERO runtime branches in the inner K-loop and ZERO simd_shuffle / dynamic-array spills:
//   - b=1,2: 1x uint32 register lut_w0 -> single 1-cycle shift `(lut_w0 >> (idx << 3))`!
//   - b=3:   2x uint32 registers (lut_w0, lut_w1) -> 1-cycle select + shift!
//   - b=4:   4x uint32 registers (lut_w0..w3) -> 2-level select + shift (0 SRAM reads)!
//   - b=6:   64-byte threadgroup int8_t sm_lut[64] (1 cacheline)!
constant uint FC_LUT_BITS [[function_constant(10)]];
constant uint FC_FUSED_PUB [[function_constant(11)]];
constant uint FC_SPARSE_OUTLIER [[function_constant(12)]];
constant bool FC_HAS_SPARSE_OUTLIER =
    is_function_constant_defined(FC_SPARSE_OUTLIER) && (FC_SPARSE_OUTLIER != 0u);
constant uint FC_SPARSE_OUTLIER_K =
    is_function_constant_defined(FC_SPARSE_OUTLIER) ? FC_SPARSE_OUTLIER : 0u;

constant uint MG_RANS_M_BITS = 10u;
constant uint MG_RANS_M = 1u << MG_RANS_M_BITS;
constant uint MG_RANS_L = 1u << 16u;
constant int MG_MEALY_ALPHA_Q4[8] = { 0, 4, 8, 10, 12, 14, 15, 16 };

inline int32_t mg_wcodec_sparse_outlier_dot_i8(
    const device int8_t* X_row,
    const device uchar* sp_idx,
    const device int8_t* sp_val,
    uint n_glob,
    uint K,
    uint k_out) {
  const uint kb_total = K >> 6u;
  const ulong row_base = ulong(n_glob) * ulong(kb_total) * ulong(k_out);
  int32_t acc = 0;
  for (uint kb = 0u; kb < kb_total; ++kb) {
    const uint k_base = kb << 6u;
    const ulong blk_base = row_base + ulong(kb) * ulong(k_out);
    for (uint si = 0u; si < k_out; ++si) {
      const uint col = k_base + uint(sp_idx[blk_base + si] & 63u);
      acc += int32_t(X_row[col]) * int32_t(sp_val[blk_base + si]);
    }
  }
  return acc;
}

// Bridged Metal 4 int8-codomain unpack/decode helpers for E8/D4 lattice coset,
// dual-stage / 4-stage RVQ, and warp-parallel rANS / Mealy-rANS streams.
inline void mg_wcodec_lattice_e8_unpack_i8(
    const device int8_t* in_z,
    uchar coset_bit,
    thread char4& out_lo,
    thread char4& out_hi) {
  const int c = int(coset_bit & 1u);
  out_lo = char4(
      int8_t(clamp((int(in_z[0]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[1]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[2]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[3]) << 1) + c, -127, 127)));
  out_hi = char4(
      int8_t(clamp((int(in_z[4]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[5]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[6]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[7]) << 1) + c, -127, 127)));
}

inline void mg_wcodec_lattice_e8_unpack_i8(
    int z0,
    int z1,
    uchar coset_bit,
    thread char& out_a,
    thread char& out_b) {
  const int c = int(coset_bit & 1u);
  out_a = char(clamp((z0 << 1) + c, -127, 127));
  out_b = char(clamp((z1 << 1) + c, -127, 127));
}

inline void mg_wcodec_lattice_d4_unpack_i8(
    const device int8_t* in_z,
    uchar coset_bit,
    thread char4& out_v) {
  const int c = int(coset_bit & 1u);
  out_v = char4(
      int8_t(clamp((int(in_z[0]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[1]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[2]) << 1) + c, -127, 127)),
      int8_t(clamp((int(in_z[3]) << 1) + c, -127, 127)));
}

inline void mg_wcodec_lattice_d4_unpack_i8(
    int z0,
    int z1,
    uchar coset_bit,
    thread char& out_a,
    thread char& out_b) {
  const int c = int(coset_bit & 1u);
  out_a = char(clamp((z0 << 1) + c, -127, 127));
  out_b = char(clamp((z1 << 1) + c, -127, 127));
}

inline int8_t mg_wcodec_dual_rvq_unpack_i8(
    const threadgroup int8_t* sm_lut0,
    const threadgroup int8_t* sm_lut1,
    uint i0,
    uint i1,
    uint mask) {
  return int8_t(clamp(int(sm_lut0[i0 & mask]) + int(sm_lut1[i1 & mask]), -127, 127));
}

inline char mg_wcodec_dual_rvq_unpack_i8(
    const threadgroup char* sm_lut0,
    const threadgroup char* sm_lut1,
    uint i0,
    uint i1,
    uint mask) {
  return char(clamp(int(sm_lut0[i0 & mask]) + int(sm_lut1[i1 & mask]), -127, 127));
}

inline char4 mg_wcodec_dual_rvq_unpack_i8(
    const threadgroup char4* tg0,
    const threadgroup char4* tg1,
    uint i0,
    uint i1) {
  return char4(clamp(int4(tg0[i0]) + int4(tg1[i1]), int4(-127), int4(127)));
}

inline void mg_wcodec_dual_rvq4_unpack_i8(
    const threadgroup char4* tg0,
    const threadgroup char4* tg1,
    const threadgroup char4* tg2,
    const threadgroup char4* tg3,
    uchar4 idx,
    thread char4& out_lo,
    thread char4& out_hi) {
  const uint i0 = uint(idx.x) << 1u;
  const uint i1 = uint(idx.y) << 1u;
  const uint i2 = uint(idx.z) << 1u;
  const uint i3 = uint(idx.w) << 1u;
  out_lo = char4(clamp(int4(tg0[i0]) + int4(tg1[i1]) + int4(tg2[i2]) + int4(tg3[i3]), int4(-127), int4(127)));
  out_hi = char4(clamp(int4(tg0[i0 + 1u]) + int4(tg1[i1 + 1u]) + int4(tg2[i2 + 1u]) + int4(tg3[i3 + 1u]), int4(-127), int4(127)));
}

inline int8_t mg_wcodec_rans_decode_i8(
    thread uint& state,
    thread int& ptr,
    const device uint16_t* src_lane,
    const threadgroup uint32_t* tg_lut) {
  const uint slot = state & (MG_RANS_M - 1u);
  const uint packed = tg_lut[slot];
  const int8_t val = int8_t(packed & 0xFFu);
  const uint freq = (packed >> 8u) & 0xFFFu;
  const uint bias = packed >> 20u;
  state = freq * (state >> MG_RANS_M_BITS) + bias;
  if (state < MG_RANS_L) {
    state = (state << 16u) | uint(src_lane[(--ptr) << 5u]);
  }
  return val;
}

inline int8_t mg_wcodec_mealy_rans_decode_i8(
    thread uint& state,
    thread int& ptr,
    const device uint16_t* src_lane,
    const threadgroup uint32_t* tg_lut_ctx0,
    const threadgroup uint32_t* tg_lut_ctx1,
    int8_t prev_i8,
    uint alpha_idx,
    int ctx_thresh_i8,
    bool is_key) {
  const int pv = is_key ? 0 : int(prev_i8);
  const bool use_hi = is_key || (abs(pv) > ctx_thresh_i8);
  const threadgroup uint32_t* tbl = use_hi ? tg_lut_ctx1 : tg_lut_ctx0;
  const int8_t q = mg_wcodec_rans_decode_i8(state, ptr, src_lane, tbl);
  const int pred = (MG_MEALY_ALPHA_Q4[alpha_idx & 7u] * pv) >> 4;
  return int8_t(clamp(pred + int(q), -127, 127));
}

inline void mg_wcodec_pub_arrive(
    device ulong* pub_ring,
    device atomic_uint* pub_done,
    constant uint* pub_cfg,
    uint strip_idx,
    uint tid) {
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    const uint n_strips = pub_cfg[0];
    const uint arrivals = pub_cfg[1];
    const uint rows_per_strip = max(1u, pub_cfg[3]);
    const uint s_idx = (n_strips > 1u) ? (strip_idx / rows_per_strip) : 0u;
    device atomic_uint* ctr = pub_done + s_idx * 16u;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
    if (atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed) == arrivals - 1u) {
      atomic_store_explicit(ctr, 0u, memory_order_relaxed);
      const uint base_i = pub_cfg[4u + s_idx * 2u];
      const uint cnt = pub_cfg[5u + s_idx * 2u];
      for (uint k = 0u; k < cnt; ++k) {
        const ulong tok = ulong(pub_cfg[base_i + k * 3u + 1u]) | (ulong(pub_cfg[base_i + k * 3u + 2u]) << 32);
        ((volatile coherent(system) device ulong*)pub_ring)[ulong(pub_cfg[base_i + k * 3u])] = tok;
      }
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
    }
  }
}

inline int8_t mg_lut_reg_lookup(uint idx, uint w0, uint w1, uint w2, uint w3, const threadgroup int8_t* sm_lut) {
  (void)w1; (void)w2; (void)w3;
  if (FC_LUT_BITS <= 2u) {
    return int8_t((w0 >> ((idx & 3u) << 3u)) & 0xFFu);
  }
  const uint mask = (FC_LUT_BITS <= 6u) ? ((1u << FC_LUT_BITS) - 1u) : 63u;
  return sm_lut[idx & mask];
}

inline int8_t mg_lut_rvq2_lookup(
    uint i0,
    uint i1,
    uint w0_s0,
    uint w0_s1,
    const threadgroup int8_t* sm_lut0,
    const threadgroup int8_t* sm_lut1) {
  if (FC_LUT_BITS <= 2u) {
    const int v0 = int(int8_t((w0_s0 >> ((i0 & 3u) << 3u)) & 0xFFu));
    const int v1 = int(int8_t((w0_s1 >> ((i1 & 3u) << 3u)) & 0xFFu));
    return int8_t(clamp(v0 + v1, -127, 127));
  }
  const uint mask = (FC_LUT_BITS <= 6u) ? ((1u << FC_LUT_BITS) - 1u) : 63u;
  return mg_wcodec_dual_rvq_unpack_i8(sm_lut0, sm_lut1, i0, i1, mask);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_stream_lut_i8_nax_64(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device uchar* w_data [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    const device int8_t* w_lut [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    constant MgWcodecGemmParams& p [[buffer(6)]],
    device uchar* pub_send [[buffer(7), function_constant(FC_FUSED_PUB)]],
    device ulong* pub_ring [[buffer(8), function_constant(FC_FUSED_PUB)]],
    device atomic_uint* pub_done [[buffer(9), function_constant(FC_FUSED_PUB)]],
    constant uint* pub_cfg [[buffer(10), function_constant(FC_FUSED_PUB)]],
    const device uchar* sp_idx [[buffer(11), function_constant(FC_HAS_SPARSE_OUTLIER)]],
    const device int8_t* sp_val [[buffer(12), function_constant(FC_HAS_SPARSE_OUTLIER)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 64u;
  const uint col_tg = group.y * 64u;
  if (row_tg >= M || col_tg >= N) return;

  if (FC_LUT_BITS == 0u) {
    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
      const uint r_glob = row_tg + (idx >> 6u);
      const uint c_glob = col_tg + (idx & 63u);
      if (r_glob < M && c_glob < N) {
        float v = 0.0f;
        if (FC_HAS_SPARSE_OUTLIER) {
          const int32_t sp_i = mg_wcodec_sparse_outlier_dot_i8(
              X + ulong(r_glob) * ulong(K), sp_idx, sp_val, c_glob, K, FC_SPARSE_OUTLIER_K);
          v = float(sp_i) * SX[r_glob] * SW[c_glob];
        }
        const ulong out_off = ulong(r_glob) * ulong(N) + ulong(c_glob);
        mg_apply_out_epilogue(Y, out_off, v, p.accum_out, p.softcap, p.out_dtype);
        if (FC_FUSED_PUB != 0u && pub_cfg[2] != 0u) {
          ((volatile coherent(system) device bfloat*)pub_send)[out_off] = bfloat(v);
        }
      }
    }
    if (FC_FUSED_PUB != 0u) {
      mg_wcodec_pub_arrive(pub_ring, pub_done, pub_cfg, group.x, tid);
    }
    return;
  }

  threadgroup int8_t sm_w[2][64 * 64];
  threadgroup int8_t sm_lut[64];
  threadgroup float sm_sx[64];
  threadgroup float sm_sw[64];
  const uint lut_n = (FC_LUT_BITS <= 6u) ? (1u << FC_LUT_BITS) : 64u;
  if (tid < 64u) {
    sm_sx[tid] = (row_tg + tid < M) ? SX[row_tg + tid] : 0.0f;
    sm_sw[tid] = (col_tg + tid < N) ? SW[col_tg + tid] : 0.0f;
    sm_lut[tid] = (tid < lut_n) ? w_lut[tid] : int8_t(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pack up to 16 int8 codebook entries into 1..4 scalar uint32 registers (1-cycle shift lookup!).
  const device uint* lut32 = reinterpret_cast<const device uint*>(w_lut);
  const uint lw0 = (FC_LUT_BITS <= 4u) ? lut32[0] : 0u;
  const uint lw1 = (FC_LUT_BITS == 3u || FC_LUT_BITS == 4u) ? lut32[1] : 0u;
  const uint lw2 = (FC_LUT_BITS == 4u) ? lut32[2] : 0u;
  const uint lw3 = (FC_LUT_BITS == 4u) ? lut32[3] : 0u;
  auto lut_lookup = [&](uint idx) -> int8_t {
    return mg_lut_reg_lookup(idx, lw0, lw1, lw2, lw3, sm_lut);
  };

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const uint row = row_tg + sg_r;
  const uint col = col_tg + sg_c;
  const bool in_b = (row < M && col < N);
  const int s_rows = in_b ? int(M - row) : 1;

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_i8_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;
  using tg_i8_t = metal::tensor<threadgroup int8_t, ext_t, metal::tensor_inline>;

  dev_i8_t tA((device int8_t*)(X + (in_b ? ulong(row) * ulong(K) : 0ul)), ext_t(int(K), s_rows), str_t{1, int(K)});
  tg_i8_t tB0(sm_w[0], ext_t(64, 64), str_t{1, 64});
  tg_i8_t tB1(sm_w[1], ext_t(64, 64), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.slice<64, 32>(k, 0); };
  auto b_slice0 = [&]() { return tB0.slice<64, 32>(0, int(sg_c)); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice0());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_i = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) acc_i[i] = 0;

  const uint r_base = lane >> 2u;
  const uint sub = lane & 3u;
  const uint kb_total = K >> 6u;
  const ulong blk_bytes = ulong(FC_LUT_BITS) * 8ul;
  auto unpack_lut_tile = [&](uint kb, uint buf) {
    threadgroup int8_t* dst_b = sm_w[buf];
    MG_UNROLL for (uint rr = 0u; rr < 16u; rr += 8u) {
      const uint r = sg * 16u + rr + r_base;
      const uint n_glob = col_tg + r;
      threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst_b + r * 64u + sub * 16u);
      if (n_glob < N) {
        const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
        const device uchar* bp = w_data + blk * blk_bytes;
        if (FC_LUT_BITS == 2u) {
          const uint w = reinterpret_cast<const device uint*>(bp)[sub];
          d4[0] = char4(lut_lookup(w & 3u), lut_lookup((w >> 2u) & 3u), lut_lookup((w >> 4u) & 3u), lut_lookup((w >> 6u) & 3u));
          d4[1] = char4(lut_lookup((w >> 8u) & 3u), lut_lookup((w >> 10u) & 3u), lut_lookup((w >> 12u) & 3u), lut_lookup((w >> 14u) & 3u));
          d4[2] = char4(lut_lookup((w >> 16u) & 3u), lut_lookup((w >> 18u) & 3u), lut_lookup((w >> 20u) & 3u), lut_lookup((w >> 22u) & 3u));
          d4[3] = char4(lut_lookup((w >> 24u) & 3u), lut_lookup((w >> 26u) & 3u), lut_lookup((w >> 28u) & 3u), lut_lookup((w >> 30u) & 3u));
        } else if (FC_LUT_BITS == 4u) {
          const uint2 w = reinterpret_cast<const device uint2*>(bp)[sub];
          const uint a = w.x, b = w.y;
          d4[0] = char4(lut_lookup(a & 15u), lut_lookup((a >> 4u) & 15u), lut_lookup((a >> 8u) & 15u), lut_lookup((a >> 12u) & 15u));
          d4[1] = char4(lut_lookup((a >> 16u) & 15u), lut_lookup((a >> 20u) & 15u), lut_lookup((a >> 24u) & 15u), lut_lookup((a >> 28u) & 15u));
          d4[2] = char4(lut_lookup(b & 15u), lut_lookup((b >> 4u) & 15u), lut_lookup((b >> 8u) & 15u), lut_lookup((b >> 12u) & 15u));
          d4[3] = char4(lut_lookup((b >> 16u) & 15u), lut_lookup((b >> 20u) & 15u), lut_lookup((b >> 24u) & 15u), lut_lookup((b >> 28u) & 15u));
        } else if (FC_LUT_BITS == 6u) {
          const device uint* p32 = reinterpret_cast<const device uint*>(bp) + sub * 3u;
          const uint w0 = p32[0], w1 = p32[1], w2 = p32[2];
          d4[0] = char4(lut_lookup(w0 & 63u), lut_lookup((w0 >> 6u) & 63u), lut_lookup((w0 >> 12u) & 63u), lut_lookup((w0 >> 18u) & 63u));
          d4[1] = char4(lut_lookup((w0 >> 24u) & 63u), lut_lookup(((w0 >> 30u) & 3u) | ((w1 & 15u) << 2u)), lut_lookup((w1 >> 4u) & 63u), lut_lookup((w1 >> 10u) & 63u));
          d4[2] = char4(lut_lookup((w1 >> 16u) & 63u), lut_lookup((w1 >> 22u) & 63u), lut_lookup(((w1 >> 28u) & 15u) | ((w2 & 3u) << 4u)), lut_lookup((w2 >> 2u) & 63u));
          d4[3] = char4(lut_lookup((w2 >> 8u) & 63u), lut_lookup((w2 >> 14u) & 63u), lut_lookup((w2 >> 20u) & 63u), lut_lookup((w2 >> 26u) & 63u));
        } else if (FC_LUT_BITS == 1u) {
          const ushort w = reinterpret_cast<const device ushort*>(bp)[sub];
          d4[0] = char4(lut_lookup(w & 1u), lut_lookup((w >> 1u) & 1u), lut_lookup((w >> 2u) & 1u), lut_lookup((w >> 3u) & 1u));
          d4[1] = char4(lut_lookup((w >> 4u) & 1u), lut_lookup((w >> 5u) & 1u), lut_lookup((w >> 6u) & 1u), lut_lookup((w >> 7u) & 1u));
          d4[2] = char4(lut_lookup((w >> 8u) & 1u), lut_lookup((w >> 9u) & 1u), lut_lookup((w >> 10u) & 1u), lut_lookup((w >> 11u) & 1u));
          d4[3] = char4(lut_lookup((w >> 12u) & 1u), lut_lookup((w >> 13u) & 1u), lut_lookup((w >> 14u) & 1u), lut_lookup((w >> 15u) & 1u));
        } else {
          const device uchar* sbp = bp + sub * 6u;
          const uint lo = uint(sbp[0]) | (uint(sbp[1]) << 8u) | (uint(sbp[2]) << 16u) | (uint(sbp[3]) << 24u);
          const uint hi = uint(sbp[4]) | (uint(sbp[5]) << 8u);
          d4[0] = char4(lut_lookup(lo & 7u), lut_lookup((lo >> 3u) & 7u), lut_lookup((lo >> 6u) & 7u), lut_lookup((lo >> 9u) & 7u));
          d4[1] = char4(lut_lookup((lo >> 12u) & 7u), lut_lookup((lo >> 15u) & 7u), lut_lookup((lo >> 18u) & 7u), lut_lookup((lo >> 21u) & 7u));
          d4[2] = char4(lut_lookup((lo >> 24u) & 7u), lut_lookup((lo >> 27u) & 7u), lut_lookup(((lo >> 30u) & 3u) | ((hi & 1u) << 2u)), lut_lookup((hi >> 1u) & 7u));
          d4[3] = char4(lut_lookup((hi >> 4u) & 7u), lut_lookup((hi >> 7u) & 7u), lut_lookup((hi >> 10u) & 7u), lut_lookup((hi >> 13u) & 7u));
        }
      } else {
        d4[0] = char4(0); d4[1] = char4(0); d4[2] = char4(0); d4[3] = char4(0);
      }
    }
  };

  if (kb_total > 0u) {
    unpack_lut_tile(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint kb = 0u; kb < kb_total; ++kb) {
    const uint cur = kb & 1u;
    const uint nxt = cur ^ 1u;
    if (in_b) {
      auto ta = a_slice(int(kb * 64u));
      auto tb = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_c)) : tB1.slice<64, 32>(0, int(sg_c));
      op.run(ta, tb, acc_i);
    }
    if (kb + 1u < kb_total) {
      unpack_lut_tile(kb + 1u, nxt);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (in_b) {
    MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) {
      if (acc_i.is_valid_element(i)) {
        auto idx = acc_i.get_multidimensional_index(i);
        uint r_loc = sg_r + uint(idx[1]);
        uint c_loc = sg_c + uint(idx[0]);
        uint r_glob = row_tg + r_loc;
        uint c_glob = col_tg + c_loc;
        if (r_glob < M && c_glob < N) {
          int32_t total_i = acc_i[i];
          if (FC_HAS_SPARSE_OUTLIER) {
            total_i += mg_wcodec_sparse_outlier_dot_i8(
                X + ulong(r_glob) * ulong(K), sp_idx, sp_val, c_glob, K, FC_SPARSE_OUTLIER_K);
          }
          float v = float(total_i) * sm_sx[r_loc] * sm_sw[c_loc];
          const ulong out_off = ulong(r_glob) * ulong(N) + ulong(c_glob);
          mg_apply_out_epilogue(Y, out_off, v, p.accum_out, p.softcap, p.out_dtype);
          if (FC_FUSED_PUB != 0u && pub_cfg[2] != 0u) {
            ((volatile coherent(system) device bfloat*)pub_send)[out_off] = bfloat(v);
          }
        }
      }
    }
  }
  if (FC_FUSED_PUB != 0u) {
    mg_wcodec_pub_arrive(pub_ring, pub_done, pub_cfg, group.x, tid);
  }
}

// 11i. Small-M (M <= 32) 32x32 4-SG Split-K Register-Packed / SRAM LUT -> INT8@INT8 NAX GEMM!
// Launches 2x as many threadgroups (N/32 = 128 TGs on N=4096 -> saturates all 80 M5 Ultra GPU cores!)
// with 4 simdgroups splitting K in parallel (zero inner-K barrier, 1 single final reduction!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_stream_lut_i8_nax_32_ks4(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device uchar* w_data [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    const device int8_t* w_lut [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    constant MgWcodecGemmParams& p [[buffer(6)]],
    device uchar* pub_send [[buffer(7), function_constant(FC_FUSED_PUB)]],
    device ulong* pub_ring [[buffer(8), function_constant(FC_FUSED_PUB)]],
    device atomic_uint* pub_done [[buffer(9), function_constant(FC_FUSED_PUB)]],
    constant uint* pub_cfg [[buffer(10), function_constant(FC_FUSED_PUB)]],
    const device uchar* sp_idx [[buffer(11), function_constant(FC_HAS_SPARSE_OUTLIER)]],
    const device int8_t* sp_val [[buffer(12), function_constant(FC_HAS_SPARSE_OUTLIER)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 32u;
  const uint col_tg = group.y * 32u;
  if (row_tg >= M || col_tg >= N) return;

  if (FC_LUT_BITS == 0u) {
    for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
      const uint r_glob = row_tg + (idx >> 5u);
      const uint c_glob = col_tg + (idx & 31u);
      if (r_glob < M && c_glob < N) {
        float v = 0.0f;
        if (FC_HAS_SPARSE_OUTLIER) {
          const int32_t sp_i = mg_wcodec_sparse_outlier_dot_i8(
              X + ulong(r_glob) * ulong(K), sp_idx, sp_val, c_glob, K, FC_SPARSE_OUTLIER_K);
          v = float(sp_i) * SX[r_glob] * SW[c_glob];
        }
        const ulong out_off = ulong(r_glob) * ulong(N) + ulong(c_glob);
        mg_apply_out_epilogue(Y, out_off, v, p.accum_out, p.softcap, p.out_dtype);
        if (FC_FUSED_PUB != 0u && pub_cfg[2] != 0u) {
          ((volatile coherent(system) device bfloat*)pub_send)[out_off] = bfloat(v);
        }
      }
    }
    if (FC_FUSED_PUB != 0u) {
      mg_wcodec_pub_arrive(pub_ring, pub_done, pub_cfg, group.x, tid);
    }
    return;
  }

  threadgroup int8_t sm_w[4][32 * 64]; // private 2 KiB per SG -> ZERO threadgroup barrier in K-loop!
  threadgroup int8_t sm_lut[64];
  threadgroup int32_t sm_red[4][32 * 32];
  threadgroup float sm_sx[32];
  threadgroup float sm_sw[32];
  const uint lut_n = (FC_LUT_BITS <= 6u) ? (1u << FC_LUT_BITS) : 64u;
  if (tid < 32u) {
    sm_sx[tid] = (row_tg + tid < M) ? SX[row_tg + tid] : 0.0f;
    sm_sw[tid] = (col_tg + tid < N) ? SW[col_tg + tid] : 0.0f;
  }
  if (tid < 64u) {
    sm_lut[tid] = (tid < lut_n) ? w_lut[tid] : int8_t(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device uint* lut32 = reinterpret_cast<const device uint*>(w_lut);
  const uint lw0 = (FC_LUT_BITS <= 4u) ? lut32[0] : 0u;
  const uint lw1 = (FC_LUT_BITS == 3u || FC_LUT_BITS == 4u) ? lut32[1] : 0u;
  const uint lw2 = (FC_LUT_BITS == 4u) ? lut32[2] : 0u;
  const uint lw3 = (FC_LUT_BITS == 4u) ? lut32[3] : 0u;
  auto lut_lookup = [&](uint idx) -> int8_t {
    return mg_lut_reg_lookup(idx, lw0, lw1, lw2, lw3, sm_lut);
  };

  const int s_rows = int(M - row_tg);
  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_i8_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;
  using tg_i8_t = metal::tensor<threadgroup int8_t, ext_t, metal::tensor_inline>;

  dev_i8_t tA((device int8_t*)(X + ulong(row_tg) * ulong(K)), ext_t(int(K), s_rows), str_t{1, int(K)});
  tg_i8_t tB(sm_w[sg], ext_t(64, 32), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.slice<64, 32>(k, 0); };
  auto b_slice = [&]() { return tB.slice<64, 32>(0, 0); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_i = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) acc_i[i] = 0;

  const uint r_base = lane >> 2u; // 0..7
  const uint sub = lane & 3u;     // 0..3
  const uint kb_total = K >> 6u;
  const ulong blk_bytes = ulong(FC_LUT_BITS) * 8ul;
  threadgroup int8_t* dst_b = sm_w[sg];

  for (uint kb = sg; kb < kb_total; kb += 4u) {
    MG_UNROLL for (uint rr = 0u; rr < 32u; rr += 8u) {
      const uint r = rr + r_base;
      const uint n_glob = col_tg + r;
      threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst_b + r * 64u + sub * 16u);
      if (n_glob < N) {
        const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
        const device uchar* bp = w_data + blk * blk_bytes;
        if (FC_LUT_BITS == 2u) {
          const uint w = reinterpret_cast<const device uint*>(bp)[sub];
          d4[0] = char4(lut_lookup(w & 3u), lut_lookup((w >> 2u) & 3u), lut_lookup((w >> 4u) & 3u), lut_lookup((w >> 6u) & 3u));
          d4[1] = char4(lut_lookup((w >> 8u) & 3u), lut_lookup((w >> 10u) & 3u), lut_lookup((w >> 12u) & 3u), lut_lookup((w >> 14u) & 3u));
          d4[2] = char4(lut_lookup((w >> 16u) & 3u), lut_lookup((w >> 18u) & 3u), lut_lookup((w >> 20u) & 3u), lut_lookup((w >> 22u) & 3u));
          d4[3] = char4(lut_lookup((w >> 24u) & 3u), lut_lookup((w >> 26u) & 3u), lut_lookup((w >> 28u) & 3u), lut_lookup((w >> 30u) & 3u));
        } else if (FC_LUT_BITS == 4u) {
          const uint2 w = reinterpret_cast<const device uint2*>(bp)[sub];
          const uint a = w.x, b = w.y;
          d4[0] = char4(lut_lookup(a & 15u), lut_lookup((a >> 4u) & 15u), lut_lookup((a >> 8u) & 15u), lut_lookup((a >> 12u) & 15u));
          d4[1] = char4(lut_lookup((a >> 16u) & 15u), lut_lookup((a >> 20u) & 15u), lut_lookup((a >> 24u) & 15u), lut_lookup((a >> 28u) & 15u));
          d4[2] = char4(lut_lookup(b & 15u), lut_lookup((b >> 4u) & 15u), lut_lookup((b >> 8u) & 15u), lut_lookup((b >> 12u) & 15u));
          d4[3] = char4(lut_lookup((b >> 16u) & 15u), lut_lookup((b >> 20u) & 15u), lut_lookup((b >> 24u) & 15u), lut_lookup((b >> 28u) & 15u));
        } else if (FC_LUT_BITS == 6u) {
          const device uint* p32 = reinterpret_cast<const device uint*>(bp) + sub * 3u;
          const uint w0 = p32[0], w1 = p32[1], w2 = p32[2];
          d4[0] = char4(lut_lookup(w0 & 63u), lut_lookup((w0 >> 6u) & 63u), lut_lookup((w0 >> 12u) & 63u), lut_lookup((w0 >> 18u) & 63u));
          d4[1] = char4(lut_lookup((w0 >> 24u) & 63u), lut_lookup(((w0 >> 30u) & 3u) | ((w1 & 15u) << 2u)), lut_lookup((w1 >> 4u) & 63u), lut_lookup((w1 >> 10u) & 63u));
          d4[2] = char4(lut_lookup((w1 >> 16u) & 63u), lut_lookup((w1 >> 22u) & 63u), lut_lookup(((w1 >> 28u) & 15u) | ((w2 & 3u) << 4u)), lut_lookup((w2 >> 2u) & 63u));
          d4[3] = char4(lut_lookup((w2 >> 8u) & 63u), lut_lookup((w2 >> 14u) & 63u), lut_lookup((w2 >> 20u) & 63u), lut_lookup((w2 >> 26u) & 63u));
        } else if (FC_LUT_BITS == 1u) {
          const ushort w = reinterpret_cast<const device ushort*>(bp)[sub];
          d4[0] = char4(lut_lookup(w & 1u), lut_lookup((w >> 1u) & 1u), lut_lookup((w >> 2u) & 1u), lut_lookup((w >> 3u) & 1u));
          d4[1] = char4(lut_lookup((w >> 4u) & 1u), lut_lookup((w >> 5u) & 1u), lut_lookup((w >> 6u) & 1u), lut_lookup((w >> 7u) & 1u));
          d4[2] = char4(lut_lookup((w >> 8u) & 1u), lut_lookup((w >> 9u) & 1u), lut_lookup((w >> 10u) & 1u), lut_lookup((w >> 11u) & 1u));
          d4[3] = char4(lut_lookup((w >> 12u) & 1u), lut_lookup((w >> 13u) & 1u), lut_lookup((w >> 14u) & 1u), lut_lookup((w >> 15u) & 1u));
        } else {
          const device uchar* sbp = bp + sub * 6u;
          const uint lo = uint(sbp[0]) | (uint(sbp[1]) << 8u) | (uint(sbp[2]) << 16u) | (uint(sbp[3]) << 24u);
          const uint hi = uint(sbp[4]) | (uint(sbp[5]) << 8u);
          d4[0] = char4(lut_lookup(lo & 7u), lut_lookup((lo >> 3u) & 7u), lut_lookup((lo >> 6u) & 7u), lut_lookup((lo >> 9u) & 7u));
          d4[1] = char4(lut_lookup((lo >> 12u) & 7u), lut_lookup((lo >> 15u) & 7u), lut_lookup((lo >> 18u) & 7u), lut_lookup((lo >> 21u) & 7u));
          d4[2] = char4(lut_lookup((lo >> 24u) & 7u), lut_lookup((lo >> 27u) & 7u), lut_lookup(((lo >> 30u) & 3u) | ((hi & 1u) << 2u)), lut_lookup((hi >> 1u) & 7u));
          d4[3] = char4(lut_lookup((hi >> 4u) & 7u), lut_lookup((hi >> 7u) & 7u), lut_lookup((hi >> 10u) & 7u), lut_lookup((hi >> 13u) & 7u));
        }
      } else {
        d4[0] = char4(0); d4[1] = char4(0); d4[2] = char4(0); d4[3] = char4(0);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto ta = a_slice(int(kb * 64u));
    auto tb = b_slice();
    op.run(ta, tb, acc_i);
  }

  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) {
    if (acc_i.is_valid_element(i)) {
      auto idx = acc_i.get_multidimensional_index(i);
      sm_red[sg][uint(idx[1]) * 32u + uint(idx[0])] = acc_i[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
    const uint r_loc = idx >> 5u;
    const uint c_loc = idx & 31u;
    const uint r_glob = row_tg + r_loc;
    const uint c_glob = col_tg + c_loc;
    if (r_glob < M && c_glob < N) {
      int32_t sum_i = sm_red[0][idx] + sm_red[1][idx] + sm_red[2][idx] + sm_red[3][idx];
      if (FC_HAS_SPARSE_OUTLIER) {
        sum_i += mg_wcodec_sparse_outlier_dot_i8(
            X + ulong(r_glob) * ulong(K), sp_idx, sp_val, c_glob, K, FC_SPARSE_OUTLIER_K);
      }
      const float v = float(sum_i) * sm_sx[r_loc] * sm_sw[c_loc];
      const ulong out_off = ulong(r_glob) * ulong(N) + ulong(c_glob);
      mg_apply_out_epilogue(Y, out_off, v, p.accum_out, p.softcap, p.out_dtype);
      if (FC_FUSED_PUB != 0u && pub_cfg[2] != 0u) {
        ((volatile coherent(system) device bfloat*)pub_send)[out_off] = bfloat(v);
      }
    }
  }
  if (FC_FUSED_PUB != 0u) {
    mg_wcodec_pub_arrive(pub_ring, pub_done, pub_cfg, group.x, tid);
  }
}

// 11j. Ultra-Low-Latency M<=16 16x16 2-SG Split-K SRAM-LUT -> INT8@INT8 NAX GEMM!
// Launches N/16 = 256 TGs on N=4096 (saturates all 80 M5 Ultra cores with zero tail wave!)
// using only 4 KiB TG SRAM (sm_w[2][16*64] + sm_red[2][16*16]) -> 3x higher occupancy than 32x32 ks4.
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_wcodec_stream_lut_i8_nax_16_ks2(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device uchar* w_data [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    const device int8_t* w_lut [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    constant MgWcodecGemmParams& p [[buffer(6)]],
    device uchar* pub_send [[buffer(7), function_constant(FC_FUSED_PUB)]],
    device ulong* pub_ring [[buffer(8), function_constant(FC_FUSED_PUB)]],
    device atomic_uint* pub_done [[buffer(9), function_constant(FC_FUSED_PUB)]],
    constant uint* pub_cfg [[buffer(10), function_constant(FC_FUSED_PUB)]],
    const device uchar* sp_idx [[buffer(11), function_constant(FC_HAS_SPARSE_OUTLIER)]],
    const device int8_t* sp_val [[buffer(12), function_constant(FC_HAS_SPARSE_OUTLIER)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 16u;
  const uint col_tg = group.y * 16u;
  if (row_tg >= M || col_tg >= N) return;

  if (FC_LUT_BITS == 0u) {
    for (uint idx = tid; idx < 16u * 16u; idx += 64u) {
      const uint r_glob = row_tg + (idx >> 4u);
      const uint c_glob = col_tg + (idx & 15u);
      if (r_glob < M && c_glob < N) {
        float v = 0.0f;
        if (FC_HAS_SPARSE_OUTLIER) {
          const int32_t sp_i = mg_wcodec_sparse_outlier_dot_i8(
              X + ulong(r_glob) * ulong(K), sp_idx, sp_val, c_glob, K, FC_SPARSE_OUTLIER_K);
          v = float(sp_i) * SX[r_glob] * SW[c_glob];
        }
        const ulong out_off = ulong(r_glob) * ulong(N) + ulong(c_glob);
        mg_apply_out_epilogue(Y, out_off, v, p.accum_out, p.softcap, p.out_dtype);
        if (FC_FUSED_PUB != 0u && pub_cfg[2] != 0u) {
          ((volatile coherent(system) device bfloat*)pub_send)[out_off] = bfloat(v);
        }
      }
    }
    if (FC_FUSED_PUB != 0u) {
      mg_wcodec_pub_arrive(pub_ring, pub_done, pub_cfg, group.x, tid);
    }
    return;
  }

  threadgroup int8_t sm_w[2][16 * 64]; // 2 KiB total (private 1 KiB per SG -> zero TG barrier in K-loop!)
  threadgroup int8_t sm_lut[64];
  threadgroup int32_t sm_red[2][16 * 16]; // 2 KiB total
  threadgroup float sm_sx[16];
  threadgroup float sm_sw[16];
  const uint lut_n = (FC_LUT_BITS <= 6u) ? (1u << FC_LUT_BITS) : 64u;
  if (tid < 16u) {
    sm_sx[tid] = (row_tg + tid < M) ? SX[row_tg + tid] : 0.0f;
    sm_sw[tid] = (col_tg + tid < N) ? SW[col_tg + tid] : 0.0f;
  }
  sm_lut[tid] = (tid < lut_n) ? w_lut[tid] : int8_t(0);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lw0 = (FC_LUT_BITS <= 2u) ? reinterpret_cast<const device uint*>(w_lut)[0] : 0u;
  auto lut_lookup = [&](uint idx) -> int8_t {
    return mg_lut_reg_lookup(idx, lw0, 0u, 0u, 0u, sm_lut);
  };

  const int s_rows = int(M - row_tg);
  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_i8_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;
  using tg_i8_t = metal::tensor<threadgroup int8_t, ext_t, metal::tensor_inline>;

  dev_i8_t tA((device int8_t*)(X + ulong(row_tg) * ulong(K)), ext_t(int(K), s_rows), str_t{1, int(K)});
  tg_i8_t tB(sm_w[sg], ext_t(64, 16), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.slice<64, 16>(k, 0); };
  auto b_slice = [&]() { return tB.slice<64, 16>(0, 0); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_i = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) acc_i[i] = 0;

  const uint r_base = lane >> 2u; // 0..7
  const uint sub = lane & 3u;     // 0..3
  const uint kb_total = K >> 6u;
  const ulong blk_bytes = ulong(FC_LUT_BITS) * 8ul;
  threadgroup int8_t* dst_b = sm_w[sg];

  for (uint kb = sg; kb < kb_total; kb += 2u) {
    MG_UNROLL for (uint rr = 0u; rr < 16u; rr += 8u) {
      const uint r = rr + r_base;
      const uint n_glob = col_tg + r;
      threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst_b + r * 64u + sub * 16u);
      if (n_glob < N) {
        const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
        const device uchar* bp = w_data + blk * blk_bytes;
        if (FC_LUT_BITS == 2u) {
          const uint w = reinterpret_cast<const device uint*>(bp)[sub];
          d4[0] = char4(lut_lookup(w & 3u), lut_lookup((w >> 2u) & 3u), lut_lookup((w >> 4u) & 3u), lut_lookup((w >> 6u) & 3u));
          d4[1] = char4(lut_lookup((w >> 8u) & 3u), lut_lookup((w >> 10u) & 3u), lut_lookup((w >> 12u) & 3u), lut_lookup((w >> 14u) & 3u));
          d4[2] = char4(lut_lookup((w >> 16u) & 3u), lut_lookup((w >> 18u) & 3u), lut_lookup((w >> 20u) & 3u), lut_lookup((w >> 22u) & 3u));
          d4[3] = char4(lut_lookup((w >> 24u) & 3u), lut_lookup((w >> 26u) & 3u), lut_lookup((w >> 28u) & 3u), lut_lookup((w >> 30u) & 3u));
        } else if (FC_LUT_BITS == 4u) {
          const uint2 w = reinterpret_cast<const device uint2*>(bp)[sub];
          const uint a = w.x, b = w.y;
          d4[0] = char4(lut_lookup(a & 15u), lut_lookup((a >> 4u) & 15u), lut_lookup((a >> 8u) & 15u), lut_lookup((a >> 12u) & 15u));
          d4[1] = char4(lut_lookup((a >> 16u) & 15u), lut_lookup((a >> 20u) & 15u), lut_lookup((a >> 24u) & 15u), lut_lookup((a >> 28u) & 15u));
          d4[2] = char4(lut_lookup(b & 15u), lut_lookup((b >> 4u) & 15u), lut_lookup((b >> 8u) & 15u), lut_lookup((b >> 12u) & 15u));
          d4[3] = char4(lut_lookup((b >> 16u) & 15u), lut_lookup((b >> 20u) & 15u), lut_lookup((b >> 24u) & 15u), lut_lookup((b >> 28u) & 15u));
        } else if (FC_LUT_BITS == 6u) {
          const device uint* p32 = reinterpret_cast<const device uint*>(bp) + sub * 3u;
          const uint w0 = p32[0], w1 = p32[1], w2 = p32[2];
          d4[0] = char4(lut_lookup(w0 & 63u), lut_lookup((w0 >> 6u) & 63u), lut_lookup((w0 >> 12u) & 63u), lut_lookup((w0 >> 18u) & 63u));
          d4[1] = char4(lut_lookup((w0 >> 24u) & 63u), lut_lookup(((w0 >> 30u) & 3u) | ((w1 & 15u) << 2u)), lut_lookup((w1 >> 4u) & 63u), lut_lookup((w1 >> 10u) & 63u));
          d4[2] = char4(lut_lookup((w1 >> 16u) & 63u), lut_lookup((w1 >> 22u) & 63u), lut_lookup(((w1 >> 28u) & 15u) | ((w2 & 3u) << 4u)), lut_lookup((w2 >> 2u) & 63u));
          d4[3] = char4(lut_lookup((w2 >> 8u) & 63u), lut_lookup((w2 >> 14u) & 63u), lut_lookup((w2 >> 20u) & 63u), lut_lookup((w2 >> 26u) & 63u));
        } else if (FC_LUT_BITS == 1u) {
          const ushort w = reinterpret_cast<const device ushort*>(bp)[sub];
          d4[0] = char4(lut_lookup(w & 1u), lut_lookup((w >> 1u) & 1u), lut_lookup((w >> 2u) & 1u), lut_lookup((w >> 3u) & 1u));
          d4[1] = char4(lut_lookup((w >> 4u) & 1u), lut_lookup((w >> 5u) & 1u), lut_lookup((w >> 6u) & 1u), lut_lookup((w >> 7u) & 1u));
          d4[2] = char4(lut_lookup((w >> 8u) & 1u), lut_lookup((w >> 9u) & 1u), lut_lookup((w >> 10u) & 1u), lut_lookup((w >> 11u) & 1u));
          d4[3] = char4(lut_lookup((w >> 12u) & 1u), lut_lookup((w >> 13u) & 1u), lut_lookup((w >> 14u) & 1u), lut_lookup((w >> 15u) & 1u));
        } else {
          const device uchar* sbp = bp + sub * 6u;
          const uint lo = uint(sbp[0]) | (uint(sbp[1]) << 8u) | (uint(sbp[2]) << 16u) | (uint(sbp[3]) << 24u);
          const uint hi = uint(sbp[4]) | (uint(sbp[5]) << 8u);
          d4[0] = char4(lut_lookup(lo & 7u), lut_lookup((lo >> 3u) & 7u), lut_lookup((lo >> 6u) & 7u), lut_lookup((lo >> 9u) & 7u));
          d4[1] = char4(lut_lookup((lo >> 12u) & 7u), lut_lookup((lo >> 15u) & 7u), lut_lookup((lo >> 18u) & 7u), lut_lookup((lo >> 21u) & 7u));
          d4[2] = char4(lut_lookup((lo >> 24u) & 7u), lut_lookup((lo >> 27u) & 7u), lut_lookup(((lo >> 30u) & 3u) | ((hi & 1u) << 2u)), lut_lookup((hi >> 1u) & 7u));
          d4[3] = char4(lut_lookup((hi >> 4u) & 7u), lut_lookup((hi >> 7u) & 7u), lut_lookup((hi >> 10u) & 7u), lut_lookup((hi >> 13u) & 7u));
        }
      } else {
        d4[0] = char4(0); d4[1] = char4(0); d4[2] = char4(0); d4[3] = char4(0);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto ta = a_slice(int(kb * 64u));
    auto tb = b_slice();
    op.run(ta, tb, acc_i);
  }

  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) {
    if (acc_i.is_valid_element(i)) {
      auto idx = acc_i.get_multidimensional_index(i);
      sm_red[sg][uint(idx[1]) * 16u + uint(idx[0])] = acc_i[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < 16u * 16u; idx += 64u) {
    const uint r_loc = idx >> 4u;
    const uint c_loc = idx & 15u;
    const uint r_glob = row_tg + r_loc;
    const uint c_glob = col_tg + c_loc;
    if (r_glob < M && c_glob < N) {
      int32_t sum_i = sm_red[0][idx] + sm_red[1][idx];
      if (FC_HAS_SPARSE_OUTLIER) {
        sum_i += mg_wcodec_sparse_outlier_dot_i8(
            X + ulong(r_glob) * ulong(K), sp_idx, sp_val, c_glob, K, FC_SPARSE_OUTLIER_K);
      }
      const float v = float(sum_i) * sm_sx[r_loc] * sm_sw[c_loc];
      const ulong out_off = ulong(r_glob) * ulong(N) + ulong(c_glob);
      mg_apply_out_epilogue(Y, out_off, v, p.accum_out, p.softcap, p.out_dtype);
      if (FC_FUSED_PUB != 0u && pub_cfg[2] != 0u) {
        ((volatile coherent(system) device bfloat*)pub_send)[out_off] = bfloat(v);
      }
    }
  }
  if (FC_FUSED_PUB != 0u) {
    mg_wcodec_pub_arrive(pub_ring, pub_done, pub_cfg, group.x, tid);
  }
}

// 11k. 2-Stage RVQ StreamLutCode -> INT8@INT8 NAX 64x64 GEMM!
// Composes two int8 LUT codebooks (w_lut[0..lut_n-1] + w_lut[lut_n..2*lut_n-1]) directly
// in int8 TG SRAM via mg_lut_rvq2_lookup / mg_wcodec_dual_rvq_unpack_i8 before mpp::matmul2d,
// with optional FC_SPARSE_OUTLIER residual accumulation and FC_FUSED_PUB epilogue.
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_wcodec_stream_lut_rvq2_i8_nax_64(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device uchar* w_data [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    const device int8_t* w_lut [[buffer(4)]],
    device uchar* Y [[buffer(5)]],
    constant MgWcodecGemmParams& p [[buffer(6)]],
    device uchar* pub_send [[buffer(7), function_constant(FC_FUSED_PUB)]],
    device ulong* pub_ring [[buffer(8), function_constant(FC_FUSED_PUB)]],
    device atomic_uint* pub_done [[buffer(9), function_constant(FC_FUSED_PUB)]],
    constant uint* pub_cfg [[buffer(10), function_constant(FC_FUSED_PUB)]],
    const device uchar* sp_idx [[buffer(11), function_constant(FC_HAS_SPARSE_OUTLIER)]],
    const device int8_t* sp_val [[buffer(12), function_constant(FC_HAS_SPARSE_OUTLIER)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = p.M, N = p.N, K = p.K;
  const uint row_tg = group.x * 64u;
  const uint col_tg = group.y * 64u;
  if (row_tg >= M || col_tg >= N) return;

  if (FC_LUT_BITS == 0u) {
    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
      const uint r_glob = row_tg + (idx >> 6u);
      const uint c_glob = col_tg + (idx & 63u);
      if (r_glob < M && c_glob < N) {
        float v = 0.0f;
        if (FC_HAS_SPARSE_OUTLIER) {
          const int32_t sp_i = mg_wcodec_sparse_outlier_dot_i8(
              X + ulong(r_glob) * ulong(K), sp_idx, sp_val, c_glob, K, FC_SPARSE_OUTLIER_K);
          v = float(sp_i) * SX[r_glob] * SW[c_glob];
        }
        const ulong out_off = ulong(r_glob) * ulong(N) + ulong(c_glob);
        mg_apply_out_epilogue(Y, out_off, v, p.accum_out, p.softcap, p.out_dtype);
        if (FC_FUSED_PUB != 0u && pub_cfg[2] != 0u) {
          ((volatile coherent(system) device bfloat*)pub_send)[out_off] = bfloat(v);
        }
      }
    }
    if (FC_FUSED_PUB != 0u) {
      mg_wcodec_pub_arrive(pub_ring, pub_done, pub_cfg, group.x, tid);
    }
    return;
  }

  threadgroup int8_t sm_w[2][64 * 64];
  threadgroup int8_t sm_lut0[64];
  threadgroup int8_t sm_lut1[64];
  threadgroup float sm_sx[64];
  threadgroup float sm_sw[64];
  const uint lut_n = (FC_LUT_BITS <= 6u) ? (1u << FC_LUT_BITS) : 64u;
  if (tid < 64u) {
    sm_sx[tid] = (row_tg + tid < M) ? SX[row_tg + tid] : 0.0f;
    sm_sw[tid] = (col_tg + tid < N) ? SW[col_tg + tid] : 0.0f;
    sm_lut0[tid] = (tid < lut_n) ? w_lut[tid] : int8_t(0);
    sm_lut1[tid] = (tid < lut_n) ? w_lut[lut_n + tid] : int8_t(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lw0_s0 = (FC_LUT_BITS <= 2u)
      ? (uint(uchar(sm_lut0[0])) | (uint(uchar(sm_lut0[1])) << 8u) |
         (uint(uchar(sm_lut0[2])) << 16u) | (uint(uchar(sm_lut0[3])) << 24u))
      : 0u;
  const uint lw0_s1 = (FC_LUT_BITS <= 2u)
      ? (uint(uchar(sm_lut1[0])) | (uint(uchar(sm_lut1[1])) << 8u) |
         (uint(uchar(sm_lut1[2])) << 16u) | (uint(uchar(sm_lut1[3])) << 24u))
      : 0u;
  auto rvq2_lookup = [&](uint i0, uint i1) -> int8_t {
    return mg_lut_rvq2_lookup(i0, i1, lw0_s0, lw0_s1, sm_lut0, sm_lut1);
  };

  const uint sg_r = (sg >> 1u) * 32u;
  const uint sg_c = (sg & 1u) * 32u;
  const uint row = row_tg + sg_r;
  const uint col = col_tg + sg_c;
  const bool in_b = (row < M && col < N);
  const int s_rows = in_b ? int(M - row) : 1;

  using ext_t = metal::dextents<int32_t, 2>;
  using str_t = metal::array<int32_t, 2>;
  using dev_i8_t = metal::tensor<device int8_t, ext_t, metal::tensor_inline>;
  using tg_i8_t = metal::tensor<threadgroup int8_t, ext_t, metal::tensor_inline>;

  dev_i8_t tA((device int8_t*)(X + (in_b ? ulong(row) * ulong(K) : 0ul)), ext_t(int(K), s_rows), str_t{1, int(K)});
  tg_i8_t tB0(sm_w[0], ext_t(64, 64), str_t{1, 64});
  tg_i8_t tB1(sm_w[1], ext_t(64, 64), str_t{1, 64});
  auto a_slice = [&](int k) { return tA.slice<64, 32>(k, 0); };
  auto b_slice0 = [&]() { return tB0.slice<64, 32>(0, int(sg_c)); };
  using a_t = decltype(a_slice(0));
  using b_t = decltype(b_slice0());

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc_i = op.get_destination_cooperative_tensor<a_t, b_t, int32_t>();
  MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) acc_i[i] = 0;

  const uint r_base = lane >> 2u;
  const uint sub = lane & 3u;
  const uint kb_total = K >> 6u;
  const ulong blk_bytes = ulong(FC_LUT_BITS) * 8ul;
  auto unpack_rvq2_tile = [&](uint kb, uint buf) {
    threadgroup int8_t* dst_b = sm_w[buf];
    MG_UNROLL for (uint rr = 0u; rr < 16u; rr += 8u) {
      const uint r = sg * 16u + rr + r_base;
      const uint n_glob = col_tg + r;
      threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst_b + r * 64u + sub * 16u);
      if (n_glob < N) {
        const ulong blk = ulong(n_glob) * ulong(kb_total) + ulong(kb);
        const device uchar* bp0 = w_data + blk * (2ul * blk_bytes);
        const device uchar* bp1 = bp0 + blk_bytes;
        if (FC_LUT_BITS == 2u) {
          const uint w0 = reinterpret_cast<const device uint*>(bp0)[sub];
          const uint w1 = reinterpret_cast<const device uint*>(bp1)[sub];
          d4[0] = char4(rvq2_lookup(w0 & 3u, w1 & 3u), rvq2_lookup((w0 >> 2u) & 3u, (w1 >> 2u) & 3u),
                        rvq2_lookup((w0 >> 4u) & 3u, (w1 >> 4u) & 3u), rvq2_lookup((w0 >> 6u) & 3u, (w1 >> 6u) & 3u));
          d4[1] = char4(rvq2_lookup((w0 >> 8u) & 3u, (w1 >> 8u) & 3u), rvq2_lookup((w0 >> 10u) & 3u, (w1 >> 10u) & 3u),
                        rvq2_lookup((w0 >> 12u) & 3u, (w1 >> 12u) & 3u), rvq2_lookup((w0 >> 14u) & 3u, (w1 >> 14u) & 3u));
          d4[2] = char4(rvq2_lookup((w0 >> 16u) & 3u, (w1 >> 16u) & 3u), rvq2_lookup((w0 >> 18u) & 3u, (w1 >> 18u) & 3u),
                        rvq2_lookup((w0 >> 20u) & 3u, (w1 >> 20u) & 3u), rvq2_lookup((w0 >> 22u) & 3u, (w1 >> 22u) & 3u));
          d4[3] = char4(rvq2_lookup((w0 >> 24u) & 3u, (w1 >> 24u) & 3u), rvq2_lookup((w0 >> 26u) & 3u, (w1 >> 26u) & 3u),
                        rvq2_lookup((w0 >> 28u) & 3u, (w1 >> 28u) & 3u), rvq2_lookup((w0 >> 30u) & 3u, (w1 >> 30u) & 3u));
        } else if (FC_LUT_BITS == 4u) {
          const uint2 p0 = reinterpret_cast<const device uint2*>(bp0)[sub];
          const uint2 p1 = reinterpret_cast<const device uint2*>(bp1)[sub];
          d4[0] = char4(rvq2_lookup(p0.x & 15u, p1.x & 15u), rvq2_lookup((p0.x >> 4u) & 15u, (p1.x >> 4u) & 15u),
                        rvq2_lookup((p0.x >> 8u) & 15u, (p1.x >> 8u) & 15u), rvq2_lookup((p0.x >> 12u) & 15u, (p1.x >> 12u) & 15u));
          d4[1] = char4(rvq2_lookup((p0.x >> 16u) & 15u, (p1.x >> 16u) & 15u), rvq2_lookup((p0.x >> 20u) & 15u, (p1.x >> 20u) & 15u),
                        rvq2_lookup((p0.x >> 24u) & 15u, (p1.x >> 24u) & 15u), rvq2_lookup((p0.x >> 28u) & 15u, (p1.x >> 28u) & 15u));
          d4[2] = char4(rvq2_lookup(p0.y & 15u, p1.y & 15u), rvq2_lookup((p0.y >> 4u) & 15u, (p1.y >> 4u) & 15u),
                        rvq2_lookup((p0.y >> 8u) & 15u, (p1.y >> 8u) & 15u), rvq2_lookup((p0.y >> 12u) & 15u, (p1.y >> 12u) & 15u));
          d4[3] = char4(rvq2_lookup((p0.y >> 16u) & 15u, (p1.y >> 16u) & 15u), rvq2_lookup((p0.y >> 20u) & 15u, (p1.y >> 20u) & 15u),
                        rvq2_lookup((p0.y >> 24u) & 15u, (p1.y >> 24u) & 15u), rvq2_lookup((p0.y >> 28u) & 15u, (p1.y >> 28u) & 15u));
        } else if (FC_LUT_BITS == 6u) {
          const device uint* q0 = reinterpret_cast<const device uint*>(bp0) + sub * 3u;
          const device uint* q1 = reinterpret_cast<const device uint*>(bp1) + sub * 3u;
          const uint a0 = q0[0], a1 = q0[1], a2 = q0[2];
          const uint b0 = q1[0], b1 = q1[1], b2 = q1[2];
          d4[0] = char4(rvq2_lookup(a0 & 63u, b0 & 63u), rvq2_lookup((a0 >> 6u) & 63u, (b0 >> 6u) & 63u),
                        rvq2_lookup((a0 >> 12u) & 63u, (b0 >> 12u) & 63u), rvq2_lookup((a0 >> 18u) & 63u, (b0 >> 18u) & 63u));
          d4[1] = char4(rvq2_lookup((a0 >> 24u) & 63u, (b0 >> 24u) & 63u),
                        rvq2_lookup(((a0 >> 30u) & 3u) | ((a1 & 15u) << 2u), ((b0 >> 30u) & 3u) | ((b1 & 15u) << 2u)),
                        rvq2_lookup((a1 >> 4u) & 63u, (b1 >> 4u) & 63u), rvq2_lookup((a1 >> 10u) & 63u, (b1 >> 10u) & 63u));
          d4[2] = char4(rvq2_lookup((a1 >> 16u) & 63u, (b1 >> 16u) & 63u), rvq2_lookup((a1 >> 22u) & 63u, (b1 >> 22u) & 63u),
                        rvq2_lookup(((a1 >> 28u) & 15u) | ((a2 & 3u) << 4u), ((b1 >> 28u) & 15u) | ((b2 & 3u) << 4u)),
                        rvq2_lookup((a2 >> 2u) & 63u, (b2 >> 2u) & 63u));
          d4[3] = char4(rvq2_lookup((a2 >> 8u) & 63u, (b2 >> 8u) & 63u), rvq2_lookup((a2 >> 14u) & 63u, (b2 >> 14u) & 63u),
                        rvq2_lookup((a2 >> 20u) & 63u, (b2 >> 20u) & 63u), rvq2_lookup((a2 >> 26u) & 63u, (b2 >> 26u) & 63u));
        } else if (FC_LUT_BITS == 1u) {
          const ushort w0 = reinterpret_cast<const device ushort*>(bp0)[sub];
          const ushort w1 = reinterpret_cast<const device ushort*>(bp1)[sub];
          d4[0] = char4(rvq2_lookup(w0 & 1u, w1 & 1u), rvq2_lookup((w0 >> 1u) & 1u, (w1 >> 1u) & 1u),
                        rvq2_lookup((w0 >> 2u) & 1u, (w1 >> 2u) & 1u), rvq2_lookup((w0 >> 3u) & 1u, (w1 >> 3u) & 1u));
          d4[1] = char4(rvq2_lookup((w0 >> 4u) & 1u, (w1 >> 4u) & 1u), rvq2_lookup((w0 >> 5u) & 1u, (w1 >> 5u) & 1u),
                        rvq2_lookup((w0 >> 6u) & 1u, (w1 >> 6u) & 1u), rvq2_lookup((w0 >> 7u) & 1u, (w1 >> 7u) & 1u));
          d4[2] = char4(rvq2_lookup((w0 >> 8u) & 1u, (w1 >> 8u) & 1u), rvq2_lookup((w0 >> 9u) & 1u, (w1 >> 9u) & 1u),
                        rvq2_lookup((w0 >> 10u) & 1u, (w1 >> 10u) & 1u), rvq2_lookup((w0 >> 11u) & 1u, (w1 >> 11u) & 1u));
          d4[3] = char4(rvq2_lookup((w0 >> 12u) & 1u, (w1 >> 12u) & 1u), rvq2_lookup((w0 >> 13u) & 1u, (w1 >> 13u) & 1u),
                        rvq2_lookup((w0 >> 14u) & 1u, (w1 >> 14u) & 1u), rvq2_lookup((w0 >> 15u) & 1u, (w1 >> 15u) & 1u));
        } else {
          const device uchar* s0 = bp0 + sub * 6u;
          const device uchar* s1 = bp1 + sub * 6u;
          const uint lo0 = uint(s0[0]) | (uint(s0[1]) << 8u) | (uint(s0[2]) << 16u) | (uint(s0[3]) << 24u);
          const uint hi0 = uint(s0[4]) | (uint(s0[5]) << 8u);
          const uint lo1 = uint(s1[0]) | (uint(s1[1]) << 8u) | (uint(s1[2]) << 16u) | (uint(s1[3]) << 24u);
          const uint hi1 = uint(s1[4]) | (uint(s1[5]) << 8u);
          d4[0] = char4(rvq2_lookup(lo0 & 7u, lo1 & 7u), rvq2_lookup((lo0 >> 3u) & 7u, (lo1 >> 3u) & 7u),
                        rvq2_lookup((lo0 >> 6u) & 7u, (lo1 >> 6u) & 7u), rvq2_lookup((lo0 >> 9u) & 7u, (lo1 >> 9u) & 7u));
          d4[1] = char4(rvq2_lookup((lo0 >> 12u) & 7u, (lo1 >> 12u) & 7u), rvq2_lookup((lo0 >> 15u) & 7u, (lo1 >> 15u) & 7u),
                        rvq2_lookup((lo0 >> 18u) & 7u, (lo1 >> 18u) & 7u), rvq2_lookup((lo0 >> 21u) & 7u, (lo1 >> 21u) & 7u));
          d4[2] = char4(rvq2_lookup((lo0 >> 24u) & 7u, (lo1 >> 24u) & 7u), rvq2_lookup((lo0 >> 27u) & 7u, (lo1 >> 27u) & 7u),
                        rvq2_lookup(((lo0 >> 30u) & 3u) | ((hi0 & 1u) << 2u), ((lo1 >> 30u) & 3u) | ((hi1 & 1u) << 2u)),
                        rvq2_lookup((hi0 >> 1u) & 7u, (hi1 >> 1u) & 7u));
          d4[3] = char4(rvq2_lookup((hi0 >> 4u) & 7u, (hi1 >> 4u) & 7u), rvq2_lookup((hi0 >> 7u) & 7u, (hi1 >> 7u) & 7u),
                        rvq2_lookup((hi0 >> 10u) & 7u, (hi1 >> 10u) & 7u), rvq2_lookup((hi0 >> 13u) & 7u, (hi1 >> 13u) & 7u));
        }
      } else {
        d4[0] = char4(0); d4[1] = char4(0); d4[2] = char4(0); d4[3] = char4(0);
      }
    }
  };

  if (kb_total > 0u) {
    unpack_rvq2_tile(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint kb = 0u; kb < kb_total; ++kb) {
    const uint cur = kb & 1u;
    const uint nxt = cur ^ 1u;
    if (in_b) {
      auto ta = a_slice(int(kb * 64u));
      auto tb = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_c)) : tB1.slice<64, 32>(0, int(sg_c));
      op.run(ta, tb, acc_i);
    }
    if (kb + 1u < kb_total) {
      unpack_rvq2_tile(kb + 1u, nxt);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (in_b) {
    MG_UNROLL for (uint16_t i = 0; i < acc_i.get_capacity(); i++) {
      if (acc_i.is_valid_element(i)) {
        auto idx = acc_i.get_multidimensional_index(i);
        uint r_loc = sg_r + uint(idx[1]);
        uint c_loc = sg_c + uint(idx[0]);
        uint r_glob = row_tg + r_loc;
        uint c_glob = col_tg + c_loc;
        if (r_glob < M && c_glob < N) {
          int32_t total_i = acc_i[i];
          if (FC_HAS_SPARSE_OUTLIER) {
            total_i += mg_wcodec_sparse_outlier_dot_i8(
                X + ulong(r_glob) * ulong(K), sp_idx, sp_val, c_glob, K, FC_SPARSE_OUTLIER_K);
          }
          float v = float(total_i) * sm_sx[r_loc] * sm_sw[c_loc];
          const ulong out_off = ulong(r_glob) * ulong(N) + ulong(c_glob);
          mg_apply_out_epilogue(Y, out_off, v, p.accum_out, p.softcap, p.out_dtype);
          if (FC_FUSED_PUB != 0u && pub_cfg[2] != 0u) {
            ((volatile coherent(system) device bfloat*)pub_send)[out_off] = bfloat(v);
          }
        }
      }
    }
  }
  if (FC_FUSED_PUB != 0u) {
    mg_wcodec_pub_arrive(pub_ring, pub_done, pub_cfg, group.x, tid);
  }
}
)MSL";
}

#endif
