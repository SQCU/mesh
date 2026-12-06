#ifndef MESH_CODEC_H
#define MESH_CODEC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Unified interconnect/SHM compression wire-block layouts for flat-page RDMA. */

enum mesh_codec_id {
  MESH_CODEC_BF16              = 0,  /* Uncompressed FP16/BF16 (16.00 bpe) */
  MESH_CODEC_HAD_INT8          = 1,  /* FWHT-64 + symmetric INT8, 2 fp16 scales/64 elems (68 B/64, 8.50 bpe) */
  MESH_CODEC_HAD_INT6_PK       = 2,  /* FWHT-64 + bit-packed INT6, 1 fp32 scale/64 elems (52 B/64, 6.50 bpe) */
  MESH_CODEC_HAD_INT6_ANS      = 3,  /* FWHT-64 + INT6 + 32-lane rANS (5.28 bpe) */
  MESH_CODEC_CHSPLIT_ANS       = 4,  /* Channel-split + 32-lane rANS (3.55 bpe) */
  MESH_CODEC_MST_MEALY         = 5,  /* 2D MST Mealy-Machine 2-context rANS (3.20 bpe) */
  MESH_CODEC_RVQ4_LUT2S        = 6,  /* AOT 2-stage RVQ-4 TG-SRAM LUT (4.00 bpe) */
  MESH_CODEC_RVQ4_B8_3S        = 7,  /* AOT 3-stage RVQ-4 (7.25 bpe) */
  MESH_CODEC_KALOMAZE_27B_DRAM = 8,  /* Kalomaze 27-bit Dual-RVQ DRAM body decode (3.75 bpe) */
  MESH_CODEC_KALOMAZE_27B_ADC  = 9,  /* Kalomaze 27-bit Dual-RVQ zero-DRAM-decompress ADC-LUT Q*K^T (3.75 bpe) */
  MESH_CODEC_KALOMAZE_27B_G4   = 10  /* Kalomaze 27-bit G=4 prefix-copy ADC KV (2.52 bpe) */
};

enum mesh_codec_workload {
  MESH_WORKLOAD_ACT = 0,  /* Activations / collectives / MoE */
  MESH_WORKLOAD_KV  = 1   /* Disaggregated KV-cache pages */
};

enum mesh_codec_mode {
  MESH_CODEC_SYNC  = 0,   /* Immediate synchronous (same command buffer / stream) */
  MESH_CODEC_ASYNC = 1    /* Slack-overlapped pipelined (hides encode behind compute slack_us) */
};

/* Self-contained 4-byte-aligned wire blocks packed inside 4096-byte /mesh0 pages.
   Because FWHT-64 (Walsh-Hadamard over GF(2)^6) is linear, the RDMA switch reduces these
   blocks directly in the Hadamard domain via NEON without ever running an inverse FWHT! */
#define MESH_HAD_I8_BLK_ELEMS   64u
#define MESH_HAD_I8_BLK_BYTES   68u
#define MESH_HAD_I8_BLKS_PAGE   60u  /* 60 * 68 = 4080 B <= 4096 B (3840 elems/page) */

#define MESH_HAD_I6_BLK_ELEMS   64u
#define MESH_HAD_I6_BLK_BYTES   52u
#define MESH_HAD_I6_BLKS_PAGE   78u  /* 78 * 52 = 4056 B <= 4096 B (4992 elems/page) */

struct mesh_had_i8_blk {
  uint16_t s_f16[2];  /* IEEE-754 binary16 scales for q[0..31] and q[32..63] */
  int8_t   q[64];     /* symmetric quantized FWHT-64 coeffs in [-127, 127] */
};

struct mesh_had_i6_blk {
  float    s;         /* FP32 scale for all 64 quantized coeffs in [-31, 31] */
  uint32_t w[12];     /* 4 groups x 3 u32 = 384 bits = 64 x 6-bit unsigned (v + 31) */
};

_Static_assert(sizeof(struct mesh_had_i8_blk) == MESH_HAD_I8_BLK_BYTES, "mesh_had_i8_blk must be 68 B");
_Static_assert(sizeof(struct mesh_had_i6_blk) == MESH_HAD_I6_BLK_BYTES, "mesh_had_i6_blk must be 52 B");

#ifdef __cplusplus
}
#endif
#endif
