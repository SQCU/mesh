// SPDX-License-Identifier: Apache-2.0
// Unified 2-Primitive Metal 4 Tile-Transfer Runtime (Apple M5 Max / Ultra /mesh0 parity with SM120).
// Collapses EP Dispatch, EP Combine, CP Online-Softmax, TP AllReduce, & SSM Affine Scan into:
//   mg_tile_publish    (WireCodec x IndexMode x Aux x VirtualChannel x RingSlot)
//   mg_tile_await_fold (VirtualChannel x RingSlot x WireCodec x IndexMode x MonoidOp)
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum MgTileWireCodec : uint32_t {
    MG_TILE_CODEC_BF16    = 1u,
    MG_TILE_CODEC_HAD8    = 2u,
    MG_TILE_CODEC_HAD6_PK = 3u,
};

enum MgTileIndexMode : uint32_t {
    MG_TILE_IDX_CONTIG  = 0u,
    MG_TILE_IDX_GATHER  = 1u,
    MG_TILE_IDX_SCATTER = 2u,
};

enum MgTileMonoidOp : uint32_t {
    MG_TILE_MONOID_OVERWRITE         = 0u,
    MG_TILE_MONOID_C0_ADD            = 1u,
    MG_TILE_MONOID_C1_ONLINE_SOFTMAX = 2u,
    MG_TILE_MONOID_C2_AFFINE_SCAN    = 3u,
    MG_TILE_MONOID_C0_MAX            = 4u,  // Elementwise fmaxf fold (non-linear; forces skip_fwht=false)
    MG_TILE_MONOID_C0_MIN            = 5u,  // Elementwise fminf fold (non-linear; forces skip_fwht=false)
    MG_TILE_MONOID_C1_WELFORD        = 6u,  // Chan parallel Welford combine over aux[row*3 + {0:count, 1:mean, 2:m2}]
    MG_TILE_MONOID_C1_ONLINE_LSE     = 7u,  // Log-sum-exp in aux[row] (+ argmax payload pass-through)
};

// Aux buffer FP32 layouts (lockstep with SM120 CUDA):
//   - C1_ONLINE_SOFTMAX: aux[row]               (1 float/row: LSE in log2 or ln via FLAG_LSE_BASE_E)
//   - C1_ONLINE_LSE:     aux[row]               (1 float/row: LSE; payload selects argmax side if local_src != null)
//   - C1_WELFORD:        aux[row*3 + {0,1,2}]   (3 floats/row: [count, mean, m2]; payload count-weighted convex merge
//                                                (n_a/n)*local + (n_b/n)*peer if local_src != null, else peer pass-through)
//   - C2_AFFINE_SCAN:
//       * FLAG_C2_DIAG_GAIN == 0: aux[row]                     (1 float/row scalar gain a)
//       * FLAG_C2_DIAG_GAIN != 0: aux[row*row_elems + col]     (per-channel diagonal gain a; forces skip_fwht=false)
//       * FLAG_C2_LOCAL_LEFT == 0: peer (+) local = (a_p * a_l, a_p * b_l + b_p)
//       * FLAG_C2_LOCAL_LEFT != 0: local (+) peer = (a_l * a_p, a_l * b_p + b_l)
enum MgTileFlags : uint32_t {
    MG_TILE_FLAG_LSE_BASE_E    = 1u << 0,  // C1 online softmax / LSE in natural log (else log2)
    MG_TILE_FLAG_SKIP_FWHT     = 1u << 1,  // Basis-preserving Hadamard-domain publish/fold (H(a (+) b) = H(a) (+) H(b))
    MG_TILE_FLAG_C2_LOCAL_LEFT = 1u << 2,  // C2_AFFINE_SCAN: local (+) peer = (a_l * a_p, a_l * b_p + b_l)
    MG_TILE_FLAG_C2_DIAG_GAIN  = 1u << 3,  // C2_AFFINE_SCAN: per-channel diagonal gain aux[row*row_elems + col] (forces skip_fwht=false)
    MG_TILE_FLAG_AUX_WELFORD3  = 1u << 4,  // Publish hint: aux has 3 floats/row ([count, mean, m2]) for C1_WELFORD
    MG_TILE_FLAG_SPIN_WAIT     = 1u << 16, // Internal: spin-wait on vc_flags[vc_slot_idx] >= seq_val before fold
};

typedef struct MgTilePublishDesc {
    const void* src;          // BF16 [num_rows, row_elems]
    void*       peer_wire;    // Encoded wire buffer
    const void* aux_src;      // Optional FP32 aux ([num_rows], [num_rows, 3], or [num_rows, row_elems])
    void*       aux_peer;     // Optional peer FP32 aux
    const void* row_indices;  // Optional int32 [num_rows] for GATHER
    uint32_t    num_rows;
    uint32_t    row_elems;
    uint32_t    wire_codec;
    uint32_t    index_mode;
    uint32_t    vc_id;
    uint32_t    ring_slot;
    uint32_t    seq_val;
    uint32_t    flags;        // MgTileFlags bitmask
} MgTilePublishDesc;

typedef struct MgTileAwaitFoldDesc {
    void*       out;          // BF16 [out_rows, row_elems]
    const void* local_src;    // Optional BF16 [num_rows, row_elems]
    const void* peer_wire;    // Encoded wire buffer
    const void* local_aux;    // Optional FP32 aux ([num_rows], [num_rows, 3], or [num_rows, row_elems])
    const void* peer_aux;     // Optional FP32 aux
    void*       out_aux;      // Optional FP32 aux ([out_rows], [out_rows, 3], or [out_rows, row_elems])
    const void* row_indices;  // Optional int32 [num_rows] for SCATTER
    uint32_t    num_rows;
    uint32_t    row_elems;
    uint32_t    wire_codec;
    uint32_t    index_mode;
    uint32_t    monoid_op;
    uint32_t    vc_id;
    uint32_t    ring_slot;
    uint32_t    seq_val;
    uint32_t    flags;        // MgTileFlags bitmask
} MgTileAwaitFoldDesc;

void* mg_tile_ctx_create(uint32_t max_vcs, uint32_t ring_slots);
void  mg_tile_ctx_destroy(void* ctx);

// Execute a batch of concurrent multi-VC publish + await_fold descriptors in ONE Metal 4 command buffer.
// Returns 0 on success and writes elapsed GPU time in microseconds to *out_us (if non-null).
int mg_tile_run_batch(
    void* ctx,
    const MgTilePublishDesc* pubs,
    uint32_t num_pubs,
    const MgTileAwaitFoldDesc* folds,
    uint32_t num_folds,
    double* out_us);

#ifdef __cplusplus
}
#endif

#include "mesh-tile-abi-check.h"
