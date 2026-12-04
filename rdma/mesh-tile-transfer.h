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
};

enum MgTileFlags : uint32_t {
    MG_TILE_FLAG_LSE_BASE_E = 1u << 0,  // C1 online softmax LSE in natural log (else log2)
    MG_TILE_FLAG_SKIP_FWHT  = 1u << 1,  // Basis-preserving Hadamard-domain publish/fold (H(a (+) b) = H(a) (+) H(b))
};

typedef struct MgTilePublishDesc {
    const void* src;          // BF16 [num_rows, row_elems]
    void*       peer_wire;    // Encoded wire buffer
    const void* aux_src;      // Optional FP32 aux [num_rows] (LSE / decay)
    void*       aux_peer;     // Optional peer FP32 aux
    const void* row_indices;  // Optional int32 [num_rows] for GATHER
    uint32_t    num_rows;
    uint32_t    row_elems;
    uint32_t    wire_codec;
    uint32_t    index_mode;
    uint32_t    vc_id;
    uint32_t    ring_slot;
    uint32_t    seq_val;
    uint32_t    flags;
} MgTilePublishDesc;

typedef struct MgTileAwaitFoldDesc {
    void*       out;          // BF16 [out_rows, row_elems]
    const void* local_src;    // Optional BF16 [num_rows, row_elems]
    const void* peer_wire;    // Encoded wire buffer
    const void* local_aux;    // Optional FP32 [num_rows]
    const void* peer_aux;     // Optional FP32 [num_rows]
    void*       out_aux;      // Optional FP32 [out_rows]
    const void* row_indices;  // Optional int32 [num_rows] for SCATTER
    uint32_t    num_rows;
    uint32_t    row_elems;
    uint32_t    wire_codec;
    uint32_t    index_mode;
    uint32_t    monoid_op;
    uint32_t    vc_id;
    uint32_t    ring_slot;
    uint32_t    seq_val;
    uint32_t    flags;        // bit 0: is_lse_base_on_e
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
