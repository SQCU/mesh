// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.
// Canonical source of truth: compiler/mesh_compiler/abi_schema.py
// Regenerate: python -m mesh_compiler.abi_schema --generate
// Verify:     python -m mesh_compiler.abi_schema --verify
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#define MG_ABI_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define MG_ABI_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define MG_ABI_STATIC_ASSERT(cond, msg) /* pre-C11 fallback */
#endif

// Lockstep SM120 <-> Metal 4 wire-codec, index-mode, monoid, and flag parity
MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_BF16 == 1u, "MG_TILE_CODEC_BF16 drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_HAD8 == 2u, "MG_TILE_CODEC_HAD8 drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_HAD6_PK == 3u, "MG_TILE_CODEC_HAD6_PK drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_IDX_CONTIG == 0u, "MG_TILE_IDX_CONTIG drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_IDX_GATHER == 1u, "MG_TILE_IDX_GATHER drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_IDX_SCATTER == 2u, "MG_TILE_IDX_SCATTER drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_OVERWRITE == 0u, "MG_TILE_MONOID_OVERWRITE drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C0_ADD == 1u, "MG_TILE_MONOID_C0_ADD drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C1_ONLINE_SOFTMAX == 2u, "MG_TILE_MONOID_C1_ONLINE_SOFTMAX drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C2_AFFINE_SCAN == 3u, "MG_TILE_MONOID_C2_AFFINE_SCAN drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C0_MAX == 4u, "MG_TILE_MONOID_C0_MAX drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C0_MIN == 5u, "MG_TILE_MONOID_C0_MIN drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C1_WELFORD == 6u, "MG_TILE_MONOID_C1_WELFORD drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C1_ONLINE_LSE == 7u, "MG_TILE_MONOID_C1_ONLINE_LSE drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_LSE_BASE_E == (1u << 0), "MG_TILE_FLAG_LSE_BASE_E drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_SKIP_FWHT == (1u << 1), "MG_TILE_FLAG_SKIP_FWHT drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_C2_LOCAL_LEFT == (1u << 2), "MG_TILE_FLAG_C2_LOCAL_LEFT drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_C2_DIAG_GAIN == (1u << 3), "MG_TILE_FLAG_C2_DIAG_GAIN drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_AUX_WELFORD3 == (1u << 4), "MG_TILE_FLAG_AUX_WELFORD3 drifted from abi_schema.py");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_SPIN_WAIT == (1u << 16), "MG_TILE_FLAG_SPIN_WAIT drifted from abi_schema.py");

// Exact LP64 sizeof and per-field offsetof proofs for Metal 4 POD descriptors
MG_ABI_STATIC_ASSERT(sizeof(MgTilePublishDesc) == 72, "MgTilePublishDesc ABI sizeof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, src) == 0, "MgTilePublishDesc.src ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, peer_wire) == 8, "MgTilePublishDesc.peer_wire ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, aux_src) == 16, "MgTilePublishDesc.aux_src ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, aux_peer) == 24, "MgTilePublishDesc.aux_peer ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, row_indices) == 32, "MgTilePublishDesc.row_indices ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, num_rows) == 40, "MgTilePublishDesc.num_rows ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, row_elems) == 44, "MgTilePublishDesc.row_elems ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, wire_codec) == 48, "MgTilePublishDesc.wire_codec ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, index_mode) == 52, "MgTilePublishDesc.index_mode ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, vc_id) == 56, "MgTilePublishDesc.vc_id ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, ring_slot) == 60, "MgTilePublishDesc.ring_slot ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, seq_val) == 64, "MgTilePublishDesc.seq_val ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, flags) == 68, "MgTilePublishDesc.flags ABI offsetof mismatch");

MG_ABI_STATIC_ASSERT(sizeof(MgTileAwaitFoldDesc) == 96, "MgTileAwaitFoldDesc ABI sizeof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, out) == 0, "MgTileAwaitFoldDesc.out ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, local_src) == 8, "MgTileAwaitFoldDesc.local_src ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, peer_wire) == 16, "MgTileAwaitFoldDesc.peer_wire ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, local_aux) == 24, "MgTileAwaitFoldDesc.local_aux ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, peer_aux) == 32, "MgTileAwaitFoldDesc.peer_aux ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, out_aux) == 40, "MgTileAwaitFoldDesc.out_aux ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, row_indices) == 48, "MgTileAwaitFoldDesc.row_indices ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, num_rows) == 56, "MgTileAwaitFoldDesc.num_rows ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, row_elems) == 60, "MgTileAwaitFoldDesc.row_elems ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, wire_codec) == 64, "MgTileAwaitFoldDesc.wire_codec ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, index_mode) == 68, "MgTileAwaitFoldDesc.index_mode ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, monoid_op) == 72, "MgTileAwaitFoldDesc.monoid_op ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, vc_id) == 76, "MgTileAwaitFoldDesc.vc_id ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, ring_slot) == 80, "MgTileAwaitFoldDesc.ring_slot ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, seq_val) == 84, "MgTileAwaitFoldDesc.seq_val ABI offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, flags) == 88, "MgTileAwaitFoldDesc.flags ABI offsetof mismatch");
