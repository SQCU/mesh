// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.
// Canonical source of truth: compiler/mesh_compiler/abi_schema.py
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#define MG_ABI_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define MG_ABI_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define MG_ABI_STATIC_ASSERT(cond, msg)
#endif

MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_BF16 == 1u, "MG_TILE_CODEC_BF16 drift");
MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_HAD8 == 2u, "MG_TILE_CODEC_HAD8 drift");
MG_ABI_STATIC_ASSERT(MG_TILE_CODEC_HAD6_PK == 3u, "MG_TILE_CODEC_HAD6_PK drift");
MG_ABI_STATIC_ASSERT(MG_TILE_IDX_CONTIG == 0u, "MG_TILE_IDX_CONTIG drift");
MG_ABI_STATIC_ASSERT(MG_TILE_IDX_GATHER == 1u, "MG_TILE_IDX_GATHER drift");
MG_ABI_STATIC_ASSERT(MG_TILE_IDX_SCATTER == 2u, "MG_TILE_IDX_SCATTER drift");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_OVERWRITE == 0u, "MG_TILE_MONOID_OVERWRITE drift");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C0_ADD == 1u, "MG_TILE_MONOID_C0_ADD drift");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C1_ONLINE_SOFTMAX == 2u, "MG_TILE_MONOID_C1_ONLINE_SOFTMAX drift");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C2_AFFINE_SCAN == 3u, "MG_TILE_MONOID_C2_AFFINE_SCAN drift");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C0_MAX == 4u, "MG_TILE_MONOID_C0_MAX drift");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C0_MIN == 5u, "MG_TILE_MONOID_C0_MIN drift");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C1_WELFORD == 6u, "MG_TILE_MONOID_C1_WELFORD drift");
MG_ABI_STATIC_ASSERT(MG_TILE_MONOID_C1_ONLINE_LSE == 7u, "MG_TILE_MONOID_C1_ONLINE_LSE drift");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_LSE_BASE_E == (1u << 0), "MG_TILE_FLAG_LSE_BASE_E drift");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_SKIP_FWHT == (1u << 1), "MG_TILE_FLAG_SKIP_FWHT drift");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_C2_LOCAL_LEFT == (1u << 2), "MG_TILE_FLAG_C2_LOCAL_LEFT drift");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_C2_DIAG_GAIN == (1u << 3), "MG_TILE_FLAG_C2_DIAG_GAIN drift");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_AUX_WELFORD3 == (1u << 4), "MG_TILE_FLAG_AUX_WELFORD3 drift");
MG_ABI_STATIC_ASSERT(MG_TILE_FLAG_SPIN_WAIT == (1u << 16), "MG_TILE_FLAG_SPIN_WAIT drift");

MG_ABI_STATIC_ASSERT(sizeof(MgTilePublishDesc) == 72, "MgTilePublishDesc sizeof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, src) == 0, "MgTilePublishDesc.src offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, peer_wire) == 8, "MgTilePublishDesc.peer_wire offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, aux_src) == 16, "MgTilePublishDesc.aux_src offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, aux_peer) == 24, "MgTilePublishDesc.aux_peer offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, row_indices) == 32, "MgTilePublishDesc.row_indices offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, num_rows) == 40, "MgTilePublishDesc.num_rows offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, row_elems) == 44, "MgTilePublishDesc.row_elems offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, wire_codec) == 48, "MgTilePublishDesc.wire_codec offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, index_mode) == 52, "MgTilePublishDesc.index_mode offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, vc_id) == 56, "MgTilePublishDesc.vc_id offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, ring_slot) == 60, "MgTilePublishDesc.ring_slot offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, seq_val) == 64, "MgTilePublishDesc.seq_val offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTilePublishDesc, flags) == 68, "MgTilePublishDesc.flags offsetof mismatch");

MG_ABI_STATIC_ASSERT(sizeof(MgTileAwaitFoldDesc) == 96, "MgTileAwaitFoldDesc sizeof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, out) == 0, "MgTileAwaitFoldDesc.out offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, local_src) == 8, "MgTileAwaitFoldDesc.local_src offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, peer_wire) == 16, "MgTileAwaitFoldDesc.peer_wire offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, local_aux) == 24, "MgTileAwaitFoldDesc.local_aux offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, peer_aux) == 32, "MgTileAwaitFoldDesc.peer_aux offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, out_aux) == 40, "MgTileAwaitFoldDesc.out_aux offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, row_indices) == 48, "MgTileAwaitFoldDesc.row_indices offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, num_rows) == 56, "MgTileAwaitFoldDesc.num_rows offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, row_elems) == 60, "MgTileAwaitFoldDesc.row_elems offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, wire_codec) == 64, "MgTileAwaitFoldDesc.wire_codec offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, index_mode) == 68, "MgTileAwaitFoldDesc.index_mode offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, monoid_op) == 72, "MgTileAwaitFoldDesc.monoid_op offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, vc_id) == 76, "MgTileAwaitFoldDesc.vc_id offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, ring_slot) == 80, "MgTileAwaitFoldDesc.ring_slot offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, seq_val) == 84, "MgTileAwaitFoldDesc.seq_val offsetof mismatch");
MG_ABI_STATIC_ASSERT(offsetof(MgTileAwaitFoldDesc, flags) == 88, "MgTileAwaitFoldDesc.flags offsetof mismatch");
