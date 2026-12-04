# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct PyTorch FX Graph -> MeshIRGraph -> SM120 (sm_120a) Literal-SASS Lowering Backend.

Peer to ``mesh_compiler.fx_metal``: shares the exact same ``MeshIRGraph``,
``IRValue``, ``IRNode``, ``StorageCodec``, ``ExecCodomain``, ``DataDomain``,
and composable ``numerics_ir`` passes, differing only in the target hardware
registry (``SM120_RTX5090_REGISTRY``) and final lowering (direct SM120 literal
SASS cubins + PCIe P2P instead of Metal command buffers + TB5 ``/mesh0`` DMA).

Zero PyTorch Inductor involvement and zero ``os.environ`` side channels.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import torch
from torch import fx

from . import numerics_ir as _numerics_ir
from . import sm120_runtime as _sm120_runtime  # noqa: F401
from .compiled_plan import ScopedWorkspacePlan, WorkspaceSlotSpec
from .hardware_model import RTX_5090_NODE
from .numerics_ir import (
    MG_BUF_ARENA,
    MG_BUF_TRANSIENT,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_DTYPE_F16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_DTYPE_U32,
    MG_EW_ADD,
    MG_EW_ADD_CONST,
    MG_EW_MUL,
    MG_EW_RSUB_CONST,
    MG_EW_SCALE,
    MG_EW_SIGMOID,
    MG_EW_SUB,
    MG_OP_BLOCK_SPLIT_PACK,
    MG_OP_ELEMENTWISE,
    MG_OP_LINEAR,
    MG_OP_RECURRENT_CARRY_STEP,
    MG_OP_RMS_NORM,
    MG_OP_WCODEC_LINEAR,
    SM120_RTX5090_REGISTRY,
    AS5KernelSpec,
    DataDomain,
    EquivalenceWitness,
    ExecCodomain,
    IRNode,
    IRValue,
    LoweringCertificate,
    MemScope,
    MeshIRGraph,
    NumericsContract,
    PassBuildPartialOrderAndEffects,
    PassCancelOrthogonalTransforms,
    PassHoistOrthoBasisTransforms,
    PassHoistTransientBuffers,
    PassLowerCodecExpr,
    PassRewriteRecurrentCarry,
    PassSelectExecCodomain,
    PassTileAlgebraify,
    PassTypeRecurrentCodecs,
    StorageCodec,
)
from .page_table_solver import UnifiedPageTablePlan, solve_unified_page_table
from .tile_algebra import SM120_TILE_ALGEBRA, is_tile_multiple
from .sm120_runtime import (
    is_sm120_cuda_device,
    preload_sm120_kernels,
)

# Canonical factorized draft opcodes (dynamic lookup avoids merge races)
MG_OP_DRAFT_GATHER_GQA_FWD: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_FWD", 115)
)
MG_OP_DRAFT_GATHER_GQA_BWD: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD", 116)
)
MG_OP_LM_HEAD_TOPK_CE_BWD: int = int(
    getattr(_numerics_ir, "MG_OP_LM_HEAD_TOPK_CE_BWD", 117)
)
MG_OP_DRAFT_GATHER_GQA_BWD_CTX: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", 118)
)
MG_OP_OPT_ADAMW: int = int(getattr(_numerics_ir, "MG_OP_OPT_ADAMW", 119))
MG_OP_OPT_MUON_NS: int = int(getattr(_numerics_ir, "MG_OP_OPT_MUON_NS", 125))

# SM120-private IR op kinds (non-colliding with native mesh-graph.h opcodes 1..999)
SM120_OP_FUSED_ADD_RMS_NORM = 1001
SM120_OP_SKINNY_GEMV_BF16 = 1002
SM120_OP_OPAQUE_USE = 1004

# Native SM120 Whole-Graph Executor tile/NIC transport op kinds (matches sm120_graph_exec.cu)
SM120_GRAPH_OP_TILE_PUBLISH = 22
SM120_GRAPH_OP_TILE_AWAIT_FOLD = 23
SM120_GRAPH_OP_STREAM_JOIN = 24
SM120_GRAPH_OP_NIC_PUBLISH = 25
SM120_GRAPH_OP_NIC_AWAIT_FOLD = 26

# Wire codec, index mode, extended monoid (0..7), and flag (bits 0..3) enums (matches sm120_ep_ipc.cu)
SM120_TILE_CODEC_RAW_U8 = 0
SM120_TILE_CODEC_BF16 = 1
SM120_TILE_CODEC_HAD8 = 2
SM120_TILE_CODEC_HAD6_PK = 3

SM120_TILE_IDX_CONTIG = 0
SM120_TILE_IDX_GATHER = 1
SM120_TILE_IDX_SCATTER = 2

SM120_TILE_MONOID_OVERWRITE = 0
SM120_TILE_MONOID_C0_ADD = 1
SM120_TILE_MONOID_C1_ONLINE_SOFTMAX = 2
SM120_TILE_MONOID_C2_AFFINE_SCAN = 3
SM120_TILE_MONOID_C0_MAX = 4
SM120_TILE_MONOID_C0_MIN = 5
SM120_TILE_MONOID_C1_WELFORD = 6
SM120_TILE_MONOID_C1_ONLINE_LSE = 7

SM120_TILE_FLAG_LSE_BASE_E = 1 << 0
SM120_TILE_FLAG_SKIP_FWHT = 1 << 1
SM120_TILE_FLAG_C2_LOCAL_LEFT = 1 << 2
SM120_TILE_FLAG_C2_DIAG_GAIN = 1 << 3

_SM120_NON_FWHT_MONOIDS = frozenset({
    SM120_TILE_MONOID_C0_MAX,
    SM120_TILE_MONOID_C0_MIN,
})


def pack_sm120_tile_flags(
    *,
    lse_base_e: bool = False,
    skip_fwht: bool = False,
    c2_local_left: bool = False,
    c2_diag_gain: bool = False,
    monoid_op: int = SM120_TILE_MONOID_OVERWRITE,
) -> int:
    """Pack 4-bit ``Sm120TileFlags`` enforcing FWHT soundness on non-homomorphic ops."""
    flags = 0
    if lse_base_e:
        flags |= SM120_TILE_FLAG_LSE_BASE_E
    if c2_local_left:
        flags |= SM120_TILE_FLAG_C2_LOCAL_LEFT
    if c2_diag_gain:
        flags |= SM120_TILE_FLAG_C2_DIAG_GAIN
    if skip_fwht and not c2_diag_gain and int(monoid_op) not in _SM120_NON_FWHT_MONOIDS:
        flags |= SM120_TILE_FLAG_SKIP_FWHT
    return flags & 0xF


def pack_sm120_tile_publish_op_flags(
    *,
    wire_codec: int = SM120_TILE_CODEC_BF16,
    index_mode: int = SM120_TILE_IDX_CONTIG,
    vc_id: int = 0,
    tile_flags: int = 0,
    stream_lane: int = 0,
    explicit_join: bool = False,
) -> int:
    """Pack ``Sm120OpDesc.flags`` for ``SM120_GRAPH_OP_TILE_PUBLISH``."""
    return (
        (int(wire_codec) & 0xF)
        | ((int(index_mode) & 0xF) << 4)
        | ((int(vc_id) & 0xFF) << 8)
        | ((int(tile_flags) & 0xF) << 16)
        | ((int(stream_lane) & 0x7) << 24)
        | ((1 << 27) if explicit_join else 0)
    )


def pack_sm120_tile_fold_op_flags(
    *,
    wire_codec: int = SM120_TILE_CODEC_BF16,
    index_mode: int = SM120_TILE_IDX_CONTIG,
    monoid_op: int = SM120_TILE_MONOID_OVERWRITE,
    vc_id: int = 0,
    tile_flags: int = 0,
    stream_lane: int = 0,
    explicit_join: bool = False,
) -> int:
    """Pack ``Sm120OpDesc.flags`` for ``TILE_AWAIT_FOLD``, ``NIC_PUBLISH``, and ``NIC_AWAIT_FOLD``."""
    eff_flags = int(tile_flags) & 0xF
    if (eff_flags & SM120_TILE_FLAG_C2_DIAG_GAIN) or int(monoid_op) in _SM120_NON_FWHT_MONOIDS:
        eff_flags &= ~SM120_TILE_FLAG_SKIP_FWHT
    return (
        (int(wire_codec) & 0xF)
        | ((int(index_mode) & 0xF) << 4)
        | ((int(monoid_op) & 0xF) << 8)
        | ((int(vc_id) & 0xFF) << 12)
        | (eff_flags << 20)
        | ((int(stream_lane) & 0x7) << 24)
        | ((1 << 27) if explicit_join else 0)
    )


def build_sm120_tile_publish_op(
    *,
    src_slot: int,
    peer_dst_slot: int,
    num_rows: int,
    row_elems: int,
    local_dst_slot: int = -1,
    row_indices_slot: int = -1,
    dev_row_count_slot: int = -1,
    dev_seq_slot: int = -1,
    dev_done_slot: int = -1,
    peer_flag_slot: int = -1,
    aux_src_slot: int = -1,
    aux_peer_dst_slot: int = -1,
    src_row_limit: int = 0,
    aux_bytes: int = 0,
    wire_codec: int = SM120_TILE_CODEC_BF16,
    index_mode: int = SM120_TILE_IDX_CONTIG,
    vc_id: int = 0,
    tile_flags: int = 0,
    stream_lane: int = 0,
    explicit_join: bool = False,
) -> dict[str, Any]:
    """Build a canonical ``SM120_GRAPH_OP_TILE_PUBLISH`` descriptor dictionary."""
    return {
        "op_kind": SM120_GRAPH_OP_TILE_PUBLISH,
        "flags": pack_sm120_tile_publish_op_flags(
            wire_codec=wire_codec,
            index_mode=index_mode,
            vc_id=vc_id,
            tile_flags=tile_flags,
            stream_lane=stream_lane,
            explicit_join=explicit_join,
        ),
        "in_slots": [
            int(src_slot),
            int(row_indices_slot),
            int(dev_row_count_slot),
            int(dev_seq_slot),
            int(dev_done_slot),
            int(aux_src_slot),
            -1,
            -1,
        ],
        "out_slots": [
            int(local_dst_slot),
            int(peer_dst_slot),
            int(peer_flag_slot),
            int(aux_peer_dst_slot),
        ],
        "u": [
            int(num_rows),
            int(row_elems),
            int(src_row_limit),
            int(aux_bytes),
            0,
            0,
            0,
            0,
        ],
        "f": [0.0, 0.0, 0.0, 0.0],
    }


def build_sm120_tile_await_fold_op(
    *,
    out_slot: int,
    peer_src_slot: int,
    num_rows: int,
    row_elems: int,
    local_src_slot: int = -1,
    local_aux_slot: int = -1,
    peer_aux_slot: int = -1,
    out_aux_slot: int = -1,
    row_indices_slot: int = -1,
    local_flag_slot: int = -1,
    dev_seq_slot: int = -1,
    wire_codec: int = SM120_TILE_CODEC_BF16,
    index_mode: int = SM120_TILE_IDX_CONTIG,
    monoid_op: int = SM120_TILE_MONOID_OVERWRITE,
    vc_id: int = 0,
    tile_flags: int = 0,
    stream_lane: int = 0,
    explicit_join: bool = False,
) -> dict[str, Any]:
    """Build a canonical ``SM120_GRAPH_OP_TILE_AWAIT_FOLD`` descriptor dictionary."""
    return {
        "op_kind": SM120_GRAPH_OP_TILE_AWAIT_FOLD,
        "flags": pack_sm120_tile_fold_op_flags(
            wire_codec=wire_codec,
            index_mode=index_mode,
            monoid_op=monoid_op,
            vc_id=vc_id,
            tile_flags=tile_flags,
            stream_lane=stream_lane,
            explicit_join=explicit_join,
        ),
        "in_slots": [
            int(local_src_slot),
            int(peer_src_slot),
            int(local_aux_slot),
            int(peer_aux_slot),
            int(row_indices_slot),
            int(local_flag_slot),
            int(dev_seq_slot),
            -1,
        ],
        "out_slots": [int(out_slot), int(out_aux_slot), -1, -1],
        "u": [int(num_rows), int(row_elems), 0, 0, 0, 0, 0, 0],
        "f": [0.0, 0.0, 0.0, 0.0],
    }


def build_sm120_nic_publish_op(
    *,
    local_src_slot: int,
    num_rows: int,
    row_elems: int,
    nic_handle_slot: int = -1,
    nic_handle_ptr: int = 0,
    local_aux_slot: int = -1,
    row_indices_slot: int = -1,
    local_dst_slot: int = -1,
    aux_local_dst_slot: int = -1,
    aux_row_bytes: int = 0,
    wire_codec: int = SM120_TILE_CODEC_HAD6_PK,
    index_mode: int = SM120_TILE_IDX_CONTIG,
    monoid_op: int = SM120_TILE_MONOID_OVERWRITE,
    vc_id: int = 0,
    rail_idx: int = -1,
    tile_flags: int = 0,
    stream_lane: int = 0,
    explicit_join: bool = False,
) -> dict[str, Any]:
    """Build a canonical CUDA-Graph-capturable ``SM120_GRAPH_OP_NIC_PUBLISH`` descriptor."""
    return {
        "op_kind": SM120_GRAPH_OP_NIC_PUBLISH,
        "flags": pack_sm120_tile_fold_op_flags(
            wire_codec=wire_codec,
            index_mode=index_mode,
            monoid_op=monoid_op,
            vc_id=vc_id,
            tile_flags=tile_flags,
            stream_lane=stream_lane,
            explicit_join=explicit_join,
        ),
        "in_slots": [
            int(local_src_slot),
            int(local_aux_slot),
            int(row_indices_slot),
            int(nic_handle_slot),
            -1,
            -1,
            -1,
            -1,
        ],
        "out_slots": [int(local_dst_slot), int(aux_local_dst_slot), -1, -1],
        "u": [
            int(num_rows),
            int(row_elems),
            int(aux_row_bytes),
            int(rail_idx),
            int(nic_handle_ptr),
            0,
            0,
            0,
        ],
        "f": [0.0, 0.0, 0.0, 0.0],
    }


def build_sm120_nic_await_fold_op(
    *,
    out_slot: int,
    num_rows: int,
    row_elems: int,
    nic_handle_slot: int = -1,
    nic_handle_ptr: int = 0,
    local_src_slot: int = -1,
    local_aux_slot: int = -1,
    out_aux_slot: int = -1,
    row_indices_slot: int = -1,
    aux_row_bytes: int = 0,
    wire_codec: int = SM120_TILE_CODEC_HAD6_PK,
    index_mode: int = SM120_TILE_IDX_CONTIG,
    monoid_op: int = SM120_TILE_MONOID_C0_ADD,
    vc_id: int = 0,
    rail_idx: int = -1,
    tile_flags: int = 0,
    stream_lane: int = 0,
    explicit_join: bool = False,
) -> dict[str, Any]:
    """Build a canonical CUDA-Graph-capturable ``SM120_GRAPH_OP_NIC_AWAIT_FOLD`` descriptor."""
    return {
        "op_kind": SM120_GRAPH_OP_NIC_AWAIT_FOLD,
        "flags": pack_sm120_tile_fold_op_flags(
            wire_codec=wire_codec,
            index_mode=index_mode,
            monoid_op=monoid_op,
            vc_id=vc_id,
            tile_flags=tile_flags,
            stream_lane=stream_lane,
            explicit_join=explicit_join,
        ),
        "in_slots": [
            int(local_src_slot),
            int(local_aux_slot),
            int(row_indices_slot),
            int(nic_handle_slot),
            -1,
            -1,
            -1,
            -1,
        ],
        "out_slots": [int(out_slot), int(out_aux_slot), -1, -1],
        "u": [
            int(num_rows),
            int(row_elems),
            int(aux_row_bytes),
            int(rail_idx),
            int(nic_handle_ptr),
            0,
            0,
            0,
        ],
        "f": [0.0, 0.0, 0.0, 0.0],
    }


def build_sm120_stream_join_op(lane_mask: int = 0x7F) -> dict[str, Any]:
    """Build a canonical ``SM120_GRAPH_OP_STREAM_JOIN`` descriptor for aux stream lanes ``1..7``."""
    return {
        "op_kind": SM120_GRAPH_OP_STREAM_JOIN,
        "flags": 0,
        "in_slots": [-1, -1, -1, -1, -1, -1, -1, -1],
        "out_slots": [-1, -1, -1, -1],
        "u": [int(lane_mask) & 0x7F, 0, 0, 0, 0, 0, 0, 0],
        "f": [0.0, 0.0, 0.0, 0.0],
    }


@dataclass(frozen=True)
class Sm120FlowGraphPlan:
    """SM120 multi-stream CUDA-Graph op plan lowered from a coflow or fabric systolic schedule."""

    ops: tuple[dict[str, Any], ...]
    arena_plan: Any  # WaveArenaPlan
    slab_lifetimes: tuple[Any, ...]  # tuple[WaveSlabLifetime, ...]
    op_wave_ids: tuple[int, ...]
    op_lanes: tuple[int, ...]
    op_slab_indices: tuple[int, ...]
    num_waves: int
    num_intra_ops: int
    num_nic_ops: int
    num_stream_joins: int
    used_aux_lanes: tuple[int, ...]
    join_masks: tuple[int, ...]
    slab_safety_verified: bool


@dataclass(frozen=True)
class _FlowTransferUnit:
    unit_id: str
    edge_id: str
    chunk_id: int
    slab_id: str
    wave: int
    tier: int
    is_nic: bool
    rail_idx: int
    num_rows: int
    row_elems: int
    aux_bytes_per_row: int
    wire_bytes: int
    wire_codec: int
    src_index_mode: int
    dst_index_mode: int
    monoid_op: int
    vc_id: int
    pub_tile_flags: int
    await_tile_flags: int
    peer_mask: int
    dep_unit_ids: tuple[str, ...]
    src_index_buf: str = ""
    dst_index_buf: str = ""


def _map_wire_codec_to_sm120(codec_name: str) -> int:
    name = str(codec_name).lower()
    if name == "raw_u8":
        return SM120_TILE_CODEC_RAW_U8
    if name in ("had8", "had8_gather"):
        return SM120_TILE_CODEC_HAD8
    if name == "had6_pk":
        return SM120_TILE_CODEC_HAD6_PK
    return SM120_TILE_CODEC_BF16


def _map_index_kind_to_sm120(kind_val: str) -> int:
    kv = str(kind_val).lower()
    if kv == "gather":
        return SM120_TILE_IDX_GATHER
    if kv == "scatter":
        return SM120_TILE_IDX_SCATTER
    return SM120_TILE_IDX_CONTIG


def _map_monoid_kind_to_sm120(monoid_kind: str) -> int:
    mk = str(monoid_kind).lower()
    if mk in ("c0_add", "c0_sum", "sum", "add"):
        return SM120_TILE_MONOID_C0_ADD
    if mk in ("c1_online_softmax", "online_softmax"):
        return SM120_TILE_MONOID_C1_ONLINE_SOFTMAX
    if mk in ("c2_affine_scan", "affine_scan", "c2_matrix_scan", "matrix_scan"):
        return SM120_TILE_MONOID_C2_AFFINE_SCAN
    if mk in ("c0_max", "max"):
        return SM120_TILE_MONOID_C0_MAX
    if mk in ("c0_min", "min"):
        return SM120_TILE_MONOID_C0_MIN
    if mk in ("welford", "c1_welford"):
        return SM120_TILE_MONOID_C1_WELFORD
    if mk in ("online_lse", "c1_online_lse"):
        return SM120_TILE_MONOID_C1_ONLINE_LSE
    return SM120_TILE_MONOID_OVERWRITE


def _edge_is_nic_tier(edge: Any, link: Any | None) -> bool:
    from .tile_monoid_ir import TransferMechanism

    if int(edge.src.node_id) != int(edge.dst.node_id):
        return True
    mech = getattr(edge, "transfer_mechanism", None)
    if mech in (
        TransferMechanism.HOST_PINNED_SOCKET_RAIL,
        TransferMechanism.RDMA_WRITE_IMM,
        TransferMechanism.TB5_MESH0_RDMA_WRITE,
    ):
        return True
    if link is not None:
        if not link.is_intra_node:
            return True
        if str(link.transport).lower() in ("tb_ip_rail", "eth_rail", "roce_rdma", "tb5_rdma"):
            return True
    return False


def _edge_peer_mask(edge: Any) -> int:
    if int(edge.src.node_id) != int(edge.dst.node_id):
        return (1 << (int(edge.src.node_id) & 31)) | (1 << (int(edge.dst.node_id) & 31))
    if int(edge.src.device_id) != int(edge.dst.device_id):
        return (1 << (int(edge.src.device_id) & 31)) | (1 << (int(edge.dst.device_id) & 31))
    return 0


def _normalize_flow_schedule_units(schedule: Any) -> list[_FlowTransferUnit]:
    """Normalize any tile_monoid_ir transfer/coflow schedule into wave-ordered transfer units."""
    from .algebra import ALG_C2_INTERVAL
    from .tile_monoid_ir import (
        CoflowSchedulePlan,
        ConcurrentTileTransferSchedule,
        FabricTileTransferSchedule,
        TileTransferGraph,
    )

    if isinstance(schedule, (FabricTileTransferSchedule, ConcurrentTileTransferSchedule)):
        pub_ops = [op for op in schedule.ops if op.kind == "tile_publish"]
        if not pub_ops:
            return []

        fabric = schedule.fabric if isinstance(schedule, FabricTileTransferSchedule) else None
        fixed_link = schedule.link if isinstance(schedule, ConcurrentTileTransferSchedule) else None

        by_edge_chunks: dict[str, list[int]] = {}
        edge_map: dict[str, Any] = {}
        tok_map: dict[tuple[str, int], Any] = {}
        for op in pub_ops:
            eid = op.edge.edge_id
            cid = int(op.token.chunk_id)
            by_edge_chunks.setdefault(eid, []).append(cid)
            edge_map[eid] = op.edge
            tok_map[(eid, cid)] = op.token

        unit_wave: dict[tuple[str, int], int] = {}

        def _compute_wave(eid: str, cid: int, visiting: set[tuple[str, int]]) -> int:
            key = (eid, cid)
            if key in unit_wave:
                return unit_wave[key]
            if key in visiting:
                return max(0, int(edge_map[eid].tier)) + cid
            visiting.add(key)
            e = edge_map[eid]
            base_w = max(0, int(e.tier))
            for dep in e.depends_on:
                if dep in by_edge_chunks:
                    for dcid in by_edge_chunks[dep]:
                        base_w = max(base_w, _compute_wave(dep, dcid, visiting) + 1)
            w = base_w + cid
            for sdep in e.stream_depends_on:
                if sdep in by_edge_chunks:
                    target_cid = cid if (sdep, cid) in tok_map else by_edge_chunks[sdep][-1]
                    w = max(w, _compute_wave(sdep, target_cid, visiting) + 1)
            visiting.discard(key)
            unit_wave[key] = w
            return w

        for op in pub_ops:
            _compute_wave(op.edge.edge_id, int(op.token.chunk_id), set())

        nic_rail_map: dict[str, int] = {}
        units: list[_FlowTransferUnit] = []
        for op in pub_ops:
            e = op.edge
            tok = op.token
            cid = int(tok.chunk_id)
            lk = (
                fabric.link_by_id(e.link_id)
                if (fabric is not None and e.link_id)
                else (fabric.fastest_link(e.src, e.dst) if fabric is not None else fixed_link)
            )
            is_nic = _edge_is_nic_tier(e, lk)
            rail_idx = -1
            if is_nic:
                rail_key = (
                    (lk.transport if lk is not None else "") or e.link_id or f"n{e.src.node_id}_n{e.dst.node_id}"
                )
                if rail_key not in nic_rail_map:
                    nic_rail_map[rail_key] = len(nic_rail_map)
                rail_idx = nic_rail_map[rail_key]

            mon_op = _map_monoid_kind_to_sm120(e.monoid_kind)
            c2_diag = bool((not e.effective_scalar_gain) and int(e.alg_class) == ALG_C2_INTERVAL)
            c2_local = bool(e.operand_order == "local_left")
            pub_flags = pack_sm120_tile_flags(
                skip_fwht=bool(e.skip_encode_fwht),
                c2_local_left=c2_local,
                c2_diag_gain=c2_diag,
                monoid_op=mon_op,
            )
            await_flags = pack_sm120_tile_flags(
                skip_fwht=bool(e.skip_decode_fwht),
                c2_local_left=c2_local,
                c2_diag_gain=c2_diag,
                monoid_op=mon_op,
            )

            deps: list[str] = []
            if cid == 0:
                for dep in e.depends_on:
                    for dcid in by_edge_chunks.get(dep, ()):
                        deps.append(tok_map[(dep, dcid)].token_id)
            for sdep in e.stream_depends_on:
                if sdep in by_edge_chunks:
                    target_cid = cid if (sdep, cid) in tok_map else by_edge_chunks[sdep][-1]
                    deps.append(tok_map[(sdep, target_cid)].token_id)

            chunk_rows = max(1, int(tok.row_hi) - int(tok.row_lo))
            units.append(
                _FlowTransferUnit(
                    unit_id=tok.token_id,
                    edge_id=e.edge_id,
                    chunk_id=cid,
                    slab_id=tok.token_id,
                    wave=unit_wave[(e.edge_id, cid)],
                    tier=int(e.tier),
                    is_nic=is_nic,
                    rail_idx=rail_idx,
                    num_rows=chunk_rows,
                    row_elems=max(1, int(e.row_elems)),
                    aux_bytes_per_row=max(0, int(e.aux_bytes_per_row)),
                    wire_bytes=max(64, int(tok.wire_bytes)),
                    wire_codec=_map_wire_codec_to_sm120(e.wire_codec.name),
                    src_index_mode=_map_index_kind_to_sm120(e.src_index_map.kind.value),
                    dst_index_mode=_map_index_kind_to_sm120(e.dst_index_map.kind.value),
                    monoid_op=mon_op,
                    vc_id=int(tok.vc.vc_id),
                    pub_tile_flags=pub_flags,
                    await_tile_flags=await_flags,
                    peer_mask=_edge_peer_mask(e),
                    dep_unit_ids=tuple(deps),
                    src_index_buf=str(e.src_index_map.index_buf),
                    dst_index_buf=str(e.dst_index_map.index_buf),
                )
            )
        return units

    if isinstance(schedule, TileTransferGraph):
        edges = tuple(schedule.edges)
        if not edges:
            return []
        by_id = {e.edge_id: e for e in edges}
        edge_wave: dict[str, int] = {}

        def _g_wave(eid: str, visiting: set[str]) -> int:
            if eid in edge_wave:
                return edge_wave[eid]
            if eid in visiting:
                return max(0, int(by_id[eid].tier))
            visiting.add(eid)
            e = by_id[eid]
            w = max(0, int(e.tier))
            for d in e.depends_on + e.stream_depends_on:
                if d in by_id:
                    w = max(w, _g_wave(d, visiting) + 1)
            visiting.discard(eid)
            edge_wave[eid] = w
            return w

        for e in edges:
            _g_wave(e.edge_id, set())

        vc_counter: dict[str, int] = {}
        nic_rail_map = {}
        units = []
        for e in edges:
            is_nic = _edge_is_nic_tier(e, None)
            rail_idx = -1
            if is_nic:
                rk = e.link_id or f"n{e.src.node_id}_n{e.dst.node_id}"
                if rk not in nic_rail_map:
                    nic_rail_map[rk] = len(nic_rail_map)
                rail_idx = nic_rail_map[rk]
            lk_key = e.link_id or f"{e.src.node_id}:{e.src.device_id}->{e.dst.node_id}:{e.dst.device_id}"
            vc_id = vc_counter.get(lk_key, 0)
            vc_counter[lk_key] = vc_id + 1
            mon_op = _map_monoid_kind_to_sm120(e.monoid_kind)
            c2_diag = bool((not e.effective_scalar_gain) and int(e.alg_class) == ALG_C2_INTERVAL)
            c2_local = bool(e.operand_order == "local_left")
            pub_flags = pack_sm120_tile_flags(
                skip_fwht=bool(e.skip_encode_fwht),
                c2_local_left=c2_local,
                c2_diag_gain=c2_diag,
                monoid_op=mon_op,
            )
            await_flags = pack_sm120_tile_flags(
                skip_fwht=bool(e.skip_decode_fwht),
                c2_local_left=c2_local,
                c2_diag_gain=c2_diag,
                monoid_op=mon_op,
            )
            units.append(
                _FlowTransferUnit(
                    unit_id=e.edge_id,
                    edge_id=e.edge_id,
                    chunk_id=0,
                    slab_id=e.edge_id,
                    wave=edge_wave[e.edge_id],
                    tier=int(e.tier),
                    is_nic=is_nic,
                    rail_idx=rail_idx,
                    num_rows=max(1, int(e.num_rows)),
                    row_elems=max(1, int(e.row_elems)),
                    aux_bytes_per_row=max(0, int(e.aux_bytes_per_row)),
                    wire_bytes=max(64, int(e.wire_bytes)),
                    wire_codec=_map_wire_codec_to_sm120(e.wire_codec.name),
                    src_index_mode=_map_index_kind_to_sm120(e.src_index_map.kind.value),
                    dst_index_mode=_map_index_kind_to_sm120(e.dst_index_map.kind.value),
                    monoid_op=mon_op,
                    vc_id=vc_id,
                    pub_tile_flags=pub_flags,
                    await_tile_flags=await_flags,
                    peer_mask=_edge_peer_mask(e),
                    dep_unit_ids=tuple(d for d in (e.depends_on + e.stream_depends_on) if d in by_id),
                    src_index_buf=str(e.src_index_map.index_buf),
                    dst_index_buf=str(e.dst_index_map.index_buf),
                )
            )
        return units

    if isinstance(schedule, CoflowSchedulePlan):
        if not schedule.coflows:
            return []
        fid_low = str(schedule.fabric_id).lower()
        is_intra_only = ("pcie" in fid_low or "intra" in fid_low) and not any(
            k in fid_low for k in ("ws1_ws2", "tb5", "rdma", "nic", "dual_rail")
        )
        # Bucket coflows by earliest_start_us (rounded to 1 us) so concurrent coflows share a wave.
        start_buckets = sorted({round(float(cf.earliest_start_us), 1) for cf in schedule.coflows})
        bucket_to_wave = {b: idx for idx, b in enumerate(start_buckets)}
        prev_wave_crit_units: dict[int, list[str]] = {}
        units = []
        for idx, cf in enumerate(sorted(schedule.coflows, key=lambda g: (g.earliest_start_us, g.priority, g.coflow_id))):
            base_w = bucket_to_wave[round(float(cf.earliest_start_us), 1)]
            n_chunks = max(1, int(cf.recommended_chunks))
            chunk_bytes = max(64, int(math.ceil(max(64, int(cf.wire_bytes)) / n_chunks)))
            row_elems = 256
            num_rows = max(1, int(math.ceil(chunk_bytes / (row_elems * 2))))
            deps_for_w = tuple(prev_wave_crit_units.get(base_w - 1, ())) if base_w > 0 else ()
            for c in range(n_chunks):
                uid = f"coflow_{cf.coflow_id}_c{c}"
                w = base_w + c
                is_nic = not is_intra_only
                units.append(
                    _FlowTransferUnit(
                        unit_id=uid,
                        edge_id=f"coflow_{cf.coflow_id}",
                        chunk_id=c,
                        slab_id=uid,
                        wave=w,
                        tier=1 if is_nic else 0,
                        is_nic=is_nic,
                        rail_idx=(idx % 2) if is_nic else -1,
                        num_rows=num_rows,
                        row_elems=row_elems,
                        aux_bytes_per_row=0,
                        wire_bytes=chunk_bytes,
                        wire_codec=SM120_TILE_CODEC_HAD6_PK if is_nic else SM120_TILE_CODEC_BF16,
                        src_index_mode=SM120_TILE_IDX_CONTIG,
                        dst_index_mode=SM120_TILE_IDX_CONTIG,
                        monoid_op=SM120_TILE_MONOID_C0_ADD,
                        vc_id=idx & 0x7,
                        pub_tile_flags=0,
                        await_tile_flags=0,
                        peer_mask=int(cf.peer_mask),
                        dep_unit_ids=deps_for_w if c == 0 else (),
                    )
                )
                if cf.priority <= 1:
                    prev_wave_crit_units.setdefault(w, []).append(uid)
        return units

    raise TypeError(
        f"Unsupported flow schedule type for SM120 graph lowering: {type(schedule).__name__}. "
        f"Expected FabricTileTransferSchedule, ConcurrentTileTransferSchedule, TileTransferGraph, or CoflowSchedulePlan."
    )


def lower_flow_schedule_to_sm120_graph_ops(
    schedule: Any,
    *,
    arena_plan: Any | None = None,
    slot_map: dict[Any, int] | None = None,
    max_aux_lanes: int = 7,
) -> Sm120FlowGraphPlan:
    """Lower a coflow / dependent-flow systolic schedule into SM120 multi-stream CUDA-Graph ops.

    - Assigns concurrent independent edges/chunks in each wave to non-colliding aux stream lanes
      ``1..max_aux_lanes`` (clamped to ``1..7``, matching ``kGraphMaxAuxStreams`` in ``sm120_graph_exec.cu``).
    - Routes intra-node edges to ``SM120_GRAPH_OP_TILE_PUBLISH`` / ``SM120_GRAPH_OP_TILE_AWAIT_FOLD``
      and cross-node NIC-tier edges to ``SM120_GRAPH_OP_NIC_PUBLISH`` / ``SM120_GRAPH_OP_NIC_AWAIT_FOLD``.
    - Automatically calls ``wave_arena_ir.pass_allocate_wave_arena_slots`` when ``arena_plan is None``
      to assign provably race-free physical crossing-slab indices and verifies them via
      ``wave_arena_ir.verify_wave_slab_safety``.
    - Emits exact wave-boundary ``SM120_GRAPH_OP_STREAM_JOIN`` bitmasks (bit ``lane - 1``) only where
      dependent waves require synchronization, allowing independent concurrent flows to overlap.
    """
    from .wave_arena_ir import (
        WaveArenaPlan,
        WaveSlabLifetime,
        pass_allocate_wave_arena_slots,
        verify_wave_slab_safety,
    )

    lanes_cap = max(1, min(7, int(max_aux_lanes)))
    smap = dict(slot_map) if slot_map is not None else {}
    units = _normalize_flow_schedule_units(schedule)

    if not units:
        empty_plan = (
            arena_plan
            if arena_plan is not None
            else WaveArenaPlan((), (), 0, 0, 0, 0, ())
        )
        return Sm120FlowGraphPlan(
            ops=(),
            arena_plan=empty_plan,
            slab_lifetimes=(),
            op_wave_ids=(),
            op_lanes=(),
            op_slab_indices=(),
            num_waves=0,
            num_intra_ops=0,
            num_nic_ops=0,
            num_stream_joins=0,
            used_aux_lanes=(),
            join_masks=(),
            slab_safety_verified=True,
        )

    # 1. Derive per-unit WaveSlabLifetimes and allocate/verify race-free physical slabs.
    # Crossing slabs remain live through peer retirement (retire_lag waves after publish_wave:
    # 2 waves for NIC/pairwise phases -> 3-wave ring with guard=1, matching commit 61e4f3260).
    slab_lifetimes: list[WaveSlabLifetime] = []
    for u in units:
        retire_lag = 2 if (u.is_nic or u.peer_mask != 0) else 1
        retire_w = int(u.wave) + retire_lag
        slab_lifetimes.append(
            WaveSlabLifetime(
                slab_id=u.slab_id,
                size_bytes=max(64, int(u.wire_bytes)),
                publish_wave=int(u.wave),
                max_peer_retire_wave=retire_w,
                vc_id=int(u.vc_id),
                peer_mask=int(u.peer_mask),
            )
        )

    if arena_plan is None:
        eff_arena_plan = pass_allocate_wave_arena_slots(
            (),
            slab_lifetimes,
            retire_guard_waves=1,
        )
        is_safe, errs = verify_wave_slab_safety(
            eff_arena_plan,
            (),
            slab_lifetimes,
            retire_guard_waves=1,
        )
        if not is_safe:
            raise RuntimeError(f"Wave slab safety check failed: {'; '.join(errs)}")
    else:
        eff_arena_plan = arena_plan
        existing_ids = {s.slab_id for s in eff_arena_plan.slab_slots}
        covered_lts = [lt for lt in slab_lifetimes if lt.slab_id in existing_ids]
        is_safe, _errs = verify_wave_slab_safety(
            eff_arena_plan,
            (),
            covered_lts,
            retire_guard_waves=1,
        )

    slab_idx_by_id: dict[str, int] = {
        s.slab_id: int(s.physical_slab_idx) for s in eff_arena_plan.slab_slots
    }

    # 2. Group transfer units by topological wave, sub-batching any wave exceeding lanes_cap
    # so every execution wave has strictly non-colliding aux lanes in 1..lanes_cap.
    raw_waves_map: dict[int, list[_FlowTransferUnit]] = {}
    for u in units:
        raw_waves_map.setdefault(u.wave, []).append(u)
    exec_waves: list[tuple[int, list[_FlowTransferUnit]]] = []
    exec_wave_idx = 0
    for rw in sorted(raw_waves_map.keys()):
        w_list = raw_waves_map[rw]
        for start in range(0, len(w_list), lanes_cap):
            exec_waves.append((exec_wave_idx, w_list[start : start + lanes_cap]))
            exec_wave_idx += 1

    # Preserve stable lane affinity per edge across systolic chunks while guaranteeing
    # zero lane collisions among concurrent units in the same execution wave.
    edge_preferred_lane: dict[str, int] = {}
    unit_lane: dict[str, int] = {}
    active_lanes_mask = 0
    unjoined_unit_lanes: dict[str, int] = {}

    ops: list[dict[str, Any]] = []
    op_wave_ids: list[int] = []
    op_lanes: list[int] = []
    op_slab_indices: list[int] = []
    join_masks: list[int] = []
    used_lanes_set: set[int] = set()
    num_intra_ops = 0
    num_nic_ops = 0

    def _resolve_slot(keys: tuple[Any, ...], default: int) -> int:
        for k in keys:
            if k in smap:
                return int(smap[k])
        return int(default)

    for w, wave_units in exec_waves:

        # Check if any unit in this wave depends on an unjoined unit from an earlier wave.
        dep_lanes_mask = 0
        for u in wave_units:
            for dep_id in u.dep_unit_ids:
                dl = unjoined_unit_lanes.get(dep_id)
                if dl is not None and dl > 0:
                    dep_lanes_mask |= 1 << (dl - 1)

        if dep_lanes_mask != 0:
            # Join exact active predecessor lanes (if all active lanes need joining to reset
            # fork_ev cleanly in sm120_graph_exec.cu, join active_lanes_mask; otherwise join dep_lanes_mask).
            jmask = (active_lanes_mask if (active_lanes_mask & dep_lanes_mask) == active_lanes_mask else dep_lanes_mask) & 0x7F
            if jmask != 0:
                ops.append(build_sm120_stream_join_op(jmask))
                op_wave_ids.append(w)
                op_lanes.append(0)
                op_slab_indices.append(-1)
                join_masks.append(jmask)
                active_lanes_mask &= ~jmask
                unjoined_unit_lanes = {
                    uid: ln
                    for uid, ln in unjoined_unit_lanes.items()
                    if ((1 << (ln - 1)) & jmask) == 0
                }

        # Assign disjoint aux lanes 1..lanes_cap to concurrent units in wave w.
        wave_used_lanes: set[int] = set()
        next_rr = 0
        for u in wave_units:
            pref = edge_preferred_lane.get(u.edge_id)
            if pref is not None and pref not in wave_used_lanes and 1 <= pref <= lanes_cap:
                lane = pref
            else:
                lane = 0
                for cand in range(1, lanes_cap + 1):
                    if cand not in wave_used_lanes:
                        lane = cand
                        break
                if lane == 0:
                    lane = (next_rr % lanes_cap) + 1
                    next_rr += 1
            wave_used_lanes.add(lane)
            edge_preferred_lane[u.edge_id] = lane
            unit_lane[u.unit_id] = lane
            used_lanes_set.add(lane)

        # Emit all PUBLISH ops in wave w across disjoint aux lanes BEFORE AWAIT_FOLD ops
        # (prevents eager-stream publish/await ordering hazards while preserving per-lane FIFO).
        wave_pub_records: list[tuple[dict[str, Any], int, int]] = []
        wave_await_records: list[tuple[dict[str, Any], int, int, str]] = []
        for u in wave_units:
            lane = unit_lane[u.unit_id]
            phys_slab = slab_idx_by_id.get(
                u.slab_id,
                slab_idx_by_id.get(u.edge_id, 0),
            )
            src_slot = _resolve_slot(((u.edge_id, "src"), f"{u.edge_id}:src", u.edge_id), phys_slab)
            peer_dst_slot = _resolve_slot(
                ((u.edge_id, "peer_dst"), f"slab_{phys_slab}", "peer_dst"),
                100 + phys_slab,
            )
            peer_src_slot = _resolve_slot(
                ((u.edge_id, "peer_src"), f"slab_{phys_slab}", "peer_src"),
                100 + phys_slab,
            )
            out_slot = _resolve_slot(
                ((u.edge_id, "out"), f"{u.edge_id}:out", "out"),
                200 + phys_slab,
            )
            local_src_slot = _resolve_slot(
                ((u.edge_id, "local_src"), f"{u.edge_id}:local_src"),
                src_slot,
            )
            src_idx_slot = _resolve_slot((u.src_index_buf,), -1) if u.src_index_buf else -1
            dst_idx_slot = _resolve_slot((u.dst_index_buf,), -1) if u.dst_index_buf else -1
            nic_handle_slot = _resolve_slot(((u.edge_id, "nic_handle"), "nic_handle"), -1)
            nic_handle_ptr = int(smap.get("nic_handle_ptr", 0))

            if u.is_nic:
                pub_op = build_sm120_nic_publish_op(
                    local_src_slot=src_slot,
                    num_rows=u.num_rows,
                    row_elems=u.row_elems,
                    nic_handle_slot=nic_handle_slot,
                    nic_handle_ptr=nic_handle_ptr,
                    row_indices_slot=src_idx_slot,
                    local_dst_slot=peer_dst_slot,
                    aux_row_bytes=u.aux_bytes_per_row,
                    wire_codec=u.wire_codec,
                    index_mode=u.src_index_mode,
                    monoid_op=u.monoid_op,
                    vc_id=u.vc_id,
                    rail_idx=u.rail_idx,
                    tile_flags=u.pub_tile_flags,
                    stream_lane=lane,
                    explicit_join=False,
                )
                await_op = build_sm120_nic_await_fold_op(
                    out_slot=out_slot,
                    num_rows=u.num_rows,
                    row_elems=u.row_elems,
                    nic_handle_slot=nic_handle_slot,
                    nic_handle_ptr=nic_handle_ptr,
                    local_src_slot=local_src_slot,
                    row_indices_slot=dst_idx_slot,
                    aux_row_bytes=u.aux_bytes_per_row,
                    wire_codec=u.wire_codec,
                    index_mode=u.dst_index_mode,
                    monoid_op=u.monoid_op,
                    vc_id=u.vc_id,
                    rail_idx=u.rail_idx,
                    tile_flags=u.await_tile_flags,
                    stream_lane=lane,
                    explicit_join=False,
                )
                num_nic_ops += 2
            else:
                pub_op = build_sm120_tile_publish_op(
                    src_slot=src_slot,
                    peer_dst_slot=peer_dst_slot,
                    num_rows=u.num_rows,
                    row_elems=u.row_elems,
                    row_indices_slot=src_idx_slot,
                    aux_bytes=u.aux_bytes_per_row,
                    wire_codec=u.wire_codec,
                    index_mode=u.src_index_mode,
                    vc_id=u.vc_id,
                    tile_flags=u.pub_tile_flags,
                    stream_lane=lane,
                    explicit_join=False,
                )
                await_op = build_sm120_tile_await_fold_op(
                    out_slot=out_slot,
                    peer_src_slot=peer_src_slot,
                    num_rows=u.num_rows,
                    row_elems=u.row_elems,
                    local_src_slot=local_src_slot,
                    row_indices_slot=dst_idx_slot,
                    wire_codec=u.wire_codec,
                    index_mode=u.dst_index_mode,
                    monoid_op=u.monoid_op,
                    vc_id=u.vc_id,
                    tile_flags=u.await_tile_flags,
                    stream_lane=lane,
                    explicit_join=False,
                )
                num_intra_ops += 2

            wave_pub_records.append((pub_op, lane, phys_slab))
            wave_await_records.append((await_op, lane, phys_slab, u.unit_id))

        for pub_op, lane, phys_slab in wave_pub_records:
            ops.append(pub_op)
            op_wave_ids.append(w)
            op_lanes.append(lane)
            op_slab_indices.append(phys_slab)

        for await_op, lane, phys_slab, uid in wave_await_records:
            ops.append(await_op)
            op_wave_ids.append(w)
            op_lanes.append(lane)
            op_slab_indices.append(phys_slab)
            active_lanes_mask |= 1 << (lane - 1)
            unjoined_unit_lanes[uid] = lane

    # Final wave-end STREAM_JOIN for all still-active aux lanes so main stream sees all results.
    if active_lanes_mask != 0:
        final_mask = active_lanes_mask & 0x7F
        ops.append(build_sm120_stream_join_op(final_mask))
        op_wave_ids.append(exec_waves[-1][0])
        op_lanes.append(0)
        op_slab_indices.append(-1)
        join_masks.append(final_mask)

    return Sm120FlowGraphPlan(
        ops=tuple(ops),
        arena_plan=eff_arena_plan,
        slab_lifetimes=tuple(slab_lifetimes),
        op_wave_ids=tuple(op_wave_ids),
        op_lanes=tuple(op_lanes),
        op_slab_indices=tuple(op_slab_indices),
        num_waves=len(exec_waves),
        num_intra_ops=num_intra_ops,
        num_nic_ops=num_nic_ops,
        num_stream_joins=len(join_masks),
        used_aux_lanes=tuple(sorted(used_lanes_set)),
        join_masks=tuple(join_masks),
        slab_safety_verified=bool(is_safe),
    )


class UnsupportedSm120OpError(RuntimeError):
    """Raised at compile time when SM120 fail-closed lowering rejects a candidate op."""


class LoweringTarget(str, Enum):
    """Roofline/shape-driven lowering target selected per MeshIRGraph node."""

    SM120_LITERAL_SASS = "sm120_literal_sass"
    SM120_CERTIFIED_TC_CUDA = "sm120_certified_tc_cuda"
    REJECTED = "rejected"


_SM120_LOWERABLE_CANDIDATE_KINDS: frozenset[int] = frozenset({
    SM120_OP_FUSED_ADD_RMS_NORM,
    SM120_OP_SKINNY_GEMV_BF16,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_DRAFT_GATHER_GQA_BWD,
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
    MG_OP_LM_HEAD_TOPK_CE_BWD,
    MG_OP_OPT_ADAMW,
    MG_OP_OPT_MUON_NS,
})


@dataclass(frozen=True)
class SasserCompileConfig:
    """Explicit, immutable compile configuration (zero os.environ side channels)."""

    enable_fused_add_rmsnorm: bool = True
    enable_skinny_gemv: bool = True
    enable_recurrent_carry: bool = True
    enable_auto_residual_carry: bool = False
    enable_wcodec_blk64: bool = True
    enable_sm120_draft_kernels: bool = True
    max_skinny_gemv_m: int = 4
    min_skinny_gemv_k: int = 64
    max_skinny_gemv_n: int = 16384
    allow_symbolic_batch: bool = True
    require_sm120_device: bool = False
    preload_kernels: bool = False
    strict_fail_closed: bool = True
    node_arch: Any = RTX_5090_NODE
    registry: tuple[AS5KernelSpec, ...] = SM120_RTX5090_REGISTRY

    @property
    def fail_closed(self) -> bool:
        return self.strict_fail_closed

    def __post_init__(self) -> None:
        if not self.registry:
            raise ValueError("SasserCompileConfig.registry must be non-empty")
        if not any(s.codec == StorageCodec.BF16 for s in self.registry):
            raise ValueError("SasserCompileConfig.registry must include a StorageCodec.BF16 entry")


@dataclass
class ArenaSlotPlan:
    """Static partial-order interference arena coloring result for transient IRValues."""

    value_to_slot: dict[str, int] = field(default_factory=dict)
    slot_sizes: list[int] = field(default_factory=list)
    raw_transient_bytes: int = 0
    aliased_arena_bytes: int = 0
    escaped_values: tuple[str, ...] = ()
    workspace_plan: ScopedWorkspacePlan | None = None
    page_table_plan: UnifiedPageTablePlan | None = None


@dataclass
class SasserLoweringReport:
    """Structured telemetry returned by SM120 FX lowering."""

    fx_nodes_before: int
    fx_nodes_after: int
    ir_nodes: int
    matched_add_rmsnorm: int = 0
    matched_skinny_gemv: int = 0
    pass_log: tuple[str, ...] = ()
    arena_plan: ArenaSlotPlan = field(default_factory=ArenaSlotPlan)
    workspace_scope_id: str | None = None
    certificates: tuple[LoweringCertificate, ...] = ()
    matched_recurrent_carry: int = 0
    matched_fwht_pack: int = 0
    matched_wcodec_blk64: int = 0
    matched_draft_ops: int = 0
    rejected_ops: int = 0
    rejected_reasons: tuple[str, ...] = ()
    tile_algebra_summary: dict[str, Any] = field(default_factory=dict)
    recurrent_codec_certificate: dict[str, Any] = field(default_factory=dict)
    hoisted_fwht_ops: int = 0

    @property
    def total_matches(self) -> int:
        return (
            self.matched_add_rmsnorm
            + self.matched_skinny_gemv
            + self.matched_recurrent_carry
            + self.matched_fwht_pack
            + self.matched_wcodec_blk64
            + self.matched_draft_ops
        )


# Exact functional overload whitelists (NEVER match .out / .maybe_inplace / in-place ops!)
_FUNCTIONAL_ADD_TARGETS = frozenset({
    "aten::add.Tensor",
    "aten::add",
    "torch.add",
    "operator.add",
})
_FUNCTIONAL_MUL_TARGETS = frozenset({
    "aten::mul.Tensor",
    "aten::mul",
    "torch.mul",
    "operator.mul",
})
_FUNCTIONAL_RMS_NORM_TARGETS = frozenset({
    "vllm_ir::rms_norm.default",
    "vllm_ir::rms_norm",
    "mesh::rms_norm.default",
    "mesh::rms_norm",
})
_FUNCTIONAL_LINEAR_TARGETS = frozenset({
    "aten::linear.default",
    "aten::linear",
    "torch._C._nn.linear",
    "linear",
})
_FUNCTIONAL_MM_TARGETS = frozenset({
    "aten::mm.default",
    "aten::mm",
    "aten::matmul.default",
    "aten::matmul",
})
_DRAFT_GATHER_GQA_FWD_TARGETS = frozenset({
    "mesh::draft_gather_gqa_fwd.default",
    "mesh::draft_gather_gqa_fwd",
    "vllm_sasser::draft_gather_gqa_fwd.default",
    "vllm_sasser::draft_gather_gqa_fwd",
})
_DRAFT_GATHER_GQA_BWD_TARGETS = frozenset({
    "mesh::draft_gather_gqa_bwd.default",
    "mesh::draft_gather_gqa_bwd",
    "vllm_sasser::draft_gather_gqa_bwd.default",
    "vllm_sasser::draft_gather_gqa_bwd",
})
_DRAFT_GATHER_GQA_BWD_CTX_TARGETS = frozenset({
    "mesh::draft_gather_gqa_bwd_ctx.default",
    "mesh::draft_gather_gqa_bwd_ctx",
    "vllm_sasser::draft_gather_gqa_bwd_ctx.default",
    "vllm_sasser::draft_gather_gqa_bwd_ctx",
})
_LM_HEAD_TOPK_CE_BWD_TARGETS = frozenset({
    "mesh::lm_head_topk_ce_bwd.default",
    "mesh::lm_head_topk_ce_bwd",
    "vllm_sasser::lm_head_topk_ce_bwd.default",
    "vllm_sasser::lm_head_topk_ce_bwd",
})
_OPT_ADAMW_TARGETS = frozenset({
    "mesh::opt_adamw_step.default",
    "mesh::opt_adamw_step",
    "vllm_sasser::opt_adamw_step.default",
    "vllm_sasser::opt_adamw_step",
})
_OPT_MUON_NS_TARGETS = frozenset({
    "mesh::opt_muon_ns_step.default",
    "mesh::opt_muon_ns_step",
    "vllm_sasser::opt_muon_ns_step.default",
    "vllm_sasser::opt_muon_ns_step",
})


def _torch_to_mg_dtype(dt: torch.dtype | None) -> int:
    if dt == torch.bfloat16:
        return MG_DTYPE_BF16
    if dt == torch.float16:  # mesh-dtype-allow: metadata classifier for fail-closed rejection
        return MG_DTYPE_F16
    if dt == torch.float32:
        return MG_DTYPE_F32
    if dt in (torch.int32, torch.int64):
        return MG_DTYPE_I32
    return MG_DTYPE_U32


def _target_name(target: Any) -> str:
    if target is operator.add:
        return "operator.add"
    if target is operator.mul:
        return "operator.mul"
    if target is torch.add:
        return "torch.add"
    if target is torch.mul:
        return "torch.mul"
    if target is torch.nn.functional.linear:
        return "aten::linear.default"
    if isinstance(target, str):
        return target
    if hasattr(target, "name"):
        try:
            return str(target.name())
        except TypeError:
            pass
    if hasattr(target, "_qualified_op_name"):
        return str(target._qualified_op_name)
    return getattr(target, "__qualname__", str(target))


def _is_exact_target(node: fx.Node, allowed: frozenset[str]) -> bool:
    return node.op == "call_function" and _target_name(node.target) in allowed


def _is_potentially_mutating(node: fx.Node) -> bool:
    """Conservatively detect FX ops that mutate inputs or alias storage."""
    if node.op == "call_method":
        return str(node.target).endswith("_")
    if node.op != "call_function":
        return False
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        return bool(schema.is_mutable)
    tn = _target_name(node.target)
    base = tn.split(".")[0]
    return base.endswith("_") or ".out" in tn or "inplace" in tn


def _node_meta_info(
    node: fx.Node,
) -> tuple[tuple[int, ...] | None, torch.dtype | None, torch.device | None]:
    """Extract concrete integer shape, dtype, and device safely without specializing SymInts."""
    dims_sym, dt, dev, _ = _node_meta_info_sym(node)
    if dims_sym is None or any(d is None for d in dims_sym):
        return None, dt, dev
    return tuple(int(d) for d in dims_sym if d is not None), dt, dev


def _node_meta_info_sym(
    node: fx.Node,
) -> tuple[
    tuple[int | None, ...] | None,
    torch.dtype | None,
    torch.device | None,
    tuple[Any, ...] | None,
]:
    """Extract shape preserving concrete ints while marking SymInts as None."""
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        raw = tuple(val.shape)
        dims = tuple(
            int(s) if (isinstance(s, int) and not isinstance(s, bool)) else None
            for s in raw
        )
        return dims, val.dtype, val.device, raw
    tm = node.meta.get("tensor_meta")
    if tm is not None and hasattr(tm, "shape"):
        raw = tuple(tm.shape)
        dims = tuple(
            int(s) if (isinstance(s, int) and not isinstance(s, bool)) else None
            for s in raw
        )
        return dims, getattr(tm, "dtype", None), getattr(tm, "device", None), raw
    return None, None, None, None


def _leading_m_from_dims(dims: tuple[int | None, ...]) -> int:
    """Return concrete leading rows M, or -1 if any leading dim is symbolic."""
    if len(dims) <= 1:
        return 1
    lead = dims[:-1]
    if any(d is None for d in lead):
        return -1
    return math.prod(int(d) for d in lead if d is not None)


def _shapes_structurally_equal(
    raw_a: tuple[Any, ...] | None, raw_b: tuple[Any, ...] | None
) -> bool:
    if raw_a is None or raw_b is None or len(raw_a) != len(raw_b):
        return False
    for a, b in zip(raw_a, raw_b):
        if a is b:
            continue
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                return False
        elif str(a) != str(b):
            return False
    return True


def _shape_nbytes(shape: tuple[int, ...] | None, dt: torch.dtype | None) -> int:
    if not shape or any(s < 0 for s in shape):
        return 0
    itemsize = dt.itemsize if dt is not None else 2
    return math.prod(shape) * itemsize


def _extract_2d_transpose_source(node: fx.Node) -> fx.Node | None:
    """Return underlying 2D matrix W iff ``node`` is an exact 2D transpose of W."""
    if node.op != "call_function":
        return None
    tn = _target_name(node.target)
    if tn in ("aten::t.default", "aten::t") and len(node.args) == 1:
        src = node.args[0]
        if isinstance(src, fx.Node):
            sh, _, _ = _node_meta_info(src)
            if sh is not None and len(sh) == 2:
                return src
        return None
    if tn in ("aten::transpose.int", "aten::transpose") and len(node.args) >= 3:
        src, d0, d1 = node.args[0], node.args[1], node.args[2]
        if (
            isinstance(src, fx.Node)
            and isinstance(d0, int)
            and isinstance(d1, int)
        ):
            sh, _, _ = _node_meta_info(src)
            if sh is not None and len(sh) == 2:
                nd0 = d0 if d0 >= 0 else d0 + 2
                nd1 = d1 if d1 >= 0 else d1 + 2
                if {nd0, nd1} == {0, 1}:
                    return src
    if tn in ("aten::permute.default", "aten::permute") and len(node.args) >= 2:
        src, pdims = node.args[0], node.args[1]
        if isinstance(src, fx.Node) and isinstance(pdims, (list, tuple)) and len(pdims) == 2:
            d_a, d_b = pdims[0], pdims[1]
            if isinstance(d_a, int) and isinstance(d_b, int):
                sh, _, _ = _node_meta_info(src)
                if sh is not None and len(sh) == 2:
                    nd0 = d_a if d_a >= 0 else d_a + 2
                    nd1 = d_b if d_b >= 0 else d_b + 2
                    if (nd0, nd1) == (1, 0):
                        return src
    return None


def _extract_const_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if math.isfinite(f):
            return f
    return None


def _collect_fx_node_inputs(obj: Any, out: list[str]) -> None:
    if isinstance(obj, fx.Node):
        out.append(obj.name)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            _collect_fx_node_inputs(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            _collect_fx_node_inputs(x, out)


# ---- Direct FX Graph -> MeshIRGraph Lifter ----


def _decode_desc_sm120(codec_id: int, depth_idx: int = 0):
    from .codec_algebra import CodecDescriptor

    return CodecDescriptor.from_legacy(int(codec_id), depth_idx=int(depth_idx) & 63)


def lift_fx_to_mesh_ir(graph: fx.Graph) -> tuple[MeshIRGraph, dict[str, fx.Node]]:
    """Lift a PyTorch FX Graph directly into ``MeshIRGraph`` without PyTorch Inductor."""
    values: dict[str, IRValue] = {}
    nodes: list[IRNode] = []
    fx_map: dict[str, fx.Node] = {}

    for fx_node in graph.nodes:
        fx_map[fx_node.name] = fx_node
        shape, dt, dev = _node_meta_info(fx_node)
        mg_dt = _torch_to_mg_dtype(dt)
        nbytes = _shape_nbytes(shape, dt)
        cur_region = 0
        cur_branch = int(fx_node.meta.get("branch_id", 0))

        if fx_node.op in ("placeholder", "get_attr"):
            is_weight = fx_node.op == "get_attr" or "weight" in fx_node.name
            values[fx_node.name] = IRValue(
                name=fx_node.name,
                shape=shape or (),
                mg_dtype=mg_dt,
                nbytes=nbytes,
                buf_kind=MG_BUF_WEIGHT if is_weight else MG_BUF_ARENA,
                is_persistent=True,
                domain=DataDomain.WEIGHT if is_weight else DataDomain.RESIDUAL_ACT,
                storage_codec=StorageCodec.BF16,
            )
            continue

        if fx_node.op == "output":
            # Record graph outputs as persistent escapes for accurate arena liveness!
            esc: list[str] = []
            _collect_fx_node_inputs(fx_node.args, esc)
            for nm in esc:
                if nm in values:
                    values[nm].is_persistent = True
            nodes.append(
                IRNode(
                    kind=SM120_OP_OPAQUE_USE,
                    mg_dtype=MG_DTYPE_U32,
                    inputs=list(esc),
                    outputs=[],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "is_graph_output": True},
                )
            )
            continue

        values[fx_node.name] = IRValue(
            name=fx_node.name,
            shape=shape or (),
            mg_dtype=mg_dt,
            nbytes=nbytes,
            buf_kind=MG_BUF_TRANSIENT,
            is_persistent=False,
            domain=DataDomain.RESIDUAL_ACT,
            storage_codec=StorageCodec.BF16,
        )

        if fx_node.op != "call_function":
            raw_inps: list[str] = []
            _collect_fx_node_inputs(fx_node.args, raw_inps)
            _collect_fx_node_inputs(fx_node.kwargs, raw_inps)
            nodes.append(
                IRNode(
                    kind=SM120_OP_OPAQUE_USE,
                    mg_dtype=mg_dt,
                    inputs=list(raw_inps),
                    outputs=[fx_node.name],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name},
                )
            )
            continue

        matched = False

        # 1. Exact functional elementwise add (alpha == 1, structurally equal shapes, same device)
        if _is_exact_target(fx_node, _FUNCTIONAL_ADD_TARGETS):
            alpha = fx_node.kwargs.get("alpha", 1)
            if (
                alpha == 1
                and len(fx_node.args) == 2
                and isinstance(fx_node.args[0], fx.Node)
                and isinstance(fx_node.args[1], fx.Node)
            ):
                a0, a1 = fx_node.args[0], fx_node.args[1]
                s0, dt0, dev0, r0 = _node_meta_info_sym(a0)
                s1, dt1, dev1, r1 = _node_meta_info_sym(a1)
                if (
                    s0 is not None
                    and _shapes_structurally_equal(r0, r1)
                    and dt0 == dt1
                    and dev0 == dev1
                ):
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ELEMENTWISE,
                            mg_dtype=_torch_to_mg_dtype(dt0),
                            inputs=[a0.name, a1.name],
                            outputs=[fx_node.name],
                            u=[math.prod(shape) if shape else 0, MG_EW_ADD, 0, 0, 0, 0, 0, 0],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={
                                "fx_node": fx_node.name,
                                "torch_dtype": dt0,
                                "device": dev0,
                                "shape": s0,
                            },
                        )
                    )
                    matched = True

        # 1b. Exact functional elementwise mul / scalar mul (layer_scalar / scaling)
        elif _is_exact_target(fx_node, _FUNCTIONAL_MUL_TARGETS):
            if len(fx_node.args) == 2 and not fx_node.kwargs:
                raw0, raw1 = fx_node.args[0], fx_node.args[1]
                const1 = _extract_const_float(raw1)
                const0 = _extract_const_float(raw0)
                if isinstance(raw0, fx.Node) and isinstance(raw1, fx.Node):
                    s0, dt0, dev0, r0 = _node_meta_info_sym(raw0)
                    s1, dt1, dev1, r1 = _node_meta_info_sym(raw1)
                    if s0 is not None and s1 is not None and dev0 == dev1:
                        same_shape = _shapes_structurally_equal(r0, r1) and dt0 == dt1
                        s1_scalar = all(d == 1 for d in s1) and dt1 in (
                            torch.bfloat16,
                            torch.float32,
                        )
                        s0_scalar = all(d == 1 for d in s0) and dt0 in (
                            torch.bfloat16,
                            torch.float32,
                        )
                        if same_shape or s1_scalar or s0_scalar:
                            x_nd, sc_nd = (raw1, raw0) if (s0_scalar and not s1_scalar) else (raw0, raw1)
                            out_dt = dt or (dt1 if (s0_scalar and not s1_scalar) else dt0)
                            nodes.append(
                                IRNode(
                                    kind=MG_OP_ELEMENTWISE,
                                    mg_dtype=_torch_to_mg_dtype(out_dt),
                                    inputs=[x_nd.name, sc_nd.name],
                                    outputs=[fx_node.name],
                                    u=[math.prod(shape) if shape else 0, MG_EW_MUL, 0, 0, 0, 0, 0, 0],
                                    region_id=cur_region,
                                    branch_id=cur_branch,
                                    attrs={
                                        "fx_node": fx_node.name,
                                        "torch_dtype": out_dt,
                                        "device": dev0,
                                        "shape": shape or s0,
                                        "is_scalar_broadcast": bool(
                                            (s1_scalar or s0_scalar) and not same_shape
                                        ),
                                    },
                                )
                            )
                            matched = True
                elif isinstance(raw0, fx.Node) and const1 is not None:
                    s0, dt0, dev0, _ = _node_meta_info_sym(raw0)
                    if s0 is not None:
                        nodes.append(
                            IRNode(
                                kind=MG_OP_ELEMENTWISE,
                                mg_dtype=_torch_to_mg_dtype(dt or dt0),
                                inputs=[raw0.name],
                                outputs=[fx_node.name],
                                u=[0, MG_EW_SCALE, 0, 0, 0, 0, 0, 0],
                                f=[const1, 0.0, 0.0, 0.0],
                                region_id=cur_region,
                                branch_id=cur_branch,
                                attrs={
                                    "fx_node": fx_node.name,
                                    "torch_dtype": dt or dt0,
                                    "device": dev0,
                                    "shape": s0,
                                },
                            )
                        )
                        matched = True
                elif isinstance(raw1, fx.Node) and const0 is not None:
                    s1, dt1, dev1, _ = _node_meta_info_sym(raw1)
                    if s1 is not None:
                        nodes.append(
                            IRNode(
                                kind=MG_OP_ELEMENTWISE,
                                mg_dtype=_torch_to_mg_dtype(dt or dt1),
                                inputs=[raw1.name],
                                outputs=[fx_node.name],
                                u=[0, MG_EW_SCALE, 0, 0, 0, 0, 0, 0],
                                f=[const0, 0.0, 0.0, 0.0],
                                region_id=cur_region,
                                branch_id=cur_branch,
                                attrs={
                                    "fx_node": fx_node.name,
                                    "torch_dtype": dt or dt1,
                                    "device": dev1,
                                    "shape": s1,
                                },
                            )
                        )
                        matched = True

        # 2. Exact functional RMSNorm (variance_size is None, constant eps, concrete 1D weight)
        elif _is_exact_target(fx_node, _FUNCTIONAL_RMS_NORM_TARGETS):
            var_sz = fx_node.kwargs.get("variance_size")
            if len(fx_node.args) >= 4:
                var_sz = fx_node.args[3]
            if var_sz is None and len(fx_node.args) >= 2:
                x_arg = fx_node.args[0]
                w_arg = fx_node.args[1]
                eps_raw = (
                    fx_node.args[2]
                    if len(fx_node.args) >= 3
                    else fx_node.kwargs.get("epsilon", fx_node.kwargs.get("eps", 1e-6))
                )
                eps = _extract_const_float(eps_raw)
                if (
                    eps is not None
                    and isinstance(x_arg, fx.Node)
                    and isinstance(w_arg, fx.Node)
                ):
                    x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                    w_sh, w_dt, w_dev = _node_meta_info(w_arg)
                    if (
                        x_sh is not None
                        and w_sh is not None
                        and len(x_sh) >= 1
                        and x_sh[-1] is not None
                        and len(w_sh) == 1
                        and w_sh[0] == x_sh[-1]
                        and x_dt == w_dt
                        and x_dev == w_dev
                    ):
                        h = int(x_sh[-1])
                        m = _leading_m_from_dims(x_sh)
                        nodes.append(
                            IRNode(
                                kind=MG_OP_RMS_NORM,
                                mg_dtype=_torch_to_mg_dtype(x_dt),
                                inputs=[x_arg.name, None, w_arg.name],
                                outputs=[fx_node.name],
                                u=[m, h, 0, 0, 0, 0, 0, 0],
                                f=[eps, 0.0, 0.0, 0.0],
                                region_id=cur_region,
                                branch_id=cur_branch,
                                attrs={
                                    "fx_node": fx_node.name,
                                    "torch_dtype": x_dt,
                                    "device": x_dev,
                                    "shape": x_sh,
                                },
                            )
                        )
                        matched = True

        # 4. Exact bias-free functional linear or mm/matmul(x, transpose_2d(w))
        elif _is_exact_target(fx_node, _FUNCTIONAL_LINEAR_TARGETS | _FUNCTIONAL_MM_TARGETS):
            x_arg = fx_node.args[0] if len(fx_node.args) >= 1 else None
            w_raw = fx_node.args[1] if len(fx_node.args) >= 2 else None
            bias_pos = fx_node.args[2] if len(fx_node.args) >= 3 else None
            bias_kw = fx_node.kwargs.get("bias")
            has_bias = (bias_pos is not None) or (bias_kw is not None)
            w_arg_lin: fx.Node | None = None
            via_mm_t = False
            if not has_bias and isinstance(x_arg, fx.Node) and isinstance(w_raw, fx.Node):
                if _is_exact_target(fx_node, _FUNCTIONAL_LINEAR_TARGETS):
                    w_arg_lin = w_raw
                else:
                    w_arg_lin = _extract_2d_transpose_source(w_raw)
                    via_mm_t = w_arg_lin is not None
            if w_arg_lin is not None and isinstance(x_arg, fx.Node):
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                w_sh, w_dt, w_dev = _node_meta_info(w_arg_lin)
                if (
                    x_sh is not None
                    and w_sh is not None
                    and len(x_sh) >= 1
                    and x_sh[-1] is not None
                    and len(w_sh) == 2
                    and x_sh[-1] == w_sh[1]
                    and x_dt == w_dt
                    and x_dev == w_dev
                ):
                    m = _leading_m_from_dims(x_sh)
                    n_out, k_in = w_sh[0], w_sh[1]
                    nodes.append(
                        IRNode(
                            kind=MG_OP_LINEAR,
                            mg_dtype=_torch_to_mg_dtype(x_dt),
                            inputs=[x_arg.name, w_arg_lin.name],
                            outputs=[fx_node.name],
                            u=[
                                m,
                                n_out,
                                k_in,
                                int(StorageCodec.BF16),
                                int(ExecCodomain.AUTO),
                                0,
                                0,
                                0,
                            ],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={
                                "fx_node": fx_node.name,
                                "torch_dtype": x_dt,
                                "weight_dtype": w_dt,
                                "device": x_dev,
                                "via_mm_t": via_mm_t,
                            },
                        )
                    )
                    matched = True

        # 7. Uniform decay-aware ΣΔ recurrent carry step (minGRU, ResNet, SSM)
        elif _target_name(fx_node.target) in (
            "mesh::recurrent_carry_step.default",
            "mesh::recurrent_carry_step",
        ):
            hb_arg = fx_node.args[0]
            hcq_arg = fx_node.args[1] if len(fx_node.args) > 1 else None
            hcs_arg = fx_node.args[2] if len(fx_node.args) > 2 else None
            u_arg = fx_node.args[3]
            dec_arg = fx_node.args[4] if len(fx_node.args) > 4 else fx_node.kwargs.get("decay")
            omd = bool(fx_node.args[5]) if len(fx_node.args) > 5 else bool(fx_node.kwargs.get("one_minus_decay", False))
            if isinstance(hb_arg, fx.Node) and isinstance(u_arg, fx.Node):
                hb_sh, _, hb_dev, _ = _node_meta_info_sym(hb_arg)
                d_dim = int(hb_sh[-1]) if (hb_sh and hb_sh[-1] is not None) else 0
                m_dim = _leading_m_from_dims(hb_sh) if hb_sh else 1
                nodes.append(
                    IRNode(
                        kind=MG_OP_RECURRENT_CARRY_STEP,
                        mg_dtype=MG_DTYPE_BF16,
                        inputs=[
                            hb_arg.name,
                            hcq_arg.name if isinstance(hcq_arg, fx.Node) else None,
                            hcs_arg.name if isinstance(hcs_arg, fx.Node) else None,
                            u_arg.name,
                            dec_arg.name if isinstance(dec_arg, fx.Node) else None,
                        ],
                        outputs=[fx_node.name],
                        u=[m_dim, d_dim, 4 if omd else 0, 0, 0, 0, 0, 0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={"fx_node": fx_node.name, "device": hb_dev, "one_minus_decay": omd},
                    )
                )
                matched = True

        # 8. Composable static ResidualCode(Base ⊕ LowRank(r)) linear
        elif _target_name(fx_node.target) in (
            "mesh::residual_codec_linear.default",
            "mesh::residual_codec_linear",
        ):
            x_arg, wp_arg, ws_arg, wm_arg, ur_arg, vr_arg = fx_node.args[:6]
            codec_id = int(fx_node.args[6])
            n_out = int(fx_node.args[7])
            k_in = int(fx_node.args[8])
            softcap = float(fx_node.args[9]) if len(fx_node.args) > 9 else 0.0
            depth_idx = int(fx_node.args[10]) if len(fx_node.args) > 10 else int(fx_node.kwargs.get("depth_idx", 0))
            if isinstance(x_arg, fx.Node) and isinstance(wp_arg, fx.Node) and isinstance(vr_arg, fx.Node):
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                vr_sh, _, _ = _node_meta_info(vr_arg)
                m_dim = _leading_m_from_dims(x_sh) if x_sh else 1
                rank_r = int(vr_sh[0]) if (vr_sh and len(vr_sh) >= 1) else 0
                nodes.append(
                    IRNode(
                        kind=MG_OP_WCODEC_LINEAR,
                        mg_dtype=_torch_to_mg_dtype(x_dt),
                        inputs=[
                            x_arg.name,
                            wp_arg.name,
                            ws_arg.name if isinstance(ws_arg, fx.Node) else None,
                            wm_arg.name if isinstance(wm_arg, fx.Node) else None,
                            None,
                            None,
                            ur_arg.name if isinstance(ur_arg, fx.Node) else None,
                            vr_arg.name,
                        ],
                        outputs=[fx_node.name],
                        u=[m_dim, n_out, k_in, codec_id, int(ExecCodomain.AUTO), 0, 0, 0],
                        f=[softcap, 0.0, 0.0, 0.0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={
                            "fx_node": fx_node.name,
                            "codec_desc": _decode_desc_sm120(codec_id, depth_idx),
                            "codec": _decode_desc_sm120(codec_id, depth_idx).to_legacy_storage_codec() or StorageCodec.LUT4_16,
                            "residual_rank": rank_r,
                            "antithetic_depth_idx": depth_idx & 63,
                            "device": x_dev,
                        },
                    )
                )
                matched = True

        # 9. Generic mesh::wcodec_linear
        elif _target_name(fx_node.target) in ("mesh::wcodec_linear.default", "mesh::wcodec_linear"):
            x_arg, wp_arg, ws_arg, wm_arg = fx_node.args[:4]
            codec_id = int(fx_node.args[4])
            exec_cd = int(fx_node.args[5])
            n_out = int(fx_node.args[6])
            k_in = int(fx_node.args[7])
            acc_arg = fx_node.args[8] if len(fx_node.args) > 8 else None
            softcap = float(fx_node.args[9]) if len(fx_node.args) > 9 else 0.0
            depth_idx = int(fx_node.args[10]) if len(fx_node.args) > 10 else int(fx_node.kwargs.get("depth_idx", 0))
            if isinstance(x_arg, fx.Node) and isinstance(wp_arg, fx.Node):
                x_sh, x_dt, x_dev, _ = _node_meta_info_sym(x_arg)
                m_dim = _leading_m_from_dims(x_sh) if x_sh else 1
                nodes.append(
                    IRNode(
                        kind=MG_OP_WCODEC_LINEAR,
                        mg_dtype=_torch_to_mg_dtype(x_dt),
                        inputs=[
                            x_arg.name,
                            wp_arg.name,
                            ws_arg.name if isinstance(ws_arg, fx.Node) else None,
                            wm_arg.name if isinstance(wm_arg, fx.Node) else None,
                            acc_arg.name if isinstance(acc_arg, fx.Node) else None,
                        ],
                        outputs=[fx_node.name],
                        u=[m_dim, n_out, k_in, codec_id, exec_cd, 1 if isinstance(acc_arg, fx.Node) else 0, 0, 0],
                        f=[softcap, 0.0, 0.0, 0.0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={
                            "fx_node": fx_node.name,
                            "codec_desc": _decode_desc_sm120(codec_id, depth_idx),
                            "codec": _decode_desc_sm120(codec_id, depth_idx).to_legacy_storage_codec() or StorageCodec.LUT4_16,
                            "antithetic_depth_idx": depth_idx & 63,
                            "device": x_dev,
                        },
                    )
                )
                matched = True

        # 11. Generic elementwise sigmoid / sub / rsub (minGRU / gating probes)
        elif _target_name(fx_node.target) in (
            "aten::sigmoid.default",
            "aten::sigmoid",
            "aten::sub.Tensor",
            "aten::sub.Scalar",
            "aten::rsub.Scalar",
        ):
            tname = _target_name(fx_node.target)
            a_arg = fx_node.args[0]
            if tname.startswith("aten::sigmoid") and isinstance(a_arg, fx.Node):
                nodes.append(
                    IRNode(
                        kind=MG_OP_ELEMENTWISE,
                        mg_dtype=mg_dt,
                        inputs=[a_arg.name, None],
                        outputs=[fx_node.name],
                        u=[math.prod(shape) if shape else 0, MG_EW_SIGMOID, 0, 0, 0, 0, 0, 0],
                        region_id=cur_region,
                        branch_id=cur_branch,
                        attrs={"fx_node": fx_node.name},
                    )
                )
                matched = True
            elif len(fx_node.args) >= 2 and isinstance(a_arg, fx.Node):
                b_arg = fx_node.args[1]
                is_rsub = tname.startswith("aten::rsub")
                if isinstance(b_arg, fx.Node):
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ELEMENTWISE,
                            mg_dtype=mg_dt,
                            inputs=[b_arg.name if is_rsub else a_arg.name, a_arg.name if is_rsub else b_arg.name],
                            outputs=[fx_node.name],
                            u=[math.prod(shape) if shape else 0, MG_EW_SUB, 0, 0, 0, 0, 0, 0],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={"fx_node": fx_node.name},
                        )
                    )
                    matched = True
                elif isinstance(b_arg, (int, float)):
                    sub_op = MG_EW_RSUB_CONST if is_rsub else MG_EW_ADD_CONST
                    cval = float(b_arg) if is_rsub else -float(b_arg)
                    nodes.append(
                        IRNode(
                            kind=MG_OP_ELEMENTWISE,
                            mg_dtype=mg_dt,
                            inputs=[a_arg.name, None],
                            outputs=[fx_node.name],
                            u=[math.prod(shape) if shape else 0, sub_op, 0, 0, 0, 0, 0, 0],
                            f=[cval, 0.0, 0.0, 0.0],
                            region_id=cur_region,
                            branch_id=cur_branch,
                            attrs={"fx_node": fx_node.name},
                        )
                    )
                    matched = True

        # 13. Factorized SM120 draft ops (MG_OP_DRAFT_GATHER_GQA_FWD/BWD/BWD_CTX, MG_OP_LM_HEAD_TOPK_CE_BWD)
        elif _is_exact_target(fx_node, _DRAFT_GATHER_GQA_FWD_TARGETS):
            from .sm120_backend import (
                estimate_draft_gqa_fwd_scratch_bytes,
                parse_draft_mask_mode,
            )

            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            q_node = fx_node.args[0] if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node) else None
            kd_node = fx_node.args[3] if len(fx_node.args) > 3 and isinstance(fx_node.args[3], fx.Node) else None
            ci_node = fx_node.args[5] if len(fx_node.args) > 5 and isinstance(fx_node.args[5], fx.Node) else None
            q_sh, q_dt, q_dev = _node_meta_info(q_node) if q_node is not None else (None, None, None)
            kd_sh, _, _ = _node_meta_info(kd_node) if kd_node is not None else (None, None, None)
            ci_sh, _, _ = _node_meta_info(ci_node) if ci_node is not None else (None, None, None)
            nb_i = int(ci_sh[0]) if ci_sh and len(ci_sh) >= 2 else 1
            k_ctx_i = int(ci_sh[1]) if ci_sh and len(ci_sh) >= 2 else 0
            h_q_i = int(q_sh[1]) if q_sh and len(q_sh) >= 3 else 0
            d_i = int(q_sh[2]) if q_sh and len(q_sh) >= 3 else 0
            h_kv_i = int(kd_sh[1]) if kd_sh and len(kd_sh) >= 3 else h_q_i
            scale_f = float(fx_node.args[8]) if len(fx_node.args) > 8 and isinstance(fx_node.args[8], (int, float)) else float(fx_node.kwargs.get("scale", (d_i**-0.5) if d_i > 0 else 1.0))
            blk_arg = fx_node.args[9] if len(fx_node.args) > 9 else fx_node.kwargs.get("block_size", None)
            blk_i = int(blk_arg) if isinstance(blk_arg, int) and blk_arg > 0 else ((int(q_sh[0]) // nb_i) if (q_sh and len(q_sh) >= 3 and nb_i > 0) else 1)
            g_i = (h_q_i // h_kv_i) if (h_q_i > 0 and h_kv_i > 0) else 1
            raw_mm = fx_node.args[10] if len(fx_node.args) > 10 else fx_node.kwargs.get("mask_mode", 0)
            mm_i = parse_draft_mask_mode(raw_mm)
            sb_i = int(fx_node.args[11]) if len(fx_node.args) > 11 and isinstance(fx_node.args[11], int) else int(fx_node.kwargs.get("sub_block_size", 1))
            scratch_b = (
                estimate_draft_gqa_fwd_scratch_bytes(nb_i, h_kv_i, g_i, blk_i, k_ctx_i, d_i)
                if d_i > 0 and h_kv_i > 0
                else 256
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_DRAFT_GATHER_GQA_FWD,
                    mg_dtype=_torch_to_mg_dtype(q_dt) if q_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[nb_i, blk_i, h_q_i, h_kv_i, d_i, k_ctx_i, mm_i, sb_i],
                    f=[scale_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": q_dev or dev,
                        "scratch_bytes": scratch_b,
                        "mask_mode": mm_i,
                        "sub_block_size": sb_i,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _DRAFT_GATHER_GQA_BWD_TARGETS):
            from .sm120_backend import (
                estimate_draft_gqa_bwd_scratch_bytes,
                parse_draft_mask_mode,
            )

            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            # Canonical schema: (d_out, q, out, lse, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size)
            q_node = fx_node.args[1] if len(fx_node.args) > 1 and isinstance(fx_node.args[1], fx.Node) else None
            kd_node = fx_node.args[6] if len(fx_node.args) > 6 and isinstance(fx_node.args[6], fx.Node) else None
            ci_node = fx_node.args[8] if len(fx_node.args) > 8 and isinstance(fx_node.args[8], fx.Node) else None
            q_sh, q_dt, q_dev = _node_meta_info(q_node) if q_node is not None else (None, None, None)
            kd_sh, _, _ = _node_meta_info(kd_node) if kd_node is not None else (None, None, None)
            ci_sh, _, _ = _node_meta_info(ci_node) if ci_node is not None else (None, None, None)
            nb_i = int(ci_sh[0]) if ci_sh and len(ci_sh) >= 2 else 1
            k_ctx_i = int(ci_sh[1]) if ci_sh and len(ci_sh) >= 2 else 0
            h_q_i = int(q_sh[1]) if q_sh and len(q_sh) >= 3 else 0
            d_i = int(q_sh[2]) if q_sh and len(q_sh) >= 3 else 0
            h_kv_i = int(kd_sh[1]) if kd_sh and len(kd_sh) >= 3 else h_q_i
            scale_f = float(fx_node.args[11]) if len(fx_node.args) > 11 and isinstance(fx_node.args[11], (int, float)) else float(fx_node.kwargs.get("scale", (d_i**-0.5) if d_i > 0 else 1.0))
            blk_arg = fx_node.args[12] if len(fx_node.args) > 12 else fx_node.kwargs.get("block_size", None)
            blk_i = int(blk_arg) if isinstance(blk_arg, int) and blk_arg > 0 else ((int(q_sh[0]) // nb_i) if (q_sh and len(q_sh) >= 3 and nb_i > 0) else 1)
            g_i = (h_q_i // h_kv_i) if (h_q_i > 0 and h_kv_i > 0) else 1
            raw_mm = fx_node.args[13] if len(fx_node.args) > 13 else fx_node.kwargs.get("mask_mode", 0)
            mm_i = parse_draft_mask_mode(raw_mm)
            sb_i = int(fx_node.args[14]) if len(fx_node.args) > 14 and isinstance(fx_node.args[14], int) else int(fx_node.kwargs.get("sub_block_size", 1))
            scratch_b = (
                estimate_draft_gqa_bwd_scratch_bytes(nb_i, h_kv_i, g_i, blk_i, k_ctx_i, d_i)
                if d_i > 0 and h_kv_i > 0
                else 256
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_DRAFT_GATHER_GQA_BWD,
                    mg_dtype=_torch_to_mg_dtype(q_dt) if q_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[nb_i, blk_i, h_q_i, h_kv_i, d_i, k_ctx_i, mm_i, sb_i],
                    f=[scale_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": q_dev or dev,
                        "scratch_bytes": scratch_b,
                        "mask_mode": mm_i,
                        "sub_block_size": sb_i,
                        "need_ctx_grad": False,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _DRAFT_GATHER_GQA_BWD_CTX_TARGETS):
            from .sm120_backend import (
                estimate_draft_gqa_bwd_scratch_bytes,
                parse_draft_mask_mode,
            )

            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            # Canonical schema: (d_out, q, out, lse, ctx_k, ctx_v, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size)
            q_node = fx_node.args[1] if len(fx_node.args) > 1 and isinstance(fx_node.args[1], fx.Node) else None
            ck_node = fx_node.args[4] if len(fx_node.args) > 4 and isinstance(fx_node.args[4], fx.Node) else None
            ci_node = fx_node.args[6] if len(fx_node.args) > 6 and isinstance(fx_node.args[6], fx.Node) else None
            q_sh, q_dt, q_dev = _node_meta_info(q_node) if q_node is not None else (None, None, None)
            ck_sh, _, _ = _node_meta_info(ck_node) if ck_node is not None else (None, None, None)
            ci_sh, _, _ = _node_meta_info(ci_node) if ci_node is not None else (None, None, None)
            nb_i = int(ci_sh[0]) if ci_sh and len(ci_sh) >= 2 else 1
            k_ctx_i = int(ci_sh[1]) if ci_sh and len(ci_sh) >= 2 else 0
            h_q_i = int(q_sh[1]) if q_sh and len(q_sh) >= 3 else 0
            d_i = int(q_sh[2]) if q_sh and len(q_sh) >= 3 else 0
            h_kv_i = int(ck_sh[1]) if ck_sh and len(ck_sh) >= 3 else h_q_i
            scale_f = float(fx_node.args[9]) if len(fx_node.args) > 9 and isinstance(fx_node.args[9], (int, float)) else float(fx_node.kwargs.get("scale", (d_i**-0.5) if d_i > 0 else 1.0))
            blk_arg = fx_node.args[10] if len(fx_node.args) > 10 else fx_node.kwargs.get("block_size", None)
            blk_i = int(blk_arg) if isinstance(blk_arg, int) and blk_arg > 0 else ((int(q_sh[0]) // nb_i) if (q_sh and len(q_sh) >= 3 and nb_i > 0) else 1)
            g_i = (h_q_i // h_kv_i) if (h_q_i > 0 and h_kv_i > 0) else 1
            raw_mm = fx_node.args[11] if len(fx_node.args) > 11 else fx_node.kwargs.get("mask_mode", 0)
            mm_i = parse_draft_mask_mode(raw_mm)
            sb_i = int(fx_node.args[12]) if len(fx_node.args) > 12 and isinstance(fx_node.args[12], int) else int(fx_node.kwargs.get("sub_block_size", 1))
            scratch_b = (
                estimate_draft_gqa_bwd_scratch_bytes(nb_i, h_kv_i, g_i, blk_i, k_ctx_i, d_i)
                if d_i > 0 and h_kv_i > 0
                else 256
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
                    mg_dtype=_torch_to_mg_dtype(q_dt) if q_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[nb_i, blk_i, h_q_i, h_kv_i, d_i, k_ctx_i, mm_i, sb_i],
                    f=[scale_f, 0.0, 1.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": q_dev or dev,
                        "scratch_bytes": scratch_b,
                        "mask_mode": mm_i,
                        "sub_block_size": sb_i,
                        "need_ctx_grad": True,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _LM_HEAD_TOPK_CE_BWD_TARGETS):
            from .sm120_backend import estimate_lm_head_topk_ce_scratch_bytes

            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            h_node = fx_node.args[0] if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node) else None
            w_node = fx_node.args[1] if len(fx_node.args) > 1 and isinstance(fx_node.args[1], fx.Node) else None
            t_node = fx_node.args[2] if len(fx_node.args) > 2 and isinstance(fx_node.args[2], fx.Node) else None
            h_sh, h_dt, h_dev = _node_meta_info(h_node) if h_node is not None else (None, None, None)
            w_sh, _, _ = _node_meta_info(w_node) if w_node is not None else (None, None, None)
            t_sh, _, _ = _node_meta_info(t_node) if t_node is not None else (None, None, None)
            d_i = int(h_sh[-1]) if h_sh and len(h_sh) >= 1 else 0
            n_i = (math.prod(h_sh[:-1]) if len(h_sh) > 1 else 1) if h_sh else 0
            v_i = int(w_sh[0]) if w_sh and len(w_sh) >= 2 else 0
            k_i = int(t_sh[-1]) if t_sh and len(t_sh) >= 1 else 0
            sc_f = float(fx_node.args[5]) if len(fx_node.args) > 5 and isinstance(fx_node.args[5], (int, float)) else float(fx_node.kwargs.get("softcap", 30.0))
            scratch_b = (
                estimate_lm_head_topk_ce_scratch_bytes(n_i, d_i, v_i)
                if n_i > 0 and d_i > 0 and v_i > 0
                else 256
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_LM_HEAD_TOPK_CE_BWD,
                    mg_dtype=_torch_to_mg_dtype(h_dt) if h_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[n_i, d_i, v_i, k_i, 0, 0, 0, 0],
                    f=[sc_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": h_dev or dev,
                        "scratch_bytes": scratch_b,
                        "softcap": sc_f,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _OPT_ADAMW_TARGETS):
            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            p_node = (
                fx_node.args[0]
                if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node)
                else None
            )
            p_sh, p_dt, p_dev = (
                _node_meta_info(p_node) if p_node is not None else (None, None, None)
            )
            numel_i = int(math.prod(p_sh)) if p_sh else 0
            lr_f = (
                float(fx_node.args[6])
                if len(fx_node.args) > 6 and isinstance(fx_node.args[6], (int, float))
                else float(fx_node.kwargs.get("lr", 1e-4))
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_OPT_ADAMW,
                    mg_dtype=_torch_to_mg_dtype(p_dt) if p_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[numel_i, 0, 0, 0, 0, 0, 0, 0],
                    f=[lr_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": p_dev or dev,
                        "scratch_bytes": 0,
                        "lr": lr_f,
                    },
                )
            )
            matched = True

        elif _is_exact_target(fx_node, _OPT_MUON_NS_TARGETS):
            inps = []
            _collect_fx_node_inputs(fx_node.args, inps)
            _collect_fx_node_inputs(fx_node.kwargs, inps)
            p_node = (
                fx_node.args[0]
                if len(fx_node.args) > 0 and isinstance(fx_node.args[0], fx.Node)
                else None
            )
            p_sh, p_dt, p_dev = (
                _node_meta_info(p_node) if p_node is not None else (None, None, None)
            )
            from .sm120_backend import estimate_muon_ns_scratch_bytes

            rows_i = int(p_sh[0]) if (p_sh and len(p_sh) >= 2) else 0
            cols_i = int(p_sh[1]) if (p_sh and len(p_sh) >= 2) else 0
            sb_est = (
                estimate_muon_ns_scratch_bytes(rows_i, cols_i)
                if (rows_i > 0 and cols_i > 0)
                else 0
            )
            lr_f = (
                float(fx_node.args[4])
                if len(fx_node.args) > 4 and isinstance(fx_node.args[4], (int, float))
                else float(fx_node.kwargs.get("lr", 0.02))
            )
            steps_i = (
                int(fx_node.args[7])
                if len(fx_node.args) > 7 and isinstance(fx_node.args[7], int)
                else int(fx_node.kwargs.get("steps", 3))
            )
            nodes.append(
                IRNode(
                    kind=MG_OP_OPT_MUON_NS,
                    mg_dtype=_torch_to_mg_dtype(p_dt) if p_dt is not None else mg_dt,
                    inputs=list(inps),
                    outputs=[fx_node.name],
                    u=[rows_i, cols_i, steps_i, 0, 0, 0, 0, 0],
                    f=[lr_f, 0.0, 0.0, 0.0],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={
                        "fx_node": fx_node.name,
                        "device": p_dev or dev,
                        "scratch_bytes": sb_est,
                        "lr": lr_f,
                        "steps": steps_i,
                    },
                )
            )
            matched = True

        if not matched:
            opaque_inps: list[str] = []
            _collect_fx_node_inputs(fx_node.args, opaque_inps)
            _collect_fx_node_inputs(fx_node.kwargs, opaque_inps)
            nodes.append(
                IRNode(
                    kind=SM120_OP_OPAQUE_USE,
                    mg_dtype=mg_dt,
                    inputs=list(opaque_inps),
                    outputs=[fx_node.name],
                    region_id=cur_region,
                    branch_id=cur_branch,
                    attrs={"fx_node": fx_node.name, "op_name": _target_name(fx_node.target)},
                )
            )

    ir_graph = MeshIRGraph(nodes=nodes, values=values)
    return ir_graph, fx_map


# ---- Composable SM120 IR Passes ----


_TILE_PROP_ATTR_KEYS: tuple[str, ...] = (
    "tile_factorization",
    "tile_valid_extent",
    "tile_aligned_extent",
    "tile_pad_slice_cancelled",
    "tile_pad_bisim_witness",
    "tile_pad_propagated",
)


def _propagate_tile_attrs(dst: IRNode, *srcs: IRNode | None) -> None:
    """Propagate PassTileAlgebraify annotations onto rewritten SM120 IR nodes."""
    for src in srcs:
        if src is None:
            continue
        for key in _TILE_PROP_ATTR_KEYS:
            if key in src.attrs and key not in dst.attrs:
                dst.attrs[key] = src.attrs[key]


def _is_sm120_tile_aligned(
    dim: int,
    node: IRNode | None = None,
    *,
    allow_zero: bool = False,
) -> bool:
    """Check SM120 vector/MMA lane alignment using ``tile_factorization`` / ``SM120_TILE_ALGEBRA``."""
    if dim == 0:
        return allow_zero
    tf = node.attrs.get("tile_factorization") if node is not None else None
    quantum = (
        int(tf["tile_n"])
        if isinstance(tf, dict) and isinstance(tf.get("tile_n"), int) and tf["tile_n"] > 0
        else SM120_TILE_ALGEBRA.mma_n
    )
    return is_tile_multiple(dim, quantum)


class PassMatchStereotypicalPatterns:
    """Matches repetitive SM120 decode/prefill bottleneck subgraphs in ``MeshIRGraph``."""

    def __init__(self, config: SasserCompileConfig) -> None:
        self.config = config

    def run(self, graph: MeshIRGraph) -> int:
        rewrites = 0
        removed: set[int] = set()
        replacements: dict[int, IRNode] = {}

        # Residual ADD + earliest RMSNorm
        if self.config.enable_fused_add_rmsnorm:
            for i, node in enumerate(graph.nodes):
                if (
                    i in removed
                    or node.kind != MG_OP_ELEMENTWISE
                    or int(node.u[1]) != MG_EW_ADD
                ):
                    continue
                add_out = node.outputs[0]
                if add_out is None:
                    continue
                users = [u for u in graph.users_of(add_out) if u not in removed]
                norm_cands = sorted(
                    u
                    for u in users
                    if graph.nodes[u].kind == MG_OP_RMS_NORM
                    and graph.nodes[u].inputs[0] == add_out
                )
                if not norm_cands:
                    continue
                norm_idx = norm_cands[0]
                norm_node = graph.nodes[norm_idx]

                fused = IRNode(
                    kind=SM120_OP_FUSED_ADD_RMS_NORM,
                    mg_dtype=norm_node.mg_dtype,
                    inputs=[node.inputs[0], node.inputs[1], norm_node.inputs[2]],
                    outputs=[norm_node.outputs[0], add_out],
                    u=list(norm_node.u),
                    f=list(norm_node.f),
                    region_id=norm_node.region_id,
                    branch_id=norm_node.branch_id,
                    attrs={
                        "fx_add_node": node.attrs.get("fx_node"),
                        "fx_norm_node": norm_node.attrs.get("fx_node"),
                        "torch_dtype": norm_node.attrs.get("torch_dtype"),
                        "device": norm_node.attrs.get("device"),
                    },
                )
                _propagate_tile_attrs(fused, norm_node, node)
                replacements[norm_idx] = fused
                removed.add(i)
                rewrites += 1

        # Small-M skinny BF16 GEMV (concrete M<=max or symbolic M with runtime dispatch)
        if self.config.enable_skinny_gemv:
            for i, node in enumerate(graph.nodes):
                if i in removed or node.kind != MG_OP_LINEAR:
                    continue
                m, n_out, k_in = int(node.u[0]), int(node.u[1]), int(node.u[2])
                m_ok = (1 <= m <= self.config.max_skinny_gemv_m) or (
                    m == -1
                    and self.config.allow_symbolic_batch
                    and self.config.max_skinny_gemv_m >= 4
                )
                if (
                    m_ok
                    and k_in >= self.config.min_skinny_gemv_k
                    and _is_sm120_tile_aligned(k_in, node)
                    and 0 < n_out <= self.config.max_skinny_gemv_n
                    and node.mg_dtype == MG_DTYPE_BF16
                    and node.attrs.get("weight_dtype") == torch.bfloat16
                ):
                    node.kind = SM120_OP_SKINNY_GEMV_BF16
                    node.u[4] = int(ExecCodomain.SIMD_GEMV)
                    node.attrs["exec_codomain"] = ExecCodomain.SIMD_GEMV
                    rewrites += 1

        if removed or replacements:
            new_nodes: list[IRNode] = []
            for i, n in enumerate(graph.nodes):
                if i in removed:
                    continue
                new_nodes.append(replacements.get(i, n))
            graph.nodes = new_nodes
            graph.preds = {}

        graph.pass_log.append(f"PassMatchStereotypicalPatterns(rewrites={rewrites})")
        return rewrites


class PassSelectSm120Lowering:
    """Roofline/shape-driven lowering target selector for SM120 native kernels (fail-closed)."""

    def __init__(self, config: SasserCompileConfig) -> None:
        self.config = config

    def run(self, graph: MeshIRGraph) -> int:
        selected = 0
        rejected = 0
        bf16_spec = next(s for s in self.config.registry if s.codec == StorageCodec.BF16)
        for node in graph.nodes:
            dev = node.attrs.get("device")
            if self.config.require_sm120_device and not is_sm120_cuda_device(dev):
                node.attrs["lowering_target"] = LoweringTarget.REJECTED
                node.attrs["rejection_reason"] = (
                    f"require_sm120_device=True but device={dev!r} is not SM120 CUDA"
                )
                rejected += int(node.kind in _SM120_LOWERABLE_CANDIDATE_KINDS)
                continue

            if node.kind == SM120_OP_FUSED_ADD_RMS_NORM:
                h = int(node.u[1])
                if (
                    self.config.enable_fused_add_rmsnorm
                    and node.mg_dtype == MG_DTYPE_BF16
                    and h > 0
                    and _is_sm120_tile_aligned(h, node)
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"fused_add_rmsnorm ineligible (enabled={self.config.enable_fused_add_rmsnorm}, "
                        f"dtype={node.mg_dtype}, h={h}, tile_aligned={_is_sm120_tile_aligned(h, node)})"
                    )
                    rejected += 1
            elif node.kind == SM120_OP_SKINNY_GEMV_BF16:
                m, n_out, k_in = int(node.u[0]), int(node.u[1]), int(node.u[2])
                pred_m = m if m > 0 else 1
                pred_us = bf16_spec.linear_time_us(pred_m, n_out, k_in)
                node.attrs["predicted_us"] = round(pred_us, 3)
                m_ok = (1 <= m <= self.config.max_skinny_gemv_m) or (
                    m == -1
                    and self.config.allow_symbolic_batch
                    and self.config.max_skinny_gemv_m >= 4
                )
                if (
                    self.config.enable_skinny_gemv
                    and m_ok
                    and _is_sm120_tile_aligned(k_in, node)
                    and k_in >= self.config.min_skinny_gemv_k
                ):
                    node.attrs["lowering_target"] = LoweringTarget.SM120_LITERAL_SASS
                    node.attrs.pop("rejection_reason", None)
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"skinny_gemv_bf16 ineligible (enabled={self.config.enable_skinny_gemv}, "
                        f"m={m}, m_ok={m_ok}, k={k_in}, min_k={self.config.min_skinny_gemv_k}, "
                        f"tile_aligned={_is_sm120_tile_aligned(k_in, node)})"
                    )
                    rejected += 1
            elif node.kind in (
                MG_OP_DRAFT_GATHER_GQA_FWD,
                MG_OP_DRAFT_GATHER_GQA_BWD,
                MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
            ):
                d_head = int(node.u[4]) if len(node.u) > 4 else 0
                d_ok = d_head in (0, 64, 128, 256, 512)
                if self.config.enable_sm120_draft_kernels and d_ok:
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=-1,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule=f"sm120_draft_gqa_mma_op_{int(node.kind)}",
                                achieved_snr_db=0.0,
                                cast_points=("bf16_mma_fp32_accum",),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"draft_gather_gqa ineligible (enabled={self.config.enable_sm120_draft_kernels}, "
                        f"d_head={d_head})"
                    )
                    rejected += 1
            elif node.kind == MG_OP_LM_HEAD_TOPK_CE_BWD:
                if self.config.enable_sm120_draft_kernels:
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=-1,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule="sm120_lm_head_topk_ce_l2_1pass_mma",
                                achieved_snr_db=0.0,
                                cast_points=("bf16_mma_fp32_online_lse",),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        "lm_head_topk_ce_bwd disabled (enable_sm120_draft_kernels=False)"
                    )
                    rejected += 1
            elif node.kind == MG_OP_OPT_ADAMW:
                if self.config.enable_sm120_draft_kernels:
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=-1,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule="sm120_fused_adamw_u4_single_launch",
                                achieved_snr_db=0.0,
                                cast_points=("fp32_decoupled_adamw",),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        "opt_adamw disabled (enable_sm120_draft_kernels=False)"
                    )
                    rejected += 1
            elif node.kind == MG_OP_OPT_MUON_NS:
                if self.config.enable_sm120_draft_kernels:
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=-1,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule="sm120_fused_muon_ns_bf16_fp8_mma",
                                achieved_snr_db=0.0,
                                cast_points=("bf16_fp8_mma_polar_express_ns",),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        "opt_muon_ns disabled (enable_sm120_draft_kernels=False)"
                    )
                    rejected += 1
            else:
                node.attrs.setdefault("lowering_target", LoweringTarget.REJECTED)
                if node.attrs["lowering_target"] == LoweringTarget.REJECTED:
                    node.attrs.setdefault(
                        "rejection_reason",
                        f"no_sm120_lowering_rule_for_kind={int(node.kind)}",
                    )

        graph.pass_log.append(
            f"PassSelectSm120Lowering(selected={selected}, rejected={rejected})"
        )
        return selected


class PassPlanTransientArena:
    """Wave-colored transient interval packing via ``solve_unified_page_table``."""

    @staticmethod
    def _aligned_transient_nbytes(
        name: str,
        val: IRValue,
        tile_value_extents: dict[str, tuple[int, int]],
    ) -> int:
        nbytes = int(val.nbytes)
        ext = tile_value_extents.get(name)
        if ext is None or not val.shape:
            return nbytes
        valid_ext, aligned_ext = int(ext[0]), int(ext[1])
        last_dim = val.shape[-1]
        if (
            aligned_ext > valid_ext > 0
            and isinstance(last_dim, int)
            and last_dim == valid_ext
        ):
            if nbytes % valid_ext == 0:
                aligned_nb = (nbytes // valid_ext) * aligned_ext
            else:
                itemsize = 2 if val.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F16) else 4
                rows = (
                    math.prod(int(d) for d in val.shape[:-1])
                    if len(val.shape) > 1
                    else 1
                )
                aligned_nb = rows * aligned_ext * itemsize
            return max(nbytes, aligned_nb)
        return nbytes

    def run(
        self,
        graph: MeshIRGraph,
        *,
        scope_id: str = "sm120_fx_arena",
        stream_key: str = "default",
        capture_safe: bool = True,
        align: int = 256,
    ) -> ArenaSlotPlan:
        graph.build_partial_order()
        first_birth: dict[str, int] = {}
        escaped: set[str] = set()

        for name, val in graph.values.items():
            if val.is_persistent and val.buf_kind != MG_BUF_WEIGHT:
                escaped.add(name)

        for idx, node in enumerate(graph.nodes):
            if node.attrs.get("is_graph_output"):
                for inp in node.inputs:
                    if inp is not None:
                        escaped.add(inp)
                        escaped.add(graph._root_buffer_name(inp))
            for out_name in list(node.outputs) + list(node.effects.writes):
                if out_name is not None and out_name not in first_birth:
                    first_birth[out_name] = idx
            for inp_name in (
                list(node.inputs)
                + list(node.effects.reads)
                + list(node.effects.mutates)
            ):
                if inp_name is not None and inp_name not in first_birth:
                    # Used before producer in IR (escaped/external) -> do not alias
                    escaped.add(inp_name)

        # Propagate escapes up alias_of chains so root buffers of escaped aliases are excluded.
        for name, val in graph.values.items():
            if name in escaped or val.is_persistent:
                root = graph._root_buffer_name(name)
                if root in graph.values and graph.values[root].buf_kind != MG_BUF_WEIGHT:
                    escaped.add(root)

        tile_value_extents: dict[str, tuple[int, int]] = dict(
            graph.metadata.get("tile_value_extents", {})
        )
        cand_nbytes: dict[str, int] = {}
        for name, val in graph.values.items():
            if (
                val.buf_kind != MG_BUF_TRANSIENT
                or val.is_persistent
                or val.alias_of is not None
                or val.nbytes <= 0
                or name in escaped
                or val.mem_scope in (MemScope.KV_POOL, MemScope.DEVICE_EPOCH_STATE)
            ):
                continue
            if first_birth.get(name) is not None:
                cand_nbytes[name] = self._aligned_transient_nbytes(
                    name, val, tile_value_extents
                )

        eff_align = max(1, int(align))
        pt_plan: UnifiedPageTablePlan | None = None
        slot_members: list[list[str]] = []
        slot_sizes: list[int] = []
        slot_page_starts: list[int] = []
        val_to_slot: dict[str, int] = {}
        raw_bytes = sum(cand_nbytes.values())

        if cand_nbytes:
            # Build a lightweight shadow graph so solve_unified_page_table packs ONLY
            # the valid transient candidates with tile-aligned sizes and exact
            # P2P_VISIBLE / PARALLEL_FORK death lifetimes without mutating graph.nodes.
            closure = graph._transitive_preds()
            fork_pairs, enclosing_fork = graph._fork_structure()
            fork_to_join = {f_idx: j_idx for f_idx, j_idx, _ in fork_pairs}
            extra_reads_at_op: dict[int, list[str]] = {}
            for nm in cand_nbytes:
                birth, deaths, _never_dies = graph._value_birth_and_deaths(
                    nm, closure, fork_pairs
                )
                for d_op in deaths:
                    extra_reads_at_op.setdefault(d_op, []).append(nm)
                if birth is not None:
                    enc = enclosing_fork.get(birth)
                    if enc is not None and graph.nodes[birth].branch_id != 0:
                        j_idx = fork_to_join.get(enc)
                        if j_idx is not None:
                            extra_reads_at_op.setdefault(j_idx, []).append(nm)

            shadow_vals: dict[str, IRValue] = {}
            for nm, val in graph.values.items():
                is_cand = nm in cand_nbytes
                shadow_vals[nm] = IRValue(
                    nm,
                    val.shape,
                    val.mg_dtype,
                    cand_nbytes[nm] if is_cand else val.nbytes,
                    buf_kind=val.buf_kind,
                    is_persistent=not is_cand,
                    alias_of=val.alias_of,
                    alias_byte_off=val.alias_byte_off,
                    buf_id=-1,
                    mem_scope=val.mem_scope,
                )

            shadow_nodes: list[IRNode] = []
            for idx, nd in enumerate(graph.nodes):
                seen_in: set[str] = set()
                s_in: list[str | None] = []
                for nm in (
                    list(nd.inputs)
                    + list(nd.effects.reads)
                    + list(nd.effects.mutates)
                    + extra_reads_at_op.get(idx, [])
                ):
                    if nm is not None and nm in shadow_vals and nm not in seen_in:
                        seen_in.add(nm)
                        s_in.append(nm)
                seen_out: set[str] = set()
                s_out: list[str | None] = []
                for nm in (
                    list(nd.outputs)
                    + list(nd.effects.writes)
                    + list(nd.effects.mutates)
                ):
                    if nm is not None and nm in shadow_vals and nm not in seen_out:
                        seen_out.add(nm)
                        s_out.append(nm)
                shadow_nodes.append(
                    IRNode(nd.kind, nd.mg_dtype, inputs=s_in, outputs=s_out)
                )

            shadow_graph = MeshIRGraph(nodes=shadow_nodes, values=shadow_vals)
            pt_plan = solve_unified_page_table(
                shadow_graph,
                page_bytes=eff_align,
                pack_op_scratch=False,
            )
            graph.metadata["unified_page_table_plan"] = pt_plan

            ordered_entries = sorted(
                (ent for nm, ent in pt_plan.entries.items() if nm in cand_nbytes),
                key=lambda e: (e.page_start, e.first_op, -e.nbytes, e.name),
            )
            for ent in ordered_entries:
                nm = ent.name
                nb = cand_nbytes[nm]
                assigned = -1
                # Prefer reusing a slot with the exact wave-colored page_start.
                for s_idx, members in enumerate(slot_members):
                    if slot_page_starts[s_idx] == ent.page_start and not any(
                        graph.is_co_reachable(nm, other) for other in members
                    ):
                        assigned = s_idx
                        members.append(nm)
                        slot_sizes[s_idx] = max(slot_sizes[s_idx], nb)
                        break
                if assigned < 0:
                    for s_idx, members in enumerate(slot_members):
                        if not any(
                            graph.is_co_reachable(nm, other) for other in members
                        ):
                            assigned = s_idx
                            members.append(nm)
                            slot_sizes[s_idx] = max(slot_sizes[s_idx], nb)
                            break
                if assigned < 0:
                    assigned = len(slot_members)
                    slot_members.append([nm])
                    slot_sizes.append(nb)
                    slot_page_starts.append(ent.page_start)
                val_to_slot[nm] = assigned
                graph.values[nm].buf_id = assigned

        offset = 0
        slot_specs: list[WorkspaceSlotSpec] = []
        for s_idx, size in enumerate(slot_sizes):
            offset = (offset + eff_align - 1) & ~(eff_align - 1)
            members_t = tuple(slot_members[s_idx])
            slot_scope = (
                MemScope.P2P_VISIBLE
                if any(
                    graph.values[m].mem_scope == MemScope.P2P_VISIBLE
                    for m in members_t
                )
                else MemScope.TRANSIENT_ARENA
            )
            slot_specs.append(
                WorkspaceSlotSpec(
                    slot_id=s_idx,
                    byte_offset=offset,
                    nbytes=size,
                    align=eff_align,
                    value_names=members_t,
                    mem_scope=slot_scope,
                )
            )
            offset += size

        # Reserve static aligned scratch slots for SM120 draft ops (zero per-step HBM allocs!)
        draft_scratch_ops = (
            MG_OP_DRAFT_GATHER_GQA_FWD,
            MG_OP_DRAFT_GATHER_GQA_BWD,
            MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
            MG_OP_LM_HEAD_TOPK_CE_BWD,
            MG_OP_OPT_MUON_NS,
        )
        draft_scratch_max = 0
        draft_scratch_nodes: list[IRNode] = []
        for node in graph.nodes:
            if (
                node.kind in draft_scratch_ops
                and node.attrs.get("lowering_target") == LoweringTarget.SM120_CERTIFIED_TC_CUDA
            ):
                sb = int(node.attrs.get("scratch_bytes", 0))
                if sb > 0:
                    draft_scratch_max = max(draft_scratch_max, sb)
                    draft_scratch_nodes.append(node)
        if draft_scratch_max > 0 and draft_scratch_nodes:
            # Draft ops execute sequentially on the graph stream and can safely alias
            # a single bounded aligned scratch slot (always < 4 MiB for LM head).
            offset = (offset + eff_align - 1) & ~(eff_align - 1)
            draft_slot_id = len(slot_specs)
            aligned_sb = (draft_scratch_max + eff_align - 1) & ~(eff_align - 1)
            slot_specs.append(
                WorkspaceSlotSpec(
                    slot_id=draft_slot_id,
                    byte_offset=offset,
                    nbytes=aligned_sb,
                    align=eff_align,
                    value_names=("__sm120_draft_scratch",),
                    mem_scope=MemScope.TRANSIENT_ARENA,
                )
            )
            slot_sizes.append(aligned_sb)
            for node in draft_scratch_nodes:
                node.attrs["workspace_slot_id"] = draft_slot_id
                node.attrs["workspace_byte_offset"] = offset
                node.attrs["workspace_nbytes"] = aligned_sb
            offset += aligned_sb

        workspace_plan = ScopedWorkspacePlan(
            scope_id=scope_id,
            stream_key=stream_key,
            capture_safe=capture_safe,
            total_bytes=offset,
            slots=tuple(slot_specs),
            escaped_values=tuple(sorted(escaped)),
        )
        workspace_plan.validate(graph)

        for idx, node in enumerate(graph.nodes):
            if node.cert is None:
                w_kind = (
                    "weak_bisim"
                    if node.numerics == NumericsContract.BIT_EXACT
                    else "bounded_rounding"
                )
                node.cert = LoweringCertificate(
                    node_idx=idx,
                    witnesses=(
                        EquivalenceWitness(
                            kind=w_kind,
                            rule=f"sm120_ir_op_{node.kind}",
                        ),
                    ),
                    uniform_barrier_ok=True,
                    alignment_ok=True,
                    workspace_scope_id=scope_id,
                )
            else:
                node.cert = replace(
                    node.cert,
                    node_idx=idx,
                    workspace_scope_id=node.cert.workspace_scope_id or scope_id,
                )

        plan = ArenaSlotPlan(
            value_to_slot=val_to_slot,
            slot_sizes=slot_sizes,
            raw_transient_bytes=raw_bytes,
            aliased_arena_bytes=sum(slot_sizes),
            escaped_values=tuple(sorted(escaped)),
            workspace_plan=workspace_plan,
            page_table_plan=pt_plan,
        )
        graph.pass_log.append(
            f"PassPlanTransientArena(slots={len(slot_sizes)}, "
            f"raw={raw_bytes}, aliased={plan.aliased_arena_bytes}, "
            f"pt_pages={pt_plan.total_pages if pt_plan is not None else 0}, "
            f"scope={scope_id})"
        )
        return plan


def run_sm120_ir_pipeline(
    graph: MeshIRGraph,
    config: SasserCompileConfig | None = None,
) -> tuple[MeshIRGraph, ArenaSlotPlan]:
    """Execute the complete feed-forward SM120 IR pass pipeline."""
    cfg = config or SasserCompileConfig()
    PassTileAlgebraify(SM120_TILE_ALGEBRA).run(graph)
    PassMatchStereotypicalPatterns(cfg).run(graph)
    PassLowerCodecExpr().run(graph)
    PassRewriteRecurrentCarry(enable_auto_residual_chains=cfg.enable_auto_residual_carry).run(graph)
    PassTypeRecurrentCodecs().run(graph)
    PassHoistOrthoBasisTransforms().run(graph)
    PassCancelOrthogonalTransforms().run(graph)
    PassSelectExecCodomain(node_arch=cfg.node_arch).run(graph)
    PassSelectSm120Lowering(cfg).run(graph)
    PassHoistTransientBuffers().run(graph)
    PassBuildPartialOrderAndEffects().run(graph)
    arena_plan = PassPlanTransientArena().run(graph)
    return graph, arena_plan


# ---- Topological & Aliasing Legality Helpers for FX Graph Rewriting ----


def _fx_node_order(graph: fx.Graph) -> dict[fx.Node, int]:
    return {n: idx for idx, n in enumerate(graph.nodes)}


def _has_mutation_between(
    graph_nodes: list[fx.Node], start_idx: int, end_idx: int
) -> bool:
    for idx in range(start_idx + 1, end_idx):
        if _is_potentially_mutating(graph_nodes[idx]):
            return True
    return False


def _can_safely_fuse_at_norm(
    graph_nodes: list[fx.Node],
    order: dict[fx.Node, int],
    *,
    earliest_src: fx.Node,
    add_fx: fx.Node,
    norm_fx: fx.Node,
    fused_inputs: tuple[fx.Node, ...],
) -> bool:
    """Prove inserting fused op before ``norm_fx`` creates no cycles, use-before-def, or mutation reorder."""
    start_idx = order[earliest_src]
    norm_idx = order[norm_fx]
    if start_idx >= norm_idx:
        return False
    # Reject self-referential weight/input (e.g. rms_norm(add, add)) that would cycle on replace
    if add_fx in fused_inputs or earliest_src in fused_inputs:
        return False
    # Preserve residual memory layout: fused kernel produces contiguous residual
    add_val = add_fx.meta.get("val")
    if isinstance(add_val, torch.Tensor):
        try:
            if not bool(add_val.is_contiguous()):
                return False
        except Exception:
            return False
    # All inputs to the fused op must strictly precede norm_fx
    if any(order[inp] >= norm_idx for inp in fused_inputs):
        return False
    # No mutating op between earliest fused node and norm_fx (prevents reading post-mutation alias!)
    if _has_mutation_between(graph_nodes, start_idx, norm_idx):
        return False
    # Every OTHER user of add_fx (besides norm_fx) must strictly follow norm_fx so replacing
    # add_fx with getitem(fused, 1) inserted before norm_fx never creates use-before-def or a cycle!
    for user in add_fx.users:
        if user is norm_fx:
            continue
        if order[user] <= norm_idx:
            return False
    return True


# ---- Direct FX Graph Rewriter (Zero PyTorch Inductor on Hot Path) ----


def lower_fx_graph_to_sm120_sass(
    graph: fx.Graph,
    config: SasserCompileConfig | None = None,
) -> SasserLoweringReport:
    """Lift ``fx.Graph`` -> ``MeshIRGraph``, run SM120 passes, and rewrite matched subgraphs safely."""
    cfg = config or SasserCompileConfig()
    fx_before = len(list(graph.nodes))

    ir_graph, fx_map = lift_fx_to_mesh_ir(graph)
    ir_graph, arena_plan = run_sm120_ir_pipeline(ir_graph, cfg)

    # Track live replacement FX node per original value name so chained matches
    # (e.g. linear1 -> linear2 or add+rmsnorm -> linear) NEVER resurrect replaced producers!
    live_fx: dict[str, fx.Node] = dict(fx_map)

    matched_add_rms = 0
    matched_gemv = 0
    matched_recurrent_carry = 0
    matched_fwht_pack = 0
    matched_wcodec_blk64 = 0
    matched_draft_ops = 0
    replaced_nodes: list[fx.Node] = []

    for ir_node in ir_graph.nodes:
        # Bind lifted factorized SM120 draft/opt ops to sm120_backend (vllm_sasser::*)
        if (
            cfg.enable_sm120_draft_kernels
            and ir_node.kind
            in (
                MG_OP_DRAFT_GATHER_GQA_FWD,
                MG_OP_DRAFT_GATHER_GQA_BWD,
                MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
                MG_OP_LM_HEAD_TOPK_CE_BWD,
                MG_OP_OPT_ADAMW,
                MG_OP_OPT_MUON_NS,
            )
            and ir_node.attrs.get("lowering_target") == LoweringTarget.SM120_CERTIFIED_TC_CUDA
        ):
            fx_n = fx_map.get(str(ir_node.attrs.get("fx_node")))
            if fx_n is not None and fx_n.graph is graph:
                from . import sm120_backend as _sm120_backend  # noqa: F401

                if ir_node.kind == MG_OP_DRAFT_GATHER_GQA_FWD:
                    sasser_target = torch.ops.vllm_sasser.draft_gather_gqa_fwd.default
                elif ir_node.kind == MG_OP_DRAFT_GATHER_GQA_BWD:
                    sasser_target = torch.ops.vllm_sasser.draft_gather_gqa_bwd.default
                elif ir_node.kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX:
                    sasser_target = torch.ops.vllm_sasser.draft_gather_gqa_bwd_ctx.default
                elif ir_node.kind == MG_OP_OPT_ADAMW:
                    sasser_target = torch.ops.vllm_sasser.opt_adamw_step.default
                elif ir_node.kind == MG_OP_OPT_MUON_NS:
                    sasser_target = torch.ops.vllm_sasser.opt_muon_ns_step.default
                else:
                    sasser_target = torch.ops.vllm_sasser.lm_head_topk_ce_bwd.default

                # Rewrite mesh::* -> vllm_sasser::* preserving live inputs & metadata
                new_args = tuple(
                    live_fx[a.name] if isinstance(a, fx.Node) and a.name in live_fx else a
                    for a in fx_n.args
                )
                new_kwargs = {
                    k: (live_fx[v.name] if isinstance(v, fx.Node) and v.name in live_fx else v)
                    for k, v in fx_n.kwargs.items()
                }
                with graph.inserting_before(fx_n):
                    bound_call = graph.call_function(
                        sasser_target, args=new_args, kwargs=new_kwargs
                    )
                    if "val" in fx_n.meta:
                        bound_call.meta["val"] = fx_n.meta["val"]
                    bound_call.meta["sm120_dispatch"] = {
                        "backend": "sm120_backend",
                        "library": "libsm120_contract_ops.so",
                        "op_kind": int(ir_node.kind),
                        "workspace_slot_id": ir_node.attrs.get("workspace_slot_id"),
                        "workspace_byte_offset": ir_node.attrs.get("workspace_byte_offset", 0),
                        "workspace_nbytes": ir_node.attrs.get("workspace_nbytes", 0),
                    }
                fx_n.replace_all_uses_with(bound_call)
                live_fx[fx_n.name] = bound_call
                replaced_nodes.append(fx_n)
                matched_draft_ops += 1
            continue

        # Hoisted Walsh-antithetic FWHT-64 activation pack (shared across consumers via CSE)
        if (
            cfg.enable_wcodec_blk64
            and ir_node.kind == MG_OP_BLOCK_SPLIT_PACK
            and ir_node.attrs.get("hoisted_fwht64")
            and ir_node.inputs
            and ir_node.inputs[0] in live_fx
            and ir_node.outputs
            and ir_node.outputs[0] is not None
        ):
            x_fx = live_fx[str(ir_node.inputs[0])]
            walsh_row = (int(ir_node.u[7]) >> 16) & 63
            out_nm = str(ir_node.outputs[0])
            with graph.inserting_after(x_fx):
                pack_call = graph.call_function(
                    torch.ops.vllm_sasser.fwht64_antithetic_pack_bf16.default,
                    args=(x_fx, walsh_row),
                )
                if "val" in x_fx.meta:
                    pack_call.meta["val"] = x_fx.meta["val"]
            live_fx[out_nm] = pack_call
            matched_fwht_pack += 1
            continue

        # Generalized Block-64 WCodec linear (LUT4_16, HAD_INT4/6/8, SEL2_HAD_INT4/6, ResidualCode)
        if (
            cfg.enable_wcodec_blk64
            and ir_node.kind == MG_OP_WCODEC_LINEAR
            and ir_node.attrs.get("fx_node") in fx_map
        ):
            wc_name = str(ir_node.attrs["fx_node"])
            wc_fx = fx_map[wc_name]
            tname = _target_name(wc_fx.target)
            if tname in (
                "mesh::wcodec_linear.default",
                "mesh::wcodec_linear",
                "mesh::residual_codec_linear.default",
                "mesh::residual_codec_linear",
            ):
                x_nm = str(ir_node.inputs[0])
                wp_nm = str(ir_node.inputs[1])
                if x_nm in live_fx and wp_nm in live_fx:
                    x_fx = live_fx[x_nm]
                    wp_fx = live_fx[wp_nm]
                    ws_fx = live_fx.get(str(ir_node.inputs[2])) if (len(ir_node.inputs) > 2 and ir_node.inputs[2] is not None) else None
                    wm_fx = live_fx.get(str(ir_node.inputs[3])) if (len(ir_node.inputs) > 3 and ir_node.inputs[3] is not None) else None
                    codec_id = int(ir_node.u[3])
                    n_out = int(ir_node.u[1])
                    k_in = int(ir_node.u[2])
                    softcap = float(ir_node.f[0])
                    skip_fwht = (int(ir_node.u[6]) & 1) != 0
                    depth_idx = int(ir_node.attrs.get("antithetic_depth_idx", 0)) & 63
                    is_res = tname.startswith("mesh::residual_codec_linear")
                    with graph.inserting_before(wc_fx):
                        wc_call = graph.call_function(
                            torch.ops.vllm_sasser.wcodec_blk64_linear.default,
                            args=(
                                x_fx,
                                wp_fx,
                                ws_fx,
                                wm_fx,
                                codec_id,
                                n_out,
                                k_in,
                                0.0 if is_res else softcap,
                                depth_idx,
                                skip_fwht,
                            ),
                        )
                        if "val" in wc_fx.meta:
                            wc_call.meta["val"] = wc_fx.meta["val"]
                        final_call = wc_call
                        if is_res and len(ir_node.inputs) >= 8 and ir_node.inputs[6] in live_fx and ir_node.inputs[7] in live_fx:
                            orig_x_fx = live_fx.get(wc_fx.args[0].name, wc_fx.args[0]) if isinstance(wc_fx.args[0], fx.Node) else x_fx
                            ur_fx = live_fx[str(ir_node.inputs[6])]
                            vr_fx = live_fx[str(ir_node.inputs[7])]
                            zr = graph.call_function(torch.nn.functional.linear, args=(orig_x_fx, vr_fx))
                            res_y = graph.call_function(torch.nn.functional.linear, args=(zr, ur_fx))
                            final_call = graph.call_function(operator.add, args=(wc_call, res_y))
                            if "val" in wc_fx.meta:
                                final_call.meta["val"] = wc_fx.meta["val"]
                    wc_fx.replace_all_uses_with(final_call)
                    live_fx[wc_name] = final_call
                    replaced_nodes.append(wc_fx)
                    matched_wcodec_blk64 += 1
                    continue

        # Explicit or auto-rewritten Decay-Aware ΣΔ Recurrent Carry Step
        if cfg.enable_recurrent_carry and ir_node.kind == MG_OP_RECURRENT_CARRY_STEP:
            h_nm = ir_node.inputs[0] if len(ir_node.inputs) > 0 else None
            ci8_nm = ir_node.inputs[1] if len(ir_node.inputs) > 1 else None
            csc_nm = ir_node.inputs[2] if len(ir_node.inputs) > 2 else None
            u_nm = ir_node.inputs[3] if len(ir_node.inputs) > 3 else None
            dec_nm = ir_node.inputs[4] if len(ir_node.inputs) > 4 else None
            out0_nm = ir_node.outputs[0] if ir_node.outputs else None
            if h_nm in live_fx and u_nm in live_fx and out0_nm is not None:
                h_fx = live_fx[str(h_nm)]
                ci8_fx = live_fx.get(str(ci8_nm)) if ci8_nm is not None else None
                csc_fx = live_fx.get(str(csc_nm)) if csc_nm is not None else None
                u_fx = live_fx[str(u_nm)]
                dec_fx = live_fx.get(str(dec_nm)) if dec_nm is not None else None
                omd = (int(ir_node.u[2]) & 4) != 0
                orig_fx = fx_map.get(str(ir_node.attrs.get("fx_node", out0_nm)))
                if orig_fx is not None and orig_fx.graph is graph:
                    is_explicit = _target_name(orig_fx.target).startswith("mesh::recurrent_carry_step")
                    with graph.inserting_before(orig_fx):
                        carry_call = graph.call_function(
                            torch.ops.vllm_sasser.recurrent_carry_step_bf16_i8.default,
                            args=(h_fx, ci8_fx, csc_fx, u_fx, dec_fx, omd),
                        )
                        if is_explicit:
                            if "val" in orig_fx.meta:
                                carry_call.meta["val"] = orig_fx.meta["val"]
                            orig_fx.replace_all_uses_with(carry_call)
                            live_fx[str(out0_nm)] = carry_call
                        else:
                            ob = graph.call_function(operator.getitem, args=(carry_call, 0))
                            oq = graph.call_function(operator.getitem, args=(carry_call, 1))
                            os_n = graph.call_function(operator.getitem, args=(carry_call, 2))
                            if "val" in orig_fx.meta:
                                ob.meta["val"] = orig_fx.meta["val"]
                            orig_fx.replace_all_uses_with(ob)
                            live_fx[str(out0_nm)] = ob
                            if len(ir_node.outputs) > 1 and ir_node.outputs[1] is not None:
                                live_fx[str(ir_node.outputs[1])] = oq
                            if len(ir_node.outputs) > 2 and ir_node.outputs[2] is not None:
                                live_fx[str(ir_node.outputs[2])] = os_n
                    replaced_nodes.append(orig_fx)
                    # Also collect dead mul/rsub producers from auto-fused gated recurrence
                    if not is_explicit:
                        for arg in orig_fx.args:
                            if isinstance(arg, fx.Node) and arg not in (h_fx, u_fx):
                                replaced_nodes.append(arg)
                                for sub_arg in arg.args:
                                    if isinstance(sub_arg, fx.Node) and sub_arg not in (h_fx, u_fx, dec_fx):
                                        replaced_nodes.append(sub_arg)
                    matched_recurrent_carry += 1
                    continue

        if ir_node.attrs.get("lowering_target") not in (
            LoweringTarget.SM120_LITERAL_SASS, LoweringTarget.SM120_CERTIFIED_TC_CUDA
        ):
            continue

        graph_nodes = list(graph.nodes)
        order = _fx_node_order(graph)

        if ir_node.kind == SM120_OP_FUSED_ADD_RMS_NORM:
            add_name = str(ir_node.attrs.get("fx_add_node"))
            norm_name = str(ir_node.attrs.get("fx_norm_node"))
            add_fx = fx_map.get(add_name)
            norm_fx = fx_map.get(norm_name)
            if add_fx is None or norm_fx is None:
                continue
            x_fx = live_fx[str(ir_node.inputs[0])]
            res_fx = live_fx[str(ir_node.inputs[1])]
            w_fx = live_fx[str(ir_node.inputs[2])]
            if not _can_safely_fuse_at_norm(
                graph_nodes,
                order,
                earliest_src=add_fx,
                add_fx=add_fx,
                norm_fx=norm_fx,
                fused_inputs=(x_fx, res_fx, w_fx),
            ):
                continue
            eps = float(ir_node.f[0])
            with graph.inserting_before(norm_fx):
                fused_call = graph.call_function(
                    torch.ops.vllm_sasser.fused_add_rmsnorm_bf16.default,
                    args=(x_fx, res_fx, w_fx, eps),
                )
                y_node = graph.call_function(operator.getitem, args=(fused_call, 0))
                res_out_node = graph.call_function(operator.getitem, args=(fused_call, 1))
                y_val = norm_fx.meta.get("val")
                r_val = add_fx.meta.get("val")
                if isinstance(y_val, torch.Tensor) and isinstance(r_val, torch.Tensor):
                    fused_call.meta["val"] = (y_val, r_val)
                    y_node.meta["val"] = y_val
                    res_out_node.meta["val"] = r_val
            norm_fx.replace_all_uses_with(y_node)
            add_fx.replace_all_uses_with(res_out_node)
            live_fx[norm_name] = y_node
            live_fx[add_name] = res_out_node
            replaced_nodes.extend([norm_fx, add_fx])
            matched_add_rms += 1

        elif ir_node.kind == SM120_OP_SKINNY_GEMV_BF16:
            lin_name = str(ir_node.attrs.get("fx_node"))
            lin_fx = fx_map.get(lin_name)
            if lin_fx is None:
                continue
            x_fx = live_fx[str(ir_node.inputs[0])]
            w_fx = live_fx[str(ir_node.inputs[1])]
            orig_t_fx = (
                lin_fx.args[1]
                if ir_node.attrs.get("via_mm_t") and isinstance(lin_fx.args[1], fx.Node)
                else None
            )
            with graph.inserting_before(lin_fx):
                gemv_call = graph.call_function(
                    torch.ops.vllm_sasser.skinny_gemv_bf16.default,
                    args=(x_fx, w_fx),
                )
                if "val" in lin_fx.meta:
                    gemv_call.meta["val"] = lin_fx.meta["val"]
            lin_fx.replace_all_uses_with(gemv_call)
            live_fx[lin_name] = gemv_call
            replaced_nodes.append(lin_fx)
            if orig_t_fx is not None:
                replaced_nodes.append(orig_t_fx)
            matched_gemv += 1

    # Selectively erase ONLY our replaced nodes that now have zero users (iterate to fixpoint for chains).
    if replaced_nodes:
        erased: set[fx.Node] = set()
        for _ in range(3):
            progressed = False
            for old_node in replaced_nodes:
                if old_node not in erased and not old_node.users and old_node.graph is graph:
                    graph.erase_node(old_node)
                    erased.add(old_node)
                    progressed = True
            if not progressed:
                break
        graph.lint()

    total_matched = (
        matched_add_rms
        + matched_gemv
        + matched_recurrent_carry
        + matched_fwht_pack
        + matched_wcodec_blk64
    )
    if cfg.preload_kernels and total_matched > 0 and is_sm120_cuda_device():
        preload_sm120_kernels()

    rejected_reasons: list[str] = []
    for ir_node in ir_graph.nodes:
        if (
            ir_node.kind in _SM120_LOWERABLE_CANDIDATE_KINDS
            and ir_node.attrs.get("lowering_target") == LoweringTarget.REJECTED
        ):
            fx_label = (
                ir_node.attrs.get("fx_node")
                or ir_node.attrs.get("fx_norm_node")
                or f"kind={int(ir_node.kind)}"
            )
            reason = str(ir_node.attrs.get("rejection_reason", "rejected_by_sm120_selector"))
            rejected_reasons.append(f"{fx_label}(kind={int(ir_node.kind)}): {reason}")

    return SasserLoweringReport(
        fx_nodes_before=fx_before,
        fx_nodes_after=len(list(graph.nodes)),
        ir_nodes=len(ir_graph.nodes),
        matched_add_rmsnorm=matched_add_rms,
        matched_skinny_gemv=matched_gemv,
        matched_recurrent_carry=matched_recurrent_carry,
        matched_fwht_pack=matched_fwht_pack,
        matched_wcodec_blk64=matched_wcodec_blk64,
        matched_draft_ops=matched_draft_ops,
        rejected_ops=len(rejected_reasons),
        rejected_reasons=tuple(rejected_reasons),
        pass_log=tuple(ir_graph.pass_log),
        arena_plan=arena_plan,
        workspace_scope_id=(
            arena_plan.workspace_plan.scope_id
            if arena_plan.workspace_plan is not None
            else None
        ),
        certificates=tuple(n.cert for n in ir_graph.nodes if n.cert is not None),
        tile_algebra_summary=dict(ir_graph.metadata.get("tile_algebra_stats", {})),
        recurrent_codec_certificate=dict(
            ir_graph.metadata.get("recurrent_codec_certificate", {})
        ),
        hoisted_fwht_ops=sum(
            1 for n in ir_graph.nodes if n.attrs.get("hoisted_fwht64")
        ),
    )


def emit_sm120_recurrent_carry_ptx() -> str:
    """Emit SM120 (sm_120a / PTX 8.7) decay-aware ΣΔ carry kernel mirroring Metal 4.

    Computes `s = a * (h_base + h_carry) + u_in`, quantizes `h_base_out = bf16(s)`,
    and packs the block-64 signed `int8` remainder + `fp16` scale via warp butterfly
    `shfl.sync.bfly.b32` + 2-float shared-memory reduction (zero dense FP32 state).
    """
    return """.version 8.7
.target sm_120a
.address_size 64

.visible .entry sm120_recurrent_carry_step_bf16_i8(
    .param .u64 p_h_base,
    .param .u64 p_h_carry_q,
    .param .u64 p_h_carry_sc,
    .param .u64 p_u_in,
    .param .u64 p_decay,
    .param .u64 p_out_base,
    .param .u64 p_out_carry_q,
    .param .u64 p_out_carry_sc,
    .param .u32 p_M,
    .param .u32 p_D,
    .param .u32 p_flags
) {
    .shared .align 4 .f32 sm_max[2];
    .reg .pred %p<8>;
    .reg .b16 %h<6>;
    .reg .b32 %r<16>;
    .reg .f32 %f<18>;
    .reg .b64 %rd<16>;

    mov.u32 %r0, %tid.x;          // 0..63
    mov.u32 %r1, %ctaid.x;        // blk
    mov.u32 %r2, %ctaid.y;        // row
    ld.param.u32 %r3, [p_M];
    ld.param.u32 %r4, [p_D];
    ld.param.u32 %r5, [p_flags];
    setp.ge.u32 %p0, %r2, %r3;
    @%p0 bra DONE;

    add.u32 %r6, %r4, 63;
    shr.u32 %r6, %r6, 6;          // n_blk
    shl.b32 %r7, %r1, 6;
    add.u32 %r7, %r7, %r0;        // col
    setp.lt.u32 %p1, %r7, %r4;    // valid

    mov.f32 %f0, 0f00000000;      // rem = 0.0
    @!%p1 bra REDUCE;

    mul.wide.u32 %rd0, %r2, %r4;
    cvt.u64.u32 %rd1, %r7;
    add.u64 %rd0, %rd0, %rd1;     // idx
    mul.wide.u32 %rd2, %r2, %r6;
    cvt.u64.u32 %rd3, %r1;
    add.u64 %rd2, %rd2, %rd3;     // bidx

    // Load h_base (bf16 -> f32)
    ld.param.u64 %rd4, [p_h_base];
    shl.b64 %rd5, %rd0, 1;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.u16 %h0, [%rd4];
    cvt.u32.u16 %r8, %h0;
    shl.b32 %r8, %r8, 16;
    mov.b32 %f1, %r8;             // hb

    // Load h_carry = zero ? 0 : float(i8) * float(f16_sc)
    and.b32 %r9, %r5, 2;
    setp.ne.u32 %p2, %r9, 0;
    mov.f32 %f2, 0f00000000;
    @%p2 bra LOAD_U;
    ld.param.u64 %rd6, [p_h_carry_q];
    add.u64 %rd6, %rd6, %rd0;
    ld.global.s8 %r10, [%rd6];
    cvt.rn.f32.s32 %f2, %r10;
    ld.param.u64 %rd7, [p_h_carry_sc];
    shl.b64 %rd8, %rd2, 1;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.b16 %h1, [%rd7];
    cvt.f32.f16 %f3, %h1;
    mul.f32 %f2, %f2, %f3;        // hc

LOAD_U:
    ld.param.u64 %rd9, [p_u_in];
    add.u64 %rd9, %rd9, %rd5;
    ld.global.u16 %h2, [%rd9];
    cvt.u32.u16 %r11, %h2;
    shl.b32 %r11, %r11, 16;
    mov.b32 %f4, %r11;            // u

    // Decay a = has_decay ? (one_minus_z ? 1 - d : d) : 1.0
    mov.f32 %f5, 0f3F800000;      // 1.0
    and.b32 %r12, %r5, 1;
    setp.eq.u32 %p3, %r12, 0;
    @%p3 bra FMA_STEP;
    ld.param.u64 %rd10, [p_decay];
    add.u64 %rd10, %rd10, %rd5;
    ld.global.u16 %h3, [%rd10];
    cvt.u32.u16 %r13, %h3;
    shl.b32 %r13, %r13, 16;
    mov.b32 %f5, %r13;
    and.b32 %r14, %r5, 4;
    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra FMA_STEP;
    mov.f32 %f6, 0f3F800000;
    sub.f32 %f5, %f6, %f5;        // 1.0 - z

FMA_STEP:
    add.f32 %f7, %f1, %f2;        // hb + hc
    fma.rn.f32 %f8, %f5, %f7, %f4;// s = a*(hb+hc) + u
    cvt.rn.bf16.f32 %h4, %f8;     // qb
    ld.param.u64 %rd11, [p_out_base];
    add.u64 %rd11, %rd11, %rd5;
    st.global.u16 [%rd11], %h4;
    cvt.u32.u16 %r15, %h4;
    shl.b32 %r15, %r15, 16;
    mov.b32 %f9, %r15;
    sub.f32 %f0, %f8, %f9;        // rem = s - float(qb)

REDUCE:
    abs.f32 %f10, %f0;
    shfl.sync.bfly.b32 %f11, %f10, 16, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 8,  31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 4,  31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 2,  31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 1,  31, 0xffffffff; max.f32 %f10, %f10, %f11;
    and.b32 %r8, %r0, 31;
    setp.eq.u32 %p5, %r8, 0;
    shr.u32 %r9, %r0, 5;          // warp 0 or 1
    @%p5 st.shared.f32 [sm_max + %r9*4], %f10;
    bar.sync 0;
    ld.shared.f32 %f12, [sm_max];
    ld.shared.f32 %f13, [sm_max + 4];
    max.f32 %f12, %f12, %f13;
    mul.f32 %f12, %f12, 0f3C010204; // / 127.0
    max.f32 %f12, %f12, 0f2B8CBCCC; // max(sc, 1e-12)
    @!%p1 bra WRITE_SC;
    div.approx.f32 %f14, %f0, %f12;
    max.f32 %f14, %f14, 0fC2FE0000; // -127.0
    min.f32 %f14, %f14, 0f42FE0000; // +127.0
    cvt.rni.s32.f32 %r10, %f14;
    ld.param.u64 %rd12, [p_out_carry_q];
    add.u64 %rd12, %rd12, %rd0;
    st.global.s8 [%rd12], %r10;

WRITE_SC:
    setp.eq.u32 %p6, %r0, 0;
    @!%p6 bra DONE;
    cvt.rn.f16.f32 %h5, %f12;
    ld.param.u64 %rd13, [p_out_carry_sc];
    shl.b64 %rd8, %rd2, 1;
    add.u64 %rd13, %rd13, %rd8;
    st.global.b16 [%rd13], %h5;

DONE:
    ret;
}
"""


def compile_fx_cuda_sass(
    gm: fx.GraphModule,
    config: SasserCompileConfig | None = None,
) -> tuple[fx.GraphModule, SasserLoweringReport]:
    """Direct FX GraphModule -> SM120 literal SASS compiler (strict fail-closed, zero fallbacks)."""
    cfg = config or SasserCompileConfig()
    report = lower_fx_graph_to_sm120_sass(gm.graph, config=cfg)
    if cfg.strict_fail_closed and report.rejected_ops > 0:
        reasons = "; ".join(report.rejected_reasons)
        raise UnsupportedSm120OpError(
            f"SM120 fail-closed compilation rejected {report.rejected_ops} candidate op(s) "
            f"(zero fallbacks): {reasons}"
        )
    gm.recompile()
    return gm, report


__all__ = [
    "MG_OP_DRAFT_GATHER_GQA_BWD",
    "MG_OP_DRAFT_GATHER_GQA_BWD_CTX",
    "MG_OP_DRAFT_GATHER_GQA_FWD",
    "MG_OP_LM_HEAD_TOPK_CE_BWD",
    "MG_OP_OPT_ADAMW",
    "MG_OP_OPT_MUON_NS",
    "SM120_GRAPH_OP_NIC_AWAIT_FOLD",
    "SM120_GRAPH_OP_NIC_PUBLISH",
    "SM120_GRAPH_OP_STREAM_JOIN",
    "SM120_GRAPH_OP_TILE_AWAIT_FOLD",
    "SM120_GRAPH_OP_TILE_PUBLISH",
    "SM120_OP_FUSED_ADD_RMS_NORM",
    "SM120_OP_SKINNY_GEMV_BF16",
    "SM120_TILE_CODEC_BF16",
    "SM120_TILE_CODEC_HAD6_PK",
    "SM120_TILE_CODEC_HAD8",
    "SM120_TILE_CODEC_RAW_U8",
    "SM120_TILE_FLAG_C2_DIAG_GAIN",
    "SM120_TILE_FLAG_C2_LOCAL_LEFT",
    "SM120_TILE_FLAG_LSE_BASE_E",
    "SM120_TILE_FLAG_SKIP_FWHT",
    "SM120_TILE_IDX_CONTIG",
    "SM120_TILE_IDX_GATHER",
    "SM120_TILE_IDX_SCATTER",
    "SM120_TILE_MONOID_C0_ADD",
    "SM120_TILE_MONOID_C0_MAX",
    "SM120_TILE_MONOID_C0_MIN",
    "SM120_TILE_MONOID_C1_ONLINE_LSE",
    "SM120_TILE_MONOID_C1_ONLINE_SOFTMAX",
    "SM120_TILE_MONOID_C1_WELFORD",
    "SM120_TILE_MONOID_C2_AFFINE_SCAN",
    "SM120_TILE_MONOID_OVERWRITE",
    "ArenaSlotPlan",
    "LoweringTarget",
    "PassBuildPartialOrderAndEffects",
    "PassMatchStereotypicalPatterns",
    "PassPlanTransientArena",
    "PassSelectSm120Lowering",
    "SasserCompileConfig",
    "SasserLoweringReport",
    "ScopedWorkspacePlan",
    "Sm120FlowGraphPlan",
    "UnsupportedSm120OpError",
    "WorkspaceSlotSpec",
    "build_sm120_nic_await_fold_op",
    "build_sm120_nic_publish_op",
    "build_sm120_stream_join_op",
    "build_sm120_tile_await_fold_op",
    "build_sm120_tile_publish_op",
    "compile_fx_cuda_sass",
    "emit_sm120_recurrent_carry_ptx",
    "lift_fx_to_mesh_ir",
    "lower_flow_schedule_to_sm120_graph_ops",
    "lower_fx_graph_to_sm120_sass",
    "pack_sm120_tile_flags",
    "pack_sm120_tile_fold_op_flags",
    "pack_sm120_tile_publish_op_flags",
    "run_sm120_ir_pipeline",
]
