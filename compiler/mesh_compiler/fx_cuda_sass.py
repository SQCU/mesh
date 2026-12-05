# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct PyTorch FX Graph -> MeshIRGraph -> SM120 (sm_120a) Literal-SASS Lowering Backend.

Peer to ``mesh_compiler.fx_metal``: shares ``MeshIRGraph``, ``IRValue``, ``IRNode``,
``StorageCodec``, ``ExecCodomain``, ``DataDomain``, and composable ``numerics_ir`` passes,
targeting SM120 whole-graph execution (``CompiledSM120MeshGraph`` / ``sm120_graph_exec.cu``)
plus multi-stream flow-schedule lowering via ``wave_arena_ir``.

Zero PyTorch Inductor involvement and zero ``os.environ`` side channels.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
from torch import fx

from . import sm120_runtime as _sm120_runtime  # noqa: F401
from .abi_schema import (
    SM120_GRAPH_OP_NIC_AWAIT_FOLD,
    SM120_GRAPH_OP_NIC_PUBLISH,
    SM120_GRAPH_OP_STREAM_JOIN,
    SM120_GRAPH_OP_TILE_AWAIT_FOLD,
    SM120_GRAPH_OP_TILE_PUBLISH,
    SM120_TILE_CODEC_BF16,
    SM120_TILE_CODEC_HAD6_PK,
    SM120_TILE_CODEC_HAD8,
    SM120_TILE_CODEC_RAW_U8,
    SM120_TILE_FLAG_C2_DIAG_GAIN,
    SM120_TILE_FLAG_C2_LOCAL_LEFT,
    SM120_TILE_FLAG_LSE_BASE_E,
    SM120_TILE_FLAG_SKIP_FWHT,
    SM120_TILE_IDX_CONTIG,
    SM120_TILE_IDX_GATHER,
    SM120_TILE_IDX_SCATTER,
    SM120_TILE_MONOID_C0_ADD,
    SM120_TILE_MONOID_C0_MAX,
    SM120_TILE_MONOID_C0_MIN,
    SM120_TILE_MONOID_C1_ONLINE_LSE,
    SM120_TILE_MONOID_C1_ONLINE_SOFTMAX,
    SM120_TILE_MONOID_C1_WELFORD,
    SM120_TILE_MONOID_C2_AFFINE_SCAN,
    SM120_TILE_MONOID_OVERWRITE,
    TileMonoidOp,
    is_tile_multiple,
    pack_sm120_tile_flags,
    pack_sm120_tile_fold_op_flags,
    pack_sm120_tile_publish_op_flags,
    resolve_tile_index_mode,
    resolve_tile_monoid_op,
    resolve_tile_wire_codec,
)
from .fx_lower import (
    FX_OP_OPAQUE_USE as SM120_OP_OPAQUE_USE,
    MG_OP_DRAFT_GATHER_GQA_BWD,
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_LM_HEAD_TOPK_CE_BWD,
    MG_OP_OPT_ADAMW,
    MG_OP_OPT_MUON_NS,
    is_potentially_mutating as _is_potentially_mutating,
    lift_fx_to_mesh_ir as _lift_fx_to_mesh_ir_canonical,
    lower_fx_to_mesh_ir,
    target_name as _target_name,
)
from .hardware_model import RTX_5090_NODE
from .numerics_ir import (
    MG_BUF_TRANSIENT,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_EW_ADD,
    MG_OP_BLOCK_SPLIT_PACK,
    MG_OP_ELEMENTWISE,
    MG_OP_LINEAR,
    MG_OP_RECURRENT_CARRY_STEP,
    MG_OP_RMS_NORM,
    MG_OP_WCODEC_LINEAR,
    SM120_RTX5090_REGISTRY,
    AS5KernelSpec,
    EquivalenceWitness,
    ExecCodomain,
    IRNode,
    LoweringCertificate,
    MemScope,
    MeshIRGraph,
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
from .sm120_runtime import is_sm120_cuda_device, preload_sm120_kernels
from .tile_monoid_ir import SM120_TILE_ALGEBRA
from .wave_arena_ir import (
    BufferLifetime,
    WaveArenaPlan,
    WaveSlabLifetime,
    pass_allocate_wave_arena_slots,
    verify_wave_slab_safety,
)

# SM120-private IR op kinds (non-colliding with native mesh-graph.h opcodes 1..999)
SM120_OP_FUSED_ADD_RMS_NORM = 1001
SM120_OP_SKINNY_GEMV_BF16 = 1002


def _sm120_op_desc(
    op_kind: int,
    flags: int,
    in_slots: list[int],
    out_slots: list[int],
    u: list[int],
) -> dict[str, Any]:
    return {
        "op_kind": op_kind,
        "flags": flags,
        "in_slots": in_slots,
        "out_slots": out_slots,
        "u": u,
        "f": [0.0, 0.0, 0.0, 0.0],
    }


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
    flags = pack_sm120_tile_publish_op_flags(
        wire_codec=wire_codec,
        index_mode=index_mode,
        vc_id=vc_id,
        tile_flags=tile_flags,
        stream_lane=stream_lane,
        explicit_join=explicit_join,
    )
    return _sm120_op_desc(
        SM120_GRAPH_OP_TILE_PUBLISH,
        flags,
        [
            int(src_slot), int(row_indices_slot), int(dev_row_count_slot),
            int(dev_seq_slot), int(dev_done_slot), int(aux_src_slot), -1, -1,
        ],
        [int(local_dst_slot), int(peer_dst_slot), int(peer_flag_slot), int(aux_peer_dst_slot)],
        [int(num_rows), int(row_elems), int(src_row_limit), int(aux_bytes), 0, 0, 0, 0],
    )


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
    flags = pack_sm120_tile_fold_op_flags(
        wire_codec=wire_codec,
        index_mode=index_mode,
        monoid_op=monoid_op,
        vc_id=vc_id,
        tile_flags=tile_flags,
        stream_lane=stream_lane,
        explicit_join=explicit_join,
    )
    return _sm120_op_desc(
        SM120_GRAPH_OP_TILE_AWAIT_FOLD,
        flags,
        [
            int(local_src_slot), int(peer_src_slot), int(local_aux_slot),
            int(peer_aux_slot), int(row_indices_slot), int(local_flag_slot),
            int(dev_seq_slot), -1,
        ],
        [int(out_slot), int(out_aux_slot), -1, -1],
        [int(num_rows), int(row_elems), 0, 0, 0, 0, 0, 0],
    )


def _build_sm120_nic_op(
    op_kind: int,
    *,
    local_src_slot: int,
    local_aux_slot: int,
    row_indices_slot: int,
    nic_handle_slot: int,
    out0_slot: int,
    out1_slot: int,
    num_rows: int,
    row_elems: int,
    aux_row_bytes: int,
    rail_idx: int,
    nic_handle_ptr: int,
    wire_codec: int,
    index_mode: int,
    monoid_op: int,
    vc_id: int,
    tile_flags: int,
    stream_lane: int,
    explicit_join: bool,
) -> dict[str, Any]:
    flags = pack_sm120_tile_fold_op_flags(
        wire_codec=wire_codec,
        index_mode=index_mode,
        monoid_op=monoid_op,
        vc_id=vc_id,
        tile_flags=tile_flags,
        stream_lane=stream_lane,
        explicit_join=explicit_join,
    )
    return _sm120_op_desc(
        op_kind,
        flags,
        [int(local_src_slot), int(local_aux_slot), int(row_indices_slot), int(nic_handle_slot), -1, -1, -1, -1],
        [int(out0_slot), int(out1_slot), -1, -1],
        [int(num_rows), int(row_elems), int(aux_row_bytes), int(rail_idx), int(nic_handle_ptr), 0, 0, 0],
    )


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
    return _build_sm120_nic_op(
        SM120_GRAPH_OP_NIC_PUBLISH,
        local_src_slot=local_src_slot,
        local_aux_slot=local_aux_slot,
        row_indices_slot=row_indices_slot,
        nic_handle_slot=nic_handle_slot,
        out0_slot=local_dst_slot,
        out1_slot=aux_local_dst_slot,
        num_rows=num_rows,
        row_elems=row_elems,
        aux_row_bytes=aux_row_bytes,
        rail_idx=rail_idx,
        nic_handle_ptr=nic_handle_ptr,
        wire_codec=wire_codec,
        index_mode=index_mode,
        monoid_op=monoid_op,
        vc_id=vc_id,
        tile_flags=tile_flags,
        stream_lane=stream_lane,
        explicit_join=explicit_join,
    )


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
    return _build_sm120_nic_op(
        SM120_GRAPH_OP_NIC_AWAIT_FOLD,
        local_src_slot=local_src_slot,
        local_aux_slot=local_aux_slot,
        row_indices_slot=row_indices_slot,
        nic_handle_slot=nic_handle_slot,
        out0_slot=out_slot,
        out1_slot=out_aux_slot,
        num_rows=num_rows,
        row_elems=row_elems,
        aux_row_bytes=aux_row_bytes,
        rail_idx=rail_idx,
        nic_handle_ptr=nic_handle_ptr,
        wire_codec=wire_codec,
        index_mode=index_mode,
        monoid_op=monoid_op,
        vc_id=vc_id,
        tile_flags=tile_flags,
        stream_lane=stream_lane,
        explicit_join=explicit_join,
    )


def build_sm120_stream_join_op(lane_mask: int = 0x7F) -> dict[str, Any]:
    """Build a canonical ``SM120_GRAPH_OP_STREAM_JOIN`` descriptor for aux stream lanes ``1..7``."""
    return _sm120_op_desc(
        SM120_GRAPH_OP_STREAM_JOIN,
        0,
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, -1, -1],
        [int(lane_mask) & 0x7F, 0, 0, 0, 0, 0, 0, 0],
    )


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


def _edge_is_nic_tier(edge: Any, link: Any | None) -> bool:
    from .tile_monoid_ir import TransferMechanism

    if int(edge.src.node_id) != int(edge.dst.node_id):
        return True
    if getattr(edge, "transfer_mechanism", None) in (
        TransferMechanism.HOST_PINNED_SOCKET_RAIL,
        TransferMechanism.RDMA_WRITE_IMM,
        TransferMechanism.TB5_MESH0_RDMA_WRITE,
    ):
        return True
    if link is not None and (
        not link.is_intra_node
        or str(link.transport).lower() in ("tb_ip_rail", "eth_rail", "roce_rdma", "tb5_rdma")
    ):
        return True
    return False


def _edge_peer_mask(edge: Any) -> int:
    if int(edge.src.node_id) != int(edge.dst.node_id):
        return (1 << (int(edge.src.node_id) & 31)) | (1 << (int(edge.dst.node_id) & 31))
    if int(edge.src.device_id) != int(edge.dst.device_id):
        return (1 << (int(edge.src.device_id) & 31)) | (1 << (int(edge.dst.device_id) & 31))
    return 0


def _edge_to_flow_unit(
    edge: Any,
    *,
    unit_id: str,
    chunk_id: int,
    wave: int,
    num_rows: int,
    wire_bytes: int,
    vc_id: int,
    dep_unit_ids: tuple[str, ...],
    link: Any | None,
    nic_rail_map: dict[str, int],
) -> _FlowTransferUnit:
    from .algebra import ALG_C2_INTERVAL

    is_nic = _edge_is_nic_tier(edge, link)
    rail_idx = -1
    if is_nic:
        rail_key = (
            (link.transport if link is not None else "")
            or edge.link_id
            or f"n{edge.src.node_id}_n{edge.dst.node_id}"
        )
        rail_idx = nic_rail_map.setdefault(rail_key, len(nic_rail_map))

    mon_op = int(resolve_tile_monoid_op(edge.monoid_kind, default=TileMonoidOp.OVERWRITE))
    c2_diag = bool((not edge.effective_scalar_gain) and int(edge.alg_class) == ALG_C2_INTERVAL)
    c2_local = bool(edge.operand_order == "local_left")
    pub_flags = pack_sm120_tile_flags(
        skip_fwht=bool(edge.skip_encode_fwht),
        c2_local_left=c2_local,
        c2_diag_gain=c2_diag,
        monoid_op=mon_op,
    )
    await_flags = pack_sm120_tile_flags(
        skip_fwht=bool(edge.skip_decode_fwht),
        c2_local_left=c2_local,
        c2_diag_gain=c2_diag,
        monoid_op=mon_op,
    )
    return _FlowTransferUnit(
        unit_id=unit_id,
        edge_id=edge.edge_id,
        chunk_id=chunk_id,
        slab_id=unit_id,
        wave=wave,
        tier=int(edge.tier),
        is_nic=is_nic,
        rail_idx=rail_idx,
        num_rows=max(1, int(num_rows)),
        row_elems=max(1, int(edge.row_elems)),
        aux_bytes_per_row=max(0, int(edge.aux_bytes_per_row)),
        wire_bytes=max(64, int(wire_bytes)),
        wire_codec=int(resolve_tile_wire_codec(edge.wire_codec.name)),
        src_index_mode=int(resolve_tile_index_mode(edge.src_index_map.kind.value)),
        dst_index_mode=int(resolve_tile_index_mode(edge.dst_index_map.kind.value)),
        monoid_op=mon_op,
        vc_id=vc_id,
        pub_tile_flags=pub_flags,
        await_tile_flags=await_flags,
        peer_mask=_edge_peer_mask(edge),
        dep_unit_ids=dep_unit_ids,
        src_index_buf=str(edge.src_index_map.index_buf),
        dst_index_buf=str(edge.dst_index_map.index_buf),
    )


def _normalize_flow_schedule_units(schedule: Any) -> list[_FlowTransferUnit]:
    """Normalize any tile_monoid_ir transfer/coflow schedule into wave-ordered transfer units."""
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
            eid, cid = op.edge.edge_id, int(op.token.chunk_id)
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
                for dcid in by_edge_chunks.get(dep, ()):
                    base_w = max(base_w, _compute_wave(dep, dcid, visiting) + 1)
            w = base_w + cid
            for sdep in e.stream_depends_on:
                if sdep in by_edge_chunks:
                    tcid = cid if (sdep, cid) in tok_map else by_edge_chunks[sdep][-1]
                    w = max(w, _compute_wave(sdep, tcid, visiting) + 1)
            visiting.discard(key)
            unit_wave[key] = w
            return w

        for op in pub_ops:
            _compute_wave(op.edge.edge_id, int(op.token.chunk_id), set())

        nic_rail_map: dict[str, int] = {}
        units: list[_FlowTransferUnit] = []
        for op in pub_ops:
            e, tok = op.edge, op.token
            cid = int(tok.chunk_id)
            lk = (
                fabric.link_by_id(e.link_id)
                if (fabric is not None and e.link_id)
                else (fabric.fastest_link(e.src, e.dst) if fabric is not None else fixed_link)
            )
            deps: list[str] = []
            if cid == 0:
                for dep in e.depends_on:
                    deps.extend(tok_map[(dep, dcid)].token_id for dcid in by_edge_chunks.get(dep, ()))
            for sdep in e.stream_depends_on:
                if sdep in by_edge_chunks:
                    tcid = cid if (sdep, cid) in tok_map else by_edge_chunks[sdep][-1]
                    deps.append(tok_map[(sdep, tcid)].token_id)
            units.append(
                _edge_to_flow_unit(
                    e,
                    unit_id=tok.token_id,
                    chunk_id=cid,
                    wave=unit_wave[(e.edge_id, cid)],
                    num_rows=int(tok.row_hi) - int(tok.row_lo),
                    wire_bytes=int(tok.wire_bytes),
                    vc_id=int(tok.vc.vc_id),
                    dep_unit_ids=tuple(deps),
                    link=lk,
                    nic_rail_map=nic_rail_map,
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
            lk_key = e.link_id or f"{e.src.node_id}:{e.src.device_id}->{e.dst.node_id}:{e.dst.device_id}"
            vc_id = vc_counter.get(lk_key, 0)
            vc_counter[lk_key] = vc_id + 1
            units.append(
                _edge_to_flow_unit(
                    e,
                    unit_id=e.edge_id,
                    chunk_id=0,
                    wave=edge_wave[e.edge_id],
                    num_rows=int(e.num_rows),
                    wire_bytes=int(e.wire_bytes),
                    vc_id=vc_id,
                    dep_unit_ids=tuple(d for d in (e.depends_on + e.stream_depends_on) if d in by_id),
                    link=None,
                    nic_rail_map=nic_rail_map,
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
        start_buckets = sorted({round(float(cf.earliest_start_us), 1) for cf in schedule.coflows})
        bucket_to_wave = {b: idx for idx, b in enumerate(start_buckets)}
        prev_wave_crit_units: dict[int, list[str]] = {}
        units = []
        for idx, cf in enumerate(
            sorted(schedule.coflows, key=lambda g: (g.earliest_start_us, g.priority, g.coflow_id))
        ):
            base_w = bucket_to_wave[round(float(cf.earliest_start_us), 1)]
            n_chunks = max(1, int(cf.recommended_chunks))
            chunk_bytes = max(64, int(math.ceil(max(64, int(cf.wire_bytes)) / n_chunks)))
            row_elems = 256
            num_rows = max(1, int(math.ceil(chunk_bytes / (row_elems * 2))))
            deps_for_w = tuple(prev_wave_crit_units.get(base_w - 1, ())) if base_w > 0 else ()
            is_nic = not is_intra_only
            for c in range(n_chunks):
                uid = f"coflow_{cf.coflow_id}_c{c}"
                w = base_w + c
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
        "Expected FabricTileTransferSchedule, ConcurrentTileTransferSchedule, TileTransferGraph, or CoflowSchedulePlan."
    )


def lower_flow_schedule_to_sm120_graph_ops(
    schedule: Any,
    *,
    arena_plan: Any | None = None,
    slot_map: dict[Any, int] | None = None,
    max_aux_lanes: int = 7,
) -> Sm120FlowGraphPlan:
    """Lower a coflow / dependent-flow systolic schedule into SM120 multi-stream CUDA-Graph ops.

    Delegates crossing-slab allocation & verification to ``wave_arena_ir``.
    """
    lanes_cap = max(1, min(7, int(max_aux_lanes)))
    smap = dict(slot_map) if slot_map is not None else {}
    units = _normalize_flow_schedule_units(schedule)

    if not units:
        empty_plan = (
            arena_plan if arena_plan is not None else WaveArenaPlan((), (), 0, 0, 0, 0, ())
        )
        return Sm120FlowGraphPlan(
            ops=(), arena_plan=empty_plan, slab_lifetimes=(), op_wave_ids=(), op_lanes=(),
            op_slab_indices=(), num_waves=0, num_intra_ops=0, num_nic_ops=0,
            num_stream_joins=0, used_aux_lanes=(), join_masks=(), slab_safety_verified=True,
        )

    slab_lifetimes = [
        WaveSlabLifetime(
            slab_id=u.slab_id,
            size_bytes=max(64, int(u.wire_bytes)),
            publish_wave=int(u.wave),
            max_peer_retire_wave=int(u.wave) + (2 if (u.is_nic or u.peer_mask != 0) else 1),
            vc_id=int(u.vc_id),
            peer_mask=int(u.peer_mask),
        )
        for u in units
    ]

    if arena_plan is None:
        eff_arena_plan = pass_allocate_wave_arena_slots((), slab_lifetimes, retire_guard_waves=1)
    else:
        eff_arena_plan = arena_plan
        existing_ids = {s.slab_id for s in eff_arena_plan.slab_slots}
        missing_ids = [lt.slab_id for lt in slab_lifetimes if lt.slab_id not in existing_ids]
        if missing_ids:
            raise RuntimeError(f"Wave slab safety check failed: arena_plan missing slabs {missing_ids}")

    is_safe, errs = verify_wave_slab_safety(eff_arena_plan, (), slab_lifetimes, retire_guard_waves=1)
    if not is_safe:
        raise RuntimeError(f"Wave slab safety check failed: {'; '.join(errs)}")

    slab_idx_by_id = {s.slab_id: int(s.physical_slab_idx) for s in eff_arena_plan.slab_slots}

    raw_waves_map: dict[int, list[_FlowTransferUnit]] = {}
    for u in units:
        raw_waves_map.setdefault(u.wave, []).append(u)
    exec_waves: list[tuple[int, list[_FlowTransferUnit]]] = []
    for rw in sorted(raw_waves_map):
        w_list = raw_waves_map[rw]
        for start in range(0, len(w_list), lanes_cap):
            exec_waves.append((len(exec_waves), w_list[start : start + lanes_cap]))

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
        dep_lanes_mask = 0
        for u in wave_units:
            for dep_id in u.dep_unit_ids:
                dl = unjoined_unit_lanes.get(dep_id)
                if dl is not None and dl > 0:
                    dep_lanes_mask |= 1 << (dl - 1)

        if dep_lanes_mask != 0:
            jmask = (
                active_lanes_mask
                if (active_lanes_mask & dep_lanes_mask) == active_lanes_mask
                else dep_lanes_mask
            ) & 0x7F
            if jmask != 0:
                ops.append(build_sm120_stream_join_op(jmask))
                op_wave_ids.append(w)
                op_lanes.append(0)
                op_slab_indices.append(-1)
                join_masks.append(jmask)
                active_lanes_mask &= ~jmask
                unjoined_unit_lanes = {
                    uid: ln for uid, ln in unjoined_unit_lanes.items() if ((1 << (ln - 1)) & jmask) == 0
                }

        wave_used_lanes: set[int] = set()
        next_rr = 0
        for u in wave_units:
            pref = edge_preferred_lane.get(u.edge_id)
            if pref is not None and pref not in wave_used_lanes and 1 <= pref <= lanes_cap:
                lane = pref
            else:
                lane = next((c for c in range(1, lanes_cap + 1) if c not in wave_used_lanes), 0)
                if lane == 0:
                    lane = (next_rr % lanes_cap) + 1
                    next_rr += 1
            wave_used_lanes.add(lane)
            edge_preferred_lane[u.edge_id] = lane
            unit_lane[u.unit_id] = lane
            used_lanes_set.add(lane)

        wave_pub_records: list[tuple[dict[str, Any], int, int]] = []
        wave_await_records: list[tuple[dict[str, Any], int, int, str]] = []
        for u in wave_units:
            lane = unit_lane[u.unit_id]
            phys_slab = slab_idx_by_id.get(u.slab_id, slab_idx_by_id.get(u.edge_id, 0))
            src_slot = _resolve_slot(((u.edge_id, "src"), f"{u.edge_id}:src", u.edge_id), phys_slab)
            peer_dst_slot = _resolve_slot(((u.edge_id, "peer_dst"), f"slab_{phys_slab}", "peer_dst"), 100 + phys_slab)
            peer_src_slot = _resolve_slot(((u.edge_id, "peer_src"), f"slab_{phys_slab}", "peer_src"), 100 + phys_slab)
            out_slot = _resolve_slot(((u.edge_id, "out"), f"{u.edge_id}:out", "out"), 200 + phys_slab)
            local_src_slot = _resolve_slot(((u.edge_id, "local_src"), f"{u.edge_id}:local_src"), src_slot)
            src_idx_slot = _resolve_slot((u.src_index_buf,), -1) if u.src_index_buf else -1
            dst_idx_slot = _resolve_slot((u.dst_index_buf,), -1) if u.dst_index_buf else -1
            nic_handle_slot = _resolve_slot(((u.edge_id, "nic_handle"), "nic_handle"), -1)
            nic_handle_ptr = int(smap.get("nic_handle_ptr", 0))

            if u.is_nic:
                pub_op = build_sm120_nic_publish_op(
                    local_src_slot=src_slot, num_rows=u.num_rows, row_elems=u.row_elems,
                    nic_handle_slot=nic_handle_slot, nic_handle_ptr=nic_handle_ptr,
                    row_indices_slot=src_idx_slot, local_dst_slot=peer_dst_slot,
                    aux_row_bytes=u.aux_bytes_per_row, wire_codec=u.wire_codec,
                    index_mode=u.src_index_mode, monoid_op=u.monoid_op, vc_id=u.vc_id,
                    rail_idx=u.rail_idx, tile_flags=u.pub_tile_flags, stream_lane=lane,
                )
                await_op = build_sm120_nic_await_fold_op(
                    out_slot=out_slot, num_rows=u.num_rows, row_elems=u.row_elems,
                    nic_handle_slot=nic_handle_slot, nic_handle_ptr=nic_handle_ptr,
                    local_src_slot=local_src_slot, row_indices_slot=dst_idx_slot,
                    aux_row_bytes=u.aux_bytes_per_row, wire_codec=u.wire_codec,
                    index_mode=u.dst_index_mode, monoid_op=u.monoid_op, vc_id=u.vc_id,
                    rail_idx=u.rail_idx, tile_flags=u.await_tile_flags, stream_lane=lane,
                )
                num_nic_ops += 2
            else:
                pub_op = build_sm120_tile_publish_op(
                    src_slot=src_slot, peer_dst_slot=peer_dst_slot,
                    num_rows=u.num_rows, row_elems=u.row_elems,
                    row_indices_slot=src_idx_slot, aux_bytes=u.aux_bytes_per_row,
                    wire_codec=u.wire_codec, index_mode=u.src_index_mode, vc_id=u.vc_id,
                    tile_flags=u.pub_tile_flags, stream_lane=lane,
                )
                await_op = build_sm120_tile_await_fold_op(
                    out_slot=out_slot, peer_src_slot=peer_src_slot,
                    num_rows=u.num_rows, row_elems=u.row_elems,
                    local_src_slot=local_src_slot, row_indices_slot=dst_idx_slot,
                    wire_codec=u.wire_codec, index_mode=u.dst_index_mode,
                    monoid_op=u.monoid_op, vc_id=u.vc_id,
                    tile_flags=u.await_tile_flags, stream_lane=lane,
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


_DRAFT_GQA_KINDS: frozenset[int] = frozenset({
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_DRAFT_GATHER_GQA_BWD,
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
})

_DRAFT_CERT_RULES: dict[int, tuple[str, str]] = {
    MG_OP_DRAFT_GATHER_GQA_FWD: ("sm120_draft_gqa_mma_op_115", "bf16_mma_fp32_accum"),
    MG_OP_DRAFT_GATHER_GQA_BWD: ("sm120_draft_gqa_mma_op_116", "bf16_mma_fp32_accum"),
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX: ("sm120_draft_gqa_mma_op_118", "bf16_mma_fp32_accum"),
    MG_OP_LM_HEAD_TOPK_CE_BWD: ("sm120_lm_head_topk_ce_l2_1pass_mma", "bf16_mma_fp32_online_lse"),
    MG_OP_OPT_ADAMW: ("sm120_fused_adamw_u4_single_launch", "fp32_decoupled_adamw"),
    MG_OP_OPT_MUON_NS: ("sm120_fused_muon_ns_bf16_fp8_mma", "bf16_fp8_mma_polar_express_ns"),
}

_SM120_LOWERABLE_CANDIDATE_KINDS: frozenset[int] = frozenset({
    SM120_OP_FUSED_ADD_RMS_NORM,
    SM120_OP_SKINNY_GEMV_BF16,
    *_DRAFT_CERT_RULES.keys(),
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
class SasserLoweringReport:
    """Structured telemetry returned by SM120 FX lowering."""

    fx_nodes_before: int
    fx_nodes_after: int
    ir_nodes: int
    matched_add_rmsnorm: int = 0
    matched_skinny_gemv: int = 0
    pass_log: tuple[str, ...] = ()
    arena_plan: WaveArenaPlan | None = None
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
    whole_graph_compiled: bool = False
    whole_graph_num_ops: int = 0
    whole_graph_arena_bytes: int = 0
    whole_graph_fallback_reason: str | None = None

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


def lift_fx_to_mesh_ir(graph: fx.Graph) -> tuple[MeshIRGraph, dict[str, fx.Node]]:
    """Lift a PyTorch FX Graph directly into ``MeshIRGraph`` via canonical ``fx_lower``."""
    return _lift_fx_to_mesh_ir_canonical(
        graph,
        opaque_op_kind=SM120_OP_OPAQUE_USE,
        fuse_gated_ffn=False,
    )


_TILE_PROP_ATTR_KEYS: tuple[str, ...] = (
    "tile_factorization",
    "tile_valid_extent",
    "tile_aligned_extent",
    "tile_pad_slice_cancelled",
    "tile_pad_bisim_witness",
    "tile_pad_propagated",
)


def _propagate_tile_attrs(dst: IRNode, *srcs: IRNode | None) -> None:
    for src in srcs:
        if src is not None:
            for key in _TILE_PROP_ATTR_KEYS:
                if key in src.attrs and key not in dst.attrs:
                    dst.attrs[key] = src.attrs[key]


def _is_sm120_tile_aligned(dim: int, node: IRNode | None = None, *, allow_zero: bool = False) -> bool:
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

        if self.config.enable_fused_add_rmsnorm:
            for i, node in enumerate(graph.nodes):
                if i in removed or node.kind != MG_OP_ELEMENTWISE or int(node.u[1]) != MG_EW_ADD:
                    continue
                add_out = node.outputs[0]
                if add_out is None:
                    continue
                norm_cands = sorted(
                    u
                    for u in graph.users_of(add_out)
                    if u not in removed
                    and graph.nodes[u].kind == MG_OP_RMS_NORM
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

        if self.config.enable_skinny_gemv:
            for i, node in enumerate(graph.nodes):
                if i in removed or node.kind != MG_OP_LINEAR:
                    continue
                m, n_out, k_in = int(node.u[0]), int(node.u[1]), int(node.u[2])
                m_ok = (1 <= m <= self.config.max_skinny_gemv_m) or (
                    m == -1 and self.config.allow_symbolic_batch and self.config.max_skinny_gemv_m >= 4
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
            graph.nodes = [replacements.get(i, n) for i, n in enumerate(graph.nodes) if i not in removed]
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
        for idx, node in enumerate(graph.nodes):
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
                node.attrs["predicted_us"] = round(bf16_spec.linear_time_us(m if m > 0 else 1, n_out, k_in), 3)
                m_ok = (1 <= m <= self.config.max_skinny_gemv_m) or (
                    m == -1 and self.config.allow_symbolic_batch and self.config.max_skinny_gemv_m >= 4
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
            elif node.kind in _DRAFT_CERT_RULES:
                d_head = int(node.u[4]) if len(node.u) > 4 else 0
                d_ok = (node.kind not in _DRAFT_GQA_KINDS) or (d_head in (0, 64, 128, 256, 512))
                if self.config.enable_sm120_draft_kernels and d_ok:
                    rule_name, cast_pt = _DRAFT_CERT_RULES[node.kind]
                    node.attrs["lowering_target"] = LoweringTarget.SM120_CERTIFIED_TC_CUDA
                    node.attrs["backend"] = "sm120_backend"
                    node.attrs.pop("rejection_reason", None)
                    node.cert = LoweringCertificate(
                        node_idx=idx,
                        workspace_scope_id="sm120_draft_arena",
                        witnesses=(
                            EquivalenceWitness(
                                kind="bounded_rounding",
                                rule=rule_name,
                                achieved_snr_db=0.0,
                                cast_points=(cast_pt,),
                            ),
                        ),
                    )
                    selected += 1
                else:
                    node.attrs["lowering_target"] = LoweringTarget.REJECTED
                    node.attrs["rejection_reason"] = (
                        f"sm120_draft_op(kind={int(node.kind)}) ineligible "
                        f"(enabled={self.config.enable_sm120_draft_kernels}, d_head={d_head})"
                    )
                    rejected += 1
            else:
                node.attrs.setdefault("lowering_target", LoweringTarget.REJECTED)
                if node.attrs["lowering_target"] == LoweringTarget.REJECTED:
                    node.attrs.setdefault(
                        "rejection_reason", f"no_sm120_lowering_rule_for_kind={int(node.kind)}"
                    )

        graph.pass_log.append(f"PassSelectSm120Lowering(selected={selected}, rejected={rejected})")
        return selected


def _plan_wave_arena_for_ir_graph(graph: MeshIRGraph, *, align: int = 256) -> WaveArenaPlan:
    """Delegate transient arena allocation straight to ``wave_arena_ir.pass_allocate_wave_arena_slots``."""
    first_def: dict[str, int] = {}
    last_use: dict[str, int] = {}
    escaped: set[str] = {
        nm for nm, v in graph.values.items() if v.is_persistent and v.buf_kind != MG_BUF_WEIGHT
    }
    for idx, node in enumerate(graph.nodes):
        if node.attrs.get("is_graph_output"):
            for inp in node.inputs:
                if inp is not None:
                    escaped.add(inp)
                    escaped.add(graph._root_buffer_name(inp))
        for out_nm in (*node.outputs, *node.effects.writes):
            if out_nm is not None and out_nm not in first_def:
                first_def[out_nm] = idx
                last_use[out_nm] = idx
        for inp_nm in (*node.inputs, *node.effects.reads, *node.effects.mutates):
            if inp_nm is None:
                continue
            if inp_nm not in first_def:
                escaped.add(inp_nm)
            else:
                last_use[inp_nm] = idx

    lifetimes: list[BufferLifetime] = []
    for nm, val in graph.values.items():
        if (
            val.buf_kind != MG_BUF_TRANSIENT
            or val.is_persistent
            or val.alias_of is not None
            or val.nbytes <= 0
            or nm in escaped
            or nm not in first_def
            or val.mem_scope in (MemScope.KV_POOL, MemScope.DEVICE_EPOCH_STATE)
        ):
            continue
        lifetimes.append(
            BufferLifetime(
                buf_id=nm,
                size_bytes=int(val.nbytes),
                def_step=first_def[nm],
                last_use_step=max(first_def[nm], last_use.get(nm, first_def[nm])),
                align_bytes=max(1, int(align)),
            )
        )
    plan = pass_allocate_wave_arena_slots(lifetimes)
    for slot in plan.buffer_slots:
        if slot.buf_id in graph.values:
            graph.values[slot.buf_id].buf_id = int(slot.slot_index)
    graph.pass_log.append(
        f"pass_allocate_wave_arena_slots(buffers={len(plan.buffer_slots)}, "
        f"raw={plan.unaliased_activation_bytes}, peak={plan.peak_activation_bytes})"
    )
    return plan


def run_sm120_ir_pipeline(
    graph: MeshIRGraph,
    config: SasserCompileConfig | None = None,
) -> tuple[MeshIRGraph, WaveArenaPlan]:
    """Execute the feed-forward SM120 IR pass pipeline with canonical ``wave_arena_ir`` packing."""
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
    arena_plan = _plan_wave_arena_for_ir_graph(graph)
    return graph, arena_plan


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
    start_idx, norm_idx = order[earliest_src], order[norm_fx]
    if start_idx >= norm_idx or add_fx in fused_inputs or earliest_src in fused_inputs:
        return False
    add_val = add_fx.meta.get("val")
    if isinstance(add_val, torch.Tensor):
        try:
            if not bool(add_val.is_contiguous()):
                return False
        except (RuntimeError, TypeError):
            return False
    if any(order[inp] >= norm_idx for inp in fused_inputs):
        return False
    if any(_is_potentially_mutating(graph_nodes[i]) for i in range(start_idx + 1, norm_idx)):
        return False
    return all(order[u] > norm_idx for u in add_fx.users if u is not norm_fx)


def _resolve_draft_sasser_target(kind: int) -> Any:
    return {
        MG_OP_DRAFT_GATHER_GQA_FWD: torch.ops.vllm_sasser.draft_gather_gqa_fwd.default,
        MG_OP_DRAFT_GATHER_GQA_BWD: torch.ops.vllm_sasser.draft_gather_gqa_bwd.default,
        MG_OP_DRAFT_GATHER_GQA_BWD_CTX: torch.ops.vllm_sasser.draft_gather_gqa_bwd_ctx.default,
        MG_OP_OPT_ADAMW: torch.ops.vllm_sasser.opt_adamw_step.default,
        MG_OP_OPT_MUON_NS: torch.ops.vllm_sasser.opt_muon_ns_step.default,
        MG_OP_LM_HEAD_TOPK_CE_BWD: torch.ops.vllm_sasser.lm_head_topk_ce_bwd.default,
    }[kind]


def lower_fx_graph_to_sm120_sass(
    graph: fx.Graph,
    config: SasserCompileConfig | None = None,
) -> SasserLoweringReport:
    """Lift ``fx.Graph`` -> ``MeshIRGraph``, run SM120 passes, and rewrite matched subgraphs safely."""
    cfg = config or SasserCompileConfig()
    fx_before = len(list(graph.nodes))

    ir_graph, fx_map = lift_fx_to_mesh_ir(graph)
    ir_graph, arena_plan = run_sm120_ir_pipeline(ir_graph, cfg)

    live_fx: dict[str, fx.Node] = dict(fx_map)
    matched_add_rms = 0
    matched_gemv = 0
    matched_recurrent_carry = 0
    matched_fwht_pack = 0
    matched_wcodec_blk64 = 0
    matched_draft_ops = 0
    replaced_nodes: list[fx.Node] = []

    for ir_node in ir_graph.nodes:
        if (
            cfg.enable_sm120_draft_kernels
            and ir_node.kind in _DRAFT_CERT_RULES
            and ir_node.attrs.get("lowering_target") == LoweringTarget.SM120_CERTIFIED_TC_CUDA
        ):
            fx_n = fx_map.get(str(ir_node.attrs.get("fx_node")))
            if fx_n is not None and fx_n.graph is graph:
                from . import sm120_backend as _sm120_backend  # noqa: F401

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
                        _resolve_draft_sasser_target(ir_node.kind),
                        args=new_args,
                        kwargs=new_kwargs,
                    )
                    if "val" in fx_n.meta:
                        bound_call.meta["val"] = fx_n.meta["val"]
                    bound_call.meta["sm120_dispatch"] = {
                        "backend": "sm120_backend",
                        "library": "libsm120_contract_ops.so",
                        "op_kind": int(ir_node.kind),
                    }
                fx_n.replace_all_uses_with(bound_call)
                live_fx[fx_n.name] = bound_call
                replaced_nodes.append(fx_n)
                matched_draft_ops += 1
            continue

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
            with graph.inserting_after(x_fx):
                pack_call = graph.call_function(
                    torch.ops.vllm_sasser.fwht64_antithetic_pack_bf16.default,
                    args=(x_fx, walsh_row),
                )
                if "val" in x_fx.meta:
                    pack_call.meta["val"] = x_fx.meta["val"]
            live_fx[str(ir_node.outputs[0])] = pack_call
            matched_fwht_pack += 1
            continue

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
                x_nm, wp_nm = str(ir_node.inputs[0]), str(ir_node.inputs[1])
                if x_nm in live_fx and wp_nm in live_fx:
                    x_fx, wp_fx = live_fx[x_nm], live_fx[wp_nm]
                    ws_fx = live_fx.get(str(ir_node.inputs[2])) if (len(ir_node.inputs) > 2 and ir_node.inputs[2] is not None) else None
                    wm_fx = live_fx.get(str(ir_node.inputs[3])) if (len(ir_node.inputs) > 3 and ir_node.inputs[3] is not None) else None
                    is_res = tname.startswith("mesh::residual_codec_linear")
                    with graph.inserting_before(wc_fx):
                        wc_call = graph.call_function(
                            torch.ops.vllm_sasser.wcodec_blk64_linear.default,
                            args=(
                                x_fx, wp_fx, ws_fx, wm_fx,
                                int(ir_node.u[3]), int(ir_node.u[1]), int(ir_node.u[2]),
                                0.0 if is_res else float(ir_node.f[0]),
                                int(ir_node.attrs.get("antithetic_depth_idx", 0)) & 63,
                                (int(ir_node.u[6]) & 1) != 0,
                            ),
                        )
                        if "val" in wc_fx.meta:
                            wc_call.meta["val"] = wc_fx.meta["val"]
                        final_call = wc_call
                        if is_res and len(ir_node.inputs) >= 8 and ir_node.inputs[6] in live_fx and ir_node.inputs[7] in live_fx:
                            orig_x_fx = live_fx.get(wc_fx.args[0].name, wc_fx.args[0]) if isinstance(wc_fx.args[0], fx.Node) else x_fx
                            zr = graph.call_function(torch.nn.functional.linear, args=(orig_x_fx, live_fx[str(ir_node.inputs[7])]))
                            res_y = graph.call_function(torch.nn.functional.linear, args=(zr, live_fx[str(ir_node.inputs[6])]))
                            final_call = graph.call_function(operator.add, args=(wc_call, res_y))
                            if "val" in wc_fx.meta:
                                final_call.meta["val"] = wc_fx.meta["val"]
                    wc_fx.replace_all_uses_with(final_call)
                    live_fx[wc_name] = final_call
                    replaced_nodes.append(wc_fx)
                    matched_wcodec_blk64 += 1
                    continue

        if cfg.enable_recurrent_carry and ir_node.kind == MG_OP_RECURRENT_CARRY_STEP:
            h_nm = ir_node.inputs[0] if len(ir_node.inputs) > 0 else None
            ci8_nm = ir_node.inputs[1] if len(ir_node.inputs) > 1 else None
            csc_nm = ir_node.inputs[2] if len(ir_node.inputs) > 2 else None
            u_nm = ir_node.inputs[3] if len(ir_node.inputs) > 3 else None
            dec_nm = ir_node.inputs[4] if len(ir_node.inputs) > 4 else None
            out0_nm = ir_node.outputs[0] if ir_node.outputs else None
            if h_nm in live_fx and u_nm in live_fx and out0_nm is not None:
                h_fx, u_fx = live_fx[str(h_nm)], live_fx[str(u_nm)]
                ci8_fx = live_fx.get(str(ci8_nm)) if ci8_nm is not None else None
                csc_fx = live_fx.get(str(csc_nm)) if csc_nm is not None else None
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
        order = {n: idx for idx, n in enumerate(graph_nodes)}

        if ir_node.kind == SM120_OP_FUSED_ADD_RMS_NORM:
            add_name, norm_name = str(ir_node.attrs.get("fx_add_node")), str(ir_node.attrs.get("fx_norm_node"))
            add_fx, norm_fx = fx_map.get(add_name), fx_map.get(norm_name)
            if add_fx is None or norm_fx is None:
                continue
            x_fx, res_fx, w_fx = live_fx[str(ir_node.inputs[0])], live_fx[str(ir_node.inputs[1])], live_fx[str(ir_node.inputs[2])]
            if not _can_safely_fuse_at_norm(
                graph_nodes, order, earliest_src=add_fx, add_fx=add_fx, norm_fx=norm_fx,
                fused_inputs=(x_fx, res_fx, w_fx),
            ):
                continue
            with graph.inserting_before(norm_fx):
                fused_call = graph.call_function(
                    torch.ops.vllm_sasser.fused_add_rmsnorm_bf16.default,
                    args=(x_fx, res_fx, w_fx, float(ir_node.f[0])),
                )
                y_node = graph.call_function(operator.getitem, args=(fused_call, 0))
                res_out_node = graph.call_function(operator.getitem, args=(fused_call, 1))
                y_val, r_val = norm_fx.meta.get("val"), add_fx.meta.get("val")
                if isinstance(y_val, torch.Tensor) and isinstance(r_val, torch.Tensor):
                    fused_call.meta["val"] = (y_val, r_val)
                    y_node.meta["val"] = y_val
                    res_out_node.meta["val"] = r_val
            norm_fx.replace_all_uses_with(y_node)
            add_fx.replace_all_uses_with(res_out_node)
            live_fx[norm_name], live_fx[add_name] = y_node, res_out_node
            replaced_nodes.extend([norm_fx, add_fx])
            matched_add_rms += 1

        elif ir_node.kind == SM120_OP_SKINNY_GEMV_BF16:
            lin_name = str(ir_node.attrs.get("fx_node"))
            lin_fx = fx_map.get(lin_name)
            if lin_fx is None:
                continue
            x_fx, w_fx = live_fx[str(ir_node.inputs[0])], live_fx[str(ir_node.inputs[1])]
            orig_t_fx = (
                lin_fx.args[1]
                if ir_node.attrs.get("via_mm_t") and isinstance(lin_fx.args[1], fx.Node)
                else None
            )
            with graph.inserting_before(lin_fx):
                gemv_call = graph.call_function(
                    torch.ops.vllm_sasser.skinny_gemv_bf16.default, args=(x_fx, w_fx)
                )
                if "val" in lin_fx.meta:
                    gemv_call.meta["val"] = lin_fx.meta["val"]
            lin_fx.replace_all_uses_with(gemv_call)
            live_fx[lin_name] = gemv_call
            replaced_nodes.append(lin_fx)
            if orig_t_fx is not None:
                replaced_nodes.append(orig_t_fx)
            matched_gemv += 1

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

    total_matched = matched_add_rms + matched_gemv + matched_recurrent_carry + matched_fwht_pack + matched_wcodec_blk64
    if cfg.preload_kernels and total_matched > 0 and is_sm120_cuda_device():
        preload_sm120_kernels()

    rejected_reasons: list[str] = []
    for ir_node in ir_graph.nodes:
        if (
            ir_node.kind in _SM120_LOWERABLE_CANDIDATE_KINDS
            and ir_node.attrs.get("lowering_target") == LoweringTarget.REJECTED
        ):
            fx_label = ir_node.attrs.get("fx_node") or ir_node.attrs.get("fx_norm_node") or f"kind={int(ir_node.kind)}"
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
        workspace_scope_id="sm120_wave_arena",
        certificates=tuple(n.cert for n in ir_graph.nodes if n.cert is not None),
        tile_algebra_summary=dict(ir_graph.metadata.get("tile_algebra_stats", {})),
        recurrent_codec_certificate=dict(ir_graph.metadata.get("recurrent_codec_certificate", {})),
        hoisted_fwht_ops=sum(1 for n in ir_graph.nodes if n.attrs.get("hoisted_fwht64")),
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
    gm: fx.GraphModule | Any,
    config: SasserCompileConfig | None = None,
    *,
    use_whole_graph: bool = True,
    require_whole_graph: bool = False,
    use_cuda_graph: bool = False,
    min_snr_db: float = 28.0,
    sample_inputs: Sequence[torch.Tensor] | None = None,
    world_size: int = 1,
    rank: int = 0,
    wire_codec: str = "had6_pk",
    fabric: Any = None,
    participants: Sequence[Any] | None = None,
) -> tuple[Any, SasserLoweringReport]:
    """Compile an FX GraphModule / ExportedProgram / nn.Module to SM120 native execution (fail-closed).

    When ``use_whole_graph=True`` (default), routes directly to the single-call C++/CUDA-Graph
    ``CompiledSM120MeshGraph`` (``sm120_graph_exec.cu``) with zero ``gm.recompile()`` mutation.
    Pass ``use_whole_graph=False`` to explicitly request in-place FX op binding.
    """
    cfg = config or SasserCompileConfig()

    if use_whole_graph:
        from .sm120_backend import CompiledSM120MeshGraph, UnsupportedMeshIROpError

        if cfg.require_sm120_device and not is_sm120_cuda_device():
            raise UnsupportedSm120OpError(
                "SM120 fail-closed compilation rejected: require_sm120_device=True but device is not SM120 CUDA"
            )
        fx_graph: fx.Graph | None = (
            gm.graph
            if isinstance(gm, fx.GraphModule)
            else (gm.graph_module.graph if hasattr(gm, "graph_module") else None)
        )
        fx_count = len(list(fx_graph.nodes)) if fx_graph is not None else 0
        try:
            compiled = CompiledSM120MeshGraph(
                gm,
                min_snr_db=min_snr_db,
                use_cuda_graph=use_cuda_graph,
                sample_inputs=sample_inputs,
                world_size=world_size,
                rank=rank,
                wire_codec=wire_codec,
                fabric=fabric,
                participants=participants,
            )
            report = SasserLoweringReport(
                fx_nodes_before=fx_count,
                fx_nodes_after=fx_count,
                ir_nodes=len(compiled.ir_graph.nodes),
                pass_log=tuple(compiled.ir_passes),
                whole_graph_compiled=True,
                whole_graph_num_ops=int(compiled.num_ops),
                whole_graph_arena_bytes=int(compiled.arena_bytes),
            )
            return compiled, report
        except (UnsupportedMeshIROpError, NotImplementedError, ValueError, TypeError) as exc:
            if require_whole_graph or not isinstance(gm, fx.GraphModule):
                raise UnsupportedSm120OpError(
                    f"SM120 whole-graph compilation failed (zero fallbacks): {exc}"
                ) from exc
            rw_report = lower_fx_graph_to_sm120_sass(gm.graph, config=cfg)
            if cfg.strict_fail_closed and rw_report.rejected_ops > 0:
                reasons = "; ".join(rw_report.rejected_reasons)
                raise UnsupportedSm120OpError(
                    f"SM120 fail-closed compilation rejected {rw_report.rejected_ops} candidate op(s) "
                    f"(zero fallbacks): {reasons}"
                ) from exc
            rw_report.whole_graph_fallback_reason = str(exc)
            gm.recompile()
            return gm, rw_report

    if not isinstance(gm, fx.GraphModule):
        if hasattr(gm, "graph_module") and isinstance(gm.graph_module, fx.GraphModule):
            gm = gm.graph_module
        else:
            raise TypeError(
                f"use_whole_graph=False requires fx.GraphModule or ExportedProgram; got {type(gm).__name__}"
            )
    report = lower_fx_graph_to_sm120_sass(gm.graph, config=cfg)
    if cfg.strict_fail_closed and report.rejected_ops > 0:
        reasons = "; ".join(report.rejected_reasons)
        raise UnsupportedSm120OpError(
            f"SM120 fail-closed compilation rejected {report.rejected_ops} candidate op(s) "
            f"(zero fallbacks): {reasons}"
        )
    gm.recompile()
    return gm, report


def __getattr__(name: str) -> Any:
    if name == "CompiledSM120MeshGraph":
        from .sm120_backend import CompiledSM120MeshGraph

        return CompiledSM120MeshGraph
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    "CompiledSM120MeshGraph",
    "LoweringTarget",
    "PassBuildPartialOrderAndEffects",
    "PassMatchStereotypicalPatterns",
    "PassSelectSm120Lowering",
    "SasserCompileConfig",
    "SasserLoweringReport",
    "Sm120FlowGraphPlan",
    "UnsupportedSm120OpError",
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
    "lower_fx_to_mesh_ir",
    "pack_sm120_tile_flags",
    "pack_sm120_tile_fold_op_flags",
    "pack_sm120_tile_publish_op_flags",
    "run_sm120_ir_pipeline",
]
