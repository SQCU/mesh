# SPDX-License-Identifier: Apache-2.0
"""Thin Metal 4 EP-RDMA & ``TransferEdge`` plan builder over ``abi_schema`` + ``metal_solved_exec``."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .abi_schema import (
    MG_TILE_CODEC_BF16, MG_TILE_CODEC_HAD6_PK, MG_TILE_CODEC_HAD8,
    MG_TILE_FLAG_AUX_WELFORD3, MG_TILE_FLAG_C2_DIAG_GAIN, MG_TILE_FLAG_C2_LOCAL_LEFT,
    MG_TILE_FLAG_LSE_BASE_E, MG_TILE_FLAG_SKIP_FWHT, MG_TILE_IDX_CONTIG,
    MG_TILE_MONOID_C0_ADD, MG_TILE_MONOID_C0_MAX, MG_TILE_MONOID_C0_MIN,
    MgTileAwaitFoldDesc, MgTilePublishDesc, align_up_bytes, validate_positive_int, wire_row_bytes,
)
from .bridge import MeshTransportClient
from .codec_algebra import ATOM_WIRE_BF16
from .numerics_ir import IRNode, IRValue, MG_BUF_ARENA, MG_DTYPE_BF16, MG_OP_EP_RDMA_COMBINE, MG_OP_EP_RDMA_DISPATCH, MeshIRGraph

if TYPE_CHECKING:
    import torch

METAL_EP_TRANSPORT = "mesh0_tb5_rdma"
METAL_EP_BACKEND = "metal_rdma_ep"
METAL_EP_OP_KIND = "moe_ep_rdma"
METAL_CP_OP_KIND = "cp_hier_softmax"
METAL_RDMA_PAGE_BYTES = 16384
SUPPORTED_EP_SIZES: tuple[int, ...] = (2, 4, 8)
_PING_PONG_SLOTS = 2
_SYNC_MODE = "mtl_shared_event_rdma"


class MetalEpRdmaError(RuntimeError):
    """Raised when an invalid Metal EP-RDMA plan or wire descriptor is requested."""


MetalEpRdmaPlanError = MetalEpRdmaError


@dataclass(frozen=True)
class MetalWireCodecSpec:
    name: str
    canonical_id: str
    tile_codec_id: int
    bpe: float
    block_elems: int
    block_bytes: int
    kl_ref: float
    snr_db: float
    lossless: bool

    @property
    def compression_ratio(self) -> float:
        return 16.0 / self.bpe

    @property
    def bytes_per_elem(self) -> float:
        return self.bpe / 8.0


METAL_WIRE_CODEC_SPECS: dict[str, MetalWireCodecSpec] = {
    "bf16": MetalWireCodecSpec("bf16", "bf16", MG_TILE_CODEC_BF16, 16.0, 1, 2, 0.0, 52.0, True),
    "had_int8": MetalWireCodecSpec("had_int8", "had_int8_wire_v1", MG_TILE_CODEC_HAD8, 8.5, 64, 68, 0.00103, 38.0, False),
    "had_int6_pk": MetalWireCodecSpec("had_int6_pk", "had_int6_wire_v1", MG_TILE_CODEC_HAD6_PK, 6.5, 64, 52, 0.00420, 32.5, False),
    "nvfp4_wire_v1": MetalWireCodecSpec("nvfp4_wire_v1", "nvfp4_wire_v1", MG_TILE_CODEC_HAD6_PK, 4.5, 16, 9, 0.00850, 19.5, False),
}
SUPPORTED_WIRE_CODECS: frozenset[str] = frozenset(METAL_WIRE_CODEC_SPECS)
_WIRE_ALIASES: dict[str | int, str] = {
    "bf16": "bf16", "had_int8": "had_int8", "had_int8_wire_v1": "had_int8",
    "had_int6_pk": "had_int6_pk", "had_int6_wire_v1": "had_int6_pk", "nvfp4_wire_v1": "nvfp4_wire_v1",
    MG_TILE_CODEC_BF16: "bf16", MG_TILE_CODEC_HAD8: "had_int8", MG_TILE_CODEC_HAD6_PK: "had_int6_pk",
}


def get_metal_wire_codec_spec(wire_codec: str) -> MetalWireCodecSpec:
    key = _WIRE_ALIASES.get(wire_codec, wire_codec)
    if not isinstance(key, str) or key not in METAL_WIRE_CODEC_SPECS:
        raise MetalEpRdmaError(f"Unsupported wire_codec={wire_codec!r}; expected one of {sorted(SUPPORTED_WIRE_CODECS)}")
    return METAL_WIRE_CODEC_SPECS[key]


@dataclass(frozen=True)
class _MetalArenaLayout:
    dispatch_offset: int
    dispatch_bytes: int
    dispatch_slot_bytes: int
    combine_offset: int
    combine_bytes: int
    combine_slot_bytes: int
    doorbell_offset: int
    doorbell_bytes: int
    total_bytes: int


def _compute_metal_arena_layout(*, max_tokens: int, hidden_dim: int, topk: int, ep_size: int, spec: MetalWireCodecSpec) -> _MetalArenaLayout:
    act_row = wire_row_bytes(hidden_dim, spec.name)
    if spec.name == "nvfp4_wire_v1":
        act_row = max(act_row, (align_up_bytes(hidden_dim, 64) // 64) * 36)
    dispatch_slot = align_up_bytes(max_tokens * (act_row + topk * 12 + 4), METAL_RDMA_PAGE_BYTES)
    dispatch_bytes = _PING_PONG_SLOTS * dispatch_slot
    combine_slot = align_up_bytes(max_tokens * act_row * max(1, ep_size - 1), METAL_RDMA_PAGE_BYTES)
    combine_bytes = _PING_PONG_SLOTS * combine_slot
    doorbell_bytes = METAL_RDMA_PAGE_BYTES
    return _MetalArenaLayout(0, dispatch_bytes, dispatch_slot, dispatch_bytes, combine_bytes, combine_slot, dispatch_bytes + combine_bytes, doorbell_bytes, dispatch_bytes + combine_bytes + doorbell_bytes)


@dataclass(frozen=True)
class MetalEpWorkspaceSummary:
    scope_id: str
    stream_key: str
    total_bytes: int
    layout: _MetalArenaLayout


@dataclass(frozen=True)
class MetalEpRdmaPlan:
    op_kind: str
    target: str
    ep_size: int
    wire_codec: MetalWireCodecSpec
    ir_graph: MeshIRGraph
    workspace_plan: MetalEpWorkspaceSummary

    def verify(self) -> None:
        if self.ep_size not in SUPPORTED_EP_SIZES or self.workspace_plan.total_bytes <= 0:
            raise MetalEpRdmaError(f"Invalid MetalEpRdmaPlan ep_size={self.ep_size} bytes={self.workspace_plan.total_bytes}")


def build_metal_ep_rdma_compiled_plan(
    *, max_tokens: int = 8192, hidden_dim: int = 2816, topk: int = 8, ep_size: int = 2,
    wire_codec: str = "had_int8", scope_id: str = "metal_ep_rdma", stream_key: str = "mesh0_ep", target: str = "metal_m5_ultra",
) -> MetalEpRdmaPlan:
    if isinstance(ep_size, bool) or ep_size not in SUPPORTED_EP_SIZES:
        raise MetalEpRdmaError(f"metal_ep_rdma requires ep_size in {SUPPORTED_EP_SIZES}, got {ep_size!r}")
    spec = get_metal_wire_codec_spec(wire_codec)
    mt, hd, tk = validate_positive_int(max_tokens, "max_tokens"), validate_positive_int(hidden_dim, "hidden_dim"), validate_positive_int(topk, "topk")
    layout = _compute_metal_arena_layout(max_tokens=mt, hidden_dim=hd, topk=tk, ep_size=ep_size, spec=spec)
    nbytes = mt * hd * 2
    values = {
        k: IRValue(k, (mt, hd), MG_DTYPE_BF16, nbytes, buf_kind=MG_BUF_ARENA, codec_expr=ATOM_WIRE_BF16)
        for k in ("x_in", "x_dispatched", "x_combined")
    }
    common = {"collective": True, "ep_size": ep_size, "wire_codec": spec.name, "transport": METAL_EP_TRANSPORT}
    nodes = [
        IRNode(MG_OP_EP_RDMA_DISPATCH, MG_DTYPE_BF16, ["x_in"], ["x_dispatched"], u=[mt, hd, tk, ep_size, 0, 0, 0, 0], attrs={"node_id": "ep_dispatch", "collective_kind": "all_to_all", **common}),
        IRNode(MG_OP_EP_RDMA_COMBINE, MG_DTYPE_BF16, ["x_dispatched"], ["x_combined"], u=[mt, hd, tk, ep_size, 0, 0, 0, 0], attrs={"node_id": "ep_combine", "collective_kind": "all_to_all", **common}),
    ]
    plan = MetalEpRdmaPlan(METAL_EP_OP_KIND, target, ep_size, spec, MeshIRGraph(nodes=nodes, values=values, pass_log=["metal_ep_rdma:build_ep_plan"], metadata=common), MetalEpWorkspaceSummary(scope_id, stream_key, layout.total_bytes, layout))
    plan.verify()
    return plan


def build_metal_hier_softmax_compiled_plan(*, rows: int = 1024, head_dim: int = 128, cp_size: int = 2, wire_codec: str = "had_int8", scope_id: str = "metal_cp_softmax", stream_key: str = "mesh0_cp", target: str = "metal_m5_ultra") -> MetalEpRdmaPlan:
    return build_metal_ep_rdma_compiled_plan(max_tokens=rows, hidden_dim=head_dim, topk=1, ep_size=cp_size, wire_codec=wire_codec, scope_id=scope_id, stream_key=stream_key, target=target)


@dataclass(frozen=True)
class MetalTileVcSlot:
    edge_id: str
    vc_id: int
    ring_slots: int
    src_node: int
    dst_node: int
    wire_codec: str
    wire_bytes: int
    monoid_kind: str
    src_index_mode: str
    dst_index_mode: str
    sync_mode: str
    mtl_event_channel: int


@dataclass(frozen=True)
class MetalTileTransferSchedule:
    transport: str
    world_size: int
    slots: tuple[MetalTileVcSlot, ...]
    max_concurrent_vcs: int
    est_makespan_us: float
    est_exposed_comm_us: float
    verified_deadlock_free: bool


def _build_vc_slots(edges: Sequence[Any], vc_map: dict[str, Any]) -> tuple[tuple[MetalTileVcSlot, ...], int]:
    slots: list[MetalTileVcSlot] = []
    used: set[tuple[str, int]] = set()
    for e in edges:
        if e.edge_id not in vc_map:
            continue
        vc = vc_map[e.edge_id]
        vc_id = int(vc.vc_id)
        used.add((str(getattr(vc, "link_id", "tb5")), vc_id))
        slots.append(MetalTileVcSlot(e.edge_id, vc_id, int(vc.ring_slots), int(e.src.node_id), int(e.dst.node_id), str(e.wire_codec.name), int(e.wire_bytes), str(e.monoid_kind), str(e.src_index_map.kind.value), str(e.dst_index_map.kind.value), _SYNC_MODE, vc_id))
    return tuple(slots), len(used)


def schedule_metal_tile_transfers(edges: Sequence[Any], *, world_size: int = 2, link: Any | None = None, ring_slots: int = 2) -> MetalTileTransferSchedule:
    from .tile_monoid_ir import TB5_MESH0_RDMA_LINK, pass_schedule_concurrent_tile_transfers, verify_concurrent_tile_transfers
    sched = pass_schedule_concurrent_tile_transfers(tuple(edges), TB5_MESH0_RDMA_LINK if link is None else link, ring_slots=int(ring_slots))
    verify_concurrent_tile_transfers(sched)
    slots, n_vcs = _build_vc_slots(edges, dict(sched.vc_assignments))
    return MetalTileTransferSchedule(METAL_EP_TRANSPORT, int(world_size), slots, n_vcs, float(sched.est_makespan_us), float(sched.est_exposed_comm_us), True)


def schedule_metal_fabric_transfers(edges: Sequence[Any], fabric: Any, *, world_size: int = 4, ring_slots: int = 2) -> MetalTileTransferSchedule:
    from .tile_monoid_ir import pass_schedule_fabric_tile_transfers
    sched = pass_schedule_fabric_tile_transfers(tuple(edges), fabric, ring_slots=int(ring_slots))
    slots, n_vcs = _build_vc_slots(edges, dict(sched.vc_assignments))
    return MetalTileTransferSchedule(METAL_EP_TRANSPORT, int(world_size), slots, n_vcs, float(sched.est_makespan_us), float(sched.est_exposed_comm_us), True)


def metal_tile_wire_bytes(num_rows: int, row_elems: int, wire_codec: str | int) -> int:
    spec = get_metal_wire_codec_spec(_WIRE_ALIASES.get(wire_codec, str(wire_codec)))
    return int(num_rows) * wire_row_bytes(int(row_elems), spec.name)


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(t.data_ptr())) if t is not None else ctypes.c_void_p(0)


def make_metal_tile_publish_desc(
    src: torch.Tensor, peer_wire: torch.Tensor, *, wire_codec: str | int = MG_TILE_CODEC_BF16,
    index_mode: int = MG_TILE_IDX_CONTIG, aux_src: torch.Tensor | None = None, aux_peer: torch.Tensor | None = None,
    row_indices: torch.Tensor | None = None, num_rows: int | None = None, vc_id: int = 0, ring_slot: int = 0,
    seq_val: int = 1, skip_fwht: bool = False, c2_diag_gain: bool = False, welford_aux: bool = False, flags: int = 0,
) -> MgTilePublishDesc:
    spec = get_metal_wire_codec_spec(_WIRE_ALIASES.get(wire_codec, str(wire_codec)))
    eff_rows = int(src.shape[0]) if num_rows is None else int(num_rows)
    row_elems = int(src.shape[-1]) if src.ndim >= 2 else int(src.numel() // max(1, eff_rows))
    eff_flags = int(flags) | (MG_TILE_FLAG_C2_DIAG_GAIN if c2_diag_gain else 0) | (MG_TILE_FLAG_AUX_WELFORD3 if welford_aux else 0)
    eff_flags = (eff_flags & ~MG_TILE_FLAG_SKIP_FWHT) if (eff_flags & MG_TILE_FLAG_C2_DIAG_GAIN) else (eff_flags | (MG_TILE_FLAG_SKIP_FWHT if skip_fwht else 0))
    return MgTilePublishDesc(src=_ptr(src), peer_wire=_ptr(peer_wire), aux_src=_ptr(aux_src), aux_peer=_ptr(aux_peer), row_indices=_ptr(row_indices), num_rows=eff_rows, row_elems=row_elems, wire_codec=spec.tile_codec_id, index_mode=int(index_mode), vc_id=int(vc_id), ring_slot=int(ring_slot), seq_val=int(seq_val), flags=eff_flags)


def make_metal_tile_await_fold_desc(
    out: torch.Tensor, peer_wire: torch.Tensor, *, local_src: torch.Tensor | None = None,
    local_aux: torch.Tensor | None = None, peer_aux: torch.Tensor | None = None, out_aux: torch.Tensor | None = None,
    row_indices: torch.Tensor | None = None, num_rows: int | None = None, row_elems: int | None = None,
    wire_codec: str | int = MG_TILE_CODEC_BF16, index_mode: int = MG_TILE_IDX_CONTIG, monoid_op: int = MG_TILE_MONOID_C0_ADD,
    vc_id: int = 0, ring_slot: int = 0, seq_val: int = 1, lse_base_e: bool = False, skip_fwht: bool = False,
    c2_local_left: bool = False, c2_diag_gain: bool = False, flags: int = 0,
) -> MgTileAwaitFoldDesc:
    spec = get_metal_wire_codec_spec(_WIRE_ALIASES.get(wire_codec, str(wire_codec)))
    ref = local_src if local_src is not None else out
    eff_rows = int(ref.shape[0]) if num_rows is None else int(num_rows)
    eff_cols = (int(ref.shape[-1]) if ref.ndim >= 2 else int(ref.numel() // max(1, eff_rows))) if row_elems is None else int(row_elems)
    eff_flags = int(flags) | (MG_TILE_FLAG_LSE_BASE_E if lse_base_e else 0) | (MG_TILE_FLAG_SKIP_FWHT if skip_fwht else 0) | (MG_TILE_FLAG_C2_LOCAL_LEFT if c2_local_left else 0) | (MG_TILE_FLAG_C2_DIAG_GAIN if c2_diag_gain else 0)
    if (eff_flags & MG_TILE_FLAG_C2_DIAG_GAIN) or int(monoid_op) in (MG_TILE_MONOID_C0_MAX, MG_TILE_MONOID_C0_MIN):
        eff_flags &= ~MG_TILE_FLAG_SKIP_FWHT
    return MgTileAwaitFoldDesc(out=_ptr(out), local_src=_ptr(local_src), peer_wire=_ptr(peer_wire), local_aux=_ptr(local_aux), peer_aux=_ptr(peer_aux), out_aux=_ptr(out_aux), row_indices=_ptr(row_indices), num_rows=eff_rows, row_elems=eff_cols, wire_codec=spec.tile_codec_id, index_mode=int(index_mode), monoid_op=int(monoid_op), vc_id=int(vc_id), ring_slot=int(ring_slot), seq_val=int(seq_val), flags=eff_flags)


class MetalTileTransferRuntime:
    """Thin ``TransferEdge`` runtime facade delegating transport to ``bridge.MeshTransportClient``."""

    def __init__(self, *, max_vcs: int = 8, ring_slots: int = 2, client: MeshTransportClient | None = None) -> None:
        self.max_vcs, self.ring_slots = max(1, int(max_vcs)), max(1, int(ring_slots))
        self.client = MeshTransportClient() if client is None else client

    def describe(self, rank: int = 0, world_size: int = 2) -> dict[str, Any]:
        return {"transport": METAL_EP_TRANSPORT, "max_vcs": self.max_vcs, "ring_slots": self.ring_slots, "rank_info": self.client.describe_rank(rank, world_size)}

    def destroy(self) -> None:
        return None


__all__ = [
    "METAL_CP_OP_KIND", "METAL_EP_BACKEND", "METAL_EP_OP_KIND", "METAL_EP_TRANSPORT", "METAL_RDMA_PAGE_BYTES",
    "METAL_WIRE_CODEC_SPECS", "SUPPORTED_EP_SIZES", "SUPPORTED_WIRE_CODECS",
    "MetalEpRdmaError", "MetalEpRdmaPlan", "MetalEpRdmaPlanError", "MetalEpWorkspaceSummary",
    "MetalTileTransferRuntime", "MetalTileTransferSchedule", "MetalTileVcSlot", "MetalWireCodecSpec",
    "_MetalArenaLayout", "_compute_metal_arena_layout", "build_metal_ep_rdma_compiled_plan",
    "build_metal_hier_softmax_compiled_plan", "get_metal_wire_codec_spec", "make_metal_tile_await_fold_desc",
    "make_metal_tile_publish_desc", "metal_tile_wire_bytes", "schedule_metal_fabric_transfers", "schedule_metal_tile_transfers",
]
