# SPDX-License-Identifier: Apache-2.0
"""Fabric Topology, Tile Transfer Graph, Coflow, & Linear Collective Typestate IR."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations, permutations
import math
from typing import Any, Mapping, Optional, Sequence

from .algebra import ALG_C0_COMM, ALG_C2_INTERVAL, RED_SUM_F32, RED_SUM_HAD_I6, RED_SUM_HAD_I8, AlgebraicOp
from .basis_gauge_types import SyncEdge
from .codec_algebra import (
    ATOM_INT8, ATOM_INT6, ATOM_WIRE_BF16, RAD_FWHT64_BASIS,
    CodecDescriptor, CodecExpr, OrthoWrap, infer_wire_codec_expr,
    lower_expr_to_descriptor, project_wire_codec_expr, resolve_wire_codec_fields,
)
from .hardware_model import (
    RTX_5090_NODE, TRANSPORT_DB_GATHER, TRANSPORT_DIRECT_RING, ClusterGraph, CodecStructure,
    CrossingLinkSummary, CrossingSpec, CrossingTransportPlan, DmaDriverCaps, NodeArch,
    derive_local_linear_cost, extract_link_summary_from_cluster,
    resolve_node_arch_from_model, resolve_transport_profile, solve_multipath_flow,
)
from .topology import DirectedLink, TopologyGraph


# ============================================================================
# 1. Core Types, Wire Codec View, TileOpExpr, & Physical Links
# ============================================================================


class LinearTypestateError(TypeError):
    """Raised when async stage tokens violate linearity or storage aliases overlap in time."""

@dataclass(frozen=True)
class TileStageToken:
    token_id: str; stage_id: int; phase_bit: int; buf_name: str; byte_offset: int; byte_len: int
@dataclass(frozen=True)
class AsyncOp:
    kind: str; token: TileStageToken; uses_hw_oob_zero: bool = False
@dataclass(frozen=True)
class AliasSlice:
    space: str; name: str; byte_offset: int; byte_len: int; live_start: int; live_end: int

def _wire_red_op(name: str, basis: str) -> int:
    if basis != "fwht64": return RED_SUM_F32
    return RED_SUM_HAD_I8 if name in ("had8", "had8_gather", "had_int8") else (RED_SUM_HAD_I6 if name in ("had6_pk", "had_int6_pk") else RED_SUM_F32)

@dataclass(frozen=True)
class WireCodecSpec:
    """Typed network wire codec thin view projected over ``codec_algebra.CodecExpr``."""
    name: str; red_op: int = -1; bits_per_elem: float = -1.0; basis: str = ""; codec_expr: CodecExpr | None = None
    def __post_init__(self) -> None:
        had_expr = self.codec_expr is not None
        d_name, eff_basis, eff_bpe, expr = resolve_wire_codec_fields(self.name, self.bits_per_elem, self.basis, self.codec_expr)
        eff_red = self.red_op if self.red_op >= 0 else (_wire_red_op(d_name, eff_basis) if had_expr else RED_SUM_F32)
        for k, v in (("red_op", eff_red), ("bits_per_elem", eff_bpe), ("basis", eff_basis), ("codec_expr", expr)): object.__setattr__(self, k, v)
    @classmethod
    def from_codec_expr(cls, expr: CodecExpr, *, name: str | None = None, red_op: int | None = None, bits_per_elem: float | None = None) -> WireCodecSpec:
        dn, db, dbpe, _ = project_wire_codec_expr(expr)
        return cls(dn if name is None else name, _wire_red_op(dn, db) if red_op is None else int(red_op), dbpe if bits_per_elem is None else float(bits_per_elem), db, expr)
    def to_codec_expr(self) -> CodecExpr: return self.codec_expr if self.codec_expr is not None else infer_wire_codec_expr(self.name, self.bits_per_elem, self.basis)
    @property
    def bytes_per_elem(self) -> float: return self.bits_per_elem / 8.0
    @property
    def is_orthogonal(self) -> bool: return self.basis not in ("", "id", "identity")
    @property
    def is_zero_elided(self) -> bool: return self.bits_per_elem <= 0.0
    @property
    def block_elems(self) -> int: return 1 if self.name.strip().lower() == "raw_u8" else project_wire_codec_expr(self.to_codec_expr())[3]
    @property
    def block_bytes(self) -> int: return 0 if self.is_zero_elided else int(math.ceil(self.block_elems * self.bytes_per_elem))
    @property
    def codec_descriptor(self) -> CodecDescriptor | None: return lower_expr_to_descriptor(self.to_codec_expr())
    def wire_row_bytes(self, row_elems: int) -> int: return 0 if (self.is_zero_elided or row_elems <= 0) else int(math.ceil(int(row_elems) * self.bytes_per_elem))

WIRE_CODEC_RAW_U8 = WireCodecSpec.from_codec_expr(ATOM_INT8, name="raw_u8", red_op=RED_SUM_F32, bits_per_elem=8.0)
WIRE_CODEC_BF16 = WireCodecSpec.from_codec_expr(ATOM_WIRE_BF16, name="bf16")
WIRE_CODEC_HAD8 = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), name="had8", bits_per_elem=8.5)
WIRE_CODEC_HAD6_PK = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), name="had6_pk", bits_per_elem=6.5)
WIRE_CODEC_HAD8_GATHER = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), name="had8_gather", bits_per_elem=8.5)

class MemorySpace(str, Enum):
    REG = "reg"; SMEM = "sram"; HBM = "hbm"; UNIFIED = "unified"
@dataclass(frozen=True)
class Placement:
    node_id: int = 0; device_id: int = 0; space: MemorySpace = MemorySpace.HBM
class TileIndexMapKind(str, Enum):
    CONTIGUOUS = "contiguous"; GATHER = "gather"; SCATTER = "scatter"
@dataclass(frozen=True)
class TileIndexMap:
    kind: TileIndexMapKind = TileIndexMapKind.CONTIGUOUS; index_buf: str = ""; count_buf: str = ""
class RowOpKind(str, Enum):
    IDENTITY = "identity"; RMS_NORM = "rms_norm"; RESIDUAL_RMS_NORM = "residual_rms_norm"; SWIGLU = "swiglu"; GEGLU = "geglu"
class OrthoTransformKind(str, Enum):
    IDENTITY = "identity"; FWHT64 = "fwht64"
class StratumPackKind(str, Enum):
    STORE_BF16 = "store_bf16"; ROW_QUANT_I8 = "row_quant_i8"; ROW_QUANT_FP8 = "row_quant_fp8"
    TENSOR_QUANT_FP8 = "tensor_quant_fp8"; COL_TRANSPOSE_FP8 = "col_transpose_fp8"
    MIXED_NVFP4 = "mixed_nvfp4"; WIRE_HAD8 = "wire_had8"; WIRE_HAD6_PK = "wire_had6_pk"
class TransferMechanism(str, Enum):
    LOCAL_SRAM_FUSED = "local_sram_fused"; POSTED_P2P_WRITE = "posted_p2p_write"
    PULL_P2P_READ = "pull_p2p_read"; HOST_PINNED_SOCKET_RAIL = "host_pinned_socket_rail"
    RDMA_WRITE_IMM = "rdma_write_imm"; TB5_MESH0_RDMA_WRITE = "tb5_mesh0_rdma_write"
class SyncDomain(str, Enum):
    NONE = "none"; SYS_RELEASE_ACQUIRE = "sys_release_acquire"
    HOST_PINNED_DOORBELL = "host_pinned_doorbell"; RDMA_CQ = "rdma_cq"; MTL_SHARED_EVENT = "mtl_shared_event"

@dataclass(frozen=True)
class TileOpExpr:
    op: str; params: tuple[tuple[str, Any], ...] = (); child: "TileOpExpr | None" = None
    def depth(self) -> int: return 1 + (self.child.depth() if self.child is not None else 0)
    def param_dict(self) -> dict[str, Any]: return dict(self.params)
    def stages(self) -> tuple["TileOpExpr", ...]:
        out, cur = [], self
        while cur is not None: out.append(cur); cur = cur.child
        return tuple(reversed(out))
    def canonical_signature(self) -> str:
        return " -> ".join(f"{s.op}({','.join(f'{k}={v}' for k, v in s.params)})" if s.params else s.op for s in self.stages())

ir_source = lambda name, placement=Placement(): TileOpExpr("source", (("name", name), ("placement", placement)))
ir_pack = lambda child, kind: TileOpExpr("pack", (("kind", kind.value),), child=child)
ir_ortho = lambda child, kind, *, walsh_row=0: child if kind == OrthoTransformKind.IDENTITY else TileOpExpr("ortho", (("kind", kind.value), ("walsh_row", int(walsh_row) & 63)), child=child)
def ir_row_op(child: TileOpExpr, kind: RowOpKind, *, eps: float = 1e-6, has_weight: bool = True, has_residual: bool = False) -> TileOpExpr:
    return child if kind == RowOpKind.IDENTITY else TileOpExpr("row_op", (("kind", kind.value), ("eps", float(eps)), ("has_weight", bool(has_weight)), ("has_residual", bool(has_residual))), child=child)

@dataclass(frozen=True)
class InterconnectLink:
    link_id: str; transport: str; bandwidth_gbs: float; latency_us: float
    full_duplex: bool = True; num_virtual_channels: int = 8
    src_node: int = 0; dst_node: int = 0; src_device: int = 0; dst_device: int = 0
    write_bw_gbs: Optional[float] = None; read_bw_gbs: Optional[float] = None
    preferred_mechanism: TransferMechanism = TransferMechanism.POSTED_P2P_WRITE
    sync_domain: SyncDomain = SyncDomain.SYS_RELEASE_ACQUIRE; rail_addr: str = ""
    def effective_bw_gbs(self, mechanism: Optional[TransferMechanism] = None) -> float:
        mech = mechanism or self.preferred_mechanism
        if mech == TransferMechanism.PULL_P2P_READ:
            if self.read_bw_gbs is not None: return max(0.05, float(self.read_bw_gbs))
            if self.transport == "pcie_p2p": return max(0.05, float(self.bandwidth_gbs) * 0.40)
        return max(0.05, float(self.write_bw_gbs if self.write_bw_gbs is not None else self.bandwidth_gbs))
    @property
    def is_intra_node(self) -> bool: return self.src_node == self.dst_node

PCIE5_X16_P2P_LINK = InterconnectLink("pcie5_p2p_0", "pcie_p2p", 56.0, 2.5, True, 8, write_bw_gbs=56.0, read_bw_gbs=22.0, preferred_mechanism=TransferMechanism.POSTED_P2P_WRITE, sync_domain=SyncDomain.SYS_RELEASE_ACQUIRE)
_TB5_PROF = resolve_transport_profile(80_000_000_000, "direct-nhi")
TB5_MESH0_RDMA_LINK = InterconnectLink("mesh0_one_sided_0", getattr(_TB5_PROF, "transport", "direct-nhi"), _TB5_PROF.rate_gbs, _TB5_PROF.latency_us, True, 8, write_bw_gbs=_TB5_PROF.rate_gbs, read_bw_gbs=_TB5_PROF.rate_gbs, preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE, sync_domain=SyncDomain.MTL_SHARED_EVENT)

@dataclass(frozen=True)
class VirtualChannel:
    link_id: str; vc_id: int; ring_slots: int = 2


# ============================================================================
# 2. TileTransferEdge, Ortho Cancellation, C2 Prefix Scan, & Adjoint Functor
# ============================================================================

_ALWAYS_HAD64_HOMOMORPHIC_MONOIDS = frozenset({"overwrite", "c0_add", "c0_sum", "sum", "add", "c1_online_softmax", "online_softmax"})
_C2_AFFINE_SCAN_MONOIDS = frozenset({"c2_affine_scan", "affine_scan"})
_C2_MATRIX_SCAN_MONOIDS = frozenset({"c2_matrix_scan", "matrix_scan"})
_C2_SCAN_MONOIDS = _C2_AFFINE_SCAN_MONOIDS | _C2_MATRIX_SCAN_MONOIDS
_HAD64_HOMOMORPHIC_MONOIDS = _ALWAYS_HAD64_HOMOMORPHIC_MONOIDS | _C2_AFFINE_SCAN_MONOIDS
ORTHO_INVARIANT_ENDPOINTS = frozenset({"rms_norm", "l2_norm", "dot_qk", "weight_absorbed_linear"})


@dataclass(frozen=True)
class TileTransferEdge:
    edge_id: str; src: Placement; dst: Placement; num_rows: int; row_elems: int
    src_index_map: TileIndexMap = field(default_factory=TileIndexMap)
    dst_index_map: TileIndexMap = field(default_factory=TileIndexMap)
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK; monoid_kind: str = "overwrite"; alg_class: int = ALG_C0_COMM
    aux_bytes_per_row: int = 0; compute_overlap_us: float = 0.0; preferred_chunks: int = 0
    transfer_mechanism: Optional[TransferMechanism] = None; sync_domain: Optional[SyncDomain] = None
    link_id: str = ""; tier: int = 0; depends_on: tuple[str, ...] = (); stream_depends_on: tuple[str, ...] = ()
    row_offset: int = 0; hop_parent_id: str = ""; src_basis: str = "identity"; dst_basis: str = "identity"
    skip_encode_fwht: bool = False; skip_decode_fwht: bool = False; is_block_scalar_gain: bool = True
    scan_direction: str = "forward"; operand_order: str = "peer_left"
    interval: tuple[int, int] | None = None; scan_gain_mode: str = "scalar"; transition_transpose: bool = False

    @property
    def effective_scalar_gain(self) -> bool: return bool(self.is_block_scalar_gain and self.scan_gain_mode not in ("diag", "matrix_wy") and self.monoid_kind.lower() not in _C2_MATRIX_SCAN_MONOIDS)
    @property
    def is_local_fusable(self) -> bool: return self.src.node_id == self.dst.node_id and self.src.device_id == self.dst.device_id
    @property
    def wire_bytes(self) -> int: return int(math.ceil(self.num_rows * self.row_elems * self.wire_codec.bytes_per_elem)) + self.num_rows * self.aux_bytes_per_row

@dataclass(frozen=True)
class TileTransferGraph:
    graph_id: str; edges: tuple[TileTransferEdge, ...]; participants: tuple[Placement, ...] = ()
    alg_class: int = ALG_C0_COMM; monoid_kind: str = "overwrite"; scan_direction: str = "forward"
    scan_gain_mode: str = "scalar"; metadata: tuple[tuple[str, Any], ...] = ()
    @property
    def num_ranks(self) -> int: return len(self.participants)
    def edges_by_tier(self) -> dict[int, tuple[TileTransferEdge, ...]]:
        b: dict[int, list[TileTransferEdge]] = {}
        for e in self.edges: b.setdefault(e.tier, []).append(e)
        return {t: tuple(es) for t, es in sorted(b.items())}

def _adjoint_index_map(imap: TileIndexMap) -> TileIndexMap:
    swap = {TileIndexMapKind.GATHER: TileIndexMapKind.SCATTER, TileIndexMapKind.SCATTER: TileIndexMapKind.GATHER}
    return replace(imap, kind=swap[imap.kind]) if imap.kind in swap else imap

def _reverse_link_id(link_id: str, src: Placement, dst: Placement) -> str:
    if not link_id or (src.node_id == dst.node_id and src.device_id == dst.device_id):
        return link_id
    s_n, d_n = int(src.node_id), int(dst.node_id)
    s_g, d_g = int(src.device_id), int(dst.device_id)
    for pat, repl in (
        (f"_n{s_n}_to_n{d_n}", f"_n{d_n}_to_n{s_n}"),
        (f"n{s_n}_to_n{d_n}", f"n{d_n}_to_n{s_n}"),
        (f"ws{s_n + 1}_to_ws{d_n + 1}", f"ws{d_n + 1}_to_ws{s_n + 1}"),
    ):
        if s_n != d_n and pat in link_id:
            return link_id.replace(pat, repl, 1)
    if s_n == d_n and s_g != d_g:
        for pat, repl in (
            (f"_g{s_g}_to_g{d_g}", f"_g{d_g}_to_g{s_g}"),
            (f"_g{s_g}_g{d_g}", f"_g{d_g}_g{s_g}"),
        ):
            if pat in link_id:
                return link_id.replace(pat, repl, 1)
    return ""


def adjoint_tile_transfer_edge(edge: TileTransferEdge) -> TileTransferEdge | tuple[TileTransferEdge, TileTransferEdge]:
    mk = edge.monoid_kind.lower()
    rev_link = _reverse_link_id(edge.link_id, edge.src, edge.dst)
    base = replace(edge, src=edge.dst, dst=edge.src, link_id=rev_link, src_index_map=_adjoint_index_map(edge.dst_index_map), dst_index_map=_adjoint_index_map(edge.src_index_map), src_basis=edge.dst_basis, dst_basis=edge.src_basis, skip_encode_fwht=edge.skip_decode_fwht, skip_decode_fwht=edge.skip_encode_fwht)
    if mk in ("c1_online_softmax", "online_softmax"):
        c0 = replace(base, monoid_kind="c0_add", alg_class=ALG_C0_COMM, aux_bytes_per_row=0, hop_parent_id=edge.hop_parent_id or edge.edge_id)
        return (replace(c0, edge_id=f"{edge.edge_id}_bwd_dq"), replace(c0, edge_id=f"{edge.edge_id}_bwd_dkv"))
    if mk in _C2_SCAN_MONOIDS or edge.alg_class == ALG_C2_INTERVAL:
        is_m = mk in _C2_MATRIX_SCAN_MONOIDS or edge.scan_gain_mode == "matrix_wy"
        return replace(base, scan_direction="reverse" if edge.scan_direction == "forward" else "forward", operand_order="local_left" if edge.operand_order == "peer_left" else "peer_left", transition_transpose=(not edge.transition_transpose) if is_m else edge.transition_transpose)
    return base

def adjoint_tile_transfer_graph(graph: TileTransferGraph) -> TileTransferGraph:
    is_c2 = graph.alg_class == ALG_C2_INTERVAL or graph.monoid_kind.lower() in _C2_SCAN_MONOIDS
    if not graph.edges:
        return replace(graph, scan_direction=("reverse" if graph.scan_direction == "forward" else "forward") if graph.alg_class == ALG_C2_INTERVAL else graph.scan_direction)
    tsum = max(e.tier for e in graph.edges) + min(e.tier for e in graph.edges)
    exp = {e.edge_id: (r if isinstance(r, tuple) else (r,)) for e in graph.edges for r in (adjoint_tile_transfer_edge(e),)}
    rdeps, rsdeps = {e.edge_id: [] for e in graph.edges}, {e.edge_id: [] for e in graph.edges}
    for e in reversed(graph.edges):
        eids = tuple(ne.edge_id for ne in exp[e.edge_id])
        for d in e.depends_on:
            if d in rdeps: rdeps[d].extend(eids)
        for sd in e.stream_depends_on:
            if sd in rsdeps: rsdeps[sd].extend(eids)
    adj = tuple(replace(ne, tier=tsum - e.tier, depends_on=tuple(rdeps[e.edge_id]), stream_depends_on=tuple(rsdeps[e.edge_id])) for e in reversed(graph.edges) for ne in exp[e.edge_id])
    nm, na, nd = (("c0_add", ALG_C0_COMM, graph.scan_direction) if graph.monoid_kind.lower() in ("c1_online_softmax", "online_softmax") else ((graph.monoid_kind, ALG_C2_INTERVAL, "reverse" if graph.scan_direction == "forward" else "forward") if is_c2 else (graph.monoid_kind, graph.alg_class, graph.scan_direction)))
    return TileTransferGraph(graph.graph_id, adj, graph.participants, na, nm, nd, graph.scan_gain_mode, graph.metadata)


def adjoint_collective_op(op_kind: str, *, root_rank: int | None = None, scan_direction: str = "forward") -> str | tuple[str, ...]:
    """Return the linear-algebraic adjoint collective kind(s) for a forward collective op."""
    k = str(op_kind).strip().lower()
    if k in ("affine_scan", "c2_affine_scan", "affine_scan_fwd", "affine_scan_rev"):
        return "affine_scan_rev" if (k == "affine_scan_fwd" or (k in ("affine_scan", "c2_affine_scan") and scan_direction == "forward")) else "affine_scan_fwd"
    if k in ("hier_softmax_reduce", "online_softmax", "online_softmax_cp", "c1_online_softmax"):
        return ("all_reduce", "reduce_scatter")
    if k in ("all_gather", "allgather", "local_slice"):
        return "reduce_scatter" if k != "local_slice" else "all_gather"
    if k in ("reduce_scatter", "reducescatter", "reducescatter_sum"):
        return "all_gather"
    if k == "broadcast":
        return "all_reduce"
    if k in ("all_reduce", "allreduce", "allreduce_sum"):
        return "broadcast" if root_rank is not None else "all_reduce"
    dual = {
        "all_to_all": "all_to_all", "alltoall": "all_to_all",
        "all_to_all_dispatch": "all_to_all_combine", "ep_dispatch": "all_to_all_combine",
        "all_to_all_combine": "all_to_all_dispatch", "ep_combine": "all_to_all_dispatch",
        "p2p": "p2p", "basis_transform": "basis_transform", "codec_transcode": "codec_transcode",
    }
    if k in dual:
        return dual[k]
    raise ValueError(f"Unsupported collective op kind for adjoint: {op_kind!r}")


# ============================================================================
# 3. InterconnectFabric, Max-Flow Routing, & Hierarchical Decomposition
# ============================================================================


def _resolve_fabric_dma_caps(fabric: "InterconnectFabric", dma_caps: Optional[DmaDriverCaps] = None) -> DmaDriverCaps:
    if isinstance(dma_caps, DmaDriverCaps): return dma_caps
    if getattr(fabric, "dma_caps", None) is not None: return fabric.dma_caps  # type: ignore[return-value]
    profs = [resolve_transport_profile(int(round(max(0.05, float(lk.effective_bw_gbs())) * 8e9)), lk.transport) for lk in fabric.links]
    return DmaDriverCaps.from_transport_profiles(profs) if profs else DmaDriverCaps()

@dataclass(frozen=True)
class InterconnectFabric:
    fabric_id: str; links: tuple[InterconnectLink, ...]
    node_shares: tuple[tuple[int, float], ...] = (); dma_caps: Optional[DmaDriverCaps] = None
    node_arches: dict[int, NodeArch] = field(default_factory=dict, hash=False)

    def link_by_id(self, link_id: str) -> Optional[InterconnectLink]: return next((lk for lk in self.links if lk.link_id == link_id), None)
    def node_share(self, node_id: int) -> float: return next((float(sh) for nid, sh in self.node_shares if nid == node_id), 1.0)
    def direct_links(self, src: Placement, dst: Placement) -> tuple[InterconnectLink, ...]:
        return tuple(lk for lk in self.links if lk.src_node == src.node_id and lk.dst_node == dst.node_id and ((not lk.is_intra_node) or (lk.src_device == src.device_id and lk.dst_device == dst.device_id)))
    def fastest_link(self, src: Placement, dst: Placement) -> Optional[InterconnectLink]:
        return max(c, key=lambda lk: (lk.effective_bw_gbs(), -lk.latency_us)) if (c := self.direct_links(src, dst)) else None

    def shortest_node_path(self, src_node: int, dst_node: int, payload_bytes: int = 65536) -> tuple[InterconnectLink, ...]:
        if src_node == dst_node: return ()
        adj: dict[int, list[InterconnectLink]] = {}
        for lk in self.links:
            if not lk.is_intra_node: adj.setdefault(lk.src_node, []).append(lk)
        dist, prev, vis = {src_node: 0.0}, {}, set()
        while (cur := min((n for n in dist if n not in vis), key=dist.__getitem__, default=None)) is not None and cur != dst_node:
            vis.add(cur)
            for lk in adj.get(cur, ()):
                if (nd := dist[cur] + lk.latency_us + (payload_bytes / max(1.0, lk.effective_bw_gbs() * 1e9)) * 1e6) < dist.get(lk.dst_node, float("inf")):
                    dist[lk.dst_node], prev[lk.dst_node] = nd, (cur, lk)
        if dst_node not in prev: raise LinearTypestateError(f"No directed path from node {src_node} to node {dst_node} in fabric {self.fabric_id!r}")
        path, n = [], dst_node
        while n != src_node: n, lk = prev[n]; path.append(lk)
        return tuple(reversed(path))

    @classmethod
    def from_mesh_stat(cls, stat: Mapping[str, Any], *, fabric_id: str = "live_mesh_stat", num_virtual_channels: int = 8, fallback_node_arch: Optional[NodeArch] = None) -> "InterconnectFabric":
        dc = stat.get("dma_caps")
        raw_s = DmaDriverCaps.from_dict(dc) if (isinstance(dc, Mapping) and dc) else DmaDriverCaps.from_mesh_stat(stat)
        lnode, peer_tr = int(stat.get("node", 0)), {}
        for pr in stat.get("peers") or ():
            if isinstance(pr, Mapping) and (pn := int(pr.get("node", 0))) > 0 and (tr := str(pr.get("transport", "")).strip().lower()):
                tn, pair = ("direct-nhi" if tr in ("direct-nhi", "direct_nhi", "nhi") else tr), (min(lnode, pn), max(lnode, pn))
                if pair not in peer_tr or tn == "ibv": peer_tr[pair] = tn
        parsed = sorted((min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1])), int(e[2]) if (len(e) > 2 and e[2] is not None and float(e[2]) > 0.0) else 40_000_000_000, str(e[3]).strip().lower() if (len(e) > 3 and e[3] is not None and str(e[3]).strip()) else peer_tr.get((min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))), "ibv")) for e in ((stat.get("map") or {}).get("links") or ()) if isinstance(e, Sequence) and not isinstance(e, (str, bytes)) and len(e) >= 2)
        profs, links = [], []
        for i, (u, v, bps, tr_e) in enumerate(parsed):
            prof = resolve_transport_profile(bps, tr_e); profs.append(prof)
            bw, lat, trn = float(prof.rate_gbs), float(prof.latency_us), getattr(prof, "transport", tr_e)
            links.extend(InterconnectLink(f"mesh0_c{i}_n{s}_to_n{d}", trn, bw, lat, True, int(num_virtual_channels), s, d, 0, 0, bw, bw, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT) for s, d in ((u, v), (v, u)))
        arches: dict[int, NodeArch] = {}
        for nd in stat.get("nodes") or ():
            if not isinstance(nd, Mapping) or nd.get("node") is None: continue
            nid, ms = int(nd["node"]), str(nd.get("model") or "").strip()
            try: arches[nid] = resolve_node_arch_from_model(ms, fallback=fallback_node_arch) if ms else fallback_node_arch  # type: ignore[assignment]
            except KeyError:
                if fallback_node_arch is not None: arches[nid] = fallback_node_arch
            if arches.get(nid) is None: arches.pop(nid, None)
        return cls(fabric_id, tuple(links), dma_caps=DmaDriverCaps.from_transport_profiles(profs, structural=raw_s), node_arches=arches)

    def max_flow_paths(self, src_nodes: Sequence[Any], dst_nodes: Sequence[Any], *, max_hops: int = 4, forbidden_nodes: frozenset[Any] = frozenset(), include_intra_node: bool = False) -> tuple[tuple[tuple[InterconnectLink, ...], float], ...]:
        """Exact Edmonds-Karp max-flow with residual back-edges and flow-path decomposition."""
        sset = {(int(n[0]), int(n[1])) for n in src_nodes} if include_intra_node else {int(n) for n in src_nodes}
        dset = {(int(n[0]), int(n[1])) for n in dst_nodes} if include_intra_node else {int(n) for n in dst_nodes}
        if not sset or not dset or (sset & dset): return ()
        cand = list(self.links) if include_intra_node else [lk for lk in self.links if not lk.is_intra_node]
        sof = (lambda lk: (int(lk.src_node), int(lk.src_device))) if include_intra_node else (lambda lk: int(lk.src_node))
        dof = (lambda lk: (int(lk.dst_node), int(lk.dst_device))) if include_intra_node else (lambda lk: int(lk.dst_node))
        # Build residual graph: edge 2*i = forward link i, 2*i+1 = reverse residual of link i
        m = len(cand)
        to_ep: list[Any] = [None] * (2 * m)
        rcap: list[float] = [0.0] * (2 * m)
        adj: dict[Any, list[int]] = {}
        for i, lk in enumerate(cand):
            u, v = sof(lk), dof(lk)
            to_ep[2 * i], to_ep[2 * i + 1] = v, u
            rcap[2 * i], rcap[2 * i + 1] = float(lk.effective_bw_gbs()), 0.0
            adj.setdefault(u, []).append(2 * i)
            adj.setdefault(v, []).append(2 * i + 1)
        while True:
            q, par, vis, found, hd = [(s, 0) for s in sorted(sset)], {}, set(sset), None, 0
            while hd < len(q) and found is None:
                u, dep = q[hd]; hd += 1
                if dep >= max_hops: continue
                for ei in sorted(adj.get(u, ()), key=lambda k: (-rcap[k], cand[k >> 1].latency_us)):
                    v = to_ep[ei]
                    if rcap[ei] <= 1e-6 or (v in forbidden_nodes and v not in dset) or v in vis: continue
                    vis.add(v); par[v] = (u, ei)
                    if v in dset: found = v; break
                    q.append((v, dep + 1))
            if found is None: break
            cur, bn, edges_used = found, float("inf"), []
            while cur not in sset:
                pu, ei = par[cur]; edges_used.append(ei); bn = min(bn, rcap[ei]); cur = pu
            for ei in edges_used:
                rcap[ei] -= bn
                rcap[ei ^ 1] += bn
        # Decompose positive forward link flows (rcap[2*i+1] > 0) into simple src->dst paths
        f_rem = [rcap[2 * i + 1] for i in range(m)]
        f_adj: dict[Any, list[int]] = {}
        for i, lk in enumerate(cand):
            if f_rem[i] > 1e-6:
                f_adj.setdefault(sof(lk), []).append(i)
        res: list[tuple[tuple[InterconnectLink, ...], float]] = []
        while True:
            q, par, vis, found, hd = [(s, 0) for s in sorted(sset)], {}, set(sset), None, 0
            while hd < len(q) and found is None:
                u, dep = q[hd]; hd += 1
                if dep >= max_hops: continue
                for li in sorted(f_adj.get(u, ()), key=lambda k: (-f_rem[k], cand[k].latency_us)):
                    v = dof(cand[li])
                    if f_rem[li] <= 1e-6 or v in vis: continue
                    vis.add(v); par[v] = (u, li)
                    if v in dset: found = v; break
                    q.append((v, dep + 1))
            if found is None: break
            pidx, cur, bn = [], found, float("inf")
            while cur not in sset:
                pu, li = par[cur]; pidx.append(li); bn = min(bn, f_rem[li]); cur = pu
            for li in pidx: f_rem[li] -= bn
            res.append((tuple(cand[i] for i in reversed(pidx)), bn))
        return tuple(sorted(res, key=lambda x: (len(x[0]), -x[1])))

    def to_topology_graph(self, node_ids: Sequence[int] | None = None, *, include_intra_node: bool = False) -> TopologyGraph:
        grp: dict[tuple[Any, Any], list[InterconnectLink]] = {}
        disc = list(dict.fromkeys(int(n) for n in node_ids)) if (not include_intra_node and node_ids is not None) else []
        seen = set(disc)
        for lk in self.links:
            if not include_intra_node and lk.is_intra_node: continue
            u: Any = (int(lk.src_node), int(lk.src_device)) if include_intra_node else int(lk.src_node)
            v: Any = (int(lk.dst_node), int(lk.dst_device)) if include_intra_node else int(lk.dst_node)
            if u == v: continue
            for pt in (u, v):
                if pt not in seen: seen.add(pt); disc.append(pt)
            grp.setdefault((u, v), []).append(lk)
        return TopologyGraph(tuple(disc), [DirectedLink(u, v, len(lks), sum(lk.effective_bw_gbs() for lk in lks), min(float(lk.latency_us) for lk in lks)) for (u, v), lks in grp.items()])


# ============================================================================
# 4. Linear Collective Typestate Verifiers & Unified Collective Solver
# ============================================================================


@dataclass(frozen=True)
class ClusterCollectiveSpec:
    world_size: int; rank: int; group_name: str; transport: str; alg_op: AlgebraicOp
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK; link_bw_gbs: float = 56.0; link_latency_us: float = 2.5; pipeline_tiles: int = 0
@dataclass(frozen=True)
class CollectiveStageToken:
    token_id: str; group_name: str; tile_id: int; slot_id: int; wire_codec: WireCodecSpec
    alg_class: int; red_op: int; wire_bytes: int; interval_lo: int = 0; interval_hi: int = 0
@dataclass(frozen=True)
class CollectiveOp:
    kind: str; token: CollectiveStageToken; overlapped_with_compute: bool = True


def _verify_linear_ops(ops: Sequence[Any], prod_k: str, cons_k: str, *, check_c2: bool = False) -> None:
    live, done = set(), set()
    c2_by_grp: dict[str, list[tuple[int, int]]] = {}
    for op in ops:
        tid = op.token.token_id
        if op.kind == prod_k:
            if tid in live or tid in done: raise LinearTypestateError(f"Duplicate {prod_k} token: {tid!r}")
            live.add(tid)
        elif op.kind == cons_k:
            if tid not in live: raise LinearTypestateError(f"Awaiting unproduced or already-consumed token: {tid!r}")
            live.remove(tid); done.add(tid)
            if check_c2 and op.token.alg_class == ALG_C2_INTERVAL:
                gkey = str(getattr(op.token, "group_name", ""))
                c2_by_grp.setdefault(gkey, []).append((op.token.interval_lo, op.token.interval_hi))
        else: raise LinearTypestateError(f"Unknown op kind: {op.kind!r}")
    if live: raise LinearTypestateError(f"Unawaited (leaked) tokens: {sorted(live)}")
    for c2 in c2_by_grp.values():
        for i in range(1, len(c2)):
            if c2[i][0] != c2[i - 1][1]: raise LinearTypestateError(f"Non-contiguous ALG_C2_INTERVAL merge: {c2[i - 1]} -> {c2[i]}")

verify_linear_collective_tokens = lambda ops: _verify_linear_ops(ops, "publish_tile", "await_collective", check_c2=True)
verify_linear_tokens = lambda ops: _verify_linear_ops(ops, "async_load", "await_token", check_c2=False)

def verify_disjoint_aliases(slices: Sequence[AliasSlice]) -> None:
    for i, a in enumerate(slices):
        if a.live_end <= a.live_start or a.byte_len <= 0: raise LinearTypestateError(f"Invalid AliasSlice bounds: {a}")
        for b in slices[i + 1 :]:
            if a.space == b.space and a.byte_offset < b.byte_offset + b.byte_len and b.byte_offset < a.byte_offset + a.byte_len and a.live_start < b.live_end and b.live_start < a.live_end:
                raise LinearTypestateError(f"Conflicting live storage alias in {a.space}: {a.name} vs {b.name}")

def verify_solved_sync_edges(sync_edges: Sequence[SyncEdge], op_ids: Sequence[str]) -> None:
    idx, seen = {}, set()
    for i, oid in enumerate(op_ids):
        if oid in idx: raise LinearTypestateError(f"Duplicate op_id in solved op sequence: {oid!r}")
        idx[oid] = i
    for e in sync_edges:
        if e.src_op_id not in idx or e.dst_op_id not in idx: raise LinearTypestateError(f"SyncEdge references unknown op_id on edge {e.edge_name!r}")
        if idx[e.src_op_id] >= idx[e.dst_op_id]: raise LinearTypestateError(f"SyncEdge violates causal topological order: {e.src_op_id!r} -> {e.dst_op_id!r}")
        if (k := (e.src_op_id, e.dst_op_id, e.edge_name, e.sync_domain.value)) in seen: raise LinearTypestateError(f"Duplicate SyncEdge double-consume hazard: {k!r}")
        seen.add(k)


@dataclass(frozen=True)
class StageFlowSlice:
    src_rank: int
    dst_rank: int
    src_page_base: int
    strip_idx: int
    path_ranks: tuple[int, ...]
    cable_indices: tuple[int, ...]
    page_start: int
    page_count: int
    slot_id: int
    bw_gbs: float


@dataclass(frozen=True)
class CollectiveStagePlan:
    stage_idx: int; role: str; peer_mask: int; row_offset: int; row_count: int; skip_own_add: int
    strip_count: int; transport_mode: int; multipath: int; route_edges: tuple[dict[str, int], ...]; est_us: float
    tx_row_offset: int = 0; src_stage_idx: int = -1; own_stage_idx: int = -1; dst_is_final: bool = True; ring_slots_used: int = 0
    collective_kind: str = "allreduce"
    shard_bytes: int = 0
    shard_pages: int = 0
    tx_pages: int = 0
    all_peer_masks: tuple[int, ...] = ()
    all_rx_row_offsets: tuple[int, ...] = ()
    all_tx_row_offsets: tuple[int, ...] = ()
    flow_slices: tuple[StageFlowSlice, ...] = ()
    root_rank: int = 0
    src_rank: int = 0
    dst_rank: int = 1
    wire_codec: str = "bf16"


@dataclass(frozen=True)
class CollectiveExecutionPlan:
    stages: tuple[CollectiveStagePlan, ...]; est_us: float; bottleneck_node_id: int; strip_count: int
    participants: tuple[int, ...] = ()
    collective_kind: str = "allreduce"
    world_size: int = 1
    in_bytes: int = 0
    out_bytes: int = 0
    elem_bytes: int = 2
    row_bytes: int = 0
    wire_codec: str = "bf16"


def _round_robin_partner(group_size: int, round_idx: int, pos: int) -> Optional[int]:
    g, t, p = int(group_size), int(round_idx), int(pos)
    if g <= 1: return None
    if g & 1: return None if p == t else (2 * t - p) % g
    return t if p == g - 1 else (g - 1 if p == t else (2 * t - p) % (g - 1))

def _enumerate_divisor_chains(world_size: int, max_depth: int = 3) -> list[tuple[int, ...]]:
    chains: list[tuple[int, ...]] = [()]
    def _rec(rem: int, pref: tuple[int, ...], dl: int) -> None:
        for g in range(2, rem // 2 + 1) if (rem >= 4 and dl > 0) else ():
            if rem % g == 0 and (k := rem // g) >= 2:
                chains.append(nxt := pref + (g,))
                if dl > 1 and k >= 4: _rec(k, nxt, dl - 1)
    if world_size >= 4 and max_depth > 1: _rec(int(world_size), (), max(1, int(max_depth) - 1))
    return chains

def _partition_ranks_balanced(rank_subset: tuple[int, ...], group_size: int, p_eps: Sequence[Any], dir_bw: Mapping[tuple[Any, Any], float], flow_fn: Any) -> tuple[tuple[int, ...], ...]:
    m, g, items = len(rank_subset), int(group_size), tuple(sorted(int(r) for r in rank_subset))
    k = m // g
    _pd = lambda a, b: 0.5 * (dir_bw.get((p_eps[a], p_eps[b]), 0.0) + dir_bw.get((p_eps[b], p_eps[a]), 0.0))
    _pf = lambda a, b: 0.0 if a == b else float(flow_fn(p_eps[a], p_eps[b]))
    def _sc(grps: Sequence[Sequence[int]]) -> tuple[float, float, float]:
        gds = [sum(_pd(gr[i], gr[j]) for i in range(len(gr)) for j in range(i + 1, len(gr))) for gr in grps]
        return (round(sum(gds), 6), round(min(gds), 6), round(sum(_pf(gr[i], gr[j]) for gr in grps for i in range(len(gr)) for j in range(i + 1, len(gr))), 6))
    best_g, best_s = None, (-1.0, -1.0, -1.0)
    if math.factorial(m) // max(1, (math.factorial(g) ** k) * math.factorial(k)) <= 400:
        def _enum(rem: tuple[int, ...], acc: list[list[int]]) -> None:
            nonlocal best_g, best_s
            if not rem:
                if (s := _sc(acc)) > best_s: best_s, best_g = s, [list(gr) for gr in acc]
                return
            for ch in combinations(rem[1:], g - 1):
                cs = set(ch); acc.append([rem[0], *ch]); _enum(tuple(x for x in rem[1:] if x not in cs), acc); acc.pop()
        _enum(items, [])
    else:
        deg = {r: sum(_pd(r, q) for q in items if q != r) for r in items}
        for md in (0, 1):
            rl, cg = list(items), []
            for _ in range(k):
                sd = min(rl, key=lambda r: (deg[r], r)) if md == 0 else max(rl, key=lambda r: (deg[r], -r))
                gr = [sd]; rl.remove(sd)
                while len(gr) < g:
                    nx = max(rl, key=lambda r: (sum(_pd(r, u) for u in gr), sum(_pf(r, u) for u in gr), -deg[r] if md == 0 else deg[r], -r))
                    gr.append(nx); rl.remove(nx)
                cg.append(sorted(gr))
            for _ in range(64):
                bsw, bsc = None, _sc(cg)
                for ga in range(k):
                    for gb in range(ga + 1, k):
                        for ia in range(g):
                            for ib in range(g):
                                cg[ga][ia], cg[gb][ib] = cg[gb][ib], cg[ga][ia]
                                if (s := _sc(cg)) > bsc: bsc, bsw = s, (ga, ia, gb, ib)
                                cg[ga][ia], cg[gb][ib] = cg[gb][ib], cg[ga][ia]
                if bsw is None: break
                ga, ia, gb, ib = bsw; cg[ga][ia], cg[gb][ib] = cg[gb][ib], cg[ga][ia]
            if (s := _sc(cg := sorted((sorted(gr) for gr in cg), key=lambda gr: gr[0]))) > best_s: best_s, best_g = s, cg
    assert best_g is not None
    ordered: list[tuple[int, ...]] = [tuple(sorted(best_g[0]))]
    cohorts = [[r] for r in ordered[0]]
    for ci in range(1, k):
        cg_t = tuple(sorted(best_g[ci]))
        if g <= 6:
            cp = max(permutations(cg_t), key=lambda pm: (round(min(min(_pf(pm[p], u) for u in cohorts[p]) for p in range(g)), 6), round(sum(min(_pf(pm[p], u) for u in cohorts[p]) for p in range(g)), 6)))
        else:
            rn, asg = list(cg_t), []
            for p in range(g): br = max(rn, key=lambda r: (min(_pf(r, u) for u in cohorts[p]), sum(_pf(r, u) for u in cohorts[p]), -r)); asg.append(br); rn.remove(br)
            cp = tuple(asg)
        ordered.append(cp)
        for p in range(g): cohorts[p].append(cp[p])
    return tuple(ordered)


def _slice_pages_proportional(pg0: int, pg1: int, weights: Sequence[float], tie_seed: int = 0) -> list[tuple[int, int, int]]:
    """Slice ``[pg0, pg1)`` across paths proportionally to ``weights`` preserving 4-page (16 KiB) alignment."""
    n = pg1 - pg0
    k = len(weights)
    if n <= 0 or k <= 0:
        return []
    if k == 1 or n <= 4:
        max_w = max(weights)
        best = [i for i, w in enumerate(weights) if w >= max_w - 1e-9]
        return [(best[tie_seed % len(best)], pg0, n)]
    tot_w = sum(max(1e-9, float(w)) for w in weights)
    if n < 4 * k and (pg0 & 3) == 0 and (n % k) == 0 and (4 % (n // k)) == 0:
        w0 = max(1e-9, float(weights[0]))
        if all(abs(max(1e-9, float(w)) - w0) <= 1e-6 * w0 for w in weights):
            step = n // k
            return [(i, pg0 + i * step, step) for i in range(k)]
    n_blocks = (n + 3) // 4
    if n_blocks <= k:
        ranked = sorted(range(k), key=lambda i: (-weights[i], (i - tie_seed) % k))[:n_blocks]
        ranked.sort()
        out: list[tuple[int, int, int]] = []
        cur = pg0
        for idx in ranked:
            cnt = min(pg1 - cur, 4)
            if cnt > 0:
                out.append((idx, cur, cnt))
                cur += cnt
        return out
    exact = [n_blocks * (max(1e-9, float(w)) / tot_w) for w in weights]
    alloc = [int(math.floor(x)) for x in exact]
    rem = n_blocks - sum(alloc)
    for i in sorted(range(k), key=lambda j: (-(exact[j] - alloc[j]), -weights[j], j))[:rem]:
        alloc[i] += 1
    out = []
    cur = pg0
    for i, nb in enumerate(alloc):
        if nb <= 0 or cur >= pg1:
            continue
        cnt = min(pg1 - cur, nb * 4)
        if cnt > 0:
            out.append((i, cur, cnt))
            cur += cnt
    return out


def _build_stage_flow_slices(
    fabric: InterconnectFabric,
    p_eps: Sequence[Any],
    flow_pairs: Sequence[tuple[int, int, int]],
    *,
    shard_pages: int,
    strip_count: int,
    multipath: int,
    stage_idx: int,
    use_dev: bool,
) -> tuple[StageFlowSlice, ...]:
    """Lower exact Edmonds-Karp ``fabric.max_flow_paths`` decomposition into deterministic ``StageFlowSlice``s."""
    if not flow_pairs or shard_pages <= 0:
        return ()
    ep_to_rank: dict[Any, int] = {ep: r for r, ep in enumerate(p_eps)}
    part_set = frozenset(p_eps)
    all_eps: set[Any] = set()
    dir_links: dict[tuple[Any, Any], list[InterconnectLink]] = {}
    for lk in fabric.links:
        if not use_dev and lk.is_intra_node:
            continue
        u: Any = (int(lk.src_node), int(lk.src_device)) if use_dev else int(lk.src_node)
        v: Any = (int(lk.dst_node), int(lk.dst_device)) if use_dev else int(lk.dst_node)
        all_eps.add(u); all_eps.add(v)
        dir_links.setdefault((u, v), []).append(lk)
    forbidden = frozenset(all_eps - part_set)
    link_cable_idx: dict[tuple[Any, Any, str], int] = {}
    for (u, v), lks in dir_links.items():
        for ci, lk in enumerate(sorted(lks, key=lambda x: x.link_id)):
            link_cable_idx[(u, v, lk.link_id)] = ci

    path_cache: dict[tuple[int, int, int], list[tuple[tuple[int, ...], tuple[int, ...], float]]] = {}
    def _paths_for(sr: int, dr: int) -> list[tuple[tuple[int, ...], tuple[int, ...], float]]:
        ck = (sr, dr, int(multipath != 0))
        if ck in path_cache:
            return path_cache[ck]
        raw = fabric.max_flow_paths([p_eps[sr]], [p_eps[dr]], max_hops=4, forbidden_nodes=forbidden, include_intra_node=use_dev)
        if not raw:
            raw = fabric.max_flow_paths([p_eps[sr]], [p_eps[dr]], max_hops=8, forbidden_nodes=forbidden, include_intra_node=use_dev)
        if not raw:
            # Switched/relayed fabric (e.g., InfiniBand switch or PCIe switch outside participant set): allow non-participant relays.
            raw = fabric.max_flow_paths([p_eps[sr]], [p_eps[dr]], max_hops=8, forbidden_nodes=frozenset(), include_intra_node=use_dev)
        if not raw:
            raise LinearTypestateError(f"No directed fabric path from rank {sr} ({p_eps[sr]}) to rank {dr} ({p_eps[dr]}) in {fabric.fabric_id!r}")
        if multipath == 0:
            min_len = min(len(pth) for pth, _ in raw)
            sel = [(pth, bw) for pth, bw in raw if len(pth) == min_len]
        else:
            sel = list(raw)
        resolved: list[tuple[tuple[int, ...], tuple[int, ...], float]] = []
        for pth, bw in sel:
            r_seq: list[int] = [sr]
            c_seq: list[int] = []
            for lk in pth:
                u_ep: Any = (int(lk.src_node), int(lk.src_device)) if use_dev else int(lk.src_node)
                v_ep: Any = (int(lk.dst_node), int(lk.dst_device)) if use_dev else int(lk.dst_node)
                if v_ep in ep_to_rank:
                    r_seq.append(ep_to_rank[v_ep])
                    c_seq.append(link_cable_idx[(u_ep, v_ep, lk.link_id)])
            resolved.append((tuple(r_seq), tuple(c_seq), float(bw)))
        path_cache[ck] = resolved
        return resolved

    sc = max(1, int(strip_count))
    pps = max(1, shard_pages // sc)
    out: list[StageFlowSlice] = []
    for s_r, d_r, src_pg_base in flow_pairs:
        paths = _paths_for(s_r, d_r)
        weights = [bw for _, _, bw in paths]
        slot_cur = 0
        for st in range(sc):
            pg0 = st * pps
            pg1 = shard_pages if st == sc - 1 else (pg0 + pps)
            for pi, spg, npg in _slice_pages_proportional(pg0, pg1, weights, tie_seed=stage_idx):
                p_ranks, c_idxs, bw = paths[pi]
                out.append(StageFlowSlice(s_r, d_r, src_pg_base, st, p_ranks, c_idxs, spg, npg, slot_cur, bw))
                slot_cur += 1
    return tuple(out)


def _wire_codec_shard_pages(raw_bytes: int, elem_bytes: int, wire_codec: str, page_bytes: int) -> int:
    wc = str(wire_codec or "bf16").strip().lower()
    if wc == "had8":
        n_blks = max(1, (max(1, int(raw_bytes) // max(1, int(elem_bytes))) + 63) // 64)
        return max(1, (n_blks + 59) // 60)
    if wc == "had6_pk":
        n_blks = max(1, (max(1, int(raw_bytes) // max(1, int(elem_bytes))) + 63) // 64)
        return max(1, (n_blks + 75) // 76)
    return max(1, (max(1, int(raw_bytes)) + max(1, int(page_bytes)) - 1) // max(1, int(page_bytes)))


def solve_collective_execution_plan(
    *, rows: int, cols: int, elem_bytes: int, wire_ratio: float, is_packed_wire: bool, grid_row: int,
    producer_compute_us: float, fabric: InterconnectFabric, participants: Sequence[Placement], rank: int = 0,
    node_arches: Optional[Mapping[int, NodeArch]] = None, dma_caps: Optional[DmaDriverCaps] = None,
    remaining_ring_slots: int = 1024, allow_factorize: bool = True, allow_strips: bool = True,
    pages_per_frame_override: Optional[int] = None, producer_k: int = 0, producer_bpe: float = 8.5,
    collective_kind: str = "allreduce", root_rank: int = 0, src_rank: int = 0, dst_rank: int = 1,
    in_bytes: Optional[int] = None, out_bytes: Optional[int] = None, forced_strip_count: Optional[int] = None,
    wire_codec: str = "bf16",
) -> CollectiveExecutionPlan:
    """Backend-agnostic AOT collective & streaming-tile polytope solver for any world size W >= 2."""
    ck = str(collective_kind or "allreduce").strip().lower()
    wc_norm = str(wire_codec or "bf16").strip().lower()
    is_comp_wc = wc_norm in ("had8", "had6_pk")
    ws, pn, my_r = len(participants), [int(p.node_id) for p in participants], max(0, min(int(rank), max(0, len(participants) - 1)))
    row_bytes_v = max(1, int(cols) * max(1, int(elem_bytes)))
    tot_in_b = int(in_bytes) if in_bytes is not None else max(1, int(rows) * row_bytes_v)
    tot_out_b = int(out_bytes) if out_bytes is not None else tot_in_b
    if ws <= 1 or rows <= 0 or cols <= 0:
        return CollectiveExecutionPlan((), 0.0, pn[0] if pn else 0, 1, tuple(pn), ck, ws, tot_in_b, tot_out_b, max(1, int(elem_bytes)), row_bytes_v, wire_codec=wc_norm)
    caps = _resolve_fabric_dma_caps(fabric, dma_caps)
    pbytes, bstride, gslots, mstrips, rem_sl0 = max(1, int(caps.page_bytes)), max(1, int(caps.bulk_stride_pages)), max(1, int(caps.gen_slots)), max(1, int(caps.max_row_strips)), max(0, int(remaining_ring_slots))
    arches = {**dict(getattr(fabric, "node_arches", None) or {}), **({int(k): v for k, v in node_arches.items()} if node_arches else {})}
    bn_nid, bn_c, p_arches = pn[0], -1.0, []
    p_codec = CodecStructure(bpe_payload=float(producer_bpe))
    for nid in pn:
        if (a := arches.get(nid)) is not None:
            p_arches.append(a)
            if (eu := float(derive_local_linear_cost(a, p_codec, max(1, int(rows)), max(1, int(cols)), max(1, int(producer_k or cols))).time_us)) > bn_c: bn_c, bn_nid = eu, nid
    comp_us, min_fq = max(0.0, float(producer_compute_us)) or (bn_c if producer_k > 0 and bn_c > 0.0 else 0.0), max((max(1, int(a.fwht_quantum)) for a in p_arches), default=64)
    use_dev = len(set(pn)) < ws
    p_eps: list[Any] = [(int(p.node_id), int(p.device_id)) for p in participants] if use_dev else list(pn)
    all_fab_eps = frozenset(
        ep for lk in fabric.links if (use_dev or not lk.is_intra_node)
        for ep in (((int(lk.src_node), int(lk.src_device)), (int(lk.dst_node), int(lk.dst_device))) if use_dev else (int(lk.src_node), int(lk.dst_node)))
    )
    forbidden_relays = all_fab_eps - frozenset(p_eps)
    dir_bw: dict[tuple[Any, Any], float] = {}
    for lk in fabric.links:
        if use_dev or not lk.is_intra_node:
            k2 = ((int(lk.src_node), int(lk.src_device)), (int(lk.dst_node), int(lk.dst_device))) if use_dev else (int(lk.src_node), int(lk.dst_node))
            dir_bw[k2] = dir_bw.get(k2, 0.0) + float(lk.effective_bw_gbs())
    fcache, ccache, lscache = {}, {}, {}
    def _flow(nu: Any, nv: Any) -> float:
        if nu == nv: return 0.0
        if (nu, nv) not in fcache:
            ps = fabric.max_flow_paths([nu], [nv], max_hops=4, forbidden_nodes=forbidden_relays, include_intra_node=use_dev) or fabric.max_flow_paths([nu], [nv], max_hops=8, forbidden_nodes=frozenset(), include_intra_node=use_dev)
            fcache[(nu, nv)] = sum(bw for _, bw in ps)
        return fcache[(nu, nv)]
    def _cflow(sa: Sequence[Any], sb: Sequence[Any]) -> float:
        ka, kb = tuple(sorted(set(sa))), tuple(sorted(set(sb)))
        if not ka or not kb or (set(ka) & set(kb)): return 0.0
        if (ka, kb) not in ccache:
            ps = fabric.max_flow_paths(ka, kb, max_hops=4, forbidden_nodes=forbidden_relays, include_intra_node=use_dev) or fabric.max_flow_paths(ka, kb, max_hops=8, forbidden_nodes=frozenset(), include_intra_node=use_dev)
            ccache[(ka, kb)] = sum(bw for _, bw in ps)
        return ccache[(ka, kb)]
    topo = fabric.to_topology_graph(include_intra_node=True) if use_dev else fabric.to_topology_graph(pn)
    cluster = ClusterGraph(tuple((ep, arches.get(ep[0] if use_dev else ep, p_arches[0] if p_arches else RTX_5090_NODE)) for ep in topo.nodes), topo) if len(topo.nodes) >= 2 else None
    all_r, all_s, fcuts_l, seen_c = tuple(range(ws)), frozenset(range(ws)), [], set()
    for gc in range(2, ws // 2 + 1) if ws >= 4 else ():
        if ws % gc == 0:
            for gr in _partition_ranks_balanced(all_r, gc, p_eps, dir_bw, _flow):
                sa, sb = frozenset(gr), all_s - frozenset(gr)
                if sa and sb and (ck2 := frozenset((sa, sb))) not in seen_c: seen_c.add(ck2); fcuts_l.append((sa, sb))
    fcuts = tuple(fcuts_l)
    def _get_ls(sr: int, prs: tuple[int, ...]) -> Optional[CrossingLinkSummary]:
        if cluster is None or not prs: return None
        if (sr, prs) not in lscache:
            if not (peps := tuple(p_eps[pr] for pr in prs if p_eps[pr] != p_eps[sr])): return None
            lscache[(sr, prs)] = extract_link_summary_from_cluster(cluster, p_eps[sr], peps)
        return lscache[(sr, prs)]
    def _route(sr: int, prs: tuple[int, ...], ppf: int, mp: int) -> tuple[dict[str, int], ...]:
        if mp == 0 or not prs or ppf <= 0: return ()
        sep, pset, oe, rel = p_eps[sr], set(pn), [], False
        for pr in prs:
            paths = fabric.max_flow_paths([sep], [p_eps[pr]], max_hops=3, forbidden_nodes=forbidden_relays, include_intra_node=use_dev)
            if not paths or (tbw := sum(bw for _, bw in paths)) <= 0.0: return ()
            rel = rel or any(len(pth) > 1 or any(lk.dst_node not in pset for lk in pth[:-1]) for pth, _ in paths)
            ap = 0
            for pi, (pth, bw) in enumerate(paths):
                if (cnt := (ppf - ap) if pi + 1 == len(paths) else max(0, min(ppf - ap, int(round(ppf * (bw / tbw)))))) > 0:
                    oe.append({"dst_rank": int(pr), "relay_node": int(pth[0].dst_node) if len(pth) > 1 else 0, "page_start": ap, "page_count": cnt}); ap += cnt
        return tuple(oe) if rel else ()
    def _solve_st(pms: Sequence[int], sr: int, sg: int, sc: float, allow_s: bool, asl: int, eppf: Optional[int] = None, efb: Optional[float] = None, forced_s: Optional[int] = None) -> tuple[int, int, int, float, int]:
        fb = max(1.0, float(efb)) if efb is not None else max(1.0, float(sr) * float(cols) * float(wire_ratio))
        ppf = max(1, int(eppf)) if eppf is not None else max(1, int(math.ceil(fb / float(pbytes))))
        bye, max_h, min_h, max_p, max_rel, min_dp, max_emp, min_mh, min_mp, min_db, cohs = False, 0, 0, 0, 0, 1024, 0, float("inf"), float("inf"), float("inf"), set()
        for u in range(ws):
            pm = int(pms[u])
            if not (pu := tuple(r for r in range(ws) if r != u and (pm == 0 or ((pm >> r) & 1) != 0))): bye = True; continue
            cohs.add(tuple(sorted((u, *pu))))
            if (ls := _get_ls(u, pu)) is None: continue
            max_h, min_h, max_p, max_rel, min_dp, max_emp = max(max_h, int(ls.max_hop)), max(min_h, int(ls.min_hop)), max(max_p, int(ls.n_peers)), max(max_rel, int(ls.n_relayed_peers)), min(min_dp, max(1, int(ls.n_direct_ports))), max(max_emp, int(ls.extra_mp_hops))
            min_mh, min_mp, min_db = min(min_mh, max(1e-6, float(ls.min_hop_bw_gbs))), min(min_mp, max(1e-6, float(ls.mp_bw_gbs))), min(min_db, max(1e-6, float(ls.db_gather_bw_gbs)))
        if max_p == 0: return (TRANSPORT_DIRECT_RING, 1, 0, round(sc, 4), 0)
        min_mh = min_mh if math.isfinite(min_mh) else min((float(lk.effective_bw_gbs()) for lk in fabric.links), default=1.0)
        min_mp, min_db, min_dp = (min_mp if math.isfinite(min_mp) else min_mh), (min_db if math.isfinite(min_db) else (min_mp if math.isfinite(min_mp) else min_mh)), max(1, min_dp if min_dp < 1024 else 1)
        cw = 0.0
        for g in cohs:
            if len(g) == 2: cw = max(cw, fb / (max(1e-6, _flow(p_eps[g[0]], p_eps[g[1]])) * 1e3))
            elif len(g) >= 3:
                ha = len(g) // 2
                bi = _partition_ranks_balanced(g, ha, p_eps, dir_bw, _flow) if (len(g) >= 4 and len(g) % 2 == 0) else (g[:ha], g[ha:])
                cw = max(cw, (float(max(len(bi[0]), len(bi[1]))) * fb) / (max(1e-6, _cflow([p_eps[r] for r in bi[0]], [p_eps[r] for r in bi[1]])) * 1e3))
        for ca, cb in fcuts:
            lab, lba = sum(len(set(g) & ca) for g in cohs if (set(g) & ca) and (set(g) & cb)), sum(len(set(g) & cb) for g in cohs if (set(g) & ca) and (set(g) & cb))
            if lab or lba:
                ea, eb = [p_eps[r] for r in ca], [p_eps[r] for r in cb]
                cw = max(cw, (lab * fb) / (max(1e-6, _cflow(ea, eb)) * 1e3), (lba * fb) / (max(1e-6, _cflow(eb, ea)) * 1e3))
        mp_base, _ = solve_multipath_flow(caps, ppf, min_h, min_mh, min_mp, max_emp)
        wus_base = max(fb / (max(1e-6, min_mp if mp_base else min_mh) * 1e3), cw if mp_base else cw * (min_mp / max(1e-6, min_mh)))
        bu = sc + wus_base + (max_h + (max_emp if mp_base else 0)) * float(caps.hop_alpha_us) + float(caps.doorbell_alpha_us)
        bm, bs, bmp, bsl = TRANSPORT_DIRECT_RING, 1, int(mp_base), gslots if asl >= gslots else 0
        if bye or is_packed_wire or asl < gslots: return (bm, bs, bmp, round(bu, 4), bsl)
        strip_align = min(4, bstride)
        cand_s = [1] + ([s for s in range(2, min(mstrips, int(sg), ppf) + 1) if sg % s == 0 and ppf % s == 0 and (ppf // s) >= 8 and (ppf // s) % strip_align == 0 and gslots * s <= asl] if allow_s and sg >= 2 else [])
        if forced_s is not None:
            fs = int(forced_s)
            cand_s = [fs] if fs in cand_s else [max((s for s in cand_s if s <= fs), default=1)]
            bu = float("inf")
        for s in cand_s:
            sp = max(1, ppf // s)
            mps, _ = solve_multipath_flow(caps, sp, min_h, min_mh, min_mp, max_emp)
            wus = max(fb / (max(1e-6, min_mp if mps else min_mh) * 1e3), cw if mps else cw * (min_mp / max(1e-6, min_mh)))
            if (ts := (max(sc + wus / s, sc / s + wus) if (sc > 0.0 and s > 1) else (sc + wus)) + (max_h + (max_emp if mps else 0)) * float(caps.hop_alpha_us) + s * float(caps.doorbell_alpha_us) + 0.05 * (s - 1)) < bu - 1e-9:
                bu, bm, bs, bmp, bsl = ts, TRANSPORT_DIRECT_RING, int(s), int(mps), gslots * int(s)
        return (bm, bs, bmp, round(bu, 4), bsl)
    def _mk(
        idx: int, role: str, all_pms: Sequence[int], all_rx_offs: Sequence[int], all_tx_offs: Sequence[int],
        rcnt: int, skip: int, res: tuple[int, int, int, float, int], src_s: int, own_s: int, dfin: bool,
        *, eppf: Optional[int] = None, st_ck: str = "allreduce", shard_b_ov: Optional[int] = None,
        tx_pages_ov: Optional[int] = None, flow_pairs_ov: Optional[Sequence[tuple[int, int, int]]] = None,
    ) -> CollectiveStagePlan:
        tm, sc, mp, est, sl = res
        pm = int(all_pms[my_r])
        roff, tx = int(all_rx_offs[my_r]), int(all_tx_offs[my_r])
        prs = tuple(r for r in range(ws) if r != my_r and (pm == 0 or ((pm >> r) & 1) != 0))
        sh_b = int(shard_b_ov) if shard_b_ov is not None else max(1, int(round(rcnt * cols * float(wire_ratio))))
        ppf = max(1, int(eppf)) if eppf is not None else max(1, (sh_b + pbytes - 1) // pbytes)
        tx_p = int(tx_pages_ov) if tx_pages_ov is not None else ppf
        if flow_pairs_ov is not None:
            fpairs = tuple(flow_pairs_ov)
        else:
            fpairs = tuple(
                (u, v, 0) for u in range(ws) for v in range(ws)
                if u != v and (int(all_pms[u]) == 0 or ((int(all_pms[u]) >> v) & 1) != 0)
            )
        fslices = _build_stage_flow_slices(
            fabric, p_eps, fpairs, shard_pages=ppf, strip_count=sc, multipath=mp, stage_idx=idx, use_dev=use_dev,
        )
        return CollectiveStagePlan(
            idx, role, pm, roff, rcnt, skip, sc, tm, mp, _route(my_r, prs, ppf, mp), est, tx, src_s, own_s, dfin, sl,
            collective_kind=st_ck, shard_bytes=sh_b, shard_pages=ppf, tx_pages=tx_p,
            all_peer_masks=tuple(int(x) for x in all_pms),
            all_rx_row_offsets=tuple(int(x) for x in all_rx_offs),
            all_tx_row_offsets=tuple(int(x) for x in all_tx_offs),
            flow_slices=fslices, root_rank=int(root_rank) % ws, src_rank=int(src_rank) % ws, dst_rank=int(dst_rank) % ws,
            wire_codec=wc_norm,
        )

    fmask = (1 << ws) - 1
    ppf_ov = max(1, int(pages_per_frame_override)) if pages_per_frame_override is not None else None
    if ck != "allreduce":
        rr, sr_p, dr_p = int(root_rank) % ws, int(src_rank) % ws, int(dst_rank) % ws
        if ck == "reducescatter":
            sh_b = tot_out_b if tot_in_b >= ws * tot_out_b else max(1, tot_in_b // ws)
            sh_p = ppf_ov if ppf_ov is not None else _wire_codec_shard_pages(sh_b, elem_bytes, wc_norm, pbytes)
            tx_p = ws * sh_p
            pms_c = [fmask] * ws
            fpairs_c = [(u, v, v * sh_p) for u in range(ws) for v in range(ws) if u != v]
            st_allow_s = False
        elif ck == "allgather":
            sh_b = tot_in_b if tot_out_b >= ws * tot_in_b else max(1, tot_out_b // ws)
            sh_p = ppf_ov if ppf_ov is not None else _wire_codec_shard_pages(sh_b, elem_bytes, wc_norm, pbytes)
            tx_p = sh_p
            pms_c = [fmask] * ws
            fpairs_c = [(u, v, 0) for u in range(ws) for v in range(ws) if u != v]
            st_allow_s = False
        elif ck == "all_to_all":
            sh_b = max(1, min(tot_in_b, tot_out_b) // ws)
            sh_p = ppf_ov if ppf_ov is not None else _wire_codec_shard_pages(sh_b, elem_bytes, wc_norm, pbytes)
            tx_p = ws * sh_p
            pms_c = [fmask] * ws
            fpairs_c = [(u, v, v * sh_p) for u in range(ws) for v in range(ws) if u != v]
            st_allow_s = False
        elif ck == "broadcast":
            sh_b = max(1, min(tot_in_b, tot_out_b))
            sh_p = ppf_ov if ppf_ov is not None else _wire_codec_shard_pages(sh_b, elem_bytes, wc_norm, pbytes)
            tx_p = sh_p
            pms_c = [fmask if u == rr else ((1 << u) | (1 << rr)) for u in range(ws)]
            fpairs_c = [(rr, v, 0) for v in range(ws) if v != rr]
            st_allow_s = bool(allow_strips)
        elif ck == "p2p":
            sh_b = max(1, min(tot_in_b, tot_out_b))
            sh_p = ppf_ov if ppf_ov is not None else _wire_codec_shard_pages(sh_b, elem_bytes, wc_norm, pbytes)
            tx_p = sh_p
            pms_c = [((1 << sr_p) | (1 << dr_p)) if u in (sr_p, dr_p) else (1 << u) for u in range(ws)]
            fpairs_c = [] if sr_p == dr_p else [(sr_p, dr_p, 0)]
            st_allow_s = bool(allow_strips)
        else:
            raise ValueError(f"Unsupported collective_kind={collective_kind!r}")
        wire_fb = float(sh_p * pbytes) if is_comp_wc else float(sh_b)
        res = _solve_st(pms_c, rows, max(1, int(grid_row)), comp_us, st_allow_s, rem_sl0, sh_p, wire_fb, forced_strip_count)
        st0 = _mk(0, "flat", pms_c, [0] * ws, [0] * ws, int(rows), 0, res, -1, -1, True, eppf=sh_p, st_ck=ck, shard_b_ov=sh_b, tx_pages_ov=tx_p, flow_pairs_ov=fpairs_c)
        return CollectiveExecutionPlan((st0,), round(res[3], 4), int(bn_nid), res[1], tuple(pn), ck, ws, tot_in_b, tot_out_b, max(1, int(elem_bytes)), row_bytes_v, wire_codec=wc_norm)

    best = None
    can_fact = allow_factorize and (is_comp_wc or not is_packed_wire) and forced_strip_count is None
    for chain in (_enumerate_divisor_chains(ws, max_depth=3) if can_fact else [()]):
        if chain:
            pg = math.prod(chain)
            if rows % pg != 0 or (lh := rows // pg) < 1 or (lh * cols) % min_fq != 0: continue
            if not is_comp_wc and (lh * cols * max(1, int(elem_bytes))) % pbytes != 0: continue
        if not chain:
            sh_b_f = max(1, min(tot_in_b, tot_out_b)) if in_bytes is not None else max(1, int(rows * cols * max(1, int(elem_bytes))))
            ep_f = ppf_ov if ppf_ov is not None else _wire_codec_shard_pages(sh_b_f, elem_bytes, wc_norm, pbytes)
            wire_fb_f = float(ep_f * pbytes) if is_comp_wc else float(sh_b_f)
            res = _solve_st([fmask] * ws, rows, max(1, int(grid_row)), comp_us, bool(allow_strips), rem_sl0, ep_f, wire_fb_f, forced_strip_count)
            cand = CollectiveExecutionPlan(
                (_mk(0, "flat", [fmask] * ws, [0] * ws, [0] * ws, int(rows), 0, res, -1, -1, True, eppf=ep_f, st_ck="allreduce", shard_b_ov=sh_b_f),),
                round(res[3], 4), int(bn_nid), res[1], tuple(pn), "allreduce", ws, tot_in_b, tot_out_b, max(1, int(elem_bytes)), row_bytes_v, wire_codec=wc_norm,
            )
            if best is None or cand.est_us < best.est_us - 1e-9: best = cand
            continue
        cohs, lvls, valid = [all_r], [], True
        for gl in chain:
            lgr, nc = [], []
            for coh in cohs:
                grps = _partition_ranks_balanced(coh, gl, p_eps, dir_bw, _flow)
                if any(all(_flow(p_eps[gr[i]], p_eps[gr[j]]) <= 0.0 for i in range(len(gr)) for j in range(i + 1, len(gr))) for gr in grps): valid = False; break
                lgr.extend(grps); nc.extend(tuple(grps[c][pos] for c in range(len(grps))) for pos in range(gl))
            if not valid: break
            lvls.append(lgr); cohs = nc
        if not valid: continue
        rg = [{r: (gr, p) for gr in lgr for p, r in enumerate(gr)} for lgr in lvls]
        rb, srl = [{r: 0 for r in range(ws)}], [int(rows)]
        for li, gl in enumerate(chain):
            sh = srl[-1] // gl; rb.append({r: rb[-1][r] + rg[li][r][1] * sh for r in range(ws)}); srl.append(sh)
        _rms = lambda li, gl, ri: [(1 << u) if (pp := _round_robin_partner(gl, ri, rg[li][u][1])) is None else ((1 << u) | (1 << rg[li][u][0][pp])) for u in range(ws)]
        stages, rsl, cus, pout = [], rem_sl0, 0.0, -1
        for li, gl in enumerate(chain):
            sh, nr, ss, os_i = srl[li + 1], (gl - 1 if gl % 2 == 0 else gl), pout, pout
            st_sh_b = max(1, int(sh) * int(cols) * max(1, int(elem_bytes)))
            st_eppf = max(1, ppf_ov // max(1, int(rows) // max(1, sh))) if ppf_ov is not None else _wire_codec_shard_pages(st_sh_b, elem_bytes, wc_norm, pbytes)
            st_wire_fb = float(st_eppf * pbytes) if is_comp_wc else float(st_sh_b)
            for ri in range(nr):
                pm = _rms(li, gl, ri); res = _solve_st(pm, sh, 1, 0.0, False, rsl, eppf=st_eppf, efb=st_wire_fb); rsl, cus = max(0, rsl - res[4]), cus + res[3]
                rx_offs = [rb[li][u] + rg[li][u][1] * sh for u in range(ws)]
                tx_offs = [rb[li][u] + (rg[li][u][1] if (pp_u := _round_robin_partner(gl, ri, rg[li][u][1])) is None else pp_u) * sh for u in range(ws)]
                stages.append(_mk(len(stages), "reduce_scatter", pm, rx_offs, tx_offs, sh, 0, res, ss, os_i, False, eppf=st_eppf, st_ck="allreduce", shard_b_ov=st_sh_b)); os_i = len(stages) - 1
            pout = os_i
        lh, pmc = srl[-1], [0] * ws
        for coh in cohs:
            cm = sum(1 << u for u in coh)
            for u in coh: pmc[u] = cm
        cut_sh_b = max(1, int(lh) * int(cols) * max(1, int(elem_bytes)))
        cut_eppf = max(1, ppf_ov // max(1, int(rows) // max(1, lh))) if ppf_ov is not None else _wire_codec_shard_pages(cut_sh_b, elem_bytes, wc_norm, pbytes)
        cut_wire_fb = float(cut_eppf * pbytes) if is_comp_wc else float(cut_sh_b)
        res = _solve_st(pmc, lh, 1, 0.0, False, rsl, eppf=cut_eppf, efb=cut_wire_fb); rsl, cus = max(0, rsl - res[4]), cus + res[3]
        cut_offs = [rb[-1][u] for u in range(ws)]
        stages.append(_mk(len(stages), "cut_exchange", pmc, cut_offs, cut_offs, lh, 0, res, pout, pout, True, eppf=cut_eppf, st_ck="allreduce", shard_b_ov=cut_sh_b))
        for li in range(len(chain) - 1, -1, -1):
            gl, sh = chain[li], srl[li + 1]
            nr = gl - 1 if gl % 2 == 0 else gl
            st_sh_b = max(1, int(sh) * int(cols) * max(1, int(elem_bytes)))
            st_eppf = max(1, ppf_ov // max(1, int(rows) // max(1, sh))) if ppf_ov is not None else _wire_codec_shard_pages(st_sh_b, elem_bytes, wc_norm, pbytes)
            st_wire_fb = float(st_eppf * pbytes) if is_comp_wc else float(st_sh_b)
            for ri in range(nr):
                pm = _rms(li, gl, ri); res = _solve_st(pm, sh, 1, 0.0, False, rsl, eppf=st_eppf, efb=st_wire_fb); rsl, cus = max(0, rsl - res[4]), cus + res[3]
                tx_offs = [rb[li][u] + rg[li][u][1] * sh for u in range(ws)]
                rx_offs = [tx_offs[u] if (pp_u := _round_robin_partner(gl, ri, rg[li][u][1])) is None else (rb[li][u] + pp_u * sh) for u in range(ws)]
                pp_me = _round_robin_partner(gl, ri, rg[li][my_r][1]); bye = pp_me is None
                stages.append(_mk(len(stages), "all_gather", pm, rx_offs, tx_offs, sh, 0 if bye else 2, res, -1, -1, not bye, eppf=st_eppf, st_ck="allreduce", shard_b_ov=st_sh_b))
        if best is None or (cand := CollectiveExecutionPlan(tuple(stages), round(comp_us + cus, 4), int(bn_nid), 1, tuple(pn), "allreduce", ws, tot_in_b, tot_out_b, max(1, int(elem_bytes)), row_bytes_v, wire_codec=wc_norm)).est_us < best.est_us - 1e-9: best = cand
    assert best is not None
    return best


__all__ = [
    "ORTHO_INVARIANT_ENDPOINTS", "AliasSlice", "AsyncOp", "ClusterCollectiveSpec",
    "CollectiveExecutionPlan", "CollectiveOp", "CollectiveStagePlan", "CollectiveStageToken",
    "InterconnectFabric", "InterconnectLink", "LinearTypestateError", "MemorySpace", "OrthoTransformKind",
    "PCIE5_X16_P2P_LINK", "Placement", "RowOpKind", "StageFlowSlice", "StratumPackKind", "SyncDomain", "TB5_MESH0_RDMA_LINK",
    "TileIndexMap", "TileIndexMapKind", "TileOpExpr", "TileStageToken", "TileTransferEdge",
    "TileTransferGraph", "TransferMechanism", "VirtualChannel",
    "WIRE_CODEC_BF16", "WIRE_CODEC_HAD6_PK", "WIRE_CODEC_HAD8", "WIRE_CODEC_HAD8_GATHER", "WIRE_CODEC_RAW_U8",
    "WireCodecSpec", "adjoint_collective_op", "adjoint_tile_transfer_edge", "adjoint_tile_transfer_graph",
    "ir_ortho", "ir_pack", "ir_row_op", "ir_source",
    "solve_collective_execution_plan", "verify_disjoint_aliases",
    "verify_linear_collective_tokens", "verify_linear_tokens", "verify_solved_sync_edges",
]
