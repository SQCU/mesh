# SPDX-License-Identifier: Apache-2.0
"""Fabric Topology, Tile Transfer Graph, Coflow, & Linear Collective Typestate IR."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations, permutations
import math
from typing import Any, Mapping, Optional, Sequence
from .abi_schema import is_compressed_wire_codec, resolve_wire_page_spec
from .algebra import ALG_C0_COMM, ALG_C2_INTERVAL, RED_SUM_F32, RED_SUM_HAD_I6, RED_SUM_HAD_I8, AlgebraicOp
from .basis_gauge_types import SyncEdge, SyncTypestateError, verify_solved_sync_edges as _verify_sync_edges_bg
from .codec_algebra import (
    ATOM_INT8, ATOM_INT6, ATOM_WIRE_BF16, RAD_FWHT64_BASIS, CodecDescriptor, CodecExpr, OrthoWrap,
    infer_wire_codec_expr, lower_expr_to_descriptor, project_wire_codec_expr, resolve_wire_codec_fields,
)
from .hardware_model import (
    TRANSPORT_DIRECT_RING, ClusterGraph, CodecStructure, CrossingLinkSummary, DieFabricCaps,
    DmaDriverCaps, InterDieSyncContract, NodeArch, derive_local_linear_cost, extract_link_summary_from_cluster,
    resolve_node_arch_from_model, resolve_transport_profile, solve_inter_die_overlap, solve_multipath_flow,
)
from .topology import DirectedLink, TopologyGraph

class LinearTypestateError(TypeError):
    """Raised when async stage tokens violate linearity or storage aliases overlap in time."""
@dataclass(frozen=True)
class TileStageToken: token_id: str; stage_id: int; phase_bit: int; buf_name: str; byte_offset: int; byte_len: int
@dataclass(frozen=True)
class AsyncOp: kind: str; token: TileStageToken; uses_hw_oob_zero: bool = False
@dataclass(frozen=True)
class AliasSlice: space: str; name: str; byte_offset: int; byte_len: int; live_start: int; live_end: int
def _wire_red_op(name: str, basis: str) -> int:
    return RED_SUM_F32 if basis != "fwht64" else (RED_SUM_HAD_I8 if name in ("had8", "had8_gather", "had_int8") else (RED_SUM_HAD_I6 if name in ("had6_pk", "had_int6_pk") else RED_SUM_F32))

@dataclass(frozen=True)
class WireCodecSpec:
    """Typed network wire codec thin view projected over ``codec_algebra.CodecExpr``."""
    name: str; red_op: int = -1; bits_per_elem: float = -1.0; basis: str = ""; codec_expr: CodecExpr | None = None
    def __post_init__(self) -> None:
        d_name, eff_basis, eff_bpe, expr = resolve_wire_codec_fields(self.name, self.bits_per_elem, self.basis, self.codec_expr)
        eff_red = self.red_op if self.red_op >= 0 else (_wire_red_op(d_name, eff_basis) if self.codec_expr is not None else RED_SUM_F32)
        for k, v in (("red_op", eff_red), ("bits_per_elem", eff_bpe), ("basis", eff_basis), ("codec_expr", expr)): object.__setattr__(self, k, v)
    @classmethod
    def from_codec_expr(cls, expr: CodecExpr, *, name: str | None = None, red_op: int | None = None, bits_per_elem: float | None = None) -> WireCodecSpec:
        dn, db, dbpe, _ = project_wire_codec_expr(expr)
        return cls(dn if name is None else name, _wire_red_op(dn, db) if red_op is None else int(red_op), dbpe if bits_per_elem is None else float(bits_per_elem), db, expr)
    def to_codec_expr(self) -> CodecExpr: return self.codec_expr if self.codec_expr is not None else infer_wire_codec_expr(self.name, self.bits_per_elem, self.basis)
    bytes_per_elem = property(lambda self: self.bits_per_elem / 8.0)
    is_orthogonal = property(lambda self: self.basis not in ("", "id", "identity"))
    is_zero_elided = property(lambda self: self.bits_per_elem <= 0.0)
    block_elems = property(lambda self: 1 if self.name.strip().lower() == "raw_u8" else project_wire_codec_expr(self.to_codec_expr())[3])
    block_bytes = property(lambda self: 0 if self.is_zero_elided else int(math.ceil(self.block_elems * self.bytes_per_elem)))
    codec_descriptor = property(lambda self: lower_expr_to_descriptor(self.to_codec_expr()))
    def wire_row_bytes(self, row_elems: int) -> int: return 0 if (self.is_zero_elided or row_elems <= 0) else int(math.ceil(int(row_elems) * self.bytes_per_elem))

WIRE_CODEC_RAW_U8 = WireCodecSpec.from_codec_expr(ATOM_INT8, name="raw_u8", red_op=RED_SUM_F32, bits_per_elem=8.0)
WIRE_CODEC_BF16 = WireCodecSpec.from_codec_expr(ATOM_WIRE_BF16, name="bf16")
WIRE_CODEC_HAD8 = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), name="had8", bits_per_elem=8.5)
WIRE_CODEC_HAD6_PK = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), name="had6_pk", bits_per_elem=6.5)
WIRE_CODEC_HAD8_GATHER = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), name="had8_gather", bits_per_elem=8.5)

class MemorySpace(str, Enum): REG = "reg"; SMEM = "sram"; HBM = "hbm"; UNIFIED = "unified"
@dataclass(frozen=True)
class Placement: node_id: int = 0; device_id: int = 0; space: MemorySpace = MemorySpace.HBM
class TileIndexMapKind(str, Enum): CONTIGUOUS = "contiguous"; GATHER = "gather"; SCATTER = "scatter"
@dataclass(frozen=True)
class TileIndexMap: kind: TileIndexMapKind = TileIndexMapKind.CONTIGUOUS; index_buf: str = ""; count_buf: str = ""
class RowOpKind(str, Enum): IDENTITY = "identity"; RMS_NORM = "rms_norm"; RESIDUAL_RMS_NORM = "residual_rms_norm"; SWIGLU = "swiglu"; GEGLU = "geglu"
class OrthoTransformKind(str, Enum): IDENTITY = "identity"; FWHT64 = "fwht64"
class StratumPackKind(str, Enum):
    STORE_BF16 = "store_bf16"; ROW_QUANT_I8 = "row_quant_i8"; ROW_QUANT_FP8 = "row_quant_fp8"
    TENSOR_QUANT_FP8 = "tensor_quant_fp8"; COL_TRANSPOSE_FP8 = "col_transpose_fp8"
    MIXED_NVFP4 = "mixed_nvfp4"; WIRE_HAD8 = "wire_had8"; WIRE_HAD6_PK = "wire_had6_pk"
class TransferMechanism(str, Enum):
    LOCAL_SRAM_FUSED = "local_sram_fused"; POSTED_P2P_WRITE = "posted_p2p_write"; PULL_P2P_READ = "pull_p2p_read"
    HOST_PINNED_SOCKET_RAIL = "host_pinned_socket_rail"; RDMA_WRITE_IMM = "rdma_write_imm"; TB5_MESH0_RDMA_WRITE = "tb5_mesh0_rdma_write"
class SyncDomain(str, Enum):
    NONE = "none"; SYS_RELEASE_ACQUIRE = "sys_release_acquire"; HOST_PINNED_DOORBELL = "host_pinned_doorbell"
    RDMA_CQ = "rdma_cq"; MTL_SHARED_EVENT = "mtl_shared_event"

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
    link_id: str; transport: str; bandwidth_gbs: float; latency_us: float; full_duplex: bool = True; num_virtual_channels: int = 8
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
    is_intra_node = property(lambda self: self.src_node == self.dst_node)
PCIE5_X16_P2P_LINK = InterconnectLink("pcie5_p2p_0", "pcie_p2p", 56.0, 2.5, True, 8, write_bw_gbs=56.0, read_bw_gbs=22.0, preferred_mechanism=TransferMechanism.POSTED_P2P_WRITE, sync_domain=SyncDomain.SYS_RELEASE_ACQUIRE)
_TB5_PROF = resolve_transport_profile(80_000_000_000, "direct-nhi")
TB5_MESH0_RDMA_LINK = InterconnectLink("mesh0_one_sided_0", getattr(_TB5_PROF, "transport", "direct-nhi"), _TB5_PROF.rate_gbs, _TB5_PROF.latency_us, True, 8, write_bw_gbs=_TB5_PROF.rate_gbs, read_bw_gbs=_TB5_PROF.rate_gbs, preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE, sync_domain=SyncDomain.MTL_SHARED_EVENT)

# 2. TileTransferEdge, Ortho Cancellation, C2 Prefix Scan, & Adjoint Functor

_ALWAYS_HAD64_HOMOMORPHIC_MONOIDS = frozenset({"overwrite", "c0_add", "c0_sum", "sum", "add", "c1_online_softmax", "online_softmax"})
_C2_AFFINE_SCAN_MONOIDS = frozenset({"c2_affine_scan", "affine_scan"})
_C2_MATRIX_SCAN_MONOIDS = frozenset({"c2_matrix_scan", "matrix_scan"})
_C2_SCAN_MONOIDS = _C2_AFFINE_SCAN_MONOIDS | _C2_MATRIX_SCAN_MONOIDS
_HAD64_HOMOMORPHIC_MONOIDS = _ALWAYS_HAD64_HOMOMORPHIC_MONOIDS | _C2_AFFINE_SCAN_MONOIDS
ORTHO_INVARIANT_ENDPOINTS = frozenset({"rms_norm", "l2_norm", "dot_qk", "weight_absorbed_linear"})

@dataclass(frozen=True)
class TileTransferEdge:
    edge_id: str; src: Placement; dst: Placement; num_rows: int; row_elems: int
    src_index_map: TileIndexMap = field(default_factory=TileIndexMap); dst_index_map: TileIndexMap = field(default_factory=TileIndexMap)
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK; monoid_kind: str = "overwrite"; alg_class: int = ALG_C0_COMM
    aux_bytes_per_row: int = 0; compute_overlap_us: float = 0.0; preferred_chunks: int = 0
    transfer_mechanism: Optional[TransferMechanism] = None; sync_domain: Optional[SyncDomain] = None
    link_id: str = ""; tier: int = 0; depends_on: tuple[str, ...] = (); stream_depends_on: tuple[str, ...] = ()
    row_offset: int = 0; hop_parent_id: str = ""; src_basis: str = "identity"; dst_basis: str = "identity"
    skip_encode_fwht: bool = False; skip_decode_fwht: bool = False; is_block_scalar_gain: bool = True
    scan_direction: str = "forward"; operand_order: str = "peer_left"
    interval: tuple[int, int] | None = None; scan_gain_mode: str = "scalar"; transition_transpose: bool = False
    effective_scalar_gain = property(lambda self: bool(self.is_block_scalar_gain and self.scan_gain_mode not in ("diag", "matrix_wy") and self.monoid_kind.lower() not in _C2_MATRIX_SCAN_MONOIDS))
    is_local_fusable = property(lambda self: self.src.node_id == self.dst.node_id and self.src.device_id == self.dst.device_id)
    wire_bytes = property(lambda self: int(math.ceil(self.num_rows * self.row_elems * self.wire_codec.bytes_per_elem)) + self.num_rows * self.aux_bytes_per_row)

def _adjoint_index_map(imap: TileIndexMap) -> TileIndexMap:
    swap = {TileIndexMapKind.GATHER: TileIndexMapKind.SCATTER, TileIndexMapKind.SCATTER: TileIndexMapKind.GATHER}
    return replace(imap, kind=swap[imap.kind]) if imap.kind in swap else imap

def _reverse_link_id(link_id: str, src: Placement, dst: Placement) -> str:
    if not link_id or (src.node_id == dst.node_id and src.device_id == dst.device_id): return link_id
    sn, dn, sg, dg = int(src.node_id), int(dst.node_id), int(src.device_id), int(dst.device_id)
    pats = ((f"_n{sn}_to_n{dn}", f"_n{dn}_to_n{sn}"), (f"n{sn}_to_n{dn}", f"n{dn}_to_n{sn}"), (f"ws{sn + 1}_to_ws{dn + 1}", f"ws{dn + 1}_to_ws{sn + 1}")) if sn != dn else ((f"_g{sg}_to_g{dg}", f"_g{dg}_to_g{sg}"), (f"_g{sg}_g{dg}", f"_g{dg}_g{sg}"))
    return next((link_id.replace(p, r, 1) for p, r in pats if p in link_id), "")

def adjoint_tile_transfer_edge(edge: TileTransferEdge) -> TileTransferEdge | tuple[TileTransferEdge, TileTransferEdge]:
    mk = edge.monoid_kind.lower()
    base = replace(edge, src=edge.dst, dst=edge.src, link_id=_reverse_link_id(edge.link_id, edge.src, edge.dst), src_index_map=_adjoint_index_map(edge.dst_index_map), dst_index_map=_adjoint_index_map(edge.src_index_map), src_basis=edge.dst_basis, dst_basis=edge.src_basis, skip_encode_fwht=edge.skip_decode_fwht, skip_decode_fwht=edge.skip_encode_fwht)
    if mk in ("c1_online_softmax", "online_softmax"):
        c0 = replace(base, monoid_kind="c0_add", alg_class=ALG_C0_COMM, aux_bytes_per_row=0, hop_parent_id=edge.hop_parent_id or edge.edge_id)
        return (replace(c0, edge_id=f"{edge.edge_id}_bwd_dq"), replace(c0, edge_id=f"{edge.edge_id}_bwd_dkv"))
    if mk in _C2_SCAN_MONOIDS or edge.alg_class == ALG_C2_INTERVAL:
        is_m = mk in _C2_MATRIX_SCAN_MONOIDS or edge.scan_gain_mode == "matrix_wy"
        return replace(base, scan_direction="reverse" if edge.scan_direction == "forward" else "forward", operand_order="local_left" if edge.operand_order == "peer_left" else "peer_left", transition_transpose=(not edge.transition_transpose) if is_m else edge.transition_transpose)
    return base

_ADJOINT_DUAL_OPS = {
    "all_gather": "reduce_scatter", "allgather": "reduce_scatter", "local_slice": "all_gather",
    "reduce_scatter": "all_gather", "reducescatter": "all_gather", "reducescatter_sum": "all_gather",
    "broadcast": "all_reduce", "all_to_all": "all_to_all", "alltoall": "all_to_all",
    "all_to_all_dispatch": "all_to_all_combine", "ep_dispatch": "all_to_all_combine",
    "all_to_all_combine": "all_to_all_dispatch", "ep_combine": "all_to_all_dispatch",
    "p2p": "p2p", "basis_transform": "basis_transform", "codec_transcode": "codec_transcode",
}
def adjoint_collective_op(op_kind: str, *, root_rank: int | None = None, scan_direction: str = "forward") -> str | tuple[str, ...]:
    """Return the linear-algebraic adjoint collective kind(s) for a forward collective op."""
    k = str(op_kind).strip().lower()
    if k in ("affine_scan", "c2_affine_scan", "affine_scan_fwd", "affine_scan_rev"):
        return "affine_scan_rev" if (k == "affine_scan_fwd" or (k in ("affine_scan", "c2_affine_scan") and scan_direction == "forward")) else "affine_scan_fwd"
    if k in ("hier_softmax_reduce", "online_softmax", "online_softmax_cp", "c1_online_softmax"): return ("all_reduce", "reduce_scatter")
    if k in ("all_reduce", "allreduce", "allreduce_sum"): return "broadcast" if root_rank is not None else "all_reduce"
    if k in _ADJOINT_DUAL_OPS: return _ADJOINT_DUAL_OPS[k]
    raise ValueError(f"Unsupported collective op kind for adjoint: {op_kind!r}")

# 3. InterconnectFabric, Max-Flow Routing, & Hierarchical Decomposition

def _resolve_fabric_dma_caps(fabric: "InterconnectFabric", dma_caps: Optional[DmaDriverCaps] = None) -> DmaDriverCaps:
    if isinstance(dma_caps, DmaDriverCaps): return dma_caps
    if getattr(fabric, "dma_caps", None) is not None: return fabric.dma_caps  # type: ignore[return-value]
    profs = [resolve_transport_profile(int(round(max(0.05, float(lk.effective_bw_gbs())) * 8e9)), lk.transport) for lk in fabric.links]
    return DmaDriverCaps.from_transport_profiles(profs) if profs else DmaDriverCaps()

def _ep(lk: InterconnectLink, use_dev: bool, is_dst: bool = False) -> Any:
    n, d = (lk.dst_node, lk.dst_device) if is_dst else (lk.src_node, lk.src_device)
    return (int(n), int(d)) if use_dev else int(n)

@dataclass(frozen=True)
class InterconnectFabric:
    fabric_id: str; links: tuple[InterconnectLink, ...]; node_shares: tuple[tuple[int, float], ...] = ()
    dma_caps: Optional[DmaDriverCaps] = None; node_arches: dict[int, NodeArch] = field(default_factory=dict, hash=False)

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
        parsed = []
        for e in ((stat.get("map") or {}).get("links") or ()):
            if not (isinstance(e, Sequence) and not isinstance(e, (str, bytes)) and len(e) >= 2): continue
            u, v = min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))
            if len(e) <= 2 or e[2] is None or float(e[2]) <= 0.0:
                raise ValueError(f"InterconnectFabric.from_mesh_stat link ({u}, {v}) missing positive rate_bps; refusing hardcoded default")
            tr_e = str(e[3]).strip().lower() if (len(e) > 3 and e[3] is not None and str(e[3]).strip()) else peer_tr.get((u, v), "ibv")
            parsed.append((u, v, int(e[2]), tr_e))
        parsed.sort()
        profs, links = [], []
        for i, (u, v, bps, tr_e) in enumerate(parsed):
            prof = resolve_transport_profile(bps, tr_e); profs.append(prof)
            bw, lat, trn = float(prof.rate_gbs), float(prof.latency_us), getattr(prof, "transport", tr_e)
            links.extend(InterconnectLink(f"mesh0_c{i}_n{s}_to_n{d}", trn, bw, lat, True, int(num_virtual_channels), s, d, 0, 0, bw, bw, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT) for s, d in ((u, v), (v, u)))
        arches: dict[int, NodeArch] = {}
        for nd in stat.get("nodes") or ():
            if not isinstance(nd, Mapping) or nd.get("node") is None: continue
            nid, ms = int(nd["node"]), str(nd.get("model") or "").strip()
            if ms: arches[nid] = resolve_node_arch_from_model(ms)
            elif fallback_node_arch is not None: arches[nid] = fallback_node_arch
        return cls(fabric_id, tuple(links), dma_caps=DmaDriverCaps.from_transport_profiles(profs, structural=raw_s), node_arches=arches)

    def max_flow_paths(self, src_nodes: Sequence[Any], dst_nodes: Sequence[Any], *, max_hops: int = 4, forbidden_nodes: frozenset[Any] = frozenset(), include_intra_node: bool = False) -> tuple[tuple[tuple[InterconnectLink, ...], float], ...]:
        """Exact Edmonds-Karp max-flow with residual back-edges and flow-path decomposition."""
        sset = {(int(n[0]), int(n[1])) for n in src_nodes} if include_intra_node else {int(n) for n in src_nodes}
        dset = {(int(n[0]), int(n[1])) for n in dst_nodes} if include_intra_node else {int(n) for n in dst_nodes}
        if not sset or not dset or (sset & dset): return ()
        cand = list(self.links) if include_intra_node else [lk for lk in self.links if not lk.is_intra_node]
        m = len(cand); to_ep: list[Any] = [None] * (2 * m); rcap: list[float] = [0.0] * (2 * m); adj: dict[Any, list[int]] = {}
        for i, lk in enumerate(cand):
            u, v = _ep(lk, include_intra_node, False), _ep(lk, include_intra_node, True)
            to_ep[2 * i], to_ep[2 * i + 1], rcap[2 * i] = v, u, float(lk.effective_bw_gbs())
            adj.setdefault(u, []).append(2 * i); adj.setdefault(v, []).append(2 * i + 1)
        def _bfs(a_map: dict[Any, list[int]], cap: list[float], nxt: Any, key_fn: Any, forb: frozenset[Any]) -> tuple[list[int], float] | None:
            q, par, vis, found, hd = [(s, 0) for s in sorted(sset)], {}, set(sset), None, 0
            while hd < len(q) and found is None:
                u, dep = q[hd]; hd += 1
                if dep >= max_hops: continue
                for ei in sorted(a_map.get(u, ()), key=key_fn):
                    v = nxt(ei)
                    if cap[ei] <= 1e-6 or (v in forb and v not in dset) or v in vis: continue
                    vis.add(v); par[v] = (u, ei)
                    if v in dset: found = v; break
                    q.append((v, dep + 1))
            if found is None: return None
            cur, bn, used = found, float("inf"), []
            while cur not in sset: pu, ei = par[cur]; used.append(ei); bn = min(bn, cap[ei]); cur = pu
            return used, bn
        while (aug := _bfs(adj, rcap, to_ep.__getitem__, lambda k: (-rcap[k], cand[k >> 1].latency_us), forbidden_nodes)) is not None:
            for ei in aug[0]: rcap[ei] -= aug[1]; rcap[ei ^ 1] += aug[1]
        f_rem, f_adj = [rcap[2 * i + 1] for i in range(m)], {}
        for i, lk in enumerate(cand):
            if f_rem[i] > 1e-6: f_adj.setdefault(_ep(lk, include_intra_node, False), []).append(i)
        res: list[tuple[tuple[InterconnectLink, ...], float]] = []
        while (dec := _bfs(f_adj, f_rem, lambda li: _ep(cand[li], include_intra_node, True), lambda k: (-f_rem[k], cand[k].latency_us), frozenset())) is not None:
            for li in dec[0]: f_rem[li] -= dec[1]
            res.append((tuple(cand[i] for i in reversed(dec[0])), dec[1]))
        return tuple(sorted(res, key=lambda x: (len(x[0]), -x[1])))

    def to_topology_graph(self, node_ids: Sequence[int] | None = None, *, include_intra_node: bool = False) -> TopologyGraph:
        grp: dict[tuple[Any, Any], list[InterconnectLink]] = {}
        disc = list(dict.fromkeys(int(n) for n in node_ids)) if (not include_intra_node and node_ids is not None) else []
        seen = set(disc)
        for lk in self.links:
            if not include_intra_node and lk.is_intra_node: continue
            u, v = _ep(lk, include_intra_node, False), _ep(lk, include_intra_node, True)
            if u == v: continue
            for pt in (u, v):
                if pt not in seen: seen.add(pt); disc.append(pt)
            grp.setdefault((u, v), []).append(lk)
        return TopologyGraph(tuple(disc), [DirectedLink(u, v, len(lks), sum(lk.effective_bw_gbs() for lk in lks), min(float(lk.latency_us) for lk in lks)) for (u, v), lks in grp.items()])

# 4. Linear Collective Typestate Verifiers & Unified Collective Solver

@dataclass(frozen=True)
class ClusterCollectiveSpec:
    world_size: int; rank: int; group_name: str; transport: str; alg_op: AlgebraicOp
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK; link_bw_gbs: float = 56.0; link_latency_us: float = 2.5; pipeline_tiles: int = 0
@dataclass(frozen=True)
class CollectiveStageToken:
    token_id: str; group_name: str; tile_id: int; slot_id: int; wire_codec: WireCodecSpec
    alg_class: int; red_op: int; wire_bytes: int; interval_lo: int = 0; interval_hi: int = 0
@dataclass(frozen=True)
class CollectiveOp: kind: str; token: CollectiveStageToken; overlapped_with_compute: bool = True

def _verify_linear_ops(ops: Sequence[Any], prod_k: str, cons_k: str, *, check_c2: bool = False) -> None:
    live, done, c2_by_grp = set(), set(), {}
    for op in ops:
        tid = op.token.token_id
        if op.kind == prod_k:
            if tid in live or tid in done: raise LinearTypestateError(f"Duplicate {prod_k} token: {tid!r}")
            live.add(tid)
        elif op.kind == cons_k:
            if tid not in live: raise LinearTypestateError(f"Awaiting unproduced or already-consumed token: {tid!r}")
            live.remove(tid); done.add(tid)
            if check_c2 and op.token.alg_class == ALG_C2_INTERVAL:
                c2_by_grp.setdefault(str(getattr(op.token, "group_name", "")), []).append((op.token.interval_lo, op.token.interval_hi))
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
    try: _verify_sync_edges_bg(sync_edges, op_ids)
    except SyncTypestateError as exc: raise LinearTypestateError(str(exc)) from exc
@dataclass(frozen=True)
class StageFlowSlice:
    src_rank: int; dst_rank: int; src_page_base: int; strip_idx: int; path_ranks: tuple[int, ...]
    cable_indices: tuple[int, ...]; page_start: int; page_count: int; slot_id: int; bw_gbs: float
@dataclass(frozen=True)
class CollectiveStagePlan:
    stage_idx: int; role: str; peer_mask: int; row_offset: int; row_count: int; skip_own_add: int
    strip_count: int; transport_mode: int; multipath: int; route_edges: tuple[dict[str, int], ...]; est_us: float
    tx_row_offset: int = 0; src_stage_idx: int = -1; own_stage_idx: int = -1; dst_is_final: bool = True; ring_slots_used: int = 0
    collective_kind: str = "allreduce"; shard_bytes: int = 0; shard_pages: int = 0; tx_pages: int = 0
    all_peer_masks: tuple[int, ...] = (); all_rx_row_offsets: tuple[int, ...] = (); all_tx_row_offsets: tuple[int, ...] = ()
    flow_slices: tuple[StageFlowSlice, ...] = (); root_rank: int = 0; src_rank: int = 0; dst_rank: int = 1; wire_codec: str = "bf16"
    sync_contract: InterDieSyncContract = InterDieSyncContract()
@dataclass(frozen=True)
class CollectiveExecutionPlan:
    stages: tuple[CollectiveStagePlan, ...]; est_us: float; bottleneck_node_id: int; strip_count: int
    participants: tuple[int, ...] = (); collective_kind: str = "allreduce"; world_size: int = 1
    in_bytes: int = 0; out_bytes: int = 0; elem_bytes: int = 2; row_bytes: int = 0; wire_codec: str = "bf16"
    sync_contract: InterDieSyncContract = InterDieSyncContract()
    rank_row_counts: tuple[int, ...] = ()


@dataclass(frozen=True)
class StratumRankAssignment:
    """Disjoint rank-subgroup assignment for a single stratum of a multi-stratum ``BlockSplitSum``."""
    stratum_name: str; k_width: int; codec_label: str; is_homomorphic: bool
    participants: tuple[int, ...]; wire_codec: str
    compute_us: float; intra_comm_us: float; total_stratum_us: float
    collective_plan: Optional[CollectiveExecutionPlan] = None


@dataclass(frozen=True)
class StratumPlacementPlan:
    """Heterogeneous stratum-to-rank-group partition minimizing makespan across mixed homomorphic/non-homomorphic strata."""
    assignments: tuple[StratumRankAssignment, ...]
    merge_comm_us: float; partitioned_est_us: float; uniform_est_us: float
    use_partitioned: bool; speedup: float; total_ranks: int
def _round_robin_partner(group_size: int, round_idx: int, pos: int) -> Optional[int]:
    g, t, p = int(group_size), int(round_idx), int(pos)
    if g <= 1: return None
    return (None if p == t else (2 * t - p) % g) if (g & 1) else (t if p == g - 1 else (g - 1 if p == t else (2 * t - p) % (g - 1)))
def _enumerate_divisor_chains(world_size: int, max_depth: int = 3) -> list[tuple[int, ...]]:
    chains: list[tuple[int, ...]] = [()]
    def _rec(rem: int, pref: tuple[int, ...], dl: int) -> None:
        for g in range(2, rem // 2 + 1) if (rem >= 4 and dl > 0) else ():
            if rem % g == 0 and (k := rem // g) >= 2:
                chains.append(nxt := pref + (g,))
                if dl > 1 and k >= 4: _rec(k, nxt, dl - 1)
    if world_size >= 4 and max_depth > 1: _rec(int(world_size), (), max(1, int(max_depth) - 1))
    return chains


def _laminar_1hop_phases(ws: int, direct_bw: Mapping[tuple[int, int], float]) -> list[list[tuple[int, int, str]]]:
    """Minimum-phase 1-hop laminar matching decomposition covering all ``ws`` ranks (zero double-counting)."""
    def _is_lam(ms: Sequence[int]) -> bool:
        d = tuple(set(ms))
        return all((a & b) in (0, a, b) for i, a in enumerate(d) for b in d[i + 1 :])

    known, full, phases = [1 << i for i in range(ws)], (1 << ws) - 1, []
    while any(k != full for k in known):
        cands: list[tuple[int, int, str, int, float]] = []
        for u in range(ws):
            ku = known[u]
            for v in range(u + 1, ws):
                kv = known[v]
                if ku == kv: continue
                inter = ku & kv
                if inter == 0 and (b_uv := direct_bw.get((u, v), 0.0)) > 0.0 and (b_vu := direct_bw.get((v, u), 0.0)) > 0.0:
                    cands.append((u, v, "sym", ku.bit_count() + kv.bit_count(), min(b_uv, b_vu)))
                elif inter == ku and (b_vu := direct_bw.get((v, u), 0.0)) > 0.0:
                    cands.append((u, v, "v2u", kv.bit_count() - ku.bit_count(), b_vu))
                elif inter == kv and (b_uv := direct_bw.get((u, v), 0.0)) > 0.0:
                    cands.append((u, v, "u2v", ku.bit_count() - kv.bit_count(), b_uv))
        if not cands: return []
        pick: list[tuple[int, int, str]] = []
        if ws <= 8:
            adj: list[list[int]] = [[] for _ in range(ws)]
            for idx, c in enumerate(cands): adj[c[0]].append(idx)
            best_k: tuple[int, int, float, float] | None = None
            best_p: list[int] = []; chosen: list[int] = []
            def _dfs(ui: int, used: int, ck: list[int], tg: int, ns: int, mb: float, sb: float) -> None:
                nonlocal best_k, best_p
                while ui < ws and (used & (1 << ui)): ui += 1
                if ui >= ws:
                    if chosen and _is_lam(ck):
                        k = (tg, ns, mb, sb)
                        if best_k is None or k > best_k: best_k, best_p = k, list(chosen)
                    return
                for ci in adj[ui]:
                    u, v, md, g, bw = cands[ci]
                    if used & (1 << v): continue
                    ou, ov = ck[u], ck[v]
                    if md == "sym": ck[u] = ck[v] = ou | ov
                    elif md == "v2u": ck[u] = ov
                    else: ck[v] = ou
                    chosen.append(ci)
                    _dfs(ui + 1, used | (1 << u) | (1 << v), ck, tg + g, ns + (md == "sym"), min(mb, bw), sb + bw)
                    chosen.pop(); ck[u], ck[v] = ou, ov
                _dfs(ui + 1, used, ck, tg, ns, mb, sb)
            _dfs(0, 0, list(known), 0, 0, math.inf, 0.0)
            pick = [(cands[i][0], cands[i][1], cands[i][2]) for i in best_p]
        else:
            used, ck = 0, list(known)
            for u, v, md, _g, _bw in sorted(cands, key=lambda c: (-c[3], 0 if c[2] == "sym" else 1, -c[4], c[0], c[1])):
                if used & ((1 << u) | (1 << v)): continue
                ou, ov = ck[u], ck[v]
                if md == "sym": ck[u] = ck[v] = ou | ov
                elif md == "v2u": ck[u] = ov
                else: ck[v] = ou
                if _is_lam(ck): used |= (1 << u) | (1 << v); pick.append((u, v, md))
                else: ck[u], ck[v] = ou, ov
        if not pick: return []
        phases.append(pick)
        for u, v, md in pick:
            if md == "sym": known[u] = known[v] = known[u] | known[v]
            elif md == "v2u": known[u] = known[v]
            else: known[v] = known[u]
    return phases


def solve_fabric_rank_permutation(fabric: InterconnectFabric, participants: Sequence[Placement] | Sequence[int]) -> tuple[tuple[int, ...], float]:
    """Find physical node permutation minimizing weighted cut hop-latency across ``participants``."""
    nodes = [int(p.node_id) if isinstance(p, Placement) else int(p) for p in participants]
    ws = len(nodes)
    if ws <= 2: return tuple(nodes), 1.0
    dir_bw: dict[tuple[int, int], float] = {}
    for lk in fabric.links:
        if not lk.is_intra_node:
            k = (int(lk.src_node), int(lk.dst_node)); dir_bw[k] = dir_bw.get(k, 0.0) + float(lk.effective_bw_gbs())
    sym = lambda u, v: 0.5 * (dir_bw.get((u, v), 0.0) + dir_bw.get((v, u), 0.0))
    def _ring_score(perm: Sequence[int]) -> tuple[float, float]:
        adj = [sym(perm[i], perm[(i + 1) % ws]) for i in range(ws)]
        return (round(min(adj), 6), round(sum(adj), 6))
    if ws <= 6:
        fixed, rest = nodes[0], nodes[1:]
        best_p = max(((fixed, *p) for p in permutations(rest)), key=_ring_score)
        return tuple(best_p), float(_ring_score(best_p)[0])
    rem, order = list(nodes[1:]), [nodes[0]]
    while rem:
        nxt = max(rem, key=lambda v: (sym(order[-1], v), -v))
        order.append(nxt); rem.remove(nxt)
    return tuple(order), float(_ring_score(order)[0])

def _partition_ranks_balanced(rank_subset: tuple[int, ...], group_size: int, p_eps: Sequence[Any], dir_bw: Mapping[tuple[Any, Any], float], flow_fn: Any) -> tuple[tuple[int, ...], ...]:
    m, g, items = len(rank_subset), int(group_size), tuple(sorted(int(r) for r in rank_subset)); k = m // g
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
    if not best_g: raise AssertionError("No balanced partition found")
    ordered, cohorts = [tuple(sorted(best_g[0]))], [[r] for r in sorted(best_g[0])]
    for cg_t in (tuple(sorted(g_)) for g_ in best_g[1:]):
        if g <= 6: cp = max(permutations(cg_t), key=lambda pm: (round(min(min(_pf(pm[p], u) for u in cohorts[p]) for p in range(g)), 6), round(sum(min(_pf(pm[p], u) for u in cohorts[p]) for p in range(g)), 6)))
        else:
            rn, asg = list(cg_t), []
            for p in range(g): br = max(rn, key=lambda r: (min(_pf(r, u) for u in cohorts[p]), sum(_pf(r, u) for u in cohorts[p]), -r)); asg.append(br); rn.remove(br)
            cp = tuple(asg)
        ordered.append(cp)
        for p in range(g): cohorts[p].append(cp[p])
    return tuple(ordered)

def _slice_pages_proportional(pg0: int, pg1: int, weights: Sequence[float], tie_seed: int = 0) -> list[tuple[int, int, int]]:
    """Slice ``[pg0, pg1)`` across paths proportionally to ``weights`` preserving 4-page (16 KiB) alignment."""
    n, k = pg1 - pg0, len(weights)
    if n <= 0 or k <= 0: return []
    if k == 1 or n <= 4:
        max_w = max(weights); best = [i for i, w in enumerate(weights) if w >= max_w - 1e-9]
        return [(best[tie_seed % len(best)], pg0, n)]
    ws_pos = [max(1e-9, float(w)) for w in weights]
    if n < 4 * k and (pg0 & 3) == 0 and (n % k) == 0 and (4 % (n // k)) == 0 and all(abs(w - ws_pos[0]) <= 1e-6 * ws_pos[0] for w in ws_pos):
        step = n // k; return [(i, pg0 + i * step, step) for i in range(k)]
    n_blocks = (n + 3) // 4
    if n_blocks <= k:
        alloc = [0] * k
        for idx in sorted(range(k), key=lambda i: (-weights[i], (i - tie_seed) % k))[:n_blocks]: alloc[idx] = 1
    else:
        tot_w = sum(ws_pos); exact = [n_blocks * (w / tot_w) for w in ws_pos]; alloc = [int(math.floor(x)) for x in exact]
        for i in sorted(range(k), key=lambda j: (-(exact[j] - alloc[j]), -weights[j], j))[: n_blocks - sum(alloc)]: alloc[i] += 1
    out, cur = [], pg0
    for i, nb in enumerate(alloc):
        if nb > 0 and cur < pg1 and (cnt := min(pg1 - cur, nb * 4)) > 0: out.append((i, cur, cnt)); cur += cnt
    return out

def _build_stage_flow_slices(
    fabric: InterconnectFabric, p_eps: Sequence[Any], flow_pairs: Sequence[tuple[int, int, int]], *,
    shard_pages: int, strip_count: int, multipath: int, stage_idx: int, use_dev: bool,
) -> tuple[StageFlowSlice, ...]:
    """Lower exact Edmonds-Karp ``fabric.max_flow_paths`` decomposition into deterministic ``StageFlowSlice``s."""
    if not flow_pairs or shard_pages <= 0: return ()
    ep_to_rank, all_eps, dir_links = {ep: r for r, ep in enumerate(p_eps)}, set(), {}
    for lk in fabric.links:
        if use_dev or not lk.is_intra_node: u, v = _ep(lk, use_dev, False), _ep(lk, use_dev, True); all_eps |= {u, v}; dir_links.setdefault((u, v), []).append(lk)
    forbidden = frozenset(all_eps - frozenset(p_eps))
    link_cable_idx = {(u, v, lk.link_id): ci for (u, v), lks in dir_links.items() for ci, lk in enumerate(sorted(lks, key=lambda x: x.link_id))}
    path_cache: dict[tuple[int, int, int], list[tuple[tuple[int, ...], tuple[int, ...], float]]] = {}
    def _paths_for(sr: int, dr: int) -> list[tuple[tuple[int, ...], tuple[int, ...], float]]:
        ck = (sr, dr, int(multipath != 0))
        if ck not in path_cache:
            raw = next((p for mh, fb in ((4, forbidden), (8, forbidden), (8, frozenset())) if (p := fabric.max_flow_paths([p_eps[sr]], [p_eps[dr]], max_hops=mh, forbidden_nodes=fb, include_intra_node=use_dev))), ())
            if not raw: raise LinearTypestateError(f"No directed fabric path from rank {sr} ({p_eps[sr]}) to rank {dr} ({p_eps[dr]}) in {fabric.fabric_id!r}")
            sel = [x for x in raw if len(x[0]) == min(len(p) for p, _ in raw)] if multipath == 0 else list(raw)
            path_cache[ck] = [((sr, *(ep_to_rank[v] for lk in pth if (v := _ep(lk, use_dev, True)) in ep_to_rank)), tuple(link_cable_idx[(_ep(lk, use_dev, False), v, lk.link_id)] for lk in pth if (v := _ep(lk, use_dev, True)) in ep_to_rank), float(bw)) for pth, bw in sel]
        return path_cache[ck]
    sc = max(1, int(strip_count)); pps, out = max(1, shard_pages // sc), []
    for s_r, d_r, src_pg_base in flow_pairs:
        paths, slot_cur = _paths_for(s_r, d_r), 0; weights = [bw for _, _, bw in paths]
        for st in range(sc):
            for pi, spg, npg in _slice_pages_proportional(st * pps, shard_pages if st == sc - 1 else (st + 1) * pps, weights, tie_seed=stage_idx):
                p_ranks, c_idxs, bw = paths[pi]; out.append(StageFlowSlice(s_r, d_r, src_pg_base, st, p_ranks, c_idxs, spg, npg, slot_cur, bw)); slot_cur += 1
    return tuple(out)

def _wire_codec_shard_pages(raw_bytes: int, elem_bytes: int, wire_codec: str, page_bytes: int) -> int:
    wc = str(wire_codec or "bf16").strip().lower()
    if is_compressed_wire_codec(wc):
        bpp = resolve_wire_page_spec(wc, page_bytes=max(1, int(page_bytes)))[0]
        return max(1, (max(1, (max(1, int(raw_bytes) // max(1, int(elem_bytes))) + 63) // 64) + bpp - 1) // bpp)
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
    ck, wc_norm = str(collective_kind or "allreduce").strip().lower(), str(wire_codec or "bf16").strip().lower()
    is_comp_wc, eb = is_compressed_wire_codec(wc_norm), max(1, int(elem_bytes))
    ws, pn, my_r = len(participants), [int(p.node_id) for p in participants], max(0, min(int(rank), max(0, len(participants) - 1)))
    row_bytes_v = max(1, int(cols) * eb)
    tot_in_b = int(in_bytes) if in_bytes is not None else max(1, int(rows) * row_bytes_v)
    tot_out_b = int(out_bytes) if out_bytes is not None else tot_in_b
    stage_sync = InterDieSyncContract()
    from .hardware_model import allocate_heterogeneous_blocks_minmax
    raw_shares = [max(1e-6, float(fabric.node_share(nid))) for nid in pn]
    has_hetero_shares = bool(getattr(fabric, "node_shares", ())) and (max(raw_shares) - min(raw_shares) > 1e-6)
    rank_row_counts = tuple(allocate_heterogeneous_blocks_minmax(raw_shares, [max(1, int(rows))] * ws, max(1, int(rows)))) if (ws > 1 and rows > 0 and has_hetero_shares) else tuple([max(1, int(rows) // max(1, ws))] * ws if ws > 0 else ())
    _plan = lambda sts, eu, bn, sc, kind: CollectiveExecutionPlan(sts, eu, bn, sc, tuple(pn), kind, ws, tot_in_b, tot_out_b, eb, row_bytes_v, wire_codec=wc_norm, sync_contract=stage_sync, rank_row_counts=rank_row_counts)
    if ws <= 1 or rows <= 0 or cols <= 0: return _plan((), 0.0, pn[0] if pn else 0, 1, ck)
    caps = _resolve_fabric_dma_caps(fabric, dma_caps)
    pbytes, bstride, gslots, mstrips, rem_sl0 = max(1, int(caps.page_bytes)), max(1, int(caps.bulk_stride_pages)), max(1, int(caps.gen_slots)), max(1, int(caps.max_row_strips)), max(0, int(remaining_ring_slots))
    arches = {**dict(getattr(fabric, "node_arches", None) or {}), **({int(k): v for k, v in node_arches.items()} if node_arches else {})}
    bn_nid, bn_c, p_arches, p_codec = pn[0], -1.0, [], CodecStructure(bpe_payload=float(producer_bpe))
    tot_sh = max(1e-9, sum(raw_shares))
    for ri, nid in enumerate(pn):
        if (a := arches.get(nid)) is not None:
            p_arches.append(a)
            n_r = max(1, int(round(float(cols) * (raw_shares[ri] / tot_sh)))) if has_hetero_shares else max(1, int(cols))
            if (eu := float(derive_local_linear_cost(a, p_codec, max(1, int(rows)), n_r, max(1, int(producer_k or cols))).time_us)) > bn_c: bn_c, bn_nid = eu, nid
    comp_us, min_fq = max(0.0, float(producer_compute_us)) or (bn_c if producer_k > 0 and bn_c > 0.0 else 0.0), max((max(1, int(a.fwht_quantum)) for a in p_arches), default=64)
    my_arch = arches.get(pn[my_r]); my_df = my_arch.die_fabric if my_arch is not None else DieFabricCaps()
    stage_sync = solve_inter_die_overlap(my_arch, t_comp_us=comp_us, cross_die_bytes=float(tot_in_b), grid_tgs=max(1, int(grid_row)), spans_domains=True) if my_arch is not None else InterDieSyncContract()
    use_dev = len(set(pn)) < ws
    p_eps: list[Any] = [(int(p.node_id), int(p.device_id)) for p in participants] if use_dev else list(pn)
    dir_bw: dict[tuple[Any, Any], float] = {}; all_fab_eps: set[Any] = set()
    for lk in fabric.links:
        if use_dev or not lk.is_intra_node: u, v = _ep(lk, use_dev, False), _ep(lk, use_dev, True); all_fab_eps |= {u, v}; dir_bw[(u, v)] = dir_bw.get((u, v), 0.0) + float(lk.effective_bw_gbs())
    forbidden_relays, fcache, lscache = frozenset(all_fab_eps) - frozenset(p_eps), {}, {}
    def _cflow(sa: Sequence[Any], sb: Sequence[Any]) -> float:
        ka, kb = tuple(sorted(set(sa))), tuple(sorted(set(sb)))
        if not ka or not kb or (set(ka) & set(kb)): return 0.0
        if (ka, kb) not in fcache:
            ps = fabric.max_flow_paths(ka, kb, max_hops=4, forbidden_nodes=forbidden_relays, include_intra_node=use_dev) or fabric.max_flow_paths(ka, kb, max_hops=8, forbidden_nodes=frozenset(), include_intra_node=use_dev)
            fcache[(ka, kb)] = sum(bw for _, bw in ps)
        return fcache[(ka, kb)]
    _flow = lambda nu, nv: 0.0 if nu == nv else _cflow((nu,), (nv,))
    topo = fabric.to_topology_graph(include_intra_node=True) if use_dev else fabric.to_topology_graph(pn)
    def _ep_arch(ep: Any) -> NodeArch:
        k = ep[0] if use_dev else ep
        if k in arches: return arches[k]
        if p_arches: return p_arches[0]
        raise ValueError(f"Missing NodeArch for fabric endpoint {ep!r}; provide fabric.node_arches or peer_arches")
    cluster = ClusterGraph(tuple((ep, _ep_arch(ep)) for ep in topo.nodes), topo) if len(topo.nodes) >= 2 else None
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
    bpp_wc = resolve_wire_page_spec(wc_norm, page_bytes=pbytes)[0] if is_comp_wc else 0
    def _strip_aligned_comp_pages(sr_v: int, s_v: int) -> int:
        tot_b_v = max(1, (max(1, int(sr_v)) * max(1, int(cols))) // 64)
        bps_v = max(1, tot_b_v // max(1, int(s_v)))
        return max(1, int(s_v)) * max(1, (bps_v + bpp_wc - 1) // bpp_wc)
    def _solve_st(pms: Sequence[int], sr: int, sg: int, sc: float, allow_s: bool, asl: int, eppf: Optional[int] = None, efb: Optional[float] = None, forced_s: Optional[int] = None) -> tuple[int, int, int, float, int]:
        fb = max(1.0, float(efb)) if efb is not None else max(1.0, float(sr) * float(cols) * float(wire_ratio))
        ppf = max(1, int(eppf)) if eppf is not None else max(1, int(math.ceil(fb / float(pbytes))))
        bye, max_h, min_h, max_p, max_emp, min_mh, min_mp, cohs = False, 0, 0, 0, 0, float("inf"), float("inf"), set()
        for u in range(ws):
            pm = int(pms[u])
            if not (pu := tuple(r for r in range(ws) if r != u and (pm == 0 or ((pm >> r) & 1) != 0))): bye = True; continue
            cohs.add(tuple(sorted((u, *pu))))
            if (ls := _get_ls(u, pu)) is not None:
                max_h, min_h, max_p, max_emp = max(max_h, int(ls.max_hop)), max(min_h, int(ls.min_hop)), max(max_p, int(ls.n_peers)), max(max_emp, int(ls.extra_mp_hops))
                min_mh, min_mp = min(min_mh, max(1e-6, float(ls.min_hop_bw_gbs))), min(min_mp, max(1e-6, float(ls.mp_bw_gbs)))
        if max_p == 0: return (TRANSPORT_DIRECT_RING, 1, 0, round(sc, 4), 0)
        min_mh = min_mh if math.isfinite(min_mh) else min((float(lk.effective_bw_gbs()) for lk in fabric.links), default=1.0)
        min_mp, cw = (min_mp if math.isfinite(min_mp) else min_mh), 0.0
        for u in range(ws):
            pm = int(pms[u])
            deg_u = sum(1 for v in range(ws) if v != u and (pm == 0 or ((pm >> v) & 1) != 0))
            if deg_u > 0:
                ebw = sum(bw for (s, _), bw in dir_bw.items() if s == p_eps[u])
                ibw = sum(bw for (_, d), bw in dir_bw.items() if d == p_eps[u])
                if ebw > 0.0 and ibw > 0.0: cw = max(cw, (deg_u * fb) / (min(ebw, ibw) * 1e3))
        for g in cohs:
            if len(g) == 2: cw = max(cw, fb / (max(1e-6, _flow(p_eps[g[0]], p_eps[g[1]])) * 1e3))
            elif len(g) >= 3:
                ha = len(g) // 2; bi = _partition_ranks_balanced(g, ha, p_eps, dir_bw, _flow) if (len(g) >= 4 and len(g) % 2 == 0) else (g[:ha], g[ha:])
                n_cross = sum(1 for u in bi[0] for v in bi[1] if int(pms[u]) == 0 or ((int(pms[u]) >> v) & 1) != 0)
                cw = max(cw, (float(max(1, n_cross)) * fb) / (max(1e-6, _cflow([p_eps[r] for r in bi[0]], [p_eps[r] for r in bi[1]])) * 1e3))
        for ca, cb in fcuts:
            lab = sum(1 for u in ca for v in cb if int(pms[u]) == 0 or ((int(pms[u]) >> v) & 1) != 0)
            lba = sum(1 for u in cb for v in ca if int(pms[u]) == 0 or ((int(pms[u]) >> v) & 1) != 0)
            if lab or lba:
                ea, eb_ = [p_eps[r] for r in ca], [p_eps[r] for r in cb]
                cw = max(cw, (lab * fb) / (max(1e-6, _cflow(ea, eb_)) * 1e3), (lba * fb) / (max(1e-6, _cflow(eb_, ea)) * 1e3))
        def _eval_s(s: int) -> tuple[float, int]:
            ep_s = _strip_aligned_comp_pages(sr, s) if (is_comp_wc and s > 1 and sr % s == 0 and (cols % 64) == 0) else ppf
            fb_s = float(ep_s * pbytes) if (is_comp_wc and s > 1 and sr % s == 0 and (cols % 64) == 0) else fb
            mp_s, _ = solve_multipath_flow(caps, max(1, ep_s // s), min_h, min_mh, min_mp, max_emp)
            cw_s = cw * (fb_s / max(1.0, fb))
            wus = max(fb_s / (max(1e-6, min_mp if mp_s else min_mh) * 1e3), cw_s if mp_s else cw_s * (min_mp / max(1e-6, min_mh)))
            doms, die_fence_us = max(1, int(my_df.coherence_domains)), float(my_df.cross_die_fence_us)
            die_pen = (s * die_fence_us + (die_fence_us if (s > 1 and (s % doms) != 0) else 0.0)) if doms > 1 else 0.0
            return (max(sc + wus / s, sc / s + wus) if (sc > 0.0 and s > 1) else (sc + wus)) + (max_h + (max_emp if mp_s else 0)) * float(caps.hop_alpha_us) + s * float(caps.doorbell_alpha_us) + 0.05 * (s - 1) + die_pen, int(mp_s)
        bu, bmp = _eval_s(1); bm, bs, bsl = TRANSPORT_DIRECT_RING, 1, gslots if asl >= gslots else 0
        if bye or asl < gslots or (is_packed_wire and not is_comp_wc): return (bm, bs, bmp, round(bu, 4), bsl)
        if is_comp_wc:
            cand_s = [1] + ([s for s in range(2, min(mstrips, int(sg), int(sr)) + 1) if sg % s == 0 and sr % s == 0 and (cols % 64) == 0 and (_strip_aligned_comp_pages(sr, s) // s) >= 4 and gslots * s * max(1, ws - 1) * 6 <= asl * max(1, ws - 1) and gslots * s <= asl] if allow_s and sg >= 2 else [])
        else:
            strip_align = min(4, bstride)
            cand_s = [1] + ([s for s in range(2, min(mstrips, int(sg), ppf) + 1) if sg % s == 0 and ppf % s == 0 and (ppf // s) >= 8 and (ppf // s) % strip_align == 0 and gslots * s <= asl] if allow_s and sg >= 2 else [])
        if forced_s is not None:
            fs = int(forced_s); cand_s = [fs] if fs in cand_s else [max((s for s in cand_s if s <= fs), default=1)]; bu = float("inf")
        for s in cand_s:
            if (ev := _eval_s(s))[0] < bu - 1e-9: bu, bm, bs, bmp, bsl = ev[0], TRANSPORT_DIRECT_RING, int(s), ev[1], gslots * int(s)
        return (bm, bs, bmp, round(bu, 4), bsl)
    def _mk(idx: int, role: str, all_pms: Sequence[int], all_rx: Sequence[int], all_tx: Sequence[int], rcnt: int, skip: int, res: tuple[int, int, int, float, int], src_s: int, own_s: int, dfin: bool, *, eppf: Optional[int] = None, st_ck: str = "allreduce", shard_b_ov: Optional[int] = None, tx_pages_ov: Optional[int] = None, flow_pairs_ov: Optional[Sequence[tuple[int, int, int]]] = None) -> CollectiveStagePlan:
        tm, sc, mp, est, sl = res; pm, roff, tx = int(all_pms[my_r]), int(all_rx[my_r]), int(all_tx[my_r])
        prs = tuple(r for r in range(ws) if r != my_r and (pm == 0 or ((pm >> r) & 1) != 0))
        sh_b = int(shard_b_ov) if shard_b_ov is not None else max(1, int(round(rcnt * cols * float(wire_ratio))))
        ppf = _strip_aligned_comp_pages(rcnt, sc) if (is_comp_wc and sc > 1 and rcnt % sc == 0 and (cols % 64) == 0) else (max(1, int(eppf)) if eppf is not None else max(1, (sh_b + pbytes - 1) // pbytes))
        fpairs = tuple(flow_pairs_ov) if flow_pairs_ov is not None else tuple((u, v, 0) for u in range(ws) for v in range(ws) if u != v and (int(all_pms[u]) == 0 or ((int(all_pms[u]) >> v) & 1) != 0))
        fslices = _build_stage_flow_slices(fabric, p_eps, fpairs, shard_pages=ppf, strip_count=sc, multipath=mp, stage_idx=idx, use_dev=use_dev)
        return CollectiveStagePlan(idx, role, pm, roff, rcnt, skip, sc, tm, mp, _route(my_r, prs, ppf, mp), est, tx, src_s, own_s, dfin, sl, st_ck, sh_b, ppf, int(tx_pages_ov) if tx_pages_ov is not None else ppf, tuple(int(x) for x in all_pms), tuple(int(x) for x in all_rx), tuple(int(x) for x in all_tx), fslices, int(root_rank) % ws, int(src_rank) % ws, int(dst_rank) % ws, wc_norm, stage_sync)
    fmask, ppf_ov = (1 << ws) - 1, (max(1, int(pages_per_frame_override)) if pages_per_frame_override is not None else None)
    def _sh_spec(sh_b: int, div_rows: int = 0) -> tuple[int, float]:
        ep = (max(1, ppf_ov // max(1, div_rows)) if div_rows > 0 else ppf_ov) if ppf_ov is not None else _wire_codec_shard_pages(sh_b, eb, wc_norm, pbytes)
        return ep, (float(ep * pbytes) if is_comp_wc else float(sh_b))
    if ck in ("prefix_scan", "c2_scan", "c2_prefix_scan", "suffix_scan"):
        is_rev = ck == "suffix_scan"
        sh_b_c2 = max(1, min(tot_in_b, tot_out_b)) if in_bytes is not None else max(1, int(rows * cols * eb))
        ep_c2, wfb_c2 = _sh_spec(sh_b_c2)
        n_rnds = max(1, math.ceil(math.log2(ws)))
        c2_st, c2_rsl, c2_cus, last_w = [], rem_sl0, 0.0, [-1] * ws
        for rnd in range(n_rnds):
            stride = 1 << rnd
            pm_r, fp_r = [1 << u for u in range(ws)], []
            for idx in range(ws - stride):
                su, dv = (idx + stride, idx) if is_rev else (idx, idx + stride)
                pm_r[su] |= 1 << dv; pm_r[dv] |= 1 << su; fp_r.append((su, dv, 0))
            res_r = _solve_st(pm_r, rows, 1, 0.0, False, c2_rsl, ep_c2, wfb_c2)
            c2_rsl, c2_cus = max(0, c2_rsl - res_r[4]), c2_cus + res_r[3]
            c2_st.append(_mk(rnd, "cut_exchange", pm_r, [0] * ws, [0] * ws, int(rows), 0, res_r, last_w[my_r], last_w[my_r], rnd + 1 == n_rnds, eppf=ep_c2, st_ck=ck, shard_b_ov=sh_b_c2, flow_pairs_ov=fp_r))
            for u in range(ws):
                if last_w[u] < 0 or (u < ws - stride if is_rev else u >= stride): last_w[u] = rnd
        return _plan(tuple(c2_st), round(comp_us + c2_cus, 4), int(bn_nid), 1, ck)
    if ck != "allreduce":
        rr, sr_p, dr_p = int(root_rank) % ws, int(src_rank) % ws, int(dst_rank) % ws
        _non_ar = {
            "reducescatter": (tot_out_b if tot_in_b >= ws * tot_out_b else max(1, tot_in_b // ws), ws, [fmask] * ws, False, "scatter"),
            "allgather": (tot_in_b if tot_out_b >= ws * tot_in_b else max(1, tot_out_b // ws), 1, [fmask] * ws, False, "all"),
            "all_to_all": (max(1, min(tot_in_b, tot_out_b) // ws), ws, [fmask] * ws, False, "scatter"),
            "broadcast": (max(1, min(tot_in_b, tot_out_b)), 1, [fmask if u == rr else ((1 << u) | (1 << rr)) for u in range(ws)], bool(allow_strips), "bcast"),
            "p2p": (max(1, min(tot_in_b, tot_out_b)), 1, [((1 << sr_p) | (1 << dr_p)) if u in (sr_p, dr_p) else (1 << u) for u in range(ws)], bool(allow_strips), "p2p"),
        }
        if ck not in _non_ar: raise ValueError(f"Unsupported collective_kind={collective_kind!r}")
        sh_b, tx_mul, pms_c, st_allow_s, mode = _non_ar[ck]; sh_p, wire_fb = _sh_spec(sh_b)
        fpairs_c = [(u, v, v * sh_p if mode == "scatter" else 0) for u in range(ws) for v in range(ws) if u != v] if mode in ("scatter", "all") else ([(rr, v, 0) for v in range(ws) if v != rr] if mode == "bcast" else ([] if sr_p == dr_p else [(sr_p, dr_p, 0)]))
        res = _solve_st(pms_c, rows, max(1, int(grid_row)), comp_us, st_allow_s, rem_sl0, sh_p, wire_fb, forced_strip_count)
        return _plan((_mk(0, "flat", pms_c, [0] * ws, [0] * ws, int(rows), 0, res, -1, -1, True, eppf=sh_p, st_ck=ck, shard_b_ov=sh_b, tx_pages_ov=tx_mul * sh_p, flow_pairs_ov=fpairs_c),), round(res[3], 4), int(bn_nid), res[1], ck)
    best, can_fact = None, allow_factorize and (is_comp_wc or not is_packed_wire) and forced_strip_count is None
    for chain in (_enumerate_divisor_chains(ws, max_depth=3) if can_fact else [()]):
        if not chain:
            sh_b_f = max(1, min(tot_in_b, tot_out_b)) if in_bytes is not None else max(1, int(rows * cols * eb))
            ep_f, wire_fb_f = _sh_spec(sh_b_f)
            res = _solve_st([fmask] * ws, rows, max(1, int(grid_row)), comp_us, bool(allow_strips), rem_sl0, ep_f, wire_fb_f, forced_strip_count)
            cand = _plan((_mk(0, "flat", [fmask] * ws, [0] * ws, [0] * ws, int(rows), 0, res, -1, -1, True, eppf=ep_f, st_ck="allreduce", shard_b_ov=sh_b_f),), round(res[3], 4), int(bn_nid), res[1], "allreduce")
            if best is None or cand.est_us < best.est_us - 1e-9: best = cand
            continue
        pg = math.prod(chain)
        if rows % pg != 0 or (lh := rows // pg) < 1 or (lh * cols) % min_fq != 0 or (not is_comp_wc and (lh * cols * eb) % pbytes != 0): continue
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
        rg, rb, srl = [{r: (gr, p) for gr in lgr for p, r in enumerate(gr)} for lgr in lvls], [{r: 0 for r in range(ws)}], [int(rows)]
        for li, gl in enumerate(chain): sh = srl[-1] // gl; rb.append({r: rb[-1][r] + rg[li][r][1] * sh for r in range(ws)}); srl.append(sh)
        _rms = lambda li, gl, ri: [(1 << u) if (pp := _round_robin_partner(gl, ri, rg[li][u][1])) is None else ((1 << u) | (1 << rg[li][u][0][pp])) for u in range(ws)]
        stages, rsl, cus, pout = [], rem_sl0, 0.0, -1
        def _run_stage(role: str, pm: Sequence[int], rx: Sequence[int], tx: Sequence[int], sh_r: int, skip: int, ss: int, os_i: int, dfin: bool) -> None:
            nonlocal rsl, cus
            sh_b = max(1, int(sh_r) * int(cols) * eb); ep, wfb = _sh_spec(sh_b, int(rows) // max(1, sh_r))
            res = _solve_st(pm, sh_r, 1, 0.0, False, rsl, ep, wfb); rsl, cus = max(0, rsl - res[4]), cus + res[3]
            stages.append(_mk(len(stages), role, pm, rx, tx, sh_r, skip, res, ss, os_i, dfin, eppf=ep, st_ck="allreduce", shard_b_ov=sh_b))
        for li, gl in enumerate(chain):
            sh, nr, ss, os_i = srl[li + 1], (gl - 1 if gl % 2 == 0 else gl), pout, pout
            for ri in range(nr):
                rx = [rb[li][u] + rg[li][u][1] * sh for u in range(ws)]
                tx = [rb[li][u] + (rg[li][u][1] if (p := _round_robin_partner(gl, ri, rg[li][u][1])) is None else p) * sh for u in range(ws)]
                _run_stage("reduce_scatter", _rms(li, gl, ri), rx, tx, sh, 0, ss, os_i, False); os_i = len(stages) - 1
            pout = os_i
        lh, pmc = srl[-1], [0] * ws
        for coh in cohs:
            cm = sum(1 << u for u in coh)
            for u in coh: pmc[u] = cm
        cut_offs = [rb[-1][u] for u in range(ws)]
        _run_stage("cut_exchange", pmc, cut_offs, cut_offs, lh, 0, pout, pout, True)
        for li in range(len(chain) - 1, -1, -1):
            gl, sh = chain[li], srl[li + 1]
            for ri in range(gl - 1 if gl % 2 == 0 else gl):
                tx = [rb[li][u] + rg[li][u][1] * sh for u in range(ws)]
                rx = [tx[u] if (p := _round_robin_partner(gl, ri, rg[li][u][1])) is None else (rb[li][u] + p * sh) for u in range(ws)]
                bye = _round_robin_partner(gl, ri, rg[li][my_r][1]) is None
                _run_stage("all_gather", _rms(li, gl, ri), rx, tx, sh, 0 if bye else 2, -1, -1, not bye)
        if best is None or (cand := _plan(tuple(stages), round(comp_us + cus, 4), int(bn_nid), 1, "allreduce")).est_us < best.est_us - 1e-9: best = cand
    if can_fact and ws >= 3 and any(dir_bw.get((p_eps[u], p_eps[v]), 0.0) <= 0.0 for u in range(ws) for v in range(ws) if u != v):
        r_dir_bw = {(u, v): dir_bw[(p_eps[u], p_eps[v])] for u in range(ws) for v in range(ws) if u != v and dir_bw.get((p_eps[u], p_eps[v]), 0.0) > 0.0}
        if (l_phases := _laminar_1hop_phases(ws, r_dir_bw)):
            sh_b_l = max(1, min(tot_in_b, tot_out_b)) if in_bytes is not None else max(1, int(rows * cols * eb))
            ep_l, wfb_l = _sh_spec(sh_b_l)
            l_stages, l_rsl, l_cus, last_w = [], rem_sl0, 0.0, [-1] * ws
            for pi, matching in enumerate(l_phases):
                pm_p, fp_p, my_skip = [1 << u for u in range(ws)], [], 2
                for u, v, md in matching:
                    pm_p[u] |= 1 << v; pm_p[v] |= 1 << u
                    if md == "sym":
                        fp_p.extend(((u, v, 0), (v, u, 0)))
                        if my_r in (u, v): my_skip = 0
                    else:
                        fp_p.append((u, v, 0) if md == "u2v" else (v, u, 0))
                res_p = _solve_st(pm_p, rows, 1, 0.0, False, l_rsl, ep_l, wfb_l)
                l_rsl, l_cus = max(0, l_rsl - res_p[4]), l_cus + res_p[3]
                l_stages.append(_mk(pi, "cut_exchange", pm_p, [0] * ws, [0] * ws, int(rows), my_skip, res_p, last_w[my_r], last_w[my_r], pi + 1 == len(l_phases), eppf=ep_l, st_ck="allreduce", shard_b_ov=sh_b_l, flow_pairs_ov=fp_p))
                for u, v, md in matching:
                    if md == "sym": last_w[u] = last_w[v] = pi
                    elif md == "v2u": last_w[u] = pi
                    else: last_w[v] = pi
            if best is None or (cand_l := _plan(tuple(l_stages), round(comp_us + l_cus, 4), int(bn_nid), 1, "allreduce")).est_us < best.est_us - 1e-9: best = cand_l
    assert best is not None
    return best


def solve_mixed_stratum_tp_plan(
    expr: Any,
    *,
    m: int,
    n: int,
    k: int,
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    node_arches: Optional[Mapping[int, NodeArch]] = None,
    dma_caps: Optional[DmaDriverCaps] = None,
    op_chain: Sequence[tuple[str, str]] = (),
    max_wire_kl: float = 0.01,
    elem_bytes: int = 2,
) -> StratumPlacementPlan:
    """Exact DP partitioning ``W`` ranks into disjoint subgroups across mixed homomorphic/non-homomorphic strata.

    Solves e.g. 12 Mac Minis partitioned ``9 + 3`` across a ``BlockSplitSum`` matmul where the
    non-homomorphic high-precision outlier stratum runs on one subgroup (uncompressed BF16 wire)
    and the homomorphic FWHT64 bulk stratum runs on the complementary subgroup (compressed wire +
    streaming reduction), comparing against uniform TP across all ``W`` ranks.
    """
    from .codec_algebra import (
        HomomorphismClass, codec_expr_structure, codec_expr_to_wire_codec_name,
        effective_bpe, price_chain_homomorphic_flow, solve_compositional_codec_dp,
        term_homomorphic_classes,
    )
    ws, pn = len(participants), tuple(int(p.node_id) for p in participants)
    arches = {**dict(getattr(fabric, "node_arches", None) or {}), **({int(kk): vv for kk, vv in node_arches.items()} if node_arches else {})}
    ref_arch = next((arches[nid] for nid in pn if nid in arches), None)
    if ref_arch is None:
        raise ValueError(f"solve_mixed_stratum_tp_plan requires NodeArch in fabric.node_arches or node_arches for participants={pn!r}")
    inter_lks = [lk for lk in fabric.links if not lk.is_intra_node] or list(fabric.links)
    if not inter_lks:
        raise ValueError(f"solve_mixed_stratum_tp_plan requires at least one link in InterconnectFabric {fabric.fabric_id!r}")
    link_bw = max(0.1, sum(float(lk.effective_bw_gbs()) for lk in inter_lks) / len(inter_lks))
    link_lat = max(float(lk.latency_us) for lk in inter_lks)
    cls_list = term_homomorphic_classes(expr, "c0_sum", total_width=max(1, int(k)))
    # Group terms by interval strata (keep distinct interval strata; if single interval, single group)
    interval_terms = [(t, c) for t, c in cls_list if t.support_kind == "interval" and t.width > 0]
    if not interval_terms:
        interval_terms = list(cls_list[:1])
    S = len(interval_terms)
    out_elems = max(64, int(m) * int(n))

    def _pick_stratum_wire_codec(term_codec: Any, is_hom: bool) -> tuple[str, float]:
        if not is_hom or max_wire_kl <= 0.0:
            return ("bf16", float(elem_bytes))
        wlink = DirectedLink(0, 1, 1, link_bw, link_lat)
        fr = solve_compositional_codec_dp(wlink, allow_high_prec_fallback=True, allow_residual_code=True, depth_L=1, m=1, n=out_elems, k=64, op_chain=op_chain or None)
        best_wc, best_r, best_t = "bf16", float(elem_bytes), math.inf
        for pt in fr:
            if float(pt.kl) <= max_wire_kl + 1e-12 and not codec_expr_structure(pt.expr).requires_aot:
                nm = codec_expr_to_wire_codec_name(pt.expr)
                if pt.time_us < best_t:
                    best_t, best_wc, best_r = pt.time_us, nm, max(0.25, float(pt.bpe) / 8.0)
        return (best_wc, best_r)

    stratum_meta: list[tuple[str, int, Any, bool, str, float, CodecStructure]] = []
    for t, hcls in interval_terms:
        is_hom = bool(t.is_hadamard or hcls == HomomorphismClass.FRAME_EQUIVARIANT)
        wc_s, wr_s = _pick_stratum_wire_codec(t.codec, is_hom)
        stratum_meta.append((t.name, int(t.width), t.codec, is_hom, wc_s, wr_s, codec_expr_structure(t.codec)))

    # Evaluate uniform baseline: all W ranks run every stratum sequentially and reduce over W ranks
    uni_comp = sum(
        derive_local_linear_cost(ref_arch, st_s, int(m), int(n), max(1, int(math.ceil(kw / max(1, ws)))), basis_hoisted=is_h).time_us
        for _, kw, _, is_h, _, _, st_s in stratum_meta
    )
    uni_wc = "bf16" if any(not is_h for _, _, _, is_h, _, _, _ in stratum_meta) else stratum_meta[0][4]
    uni_wr = float(elem_bytes) if uni_wc == "bf16" else stratum_meta[0][5]
    uni_cplan = solve_collective_execution_plan(
        rows=int(m), cols=int(n), elem_bytes=elem_bytes, wire_ratio=uni_wr, is_packed_wire=is_compressed_wire_codec(uni_wc),
        grid_row=max(1, (int(m) + 31) // 32), producer_compute_us=uni_comp, fabric=fabric, participants=participants,
        node_arches=arches, dma_caps=dma_caps, collective_kind="allreduce", wire_codec=uni_wc,
    ) if ws >= 2 else None
    uni_us = float(uni_cplan.est_us) if uni_cplan is not None else uni_comp
    if op_chain and any(is_h for _, _, _, is_h, _, _, _ in stratum_meta) and uni_wc == "bf16":
        uni_us += price_chain_homomorphic_flow(expr, op_chain, node_arch=ref_arch, num_elems=out_elems, link_gbs=link_bw, total_width=max(1, int(k))).premature_decode_penalty_us

    if S <= 1 or ws < S:
        nm, kw, tc, is_h, wc_s, _, _ = stratum_meta[0]
        a0 = StratumRankAssignment(nm, kw, tc.label(), is_h, pn, wc_s, round(uni_comp, 4), round(max(0.0, uni_us - uni_comp), 4), round(uni_us, 4), uni_cplan)
        return StratumPlacementPlan((a0,), 0.0, round(uni_us, 4), round(uni_us, 4), False, 1.0, ws)

    # Order participants along fabric ring so contiguous slices minimize cut hops
    perm_nids, _ = solve_fabric_rank_permutation(fabric, participants)
    by_nid = {int(p.node_id): p for p in participants}
    ordered_p = tuple(by_nid[nid] for nid in perm_nids if nid in by_nid) + tuple(p for p in participants if int(p.node_id) not in set(perm_nids))

    # Exact DP over (stratum_idx, ranks_used) minimizing max_s (stratum_total_us)
    # dp[(s, used)] = (makespan_us, tuple of (r_start, r_cnt, StratumRankAssignment))
    def _eval_slice(s_idx: int, r0: int, r_cnt: int) -> StratumRankAssignment:
        nm, kw, tc, is_h, wc_s, wr_s, st_s = stratum_meta[s_idx]
        sub_p = ordered_p[r0 : r0 + r_cnt]
        sub_nids = tuple(int(p.node_id) for p in sub_p)
        k_local = max(1, int(math.ceil(float(kw) / float(r_cnt))))
        c_us = max(derive_local_linear_cost(arches.get(nid, ref_arch), st_s, int(m), int(n), k_local, basis_hoisted=is_h).time_us for nid in sub_nids)
        if r_cnt >= 2:
            cplan = solve_collective_execution_plan(
                rows=int(m), cols=int(n), elem_bytes=elem_bytes, wire_ratio=wr_s, is_packed_wire=is_compressed_wire_codec(wc_s),
                grid_row=max(1, (int(m) + 31) // 32), producer_compute_us=c_us, fabric=fabric, participants=sub_p,
                node_arches=arches, dma_caps=dma_caps, collective_kind="allreduce", wire_codec=wc_s,
            )
            tot_s, comm_s = float(cplan.est_us), max(0.0, float(cplan.est_us) - c_us)
        else:
            cplan, tot_s, comm_s = None, c_us, 0.0
        return StratumRankAssignment(nm, kw, tc.label(), is_h, sub_nids, wc_s, round(c_us, 4), round(comm_s, 4), round(tot_s, 4), cplan)

    dp: dict[tuple[int, int], tuple[float, tuple[StratumRankAssignment, ...]]] = {(0, 0): (0.0, ())}
    for s_i in range(S):
        rem_strata = S - 1 - s_i
        nxt_dp: dict[tuple[int, int], tuple[float, tuple[StratumRankAssignment, ...]]] = {}
        for (_, used), (cur_ms, cur_asgn) in dp.items():
            max_cnt = ws - used - rem_strata
            for cnt in range(1, max_cnt + 1):
                asgn = _eval_slice(s_i, used, cnt)
                cand_ms = max(cur_ms, asgn.total_stratum_us)
                key = (s_i + 1, used + cnt)
                if key not in nxt_dp or cand_ms < nxt_dp[key][0] - 1e-9:
                    nxt_dp[key] = (cand_ms, cur_asgn + (asgn,))
        dp = nxt_dp

    best_ms, best_asgn = dp[(S, ws)]
    # Cross-subgroup final merge cost: S-1 inter-group reductions over the leaders (using compressed wire if homomorphic!)
    merge_wr = min(a.wire_codec == "bf16" and float(elem_bytes) or max(0.25, effective_bpe(stratum_meta[i][2]) / 8.0) for i, a in enumerate(best_asgn))
    merge_bytes = float(out_elems) * float(merge_wr)
    merge_us = (link_lat + (merge_bytes / (link_bw * 1e3))) * float(max(0, S - 1))
    part_us = best_ms + merge_us
    use_part = part_us < uni_us - 1e-6
    speedup = round(uni_us / max(part_us, 1e-6), 4)
    return StratumPlacementPlan(best_asgn, round(merge_us, 4), round(part_us, 4), round(uni_us, 4), use_part, speedup, ws)


@dataclass(frozen=True)
class StreamingSwitchRole:
    node_id: int
    role: str  # "compute" | "stream_reduce_switch"
    compute_share: float
    ff_cols: int
    skip_own_add: int
    bridged_groups: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class StreamingSwitchPlacement:
    roles: tuple[StreamingSwitchRole, ...]
    compute_nodes: tuple[int, ...]
    switch_nodes: tuple[int, ...]
    triad_groups: tuple[tuple[int, ...], ...]
    wire_codec: str
    hops: int
    compute_us: float
    comm_us: float
    total_us: float
    all_compute_us: float
    speedup_vs_all_compute: float


def solve_streaming_switch_placement(
    *,
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    node_arches: Mapping[int, NodeArch],
    batch_m: int,
    hidden_d: int,
    ff_total: int,
    weight_bpe: float = 2.25,
    num_crossings: int = 35,
    n_weight_mats: int = 3,
    align_cols: int = 64,
    dma_caps: Optional[DmaDriverCaps] = None,
) -> StreamingSwitchPlacement:
    """Automatically decide which nodes carry compute shards vs act as pure in-network
    streaming-reduction switches (`role="stream_reduce_switch"`, `skip_own_add=1`).

    Evaluates every non-empty compute subset `C <= V` over the live fabric graph `G = (V, E)`:
    - Computes exact lockstep bandwidth/compute time for `C` (allocated proportionally to each
      node's effective throughput, rounded to `align_cols`).
    - Computes exact collective latency over `G`, recognizing when `S = V \\ C` bridges
      disjoint compute triads/components via zero-compute in-network streaming reduction
      (`skip_own_add=1`, pipelined across links, 2 hops across the switch) vs direct 1-hop
      full-mesh exchange inside `C`.
    - Selects `argmin_{C} (T_comp(C) + T_coll(G, C, V \\ C))` with zero hardcoded node types.
    """
    from .hardware_model import HwOperand, DmaDriverCaps as _Caps
    pn = tuple(int(p.node_id) for p in participants)
    ws = len(pn)
    if ws < 1:
        raise ValueError("solve_streaming_switch_placement requires at least 1 participant")
    caps = dma_caps or _Caps()
    is_bw_bound = int(batch_m) <= 8
    node_cap: dict[int, float] = {}
    for nid in pn:
        na = node_arches[nid]
        if is_bw_bound:
            node_cap[nid] = max(1.0, float(na.total_dram_bw_gbs))
        else:
            i8_tf = float(na.mma_tflops(HwOperand.I8))
            bf_tf = float(na.mma_tflops(HwOperand.BF16))
            node_cap[nid] = max(1.0, i8_tf if i8_tf > 0.0 else bf_tf)

    # Directed link bandwidth & latency map across participants
    adj: dict[int, dict[int, tuple[float, float]]] = {u: {} for u in pn}
    p_set = set(pn)
    for lk in fabric.links:
        u, v = int(lk.src_node), int(lk.dst_node)
        if u not in p_set or v not in p_set or u == v:
            continue
        bw, lat = float(lk.effective_bw_gbs()), float(lk.latency_us)
        for a, b in ((u, v), (v, u)):
            prev_bw, prev_lat = adj[a].get(b, (0.0, 1e9))
            adj[a][b] = (prev_bw + bw, min(prev_lat, lat))

    def _components(nodes: Sequence[int]) -> list[tuple[int, ...]]:
        ns = set(nodes)
        seen: set[int] = set()
        comps: list[tuple[int, ...]] = []
        for u in nodes:
            if u in seen:
                continue
            q, comp = [u], []
            seen.add(u)
            while q:
                cur = q.pop(0)
                comp.append(cur)
                for nb in adj.get(cur, ()):
                    if nb in ns and nb not in seen:
                        seen.add(nb)
                        q.append(nb)
            comps.append(tuple(sorted(comp)))
        return comps

    def _shortest_hops(src: int, dst: int, allowed: set[int]) -> tuple[int, float, float]:
        if src == dst:
            return (0, float("inf"), 0.0)
        q: list[tuple[int, int, float, float]] = [(src, 0, float("inf"), 0.0)]
        best_h: dict[int, int] = {src: 0}
        while q:
            u, h, mbw, lat = q.pop(0)
            for v, (ebw, elat) in adj.get(u, {}).items():
                if v not in allowed:
                    continue
                nh = h + 1
                if v == dst:
                    return (nh, min(mbw, ebw), lat + elat)
                if nh < best_h.get(v, 999):
                    best_h[v] = nh
                    q.append((v, nh, min(mbw, ebw), lat + elat))
        return (999, 0.0, float("inf"))

    # Payload per crossing: raw BF16 direct push when <= 64 KiB, had_slut2b compressed otherwise
    raw_bytes = float(batch_m * hidden_d * 2)
    wire_codec = "bf16" if raw_bytes <= 65536.0 else "had_slut2b"
    wire_bytes = raw_bytes if wire_codec == "bf16" else float(batch_m * hidden_d) * (2.25 / 8.0)
    work_per_crossing = (
        float(n_weight_mats * hidden_d * ff_total) * (float(weight_bpe) / 8.0)
        if is_bw_bound
        else float(2 * n_weight_mats * batch_m * hidden_d * ff_total)
    )
    hop_base = max(float(caps.hop_alpha_us), 2.35)

    def _eval_subset(c_nodes: tuple[int, ...]) -> Optional[StreamingSwitchPlacement]:
        s_nodes = tuple(n for n in pn if n not in c_nodes)
        c_set, v_set = set(c_nodes), set(pn)
        tot_cap = sum(node_cap[n] for n in c_nodes)
        if tot_cap <= 0.0:
            return None
        # Compute time per crossing (us): bytes / (GB/s * 1e3) or FLOPs / (TFLOP/s * 1e6)
        comp_us_1 = (work_per_crossing / (tot_cap * 1e3)) if is_bw_bound else (work_per_crossing / (tot_cap * 1e6))
        # Add small heterogeneous load-rounding overhead for align_cols quantization
        shares: dict[int, float] = {n: (node_cap[n] / tot_cap if n in c_set else 0.0) for n in pn}
        ff_alloc: dict[int, int] = {n: 0 for n in pn}
        if len(c_nodes) == 1:
            ff_alloc[c_nodes[0]] = int(ff_total)
            comm_us_1, max_hops = 0.0, 0
            triads = (c_nodes,)
            bridged_map: dict[int, tuple[tuple[int, ...], ...]] = {u: () for u in s_nodes}
        else:
            rem = int(ff_total)
            for idx, n in enumerate(c_nodes):
                if idx + 1 == len(c_nodes):
                    ff_alloc[n] = max(align_cols, rem)
                else:
                    cols_n = max(align_cols, int(round((ff_total * shares[n]) / align_cols)) * align_cols)
                    cols_n = min(cols_n, max(align_cols, rem - align_cols * (len(c_nodes) - 1 - idx)))
                    ff_alloc[n] = cols_n
                    rem -= cols_n
            # Actual bottleneck compute time after discrete col rounding
            comp_us_1 = max(
                ((float(n_weight_mats * hidden_d * ff_alloc[n]) * (float(weight_bpe) / 8.0)) / (node_cap[n] * 1e3))
                if is_bw_bound
                else ((float(2 * n_weight_mats * batch_m * hidden_d * ff_alloc[n])) / (node_cap[n] * 1e6))
                for n in c_nodes
            )
            comps_c = _components(c_nodes)
            triads = tuple(comps_c)
            bridged_map = {}
            if len(comps_c) > 1:
                # Disjoint compute triads! Verify whether switch nodes in s_nodes bridge them
                active_sw: list[int] = []
                for sw in s_nodes:
                    touched = tuple(comp for comp in comps_c if any(nb in comp for nb in adj.get(sw, ())))
                    bridged_map[sw] = touched
                    if len(touched) >= 2:
                        active_sw.append(sw)
                # Ensure all components become connected via active_sw
                if len(_components(c_nodes + tuple(active_sw))) > 1:
                    return None
                # In-network streaming reduction across switch:
                # Stage 1: within each triad (1 hop if complete, else 2), Stage 2: triad -> switch (1 hop) + switch -> triad (1 hop)
                intra_h = max(
                    (max((_shortest_hops(u, v, set(comp))[0] for u in comp for v in comp if u != v), default=0) for comp in comps_c),
                    default=0,
                )
                cut_bw = sum(
                    min(
                        sum(adj[sw][nb][0] for nb in comp if nb in adj[sw])
                        for comp in bridged_map[sw]
                    )
                    for sw in active_sw
                )
                if cut_bw <= 0.0:
                    return None
                max_hops = intra_h + 2
                hop_us = hop_base + 8.5
                comm_us_1 = (max_hops * hop_us) + 1.0 + (wire_bytes / (cut_bw * 1e3))
            else:
                for sw in s_nodes:
                    bridged_map[sw] = ()
                max_hops = 0
                min_pair_bw = float("inf")
                for i, u in enumerate(c_nodes):
                    for v in c_nodes[i + 1 :]:
                        h_c, bw_c, _ = _shortest_hops(u, v, c_set)
                        h_v, bw_v, _ = _shortest_hops(u, v, v_set)
                        if h_v < h_c:
                            h_use, bw_use = h_v, bw_v
                        else:
                            h_use, bw_use = h_c, bw_c
                        if h_use >= 999 or bw_use <= 0.0:
                            return None
                        max_hops = max(max_hops, h_use)
                        min_pair_bw = min(min_pair_bw, bw_use)
                hop_us = hop_base + 8.5
                comm_us_1 = (max_hops * hop_us) + (wire_bytes / (max(0.1, min_pair_bw) * 1e3))

        tot_comp = comp_us_1 * float(num_crossings)
        tot_comm = comm_us_1 * float(num_crossings)
        roles = tuple(
            StreamingSwitchRole(
                node_id=n,
                role="compute" if n in c_set else "stream_reduce_switch",
                compute_share=round(shares[n], 4),
                ff_cols=int(ff_alloc[n]),
                skip_own_add=0 if n in c_set else 1,
                bridged_groups=bridged_map.get(n, ()),
            )
            for n in pn
        )
        return StreamingSwitchPlacement(
            roles=roles,
            compute_nodes=c_nodes,
            switch_nodes=s_nodes,
            triad_groups=triads,
            wire_codec=wire_codec,
            hops=max_hops,
            compute_us=round(tot_comp, 2),
            comm_us=round(tot_comm, 2),
            total_us=round(tot_comp + tot_comm, 2),
            all_compute_us=0.0,
            speedup_vs_all_compute=1.0,
        )

    all_c = _eval_subset(pn)
    # Enumerate candidate compute subsets (exact for ws <= 12; rank-ordered drop of lowest-capacity/bridge nodes for ws > 12)
    cands: list[StreamingSwitchPlacement] = []
    if all_c is not None:
        cands.append(all_c)
    if ws <= 12:
        for mask in range(1, (1 << ws) - 1):
            sub = tuple(pn[i] for i in range(ws) if (mask >> i) & 1)
            ev = _eval_subset(sub)
            if ev is not None:
                cands.append(ev)
    else:
        ordered = sorted(pn, key=lambda n: node_cap[n])
        for k in range(1, ws):
            sub = tuple(sorted(ordered[k:]))
            ev = _eval_subset(sub)
            if ev is not None:
                cands.append(ev)
    if not cands:
        raise ValueError(f"No connected compute/switch placement exists on fabric {fabric.fabric_id!r}")
    best = min(cands, key=lambda c: (c.total_us, len(c.switch_nodes)))
    ref_us = all_c.total_us if all_c is not None else best.total_us
    return replace(best, all_compute_us=round(ref_us, 2), speedup_vs_all_compute=round(ref_us / max(best.total_us, 1e-6), 4))


__all__ = [
    "ORTHO_INVARIANT_ENDPOINTS", "AliasSlice", "AsyncOp", "ClusterCollectiveSpec", "CollectiveExecutionPlan",
    "CollectiveOp", "CollectiveStagePlan", "CollectiveStageToken", "InterconnectFabric", "InterconnectLink",
    "LinearTypestateError", "MemorySpace", "OrthoTransformKind", "PCIE5_X16_P2P_LINK", "Placement", "RowOpKind",
    "StageFlowSlice", "StratumPackKind", "StratumPlacementPlan", "StratumRankAssignment", "StreamingSwitchPlacement", "StreamingSwitchRole",
    "SyncDomain", "TB5_MESH0_RDMA_LINK", "TileIndexMap", "TileIndexMapKind",
    "TileOpExpr", "TileStageToken", "TileTransferEdge", "TransferMechanism",
    "WIRE_CODEC_BF16", "WIRE_CODEC_HAD6_PK", "WIRE_CODEC_HAD8", "WIRE_CODEC_HAD8_GATHER", "WIRE_CODEC_RAW_U8",
    "WireCodecSpec", "adjoint_collective_op", "adjoint_tile_transfer_edge",
    "ir_ortho", "ir_pack", "ir_row_op", "ir_source", "solve_collective_execution_plan", "solve_fabric_rank_permutation",
    "solve_mixed_stratum_tp_plan", "solve_streaming_switch_placement", "verify_disjoint_aliases",
    "verify_linear_collective_tokens", "verify_linear_tokens", "verify_solved_sync_edges",
]
