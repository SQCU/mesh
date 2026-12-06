# SPDX-License-Identifier: Apache-2.0
"""Fabric Topology, Tile Transfer Graph, Coflow, & Linear Collective Typestate IR."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations, permutations
import math
from typing import Any, Mapping, Optional, Sequence

from .algebra import ALG_C0_COMM, ALG_C2_INTERVAL, RED_SUM_F32, RED_SUM_HAD_I6, RED_SUM_HAD_I8, AlgebraicOp
from .basis_gauge_types import SyncEdge, check_tile_transfer_edge
from .codec_algebra import (
    ATOM_INT4, ATOM_INT6, ATOM_INT8, ATOM_WIRE_BF16, RAD_FWHT64_BASIS,
    CodecDescriptor, CodecExpr, OrthoWrap, codec_expr_to_wire_codec_name, infer_wire_codec_expr,
    lower_expr_to_descriptor, project_wire_codec_expr, resolve_wire_codec_fields, select_wire_codec_expr,
)
from .hardware_model import (
    RTX_5090_NODE, TRANSPORT_DB_GATHER, TRANSPORT_DIRECT_RING, ClusterGraph, CodecStructure,
    CrossingLinkSummary, CrossingSpec, CrossingTransportPlan, DmaDriverCaps, HwOperand, NodeArch,
    TransportProfile, derive_local_linear_cost, extract_link_summary_from_cluster, get_node_arch,
    resolve_node_arch_from_model, resolve_transport_profile, solve_multipath_flow,
)
from .topology import (
    AcyclicDirectPhase, AcyclicDirectSchedule, DirectedLink, DirectPhaseEdge,
    TopologyGraph, solve_acyclic_direct_phases,
)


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

def decompose_row_pipeline(expr: TileOpExpr) -> tuple[RowOpKind, OrthoTransformKind, StratumPackKind, dict[str, Any]]:
    rk, ok, pk, attrs = RowOpKind.IDENTITY, OrthoTransformKind.IDENTITY, StratumPackKind.STORE_BF16, {"eps": 1e-6, "walsh_row": 0, "has_weight": False, "has_residual": False}
    for st in expr.stages():
        pd = st.param_dict()
        if st.op == "row_op": rk = RowOpKind(pd["kind"]); attrs.update(eps=float(pd.get("eps", 1e-6)), has_weight=bool(pd.get("has_weight", True)), has_residual=bool(pd.get("has_residual", False)))
        elif st.op == "ortho": ok, attrs["walsh_row"] = OrthoTransformKind(pd["kind"]), int(pd.get("walsh_row", 0))
        elif st.op == "pack": pk = StratumPackKind(pd["kind"])
    return rk, ok, pk, attrs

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
    def to_ast(self, vc: VirtualChannel) -> TileOpExpr:
        x = TileOpExpr("index_map", (("side", "src"), ("kind", self.src_index_map.kind.value)), child=ir_source(self.edge_id, self.src))
        x = TileOpExpr("wire_encode", (("codec", self.wire_codec.name), ("skip_fwht", self.skip_encode_fwht)), child=x)
        x = TileOpExpr("transport_vc", (("link", vc.link_id), ("vc", vc.vc_id), ("slots", vc.ring_slots)), child=x)
        x = TileOpExpr("wire_decode", (("codec", self.wire_codec.name), ("skip_fwht", self.skip_decode_fwht)), child=x)
        x = TileOpExpr("index_map", (("side", "dst"), ("kind", self.dst_index_map.kind.value)), child=x)
        return TileOpExpr("monoid_fold", (("kind", self.monoid_kind), ("alg_class", self.alg_class), ("basis", self.dst_basis), ("scan_direction", self.scan_direction), ("operand_order", self.operand_order)), child=x)

def _resolve_ortho_basis(raw_basis: str, endpoint_kind: Optional[str] = None) -> str:
    return "had64" if ((endpoint_kind and endpoint_kind.lower() in ORTHO_INVARIANT_ENDPOINTS) or raw_basis.lower() in ORTHO_INVARIANT_ENDPOINTS) else raw_basis

def _edge_is_had64_homomorphic(edge: TileTransferEdge) -> bool:
    mk = edge.monoid_kind.lower()
    if mk in _C2_MATRIX_SCAN_MONOIDS or edge.scan_gain_mode == "matrix_wy": return False
    return True if mk in _ALWAYS_HAD64_HOMOMORPHIC_MONOIDS else (edge.effective_scalar_gain if (mk in _C2_AFFINE_SCAN_MONOIDS or edge.alg_class == ALG_C2_INTERVAL) else False)

def pass_cancel_ortho_basis_transfers(
    edges: Sequence[TileTransferEdge], *, producer_bases: Optional[dict[str, str]] = None,
    consumer_bases: Optional[dict[str, str]] = None, producer_endpoints: Optional[dict[str, str]] = None,
    consumer_endpoints: Optional[dict[str, str]] = None,
) -> tuple[TileTransferEdge, ...]:
    """Cancel FWHT64 orthogonal involutions ``H^T = H = H^{-1}`` across homomorphic transfers."""
    pb, cb, pe, ce, resolved_dst, out = producer_bases or {}, consumer_bases or {}, producer_endpoints or {}, consumer_endpoints or {}, {}, []
    for e in edges:
        explicit = any(k in d for k in (e.edge_id, e.hop_parent_id) for d in (pb, pe))
        sb = _resolve_ortho_basis(pb.get(e.edge_id, pb.get(e.hop_parent_id, e.src_basis)), pe.get(e.edge_id, pe.get(e.hop_parent_id)))
        db = _resolve_ortho_basis(cb.get(e.edge_id, cb.get(e.hop_parent_id, e.dst_basis)), ce.get(e.edge_id, ce.get(e.hop_parent_id)))
        if not explicit and (up := e.depends_on + e.stream_depends_on) and any(resolved_dst[u] != "had64" for u in up if u in resolved_dst): sb = "identity"
        fwht, homo = e.wire_codec.basis == "fwht64", _edge_is_had64_homomorphic(e)
        eff_d = db if homo else "identity"
        resolved_dst[e.edge_id] = eff_d
        ne = replace(e, src_basis=sb, dst_basis=eff_d, skip_encode_fwht=bool(fwht and (e.skip_encode_fwht or sb == "had64")), skip_decode_fwht=bool(homo and fwht and (e.skip_decode_fwht or db == "had64")))
        check_tile_transfer_edge(ne); out.append(ne)
    return tuple(out)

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

def pass_schedule_prefix_scan_c2(
    ranks: int | Sequence[int] | Sequence[Placement], *, num_rows: int = 1, row_elems: int = 64,
    direction: str = "forward", gain_mode: str = "scalar", wy_rank: int | None = None,
    fabric: Optional[InterconnectFabric] = None, wire_codec: WireCodecSpec = WIRE_CODEC_BF16,
    collective_id: str = "c2_prefix_scan",
) -> TileTransferGraph:
    """Exact associative exclusive prefix/suffix scan ``TileTransferGraph`` for ``ALG_C2_INTERVAL``."""
    if direction not in ("forward", "reverse"): raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    if gain_mode not in ("scalar", "diag", "matrix_wy"): raise ValueError(f"gain_mode must be 'scalar', 'diag', or 'matrix_wy', got {gain_mode!r}")
    raw = list(range(ranks)) if isinstance(ranks, int) else list(ranks)
    parts: tuple[Placement, ...] = () if not raw else (tuple(raw) if isinstance(raw[0], Placement) else tuple(Placement(int(r), 0, MemorySpace.HBM) for r in raw))  # type: ignore[assignment]
    p, is_s, is_m = len(parts), gain_mode == "scalar", gain_mode == "matrix_wy"
    mk = "c2_matrix_scan" if is_m else "c2_affine_scan"
    aux = ((2 * int(wy_rank) * int(row_elems) * 4) if (wy_rank and int(wy_rank) > 0) else (int(row_elems) ** 2 * 4)) if is_m else (4 if is_s else int(row_elems) * 4)
    op_ord, trans_t, gid = ("peer_left" if direction == "forward" else "local_left"), bool(is_m and direction == "reverse"), f"{collective_id}_{direction}_{gain_mode}_p{p}"
    extra = (("wy_rank", int(wy_rank)),) if (is_m and wy_rank is not None) else ()
    if p <= 1: return TileTransferGraph(gid, (), parts, ALG_C2_INTERVAL, mk, direction, gain_mode, (("rounds", 0), ("operand_order", op_ord), *extra))
    n_rnd, edges, order, recvs, tag = math.ceil(math.log2(p)), [], {}, [[] for _ in range(p)], ("fwd" if direction == "forward" else "rev")
    for rnd in range(n_rnd):
        st, r_recvs = 1 << rnd, []
        for idx in range(p - st):
            si, di, lo, hi = (idx, idx + st, max(0, idx + 1 - st), idx + 1) if direction == "forward" else (idx + st, idx, idx + st, min(p, idx + 2 * st))
            sp, dp = parts[si], parts[di]
            deps = tuple(sorted(set(recvs[si]) | set(recvs[di]), key=order.__getitem__))
            lk = fabric.fastest_link(sp, dp) if fabric else None
            if fabric and lk is None and sp.node_id != dp.node_id:
                try: lk = fabric.shortest_node_path(sp.node_id, dp.node_id)[0]
                except LinearTypestateError: lk = None
            eid = f"{collective_id}_{tag}_r{rnd}_p{si}_to_p{di}_iv{lo}_{hi}"
            order[eid] = len(edges)
            edges.append(TileTransferEdge(eid, sp, dp, int(num_rows), int(row_elems), wire_codec=wire_codec, monoid_kind=mk, alg_class=ALG_C2_INTERVAL, aux_bytes_per_row=aux, transfer_mechanism=lk.preferred_mechanism if lk else None, sync_domain=lk.sync_domain if lk else None, link_id=lk.link_id if lk else "", tier=rnd, depends_on=deps, hop_parent_id=collective_id, is_block_scalar_gain=is_s, scan_direction=direction, operand_order=op_ord, interval=(lo, hi), scan_gain_mode=gain_mode, transition_transpose=trans_t))
            r_recvs.append((di, eid))
        for di, eid in r_recvs: recvs[di].append(eid)
    return TileTransferGraph(gid, tuple(edges), parts, ALG_C2_INTERVAL, mk, direction, gain_mode, (("rounds", n_rnd), ("operand_order", op_ord), *extra))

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
        sset = {(int(n[0]), int(n[1])) for n in src_nodes} if include_intra_node else {int(n) for n in src_nodes}
        dset = {(int(n[0]), int(n[1])) for n in dst_nodes} if include_intra_node else {int(n) for n in dst_nodes}
        if not sset or not dset or (sset & dset): return ()
        cand = list(self.links) if include_intra_node else [lk for lk in self.links if not lk.is_intra_node]
        sof = (lambda lk: (int(lk.src_node), int(lk.src_device))) if include_intra_node else (lambda lk: int(lk.src_node))
        dof = (lambda lk: (int(lk.dst_node), int(lk.dst_device))) if include_intra_node else (lambda lk: int(lk.dst_node))
        cap, adj, res = [float(lk.effective_bw_gbs()) for lk in cand], {}, []
        for i, lk in enumerate(cand): adj.setdefault(sof(lk), []).append(i)
        while True:
            q, par, vis, found, hd = [(s, 0) for s in sorted(sset)], {}, set(sset), None, 0
            while hd < len(q) and found is None:
                u, dep = q[hd]; hd += 1
                if dep >= max_hops: continue
                for i in sorted(adj.get(u, ()), key=lambda k: (-cap[k], cand[k].latency_us)):
                    v = dof(cand[i])
                    if cap[i] <= 1e-6 or (v in forbidden_nodes and v not in dset) or v in vis: continue
                    vis.add(v); par[v] = (u, i)
                    if v in dset: found = v; break
                    q.append((v, dep + 1))
            if found is None: break
            pidx, cur, bn = [], found, float("inf")
            while cur not in sset: pu, li = par[cur]; pidx.append(li); bn = min(bn, cap[li]); cur = pu
            for li in pidx: cap[li] -= bn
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


def build_ws1_ws2_fabric(*, tb_rail_gbs: float = 5.0, eth_rail_gbs: float = 1.25, pcie_write_gbs: float = 56.0, pcie_read_gbs: float = 22.0) -> InterconnectFabric:
    links = [
        InterconnectLink(f"ws{n+1}_pcie5_g{a}_g{b}", "pcie_p2p", pcie_write_gbs, 2.5, True, 8, n, n, a, b, pcie_write_gbs, pcie_read_gbs, TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE)
        for n in (0, 1) for a, b in ((0, 1), (1, 0))
    ] + [
        InterconnectLink(f"ws{s+1}_to_ws{d+1}_{tag}", tr, bw, lat, True, 8, s, d, 0, 0, bw, bw * 0.5, TransferMechanism.HOST_PINNED_SOCKET_RAIL, SyncDomain.HOST_PINNED_DOORBELL, f"{sn}.{d+1}")
        for s, d in ((0, 1), (1, 0)) for tag, tr, bw, lat, sn in (("tb0_40g", "tb_ip_rail", tb_rail_gbs, 14.0, "10.77.20"), ("eth_10g", "eth_rail", eth_rail_gbs, 22.0, "10.77.12"))
    ]
    return InterconnectFabric("ws1_ws2_2d_dual_rail", tuple(links), ((0, 0.5), (1, 0.5)), node_arches={0: RTX_5090_NODE, 1: RTX_5090_NODE})


def _select_edge_codec(link: InterconnectLink, num_rows: int, row_elems: int, *, is_relay_or_bottleneck: bool, min_compress_bytes: Optional[int] = None, node: str | NodeArch | None = None, node_arches: Optional[Mapping[int, NodeArch]] = None) -> WireCodecSpec:
    raw_b = max(0, int(num_rows)) * max(0, int(row_elems)) * 2
    arch = get_node_arch(node) if node is not None else ((node_arches.get(int(link.src_node)) or next(iter(node_arches.values()), None)) if node_arches else None)
    if arch is None:
        if link.sync_domain == SyncDomain.SYS_RELEASE_ACQUIRE or link.transport in ("pcie_p2p", "nvlink"): arch = RTX_5090_NODE
        else: return WIRE_CODEC_BF16
    if raw_b <= 0 or (row_elems % max(1, int(arch.fwht_quantum))) != 0 or (min_compress_bytes is not None and raw_b < int(min_compress_bytes)):
        return WIRE_CODEC_BF16
    eff_bw = max(1e-6, float(link.effective_bw_gbs()))
    if is_relay_or_bottleneck:
        eff_bw = max(1e-6, eff_bw * 0.5)
        max_kl = 0.015
        max_bulk_bpe = 4.25
    else:
        max_kl = 0.01
        max_bulk_bpe = 4.5
    wexpr = select_wire_codec_expr(
        raw_b, eff_bw, float(link.latency_us),
        node=arch, max_kl=max_kl, max_bulk_bpe=max_bulk_bpe, pipelined=True,
    )
    return WireCodecSpec.from_codec_expr(wexpr.payload, name=codec_expr_to_wire_codec_name(wexpr))


def pass_decompose_hierarchical_collective(
    collective_id: str, participants: Sequence[Placement], *, num_rows: int, row_elems: int, monoid_kind: str,
    alg_class: int, fabric: InterconnectFabric, aux_bytes_per_row: int = 0, compute_overlap_us: float = 0.0,
    broadcast_result: bool = True, root_node: Optional[int] = None, dma_caps: Optional[DmaDriverCaps] = None,
) -> tuple[TileTransferEdge, ...]:
    """Decompose an N-device collective over any 2D, asymmetric, or multi-hop fabric."""
    if len(participants) <= 1 or num_rows <= 0 or row_elems <= 0: return ()
    by_node: dict[int, list[Placement]] = {}
    for p in participants: by_node.setdefault(p.node_id, []).append(p)
    nids = sorted(by_node)
    leaders, edges, intra = {n: by_node[n][0] for n in nids}, [], {n: [] for n in nids}
    _pl = lambda n: leaders.get(n, Placement(int(n), 0, "switch_relay"))  # type: ignore[arg-type]
    def _add(eid: str, s: Placement, d: Placement, lk: InterconnectLink, r: int, mk: str, alg: int, t: int, *, rel: bool = False, deps: tuple[str, ...] = (), sdeps: tuple[str, ...] = (), ov: float = 0.0, ch: int = 0, roff: int = 0) -> str:
        edges.append(TileTransferEdge(eid, s, d, r, row_elems, wire_codec=_select_edge_codec(lk, r, row_elems, is_relay_or_bottleneck=rel, node_arches=fabric.node_arches), monoid_kind=mk, alg_class=alg, aux_bytes_per_row=aux_bytes_per_row, compute_overlap_us=ov, preferred_chunks=ch, transfer_mechanism=lk.preferred_mechanism, sync_domain=lk.sync_domain, link_id=lk.link_id, tier=t, depends_on=deps, stream_depends_on=sdeps, row_offset=roff, hop_parent_id=collective_id))
        return eid
    for n in nids:
        for pr in by_node[n][1:]:
            if (lk := fabric.fastest_link(pr, leaders[n])) is not None: intra[n].append(_add(f"{collective_id}_t0_n{n}_g{pr.device_id}_to_g{leaders[n].device_id}", pr, leaders[n], lk, num_rows, monoid_kind, alg_class, 0, ov=compute_overlap_us))
    def _bcast_intra(ready: dict[int, list[str]], t: int) -> None:
        for n in nids:
            for pr in by_node[n][1:]:
                if (lk := fabric.fastest_link(leaders[n], pr)) is not None: _add(f"{collective_id}_bcast_n{n}_g{leaders[n].device_id}_to_g{pr.device_id}", leaders[n], pr, lk, num_rows, "overwrite", ALG_C0_COMM, t, deps=tuple(ready.get(n, ())))
    if len(nids) == 1:
        if broadcast_result: _bcast_intra(intra, 2)
        return tuple(edges)
    def _chain(pref: str, pth: tuple[InterconnectLink, ...], rr: int, roff: int, *, fmk: str, falg: int, tbase: int, deps: tuple[str, ...], ov: float = 0.0) -> str:
        nh, ec = len(pth), 0
        if nh > 1 and rr > 1:
            cmh = _resolve_fabric_dma_caps(fabric, dma_caps)
            hw = tuple((math.ceil(rr * row_elems * _select_edge_codec(lk, rr, row_elems, is_relay_or_bottleneck=(hi + 1 < nh or lk.src_node not in leaders or lk.dst_node not in leaders), node_arches=fabric.node_arches).bytes_per_elem) + rr * aux_bytes_per_row) / max(1e-3, lk.effective_bw_gbs() * 1e3) for hi, lk in enumerate(pth))
            sl, da, mc, bc, bt, c = sum(float(lk.latency_us) for lk in pth), float(cmh.doorbell_alpha_us), min(int(cmh.max_row_strips), int(rr)), 1, float("inf"), 1
            while c <= mc:
                st = tuple((w / c) + da for w in hw)
                if (pt := sl + sum(st) + (c - 1) * max(st)) < bt: bt, bc = pt, c
                c *= 2
            ec = bc
        prev = ""
        for hi, lk in enumerate(pth):
            last = hi + 1 == nh
            prev = _add(f"{pref}_h{hi}_n{lk.src_node}_to_n{lk.dst_node}", _pl(lk.src_node), _pl(lk.dst_node), lk, rr, fmk if last else "overwrite", falg if last else ALG_C0_COMM, tbase + hi, rel=(not last) or lk.src_node not in leaders or lk.dst_node not in leaders, deps=deps if hi == 0 else (), sdeps=(prev,) if hi > 0 else (), ov=ov if hi == 0 else 0.0, ch=ec, roff=roff)
        return prev
    def _waterfill(pbw: Sequence[tuple[tuple[InterconnectLink, ...], float]], tr: int) -> list[tuple[tuple[InterconnectLink, ...], int, int]]:
        if not pbw or tr <= 0: return []
        sc = sorted(((sum(float(lk.latency_us) for lk in p), max(1e-6, (bw * 1e3) / max(1.0, row_elems * _select_edge_codec(p[0], max(1, tr // len(pbw)), row_elems, is_relay_or_bottleneck=(len(p) > 1 or any(lk.src_node not in leaders or lk.dst_node not in leaders for lk in p)), node_arches=fabric.node_arches).bytes_per_elem + aux_bytes_per_row)), p) for p, bw in pbw), key=lambda x: (x[0], -x[1]))
        bm, bT, sb, sab = 0, float("inf"), 0.0, 0.0
        for m, (am, bim, _) in enumerate(sc):
            sb, sab = sb + bim, sab + am * bim
            if am < (tm := (float(tr) + sab) / sb) < bT: bT, bm = tm, m
        nz = [(p, w) for ai, bi, p in sc[: bm + 1] if (w := max(0.0, bi * (bT - ai))) > 1e-6]
        if not nz: return [(sc[0][2], tr, 0)]
        nz, out, rem, off = nz[: max(1, min(len(nz), tr))], [], tr, 0
        tw = max(1e-9, sum(w for _, w in nz))
        for i, (p, w) in enumerate(nz):
            if (cnt := rem if i + 1 == len(nz) else min(max(1, int(round(tr * (w / tw)))), rem - (len(nz) - i - 1))) > 0: out.append((p, cnt, off)); rem -= cnt; off += cnt
        return out
    if len(nids) == 2 and alg_class != ALG_C2_INTERVAL:
        n0, n1 = nids
        if (p01 := fabric.max_flow_paths((n0,), (n1,))) and (p10 := fabric.max_flow_paths((n1,), (n0,))):
            if broadcast_result:
                done = {n0: list(intra[n0]), n1: list(intra[n1])}
                for tag, s, d, pths in (("f01", n0, n1, p01), ("f10", n1, n0, p10)):
                    done[d].extend(_chain(f"{collective_id}_tp2_{tag}_p{pi}", p, cnt, off, fmk=monoid_kind, falg=alg_class, tbase=1, deps=tuple(intra[s]), ov=compute_overlap_us) for pi, (p, cnt, off) in enumerate(_waterfill(pths, num_rows)))
                _bcast_intra(done, max((e.tier for e in edges), default=1) + 1)
            else:
                er = root_node if root_node in (n0, n1) else n1
                s, pths = (n0, p01) if er == n1 else (n1, p10)
                for pi, (p, cnt, off) in enumerate(_waterfill(pths, num_rows)): _chain(f"{collective_id}_tp2_red_p{pi}", p, cnt, off, fmk=monoid_kind, falg=alg_class, tbase=1, deps=tuple(intra[s]), ov=compute_overlap_us)
            return tuple(edges)
    er = root_node if (root_node is not None and root_node in by_node) else max(nids, key=lambda n: sum(lk.effective_bw_gbs() for lk in fabric.links if not lk.is_intra_node and n in (lk.src_node, lk.dst_node)))
    pr, ready = {n: fabric.shortest_node_path(n, er, num_rows * row_elems * 2) for n in nids if n != er}, {n: list(intra[n]) for n in nids}
    for si, sn in enumerate(sorted(pr, key=lambda n: -len(pr[n]))):
        ready[er].append(_chain(f"{collective_id}_tree_n{sn}_to_r{er}", pr[sn], num_rows, 0, fmk=monoid_kind, falg=alg_class, tbase=1, deps=tuple(ready[sn]), ov=compute_overlap_us if si == 0 else 0.0))
    if broadcast_result:
        bt, br = max((e.tier for e in edges), default=1) + 1, {er: list(ready[er])}
        for dn in sorted(pr, key=lambda n: len(pr[n])): br[dn] = [_chain(f"{collective_id}_bcast_r{er}_to_n{dn}", fabric.shortest_node_path(er, dn, num_rows * row_elems * 2), num_rows, 0, fmk="overwrite", falg=ALG_C0_COMM, tbase=bt, deps=tuple(br[er]))]
        _bcast_intra(br, max((e.tier for e in edges), default=bt) + 1)
    return tuple(edges)


# ============================================================================
# 4. Transfer Scheduling & Linear Typestate Verifiers
# ============================================================================


@dataclass(frozen=True)
class TileTransferToken:
    token_id: str; edge_id: str; vc: VirtualChannel; chunk_id: int; slot_id: int
    row_lo: int; row_hi: int; wire_bytes: int; alg_class: int; monoid_kind: str
@dataclass(frozen=True)
class TileTransferOp:
    kind: str; token: TileTransferToken; edge: TileTransferEdge
@dataclass(frozen=True)
class ConcurrentTileTransferSchedule:
    link: InterconnectLink; vc_assignments: tuple[tuple[str, VirtualChannel], ...]; ops: tuple[TileTransferOp, ...]
    est_makespan_us: float; est_exposed_comm_us: float; concurrent_collectives: int
@dataclass(frozen=True)
class FabricTileTransferSchedule:
    fabric: InterconnectFabric; vc_assignments: tuple[tuple[str, VirtualChannel], ...]; chunk_counts: tuple[tuple[str, int], ...]
    ops: tuple[TileTransferOp, ...]; per_link_busy_us: tuple[tuple[str, float], ...]
    est_makespan_us: float; est_exposed_comm_us: float; concurrent_collectives: int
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


def _chunk_edge_tokens(edge: TileTransferEdge, vc: VirtualChannel, n_chunks: int, *, add_row_offset: bool = False) -> list[TileTransferToken]:
    nc, base, span = max(1, int(n_chunks)), (edge.row_offset if add_row_offset else 0), max(1, math.ceil(edge.num_rows / max(1, int(n_chunks))))
    return [TileTransferToken(f"{edge.edge_id}_vc{vc.vc_id}_c{c}", edge.edge_id, vc, c, c % vc.ring_slots, base + lo, base + hi, max(64, int(math.ceil(edge.wire_bytes * ((hi - lo) / max(1, edge.num_rows))))), int(edge.alg_class), edge.monoid_kind) for c in range(nc) if (lo := c * span) < (hi := (min(edge.num_rows, (c + 1) * span) if c + 1 < nc else edge.num_rows))]

def _verify_tile_transfer_schedule(vc_asgns: Sequence[tuple[str, VirtualChannel]], ops: Sequence[TileTransferOp], *, chunk_counts: Optional[Mapping[str, int]] = None, check_causal: bool = False) -> None:
    vc_owner: dict[tuple[str, int], str] = {}
    for eid, vc in vc_asgns:
        k = (vc.link_id, vc.vc_id)
        if k in vc_owner and vc_owner[k] != eid: raise LinearTypestateError(f"VirtualChannel collision on {k}: {vc_owner[k]!r} vs {eid!r}")
        vc_owner[k] = eid
    live, done, slots, c2, rem, done_e, done_c = {}, set(), {}, {}, (dict(chunk_counts) if chunk_counts else {}), set(), set()
    for op in ops:
        t, vk = op.token, (op.token.vc.link_id, op.token.vc.vc_id)
        if op.kind == "tile_publish":
            if check_causal:
                for d in op.edge.depends_on:
                    if d not in done_e: raise LinearTypestateError(f"Causal hazard: publishing {op.edge.edge_id!r} before {d!r} awaited")
                for sd in op.edge.stream_depends_on:
                    if (sd, t.chunk_id) not in done_c: raise LinearTypestateError(f"Cut-through stream hazard: {op.edge.edge_id!r} c={t.chunk_id} before {sd!r}")
            if t.token_id in live or t.token_id in done: raise LinearTypestateError(f"Duplicate tile_publish token: {t.token_id!r}")
            if t.slot_id in (used := slots.setdefault(vk, set())): raise LinearTypestateError(f"VC ring slot hazard on {vk} slot {t.slot_id}: {t.token_id!r}")
            used.add(t.slot_id); live[t.token_id] = t
        elif op.kind == "tile_await_fold":
            if t.token_id not in live: raise LinearTypestateError(f"Awaiting unproduced or already-consumed transfer token: {t.token_id!r}")
            del live[t.token_id]; slots[vk].discard(t.slot_id); done.add(t.token_id); done_c.add((t.edge_id, t.chunk_id))
            if t.alg_class == ALG_C2_INTERVAL: c2.setdefault(t.edge_id, []).append((t.row_lo, t.row_hi))
            if check_causal:
                rem[t.edge_id] = rem.get(t.edge_id, 1) - 1
                if rem[t.edge_id] <= 0: done_e.add(t.edge_id)
        else: raise LinearTypestateError(f"Unknown TileTransferOp kind: {op.kind!r}")
    if live: raise LinearTypestateError(f"Unawaited (leaked) tile transfer tokens: {sorted(live)}")
    for eid, ivs in c2.items():
        for i in range(1, len(ivs)):
            if ivs[i][0] != ivs[i - 1][1]: raise LinearTypestateError(f"Non-contiguous ALG_C2_INTERVAL merge on edge {eid!r}: {ivs[i - 1]} -> {ivs[i]}")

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

verify_concurrent_tile_transfers = lambda s: _verify_tile_transfer_schedule(s.vc_assignments, s.ops, check_causal=False)
verify_fabric_tile_schedule = lambda s: _verify_tile_transfer_schedule(s.vc_assignments, s.ops, chunk_counts=dict(s.chunk_counts), check_causal=True)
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

def pass_schedule_concurrent_tile_transfers(edges: Sequence[TileTransferEdge], link: InterconnectLink, *, ring_slots: int = 2, dma_caps: Optional[DmaDriverCaps] = None) -> ConcurrentTileTransferSchedule:
    remote = [e for e in edges if not e.is_local_fusable]
    if not remote: return ConcurrentTileTransferSchedule(link, (), (), 0.0, 0.0, 0)
    if len(remote) > link.num_virtual_channels: raise LinearTypestateError(f"Need {len(remote)} VCs on link {link.link_id!r}, hardware provides {link.num_virtual_channels}")
    vc_asgns = [(e.edge_id, VirtualChannel(link.link_id, i, max(1, int(ring_slots)))) for i, e in enumerate(remote)]
    per_e = [(e, vc, _chunk_edge_tokens(e, vc, max(1, min(e.num_rows, int(e.preferred_chunks if e.preferred_chunks > 0 else 1))))) for i, (e, (_, vc)) in enumerate(zip(remote, vc_asgns))]
    ops, pend = [], [[] for _ in per_e]
    for c in range(max((len(t) for _, _, t in per_e), default=0)):
        for i, (e, vc, toks) in enumerate(per_e):
            if c < len(toks):
                if len(pend[i]) >= vc.ring_slots: oe, ot = pend[i].pop(0); ops.append(TileTransferOp("tile_await_fold", ot, oe))
                ops.append(TileTransferOp("tile_publish", toks[c], e)); pend[i].append((e, toks[c]))
    while any(pend):
        for q in pend:
            if q: oe, ot = q.pop(0); ops.append(TileTransferOp("tile_await_fold", ot, oe))
    raw_u = link.latency_us + (sum(e.wire_bytes for e in remote) * (1.0 if link.full_duplex else 2.0) / max(1.0, link.bandwidth_gbs * 1e9)) * 1e6
    sched = ConcurrentTileTransferSchedule(link, tuple(vc_asgns), tuple(ops), round(raw_u, 3), round(max(link.latency_us, raw_u - max((float(e.compute_overlap_us) for e in remote), default=0.0)), 3), len(remote))
    verify_concurrent_tile_transfers(sched)
    return sched

def pass_schedule_fabric_tile_transfers(edges: Sequence[TileTransferEdge], fabric: InterconnectFabric, *, ring_slots: int = 2, staging_vram_cap_bytes: int = 64 * 1024 * 1024, dma_caps: Optional[DmaDriverCaps] = None) -> FabricTileTransferSchedule:
    remote = [e for e in edges if not e.is_local_fusable]
    if not remote: return FabricTileTransferSchedule(fabric, (), (), (), (), 0.0, 0.0, 0)
    caps, by_eid, elink, res_c, ecost = _resolve_fabric_dma_caps(fabric, dma_caps), {e.edge_id: e for e in remote}, {}, {}, {}
    for e in remote:
        lk = (fabric.link_by_id(e.link_id) if e.link_id else fabric.fastest_link(e.src, e.dst)) or fabric.shortest_node_path(e.src.node_id, e.dst.node_id, e.wire_bytes)[0]
        elink[e.edge_id] = lk
        wu, cu = e.wire_bytes / max(1e-3, lk.effective_bw_gbs(e.transfer_mechanism) * 1e3), max(0.0, float(e.compute_overlap_us))
        if e.preferred_chunks > 0: nc, eu = max(1, min(e.num_rows, int(e.preferred_chunks))), max(lk.latency_us, lk.latency_us + wu - cu)
        else:
            ap, mnc, rs, nc, eu, cand = float(caps.doorbell_alpha_us), min(int(caps.max_row_strips), max(1, e.num_rows)), max(1, int(ring_slots)), 1, float("inf"), 1
            while cand <= mnc:
                if not (math.ceil(e.wire_bytes / cand) * rs > staging_vram_cap_bytes and cand < mnc):
                    if (ec := max(lk.latency_us, max(cu + wu / cand, cu / cand + wu) + lk.latency_us + cand * ap - cu) if (cu > 0.0 and cand > 1) else (lk.latency_us + wu + (cand - 1) * ap)) < eu: eu, nc = ec, cand
                cand *= 2
        res_c[e.edge_id], ecost[e.edge_id] = nc, round(eu, 3)
    changed = True
    while changed:
        changed = False
        for e in remote:
            for sd in e.stream_depends_on:
                if sd in res_c and res_c[e.edge_id] != res_c[sd]: res_c[e.edge_id] = res_c[sd] = min(e.num_rows, res_c[sd]); changed = True
    vc_nxt, vc_asgns, ccnts, etoks = {}, [], [], {}
    for e in remote:
        lk = elink[e.edge_id]
        if (vid := vc_nxt.get(lk.link_id, 0)) >= lk.num_virtual_channels: raise LinearTypestateError(f"Exceeded {lk.num_virtual_channels} VCs on link {lk.link_id!r} for edge {e.edge_id!r}")
        vc_nxt[lk.link_id] = vid + 1
        vc = VirtualChannel(lk.link_id, vid, max(1, int(ring_slots)))
        toks = _chunk_edge_tokens(e, vc, res_c[e.edge_id], add_row_offset=True)
        vc_asgns.append((e.edge_id, vc)); ccnts.append((e.edge_id, len(toks))); etoks[e.edge_id] = (e, vc, toks)
    cfb, has_ch, cfbn = {}, set(), {}
    for e in remote:
        k = (e.hop_parent_id or e.edge_id, elink[e.edge_id].link_id)
        cfb[k] = cfb.get(k, 0.0) + float(e.wire_bytes); has_ch.update(e.stream_depends_on); has_ch.update(e.depends_on)
    for (cf, lid), wb in cfb.items(): cfbn[cf] = max(cfbn.get(cf, 0.0), wb / max(1e-3, (lki.bandwidth_gbs if (lki := fabric.link_by_id(lid)) else 8.7) * 1e3))
    ordered = sorted(by_eid, key=lambda eid: (by_eid[eid].tier, 0 if eid in has_ch else 1, cfbn.get(by_eid[eid].hop_parent_id or eid, ecost.get(eid, 0.0)), eid))
    tot_e, nxt_c, pend_e = {eid: len(t) for eid, (_, _, t) in etoks.items()}, {e.edge_id: 0 for e in remote}, {e.edge_id: [] for e in remote}
    done_c, done_e, ops, lclk, cfin, efin, edb, target, done_n = set(), set(), [], {}, {}, {}, max(0.01, float(caps.doorbell_alpha_us)), sum(tot_e.values()), 0
    def _drain(eid: str) -> None:
        nonlocal done_n
        oe, ot = pend_e[eid].pop(0); ops.append(TileTransferOp("tile_await_fold", ot, oe)); done_c.add((eid, ot.chunk_id)); done_n += 1
        if all((eid, k) in done_c for k in range(tot_e[eid])): done_e.add(eid)
    while done_n < target:
        prog = False
        for eid in ordered:
            c, (e, vc, toks) = nxt_c[eid], etoks[eid]
            if c >= len(toks) or not all(d in done_e for d in e.depends_on) or not all((sd, c) in done_c for sd in e.stream_depends_on): continue
            if len(pend_e[eid]) >= vc.ring_slots: _drain(eid)
            tok, lk = toks[c], elink[eid]
            st = max(max((efin.get(d, 0.0) for d in e.depends_on), default=0.0), max((cfin.get((sd, c), 0.0) for sd in e.stream_depends_on), default=0.0), lclk.get(lk.link_id, 0.0))
            wt = tok.wire_bytes / max(1e-3, lk.effective_bw_gbs(e.transfer_mechanism) * 1e3)
            fin = st + (lk.latency_us if c == 0 else edb) + wt
            lclk[lk.link_id], cfin[(eid, c)], efin[eid] = st + wt + (0.0 if c == 0 else edb), fin, max(efin.get(eid, 0.0), fin)
            ops.append(TileTransferOp("tile_publish", tok, e)); pend_e[eid].append((e, tok)); nxt_c[eid] = c + 1; prog = True
        if not prog or any(pend_e[eid] for eid in ordered):
            dr = False
            for eid in ordered:
                if pend_e[eid]: _drain(eid); dr = True
            if not prog and not dr: raise LinearTypestateError(f"Cycle or deadlock in TileTransferEdge dependencies: {[e for e in ordered if e not in done_e]}")
    rms, mov = max(efin.values(), default=0.0), max((e.compute_overlap_us for e in remote), default=0.0)
    exp = max(min((elink[e.edge_id].latency_us for e in remote), default=0.0), rms - mov) if mov > 0.0 else rms
    sched = FabricTileTransferSchedule(fabric, tuple(vc_asgns), tuple(ccnts), tuple(ops), tuple(sorted((k, round(v, 3)) for k, v in lclk.items())), round(rms, 3), round(exp, 3), len({e.hop_parent_id or e.edge_id for e in remote}))
    verify_fabric_tile_schedule(sched)
    verify_linear_collective_tokens([CollectiveOp("publish_tile" if o.kind == "tile_publish" else "await_collective", CollectiveStageToken(o.token.token_id, f"{o.edge.hop_parent_id}:{o.edge.edge_id}" if o.edge.hop_parent_id else o.edge.edge_id, o.token.chunk_id, o.token.slot_id, o.edge.wire_codec, int(o.token.alg_class), int(o.edge.wire_codec.red_op), o.token.wire_bytes, o.token.row_lo, o.token.row_hi)) for o in sched.ops])
    return sched


# ============================================================================
# 5. Unified Capability-Driven Interconnect & Streaming-Tile Polytope Solver
# ============================================================================


class FlowClass(int):
    CRITICAL_DEPENDENT = 0; COFLOW_BARRIER = 1; BACKGROUND_PREFETCH = 2
@dataclass(frozen=True)
class CoflowNodeSpec:
    op_idx: int; wave: int; kind: str; rows: int; cols: int; wire_bytes: int; wire_ratio: float
    peer_mask: int; compute_us_before: float; compute_us_after: float
    dep_pred_ops: tuple[int, ...] = (); is_prefetch: bool = False; can_stream_rows: bool = False; is_packed_wire: bool = False
@dataclass(frozen=True)
class CoflowGroup:
    coflow_id: int; flow_class: int; op_indices: tuple[int, ...]; peer_mask: int; wire_bytes: int
    earliest_start_us: float; latest_finish_us: float; slack_us: float; bottleneck_load_us: float
    priority: int; pacing_bulk8_cap: int; recommended_chunks: int
@dataclass(frozen=True)
class CoflowSchedulePlan:
    fabric_id: str; rank_permutation: tuple[int, ...]; effective_cut_bw_gbs: float
    coflows: tuple[CoflowGroup, ...]; op_to_coflow: tuple[tuple[int, int], ...]
    coalesced_groups: tuple[tuple[int, ...], ...]; est_total_cct_us: float; est_exposed_comm_us: float
    cut_efficiency: float = 0.88; acyclic_direct_schedule: AcyclicDirectSchedule | None = None
    @property
    def phase_peer_masks(self) -> tuple[dict[int, int], ...]:
        return () if self.acyclic_direct_schedule is None else tuple(dict(p.peer_masks) for p in self.acyclic_direct_schedule.phases)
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


def solve_fabric_acyclic_direct_phases(fabric: InterconnectFabric, participants: Sequence[Placement] | Sequence[int], *, msg_bytes: int = 8 * 1024 * 1024, dma_caps: Any = None, compute_us: float | None = None) -> AcyclicDirectSchedule:
    raw = tuple(participants)
    if len(raw) <= 1:
        return solve_acyclic_direct_phases(TopologyGraph((), []), (), msg_bytes=msg_bytes, dma_caps=dma_caps, compute_us=compute_us)
    if isinstance(raw[0], Placement):
        nids = tuple(int(p.node_id) for p in raw)  # type: ignore[union-attr]
        if len(set(nids)) == 1:
            nid, devs, grp = nids[0], tuple(int(p.device_id) for p in raw), {}  # type: ignore[union-attr]
            for lk in fabric.links:
                if lk.is_intra_node and int(lk.src_node) == nid and int(lk.dst_node) == nid:
                    grp.setdefault((int(lk.src_device), int(lk.dst_device)), []).append(lk)
            return solve_acyclic_direct_phases(TopologyGraph(devs, [DirectedLink(s, d, len(lks), sum(lk.effective_bw_gbs() for lk in lks), min(float(lk.latency_us) for lk in lks)) for (s, d), lks in grp.items()]), devs, msg_bytes=msg_bytes, dma_caps=dma_caps, compute_us=compute_us)
        target = nids if len(set(nids)) == len(raw) else tuple(dict.fromkeys(nids))
    else:
        target = tuple(int(r) for r in raw)
    return solve_acyclic_direct_phases(fabric.to_topology_graph(target), target, msg_bytes=msg_bytes, dma_caps=dma_caps, compute_us=compute_us)


def _fabric_node_bw(fabric: InterconnectFabric) -> tuple[dict[tuple[int, int], float], set[int]]:
    dbw: dict[tuple[int, int], float] = {}
    all_n: set[int] = set()
    for lk in fabric.links:
        s, d = int(lk.src_node), int(lk.dst_node)
        all_n.update((s, d))
        dbw[(s, d)] = dbw.get((s, d), 0.0) + float(lk.effective_bw_gbs("rdma"))  # type: ignore[arg-type]
    return dbw, all_n

def solve_fabric_cut_efficiency(fabric: InterconnectFabric, participants: Sequence[Placement], rank_perm: tuple[int, ...] | None = None) -> float:
    n = len(participants)
    if n <= 1: return 1.0
    pn, (dbw, _) = [int(p.node_id) for p in participants], _fabric_node_bw(fabric)
    if n == 2: return 0.90 if dbw.get((pn[0], pn[1]), 0.0) > 0.0 else 0.72
    perm = rank_perm if (rank_perm is not None and len(rank_perm) == n) else tuple(range(n))
    pb = [dbw.get((pn[i], pn[j]), 0.0) for i in perm[: n // 2] for j in perm[n // 2 :]]
    return 0.72 if (mx := max(pb, default=0.0)) <= 0.0 else round(0.72 + 0.16 * (min(pb, default=0.0) / mx), 4)

def solve_fabric_rank_permutation(fabric: InterconnectFabric, participants: Sequence[Placement]) -> tuple[tuple[int, ...], float]:
    n = len(participants)
    if n <= 1: return tuple(range(n)), 0.0
    pn, (dbw, all_n) = [int(p.node_id) for p in participants], _fabric_node_bw(fabric)
    relays = sorted(nd for nd in all_n if nd not in set(pn))
    if n == 2:
        a, b = pn
        return (0, 1), max(1.0, dbw.get((a, b), 0.0) or sum(min(dbw.get((a, rn), 0.0), dbw.get((rn, b), 0.0)) for rn in relays))
    if n == 4:
        _d = lambda i, j: dbw.get((pn[i], pn[j]), 0.0)
        (a0, b0), (a1, b1) = max((((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))), key=lambda m: (_d(*m[0]) + _d(*m[1]), min(_d(*m[0]), _d(*m[1]))))
        L, R = {pn[a0], pn[b0]}, {pn[a1], pn[b1]}
        return (a0, b0, a1, b1), max(1.0, sum(dbw.get((u, v), 0.0) for u in L for v in R) + sum(min(sum(dbw.get((u, rn), 0.0) for u in L), sum(dbw.get((rn, v), 0.0) for v in R)) for rn in relays))
    return tuple(range(n)), max(1.0, sum(dbw.get((pn[i], pn[j]), 0.0) for i in range(n) for j in range(n) if i != j) / max(2, n))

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
        if (nu, nv) not in fcache: fcache[(nu, nv)] = sum(bw for _, bw in fabric.max_flow_paths([nu], [nv], max_hops=4, forbidden_nodes=forbidden_relays, include_intra_node=use_dev))
        return fcache[(nu, nv)]
    def _cflow(sa: Sequence[Any], sb: Sequence[Any]) -> float:
        ka, kb = tuple(sorted(set(sa))), tuple(sorted(set(sb)))
        if not ka or not kb or (set(ka) & set(kb)): return 0.0
        if (ka, kb) not in ccache: ccache[(ka, kb)] = sum(bw for _, bw in fabric.max_flow_paths(ka, kb, max_hops=4, forbidden_nodes=forbidden_relays, include_intra_node=use_dev))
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


def solve_coflow_and_dependent_flows(flow_nodes: Sequence[CoflowNodeSpec], fabric: InterconnectFabric, participants: Sequence[Placement], *, world_size: int, dma_caps: Any = None, node: str | NodeArch | None = None) -> CoflowSchedulePlan:
    ws = int(world_size)
    if ws < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size!r}")
    if len(participants) > ws:
        raise ValueError(f"len(participants)={len(participants)} exceeds world_size={ws}")
    valid_mask = (1 << ws) - 1
    caps = _resolve_fabric_dma_caps(fabric, dma_caps if isinstance(dma_caps, DmaDriverCaps) else None)
    rperm, cbw = solve_fabric_rank_permutation(fabric, participants)
    ceff = solve_fabric_cut_efficiency(fabric, participants, rperm)
    rb = max((int(fn.wire_bytes) for fn in flow_nodes if not fn.is_prefetch), default=8 * 1024 * 1024)
    acyc = solve_fabric_acyclic_direct_phases(fabric, participants, msg_bytes=max(int(caps.page_bytes), rb), dma_caps=caps) if (ws >= 2 and len(participants) >= 2) else None
    if not flow_nodes:
        return CoflowSchedulePlan(fabric.fabric_id, rperm, round(cbw, 3), (), (), (), 0.0, 0.0, ceff, acyc)

    bw_u, mlat, by_op = max(1.0, cbw * 1e3), min((float(lk.latency_us) for lk in fabric.links), default=float(caps.hop_alpha_us)), {fn.op_idx: fn for fn in flow_nodes}
    dur = {fn.op_idx: mlat + float(fn.wire_bytes) / bw_u for fn in flow_nodes}
    succs: dict[int, list[int]] = {fn.op_idx: [] for fn in flow_nodes}
    for fn in flow_nodes:
        for p in fn.dep_pred_ops:
            if p in succs: succs[p].append(fn.op_idx)
    est, eft, lft, slack = {}, {}, {}, {}
    for fn in sorted(flow_nodes, key=lambda x: (x.wave, x.op_idx)):
        est[fn.op_idx] = max((eft.get(p, 0.0) for p in fn.dep_pred_ops), default=0.0) + float(fn.compute_us_before)
        eft[fn.op_idx] = est[fn.op_idx] + dur[fn.op_idx]
    ms = max((eft[fn.op_idx] + float(fn.compute_us_after) for fn in flow_nodes), default=0.0)
    for fn in sorted(flow_nodes, key=lambda x: (-x.wave, -x.op_idx)):
        lf = (ms - float(fn.compute_us_after)) if not succs[fn.op_idx] else min(lft[s] - dur[s] - float(by_op[s].compute_us_before) for s in succs[fn.op_idx])
        lft[fn.op_idx] = max(eft[fn.op_idx], lf); slack[fn.op_idx] = max(0.0, lft[fn.op_idx] - eft[fn.op_idx])

    bkt: dict[tuple[int, int, str], list[CoflowNodeSpec]] = {}
    for fn in flow_nodes:
        eff_pm = (int(fn.peer_mask) & valid_mask) if int(fn.peer_mask) != 0 else (valid_mask if ws > 1 else 1)
        bkt.setdefault((fn.wave, eff_pm, fn.kind), []).append(fn)
    csl = float(mlat) + float(caps.db_gather_alpha_us) + float(caps.hop_alpha_us)
    hcrit = any((not fn.is_prefetch) and slack[fn.op_idx] <= csl for fn in flow_nodes)
    cfs, o2c, coal = [], [], []
    for cid, ((_, pm, knd), mems) in enumerate(sorted(bkt.items()), start=1):
        oids, tb = tuple(m.op_idx for m in mems), sum(int(m.wire_bytes) for m in mems)
        ce, cl, cs = min(est[i] for i in oids), min(lft[i] for i in oids), min(slack[i] for i in oids)
        if any(m.is_prefetch for m in mems): fc, pr, pac = FlowClass.BACKGROUND_PREFETCH, 2, (1 if hcrit else 0)
        elif cs <= csl and len(mems) == 1: fc, pr, pac = FlowClass.CRITICAL_DEPENDENT, 0, 0
        else: fc, pr = FlowClass.COFLOW_BARRIER, (0 if cs <= csl else 1); pac = 0 if pr == 0 else (2 if hcrit else 0)
        if len(mems) > 1 and knd == "allreduce": coal.append(oids)
        rc = 1
        if len(mems) == 1 and mems[0].can_stream_rows and not mems[0].is_prefetch:
            m0 = mems[0]
            ena = dict(getattr(fabric, "node_arches", None) or {})
            if node is not None and not ena: ena = {int(p.node_id): get_node_arch(node) for p in participants}
            rc = max(1, int(solve_collective_execution_plan(rows=max(1, int(m0.rows)), cols=max(1, int(m0.cols)), elem_bytes=2, wire_ratio=float(m0.wire_ratio), is_packed_wire=bool(m0.is_packed_wire), grid_row=max(1, int(m0.rows) // 16) if int(m0.rows) >= 16 else 1, producer_compute_us=float(m0.compute_us_before), fabric=fabric, participants=participants, rank=0, node_arches=ena, dma_caps=caps, remaining_ring_slots=int(caps.direct_ring_slots), allow_factorize=False).strip_count))
        cfs.append(CoflowGroup(cid, fc, oids, pm, tb, round(ce, 3), round(cl, 3), round(cs, 3), round(tb / bw_u, 3), pr, pac, rc))
        o2c.extend((oi, cid) for oi in oids)
    tcct = sum(cf.bottleneck_load_us + mlat for cf in cfs if cf.priority < 2)
    exp = sum(max(0.0, cf.bottleneck_load_us + mlat - max((by_op[i].compute_us_before for i in cf.op_indices), default=0.0)) for cf in cfs if cf.priority < 2)
    return CoflowSchedulePlan(fabric.fabric_id, rperm, round(cbw, 3), tuple(cfs), tuple(o2c), tuple(coal), round(tcct, 3), round(exp, 3), ceff, acyc)


__all__ = [
    "ORTHO_INVARIANT_ENDPOINTS", "AcyclicDirectPhase", "AcyclicDirectSchedule", "AliasSlice", "AsyncOp",
    "ClusterCollectiveSpec", "CoflowGroup", "CoflowNodeSpec", "CoflowSchedulePlan",
    "CollectiveExecutionPlan", "CollectiveOp", "CollectiveStagePlan", "CollectiveStageToken",
    "ConcurrentTileTransferSchedule", "DirectPhaseEdge", "FabricTileTransferSchedule", "FlowClass",
    "InterconnectFabric", "InterconnectLink", "LinearTypestateError", "MemorySpace", "OrthoTransformKind",
    "PCIE5_X16_P2P_LINK", "Placement", "RowOpKind", "StageFlowSlice", "StratumPackKind", "SyncDomain", "TB5_MESH0_RDMA_LINK",
    "TileIndexMap", "TileIndexMapKind", "TileOpExpr", "TileStageToken", "TileTransferEdge",
    "TileTransferGraph", "TileTransferOp", "TileTransferToken", "TransferMechanism", "VirtualChannel",
    "WIRE_CODEC_BF16", "WIRE_CODEC_HAD6_PK", "WIRE_CODEC_HAD8", "WIRE_CODEC_HAD8_GATHER", "WIRE_CODEC_RAW_U8",
    "WireCodecSpec", "adjoint_collective_op", "adjoint_tile_transfer_edge", "adjoint_tile_transfer_graph", "build_ws1_ws2_fabric",
    "decompose_row_pipeline", "ir_ortho", "ir_pack", "ir_row_op", "ir_source",
    "pass_cancel_ortho_basis_transfers", "pass_decompose_hierarchical_collective",
    "pass_schedule_concurrent_tile_transfers", "pass_schedule_fabric_tile_transfers",
    "pass_schedule_prefix_scan_c2", "solve_acyclic_direct_phases", "solve_coflow_and_dependent_flows",
    "solve_collective_execution_plan", "solve_fabric_acyclic_direct_phases", "solve_fabric_cut_efficiency",
    "solve_fabric_rank_permutation", "verify_concurrent_tile_transfers", "verify_disjoint_aliases",
    "verify_fabric_tile_schedule", "verify_linear_collective_tokens", "verify_linear_tokens", "verify_solved_sync_edges",
]
