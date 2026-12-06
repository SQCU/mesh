# SPDX-License-Identifier: Apache-2.0
"""Fabric Topology, Tile Transfer Graph, Coflow, & Linear Collective Typestate IR."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
from typing import Any, Mapping, Optional, Sequence

from .algebra import (
    ALG_C0_COMM, ALG_C2_INTERVAL, RED_SUM_F32, RED_SUM_HAD_I6, RED_SUM_HAD_I8, AlgebraicOp,
)
from .basis_gauge_types import SyncEdge
from .codec import (
    CODEC_BF16, CODEC_HAD_INT6_PK, CODEC_HAD_INT8, CodecPolicy,
    build_wire_codec_table, select_codec_route,
)
from .codec_algebra import (
    ATOM_INT6, ATOM_INT8, ATOM_WIRE_BF16, CodecDescriptor, CodecExpr, OrthoWrap,
    infer_wire_codec_expr, lower_expr_to_descriptor, project_wire_codec_expr, resolve_wire_codec_fields,
)
from .codec_registry import RAD_FWHT64_BASIS
from .hardware_model import (
    ClusterGraph, CrossingLinkSummary, CrossingSpec, CrossingTransportPlan,
    DmaDriverCaps, HwOperand, NodeArch, RTX_5090_NODE,
    TRANSPORT_DB_GATHER, TRANSPORT_DIRECT_RING, TransportProfile,
    extract_link_summary_from_cluster, get_node_arch, resolve_node_arch_from_model,
    resolve_transport_profile, solve_graph_transport_plan, solve_multipath_flow, solve_tile_plan,
)
from .topology import (
    AcyclicDirectPhase, AcyclicDirectSchedule, DirectPhaseEdge, DirectedLink,
    TopologyGraph, solve_acyclic_direct_phases,
)


class LinearTypestateError(TypeError):
    """Raised when async stage tokens violate linearity or storage aliases overlap in time."""


@dataclass(frozen=True)
class TileStageToken:
    """Linear async transfer token produced by async_load and consumed once by await."""
    token_id: str
    stage_id: int
    phase_bit: int
    buf_name: str
    byte_offset: int
    byte_len: int


@dataclass(frozen=True)
class AsyncOp:
    """Linearly-typed async copy or barrier wait elaborated by Pass 5."""
    kind: str  # "async_load" | "await_token"
    token: TileStageToken
    uses_hw_oob_zero: bool = False


@dataclass(frozen=True)
class AliasSlice:
    """Disjoint-in-time physical register or SRAM slice reuse certificate."""
    space: str  # "sram" | "reg"
    name: str
    byte_offset: int
    byte_len: int
    live_start: int
    live_end: int


# 3b. Level-2 Cluster / Network Async Collective Typestate (RDMA / PCIe P2P / TB5)


def _wire_red_op(name: str, basis: str) -> int:
    return (RED_SUM_HAD_I8 if name in ("had8", "had8_gather", "had_int8") else (RED_SUM_HAD_I6 if name in ("had6_pk", "had_int6_pk") else RED_SUM_F32)) if basis == "fwht64" else RED_SUM_F32


@dataclass(frozen=True)
class WireCodecSpec:
    """Typed network wire codec projected from ``codec_algebra.CodecExpr``."""

    name: str
    red_op: int = -1
    bits_per_elem: float = -1.0
    basis: str = ""
    codec_expr: CodecExpr | None = None

    def __post_init__(self) -> None:
        had_expr = self.codec_expr is not None
        d_name, eff_basis, eff_bpe, expr = resolve_wire_codec_fields(self.name, self.bits_per_elem, self.basis, self.codec_expr)
        eff_red = self.red_op if self.red_op >= 0 else (_wire_red_op(d_name, eff_basis) if had_expr else RED_SUM_F32)
        for k, v in (("red_op", eff_red), ("bits_per_elem", eff_bpe), ("basis", eff_basis), ("codec_expr", expr)):
            object.__setattr__(self, k, v)

    @classmethod
    def from_codec_expr(cls, expr: CodecExpr, *, name: str | None = None, red_op: int | None = None, bits_per_elem: float | None = None) -> WireCodecSpec:
        d_name, d_basis, d_bpe, _ = project_wire_codec_expr(expr)
        return cls(
            name=name if name is not None else d_name,
            red_op=int(red_op) if red_op is not None else _wire_red_op(d_name, d_basis),
            bits_per_elem=float(bits_per_elem) if bits_per_elem is not None else d_bpe,
            basis=d_basis, codec_expr=expr,
        )

    def to_codec_expr(self) -> CodecExpr:
        return self.codec_expr if self.codec_expr is not None else infer_wire_codec_expr(self.name, self.bits_per_elem, self.basis)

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
    def wire_row_bytes(self, row_elems: int) -> int:
        return 0 if (self.is_zero_elided or row_elems <= 0) else int(math.ceil(int(row_elems) * self.bytes_per_elem))


WIRE_CODEC_RAW_U8 = WireCodecSpec.from_codec_expr(ATOM_INT8, name="raw_u8", red_op=RED_SUM_F32, bits_per_elem=8.0)
WIRE_CODEC_BF16 = WireCodecSpec.from_codec_expr(ATOM_WIRE_BF16, name="bf16")
WIRE_CODEC_HAD8 = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), name="had8", bits_per_elem=8.5)
WIRE_CODEC_HAD6_PK = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), name="had6_pk", bits_per_elem=6.5)
WIRE_CODEC_HAD8_GATHER = WireCodecSpec.from_codec_expr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8), name="had8_gather", bits_per_elem=8.5)


# 3c. Composable Product-Monoid Pipelines: IR_OP(IR_OP(...)) instead of a*b*c*d


class MemorySpace(str, Enum):
    """Physical memory space of a Tile placement."""
    REG = "reg"
    SMEM = "sram"
    HBM = "hbm"
    UNIFIED = "unified"


@dataclass(frozen=True)
class Placement:
    """Where a tile resides; src.placement == dst.placement enables register/SRAM fusion."""
    node_id: int = 0
    device_id: int = 0
    space: MemorySpace = MemorySpace.HBM


class TileIndexMapKind(str, Enum):
    """Orthogonal row/tile index morphism (replaces contiguous vs gather vs scatter forks)."""
    CONTIGUOUS = "contiguous"
    GATHER = "gather"
    SCATTER = "scatter"


@dataclass(frozen=True)
class TileIndexMap:
    """Typed coordinate permutation/selection attached to any tile read/write/transfer."""
    kind: TileIndexMapKind = TileIndexMapKind.CONTIGUOUS
    index_buf: str = ""
    count_buf: str = ""


class RowOpKind(str, Enum):
    """Orthogonal row-wise unary/binary operator in a composable TilePipeline."""
    IDENTITY = "identity"
    RMS_NORM = "rms_norm"
    RESIDUAL_RMS_NORM = "residual_rms_norm"
    SWIGLU = "swiglu"
    GEGLU = "geglu"


class OrthoTransformKind(str, Enum):
    """Orthogonal self-inverse block transform composable before any quantizer."""
    IDENTITY = "identity"
    FWHT64 = "fwht64"


class StratumPackKind(str, Enum):
    """Orthogonal output storage/wire stratum sink (replaces *_bf16/*_i8/*_fp8 forks)."""
    STORE_BF16 = "store_bf16"
    ROW_QUANT_I8 = "row_quant_i8"
    ROW_QUANT_FP8 = "row_quant_fp8"
    TENSOR_QUANT_FP8 = "tensor_quant_fp8"
    COL_TRANSPOSE_FP8 = "col_transpose_fp8"
    MIXED_NVFP4 = "mixed_nvfp4"
    WIRE_HAD8 = "wire_had8"
    WIRE_HAD6_PK = "wire_had6_pk"


@dataclass(frozen=True)
class TileOpExpr:
    """Composable AST expression ``IR_OP(IR_OP(...))`` eliminating combinatorial inlining.

    Examples:
      - ``pack(ROW_QUANT_I8, ortho(FWHT64, row(RMS_NORM, x)))``
        replaces ``add_fused_rmsnorm_fwht64_quant_i8``
      - ``pack(STORE_BF16, ortho(IDENTITY, row(RMS_NORM, x)))``
        replaces ``add_rmsnorm_bf16``
      - ``pack(ROW_QUANT_I8, ortho(FWHT64, row(SWIGLU, x)))``
        replaces ``add_fused_swiglu_fwht64_quant_i8``
      - ``fold(C1_ONLINE_SOFTMAX, decode(HAD6_PK, transfer(vc=1, encode(HAD6_PK, x))))``
        replaces ``sm120_cp_softmax_p2p_{push,wait_merge}_had6_pk``
    """

    op: str
    params: tuple[tuple[str, Any], ...] = ()
    child: "TileOpExpr | None" = None

    def depth(self) -> int:
        return 1 + (self.child.depth() if self.child is not None else 0)

    def stages(self) -> tuple["TileOpExpr", ...]:
        """Return stages in dataflow execution order (innermost producer -> outermost sink)."""
        out: list[TileOpExpr] = []
        cur: TileOpExpr | None = self
        while cur is not None:
            out.append(cur)
            cur = cur.child
        out.reverse()
        return tuple(out)

    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)

    def canonical_signature(self) -> str:
        parts = []
        for st in self.stages():
            pstr = ",".join(f"{k}={v}" for k, v in st.params)
            parts.append(f"{st.op}({pstr})" if pstr else st.op)
        return " -> ".join(parts)


def ir_source(name: str, placement: Placement = Placement()) -> TileOpExpr:
    return TileOpExpr("source", (("name", name), ("placement", placement)))


def ir_row_op(
    child: TileOpExpr, kind: RowOpKind, *, eps: float = 1e-6,
    has_weight: bool = True, has_residual: bool = False,
) -> TileOpExpr:
    if kind == RowOpKind.IDENTITY:
        return child
    return TileOpExpr(
        "row_op",
        (("kind", kind.value), ("eps", float(eps)), ("has_weight", bool(has_weight)), ("has_residual", bool(has_residual))),
        child=child,
    )


def ir_ortho(child: TileOpExpr, kind: OrthoTransformKind, *, walsh_row: int = 0) -> TileOpExpr:
    if kind == OrthoTransformKind.IDENTITY:
        return child
    return TileOpExpr("ortho", (("kind", kind.value), ("walsh_row", int(walsh_row) & 63)), child=child)


def ir_pack(child: TileOpExpr, kind: StratumPackKind) -> TileOpExpr:
    return TileOpExpr("pack", (("kind", kind.value),), child=child)


def decompose_row_pipeline(expr: TileOpExpr) -> tuple[RowOpKind, OrthoTransformKind, StratumPackKind, dict[str, Any]]:
    """Extract orthogonal (RowOp, OrthoTransform, StratumPack) factors from a TileOpExpr."""
    row_kind = RowOpKind.IDENTITY
    ortho_kind = OrthoTransformKind.IDENTITY
    pack_kind = StratumPackKind.STORE_BF16
    attrs: dict[str, Any] = {"eps": 1e-6, "walsh_row": 0, "has_weight": False, "has_residual": False}
    for st in expr.stages():
        pd = st.param_dict()
        if st.op == "row_op":
            row_kind = RowOpKind(pd["kind"])
            attrs["eps"] = float(pd.get("eps", 1e-6))
            attrs["has_weight"] = bool(pd.get("has_weight", True))
            attrs["has_residual"] = bool(pd.get("has_residual", False))
        elif st.op == "ortho":
            ortho_kind = OrthoTransformKind(pd["kind"])
            attrs["walsh_row"] = int(pd.get("walsh_row", 0))
        elif st.op == "pack":
            pack_kind = StratumPackKind(pd["kind"])
    return row_kind, ortho_kind, pack_kind, attrs


class TransferMechanism(str, Enum):
    """Explicit hardware transfer directionality (eliminates erased read/write asymmetry)."""
    LOCAL_SRAM_FUSED = "local_sram_fused"
    POSTED_P2P_WRITE = "posted_p2p_write"          # PCIe5 / NVLink posted STG (2-4x faster than LDG on PHB)
    PULL_P2P_READ = "pull_p2p_read"                # Direct peer LDG (only optimal on symmetric NVLink/NVSwitch)
    HOST_PINNED_SOCKET_RAIL = "host_pinned_socket_rail"  # Pinned zero-copy GPU->NIC multi-rail TCP/UDP/RDMA
    RDMA_WRITE_IMM = "rdma_write_imm"              # InfiniBand / RoCE verbs RDMA WRITE_WITH_IMM
    TB5_MESH0_RDMA_WRITE = "tb5_mesh0_rdma_write"  # Apple Silicon TB5 /mesh0 posted RDMA write


class SyncDomain(str, Enum):
    """Explicit memory-ordering / completion domain for a tile transfer."""
    NONE = "none"
    SYS_RELEASE_ACQUIRE = "sys_release_acquire"    # CUDA st.release.sys / ld.acquire.sys
    HOST_PINNED_DOORBELL = "host_pinned_doorbell"  # Device-mapped pinned flag + async NIC rail worker
    RDMA_CQ = "rdma_cq"                            # Verbs completion queue / imm data
    MTL_SHARED_EVENT = "mtl_shared_event"          # Metal 4 MTLSharedEvent + /mesh0 doorbell


@dataclass(frozen=True)
class InterconnectLink:
    """Physical directed interconnect link shared by concurrent collectives."""
    link_id: str
    transport: str           # "pcie_p2p" | "tb5_rdma" | "nvlink" | "tb_ip_rail" | "eth_rail" | "roce_rdma"
    bandwidth_gbs: float
    latency_us: float
    full_duplex: bool = True
    num_virtual_channels: int = 8
    src_node: int = 0
    dst_node: int = 0
    src_device: int = 0
    dst_device: int = 0
    write_bw_gbs: Optional[float] = None
    read_bw_gbs: Optional[float] = None
    preferred_mechanism: TransferMechanism = TransferMechanism.POSTED_P2P_WRITE
    sync_domain: SyncDomain = SyncDomain.SYS_RELEASE_ACQUIRE
    rail_addr: str = ""      # Optional IP/interface binding (e.g. "10.77.20.2" / "thunderbolt0")

    def effective_bw_gbs(self, mechanism: Optional[TransferMechanism] = None) -> float:
        mech = mechanism or self.preferred_mechanism
        if mech == TransferMechanism.PULL_P2P_READ:
            if self.read_bw_gbs is not None:
                return max(0.05, float(self.read_bw_gbs))
            # PCIe PHB non-posted reads pay ~2.5x penalty vs posted writes
            if self.transport == "pcie_p2p":
                return max(0.05, float(self.bandwidth_gbs) * 0.40)
        if self.write_bw_gbs is not None:
            return max(0.05, float(self.write_bw_gbs))
        return max(0.05, float(self.bandwidth_gbs))

    @property
    def is_intra_node(self) -> bool:
        return self.src_node == self.dst_node


PCIE5_X16_P2P_LINK = InterconnectLink(
    "pcie5_p2p_0", "pcie_p2p", 56.0, 2.5, True, 8,
    write_bw_gbs=56.0, read_bw_gbs=22.0,
    preferred_mechanism=TransferMechanism.POSTED_P2P_WRITE,
    sync_domain=SyncDomain.SYS_RELEASE_ACQUIRE,
)
_TB5_DEFAULT_PROF = resolve_transport_profile(80_000_000_000, "direct-nhi")
TB5_MESH0_RDMA_LINK = InterconnectLink(
    "mesh0_one_sided_0", getattr(_TB5_DEFAULT_PROF, "transport", "direct-nhi"),
    _TB5_DEFAULT_PROF.rate_gbs, _TB5_DEFAULT_PROF.latency_us, True, 8,
    write_bw_gbs=_TB5_DEFAULT_PROF.rate_gbs,
    read_bw_gbs=_TB5_DEFAULT_PROF.rate_gbs,
    preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE,
    sync_domain=SyncDomain.MTL_SHARED_EVENT,
)


@dataclass(frozen=True)
class VirtualChannel:
    """Independent per-collective tile stream on a shared physical link (no global dev_seq)."""

    link_id: str
    vc_id: int
    ring_slots: int = 2


@dataclass(frozen=True)
class TileTransferEdge:
    """First-class cross-placement tile edge unifying dispatch, combine, CP-softmax, TP, & SSM scan.

    Algebraic form:
      ``Fold(monoid_kind, Decode(wire_codec, dst_index_map(Transport(vc, Encode(wire_codec, src_index_map(src))))))``
    """

    edge_id: str
    src: Placement
    dst: Placement
    num_rows: int
    row_elems: int
    src_index_map: TileIndexMap = field(default_factory=TileIndexMap)
    dst_index_map: TileIndexMap = field(default_factory=TileIndexMap)
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK
    monoid_kind: str = "overwrite"  # "overwrite" | "c0_sum" | "c1_online_softmax" | "c2_affine_scan"
    alg_class: int = ALG_C0_COMM
    aux_bytes_per_row: int = 0      # e.g. 4B FP32 LSE for C1, 4B decay for C2, routing meta for EP
    compute_overlap_us: float = 0.0
    preferred_chunks: int = 0       # 0 = solved by joint wave x chunk x VC pass
    transfer_mechanism: Optional[TransferMechanism] = None
    sync_domain: Optional[SyncDomain] = None
    link_id: str = ""               # Explicit physical link binding (empty = fabric-routed)
    tier: int = 0                   # Hierarchical stage (0=intra-node, 1=inter-node/hop1, 2=hop2/bcast)
    depends_on: tuple[str, ...] = ()         # Full-edge causal barrier predecessors
    stream_depends_on: tuple[str, ...] = ()  # Cut-through per-chunk streaming predecessors (chunk c awaits chunk c)
    row_offset: int = 0             # Logical row slice start offset for multi-path striping
    hop_parent_id: str = ""         # Logical collective provenance across hops/rails
    src_basis: str = "identity"     # Producer basis: "identity" | "had64"
    dst_basis: str = "identity"     # Consumer basis: "identity" | "had64"
    skip_encode_fwht: bool = False  # True when src_basis == "had64" cancels publish FWHT64
    skip_decode_fwht: bool = False  # True when dst_basis == "had64" folds in Hadamard domain
    is_block_scalar_gain: bool = True   # True iff C2 affine scan gain `a` is block-scalar (H(a*x) = a*H(x))
    scan_direction: str = "forward"     # "forward" | "reverse" (for C2 associative prefix/suffix scan)
    operand_order: str = "peer_left"    # "peer_left" (forward) | "local_left" (reverse adjoint)
    interval: tuple[int, int] | None = None  # Explicit [lo, hi) rank/tile interval for ALG_C2_INTERVAL
    scan_gain_mode: str = "scalar"      # "scalar" | "diag" | "matrix_wy"
    transition_transpose: bool = False  # True on reverse-time adjoint matrix-scan edges (A^T)

    @property
    def effective_scalar_gain(self) -> bool:
        return bool(
            self.is_block_scalar_gain
            and self.scan_gain_mode not in ("diag", "matrix_wy")
            and self.monoid_kind.lower() not in _C2_MATRIX_SCAN_MONOIDS
        )

    @property
    def is_local_fusable(self) -> bool:
        return (
            self.src.node_id == self.dst.node_id
            and self.src.device_id == self.dst.device_id
        )

    @property
    def wire_bytes(self) -> int:
        payload = int(math.ceil(self.num_rows * self.row_elems * self.wire_codec.bytes_per_elem))
        return payload + self.num_rows * self.aux_bytes_per_row

    def to_ast(self, vc: VirtualChannel) -> TileOpExpr:
        """Represent this transfer edge explicitly as nested ``IR_OP(IR_OP(...))``."""
        x = ir_source(self.edge_id, self.src)
        x = TileOpExpr("index_map", (("side", "src"), ("kind", self.src_index_map.kind.value)), child=x)
        x = TileOpExpr(
            "wire_encode",
            (("codec", self.wire_codec.name), ("skip_fwht", self.skip_encode_fwht)),
            child=x,
        )
        x = TileOpExpr(
            "transport_vc",
            (("link", vc.link_id), ("vc", vc.vc_id), ("slots", vc.ring_slots)),
            child=x,
        )
        x = TileOpExpr(
            "wire_decode",
            (("codec", self.wire_codec.name), ("skip_fwht", self.skip_decode_fwht)),
            child=x,
        )
        x = TileOpExpr("index_map", (("side", "dst"), ("kind", self.dst_index_map.kind.value)), child=x)
        return TileOpExpr(
            "monoid_fold",
            (
                ("kind", self.monoid_kind),
                ("alg_class", self.alg_class),
                ("basis", self.dst_basis),
                ("scan_direction", self.scan_direction),
                ("operand_order", self.operand_order),
            ),
            child=x,
        )


_ALWAYS_HAD64_HOMOMORPHIC_MONOIDS = frozenset(
    {"overwrite", "c0_add", "c0_sum", "sum", "add", "c1_online_softmax", "online_softmax"}
)
_C2_AFFINE_SCAN_MONOIDS = frozenset({"c2_affine_scan", "affine_scan"})
_C2_MATRIX_SCAN_MONOIDS = frozenset({"c2_matrix_scan", "matrix_scan"})
_C2_SCAN_MONOIDS = _C2_AFFINE_SCAN_MONOIDS | _C2_MATRIX_SCAN_MONOIDS
_HAD64_HOMOMORPHIC_MONOIDS = _ALWAYS_HAD64_HOMOMORPHIC_MONOIDS | _C2_AFFINE_SCAN_MONOIDS


@dataclass(frozen=True)
class TileTransferGraph:
    """DAG of typed ``TileTransferEdge``s with rank participants and algebraic scan metadata."""

    graph_id: str
    edges: tuple[TileTransferEdge, ...]
    participants: tuple[Placement, ...] = ()
    alg_class: int = ALG_C0_COMM
    monoid_kind: str = "overwrite"
    scan_direction: str = "forward"
    scan_gain_mode: str = "scalar"
    metadata: tuple[tuple[str, Any], ...] = ()

    @property
    def num_ranks(self) -> int:
        return len(self.participants)

    def edges_by_tier(self) -> dict[int, tuple[TileTransferEdge, ...]]:
        buckets: dict[int, list[TileTransferEdge]] = {}
        for e in self.edges:
            buckets.setdefault(e.tier, []).append(e)
        return {t: tuple(es) for t, es in sorted(buckets.items())}


def pass_schedule_prefix_scan_c2(
    ranks: int | Sequence[int] | Sequence[Placement],
    *,
    num_rows: int = 1,
    row_elems: int = 64,
    direction: str = "forward",
    gain_mode: str = "scalar",
    wy_rank: int | None = None,
    fabric: Optional[InterconnectFabric] = None,
    wire_codec: WireCodecSpec = WIRE_CODEC_BF16,
    collective_id: str = "c2_prefix_scan",
) -> TileTransferGraph:
    """Exact associative exclusive prefix/suffix scan ``TileTransferGraph`` for ``ALG_C2_INTERVAL``."""
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    if gain_mode not in ("scalar", "diag", "matrix_wy"):
        raise ValueError(f"gain_mode must be 'scalar', 'diag', or 'matrix_wy', got {gain_mode!r}")

    if isinstance(ranks, int):
        parts = tuple(Placement(node_id=r, device_id=0, space=MemorySpace.HBM) for r in range(ranks))
    else:
        raw_list = list(ranks)
        parts = (
            () if not raw_list else (
                tuple(raw_list) if isinstance(raw_list[0], Placement)
                else tuple(Placement(node_id=int(r), device_id=0, space=MemorySpace.HBM) for r in raw_list)
            )
        )  # type: ignore[assignment]

    p = len(parts)
    is_scalar = gain_mode == "scalar"
    is_matrix_wy = gain_mode == "matrix_wy"
    edge_monoid_kind = "c2_matrix_scan" if is_matrix_wy else "c2_affine_scan"
    if is_matrix_wy:
        aux_bpr = (2 * int(wy_rank) * int(row_elems) * 4) if (wy_rank is not None and int(wy_rank) > 0) else (int(row_elems) ** 2 * 4)
    else:
        aux_bpr = 4 if is_scalar else int(row_elems) * 4
    op_order = "peer_left" if direction == "forward" else "local_left"
    trans_t = bool(is_matrix_wy and direction == "reverse")
    graph_id = f"{collective_id}_{direction}_{gain_mode}_p{p}"
    extra_meta = (("wy_rank", int(wy_rank)),) if (is_matrix_wy and wy_rank is not None) else ()

    if p <= 1:
        return TileTransferGraph(
            graph_id=graph_id, edges=(), participants=parts, alg_class=ALG_C2_INTERVAL,
            monoid_kind=edge_monoid_kind, scan_direction=direction, scan_gain_mode=gain_mode,
            metadata=(("rounds", 0), ("operand_order", op_order), *extra_meta),
        )

    num_rounds = math.ceil(math.log2(p))
    edges: list[TileTransferEdge] = []
    edge_order: dict[str, int] = {}
    recv_edges_at: list[list[str]] = [[] for _ in range(p)]
    tag = "fwd" if direction == "forward" else "rev"

    for rnd in range(num_rounds):
        stride = 1 << rnd
        round_recvs: list[tuple[int, str]] = []
        for idx in range(p - stride):
            if direction == "forward":
                src_idx, dst_idx, lo, hi = idx, idx + stride, max(0, idx + 1 - stride), idx + 1
            else:
                src_idx, dst_idx, lo, hi = idx + stride, idx, idx + stride, min(p, idx + 2 * stride)
            src_p, dst_p = parts[src_idx], parts[dst_idx]
            deps = tuple(sorted(set(recv_edges_at[src_idx]) | set(recv_edges_at[dst_idx]), key=edge_order.__getitem__))
            lk = None
            if fabric is not None:
                lk = fabric.fastest_link(src_p, dst_p)
                if lk is None and src_p.node_id != dst_p.node_id:
                    try:
                        lk = fabric.shortest_node_path(src_p.node_id, dst_p.node_id)[0]
                    except LinearTypestateError:
                        lk = None
            eid = f"{collective_id}_{tag}_r{rnd}_p{src_idx}_to_p{dst_idx}_iv{lo}_{hi}"
            edge_order[eid] = len(edges)
            edges.append(TileTransferEdge(
                edge_id=eid, src=src_p, dst=dst_p, num_rows=int(num_rows), row_elems=int(row_elems),
                wire_codec=wire_codec, monoid_kind=edge_monoid_kind, alg_class=ALG_C2_INTERVAL,
                aux_bytes_per_row=aux_bpr,
                transfer_mechanism=lk.preferred_mechanism if lk is not None else None,
                sync_domain=lk.sync_domain if lk is not None else None,
                link_id=lk.link_id if lk is not None else "",
                tier=rnd, depends_on=deps, hop_parent_id=collective_id,
                is_block_scalar_gain=is_scalar, scan_direction=direction, operand_order=op_order,
                interval=(lo, hi), scan_gain_mode=gain_mode, transition_transpose=trans_t,
            ))
            round_recvs.append((dst_idx, eid))
        for dst_idx, eid in round_recvs:
            recv_edges_at[dst_idx].append(eid)

    return TileTransferGraph(
        graph_id=graph_id, edges=tuple(edges), participants=parts, alg_class=ALG_C2_INTERVAL,
        monoid_kind=edge_monoid_kind, scan_direction=direction, scan_gain_mode=gain_mode,
        metadata=(("rounds", num_rounds), ("operand_order", op_order), *extra_meta),
    )


def _adjoint_index_map(imap: TileIndexMap) -> TileIndexMap:
    if imap.kind == TileIndexMapKind.GATHER:
        return replace(imap, kind=TileIndexMapKind.SCATTER)
    if imap.kind == TileIndexMapKind.SCATTER:
        return replace(imap, kind=TileIndexMapKind.GATHER)
    return imap


def adjoint_tile_transfer_edge(
    edge: TileTransferEdge,
) -> TileTransferEdge | tuple[TileTransferEdge, TileTransferEdge]:
    """Exact algebraic adjoint functor on a single ``TileTransferEdge``."""
    mk = edge.monoid_kind.lower()
    base = replace(
        edge, src=edge.dst, dst=edge.src,
        src_index_map=_adjoint_index_map(edge.dst_index_map),
        dst_index_map=_adjoint_index_map(edge.src_index_map),
        src_basis=edge.dst_basis, dst_basis=edge.src_basis,
        skip_encode_fwht=edge.skip_decode_fwht, skip_decode_fwht=edge.skip_encode_fwht,
    )
    if mk in ("c1_online_softmax", "online_softmax"):
        c0_base = replace(base, monoid_kind="c0_add", alg_class=ALG_C0_COMM, aux_bytes_per_row=0,
                          hop_parent_id=edge.hop_parent_id or edge.edge_id)
        return (replace(c0_base, edge_id=f"{edge.edge_id}_bwd_dq"), replace(c0_base, edge_id=f"{edge.edge_id}_bwd_dkv"))
    if mk in _C2_SCAN_MONOIDS or edge.alg_class == ALG_C2_INTERVAL:
        is_mat = mk in _C2_MATRIX_SCAN_MONOIDS or edge.scan_gain_mode == "matrix_wy"
        return replace(
            base,
            scan_direction="reverse" if edge.scan_direction == "forward" else "forward",
            operand_order="local_left" if edge.operand_order == "peer_left" else "peer_left",
            transition_transpose=(not edge.transition_transpose) if is_mat else edge.transition_transpose,
        )
    return base


def adjoint_tile_transfer_graph(graph: TileTransferGraph) -> TileTransferGraph:
    """Contravariant adjoint functor on a ``TileTransferGraph``."""
    is_c2 = graph.alg_class == ALG_C2_INTERVAL or graph.monoid_kind.lower() in _C2_SCAN_MONOIDS
    if not graph.edges:
        return replace(graph, scan_direction=("reverse" if graph.scan_direction == "forward" else "forward") if graph.alg_class == ALG_C2_INTERVAL else graph.scan_direction)

    tiers = [e.tier for e in graph.edges]
    tier_sum = max(tiers) + min(tiers)
    expanded_by_old: dict[str, tuple[TileTransferEdge, ...]] = {}
    for e in graph.edges:
        res = adjoint_tile_transfer_edge(e)
        expanded_by_old[e.edge_id] = res if isinstance(res, tuple) else (res,)

    rev_deps: dict[str, list[str]] = {e.edge_id: [] for e in graph.edges}
    rev_sdeps: dict[str, list[str]] = {e.edge_id: [] for e in graph.edges}
    for e in reversed(graph.edges):
        e_new_ids = tuple(ne.edge_id for ne in expanded_by_old[e.edge_id])
        for dep_id in e.depends_on:
            if dep_id in rev_deps:
                rev_deps[dep_id].extend(e_new_ids)
        for sdep_id in e.stream_depends_on:
            if sdep_id in rev_sdeps:
                rev_sdeps[sdep_id].extend(e_new_ids)

    adj_edges = [
        replace(ne, tier=tier_sum - e.tier, depends_on=tuple(rev_deps.get(e.edge_id, ())),
                stream_depends_on=tuple(rev_sdeps.get(e.edge_id, ())))
        for e in reversed(graph.edges) for ne in expanded_by_old[e.edge_id]
    ]
    if graph.monoid_kind.lower() in ("c1_online_softmax", "online_softmax"):
        new_monoid, new_alg, new_dir = "c0_add", ALG_C0_COMM, graph.scan_direction
    elif is_c2:
        new_monoid, new_alg, new_dir = graph.monoid_kind, ALG_C2_INTERVAL, ("reverse" if graph.scan_direction == "forward" else "forward")
    else:
        new_monoid, new_alg, new_dir = graph.monoid_kind, graph.alg_class, graph.scan_direction

    return TileTransferGraph(
        graph_id=graph.graph_id, edges=tuple(adj_edges), participants=graph.participants,
        alg_class=new_alg, monoid_kind=new_monoid, scan_direction=new_dir,
        scan_gain_mode=graph.scan_gain_mode, metadata=graph.metadata,
    )


@dataclass(frozen=True)
class TileTransferToken:
    """Linear per-VC, per-chunk transfer token for concurrent overlapping collectives."""

    token_id: str
    edge_id: str
    vc: VirtualChannel
    chunk_id: int
    slot_id: int
    row_lo: int
    row_hi: int
    wire_bytes: int
    alg_class: int
    monoid_kind: str


@dataclass(frozen=True)
class TileTransferOp:
    """One linearly-typed publish or await_fold action on a specific VirtualChannel."""

    kind: str  # "tile_publish" | "tile_await_fold"
    token: TileTransferToken
    edge: TileTransferEdge


@dataclass(frozen=True)
class ConcurrentTileTransferSchedule:
    """Co-scheduled multi-collective tile stream sharing one physical InterconnectLink."""

    link: InterconnectLink
    vc_assignments: tuple[tuple[str, VirtualChannel], ...]
    ops: tuple[TileTransferOp, ...]
    est_makespan_us: float
    est_exposed_comm_us: float
    concurrent_collectives: int


def verify_concurrent_tile_transfers(schedule: ConcurrentTileTransferSchedule) -> None:
    """Statically prove disjoint VCs, linear tokens, per-VC ring slots, and C2 intervals."""
    vc_to_edge: dict[tuple[str, int], str] = {}
    for edge_id, vc in schedule.vc_assignments:
        key = (vc.link_id, vc.vc_id)
        if key in vc_to_edge and vc_to_edge[key] != edge_id:
            raise LinearTypestateError(f"VirtualChannel collision on {key}: {vc_to_edge[key]!r} vs {edge_id!r}")
        vc_to_edge[key] = edge_id

    in_flight: dict[str, TileTransferToken] = {}
    consumed: set[str] = set()
    in_flight_per_vc: dict[tuple[str, int], set[int]] = {}
    c2_intervals: dict[str, list[tuple[int, int]]] = {}
    for op in schedule.ops:
        tok = op.token
        vc_key = (tok.vc.link_id, tok.vc.vc_id)
        if op.kind == "tile_publish":
            if tok.token_id in in_flight or tok.token_id in consumed:
                raise LinearTypestateError(f"Duplicate tile_publish token: {tok.token_id!r}")
            used_slots = in_flight_per_vc.setdefault(vc_key, set())
            if tok.slot_id in used_slots:
                raise LinearTypestateError(f"VC ring slot hazard on {vc_key} slot {tok.slot_id}: {tok.token_id!r}")
            used_slots.add(tok.slot_id)
            in_flight[tok.token_id] = tok
        elif op.kind == "tile_await_fold":
            if tok.token_id not in in_flight:
                raise LinearTypestateError(f"Awaiting unproduced or already-consumed transfer token: {tok.token_id!r}")
            del in_flight[tok.token_id]
            in_flight_per_vc[vc_key].discard(tok.slot_id)
            consumed.add(tok.token_id)
            if tok.alg_class == ALG_C2_INTERVAL:
                c2_intervals.setdefault(tok.edge_id, []).append((tok.row_lo, tok.row_hi))
        else:
            raise LinearTypestateError(f"Unknown TileTransferOp kind: {op.kind!r}")
    if in_flight:
        raise LinearTypestateError(f"Unawaited (leaked) tile transfer tokens: {sorted(in_flight.keys())}")
    for eid, ivs in c2_intervals.items():
        for i in range(1, len(ivs)):
            if ivs[i][0] != ivs[i - 1][1]:
                raise LinearTypestateError(f"Non-contiguous ALG_C2_INTERVAL merge on edge {eid!r}: {ivs[i - 1]} -> {ivs[i]}")


def pass_schedule_concurrent_tile_transfers(
    edges: Sequence[TileTransferEdge],
    link: InterconnectLink,
    *,
    ring_slots: int = 2,
    dma_caps: Optional[DmaDriverCaps] = None,
) -> ConcurrentTileTransferSchedule:
    """Co-schedule concurrent collectives over one physical link with disjoint VCs."""
    remote_edges = [e for e in edges if not e.is_local_fusable]
    if not remote_edges:
        return ConcurrentTileTransferSchedule(link, (), (), 0.0, 0.0, 0)
    if len(remote_edges) > link.num_virtual_channels:
        raise LinearTypestateError(
            f"Need {len(remote_edges)} VCs on link {link.link_id!r}, hardware provides {link.num_virtual_channels}"
        )

    eff_caps = dma_caps if dma_caps is not None else DmaDriverCaps.from_transport_profiles(
        (resolve_transport_profile(int(round(max(0.05, float(link.effective_bw_gbs())) * 8e9)), link.transport),)
    )
    page_bytes = max(1, int(eff_caps.page_bytes))
    crossing_specs = tuple(
        CrossingSpec(
            crossing_id=vc_idx, pages_per_frame=max(1, int(math.ceil(edge.wire_bytes / page_bytes))),
            grid_x=max(1, int(edge.num_rows)), compute_us=max(0.0, float(edge.compute_overlap_us)),
            link_summary=CrossingLinkSummary(
                src_rank=edge.src.node_id, peer_ranks=(edge.dst.node_id,), n_peers=1, min_hop=1, max_hop=1,
                n_relayed_peers=0, n_direct_ports=1,
                min_hop_bw_gbs=max(1e-6, float(link.effective_bw_gbs(edge.transfer_mechanism))),
                mp_bw_gbs=max(1e-6, float(link.effective_bw_gbs(edge.transfer_mechanism))),
                extra_mp_hops=0,
                db_gather_bw_gbs=max(1e-6, float(link.effective_bw_gbs(edge.transfer_mechanism))),
            ),
            allow_direct_ring=True, allow_strips=True,
        )
        for vc_idx, edge in enumerate(remote_edges)
    )
    transport_plans = solve_graph_transport_plan(crossing_specs, eff_caps)

    vc_assignments: list[tuple[str, VirtualChannel]] = []
    per_edge_chunks: list[tuple[TileTransferEdge, VirtualChannel, list[TileTransferToken]]] = []
    total_wire_bytes = 0
    max_compute_overlap = 0.0
    for vc_idx, edge in enumerate(remote_edges):
        vc = VirtualChannel(link.link_id, vc_idx, max(1, int(ring_slots)))
        vc_assignments.append((edge.edge_id, vc))
        n_chunks = max(1, min(edge.num_rows, int(edge.preferred_chunks if edge.preferred_chunks > 0 else transport_plans[vc_idx].strip_count)))
        span = max(1, math.ceil(edge.num_rows / n_chunks))
        toks: list[TileTransferToken] = []
        for c in range(n_chunks):
            lo, hi = c * span, (min(edge.num_rows, (c + 1) * span) if c + 1 < n_chunks else edge.num_rows)
            if lo < hi:
                c_bytes = max(64, int(math.ceil(edge.wire_bytes * ((hi - lo) / max(1, edge.num_rows)))))
                toks.append(TileTransferToken(
                    f"{edge.edge_id}_vc{vc_idx}_c{c}", edge.edge_id, vc, c, c % vc.ring_slots,
                    lo, hi, c_bytes, int(edge.alg_class), edge.monoid_kind,
                ))
        per_edge_chunks.append((edge, vc, toks))
        total_wire_bytes += edge.wire_bytes
        max_compute_overlap = max(max_compute_overlap, float(edge.compute_overlap_us))

    ops: list[TileTransferOp] = []
    max_chunks = max((len(t) for _, _, t in per_edge_chunks), default=0)
    pending_per_vc: list[list[tuple[TileTransferEdge, TileTransferToken]]] = [[] for _ in per_edge_chunks]
    for c in range(max_chunks):
        for i, (edge, vc, toks) in enumerate(per_edge_chunks):
            if c < len(toks):
                if len(pending_per_vc[i]) >= vc.ring_slots:
                    old_e, old_t = pending_per_vc[i].pop(0)
                    ops.append(TileTransferOp("tile_await_fold", old_t, old_e))
                ops.append(TileTransferOp("tile_publish", toks[c], edge))
                pending_per_vc[i].append((edge, toks[c]))
    while any(pending_per_vc):
        for i in range(len(per_edge_chunks)):
            if pending_per_vc[i]:
                old_e, old_t = pending_per_vc[i].pop(0)
                ops.append(TileTransferOp("tile_await_fold", old_t, old_e))

    duplex_mult = 1.0 if link.full_duplex else 2.0
    raw_link_us = link.latency_us + (total_wire_bytes * duplex_mult / max(1.0, link.bandwidth_gbs * 1e9)) * 1e6
    exposed_us = max(link.latency_us, raw_link_us - max_compute_overlap)
    sched = ConcurrentTileTransferSchedule(
        link=link, vc_assignments=tuple(vc_assignments), ops=tuple(ops),
        est_makespan_us=round(raw_link_us, 3), est_exposed_comm_us=round(exposed_us, 3),
        concurrent_collectives=len(remote_edges),
    )
    verify_concurrent_tile_transfers(sched)
    return sched


# Multi-Tier, Multi-Hop, Asymmetric InterconnectFabric & Joint WavexChunkxVC


def _resolve_fabric_dma_caps(
    fabric: "InterconnectFabric",
    dma_caps: Optional[DmaDriverCaps] = None,
) -> DmaDriverCaps:
    if isinstance(dma_caps, DmaDriverCaps):
        return dma_caps
    if getattr(fabric, "dma_caps", None) is not None:
        return fabric.dma_caps  # type: ignore[return-value]
    profs = [
        resolve_transport_profile(int(round(max(0.05, float(lk.effective_bw_gbs())) * 8e9)), lk.transport)
        for lk in fabric.links
    ]
    return DmaDriverCaps.from_transport_profiles(profs) if profs else DmaDriverCaps()


@dataclass(frozen=True)
class InterconnectFabric:
    """Directed multi-link cluster fabric (intra-node PCIe/NVLink, TB4/TB5, IB/RoCE, or hybrid)."""

    fabric_id: str
    links: tuple[InterconnectLink, ...]
    node_shares: tuple[tuple[int, float], ...] = ()
    dma_caps: Optional[DmaDriverCaps] = None
    node_arches: dict[int, NodeArch] = field(default_factory=dict, hash=False)

    def link_by_id(self, link_id: str) -> Optional[InterconnectLink]:
        return next((lk for lk in self.links if lk.link_id == link_id), None)

    def direct_links(self, src: Placement, dst: Placement) -> tuple[InterconnectLink, ...]:
        """All direct physical links from ``src`` to ``dst`` (supports multi-rail)."""
        return tuple(
            lk for lk in self.links
            if lk.src_node == src.node_id and lk.dst_node == dst.node_id
            and ((not lk.is_intra_node) or (lk.src_device == src.device_id and lk.dst_device == dst.device_id))
        )

    def fastest_link(self, src: Placement, dst: Placement) -> Optional[InterconnectLink]:
        cands = self.direct_links(src, dst)
        return max(cands, key=lambda lk: (lk.effective_bw_gbs(), -lk.latency_us)) if cands else None

    def shortest_node_path(
        self, src_node: int, dst_node: int, payload_bytes: int = 65536
    ) -> tuple[InterconnectLink, ...]:
        """Minimum-time directed inter-node path (Dijkstra over alpha + bytes/beta)."""
        if src_node == dst_node:
            return ()
        adj: dict[int, list[InterconnectLink]] = {}
        for lk in self.links:
            if not lk.is_intra_node:
                adj.setdefault(lk.src_node, []).append(lk)
        dist: dict[int, float] = {src_node: 0.0}
        prev: dict[int, tuple[int, InterconnectLink]] = {}
        visited: set[int] = set()
        while True:
            cur = min((n for n in dist if n not in visited), key=dist.__getitem__, default=None)
            if cur is None or cur == dst_node:
                break
            visited.add(cur)
            cur_d = dist[cur]
            for lk in adj.get(cur, ()):
                nd = cur_d + lk.latency_us + (payload_bytes / max(1.0, lk.effective_bw_gbs() * 1e9)) * 1e6
                if nd < dist.get(lk.dst_node, float("inf")):
                    dist[lk.dst_node] = nd
                    prev[lk.dst_node] = (cur, lk)
        if dst_node not in prev:
            raise LinearTypestateError(f"No directed path from node {src_node} to node {dst_node} in fabric {self.fabric_id!r}")
        path: list[InterconnectLink] = []
        n = dst_node
        while n != src_node:
            n, lk = prev[n]
            path.append(lk)
        path.reverse()
        return tuple(path)

    def node_share(self, node_id: int) -> float:
        return next((float(sh) for nid, sh in self.node_shares if nid == node_id), 1.0)

    @classmethod
    def from_mesh_stat(
        cls,
        stat: Mapping[str, Any],
        *,
        fabric_id: str = "live_mesh_stat",
        num_virtual_channels: int = 8,
        fallback_node_arch: Optional[NodeArch] = None,
    ) -> "InterconnectFabric":
        """Build a deterministic, rank-invariant ``InterconnectFabric`` from ``mesh-stat`` JSON."""
        dc = stat.get("dma_caps")
        raw_structural = DmaDriverCaps.from_dict(dc) if (isinstance(dc, Mapping) and dc) else DmaDriverCaps.from_mesh_stat(stat)
        local_node = int(stat.get("node", 0))
        peer_transport: dict[tuple[int, int], str] = {}
        for pr in (stat.get("peers") or ()):
            if not isinstance(pr, Mapping):
                continue
            pnode = int(pr.get("node", 0))
            tr_raw = str(pr.get("transport", "")).strip().lower()
            if pnode > 0 and tr_raw:
                tr_norm = "direct-nhi" if tr_raw in ("direct-nhi", "direct_nhi", "nhi") else tr_raw
                pair = (min(local_node, pnode), max(local_node, pnode))
                if pair not in peer_transport or tr_norm == "ibv":
                    peer_transport[pair] = tr_norm

        parsed_links: list[tuple[int, int, int, str]] = []
        for e in ((stat.get("map") or {}).get("links") or ()):
            if not isinstance(e, Sequence) or isinstance(e, (str, bytes)) or len(e) < 2:
                continue
            u, v = min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))
            bps_val = int(e[2]) if (len(e) > 2 and e[2] is not None and float(e[2]) > 0.0) else 40_000_000_000
            tr_e = str(e[3]).strip().lower() if (len(e) > 3 and e[3] is not None and str(e[3]).strip()) else peer_transport.get((u, v), "ibv")
            parsed_links.append((u, v, bps_val, tr_e))
        parsed_links.sort()

        profiles: list[TransportProfile] = []
        links: list[InterconnectLink] = []
        for i, (u, v, bps, tr_e) in enumerate(parsed_links):
            prof = resolve_transport_profile(bps, tr_e)
            profiles.append(prof)
            bw, lat = float(prof.rate_gbs), float(prof.latency_us)
            tr_name = getattr(prof, "transport", tr_e)
            for s, d in ((u, v), (v, u)):
                links.append(InterconnectLink(
                    link_id=f"mesh0_c{i}_n{s}_to_n{d}", transport=tr_name, bandwidth_gbs=bw, latency_us=lat,
                    full_duplex=True, num_virtual_channels=int(num_virtual_channels), src_node=s, dst_node=d,
                    write_bw_gbs=bw, read_bw_gbs=bw,
                    preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE,
                    sync_domain=SyncDomain.MTL_SHARED_EVENT,
                ))

        caps = DmaDriverCaps.from_transport_profiles(profiles, structural=raw_structural)
        node_arches: dict[int, NodeArch] = {}
        for nd in (stat.get("nodes") or ()):
            if not isinstance(nd, Mapping) or nd.get("node") is None:
                continue
            nid, model_str = int(nd["node"]), str(nd.get("model") or "").strip()
            if model_str:
                try:
                    node_arches[nid] = resolve_node_arch_from_model(model_str, fallback=fallback_node_arch)
                except KeyError:
                    if fallback_node_arch is not None:
                        node_arches[nid] = fallback_node_arch
            elif fallback_node_arch is not None:
                node_arches[nid] = fallback_node_arch
        return cls(fabric_id=fabric_id, links=tuple(links), dma_caps=caps, node_arches=node_arches)

    def max_flow_paths(
        self,
        src_nodes: Sequence[Any],
        dst_nodes: Sequence[Any],
        *,
        max_hops: int = 4,
        forbidden_nodes: frozenset[Any] = frozenset(),
        include_intra_node: bool = False,
    ) -> tuple[tuple[tuple[InterconnectLink, ...], float], ...]:
        """Exact shortest-augmenting-path (Edmonds-Karp) flow decomposition over the fabric."""
        if include_intra_node:
            src_set = {(int(n[0]), int(n[1])) for n in src_nodes}
            dst_set = {(int(n[0]), int(n[1])) for n in dst_nodes}
            cand_links = list(self.links)
            src_of = lambda lk: (int(lk.src_node), int(lk.src_device))
            dst_of = lambda lk: (int(lk.dst_node), int(lk.dst_device))
        else:
            src_set = {int(n) for n in src_nodes}
            dst_set = {int(n) for n in dst_nodes}
            cand_links = [lk for lk in self.links if not lk.is_intra_node]
            src_of = lambda lk: int(lk.src_node)
            dst_of = lambda lk: int(lk.dst_node)
        if not src_set or not dst_set or (src_set & dst_set):
            return ()

        cap = [float(lk.effective_bw_gbs()) for lk in cand_links]
        adj: dict[Any, list[int]] = {}
        for idx, lk in enumerate(cand_links):
            adj.setdefault(src_of(lk), []).append(idx)

        results: list[tuple[tuple[InterconnectLink, ...], float]] = []
        while True:
            queue: list[tuple[Any, int]] = [(s, 0) for s in sorted(src_set)]
            parent: dict[Any, tuple[Any, int]] = {}
            visited: set[Any] = set(src_set)
            found_dst: Any = None
            head = 0
            while head < len(queue):
                u, depth = queue[head]
                head += 1
                if depth >= max_hops:
                    continue
                for idx in sorted(adj.get(u, ()), key=lambda i: (-cap[i], cand_links[i].latency_us)):
                    if cap[idx] <= 1e-6:
                        continue
                    v = dst_of(cand_links[idx])
                    if (v in forbidden_nodes and v not in dst_set) or v in visited:
                        continue
                    visited.add(v)
                    parent[v] = (u, idx)
                    if v in dst_set:
                        found_dst = v
                        break
                    queue.append((v, depth + 1))
                if found_dst is not None:
                    break
            if found_dst is None:
                break
            path_idxs: list[int] = []
            cur, bottleneck = found_dst, float("inf")
            while cur not in src_set:
                pu, lidx = parent[cur]
                path_idxs.append(lidx)
                bottleneck = min(bottleneck, cap[lidx])
                cur = pu
            path_idxs.reverse()
            for lidx in path_idxs:
                cap[lidx] -= bottleneck
            results.append((tuple(cand_links[i] for i in path_idxs), bottleneck))
        results.sort(key=lambda item: (len(item[0]), -item[1]))
        return tuple(results)

    def to_topology_graph(
        self,
        node_ids: Sequence[int] | None = None,
        *,
        include_intra_node: bool = False,
    ) -> TopologyGraph:
        """Project this ``InterconnectFabric`` onto an aggregate ``TopologyGraph``."""
        grouped: dict[tuple[Any, Any], list[InterconnectLink]] = {}
        discovered: list[Any] = []
        disc_set: set[Any] = set()
        if not include_intra_node and node_ids is not None:
            for nid in node_ids:
                ni = int(nid)
                if ni not in disc_set:
                    disc_set.add(ni)
                    discovered.append(ni)
        for lk in self.links:
            if not include_intra_node and lk.is_intra_node:
                continue
            u: Any = (int(lk.src_node), int(lk.src_device)) if include_intra_node else int(lk.src_node)
            v: Any = (int(lk.dst_node), int(lk.dst_device)) if include_intra_node else int(lk.dst_node)
            if u == v:
                continue
            for pt in (u, v):
                if pt not in disc_set:
                    disc_set.add(pt)
                    discovered.append(pt)
            grouped.setdefault((u, v), []).append(lk)
        links = [
            DirectedLink(u, v, len(lks), sum(lk.effective_bw_gbs() for lk in lks), min(float(lk.latency_us) for lk in lks))
            for (u, v), lks in grouped.items()
        ]
        return TopologyGraph(tuple(discovered), links)


def build_ws1_ws2_fabric(
    *,
    tb_rail_gbs: float = 5.0,
    eth_rail_gbs: float = 1.25,
    pcie_write_gbs: float = 56.0,
    pcie_read_gbs: float = 22.0,
) -> InterconnectFabric:
    """Real 2D hierarchical fabric for ws-1 <-> ws-2 (2 nodes x 2 RTX 5090s)."""
    links: list[InterconnectLink] = [
        InterconnectLink(
            f"ws{n+1}_pcie5_g{a}_g{b}", "pcie_p2p", pcie_write_gbs, 2.5, True, 8,
            n, n, a, b, pcie_write_gbs, pcie_read_gbs,
            TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE,
        )
        for n in (0, 1) for a, b in ((0, 1), (1, 0))
    ]
    for src_n, dst_n in ((0, 1), (1, 0)):
        for tag, tr, bw, lat, subnet in (
            ("tb0_40g", "tb_ip_rail", tb_rail_gbs, 14.0, "10.77.20"),
            ("eth_10g", "eth_rail", eth_rail_gbs, 22.0, "10.77.12"),
        ):
            links.append(InterconnectLink(
                f"ws{src_n+1}_to_ws{dst_n+1}_{tag}", tr, bw, lat, True, 8,
                src_n, dst_n, 0, 0, bw, bw * 0.5,
                TransferMechanism.HOST_PINNED_SOCKET_RAIL, SyncDomain.HOST_PINNED_DOORBELL,
                f"{subnet}.{dst_n+1}",
            ))
    return InterconnectFabric("ws1_ws2_2d_dual_rail", tuple(links), ((0, 0.5), (1, 0.5)), node_arches={0: RTX_5090_NODE, 1: RTX_5090_NODE})


def _select_edge_codec(
    link: InterconnectLink,
    num_rows: int,
    row_elems: int,
    *,
    is_relay_or_bottleneck: bool,
    min_compress_bytes: Optional[int] = None,
    node: str | NodeArch | None = None,
    node_arches: Optional[Mapping[int, NodeArch]] = None,
) -> WireCodecSpec:
    """Per-edge codec selection via ``codec.select_codec_route`` against link BW & ``NodeArch``."""
    raw_bytes = max(0, int(num_rows)) * max(0, int(row_elems)) * 2
    arch: Optional[NodeArch] = (
        get_node_arch(node) if node is not None
        else (node_arches.get(int(link.src_node)) or next(iter(node_arches.values()), None)) if node_arches else None
    )
    if arch is None:
        if link.sync_domain == SyncDomain.SYS_RELEASE_ACQUIRE or link.transport in ("pcie_p2p", "nvlink"):
            arch = RTX_5090_NODE
        else:
            return WIRE_CODEC_BF16
    if raw_bytes <= 0 or (row_elems % max(1, int(arch.fwht_quantum))) != 0:
        return WIRE_CODEC_BF16
    if min_compress_bytes is not None and raw_bytes < int(min_compress_bytes):
        return WIRE_CODEC_BF16
    wire_table = tuple(s for s in build_wire_codec_table(arch) if s.codec_id in (CODEC_BF16, CODEC_HAD_INT8, CODEC_HAD_INT6_PK))
    decision = select_codec_route(
        raw_bytes, max(1e-6, float(link.effective_bw_gbs())) * 8.0,
        CodecPolicy(mode="sync", max_kl=0.01, require_in_switch_reduce=not is_relay_or_bottleneck),
        table=wire_table, node=arch,
    )
    return {CODEC_HAD_INT6_PK: WIRE_CODEC_HAD6_PK, CODEC_HAD_INT8: WIRE_CODEC_HAD8}.get(decision.codec_id, WIRE_CODEC_BF16)


def pass_decompose_hierarchical_collective(
    collective_id: str,
    participants: Sequence[Placement],
    *,
    num_rows: int,
    row_elems: int,
    monoid_kind: str,
    alg_class: int,
    fabric: InterconnectFabric,
    aux_bytes_per_row: int = 0,
    compute_overlap_us: float = 0.0,
    broadcast_result: bool = True,
    root_node: Optional[int] = None,
    dma_caps: Optional[DmaDriverCaps] = None,
) -> tuple[TileTransferEdge, ...]:
    """Decompose an N-device collective over any 2D, asymmetric, or multi-hop fabric."""
    if len(participants) <= 1 or num_rows <= 0 or row_elems <= 0:
        return ()

    by_node: dict[int, list[Placement]] = {}
    for p in participants:
        by_node.setdefault(p.node_id, []).append(p)
    node_ids = sorted(by_node.keys())
    leaders: dict[int, Placement] = {nid: by_node[nid][0] for nid in node_ids}
    edges: list[TileTransferEdge] = []
    intra_done_by_node: dict[int, list[str]] = {nid: [] for nid in node_ids}

    def _place(nid: int) -> Placement:
        return leaders.get(nid, Placement(int(nid), 0, "switch_relay"))

    for nid in node_ids:
        leader = leaders[nid]
        for peer in by_node[nid][1:]:
            lk = fabric.fastest_link(peer, leader)
            if lk is None:
                continue
            eid = f"{collective_id}_t0_n{nid}_g{peer.device_id}_to_g{leader.device_id}"
            edges.append(TileTransferEdge(
                edge_id=eid, src=peer, dst=leader, num_rows=num_rows, row_elems=row_elems,
                wire_codec=_select_edge_codec(lk, num_rows, row_elems, is_relay_or_bottleneck=False, node_arches=fabric.node_arches),
                monoid_kind=monoid_kind, alg_class=alg_class, aux_bytes_per_row=aux_bytes_per_row,
                compute_overlap_us=compute_overlap_us, transfer_mechanism=lk.preferred_mechanism,
                sync_domain=lk.sync_domain, link_id=lk.link_id, tier=0, hop_parent_id=collective_id,
            ))
            intra_done_by_node[nid].append(eid)

    def _emit_intra_bcast(bcast_ready: dict[int, list[str]], base_tier: int) -> None:
        for nid in node_ids:
            leader = leaders[nid]
            for peer in by_node[nid][1:]:
                lk = fabric.fastest_link(leader, peer)
                if lk is None:
                    continue
                edges.append(TileTransferEdge(
                    edge_id=f"{collective_id}_bcast_n{nid}_g{leader.device_id}_to_g{peer.device_id}",
                    src=leader, dst=peer, num_rows=num_rows, row_elems=row_elems,
                    wire_codec=_select_edge_codec(lk, num_rows, row_elems, is_relay_or_bottleneck=False, node_arches=fabric.node_arches),
                    monoid_kind="overwrite", alg_class=ALG_C0_COMM, aux_bytes_per_row=aux_bytes_per_row,
                    transfer_mechanism=lk.preferred_mechanism, sync_domain=lk.sync_domain, link_id=lk.link_id,
                    tier=base_tier, depends_on=tuple(bcast_ready.get(nid, ())), hop_parent_id=collective_id,
                ))

    if len(node_ids) == 1:
        if broadcast_result:
            _emit_intra_bcast(intra_done_by_node, 2)
        return tuple(edges)

    def _emit_multihop_chain(
        prefix: str, path: tuple[InterconnectLink, ...], r_rows: int, r_off: int, *,
        final_monoid: str, final_alg: int, tier_base: int, init_depends_on: tuple[str, ...],
        overlap_us: float = 0.0, stream_chunks: int = 0,
    ) -> str:
        n_hops = len(path)
        eff_chunks = stream_chunks
        if eff_chunks <= 0 and n_hops > 1 and r_rows > 1:
            caps_mh = _resolve_fabric_dma_caps(fabric, dma_caps)
            max_mh_c = min(int(caps_mh.max_row_strips), int(r_rows))
            hop_codecs = tuple(
                _select_edge_codec(lk, r_rows, row_elems, is_relay_or_bottleneck=(hi + 1 < n_hops or lk.src_node not in leaders or lk.dst_node not in leaders), node_arches=fabric.node_arches)
                for hi, lk in enumerate(path)
            )
            hop_wire_us = tuple(
                (math.ceil(r_rows * row_elems * hc.bytes_per_elem) + r_rows * aux_bytes_per_row) / max(1e-3, lk.effective_bw_gbs() * 1e3)
                for lk, hc in zip(path, hop_codecs)
            )
            sum_lat, db_alpha = sum(float(lk.latency_us) for lk in path), float(caps_mh.doorbell_alpha_us)
            best_c, best_t, cand_c = 1, float("inf"), 1
            while cand_c <= max_mh_c:
                stages = tuple((w / cand_c) + db_alpha for w in hop_wire_us)
                pipe_t = sum_lat + sum(stages) + (cand_c - 1) * max(stages)
                if pipe_t < best_t:
                    best_t, best_c = pipe_t, cand_c
                cand_c *= 2
            eff_chunks = best_c
        prev_eid = ""
        for hi, lk in enumerate(path):
            is_last = hi + 1 == n_hops
            eid = f"{prefix}_h{hi}_n{lk.src_node}_to_n{lk.dst_node}"
            is_relay_hop = (not is_last) or (lk.src_node not in leaders) or (lk.dst_node not in leaders)
            edges.append(TileTransferEdge(
                edge_id=eid, src=_place(lk.src_node), dst=_place(lk.dst_node),
                num_rows=r_rows, row_elems=row_elems,
                wire_codec=_select_edge_codec(lk, r_rows, row_elems, is_relay_or_bottleneck=is_relay_hop, node_arches=fabric.node_arches),
                monoid_kind=final_monoid if is_last else "overwrite",
                alg_class=final_alg if is_last else ALG_C0_COMM,
                aux_bytes_per_row=aux_bytes_per_row,
                compute_overlap_us=overlap_us if hi == 0 else 0.0, preferred_chunks=eff_chunks,
                transfer_mechanism=lk.preferred_mechanism, sync_domain=lk.sync_domain, link_id=lk.link_id,
                tier=tier_base + hi, depends_on=init_depends_on if hi == 0 else (),
                stream_depends_on=(prev_eid,) if hi > 0 else (), row_offset=r_off, hop_parent_id=collective_id,
            ))
            prev_eid = eid
        return prev_eid

    def _waterfill_rows_by_lat_bw(
        paths_bw: Sequence[tuple[tuple[InterconnectLink, ...], float]], total_rows: int,
    ) -> list[tuple[tuple[InterconnectLink, ...], int, int]]:
        if not paths_bw or total_rows <= 0:
            return []
        scored: list[tuple[float, float, tuple[InterconnectLink, ...]]] = []
        for pth, bw_gbs in paths_bw:
            alpha_us = sum(float(lk.latency_us) for lk in pth)
            is_relay = len(pth) > 1 or any(lk.src_node not in leaders or lk.dst_node not in leaders for lk in pth)
            codec = _select_edge_codec(pth[0], max(1, total_rows // max(1, len(paths_bw))), row_elems, is_relay_or_bottleneck=is_relay, node_arches=fabric.node_arches)
            b_per_row = max(1.0, row_elems * codec.bytes_per_elem + aux_bytes_per_row)
            scored.append((alpha_us, max(1e-6, (bw_gbs * 1e3) / b_per_row), pth))
        scored.sort(key=lambda item: (item[0], -item[1]))

        best_m, best_T, sum_b, sum_ab = 0, float("inf"), 0.0, 0.0
        for m, (alpha_m, b_m, _) in enumerate(scored):
            sum_b += b_m
            sum_ab += alpha_m * b_m
            T_m = (float(total_rows) + sum_ab) / sum_b
            if T_m > alpha_m and T_m < best_T:
                best_T, best_m = T_m, m
        active = scored[: best_m + 1]
        nz = [(pth, max(0.0, b_i * (best_T - alpha_i))) for alpha_i, b_i, pth in active]
        nz = [(pth, w) for pth, w in nz if w > 1e-6]
        if not nz:
            return [(scored[0][2], total_rows, 0)]
        nz = nz[: max(1, min(len(nz), total_rows))]
        tot_w = sum(w for _, w in nz)
        out: list[tuple[tuple[InterconnectLink, ...], int, int]] = []
        rem, off = total_rows, 0
        for i, (pth, w) in enumerate(nz):
            cnt = rem if i + 1 == len(nz) else min(max(1, int(round(total_rows * (w / max(1e-9, tot_w))))), rem - (len(nz) - i - 1))
            if cnt > 0:
                out.append((pth, cnt, off))
                rem -= cnt
                off += cnt
        return out

    if len(node_ids) == 2 and alg_class != ALG_C2_INTERVAL:
        n0, n1 = node_ids[0], node_ids[1]
        p01, p10 = fabric.max_flow_paths((n0,), (n1,)), fabric.max_flow_paths((n1,), (n0,))
        if p01 and p10:
            if broadcast_result:
                done_map = {n0: list(intra_done_by_node[n0]), n1: list(intra_done_by_node[n1])}
                for tag, src_n, dst_n, pths in (("f01", n0, n1, p01), ("f10", n1, n0, p10)):
                    for pi, (pth, cnt, off) in enumerate(_waterfill_rows_by_lat_bw(pths, num_rows)):
                        done_map[dst_n].append(_emit_multihop_chain(
                            f"{collective_id}_tp2_{tag}_p{pi}", pth, cnt, off,
                            final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
                            init_depends_on=tuple(intra_done_by_node[src_n]), overlap_us=compute_overlap_us,
                        ))
                _emit_intra_bcast(done_map, max((e.tier for e in edges), default=1) + 1)
            else:
                eff_r = root_node if (root_node in (n0, n1)) else n1
                src_n, pths = (n0, p01) if eff_r == n1 else (n1, p10)
                for pi, (pth, cnt, off) in enumerate(_waterfill_rows_by_lat_bw(pths, num_rows)):
                    _emit_multihop_chain(
                        f"{collective_id}_tp2_red_p{pi}", pth, cnt, off,
                        final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
                        init_depends_on=tuple(intra_done_by_node[src_n]), overlap_us=compute_overlap_us,
                    )
            return tuple(edges)

    if len(node_ids) == 4 and alg_class != ALG_C2_INTERVAL and broadcast_result and num_rows >= 4:
        def _pair_bw(u: int, v: int) -> float:
            return sum(lk.effective_bw_gbs() for lk in fabric.links if not lk.is_intra_node and lk.src_node == u and lk.dst_node == v)

        a0 = node_ids[0]
        splits = [((a0, node_ids[idx_p]), tuple(n for n in node_ids if n not in (a0, node_ids[idx_p]))) for idx_p in range(1, 4)]
        (s0a, s0b), (s1a, s1b) = max(
            splits, key=lambda sp: min(_pair_bw(*sp[0]), _pair_bw(*sp[1])) * 100.0 + _pair_bw(*sp[0]) + _pair_bw(*sp[1])
        )
        cut_01 = fabric.max_flow_paths((s0a, s0b), (s1a, s1b))
        if cut_01 and _pair_bw(s0a, s0b) > 0.0 and _pair_bw(s1a, s1b) > 0.0:
            used_rev_links: set[str] = set()

            def _reverse_path(pth: tuple[InterconnectLink, ...]) -> tuple[InterconnectLink, ...]:
                rev_hops: list[InterconnectLink] = []
                for lk in reversed(pth):
                    all_cands = [rlk for rlk in fabric.links if not rlk.is_intra_node and rlk.src_node == lk.dst_node and rlk.dst_node == lk.src_node]
                    cands = [rlk for rlk in all_cands if rlk.link_id not in used_rev_links] or all_cands
                    if not cands:
                        return fabric.shortest_node_path(pth[-1].dst_node, pth[0].src_node, payload_bytes=num_rows * row_elems * 2)
                    chosen = min(cands, key=lambda rlk: (-rlk.effective_bw_gbs(), rlk.latency_us))
                    used_rev_links.add(chosen.link_id)
                    rev_hops.append(chosen)
                return tuple(rev_hops)

            paired_slices = [(pth, _reverse_path(pth), cnt, off) for pth, cnt, off in _waterfill_rows_by_lat_bw(cut_01, num_rows)]
            s1_ready: dict[tuple[int, int, int], list[str]] = {}
            by_end_map: dict[int, list[tuple[int, int]]] = {n: [] for n in node_ids}
            for p_fwd, _, cnt, off in paired_slices:
                by_end_map[p_fwd[0].src_node].append((cnt, off))
                by_end_map[p_fwd[-1].dst_node].append((cnt, off))

            for pair_idx, (u, v) in enumerate(((s0a, s0b), (s1a, s1b))):
                for src_n, dst_n, tag in ((v, u, f"v{v}_to_u{u}"), (u, v, f"u{u}_to_v{v}")):
                    p_sd = fabric.max_flow_paths((src_n,), (dst_n,), max_hops=1)
                    for si, (cnt, off) in enumerate(by_end_map[dst_n]):
                        deps = list(intra_done_by_node[dst_n])
                        for ri, (pth, rcnt, roff) in enumerate(_waterfill_rows_by_lat_bw(p_sd, cnt)):
                            deps.append(_emit_multihop_chain(
                                f"{collective_id}_s1_p{pair_idx}_{tag}_s{si}_r{ri}", pth, rcnt, off + roff,
                                final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
                                init_depends_on=tuple(intra_done_by_node[src_n]), overlap_us=compute_overlap_us,
                            ))
                        s1_ready[(dst_n, off, cnt)] = deps

            s2_tier = max((e.tier for e in edges), default=1) + 1
            s2_done_by_node_slice: dict[int, list[tuple[int, int, str]]] = {n: [] for n in node_ids}
            for pi, (p_fwd, p_rev, cnt, off) in enumerate(paired_slices):
                u_n, v_n = p_fwd[0].src_node, p_fwd[-1].dst_node
                for tag, pth, s_n, d_n in (("c01", p_fwd, u_n, v_n), ("c10", p_rev, v_n, u_n)):
                    s2_done_by_node_slice[d_n].append((cnt, off, _emit_multihop_chain(
                        f"{collective_id}_s2_{tag}_p{pi}", pth, cnt, off,
                        final_monoid=monoid_kind, final_alg=alg_class, tier_base=s2_tier,
                        init_depends_on=tuple(s1_ready.get((s_n, off, cnt), intra_done_by_node[s_n])),
                    )))

            s3_tier = max((e.tier for e in edges), default=s2_tier) + 1
            bcast_ready: dict[int, list[str]] = {n: [] for n in node_ids}
            for pair_idx, (u, v) in enumerate(((s0a, s0b), (s1a, s1b))):
                for src_n, dst_n, tag in ((u, v, f"u{u}_to_v{v}"), (v, u, f"v{v}_to_u{u}")):
                    p_sd = fabric.max_flow_paths((src_n,), (dst_n,), max_hops=1)
                    for si, (cnt, off, dep_e) in enumerate(s2_done_by_node_slice[src_n]):
                        bcast_ready[src_n].append(dep_e)
                        for ri, (pth, rcnt, roff) in enumerate(_waterfill_rows_by_lat_bw(p_sd, cnt)):
                            bcast_ready[dst_n].append(_emit_multihop_chain(
                                f"{collective_id}_s3_p{pair_idx}_{tag}_s{si}_r{ri}", pth, rcnt, off + roff,
                                final_monoid="overwrite", final_alg=ALG_C0_COMM, tier_base=s3_tier,
                                init_depends_on=(dep_e,),
                            ))
            _emit_intra_bcast(bcast_ready, max((e.tier for e in edges), default=s3_tier) + 1)
            return tuple(edges)

    def _node_bw(nid: int) -> float:
        return sum(lk.effective_bw_gbs() for lk in fabric.links if not lk.is_intra_node and (lk.src_node == nid or lk.dst_node == nid))

    eff_root = root_node if (root_node is not None and root_node in by_node) else max(node_ids, key=_node_bw)
    paths_to_root = {
        nid: fabric.shortest_node_path(nid, eff_root, payload_bytes=num_rows * row_elems * 2)
        for nid in node_ids if nid != eff_root
    }
    node_ready_deps: dict[int, list[str]] = {nid: list(intra_done_by_node[nid]) for nid in node_ids}
    for step_idx, src_n in enumerate(sorted(paths_to_root, key=lambda n: -len(paths_to_root[n]))):
        node_ready_deps[eff_root].append(_emit_multihop_chain(
            f"{collective_id}_tree_n{src_n}_to_r{eff_root}", paths_to_root[src_n], num_rows, 0,
            final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
            init_depends_on=tuple(node_ready_deps[src_n]), overlap_us=compute_overlap_us if step_idx == 0 else 0.0,
        ))
    if broadcast_result:
        bcast_tier_base = max((e.tier for e in edges), default=1) + 1
        bcast_ready = {eff_root: list(node_ready_deps[eff_root])}
        for dst_n in sorted(paths_to_root, key=lambda n: len(paths_to_root[n])):
            rev_pth = fabric.shortest_node_path(eff_root, dst_n, payload_bytes=num_rows * row_elems * 2)
            bcast_ready[dst_n] = [_emit_multihop_chain(
                f"{collective_id}_bcast_r{eff_root}_to_n{dst_n}", rev_pth, num_rows, 0,
                final_monoid="overwrite", final_alg=ALG_C0_COMM, tier_base=bcast_tier_base,
                init_depends_on=tuple(bcast_ready[eff_root]),
            )]
        _emit_intra_bcast(bcast_ready, max((e.tier for e in edges), default=bcast_tier_base) + 1)
    return tuple(edges)


@dataclass(frozen=True)
class FabricTileTransferSchedule:
    """Verified multi-link, multi-tier, multi-VC schedule across an ``InterconnectFabric``."""

    fabric: InterconnectFabric
    vc_assignments: tuple[tuple[str, VirtualChannel], ...]
    chunk_counts: tuple[tuple[str, int], ...]
    ops: tuple[TileTransferOp, ...]
    per_link_busy_us: tuple[tuple[str, float], ...]
    est_makespan_us: float
    est_exposed_comm_us: float
    concurrent_collectives: int


def verify_fabric_tile_schedule(schedule: FabricTileTransferSchedule) -> None:
    """Statically prove VC uniqueness, linear tokens, ring slots, causal order, and C2 intervals."""
    vc_to_edge: dict[tuple[str, int], str] = {}
    for edge_id, vc in schedule.vc_assignments:
        key = (vc.link_id, vc.vc_id)
        if key in vc_to_edge and vc_to_edge[key] != edge_id:
            raise LinearTypestateError(f"Fabric VC collision on {key}: {vc_to_edge[key]!r} vs {edge_id!r}")
        vc_to_edge[key] = edge_id

    in_flight: dict[str, TileTransferToken] = {}
    consumed: set[str] = set()
    in_flight_per_vc: dict[tuple[str, int], set[int]] = {}
    c2_intervals: dict[str, list[tuple[int, int]]] = {}
    edge_remaining_chunks: dict[str, int] = dict(schedule.chunk_counts)
    completed_edges: set[str] = set()
    completed_chunks: set[tuple[str, int]] = set()

    for op in schedule.ops:
        tok = op.token
        vc_key = (tok.vc.link_id, tok.vc.vc_id)
        if op.kind == "tile_publish":
            for dep in op.edge.depends_on:
                if dep not in completed_edges:
                    raise LinearTypestateError(f"Causal hazard: publishing {op.edge.edge_id!r} before {dep!r} awaited")
            for sdep in op.edge.stream_depends_on:
                if (sdep, tok.chunk_id) not in completed_chunks:
                    raise LinearTypestateError(f"Cut-through stream hazard: {op.edge.edge_id!r} c={tok.chunk_id} before {sdep!r}")
            if tok.token_id in in_flight or tok.token_id in consumed:
                raise LinearTypestateError(f"Duplicate tile_publish token: {tok.token_id!r}")
            used = in_flight_per_vc.setdefault(vc_key, set())
            if tok.slot_id in used:
                raise LinearTypestateError(f"Ring slot hazard on {vc_key} slot {tok.slot_id}")
            used.add(tok.slot_id)
            in_flight[tok.token_id] = tok
        elif op.kind == "tile_await_fold":
            if tok.token_id not in in_flight:
                raise LinearTypestateError(f"Awaiting unproduced/already-consumed token: {tok.token_id!r}")
            del in_flight[tok.token_id]
            in_flight_per_vc[vc_key].discard(tok.slot_id)
            consumed.add(tok.token_id)
            completed_chunks.add((tok.edge_id, tok.chunk_id))
            if tok.alg_class == ALG_C2_INTERVAL:
                c2_intervals.setdefault(tok.edge_id, []).append((tok.row_lo, tok.row_hi))
            rem = edge_remaining_chunks.get(tok.edge_id, 1) - 1
            edge_remaining_chunks[tok.edge_id] = rem
            if rem <= 0:
                completed_edges.add(tok.edge_id)
        else:
            raise LinearTypestateError(f"Unknown TileTransferOp kind: {op.kind!r}")

    if in_flight:
        raise LinearTypestateError(f"Unawaited fabric transfer tokens: {sorted(in_flight.keys())}")
    for eid, ivs in c2_intervals.items():
        for i in range(1, len(ivs)):
            if ivs[i][0] != ivs[i - 1][1]:
                raise LinearTypestateError(f"Non-contiguous ALG_C2_INTERVAL merge on edge {eid!r}: {ivs[i - 1]} -> {ivs[i]}")


def pass_schedule_fabric_tile_transfers(
    edges: Sequence[TileTransferEdge],
    fabric: InterconnectFabric,
    *,
    ring_slots: int = 2,
    staging_vram_cap_bytes: int = 64 * 1024 * 1024,
    dma_caps: Optional[DmaDriverCaps] = None,
) -> FabricTileTransferSchedule:
    """Co-schedule concurrent multi-hop, multi-rail, multi-VC collectives on ``fabric``."""
    remote_edges = [e for e in edges if not e.is_local_fusable]
    if not remote_edges:
        return FabricTileTransferSchedule(fabric, (), (), (), (), 0.0, 0.0, 0)

    eff_caps_f = _resolve_fabric_dma_caps(fabric, dma_caps)
    edge_link: dict[str, InterconnectLink] = {}
    vc_next_per_link: dict[str, int] = {}
    vc_assignments: list[tuple[str, VirtualChannel]] = []
    chunk_counts: list[tuple[str, int]] = []
    edge_tokens: dict[str, tuple[TileTransferEdge, VirtualChannel, list[TileTransferToken]]] = {}
    edge_cost_us: dict[str, float] = {}
    by_eid = {e.edge_id: e for e in remote_edges}
    resolved_chunks: dict[str, int] = {}

    for edge in remote_edges:
        lk = (fabric.link_by_id(edge.link_id) if edge.link_id else fabric.fastest_link(edge.src, edge.dst)) or fabric.shortest_node_path(edge.src.node_id, edge.dst.node_id, edge.wire_bytes)[0]
        edge_link[edge.edge_id] = lk
        wire_us = edge.wire_bytes / max(1e-3, lk.effective_bw_gbs(edge.transfer_mechanism) * 1e3)
        comp_us = max(0.0, float(edge.compute_overlap_us))
        if edge.preferred_chunks > 0:
            nc = max(1, min(edge.num_rows, int(edge.preferred_chunks)))
            exposed_us = round(max(lk.latency_us, lk.latency_us + wire_us - comp_us), 3)
        else:
            alpha_post, max_nc, r_slots = float(eff_caps_f.doorbell_alpha_us), min(int(eff_caps_f.max_row_strips), max(1, edge.num_rows)), max(1, int(ring_slots))
            nc, best_exp, cand = 1, float("inf"), 1
            while cand <= max_nc:
                if math.ceil(edge.wire_bytes / cand) * r_slots > staging_vram_cap_bytes and cand < max_nc:
                    cand *= 2
                    continue
                if comp_us > 0.0 and cand > 1:
                    pipe_us = max(comp_us + wire_us / cand, comp_us / cand + wire_us) + lk.latency_us + cand * alpha_post
                    exp_c = max(lk.latency_us, pipe_us - comp_us)
                else:
                    exp_c = lk.latency_us + wire_us + (cand - 1) * alpha_post
                if exp_c < best_exp:
                    best_exp, nc = exp_c, cand
                cand *= 2
            exposed_us = round(best_exp, 3)
        resolved_chunks[edge.edge_id] = nc
        edge_cost_us[edge.edge_id] = exposed_us

    changed = True
    while changed:
        changed = False
        for edge in remote_edges:
            for sdep in edge.stream_depends_on:
                if sdep in resolved_chunks and resolved_chunks[edge.edge_id] != resolved_chunks[sdep]:
                    resolved_chunks[edge.edge_id] = resolved_chunks[sdep] = min(edge.num_rows, resolved_chunks[sdep])
                    changed = True

    for edge in remote_edges:
        lk = edge_link[edge.edge_id]
        vc_id = vc_next_per_link.get(lk.link_id, 0)
        if vc_id >= lk.num_virtual_channels:
            raise LinearTypestateError(f"Exceeded {lk.num_virtual_channels} VCs on link {lk.link_id!r} for edge {edge.edge_id!r}")
        vc_next_per_link[lk.link_id] = vc_id + 1
        vc = VirtualChannel(lk.link_id, vc_id, max(1, int(ring_slots)))
        vc_assignments.append((edge.edge_id, vc))
        n_chunks = max(1, resolved_chunks[edge.edge_id])
        span = max(1, math.ceil(edge.num_rows / n_chunks))
        toks: list[TileTransferToken] = []
        for c in range(n_chunks):
            lo, hi = c * span, (min(edge.num_rows, (c + 1) * span) if c + 1 < n_chunks else edge.num_rows)
            if lo < hi:
                c_bytes = max(64, int(math.ceil(edge.wire_bytes * ((hi - lo) / max(1, edge.num_rows)))))
                toks.append(TileTransferToken(
                    f"{edge.edge_id}_vc{vc_id}_c{c}", edge.edge_id, vc, c, c % vc.ring_slots,
                    edge.row_offset + lo, edge.row_offset + hi, c_bytes, int(edge.alg_class), edge.monoid_kind,
                ))
        chunk_counts.append((edge.edge_id, len(toks)))
        edge_tokens[edge.edge_id] = (edge, vc, toks)

    total_chunks_by_edge = {eid: len(toks) for eid, (_, _, toks) in edge_tokens.items()}
    next_pub_chunk: dict[str, int] = {e.edge_id: 0 for e in remote_edges}
    pending_by_edge: dict[str, list[tuple[TileTransferEdge, TileTransferToken]]] = {e.edge_id: [] for e in remote_edges}
    completed_chunks: set[tuple[str, int]] = set()
    completed_edges: set[str] = set()
    ops: list[TileTransferOp] = []
    link_clock_us: dict[str, float] = {}
    chunk_finish_us: dict[tuple[str, int], float] = {}
    edge_finish_us: dict[str, float] = {}
    eff_db_us = max(0.01, float(eff_caps_f.doorbell_alpha_us))

    _link_coflow_bytes: dict[tuple[str, str], float] = {}
    _has_sdep_child: set[str] = set()
    for _e in remote_edges:
        _cf = _e.hop_parent_id or _e.edge_id
        _lid = edge_link[_e.edge_id].link_id
        _link_coflow_bytes[(_cf, _lid)] = _link_coflow_bytes.get((_cf, _lid), 0.0) + float(_e.wire_bytes)
        _has_sdep_child.update(_e.stream_depends_on)
        _has_sdep_child.update(_e.depends_on)
    _coflow_bottleneck_us: dict[str, float] = {}
    for (_cf, _lid), _wb in _link_coflow_bytes.items():
        _lk = fabric.link_by_id(_lid)
        _bw = max(1e-3, (_lk.bandwidth_gbs if _lk is not None else 8.7) * 1e3)
        _coflow_bottleneck_us[_cf] = max(_coflow_bottleneck_us.get(_cf, 0.0), _wb / _bw)
    ordered_eids = sorted(
        by_eid.keys(),
        key=lambda eid: (by_eid[eid].tier, 0 if eid in _has_sdep_child else 1, _coflow_bottleneck_us.get(by_eid[eid].hop_parent_id or eid, edge_cost_us.get(eid, 0.0)), eid),
    )

    total_ops_target, done_chunks_total = sum(total_chunks_by_edge.values()), 0
    while done_chunks_total < total_ops_target:
        progressed = False
        for eid in ordered_eids:
            c = next_pub_chunk[eid]
            edge, vc, toks = edge_tokens[eid]
            if c >= len(toks) or not all(d in completed_edges for d in edge.depends_on) or not all((sd, c) in completed_chunks for sd in edge.stream_depends_on):
                continue
            if len(pending_by_edge[eid]) >= vc.ring_slots:
                old_e, old_t = pending_by_edge[eid].pop(0)
                ops.append(TileTransferOp("tile_await_fold", old_t, old_e))
                completed_chunks.add((eid, old_t.chunk_id))
                done_chunks_total += 1
                if all((eid, k) in completed_chunks for k in range(len(toks))):
                    completed_edges.add(eid)
            tok, lk = toks[c], edge_link[eid]
            dep_t = max((edge_finish_us.get(d, 0.0) for d in edge.depends_on), default=0.0)
            sdep_t = max((chunk_finish_us.get((sd, c), 0.0) for sd in edge.stream_depends_on), default=0.0)
            lat_add = lk.latency_us if c == 0 else eff_db_us
            start_t = max(dep_t, sdep_t, link_clock_us.get(lk.link_id, 0.0))
            wire_t = tok.wire_bytes / max(1e-3, lk.effective_bw_gbs(edge.transfer_mechanism) * 1e3)
            fin_t = start_t + lat_add + wire_t
            link_clock_us[lk.link_id] = start_t + wire_t + (0.0 if c == 0 else eff_db_us)
            chunk_finish_us[(eid, c)] = fin_t
            edge_finish_us[eid] = max(edge_finish_us.get(eid, 0.0), fin_t)
            ops.append(TileTransferOp("tile_publish", tok, edge))
            pending_by_edge[eid].append((edge, tok))
            next_pub_chunk[eid] = c + 1
            progressed = True

        if not progressed or any(pending_by_edge[eid] for eid in ordered_eids):
            drained = False
            for eid in ordered_eids:
                if pending_by_edge[eid]:
                    old_e, old_t = pending_by_edge[eid].pop(0)
                    ops.append(TileTransferOp("tile_await_fold", old_t, old_e))
                    completed_chunks.add((eid, old_t.chunk_id))
                    done_chunks_total += 1
                    if all((eid, k) in completed_chunks for k in range(total_chunks_by_edge[eid])):
                        completed_edges.add(eid)
                    drained = True
            if not progressed and not drained:
                raise LinearTypestateError(f"Cycle or deadlock in TileTransferEdge dependencies: {[e for e in ordered_eids if e not in completed_edges]}")

    raw_makespan = max(edge_finish_us.values(), default=0.0)
    max_overlap = max((e.compute_overlap_us for e in remote_edges), default=0.0)
    exposed_comm = max(min((edge_link[e.edge_id].latency_us for e in remote_edges), default=0.0), raw_makespan - max_overlap) if max_overlap > 0.0 else raw_makespan
    sched = FabricTileTransferSchedule(
        fabric=fabric, vc_assignments=tuple(vc_assignments), chunk_counts=tuple(chunk_counts),
        ops=tuple(ops), per_link_busy_us=tuple(sorted((k, round(v, 3)) for k, v in link_clock_us.items())),
        est_makespan_us=round(raw_makespan, 3), est_exposed_comm_us=round(exposed_comm, 3),
        concurrent_collectives=len({e.hop_parent_id or e.edge_id for e in remote_edges}),
    )
    verify_fabric_tile_schedule(sched)
    verify_linear_collective_tokens([
        CollectiveOp(
            "publish_tile" if fop.kind == "tile_publish" else "await_collective",
            CollectiveStageToken(
                fop.token.token_id, fop.edge.hop_parent_id or fop.edge.edge_id, fop.token.chunk_id,
                fop.token.slot_id, fop.edge.wire_codec, ALG_C0_COMM, RED_SUM_F32,
                fop.token.wire_bytes, fop.token.row_lo, fop.token.row_hi,
            ),
        )
        for fop in sched.ops
    ])
    return sched


class FlowClass(int):
    """Scheduling class distinguishing critical dependent flows, coflow barriers, and background prefetches."""

    CRITICAL_DEPENDENT = 0
    COFLOW_BARRIER = 1
    BACKGROUND_PREFETCH = 2


@dataclass(frozen=True)
class CoflowNodeSpec:
    """One network-facing op (TP AllReduce, EP dispatch/combine, CP softmax, or RingWeight prefetch) in the joint DAG."""

    op_idx: int
    wave: int
    kind: str               # "allreduce" | "ep" | "cp_softmax" | "ring_weight"
    rows: int
    cols: int
    wire_bytes: int
    wire_ratio: float       # wire bytes per BF16 logical element (e.g. 2.0 gather, 0.8125 had6, 0.5625 nvfp4)
    peer_mask: int          # 0 = all peers, non-zero = bitmask
    compute_us_before: float
    compute_us_after: float
    dep_pred_ops: tuple[int, ...] = ()
    is_prefetch: bool = False
    can_stream_rows: bool = False
    is_packed_wire: bool = False


@dataclass(frozen=True)
class CoflowGroup:
    """Compiled scheduling + QoS + chunking decision for one coflow or dependent flow."""

    coflow_id: int
    flow_class: int
    op_indices: tuple[int, ...]
    peer_mask: int
    wire_bytes: int
    earliest_start_us: float
    latest_finish_us: float
    slack_us: float
    bottleneck_load_us: float
    priority: int           # 0 = critical dependent, 1 = coflow barrier, 2 = background prefetch
    pacing_bulk8_cap: int   # 0 = full line rate, >0 = max bulk8 bursts before yielding to higher prio
    recommended_chunks: int


@dataclass(frozen=True)
class CoflowSchedulePlan:
    """Global coflow vs. dependent-flow placement, slack, QoS, and chunking plan for an entire IR graph."""

    fabric_id: str
    rank_permutation: tuple[int, ...]
    effective_cut_bw_gbs: float
    coflows: tuple[CoflowGroup, ...]
    op_to_coflow: tuple[tuple[int, int], ...]
    coalesced_groups: tuple[tuple[int, ...], ...]
    est_total_cct_us: float
    est_exposed_comm_us: float
    cut_efficiency: float = 0.88
    acyclic_direct_schedule: AcyclicDirectSchedule | None = None

    @property
    def phase_peer_masks(self) -> tuple[dict[int, int], ...]:
        """Export per-phase rank -> peer_mask maps for multi-phase 1-hop DIRECT_RING crossings."""
        if self.acyclic_direct_schedule is None:
            return ()
        return tuple(dict(p.peer_masks) for p in self.acyclic_direct_schedule.phases)


def solve_fabric_acyclic_direct_phases(
    fabric: InterconnectFabric,
    participants: Sequence[Placement] | Sequence[int],
    *,
    msg_bytes: int = 8 * 1024 * 1024,
    dma_caps: Any = None,
    compute_us: float | None = None,
) -> AcyclicDirectSchedule:
    """Solve exact k-phase 1-hop acyclic ``DIRECT_RING`` decomposition over ``fabric``."""
    raw = tuple(participants)
    if len(raw) <= 1:
        return solve_acyclic_direct_phases(TopologyGraph((), []), (), msg_bytes=msg_bytes, dma_caps=dma_caps, compute_us=compute_us)
    if isinstance(raw[0], Placement):
        places = tuple(raw)  # type: ignore[arg-type]
        node_ids = tuple(int(p.node_id) for p in places)
        if len(set(node_ids)) == 1:
            nid, dev_ids = node_ids[0], tuple(int(p.device_id) for p in places)
            grouped: dict[tuple[int, int], list[InterconnectLink]] = {}
            for lk in fabric.links:
                if lk.is_intra_node and int(lk.src_node) == nid and int(lk.dst_node) == nid:
                    grouped.setdefault((int(lk.src_device), int(lk.dst_device)), []).append(lk)
            dlinks = [
                DirectedLink(s, d, len(lks), sum(lk.effective_bw_gbs() for lk in lks), min(float(lk.latency_us) for lk in lks))
                for (s, d), lks in grouped.items()
            ]
            return solve_acyclic_direct_phases(TopologyGraph(dev_ids, dlinks), dev_ids, msg_bytes=msg_bytes, dma_caps=dma_caps, compute_us=compute_us)
        target_nodes = node_ids if len(set(node_ids)) == len(places) else tuple(dict.fromkeys(node_ids))
    else:
        target_nodes = tuple(int(r) for r in raw)
    return solve_acyclic_direct_phases(fabric.to_topology_graph(target_nodes), target_nodes, msg_bytes=msg_bytes, dma_caps=dma_caps, compute_us=compute_us)


def solve_fabric_cut_efficiency(
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    rank_perm: tuple[int, ...] | None = None,
) -> float:
    """Derive bidirectional cut efficiency directly from link asymmetry and relay reliance."""
    n = len(participants)
    if n <= 1:
        return 1.0
    p_nodes = [int(p.node_id) for p in participants]
    direct_bw: dict[tuple[int, int], float] = {}
    for lk in fabric.links:
        k = (int(lk.src_node), int(lk.dst_node))
        direct_bw[k] = direct_bw.get(k, 0.0) + float(lk.effective_bw_gbs("rdma"))
    if n == 2:
        return 0.90 if direct_bw.get((p_nodes[0], p_nodes[1]), 0.0) > 0.0 else 0.72
    perm = rank_perm if (rank_perm is not None and len(rank_perm) == n) else tuple(range(n))
    half = n // 2
    left, right = [p_nodes[i] for i in perm[:half]], [p_nodes[i] for i in perm[half:]]
    pair_bws = [direct_bw.get((u, v), 0.0) for u in left for v in right]
    max_pb, min_pb = max(pair_bws, default=0.0), min(pair_bws, default=0.0)
    return 0.72 if max_pb <= 0.0 else round(0.72 + 0.16 * (min_pb / max_pb), 4)


def solve_fabric_rank_permutation(
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
) -> tuple[tuple[int, ...], float]:
    """Coflow-aware rank placement + effective min-cut bandwidth on an asymmetric ``InterconnectFabric``."""
    n = len(participants)
    if n <= 1:
        return tuple(range(n)), 0.0
    p_nodes = [int(p.node_id) for p in participants]
    direct_bw: dict[tuple[int, int], float] = {}
    all_nodes: set[int] = set()
    for lk in fabric.links:
        s, d = int(lk.src_node), int(lk.dst_node)
        all_nodes.update((s, d))
        direct_bw[(s, d)] = direct_bw.get((s, d), 0.0) + float(lk.effective_bw_gbs("rdma"))
    relays = sorted(nd for nd in all_nodes if nd not in set(p_nodes))

    if n == 2:
        a, b = p_nodes[0], p_nodes[1]
        bw = direct_bw.get((a, b), 0.0) or sum(min(direct_bw.get((a, rn), 0.0), direct_bw.get((rn, b), 0.0)) for rn in relays)
        return (0, 1), max(1.0, bw)

    if n == 4:
        def _dir(i: int, j: int) -> float:
            return direct_bw.get((p_nodes[i], p_nodes[j]), 0.0)
        best_m = max(
            (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))),
            key=lambda m: (_dir(*m[0]) + _dir(*m[1]), min(_dir(*m[0]), _dir(*m[1]))),
        )
        (a0, b0), (a1, b1) = best_m
        left_nodes, right_nodes = {p_nodes[a0], p_nodes[b0]}, {p_nodes[a1], p_nodes[b1]}
        cut_bw = sum(direct_bw.get((u, v), 0.0) for u in left_nodes for v in right_nodes)
        cut_bw += sum(
            min(sum(direct_bw.get((u, rn), 0.0) for u in left_nodes), sum(direct_bw.get((rn, v), 0.0) for v in right_nodes))
            for rn in relays
        )
        return (a0, b0, a1, b1), max(1.0, cut_bw)

    total_bw = sum(direct_bw.get((p_nodes[i], p_nodes[j]), 0.0) for i in range(n) for j in range(n) if i != j)
    return tuple(range(n)), max(1.0, total_bw / max(2, n))


@dataclass(frozen=True)
class CollectiveStagePlan:
    stage_idx: int
    role: str                    # "flat" | "reduce_scatter" | "cut_exchange" | "all_gather"
    peer_mask: int               # full untruncated Python int bitmask over ranks [0..W-1]
    row_offset: int              # row slice offset within M (owned/output slice)
    row_count: int               # row slice height within M
    skip_own_add: int            # 0 for sum/RS/cut/bye, 2 for AG copy-only overwrite
    strip_count: int             # GPU DIRECT_RING streaming strips (1..max_row_strips)
    transport_mode: int          # TRANSPORT_DIRECT_RING (2) or TRANSPORT_DB_GATHER (1)
    multipath: int               # 0 or 1
    route_edges: tuple[dict[str, int], ...]
    est_us: float
    tx_row_offset: int = 0
    src_stage_idx: int = -1
    own_stage_idx: int = -1
    dst_is_final: bool = True
    ring_slots_used: int = 0


@dataclass(frozen=True)
class CollectiveExecutionPlan:
    stages: tuple[CollectiveStagePlan, ...]
    est_us: float
    bottleneck_node_id: int
    strip_count: int


def _round_robin_partner(group_size: int, round_idx: int, pos: int) -> Optional[int]:
    """Symmetric 1-factorization matching partner for any group_size >= 2 (even or odd).

    - Even g: g - 1 rounds, every position has a distinct partner (zero byes).
    - Odd  g: g rounds, position == round_idx has bye (None), all other pairs match symmetrically.
    """
    g = int(group_size)
    t = int(round_idx)
    p = int(pos)
    if g <= 1:
        return None
    if (g & 1) == 1:
        if p == t:
            return None
        return (2 * t - p) % g
    m = g - 1
    if p == m:
        return t
    if p == t:
        return m
    return (2 * t - p) % m


def _enumerate_divisor_chains(world_size: int, max_depth: int = 3) -> list[tuple[int, ...]]:
    """Enumerate all canonical balanced factorization divisor chains for any W >= 2."""
    chains: list[tuple[int, ...]] = [()]
    if world_size < 4 or max_depth <= 1:
        return chains

    def _rec(rem: int, prefix: tuple[int, ...], depth_left: int) -> None:
        if rem < 4 or depth_left <= 0:
            return
        for g in range(2, rem // 2 + 1):
            if (rem % g) != 0:
                continue
            k = rem // g
            if k < 2:
                continue
            nxt = prefix + (g,)
            chains.append(nxt)
            if depth_left > 1 and k >= 4:
                _rec(k, nxt, depth_left - 1)

    _rec(int(world_size), (), max(1, int(max_depth) - 1))
    return chains


def _partition_ranks_balanced(
    rank_subset: tuple[int, ...],
    group_size: int,
    p_endpoints: Sequence[Any],
    dir_bw: Mapping[tuple[Any, Any], float],
    flow_bw_fn: Any,
) -> tuple[tuple[int, ...], ...]:
    """Deterministically partition ``rank_subset`` (size k * g) into k balanced groups of size g."""
    m, g = len(rank_subset), int(group_size)
    k = m // g
    items = tuple(sorted(int(r) for r in rank_subset))

    def _pair_dir(ra: int, rb: int) -> float:
        na, nb = p_endpoints[ra], p_endpoints[rb]
        return 0.5 * (dir_bw.get((na, nb), 0.0) + dir_bw.get((nb, na), 0.0))

    def _pair_flow(ra: int, rb: int) -> float:
        return 0.0 if ra == rb else float(flow_bw_fn(p_endpoints[ra], p_endpoints[rb]))

    def _partition_score(groups: Sequence[Sequence[int]]) -> tuple[float, float, float]:
        tot_dir, min_grp_dir, tot_flow = 0.0, float("inf"), 0.0
        for grp in groups:
            g_dir = 0.0
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    g_dir += _pair_dir(grp[i], grp[j])
                    tot_flow += _pair_flow(grp[i], grp[j])
            tot_dir += g_dir
            min_grp_dir = min(min_grp_dir, g_dir)
        return (round(tot_dir, 6), round(min_grp_dir, 6), round(tot_flow, 6))

    n_exact = math.factorial(m) // max(1, (math.factorial(g) ** k) * math.factorial(k))
    best_groups: Optional[list[list[int]]] = None
    best_sc: tuple[float, float, float] = (-1.0, -1.0, -1.0)

    if n_exact <= 400:
        from itertools import combinations as _comb

        def _enum(rem: tuple[int, ...], acc: list[list[int]]) -> None:
            nonlocal best_groups, best_sc
            if not rem:
                sc = _partition_score(acc)
                if sc > best_sc:
                    best_sc, best_groups = sc, [list(gr) for gr in acc]
                return
            first, rest = rem[0], rem[1:]
            for chosen in _comb(rest, g - 1):
                chosen_set = set(chosen)
                acc.append([first, *chosen])
                _enum(tuple(x for x in rest if x not in chosen_set), acc)
                acc.pop()

        _enum(items, [])
    else:
        deg = {r: sum(_pair_dir(r, q) for q in items if q != r) for r in items}
        for seed_mode in (0, 1):
            remaining, groups_cur = list(items), []
            for _ in range(k):
                seed = min(remaining, key=lambda r: (deg[r], r)) if seed_mode == 0 else max(remaining, key=lambda r: (deg[r], -r))
                grp = [seed]
                remaining.remove(seed)
                while len(grp) < g:
                    nxt = max(
                        remaining,
                        key=lambda r: (sum(_pair_dir(r, u) for u in grp), sum(_pair_flow(r, u) for u in grp), -deg[r] if seed_mode == 0 else deg[r], -r),
                    )
                    grp.append(nxt)
                    remaining.remove(nxt)
                groups_cur.append(sorted(grp))
            for _ in range(64):
                best_swap: Optional[tuple[int, int, int, int]] = None
                best_swap_sc = _partition_score(groups_cur)
                for ga in range(k):
                    for gb in range(ga + 1, k):
                        for ia in range(g):
                            for ib in range(g):
                                groups_cur[ga][ia], groups_cur[gb][ib] = groups_cur[gb][ib], groups_cur[ga][ia]
                                sc = _partition_score(groups_cur)
                                groups_cur[ga][ia], groups_cur[gb][ib] = groups_cur[gb][ib], groups_cur[ga][ia]
                                if sc > best_swap_sc:
                                    best_swap_sc, best_swap = sc, (ga, ia, gb, ib)
                if best_swap is None:
                    break
                ga, ia, gb, ib = best_swap
                groups_cur[ga][ia], groups_cur[gb][ib] = groups_cur[gb][ib], groups_cur[ga][ia]
            groups_cur = sorted((sorted(gr) for gr in groups_cur), key=lambda gr: gr[0])
            sc = _partition_score(groups_cur)
            if sc > best_sc:
                best_sc, best_groups = sc, groups_cur

    assert best_groups is not None
    ordered_groups: list[tuple[int, ...]] = [tuple(sorted(best_groups[0]))]
    cohorts_so_far: list[list[int]] = [[r] for r in ordered_groups[0]]
    for c_idx in range(1, k):
        cand_grp = tuple(sorted(best_groups[c_idx]))
        if g <= 6:
            from itertools import permutations as _perm
            chosen_p = max(
                _perm(cand_grp),
                key=lambda perm: (
                    round(min(min(_pair_flow(perm[pos], u) for u in cohorts_so_far[pos]) for pos in range(g)), 6),
                    round(sum(min(_pair_flow(perm[pos], u) for u in cohorts_so_far[pos]) for pos in range(g)), 6),
                ),
            )
        else:
            rem_nodes, assigned = list(cand_grp), [-1] * g
            for pos in range(g):
                best_r = max(rem_nodes, key=lambda r: (min(_pair_flow(r, u) for u in cohorts_so_far[pos]), sum(_pair_flow(r, u) for u in cohorts_so_far[pos]), -r))
                assigned[pos] = best_r
                rem_nodes.remove(best_r)
            chosen_p = tuple(assigned)
        ordered_groups.append(chosen_p)
        for pos in range(g):
            cohorts_so_far[pos].append(chosen_p[pos])
    return tuple(ordered_groups)


def solve_collective_execution_plan(
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    wire_ratio: float,
    is_packed_wire: bool,
    grid_row: int,
    producer_compute_us: float,
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    rank: int = 0,
    node_arches: Optional[Mapping[int, NodeArch]] = None,
    dma_caps: Optional[DmaDriverCaps] = None,
    remaining_ring_slots: int = 1024,
    allow_factorize: bool = True,
    allow_strips: bool = True,
    pages_per_frame_override: Optional[int] = None,
    producer_k: int = 0,
    producer_bpe: float = 8.5,
) -> CollectiveExecutionPlan:
    """Backend-agnostic AOT collective & streaming-tile polytope solver for any world size W >= 2."""
    ws = len(participants)
    p_nodes = [int(p.node_id) for p in participants]
    my_rank = max(0, min(int(rank), max(0, ws - 1)))
    if ws <= 1 or rows <= 0 or cols <= 0:
        return CollectiveExecutionPlan(stages=(), est_us=0.0, bottleneck_node_id=p_nodes[0] if p_nodes else 0, strip_count=1)

    eff_caps = _resolve_fabric_dma_caps(fabric, dma_caps)
    page_bytes = max(1, int(eff_caps.page_bytes))
    bulk_stride = max(1, int(eff_caps.bulk_stride_pages))
    gen_slots = max(1, int(eff_caps.gen_slots))
    max_strips_cap = max(1, int(eff_caps.max_row_strips))
    eff_rem_slots = max(0, int(remaining_ring_slots))

    eff_arches: dict[int, NodeArch] = dict(getattr(fabric, "node_arches", None) or {})
    if node_arches:
        for k_nid, v_arch in node_arches.items():
            eff_arches[int(k_nid)] = v_arch

    bn_node_id, bn_comp_est, part_arches = p_nodes[0], -1.0, []
    for nid in p_nodes:
        arch = eff_arches.get(nid)
        if arch is not None:
            part_arches.append(arch)
            tp_n = solve_tile_plan(arch, max(1, int(rows)), max(1, int(cols)), max(1, int(producer_k or cols)), bpe=float(producer_bpe))
            if tp_n.est_us > bn_comp_est:
                bn_comp_est, bn_node_id = float(tp_n.est_us), nid
    eff_comp_us = max(0.0, float(producer_compute_us))
    if eff_comp_us <= 0.0 and producer_k > 0 and bn_comp_est > 0.0:
        eff_comp_us = bn_comp_est
    min_fwht_q = max((max(1, int(a.fwht_quantum)) for a in part_arches), default=64)

    use_dev = len(set(p_nodes)) < ws
    p_endpoints: list[Any] = [(int(p.node_id), int(p.device_id)) for p in participants] if use_dev else list(p_nodes)
    dir_bw: dict[tuple[Any, Any], float] = {}
    for lk in fabric.links:
        if not use_dev and lk.is_intra_node:
            continue
        k2 = ((int(lk.src_node), int(lk.src_device)), (int(lk.dst_node), int(lk.dst_device))) if use_dev else (int(lk.src_node), int(lk.dst_node))
        dir_bw[k2] = dir_bw.get(k2, 0.0) + float(lk.effective_bw_gbs())

    flow_cache: dict[tuple[Any, Any], float] = {}
    cut_cache: dict[tuple[tuple[Any, ...], tuple[Any, ...]], float] = {}

    def _flow_bw(nu: Any, nv: Any) -> float:
        if nu == nv:
            return 0.0
        key = (nu, nv)
        if key not in flow_cache:
            flow_cache[key] = sum(bw for _, bw in fabric.max_flow_paths([nu], [nv], max_hops=4, include_intra_node=use_dev))
        return flow_cache[key]

    def _cut_flow(src_eps: Sequence[Any], dst_eps: Sequence[Any]) -> float:
        ka, kb = tuple(sorted(set(src_eps))), tuple(sorted(set(dst_eps)))
        if not ka or not kb or (set(ka) & set(kb)):
            return 0.0
        key = (ka, kb)
        if key not in cut_cache:
            cut_cache[key] = sum(bw for _, bw in fabric.max_flow_paths(ka, kb, max_hops=4, include_intra_node=use_dev))
        return cut_cache[key]

    topo = fabric.to_topology_graph(include_intra_node=True) if use_dev else fabric.to_topology_graph(p_nodes)
    fallback_arch = part_arches[0] if part_arches else RTX_5090_NODE
    cg_nodes = tuple((ep, eff_arches.get(ep[0] if use_dev else ep, fallback_arch)) for ep in topo.nodes)
    cluster = ClusterGraph(cg_nodes, topo) if len(topo.nodes) >= 2 else None

    all_ranks_set = frozenset(range(ws))
    fabric_cuts_list: list[tuple[frozenset[int], frozenset[int]]] = []
    seen_cuts: set[frozenset[frozenset[int]]] = set()
    if ws >= 4:
        for g_cut in range(2, ws // 2 + 1):
            if (ws % g_cut) != 0:
                continue
            for grp_c in _partition_ranks_balanced(tuple(range(ws)), g_cut, p_endpoints, dir_bw, _flow_bw):
                sa = frozenset(grp_c)
                sb = all_ranks_set - sa
                ck = frozenset((sa, sb))
                if sa and sb and ck not in seen_cuts:
                    seen_cuts.add(ck)
                    fabric_cuts_list.append((sa, sb))
    fabric_cuts = tuple(fabric_cuts_list)

    link_summary_cache: dict[tuple[int, tuple[int, ...]], CrossingLinkSummary] = {}

    def _get_link_summary(src_r: int, peer_rs: tuple[int, ...]) -> Optional[CrossingLinkSummary]:
        if cluster is None or not peer_rs:
            return None
        key = (src_r, peer_rs)
        if key not in link_summary_cache:
            src_ep = p_endpoints[src_r]
            peer_eps = tuple(p_endpoints[pr] for pr in peer_rs if p_endpoints[pr] != src_ep)
            if not peer_eps:
                return None
            link_summary_cache[key] = extract_link_summary_from_cluster(cluster, src_ep, peer_eps)
        return link_summary_cache[key]

    def _stage_route_edges(src_r: int, peer_rs: tuple[int, ...], ppf: int, multipath: int) -> tuple[dict[str, int], ...]:
        if multipath == 0 or not peer_rs or ppf <= 0:
            return ()
        src_ep, part_set = p_endpoints[src_r], set(p_nodes)
        edges_out: list[dict[str, int]] = []
        any_relay = False
        for pr in peer_rs:
            paths = fabric.max_flow_paths([src_ep], [p_endpoints[pr]], max_hops=3, include_intra_node=use_dev)
            tot_bw = sum(bw for _, bw in paths)
            if not paths or tot_bw <= 0.0:
                return ()
            if any(len(pth) > 1 or any(lk.dst_node not in part_set for lk in pth[:-1]) for pth, _ in paths):
                any_relay = True
            alloc_p = 0
            for pi, (pth, bw) in enumerate(paths):
                cnt = (ppf - alloc_p) if pi + 1 == len(paths) else max(0, min(ppf - alloc_p, int(round(ppf * (bw / tot_bw)))))
                if cnt > 0:
                    edges_out.append({
                        "dst_rank": int(pr), "relay_node": int(pth[0].dst_node) if len(pth) > 1 else 0,
                        "page_start": int(alloc_p), "page_count": int(cnt),
                    })
                    alloc_p += cnt
        return tuple(edges_out) if any_relay else ()

    def _solve_stage_transport(
        peer_masks_all: Sequence[int], stage_rows: int, stage_grid_row: int,
        stage_comp_us: float, stage_allow_strips: bool, avail_ring_slots: int,
        explicit_ppf: Optional[int] = None,
    ) -> tuple[int, int, int, float, int]:
        frame_bytes = max(1.0, float(stage_rows) * float(cols) * float(wire_ratio))
        ppf = max(1, int(explicit_ppf)) if explicit_ppf is not None else max(1, int(math.ceil(frame_bytes / float(page_bytes))))

        has_bye, max_hop, min_hop, max_n_peers, max_n_relayed, min_direct_ports = False, 0, 0, 0, 0, 1024
        min_mh_bw = min_mp_bw = min_db_bw = float("inf")
        max_extra_mp = 0
        cohort_groups: set[tuple[int, ...]] = set()
        for u in range(ws):
            pm = int(peer_masks_all[u])
            peers_u = tuple(r for r in range(ws) if r != u and (pm == 0 or ((pm >> r) & 1) != 0))
            if not peers_u:
                has_bye = True
                continue
            cohort_groups.add(tuple(sorted((u, *peers_u))))
            ls = _get_link_summary(u, peers_u)
            if ls is None:
                continue
            max_hop, min_hop = max(max_hop, int(ls.max_hop)), max(min_hop, int(ls.min_hop))
            max_n_peers, max_n_relayed = max(max_n_peers, int(ls.n_peers)), max(max_n_relayed, int(ls.n_relayed_peers))
            min_direct_ports = min(min_direct_ports, max(1, int(ls.n_direct_ports)))
            min_mh_bw = min(min_mh_bw, max(1e-6, float(ls.min_hop_bw_gbs)))
            min_mp_bw = min(min_mp_bw, max(1e-6, float(ls.mp_bw_gbs)))
            max_extra_mp = max(max_extra_mp, int(ls.extra_mp_hops))
            min_db_bw = min(min_db_bw, max(1e-6, float(ls.db_gather_bw_gbs)))

        if max_n_peers == 0:
            return (TRANSPORT_DB_GATHER, 1, 0, round(stage_comp_us, 4), 0)
        if not math.isfinite(min_mh_bw):
            min_mh_bw = min((float(lk.effective_bw_gbs()) for lk in fabric.links), default=1.0)
        if not math.isfinite(min_mp_bw):
            min_mp_bw = min_mh_bw
        if not math.isfinite(min_db_bw):
            min_db_bw = min_mp_bw
        min_direct_ports = max(1, min_direct_ports if min_direct_ports < 1024 else 1)

        cut_wire_us_mp = 0.0
        for grp in cohort_groups:
            k_g = len(grp)
            if k_g == 2:
                cut_wire_us_mp = max(cut_wire_us_mp, frame_bytes / (max(1e-6, _flow_bw(p_endpoints[grp[0]], p_endpoints[grp[1]])) * 1e3))
            elif k_g >= 3:
                half_a = k_g // 2
                bi = _partition_ranks_balanced(grp, half_a, p_endpoints, dir_bw, _flow_bw) if (k_g >= 4 and (k_g % 2) == 0) else (grp[:half_a], grp[half_a:])
                set_a, set_b = [p_endpoints[r] for r in bi[0]], [p_endpoints[r] for r in bi[1]]
                cut_wire_us_mp = max(cut_wire_us_mp, (float(max(len(set_a), len(set_b))) * frame_bytes) / (max(1e-6, _cut_flow(set_a, set_b)) * 1e3))

        for cut_a, cut_b in fabric_cuts:
            load_ab = load_ba = 0
            for grp in cohort_groups:
                gset = set(grp)
                na, nb = len(gset & cut_a), len(gset & cut_b)
                if na > 0 and nb > 0:
                    load_ab += na
                    load_ba += nb
            if load_ab > 0 or load_ba > 0:
                eps_a, eps_b = [p_endpoints[r] for r in cut_a], [p_endpoints[r] for r in cut_b]
                cut_wire_us_mp = max(
                    cut_wire_us_mp,
                    (float(load_ab) * frame_bytes) / (max(1e-6, _cut_flow(eps_a, eps_b)) * 1e3),
                    (float(load_ba) * frame_bytes) / (max(1e-6, _cut_flow(eps_b, eps_a)) * 1e3),
                )

        mp_db, _ = solve_multipath_flow(eff_caps, ppf, min_hop, min_mh_bw, min_mp_bw, max_extra_mp)
        db_wire_us = max(frame_bytes / (max(1e-6, min_mp_bw if mp_db else min_db_bw) * 1e3), cut_wire_us_mp)
        db_hops = max_hop + (max_extra_mp if mp_db else 0)
        best_mode, best_s, best_mp, best_slots = TRANSPORT_DB_GATHER, 1, int(mp_db), 0
        best_us = stage_comp_us + db_wire_us + float(db_hops) * float(eff_caps.hop_alpha_us) + float(eff_caps.db_gather_alpha_us)

        if has_bye or is_packed_wire or avail_ring_slots < gen_slots:
            return (best_mode, best_s, best_mp, round(best_us, 4), best_slots)

        cand_strips = [1]
        if stage_allow_strips and stage_grid_row >= 2:
            for s in range(2, min(max_strips_cap, int(stage_grid_row), ppf) + 1):
                if (stage_grid_row % s) == 0 and (ppf % s) == 0 and ((ppf // s) % bulk_stride) == 0 and gen_slots * s <= avail_ring_slots:
                    cand_strips.append(s)

        for s in cand_strips:
            strip_pages = max(1, ppf // s)
            wrs_per_strip = max_n_peers * ((strip_pages + bulk_stride - 1) // bulk_stride)
            if max_hop > 1:
                credit_win = int(eff_caps.lane_wr_depth) // max(1, gen_slots * max(1, max_n_relayed))
                if wrs_per_strip > credit_win or (max_n_peers * ((ppf + bulk_stride - 1) // bulk_stride)) > credit_win:
                    continue
            elif (wrs_per_strip + min_direct_ports - 1) // min_direct_ports > int(eff_caps.lane_wr_depth):
                continue

            mp_s, _ = solve_multipath_flow(eff_caps, strip_pages, min_hop, min_mh_bw, min_mp_bw, max_extra_mp)
            bw_eff = max(1e-6, min_mp_bw if mp_s else min_mh_bw)
            wire_us = max(frame_bytes / (bw_eff * 1e3), cut_wire_us_mp if mp_s else cut_wire_us_mp * (min_mp_bw / max(1e-6, min_mh_bw)))
            hops_eff = max_hop + (max_extra_mp if mp_s else 0)
            base_body = max(stage_comp_us + wire_us / float(s), stage_comp_us / float(s) + wire_us) if (stage_comp_us > 0.0 and s > 1) else (stage_comp_us + wire_us)
            t_s = base_body + float(hops_eff) * float(eff_caps.hop_alpha_us) + float(s) * float(eff_caps.doorbell_alpha_us) + 0.05 * float(s - 1)
            if t_s < best_us - 1e-9:
                best_us, best_mode, best_s, best_mp, best_slots = t_s, TRANSPORT_DIRECT_RING, int(s), int(mp_s), gen_slots * int(s)

        return (best_mode, best_s, best_mp, round(best_us, 4), best_slots)

    cand_chains = _enumerate_divisor_chains(ws, max_depth=3) if (allow_factorize and not is_packed_wire) else [()]
    best_plan: Optional[CollectiveExecutionPlan] = None
    all_ranks, full_mask = tuple(range(ws)), (1 << ws) - 1

    for chain in cand_chains:
        prod_g = math.prod(chain) if chain else 1
        if prod_g > 1:
            if (rows % prod_g) != 0:
                continue
            leaf_rows = rows // prod_g
            if leaf_rows < 1 or ((leaf_rows * cols * max(1, int(elem_bytes))) % page_bytes) != 0 or ((leaf_rows * cols) % min_fwht_q) != 0:
                continue

        if not chain:
            t_mode, s_cnt, mp_f, est_us, slots_u = _solve_stage_transport(
                [full_mask] * ws, rows, max(1, int(grid_row)), eff_comp_us, bool(allow_strips), eff_rem_slots, pages_per_frame_override,
            )
            my_peers = tuple(r for r in range(ws) if r != my_rank)
            ppf_flat = max(1, int(pages_per_frame_override)) if pages_per_frame_override is not None else max(1, int(math.ceil(rows * cols * float(wire_ratio) / float(page_bytes))))
            cand_plan = CollectiveExecutionPlan(
                stages=(CollectiveStagePlan(
                    0, "flat", full_mask, 0, int(rows), 0, int(s_cnt), int(t_mode), int(mp_f),
                    _stage_route_edges(my_rank, my_peers, ppf_flat, mp_f), float(est_us), 0, -1, -1, True, int(slots_u),
                ),),
                est_us=round(float(est_us), 4), bottleneck_node_id=int(bn_node_id), strip_count=int(s_cnt),
            )
            if best_plan is None or cand_plan.est_us < best_plan.est_us - 1e-9:
                best_plan = cand_plan
            continue

        cur_cohorts: list[tuple[int, ...]] = [all_ranks]
        level_groups: list[list[tuple[int, ...]]] = []
        valid_tree = True
        for g_l in chain:
            lvl_grps: list[tuple[int, ...]] = []
            nxt_cohorts: list[tuple[int, ...]] = []
            for coh in cur_cohorts:
                grps = _partition_ranks_balanced(coh, g_l, p_endpoints, dir_bw, _flow_bw)
                if any(all(_flow_bw(p_endpoints[grp[i]], p_endpoints[grp[j]]) <= 0.0 for i in range(len(grp)) for j in range(i + 1, len(grp))) for grp in grps):
                    valid_tree = False
                    break
                lvl_grps.extend(grps)
                for pos in range(g_l):
                    nxt_cohorts.append(tuple(grps[c][pos] for c in range(len(grps))))
            if not valid_tree:
                break
            level_groups.append(lvl_grps)
            cur_cohorts = nxt_cohorts
        if not valid_tree:
            continue

        rank_group_at_level = [{r_id: (grp, pos) for grp in lvl_grps for pos, r_id in enumerate(grp)} for lvl_grps in level_groups]
        rank_row_base_at_level: list[dict[int, int]] = [{r: 0 for r in range(ws)}]
        level_slice_rows: list[int] = [int(rows)]
        for l_idx, g_l in enumerate(chain):
            prev_base, sub_h = rank_row_base_at_level[-1], level_slice_rows[-1] // g_l
            rank_row_base_at_level.append({r: prev_base[r] + rank_group_at_level[l_idx][r][1] * sub_h for r in range(ws)})
            level_slice_rows.append(sub_h)

        def _round_masks(l_idx: int, g_l: int, r_idx: int) -> list[int]:
            out_m = [0] * ws
            for u in range(ws):
                grp_u, pos_u = rank_group_at_level[l_idx][u]
                pp = _round_robin_partner(g_l, r_idx, pos_u)
                out_m[u] = (1 << u) if pp is None else ((1 << u) | (1 << grp_u[pp]))
            return out_m

        stages_list: list[CollectiveStagePlan] = []
        rem_slots_chain, total_comm_us, stage_idx_seq, prev_level_out_stage = eff_rem_slots, 0.0, 0, -1

        for l_idx, g_l in enumerate(chain):
            n_rounds, sub_h = (g_l - 1) if ((g_l & 1) == 0) else g_l, level_slice_rows[l_idx + 1]
            level_src_stage = cur_own_stage = prev_level_out_stage
            for r_idx in range(n_rounds):
                pmasks_r = _round_masks(l_idx, g_l, r_idx)
                t_mode, s_cnt, mp_f, st_us, slots_u = _solve_stage_transport(pmasks_r, sub_h, 1, 0.0, False, rem_slots_chain)
                rem_slots_chain, total_comm_us = max(0, rem_slots_chain - slots_u), total_comm_us + st_us
                _, my_pos = rank_group_at_level[l_idx][my_rank]
                my_part_pos = _round_robin_partner(g_l, r_idx, my_pos)
                my_base = rank_row_base_at_level[l_idx][my_rank]
                my_pm = pmasks_r[my_rank]
                my_peers = tuple(r for r in range(ws) if r != my_rank and ((my_pm >> r) & 1) != 0)
                ppf_s = max(1, int(math.ceil(sub_h * cols * float(wire_ratio) / float(page_bytes))))
                stages_list.append(CollectiveStagePlan(
                    stage_idx_seq, "reduce_scatter", my_pm, my_base + my_pos * sub_h, sub_h, 0, int(s_cnt), int(t_mode),
                    int(mp_f), _stage_route_edges(my_rank, my_peers, ppf_s, mp_f), float(st_us),
                    my_base + (my_part_pos if my_part_pos is not None else my_pos) * sub_h,
                    level_src_stage, cur_own_stage, False, int(slots_u),
                ))
                cur_own_stage = stage_idx_seq
                stage_idx_seq += 1
            prev_level_out_stage = cur_own_stage

        leaf_h = level_slice_rows[-1]
        pmasks_cut = [0] * ws
        for coh in cur_cohorts:
            cmask = 0
            for u in coh:
                cmask |= (1 << u)
            for u in coh:
                pmasks_cut[u] = cmask
        t_mode, s_cnt, mp_f, st_us, slots_u = _solve_stage_transport(pmasks_cut, leaf_h, 1, 0.0, False, rem_slots_chain)
        rem_slots_chain, total_comm_us = max(0, rem_slots_chain - slots_u), total_comm_us + st_us
        my_leaf_off, my_cut_pm = rank_row_base_at_level[-1][my_rank], pmasks_cut[my_rank]
        my_cut_peers = tuple(r for r in range(ws) if r != my_rank and ((my_cut_pm >> r) & 1) != 0)
        ppf_cut = max(1, int(math.ceil(leaf_h * cols * float(wire_ratio) / float(page_bytes))))
        stages_list.append(CollectiveStagePlan(
            stage_idx_seq, "cut_exchange", my_cut_pm, my_leaf_off, leaf_h, 0, int(s_cnt), int(t_mode), int(mp_f),
            _stage_route_edges(my_rank, my_cut_peers, ppf_cut, mp_f), float(st_us), my_leaf_off,
            prev_level_out_stage, prev_level_out_stage, True, int(slots_u),
        ))
        stage_idx_seq += 1

        for l_idx in range(len(chain) - 1, -1, -1):
            g_l = chain[l_idx]
            n_rounds, sub_h = (g_l - 1) if ((g_l & 1) == 0) else g_l, level_slice_rows[l_idx + 1]
            for r_idx in range(n_rounds):
                pmasks_r = _round_masks(l_idx, g_l, r_idx)
                t_mode, s_cnt, mp_f, st_us, slots_u = _solve_stage_transport(pmasks_r, sub_h, 1, 0.0, False, rem_slots_chain)
                rem_slots_chain, total_comm_us = max(0, rem_slots_chain - slots_u), total_comm_us + st_us
                _, my_pos = rank_group_at_level[l_idx][my_rank]
                my_part_pos = _round_robin_partner(g_l, r_idx, my_pos)
                my_base = rank_row_base_at_level[l_idx][my_rank]
                my_tx_off = my_base + my_pos * sub_h
                is_bye = my_part_pos is None
                my_pm = pmasks_r[my_rank]
                my_peers = tuple(r for r in range(ws) if r != my_rank and ((my_pm >> r) & 1) != 0)
                ppf_ag = max(1, int(math.ceil(sub_h * cols * float(wire_ratio) / float(page_bytes))))
                stages_list.append(CollectiveStagePlan(
                    stage_idx_seq, "all_gather", my_pm, my_tx_off if is_bye else (my_base + my_part_pos * sub_h),
                    sub_h, 0 if is_bye else 2, int(s_cnt), int(t_mode), int(mp_f),
                    _stage_route_edges(my_rank, my_peers, ppf_ag, mp_f), float(st_us), my_tx_off,
                    -1, -1, not is_bye, int(slots_u),
                ))
                stage_idx_seq += 1

        cand_plan = CollectiveExecutionPlan(tuple(stages_list), round(eff_comp_us + total_comm_us, 4), int(bn_node_id), 1)
        if best_plan is None or cand_plan.est_us < best_plan.est_us - 1e-9:
            best_plan = cand_plan

    assert best_plan is not None
    return best_plan


def solve_coflow_and_dependent_flows(
    flow_nodes: Sequence[CoflowNodeSpec],
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    *,
    world_size: int,
    dma_caps: Any = None,
    node: str | NodeArch | None = None,
) -> CoflowSchedulePlan:
    """Global Coflow vs. Dependent-Flow Placement, Slack, QoS, and Chunking Pass."""
    eff_caps = _resolve_fabric_dma_caps(fabric, dma_caps if isinstance(dma_caps, DmaDriverCaps) else None)
    rank_perm, cut_bw_gbs = solve_fabric_rank_permutation(fabric, participants)
    cut_eff = solve_fabric_cut_efficiency(fabric, participants, rank_perm)
    ref_msg_bytes = max((int(fn.wire_bytes) for fn in flow_nodes if not fn.is_prefetch), default=8 * 1024 * 1024)
    acyclic_sched = (
        solve_fabric_acyclic_direct_phases(fabric, participants, msg_bytes=max(int(eff_caps.page_bytes), ref_msg_bytes), dma_caps=eff_caps)
        if len(participants) >= 2 else None
    )
    if not flow_nodes:
        return CoflowSchedulePlan(
            fabric.fabric_id, rank_perm, round(cut_bw_gbs, 3), (), (), (), 0.0, 0.0, cut_eff, acyclic_sched,
        )

    bw_b_per_us = max(1.0, cut_bw_gbs * 1e3)
    min_lat_us = min((float(lk.latency_us) for lk in fabric.links), default=float(eff_caps.hop_alpha_us))
    by_op = {fn.op_idx: fn for fn in flow_nodes}

    dur_us: dict[int, float] = {}
    est_us: dict[int, float] = {}
    eft_us: dict[int, float] = {}
    succs: dict[int, list[int]] = {fn.op_idx: [] for fn in flow_nodes}
    for fn in flow_nodes:
        dur_us[fn.op_idx] = min_lat_us + float(fn.wire_bytes) / bw_b_per_us
        for p in fn.dep_pred_ops:
            if p in succs:
                succs[p].append(fn.op_idx)

    for fn in sorted(flow_nodes, key=lambda x: (x.wave, x.op_idx)):
        est_us[fn.op_idx] = max((eft_us.get(p, 0.0) for p in fn.dep_pred_ops), default=0.0) + float(fn.compute_us_before)
        eft_us[fn.op_idx] = est_us[fn.op_idx] + dur_us[fn.op_idx]
    makespan_us = max((eft_us[fn.op_idx] + float(fn.compute_us_after) for fn in flow_nodes), default=0.0)

    lft_us: dict[int, float] = {}
    slack_us: dict[int, float] = {}
    for fn in sorted(flow_nodes, key=lambda x: (-x.wave, -x.op_idx)):
        lft = (makespan_us - float(fn.compute_us_after)) if not succs[fn.op_idx] else min(lft_us[s] - dur_us[s] - float(by_op[s].compute_us_before) for s in succs[fn.op_idx])
        lft_us[fn.op_idx] = max(eft_us[fn.op_idx], lft)
        slack_us[fn.op_idx] = max(0.0, lft_us[fn.op_idx] - eft_us[fn.op_idx])

    wave_buckets: dict[tuple[int, int, str], list[CoflowNodeSpec]] = {}
    for fn in flow_nodes:
        wave_buckets.setdefault((fn.wave, fn.peer_mask, fn.kind), []).append(fn)

    coflows: list[CoflowGroup] = []
    op_to_cf: list[tuple[int, int]] = []
    coalesced: list[tuple[int, ...]] = []
    critical_slack_us = float(min_lat_us) + float(eff_caps.db_gather_alpha_us) + float(eff_caps.hop_alpha_us)
    has_critical = any((not fn.is_prefetch) and slack_us[fn.op_idx] <= critical_slack_us for fn in flow_nodes)

    for cid_seq, ((_w, pmask, kind), members) in enumerate(sorted(wave_buckets.items()), start=1):
        op_ids = tuple(m.op_idx for m in members)
        tot_bytes = sum(int(m.wire_bytes) for m in members)
        cf_est, cf_lft, cf_slack = min(est_us[m.op_idx] for m in members), min(lft_us[m.op_idx] for m in members), min(slack_us[m.op_idx] for m in members)
        if any(m.is_prefetch for m in members):
            fcls, prio, pacing = FlowClass.BACKGROUND_PREFETCH, 2, (1 if has_critical else 0)
        elif cf_slack <= critical_slack_us and len(members) == 1:
            fcls, prio, pacing = FlowClass.CRITICAL_DEPENDENT, 0, 0
        else:
            fcls = FlowClass.COFLOW_BARRIER
            prio = 0 if cf_slack <= critical_slack_us else 1
            pacing = 0 if prio == 0 else (2 if has_critical else 0)

        if len(members) > 1 and kind == "allreduce":
            coalesced.append(op_ids)

        rec_c = 1
        if len(members) == 1 and members[0].can_stream_rows and not members[0].is_prefetch:
            m0 = members[0]
            eff_na = dict(getattr(fabric, "node_arches", None) or {})
            if node is not None and not eff_na:
                n_arch = get_node_arch(node)
                eff_na = {int(p.node_id): n_arch for p in participants}
            cplan_m0 = solve_collective_execution_plan(
                rows=max(1, int(m0.rows)), cols=max(1, int(m0.cols)), elem_bytes=2,
                wire_ratio=float(m0.wire_ratio), is_packed_wire=bool(m0.is_packed_wire),
                grid_row=max(1, int(m0.rows) // 16) if int(m0.rows) >= 16 else 1,
                producer_compute_us=float(m0.compute_us_before), fabric=fabric, participants=participants,
                rank=0, node_arches=eff_na, dma_caps=eff_caps, remaining_ring_slots=int(eff_caps.direct_ring_slots),
                allow_factorize=False,
            )
            rec_c = max(1, int(cplan_m0.strip_count))

        coflows.append(CoflowGroup(
            cid_seq, fcls, op_ids, pmask, tot_bytes, round(cf_est, 3), round(cf_lft, 3),
            round(cf_slack, 3), round(float(tot_bytes) / bw_b_per_us, 3), prio, pacing, rec_c,
        ))
        op_to_cf.extend((oi, cid_seq) for oi in op_ids)

    total_cct = sum(cf.bottleneck_load_us + min_lat_us for cf in coflows if cf.priority < 2)
    exposed = sum(
        max(0.0, cf.bottleneck_load_us + min_lat_us - max((by_op[i].compute_us_before for i in cf.op_indices), default=0.0))
        for cf in coflows if cf.priority < 2
    )
    return CoflowSchedulePlan(
        fabric.fabric_id, rank_perm, round(cut_bw_gbs, 3), tuple(coflows), tuple(op_to_cf),
        tuple(coalesced), round(total_cct, 3), round(exposed, 3), cut_eff, acyclic_sched,
    )


@dataclass(frozen=True)
class ClusterCollectiveSpec:
    """Declarative Level-2 async collective binding over a cluster interconnect."""

    world_size: int
    rank: int
    group_name: str
    transport: str                  # "pcie_p2p" | "tb5_rdma" | "mesh_switch"
    alg_op: AlgebraicOp             # ALG_C0_COMM / ALG_C1_LIFTED / ALG_C2_INTERVAL
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK
    link_bw_gbs: float = 56.0       # PCIe Gen5 x16 (~56 GB/s) or TB5 (~10 GB/s)
    link_latency_us: float = 2.5
    pipeline_tiles: int = 0         # 0 = auto-solved by pass_schedule_async_collectives


@dataclass(frozen=True)
class CollectiveStageToken:
    """Linear async network collective token produced by publish_tile, consumed once by await."""

    token_id: str
    group_name: str
    tile_id: int
    slot_id: int
    wire_codec: WireCodecSpec
    alg_class: int
    red_op: int
    wire_bytes: int
    interval_lo: int = 0   # Required for ALG_C2_INTERVAL contiguous merge verification
    interval_hi: int = 0


@dataclass(frozen=True)
class CollectiveOp:
    """Linearly-typed async network collective push or wait/merge op."""

    kind: str  # "publish_tile" | "await_collective"
    token: CollectiveStageToken
    overlapped_with_compute: bool = True


def verify_linear_collective_tokens(ops: Sequence[CollectiveOp]) -> None:
    """Static linearity + C2-interval verifier for Level-2 async network collectives.

    Proves:
      1. Every publish_tile creates a unique CollectiveStageToken.
      2. Every await_collective consumes an in-flight token exactly once (no double-wait).
      3. Zero leaked/unawaited network tokens remain at kernel/graph boundary.
      4. For ALG_C2_INTERVAL, awaited intervals are strictly contiguous and ordered.
    """
    in_flight: dict[str, CollectiveStageToken] = {}
    consumed: set[str] = set()
    c2_intervals: list[tuple[int, int]] = []
    for op in ops:
        tok = op.token
        tid = tok.token_id
        if op.kind == "publish_tile":
            if tid in in_flight or tid in consumed:
                raise LinearTypestateError(f"Duplicate collective token publish: {tid!r}")
            in_flight[tid] = tok
        elif op.kind == "await_collective":
            if tid not in in_flight:
                raise LinearTypestateError(
                    f"Awaiting unproduced or already-consumed collective token: {tid!r}"
                )
            del in_flight[tid]
            consumed.add(tid)
            if tok.alg_class == ALG_C2_INTERVAL:
                c2_intervals.append((tok.interval_lo, tok.interval_hi))
        else:
            raise LinearTypestateError(f"Unknown CollectiveOp kind: {op.kind!r}")
    if in_flight:
        raise LinearTypestateError(
            f"Unawaited (leaked) network collective tokens: {sorted(in_flight.keys())}"
        )
    for i in range(1, len(c2_intervals)):
        if c2_intervals[i][0] != c2_intervals[i - 1][1]:
            raise LinearTypestateError(
                f"Non-contiguous ALG_C2_INTERVAL collective merge: "
                f"{c2_intervals[i - 1]} followed by {c2_intervals[i]}"
            )


def verify_linear_tokens(ops: Sequence[AsyncOp]) -> None:
    """Static linearity verifier: every token must be created once and awaited once."""
    live: dict[str, TileStageToken] = {}
    consumed: set[str] = set()
    for op in ops:
        tid = op.token.token_id
        if op.kind == "async_load":
            if tid in live or tid in consumed:
                raise LinearTypestateError(f"Duplicate async token allocation: {tid!r}")
            live[tid] = op.token
        elif op.kind == "await_token":
            if tid not in live:
                raise LinearTypestateError(
                    f"Awaiting unproduced or already-consumed token: {tid!r}"
                )
            del live[tid]
            consumed.add(tid)
        else:
            raise LinearTypestateError(f"Unknown AsyncOp kind: {op.kind!r}")
    if live:
        raise LinearTypestateError(
            f"Unawaited (leaked) async stage tokens: {sorted(live.keys())}"
        )


def verify_disjoint_aliases(slices: Sequence[AliasSlice]) -> None:
    """Verify no two overlapping physical slices share overlapping live intervals."""
    for i in range(len(slices)):
        a = slices[i]
        if a.live_end <= a.live_start or a.byte_len <= 0:
            raise LinearTypestateError(f"Invalid AliasSlice bounds: {a}")
        for j in range(i + 1, len(slices)):
            b = slices[j]
            if a.space != b.space:
                continue
            bytes_overlap = (
                a.byte_offset < b.byte_offset + b.byte_len
                and b.byte_offset < a.byte_offset + a.byte_len
            )
            time_overlap = a.live_start < b.live_end and b.live_start < a.live_end
            if bytes_overlap and time_overlap:
                raise LinearTypestateError(
                    f"Conflicting live storage alias in {a.space}: {a.name} vs {b.name}"
                )


def verify_solved_sync_edges(
    sync_edges: Sequence[SyncEdge],
    op_ids: Sequence[str],
) -> None:
    """Fail-closed linear typestate verifier for ``SolvedTileGraph.sync_edges``."""
    op_index: dict[str, int] = {}
    for idx, oid in enumerate(op_ids):
        if oid in op_index:
            raise LinearTypestateError(f"Duplicate op_id in solved op sequence: {oid!r}")
        op_index[oid] = idx
    seen: set[tuple[str, str, str, str]] = set()
    for edge in sync_edges:
        if edge.src_op_id not in op_index:
            raise LinearTypestateError(
                f"SyncEdge references unknown src_op_id {edge.src_op_id!r} (edge={edge.edge_name!r})"
            )
        if edge.dst_op_id not in op_index:
            raise LinearTypestateError(
                f"SyncEdge references unknown dst_op_id {edge.dst_op_id!r} (edge={edge.edge_name!r})"
            )
        src_i, dst_i = op_index[edge.src_op_id], op_index[edge.dst_op_id]
        if src_i >= dst_i:
            raise LinearTypestateError(
                f"SyncEdge violates causal topological order: {edge.src_op_id!r} (idx={src_i}) "
                f"-> {edge.dst_op_id!r} (idx={dst_i}) on edge {edge.edge_name!r}"
            )
        key = (edge.src_op_id, edge.dst_op_id, edge.edge_name, edge.sync_domain.value)
        if key in seen:
            raise LinearTypestateError(f"Duplicate SyncEdge double-consume hazard: {key!r}")
        seen.add(key)


__all__ = [
    'AcyclicDirectPhase', 'AcyclicDirectSchedule', 'AliasSlice', 'AsyncOp',
    'ClusterCollectiveSpec', 'CoflowGroup', 'CoflowNodeSpec', 'CoflowSchedulePlan',
    'CollectiveExecutionPlan', 'CollectiveOp', 'CollectiveStagePlan',
    'CollectiveStageToken', 'ConcurrentTileTransferSchedule',
    'DirectPhaseEdge', 'FabricTileTransferSchedule', 'FlowClass',
    'InterconnectFabric', 'InterconnectLink', 'LinearTypestateError',
    'MemorySpace', 'OrthoTransformKind',
    'PCIE5_X16_P2P_LINK', 'Placement', 'RowOpKind', 'StratumPackKind',
    'SyncDomain', 'TB5_MESH0_RDMA_LINK', 'TileIndexMap', 'TileIndexMapKind',
    'TileOpExpr', 'TileStageToken', 'TileTransferEdge', 'TileTransferGraph',
    'TileTransferOp', 'TileTransferToken', 'TransferMechanism', 'VirtualChannel',
    'WIRE_CODEC_BF16', 'WIRE_CODEC_HAD6_PK', 'WIRE_CODEC_HAD8',
    'WIRE_CODEC_HAD8_GATHER', 'WIRE_CODEC_RAW_U8', 'WireCodecSpec',
    'adjoint_tile_transfer_edge', 'adjoint_tile_transfer_graph',
    'build_ws1_ws2_fabric', 'decompose_row_pipeline',
    'ir_ortho', 'ir_pack', 'ir_row_op', 'ir_source',
    'pass_decompose_hierarchical_collective', 'pass_schedule_concurrent_tile_transfers',
    'pass_schedule_fabric_tile_transfers', 'pass_schedule_prefix_scan_c2',
    'solve_acyclic_direct_phases', 'solve_coflow_and_dependent_flows',
    'solve_collective_execution_plan', 'solve_fabric_acyclic_direct_phases',
    'solve_fabric_cut_efficiency', 'solve_fabric_rank_permutation',
    'verify_concurrent_tile_transfers', 'verify_disjoint_aliases',
    'verify_fabric_tile_schedule', 'verify_linear_collective_tokens',
    'verify_linear_tokens', 'verify_solved_sync_edges',
]
