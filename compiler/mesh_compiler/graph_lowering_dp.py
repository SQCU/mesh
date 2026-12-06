# SPDX-License-Identifier: Apache-2.0
"""Graph-Level ``(Basis, Gauge, Codec)`` Seam DP & Multi-ISA Lowering Planner.

Unifies Phase 1's phantom ``AlgebraicFrame`` (``BasisType``, ``GaugeType`` from
``basis_gauge_types.py``) with the hardware-free ``NodeArch`` multi-ISA tile
solver (``pass_select_pareto_tile_plans`` / ``LoweringISA`` from
``tile_monoid_ir.py`` & ``solver_dispatch.py``).

Core responsibilities:
  1. ``EdgeReprState``: discrete ``(BasisType, GaugeType, exec_codomain, codec_label)``
     state carried on every tensor edge between producer ``u`` and consumer ``v``.
  2. ``estimate_seam_transition_us``: exact closed-form seam transition cost
     distinguishing zero-copy identity seams (``0.0 us``), fused register-only
     producer epilogues (``~0.08 * dram_read_us``, ``0`` extra DRAM round-trip
     bytes), and standalone materialized convert/quant/FWHT kernels
     (``alpha + (bytes_in + bytes_out) / (bw * eff * 1e3)``), with fail-closed
     algebraic legality checks via ``basis_gauge_types``.
  3. ``solve_graph_lowering_plan``: exact topological frontier/Viterbi DP over
     ``MeshIRGraph`` DAGs minimizing::

         sum_u T_node(u, s_in(u), s_out(u)) + sum_{(u, v)} T_seam(s_out(u), s_in(v))

     while auditing ``eliminated_seam_bytes`` and ``eliminated_seam_us`` against
     naive ``BF16``-at-every-boundary lowering.

Pure Python stdlib + typed ``mesh_compiler`` IR only (ZERO ``numpy`` / ``torch``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace as dc_replace
import math
from typing import Any

from .basis_gauge_types import (
    AlgebraicFrame,
    BasisGaugeTypeError,
    BasisType,
    DiagGauge,
    DiagInvGauge,
    FWHT64_BASIS_TYPE,
    Fwht64Basis,
    GaugeType,
    IDENTITY_BASIS_TYPE,
    IdentityBasis,
    MonoidKind,
    RopeBasis,
    ScanGainMode,
    SyncEdge,
    UNIT_GAUGE_TYPE,
    UnitGauge,
    check_add,
    check_c0_order_monoid,
    check_c1_monoid,
    check_c2_affine_scan,
    check_c2_matrix_scan,
    check_rms_norm,
    derive_sync_edges_from_ops,
    parse_scan_gain_mode,
)
from .bisim_rewrites import canonicalize_graph_via_egraph
from .codec_algebra import ATOM_ZERO, CodecExpr
from .codec_registry import RAD_FWHT64_BASIS, DataDomain, StorageCodec
from .contract_ir import (
    MixedTensorDomain,
    StreamingSoftmaxContract,
    TensorAtom,
    TensorContract,
    row_major_strides,
)
from .hardware_model import (
    ClusterGraph,
    DmaDriverCaps,
    HwOperand,
    NodeArch,
    TransportProfile,
    resolve_transport_profile,
)
from .magnitude_ir import (
    CodedIR,
    EdgeTimingDual,
    _decompose_codec_for_lowering,
    _is_zero_codec_expr,
    coded_ir_to_mesh_ir_graph,
    require_coded_ir,
)
from .numerics_ir import (
    IRNode,
    IRValue,
    MG_BUF_WEIGHT,
    MG_OP_AIR_KERNEL,
    MG_OP_ALLREDUCE,
    MG_OP_CONCAT,
    MG_OP_CROSSING_SUM_NORM,
    MG_OP_CROSSING_SUM_SCONV,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_ELEMENTWISE,
    MG_OP_EMBEDDING,
    MG_OP_EP_RDMA_COMBINE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_OP_GATE_UP_ACT,
    MG_OP_GATHER_ROWS,
    MG_OP_HEAD_NORM_ROPE,
    MG_OP_HIER_SOFTMAX_REDUCE,
    MG_OP_INKLING2_DENSE_ATTN_FWD,
    MG_OP_INKLING2_SPLIT_ATTN_FWD,
    MG_OP_KV_SDPA_DECODE,
    MG_OP_LINEAR,
    MG_OP_LINEAR_DW,
    MG_OP_LINEAR_DX,
    MG_OP_LINEAR_PUBLISH,
    MG_OP_LM_HEAD_TOPK_CE_BWD,
    MG_OP_LOOP_GATE_NORM,
    MG_OP_MOE_GROUPED_WCODEC,
    MG_OP_MOE_GROUPED_WCODEC_PUBLISH,
    MG_OP_MP_NORM,
    MG_OP_OPT_ADAMW,
    MG_OP_OPT_MUON_NS,
    MG_OP_PAGED_MIXED_ATTENTION,
    MG_OP_RECURRENT_CARRY_STEP,
    MG_OP_RMS_NORM,
    MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
    MG_OP_TRANSPOSE,
    MG_OP_VOCAB_ARGMAX,
    MG_OP_WCODEC_LINEAR,
    MG_OP_WCODEC_LINEAR_PUBLISH,
    MG_OP_WEIGHT_RING_FETCH,
    MG_OP_ZERO_F32,
    MeshIRGraph,
)
from .tile_monoid_ir import (
    AffineGuard,
    EpilogueNode,
    LayoutMorphism,
    LoweringISA,
    MapCoordNode,
    MonoidFoldNode,
    ParetoTilePlan,
    TensorType,
    TileMonoidProgram,
    lift_affine_scan_to_tile_ir,
    lift_contract_to_tile_ir,
    lift_matrix_scan_to_tile_ir,
    lift_pointwise_to_tile_ir,
    lift_repr_convert_to_tile_ir,
    lift_rms_norm_to_tile_ir,
    lift_rope_to_tile_ir,
    lift_streaming_softmax_to_tile_ir,
    lift_welford_to_tile_ir,
    pass_elaborate_multi_stratum_domains,
    pass_select_pareto_tile_plans,
    sum_monoid,
)
from .wave_arena_ir import (
    BufferLifetime,
    OpScratchSpec,
    PersistentStatePort,
    ProgramPageTableEntry,
    WaveArenaPlan,
    infer_op_scratch_specs,
    pass_allocate_wave_arena_slots,
    scratch_specs_to_lifetimes,
    verify_wave_slab_safety,
)


# ============================================================================
# 1. Discrete Edge Representation State & Graph Lowering Plan Dataclasses
# ============================================================================

_CODOMAIN_BPE: dict[str, float] = {
    "f32": 4.0, "fp32": 4.0, "i32": 4.0, "u32": 4.0, "i64": 8.0,
    "bf16": 2.0, "f16": 2.0, "fp16": 2.0, "mpp_f16": 2.0,
    "i8": 1.0, "int8": 1.0, "mpp_i8": 1.0, "had_int8": 1.0,
    "fp8": 1.0, "fp8_e4m3": 1.0, "mxfp8": 1.0, "had_fp8": 1.0,
    "i6": 0.75, "int6": 0.75, "had_int6": 0.75,
    "i4": 0.5, "int4": 0.5, "had_int4": 0.5, "fp4": 0.5, "nvfp4": 0.5, "nvfp4_e2m1": 0.5,
    "zero": 0.0, "null": 0.0, "null_support": 0.0, "atom_zero": 0.0,
}

_CODOMAIN_ATOM: dict[str, TensorAtom] = {
    "f32": TensorAtom.FP32, "fp32": TensorAtom.FP32, "i32": TensorAtom.FP32, "u32": TensorAtom.FP32, "i64": TensorAtom.FP32,
    "bf16": TensorAtom.BF16, "f16": TensorAtom.BF16, "fp16": TensorAtom.BF16, "mpp_f16": TensorAtom.BF16,
    "i8": TensorAtom.INT8_SYM, "int8": TensorAtom.INT8_SYM, "mpp_i8": TensorAtom.INT8_SYM, "had_int8": TensorAtom.INT8_SYM,
    "fp8": TensorAtom.FP8_E4M3, "fp8_e4m3": TensorAtom.FP8_E4M3, "mxfp8": TensorAtom.FP8_E4M3, "had_fp8": TensorAtom.FP8_E4M3,
    "i4": TensorAtom.INT4_SYM, "int4": TensorAtom.INT4_SYM, "had_int4": TensorAtom.INT4_SYM,
    "fp4": TensorAtom.NVFP4_E2M1, "nvfp4": TensorAtom.NVFP4_E2M1, "nvfp4_e2m1": TensorAtom.NVFP4_E2M1,
    "zero": TensorAtom.ZERO, "null": TensorAtom.ZERO, "null_support": TensorAtom.ZERO, "atom_zero": TensorAtom.ZERO,
}


@dataclass(frozen=True)
class EdgeReprState:
    """Discrete DP state ``(Basis, Gauge, ExecCodomain, CodecLabel)`` on a tensor edge."""

    basis: BasisType = IDENTITY_BASIS_TYPE
    gauge: GaugeType = UNIT_GAUGE_TYPE
    exec_codomain: str = "bf16"
    codec_label: str = "bf16"

    @property
    def frame(self) -> AlgebraicFrame:
        """Return the Phase-1 phantom ``AlgebraicFrame`` for this state."""
        return AlgebraicFrame(basis=self.basis, gauge=self.gauge)

    @property
    def is_identity_basis(self) -> bool:
        return isinstance(self.basis, IdentityBasis)

    @property
    def is_fwht64(self) -> bool:
        return isinstance(self.basis, Fwht64Basis)

    @property
    def is_rope(self) -> bool:
        return isinstance(self.basis, RopeBasis)

    @property
    def bytes_per_elem(self) -> float:
        key = self.exec_codomain.strip().lower()
        if key in _CODOMAIN_BPE:
            return _CODOMAIN_BPE[key]
        ckey = self.codec_label.strip().lower()
        return _CODOMAIN_BPE.get(ckey, 2.0)

    @property
    def tensor_atom(self) -> TensorAtom:
        key = self.exec_codomain.strip().lower()
        if key in _CODOMAIN_ATOM:
            return _CODOMAIN_ATOM[key]
        ckey = self.codec_label.strip().lower()
        return _CODOMAIN_ATOM.get(ckey, TensorAtom.BF16)

    def pretty(self) -> str:
        return (
            f"({self.basis.pretty()}, {self.gauge.pretty()}, "
            f"{self.exec_codomain}, {self.codec_label})"
        )


STD_F32_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "f32", "f32")
STD_I32_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "i32", "i32")
STD_BF16_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "bf16", "bf16")
HAD64_BF16_STATE = EdgeReprState(FWHT64_BASIS_TYPE, UNIT_GAUGE_TYPE, "bf16", "had_bf16")
STD_I8_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "i8", "i8")
HAD64_I8_STATE = EdgeReprState(FWHT64_BASIS_TYPE, UNIT_GAUGE_TYPE, "i8", "had_int8")
STD_FP8_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "fp8", "mxfp8")
HAD64_FP8_STATE = EdgeReprState(FWHT64_BASIS_TYPE, UNIT_GAUGE_TYPE, "fp8", "had_fp8")
STD_ZERO_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "zero", "zero")


def edge_repr_state_from_codec(
    codec: CodecExpr,
    *,
    is_measure_zero: bool = False,
) -> EdgeReprState:
    """Derive a discrete ``EdgeReprState`` from a solved ``CodecExpr``."""
    _, _, in_had, _, exec_cod, label, unfolded_diag = _decompose_codec_for_lowering(
        codec, is_zero=is_measure_zero
    )
    if exec_cod == "zero":
        return STD_ZERO_STATE
    basis: BasisType = FWHT64_BASIS_TYPE if in_had else IDENTITY_BASIS_TYPE
    gauge: GaugeType = DiagGauge("coded", positive=True) if unfolded_diag else UNIT_GAUGE_TYPE
    return EdgeReprState(basis=basis, gauge=gauge, exec_codomain=exec_cod, codec_label=label)


def default_candidate_states_for_node(node: NodeArch) -> tuple[EdgeReprState, ...]:
    """Derive hardware-supported candidate edge states purely from ``NodeArch`` capabilities."""
    states: list[EdgeReprState] = [STD_BF16_STATE, HAD64_BF16_STATE]
    if node.supports_mma(HwOperand.I8):
        states.append(HAD64_I8_STATE)
    if node.supports_mma(HwOperand.FP8):
        states.append(STD_FP8_STATE)
        states.append(HAD64_FP8_STATE)
    return tuple(states)


@dataclass(frozen=True)
class OpNodeLoweringChoice:
    """Optimal lowering choice selected for one ``MeshIRGraph`` node."""

    node_id: str
    op_kind: str
    input_state: EdgeReprState
    output_state: EdgeReprState
    plan: ParetoTilePlan | None
    isa: LoweringISA
    node_est_us: float
    fused_boundary_pack: bool


@dataclass(frozen=True)
class SeamTransition:
    """Directed tensor seam between producer ``src_node`` and consumer ``dst_node``."""

    src_node: str
    dst_node: str
    src_state: EdgeReprState
    dst_state: EdgeReprState
    transition_us: float
    fused: bool
    reason: str


@dataclass(frozen=True)
class GraphLoweringPlan:
    """Solved graph-level ``(Basis, Gauge, Codec)`` seam DP lowering plan."""

    node_sku: str
    choices: dict[str, OpNodeLoweringChoice]
    seams: tuple[SeamTransition, ...]
    total_est_us: float
    eliminated_seam_bytes: int
    eliminated_seam_us: float

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary suitable for compilation reports."""
        fused_seams = sum(1 for s in self.seams if s.fused)
        zero_copy_seams = sum(1 for s in self.seams if s.src_state == s.dst_state)
        return {
            "node_sku": self.node_sku,
            "num_nodes": len(self.choices),
            "num_seams": len(self.seams),
            "fused_seams": fused_seams,
            "zero_copy_seams": zero_copy_seams,
            "materialized_seams": len(self.seams) - fused_seams,
            "total_est_us": round(self.total_est_us, 4),
            "eliminated_seam_bytes": int(self.eliminated_seam_bytes),
            "eliminated_seam_us": round(self.eliminated_seam_us, 4),
            "node_isas": {nid: ch.isa.value for nid, ch in self.choices.items()},
            "node_states": {
                nid: {
                    "op_kind": ch.op_kind,
                    "input_state": ch.input_state.pretty(),
                    "output_state": ch.output_state.pretty(),
                    "isa": ch.isa.value,
                    "node_est_us": round(ch.node_est_us, 4),
                    "fused_boundary_pack": ch.fused_boundary_pack,
                }
                for nid, ch in self.choices.items()
            },
        }


# ============================================================================
# 2. Algebraic Legality & Closed-Form Seam Transition Cost Model
# ============================================================================

_LINEAR_C0_OPS: frozenset[str] = frozenset({
    "linear", "gemm", "wcodec_linear", "moe", "gate_up_act", "dual_contract_act",
    "linear_dx", "linear_dw",
})

_ATTN_OPS: frozenset[str] = frozenset({"attention", "streaming_softmax", "online_softmax"})

_EPILOGUE_CAPABLE_OPS: frozenset[str] = frozenset({
    "rms_norm", "welford", "layer_norm", "swiglu", "geglu", "gate_up_act",
    "dual_contract_act", "linear", "gemm", "wcodec_linear", "moe", "linear_dx",
    "linear_dw", "attention", "streaming_softmax",
})

_NONLINEAR_COORD_OPS: frozenset[str] = frozenset({
    "swiglu", "geglu", "silu", "gelu", "relu", "tanh", "sigmoid", "softcap",
    "mul", "elementwise_nonlin", "bias_add",
})

_C2_SCAN_OPS: frozenset[str] = frozenset(
    {"c2_affine_scan", "affine_scan", "c2_diag", "c2_scalar"}
)

_POINTWISE_LIFT_OPS: frozenset[str] = frozenset({
    "elementwise", "pointwise", "add", "c0_add", "residual_add", "bias_add",
    "sub", "mul", "silu", "gelu", "relu", "scale", "add_scale",
    "res_scale", "tanh", "sigmoid", "softcap", "copy", "cast", "zero_f32",
    "swiglu", "geglu",
})

_AOT_PASSTHROUGH_OPS: frozenset[str] = frozenset({
    "pack_domain", "embedding", "gather_rows", "transpose",
    "concat", "allreduce", "crossing_sum_norm", "crossing_sum_sconv",
    "ep_rdma_dispatch", "ep_rdma_combine", "hier_softmax_reduce",
    "router_subspace_allreduce", "weight_ring_fetch", "head_norm_rope",
    "draft_gather_gqa_fwd", "lm_head_topk_ce_bwd",
    "opt_adamw", "opt_muon_ns", "contract_aot",
})

_MG_OP_KIND_MAP: dict[int, str] = {
    MG_OP_LINEAR_DX: "linear_dx", MG_OP_LINEAR_DW: "linear_dw",
    MG_OP_EMBEDDING: "embedding", MG_OP_GATHER_ROWS: "gather_rows",
    MG_OP_TRANSPOSE: "transpose", MG_OP_CONCAT: "concat", MG_OP_ZERO_F32: "zero_f32",
    MG_OP_ALLREDUCE: "transfer", MG_OP_ROUTER_SUBSPACE_ALLREDUCE: "transfer",
    MG_OP_EP_RDMA_DISPATCH: "transfer", MG_OP_EP_RDMA_COMBINE: "transfer",
    MG_OP_HIER_SOFTMAX_REDUCE: "transfer", MG_OP_WEIGHT_RING_FETCH: "transfer",
    MG_OP_CROSSING_SUM_NORM: "crossing_sum_norm", MG_OP_CROSSING_SUM_SCONV: "crossing_sum_sconv",
    MG_OP_HEAD_NORM_ROPE: "head_norm_rope", MG_OP_DRAFT_GATHER_GQA_FWD: "draft_gather_gqa_fwd",
    MG_OP_LM_HEAD_TOPK_CE_BWD: "lm_head_topk_ce_bwd",
    MG_OP_OPT_ADAMW: "opt_adamw", MG_OP_OPT_MUON_NS: "opt_muon_ns",
}

_EW_SUB_TO_KIND: dict[int, str] = {
    0: "add", 1: "mul", 2: "scale", 3: "add_scale", 4: "gelu", 5: "silu",
    6: "relu", 7: "copy", 8: "elementwise_nonlin", 9: "res_scale", 10: "tanh",
    11: "softcap", 12: "sigmoid", 13: "sub", 14: "elementwise_nonlin", 15: "elementwise_nonlin",
}

_HADAMARD_STORAGE_CODECS: frozenset[StorageCodec] = frozenset({
    StorageCodec.HAD_INT4, StorageCodec.SEL2_HAD_INT4, StorageCodec.HAD_INT6,
    StorageCodec.HAD_INT8, StorageCodec.LUT4_16, StorageCodec.BS46,
    StorageCodec.INT4_RHT_ZP, StorageCodec.SEL2_HAD_INT6,
})


def check_op_state_legality(
    op_kind: str,
    state: EdgeReprState,
    *,
    gain_mode: ScanGainMode = ScanGainMode.SCALAR,
    monoid_kind: MonoidKind | None = None,
    scalar_norm_weight: bool = False,
    wire_hadamard_legal: bool = True,
) -> AlgebraicFrame:
    """Fail-closed Phase-1 ``Basis x Gauge`` legality check for an op consuming ``state``."""
    kind = op_kind.strip().lower()
    frame = state.frame

    if monoid_kind is not None:
        if monoid_kind is MonoidKind.C0_MAX or monoid_kind is MonoidKind.C0_MIN:
            return check_c0_order_monoid(frame, monoid_kind)
        if monoid_kind is MonoidKind.C2_AFFINE_SCAN:
            return check_c2_affine_scan(frame, gain_mode=gain_mode)
        if monoid_kind is MonoidKind.C2_MATRIX_SCAN:
            return check_c2_matrix_scan(frame)
        if monoid_kind in (
            MonoidKind.C1_ONLINE_SOFTMAX,
            MonoidKind.C1_ONLINE_LSE,
            MonoidKind.C1_WELFORD,
        ):
            return check_c1_monoid(frame, monoid_kind)

    if kind in ("c2_affine_scan", "affine_scan", "c2_diag", "c2_scalar"):
        eff_gm = (
            ScanGainMode.DIAG
            if kind == "c2_diag"
            else (ScanGainMode.SCALAR if kind == "c2_scalar" else gain_mode)
        )
        return check_c2_affine_scan(frame, gain_mode=eff_gm)

    if kind in ("c2_matrix_scan", "matrix_scan"):
        return check_c2_matrix_scan(frame)

    if kind in ("c0_max", "c0_min", "argmax", "topk", "sample"):
        mk = MonoidKind.C0_MIN if kind == "c0_min" else MonoidKind.C0_MAX
        return check_c0_order_monoid(frame, mk)

    if kind in ("attention", "streaming_softmax", "online_softmax"):
        checked = check_c1_monoid(frame, MonoidKind.C1_ONLINE_SOFTMAX)
        if not frame.is_unit_gauge:
            raise BasisGaugeTypeError(
                f"{kind} requires Unit gauge across Q/K/V seam, got {frame.pretty()}",
                op=kind,
                expected="(Identity|FWHT64, Unit)",
                actual=frame.pretty(),
            )
        return checked

    if kind in ("rms_norm", "welford", "layer_norm"):
        checked = check_rms_norm(frame)
        if not scalar_norm_weight and not frame.is_identity_basis:
            raise BasisGaugeTypeError(
                f"{kind} with per-channel affine weight requires Identity basis "
                f"(H diag(gamma) H^T != diag(gamma)); got {frame.pretty()}",
                op=kind,
                expected="(Identity, Unit)",
                actual=frame.pretty(),
            )
        if kind == "welford":
            return check_c1_monoid(checked, MonoidKind.C1_WELFORD)
        return checked

    if kind in _NONLINEAR_COORD_OPS:
        if not frame.is_identity_basis:
            raise BasisGaugeTypeError(
                f"Nonlinear coordinate-wise op {kind!r} strictly requires Identity basis "
                f"(f(H x) != H f(x)); got {frame.pretty()}",
                op=kind,
                expected="(Identity, Unit)",
                actual=frame.pretty(),
            )
        if not frame.is_unit_gauge:
            raise BasisGaugeTypeError(
                f"Nonlinear op {kind!r} requires Unit gauge, got {frame.pretty()}",
                op=kind,
                expected="(Identity, Unit)",
                actual=frame.pretty(),
            )
        return frame

    if kind in _LINEAR_C0_OPS:
        if isinstance(frame.basis, RopeBasis):
            raise BasisGaugeTypeError(
                f"{kind} cannot absorb position-dependent {frame.basis.pretty()} into static weights",
                op=kind,
                expected="basis in {Identity, FWHT64}",
                actual=frame.pretty(),
            )
        return frame

    if kind == "transfer":
        if isinstance(frame.basis, RopeBasis):
            raise BasisGaugeTypeError(
                f"transfer cannot carry position-dependent {frame.basis.pretty()} on wire",
                op=kind,
                expected="basis in {Identity, FWHT64}" if wire_hadamard_legal else "Identity",
                actual=frame.pretty(),
            )
        if not wire_hadamard_legal and not frame.is_identity_basis:
            raise BasisGaugeTypeError(
                f"transfer marked non-homomorphic requires Identity basis, got {frame.pretty()}",
                op=kind,
                expected="(Identity, Unit)",
                actual=frame.pretty(),
            )
        return check_add(frame, frame, op_name=kind)

    if kind in ("add", "c0_add", "residual_add", "elementwise", "copy"):
        return check_add(frame, frame, op_name=kind)

    return frame


def _eff_dram_bytes_per_us(node: NodeArch) -> float:
    """Effective DRAM bandwidth in bytes per microsecond (``GB/s * eff * 1e3``)."""
    return max(1e-6, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency) * 1e3)


def _is_epilogue_fusible_transform(
    src_state: EdgeReprState,
    dst_state: EdgeReprState,
) -> bool:
    """True iff transforming ``src_state -> dst_state`` can execute register-only in an epilogue."""
    if src_state == dst_state:
        return True
    if src_state.basis != dst_state.basis:
        if isinstance(src_state.basis, RopeBasis) or isinstance(dst_state.basis, RopeBasis):
            return False
    return True


def _describe_seam_change(
    src_state: EdgeReprState,
    dst_state: EdgeReprState,
    *,
    fused: bool,
) -> str:
    prefix = "fused_epilogue" if fused else "materialized_seam"
    parts: list[str] = []
    if src_state.basis != dst_state.basis:
        if src_state.is_identity_basis and dst_state.is_fwht64:
            parts.append("enter_fwht64")
        elif src_state.is_fwht64 and dst_state.is_identity_basis:
            parts.append("exit_fwht64")
        else:
            parts.append("basis_cast")
    if src_state.gauge != dst_state.gauge:
        parts.append("gauge_scale")
    if (
        src_state.exec_codomain != dst_state.exec_codomain
        or src_state.codec_label != dst_state.codec_label
    ):
        parts.append(f"{src_state.exec_codomain}_to_{dst_state.exec_codomain}")
    if not parts:
        return "zero_copy_identity_seam"
    return f"{prefix}_{'_'.join(parts)}"


def estimate_seam_transition_us(
    src_state: EdgeReprState,
    dst_state: EdgeReprState,
    num_elems: int,
    node: NodeArch,
    *,
    producer_supports_fused_epilogue: bool = False,
    consumer_op_kind: str = "",
    consumer_gain_mode: ScanGainMode = ScanGainMode.SCALAR,
    consumer_monoid_kind: MonoidKind | None = None,
    consumer_scalar_norm_weight: bool = False,
    consumer_wire_hadamard_legal: bool = True,
) -> tuple[float, bool, str]:
    """Closed-form latency and fusion classification for a tensor seam transition.

    Args:
        src_state: Representation emitted by the producer op.
        dst_state: Representation required by the consumer op.
        num_elems: Number of logical tensor elements crossing the seam.
        node: Target ``NodeArch`` providing launch overhead and DRAM bandwidth.
        producer_supports_fused_epilogue: Whether the producer kernel can fuse
            basis rotation and/or quantization directly in its FP32 register
            epilogue (zero extra DRAM round-trip bytes).
        consumer_op_kind: Optional consumer op kind for fail-closed Phase-1
            ``Basis x Gauge`` legality verification via ``basis_gauge_types``.
        consumer_gain_mode: Gain mode for C2 affine scan legality checks.
        consumer_monoid_kind: Optional explicit ``MonoidKind`` for legality checks.
        consumer_scalar_norm_weight: Whether an RMSNorm consumer uses a scalar
            (basis-invariant) weight rather than a per-channel diagonal weight.

    Returns:
        Tuple ``(transition_us, fused, reason)``.

    Raises:
        BasisGaugeTypeError: If ``consumer_op_kind`` is provided and ``dst_state``
            violates Phase-1 ``Basis x Gauge`` soundness (e.g. ``FWHT64`` into
            ``C0_MAX`` or ``C2_DIAG``).
    """
    if consumer_op_kind:
        check_op_state_legality(
            consumer_op_kind,
            dst_state,
            gain_mode=consumer_gain_mode,
            monoid_kind=consumer_monoid_kind,
            scalar_norm_weight=consumer_scalar_norm_weight,
            wire_hadamard_legal=consumer_wire_hadamard_legal,
        )

    if src_state == dst_state:
        return (0.0, True, "zero_copy_identity_seam")

    n_elems = max(1, int(num_elems))
    eff_bw = _eff_dram_bytes_per_us(node)
    bytes_in = float(n_elems) * src_state.bytes_per_elem
    bytes_out = float(n_elems) * dst_state.bytes_per_elem
    dram_read_us = bytes_in / eff_bw

    if producer_supports_fused_epilogue and _is_epilogue_fusible_transform(
        src_state, dst_state
    ):
        fused_us = round(0.08 * dram_read_us, 4)
        return (
            fused_us,
            True,
            _describe_seam_change(src_state, dst_state, fused=True),
        )

    mat_us = round(float(node.launch_alpha_us) + (bytes_in + bytes_out) / eff_bw, 4)
    return (
        mat_us,
        False,
        _describe_seam_change(src_state, dst_state, fused=False),
    )


def _seam_materialized_bytes(
    src_state: EdgeReprState,
    dst_state: EdgeReprState,
    num_elems: int,
) -> int:
    if src_state == dst_state:
        return 0
    n_elems = max(1, int(num_elems))
    return int(round(float(n_elems) * (src_state.bytes_per_elem + dst_state.bytes_per_elem)))


# ============================================================================
# 3. MeshIRGraph Node Analysis & TileMonoidProgram Lifting
# ============================================================================

@dataclass(frozen=True)
class _NodeSpec:
    idx: int
    node_id: str
    op_kind: str
    batch: int
    m: int
    n: int
    k: int
    out_elems: int
    producer_supports_fused_epilogue: bool
    gain_mode: ScanGainMode
    monoid_kind: MonoidKind | None
    scalar_norm_weight: bool
    causal: bool
    d_k: int
    d_v: int
    kv_len: int
    attached_program: TileMonoidProgram | None
    attached_contract: TensorContract | None
    attached_softmax: StreamingSoftmaxContract | None
    w_is_had: bool = False
    w_is_fp8: bool = False
    w_is_i8: bool = False
    w_is_wcodec: bool = False
    w_is_f32: bool = False
    w_is_zero: bool = False
    weight_codec: Any = None
    in_is_f32: bool = False
    out_is_f32: bool = False
    is_aot_passthrough: bool = False
    wire_hadamard_legal: bool = True
    ir_node: IRNode | None = field(default=None, compare=False)


@dataclass(frozen=True)
class _DataEdge:
    src_idx: int
    dst_idx: int
    val_name: str
    num_elems: int


def _value_elems(val: IRValue | None) -> int:
    if val is None:
        return 0
    if val.shape:
        prod = 1
        for d in val.shape:
            prod *= max(1, int(d))
        return prod
    return max(0, int(val.nbytes) // 2)


def _contract_is_aot_only(ir_node: IRNode, ec: TensorContract) -> bool:
    ad, bd = ec.a_domain, ec.b_domain
    flav = ad.mma_flavor(bd) if (ad is not None and bd is not None) else "16@16_bf16"
    if flav in ("mixed_strata", "4@4_nvfp4", "8@8_fp8") or (
        ec.compute_atom == TensorAtom.FP8_E4M3 and len(ir_node.inputs) >= 4
    ):
        return True
    sym = bool(ec.sym_upper_mirror or ec.epilogue.sym_upper_mirror)
    m_i, n_i, k_i = int(ec.M), int(ec.N), int(ec.K)
    a_ok = (m_i <= 1 or int(ec.stride_a_m) == (1 if ec.trans_a else k_i)) and (
        k_i <= 1 or int(ec.stride_a_k) == (m_i if ec.trans_a else 1)
    )
    b_ok = (n_i <= 1 or int(ec.stride_b_n) == (k_i if ec.trans_b else 1)) and (
        k_i <= 1 or int(ec.stride_b_k) == (1 if ec.trans_b else n_i)
    )
    o_ok = (m_i <= 1 or int(ec.stride_o_m) == n_i) and (n_i <= 1 or int(ec.stride_o_n) == 1)
    b_ok_batch = int(ec.total_batch) <= 1 or (
        (not ec.batch_strides_a or int(ec.batch_strides_a[-1]) == m_i * k_i)
        and (not ec.batch_strides_b or int(ec.batch_strides_b[-1]) == n_i * k_i)
    )
    return sym or not (a_ok and b_ok and o_ok and b_ok_batch)


def _infer_op_kind(ir_node: IRNode) -> str:
    explicit = ir_node.attrs.get("op_kind")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    if ir_node.attrs.get("collective") or ir_node.attrs.get("transfer_edge"):
        return "transfer"
    if any(k in ir_node.attrs for k in ("pack_domain", "rmsnorm_pack_domain", "act_mul_pack_domain")):
        return "pack_domain"
    if "bias_add" in ir_node.attrs:
        return "bias_add"
    if "chunked_online_lse" in ir_node.attrs:
        return "lm_head_topk_ce_bwd"
    if "state_update" in ir_node.attrs:
        su_kind = str(getattr(ir_node.attrs["state_update"], "op_kind", "")).strip().lower()
        if su_kind == "adamw":
            return "opt_adamw"
        if su_kind in ("muon_ns", "muon_mom_prep"):
            return "opt_muon_ns"
    if "streaming_softmax" in ir_node.attrs or "streaming_softmax_splitkv" in ir_node.attrs:
        return "attention"
    if "dual_contract_act" in ir_node.attrs:
        return "gate_up_act"
    if "affine_scan" in ir_node.attrs or "scan_gain_mode" in ir_node.attrs:
        return "c2_affine_scan"
    if "matrix_scan" in ir_node.attrs:
        return "c2_matrix_scan"
    k = int(ir_node.kind)
    if k in (MG_OP_LINEAR_DX, MG_OP_LINEAR_DW):
        return _MG_OP_KIND_MAP[k]
    if "contract" in ir_node.attrs:
        ec = ir_node.attrs["contract"]
        if isinstance(ec, TensorContract) and _contract_is_aot_only(ir_node, ec):
            return "contract_aot"
        return "wcodec_linear" if ir_node.attrs.get("weight_codec") is not None else "linear"
    if k in _MG_OP_KIND_MAP:
        return _MG_OP_KIND_MAP[k]

    if "tile_program" in ir_node.attrs:
        tp = ir_node.attrs["tile_program"]
        tp_kind = str(getattr(tp, "kind", "")).strip().lower()
        tp_meta = dict(getattr(tp, "metadata", ()))
        if tp_kind == "transfer" or str(tp_meta.get("op_family", "")).strip().lower() == "transfer":
            return "transfer"
        if tp_kind == "streaming_softmax":
            return "attention"
        if tp_kind == "affine_scan":
            return "c2_affine_scan"
        if tp_kind == "matrix_scan":
            return "c2_matrix_scan"
        if tp_kind in ("gemm", "grouped_moe", "contract"):
            if (
                k in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH)
                or ir_node.attrs.get("weight_codec") is not None
            ):
                return "wcodec_linear"
            return "linear"
        if tp_kind in ("welford", "rms_norm"):
            return "rms_norm"
        if tp_kind == "pointwise":
            pw_op = str(dict(getattr(tp, "metadata", ())).get("op_kind", "")).strip().lower()
            if pw_op:
                return pw_op

    if k in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
        return "wcodec_linear"
    if k in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH):
        if ir_node.attrs.get("weight_codec") is not None:
            return "wcodec_linear"
        return "linear"
    if k in (MG_OP_MOE_GROUPED_WCODEC, MG_OP_MOE_GROUPED_WCODEC_PUBLISH):
        return "moe"
    if k in (MG_OP_RMS_NORM, MG_OP_MP_NORM, MG_OP_LOOP_GATE_NORM):
        return "rms_norm"
    if k == MG_OP_GATE_UP_ACT:
        return "gate_up_act"
    if k in (
        MG_OP_KV_SDPA_DECODE,
        MG_OP_PAGED_MIXED_ATTENTION,
        MG_OP_INKLING2_DENSE_ATTN_FWD,
        MG_OP_INKLING2_SPLIT_ATTN_FWD,
    ):
        return "attention"
    if k == MG_OP_VOCAB_ARGMAX:
        return "c0_max"
    if k == MG_OP_RECURRENT_CARRY_STEP:
        return "c2_affine_scan"
    if k == MG_OP_ELEMENTWISE:
        ew = int(ir_node.u[1]) if len(ir_node.u) > 1 else 0
        return _EW_SUB_TO_KIND.get(ew, "elementwise_nonlin")
    if k == MG_OP_AIR_KERNEL:
        return "elementwise"
    return "elementwise"


def _weight_codec_is_hadamard(wc: Any) -> bool:
    if wc is None:
        return False
    unwrap = getattr(wc, "unwrap_transforms", None)
    if callable(unwrap):
        unw = unwrap()
        for basis in getattr(unw, "ortho_bases", ()):
            if basis == RAD_FWHT64_BASIS or bool(getattr(basis, "is_hadamard", False)):
                return True
    inner_basis = getattr(wc, "basis", None)
    if inner_basis is not None and (
        inner_basis == RAD_FWHT64_BASIS or bool(getattr(inner_basis, "is_hadamard", False))
    ):
        return True
    return False


def _inspect_weight_repr(
    ir_node: IRNode,
    values: Mapping[str, IRValue],
    ec_obj: TensorContract | None,
) -> tuple[bool, bool, bool, bool, bool, bool, Any]:
    """Return ``(w_is_had, w_is_fp8, w_is_i8, w_is_wcodec, w_is_f32, w_is_zero, weight_codec)``."""
    w_val: IRValue | None = None
    if len(ir_node.inputs) > 1 and ir_node.inputs[1] is not None:
        w_val = values.get(ir_node.inputs[1])
    if w_val is None:
        for inp in ir_node.inputs:
            if inp is not None and _is_weight_value(values.get(inp)):
                w_val = values[inp]
                break

    wc = ir_node.attrs.get("weight_codec")
    if wc is None and int(ir_node.kind) in (
        MG_OP_WCODEC_LINEAR,
        MG_OP_WCODEC_LINEAR_PUBLISH,
        MG_OP_MOE_GROUPED_WCODEC,
    ):
        wc = ir_node.attrs.get("codec_expr")

    w_basis = getattr(w_val, "basis", None) if w_val is not None else None
    w_sc = getattr(w_val, "storage_codec", None) if w_val is not None else None
    w_ce = getattr(w_val, "codec_expr", None) if w_val is not None else None
    w_is_zero = bool(
        w_sc == StorageCodec.ZERO
        or _is_zero_codec_expr(wc if isinstance(wc, CodecExpr) else None)
        or _is_zero_codec_expr(w_ce if isinstance(w_ce, CodecExpr) else None)
    )
    if w_is_zero:
        return False, False, False, True, False, True, (wc if wc is not None else ATOM_ZERO)

    w_is_had = bool(
        (w_val is not None and getattr(w_val, "in_hadamard_basis", False))
        or (w_basis is not None and (w_basis == RAD_FWHT64_BASIS or bool(getattr(w_basis, "is_hadamard", False))))
        or bool(ir_node.attrs.get("in_hadamard_basis", False))
        or _weight_codec_is_hadamard(wc)
        or (w_sc in _HADAMARD_STORAGE_CODECS)
        or (
            ec_obj is not None
            and ec_obj.b_domain is not None
            and any(getattr(s, "basis", "id") == "fwht64" for s in ec_obj.b_domain.strata)
        )
    )
    w_is_fp8 = bool(
        ir_node.attrs.get("fp8_scales") is not None
        or (w_sc == StorageCodec.MXFP8)
        or (
            ec_obj is not None
            and (
                ec_obj.compute_atom == TensorAtom.FP8_E4M3
                or (
                    ec_obj.b_domain is not None
                    and ec_obj.b_domain.primary_atom == TensorAtom.FP8_E4M3
                )
            )
        )
    )
    w_is_i8 = bool(
        (w_sc == StorageCodec.HAD_INT8)
        or (
            ec_obj is not None
            and (
                ec_obj.compute_atom == TensorAtom.INT8_SYM
                or (
                    ec_obj.b_domain is not None
                    and ec_obj.b_domain.primary_atom == TensorAtom.INT8_SYM
                )
            )
        )
    )
    w_is_wcodec = bool(
        int(ir_node.kind)
        in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC)
        or wc is not None
        or (
            w_sc is not None
            and w_sc
            not in (
                StorageCodec.BF16,
                StorageCodec.STREAM_LUT_I8,
                StorageCodec.MXFP8,
                StorageCodec.HAD_INT8,
            )
        )
    )
    w_is_f32 = bool(
        w_val is not None
        and int(w_val.mg_dtype) == 2
        and not w_is_fp8
        and not w_is_i8
        and not w_is_wcodec
    )
    return w_is_had, w_is_fp8, w_is_i8, w_is_wcodec, w_is_f32, False, wc


def _infer_scan_gain_mode(ir_node: IRNode, op_kind: str) -> ScanGainMode:
    if op_kind == "c2_diag":
        return ScanGainMode.DIAG
    if op_kind == "c2_scalar":
        return ScanGainMode.SCALAR
    if op_kind in ("c2_matrix_scan", "matrix_scan"):
        return ScanGainMode.MATRIX_WY
    af = ir_node.attrs.get("affine_scan")
    if isinstance(af, Mapping):
        if "is_block_scalar_gain" in af:
            return ScanGainMode.SCALAR if bool(af["is_block_scalar_gain"]) else ScanGainMode.DIAG
        if af.get("gain_mode") is not None:
            return parse_scan_gain_mode(af["gain_mode"])
    raw = ir_node.attrs.get("scan_gain_mode", ir_node.attrs.get("gain_mode"))
    if raw is not None:
        return parse_scan_gain_mode(raw)
    if "is_block_scalar_gain" in ir_node.attrs:
        return (
            ScanGainMode.SCALAR
            if bool(ir_node.attrs["is_block_scalar_gain"])
            else ScanGainMode.DIAG
        )
    tp = ir_node.attrs.get("tile_program")
    if isinstance(tp, TileMonoidProgram):
        if tp.monoid.combine_kind == "matrix_scan":
            return ScanGainMode.MATRIX_WY
        return (
            ScanGainMode.SCALAR
            if bool(tp.monoid.is_block_scalar_gain)
            else ScanGainMode.DIAG
        )
    return ScanGainMode.DIAG


def _c2_data_input(ir_node: IRNode, values: Mapping[str, IRValue]) -> IRValue | None:
    """Return the primary data input (``B_input``) for a C2 affine scan node."""
    v0 = values.get(ir_node.inputs[0]) if (ir_node.inputs and ir_node.inputs[0] is not None) else None
    v1 = values.get(ir_node.inputs[1]) if (len(ir_node.inputs) > 1 and ir_node.inputs[1] is not None) else None
    if v1 is not None and not _is_weight_value(v1) and (
        v0 is None
        or (v0.shape and v1.shape and int(v1.shape[-1]) >= int(v0.shape[-1]))
        or (int(v0.mg_dtype) == 2 and int(v1.mg_dtype) != 2)
    ):
        return v1
    return v0 if v0 is not None else v1


def _infer_node_spec(
    idx: int,
    ir_node: IRNode,
    values: Mapping[str, IRValue],
) -> _NodeSpec:
    op_kind = _infer_op_kind(ir_node)
    raw_name = ir_node.attrs.get("node_id", ir_node.attrs.get("name"))
    node_id = str(raw_name) if raw_name else f"n{idx}_{op_kind}"

    attached_tp = ir_node.attrs.get("tile_program")
    tp_obj: TileMonoidProgram | None = (
        attached_tp if isinstance(attached_tp, TileMonoidProgram) else None
    )
    attached_ec = ir_node.attrs.get("contract")
    ec_obj: TensorContract | None = (
        attached_ec if isinstance(attached_ec, TensorContract) else None
    )
    attached_sc = ir_node.attrs.get("streaming_softmax")
    sc_obj: StreamingSoftmaxContract | None = (
        attached_sc if isinstance(attached_sc, StreamingSoftmaxContract) else None
    )

    first_in = (
        _c2_data_input(ir_node, values)
        if op_kind in _C2_SCAN_OPS
        else next(
            (values[nm] for nm in ir_node.inputs if nm is not None and nm in values),
            None,
        )
    )
    first_out = next(
        (values[nm] for nm in ir_node.outputs if nm is not None and nm in values),
        None,
    )

    # Infer canonical (B, M, N, K) dimensions
    batch = int(ir_node.attrs.get("B", ir_node.attrs.get("batch", 1)))
    m_dim = int(ir_node.attrs.get("M", ir_node.attrs.get("seq_len", 0)))
    n_dim = int(ir_node.attrs.get("N", ir_node.attrs.get("d_state", 0)))
    k_dim = int(ir_node.attrs.get("K", 0))
    d_k = int(ir_node.attrs.get("D_k", ir_node.attrs.get("head_dim", 128)))
    d_v = int(ir_node.attrs.get("D_v", d_k))
    kv_len = int(ir_node.attrs.get("KV_len", ir_node.attrs.get("kv_len", 0)))
    causal = bool(ir_node.attrs.get("causal", True))

    if ec_obj is not None:
        batch = max(1, int(ec_obj.total_batch))
        m_dim = max(1, int(ec_obj.M))
        n_dim = max(1, int(ec_obj.N))
        k_dim = max(1, int(ec_obj.K))
    elif sc_obj is not None:
        batch = max(1, int(sc_obj.total_batch))
        m_dim = max(1, int(sc_obj.Q_len))
        kv_len = max(1, int(sc_obj.KV_len))
        d_k = max(1, int(sc_obj.D_k))
        d_v = max(1, int(sc_obj.D_v))
        n_dim = d_v
        k_dim = kv_len
        causal = bool(sc_obj.causal)
    elif tp_obj is not None:
        batch = max(1, int(tp_obj.batch))
        m_dim = max(1, int(tp_obj.m))
        n_dim = max(1, int(tp_obj.n))
        k_dim = max(1, int(tp_obj.k))
        meta = dict(tp_obj.metadata)
        if "D_k" in meta:
            d_k = max(1, int(meta["D_k"]))
        if "D_v" in meta:
            d_v = max(1, int(meta["D_v"]))
        if tp_obj.kind == "streaming_softmax":
            kv_len = max(1, int(tp_obj.k))
    else:
        in_shape = first_in.shape if first_in is not None else ()
        out_shape = first_out.shape if first_out is not None else ()
        if op_kind in ("c2_affine_scan", "affine_scan", "c2_diag", "c2_scalar"):
            if len(in_shape) >= 3:
                batch = max(1, int(math.prod(in_shape[:-2])))
                m_dim = m_dim or int(in_shape[-2])
                n_dim = n_dim or int(in_shape[-1])
            elif len(in_shape) == 2:
                m_dim = m_dim or int(in_shape[0])
                n_dim = n_dim or int(in_shape[1])
            k_dim = m_dim
        elif op_kind in ("attention", "streaming_softmax", "online_softmax"):
            if len(out_shape) >= 3:
                batch = max(1, int(math.prod(out_shape[:-2])))
                m_dim = m_dim or int(out_shape[-2])
                d_v = int(out_shape[-1])
                d_k = d_v
            elif len(out_shape) == 2:
                m_dim = m_dim or int(out_shape[0])
                hidden = int(out_shape[1])
                if d_k > 0 and hidden >= d_k and (hidden % d_k) == 0:
                    batch = max(batch, hidden // d_k)
                    d_v = d_k
                else:
                    d_k = hidden
                    d_v = hidden
            kv_len = kv_len or m_dim or 512
            n_dim = d_v
            k_dim = kv_len
        elif op_kind in ("linear_dx", "linear_dw"):
            if len(ir_node.u) >= 3 and int(ir_node.u[0]) > 0 and int(ir_node.u[1]) > 0 and int(ir_node.u[2]) > 0:
                m_dim, n_dim, k_dim = int(ir_node.u[0]), int(ir_node.u[1]), int(ir_node.u[2])
            elif op_kind == "linear_dw":
                if len(out_shape) >= 2:
                    m_dim, n_dim = m_dim or int(out_shape[-2]), n_dim or int(out_shape[-1])
                if len(in_shape) >= 2:
                    k_dim, m_dim = k_dim or int(math.prod(in_shape[:-1])), m_dim or int(in_shape[-1])
            else:
                if len(in_shape) >= 2:
                    m_dim, k_dim = m_dim or int(math.prod(in_shape[:-1])), k_dim or int(in_shape[-1])
                if len(out_shape) >= 2:
                    n_dim = n_dim or int(out_shape[-1])
        else:
            if len(in_shape) >= 2:
                if len(in_shape) >= 3 and op_kind not in ("linear", "gemm", "wcodec_linear", "moe"):
                    batch = max(1, int(math.prod(in_shape[:-2])))
                    m_dim = m_dim or int(in_shape[-2])
                else:
                    m_dim = m_dim or int(math.prod(in_shape[:-1]))
                k_dim = k_dim or int(in_shape[-1])
            if len(out_shape) >= 2:
                n_dim = n_dim or int(out_shape[-1])
                if m_dim <= 0:
                    m_dim = int(math.prod(out_shape[:-1]))

    batch = max(1, batch)
    m_dim = max(1, m_dim or 64)
    k_dim = max(1, k_dim or n_dim or 256)
    n_dim = max(1, n_dim or k_dim)
    if op_kind in ("attention", "streaming_softmax", "online_softmax"):
        kv_len = max(1, kv_len or m_dim)

    out_elems = _value_elems(first_out)
    if out_elems <= 0:
        out_elems = batch * m_dim * n_dim

    gain_mode = _infer_scan_gain_mode(ir_node, op_kind)
    raw_mk = ir_node.attrs.get("monoid_kind")
    monoid_kind: MonoidKind | None = None
    if isinstance(raw_mk, MonoidKind):
        monoid_kind = raw_mk

    epilogue_flag = ir_node.attrs.get("producer_supports_fused_epilogue")
    is_aot = op_kind in _AOT_PASSTHROUGH_OPS
    if isinstance(epilogue_flag, bool):
        supports_ep = epilogue_flag
    elif is_aot:
        supports_ep = False
    else:
        supports_ep = op_kind in _EPILOGUE_CAPABLE_OPS

    scalar_norm = bool(ir_node.attrs.get("scalar_norm_weight", False))
    w_is_had, w_is_fp8, w_is_i8, w_is_wcodec, w_is_f32, w_is_zero, weight_codec = (
        _inspect_weight_repr(ir_node, values, ec_obj)
        if op_kind in _LINEAR_C0_OPS
        else (False, False, False, False, False, False, None)
    )
    in_is_f32 = bool(
        (first_in is not None and int(first_in.mg_dtype) == 2)
        or (first_in is None and int(ir_node.mg_dtype) == 2)
    )
    out_is_f32 = bool(
        (first_out is not None and int(first_out.mg_dtype) == 2)
        or (first_out is None and int(ir_node.mg_dtype) == 2)
    )
    if "egraph_wire_hadamard_legal" in ir_node.attrs:
        wire_had_legal = bool(ir_node.attrs["egraph_wire_hadamard_legal"])
    else:
        raw_mk_str = str(ir_node.attrs.get("monoid_kind", ir_node.attrs.get("monoid", ""))).strip().lower()
        wire_had_legal = not (
            monoid_kind in (MonoidKind.C0_MAX, MonoidKind.C0_MIN)
            or raw_mk_str in ("c0_max", "c0_min", "max", "min")
        )

    return _NodeSpec(
        idx=idx,
        node_id=node_id,
        op_kind=op_kind,
        batch=batch,
        m=m_dim,
        n=n_dim,
        k=k_dim,
        out_elems=out_elems,
        producer_supports_fused_epilogue=supports_ep,
        gain_mode=gain_mode,
        monoid_kind=monoid_kind,
        scalar_norm_weight=scalar_norm,
        causal=causal,
        d_k=d_k,
        d_v=d_v,
        kv_len=kv_len,
        attached_program=tp_obj,
        attached_contract=ec_obj,
        attached_softmax=sc_obj,
        w_is_had=w_is_had,
        w_is_fp8=w_is_fp8,
        w_is_i8=w_is_i8,
        w_is_wcodec=w_is_wcodec,
        w_is_f32=w_is_f32,
        w_is_zero=w_is_zero,
        weight_codec=weight_codec,
        in_is_f32=in_is_f32,
        out_is_f32=out_is_f32,
        is_aot_passthrough=is_aot,
        wire_hadamard_legal=wire_had_legal,
        ir_node=ir_node,
    )


def _solve_program_and_plan(
    prog: TileMonoidProgram,
    node: NodeArch,
) -> tuple[TileMonoidProgram, ParetoTilePlan]:
    """Run ``pass_elaborate_multi_stratum_domains`` + ``pass_select_pareto_tile_plans``."""
    elab = pass_elaborate_multi_stratum_domains(prog, node)
    if not hasattr(elab, "dual_view_morphism"):
        object.__setattr__(elab, "dual_view_morphism", elab.dual_view_kv)
    solved = pass_select_pareto_tile_plans(elab, node)
    if solved.selected_plan is None:
        raise RuntimeError(
            f"pass_select_pareto_tile_plans returned no plan for {prog.name!r} on {node.sku_id!r}"
        )
    return solved, solved.selected_plan


def _select_pareto_plan_safe(
    prog: TileMonoidProgram,
    node: NodeArch,
) -> ParetoTilePlan:
    return _solve_program_and_plan(prog, node)[1]


def _build_vector_tile_program(
    name: str,
    batch: int,
    m: int,
    n: int,
    in_atom: TensorAtom,
    out_atom: TensorAtom,
    expr_kind: str,
) -> TileMonoidProgram:
    """Construct a lightweight vector ``TileMonoidProgram`` for elementwise/SwiGLU/order ops."""
    in_dom = MixedTensorDomain.uniform(n, in_atom)
    out_dom = MixedTensorDomain.uniform(n, out_atom)
    in_elem_b = 4 if in_atom is TensorAtom.FP32 else (2 if in_atom is TensorAtom.BF16 else 1)
    out_elem_b = 4 if out_atom is TensorAtom.FP32 else (2 if out_atom is TensorAtom.BF16 else 1)
    t_in = TensorType(
        "X",
        (batch, m, n),
        in_dom,
        LayoutMorphism((batch, m, n), row_major_strides((batch, m, n)), elem_bytes=in_elem_b),
    )
    t_out = TensorType(
        "Y",
        (batch, m, n),
        out_dom,
        LayoutMorphism((batch, m, n), row_major_strides((batch, m, n)), elem_bytes=out_elem_b),
    )
    step = MapCoordNode(
        name=f"{name}_map",
        src_name="X",
        coord_vars=("row_idx", "col_idx"),
        expr_kind=expr_kind,
        guard=AffineGuard.bounds(n),
    )
    fold = MonoidFoldNode(
        name=f"{name}_fold",
        axis="col_blk",
        domain_extent=n,
        tile_size=min(64, max(1, n)),
        monoid=sum_monoid(m, n),
        body=(step,),
    )
    ep = EpilogueNode(
        name=f"{name}_ep",
        inputs=("acc",),
        expr_kind="linear_epilogue",
        out_type=t_out,
    )
    return TileMonoidProgram(
        name=name,
        kind="vector",
        batch=batch,
        m=m,
        n=n,
        k=n,
        inputs=(t_in,),
        fold=fold,
        epilogue=ep,
    )


def _rms_epilogue_and_atom(
    out_state: EdgeReprState,
    epilogue_ops: tuple[str, ...],
) -> tuple[tuple[str, ...], TensorAtom]:
    ep_k = tuple(str(e).strip().lower() for e in epilogue_ops if str(e).strip())
    oc = _codomain_key(out_state)
    if "quant_i8" in ep_k or oc in _QUANT_I8_KEYS:
        return (ep_k if "quant_i8" in ep_k else (*ep_k, "quant_i8"), TensorAtom.INT8_SYM)
    if "quant_fp8" in ep_k or oc in _QUANT_FP8_KEYS:
        return (ep_k if "quant_fp8" in ep_k else (*ep_k, "quant_fp8"), TensorAtom.FP8_E4M3)
    return ep_k, out_state.tensor_atom


def _can_reuse_attached_program(
    spec: _NodeSpec,
    in_state: EdgeReprState,
    out_state: EdgeReprState,
    epilogue_ops: tuple[str, ...] = (),
) -> bool:
    """True when ``spec.attached_program`` matches op family, codomain, basis, and epilogue."""
    tp = spec.attached_program
    if tp is None:
        return False
    kind = spec.op_kind
    tp_kind = str(tp.kind).strip().lower()
    tp_meta = dict(tp.metadata)
    tp_fam = str(tp_meta.get("op_family", "")).strip().lower()
    if kind in _LINEAR_C0_OPS:
        if tp_kind not in ("gemm", "grouped_moe", "contract") and tp_fam not in ("gemm", "gate_up_act", "moe"):
            return False
        if kind == "linear_dx" and (bool(tp_meta.get("trans_a", False)) or bool(tp_meta.get("trans_b", True))):
            return False
        if kind == "linear_dw" and (not bool(tp_meta.get("trans_a", False)) or bool(tp_meta.get("trans_b", True))):
            return False
    elif kind in _ATTN_OPS:
        if tp_kind not in ("streaming_softmax", "paged_attention") and tp_fam != "attention":
            return False
    elif kind in _C2_SCAN_OPS:
        if tp_kind != "affine_scan" or bool(tp.monoid.is_block_scalar_gain) != (spec.gain_mode is ScanGainMode.SCALAR):
            return False
    elif kind in ("c2_matrix_scan", "matrix_scan"):
        if tp_kind != "matrix_scan":
            return False
    elif kind == "rms_norm":
        if tp_kind != "rms_norm":
            return False
    elif kind in ("welford", "layer_norm"):
        if tp_kind not in ("rms_norm", "welford") and tp_fam != "rms_norm":
            return False
    elif kind == "rope":
        if tp_kind != "rope":
            return False
    elif kind in _POINTWISE_LIFT_OPS:
        if tp_kind != "pointwise":
            return False
    elif kind == "transfer":
        if tp_kind != "transfer" and tp_fam != "transfer":
            return False
    if tp.weight_codec != spec.weight_codec:
        return False
    want_ep, want_out_atom = (
        _rms_epilogue_and_atom(out_state, epilogue_ops)
        if kind == "rms_norm"
        else (tuple(str(e).strip().lower() for e in epilogue_ops if str(e).strip()), out_state.tensor_atom)
    )
    tp_ep = tuple(str(e).strip().lower() for e in tp_meta.get("epilogue_op_kinds", ()) if str(e).strip())
    if (kind == "rms_norm" or want_ep) and tp_ep != want_ep:
        return False
    check_basis = kind in _LINEAR_C0_OPS or kind in _ATTN_OPS
    want_in_b = "fwht64" if in_state.is_fwht64 else "id"
    want_out_b = "fwht64" if out_state.is_fwht64 else "id"
    if tp.inputs:
        in_dom = tp.inputs[1 if (tp_kind == "affine_scan" and len(tp.inputs) >= 2) else 0].domain
        if in_dom.primary_atom != in_state.tensor_atom:
            return False
        if check_basis and not all(getattr(s, "basis", "id") == want_in_b for s in in_dom.strata):
            return False
    if tp.epilogue.out_type is not None:
        out_dom = tp.epilogue.out_type.domain
        if out_dom.primary_atom != want_out_atom:
            return False
        if check_basis and not all(getattr(s, "basis", "id") == want_out_b for s in out_dom.strata):
            return False
    return True


def _build_tile_program_for_node(
    spec: _NodeSpec,
    in_state: EdgeReprState,
    out_state: EdgeReprState,
    epilogue_ops: tuple[str, ...] = (),
) -> TileMonoidProgram:
    """Lift a ``_NodeSpec`` at candidate ``(in_state, out_state)`` into a ``TileMonoidProgram``."""
    if spec.attached_program is not None and _can_reuse_attached_program(
        spec, in_state, out_state, epilogue_ops=epilogue_ops
    ):
        return spec.attached_program
    in_atom = in_state.tensor_atom
    out_atom = out_state.tensor_atom
    kind = spec.op_kind
    attrs = spec.ir_node.attrs if spec.ir_node is not None else {}

    if kind in _LINEAR_C0_OPS:
        in_b = "fwht64" if in_state.is_fwht64 else "id"
        a_dom = MixedTensorDomain.uniform(spec.k, in_atom, basis=in_b)
        out_dom = MixedTensorDomain.uniform(spec.n, out_atom, basis="fwht64" if out_state.is_fwht64 else "id")
        if kind == "linear_dx":
            ta, tb = False, False
        elif kind == "linear_dw":
            ta, tb = True, False
        elif spec.attached_contract is not None:
            ta, tb = bool(spec.attached_contract.trans_a), bool(spec.attached_contract.trans_b)
        else:
            ta, tb = False, True
        a_shape = ((spec.batch, spec.k, spec.m) if ta else (spec.batch, spec.m, spec.k)) if spec.batch > 1 else ((spec.k, spec.m) if ta else (spec.m, spec.k))
        b_shape = ((spec.batch, spec.n, spec.k) if tb else (spec.batch, spec.k, spec.n)) if spec.batch > 1 else ((spec.n, spec.k) if tb else (spec.k, spec.n))
        ec = dc_replace(
            TensorContract.from_matmul(a_shape, b_shape, trans_a=ta, trans_b=tb, a_domain=a_dom, b_domain=a_dom),
            trans_a=ta, trans_b=tb,
        )
        prog = lift_contract_to_tile_ir(ec, out_domain=out_dom)
        return dc_replace(prog, weight_codec=spec.weight_codec) if spec.weight_codec is not None else prog

    if kind in ("attention", "streaming_softmax", "online_softmax"):
        in_b = "fwht64" if in_state.is_fwht64 else "id"
        q_dom = MixedTensorDomain.uniform(spec.d_k, in_atom, basis=in_b)
        v_dom = MixedTensorDomain.uniform(spec.d_v, in_atom, basis=in_b)
        if spec.attached_softmax is not None:
            sc = dc_replace(spec.attached_softmax, q_domain=q_dom, k_domain=q_dom, v_domain=v_dom)
        else:
            sc = StreamingSoftmaxContract(
                batch_dims=(spec.batch,), batch_strides_q=(spec.m * spec.d_k,),
                batch_strides_k=(spec.kv_len * spec.d_k,), batch_strides_v=(spec.kv_len * spec.d_v,),
                batch_strides_o=(spec.m * spec.d_v,), Q_len=spec.m, KV_len=spec.kv_len,
                D_k=spec.d_k, D_v=spec.d_v, stride_q_m=spec.d_k, stride_q_d=1,
                stride_k_l=spec.d_k, stride_k_d=1, stride_v_l=spec.d_v, stride_v_d=1,
                stride_o_m=spec.d_v, stride_o_d=1, causal=spec.causal,
                q_domain=q_dom, k_domain=q_dom, v_domain=v_dom,
            )
        return lift_streaming_softmax_to_tile_ir(sc)

    if kind in _C2_SCAN_OPS:
        af = attrs.get("affine_scan")
        scan_dir = str(
            (af.get("direction") if isinstance(af, Mapping) else None)
            or attrs.get("scan_direction", attrs.get("direction", "forward"))
        ).strip().lower()
        return lift_affine_scan_to_tile_ir(
            spec.batch, spec.m, spec.n,
            is_block_scalar_gain=(spec.gain_mode is ScanGainMode.SCALAR),
            direction=scan_dir if scan_dir in ("forward", "reverse") else "forward",
            atom=in_atom, name=spec.node_id,
        )

    if kind in ("c2_matrix_scan", "matrix_scan"):
        return lift_matrix_scan_to_tile_ir(
            spec.batch, spec.m, spec.d_k, spec.d_v, atom=in_atom, name=spec.node_id,
        )

    if kind == "rms_norm":
        ep_k, rms_out_a = _rms_epilogue_and_atom(out_state, epilogue_ops)
        f0 = float(spec.ir_node.f[0]) if (spec.ir_node is not None and spec.ir_node.f) else 0.0
        eps = f0 if f0 > 0.0 else float(attrs.get("eps", 1e-6))
        ep_nodes = tuple(EpilogueNode(f"ep_{i}", ("Y",), ek) for i, ek in enumerate(ep_k))
        return lift_rms_norm_to_tile_ir(
            spec.batch * spec.m, spec.k, eps=eps,
            gemma_offset=bool(attrs.get("gemma_offset", False)),
            in_atom=in_atom, out_atom=rms_out_a, epilogue_ops=ep_nodes, name=spec.node_id,
        )

    if kind in ("welford", "layer_norm"):
        return lift_welford_to_tile_ir(
            spec.batch, spec.m, spec.k, atom=in_atom, name=spec.node_id,
        )

    if kind == "rope":
        nh_r = int(attrs.get("num_heads", attrs.get("num_q_heads", 0))) or 1
        rows_r = int(attrs.get("rows", 0)) or (spec.m if nh_r > 1 else spec.batch * spec.m)
        hd_r = int(attrs.get("head_dim", 0)) or spec.n
        inv_r = bool(attrs.get("inverse", attrs.get("rope_inverse", False)))
        return lift_rope_to_tile_ir(rows_r, nh_r, hd_r, inverse=inv_r, atom=in_atom, name=spec.node_id)

    if kind in _POINTWISE_LIFT_OPS:
        pw_op = (
            "add" if kind in ("elementwise", "pointwise", "c0_add", "residual_add", "bias_add")
            else ("copy" if kind == "zero_f32" else kind)
        )
        r_pw, c_pw = max(1, spec.batch * spec.m), max(1, spec.n)
        f_v = spec.ir_node.f if spec.ir_node is not None else ()
        alpha = float(f_v[0]) if len(f_v) > 0 else float(attrs.get("alpha", 1.0))
        if alpha == 0.0 and pw_op not in ("scale", "add_scale", "res_scale"):
            alpha = 1.0
        beta = float(f_v[1]) if len(f_v) > 1 else float(attrs.get("beta", 0.0))
        ep_nodes = tuple(EpilogueNode(f"ep_{i}", ("Z",), ek) for i, ek in enumerate(epilogue_ops))
        return lift_pointwise_to_tile_ir(
            max(1, spec.out_elems or (r_pw * c_pw)), pw_op, rows=r_pw, cols=c_pw,
            in_atom=in_atom, out_atom=out_atom, alpha=alpha, beta=beta,
            epilogue_ops=ep_nodes, name=spec.node_id,
        )

    return _build_vector_tile_program(
        spec.node_id, spec.batch, spec.m, spec.n, in_atom, out_atom, expr_kind=kind,
    )


def _probe_live_mesh0_link_caps() -> tuple[float, float] | None:
    try:
        from .bridge import probe_live_mesh0_stat
        stat = probe_live_mesh0_stat()
    except Exception:
        return None
    if not isinstance(stat, Mapping) or not stat.get("up"):
        return None
    m = stat.get("map")
    pair_bw: dict[tuple[int, int], float] = {}
    max_lat = 0.0
    if isinstance(m, Mapping):
        for e in (m.get("links") or ()):
            if not isinstance(e, Sequence) or isinstance(e, (str, bytes)) or len(e) < 3:
                continue
            bps = float(e[2]) if e[2] is not None else 0.0
            if bps <= 0.0:
                continue
            tr = str(e[3]) if (len(e) >= 4 and e[3] is not None) else "ibv"
            prof = resolve_transport_profile(bps, tr)
            pair = (min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1])))
            pair_bw[pair] = pair_bw.get(pair, 0.0) + float(prof.rate_gbs)
            max_lat = max(max_lat, float(prof.eff_hop_alpha_us))
    if pair_bw:
        return (min(pair_bw.values()), max_lat)
    peer_rates: list[float] = []
    for pr in (stat.get("peers") or ()):
        if not isinstance(pr, Mapping):
            continue
        bw = pr.get("bandwidth")
        if bw is not None and float(bw) > 0.0:
            prof = resolve_transport_profile(float(bw), str(pr.get("transport") or "ibv"))
            peer_rates.append(float(prof.rate_gbs))
            max_lat = max(max_lat, float(prof.eff_hop_alpha_us))
    if peer_rates:
        return (min(peer_rates), max_lat)
    return None


def _evaluate_node_choice(
    spec: _NodeSpec,
    in_state: EdgeReprState,
    out_state: EdgeReprState,
    node: NodeArch,
    plan_cache: dict[tuple[int, TensorAtom, TensorAtom], ParetoTilePlan],
    *,
    cluster: ClusterGraph | None = None,
    fabric: Any = None,
    dma_caps: DmaDriverCaps | None = None,
    transport_profile: TransportProfile | None = None,
    link_bw_hint_gbs: float | None = None,
) -> tuple[OpNodeLoweringChoice, float]:
    """Evaluate exact node latency and fused epilogue pack cost for ``(in_state, out_state)``."""
    if spec.op_kind == "transfer":
        eff_caps = (
            dma_caps
            if dma_caps is not None
            else (
                DmaDriverCaps.from_transport_profile(transport_profile)
                if transport_profile is not None
                else DmaDriverCaps.from_live_mesh0()
            )
        )
        if cluster is not None and cluster.world_size > 1:
            link_bw_gbs = max(0.1, float(cluster.topology.bottleneck_rate_gbs(cluster.node_ids)))
            link_lat_us = max(
                float(cluster.subgroup_diameter_us(cluster.node_ids)),
                float(eff_caps.hop_alpha_us),
            )
        elif fabric is not None and getattr(fabric, "links", None):
            all_links = tuple(fabric.links)
            inter = [lk for lk in all_links if not getattr(lk, "is_intra_node", False)]
            active = inter if inter else list(all_links)
            link_bws = [
                float(lk.effective_bw_gbs()) if callable(getattr(lk, "effective_bw_gbs", None)) else float(getattr(lk, "rate_gbs", 0.0))
                for lk in active
            ]
            pos_bws = [b for b in link_bws if b > 0.0]
            if not pos_bws:
                raise ValueError(f"Fabric has no positive-bandwidth links for transfer {spec.node_id!r}")
            link_bw_gbs = max(0.1, min(pos_bws))
            link_lat_us = max(
                max((float(getattr(lk, "latency_us", 0.0)) for lk in active), default=0.0),
                float(eff_caps.hop_alpha_us),
            )
        elif transport_profile is not None and float(transport_profile.rate_gbs) > 0.0:
            link_bw_gbs = max(0.1, float(transport_profile.rate_gbs))
            link_lat_us = max(float(transport_profile.eff_hop_alpha_us), float(eff_caps.hop_alpha_us))
        elif link_bw_hint_gbs is not None and float(link_bw_hint_gbs) > 0.0:
            link_bw_gbs = max(0.1, float(link_bw_hint_gbs))
            link_lat_us = float(eff_caps.hop_alpha_us)
        elif node.inter_die_links:
            link_bw_gbs = max(0.1, float(node.inter_die_bw_gbs))
            link_lat_us = max(float(lk.latency_us) for lk in node.inter_die_links)
        else:
            live_caps = _probe_live_mesh0_link_caps()
            if live_caps is None:
                raise ValueError(
                    f"Cannot resolve transfer link bandwidth for {spec.node_id!r} on {node.sku_id!r}: "
                    "pass cluster, resolved_fabric, transport_profile, or run on a live /mesh0 fabric"
                )
            link_bw_gbs = max(0.1, float(live_caps[0]))
            link_lat_us = max(float(live_caps[1]), float(eff_caps.hop_alpha_us))
        wire_bytes = float(max(1, spec.out_elems)) * in_state.bytes_per_elem
        if spec.wire_hadamard_legal and in_state.is_fwht64 and in_state.bytes_per_elem >= 2.0:
            wire_bytes *= 0.5
        page_b = max(1, int(eff_caps.page_bytes))
        n_pages = max(1, int(math.ceil(wire_bytes / float(page_b))))
        bulk_p = max(1, int(eff_caps.bulk_stride_pages))
        bulk_pushes = max(1, (n_pages + bulk_p - 1) // bulk_p)
        db_us = float(1 + bulk_pushes) * float(eff_caps.doorbell_alpha_us)
        xfer_us = round(
            max(float(node.launch_alpha_us), link_lat_us + db_us + wire_bytes / (link_bw_gbs * 1e3)),
            4,
        )
        return (
            OpNodeLoweringChoice(
                node_id=spec.node_id,
                op_kind=spec.op_kind,
                input_state=in_state,
                output_state=out_state,
                plan=None,
                isa=_seam_convert_isa(node),
                node_est_us=xfer_us,
                fused_boundary_pack=False,
            ),
            0.0,
        )

    cache_key = (spec.idx, in_state.tensor_atom, out_state.tensor_atom)
    plan = plan_cache.get(cache_key)
    if plan is None:
        prog = _build_tile_program_for_node(spec, in_state, out_state)
        plan = _select_pareto_plan_safe(prog, node)
        plan_cache[cache_key] = plan

    eff_bw = _eff_dram_bytes_per_us(node)
    out_bf16_read_us = (float(spec.out_elems) * 2.0) / eff_bw

    # Adjust output store bandwidth delta relative to the baseline output width
    # priced inside tile_monoid_ir._evaluate_candidate_plan.
    out_bw_delta_us = 0.0
    if spec.op_kind in _LINEAR_C0_OPS or spec.op_kind in _ATTN_OPS:
        out_bw_delta_us = (
            float(spec.out_elems) * (out_state.bytes_per_elem - 2.0)
        ) / eff_bw
    elif spec.op_kind in ("welford", "layer_norm"):
        # lift_welford_to_tile_ir sets out_atom == in_atom; reflect actual out_state width.
        out_bw_delta_us = (
            float(spec.out_elems) * (out_state.bytes_per_elem - in_state.bytes_per_elem)
        ) / eff_bw

    # Fused boundary epilogue cost when producer transforms/packs in registers
    fused_pack = False
    epilogue_us = 0.0
    if spec.op_kind in ("rms_norm", "welford", "layer_norm", "swiglu", "geglu", "gate_up_act", "dual_contract_act"):
        native_basis: BasisType = (
            in_state.basis
            if (spec.op_kind in ("rms_norm", "welford", "layer_norm") and spec.scalar_norm_weight)
            else IDENTITY_BASIS_TYPE
        )
        if out_state.basis != native_basis or out_state.bytes_per_elem < 2.0:
            fused_pack = True
            epilogue_us = 0.08 * out_bf16_read_us
    elif spec.op_kind in ("linear", "gemm", "wcodec_linear", "moe", "linear_dx", "linear_dw"):
        # Left/right Hadamard can be absorbed offline into W (H W H^T); online
        # register quantization (FP32 accum -> I8/FP8) costs ~0.04 * dram_out_us.
        if out_state.bytes_per_elem < 2.0 or out_state.is_fwht64:
            fused_pack = True
            epilogue_us = (0.04 if out_state.bytes_per_elem < 2.0 else 0.0) * out_bf16_read_us
    elif spec.op_kind in ("attention", "streaming_softmax", "online_softmax"):
        if out_state.basis != in_state.basis or out_state.bytes_per_elem < 2.0:
            fused_pack = True
            epilogue_us = 0.08 * out_bf16_read_us

    # Ensure positive lower-bounded latency
    node_est_us = round(max(float(node.launch_alpha_us), float(plan.est_us) + out_bw_delta_us + epilogue_us), 4)
    choice = OpNodeLoweringChoice(
        node_id=spec.node_id,
        op_kind=spec.op_kind,
        input_state=in_state,
        output_state=out_state,
        plan=plan,
        isa=plan.lowering_isa,
        node_est_us=node_est_us,
        fused_boundary_pack=fused_pack,
    )
    return choice, round(epilogue_us, 4)


def _node_legal_input_states(
    spec: _NodeSpec,
    cand_tuple: tuple[EdgeReprState, ...],
    *,
    enforce_weight_basis: bool = True,
    pinned_in: EdgeReprState | None = None,
) -> list[EdgeReprState]:
    """Compute Phase-1 + weight-basis/dtype sound legal input states for ``spec``."""
    pool: list[EdgeReprState] = list(cand_tuple)
    if pinned_in is not None and pinned_in != STD_ZERO_STATE and pinned_in not in pool:
        pool.append(pinned_in)
    if (spec.in_is_f32 or spec.w_is_f32) and STD_F32_STATE not in pool:
        pool.append(STD_F32_STATE)
    if spec.w_is_i8 and not spec.w_is_had and STD_I8_STATE not in pool:
        if any(_codomain_key(s) in _QUANT_I8_KEYS for s in pool):
            pool.append(STD_I8_STATE)

    legal_in: list[EdgeReprState] = []
    last_err: BasisGaugeTypeError | None = None
    for st in pool:
        try:
            check_op_state_legality(
                spec.op_kind,
                st,
                gain_mode=spec.gain_mode,
                monoid_kind=spec.monoid_kind,
                scalar_norm_weight=spec.scalar_norm_weight,
                wire_hadamard_legal=spec.wire_hadamard_legal,
            )
            legal_in.append(st)
        except BasisGaugeTypeError as exc:
            last_err = exc
    if not legal_in:
        if last_err is not None:
            raise last_err
        raise BasisGaugeTypeError(
            f"No legal EdgeReprState in candidate_states for node {spec.node_id!r} ({spec.op_kind})",
            op=spec.op_kind,
        )

    if not enforce_weight_basis:
        return [pinned_in] if (pinned_in is not None and pinned_in in legal_in) else legal_in

    kind = spec.op_kind
    if spec.w_is_zero:
        return [pinned_in] if (pinned_in is not None and pinned_in in legal_in) else legal_in
    if (
        pinned_in is not None
        and pinned_in in legal_in
        and (not spec.w_is_had or pinned_in.is_fwht64)
    ):
        return [pinned_in]
    if spec.is_aot_passthrough:
        preferred = STD_F32_STATE if spec.in_is_f32 else STD_BF16_STATE
        if preferred in legal_in:
            return [preferred]
        id_flt = [
            st
            for st in legal_in
            if st.is_identity_basis and (_codomain_key(st) in _BF16_KEYS or _codomain_key(st) in _F32_KEYS)
        ]
        return id_flt if id_flt else [STD_BF16_STATE]

    if kind in _LINEAR_C0_OPS:
        if spec.w_is_had:
            had_states = [st for st in legal_in if st.is_fwht64]
            if spec.w_is_fp8:
                filt = [
                    st
                    for st in had_states
                    if _codomain_key(st) in _QUANT_FP8_KEYS or _codomain_key(st) in _BF16_KEYS
                ]
            elif spec.w_is_i8:
                filt = [
                    st
                    for st in had_states
                    if _codomain_key(st) in _QUANT_I8_KEYS or _codomain_key(st) in _BF16_KEYS
                ]
            else:
                bf_had = [st for st in had_states if _codomain_key(st) in _BF16_KEYS]
                filt = bf_had if bf_had else had_states
            if not filt:
                raise BasisGaugeTypeError(
                    f"{spec.node_id} ({kind}) has Hadamard-rotated weight requiring FWHT64 input state",
                    op=kind,
                    expected="(FWHT64, Unit)",
                    actual=", ".join(st.pretty() for st in legal_in),
                )
            return filt
        if spec.w_is_fp8:
            filt = [
                st
                for st in legal_in
                if st.is_identity_basis
                and (_codomain_key(st) in _QUANT_FP8_KEYS or _codomain_key(st) in _BF16_KEYS)
            ]
            return filt if filt else [st for st in legal_in if st.is_identity_basis] or legal_in
        if spec.w_is_i8:
            filt = [
                st
                for st in legal_in
                if st.is_identity_basis
                and (_codomain_key(st) in _QUANT_I8_KEYS or _codomain_key(st) in _BF16_KEYS)
            ]
            return filt if filt else [st for st in legal_in if st.is_identity_basis] or legal_in
        if spec.w_is_f32 or spec.in_is_f32:
            filt = [
                st
                for st in legal_in
                if st.is_identity_basis and _codomain_key(st) in _F32_KEYS
            ]
            if filt:
                return filt
        filt = [
            st
            for st in legal_in
            if st.is_identity_basis and _codomain_key(st) in _BF16_KEYS
        ]
        if not filt:
            raise BasisGaugeTypeError(
                f"{spec.node_id} ({kind}) has un-rotated BF16 weight requiring Identity BF16 input",
                op=kind,
                expected="(Identity, Unit, bf16)",
                actual=", ".join(st.pretty() for st in legal_in),
            )
        return filt

    if kind in _C2_SCAN_OPS:
        if spec.in_is_f32:
            filt = [st for st in legal_in if st.is_identity_basis and _codomain_key(st) in _F32_KEYS]
            return filt if filt else legal_in
        filt = [st for st in legal_in if _codomain_key(st) in _BF16_KEYS]
        return filt if filt else legal_in

    if (
        kind in ("rms_norm", "welford", "layer_norm", "rope")
        or kind in _NONLINEAR_COORD_OPS
        or kind in _POINTWISE_LIFT_OPS
    ):
        target_keys = _F32_KEYS if spec.in_is_f32 else _BF16_KEYS
        filt = [st for st in legal_in if _codomain_key(st) in target_keys]
        return filt if filt else legal_in

    return legal_in


def _feasible_output_states(
    spec: _NodeSpec,
    in_state: EdgeReprState,
    candidates: tuple[EdgeReprState, ...],
    *,
    enforce_weight_basis: bool = True,
    pinned_out: EdgeReprState | None = None,
) -> tuple[EdgeReprState, ...]:
    """Return feasible output states producible by ``spec`` given ``in_state``."""
    if spec.op_kind == "transfer":
        return (in_state,)
    if pinned_out is not None and pinned_out != STD_ZERO_STATE and not spec.is_aot_passthrough:
        return (pinned_out,)
    if spec.is_aot_passthrough:
        return (STD_F32_STATE,) if spec.out_is_f32 else (STD_BF16_STATE,)
    if spec.op_kind in _C2_SCAN_OPS:
        if spec.out_is_f32:
            return (STD_F32_STATE,)
        if in_state.is_fwht64 and _codomain_key(in_state) in _BF16_KEYS:
            return (in_state,)
        return (STD_BF16_STATE,)
    if enforce_weight_basis and spec.op_kind in _LINEAR_C0_OPS:
        if spec.out_is_f32:
            return (STD_F32_STATE,)
        if spec.w_is_had:
            had_outs = [STD_BF16_STATE]
            for st in candidates:
                if (
                    st.is_fwht64
                    and isinstance(st.gauge, UnitGauge)
                    and (_codomain_key(st) in _BF16_KEYS or st == in_state)
                    and st not in had_outs
                ):
                    had_outs.append(st)
            return tuple(had_outs)
        return (STD_BF16_STATE,)
    if spec.producer_supports_fused_epilogue:
        out = [
            s
            for s in candidates
            if not s.is_rope and isinstance(s.gauge, UnitGauge)
        ]
        if spec.out_is_f32 and STD_F32_STATE not in out:
            out.append(STD_F32_STATE)
        if in_state not in out and not in_state.is_rope:
            out.append(in_state)
        return tuple(out) if out else (STD_BF16_STATE,)
    if spec.out_is_f32:
        return (STD_F32_STATE,)
    # Non-epilogue ops preserve their input algebraic basis/gauge (and emit in_state or STD_BF16)
    res: list[EdgeReprState] = [in_state]
    if in_state.is_identity_basis and STD_BF16_STATE not in res:
        res.append(STD_BF16_STATE)
    return tuple(res)


# ============================================================================
# 4. Graph DAG Extraction, Topological Sort, and Exact Frontier/Viterbi DP
# ============================================================================

def _extract_dataflow_dag(
    ir_graph: MeshIRGraph,
    specs: Sequence[_NodeSpec],
) -> tuple[list[int], list[_DataEdge]]:
    """Extract def-use dataflow edges and deterministic topological order."""
    n = len(ir_graph.nodes)
    last_writer_exact: dict[str, int] = {}
    last_writer_root: dict[str, int] = {}
    edges: list[_DataEdge] = []
    seen_pairs: set[tuple[int, int, str]] = set()
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    indeg: list[int] = [0] * n

    for idx, ir_node in enumerate(ir_graph.nodes):
        for inp in ir_node.inputs:
            if inp is None:
                continue
            val = ir_graph.values.get(inp)
            if val is not None and (
                val.domain == DataDomain.WEIGHT or val.buf_kind == MG_BUF_WEIGHT
            ):
                continue
            src = last_writer_exact.get(inp)
            if src is None:
                root = ir_graph._root_buffer_name(inp)
                src = last_writer_root.get(root)
            if src is None or src == idx:
                continue
            key = (src, idx, inp)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            n_elems = _value_elems(val)
            if n_elems <= 0:
                n_elems = specs[src].out_elems
            edges.append(_DataEdge(src_idx=src, dst_idx=idx, val_name=inp, num_elems=n_elems))
            if idx not in adj[src]:
                adj[src].append(idx)
                indeg[idx] += 1

        for out in ir_node.outputs:
            if out is None:
                continue
            last_writer_exact[out] = idx
            last_writer_root[ir_graph._root_buffer_name(out)] = idx

    # Kahn's topological sort preserving program order via sorted ready queue
    ready: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    while ready:
        u = ready.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)

    if len(topo) < n:
        remaining = [i for i in range(n) if i not in set(topo)]
        topo.extend(remaining)

    return topo, edges


def _infer_external_value_state(val: IRValue) -> EdgeReprState:
    """Infer the ``EdgeReprState`` of an external graph-input ``IRValue``."""
    ce = getattr(val, "codec_expr", None)
    if val.storage_codec == StorageCodec.ZERO or _is_zero_codec_expr(ce if isinstance(ce, CodecExpr) else None):
        return STD_ZERO_STATE
    if isinstance(ce, CodecExpr):
        return edge_repr_state_from_codec(ce)
    basis: BasisType = FWHT64_BASIS_TYPE if (val.in_hadamard_basis or val.basis.is_hadamard) else IDENTITY_BASIS_TYPE
    sc = val.storage_codec
    if sc == StorageCodec.HAD_INT8:
        return EdgeReprState(basis=FWHT64_BASIS_TYPE, gauge=UNIT_GAUGE_TYPE, exec_codomain="i8", codec_label="had_int8")
    if sc == StorageCodec.MXFP8:
        return EdgeReprState(basis=basis, gauge=UNIT_GAUGE_TYPE, exec_codomain="fp8", codec_label="mxfp8")
    if sc == StorageCodec.BF16:
        return EdgeReprState(
            basis=basis,
            gauge=UNIT_GAUGE_TYPE,
            exec_codomain="bf16",
            codec_label="had_bf16" if isinstance(basis, Fwht64Basis) else "bf16",
        )
    # Default graph inputs follow mg_dtype (0=BF16, 1=F16, 2=F32, 3=I32, 4=U32)
    if int(val.mg_dtype) in (3, 4):
        return STD_I32_STATE
    if int(val.mg_dtype) == 2:
        return EdgeReprState(basis=basis, gauge=UNIT_GAUGE_TYPE, exec_codomain="f32", codec_label="f32")
    return EdgeReprState(
        basis=basis,
        gauge=UNIT_GAUGE_TYPE,
        exec_codomain="bf16",
        codec_label="had_bf16" if isinstance(basis, Fwht64Basis) else "bf16",
    )


_MAX_FRONTIER_STATES = 4096
_BEAM_WIDTH = 512


def solve_graph_lowering_plan(
    ir_graph: MeshIRGraph,
    node: NodeArch,
    *,
    candidate_states: Sequence[EdgeReprState] | None = None,
    enforce_weight_basis: bool = True,
    output_names: Sequence[str] | None = None,
    pinned_edge_states: Mapping[str, EdgeReprState] | None = None,
    cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
) -> GraphLoweringPlan:
    """Solve exact graph-level ``(Basis, Gauge, Codec)`` seam DP over ``ir_graph``.

    Minimizes::

        sum_u T_node(u, s_in(u), s_out(u)) + sum_{(u, v)} T_seam(s_out(u), s_in(v))

    across all topologically ordered nodes using exact frontier/Viterbi DP
    (with automatic beam pruning only on extreme-treewidth graphs) and audits
    ``eliminated_seam_bytes`` and ``eliminated_seam_us`` vs naive BF16-at-every-boundary
    lowering.
    """
    if not ir_graph.nodes:
        return GraphLoweringPlan(
            node_sku=node.sku_id,
            choices={},
            seams=(),
            total_est_us=0.0,
            eliminated_seam_bytes=0,
            eliminated_seam_us=0.0,
        )

    cand_tuple: tuple[EdgeReprState, ...] = (
        tuple(dict.fromkeys(candidate_states))
        if candidate_states is not None
        else default_candidate_states_for_node(node)
    )
    if candidate_states is None and STD_F32_STATE not in cand_tuple and (
        any(int(v.mg_dtype) == 2 for v in ir_graph.values.values())
        or any(int(nd.mg_dtype) == 2 for nd in ir_graph.nodes)
    ):
        cand_tuple = (*cand_tuple, STD_F32_STATE)
    if not cand_tuple:
        cand_tuple = (STD_BF16_STATE,)
    if pinned_edge_states:
        extra = tuple(s for s in pinned_edge_states.values() if s != STD_ZERO_STATE and s not in cand_tuple)
        if extra:
            cand_tuple = (*cand_tuple, *extra)

    specs: list[_NodeSpec] = [
        _infer_node_spec(i, nd, ir_graph.values) for i, nd in enumerate(ir_graph.nodes)
    ]
    topo_order, edges = _extract_dataflow_dag(ir_graph, specs)
    pos_in_topo: dict[int, int] = {u: pos for pos, u in enumerate(topo_order)}

    in_edges_by_dst: dict[int, list[_DataEdge]] = {i: [] for i in range(len(specs))}
    out_edges_by_src: dict[int, list[_DataEdge]] = {i: [] for i in range(len(specs))}
    for e in edges:
        in_edges_by_dst[e.dst_idx].append(e)
        out_edges_by_src[e.src_idx].append(e)

    # Last topological consumer position for each producer node (determines active frontier!)
    last_consumer_pos: dict[int, int] = {}
    for u in range(len(specs)):
        oes = out_edges_by_src[u]
        if oes:
            last_consumer_pos[u] = max(pos_in_topo[e.dst_idx] for e in oes)
        else:
            last_consumer_pos[u] = -1

    # 1. Precompute feasible (s_in, s_out) choices per node via Phase-1 legality + Pareto solver
    eff_cluster = cluster if cluster is not None else ir_graph.metadata.get("cluster_graph")
    eff_fabric = fabric if fabric is not None else ir_graph.metadata.get("resolved_fabric")
    eff_tp = transport_profile if transport_profile is not None else ir_graph.metadata.get("transport_profile")
    eff_link_hint = ir_graph.metadata.get("link_gbs")
    eff_dma_caps = (
        dma_caps
        if dma_caps is not None
        else (
            DmaDriverCaps.from_transport_profile(eff_tp)
            if eff_tp is not None
            else getattr(eff_fabric, "dma_caps", None)
            or DmaDriverCaps.from_live_mesh0()
        )
    )
    plan_cache: dict[tuple[int, TensorAtom, TensorAtom], ParetoTilePlan] = {}
    node_options: dict[int, list[tuple[OpNodeLoweringChoice, float]]] = {}

    for u in topo_order:
        sp = specs[u]
        ir_nd_u = ir_graph.nodes[u]
        p_in: EdgeReprState | None = None
        p_out: EdgeReprState | None = None
        if pinned_edge_states:
            p_in = next((pinned_edge_states[nm] for nm in ir_nd_u.inputs if nm is not None and nm in pinned_edge_states and not _is_weight_value(ir_graph.values.get(nm))), None)
            p_out = next((pinned_edge_states[nm] for nm in ir_nd_u.outputs if nm is not None and nm in pinned_edge_states), None)
        legal_in = _node_legal_input_states(
            sp,
            cand_tuple,
            enforce_weight_basis=enforce_weight_basis,
            pinned_in=p_in,
        )

        opts: list[tuple[OpNodeLoweringChoice, float]] = []
        for s_in in legal_in:
            for s_out in _feasible_output_states(
                sp,
                s_in,
                cand_tuple,
                enforce_weight_basis=enforce_weight_basis,
                pinned_out=p_out,
            ):
                opts.append(
                    _evaluate_node_choice(
                        sp,
                        s_in,
                        s_out,
                        node,
                        plan_cache,
                        cluster=eff_cluster,
                        fabric=eff_fabric,
                        dma_caps=eff_dma_caps,
                        transport_profile=eff_tp,
                        link_bw_hint_gbs=eff_link_hint,
                    )
                )
        node_options[u] = opts

    # Map external graph-input states for entry nodes (nodes with no internal predecessors)
    external_in_by_node: dict[int, tuple[EdgeReprState, int]] = {}
    for idx, ir_node in enumerate(ir_graph.nodes):
        if in_edges_by_dst[idx]:
            continue
        if specs[idx].op_kind in _C2_SCAN_OPS:
            c2_val = _c2_data_input(ir_node, ir_graph.values)
            if c2_val is not None and not _is_weight_value(c2_val) and int(c2_val.mg_dtype) not in (3, 4):
                external_in_by_node[idx] = (_infer_external_value_state(c2_val), _value_elems(c2_val) or specs[idx].out_elems)
                continue
        for inp in ir_node.inputs:
            if inp is None or inp not in ir_graph.values:
                continue
            val = ir_graph.values[inp]
            if val.domain == DataDomain.WEIGHT or val.buf_kind == MG_BUF_WEIGHT:
                continue
            if int(val.mg_dtype) in (3, 4):
                continue
            ext_elems = _value_elems(val) or specs[idx].out_elems
            external_in_by_node[idx] = (_infer_external_value_state(val), ext_elems)
            break

    # Map external graph-output states for exit nodes so graph outputs honor declared IRValue state
    explicit_out_set: set[str] | None = set(output_names) if output_names is not None else None
    external_out_by_node: dict[int, tuple[EdgeReprState, int]] = {}
    if enforce_weight_basis:
        for idx, ir_node in enumerate(ir_graph.nodes):
            is_exit = (
                any(o is not None and o in explicit_out_set for o in ir_node.outputs)
                if explicit_out_set is not None
                else (not out_edges_by_src[idx])
            )
            if not is_exit:
                continue
            for out in ir_node.outputs:
                if out is None or out not in ir_graph.values:
                    continue
                if explicit_out_set is not None and out not in explicit_out_set:
                    continue
                val = ir_graph.values[out]
                if int(val.mg_dtype) in (3, 4):
                    continue
                ext_elems = _value_elems(val) or specs[idx].out_elems
                external_out_by_node[idx] = (_infer_external_value_state(val), ext_elems)
                break

    # 2. Exact Frontier / Viterbi DP along topological order
    # Frontier key: tuple[(node_idx, EdgeReprState), ...] sorted by node_idx
    FrontierKey = tuple[tuple[int, EdgeReprState], ...]
    dp_cost: dict[FrontierKey, float] = {(): 0.0}
    backptrs: list[dict[FrontierKey, tuple[FrontierKey, int]]] = []

    for step, u in enumerate(topo_order):
        sp_u = specs[u]
        inc_edges = in_edges_by_dst[u]
        ext_in = external_in_by_node.get(u)
        ext_out = external_out_by_node.get(u)
        opts_u = node_options[u]

        next_cost: dict[FrontierKey, float] = {}
        step_bp: dict[FrontierKey, tuple[FrontierKey, int]] = {}

        for f_key, prev_c in dp_cost.items():
            f_map = dict(f_key)
            # Keep frontier nodes that still have consumers strictly after `step`
            kept_items = [
                (p_idx, p_st)
                for p_idx, p_st in f_key
                if last_consumer_pos[p_idx] > step
            ]

            for opt_i, (ch_u, _ep_u) in enumerate(opts_u):
                seam_sum = 0.0
                if ext_in is not None:
                    ext_st, ext_elems = ext_in
                    t_ext, _ef, _er = estimate_seam_transition_us(
                        ext_st,
                        ch_u.input_state,
                        ext_elems,
                        node,
                        producer_supports_fused_epilogue=False,
                        consumer_op_kind=sp_u.op_kind,
                        consumer_gain_mode=sp_u.gain_mode,
                        consumer_monoid_kind=sp_u.monoid_kind,
                        consumer_scalar_norm_weight=sp_u.scalar_norm_weight,
                        consumer_wire_hadamard_legal=sp_u.wire_hadamard_legal,
                    )
                    seam_sum += t_ext
                for e in inc_edges:
                    src_st = f_map[e.src_idx]
                    src_sp = specs[e.src_idx]
                    # If producer emitted src_st != ch_u.input_state:
                    # Only fuse on the edge if producer had single fan-out and had not
                    # already transformed away from Identity/BF16, otherwise materialized.
                    can_fuse_edge = (
                        src_sp.producer_supports_fused_epilogue
                        and len(out_edges_by_src[e.src_idx]) == 1
                        and src_st == STD_BF16_STATE
                        and not (enforce_weight_basis and src_sp.op_kind in _LINEAR_C0_OPS)
                    )
                    t_seam, _is_fused, _reason = estimate_seam_transition_us(
                        src_st,
                        ch_u.input_state,
                        e.num_elems,
                        node,
                        producer_supports_fused_epilogue=can_fuse_edge,
                        consumer_op_kind=sp_u.op_kind,
                        consumer_gain_mode=sp_u.gain_mode,
                        consumer_monoid_kind=sp_u.monoid_kind,
                        consumer_scalar_norm_weight=sp_u.scalar_norm_weight,
                        consumer_wire_hadamard_legal=sp_u.wire_hadamard_legal,
                    )
                    seam_sum += t_seam
                if ext_out is not None:
                    ext_out_st, ext_out_elems = ext_out
                    t_out_ext, _of, _or = estimate_seam_transition_us(
                        ch_u.output_state,
                        ext_out_st,
                        ext_out_elems,
                        node,
                        producer_supports_fused_epilogue=False,
                    )
                    seam_sum += t_out_ext

                cand_total = prev_c + ch_u.node_est_us + seam_sum
                if last_consumer_pos[u] > step:
                    new_items = sorted([*kept_items, (u, ch_u.output_state)], key=lambda x: x[0])
                else:
                    new_items = kept_items
                new_key: FrontierKey = tuple(new_items)

                existing = next_cost.get(new_key)
                if existing is None or cand_total < existing:
                    next_cost[new_key] = cand_total
                    step_bp[new_key] = (f_key, opt_i)

        if len(next_cost) > _MAX_FRONTIER_STATES:
            top_items = sorted(next_cost.items(), key=lambda kv: kv[1])[:_BEAM_WIDTH]
            next_cost = dict(top_items)
            step_bp = {k: step_bp[k] for k in next_cost}

        dp_cost = next_cost
        backptrs.append(step_bp)

    # 3. Backtrack optimal choice per node
    best_final_key = min(dp_cost, key=lambda k: dp_cost[k])
    chosen_opt_idx: dict[int, int] = {}
    cur_key = best_final_key
    for step in range(len(topo_order) - 1, -1, -1):
        u = topo_order[step]
        prev_key, opt_i = backptrs[step][cur_key]
        chosen_opt_idx[u] = opt_i
        cur_key = prev_key

    choices_by_idx: dict[int, OpNodeLoweringChoice] = {}
    epilogue_us_by_idx: dict[int, float] = {}
    choices_by_id: dict[str, OpNodeLoweringChoice] = {}
    for u in topo_order:
        ch, ep_us = node_options[u][chosen_opt_idx[u]]
        choices_by_idx[u] = ch
        epilogue_us_by_idx[u] = ep_us
        choices_by_id[ch.node_id] = ch

    # 4. Materialize exact SeamTransition records and audit eliminated bytes & us vs naive BF16 boundaries
    seam_records: list[SeamTransition] = []
    total_seam_us = 0.0
    eliminated_bytes = 0
    eliminated_us = 0.0

    # Deduplicate naive producer-exit / consumer-enter round-trips cleanly per (src, state)
    counted_producer_epilogue: set[int] = set()
    counted_naive_enter: set[tuple[int, EdgeReprState]] = set()
    counted_naive_exit: set[int] = set()

    for e in edges:
        src_ch = choices_by_idx[e.src_idx]
        dst_ch = choices_by_idx[e.dst_idx]
        src_sp = specs[e.src_idx]
        dst_sp = specs[e.dst_idx]
        can_fuse_edge = (
            src_sp.producer_supports_fused_epilogue
            and len(out_edges_by_src[e.src_idx]) == 1
            and src_ch.output_state == STD_BF16_STATE
            and not (enforce_weight_basis and src_sp.op_kind in _LINEAR_C0_OPS)
        )
        t_seam, is_fused, reason = estimate_seam_transition_us(
            src_ch.output_state,
            dst_ch.input_state,
            e.num_elems,
            node,
            producer_supports_fused_epilogue=can_fuse_edge,
            consumer_op_kind=dst_sp.op_kind,
            consumer_gain_mode=dst_sp.gain_mode,
            consumer_monoid_kind=dst_sp.monoid_kind,
            consumer_scalar_norm_weight=dst_sp.scalar_norm_weight,
            consumer_wire_hadamard_legal=dst_sp.wire_hadamard_legal,
        )
        seam_records.append(
            SeamTransition(
                src_node=src_ch.node_id,
                dst_node=dst_ch.node_id,
                src_state=src_ch.output_state,
                dst_state=dst_ch.input_state,
                transition_us=t_seam,
                fused=is_fused,
                reason=reason,
            )
        )
        total_seam_us += t_seam

        # Compare this edge against naive BF16-at-every-boundary lowering:
        # In naive BF16 lowering, every inter-op edge is materialized in STD_BF16_STATE,
        # forcing standalone convert kernels on any non-BF16 producer exit and/or consumer entry.
        naive_edge_us = 0.0
        naive_edge_bytes = 0

        if dst_ch.input_state != STD_BF16_STATE:
            enter_key = (e.src_idx, dst_ch.input_state)
            if enter_key not in counted_naive_enter:
                counted_naive_enter.add(enter_key)
                n_us, _nf, _nr = estimate_seam_transition_us(
                    STD_BF16_STATE,
                    dst_ch.input_state,
                    e.num_elems,
                    node,
                    producer_supports_fused_epilogue=False,
                )
                naive_edge_us += n_us
                naive_edge_bytes += _seam_materialized_bytes(
                    STD_BF16_STATE, dst_ch.input_state, e.num_elems
                )

        if src_ch.output_state != STD_BF16_STATE and src_ch.input_state == src_ch.output_state:
            # Producer stayed inside a Hadamard/quantized island (e.g., Attention keeping FWHT64);
            # naive BF16 boundary would also have forced an explicit exit kernel to STD_BF16.
            if e.src_idx not in counted_naive_exit:
                counted_naive_exit.add(e.src_idx)
                x_us, _xf, _xr = estimate_seam_transition_us(
                    src_ch.output_state,
                    STD_BF16_STATE,
                    e.num_elems,
                    node,
                    producer_supports_fused_epilogue=False,
                )
                naive_edge_us += x_us
                naive_edge_bytes += _seam_materialized_bytes(
                    src_ch.output_state, STD_BF16_STATE, e.num_elems
                )

        actual_edge_us = t_seam
        if src_ch.fused_boundary_pack and e.src_idx not in counted_producer_epilogue:
            counted_producer_epilogue.add(e.src_idx)
            actual_edge_us += epilogue_us_by_idx[e.src_idx]
        actual_edge_bytes = (
            0
            if is_fused
            else _seam_materialized_bytes(src_ch.output_state, dst_ch.input_state, e.num_elems)
        )

        if naive_edge_bytes > actual_edge_bytes:
            eliminated_bytes += naive_edge_bytes - actual_edge_bytes
        if naive_edge_us > actual_edge_us:
            eliminated_us += naive_edge_us - actual_edge_us

    total_ext_us = 0.0
    for idx_e, (ext_st, ext_elems) in external_in_by_node.items():
        ch_e = choices_by_idx[idx_e]
        sp_e = specs[idx_e]
        t_ext, _ef, _er = estimate_seam_transition_us(
            ext_st,
            ch_e.input_state,
            ext_elems,
            node,
            producer_supports_fused_epilogue=False,
            consumer_op_kind=sp_e.op_kind,
            consumer_gain_mode=sp_e.gain_mode,
            consumer_monoid_kind=sp_e.monoid_kind,
            consumer_scalar_norm_weight=sp_e.scalar_norm_weight,
            consumer_wire_hadamard_legal=sp_e.wire_hadamard_legal,
        )
        total_ext_us += t_ext

    total_node_us = sum(ch.node_est_us for ch in choices_by_idx.values())
    total_est_us = round(total_node_us + total_seam_us + total_ext_us, 4)

    return GraphLoweringPlan(
        node_sku=node.sku_id,
        choices=choices_by_id,
        seams=tuple(seam_records),
        total_est_us=total_est_us,
        eliminated_seam_bytes=int(eliminated_bytes),
        eliminated_seam_us=round(eliminated_us, 4),
    )


# ============================================================================
# 5. SolvedTileGraph IR, Seam Rewriting Pass, and WaveArenaIR Allocation
# ============================================================================

_QUANT_FP8_KEYS: frozenset[str] = frozenset({"fp8", "fp8_e4m3", "mxfp8", "had_fp8"})
_QUANT_I8_KEYS: frozenset[str] = frozenset({"i8", "int8", "mpp_i8", "had_int8"})
_QUANT_FP4_KEYS: frozenset[str] = frozenset({"fp4", "nvfp4", "nvfp4_e2m1", "i4", "int4", "had_int4"})
_QUANT_I6_KEYS: frozenset[str] = frozenset({"i6", "int6", "had_int6"})
_BF16_KEYS: frozenset[str] = frozenset({"bf16", "f16", "fp16", "mpp_f16", "had_bf16"})
_F32_KEYS: frozenset[str] = frozenset({"f32", "fp32"})
_ZERO_KEYS: frozenset[str] = frozenset({"zero", "null", "null_support", "atom_zero"})


def _align_up_256(nbytes: int) -> int:
    if nbytes <= 0:
        return 0
    return ((int(nbytes) + 255) // 256) * 256


def _codomain_key(state: EdgeReprState) -> str:
    cod = state.exec_codomain.strip().lower()
    if cod in _CODOMAIN_BPE or cod in _BF16_KEYS:
        return cod
    return state.codec_label.strip().lower()


def _compute_edge_nbytes(num_elems: int, state: EdgeReprState) -> int:
    """Compute exact byte footprint for an edge in ``state``.

    Packed representations shrink arena memory directly:
      - ``fp8`` / ``i8``: 1 B/elem + block-64 FP32 scale slab ``(n // 64) * 4``,
        aligned to 256 B.
      - ``fp4`` / ``i4``: ``(n + 1) // 2`` + block-64 FP32 scale slab,
        aligned to 256 B.
      - ``i6``: ``(n * 3 + 3) // 4`` + block-64 FP32 scale slab, aligned to 256 B.
      - ``bf16`` / ``f16``: 2 B/elem.
      - ``f32``: 4 B/elem.
    """
    n = max(0, int(num_elems))
    key = _codomain_key(state)
    if n == 0 or key in _ZERO_KEYS or state.bytes_per_elem <= 0.0:
        return 0
    if key in _F32_KEYS:
        return n * 4
    if key in _BF16_KEYS:
        return n * 2
    if key in _QUANT_FP8_KEYS or key in _QUANT_I8_KEYS:
        scale_slab = (n // 64) * 4
        return _align_up_256(n + scale_slab)
    if key in _QUANT_FP4_KEYS:
        payload = (n + 1) // 2
        scale_slab = (n // 64) * 4
        return _align_up_256(payload + scale_slab)
    if key in _QUANT_I6_KEYS:
        payload = (n * 3 + 3) // 4
        scale_slab = (n // 64) * 4
        return _align_up_256(payload + scale_slab)
    return max(1, int(math.ceil(float(n) * state.bytes_per_elem)))


def _is_quantized_key(key: str) -> bool:
    return (
        key in _QUANT_FP8_KEYS
        or key in _QUANT_I8_KEYS
        or key in _QUANT_FP4_KEYS
        or key in _QUANT_I6_KEYS
    )


def _epilogue_ops_for_transition(
    src_state: EdgeReprState,
    dst_state: EdgeReprState,
) -> tuple[str, ...]:
    """Return concrete ordered micro-ops realizing ``src_state -> dst_state``."""
    if src_state == dst_state:
        return ()

    ops: list[str] = []
    src_key = _codomain_key(src_state)
    dst_key = _codomain_key(dst_state)
    src_is_quant = _is_quantized_key(src_key)
    dst_is_quant = _is_quantized_key(dst_key)
    basis_changed = src_state.basis != dst_state.basis
    gauge_changed = src_state.gauge != dst_state.gauge

    # 1. Dequantize quantized source before any basis/gauge transform or widening.
    if src_is_quant and (
        not dst_is_quant or src_key != dst_key or basis_changed or gauge_changed
    ):
        if dst_key in _F32_KEYS and not basis_changed and not gauge_changed:
            ops.append("dequant_f32")
        else:
            ops.append("dequant_bf16")

    # 2. Gauge transition (UnitGauge <-> DiagGauge / DiagInvGauge).
    if gauge_changed:
        src_is_unit = isinstance(src_state.gauge, UnitGauge)
        dst_is_unit = isinstance(dst_state.gauge, UnitGauge)
        if src_is_unit and not dst_is_unit:
            ops.append("diag_scale")
        elif not src_is_unit and dst_is_unit:
            ops.append("diag_unscale")
        else:
            ops.append("diag_unscale")
            ops.append("diag_scale")

    # 3. Basis rotation (Identity <-> FWHT64).
    if basis_changed:
        if src_state.is_identity_basis and dst_state.is_fwht64:
            ops.append("fwht64")
        elif src_state.is_fwht64 and dst_state.is_identity_basis:
            ops.append("ifwht64")
        else:
            ops.append("basis_cast")

    # 4. Target quantization or floating-point width cast.
    if dst_is_quant and (
        not src_is_quant or src_key != dst_key or basis_changed or gauge_changed
    ):
        if dst_key in _QUANT_FP8_KEYS:
            ops.append("quant_fp8")
        elif dst_key in _QUANT_I8_KEYS:
            ops.append("quant_i8")
        elif dst_key in _QUANT_FP4_KEYS:
            ops.append("quant_fp4")
        else:
            ops.append("quant_i6")
    elif not src_is_quant and not dst_is_quant and src_key != dst_key:
        if dst_key in _BF16_KEYS:
            ops.append("cast_bf16")
        elif dst_key in _F32_KEYS:
            ops.append("cast_f32")

    return tuple(ops)


def _seam_convert_isa(node: NodeArch) -> LoweringISA:
    """Select SIMT lowering ISA for an inserted ``repr_convert`` op from ``NodeArch``."""
    if node.primary_cu.usable_sram_bytes < 64 * 1024:
        return LoweringISA.APPLE_AIR_SIMT
    return LoweringISA.SM120_SIMT_JIT


def _producer_native_output_state(
    spec: _NodeSpec,
    in_state: EdgeReprState,
) -> EdgeReprState:
    """Return the pre-epilogue native register output state of producer ``spec``."""
    if spec.op_kind in ("rms_norm", "welford", "layer_norm"):
        if spec.scalar_norm_weight:
            return EdgeReprState(
                basis=in_state.basis,
                gauge=UNIT_GAUGE_TYPE,
                exec_codomain="bf16",
                codec_label="had_bf16" if in_state.is_fwht64 else "bf16",
            )
        return STD_BF16_STATE
    if spec.op_kind in ("attention", "streaming_softmax", "online_softmax"):
        return EdgeReprState(
            basis=in_state.basis,
            gauge=UNIT_GAUGE_TYPE,
            exec_codomain="bf16",
            codec_label="had_bf16" if in_state.is_fwht64 else "bf16",
        )
    if spec.op_kind in ("swiglu", "geglu") or spec.op_kind in _LINEAR_C0_OPS:
        return STD_F32_STATE if spec.out_is_f32 else STD_BF16_STATE
    return in_state


@dataclass(frozen=True)
class SolvedTileEdge:
    """Solved tensor edge with concrete representation state and static arena offset."""

    name: str
    shape: tuple[int, ...]
    num_elems: int
    state: EdgeReprState
    nbytes: int
    arena_offset_bytes: int
    is_input: bool
    is_output: bool
    is_weight: bool
    producer_op_id: str | None


@dataclass(frozen=True)
class SolvedTileOp:
    """Solved graph op with explicit ISA, representation states, and fused epilogue."""

    op_id: str
    op_kind: str
    tile_program: TileMonoidProgram | None
    in_edges: tuple[str, ...]
    out_edges: tuple[str, ...]
    in_state: EdgeReprState
    out_state: EdgeReprState
    lowering_isa: LoweringISA
    plan: ParetoTilePlan | None
    fused_epilogue_ops: tuple[str, ...] = ()
    is_inserted_seam: bool = False
    seam_src_state: EdgeReprState | None = None
    seam_dst_state: EdgeReprState | None = None
    est_us: float = 0.0
    orig_ir_node: Any = None
    attrs: tuple[tuple[str, Any], ...] = ()
    scratch_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SolvedTileGraph:
    """Fully rewritten, seam-closed, arena-allocated graph ready for thin lowering."""

    node_sku: str
    ops: tuple[SolvedTileOp, ...]
    edges: dict[str, SolvedTileEdge]
    input_edges: tuple[str, ...]
    output_edges: tuple[str, ...]
    weight_edges: tuple[str, ...]
    arena_plan: WaveArenaPlan
    total_arena_bytes: int
    dp_plan: GraphLoweringPlan
    fused_seam_count: int
    materialized_seam_count: int
    eliminated_seam_bytes: int
    eliminated_seam_us: float
    scratch_specs: tuple[OpScratchSpec, ...] = ()
    scratch_offsets: dict[str, int] = field(default_factory=dict)
    buffer_lifetimes: tuple[BufferLifetime, ...] = ()
    persistent_state_ports: tuple[PersistentStatePort, ...] = ()
    egraph_report: Any = None
    extensive_digest: str | None = None
    timing_duals_summary: dict[str, dict[str, Any]] | None = None
    sync_edges: tuple[SyncEdge, ...] = ()

    def to_page_table_entry(
        self,
        program_id: str,
        *,
        phase_start: int = 0,
    ) -> ProgramPageTableEntry:
        """Export lifetimes and persistent ports for cooperative page-table packing."""
        return ProgramPageTableEntry(
            program_id=program_id,
            phase_start=phase_start,
            buffer_lifetimes=self.buffer_lifetimes,
            slab_lifetimes=(),
            persistent_ports=self.persistent_state_ports,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of ops, edges, seams, and arena packing."""
        return {
            "node_sku": self.node_sku,
            "num_ops": len(self.ops),
            "num_inserted_seams": sum(1 for op in self.ops if op.is_inserted_seam),
            "num_edges": len(self.edges),
            "num_inputs": len(self.input_edges),
            "num_outputs": len(self.output_edges),
            "num_weights": len(self.weight_edges),
            "total_arena_bytes": int(self.total_arena_bytes),
            "unaliased_activation_bytes": int(self.arena_plan.unaliased_activation_bytes),
            "arena_compression_ratio": round(self.arena_plan.compression_ratio, 4),
            "scratch_count": len(self.scratch_specs),
            "scratch_unaliased_bytes": sum(sp.aligned_size_bytes for sp in self.scratch_specs),
            "buffer_lifetime_count": len(self.buffer_lifetimes),
            "persistent_state_ports": len(self.persistent_state_ports),
            "egraph_canonicalization": (
                self.egraph_report.to_summary_dict()
                if self.egraph_report is not None
                else None
            ),
            "extensive_digest": self.extensive_digest,
            "timing_duals_summary": self.timing_duals_summary,
            "sync_edge_count": len(self.sync_edges),
            "fused_seam_count": int(self.fused_seam_count),
            "materialized_seam_count": int(self.materialized_seam_count),
            "eliminated_seam_bytes": int(self.eliminated_seam_bytes),
            "eliminated_seam_us": round(self.eliminated_seam_us, 4),
            "total_est_us": round(self.dp_plan.total_est_us, 4),
            "ops": [
                {
                    "op_id": op.op_id,
                    "op_kind": op.op_kind,
                    "isa": op.lowering_isa.value,
                    "in_edges": list(op.in_edges),
                    "out_edges": list(op.out_edges),
                    "in_state": op.in_state.pretty(),
                    "out_state": op.out_state.pretty(),
                    "fused_epilogue_ops": list(op.fused_epilogue_ops),
                    "scratch_ids": list(op.scratch_ids),
                    "is_inserted_seam": op.is_inserted_seam,
                    "est_us": round(op.est_us, 4),
                }
                for op in self.ops
            ],
            "edges": {
                name: {
                    "shape": list(edge.shape),
                    "num_elems": int(edge.num_elems),
                    "state": edge.state.pretty(),
                    "nbytes": int(edge.nbytes),
                    "arena_offset_bytes": int(edge.arena_offset_bytes),
                    "is_input": edge.is_input,
                    "is_output": edge.is_output,
                    "is_weight": edge.is_weight,
                    "producer_op_id": edge.producer_op_id,
                }
                for name, edge in self.edges.items()
            },
        }


def _is_weight_value(val: IRValue | None) -> bool:
    return val is not None and (
        val.domain == DataDomain.WEIGHT or val.buf_kind == MG_BUF_WEIGHT
    )


def _infer_edge_shape_and_elems(
    name: str,
    values: Mapping[str, IRValue],
    fallback_spec: _NodeSpec | None = None,
) -> tuple[tuple[int, ...], int]:
    val = values.get(name)
    if val is not None:
        shape = tuple(int(d) for d in val.shape)
        elems = _value_elems(val)
        if elems <= 0 and shape:
            elems = int(math.prod(max(1, d) for d in shape))
        return shape, elems
    if fallback_spec is not None:
        shape = (
            (fallback_spec.batch, fallback_spec.m, fallback_spec.n)
            if fallback_spec.batch > 1
            else (fallback_spec.m, fallback_spec.n)
        )
        return shape, max(0, int(fallback_spec.out_elems))
    return (), 0


def _state_tag(state: EdgeReprState) -> str:
    basis_tag = "fwht64" if state.is_fwht64 else ("rope" if state.is_rope else "id")
    gauge_tag = "u" if isinstance(state.gauge, UnitGauge) else "d"
    cod_tag = _codomain_key(state)
    return f"{basis_tag}_{gauge_tag}_{cod_tag}"


def _infer_solved_op_scratch_specs(
    op_step: int,
    sop: SolvedTileOp,
    edge_shape: Mapping[str, tuple[int, ...]],
) -> tuple[OpScratchSpec, ...]:
    """Derive intra-op multi-stage ``OpScratchSpec``s for one scheduled ``SolvedTileOp``."""
    tp = sop.tile_program
    batch, m_dim, n_dim, d_state, head_dim, q_len = 1, 0, 0, 0, 0, 0
    if tp is not None:
        batch = max(1, int(tp.batch))
        m_dim = max(0, int(tp.m))
        tp_meta = dict(tp.metadata)
        n_dim = max(0, int(tp_meta.get("gate_up_n", tp.n)) if sop.op_kind == "gate_up_act" else int(tp.n))
        if tp.kind in ("affine_scan", "matrix_scan"):
            d_state = max(0, int(tp.n))
        if tp.kind == "streaming_softmax" or sop.op_kind in (
            "attention", "streaming_softmax", "online_softmax", "draft_gather_gqa_fwd"
        ):
            q_len = max(0, int(tp.m))
            head_dim = max(0, int(tp_meta.get("D_v", tp_meta.get("D_k", tp.n))))

    out_sh = edge_shape.get(sop.out_edges[0], ()) if sop.out_edges else ()
    in_sh = edge_shape.get(sop.in_edges[0], ()) if sop.in_edges else ()
    if m_dim <= 0 or n_dim <= 0:
        if len(out_sh) >= 3:
            if tp is None:
                batch = max(1, int(math.prod(out_sh[:-2])))
            m_dim = m_dim or int(out_sh[-2])
            n_dim = n_dim or int(out_sh[-1])
        elif len(out_sh) == 2:
            m_dim = m_dim or int(out_sh[0])
            n_dim = n_dim or int(out_sh[1])
        elif len(in_sh) >= 2:
            m_dim = m_dim or int(math.prod(in_sh[:-1]))
            n_dim = n_dim or int(in_sh[-1])
    if sop.op_kind == "draft_gather_gqa_fwd" and len(out_sh) >= 3:
        batch = max(1, int(math.prod(out_sh[:-2])))
        q_len = int(out_sh[-2])
        head_dim = int(out_sh[-1])
    if d_state <= 0:
        d_state = n_dim
    if q_len <= 0:
        q_len = m_dim
    if head_dim <= 0:
        head_dim = n_dim

    split_factor = int(sop.plan.split_factor) if sop.plan is not None else 1
    return infer_op_scratch_specs(
        op_step,
        sop.op_id,
        sop.lowering_isa.value,
        batch=batch,
        m=m_dim,
        n=n_dim,
        d_state=d_state,
        head_dim=head_dim,
        q_len=q_len,
        split_factor=split_factor,
        needs_gate_up_scratch=(sop.op_kind == "gate_up_act" and len(sop.out_edges) < 2),
        needs_fa4_lse_scratch=(sop.op_kind == "draft_gather_gqa_fwd" and len(sop.out_edges) < 2),
    )


def compile_to_solved_tile_graph(
    ir_graph: MeshIRGraph | CodedIR,
    node: NodeArch,
    *,
    candidate_states: Sequence[EdgeReprState] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    memory_budget_bytes: int | None = None,
    enforce_weight_basis: bool = True,
    run_egraph: bool = True,
    state_pairs: Sequence[tuple[str, str]] = (),
    persistent_ports: Sequence[PersistentStatePort] = (),
    pinned_edge_states: Mapping[str, EdgeReprState] | None = None,
    extensive_digest: str | None = None,
    timing_duals_summary: Mapping[str, Mapping[str, Any]] | None = None,
    cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
) -> SolvedTileGraph:
    """Compile a ``MeshIRGraph`` or sealed ``CodedIR`` into a ``SolvedTileGraph``."""
    if not isinstance(ir_graph, MeshIRGraph):
        cir = require_coded_ir(ir_graph)
        return compile_coded_ir_to_solved_tile_graph(
            cir,
            node,
            candidate_states=candidate_states,
            input_names=input_names,
            output_names=output_names,
            memory_budget_bytes=memory_budget_bytes,
            enforce_weight_basis=enforce_weight_basis,
            run_egraph=run_egraph,
            state_pairs=state_pairs,
            persistent_ports=persistent_ports,
            cluster=cluster,
            dma_caps=dma_caps,
            fabric=fabric,
            transport_profile=transport_profile,
        )

    eff_duals_summary: dict[str, dict[str, Any]] | None = (
        {k: dict(v) for k, v in timing_duals_summary.items()} if timing_duals_summary is not None else None
    )

    eff_digest = extensive_digest
    if eff_digest is None:
        raw_d = ir_graph.metadata.get("extensive_digest")
        if isinstance(raw_d, str):
            eff_digest = raw_d

    egraph_report: Any = None
    if run_egraph and ir_graph.nodes:
        egraph_report = canonicalize_graph_via_egraph(ir_graph)

    # Step 1: Solve graph-level (Basis, Gauge, Codec) DP
    dp_plan = solve_graph_lowering_plan(
        ir_graph,
        node,
        candidate_states=candidate_states,
        enforce_weight_basis=enforce_weight_basis,
        output_names=output_names,
        pinned_edge_states=pinned_edge_states,
        cluster=cluster,
        dma_caps=dma_caps,
        fabric=fabric,
        transport_profile=transport_profile,
    )

    if not ir_graph.nodes:
        empty_arena = pass_allocate_wave_arena_slots(
            (),
            max_activation_bytes=memory_budget_bytes,
        )
        empty_ports = list(persistent_ports)
        seen_empty_pairs = {(p.in_edge, p.out_edge) for p in empty_ports}
        for in_e, out_e in state_pairs:
            if (in_e, out_e) not in seen_empty_pairs:
                in_v = ir_graph.values.get(in_e)
                out_v = ir_graph.values.get(out_e)
                sz = max(int(in_v.nbytes) if in_v is not None else 0, int(out_v.nbytes) if out_v is not None else 0)
                empty_ports.append(PersistentStatePort(f"state_{in_e}", in_e, out_e, sz))
        return SolvedTileGraph(
            node_sku=node.sku_id,
            ops=(),
            edges={},
            input_edges=(),
            output_edges=(),
            weight_edges=(),
            arena_plan=empty_arena,
            total_arena_bytes=0,
            dp_plan=dp_plan,
            fused_seam_count=0,
            materialized_seam_count=0,
            eliminated_seam_bytes=0,
            eliminated_seam_us=0.0,
            persistent_state_ports=tuple(empty_ports),
            egraph_report=egraph_report,
            extensive_digest=eff_digest,
            timing_duals_summary=eff_duals_summary,
        )

    specs: list[_NodeSpec] = [
        _infer_node_spec(i, nd, ir_graph.values) for i, nd in enumerate(ir_graph.nodes)
    ]
    topo_order, data_edges = _extract_dataflow_dag(ir_graph, specs)
    out_edges_by_src: dict[int, list[_DataEdge]] = {i: [] for i in range(len(specs))}
    for de in data_edges:
        out_edges_by_src[de.src_idx].append(de)

    # Index DP seam records by (src_node_id, dst_node_id)
    seam_by_pair: dict[tuple[str, str], SeamTransition] = {}
    for seam_tr in dp_plan.seams:
        seam_by_pair[(seam_tr.src_node, seam_tr.dst_node)] = seam_tr

    # Precompute effective producer output states and fused epilogue ops
    eff_out_state_by_idx: dict[int, EdgeReprState] = {}
    epilogue_ops_by_idx: dict[int, tuple[str, ...]] = {}
    est_us_by_idx: dict[int, float] = {}

    for u in topo_order:
        sp = specs[u]
        ch = dp_plan.choices[sp.node_id]
        eff_out = ch.output_state
        est_u = ch.node_est_us
        native_out = _producer_native_output_state(sp, ch.input_state)

        # Check for single-consumer edge-level fused seam where producer emitted STD_BF16
        # and DP marked the seam fused into the consumer's target state.
        out_des = out_edges_by_src[u]
        if len(out_des) == 1:
            de0 = out_des[0]
            dst_sp = specs[de0.dst_idx]
            dst_ch = dp_plan.choices[dst_sp.node_id]
            seam_rec = seam_by_pair.get((ch.node_id, dst_ch.node_id))
            if (
                seam_rec is not None
                and seam_rec.fused
                and seam_rec.src_state != seam_rec.dst_state
            ):
                eff_out = seam_rec.dst_state
                est_u = round(est_u + seam_rec.transition_us, 4)

        ep_ops: tuple[str, ...] = ()
        if ch.fused_boundary_pack or eff_out != ch.output_state:
            ep_ops = _epilogue_ops_for_transition(native_out, eff_out)
        elif sp.producer_supports_fused_epilogue and eff_out != native_out:
            ep_ops = _epilogue_ops_for_transition(native_out, eff_out)

        eff_out_state_by_idx[u] = eff_out
        epilogue_ops_by_idx[u] = ep_ops
        est_us_by_idx[u] = est_u

    # Step 2: Walk nodes in topological order and explicitly rewrite every seam
    edge_state: dict[str, EdgeReprState] = {}
    edge_shape: dict[str, tuple[int, ...]] = {}
    edge_elems: dict[str, int] = {}
    edge_producer: dict[str, str | None] = {}
    edge_producer_us: dict[str, float] = {}
    edge_is_weight: dict[str, bool] = {}

    # Seed known external values (weights and unproduced graph inputs)
    produced_names_ir: set[str] = {
        out for nd in ir_graph.nodes for out in nd.outputs if out is not None
    }
    for v_name, ir_val in ir_graph.values.items():
        w_flag = _is_weight_value(ir_val)
        if w_flag or v_name not in produced_names_ir:
            shp, nel = _infer_edge_shape_and_elems(v_name, ir_graph.values)
            edge_shape[v_name] = shp
            edge_elems[v_name] = nel
            edge_state[v_name] = _infer_external_value_state(ir_val)
            edge_producer[v_name] = None
            edge_producer_us[v_name] = 0.0
            edge_is_weight[v_name] = w_flag

    # Track offline-absorbed weight states for non-wcodec single-state weights
    weight_consumer_states: dict[str, set[EdgeReprState]] = {}
    weight_consumer_kinds: dict[str, set[str]] = {}
    for u in topo_order:
        ir_nd = ir_graph.nodes[u]
        sp = specs[u]
        ch = dp_plan.choices[sp.node_id]
        for inp in ir_nd.inputs:
            if inp is None:
                continue
            val = ir_graph.values.get(inp)
            if _is_weight_value(val):
                weight_consumer_states.setdefault(inp, set()).add(ch.input_state)
                weight_consumer_kinds.setdefault(inp, set()).add(sp.op_kind)

    for w_name, st_set in weight_consumer_states.items():
        val = ir_graph.values.get(w_name)
        kinds = weight_consumer_kinds.get(w_name, set())
        if (
            val is not None
            and len(st_set) == 1
            and "wcodec_linear" not in kinds
            and val.storage_codec in (StorageCodec.BF16, StorageCodec.STREAM_LUT_I8)
        ):
            edge_state[w_name] = next(iter(st_set))

    final_ops: list[SolvedTileOp] = []
    # Deduplicate explicit repr_convert ops per (src_edge_name, dst_state)
    converted_edge_cache: dict[tuple[str, EdgeReprState], str] = {}
    seam_counter = 0

    for u in topo_order:
        sp = specs[u]
        ir_nd = ir_graph.nodes[u]
        ch = dp_plan.choices[sp.node_id]
        eff_out = eff_out_state_by_idx[u]
        ep_ops = epilogue_ops_by_idx[u]

        rewired_in_edges: list[str] = []
        for inp_idx, inp in enumerate(ir_nd.inputs):
            if inp is None:
                continue
            val = ir_graph.values.get(inp)
            is_w_inp = _is_weight_value(val) or (
                sp.op_kind == "wcodec_linear"
                and inp_idx >= 1
                and inp not in produced_names_ir
            )
            if is_w_inp:
                if inp not in edge_state:
                    shp, nel = _infer_edge_shape_and_elems(inp, ir_graph.values)
                    edge_shape[inp] = shp
                    edge_elems[inp] = nel
                    edge_state[inp] = (
                        _infer_external_value_state(val) if val is not None else ch.input_state
                    )
                    edge_producer[inp] = None
                    edge_producer_us[inp] = 0.0
                edge_is_weight[inp] = True
                weight_consumer_kinds.setdefault(inp, set()).add(sp.op_kind)
                rewired_in_edges.append(inp)
                continue

            if inp not in edge_state:
                shp, nel = _infer_edge_shape_and_elems(inp, ir_graph.values, sp)
                edge_shape[inp] = shp
                edge_elems[inp] = nel
                edge_state[inp] = (
                    _infer_external_value_state(val) if val is not None else STD_BF16_STATE
                )
                edge_producer[inp] = None
                edge_producer_us[inp] = 0.0
                edge_is_weight[inp] = False

            cur_state = edge_state[inp]
            target_state = ch.input_state

            if (
                cur_state == target_state
                or cur_state.exec_codomain in ("i32", "u32", "i64")
                or (sp.is_aot_passthrough and cur_state.is_identity_basis)
                or (
                    sp.op_kind in _C2_SCAN_OPS
                    and inp_idx == 0
                    and len(ir_nd.inputs) >= 2
                    and cur_state == STD_F32_STATE
                )
            ):
                rewired_in_edges.append(inp)
                continue

            # Non-fused / fan-out / external representation mismatch: insert explicit repr_convert!
            conv_key = (inp, target_state)
            conv_edge = converted_edge_cache.get(conv_key)
            if conv_edge is None:
                conv_op_id = f"seam_{seam_counter}_{inp}"
                conv_edge = f"{inp}__seam_{seam_counter}_{_state_tag(target_state)}"
                seam_counter += 1

                conv_elems = edge_elems.get(inp, sp.out_elems)
                conv_shape = edge_shape.get(inp, ())
                seam_us, _is_fused, seam_reason = estimate_seam_transition_us(
                    cur_state,
                    target_state,
                    conv_elems,
                    node,
                    producer_supports_fused_epilogue=False,
                    consumer_op_kind=sp.op_kind,
                    consumer_gain_mode=sp.gain_mode,
                    consumer_monoid_kind=sp.monoid_kind,
                    consumer_scalar_norm_weight=sp.scalar_norm_weight,
                    consumer_wire_hadamard_legal=sp.wire_hadamard_legal,
                )
                conv_ep_ops = _epilogue_ops_for_transition(cur_state, target_state)
                c_rows = max(1, int(math.prod(conv_shape[:-1]))) if len(conv_shape) >= 2 else 1
                c_cols = max(1, int(conv_shape[-1])) if conv_shape else max(1, int(conv_elems))
                seam_prog = lift_repr_convert_to_tile_ir(
                    c_rows, c_cols,
                    src_basis="fwht64" if cur_state.is_fwht64 else ("rope" if cur_state.is_rope else "identity"),
                    dst_basis="fwht64" if target_state.is_fwht64 else ("rope" if target_state.is_rope else "identity"),
                    src_codomain=cur_state.exec_codomain,
                    dst_codomain=target_state.exec_codomain,
                    src_gauge="unit" if isinstance(cur_state.gauge, UnitGauge) else "diag",
                    dst_gauge="unit" if isinstance(target_state.gauge, UnitGauge) else "diag",
                    name=conv_op_id,
                )
                seam_solved, seam_plan = _solve_program_and_plan(seam_prog, node)
                conv_op = SolvedTileOp(
                    op_id=conv_op_id,
                    op_kind="repr_convert",
                    tile_program=seam_solved,
                    in_edges=(inp,),
                    out_edges=(conv_edge,),
                    in_state=cur_state,
                    out_state=target_state,
                    lowering_isa=seam_plan.lowering_isa,
                    plan=seam_plan,
                    fused_epilogue_ops=(),
                    is_inserted_seam=True,
                    seam_src_state=cur_state,
                    seam_dst_state=target_state,
                    est_us=seam_us,
                    orig_ir_node=None,
                    attrs=(
                        ("epilogue_ops", conv_ep_ops),
                        ("reason", seam_reason),
                        ("source_edge", inp),
                    ),
                )
                final_ops.append(conv_op)
                converted_edge_cache[conv_key] = conv_edge
                edge_shape[conv_edge] = conv_shape
                edge_elems[conv_edge] = conv_elems
                edge_state[conv_edge] = target_state
                edge_producer[conv_edge] = conv_op_id
                edge_producer_us[conv_edge] = seam_us
                edge_is_weight[conv_edge] = False

            rewired_in_edges.append(conv_edge)

        out_edge_names = tuple(o for o in ir_nd.outputs if o is not None)
        for out_name in out_edge_names:
            shp, nel = _infer_edge_shape_and_elems(out_name, ir_graph.values, sp)
            out_val = ir_graph.values.get(out_name)
            edge_shape[out_name] = shp
            edge_elems[out_name] = nel
            edge_state[out_name] = (
                _infer_external_value_state(out_val)
                if (sp.is_aot_passthrough and out_val is not None)
                else eff_out
            )
            edge_producer[out_name] = sp.node_id
            edge_producer_us[out_name] = est_us_by_idx[u]
            edge_is_weight[out_name] = False

        tp_obj: TileMonoidProgram = _build_tile_program_for_node(
            sp, ch.input_state, eff_out, epilogue_ops=ep_ops
        )
        if ep_ops and not dict(tp_obj.metadata).get("epilogue_op_kinds"):
            tp_obj = dc_replace(
                tp_obj,
                metadata=tuple((k, v) for k, v in tp_obj.metadata if k != "epilogue_op_kinds")
                + (("epilogue_op_kinds", ep_ops),),
            )
        op_plan: ParetoTilePlan | None = ch.plan
        op_isa: LoweringISA = ch.isa
        if (
            op_plan is None
            or op_plan.lowering_isa is not op_isa
            or eff_out != ch.output_state
            or bool(ep_ops)
            or tp_obj.selected_plan is None
        ):
            tp_obj, op_plan = _solve_program_and_plan(tp_obj, node)
            op_isa = op_plan.lowering_isa

        op_attrs = tuple(sorted((str(k), v) for k, v in ir_nd.attrs.items()))
        final_ops.append(
            SolvedTileOp(
                op_id=sp.node_id,
                op_kind=sp.op_kind,
                tile_program=tp_obj,
                in_edges=tuple(rewired_in_edges),
                out_edges=out_edge_names,
                in_state=ch.input_state,
                out_state=eff_out,
                lowering_isa=op_isa,
                plan=op_plan,
                fused_epilogue_ops=ep_ops,
                is_inserted_seam=False,
                seam_src_state=None,
                seam_dst_state=None,
                est_us=est_us_by_idx[u],
                orig_ir_node=ir_nd,
                attrs=op_attrs,
            )
        )

    # Step 3: Classify IO/weights/intermediates, compute exact liveness, allocate WaveArenaIR
    consumed_edges: set[str] = set()
    produced_edges: set[str] = set()
    first_write_step: dict[str, int] = {}
    last_read_step: dict[str, int] = {}
    referenced_order: list[str] = []
    seen_ref: set[str] = set()

    def _track_ref(name: str) -> None:
        if name not in seen_ref:
            seen_ref.add(name)
            referenced_order.append(name)

    for step_idx, op in enumerate(final_ops):
        for e_in in op.in_edges:
            _track_ref(e_in)
            consumed_edges.add(e_in)
            prev_r = last_read_step.get(e_in)
            if prev_r is None or step_idx > prev_r:
                last_read_step[e_in] = step_idx
        for e_out in op.out_edges:
            _track_ref(e_out)
            produced_edges.add(e_out)
            if e_out not in first_write_step:
                first_write_step[e_out] = step_idx

    weight_edge_list: list[str] = []
    input_edge_list: list[str] = []
    output_edge_list: list[str] = []
    input_set: set[str] = set()
    output_set: set[str] = set()
    weight_set: set[str] = set()

    for name in referenced_order:
        if edge_is_weight.get(name, False):
            weight_edge_list.append(name)
            weight_set.add(name)

    # Inputs: explicit input_names (in caller order) plus any unproduced non-weight edge
    if input_names is not None:
        for name in input_names:
            if name in edge_state and name not in weight_set and name not in input_set:
                _track_ref(name)
                input_edge_list.append(name)
                input_set.add(name)
    for name in referenced_order:
        if (
            name not in weight_set
            and name not in produced_edges
            and name not in input_set
        ):
            input_edge_list.append(name)
            input_set.add(name)

    # Outputs: explicit output_names (in caller order) or all unconsumed produced edges
    if output_names is not None:
        for name in output_names:
            if name in edge_state and name not in weight_set and name not in output_set:
                _track_ref(name)
                output_edge_list.append(name)
                output_set.add(name)
    else:
        for name in referenced_order:
            if (
                name in produced_edges
                and name not in consumed_edges
                and name not in weight_set
                and name not in output_set
            ):
                output_edge_list.append(name)
                output_set.add(name)

    persistent_edge_set: set[str] = set()
    for in_e, out_e in state_pairs:
        persistent_edge_set.add(in_e)
        persistent_edge_set.add(out_e)
    for port in persistent_ports:
        persistent_edge_set.add(port.in_edge)
        persistent_edge_set.add(port.out_edge)
        if port.step_cursor_edge is not None:
            persistent_edge_set.add(port.step_cursor_edge)

    # Compute exact packed byte size per edge and build BufferLifetimes for intermediates
    edge_nbytes_map: dict[str, int] = {}
    lifetimes: list[BufferLifetime] = []
    intermediate_names: list[str] = []

    for name in referenced_order:
        st = edge_state[name]
        nel = edge_elems.get(name, 0)
        val = ir_graph.values.get(name)
        val_ce = getattr(val, "codec_expr", None) if val is not None else None
        is_zero_edge = (
            _codomain_key(st) in _ZERO_KEYS
            or st.bytes_per_elem <= 0.0
            or (
                val is not None
                and (
                    val.storage_codec == StorageCodec.ZERO
                    or _is_zero_codec_expr(val_ce if isinstance(val_ce, CodecExpr) else None)
                )
            )
        )
        if is_zero_edge:
            nbytes = 0
        elif name in weight_set and val is not None and val.nbytes > 0:
            # Preserve exact weight-only codec storage size when explicit wcodec
            if (
                "wcodec_linear" in weight_consumer_kinds.get(name, set())
                or val.storage_codec not in (StorageCodec.BF16, StorageCodec.STREAM_LUT_I8)
            ):
                nbytes = int(val.nbytes)
            else:
                nbytes = _compute_edge_nbytes(nel, st)
        elif val is not None and val.nbytes > 0 and (
            int(val.mg_dtype) in (3, 4)
            or st.exec_codomain in ("i32", "u32", "i64")
            or st == _infer_external_value_state(val)
        ):
            nbytes = int(val.nbytes)
        else:
            nbytes = _compute_edge_nbytes(nel, st)
        edge_nbytes_map[name] = nbytes

        if (
            name not in input_set
            and name not in output_set
            and name not in weight_set
            and name not in persistent_edge_set
        ):
            def_s = first_write_step[name]
            use_s = max(def_s, last_read_step.get(name, def_s))
            intermediate_names.append(name)
            lifetimes.append(
                BufferLifetime(
                    buf_id=name,
                    size_bytes=nbytes,
                    def_step=def_s,
                    last_use_step=use_s,
                    align_bytes=256,
                    pinned=False,
                    remat_cost_us=edge_producer_us.get(name, 0.0),
                )
            )

    def _persistent_edge_size(ename: str) -> int:
        if ename in edge_nbytes_map:
            return edge_nbytes_map[ename]
        val = ir_graph.values.get(ename)
        if val is not None and val.nbytes > 0:
            return int(val.nbytes)
        _, nel = _infer_edge_shape_and_elems(ename, ir_graph.values)
        st = _infer_external_value_state(val) if val is not None else STD_BF16_STATE
        return _compute_edge_nbytes(nel, st)

    resolved_ports: list[PersistentStatePort] = list(persistent_ports)
    seen_state_pairs = {(p.in_edge, p.out_edge) for p in resolved_ports}
    for in_e, out_e in state_pairs:
        if (in_e, out_e) not in seen_state_pairs:
            resolved_ports.append(
                PersistentStatePort(
                    port_id=f"state_{in_e}",
                    in_edge=in_e,
                    out_edge=out_e,
                    size_bytes=max(_persistent_edge_size(in_e), _persistent_edge_size(out_e)),
                )
            )
            seen_state_pairs.add((in_e, out_e))

    all_scratch_specs: list[OpScratchSpec] = []
    for op_step, sop in enumerate(final_ops):
        op_specs = _infer_solved_op_scratch_specs(op_step, sop, edge_shape)
        if op_specs:
            all_scratch_specs.extend(op_specs)
            final_ops[op_step] = dc_replace(
                sop, scratch_ids=tuple(sp.scratch_id for sp in op_specs)
            )

    all_lifetimes: tuple[BufferLifetime, ...] = (
        tuple(lifetimes) + scratch_specs_to_lifetimes(all_scratch_specs)
    )
    arena_plan = pass_allocate_wave_arena_slots(
        all_lifetimes,
        max_activation_bytes=memory_budget_bytes,
    )

    # Step 4: Verify fail-closed invariants (arena safety + state equality)
    is_safe, violations = verify_wave_slab_safety(arena_plan, all_lifetimes)
    if not is_safe:
        raise RuntimeError(
            "SolvedTileGraph WaveArenaIR verification failed: " + "; ".join(violations)
        )

    slot_by_id = {s.buf_id: s for s in arena_plan.buffer_slots}
    scratch_offsets: dict[str, int] = {
        sp.scratch_id: int(slot_by_id[sp.scratch_id].byte_offset)
        for sp in all_scratch_specs
        if sp.scratch_id in slot_by_id
    }

    checkpoint_set = set(arena_plan.checkpoint_ids)
    final_edges: dict[str, SolvedTileEdge] = {}
    for name in referenced_order:
        is_in = name in input_set
        is_out = name in output_set
        is_w = name in weight_set
        if is_in or is_out or is_w or name in persistent_edge_set:
            arena_off = -1
        else:
            slot = arena_plan.slot_for_buffer(name)
            if slot is None:
                if name in checkpoint_set:
                    arena_off = -1
                else:
                    raise RuntimeError(
                        f"SolvedTileGraph invariant violation: intermediate edge {name!r} "
                        "has no WaveArenaIR slot assignment"
                    )
            else:
                arena_off = int(slot.byte_offset)
                if arena_off < 0:
                    raise RuntimeError(
                        f"SolvedTileGraph invariant violation: intermediate edge {name!r} "
                        f"received negative arena_offset_bytes={arena_off}"
                    )
        final_edges[name] = SolvedTileEdge(
            name=name,
            shape=edge_shape.get(name, ()),
            num_elems=edge_elems.get(name, 0),
            state=edge_state[name],
            nbytes=edge_nbytes_map[name],
            arena_offset_bytes=arena_off,
            is_input=is_in,
            is_output=is_out,
            is_weight=is_w,
            producer_op_id=edge_producer.get(name),
        )

    for op in final_ops:
        for e_idx, e_name in enumerate(op.in_edges):
            if e_name not in final_edges:
                raise RuntimeError(
                    f"SolvedTileGraph invariant violation: op {op.op_id!r} references "
                    f"unknown input edge {e_name!r}"
                )
            edge = final_edges[e_name]
            if edge.is_weight or edge.state.exec_codomain in ("i32", "u32", "i64"):
                continue
            if op.op_kind in _AOT_PASSTHROUGH_OPS and edge.state.is_identity_basis:
                continue
            if op.op_kind in _C2_SCAN_OPS and e_idx == 0 and len(op.in_edges) >= 2 and edge.state == STD_F32_STATE:
                continue
            if edge.state != op.in_state:
                raise RuntimeError(
                    f"SolvedTileGraph representation mismatch at op {op.op_id!r} "
                    f"({op.op_kind}): input edge {e_name!r} has state {edge.state.pretty()} "
                    f"!= op.in_state {op.in_state.pretty()}"
                )

    for name in intermediate_names:
        if name not in checkpoint_set and final_edges[name].arena_offset_bytes < 0:
            raise RuntimeError(
                f"SolvedTileGraph invariant violation: intermediate edge {name!r} "
                "must have arena_offset_bytes >= 0"
            )

    fused_seam_count = sum(1 for s in dp_plan.seams if s.fused)
    materialized_seam_count = sum(1 for op in final_ops if op.is_inserted_seam)
    is_apple_node = "metal" in node.backend.lower() or node.backend.lower().startswith(("as5", "apple"))
    sync_edges = derive_sync_edges_from_ops(final_ops, is_apple=is_apple_node)

    return SolvedTileGraph(
        node_sku=node.sku_id,
        ops=tuple(final_ops),
        edges=final_edges,
        input_edges=tuple(input_edge_list),
        output_edges=tuple(output_edge_list),
        weight_edges=tuple(weight_edge_list),
        arena_plan=arena_plan,
        total_arena_bytes=int(arena_plan.peak_activation_bytes),
        dp_plan=dp_plan,
        fused_seam_count=fused_seam_count,
        materialized_seam_count=materialized_seam_count,
        eliminated_seam_bytes=int(dp_plan.eliminated_seam_bytes),
        eliminated_seam_us=float(dp_plan.eliminated_seam_us),
        scratch_specs=tuple(all_scratch_specs),
        scratch_offsets=scratch_offsets,
        buffer_lifetimes=all_lifetimes,
        persistent_state_ports=tuple(resolved_ports),
        egraph_report=egraph_report,
        extensive_digest=eff_digest,
        timing_duals_summary=eff_duals_summary,
        sync_edges=sync_edges,
    )


def compile_coded_ir_to_solved_tile_graph(
    coded_ir: CodedIR,
    node_arch: NodeArch,
    *,
    candidate_states: Sequence[EdgeReprState] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    memory_budget_bytes: int | None = None,
    enforce_weight_basis: bool = True,
    run_egraph: bool = True,
    state_pairs: Sequence[tuple[str, str]] = (),
    persistent_ports: Sequence[PersistentStatePort] = (),
    timing_duals: Mapping[str, EdgeTimingDual] | None = None,
    cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
) -> SolvedTileGraph:
    """Strictly sealed ``CodedIR -> SolvedTileGraph`` lowering boundary.

    Verifies ``require_coded_ir(coded_ir)``, propagates solved ``CodecExpr`` edge states
    and ``ATOM_ZERO`` zero-byte elision into ``graph_lowering_dp``, and seals
    ``coded_ir.alg_ir.structural_hash()`` onto ``SolvedTileGraph.extensive_digest``.
    """
    cir = require_coded_ir(coded_ir)
    mesh_graph = coded_ir_to_mesh_ir_graph(cir)
    pinned: dict[str, EdgeReprState] = {
        eid: edge_repr_state_from_codec(rep.codec, is_measure_zero=rep.is_measure_zero)
        for eid, rep in cir.representations.items()
    }
    base_cands: tuple[EdgeReprState, ...] = (
        tuple(dict.fromkeys(candidate_states))
        if candidate_states is not None
        else default_candidate_states_for_node(node_arch)
    )
    extra_cands = tuple(
        s for s in dict.fromkeys(pinned.values()) if s != STD_ZERO_STATE and s not in base_cands
    )
    eff_cands = (*base_cands, *extra_cands)
    duals_src = timing_duals if timing_duals is not None else (cir.alg_ir.timing_duals or None)
    if duals_src:
        dual_link_bws = [float(d.link_gbs) for d in duals_src.values() if float(getattr(d, "link_gbs", 0.0)) > 0.0]
        if dual_link_bws and "link_gbs" not in mesh_graph.metadata:
            mesh_graph.metadata["link_gbs"] = min(dual_link_bws)
    duals_summary: dict[str, dict[str, Any]] | None = {
        eid: {
            "shadow_price_us_per_byte": round(float(d.shadow_price_us_per_byte), 12),
            "slack_us": round(float(d.slack_us), 6),
            "contended_units": tuple(d.contended_units),
            "is_critical": bool(d.is_critical),
        }
        for eid, d in duals_src.items()
    } if duals_src else None
    return compile_to_solved_tile_graph(
        mesh_graph,
        node_arch,
        candidate_states=eff_cands,
        input_names=input_names,
        output_names=output_names,
        memory_budget_bytes=memory_budget_bytes,
        enforce_weight_basis=enforce_weight_basis,
        run_egraph=run_egraph,
        state_pairs=state_pairs,
        persistent_ports=persistent_ports,
        pinned_edge_states=pinned,
        extensive_digest=cir.alg_ir.structural_hash(),
        timing_duals_summary=duals_summary,
        cluster=cluster,
        dma_caps=dma_caps,
        fabric=fabric,
        transport_profile=transport_profile,
    )


__all__ = [
    "EdgeReprState", "GraphLoweringPlan", "HAD64_BF16_STATE", "HAD64_FP8_STATE",
    "HAD64_I8_STATE", "OpNodeLoweringChoice", "STD_BF16_STATE", "STD_F32_STATE",
    "STD_FP8_STATE", "STD_I32_STATE", "STD_I8_STATE", "STD_ZERO_STATE",
    "SeamTransition", "SolvedTileEdge", "SolvedTileGraph", "SolvedTileOp",
    "check_op_state_legality", "compile_coded_ir_to_solved_tile_graph",
    "compile_to_solved_tile_graph", "default_candidate_states_for_node",
    "edge_repr_state_from_codec", "estimate_seam_transition_us",
    "solve_graph_lowering_plan",
]
