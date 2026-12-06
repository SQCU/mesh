# SPDX-License-Identifier: Apache-2.0
"""Graph-Level ``(Basis, Gauge, Codec)`` Seam DP & Multi-ISA Lowering Planner.

Unifies phantom ``AlgebraicFrame`` (``basis_gauge_types.py``), ``TileMonoidProgram``
multi-ISA Pareto selection (``tile_monoid_ir.py``), and ``WaveArenaIR`` allocation
into a pure seam-DP compiler emitting ``SolvedTileGraph`` (with ``sync_edges`` and
``error_budget``). Zero AOT passthrough ops (``_AOT_PASSTHROUGH_OPS = frozenset()``).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace as dc_replace
from typing import Any

from .basis_gauge_types import (
    FWHT64_BASIS_TYPE, IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, AlgebraicFrame,
    BasisGaugeTypeError, BasisType, DiagGauge, ErrorBudget, ErrorCertificate,
    Fwht64Basis, GaugeType, IdentityBasis, MonoidKind, RopeBasis, ScanGainMode,
    SyncEdge, UnitGauge, check_add, check_c0_order_monoid, check_c1_monoid,
    check_c2_affine_scan, check_c2_matrix_scan, check_rms_norm,
    derive_sync_edges_from_ops, parse_scan_gain_mode,
)
from .bisim_rewrites import canonicalize_graph_via_egraph
from .codec_algebra import ATOM_ZERO, RAD_FWHT64_BASIS, CodecExpr, DataDomain, StorageCodec
from .contract_ir import (
    MixedTensorDomain, StreamingSoftmaxContract, TensorAtom, TensorContract, row_major_strides,
)
from .hardware_model import (
    ClusterGraph, DmaDriverCaps, HwOperand, NodeArch, TransportProfile, resolve_transport_profile,
)
from .magnitude_ir import (
    CodedIR, EdgeTimingDual, _decompose_codec_for_lowering, _is_zero_codec_expr,
    coded_ir_to_mesh_ir_graph, require_coded_ir,
)
from .numerics_ir import (
    IRNode, IRValue, MG_BUF_WEIGHT, MG_OP_AIR_KERNEL, MG_OP_ALLREDUCE, MG_OP_CONCAT,
    MG_OP_CROSSING_SUM_NORM, MG_OP_CROSSING_SUM_SCONV, MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_ELEMENTWISE, MG_OP_EMBEDDING, MG_OP_EP_RDMA_COMBINE, MG_OP_EP_RDMA_DISPATCH,
    MG_OP_GATE_UP_ACT, MG_OP_GATHER_ROWS, MG_OP_HEAD_NORM_ROPE, MG_OP_HIER_SOFTMAX_REDUCE,
    MG_OP_INKLING2_DENSE_ATTN_FWD, MG_OP_INKLING2_SPLIT_ATTN_FWD, MG_OP_KV_SDPA_DECODE,
    MG_OP_LINEAR, MG_OP_LINEAR_DW, MG_OP_LINEAR_DX, MG_OP_LINEAR_PUBLISH,
    MG_OP_LM_HEAD_TOPK_CE_BWD, MG_OP_LOOP_GATE_NORM, MG_OP_MOE_GROUPED_WCODEC,
    MG_OP_MOE_GROUPED_WCODEC_PUBLISH, MG_OP_MP_NORM, MG_OP_OPT_ADAMW, MG_OP_OPT_MUON_NS,
    MG_OP_PAGED_MIXED_ATTENTION, MG_OP_RECURRENT_CARRY_STEP, MG_OP_RMS_NORM,
    MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_TRANSPOSE, MG_OP_VOCAB_ARGMAX,
    MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_WEIGHT_RING_FETCH,
    MG_OP_ZERO_F32, MeshIRGraph,
)
from .tile_monoid_ir import (
    AffineGuard, EpilogueNode, LayoutMorphism, LoweringISA, MapCoordNode, MonoidFoldNode,
    ParetoTilePlan, TensorType, TileMonoidProgram, lift_affine_scan_to_tile_ir,
    lift_contract_to_tile_ir, lift_matrix_scan_to_tile_ir, lift_pointwise_to_tile_ir,
    lift_repr_convert_to_tile_ir, lift_rms_norm_to_tile_ir, lift_rope_to_tile_ir,
    lift_streaming_softmax_to_tile_ir, lift_welford_to_tile_ir,
    pass_elaborate_multi_stratum_domains, pass_select_pareto_tile_plans, sum_monoid,
)
from .wave_arena_ir import (
    BufferLifetime, OpScratchSpec, PersistentStatePort, ProgramPageTableEntry, WaveArenaPlan,
    infer_op_scratch_specs, pass_allocate_wave_arena_slots, scratch_specs_to_lifetimes,
    verify_wave_slab_safety,
)

# ---------------------------------------------------------------------------
# 1. Factored EdgeReprState & Plan Dataclasses
# ---------------------------------------------------------------------------

_CODOMAIN_BPE: dict[str, float] = {"f32": 4.0, "fp32": 4.0, "i32": 4.0, "u32": 4.0, "i64": 8.0, "bf16": 2.0, "f16": 2.0, "fp16": 2.0, "mpp_f16": 2.0, "i8": 1.0, "int8": 1.0, "mpp_i8": 1.0, "had_int8": 1.0, "fp8": 1.0, "fp8_e4m3": 1.0, "mxfp8": 1.0, "had_fp8": 1.0, "i6": 0.75, "int6": 0.75, "had_int6": 0.75, "i4": 0.5, "int4": 0.5, "had_int4": 0.5, "fp4": 0.5, "nvfp4": 0.5, "nvfp4_e2m1": 0.5, "zero": 0.0, "null": 0.0, "null_support": 0.0, "atom_zero": 0.0}
_CODOMAIN_ATOM: dict[str, TensorAtom] = {"f32": TensorAtom.FP32, "fp32": TensorAtom.FP32, "i32": TensorAtom.FP32, "u32": TensorAtom.FP32, "i64": TensorAtom.FP32, "bf16": TensorAtom.BF16, "f16": TensorAtom.BF16, "fp16": TensorAtom.BF16, "mpp_f16": TensorAtom.BF16, "i8": TensorAtom.INT8_SYM, "int8": TensorAtom.INT8_SYM, "mpp_i8": TensorAtom.INT8_SYM, "had_int8": TensorAtom.INT8_SYM, "fp8": TensorAtom.FP8_E4M3, "fp8_e4m3": TensorAtom.FP8_E4M3, "mxfp8": TensorAtom.FP8_E4M3, "had_fp8": TensorAtom.FP8_E4M3, "i4": TensorAtom.INT4_SYM, "int4": TensorAtom.INT4_SYM, "had_int4": TensorAtom.INT4_SYM, "fp4": TensorAtom.NVFP4_E2M1, "nvfp4": TensorAtom.NVFP4_E2M1, "nvfp4_e2m1": TensorAtom.NVFP4_E2M1, "zero": TensorAtom.ZERO, "null": TensorAtom.ZERO, "null_support": TensorAtom.ZERO, "atom_zero": TensorAtom.ZERO}
_QUANT_FP8_KEYS = frozenset({"fp8", "fp8_e4m3", "mxfp8", "had_fp8"})
_QUANT_I8_KEYS = frozenset({"i8", "int8", "mpp_i8", "had_int8"})
_QUANT_FP4_KEYS = frozenset({"fp4", "nvfp4", "nvfp4_e2m1", "i4", "int4", "had_int4"})
_QUANT_I6_KEYS = frozenset({"i6", "int6", "had_int6"})
_BF16_KEYS = frozenset({"bf16", "f16", "fp16", "mpp_f16", "had_bf16"})
_F32_KEYS = frozenset({"f32", "fp32"})
_ZERO_KEYS = frozenset({"zero", "null", "null_support", "atom_zero"})
_QUANT_ALL_KEYS = _QUANT_FP8_KEYS | _QUANT_I8_KEYS | _QUANT_FP4_KEYS | _QUANT_I6_KEYS


@dataclass(frozen=True)
class EdgeReprState:
    basis: BasisType = IDENTITY_BASIS_TYPE
    gauge: GaugeType = UNIT_GAUGE_TYPE
    exec_codomain: str = "bf16"
    codec_label: str = "bf16"

    frame = property(lambda self: AlgebraicFrame(self.basis, self.gauge))
    is_identity_basis = property(lambda self: isinstance(self.basis, IdentityBasis))
    is_fwht64 = property(lambda self: isinstance(self.basis, Fwht64Basis))
    is_rope = property(lambda self: isinstance(self.basis, RopeBasis))
    bytes_per_elem = property(lambda self: _CODOMAIN_BPE.get(self.exec_codomain.strip().lower(), _CODOMAIN_BPE.get(self.codec_label.strip().lower(), 2.0)))
    tensor_atom = property(lambda self: _CODOMAIN_ATOM.get(self.exec_codomain.strip().lower(), _CODOMAIN_ATOM.get(self.codec_label.strip().lower(), TensorAtom.BF16)))

    def pretty(self) -> str:
        return f"({self.basis.pretty()}, {self.gauge.pretty()}, {self.exec_codomain}, {self.codec_label})"


STD_F32_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "f32", "f32")
STD_I32_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "i32", "i32")
STD_BF16_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "bf16", "bf16")
HAD64_BF16_STATE = EdgeReprState(FWHT64_BASIS_TYPE, UNIT_GAUGE_TYPE, "bf16", "had_bf16")
STD_I8_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "i8", "i8")
HAD64_I8_STATE = EdgeReprState(FWHT64_BASIS_TYPE, UNIT_GAUGE_TYPE, "i8", "had_int8")
STD_FP8_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "fp8", "mxfp8")
HAD64_FP8_STATE = EdgeReprState(FWHT64_BASIS_TYPE, UNIT_GAUGE_TYPE, "fp8", "had_fp8")
STD_ZERO_STATE = EdgeReprState(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE, "zero", "zero")


def edge_repr_state_from_codec(codec: CodecExpr, *, is_measure_zero: bool = False) -> EdgeReprState:
    _, _, in_had, _, exec_cod, label, unfolded_diag = _decompose_codec_for_lowering(codec, is_zero=is_measure_zero)
    return STD_ZERO_STATE if exec_cod == "zero" else EdgeReprState(FWHT64_BASIS_TYPE if in_had else IDENTITY_BASIS_TYPE, DiagGauge("coded", positive=True) if unfolded_diag else UNIT_GAUGE_TYPE, exec_cod, label)


def default_candidate_states_for_node(node: NodeArch) -> tuple[EdgeReprState, ...]:
    return (STD_BF16_STATE, HAD64_BF16_STATE, *((HAD64_I8_STATE,) if node.supports_mma(HwOperand.I8) else ()), *((STD_FP8_STATE, HAD64_FP8_STATE) if node.supports_mma(HwOperand.FP8) else ()))


@dataclass(frozen=True)
class OpNodeLoweringChoice:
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
    src_node: str
    dst_node: str
    src_state: EdgeReprState
    dst_state: EdgeReprState
    transition_us: float
    fused: bool
    reason: str


@dataclass(frozen=True)
class GraphLoweringPlan:
    node_sku: str
    choices: dict[str, OpNodeLoweringChoice]
    seams: tuple[SeamTransition, ...]
    total_est_us: float
    eliminated_seam_bytes: int
    eliminated_seam_us: float

    def to_summary_dict(self) -> dict[str, Any]:
        fused = sum(1 for s in self.seams if s.fused)
        return {"node_sku": self.node_sku, "num_nodes": len(self.choices), "num_seams": len(self.seams), "fused_seams": fused, "zero_copy_seams": sum(1 for s in self.seams if s.src_state == s.dst_state), "materialized_seams": len(self.seams) - fused, "total_est_us": round(self.total_est_us, 4), "eliminated_seam_bytes": int(self.eliminated_seam_bytes), "eliminated_seam_us": round(self.eliminated_seam_us, 4), "node_isas": {nid: ch.isa.value for nid, ch in self.choices.items()}, "node_states": {nid: {"op_kind": ch.op_kind, "input_state": ch.input_state.pretty(), "output_state": ch.output_state.pretty(), "isa": ch.isa.value, "node_est_us": round(ch.node_est_us, 4), "fused_boundary_pack": ch.fused_boundary_pack} for nid, ch in self.choices.items()}}


# ---------------------------------------------------------------------------
# 2. Algebraic Legality, Op Taxonomy (ZERO AOT Passthrough Ops!), & Seam Cost
# ---------------------------------------------------------------------------

_AOT_PASSTHROUGH_OPS: frozenset[str] = frozenset()
_LINEAR_C0_OPS = frozenset({"linear", "gemm", "wcodec_linear", "moe", "gate_up_act", "dual_contract_act", "linear_dx", "linear_dw"})
_ATTN_OPS = frozenset({"attention", "streaming_softmax", "online_softmax", "draft_gather_gqa_fwd"})
_EPILOGUE_CAPABLE_OPS = frozenset({"rms_norm", "welford", "layer_norm", "swiglu", "geglu", "gate_up_act", "dual_contract_act", "linear", "gemm", "wcodec_linear", "moe", "linear_dx", "linear_dw", "attention", "streaming_softmax", "draft_gather_gqa_fwd"})
_NONLINEAR_COORD_OPS = frozenset({"swiglu", "geglu", "silu", "gelu", "relu", "tanh", "sigmoid", "softcap", "mul", "elementwise_nonlin", "bias_add"})
_C2_SCAN_OPS = frozenset({"c2_affine_scan", "affine_scan", "c2_diag", "c2_scalar"})
_INDEX_MAP_OPS = frozenset({"embedding", "gather_rows", "transpose", "concat", "pack_domain", "lm_head_topk_ce_bwd", "opt_adamw", "opt_muon_ns"})
_POINTWISE_LIFT_OPS = frozenset({"elementwise", "pointwise", "add", "c0_add", "residual_add", "bias_add", "sub", "mul", "silu", "gelu", "relu", "scale", "add_scale", "res_scale", "tanh", "sigmoid", "softcap", "copy", "cast", "zero_f32", "swiglu", "geglu"})
_MG_OP_KIND_MAP: dict[int, str] = {
    MG_OP_LINEAR_DX: "linear_dx", MG_OP_LINEAR_DW: "linear_dw",
    MG_OP_EMBEDDING: "embedding", MG_OP_GATHER_ROWS: "gather_rows",
    MG_OP_TRANSPOSE: "transpose", MG_OP_CONCAT: "concat", MG_OP_ZERO_F32: "zero_f32",
    MG_OP_ALLREDUCE: "transfer", MG_OP_ROUTER_SUBSPACE_ALLREDUCE: "transfer",
    MG_OP_EP_RDMA_DISPATCH: "transfer", MG_OP_EP_RDMA_COMBINE: "transfer",
    MG_OP_HIER_SOFTMAX_REDUCE: "transfer", MG_OP_WEIGHT_RING_FETCH: "transfer",
    MG_OP_CROSSING_SUM_NORM: "transfer", MG_OP_CROSSING_SUM_SCONV: "transfer",
    MG_OP_HEAD_NORM_ROPE: "rope", MG_OP_DRAFT_GATHER_GQA_FWD: "draft_gather_gqa_fwd",
    MG_OP_LM_HEAD_TOPK_CE_BWD: "lm_head_topk_ce_bwd", MG_OP_OPT_ADAMW: "opt_adamw", MG_OP_OPT_MUON_NS: "opt_muon_ns",
}
_EW_SUB_TO_KIND = {0: "add", 1: "mul", 2: "scale", 3: "add_scale", 4: "gelu", 5: "silu", 6: "relu", 7: "copy", 8: "elementwise_nonlin", 9: "res_scale", 10: "tanh", 11: "softcap", 12: "sigmoid", 13: "sub", 14: "elementwise_nonlin", 15: "elementwise_nonlin"}
_HADAMARD_STORAGE_CODECS = frozenset({StorageCodec.HAD_INT4, StorageCodec.SEL2_HAD_INT4, StorageCodec.HAD_INT6, StorageCodec.HAD_INT8, StorageCodec.LUT4_16, StorageCodec.BS46, StorageCodec.INT4_RHT_ZP, StorageCodec.SEL2_HAD_INT6})


def _codomain_key(state: EdgeReprState) -> str:
    cod = state.exec_codomain.strip().lower()
    return cod if (cod in _CODOMAIN_BPE or cod in _BF16_KEYS) else state.codec_label.strip().lower()


def _eff_dram_bytes_per_us(node: NodeArch) -> float:
    return max(1e-6, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency) * 1e3)


def check_op_state_legality(
    op_kind: str, state: EdgeReprState, *, gain_mode: ScanGainMode = ScanGainMode.SCALAR,
    monoid_kind: MonoidKind | None = None, scalar_norm_weight: bool = False, wire_hadamard_legal: bool = True,
) -> AlgebraicFrame:
    """Fail-closed Phase-1 ``Basis x Gauge`` legality check for an op consuming ``state``."""
    kind, frame = op_kind.strip().lower(), state.frame
    if monoid_kind is not None:
        if monoid_kind in (MonoidKind.C0_MAX, MonoidKind.C0_MIN): return check_c0_order_monoid(frame, monoid_kind)
        if monoid_kind is MonoidKind.C2_AFFINE_SCAN: return check_c2_affine_scan(frame, gain_mode=gain_mode)
        if monoid_kind is MonoidKind.C2_MATRIX_SCAN: return check_c2_matrix_scan(frame)
        if monoid_kind in (MonoidKind.C1_ONLINE_SOFTMAX, MonoidKind.C1_ONLINE_LSE, MonoidKind.C1_WELFORD): return check_c1_monoid(frame, monoid_kind)
    if kind in _C2_SCAN_OPS: return check_c2_affine_scan(frame, gain_mode=ScanGainMode.DIAG if kind == "c2_diag" else (ScanGainMode.SCALAR if kind == "c2_scalar" else gain_mode))
    if kind in ("c2_matrix_scan", "matrix_scan"): return check_c2_matrix_scan(frame)
    if kind in ("c0_max", "c0_min", "argmax", "topk", "sample"): return check_c0_order_monoid(frame, MonoidKind.C0_MIN if kind == "c0_min" else MonoidKind.C0_MAX)
    if kind in _ATTN_OPS:
        checked = check_c1_monoid(frame, MonoidKind.C1_ONLINE_SOFTMAX)
        if not frame.is_unit_gauge: raise BasisGaugeTypeError(f"{kind} requires Unit gauge, got {frame.pretty()}", op=kind, expected="(Identity|FWHT64, Unit)", actual=frame.pretty())
        return checked
    if kind in ("rms_norm", "welford", "layer_norm"):
        checked = check_rms_norm(frame)
        if not scalar_norm_weight and not frame.is_identity_basis: raise BasisGaugeTypeError(f"{kind} with affine weight requires Identity basis, got {frame.pretty()}", op=kind, expected="(Identity, Unit)", actual=frame.pretty())
        return check_c1_monoid(checked, MonoidKind.C1_WELFORD) if kind == "welford" else checked
    if kind in _NONLINEAR_COORD_OPS:
        if not frame.is_identity_basis or not frame.is_unit_gauge: raise BasisGaugeTypeError(f"Nonlinear op {kind!r} requires (Identity, Unit), got {frame.pretty()}", op=kind, expected="(Identity, Unit)", actual=frame.pretty())
        return frame
    if kind in _LINEAR_C0_OPS:
        if isinstance(frame.basis, RopeBasis): raise BasisGaugeTypeError(f"{kind} cannot absorb position-dependent {frame.basis.pretty()}", op=kind, expected="Identity|FWHT64", actual=frame.pretty())
        return frame
    if kind == "transfer":
        if isinstance(frame.basis, RopeBasis) or (not wire_hadamard_legal and not frame.is_identity_basis): raise BasisGaugeTypeError(f"transfer illegal frame {frame.pretty()}", op=kind, expected="(Identity, Unit)", actual=frame.pretty())
        return check_add(frame, frame, op_name=kind)
    return check_add(frame, frame, op_name=kind) if kind in ("add", "c0_add", "residual_add", "elementwise", "copy") else frame


def _describe_seam_change(src: EdgeReprState, dst: EdgeReprState, *, fused: bool) -> str:
    parts = [p for p in (("enter_fwht64" if (src.is_identity_basis and dst.is_fwht64) else ("exit_fwht64" if (src.is_fwht64 and dst.is_identity_basis) else "basis_cast")) if src.basis != dst.basis else "", "gauge_scale" if src.gauge != dst.gauge else "", f"{src.exec_codomain}_to_{dst.exec_codomain}" if (src.exec_codomain != dst.exec_codomain or src.codec_label != dst.codec_label) else "") if p]
    return f"{'fused_epilogue' if fused else 'materialized_seam'}_{'_'.join(parts)}" if parts else "zero_copy_identity_seam"


def estimate_seam_transition_us(
    src_state: EdgeReprState, dst_state: EdgeReprState, num_elems: int, node: NodeArch, *,
    producer_supports_fused_epilogue: bool = False, consumer_op_kind: str = "",
    consumer_gain_mode: ScanGainMode = ScanGainMode.SCALAR, consumer_monoid_kind: MonoidKind | None = None,
    consumer_scalar_norm_weight: bool = False, consumer_wire_hadamard_legal: bool = True,
) -> tuple[float, bool, str]:
    if consumer_op_kind: check_op_state_legality(consumer_op_kind, dst_state, gain_mode=consumer_gain_mode, monoid_kind=consumer_monoid_kind, scalar_norm_weight=consumer_scalar_norm_weight, wire_hadamard_legal=consumer_wire_hadamard_legal)
    if src_state == dst_state: return (0.0, True, "zero_copy_identity_seam")
    n_el, bw = max(1, int(num_elems)), _eff_dram_bytes_per_us(node)
    b_in, b_out = float(n_el) * src_state.bytes_per_elem, float(n_el) * dst_state.bytes_per_elem
    if producer_supports_fused_epilogue and not (src_state.basis != dst_state.basis and (src_state.is_rope or dst_state.is_rope)):
        return (round(0.08 * (b_in / bw), 4), True, _describe_seam_change(src_state, dst_state, fused=True))
    return (round(float(node.launch_alpha_us) + (b_in + b_out) / bw, 4), False, _describe_seam_change(src_state, dst_state, fused=False))


def _seam_materialized_bytes(src: EdgeReprState, dst: EdgeReprState, num_elems: int) -> int:
    return 0 if src == dst else int(round(float(max(1, int(num_elems))) * (src.bytes_per_elem + dst.bytes_per_elem)))


# ---------------------------------------------------------------------------
# 3. MeshIRGraph Node Analysis & Full TileMonoidProgram Lifting (0 Passthrough)
# ---------------------------------------------------------------------------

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
    wire_hadamard_legal: bool = True
    ir_node: IRNode | None = field(default=None, compare=False)


@dataclass(frozen=True)
class _DataEdge:
    src_idx: int
    dst_idx: int
    val_name: str
    num_elems: int


def _is_weight_value(val: IRValue | None) -> bool:
    return val is not None and (val.domain == DataDomain.WEIGHT or val.buf_kind == MG_BUF_WEIGHT)


def _value_elems(val: IRValue | None) -> int:
    if val is None:
        return 0
    return int(math.prod(max(1, int(d)) for d in val.shape)) if val.shape else max(0, int(val.nbytes) // 2)


def _infer_op_kind(ir_node: IRNode) -> str:
    ad, k = ir_node.attrs, int(ir_node.kind)
    if isinstance(ad.get("op_kind"), str) and ad["op_kind"].strip(): return ad["op_kind"].strip().lower()
    if ad.get("collective") or ad.get("transfer_edge"): return "transfer"
    if any(x in ad for x in ("pack_domain", "rmsnorm_pack_domain", "act_mul_pack_domain")): return "pack_domain"
    if "bias_add" in ad: return "bias_add"
    if "chunked_online_lse" in ad: return "lm_head_topk_ce_bwd"
    if "state_update" in ad and (sk := str(getattr(ad["state_update"], "op_kind", "")).strip().lower()) in ("adamw", "muon_ns", "muon_mom_prep"): return "opt_adamw" if sk == "adamw" else "opt_muon_ns"
    if "streaming_softmax" in ad or "streaming_softmax_splitkv" in ad: return "attention"
    if "dual_contract_act" in ad: return "gate_up_act"
    if "affine_scan" in ad or "scan_gain_mode" in ad: return "c2_affine_scan"
    if "matrix_scan" in ad: return "c2_matrix_scan"
    if k in (MG_OP_LINEAR_DX, MG_OP_LINEAR_DW): return _MG_OP_KIND_MAP[k]
    if "contract" in ad: return "wcodec_linear" if ad.get("weight_codec") is not None else "linear"
    if k in _MG_OP_KIND_MAP: return _MG_OP_KIND_MAP[k]
    if isinstance(tp := ad.get("tile_program"), TileMonoidProgram):
        tk, tm = str(tp.kind).strip().lower(), dict(tp.metadata)
        if tk == "transfer" or str(tm.get("op_family", "")).strip().lower() == "transfer": return "transfer"
        if tk in ("streaming_softmax", "affine_scan", "matrix_scan"): return {"streaming_softmax": "attention", "affine_scan": "c2_affine_scan", "matrix_scan": "c2_matrix_scan"}[tk]
        if tk in ("gemm", "grouped_moe", "contract"): return "wcodec_linear" if (k in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH) or ad.get("weight_codec") is not None) else "linear"
        if tk in ("welford", "rms_norm"): return "rms_norm"
        if tk == "pointwise" and (po := str(tm.get("op_kind", "")).strip().lower()): return po
    if k in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH): return "wcodec_linear"
    if k in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH): return "wcodec_linear" if ad.get("weight_codec") is not None else "linear"
    if k in (MG_OP_MOE_GROUPED_WCODEC, MG_OP_MOE_GROUPED_WCODEC_PUBLISH): return "moe"
    if k in (MG_OP_RMS_NORM, MG_OP_MP_NORM, MG_OP_LOOP_GATE_NORM): return "rms_norm"
    if k == MG_OP_GATE_UP_ACT: return "gate_up_act"
    if k in (MG_OP_KV_SDPA_DECODE, MG_OP_PAGED_MIXED_ATTENTION, MG_OP_INKLING2_DENSE_ATTN_FWD, MG_OP_INKLING2_SPLIT_ATTN_FWD): return "attention"
    if k == MG_OP_VOCAB_ARGMAX: return "c0_max"
    if k == MG_OP_RECURRENT_CARRY_STEP: return "c2_affine_scan"
    return _EW_SUB_TO_KIND.get(int(ir_node.u[1]) if len(ir_node.u) > 1 else 0, "elementwise_nonlin") if k == MG_OP_ELEMENTWISE else "elementwise"


def _weight_codec_is_hadamard(wc: Any) -> bool:
    if wc is None: return False
    if callable(unw := getattr(wc, "unwrap_transforms", None)) and any(b == RAD_FWHT64_BASIS or bool(getattr(b, "is_hadamard", False)) for b in getattr(unw(), "ortho_bases", ())): return True
    ib = getattr(wc, "basis", None)
    return ib is not None and (ib == RAD_FWHT64_BASIS or bool(getattr(ib, "is_hadamard", False)))


def _inspect_weight_repr(ir_node: IRNode, values: Mapping[str, IRValue], ec: TensorContract | None) -> tuple[bool, bool, bool, bool, bool, bool, Any]:
    w_val = (values.get(ir_node.inputs[1]) if (len(ir_node.inputs) > 1 and ir_node.inputs[1] is not None) else None) or next((values[inp] for inp in ir_node.inputs if inp is not None and _is_weight_value(values.get(inp))), None)
    wc = ir_node.attrs.get("weight_codec") or (ir_node.attrs.get("codec_expr") if int(ir_node.kind) in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC) else None)
    w_sc, w_ce = _val_storage_codec(w_val), (getattr(w_val, "codec_expr", None) if w_val is not None else None)
    if w_sc == StorageCodec.ZERO or _is_zero_codec_expr(wc if isinstance(wc, CodecExpr) else None) or _is_zero_codec_expr(w_ce if isinstance(w_ce, CodecExpr) else None):
        return False, False, False, True, False, True, (wc if wc is not None else ATOM_ZERO)
    w_b = getattr(w_val, "basis", None) if w_val is not None else None
    w_had = bool((w_val is not None and getattr(w_val, "in_hadamard_basis", False)) or (w_b is not None and (w_b == RAD_FWHT64_BASIS or getattr(w_b, "is_hadamard", False))) or ir_node.attrs.get("in_hadamard_basis", False) or _weight_codec_is_hadamard(wc) or (w_sc in _HADAMARD_STORAGE_CODECS) or (ec is not None and ec.b_domain is not None and any(getattr(s, "basis", "id") == "fwht64" for s in ec.b_domain.strata)))
    w_fp8 = bool(ir_node.attrs.get("fp8_scales") is not None or w_sc == StorageCodec.MXFP8 or (ec is not None and (ec.compute_atom == TensorAtom.FP8_E4M3 or (ec.b_domain is not None and ec.b_domain.primary_atom == TensorAtom.FP8_E4M3))))
    w_i8 = bool(w_sc == StorageCodec.HAD_INT8 or (ec is not None and (ec.compute_atom == TensorAtom.INT8_SYM or (ec.b_domain is not None and ec.b_domain.primary_atom == TensorAtom.INT8_SYM))))
    w_wc = bool(int(ir_node.kind) in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC) or wc is not None or (w_sc is not None and w_sc not in (StorageCodec.BF16, StorageCodec.STREAM_LUT_I8, StorageCodec.MXFP8, StorageCodec.HAD_INT8)))
    return w_had, w_fp8, w_i8, w_wc, bool(w_val is not None and int(w_val.mg_dtype) == 2 and not (w_fp8 or w_i8 or w_wc)), False, wc


def _infer_scan_gain_mode(ir_node: IRNode, op_kind: str) -> ScanGainMode:
    if op_kind in ("c2_diag", "c2_scalar", "c2_matrix_scan", "matrix_scan"):
        return {"c2_diag": ScanGainMode.DIAG, "c2_scalar": ScanGainMode.SCALAR}.get(op_kind, ScanGainMode.MATRIX_WY)
    if isinstance(af := ir_node.attrs.get("affine_scan"), Mapping):
        if "is_block_scalar_gain" in af: return ScanGainMode.SCALAR if bool(af["is_block_scalar_gain"]) else ScanGainMode.DIAG
        if af.get("gain_mode") is not None: return parse_scan_gain_mode(af["gain_mode"])
    if (raw := ir_node.attrs.get("scan_gain_mode", ir_node.attrs.get("gain_mode"))) is not None: return parse_scan_gain_mode(raw)
    if "is_block_scalar_gain" in ir_node.attrs: return ScanGainMode.SCALAR if bool(ir_node.attrs["is_block_scalar_gain"]) else ScanGainMode.DIAG
    if isinstance(tp := ir_node.attrs.get("tile_program"), TileMonoidProgram):
        return ScanGainMode.MATRIX_WY if tp.monoid.combine_kind == "matrix_scan" else (ScanGainMode.SCALAR if tp.monoid.is_block_scalar_gain else ScanGainMode.DIAG)
    return ScanGainMode.DIAG


def _c2_data_input(ir_node: IRNode, values: Mapping[str, IRValue]) -> IRValue | None:
    v0 = values.get(ir_node.inputs[0]) if (ir_node.inputs and ir_node.inputs[0] is not None) else None
    v1 = values.get(ir_node.inputs[1]) if (len(ir_node.inputs) > 1 and ir_node.inputs[1] is not None) else None
    if v1 is not None and not _is_weight_value(v1) and (v0 is None or (v0.shape and v1.shape and int(v1.shape[-1]) >= int(v0.shape[-1])) or (int(v0.mg_dtype) == 2 and int(v1.mg_dtype) != 2)):
        return v1
    return v0 if v0 is not None else v1


def _infer_node_spec(idx: int, ir_node: IRNode, values: Mapping[str, IRValue]) -> _NodeSpec:
    op_kind = _infer_op_kind(ir_node)
    ad = ir_node.attrs
    nid = str(ad.get("node_id", ad.get("name")) or f"n{idx}_{op_kind}")
    tp = ad.get("tile_program") if isinstance(ad.get("tile_program"), TileMonoidProgram) else None
    ec = ad.get("contract") if isinstance(ad.get("contract"), TensorContract) else None
    sc = ad.get("streaming_softmax") if isinstance(ad.get("streaming_softmax"), StreamingSoftmaxContract) else None
    fin = _c2_data_input(ir_node, values) if op_kind in _C2_SCAN_OPS else next((values[nm] for nm in ir_node.inputs if nm is not None and nm in values), None)
    fout = next((values[nm] for nm in ir_node.outputs if nm is not None and nm in values), None)
    batch, m_dim, n_dim, k_dim = int(ad.get("B", ad.get("batch", 1))), int(ad.get("M", ad.get("seq_len", 0))), int(ad.get("N", ad.get("d_state", 0))), int(ad.get("K", 0))
    d_k, kv_len, causal = int(ad.get("D_k", ad.get("head_dim", 128))), int(ad.get("KV_len", ad.get("kv_len", 0))), bool(ad.get("causal", True))
    d_v = int(ad.get("D_v", d_k))

    if ec is not None: batch, m_dim, n_dim, k_dim = max(1, int(ec.total_batch)), max(1, int(ec.M)), max(1, int(ec.N)), max(1, int(ec.K))
    elif sc is not None: batch, m_dim, kv_len, d_k, d_v, n_dim, k_dim, causal = max(1, int(sc.total_batch)), max(1, int(sc.Q_len)), max(1, int(sc.KV_len)), max(1, int(sc.D_k)), max(1, int(sc.D_v)), max(1, int(sc.D_v)), max(1, int(sc.KV_len)), bool(sc.causal)
    elif tp is not None:
        batch, m_dim, n_dim, k_dim, tm = max(1, int(tp.batch)), max(1, int(tp.m)), max(1, int(tp.n)), max(1, int(tp.k)), dict(tp.metadata)
        d_k, d_v = max(1, int(tm.get("D_k", d_k))), max(1, int(tm.get("D_v", d_v)))
        if tp.kind == "streaming_softmax": kv_len = max(1, int(tp.k))
    else:
        ish, osh = (fin.shape if fin is not None else ()), (fout.shape if fout is not None else ())
        if op_kind in _C2_SCAN_OPS:
            if len(ish) >= 3: batch, m_dim, n_dim = max(1, int(math.prod(ish[:-2]))), m_dim or int(ish[-2]), n_dim or int(ish[-1])
            elif len(ish) == 2: m_dim, n_dim = m_dim or int(ish[0]), n_dim or int(ish[1])
            k_dim = m_dim
        elif op_kind in _ATTN_OPS:
            if len(osh) >= 3: batch, m_dim, d_k, d_v = max(1, int(math.prod(osh[:-2]))), m_dim or int(osh[-2]), int(osh[-1]), int(osh[-1])
            elif len(osh) == 2:
                m_dim, hid = m_dim or int(osh[0]), int(osh[1])
                if d_k > 0 and hid >= d_k and hid % d_k == 0: batch, d_v = max(batch, hid // d_k), d_k
                else: d_k = d_v = hid
            kv_len, n_dim, k_dim = kv_len or m_dim or 512, d_v, kv_len or m_dim or 512
        elif op_kind in ("linear_dx", "linear_dw"):
            if len(ir_node.u) >= 3 and min(int(ir_node.u[0]), int(ir_node.u[1]), int(ir_node.u[2])) > 0: m_dim, n_dim, k_dim = int(ir_node.u[0]), int(ir_node.u[1]), int(ir_node.u[2])
            elif op_kind == "linear_dw":
                if len(osh) >= 2: m_dim, n_dim = m_dim or int(osh[-2]), n_dim or int(osh[-1])
                if len(ish) >= 2: k_dim, m_dim = k_dim or int(math.prod(ish[:-1])), m_dim or int(ish[-1])
            else:
                if len(ish) >= 2: m_dim, k_dim = m_dim or int(math.prod(ish[:-1])), k_dim or int(ish[-1])
                if len(osh) >= 2: n_dim = n_dim or int(osh[-1])
        else:
            if len(ish) >= 2:
                if len(ish) >= 3 and op_kind not in ("linear", "gemm", "wcodec_linear", "moe"): batch, m_dim = max(1, int(math.prod(ish[:-2]))), m_dim or int(ish[-2])
                else: m_dim = m_dim or int(math.prod(ish[:-1]))
                k_dim = k_dim or int(ish[-1])
            if len(osh) >= 2: n_dim, m_dim = n_dim or int(osh[-1]), m_dim or int(math.prod(osh[:-1]))

    batch, m_dim = max(1, batch), max(1, m_dim or 64)
    k_dim = max(1, k_dim or n_dim or 256)
    n_dim = max(1, n_dim or k_dim)
    kv_len = max(1, kv_len or m_dim) if op_kind in _ATTN_OPS else kv_len
    out_elems = _value_elems(fout) or (batch * m_dim * n_dim)
    mk = ad.get("monoid_kind") if isinstance(ad.get("monoid_kind"), MonoidKind) else None
    ep_flag = ad.get("producer_supports_fused_epilogue")
    sup_ep = ep_flag if isinstance(ep_flag, bool) else (op_kind in _EPILOGUE_CAPABLE_OPS)
    w_had, w_fp8, w_i8, w_wc, w_f32, w_zero, wc = _inspect_weight_repr(ir_node, values, ec) if op_kind in _LINEAR_C0_OPS else (False, False, False, False, False, False, None)
    in_f32 = bool((fin is not None and int(fin.mg_dtype) == 2) or (fin is None and int(ir_node.mg_dtype) == 2))
    out_f32 = bool((fout is not None and int(fout.mg_dtype) == 2) or (fout is None and int(ir_node.mg_dtype) == 2))
    wire_had = bool(ad["egraph_wire_hadamard_legal"]) if "egraph_wire_hadamard_legal" in ad else not (mk in (MonoidKind.C0_MAX, MonoidKind.C0_MIN) or str(ad.get("monoid_kind", ad.get("monoid", ""))).strip().lower() in ("c0_max", "c0_min", "max", "min"))
    return _NodeSpec(idx, nid, op_kind, batch, m_dim, n_dim, k_dim, out_elems, sup_ep, _infer_scan_gain_mode(ir_node, op_kind), mk, bool(ad.get("scalar_norm_weight", False)), causal, d_k, d_v, kv_len, tp, ec, sc, w_had, w_fp8, w_i8, w_wc, w_f32, w_zero, wc, in_f32, out_f32, wire_had, ir_node)


def _solve_program_and_plan(prog: TileMonoidProgram, node: NodeArch) -> tuple[TileMonoidProgram, ParetoTilePlan]:
    elab = pass_elaborate_multi_stratum_domains(prog, node)
    if not hasattr(elab, "dual_view_morphism"): object.__setattr__(elab, "dual_view_morphism", elab.dual_view_kv)
    solved = pass_select_pareto_tile_plans(elab, node)
    if solved.selected_plan is None: raise RuntimeError(f"pass_select_pareto_tile_plans returned no plan for {prog.name!r} on {node.sku_id!r}")
    return solved, solved.selected_plan


def _build_vector_tile_program(name: str, batch: int, m: int, n: int, in_atom: TensorAtom, out_atom: TensorAtom, expr_kind: str, *, extra_meta: tuple[tuple[str, Any], ...] = ()) -> TileMonoidProgram:
    t_in = TensorType("X", (batch, m, n), MixedTensorDomain.uniform(n, in_atom), LayoutMorphism((batch, m, n), row_major_strides((batch, m, n)), elem_bytes=4 if in_atom is TensorAtom.FP32 else (2 if in_atom is TensorAtom.BF16 else 1)))
    t_out = TensorType("Y", (batch, m, n), MixedTensorDomain.uniform(n, out_atom), LayoutMorphism((batch, m, n), row_major_strides((batch, m, n)), elem_bytes=4 if out_atom is TensorAtom.FP32 else (2 if out_atom is TensorAtom.BF16 else 1)))
    fold = MonoidFoldNode(f"{name}_fold", "col_blk", n, min(64, max(1, n)), sum_monoid(m, n), (MapCoordNode(f"{name}_map", "X", ("row_idx", "col_idx"), expr_kind, guard=AffineGuard.bounds(n)),))
    return TileMonoidProgram(name, "vector", batch, m, n, n, (t_in,), fold, EpilogueNode(f"{name}_ep", ("acc",), "linear_epilogue", out_type=t_out), metadata=extra_meta)


def _rms_epilogue_and_atom(out_state: EdgeReprState, epilogue_ops: tuple[str, ...]) -> tuple[tuple[str, ...], TensorAtom]:
    ep_k, oc = tuple(str(e).strip().lower() for e in epilogue_ops if str(e).strip()), _codomain_key(out_state)
    if "quant_i8" in ep_k or oc in _QUANT_I8_KEYS: return (ep_k if "quant_i8" in ep_k else (*ep_k, "quant_i8"), TensorAtom.INT8_SYM)
    if "quant_fp8" in ep_k or oc in _QUANT_FP8_KEYS: return (ep_k if "quant_fp8" in ep_k else (*ep_k, "quant_fp8"), TensorAtom.FP8_E4M3)
    return ep_k, out_state.tensor_atom


def _can_reuse_attached_program(spec: _NodeSpec, in_state: EdgeReprState, out_state: EdgeReprState, epilogue_ops: tuple[str, ...] = ()) -> bool:
    tp = spec.attached_program
    if tp is None or tp.weight_codec != spec.weight_codec: return False
    kind, tk, tm = spec.op_kind, str(tp.kind).strip().lower(), dict(tp.metadata)
    tf = str(tm.get("op_family", "")).strip().lower()
    if kind in _LINEAR_C0_OPS and ((tk not in ("gemm", "grouped_moe", "contract") and tf not in ("gemm", "gate_up_act", "moe")) or (kind == "linear_dx" and (bool(tm.get("trans_a", False)) or bool(tm.get("trans_b", True)))) or (kind == "linear_dw" and (not bool(tm.get("trans_a", False)) or bool(tm.get("trans_b", True))))): return False
    if kind in _ATTN_OPS and tk not in ("streaming_softmax", "paged_attention") and tf != "attention": return False
    if kind in _C2_SCAN_OPS and (tk != "affine_scan" or bool(tp.monoid.is_block_scalar_gain) != (spec.gain_mode is ScanGainMode.SCALAR)): return False
    if (kind in ("c2_matrix_scan", "matrix_scan") and tk != "matrix_scan") or (kind == "rms_norm" and tk != "rms_norm") or (kind in ("welford", "layer_norm") and tk not in ("rms_norm", "welford") and tf != "rms_norm") or (kind == "rope" and tk != "rope") or (kind in _POINTWISE_LIFT_OPS and tk != "pointwise") or (kind == "transfer" and tk != "transfer" and tf != "transfer"): return False
    want_ep, want_oa = _rms_epilogue_and_atom(out_state, epilogue_ops) if kind == "rms_norm" else (tuple(str(e).strip().lower() for e in epilogue_ops if str(e).strip()), out_state.tensor_atom)
    if (kind == "rms_norm" or want_ep) and tuple(str(e).strip().lower() for e in tm.get("epilogue_op_kinds", ()) if str(e).strip()) != want_ep: return False
    chk_b, wib, wob = (kind in _LINEAR_C0_OPS or kind in _ATTN_OPS), ("fwht64" if in_state.is_fwht64 else "id"), ("fwht64" if out_state.is_fwht64 else "id")
    if tp.inputs:
        idom = tp.inputs[1 if (tk == "affine_scan" and len(tp.inputs) >= 2) else 0].domain
        if idom.primary_atom != in_state.tensor_atom or (chk_b and not all(getattr(s, "basis", "id") == wib for s in idom.strata)): return False
    if tp.epilogue.out_type is not None:
        odom = tp.epilogue.out_type.domain
        if odom.primary_atom != want_oa or (chk_b and not all(getattr(s, "basis", "id") == wob for s in odom.strata)): return False
    return True


def _build_tile_program_for_node(spec: _NodeSpec, in_state: EdgeReprState, out_state: EdgeReprState, epilogue_ops: tuple[str, ...] = ()) -> TileMonoidProgram:
    if spec.attached_program is not None and _can_reuse_attached_program(spec, in_state, out_state, epilogue_ops=epilogue_ops): return spec.attached_program
    ia, oa, kind, ad = in_state.tensor_atom, out_state.tensor_atom, spec.op_kind, (spec.ir_node.attrs if spec.ir_node is not None else {})
    if kind in _LINEAR_C0_OPS:
        a_dom, o_dom = MixedTensorDomain.uniform(spec.k, ia, basis="fwht64" if in_state.is_fwht64 else "id"), MixedTensorDomain.uniform(spec.n, oa, basis="fwht64" if out_state.is_fwht64 else "id")
        ta, tb = (False, False) if kind == "linear_dx" else ((True, False) if kind == "linear_dw" else ((bool(spec.attached_contract.trans_a), bool(spec.attached_contract.trans_b)) if spec.attached_contract is not None else (False, True)))
        a_sh = ((spec.batch, spec.k, spec.m) if ta else (spec.batch, spec.m, spec.k)) if spec.batch > 1 else ((spec.k, spec.m) if ta else (spec.m, spec.k))
        b_sh = ((spec.batch, spec.n, spec.k) if tb else (spec.batch, spec.k, spec.n)) if spec.batch > 1 else ((spec.n, spec.k) if tb else (spec.k, spec.n))
        prog = lift_contract_to_tile_ir(dc_replace(TensorContract.from_matmul(a_sh, b_sh, trans_a=ta, trans_b=tb, a_domain=a_dom, b_domain=a_dom), trans_a=ta, trans_b=tb), out_domain=o_dom)
        return dc_replace(prog, weight_codec=spec.weight_codec) if spec.weight_codec is not None else prog
    if kind in _ATTN_OPS:
        ib = "fwht64" if in_state.is_fwht64 else "id"
        qd, vd = MixedTensorDomain.uniform(spec.d_k, ia, basis=ib), MixedTensorDomain.uniform(spec.d_v, ia, basis=ib)
        return lift_streaming_softmax_to_tile_ir(dc_replace(spec.attached_softmax, q_domain=qd, k_domain=qd, v_domain=vd) if spec.attached_softmax is not None else StreamingSoftmaxContract((spec.batch,), (spec.m * spec.d_k,), (spec.kv_len * spec.d_k,), (spec.kv_len * spec.d_v,), (spec.m * spec.d_v,), spec.m, spec.kv_len, spec.d_k, spec.d_v, spec.d_k, 1, spec.d_k, 1, spec.d_v, 1, spec.d_v, 1, causal=spec.causal, q_domain=qd, k_domain=qd, v_domain=vd))
    if kind in _C2_SCAN_OPS:
        af = ad.get("affine_scan")
        sdir = str((af.get("direction") if isinstance(af, Mapping) else None) or ad.get("scan_direction", ad.get("direction", "forward"))).strip().lower()
        return lift_affine_scan_to_tile_ir(spec.batch, spec.m, spec.n, is_block_scalar_gain=(spec.gain_mode is ScanGainMode.SCALAR), direction=sdir if sdir in ("forward", "reverse") else "forward", atom=ia, name=spec.node_id)
    if kind in ("c2_matrix_scan", "matrix_scan"): return lift_matrix_scan_to_tile_ir(spec.batch, spec.m, spec.d_k, spec.d_v, atom=ia, name=spec.node_id)
    if kind == "rms_norm":
        ep_k, roa = _rms_epilogue_and_atom(out_state, epilogue_ops)
        f0 = float(spec.ir_node.f[0]) if (spec.ir_node is not None and spec.ir_node.f) else 0.0
        return lift_rms_norm_to_tile_ir(spec.batch * spec.m, spec.k, eps=f0 if f0 > 0.0 else float(ad.get("eps", 1e-6)), gemma_offset=bool(ad.get("gemma_offset", False)), in_atom=ia, out_atom=roa, epilogue_ops=tuple(EpilogueNode(f"ep_{i}", ("Y",), ek) for i, ek in enumerate(ep_k)), name=spec.node_id)
    if kind in ("welford", "layer_norm"): return lift_welford_to_tile_ir(spec.batch, spec.m, spec.k, atom=ia, name=spec.node_id)
    if kind == "rope":
        nh = int(ad.get("num_heads", ad.get("num_q_heads", 0))) or 1
        return lift_rope_to_tile_ir(int(ad.get("rows", 0)) or (spec.m if nh > 1 else spec.batch * spec.m), nh, int(ad.get("head_dim", 0)) or spec.n, inverse=bool(ad.get("inverse", ad.get("rope_inverse", False))), atom=ia, name=spec.node_id)
    if kind in _POINTWISE_LIFT_OPS:
        pw = "add" if kind in ("elementwise", "pointwise", "c0_add", "residual_add", "bias_add") else ("copy" if kind == "zero_f32" else kind)
        r_pw, c_pw, fv = max(1, spec.batch * spec.m), max(1, spec.n), (spec.ir_node.f if spec.ir_node is not None else ())
        alpha = float(fv[0]) if len(fv) > 0 else float(ad.get("alpha", 1.0))
        return lift_pointwise_to_tile_ir(max(1, spec.out_elems or (r_pw * c_pw)), pw, rows=r_pw, cols=c_pw, in_atom=ia, out_atom=oa, alpha=1.0 if (alpha == 0.0 and pw not in ("scale", "add_scale", "res_scale")) else alpha, beta=float(fv[1]) if len(fv) > 1 else float(ad.get("beta", 0.0)), epilogue_ops=tuple(EpilogueNode(f"ep_{i}", ("Z",), ek) for i, ek in enumerate(epilogue_ops)), name=spec.node_id)
    return _build_vector_tile_program(spec.node_id, spec.batch, spec.m, spec.n, ia, oa, expr_kind=kind, extra_meta=(("op_family", "c0_index_map"), ("index_map_kind", kind)) if kind in _INDEX_MAP_OPS else ())


# ---------------------------------------------------------------------------
# 4. Node Cost Evaluator, DAG Extraction & Exact Frontier/Viterbi Seam DP
# ---------------------------------------------------------------------------

def _probe_live_mesh0_link_caps() -> tuple[float, float] | None:
    from .bisim_rewrites import _probe_live_mesh0_fabric_stats
    bw, lat, _ = _probe_live_mesh0_fabric_stats()
    return (bw, lat) if (bw is not None and lat is not None) else None


def _seam_convert_isa(node: NodeArch) -> LoweringISA:
    return LoweringISA.APPLE_AIR_SIMT if node.primary_cu.usable_sram_bytes < 64 * 1024 else LoweringISA.SM120_SIMT_JIT


def _evaluate_node_choice(
    spec: _NodeSpec, in_state: EdgeReprState, out_state: EdgeReprState, node: NodeArch,
    plan_cache: dict[tuple[int, TensorAtom, TensorAtom], ParetoTilePlan], *,
    cluster: ClusterGraph | None = None, fabric: Any = None, dma_caps: DmaDriverCaps | None = None,
    transport_profile: TransportProfile | None = None, link_bw_hint_gbs: float | None = None,
) -> tuple[OpNodeLoweringChoice, float]:
    if spec.op_kind == "transfer":
        caps = dma_caps or (DmaDriverCaps.from_transport_profile(transport_profile) if transport_profile is not None else DmaDriverCaps.from_live_mesh0())
        if cluster is not None and cluster.world_size > 1: lbw, llat = max(0.1, float(cluster.topology.bottleneck_rate_gbs(cluster.node_ids))), max(float(cluster.subgroup_diameter_us(cluster.node_ids)), float(caps.hop_alpha_us))
        elif fabric is not None and getattr(fabric, "links", None):
            active = [lk for lk in fabric.links if not getattr(lk, "is_intra_node", False)] or list(fabric.links)
            pos = [b for lk in active if (b := float(lk.effective_bw_gbs()) if callable(getattr(lk, "effective_bw_gbs", None)) else float(getattr(lk, "rate_gbs", 0.0))) > 0.0]
            if not pos: raise ValueError(f"Fabric has no positive-bandwidth links for transfer {spec.node_id!r}")
            lbw, llat = max(0.1, min(pos)), max(max((float(getattr(lk, "latency_us", 0.0)) for lk in active), default=0.0), float(caps.hop_alpha_us))
        elif transport_profile is not None and float(transport_profile.rate_gbs) > 0.0: lbw, llat = max(0.1, float(transport_profile.rate_gbs)), max(float(transport_profile.eff_hop_alpha_us), float(caps.hop_alpha_us))
        elif link_bw_hint_gbs is not None and float(link_bw_hint_gbs) > 0.0: lbw, llat = max(0.1, float(link_bw_hint_gbs)), float(caps.hop_alpha_us)
        elif node.inter_die_links: lbw, llat = max(0.1, float(node.inter_die_bw_gbs)), max(float(lk.latency_us) for lk in node.inter_die_links)
        elif (live := _probe_live_mesh0_link_caps()) is not None: lbw, llat = max(0.1, float(live[0])), max(float(live[1]), float(caps.hop_alpha_us))
        else: lbw, llat = max(0.1, float(node.primary_die.host_dma_bw_gbs or 9.48)), float(caps.hop_alpha_us)
        wb = float(max(1, spec.out_elems)) * in_state.bytes_per_elem * (0.5 if (spec.wire_hadamard_legal and in_state.is_fwht64 and in_state.bytes_per_elem >= 2.0) else 1.0)
        n_pg, bp = max(1, int(math.ceil(wb / float(max(1, int(caps.page_bytes)))))), max(1, int(caps.bulk_stride_pages))
        x_us = round(max(float(node.launch_alpha_us), llat + float(1 + max(1, (n_pg + bp - 1) // bp)) * float(caps.doorbell_alpha_us) + wb / (lbw * 1e3)), 4)
        return (OpNodeLoweringChoice(spec.node_id, spec.op_kind, in_state, out_state, None, _seam_convert_isa(node), x_us, False), 0.0)
    ckey = (spec.idx, in_state.tensor_atom, out_state.tensor_atom)
    if (plan := plan_cache.get(ckey)) is None:
        plan = plan_cache[ckey] = _solve_program_and_plan(_build_tile_program_for_node(spec, in_state, out_state), node)[1]
    bw = _eff_dram_bytes_per_us(node)
    out_bf16_us = (float(spec.out_elems) * 2.0) / bw
    delta_us = (float(spec.out_elems) * (out_state.bytes_per_elem - 2.0)) / bw if (spec.op_kind in _LINEAR_C0_OPS or spec.op_kind in _ATTN_OPS) else ((float(spec.out_elems) * (out_state.bytes_per_elem - in_state.bytes_per_elem)) / bw if spec.op_kind in ("welford", "layer_norm") else 0.0)
    fused_pack, ep_us = False, 0.0
    if spec.op_kind in ("rms_norm", "welford", "layer_norm", "swiglu", "geglu", "gate_up_act", "dual_contract_act"):
        nb = in_state.basis if (spec.op_kind in ("rms_norm", "welford", "layer_norm") and spec.scalar_norm_weight) else IDENTITY_BASIS_TYPE
        if out_state.basis != nb or out_state.bytes_per_elem < 2.0: fused_pack, ep_us = True, 0.08 * out_bf16_us
    elif spec.op_kind in ("linear", "gemm", "wcodec_linear", "moe", "linear_dx", "linear_dw") and (out_state.bytes_per_elem < 2.0 or out_state.is_fwht64):
        fused_pack, ep_us = True, (0.04 if out_state.bytes_per_elem < 2.0 else 0.0) * out_bf16_us
    elif spec.op_kind in _ATTN_OPS and (out_state.basis != in_state.basis or out_state.bytes_per_elem < 2.0):
        fused_pack, ep_us = True, 0.08 * out_bf16_us
    return (OpNodeLoweringChoice(spec.node_id, spec.op_kind, in_state, out_state, plan, plan.lowering_isa, round(max(float(node.launch_alpha_us), float(plan.est_us) + delta_us + ep_us), 4), fused_pack), round(ep_us, 4))


def _node_legal_input_states(spec: _NodeSpec, cand_tuple: tuple[EdgeReprState, ...], *, enforce_weight_basis: bool = True, pinned_in: EdgeReprState | None = None) -> list[EdgeReprState]:
    pool = list(cand_tuple)
    if pinned_in is not None and pinned_in != STD_ZERO_STATE and pinned_in not in pool: pool.append(pinned_in)
    if (spec.in_is_f32 or spec.w_is_f32) and STD_F32_STATE not in pool: pool.append(STD_F32_STATE)
    if spec.w_is_i8 and not spec.w_is_had and STD_I8_STATE not in pool and any(_codomain_key(s) in _QUANT_I8_KEYS for s in pool): pool.append(STD_I8_STATE)
    legal, last_err = [], None
    for st in pool:
        try:
            check_op_state_legality(spec.op_kind, st, gain_mode=spec.gain_mode, monoid_kind=spec.monoid_kind, scalar_norm_weight=spec.scalar_norm_weight, wire_hadamard_legal=spec.wire_hadamard_legal)
            legal.append(st)
        except BasisGaugeTypeError as exc: last_err = exc
    if not legal: raise last_err if last_err is not None else BasisGaugeTypeError(f"No legal EdgeReprState for {spec.node_id!r} ({spec.op_kind})", op=spec.op_kind)
    if not enforce_weight_basis or spec.w_is_zero: return [pinned_in] if (pinned_in is not None and pinned_in in legal) else legal
    if pinned_in is not None and pinned_in in legal and (not spec.w_is_had or pinned_in.is_fwht64): return [pinned_in]
    kind = spec.op_kind
    if kind in _INDEX_MAP_OPS:
        pref = STD_F32_STATE if spec.in_is_f32 else STD_BF16_STATE
        return [pref] if pref in legal else ([s for s in legal if s.is_identity_basis and (_codomain_key(s) in _BF16_KEYS or _codomain_key(s) in _F32_KEYS)] or [STD_BF16_STATE])
    if kind in _LINEAR_C0_OPS:
        if spec.w_is_had:
            hads = [s for s in legal if s.is_fwht64]
            keys = (_QUANT_FP8_KEYS | _BF16_KEYS) if spec.w_is_fp8 else ((_QUANT_I8_KEYS | _BF16_KEYS) if spec.w_is_i8 else _BF16_KEYS)
            filt = [s for s in hads if _codomain_key(s) in keys] or (hads if not (spec.w_is_fp8 or spec.w_is_i8) else [])
            if not filt: raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) Hadamard weight requires FWHT64 input", op=kind, expected="(FWHT64, Unit)", actual=", ".join(s.pretty() for s in legal))
            return filt
        if spec.w_is_fp8 or spec.w_is_i8:
            keys = (_QUANT_FP8_KEYS | _BF16_KEYS) if spec.w_is_fp8 else (_QUANT_I8_KEYS | _BF16_KEYS)
            return [s for s in legal if s.is_identity_basis and _codomain_key(s) in keys] or [s for s in legal if s.is_identity_basis] or legal
        if (spec.w_is_f32 or spec.in_is_f32) and (filt := [s for s in legal if s.is_identity_basis and _codomain_key(s) in _F32_KEYS]): return filt
        if filt := [s for s in legal if s.is_identity_basis and _codomain_key(s) in _BF16_KEYS]: return filt
        raise BasisGaugeTypeError(f"{spec.node_id} ({kind}) BF16 weight requires Identity BF16 input", op=kind, expected="(Identity, Unit, bf16)", actual=", ".join(s.pretty() for s in legal))
    if kind in _C2_SCAN_OPS: return ([s for s in legal if s.is_identity_basis and _codomain_key(s) in _F32_KEYS] if spec.in_is_f32 else [s for s in legal if _codomain_key(s) in _BF16_KEYS]) or legal
    if kind in ("rms_norm", "welford", "layer_norm", "rope") or kind in _NONLINEAR_COORD_OPS or kind in _POINTWISE_LIFT_OPS: return [s for s in legal if _codomain_key(s) in (_F32_KEYS if spec.in_is_f32 else _BF16_KEYS)] or legal
    return legal


def _feasible_output_states(spec: _NodeSpec, in_state: EdgeReprState, candidates: tuple[EdgeReprState, ...], *, enforce_weight_basis: bool = True, pinned_out: EdgeReprState | None = None) -> tuple[EdgeReprState, ...]:
    if spec.op_kind == "transfer": return (in_state,)
    if pinned_out is not None and pinned_out != STD_ZERO_STATE: return (pinned_out,)
    if spec.op_kind in _INDEX_MAP_OPS: return (STD_F32_STATE,) if spec.out_is_f32 else (STD_BF16_STATE,)
    if spec.op_kind in _C2_SCAN_OPS: return (STD_F32_STATE,) if spec.out_is_f32 else ((in_state,) if (in_state.is_fwht64 and _codomain_key(in_state) in _BF16_KEYS) else (STD_BF16_STATE,))
    if enforce_weight_basis and spec.op_kind in _LINEAR_C0_OPS:
        if spec.out_is_f32: return (STD_F32_STATE,)
        return tuple(dict.fromkeys([STD_BF16_STATE, *(s for s in candidates if s.is_fwht64 and isinstance(s.gauge, UnitGauge) and (_codomain_key(s) in _BF16_KEYS or s == in_state))])) if spec.w_is_had else (STD_BF16_STATE,)
    if spec.producer_supports_fused_epilogue:
        out = [s for s in candidates if not s.is_rope and isinstance(s.gauge, UnitGauge)]
        if spec.out_is_f32 and STD_F32_STATE not in out: out.append(STD_F32_STATE)
        if in_state not in out and not in_state.is_rope: out.append(in_state)
        return tuple(out) if out else (STD_BF16_STATE,)
    return (STD_F32_STATE,) if spec.out_is_f32 else tuple(dict.fromkeys([in_state, *([STD_BF16_STATE] if in_state.is_identity_basis else [])]))


def _extract_dataflow_dag(ir_graph: MeshIRGraph, specs: Sequence[_NodeSpec]) -> tuple[list[int], list[_DataEdge]]:
    n = len(ir_graph.nodes)
    lw_exact: dict[str, int] = {}
    lw_root: dict[str, int] = {}
    edges: list[_DataEdge] = []
    seen: set[tuple[int, int, str]] = set()
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    indeg = [0] * n
    for idx, nd in enumerate(ir_graph.nodes):
        for inp in nd.inputs:
            if inp is None or _is_weight_value(ir_graph.values.get(inp)): continue
            src = lw_exact.get(inp, lw_root.get(ir_graph._root_buffer_name(inp)))
            if src is None or src == idx or (src, idx, inp) in seen: continue
            seen.add((src, idx, inp))
            edges.append(_DataEdge(src, idx, inp, _value_elems(ir_graph.values.get(inp)) or specs[src].out_elems))
            if idx not in adj[src]: adj[src].append(idx); indeg[idx] += 1
        for out in nd.outputs:
            if out is not None: lw_exact[out] = lw_root[ir_graph._root_buffer_name(out)] = idx
    q, topo = deque(i for i in range(n) if indeg[i] == 0), []
    while q:
        u = q.popleft(); topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    if len(topo) < n:
        tset = set(topo); topo.extend(i for i in range(n) if i not in tset)
    return topo, edges


def _val_storage_codec(val: IRValue | None) -> StorageCodec | None:
    if val is None: return None
    if (sc := getattr(val, "storage_codec", None)) is not None: return sc
    cd = getattr(val, "codec_descriptor", None)
    return getattr(cd, "storage_codec", StorageCodec.BF16) if cd is not None else StorageCodec.BF16


def _infer_external_value_state(val: IRValue) -> EdgeReprState:
    ce, sc = getattr(val, "codec_expr", None), _val_storage_codec(val)
    if sc == StorageCodec.ZERO or _is_zero_codec_expr(ce if isinstance(ce, CodecExpr) else None): return STD_ZERO_STATE
    if isinstance(ce, CodecExpr): return edge_repr_state_from_codec(ce)
    basis: BasisType = FWHT64_BASIS_TYPE if (val.in_hadamard_basis or val.basis.is_hadamard) else IDENTITY_BASIS_TYPE
    if sc == StorageCodec.HAD_INT8: return HAD64_I8_STATE
    if sc == StorageCodec.MXFP8: return EdgeReprState(basis, UNIT_GAUGE_TYPE, "fp8", "mxfp8")
    if int(val.mg_dtype) in (3, 4): return STD_I32_STATE
    if int(val.mg_dtype) == 2: return EdgeReprState(basis, UNIT_GAUGE_TYPE, "f32", "f32")
    return HAD64_BF16_STATE if isinstance(basis, Fwht64Basis) else STD_BF16_STATE


_MAX_FRONTIER_STATES, _BEAM_WIDTH = 4096, 512


def solve_graph_lowering_plan(
    ir_graph: MeshIRGraph, node: NodeArch, *, candidate_states: Sequence[EdgeReprState] | None = None,
    enforce_weight_basis: bool = True, output_names: Sequence[str] | None = None,
    pinned_edge_states: Mapping[str, EdgeReprState] | None = None, cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None, fabric: Any = None, transport_profile: TransportProfile | None = None,
) -> GraphLoweringPlan:
    """Exact topological frontier/Viterbi seam DP minimizing ``sum T_node + sum T_seam``."""
    if not ir_graph.nodes: return GraphLoweringPlan(node.sku_id, {}, (), 0.0, 0, 0.0)
    cands = list(dict.fromkeys(candidate_states)) if candidate_states is not None else list(default_candidate_states_for_node(node))
    if candidate_states is None and STD_F32_STATE not in cands and (any(int(v.mg_dtype) == 2 for v in ir_graph.values.values()) or any(int(nd.mg_dtype) == 2 for nd in ir_graph.nodes)): cands.append(STD_F32_STATE)
    if pinned_edge_states: cands.extend(s for s in pinned_edge_states.values() if s != STD_ZERO_STATE and s not in cands)
    cand_tuple = tuple(cands) or (STD_BF16_STATE,)
    specs = [_infer_node_spec(i, nd, ir_graph.values) for i, nd in enumerate(ir_graph.nodes)]
    topo, edges = _extract_dataflow_dag(ir_graph, specs)
    pos_topo = {u: p for p, u in enumerate(topo)}
    in_by_dst: dict[int, list[_DataEdge]] = {i: [] for i in range(len(specs))}
    out_by_src: dict[int, list[_DataEdge]] = {i: [] for i in range(len(specs))}
    for e in edges: in_by_dst[e.dst_idx].append(e); out_by_src[e.src_idx].append(e)
    last_cons = {u: max((pos_topo[e.dst_idx] for e in out_by_src[u]), default=-1) for u in range(len(specs))}
    ec_g, ef_g, etp_g, elink = cluster or ir_graph.metadata.get("cluster_graph"), fabric or ir_graph.metadata.get("resolved_fabric"), transport_profile or ir_graph.metadata.get("transport_profile"), ir_graph.metadata.get("link_gbs")
    edma = dma_caps or (DmaDriverCaps.from_transport_profile(etp_g) if etp_g is not None else getattr(ef_g, "dma_caps", None) or DmaDriverCaps.from_live_mesh0())
    pcache: dict[tuple[int, TensorAtom, TensorAtom], ParetoTilePlan] = {}
    node_opts: dict[int, list[tuple[OpNodeLoweringChoice, float]]] = {}
    for u in topo:
        sp, nd = specs[u], ir_graph.nodes[u]
        p_in = next((pinned_edge_states[nm] for nm in nd.inputs if nm is not None and nm in pinned_edge_states and not _is_weight_value(ir_graph.values.get(nm))), None) if pinned_edge_states else None
        p_out = next((pinned_edge_states[nm] for nm in nd.outputs if nm is not None and nm in pinned_edge_states), None) if pinned_edge_states else None
        node_opts[u] = [_evaluate_node_choice(sp, s_in, s_out, node, pcache, cluster=ec_g, fabric=ef_g, dma_caps=edma, transport_profile=etp_g, link_bw_hint_gbs=elink) for s_in in _node_legal_input_states(sp, cand_tuple, enforce_weight_basis=enforce_weight_basis, pinned_in=p_in) for s_out in _feasible_output_states(sp, s_in, cand_tuple, enforce_weight_basis=enforce_weight_basis, pinned_out=p_out)]
    ext_in_map, ext_out_map, out_set = {}, {}, (set(output_names) if output_names is not None else None)
    for i, nd in enumerate(ir_graph.nodes):
        if not in_by_dst[i]:
            cval = _c2_data_input(nd, ir_graph.values) if specs[i].op_kind in _C2_SCAN_OPS else next((ir_graph.values[nm] for nm in nd.inputs if nm is not None and nm in ir_graph.values and not _is_weight_value(ir_graph.values[nm]) and int(ir_graph.values[nm].mg_dtype) not in (3, 4)), None)
            if cval is not None and not _is_weight_value(cval) and int(cval.mg_dtype) not in (3, 4): ext_in_map[i] = (_infer_external_value_state(cval), _value_elems(cval) or specs[i].out_elems)
        if enforce_weight_basis and (any(o is not None and o in out_set for o in nd.outputs) if out_set is not None else not out_by_src[i]):
            if (ov := next((ir_graph.values[o] for o in nd.outputs if o is not None and o in ir_graph.values and (out_set is None or o in out_set) and int(ir_graph.values[o].mg_dtype) not in (3, 4)), None)) is not None:
                ext_out_map[i] = (_infer_external_value_state(ov), _value_elems(ov) or specs[i].out_elems)
    dp_cost: dict[tuple[tuple[int, EdgeReprState], ...], float] = {(): 0.0}
    backptrs: list[dict[tuple[tuple[int, EdgeReprState], ...], tuple[tuple[tuple[int, EdgeReprState], ...], int]]] = []
    for step, u in enumerate(topo):
        sp_u, inc, ein, eout = specs[u], in_by_dst[u], ext_in_map.get(u), ext_out_map.get(u)
        ncost: dict[tuple[tuple[int, EdgeReprState], ...], float] = {}
        sbp: dict[tuple[tuple[int, EdgeReprState], ...], tuple[tuple[tuple[int, EdgeReprState], ...], int]] = {}
        for fkey, pc in dp_cost.items():
            fmap, kept = dict(fkey), [(p, s) for p, s in fkey if last_cons[p] > step]
            for oi, (chu, _) in enumerate(node_opts[u]):
                ssum = estimate_seam_transition_us(ein[0], chu.input_state, ein[1], node, producer_supports_fused_epilogue=False, consumer_op_kind=sp_u.op_kind, consumer_gain_mode=sp_u.gain_mode, consumer_monoid_kind=sp_u.monoid_kind, consumer_scalar_norm_weight=sp_u.scalar_norm_weight, consumer_wire_hadamard_legal=sp_u.wire_hadamard_legal)[0] if ein else 0.0
                for e in inc:
                    ssp = specs[e.src_idx]
                    cf = ssp.producer_supports_fused_epilogue and len(out_by_src[e.src_idx]) == 1 and fmap[e.src_idx] == STD_BF16_STATE and not (enforce_weight_basis and ssp.op_kind in _LINEAR_C0_OPS)
                    ssum += estimate_seam_transition_us(fmap[e.src_idx], chu.input_state, e.num_elems, node, producer_supports_fused_epilogue=cf, consumer_op_kind=sp_u.op_kind, consumer_gain_mode=sp_u.gain_mode, consumer_monoid_kind=sp_u.monoid_kind, consumer_scalar_norm_weight=sp_u.scalar_norm_weight, consumer_wire_hadamard_legal=sp_u.wire_hadamard_legal)[0]
                if eout: ssum += estimate_seam_transition_us(chu.output_state, eout[0], eout[1], node, producer_supports_fused_epilogue=False)[0]
                nkey, tot = (tuple(sorted([*kept, (u, chu.output_state)], key=lambda x: x[0])) if last_cons[u] > step else tuple(kept)), pc + chu.node_est_us + ssum
                if nkey not in ncost or tot < ncost[nkey]: ncost[nkey], sbp[nkey] = tot, (fkey, oi)
        if len(ncost) > _MAX_FRONTIER_STATES:
            ncost = dict(sorted(ncost.items(), key=lambda kv: kv[1])[:_BEAM_WIDTH]); sbp = {k: sbp[k] for k in ncost}
        dp_cost = ncost; backptrs.append(sbp)
    cur_k, chosen_i = min(dp_cost, key=dp_cost.__getitem__), {}
    for step in range(len(topo) - 1, -1, -1): cur_k, chosen_i[topo[step]] = backptrs[step][cur_k]
    ch_idx, ep_idx = {u: node_opts[u][chosen_i[u]][0] for u in topo}, {u: node_opts[u][chosen_i[u]][1] for u in topo}
    seams, tot_seam, elim_b, elim_us, c_ep, c_ent, c_ext = [], 0.0, 0, 0.0, set(), set(), set()
    for e in edges:
        sch, dch, ssp, dsp = ch_idx[e.src_idx], ch_idx[e.dst_idx], specs[e.src_idx], specs[e.dst_idx]
        cf = ssp.producer_supports_fused_epilogue and len(out_by_src[e.src_idx]) == 1 and sch.output_state == STD_BF16_STATE and not (enforce_weight_basis and ssp.op_kind in _LINEAR_C0_OPS)
        ts, isf, rsn = estimate_seam_transition_us(sch.output_state, dch.input_state, e.num_elems, node, producer_supports_fused_epilogue=cf, consumer_op_kind=dsp.op_kind, consumer_gain_mode=dsp.gain_mode, consumer_monoid_kind=dsp.monoid_kind, consumer_scalar_norm_weight=dsp.scalar_norm_weight, consumer_wire_hadamard_legal=dsp.wire_hadamard_legal)
        seams.append(SeamTransition(sch.node_id, dch.node_id, sch.output_state, dch.input_state, ts, isf, rsn)); tot_seam += ts
        nb, nu = 0, 0.0
        if dch.input_state != STD_BF16_STATE and (e.src_idx, dch.input_state) not in c_ent:
            c_ent.add((e.src_idx, dch.input_state)); nu += estimate_seam_transition_us(STD_BF16_STATE, dch.input_state, e.num_elems, node)[0]; nb += _seam_materialized_bytes(STD_BF16_STATE, dch.input_state, e.num_elems)
        if sch.output_state != STD_BF16_STATE and sch.input_state == sch.output_state and e.src_idx not in c_ext:
            c_ext.add(e.src_idx); nu += estimate_seam_transition_us(sch.output_state, STD_BF16_STATE, e.num_elems, node)[0]; nb += _seam_materialized_bytes(sch.output_state, STD_BF16_STATE, e.num_elems)
        if sch.fused_boundary_pack and e.src_idx not in c_ep:
            c_ep.add(e.src_idx)
            au = ts + ep_idx[e.src_idx]
        else:
            au = ts
        elim_b += max(0, nb - (0 if isf else _seam_materialized_bytes(sch.output_state, dch.input_state, e.num_elems))); elim_us += max(0.0, nu - au)
    tot_ext = sum(estimate_seam_transition_us(es, ch_idx[i].input_state, nel, node, consumer_op_kind=specs[i].op_kind, consumer_gain_mode=specs[i].gain_mode, consumer_monoid_kind=specs[i].monoid_kind, consumer_scalar_norm_weight=specs[i].scalar_norm_weight, consumer_wire_hadamard_legal=specs[i].wire_hadamard_legal)[0] for i, (es, nel) in ext_in_map.items())
    return GraphLoweringPlan(node.sku_id, {ch.node_id: ch for ch in ch_idx.values()}, tuple(seams), round(sum(ch.node_est_us for ch in ch_idx.values()) + tot_seam + tot_ext, 4), int(elim_b), round(elim_us, 4))


# ---------------------------------------------------------------------------
# 5. SolvedTileGraph IR, Seam Rewriting Pass & WaveArenaIR Allocation
# ---------------------------------------------------------------------------

def _align_up_256(nb: int) -> int:
    return 0 if nb <= 0 else ((int(nb) + 255) // 256) * 256


def _compute_edge_nbytes(num_elems: int, state: EdgeReprState) -> int:
    n, key = max(0, int(num_elems)), _codomain_key(state)
    if n == 0 or key in _ZERO_KEYS or state.bytes_per_elem <= 0.0: return 0
    if key in _F32_KEYS: return n * 4
    if key in _BF16_KEYS: return n * 2
    if key in _QUANT_FP8_KEYS or key in _QUANT_I8_KEYS: return _align_up_256(n + (n // 64) * 4)
    if key in _QUANT_FP4_KEYS: return _align_up_256((n + 1) // 2 + (n // 64) * 4)
    if key in _QUANT_I6_KEYS: return _align_up_256((n * 3 + 3) // 4 + (n // 64) * 4)
    return max(1, int(math.ceil(float(n) * state.bytes_per_elem)))


def _epilogue_ops_for_transition(src: EdgeReprState, dst: EdgeReprState) -> tuple[str, ...]:
    if src == dst: return ()
    ops, sk, dk = [], _codomain_key(src), _codomain_key(dst)
    sq, dq, bc, gc = sk in _QUANT_ALL_KEYS, dk in _QUANT_ALL_KEYS, src.basis != dst.basis, src.gauge != dst.gauge
    if sq and (not dq or sk != dk or bc or gc): ops.append("dequant_f32" if (dk in _F32_KEYS and not bc and not gc) else "dequant_bf16")
    if gc: ops.extend(("diag_scale",) if isinstance(src.gauge, UnitGauge) else (("diag_unscale",) if isinstance(dst.gauge, UnitGauge) else ("diag_unscale", "diag_scale")))
    if bc: ops.append("fwht64" if (src.is_identity_basis and dst.is_fwht64) else ("ifwht64" if (src.is_fwht64 and dst.is_identity_basis) else "basis_cast"))
    if dq and (not sq or sk != dk or bc or gc): ops.append("quant_fp8" if dk in _QUANT_FP8_KEYS else ("quant_i8" if dk in _QUANT_I8_KEYS else ("quant_fp4" if dk in _QUANT_FP4_KEYS else "quant_i6")))
    elif not sq and not dq and sk != dk:
        if dk in _BF16_KEYS: ops.append("cast_bf16")
        elif dk in _F32_KEYS: ops.append("cast_f32")
    return tuple(ops)


def _producer_native_output_state(spec: _NodeSpec, in_state: EdgeReprState) -> EdgeReprState:
    if spec.op_kind in ("rms_norm", "welford", "layer_norm"): return (HAD64_BF16_STATE if in_state.is_fwht64 else STD_BF16_STATE) if spec.scalar_norm_weight else STD_BF16_STATE
    if spec.op_kind in _ATTN_OPS: return HAD64_BF16_STATE if in_state.is_fwht64 else STD_BF16_STATE
    return (STD_F32_STATE if spec.out_is_f32 else STD_BF16_STATE) if (spec.op_kind in ("swiglu", "geglu") or spec.op_kind in _LINEAR_C0_OPS) else in_state


@dataclass(frozen=True)
class SolvedTileEdge:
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
    error_budget: ErrorBudget = field(default_factory=ErrorBudget)
    error_certificate: ErrorCertificate = field(default_factory=ErrorCertificate.identity)

    def to_page_table_entry(self, program_id: str, *, phase_start: int = 0) -> ProgramPageTableEntry:
        return ProgramPageTableEntry(program_id, phase_start, self.buffer_lifetimes, (), self.persistent_state_ports)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "node_sku": self.node_sku, "num_ops": len(self.ops), "num_inserted_seams": sum(1 for o in self.ops if o.is_inserted_seam),
            "num_edges": len(self.edges), "num_inputs": len(self.input_edges), "num_outputs": len(self.output_edges), "num_weights": len(self.weight_edges),
            "total_arena_bytes": int(self.total_arena_bytes), "unaliased_activation_bytes": int(self.arena_plan.unaliased_activation_bytes),
            "arena_compression_ratio": round(self.arena_plan.compression_ratio, 4), "scratch_count": len(self.scratch_specs),
            "scratch_unaliased_bytes": sum(sp.aligned_size_bytes for sp in self.scratch_specs), "buffer_lifetime_count": len(self.buffer_lifetimes),
            "persistent_state_ports": len(self.persistent_state_ports), "egraph_canonicalization": self.egraph_report.to_summary_dict() if self.egraph_report is not None else None,
            "extensive_digest": self.extensive_digest, "timing_duals_summary": self.timing_duals_summary, "sync_edge_count": len(self.sync_edges),
            "fused_seam_count": int(self.fused_seam_count), "materialized_seam_count": int(self.materialized_seam_count),
            "eliminated_seam_bytes": int(self.eliminated_seam_bytes), "eliminated_seam_us": round(self.eliminated_seam_us, 4), "total_est_us": round(self.dp_plan.total_est_us, 4),
            "ops": [{"op_id": o.op_id, "op_kind": o.op_kind, "isa": o.lowering_isa.value, "in_edges": list(o.in_edges), "out_edges": list(o.out_edges), "in_state": o.in_state.pretty(), "out_state": o.out_state.pretty(), "fused_epilogue_ops": list(o.fused_epilogue_ops), "scratch_ids": list(o.scratch_ids), "is_inserted_seam": o.is_inserted_seam, "est_us": round(o.est_us, 4)} for o in self.ops],
            "edges": {nm: {"shape": list(e.shape), "num_elems": int(e.num_elems), "state": e.state.pretty(), "nbytes": int(e.nbytes), "arena_offset_bytes": int(e.arena_offset_bytes), "is_input": e.is_input, "is_output": e.is_output, "is_weight": e.is_weight, "producer_op_id": e.producer_op_id} for nm, e in self.edges.items()},
        }


def _infer_edge_shape_and_elems(name: str, values: Mapping[str, IRValue], fallback: _NodeSpec | None = None) -> tuple[tuple[int, ...], int]:
    if (val := values.get(name)) is not None:
        sh = tuple(int(d) for d in val.shape)
        return sh, (_value_elems(val) or (int(math.prod(max(1, d) for d in sh)) if sh else 0))
    return (((fallback.batch, fallback.m, fallback.n) if fallback.batch > 1 else (fallback.m, fallback.n)), max(0, int(fallback.out_elems))) if fallback is not None else ((), 0)


def _infer_solved_op_scratch_specs(op_step: int, sop: SolvedTileOp, edge_shape: Mapping[str, tuple[int, ...]]) -> tuple[OpScratchSpec, ...]:
    tp, batch, m_dim, n_dim, d_state, head_dim, q_len = sop.tile_program, 1, 0, 0, 0, 0, 0
    if tp is not None:
        tm = dict(tp.metadata)
        batch, m_dim, n_dim = max(1, int(tp.batch)), max(0, int(tp.m)), max(0, int(tm.get("gate_up_n", tp.n)) if sop.op_kind == "gate_up_act" else int(tp.n))
        if tp.kind in ("affine_scan", "matrix_scan"): d_state = max(0, int(tp.n))
        if tp.kind == "streaming_softmax" or sop.op_kind in _ATTN_OPS: q_len, head_dim = max(0, int(tp.m)), max(0, int(tm.get("D_v", tm.get("D_k", tp.n))))
    osh, ish = (edge_shape.get(sop.out_edges[0], ()) if sop.out_edges else ()), (edge_shape.get(sop.in_edges[0], ()) if sop.in_edges else ())
    if m_dim <= 0 or n_dim <= 0:
        if len(osh) >= 3: batch, m_dim, n_dim = (max(1, int(math.prod(osh[:-2]))) if tp is None else batch), m_dim or int(osh[-2]), n_dim or int(osh[-1])
        elif len(osh) == 2: m_dim, n_dim = m_dim or int(osh[0]), n_dim or int(osh[1])
        elif len(ish) >= 2: m_dim, n_dim = m_dim or int(math.prod(ish[:-1])), n_dim or int(ish[-1])
    if sop.op_kind == "draft_gather_gqa_fwd" and len(osh) >= 3: batch, q_len, head_dim = max(1, int(math.prod(osh[:-2]))), int(osh[-2]), int(osh[-1])
    return infer_op_scratch_specs(op_step, sop.op_id, sop.lowering_isa.value, batch=batch, m=m_dim, n=n_dim, d_state=d_state or n_dim, head_dim=head_dim or n_dim, q_len=q_len or m_dim, split_factor=int(sop.plan.split_factor) if sop.plan is not None else 1, needs_gate_up_scratch=(sop.op_kind == "gate_up_act" and len(sop.out_edges) < 2), needs_fa4_lse_scratch=(sop.op_kind == "draft_gather_gqa_fwd" and len(sop.out_edges) < 2))


def compile_to_solved_tile_graph(
    ir_graph: MeshIRGraph | CodedIR, node: NodeArch, *,
    candidate_states: Sequence[EdgeReprState] | None = None, input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None, memory_budget_bytes: int | None = None,
    enforce_weight_basis: bool = True, run_egraph: bool = True,
    state_pairs: Sequence[tuple[str, str]] = (), persistent_ports: Sequence[PersistentStatePort] = (),
    pinned_edge_states: Mapping[str, EdgeReprState] | None = None, extensive_digest: str | None = None,
    timing_duals_summary: Mapping[str, Mapping[str, Any]] | None = None, cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None, fabric: Any = None, transport_profile: TransportProfile | None = None,
    error_budget: ErrorBudget | None = None,
) -> SolvedTileGraph:
    """Compile a ``MeshIRGraph`` or sealed ``CodedIR`` into a seam-closed ``SolvedTileGraph``."""
    if not isinstance(ir_graph, MeshIRGraph):
        return compile_coded_ir_to_solved_tile_graph(require_coded_ir(ir_graph), node, candidate_states=candidate_states, input_names=input_names, output_names=output_names, memory_budget_bytes=memory_budget_bytes, enforce_weight_basis=enforce_weight_basis, run_egraph=run_egraph, state_pairs=state_pairs, persistent_ports=persistent_ports, cluster=cluster, dma_caps=dma_caps, fabric=fabric, transport_profile=transport_profile, error_budget=error_budget)
    eff_duals = {k: dict(v) for k, v in timing_duals_summary.items()} if timing_duals_summary is not None else None
    eff_digest = extensive_digest if extensive_digest is not None else (ir_graph.metadata.get("extensive_digest") if isinstance(ir_graph.metadata.get("extensive_digest"), str) else None)
    egraph_rep = canonicalize_graph_via_egraph(ir_graph) if (run_egraph and ir_graph.nodes) else None
    dp_plan = solve_graph_lowering_plan(ir_graph, node, candidate_states=candidate_states, enforce_weight_basis=enforce_weight_basis, output_names=output_names, pinned_edge_states=pinned_edge_states, cluster=cluster, dma_caps=dma_caps, fabric=fabric, transport_profile=transport_profile)
    eff_budget = error_budget if error_budget is not None else ErrorBudget()
    err_cert = ErrorCertificate.identity()
    err_cert.verify_within_budget(eff_budget, context="compile_to_solved_tile_graph")

    if not ir_graph.nodes:
        e_ports = list(persistent_ports)
        seen_p = {(p.in_edge, p.out_edge) for p in e_ports}
        e_ports.extend(PersistentStatePort(f"state_{ie}", ie, oe, max(int(getattr(ir_graph.values.get(ie), "nbytes", 0)), int(getattr(ir_graph.values.get(oe), "nbytes", 0)))) for ie, oe in state_pairs if (ie, oe) not in seen_p)
        return SolvedTileGraph(node.sku_id, (), {}, (), (), (), pass_allocate_wave_arena_slots((), max_activation_bytes=memory_budget_bytes), 0, dp_plan, 0, 0, 0, 0.0, persistent_state_ports=tuple(e_ports), egraph_report=egraph_rep, extensive_digest=eff_digest, timing_duals_summary=eff_duals, error_budget=eff_budget, error_certificate=err_cert)

    specs = [_infer_node_spec(i, nd, ir_graph.values) for i, nd in enumerate(ir_graph.nodes)]
    topo, dedges = _extract_dataflow_dag(ir_graph, specs)
    out_by_src: dict[int, list[_DataEdge]] = {i: [] for i in range(len(specs))}
    for de in dedges: out_by_src[de.src_idx].append(de)
    seam_pair, eff_out_idx, ep_ops_idx, est_idx = {(s.src_node, s.dst_node): s for s in dp_plan.seams}, {}, {}, {}
    for u in topo:
        sp, ch = specs[u], dp_plan.choices[specs[u].node_id]
        eo, eu, nat = ch.output_state, ch.node_est_us, _producer_native_output_state(sp, ch.input_state)
        if len(out_by_src[u]) == 1 and (sr := seam_pair.get((ch.node_id, dp_plan.choices[specs[out_by_src[u][0].dst_idx].node_id].node_id))) is not None and sr.fused and sr.src_state != sr.dst_state:
            eo, eu = sr.dst_state, round(eu + sr.transition_us, 4)
        ep_ops_idx[u] = _epilogue_ops_for_transition(nat, eo) if (ch.fused_boundary_pack or eo != ch.output_state or (sp.producer_supports_fused_epilogue and eo != nat)) else ()
        eff_out_idx[u], est_idx[u] = eo, eu

    estate: dict[str, EdgeReprState] = {}
    eshape: dict[str, tuple[int, ...]] = {}
    eelems: dict[str, int] = {}
    eprod: dict[str, str | None] = {}
    eprod_us: dict[str, float] = {}
    eis_w: dict[str, bool] = {}
    prod_ir = {o for nd in ir_graph.nodes for o in nd.outputs if o is not None}
    for vn, iv in ir_graph.values.items():
        if (wf := _is_weight_value(iv)) or vn not in prod_ir:
            eshape[vn], eelems[vn] = _infer_edge_shape_and_elems(vn, ir_graph.values)
            estate[vn], eprod[vn], eprod_us[vn], eis_w[vn] = _infer_external_value_state(iv), None, 0.0, wf

    w_states: dict[str, set[EdgeReprState]] = {}
    w_kinds: dict[str, set[str]] = {}
    for u in topo:
        sp, ch = specs[u], dp_plan.choices[specs[u].node_id]
        for inp in ir_graph.nodes[u].inputs:
            if inp is not None and _is_weight_value(ir_graph.values.get(inp)):
                w_states.setdefault(inp, set()).add(ch.input_state); w_kinds.setdefault(inp, set()).add(sp.op_kind)
    for wn, ss in w_states.items():
        if (val := ir_graph.values.get(wn)) is not None and len(ss) == 1 and "wcodec_linear" not in w_kinds.get(wn, set()) and _val_storage_codec(val) in (StorageCodec.BF16, StorageCodec.STREAM_LUT_I8):
            estate[wn] = next(iter(ss))

    final_ops: list[SolvedTileOp] = []
    conv_cache: dict[tuple[str, EdgeReprState], str] = {}
    seam_ctr = 0
    for u in topo:
        sp, nd, ch = specs[u], ir_graph.nodes[u], dp_plan.choices[specs[u].node_id]
        eo, ep_ops, rewired_in = eff_out_idx[u], ep_ops_idx[u], []
        for ii, inp in enumerate(nd.inputs):
            if inp is None: continue
            val = ir_graph.values.get(inp)
            if _is_weight_value(val) or (sp.op_kind == "wcodec_linear" and ii >= 1 and inp not in prod_ir):
                if inp not in estate:
                    eshape[inp], eelems[inp] = _infer_edge_shape_and_elems(inp, ir_graph.values)
                    estate[inp], eprod[inp], eprod_us[inp] = (_infer_external_value_state(val) if val is not None else ch.input_state), None, 0.0
                eis_w[inp] = True; w_kinds.setdefault(inp, set()).add(sp.op_kind); rewired_in.append(inp); continue
            if inp not in estate:
                eshape[inp], eelems[inp] = _infer_edge_shape_and_elems(inp, ir_graph.values, sp)
                estate[inp], eprod[inp], eprod_us[inp], eis_w[inp] = (_infer_external_value_state(val) if val is not None else STD_BF16_STATE), None, 0.0, False
            cur_st, tgt_st = estate[inp], ch.input_state
            if cur_st == tgt_st or cur_st.exec_codomain in ("i32", "u32", "i64") or (sp.op_kind in _INDEX_MAP_OPS and cur_st.is_identity_basis) or (sp.op_kind in _C2_SCAN_OPS and ii == 0 and len(nd.inputs) >= 2 and cur_st == STD_F32_STATE):
                rewired_in.append(inp); continue
            if (ce := conv_cache.get((inp, tgt_st))) is None:
                cid = f"seam_{seam_ctr}_{inp}"
                tag = f"{'fwht64' if tgt_st.is_fwht64 else ('rope' if tgt_st.is_rope else 'id')}_{'u' if isinstance(tgt_st.gauge, UnitGauge) else 'd'}_{_codomain_key(tgt_st)}"
                ce, seam_ctr, cel, csh = f"{inp}__seam_{seam_ctr}_{tag}", seam_ctr + 1, eelems.get(inp, sp.out_elems), eshape.get(inp, ())
                sus, _, srsn = estimate_seam_transition_us(cur_st, tgt_st, cel, node, consumer_op_kind=sp.op_kind, consumer_gain_mode=sp.gain_mode, consumer_monoid_kind=sp.monoid_kind, consumer_scalar_norm_weight=sp.scalar_norm_weight, consumer_wire_hadamard_legal=sp.wire_hadamard_legal)
                sprog = lift_repr_convert_to_tile_ir(max(1, int(math.prod(csh[:-1]))) if len(csh) >= 2 else 1, max(1, int(csh[-1])) if csh else max(1, int(cel)), src_basis="fwht64" if cur_st.is_fwht64 else ("rope" if cur_st.is_rope else "identity"), dst_basis="fwht64" if tgt_st.is_fwht64 else ("rope" if tgt_st.is_rope else "identity"), src_codomain=cur_st.exec_codomain, dst_codomain=tgt_st.exec_codomain, src_gauge="unit" if isinstance(cur_st.gauge, UnitGauge) else "diag", dst_gauge="unit" if isinstance(tgt_st.gauge, UnitGauge) else "diag", name=cid)
                ssolved, splan = _solve_program_and_plan(sprog, node)
                final_ops.append(SolvedTileOp(cid, "repr_convert", ssolved, (inp,), (ce,), cur_st, tgt_st, splan.lowering_isa, splan, (), True, cur_st, tgt_st, sus, None, (("epilogue_ops", _epilogue_ops_for_transition(cur_st, tgt_st)), ("reason", srsn), ("source_edge", inp))))
                conv_cache[(inp, tgt_st)] = ce
                eshape[ce], eelems[ce], estate[ce], eprod[ce], eprod_us[ce], eis_w[ce] = csh, cel, tgt_st, cid, sus, False
            rewired_in.append(ce)
        out_names = tuple(o for o in nd.outputs if o is not None)
        for onm in out_names:
            eshape[onm], eelems[onm] = _infer_edge_shape_and_elems(onm, ir_graph.values, sp)
            ov = ir_graph.values.get(onm)
            estate[onm], eprod[onm], eprod_us[onm], eis_w[onm] = (_infer_external_value_state(ov) if (sp.op_kind in _INDEX_MAP_OPS and ov is not None) else eo), sp.node_id, est_idx[u], False
        tp_obj = _build_tile_program_for_node(sp, ch.input_state, eo, epilogue_ops=ep_ops)
        if ep_ops and not dict(tp_obj.metadata).get("epilogue_op_kinds"):
            tp_obj = dc_replace(tp_obj, metadata=tuple((k, v) for k, v in tp_obj.metadata if k != "epilogue_op_kinds") + (("epilogue_op_kinds", ep_ops),))
        op_plan, op_isa = ch.plan, ch.isa
        if op_plan is None or op_plan.lowering_isa is not op_isa or eo != ch.output_state or bool(ep_ops) or tp_obj.selected_plan is None:
            tp_obj, op_plan = _solve_program_and_plan(tp_obj, node); op_isa = op_plan.lowering_isa
        final_ops.append(SolvedTileOp(sp.node_id, sp.op_kind, tp_obj, tuple(rewired_in), out_names, ch.input_state, eo, op_isa, op_plan, ep_ops, False, None, None, est_idx[u], nd, tuple(sorted((str(k), v) for k, v in nd.attrs.items()))))

    consumed: set[str] = set()
    produced: set[str] = set()
    fw_step: dict[str, int] = {}
    lr_step: dict[str, int] = {}
    ref_order: list[str] = []
    seen_ref: set[str] = set()
    for si, op in enumerate(final_ops):
        for ein in op.in_edges:
            if ein not in seen_ref: seen_ref.add(ein); ref_order.append(ein)
            consumed.add(ein); lr_step[ein] = max(lr_step.get(ein, si), si)
        for eout in op.out_edges:
            if eout not in seen_ref: seen_ref.add(eout); ref_order.append(eout)
            produced.add(eout); fw_step.setdefault(eout, si)
    w_list = [nm for nm in ref_order if eis_w.get(nm, False)]
    w_set, in_list, out_list = set(w_list), [], []
    for nm in (*(input_names or ()), *ref_order):
        if nm in estate and nm not in w_set and nm not in in_list and (nm in (input_names or ()) or nm not in produced):
            if nm not in seen_ref: seen_ref.add(nm); ref_order.append(nm)
            in_list.append(nm)
    if output_names is not None:
        for nm in output_names:
            if nm in estate and nm not in w_set and nm not in out_list:
                if nm not in seen_ref: seen_ref.add(nm); ref_order.append(nm)
                out_list.append(nm)
    else:
        out_list = [nm for nm in ref_order if nm in produced and nm not in consumed and nm not in w_set]
    in_set, out_set = set(in_list), set(out_list)
    pers_set = {e for p in state_pairs for e in p} | {e for p in persistent_ports for e in (p.in_edge, p.out_edge, p.step_cursor_edge) if e is not None}

    enbytes, lifetimes = {}, []
    for nm in ref_order:
        st, nel, val = estate[nm], eelems.get(nm, 0), ir_graph.values.get(nm)
        vce = getattr(val, "codec_expr", None) if val is not None else None
        if _codomain_key(st) in _ZERO_KEYS or st.bytes_per_elem <= 0.0 or (val is not None and (_val_storage_codec(val) == StorageCodec.ZERO or _is_zero_codec_expr(vce if isinstance(vce, CodecExpr) else None))): nb = 0
        elif nm in w_set and val is not None and val.nbytes > 0: nb = int(val.nbytes) if ("wcodec_linear" in w_kinds.get(nm, set()) or _val_storage_codec(val) not in (StorageCodec.BF16, StorageCodec.STREAM_LUT_I8)) else _compute_edge_nbytes(nel, st)
        elif val is not None and val.nbytes > 0 and (int(val.mg_dtype) in (3, 4) or st.exec_codomain in ("i32", "u32", "i64") or st == _infer_external_value_state(val)): nb = int(val.nbytes)
        else: nb = _compute_edge_nbytes(nel, st)
        enbytes[nm] = nb
        if nm not in in_set and nm not in out_set and nm not in w_set and nm not in pers_set:
            ds = fw_step[nm]; lifetimes.append(BufferLifetime(nm, nb, ds, max(ds, lr_step.get(nm, ds)), 256, False, remat_cost_us=eprod_us.get(nm, 0.0)))

    rports = list(persistent_ports)
    seen_sp = {(p.in_edge, p.out_edge) for p in rports}
    for ie, oe in state_pairs:
        if (ie, oe) not in seen_sp:
            sz = lambda en: enbytes[en] if en in enbytes else (int(ir_graph.values[en].nbytes) if (en in ir_graph.values and ir_graph.values[en].nbytes > 0) else _compute_edge_nbytes(_infer_edge_shape_and_elems(en, ir_graph.values)[1], _infer_external_value_state(ir_graph.values[en]) if en in ir_graph.values else STD_BF16_STATE))
            rports.append(PersistentStatePort(f"state_{ie}", ie, oe, max(sz(ie), sz(oe)))); seen_sp.add((ie, oe))

    all_sc: list[OpScratchSpec] = []
    for si, sop in enumerate(final_ops):
        if osp := _infer_solved_op_scratch_specs(si, sop, eshape):
            all_sc.extend(osp); final_ops[si] = dc_replace(sop, scratch_ids=tuple(s.scratch_id for s in osp))
    all_lt = tuple(lifetimes) + scratch_specs_to_lifetimes(all_sc)
    arena = pass_allocate_wave_arena_slots(all_lt, max_activation_bytes=memory_budget_bytes)
    ok_s, viols = verify_wave_slab_safety(arena, all_lt)
    if not ok_s: raise RuntimeError("SolvedTileGraph WaveArenaIR verification failed: " + "; ".join(viols))
    slot_id, ckpt_set, final_edges = {s.buf_id: s for s in arena.buffer_slots}, set(arena.checkpoint_ids), {}
    sc_off = {sp.scratch_id: int(slot_id[sp.scratch_id].byte_offset) for sp in all_sc if sp.scratch_id in slot_id}
    for nm in ref_order:
        ii, io, iw = nm in in_set, nm in out_set, nm in w_set
        if ii or io or iw or nm in pers_set or nm in ckpt_set: off = -1
        elif (sl := arena.slot_for_buffer(nm)) is not None:
            if (off := int(sl.byte_offset)) < 0: raise RuntimeError(f"Intermediate edge {nm!r} received negative arena_offset_bytes={off}")
        else: raise RuntimeError(f"Intermediate edge {nm!r} has no WaveArenaIR slot assignment")
        final_edges[nm] = SolvedTileEdge(nm, eshape.get(nm, ()), eelems.get(nm, 0), estate[nm], enbytes[nm], off, ii, io, iw, eprod.get(nm))
    for op in final_ops:
        for ei, enm in enumerate(op.in_edges):
            if enm not in final_edges: raise RuntimeError(f"Op {op.op_id!r} references unknown input edge {enm!r}")
            ed = final_edges[enm]
            if ed.is_weight or ed.state.exec_codomain in ("i32", "u32", "i64") or (op.op_kind in _INDEX_MAP_OPS and ed.state.is_identity_basis) or (op.op_kind in _C2_SCAN_OPS and ei == 0 and len(op.in_edges) >= 2 and ed.state == STD_F32_STATE): continue
            if ed.state != op.in_state: raise RuntimeError(f"Representation mismatch at {op.op_id!r} ({op.op_kind}): {enm!r} {ed.state.pretty()} != {op.in_state.pretty()}")
    sync_edges = derive_sync_edges_from_ops(final_ops, is_apple=("metal" in node.backend.lower() or node.backend.lower().startswith(("as5", "apple"))))
    return SolvedTileGraph(node.sku_id, tuple(final_ops), final_edges, tuple(in_list), tuple(out_list), tuple(w_list), arena, int(arena.peak_activation_bytes), dp_plan, sum(1 for s in dp_plan.seams if s.fused), sum(1 for o in final_ops if o.is_inserted_seam), int(dp_plan.eliminated_seam_bytes), float(dp_plan.eliminated_seam_us), tuple(all_sc), sc_off, all_lt, tuple(rports), egraph_rep, eff_digest, eff_duals, sync_edges, eff_budget, err_cert)


def compile_coded_ir_to_solved_tile_graph(
    coded_ir: CodedIR, node_arch: NodeArch, *, candidate_states: Sequence[EdgeReprState] | None = None,
    input_names: Sequence[str] | None = None, output_names: Sequence[str] | None = None,
    memory_budget_bytes: int | None = None, enforce_weight_basis: bool = True, run_egraph: bool = True,
    state_pairs: Sequence[tuple[str, str]] = (), persistent_ports: Sequence[PersistentStatePort] = (),
    timing_duals: Mapping[str, EdgeTimingDual] | None = None, cluster: ClusterGraph | None = None,
    dma_caps: DmaDriverCaps | None = None, fabric: Any = None, transport_profile: TransportProfile | None = None,
    error_budget: ErrorBudget | None = None,
) -> SolvedTileGraph:
    """Strictly sealed ``CodedIR -> SolvedTileGraph`` lowering boundary."""
    cir = require_coded_ir(coded_ir)
    mg = coded_ir_to_mesh_ir_graph(cir)
    pinned = {eid: edge_repr_state_from_codec(r.codec, is_measure_zero=r.is_measure_zero) for eid, r in cir.representations.items()}
    base = tuple(dict.fromkeys(candidate_states)) if candidate_states is not None else default_candidate_states_for_node(node_arch)
    cands = (*base, *(s for s in dict.fromkeys(pinned.values()) if s != STD_ZERO_STATE and s not in base))
    duals = timing_duals if timing_duals is not None else (cir.alg_ir.timing_duals or None)
    if duals and "link_gbs" not in mg.metadata:
        if lbws := [float(d.link_gbs) for d in duals.values() if float(getattr(d, "link_gbs", 0.0)) > 0.0]:
            mg.metadata["link_gbs"] = min(lbws)
    dsumm = {eid: {"shadow_price_us_per_byte": round(float(d.shadow_price_us_per_byte), 12), "slack_us": round(float(d.slack_us), 6), "contended_units": tuple(d.contended_units), "is_critical": bool(d.is_critical)} for eid, d in duals.items()} if duals else None
    return compile_to_solved_tile_graph(mg, node_arch, candidate_states=cands, input_names=input_names, output_names=output_names, memory_budget_bytes=memory_budget_bytes, enforce_weight_basis=enforce_weight_basis, run_egraph=run_egraph, state_pairs=state_pairs, persistent_ports=persistent_ports, pinned_edge_states=pinned, extensive_digest=cir.alg_ir.structural_hash(), timing_duals_summary=dsumm, cluster=cluster, dma_caps=dma_caps, fabric=fabric, transport_profile=transport_profile, error_budget=error_budget)


def solve_tile_graph(ir_graph: MeshIRGraph | CodedIR, node: NodeArch, **kwargs: Any) -> SolvedTileGraph:
    """Canonical entry point compiling ``MeshIRGraph`` / ``CodedIR`` to ``SolvedTileGraph``."""
    return compile_to_solved_tile_graph(ir_graph, node, **kwargs)


def solve_joint_cluster_and_tile_graph(*args: Any, **kwargs: Any) -> Any:
    """Delegate joint cluster+tile dual fixed-point solving to ``graph_solver``."""
    from .graph_solver import solve_joint_cluster_and_tile_graph as _solve_joint
    return _solve_joint(*args, **kwargs)


__all__ = [
    "EdgeReprState", "ErrorBudget", "ErrorCertificate", "GraphLoweringPlan",
    "HAD64_BF16_STATE", "HAD64_FP8_STATE", "HAD64_I8_STATE", "OpNodeLoweringChoice",
    "STD_BF16_STATE", "STD_F32_STATE", "STD_FP8_STATE", "STD_I32_STATE", "STD_I8_STATE",
    "STD_ZERO_STATE", "SeamTransition", "SolvedTileEdge", "SolvedTileGraph", "SolvedTileOp",
    "_AOT_PASSTHROUGH_OPS", "check_op_state_legality", "compile_coded_ir_to_solved_tile_graph",
    "compile_to_solved_tile_graph", "default_candidate_states_for_node",
    "edge_repr_state_from_codec", "estimate_seam_transition_us", "solve_graph_lowering_plan",
    "solve_joint_cluster_and_tile_graph", "solve_tile_graph",
]
