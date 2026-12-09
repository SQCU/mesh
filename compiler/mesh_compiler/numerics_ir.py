# SPDX-License-Identifier: Apache-2.0
"""Factored MeshIR Core Data Structures, Effects, Certificates, and Structural Pipeline.

Every IR edge carries ``CodecExpr`` + packed ``CodecDescriptor`` (from ``abi_schema``)
and orthogonal ``OrthoBasis`` — zero flat legacy codec enum cross-products, zero legacy
hardware/codec registries, and zero imperative rewrite passes duplicating
``bisim_rewrites.py`` or ``graph_lowering_dp.py``.

Pure Python stdlib only.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace as dc_replace
from enum import Enum
from typing import Any

from . import abi_schema as _abi
from .abi_schema import (
    CodecDescriptor, MG_BUF_ARENA, MG_BUF_PAGETABLE, MG_BUF_STATE, MG_BUF_TRANSIENT, MG_BUF_VIEW,
    MG_BUF_WEIGHT, MG_DRAFT_MASK_BLOCK_RECURRENT, MG_DRAFT_MASK_CAUSAL, MG_DRAFT_MASK_PARALLEL,
    MG_DTYPE_BF16, MG_DTYPE_F16, MG_DTYPE_F32, MG_DTYPE_I32, MG_DTYPE_U32, MG_EW_ADD,
    MG_EW_ADD_CONST, MG_EW_ADD_SCALE, MG_EW_COPY, MG_EW_GELU, MG_EW_MUL, MG_EW_MUL_SLICE,
    MG_EW_RELU, MG_EW_RES_SCALE, MG_EW_RSUB_CONST, MG_EW_SCALE, MG_EW_SIGMOID, MG_EW_SILU,
    MG_EW_SOFTCAP, MG_EW_SUB, MG_EW_TANH, MG_OP_ACT_WIRE_CODEC, MG_OP_AIR_KERNEL, MG_OP_ALLREDUCE,
    MG_OP_ATTN_RES_MIX, MG_OP_ATTN_RES_MIX_BWD, MG_OP_ATTN_SPLIT_MERGE, MG_OP_BLOCK_SPLIT_PACK,
    MG_OP_CONCAT, MG_OP_CROSSING_SUM_NORM, MG_OP_CROSSING_SUM_SCONV, MG_OP_CTRL_PAIR_DOWN,
    MG_OP_CTRL_UP_GATE_NORM, MG_OP_DRAFT_GATHER_GQA_BWD, MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
    MG_OP_DRAFT_GATHER_GQA_FWD, MG_OP_DUAL_CROSSING_NORM, MG_OP_ELEMENTWISE, MG_OP_EMBEDDING,
    MG_OP_EP_RDMA_COMBINE, MG_OP_EP_RDMA_DISPATCH, MG_OP_GATE_UP_ACT, MG_OP_GATHER_ROWS,
    MG_OP_GRAPH_SINKHORN_COMPARE, MG_OP_HEAD_NORM_ROPE, MG_OP_HIER_SOFTMAX_REDUCE,
    MG_OP_INKLING2_DENSE_ATTN_BWD_KV, MG_OP_INKLING2_DENSE_ATTN_BWD_Q,
    MG_OP_INKLING2_DENSE_ATTN_FWD, MG_OP_INKLING2_QKVR_PREP, MG_OP_INKLING2_QKVR_PREP_BWD,
    MG_OP_INKLING2_SPLIT_ATTN_BWD_KV, MG_OP_INKLING2_SPLIT_ATTN_BWD_Q,
    MG_OP_INKLING2_SPLIT_ATTN_FWD, MG_OP_KV_COMPRESSED_STORE, MG_OP_KV_SDPA_DECODE, MG_OP_LINEAR,
    MG_OP_LINEAR_DW, MG_OP_LINEAR_DX, MG_OP_LINEAR_PUBLISH, MG_OP_LM_HEAD_CE_BWD,
    MG_OP_LM_HEAD_TOPK_CE_BWD, MG_OP_LOGITS_STATS_SAMPLE, MG_OP_LOOP_GATE_NORM,
    MG_OP_LOOP_GATE_NORM_BWD, MG_OP_MARKOV_CHAIN, MG_OP_MOE_GROUPED_WCODEC,
    MG_OP_MOE_GROUPED_WCODEC_BWD, MG_OP_MOE_GROUPED_WCODEC_PUBLISH, MG_OP_MOE_ROUTE_BUCKET,
    MG_OP_MP_NORM, MG_OP_MP_NORM_PAIR_CAT, MG_OP_OPT_ADAMW, MG_OP_OPT_MUON_NS,
    MG_OP_PAGED_MIXED_ATTENTION, MG_OP_PAGED_TOPP_AGCACHE, MG_OP_PARALLEL_FORK,
    MG_OP_PARALLEL_JOIN, MG_OP_PLE_GATE, MG_OP_QUANT_MATERIALIZE, MG_OP_RECURRENT_CARRY_STEP,
    MG_OP_RMS_NORM, MG_OP_RMS_NORM_BWD, MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_SCONV_BWD,
    MG_OP_SCONV_COMMIT, MG_OP_SCONV_UPDATE, MG_OP_SPEC_VERIFY_COMMIT,
    MG_OP_STOCHASTIC_SAMPLE_VERIFY, MG_OP_TRANSPOSE, MG_OP_UNIFORM_PORT_STATS, MG_OP_VOCAB_ARGMAX,
    MG_OP_VOCAB_BOLTZMANN_SAMPLE, MG_OP_VOCAB_GRAD_TOP1, MG_OP_WCODEC_LINEAR,
    MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_WEIGHT_RING_FETCH, MG_OP_WIRE_TO_WCODEC_ACT,
    MG_OP_WRITE_TOK_SLOT, MG_OP_ZERO_F32, MG_WIRE_AUTO, MG_WIRE_BF16, MG_WIRE_F32,
    MG_WIRE_F32_SCALE, MG_WIRE_GATHER, MG_WIRE_HAD6_PK, MG_WIRE_HAD8, MG_WIRE_HAD8_GATHER,
    MG_WIRE_TRAILER_SCALE, MG_WIRE_USE_PAGE_TABLE, MG_WIRE_WRITE_F16,
)
from .algebra import (
    ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL, ALG_NONE,
    POINTWISE_ACTIVATION_OPS, POINTWISE_ADDITIVE_OPS, POINTWISE_BINARY_OPS,
    POINTWISE_EPILOGUE_FUSIBLE_OPS, POINTWISE_NONLINEAR_OPS,
    AlgebraicRole, OpAlgebraicTraits,
)
from .basis_gauge_types import IDENTITY_BASIS, RAD_FWHT64_BASIS, OrthoBasis, OrthoKind
from .solver_ledger import EMPTY_SOLVER_LEDGER, SolverLedger, require_solver_ledger
from .codec_algebra import (
    CodecExpr,
    CollectiveEffect, DataDomain, EffectSpec, EquivalenceWitness, KernelScope, KVViewMode,
    KVViewSpec, LoweringCertificate, MemScope, NoFeasiblePlanError, NumericalProvenance,
    NumericsContract, ShardSpec, WorkloadContract, collectives_share_communicator as _collectives_share_communicator,
    effects_conflict, lower_expr_to_descriptor,
)

# ============================================================================
# 1. Canonical Factored MeshIRGraph Data Structures
# ============================================================================

_GLOBAL_FENCE_SCOPES = frozenset({"SYSTEM", "ALL", "GLOBAL", "BARRIER"})
_COLLECTIVE_OP_KINDS = frozenset({
    MG_OP_ALLREDUCE, MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_DUAL_CROSSING_NORM, 1003, 1006,
})

# Canonical elementwise sub-op -> op-name taxonomy (single source of truth across FX, DP, AD).
EW_SUB_TO_OP: dict[int, str] = {
    MG_EW_ADD: "add", MG_EW_MUL: "mul", MG_EW_SCALE: "scale", MG_EW_ADD_SCALE: "add_scale",
    MG_EW_GELU: "gelu", MG_EW_SILU: "silu", MG_EW_RELU: "relu", MG_EW_COPY: "copy",
    MG_EW_MUL_SLICE: "mul", MG_EW_RES_SCALE: "res_scale", MG_EW_TANH: "tanh", MG_EW_SOFTCAP: "softcap",
    MG_EW_SIGMOID: "sigmoid", MG_EW_SUB: "sub", MG_EW_ADD_CONST: "add_const", MG_EW_RSUB_CONST: "rsub_const",
    16: "cast", 17: "cast",
}

# Canonical collective alias table -> (snake_case, compact_name).
COLLECTIVE_ALIASES: dict[str, tuple[str, str]] = {
    "all_reduce": ("all_reduce", "allreduce"), "allreduce": ("all_reduce", "allreduce"),
    "allreduce_sum": ("all_reduce", "allreduce"), "reduce": ("all_reduce", "allreduce"), "sum": ("all_reduce", "allreduce"),
    "reduce_scatter": ("reduce_scatter", "reducescatter"), "reducescatter": ("reduce_scatter", "reducescatter"),
    "reducescatter_sum": ("reduce_scatter", "reducescatter"), "ep_combine": ("reduce_scatter", "reducescatter"),
    "all_gather": ("all_gather", "allgather"), "allgather": ("all_gather", "allgather"),
    "all_to_all": ("all_to_all", "all_to_all"), "alltoall": ("all_to_all", "all_to_all"),
    "all2all": ("all_to_all", "all_to_all"), "ep_dispatch": ("all_to_all", "all_to_all"),
    "broadcast": ("broadcast", "broadcast"), "bcast": ("broadcast", "broadcast"),
    "p2p": ("p2p", "p2p"), "send": ("p2p", "p2p"), "recv": ("p2p", "p2p"),
    "send_recv": ("p2p", "p2p"), "recv_send": ("p2p", "p2p"), "sendrecv": ("p2p", "p2p"),
}


def normalize_collective_kind(
    raw: str | None, *, default: tuple[str, str] | None = ("all_reduce", "allreduce"),
) -> tuple[str, str] | None:
    if raw:
        if (hit := COLLECTIVE_ALIASES.get(str(raw).strip().lower())) is not None:
            return hit
    return default


_LEGACY_CONTRACTION_KINDS = frozenset({
    "contract", "linear", "gemm", "gemv", "matmul", "bmm", "mm", "wcodec_linear", "moe", "moe_linear",
    "grouped_gemm", "gate_up_act", "dual_contract_act", "linear_dx", "linear_dw",
    "linear_publish", "wcodec_linear_publish", "moe_grouped_wcodec_publish",
})
_LEGACY_ORTHO_INVARIANT_KINDS = frozenset({
    "rms_norm", "rmsnorm", "l2_norm", "l2norm", "dot", "dot_qk", "qk_dot",
    "softmax_qk", "qk_softmax", "grad_norm_sq", "norm_sq", "cosine_sim",
})
_LEGACY_STREAM_2C_KINDS = frozenset({"attention", "streaming_softmax", "online_softmax", "draft_gather_gqa_fwd"})
_LEGACY_ORDER_MONOID_KINDS = frozenset({"c0_max", "c0_min", "argmax", "topk", "sample"})
_LEGACY_C2_SCAN_KINDS = frozenset({"c2_affine_scan", "affine_scan", "c2_diag", "c2_scalar"})
_LEGACY_INDEX_MAP_KINDS = frozenset({
    "embedding", "gather_rows", "transpose", "concat", "pack_domain",
    "lm_head_topk_ce_bwd", "opt_adamw", "opt_muon_ns",
})
_LEGACY_REPR_KINDS = frozenset({"repr_convert", "fwht64", "ifwht64", "fwht", "inv_fwht"})
_LEGACY_PUBLISH_OPS = frozenset({
    MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC_PUBLISH, MG_OP_CROSSING_SUM_NORM,
})
_LEGACY_REPR_MG_OPS = frozenset({MG_OP_ACT_WIRE_CODEC, MG_OP_WIRE_TO_WCODEC_ACT, MG_OP_QUANT_MATERIALIZE})
_LEGACY_PRE_TP_OP_MAP: dict[int, str] = {
    MG_OP_LINEAR_DX: "linear_dx", MG_OP_LINEAR_DW: "linear_dw", MG_OP_EMBEDDING: "embedding",
    MG_OP_GATHER_ROWS: "gather_rows", MG_OP_TRANSPOSE: "transpose", MG_OP_CONCAT: "concat",
    MG_OP_ZERO_F32: "zero_f32", MG_OP_ALLREDUCE: "transfer", MG_OP_ROUTER_SUBSPACE_ALLREDUCE: "transfer",
    MG_OP_EP_RDMA_DISPATCH: "transfer", MG_OP_EP_RDMA_COMBINE: "transfer", MG_OP_HIER_SOFTMAX_REDUCE: "transfer",
    MG_OP_WEIGHT_RING_FETCH: "transfer", MG_OP_CROSSING_SUM_SCONV: "transfer",
    MG_OP_HEAD_NORM_ROPE: "rope", MG_OP_DRAFT_GATHER_GQA_FWD: "draft_gather_gqa_fwd",
    MG_OP_LM_HEAD_TOPK_CE_BWD: "lm_head_topk_ce_bwd", MG_OP_OPT_ADAMW: "opt_adamw", MG_OP_OPT_MUON_NS: "opt_muon_ns",
}
_LEGACY_POST_TP_OP_MAP: dict[int, str] = {
    MG_OP_WCODEC_LINEAR: "wcodec_linear", MG_OP_WCODEC_LINEAR_PUBLISH: "wcodec_linear",
    MG_OP_MOE_GROUPED_WCODEC: "moe", MG_OP_MOE_GROUPED_WCODEC_PUBLISH: "moe",
    MG_OP_RMS_NORM: "rms_norm", MG_OP_MP_NORM: "rms_norm", MG_OP_LOOP_GATE_NORM: "rms_norm",
    MG_OP_GATE_UP_ACT: "gate_up_act", MG_OP_KV_SDPA_DECODE: "attention", MG_OP_PAGED_MIXED_ATTENTION: "attention",
    MG_OP_INKLING2_DENSE_ATTN_FWD: "attention", MG_OP_INKLING2_SPLIT_ATTN_FWD: "attention",
    MG_OP_VOCAB_ARGMAX: "c0_max", MG_OP_RECURRENT_CARRY_STEP: "recurrent_carry",
}


def traits_for_op_kind(op_kind: str) -> OpAlgebraicTraits:
    """Single canonical ``op_kind -> OpAlgebraicTraits`` decoder (used only at legacy/string boundaries)."""
    k = str(op_kind).strip().lower()
    if k in _LEGACY_CONTRACTION_KINDS:
        is_dx, is_dw = (k == "linear_dx"), (k == "linear_dw")
        is_pub = k in ("linear_publish", "wcodec_linear_publish", "moe_grouped_wcodec_publish")
        return OpAlgebraicTraits(
            AlgebraicRole.CONTRACTION, sub_op=k, is_linear_in_basis=True,
            is_publish=is_pub, is_trans_a=is_dw, is_trans_b=not (is_dx or is_dw),
            is_batched_contraction=(k == "bmm"), is_dual_contract=(k in ("gate_up_act", "dual_contract_act")),
            is_wcodec=(k in ("wcodec_linear", "wcodec_linear_publish")),
            collective_kind="all_reduce" if is_pub else "",
        )
    if k in _LEGACY_STREAM_2C_KINDS:
        return OpAlgebraicTraits(
            AlgebraicRole.STREAM_2C, sub_op=k, is_linear_in_basis=False, is_epilogue_fusible=True,
            is_gathered_stream=(k == "draft_gather_gqa_fwd"), is_ortho_invariant=True,
        )
    if k == "streaming_fold":
        return OpAlgebraicTraits(
            AlgebraicRole.STREAM_2C, sub_op=k, is_linear_in_basis=False, is_custom_monoid_fold=True,
            is_ortho_invariant=True,
        )
    if k == "streaming_row_fold":
        return OpAlgebraicTraits(
            AlgebraicRole.ROW_FOLD, sub_op=k, is_linear_in_basis=False, is_custom_monoid_fold=True,
        )
    if k in ("rms_norm", "rmsnorm"):
        return OpAlgebraicTraits(
            AlgebraicRole.ROW_FOLD, sub_op="rms_norm", is_linear_in_basis=False, is_epilogue_fusible=True,
            supports_stream_ext=True, is_norm=True, is_rematerializable=True, is_ortho_invariant=True,
        )
    if k in ("welford", "layer_norm"):
        return OpAlgebraicTraits(
            AlgebraicRole.ROW_FOLD, sub_op=k, is_linear_in_basis=False, is_epilogue_fusible=True,
            is_norm=True, is_welford=True,
        )
    if k == "rms_norm_bwd":
        return OpAlgebraicTraits(AlgebraicRole.ROW_FOLD, sub_op=k, is_linear_in_basis=False, is_norm_bwd=True)
    if k in _LEGACY_ORTHO_INVARIANT_KINDS:
        return OpAlgebraicTraits(AlgebraicRole.ROW_FOLD, sub_op=k, is_linear_in_basis=False, is_ortho_invariant=True)
    if k in _LEGACY_ORDER_MONOID_KINDS:
        return OpAlgebraicTraits(
            AlgebraicRole.ROW_FOLD, sub_op=k, is_linear_in_basis=False,
            is_order_monoid=True, is_order_min=(k == "c0_min"),
        )
    if k in _LEGACY_C2_SCAN_KINDS:
        gh = "diag" if k == "c2_diag" else ("scalar" if k == "c2_scalar" else "")
        return OpAlgebraicTraits(
            AlgebraicRole.INTERVAL_SCAN, sub_op=k, is_linear_in_basis=(k == "c2_scalar"),
            scan_gain_hint=gh,
        )
    if k in ("c2_matrix_scan", "matrix_scan"):
        return OpAlgebraicTraits(
            AlgebraicRole.INTERVAL_SCAN, sub_op=k, is_linear_in_basis=False,
            is_matrix_scan=True, scan_gain_hint="matrix_wy",
        )
    if k == "recurrent_carry":
        return OpAlgebraicTraits(
            AlgebraicRole.INTERVAL_SCAN, sub_op=k, is_linear_in_basis=True,
            is_recurrent_carry=True, is_additive=True,
        )
    if k in ("transfer", "transfer_node", "router_subspace_allreduce", "ep_rdma_dispatch", "ep_rdma_combine", "hier_softmax_reduce", "weight_ring_fetch", "crossing_sum_norm", "crossing_sum_sconv") or k in COLLECTIVE_ALIASES:
        ck = COLLECTIVE_ALIASES[k][0] if k in COLLECTIVE_ALIASES else ""
        return OpAlgebraicTraits(
            AlgebraicRole.TRANSFER, sub_op="transfer", is_linear_in_basis=True,
            is_norm=(k == "crossing_sum_norm"), is_publish=(k == "crossing_sum_norm"),
            collective_kind=ck,
        )
    if k in _LEGACY_INDEX_MAP_KINDS:
        return OpAlgebraicTraits(
            AlgebraicRole.INDEX_MAP, sub_op=k, is_linear_in_basis=False,
            is_rematerializable=(k in ("transpose", "concat")),
        )
    if k == "rope":
        return OpAlgebraicTraits(
            AlgebraicRole.ELEMENTWISE, sub_op="rope", is_linear_in_basis=False,
            is_rope=True, is_rematerializable=True,
        )
    if k in _LEGACY_REPR_KINDS:
        return OpAlgebraicTraits(
            AlgebraicRole.ELEMENTWISE, sub_op=k, is_linear_in_basis=True,
            is_repr_convert=True, is_rematerializable=True,
        )
    is_nonlin = k in POINTWISE_NONLINEAR_OPS
    is_bwd_or_zero = k == "zero_f32" or k.endswith("_bwd")
    return OpAlgebraicTraits(
        AlgebraicRole.ELEMENTWISE,
        sub_op=k or "elementwise",
        is_linear_in_basis=not is_nonlin,
        is_epilogue_fusible=not is_bwd_or_zero,
        supports_stream_ext=True,
        is_fusible_unary_epilogue=k in POINTWISE_EPILOGUE_FUSIBLE_OPS,
        is_activation=k in POINTWISE_ACTIVATION_OPS,
        is_rematerializable=True,
        is_binary=k in POINTWISE_BINARY_OPS,
        is_additive=k in POINTWISE_ADDITIVE_OPS,
        is_gated_act=k in ("swiglu", "geglu"),
        is_bias_add=k == "bias_add",
    )


def _decode_node_collective_kind(node: IRNode) -> str:
    ad, k = node.attrs, int(node.kind)
    raw = (
        ad.get("collective_kind")
        or (ad.get("collective") if isinstance(ad.get("collective"), str) else None)
        or (ad.get("transfer_edge") if isinstance(ad.get("transfer_edge"), str) else None)
        or ""
    )
    if (hit := COLLECTIVE_ALIASES.get(str(raw).strip().lower())) is not None:
        return hit[0]
    if k in (
        MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
        MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC_PUBLISH,
    ):
        return "all_reduce"
    if k == MG_OP_EP_RDMA_DISPATCH:
        return "all_to_all"
    if k == MG_OP_EP_RDMA_COMBINE:
        return "reduce_scatter"
    return "p2p"


def infer_ir_node_traits(node: IRNode) -> OpAlgebraicTraits:
    """Single ingestion boundary: derive ``OpAlgebraicTraits`` from ``TileMonoidProgram`` or legacy ``IRNode``."""
    from .tile_monoid_ir import TileMonoidProgram, classify_tile_program

    ad, k = node.attrs, int(node.kind)
    tp = ad.get("tile_program") if isinstance(ad.get("tile_program"), TileMonoidProgram) else None
    is_pub = (
        bool(ad.get("publish"))
        or bool(ad.get("direct_ring_publish"))
        or str(ad.get("publish_mode", "")).strip().upper() == "DIRECT_RING"
        or k in _LEGACY_PUBLISH_OPS
    )
    ck = _decode_node_collective_kind(node)

    def _finish(tr: OpAlgebraicTraits) -> OpAlgebraicTraits:
        upd: dict[str, Any] = {}
        if is_pub and not tr.is_publish:
            upd["is_publish"] = True
        if tr.role is AlgebraicRole.TRANSFER or is_pub:
            if not tr.collective_kind or any(ad.get(f) for f in ("collective_kind", "collective", "transfer_edge")):
                upd["collective_kind"] = ck
        if k == MG_OP_CROSSING_SUM_NORM and not tr.is_norm:
            upd["is_norm"] = True
        return dc_replace(tr, **upd) if upd else tr

    raw_ok = ad.get("op_kind")
    if isinstance(raw_ok, str) and raw_ok.strip():
        ok = raw_ok.strip().lower()
        if ok in ("streaming_fold", "streaming_row_fold") and tp is not None:
            return _finish(classify_tile_program(tp))
        if ok in ("elementwise", "pointwise"):
            if tp is not None and str(tp.kind).strip().lower() == "pointwise":
                tp_op = str(dict(tp.metadata).get("op_kind", "")).strip().lower()
                if tp_op and tp_op not in ("elementwise", "pointwise"):
                    return _finish(traits_for_op_kind(tp_op))
            if k == MG_OP_ELEMENTWISE and len(node.u) > 1 and int(node.u[1]) != 0:
                if (ew_op := EW_SUB_TO_OP.get(int(node.u[1]))) is not None:
                    return _finish(traits_for_op_kind(ew_op))
        return _finish(traits_for_op_kind(ok))
    if k == MG_OP_CROSSING_SUM_NORM:
        return OpAlgebraicTraits(
            AlgebraicRole.TRANSFER, sub_op="transfer", is_linear_in_basis=True,
            is_norm=True, is_publish=True, collective_kind="all_reduce",
        )
    if ad.get("collective") or ad.get("transfer_edge"):
        return _finish(OpAlgebraicTraits(AlgebraicRole.TRANSFER, sub_op="transfer", is_linear_in_basis=True, collective_kind=ck))
    if any(x in ad for x in ("pack_domain", "rmsnorm_pack_domain", "act_mul_pack_domain")):
        return _finish(traits_for_op_kind("pack_domain"))
    if "bias_add" in ad or (getattr(_abi, "MG_OP_BIAS_ADD", -1) >= 0 and k == int(getattr(_abi, "MG_OP_BIAS_ADD", -1))):
        return _finish(traits_for_op_kind("bias_add"))
    if "chunked_online_lse" in ad:
        return _finish(traits_for_op_kind("lm_head_topk_ce_bwd"))
    if "state_update" in ad and (sk := str(getattr(ad["state_update"], "op_kind", "")).strip().lower()) in ("adamw", "muon_ns", "muon_mom_prep"):
        return _finish(traits_for_op_kind("opt_adamw" if sk == "adamw" else "opt_muon_ns"))
    if "streaming_softmax" in ad or "streaming_softmax_splitkv" in ad:
        return _finish(traits_for_op_kind("attention"))
    if "dual_contract_act" in ad:
        return _finish(traits_for_op_kind("gate_up_act"))
    if ad.get("affine_scan") or "scan_gain_mode" in ad:
        return _finish(traits_for_op_kind("c2_affine_scan"))
    if "matrix_scan" in ad:
        return _finish(traits_for_op_kind("c2_matrix_scan"))
    if k in (MG_OP_LINEAR_DX, MG_OP_LINEAR_DW):
        return _finish(traits_for_op_kind(_LEGACY_PRE_TP_OP_MAP[k]))
    if "contract" in ad:
        return _finish(traits_for_op_kind("wcodec_linear" if ad.get("weight_codec") is not None else "linear"))
    if ad.get("standalone_rope"):
        return _finish(traits_for_op_kind("rope"))
    if k in _LEGACY_REPR_MG_OPS:
        return _finish(traits_for_op_kind("repr_convert"))
    if k in _LEGACY_PRE_TP_OP_MAP:
        return _finish(traits_for_op_kind(_LEGACY_PRE_TP_OP_MAP[k]))
    if tp is not None:
        tr = classify_tile_program(tp)
        if tr.role is AlgebraicRole.CONTRACTION and k in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH) and tr.sub_op == "linear":
            tr = dc_replace(tr, sub_op="wcodec_linear")
        return _finish(tr)
    if k in _LEGACY_POST_TP_OP_MAP:
        return _finish(traits_for_op_kind(_LEGACY_POST_TP_OP_MAP[k]))
    if k in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH):
        return _finish(traits_for_op_kind("wcodec_linear" if ad.get("weight_codec") is not None else "linear"))
    if k == MG_OP_ELEMENTWISE:
        return _finish(traits_for_op_kind(EW_SUB_TO_OP.get(int(node.u[1]) if len(node.u) > 1 else 0, "elementwise_nonlin")))
    return _finish(traits_for_op_kind("elementwise"))


def _effective_collective_for_node(node: IRNode) -> CollectiveEffect | None:
    if node.effects.collective is not None:
        return node.effects.collective
    if node.kind in _COLLECTIVE_OP_KINDS:
        ranks = tuple(int(r) for r in node.attrs.get("group_ranks", ()))
        if not ranks and node.attrs.get("explicit_tp2_p2p"):
            ranks = (0, 1)
        gname = str(node.attrs.get("group_name", "tp" if node.attrs.get("explicit_tp2_p2p") else ""))
        return CollectiveEffect(
            kind="allreduce",
            alg_class=ALG_C0_COMM,
            red_op=int(node.attrs.get("red_op", 0)),
            group_ranks=ranks,
            group_name=gname,
            payload_count=int(node.attrs.get("payload_count", 2 if node.kind in (MG_OP_DUAL_CROSSING_NORM, 1006) else 1)),
            sync_mode=str(node.attrs.get("sync_mode", "event")),
        )
    return None


@dataclass
class IRValue:
    """Factored IR edge/buffer carrying ``CodecExpr`` + ``OrthoBasis`` + ``DataDomain``."""

    name: str
    shape: tuple[int, ...]
    mg_dtype: int
    nbytes: int
    buf_id: int = -1
    buf_kind: int = MG_BUF_ARENA
    is_persistent: bool = False
    alias_of: str | None = None
    alias_byte_off: int = 0
    domain: DataDomain = DataDomain.RESIDUAL_ACT
    in_hadamard_basis: bool = False
    basis: OrthoBasis = IDENTITY_BASIS
    shard: ShardSpec | None = None
    mem_scope: MemScope = MemScope.LOCAL_HBM
    tied_param_id: str | None = None
    provenance: NumericalProvenance | None = None
    codec_expr: CodecExpr | None = None
    codec_descriptor: CodecDescriptor | None = None
    mixed_domain: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.in_hadamard_basis and self.basis == IDENTITY_BASIS:
            self.basis = RAD_FWHT64_BASIS
        elif not self.in_hadamard_basis and self.basis.is_hadamard:
            self.in_hadamard_basis = True
        if self.codec_descriptor is None and self.codec_expr is not None:
            self.codec_descriptor = lower_expr_to_descriptor(self.codec_expr)

    @property
    def is_weight(self) -> bool:
        return int(self.buf_kind) == MG_BUF_WEIGHT or self.domain == DataDomain.WEIGHT


@dataclass
class IRNode:
    """Flat factored IR node: ``(AlgebraicOp/kind, InEdges, OutEdges, Effects, Contract)``."""

    kind: int
    mg_dtype: int
    inputs: list[str | None]
    outputs: list[str | None]
    u: list[int] = field(default_factory=lambda: [0] * 8)
    f: list[float] = field(default_factory=lambda: [0.0] * 4)
    crossing_spec: tuple[int, int, int, int] | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    region_id: int = 0
    branch_id: int = 0
    effects: EffectSpec = field(default_factory=EffectSpec)
    numerics: NumericsContract = NumericsContract.BIT_EXACT
    cert: LoweringCertificate | None = None

    def clone(self, extra_attrs: Mapping[str, Any] | None = None) -> IRNode:
        return IRNode(
            int(self.kind), int(self.mg_dtype), list(self.inputs), list(self.outputs),
            list(self.u), list(self.f), self.crossing_spec,
            {**self.attrs, **(extra_attrs or {})},
            int(self.region_id), int(self.branch_id), dc_replace(self.effects),
            self.numerics, self.cert,
        )


@dataclass
class MeshIRGraph:
    """Canonical factored MeshIR graph with exact root-alias-aware partial order."""

    nodes: list[IRNode]
    values: dict[str, IRValue]
    pass_log: list[str] = field(default_factory=list)
    preds: dict[int, frozenset[int]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    solver_ledger: SolverLedger = field(default_factory=lambda: EMPTY_SOLVER_LEDGER)
    _non_collective_preds: dict[int, frozenset[int]] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        require_solver_ledger(self.solver_ledger, context="MeshIRGraph")

    def derive(
        self,
        *,
        nodes: list[IRNode] | None = None,
        values: dict[str, IRValue] | None = None,
        pass_log: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        solver_ledger: SolverLedger | None = None,
        pass_name: str = "MeshIRGraph.derive",
    ) -> MeshIRGraph:
        eff_ledger = self.solver_ledger if solver_ledger is None else require_solver_ledger(solver_ledger, context=pass_name)
        eff_ledger.assert_preserves(self.solver_ledger, pass_name=pass_name)
        keep_preds = nodes is None and bool(self.preds) and len(self.preds) == len(self.nodes)
        return MeshIRGraph(
            nodes=list(self.nodes) if nodes is None else nodes,
            values=dict(self.values) if values is None else values,
            pass_log=list(self.pass_log) if pass_log is None else pass_log,
            preds=dict(self.preds) if keep_preds else {},
            metadata=dict(self.metadata) if metadata is None else metadata,
            solver_ledger=eff_ledger,
            _non_collective_preds=dict(self._non_collective_preds)
            if (keep_preds and len(self._non_collective_preds) == len(self.nodes))
            else {},
        )

    def _root_buffer_name(self, val_name: str) -> str:
        cur, seen = val_name, set()
        while cur not in seen:
            seen.add(cur)
            val = self.values.get(cur)
            if val is None or val.alias_of is None:
                return cur
            cur = val.alias_of
        return val_name

    def _node_rw_roots(self, idx: int) -> tuple[set[str], set[str]]:
        nd = self.nodes[idx]
        reads = [x for x in nd.inputs if x is not None] + [x for x in nd.effects.reads if x]
        writes = [x for x in nd.outputs if x is not None] + [x for x in nd.effects.writes if x]
        muts = [x for x in nd.effects.mutates if x]
        return {self._root_buffer_name(x) for x in reads + muts}, {self._root_buffer_name(x) for x in writes + muts}

    def _fork_structure(self) -> tuple[list[tuple[int, int, int]], dict[int, int | None]]:
        stack: list[tuple[int, int]] = []
        pairs: list[tuple[int, int, int]] = []
        enclosing: dict[int, int | None] = {}
        for i, nd in enumerate(self.nodes):
            if nd.kind == MG_OP_PARALLEL_FORK:
                enclosing[i] = stack[-1][0] if stack else None
                stack.append((i, nd.region_id))
            elif nd.kind == MG_OP_PARALLEL_JOIN:
                pos = next((p for p in range(len(stack) - 1, -1, -1) if nd.region_id != 0 and stack[p][1] == nd.region_id), len(stack) - 1 if stack else None)
                if pos is not None:
                    f_idx, f_reg = stack.pop(pos)
                    pairs.append((f_idx, i, f_reg))
                enclosing[i] = stack[-1][0] if stack else None
            else:
                enc = stack[-1][0] if stack else None
                if nd.region_id != 0 and stack:
                    enc = next((fi for fi, fr in reversed(stack) if fr == nd.region_id), enc)
                enclosing[i] = enc
        return pairs, enclosing

    def _are_sibling_fork_branches(self, a: int, b: int, enclosing: dict[int, int | None]) -> bool:
        ea, eb = enclosing.get(a), enclosing.get(b)
        ba, bb = self.nodes[a].branch_id, self.nodes[b].branch_id
        return ea is not None and ea == eb and ba != 0 and bb != 0 and ba != bb

    def build_partial_order(self) -> dict[int, frozenset[int]]:
        n = len(self.nodes)
        adj: dict[int, set[int]] = {i: set() for i in range(n)}
        if n == 0:
            self.preds, self._non_collective_preds = {}, {}
            return self.preds
        last_writer: dict[str, int] = {}
        readers: dict[str, list[int]] = {}
        for j in range(n):
            rr, wr = self._node_rw_roots(j)
            for r in rr:
                if (lw := last_writer.get(r)) is not None and lw != j:
                    adj[j].add(lw)
            for r in wr:
                if (lw := last_writer.get(r)) is not None and lw != j:
                    adj[j].add(lw)
                adj[j].update(rd for rd in readers.get(r, ()) if rd != j)
            for r in rr - wr:
                readers.setdefault(r, []).append(j)
            for r in wr:
                last_writer[r], readers[r] = j, []
        fork_pairs, enclosing = self._fork_structure()
        for f_idx, j_idx, _ in fork_pairs:
            for k in range(f_idx + 1, j_idx):
                if enclosing.get(k) == f_idx:
                    adj[k].add(f_idx)
                    adj[j_idx].add(k)
            adj[j_idx].add(f_idx)
            pf, pb = enclosing.get(f_idx), self.nodes[f_idx].branch_id
            for p in range(f_idx):
                if enclosing.get(p) == pf and (pf is None or pb == 0 or self.nodes[p].branch_id in (0, pb)):
                    adj[f_idx].add(p)
            for q in range(j_idx + 1, n):
                if enclosing.get(q) == pf and (pf is None or pb == 0 or self.nodes[q].branch_id in (0, pb)):
                    adj[q].add(j_idx)
        for f in range(n):
            sc = (self.nodes[f].effects.fence_scope or "NONE").upper()
            if sc == "NONE":
                continue
            ef, bf = enclosing.get(f), self.nodes[f].branch_id
            glob = ef is None or bf == 0 or sc in _GLOBAL_FENCE_SCOPES
            for p in range(f):
                if enclosing.get(p) == ef and (glob or self.nodes[p].branch_id in (0, bf)):
                    adj[f].add(p)
            for q in range(f + 1, n):
                if enclosing.get(q) == ef and (glob or self.nodes[q].branch_id in (0, bf)):
                    adj[q].add(f)
        self._non_collective_preds = {k: frozenset(v) for k, v in adj.items()}
        prev_colls: list[tuple[int, CollectiveEffect]] = []
        for j in range(n):
            if (cj := _effective_collective_for_node(self.nodes[j])) is None:
                continue
            for i, ci in prev_colls:
                if _collectives_share_communicator(ci, cj) and not self._are_sibling_fork_branches(i, j, enclosing):
                    adj[j].add(i)
            prev_colls.append((j, cj))
        self.preds = {k: frozenset(v) for k, v in adj.items()}
        return self.preds

    def _ensure_preds(self) -> dict[int, frozenset[int]]:
        return self.build_partial_order() if (not self.preds or len(self.preds) != len(self.nodes)) else self.preds

    def _transitive_preds(self, *, use_non_collective: bool = False) -> dict[int, frozenset[int]]:
        preds = self._ensure_preds()
        if use_non_collective and len(self._non_collective_preds) == len(self.nodes):
            preds = self._non_collective_preds
        memo: dict[int, frozenset[int]] = {}

        def _reach(idx: int, visiting: set[int]) -> frozenset[int]:
            if idx in memo:
                return memo[idx]
            if idx in visiting:
                return frozenset()
            visiting.add(idx)
            acc = set(preds.get(idx, ()))
            for p in list(acc):
                acc.update(_reach(p, visiting))
            visiting.remove(idx)
            memo[idx] = frozenset(acc)
            return memo[idx]

        for i in range(len(self.nodes)):
            _reach(i, set())
        return memo

    def are_independent(self, a: int, b: int, *, allow_shared_collective: bool = False) -> bool:
        n = len(self.nodes)
        if not (0 <= a < n and 0 <= b < n):
            raise IndexError(f"Node index out of range: a={a}, b={b}, n={n}")
        if a == b:
            return False
        cl = self._transitive_preds(use_non_collective=allow_shared_collective)
        if a in cl[b] or b in cl[a]:
            return False
        ra, wa = self._node_rw_roots(a)
        rb, wb = self._node_rw_roots(b)
        if (wa & (rb | wb)) or (wb & (ra | wa)):
            return False
        fa, fb = (self.nodes[a].effects.fence_scope or "NONE").upper(), (self.nodes[b].effects.fence_scope or "NONE").upper()
        if (fa != "NONE" and fb != "NONE") or fa in _GLOBAL_FENCE_SCOPES or fb in _GLOBAL_FENCE_SCOPES:
            return False
        ca, cb = _effective_collective_for_node(self.nodes[a]), _effective_collective_for_node(self.nodes[b])
        if not allow_shared_collective and ca is not None and cb is not None and _collectives_share_communicator(ca, cb):
            _, enc = self._fork_structure()
            if not self._are_sibling_fork_branches(a, b, enc):
                return False
        return True

    def _value_birth_and_deaths(
        self, val_name: str, closure: dict[int, frozenset[int]], fork_pairs: list[tuple[int, int, int]]
    ) -> tuple[int | None, set[int], bool]:
        root_t = self._root_buffer_name(val_name)
        val_obj = self.values.get(val_name)
        birth: int | None = None
        deaths: set[int] = set()
        never_dies = bool(val_obj is not None and val_obj.is_persistent)
        for idx, nd in enumerate(self.nodes):
            rr, wr = self._node_rw_roots(idx)
            if root_t in wr:
                birth = idx if birth is None else birth
                deaths.add(idx)
            if root_t in rr:
                deaths.add(idx)
                if nd.attrs.get("is_graph_output"):
                    never_dies = True
        if val_obj is not None and val_obj.mem_scope == MemScope.P2P_VISIBLE and not never_dies:
            if birth is not None and not deaths:
                deaths.add(birth)
            joins = [j_idx for f_idx, j_idx, _ in fork_pairs if any(f_idx < d < j_idx for d in deaths)]
            if joins:
                deaths.update(joins)
            else:
                retires = [
                    idx for idx, nd in enumerate(self.nodes)
                    if (nd.kind == MG_OP_PARALLEL_JOIN or (nd.effects.fence_scope or "NONE").upper() != "NONE" or nd.attrs.get("p2p_retire") or nd.attrs.get("retire"))
                    and deaths and all(d == idx or d in closure.get(idx, frozenset()) for d in deaths)
                ]
                if not retires:
                    never_dies = True
                else:
                    deaths = {r for r in retires if not any(o != r and o in closure.get(r, frozenset()) for o in retires)}
        return birth, deaths, never_dies

    def is_co_reachable(self, val_a: str, val_b: str) -> bool:
        if val_a == val_b:
            return True
        cl = self._transitive_preds()
        fp, _ = self._fork_structure()
        ba, da, na = self._value_birth_and_deaths(val_a, cl, fp)
        bb, db, nb = self._value_birth_and_deaths(val_b, cl, fp)
        a_lt_b = not na and bb is not None and bool(da) and all(d in cl.get(bb, frozenset()) for d in da)
        b_lt_a = not nb and ba is not None and bool(db) and all(d in cl.get(ba, frozenset()) for d in db)
        return not (a_lt_b or b_lt_a)

    def users_of(self, val_name: str) -> list[int]:
        return [i for i, n in enumerate(self.nodes) if val_name in n.inputs]

    def producer_of(self, val_name: str) -> int | None:
        return next((i for i, n in enumerate(self.nodes) if val_name in n.outputs), None)

    def dataflow_index(self) -> tuple[dict[str, int], dict[str, list[int]], list[int]]:
        """O(V+E) pass returning ``(producer_of, users_of, kahn_topo_order)``."""
        n = len(self.nodes)
        first_w: dict[str, int] = {}
        for i, nd in enumerate(self.nodes):
            for o in nd.outputs:
                if o is not None and o not in first_w:
                    first_w[o] = i
        last_w: dict[str, int] = {}
        users: dict[str, list[int]] = {}
        adj: dict[int, list[int]] = {i: [] for i in range(n)}
        indeg = [0] * n
        seen: set[tuple[int, int]] = set()
        for i, nd in enumerate(self.nodes):
            for inp in nd.inputs:
                if inp is None:
                    continue
                users.setdefault(inp, []).append(i)
                s = last_w.get(inp) if inp in last_w else first_w.get(inp)
                if s is not None and s != i and (s, i) not in seen:
                    seen.add((s, i))
                    adj[s].append(i)
                    indeg[i] += 1
            for o in nd.outputs:
                if o is not None:
                    last_w[o] = i
        q, order = deque(i for i in range(n) if indeg[i] == 0), []
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(order) < n:
            seen_o = set(order)
            order.extend(i for i in range(n) if i not in seen_o)
        return last_w, users, order

    def replace_all_uses(self, old_name: str, new_name: str) -> None:
        if old_name == new_name:
            return
        for n in self.nodes:
            n.inputs = [new_name if x == old_name else x for x in n.inputs]
            eff = n.effects
            if old_name in eff.reads or old_name in eff.writes or old_name in eff.mutates:
                n.effects = dc_replace(
                    eff,
                    reads=tuple(new_name if x == old_name else x for x in eff.reads),
                    writes=tuple(new_name if x == old_name else x for x in eff.writes),
                    mutates=tuple(new_name if x == old_name else x for x in eff.mutates),
                )
        for v in self.values.values():
            if v.alias_of == old_name:
                v.alias_of = new_name
        self.preds = {}
        self._non_collective_preds = {}


# ============================================================================
# 3. Minimal Structural Passes & Factored Pipeline Entrypoint
# ============================================================================

_HOIST_PROTECTED_MEM_SCOPES = frozenset({
    MemScope.P2P_VISIBLE,
    MemScope.KV_POOL,
    MemScope.DEVICE_EPOCH_STATE,
})


class PassHoistTransientBuffers:
    """Promote non-persistent interior SSA values to ``MG_BUF_TRANSIENT``."""

    def run(self, graph: MeshIRGraph) -> MeshIRGraph:
        hoisted = 0
        new_values: dict[str, IRValue] = {}
        for name, val in graph.values.items():
            if (
                val.is_persistent
                or val.buf_kind in (MG_BUF_WEIGHT, MG_BUF_STATE, MG_BUF_PAGETABLE, MG_BUF_VIEW)
                or val.mem_scope in _HOIST_PROTECTED_MEM_SCOPES
            ):
                new_values[name] = val
                continue
            if graph.producer_of(name) is not None and val.buf_kind != MG_BUF_TRANSIENT:
                new_values[name] = dc_replace(val, buf_kind=MG_BUF_TRANSIENT, mem_scope=MemScope.TRANSIENT_ARENA)
                hoisted += 1
            else:
                new_values[name] = val
        new_pass_log = [*graph.pass_log, f"PassHoistTransientBuffers(hoisted={hoisted})"]
        return graph.derive(
            values=new_values,
            pass_log=new_pass_log,
            pass_name="PassHoistTransientBuffers",
        )


class PassBuildPartialOrderAndEffects:
    """Materialize root-alias-aware partial order on ``MeshIRGraph``."""

    def run(self, graph: MeshIRGraph) -> int:
        preds = graph.build_partial_order()
        n_edges = sum(len(v) for v in preds.values())
        graph.pass_log.append(f"PassBuildPartialOrderAndEffects(nodes={len(graph.nodes)},edges={n_edges})")
        return n_edges


class PassVerifyTypedDomains:
    """Structural verification that typed contractions carry explicit input domains."""

    def run(self, graph: MeshIRGraph) -> int:
        checked = 0
        for idx, nd in enumerate(graph.nodes):
            if nd.kind == MG_OP_AIR_KERNEL and "contract" in nd.attrs:
                ec = nd.attrs["contract"]
                if ec.a_domain is None or ec.b_domain is None:
                    raise TypeError(f"Node #{idx}: untyped TensorContract reached late lowering")
                checked += 1
            elif nd.kind == MG_OP_AIR_KERNEL and "streaming_softmax" in nd.attrs:
                sc = nd.attrs["streaming_softmax"]
                if sc.index_gather is None and (sc.q_domain is None or sc.k_domain is None or sc.v_domain is None):
                    raise TypeError(f"Node #{idx}: untyped StreamingSoftmaxContract reached late lowering")
                checked += 1
        graph.pass_log.append(f"PassVerifyTypedDomains(checked={checked})")
        return checked


def run_numerics_ir_pipeline(
    graph: MeshIRGraph,
    *,
    verify_typed_domains: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
    min_snr_db: float | None = None,
) -> MeshIRGraph:
    """Minimal factored IR pipeline: hoist transient buffers, build partial order, optionally verify."""
    opts: dict[str, Any] = {}
    if int(tp_size) != 1:
        opts["tp_size"] = int(tp_size)
    if int(tp_rank) != 0:
        opts["tp_rank"] = int(tp_rank)
    if min_snr_db is not None:
        opts["min_snr_db"] = float(min_snr_db)
    if opts:
        merged_meta = dict(graph.metadata)
        prev_opts = merged_meta.get("numerics_pipeline_opts")
        merged_opts = dict(prev_opts) if isinstance(prev_opts, dict) else {}
        merged_opts.update(opts)
        merged_meta["numerics_pipeline_opts"] = merged_opts
        graph = graph.derive(metadata=merged_meta, pass_name="run_numerics_ir_pipeline.opts")
    graph = PassHoistTransientBuffers().run(graph)
    if verify_typed_domains:
        PassVerifyTypedDomains().run(graph)
    PassBuildPartialOrderAndEffects().run(graph)
    return graph


__all__ = sorted({
    *[k for k in _abi.__all__ if k.startswith(("MG_OP_", "MG_BUF_", "MG_DTYPE_", "MG_WIRE_", "MG_EW_", "MG_DRAFT_MASK_"))],
    "ALG_C0_COMM", "ALG_C1_LIFTED", "ALG_C2_INTERVAL", "ALG_NONE", "COLLECTIVE_ALIASES",
    "CodecDescriptor", "CodecExpr", "EW_SUB_TO_OP",
    "CollectiveEffect", "DataDomain", "EffectSpec",
    "EquivalenceWitness", "IDENTITY_BASIS", "IRNode", "IRValue", "KVViewMode",
    "KVViewSpec", "KernelScope", "LoweringCertificate", "MemScope", "MeshIRGraph",
    "NoFeasiblePlanError", "NumericalProvenance", "NumericsContract", "OrthoBasis", "OrthoKind",
    "PassBuildPartialOrderAndEffects", "PassHoistTransientBuffers", "PassVerifyTypedDomains",
    "RAD_FWHT64_BASIS", "ShardSpec", "WorkloadContract", "effects_conflict",
    "infer_ir_node_traits", "normalize_collective_kind", "run_numerics_ir_pipeline", "traits_for_op_kind",
})
