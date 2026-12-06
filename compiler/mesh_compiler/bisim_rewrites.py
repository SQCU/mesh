# SPDX-License-Identifier: Apache-2.0
"""P4: Tier-1 weak_bisim Rewrite Engine with EquivalenceWitness Emission.

Implements Section 4 of ``design/SPEC-aot-placement-collective-bisimulation.md``.
Executes strictly semantics-preserving Tier-1 ``weak_bisim`` rewrites on a
``TypedLayerGraph`` until fixed point, emitting verifiable ``EquivalenceWitness``
certificates for every rewrite applied:

  1. ``PassCancelOrthogonalTransforms``:
     ``(H Q)(H K)^T = Q K^T`` & ``H^-1(sum P H V) = sum P V`` —
     eliminates redundant per-token inverse FWHT inside orthogonal-basis KV attention.
  2. ``PassCoalesceLinearAllReduce`` (``AR(A) + AR(B) = AR(A + B)``):
     when two ``Partial(ALG_C0_COMM, sum, ax)`` branches meet at a ``RESIDUAL_ADD``,
     defers reduction across the linear addition so two AllReduces coalesce into one!
     Fail-closed: NEVER commutes ``Partial`` across ``ALG_NONE`` non-linearities.
  3. ``PassCommuteSoftCapBeforeGather``:
     ``Gather(SoftCap(Shard(X))) = SoftCap(Gather(Shard(X)))`` —
     keeps elementwise ``SoftCap`` inside row-sharded ``lm_head`` before vocab gather,
     matching ``test_t8_lm_head_compiled_plan``'s exact shard-local softcap invariant.
  4. ``PassUnifyLiftedSoftmaxTree`` (``ALG_C1_LIFTED`` associativity):
     unifies intra-GPU SM Split-K and inter-GPU CP online-softmax `(m, l, o)` merges
     into a single hierarchical ``HIER_SOFTMAX_REDUCE`` tree (empty-partition safe).
  5. ``PassCommuteQuantBeforeDispatch``:
     ``QUANT_NVFP4(EP_DISPATCH(X)) = EP_DISPATCH(QUANT_NVFP4(X))`` —
     commutes block-16 row-local NVFP4 quantization across row-permutation EP
     dispatch (`3.556x` wire reduction, `0.5625 B/elem`), eliminating redundant
     post-dispatch quantization. Fail-closed when the execution regime requires
     BF16 (e.g. W4A16 ``SIMD_GEMV`` / ``GROUPED_SMALL_ME``) or cross-row input
     ops are present.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any

from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, RED_SUM_F32
from .basis_gauge_types import (
    FWHT64_FRAME,
    IDENTITY_BASIS_TYPE,
    AlgebraicFrame,
    BasisGaugeTypeError,
    CollectiveAxisPayload,
    DiagGauge,
    DiagonalGaugePayload,
    ENodePayload,
    FoldMonoidPayload,
    GenericENodePayload,
    OrthoBasisPayload,
    check_monoid_fold,
    parse_enode_payload,
)
from .codec_algebra import (
    ATOM_FP4_E2M1,
    ATOM_FP8_E4M3,
    ATOM_INT6,
    ATOM_INT8,
    ATOM_WIRE_BF16,
    CodecExpr,
    DiagonalGauge,
    OrthoWrap,
    WireCodecExpr,
    can_absorb_ortho_into_weight,
    effective_bpe,
    evaluate_operator_moments,
    is_homomorphic_for_monoid,
    is_ortho_invariant_op,
)
from .codec_registry import (
    CODEC_DEFINITIONS,
    IDENTITY_BASIS,
    RAD_FWHT64_BASIS,
    EquivalenceWitness,
    KVViewMode,
)
from .hardware_model import (
    ClusterGraph,
    DmaDriverCaps,
    NodeArch,
    TransportProfile,
    resolve_node_arch_from_model,
    resolve_transport_profile,
)
from .placement_ir import (
    DeviceMesh,
    OpAlgebraicKind,
    ReshardMorphism,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
    type_check_graph,
)


@dataclass(frozen=True)
class RewriteResult:
    """Result of running the stratified Tier-1 ``weak_bisim`` rewrite engine."""

    graph: TypedLayerGraph
    edge_morphisms: dict[tuple[str, str], tuple[ReshardMorphism, ...]]
    witnesses: tuple[EquivalenceWitness, ...]
    applied_rules: tuple[str, ...]
    iterations: int


def _rewrite_cancel_orthogonal_kv(
    graph: TypedLayerGraph,
) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    """Cancel per-token inverse FWHT inside orthogonal-basis KV attention."""
    new_nodes: list[TypedIRNode] = []
    witnesses: list[EquivalenceWitness] = []
    rules: list[str] = []

    for node in graph.nodes:
        if node.op_kind == OpAlgebraicKind.PAGED_ATTENTION and not node.attrs.get(
            "ortho_cancelled", False
        ):
            kv_codec = node.attrs.get("kv_codec")
            cdef = CODEC_DEFINITIONS.get(kv_codec) if kv_codec else None
            kv_view = node.out_type.kv_view
            # Orthogonal cancellation requires an orthogonal basis (FWHT64) AND
            # independent K/V (or identical K==V) — NOT RoPE-rotated dual-view K!=V!
            if (
                cdef is not None
                and cdef.basis != IDENTITY_BASIS
                and (
                    (kv_view is not None and kv_view.mode == KVViewMode.IDENTICAL)
                    or (kv_view is None and node.attrs.get("independent_kv") is True)
                )
            ):
                new_attrs = dict(node.attrs)
                new_attrs["ortho_cancelled"] = True
                new_attrs["q_pre_rotate"] = cdef.basis.kind.value
                new_attrs["o_post_inv_rotate"] = cdef.basis.kind.value
                new_attrs["per_token_inv_fwht"] = False
                new_nodes.append(replace(node, attrs=new_attrs))
                witnesses.append(
                    EquivalenceWitness(
                        kind="weak_bisim",
                        rule=(
                            f"cancel_orthogonal_kv:{node.name}:{cdef.basis.kind.value}"
                        ),
                        achieved_snr_db=60.0,
                        eps_kl=0.0,
                        cast_points=(
                            f"{node.name}.q_rotate",
                            f"{node.name}.o_inv_rotate",
                        ),
                    )
                )
                rules.append(f"cancel_orthogonal_kv:{node.name}")
                continue
        new_nodes.append(node)

    return replace(graph, nodes=tuple(new_nodes)), witnesses, rules


def _rewrite_coalesce_linear_allreduce(
    graph: TypedLayerGraph,
) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    """Coalesce two Partial(C0, sum, ax) branches entering a linear RESIDUAL_ADD.

    Turns ``AR(A) + AR(B)`` (2 AllReduces) into ``AR(A + B)`` (1 AllReduce) by
    lifting ``RESIDUAL_ADD``'s input/output types to ``Partial(C0, sum, ax)`` so
    the downstream non-linear consumer discharges ONE single AllReduce!
    Strictly refuses to touch ``ROW_LOCAL_NONLINEAR`` or ``ROW_REDUCE_NONLINEAR``.
    """
    prod_types: dict[str, TensorType] = dict(graph.input_types)
    for n in graph.nodes:
        prod_types[n.output] = n.out_type

    new_nodes: list[TypedIRNode] = []
    witnesses: list[EquivalenceWitness] = []
    rules: list[str] = []

    consumed = {v for n in graph.nodes for v in n.inputs} - set(graph.outputs)
    for node in graph.nodes:
        if (
            node.op_kind == OpAlgebraicKind.RESIDUAL_ADD
            and len(node.inputs) == 2
            and node.output in consumed
            and node.in_types == (node.out_type, node.out_type)
            and not node.out_type.reduction.is_partial
        ):
            inputs = list(node.inputs)
            types = [prod_types[v] for v in inputs]
            partials = [t for t in types if t.reduction.is_partial]
            if (
                partials
                and partials[0].reduction.alg_class == ALG_C0_COMM
                and partials[0].reduction.red_op == RED_SUM_F32
                and all(t == partials[0] for t in partials)
                and all(
                    replace(t, reduction=node.out_type.reduction) == node.out_type
                    for t in types
                )
            ):
                new_out_type = partials[0]
                shared_red = new_out_type.reduction
                # Replicated residuals contribute on the zero coordinate of the
                # pending axes only. Make the operation explicit in the IR.
                for i, t in enumerate(types):
                    if not t.reduction.is_partial:
                        value = f"{node.name}_rank_zero_{i}"
                        while value in prod_types:
                            value += "_"
                        new_nodes.append(
                            TypedIRNode(
                                value,
                                OpAlgebraicKind.RANK_ZERO_INJECT,
                                (inputs[i],),
                                value,
                                (t,),
                                new_out_type,
                                attrs={"axes": shared_red.pending_axes},
                            )
                        )
                        prod_types[value] = new_out_type
                        inputs[i] = value
                new_in_types = (new_out_type, new_out_type)
                new_attrs = dict(node.attrs)
                new_attrs["coalesced_linear_allreduce_axes"] = shared_red.pending_axes
                new_nodes.append(
                    replace(
                        node,
                        inputs=tuple(inputs),
                        in_types=new_in_types,
                        out_type=new_out_type,
                        allow_partial_input=True,
                        attrs=new_attrs,
                    )
                )
                prod_types[node.output] = new_out_type
                witnesses.append(
                    EquivalenceWitness(
                        kind="weak_bisim",
                        rule=(
                            f"coalesce_linear_allreduce:{node.name}:"
                            f"{shared_red.pending_axes}"
                        ),
                        achieved_snr_db=60.0,
                        eps_kl=0.0,
                        cast_points=(f"{node.name}.sum_before_ar",),
                    )
                )
                rules.append(f"coalesce_linear_allreduce:{node.name}")
                continue
        new_nodes.append(node)

    return replace(graph, nodes=tuple(new_nodes)), witnesses, rules


def _rewrite_commute_softcap_before_gather(
    graph: TypedLayerGraph,
) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    """Keep row-local SoftCap inside sharded vocab dim before AllGather.

    When producer outputs ``Shard(vocab_dim, ax)`` (Concrete) and a downstream
    ``ROW_LOCAL_NONLINEAR`` (``softcap``) asks for ``Replicated``, rewrite the
    ``softcap`` node to operate directly on ``Shard(vocab_dim, ax)`` so AllGather
    happens *after* SoftCap (or is skipped entirely for shard-local top-k!).
    """
    prod_types: dict[str, TensorType] = dict(graph.input_types)
    for n in graph.nodes:
        prod_types[n.output] = n.out_type

    new_nodes: list[TypedIRNode] = []
    witnesses: list[EquivalenceWitness] = []
    rules: list[str] = []

    consumed = {v for n in graph.nodes for v in n.inputs} - set(graph.outputs)
    for node in graph.nodes:
        if (
            node.op_kind == OpAlgebraicKind.ROW_LOCAL_NONLINEAR
            and node.output in consumed
            and len(node.inputs) == 1
            and node.attrs.get("elementwise_op") == "softcap"
            and not node.attrs.get("commuted_before_gather", False)
        ):
            src_t = prod_types.get(node.inputs[0])
            req_t = node.in_types[0]
            if (
                src_t is not None
                and not src_t.reduction.is_partial
                and node.out_type == req_t
                and src_t.placement != req_t.placement
                and all(isinstance(d, int) for d, _ in src_t.placement.dim_map)
                and all(
                    src_t.placement.axes_for(d)[: len(axes)] == axes
                    for d, axes in req_t.placement.dim_map
                )
            ):
                new_in = replace(req_t, placement=src_t.placement)
                new_out = replace(node.out_type, placement=src_t.placement)
                new_attrs = dict(node.attrs)
                new_attrs["commuted_before_gather"] = True
                new_nodes.append(
                    replace(
                        node,
                        in_types=(new_in,),
                        out_type=new_out,
                        attrs=new_attrs,
                    )
                )
                prod_types[node.output] = new_out
                witnesses.append(
                    EquivalenceWitness(
                        kind="weak_bisim",
                        rule=f"commute_softcap_before_gather:{node.name}",
                        achieved_snr_db=60.0,
                        eps_kl=0.0,
                        cast_points=(f"{node.name}.shard_local_softcap",),
                    )
                )
                rules.append(f"commute_softcap_before_gather:{node.name}")
                continue
        new_nodes.append(node)

    return replace(graph, nodes=tuple(new_nodes)), witnesses, rules


def _rewrite_unify_lifted_softmax_tree(
    graph: TypedLayerGraph,
) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    """Annotate CP ``Partial(ALG_C1_LIFTED)`` attention with SM+CP merge tree."""
    new_nodes: list[TypedIRNode] = []
    witnesses: list[EquivalenceWitness] = []
    rules: list[str] = []

    for node in graph.nodes:
        if (
            node.op_kind == OpAlgebraicKind.PAGED_ATTENTION
            and node.out_type.reduction.alg_class == ALG_C1_LIFTED
            and node.out_type.reduction.is_partial
            and not node.attrs.get("unified_c1_lifted_tree", False)
        ):
            new_attrs = dict(node.attrs)
            new_attrs["unified_c1_lifted_tree"] = True
            new_attrs["empty_partition_safe"] = True
            new_attrs["merge_levels"] = (
                "sm_split_k",
                *node.out_type.reduction.pending_axes,
            )
            new_nodes.append(replace(node, attrs=new_attrs))
            witnesses.append(
                EquivalenceWitness(
                    kind="weak_bisim",
                    rule=(
                        f"unify_c1_lifted_softmax_tree:{node.name}:"
                        f"{node.out_type.reduction.pending_axes}"
                    ),
                    achieved_snr_db=60.0,
                    eps_kl=0.0,
                    cast_points=(f"{node.name}.c1_lifted_tree",),
                )
            )
            rules.append(f"unify_c1_lifted_softmax_tree:{node.name}")
            continue
        new_nodes.append(node)

    return replace(graph, nodes=tuple(new_nodes)), witnesses, rules


def _rewrite_commute_quant_before_dispatch(
    graph: TypedLayerGraph,
) -> tuple[TypedLayerGraph, list[EquivalenceWitness], list[str]]:
    """Commute block-16 row-local NVFP4 quantization before row-permutation EP dispatch.

    ``QUANT_NVFP4(EP_DISPATCH(X)) = EP_DISPATCH(QUANT_NVFP4(X))`` reduces dispatch
    wire traffic by ``3.556x`` (``0.5625 B/elem`` vs ``2.0 B/elem`` BF16) and
    eliminates redundant post-dispatch quantization.

    Fail-closed: never commutes when ``regime_accepts_nvfp4`` is ``False`` (e.g.
    W4A16 BF16 ``SIMD_GEMV`` / ``GROUPED_SMALL_ME``), when ``cross_row_input_op``
    is ``True``, or when a statically known feature width is not divisible by 16.
    """
    new_nodes: list[TypedIRNode] = []
    witnesses: list[EquivalenceWitness] = []
    rules: list[str] = []

    for node in graph.nodes:
        is_dispatch_node = (
            node.op_kind == OpAlgebraicKind.MOE_BLOCK
            and node.attrs.get("ep_dispatch", True) is not False
        ) or node.attrs.get("ep_dispatch") is True

        if (
            is_dispatch_node
            and node.attrs.get("input_quant_dtype") == "nvfp4"
            and not node.attrs.get("quant_commuted_before_dispatch", False)
            and bool(node.attrs.get("regime_accepts_nvfp4", True))
            and not bool(node.attrs.get("cross_row_input_op", False))
        ):
            # Block-16 NVFP4 quantization requires feature width divisible by 16.
            if (
                node.in_types
                and node.in_types[0].shape
                and isinstance(node.in_types[0].shape[-1], int)
                and node.in_types[0].shape[-1] % 16 != 0
            ):
                new_nodes.append(node)
                continue

            new_attrs = dict(node.attrs)
            new_attrs["quant_commuted_before_dispatch"] = True
            new_attrs["dispatch_wire_codec"] = "nvfp4_wire_v1"
            new_attrs["dispatch_bytes_per_elem"] = 0.5625
            new_attrs["post_dispatch_quant_eliminated"] = True
            new_nodes.append(
                replace(node, wire_codec="nvfp4_wire_v1", attrs=new_attrs)
            )
            witnesses.append(
                EquivalenceWitness(
                    kind="weak_bisim",
                    rule=f"commute_quant_before_dispatch:{node.name}:nvfp4",
                    achieved_snr_db=60.0,
                    eps_kl=0.0,
                    cast_points=(f"{node.name}.pre_dispatch_nvfp4_quant",),
                )
            )
            rules.append(f"commute_quant_before_dispatch:{node.name}")
            continue
        new_nodes.append(node)

    return replace(graph, nodes=tuple(new_nodes)), witnesses, rules


PassCommuteQuantBeforeDispatch = _rewrite_commute_quant_before_dispatch


def run_weak_bisim_rewrites(
    graph: TypedLayerGraph,
    mesh: DeviceMesh,
    *,
    max_iterations: int = 8,
) -> RewriteResult:
    """Run Tier-1 ``weak_bisim`` rewrites to fixed point and fail-closed type-check."""
    # Verify input graph is well-typed before rewriting
    type_check_graph(graph, mesh)

    cur = graph
    all_witnesses: list[EquivalenceWitness] = []
    all_rules: list[str] = []
    iters = 0

    passes = (
        _rewrite_cancel_orthogonal_kv,
        _rewrite_coalesce_linear_allreduce,
        _rewrite_commute_softcap_before_gather,
        _rewrite_unify_lifted_softmax_tree,
        _rewrite_commute_quant_before_dispatch,
    )

    for iters in range(1, max_iterations + 1):
        changed = False
        for fn in passes:
            nxt, ws, rs = fn(cur)
            if rs:
                cur = nxt
                all_witnesses.extend(ws)
                all_rules.extend(rs)
                changed = True
        if not changed:
            break

    # Fail-closed type check of the rewritten graph!
    edges = type_check_graph(cur, mesh)
    return RewriteResult(
        graph=cur,
        edge_morphisms=edges,
        witnesses=tuple(all_witnesses),
        applied_rules=tuple(all_rules),
        iterations=iters,
    )


# ============================================================================
# E-Graph Equality Saturation (Willsey et al. 2021, egg) over Algebraic,
# Orthogonal/Hadamard, Adjoint/Contravariant & Fabric-Codec Identities
# ============================================================================

DEFAULT_EGRAPH_RULE_GROUPS: frozenset[str] = frozenset(
    {
        "weak_bisim",
        "collective_monoid",
        "ortho_hadamard",
        "adjoint",
        "rope_so2",
        "diag_gauge",
        "quant_gather_layout",
    }
)

_ADJOINT_OP_MAP: dict[str, str] = {
    "fwht64": "fwht64",
    "fwht": "fwht",
    "ifwht64": "ifwht64",
    "inv_fwht": "inv_fwht",
    "rope": "rope_inv",
    "rope_inv": "rope",
    "diag_gauge": "diag_gauge",
    "diag_gauge_inv": "diag_gauge_inv",
    "allgather": "reducescatter_sum",
    "reducescatter_sum": "allgather",
    "broadcast": "allreduce_sum",
    "allreduce_sum": "allreduce_sum",
    "allreduce": "allreduce",
    "alltoall": "alltoall_t",
    "alltoall_t": "alltoall",
    "affine_scan_fwd": "affine_scan_rev",
    "affine_scan_rev": "affine_scan_fwd",
    "online_softmax_cp": "c0_sum_dq_rs_dkv",
}

_REV_ADJOINT_1ARY_MAP: dict[str, str] = {
    "reducescatter_sum": "allgather",
    "allgather": "reducescatter_sum",
    "allreduce_sum": "allreduce_sum",
    "alltoall_t": "alltoall",
    "alltoall": "alltoall_t",
    "affine_scan_rev": "affine_scan_fwd",
    "affine_scan_fwd": "affine_scan_rev",
    "fwht64": "fwht64",
    "rope_inv": "rope",
    "rope": "rope_inv",
    "diag_gauge": "diag_gauge",
    "diag_gauge_inv": "diag_gauge_inv",
}

_FWHT_OPS: frozenset[str] = frozenset({"fwht64", "ifwht64", "fwht", "inv_fwht"})
_COLLECTIVE_OPS: frozenset[str] = frozenset(
    {
        "allreduce_sum",
        "allreduce",
        "reducescatter_sum",
        "reducescatter",
        "allgather",
        "broadcast",
        "alltoall",
        "alltoall_t",
        "ep_dispatch",
        "affine_scan_fwd",
        "affine_scan_rev",
        "online_softmax_cp",
        "c0_sum_dq_rs_dkv",
    }
)
_QUANT_CODEC_OPS: frozenset[str] = frozenset(
    {"quant", "quant_nvfp4", "codec", "wire_encode", "wire_codec"}
)


def adjoint_op(op_name: str) -> str | None:
    """Return the exact algebraic adjoint operator name, or ``None`` if unknown."""
    return _ADJOINT_OP_MAP.get(str(op_name).strip().lower())


def _payload_to_dict(payload: Any) -> dict[str, Any]:
    """Safely convert an ENode payload (typed ENodePayload, tuple-of-pairs, dict, or str) into a dict."""
    if not payload:
        return {}
    if isinstance(payload, FoldMonoidPayload):
        return {
            "monoid_kind": payload.monoid_kind.value,
            "scan_gain_mode": payload.scan_gain_mode.value,
            "block_scalar_gain": payload.block_scalar_gain,
            "codec_expr": payload.codec_expr,
            "positive": payload.positive,
        }
    if isinstance(payload, DiagonalGaugePayload):
        return {
            "scale_id": payload.scale_id,
            "positive": payload.positive,
            "folded_into_norm": payload.folded_into_norm,
        }
    if isinstance(payload, OrthoBasisPayload):
        return {"basis": payload.basis, "group_size": payload.group_size}
    if isinstance(payload, CollectiveAxisPayload):
        return {
            "axis": payload.axis,
            "group_name": payload.group_name,
            "wire_codec": payload.wire_codec,
        }
    if isinstance(payload, GenericENodePayload):
        return {k: v for k, v in payload.items}
    if isinstance(payload, dict):
        return dict(payload)
    if isinstance(payload, (tuple, list)):
        out: dict[str, Any] = {}
        for item in payload:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                out[item[0]] = item[1]
        return out
    if isinstance(payload, str):
        return {"axis": payload, "value": payload}
    return {}


def _payload_as_pairs(
    payload: tuple[tuple[str, object], ...] | ENodePayload,
) -> tuple[tuple[str, object], ...]:
    return payload if isinstance(payload, tuple) else tuple(sorted(_payload_to_dict(payload).items()))


def _same_collective_group(
    p1: Any,
    p2: Any,
) -> bool:
    """True when two collective payloads target the same axis/group."""
    if p1 == p2:
        return True
    d1, d2 = _payload_to_dict(p1), _payload_to_dict(p2)
    keys = ("axis", "axes", "group", "group_name")
    if any(k in d1 or k in d2 for k in keys):
        return all(d1.get(k) == d2.get(k) for k in keys)
    return False


def _fold_monoid_is_fwht_homomorphic(fold_nd: ENode) -> tuple[bool, str]:
    """Check ``fold_monoid`` against phantom ``basis_gauge_types`` and ``codec_algebra``."""
    pdict = _payload_to_dict(fold_nd.payload)
    raw_mk = str(
        pdict.get("monoid_kind", pdict.get("monoid", pdict.get("kind", "c0_add")))
    )
    typed = parse_enode_payload("fold_monoid", fold_nd.payload)
    if not isinstance(typed, FoldMonoidPayload):
        return False, raw_mk

    # 1. Phantom Basis x Gauge judgment (fail-closed on FWHT64 + C0_MAX/C0_MIN/C2_DIAG/C2_MATRIX)
    try:
        check_monoid_fold(
            FWHT64_FRAME,
            typed.monoid_kind,
            gain_mode=typed.scan_gain_mode,
        )
    except BasisGaugeTypeError:
        return False, raw_mk

    # 2. Inner codec homomorphism check (e.g. OrthoWrap / WireCodecExpr)
    raw_expr = typed.codec_expr
    if isinstance(raw_expr, (OrthoWrap, WireCodecExpr)):
        ortho_expr: CodecExpr = raw_expr
    elif raw_expr is not None:
        ortho_expr = OrthoWrap(RAD_FWHT64_BASIS, raw_expr)
    else:
        ortho_expr = OrthoWrap(RAD_FWHT64_BASIS, ATOM_WIRE_BF16)
    ok = is_homomorphic_for_monoid(
        ortho_expr, raw_mk, block_scalar_gain=typed.block_scalar_gain
    )
    return ok, raw_mk


def _fold_monoid_is_diag_gauge_homomorphic(
    fold_nd: ENode,
    gauge_payload: Any = (),
) -> tuple[bool, str]:
    """Check ``fold_monoid`` against positive/general ``DiagonalGauge`` homomorphism.

    Exact algebraic dual of Hadamard ``H``:
      - ``c0_add``, ``c2_affine_scan`` (BOTH scalar AND diagonal per-channel gain!),
        ``c1_online_softmax``: ``True`` (since ``D(a * h + b) = a * (D h) + D b``).
      - ``c0_max`` / ``c0_min``: ``True`` iff gauge is strictly positive (``d > 0``).
      - ``c2_matrix_scan`` / ``matrix_wy``, ``c0_prod``, ``c1_welford``: ``False``.
    """
    pdict = _payload_to_dict(fold_nd.payload)
    gdict = _payload_to_dict(gauge_payload)
    monoid_kind = str(
        pdict.get("monoid_kind", pdict.get("monoid", pdict.get("kind", "c0_add")))
    ).strip().lower()
    typed_fold = parse_enode_payload("fold_monoid", fold_nd.payload)
    typed_gauge = parse_enode_payload("diag_gauge", gauge_payload)
    if not isinstance(typed_fold, FoldMonoidPayload):
        return False, monoid_kind
    positive = (
        bool(typed_gauge.positive)
        if isinstance(typed_gauge, DiagonalGaugePayload) and ("positive" in gdict or isinstance(gauge_payload, DiagonalGaugePayload))
        else bool(gdict.get("positive", pdict.get("positive", True)))
    )
    diag_frame = AlgebraicFrame(
        basis=IDENTITY_BASIS_TYPE,
        gauge=DiagGauge(
            scale_id=typed_gauge.scale_id if isinstance(typed_gauge, DiagonalGaugePayload) else "default",
            positive=positive,
        ),
    )
    try:
        check_monoid_fold(
            diag_frame,
            typed_fold.monoid_kind,
            gain_mode=typed_fold.scan_gain_mode,
        )
    except BasisGaugeTypeError:
        return False, monoid_kind
    diag_probe = DiagonalGauge(ATOM_WIRE_BF16, alpha=0.5, folded_into_norm=True)
    ok = is_homomorphic_for_monoid(diag_probe, monoid_kind, block_scalar_gain=False)
    return ok, monoid_kind


@dataclass(frozen=True)
class ENode:
    op: str
    children: tuple[int, ...] = ()
    payload: tuple[tuple[str, object], ...] | ENodePayload = ()

    def typed_payload(self) -> ENodePayload:
        """Return the closed ``ENodePayload`` ADT view of ``self.payload``."""
        return parse_enode_payload(self.op, self.payload)


@dataclass(frozen=True)
class ExtractedExpr:
    """Recursively extracted optimal expression tree from a saturated ``EGraph``."""

    op: str
    children: tuple[ExtractedExpr, ...] = ()
    payload: tuple[tuple[str, object], ...] = ()
    eclass_id: int = -1
    node_cost: float = 0.0
    total_cost: float = 0.0

    def pretty(self) -> str:
        attrs = [f"{k}={v}" for k, v in self.payload]
        args = [c.pretty() for c in self.children] + attrs
        if not args:
            return self.op
        return f"{self.op}({', '.join(args)})"

    def contains_op(self, op_name: str) -> bool:
        if self.op == op_name:
            return True
        return any(c.contains_op(op_name) for c in self.children)


def _probe_live_mesh0_fabric_stats() -> tuple[float | None, float | None, NodeArch | None]:
    stat: Any = None
    try:
        from .bridge import probe_live_mesh0_stat
        stat = probe_live_mesh0_stat()
    except Exception:
        stat = None
    bw_gbs: float | None = None
    alpha_us: float | None = None
    narch: NodeArch | None = None
    if isinstance(stat, Mapping) and stat.get("up"):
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
            bw_gbs = min(pair_bw.values())
            alpha_us = max_lat if max_lat > 0.0 else None
        else:
            rates: list[float] = []
            for pr in (stat.get("peers") or ()):
                if not isinstance(pr, Mapping):
                    continue
                bw = pr.get("bandwidth")
                if bw is not None and float(bw) > 0.0:
                    prof = resolve_transport_profile(float(bw), str(pr.get("transport") or "ibv"))
                    rates.append(float(prof.rate_gbs))
                    max_lat = max(max_lat, float(prof.eff_hop_alpha_us))
            if rates:
                bw_gbs = min(rates)
                alpha_us = max_lat if max_lat > 0.0 else None
        local_nid = stat.get("node")
        nodes = sorted(
            (nd for nd in (stat.get("nodes") or ()) if isinstance(nd, Mapping)),
            key=lambda nd: 0 if (local_nid is not None and nd.get("node") == local_nid) else 1,
        )
        for nd in nodes:
            model_str = str(nd.get("model") or "").strip()
            if model_str:
                try:
                    narch = resolve_node_arch_from_model(model_str)
                    break
                except KeyError:
                    continue
    if narch is None:
        try:
            import subprocess
            proc = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, timeout=0.5)
            if proc.returncode == 0 and proc.stdout.strip():
                narch = resolve_node_arch_from_model(proc.stdout.strip())
        except Exception:
            pass
    return bw_gbs, alpha_us, narch


@dataclass(frozen=True)
class FabricCodecCostModel:
    """Multi-objective physical fabric + codec + Lyapunov/KL cost model for ``EGraph``.

    Prices collectives using real link bandwidth and hop latency from an
    ``InterconnectFabric`` (``tile_monoid_ir``), ``ClusterGraph``, ``TopologyGraph``,
    ``TransportProfile``, or ``DeviceMesh`` (``placement_ir``),
    scales wire traffic by ``effective_bpe(expr) / 16.0``, adds local compute/transform
    costs from node memory bandwidth, and adds analytical KL distortion penalty from
    ``evaluate_operator_moments(expr).analytical_kl(...)``. Any codec violating
    ``lyapunov_stable()`` or ``max_kl_budget`` receives ``math.inf`` cost.
    """

    fabric: Any = None
    logical_bytes: float = 1024.0 * 1024.0
    codec_exprs: Mapping[str, CodecExpr] = field(default_factory=dict)
    max_kl_budget: float | None = None
    require_lyapunov_stable: bool = True
    max_lyapunov_shift: float = 0.015
    depth_L: int = 3
    temperature: float = 0.7
    kl_penalty_weight: float = 100.0
    default_bw_gbs: float | None = None
    default_alpha_us: float | None = None
    default_dram_bw_gbs: float | None = None
    default_launch_us: float | None = None
    default_world_size: int = 2
    node_arch: NodeArch | None = None
    transport_profile: TransportProfile | None = None

    def _resolve_node_dram_and_launch(
        self,
        fab_arches: Sequence[NodeArch] = (),
        live_arch: NodeArch | None = None,
    ) -> tuple[float, float]:
        if self.node_arch is not None:
            return (max(1.0, float(self.node_arch.total_dram_bw_gbs)), float(self.node_arch.launch_alpha_us))
        if fab_arches:
            return (
                max(1.0, min(float(a.total_dram_bw_gbs) for a in fab_arches)),
                max(float(a.launch_alpha_us) for a in fab_arches),
            )
        if self.default_dram_bw_gbs is not None:
            launch = float(self.default_launch_us) if self.default_launch_us is not None else 1.0
            return (max(1.0, float(self.default_dram_bw_gbs)), launch)
        if live_arch is not None:
            return (max(1.0, float(live_arch.total_dram_bw_gbs)), float(live_arch.launch_alpha_us))
        _, _, probed_arch = _probe_live_mesh0_fabric_stats()
        if probed_arch is not None:
            return (max(1.0, float(probed_arch.total_dram_bw_gbs)), float(probed_arch.launch_alpha_us))
        raise ValueError(
            "FabricCodecCostModel requires node_arch, DeviceMesh, ClusterGraph, InterconnectFabric "
            "with node_arches, explicit default_dram_bw_gbs, or a resolvable local NodeArch"
        )

    def _resolve_fallback_bw_and_alpha(
        self,
        fab: Any = None,
    ) -> tuple[float, float]:
        bw: float | None = self.default_bw_gbs
        alpha: float | None = self.default_alpha_us
        tp = self.transport_profile if self.transport_profile is not None else (
            fab if isinstance(fab, TransportProfile) else None
        )
        if tp is not None:
            if bw is None and float(tp.rate_gbs) > 0.0:
                bw = float(tp.rate_gbs)
            if alpha is None:
                alpha = float(tp.eff_hop_alpha_us)
        if alpha is None and fab is not None and getattr(fab, "dma_caps", None) is not None:
            alpha = float(fab.dma_caps.hop_alpha_us)
        if bw is None or alpha is None:
            live_bw, live_alpha, _ = _probe_live_mesh0_fabric_stats()
            if bw is None and live_bw is not None:
                bw = live_bw
            if alpha is None and live_alpha is not None:
                alpha = live_alpha
        if alpha is None:
            alpha = float(DmaDriverCaps.from_live_mesh0().hop_alpha_us)
        if bw is None or float(bw) <= 0.0:
            raise ValueError(
                "FabricCodecCostModel requires fabric (DeviceMesh, ClusterGraph, InterconnectFabric, "
                "TopologyGraph), transport_profile, explicit default_bw_gbs, or live /mesh0"
            )
        return (max(0.05, float(bw)), max(0.0, float(alpha)))

    def _fabric_link_stats(
        self, fab: Any
    ) -> tuple[float, float, int]:
        links = getattr(fab, "links", ()) or ()
        if not links:
            bw, alpha = self._resolve_fallback_bw_and_alpha(fab)
            return (bw, alpha, self.default_world_size)
        inter = [lk for lk in links if not getattr(lk, "is_intra_node", False)]
        active = inter if inter else list(links)
        pair_bw: dict[tuple[Any, ...], float] = {}
        pair_lat: dict[tuple[Any, ...], float] = {}
        nodes: set[Any] = set()
        for lk in active:
            src_n = getattr(lk, "src_node", getattr(lk, "src", 0))
            dst_n = getattr(lk, "dst_node", getattr(lk, "dst", 0))
            nodes.add(src_n)
            nodes.add(dst_n)
            if inter:
                key: tuple[Any, ...] = (src_n, dst_n)
            else:
                key = (
                    src_n,
                    int(getattr(lk, "src_device", 0)),
                    dst_n,
                    int(getattr(lk, "dst_device", 0)),
                )
            bw_fn = getattr(lk, "effective_bw_gbs", None)
            if callable(bw_fn):
                bw = float(bw_fn())
            else:
                raw_bw = getattr(lk, "bandwidth_gbs", getattr(lk, "rate_gbs", None))
                bw = float(raw_bw) if raw_bw is not None else 0.0
            if bw <= 0.0:
                continue
            if not getattr(lk, "full_duplex", True):
                bw *= 0.5
            raw_lat = getattr(lk, "latency_us", None)
            pair_bw[key] = pair_bw.get(key, 0.0) + max(0.05, bw)
            if raw_lat is not None:
                pair_lat[key] = min(pair_lat.get(key, math.inf), max(0.0, float(raw_lat)))
        node_shares = getattr(fab, "node_shares", ()) or ()
        fab_nodes = getattr(fab, "nodes", ()) or ()
        world = (
            max(2, len(node_shares))
            if node_shares
            else (max(2, len(fab_nodes)) if fab_nodes else max(2, len(nodes)))
        )
        if pair_bw:
            bw_gbs = min(pair_bw.values())
        else:
            bw_gbs, _ = self._resolve_fallback_bw_and_alpha(fab)
        if pair_lat:
            alpha_us = max(pair_lat.values())
        else:
            _, alpha_us = self._resolve_fallback_bw_and_alpha(fab)
        return (max(0.05, bw_gbs), max(0.0, alpha_us), world)

    def fabric_params(
        self, axis: str | None = None
    ) -> tuple[float, float, int, float, float]:
        """Return ``(link_bw_gbs, alpha_us, world_size, dram_bw_gbs, launch_us)``."""
        if isinstance(self.fabric, DeviceMesh):
            narch = self.node_arch if self.node_arch is not None else self.fabric.rank_node_arch(0)
            dram_bw = max(1.0, float(narch.total_dram_bw_gbs))
            launch_us = float(narch.launch_alpha_us)
            if axis is not None and axis in self.fabric.communication_axes:
                ax = self.fabric.communication_axes[axis]
                return (
                    max(0.05, float(ax.bw_gBps)),
                    max(0.0, float(ax.latency_us)),
                    max(1, int(ax.size)),
                    dram_bw,
                    launch_us,
                )
            bw, alpha, _ = self._fabric_link_stats(self.fabric.interconnect_fabric)
            return (bw, alpha, max(1, int(self.fabric.world_size)), dram_bw, launch_us)
        if isinstance(self.fabric, ClusterGraph):
            arches = tuple(a for _, a in self.fabric.nodes)
            dram_bw, launch_us = self._resolve_node_dram_and_launch(arches)
            if self.fabric.topology.links and self.fabric.world_size > 1:
                bw = max(0.05, float(self.fabric.topology.bottleneck_rate_gbs(self.fabric.node_ids)))
                alpha = max(0.0, float(self.fabric.subgroup_diameter_us(self.fabric.node_ids)))
            else:
                bw, alpha = self._resolve_fallback_bw_and_alpha(self.fabric)
            return (bw, alpha, max(1, int(self.fabric.world_size)), dram_bw, launch_us)
        if self.fabric is not None and hasattr(self.fabric, "links"):
            bw, alpha, world = self._fabric_link_stats(self.fabric)
            fab_arches_map = getattr(self.fabric, "node_arches", None)
            fab_arches = tuple(fab_arches_map.values()) if isinstance(fab_arches_map, Mapping) else ()
            dram_bw, launch_us = self._resolve_node_dram_and_launch(fab_arches)
            return (bw, alpha, world, dram_bw, launch_us)
        bw, alpha = self._resolve_fallback_bw_and_alpha(self.fabric)
        dram_bw, launch_us = self._resolve_node_dram_and_launch()
        return (bw, alpha, self.default_world_size, dram_bw, launch_us)

    def evaluate_codec(self, expr: CodecExpr) -> tuple[float, float, bool]:
        """Return ``(effective_bpe, analytical_kl, is_feasible)`` for ``expr``."""
        mom = evaluate_operator_moments(expr)
        kl = mom.analytical_kl(depth_L=self.depth_L, temperature=self.temperature)
        stable = mom.lyapunov_stable(self.max_lyapunov_shift)
        feasible = (not self.require_lyapunov_stable or stable) and (
            self.max_kl_budget is None or kl <= float(self.max_kl_budget)
        )
        return (effective_bpe(expr), kl, feasible)

    def _codec_from_payload(self, payload: Any) -> CodecExpr | None:
        if not payload:
            return None
        pdict = _payload_to_dict(payload)
        direct = pdict.get("codec_expr")
        if direct is not None and not isinstance(direct, str):
            return direct
        for key_name in ("codec", "wire_codec"):
            name = pdict.get(key_name)
            if isinstance(name, str) and name in self.codec_exprs:
                return self.codec_exprs[name]
        return None

    def resolve_codec_expr(
        self,
        nd: ENode,
        child_nodes: Sequence[ENode] = (),
    ) -> tuple[CodecExpr | None, bool]:
        """Resolve ``(codec_expr, inherited_from_child)`` for ``nd``."""
        explicit = self._codec_from_payload(nd.payload)
        if explicit is not None:
            return (explicit, False)
        if nd.op in self.codec_exprs:
            return (self.codec_exprs[nd.op], False)
        if nd.op == "quant_nvfp4" and "nvfp4" in self.codec_exprs:
            return (self.codec_exprs["nvfp4"], False)
        if nd.op in _COLLECTIVE_OPS:
            for cnd in child_nodes:
                if cnd.op in _QUANT_CODEC_OPS:
                    ce, _ = self.resolve_codec_expr(cnd)
                    if ce is not None:
                        return (ce, True)
            for fallback_key in ("default", "wire"):
                if fallback_key in self.codec_exprs:
                    return (self.codec_exprs[fallback_key], False)
        return (None, False)

    def node_cost(
        self,
        nd: ENode,
        child_nodes: Sequence[ENode] = (),
    ) -> float:
        """Compute local physical latency + distortion cost (us) for a single ``ENode``."""
        pdict = _payload_to_dict(nd.payload)
        axis = pdict.get("axis") if isinstance(pdict.get("axis"), str) else None
        n_bytes = float(pdict.get("logical_bytes", self.logical_bytes))
        bw_gbs, alpha_us, world_size, dram_bw_gbs, launch_us = self.fabric_params(axis=axis)
        p = max(1, world_size)
        ring_factor = float(p - 1) / float(p) if p > 1 else 0.0

        op = nd.op
        codec_expr, inherited = self.resolve_codec_expr(nd, child_nodes=child_nodes)
        bpe = 16.0
        kl_pen = 0.0
        if codec_expr is not None:
            bpe, kl_val, feasible = self.evaluate_codec(codec_expr)
            if not feasible:
                return math.inf
            if not inherited:
                kl_pen = self.kl_penalty_weight * kl_val
            if self.fabric is None and isinstance(codec_expr, WireCodecExpr):
                bw_gbs = max(0.05, float(codec_expr.link_gbs))
                alpha_us = max(0.0, float(codec_expr.latency_us))
        elif op in _QUANT_CODEC_OPS:
            bpe = float(pdict.get("bpe", 4.5 if op == "quant_nvfp4" else 8.0))
        elif op in _COLLECTIVE_OPS:
            q_child = next((c for c in child_nodes if c.op in _QUANT_CODEC_OPS), None)
            if q_child is not None:
                q_pdict = _payload_to_dict(q_child.payload)
                bpe = float(q_pdict.get("bpe", 4.5 if q_child.op == "quant_nvfp4" else 8.0))
            else:
                bpe = float(pdict.get("unquant_bpe", pdict.get("bpe", 16.0)))

        top_k_mult = 1.0
        if op == "ep_dispatch":
            top_k_mult = float(max(1, int(pdict.get("top_k", 1))))
        elif op in _QUANT_CODEC_OPS:
            disp_child = next((c for c in child_nodes if c.op == "ep_dispatch"), None)
            if disp_child is not None:
                top_k_mult = float(
                    max(1, int(_payload_to_dict(disp_child.payload).get("top_k", 1)))
                )

        eff_n_bytes = n_bytes * top_k_mult
        wire_bytes = eff_n_bytes * (bpe / 16.0)
        dram_us_2x = launch_us + (2.0 * n_bytes / (dram_bw_gbs * 1e9)) * 1e6
        skip_fwht = bool(pdict.get("skip_fwht", False))
        has_explicit_fwht = any(c.op in _FWHT_OPS for c in child_nodes)

        if op in ("allreduce_sum", "allreduce"):
            steps = 2.0 * max(1, p - 1)
            comm_us = steps * alpha_us + (2.0 * ring_factor * wire_bytes / (bw_gbs * 1e9)) * 1e6
            enc_dec_us = (
                0.0 if (bpe >= 16.0 or inherited or skip_fwht or has_explicit_fwht) else dram_us_2x
            )
            return comm_us + enc_dec_us + kl_pen

        if op in ("reducescatter_sum", "reducescatter", "allgather", "alltoall", "alltoall_t", "ep_dispatch"):
            steps = float(max(1, p - 1))
            comm_us = steps * alpha_us + (ring_factor * wire_bytes / (bw_gbs * 1e9)) * 1e6
            has_explicit_quant = any(c.op in _QUANT_CODEC_OPS for c in child_nodes)
            enc_dec_us = (
                0.0
                if (
                    bpe >= 16.0
                    or inherited
                    or skip_fwht
                    or has_explicit_fwht
                    or has_explicit_quant
                )
                else dram_us_2x
            )
            return comm_us + enc_dec_us + kl_pen

        if op == "broadcast":
            steps = float(max(1, math.ceil(math.log2(max(2, p)))))
            comm_us = steps * alpha_us + (wire_bytes / (bw_gbs * 1e9)) * 1e6
            enc_dec_us = (
                0.0 if (bpe >= 16.0 or inherited or skip_fwht or has_explicit_fwht) else dram_us_2x
            )
            return comm_us + enc_dec_us + kl_pen

        if op in ("affine_scan_fwd", "affine_scan_rev"):
            steps = float(2 * max(1, math.ceil(math.log2(max(2, p)))))
            comm_us = steps * alpha_us + (ring_factor * wire_bytes / (bw_gbs * 1e9)) * 1e6
            return comm_us + kl_pen

        if op in ("online_softmax_cp", "c0_sum_dq_rs_dkv"):
            steps = float(max(1, p - 1))
            comm_us = steps * alpha_us + (ring_factor * wire_bytes / (bw_gbs * 1e9)) * 1e6
            return comm_us + kl_pen

        if op in _QUANT_CODEC_OPS:
            rw_bytes = eff_n_bytes + wire_bytes
            return launch_us + (rw_bytes / (dram_bw_gbs * 1e9)) * 1e6 + kl_pen

        if op in _FWHT_OPS:
            return dram_us_2x

        if op in ("absorb_fwht64", "absorb_diag_gauge", "absorb_diag_gauge_inv"):
            # Offline AOT weight transform: negligible runtime cost compared to online activation transform.
            return 0.05

        if op == "fold_monoid":
            return launch_us + (3.0 * n_bytes / (dram_bw_gbs * 1e9)) * 1e6 + kl_pen

        if op == "fused_gather_res_norm":
            local_us = launch_us + (2.5 * n_bytes / (dram_bw_gbs * 1e9)) * 1e6
            if pdict.get("collective") == "allgather":
                steps = float(max(1, p - 1))
                comm_us = steps * alpha_us + (ring_factor * wire_bytes / (bw_gbs * 1e9)) * 1e6
                return comm_us + local_us + kl_pen
            return local_us + kl_pen

        if op == "seq_barrier":
            return max(2.0 * alpha_us, 4.0 * alpha_us)

        if op == "par":
            return 0.1

        if op == "adjoint":
            # Leaf cotangent adjoint(x) has negligible handle cost; unlowered symbolic
            # adjoint(op(...)) carries a high penalty so extraction lowers adjoints to leaves.
            if child_nodes and all(
                not c.children
                and c.op not in _COLLECTIVE_OPS
                and c.op not in _FWHT_OPS
                and c.op not in _QUANT_CODEC_OPS
                and c.op
                not in (
                    "compose",
                    "adjoint",
                    "fold_monoid",
                    "linear",
                    "matmul",
                    "rope",
                    "rope_inv",
                    "diag_gauge",
                    "diag_gauge_inv",
                )
                for c in child_nodes
            ):
                return 0.1
            return 500.0 + alpha_us

        if op == "compose":
            return 0.05

        if op == "softcap":
            # Post-AllGather softcap runs on replicated full tensor (p x shard); pre-AllGather runs shard-local.
            if any(c.op == "allgather" for c in child_nodes) and p > 1:
                return launch_us + (2.0 * n_bytes * float(p) / (dram_bw_gbs * 1e9)) * 1e6
            return dram_us_2x

        if op in (
            "add",
            "rms_norm",
            "rmsnorm",
            "l2_norm",
            "l2norm",
            "grad_norm_sq",
            "norm_sq",
            "dot",
            "dot_qk",
            "dot_rel_rope",
            "softmax_qk",
            "linear",
            "linear_layout",
            "matmul",
            "rope",
            "rope_inv",
            "diag_gauge",
            "diag_gauge_inv",
            "gather",
            "transpose",
            "t",
        ):
            return dram_us_2x

        if not nd.children:
            return 0.0
        return launch_us


class EGraph:
    """Compact hash-consed e-graph with congruence closure and multi-objective extraction."""

    def __init__(self) -> None:
        self._parent: list[int] = []
        self._classes: dict[int, list[ENode]] = {}
        self._hashcons: dict[ENode, int] = {}
        self._witnesses: list[EquivalenceWitness] = []
        self._witness_eclasses: list[tuple[int, EquivalenceWitness]] = []

    def find(self, eid: int) -> int:
        while self._parent[eid] != eid:
            self._parent[eid] = self._parent[self._parent[eid]]
            eid = self._parent[eid]
        return eid

    def _canonicalize(self, node: ENode) -> ENode:
        return ENode(node.op, tuple(self.find(c) for c in node.children), node.payload)

    def add(self, node: ENode) -> int:
        cn = self._canonicalize(node)
        if cn in self._hashcons:
            return self.find(self._hashcons[cn])
        eid = len(self._parent)
        self._parent.append(eid)
        self._classes[eid] = [cn]
        self._hashcons[cn] = eid
        return eid

    def union(self, a: int, b: int, *, rule: str = "") -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if ra > rb:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._classes[ra].extend(self._classes.pop(rb))
        if rule:
            w = EquivalenceWitness(
                kind="weak_bisim", rule=rule, achieved_snr_db=100.0, eps_kl=0.0
            )
            self._witnesses.append(w)
            self._witness_eclasses.append((ra, w))
        return ra

    def rebuild(self) -> None:
        """Restore hashcons and congruence invariants until fixpoint."""
        changed = True
        while changed:
            changed = False
            new_hc: dict[ENode, int] = {}
            merges: list[tuple[int, int]] = []
            for cid in list(self._classes.keys()):
                if self.find(cid) != cid:
                    continue
                dedup: list[ENode] = []
                seen: set[ENode] = set()
                for nd in self._classes[cid]:
                    cn = self._canonicalize(nd)
                    if cn in seen:
                        continue
                    seen.add(cn)
                    dedup.append(cn)
                    if cn in new_hc and self.find(new_hc[cn]) != cid:
                        merges.append((new_hc[cn], cid))
                    else:
                        new_hc[cn] = cid
                self._classes[cid] = dedup
            self._hashcons = new_hc
            for a, b in merges:
                if self.find(a) != self.find(b):
                    self.union(a, b)
                    changed = True

    def _class_contains_op(self, eid: int, op: str) -> bool:
        return any(n.op == op for n in self._classes.get(self.find(eid), ()))

    def _class_contains_adjoint_of(self, eid: int, op: str) -> bool:
        for n in self._classes.get(self.find(eid), ()):
            if n.op == "adjoint" and len(n.children) == 1:
                if self._class_contains_op(n.children[0], op):
                    return True
        return False

    def _class_contains_adjointable_unary(self, eid: int) -> bool:
        for n in self._classes.get(self.find(eid), ()):
            if len(n.children) == 1 and adjoint_op(n.op) is not None:
                return True
        return False

    def _collect_adjoint_spines(
        self,
        eid: int,
        *,
        max_depth: int = 6,
        visited: frozenset[int] = frozenset(),
    ) -> list[tuple[list[tuple[str, tuple[tuple[str, object], ...] | ENodePayload]], int]]:
        """Collect maximal unary adjointable operator spines ``[(op, payload), ...]`` down to base e-class."""
        cid = self.find(eid)
        if cid in visited or max_depth <= 0:
            return []
        nxt_visited = visited | {cid}
        results: list[tuple[list[tuple[str, tuple[tuple[str, object], ...] | ENodePayload]], int]] = []
        for nd in self._classes.get(cid, ()):
            if len(nd.children) == 1 and adjoint_op(nd.op) is not None:
                sub = self._collect_adjoint_spines(
                    nd.children[0], max_depth=max_depth - 1, visited=nxt_visited
                )
                if sub:
                    for spine, base_eid in sub:
                        results.append(([(nd.op, nd.payload), *spine], base_eid))
                else:
                    results.append(([(nd.op, nd.payload)], nd.children[0]))
        return results

    def saturate_weak_bisim(
        self,
        *,
        max_iters: int = 8,
        rule_groups: set[str] | frozenset[str] | Sequence[str] | None = None,
        max_nodes: int = 10000,
    ) -> int:
        """Saturate algebraic, collective/monoid, orthogonal/Hadamard, and adjoint rules."""
        groups = (
            DEFAULT_EGRAPH_RULE_GROUPS
            if rule_groups is None
            else frozenset(str(g) for g in rule_groups)
        )
        en_weak = "weak_bisim" in groups
        en_coll = "collective_monoid" in groups
        en_ortho = "ortho_hadamard" in groups
        en_adj = "adjoint" in groups
        en_rope = "rope_so2" in groups
        en_diag = "diag_gauge" in groups
        en_qgl = "quant_gather_layout" in groups

        iters = 0
        for iters in range(1, max_iters + 1):
            pending: list[tuple[int, ENode, str]] = []
            for cid in list(self._classes.keys()):
                if self.find(cid) != cid:
                    continue
                for nd in list(self._classes[cid]):
                    # ---- Group 0: Core weak_bisim rules ----
                    if en_weak:
                        # 1. Orthogonal cancellation: inv_fwht(fwht(x)) == x
                        if nd.op == "inv_fwht" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "fwht" and len(cnd.children) == 1:
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_fwht")
                                    )
                        if nd.op == "fwht" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "inv_fwht" and len(cnd.children) == 1:
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_fwht")
                                    )
                        # 2. Linear AllReduce distributivity (ALG_C0_COMM): Add(AR(a), AR(b)) == AR(Add(a, b))
                        if nd.op == "add" and len(nd.children) == 2:
                            la = [
                                n
                                for n in self._classes.get(self.find(nd.children[0]), ())
                                if n.op == "allreduce" and len(n.children) == 1
                            ]
                            lb = [
                                n
                                for n in self._classes.get(self.find(nd.children[1]), ())
                                if n.op == "allreduce" and len(n.children) == 1
                            ]
                            for na in la:
                                for nb in lb:
                                    if na.payload == nb.payload:
                                        s_id = self.add(ENode("add", (na.children[0], nb.children[0])))
                                        pending.append(
                                            (cid, ENode("allreduce", (s_id,), na.payload), "egraph:coalesce_ar")
                                        )
                        # 3. Elementwise-Gather commutation: SoftCap(Gather(x)) == Gather(SoftCap(x))
                        if nd.op == "softcap" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "allgather" and len(cnd.children) == 1:
                                    sc_id = self.add(ENode("softcap", (cnd.children[0],), nd.payload))
                                    pending.append(
                                        (cid, ENode("allgather", (sc_id,), cnd.payload), "egraph:commute_softcap")
                                    )
                        # 4. Row-local Quant-Dispatch commutation: Quant(Dispatch(x)) == Dispatch(Quant(x))
                        if nd.op == "quant_nvfp4" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "ep_dispatch" and len(cnd.children) == 1:
                                    q_id = self.add(ENode("quant_nvfp4", (cnd.children[0],), nd.payload))
                                    pending.append(
                                        (cid, ENode("ep_dispatch", (q_id,), cnd.payload), "egraph:commute_quant")
                                    )
                        # 5. Weak-bisim tau-barrier elimination: SeqBarrier(a, b, disjoint=True) == Par(a, b)
                        if nd.op == "seq_barrier" and len(nd.children) == 2:
                            pdict = _payload_to_dict(nd.payload)
                            if pdict.get("disjoint_extents") is True:
                                pending.append(
                                    (cid, ENode("par", nd.children), "egraph:elim_spurious_barrier")
                                )

                    # ---- Group 1: Collective & Monoid Algebra ----
                    if en_coll:
                        # Linearity of C0 reductions:
                        #   allreduce_sum(add(x, y)) <-> add(allreduce_sum(x), allreduce_sum(y))
                        if nd.op == "allreduce_sum" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "add" and len(cnd.children) == 2:
                                    ar_a = self.add(ENode("allreduce_sum", (cnd.children[0],), nd.payload))
                                    ar_b = self.add(ENode("allreduce_sum", (cnd.children[1],), nd.payload))
                                    pending.append(
                                        (cid, ENode("add", (ar_a, ar_b), cnd.payload), "egraph:distribute_ar_sum")
                                    )
                        if nd.op == "add" and len(nd.children) == 2:
                            la_s = [
                                n
                                for n in self._classes.get(self.find(nd.children[0]), ())
                                if n.op == "allreduce_sum" and len(n.children) == 1
                            ]
                            lb_s = [
                                n
                                for n in self._classes.get(self.find(nd.children[1]), ())
                                if n.op == "allreduce_sum" and len(n.children) == 1
                            ]
                            for na in la_s:
                                for nb in lb_s:
                                    if na.payload == nb.payload:
                                        s_id = self.add(
                                            ENode("add", (na.children[0], nb.children[0]), nd.payload)
                                        )
                                        pending.append(
                                            (
                                                cid,
                                                ENode("allreduce_sum", (s_id,), na.payload),
                                                "egraph:coalesce_ar_sum",
                                            )
                                        )

                        # Factorization: allreduce_sum(x) <-> allgather(reducescatter_sum(x))
                        if nd.op == "allreduce_sum" and len(nd.children) == 1:
                            rs_id = self.add(ENode("reducescatter_sum", nd.children, nd.payload))
                            pending.append(
                                (cid, ENode("allgather", (rs_id,), nd.payload), "egraph:factor_ar_to_ag_rs")
                            )
                        if nd.op == "allgather" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op == "reducescatter_sum"
                                    and len(cnd.children) == 1
                                    and _same_collective_group(nd.payload, cnd.payload)
                                    and nd.payload == cnd.payload
                                ):
                                    pending.append(
                                        (
                                            cid,
                                            ENode("allreduce_sum", cnd.children, nd.payload),
                                            "egraph:fuse_ag_rs_to_ar",
                                        )
                                    )

                        # Cancellation: reducescatter_sum(allgather(x)) -> x (same axis/group)
                        if nd.op == "reducescatter_sum" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op == "allgather"
                                    and len(cnd.children) == 1
                                    and _same_collective_group(nd.payload, cnd.payload)
                                ):
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_rs_ag")
                                    )

                        # Elementwise commutation:
                        #   allgather(softcap(x)) <-> softcap(allgather(x))
                        #   allgather(quant(x))   <-> quant(allgather(x))
                        if nd.op == "allgather" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "softcap" and len(cnd.children) == 1:
                                    ag_id = self.add(ENode("allgather", (cnd.children[0],), nd.payload))
                                    pending.append(
                                        (cid, ENode("softcap", (ag_id,), cnd.payload), "egraph:commute_ag_softcap")
                                    )
                                if cnd.op in ("quant", "quant_nvfp4") and len(cnd.children) == 1:
                                    ag_id = self.add(ENode("allgather", (cnd.children[0],), nd.payload))
                                    pending.append(
                                        (cid, ENode(cnd.op, (ag_id,), cnd.payload), "egraph:commute_ag_quant")
                                    )
                        if nd.op in ("quant", "quant_nvfp4") and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "allgather" and len(cnd.children) == 1:
                                    q_id = self.add(ENode(nd.op, (cnd.children[0],), nd.payload))
                                    pending.append(
                                        (cid, ENode("allgather", (q_id,), cnd.payload), "egraph:commute_quant_ag")
                                    )

                    # ---- Group 2: Orthogonal Basis & Hadamard Homomorphism ----
                    if en_ortho:
                        # Involution: fwht64(fwht64(x)) -> x, ifwht64(fwht64(x)) -> x, etc.
                        if nd.op in ("fwht64", "ifwht64") and len(nd.children) == 1:
                            nd_axis = _payload_to_dict(nd.payload).get("axis")
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op in ("fwht64", "ifwht64")
                                    and len(cnd.children) == 1
                                    and (
                                        nd.payload == cnd.payload
                                        or not nd.payload
                                        or not cnd.payload
                                        or nd_axis == _payload_to_dict(cnd.payload).get("axis")
                                    )
                                ):
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:fwht64_involution")
                                    )
                        # Weight absorption involution: absorb_fwht64(absorb_fwht64(W)) -> W
                        if nd.op == "absorb_fwht64" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "absorb_fwht64" and len(cnd.children) == 1 and nd.payload == cnd.payload:
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:absorb_fwht64_involution")
                                    )

                        # Inner-product / norm invariance (guarded by is_ortho_invariant_op)
                        if is_ortho_invariant_op(nd.op):
                            if len(nd.children) == 1:
                                for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                    if cnd.op in _FWHT_OPS and len(cnd.children) == 1:
                                        pending.append(
                                            (
                                                cid,
                                                ENode(nd.op, (cnd.children[0],), nd.payload),
                                                f"egraph:ortho_invariant:{nd.op}",
                                            )
                                        )
                            elif len(nd.children) == 2:
                                ca_list = [
                                    n
                                    for n in self._classes.get(self.find(nd.children[0]), ())
                                    if n.op in _FWHT_OPS and len(n.children) == 1
                                ]
                                cb_list = [
                                    n
                                    for n in self._classes.get(self.find(nd.children[1]), ())
                                    if n.op in _FWHT_OPS and len(n.children) == 1
                                ]
                                for ca in ca_list:
                                    for cb in cb_list:
                                        if ca.op == cb.op and ca.payload == cb.payload:
                                            pending.append(
                                                (
                                                    cid,
                                                    ENode(nd.op, (ca.children[0], cb.children[0]), nd.payload),
                                                    f"egraph:ortho_invariant:{nd.op}",
                                                )
                                            )

                        # Weight absorption: linear(W, x) <-> linear(absorb_fwht64(W), fwht64(x))
                        if can_absorb_ortho_into_weight(nd.op) and len(nd.children) == 2:
                            w_cid, x_cid = self.find(nd.children[0]), self.find(nd.children[1])
                            w_abs_nodes = [
                                n
                                for n in self._classes.get(w_cid, ())
                                if n.op == "absorb_fwht64" and len(n.children) == 1
                            ]
                            x_rot_nodes = [
                                n
                                for n in self._classes.get(x_cid, ())
                                if n.op in ("fwht64", "ifwht64") and len(n.children) == 1
                            ]
                            # Backward: linear(absorb_fwht64(W), fwht64(x)) -> linear(W, x)
                            for wn in w_abs_nodes:
                                for xn in x_rot_nodes:
                                    if wn.payload == xn.payload:
                                        pending.append(
                                            (
                                                cid,
                                                ENode(nd.op, (wn.children[0], xn.children[0]), nd.payload),
                                                f"egraph:unabsorb_fwht64:{nd.op}",
                                            )
                                        )
                            # Forward: linear(W, x) -> linear(absorb_fwht64(W), fwht64(x))
                            # Guard against re-introducing on an already absorbed+rotated pair.
                            if not (w_abs_nodes and x_rot_nodes):
                                w_abs = self.add(ENode("absorb_fwht64", (w_cid,)))
                                x_rot = self.add(ENode("fwht64", (x_cid,)))
                                pending.append(
                                    (
                                        cid,
                                        ENode(nd.op, (w_abs, x_rot), nd.payload),
                                        f"egraph:absorb_fwht64:{nd.op}",
                                    )
                                )

                        # Output-side weight absorption:
                        #   fwht64(linear(W, x)) -> linear(absorb_fwht64(W, side="out"), x)
                        if nd.op in ("fwht64", "ifwht64") and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if can_absorb_ortho_into_weight(cnd.op) and len(cnd.children) == 2:
                                    w_cid = self.find(cnd.children[0])
                                    already_out_abs = any(
                                        wn.op == "absorb_fwht64"
                                        and _payload_to_dict(wn.payload).get("side") == "out"
                                        for wn in self._classes.get(w_cid, ())
                                    )
                                    if not already_out_abs:
                                        w_out_abs = self.add(
                                            ENode(
                                                "absorb_fwht64",
                                                (w_cid,),
                                                (("side", "out"),),
                                            )
                                        )
                                        pending.append(
                                            (
                                                cid,
                                                ENode(cnd.op, (w_out_abs, cnd.children[1]), cnd.payload),
                                                f"egraph:absorb_fwht64_out:{cnd.op}",
                                            )
                                        )

                        # Homomorphic fold lift (unary fold over decoded Hadamard wire):
                        #   fold_monoid(ifwht64(u)) -> ifwht64(fold_monoid[skip_fwht=True](u))
                        # Guarded strictly by codec_algebra.is_homomorphic_for_monoid!
                        if nd.op == "fold_monoid" and len(nd.children) == 1:
                            pdict = _payload_to_dict(nd.payload)
                            if not pdict.get("skip_fwht", False):
                                ok, mk = _fold_monoid_is_fwht_homomorphic(nd)
                                if ok:
                                    for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                        if cnd.op in ("ifwht64", "fwht64", "inv_fwht") and len(cnd.children) == 1:
                                            lifted_payload = tuple(
                                                sorted({**pdict, "skip_fwht": True}.items())
                                            )
                                            inner_fold = self.add(
                                                ENode("fold_monoid", (cnd.children[0],), lifted_payload)
                                            )
                                            pending.append(
                                                (
                                                    cid,
                                                    ENode(cnd.op, (inner_fold,), cnd.payload),
                                                    f"egraph:homomorphic_skip_fwht:{mk}",
                                                )
                                            )

                        # Mark collective as skip_fwht=True once its input linear absorbed FWHT64:
                        if nd.op in _COLLECTIVE_OPS and len(nd.children) == 1:
                            pdict = _payload_to_dict(nd.payload)
                            if not pdict.get("skip_fwht", False):
                                has_abs_producer = any(
                                    can_absorb_ortho_into_weight(cnd.op)
                                    and len(cnd.children) == 2
                                    and any(
                                        wn.op == "absorb_fwht64"
                                        for wn in self._classes.get(self.find(cnd.children[0]), ())
                                    )
                                    for cnd in self._classes.get(self.find(nd.children[0]), ())
                                )
                                if has_abs_producer:
                                    skip_payload = tuple(
                                        sorted({**pdict, "skip_fwht": True}.items())
                                    )
                                    pending.append(
                                        (
                                            cid,
                                            ENode(nd.op, nd.children, skip_payload),
                                            f"egraph:skip_encode_fwht:{nd.op}",
                                        )
                                    )

                        # Homomorphic transfer cancellation:
                        #   ifwht64(fold_monoid(fwht64(x), fwht64(y))) -> fold_monoid(x, y)
                        # Guarded strictly by codec_algebra.is_homomorphic_for_monoid!
                        if nd.op in ("ifwht64", "fwht64", "inv_fwht") and len(nd.children) == 1:
                            for fnd in self._classes.get(self.find(nd.children[0]), ()):
                                if fnd.op == "fold_monoid" and len(fnd.children) >= 1:
                                    ok, mk = _fold_monoid_is_fwht_homomorphic(fnd)
                                    if not ok:
                                        continue
                                    unwrapped = []
                                    all_wrapped = True
                                    for fc in fnd.children:
                                        found_inner = None
                                        for cnd in self._classes.get(self.find(fc), ()):
                                            if (
                                                cnd.op in ("fwht64", "ifwht64", "fwht")
                                                and len(cnd.children) == 1
                                                and (cnd.payload == nd.payload or not cnd.payload)
                                            ):
                                                found_inner = cnd.children[0]
                                                break
                                        if found_inner is None:
                                            all_wrapped = False
                                            break
                                        unwrapped.append(found_inner)
                                    if all_wrapped:
                                        pending.append(
                                            (
                                                cid,
                                                ENode("fold_monoid", tuple(unwrapped), fnd.payload),
                                                f"egraph:homomorphic_fwht_cancel:{mk}",
                                            )
                                        )

                    # ---- Group 3: Adjoint / Contravariant Functor Laws ----
                    if en_adj:
                        if nd.op == "adjoint" and len(nd.children) == 1:
                            child_nodes = list(self._classes.get(self.find(nd.children[0]), ()))
                            has_inner_adjoint = False
                            for cnd in child_nodes:
                                if cnd.op == "adjoint" and len(cnd.children) == 1:
                                    has_inner_adjoint = True
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:adjoint_involution")
                                    )
                            # Only push adjoint inward when inner class is not already an adjoint
                            # (prevents non-injective broadcast->allreduce_sum from polluting double-adjoint).
                            if not has_inner_adjoint:
                                for cnd in child_nodes:
                                    if cnd.op == "compose" and len(cnd.children) >= 2:
                                        rev_adj = tuple(
                                            self.add(ENode("adjoint", (c,)))
                                            for c in reversed(cnd.children)
                                        )
                                        pending.append(
                                            (
                                                cid,
                                                ENode("compose", rev_adj, cnd.payload),
                                                "egraph:adjoint_contravariant",
                                            )
                                        )
                                    dual = adjoint_op(cnd.op)
                                    if dual is not None and len(cnd.children) == 0:
                                        pending.append(
                                            (
                                                cid,
                                                ENode(dual, (), cnd.payload),
                                                f"egraph:adjoint_{cnd.op}_to_{dual}",
                                            )
                                        )
                                # Contravariant unary chain lowering:
                                #   adjoint(f_1(f_2(...(f_k(x))...))) -> f_k^T(...(f_2^T(f_1^T(adjoint(x))))...)
                                for spine, base_eid in self._collect_adjoint_spines(nd.children[0]):
                                    if not spine:
                                        continue
                                    cur_eid = self.add(ENode("adjoint", (base_eid,)))
                                    # Innermost dual applied first is f_1^T, outermost is f_k^T (contravariant!)
                                    for op_i, pay_i in spine[:-1]:
                                        d_i = adjoint_op(op_i)
                                        assert d_i is not None
                                        cur_eid = self.add(ENode(d_i, (cur_eid,), pay_i))
                                    outer_op, outer_pay = spine[-1]
                                    outer_dual = adjoint_op(outer_op)
                                    assert outer_dual is not None
                                    rule_tag = (
                                        f"egraph:adjoint_{outer_op}_to_{outer_dual}"
                                        if len(spine) == 1
                                        else "egraph:adjoint_contravariant_chain"
                                    )
                                    pending.append(
                                        (cid, ENode(outer_dual, (cur_eid,), outer_pay), rule_tag)
                                    )

                        # Bidirectional reverse collective dualities on base inputs:
                        #   dual(adjoint(x)) -> adjoint(orig(x)) when x is not itself a unary adjointable op
                        if nd.op in _REV_ADJOINT_1ARY_MAP and len(nd.children) == 1:
                            if not (
                                nd.op == "allreduce_sum"
                                and self._class_contains_adjoint_of(cid, "broadcast")
                            ):
                                orig_op = _REV_ADJOINT_1ARY_MAP[nd.op]
                                for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                    if (
                                        cnd.op == "adjoint"
                                        and len(cnd.children) == 1
                                        and not self._class_contains_adjointable_unary(cnd.children[0])
                                    ):
                                        fwd = self.add(ENode(orig_op, (cnd.children[0],), nd.payload))
                                        pending.append(
                                            (
                                                cid,
                                                ENode("adjoint", (fwd,)),
                                                f"egraph:adjoint_pull_{nd.op}_to_{orig_op}",
                                            )
                                        )

                    # ---- Group 4: RoPE SO(2)^{D/2} Morphism Laws ----
                    if en_rope:
                        # 1. Exact inverse cancellation:
                        #    rope_inv(rope(x)) -> x, rope(rope_inv(x)) -> x
                        if nd.op == "rope_inv" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op == "rope"
                                    and len(cnd.children) == 1
                                    and (
                                        nd.payload == cnd.payload
                                        or not nd.payload
                                        or not cnd.payload
                                    )
                                ):
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_rope")
                                    )
                        if nd.op == "rope" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op == "rope_inv"
                                    and len(cnd.children) == 1
                                    and (
                                        nd.payload == cnd.payload
                                        or not nd.payload
                                        or not cnd.payload
                                    )
                                ):
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_rope_inv")
                                    )

                        # 2. SO(2)^{D/2} norm invariance:
                        #    rms_norm(rope(x)) -> rms_norm(x), l2_norm(rope(x)) -> l2_norm(x)
                        if (
                            nd.op in ("rms_norm", "rmsnorm", "l2_norm", "l2norm", "grad_norm_sq", "norm_sq")
                            and len(nd.children) == 1
                        ):
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op in ("rope", "rope_inv") and len(cnd.children) == 1:
                                    pending.append(
                                        (
                                            cid,
                                            ENode(nd.op, (cnd.children[0],), nd.payload),
                                            f"egraph:rope_invariant:{nd.op}",
                                        )
                                    )

                        # 3. Relative-position inner-product homomorphism:
                        #    dot(rope(q), rope(k)) -> dot_rel_rope(q, k)
                        if nd.op in ("dot", "dot_qk", "qk_dot") and len(nd.children) == 2:
                            rq_list = [
                                n
                                for n in self._classes.get(self.find(nd.children[0]), ())
                                if n.op == "rope" and len(n.children) == 1
                            ]
                            rk_list = [
                                n
                                for n in self._classes.get(self.find(nd.children[1]), ())
                                if n.op == "rope" and len(n.children) == 1
                            ]
                            for cq in rq_list:
                                for ck in rk_list:
                                    pending.append(
                                        (
                                            cid,
                                            ENode(
                                                "dot_rel_rope",
                                                (cq.children[0], ck.children[0]),
                                                nd.payload,
                                            ),
                                            "egraph:rope_rel_dot",
                                        )
                                    )

                        # 4. Exact SO(2) adjoint:
                        #    adjoint(rope(x)) -> rope_inv(adjoint(x))
                        #    adjoint(rope_inv(x)) -> rope(adjoint(x))
                        if nd.op == "adjoint" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "rope" and len(cnd.children) == 1:
                                    ax = self.add(ENode("adjoint", (cnd.children[0],)))
                                    pending.append(
                                        (
                                            cid,
                                            ENode("rope_inv", (ax,), cnd.payload),
                                            "egraph:adjoint_rope_to_rope_inv",
                                        )
                                    )
                                elif cnd.op == "rope_inv" and len(cnd.children) == 1:
                                    ax = self.add(ENode("adjoint", (cnd.children[0],)))
                                    pending.append(
                                        (
                                            cid,
                                            ENode("rope", (ax,), cnd.payload),
                                            "egraph:adjoint_rope_inv_to_rope",
                                        )
                                    )

                    # ---- Group 5: DiagonalGauge (SmoothQuant / Po2-FP8) Morphism Laws ----
                    if en_diag:
                        # 1. Inverse cancellation:
                        #    diag_gauge_inv(diag_gauge(x)) -> x, diag_gauge(diag_gauge_inv(x)) -> x
                        if nd.op == "diag_gauge_inv" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op == "diag_gauge"
                                    and len(cnd.children) == 1
                                    and (
                                        nd.payload == cnd.payload
                                        or not nd.payload
                                        or not cnd.payload
                                    )
                                ):
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_diag_gauge")
                                    )
                        if nd.op == "diag_gauge" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op == "diag_gauge_inv"
                                    and len(cnd.children) == 1
                                    and (
                                        nd.payload == cnd.payload
                                        or not nd.payload
                                        or not cnd.payload
                                    )
                                ):
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_diag_gauge")
                                    )
                        if nd.op == "absorb_diag_gauge" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op == "absorb_diag_gauge_inv"
                                    and len(cnd.children) == 1
                                    and nd.payload == cnd.payload
                                ):
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_absorb_diag_gauge")
                                    )
                        if nd.op == "absorb_diag_gauge_inv" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if (
                                    cnd.op == "absorb_diag_gauge"
                                    and len(cnd.children) == 1
                                    and nd.payload == cnd.payload
                                ):
                                    pending.append(
                                        (cid, ENode("id", (cnd.children[0],)), "egraph:cancel_absorb_diag_gauge")
                                    )

                        # 2. Offline weight absorption:
                        #    linear(W, diag_gauge_inv(x)) <-> linear(absorb_diag_gauge(W), x)
                        if can_absorb_ortho_into_weight(nd.op) and len(nd.children) == 2:
                            w_cid, x_cid = self.find(nd.children[0]), self.find(nd.children[1])
                            w_nodes = list(self._classes.get(w_cid, ()))
                            x_nodes = list(self._classes.get(x_cid, ()))
                            w_has_abs = any(
                                wn.op in ("absorb_diag_gauge", "absorb_diag_gauge_inv")
                                for wn in w_nodes
                            )
                            x_has_dg = any(
                                xn.op in ("diag_gauge", "diag_gauge_inv") for xn in x_nodes
                            )
                            # Forward: linear(W, diag_gauge_inv(x0)) -> linear(absorb_diag_gauge(W), x0)
                            if not w_has_abs:
                                for xn in x_nodes:
                                    if xn.op == "diag_gauge_inv" and len(xn.children) == 1:
                                        w_abs = self.add(
                                            ENode("absorb_diag_gauge", (w_cid,), xn.payload)
                                        )
                                        pending.append(
                                            (
                                                cid,
                                                ENode(nd.op, (w_abs, xn.children[0]), nd.payload),
                                                f"egraph:absorb_diag_gauge:{nd.op}",
                                            )
                                        )
                                    elif xn.op == "diag_gauge" and len(xn.children) == 1:
                                        w_abs = self.add(
                                            ENode("absorb_diag_gauge_inv", (w_cid,), xn.payload)
                                        )
                                        pending.append(
                                            (
                                                cid,
                                                ENode(nd.op, (w_abs, xn.children[0]), nd.payload),
                                                f"egraph:absorb_diag_gauge_inv:{nd.op}",
                                            )
                                        )
                            # Reverse: linear(absorb_diag_gauge(W0), x) -> linear(W0, diag_gauge_inv(x))
                            if not x_has_dg:
                                for wn in w_nodes:
                                    if wn.op == "absorb_diag_gauge" and len(wn.children) == 1:
                                        x_inv = self.add(
                                            ENode("diag_gauge_inv", (x_cid,), wn.payload)
                                        )
                                        pending.append(
                                            (
                                                cid,
                                                ENode(nd.op, (wn.children[0], x_inv), nd.payload),
                                                f"egraph:unabsorb_diag_gauge:{nd.op}",
                                            )
                                        )
                                    elif wn.op == "absorb_diag_gauge_inv" and len(wn.children) == 1:
                                        x_fwd = self.add(
                                            ENode("diag_gauge", (x_cid,), wn.payload)
                                        )
                                        pending.append(
                                            (
                                                cid,
                                                ENode(nd.op, (wn.children[0], x_fwd), nd.payload),
                                                f"egraph:unabsorb_diag_gauge_inv:{nd.op}",
                                            )
                                        )

                        # 3. Q/K inner-product gauge cancellation:
                        #    dot(diag_gauge(q), diag_gauge_inv(k)) -> dot(q, k)
                        if nd.op in ("dot", "dot_qk", "qk_dot", "softmax_qk") and len(nd.children) == 2:
                            ca_nodes = list(self._classes.get(self.find(nd.children[0]), ()))
                            cb_nodes = list(self._classes.get(self.find(nd.children[1]), ()))
                            for ca in ca_nodes:
                                if ca.op not in ("diag_gauge", "diag_gauge_inv") or len(ca.children) != 1:
                                    continue
                                want_op = "diag_gauge_inv" if ca.op == "diag_gauge" else "diag_gauge"
                                for cb in cb_nodes:
                                    if (
                                        cb.op == want_op
                                        and len(cb.children) == 1
                                        and (
                                            ca.payload == cb.payload
                                            or not ca.payload
                                            or not cb.payload
                                        )
                                    ):
                                        pending.append(
                                            (
                                                cid,
                                                ENode(
                                                    nd.op,
                                                    (ca.children[0], cb.children[0]),
                                                    nd.payload,
                                                ),
                                                f"egraph:diag_gauge_qk_cancel:{nd.op}",
                                            )
                                        )

                        # 4. Homomorphic monoid commutation:
                        #    diag_gauge_inv(fold_monoid(diag_gauge(x), diag_gauge(y))) -> fold_monoid(x, y)
                        #    for c0_add, c2_affine_scan (scalar AND diagonal gain!), positive c0_max/c0_min
                        if nd.op in ("diag_gauge_inv", "diag_gauge") and len(nd.children) == 1:
                            inner_dg = "diag_gauge" if nd.op == "diag_gauge_inv" else "diag_gauge_inv"
                            for fnd in self._classes.get(self.find(nd.children[0]), ()):
                                if fnd.op == "fold_monoid" and len(fnd.children) >= 1:
                                    ok, mk = _fold_monoid_is_diag_gauge_homomorphic(
                                        fnd, nd.payload
                                    )
                                    if not ok:
                                        continue
                                    unwrapped = []
                                    all_wrapped = True
                                    for fc in fnd.children:
                                        found_inner = None
                                        for cnd in self._classes.get(self.find(fc), ()):
                                            if (
                                                cnd.op == inner_dg
                                                and len(cnd.children) == 1
                                                and (
                                                    cnd.payload == nd.payload
                                                    or not cnd.payload
                                                    or not nd.payload
                                                )
                                            ):
                                                # Check inner gauge positivity if payload specifies it
                                                if mk in ("c0_max", "max", "c0_min", "min"):
                                                    if _payload_to_dict(cnd.payload).get("positive") is False:
                                                        continue
                                                found_inner = cnd.children[0]
                                                break
                                        if found_inner is None:
                                            all_wrapped = False
                                            break
                                        unwrapped.append(found_inner)
                                    if all_wrapped:
                                        pending.append(
                                            (
                                                cid,
                                                ENode("fold_monoid", tuple(unwrapped), fnd.payload),
                                                f"egraph:homomorphic_diag_gauge_cancel:{mk}",
                                            )
                                        )

                        # 5. Self-adjointness D^T = D:
                        #    adjoint(diag_gauge(x)) -> diag_gauge(adjoint(x))
                        if nd.op == "adjoint" and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op in ("diag_gauge", "diag_gauge_inv") and len(cnd.children) == 1:
                                    ax = self.add(ENode("adjoint", (cnd.children[0],)))
                                    pending.append(
                                        (
                                            cid,
                                            ENode(cnd.op, (ax,), cnd.payload),
                                            f"egraph:adjoint_{cnd.op}_to_{cnd.op}",
                                        )
                                    )

                    # ---- Group 6: Quant / Gather / Layout Commutation Laws ----
                    if en_qgl:
                        # 1. Quant <-> EP dispatch commutation:
                        #    quant(ep_dispatch(x)) <-> ep_dispatch(quant(x))
                        if nd.op in ("quant", "quant_nvfp4") and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op == "ep_dispatch" and len(cnd.children) == 1:
                                    q_id = self.add(ENode(nd.op, (cnd.children[0],), nd.payload))
                                    pending.append(
                                        (
                                            cid,
                                            ENode("ep_dispatch", (q_id,), cnd.payload),
                                            "egraph:commute_quant_ep_dispatch",
                                        )
                                    )
                                elif cnd.op in ("gather", "allgather") and len(cnd.children) == 1:
                                    q_id = self.add(ENode(nd.op, (cnd.children[0],), nd.payload))
                                    pending.append(
                                        (
                                            cid,
                                            ENode(cnd.op, (q_id,), cnd.payload),
                                            "egraph:commute_quant_gather",
                                        )
                                    )
                        if nd.op in ("ep_dispatch", "gather", "allgather") and len(nd.children) == 1:
                            for cnd in self._classes.get(self.find(nd.children[0]), ()):
                                if cnd.op in ("quant", "quant_nvfp4") and len(cnd.children) == 1:
                                    d_id = self.add(ENode(nd.op, (cnd.children[0],), nd.payload))
                                    rule_tag = (
                                        "egraph:uncommute_quant_ep_dispatch"
                                        if nd.op == "ep_dispatch"
                                        else "egraph:uncommute_quant_gather"
                                    )
                                    pending.append(
                                        (
                                            cid,
                                            ENode(cnd.op, (d_id,), cnd.payload),
                                            rule_tag,
                                        )
                                    )

                        # 2. Gather + Residual Add + RMSNorm fusion:
                        #    rms_norm(add(gather(x), r)) <-> fused_gather_res_norm(x, r)
                        if nd.op in ("rms_norm", "rmsnorm") and len(nd.children) == 1:
                            for add_nd in self._classes.get(self.find(nd.children[0]), ()):
                                if add_nd.op == "add" and len(add_nd.children) == 2:
                                    for g_pos, r_pos in ((0, 1), (1, 0)):
                                        for g_nd in self._classes.get(
                                            self.find(add_nd.children[g_pos]), ()
                                        ):
                                            if (
                                                g_nd.op in ("gather", "allgather")
                                                and len(g_nd.children) == 1
                                            ):
                                                fused_p = dict(_payload_to_dict(nd.payload))
                                                fused_p.update(_payload_to_dict(g_nd.payload))
                                                if g_nd.op == "allgather":
                                                    fused_p["collective"] = "allgather"
                                                pending.append(
                                                    (
                                                        cid,
                                                        ENode(
                                                            "fused_gather_res_norm",
                                                            (g_nd.children[0], add_nd.children[r_pos]),
                                                            tuple(sorted(fused_p.items())),
                                                        ),
                                                        "egraph:fuse_gather_res_norm",
                                                    )
                                                )
                        if nd.op == "fused_gather_res_norm" and len(nd.children) == 2:
                            fp = _payload_to_dict(nd.payload)
                            g_op = "allgather" if fp.get("collective") == "allgather" else "gather"
                            g_payload = tuple(
                                (k, v) for k, v in fp.items() if k != "collective"
                            )
                            g_id = self.add(ENode(g_op, (nd.children[0],), g_payload))
                            add_id = self.add(ENode("add", (g_id, nd.children[1])))
                            pending.append(
                                (
                                    cid,
                                    ENode("rms_norm", (add_id,), g_payload),
                                    "egraph:unfuse_gather_res_norm",
                                )
                            )

                        # 3. Zero-copy transpose absorption into LayoutMorphism:
                        #    linear(W, transpose(x)) <-> linear_layout(W, x)
                        if nd.op in ("linear", "matmul", "gemm") and len(nd.children) == 2:
                            for t_nd in self._classes.get(self.find(nd.children[1]), ()):
                                if t_nd.op in ("transpose", "t") and len(t_nd.children) == 1:
                                    lp = dict(_payload_to_dict(nd.payload))
                                    lp.update(_payload_to_dict(t_nd.payload))
                                    lp["layout_transposed"] = True
                                    pending.append(
                                        (
                                            cid,
                                            ENode(
                                                "linear_layout",
                                                (nd.children[0], t_nd.children[0]),
                                                tuple(sorted(lp.items())),
                                            ),
                                            "egraph:absorb_transpose_layout",
                                        )
                                    )
                        if nd.op == "linear_layout" and len(nd.children) == 2:
                            base_p = tuple(
                                (k, v)
                                for k, v in _payload_to_dict(nd.payload).items()
                                if k != "layout_transposed"
                            )
                            tx_id = self.add(ENode("transpose", (nd.children[1],)))
                            pending.append(
                                (
                                    cid,
                                    ENode("linear", (nd.children[0], tx_id), base_p),
                                    "egraph:unabsorb_transpose_layout",
                                )
                            )

            before = len(self._hashcons) + len(self._witnesses)
            for cid, rhs, rule in pending:
                if len(self._hashcons) >= max_nodes:
                    break
                if rhs.op == "id" and len(rhs.children) == 1:
                    self.union(cid, rhs.children[0], rule=rule)
                else:
                    rid = self.add(rhs)
                    self.union(cid, rid, rule=rule)
            self.rebuild()
            if len(self._hashcons) + len(self._witnesses) == before:
                break
        return iters

    def extract(
        self,
        root_eid: int,
        cost_fn: Callable[[ENode], float] | None = None,
    ) -> tuple[float, ENode]:
        """Bottom-up Bellman-Ford cost extraction over the saturated e-graph."""
        if cost_fn is None:
            def _default_cost_fn(nd: ENode) -> float:
                base = {
                    "allreduce": 100.0,
                    "allreduce_sum": 100.0,
                    "allgather": 60.0,
                    "reducescatter_sum": 60.0,
                    "ep_dispatch": 80.0,
                    "gather": 8.0,
                    "fused_gather_res_norm": 5.0,
                    "seq_barrier": 50.0,
                    "par": 0.5,
                    "fwht": 12.0,
                    "inv_fwht": 12.0,
                    "fwht64": 12.0,
                    "ifwht64": 12.0,
                    "absorb_fwht64": 0.1,
                    "rope": 6.0,
                    "rope_inv": 6.0,
                    "dot": 2.0,
                    "dot_qk": 2.0,
                    "dot_rel_rope": 2.0,
                    "diag_gauge": 6.0,
                    "diag_gauge_inv": 6.0,
                    "absorb_diag_gauge": 0.1,
                    "absorb_diag_gauge_inv": 0.1,
                    "transpose": 6.0,
                    "t": 6.0,
                    "linear": 1.0,
                    "linear_layout": 1.0,
                    "rms_norm": 4.0,
                    "rmsnorm": 4.0,
                    "l2_norm": 4.0,
                    "l2norm": 4.0,
                    "quant": 8.0,
                    "quant_nvfp4": 8.0,
                    "softcap": 4.0,
                    "add": 2.0,
                    "adjoint": 500.0,
                    "compose": 0.1,
                }.get(nd.op, 1.0)
                if nd.op == "adjoint" and len(nd.children) == 1:
                    child_cls = self._classes.get(self.find(nd.children[0]), ())
                    if child_cls and all(
                        not n.children
                        and n.op not in _COLLECTIVE_OPS
                        and n.op not in _FWHT_OPS
                        and n.op not in _QUANT_CODEC_OPS
                        and n.op
                        not in (
                            "compose",
                            "adjoint",
                            "fold_monoid",
                            "linear",
                            "matmul",
                            "rope",
                            "rope_inv",
                            "diag_gauge",
                            "diag_gauge_inv",
                        )
                        for n in child_cls
                    ):
                        base = 0.1
                if nd.op == "ep_dispatch":
                    # Quantized dispatch moves 3.556x fewer bytes over wire
                    for c in nd.children:
                        if any(
                            n.op in ("quant_nvfp4", "quant")
                            for n in self._classes.get(self.find(c), ())
                        ):
                            base = 22.5
                return base
            eff_cost_fn: Callable[[ENode], float] = _default_cost_fn
        else:
            eff_cost_fn = cost_fn

        best: dict[int, tuple[float, ENode]] = {}
        for _ in range(len(self._classes) + 2):
            changed = False
            for cid, nodes in self._classes.items():
                if self.find(cid) != cid:
                    continue
                for nd in nodes:
                    if all(self.find(c) in best for c in nd.children):
                        c_tot = eff_cost_fn(nd) + sum(best[self.find(c)][0] for c in nd.children)
                        if cid not in best or c_tot < best[cid][0]:
                            best[cid] = (c_tot, nd)
                            changed = True
            if not changed:
                break
        return best[self.find(root_eid)]

    def extract_with_model(
        self,
        root_eid: int,
        cost_model: FabricCodecCostModel,
    ) -> tuple[float, ExtractedExpr, tuple[EquivalenceWitness, ...]]:
        """Recursively extract ``(best_cost, best_expr_tree, applied_witnesses)`` using ``FabricCodecCostModel``."""
        # Map canonical e-class id -> (total_cost, enode, local_node_cost, tree_depth)
        best: dict[int, tuple[float, ENode, float, int]] = {}
        max_rounds = max(4, len(self._classes) + 4)

        for _ in range(max_rounds):
            changed = False
            for cid, nodes in self._classes.items():
                if self.find(cid) != cid:
                    continue
                for nd in nodes:
                    cids = tuple(self.find(c) for c in nd.children)
                    if any(c == cid for c in cids):
                        continue
                    if not all(c in best for c in cids):
                        continue
                    child_nodes = tuple(best[c][1] for c in cids)
                    n_cost = float(cost_model.node_cost(nd, child_nodes=child_nodes))
                    c_tot = n_cost + sum(best[c][0] for c in cids)
                    depth = 1 + max((best[c][3] for c in cids), default=0)
                    prev = best.get(cid)
                    if prev is None or c_tot < prev[0] or (
                        c_tot == prev[0] and depth < prev[3]
                    ):
                        best[cid] = (c_tot, nd, n_cost, depth)
                        changed = True
            if not changed:
                break

        root_cid = self.find(root_eid)
        if root_cid not in best:
            # Fallback for purely cyclic graphs without leaf grounding
            fallback_nd = self._classes[root_cid][0]
            best[root_cid] = (math.inf, fallback_nd, math.inf, 1)

        visited_eclasses: set[int] = set()

        def _build_tree(eid: int, stack: frozenset[int]) -> ExtractedExpr:
            cid = self.find(eid)
            visited_eclasses.add(cid)
            tot, nd, n_cost, _ = best[cid]
            if cid in stack:
                return ExtractedExpr(
                    op=nd.op,
                    children=(),
                    payload=_payload_as_pairs(nd.payload),
                    eclass_id=cid,
                    node_cost=n_cost,
                    total_cost=tot,
                )
            nxt_stack = stack | {cid}
            kids = tuple(_build_tree(c, nxt_stack) for c in nd.children)
            return ExtractedExpr(
                op=nd.op,
                children=kids,
                payload=_payload_as_pairs(nd.payload),
                eclass_id=cid,
                node_cost=n_cost,
                total_cost=tot,
            )

        tree = _build_tree(root_cid, frozenset())
        best_cost = best[root_cid][0]

        seen_w: set[EquivalenceWitness] = set()
        applied: list[EquivalenceWitness] = []
        for w_eid, w in self._witness_eclasses:
            if self.find(w_eid) in visited_eclasses and w not in seen_w:
                seen_w.add(w)
                applied.append(w)

        return (best_cost, tree, tuple(applied))

    @property
    def witnesses(self) -> tuple[EquivalenceWitness, ...]:
        return tuple(self._witnesses)


# ============================================================================
# End-to-End Hadamard-Invariant Residual Island Discovery via EGraph + CostModel
# ============================================================================


@dataclass(frozen=True)
class HadamardLayerDecision:
    """Per-layer E-graph + ``FabricCodecCostModel`` Hadamard absorption decision."""

    layer_index: int
    layer_name: str
    absorbable: bool
    homomorphic_collective: bool
    monoid_kind: str
    selected_codec: str
    baseline_cost_us: float
    optimized_cost_us: float
    latency_gain_us: float
    extracted_expr: ExtractedExpr
    witnesses: tuple[EquivalenceWitness, ...]
    reason: str = "absorbed_hadamard_win"


@dataclass(frozen=True)
class HadamardResidualIsland:
    """Maximal contiguous Hadamard-invariant residual island with strict latency win."""

    island_id: int
    start_layer: int
    end_layer: int
    layer_indices: tuple[int, ...]
    layer_names: tuple[str, ...]
    selected_codec: str
    baseline_cost_us: float
    optimized_cost_us: float
    latency_gain_us: float
    witnesses: tuple[EquivalenceWitness, ...]


@dataclass(frozen=True)
class HadamardIslandDiscovery:
    """Result of ``discover_hadamard_absorbable_layers`` across a layer stack."""

    islands: tuple[HadamardResidualIsland, ...]
    layer_decisions: tuple[HadamardLayerDecision, ...]
    absorbable_layer_indices: tuple[int, ...]
    total_baseline_cost_us: float
    total_optimized_cost_us: float
    total_latency_gain_us: float
    selected_codec: str
    witnesses: tuple[EquivalenceWitness, ...]


def _spec_attr(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, Mapping):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _codec_uses_fwht(expr: CodecExpr) -> bool:
    cur: Any = expr
    if isinstance(cur, WireCodecExpr):
        cur = cur.payload
    return isinstance(cur, OrthoWrap) and cur.basis != IDENTITY_BASIS


def _monoid_to_collective_op(monoid_kind: str) -> str:
    mk = str(monoid_kind).strip().lower()
    if mk in ("c1_online_softmax", "online_softmax"):
        return "online_softmax_cp"
    if mk in ("c2_affine_scan", "affine_scan", "c2_matrix_scan", "matrix_scan"):
        return "affine_scan_fwd"
    return "allreduce_sum"


def _default_hadamard_codec_exprs(fabric_or_mesh: Any) -> dict[str, CodecExpr]:
    probe = FabricCodecCostModel(fabric=fabric_or_mesh)
    bw_gbs, alpha_us, _, _, _ = probe.fabric_params()
    return {
        "bf16": WireCodecExpr(ATOM_WIRE_BF16, link_gbs=bw_gbs, latency_us=alpha_us),
        "had8": WireCodecExpr(
            OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8),
            link_gbs=bw_gbs,
            latency_us=alpha_us,
        ),
        "had6_pk": WireCodecExpr(
            OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6),
            link_gbs=bw_gbs,
            latency_us=alpha_us,
        ),
    }


def _extract_codec_from_tree(
    tree: ExtractedExpr, codec_map: Mapping[str, CodecExpr]
) -> str | None:
    pdict = _payload_to_dict(tree.payload)
    for k in ("codec", "wire_codec"):
        v = pdict.get(k)
        if isinstance(v, str) and v in codec_map:
            return v
    for child in tree.children:
        found = _extract_codec_from_tree(child, codec_map)
        if found is not None:
            return found
    return None


def _tree_has_skip_fwht(tree: ExtractedExpr) -> bool:
    pdict = _payload_to_dict(tree.payload)
    if pdict.get("skip_fwht") is True:
        return True
    return any(_tree_has_skip_fwht(c) for c in tree.children)


def discover_hadamard_absorbable_layers(
    layer_specs: Sequence[Any],
    fabric_or_mesh: Any,
    *,
    codec_exprs: Mapping[str, CodecExpr] | None = None,
    logical_bytes: float = 1024.0 * 1024.0,
    max_kl_budget: float | None = None,
    require_lyapunov_stable: bool = True,
    max_iters: int = 8,
) -> HadamardIslandDiscovery:
    """Discover maximal contiguous Hadamard-invariant residual islands via ``EGraph``.

    Encodes each layer's ``(norm -> linear_in -> collective -> linear_out)`` into an
    ``EGraph``, runs ``saturate_weak_bisim()`` + ``extract_with_model(FabricCodecCostModel)``,
    and selects maximal contiguous runs of Hadamard-absorbable layers where
    ``absorb_fwht64`` + homomorphic ``SKIP_FWHT`` strictly reduces fabric latency
    within ``max_kl_budget`` and Lyapunov stability bounds.
    """
    eff_codecs: dict[str, CodecExpr] = (
        dict(codec_exprs)
        if codec_exprs is not None
        else _default_hadamard_codec_exprs(fabric_or_mesh)
    )
    base_codec = "bf16" if "bf16" in eff_codecs else next(
        (k for k, v in eff_codecs.items() if not _codec_uses_fwht(v)),
        next(iter(eff_codecs), "bf16"),
    )

    decisions: list[HadamardLayerDecision] = []
    all_witnesses: list[EquivalenceWitness] = []
    seen_witnesses: set[EquivalenceWitness] = set()

    for idx, spec in enumerate(layer_specs):
        layer_name = str(_spec_attr(spec, "layer_name", f"layer_{idx}"))
        norm_op = str(_spec_attr(spec, "norm_op", _spec_attr(spec, "norm_kind", "rms_norm"))).strip().lower()
        breaks_island = bool(_spec_attr(spec, "breaks_ortho_island", False))
        has_collective = bool(_spec_attr(spec, "has_tp_allreduce", True))
        monoid_kind = str(_spec_attr(spec, "monoid_kind", "c0_add")).strip().lower()
        raw_scalar_gain = _spec_attr(
            spec, "is_block_scalar_gain", _spec_attr(spec, "block_scalar_gain", True)
        )
        scan_gain_mode = str(_spec_attr(spec, "scan_gain_mode", "scalar")).strip().lower()
        block_scalar_gain = bool(raw_scalar_gain) and scan_gain_mode not in (
            "diag",
            "diagonal",
            "per_channel",
            "vector",
            "matrix_wy",
            "matrix",
        )
        axis = _spec_attr(spec, "axis", None)
        layer_bytes = float(_spec_attr(spec, "logical_bytes", logical_bytes))
        coll_op = str(
            _spec_attr(spec, "collective_op", _monoid_to_collective_op(monoid_kind))
        ).strip().lower()

        cost_model = FabricCodecCostModel(
            fabric=fabric_or_mesh,
            logical_bytes=layer_bytes,
            codec_exprs=eff_codecs,
            max_kl_budget=max_kl_budget,
            require_lyapunov_stable=require_lyapunov_stable,
        )

        norm_is_ortho = is_ortho_invariant_op(norm_op) and not breaks_island
        homomorphic = is_homomorphic_for_monoid(
            OrthoWrap(RAD_FWHT64_BASIS, ATOM_WIRE_BF16),
            monoid_kind,
            block_scalar_gain=block_scalar_gain,
        )

        # 1. Baseline (unabsorbed identity-basis BF16 / baseline codec) EGraph cost.
        base_eg = EGraph()
        bx = base_eg.add(ENode("x"))
        bnorm = base_eg.add(ENode(norm_op, (bx,)))
        bw_in = base_eg.add(ENode(f"w_in_{idx}"))
        bh_in = base_eg.add(ENode("linear", (bw_in, bnorm), (("logical_bytes", layer_bytes),)))
        bw_out = base_eg.add(ENode(f"w_out_{idx}"))
        if has_collective:
            base_coll_p: dict[str, Any] = {
                "codec": base_codec,
                "logical_bytes": layer_bytes,
            }
            if axis is not None:
                base_coll_p["axis"] = axis
            base_expr = eff_codecs.get(base_codec)
            if base_expr is not None and _codec_uses_fwht(base_expr):
                b_enc = base_eg.add(ENode("fwht64", (bh_in,), (("logical_bytes", layer_bytes),)))
                b_coll = base_eg.add(ENode(coll_op, (b_enc,), tuple(sorted(base_coll_p.items()))))
                b_dec = base_eg.add(ENode("ifwht64", (b_coll,), (("logical_bytes", layer_bytes),)))
                b_fold_in = b_dec
            else:
                b_fold_in = base_eg.add(ENode(coll_op, (bh_in,), tuple(sorted(base_coll_p.items()))))
            b_fold = base_eg.add(
                ENode(
                    "fold_monoid",
                    (b_fold_in,),
                    (
                        ("block_scalar_gain", block_scalar_gain),
                        ("logical_bytes", layer_bytes),
                        ("monoid_kind", monoid_kind),
                    ),
                )
            )
            b_root = base_eg.add(ENode("linear", (bw_out, b_fold), (("logical_bytes", layer_bytes),)))
        else:
            b_root = base_eg.add(ENode("linear", (bw_out, bh_in), (("logical_bytes", layer_bytes),)))
        baseline_cost_us, _, _ = base_eg.extract_with_model(b_root, cost_model)

        # 2. Full candidate EGraph: encode (norm -> linear_in -> collective -> linear_out)
        #    with candidate wire codecs unioned, then saturate + extract with FabricCodecCostModel.
        eg = EGraph()
        x = eg.add(ENode("x"))
        h_norm = eg.add(ENode(norm_op, (x,)))
        w_in = eg.add(ENode(f"w_in_{idx}"))
        h_in = eg.add(ENode("linear", (w_in, h_norm), (("logical_bytes", layer_bytes),)))
        w_out = eg.add(ENode(f"w_out_{idx}"))
        if has_collective:
            first_fold: int | None = None
            for cname, cexpr in eff_codecs.items():
                coll_p: dict[str, Any] = {
                    "codec": cname,
                    "logical_bytes": layer_bytes,
                }
                if axis is not None:
                    coll_p["axis"] = axis
                if _codec_uses_fwht(cexpr):
                    enc = eg.add(ENode("fwht64", (h_in,), (("logical_bytes", layer_bytes),)))
                    coll = eg.add(ENode(coll_op, (enc,), tuple(sorted(coll_p.items()))))
                    dec = eg.add(ENode("ifwht64", (coll,), (("logical_bytes", layer_bytes),)))
                    fold_in = dec
                else:
                    fold_in = eg.add(ENode(coll_op, (h_in,), tuple(sorted(coll_p.items()))))
                cand_fold = eg.add(
                    ENode(
                        "fold_monoid",
                        (fold_in,),
                        (
                            ("block_scalar_gain", block_scalar_gain),
                            ("logical_bytes", layer_bytes),
                            ("monoid_kind", monoid_kind),
                        ),
                    )
                )
                if first_fold is None:
                    first_fold = cand_fold
                else:
                    eg.union(first_fold, cand_fold, rule=f"egraph:wire_codec_alt:{cname}")
            assert first_fold is not None
            root = eg.add(ENode("linear", (w_out, first_fold), (("logical_bytes", layer_bytes),)))
        else:
            root = eg.add(ENode("linear", (w_out, h_in), (("logical_bytes", layer_bytes),)))

        eg.saturate_weak_bisim(max_iters=max_iters)
        opt_cost_us, best_tree, layer_witnesses = eg.extract_with_model(root, cost_model)

        sel_codec = _extract_codec_from_tree(best_tree, eff_codecs) or base_codec
        sel_expr = eff_codecs.get(sel_codec)
        sel_is_fwht = sel_expr is not None and _codec_uses_fwht(sel_expr)
        uses_absorb = best_tree.contains_op("absorb_fwht64")
        has_runtime_fwht = best_tree.contains_op("fwht64") or best_tree.contains_op("ifwht64")
        has_skip_fwht = _tree_has_skip_fwht(best_tree)
        gain_us = (
            max(0.0, baseline_cost_us - opt_cost_us)
            if (math.isfinite(baseline_cost_us) and math.isfinite(opt_cost_us))
            else 0.0
        )

        if not norm_is_ortho:
            absorbable = False
            reason = "non_ortho_invariant_norm"
        elif not math.isfinite(opt_cost_us):
            absorbable = False
            reason = "kl_budget_infeasible"
        elif has_collective:
            if not homomorphic:
                absorbable = False
                reason = f"non_homomorphic_monoid:{monoid_kind}"
            elif not (sel_is_fwht and uses_absorb and has_skip_fwht and not has_runtime_fwht):
                absorbable = False
                reason = "kl_or_cost_prefers_identity"
            elif opt_cost_us >= baseline_cost_us:
                absorbable = False
                reason = "no_latency_gain"
            else:
                absorbable = True
                reason = "absorbed_hadamard_win"
        else:
            absorbable = True
            reason = "ortho_invariant_bridge"

        decisions.append(
            HadamardLayerDecision(
                layer_index=idx,
                layer_name=layer_name,
                absorbable=absorbable,
                homomorphic_collective=homomorphic,
                monoid_kind=monoid_kind,
                selected_codec=sel_codec,
                baseline_cost_us=round(baseline_cost_us, 4)
                if math.isfinite(baseline_cost_us)
                else baseline_cost_us,
                optimized_cost_us=round(opt_cost_us, 4)
                if math.isfinite(opt_cost_us)
                else opt_cost_us,
                latency_gain_us=round(gain_us, 4),
                extracted_expr=best_tree,
                witnesses=layer_witnesses,
                reason=reason,
            )
        )
        for w in layer_witnesses:
            if w not in seen_witnesses:
                seen_witnesses.add(w)
                all_witnesses.append(w)

    # 3. Group maximal contiguous absorbable runs into HadamardResidualIslands
    #    requiring strict positive latency gain across each island.
    islands: list[HadamardResidualIsland] = []
    run: list[HadamardLayerDecision] = []

    def _flush_run(cur_run: list[HadamardLayerDecision]) -> None:
        if not cur_run:
            return
        b_tot = sum(d.baseline_cost_us for d in cur_run if math.isfinite(d.baseline_cost_us))
        o_tot = sum(d.optimized_cost_us for d in cur_run if math.isfinite(d.optimized_cost_us))
        g_tot = sum(d.latency_gain_us for d in cur_run)
        if g_tot <= 0.0:
            return
        isl_witnesses: list[EquivalenceWitness] = []
        isl_seen: set[EquivalenceWitness] = set()
        for d in cur_run:
            for w in d.witnesses:
                if w not in isl_seen:
                    isl_seen.add(w)
                    isl_witnesses.append(w)
        # Pick primary selected Hadamard codec from collective-bearing layers in run.
        isl_codec = next(
            (
                d.selected_codec
                for d in cur_run
                if d.selected_codec in eff_codecs and _codec_uses_fwht(eff_codecs[d.selected_codec])
            ),
            cur_run[0].selected_codec,
        )
        islands.append(
            HadamardResidualIsland(
                island_id=len(islands),
                start_layer=cur_run[0].layer_index,
                end_layer=cur_run[-1].layer_index + 1,
                layer_indices=tuple(d.layer_index for d in cur_run),
                layer_names=tuple(d.layer_name for d in cur_run),
                selected_codec=isl_codec,
                baseline_cost_us=round(b_tot, 4),
                optimized_cost_us=round(o_tot, 4),
                latency_gain_us=round(g_tot, 4),
                witnesses=tuple(isl_witnesses),
            )
        )

    for decision in decisions:
        if decision.absorbable:
            run.append(decision)
        else:
            _flush_run(run)
            run = []
    _flush_run(run)

    selected_indices = tuple(i for isl in islands for i in isl.layer_indices)
    total_base = sum(d.baseline_cost_us for d in decisions if math.isfinite(d.baseline_cost_us))
    total_opt = sum(d.optimized_cost_us for d in decisions if math.isfinite(d.optimized_cost_us))
    total_gain = sum(isl.latency_gain_us for isl in islands)
    primary_codec = islands[0].selected_codec if islands else base_codec

    return HadamardIslandDiscovery(
        islands=tuple(islands),
        layer_decisions=tuple(decisions),
        absorbable_layer_indices=selected_indices,
        total_baseline_cost_us=round(total_base, 4),
        total_optimized_cost_us=round(total_opt, 4),
        total_latency_gain_us=round(total_gain, 4),
        selected_codec=primary_codec,
        witnesses=tuple(all_witnesses),
    )


def decide_quant_commutation_via_egraph(
    *,
    num_tokens: int,
    hidden_dim: int,
    top_k: int,
    fabric_or_mesh: Any,
    codec_expr: CodecExpr | None = None,
    quant_bpe: float = 4.5,
    unquant_bpe: float = 16.0,
    max_kl_budget: float | None = None,
) -> tuple[bool, float, float]:
    """Decide whether to commute quantization before EP dispatch via ``EGraph + FabricCodecCostModel``.

    Compares ``ep_dispatch(quant(x))`` (pre-dispatch quantization of ``num_tokens`` rows
    followed by quantized ``top_k`` wire transfer) against ``quant(ep_dispatch(x))``
    (unquantized ``top_k`` wire transfer followed by post-dispatch quantization of
    ``top_k * num_tokens`` rows), enforcing Lyapunov stability and ``max_kl_budget``.

    Returns:
        ``(should_commute, commuted_us, uncommuted_us)``
    """
    t = max(1, int(num_tokens))
    h = max(1, int(hidden_dim))
    k = max(1, int(top_k))
    logical_bytes = float(t * h * 2)

    eff_codec: CodecExpr | None = codec_expr
    if eff_codec is not None:
        eff_quant_bpe = float(effective_bpe(eff_codec))
    else:
        eff_quant_bpe = float(quant_bpe)
        if max_kl_budget is not None:
            if eff_quant_bpe <= 5.0:
                eff_codec = ATOM_FP4_E2M1
            elif eff_quant_bpe <= 6.5:
                eff_codec = ATOM_INT6
            elif eff_quant_bpe <= 9.0:
                eff_codec = ATOM_FP8_E4M3
            else:
                eff_codec = ATOM_WIRE_BF16

    codec_map: dict[str, CodecExpr] = {}
    if eff_codec is not None:
        codec_map["quant_wire"] = eff_codec

    cost_model = FabricCodecCostModel(
        fabric=fabric_or_mesh,
        logical_bytes=logical_bytes,
        codec_exprs=codec_map,
        max_kl_budget=max_kl_budget,
    )

    disp_payload: tuple[tuple[str, object], ...] = (
        ("logical_bytes", logical_bytes),
        ("top_k", k),
        ("unquant_bpe", float(unquant_bpe)),
    )
    quant_payload_items: list[tuple[str, object]] = [
        ("bpe", eff_quant_bpe),
        ("logical_bytes", logical_bytes),
    ]
    if eff_codec is not None:
        quant_payload_items.append(("codec", "quant_wire"))
    quant_payload = tuple(sorted(quant_payload_items))

    # Check wire-codec feasibility under max_kl_budget / Lyapunov stability.
    codec_feasible = True
    if eff_codec is not None:
        _, _, codec_feasible = cost_model.evaluate_codec(eff_codec)

    # 1. Price uncommuted baseline: quant(ep_dispatch[unquant_bpe](x)) (or BF16 wire if codec infeasible).
    base_cost_model = FabricCodecCostModel(
        fabric=fabric_or_mesh,
        logical_bytes=logical_bytes,
        codec_exprs=codec_map if codec_feasible else {},
        max_kl_budget=max_kl_budget if codec_feasible else None,
        require_lyapunov_stable=codec_feasible,
    )
    base_eg = EGraph()
    bx = base_eg.add(ENode("x"))
    b_disp = base_eg.add(ENode("ep_dispatch", (bx,), disp_payload))
    if codec_feasible:
        b_root = base_eg.add(ENode("quant", (b_disp,), quant_payload))
    else:
        # Infeasible quantized wire codec: baseline stays unquantized on the wire.
        b_root = b_disp
    uncommuted_us, _, _ = base_eg.extract_with_model(b_root, base_cost_model)

    if not codec_feasible:
        return (False, math.inf, round(float(uncommuted_us), 4))

    # 2. Saturate quant(ep_dispatch(x)) <-> ep_dispatch(quant(x)) in EGraph and extract.
    sat_eg = EGraph()
    sx = sat_eg.add(ENode("x"))
    s_disp = sat_eg.add(ENode("ep_dispatch", (sx,), disp_payload))
    s_root = sat_eg.add(ENode("quant", (s_disp,), quant_payload))
    sat_eg.saturate_weak_bisim(
        max_iters=4, rule_groups={"weak_bisim", "quant_gather_layout"}
    )
    best_us, best_tree, _ = sat_eg.extract_with_model(s_root, cost_model)

    # 3. Explicitly price commuted tree ep_dispatch(quant(x)) so caller always gets both latencies.
    comm_eg = EGraph()
    cx = comm_eg.add(ENode("x"))
    c_quant = comm_eg.add(ENode("quant", (cx,), quant_payload))
    c_root = comm_eg.add(ENode("ep_dispatch", (c_quant,), disp_payload))
    commuted_us, _, _ = comm_eg.extract_with_model(c_root, cost_model)

    should_commute = (
        best_tree.op == "ep_dispatch"
        and math.isfinite(commuted_us)
        and math.isfinite(uncommuted_us)
        and (commuted_us < uncommuted_us)
    )
    return (
        bool(should_commute),
        round(float(commuted_us), 4) if math.isfinite(commuted_us) else commuted_us,
        round(float(uncommuted_us), 4) if math.isfinite(uncommuted_us) else uncommuted_us,
    )


@dataclass(frozen=True)
class EGraphCanonicalizationReport:
    """Summary report emitted by ``canonicalize_graph_via_egraph``."""

    cancelled_ortho_pairs: tuple[tuple[str, str], ...]
    shared_norm_gauge_groups: tuple[tuple[str, tuple[str, ...]], ...]
    collective_commutation_decisions: tuple[tuple[str, bool, str], ...]
    nodes_removed: int
    rewrites_applied: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "cancelled_ortho_pairs": [list(p) for p in self.cancelled_ortho_pairs],
            "shared_norm_gauge_groups": [{"norm_node_id": nid, "consumers": list(cs)} for nid, cs in self.shared_norm_gauge_groups],
            "collective_commutation_decisions": [{"node_id": nid, "stays_in_hadamard_on_wire": bool(s), "reason": r} for nid, s, r in self.collective_commutation_decisions],
            "nodes_removed": int(self.nodes_removed),
            "rewrites_applied": int(self.rewrites_applied),
        }


_COLL_KIND_ALIASES: dict[str, str] = {
    "allreduce": "all_reduce", "allreduce_sum": "all_reduce", "all_reduce": "all_reduce",
    "reducescatter": "reduce_scatter", "reducescatter_sum": "reduce_scatter", "reduce_scatter": "reduce_scatter",
    "allgather": "all_gather", "all_gather": "all_gather", "ep_combine": "reduce_scatter",
    "alltoall": "all_to_all", "all2all": "all_to_all", "all_to_all": "all_to_all", "ep_dispatch": "all_to_all", "p2p": "p2p",
}


def _ir_node_id(node: Any, idx: int) -> str:
    attrs = getattr(node, "attrs", None)
    raw = (attrs.get("node_id") or attrs.get("fx_node") or attrs.get("name")) if isinstance(attrs, Mapping) else None
    return str(raw) if raw else f"n{idx}"


def _norm_basis_tag(raw: Any) -> str:
    s = str(raw or "identity").strip().lower()
    return "identity" if s in ("", "id", "identity", "canonical") else ("fwht64" if ("fwht" in s or "hadamard" in s) else s)


def _extract_repr_convert_spec(node: Any, repr_kinds: frozenset[int]) -> tuple[str, str, str, str, str, str] | None:
    attrs = getattr(node, "attrs", None)
    adict: Mapping[str, Any] = attrs if isinstance(attrs, Mapping) else {}
    op_kind, tp = str(adict.get("op_kind", "")).strip().lower(), adict.get("tile_program")
    tp_kind = str(getattr(tp, "kind", "")).strip().lower() if tp is not None else ""
    if not (int(getattr(node, "kind", -1)) in repr_kinds or op_kind in ("repr_convert", "fwht64", "ifwht64", "fwht", "inv_fwht") or tp_kind == "repr_convert"):
        return None
    tp_meta = dict(getattr(tp, "metadata", ())) if tp is not None else {}
    g = lambda k, d: str(adict.get(k, tp_meta.get(k, d))).strip().lower()
    if any(k in adict or k in tp_meta for k in ("src_basis", "dst_basis")):
        sb, db = _norm_basis_tag(g("src_basis", "identity")), _norm_basis_tag(g("dst_basis", "identity"))
    elif op_kind in ("fwht64", "fwht"):
        sb, db = "identity", "fwht64"
    elif op_kind in ("ifwht64", "inv_fwht"):
        sb, db = "fwht64", "identity"
    else:
        return None
    return (sb, db, g("src_codomain", "bf16"), g("dst_codomain", "bf16"), g("src_gauge", "unit"), g("dst_gauge", "unit"))


def _egraph_proves_fwht_involution(sb_a: str, db_a: str, sb_b: str, db_b: str) -> bool:
    if sb_a == db_a or db_a != sb_b or db_b != sb_a or {sb_a, db_a} != {"identity", "fwht64"}:
        return False
    eg = EGraph()
    x_id = eg.add(ENode("x"))
    b_id = eg.add(ENode("ifwht64" if db_b == "identity" else "fwht64", (eg.add(ENode("fwht64" if db_a == "fwht64" else "ifwht64", (x_id,))),)))
    eg.saturate_weak_bisim(max_iters=2, rule_groups={"ortho_hadamard"})
    return eg.find(b_id) == eg.find(x_id)


def canonicalize_graph_via_egraph(ir_graph: Any) -> EGraphCanonicalizationReport:
    """Pure, hardware-free graph-level algebraic canonicalization via ``EGraph``."""
    from .numerics_ir import (
        MG_OP_ACT_WIRE_CODEC, MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_EP_RDMA_COMBINE,
        MG_OP_EP_RDMA_DISPATCH, MG_OP_GATE_UP_ACT, MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH,
        MG_OP_MOE_GROUPED_WCODEC, MG_OP_QUANT_MATERIALIZE, MG_OP_RMS_NORM,
        MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_WIRE_TO_WCODEC_ACT,
    )

    nodes: list[Any] = list(getattr(ir_graph, "nodes", ()) or ())
    values, meta = getattr(ir_graph, "values", None), getattr(ir_graph, "metadata", None)
    val_map: Mapping[str, Any] = values if isinstance(values, Mapping) else {}
    meta_dict: dict[str, Any] = meta if isinstance(meta, dict) else {}
    repr_kinds = frozenset({MG_OP_ACT_WIRE_CODEC, MG_OP_WIRE_TO_WCODEC_ACT, MG_OP_QUANT_MATERIALIZE})
    linear_kinds = frozenset({MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_GATE_UP_ACT, MG_OP_MOE_GROUPED_WCODEC})
    coll_kinds = frozenset({MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE})

    # Rule A: Involutive Ortho Cancellation (H · H = I)
    cancelled_pairs: list[tuple[str, str]] = []
    nodes_removed = rewrites_applied = 0
    dead_values: set[str] = set()
    changed = True
    while changed:
        changed = False
        prod = {nm: i for i, nd in enumerate(nodes) for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None}
        uses: dict[str, int] = {}
        for nd in nodes:
            for nm in getattr(nd, "inputs", ()) or ():
                if nm is not None:
                    uses[nm] = uses.get(nm, 0) + 1
        for idx_b, nd_b in enumerate(nodes):
            spec_b = _extract_repr_convert_spec(nd_b, repr_kinds)
            inps_b, outs_b = getattr(nd_b, "inputs", ()) or (), getattr(nd_b, "outputs", ()) or ()
            if spec_b is None or not inps_b or not outs_b or inps_b[0] is None or outs_b[0] is None:
                continue
            mid_val, out_b = inps_b[0], outs_b[0]
            idx_a = prod.get(mid_val)
            if idx_a is None or idx_a == idx_b or uses.get(mid_val, 0) != 1 or any(v in val_map and bool(getattr(val_map[v], "is_persistent", False)) for v in (mid_val, out_b)):
                continue
            nd_a = nodes[idx_a]
            spec_a, inps_a = _extract_repr_convert_spec(nd_a, repr_kinds), getattr(nd_a, "inputs", ()) or ()
            if spec_a is None or not inps_a or inps_a[0] is None:
                continue
            sb_a, db_a, sc_a, dc_a, sg_a, dg_a = spec_a
            sb_b, db_b, sc_b, dc_b, sg_b, dg_b = spec_b
            if not (sc_a == dc_a == sc_b == dc_b and sg_a == dg_a == sg_b == dg_b and _egraph_proves_fwht_involution(sb_a, db_a, sb_b, db_b)):
                continue
            in_a, id_a, id_b = inps_a[0], _ir_node_id(nd_a, idx_a), _ir_node_id(nd_b, idx_b)
            for idx_c, nd_c in enumerate(nodes):
                if idx_c in (idx_a, idx_b):
                    continue
                c_inps = getattr(nd_c, "inputs", None)
                if isinstance(c_inps, list):
                    c_inps[:] = [in_a if nm == out_b else nm for nm in c_inps]
                elif isinstance(c_inps, tuple) and out_b in c_inps:
                    nd_c.inputs = tuple(in_a if nm == out_b else nm for nm in c_inps)
            nodes = [nd for i, nd in enumerate(nodes) if i not in (idx_a, idx_b)]
            dead_values.update((mid_val, out_b))
            cancelled_pairs.append((id_a, id_b))
            nodes_removed += 2
            rewrites_applied += 1
            changed = True
            break

    if nodes_removed > 0:
        orig_nodes = getattr(ir_graph, "nodes", None)
        if isinstance(orig_nodes, list):
            orig_nodes[:] = nodes
        else:
            ir_graph.nodes = nodes
        if isinstance(values, dict) and dead_values:
            live = {nm for nd in nodes for nm in (*(getattr(nd, "inputs", ()) or ()), *(getattr(nd, "outputs", ()) or ())) if nm is not None}
            for dv in dead_values - live:
                values.pop(dv, None)

    # Rule B: Shared-Norm DiagonalGauge Group Discovery
    shared_groups: list[tuple[str, tuple[str, ...]]] = []
    node_ids = [_ir_node_id(nd, i) for i, nd in enumerate(nodes)]
    for idx, nd in enumerate(nodes):
        attrs = getattr(nd, "attrs", None)
        adict: Mapping[str, Any] = attrs if isinstance(attrs, Mapping) else {}
        outs = getattr(nd, "outputs", ()) or ()
        if (int(getattr(nd, "kind", -1)) != MG_OP_RMS_NORM and str(adict.get("op_kind", "")).strip().lower() != "rms_norm") or not outs or outs[0] is None:
            continue
        norm_out = outs[0]
        consumers = [
            node_ids[ci] for ci, cn in enumerate(nodes)
            if ci != idx and norm_out in (getattr(cn, "inputs", ()) or ()) and (
                int(getattr(cn, "kind", -1)) in linear_kinds or "contract" in (getattr(cn, "attrs", None) or {})
                or str((getattr(cn, "attrs", None) or {}).get("op_kind", "")).strip().lower() in ("linear", "wcodec_linear", "gemm", "contract")
            )
        ]
        if len(consumers) >= 2:
            c_tuple = tuple(consumers)
            shared_groups.append((node_ids[idx], c_tuple))
            if isinstance(attrs, dict):
                attrs["egraph_shared_gauge_group"] = c_tuple
            rewrites_applied += 1

    # Rule C: Collective FWHT64 Wire Commutation
    comm_decisions: list[tuple[str, bool, str]] = []
    for idx, nd in enumerate(nodes):
        attrs = getattr(nd, "attrs", None)
        adict = attrs if isinstance(attrs, Mapping) else {}
        kind, op_kind = int(getattr(nd, "kind", -1)), str(adict.get("op_kind", "")).strip().lower()
        if not (kind in coll_kinds or adict.get("collective") or adict.get("transfer_edge") or op_kind in _COLL_KIND_ALIASES or op_kind == "transfer"):
            continue
        raw_ck = adict.get("collective_kind") or (adict.get("collective") if isinstance(adict.get("collective"), str) else None) or (adict.get("transfer_edge") if isinstance(adict.get("transfer_edge"), str) else None) or op_kind
        ckind = _COLL_KIND_ALIASES.get(str(raw_ck or "").strip().lower(), "") or (
            "all_reduce" if kind in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_ROUTER_SUBSPACE_ALLREDUCE)
            else ("all_to_all" if kind == MG_OP_EP_RDMA_DISPATCH else ("reduce_scatter" if kind == MG_OP_EP_RDMA_COMBINE else "p2p"))
        )
        monoid_kind = str(adict.get("monoid_kind", adict.get("monoid", "c0_add"))).strip().lower()
        homomorphic = True if ckind in ("all_gather", "all_to_all", "p2p") else _fold_monoid_is_fwht_homomorphic(ENode("fold_monoid", (), (("monoid_kind", monoid_kind),)))[0]
        if not homomorphic:
            stays, reason = False, f"{ckind}_non_homomorphic_monoid:{monoid_kind}"
        else:
            in0 = (getattr(nd, "inputs", ()) or (None,))[0]
            u_seq: Sequence[Any] = getattr(nd, "u", ()) or ()
            sh = tuple(int(d) for d in getattr(val_map.get(in0), "shape", ()) or ()) if in0 else ()
            num_tok = math.prod(sh[:-1]) if len(sh) >= 2 else (int(u_seq[1]) if len(u_seq) > 1 and u_seq[1] else 1)
            hid_dim = sh[-1] if sh else (int(u_seq[2]) if len(u_seq) > 2 and u_seq[2] else 64)
            wire_expr = adict.get("wire_codec_expr") if isinstance(adict.get("wire_codec_expr"), CodecExpr) else OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)
            should_comm, comm_us, uncomm_us = decide_quant_commutation_via_egraph(
                num_tokens=max(1, int(num_tok)), hidden_dim=max(1, int(hid_dim)), top_k=max(1, int(adict.get("top_k", 1))),
                fabric_or_mesh=adict.get("fabric") or meta_dict.get("fabric") or meta_dict.get("mesh"),
                codec_expr=wire_expr, max_kl_budget=adict.get("max_kl_budget", meta_dict.get("max_kl_budget")),
            )
            stays = bool(should_comm)
            reason = f"{ckind}_hadamard_homomorphic({monoid_kind};comm={comm_us}us<base={uncomm_us}us)" if stays else f"{ckind}_wire_rejected({monoid_kind};comm={comm_us}us,base={uncomm_us}us)"
        if isinstance(attrs, dict):
            attrs["egraph_wire_hadamard_legal"] = stays
        comm_decisions.append((node_ids[idx], stays, reason))
        if stays:
            rewrites_applied += 1

    report = EGraphCanonicalizationReport(tuple(cancelled_pairs), tuple(shared_groups), tuple(comm_decisions), nodes_removed, rewrites_applied)
    if isinstance(meta, dict):
        meta["egraph_canonicalization"] = report.to_summary_dict()
    pass_log = getattr(ir_graph, "pass_log", None)
    if rewrites_applied > 0 and isinstance(pass_log, list):
        pass_log.append(f"egraph_canonicalize(ortho_pairs={len(cancelled_pairs)},shared_norms={len(shared_groups)},wire_had={sum(1 for _, s, _ in comm_decisions if s)})")
    return report


# ============================================================================
# Pure Hardware-Free E-Graph Orthogonal Weight & RMSNorm Absorption Planner
# ============================================================================


@dataclass(frozen=True)
class AbsorbedLinearSpec:
    """E-graph-certified offline orthogonal/norm absorption spec for one linear weight."""

    node_id: str
    weight_key: str
    side: str  # "in" | "out" | "both"
    norm_node_id: str | None = None
    norm_weight_key: str | None = None
    bias_key: str | None = None
    basis: str = "fwht64"
    gauge_group_id: str | None = None
    eliminated_runtime_fwhts: int = 0
    egraph_rule: str = "egraph:absorb_fwht64:linear"


@dataclass(frozen=True)
class OrthoAbsorptionPlan:
    """Pure hardware-free E-graph plan for offline FWHT-64 weight & RMSNorm absorption."""

    basis: str
    absorbed_linears: tuple[AbsorbedLinearSpec, ...]
    norm_to_weights: tuple[tuple[str, tuple[str, ...]], ...]
    shared_norm_gauge_groups: tuple[tuple[str, tuple[str, ...]], ...]
    rotated_weight_keys: tuple[str, ...]
    rotated_bias_keys: tuple[str, ...]
    absorbed_norm_keys: tuple[str, ...]
    embed_weight_key: str | None = None
    lm_head_weight_key: str | None = None
    final_norm_weight_key: str | None = None
    cancelled_ortho_pairs: tuple[tuple[str, str], ...] = ()
    homomorphic_edge_ids: tuple[str, ...] = ()
    refused_edge_ids: tuple[tuple[str, str], ...] = ()
    eliminated_runtime_fwhts: int = 0
    layers_processed: int = 0
    witnesses: tuple[EquivalenceWitness, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "basis": self.basis, "layers_processed": int(self.layers_processed),
            "absorbed_linears": [
                {
                    "node_id": sp.node_id, "weight_key": sp.weight_key, "side": sp.side,
                    "norm_node_id": sp.norm_node_id, "norm_weight_key": sp.norm_weight_key,
                    "bias_key": sp.bias_key, "basis": sp.basis, "gauge_group_id": sp.gauge_group_id,
                    "eliminated_runtime_fwhts": int(sp.eliminated_runtime_fwhts), "egraph_rule": sp.egraph_rule,
                }
                for sp in self.absorbed_linears
            ],
            "norm_to_weights": {nk: list(wks) for nk, wks in self.norm_to_weights},
            "shared_norm_gauge_groups": [{"norm_node_id": nid, "consumers": list(cs)} for nid, cs in self.shared_norm_gauge_groups],
            "rotated_weight_keys": list(self.rotated_weight_keys),
            "rotated_bias_keys": list(self.rotated_bias_keys),
            "absorbed_norm_keys": list(self.absorbed_norm_keys),
            "embed_weight_key": self.embed_weight_key,
            "lm_head_weight_key": self.lm_head_weight_key,
            "final_norm_weight_key": self.final_norm_weight_key,
            "cancelled_ortho_pairs": [list(p) for p in self.cancelled_ortho_pairs],
            "homomorphic_edge_ids": list(self.homomorphic_edge_ids),
            "refused_edge_ids": [{"edge_id": eid, "reason": r} for eid, r in self.refused_edge_ids],
            "eliminated_runtime_fwhts": int(self.eliminated_runtime_fwhts),
        }


def _egraph_prove_ortho_absorption(*, has_norm: bool, side: str) -> tuple[bool, str, tuple[EquivalenceWitness, ...]]:
    """Prove weight/norm FWHT-64 absorption via ``EGraph`` saturation and extraction."""
    eg = EGraph()
    x, w = eg.add(ENode("x")), eg.add(ENode("w"))
    if side == "out":
        root, rule = eg.add(ENode("fwht64", (eg.add(ENode("linear", (w, x))),))), "egraph:absorb_fwht64_out:linear"
    else:
        hx = eg.add(ENode("fwht64", (x,)))
        inp = eg.add(ENode("rms_norm", (hx,))) if has_norm else hx
        lin = eg.add(ENode("linear", (w, inp)))
        if side == "both":
            root, rule = eg.add(ENode("fwht64", (lin,))), "egraph:absorb_fwht64_both:linear"
        else:
            root, rule = lin, ("egraph:absorb_fwht64_norm_linear" if has_norm else "egraph:absorb_fwht64:linear")
    eg.saturate_weak_bisim(max_iters=4, rule_groups={"ortho_hadamard", "diag_gauge"})
    base_cost = 12.0 * (2 if side == "both" else 1) + (4.0 if has_norm else 0.0) + 1.0
    best_cost, _ = eg.extract(root)
    return (best_cost < base_cost), rule, eg.witnesses


def _value_carries_fwht64(val: Any) -> bool:
    if val is None:
        return False
    if bool(getattr(val, "in_hadamard_basis", False)):
        return True
    vb = getattr(val, "basis", None)
    if vb is not None and (vb == RAD_FWHT64_BASIS or bool(getattr(vb, "is_hadamard", False))):
        return True
    ce = getattr(val, "codec_expr", None)
    if ce is not None:
        inner = ce.payload if isinstance(ce, WireCodecExpr) else ce
        unwrap = getattr(inner, "unwrap_transforms", None)
        if callable(unwrap):
            return any(b == RAD_FWHT64_BASIS or getattr(b, "is_hadamard", False) for b in unwrap().ortho_bases)
    return False


def _classify_transfer_edge_fwht_homomorphic(edge: Any) -> tuple[bool, str]:
    """Classify one ``TileTransferEdge`` for FWHT-64 wire homomorphism via ``codec_algebra``."""
    mk = str(getattr(edge, "monoid_kind", "c0_add")).strip().lower()
    gain_mode = str(getattr(edge, "scan_gain_mode", "scalar")).strip().lower()
    block_scalar = bool(getattr(edge, "is_block_scalar_gain", True)) and gain_mode not in (
        "diag", "diagonal", "per_channel", "vector", "matrix_wy", "matrix",
    )
    ok = is_homomorphic_for_monoid(OrthoWrap(RAD_FWHT64_BASIS, ATOM_WIRE_BF16), mk, block_scalar_gain=block_scalar)
    return (True, f"homomorphic:{mk}:block_scalar_gain={block_scalar}") if ok else (
        False, f"non_homomorphic:{mk}:block_scalar_gain={block_scalar}:scan_gain_mode={gain_mode}"
    )


def _plan_ortho_from_layer_specs(
    layer_specs: Sequence[Any], *, norm_basis: str, embed_weight_key: str | None,
    lm_head_weight_key: str | None, final_norm_weight_key: str | None,
    tile_transfer_edges: Sequence[Any], selected_layer_indices: Sequence[int] | None,
) -> OrthoAbsorptionPlan:
    eff_embed, eff_lm_head, eff_final_norm = embed_weight_key, lm_head_weight_key, final_norm_weight_key
    for spec in layer_specs:
        eff_embed = eff_embed if eff_embed is not None else _spec_attr(spec, "embed_weight_key")
        eff_lm_head = eff_lm_head if eff_lm_head is not None else _spec_attr(spec, "lm_head_weight_key")
        eff_final_norm = eff_final_norm if eff_final_norm is not None else _spec_attr(spec, "final_norm_weight_key")

    absorbed: list[AbsorbedLinearSpec] = []
    norm_wmap: dict[str, list[str]] = {}
    shared_groups: list[tuple[str, tuple[str, ...]]] = []
    rot_weights: list[str] = []
    rot_wset: set[str] = set()
    rot_biases: list[str] = []
    abs_norms: list[str] = []
    witnesses: list[EquivalenceWitness] = []
    seen_w: set[EquivalenceWitness] = set()

    def _add_w(wk: str) -> None:
        if wk not in rot_wset:
            rot_weights.append(wk)
            rot_wset.add(wk)

    def _add_ws(ws: Sequence[EquivalenceWitness]) -> None:
        for w in ws:
            if w not in seen_w:
                seen_w.add(w)
                witnesses.append(w)

    if eff_embed is not None:
        _add_w(eff_embed)

    runtime_elim = 0
    for idx, spec in enumerate(layer_specs):
        lname = str(_spec_attr(spec, "layer_name", f"layer_{idx}"))
        norm_k = _spec_attr(spec, "norm_weight_key")
        in_keys = tuple(_spec_attr(spec, "in_weight_keys", ()) or ())
        both_keys = tuple(_spec_attr(spec, "both_weight_keys", ()) or ())
        out_keys = tuple(_spec_attr(spec, "out_weight_keys", ()) or ())
        out_bkeys = tuple(_spec_attr(spec, "out_bias_keys", ()) or ())
        both_bkeys = tuple(_spec_attr(spec, "both_bias_keys", ()) or ())
        has_ar = bool(_spec_attr(spec, "has_tp_allreduce", True))
        gid = f"{lname}.norm" if norm_k is not None else None
        norm_cons: list[str] = []

        for side, wkeys, bkeys, elim_each in (
            ("in", in_keys, (), 1 if has_ar else 0),
            ("both", both_keys, both_bkeys, 2 if has_ar else 0),
            ("out", out_keys, out_bkeys, 1 if has_ar else 0),
        ):
            if not wkeys:
                continue
            has_n = (norm_k is not None) and (side != "out")
            _, rule, ws = _egraph_prove_ortho_absorption(has_norm=has_n, side=side)
            _add_ws(ws)
            for wi, wk in enumerate(wkeys):
                nid = f"{lname}:{wk}"
                bk = bkeys[wi] if wi < len(bkeys) else None
                absorbed.append(AbsorbedLinearSpec(
                    node_id=nid, weight_key=wk, side=side,
                    norm_node_id=gid if has_n else None, norm_weight_key=norm_k if has_n else None,
                    bias_key=bk, basis=norm_basis, gauge_group_id=gid if has_n else None,
                    eliminated_runtime_fwhts=elim_each, egraph_rule=rule,
                ))
                _add_w(wk)
                if has_n and norm_k is not None:
                    norm_wmap.setdefault(norm_k, []).append(wk)
                    norm_cons.append(nid)

        rot_biases.extend((*out_bkeys, *both_bkeys))
        if norm_k is not None:
            abs_norms.append(norm_k)
            if len(norm_cons) >= 2 and gid is not None:
                shared_groups.append((gid, tuple(norm_cons)))
        if has_ar:
            runtime_elim += 2

    if eff_lm_head is not None:
        _, _, ws_lm = _egraph_prove_ortho_absorption(has_norm=(eff_final_norm is not None), side="in")
        _add_ws(ws_lm)
        if eff_lm_head != eff_embed:
            _add_w(eff_lm_head)
        if eff_final_norm is not None:
            abs_norms.append(eff_final_norm)
            norm_wmap.setdefault(eff_final_norm, []).append(eff_lm_head)

    cands = sorted(
        ((i, str(_spec_attr(s, "layer_name", ""))) for i, s in enumerate(layer_specs) if _spec_attr(s, "layer_name", "")),
        key=lambda kv: len(kv[1]), reverse=True,
    )
    sel_set = set(selected_layer_indices) if selected_layer_indices is not None else set(range(len(layer_specs)))
    hom_edges: list[str] = []
    ref_edges: list[tuple[str, str]] = []
    for edge in tile_transfer_edges:
        hs = (getattr(edge, "edge_id", ""), getattr(edge, "hop_parent_id", ""))
        matched = next((i for i, ln in cands if any(h and ln in h for h in hs)), None)
        if not ((matched in sel_set) if matched is not None else bool(sel_set)):
            continue
        ok, reason = _classify_transfer_edge_fwht_homomorphic(edge)
        eid = str(getattr(edge, "edge_id", ""))
        (hom_edges.append(eid) if ok else ref_edges.append((eid, reason)))

    return OrthoAbsorptionPlan(
        basis=norm_basis, absorbed_linears=tuple(absorbed),
        norm_to_weights=tuple((nk, tuple(wks)) for nk, wks in norm_wmap.items()),
        shared_norm_gauge_groups=tuple(shared_groups), rotated_weight_keys=tuple(rot_weights),
        rotated_bias_keys=tuple(rot_biases), absorbed_norm_keys=tuple(abs_norms),
        embed_weight_key=eff_embed, lm_head_weight_key=eff_lm_head, final_norm_weight_key=eff_final_norm,
        homomorphic_edge_ids=tuple(hom_edges), refused_edge_ids=tuple(ref_edges),
        eliminated_runtime_fwhts=runtime_elim, layers_processed=len(layer_specs), witnesses=tuple(witnesses),
    )


def plan_ortho_weight_absorption(
    ir_graph: Any,
    *,
    basis: str = "hadamard64",
    embed_weight_key: str | None = None,
    lm_head_weight_key: str | None = None,
    final_norm_weight_key: str | None = None,
    tile_transfer_edges: Sequence[Any] = (),
    selected_layer_indices: Sequence[int] | None = None,
) -> OrthoAbsorptionPlan:
    """Pure hardware-free E-graph planner for offline FWHT-64 weight & RMSNorm absorption."""
    norm_basis = _norm_basis_tag(basis)
    if norm_basis != "fwht64":
        raise ValueError(f"plan_ortho_weight_absorption supports 'hadamard64'/'fwht64' basis, got {basis!r}")
    if not hasattr(ir_graph, "nodes"):
        if isinstance(ir_graph, Sequence) and not isinstance(ir_graph, (str, bytes)):
            return _plan_ortho_from_layer_specs(
                ir_graph, norm_basis=norm_basis, embed_weight_key=embed_weight_key,
                lm_head_weight_key=lm_head_weight_key, final_norm_weight_key=final_norm_weight_key,
                tile_transfer_edges=tile_transfer_edges, selected_layer_indices=selected_layer_indices,
            )
        raise TypeError(f"plan_ortho_weight_absorption expects MeshIRGraph or layer-spec sequence, got {type(ir_graph).__name__}")

    from .numerics_ir import (
        MG_BUF_WEIGHT, MG_OP_ACT_WIRE_CODEC, MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM,
        MG_OP_ELEMENTWISE, MG_OP_EMBEDDING, MG_OP_EP_RDMA_COMBINE, MG_OP_EP_RDMA_DISPATCH,
        MG_OP_GATE_UP_ACT, MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC,
        MG_OP_QUANT_MATERIALIZE, MG_OP_RMS_NORM, MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
        MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_WIRE_TO_WCODEC_ACT,
    )

    nodes: list[Any] = list(getattr(ir_graph, "nodes", ()) or ())
    _raw_vals = getattr(ir_graph, "values", None)
    val_map: Mapping[str, Any] = _raw_vals if isinstance(_raw_vals, Mapping) else {}
    node_ids = [_ir_node_id(nd, i) for i, nd in enumerate(nodes)]
    repr_kinds = frozenset({MG_OP_ACT_WIRE_CODEC, MG_OP_WIRE_TO_WCODEC_ACT, MG_OP_QUANT_MATERIALIZE})
    lin_kinds = frozenset({MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_GATE_UP_ACT, MG_OP_MOE_GROUPED_WCODEC})
    coll_kinds = frozenset({MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE})

    def _is_lin(nd: Any) -> bool:
        ad = getattr(nd, "attrs", None) or {}
        return int(getattr(nd, "kind", -1)) in lin_kinds or "contract" in ad or str(ad.get("op_kind", "")).strip().lower() in ("linear", "wcodec_linear", "gemm", "contract", "gate_up_act", "moe")

    def _is_norm(nd: Any) -> bool:
        ad = getattr(nd, "attrs", None) or {}
        return int(getattr(nd, "kind", -1)) == MG_OP_RMS_NORM or str(ad.get("op_kind", "")).strip().lower() in ("rms_norm", "rmsnorm")

    def _wkey(nd: Any) -> str | None:
        ad = getattr(nd, "attrs", None) or {}
        if isinstance(ad.get("weight_key"), str):
            return str(ad["weight_key"])
        inps = [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None]
        for nm in inps[1:]:
            v = val_map.get(nm)
            if v is not None and (str(getattr(getattr(v, "domain", None), "value", "")).lower() == "weight" or int(getattr(v, "buf_kind", -1)) == MG_BUF_WEIGHT):
                return nm
        return inps[1] if len(inps) >= 2 else None

    prod_idx: dict[str, int] = {}
    cons_idxs: dict[str, list[int]] = {}
    for i, nd in enumerate(nodes):
        for o in getattr(nd, "outputs", ()) or ():
            if o is not None:
                prod_idx[o] = i
        for x in getattr(nd, "inputs", ()) or ():
            if x is not None:
                cons_idxs.setdefault(x, []).append(i)

    # 1. H·H = I involutive pair detection via E-graph.
    repr_specs = {i: sp for i, nd in enumerate(nodes) if (sp := _extract_repr_convert_spec(nd, repr_kinds)) is not None}
    cancelled_pairs: list[tuple[str, str]] = []
    for ib, sb in repr_specs.items():
        inps_b = getattr(nodes[ib], "inputs", ()) or ()
        ia = prod_idx.get(inps_b[0]) if (inps_b and inps_b[0] is not None) else None
        if ia is not None and ia in repr_specs and ia != ib and _egraph_proves_fwht_involution(repr_specs[ia][0], repr_specs[ia][1], sb[0], sb[1]):
            cancelled_pairs.append((node_ids[ia], node_ids[ib]))

    lin_side: dict[int, str] = {}
    lin_norm_nid: dict[int, str | None] = {}
    lin_norm_wk: dict[int, str | None] = {}
    lin_gid: dict[int, str | None] = {}
    lin_elim: dict[int, int] = {}
    lin_rule: dict[int, str] = {}
    witnesses: list[EquivalenceWitness] = []
    seen_w: set[EquivalenceWitness] = set()
    shared_groups: list[tuple[str, tuple[str, ...]]] = []
    norm_wmap: dict[str, list[str]] = {}
    abs_norms: list[str] = []
    abs_norm_set: set[str] = set()
    norm_idxs: set[int] = set()

    def _add_ws(ws: Sequence[EquivalenceWitness]) -> None:
        for w in ws:
            if w not in seen_w:
                seen_w.add(w)
                witnesses.append(w)

    def _mside(old: str | None, new: str) -> str:
        return new if (old is None or old == new) else "both"

    # 2. RMSNorm -> Linear(W) gauge groups (direct or via FWHT64 convert).
    for i, nd in enumerate(nodes):
        outs = getattr(nd, "outputs", ()) or ()
        if not _is_norm(nd) or not outs or outs[0] is None:
            continue
        ad = getattr(nd, "attrs", None) or {}
        inps = [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None]
        nwk = str(ad["norm_weight_key"]) if isinstance(ad.get("norm_weight_key"), str) else (inps[1] if len(inps) >= 2 else None)
        lcons: list[int] = []
        for ci in cons_idxs.get(outs[0], ()):
            if ci == i:
                continue
            if _is_lin(nodes[ci]):
                lcons.append(ci)
            elif ci in repr_specs and repr_specs[ci][1] == "fwht64":
                couts = getattr(nodes[ci], "outputs", ()) or ()
                if couts and couts[0] is not None:
                    lcons.extend(cj for cj in cons_idxs.get(couts[0], ()) if _is_lin(nodes[cj]))
        if not lcons:
            continue
        ok, rule, ws = _egraph_prove_ortho_absorption(has_norm=True, side="in")
        if not ok:
            continue
        _add_ws(ws)
        norm_idxs.add(i)
        nid = node_ids[i]
        for ci in lcons:
            lin_side[ci] = _mside(lin_side.get(ci), "in")
            lin_norm_nid[ci], lin_norm_wk[ci], lin_gid[ci] = nid, nwk, nid
            lin_elim[ci] = lin_elim.get(ci, 0) + 1
            lin_rule[ci] = rule
            wk = _wkey(nodes[ci])
            if nwk is not None and wk is not None and wk not in norm_wmap.setdefault(nwk, []):
                norm_wmap[nwk].append(wk)
        if nwk is not None and nwk not in abs_norm_set:
            abs_norms.append(nwk)
            abs_norm_set.add(nwk)
        if len(lcons) >= 2:
            shared_groups.append((nid, tuple(node_ids[ci] for ci in lcons)))

    # 3. OrthoWrap(FWHT64) -> Linear(W) and Linear(W) -> FWHT64 / residual stream.
    for i, nd in enumerate(nodes):
        if not _is_lin(nd):
            continue
        inps = [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None]
        outs = [nm for nm in (getattr(nd, "outputs", ()) or ()) if nm is not None]
        ad = getattr(nd, "attrs", None) or {}
        if inps and i not in lin_side:
            pi = prod_idx.get(inps[0])
            if (pi is not None and pi in repr_specs and repr_specs[pi][1] == "fwht64") or _value_carries_fwht64(val_map.get(inps[0])) or _norm_basis_tag(ad.get("in_basis", ad.get("ortho_wrap", ""))) == "fwht64":
                ok, rule, ws = _egraph_prove_ortho_absorption(has_norm=False, side="in")
                if ok:
                    _add_ws(ws)
                    lin_side[i], lin_elim[i], lin_rule[i] = "in", lin_elim.get(i, 0) + 1, rule
        if outs:
            feeds_had = _norm_basis_tag(ad.get("out_basis", "")) == "fwht64"
            for ci in cons_idxs.get(outs[0], ()):
                if feeds_had:
                    break
                if (ci in repr_specs and repr_specs[ci][1] == "fwht64") or ci in norm_idxs:
                    feeds_had = True
                else:
                    cn = nodes[ci]
                    ck, cok = int(getattr(cn, "kind", -1)), str((getattr(cn, "attrs", None) or {}).get("op_kind", "")).strip().lower()
                    if ck in (MG_OP_ELEMENTWISE, MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM) or cok in ("add", "c0_add", "residual_add", "transfer"):
                        if any(cj in norm_idxs for co in (getattr(cn, "outputs", ()) or ()) if co is not None for cj in cons_idxs.get(co, ())):
                            feeds_had = True
            if feeds_had:
                ns = _mside(lin_side.get(i), "out")
                ok, rule, ws = _egraph_prove_ortho_absorption(has_norm=(lin_norm_wk.get(i) is not None), side=ns)
                if ok:
                    _add_ws(ws)
                    lin_side[i], lin_elim[i], lin_rule[i] = ns, lin_elim.get(i, 0) + 1, rule

    # 4. Boundary embedding / LM-head & ordered spec emission.
    eff_embed, eff_lm_head, eff_final_norm = embed_weight_key, lm_head_weight_key, final_norm_weight_key
    lm_idx: int | None = None
    for i, nd in enumerate(nodes):
        ad = getattr(nd, "attrs", None) or {}
        okind = str(ad.get("op_kind", "")).strip().lower()
        if eff_embed is None and (int(getattr(nd, "kind", -1)) == MG_OP_EMBEDDING or okind == "embedding"):
            eff_embed = _wkey(nd)
        if eff_lm_head is None and _is_lin(nd) and ("lm_head" in node_ids[i].lower() or bool(ad.get("is_lm_head", False))):
            eff_lm_head, lm_idx = _wkey(nd), i
            eff_final_norm = eff_final_norm if eff_final_norm is not None else lin_norm_wk.get(i)

    absorbed_specs: list[AbsorbedLinearSpec] = []
    rot_weights: list[str] = [eff_embed] if eff_embed is not None else []
    rot_wset: set[str] = set(rot_weights)
    rot_biases: list[str] = []
    for i in sorted(lin_side.keys()):
        if i == lm_idx:
            continue
        nd = nodes[i]
        wk = _wkey(nd)
        if wk is None:
            continue
        side = lin_side[i]
        ad = getattr(nd, "attrs", None) or {}
        inps = [nm for nm in (getattr(nd, "inputs", ()) or ()) if nm is not None]
        bk = (str(ad["bias_key"]) if isinstance(ad.get("bias_key"), str) else (inps[2] if len(inps) >= 3 else None)) if side in ("out", "both") else None
        absorbed_specs.append(AbsorbedLinearSpec(
            node_id=node_ids[i], weight_key=wk, side=side, norm_node_id=lin_norm_nid.get(i),
            norm_weight_key=lin_norm_wk.get(i), bias_key=bk, basis=norm_basis,
            gauge_group_id=lin_gid.get(i), eliminated_runtime_fwhts=lin_elim.get(i, 1),
            egraph_rule=lin_rule.get(i, "egraph:absorb_fwht64:linear"),
        ))
        if wk not in rot_wset:
            rot_weights.append(wk)
            rot_wset.add(wk)
        if bk is not None:
            rot_biases.append(bk)
    if eff_lm_head is not None and eff_lm_head not in rot_wset:
        rot_weights.append(eff_lm_head)

    hom_edges: list[str] = []
    ref_edges: list[tuple[str, str]] = []
    for i, nd in enumerate(nodes):
        ad = getattr(nd, "attrs", None) or {}
        okind = str(ad.get("op_kind", "")).strip().lower()
        if not (int(getattr(nd, "kind", -1)) in coll_kinds or ad.get("collective") or ad.get("transfer_edge") or okind in _COLL_KIND_ALIASES or okind == "transfer"):
            continue
        mk = str(ad.get("monoid_kind", ad.get("monoid", "c0_add"))).strip().lower()
        ok, _ = _fold_monoid_is_fwht_homomorphic(ENode("fold_monoid", (), (("monoid_kind", mk),)))
        (hom_edges.append(node_ids[i]) if ok else ref_edges.append((node_ids[i], f"non_homomorphic:{mk}")))
    for edge in tile_transfer_edges:
        ok, reason = _classify_transfer_edge_fwht_homomorphic(edge)
        eid = str(getattr(edge, "edge_id", ""))
        (hom_edges.append(eid) if ok else ref_edges.append((eid, reason)))

    return OrthoAbsorptionPlan(
        basis=norm_basis, absorbed_linears=tuple(absorbed_specs),
        norm_to_weights=tuple((nk, tuple(wks)) for nk, wks in norm_wmap.items()),
        shared_norm_gauge_groups=tuple(shared_groups), rotated_weight_keys=tuple(rot_weights),
        rotated_bias_keys=tuple(rot_biases), absorbed_norm_keys=tuple(abs_norms),
        embed_weight_key=eff_embed, lm_head_weight_key=eff_lm_head, final_norm_weight_key=eff_final_norm,
        cancelled_ortho_pairs=tuple(cancelled_pairs), homomorphic_edge_ids=tuple(hom_edges),
        refused_edge_ids=tuple(ref_edges),
        eliminated_runtime_fwhts=2 * len(cancelled_pairs) + sum(sp.eliminated_runtime_fwhts for sp in absorbed_specs),
        layers_processed=max(len(norm_idxs), len(absorbed_specs)), witnesses=tuple(witnesses),
    )
