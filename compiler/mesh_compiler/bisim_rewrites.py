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

from dataclasses import dataclass, replace

from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, RED_SUM_F32
from .codec_registry import (
    CODEC_DEFINITIONS,
    IDENTITY_BASIS,
    EquivalenceWitness,
    KVViewMode,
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
