# SPDX-License-Identifier: Apache-2.0
"""Exact frontier search over a coarse SSA graph on a device mesh.

Weights and workspace are per-operator resident allocations. weight_bytes and
kv_bytes_per_token describe the unpartitioned weight and BF16 KV storage.
flops_per_token counts active work (including selected experts). B denotes the
active token rows; other symbolic extents can be supplied in shape_bindings.
The objective is predicted latency under the mesh roofline and P1 link model.

The search is exponential in frontier width in the worst case. A label retains
the availability of every live value and effect resource: makespan alone is
insufficient for dominance at a fork. P4's forward rewrites need only the
producer types and whether an output is consumed, so a transition normalizes
the next operator before its cost or its boundary type enters the frontier.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass, field, replace
from itertools import product
from math import ceil, isfinite, prod
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from .bisim_rewrites import (
    EGraph,
    ENode,
    ExtractedExpr,
    FabricCodecCostModel,
    run_weak_bisim_rewrites,
)
from .cluster_solver import (
    AxisAssignment,
    QualityBudgetContract,
    RuntimeCapabilityMatrix,
)
from .codec_algebra import ATOM_FP4_E2M1, CodecExpr, DiagonalGauge
from .codec_registry import (
    CODEC_DEFINITIONS,
    CollectiveEffect,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    NoFeasiblePlanError,
    effects_conflict,
)
from .hardware_model import (
    ClusterGraph,
    CrossingLinkSummary,
    CrossingSpec,
    CrossingTransportPlan,
    DmaDriverCaps,
    NodeArch,
    TilePlan,
    TransportProfile,
    extract_link_summary_from_cluster,
    resolve_transport_profile,
    solve_graph_transport_plan,
    solve_tile_plan,
    verify_crossing_plan,
)
from .placement_ir import (
    AdjointCollectiveDecomposition,
    CollectiveKind,
    CollectivePlan,
    DeviceMesh,
    PlacementSpec,
    PlacementTypeError,
    ReductionState,
    ReshardMorphism,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
    adjoint_collective_plan,
    type_check_graph,
)
from .placement_ir import (
    OpAlgebraicKind as Op,
)
from .push_mode_solver import HardwareProfile, _attention_cost
from .tile_monoid_ir import TileTransferGraph, adjoint_tile_transfer_graph
from .vram_capacity import WorkloadRegime, ipc_peer_workspace

if TYPE_CHECKING:
    from .graph_lowering_dp import SolvedTileGraph
    from .magnitude_ir import AlgIR, CodedIR, EdgeTimingDual

Strata = tuple[tuple[str, int, TypedLayerGraph], ...]
Edges = dict[tuple[str, str], tuple[ReshardMorphism, ...]]
_CONCRETE = ReductionState.concrete()
_REPL = PlacementSpec.replicated()
_ROUTED = ("mesh_ipc_p2p", "metal_rdma_ep")


@dataclass(frozen=True)
class SolvedIRGraph:
    input_graph: TypedLayerGraph | Strata
    lowered_graph: TypedLayerGraph
    edge_morphisms: Edges
    concurrent_groups: tuple[tuple[str, ...], ...]
    critical_path_ms: float
    peak_vram_bytes: int
    total_kl: float
    applied_bisim_rules: tuple[str, ...]
    witnesses: tuple[EquivalenceWitness, ...]
    search_states_explored: int
    pruned_states: int


def _ordered(graph):
    producers = set(graph.input_types)
    names = set()
    for n in graph.nodes:
        if n.output in producers or n.name in names:
            raise PlacementTypeError(f"Duplicate SSA definition or node name: {n.name}")
        producers.add(n.output)
        names.add(n.name)
    pending = list(graph.nodes)
    available = set(graph.input_types)
    while pending:
        for i, n in enumerate(pending):
            if available.issuperset(n.inputs):
                yield n
                available.add(n.output)
                pending.pop(i)
                break
        else:
            raise PlacementTypeError(f"Undefined operand or cycle at {pending[0].name}")
    if not available.issuperset(graph.outputs):
        raise PlacementTypeError("Undefined graph output")


def _identity(name: str, src: str, dst: str, typ: TensorType) -> TypedIRNode:
    return TypedIRNode(
        name,
        Op.ROW_LOCAL_NONLINEAR,
        (src,),
        dst,
        (typ,),
        typ,
        allow_partial_input=typ.reduction.is_partial,
        attrs={"elementwise_op": "identity"},
    )


def _prepare(graph, prefix, barrier):
    nodes = tuple(_ordered(graph))
    inputs = {prefix + k: t for k, t in graph.input_types.items()}
    types = graph.input_types | {n.output: n.out_type for n in nodes}
    used = {v for n in nodes for v in n.inputs}
    outputs = graph.outputs or tuple(n.output for n in nodes if n.output not in used)
    taken = set(types) | {n.name for n in nodes}

    def fresh(name):
        while name in taken:
            name += "_"
        taken.add(name)
        return prefix + name

    # Public results retain their declared types, including observable
    # intermediate results. Internal consumers still see the uncoerced value.
    values = {v: prefix + v for v in types}
    for v in outputs:
        if v not in graph.input_types:
            values[v] = fresh(v + ".internal")
    bindings = {}
    for n in nodes:
        for symbol, extent in n.attrs.get("shape_bindings", {}).items():
            if symbol in bindings and bindings[symbol] != extent:
                raise PlacementTypeError(f"Inconsistent extent for {symbol}")
            bindings[symbol] = extent
    steps = []
    for n in nodes:
        if not n.in_types:
            n = replace(n, in_types=tuple(types[v] for v in n.inputs))
        attrs = dict(n.attrs)
        effect = attrs.get("effects", attrs.get("effect_spec"))
        if effect is not None:
            attrs["effects"] = replace(
                effect,
                **{
                    field: tuple(values.get(v, v) for v in getattr(effect, field))
                    for field in ("reads", "writes", "mutates")
                },
            )
        n = replace(n, attrs=attrs)
        if len(n.inputs) != len(n.in_types):
            raise PlacementTypeError(f"Operand arity mismatch on {n.name}")
        steps.append(
            (
                replace(
                    n,
                    name=prefix + n.name,
                    inputs=tuple(values[v] for v in n.inputs),
                    output=values[n.output],
                ),
                False,
            )
        )
    for v in dict.fromkeys(outputs):
        if v not in graph.input_types:
            steps.append(
                (_identity(fresh(v + ".return"), values[v], prefix + v, types[v]), True)
            )
    if barrier and outputs:
        v = outputs[-1]
        name = fresh("stratum.end")
        end = _identity(name, prefix + v, name, types[v])
        steps.append(
            (
                replace(
                    end,
                    attrs={**end.attrs, "effects": EffectSpec(fence_scope="GLOBAL")},
                ),
                True,
            )
        )
    if bindings:
        steps = [
            (replace(n, attrs={**n.attrs, "shape_bindings": bindings}), fixed)
            for n, fixed in steps
        ]
    return inputs, steps, tuple(prefix + v for v in outputs), fresh


def _partition(axes, roles):
    """Assign each physical axis independently to one role or to replication."""
    for assignment in product((None, *roles), repeat=len(axes)):
        yield {
            role: tuple(a for a, r in zip(axes, assignment) if r == role)
            for role in roles
        }


def _placement(parts):
    return PlacementSpec(tuple((dim, axes) for dim, axes in parts if axes))


def _extent(dim, regime, attrs):
    if isinstance(dim, int):
        return dim
    if dim in attrs.get("shape_bindings", {}):
        return attrs["shape_bindings"][dim]
    if dim in ("B", "M", "tokens"):
        return regime.batch_seqs * regime.query_tokens_per_seq
    raise PlacementTypeError(f"Unbound tensor dimension {dim!r}")


def _has_batch(t):
    return len(t.shape) > 1 or t.shape[:1] in (("B",), ("M",), ("tokens",))


def _fits(t, mesh, regime, attrs):
    if len(dict(t.placement.dim_map)) != len(t.placement.dim_map):
        return False
    for dim, axes in t.placement.dim_map:
        if isinstance(dim, int):
            if not -len(t.shape) <= dim < len(t.shape):
                return False
            # Token batches can be ragged. Feature partitions are equal-width.
            if dim == 0 and _has_batch(t):
                continue
            if _extent(t.shape[dim], regime, attrs) % mesh.group_size(axes):
                return False
    return True


def _typed(
    t: TensorType, p: PlacementSpec, r: ReductionState = _CONCRETE
) -> TensorType:
    return replace(t, placement=p, reduction=r)


@dataclass(frozen=True)
class _Choice:
    inputs: tuple[PlacementSpec, ...]
    output: PlacementSpec
    reduction: ReductionState = _CONCRETE
    input_red: ReductionState = _CONCRETE
    dp: tuple[str, ...] = ()
    tp: tuple[str, ...] = ()
    ep: tuple[str, ...] = ()
    backend: str = "none"
    kv: str = "bf16"


def _kv_codecs(n, q):
    shared = n.attrs.get("kv_view", n.out_type.kv_view) is not None
    global_kv = n.attrs.get("is_global", shared)
    floor = q.min_global_kv_snr_db if global_kv else q.min_sliding_kv_snr_db
    for name, c in CODEC_DEFINITIONS.items():
        if name != "bf16" and c.family != "kv_cache":
            continue
        # The registry distinguishes shared-payload and independent K/V layouts
        # by their canonical prefixes. FP8 and raw BF16 support either view.
        if name.startswith("keqv_") and not shared:
            continue
        if name.startswith("sw_") and (
            shared or not n.attrs.get("independent_kv", True)
        ):
            continue
        if c.snr_db >= floor:
            yield name


def _choices(n, axes, mesh, caps, quality):
    k, arity = n.op_kind, len(n.inputs)
    rank = len(n.out_type.shape)
    if k == Op.ATTENTION_BLOCK:
        spec = n.attrs["attention_spec"]
        for parts in _partition(axes, ("head",)):
            tp = parts["head"]
            if spec.n_q_heads >= mesh.group_size(tp) and (
                "attention_tp_axes" not in n.attrs or tp == n.attrs["attention_tp_axes"]
            ):
                yield _Choice(
                    (_REPL,) * arity, _REPL, ReductionState.partial_sum(*tp), tp=tp
                )
    elif k in (Op.CONTRACTION, Op.PAGED_ATTENTION):
        roles = ("batch", "column", "row") if k == Op.CONTRACTION else ("batch", "head")
        for parts in _partition(axes, roles):
            dp = parts["batch"]
            p = PlacementSpec.shard(0, *dp)
            if dp and not all(_has_batch(t) for t in (n.out_type, *n.in_types)):
                continue
            if k == Op.PAGED_ATTENTION:
                tp = parts["head"]
                dim = n.attrs.get("head_dim_index", 1)
                h = _placement(((0, dp), (dim, tp)))
                ins = tuple(h if len(t.shape) == rank else p for t in n.in_types)
                heads = n.attrs.get("num_kv_heads")
                if heads is not None and heads % mesh.group_size(tp):
                    continue
                for kv in _kv_codecs(n, quality):
                    yield _Choice(ins, h, dp=dp, tp=tp, kv=kv)
            else:
                dim = n.attrs.get("output_feature_dim", max(0, rank - 1))
                col, row = parts["column"], parts["row"]
                if col and dim == 0 and _has_batch(n.out_type):
                    continue
                if row and (
                    not arity
                    or any(
                        _has_batch(t)
                        and n.attrs.get("input_contract_dim", len(t.shape) - 1) == 0
                        for t in n.in_types
                    )
                ):
                    continue
                out = _placement(((0, dp), (dim, col)))
                ins = tuple(
                    _placement(
                        (
                            (0, dp),
                            (n.attrs.get("input_contract_dim", len(t.shape) - 1), row),
                        )
                    )
                    for t in n.in_types
                )
                yield _Choice(
                    ins, out, ReductionState.partial_sum(*row), dp=dp, tp=col + row
                )
    elif k == Op.MOE_BLOCK:
        for roles in _partition(axes, ("batch", "expert")):
            outer, ep = roles.values()
            if mesh.group_size(ep) > n.attrs.get("num_experts", float("inf")):
                continue
            dp = tuple(a for a in axes if a in (*outer, *ep))
            assign = AxisAssignment("", (), ep, (), dp)
            p = PlacementSpec.shard(0, *outer)
            for backend in caps.backends(assign, mesh):
                if backend in _ROUTED:
                    if not arity:
                        continue
                    routed = _placement(((0, outer), ("expert", ep)))
                    yield _Choice(
                        (routed,) * arity, routed, dp=dp, ep=ep, backend=backend
                    )
                else:
                    yield _Choice(
                        (p,) * arity,
                        p,
                        ReductionState.partial_sum(*ep),
                        dp=outer,
                        ep=ep,
                        backend=backend,
                    )
    elif k in (Op.RESIDUAL_ADD, Op.ROW_LOCAL_NONLINEAR, Op.ROW_REDUCE_NONLINEAR):
        dims = tuple(range(rank - (k == Op.ROW_REDUCE_NONLINEAR)))
        roles = (*dims, "sum") if k == Op.RESIDUAL_ADD else dims
        for parts in _partition(axes, roles):
            red = ReductionState.partial_sum(*parts.pop("sum", ()))
            p = _placement(parts.items())
            yield _Choice((p,) * arity, p, red, red, dp=p.axes_for(0))
    elif k in (Op.KV_STORE_SEAL, Op.RANK_ZERO_INJECT):
        yield _Choice(
            tuple(t.placement for t in n.in_types),
            n.out_type.placement,
            n.out_type.reduction,
        )
    else:
        raise PlacementTypeError(f"Unknown algebra {k!r}")


def _ceil_div(x, y):
    return (x + y - 1) // y


def _sizes(n, choice, mesh, regime, quality, gathered_batch, resident_ep_axes):
    a = n.attrs
    tp, ep = mesh.group_size(choice.tp), mesh.group_size(choice.ep)
    share = mesh.max_share_for_axes
    tp_share = share(choice.tp)
    seqs = ceil(regime.batch_seqs * share(choice.dp))
    rows = seqs * regime.query_tokens_per_seq
    full_weights = a.get("weight_bytes", 0)
    weights = ceil(full_weights * share(choice.ep + choice.tp))
    work = a.get("workspace_bytes", 0)
    hw = mesh.hardware_profile
    if n.op_kind == Op.ATTENTION_BLOCK:
        spec = a["attention_spec"]
        if hw is None:
            hw = HardwareProfile.from_node_arch(
                mesh.rank_node_arch(0),
                topology=mesh.topology,
                fabric=mesh.interconnect_fabric,
            )
        kv_share = tp_share if spec.n_kv_heads % tp == 0 else 1.0
        # Each sequence reads its own KV history. M is the number of query rows.
        weights, kv, us, full_weights = _attention_cost(
            spec,
            rows,
            regime.ctx_len,
            hw,
            tp_share,
            kv_share,
            sequences=seqs,
            shared_prefix_frac=regime.shared_prefix_frac,
        )
        if resident_ep_axes is not None:
            weights = full_weights
        return ceil(weights) + ceil(kv) + work, 0.0, us / 1000, ceil(weights)
    active_weights = weights
    flops = a.get("flops_per_token", 0) * rows * tp_share
    if n.op_kind == Op.MOE_BLOCK:
        experts = a.get("num_experts")
        local_share = share(choice.ep)
        if experts is not None:
            local_experts = ceil(experts * local_share)
            local_share = local_experts / experts
            weights = _ceil_div(a.get("weight_bytes", 0) * local_experts, experts)
        if choice.backend in _ROUTED:
            outer = tuple(ax for ax in choice.dp if ax not in choice.ep)
            group_rows = (
                ceil(regime.batch_seqs * share(outer)) * regime.query_tokens_per_seq
            )
            width = prod(_extent(d, regime, a) for d in n.in_types[0].shape[1:])
            if choice.backend == "metal_rdma_ep":
                from .metal_ep_rdma import (
                    _compute_metal_arena_layout,
                    get_metal_wire_codec_spec,
                )

                metal_wire = a.get("combine_wire_codec", n.wire_codec)
                work += _compute_metal_arena_layout(
                    max_tokens=group_rows,
                    hidden_dim=width,
                    topk=n.top_k,
                    ep_size=ep,
                    spec=get_metal_wire_codec_spec(metal_wire),
                ).total_bytes
            else:
                disp_wire = a.get("dispatch_wire_codec", n.wire_codec)
                comb_wire = a.get("combine_wire_codec", n.wire_codec)
                work += ipc_peer_workspace(
                    rows,
                    ep,
                    comb_wire,
                    width,
                    n.top_k,
                    dispatch_wire_codec=disp_wire,
                ).total_bytes
        else:
            group_rows = rows
        fraction = (
            1 - (1 - n.top_k / experts) ** group_rows if experts is not None else 1.0
        )
        active_weights = weights * fraction
        compute_rows = group_rows if gathered_batch else group_rows * local_share
        flops = a.get("flops_per_token", 0) * compute_rows
    kv = traffic = kl = 0
    if n.op_kind == Op.PAGED_ATTENTION or a.get("kv_bytes_per_token", 0):
        kv_codec = a.get("kv_codec", n.out_type.storage_codec)
        c = CODEC_DEFINITIONS[kv_codec]
        window = min(a.get("sliding_window", regime.ctx_len), regime.ctx_len)
        shared = max(
            0,
            int(regime.ctx_len * regime.shared_prefix_frac) - (regime.ctx_len - window),
        )
        slots = shared + seqs * (window - shared + regime.query_tokens_per_seq)
        # Pack each local KV vector separately, including its final partial block.
        local_elements = ceil(a.get("kv_bytes_per_token", 0) * tp_share / 2)
        width = a.get("kv_head_dim")
        if width is None and len(n.out_type.shape) > 2:
            width = _extent(n.out_type.shape[-1], regime, a)
        width = width or max(1, local_elements)
        vectors, tail = divmod(local_elements, width)
        blocks = vectors * _ceil_div(width, c.block_elems) + _ceil_div(
            tail, c.block_elems
        )
        slot = blocks * c.block_bytes
        kv = slots * slot
        traffic = kv
        if c.basis != CODEC_DEFINITIONS["bf16"].basis:
            # P4 moves inverse transforms from every cache row to query/output rows.
            rotations = 2 * rows if a.get("ortho_cancelled") else seqs * window
            traffic += rotations * local_elements * 4
        global_kv = a.get("is_global", a.get("kv_view", n.out_type.kv_view) is not None)
        kl = c.kl_ref * (quality.w_global_kv if global_kv else quality.w_sliding_kv)
    bw = a.get("hbm_bw_gBps", hw.mem_bw_gbs if hw else mesh.hbm_bw_gBps)
    rate = mesh.peak_tflops_for(ExecCodomain.MPP_F16)
    if hw:
        compressed = a.get("weight_codec", "").startswith("nvfp4") or (
            a.get("weight_bytes_per_param", 2) < 1
        )
        rate = hw.nvfp4_tflops if compressed else hw.peak_tflops
        if n.op_kind == Op.PAGED_ATTENTION:
            rate = hw.sdpa_tflops
            if "flops_per_token" not in a:
                width = prod(_extent(d, regime, a) for d in n.out_type.shape[1:])
                flops = 4 * rows * window * width * tp_share
    rate = a.get("peak_tflops", rate)
    # Elementwise activation traffic is partitioned along every local tensor dim.
    elems = prod(_extent(d, regime, a) for d in n.out_type.shape)
    local_share = share(n.out_type.placement.all_sharded_axes())
    if n.op_kind in (Op.RESIDUAL_ADD, Op.ROW_LOCAL_NONLINEAR, Op.ROW_REDUCE_NONLINEAR):
        flops = (
            a.get("flops_per_token", 0)
            * regime.batch_seqs
            * regime.query_tokens_per_seq
            * local_share
        )
    activation = a.get("activation_bytes_per_token")
    if activation is None:
        activation = (
            0
            if a.get("elementwise_op") == "identity"
            else (2 * ceil(elems * local_share))
        )
    else:
        activation *= regime.batch_seqs * regime.query_tokens_per_seq * local_share
    if hw:
        active_weights /= hw.weight_bw_eff
        traffic /= hw.kv_bw_eff
    ms = (
        max((active_weights + traffic + activation) / (bw * 1e6), flops / (rate * 1e9))
        + a.get("launch_us", 0) / 1000
    )
    if resident_ep_axes is not None and n.op_kind != Op.MOE_BLOCK:
        weights = full_weights
    return weights + kv + work, kl, ms, weights


@dataclass
class _Block:
    nodes: tuple[TypedIRNode, ...]
    paths: Edges
    rules: tuple[str, ...]
    witnesses: tuple[EquivalenceWitness, ...]
    vram: int
    kl: float
    times: tuple[float, ...]
    edge_costs: dict[
        tuple[str, str], tuple[tuple[tuple[str, ...], str, float, str], ...]
    ]
    bf16_partial: bool


def _moe_regime_accepts_nvfp4(n, c, mesh, regime):
    if "regime_accepts_nvfp4" in n.attrs:
        return bool(n.attrs["regime_accepts_nvfp4"])
    min_m = n.attrs.get("nvfp4_dispatch_min_m_post")
    if min_m is None:
        return True
    outer = tuple(ax for ax in c.dp if ax not in c.ep)
    group_rows = (
        ceil(regime.batch_seqs * mesh.max_share_for_axes(outer))
        * regime.query_tokens_per_seq
    )
    return group_rows > int(min_m)


_DEFAULT_NVFP4_COMMUTE_CODEC: CodecExpr = DiagonalGauge(ATOM_FP4_E2M1)


def decide_nvfp4_commutation_with_egraph(
    fabric: Any,
    *,
    num_tokens: int,
    hidden_dim: int,
    top_k: int = 1,
    ep_axis: str | None = None,
    nvfp4_codec_expr: CodecExpr | None = None,
    max_kl_budget: float | None = None,
    require_lyapunov_stable: bool = True,
    max_lyapunov_shift: float = 0.015,
) -> bool:
    """Decide ``ep_dispatch(quant_nvfp4(x))`` vs ``quant_nvfp4(ep_dispatch(x))`` via EGraph.

    Saturates ``weak_bisim`` commutation on a compact ``bisim_rewrites.EGraph``
    and extracts the lower-latency plan under ``FabricCodecCostModel`` while
    enforcing ``lyapunov_stable()`` and ``max_kl_budget``.
    """
    if num_tokens <= 0 or hidden_dim <= 0 or (hidden_dim % 16) != 0:
        return False
    eff_top_k = max(1, int(top_k))
    base_bytes = float(int(num_tokens) * int(hidden_dim) * 2)
    dispatch_bytes = float(int(num_tokens) * eff_top_k * int(hidden_dim) * 2)
    codec_expr = (
        nvfp4_codec_expr
        if nvfp4_codec_expr is not None
        else _DEFAULT_NVFP4_COMMUTE_CODEC
    )
    cost_model = FabricCodecCostModel(
        fabric=fabric,
        logical_bytes=dispatch_bytes,
        codec_exprs={"nvfp4": codec_expr},
        max_kl_budget=max_kl_budget,
        require_lyapunov_stable=require_lyapunov_stable,
        max_lyapunov_shift=max_lyapunov_shift,
    )
    eg = EGraph()
    x = eg.add(ENode("x"))
    disp_items: list[tuple[str, object]] = [("logical_bytes", dispatch_bytes)]
    if ep_axis is not None:
        disp_items.append(("axis", ep_axis))
    disp = eg.add(ENode("ep_dispatch", (x,), tuple(sorted(disp_items))))
    root = eg.add(ENode("quant_nvfp4", (disp,), (("logical_bytes", base_bytes),)))
    eg.saturate_weak_bisim(max_iters=4, rule_groups={"weak_bisim"})
    best_cost, best_tree, _ = eg.extract_with_model(root, cost_model)
    if not isfinite(best_cost):
        return False
    return (
        best_tree.op == "ep_dispatch"
        and len(best_tree.children) == 1
        and best_tree.children[0].op == "quant_nvfp4"
    )


def _will_commute_nvfp4(n, c, mesh, regime):
    if not c.ep and n.attrs.get("ep_dispatch") is not True:
        return False
    if n.attrs.get("ep_dispatch") is False:
        return False
    if n.attrs.get("input_quant_dtype") != "nvfp4":
        return False
    if not _moe_regime_accepts_nvfp4(n, c, mesh, regime):
        return False
    if bool(n.attrs.get("cross_row_input_op", False)):
        return False
    hidden_dim = 2048
    if n.in_types and n.in_types[0].shape:
        raw_h = n.in_types[0].shape[-1]
        if isinstance(raw_h, int):
            hidden_dim = raw_h
        else:
            with suppress(PlacementTypeError):
                hidden_dim = int(_extent(raw_h, regime, n.attrs))
    if hidden_dim <= 0 or (hidden_dim % 16) != 0:
        return False
    outer = tuple(ax for ax in c.dp if ax not in c.ep)
    group_rows = (
        ceil(regime.batch_seqs * mesh.max_share_for_axes(outer))
        * regime.query_tokens_per_seq
    )
    top_k = max(1, int(n.attrs.get("top_k", getattr(n, "top_k", 1)) or 1))
    ep_axis = c.ep[0] if len(c.ep) == 1 else None
    return decide_nvfp4_commutation_with_egraph(
        mesh,
        num_tokens=group_rows,
        hidden_dim=hidden_dim,
        top_k=top_k,
        ep_axis=ep_axis,
        nvfp4_codec_expr=n.attrs.get("nvfp4_codec_expr"),
        max_kl_budget=n.attrs.get("max_kl_budget"),
        require_lyapunov_stable=bool(n.attrs.get("require_lyapunov_stable", True)),
    )


def _block(
    n,
    c,
    wire,
    boundary,
    sources,
    mesh,
    regime,
    quality,
    ids,
    consumed,
    resident_ep_axes,
    combine_wire=None,
):
    eff_combine_wire = wire if combine_wire is None else combine_wire
    *operand_names, expert_output, combine_name, use_name = ids
    attrs = dict(n.attrs)
    attrs.update(tp_axes=c.tp, dp_axes=c.dp, ep_axes=c.ep, ep_backend=c.backend)
    if n.op_kind == Op.MOE_BLOCK:
        if not c.ep:
            attrs["ep_dispatch"] = False
        else:
            attrs.setdefault("ep_dispatch", True)
            if (
                "nvfp4_dispatch_min_m_post" in attrs
                and "regime_accepts_nvfp4" not in n.attrs
            ):
                attrs["regime_accepts_nvfp4"] = _moe_regime_accepts_nvfp4(
                    n, c, mesh, regime
                )
        attrs["dispatch_wire_codec"] = wire
        attrs["combine_wire_codec"] = eff_combine_wire
    if n.op_kind == Op.PAGED_ATTENTION:
        view = attrs.get("kv_view", n.out_type.kv_view)
        if view is not None:
            view.validate()
            if n.out_type.kv_view is not None and n.out_type.kv_view != view:
                raise PlacementTypeError("Inconsistent KV view")
            attrs["independent_kv"] = False
        attrs.update(
            kv_codec=c.kv,
            storage_codec=c.kv,
            kv_basis=CODEC_DEFINITIONS[c.kv].basis.kind.value,
        )
    ins = tuple(_typed(t, p, c.input_red) for t, p in zip(n.in_types, c.inputs))
    out = _typed(n.out_type, c.output, c.reduction)
    op = replace(
        n,
        in_types=ins,
        out_type=out,
        attrs=attrs,
        wire_codec=wire,
        allow_partial_input=c.input_red.is_partial,
        top_k=attrs.get("top_k", n.top_k),
    )
    if boundary or n.op_kind in (Op.KV_STORE_SEAL, Op.RANK_ZERO_INJECT):
        op = replace(
            op,
            in_types=n.in_types,
            out_type=n.out_type,
            allow_partial_input=n.allow_partial_input,
        )
    if not all(_fits(t, mesh, regime, attrs) for t in (*op.in_types, op.out_type)):
        raise PlacementTypeError("Uneven feature partition")
    env = {v: t for v, (t, _) in zip(n.inputs, sources)}
    nodes = []
    if c.backend in _ROUTED:
        # Sparse dispatch and combine have a token owner on every EP coordinate.
        # Materialize that ownership through P1 on both sides of the expert op.
        owners = PlacementSpec.shard(0, *c.dp)
        for i, (v, t) in enumerate(zip(n.inputs, n.in_types)):
            nodes.append(
                _identity(operand_names[i], v, operand_names[i], _typed(t, owners))
            )
        op = replace(op, inputs=tuple(k.output for k in nodes), output=expert_output)
        nodes.append(op)
        combine = _identity(
            combine_name, op.output, n.output, _typed(n.out_type, owners)
        )
        nodes.append(replace(combine, top_k=op.top_k, wire_codec=eff_combine_wire))
    else:
        nodes.append(op)
    graph = TypedLayerGraph(n.name, env, tuple(nodes))
    rules = witnesses = ()
    if (
        n.op_kind in (Op.PAGED_ATTENTION, Op.RESIDUAL_ADD, Op.MOE_BLOCK)
        or n.attrs.get("elementwise_op") == "softcap"
        or n.attrs.get("ep_dispatch") is True
    ):
        # This use stands for the known suffix of the DAG. It makes P4's
        # observability check identical to the one on the complete graph.
        proof_type = nodes[-1].out_type
        if n.op_kind == Op.PAGED_ATTENTION:
            # P4 reads the cache view from the type. A cache internal to the
            # attention op can carry the same view in its attrs.
            proof_type = replace(proof_type, kv_view=view)
            nodes = [replace(op, out_type=proof_type)]
        use = _identity(use_name, n.output, use_name, proof_type)
        with_uses = (*nodes, use) if consumed else tuple(nodes)
        result = run_weak_bisim_rewrites(replace(graph, nodes=with_uses), mesh)
        nodes = list(result.graph.nodes[:-1] if consumed else result.graph.nodes)
        if n.op_kind == Op.PAGED_ATTENTION and proof_type != op.out_type:
            nodes = [replace(nodes[0], out_type=op.out_type)]
        edges = {
            key: path
            for key, path in result.edge_morphisms.items()
            if key != (n.output, use.name + ":in0")
        }
        rules, witnesses = result.applied_rules, result.witnesses
        # P4 allocates rank-zero injections inside its graph's SSA namespace.
        # Move them into slots reserved against all names in the full graph.
        rename = {
            part.output: operand_names[i]
            for i, part in enumerate(nodes)
            if part.op_kind == Op.RANK_ZERO_INJECT
        }
        if rename:
            nodes = [
                replace(
                    part,
                    name=rename.get(part.name, part.name),
                    output=rename.get(part.output, part.output),
                    inputs=tuple(rename.get(v, v) for v in part.inputs),
                )
                for part in nodes
            ]
            edges = type_check_graph(replace(graph, nodes=tuple(nodes)), mesh)
    else:
        edges = type_check_graph(graph, mesh)
    types = dict(env)
    bf16_only = dict(zip(n.inputs, (restricted for _, restricted in sources)))
    costs = {}
    times = []
    vram = kl = 0
    metal = any(ax.domain == "tb5_rdma" for ax in mesh.axes)
    for i, part in enumerate(nodes):
        for j, v in enumerate(part.inputs):
            key = (v, f"{part.name}:in{j}")
            t = types[v]
            payload = prod(_extent(d, regime, attrs) for d in t.shape) * 2
            sharded = set(t.placement.all_sharded_axes())
            local = payload * mesh.max_share_for_axes(tuple(sharded))
            steps = []
            for morph in edges[key]:
                if morph.kind == CollectiveKind.ALL_GATHER:
                    sharded.difference_update(morph.axes)
                    local = payload * mesh.max_share_for_axes(tuple(sharded))
                if morph.kind == CollectiveKind.LOCAL_SLICE:
                    sharded.update(morph.axes)
                    local = payload * mesh.max_share_for_axes(tuple(sharded))
                    continue
                if bf16_only[v] and morph.wire_codec != "bf16":
                    raise PlacementTypeError("AG/RS partial requires BF16 discharge")
                event_ms = morph.estimate_comm_us(mesh, local) / 1000
                if not isfinite(event_ms):
                    raise PlacementTypeError(f"Unreachable collective on {morph.axes}")
                # P3's measured host launch time for a PyNccl AG/RS call.
                if not metal and (
                    (
                        c.backend == "ag_rs_bf16"
                        and morph.kind == CollectiveKind.ALL_GATHER
                    )
                    or (bf16_only[v] and morph.kind == CollectiveKind.REDUCE_SCATTER)
                ):
                    event_ms += 0.008
                routed = morph.kind in (
                    CollectiveKind.ALL_TO_ALL_DISPATCH,
                    CollectiveKind.ALL_TO_ALL_COMBINE,
                )
                engine = ""
                if any(mesh.axis(ax).domain == "tb5_rdma" for ax in morph.axes):
                    engine = "tb5_rdma"
                elif c.backend == "mesh_ipc_p2p" and routed:
                    engine = "ipc_p2p"
                owner = n.name if routed and c.backend in _ROUTED else ""
                steps.append((tuple(sorted(morph.axes)), engine, event_ms, owner))
                kl += quality.w_wire_comm * CODEC_DEFINITIONS[morph.wire_codec].kl_ref
                if morph.kind == CollectiveKind.REDUCE_SCATTER:
                    sharded.update(morph.axes)
                    local = payload * mesh.max_share_for_axes(tuple(sharded))
            costs[key] = tuple(steps)
        if part.name == n.name:
            gathered = c.backend == "ag_rs_bf16" and any(
                set(t.placement.axes_for(0)).intersection(c.ep) for t, _ in sources
            )
            mem, err, duration, weights = _sizes(
                part, c, mesh, regime, quality, gathered, resident_ep_axes
            )
            part_attrs = {**part.attrs, "resident_weight_bytes": weights}
            if resident_ep_axes is not None and weights:
                part_attrs["resident_weight_placement"] = (
                    PlacementSpec.shard("expert", *resident_ep_axes)
                    if part.op_kind == Op.MOE_BLOCK
                    else _REPL
                )
            part = replace(part, attrs=part_attrs)
            vram += mem
            kl += err
        else:
            duration = 0.0
        effect = part.attrs.get("effects", part.attrs.get("effect_spec"))
        if effect is None:
            engine = "default"
            if part.name == n.name and c.backend in _ROUTED:
                engine = "tb5_rdma" if c.backend == "metal_rdma_ep" else "ipc_p2p"
            elif part.op_kind in (
                Op.CONTRACTION,
                Op.ATTENTION_BLOCK,
                Op.PAGED_ATTENTION,
            ) or (metal and part.op_kind == Op.MOE_BLOCK):
                engine = "gpu_nax" if metal else "gpu_compute"
            effect = EffectSpec(engine=engine)
        group = part.attrs.get("comm_group")
        if group:
            effect = replace(
                effect,
                collective=CollectiveEffect(kind=part.op_kind.value, group_name=group),
            )
        elif c.ep and part.name == n.name and effect.collective is None:
            effect = replace(
                effect,
                collective=CollectiveEffect(
                    kind=c.backend, group_name=_axis_group(c.ep)
                ),
            )
        times.append(duration)
        nodes[i] = replace(part, attrs={**part.attrs, "effects": effect})
        types[part.output] = part.out_type
        bf16_only[part.output] = part.out_type.reduction.is_partial and (
            c.backend == "ag_rs_bf16"
            or any(
                t.reduction.is_partial and bf16_only[v]
                for v, t in zip(part.inputs, part.in_types)
            )
        )
    return _Block(
        tuple(nodes),
        edges,
        rules,
        witnesses,
        vram,
        kl,
        tuple(times),
        costs,
        bf16_only[n.output],
    )


def _axis_group(axes):
    return "mesh:" + repr(tuple(sorted(axes)))


@dataclass
class _Label:
    live: dict[str, tuple[TensorType, bool, float]] = field(default_factory=dict)
    clocks: dict = field(default_factory=dict)
    critical: float = 0.0
    vram: int = 0
    kl: float = 0.0
    parent: _Label | None = None
    block: _Block | None = None
    intervals: tuple[tuple[str, float, float], ...] = ()
    transfers: tuple[tuple[str, float, float], ...] = ()


def _communicator_ready(clocks, comm):
    return max(
        (
            end
            for other, end in clocks.items()
            if isinstance(other, CollectiveEffect)
            and effects_conflict(
                EffectSpec(collective=other), EffectSpec(collective=comm)
            )
        ),
        default=0.0,
    )


def _advance(prev, block, output, live_after, effect_names):
    clocks = prev.clocks.copy()
    live = prev.live.copy()
    critical = prev.critical
    intervals = []
    transfers = []
    floor = clocks.get(("fence",), 0.0)
    for n, duration in zip(block.nodes, block.times):
        ready = floor
        for i, v in enumerate(n.inputs):
            end = max(floor, live[v][2], clocks.get(("write", v), 0.0))
            for axes, engine, ms, owner in block.edge_costs[v, f"{n.name}:in{i}"]:
                # Disjoint logical collective channels use independent VirtualChannels
                # on the same rank group (eliminating false head-of-line serialization).
                vc_group = (
                    f"{_axis_group(axes)}#vc:{owner}"
                    if owner
                    else _axis_group(axes)
                )
                comm = CollectiveEffect(kind="collective", group_name=vc_group)
                start = max(
                    end,
                    _communicator_ready(clocks, comm),
                    clocks.get(("engine", engine), 0.0),
                )
                end = start + ms
                if owner:
                    transfers.append((owner, start, end))
                clocks[comm] = end
                if engine:
                    clocks["engine", engine] = end
            ready = max(ready, end)
        e = n.attrs["effects"]
        reads = set(e.reads) | (set(n.inputs) & effect_names)
        writes = {*e.mutates, *e.writes} | ({n.output} & effect_names)
        wait = [("write", v) for v in reads | writes]
        wait.extend(("read", v) for v in writes)
        advance = [("write", v) for v in writes]
        if e.engine not in ("", "default"):
            engine = ("engine", e.engine)
            wait.append(engine)
            advance.append(engine)
        if e.collective:
            ready = max(ready, _communicator_ready(clocks, e.collective))
            advance.append(e.collective)
        if (e.fence_scope or "NONE").upper() != "NONE":
            ready = max(ready, critical)
            advance.append(("fence",))
        start = max([ready, *(clocks.get(k, 0.0) for k in wait)])
        finish = start + duration
        for key in advance:
            clocks[key] = finish
        for v in reads - writes:
            key = ("read", v)
            clocks[key] = max(clocks.get(key, 0.0), finish)
        critical = max(critical, finish)
        floor = clocks.get(("fence",), 0.0)
        intervals.append((n.name, start, finish))
        live[n.output] = (n.out_type, n.output == output and block.bf16_partial, finish)
    return _Label(
        {v: live[v] for v in live_after},
        clocks,
        critical,
        prev.vram + block.vram,
        prev.kl + block.kl,
        prev,
        block,
        tuple(intervals),
        tuple(transfers),
    )


def _dominates(a: _Label, b: _Label) -> bool:
    return (
        a.critical <= b.critical
        and a.vram <= b.vram
        and a.kl <= b.kl
        and all(a.live[k][2] <= v[2] for k, v in b.live.items())
        and all(v <= b.clocks.get(k, 0.0) for k, v in a.clocks.items())
    )


def _overlap(intervals):
    # Maximal simultaneous sets of positive-duration operators in the ASAP schedule.
    groups = set()
    for start in sorted({s for _, s, f in intervals if s < f}):
        active = tuple(dict.fromkeys(n for n, s, f in intervals if s <= start < f))
        if len(active) > 1:
            groups.add(active)
    return tuple(sorted(g for g in groups if not any(set(g) < set(h) for h in groups)))


def solve_ir_graph(
    graph: TypedLayerGraph | Strata,
    mesh: DeviceMesh,
    regime: WorkloadRegime,
    capabilities: RuntimeCapabilityMatrix,
    quality_contract: QualityBudgetContract,
    vram_budget_bytes: int,
    *,
    resident_ep_axes: tuple[str, ...] | None = None,
) -> SolvedIRGraph:
    """Minimize rewritten DAG makespan, breaking ties by resident HBM then KL.

    Strata are sequential invocations with distinct resident weights. Each
    occurrence is optimized under the same joint capacity and quality budget.
    Inputs and observable outputs are ABI boundaries. DP uses ragged batches.
    """
    if (
        regime.batch_seqs < 1
        or regime.query_tokens_per_seq < 1
        or regime.ctx_len < 0
        or not 0 <= regime.shared_prefix_frac <= 1
    ):
        raise ValueError("Invalid workload dimensions")
    if (
        min(
            quality_contract.w_global_kv,
            quality_contract.w_sliding_kv,
            quality_contract.w_wire_comm,
        )
        < 0
    ):
        raise ValueError("Quality sensitivities must be nonnegative")
    if isinstance(graph, TypedLayerGraph):
        stages = [(graph, "")]
    else:
        if any(count < 1 for _, count, _ in graph):
            raise ValueError("Stratum multiplicities must be positive")
        stages = [
            (g, f"{i}/{name}/{j}/")
            for i, (name, count, g) in enumerate(graph)
            for j in range(count)
        ]
    axes = tuple(a.name for a in mesh.axes if a.size > 1)
    labels = [_Label()]
    explored = pruned = 0
    budget = min(vram_budget_bytes, mesh.vram_bytes_per_rank)
    if not (budget >= 0 and quality_contract.max_total_kl >= 0):
        raise NoFeasiblePlanError("Negative capacity or quality budget")
    public_inputs = {}
    public_outputs = []
    for stage, (g, prefix) in enumerate(stages):
        inputs, steps, outputs, fresh = _prepare(g, prefix, stage + 1 < len(stages))
        public_inputs.update(inputs)
        public_outputs.extend(outputs)
        effect_names = set()
        last = {}
        for i, (n, _) in enumerate(steps):
            for t in (n.out_type, *n.in_types):
                t.validate(mesh)
            for v in n.inputs:
                last[v] = i
            e = n.attrs.get("effects", n.attrs.get("effect_spec", EffectSpec()))
            effect_names.update((*e.reads, *e.writes, *e.mutates))
            if n.op_kind == Op.MOE_BLOCK:
                k = n.attrs.get("top_k", n.top_k)
                if not 1 <= k <= n.attrs.get("num_experts", max(1, k)):
                    raise PlacementTypeError(f"Invalid expert routing on {n.name}")
            for key in (
                "weight_bytes",
                "workspace_bytes",
                "kv_bytes_per_token",
                "flops_per_token",
                "activation_bytes_per_token",
                "launch_us",
            ):
                val = n.attrs.get(key, 0)
                if val < 0 or not isfinite(val):
                    raise ValueError(f"Invalid {key} on {n.name}")
        for t in inputs.values():
            t.validate(mesh)
        for label in labels:
            label.live = {v: (t, False, label.critical) for v, t in inputs.items()}
            label.clocks = {("fence",): label.critical}
        defined = list(inputs)
        for i, (n, fixed) in enumerate(steps):
            defined.append(n.output)
            live_after = tuple(v for v in defined if last.get(v, -1) > i)
            ids = tuple(
                fresh(f"{n.name.removeprefix(prefix)}.edge{j}")
                for j in range(len(n.inputs) + 3)
            )
            cache = {}
            frontier = defaultdict(list)
            options = []
            choices = (
                [_Choice((), _REPL)]
                if fixed
                else _choices(n, axes, mesh, capabilities, quality_contract)
            )
            for c in choices:
                if (
                    resident_ep_axes is not None
                    and n.op_kind == Op.MOE_BLOCK
                    and c.ep != resident_ep_axes
                ):
                    continue
                admitted_wires = [
                    wire
                    for wire, codec in CODEC_DEFINITIONS.items()
                    if capabilities.admits_wire(c.backend, wire)
                    and (
                        wire == "bf16"
                        or codec.snr_db >= quality_contract.min_wire_snr_db
                    )
                ]
                if c.backend in _ROUTED and n.op_kind == Op.MOE_BLOCK:
                    if _will_commute_nvfp4(n, c, mesh, regime):
                        for cw in admitted_wires:
                            options.append((c, "bf16", cw))
                    else:
                        for dw in admitted_wires:
                            for cw in admitted_wires:
                                options.append((c, dw, cw))
                else:
                    for wire in admitted_wires:
                        options.append((c, wire, wire))
            for label in labels:
                sources = tuple(label.live[v][:2] for v in n.inputs)
                if sources not in cache:
                    blocks = []
                    for c, wire, combine_wire in options:
                        with suppress(PlacementTypeError):
                            blocks.append(
                                _block(
                                    n,
                                    c,
                                    wire,
                                    fixed,
                                    sources,
                                    mesh,
                                    regime,
                                    quality_contract,
                                    ids,
                                    n.output in last,
                                    resident_ep_axes,
                                    combine_wire=combine_wire,
                                )
                            )
                    cache[sources] = blocks
                for block in cache[sources]:
                    explored += 1
                    if (
                        label.vram + block.vram > budget
                        or label.kl + block.kl > quality_contract.max_total_kl
                    ):
                        pruned += 1
                        continue
                    nxt = _advance(label, block, n.output, live_after, effect_names)
                    key = tuple(v[:2] for v in nxt.live.values())
                    bucket = frontier[key]
                    if any(_dominates(old, nxt) for old in bucket):
                        pruned += 1
                        continue
                    kept = [old for old in bucket if not _dominates(nxt, old)]
                    pruned += len(bucket) - len(kept)
                    frontier[key] = [*kept, nxt]
            labels = [label for bucket in frontier.values() for label in bucket]
            if not labels:
                raise NoFeasiblePlanError(f"No feasible placement at {n.name}")
    best = min(labels, key=lambda p: (p.critical, p.vram, p.kl))
    trail = []
    cursor = best
    while cursor.block is not None:
        trail.append((cursor.block, cursor.intervals, cursor.transfers))
        cursor = cursor.parent
    trail.reverse()
    rules, witnesses, nodes, intervals = [], [], [], []
    edges = {}
    for block, schedule, transfers in trail:
        rules.extend(block.rules)
        witnesses.extend(block.witnesses)
        edges.update(block.paths)
        intervals.extend(transfers)
        for n, (name, start, end) in zip(block.nodes, schedule):
            nodes.append(
                replace(n, attrs={**n.attrs, "start_ms": start, "end_ms": end})
            )
            intervals.append((name, start, end))
    name = graph.name if isinstance(graph, TypedLayerGraph) else "strata"
    lowered = TypedLayerGraph(name, public_inputs, tuple(nodes), tuple(public_outputs))
    if type_check_graph(lowered, mesh) != edges:
        raise PlacementTypeError("Reconstructed path differs from frontier witness")
    return SolvedIRGraph(
        graph,
        lowered,
        edges,
        _overlap(intervals),
        best.critical,
        best.vram,
        best.kl,
        tuple(rules),
        tuple(witnesses),
        explored,
        pruned,
    )


@dataclass(frozen=True)
class BucketedIRSolution:
    """One resident layout, with independently compiled schedules keyed by bucket."""

    resident_ep_axes: tuple[str, ...]
    buckets: dict[str, SolvedIRGraph]
    peak_vram_bytes: int
    weighted_objective_ms: float

    @property
    def resident_weight_bytes(self) -> int:
        bucket = next(iter(self.buckets.values()))
        return sum(
            n.attrs.get("resident_weight_bytes", 0) for n in bucket.lowered_graph.nodes
        )


def solve_bucketed_ir_graph(
    graph: TypedLayerGraph | Strata,
    mesh: DeviceMesh,
    regimes,
    *,
    vram_budget_bytes: int,
    capabilities: RuntimeCapabilityMatrix | None = None,
    quality_contract: QualityBudgetContract | None = None,
    resident_ep_axes: tuple[str, ...] | None = None,
) -> BucketedIRSolution:
    """Replicate dense weights and choose one expert partition across all buckets.

    TP may read a local slice of resident dense weights. EP placement fixes expert
    ownership while each bucket may select its own transport, wire format and DP.
    Minimize priority-weighted makespan, breaking ties by the largest bucket's HBM.
    """
    regimes = tuple(regimes)
    capabilities = capabilities or RuntimeCapabilityMatrix()
    quality_contract = quality_contract or QualityBudgetContract()
    if not regimes or len({r.name for r in regimes}) != len(regimes):
        raise ValueError("Expected nonempty regimes with distinct bucket names")
    if any(not isfinite(r.priority_weight) or r.priority_weight < 0 for r in regimes):
        raise ValueError("Bucket priorities must be finite and nonnegative")
    axes = tuple(a.name for a in mesh.axes if a.size > 1)
    if resident_ep_axes is None:
        tenancies = (p["expert"] for p in _partition(axes, ("expert",)))
    else:
        if not set(resident_ep_axes) <= set(axes):
            raise PlacementTypeError(f"Unknown resident EP axes {resident_ep_axes}")
        tenancies = (resident_ep_axes,)
    best = None
    for ep in tenancies:
        try:
            buckets = {
                r.name: solve_ir_graph(
                    graph,
                    mesh,
                    r,
                    capabilities,
                    quality_contract,
                    vram_budget_bytes,
                    resident_ep_axes=ep,
                )
                for r in regimes
            }
        except PlacementTypeError:
            raise
        except NoFeasiblePlanError:
            continue
        peak = max(b.peak_vram_bytes for b in buckets.values())
        objective = sum(
            r.priority_weight * buckets[r.name].critical_path_ms for r in regimes
        )
        if best is None or (objective, peak) < (
            best.weighted_objective_ms,
            best.peak_vram_bytes,
        ):
            best = BucketedIRSolution(ep, buckets, peak, objective)
    if best is None:
        raise NoFeasiblePlanError("No resident weight tenancy fits all buckets")
    return best


# ============================================================================
# Adjoint Schedule Derivation & E-Graph Fabric+Codec Optimization
# ============================================================================

_EGRAPH_COLLECTIVE_OPS: frozenset[str] = frozenset(
    {
        "allreduce",
        "allreduce_sum",
        "reducescatter",
        "reducescatter_sum",
        "allgather",
        "broadcast",
        "alltoall",
        "alltoall_t",
        "ep_dispatch",
        "online_softmax_cp",
        "c0_sum_dq_rs_dkv",
        "affine_scan_fwd",
        "affine_scan_rev",
    }
)


@dataclass(frozen=True)
class AdjointSchedulePlan:
    """Paired forward & automatically derived adjoint backward collective/tile plans."""

    forward_collective_plans: tuple[CollectivePlan, ...]
    backward_collective_plans: tuple[CollectivePlan, ...]
    forward_tile_graphs: tuple[TileTransferGraph, ...]
    backward_tile_graphs: tuple[TileTransferGraph, ...]
    decompositions: tuple[AdjointCollectiveDecomposition, ...]
    estimated_fwd_comm_us: float
    estimated_bwd_comm_us: float
    is_involutive: bool
    metadata: tuple[tuple[str, Any], ...] = ()


def _extract_plans_and_tiles(
    fwd_plans: Any,
    tile_transfer_graphs: Sequence[TileTransferGraph],
) -> tuple[list[CollectivePlan], list[TileTransferGraph]]:
    c_plans: list[CollectivePlan] = []
    t_graphs: list[TileTransferGraph] = list(tile_transfer_graphs)

    def _collect(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, CollectivePlan):
            c_plans.append(item)
        elif isinstance(item, TileTransferGraph):
            t_graphs.append(item)
        elif isinstance(item, ReshardMorphism):
            c_plans.append(CollectivePlan("collective_plan", (item,)))
        elif isinstance(item, SolvedIRGraph):
            ops = tuple(
                m
                for ms in item.edge_morphisms.values()
                for m in ms
                if m.kind != CollectiveKind.LOCAL_SLICE
            )
            c_plans.append(CollectivePlan(item.lowered_graph.name, ops))
        elif isinstance(item, Mapping):
            ops = tuple(
                m
                for ms in item.values()
                for m in (ms if isinstance(ms, (tuple, list)) else (ms,))
                if isinstance(m, ReshardMorphism)
                and m.kind != CollectiveKind.LOCAL_SLICE
            )
            c_plans.append(CollectivePlan("edge_morphisms", ops))
        elif isinstance(item, (tuple, list)):
            if item and all(isinstance(x, ReshardMorphism) for x in item):
                ops = tuple(
                    m for m in item if m.kind != CollectiveKind.LOCAL_SLICE
                )
                c_plans.append(CollectivePlan("collective_plan", ops))
            else:
                for sub in item:
                    _collect(sub)
        else:
            raise TypeError(
                f"derive_adjoint_schedule received unsupported plan type: {type(item).__name__}"
            )

    _collect(fwd_plans)
    return c_plans, t_graphs


def _estimate_plan_comm_us(
    plans: Sequence[CollectivePlan],
    mesh: DeviceMesh | None,
    logical_bytes: float,
) -> float:
    if mesh is None:
        return 0.0
    total = 0.0
    for plan in plans:
        for m in plan.ops:
            if m.kind == CollectiveKind.LOCAL_SLICE or not m.axes:
                continue
            us = m.estimate_comm_us(mesh, logical_bytes)
            if isfinite(us):
                total += us
    return total


def derive_adjoint_schedule(
    fwd_plans: Any,
    *,
    tile_transfer_graphs: Sequence[TileTransferGraph] = (),
    mesh: DeviceMesh | None = None,
    logical_bytes: float | None = None,
) -> AdjointSchedulePlan:
    """Derive exact reverse-mode backward collective & tile-transfer schedules.

    Applies ``placement_ir.adjoint_collective_plan`` to all forward collective
    plans and ``tile_monoid_ir.adjoint_tile_transfer_graph`` to all forward
    ``TileTransferGraph``s, capturing non-linear C1 online-softmax VJP
    decompositions and checking strict involution for involutive schedules.
    """
    c_plans, t_graphs = _extract_plans_and_tiles(fwd_plans, tile_transfer_graphs)
    bwd_c_plans: list[CollectivePlan] = []
    decomps: list[AdjointCollectiveDecomposition] = []
    involutive = True

    for cp in c_plans:
        bwd_cp = adjoint_collective_plan(cp)
        bwd_c_plans.append(bwd_cp)
        cp_decomps: tuple[AdjointCollectiveDecomposition, ...] = ()
        for k, v in bwd_cp.metadata:
            if k == "decompositions":
                cp_decomps = tuple(v)
        if cp_decomps:
            decomps.extend(cp_decomps)
            involutive = False
        else:
            roundtrip = adjoint_collective_plan(bwd_cp)
            if roundtrip.ops != cp.ops:
                involutive = False

    bwd_t_graphs: list[TileTransferGraph] = []
    for tg in t_graphs:
        bwd_tg = adjoint_tile_transfer_graph(tg)
        bwd_t_graphs.append(bwd_tg)
        has_c1 = any(
            e.monoid_kind.lower() in ("c1_online_softmax", "online_softmax")
            for e in tg.edges
        )
        if has_c1:
            involutive = False
        elif adjoint_tile_transfer_graph(bwd_tg) != tg:
            involutive = False

    eff_bytes = float(1024 * 1024 if logical_bytes is None else logical_bytes)
    fwd_us = _estimate_plan_comm_us(c_plans, mesh, eff_bytes)
    bwd_us = _estimate_plan_comm_us(bwd_c_plans, mesh, eff_bytes)

    return AdjointSchedulePlan(
        forward_collective_plans=tuple(c_plans),
        backward_collective_plans=tuple(bwd_c_plans),
        forward_tile_graphs=tuple(t_graphs),
        backward_tile_graphs=tuple(bwd_t_graphs),
        decompositions=tuple(decomps),
        estimated_fwd_comm_us=round(fwd_us, 4),
        estimated_bwd_comm_us=round(bwd_us, 4),
        is_involutive=involutive,
        metadata=(
            ("num_collective_plans", len(c_plans)),
            ("num_tile_graphs", len(t_graphs)),
            ("num_decompositions", len(decomps)),
        ),
    )


@dataclass(frozen=True)
class EGraphOptimizedCommPlan:
    """Cost-optimal collective, wire-codec, and Hadamard plan extracted via ``EGraph``."""

    extracted_expr: ExtractedExpr
    pretty_plan: str
    extracted_cost_us: float
    baseline_cost_us: float
    selected_codec: str
    selected_codec_expr: CodecExpr | None
    selected_bpe: float
    selected_kl: float
    lyapunov_stable: bool
    witnesses: tuple[EquivalenceWitness, ...]
    egraph_iters: int
    feasible: bool


def _reshard_to_egraph_step(
    m: ReshardMorphism,
) -> tuple[str, dict[str, Any]] | None:
    if m.kind == CollectiveKind.LOCAL_SLICE:
        return None
    kind_map = {
        CollectiveKind.ALL_REDUCE: "allreduce_sum",
        CollectiveKind.ALL_GATHER: "allgather",
        CollectiveKind.REDUCE_SCATTER: "reducescatter_sum",
        CollectiveKind.BROADCAST: "broadcast",
        CollectiveKind.ALL_TO_ALL: "alltoall",
        CollectiveKind.ALL_TO_ALL_DISPATCH: "ep_dispatch",
        CollectiveKind.ALL_TO_ALL_COMBINE: "alltoall_t",
        CollectiveKind.HIER_SOFTMAX_REDUCE: "online_softmax_cp",
        CollectiveKind.BASIS_TRANSFORM: "fwht64",
    }
    if m.kind == CollectiveKind.AFFINE_SCAN:
        op_name = (
            "affine_scan_rev" if m.scan_direction == "reverse" else "affine_scan_fwd"
        )
    else:
        op_name = kind_map.get(m.kind, m.kind.value)
    payload: dict[str, Any] = {}
    if m.axes and op_name in _EGRAPH_COLLECTIVE_OPS:
        payload["axis"] = m.axes[0]
    if m.wire_codec and op_name in _EGRAPH_COLLECTIVE_OPS:
        payload["codec"] = m.wire_codec
    return (op_name, payload)


def _normalize_comm_ops(
    comm_ops: Any,
) -> list[tuple[str, dict[str, Any]]]:
    raw_items: Sequence[Any]
    if isinstance(comm_ops, CollectivePlan):
        raw_items = comm_ops.ops
    elif isinstance(comm_ops, ReshardMorphism):
        raw_items = (comm_ops,)
    elif isinstance(comm_ops, str):
        raw_items = (comm_ops,)
    else:
        raw_items = tuple(comm_ops)

    steps: list[tuple[str, dict[str, Any]]] = []
    for item in raw_items:
        if isinstance(item, ReshardMorphism):
            step = _reshard_to_egraph_step(item)
            if step is not None:
                steps.append(step)
        elif isinstance(item, str):
            steps.append((item, {}))
        elif isinstance(item, Mapping):
            op_name = str(item["op"])
            pdict = {str(k): v for k, v in item.items() if k != "op"}
            steps.append((op_name, pdict))
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            pdict = dict(item[1]) if isinstance(item[1], Mapping) else {}
            steps.append((item[0], pdict))
        else:
            raise TypeError(f"Unsupported comm_ops entry: {item!r}")
    return steps


def _extract_selected_codec_name(
    tree: ExtractedExpr,
    codec_exprs: Mapping[str, CodecExpr],
) -> str | None:
    pdict = dict(tree.payload)
    for k in ("codec", "wire_codec"):
        v = pdict.get(k)
        if isinstance(v, str) and v in codec_exprs:
            return v
    for child in tree.children:
        found = _extract_selected_codec_name(child, codec_exprs)
        if found is not None:
            return found
    return None


def optimize_comm_plan_with_egraph(
    comm_ops: Any,
    fabric_or_mesh: Any,
    codec_exprs: Mapping[str, CodecExpr],
    *,
    logical_bytes: float,
    max_kl_budget: float | None = None,
    require_lyapunov_stable: bool = True,
    max_iters: int = 8,
    rule_groups: set[str] | frozenset[str] | Sequence[str] | None = None,
    depth_L: int = 3,
    temperature: float = 0.7,
    kl_penalty_weight: float = 100.0,
) -> EGraphOptimizedCommPlan:
    """Rewrite and extract a cost-optimal collective/wire/Hadamard plan via ``EGraph``.

    Uses ``bisim_rewrites.EGraph`` saturation and ``FabricCodecCostModel`` with
    ``extract_with_model()`` to jointly optimize collective algebra, Hadamard
    cancellation/absorption, and Lyapunov-stable wire-codec selection under
    ``max_kl_budget``.
    """
    codec_map = dict(codec_exprs)
    steps = _normalize_comm_ops(comm_ops)
    cost_model = FabricCodecCostModel(
        fabric=fabric_or_mesh,
        logical_bytes=float(logical_bytes),
        codec_exprs=codec_map,
        max_kl_budget=max_kl_budget,
        require_lyapunov_stable=require_lyapunov_stable,
        depth_L=depth_L,
        temperature=temperature,
        kl_penalty_weight=kl_penalty_weight,
    )

    if not steps:
        leaf = ExtractedExpr(op="input_x", eclass_id=0, node_cost=0.0, total_cost=0.0)
        default_codec = "bf16" if "bf16" in codec_map else next(iter(codec_map), "bf16")
        default_expr = codec_map.get(default_codec)
        bpe, kl, feasible = (
            cost_model.evaluate_codec(default_expr)
            if default_expr is not None
            else (16.0, 0.0, True)
        )
        return EGraphOptimizedCommPlan(
            extracted_expr=leaf,
            pretty_plan=leaf.pretty(),
            extracted_cost_us=0.0,
            baseline_cost_us=0.0,
            selected_codec=default_codec,
            selected_codec_expr=default_expr,
            selected_bpe=bpe,
            selected_kl=kl,
            lyapunov_stable=feasible,
            witnesses=(),
            egraph_iters=0,
            feasible=True,
        )

    # 1. Build unsaturated baseline EGraph (BF16 / original codec) for cost reference.
    base_eg = EGraph()
    base_cur = base_eg.add(ENode("input_x"))
    base_codec = "bf16" if "bf16" in codec_map else next(iter(codec_map), None)
    for idx, (op_name, pdict) in enumerate(steps):
        bp = dict(pdict)
        if op_name in _EGRAPH_COLLECTIVE_OPS and base_codec is not None:
            if bp.get("codec") not in codec_map:
                bp["codec"] = base_codec
        payload = tuple(sorted(bp.items()))
        if op_name in ("linear", "matmul"):
            w_id = base_eg.add(ENode(f"weight_{idx}"))
            base_cur = base_eg.add(ENode(op_name, (w_id, base_cur), payload))
        else:
            base_cur = base_eg.add(ENode(op_name, (base_cur,), payload))
    baseline_cost_us, _, _ = base_eg.extract_with_model(base_cur, cost_model)

    # 2. Build full EGraph with candidate wire-codec alternatives unioned per collective.
    eg = EGraph()
    cur = eg.add(ENode("input_x"))
    for idx, (op_name, pdict) in enumerate(steps):
        if op_name in ("linear", "matmul"):
            w_id = eg.add(ENode(f"weight_{idx}"))
            payload = tuple(sorted(pdict.items()))
            cur = eg.add(ENode(op_name, (w_id, cur), payload))
        elif op_name in _EGRAPH_COLLECTIVE_OPS and codec_map:
            base_p = {k: v for k, v in pdict.items() if k not in ("codec", "wire_codec")}
            first_eid: int | None = None
            for cname in codec_map:
                cand_p = tuple(sorted({**base_p, "codec": cname}.items()))
                cand_eid = eg.add(ENode(op_name, (cur,), cand_p))
                if first_eid is None:
                    first_eid = cand_eid
                else:
                    eg.union(first_eid, cand_eid, rule=f"egraph:wire_codec_alt:{cname}")
            assert first_eid is not None
            cur = eg.find(first_eid)
        else:
            payload = tuple(sorted(pdict.items()))
            cur = eg.add(ENode(op_name, (cur,), payload))

    iters = eg.saturate_weak_bisim(max_iters=max_iters, rule_groups=rule_groups)
    best_cost, tree, witnesses = eg.extract_with_model(cur, cost_model)
    if not isfinite(best_cost):
        raise NoFeasiblePlanError(
            f"No feasible E-graph comm plan under max_kl_budget={max_kl_budget}, "
            f"require_lyapunov_stable={require_lyapunov_stable}"
        )

    sel_name = _extract_selected_codec_name(tree, codec_map)
    if sel_name is None:
        sel_name = base_codec or "stream_lut_i8_b2_v1"
    sel_expr = codec_map.get(sel_name)
    if sel_expr is not None:
        bpe, kl_val, stable_ok = cost_model.evaluate_codec(sel_expr)
    else:
        bpe, kl_val, stable_ok = (16.0, 0.0, True)

    return EGraphOptimizedCommPlan(
        extracted_expr=tree,
        pretty_plan=tree.pretty(),
        extracted_cost_us=round(best_cost, 4),
        baseline_cost_us=round(baseline_cost_us, 4) if isfinite(baseline_cost_us) else baseline_cost_us,
        selected_codec=sel_name,
        selected_codec_expr=sel_expr,
        selected_bpe=bpe,
        selected_kl=kl_val,
        lyapunov_stable=stable_ok,
        witnesses=witnesses,
        egraph_iters=iters,
        feasible=True,
    )


def _extract_fabric_bw_and_lat(fabric: Any) -> tuple[float | None, float | None]:
    links = getattr(fabric, "links", None)
    if not links:
        return None, None
    inter = [lk for lk in links if not getattr(lk, "is_intra_node", False)]
    active = inter if inter else list(links)
    bws: list[float] = []
    lats: list[float] = []
    for lk in active:
        bw_fn = getattr(lk, "effective_bw_gbs", None)
        bw = (
            float(bw_fn())
            if callable(bw_fn)
            else float(getattr(lk, "rate_gbs", getattr(lk, "bandwidth_gbs", 0.0)))
        )
        if bw > 0.0:
            bws.append(bw)
        lat = float(getattr(lk, "latency_us", 0.0))
        if lat > 0.0:
            lats.append(lat)
    return (min(bws) if bws else None), (max(lats) if lats else None)


def _probe_live_mesh0_bw_and_lat() -> tuple[float | None, float | None]:
    try:
        from .bridge import probe_live_mesh0_stat
        stat = probe_live_mesh0_stat()
    except Exception:
        return None, None
    if not isinstance(stat, Mapping) or not stat.get("up"):
        return None, None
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
        return min(pair_bw.values()), (max_lat if max_lat > 0.0 else None)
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
        return min(peer_rates), (max_lat if max_lat > 0.0 else None)
    return None, None


def _resolve_link_capability(
    *,
    link_gbs: float | None = None,
    link_latency_us: float | None = None,
    cluster: ClusterGraph | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
    node_arch: NodeArch | None = None,
    dma_caps: DmaDriverCaps | None = None,
    require_bw: bool = True,
    caller: str = "graph_solver",
) -> tuple[float, float]:
    eff_caps = (
        dma_caps
        if dma_caps is not None
        else (
            DmaDriverCaps.from_transport_profile(transport_profile)
            if transport_profile is not None
            else (getattr(fabric, "dma_caps", None) if fabric is not None else None)
            or DmaDriverCaps.from_live_mesh0()
        )
    )
    bw: float | None = float(link_gbs) if (link_gbs is not None and float(link_gbs) > 0.0) else None
    lat: float | None = float(link_latency_us) if link_latency_us is not None else None
    if transport_profile is not None:
        if bw is None and float(transport_profile.rate_gbs) > 0.0:
            bw = float(transport_profile.rate_gbs)
        if lat is None:
            lat = float(transport_profile.eff_hop_alpha_us)
    if cluster is not None and cluster.world_size > 1:
        if bw is None and cluster.topology.links:
            bw = float(cluster.topology.bottleneck_rate_gbs(cluster.node_ids))
        if lat is None:
            lat = max(float(cluster.subgroup_diameter_us(cluster.node_ids)), float(eff_caps.hop_alpha_us))
    if fabric is not None and (bw is None or lat is None):
        fbw, flat = _extract_fabric_bw_and_lat(fabric)
        if bw is None and fbw is not None:
            bw = fbw
        if lat is None and flat is not None:
            lat = max(flat, float(eff_caps.hop_alpha_us))
    if bw is None and node_arch is not None and node_arch.inter_die_links:
        id_bw = float(node_arch.inter_die_bw_gbs)
        if isfinite(id_bw) and id_bw > 0.0:
            bw = id_bw
        if lat is None:
            lat = max(float(lk.latency_us) for lk in node_arch.inter_die_links)
    if bw is None or lat is None:
        lbw, llat = _probe_live_mesh0_bw_and_lat()
        if bw is None and lbw is not None:
            bw = lbw
        if lat is None and llat is not None:
            lat = max(llat, float(eff_caps.hop_alpha_us))
    if lat is None:
        lat = float(eff_caps.hop_alpha_us)
    if bw is None:
        if require_bw:
            raise ValueError(
                f"{caller} requires cluster, fabric, transport_profile, link_gbs, "
                "node_arch.inter_die_links, or a live /mesh0 fabric"
            )
        bw = 0.0
    return bw, lat


def extract_edge_timing_duals(
    alg_ir: Any,
    edge_durations_us: dict[str, float],
    edge_bytes: dict[str, float],
    *,
    dram_bw_gbs: float | None = None,
    link_gbs: float | None = None,
    link_latency_us: float | None = None,
    cluster: ClusterGraph | None = None,
    node_arch: NodeArch | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
    dma_caps: DmaDriverCaps | None = None,
) -> tuple[float, dict[str, Any]]:
    """Compute exact ASAP/ALAP critical-path makespan and per-edge timing duals for ``AlgIR``.

    Models concurrent compute/DRAM and RDMA fabric streams so any edge hidden behind
    concurrent work receives ``shadow_price_us_per_byte == 0.0`` and positive
    ``slack_us``, enabling ``codec_optimizer.solve_representations`` to allocate
    free extra rate to slack edges and spend distortion budget on critical-path
    bottlenecks (latency-concealing concurrency of representations).
    """
    from .magnitude_ir import AlgContractNode, AlgCrossingNode, AlgOnlineMonoidNode, EdgeTimingDual

    nodes = list(alg_ir.nodes)
    if not nodes:
        return 0.0, {}

    eff_dram_bw_gbs: float | None = float(dram_bw_gbs) if dram_bw_gbs is not None else None
    if eff_dram_bw_gbs is None and node_arch is not None:
        eff_dram_bw_gbs = float(node_arch.total_dram_bw_gbs) * float(node_arch.mem_bw_efficiency)
    if eff_dram_bw_gbs is None and cluster is not None and cluster.nodes:
        eff_dram_bw_gbs = min(
            float(a.total_dram_bw_gbs) * float(a.mem_bw_efficiency)
            for _, a in cluster.nodes
        )
    if eff_dram_bw_gbs is None and fabric is not None and getattr(fabric, "node_arches", None):
        arches = tuple(fabric.node_arches.values())
        if arches:
            eff_dram_bw_gbs = min(
                float(a.total_dram_bw_gbs) * float(a.mem_bw_efficiency)
                for a in arches
            )
    if eff_dram_bw_gbs is None or eff_dram_bw_gbs <= 0.0:
        raise ValueError(
            "extract_edge_timing_duals requires dram_bw_gbs, node_arch, cluster, or fabric with node_arches"
        )

    has_comm_nodes = any(isinstance(nd, AlgCrossingNode) for nd in nodes)
    eff_link_gbs, eff_link_lat_us = _resolve_link_capability(
        link_gbs=link_gbs,
        link_latency_us=link_latency_us,
        cluster=cluster,
        fabric=fabric,
        transport_profile=transport_profile,
        node_arch=node_arch,
        dma_caps=dma_caps,
        require_bw=has_comm_nodes,
        caller="extract_edge_timing_duals",
    )

    # Build data-dependency DAG over SSA value names.
    producer_of: dict[str, int] = {}
    preds: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    succs: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    node_edges: dict[int, list[str]] = {}
    node_is_comm: dict[int, bool] = {}

    for idx, nd in enumerate(nodes):
        if isinstance(nd, AlgContractNode):
            in_names = (nd.lhs, nd.rhs)
            out_name = nd.out
            node_edges[idx] = [nd.rhs, nd.lhs, nd.out]
            node_is_comm[idx] = False
        elif isinstance(nd, AlgOnlineMonoidNode):
            in_names = nd.inputs
            out_name = nd.out
            node_edges[idx] = list(nd.inputs) + [nd.out]
            node_is_comm[idx] = False
        elif isinstance(nd, AlgCrossingNode):
            in_names = (nd.src,)
            out_name = nd.dst
            node_edges[idx] = [nd.node_id, nd.src, nd.dst]
            node_is_comm[idx] = True
        else:
            in_names = ()
            out_name = ""
            node_edges[idx] = []
            node_is_comm[idx] = False
        for nm in in_names:
            if nm in producer_of:
                p = producer_of[nm]
                preds[idx].add(p)
                succs[p].add(idx)
        if out_name:
            producer_of[out_name] = idx

    # Node duration = max of its own critical operand transfer/compute durations.
    dur: dict[int, float] = {}
    for idx, nd in enumerate(nodes):
        d = max(
            (float(edge_durations_us.get(eid, 0.0)) for eid in node_edges[idx]),
            default=0.0,
        )
        d = max(d, float(edge_durations_us.get(nd.node_id, 0.0)))
        dur[idx] = max(0.0, d)

    # Forward ASAP pass (compute stream and RDMA stream execute concurrently!).
    es: dict[int, float] = {}
    ef: dict[int, float] = {}
    for idx in range(len(nodes)):
        es[idx] = max((ef[p] for p in preds[idx]), default=0.0)
        ef[idx] = es[idx] + dur[idx]
    makespan = max(ef.values(), default=0.0)

    # Backward ALAP pass for exact per-node slack.
    lf: dict[int, float] = {}
    ls: dict[int, float] = {}
    for idx in range(len(nodes) - 1, -1, -1):
        lf[idx] = min((ls[s] for s in succs[idx]), default=makespan)
        ls[idx] = lf[idx] - dur[idx]

    # Map node slack & shadow price back onto every value/crossing edge.
    duals: dict[str, EdgeTimingDual] = {}
    dram_us_per_b = 1e6 / max(eff_dram_bw_gbs * 1e9, 1.0)
    wire_us_per_b = 1e6 / max(eff_link_gbs * 1e9, 1.0)

    for idx, nd in enumerate(nodes):
        node_slack = max(0.0, lf[idx] - ef[idx])
        is_comm = node_is_comm[idx]
        unit = ("tb5_dma",) if is_comm else ("dram", "nax_i8")
        base_us_per_b = wire_us_per_b if is_comm else dram_us_per_b
        cand_ids = [nd.node_id] + node_edges[idx]
        for eid in cand_ids:
            if not eid:
                continue
            ed = float(edge_durations_us.get(eid, 0.0))
            eb = float(edge_bytes.get(eid, 0.0))
            # Edge-local slack inside its owning node plus node slack in the DAG.
            inner_slack = max(0.0, dur[idx] - ed)
            tot_slack = node_slack + inner_slack
            is_crit = tot_slack <= 1e-6 and dur[idx] > 0.0
            sp = (max(ed / eb, base_us_per_b) if eb > 0.0 else base_us_per_b) if is_crit else 0.0
            prev = duals.get(eid)
            if prev is None or (is_crit and not prev.is_critical) or sp > prev.shadow_price_us_per_byte:
                duals[eid] = EdgeTimingDual(
                    edge_id=eid,
                    shadow_price_us_per_byte=sp,
                    slack_us=tot_slack,
                    contended_units=unit,
                    link_gbs=eff_link_gbs if is_comm else 0.0,
                    link_latency_us=eff_link_lat_us if is_comm else 0.0,
                    is_critical=is_crit,
                )

    return makespan, duals


def solve_crossing_transports_for_dag(
    dag: Any,
    *,
    cluster: ClusterGraph | None = None,
    node_arch: NodeArch | None = None,
    dma_caps: DmaDriverCaps | None = None,
    src_rank: Any = 0,
    world_size: int | None = None,
    link_gbs: float | None = None,
    link_latency_us: float | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
    edge_bytes: Mapping[str, float] | None = None,
    edge_durations_us: Mapping[str, float] | None = None,
    default_bpe: float = 2.0,
) -> tuple[dict[str, TilePlan], dict[str, CrossingTransportPlan]]:
    """Solve certified AOT tile plans and joint ring-slot Knapsack crossing transports for a DAG.

    Supports both ``magnitude_ir.AlgIR`` (``AlgContractNode`` / ``AlgCrossingNode``) and
    ``numerics_ir.MeshIRGraph`` (``IRNode`` with ``crossing_spec``).
    """
    from .magnitude_ir import AlgContractNode, AlgCrossingNode
    from .numerics_ir import (
        MG_OP_AIR_KERNEL,
        MG_OP_ALLREDUCE,
        MG_OP_CROSSING_SUM_NORM,
        MG_OP_CROSSING_SUM_SCONV,
        MG_OP_EP_RDMA_COMBINE,
        MG_OP_EP_RDMA_DISPATCH,
        MG_OP_HIER_SOFTMAX_REDUCE,
        MG_OP_LINEAR,
        MG_OP_LINEAR_PUBLISH,
        MG_OP_MOE_GROUPED_WCODEC,
        MG_OP_MOE_GROUPED_WCODEC_PUBLISH,
        MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
        MG_OP_WCODEC_LINEAR,
        MG_OP_WCODEC_LINEAR_PUBLISH,
        MG_OP_WEIGHT_RING_FETCH,
    )

    _STRIP_ELIGIBLE_OPS = {
        MG_OP_WCODEC_LINEAR_PUBLISH,
    }
    _IMPLICIT_CROSSING_OPS = {
        MG_OP_EP_RDMA_DISPATCH,
        MG_OP_EP_RDMA_COMBINE,
        MG_OP_HIER_SOFTMAX_REDUCE,
        MG_OP_WEIGHT_RING_FETCH,
    }

    dag_meta = getattr(dag, "metadata", None)
    eff_cluster = cluster if cluster is not None else (dag_meta.get("cluster_graph") if isinstance(dag_meta, Mapping) else None)
    eff_fabric = fabric if fabric is not None else (dag_meta.get("resolved_fabric") if isinstance(dag_meta, Mapping) else None)
    eff_tp = transport_profile if transport_profile is not None else (dag_meta.get("transport_profile") if isinstance(dag_meta, Mapping) else None)

    eff_node_arch: NodeArch | None = node_arch
    if eff_node_arch is None and eff_cluster is not None:
        if src_rank in eff_cluster.node_map:
            eff_node_arch = eff_cluster.node_arch(src_rank)
        elif eff_cluster.nodes:
            eff_node_arch = eff_cluster.nodes[0][1]
    if eff_node_arch is None and eff_fabric is not None and getattr(eff_fabric, "node_arches", None):
        eff_node_arch = eff_fabric.node_arches.get(src_rank) or next(iter(eff_fabric.node_arches.values()), None)
    if eff_node_arch is None and isinstance(dag_meta, Mapping):
        cand_na = dag_meta.get("node_arch")
        if isinstance(cand_na, NodeArch):
            eff_node_arch = cand_na
    if eff_node_arch is None:
        raise ValueError(
            "solve_crossing_transports_for_dag requires node_arch, cluster, or fabric with node_arches"
        )

    caps = (
        dma_caps
        if dma_caps is not None
        else (
            DmaDriverCaps.from_transport_profile(eff_tp)
            if eff_tp is not None
            else (getattr(eff_fabric, "dma_caps", None) if eff_fabric is not None else None)
            or DmaDriverCaps.from_live_mesh0()
        )
    )
    if link_latency_us is None:
        link_latency_us = float(caps.hop_alpha_us)
    eb_map = edge_bytes or {}
    ed_map = edge_durations_us or {}
    nodes = list(getattr(dag, "nodes", ()))

    tile_plans: dict[str, TilePlan] = {}
    producer_tile: dict[str, tuple[int, TilePlan]] = {}
    air_contract_producers: set[str] = set()
    crossing_keys: list[str] = []
    crossing_specs: list[CrossingSpec] = []

    def _fallback_link_summary(
        peers_override: Sequence[Any] | None = None,
        n_peers_hint: int | None = None,
    ) -> CrossingLinkSummary:
        if eff_cluster is not None and eff_cluster.world_size > 1:
            if peers_override:
                peers = tuple(peers_override)
            else:
                peers = eff_cluster.node_ids
            return extract_link_summary_from_cluster(eff_cluster, src_rank, peers)
        ws = max(2, int(world_size) if world_size is not None else ((n_peers_hint or 1) + 1))
        n_p = max(1, (n_peers_hint if n_peers_hint is not None else (ws - 1)))
        max_h = 1 if n_p <= 1 else 2
        resolved_bw, _ = _resolve_link_capability(
            link_gbs=link_gbs,
            link_latency_us=link_latency_us,
            cluster=eff_cluster,
            fabric=eff_fabric,
            transport_profile=eff_tp,
            node_arch=eff_node_arch,
            dma_caps=caps,
            require_bw=True,
            caller="solve_crossing_transports_for_dag",
        )
        bw = max(1e-6, float(resolved_bw))
        return CrossingLinkSummary(
            src_rank=src_rank,
            peer_ranks=tuple(r for r in range(ws) if r != src_rank)[:n_p],
            n_peers=n_p,
            min_hop=1,
            max_hop=max_h,
            n_relayed_peers=0 if max_h <= 1 else max(1, n_p - 1),
            n_direct_ports=1,
            min_hop_bw_gbs=bw,
            mp_bw_gbs=bw,
            extra_mp_hops=0,
            db_gather_bw_gbs=bw,
        )

    cid_seq = 0
    for idx, nd in enumerate(nodes):
        if isinstance(nd, AlgContractNode):
            bpe_w = default_bpe
            if nd.rhs in eb_map and nd.n > 0 and nd.k > 0:
                bpe_w = max(0.0, (float(eb_map[nd.rhs]) * 8.0) / float(nd.n * nd.k))
            tp = solve_tile_plan(eff_node_arch, nd.m, nd.n, nd.k, bpe=bpe_w)
            tile_plans[nd.node_id] = tp
            producer_tile[nd.out] = (int(nd.m), tp)
        elif isinstance(nd, AlgCrossingNode):
            n_bytes = float(eb_map.get(nd.node_id, eb_map.get(nd.src, float(nd.num_elems) * 2.0)))
            ppf = max(1, ceil(n_bytes / float(caps.page_bytes)))
            prod = producer_tile.get(nd.src)
            if prod is not None:
                m_val, tp = prod
                gx = max(1, (m_val + tp.tile_m - 1) // tp.tile_m)
                c_us = float(ed_map.get(nd.src, tp.est_us))
            else:
                gx = 1
                c_us = float(ed_map.get(nd.src, 0.0))
            cut_peers = tuple(dict.fromkeys((*nd.comm_cut_left, *nd.comm_cut_right)))
            if eff_cluster is not None and cut_peers:
                ls = extract_link_summary_from_cluster(eff_cluster, src_rank, cut_peers)
            else:
                ls = _fallback_link_summary(
                    peers_override=cut_peers if cut_peers else None,
                    n_peers_hint=max(1, len(cut_peers) - 1) if len(cut_peers) > 1 else None,
                )
            crossing_keys.append(nd.node_id)
            crossing_specs.append(
                CrossingSpec(
                    crossing_id=cid_seq,
                    pages_per_frame=ppf,
                    grid_x=gx,
                    compute_us=c_us,
                    link_summary=ls,
                )
            )
            cid_seq += 1
        elif hasattr(nd, "kind") and hasattr(nd, "u"):
            # MeshIRGraph IRNode path
            op_key = f"op_{idx}"
            u = nd.u
            attrs = getattr(nd, "attrs", {}) or {}
            kind_v = int(nd.kind)
            # Linear / WCodecLinear / MoE / AIR contraction compute nodes
            if kind_v in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
                if len(u) >= 3 and int(u[0]) > 0 and int(u[1]) > 0 and int(u[2]) > 0:
                    bpe_u = default_bpe * 8.0 if default_bpe <= 4.0 else default_bpe
                    if kind_v in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH) and len(u) >= 7:
                        b_bits = (int(u[6]) >> 22) & 0x7
                        if b_bits > 0:
                            bpe_u = float(b_bits)
                    tp = attrs.get("tile_plan")
                    if not isinstance(tp, TilePlan):
                        tp = solve_tile_plan(eff_node_arch, int(u[0]), int(u[1]), int(u[2]), bpe=bpe_u)
                    tile_plans[op_key] = tp
                    for out_nm in getattr(nd, "outputs", ()):
                        if out_nm is not None:
                            producer_tile[out_nm] = (int(u[0]), tp)
            elif kind_v in (MG_OP_MOE_GROUPED_WCODEC, MG_OP_MOE_GROUPED_WCODEC_PUBLISH):
                if len(u) >= 8 and int(u[0]) > 0 and int(u[1]) > 0 and int(u[7]) > 0:
                    tp = attrs.get("tile_plan")
                    if not isinstance(tp, TilePlan):
                        tp = solve_tile_plan(eff_node_arch, int(u[0]), int(u[1]), int(u[7]), bpe=default_bpe * 8.0 if default_bpe <= 4.0 else default_bpe)
                    tile_plans[op_key] = tp
                    for out_nm in getattr(nd, "outputs", ()):
                        if out_nm is not None:
                            producer_tile[out_nm] = (int(u[0]), tp)
            elif kind_v == MG_OP_AIR_KERNEL and "contract" in attrs:
                contract = attrs.get("contract")
                if (
                    contract is not None
                    and hasattr(contract, "M")
                    and hasattr(contract, "N")
                    and hasattr(contract, "K")
                ):
                    c_m = max(1, int(getattr(contract, "total_batch", 1)) * int(contract.M))
                    c_n = max(1, int(contract.N))
                    c_k = max(1, int(contract.K))
                    bpe_c = 16.0
                    b_dom = getattr(contract, "b_domain", None)
                    if b_dom is not None and callable(getattr(b_dom, "effective_bits_per_elem", None)):
                        try:
                            bpe_c = max(1.0, float(b_dom.effective_bits_per_elem()))
                        except Exception:
                            bpe_c = 16.0
                    else:
                        c_atom = getattr(contract, "compute_atom", None)
                        if c_atom is not None and hasattr(c_atom, "bits"):
                            bpe_c = max(1.0, float(c_atom.bits))
                        elif int(getattr(nd, "mg_dtype", 0)) == 2:
                            bpe_c = 32.0
                    tp = attrs.get("tile_plan")
                    if not isinstance(tp, TilePlan):
                        tp = solve_tile_plan(eff_node_arch, c_m, c_n, c_k, bpe=bpe_c)
                    tile_plans[op_key] = tp
                    for out_nm in getattr(nd, "outputs", ()):
                        if out_nm is not None:
                            producer_tile[out_nm] = (c_m, tp)
                            if c_m >= 64:
                                air_contract_producers.add(out_nm)
            cspec = getattr(nd, "crossing_spec", None)
            if cspec is not None or kind_v in _IMPLICIT_CROSSING_OPS:
                if cspec is not None:
                    n_el, esz, _wm, _is_arg = cspec
                    n_bytes = max(1, int(n_el)) * max(1, int(esz))
                elif kind_v in (MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE):
                    rows_e = max(1, int(u[1])) if len(u) > 1 else 1
                    cols_e = max(1, int(u[2])) if len(u) > 2 else 1
                    n_bytes = rows_e * cols_e * 2
                elif kind_v == MG_OP_HIER_SOFTMAX_REDUCE:
                    rows_h = max(1, int(u[0])) if len(u) > 0 else 1
                    cols_h = max(1, int(u[1])) if len(u) > 1 else 1
                    n_bytes = rows_h * cols_h * 2
                else:
                    rt = attrs.get("ring_transfer")
                    if rt is not None and getattr(rt, "nbytes", 0) > 0:
                        n_bytes = int(rt.nbytes)
                    else:
                        n_bytes = max(1, int(u[1]) if len(u) > 1 else 1) * int(caps.page_bytes)
                ppf = max(1, ceil(float(n_bytes) / float(caps.page_bytes)))
                tp_cur = tile_plans.get(op_key)
                if tp_cur is not None:
                    m_val = int(u[0]) if len(u) > 0 and int(u[0]) > 0 else 1
                    gx = max(1, (m_val + tp_cur.tile_m - 1) // tp_cur.tile_m)
                    c_us = tp_cur.est_us
                else:
                    gx = 1
                    c_us = 0.0
                    for in_nm in getattr(nd, "inputs", ()):
                        if in_nm in producer_tile:
                            m_val, tp_p = producer_tile[in_nm]
                            gx = max(1, (m_val + tp_p.tile_m - 1) // tp_p.tile_m)
                            c_us = tp_p.est_us
                            break
                pmask = int(attrs.get("crossing_peer_mask", 0))
                peers_from_mask: list[Any] | None = None
                if pmask != 0 and eff_cluster is not None:
                    peers_from_mask = [
                        eff_cluster.node_ids[r]
                        for r in range(len(eff_cluster.node_ids))
                        if (pmask >> r) & 1
                    ]
                elif kind_v == MG_OP_WEIGHT_RING_FETCH and eff_cluster is not None:
                    rt = attrs.get("ring_transfer")
                    donor = int(rt.donor_rank) if rt is not None else (int(u[0]) if len(u) > 0 else -1)
                    if 0 <= donor < len(eff_cluster.node_ids) and eff_cluster.node_ids[donor] != src_rank:
                        peers_from_mask = [src_rank, eff_cluster.node_ids[donor]]
                ls = _fallback_link_summary(peers_override=peers_from_mask)
                allow_dir = True
                allow_str = kind_v in _STRIP_ELIGIBLE_OPS
                if not allow_str and kind_v in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM):
                    nd_ins = getattr(nd, "inputs", ())
                    if nd_ins and nd_ins[0] in air_contract_producers:
                        allow_str = True
                crossing_keys.append(op_key)
                crossing_specs.append(
                    CrossingSpec(
                        crossing_id=cid_seq,
                        pages_per_frame=ppf,
                        grid_x=gx,
                        compute_us=c_us,
                        link_summary=ls,
                        allow_direct_ring=allow_dir,
                        allow_strips=allow_str,
                    )
                )
                cid_seq += 1

    crossing_plans: dict[str, CrossingTransportPlan] = {}
    if crossing_specs:
        solved = solve_graph_transport_plan(crossing_specs, caps)
        for key, plan in zip(crossing_keys, solved):
            crossing_plans[key] = plan

    return tile_plans, crossing_plans


@dataclass(frozen=True)
class JointSolvedPlan:
    """Coupled dual-price fixed-point solution spanning ``AlgIR -> CodedIR -> SolvedTileGraph``."""

    coded_ir: CodedIR
    solved_tile_graph: SolvedTileGraph
    timing_duals: dict[str, EdgeTimingDual]
    converged_iters: int
    predicted_makespan_us: float
    solved_tile_us: float
    converged: bool = True
    makespan_history_us: tuple[float, ...] = ()


def _seed_initial_alg_timings(
    alg_ir: AlgIR[Any],
    node_arch: NodeArch,
    *,
    dram_bw_gbs: float,
    link_gbs: float,
    link_latency_us: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Estimate initial per-edge latencies (us) and byte counts directly from ``AlgIR``."""
    from .codec_registry import DataDomain
    from .magnitude_ir import AlgContractNode, AlgCrossingNode, AlgOnlineMonoidNode

    eff_dram_bps = max(dram_bw_gbs * 1e9, 1.0)
    eff_link_bps = max(link_gbs * 1e9, 1.0)
    edge_us: dict[str, float] = {}
    edge_bytes: dict[str, float] = {}

    for vid, mv in alg_ir.values.items():
        if mv.is_measure_zero:
            edge_bytes[vid] = 0.0
            edge_us[vid] = 0.0
            continue
        bpe = 4.0 if mv.domain == DataDomain.WEIGHT else 16.0
        nbytes = float(mv.numel) * (bpe / 8.0)
        edge_bytes[vid] = nbytes
        edge_us[vid] = (nbytes / eff_dram_bps) * 1e6

    for nd in alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            rhs_val = alg_ir.values.get(nd.rhs)
            if rhs_val is not None and rhs_val.is_measure_zero:
                edge_bytes[nd.rhs] = 0.0
                edge_us[nd.rhs] = 0.0
                edge_us[nd.node_id] = 0.0
                continue
            w_bytes = edge_bytes.get(nd.rhs, float(nd.n * nd.k) * 0.5)
            bpe_w = (w_bytes * 8.0) / float(max(1, nd.n * nd.k))
            tp = solve_tile_plan(node_arch, nd.m, nd.n, nd.k, bpe=bpe_w)
            edge_bytes[nd.rhs] = w_bytes
            edge_us[nd.rhs] = float(tp.est_us)
            edge_us[nd.node_id] = float(tp.est_us)
        elif isinstance(nd, AlgOnlineMonoidNode):
            out_bytes = edge_bytes.get(nd.out, float(max(1, nd.reduce_extent)) * 2.0)
            edge_bytes.setdefault(nd.out, out_bytes)
            op_us = (out_bytes / eff_dram_bps) * 1e6
            edge_us[nd.node_id] = op_us
            edge_us[nd.out] = max(edge_us.get(nd.out, 0.0), op_us)
        elif isinstance(nd, AlgCrossingNode):
            src_val = alg_ir.values.get(nd.src)
            if src_val is not None and src_val.is_measure_zero:
                edge_bytes[nd.node_id] = 0.0
                edge_us[nd.node_id] = 0.0
            else:
                c_bytes = float(max(0, nd.num_elems)) * 2.0
                c_us = link_latency_us + (c_bytes / eff_link_bps) * 1e6
                edge_bytes[nd.node_id] = c_bytes
                edge_us[nd.node_id] = c_us

    return edge_us, edge_bytes


def _extract_solved_tile_timings(
    alg_ir: AlgIR[Any],
    coded_ir: CodedIR,
    solved_tg: SolvedTileGraph,
    *,
    dram_bw_gbs: float,
    link_gbs: float,
    link_latency_us: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Project lowered ``SolvedTileGraph`` edge byte counts and op latencies back onto ``AlgIR``."""
    from .magnitude_ir import AlgContractNode, AlgCrossingNode, AlgOnlineMonoidNode

    eff_dram_bps = max(dram_bw_gbs * 1e9, 1.0)
    eff_link_bps = max(link_gbs * 1e9, 1.0)

    edge_bytes: dict[str, float] = {}
    for eid, st_edge in solved_tg.edges.items():
        edge_bytes[eid] = float(st_edge.nbytes)
    for eid, rep in coded_ir.representations.items():
        if rep.is_measure_zero:
            edge_bytes[eid] = 0.0
        elif eid not in edge_bytes:
            mv = alg_ir.values.get(eid)
            numel = mv.numel if mv is not None else 0
            edge_bytes[eid] = float(numel) * (float(rep.effective_bpe) / 8.0)

    seam_us_by_out: dict[str, float] = {}
    seam_us_by_in: dict[str, float] = {}
    for op in solved_tg.ops:
        if op.is_inserted_seam:
            for out_e in op.out_edges:
                seam_us_by_out[out_e] = float(op.est_us)
            for in_e in op.in_edges:
                seam_us_by_in[in_e] = max(seam_us_by_in.get(in_e, 0.0), float(op.est_us))

    op_us_by_id: dict[str, float] = {}
    op_us_by_out: dict[str, float] = {}
    for op in solved_tg.ops:
        if op.is_inserted_seam:
            continue
        in_seam_us = sum(seam_us_by_out.get(ie, 0.0) for ie in op.in_edges)
        tot_us = float(op.est_us) + in_seam_us
        op_us_by_id[op.op_id] = tot_us
        for out_e in op.out_edges:
            op_us_by_out[out_e] = max(op_us_by_out.get(out_e, 0.0), tot_us)

    edge_us: dict[str, float] = {}
    for eid, nbytes in edge_bytes.items():
        edge_rep = coded_ir.representations.get(eid)
        if edge_rep is not None and edge_rep.is_measure_zero:
            edge_us[eid] = 0.0
        else:
            edge_us[eid] = (nbytes / eff_dram_bps) * 1e6 + seam_us_by_in.get(eid, 0.0)

    crossing_plans = getattr(coded_ir, "crossing_plans", None) or {}
    for nd in alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            rep_w = coded_ir.representations.get(nd.rhs)
            w_is_zero = (rep_w is not None and rep_w.is_measure_zero) or (
                edge_bytes.get(nd.rhs, 0.0) == 0.0
                and nd.rhs in alg_ir.values
                and alg_ir.values[nd.rhs].is_measure_zero
            )
            if w_is_zero:
                edge_bytes[nd.rhs] = 0.0
                edge_us[nd.rhs] = 0.0
                edge_us[nd.node_id] = 0.0
            else:
                op_us = op_us_by_id.get(nd.node_id, op_us_by_out.get(nd.out, 0.0))
                edge_us[nd.node_id] = op_us
                edge_us[nd.rhs] = max(edge_us.get(nd.rhs, 0.0), op_us)
        elif isinstance(nd, AlgOnlineMonoidNode):
            op_us = op_us_by_id.get(nd.node_id, op_us_by_out.get(nd.out, 0.0))
            edge_us[nd.node_id] = op_us
            edge_us[nd.out] = max(edge_us.get(nd.out, 0.0), op_us)
        elif isinstance(nd, AlgCrossingNode):
            rep_c = coded_ir.representations.get(nd.node_id)
            if rep_c is not None and rep_c.is_measure_zero:
                edge_bytes[nd.node_id] = 0.0
                edge_us[nd.node_id] = 0.0
            else:
                bpe_c = float(rep_c.effective_bpe) if rep_c is not None else 16.0
                c_bytes = float(max(0, nd.num_elems)) * (bpe_c / 8.0)
                edge_bytes[nd.node_id] = c_bytes
                c_plan = crossing_plans.get(nd.node_id)
                c_us = link_latency_us + (c_bytes / eff_link_bps) * 1e6
                if c_plan is not None and hasattr(c_plan, "est_us"):
                    c_us = max(c_us, float(c_plan.est_us))
                if nd.node_id in op_us_by_id:
                    c_us = max(c_us, op_us_by_id[nd.node_id])
                edge_us[nd.node_id] = c_us

    return edge_us, edge_bytes


def _summarize_timing_duals(
    duals: Mapping[str, EdgeTimingDual],
) -> dict[str, dict[str, Any]]:
    return {
        eid: {
            "shadow_price_us_per_byte": round(float(d.shadow_price_us_per_byte), 12),
            "slack_us": round(float(d.slack_us), 6),
            "contended_units": tuple(d.contended_units),
            "is_critical": bool(d.is_critical),
        }
        for eid, d in duals.items()
    }


def solve_joint_cluster_and_tile_graph(
    alg_ir: AlgIR[Any],
    node_arch: NodeArch,
    *,
    max_total_kl: float | None = 0.05,
    max_iters: int = 3,
    enforce_weight_basis: bool = True,
    temperature: float = 0.7,
    link_gbs: float | None = None,
    link_latency_us: float | None = None,
    cluster: ClusterGraph | None = None,
    fabric: Any = None,
    transport_profile: TransportProfile | None = None,
    dma_caps: DmaDriverCaps | None = None,
    src_rank: Any = 0,
    memory_budget_bytes: int | None = None,
    run_egraph: bool = True,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    convergence_tol_us: float = 1e-3,
) -> JointSolvedPlan:
    """Couple dual-price timing extraction, codec allocation, and ``SolvedTileGraph`` lowering.

    Iterates up to ``max_iters`` rounds of:
      1. ``extract_edge_timing_duals`` on ``alg_ir`` (or pre-supplied ``alg_ir.timing_duals``),
      2. ``codec_optimizer.solve_representations(alg_ir, target=node_arch, timing_duals=..., ...)``,
      3. ``graph_lowering_dp.compile_coded_ir_to_solved_tile_graph(coded_ir, node_arch, ...)``,
      4. Feedback of lowered tile-level edge byte sizes and op/seam latencies into a timing-dual
         refresh pass until critical-path makespan, critical edge set, and codec choices converge.
    """
    from .codec_optimizer import solve_representations
    from .graph_lowering_dp import compile_coded_ir_to_solved_tile_graph
    from .magnitude_ir import AlgCrossingNode

    dram_bw_gbs = max(node_arch.total_dram_bw_gbs * node_arch.mem_bw_efficiency, 1e-6)
    has_crossings = any(isinstance(nd, AlgCrossingNode) for nd in alg_ir.nodes)
    eff_link_gbs, eff_link_lat_us = _resolve_link_capability(
        link_gbs=link_gbs,
        link_latency_us=link_latency_us,
        cluster=cluster,
        fabric=fabric,
        transport_profile=transport_profile,
        node_arch=node_arch,
        dma_caps=dma_caps,
        require_bw=has_crossings,
        caller="solve_joint_cluster_and_tile_graph",
    )

    if alg_ir.timing_duals:
        cur_duals: dict[str, EdgeTimingDual] = dict(alg_ir.timing_duals)
        prev_makespan_us = 0.0
    else:
        init_us, init_bytes = _seed_initial_alg_timings(
            alg_ir,
            node_arch,
            dram_bw_gbs=dram_bw_gbs,
            link_gbs=eff_link_gbs,
            link_latency_us=eff_link_lat_us,
        )
        prev_makespan_us, cur_duals = extract_edge_timing_duals(
            alg_ir,
            init_us,
            init_bytes,
            dram_bw_gbs=dram_bw_gbs,
            link_gbs=eff_link_gbs if eff_link_gbs > 0.0 else None,
            link_latency_us=eff_link_lat_us,
            cluster=cluster,
            node_arch=node_arch,
            fabric=fabric,
            transport_profile=transport_profile,
            dma_caps=dma_caps,
        )

    n_iters = max(1, int(max_iters))
    coded_ir: CodedIR | None = None
    solved_tg: SolvedTileGraph | None = None
    makespan_history: list[float] = []
    prev_codec_sig: tuple[tuple[str, str], ...] | None = None
    prev_crit_sig: tuple[str, ...] | None = None
    final_makespan_us = prev_makespan_us
    converged = len(alg_ir.nodes) == 0
    iters_run = 0

    for it in range(1, n_iters + 1):
        iters_run = it
        coded_ir = solve_representations(
            alg_ir,
            target=node_arch,
            timing_duals=cur_duals if cur_duals else None,
            max_total_kl=max_total_kl,
            temperature=temperature,
            max_fixed_point_iters=1,
            link_gbs=eff_link_gbs if eff_link_gbs > 0.0 else (link_gbs if link_gbs is not None else 0.0),
            link_latency_us=eff_link_lat_us,
            cluster=cluster,
            dma_caps=dma_caps,
            src_rank=src_rank,
        )
        assert coded_ir is not None
        solved_tg = compile_coded_ir_to_solved_tile_graph(
            coded_ir,
            node_arch,
            input_names=input_names,
            output_names=output_names,
            memory_budget_bytes=memory_budget_bytes,
            enforce_weight_basis=enforce_weight_basis,
            run_egraph=run_egraph,
            timing_duals=cur_duals if cur_duals else None,
            cluster=cluster,
            dma_caps=dma_caps,
            fabric=fabric,
            transport_profile=transport_profile,
        )
        tile_us, tile_bytes = _extract_solved_tile_timings(
            alg_ir,
            coded_ir,
            solved_tg,
            dram_bw_gbs=dram_bw_gbs,
            link_gbs=eff_link_gbs,
            link_latency_us=eff_link_lat_us,
        )
        new_makespan_us, new_duals = extract_edge_timing_duals(
            alg_ir,
            tile_us,
            tile_bytes,
            dram_bw_gbs=dram_bw_gbs,
            link_gbs=eff_link_gbs if eff_link_gbs > 0.0 else None,
            link_latency_us=eff_link_lat_us,
            cluster=cluster,
            node_arch=node_arch,
            fabric=fabric,
            transport_profile=transport_profile,
            dma_caps=dma_caps,
        )
        if not new_duals and cur_duals:
            new_duals = dict(cur_duals)
            new_makespan_us = max(tile_us.values(), default=0.0)

        makespan_history.append(float(new_makespan_us))
        codec_sig = tuple((eid, repr(rep.codec)) for eid, rep in sorted(coded_ir.representations.items()))
        crit_sig = tuple(sorted(eid for eid, d in new_duals.items() if d.is_critical))

        cur_duals = new_duals
        final_makespan_us = float(new_makespan_us)

        if (
            it >= 2
            and codec_sig == prev_codec_sig
            and crit_sig == prev_crit_sig
            and abs(final_makespan_us - prev_makespan_us) <= float(convergence_tol_us)
        ):
            converged = True
            break

        prev_codec_sig = codec_sig
        prev_crit_sig = crit_sig
        prev_makespan_us = final_makespan_us

    assert coded_ir is not None and solved_tg is not None
    final_stg = replace(
        solved_tg,
        timing_duals_summary=_summarize_timing_duals(cur_duals) if cur_duals else None,
    )
    return JointSolvedPlan(
        coded_ir=coded_ir,
        solved_tile_graph=final_stg,
        timing_duals=dict(cur_duals),
        converged_iters=iters_run,
        predicted_makespan_us=final_makespan_us,
        solved_tile_us=float(final_stg.dp_plan.total_est_us),
        converged=converged,
        makespan_history_us=tuple(makespan_history),
    )
