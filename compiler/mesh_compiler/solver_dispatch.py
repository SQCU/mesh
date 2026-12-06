# SPDX-License-Identifier: Apache-2.0
"""Zero-Heuristic Multi-ISA Solver-Closed Lowering Dispatcher.

Implements Rule 3 of ``design/SPEC-parametric-aot-solver-closure.md``:
every lowering decision is solved AOT by ``pass_select_pareto_tile_plans`` over
the full feasible ``(LoweringISA, tile_shape, split_factor, stages)`` polytope
from ``NodeArch``, and lowered strictly via total discrete table lookup::

    EMITTERS[plan.lowering_isa](solved_prog, plan, node)

No emitter is allowed to ignore the solver's chosen ``LoweringISA``, tile
geometry, or split factor, and zero imperative numeric threshold branches
(``if M <= 64``, ``use_simdgroup_matrix=False`` defaults, etc.) exist here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any, Callable

from .basis_gauge_types import type_check_program
from .contract_ir import TensorAtom
from .graph_lowering_dp import SolvedTileGraph, SolvedTileOp
from .hardware_model import NodeArch
from .tile_monoid_ir import (
    ContractNode,
    LoweringISA,
    MapCoordNode,
    ParetoTilePlan,
    TileMonoidProgram,
    _extract_mixed_stratum_dims,
    pass_select_pareto_tile_plans,
    pass_split_reduction_axis,
)
from .vreg_verifier import KernelLaunchContract


@dataclass(frozen=True)
class IndirectGridSpec:
    """GPU-driven indirect threadgroup dispatch specification (zero host readback).

    Targets Metal ``MTLDispatchThreadgroupsIndirectArguments`` (3 x ``uint32``:
    ``{gx, gy, gz}``, 4-byte aligned offset) and CUDA indirect / conditional grid
    dispatch for ragged MoE, adaptive-K, depth-loop, and predicated ops.
    """

    indirect_edge: str
    offset_bytes: int = 0
    max_grid: tuple[int, int, int] = (1, 1, 1)
    predicate_edge: str | None = None
    ragged_offsets_edge: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.indirect_edge, str) or not self.indirect_edge.strip():
            raise ValueError(
                f"IndirectGridSpec.indirect_edge must be a non-empty string, got {self.indirect_edge!r}"
            )
        if (
            isinstance(self.offset_bytes, bool)
            or not isinstance(self.offset_bytes, int)
            or self.offset_bytes < 0
            or (self.offset_bytes % 4) != 0
        ):
            raise ValueError(
                f"IndirectGridSpec.offset_bytes must be a non-negative 4-byte-aligned int, got {self.offset_bytes!r}"
            )
        if len(self.max_grid) != 3 or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in self.max_grid
        ):
            raise ValueError(
                f"IndirectGridSpec.max_grid must be a 3-tuple of positive ints, got {self.max_grid!r}"
            )
        if self.predicate_edge is not None and not self.predicate_edge.strip():
            raise ValueError("IndirectGridSpec.predicate_edge must be None or non-empty")
        if self.ragged_offsets_edge is not None and not self.ragged_offsets_edge.strip():
            raise ValueError("IndirectGridSpec.ragged_offsets_edge must be None or non-empty")


def _coerce_attrs_dict(
    op_attrs: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
) -> dict[str, Any]:
    if op_attrs is None:
        return {}
    if isinstance(op_attrs, Mapping):
        return {str(k): v for k, v in op_attrs.items()}
    return {str(k): v for k, v in op_attrs}


def _parse_grid_triple(raw: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if raw is None:
        return default
    if isinstance(raw, (tuple, list)) and len(raw) == 3:
        vals = tuple(int(x) for x in raw)
        if all(v >= 1 for v in vals):
            return (vals[0], vals[1], vals[2])
    raise ValueError(f"Expected 3-tuple of positive ints for max_grid, got {raw!r}")


def extract_indirect_grid_spec(
    op_attrs: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
    tile_program: TileMonoidProgram | None = None,
) -> IndirectGridSpec | None:
    """Extract an ``IndirectGridSpec`` from op attributes and/or ``tile_program.indirect_domain``."""
    attrs = _coerce_attrs_dict(op_attrs)
    existing = attrs.get("indirect_grid_spec")
    if isinstance(existing, IndirectGridSpec):
        return existing

    meta: dict[str, Any] = (
        {str(k): v for k, v in tile_program.metadata}
        if tile_program is not None and tile_program.metadata
        else {}
    )
    meta_existing = meta.get("indirect_grid_spec")
    if isinstance(meta_existing, IndirectGridSpec):
        return meta_existing

    raw_ind = (
        attrs.get("indirect_grid_edge")
        or attrs.get("indirect_edge")
        or meta.get("indirect_grid_edge")
        or meta.get("indirect_edge")
    )
    raw_rag = attrs.get("ragged_offsets_edge") or meta.get("ragged_offsets_edge")
    raw_pred = attrs.get("predicate_edge") or meta.get("predicate_edge")
    raw_off = attrs.get(
        "indirect_offset_bytes",
        attrs.get("offset_bytes", meta.get("indirect_offset_bytes", 0)),
    )
    raw_max = (
        attrs.get("indirect_max_grid")
        or attrs.get("max_grid")
        or meta.get("indirect_max_grid")
    )

    default_max: tuple[int, int, int] = (1, 1, 1)
    ind_dom = tile_program.indirect_domain if tile_program is not None else None
    if ind_dom is not None:
        if not raw_rag and ind_dom.ragged_extent.offsets_buf:
            raw_rag = ind_dom.ragged_extent.offsets_buf
        if not raw_ind and ind_dom.ragged_extent.counts_buf:
            raw_ind = ind_dom.ragged_extent.counts_buf
        g_cnt = max(1, int(ind_dom.group_count))
        max_ext = max(1, int(ind_dom.ragged_extent.max_extent)) if ind_dom.ragged_extent.max_extent > 0 else 1
        default_max = (g_cnt, max_ext, 1)

    if not raw_ind:
        return None

    indirect_edge = str(raw_ind).strip()
    if not indirect_edge:
        return None
    pred_edge = str(raw_pred).strip() if raw_pred is not None and str(raw_pred).strip() else None
    rag_edge = str(raw_rag).strip() if raw_rag is not None and str(raw_rag).strip() else None
    offset_bytes = int(raw_off) if raw_off is not None else 0
    max_grid = _parse_grid_triple(raw_max, default_max)

    return IndirectGridSpec(
        indirect_edge=indirect_edge,
        offset_bytes=offset_bytes,
        max_grid=max_grid,
        predicate_edge=pred_edge,
        ragged_offsets_edge=rag_edge,
    )


@dataclass(frozen=True)
class LoweredDispatchArtifact:
    """Typed lowered artifact emitted strictly from a solver-chosen ``ParetoTilePlan``."""

    isa: LoweringISA
    plan: ParetoTilePlan
    node_name: str
    est_us: float
    stage_count: int
    kernel_names: tuple[str, ...]
    launch_contracts: tuple[KernelLaunchContract, ...]
    metallib_bytes: bytes | None = None
    cuda_sources: tuple[Any, ...] = ()
    aot_library: str | None = None
    aot_symbol: str | None = None
    air_reports: tuple[Any, ...] = ()
    frontier: tuple[ParetoTilePlan, ...] = ()
    metadata: tuple[tuple[str, Any], ...] = ()


EmitterFn = Callable[[TileMonoidProgram, ParetoTilePlan, NodeArch], LoweredDispatchArtifact]


def _require_in(val: int, allowed: tuple[int, ...], field: str, isa: LoweringISA) -> int:
    iv = int(val)
    if iv not in allowed:
        raise ValueError(
            f"Infeasible {field}={iv} for {isa.value}: expected one of {allowed}"
        )
    return iv


def _require_range(val: int, lo: int, hi: int, field: str, isa: LoweringISA) -> int:
    iv = int(val)
    if iv < lo or iv > hi:
        raise ValueError(
            f"Infeasible {field}={iv} for {isa.value}: expected in [{lo}, {hi}]"
        )
    return iv


def _require_ge(val: int, lo: int, field: str, isa: LoweringISA) -> int:
    iv = int(val)
    if iv < lo:
        raise ValueError(
            f"Infeasible {field}={iv} for {isa.value}: expected >= {lo}"
        )
    return iv


def _atom_to_nax_str(atom: TensorAtom) -> str:
    if atom is TensorAtom.BF16:
        return "bf16"
    if atom is TensorAtom.INT8_SYM:
        return "i8"
    if atom is TensorAtom.INT4_SYM:
        return "i4"
    raise ValueError(f"Unsupported NAX cooperative tensor atom: {atom}")


def _emit_apple_air_nax_fullk(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib
    from .air_target import resolve_air_capability

    cap = resolve_air_capability()
    if cap is None:
        raise RuntimeError("No Apple AIR capability available on host")
    a_atom = _atom_to_nax_str(prog.inputs[0].primary_atom)
    b_atom = _atom_to_nax_str(prog.inputs[1].primary_atom)
    bm = _require_in(int(plan.bm), (32, 64), "bm", LoweringISA.APPLE_AIR_NAX_FULLK)
    bn = _require_in(int(plan.bn), (32, 64), "bn", LoweringISA.APPLE_AIR_NAX_FULLK)
    nsg = _require_range(int(plan.num_subgroups), 1, 4, "num_subgroups", LoweringISA.APPLE_AIR_NAX_FULLK)
    _require_in(int(plan.split_factor), (1,), "split_factor", LoweringISA.APPLE_AIR_NAX_FULLK)
    kname = f"air_nax_fullk_{prog.name}_{bm}x{bn}_sg{nsg}"
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_fullk")
    spec = mb.emit_nax_fullk_gemm(
        kname,
        K=int(prog.k),
        N=int(prog.n),
        BM=bm,
        BN=bn,
        atom_a=a_atom,
        atom_b=b_atom,
        nsg=nsg,
        M_exact=int(prog.m),
    )
    mlib = compile_air_metallib(mb.build_ir(), cap, validate=True)
    kc = KernelLaunchContract(
        kernel_name=spec.name,
        required_block_dim=(spec.max_wg_size, 1, 1),
        min_smem_bytes=0,
        min_ptr_align_bytes=16,
    )
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_NAX_FULLK,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(spec.name,),
        launch_contracts=(kc,),
        metallib_bytes=mlib,
        frontier=prog.pareto_frontier,
    )


def _emit_apple_air_nax_ks4(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib
    from .air_target import resolve_air_capability

    cap = resolve_air_capability()
    if cap is None:
        raise RuntimeError("No Apple AIR capability available on host")
    _require_in(int(plan.bm), (32,), "bm", LoweringISA.APPLE_AIR_NAX_KS4)
    _require_in(int(plan.bn), (32,), "bn", LoweringISA.APPLE_AIR_NAX_KS4)
    _require_in(int(plan.num_subgroups), (4,), "num_subgroups", LoweringISA.APPLE_AIR_NAX_KS4)
    _require_in(int(plan.split_factor), (4,), "split_factor", LoweringISA.APPLE_AIR_NAX_KS4)
    a_atom = _atom_to_nax_str(prog.inputs[0].primary_atom)
    b_atom = _atom_to_nax_str(prog.inputs[1].primary_atom)
    kname = f"air_nax_ks4_{prog.name}_32x32"
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_ks4")
    spec = mb.emit_nax_ks4_32x32_gemm(
        kname,
        K=int(prog.k),
        N=int(prog.n),
        atom_a=a_atom,
        atom_b=b_atom,
        M_exact=int(prog.m),
    )
    mlib = compile_air_metallib(mb.build_ir(), cap, validate=True)
    kc = KernelLaunchContract(
        kernel_name=spec.name,
        required_block_dim=(spec.max_wg_size, 1, 1),
        min_smem_bytes=0,
        min_ptr_align_bytes=16,
    )
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_NAX_KS4,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(spec.name,),
        launch_contracts=(kc,),
        metallib_bytes=mlib,
        frontier=prog.pareto_frontier,
    )


def _emit_apple_air_nax_attn(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib
    from .air_target import resolve_air_capability
    from .contract_ir import StreamingSoftmaxContract, StreamingSoftmaxSchedule

    cap = resolve_air_capability()
    if cap is None:
        raise RuntimeError("No Apple AIR capability available on host")
    meta = dict(prog.metadata)
    b_dim = max(1, int(prog.batch))
    q_len = int(prog.m)
    kv_len = int(prog.k)
    d_k = int(meta.get("D_k", 128))
    d_v = int(meta.get("D_v", int(prog.n)))
    causal = bool(meta.get("causal", False))
    window_size = int(meta.get("window_size", 0))
    softcap = float(meta.get("softcap", 0.0))
    save_lse = bool(meta.get("save_lse", False))

    scale = 1.0 / math.sqrt(max(1, d_k))
    causal_diag = 1
    for body_node in prog.fold.body:
        if isinstance(body_node, MapCoordNode) and body_node.expr_kind == "score_mod":
            p_dict = dict(body_node.params)
            if "scale" in p_dict:
                scale = float(p_dict["scale"])
            if "causal_diag" in p_dict:
                causal_diag = int(p_dict["causal_diag"])

    qd = prog.inputs[0].domain
    kd = prog.inputs[1].domain
    vd = prog.inputs[2].domain
    bq = _require_in(int(plan.bm), (32, 64), "bm", LoweringISA.APPLE_AIR_NAX_ATTN)
    bkv = _require_in(int(plan.bk), (32, 64), "bk", LoweringISA.APPLE_AIR_NAX_ATTN)
    num_splits = _require_ge(int(plan.split_factor), 1, "split_factor", LoweringISA.APPLE_AIR_NAX_ATTN)
    if num_splits > 1 and (
        (num_splits & (num_splits - 1)) != 0
        or (kv_len % num_splits) != 0
        or kv_len < num_splits * bkv
    ):
        raise ValueError(
            f"Infeasible split_factor={num_splits} for {LoweringISA.APPLE_AIR_NAX_ATTN.value}: "
            f"must be a power-of-2 divisor of kv_len={kv_len} with kv_len >= split_factor * bk={bkv}"
        )
    pipeline_stages = _require_ge(int(plan.stages), 1, "stages", LoweringISA.APPLE_AIR_NAX_ATTN)

    sched = StreamingSoftmaxSchedule(
        bq=bq,
        bkv=bkv,
        full_dv_resident=(d_v <= 128),
        use_exp2=True,
        split_causal_loops=True,
        conditional_rescale=True,
        rescale_threshold=0.0,
        reverse_causal_grid=causal,
        pipeline_stages=pipeline_stages,
        num_warps=4,
        q_domain=qd,
        k_domain=kd,
        v_domain=vd,
        split_kv=num_splits,
        swizzle_bits=int(plan.swizzle_bits),
        tile_program=prog,
    )
    sc = StreamingSoftmaxContract(
        batch_dims=(b_dim,),
        batch_strides_q=(q_len * d_k,),
        batch_strides_k=(kv_len * d_k,),
        batch_strides_v=(kv_len * d_v,),
        batch_strides_o=(q_len * d_v,),
        Q_len=q_len,
        KV_len=kv_len,
        D_k=d_k,
        D_v=d_v,
        stride_q_m=d_k,
        stride_q_d=1,
        stride_k_l=d_k,
        stride_k_d=1,
        stride_v_l=d_v,
        stride_v_d=1,
        stride_o_m=d_v,
        stride_o_d=1,
        scale=scale,
        softcap=softcap,
        causal=causal,
        causal_diag=causal_diag,
        window_size=window_size,
        save_lse=save_lse,
        q_domain=qd,
        k_domain=kd,
        v_domain=vd,
        schedule=sched,
    )
    kname = f"air_nax_attn_{prog.name}_q{bq}_kv{bkv}_sk{num_splits}"
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_attn")
    spec1 = mb.emit_streaming_softmax(kname, sc, num_splits=num_splits)
    specs = [spec1]
    if num_splits > 1:
        spec2 = mb.emit_monoid_split_combine(
            f"{kname}_combine",
            total_batch=b_dim,
            Q_len=q_len,
            D_v=d_v,
            num_splits=num_splits,
        )
        specs.append(spec2)
    mlib = compile_air_metallib(mb.build_ir(), cap, validate=True)
    contracts = tuple(
        KernelLaunchContract(
            kernel_name=sp.name,
            required_block_dim=(sp.max_wg_size, 1, 1),
            min_smem_bytes=0,
            min_ptr_align_bytes=16,
        )
        for sp in specs
    )
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_NAX_ATTN,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=len(specs),
        kernel_names=tuple(sp.name for sp in specs),
        launch_contracts=contracts,
        metallib_bytes=mlib,
        frontier=prog.pareto_frontier,
    )


def _emit_apple_air_nax_mixed_stratum(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib
    from .air_target import resolve_air_capability

    cap = resolve_air_capability()
    if cap is None:
        raise RuntimeError("No Apple AIR capability available on host")
    dims = _extract_mixed_stratum_dims(prog)
    if dims is None:
        raise ValueError(f"Program {prog.name!r} is not a 2-stratum BF16 + INT8/INT4 contract")
    k_bf16, k_q, q_bits = dims
    scale = float(dict(prog.epilogue.params).get("alpha", 1.0))
    bm = _require_in(int(plan.bm), (32, 64), "bm", LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM)
    bn = _require_in(int(plan.bn), (32, 64), "bn", LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM)
    nsg = _require_range(int(plan.num_subgroups), 1, 4, "num_subgroups", LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM)
    split_factor = _require_in(int(plan.split_factor), (1, 4), "split_factor", LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM)
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_mixed_stratum")
    if split_factor == 4:
        _require_in(bm, (32,), "bm", LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM)
        _require_in(bn, (32,), "bn", LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM)
        _require_in(nsg, (4,), "num_subgroups", LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM)
        if k_q < 256 or (k_q % 64) != 0:
            raise ValueError(
                f"Infeasible split_factor=4 for {LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM.value}: "
                f"requires k_q >= 256 and k_q % 64 == 0, got k_q={k_q}"
            )
        kname = f"air_nax_mixed_ks4_{prog.name}_kb{k_bf16}_kq{k_q}_q{q_bits}"
        spec = mb.add_mixed_stratum_ks4_air(
            kname,
            M=int(prog.m),
            N=int(prog.n),
            K_bf16=k_bf16,
            K_q=k_q,
            q_bits=q_bits,
            scale=scale,
        )
    else:
        kname = f"air_nax_mixed_{prog.name}_kb{k_bf16}_kq{k_q}_q{q_bits}_{bm}x{bn}_sg{nsg}"
        spec = mb.add_mixed_stratum_contraction_air(
            kname,
            M=int(prog.m),
            N=int(prog.n),
            K_bf16=k_bf16,
            K_q=k_q,
            q_bits=q_bits,
            scale=scale,
            BM=bm,
            BN=bn,
            nsg=nsg,
        )
    mlib = compile_air_metallib(mb.build_ir(), cap, validate=True)
    kc = KernelLaunchContract(
        kernel_name=spec.name,
        required_block_dim=(spec.max_wg_size, 1, 1),
        min_smem_bytes=0,
        min_ptr_align_bytes=16,
    )
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(spec.name,),
        launch_contracts=(kc,),
        metallib_bytes=mlib,
        frontier=prog.pareto_frontier,
    )


def _emit_apple_air_nax_codec(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .tile_air_lowering import (
        compile_split_reduction_air_metallib,
        compile_tile_monoid_air_metallib,
    )

    _require_in(int(plan.bm), (32, 64), "bm", LoweringISA.APPLE_AIR_NAX_CODEC)
    _require_in(int(plan.bn), (32, 64), "bn", LoweringISA.APPLE_AIR_NAX_CODEC)
    _require_range(int(plan.num_subgroups), 1, 4, "num_subgroups", LoweringISA.APPLE_AIR_NAX_CODEC)
    splits = _require_ge(int(plan.split_factor), 1, "split_factor", LoweringISA.APPLE_AIR_NAX_CODEC)
    if splits > 1:
        split_plan = pass_split_reduction_axis(prog, splits=splits)
        if prog.weight_codec is not None or prog.kv_codec is not None:
            mlib, reps = compile_tile_monoid_air_metallib(
                (split_plan.stage1_partial_prog, split_plan.stage2_combine_prog),
                weight_codec=(prog.weight_codec, None),
                kv_codec=(prog.kv_codec, None),
                use_matrix_units=(True, False),
            )
        else:
            mlib, reps = compile_split_reduction_air_metallib(split_plan)
    else:
        mlib, reps = compile_tile_monoid_air_metallib(
            [prog],
            weight_codec=prog.weight_codec,
            kv_codec=prog.kv_codec,
            use_matrix_units=True,
        )
    contracts = tuple(r.launch_contract for r in reps if r.launch_contract is not None)
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_NAX_CODEC,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=len(reps),
        kernel_names=tuple(r.kernel_name for r in reps),
        launch_contracts=contracts,
        metallib_bytes=mlib,
        air_reports=tuple(reps),
        frontier=prog.pareto_frontier,
    )


def _emit_apple_air_sg8x8(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .tile_air_lowering import compile_tile_monoid_air_metallib

    _require_in(int(plan.split_factor), (1,), "split_factor", LoweringISA.APPLE_AIR_SG8X8)
    mlib, reps = compile_tile_monoid_air_metallib([prog], use_simdgroup_matrix=True)
    contracts = tuple(r.launch_contract for r in reps if r.launch_contract is not None)
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_SG8X8,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=len(reps),
        kernel_names=tuple(r.kernel_name for r in reps),
        launch_contracts=contracts,
        metallib_bytes=mlib,
        air_reports=tuple(reps),
        frontier=prog.pareto_frontier,
    )


def _emit_apple_air_split_reduce(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .tile_air_lowering import compile_split_reduction_air_metallib

    splits = _require_ge(int(plan.split_factor), 2, "split_factor", LoweringISA.APPLE_AIR_SPLIT_REDUCE)
    split_plan = pass_split_reduction_axis(prog, splits=splits)
    mlib, reps = compile_split_reduction_air_metallib(split_plan)
    contracts = tuple(r.launch_contract for r in reps if r.launch_contract is not None)
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_SPLIT_REDUCE,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=len(reps),
        kernel_names=tuple(r.kernel_name for r in reps),
        launch_contracts=contracts,
        metallib_bytes=mlib,
        air_reports=tuple(reps),
        frontier=prog.pareto_frontier,
    )


def _emit_apple_air_c2_chunked(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .tile_air_lowering import compile_chunked_c2_affine_scan_air_metallib

    splits = _require_ge(int(plan.split_factor), 2, "split_factor", LoweringISA.APPLE_AIR_C2_CHUNKED)
    mlib, reps = compile_chunked_c2_affine_scan_air_metallib(prog, splits=splits)
    contracts = tuple(r.launch_contract for r in reps if r.launch_contract is not None)
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_C2_CHUNKED,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=len(reps),
        kernel_names=tuple(r.kernel_name for r in reps),
        launch_contracts=contracts,
        metallib_bytes=mlib,
        air_reports=tuple(reps),
        frontier=prog.pareto_frontier,
    )


def _emit_apple_air_simt(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .tile_air_lowering import compile_tile_monoid_air_metallib

    _require_ge(int(plan.split_factor), 1, "split_factor", LoweringISA.APPLE_AIR_SIMT)
    mlib, reps = compile_tile_monoid_air_metallib([prog], use_simdgroup_matrix=False)
    contracts = tuple(r.launch_contract for r in reps if r.launch_contract is not None)
    return LoweredDispatchArtifact(
        isa=LoweringISA.APPLE_AIR_SIMT,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=len(reps),
        kernel_names=tuple(r.kernel_name for r in reps),
        launch_contracts=contracts,
        metallib_bytes=mlib,
        air_reports=tuple(reps),
        frontier=prog.pareto_frontier,
    )


def _emit_apple_ane(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    isa = LoweringISA.APPLE_ANE
    if plan.lowering_isa is not isa:
        raise ValueError(
            f"Mismatched plan.lowering_isa={plan.lowering_isa.value!r} for {isa.value}"
        )
    contracts = [n for n in prog.fold.body if isinstance(n, ContractNode)]
    if len(contracts) != 1 or len(prog.inputs) < 2:
        raise ValueError(
            f"{isa.value} requires a single dense ContractNode with >=2 inputs; got "
            f"contracts={len(contracts)}, inputs={len(prog.inputs)}"
        )
    bm = _require_ge(int(plan.bm), 16, "bm", isa)
    bn = _require_ge(int(plan.bn), 16, "bn", isa)
    bk = _require_ge(int(plan.bk), 16, "bk", isa)
    _require_in(int(plan.split_factor), (1,), "split_factor", isa)
    a_atom = prog.inputs[0].primary_atom
    b_atom = prog.inputs[1].primary_atom
    if b_atom is TensorAtom.INT4_SYM:
        create_sym, exec_sym, dtype_tag = (
            "mesh_as4_ane_create_w4a8",
            "mesh_as4_ane_exec_w8a8",
            "w4a8",
        )
    elif a_atom is TensorAtom.INT8_SYM or b_atom is TensorAtom.INT8_SYM:
        create_sym, exec_sym, dtype_tag = (
            "mesh_as4_ane_create_w8a8",
            "mesh_as4_ane_exec_w8a8",
            "w8a8",
        )
    elif a_atom is TensorAtom.BF16 and b_atom is TensorAtom.BF16:
        create_sym, exec_sym, dtype_tag = (
            "mesh_as4_ane_create_fp16",
            "mesh_as4_ane_exec_fp16",
            "fp16",
        )
    else:
        raise ValueError(
            f"Unsupported {isa.value} operand atoms: ({a_atom.value}, {b_atom.value})"
        )
    kname = (
        f"apple_ane_{dtype_tag}_{prog.name}"
        f"_m{int(prog.m)}_n{int(prog.n)}_k{int(prog.k)}_{bm}x{bn}x{bk}"
    )
    kc = KernelLaunchContract(
        kernel_name=kname,
        required_block_dim=(1, 1, 1),
        min_smem_bytes=0,
        min_ptr_align_bytes=64,
    )
    return LoweredDispatchArtifact(
        isa=isa,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(kname,),
        launch_contracts=(kc,),
        aot_library="libmesh-as4-ane.dylib",
        aot_symbol=exec_sym,
        frontier=prog.pareto_frontier,
        metadata=(
            ("engine", "apple_ane"),
            ("create_symbol", create_sym),
            ("exec_symbol", exec_sym),
            ("dtype_tag", dtype_tag),
            ("m", int(prog.m)),
            ("n", int(prog.n)),
            ("k", int(prog.k)),
            ("bm", bm),
            ("bn", bn),
            ("bk", bk),
            ("split_factor", int(plan.split_factor)),
            ("a_atom", a_atom.value),
            ("b_atom", b_atom.value),
        ),
    )


def _emit_apple_sme2(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    isa = LoweringISA.APPLE_SME2
    if plan.lowering_isa is not isa:
        raise ValueError(
            f"Mismatched plan.lowering_isa={plan.lowering_isa.value!r} for {isa.value}"
        )
    contracts = [n for n in prog.fold.body if isinstance(n, ContractNode)]
    if len(contracts) != 1 or len(prog.inputs) < 2:
        raise ValueError(
            f"{isa.value} requires a single dense ContractNode with >=2 inputs; got "
            f"contracts={len(contracts)}, inputs={len(prog.inputs)}"
        )
    bm = _require_ge(int(plan.bm), 16, "bm", isa)
    bn = _require_ge(int(plan.bn), 16, "bn", isa)
    bk = _require_ge(int(plan.bk), 16, "bk", isa)
    _require_in(int(plan.split_factor), (1,), "split_factor", isa)
    a_atom = prog.inputs[0].primary_atom
    b_atom = prog.inputs[1].primary_atom
    if b_atom is TensorAtom.INT4_SYM:
        pack_sym, exec_sym, dtype_tag = (
            "mesh_sme2_pack_w_i4",
            "mesh_sme2_gemm_i8_bf16",
            "i4_bf16",
        )
    elif a_atom is TensorAtom.INT8_SYM or b_atom is TensorAtom.INT8_SYM:
        pack_sym, exec_sym, dtype_tag = (
            "mesh_sme2_pack_w_i8",
            "mesh_sme2_gemm_i8_bf16",
            "i8_bf16",
        )
    elif a_atom is TensorAtom.BF16 and b_atom is TensorAtom.BF16:
        pack_sym, exec_sym, dtype_tag = (
            "mesh_sme2_pack_w_bf16",
            "mesh_sme2_gemm_bf16",
            "bf16",
        )
    else:
        raise ValueError(
            f"Unsupported {isa.value} operand atoms: ({a_atom.value}, {b_atom.value})"
        )
    kname = (
        f"apple_sme2_{dtype_tag}_{prog.name}"
        f"_m{int(prog.m)}_n{int(prog.n)}_k{int(prog.k)}_{bm}x{bn}x{bk}"
    )
    kc = KernelLaunchContract(
        kernel_name=kname,
        required_block_dim=(1, 1, 1),
        min_smem_bytes=0,
        min_ptr_align_bytes=64,
    )
    return LoweredDispatchArtifact(
        isa=isa,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(kname,),
        launch_contracts=(kc,),
        aot_library="libmesh-sme2.dylib",
        aot_symbol=exec_sym,
        frontier=prog.pareto_frontier,
        metadata=(
            ("engine", "apple_sme2"),
            ("pack_symbol", pack_sym),
            ("exec_symbol", exec_sym),
            ("dtype_tag", dtype_tag),
            ("m", int(prog.m)),
            ("n", int(prog.n)),
            ("k", int(prog.k)),
            ("bm", bm),
            ("bn", bn),
            ("bk", bk),
            ("split_factor", int(plan.split_factor)),
            ("a_atom", a_atom.value),
            ("b_atom", b_atom.value),
        ),
    )


def _emit_sm120_aot_fa4(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    _require_in(int(plan.bm), (64, 128), "bm", LoweringISA.SM120_AOT_FA4)
    _require_in(int(plan.bk), (64,), "bk", LoweringISA.SM120_AOT_FA4)
    _require_in(int(plan.split_factor), (1,), "split_factor", LoweringISA.SM120_AOT_FA4)
    kc = KernelLaunchContract(
        kernel_name="sm120_launch_fa4_bf16",
        required_block_dim=(128, 1, 1),
        min_smem_bytes=plan.sram_bytes,
        min_ptr_align_bytes=16,
    )
    return LoweredDispatchArtifact(
        isa=LoweringISA.SM120_AOT_FA4,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=("sm120_launch_fa4_bf16",),
        launch_contracts=(kc,),
        aot_library="libsm120_fa4_ops.so",
        aot_symbol="sm120_launch_fa4_bf16",
        frontier=prog.pareto_frontier,
    )


def _is_fp8_contract(prog: TileMonoidProgram) -> bool:
    contracts = [n for n in prog.fold.body if isinstance(n, ContractNode)]
    if not contracts:
        return False
    a_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else a_atom
    return a_atom is TensorAtom.FP8_E4M3 and b_atom is TensorAtom.FP8_E4M3


def _prog_act_codomain(prog: TileMonoidProgram) -> str:
    if not prog.inputs:
        return "bf16"
    a_atom = prog.inputs[0].primary_atom
    if a_atom is TensorAtom.FP8_E4M3:
        return "fp8"
    if a_atom is TensorAtom.INT8_SYM:
        return "i8"
    return "bf16"


def _emit_sm120_tc_jit_unsplit(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .sm120_tc_jit import lower_tc_fp8_gemm_to_sm120_cuda, lower_tc_gemm_to_sm120_cuda

    isa = LoweringISA.SM120_TC_JIT_UNSPLIT
    bm = _require_in(int(plan.bm), (64, 128), "bm", isa)
    bn = _require_in(int(plan.bn), (64, 128), "bn", isa)
    stages = _require_range(int(plan.stages), 2, 3, "stages", isa)
    _require_in(int(plan.split_factor), (1,), "split_factor", isa)
    is_fp8 = prog.weight_codec is None and _is_fp8_contract(prog)
    allowed_bk: tuple[int, ...] = (64,) if (prog.weight_codec is not None or is_fp8) else (32, 64)
    bk = _require_in(int(plan.bk), allowed_bk, "bk", isa)
    if is_fp8:
        src = lower_tc_fp8_gemm_to_sm120_cuda(prog, bm=bm, bn=bn, bk=bk, stages=stages)
    else:
        src = lower_tc_gemm_to_sm120_cuda(
            prog,
            bm=bm,
            bn=bn,
            bk=bk,
            stages=stages,
            weight_codec=prog.weight_codec,
            act_codomain=_prog_act_codomain(prog),
        )
    kc = src.launch_contract
    assert kc is not None
    return LoweredDispatchArtifact(
        isa=LoweringISA.SM120_TC_JIT_UNSPLIT,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(src.kernel_name,),
        launch_contracts=(kc,),
        cuda_sources=(src,),
        frontier=prog.pareto_frontier,
    )


def _emit_sm120_tc_jit_splitk(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .sm120_tc_jit import lower_tc_splitk_gemm_to_sm120_cuda

    isa = LoweringISA.SM120_TC_JIT_SPLITK
    bm = _require_in(int(plan.bm), (64, 128), "bm", isa)
    bn = _require_in(int(plan.bn), (64, 128), "bn", isa)
    allowed_bk: tuple[int, ...] = (64,) if prog.weight_codec is not None else (32, 64)
    bk = _require_in(int(plan.bk), allowed_bk, "bk", isa)
    splits = _require_ge(int(plan.split_factor), 2, "split_factor", isa)
    stages = _require_range(int(plan.stages), 2, 3, "stages", isa)
    s1, s2 = lower_tc_splitk_gemm_to_sm120_cuda(
        prog,
        split_k=splits,
        bm=bm,
        bn=bn,
        bk=bk,
        stages=stages,
        weight_codec=prog.weight_codec,
        act_codomain=_prog_act_codomain(prog),
    )
    assert s1.launch_contract is not None and s2.launch_contract is not None
    return LoweredDispatchArtifact(
        isa=LoweringISA.SM120_TC_JIT_SPLITK,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=2,
        kernel_names=(s1.kernel_name, s2.kernel_name),
        launch_contracts=(s1.launch_contract, s2.launch_contract),
        cuda_sources=(s1, s2),
        frontier=prog.pareto_frontier,
    )


def _emit_sm120_tc_fa(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .sm120_tc_jit import lower_tc_fa_to_sm120_cuda

    bq = _require_in(int(plan.bm), (64,), "bm", LoweringISA.SM120_TC_FA)
    bkv = _require_in(int(plan.bk), (32, 64), "bk", LoweringISA.SM120_TC_FA)
    _require_in(int(plan.split_factor), (1,), "split_factor", LoweringISA.SM120_TC_FA)
    src = lower_tc_fa_to_sm120_cuda(prog, bq=bq, bkv=bkv)
    assert src.launch_contract is not None
    return LoweredDispatchArtifact(
        isa=LoweringISA.SM120_TC_FA,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(src.kernel_name,),
        launch_contracts=(src.launch_contract,),
        cuda_sources=(src,),
        frontier=prog.pareto_frontier,
    )


def _emit_sm120_tc_splitkv_fa(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .sm120_tc_jit import lower_tc_splitkv_fa_to_sm120_cuda

    bq = _require_in(int(plan.bm), (64,), "bm", LoweringISA.SM120_TC_SPLITKV_FA)
    bkv = _require_in(int(plan.bk), (32, 64), "bk", LoweringISA.SM120_TC_SPLITKV_FA)
    splits = _require_ge(int(plan.split_factor), 2, "split_factor", LoweringISA.SM120_TC_SPLITKV_FA)
    s1, s2 = lower_tc_splitkv_fa_to_sm120_cuda(prog, split_kv=splits, bq=bq, bkv=bkv)
    assert s1.launch_contract is not None and s2.launch_contract is not None
    return LoweredDispatchArtifact(
        isa=LoweringISA.SM120_TC_SPLITKV_FA,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=2,
        kernel_names=(s1.kernel_name, s2.kernel_name),
        launch_contracts=(s1.launch_contract, s2.launch_contract),
        cuda_sources=(s1, s2),
        frontier=prog.pareto_frontier,
    )


def _emit_sm120_c2_chunked(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .sm120_jit_codegen import lower_chunked_c2_affine_scan_to_sm120_cuda

    splits = _require_ge(int(plan.split_factor), 2, "split_factor", LoweringISA.SM120_C2_CHUNKED)
    s1, s2 = lower_chunked_c2_affine_scan_to_sm120_cuda(prog, splits=splits)
    assert s1.launch_contract is not None and s2.launch_contract is not None
    return LoweredDispatchArtifact(
        isa=LoweringISA.SM120_C2_CHUNKED,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=2,
        kernel_names=(s1.kernel_name, s2.kernel_name),
        launch_contracts=(s1.launch_contract, s2.launch_contract),
        cuda_sources=(s1, s2),
        frontier=prog.pareto_frontier,
    )


def _emit_sm120_simt_jit(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .sm120_jit_codegen import lower_tile_monoid_to_sm120_cuda

    _require_ge(int(plan.split_factor), 1, "split_factor", LoweringISA.SM120_SIMT_JIT)
    src = lower_tile_monoid_to_sm120_cuda(prog)
    assert src.launch_contract is not None
    return LoweredDispatchArtifact(
        isa=LoweringISA.SM120_SIMT_JIT,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(src.kernel_name,),
        launch_contracts=(src.launch_contract,),
        cuda_sources=(src,),
        frontier=prog.pareto_frontier,
    )


def _emit_sm120_vreg_sass(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .sm120_kernels import build_fused_add_rmsnorm_bf16_cubin
    from .sm120_moe_sass import build_moe_nvfp4_grouped_cubin

    _require_ge(int(plan.split_factor), 1, "split_factor", LoweringISA.SM120_VREG_SASS)

    if prog.indirect_domain is not None and prog.indirect_domain.mode == "grouped_moe":
        cubin = build_moe_nvfp4_grouped_cubin(fc1=True)
    else:
        cubin = build_fused_add_rmsnorm_bf16_cubin()
    assert cubin.launch_contract is not None
    return LoweredDispatchArtifact(
        isa=LoweringISA.SM120_VREG_SASS,
        plan=plan,
        node_name=node.sku_id,
        est_us=plan.est_us,
        stage_count=1,
        kernel_names=(cubin.name,),
        launch_contracts=(cubin.launch_contract,),
        cuda_sources=(cubin,),
        frontier=prog.pareto_frontier,
    )


EMITTERS: dict[LoweringISA, EmitterFn] = {
    LoweringISA.APPLE_AIR_NAX_FULLK: _emit_apple_air_nax_fullk,
    LoweringISA.APPLE_AIR_NAX_KS4: _emit_apple_air_nax_ks4,
    LoweringISA.APPLE_AIR_NAX_ATTN: _emit_apple_air_nax_attn,
    LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM: _emit_apple_air_nax_mixed_stratum,
    LoweringISA.APPLE_AIR_NAX_CODEC: _emit_apple_air_nax_codec,
    LoweringISA.APPLE_AIR_SG8X8: _emit_apple_air_sg8x8,
    LoweringISA.APPLE_AIR_SPLIT_REDUCE: _emit_apple_air_split_reduce,
    LoweringISA.APPLE_AIR_C2_CHUNKED: _emit_apple_air_c2_chunked,
    LoweringISA.APPLE_AIR_SIMT: _emit_apple_air_simt,
    LoweringISA.APPLE_ANE: _emit_apple_ane,
    LoweringISA.APPLE_SME2: _emit_apple_sme2,
    LoweringISA.SM120_AOT_FA4: _emit_sm120_aot_fa4,
    LoweringISA.SM120_TC_JIT_UNSPLIT: _emit_sm120_tc_jit_unsplit,
    LoweringISA.SM120_TC_JIT_SPLITK: _emit_sm120_tc_jit_splitk,
    LoweringISA.SM120_TC_FA: _emit_sm120_tc_fa,
    LoweringISA.SM120_TC_SPLITKV_FA: _emit_sm120_tc_splitkv_fa,
    LoweringISA.SM120_C2_CHUNKED: _emit_sm120_c2_chunked,
    LoweringISA.SM120_SIMT_JIT: _emit_sm120_simt_jit,
    LoweringISA.SM120_VREG_SASS: _emit_sm120_vreg_sass,
}

assert set(EMITTERS.keys()) == set(LoweringISA), "Incomplete LoweringISA emitter table"


def solve_and_lower(
    prog: TileMonoidProgram,
    node: NodeArch,
    *,
    measure_fn: Callable[[ParetoTilePlan], float] | None = None,
) -> LoweredDispatchArtifact:
    """Solve the optimal ``(LoweringISA, tile_shape, split_factor)`` on ``node`` and lower strictly via ``EMITTERS``."""
    type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
    solved = pass_select_pareto_tile_plans(prog, node, measure_fn=measure_fn)
    plan = solved.selected_plan
    if plan is None:
        raise RuntimeError(f"No feasible lowering plan for {prog.name!r} on {node.sku_id!r}")
    return EMITTERS[plan.lowering_isa](solved, plan, node)


@dataclass(frozen=True)
class LoweredSolvedGraph:
    """Total lowered dispatch bundle produced from a ``SolvedTileGraph``."""

    node_sku: str
    solved_graph: Any
    artifacts: tuple[tuple[str, LoweredDispatchArtifact], ...]
    total_est_us: float
    total_arena_bytes: int
    fused_seam_count: int
    materialized_seam_count: int


def _resolve_op_tile_program(op: SolvedTileOp, solved: SolvedTileGraph) -> TileMonoidProgram:
    """Return the pre-lifted ``TileMonoidProgram`` for ``op`` (fail-closed, zero lifting)."""
    del solved
    prog: TileMonoidProgram | None = op.tile_program
    if prog is None:
        raise ValueError(
            f"SolvedTileOp {op.op_id!r} (kind={op.op_kind!r}) has no pre-lifted TileMonoidProgram"
        )
    if op.fused_epilogue_ops and not dict(prog.metadata).get("epilogue_op_kinds"):
        new_meta = tuple((k, v) for k, v in prog.metadata if k != "epilogue_op_kinds") + (
            ("epilogue_op_kinds", op.fused_epilogue_ops),
        )
        prog = replace(prog, metadata=new_meta)
    return prog


def lower_solved_tile_graph(
    solved: SolvedTileGraph,
    node: NodeArch,
    *,
    measure_fn: Callable[[Any], float] | None = None,
) -> LoweredSolvedGraph:
    """Totally lower every pre-lifted, pre-solved op in ``solved.ops`` strictly via ``EMITTERS``."""
    lowered: list[tuple[str, LoweredDispatchArtifact]] = []
    for op in solved.ops:
        prog = _resolve_op_tile_program(op, solved)
        plan = op.plan
        if plan is None:
            raise ValueError(
                f"SolvedTileOp {op.op_id!r} (kind={op.op_kind!r}) has no solved ParetoTilePlan"
            )
        if plan.lowering_isa is not op.lowering_isa:
            raise ValueError(
                f"SolvedTileOp {op.op_id!r} ISA mismatch: "
                f"op.lowering_isa={op.lowering_isa.value!r} != plan.lowering_isa={plan.lowering_isa.value!r}"
            )
        type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
        if measure_fn is not None:
            plan = replace(plan, est_us=round(float(measure_fn(plan)), 3))
        art = EMITTERS[op.lowering_isa](prog, plan, node)
        lowered.append((op.op_id, art))
    return LoweredSolvedGraph(
        node_sku=node.sku_id,
        solved_graph=solved,
        artifacts=tuple(lowered),
        total_est_us=float(solved.dp_plan.total_est_us),
        total_arena_bytes=int(solved.total_arena_bytes),
        fused_seam_count=int(solved.fused_seam_count),
        materialized_seam_count=int(solved.materialized_seam_count),
    )


__all__ = [
    "EMITTERS",
    "EmitterFn",
    "IndirectGridSpec",
    "LoweredDispatchArtifact",
    "LoweredSolvedGraph",
    "extract_indirect_grid_spec",
    "lower_solved_tile_graph",
    "solve_and_lower",
]
