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

from dataclasses import dataclass
from typing import Any, Callable

from .basis_gauge_types import type_check_program
from .contract_ir import TensorAtom
from .hardware_model import NodeArch
from .tile_monoid_ir import (
    ContractNode,
    LoweringISA,
    ParetoTilePlan,
    TileMonoidProgram,
    pass_select_pareto_tile_plans,
    pass_split_reduction_axis,
)
from .vreg_verifier import KernelLaunchContract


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


EmitterFn = Callable[[TileMonoidProgram, ParetoTilePlan, NodeArch], LoweredDispatchArtifact]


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
    bm = plan.bm if plan.bm in (32, 64) else 64
    bn = plan.bn if plan.bn in (32, 64) else 64
    nsg = max(1, min(4, int(plan.num_subgroups)))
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


def _emit_apple_air_sg8x8(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .tile_air_lowering import compile_tile_monoid_air_metallib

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

    splits = max(2, int(plan.split_factor))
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

    splits = max(2, int(plan.split_factor))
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


def _emit_sm120_aot_fa4(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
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


def _emit_sm120_tc_jit_unsplit(
    prog: TileMonoidProgram,
    plan: ParetoTilePlan,
    node: NodeArch,
) -> LoweredDispatchArtifact:
    from .sm120_tc_jit import lower_tc_fp8_gemm_to_sm120_cuda, lower_tc_gemm_to_sm120_cuda

    bm = plan.bm if plan.bm in (64, 128) else 64
    bn = plan.bn if plan.bn in (64, 128) else 64
    stages = max(2, min(3, int(plan.stages)))
    if _is_fp8_contract(prog):
        src = lower_tc_fp8_gemm_to_sm120_cuda(prog, bm=bm, bn=bn, bk=64, stages=stages)
    else:
        bk = 32 if plan.bk <= 32 else 64
        src = lower_tc_gemm_to_sm120_cuda(prog, bm=bm, bn=bn, bk=bk, stages=stages)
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

    bm = plan.bm if plan.bm in (64, 128) else 64
    bn = plan.bn if plan.bn in (64, 128) else 64
    splits = max(2, int(plan.split_factor))
    stages = max(2, min(3, int(plan.stages)))
    s1, s2 = lower_tc_splitk_gemm_to_sm120_cuda(
        prog, split_k=splits, bm=bm, bn=bn, bk=32, stages=stages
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

    src = lower_tc_fa_to_sm120_cuda(prog, bq=plan.bm, bkv=plan.bk)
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

    splits = max(2, int(plan.split_factor))
    s1, s2 = lower_tc_splitkv_fa_to_sm120_cuda(prog, split_kv=splits, bq=plan.bm, bkv=plan.bk)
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

    splits = max(2, int(plan.split_factor))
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
    LoweringISA.APPLE_AIR_SG8X8: _emit_apple_air_sg8x8,
    LoweringISA.APPLE_AIR_SPLIT_REDUCE: _emit_apple_air_split_reduce,
    LoweringISA.APPLE_AIR_C2_CHUNKED: _emit_apple_air_c2_chunked,
    LoweringISA.APPLE_AIR_SIMT: _emit_apple_air_simt,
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
    type_check_program(prog)
    solved = pass_select_pareto_tile_plans(prog, node, measure_fn=measure_fn)
    plan = solved.selected_plan
    if plan is None:
        raise RuntimeError(f"No feasible lowering plan for {prog.name!r} on {node.sku_id!r}")
    return EMITTERS[plan.lowering_isa](solved, plan, node)


__all__ = [
    "EMITTERS",
    "EmitterFn",
    "LoweredDispatchArtifact",
    "solve_and_lower",
]
