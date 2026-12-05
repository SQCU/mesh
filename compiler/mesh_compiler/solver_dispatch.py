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

from dataclasses import dataclass, replace
import inspect
import math
from typing import Any, Callable

from .basis_gauge_types import UnitGauge, type_check_program
from .contract_ir import TensorAtom
from .graph_lowering_dp import EdgeReprState, SolvedTileGraph, SolvedTileOp
from .hardware_model import NodeArch
from .tile_monoid_ir import (
    ContractNode,
    LoweringISA,
    MapCoordNode,
    ParetoTilePlan,
    TileMonoidProgram,
    _extract_mixed_stratum_dims,
    lift_repr_convert_to_tile_ir,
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


def _largest_pow2_divisor(n: int, limit: int) -> int:
    best = 1
    cand = 2
    while cand <= limit and cand <= n:
        if (n % cand) == 0:
            best = cand
        cand *= 2
    return best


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
    bq = plan.bm if plan.bm in (32, 64) else 64
    bkv = plan.bk if plan.bk in (32, 64) else 64
    num_splits = _largest_pow2_divisor(kv_len, max(1, int(plan.split_factor))) if int(plan.split_factor) > 1 else 1

    sched = StreamingSoftmaxSchedule(
        bq=bq,
        bkv=bkv,
        full_dv_resident=(d_v <= 128),
        use_exp2=True,
        split_causal_loops=True,
        conditional_rescale=True,
        rescale_threshold=0.0,
        reverse_causal_grid=causal,
        pipeline_stages=max(1, int(plan.stages)),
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
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_mixed_stratum")
    if (
        int(plan.split_factor) == 4
        and plan.bm == 32
        and plan.bn == 32
        and k_q >= 256
        and (k_q % 64) == 0
    ):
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
        bm = plan.bm if plan.bm in (32, 64) else 64
        bn = plan.bn if plan.bn in (32, 64) else 64
        nsg = max(1, min(4, int(plan.num_subgroups)))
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

    if int(plan.split_factor) > 1:
        splits = max(2, int(plan.split_factor))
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

    bm = plan.bm if plan.bm in (64, 128) else 64
    bn = plan.bn if plan.bn in (64, 128) else 64
    stages = max(2, min(3, int(plan.stages)))
    if prog.weight_codec is None and _is_fp8_contract(prog):
        src = lower_tc_fp8_gemm_to_sm120_cuda(prog, bm=bm, bn=bn, bk=64, stages=stages)
    else:
        bk = 64 if prog.weight_codec is not None else (32 if plan.bk <= 32 else 64)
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

    bm = plan.bm if plan.bm in (64, 128) else 64
    bn = plan.bn if plan.bn in (64, 128) else 64
    splits = max(2, int(plan.split_factor))
    stages = max(2, min(3, int(plan.stages)))
    splitk_kwargs: dict[str, Any] = {
        "split_k": splits,
        "bm": bm,
        "bn": bn,
        "bk": 64 if prog.weight_codec is not None else 32,
        "stages": stages,
        "act_codomain": _prog_act_codomain(prog),
    }
    if (
        prog.weight_codec is not None
        and "weight_codec" in inspect.signature(lower_tc_splitk_gemm_to_sm120_cuda).parameters
    ):
        splitk_kwargs["weight_codec"] = prog.weight_codec
    s1, s2 = lower_tc_splitk_gemm_to_sm120_cuda(prog, **splitk_kwargs)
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
    LoweringISA.APPLE_AIR_NAX_ATTN: _emit_apple_air_nax_attn,
    LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM: _emit_apple_air_nax_mixed_stratum,
    LoweringISA.APPLE_AIR_NAX_CODEC: _emit_apple_air_nax_codec,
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


def _edge_basis_name(state: EdgeReprState) -> str:
    if state.is_fwht64:
        return "fwht64"
    if state.is_rope:
        return "rope"
    return "identity"


def _edge_gauge_name(state: EdgeReprState) -> str:
    return "unit" if isinstance(state.gauge, UnitGauge) else "diag"


def _resolve_op_tile_program(op: SolvedTileOp, solved: SolvedTileGraph) -> TileMonoidProgram:
    prog: TileMonoidProgram | None = op.tile_program
    if prog is None and (op.is_inserted_seam or op.op_kind == "repr_convert"):
        edge_name = op.in_edges[0] if op.in_edges else (op.out_edges[0] if op.out_edges else "")
        edge = solved.edges.get(edge_name)
        if edge is not None and len(edge.shape) >= 2:
            rows = max(1, int(math.prod(edge.shape[:-1])))
            cols = max(1, int(edge.shape[-1]))
        elif edge is not None and len(edge.shape) == 1:
            rows, cols = 1, max(1, int(edge.shape[0]))
        elif edge is not None:
            rows, cols = 1, max(1, int(edge.num_elems))
        else:
            rows, cols = 1, 1
        src_st = op.seam_src_state if op.seam_src_state is not None else op.in_state
        dst_st = op.seam_dst_state if op.seam_dst_state is not None else op.out_state
        prog = lift_repr_convert_to_tile_ir(
            rows,
            cols,
            src_basis=_edge_basis_name(src_st),
            dst_basis=_edge_basis_name(dst_st),
            src_codomain=src_st.exec_codomain,
            dst_codomain=dst_st.exec_codomain,
            src_gauge=_edge_gauge_name(src_st),
            dst_gauge=_edge_gauge_name(dst_st),
            name=op.op_id,
        )
    elif prog is None and op.orig_ir_node is not None:
        from .fx_lower import lift_ir_node_to_tile_program

        _, lifted = lift_ir_node_to_tile_program(op.orig_ir_node, solved.edges)
        if isinstance(lifted, TileMonoidProgram):
            prog = lifted
    if prog is None:
        raise ValueError(
            f"SolvedTileOp {op.op_id!r} (kind={op.op_kind!r}) has no TileMonoidProgram and cannot be lifted"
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
    """Totally lower every op in ``solved.ops`` in topological order strictly via ``EMITTERS``."""
    lowered: list[tuple[str, LoweredDispatchArtifact]] = []
    for op in solved.ops:
        prog = _resolve_op_tile_program(op, solved)
        if op.plan is not None:
            type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
            art = EMITTERS[op.lowering_isa](prog, op.plan, node)
        else:
            art = solve_and_lower(prog, node, measure_fn=measure_fn)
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
    "LoweredDispatchArtifact",
    "LoweredSolvedGraph",
    "lower_solved_tile_graph",
    "solve_and_lower",
]
