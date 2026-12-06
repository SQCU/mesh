# SPDX-License-Identifier: Apache-2.0
"""Zero-Heuristic Multi-ISA Solver-Closed Lowering Dispatcher.

Table-driven ``EMITTERS[plan.lowering_isa](solved_prog, plan, node)`` covering all
19 ``LoweringISA`` backends with zero inline kernel bodies and zero heuristics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import inspect
import math
from typing import Any, Callable

from .basis_gauge_types import type_check_program
from .contract_ir import EpilogueSpec, TensorAtom
from .graph_lowering_dp import SolvedTileGraph, SolvedTileOp
from .solver_ledger import EMPTY_SOLVER_LEDGER, SolverLedger, require_solver_ledger
from .hardware_model import NodeArch
from .tile_monoid_ir import (
    CanonicalEpiloguePlan, ContractNode, LoweringISA, MapCoordNode, ParetoTilePlan, TileMonoidProgram,
    _extract_mixed_stratum_dims, is_apple_gpu_node, pass_elaborate_multi_stratum_domains,
    pass_select_pareto_tile_plans, pass_split_reduction_axis, resolve_canonical_epilogue,
)
from .vreg_verifier import KernelLaunchContract


@dataclass(frozen=True)
class IndirectGridSpec:
    """GPU-driven indirect threadgroup dispatch specification (zero host readback)."""

    indirect_edge: str
    offset_bytes: int = 0
    max_grid: tuple[int, int, int] = (1, 1, 1)
    predicate_edge: str | None = None
    ragged_offsets_edge: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.indirect_edge, str) or not self.indirect_edge.strip():
            raise ValueError(f"IndirectGridSpec.indirect_edge must be non-empty, got {self.indirect_edge!r}")
        if isinstance(self.offset_bytes, bool) or not isinstance(self.offset_bytes, int) or self.offset_bytes < 0 or (self.offset_bytes % 4) != 0:
            raise ValueError(f"IndirectGridSpec.offset_bytes must be non-negative 4-byte aligned, got {self.offset_bytes!r}")
        if len(self.max_grid) != 3 or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in self.max_grid):
            raise ValueError(f"IndirectGridSpec.max_grid must be 3 positive ints, got {self.max_grid!r}")
        if self.predicate_edge is not None and not self.predicate_edge.strip():
            raise ValueError("IndirectGridSpec.predicate_edge must be None or non-empty")
        if self.ragged_offsets_edge is not None and not self.ragged_offsets_edge.strip():
            raise ValueError("IndirectGridSpec.ragged_offsets_edge must be None or non-empty")


def extract_indirect_grid_spec(op_attrs: Mapping[str, Any] | Sequence[tuple[str, Any]] | None, tile_program: TileMonoidProgram | None = None) -> IndirectGridSpec | None:
    attrs = {} if op_attrs is None else ({str(k): v for k, v in op_attrs.items()} if isinstance(op_attrs, Mapping) else {str(k): v for k, v in op_attrs})
    meta = {str(k): v for k, v in tile_program.metadata} if (tile_program and tile_program.metadata) else {}
    for src in (attrs, meta):
        if isinstance(src.get("indirect_grid_spec"), IndirectGridSpec):
            return src["indirect_grid_spec"]
    raw_ind = attrs.get("indirect_grid_edge") or attrs.get("indirect_edge") or meta.get("indirect_grid_edge") or meta.get("indirect_edge")
    raw_rag = attrs.get("ragged_offsets_edge") or meta.get("ragged_offsets_edge")
    raw_pred = attrs.get("predicate_edge") or meta.get("predicate_edge")
    raw_off = attrs.get("indirect_offset_bytes", attrs.get("offset_bytes", meta.get("indirect_offset_bytes", 0)))
    raw_max = attrs.get("indirect_max_grid") or attrs.get("max_grid") or meta.get("indirect_max_grid")
    default_max = (1, 1, 1)
    ind_dom = tile_program.indirect_domain if tile_program is not None else None
    if ind_dom is not None:
        raw_rag, raw_ind = raw_rag or ind_dom.ragged_extent.offsets_buf, raw_ind or ind_dom.ragged_extent.counts_buf
        default_max = (max(1, int(ind_dom.group_count)), max(1, int(ind_dom.ragged_extent.max_extent)), 1)
    if not raw_ind or not str(raw_ind).strip():
        return None
    if raw_max is None:
        max_grid = default_max
    elif isinstance(raw_max, (tuple, list)) and len(raw_max) == 3 and all(int(x) >= 1 for x in raw_max):
        max_grid = (int(raw_max[0]), int(raw_max[1]), int(raw_max[2]))
    else:
        raise ValueError(f"Expected 3-tuple of positive ints for max_grid, got {raw_max!r}")
    return IndirectGridSpec(str(raw_ind).strip(), int(raw_off or 0), max_grid, str(raw_pred).strip() if (raw_pred and str(raw_pred).strip()) else None, str(raw_rag).strip() if (raw_rag and str(raw_rag).strip()) else None)


@dataclass(frozen=True)
class LoweredDispatchArtifact:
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

_NAX_ATOM_STR = {TensorAtom.BF16: "bf16", TensorAtom.INT8_SYM: "i8", TensorAtom.INT4_SYM: "i4"}
_NAX_SCALAR_ACTS = frozenset({"silu", "gelu", "relu", "tanh"})
_ACT_CODOMAIN_STR = {TensorAtom.FP8_E4M3: "fp8", TensorAtom.INT8_SYM: "i8", TensorAtom.NVFP4_E2M1: "nvfp4"}
_COPROCESSOR_TABLE: dict[LoweringISA, tuple[str, str, str, dict[str, tuple[str, str, str]]]] = {
    LoweringISA.APPLE_ANE: ("apple_ane", "libmesh-as4-ane.dylib", "create_symbol", {"i4": ("mesh_as4_ane_create_w4a8", "mesh_as4_ane_exec_w8a8", "w4a8"), "i8": ("mesh_as4_ane_create_w8a8", "mesh_as4_ane_exec_w8a8", "w8a8"), "bf16": ("mesh_as4_ane_create_fp16", "mesh_as4_ane_exec_fp16", "fp16")}),
    LoweringISA.APPLE_SME2: ("apple_sme2", "libmesh-sme2.dylib", "pack_symbol", {"i4": ("mesh_sme2_pack_w_i4", "mesh_sme2_gemm_i8_bf16", "i4_bf16"), "i8": ("mesh_sme2_pack_w_i8", "mesh_sme2_gemm_i8_bf16", "i8_bf16"), "bf16": ("mesh_sme2_pack_w_bf16", "mesh_sme2_gemm_bf16", "bf16")}),
}


def _check_in(val: int, allowed: tuple[int, ...], field: str, isa: LoweringISA) -> int:
    iv = int(val)
    if iv not in allowed:
        raise ValueError(f"Infeasible {field}={iv} for {isa.value}: expected one of {allowed}")
    return iv


def _check_ge(val: int, lo: int, field: str, isa: LoweringISA) -> int:
    iv = int(val)
    if iv < lo:
        raise ValueError(f"Infeasible {field}={iv} for {isa.value}: expected >= {lo}")
    return iv


def _check_range(val: int, lo: int, hi: int, field: str, isa: LoweringISA) -> int:
    iv = int(val)
    if not (lo <= iv <= hi):
        raise ValueError(f"Infeasible {field}={iv} for {isa.value}: expected in [{lo}, {hi}]")
    return iv


def _air_artifact(isa: LoweringISA, prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch, mlib: bytes, *, specs: Sequence[Any] = (), reports: Sequence[Any] = ()) -> LoweredDispatchArtifact:
    names = tuple(r.kernel_name for r in reports) if reports else tuple(sp.name for sp in specs)
    sram_bytes = max(0, int(plan.sram_bytes))
    contracts = (
        tuple(
            r.launch_contract
            if r.launch_contract is not None
            else KernelLaunchContract(r.kernel_name, (max(1, int(r.max_wg_size)), 1, 1), sram_bytes, min_ptr_align_bytes=16)
            for r in reports
        )
        if reports
        else tuple(KernelLaunchContract(sp.name, (sp.max_wg_size, 1, 1), sram_bytes, min_ptr_align_bytes=16) for sp in specs)
    )
    return LoweredDispatchArtifact(isa, plan, node.sku_id, plan.est_us, len(names), names, contracts, metallib_bytes=mlib, air_reports=tuple(reports), frontier=prog.pareto_frontier)


def _cuda_artifact(isa: LoweringISA, prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch, sources: Sequence[Any]) -> LoweredDispatchArtifact:
    contracts = tuple(s.launch_contract for s in sources)
    if any(c is None for c in contracts):
        raise RuntimeError(f"{isa.value} source missing launch_contract")
    return LoweredDispatchArtifact(isa, plan, node.sku_id, plan.est_us, len(sources), tuple(getattr(s, "kernel_name", getattr(s, "name", "")) for s in sources), contracts, cuda_sources=tuple(sources), frontier=prog.pareto_frontier)


def _require_air_cap(node: NodeArch) -> Any:
    from .air_target import air_capability_for_node

    return air_capability_for_node(node)


def _nax_atom(atom: TensorAtom) -> str:
    res = _NAX_ATOM_STR.get(atom)
    if res is None:
        raise ValueError(f"Unsupported NAX cooperative tensor atom: {atom}")
    return res


def _validate_restricted_epilogue(
    prog: TileMonoidProgram,
    isa: LoweringISA,
    *,
    allow_scalar_only: bool = False,
    allow_alpha_only: bool = False,
    allowed_expr_kinds: tuple[str, ...] = ("", "identity", "linear_epilogue"),
) -> EpilogueSpec | None:
    """Validate and extract epilogue via ``resolve_canonical_epilogue``; fail closed on unsupported ops."""
    ep_plan: CanonicalEpiloguePlan = resolve_canonical_epilogue(prog)
    ep_params = dict(prog.epilogue.params)
    expr_k = ep_plan.expr_kind
    ep_ops = ep_plan.op_kinds
    act = ep_plan.act or ""

    if ep_plan.has_residual:
        raise ValueError(f"{isa.value} does not support fused residual/beta/accum epilogue (beta={ep_plan.beta!r})")
    if ep_plan.has_bias:
        raise ValueError(f"{isa.value} does not support fused bias epilogue")
    if ep_plan.ortho_transform is not None:
        raise ValueError(f"{isa.value} does not support fused ortho_transform epilogue")

    is_attn_isa = isa in (LoweringISA.APPLE_AIR_NAX_ATTN, LoweringISA.SM120_AOT_FA4)
    if allow_scalar_only:
        if expr_k not in allowed_expr_kinds and expr_k not in _NAX_SCALAR_ACTS:
            raise ValueError(f"{isa.value} does not support epilogue expr_kind={expr_k!r}")
        if act and act not in _NAX_SCALAR_ACTS:
            raise ValueError(f"{isa.value} does not support epilogue activation={act!r}")
        for op_k in ep_ops:
            if op_k not in _NAX_SCALAR_ACTS:
                raise ValueError(f"{isa.value} does not support fused epilogue op={op_k!r} (ops={ep_ops!r})")
            if act and op_k != act:
                raise ValueError(f"{isa.value} does not support multi-op fused epilogue (act={act!r}, ops={ep_ops!r})")
        if not ep_plan.is_scalar_only:
            raise ValueError(
                f"{isa.value} epilogue is not scalar-only (expr_kind={expr_k!r}, act={act!r}, ops={ep_ops!r})"
            )
        if ep_plan.alpha == 1.0 and ep_plan.softcap == 0.0 and not act:
            return None
        return EpilogueSpec(scale=ep_plan.alpha, act=act, softcap=ep_plan.softcap)

    if expr_k not in allowed_expr_kinds:
        raise ValueError(f"{isa.value} does not support epilogue expr_kind={expr_k!r}")
    if ep_ops:
        raise ValueError(f"{isa.value} does not support fused epilogue ops={ep_ops!r}")
    if act:
        raise ValueError(f"{isa.value} does not support fused epilogue activation={act!r}")
    ep_softcap = float(ep_params.get("softcap", 0.0) or 0.0)
    if is_attn_isa:
        if ep_softcap != 0.0:
            raise ValueError(f"{isa.value} does not support fused epilogue softcap")
    elif ep_plan.softcap != 0.0:
        raise ValueError(f"{isa.value} does not support fused epilogue softcap")
    ep_alpha = float(ep_params["alpha"]) if ("alpha" in ep_params and ep_params["alpha"] is not None) else (
        float(ep_params["scale"]) if ("scale" in ep_params and ep_params["scale"] is not None) else 1.0
    )
    eff_alpha = ep_alpha if is_attn_isa else ep_plan.alpha
    if not allow_alpha_only and eff_alpha != 1.0:
        raise ValueError(f"{isa.value} does not support fused epilogue scale={eff_alpha!r}")
    return None


def _emit_apple_air_nax_gemm(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch, *, ks4: bool) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib

    isa, cap = (LoweringISA.APPLE_AIR_NAX_KS4 if ks4 else LoweringISA.APPLE_AIR_NAX_FULLK), _require_air_cap(node)
    sram_budget = int(node.primary_cu.usable_sram_bytes)
    a_atom, b_atom = _nax_atom(prog.inputs[0].primary_atom), _nax_atom(prog.inputs[1].primary_atom)
    pub_mode = bool(dict(prog.metadata).get("direct_ring_publish", False))
    ep_spec = _validate_restricted_epilogue(prog, isa, allow_scalar_only=True)
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_ks4" if ks4 else "mesh_solver_nax_fullk")
    esfx = (f"_{ep_spec.act}" if (ep_spec and ep_spec.act) else "") + ("_cap" if (ep_spec and ep_spec.softcap != 0.0) else "") + ("_sc" if (ep_spec and ep_spec.scale != 1.0) else "")
    sfx = f"{esfx}{'_pub' if pub_mode else ''}"
    if ks4:
        _check_in(plan.bm, (32,), "bm", isa); _check_in(plan.bn, (32,), "bn", isa); _check_in(plan.num_subgroups, (4,), "num_subgroups", isa); _check_in(plan.split_factor, (4,), "split_factor", isa)
        spec = mb.emit_nax_ks4_32x32_gemm(
            f"air_nax_ks4_{prog.name}_32x32{sfx}", K=int(prog.k), N=int(prog.n), atom_a=a_atom, atom_b=b_atom,
            M_exact=int(prog.m), pub_mode=pub_mode, epilogue_spec=ep_spec, plan=plan, sram_budget_bytes=sram_budget,
        )
    else:
        bm, bn, nsg = _check_in(plan.bm, (16, 32, 64), "bm", isa), _check_in(plan.bn, (16, 32, 64), "bn", isa), _check_range(plan.num_subgroups, 1, 4, "num_subgroups", isa)
        _check_in(plan.split_factor, (1,), "split_factor", isa)
        spec = mb.emit_nax_fullk_gemm(
            f"air_nax_fullk_{prog.name}_{bm}x{bn}_sg{nsg}{sfx}", K=int(prog.k), N=int(prog.n), BM=bm, BN=bn,
            atom_a=a_atom, atom_b=b_atom, nsg=nsg, M_exact=int(prog.m), pub_mode=pub_mode, epilogue_spec=ep_spec, plan=plan,
        )
    art = _air_artifact(isa, prog, plan, node, compile_air_metallib(mb.build_ir(), cap, validate=True), specs=(spec,))
    return replace(art, metadata=art.metadata + (("direct_ring_publish", True),)) if pub_mode else art


def _parse_p_quant_atom(raw: Any, v_domain: Any) -> TensorAtom:
    if raw is None:
        q_atoms = (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM)
        if v_domain is not None and v_domain.is_uniform and v_domain.primary_atom in q_atoms:
            return TensorAtom(v_domain.primary_atom)
        return TensorAtom.BF16
    if isinstance(raw, TensorAtom):
        return raw
    if isinstance(raw, int) and not isinstance(raw, bool):
        return TensorAtom(raw)
    if isinstance(raw, str):
        tok = raw.strip().lower()
        for atom in TensorAtom:
            if tok in (atom.name.lower(), str(atom.value).lower()):
                return atom
    raise ValueError(f"Unsupported p_quant_atom={raw!r}")


def _transduce_attn_layout(tensor: Any, default_bs: int, default_row_s: int, default_col_s: int) -> tuple[tuple[int, ...], int, int]:
    layout = getattr(tensor, "layout", None)
    if layout is not None and len(layout.strides) >= 2:
        row_s, col_s = int(layout.strides[-2]), int(layout.strides[-1])
        bs = tuple(int(s) for s in layout.strides[:-2]) if len(layout.strides) >= 3 else (default_bs,)
        return bs, row_s, col_s
    return (default_bs,), default_row_s, default_col_s


def _emit_apple_air_nax_attn(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib
    from .contract_ir import StreamingSoftmaxContract, StreamingSoftmaxSchedule

    isa, cap, meta = LoweringISA.APPLE_AIR_NAX_ATTN, _require_air_cap(node), dict(prog.metadata)
    if prog.kv_codec is not None:
        raise ValueError(f"{isa.value} does not support kv_codec; refusing to silently drop it")
    if prog.indirect_domain is not None:
        raise ValueError(f"{isa.value} does not support indirect_domain(mode={prog.indirect_domain.mode!r})")
    if prog.dual_view_kv is not None:
        raise ValueError(f"{isa.value} does not support dual_view_kv")
    _validate_restricted_epilogue(prog, isa, allow_scalar_only=False, allowed_expr_kinds=("", "identity", "normalize_lse"))
    sram_budget = int(node.primary_cu.usable_sram_bytes)
    b_dim, q_len, kv_len = max(1, int(prog.batch)), int(prog.m), int(prog.k)
    d_k, d_v, causal = int(meta.get("D_k", 128)), int(meta.get("D_v", int(prog.n))), bool(meta.get("causal", False))
    bq, bkv = _check_in(plan.bm, (32, 64), "bm", isa), _check_in(plan.bk, (32, 64), "bk", isa)
    bv = _check_in(plan.bn, (32, 64, 128), "bn", isa)
    num_warps = _check_ge(plan.num_subgroups, 1, "num_subgroups", isa)
    splits, stages = _check_ge(plan.split_factor, 1, "split_factor", isa), _check_ge(plan.stages, 1, "stages", isa)
    if splits > 1 and ((splits & (splits - 1)) != 0 or (kv_len % splits) != 0 or kv_len < splits * bkv):
        raise ValueError(f"Infeasible split_factor={splits} for {isa.value}")
    scale, causal_diag = 1.0 / math.sqrt(max(1, d_k)), 1
    for bn in prog.fold.body:
        if isinstance(bn, MapCoordNode) and bn.expr_kind == "score_mod":
            pd = dict(bn.params)
            scale, causal_diag = float(pd.get("scale", scale)), int(pd.get("causal_diag", causal_diag))
    qd, kd, vd = prog.inputs[0].domain, prog.inputs[1].domain, prog.inputs[2].domain
    p_quant_atom = _parse_p_quant_atom(meta.get("p_quant_atom", meta.get("p_atom")), vd)
    bs_q, sq_m, sq_d = _transduce_attn_layout(prog.inputs[0], q_len * d_k, d_k, 1)
    bs_k, sk_l, sk_d = _transduce_attn_layout(prog.inputs[1], kv_len * d_k, d_k, 1)
    bs_v, sv_l, sv_d = _transduce_attn_layout(prog.inputs[2], kv_len * d_v, d_v, 1)
    bs_o, so_m, so_d = _transduce_attn_layout(prog.epilogue.out_type, q_len * d_v, d_v, 1)
    q_layout = getattr(prog.inputs[0], "layout", None)
    if q_layout is not None and len(q_layout.shape) >= 3 and math.prod(int(x) for x in q_layout.shape[:-2]) == b_dim:
        batch_dims: tuple[int, ...] = tuple(int(x) for x in q_layout.shape[:-2])
    else:
        batch_dims = (b_dim,)
    raw_bdims = meta.get("batch_dims")
    if isinstance(raw_bdims, (tuple, list)) and len(raw_bdims) > len(batch_dims) and math.prod(int(x) for x in raw_bdims) == b_dim:
        m_bsq, m_bsk, m_bsv, m_bso = meta.get("batch_strides_q"), meta.get("batch_strides_k"), meta.get("batch_strides_v"), meta.get("batch_strides_o")
        if all(isinstance(s, (tuple, list)) and len(s) == len(raw_bdims) for s in (m_bsq, m_bsk, m_bsv, m_bso)):
            batch_dims = tuple(int(x) for x in raw_bdims)
            bs_q = tuple(int(x) for x in m_bsq)  # type: ignore[union-attr]
            bs_k = tuple(int(x) for x in m_bsk)  # type: ignore[union-attr]
            bs_v = tuple(int(x) for x in m_bsv)  # type: ignore[union-attr]
            bs_o = tuple(int(x) for x in m_bso)  # type: ignore[union-attr]
    full_dv_resident = (bv >= d_v) and (d_v <= 128)
    sched = StreamingSoftmaxSchedule(
        bq=bq, bkv=bkv, full_dv_resident=full_dv_resident, use_exp2=True, split_causal_loops=True,
        conditional_rescale=True, rescale_threshold=0.0, reverse_causal_grid=causal, pipeline_stages=stages,
        num_warps=num_warps, q_domain=qd, k_domain=kd, v_domain=vd, p_quant_atom=p_quant_atom,
        split_kv=splits, swizzle_bits=int(plan.swizzle_bits), tile_program=prog,
    )
    sc = StreamingSoftmaxContract(
        batch_dims=batch_dims, batch_strides_q=bs_q, batch_strides_k=bs_k, batch_strides_v=bs_v, batch_strides_o=bs_o,
        Q_len=q_len, KV_len=kv_len, D_k=d_k, D_v=d_v, stride_q_m=sq_m, stride_q_d=sq_d,
        stride_k_l=sk_l, stride_k_d=sk_d, stride_v_l=sv_l, stride_v_d=sv_d, stride_o_m=so_m, stride_o_d=so_d,
        scale=scale, softcap=float(meta.get("softcap", 0.0)), causal=causal, causal_diag=causal_diag,
        window_size=int(meta.get("window_size", 0)), save_lse=bool(meta.get("save_lse", False)),
        q_domain=qd, k_domain=kd, v_domain=vd, schedule=sched,
        index_gather=meta.get("index_gather"), adjoint_scatter=bool(meta.get("adjoint_scatter", False)),
    )
    kname, mb = f"air_nax_attn_{prog.name}_q{bq}_kv{bkv}_sk{splits}", AirModuleBuilder(cap, module_name="mesh_solver_nax_attn")
    specs = [
        mb.emit_streaming_softmax(kname, sc, num_splits=splits, bv_tile=bv, sram_budget_bytes=sram_budget, plan=plan)
    ] + ([mb.emit_monoid_split_combine(f"{kname}_combine", total_batch=b_dim, Q_len=q_len, D_v=d_v, num_splits=splits)] if splits > 1 else [])
    return _air_artifact(isa, prog, plan, node, compile_air_metallib(mb.build_ir(), cap, validate=True), specs=specs)


def _emit_apple_air_nax_mixed_stratum(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib

    isa, cap, dims = LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM, _require_air_cap(node), _extract_mixed_stratum_dims(prog)
    if dims is None:
        raise ValueError(f"Program {prog.name!r} is not a 2-stratum BF16 + INT8/INT4 contract")
    _validate_restricted_epilogue(prog, isa, allow_scalar_only=False, allow_alpha_only=True)
    sram_budget = int(node.primary_cu.usable_sram_bytes)
    k_bf16, k_q, q_bits = dims
    scale = float(dict(prog.epilogue.params).get("alpha", 1.0))
    bm, bn, nsg, splits = _check_in(plan.bm, (32, 64), "bm", isa), _check_in(plan.bn, (32, 64), "bn", isa), _check_range(plan.num_subgroups, 1, 4, "num_subgroups", isa), _check_in(plan.split_factor, (1, 4), "split_factor", isa)
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_mixed_stratum")
    if splits == 4:
        _check_in(bm, (32,), "bm", isa); _check_in(bn, (32,), "bn", isa); _check_in(nsg, (4,), "num_subgroups", isa)
        if k_q < 256 or (k_q % 64) != 0:
            raise ValueError(f"Infeasible split_factor=4 for {isa.value}: k_q={k_q}")
        spec = mb.add_mixed_stratum_ks4_air(
            f"air_nax_mixed_ks4_{prog.name}_kb{k_bf16}_kq{k_q}_q{q_bits}", M=int(prog.m), N=int(prog.n),
            K_bf16=k_bf16, K_q=k_q, q_bits=q_bits, scale=scale, sram_budget_bytes=sram_budget, plan=plan,
        )
    else:
        spec = mb.add_mixed_stratum_contraction_air(
            f"air_nax_mixed_{prog.name}_kb{k_bf16}_kq{k_q}_q{q_bits}_{bm}x{bn}_sg{nsg}", M=int(prog.m), N=int(prog.n),
            K_bf16=k_bf16, K_q=k_q, q_bits=q_bits, scale=scale, BM=bm, BN=bn, nsg=nsg,
            bk_step=int(plan.bk), sram_budget_bytes=sram_budget, plan=plan,
        )
    return _air_artifact(isa, prog, plan, node, compile_air_metallib(mb.build_ir(), cap, validate=True), specs=(spec,))


def _resolve_apple_i8_codec_layout(weight_codec: Any, k_dim: int, *, skip_fwht: bool) -> tuple[str, int]:
    """Extract fail-closed ``(bulk_kind, k_hi)`` for ``emit_nax_codec_i8_gemm`` once solver selected ``exec_codomain='i8'``."""
    from .codec_algebra import (
        AtomKind, CodecAtom, OrthoWrap, StreamLutCode, WireCodecExpr, resolve_k_axis_block_split_strata,
    )

    def _single_kind(expr: Any) -> str | None:
        cur = expr.payload if isinstance(expr, WireCodecExpr) else expr
        while isinstance(cur, OrthoWrap) and skip_fwht:
            cur = cur.inner
        if isinstance(cur, CodecAtom):
            if cur.kind is AtomKind.INT4:
                return "int4"
            if cur.kind is AtomKind.INT6:
                return "int6"
            if cur.kind is AtomKind.INT8:
                return "int8"
            if cur.kind is AtomKind.FP4_E2M1:
                return "nvfp4"
            if cur.kind is AtomKind.STREAM_LUT_I8:
                return "lut4_i8"
        if isinstance(cur, StreamLutCode) and cur.codebook_codomain == "int8":
            return "lut2_i8" if int(cur.bits_per_index) == 2 else ("lut4_i8" if int(cur.bits_per_index) == 4 else None)
        return None

    k_strata = resolve_k_axis_block_split_strata(weight_codec, int(k_dim))
    if k_strata is not None:
        if len(k_strata) == 2:
            (k0_a, kl_a, c_a), (k0_b, kl_b, c_b) = k_strata
            a_core = c_a.payload if isinstance(c_a, WireCodecExpr) else c_a
            while isinstance(a_core, OrthoWrap) and skip_fwht:
                a_core = a_core.inner
            if k0_a == 0 and isinstance(a_core, CodecAtom) and a_core.kind is AtomKind.BF16 and (kl_a % 16) == 0 and k0_b == kl_a and (kl_b % 64) == 0:
                bk = _single_kind(c_b)
                if bk is not None:
                    return (bk, int(kl_a))
        raise ValueError(f"Unsupported multi-stratum weight_codec for APPLE_AIR_NAX_CODEC i8 image: {weight_codec!r}")
    sk = _single_kind(weight_codec)
    if sk is None or (int(k_dim) % 64) != 0:
        raise ValueError(f"Unsupported weight_codec={weight_codec!r} (K={k_dim}) for APPLE_AIR_NAX_CODEC i8 image")
    return (sk, 0)


def _emit_apple_nax_codec(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .air_emitter import AirModuleBuilder, compile_air_metallib
    from .codec_algebra import resolve_k_axis_block_split_strata
    from .codec_micro_ir import lower_codec_expr

    isa = LoweringISA.APPLE_AIR_NAX_CODEC
    if prog.weight_codec is None:
        raise ValueError(f"{isa.value} requires weight_codec; refusing silent SIMT fallback")
    bm = _check_in(plan.bm, (16, 32, 64), "bm", isa)
    bn = _check_in(plan.bn, (16, 32, 64), "bn", isa)
    nsg = _check_range(plan.num_subgroups, 1, 4, "num_subgroups", isa)
    _check_in(plan.split_factor, (1,), "split_factor", isa)
    meta = dict(prog.metadata)
    skip_fwht = bool(meta.get("skip_fwht", False))
    trans_a, trans_b = bool(meta.get("trans_a", False)), bool(meta.get("trans_b", True))
    if prog.batch != 1 or (int(prog.k) % 64) != 0 or (bn % nsg) != 0 or trans_a or not trans_b:
        raise ValueError(
            f"Infeasible {isa.value} geometry: batch={prog.batch}, K={prog.k}, BN={bn}, nsg={nsg}, "
            f"trans_a={trans_a}, trans_b={trans_b}; refusing silent SIMT fallback"
        )
    ep_spec = _validate_restricted_epilogue(prog, isa, allow_scalar_only=True)
    cap = _require_air_cap(node)
    sram_budget = int(node.primary_cu.usable_sram_bytes)
    pub_mode = bool(meta.get("direct_ring_publish", False))
    mb = AirModuleBuilder(cap, module_name="mesh_solver_nax_codec")
    esfx = (f"_{ep_spec.act}" if (ep_spec and ep_spec.act) else "") + ("_cap" if (ep_spec and ep_spec.softcap != 0.0) else "") + ("_sc" if (ep_spec and ep_spec.scale != 1.0) else "")
    exec_cd = str(plan.exec_codomain).strip().lower()
    if exec_cd in ("i8", "int8", "mpp_i8"):
        if pub_mode:
            raise ValueError(f"{isa.value} with exec_codomain={plan.exec_codomain!r} does not support direct_ring_publish")
        bulk_kind, k_hi = _resolve_apple_i8_codec_layout(prog.weight_codec, int(prog.k), skip_fwht=skip_fwht)
        kname = f"air_nax_i8_{bulk_kind}_hi{k_hi}_{prog.name}_{bm}x{bn}_sg{nsg}{esfx}"
        spec = mb.emit_nax_codec_i8_gemm(
            kname, M=int(prog.m), N=int(prog.n), K=int(prog.k), bulk_kind=bulk_kind, k_hi=k_hi,
            BM=bm, BN=bn, nsg=nsg, bk_step=int(plan.bk), sram_budget_bytes=sram_budget,
            plan=plan, epilogue_spec=ep_spec,
        )
        art = _air_artifact(isa, prog, plan, node, compile_air_metallib(mb.build_ir(), cap, validate=True), specs=(spec,))
        return replace(art, metadata=art.metadata + (("dyn_args", tuple(spec.dyn_args)), ("fast_mma_image", f"int8@int8:{bulk_kind}:hi{k_hi}")))
    if exec_cd not in ("bf16", "f16", "fp16", "f32", "fp32", ""):
        raise ValueError(f"Unsupported exec_codomain={plan.exec_codomain!r} for {isa.value}")
    k_strata = resolve_k_axis_block_split_strata(prog.weight_codec, int(prog.k))
    nax_strata = (
        tuple((k0, kl, lower_codec_expr(sc, direction="decode", skip_fwht=skip_fwht), f"w_s{si}_") for si, (k0, kl, sc) in enumerate(k_strata))
        if k_strata is not None else None
    )
    w_micro = None if nax_strata is not None else lower_codec_expr(prog.weight_codec, direction="decode", skip_fwht=skip_fwht)
    kname = f"air_nax_codec_{prog.name}_{bm}x{bn}_sg{nsg}{esfx}{'_pub' if pub_mode else ''}"
    spec = mb.emit_nax_codec_gemm(
        kname, K=int(prog.k), N=int(prog.n), BM=bm, BN=bn, weight_micro=w_micro, nsg=nsg,
        bk_step=int(plan.bk), sram_budget_bytes=sram_budget, plan=plan,
        M_exact=int(prog.m), pub_mode=pub_mode, epilogue_spec=ep_spec, strata=nax_strata,
    )
    art = _air_artifact(isa, prog, plan, node, compile_air_metallib(mb.build_ir(), cap, validate=True), specs=(spec,))
    extra_md: tuple[tuple[str, Any], ...] = (("dyn_args", tuple(spec.dyn_args)),) + ((("direct_ring_publish", True),) if pub_mode else ())
    return replace(art, metadata=art.metadata + extra_md)


def _emit_apple_tile_air(isa: LoweringISA, prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    from .tile_air_lowering import compile_chunked_c2_affine_scan_air_metallib, compile_split_reduction_air_metallib, compile_tile_monoid_air_metallib

    cap = _require_air_cap(node)
    skip_fwht = bool(dict(prog.metadata).get("skip_fwht", False))
    if prog.kind == "recurrent_carry" or prog.monoid.combine_kind == "recurrent_carry":
        _check_ge(plan.split_factor, 1, "split_factor", isa)
        mlib, reps = compile_tile_monoid_air_metallib(
            [prog], cap=cap, skip_fwht=skip_fwht, use_simdgroup_matrix=False, use_matrix_units=False, plan=plan, node=node,
        )
    elif isa is LoweringISA.APPLE_AIR_SG8X8:
        _check_in(plan.split_factor, (1,), "split_factor", isa)
        mlib, reps = compile_tile_monoid_air_metallib(
            [prog], cap=cap, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec, skip_fwht=skip_fwht,
            use_simdgroup_matrix=True, use_matrix_units=True, plan=plan, node=node,
        )
    elif isa is LoweringISA.APPLE_AIR_SPLIT_REDUCE:
        sp = pass_split_reduction_axis(prog, splits=_check_ge(plan.split_factor, 2, "split_factor", isa))
        mlib, reps = compile_split_reduction_air_metallib(
            sp, cap=cap, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec, skip_fwht=skip_fwht, plan=plan, node=node,
        )
    elif isa is LoweringISA.APPLE_AIR_C2_CHUNKED:
        mlib, reps = compile_chunked_c2_affine_scan_air_metallib(
            prog, splits=_check_ge(plan.split_factor, 2, "split_factor", isa), cap=cap, plan=plan, node=node,
        )
    else:
        _check_ge(plan.split_factor, 1, "split_factor", isa)
        mlib, reps = compile_tile_monoid_air_metallib(
            [prog], cap=cap, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec, skip_fwht=skip_fwht,
            use_simdgroup_matrix=False, use_matrix_units=False, plan=plan, node=node,
        )
    return _air_artifact(isa, prog, plan, node, mlib, reports=reps)


def _emit_apple_coprocessor(isa: LoweringISA, prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    if plan.lowering_isa is not isa or sum(isinstance(n, ContractNode) for n in prog.fold.body) != 1 or len(prog.inputs) < 2:
        raise ValueError(f"{isa.value} requires matching ISA and 1 ContractNode with >=2 inputs")
    if prog.weight_codec is not None or prog.indirect_domain is not None:
        raise ValueError(f"{isa.value} does not support weight_codec or indirect_domain")
    _validate_restricted_epilogue(prog, isa, allow_scalar_only=False)
    bm, bn, bk = _check_ge(plan.bm, 16, "bm", isa), _check_ge(plan.bn, 16, "bn", isa), _check_ge(plan.bk, 16, "bk", isa)
    _check_in(plan.split_factor, (1,), "split_factor", isa)
    a_atom, b_atom = prog.inputs[0].primary_atom, prog.inputs[1].primary_atom
    key = "i4" if b_atom is TensorAtom.INT4_SYM else ("i8" if (a_atom is TensorAtom.INT8_SYM or b_atom is TensorAtom.INT8_SYM) else ("bf16" if (a_atom is TensorAtom.BF16 and b_atom is TensorAtom.BF16) else ""))
    engine, aot_lib, aux_key, sym_table = _COPROCESSOR_TABLE[isa]
    if key not in sym_table:
        raise ValueError(f"Unsupported {isa.value} operand atoms: ({a_atom.value}, {b_atom.value})")
    aux_sym, exec_sym, dtype_tag = sym_table[key]
    kname = f"{engine}_{dtype_tag}_{prog.name}_m{int(prog.m)}_n{int(prog.n)}_k{int(prog.k)}_{bm}x{bn}x{bk}"
    return LoweredDispatchArtifact(isa, plan, node.sku_id, plan.est_us, 1, (kname,), (KernelLaunchContract(kname, (1, 1, 1), 0, min_ptr_align_bytes=64),), aot_library=aot_lib, aot_symbol=exec_sym, frontier=prog.pareto_frontier, metadata=(("engine", engine), (aux_key, aux_sym), ("exec_symbol", exec_sym), ("dtype_tag", dtype_tag), ("m", int(prog.m)), ("n", int(prog.n)), ("k", int(prog.k)), ("bm", bm), ("bn", bn), ("bk", bk), ("split_factor", int(plan.split_factor)), ("a_atom", a_atom.value), ("b_atom", b_atom.value)))


def _emit_sm120_aot_fa4(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    isa = LoweringISA.SM120_AOT_FA4
    _validate_restricted_epilogue(prog, isa, allow_scalar_only=False, allowed_expr_kinds=("", "identity", "normalize_lse"))
    _check_in(plan.bm, (64, 128), "bm", isa); _check_in(plan.bk, (64,), "bk", isa); _check_in(plan.split_factor, (1,), "split_factor", isa)
    raise NotImplementedError(
        f"{isa.value} AOT lowering is not wired in solver_dispatch (no runnable cuda_sources for {prog.name!r} on {node.sku_id!r}); "
        "use SM120_TC_FA or SM120_TC_SPLITKV_FA"
    )


def _resolve_vreg_sass_moe_config(prog: TileMonoidProgram, isa: LoweringISA) -> tuple[bool, str]:
    meta = dict(prog.metadata)
    ep_params = dict(prog.epilogue.params)
    raw_fc1 = meta.get("fc1", ep_params.get("fc1"))
    if isinstance(raw_fc1, bool):
        fc1 = raw_fc1
    else:
        role = str(meta.get("moe_stage", meta.get("moe_role", ep_params.get("moe_stage", ep_params.get("moe_role", "")))) or "").strip().lower()
        if role in ("fc1", "gate_up", "up", "w13"):
            fc1 = True
        elif role in ("fc2", "down", "w2"):
            fc1 = False
        else:
            raise ValueError(
                f"{isa.value} grouped_moe requires explicit 'fc1' (bool) or 'moe_stage' ('fc1'/'fc2') "
                f"in metadata/epilogue for {prog.name!r}; refusing to hardcode fc1=True"
            )
    act = str(ep_params.get("activation", ep_params.get("act", meta.get("activation", meta.get("act", ""))) or "")).strip().lower()
    if not act:
        ek = str(getattr(prog.epilogue, "expr_kind", "") or "").strip().lower()
        if ek and ek not in ("identity", "linear_epilogue"):
            act = ek
    if not fc1 and act:
        raise ValueError(f"{isa.value} grouped_moe fc2 does not support fused activation={act!r}")
    return fc1, (act or "gelu_tanh")


def _emit_sm120_cuda(isa: LoweringISA, prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> LoweredDispatchArtifact:
    meta = dict(prog.metadata)
    act_cd_ov = str(meta.get("act_codomain", "")).strip().lower()
    act_cd = act_cd_ov if act_cd_ov else (_ACT_CODOMAIN_STR.get(prog.inputs[0].primary_atom, "bf16") if prog.inputs else "bf16")
    skip_fwht = bool(meta.get("skip_fwht", False))
    exec_cd = str(plan.exec_codomain).strip().lower()
    is_fp8 = prog.weight_codec is None and exec_cd in ("fp8", "fp8_e4m3", "mxfp8")
    is_nvfp4 = prog.weight_codec is None and exec_cd in ("fp4", "nvfp4", "nvfp4_e2m1")
    srcs: Sequence[Any]
    if isa is LoweringISA.SM120_TC_JIT_UNSPLIT:
        from .sm120_tc_jit import lower_tc_fp8_gemm_to_sm120_cuda, lower_tc_gemm_to_sm120_cuda, lower_tc_nvfp4_gemm_to_sm120_cuda

        bm, bn, stages = _check_in(plan.bm, (64, 128), "bm", isa), _check_in(plan.bn, (64, 128), "bn", isa), _check_range(plan.stages, 2, 4, "stages", isa)
        _check_in(plan.split_factor, (1,), "split_factor", isa)
        bk = _check_in(plan.bk, (64, 128) if (prog.weight_codec is not None or is_nvfp4) else ((64,) if is_fp8 else (32, 64)), "bk", isa)
        if is_fp8:
            srcs = (lower_tc_fp8_gemm_to_sm120_cuda(prog, bm=bm, bn=bn, bk=bk, stages=stages, plan=plan),)
        elif is_nvfp4:
            srcs = (lower_tc_nvfp4_gemm_to_sm120_cuda(prog, bm=bm, bn=bn, bk=bk, stages=stages, plan=plan),)
        else:
            srcs = (lower_tc_gemm_to_sm120_cuda(prog, bm=bm, bn=bn, bk=bk, stages=stages, plan=plan, weight_codec=prog.weight_codec, act_codomain=act_cd, skip_fwht=skip_fwht),)
    elif isa is LoweringISA.SM120_TC_JIT_SPLITK:
        from .sm120_nvrtc_runtime import sanitize_ident
        from .sm120_tc_jit import (
            _collect_epilogues, _emit_parametric_tc_gemm, _emit_splitk_reduce,
            _resolve_out_bf16, lower_tc_splitk_gemm_to_sm120_cuda,
        )

        bm, bn = _check_in(plan.bm, (64, 128), "bm", isa), _check_in(plan.bn, (64, 128), "bn", isa)
        bk = _check_in(plan.bk, (64, 128) if (prog.weight_codec is not None or is_nvfp4) else ((64,) if is_fp8 else (32, 64)), "bk", isa)
        split_k = _check_ge(plan.split_factor, 2, "split_factor", isa)
        stages = _check_range(plan.stages, 2, 4, "stages", isa)
        if is_fp8 or is_nvfp4:
            s1 = _emit_parametric_tc_gemm(
                prog, bm=bm, bn=bn, bk=bk, stages=stages, split_k=split_k,
                is_fp8=is_fp8, is_nvfp4=is_nvfp4, scale_mode=("per_tensor" if is_fp8 else "none"),
                block_scale_ptx=True, out_bf16=False, plan=plan,
            )
            s2 = _emit_splitk_reduce(sanitize_ident(f"{s1.kernel_name}_reduce"), _collect_epilogues(prog, ()), _resolve_out_bf16(prog, None), split_k)
            srcs = (s1, s2)
        else:
            srcs = lower_tc_splitk_gemm_to_sm120_cuda(
                prog, split_k=split_k, bm=bm, bn=bn, bk=bk, stages=stages, plan=plan,
                weight_codec=prog.weight_codec, act_codomain=act_cd, skip_fwht=skip_fwht,
            )
    elif isa is LoweringISA.SM120_TC_FA:
        from .sm120_tc_jit import lower_tc_dual_view_fa_to_sm120_cuda, lower_tc_fa_to_sm120_cuda, lower_tc_paged_fa_to_sm120_cuda

        if prog.kv_codec is not None:
            raise ValueError(f"{isa.value} does not support kv_codec; refusing to silently drop it")
        _check_in(plan.split_factor, (1,), "split_factor", isa)
        bq, bkv = _check_in(plan.bm, (64,), "bm", isa), _check_in(plan.bk, (32, 64), "bk", isa)
        save_lse = bool(meta.get("save_lse", False))
        if prog.dual_view_kv is not None and prog.indirect_domain is not None:
            raise ValueError(f"{isa.value} cannot combine dual_view_kv with indirect_domain")
        if prog.dual_view_kv is not None:
            norm_eps = float(prog.dual_view_kv.norm_eps)
            raw_layout = str(prog.dual_view_kv.rope_layout).strip().lower()
            if raw_layout == "interleaved":
                rope_style = "interleaved"
            elif raw_layout == "half":
                rope_style = "neox"
            else:
                raise ValueError(f"{isa.value} unsupported dual_view_kv.rope_layout={prog.dual_view_kv.rope_layout!r}")
            dv_kwargs: dict[str, Any] = {
                "bq": bq, "bkv": bkv, "norm_eps": norm_eps, "rope_style": rope_style,
                "save_lse": save_lse, "plan": plan,
            }
            if "dual_view_kv" in inspect.signature(lower_tc_dual_view_fa_to_sm120_cuda).parameters:
                dv_kwargs["dual_view_kv"] = prog.dual_view_kv
            srcs = (lower_tc_dual_view_fa_to_sm120_cuda(prog, **dv_kwargs),)
        elif prog.indirect_domain is not None:
            if prog.indirect_domain.mode != "paged_kv":
                raise ValueError(f"{isa.value} does not support indirect_domain(mode={prog.indirect_domain.mode!r})")
            srcs = (lower_tc_paged_fa_to_sm120_cuda(prog, bq=bq, bkv=bkv, save_lse=save_lse, plan=plan),)
        else:
            srcs = (lower_tc_fa_to_sm120_cuda(prog, bq=bq, bkv=bkv, save_lse=save_lse, plan=plan),)
    elif isa is LoweringISA.SM120_TC_SPLITKV_FA:
        from .sm120_tc_jit import lower_tc_splitkv_fa_to_sm120_cuda

        if prog.kv_codec is not None:
            raise ValueError(f"{isa.value} does not support kv_codec; refusing to silently drop it")
        if prog.indirect_domain is not None:
            raise ValueError(f"{isa.value} does not support indirect_domain(mode={prog.indirect_domain.mode!r}); refusing to silently drop it")
        if prog.dual_view_kv is not None:
            raise ValueError(f"{isa.value} does not support dual_view_kv; refusing to silently drop it")
        save_lse = bool(meta.get("save_lse", False))
        srcs = lower_tc_splitkv_fa_to_sm120_cuda(
            prog, split_kv=_check_ge(plan.split_factor, 2, "split_factor", isa),
            bq=_check_in(plan.bm, (64,), "bm", isa), bkv=_check_in(plan.bk, (32, 64), "bk", isa),
            save_lse=save_lse, plan=plan,
        )
    elif isa is LoweringISA.SM120_C2_CHUNKED:
        from .sm120_jit_codegen import lower_chunked_c2_affine_scan_to_sm120_cuda

        srcs = lower_chunked_c2_affine_scan_to_sm120_cuda(prog, splits=_check_ge(plan.split_factor, 2, "split_factor", isa), plan=plan)
    elif isa is LoweringISA.SM120_SIMT_JIT:
        from .sm120_jit_codegen import lower_tile_monoid_to_sm120_cuda

        _check_ge(plan.split_factor, 1, "split_factor", isa)
        srcs = (lower_tile_monoid_to_sm120_cuda(prog, plan=plan, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec, skip_fwht=skip_fwht),)
    elif isa is LoweringISA.SM120_VREG_SASS:
        from .codec_algebra import AtomKind, CodecAtom, WireCodecExpr
        from .sm120_moe_sass import build_moe_nvfp4_grouped_cubin

        _check_in(plan.split_factor, (1,), "split_factor", isa)
        _check_ge(plan.bm, 1, "bm", isa)
        _check_ge(plan.bn, 1, "bn", isa)
        _check_ge(plan.bk, 16, "bk", isa)
        _check_ge(plan.num_subgroups, 1, "num_subgroups", isa)
        if int(prog.m) < 1 or int(prog.n) < 1 or int(prog.k) < 16 or (int(prog.k) % 16) != 0:
            raise ValueError(
                f"Infeasible {isa.value} NVFP4 MoE dimensions (m={prog.m}, n={prog.n}, k={prog.k}): "
                "requires m>=1, n>=1, k>=16 and k%16==0"
            )
        if prog.weight_codec is not None:
            wc_core = prog.weight_codec.payload if isinstance(prog.weight_codec, WireCodecExpr) else prog.weight_codec
            if not (isinstance(wc_core, CodecAtom) and wc_core.kind is AtomKind.FP4_E2M1):
                raise ValueError(
                    f"{isa.value} requires NVFP4 weight_codec (AtomKind.FP4_E2M1), got {prog.weight_codec!r}"
                )
        else:
            b_is_fp4 = len(prog.inputs) >= 2 and prog.inputs[1].primary_atom is TensorAtom.NVFP4_E2M1
            if not (is_nvfp4 or b_is_fp4):
                raise ValueError(
                    f"{isa.value} requires NVFP4 weights (exec_codomain={plan.exec_codomain!r}, "
                    f"rhs_atom={prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else None!r})"
                )
        if prog.indirect_domain is None or prog.indirect_domain.mode != "grouped_moe":
            raise ValueError(
                f"{isa.value} requires IndirectTileDomain(mode='grouped_moe'), got {prog.indirect_domain!r}; "
                "refusing silent downgrade to SM120_SIMT_JIT"
            )
        fc1, moe_act = _resolve_vreg_sass_moe_config(prog, isa)
        srcs = (build_moe_nvfp4_grouped_cubin(fc1=fc1, activation=moe_act),)
    else:
        raise ValueError(f"Unsupported SM120 ISA in _emit_sm120_cuda: {isa!r}")
    return _cuda_artifact(isa, prog, plan, node, srcs)


EMITTERS: dict[LoweringISA, EmitterFn] = {
    LoweringISA.APPLE_AIR_NAX_FULLK: lambda p, pl, n: _emit_apple_air_nax_gemm(p, pl, n, ks4=False),
    LoweringISA.APPLE_AIR_NAX_KS4: lambda p, pl, n: _emit_apple_air_nax_gemm(p, pl, n, ks4=True),
    LoweringISA.APPLE_AIR_NAX_ATTN: _emit_apple_air_nax_attn,
    LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM: _emit_apple_air_nax_mixed_stratum,
    LoweringISA.APPLE_AIR_NAX_CODEC: _emit_apple_nax_codec,
    LoweringISA.APPLE_AIR_SG8X8: lambda p, pl, n: _emit_apple_tile_air(LoweringISA.APPLE_AIR_SG8X8, p, pl, n),
    LoweringISA.APPLE_AIR_SPLIT_REDUCE: lambda p, pl, n: _emit_apple_tile_air(LoweringISA.APPLE_AIR_SPLIT_REDUCE, p, pl, n),
    LoweringISA.APPLE_AIR_C2_CHUNKED: lambda p, pl, n: _emit_apple_tile_air(LoweringISA.APPLE_AIR_C2_CHUNKED, p, pl, n),
    LoweringISA.APPLE_AIR_SIMT: lambda p, pl, n: _emit_apple_tile_air(LoweringISA.APPLE_AIR_SIMT, p, pl, n),
    LoweringISA.APPLE_ANE: lambda p, pl, n: _emit_apple_coprocessor(LoweringISA.APPLE_ANE, p, pl, n),
    LoweringISA.APPLE_SME2: lambda p, pl, n: _emit_apple_coprocessor(LoweringISA.APPLE_SME2, p, pl, n),
    LoweringISA.SM120_AOT_FA4: _emit_sm120_aot_fa4,
    LoweringISA.SM120_TC_JIT_UNSPLIT: lambda p, pl, n: _emit_sm120_cuda(LoweringISA.SM120_TC_JIT_UNSPLIT, p, pl, n),
    LoweringISA.SM120_TC_JIT_SPLITK: lambda p, pl, n: _emit_sm120_cuda(LoweringISA.SM120_TC_JIT_SPLITK, p, pl, n),
    LoweringISA.SM120_TC_FA: lambda p, pl, n: _emit_sm120_cuda(LoweringISA.SM120_TC_FA, p, pl, n),
    LoweringISA.SM120_TC_SPLITKV_FA: lambda p, pl, n: _emit_sm120_cuda(LoweringISA.SM120_TC_SPLITKV_FA, p, pl, n),
    LoweringISA.SM120_C2_CHUNKED: lambda p, pl, n: _emit_sm120_cuda(LoweringISA.SM120_C2_CHUNKED, p, pl, n),
    LoweringISA.SM120_SIMT_JIT: lambda p, pl, n: _emit_sm120_cuda(LoweringISA.SM120_SIMT_JIT, p, pl, n),
    LoweringISA.SM120_VREG_SASS: lambda p, pl, n: _emit_sm120_cuda(LoweringISA.SM120_VREG_SASS, p, pl, n),
}

assert set(EMITTERS.keys()) == set(LoweringISA), "Incomplete LoweringISA emitter table"


def _plan_compatible_with_node(prog: TileMonoidProgram, plan: ParetoTilePlan, node: NodeArch) -> bool:
    if plan.lowering_isa.value.startswith("apple_") != is_apple_gpu_node(node):
        return False
    if prog.arch_name and str(prog.arch_name).strip().lower() != str(node.sku_id).strip().lower():
        return False
    return True


def _replace_plan_in_frontier(
    frontier: tuple[ParetoTilePlan, ...],
    old_plan: ParetoTilePlan,
    new_plan: ParetoTilePlan,
) -> tuple[ParetoTilePlan, ...]:
    if not frontier:
        return (new_plan,)
    replaced = False
    out: list[ParetoTilePlan] = []
    for p in frontier:
        if p == old_plan:
            out.append(new_plan)
            replaced = True
        else:
            out.append(p)
    if not replaced:
        out.append(new_plan)
    return tuple(out)


def _merge_epilogue_op_kinds(prog: TileMonoidProgram, extra_ops: Sequence[Any]) -> TileMonoidProgram:
    if not extra_ops:
        return prog
    raw_existing = dict(prog.metadata).get("epilogue_op_kinds")
    merged: list[Any] = []
    seen: set[str] = set()
    existing_seq: Sequence[Any] = raw_existing if isinstance(raw_existing, (tuple, list)) else ((raw_existing,) if raw_existing else ())
    for item in (*existing_seq, *extra_ops):
        norm = str(getattr(item, "expr_kind", item) or "").strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            merged.append(item)
    return replace(
        prog,
        metadata=tuple((k, v) for k, v in prog.metadata if k != "epilogue_op_kinds") + (("epilogue_op_kinds", tuple(merged)),),
    )


def solve_and_lower(
    prog: TileMonoidProgram,
    node: NodeArch,
    *,
    measure_fn: Callable[[ParetoTilePlan], float] | None = None,
    force_resolve: bool = False,
) -> LoweredDispatchArtifact:
    type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
    existing = prog.selected_plan
    if not force_resolve and existing is not None and _plan_compatible_with_node(prog, existing, node):
        solved = prog
        plan: ParetoTilePlan | None = replace(existing, est_us=round(float(measure_fn(existing)), 3)) if measure_fn is not None else existing
        if plan is not existing:
            assert plan is not None
            solved = replace(
                solved,
                selected_plan=plan,
                pareto_frontier=_replace_plan_in_frontier(solved.pareto_frontier, existing, plan),
            )
    else:
        elaborated = pass_elaborate_multi_stratum_domains(prog, node)
        solved = pass_select_pareto_tile_plans(elaborated, node, measure_fn=measure_fn)
        plan = solved.selected_plan
    if plan is None:
        raise RuntimeError(f"No feasible lowering plan for {prog.name!r} on {node.sku_id!r}")
    return EMITTERS[plan.lowering_isa](solved, plan, node)


@dataclass(frozen=True)
class LoweredSolvedGraph:
    node_sku: str
    solved_graph: Any
    artifacts: tuple[tuple[str, LoweredDispatchArtifact], ...]
    total_est_us: float
    total_arena_bytes: int
    fused_seam_count: int
    materialized_seam_count: int
    solver_ledger: SolverLedger = EMPTY_SOLVER_LEDGER

    def __post_init__(self) -> None:
        require_solver_ledger(self.solver_ledger, context="LoweredSolvedGraph")
        parent = getattr(self.solved_graph, "solver_ledger", None)
        if parent is not None:
            self.solver_ledger.assert_preserves(parent, pass_name="LoweredSolvedGraph")


def lower_solved_tile_graph(solved: SolvedTileGraph, node: NodeArch, *, measure_fn: Callable[[Any], float] | None = None) -> LoweredSolvedGraph:
    lowered: list[tuple[str, LoweredDispatchArtifact]] = []
    updated_ops: list[SolvedTileOp] = []
    for op in solved.ops:
        prog = op.tile_program
        if prog is None:
            raise ValueError(f"SolvedTileOp {op.op_id!r} missing pre-lifted TileMonoidProgram")
        if op.fused_epilogue_ops:
            prog = _merge_epilogue_op_kinds(prog, op.fused_epilogue_ops)
        orig_plan = op.plan
        if orig_plan is None or orig_plan.lowering_isa is not op.lowering_isa:
            raise ValueError(f"SolvedTileOp {op.op_id!r} missing or mismatched ParetoTilePlan")
        type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
        plan = orig_plan
        if measure_fn is not None:
            plan = replace(orig_plan, est_us=round(float(measure_fn(orig_plan)), 3))
            prog = replace(
                prog,
                selected_plan=plan,
                pareto_frontier=_replace_plan_in_frontier(prog.pareto_frontier, orig_plan, plan),
            )
            updated_ops.append(replace(op, plan=plan, est_us=float(plan.est_us), tile_program=prog))
        else:
            updated_ops.append(op if prog is op.tile_program else replace(op, tile_program=prog))
        lowered.append((op.op_id, EMITTERS[op.lowering_isa](prog, plan, node)))
    if measure_fn is not None:
        total_est_us = round(sum(float(art.est_us) for _, art in lowered), 3)
        out_solved = replace(
            solved,
            ops=tuple(updated_ops),
            dp_plan=replace(solved.dp_plan, total_est_us=total_est_us),
        )
    else:
        total_est_us = float(solved.dp_plan.total_est_us)
        out_solved = solved if all(u is o for u, o in zip(updated_ops, solved.ops)) else replace(solved, ops=tuple(updated_ops))
    return LoweredSolvedGraph(
        node.sku_id,
        out_solved,
        tuple(lowered),
        total_est_us,
        int(out_solved.total_arena_bytes),
        int(out_solved.fused_seam_count),
        int(out_solved.materialized_seam_count),
        solver_ledger=out_solved.solver_ledger,
    )


__all__ = [
    "EMITTERS", "EmitterFn", "IndirectGridSpec", "LoweredDispatchArtifact",
    "LoweredSolvedGraph", "extract_indirect_grid_spec", "lower_solved_tile_graph", "solve_and_lower",
]
