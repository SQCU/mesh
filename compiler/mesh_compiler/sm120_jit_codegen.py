# SPDX-License-Identifier: Apache-2.0
"""Compositional TileMonoidIR -> SM120 Single-Kernel JIT Codegen & NVRTC Cache.

Replaces AOT template Cartesian products with direct AST-to-CUDA/PTX single-kernel
specialization from ``TileMonoidProgram`` nodes:
  - ``ContractNode`` (batched strided GEMM / contraction with FMA or IEEE contraction)
  - ``ReduceNode`` (``MonoidFoldNode``: C0_ADD, C0_MAX, C0_MIN, C1_ONLINE_SOFTMAX,
    C1_WELFORD, C1_ONLINE_LSE, C2_AFFINE_SCAN fwd/rev scalar/diag, C2_MATRIX_SCAN WY)
  - ``MapCoordNode`` (affine causal/window bounds tightening, scale, softcap, FWHT64)
  - ``TransferNode`` (``TileTransferEdge`` / ``ClusterCollectiveSpec`` fused
    ``st.release.sys.global.u32`` / ``ld.acquire.sys.global.u32`` VC signaling)
  - Arbitrary composed epilogue ops (``scale``, ``bias``, ``softcap``, ``silu``,
    ``gelu``, ``relu``, ``residual_add``, ``fwht64``)

Delegates NVRTC compilation, SHA-256 content-hashed caching, CUDA driver loading,
launch contract enforcement, and shared CUDA device preludes to
``sm120_nvrtc_runtime``. Pure Python stdlib + ``tile_monoid_ir`` (ZERO ``numpy``).
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, assert_never

from .abi_schema import (
    TAIL_SCALE_ALIGN_BYTES,
    emit_tail_scale_offset_c_expr,
    tail_scale_offset_bytes,
)
from .basis_gauge_types import (
    IndirectMode,
    MonoidKind,
    ScanDirection,
    parse_indirect_mode,
    parse_monoid_kind,
    parse_scan_direction,
    parse_tile_monoid_metadata,
    type_check_program,
)
from .codec_algebra import CodecExpr
from .codec_micro_ir import (
    CodecMicroProgram,
    emit_codec_cuda,
    lower_codec_expr,
)
from .contract_ir import TensorAtom
from .sm120_nvrtc_runtime import (
    BF16_ATOMIC_ADD_HELPER as _BF16_ATOMIC_ADD_HELPER,
    BF16_CONVERT_HELPERS as _BF16_HELPERS,
    CUDA_SUCCESS as _CUDA_SUCCESS,
    FP8_FP4_CONVERT_HELPERS as _FP8_FP4_HELPERS,
    FWHT64_HELPER as _FWHT64_HELPER,
    NVRTC_FP16_HELPERS as _NVRTC_FP16_HELPERS,
    NVRTC_SUCCESS as _NVRTC_SUCCESS,
    NVRTC_TYPE_PRELUDE as _NVRTC_TYPE_PRELUDE,
    ONLINE_LSE_PAIR_HELPER as _ONLINE_LSE_PAIR_HELPER,
    SM120_BACKEND as _SM120_BACKEND,
    SM120_FULL_WARP_XOR_MASKS_ASC as _SM120_FULL_WARP_XOR_MASKS_ASC,
    SM120_FULL_WARP_XOR_MASKS_DESC as _SM120_FULL_WARP_XOR_MASKS_DESC,
    SM120_QUAD_XOR_MASKS as _SM120_QUAD_XOR_MASKS,
    SM120_WARP_SIZE as _SM120_WARP_SIZE,
    TRANSFER_SYS_HELPERS as _TRANSFER_SYS_HELPERS,
    WARP_MAX_HELPER as _WARP_MAX_HELPER,
    WARP_MIN_HELPER as _WARP_MIN_HELPER,
    WARP_SUM_HELPER as _WARP_SUM_HELPER,
    CudaDriverBinding as _CudaDriverBinding,
    NvrtcBinding as _NvrtcBinding,
    Sm120CompiledKernelBase,
    Sm120NvrtcCacheBase,
    compile_ptx_with_nvcc as _compile_ptx_with_nvcc,
    cuda_codec_params_and_call_args as _cuda_codec_params_and_call_args,
    cuda_codec_spec_type as _cuda_codec_spec_type,
    emit_fwht64_helper as _emit_fwht64_helper,
    emit_scalar_epilogue_ops as _emit_scalar_epilogue_stmts_base,
    emit_smem_swizzle_fn as _emit_smem_swizzle_fn,
    emit_warp_reduce_helper as _emit_warp_reduce_helper,
    extract_guard_bounds as _extract_guard_bounds,
    find_library as _find_library,
    fmt_f32 as _fmt_f32,
    pack_kernel_args as _pack_kernel_args,
    plan_sm120_cta_lut_preload as _plan_sm120_cta_lut_preload,
    sanitize_ident as _sanitize_ident,
)
from .tile_monoid_ir import (
    ContractNode,
    EpilogueNode,
    FpContract,
    MapCoordNode,
    MonoidFoldNode,
    ParetoTilePlan,
    TileMonoidProgram,
    TileTransferEdge,
    resolve_canonical_epilogue,
)
from .vreg_verifier import KernelLaunchContract

# Public AST aliases matching the compositional TileMonoidIR vocabulary.
ReduceNode = MonoidFoldNode
TransferNode = TileTransferEdge

_SUPPORTED_EPILOGUE_KINDS = frozenset(
    {
        "scale",
        "bias",
        "softcap",
        "silu",
        "gelu",
        "relu",
        "tanh",
        "residual_add",
        "fwht64",
        "ifwht64",
        "quant_i8",
        "quant_fp8",
    }
)
_SCALAR_EPILOGUE_KINDS = frozenset(
    {
        "scale",
        "bias",
        "softcap",
        "silu",
        "gelu",
        "relu",
        "tanh",
        "residual_add",
    }
)
_STRUCTURAL_SIMT_EPILOGUE_EXPR_KINDS = frozenset(
    {
        "",
        "none",
        "id",
        "identity",
        "linear_epilogue",
        "normalize_lse",
        "recurrent_carry_epilogue",
        "scan_readout",
        "welford_norm",
        "rms_norm_scale",
        "pointwise_epilogue",
        "rope_epilogue",
        "repr_convert_epilogue",
        "store_partial_carrier",
        "transfer_epilogue",
    }
)


def _emit_scalar_epilogue_stmts(
    var: str,
    ep_ops: Sequence[Any],
    *,
    col_expr: str,
    out_idx_expr: str,
    res_is_bf16: bool,
    indent: str = "    ",
) -> tuple[list[str], list[tuple[str, str, str]], list[str]]:
    stmts: list[str] = []
    extra_params: list[tuple[str, str, str]] = []
    features: list[str] = []
    seen_p: set[str] = set()
    for op in ep_ops:
        if op.kind == "tanh":
            stmts.append(f"{indent}{var} = tanhf({var});")
            features.append("ep:tanh")
        else:
            s_i, p_i, f_i = _emit_scalar_epilogue_stmts_base(
                var,
                (op,),
                col_expr=col_expr,
                out_idx_expr=out_idx_expr,
                res_is_bf16=res_is_bf16,
                indent=indent,
            )
            stmts.extend(s_i)
            for p in p_i:
                if p[1] not in seen_p:
                    extra_params.append(p)
                    seen_p.add(p[1])
            features.extend(f_i)
    return stmts, extra_params, features


def _plan_num_warps(
    plan: ParetoTilePlan | None,
    default_warps: int,
    *,
    min_warps: int = 1,
    max_warps: int = 32,
) -> int:
    if plan is None or int(plan.num_subgroups) <= 0:
        return default_warps
    return max(min_warps, min(max_warps, int(plan.num_subgroups)))


def _require_supported_epilogues(
    ep_ops: tuple[EpilogueOp, ...],
    supported_kinds: frozenset[str],
    *,
    emitter: str,
) -> None:
    unsupported = [op.kind for op in ep_ops if op.kind not in supported_kinds]
    if unsupported:
        raise ValueError(
            f"SM120 SIMT emitter {emitter!r} does not support epilogue ops {unsupported!r} "
            f"(supported: {sorted(supported_kinds)})"
        )

_FP8_ENCODE_HELPER = """\
__device__ __forceinline__ uint16_t pack_e4m3x2_rn(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}
"""

_NVFP4_ENCODE_HELPER = """\
__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float x) {
    if (x <= 0.0f) return 0U;
    uint16_t pk;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\\n" : "=h"(pk) : "f"(x), "f"(0.0f));
    return static_cast<uint8_t>(pk & 0x7FU);
}
__device__ __forceinline__ float ue4m3_to_f32_u(uint8_t u) {
    uint32_t e = (static_cast<uint32_t>(u) >> 3) & 0xFU, m = static_cast<uint32_t>(u) & 7U;
    if (e == 0U) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120U) << 23) | (m << 20));
}
__device__ __forceinline__ uint8_t pack_e2m1x2_rn(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }\\n" : "=r"(out) : "f"(a), "f"(b));
    return static_cast<uint8_t>(out & 0xFFU);
#else
    float arr[2] = {a, b};
    uint32_t w = 0U;
    for (int j = 0; j < 2; ++j) {
        uint32_t s = (arr[j] < 0.0f) ? 8U : 0U;
        float av = fabsf(arr[j]);
        uint32_t c = (av >= 0.25f) + (av >= 0.75f) + (av >= 1.25f) + (av >= 1.75f) + (av >= 2.5f) + (av >= 3.5f) + (av >= 5.0f);
        w |= ((s | c) << (j * 4));
    }
    return static_cast<uint8_t>(w & 0xFFU);
#endif
}
"""

_POINTWISE_OP_KINDS = frozenset(
    {
        "add",
        "sub",
        "mul",
        "silu",
        "gelu",
        "swiglu",
        "geglu",
        "relu",
        "scale",
        "cast",
        "copy",
        "sigmoid",
        "tanh",
        "softcap",
        "add_scale",
        "res_scale",
        "elementwise",
        "residual_add",
    }
)
_POINTWISE_BINARY_OPS = frozenset({"add", "sub", "mul", "swiglu", "geglu", "add_scale", "res_scale", "residual_add"})


@dataclass(frozen=True)
class EpilogueOp:
    """Composable post-fold epilogue operation fused directly into registers."""

    kind: str
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _SUPPORTED_EPILOGUE_KINDS:
            raise ValueError(
                f"Unsupported epilogue op kind={self.kind!r}; "
                f"expected one of {sorted(_SUPPORTED_EPILOGUE_KINDS)}"
            )

    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)


def normalize_epilogue_ops(epilogue_ops: Sequence[Any]) -> tuple[EpilogueOp, ...]:
    """Normalize heterogeneous epilogue specs into canonical ``EpilogueOp`` tuples."""
    out: list[EpilogueOp] = []
    for item in epilogue_ops:
        if isinstance(item, EpilogueOp):
            out.append(item)
        elif isinstance(item, EpilogueNode):
            kind = str(item.expr_kind).strip().lower()
            if kind in ("", "none", "id", "identity"):
                continue
            out.append(EpilogueOp(kind=kind, params=tuple(item.params)))
        elif isinstance(item, str):
            kind = item.strip().lower()
            if kind in ("", "none", "id", "identity"):
                continue
            out.append(EpilogueOp(kind=kind))
        elif isinstance(item, dict):
            kind = str(item["kind"]).strip().lower()
            params = tuple(sorted((k, v) for k, v in item.items() if k != "kind"))
            out.append(EpilogueOp(kind=kind, params=params))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            kind = str(item[0]).strip().lower()
            if len(item) == 1:
                out.append(EpilogueOp(kind=kind))
            elif len(item) == 2 and isinstance(item[1], dict):
                params = tuple(sorted(item[1].items()))
                out.append(EpilogueOp(kind=kind, params=params))
            elif len(item) == 2:
                key = {
                    "softcap": "cap",
                    "scale": "alpha",
                    "residual_add": "beta",
                }.get(kind, "value")
                out.append(EpilogueOp(kind=kind, params=((key, item[1]),)))
            else:
                raise ValueError(f"Cannot parse epilogue tuple: {item!r}")
        else:
            raise TypeError(f"Unsupported epilogue op spec: {item!r}")
    return tuple(out)


@dataclass(frozen=True)
class Sm120JitKernelSource:
    """Generated minimal specialized SM120 CUDA kernel source and ABI metadata."""

    kernel_name: str
    cuda_source: str
    source_sha256: str
    program_kind: str
    monoid_kind: str
    epilogue_ops: tuple[EpilogueOp, ...]
    param_names: tuple[str, ...]
    param_ctypes: tuple[str, ...]
    default_block: tuple[int, int, int]
    smem_bytes: int
    features: tuple[str, ...]
    transfer_emit_mode: str = "none"
    launch_contract: KernelLaunchContract | None = None
    tile_config: tuple[tuple[str, Any], ...] = ()
    stage_role: str = ""
    output_param_names: tuple[str, ...] = ()
    weight_param_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.launch_contract is None:
            object.__setattr__(
                self,
                "launch_contract",
                KernelLaunchContract(
                    kernel_name=self.kernel_name,
                    required_block_dim=self.default_block,
                    min_smem_bytes=max(0, int(self.smem_bytes)),
                    min_ptr_align_bytes=16,
                ),
            )


def _atom_is_bf16(atom: TensorAtom | None) -> bool:
    return atom == TensorAtom.BF16


def _c_elem_type(is_bf16: bool) -> str:
    return "uint16_t" if is_bf16 else "float"


def _load_expr(ptr_expr: str, is_bf16: bool) -> str:
    return f"bf16_to_f32({ptr_expr})" if is_bf16 else ptr_expr


def _store_expr(val_expr: str, is_bf16: bool) -> str:
    return f"f32_to_bf16_rn({val_expr})" if is_bf16 else val_expr


def _fma_expr(a: str, b: str, c: str, fp_contract: FpContract) -> str:
    if fp_contract == FpContract.IEEE_RN:
        return f"__fadd_rn(__fmul_rn({a}, {b}), {c})"
    return f"fmaf({a}, {b}, {c})"


def _collect_effective_epilogues(
    prog: TileMonoidProgram,
    epilogue_ops: Sequence[Any],
) -> tuple[EpilogueOp, ...]:
    """Merge canonical ``resolve_canonical_epilogue(prog)`` with explicit composed ``epilogue_ops``."""
    merged: list[EpilogueOp] = []
    explicit = normalize_epilogue_ops(epilogue_ops)
    seen = {op.kind for op in explicit}
    cep = resolve_canonical_epilogue(prog)
    is_grouped_moe = prog.indirect_domain is not None and prog.indirect_domain.mode == "grouped_moe"

    if cep.expr_kind == "linear_epilogue":
        if cep.alpha != 1.0 and "scale" not in seen:
            merged.append(EpilogueOp("scale", (("alpha", float(cep.alpha)),)))
            seen.add("scale")
        if cep.has_bias and "bias" not in seen:
            merged.append(EpilogueOp("bias"))
            seen.add("bias")
        if cep.softcap > 0.0 and "softcap" not in seen:
            merged.append(EpilogueOp("softcap", (("cap", float(cep.softcap)),)))
            seen.add("softcap")
        if cep.act is not None and cep.act not in ("", "none", "id", "identity"):
            if not (is_grouped_moe and cep.act in ("swiglu", "geglu", "silu", "gelu", "relu")):
                if cep.act not in _SUPPORTED_EPILOGUE_KINDS:
                    raise ValueError(
                        f"Unsupported SIMT epilogue activation {cep.act!r} in program {prog.name!r} "
                        f"(supported: {sorted(_SUPPORTED_EPILOGUE_KINDS)})"
                    )
                if cep.act not in seen:
                    merged.append(EpilogueOp(cep.act))
                    seen.add(cep.act)
        if cep.has_residual and "residual_add" not in seen:
            beta_val = float(cep.beta) if float(cep.beta) != 0.0 else 1.0
            merged.append(EpilogueOp("residual_add", (("beta", beta_val),)))
            seen.add("residual_add")
    elif cep.expr_kind not in _STRUCTURAL_SIMT_EPILOGUE_EXPR_KINDS:
        if cep.expr_kind not in seen:
            merged.append(EpilogueOp(cep.expr_kind, tuple(prog.epilogue.params)))
            seen.add(cep.expr_kind)
    elif cep.act is not None and cep.act not in ("", "none", "id", "identity"):
        if not (is_grouped_moe and cep.act in ("swiglu", "geglu", "silu", "gelu", "relu")):
            if cep.act not in _SUPPORTED_EPILOGUE_KINDS:
                raise ValueError(
                    f"Unsupported SIMT epilogue activation {cep.act!r} in program {prog.name!r} "
                    f"(supported: {sorted(_SUPPORTED_EPILOGUE_KINDS)})"
                )
            if cep.act not in seen:
                merged.append(EpilogueOp(cep.act))
                seen.add(cep.act)

    ep_params = dict(prog.epilogue.params)
    meta_d = dict(prog.metadata)
    raw_decl = ep_params.get("epilogue_ops") or meta_d.get("epilogue_ops") or ()
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else None
    if raw_decl:
        for dop in normalize_epilogue_ops(raw_decl):
            if dop.kind not in seen:
                merged.append(dop)
                seen.add(dop.kind)
    for k in cep.op_kinds:
        if k in ("", "none", "id", "identity"):
            continue
        if k == "cast_bf16" and out_atom == TensorAtom.BF16:
            continue
        if k == "cast_f32" and out_atom == TensorAtom.FP32:
            continue
        if k not in seen:
            merged.append(EpilogueOp(k))
            seen.add(k)

    merged.extend(explicit)
    return tuple(merged)


def _resolve_transfer_mode(
    prog: TileMonoidProgram,
    transfer_node: TileTransferEdge | None,
) -> str:
    if transfer_node is not None:
        return "p2p_push_signal"
    if (
        prog.collective_spec is not None
        or prog.collective_schedule
        or prog.fabric_schedule is not None
    ):
        return "st_release_sys"
    return "none"


def _transfer_tail_params_and_stmt(
    transfer_mode: str,
) -> tuple[list[tuple[str, str, str]], list[str], list[str]]:
    if transfer_mode == "none":
        return [], [], []
    params = [
        ("const uint32_t* __restrict__ vc_dev_seq", "vc_dev_seq", "ptr"),
        ("uint32_t* __restrict__ vc_dev_done", "vc_dev_done", "ptr"),
        ("uint32_t* __restrict__ vc_peer_flag", "vc_peer_flag", "ptr"),
        ("int32_t vc_id", "vc_id", "i32"),
    ]
    tail = [
        "    if (vc_peer_flag != nullptr && vc_dev_seq != nullptr && vc_dev_done != nullptr) {",
        "        signal_vc_last_cta(vc_dev_seq, vc_dev_done, vc_peer_flag, vc_id);",
        "    }",
    ]
    return params, tail, [f"transfer:{transfer_mode}"]


def _build_jit_source(
    *,
    kernel_name: str,
    helpers: list[str],
    body_lines: list[str],
    program_kind: str,
    monoid_kind: str,
    epilogue_ops: tuple[EpilogueOp, ...],
    params: Sequence[tuple[str, str, str]],
    default_block: tuple[int, int, int],
    smem_bytes: int,
    features: Sequence[str],
    transfer_mode: str = "none",
    tile_config: tuple[tuple[str, Any], ...] = (),
    stage_role: str = "",
    output_param_names: tuple[str, ...] = (),
    weight_param_names: tuple[str, ...] = (),
) -> Sm120JitKernelSource:
    cuda_source = "\n".join(helpers + body_lines) + "\n"
    return Sm120JitKernelSource(
        kernel_name=kernel_name,
        cuda_source=cuda_source,
        source_sha256=hashlib.sha256(cuda_source.encode("utf-8")).hexdigest(),
        program_kind=program_kind,
        monoid_kind=monoid_kind,
        epilogue_ops=epilogue_ops,
        param_names=tuple(p[1] for p in params),
        param_ctypes=tuple(p[2] for p in params),
        default_block=default_block,
        smem_bytes=smem_bytes,
        features=tuple(features),
        transfer_emit_mode=transfer_mode,
        tile_config=tile_config,
        stage_role=stage_role,
        output_param_names=output_param_names,
        weight_param_names=weight_param_names,
    )


def _warp_online_lse_reduce_lines() -> list[str]:
    return [
        line
        for mask in _SM120_FULL_WARP_XOR_MASKS_DESC
        for line in (
            "    {",
            f"        const float om = __shfl_xor_sync(0xFFFFFFFFU, m_loc, {int(mask)});",
            f"        const float os = __shfl_xor_sync(0xFFFFFFFFU, s_loc, {int(mask)});",
            "        online_lse_pair(m_loc, s_loc, om, os);",
            "    }",
        )
    ]


def _extract_lse_score_mods(prog: TileMonoidProgram) -> tuple[list[str], list[str]]:
    meta = dict(prog.metadata)
    softcap = float(meta.get("softcap", 0.0))
    scale = 1.0
    for mn in prog.fold.body:
        if isinstance(mn, MapCoordNode):
            mp = dict(mn.params)
            if "softcap" in mp and float(mp["softcap"]) > 0.0:
                softcap = float(mp["softcap"])
            if "scale" in mp:
                scale = float(mp["scale"])
    mod_stmts: list[str] = []
    feats: list[str] = []
    if scale != 1.0:
        mod_stmts.append(f"        val *= {_fmt_f32(scale)};")
        feats.append(f"scale({scale:g})")
    if softcap > 0.0:
        mod_stmts.append(
            f"        val = {_fmt_f32(softcap)} * tanhf(val * {_fmt_f32(1.0 / softcap)});"
        )
        feats.append(f"softcap({softcap:g})")
    return mod_stmts, feats


# ---------------------------------------------------------------------------
# Specialized AST Lowering Emitters (Zero Dead Branches!)
# ---------------------------------------------------------------------------


def _emit_contract_c0_codec_kernel(
    prog: TileMonoidProgram,
    c_node: ContractNode,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    weight_micro: CodecMicroProgram,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_contract_c0_codec_kernel")
    a_bf16 = _atom_is_bf16(c_node.lhs.primary_atom)
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type
        else c_node.lhs.primary_atom
    )
    o_bf16 = _atom_is_bf16(o_atom)

    a_strides = c_node.lhs.layout.strides
    o_strides = (
        prog.epilogue.out_type.layout.strides
        if prog.epilogue.out_type
        else (prog.m * prog.n, prog.n, 1)
    )
    sa_b, sa_m, sa_k = (
        (int(a_strides[0]), int(a_strides[1]), int(a_strides[2]))
        if len(a_strides) == 3
        else (prog.m * prog.k, prog.k, 1)
    )
    so_b, so_m, so_n = (
        (int(o_strides[0]), int(o_strides[1]), int(o_strides[2]))
        if len(o_strides) == 3
        else (prog.m * prog.n, prog.n, 1)
    )

    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "acc",
        ep_ops,
        col_expr="n",
        out_idx_expr="out_idx",
        res_is_bf16=o_bf16,
        indent="                ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    eff_plan = plan if plan is not None else prog.selected_plan
    if eff_plan is None:
        raise ValueError(
            f"TileMonoidProgram {prog.name!r} requires a solved ParetoTilePlan before SM120 SIMT codec contract lowering"
        )
    m_tile = max(1, min(int(eff_plan.bm), 16))
    n_warps = max(1, int(eff_plan.num_subgroups))
    lut_budget: int | None = int(eff_plan.lut_sram_bytes)
    threads = n_warps * 32
    n_per_cta = n_warps
    lut_lines, ptr_ov, lut_smem, lut_feats = _plan_sm120_cta_lut_preload(
        weight_micro, "w_", smem_base_expr="s_lut_raw", threads=threads, lut_budget_bytes=lut_budget,
    )
    codec_params, codec_call_args = _cuda_codec_params_and_call_args(
        weight_micro,
        "w_",
        "((int64_t)b * N + n) * num_kb + kb",
        "kb",
        row_idx_expr="n",
        ptr_overrides=ptr_ov,
    )

    a_ty, o_ty = _c_elem_type(a_bf16), _c_elem_type(o_bf16)
    params: list[tuple[str, str, str]] = [
        (f"const {a_ty}* __restrict__ A", "A", "ptr"),
        *codec_params,
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        *ep_params,
        *tx_params,
    ]
    codec_fn_name = f"{kernel_name}_decode_w"
    helpers = [_NVRTC_TYPE_PRELUDE, _NVRTC_FP16_HELPERS, _FP8_FP4_HELPERS, _FWHT64_HELPER, _WARP_SUM_HELPER]
    if a_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)
    helpers.append(emit_codec_cuda(weight_micro, codec_fn_name))

    sig_params = ",\n    ".join(p[0] for p in params)
    call_str = ", ".join([*codec_call_args, "lane", "w0", "w1"])
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        *(["    extern __shared__ uint4 s_lut_raw[];"] if lut_smem else []),
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t wid = tid >> 5;",
        "    const uint32_t lane = static_cast<uint32_t>(tid & 31);",
        *lut_lines,
        f"    const int32_t n = static_cast<int32_t>(blockIdx.x) * {n_per_cta} + wid;",
        f"    const int32_t m0 = static_cast<int32_t>(blockIdx.y) * {m_tile};",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (m0 < M && n < N && b < batch) {",
        "        const int32_t num_kb = K >> 6;",
        f"        float acc_r[{m_tile}];",
        f"        #pragma unroll\n        for (int32_t mi = 0; mi < {m_tile}; ++mi) acc_r[mi] = 0.0f;",
        f"        const int64_t a_batch = static_cast<int64_t>(b) * {sa_b}LL;",
        "        for (int32_t kb = 0; kb < num_kb; ++kb) {",
        "            float w0 = 0.0f, w1 = 0.0f;",
        f"            {codec_fn_name}({call_str});",
        "            const int32_t k0 = (kb << 6) + static_cast<int32_t>(lane << 1);",
        f"            #pragma unroll\n            for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
        "                const int32_t row = m0 + mi;",
        "                if (row < M) {",
        f"                    const int64_t a_row = a_batch + static_cast<int64_t>(row) * {sa_m}LL;",
        f"                    const float aa = {_load_expr(f'A[a_row + static_cast<int64_t>(k0) * {sa_k}LL]', a_bf16)};",
        f"                    const float ab = {_load_expr(f'A[a_row + static_cast<int64_t>(k0 + 1) * {sa_k}LL]', a_bf16)};",
        f"                    acc_r[mi] = {_fma_expr('aa', 'w0', 'acc_r[mi]', c_node.fp_contract)};",
        f"                    acc_r[mi] = {_fma_expr('ab', 'w1', 'acc_r[mi]', c_node.fp_contract)};",
        "                }",
        "            }",
        "        }",
        f"        #pragma unroll\n        for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
        "            float acc = warp_reduce_sum(acc_r[mi]);",
        "            const int32_t row = m0 + mi;",
        "            if (lane == 0U && row < M) {",
        f"                const int64_t out_idx = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(n) * {so_n}LL;",
        "                (void)out_idx;",
        *ep_stmts,
        f"                O[out_idx] = {_store_expr('acc', o_bf16)};",
        "            }",
        "        }",
        "    }",
        *tx_tail,
        "}",
    ]
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=lut_smem,
        features=[
            "contract_codec_micro_ir",
            f"c0_codec_gemv:mt{m_tile}",
            f"codec_bpe:{weight_micro.effective_bpe:.3f}",
            f"fp:{c_node.fp_contract.value}",
            *lut_feats,
            *ep_feats,
            *tx_feats,
        ],
        transfer_mode=transfer_mode,
        tile_config=(("m_tile", m_tile), ("n_per_cta", n_per_cta)),
        stage_role="simt_gemm",
        output_param_names=("O",),
        weight_param_names=tuple(p[1] for p in codec_params if p[2] == "ptr"),
    )


def _emit_contract_c0_kernel(
    prog: TileMonoidProgram,
    c_node: ContractNode,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    weight_micro: CodecMicroProgram | None = None,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    if weight_micro is not None:
        return _emit_contract_c0_codec_kernel(
            prog, c_node, ep_ops, kernel_name, transfer_mode, weight_micro, plan=plan
        )
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS | {"fwht64"}, emitter="_emit_contract_c0_kernel")
    a_bf16 = _atom_is_bf16(c_node.lhs.primary_atom)
    b_bf16 = _atom_is_bf16(c_node.rhs.primary_atom)
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type
        else c_node.lhs.primary_atom
    )
    o_bf16 = _atom_is_bf16(o_atom)
    has_fwht64 = any(op.kind == "fwht64" for op in ep_ops)

    a_strides = c_node.lhs.layout.strides
    b_strides = c_node.rhs.layout.strides
    o_strides = (
        prog.epilogue.out_type.layout.strides
        if prog.epilogue.out_type
        else (prog.m * prog.n, prog.n, 1)
    )
    sa_b, sa_m, sa_k = (
        (int(a_strides[0]), int(a_strides[1]), int(a_strides[2]))
        if len(a_strides) == 3
        else (prog.m * prog.k, prog.k, 1)
    )
    sb_b, sb_n, sb_k = (
        (int(b_strides[0]), int(b_strides[1]), int(b_strides[2]))
        if len(b_strides) == 3
        else (prog.n * prog.k, prog.k, 1)
    )
    so_b, so_m, so_n = (
        (int(o_strides[0]), int(o_strides[1]), int(o_strides[2]))
        if len(o_strides) == 3
        else (prog.m * prog.n, prog.n, 1)
    )

    scalar_eps = tuple(op for op in ep_ops if op.kind != "fwht64")
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "acc",
        scalar_eps,
        col_expr="col",
        out_idx_expr="out_idx",
        res_is_bf16=o_bf16,
        indent="        ",
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    if c_node.lhs.primary_atom not in (TensorAtom.BF16, TensorAtom.FP32):
        raise ValueError(
            f"SM120 SIMT contract emitter supports only BF16/FP32 LHS activations, "
            f"got {c_node.lhs.primary_atom!r} (route tail-scaled i8/fp8 via SM120_TC_JIT_*)"
        )
    if c_node.rhs.primary_atom not in (TensorAtom.BF16, TensorAtom.FP32):
        raise ValueError(
            f"SM120 SIMT contract emitter supports only BF16/FP32 RHS weights, "
            f"got {c_node.rhs.primary_atom!r}"
        )

    a_ty, b_ty, o_ty = _c_elem_type(a_bf16), _c_elem_type(b_bf16), _c_elem_type(o_bf16)
    params: list[tuple[str, str, str]] = [
        (f"const {a_ty}* __restrict__ A", "A", "ptr"),
        (f"const {b_ty}* __restrict__ B", "B", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t N", "N", "i32"),
        ("int32_t K", "K", "i32"),
        *ep_params,
        *tx_params,
    ]
    helpers = [_NVRTC_TYPE_PRELUDE]
    if a_bf16 or b_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if has_fwht64:
        helpers.append(_FWHT64_HELPER)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    eff_plan = plan if plan is not None else prog.selected_plan
    if eff_plan is None:
        raise ValueError(
            f"TileMonoidProgram {prog.name!r} requires a solved ParetoTilePlan before SM120 SIMT contract lowering "
            "(refusing inline GEMV fallback heuristic)"
        )
    sig_params = ",\n    ".join(p[0] for p in params)
    use_gemv = (
        (not has_fwht64)
        and sa_k == 1
        and sb_k == 1
        and so_n == 1
        and eff_plan.exec_mode == "gemv"
    )
    if use_gemv:
        m_tile = max(1, min(int(eff_plan.bm), 16))
        n_warps = max(1, int(eff_plan.num_subgroups))
        n_per_cta = n_warps
        threads = n_warps * 32
        helpers.append(_WARP_SUM_HELPER)
        gemv_ep_stmts, _, _ = _emit_scalar_epilogue_stmts(
            "acc", scalar_eps, col_expr="col", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="                "
        )
        if a_bf16 and b_bf16:
            k_loop = [
                f"        const int64_t a_batch = static_cast<int64_t>(b) * {sa_b}LL;",
                f"        const int64_t b_batch = static_cast<int64_t>(b) * {sb_b}LL;",
                "        const bool aligned_v4 = ((K & 7) == 0)"
                " && ((reinterpret_cast<uintptr_t>(A + a_batch) & 15ULL) == 0ULL)"
                " && ((reinterpret_cast<uintptr_t>(B + b_batch) & 15ULL) == 0ULL);",
                "        if (aligned_v4) {",
                f"            const uint4* __restrict__ b_row4 = reinterpret_cast<const uint4*>(B + b_batch + static_cast<int64_t>(col) * {sb_n}LL);",
                "            const int32_t k8_lim = K >> 3;",
                "            for (int32_t k8 = lane; k8 < k8_lim; k8 += 32) {",
                "                const uint4 bv = b_row4[k8];",
                "                const float w0 = __uint_as_float(bv.x << 16U);",
                "                const float w1 = __uint_as_float(bv.x & 0xFFFF0000U);",
                "                const float w2 = __uint_as_float(bv.y << 16U);",
                "                const float w3 = __uint_as_float(bv.y & 0xFFFF0000U);",
                "                const float w4 = __uint_as_float(bv.z << 16U);",
                "                const float w5 = __uint_as_float(bv.z & 0xFFFF0000U);",
                "                const float w6 = __uint_as_float(bv.w << 16U);",
                "                const float w7 = __uint_as_float(bv.w & 0xFFFF0000U);",
                f"                #pragma unroll\n                for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
                "                    const int32_t row = m0 + mi;",
                "                    if (row < M) {",
                f"                        const uint4 av = reinterpret_cast<const uint4*>(A + a_batch + static_cast<int64_t>(row) * {sa_m}LL)[k8];",
                "                        float s = acc_r[mi];",
                "                        s = fmaf(__uint_as_float(av.x << 16U), w0, s);",
                "                        s = fmaf(__uint_as_float(av.x & 0xFFFF0000U), w1, s);",
                "                        s = fmaf(__uint_as_float(av.y << 16U), w2, s);",
                "                        s = fmaf(__uint_as_float(av.y & 0xFFFF0000U), w3, s);",
                "                        s = fmaf(__uint_as_float(av.z << 16U), w4, s);",
                "                        s = fmaf(__uint_as_float(av.z & 0xFFFF0000U), w5, s);",
                "                        s = fmaf(__uint_as_float(av.w << 16U), w6, s);",
                "                        s = fmaf(__uint_as_float(av.w & 0xFFFF0000U), w7, s);",
                "                        acc_r[mi] = s;",
                "                    }",
                "                }",
                "            }",
                "        } else {",
                f"            const int64_t b_row = b_batch + static_cast<int64_t>(col) * {sb_n}LL;",
                "            for (int32_t k = lane; k < K; k += 32) {",
                "                const float w = bf16_to_f32(B[b_row + k]);",
                f"                #pragma unroll\n                for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
                "                    const int32_t row = m0 + mi;",
                f"                    if (row < M) acc_r[mi] = fmaf(bf16_to_f32(A[a_batch + static_cast<int64_t>(row) * {sa_m}LL + k]), w, acc_r[mi]);",
                "                }",
                "            }",
                "        }",
            ]
        else:
            k_loop = [
                f"        const int64_t a_batch = static_cast<int64_t>(b) * {sa_b}LL;",
                f"        const int64_t b_row = static_cast<int64_t>(b) * {sb_b}LL + static_cast<int64_t>(col) * {sb_n}LL;",
                "        for (int32_t k = lane; k < K; k += 32) {",
                f"            const float w = {_load_expr('B[b_row + k]', b_bf16)};",
                f"            #pragma unroll\n            for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
                "                const int32_t row = m0 + mi;",
                f"                if (row < M) acc_r[mi] = {_fma_expr(_load_expr(f'A[a_batch + static_cast<int64_t>(row) * {sa_m}LL + k]', a_bf16), 'w', 'acc_r[mi]', c_node.fp_contract)};",
                "            }",
                "        }",
            ]
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    const int32_t wid = tid >> 5;",
            "    const int32_t lane = tid & 31;",
            f"    const int32_t col = static_cast<int32_t>(blockIdx.x) * {n_per_cta} + wid;",
            f"    const int32_t m0 = static_cast<int32_t>(blockIdx.y) * {m_tile};",
            "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
            "    if (m0 < M && col < N && b < batch) {",
            f"        float acc_r[{m_tile}];",
            f"        #pragma unroll\n        for (int32_t mi = 0; mi < {m_tile}; ++mi) acc_r[mi] = 0.0f;",
            *k_loop,
            f"        #pragma unroll\n        for (int32_t mi = 0; mi < {m_tile}; ++mi) {{",
            "            float acc = warp_reduce_sum(acc_r[mi]);",
            "            const int32_t row = m0 + mi;",
            "            if (lane == 0 && row < M) {",
            f"                const int64_t out_idx = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col) * {so_n}LL;",
            "                (void)out_idx;",
            *gemv_ep_stmts,
            f"                O[out_idx] = {_store_expr('acc', o_bf16)};",
            "            }",
            "        }",
            "    }",
            *tx_tail,
            "}",
        ]
        return _build_jit_source(
            kernel_name=kernel_name,
            helpers=helpers,
            body_lines=body_lines,
            program_kind=prog.kind,
            monoid_kind=prog.monoid.combine_kind,
            epilogue_ops=ep_ops,
            params=params,
            default_block=(threads, 1, 1),
            smem_bytes=0,
            features=[f"c0_gemv_v4:mt{m_tile}", f"fp:{c_node.fp_contract.value}", *ep_feats, *tx_feats],
            transfer_mode=transfer_mode,
            tile_config=(("m_tile", m_tile), ("n_per_cta", n_per_cta)),
            stage_role="simt_gemv",
            output_param_names=("O",),
            weight_param_names=("B",),
        )
    if has_fwht64:
        ep0, _, _ = _emit_scalar_epilogue_stmts(
            "acc0", scalar_eps, col_expr="col0", out_idx_expr="out_idx0", res_is_bf16=o_bf16, indent="        "
        )
        ep1, _, _ = _emit_scalar_epilogue_stmts(
            "acc1", scalar_eps, col_expr="(col0 + 1)", out_idx_expr="out_idx1", res_is_bf16=o_bf16, indent="        "
        )
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
            "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);",
            "    const unsigned int lane = static_cast<unsigned int>(threadIdx.x);",
            "    const int32_t col0 = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(lane) * 2;",
            "    if (b >= batch || row >= M) return;",
            f"    const int64_t a_base = static_cast<int64_t>(b) * {sa_b}LL + static_cast<int64_t>(row) * {sa_m}LL;",
            f"    const int64_t b_batch = static_cast<int64_t>(b) * {sb_b}LL;",
            "    float acc0 = 0.0f;",
            "    float acc1 = 0.0f;",
            "    for (int32_t k = 0; k < K; ++k) {",
            f"        const float av = {_load_expr(f'A[a_base + static_cast<int64_t>(k) * {sa_k}LL]', a_bf16)};",
            "        if (col0 < N) {",
            f"            const float bv0 = {_load_expr(f'B[b_batch + static_cast<int64_t>(col0) * {sb_n}LL + static_cast<int64_t>(k) * {sb_k}LL]', b_bf16)};",
            f"            acc0 = {_fma_expr('av', 'bv0', 'acc0', c_node.fp_contract)};",
            "        }",
            "        if (col0 + 1 < N) {",
            f"            const float bv1 = {_load_expr(f'B[b_batch + static_cast<int64_t>(col0 + 1) * {sb_n}LL + static_cast<int64_t>(k) * {sb_k}LL]', b_bf16)};",
            f"            acc1 = {_fma_expr('av', 'bv1', 'acc1', c_node.fp_contract)};",
            "        }",
            "    }",
            "    if (col0 < N) {",
            f"        const int64_t out_idx0 = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col0) * {so_n}LL;",
            "        (void)out_idx0;",
            *ep0,
            "    }",
            "    if (col0 + 1 < N) {",
            f"        const int64_t out_idx1 = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col0 + 1) * {so_n}LL;",
            "        (void)out_idx1;",
            *ep1,
            "    }",
            "    fwht64_warp_pair(acc0, acc1, lane);",
            "    if (col0 < N) {",
            f"        const int64_t out_idx0 = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col0) * {so_n}LL;",
            f"        O[out_idx0] = {_store_expr('acc0', o_bf16)};",
            "    }",
            "    if (col0 + 1 < N) {",
            f"        const int64_t out_idx1 = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col0 + 1) * {so_n}LL;",
            f"        O[out_idx1] = {_store_expr('acc1', o_bf16)};",
            "    }",
            *tx_tail,
            "}",
        ]
        default_block = (32, 4, 1)
        smem_bytes = 0
    else:
        fma_line = _fma_expr("sm_a[ty][tk]", "sm_b[tx][tk]", "acc", c_node.fp_contract)
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            "    constexpr int TILE = 16;",
            "    __shared__ float sm_a[TILE][TILE];",
            "    __shared__ float sm_b[TILE][TILE];",
            "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
            "    const int32_t tx = static_cast<int32_t>(threadIdx.x);",
            "    const int32_t ty = static_cast<int32_t>(threadIdx.y);",
            "    const int32_t row = static_cast<int32_t>(blockIdx.y) * TILE + ty;",
            "    const int32_t col = static_cast<int32_t>(blockIdx.x) * TILE + tx;",
            "    const int32_t b_row = static_cast<int32_t>(blockIdx.x) * TILE + ty;",
            "    if (b >= batch) return;",
            f"    const int64_t a_batch = static_cast<int64_t>(b) * {sa_b}LL;",
            f"    const int64_t b_batch = static_cast<int64_t>(b) * {sb_b}LL;",
            "    float acc = 0.0f;",
            "    for (int32_t k0 = 0; k0 < K; k0 += TILE) {",
            "        const int32_t ak = k0 + tx;",
            "        sm_a[ty][tx] = (row < M && ak < K)",
            f"            ? {_load_expr(f'A[a_batch + static_cast<int64_t>(row) * {sa_m}LL + static_cast<int64_t>(ak) * {sa_k}LL]', a_bf16)}",
            "            : 0.0f;",
            "        const int32_t bk = k0 + tx;",
            "        sm_b[ty][tx] = (b_row < N && bk < K)",
            f"            ? {_load_expr(f'B[b_batch + static_cast<int64_t>(b_row) * {sb_n}LL + static_cast<int64_t>(bk) * {sb_k}LL]', b_bf16)}",
            "            : 0.0f;",
            "        __syncthreads();",
            "        #pragma unroll",
            "        for (int tk = 0; tk < TILE; ++tk) {",
            f"            acc = {fma_line};",
            "        }",
            "        __syncthreads();",
            "    }",
            "    if (row < M && col < N) {",
            f"        const int64_t out_idx = static_cast<int64_t>(b) * {so_b}LL + static_cast<int64_t>(row) * {so_m}LL + static_cast<int64_t>(col) * {so_n}LL;",
            *ep_stmts,
            f"        O[out_idx] = {_store_expr('acc', o_bf16)};",
            "    }",
            *tx_tail,
            "}",
        ]
        default_block = (16, 16, 1)
        smem_bytes = 2 * 16 * 16 * 4

    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=default_block,
        smem_bytes=smem_bytes,
        features=["contract_smem_tiled", f"fp:{c_node.fp_contract.value}", *ep_feats, *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("has_fwht64", has_fwht64), ("m_tile", 4 if has_fwht64 else 16)),
        stage_role="simt_gemm",
        output_param_names=("O",),
        weight_param_names=("B",),
    )


def _emit_c0_row_reduce_kernel(
    prog: TileMonoidProgram,
    combine_kind: str,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_c0_row_reduce_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_bf16 = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32)
    op_table = {
        "max": ("-__uint_as_float(0x7F800000U)", "fmaxf(acc, v)", "warp_reduce_max", _WARP_MAX_HELPER),
        "min": ("__uint_as_float(0x7F800000U)", "fminf(acc, v)", "warp_reduce_min", _WARP_MIN_HELPER),
    }
    id_val, acc_expr, warp_fn, warp_helper = op_table.get(
        combine_kind, ("0.0f", "acc + v", "warp_reduce_sum", _WARP_SUM_HELPER)
    )
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "res", ep_ops, col_expr="row", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="        "
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)
    params: list[tuple[str, str, str]] = [
        (f"const {in_ty}* __restrict__ X", "X", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t K", "K", "i32"),
        *ep_params,
        *tx_params,
    ]
    helpers = [_NVRTC_TYPE_PRELUDE, warp_helper]
    if in_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        f"    __shared__ float sm[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || row >= M) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t lane = tid & 31;",
        "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K;",
        f"    float acc = {id_val};",
        "    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
        f"        const float v = {_load_expr('X[row_off + k]', in_bf16)};",
        f"        acc = {acc_expr};",
        "    }",
        f"    acc = {warp_fn}(acc);",
        "    if (lane == 0) sm[warp] = acc;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        float res = (lane < {n_warps}) ? sm[lane] : {id_val};",
        f"        res = {warp_fn}(res);",
        "        if (lane == 0) {",
        "            const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
        *ep_stmts,
        f"            O[out_idx] = {_store_expr('res', o_bf16)};",
        "        }",
        "    }",
        *tx_tail,
        "}",
    ]
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=n_warps * 4,
        features=[f"c0_reduce:{combine_kind}", *ep_feats, *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="row_reduce",
        output_param_names=("O",),
        weight_param_names=(),
    )


def _emit_c1_welford_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    _require_supported_epilogues(ep_ops, frozenset(), emitter="_emit_c1_welford_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_bf16 = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32)
    ep_pd = dict(prog.epilogue.params)
    meta = dict(prog.metadata)
    eps = float(ep_pd.get("eps", meta.get("eps", 1e-5)))
    emit_norm = prog.epilogue.expr_kind == "welford_norm"

    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    params: list[tuple[str, str, str]] = [
        (f"const {in_ty}* __restrict__ X", "X", "ptr"),
        ("float* __restrict__ out_mean", "out_mean", "ptr"),
        ("float* __restrict__ out_var", "out_var", "ptr"),
        *([(f"{o_ty}* __restrict__ out_norm", "out_norm", "ptr")] if emit_norm else []),
        ("int32_t batch", "batch", "i32"),
        ("int32_t M", "M", "i32"),
        ("int32_t K", "K", "i32"),
        *tx_params,
    ]
    helpers = [_NVRTC_TYPE_PRELUDE]
    if in_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)
    helpers.append(
        """\
__device__ __forceinline__ void chan_welford_combine(
    float& c_a, float& m_a, float& m2_a,
    float c_b, float m_b, float m2_b) {
    const float c = c_a + c_b;
    if (c <= 0.0f) { c_a = 0.0f; m_a = 0.0f; m2_a = 0.0f; return; }
    if (c_a <= 0.0f) { c_a = c_b; m_a = m_b; m2_a = m2_b; return; }
    if (c_b <= 0.0f) return;
    const float inv_c = 1.0f / c;
    const float delta = m_b - m_a;
    m_a = m_a + delta * (c_b * inv_c);
    m2_a = m2_a + m2_b + (delta * delta) * ((c_a * inv_c) * c_b);
    c_a = c;
}
"""
    )
    norm_block = (
        [
            "    __syncthreads();",
            "    if (out_norm != nullptr) {",
            "        const float row_mean = sm_m[0];",
            f"        const float inv_std = rsqrtf((sm_c[0] > 0.0f ? (sm_m2[0] / sm_c[0]) : 0.0f) + {_fmt_f32(eps)});",
            "        for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
            f"            const float v = ({_load_expr('X[row_off + k]', in_bf16)} - row_mean) * inv_std;",
            f"            out_norm[row_off + k] = {_store_expr('v', o_bf16)};",
            "        }",
            "    }",
        ]
        if emit_norm
        else []
    )
    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        f"    __shared__ float sm_c[{n_warps}], sm_m[{n_warps}], sm_m2[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || row >= M) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t lane = tid & 31;",
        "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K;",
        "    float c = 0.0f, m = 0.0f, m2 = 0.0f;",
        "    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
        f"        const float x = {_load_expr('X[row_off + k]', in_bf16)};",
        "        c += 1.0f;",
        "        const float delta = x - m;",
        "        m += delta / c;",
        "        m2 += delta * (x - m);",
        "    }",
        *[
            line
            for mask in _SM120_FULL_WARP_XOR_MASKS_DESC
            for line in (
                "    {",
                f"        const float oc = __shfl_xor_sync(0xFFFFFFFFU, c, {int(mask)});",
                f"        const float om = __shfl_xor_sync(0xFFFFFFFFU, m, {int(mask)});",
                f"        const float om2 = __shfl_xor_sync(0xFFFFFFFFU, m2, {int(mask)});",
                "        chan_welford_combine(c, m, m2, oc, om, om2);",
                "    }",
            )
        ],
        "    if (lane == 0) { sm_c[warp] = c; sm_m[warp] = m; sm_m2[warp] = m2; }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        "        float tc = sm_c[0], tm = sm_m[0], tm2 = sm_m2[0];",
        "        #pragma unroll",
        f"        for (int w = 1; w < {n_warps}; ++w) chan_welford_combine(tc, tm, tm2, sm_c[w], sm_m[w], sm_m2[w]);",
        "        sm_c[0] = tc; sm_m[0] = tm; sm_m2[0] = tm2;",
        "        const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
        "        if (out_mean != nullptr) out_mean[out_idx] = tm;",
        "        if (out_var != nullptr) out_var[out_idx] = (tc > 0.0f) ? (tm2 / tc) : 0.0f;",
        "    }",
        *norm_block,
        *tx_tail,
        "}",
    ]
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind="welford",
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=n_warps * 12,
        features=["c1_welford_chan", *(["welford_norm"] if emit_norm else []), *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="welford",
        output_param_names=("out_mean", "out_var", *(["out_norm"] if emit_norm else [])),
        weight_param_names=(),
    )


def _emit_c1_online_lse_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_c1_online_lse_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    contract_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
    mod_stmts, mod_feats = _extract_lse_score_mods(prog)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "lse", ep_ops, col_expr="row", out_idx_expr="out_idx", res_is_bf16=False, indent="        "
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    feats = ["c1_online_lse", *mod_feats]

    if contract_node is not None:
        h_bf16 = _atom_is_bf16(contract_node.lhs.primary_atom)
        w_bf16 = _atom_is_bf16(contract_node.rhs.primary_atom)
        need_bf16 = h_bf16 or w_bf16
        h_ty, w_ty = _c_elem_type(h_bf16), _c_elem_type(w_bf16)
        params: list[tuple[str, str, str]] = [
            (f"const {h_ty}* __restrict__ H", "H", "ptr"),
            (f"const {w_ty}* __restrict__ W", "W", "ptr"),
            ("float* __restrict__ out_lse", "out_lse", "ptr"),
            ("int32_t M", "M", "i32"),
            ("int32_t V", "V", "i32"),
            ("int32_t D", "D", "i32"),
            *ep_params,
            *tx_params,
        ]
        feats.append("fused_contract_lse")
        loop_setup = [
            "    if (row >= M) return;",
            f"    const {h_ty}* h_row = H + static_cast<int64_t>(row) * D;",
            "    float m_loc = -__uint_as_float(0x7F800000U);",
            "    float s_loc = 0.0f;",
            "    for (int32_t v = tid; v < V; v += static_cast<int32_t>(blockDim.x)) {",
            f"        const {w_ty}* w_row = W + static_cast<int64_t>(v) * D;",
            "        float val = 0.0f;",
            "        for (int32_t d = 0; d < D; ++d) {",
            f"            val = {_fma_expr(_load_expr('h_row[d]', h_bf16), _load_expr('w_row[d]', w_bf16), 'val', contract_node.fp_contract)};",
            "        }",
            *mod_stmts,
            "        online_lse_pair(m_loc, s_loc, val, 1.0f);",
            "    }",
        ]
        out_idx_expr = "static_cast<int64_t>(row)"
    else:
        in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
        need_bf16 = in_bf16
        in_ty = _c_elem_type(in_bf16)
        params = [
            (f"const {in_ty}* __restrict__ X", "X", "ptr"),
            ("float* __restrict__ out_lse", "out_lse", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t K", "K", "i32"),
            *ep_params,
            *tx_params,
        ]
        loop_setup = [
            "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
            "    if (b >= batch || row >= M) return;",
            "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K;",
            "    float m_loc = -__uint_as_float(0x7F800000U);",
            "    float s_loc = 0.0f;",
            "    for (int32_t k = tid; k < K; k += static_cast<int32_t>(blockDim.x)) {",
            f"        float val = {_load_expr('X[row_off + k]', in_bf16)};",
            *mod_stmts,
            "        online_lse_pair(m_loc, s_loc, val, 1.0f);",
            "    }",
        ]
        out_idx_expr = "static_cast<int64_t>(b) * M + row"

    helpers = [_NVRTC_TYPE_PRELUDE, _ONLINE_LSE_PAIR_HELPER]
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        f"    __shared__ float sm_m[{n_warps}], sm_s[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t lane = tid & 31;",
        *loop_setup,
        *_warp_online_lse_reduce_lines(),
        "    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        "        float tm = sm_m[0], ts = sm_s[0];",
        "        #pragma unroll",
        f"        for (int w = 1; w < {n_warps}; ++w) online_lse_pair(tm, ts, sm_m[w], sm_s[w]);",
        "        float lse = (ts > 0.0f) ? (tm + logf(ts)) : -__uint_as_float(0x7F800000U);",
        f"        const int64_t out_idx = {out_idx_expr};",
        *ep_stmts,
        "        out_lse[out_idx] = lse;",
        "    }",
        *tx_tail,
        "}",
    ]
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind="online_lse",
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=n_warps * 8,
        features=[*feats, *ep_feats, *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="online_lse",
        output_param_names=("out_lse",),
        weight_param_names=("W",) if contract_node is not None else (),
    )


def _emit_simt_online_softmax_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    paged: bool,
    kv_micro: CodecMicroProgram | None = None,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Unified SIMT warp-level online-softmax attention emitter (dense/paged x raw/CodecMicroIR)."""
    if prog.dual_view_kv is not None:
        raise ValueError(
            f"SM120 SIMT online-softmax emitter does not support dual_view_kv on {prog.name!r}; "
            "route dual-view attention via SM120_TC_FA (lower_tc_dual_view_fa_to_sm120_cuda)"
        )
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_simt_online_softmax_kernel")
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    dk = int(meta.get("D_k", prog.inputs[0].shape[-1] if prog.inputs else 64))
    dv = int(meta.get("D_v", prog.n))

    page_size = 1
    num_q_heads = 1
    num_kv_heads = 1
    gqa_ratio = 1
    if paged:
        ind = prog.indirect_domain
        assert ind is not None and ind.mode == "paged_kv"
        page_size = max(1, int(ind.page_size))
        num_q_heads = max(1, int(meta.get("num_q_heads", 1)))
        num_kv_heads = max(1, int(meta.get("num_kv_heads", num_q_heads)))
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        gqa_ratio = num_q_heads // num_kv_heads

    if kv_micro is not None and (dk <= 0 or (dk % 64) != 0 or dv <= 0 or (dv % 64) != 0):
        kind_lbl = "paged_kv" if paged else "online_softmax"
        raise ValueError(
            f"Codec-fused {kind_lbl} requires D_k and D_v multiples of 64, got D_k={dk}, D_v={dv}"
        )

    q_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if len(prog.inputs) > 0 else TensorAtom.FP32)
    k_bf16 = _atom_is_bf16(prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.FP32)
    v_bf16 = _atom_is_bf16(prog.inputs[2].primary_atom if len(prog.inputs) > 2 else TensorAtom.FP32)
    o_bf16 = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32)
    need_bf16 = q_bf16 or o_bf16 or ((k_bf16 or v_bf16) and kv_micro is None)

    score_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    sm_params = dict(score_node.params) if score_node is not None else {}
    scale = float(sm_params.get("scale", 1.0 / math.sqrt(max(1, dk))))
    softcap = float(sm_params.get("softcap", meta.get("softcap", 0.0)))
    has_causal, causal_diag, window_size = (
        _extract_guard_bounds(score_node.guard)
        if score_node is not None
        else (bool(meta.get("causal", paged)), 1, int(meta.get("window_size", 0)))
    )
    if "causal" in sm_params:
        has_causal = bool(sm_params["causal"])
    if "causal_diag" in sm_params:
        causal_diag = int(sm_params["causal_diag"])
    if "window_size" in sm_params:
        window_size = int(sm_params["window_size"])
    save_lse = bool(ep_pd.get("save_lse", meta.get("save_lse", False)))
    fp_contract = score_node.fp_contract if score_node is not None else FpContract.FMA_FUSED

    scalar_eps = ep_ops
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    q_ty, k_ty, v_ty, o_ty = (
        _c_elem_type(q_bf16),
        _c_elem_type(k_bf16),
        _c_elem_type(v_bf16),
        _c_elem_type(o_bf16),
    )

    if paged:
        feats = [
            "indirect:paged_kv",
            f"page_size={page_size}",
            f"gqa={num_q_heads}:{num_kv_heads}",
            f"dk={dk}",
            f"dv={dv}",
        ]
    elif kv_micro is not None:
        feats = [
            "c1_online_softmax_codec",
            f"kv_codec_bpe:{kv_micro.effective_bpe:.3f}",
            f"dk={dk}",
            f"dv={dv}",
        ]
    else:
        feats = ["c1_online_softmax", f"dk={dk}", f"dv={dv}"]

    kv_len_var = "kv_len" if paged else "KV_len"
    b_var = "b_flat" if paged else "b"
    bound_stmts = ["    int32_t k_start = 0;", f"    int32_t k_end = {kv_len_var};"]
    if has_causal:
        if paged:
            bound_stmts.extend(
                [
                    "    const int32_t dyn_diag = (kv_len >= Q_len) ? (kv_len - Q_len + 1) : 1;",
                    "    const int32_t c_end = q_idx + dyn_diag;",
                    "    if (c_end < k_end) k_end = c_end;",
                ]
            )
            feats.append("causal")
        else:
            bound_stmts.extend(
                [
                    f"    const int32_t c_end = q_idx + {causal_diag};",
                    "    if (c_end < k_end) k_end = c_end;",
                ]
            )
            feats.append(f"causal(diag={causal_diag})")
    if window_size > 0:
        if paged:
            bound_stmts.extend(
                [
                    f"    const int32_t w_lo = q_idx - {window_size - 1};",
                    "    if (w_lo > k_start) k_start = w_lo;",
                ]
            )
            if not has_causal:
                bound_stmts.extend(
                    [
                        f"    const int32_t w_hi = q_idx + {window_size};",
                        "    if (w_hi < k_end) k_end = w_hi;",
                    ]
                )
        else:
            bound_stmts.extend(
                [
                    f"    const int32_t w_lo = q_idx - {window_size};",
                    f"    const int32_t w_hi = q_idx + {window_size} + 1;",
                    "    if (w_lo > k_start) k_start = w_lo;",
                    "    if (w_hi < k_end) k_end = w_hi;",
                ]
            )
        feats.append(f"window({window_size})")

    score_mod_lines: list[str] = []
    if scale != 1.0:
        score_mod_lines.append(f"        s *= {_fmt_f32(scale)};")
        feats.append(f"scale({scale:g})")
    if softcap > 0.0:
        score_mod_lines.append(
            f"        s = {_fmt_f32(softcap)} * tanhf(s * {_fmt_f32(1.0 / softcap)});"
        )
        feats.append(f"softcap({softcap:g})")

    lse_store_lines: list[str] = []
    if save_lse:
        feats.append("save_lse")
        lse_store_lines = [
            "    if (lane == 0U && LSE != nullptr) {",
            f"        LSE[static_cast<int64_t>({b_var}) * Q_len + q_idx] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -__uint_as_float(0x7F800000U);",
            "    }",
        ]

    helpers = [_NVRTC_TYPE_PRELUDE]
    if kv_micro is not None:
        helpers.extend([_NVRTC_FP16_HELPERS, _FP8_FP4_HELPERS, _FWHT64_HELPER])
    helpers.append(_WARP_SUM_HELPER)
    if need_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    if kv_micro is not None:
        k_params, k_call_args = _cuda_codec_params_and_call_args(
            kv_micro, "K_", "k_blk_idx", "static_cast<int64_t>(kb)"
        )
        v_params, v_call_args = _cuda_codec_params_and_call_args(
            kv_micro, "V_", "v_blk_idx", "static_cast<int64_t>(vb)"
        )
        kv_params: list[tuple[str, str, str]] = [*k_params, *v_params]
        codec_fn_name = f"{kernel_name}_decode_kv"
        helpers.append(emit_codec_cuda(kv_micro, codec_fn_name))
        if paged:
            feats.extend(["paged_kv_codec_micro_ir", f"kv_codec_bpe:{kv_micro.effective_bpe:.3f}"])
        ep_stmts_a, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
            "out_a", scalar_eps, col_expr="d0", out_idx_expr="out_idx0", res_is_bf16=o_bf16, indent="        "
        )
        ep_stmts_b, _, _ = _emit_scalar_epilogue_stmts(
            "out_b", scalar_eps, col_expr="d1", out_idx_expr="out_idx1", res_is_bf16=o_bf16, indent="        "
        )
    else:
        kv_params = (
            [
                (f"const {k_ty}* __restrict__ K_cache", "K_cache", "ptr"),
                (f"const {v_ty}* __restrict__ V_cache", "V_cache", "ptr"),
            ]
            if paged
            else [
                (f"const {k_ty}* __restrict__ K", "K", "ptr"),
                (f"const {v_ty}* __restrict__ V", "V", "ptr"),
            ]
        )
        codec_fn_name = ""
        k_call_args, v_call_args = [], []
        ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
            "out_val", scalar_eps, col_expr="d", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="            "
        )

    params: list[tuple[str, str, str]] = [
        (f"const {q_ty}* __restrict__ Q", "Q", "ptr"),
        *kv_params,
        *(
            [
                ("const int32_t* __restrict__ block_tables", "block_tables", "ptr"),
                ("const int32_t* __restrict__ seq_lens", "seq_lens", "ptr"),
            ]
            if paged
            else []
        ),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        *([("float* __restrict__ LSE", "LSE", "ptr")] if save_lse else []),
        *(
            [
                ("int32_t batch_seqs", "batch_seqs", "i32"),
                ("int32_t Q_len", "Q_len", "i32"),
                ("int32_t max_pages", "max_pages", "i32"),
            ]
            if paged
            else [
                ("int32_t batch", "batch", "i32"),
                ("int32_t Q_len", "Q_len", "i32"),
                ("int32_t KV_len", "KV_len", "i32"),
            ]
        ),
        *ep_params,
        *tx_params,
    ]
    sig_params = ",\n    ".join(p[0] for p in params)

    head_consts = (
        [
            f"    constexpr int32_t PAGE_SIZE = {page_size};",
            f"    constexpr int32_t NUM_Q_HEADS = {num_q_heads};",
            f"    constexpr int32_t NUM_KV_HEADS = {num_kv_heads};",
            f"    constexpr int32_t GQA_RATIO = {gqa_ratio};",
        ]
        if paged
        else []
    )
    coord_setup = (
        [
            "    const int32_t q_idx = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t b_flat = static_cast<int32_t>(blockIdx.y);",
            "    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
            "    const int32_t b_seq = b_flat / NUM_Q_HEADS;",
            "    const int32_t h_q = b_flat - b_seq * NUM_Q_HEADS;",
            "    const int32_t h_kv = h_q / GQA_RATIO;",
            "    if (b_seq >= batch_seqs || q_idx >= Q_len) return;",
            "    const int32_t kv_len = seq_lens[b_seq];",
            "    const int32_t* bt = block_tables + static_cast<int64_t>(b_seq) * max_pages;",
            f"    const {q_ty}* q_ptr = Q + (static_cast<int64_t>(b_flat) * Q_len + q_idx) * DK;",
        ]
        if paged
        else [
            "    const int32_t q_idx = static_cast<int32_t>(blockIdx.x);",
            "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
            "    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
            "    if (b >= batch || q_idx >= Q_len) return;",
            f"    const {q_ty}* q_ptr = Q + (static_cast<int64_t>(b) * Q_len + q_idx) * DK;",
            *(
                []
                if kv_micro is not None
                else [
                    f"    const {k_ty}* k_base = K + static_cast<int64_t>(b) * KV_len * DK;",
                    f"    const {v_ty}* v_base = V + static_cast<int64_t>(b) * KV_len * DV;",
                ]
            ),
        ]
    )
    phys_row_lines = (
        [
            "        const int32_t page_idx = k_idx / PAGE_SIZE;",
            "        const int32_t page_off = k_idx - page_idx * PAGE_SIZE;",
            "        const int32_t phys_blk = bt[page_idx];",
            "        const int64_t phys_row = (static_cast<int64_t>(phys_blk) * NUM_KV_HEADS + h_kv) * PAGE_SIZE + page_off;",
        ]
        if paged
        else []
    )

    if kv_micro is not None:
        dk_blks, dv_blks = dk // 64, dv // 64
        k_call_str = ", ".join([*k_call_args, "lane", "ka", "kb_val"])
        v_call_str = ", ".join([*v_call_args, "lane", "va", "vb_val"])
        k_row_blk_expr = "phys_row * DK_BLKS" if paged else "(static_cast<int64_t>(b) * KV_len + k_idx) * DK_BLKS"
        v_row_blk_expr = "phys_row * DV_BLKS" if paged else "(static_cast<int64_t>(b) * KV_len + k_idx) * DV_BLKS"
        dim_consts = [
            f"    constexpr int32_t DK_BLKS = {dk_blks};",
            f"    constexpr int32_t DV_BLKS = {dv_blks};",
        ]
        q_and_loop = [
            "    float q_a[DK_BLKS], q_b[DK_BLKS];",
            "    #pragma unroll",
            "    for (int32_t kb = 0; kb < DK_BLKS; ++kb) {",
            "        const int32_t d0 = (kb << 6) + static_cast<int32_t>(lane << 1);",
            f"        q_a[kb] = {_load_expr('q_ptr[d0]', q_bf16)};",
            f"        q_b[kb] = {_load_expr('q_ptr[d0 + 1]', q_bf16)};",
            "    }",
            "    float acc_o_a[DV_BLKS], acc_o_b[DV_BLKS];",
            "    #pragma unroll",
            "    for (int32_t vb = 0; vb < DV_BLKS; ++vb) { acc_o_a[vb] = 0.0f; acc_o_b[vb] = 0.0f; }",
            "    float m_i = -__uint_as_float(0x7F800000U), l_i = 0.0f;",
            *bound_stmts,
            "    for (int32_t k_idx = k_start; k_idx < k_end; ++k_idx) {",
            *phys_row_lines,
            f"        const int64_t k_row_blk = {k_row_blk_expr};",
            "        float dot = 0.0f;",
            "        #pragma unroll",
            "        for (int32_t kb = 0; kb < DK_BLKS; ++kb) {",
            "            const int64_t k_blk_idx = k_row_blk + kb;",
            "            float ka = 0.0f, kb_val = 0.0f;",
            f"            {codec_fn_name}({k_call_str});",
            f"            dot = {_fma_expr('q_a[kb]', 'ka', 'dot', fp_contract)};",
            f"            dot = {_fma_expr('q_b[kb]', 'kb_val', 'dot', fp_contract)};",
            "        }",
            "        float s = warp_reduce_sum(dot);",
            *score_mod_lines,
            "        const float m_new = fmaxf(m_i, s);",
            "        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;",
            "        const float p = expf(s - m_new);",
            "        l_i = l_i * alpha + p;",
            "        m_i = m_new;",
            f"        const int64_t v_row_blk = {v_row_blk_expr};",
            "        #pragma unroll",
            "        for (int32_t vb = 0; vb < DV_BLKS; ++vb) {",
            "            const int64_t v_blk_idx = v_row_blk + vb;",
            "            float va = 0.0f, vb_val = 0.0f;",
            f"            {codec_fn_name}({v_call_str});",
            "            acc_o_a[vb] = fmaf(p, va, acc_o_a[vb] * alpha);",
            "            acc_o_b[vb] = fmaf(p, vb_val, acc_o_b[vb] * alpha);",
            "        }",
            "    }",
            "    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;",
            f"    const int64_t o_row_off = (static_cast<int64_t>({b_var}) * Q_len + q_idx) * DV;",
            "    #pragma unroll",
            "    for (int32_t vb = 0; vb < DV_BLKS; ++vb) {",
            "        const int32_t d0 = (vb << 6) + static_cast<int32_t>(lane << 1);",
            "        const int32_t d1 = d0 + 1;",
            "        float out_a = acc_o_a[vb] * inv_l;",
            "        float out_b = acc_o_b[vb] * inv_l;",
            "        const int64_t out_idx0 = o_row_off + d0;",
            "        const int64_t out_idx1 = o_row_off + d1;",
            "        (void)out_idx0; (void)out_idx1;",
            *ep_stmts_a,
            *ep_stmts_b,
            f"        O[out_idx0] = {_store_expr('out_a', o_bf16)};",
            f"        O[out_idx1] = {_store_expr('out_b', o_bf16)};",
            "    }",
        ]
    else:
        dk_per_lane, dv_per_lane = max(1, (dk + 31) // 32), max(1, (dv + 31) // 32)
        k_ptr_expr = "K_cache + phys_row * DK" if paged else "k_base + static_cast<int64_t>(k_idx) * DK"
        v_ptr_expr = "V_cache + phys_row * DV" if paged else "v_base + static_cast<int64_t>(k_idx) * DV"
        dim_consts = [
            f"    constexpr int32_t DK_PER_LANE = {dk_per_lane};",
            f"    constexpr int32_t DV_PER_LANE = {dv_per_lane};",
        ]
        q_and_loop = [
            "    float q_reg[DK_PER_LANE];",
            "    #pragma unroll",
            "    for (int32_t i = 0; i < DK_PER_LANE; ++i) {",
            "        const int32_t d = static_cast<int32_t>(lane) + i * 32;",
            f"        q_reg[i] = (d < DK) ? {_load_expr('q_ptr[d]', q_bf16)} : 0.0f;",
            "    }",
            "    float acc_o[DV_PER_LANE];",
            "    #pragma unroll",
            "    for (int32_t i = 0; i < DV_PER_LANE; ++i) acc_o[i] = 0.0f;",
            "    float m_i = -__uint_as_float(0x7F800000U), l_i = 0.0f;",
            *bound_stmts,
            "    for (int32_t k_idx = k_start; k_idx < k_end; ++k_idx) {",
            *phys_row_lines,
            f"        const {k_ty}* k_ptr = {k_ptr_expr};",
            "        float dot = 0.0f;",
            "        #pragma unroll",
            "        for (int32_t i = 0; i < DK_PER_LANE; ++i) {",
            "            const int32_t d = static_cast<int32_t>(lane) + i * 32;",
            "            if (d < DK) {",
            f"                dot = {_fma_expr('q_reg[i]', _load_expr('k_ptr[d]', k_bf16), 'dot', fp_contract)};",
            "            }",
            "        }",
            "        float s = warp_reduce_sum(dot);",
            *score_mod_lines,
            "        const float m_new = fmaxf(m_i, s);",
            "        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;",
            "        const float p = expf(s - m_new);",
            "        l_i = l_i * alpha + p;",
            "        m_i = m_new;",
            f"        const {v_ty}* v_ptr = {v_ptr_expr};",
            "        #pragma unroll",
            "        for (int32_t i = 0; i < DV_PER_LANE; ++i) {",
            "            const int32_t d = static_cast<int32_t>(lane) + i * 32;",
            "            if (d < DV) {",
            f"                acc_o[i] = fmaf(p, {_load_expr('v_ptr[d]', v_bf16)}, acc_o[i] * alpha);",
            "            }",
            "        }",
            "    }",
            "    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;",
            f"    const int64_t o_row_off = (static_cast<int64_t>({b_var}) * Q_len + q_idx) * DV;",
            "    #pragma unroll",
            "    for (int32_t i = 0; i < DV_PER_LANE; ++i) {",
            "        const int32_t d = static_cast<int32_t>(lane) + i * 32;",
            "        if (d < DV) {",
            "            float out_val = acc_o[i] * inv_l;",
            "            const int64_t out_idx = o_row_off + d;",
            "            (void)out_idx;",
            *ep_stmts,
            f"            O[out_idx] = {_store_expr('out_val', o_bf16)};",
            "        }",
            "    }",
        ]

    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        f"    constexpr int32_t DK = {dk};",
        f"    constexpr int32_t DV = {dv};",
        *dim_consts,
        *head_consts,
        *coord_setup,
        *q_and_loop,
        *lse_store_lines,
        *tx_tail,
        "}",
    ]
    sm_tcfg: tuple[tuple[str, Any], ...] = (
        (("bm", int(plan.bm)), ("bn", int(plan.bn)), ("bk", int(plan.bk)))
        if plan is not None
        else ()
    )
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind="online_softmax",
        epilogue_ops=ep_ops,
        params=params,
        default_block=(32, 1, 1),
        smem_bytes=0,
        features=[*feats, *ep_feats, *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=sm_tcfg,
        stage_role="simt_paged_softmax" if paged else "simt_softmax",
        output_param_names=("O", *(["LSE"] if save_lse else [])),
        weight_param_names=(),
    )


def _emit_c1_online_softmax_codec_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    kv_micro: CodecMicroProgram,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    return _emit_simt_online_softmax_kernel(
        prog, ep_ops, kernel_name, transfer_mode, paged=False, kv_micro=kv_micro, plan=plan
    )


def _emit_c1_online_softmax_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    kv_micro: CodecMicroProgram | None = None,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    return _emit_simt_online_softmax_kernel(
        prog, ep_ops, kernel_name, transfer_mode, paged=False, kv_micro=kv_micro, plan=plan
    )


def _extract_affine_scan_attrs(
    prog: TileMonoidProgram,
) -> tuple[str, bool, FpContract, bool, bool]:
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    step_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    st_pd = dict(step_node.params) if step_node is not None else {}
    direction = str(
        st_pd.get("direction", ep_pd.get("direction", meta.get("scan_direction", "forward")))
    ).lower()
    if direction not in ("forward", "reverse"):
        raise ValueError(f"Unsupported affine scan direction: {direction!r}")
    is_scalar_gain = bool(prog.fold.monoid.is_block_scalar_gain)
    fp_contract = step_node.fp_contract if step_node is not None else FpContract.FMA_FUSED
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.FP32
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else b_atom
    return direction, is_scalar_gain, fp_contract, _atom_is_bf16(b_atom), _atom_is_bf16(o_atom)


def _affine_a_load_expr(direction: str, is_scalar_gain: bool) -> str:
    t_expr = "t" if direction == "forward" else "(t + 1)"
    if is_scalar_gain:
        return f"A_decay[static_cast<int64_t>(b) * L + {t_expr}]"
    return f"A_decay[(static_cast<int64_t>(b) * L + {t_expr}) * D + d]"


def _emit_recurrent_carry(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kname: str,
    tx_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit canonical SM120 block-64 Sigma-Delta recurrent carry kernel (32 lanes x 2 elems)."""
    _require_supported_epilogues(ep_ops, frozenset(), emitter="_emit_recurrent_carry")
    if tx_mode not in ("none", "p2p_push_signal", "st_release_sys"):
        raise ValueError(f"Unsupported transfer mode {tx_mode!r} in _emit_recurrent_carry")
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    block_size = int(meta.get("block_size", ep_pd.get("block_size", 64)))
    if block_size != 64:
        raise ValueError(
            f"_emit_recurrent_carry only supports block_size=64 (32 lanes x 2 elems), got {block_size}"
        )
    base_dtype = str(meta.get("base_dtype", ep_pd.get("base_dtype", "bf16"))).strip().lower()
    if base_dtype not in ("bf16", "bfloat16"):
        raise ValueError(f"_emit_recurrent_carry only supports BF16 base state, got base_dtype={base_dtype!r}")
    carry_dtype = str(meta.get("carry_dtype", ep_pd.get("carry_dtype", "i8"))).strip().lower()
    if carry_dtype not in ("i8", "int8", "int8_sym"):
        raise ValueError(f"_emit_recurrent_carry only supports INT8 carry state, got carry_dtype={carry_dtype!r}")
    scale_dtype = str(meta.get("scale_dtype", ep_pd.get("scale_dtype", "fp16"))).strip().lower()
    if scale_dtype not in ("fp16", "f16", "half"):
        raise ValueError(f"_emit_recurrent_carry only supports FP16 block scales, got scale_dtype={scale_dtype!r}")
    if prog.inputs:
        if prog.inputs[0].primary_atom != TensorAtom.BF16:
            raise ValueError(
                f"_emit_recurrent_carry requires BF16 h_base input, got {prog.inputs[0].primary_atom!r}"
            )
        if len(prog.inputs) >= 2 and prog.inputs[1].primary_atom != TensorAtom.INT8_SYM:
            raise ValueError(
                f"_emit_recurrent_carry requires INT8_SYM h_carry input, got {prog.inputs[1].primary_atom!r}"
            )
        if len(prog.inputs) >= 4 and prog.inputs[3].primary_atom != TensorAtom.BF16:
            raise ValueError(
                f"_emit_recurrent_carry requires BF16 u_in input, got {prog.inputs[3].primary_atom!r}"
            )
        if len(prog.inputs) >= 5 and prog.inputs[4].primary_atom != TensorAtom.BF16:
            raise ValueError(
                f"_emit_recurrent_carry requires BF16 decay input, got {prog.inputs[4].primary_atom!r}"
            )
    if prog.epilogue.out_type is not None and prog.epilogue.out_type.primary_atom != TensorAtom.BF16:
        raise ValueError(
            f"_emit_recurrent_carry requires BF16 output, got {prog.epilogue.out_type.primary_atom!r}"
        )
    decay_aware = bool(meta.get("decay_aware", ep_pd.get("decay_aware", True)))
    one_minus_decay = bool(meta.get("one_minus_decay", ep_pd.get("one_minus_decay", False)))
    _ = plan
    tx_p, tx_s, tx_f = _transfer_tail_params_and_stmt(tx_mode)
    f16_cvt = (
        "__device__ __forceinline__ __half f32_to_f16_rn(float x) {\n"
        "    uint16_t h;\n"
        '    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));\n'
        "    return __ushort_as_half(h);\n"
        "}\n"
    )
    helpers = [_NVRTC_TYPE_PRELUDE, _NVRTC_FP16_HELPERS, _BF16_HELPERS, _WARP_MAX_HELPER, f16_cvt] + (
        [_TRANSFER_SYS_HELPERS] if tx_mode in ("p2p_push_signal", "st_release_sys") else []
    )
    params = [
        ("const uint16_t* __restrict__ h_base", "h_base", "ptr"),
        ("const int8_t* __restrict__ h_carry_q", "h_carry_q", "ptr"),
        ("const __half* __restrict__ h_carry_sc", "h_carry_sc", "ptr"),
        ("const uint16_t* __restrict__ u_in", "u_in", "ptr"),
        ("const uint16_t* __restrict__ decay", "decay", "ptr"),
        ("uint16_t* __restrict__ out_base", "out_base", "ptr"),
        ("int8_t* __restrict__ out_carry_q", "out_carry_q", "ptr"),
        ("__half* __restrict__ out_carry_sc", "out_carry_sc", "ptr"),
        ("int32_t M", "M", "i32"),
        ("int32_t D", "D", "i32"),
        ("uint32_t flags", "flags", "u32"),
        *tx_p,
    ]
    sig_p = ",\n    ".join(p[0] for p in params)
    body = [
        f'extern "C" __global__ void {kname}(',
        f"    {sig_p}) {{",
        "    const int32_t blk = blockIdx.x, row = blockIdx.y, lane = threadIdx.x & 31;",
        "    const int32_t n_blk = (D + 63) >> 6;",
        "    if (row < M && blk < n_blk) {",
        "        const int64_t bidx = (int64_t)row * n_blk + blk;",
        "        const bool has_carry = ((flags & 2U) == 0U) && (h_carry_q != nullptr) && (h_carry_sc != nullptr);",
        "        const float prev_sc = has_carry ? __half2float(h_carry_sc[bidx]) : 0.0f;",
        "        const bool use_decay = ((flags & 1U) != 0U) && (decay != nullptr);",
        "        const bool omd = (flags & 4U) != 0U;",
        "        const int32_t c0 = (blk << 6) + (lane << 1), c1 = c0 + 1;",
        "        float rem0 = 0.0f, rem1 = 0.0f;",
        "        if (c0 < D) {",
        "            const int64_t i0 = (int64_t)row * D + c0;",
        "            const float hb = bf16_to_f32(h_base[i0]);",
        "            const float hc = has_carry ? (static_cast<float>(h_carry_q[i0]) * prev_sc) : 0.0f;",
        "            const float u = bf16_to_f32(u_in[i0]);",
        "            float a = 1.0f;",
        "            if (use_decay) { const float dv = bf16_to_f32(decay[i0]); a = omd ? (1.0f - dv) : dv; }",
        "            const float s = fmaf(a, hb + hc, u);",
        "            const uint16_t ob = f32_to_bf16_rn(s);",
        "            out_base[i0] = ob;",
        "            rem0 = s - bf16_to_f32(ob);",
        "        }",
        "        if (c1 < D) {",
        "            const int64_t i1 = (int64_t)row * D + c1;",
        "            const float hb = bf16_to_f32(h_base[i1]);",
        "            const float hc = has_carry ? (static_cast<float>(h_carry_q[i1]) * prev_sc) : 0.0f;",
        "            const float u = bf16_to_f32(u_in[i1]);",
        "            float a = 1.0f;",
        "            if (use_decay) { const float dv = bf16_to_f32(decay[i1]); a = omd ? (1.0f - dv) : dv; }",
        "            const float s = fmaf(a, hb + hc, u);",
        "            const uint16_t ob = f32_to_bf16_rn(s);",
        "            out_base[i1] = ob;",
        "            rem1 = s - bf16_to_f32(ob);",
        "        }",
        "        const float amax = warp_reduce_max(fmaxf(fabsf(rem0), fabsf(rem1)));",
        "        const float sc = fmaxf(amax / 127.0f, 1e-12f);",
        "        const float inv_sc = 1.0f / sc;",
        "        if (c0 < D) {",
        "            int q0 = __float2int_rn(rem0 * inv_sc);",
        "            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);",
        "            out_carry_q[(int64_t)row * D + c0] = static_cast<int8_t>(q0);",
        "        }",
        "        if (c1 < D) {",
        "            int q1 = __float2int_rn(rem1 * inv_sc);",
        "            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);",
        "            out_carry_q[(int64_t)row * D + c1] = static_cast<int8_t>(q1);",
        "        }",
        "        if (lane == 0) out_carry_sc[bidx] = f32_to_f16_rn(sc);",
        "    }",
        *tx_s,
        "}",
    ]
    return _build_jit_source(
        kernel_name=kname, program_kind="recurrent_carry", monoid_kind="recurrent_carry", epilogue_ops=ep_ops,
        helpers=helpers, params=params, body_lines=body, default_block=(32, 1, 1), smem_bytes=0,
        features=["recurrent_carry:blk64_bf16_i8", f"decay_aware={int(decay_aware)}", f"one_minus_decay={int(one_minus_decay)}", *tx_f], transfer_mode=tx_mode,
        tile_config=(("block_size", block_size), ("decay_aware", decay_aware), ("one_minus_decay", one_minus_decay)),
        stage_role="recurrent_carry",
        output_param_names=("out_base", "out_carry_q", "out_carry_sc"),
        weight_param_names=(),
    )




def _emit_c2_affine_scan_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_c2_affine_scan_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    direction, is_scalar_gain, fp_contract, b_bf16, o_bf16 = _extract_affine_scan_attrs(prog)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "out_val", ep_ops, col_expr="d", out_idx_expr="idx", res_is_bf16=o_bf16, indent="        "
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    b_ty, o_ty = _c_elem_type(b_bf16), _c_elem_type(o_bf16)
    params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ A_decay", "A_decay", "ptr"),
        (f"const {b_ty}* __restrict__ B_input", "B_input", "ptr"),
        (f"{o_ty}* __restrict__ Y_out", "Y_out", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t L", "L", "i32"),
        ("int32_t D", "D", "i32"),
        *ep_params,
        *tx_params,
    ]
    helpers = [_NVRTC_TYPE_PRELUDE]
    if b_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    is_fwd = direction == "forward"
    t_loop = "for (int32_t t = 0; t < L; ++t)" if is_fwd else "for (int32_t t = L - 1; t >= 0; --t)"
    first_cond = "(t == 0)" if is_fwd else "(t == L - 1)"
    a_expr = _affine_a_load_expr(direction, is_scalar_gain)
    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    const int32_t d = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
        "    if (b >= batch || d >= D || L <= 0) return;",
        "    float st = 0.0f;",
        f"    {t_loop} {{",
        "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
        f"        const float bv = {_load_expr('B_input[idx]', b_bf16)};",
        f"        const float av = {first_cond} ? 0.0f : {a_expr};",
        f"        st = {_fma_expr('av', 'st', 'bv', fp_contract)};",
        "        float out_val = st;",
        *ep_stmts,
        f"        Y_out[idx] = {_store_expr('out_val', o_bf16)};",
        "    }",
        *tx_tail,
        "}",
    ]
    gain_tag = "scalar" if is_scalar_gain else "diag"
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind="affine_scan",
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[f"c2_affine_scan:{direction}:{gain_tag}", *ep_feats, *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="c2_affine_scan",
        output_param_names=("Y_out",),
        weight_param_names=(),
    )


def _emit_c2_matrix_scan_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    _require_supported_epilogues(ep_ops, frozenset(), emitter="_emit_c2_matrix_scan_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    dk = int(meta.get("D_k", prog.m))
    dv = int(meta.get("D_v", prog.n))
    wy_rank = int(meta.get("wy_rank", ep_pd.get("wy_rank", 0)))
    direction = str(meta.get("scan_direction", ep_pd.get("direction", "forward"))).lower()
    is_rev = direction == "reverse" or bool(meta.get("transition_transpose", False))

    in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
    o_bf16 = _atom_is_bf16(prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else TensorAtom.FP32)
    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)

    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    helpers = [_NVRTC_TYPE_PRELUDE]
    if in_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    t_loop = "for (int32_t t = L - 1; t >= 0; --t)" if is_rev else "for (int32_t t = 0; t < L; ++t)"
    t_a = "(t + 1)" if is_rev else "t"
    is_first = "(t == L - 1)" if is_rev else "(t == 0)"

    if wy_rank > 0:
        params: list[tuple[str, str, str]] = [
            ("const float* __restrict__ alpha", "alpha", "ptr"),
            (f"const {in_ty}* __restrict__ WY_W", "WY_W", "ptr"),
            (f"const {in_ty}* __restrict__ WY_Y", "WY_Y", "ptr"),
            (f"const {in_ty}* __restrict__ B_in", "B_in", "ptr"),
            (f"{o_ty}* __restrict__ S_out", "S_out", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t L", "L", "i32"),
            *tx_params,
        ]
        sig_params = ",\n    ".join(p[0] for p in params)
        left_mat = "WY_Y" if is_rev else "WY_W"
        right_mat = "WY_W" if is_rev else "WY_Y"
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            f"    constexpr int32_t DK = {dk};",
            f"    constexpr int32_t DV = {dv};",
            f"    constexpr int32_t R = {wy_rank};",
            "    __shared__ float sm_s[DK * DV];",
            "    __shared__ float sm_proj[R * DV];",
            "    const int32_t b = static_cast<int32_t>(blockIdx.x);",
            "    if (b >= batch || L <= 0) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_s[i] = 0.0f;",
            "    __syncthreads();",
            f"    {t_loop} {{",
            f"        const float a_val = {is_first} ? 0.0f : alpha[static_cast<int64_t>(b) * L + {t_a}];",
            f"        const int64_t mat_off = (static_cast<int64_t>(b) * L + {t_a}) * DK * R;",
            "        const int64_t b_off = (static_cast<int64_t>(b) * L + t) * DK * DV;",
            f"        if (!{is_first}) {{",
            "            for (int32_t idx = tid; idx < R * DV; idx += static_cast<int32_t>(blockDim.x)) {",
            "                const int32_t r = idx / DV;",
            "                const int32_t v = idx - r * DV;",
            "                float acc = 0.0f;",
            "                for (int32_t k = 0; k < DK; ++k) {",
            f"                    acc = fmaf({_load_expr(f'{right_mat}[mat_off + k * R + r]', in_bf16)}, sm_s[k * DV + v], acc);",
            "                }",
            "                sm_proj[idx] = acc;",
            "            }",
            "        }",
            "        __syncthreads();",
            "        for (int32_t idx = tid; idx < DK * DV; idx += static_cast<int32_t>(blockDim.x)) {",
            "            const int32_t k = idx / DV;",
            "            const int32_t v = idx - k * DV;",
            f"            float val = {_load_expr('B_in[b_off + idx]', in_bf16)};",
            f"            if (!{is_first}) {{",
            "                float wy_corr = 0.0f;",
            "                for (int32_t r = 0; r < R; ++r) {",
            f"                    wy_corr = fmaf({_load_expr(f'{left_mat}[mat_off + k * R + r]', in_bf16)}, sm_proj[r * DV + v], wy_corr);",
            "                }",
            "                val = fmaf(a_val, sm_s[idx], val) - wy_corr;",
            "            }",
            "            sm_s[idx] = val;",
            f"            S_out[b_off + idx] = {_store_expr('val', o_bf16)};",
            "        }",
            "        __syncthreads();",
            "    }",
            *tx_tail,
            "}",
        ]
        smem_bytes = (dk * dv + wy_rank * dv) * 4
        mode_tag = f"wy_r{wy_rank}"
    else:
        params = [
            (f"const {in_ty}* __restrict__ A_trans", "A_trans", "ptr"),
            (f"const {in_ty}* __restrict__ B_in", "B_in", "ptr"),
            (f"{o_ty}* __restrict__ S_out", "S_out", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t L", "L", "i32"),
            *tx_params,
        ]
        sig_params = ",\n    ".join(p[0] for p in params)
        a_idx = "j * DK + k" if is_rev else "k * DK + j"
        body_lines = [
            f'extern "C" __global__ void {kernel_name}(',
            f"    {sig_params}) {{",
            f"    constexpr int32_t DK = {dk};",
            f"    constexpr int32_t DV = {dv};",
            "    __shared__ float sm_prev[DK * DV];",
            "    __shared__ float sm_next[DK * DV];",
            "    const int32_t b = static_cast<int32_t>(blockIdx.x);",
            "    if (b >= batch || L <= 0) return;",
            "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
            "    for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_prev[i] = 0.0f;",
            "    __syncthreads();",
            f"    {t_loop} {{",
            f"        const int64_t a_off = (static_cast<int64_t>(b) * L + {t_a}) * DK * DK;",
            "        const int64_t b_off = (static_cast<int64_t>(b) * L + t) * DK * DV;",
            "        for (int32_t idx = tid; idx < DK * DV; idx += static_cast<int32_t>(blockDim.x)) {",
            "            const int32_t k = idx / DV;",
            "            const int32_t v = idx - k * DV;",
            f"            float val = {_load_expr('B_in[b_off + idx]', in_bf16)};",
            f"            if (!{is_first}) {{",
            "                for (int32_t j = 0; j < DK; ++j) {",
            f"                    val = fmaf({_load_expr(f'A_trans[a_off + {a_idx}]', in_bf16)}, sm_prev[j * DV + v], val);",
            "                }",
            "            }",
            "            sm_next[idx] = val;",
            f"            S_out[b_off + idx] = {_store_expr('val', o_bf16)};",
            "        }",
            "        __syncthreads();",
            "        for (int32_t i = tid; i < DK * DV; i += static_cast<int32_t>(blockDim.x)) sm_prev[i] = sm_next[i];",
            "        __syncthreads();",
            "    }",
            *tx_tail,
            "}",
        ]
        smem_bytes = 2 * dk * dv * 4
        mode_tag = "full"

    dir_tag = "reverse" if is_rev else "forward"
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind="matrix_scan",
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=smem_bytes,
        features=[f"c2_matrix_scan:{dir_tag}:{mode_tag}", *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="c2_matrix_scan",
        output_param_names=("S_out",),
        weight_param_names=(),
    )


# ---------------------------------------------------------------------------
# First-Class IndirectTileDomain Lowering (grouped_moe, paged_kv, ragged_ep)
# ---------------------------------------------------------------------------


def _emit_indirect_grouped_moe_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    weight_micro: CodecMicroProgram | None = None,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Lower ``IndirectTileDomain(mode='grouped_moe')`` into ragged grouped MoE GEMM/GEMV."""
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_indirect_grouped_moe_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=8)
    ind = prog.indirect_domain
    assert ind is not None and ind.mode == "grouped_moe"
    is_bwd = str(ind.direction).lower() == "backward"

    c_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
    act_node = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    act_pd = dict(act_node.params) if act_node is not None else {}

    activation = str(
        ep_pd.get("activation", act_pd.get("activation", meta.get("activation", "none")))
    ).strip().lower()
    if is_bwd:
        is_gated = False
        activation = "none"
    else:
        is_gated = activation in ("swiglu", "geglu")

    x_bf16 = _atom_is_bf16(
        c_node.lhs.primary_atom
        if c_node is not None
        else (prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16)
    )
    w_bf16 = _atom_is_bf16(
        c_node.rhs.primary_atom
        if c_node is not None
        else (prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.BF16)
    )
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else (TensorAtom.FP32 if is_bwd else TensorAtom.BF16)
    )
    o_bf16 = _atom_is_bf16(o_atom)
    fp_contract = c_node.fp_contract if c_node is not None else FpContract.FMA_FUSED

    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "val", ep_ops, col_expr="col", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="        "
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    x_ty, w_ty, o_ty = _c_elem_type(x_bf16), _c_elem_type(w_bf16), _c_elem_type(o_bf16)

    helpers = [_NVRTC_TYPE_PRELUDE, _WARP_SUM_HELPER]
    if weight_micro is not None:
        helpers.append(_NVRTC_FP16_HELPERS)
    if x_bf16 or o_bf16 or (w_bf16 and weight_micro is None):
        helpers.append(_BF16_HELPERS)
    if is_bwd and o_bf16:
        helpers.append(_BF16_ATOMIC_ADD_HELPER)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    feats = [
        "indirect:grouped_moe",
        f"direction:{'backward' if is_bwd else 'forward'}",
        f"act:{activation}",
        f"fp:{fp_contract.value}",
    ]
    w_rows_expr = "(static_cast<int64_t>(N_out) * 2LL)" if is_gated else "static_cast<int64_t>(N_out)"

    if weight_micro is not None:
        codec_fn_name = f"{kernel_name}_decode_w"
        helpers.append(emit_codec_cuda(weight_micro, codec_fn_name))
        codec_params, gate_call_args = _cuda_codec_params_and_call_args(
            weight_micro, "W_", "blk_idx_gate", "static_cast<int64_t>(kb)"
        )
        _, up_call_args = _cuda_codec_params_and_call_args(
            weight_micro, "W_", "blk_idx_up", "static_cast<int64_t>(kb)"
        )
        w_params: list[tuple[str, str, str]] = codec_params
        feats.extend(["grouped_moe_codec_micro_ir", f"codec_bpe:{weight_micro.effective_bpe:.3f}"])
        gate_call_str = ", ".join([*gate_call_args, "lane", "wg_a", "wg_b"])
        up_call_str = ", ".join([*up_call_args, "lane", "wu_a", "wu_b"])
        dot_lines = [
            "    const int32_t n_blocks = K >> 6;",
            f"    const int64_t w_exp_rows = static_cast<int64_t>(e) * {w_rows_expr};",
            "    const int64_t w_gate_blk_base = (w_exp_rows + col) * n_blocks;",
            *(["    const int64_t w_up_blk_base = (w_exp_rows + col + N_out) * n_blocks;"] if is_gated else []),
            "    float acc_gate = 0.0f;",
            *(["    float acc_up = 0.0f;"] if is_gated else []),
            "    for (int32_t kb = 0; kb < n_blocks; ++kb) {",
            "        const int32_t k0 = (kb << 6) + static_cast<int32_t>(lane << 1);",
            f"        const float xa = {_load_expr('x_row[k0]', x_bf16)};",
            f"        const float xb = {_load_expr('x_row[k0 + 1]', x_bf16)};",
            "        const int64_t blk_idx_gate = w_gate_blk_base + kb;",
            "        float wg_a = 0.0f, wg_b = 0.0f;",
            f"        {codec_fn_name}({gate_call_str});",
            f"        acc_gate = {_fma_expr('xa', 'wg_a', 'acc_gate', fp_contract)};",
            f"        acc_gate = {_fma_expr('xb', 'wg_b', 'acc_gate', fp_contract)};",
            *(
                [
                    "        const int64_t blk_idx_up = w_up_blk_base + kb;",
                    "        float wu_a = 0.0f, wu_b = 0.0f;",
                    f"        {codec_fn_name}({up_call_str});",
                    f"        acc_up = {_fma_expr('xa', 'wu_a', 'acc_up', fp_contract)};",
                    f"        acc_up = {_fma_expr('xb', 'wu_b', 'acc_up', fp_contract)};",
                ]
                if is_gated
                else []
            ),
            "    }",
        ]
    else:
        w_params = [(f"const {w_ty}* __restrict__ W", "W", "ptr")]
        dot_lines = [
            f"    const int64_t w_exp_rows = static_cast<int64_t>(e) * {w_rows_expr};",
            f"    const {w_ty}* w_gate = W + (w_exp_rows + col) * K;",
            *([f"    const {w_ty}* w_up = W + (w_exp_rows + col + N_out) * K;"] if is_gated else []),
            "    float acc_gate = 0.0f;",
            *(["    float acc_up = 0.0f;"] if is_gated else []),
            "    for (int32_t k = static_cast<int32_t>(lane); k < K; k += 32) {",
            f"        const float xv = {_load_expr('x_row[k]', x_bf16)};",
            f"        acc_gate = {_fma_expr('xv', _load_expr('w_gate[k]', w_bf16), 'acc_gate', fp_contract)};",
            *(
                [f"        acc_up = {_fma_expr('xv', _load_expr('w_up[k]', w_bf16), 'acc_up', fp_contract)};"]
                if is_gated
                else []
            ),
            "    }",
        ]

    params: list[tuple[str, str, str]] = [
        (f"const {x_ty}* __restrict__ X", "X", "ptr"),
        *w_params,
        ("const int32_t* __restrict__ expert_offsets", "expert_offsets", "ptr"),
        ("const int32_t* __restrict__ token_indices", "token_indices", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t num_experts", "num_experts", "i32"),
        ("int32_t K", "K", "i32"),
        ("int32_t N_out", "N_out", "i32"),
        *ep_params,
        *tx_params,
    ]
    sig_params = ",\n    ".join(p[0] for p in params)

    act_map = {
        "swiglu": [
            "        const float gate_act = acc_gate / (1.0f + expf(-acc_gate));",
            "        float val = gate_act * acc_up;",
        ],
        "geglu": [
            "        const float gate_act = 0.5f * acc_gate * (1.0f + tanhf(0.7978845608f * (acc_gate + 0.044715f * acc_gate * acc_gate * acc_gate)));",
            "        float val = gate_act * acc_up;",
        ],
        "silu": ["        float val = acc_gate / (1.0f + expf(-acc_gate));"],
        "gelu": [
            "        float val = 0.5f * acc_gate * (1.0f + tanhf(0.7978845608f * (acc_gate + 0.044715f * acc_gate * acc_gate * acc_gate)));"
        ],
        "relu": ["        float val = fmaxf(acc_gate, 0.0f);"],
    }
    act_lines = act_map.get(activation, ["        float val = acc_gate;"])

    if is_bwd:
        x_row_expr = "X + static_cast<int64_t>(slot) * K"
        out_idx_expr = "static_cast<int64_t>(tok_id) * N_out + col"
        store_stmt = "        atomicAdd_bf16(&O[out_idx], val);" if o_bf16 else "        atomicAdd(&O[out_idx], val);"
    else:
        x_row_expr = "X + static_cast<int64_t>(tok_id) * K"
        out_idx_expr = "static_cast<int64_t>(slot) * N_out + col"
        store_stmt = f"        O[out_idx] = {_store_expr('val', o_bf16)};"

    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    const int32_t col = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t local_t = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);",
        "    const int32_t e = static_cast<int32_t>(blockIdx.z);",
        "    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);",
        "    if (e >= num_experts || col >= N_out) return;",
        "    const int32_t start = expert_offsets[e];",
        "    const int32_t end = expert_offsets[e + 1];",
        "    const int32_t slot = start + local_t;",
        "    if (slot >= end) return;",
        "    const int32_t tok_id = (token_indices != nullptr) ? token_indices[slot] : slot;",
        f"    const {x_ty}* x_row = {x_row_expr};",
        *dot_lines,
        "    acc_gate = warp_reduce_sum(acc_gate);",
        *(["    acc_up = warp_reduce_sum(acc_up);"] if is_gated else []),
        "    if (lane == 0U) {",
        f"        const int64_t out_idx = {out_idx_expr};",
        "        (void)out_idx;",
        *act_lines,
        *ep_stmts,
        store_stmt,
        "    }",
        *tx_tail,
        "}",
    ]
    w_pnames = tuple(p[1] for p in params if p[2] == "ptr" and (p[1].startswith("w_") or p[1] in ("W", "W_gate", "W_up")))
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=(32, n_warps, 1),
        smem_bytes=0,
        features=[*feats, *ep_feats, *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="grouped_moe",
        output_param_names=("O",),
        weight_param_names=w_pnames,
    )


def _emit_indirect_paged_kv_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    kv_micro: CodecMicroProgram | None = None,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Lower ``IndirectTileDomain(mode='paged_kv')`` into Paged FlashAttention (SIMT)."""
    return _emit_simt_online_softmax_kernel(
        prog, ep_ops, kernel_name, transfer_mode, paged=True, kv_micro=kv_micro, plan=plan
    )


def _emit_indirect_ragged_ep_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Lower ``IndirectTileDomain(mode='ragged_ep')`` into dispatch (gather) or combine (weighted scatter-add)."""
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_indirect_ragged_ep_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    ind = prog.indirect_domain
    assert ind is not None and ind.mode == "ragged_ep"
    direction = str(ind.direction).strip().lower()
    if direction not in ("dispatch", "combine"):
        raise ValueError(f"Unsupported ragged_ep direction: {direction!r}")
    is_dispatch = direction == "dispatch"

    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else in_atom
    in_bf16, o_bf16 = _atom_is_bf16(in_atom), _atom_is_bf16(o_atom)

    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "val", ep_ops, col_expr="h", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="    "
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)

    helpers = [_NVRTC_TYPE_PRELUDE]
    if in_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if (not is_dispatch) and o_bf16:
        helpers.append(_BF16_ATOMIC_ADD_HELPER)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    if is_dispatch:
        params: list[tuple[str, str, str]] = [
            (f"const {in_ty}* __restrict__ X_in", "X_in", "ptr"),
            ("const int32_t* __restrict__ gather_indices", "gather_indices", "ptr"),
            ("const int32_t* __restrict__ rank_offsets", "rank_offsets", "ptr"),
            (f"{o_ty}* __restrict__ X_out", "X_out", "ptr"),
            ("int32_t num_ranks", "num_ranks", "i32"),
            ("int32_t total_routed", "total_routed", "i32"),
            ("int32_t H", "H", "i32"),
            *ep_params,
            *tx_params,
        ]
        op_lines = [
            "    const int32_t tok_id = gather_indices[slot];",
            "    const int64_t in_idx = static_cast<int64_t>(tok_id) * H + h;",
            "    const int64_t out_idx = static_cast<int64_t>(slot) * H + h;",
            "    (void)out_idx;",
            f"    float val = {_load_expr('X_in[in_idx]', in_bf16)};",
            *ep_stmts,
            f"    X_out[out_idx] = {_store_expr('val', o_bf16)};",
        ]
        feats = ["indirect:ragged_ep", "ep:dispatch_gather"]
    else:
        params = [
            (f"const {in_ty}* __restrict__ X_in", "X_in", "ptr"),
            ("const int32_t* __restrict__ scatter_indices", "scatter_indices", "ptr"),
            ("const float* __restrict__ weights", "weights", "ptr"),
            ("const int32_t* __restrict__ rank_offsets", "rank_offsets", "ptr"),
            (f"{o_ty}* __restrict__ X_out", "X_out", "ptr"),
            ("int32_t num_ranks", "num_ranks", "i32"),
            ("int32_t total_routed", "total_routed", "i32"),
            ("int32_t H", "H", "i32"),
            *ep_params,
            *tx_params,
        ]
        scatter_stmt = "    atomicAdd_bf16(&X_out[out_idx], val);" if o_bf16 else "    atomicAdd(&X_out[out_idx], val);"
        op_lines = [
            "    const int32_t tok_id = scatter_indices[slot];",
            "    const float w = (weights != nullptr) ? weights[slot] : 1.0f;",
            "    const int64_t in_idx = static_cast<int64_t>(slot) * H + h;",
            "    const int64_t out_idx = static_cast<int64_t>(tok_id) * H + h;",
            f"    float val = {_load_expr('X_in[in_idx]', in_bf16)} * w;",
            *ep_stmts,
            scatter_stmt,
        ]
        feats = ["indirect:ragged_ep", "ep:combine_weighted_scatter_add"]

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    const int32_t h = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        "    const int32_t slot = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t eff_total = (rank_offsets != nullptr && num_ranks > 0) ? rank_offsets[num_ranks] : total_routed;",
        "    if (slot >= eff_total || h >= H) return;",
        *op_lines,
        *tx_tail,
        "}",
    ]
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[*feats, *ep_feats, *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="ragged_ep",
        output_param_names=("X_out",),
        weight_param_names=(),
    )


def _norm_repr_codomain(raw: str) -> str:
    k = str(raw).strip().lower()
    if k in ("f32", "fp32", "float32"):
        return "f32"
    if k in ("i8", "int8", "mpp_i8", "had_int8"):
        return "i8"
    if k in ("fp8", "fp8_e4m3", "mxfp8", "had_fp8"):
        return "fp8"
    if k in ("nvfp4", "fp4", "fp4_e2m1", "nvfp4_e2m1", "had_fp4", "had_nvfp4"):
        return "nvfp4"
    return "bf16"


def _emit_rms_norm_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit warp-reduced BF16/FP32 RMSNorm with optional fused FWHT64 + I8/FP8 epilogue."""
    n_warps = _plan_num_warps(plan, 8, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    meta = dict(prog.metadata)
    ep_pd = dict(prog.epilogue.params)
    step_nd = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    st_pd = dict(step_nd.params) if step_nd is not None else {}

    eps = float(meta.get("eps", ep_pd.get("eps", st_pd.get("eps", 1e-6))))
    gemma_offset = bool(
        meta.get("gemma_offset", ep_pd.get("gemma_offset", st_pd.get("gemma_offset", False)))
    )

    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    w_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else in_atom
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else in_atom
    in_bf16 = _atom_is_bf16(in_atom)
    w_bf16 = _atom_is_bf16(w_atom)

    has_fwht64 = any(op.kind in ("fwht64", "ifwht64") for op in ep_ops)
    quant_mode = "none"
    if any(op.kind == "quant_i8" for op in ep_ops) or out_atom is TensorAtom.INT8_SYM:
        quant_mode = "i8"
    elif any(op.kind == "quant_fp8" for op in ep_ops) or out_atom is TensorAtom.FP8_E4M3:
        quant_mode = "fp8"
    o_bf16 = (quant_mode == "none") and _atom_is_bf16(out_atom)

    scalar_eps = tuple(
        op for op in ep_ops if op.kind not in ("fwht64", "ifwht64", "quant_i8", "quant_fp8")
    )
    if (has_fwht64 or quant_mode != "none") and scalar_eps:
        raise ValueError(
            f"SM120 RMSNorm emitter does not support fusing scalar epilogues "
            f"{[op.kind for op in scalar_eps]!r} together with fwht64/quant ({quant_mode!r})"
        )
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "val", scalar_eps, col_expr="c", out_idx_expr="out_idx", res_is_bf16=o_bf16, indent="        "
    )
    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)

    x_ty = _c_elem_type(in_bf16)
    w_ty = _c_elem_type(w_bf16)
    o_ty = "int8_t" if quant_mode == "i8" else ("uint8_t" if quant_mode == "fp8" else _c_elem_type(o_bf16))

    params: list[tuple[str, str, str]] = [
        (f"const {x_ty}* __restrict__ X", "X", "ptr"),
        (f"const {w_ty}* __restrict__ W", "W", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t dim", "dim", "i32"),
        *ep_params,
        *tx_params,
    ]
    helpers = [_NVRTC_TYPE_PRELUDE, _WARP_SUM_HELPER]
    if in_bf16 or w_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if has_fwht64:
        helpers.append(_emit_fwht64_helper(_SM120_FULL_WARP_XOR_MASKS_ASC))
    if quant_mode in ("i8", "fp8"):
        helpers.append(_WARP_MAX_HELPER)
    if quant_mode == "fp8":
        helpers.append(_FP8_ENCODE_HELPER)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    def _w_expr(c_var: str) -> str:
        raw_w = _load_expr(f"W[{c_var}]", w_bf16)
        w_adj = f"({raw_w} + 1.0f)" if gemma_offset else raw_w
        return f"((W != nullptr) ? {w_adj} : 1.0f)"

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        f"    __shared__ float sm_ss[{n_warps}];",
        "    __shared__ float sm_rstd;",
        "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || dim <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t lane = tid & 31;",
        "    const int64_t row_off = static_cast<int64_t>(row) * dim;",
        "    float ss = 0.0f;",
        "    for (int32_t c = tid; c < dim; c += static_cast<int32_t>(blockDim.x)) {",
        f"        const float xv = {_load_expr('X[row_off + c]', in_bf16)};",
        "        ss = fmaf(xv, xv, ss);",
        "    }",
        "    ss = warp_reduce_sum(ss);",
        "    if (lane == 0) sm_ss[warp] = ss;",
        "    __syncthreads();",
        "    if (warp == 0) {",
        f"        float tot = (lane < {n_warps}) ? sm_ss[lane] : 0.0f;",
        "        tot = warp_reduce_sum(tot);",
        f"        if (lane == 0) sm_rstd = rsqrtf(tot / static_cast<float>(dim) + {_fmt_f32(eps)});",
        "    }",
        "    __syncthreads();",
        "    const float rstd = sm_rstd;",
    ]

    if not has_fwht64 and quant_mode == "none":
        body_lines.extend(
            [
                "    for (int32_t c = tid; c < dim; c += static_cast<int32_t>(blockDim.x)) {",
                "        const int64_t out_idx = row_off + c;",
                "        (void)out_idx;",
                f"        float val = {_load_expr('X[out_idx]', in_bf16)} * rstd * {_w_expr('c')};",
                *ep_stmts,
                f"        O[out_idx] = {_store_expr('val', o_bf16)};",
                "    }",
            ]
        )
    else:
        body_lines.extend(
            [
                "    const int32_t num_warps = static_cast<int32_t>(blockDim.x) >> 5;",
                "    const int32_t n_blk64 = (dim + 63) >> 6;",
            ]
        )
        if quant_mode in ("i8", "fp8"):
            scale_align = tail_scale_offset_bytes(
                1, elem_bytes=1, align=TAIL_SCALE_ALIGN_BYTES
            )
            scale_off_expr = emit_tail_scale_offset_c_expr(
                "total_elems", elem_bytes=1, align=scale_align
            )
            body_lines.extend(
                [
                    "    const int64_t total_elems = static_cast<int64_t>(rows) * dim;",
                    f"    const int64_t scale_byte_off = {scale_off_expr};",
                    "    const int64_t total_scale_blks = total_elems >> 6;",
                    "    float* o_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + scale_byte_off);",
                ]
            )
        body_lines.extend(
            [
                "    for (int32_t blk = warp; blk < n_blk64; blk += num_warps) {",
                "        const int32_t c0 = (blk << 6) + (lane << 1);",
                "        const int32_t c1 = c0 + 1;",
                f"        float v0 = (c0 < dim) ? ({_load_expr('X[row_off + c0]', in_bf16)} * rstd * {_w_expr('c0')}) : 0.0f;",
                f"        float v1 = (c1 < dim) ? ({_load_expr('X[row_off + c1]', in_bf16)} * rstd * {_w_expr('c1')}) : 0.0f;",
            ]
        )
        if has_fwht64:
            body_lines.append("        fwht64_warp_pair(v0, v1, static_cast<unsigned int>(lane));")
        if quant_mode == "i8":
            body_lines.extend(
                [
                    "        const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));",
                    "        const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;",
                    "        const float inv_sc = 1.0f / sc;",
                    "        if (c0 < dim) O[row_off + c0] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * inv_sc))));",
                    "        if (c1 < dim) O[row_off + c1] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * inv_sc))));",
                    "        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6;",
                    "        if (lane == 0 && sc_idx < total_scale_blks) o_scales[sc_idx] = sc;",
                ]
            )
        elif quant_mode == "fp8":
            body_lines.extend(
                [
                    "        const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));",
                    "        const float sc = (amax > 1e-8f) ? (amax / 448.0f) : 1.0f;",
                    "        const float inv_sc = 1.0f / sc;",
                    "        const uint16_t pk = pack_e4m3x2_rn(v0 * inv_sc, v1 * inv_sc);",
                    "        if (c0 < dim) O[row_off + c0] = static_cast<uint8_t>(pk & 0xFFU);",
                    "        if (c1 < dim) O[row_off + c1] = static_cast<uint8_t>(pk >> 8U);",
                    "        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6;",
                    "        if (lane == 0 && sc_idx < total_scale_blks) o_scales[sc_idx] = sc;",
                ]
            )
        else:
            body_lines.extend(
                [
                    f"        if (c0 < dim) O[row_off + c0] = {_store_expr('v0', o_bf16)};",
                    f"        if (c1 < dim) O[row_off + c1] = {_store_expr('v1', o_bf16)};",
                ]
            )
        body_lines.append("    }")

    body_lines.extend([*tx_tail, "}"])
    feats = ["rms_norm", f"gemma_offset={int(gemma_offset)}", f"quant={quant_mode}"]
    if has_fwht64:
        feats.append("ep:fwht64")
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[*feats, *ep_feats, *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="rms_norm",
        output_param_names=("O",),
        weight_param_names=("W",),
    )


def _emit_pointwise_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit flat 1D vectorized SM120 pointwise kernel (add/sub/mul/silu/gelu/swiglu/geglu/relu/scale/cast)."""
    _require_supported_epilogues(ep_ops, frozenset(), emitter="_emit_pointwise_kernel")
    n_warps = _plan_num_warps(plan, 8, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    meta = dict(prog.metadata)
    step_nd = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    st_pd = dict(step_nd.params) if step_nd is not None else {}
    raw_op = str(
        meta.get("op_kind", st_pd.get("op_kind", step_nd.expr_kind if step_nd is not None else "add"))
    ).strip().lower()
    if raw_op in ("residual_add", "c0_add"):
        raw_op = "add"
    elif raw_op == "elementwise":
        raw_op = "add" if len(prog.inputs) >= 2 else "copy"

    alpha = float(meta.get("alpha", st_pd.get("alpha", 1.0)))
    beta = float(meta.get("beta", st_pd.get("beta", 0.0)))
    is_binary = raw_op in _POINTWISE_BINARY_OPS or len(prog.inputs) >= 2

    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else in_atom
    in_bf16 = _atom_is_bf16(in_atom)
    o_bf16 = _atom_is_bf16(out_atom)
    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)

    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    params: list[tuple[str, str, str]] = [
        (f"const {in_ty}* __restrict__ A", "A", "ptr"),
        *([(f"const {in_ty}* __restrict__ B", "B", "ptr")] if is_binary else []),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t numel", "numel", "i32"),
        *tx_params,
    ]
    helpers = [_NVRTC_TYPE_PRELUDE]
    if in_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    if raw_op == "add":
        op_expr = "a + b"
    elif raw_op == "sub":
        op_expr = "a - b"
    elif raw_op == "mul":
        op_expr = "a * b"
    elif raw_op in ("add_scale", "res_scale"):
        op_expr = (
            f"fmaf({_fmt_f32(alpha)}, a, {_fmt_f32(beta)} * b)"
            if beta != 0.0
            else f"({_fmt_f32(alpha)} * (a + b))"
        )
    elif raw_op == "silu":
        op_expr = "a / (1.0f + expf(-a))"
    elif raw_op == "gelu":
        op_expr = "0.5f * a * (1.0f + tanhf(0.7978845608f * (a + 0.044715f * a * a * a)))"
    elif raw_op == "swiglu":
        op_expr = "(a / (1.0f + expf(-a))) * b"
    elif raw_op == "geglu":
        op_expr = "(0.5f * a * (1.0f + tanhf(0.7978845608f * (a + 0.044715f * a * a * a)))) * b"
    elif raw_op == "relu":
        op_expr = "fmaxf(a, 0.0f)"
    elif raw_op == "sigmoid":
        op_expr = "1.0f / (1.0f + expf(-a))"
    elif raw_op == "tanh":
        op_expr = "tanhf(a)"
    elif raw_op == "softcap":
        cap = alpha if alpha > 0.0 else 30.0
        op_expr = f"{_fmt_f32(cap)} * tanhf(a * {_fmt_f32(1.0 / cap)})"
    elif raw_op == "scale":
        op_expr = f"fmaf(a, {_fmt_f32(alpha)}, {_fmt_f32(beta)})" if beta != 0.0 else f"(a * {_fmt_f32(alpha)})"
    elif raw_op in ("cast", "copy"):
        op_expr = "a"
    else:
        raise ValueError(f"Unsupported SM120 pointwise op_kind={raw_op!r} in program {prog.name!r}")

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);",
        "    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);",
        "    const int64_t n_tot = static_cast<int64_t>(numel);",
        "    for (int64_t idx = tid; idx < n_tot; idx += stride) {",
        f"        const float a = {_load_expr('A[idx]', in_bf16)};",
        *([f"        const float b = {_load_expr('B[idx]', in_bf16)};"] if is_binary else []),
        f"        const float out_v = {op_expr};",
        f"        O[idx] = {_store_expr('out_v', o_bf16)};",
        "    }",
        *tx_tail,
        "}",
    ]
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[f"pointwise:{raw_op}", *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="pointwise",
        output_param_names=("O",),
        weight_param_names=(),
    )


def _emit_rope_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit SO(2) pairwise rotary position embedding kernel over ``(rows, head_dim)``."""
    _require_supported_epilogues(ep_ops, frozenset(), emitter="_emit_rope_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    meta = dict(prog.metadata)
    step_nd = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    st_pd = dict(step_nd.params) if step_nd is not None else {}

    num_heads = max(1, int(meta.get("num_heads", st_pd.get("num_heads", 1))))
    inverse = bool(meta.get("inverse", st_pd.get("inverse", False)))
    rope_sign = float(meta.get("rope_sign", st_pd.get("sign", -1.0 if inverse else 1.0)))

    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    out_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type else in_atom
    in_bf16 = _atom_is_bf16(in_atom)
    o_bf16 = _atom_is_bf16(out_atom)
    in_ty, o_ty = _c_elem_type(in_bf16), _c_elem_type(o_bf16)

    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    params: list[tuple[str, str, str]] = [
        (f"const {in_ty}* __restrict__ X", "X", "ptr"),
        ("const float* __restrict__ cos", "cos", "ptr"),
        ("const float* __restrict__ sin", "sin", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t head_dim", "head_dim", "i32"),
        *tx_params,
    ]
    helpers = [_NVRTC_TYPE_PRELUDE]
    if in_bf16 or o_bf16:
        helpers.append(_BF16_HELPERS)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        f"    constexpr int32_t NUM_HEADS = {num_heads};",
        f"    constexpr float ROPE_SIGN = {_fmt_f32(rope_sign)};",
        "    const int32_t row = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || head_dim <= 0) return;",
        "    const int32_t half = head_dim >> 1;",
        "    const int32_t tok = static_cast<int32_t>(blockIdx.x) / NUM_HEADS;",
        "    const int64_t row_off = static_cast<int64_t>(row) * head_dim;",
        "    const int64_t cs_off = static_cast<int64_t>(tok) * half;",
        "    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < half; j += static_cast<int32_t>(blockDim.x)) {",
        "        const float c = cos[cs_off + j];",
        "        const float s = sin[cs_off + j] * ROPE_SIGN;",
        f"        const float a = {_load_expr('X[row_off + j]', in_bf16)};",
        f"        const float b = {_load_expr('X[row_off + j + half]', in_bf16)};",
        f"        O[row_off + j] = {_store_expr('fmaf(a, c, -b * s)', o_bf16)};",
        f"        O[row_off + j + half] = {_store_expr('fmaf(a, s, b * c)', o_bf16)};",
        "    }",
        "    if ((head_dim & 1) != 0 && threadIdx.x == 0) {",
        f"        O[row_off + head_dim - 1] = {_store_expr(_load_expr('X[row_off + head_dim - 1]', in_bf16), o_bf16)};",
        "    }",
        *tx_tail,
        "}",
    ]
    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[f"rope:sign={rope_sign:g}", f"num_heads={num_heads}", *tx_feats],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="rope",
        output_param_names=("O",),
        weight_param_names=(),
    )


def _emit_repr_convert_kernel(
    prog: TileMonoidProgram,
    ep_ops: tuple[EpilogueOp, ...],
    kernel_name: str,
    transfer_mode: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> Sm120JitKernelSource:
    """Emit explicit seam conversion kernel (Identity<->FWHT64, BF16/FP32<->I8/FP8 with block-64 tail scales)."""
    _require_supported_epilogues(ep_ops, frozenset(), emitter="_emit_repr_convert_kernel")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    meta = dict(prog.metadata)
    step_nd = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    st_pd = dict(step_nd.params) if step_nd is not None else {}

    src_basis = str(meta.get("src_basis", st_pd.get("src_basis", "identity"))).strip().lower()
    dst_basis = str(meta.get("dst_basis", st_pd.get("dst_basis", "identity"))).strip().lower()
    src_cod = _norm_repr_codomain(meta.get("src_codomain", st_pd.get("src_codomain", "bf16")))
    dst_cod = _norm_repr_codomain(meta.get("dst_codomain", st_pd.get("dst_codomain", "bf16")))

    do_fwht = bool(meta.get("emit_fwht64", False)) or ((src_basis != dst_basis) and ("fwht" in src_basis or "fwht" in dst_basis))
    src_is_quant = src_cod in ("i8", "fp8")
    dst_is_quant = dst_cod in ("i8", "fp8")
    src_is_nvfp4 = src_cod == "nvfp4"
    dst_is_nvfp4 = dst_cod == "nvfp4"
    is_identity = (not do_fwht) and (src_cod == dst_cod)

    ty_map = {"f32": "float", "bf16": "uint16_t", "i8": "int8_t", "fp8": "uint8_t", "nvfp4": "uint8_t"}
    in_ty, o_ty = ty_map[src_cod], ty_map[dst_cod]

    tx_params, tx_tail, tx_feats = _transfer_tail_params_and_stmt(transfer_mode)
    params: list[tuple[str, str, str]] = [
        (f"const {in_ty}* __restrict__ X", "X", "ptr"),
        (f"{o_ty}* __restrict__ O", "O", "ptr"),
        ("int32_t rows", "rows", "i32"),
        ("int32_t cols", "cols", "i32"),
        *tx_params,
    ]
    helpers = [_NVRTC_TYPE_PRELUDE]
    if src_cod == "bf16" or dst_cod == "bf16":
        helpers.append(_BF16_HELPERS)
    if src_cod in ("fp8", "nvfp4"):
        helpers.append(_FP8_FP4_HELPERS)
    if dst_cod == "fp8":
        helpers.append(_FP8_ENCODE_HELPER)
    if src_is_nvfp4 or dst_is_nvfp4:
        helpers.append(_NVFP4_ENCODE_HELPER)
    if do_fwht:
        helpers.append(_emit_fwht64_helper(_SM120_FULL_WARP_XOR_MASKS_ASC))
    if dst_is_quant and not is_identity:
        helpers.append(_WARP_MAX_HELPER)
    if transfer_mode != "none":
        helpers.append(_TRANSFER_SYS_HELPERS)

    sig_params = ",\n    ".join(p[0] for p in params)
    body_lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {sig_params}) {{",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    if (row >= rows || cols <= 0) return;",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t lane = tid & 31;",
        "    const int32_t num_warps = static_cast<int32_t>(blockDim.x) >> 5;",
        "    const int64_t row_off = static_cast<int64_t>(row) * cols;",
        "    const int64_t total_elems = static_cast<int64_t>(rows) * cols;",
        "    const int32_t n_blk64 = (cols + 63) >> 6;",
        "    const int32_t blk_start = static_cast<int32_t>(blockIdx.y) * num_warps + warp;",
        "    const int32_t blk_stride = static_cast<int32_t>(gridDim.y) * num_warps;",
    ]
    if src_is_quant or dst_is_quant:
        scale_align = tail_scale_offset_bytes(
            1, elem_bytes=1, align=TAIL_SCALE_ALIGN_BYTES
        )
        scale_off_expr = emit_tail_scale_offset_c_expr(
            "total_elems", elem_bytes=1, align=scale_align
        )
        body_lines.extend(
            [
                f"    const int64_t scale_byte_off = {scale_off_expr};",
                "    const int64_t total_scale_blks = total_elems >> 6;",
            ]
        )
    if src_is_nvfp4 or dst_is_nvfp4:
        nv_align = tail_scale_offset_bytes(
            1, elem_bytes=1, align=TAIL_SCALE_ALIGN_BYTES
        )
        nv_off_expr = emit_tail_scale_offset_c_expr(
            "(total_elems >> 1)", elem_bytes=1, align=nv_align
        )
        body_lines.append(f"    const int64_t nvfp4_sf_byte_off = {nv_off_expr};")
    if src_is_quant:
        body_lines.append(
            "    const float* x_scales = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(X) + scale_byte_off);"
        )
    if dst_is_quant:
        body_lines.append(
            "    float* o_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(O) + scale_byte_off);"
        )
    if src_is_nvfp4:
        body_lines.append(
            "    const uint8_t* x_nvfp4_sf = reinterpret_cast<const uint8_t*>(X) + nvfp4_sf_byte_off;"
        )
    if dst_is_nvfp4:
        body_lines.append(
            "    uint8_t* o_nvfp4_sf = reinterpret_cast<uint8_t*>(O) + nvfp4_sf_byte_off;"
        )

    body_lines.extend(
        [
            "    for (int32_t blk = blk_start; blk < n_blk64; blk += blk_stride) {",
            "        const int32_t c0 = (blk << 6) + (lane << 1);",
            "        const int32_t c1 = c0 + 1;",
        ]
    )
    if is_identity:
        if src_is_nvfp4:
            body_lines.extend([
                "        if (c1 < cols) O[(row_off >> 1) + (blk << 5) + lane] = X[(row_off >> 1) + (blk << 5) + lane];",
                "        if ((lane & 7) == 0 && (c0 + 15) < cols) o_nvfp4_sf[(row_off >> 4) + (blk << 2) + (lane >> 3)] = x_nvfp4_sf[(row_off >> 4) + (blk << 2) + (lane >> 3)];",
            ])
        else:
            body_lines.extend(
                [
                    "        if (c0 < cols) O[row_off + c0] = X[row_off + c0];",
                    "        if (c1 < cols) O[row_off + c1] = X[row_off + c1];",
                ]
            )
            if src_is_quant:
                body_lines.extend(
                    [
                        "        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6;",
                        "        if (lane == 0 && sc_idx < total_scale_blks) o_scales[sc_idx] = x_scales[sc_idx];",
                    ]
                )
    else:
        if src_is_nvfp4:
            body_lines.extend([
                "        float v0 = 0.0f, v1 = 0.0f;",
                "        if (c1 < cols) {",
                "            const uint8_t pk = X[(row_off >> 1) + (blk << 5) + lane];",
                "            const float sf = ue4m3_to_f32_u(x_nvfp4_sf[(row_off >> 4) + (blk << 2) + (lane >> 3)]);",
                "            v0 = fp4_e2m1_to_f32(pk & 0x0FU) * sf;",
                "            v1 = fp4_e2m1_to_f32(pk >> 4U) * sf;",
                "        }",
            ])
        elif src_is_quant:
            body_lines.extend(
                [
                    "        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6;",
                    "        const float in_sc = (sc_idx < total_scale_blks) ? x_scales[sc_idx] : 1.0f;",
                ]
            )
            if src_cod == "i8":
                ld0 = "static_cast<float>(X[row_off + c0]) * in_sc"
                ld1 = "static_cast<float>(X[row_off + c1]) * in_sc"
            else:
                ld0 = "fp8_e4m3_to_f32(X[row_off + c0]) * in_sc"
                ld1 = "fp8_e4m3_to_f32(X[row_off + c1]) * in_sc"
            body_lines.extend([
                f"        float v0 = (c0 < cols) ? ({ld0}) : 0.0f;",
                f"        float v1 = (c1 < cols) ? ({ld1}) : 0.0f;",
            ])
        elif src_cod == "bf16":
            body_lines.extend([
                "        float v0 = 0.0f, v1 = 0.0f;",
                "        if (c1 < cols) { uint32_t p32 = *reinterpret_cast<const uint32_t*>(X + row_off + c0); v0 = bf16_to_f32(static_cast<uint16_t>(p32 & 0xFFFFU)); v1 = bf16_to_f32(static_cast<uint16_t>(p32 >> 16U)); }",
                "        else if (c0 < cols) { v0 = bf16_to_f32(X[row_off + c0]); }",
            ])
        else:
            ld0 = _load_expr("X[row_off + c0]", False)
            ld1 = _load_expr("X[row_off + c1]", False)
            body_lines.extend([
                f"        float v0 = (c0 < cols) ? ({ld0}) : 0.0f;",
                f"        float v1 = (c1 < cols) ? ({ld1}) : 0.0f;",
            ])
        rad_mask = int(meta.get("rad_sign_mask", st_pd.get("rad_sign_mask", 0)) or 0) & ((1 << 64) - 1)
        if do_fwht:
            if rad_mask:
                body_lines.append(f"        if (({rad_mask}ULL >> (static_cast<unsigned int>(lane) << 1)) & 1ULL) v0 = -v0; if (({rad_mask}ULL >> ((static_cast<unsigned int>(lane) << 1) + 1U)) & 1ULL) v1 = -v1;")
            body_lines.append("        fwht64_warp_pair(v0, v1, static_cast<unsigned int>(lane));")
        if dst_cod == "i8":
            body_lines.extend(
                [
                    "        const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));",
                    "        const float out_sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;",
                    "        const float inv_sc = 1.0f / out_sc;",
                    "        if (c0 < cols) O[row_off + c0] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * inv_sc))));",
                    "        if (c1 < cols) O[row_off + c1] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * inv_sc))));",
                    *(
                        []
                        if src_is_quant
                        else ["        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6;"]
                    ),
                    "        if (lane == 0 && sc_idx < total_scale_blks) o_scales[sc_idx] = out_sc;",
                ]
            )
        elif dst_cod == "fp8":
            body_lines.extend(
                [
                    "        const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));",
                    "        const float out_sc = (amax > 1e-8f) ? (amax / 448.0f) : 1.0f;",
                    "        const float inv_sc = 1.0f / out_sc;",
                    "        const uint16_t pk = pack_e4m3x2_rn(v0 * inv_sc, v1 * inv_sc);",
                    "        if (c0 < cols) O[row_off + c0] = static_cast<uint8_t>(pk & 0xFFU);",
                    "        if (c1 < cols) O[row_off + c1] = static_cast<uint8_t>(pk >> 8U);",
                    *(
                        []
                        if src_is_quant
                        else ["        const int64_t sc_idx = (row_off + (static_cast<int64_t>(blk) << 6)) >> 6;"]
                    ),
                    "        if (lane == 0 && sc_idx < total_scale_blks) o_scales[sc_idx] = out_sc;",
                ]
            )
        elif dst_cod == "nvfp4":
            body_lines.extend(
                [
                    "        float m16 = fmaxf(fabsf(v0), fabsf(v1));",
                    "        m16 = fmaxf(m16, __shfl_xor_sync(0xFFFFFFFFU, m16, 4));",
                    "        m16 = fmaxf(m16, __shfl_xor_sync(0xFFFFFFFFU, m16, 2));",
                    "        m16 = fmaxf(m16, __shfl_xor_sync(0xFFFFFFFFU, m16, 1));",
                    "        const uint8_t sfu = f32_to_ue4m3_rn(m16 * (1.0f / 6.0f));",
                    "        const float inv_s = (sfu != 0U) ? (1.0f / ue4m3_to_f32_u(sfu)) : 0.0f;",
                    "        if (c1 < cols) O[(row_off >> 1) + (blk << 5) + lane] = pack_e2m1x2_rn(v0 * inv_s, v1 * inv_s);",
                    "        if ((lane & 7) == 0 && (c0 + 15) < cols) o_nvfp4_sf[(row_off >> 4) + (blk << 2) + (lane >> 3)] = sfu;",
                ]
            )
        elif dst_cod == "bf16":
            body_lines.extend([
                "        if (c1 < cols) { uint32_t pk = static_cast<uint32_t>(f32_to_bf16_rn(v0)) | (static_cast<uint32_t>(f32_to_bf16_rn(v1)) << 16U); *reinterpret_cast<uint32_t*>(O + row_off + c0) = pk; }",
                "        else if (c0 < cols) { O[row_off + c0] = f32_to_bf16_rn(v0); }",
            ])
        else:
            body_lines.extend([
                "        if (c0 < cols) O[row_off + c0] = v0;",
                "        if (c1 < cols) O[row_off + c1] = v1;",
            ])
    body_lines.extend(["    }", *tx_tail, "}"])

    return _build_jit_source(
        kernel_name=kernel_name,
        helpers=helpers,
        body_lines=body_lines,
        program_kind=prog.kind,
        monoid_kind=prog.monoid.combine_kind,
        epilogue_ops=ep_ops,
        params=params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[
            f"repr_convert:{src_basis}_{src_cod}_to_{dst_basis}_{dst_cod}",
            *([f"fwht64"] if do_fwht else []),
            *tx_feats,
        ],
        transfer_mode=transfer_mode,
        tile_config=(("num_warps", n_warps),),
        stage_role="repr_convert",
        output_param_names=("O",),
        weight_param_names=(),
    )


def lower_tile_monoid_to_sm120_cuda(
    prog: TileMonoidProgram,
    *,
    plan: ParetoTilePlan | None = None,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
    transfer_node: TileTransferEdge | None = None,
    weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None,
    skip_fwht: bool = False,
) -> Sm120JitKernelSource:
    """Lower a ``TileMonoidProgram`` AST into a single minimal specialized SM120 CUDA kernel."""
    eff_plan = plan if plan is not None else prog.selected_plan
    if weight_codec is None:
        weight_codec = getattr(prog, "weight_codec", None)
    if kv_codec is None:
        kv_codec = getattr(prog, "kv_codec", None)
    eff_skip_fwht = bool(
        skip_fwht
        or bool(dict(prog.metadata).get("skip_fwht", False))
        or resolve_canonical_epilogue(prog).skip_fwht
    )
    type_check_program(
        prog,
        skip_fwht=eff_skip_fwht,
        weight_codec=weight_codec,
        kv_codec=kv_codec,
    )
    eff_eps = _collect_effective_epilogues(prog, epilogue_ops)
    mon_kind = str(prog.fold.monoid.combine_kind).lower()
    mon_enum = parse_monoid_kind(mon_kind)
    tx_mode = _resolve_transfer_mode(prog, transfer_node)

    weight_micro = (
        lower_codec_expr(weight_codec, direction="decode", skip_fwht=eff_skip_fwht)
        if weight_codec is not None
        else None
    )
    kv_micro = (
        lower_codec_expr(kv_codec, direction="decode", skip_fwht=eff_skip_fwht)
        if kv_codec is not None
        else None
    )

    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    _meta = parse_tile_monoid_metadata(prog.metadata)
    _step_nd = next((n for n in prog.fold.body if isinstance(n, MapCoordNode)), None)
    _st_pd = dict(_step_nd.params) if _step_nd is not None else {}
    _dir_raw = str(_st_pd.get("direction", _meta.get("scan_direction", _meta.get("direction", "forward"))))
    _dir_enum = parse_scan_direction(_dir_raw)
    dir_sig = "_rev" if _dir_enum == ScanDirection.REVERSE else ""
    ind = prog.indirect_domain
    ind_sig = f"_{ind.mode}_{ind.direction}" if ind is not None else ""
    codec_sig = ""
    if weight_micro is not None:
        codec_sig += f"_wc{int(round(weight_micro.effective_bpe * 100))}"
    if kv_micro is not None:
        codec_sig += f"_kvc{int(round(kv_micro.effective_bpe * 100))}"
    _raw_meta = dict(prog.metadata)
    _ta, _tb = bool(_raw_meta.get("trans_a", False)), bool(_raw_meta.get("trans_b", True))
    trans_sig = f"_ta{int(_ta)}_tb{int(_tb)}" if (_ta, _tb) != (False, True) else ""
    kname = _sanitize_ident(
        kernel_name or f"sm120_jit_{prog.name}_{mon_kind}{ind_sig}{dir_sig}{trans_sig}{codec_sig}_{ep_sig}"
    )

    if ind is not None:
        ind_mode = parse_indirect_mode(ind.mode)
        if ind_mode == IndirectMode.GROUPED_MOE:
            return _emit_indirect_grouped_moe_kernel(
                prog, eff_eps, kname, tx_mode, weight_micro=weight_micro, plan=eff_plan
            )
        if ind_mode == IndirectMode.PAGED_KV:
            if mon_enum == MonoidKind.C1_ONLINE_SOFTMAX:
                return _emit_indirect_paged_kv_kernel(
                    prog, eff_eps, kname, tx_mode, kv_micro=kv_micro, plan=eff_plan
                )
        elif ind_mode == IndirectMode.RAGGED_EP:
            return _emit_indirect_ragged_ep_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
        else:
            assert_never(ind_mode)

    prog_kind = str(prog.kind).strip().lower()
    map_expr_kind = str(_step_nd.expr_kind).strip().lower() if _step_nd is not None else ""
    if prog_kind == "recurrent_carry" or mon_kind == "recurrent_carry":
        return _emit_recurrent_carry(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if prog_kind == "rms_norm" or map_expr_kind == "rms_norm":
        return _emit_rms_norm_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if prog_kind == "rope" or map_expr_kind == "rope":
        return _emit_rope_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if prog_kind == "repr_convert" or map_expr_kind == "repr_convert":
        return _emit_repr_convert_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if (
        prog_kind == "pointwise"
        or (mon_enum == MonoidKind.OVERWRITE and map_expr_kind in _POINTWISE_OP_KINDS)
        or (prog_kind == "vector" and map_expr_kind in _POINTWISE_OP_KINDS)
    ):
        return _emit_pointwise_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)

    if mon_enum == MonoidKind.C1_ONLINE_SOFTMAX:
        return _emit_c1_online_softmax_kernel(
            prog, eff_eps, kname, tx_mode, kv_micro=kv_micro, plan=eff_plan
        )
    if mon_enum == MonoidKind.C1_WELFORD:
        return _emit_c1_welford_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if mon_enum == MonoidKind.C1_ONLINE_LSE:
        return _emit_c1_online_lse_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if mon_enum == MonoidKind.C2_AFFINE_SCAN:
        return _emit_c2_affine_scan_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if mon_enum == MonoidKind.C2_MATRIX_SCAN:
        return _emit_c2_matrix_scan_kernel(prog, eff_eps, kname, tx_mode, plan=eff_plan)
    if mon_enum == MonoidKind.C0_MAX or mon_enum == MonoidKind.C0_MIN:
        return _emit_c0_row_reduce_kernel(
            prog, "max" if mon_enum == MonoidKind.C0_MAX else "min", eff_eps, kname, tx_mode, plan=eff_plan
        )
    if mon_enum == MonoidKind.C0_ADD:
        contract = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
        if contract is not None:
            return _emit_contract_c0_kernel(
                prog, contract, eff_eps, kname, tx_mode, weight_micro=weight_micro, plan=eff_plan
            )
        return _emit_c0_row_reduce_kernel(prog, "sum", eff_eps, kname, tx_mode, plan=eff_plan)
    if mon_enum == MonoidKind.OVERWRITE:
        raise ValueError(
            f"Unsupported TileMonoidProgram monoid combine_kind={mon_kind!r} in program {prog.name!r}"
        )
    assert_never(mon_enum)


# ---------------------------------------------------------------------------
# 2-Stage Split-Reduction Lowering (C1_ONLINE_LSE & C2_AFFINE_SCAN)
# ---------------------------------------------------------------------------


def _emit_split_c1_online_lse_kernels(
    prog: TileMonoidProgram,
    splits: int,
    ep_ops: tuple[EpilogueOp, ...],
    base_kname: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Emit 2-stage Split-Vocab ``C1_ONLINE_LSE`` kernels (``ALG_C1_LIFTED``)."""
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_split_c1_online_lse_kernels")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    contract_node = next((n for n in prog.fold.body if isinstance(n, ContractNode)), None)
    mod_stmts, mod_feats = _extract_lse_score_mods(prog)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "lse", ep_ops, col_expr="row", out_idx_expr="out_idx", res_is_bf16=False, indent="    "
    )
    feats_common = ["c1_online_lse", f"splits={splits}", *mod_feats]
    s1_name = _sanitize_ident(f"{base_kname}_s1_partial")
    s2_name = _sanitize_ident(f"{base_kname}_s2_combine")

    if contract_node is not None:
        h_bf16 = _atom_is_bf16(contract_node.lhs.primary_atom)
        w_bf16 = _atom_is_bf16(contract_node.rhs.primary_atom)
        need_bf16 = h_bf16 or w_bf16
        h_ty, w_ty = _c_elem_type(h_bf16), _c_elem_type(w_bf16)
        feats_common.append("fused_contract_lse")
        s1_params: list[tuple[str, str, str]] = [
            (f"const {h_ty}* __restrict__ H", "H", "ptr"),
            (f"const {w_ty}* __restrict__ W", "W", "ptr"),
            ("float* __restrict__ partial_m", "partial_m", "ptr"),
            ("float* __restrict__ partial_s", "partial_s", "ptr"),
            ("int32_t M", "M", "i32"),
            ("int32_t V", "V", "i32"),
            ("int32_t D", "D", "i32"),
        ]
        s1_loop = [
            "    if (row >= M || sp >= SPLITS) return;",
            "    const int32_t chunk = (V + SPLITS - 1) / SPLITS;",
            "    const int32_t v_start = sp * chunk;",
            "    const int32_t v_end = (v_start + chunk < V) ? (v_start + chunk) : V;",
            f"    const {h_ty}* h_row = H + static_cast<int64_t>(row) * D;",
            "    float m_loc = -__uint_as_float(0x7F800000U), s_loc = 0.0f;",
            "    for (int32_t v = v_start + tid; v < v_end; v += static_cast<int32_t>(blockDim.x)) {",
            f"        const {w_ty}* w_row = W + static_cast<int64_t>(v) * D;",
            "        float val = 0.0f;",
            "        for (int32_t d = 0; d < D; ++d) {",
            f"            val = {_fma_expr(_load_expr('h_row[d]', h_bf16), _load_expr('w_row[d]', w_bf16), 'val', contract_node.fp_contract)};",
            "        }",
            *mod_stmts,
            "        online_lse_pair(m_loc, s_loc, val, 1.0f);",
            "    }",
        ]
        s1_part_idx = "static_cast<int64_t>(row) * SPLITS + sp"
        s2_params: list[tuple[str, str, str]] = [
            ("const float* __restrict__ partial_m", "partial_m", "ptr"),
            ("const float* __restrict__ partial_s", "partial_s", "ptr"),
            ("float* __restrict__ out_lse", "out_lse", "ptr"),
            ("int32_t M", "M", "i32"),
            *ep_params,
        ]
        s2_coord = [
            "    if (row >= M) return;",
            "    const int64_t base = static_cast<int64_t>(row) * SPLITS;",
            "    const int64_t out_idx = static_cast<int64_t>(row);",
        ]
    else:
        in_bf16 = _atom_is_bf16(prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32)
        need_bf16 = in_bf16
        in_ty = _c_elem_type(in_bf16)
        s1_params = [
            (f"const {in_ty}* __restrict__ X", "X", "ptr"),
            ("float* __restrict__ partial_m", "partial_m", "ptr"),
            ("float* __restrict__ partial_s", "partial_s", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            ("int32_t K", "K", "i32"),
        ]
        s1_loop = [
            "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
            "    if (b >= batch || row >= M || sp >= SPLITS) return;",
            "    const int32_t chunk = (K + SPLITS - 1) / SPLITS;",
            "    const int32_t k_start = sp * chunk;",
            "    const int32_t k_end = (k_start + chunk < K) ? (k_start + chunk) : K;",
            "    const int64_t row_off = (static_cast<int64_t>(b) * M + row) * K;",
            "    float m_loc = -__uint_as_float(0x7F800000U), s_loc = 0.0f;",
            "    for (int32_t k = k_start + tid; k < k_end; k += static_cast<int32_t>(blockDim.x)) {",
            f"        float val = {_load_expr('X[row_off + k]', in_bf16)};",
            *mod_stmts,
            "        online_lse_pair(m_loc, s_loc, val, 1.0f);",
            "    }",
        ]
        s1_part_idx = "(static_cast<int64_t>(b) * M + row) * SPLITS + sp"
        s2_params = [
            ("const float* __restrict__ partial_m", "partial_m", "ptr"),
            ("const float* __restrict__ partial_s", "partial_s", "ptr"),
            ("float* __restrict__ out_lse", "out_lse", "ptr"),
            ("int32_t batch", "batch", "i32"),
            ("int32_t M", "M", "i32"),
            *ep_params,
        ]
        s2_coord = [
            "    const int32_t b = static_cast<int32_t>(blockIdx.y);",
            "    if (b >= batch || row >= M) return;",
            "    const int64_t base = (static_cast<int64_t>(b) * M + row) * SPLITS;",
            "    const int64_t out_idx = static_cast<int64_t>(b) * M + row;",
        ]

    s1_helpers = [_NVRTC_TYPE_PRELUDE, _ONLINE_LSE_PAIR_HELPER]
    if need_bf16:
        s1_helpers.append(_BF16_HELPERS)
    s1_sig = ",\n    ".join(p[0] for p in s1_params)
    s1_body = [
        f'extern "C" __global__ void {s1_name}(',
        f"    {s1_sig}) {{",
        f"    constexpr int32_t SPLITS = {splits};",
        f"    __shared__ float sm_m[{n_warps}], sm_s[{n_warps}];",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x);",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t tid = static_cast<int32_t>(threadIdx.x);",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t lane = tid & 31;",
        *s1_loop,
        *_warp_online_lse_reduce_lines(),
        "    if (lane == 0) { sm_m[warp] = m_loc; sm_s[warp] = s_loc; }",
        "    __syncthreads();",
        "    if (tid == 0) {",
        "        float tm = sm_m[0], ts = sm_s[0];",
        "        #pragma unroll",
        f"        for (int w = 1; w < {n_warps}; ++w) online_lse_pair(tm, ts, sm_m[w], sm_s[w]);",
        f"        const int64_t part_idx = {s1_part_idx};",
        "        partial_m[part_idx] = tm;",
        "        partial_s[part_idx] = ts;",
        "    }",
        "}",
    ]
    s2_sig = ",\n    ".join(p[0] for p in s2_params)
    s2_body = [
        f'extern "C" __global__ void {s2_name}(',
        f"    {s2_sig}) {{",
        f"    constexpr int32_t SPLITS = {splits};",
        "    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        *s2_coord,
        "    float tm = -__uint_as_float(0x7F800000U), ts = 0.0f;",
        "    #pragma unroll",
        "    for (int32_t sp = 0; sp < SPLITS; ++sp) {",
        "        online_lse_pair(tm, ts, partial_m[base + sp], partial_s[base + sp]);",
        "    }",
        "    float lse = (ts > 0.0f) ? (tm + logf(ts)) : -__uint_as_float(0x7F800000U);",
        "    (void)out_idx;",
        *ep_stmts,
        "    out_lse[out_idx] = lse;",
        "}",
    ]
    stage1 = _build_jit_source(
        kernel_name=s1_name,
        helpers=s1_helpers,
        body_lines=s1_body,
        program_kind=f"{prog.kind}_split_s1",
        monoid_kind="online_lse",
        epilogue_ops=(),
        params=s1_params,
        default_block=(threads, 1, 1),
        smem_bytes=n_warps * 8,
        features=[*feats_common, "stage1:split_vocab_lse", "deferred_epilogue"],
        tile_config=(("splits", splits), ("num_warps", n_warps)),
        stage_role="online_lse_split_s1",
        output_param_names=("partial_m", "partial_s"),
        weight_param_names=("W",) if contract_node is not None else (),
    )
    stage2 = _build_jit_source(
        kernel_name=s2_name,
        helpers=[_NVRTC_TYPE_PRELUDE, _ONLINE_LSE_PAIR_HELPER],
        body_lines=s2_body,
        program_kind=f"{prog.kind}_split_s2",
        monoid_kind="online_lse",
        epilogue_ops=ep_ops,
        params=s2_params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[*feats_common, "stage2:c1_lifted_lse_combine", *ep_feats],
        tile_config=(("splits", splits), ("num_warps", n_warps)),
        stage_role="online_lse_split_s2",
        output_param_names=("out_lse",),
        weight_param_names=(),
    )
    return stage1, stage2


def _emit_split_c2_affine_scan_kernels(
    prog: TileMonoidProgram,
    splits: int,
    ep_ops: tuple[EpilogueOp, ...],
    base_kname: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Emit 2-stage Split-Seq ``C2_AFFINE_SCAN`` kernels (ordered prefix combine)."""
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_split_c2_affine_scan_kernels")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    direction, is_scalar_gain, fp_contract, b_bf16, o_bf16 = _extract_affine_scan_attrs(prog)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "out_val", ep_ops, col_expr="d", out_idx_expr="idx", res_is_bf16=o_bf16, indent="        "
    )
    b_ty, o_ty = _c_elem_type(b_bf16), _c_elem_type(o_bf16)
    s1_name = _sanitize_ident(f"{base_kname}_s1_chunk")
    s2_name = _sanitize_ident(f"{base_kname}_s2_prefix")

    s1_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ A_decay", "A_decay", "ptr"),
        (f"const {b_ty}* __restrict__ B_input", "B_input", "ptr"),
        ("float* __restrict__ Y_local", "Y_local", "ptr"),
        ("float* __restrict__ A_prefix", "A_prefix", "ptr"),
        ("float* __restrict__ chunk_a", "chunk_a", "ptr"),
        ("float* __restrict__ chunk_b", "chunk_b", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t L", "L", "i32"),
        ("int32_t D", "D", "i32"),
    ]
    is_fwd = direction == "forward"
    t_loop = "for (int32_t t = t_start; t < t_end; ++t)" if is_fwd else "for (int32_t t = t_end - 1; t >= t_start; --t)"
    first_cond = "(t == 0)" if is_fwd else "(t == L - 1)"
    a_expr = _affine_a_load_expr(direction, is_scalar_gain)
    carry_loop = "for (int32_t k = 0; k < sp; ++k)" if is_fwd else "for (int32_t k = SPLITS - 1; k > sp; --k)"

    chunk_coord = [
        f"    constexpr int32_t SPLITS = {splits};",
        "    const int32_t d = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch || sp >= SPLITS || d >= D || L <= 0) return;",
        "    const int32_t chunk = (L + SPLITS - 1) / SPLITS;",
        "    const int32_t t_start = sp * chunk;",
        "    const int32_t t_end = (t_start + chunk < L) ? (t_start + chunk) : L;",
    ]
    s1_sig = ",\n    ".join(p[0] for p in s1_params)
    s1_body = [
        f'extern "C" __global__ void {s1_name}(',
        f"    {s1_sig}) {{",
        *chunk_coord,
        "    float prod_a = 1.0f, loc_s = 0.0f;",
        f"    {t_loop} {{",
        "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
        f"        const float bv = {_load_expr('B_input[idx]', b_bf16)};",
        f"        const float av = {first_cond} ? 0.0f : {a_expr};",
        "        prod_a *= av;",
        f"        loc_s = {_fma_expr('av', 'loc_s', 'bv', fp_contract)};",
        "        A_prefix[idx] = prod_a;",
        "        Y_local[idx] = loc_s;",
        "    }",
        "    const int64_t c_idx = (static_cast<int64_t>(b) * SPLITS + sp) * D + d;",
        "    chunk_a[c_idx] = prod_a;",
        "    chunk_b[c_idx] = loc_s;",
        "}",
    ]
    s2_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ Y_local", "Y_local", "ptr"),
        ("const float* __restrict__ A_prefix", "A_prefix", "ptr"),
        ("const float* __restrict__ chunk_a", "chunk_a", "ptr"),
        ("const float* __restrict__ chunk_b", "chunk_b", "ptr"),
        (f"{o_ty}* __restrict__ Y_out", "Y_out", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t L", "L", "i32"),
        ("int32_t D", "D", "i32"),
        *ep_params,
    ]
    s2_sig = ",\n    ".join(p[0] for p in s2_params)
    s2_body = [
        f'extern "C" __global__ void {s2_name}(',
        f"    {s2_sig}) {{",
        *chunk_coord,
        "    float carry = 0.0f;",
        f"    {carry_loop} {{",
        "        const int64_t ck = (static_cast<int64_t>(b) * SPLITS + k) * D + d;",
        f"        carry = {_fma_expr('chunk_a[ck]', 'carry', 'chunk_b[ck]', fp_contract)};",
        "    }",
        "    for (int32_t t = t_start; t < t_end; ++t) {",
        "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
        f"        float out_val = {_fma_expr('A_prefix[idx]', 'carry', 'Y_local[idx]', fp_contract)};",
        *ep_stmts,
        f"        Y_out[idx] = {_store_expr('out_val', o_bf16)};",
        "    }",
        "}",
    ]

    gain_tag = "scalar" if is_scalar_gain else "diag"
    base_feats = [f"c2_affine_scan:{direction}:{gain_tag}", f"splits={splits}"]
    stage1 = _build_jit_source(
        kernel_name=s1_name,
        helpers=[_NVRTC_TYPE_PRELUDE, *([_BF16_HELPERS] if b_bf16 else [])],
        body_lines=s1_body,
        program_kind=f"{prog.kind}_split_s1",
        monoid_kind="affine_scan",
        epilogue_ops=(),
        params=s1_params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[*base_feats, "stage1:split_seq_chunk_scan", "deferred_epilogue"],
        tile_config=(("splits", splits), ("num_warps", n_warps)),
        stage_role="c2_affine_scan_split_s1",
        output_param_names=("Y_local", "A_prefix", "chunk_a", "chunk_b"),
        weight_param_names=(),
    )
    stage2 = _build_jit_source(
        kernel_name=s2_name,
        helpers=[_NVRTC_TYPE_PRELUDE, *([_BF16_HELPERS] if o_bf16 else [])],
        body_lines=s2_body,
        program_kind=f"{prog.kind}_split_s2",
        monoid_kind="affine_scan",
        epilogue_ops=ep_ops,
        params=s2_params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[*base_feats, "stage2:c2_ordered_prefix_combine", *ep_feats],
        tile_config=(("splits", splits), ("num_warps", n_warps)),
        stage_role="c2_affine_scan_split_s2",
        output_param_names=("Y_out",),
        weight_param_names=(),
    )
    return stage1, stage2


def _emit_zero_scratch_c2_affine_scan_kernels(
    prog: TileMonoidProgram,
    splits: int,
    ep_ops: tuple[EpilogueOp, ...],
    base_kname: str,
    *,
    plan: ParetoTilePlan | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Emit zero-scratch 2-stage chunked associative ``C2_AFFINE_SCAN`` kernels.

    Stage 1 scans each chunk in registers, writes only the tiny ``[B, SPLITS, D]``
    ``(chunk_a, chunk_b)`` monoid summary (L2-resident, zero ``[B, L, D]`` scratch),
    and emits ``Y_out`` directly for the boundary chunk whose incoming carry is 0.
    Stage 2 computes each chunk's exact incoming carry in registers and streams
    ``Y_out`` directly with any fused scalar epilogue.
    """
    _require_supported_epilogues(ep_ops, _SCALAR_EPILOGUE_KINDS, emitter="_emit_zero_scratch_c2_affine_scan_kernels")
    n_warps = _plan_num_warps(plan, 4, max_warps=32)
    threads = n_warps * _SM120_WARP_SIZE
    direction, is_scalar_gain, fp_contract, b_bf16, o_bf16 = _extract_affine_scan_attrs(prog)
    ep_stmts, ep_params, ep_feats = _emit_scalar_epilogue_stmts(
        "out_val", ep_ops, col_expr="d", out_idx_expr="idx", res_is_bf16=o_bf16, indent="        "
    )
    b_ty, o_ty = _c_elem_type(b_bf16), _c_elem_type(o_bf16)
    s1_name = _sanitize_ident(f"{base_kname}_z1_summary")
    s2_name = _sanitize_ident(f"{base_kname}_z2_apply")

    is_fwd = direction == "forward"
    first_sp = "0" if is_fwd else "(SPLITS - 1)"
    t_loop = "for (int32_t t = t_start; t < t_end; ++t)" if is_fwd else "for (int32_t t = t_end - 1; t >= t_start; --t)"
    first_cond = "(t == 0)" if is_fwd else "(t == L - 1)"
    a_expr = _affine_a_load_expr(direction, is_scalar_gain)
    carry_loop = "for (int32_t k = 0; k < sp; ++k)" if is_fwd else "for (int32_t k = SPLITS - 1; k > sp; --k)"

    chunk_coord = [
        f"    constexpr int32_t SPLITS = {splits};",
        "    const int32_t d = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);",
        "    const int32_t sp = static_cast<int32_t>(blockIdx.y);",
        "    const int32_t b = static_cast<int32_t>(blockIdx.z);",
        "    if (b >= batch || sp >= SPLITS || d >= D || L <= 0) return;",
        "    const int32_t chunk = (L + SPLITS - 1) / SPLITS;",
        "    const int32_t t_start = sp * chunk;",
        "    const int32_t t_end = (t_start + chunk < L) ? (t_start + chunk) : L;",
        "    if (t_start >= L) return;",
    ]

    s1_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ A_decay", "A_decay", "ptr"),
        (f"const {b_ty}* __restrict__ B_input", "B_input", "ptr"),
        ("float* __restrict__ chunk_a", "chunk_a", "ptr"),
        ("float* __restrict__ chunk_b", "chunk_b", "ptr"),
        (f"{o_ty}* __restrict__ Y_out", "Y_out", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t L", "L", "i32"),
        ("int32_t D", "D", "i32"),
        *ep_params,
    ]
    s1_sig = ",\n    ".join(p[0] for p in s1_params)
    s1_body = [
        f'extern "C" __global__ void {s1_name}(',
        f"    {s1_sig}) {{",
        *chunk_coord,
        "    float prod_a = 1.0f, loc_s = 0.0f;",
        f"    const bool is_first_chunk = (sp == {first_sp});",
        f"    {t_loop} {{",
        "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
        f"        const float bv = {_load_expr('B_input[idx]', b_bf16)};",
        f"        const float av = {first_cond} ? 0.0f : {a_expr};",
        "        prod_a *= av;",
        f"        loc_s = {_fma_expr('av', 'loc_s', 'bv', fp_contract)};",
        "        if (is_first_chunk) {",
        "            float out_val = loc_s;",
        *[f"    {st}" for st in ep_stmts],
        f"            Y_out[idx] = {_store_expr('out_val', o_bf16)};",
        "        }",
        "    }",
        "    const int64_t c_idx = (static_cast<int64_t>(b) * SPLITS + sp) * D + d;",
        "    chunk_a[c_idx] = prod_a;",
        "    chunk_b[c_idx] = loc_s;",
        "}",
    ]

    s2_params: list[tuple[str, str, str]] = [
        ("const float* __restrict__ A_decay", "A_decay", "ptr"),
        (f"const {b_ty}* __restrict__ B_input", "B_input", "ptr"),
        ("const float* __restrict__ chunk_a", "chunk_a", "ptr"),
        ("const float* __restrict__ chunk_b", "chunk_b", "ptr"),
        (f"{o_ty}* __restrict__ Y_out", "Y_out", "ptr"),
        ("int32_t batch", "batch", "i32"),
        ("int32_t L", "L", "i32"),
        ("int32_t D", "D", "i32"),
        *ep_params,
    ]
    s2_sig = ",\n    ".join(p[0] for p in s2_params)
    s2_body = [
        f'extern "C" __global__ void {s2_name}(',
        f"    {s2_sig}) {{",
        *chunk_coord,
        f"    if (sp == {first_sp}) return;",
        "    float carry = 0.0f;",
        f"    {carry_loop} {{",
        "        const int64_t ck = (static_cast<int64_t>(b) * SPLITS + k) * D + d;",
        f"        carry = {_fma_expr('chunk_a[ck]', 'carry', 'chunk_b[ck]', fp_contract)};",
        "    }",
        "    float state = carry;",
        f"    {t_loop} {{",
        "        const int64_t idx = (static_cast<int64_t>(b) * L + t) * D + d;",
        f"        const float bv = {_load_expr('B_input[idx]', b_bf16)};",
        f"        const float av = {first_cond} ? 0.0f : {a_expr};",
        f"        state = {_fma_expr('av', 'state', 'bv', fp_contract)};",
        "        float out_val = state;",
        *ep_stmts,
        f"        Y_out[idx] = {_store_expr('out_val', o_bf16)};",
        "    }",
        "}",
    ]

    gain_tag = "scalar" if is_scalar_gain else "diag"
    base_feats = [f"c2_affine_scan:{direction}:{gain_tag}", f"splits={splits}", "zero_scratch_chunked"]
    helpers = [_NVRTC_TYPE_PRELUDE, *([_BF16_HELPERS] if (b_bf16 or o_bf16) else [])]
    stage1 = _build_jit_source(
        kernel_name=s1_name,
        helpers=helpers,
        body_lines=s1_body,
        program_kind=f"{prog.kind}_chunked_s1",
        monoid_kind="affine_scan",
        epilogue_ops=ep_ops,
        params=s1_params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[*base_feats, "stage1:zero_scratch_summary", *ep_feats],
        tile_config=(("splits", splits), ("num_warps", n_warps)),
        stage_role="c2_chunked_s1",
        output_param_names=("chunk_a", "chunk_b", "Y_out"),
        weight_param_names=(),
    )
    stage2 = _build_jit_source(
        kernel_name=s2_name,
        helpers=helpers,
        body_lines=s2_body,
        program_kind=f"{prog.kind}_chunked_s2",
        monoid_kind="affine_scan",
        epilogue_ops=ep_ops,
        params=s2_params,
        default_block=(threads, 1, 1),
        smem_bytes=0,
        features=[*base_feats, "stage2:zero_scratch_prefix_apply", *ep_feats],
        tile_config=(("splits", splits), ("num_warps", n_warps)),
        stage_role="c2_chunked_s2",
        output_param_names=("Y_out",),
        weight_param_names=(),
    )
    return stage1, stage2


def lower_chunked_c2_affine_scan_to_sm120_cuda(
    prog: TileMonoidProgram,
    *,
    splits: int | None = None,
    plan: ParetoTilePlan | None = None,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Lower a ``C2_AFFINE_SCAN`` program into a zero-scratch 2-stage chunked prefix scan."""
    eff_plan = plan if plan is not None else prog.selected_plan
    eff_splits = int(eff_plan.split_factor) if (splits is None and eff_plan is not None) else int(16 if splits is None else splits)
    if eff_splits < 2:
        raise ValueError(f"splits must be >= 2 for chunked C2 affine scan, got {eff_splits}")
    type_check_program(prog)
    mon_kind = str(prog.fold.monoid.combine_kind)
    if mon_kind != "affine_scan":
        raise ValueError(f"Expected affine_scan monoid, got {mon_kind!r}")
    eff_eps = _collect_effective_epilogues(prog, epilogue_ops)
    ep_tag = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    base_kname = _sanitize_ident(
        kernel_name or f"sm120_jit_c2_chunked_{prog.name}_sp{eff_splits}_{ep_tag}"
    )
    return _emit_zero_scratch_c2_affine_scan_kernels(prog, eff_splits, eff_eps, base_kname, plan=eff_plan)


def lower_split_reduction_to_sm120_cuda(
    prog: TileMonoidProgram,
    *,
    splits: int | None = None,
    plan: ParetoTilePlan | None = None,
    epilogue_ops: Sequence[Any] = (),
    kernel_name: str | None = None,
) -> tuple[Sm120JitKernelSource, Sm120JitKernelSource]:
    """Lower a ``TileMonoidProgram`` into a 2-stage split-reduction kernel pair ``(stage1, stage2)``."""
    eff_plan = plan if plan is not None else prog.selected_plan
    eff_splits = int(eff_plan.split_factor) if (splits is None and eff_plan is not None) else int(4 if splits is None else splits)
    if eff_splits < 1:
        raise ValueError(f"splits must be >= 1, got splits={eff_splits}")

    type_check_program(prog)
    eff_eps = _collect_effective_epilogues(prog, epilogue_ops)
    mon_kind = str(prog.fold.monoid.combine_kind).lower()
    ep_sig = "_".join(op.kind for op in eff_eps) if eff_eps else "id"
    base_kname = _sanitize_ident(
        kernel_name or f"sm120_jit_split{eff_splits}_{prog.name}_{mon_kind}_{ep_sig}"
    )

    if mon_kind == "online_lse":
        return _emit_split_c1_online_lse_kernels(prog, eff_splits, eff_eps, base_kname, plan=eff_plan)
    if mon_kind == "affine_scan":
        return _emit_split_c2_affine_scan_kernels(prog, eff_splits, eff_eps, base_kname, plan=eff_plan)
    raise ValueError(
        f"lower_split_reduction_to_sm120_cuda supports 'online_lse' and 'affine_scan', "
        f"got monoid={mon_kind!r} in program {prog.name!r}"
    )


# ---------------------------------------------------------------------------
# NVRTC + CUDA Driver API Runtime & SHA-256 JIT Cache (Delegated to sm120_nvrtc_runtime)
# ---------------------------------------------------------------------------


@dataclass
class Sm120CompiledKernel(Sm120CompiledKernelBase[Sm120JitKernelSource]):
    """Loaded SM120 JIT kernel handle bound to a CUDA driver module & function."""


class Sm120JitCache(Sm120NvrtcCacheBase[Sm120JitKernelSource, Sm120CompiledKernel]):
    """SHA-256 content-hashed in-memory and optional disk JIT cache for SM120 kernels."""

    _env_cache_dir_var = "SM120_JIT_CACHE_DIR"
    _program_name = "sm120_jit_kernel.cu"
    _nvcc_prefix = "sm120_jit_"
    _pass_smem_on_load = True
    _compiled_cls = Sm120CompiledKernel

    def compile_program(
        self,
        prog: TileMonoidProgram,
        *,
        plan: ParetoTilePlan | None = None,
        epilogue_ops: Sequence[Any] = (),
        kernel_name: str | None = None,
        transfer_node: TileTransferEdge | None = None,
        weight_codec: CodecExpr | None = None,
        kv_codec: CodecExpr | None = None,
        skip_fwht: bool = False,
        device: int = 0,
        arch: str | None = None,
    ) -> Sm120CompiledKernel:
        """End-to-end ``TileMonoidProgram -> SM120 CUDA -> PTX -> CUfunction``."""
        src = lower_tile_monoid_to_sm120_cuda(
            prog,
            plan=plan,
            epilogue_ops=epilogue_ops,
            kernel_name=kernel_name,
            transfer_node=transfer_node,
            weight_codec=weight_codec,
            kv_codec=kv_codec,
            skip_fwht=skip_fwht,
        )
        return self.get_or_compile(src, device=device, arch=arch)


_GLOBAL_JIT_CACHE: Sm120JitCache | None = None
_GLOBAL_JIT_LOCK = threading.Lock()


def get_default_sm120_jit_cache() -> Sm120JitCache:
    """Return process-wide default ``Sm120JitCache`` instance."""
    global _GLOBAL_JIT_CACHE
    with _GLOBAL_JIT_LOCK:
        if _GLOBAL_JIT_CACHE is None:
            _GLOBAL_JIT_CACHE = Sm120JitCache()
        return _GLOBAL_JIT_CACHE


__all__ = [
    "EpilogueOp",
    "ReduceNode",
    "Sm120CompiledKernel",
    "Sm120JitCache",
    "Sm120JitKernelSource",
    "TransferNode",
    "get_default_sm120_jit_cache",
    "lower_chunked_c2_affine_scan_to_sm120_cuda",
    "lower_split_reduction_to_sm120_cuda",
    "lower_tile_monoid_to_sm120_cuda",
    "normalize_epilogue_ops",
]
