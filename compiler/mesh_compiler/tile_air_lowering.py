# SPDX-License-Identifier: Apache-2.0
"""Unified IR-driven ``TileMonoidProgram x TileOpExpr -> Apple M5 Max AIR -> .metallib`` compiler.

Recursively lowers the 4 orthogonal TileMonoidIR primitives:
  1. ``ContractNode``: polymorphic BF16/FP32 bilinear contraction with FP32 accumulation
  2. ``MapCoordNode``: symbolic ``AffineGuard`` (causal/window/bounds) & coordinate maps
  3. ``MonoidFoldNode`` (ReduceNode): parameterized associative folds across all 3 algebraic classes:
       - ``ALG_C0_COMM`` (``sum``)
       - ``ALG_C1_LIFTED`` (``online_lse``, ``welford``, ``online_softmax``)
       - ``ALG_C2_INTERVAL`` (``affine_scan`` fwd/rev scalar/diag, ``matrix_scan`` dense/Compact-WY)
  4. Transfer / Epilogue (``TileOpExpr``, ``EpilogueNode``, ``TileTransferEdge``):
     composable fused epilogues (scale, bias, residual, softcap, SiLU/GELU/ReLU/tanh),
     in-register FWHT64 orthogonal transform via ``_emit_fwht64_ssa``, and sound
     ``SKIP_FWHT`` homomorphic basis elision.

Reuses ``air_emitter.py``'s ``AirModuleBuilder``, ``compile_air_metallib``,
``_emit_fwht64_ssa``, ``_emit_scalar_epilogue_f32``, and ``AirCapability`` without
any family-specific monolithic string emitters or ``numpy`` dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
import re
from typing import Any

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _effective_rad_walsh_mask,
    _emit_air_pub_epilogue_ir,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    _emit_scalar_epilogue_f32,
    _f32_llvm_hex,
    compile_air_metallib,
)
from .air_target import AirCapability, resolve_air_capability
from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL
from .basis_gauge_types import type_check_program
from .codec_algebra import CodecExpr
from .codec_micro_ir import (
    BufferSpec,
    CodecMicroProgram,
    emit_codec_air_ssa,
    lower_codec_expr,
)
from .contract_ir import EpilogueSpec, TensorAtom
from .hardware_model import NODE_REGISTRY, HwOperand, NodeArch
from .tile_monoid_ir import (
    AffineGuard,
    AppleAirTileBackend,
    ContractNode,
    LayoutMorphism,
    MapCoordNode,
    MonoidFoldNode,
    MonoidSpec,
    OrthoTransformKind,
    SplitReductionPlan,
    TileMonoidProgram,
    TileOpExpr,
    derive_row_reduce_xor_masks_from_morphism,
)
from .vreg_verifier import KernelLaunchContract

# Finite sentinel used inside fast-math AIR kernels so (-inf) - (-inf) can never produce NaN.
_NEG_SENTINEL_F32 = _f32_llvm_hex(-1.0e30)
_NEG_EMPTY_THRESH_F32 = _f32_llvm_hex(-1.0e29)
_EPS_SAFE_F32 = _f32_llvm_hex(1.0e-30)
_NEG_INF_I32_BITS = -8388608  # 0xFF800000 as signed i32
_E2M1_TABLE_U32 = 0xC8643210  # Packed 2x magnitudes {0,1,2,3,4,6,8,12} -> *0.5 = {0,0.5,1,1.5,2,3,4,6}
_F32_ZERO = "0.000000e+00"
_F32_ONE = "1.000000e+00"


# ---------------------------------------------------------------------------
# 1. Public Report Dataclass & Epilogue / Basis Plan Extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TileAirLoweringReport:
    """Structured lowering & compilation report for one lowered ``TileMonoidProgram``."""

    kernel_name: str
    monoid_kind: str
    alg_class: int
    has_contract: bool
    has_fwht64: bool
    skip_fwht: bool
    ir_lines: int
    metallib_bytes: int
    max_wg_size: int = 32
    arg_schema: tuple[tuple[str, str, str], ...] = ()
    weight_codec_bpe: float | None = None
    kv_codec_bpe: float | None = None
    uses_simdgroup_matrix: bool = False
    tile_m: int = 0
    tile_n: int = 0
    indirect_mode: str = ""
    is_dual_view_kv: bool = False
    num_strata: int = 1
    launch_contract: KernelLaunchContract | None = None

    def __post_init__(self) -> None:
        if self.launch_contract is None:
            wg = max(1, int(self.max_wg_size))
            object.__setattr__(
                self,
                "launch_contract",
                KernelLaunchContract(
                    kernel_name=self.kernel_name,
                    required_block_dim=(wg, 1, 1),
                    min_smem_bytes=0,
                    min_ptr_align_bytes=16,
                ),
            )

    split_stage: int = 0
    row_reduce_xor_masks: tuple[int, ...] = ()
    sram_swizzle_bits: int = 0


@dataclass(frozen=True)
class _FusedEpiloguePlan:
    scale: float = 1.0
    beta: float = 0.0
    softcap: float = 0.0
    act: str = ""
    has_bias: bool = False
    has_residual: bool = False
    has_fwht64: bool = False
    skip_fwht: bool = False
    walsh_row: int = 0
    rad_sign_mask: int = 0
    direct_ring_publish: bool = False

    @property
    def emit_fwht64(self) -> bool:
        return self.has_fwht64 and not self.skip_fwht


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip()) or "tile_kernel"
    return ("k_" + cleaned) if cleaned[0].isdigit() else cleaned


def _atom_llvm_ty(atom: TensorAtom) -> tuple[str, str, int]:
    """Return ``(llvm_ty, air_dyn_ty, align_bytes)`` for a ``TensorAtom``."""
    if atom == TensorAtom.FP32:
        return "float", "float", 4
    if atom in (
        TensorAtom.ZERO,
        TensorAtom.STREAM_LUT_I8,
        TensorAtom.INT8_SYM,
        TensorAtom.INT4_SYM,
        TensorAtom.FP8_E4M3,
        TensorAtom.NVFP4_E2M1,
    ):
        return "i8", "i8", 1
    return "bfloat", "bfloat", 2


_AIR_TG_LUT_BUDGET_BYTES = 1024
_AIR_CODEC_UNOFFSET_ROLES = frozenset({"global_scale", "lut", "codebook", "rans_lut"})
_AIR_CODEC_LUT_PRELOAD_ROLES = frozenset({"lut", "codebook"})
_AIR_CLAMP_S_I32_RE = re.compile(
    r"^(\s*)(%[A-Za-z0-9_]+)\s*=\s*call\s+i32\s+@air\.clamp\.s\.i32\(\s*i32\s+([^,]+),\s*i32\s+([^,]+),\s*i32\s+([^)]+)\s*\)\s*$"
)


def _air_codec_buf_info(spec: BufferSpec) -> tuple[str, str, int, str | None]:
    """Map ``BufferSpec.dtype`` to ``(air_dyn_ty, llvm_ir_ty, elem_bytes, bitcast_to_ty)``."""
    table: dict[str, tuple[str, str, int, str | None]] = {
        "u8": ("u8", "i8", 1, None),
        "i8": ("i8", "i8", 1, None),
        "f16": ("half", "half", 2, None),
        "f32": ("float", "float", 4, None),
        "u32": ("i32", "i32", 4, None),
        "i32": ("i32", "i32", 4, None),
        "u32_scalar": ("i32", "i32", 4, None),
        "u16": ("half", "half", 2, "i16"),
        "i16": ("half", "half", 2, "i16"),
        "bf16": ("bfloat", "bfloat", 2, "i16"),
    }
    if spec.dtype not in table:
        raise ValueError(f"Unsupported CodecMicroIR BufferSpec dtype for AIR: {spec.dtype!r}")
    return table[spec.dtype]


def _codec_air_dyn_args(micro: CodecMicroProgram, arg_prefix: str) -> list[tuple[str, str, str]]:
    """Derive AIR ``dyn_args`` buffer entries directly from ``CodecMicroProgram.inputs``."""
    return [("buf_r", _air_codec_buf_info(s)[0], f"{arg_prefix}{s.name}") for s in micro.inputs]


def _unpack_3d_strides(layout: LayoutMorphism | None, d0: int, d1: int, d2: int) -> tuple[int, int, int]:
    if layout is None:
        return d0, d1, d2
    st = layout.strides
    return (st[-3] if len(st) >= 3 else d0, st[-2] if len(st) >= 2 else d1, st[-1])


def _resolve_ab_strides(
    prog: TileMonoidProgram, cn: ContractNode, M: int, N: int, K: int
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Resolve ``(sa_b, sa_m, sa_k), (sb_b, sb_n, sb_k)`` honoring ``trans_a``/``trans_b`` & layouts."""
    meta = dict(prog.metadata)
    ta, tb = bool(meta.get("trans_a", False)), bool(meta.get("trans_b", True))
    la = cn.lhs.layout or (prog.inputs[0].layout if prog.inputs else None)
    lb = cn.rhs.layout or (prog.inputs[1].layout if len(prog.inputs) > 1 else None)
    sa = _unpack_3d_strides(la, M * K, 1 if ta else K, M if ta else 1)
    sb = _unpack_3d_strides(lb, N * K, K if tb else 1, 1 if tb else N)
    if ta and M > 1 and K > 1 and sa[1] == K and sa[2] == 1:
        sa = (sa[0], 1, M)
    if (not tb) and N > 1 and K > 1 and sb[1] == K and sb[2] == 1:
        sb = (sb[0], 1, N)
    return sa, sb


def _layout_offset_elems(layout: LayoutMorphism | None) -> int:
    if layout is None:
        return 0
    return int(layout.offset_bytes) // max(1, int(layout.elem_bytes))


def _out_atom(prog: TileMonoidProgram, default: TensorAtom = TensorAtom.BF16) -> TensorAtom:
    return prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else default


def _save_lse_flag(prog: TileMonoidProgram) -> bool:
    return bool(dict(prog.epilogue.params).get("save_lse", dict(prog.metadata).get("save_lse", False)))


def _c0_epilogue_dyn_args(
    base_args: Sequence[tuple[str, str, str]],
    plan: _FusedEpiloguePlan,
    o_dty: str,
    tail_args: Sequence[tuple[str, str, str]],
) -> tuple[tuple[str, str, str], ...]:
    out = list(base_args)
    if plan.direct_ring_publish:
        out = [(("buf_rw", aty, anm) if (ak == "buf_w" and anm in ("O", "Y")) else (ak, aty, anm)) for ak, aty, anm in out]
    if plan.has_bias:
        out.append(("buf_r", "float", "BIAS"))
    if plan.has_residual:
        out.append(("buf_r", o_dty, "RES"))
    if plan.direct_ring_publish:
        out.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
    out.extend(tail_args)
    return tuple(out)


def _find_nodes(fold: MonoidFoldNode) -> tuple[list[ContractNode], list[MapCoordNode]]:
    contracts = [nd for nd in fold.body if isinstance(nd, ContractNode)]
    maps = [nd for nd in fold.body if isinstance(nd, MapCoordNode)]
    return contracts, maps


def _log2_pow2(val: int) -> int:
    if val <= 0 or (val & (val - 1)) != 0:
        raise ValueError(f"Expected positive power of 2, got {val}")
    return val.bit_length() - 1


def _monoid_is_had64_homomorphic(monoid: MonoidSpec) -> bool:
    """Exact algebraic soundness predicate for ``H(a*x + b) = a*H(x) + H(b)``."""
    mk = monoid.combine_kind
    if mk in ("sum", "online_softmax", "online_lse"):
        return True
    if mk == "affine_scan":
        return bool(monoid.is_block_scalar_gain)
    return False


def _extract_epilogue_plan(
    prog: TileMonoidProgram,
    epilogue_expr: TileOpExpr | None,
) -> _FusedEpiloguePlan:
    """Extract composable epilogue, FWHT64, and ``SKIP_FWHT`` flags from IR + ``TileOpExpr``."""
    ep_params = dict(prog.epilogue.params)
    meta = dict(prog.metadata)

    scale = float(ep_params.get("alpha", ep_params.get("scale", 1.0)))
    beta = float(ep_params.get("beta", 0.0))
    softcap = float(ep_params.get("softcap", meta.get("softcap", 0.0)))
    act = str(ep_params.get("act", "") or "")
    has_bias = bool(ep_params.get("has_bias", meta.get("has_bias", False)))
    has_residual = bool(ep_params.get("has_residual", meta.get("has_accum", False)) or beta != 0.0)
    has_fwht64 = any(
        st.basis == "fwht64"
        for t in (*prog.inputs, *((prog.epilogue.out_type,) if prog.epilogue.out_type is not None else ()))
        for st in t.domain.strata
    )
    skip_fwht = bool(meta.get("skip_fwht", False))
    walsh_row = int(meta.get("walsh_row", 0)) & 63
    rad_sign_mask = int(meta.get("rad_sign_mask", 0) or 0) & ((1 << 64) - 1)

    if prog.fabric_schedule is not None:
        for edge in getattr(prog.fabric_schedule, "edges", ()):
            if edge.wire_codec.basis == "fwht64":
                has_fwht64 = True
            if edge.skip_encode_fwht or edge.skip_decode_fwht:
                skip_fwht = True

    if epilogue_expr is not None:
        for st in epilogue_expr.stages():
            pd = st.param_dict()
            op = st.op.lower()
            if op == "ortho":
                if str(pd.get("kind", "")).lower() == OrthoTransformKind.FWHT64.value:
                    has_fwht64 = True
                    walsh_row = int(pd.get("walsh_row", walsh_row)) & 63
                if pd.get("skip_fwht", False):
                    skip_fwht = True
            elif op in ("wire_encode", "wire_decode"):
                codec = str(pd.get("codec", "")).lower()
                if "had" in codec or "fwht" in codec:
                    has_fwht64 = True
                if bool(pd.get("skip_fwht", False)):
                    skip_fwht = True
            elif op == "skip_fwht":
                has_fwht64 = True
                skip_fwht = bool(pd.get("skip_fwht", True))
            elif op == "scale":
                scale *= float(pd.get("scale", pd.get("alpha", pd.get("value", 1.0))))
            elif op == "softcap":
                softcap = float(pd.get("softcap", pd.get("cap", pd.get("value", softcap))))
            elif op in ("act", "activation"):
                act = str(pd.get("act", pd.get("kind", act)) or "")
            elif op in ("silu", "gelu", "relu", "tanh"):
                act = op
            elif op in ("bias", "add_bias"):
                has_bias = True
            elif op in ("residual", "add_residual", "residual_add"):
                has_residual = True
                if "beta" in pd:
                    beta = float(pd["beta"])
            elif op == "row_op":
                if bool(pd.get("has_residual", False)):
                    has_residual = True
            elif op == "monoid_fold":
                if str(pd.get("basis", "")).lower() == "had64":
                    has_fwht64 = True
                    skip_fwht = True
            if "softcap" in pd and op != "softcap":
                softcap = float(pd["softcap"])
            if "act" in pd and op not in ("act", "activation"):
                act = str(pd["act"] or "")
            if "skip_fwht" in pd and bool(pd["skip_fwht"]):
                has_fwht64 = True
                skip_fwht = True

    if has_residual and beta == 0.0:
        beta = 1.0
    if skip_fwht and not _monoid_is_had64_homomorphic(prog.monoid):
        skip_fwht = False

    direct_ring = bool(meta.get("direct_ring_publish", False) or str(meta.get("publish_mode", "")).upper() == "DIRECT_RING")
    return _FusedEpiloguePlan(
        scale=scale,
        beta=beta,
        softcap=softcap,
        act=act,
        has_bias=has_bias,
        has_residual=has_residual,
        has_fwht64=has_fwht64,
        skip_fwht=skip_fwht,
        walsh_row=walsh_row,
        rad_sign_mask=rad_sign_mask,
        direct_ring_publish=direct_ring,
    )


# ---------------------------------------------------------------------------
# 2. Composable AIR SSA Function & Structured Control-Flow Builder
# ---------------------------------------------------------------------------


class _AirFuncEmitter:
    """Composable AIR SSA IR builder with automatic naming, structured loops/ifs, and SG8x8 ops."""

    def __init__(self, kernel_name: str) -> None:
        self.kernel_name = kernel_name
        self._id = 0
        self.globals: list[str] = []
        self.lines: list[str] = []
        self.cur_block: str = "entry"

    def ssa(self, pfx: str = "v") -> str:
        self._id += 1
        return f"%{pfx}_{self._id}"

    def lbl(self, pfx: str = "bb") -> str:
        self._id += 1
        return f"{pfx}_{self._id}"

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def emit_block(self, raw_ir: str) -> None:
        if raw_ir:
            for ln in raw_ir.splitlines():
                if ln.strip():
                    self.lines.append(ln)

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")
        self.cur_block = name

    def br(self, target: str) -> None:
        self.emit(f"  br label %{target}")

    def cbr(self, cond: str, t_lbl: str, f_lbl: str) -> None:
        self.emit(f"  br i1 {cond}, label %{t_lbl}, label %{f_lbl}")

    def barrier(self) -> None:
        self.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    def op(self, pfx: str, expr: str) -> str:
        v = self.ssa(pfx)
        self.emit(f"  {v} = {expr}")
        return v

    # -- Integer / 64-bit indexing helpers --
    def i32_add(self, a: str, b: str | int, pfx: str = "ia", flags: str = "nuw ") -> str:
        return self.op(pfx, f"add {flags}i32 {a}, {b}")

    def i32_sub(self, a: str | int, b: str | int, pfx: str = "is", flags: str = "nuw ") -> str:
        return self.op(pfx, f"sub {flags}i32 {a}, {b}")

    def i32_mul(self, a: str, b: str | int, pfx: str = "im", flags: str = "nuw ") -> str:
        return self.op(pfx, f"mul {flags}i32 {a}, {b}")

    def i32_shl(self, a: str, sh: int | str, pfx: str = "sh", flags: str = "nuw ") -> str:
        return self.op(pfx, f"shl {flags}i32 {a}, {sh}")

    def i32_lshr(self, a: str, sh: int | str, pfx: str = "sr") -> str:
        return self.op(pfx, f"lshr i32 {a}, {sh}")

    def i32_and(self, a: str, b: str | int, pfx: str = "an") -> str:
        return self.op(pfx, f"and i32 {a}, {b}")

    def i32_or(self, a: str, b: str | int, pfx: str = "or") -> str:
        return self.op(pfx, f"or i32 {a}, {b}")

    def i32_cmp(self, pred: str, a: str, b: str | int, pfx: str = "ic") -> str:
        return self.op(pfx, f"icmp {pred} i32 {a}, {b}")

    def i32_sel(self, cond: str, t_val: str | int, f_val: str | int, pfx: str = "isl") -> str:
        return self.op(pfx, f"select i1 {cond}, i32 {t_val}, i32 {f_val}")

    def i1_and(self, a: str, b: str, pfx: str = "ba") -> str:
        if a == "true":
            return b
        if b == "true":
            return a
        return self.op(pfx, f"and i1 {a}, {b}")

    def zext32(self, v: str, pfx: str = "z64") -> str:
        return self.op(pfx, f"zext i32 {v} to i64")

    def i64_add(self, a: str, b: str | int, pfx: str = "a64") -> str:
        return self.op(pfx, f"add nuw i64 {a}, {b}")

    def i64_mul(self, a: str, b: str | int, pfx: str = "m64") -> str:
        return self.op(pfx, f"mul nuw i64 {a}, {b}")

    def i64_offset(self, base64: str, idx_i32: str, stride: int = 1, pfx: str = "io") -> str:
        v64 = self.zext32(idx_i32, f"{pfx}_z")
        off = v64 if stride == 1 else self.i64_mul(v64, int(stride), f"{pfx}_m")
        return off if base64 == "0" else self.i64_add(base64, off, f"{pfx}_a")

    def i64_add_const(self, base64: str, offset: int, pfx: str = "oc") -> str:
        if offset == 0:
            return base64
        if base64 == "0":
            return str(int(offset))
        return self.i64_add(base64, int(offset), pfx)

    # -- Float & AIR intrinsic helpers --
    def f32_add(self, a: str, b: str, pfx: str = "fa", fast: bool = True) -> str:
        return self.op(pfx, f"fadd {'fast ' if fast else ''}float {a}, {b}")

    def f32_sub(self, a: str, b: str, pfx: str = "fs", fast: bool = True) -> str:
        return self.op(pfx, f"fsub {'fast ' if fast else ''}float {a}, {b}")

    def f32_mul(self, a: str, b: str, pfx: str = "fm", fast: bool = True) -> str:
        return self.op(pfx, f"fmul {'fast ' if fast else ''}float {a}, {b}")

    def f32_div(self, a: str, b: str, pfx: str = "fd") -> str:
        return self.op(pfx, f"fdiv fast float {a}, {b}")

    def f32_neg(self, a: str, pfx: str = "fn") -> str:
        return self.op(pfx, f"fneg fast float {a}")

    def f32_cmp(self, pred: str, a: str, b: str, pfx: str = "fc") -> str:
        return self.op(pfx, f"fcmp {pred} float {a}, {b}")

    def f32_sel(self, cond: str, t_val: str, f_val: str, pfx: str = "fsl") -> str:
        return self.op(pfx, f"select i1 {cond}, float {t_val}, float {f_val}")

    def f32_fma(self, acc: str, a: str, b: str, pfx: str = "fma") -> str:
        prod = self.f32_mul(a, b, f"{pfx}_p")
        return self.f32_add(acc, prod, f"{pfx}_s")

    def air_f32(self, fn: str, arg: str, *, attr: str = "#11", pfx: str = "af") -> str:
        return self.op(pfx, f"call fast float @air.{fn}.f32(float {arg}) {attr}")

    def air_fmax(self, a: str, b: str, pfx: str = "fmx") -> str:
        return self.op(pfx, f"call fast float @air.fast_fmax.f32(float {a}, float {b}) #11")

    def f32_max(self, a: str, b: str, pfx: str = "fmx") -> str:
        return self.air_fmax(a, b, pfx)

    def air_shfl_xor(self, val: str, mask: int, pfx: str = "sx") -> str:
        return self.op(pfx, f"call fast float @air.simd_shuffle_xor.f32(float {val}, i16 {mask}) #15")

    # -- Memory helpers (global, alloca, TG) --
    def add_tg_array(self, suffix: str, count: int, ty: str = "float") -> str:
        sym = f"@tg_{self.kernel_name}_{suffix}"
        self.globals.append(
            f"{sym} = internal unnamed_addr addrspace(3) global [{count} x {ty}] undef, align 16"
        )
        return sym

    def alloc_tg(self, suffix: str, count: int, ty: str = "float", align: int = 16) -> str:
        sym = f"@tg_{self.kernel_name}_{suffix}"
        self.globals.append(
            f"{sym} = internal unnamed_addr addrspace(3) global [{count} x {ty}] undef, align {align}"
        )
        return sym

    def tg_gep(self, sym: str, count: int, ty: str, idx64: str | int, pfx: str = "tgp") -> str:
        return self.op(
            pfx,
            f"getelementptr inbounds [{count} x {ty}], [{count} x {ty}] addrspace(3)* {sym}, i64 0, i64 {idx64}",
        )

    def tg_load_f32(self, sym: str, count: int, idx64: str | int, pfx: str = "tgl") -> str:
        ptr = self.tg_gep(sym, count, "float", idx64, f"{pfx}_p")
        return self.op(pfx, f"load float, float addrspace(3)* {ptr}, align 4")

    def tg_store_f32(self, sym: str, count: int, idx64: str | int, val: str, pfx: str = "tgs") -> None:
        ptr = self.tg_gep(sym, count, "float", idx64, f"{pfx}_p")
        self.emit(f"  store float {val}, float addrspace(3)* {ptr}, align 4")

    def alloca_f32(self, init: str = _F32_ZERO, pfx: str = "slot") -> str:
        al = self.op(pfx, "alloca float, align 4")
        self.emit(f"  store float {init}, float* {al}, align 4")
        return al

    def alloc_f32_slots(self, count: int, pfx: str = "o_reg") -> list[str]:
        return [self.alloca_f32(_F32_ZERO, f"{pfx}_{i}") for i in range(count)]

    def load_slot(self, slot: str, pfx: str = "sl") -> str:
        return self.op(pfx, f"load float, float* {slot}, align 4")

    def store_slot(self, slot: str, val: str) -> None:
        self.emit(f"  store float {val}, float* {slot}, align 4")

    def load_g_i32(self, buf: str, idx64: str, pfx: str = "li") -> str:
        ptr = self.op(f"{pfx}_p", f"getelementptr inbounds i32, i32 addrspace(1)* {buf}, i64 {idx64}")
        return self.op(pfx, f"load i32, i32 addrspace(1)* {ptr}, align 4")

    def load_g_u8(self, buf: str, idx64: str, pfx: str = "lb") -> str:
        ptr = self.op(f"{pfx}_p", f"getelementptr inbounds i8, i8 addrspace(1)* {buf}, i64 {idx64}")
        return self.op(pfx, f"load i8, i8 addrspace(1)* {ptr}, align 1")

    def load_elem_f32(self, buf: str, idx64: str, atom: TensorAtom, pfx: str = "ld") -> str:
        lty, _, al = _atom_llvm_ty(atom)
        ptr = self.op(f"{pfx}_p", f"getelementptr inbounds {lty}, {lty} addrspace(1)* {buf}, i64 {idx64}")
        raw = self.op(f"{pfx}_r", f"load {lty}, {lty} addrspace(1)* {ptr}, align {al}")
        if atom == TensorAtom.FP32:
            return raw
        if atom == TensorAtom.FP8_E4M3:
            return _emit_e4m3_decode_f32(self, self.op(f"{pfx}_z", f"zext i8 {raw} to i32"), f"{pfx}_e4")
        if lty == "i8":
            return self.op(f"{pfx}_f", f"sitofp i8 {raw} to float")
        return self.op(f"{pfx}_f", f"fpext bfloat {raw} to float")

    def store_elem_f32(self, buf: str, idx64: str, val_f32: str, atom: TensorAtom, pfx: str = "st", *, coherent: bool = False) -> None:
        lty, _, al = _atom_llvm_ty(atom)
        ptr = self.op(f"{pfx}_p", f"getelementptr inbounds {lty}, {lty} addrspace(1)* {buf}, i64 {idx64}")
        if atom == TensorAtom.FP32:
            if coherent:
                pi = self.op(f"{pfx}_pi", f"bitcast float addrspace(1)* {ptr} to i32 addrspace(1)*")
                vi = self.op(f"{pfx}_vi", f"bitcast float {val_f32} to i32")
                self.emit(f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 {vi}, i32 addrspace(1)* noundef align 4 {pi}) #9")
            else:
                self.emit(f"  store float {val_f32}, float addrspace(1)* {ptr}, align 4")
        elif atom == TensorAtom.FP8_E4M3:
            b = self.op(f"{pfx}_b", f"bitcast float {self.op(f'{pfx}_cl', f'call fast float @air.fast_clamp.f32(float {val_f32}, float {_f32_llvm_hex(-448.0)}, float {_f32_llvm_hex(448.0)}) #11')} to i32")
            sgn, er, mn = self.i32_and(self.i32_lshr(b, 24, f"{pfx}_sr"), 128, f"{pfx}_sg"), self.i32_and(self.i32_lshr(b, 23, f"{pfx}_er0"), 255, f"{pfx}_er"), self.i32_and(self.i32_lshr(b, 20, f"{pfx}_mn0"), 7, f"{pfx}_mn")
            ea = self.i32_sub(er, 120, f"{pfx}_ea", flags="")
            ec = self.i32_sel(self.i32_cmp("ugt", ea, 15, f"{pfx}_ug"), 15, ea, f"{pfx}_ec")
            nb = self.i32_sel(self.i32_cmp("ult", er, 121, f"{pfx}_ul"), 0, self.i32_or(self.i32_shl(ec, 3, f"{pfx}_es", flags=""), mn, f"{pfx}_nb"), f"{pfx}_bd")
            b8 = self.op(f"{pfx}_t", f"trunc i32 {self.i32_or(sgn, nb, f'{pfx}_o')} to i8")
            self.emit(f"  store i8 {b8}, i8 addrspace(1)* {ptr}, align 1")
        elif lty == "i8":
            rn = self.air_f32("fast_rint", self.op(f"{pfx}_cl", f"call fast float @air.fast_clamp.f32(float {val_f32}, float -1.270000e+02, float 1.270000e+02) #11"), pfx=f"{pfx}_rn")
            self.emit(f"  store i8 {self.op(f'{pfx}_q', f'call i8 @air.convert.s.i8.f.f32(float {rn}) #11')}, i8 addrspace(1)* {ptr}, align 1")
        else:
            bf = self.op(f"{pfx}_bf", f"fptrunc float {val_f32} to bfloat")
            if coherent:
                pi = self.op(f"{pfx}_pi", f"bitcast bfloat addrspace(1)* {ptr} to i16 addrspace(1)*")
                vi = self.op(f"{pfx}_vi", f"bitcast bfloat {bf} to i16")
                self.emit(f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 {vi}, i16 addrspace(1)* noundef align 2 {pi}) #9")
            else:
                self.emit(f"  store bfloat {bf}, bfloat addrspace(1)* {ptr}, align {al}")

    def linear_offset_i64(self, terms: Sequence[tuple[str, int]], pfx: str = "off") -> str:
        """Compute ``sum(var_i * stride_i)`` in i64, skipping zero strides."""
        acc: str | None = None
        for idx_i, (var, stride) in enumerate(terms):
            if stride == 0 or var == "0":
                continue
            v64 = var if var.endswith("_i64_val") else self.zext32(var, f"{pfx}_z{idx_i}")
            term = v64 if stride == 1 else self.i64_mul(v64, int(stride), f"{pfx}_m{idx_i}")
            acc = term if acc is None else self.i64_add(acc, term, f"{pfx}_a{idx_i}")
        return acc if acc is not None else "0"

    def layout_offset_i64(
        self,
        layout: LayoutMorphism,
        coord_vars: Sequence[str],
        pfx: str = "loff",
    ) -> str:
        """Compute exact element offset from a ``LayoutMorphism`` (including ``offset_bytes``)."""
        lin = self.linear_offset_i64(list(zip(coord_vars, layout.strides)), pfx)
        return self.i64_add_const(lin, _layout_offset_elems(layout), f"{pfx}_b")

    # -- Structured control flow builders --
    def extract_group_and_guard(
        self,
        dim: int,
        specs: Sequence[tuple[str, int | None]],
        *,
        do_pfx: str = "do_work",
    ) -> str:
        """Extract ``<dim x i32> %group`` lanes, guard specified bounds, enter ``do_lbl``, return ``ret_blk``."""
        cond: str = "true"
        for lane_i, (name, limit) in enumerate(specs):
            self.emit(f"  %{name} = extractelement <{dim} x i32> %group, i64 {lane_i}")
            if limit is not None:
                ok = self.i32_cmp("ult", f"%{name}", int(limit), f"{name}_ok")
                cond = self.i1_and(cond, ok, "g_ok")
        do_lbl = self.lbl(do_pfx)
        ret_blk = self.lbl("ret")
        if cond == "true":
            self.br(do_lbl)
        else:
            self.cbr(cond, do_lbl, ret_blk)
        self.label(do_lbl)
        return ret_blk

    def emit_if(
        self,
        cond: str,
        then_fn: Callable[[], None],
        else_fn: Callable[[], None] | None = None,
        *,
        pfx: str = "if",
        done_lbl: str | None = None,
    ) -> None:
        if cond == "true":
            then_fn()
            if done_lbl is not None:
                self.br(done_lbl)
            return
        t_b = self.lbl(f"{pfx}_t")
        dn_b = done_lbl or self.lbl(f"{pfx}_dn")
        if else_fn is None:
            self.cbr(cond, t_b, dn_b)
            self.label(t_b)
            then_fn()
            self.br(dn_b)
        else:
            f_b = self.lbl(f"{pfx}_f")
            self.cbr(cond, t_b, f_b)
            self.label(t_b)
            then_fn()
            self.br(dn_b)
            self.label(f_b)
            else_fn()
            self.br(dn_b)
        if done_lbl is None:
            self.label(dn_b)

    def emit_if_vals(
        self,
        cond: str,
        then_fn: Callable[[], Sequence[str]],
        defaults: Sequence[tuple[str, str]],
        *,
        pfx: str = "ifv",
    ) -> tuple[str, ...]:
        if cond == "true":
            return tuple(then_fn())
        do_b = self.lbl(f"{pfx}_do")
        mg_b = self.lbl(f"{pfx}_mg")
        skip_pred = self.cur_block
        self.cbr(cond, do_b, mg_b)
        self.label(do_b)
        vals = tuple(then_fn())
        then_pred = self.cur_block
        self.br(mg_b)
        self.label(mg_b)
        return tuple(
            self.op(f"{pfx}_p{i}", f"phi {ty} [ {dval}, %{skip_pred} ], [ {val}, %{then_pred} ]")
            for i, ((ty, dval), val) in enumerate(zip(defaults, vals))
        )

    def emit_if_val(
        self,
        cond: str,
        then_fn: Callable[[], str],
        default_val: str = _F32_ZERO,
        ty: str = "float",
        *,
        pfx: str = "ifv",
    ) -> str:
        return self.emit_if_vals(cond, lambda: (then_fn(),), ((ty, default_val),), pfx=pfx)[0]

    def emit_for_loop(
        self,
        start: str | int,
        end: str | int,
        step: int,
        body_fn: Callable[[str, tuple[str, ...]], Sequence[str] | None],
        *,
        carried: Sequence[tuple[str, str, str]] = (),
        pfx: str = "lp",
        done_lbl: str | None = None,
    ) -> tuple[str, ...]:
        """Emit a structured ``for (i = start; i < end; i += step)`` loop with patched PHIs."""
        hdr = self.lbl(f"{pfx}_hdr")
        body = self.lbl(f"{pfx}_body")
        done = done_lbl or self.lbl(f"{pfx}_done")
        pred = self.cur_block
        self.br(hdr)
        self.label(hdr)
        i_phi = self.ssa(f"{pfx}_i")
        i_nxt = self.ssa(f"{pfx}_in")
        i_phi_lidx = len(self.lines)
        self.emit("")
        c_phis: list[str] = []
        c_phi_lidxs: list[int] = []
        for cpfx, _, _ in carried:
            c_phis.append(self.ssa(f"{pfx}_{cpfx}"))
            c_phi_lidxs.append(len(self.lines))
            self.emit("")
        cond = self.i32_cmp("ult", i_phi, end, f"{pfx}_ok")
        self.cbr(cond, body, done)
        self.label(body)
        nxt_vals = body_fn(i_phi, tuple(c_phis))
        if carried:
            assert nxt_vals is not None and len(nxt_vals) == len(carried)
        self.emit(f"  {i_nxt} = add nuw i32 {i_phi}, {int(step)}")
        latch_blk = self.cur_block
        self.br(hdr)
        self.lines[i_phi_lidx] = f"  {i_phi} = phi i32 [ {start}, %{pred} ], [ {i_nxt}, %{latch_blk} ]"
        for idx_k, ((_, cty, cinit), cp, lidx) in enumerate(zip(carried, c_phis, c_phi_lidxs)):
            assert nxt_vals is not None
            self.lines[lidx] = f"  {cp} = phi {cty} [ {cinit}, %{pred} ], [ {nxt_vals[idx_k]}, %{latch_blk} ]"
        if done_lbl is None:
            self.label(done)
        return tuple(c_phis)

    # -- Hardware simdgroup_matrix_8x8 intrinsic helpers --
    def sg8x8_init_zero(self, pfx: str = "m0") -> str:
        return self.op(
            pfx,
            "tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00) #15",
        )

    def sg8x8_load_tg(
        self,
        sym: str,
        elems: int,
        off64: str | int,
        ld: int,
        *,
        transposed: bool = False,
        pfx: str = "ml",
    ) -> str:
        ptr = self.tg_gep(sym, elems, "bfloat", off64, f"{pfx}_p")
        if transposed:
            dims, strides = f"<i64 8, i64 {ld}>", f"<i64 {ld}, i64 1>"
        else:
            dims, strides = f"<i64 {ld}, i64 8>", f"<i64 1, i64 {ld}>"
        return self.op(
            pfx,
            f"tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p3bf16("
            f"bfloat addrspace(3)* nocapture readonly {ptr}, <2 x i64> {dims}, <2 x i64> {strides}, "
            f"<2 x i64> zeroinitializer) #17",
        )

    def sg8x8_mma(self, ma: str, mb: str, acc: str, pfx: str = "mma") -> str:
        return self.op(
            pfx,
            f"tail call fast <64 x float> "
            f"@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32("
            f"<64 x bfloat> {ma}, <64 x bfloat> {mb}, <64 x float> {acc}) #15",
        )

    def sg8x8_store_tg(self, mat: str, ptr_f32_p3: str) -> None:
        self.emit(
            f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32("
            f"<64 x float> {mat}, float addrspace(3)* nocapture writeonly {ptr_f32_p3}, "
            f"<2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #18"
        )

    def sg8x8_store_dev_bf16(self, mat_bf: str, ptr_bf_p1: str, ld: int) -> None:
        self.emit(
            f"  tail call void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16("
            f"<64 x bfloat> {mat_bf}, bfloat addrspace(1)* nocapture writeonly {ptr_bf_p1}, "
            f"<2 x i64> <i64 {ld}, i64 8>, <2 x i64> <i64 1, i64 {ld}>, <2 x i64> zeroinitializer) #18"
        )

    def finalize_function(
        self,
        dyn_args: Sequence[tuple[str, str, str]],
        *,
        fn_attr: str = "#0",
    ) -> str:
        params: list[str] = []
        for ak, aty, anm in dyn_args:
            if ak in ("buf_r", "buf_w", "buf_rw"):
                ir_ty = "i8" if aty == "u8" else aty
                qual = "readonly " if ak == "buf_r" else ("writeonly " if ak == "buf_w" else "")
                params.append(
                    f'{ir_ty} addrspace(1)* nocapture noundef {qual}"air-buffer-no-alias" %{anm}'
                )
            elif ak == "const_f32":
                params.append(
                    f'float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %{anm}'
                )
            elif ak in ("lane", "sg", "tid", "group_u1", "gid_u1"):
                params.append(f"i32 noundef %{anm}")
            elif ak in ("group_u2", "gid_u2"):
                params.append(f"<2 x i32> noundef %{anm}")
            elif ak == "group_u3":
                params.append(f"<3 x i32> noundef %{anm}")
            else:
                raise ValueError(f"Unsupported AIR dyn arg kind: {ak!r}")
        g_hdr = ("\n".join(self.globals) + "\n") if self.globals else ""
        body = "\n".join(self.lines)
        return (
            f"\n{g_hdr}define void @{self.kernel_name}({', '.join(params)}) local_unnamed_addr {fn_attr} {{\n"
            f"entry:\n{body}\n}}\n"
        )

    def finish_kernel(
        self,
        dyn_args: tuple[tuple[str, str, str], ...],
        ret_blk: str,
        *,
        max_wg: int = 32,
        fn_attr: str = "#0",
    ) -> tuple[AirKernelSpec, str]:
        self.label(ret_blk)
        self.emit("  ret void")
        return AirKernelSpec(self.kernel_name, "air_dyn", max_wg, dyn_args), self.finalize_function(
            dyn_args, fn_attr=fn_attr
        )


# ---------------------------------------------------------------------------
# 3. Shared Primitive, Codec, Epilogue, FWHT64, & Monoid SSA Block Builders
# ---------------------------------------------------------------------------


def _preload_codec_lut_to_tg(
    em: _AirFuncEmitter,
    micro: CodecMicroProgram,
    arg_prefix: str,
    *,
    max_bytes: int = _AIR_TG_LUT_BUDGET_BYTES,
    pfx: str = "lutpl",
) -> dict[str, tuple[str, str, int]]:
    """Cooperatively preload small ``lut``/``codebook`` buffers (<= ``max_bytes``) into TG SRAM ``addrspace(3)``."""
    tg_lut_ptrs: dict[str, tuple[str, str, int]] = {}
    used_bytes = 0
    budget = max(0, int(max_bytes))

    for spec in micro.inputs:
        if spec.is_scalar or spec.role not in _AIR_CODEC_LUT_PRELOAD_ROLES or spec.block_bytes <= 0:
            continue
        raw_bytes = int(spec.block_bytes)
        if used_bytes + raw_bytes > budget:
            continue
        _, llvm_ty, elem_bytes, cast_ty = _air_codec_buf_info(spec)
        n_elems = max(1, raw_bytes // elem_bytes)
        tg_sym = em.add_tg_array(f"lut_{_sanitize_ident(arg_prefix + spec.name)}", n_elems, llvm_ty)
        g_buf = f"%{arg_prefix}{spec.name}"
        spfx = f"{pfx}_{_sanitize_ident(spec.name)}"

        def _copy_one(idx_i32: str, *, _lty: str = llvm_ty, _eb: int = elem_bytes, _gb: str = g_buf, _ts: str = tg_sym, _ne: int = n_elems, _sp: str = spfx) -> None:
            idx64 = em.zext32(idx_i32, f"{_sp}_i64")
            gp = em.op(f"{_sp}_gp", f"getelementptr inbounds {_lty}, {_lty} addrspace(1)* {_gb}, i64 {idx64}")
            val = em.op(f"{_sp}_lv", f"load {_lty}, {_lty} addrspace(1)* {gp}, align {_eb}")
            tp = em.tg_gep(_ts, _ne, _lty, idx64, f"{_sp}_tp")
            em.emit(f"  store {_lty} {val}, {_lty} addrspace(3)* {tp}, align {_eb}")

        if n_elems <= 32:
            em.emit_if(em.i32_cmp("ult", "%lane", n_elems, f"{spfx}_ok"), lambda: _copy_one("%lane"), pfx=spfx)
        else:
            em.emit_for_loop("%lane", n_elems, 32, lambda i, _: _copy_one(i), pfx=spfx)

        tg_base = em.tg_gep(tg_sym, n_elems, llvm_ty, 0, f"{spfx}_base")
        if cast_ty is not None:
            tg_base = em.op(f"{spfx}_bc", f"bitcast {llvm_ty} addrspace(3)* {tg_base} to {cast_ty} addrspace(3)*")
        tg_lut_ptrs[spec.name] = (tg_base, cast_ty or llvm_ty, elem_bytes)
        used_bytes += raw_bytes

    if tg_lut_ptrs:
        em.barrier()
    return tg_lut_ptrs


def _splice_codec_air_decode_block(
    em: _AirFuncEmitter,
    micro: CodecMicroProgram,
    arg_prefix: str,
    blk_idx64: str,
    k_blk64: str,
    pfx: str,
    *,
    tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> tuple[str, str]:
    """Advance block pointers from ``micro.inputs`` and splice ``emit_codec_air_ssa``."""
    tg_map = tg_lut_ptrs or {}
    ptr_map: dict[str, str] = {}
    for spec in micro.inputs:
        if spec.name in tg_map:
            continue
        arg_var = f"%{arg_prefix}{spec.name}"
        if spec.is_scalar:
            ptr_map[spec.name] = em.op(f"{pfx}_sc_{spec.name}", f"load i32, i32 addrspace(1)* {arg_var}, align 4")
            continue
        _, llvm_ty, elem_bytes, cast_ty = _air_codec_buf_info(spec)
        elems_per_blk = max(1, spec.block_bytes // elem_bytes)
        if spec.role in _AIR_CODEC_UNOFFSET_ROLES:
            blk_ptr = arg_var
        else:
            idx64 = k_blk64 if spec.role == "diag" else blk_idx64
            if idx64 == "0":
                blk_ptr = arg_var
            else:
                off64 = idx64 if elems_per_blk == 1 else em.i64_mul(idx64, elems_per_blk, f"{pfx}_off_{spec.name}")
                blk_ptr = em.op(
                    f"{pfx}_bp_{spec.name}",
                    f"getelementptr inbounds {llvm_ty}, {llvm_ty} addrspace(1)* {arg_var}, i64 {off64}",
                )
        if cast_ty is not None:
            blk_ptr = em.op(
                f"{pfx}_bc_{spec.name}",
                f"bitcast {llvm_ty} addrspace(1)* {blk_ptr} to {cast_ty} addrspace(1)*",
            )
        ptr_map[spec.name] = blk_ptr

    raw_ssa = emit_codec_air_ssa(micro, prefix=pfx)
    ssa_lines: list[str] = []
    for ln in raw_ssa.splitlines():
        m_cl = _AIR_CLAMP_S_I32_RE.match(ln)
        if m_cl is not None:
            ind, dst, val, lo, hi = m_cl.groups()
            ssa_lines.extend([
                f"{ind}{dst}_cl_lo = icmp slt i32 {val}, {lo}",
                f"{ind}{dst}_cl_v0 = select i1 {dst}_cl_lo, i32 {lo}, i32 {val}",
                f"{ind}{dst}_cl_hi = icmp sgt i32 {dst}_cl_v0, {hi}",
                f"{ind}{dst} = select i1 {dst}_cl_hi, i32 {hi}, i32 {dst}_cl_v0",
            ])
        else:
            ssa_lines.append(ln)

    if tg_map:
        tg_gep_vars: set[str] = set()
        rewritten: list[str] = []
        for ln in ssa_lines:
            cur_ln = ln
            for spec_name, (tg_ptr, _, _) in tg_map.items():
                pat = rf"addrspace\(1\)\*\s+%{re.escape(spec_name)}(?![A-Za-z0-9_])"
                if re.search(pat, cur_ln):
                    cur_ln = re.sub(pat, f"addrspace(3)* {tg_ptr}", cur_ln)
                    m_def = re.match(r"^\s*(%[A-Za-z0-9_]+)\s*=\s*getelementptr\b", cur_ln)
                    if m_def is not None:
                        tg_gep_vars.add(m_def.group(1))
            rewritten.append(cur_ln)
        if tg_gep_vars:
            final_lines: list[str] = []
            for ln in rewritten:
                cur_ln = ln
                for gv in tg_gep_vars:
                    gpat = rf"addrspace\(1\)\*\s+{re.escape(gv)}(?![A-Za-z0-9_])"
                    if re.search(gpat, cur_ln):
                        cur_ln = re.sub(gpat, f"addrspace(3)* {gv}", cur_ln)
                final_lines.append(cur_ln)
            ssa_lines = final_lines
        else:
            ssa_lines = rewritten

    raw_ssa = "\n".join(ssa_lines)
    if ptr_map:
        # Single-pass replacement avoids accidental cascading substitutions.
        combined = re.compile(
            "|".join(rf"%{re.escape(nm)}(?![A-Za-z0-9_])" for nm in sorted(ptr_map, key=len, reverse=True))
        )
        raw_ssa = combined.sub(lambda m: ptr_map[m.group(0)[1:]], raw_ssa)
    em.emit_block(raw_ssa)
    return f"%{pfx}_out_a", f"%{pfx}_out_b"


def _emit_udiv_urem_const(em: _AirFuncEmitter, val_var: str, denom: int, pfx: str) -> tuple[str, str]:
    """Emit unsigned ``(val // denom, val % denom)`` using shifts/masks for powers of 2."""
    d = int(denom)
    if d <= 1:
        return "0", val_var
    if (d & (d - 1)) == 0:
        return em.i32_lshr(val_var, _log2_pow2(d), f"{pfx}_q"), em.i32_and(val_var, d - 1, f"{pfx}_r")
    return em.op(f"{pfx}_q", f"udiv i32 {val_var}, {d}"), em.op(f"{pfx}_r", f"urem i32 {val_var}, {d}")


def _emit_affine_guard_i1(
    em: _AirFuncEmitter,
    guard: AffineGuard,
    q_var: str,
    k_var: str,
    pfx: str = "grd",
) -> str:
    """Lower an ``AffineGuard`` AST recursively to an ``i1`` SSA value (or ``'true'``)."""
    if guard.kind == "always_true":
        return "true"
    if guard.kind == "bounds":
        return em.i32_cmp("slt", k_var, int(guard.k_limit), f"{pfx}_bnd")
    if guard.kind == "causal":
        lim = em.i32_add(q_var, int(guard.diag), f"{pfx}_clim", flags="nsw ")
        return em.i32_cmp("slt", k_var, lim, f"{pfx}_csl")
    if guard.kind == "window":
        w = int(guard.window_size)
        lo = em.i32_sub(q_var, w, f"{pfx}_wlo", flags="nsw ")
        hi = em.i32_add(q_var, w, f"{pfx}_whi", flags="nsw ")
        return em.i1_and(
            em.i32_cmp("sge", k_var, lo, f"{pfx}_oklo"),
            em.i32_cmp("sle", k_var, hi, f"{pfx}_okhi"),
            f"{pfx}_win",
        )
    if guard.kind == "and":
        cur = "true"
        for idx, ch in enumerate(guard.children):
            cur = em.i1_and(cur, _emit_affine_guard_i1(em, ch, q_var, k_var, f"{pfx}_a{idx}"), f"{pfx}_and{idx}")
        return cur
    return "true"


def _emit_map_coord_value_f32(
    em: _AirFuncEmitter,
    node: MapCoordNode,
    val_var: str,
    pfx: str = "mc",
) -> str:
    """Lower a ``MapCoordNode`` scalar transform (scale -> softcap -> act) via ``_emit_scalar_epilogue_f32``."""
    pd = dict(node.params)
    ep = EpilogueSpec(
        scale=float(pd.get("scale", 1.0)),
        softcap=float(pd.get("softcap", 0.0)),
        act=str(pd.get("act", "") or ""),
    )
    ir_txt, out_var = _emit_scalar_epilogue_f32(val_var, ep, pfx=em.ssa(pfx)[1:])
    em.emit_block(ir_txt)
    return out_var


def _emit_apply_maps_f32(em: _AirFuncEmitter, maps: Sequence[MapCoordNode], val: str, pfx: str = "mc") -> str:
    for mi, mnode in enumerate(maps):
        val = _emit_map_coord_value_f32(em, mnode, val, f"{pfx}{mi}")
    return val


def _emit_contract_dot_f32(
    em: _AirFuncEmitter,
    lhs_buf: str,
    lhs_base64: str,
    lhs_stride_k: int,
    lhs_atom: TensorAtom,
    rhs_buf: str,
    rhs_base64: str,
    rhs_stride_k: int,
    rhs_atom: TensorAtom,
    k_extent: int | str,
    *,
    k_start: int | str = 0,
    cooperative_simd: bool = False,
    lane_var: str = "%lane",
    pfx: str = "dot",
) -> str:
    """Lower a ``ContractNode`` inner K-reduction into FP32 SSA (serial or 32-lane SIMD cooperative)."""
    init_k: str | int = lane_var if cooperative_simd else k_start
    k_step = 32 if cooperative_simd else 1

    def _step(k_phi: str, carried: tuple[str, ...]) -> tuple[str]:
        a_idx = em.i64_offset(lhs_base64, k_phi, lhs_stride_k, f"{pfx}_a")
        b_idx = em.i64_offset(rhs_base64, k_phi, rhs_stride_k, f"{pfx}_b")
        av = em.load_elem_f32(lhs_buf, a_idx, lhs_atom, f"{pfx}_al")
        bv = em.load_elem_f32(rhs_buf, b_idx, rhs_atom, f"{pfx}_bl")
        return (em.f32_fma(carried[0], av, bv, f"{pfx}_f"),)

    (acc,) = em.emit_for_loop(
        init_k, k_extent, k_step, _step, carried=(("acc", "float", _F32_ZERO),), pfx=pfx
    )
    return em.air_f32("simd_sum", acc, attr="#15", pfx=f"{pfx}_sum") if cooperative_simd else acc


def _emit_codec_dot_loop(
    em: _AirFuncEmitter,
    x_buf: str,
    x_base64: str,
    x_stride_k: int,
    x_atom: TensorAtom,
    weight_micro: CodecMicroProgram,
    w_prefix: str,
    w_blk_base64: str,
    n_blocks: int | str,
    lane2: str,
    lane2_1: str,
    pfx: str = "cdot",
    *,
    kb_start: int | str = 0,
    tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> str:
    """Shared 32-lane cooperative 64-element-block ``CodecMicroIR`` dot product."""

    def _step(kb_phi: str, carried: tuple[str, ...]) -> tuple[str]:
        kb64 = em.zext32(kb_phi, f"{pfx}_kb64")
        blk64 = em.i64_add(w_blk_base64, kb64, f"{pfx}_blk")
        w_a, w_b = _splice_codec_air_decode_block(
            em, weight_micro, w_prefix, blk64, kb64, em.ssa(f"{pfx}_wd")[1:], tg_lut_ptrs=tg_lut_ptrs
        )
        k_base = em.i32_shl(kb_phi, 6, f"{pfx}_kbs")
        k0 = em.i32_add(k_base, lane2, f"{pfx}_k0")
        k1 = em.i32_add(k_base, lane2_1, f"{pfx}_k1")
        x_a = em.load_elem_f32(x_buf, em.i64_offset(x_base64, k0, x_stride_k, f"{pfx}_x0"), x_atom, f"{pfx}_xa")
        x_b = em.load_elem_f32(x_buf, em.i64_offset(x_base64, k1, x_stride_k, f"{pfx}_x1"), x_atom, f"{pfx}_xb")
        s0 = em.f32_fma(carried[0], x_a, w_a, f"{pfx}_m0")
        return (em.f32_fma(s0, x_b, w_b, f"{pfx}_m1"),)

    (acc,) = em.emit_for_loop(kb_start, n_blocks, 1, _step, carried=(("acc", "float", _F32_ZERO),), pfx=pfx)
    return em.air_f32("simd_sum", acc, attr="#15", pfx=f"{pfx}_sum")


def _emit_codec_qk_dot(
    em: _AirFuncEmitter,
    q_base64: str,
    q_atom: TensorAtom,
    kv_micro: CodecMicroProgram,
    k_blk_base64: str,
    dk_blocks: int,
    lane2: str,
    lane2_1: str,
    pfx: str = "cqk",
    *,
    tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> str:
    """Shared unrolled 64-element-block ``CodecMicroIR`` Q@K^T dot product."""
    dot_acc = _F32_ZERO
    for kb in range(dk_blocks):
        k_blk64 = em.i64_add_const(k_blk_base64, kb, f"{pfx}_kb_{kb}")
        k_a, k_b = _splice_codec_air_decode_block(
            em, kv_micro, "K_", k_blk64, str(kb), em.ssa(f"{pfx}_kd{kb}")[1:], tg_lut_ptrs=tg_lut_ptrs
        )
        d0 = lane2 if kb == 0 else em.i32_add(lane2, kb * 64, f"{pfx}_d0_{kb}")
        d1 = lane2_1 if kb == 0 else em.i32_add(lane2_1, kb * 64, f"{pfx}_d1_{kb}")
        q_a = em.load_elem_f32("%Q", em.i64_offset(q_base64, d0, 1, f"{pfx}_q0_{kb}"), q_atom, f"{pfx}_qa{kb}")
        q_b = em.load_elem_f32("%Q", em.i64_offset(q_base64, d1, 1, f"{pfx}_q1_{kb}"), q_atom, f"{pfx}_qb{kb}")
        dot_acc = em.f32_fma(em.f32_fma(dot_acc, q_a, k_a, f"{pfx}_ma{kb}"), q_b, k_b, f"{pfx}_mb{kb}")
    return em.air_f32("simd_sum", dot_acc, attr="#15", pfx=f"{pfx}_sum")


def _emit_slot_rescale_fma(
    em: _AirFuncEmitter,
    slot: str,
    alpha: str,
    weight: str,
    val: str,
    pfx: str = "sr",
) -> None:
    o_old = em.load_slot(slot, f"{pfx}_o")
    o_sc = em.f32_mul(o_old, alpha, f"{pfx}_sc")
    em.store_slot(slot, em.f32_fma(o_sc, weight, val, f"{pfx}_u"))


def _emit_codec_pv_accum(
    em: _AirFuncEmitter,
    kv_micro: CodecMicroProgram,
    v_blk_base64: str,
    dv_blocks: int,
    o_slots_a: Sequence[str],
    o_slots_b: Sequence[str],
    alpha: str,
    p_val: str,
    pfx: str = "cpv",
    *,
    tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> None:
    """Shared unrolled 64-element-block ``CodecMicroIR`` V decode + online-softmax PV accumulate."""
    for vb in range(dv_blocks):
        v_blk64 = em.i64_add_const(v_blk_base64, vb, f"{pfx}_vb_{vb}")
        v_a, v_b = _splice_codec_air_decode_block(
            em, kv_micro, "V_", v_blk64, str(vb), em.ssa(f"{pfx}_vd{vb}")[1:], tg_lut_ptrs=tg_lut_ptrs
        )
        _emit_slot_rescale_fma(em, o_slots_a[vb], alpha, p_val, v_a, f"{pfx}_a{vb}")
        _emit_slot_rescale_fma(em, o_slots_b[vb], alpha, p_val, v_b, f"{pfx}_b{vb}")


def _emit_fused_epilogue_f32(
    em: _AirFuncEmitter,
    val_var: str,
    plan: _FusedEpiloguePlan,
    *,
    bias_buf: str | None = None,
    bias_idx64: str | None = None,
    bias_atom: TensorAtom = TensorAtom.FP32,
    res_buf: str | None = None,
    res_idx64: str | None = None,
    res_atom: TensorAtom = TensorAtom.BF16,
    pfx: str = "ep",
) -> str:
    """Apply composable fused epilogue: scale -> bias -> residual -> softcap -> act."""
    cur = val_var
    if plan.scale != 1.0:
        cur = em.f32_mul(cur, _f32_llvm_hex(plan.scale), f"{pfx}_sc")
    if plan.has_bias and bias_buf is not None and bias_idx64 is not None:
        cur = em.f32_add(cur, em.load_elem_f32(bias_buf, bias_idx64, bias_atom, f"{pfx}_b"), f"{pfx}_ba")
    if plan.has_residual and res_buf is not None and res_idx64 is not None:
        rv = em.load_elem_f32(res_buf, res_idx64, res_atom, f"{pfx}_r")
        if plan.beta != 1.0:
            rv = em.f32_mul(rv, _f32_llvm_hex(plan.beta), f"{pfx}_rb")
        cur = em.f32_add(cur, rv, f"{pfx}_ra")
    if plan.softcap != 0.0 or plan.act:
        ep = EpilogueSpec(scale=1.0, softcap=plan.softcap, act=plan.act)
        ir_txt, cur = _emit_scalar_epilogue_f32(cur, ep, pfx=em.ssa(pfx)[1:])
        em.emit_block(ir_txt)
    return cur


def _emit_c0_epilogue_for_col(
    em: _AirFuncEmitter,
    val: str,
    maps: Sequence[MapCoordNode],
    plan: _FusedEpiloguePlan,
    n_var: str,
    o_strides: tuple[int, int, int],
    o_atom: TensorAtom,
    pfx: str = "ep",
) -> str:
    val = _emit_apply_maps_f32(em, maps, val, f"{pfx}_mc")
    so_b, so_m, so_n = o_strides
    bias_idx = em.linear_offset_i64([(n_var, 1)], f"{pfx}_bi") if plan.has_bias else None
    res_idx = (
        em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (n_var, so_n)], f"{pfx}_ri")
        if plan.has_residual
        else None
    )
    return _emit_fused_epilogue_f32(
        em,
        val,
        plan,
        bias_buf="%BIAS" if plan.has_bias else None,
        bias_idx64=bias_idx,
        bias_atom=TensorAtom.FP32,
        res_buf="%RES" if plan.has_residual else None,
        res_idx64=res_idx,
        res_atom=o_atom,
        pfx=f"{pfx}_f",
    )


def _emit_c0_col_dispatch_and_store(
    em: _AirFuncEmitter,
    plan: _FusedEpiloguePlan,
    compute_col_fn: Callable[[str, str], tuple[str, str]],
    store_col_fn: Callable[[str, str, str], None],
    ret_blk: str,
) -> None:
    """Shared 64-col FWHT64 butterfly vs 32-col direct column dispatch and predicated store."""
    if plan.emit_fwht64:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %n_base = shl nuw i32 %n_blk, 6")
        em.emit("  %n0 = add nuw i32 %n_base, %lane2")
        em.emit("  %n1 = or i32 %n0, 1")
        v0, ok0 = compute_col_fn("%n0", "c0")
        v1, ok1 = compute_col_fn("%n1", "c1")
        fwht_ir, z0, z1 = _emit_fwht64_ssa(v0, v1, "%lane", "fwht", apply_sign=True)
        em.emit_block(fwht_ir)
        em.emit_if(ok0, lambda: store_col_fn("%n0", z0, "s0"), pfx="st0")
        if plan.direct_ring_publish:
            em.emit_if(ok1, lambda: store_col_fn("%n1", z1, "s1"), pfx="st1")
            em.emit("  %tid = add i32 %lane, 0")
            em.emit_block(_emit_air_pub_epilogue_ir("%m_idx", pfx="c0pub"))
            em.br(ret_blk)
        else:
            em.emit_if(ok1, lambda: store_col_fn("%n1", z1, "s1"), pfx="st1", done_lbl=ret_blk)
    else:
        em.emit("  %n_base = shl nuw i32 %n_blk, 5")
        em.emit("  %n_idx = add nuw i32 %n_base, %lane")
        v0, ok0 = compute_col_fn("%n_idx", "c0")
        if plan.direct_ring_publish:
            em.emit_if(ok0, lambda: store_col_fn("%n_idx", v0, "s0"), pfx="st0")
            em.emit("  %tid = add i32 %lane, 0")
            em.emit_block(_emit_air_pub_epilogue_ir("%m_idx", pfx="c0pub"))
            em.br(ret_blk)
        else:
            em.emit_if(ok0, lambda: store_col_fn("%n_idx", v0, "s0"), pfx="st0", done_lbl=ret_blk)


# ---------------------------------------------------------------------------
# 4. Parameterized ALG_C1_LIFTED Monoid Combiners & Numeric Primitives
# ---------------------------------------------------------------------------


def _emit_c1_lse_combine(
    em: _AirFuncEmitter,
    m1: str,
    l1: str,
    m2: str,
    l2: str,
    pfx: str = "lse_c",
) -> tuple[str, str]:
    """Empty-partition & ``-inf`` safe ``(m1, l1) (+) (m2, l2)`` associative combine."""
    a_ok = em.f32_cmp("ogt", l1, _F32_ZERO, f"{pfx}_aok")
    b_ok = em.f32_cmp("ogt", l2, _F32_ZERO, f"{pfx}_bok")
    both = em.i1_and(a_ok, b_ok, f"{pfx}_both")
    m_max = em.air_fmax(m1, m2, f"{pfx}_mm")
    e1 = em.air_f32("fast_exp", em.f32_sub(m1, m_max, f"{pfx}_dm1"), pfx=f"{pfx}_e1")
    e2 = em.air_f32("fast_exp", em.f32_sub(m2, m_max, f"{pfx}_dm2"), pfx=f"{pfx}_e2")
    l_both = em.f32_add(em.f32_mul(l1, e1, f"{pfx}_s1"), em.f32_mul(l2, e2, f"{pfx}_s2"), f"{pfx}_lb")
    m_out = em.f32_sel(both, m_max, em.f32_sel(a_ok, m1, m2, f"{pfx}_mab"), f"{pfx}_mo")
    l_out = em.f32_sel(both, l_both, em.f32_sel(a_ok, l1, l2, f"{pfx}_lab"), f"{pfx}_lo")
    return m_out, l_out


def _emit_c1_welford_combine(
    em: _AirFuncEmitter,
    c1: str,
    mu1: str,
    m2_1: str,
    c2: str,
    mu2: str,
    m2_2: str,
    pfx: str = "wlf_c",
) -> tuple[str, str, str]:
    """Empty-partition safe Chan parallel Welford ``(c, mean, m2)`` associative combine."""
    a_ok = em.f32_cmp("ogt", c1, _F32_ZERO, f"{pfx}_aok")
    b_ok = em.f32_cmp("ogt", c2, _F32_ZERO, f"{pfx}_bok")
    both = em.i1_and(a_ok, b_ok, f"{pfx}_both")
    c_sum = em.f32_add(c1, c2, f"{pfx}_cs")
    c_safe = em.air_fmax(c_sum, _F32_ONE, f"{pfx}_csf")
    delta = em.f32_sub(mu2, mu1, f"{pfx}_dl")
    mu_both = em.f32_fma(mu1, delta, em.f32_div(c2, c_safe, f"{pfx}_w2"), f"{pfx}_mub")
    d2 = em.f32_mul(delta, delta, f"{pfx}_d2")
    c_fac = em.f32_div(em.f32_mul(c1, c2, f"{pfx}_c12"), c_safe, f"{pfx}_cf")
    m2_both = em.f32_fma(em.f32_add(m2_1, m2_2, f"{pfx}_ms"), d2, c_fac, f"{pfx}_m2b")
    c_out = em.f32_sel(both, c_sum, em.f32_sel(a_ok, c1, c2, f"{pfx}_cab"), f"{pfx}_co")
    mu_out = em.f32_sel(both, mu_both, em.f32_sel(a_ok, mu1, mu2, f"{pfx}_muab"), f"{pfx}_muo")
    m2_out = em.f32_sel(both, m2_both, em.f32_sel(a_ok, m2_1, m2_2, f"{pfx}_m2ab"), f"{pfx}_m2o")
    return c_out, mu_out, m2_out


def _emit_lse_valid_i1(em: _AirFuncEmitter, elem: str, guard_ok: str = "true", pfx: str = "ev") -> str:
    """Safe ``-inf`` / empty-partition element validity predicate."""
    xbits = em.op(f"{pfx}_b", f"bitcast float {elem} to i32")
    is_ninf = em.i32_cmp("eq", xbits, _NEG_INF_I32_BITS, f"{pfx}_ni")
    is_tiny = em.f32_cmp("ole", elem, _NEG_EMPTY_THRESH_F32, f"{pfx}_tn")
    is_dead = em.op(f"{pfx}_dd", f"or i1 {is_ninf}, {is_tiny}")
    not_dead = em.op(f"{pfx}_nd", f"xor i1 {is_dead}, true")
    return em.i1_and(not_dead, guard_ok, f"{pfx}_ok")


def _emit_online_softmax_step(
    em: _AirFuncEmitter,
    m_old: str,
    l_old: str,
    score: str,
    pfx: str = "sm",
) -> tuple[str, str, str, str]:
    """Empty-safe online softmax update ``(m, l, score) -> (m_new, l_new, alpha, p_val)``."""
    has_prev = em.f32_cmp("ogt", l_old, _F32_ZERO, f"{pfx}_hp")
    m_new = em.f32_sel(has_prev, em.air_fmax(m_old, score, f"{pfx}_mc"), score, f"{pfx}_mn")
    alpha = em.f32_sel(
        has_prev,
        em.air_f32("fast_exp", em.f32_sub(m_old, m_new, f"{pfx}_dmo"), pfx=f"{pfx}_ar"),
        _F32_ZERO,
        f"{pfx}_al",
    )
    p_val = em.f32_sel(
        has_prev,
        em.air_f32("fast_exp", em.f32_sub(score, m_new, f"{pfx}_dmn"), pfx=f"{pfx}_pr"),
        _F32_ONE,
        f"{pfx}_pv",
    )
    l_new = em.f32_add(em.f32_mul(l_old, alpha, f"{pfx}_ls"), p_val, f"{pfx}_ln")
    return m_new, l_new, alpha, p_val


def _emit_online_softmax_inv_l(em: _AirFuncEmitter, l_val: str, pfx: str = "inv") -> tuple[str, str, str]:
    """Return ``(row_ok, l_safe, inv_l)`` for online-softmax output normalization."""
    row_ok = em.f32_cmp("ogt", l_val, _F32_ZERO, f"{pfx}_rok")
    l_safe = em.air_fmax(l_val, _EPS_SAFE_F32, f"{pfx}_lsf")
    inv_l = em.f32_sel(row_ok, em.f32_div(_F32_ONE, l_safe, f"{pfx}_raw"), _F32_ZERO, f"{pfx}_l")
    return row_ok, l_safe, inv_l


def _emit_lse_value_f32(em: _AirFuncEmitter, m_val: str, l_safe: str, row_ok: str, pfx: str = "lse") -> str:
    lse_v = em.f32_add(m_val, em.air_f32("fast_log", l_safe, pfx=f"{pfx}_lg"), f"{pfx}_v")
    ninf = em.op(f"{pfx}_ni", f"bitcast i32 {_NEG_INF_I32_BITS} to float")
    return em.f32_sel(row_ok, lse_v, ninf, f"{pfx}_out")


def _emit_lse_lane0_store(
    em: _AirFuncEmitter,
    buf: str,
    idx64_fn: Callable[[], str],
    m_val: str,
    l_val: str,
    ret_blk: str,
    *,
    row_ok: str | None = None,
    l_safe: str | None = None,
    pfx: str = "stlse",
) -> None:
    """Emit lane-0 guarded ``LSE = (l > 0 ? m + log(max(l, 1e-30)) : -inf)`` store."""

    def _do_store() -> None:
        rok = row_ok if row_ok is not None else em.f32_cmp("ogt", l_val, _F32_ZERO, f"{pfx}_ha")
        lsf = l_safe if l_safe is not None else em.air_fmax(l_val, _EPS_SAFE_F32, f"{pfx}_ls")
        lse_out = _emit_lse_value_f32(em, m_val, lsf, rok, pfx)
        em.store_elem_f32(buf, idx64_fn(), lse_out, TensorAtom.FP32, f"{pfx}_st")

    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), _do_store, pfx=pfx, done_lbl=ret_blk)


def _emit_o_slots_store(
    em: _AirFuncEmitter,
    o_slots: Sequence[str],
    o_base64: str,
    o_buf: str,
    o_atom: TensorAtom,
    inv_l: str,
    d_v: int,
    plan: _FusedEpiloguePlan | None,
    pfx: str = "ost",
) -> None:
    """Store 32-lane strided FP32 output accumulator slots normalized by ``inv_l``."""
    for di, slot in enumerate(o_slots):
        d_var = "%lane" if di == 0 else em.i32_add("%lane", di * 32, f"{pfx}_d{di}")
        d_ok = em.i32_cmp("ult", d_var, d_v, f"{pfx}_ok{di}")

        def _store(s: str = slot, dv: str = d_var, i: int = di) -> None:
            on = em.f32_mul(em.load_slot(s, f"{pfx}_ov{i}"), inv_l, f"{pfx}_on{i}")
            if plan is not None:
                on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"{pfx}_ep{i}")
            em.store_elem_f32(o_buf, em.i64_offset(o_base64, dv, 1, f"{pfx}_i{i}"), on, o_atom, f"{pfx}_s{i}")

        em.emit_if(d_ok, _store, pfx=f"{pfx}_b{di}")


def _emit_codec_o_slots_store(
    em: _AirFuncEmitter,
    o_slots_a: Sequence[str],
    o_slots_b: Sequence[str],
    o_base64: str,
    o_atom: TensorAtom,
    inv_l: str,
    dv_blocks: int,
    lane2: str,
    lane2_1: str,
    plan: _FusedEpiloguePlan | None,
    pfx: str = "cost",
    *,
    o_buf: str = "%O",
) -> None:
    """Store 64-element-block pair FP32 output accumulator slots normalized by ``inv_l``."""
    for vb in range(dv_blocks):
        for slot, lvar, tag in ((o_slots_a[vb], lane2, f"a{vb}"), (o_slots_b[vb], lane2_1, f"b{vb}")):
            d_var = lvar if vb == 0 else em.i32_add(lvar, vb * 64, f"{pfx}_d_{tag}")
            on = em.f32_mul(em.load_slot(slot, f"{pfx}_ov_{tag}"), inv_l, f"{pfx}_on_{tag}")
            if plan is not None:
                on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"{pfx}_ep_{tag}")
            em.store_elem_f32(o_buf, em.i64_offset(o_base64, d_var, 1, f"{pfx}_i_{tag}"), on, o_atom, f"{pfx}_s_{tag}")


def _resolve_row_reduce_xor_masks(
    warp_size: int = 32,
    *,
    mma_morphism_fn: Callable[[int], tuple[tuple[int, int], ...]] | None = None,
) -> tuple[int, ...]:
    """Derive exact butterfly XOR shuffle masks via ``derive_row_reduce_xor_masks_from_morphism``."""
    fn = mma_morphism_fn or (lambda lane: ((0, lane),))
    return tuple(reversed(derive_row_reduce_xor_masks_from_morphism(warp_size, fn)))


def _emit_layout_swizzle_elem_offset(
    em: _AirFuncEmitter,
    layout: LayoutMorphism,
    elem_off_i32: str,
    pfx: str = "swz",
) -> str:
    """Emit canonical AIR GF(2)^k XOR swizzle via ``LayoutMorphism.emit_swizzle_expr(..., lang='air')``."""
    if layout.swizzle_bits <= 0:
        return elem_off_i32
    eb = max(1, int(layout.elem_bytes))
    is_p2 = (eb & (eb - 1)) == 0
    if eb == 1:
        byte_v = elem_off_i32
    elif is_p2:
        byte_v = em.i32_shl(elem_off_i32, eb.bit_length() - 1, f"{pfx}_b")
    else:
        byte_v = em.i32_mul(elem_off_i32, eb, f"{pfx}_b")
    swz_b = em.ssa(f"{pfx}_sb")
    em.emit_block(layout.emit_swizzle_expr(byte_v, lang="air", int_ty="i32", out_var=swz_b))
    if eb == 1:
        return swz_b
    if is_p2:
        return em.i32_lshr(swz_b, eb.bit_length() - 1, f"{pfx}_e")
    return em.op(f"{pfx}_e", f"udiv i32 {swz_b}, {eb}")


def _emit_fast_sincos_f32(em: _AirFuncEmitter, angle_f32: str, pfx: str = "sc") -> tuple[str, str]:
    """Branchless FP32 Cody-Waite range-reduced ``(cos(angle), sin(angle))`` in pure AIR SSA."""
    pi2_mid_f = 16232.0 / float(1 << 25)
    q_flt = em.air_f32("fast_rint", em.f32_mul(angle_f32, _f32_llvm_hex(2.0 / math.pi), f"{pfx}_qr"), pfx=f"{pfx}_qf")
    q_i32 = em.op(f"{pfx}_qi", f"fptosi float {q_flt} to i32")
    # Exact 3-part Cody-Waite split of pi/2 (no fast-math reassoc on range reduction!)
    r = angle_f32
    for ci, coeff in enumerate((1.5703125, pi2_mid_f, math.pi / 2.0 - 1.5703125 - pi2_mid_f)):
        t = em.f32_mul(q_flt, _f32_llvm_hex(coeff), f"{pfx}_t{ci}", fast=False)
        r = em.f32_sub(r, t, f"{pfx}_r{ci}", fast=False)
    r2 = em.f32_mul(r, r, f"{pfx}_r2")

    def _horner(coeffs: Sequence[float], tag: str) -> str:
        acc = _f32_llvm_hex(coeffs[0])
        for ci, c in enumerate(coeffs[1:]):
            acc = em.f32_add(em.f32_mul(r2, acc, f"{pfx}_{tag}m{ci}"), _f32_llvm_hex(c), f"{pfx}_{tag}a{ci}")
        return acc

    s_poly = em.f32_fma(r, em.f32_mul(r, r2, f"{pfx}_r3"), _horner((1.0 / 362880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0), "s"), f"{pfx}_s")
    c_poly = em.f32_fma(_F32_ONE, r2, _horner((1.0 / 40320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5), "c"), f"{pfx}_c")

    quad = em.i32_and(q_i32, 3, f"{pfx}_qd")
    swap = em.i32_cmp("ne", em.i32_and(quad, 1, f"{pfx}_qb0"), 0, f"{pfx}_swp")
    c_abs = em.f32_sel(swap, s_poly, c_poly, f"{pfx}_ca")
    s_abs = em.f32_sel(swap, c_poly, s_poly, f"{pfx}_sa")
    neg_c = em.i32_cmp("ne", em.i32_and(em.i32_add(quad, 1, f"{pfx}_qp1", flags=""), 2, f"{pfx}_ncb"), 0, f"{pfx}_nc")
    neg_s = em.i32_cmp("ne", em.i32_and(quad, 2, f"{pfx}_nsb"), 0, f"{pfx}_ns")
    return (
        em.f32_sel(neg_c, em.f32_neg(c_abs, f"{pfx}_cn"), c_abs, f"{pfx}_cos"),
        em.f32_sel(neg_s, em.f32_neg(s_abs, f"{pfx}_sn"), s_abs, f"{pfx}_sin"),
    )


def _emit_e2m1_decode_f32(em: _AirFuncEmitter, nib_i32: str, pfx: str = "e2m1") -> str:
    """Exact NVFP4 E2M1 4-bit nibble -> FP32 decode via packed LUT ``0xC8643210``."""
    sh = em.i32_shl(em.i32_and(nib_i32, 7, f"{pfx}_m"), 2, f"{pfx}_sh")
    m2 = em.i32_and(em.op(f"{pfx}_lut", f"lshr i32 {_E2M1_TABLE_U32}, {sh}"), 15, f"{pfx}_m2")
    pos = em.f32_mul(em.op(f"{pfx}_mf", f"uitofp i32 {m2} to float"), _f32_llvm_hex(0.5), f"{pfx}_pos")
    isneg = em.i32_cmp("ne", em.i32_and(nib_i32, 8, f"{pfx}_sb"), 0, f"{pfx}_in")
    return em.f32_sel(isneg, em.f32_neg(pos, f"{pfx}_neg"), pos, f"{pfx}_v")


def _emit_e4m3_decode_f32(em: _AirFuncEmitter, u32_val: str, pfx: str = "e4m3") -> str:
    """Exact FP8 E4M3FN byte (zero-extended i32) -> FP32 decode."""
    sb = em.i32_and(u32_val, 128, f"{pfx}_sb")
    s31 = em.i32_shl(sb, 24, f"{pfx}_s31", flags="")
    e = em.i32_and(em.i32_lshr(u32_val, 3, f"{pfx}_e0"), 15, f"{pfx}_e")
    m = em.i32_and(u32_val, 7, f"{pfx}_m")
    issub = em.i32_cmp("eq", e, 0, f"{pfx}_sub")
    isnan = em.i1_and(em.i32_cmp("eq", e, 15, f"{pfx}_e15"), em.i32_cmp("eq", m, 7, f"{pfx}_m7"), f"{pfx}_nan")
    smag = em.f32_mul(em.op(f"{pfx}_mf", f"uitofp i32 {m} to float"), _f32_llvm_hex(1.0 / 512.0), f"{pfx}_smag")
    subv = em.f32_sel(em.i32_cmp("ne", sb, 0, f"{pfx}_hs"), em.f32_neg(smag, f"{pfx}_sneg"), smag, f"{pfx}_subv")
    es = em.i32_shl(em.i32_add(e, 120, f"{pfx}_ep"), 23, f"{pfx}_es", flags="")
    ms = em.i32_shl(m, 20, f"{pfx}_ms", flags="")
    nv = em.op(f"{pfx}_nv", f"bitcast i32 {em.i32_or(em.i32_or(s31, es, f'{pfx}_nb0'), ms, f'{pfx}_nb')} to float")
    return em.f32_sel(isnan, _F32_ZERO, em.f32_sel(issub, subv, nv, f"{pfx}_v0"), f"{pfx}_v")


def _emit_c1_simd_butterfly_reduce(
    em: _AirFuncEmitter,
    combine_kind: str,
    carriers: tuple[str, ...],
    pfx: str = "bfly",
    *,
    xor_masks: Sequence[int] | None = None,
) -> tuple[str, ...]:
    """Unified in-register SIMD-group butterfly tree reduction with morphism-derived XOR masks."""
    masks = tuple(int(m) for m in xor_masks) if xor_masks is not None else _resolve_row_reduce_xor_masks(32)
    cur = carriers
    for st, mask in enumerate(masks):
        peers = [em.air_shfl_xor(cvar, mask, f"{pfx}_s{st}_c{ci}") for ci, cvar in enumerate(cur)]
        if combine_kind == "online_lse":
            cur = _emit_c1_lse_combine(em, cur[0], cur[1], peers[0], peers[1], f"{pfx}_s{st}")
        elif combine_kind == "welford":
            cur = _emit_c1_welford_combine(em, cur[0], cur[1], cur[2], peers[0], peers[1], peers[2], f"{pfx}_s{st}")
        else:
            raise ValueError(f"Unsupported C1 butterfly combine_kind: {combine_kind!r}")
    return cur


def _emit_gated_act_f32(em: _AirFuncEmitter, gate_val: str, up_val: str, act_kind: str, pfx: str) -> str:
    """Emit fused SwiGLU (``silu(gate) * up``) or GeGLU (``gelu(gate) * up``)."""
    base_act = "silu" if act_kind == "swiglu" else "gelu"
    ir_txt, g_act = _emit_scalar_epilogue_f32(gate_val, EpilogueSpec(act=base_act), pfx=em.ssa(f"{pfx}_g")[1:])
    em.emit_block(ir_txt)
    return em.f32_mul(g_act, up_val, f"{pfx}_glu")


# ---------------------------------------------------------------------------
# 5. Recursive Program Lowerers by Algebraic Class (C0, C1, C2)
# ---------------------------------------------------------------------------


def _lower_c0_contract_codec_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
    weight_micro: CodecMicroProgram,
) -> tuple[AirKernelSpec, str]:
    """Lower ``ALG_C0_COMM`` ``ContractNode`` with spliced ``CodecMicroIR`` weight decode."""
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    if K <= 0 or (K % 64) != 0:
        raise ValueError(f"Codec-fused ContractNode requires K > 0 and K % 64 == 0, got K={K}")
    n_blocks = K // 64

    a_atom, o_atom = cn.lhs.primary_atom, _out_atom(prog)
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)
    (sa_b, sa_m, sa_k), _ = _resolve_ab_strides(prog, cn, M, N, K)
    o_st = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)

    dyn_args = _c0_epilogue_dyn_args(
        [("buf_r", a_dty, "A"), *_codec_air_dyn_args(weight_micro, "W_"), ("buf_w", o_dty, "O")],
        plan, o_dty, [("lane", "", "lane"), ("group_u3", "", "group")],
    )
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("n_idx", N), ("b_idx", B)), do_pfx="do_elem")

    a_base = em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab")
    w_row_blk_base = em.linear_offset_i64([("%b_idx", N * n_blocks), ("%n_idx", n_blocks)], "wbb")
    lane2 = em.i32_shl("%lane", 1, "lane2")
    lane2_1 = em.i32_or(lane2, 1, "lane2_1")
    tg_lut_ptrs = _preload_codec_lut_to_tg(em, weight_micro, "W_", pfx="wlut")

    val = _emit_codec_dot_loop(
        em, "%A", a_base, sa_k, a_atom, weight_micro, "W_", w_row_blk_base, n_blocks, lane2, lane2_1, "wcd",
        tg_lut_ptrs=tg_lut_ptrs,
    )
    val = _emit_c0_epilogue_for_col(em, val, maps, plan, "%n_idx", o_st, o_atom, "ep")

    so_b, so_m, so_n = o_st
    em.emit_if(
        em.i32_cmp("eq", "%lane", 0, "isl0"),
        lambda: em.store_elem_f32(
            "%O", em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n_idx", so_n)], "o0"), val, o_atom, "sto"
        ),
        pfx="st0",
        done_lbl=ret_blk,
    )
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c0_multi_stratum_contract_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower multi-stratum mixed-precision ``ContractNode`` accumulating ALL strata into ONE FP32 accumulator."""
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    strata = cn.rhs.domain.strata
    if not strata:
        raise ValueError(f"Multi-stratum ContractNode {cn.name!r} has empty rhs strata")

    a_atom, o_atom = cn.lhs.primary_atom, _out_atom(prog)
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)
    (sa_b, sa_m, sa_k), _ = _resolve_ab_strides(prog, cn, M, N, K)
    o_st = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)
    a_off_elems = _layout_offset_elems(cn.lhs.layout)
    o_off_elems = _layout_offset_elems(prog.epilogue.out_type.layout if prog.epilogue.out_type else None)

    base_args: list[tuple[str, str, str]] = [("buf_r", a_dty, "A")]
    stratum_bufs: list[dict[str, Any]] = []
    for si, st in enumerate(strata):
        col_ext, atom, sg = int(st.col_extent), st.atom, int(st.scale_group)
        info: dict[str, Any] = {
            "idx": si, "col_start": int(st.col_start), "col_ext": col_ext, "atom": atom,
            "data_arg": "", "scale_arg": None, "n_groups": 0, "eff_sg": 0,
        }
        if atom in (TensorAtom.BF16, TensorAtom.FP32):
            nm = f"B_S{si}"
            base_args.append(("buf_r", _atom_llvm_ty(atom)[1], nm))
            info["data_arg"] = nm
        elif atom in (TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM, TensorAtom.INT8_SYM, TensorAtom.FP8_E4M3):
            if atom in (TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM) and (col_ext % 2) != 0:
                raise ValueError(f"Packed 4-bit stratum {si} requires even col_extent, got {col_ext}")
            dnm = f"B_S{si}_DATA"
            base_args.append(("buf_r", "u8", dnm))
            info["data_arg"] = dnm
            if sg != 0:
                eff_sg = col_ext if sg < 0 else sg
                info["eff_sg"] = eff_sg
                info["n_groups"] = 1 if sg < 0 else (col_ext + eff_sg - 1) // eff_sg
                snm = f"B_S{si}_SCALE"
                base_args.append(("buf_r", "float", snm))
                info["scale_arg"] = snm
        else:
            raise ValueError(f"Unsupported multi-stratum atom: {atom!r}")
        stratum_bufs.append(info)

    base_args.append(("buf_w", o_dty, "O"))
    dyn_args = _c0_epilogue_dyn_args(base_args, plan, o_dty, [("lane", "", "lane"), ("group_u3", "", "group")])
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("n_blk", None), ("b_idx", B)), do_pfx="do_row")
    a_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab"), a_off_elems, "ab_off")

    def _emit_a_load(k_i32: str, pfx: str) -> str:
        return em.load_elem_f32("%A", em.i64_offset(a_base, k_i32, sa_k, f"{pfx}_a"), a_atom, f"{pfx}_al")

    def _emit_scale_load(scale_arg: str, s_base: str, n_groups: int, eff_sg: int, col_i32: str, pfx: str) -> str:
        if n_groups == 1:
            sc_idx = s_base
        else:
            g_i32 = (
                em.i32_lshr(col_i32, eff_sg.bit_length() - 1, f"{pfx}_g")
                if (eff_sg & (eff_sg - 1)) == 0
                else em.op(f"{pfx}_g", f"udiv i32 {col_i32}, {eff_sg}")
            )
            sc_idx = em.i64_offset(s_base, g_i32, 1, f"{pfx}_si")
        return em.load_elem_f32(f"%{scale_arg}", sc_idx, TensorAtom.FP32, f"{pfx}_sc")

    def _compute_one_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.i32_cmp("ult", n_var, N, f"{pfx}_nok")

        def _body() -> str:
            acc_cur = _F32_ZERO
            for info in stratum_bufs:
                col_start, col_ext, atom = info["col_start"], info["col_ext"], info["atom"]
                if col_ext <= 0:
                    continue
                data_buf, scale_arg = f"%{info['data_arg']}", info["scale_arg"]
                n_groups, eff_sg = info["n_groups"], info["eff_sg"]
                spfx = f"{pfx}_s{info['idx']}"
                s_base = (
                    em.linear_offset_i64([("%b_idx", N * n_groups), (n_var, n_groups)], f"{spfx}_sb")
                    if scale_arg is not None
                    else None
                )
                if atom in (TensorAtom.BF16, TensorAtom.FP32):
                    b_base = em.linear_offset_i64([("%b_idx", N * col_ext), (n_var, col_ext)], f"{spfx}_bb")

                    def _step_fp(j: str, c: tuple[str, ...]) -> tuple[str]:
                        kv = j if col_start == 0 else em.i32_add(j, col_start, f"{spfx}_kg")
                        bv = em.load_elem_f32(data_buf, em.i64_offset(b_base, j, 1, f"{spfx}_b"), atom, f"{spfx}_bl")
                        return (em.f32_fma(c[0], _emit_a_load(kv, f"{spfx}_al"), bv, f"{spfx}_f"),)

                    (acc_cur,) = em.emit_for_loop(0, col_ext, 1, _step_fp, carried=(("acc", "float", acc_cur),), pfx=spfx)
                elif atom in (TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM):
                    n_bytes = col_ext // 2
                    d_base = em.linear_offset_i64([("%b_idx", N * n_bytes), (n_var, n_bytes)], f"{spfx}_db")

                    def _step_4b(bi: str, c: tuple[str, ...]) -> tuple[str]:
                        raw = em.load_g_u8(data_buf, em.i64_offset(d_base, bi, 1, f"{spfx}_d"), f"{spfx}_rb")
                        u32 = em.op(f"{spfx}_u32", f"zext i8 {raw} to i32")
                        lo, hi = em.i32_and(u32, 15, f"{spfx}_lo"), em.i32_lshr(u32, 4, f"{spfx}_hi")
                        if atom == TensorAtom.NVFP4_E2M1:
                            w0, w1 = _emit_e2m1_decode_f32(em, lo, f"{spfx}_w0"), _emit_e2m1_decode_f32(em, hi, f"{spfx}_w1")
                        else:
                            sh0 = em.i32_shl(lo, 28, f"{spfx}_sh0", flags="")
                            sx0 = em.op(f"{spfx}_sx0", f"ashr i32 {sh0}, 28")
                            w0 = em.op(f"{spfx}_w0", f"sitofp i32 {sx0} to float")
                            sh1 = em.i32_shl(hi, 28, f"{spfx}_sh1", flags="")
                            sx1 = em.op(f"{spfx}_sx1", f"ashr i32 {sh1}, 28")
                            w1 = em.op(f"{spfx}_w1", f"sitofp i32 {sx1} to float")
                        kl0 = em.i32_shl(bi, 1, f"{spfx}_kl0")
                        if scale_arg is not None and s_base is not None:
                            sc_v = _emit_scale_load(scale_arg, s_base, n_groups, eff_sg, kl0, spfx)
                            w0, w1 = em.f32_mul(w0, sc_v, f"{spfx}_w0s"), em.f32_mul(w1, sc_v, f"{spfx}_w1s")
                        kg0 = kl0 if col_start == 0 else em.i32_add(kl0, col_start, f"{spfx}_kg0")
                        kg1 = em.i32_add(kg0, 1, f"{spfx}_kg1")
                        mid = em.f32_fma(c[0], _emit_a_load(kg0, f"{spfx}_a0"), w0, f"{spfx}_f0")
                        return (em.f32_fma(mid, _emit_a_load(kg1, f"{spfx}_a1"), w1, f"{spfx}_f1"),)

                    (acc_cur,) = em.emit_for_loop(0, n_bytes, 1, _step_4b, carried=(("acc", "float", acc_cur),), pfx=spfx)
                else:  # INT8_SYM / FP8_E4M3
                    d_base = em.linear_offset_i64([("%b_idx", N * col_ext), (n_var, col_ext)], f"{spfx}_db")

                    def _step_8b(j: str, c: tuple[str, ...]) -> tuple[str]:
                        raw = em.load_g_u8(data_buf, em.i64_offset(d_base, j, 1, f"{spfx}_d"), f"{spfx}_rb")
                        wv = (
                            em.op(f"{spfx}_wv", f"sitofp i8 {raw} to float")
                            if atom == TensorAtom.INT8_SYM
                            else _emit_e4m3_decode_f32(em, em.op(f"{spfx}_u32", f"zext i8 {raw} to i32"), f"{spfx}_fp8")
                        )
                        if scale_arg is not None and s_base is not None:
                            wv = em.f32_mul(wv, _emit_scale_load(scale_arg, s_base, n_groups, eff_sg, j, spfx), f"{spfx}_wvs")
                        kv = j if col_start == 0 else em.i32_add(j, col_start, f"{spfx}_kg")
                        return (em.f32_fma(c[0], _emit_a_load(kv, f"{spfx}_al"), wv, f"{spfx}_f"),)

                    (acc_cur,) = em.emit_for_loop(0, col_ext, 1, _step_8b, carried=(("acc", "float", acc_cur),), pfx=spfx)

            return _emit_c0_epilogue_for_col(em, acc_cur, maps, plan, n_var, o_st, o_atom, f"{pfx}_ep")

        return em.emit_if_val(n_ok, _body, _F32_ZERO, pfx=pfx), n_ok

    so_b, so_m, so_n = o_st

    def _store_col(n_var: str, val_f32: str, pfx: str) -> None:
        o_idx = em.i64_add_const(
            em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (n_var, so_n)], f"{pfx}_oi"),
            o_off_elems,
            f"{pfx}_oa",
        )
        em.store_elem_f32("%O", o_idx, val_f32, o_atom, f"{pfx}_st", coherent=plan.direct_ring_publish)

    _emit_c0_col_dispatch_and_store(em, plan, _compute_one_col, _store_col, ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c0_contract_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
    *,
    weight_micro: CodecMicroProgram | None = None,
) -> tuple[AirKernelSpec, str]:
    """Lower ``ALG_C0_COMM`` ``ContractNode`` + composable ``TileOpExpr`` epilogue & FWHT64."""
    if weight_micro is not None:
        return _lower_c0_contract_codec_kernel(prog, kernel_name, plan, weight_micro)
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    if cn.rhs.is_multi_stratum or cn.rhs.primary_atom not in (TensorAtom.BF16, TensorAtom.FP32):
        return _lower_c0_multi_stratum_contract_kernel(prog, kernel_name, plan)

    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    a_atom, b_atom, o_atom = cn.lhs.primary_atom, cn.rhs.primary_atom, _out_atom(prog)
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, b_dty, _ = _atom_llvm_ty(b_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    (sa_b, sa_m, sa_k), (sb_b, sb_n, sb_k) = _resolve_ab_strides(prog, cn, M, N, K)
    o_st = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)
    a_off, b_off = _layout_offset_elems(cn.lhs.layout), _layout_offset_elems(cn.rhs.layout)
    o_off = _layout_offset_elems(prog.epilogue.out_type.layout if prog.epilogue.out_type else None)

    dyn_args = _c0_epilogue_dyn_args(
        [("buf_r", a_dty, "A"), ("buf_r", b_dty, "B"), ("buf_w", o_dty, "O")],
        plan, o_dty, [("lane", "", "lane"), ("group_u3", "", "group")],
    )
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("n_blk", None), ("b_idx", B)), do_pfx="do_row")
    a_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab"), a_off, "ab_off")

    def _compute_one_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.i32_cmp("ult", n_var, N, f"{pfx}_nok")

        def _body() -> str:
            b_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sb_b), (n_var, sb_n)], f"{pfx}_bb"), b_off, f"{pfx}_bbo")
            val = _emit_contract_dot_f32(em, "%A", a_base, sa_k, a_atom, "%B", b_base, sb_k, b_atom, K, pfx=f"{pfx}_dot")
            return _emit_c0_epilogue_for_col(em, val, maps, plan, n_var, o_st, o_atom, f"{pfx}_ep")

        return em.emit_if_val(n_ok, _body, _F32_ZERO, pfx=pfx), n_ok

    so_b, so_m, so_n = o_st

    def _store_col(n_var: str, val_f32: str, pfx: str) -> None:
        o_idx = em.i64_add_const(
            em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (n_var, so_n)], f"{pfx}_oi"), o_off, f"{pfx}_oa"
        )
        em.store_elem_f32("%O", o_idx, val_f32, o_atom, f"{pfx}_st", coherent=plan.direct_ring_publish)

    _emit_c0_col_dispatch_and_store(em, plan, _compute_one_col, _store_col, ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _emit_c1_lse_fold_and_store(
    em: _AirFuncEmitter,
    j_start: str,
    j_end: str | int,
    elem_fn: Callable[[str], tuple[str, str]],
    out_buf: str,
    out_idx64: str,
    ret_blk: str,
    pfx: str = "lse",
) -> None:
    """Shared 32-lane strided LSE fold + SIMD butterfly reduce + lane-0 LSE store."""

    def _step(j_phi: str, c: tuple[str, ...]) -> tuple[str, str]:
        elem, guard_ok = elem_fn(j_phi)
        valid = _emit_lse_valid_i1(em, elem, guard_ok, f"{pfx}_ev")
        lm = em.f32_sel(valid, elem, _NEG_SENTINEL_F32, f"{pfx}_lm")
        ll = em.f32_sel(valid, _F32_ONE, _F32_ZERO, f"{pfx}_ll")
        return _emit_c1_lse_combine(em, c[0], c[1], lm, ll, f"{pfx}_st")

    m_acc, l_acc = em.emit_for_loop(
        j_start, j_end, 32, _step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx=pfx
    )
    fin_m, fin_l = _emit_c1_simd_butterfly_reduce(em, "online_lse", (m_acc, l_acc), f"{pfx}_bf")
    _emit_lse_lane0_store(em, out_buf, lambda: out_idx64, fin_m, fin_l, ret_blk, pfx=f"{pfx}_out")


def _emit_lse_leaf_from_fold(
    em: _AirFuncEmitter,
    j_phi: str,
    contracts: Sequence[ContractNode],
    maps: Sequence[MapCoordNode],
    h_or_x_base: str,
    x_atom: TensorAtom,
    pfx: str,
) -> tuple[str, str]:
    if contracts:
        cn = contracts[0]
        D = int(cn.k)
        w_base = em.linear_offset_i64([(j_phi, D)], f"{pfx}_wb")
        elem = _emit_contract_dot_f32(
            em, "%H", h_or_x_base, 1, cn.lhs.primary_atom, "%W", w_base, 1, cn.rhs.primary_atom, D, pfx=f"{pfx}_dot"
        )
    else:
        elem = em.load_elem_f32("%X", em.i64_offset(h_or_x_base, j_phi, 1, f"{pfx}_x"), x_atom, f"{pfx}_xl")
    guard_ok = "true"
    for mi, mnode in enumerate(maps):
        guard_ok = em.i1_and(guard_ok, _emit_affine_guard_i1(em, mnode.guard, "%m_idx", j_phi, f"{pfx}_mg{mi}"), f"{pfx}_ga{mi}")
        if mnode.expr_kind in ("softcap", "score_mod", "act"):
            elem = _emit_map_coord_value_f32(em, mnode, elem, f"{pfx}_mc{mi}")
    return elem, guard_ok


def _lower_c1_row_reduce_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Unified parameterized ``ALG_C1_LIFTED`` row reducer for ``online_lse`` and ``welford``."""
    combine_kind = prog.monoid.combine_kind
    contracts, maps = _find_nodes(prog.fold)
    has_contract = bool(contracts)
    B, M, dom_n = int(prog.batch), int(prog.m), int(prog.fold.domain_extent)
    meta = dict(prog.metadata)
    em = _AirFuncEmitter(kernel_name)

    if combine_kind == "online_lse":
        if has_contract:
            cn = contracts[0]
            dyn_args: tuple[tuple[str, str, str], ...] = (
                ("buf_r", _atom_llvm_ty(cn.lhs.primary_atom)[1], "H"),
                ("buf_r", _atom_llvm_ty(cn.rhs.primary_atom)[1], "W"),
                ("buf_w", "float", "LSE"), ("lane", "", "lane"), ("group_u2", "", "group"),
            )
            x_atom = TensorAtom.FP32
        else:
            x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
            dyn_args = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", "float", "LSE"), ("lane", "", "lane"), ("group_u2", "", "group"))
        ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
        row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
        base = (
            em.linear_offset_i64([("%b_idx", M * int(contracts[0].k)), ("%m_idx", int(contracts[0].k))], "hb")
            if has_contract
            else em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")
        )
        _emit_c1_lse_fold_and_store(
            em, "%lane", dom_n, lambda j: _emit_lse_leaf_from_fold(em, j, contracts, maps, base, x_atom, "lse"),
            "%LSE", row_flat, ret_blk, "lse",
        )
        return em.finish_kernel(dyn_args, ret_blk)

    if combine_kind != "welford":
        raise ValueError(f"Unsupported C1 row-reduce combine_kind: {combine_kind!r}")

    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    dyn_args = (
        ("buf_r", _atom_llvm_ty(x_atom)[1], "X"),
        ("buf_w", _atom_llvm_ty(o_atom)[1], "Y"),
        ("buf_w", "float", "MEAN"),
        ("buf_w", "float", "VAR"),
        ("lane", "", "lane"),
        ("group_u2", "", "group"),
    )
    ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
    row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
    x_base = em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")

    def _wlf_step(j: str, c: tuple[str, ...]) -> tuple[str, str, str]:
        elem, guard_ok = _emit_lse_leaf_from_fold(em, j, (), maps, x_base, x_atom, "wlf")
        lc = _F32_ONE if guard_ok == "true" else em.f32_sel(guard_ok, _F32_ONE, _F32_ZERO, "lc")
        lmu = elem if guard_ok == "true" else em.f32_sel(guard_ok, elem, _F32_ZERO, "lmu")
        return _emit_c1_welford_combine(em, c[0], c[1], c[2], lc, lmu, _F32_ZERO, "wlf_s")

    c_acc, mu_acc, m2_acc = em.emit_for_loop(
        "%lane", dom_n, 32, _wlf_step,
        carried=(("c", "float", _F32_ZERO), ("mu", "float", _F32_ZERO), ("m2", "float", _F32_ZERO)),
        pfx="wlf",
    )
    fin_c, fin_mu, fin_m2 = _emit_c1_simd_butterfly_reduce(em, "welford", (c_acc, mu_acc, m2_acc), "wlf_bf")
    var_f = em.f32_div(fin_m2, em.air_fmax(fin_c, _F32_ONE, "csafe"), "var")
    eps = float(meta.get("eps", dict(prog.epilogue.params).get("eps", 1e-5)))
    inv_std = em.air_f32("fast_rsqrt", em.f32_add(var_f, _f32_llvm_hex(eps), "veps"), pfx="istd")

    em.emit_if(
        em.i32_cmp("eq", "%lane", 0, "isl0"),
        lambda: (
            em.store_elem_f32("%MEAN", row_flat, fin_mu, TensorAtom.FP32, "stmu"),
            em.store_elem_f32("%VAR", row_flat, var_f, TensorAtom.FP32, "stvr"),
        ),
        pfx="stmv",
    )

    def _norm_step(k2: str, _: tuple[str, ...]) -> None:
        xi2 = em.i64_offset(x_base, k2, 1, "xi2")
        normv = em.f32_mul(em.f32_sub(em.load_elem_f32("%X", xi2, x_atom, "x2"), fin_mu, "cent"), inv_std, "nv")
        em.store_elem_f32("%Y", xi2, _emit_fused_epilogue_f32(em, normv, plan, pfx="wep"), o_atom, "sty")

    em.emit_for_loop("%lane", dom_n, 32, _norm_step, pfx="p2", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c1_online_softmax_codec_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan | None,
    kv_micro: CodecMicroProgram,
    *,
    is_split_stage1: bool = False,
) -> tuple[AirKernelSpec, str]:
    """Lower ``ALG_C1_LIFTED`` ``online_softmax`` (or Split-KV Stage 1) with spliced ``CodecMicroIR`` K/V decode."""
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"online_softmax program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None
    meta = dict(prog.metadata)
    B, Q_len, KV_len, D_k, D_v = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k), int(pv_node.n)
    if D_k <= 0 or (D_k % 64) != 0 or D_v <= 0 or (D_v % 64) != 0:
        raise ValueError(f"Codec-fused online_softmax requires D_k and D_v multiples of 64, got D_k={D_k}, D_v={D_v}")
    dk_blocks, dv_blocks = D_k // 64, D_v // 64
    save_lse = True if is_split_stage1 else _save_lse_flag(prog)

    q_atom = qk_node.lhs.primary_atom
    o_atom = TensorAtom.FP32 if is_split_stage1 else _out_atom(prog)
    em = _AirFuncEmitter(kernel_name)
    if is_split_stage1:
        splits = max(1, int(meta.get("split_factor", prog.fold.split_factor)))
        chunk = max(1, int(meta.get("split_chunk", math.ceil(KV_len / splits))))
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", _atom_llvm_ty(q_atom)[1], "Q"),
            *_codec_air_dyn_args(kv_micro, "K_"),
            *_codec_air_dyn_args(kv_micro, "V_"),
            ("buf_w", "float", "PARTIAL_O"),
            ("buf_w", "float", "PARTIAL_LSE"),
            ("lane", "", "lane"),
            ("group_u3", "", "group"),
        )
        ret_blk = em.extract_group_and_guard(3, (("q_idx", Q_len), ("s_idx", splits), ("b_idx", B)), do_pfx="do_q")
        k_start: str | int = em.i32_mul("%s_idx", chunk, "k_start")
        k_eraw = em.i32_add(k_start, chunk, "k_eraw")
        k_end: str | int = em.i32_sel(em.i32_cmp("ult", k_eraw, KV_len, "k_lt"), k_eraw, KV_len, "k_end")
        o_buf, lse_buf = "%PARTIAL_O", "%PARTIAL_LSE"
        o_base = em.linear_offset_i64([("%b_idx", splits * Q_len * D_v), ("%s_idx", Q_len * D_v), ("%q_idx", D_v)], "pob")

        def lse_idx_fn() -> str:
            return em.linear_offset_i64([("%b_idx", splits * Q_len), ("%s_idx", Q_len), ("%q_idx", 1)], "pli")
    else:
        dyn_args_l: list[tuple[str, str, str]] = [
            ("buf_r", _atom_llvm_ty(q_atom)[1], "Q"),
            *_codec_air_dyn_args(kv_micro, "K_"),
            *_codec_air_dyn_args(kv_micro, "V_"),
            ("buf_w", _atom_llvm_ty(o_atom)[1], "O"),
        ]
        if save_lse:
            dyn_args_l.append(("buf_w", "float", "LSE"))
        dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
        dyn_args = tuple(dyn_args_l)
        ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")
        k_start, k_end = 0, KV_len
        o_buf, lse_buf = "%O", "%LSE"
        o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")

        def lse_idx_fn() -> str:
            return em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei")

    q_base = em.linear_offset_i64([("%b_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    k_b_blk_base = em.linear_offset_i64([("%b_idx", KV_len * dk_blocks)], "kbb")
    v_b_blk_base = em.linear_offset_i64([("%b_idx", KV_len * dv_blocks)], "vbb")
    lane2 = em.i32_shl("%lane", 1, "lane2")
    lane2_1 = em.i32_or(lane2, 1, "lane2_1")
    o_slots_a, o_slots_b = em.alloc_f32_slots(dv_blocks, "oa_reg"), em.alloc_f32_slots(dv_blocks, "ob_reg")
    k_tg_lut = _preload_codec_lut_to_tg(em, kv_micro, "K_", pfx="klut")
    v_tg_lut = _preload_codec_lut_to_tg(em, kv_micro, "V_", pfx="vlut")

    def _kv_step(k_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        guard_ok = _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "attn_g") if score_map else "true"

        def _do_kv() -> tuple[str, str]:
            k_row = em.i64_offset(k_b_blk_base, k_phi, dk_blocks, "krb")
            score = _emit_codec_qk_dot(em, q_base, q_atom, kv_micro, k_row, dk_blocks, lane2, lane2_1, "cqk", tg_lut_ptrs=k_tg_lut)
            if score_map is not None:
                score = _emit_map_coord_value_f32(em, score_map, score, "smod")
            m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, m_cur, l_cur, score, "sm")
            v_row = em.i64_offset(v_b_blk_base, k_phi, dv_blocks, "vrb")
            _emit_codec_pv_accum(em, kv_micro, v_row, dv_blocks, o_slots_a, o_slots_b, alpha, p_val, "cpv", tg_lut_ptrs=v_tg_lut)
            return m_new, l_new

        return em.emit_if_vals(guard_ok, _do_kv, (("float", m_cur), ("float", l_cur)), pfx="kvg")

    m_fin, l_fin = em.emit_for_loop(
        k_start, k_end, 1, _kv_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="kv"
    )
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, "inv")
    _emit_codec_o_slots_store(
        em, o_slots_a, o_slots_b, o_base, o_atom, inv_l, dv_blocks, lane2, lane2_1, plan, "ost", o_buf=o_buf
    )
    if save_lse:
        _emit_lse_lane0_store(
            em, lse_buf, lse_idx_fn,
            m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx="stlse",
        )
    else:
        em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c1_online_softmax_dual_view_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower Gemma-4 ``DualViewPayloadMorphism`` FlashAttention over ONE shared pool ``U``."""
    dv = prog.dual_view_kv
    if dv is None:
        raise ValueError(f"Dual-view lowerer requires prog.dual_view_kv, got None on {prog.name!r}")
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"Dual-view online_softmax program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None

    B, Q_len, KV_len, D = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k)
    if D != int(pv_node.n):
        raise ValueError(f"Dual-view attention requires D_k == D_v, got {D} vs {pv_node.n}")
    if (D % 2) != 0:
        raise ValueError(f"Dual-view attention requires even head dim D, got D={D}")
    half_d, save_lse = D // 2, _save_lse_flag(prog)
    n_pair_iters = (half_d + 31) // 32

    q_atom, u_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, _out_atom(prog)
    wk_atom = prog.inputs[2].primary_atom if (dv.apply_k_norm and len(prog.inputs) >= 3) else TensorAtom.FP32

    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), ("buf_r", _atom_llvm_ty(u_atom)[1], "U")]
    if dv.apply_k_norm:
        dyn_args_l.append(("buf_r", _atom_llvm_ty(wk_atom)[1], "W_K"))
    dyn_args_l.append(("buf_w", _atom_llvm_ty(o_atom)[1], "O"))
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    sram_u_layout: LayoutMorphism | None = None
    for sname, lm in prog.sram_layouts:
        if sname in (f"s_{dv.shared_pool_name}", "s_U", "s_K", "s_V"):
            span = 1 << (lm.swizzle_base + lm.swizzle_bits)
            if lm.swizzle_bits > 0 and lm.swizzle_base >= 2 and lm.swizzle_shift >= (lm.swizzle_base + lm.swizzle_bits) and ((D * 4) % span) == 0:
                sram_u_layout = replace(lm, elem_bytes=4)
                break

    em = _AirFuncEmitter(kernel_name)
    tg_u_sym = em.add_tg_array("dv_u", D, "float") if sram_u_layout is not None else None
    ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")

    q_base = em.linear_offset_i64([("%b_idx", Q_len * D), ("%q_idx", D)], "qb")
    u_b_base = em.linear_offset_i64([("%b_idx", KV_len * D)], "ub")
    o_base = em.linear_offset_i64([("%b_idx", Q_len * D), ("%q_idx", D)], "ob")
    o_slots_0, o_slots_1 = em.alloc_f32_slots(n_pair_iters, "o0_reg"), em.alloc_f32_slots(n_pair_iters, "o1_reg")
    neg_log2_theta_over_d = _f32_llvm_hex(-2.0 * math.log2(float(dv.rope_theta)) / float(D))

    def _pair_dims(p_var: str, pfx: str) -> tuple[str, str]:
        if dv.rope_layout == "half":
            return p_var, em.i32_add(p_var, half_d, f"{pfx}_d1")
        d0 = em.i32_shl(p_var, 1, f"{pfx}_d0")
        return d0, em.i32_or(d0, 1, f"{pfx}_d1")

    def _kv_step(k_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        guard_ok = _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "dv_g") if score_map else "true"

        def _do_kv() -> tuple[str, str]:
            u_row = em.i64_offset(u_b_base, k_phi, D, "ur")
            pairs: list[tuple[str, str, str, str, str, str]] = []
            sq_acc = _F32_ZERO
            # Pass A: load shared payload U once and accumulate sum(u^2) for RMSNorm
            for pi in range(n_pair_iters):
                p_var = "%lane" if pi == 0 else em.i32_add("%lane", pi * 32, f"p_{pi}")
                p_ok = em.i32_cmp("ult", p_var, half_d, f"pok_{pi}")
                d0_v, d1_v = _pair_dims(p_var, f"pd{pi}")

                def _ld_u(d0: str = d0_v, d1: str = d1_v, i: int = pi) -> tuple[str, str]:
                    u0 = em.load_elem_f32("%U", em.i64_offset(u_row, d0, 1, f"ui0_{i}"), u_atom, f"u0_{i}")
                    u1 = em.load_elem_f32("%U", em.i64_offset(u_row, d1, 1, f"ui1_{i}"), u_atom, f"u1_{i}")
                    if tg_u_sym is not None and sram_u_layout is not None:
                        s0 = em.zext32(_emit_layout_swizzle_elem_offset(em, sram_u_layout, d0, f"swu0_{i}"), f"sw0_{i}")
                        s1 = em.zext32(_emit_layout_swizzle_elem_offset(em, sram_u_layout, d1, f"swu1_{i}"), f"sw1_{i}")
                        em.tg_store_f32(tg_u_sym, D, s0, u0, f"tus0_{i}")
                        em.tg_store_f32(tg_u_sym, D, s1, u1, f"tus1_{i}")
                        u0, u1 = em.tg_load_f32(tg_u_sym, D, s0, f"tul0_{i}"), em.tg_load_f32(tg_u_sym, D, s1, f"tul1_{i}")
                    return u0, u1

                u0_v, u1_v = em.emit_if_vals(p_ok, _ld_u, (("float", _F32_ZERO), ("float", _F32_ZERO)), pfx=f"lu{pi}")
                pairs.append((p_var, p_ok, d0_v, d1_v, u0_v, u1_v))
                if dv.apply_k_norm:
                    sqp = em.f32_add(em.f32_mul(u0_v, u0_v, f"sq0_{pi}"), em.f32_mul(u1_v, u1_v, f"sq1_{pi}"), f"sqp_{pi}")
                    sq_acc = sqp if sq_acc == _F32_ZERO else em.f32_add(sq_acc, sqp, f"sqn_{pi}")

            inv_rms = None
            if dv.apply_k_norm:
                mean_sq = em.f32_mul(em.air_f32("simd_sum", sq_acc, attr="#15", pfx="rsq"), _f32_llvm_hex(1.0 / float(D)), "msq")
                inv_rms = em.air_f32("fast_rsqrt", em.f32_add(mean_sq, _f32_llvm_hex(float(dv.norm_eps)), "meps"), pfx="irms")

            # Pass B: materialize K = RoPE(RMSNorm(U, W_K)) on the fly & dot with Q
            k_pos_f = em.op("kpos_f", f"uitofp i32 {k_phi} to float") if dv.apply_k_rope else None
            dot_acc = _F32_ZERO
            for pi, (p_var, p_ok, d0_v, d1_v, u0_v, u1_v) in enumerate(pairs):
                def _dot_pair(pv: str = p_var, d0: str = d0_v, d1: str = d1_v, u0: str = u0_v, u1: str = u1_v, i: int = pi) -> str:
                    d0_64, d1_64 = em.zext32(d0, f"kd0_{i}"), em.zext32(d1, f"kd1_{i}")
                    k0, k1 = u0, u1
                    if dv.apply_k_norm and inv_rms is not None:
                        k0 = em.f32_mul(em.f32_mul(k0, inv_rms, f"kn0_{i}"), em.load_elem_f32("%W_K", d0_64, wk_atom, f"wk0_{i}"), f"kw0_{i}")
                        k1 = em.f32_mul(em.f32_mul(k1, inv_rms, f"kn1_{i}"), em.load_elem_f32("%W_K", d1_64, wk_atom, f"wk1_{i}"), f"kw1_{i}")
                    if dv.apply_k_rope and k_pos_f is not None:
                        pf = em.op(f"pf_{i}", f"uitofp i32 {pv} to float")
                        invf = em.air_f32("fast_exp2", em.f32_mul(pf, neg_log2_theta_over_d, f"ea_{i}"), pfx=f"if_{i}")
                        ang = em.f32_mul(k_pos_f, invf, f"ang_{i}")
                        if dv.rope_inverse:
                            ang = em.f32_neg(ang, f"nang_{i}")
                        cos_a, sin_a = _emit_fast_sincos_f32(em, ang, f"rp{i}")
                        rk0 = em.f32_sub(em.f32_mul(k0, cos_a, f"k0c_{i}"), em.f32_mul(k1, sin_a, f"k1s_{i}"), f"rk0_{i}")
                        rk1 = em.f32_add(em.f32_mul(k0, sin_a, f"k0s_{i}"), em.f32_mul(k1, cos_a, f"k1c_{i}"), f"rk1_{i}")
                        k0, k1 = rk0, rk1
                    q0 = em.load_elem_f32("%Q", em.i64_add(q_base, d0_64, f"qi0_{i}"), q_atom, f"q0_{i}")
                    q1 = em.load_elem_f32("%Q", em.i64_add(q_base, d1_64, f"qi1_{i}"), q_atom, f"q1_{i}")
                    return em.f32_add(em.f32_mul(q0, k0, f"dp0_{i}"), em.f32_mul(q1, k1, f"dp1_{i}"), f"dpp_{i}")

                dp_v = em.emit_if_val(p_ok, _dot_pair, _F32_ZERO, pfx=f"dvp{pi}")
                dot_acc = dp_v if dot_acc == _F32_ZERO else em.f32_add(dot_acc, dp_v, f"dn_{pi}")

            score = em.air_f32("simd_sum", dot_acc, attr="#15", pfx="qk_sc")
            if score_map is not None:
                score = _emit_map_coord_value_f32(em, score_map, score, "smod")
            m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, m_cur, l_cur, score, "sm")
            # Pass C: V = U directly from already-loaded u0/u1
            for pi, (_, _, _, _, u0_v, u1_v) in enumerate(pairs):
                _emit_slot_rescale_fma(em, o_slots_0[pi], alpha, p_val, u0_v, f"pv0_{pi}")
                _emit_slot_rescale_fma(em, o_slots_1[pi], alpha, p_val, u1_v, f"pv1_{pi}")
            return m_new, l_new

        return em.emit_if_vals(guard_ok, _do_kv, (("float", m_cur), ("float", l_cur)), pfx="kvg")

    m_fin, l_fin = em.emit_for_loop(
        0, KV_len, 1, _kv_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="kv"
    )
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, "inv")
    for pi in range(n_pair_iters):
        p_var = "%lane" if pi == 0 else em.i32_add("%lane", pi * 32, f"op_{pi}")
        p_ok = em.i32_cmp("ult", p_var, half_d, f"opok_{pi}")

        def _store_pair(pv: str = p_var, i: int = pi) -> None:
            sd0, sd1 = _pair_dims(pv, f"osd{i}")
            for slot, dv_var, tag in ((o_slots_0[i], sd0, f"0_{i}"), (o_slots_1[i], sd1, f"1_{i}")):
                on = _emit_fused_epilogue_f32(em, em.f32_mul(em.load_slot(slot, f"ov_{tag}"), inv_l, f"on_{tag}"), plan, pfx=f"oep{tag}")
                em.store_elem_f32("%O", em.i64_offset(o_base, dv_var, 1, f"oi_{tag}"), on, o_atom, f"sto{tag}")

        em.emit_if(p_ok, _store_pair, pfx=f"stop{pi}")

    if save_lse:
        _emit_lse_lane0_store(
            em, "%LSE", lambda: em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei"),
            m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx="stlse",
        )
    else:
        em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _emit_c1_online_softmax_streaming(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan | None,
    *,
    is_split_stage1: bool = False,
) -> tuple[AirKernelSpec, str]:
    """Shared streaming ``C1_ONLINE_SOFTMAX`` kernel builder for plain FlashAttention and Split-KV Stage 1."""
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"online_softmax program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None
    meta = dict(prog.metadata)

    B, Q_len, KV_len, D_k, D_v = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k), int(pv_node.n)
    q_atom, k_atom, v_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom
    o_atom = TensorAtom.FP32 if is_split_stage1 else _out_atom(prog)
    save_lse = True if is_split_stage1 else _save_lse_flag(prog)

    em = _AirFuncEmitter(kernel_name)
    if is_split_stage1:
        splits = max(1, int(meta.get("split_factor", prog.fold.split_factor)))
        chunk = max(1, int(meta.get("split_chunk", math.ceil(KV_len / splits))))
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", _atom_llvm_ty(q_atom)[1], "Q"),
            ("buf_r", _atom_llvm_ty(k_atom)[1], "K"),
            ("buf_r", _atom_llvm_ty(v_atom)[1], "V"),
            ("buf_w", "float", "PARTIAL_O"),
            ("buf_w", "float", "PARTIAL_LSE"),
            ("lane", "", "lane"),
            ("group_u3", "", "group"),
        )
        ret_blk = em.extract_group_and_guard(3, (("q_idx", Q_len), ("s_idx", splits), ("b_idx", B)), do_pfx="do_q")
        k_start: str | int = em.i32_mul("%s_idx", chunk, "k_start")
        k_eraw = em.i32_add(k_start, chunk, "k_eraw")
        k_end: str | int = em.i32_sel(em.i32_cmp("ult", k_eraw, KV_len, "k_lt"), k_eraw, KV_len, "k_end")
        o_buf, lse_buf = "%PARTIAL_O", "%PARTIAL_LSE"
        o_base = em.linear_offset_i64([("%b_idx", splits * Q_len * D_v), ("%s_idx", Q_len * D_v), ("%q_idx", D_v)], "pob")

        def lse_idx_fn() -> str:
            return em.linear_offset_i64([("%b_idx", splits * Q_len), ("%s_idx", Q_len), ("%q_idx", 1)], "pli")
    else:
        dyn_args_l: list[tuple[str, str, str]] = [
            ("buf_r", _atom_llvm_ty(q_atom)[1], "Q"),
            ("buf_r", _atom_llvm_ty(k_atom)[1], "K"),
            ("buf_r", _atom_llvm_ty(v_atom)[1], "V"),
            ("buf_w", _atom_llvm_ty(o_atom)[1], "O"),
        ]
        if save_lse:
            dyn_args_l.append(("buf_w", "float", "LSE"))
        dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
        dyn_args = tuple(dyn_args_l)
        ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")
        k_start, k_end = 0, KV_len
        o_buf, lse_buf = "%O", "%LSE"
        o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")

        def lse_idx_fn() -> str:
            return em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei")

    q_base = em.linear_offset_i64([("%b_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    k_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_k)], "kb")
    v_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_v)], "vb")
    n_d_iters = (D_v + 31) // 32
    o_slots = em.alloc_f32_slots(n_d_iters, "o_reg")

    def _kv_step(k_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        guard_ok = _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "attn_g") if score_map else "true"

        def _do_kv() -> tuple[str, str]:
            k_row = em.i64_offset(k_b_base, k_phi, D_k, "kr")
            score = _emit_contract_dot_f32(
                em, "%Q", q_base, 1, q_atom, "%K", k_row, 1, k_atom, D_k, cooperative_simd=True, pfx="qk"
            )
            if score_map is not None:
                score = _emit_map_coord_value_f32(em, score_map, score, "smod")
            m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, m_cur, l_cur, score, "sm")
            v_row = em.i64_offset(v_b_base, k_phi, D_v, "vr")
            for di in range(n_d_iters):
                d_var = "%lane" if di == 0 else em.i32_add("%lane", di * 32, f"dv_{di}")
                em.emit_if(
                    em.i32_cmp("ult", d_var, D_v, f"dok_{di}"),
                    lambda dv=d_var, i=di: _emit_slot_rescale_fma(
                        em, o_slots[i], alpha, p_val, em.load_elem_f32("%V", em.i64_offset(v_row, dv, 1, f"vi_{i}"), v_atom, f"v{i}"), f"pv{i}"
                    ),
                    pfx=f"pv_{di}",
                )
            return m_new, l_new

        return em.emit_if_vals(guard_ok, _do_kv, (("float", m_cur), ("float", l_cur)), pfx="kvg")

    m_fin, l_fin = em.emit_for_loop(
        k_start, k_end, 1, _kv_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="kv"
    )
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, "inv")
    _emit_o_slots_store(em, o_slots, o_base, o_buf, o_atom, inv_l, D_v, None if is_split_stage1 else plan, "ost")
    if save_lse:
        _emit_lse_lane0_store(em, lse_buf, lse_idx_fn, m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx="stlse")
    else:
        em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c1_online_softmax_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
    *,
    kv_micro: CodecMicroProgram | None = None,
) -> tuple[AirKernelSpec, str]:
    """Lower ``ALG_C1_LIFTED`` ``online_softmax`` (streaming Q@K^T -> guard/softcap -> rescale -> P@V)."""
    if kv_micro is not None:
        return _lower_c1_online_softmax_codec_kernel(prog, kernel_name, plan, kv_micro)
    if prog.dual_view_kv is not None:
        return _lower_c1_online_softmax_dual_view_kernel(prog, kernel_name, plan)
    return _emit_c1_online_softmax_streaming(prog, kernel_name, plan, is_split_stage1=False)


def _lower_c2_affine_scan_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Native Apple M5 Max AIR lowering of ``ALG_C2_INTERVAL`` ``affine_scan`` (fwd/rev, scalar/diag, FWHT64)."""
    meta, ep_params = dict(prog.metadata), dict(prog.epilogue.params)
    _, maps = _find_nodes(prog.fold)
    map_params = dict(maps[0].params) if maps else {}

    B, L, D = int(prog.batch), int(prog.fold.domain_extent), int(prog.n)
    is_scalar = bool(prog.monoid.is_block_scalar_gain)
    is_rev = str(meta.get("scan_direction", ep_params.get("direction", map_params.get("direction", "forward")))) != "forward"
    inclusive = bool(meta.get("inclusive", ep_params.get("inclusive", True)))

    a_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.FP32
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else TensorAtom.BF16
    y_atom = _out_atom(prog, b_atom)

    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", _atom_llvm_ty(a_atom)[1], "A"),
        ("buf_r", _atom_llvm_ty(b_atom)[1], "B"),
        ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"),
        ("lane", "", "lane"),
        ("group_u2", "", "group"),
    )
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("d_blk", None), ("b_idx", B)), do_pfx="do_b")
    a_b_base = em.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], "ab")
    b_b_base = em.linear_offset_i64([("%b_idx", L * D)], "bb")

    def _step_time_and_a(step_phi: str, d64_list: Sequence[str], pfx: str) -> tuple[str, list[str]]:
        t_v = em.i32_sub(L - 1, step_phi, f"{pfx}_t") if is_rev else step_phi
        t64 = em.zext32(t_v, f"{pfx}_t64")
        if is_rev:
            is_last = em.i32_cmp("eq", step_phi, 0, f"{pfx}_isl")
            a_t64 = em.zext32(em.i32_sel(is_last, L - 1, em.i32_add(t_v, 1, f"{pfx}_tp1"), f"{pfx}_at"), f"{pfx}_at64")
        else:
            is_last, a_t64 = None, t64

        if is_scalar:
            av = em.load_elem_f32("%A", em.i64_add(a_b_base, a_t64, f"{pfx}_ai"), a_atom, f"{pfx}_a")
            if is_last is not None:
                av = em.f32_sel(is_last, _F32_ZERO, av, f"{pfx}_av")
            return t64, [av] * len(d64_list)

        a_row = em.i64_add(a_b_base, em.i64_mul(a_t64, D, f"{pfx}_ao"), f"{pfx}_arb")
        avs: list[str] = []
        for ci, d64 in enumerate(d64_list):
            av = em.load_elem_f32("%A", em.i64_add(a_row, d64, f"{pfx}_ai{ci}"), a_atom, f"{pfx}_a{ci}")
            if is_last is not None:
                av = em.f32_sel(is_last, _F32_ZERO, av, f"{pfx}_av{ci}")
            avs.append(av)
        return t64, avs

    if plan.emit_fwht64:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %d_base = shl nuw i32 %d_blk, 6")
        em.emit("  %d0 = add nuw i32 %d_base, %lane2")
        em.emit("  %d1 = or i32 %d0, 1")
        ok0, ok1 = em.i32_cmp("ult", "%d0", D, "ok0"), em.i32_cmp("ult", "%d1", D, "ok1")
        d0_64 = em.zext32(em.i32_sel(ok0, "%d0", 0, "d0c"), "d0_64")
        d1_64 = em.zext32(em.i32_sel(ok1, "%d1", 0, "d1c"), "d1_64")

        def _fw_step(st_phi: str, c: tuple[str, ...]) -> tuple[str, str]:
            t64, (av0, av1) = _step_time_and_a(st_phi, (d0_64, d1_64), "fw")
            b_rb = em.i64_add(b_b_base, em.i64_mul(t64, D, "brow"), "brb")
            bi0, bi1 = em.i64_add(b_rb, d0_64, "bi0"), em.i64_add(b_rb, d1_64, "bi1")
            b0 = em.f32_sel(ok0, em.load_elem_f32("%B", bi0, b_atom, "fb0"), _F32_ZERO, "b0m")
            b1 = em.f32_sel(ok1, em.load_elem_f32("%B", bi1, b_atom, "fb1"), _F32_ZERO, "b1m")
            h0_n = em.f32_add(em.f32_mul(av0, c[0], "ah0"), b0, "h0n")
            h1_n = em.f32_add(em.f32_mul(av1, c[1], "ah1"), b1, "h1n")
            fw_ir, z0, z1 = _emit_fwht64_ssa(h0_n, h1_n, "%lane", "scan_fw", apply_sign=True)
            em.emit_block(fw_ir)
            em.emit_if(ok0, lambda: em.store_elem_f32("%Y", bi0, z0, y_atom, "fs0"), pfx="fst0")
            em.emit_if(ok1, lambda: em.store_elem_f32("%Y", bi1, z1, y_atom, "fs1"), pfx="fst1")
            return h0_n, h1_n

        em.emit_for_loop(
            0, L, 1, _fw_step, carried=(("h0", "float", _F32_ZERO), ("h1", "float", _F32_ZERO)), pfx="fw", done_lbl=ret_blk
        )
    else:
        em.emit("  %d_base = shl nuw i32 %d_blk, 5")
        em.emit("  %d_idx = add nuw i32 %d_base, %lane")
        d_ok = em.i32_cmp("ult", "%d_idx", D, "sc_dok")

        def _do_lane() -> None:
            d64 = em.zext32("%d_idx", "sc_d64")

            def _sc_step(step_phi: str, c: tuple[str, ...]) -> tuple[str]:
                t64, (av,) = _step_time_and_a(step_phi, (d64,), "sc")
                bd_idx = em.i64_add(em.i64_add(b_b_base, em.i64_mul(t64, D, "bdo"), "bdb"), d64, "bdi")
                bv = em.load_elem_f32("%B", bd_idx, b_atom, "sc_b")
                ah = em.f32_mul(av, c[0], "sc_ah")
                h_nxt = em.f32_add(ah, bv, "sc_hn")
                out_v = h_nxt if inclusive else (ah if is_rev else c[0])
                em.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em, out_v, plan, pfx="sc_ep"), y_atom, "sc_st")
                return (h_nxt,)

            em.emit_for_loop(0, L, 1, _sc_step, carried=(("h", "float", _F32_ZERO),), pfx="sc")

        em.emit_if(d_ok, _do_lane, pfx="scl", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c2_matrix_scan_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Native Apple M5 Max AIR lowering of ``ALG_C2_INTERVAL`` ``matrix_scan`` (Dense & Compact-WY)."""
    meta = dict(prog.metadata)
    B = int(prog.batch)
    L = int(meta.get("seq_len", prog.fold.domain_extent))
    Dk, Dv = int(meta.get("D_k", prog.m)), int(meta.get("D_v", prog.n))
    wy_rank = int(meta.get("wy_rank", 0))
    is_rev = str(meta.get("scan_direction", "forward")) == "reverse"

    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, in_atom)
    _, in_dty, _ = _atom_llvm_ty(in_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    em = _AirFuncEmitter(kernel_name)
    sm_s, sm_n = em.add_tg_array("ms_s", Dk, "float"), em.add_tg_array("ms_n", Dk, "float")
    sm_u = em.add_tg_array("ms_u", max(1, wy_rank), "float") if wy_rank > 0 else ""

    if wy_rank > 0:
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", in_dty, "WY_W"), ("buf_r", in_dty, "WY_Y"), ("buf_r", in_dty, "B_IN"),
            ("buf_w", o_dty, "S_OUT"), ("lane", "", "lane"), ("group_u2", "", "group"),
        )
    else:
        dyn_args = (
            ("buf_r", in_dty, "A_MAT"), ("buf_r", in_dty, "B_IN"),
            ("buf_w", o_dty, "S_OUT"), ("lane", "", "lane"), ("group_u2", "", "group"),
        )

    ret_blk = em.extract_group_and_guard(2, (("dv_idx", Dv), ("b_idx", B)), do_pfx="do_col")
    dv64 = em.zext32("%dv_idx", "dv64")
    s_b_base = em.linear_offset_i64([("%b_idx", L * Dk * Dv)], "sb")
    t_mat_base = em.linear_offset_i64([("%b_idx", L * Dk * (wy_rank if wy_rank > 0 else Dk))], "tmb")

    # Zero-initialize sm_s[0..Dk-1]
    em.emit_for_loop("%lane", Dk, 32, lambda zr, _: em.tg_store_f32(sm_s, Dk, em.zext32(zr, "zr64"), _F32_ZERO, "z"), pfx="z")
    em.barrier()

    def _emit_row_finish(rr64: str, trans_v: str, s_t_base: str, pfx: str) -> None:
        b_ri = em.i64_add(em.i64_add(s_t_base, em.i64_mul(rr64, Dv, f"{pfx}_ro"), f"{pfx}_rb"), dv64, f"{pfx}_ri")
        s_new = em.f32_add(trans_v, em.load_elem_f32("%B_IN", b_ri, in_atom, f"{pfx}_bi"), f"{pfx}_sn")
        em.store_elem_f32("%S_OUT", b_ri, _emit_fused_epilogue_f32(em, s_new, plan, pfx=f"{pfx}_ep"), o_atom, f"{pfx}_so")
        em.tg_store_f32(sm_n, Dk, rr64, s_new, f"{pfx}_np")

    def _time_step(step: str, _: tuple[str, ...]) -> None:
        is_first = em.i32_cmp("eq", step, 0, "isfirst")
        if is_rev:
            t_cur = em.i32_sub(L - 1, step, "tcur")
            a_t = em.i32_sel(is_first, L - 1, em.i32_add(t_cur, 1, "tp1"), "at")
        else:
            t_cur, a_t = step, step
        s_t_base = em.i64_offset(s_b_base, t_cur, Dk * Dv, "st")
        a_t64 = em.zext32(a_t, "at64")

        if wy_rank > 0:
            wy_t_base = em.i64_add(t_mat_base, em.i64_mul(a_t64, Dk * wy_rank, "wyto"), "wytb")
            right_buf, left_buf = ("%WY_W", "%WY_Y") if is_rev else ("%WY_Y", "%WY_W")

            def _stage1_u(uk: str, _: tuple[str, ...]) -> None:
                uk64 = em.zext32(uk, "uk64")

                def _ur_dot(ur: str, c: tuple[str, ...]) -> tuple[str]:
                    ur64 = em.zext32(ur, "ur64")
                    sv = em.tg_load_f32(sm_s, Dk, ur64, "usv")
                    ry_i = em.i64_add(em.i64_add(wy_t_base, em.i64_mul(ur64, wy_rank, "ryr"), "ryb"), uk64, "ryi")
                    return (em.f32_fma(c[0], em.load_elem_f32(right_buf, ry_i, in_atom, "ry"), sv, "uf"),)

                (u_acc,) = em.emit_for_loop(0, Dk, 1, _ur_dot, carried=(("acc", "float", _F32_ZERO),), pfx="ur")
                em.tg_store_f32(sm_u, wy_rank, uk64, u_acc, "us")

            em.emit_for_loop("%lane", wy_rank, 32, _stage1_u, pfx="u")
            em.barrier()

            def _stage2_wy(rr: str, _: tuple[str, ...]) -> None:
                rr64 = em.zext32(rr, "rr64")
                lw_row = em.i64_add(wy_t_base, em.i64_mul(rr64, wy_rank, "lwr"), "lwb")

                def _wk_dot(wk: str, c: tuple[str, ...]) -> tuple[str]:
                    wk64 = em.zext32(wk, "wk64")
                    uv = em.tg_load_f32(sm_u, wy_rank, wk64, "uv")
                    return (em.f32_fma(c[0], em.load_elem_f32(left_buf, em.i64_add(lw_row, wk64, "lwi"), in_atom, "lw"), uv, "wf"),)

                (w_acc,) = em.emit_for_loop(0, wy_rank, 1, _wk_dot, carried=(("acc", "float", _F32_ZERO),), pfx="wk")
                trans_v = em.f32_sel(is_first, _F32_ZERO, em.f32_sub(em.tg_load_f32(sm_s, Dk, rr64, "sv2"), w_acc, "traw"), "tv")
                _emit_row_finish(rr64, trans_v, s_t_base, "mw")

            em.emit_for_loop("%lane", Dk, 32, _stage2_wy, pfx="r")
        else:
            a_t_base = em.i64_add(t_mat_base, em.i64_mul(a_t64, Dk * Dk, "ato"), "atb")

            def _stage_dense(rr: str, _: tuple[str, ...]) -> None:
                rr64 = em.zext32(rr, "drr64")

                def _dc_dot(cc: str, c: tuple[str, ...]) -> tuple[str]:
                    cc64 = em.zext32(cc, "dcc64")
                    sv = em.tg_load_f32(sm_s, Dk, cc64, "dsv")
                    row64, col64 = (cc64, rr64) if is_rev else (rr64, cc64)
                    ar_i = em.i64_add(em.i64_add(a_t_base, em.i64_mul(row64, Dk, "aro"), "arb"), col64, "ari")
                    return (em.f32_fma(c[0], em.load_elem_f32("%A_MAT", ar_i, in_atom, "da"), sv, "df"),)

                (c_acc,) = em.emit_for_loop(0, Dk, 1, _dc_dot, carried=(("acc", "float", _F32_ZERO),), pfx="dc")
                _emit_row_finish(rr64, em.f32_sel(is_first, _F32_ZERO, c_acc, "dtv"), s_t_base, "md")

            em.emit_for_loop("%lane", Dk, 32, _stage_dense, pfx="dr")

        em.barrier()
        em.emit_for_loop(
            "%lane", Dk, 32,
            lambda cr, _: em.tg_store_f32(sm_s, Dk, (cr64 := em.zext32(cr, "cr64")), em.tg_load_f32(sm_n, Dk, cr64, "cnv"), "csp"),
            pfx="cp",
        )
        em.barrier()

    em.emit_for_loop(0, L, 1, _time_step, pfx="t", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
# 5b. Hardware Matrix Acceleration (air.simdgroup_matrix_8x8)
# ---------------------------------------------------------------------------


def _emit_sg8x8_tg_tile_copy(
    em: _AirFuncEmitter,
    *,
    pfx: str,
    src_buf: str,
    src_atom: TensorAtom,
    batch_off64: str,
    row0_var: str,
    col0_var: str,
    col0_64_var: str,
    R: int,
    C_tile: int,
    LD: int,
    sm_sym: str,
    sm_elems: int,
    max_wg: int,
    row_lim: int,
    col_lim: int,
    pred_r: bool,
    pred_c: bool,
    s_r: int,
    s_c: int,
    s_b: int,
) -> None:
    """Cooperatively stage a ``[R, C_tile]`` tile from device memory into ``[sm_elems x bfloat]`` TG memory."""
    v_ld, total_chunks = C_tile // 4, R * 4
    use_vec = (
        src_atom == TensorAtom.BF16
        and s_c == 1
        and not pred_c
        and v_ld >= 2
        and (s_r % v_ld) == 0
        and (LD % v_ld) == 0
        and (total_chunks % max_wg) == 0
    )
    if use_vec:
        al_g = (v_ld * 2) if (s_b % v_ld) == 0 else 2
        al_s = v_ld * 2
        n_ch, r_step = total_chunks // max_wg, max_wg // 4
        c64 = em.zext32(em.i32_shl(em.i32_and("%tid", 3, f"{pfx}_c0"), _log2_pow2(v_ld), f"{pfx}_c"), f"{pfx}_c64")
        rb = em.i32_lshr("%tid", 2, f"{pfx}_rb")
        c_base = em.i64_add(col0_64_var, c64, f"{pfx}_cb")

        for ci in range(n_ch):
            rv = rb if ci == 0 else em.i32_add(rb, ci * r_step, f"{pfx}_r{ci}")
            si = em.i64_add(em.i64_mul(em.zext32(rv, f"{pfx}_r64_{ci}"), LD, f"{pfx}_so_{ci}"), c64, f"{pfx}_si_{ci}")
            sp = em.tg_gep(sm_sym, sm_elems, "bfloat", si, f"{pfx}_sp_{ci}")
            spv = em.op(f"{pfx}_spv_{ci}", f"bitcast bfloat addrspace(3)* {sp} to <{v_ld} x bfloat> addrspace(3)*")
            gr = em.i32_add(row0_var, rv, f"{pfx}_gr_{ci}")

            def _vec_ld(g_row: str = gr, dst_p: str = spv, i: int = ci) -> None:
                go = em.i64_add(em.i64_offset(batch_off64, g_row, s_r, f"{pfx}_go_{i}"), c_base, f"{pfx}_ga_{i}")
                gp = em.op(f"{pfx}_gp_{i}", f"getelementptr inbounds bfloat, bfloat addrspace(1)* {src_buf}, i64 {go}")
                gpv = em.op(f"{pfx}_gpv_{i}", f"bitcast bfloat addrspace(1)* {gp} to <{v_ld} x bfloat> addrspace(1)*")
                gv = em.op(f"{pfx}_gv_{i}", f"load <{v_ld} x bfloat>, <{v_ld} x bfloat> addrspace(1)* {gpv}, align {al_g}")
                em.emit(f"  store <{v_ld} x bfloat> {gv}, <{v_ld} x bfloat> addrspace(3)* {dst_p}, align {al_s}")

            if pred_r:
                em.emit_if(
                    em.i32_cmp("ult", gr, row_lim, f"{pfx}_ok_{ci}"),
                    _vec_ld,
                    lambda dst_p=spv: em.emit(
                        f"  store <{v_ld} x bfloat> zeroinitializer, <{v_ld} x bfloat> addrspace(3)* {dst_p}, align {al_s}"
                    ),
                    pfx=f"{pfx}_v{ci}",
                )
            else:
                _vec_ld()
        return

    # General strided / FP32-converting / K-predicated copy
    total_el = R * C_tile
    n_el = (total_el + max_wg - 1) // max_wg
    need_idx_guard = (total_el % max_wg) != 0
    r_sh, c_sh = _log2_pow2(R), _log2_pow2(C_tile)
    lty, _, al = _atom_llvm_ty(src_atom)

    for ci in range(n_el):
        idx_v = "%tid" if ci == 0 else em.i32_add("%tid", ci * max_wg, f"{pfx}_i{ci}")

        def _do_el(iv: str = idx_v, i: int = ci) -> None:
            if s_r == 1 and s_c != 1:
                r_loc, c_loc = em.i32_and(iv, R - 1, f"{pfx}_r{i}"), em.i32_lshr(iv, r_sh, f"{pfx}_c{i}")
            else:
                r_loc, c_loc = em.i32_lshr(iv, c_sh, f"{pfx}_r{i}"), em.i32_and(iv, C_tile - 1, f"{pfx}_c{i}")
            si = em.i64_add(em.i64_mul(em.zext32(r_loc, f"{pfx}_r64_{i}"), LD, f"{pfx}_so_{i}"), em.zext32(c_loc, f"{pfx}_c64_{i}"), f"{pfx}_si_{i}")
            sp = em.tg_gep(sm_sym, sm_elems, "bfloat", si, f"{pfx}_sp_{i}")
            gr, gc = em.i32_add(row0_var, r_loc, f"{pfx}_gr_{i}"), em.i32_add(col0_var, c_loc, f"{pfx}_gc_{i}")
            ok_cond = "true"
            if pred_r:
                ok_cond = em.i1_and(ok_cond, em.i32_cmp("ult", gr, row_lim, f"{pfx}_okr_{i}"), f"{pfx}_pr_{i}")
            if pred_c:
                ok_cond = em.i1_and(ok_cond, em.i32_cmp("ult", gc, col_lim, f"{pfx}_okc_{i}"), f"{pfx}_pc_{i}")

            def _ld_bf() -> None:
                go = em.i64_add(batch_off64, em.linear_offset_i64([(gr, s_r), (gc, s_c)], f"{pfx}_go_{i}"), f"{pfx}_ga_{i}")
                gp = em.op(f"{pfx}_gp_{i}", f"getelementptr inbounds {lty}, {lty} addrspace(1)* {src_buf}, i64 {go}")
                gv = em.op(f"{pfx}_gv_{i}", f"load {lty}, {lty} addrspace(1)* {gp}, align {al}")
                bf = em.op(f"{pfx}_bf_{i}", f"fptrunc float {gv} to bfloat") if src_atom == TensorAtom.FP32 else gv
                em.emit(f"  store bfloat {bf}, bfloat addrspace(3)* {sp}, align 2")

            em.emit_if(
                ok_cond, _ld_bf,
                (lambda: em.emit(f"  store bfloat 0xR0000, bfloat addrspace(3)* {sp}, align 2")) if ok_cond != "true" else None,
                pfx=f"{pfx}_s{i}",
            )

        em.emit_if(em.i32_cmp("ult", idx_v, total_el, f"{pfx}_ie_{ci}") if need_idx_guard else "true", _do_el, pfx=f"{pfx}_el{ci}")


def _resolve_node_arch_from_cap(cap: AirCapability | None) -> NodeArch:
    """Resolve physical ``NodeArch`` descriptor from ``AirCapability`` via ``NODE_REGISTRY``."""
    if cap is not None:
        raw = cap.apple_silicon_capability.strip().lower().replace("-", "_")
        for key in (raw, raw.removeprefix("apple_")):
            if key in NODE_REGISTRY:
                return NODE_REGISTRY[key]
    return AppleAirTileBackend().node


def _sg8x8_subgroup_grid(
    bm: int,
    bn: int,
    n_sg: int,
    *,
    mma_m: int = 8,
    mma_n: int = 8,
) -> tuple[int, int] | None:
    """Select the register-reuse-optimal power-of-2 ``(sg_m, sg_n)`` grid for ``(bm, bn, n_sg)``."""
    best: tuple[tuple[int, int, int, int], int, int] | None = None
    sg_m = 1
    while sg_m <= n_sg:
        if (n_sg % sg_m) == 0:
            sg_n = n_sg // sg_m
            if (bm % (sg_m * mma_m)) == 0 and (bn % (sg_n * mma_n)) == 0:
                tm, tn = bm // sg_m, bn // sg_n
                key = (tm + tn, abs(tm - tn), abs(sg_m - sg_n), sg_m)
                if best is None or key < best[0]:
                    best = (key, sg_m, sg_n)
        sg_m *= 2
    return (best[1], best[2]) if best is not None else None


def _sg8x8_hw_rates(arch: NodeArch) -> tuple[int, float, float, float, float, float, float, float, int, int]:
    """Extract per-CU and chip-wide ``sg8x8`` roofline rates strictly from ``NodeArch``."""
    cu = arch.primary_cu
    n_cores = max(1, sum(d.cus_per_die for d in arch.dies))
    clock_ghz = max(0.1, float(arch.primary_die.clock_ghz))
    mma_spec = cu.mma_for(HwOperand.BF16) or cu.mma_for(HwOperand.F16) or cu.mma_units[0]
    if mma_spec.tile_m <= 8 and mma_spec.tile_n <= 8:
        sg8x8_ops_cyc = float(mma_spec.ops_per_cycle)
    else:
        sg8x8_ops_cyc = min(float(mma_spec.ops_per_cycle), float(cu.alu_f32_ops_per_cycle) * 0.88)
    cu_mma_ops_per_us = sg8x8_ops_cyc * clock_ghz * 1e3
    cu_alu_ops_per_us = float(cu.alu_f32_ops_per_cycle) * clock_ghz * 1e3
    sram_bytes_per_us = float(cu.sram_bw_bytes_per_cycle) * clock_ghz * 1e3
    dram_bw_gbs = max(1e-6, float(arch.total_dram_bw_gbs) * float(arch.mem_bw_efficiency))
    l2_bw_gbs = max(dram_bw_gbs, float(sum(d.l2_bw_gbs for d in arch.dies)))
    l2_bytes = float(max(1, arch.total_l2_bytes))
    barrier_us = 64.0 / (clock_ghz * 1e3)
    reg_file_words = cu.reg_file_bytes // max(1, int(cu.reg_word_bytes))
    reg_gran = max(1, int(cu.reg_alloc_granularity))
    return (
        n_cores,
        cu_mma_ops_per_us,
        cu_alu_ops_per_us,
        sram_bytes_per_us,
        dram_bw_gbs,
        l2_bw_gbs,
        l2_bytes,
        barrier_us,
        reg_file_words,
        reg_gran,
    )


def _select_sg8x8_gemm_tile(
    M: int,
    N: int,
    K: int,
    *,
    batch: int = 1,
    node: NodeArch | None = None,
    a_bytes: int = 2,
    b_bytes: int = 2,
    o_bytes: int = 2,
) -> tuple[int, int, int, int]:
    """Closed-form SRAM/register/wave-occupancy DP for ``simdgroup_matrix_8x8`` GEMM.

    Evaluates hardware-legal ``(BM, BN, BK, n_sg)`` candidates strictly against ``NodeArch``
    (``cus_per_die * len(dies)``, ``cu.usable_sram_bytes``, ``cu.reg_file_bytes``,
    ``cu.mma_units``, wave occupancy ``ceil(grid / (n_cores * w_res))``, and tile-padded
    MMA + DRAM/L2 + SRAM staging/barrier roofline).
    """
    m_v = max(1, int(M))
    n_v = max(1, int(N))
    k_v = max(1, int(K))
    b_v = max(1, int(batch))
    arch = node if node is not None else AppleAirTileBackend().node
    cu = arch.primary_cu
    (
        n_cores,
        cu_mma_ops_per_us,
        cu_alu_ops_per_us,
        sram_bytes_per_us,
        dram_bw_gbs,
        l2_bw_gbs,
        l2_bytes,
        barrier_us,
        reg_file_words,
        reg_gran,
    ) = _sg8x8_hw_rates(arch)

    a_tot = float(b_v * m_v * k_v * a_bytes)
    b_tot = float(b_v * n_v * k_v * b_bytes)
    o_tot = float(b_v * m_v * n_v * o_bytes)
    l2_hit_a = min(0.95, l2_bytes / max(1.0, a_tot))
    l2_hit_b = min(0.95, l2_bytes / max(1.0, b_tot))
    eff_bw_a = l2_hit_a * l2_bw_gbs + (1.0 - l2_hit_a) * dram_bw_gbs
    eff_bw_b = l2_hit_b * l2_bw_gbs + (1.0 - l2_hit_b) * dram_bw_gbs
    cu_mem_a_per_us = (eff_bw_a * 1e3) / float(n_cores)
    cu_mem_b_per_us = (eff_bw_b * 1e3) / float(n_cores)
    cu_mem_o_per_us = (dram_bw_gbs * 1e3) / float(n_cores)

    best: tuple[float, float, int, int, int, int, int, int, int] | None = None
    for BM in (8, 16, 32, 64):
        for BN in (8, 16, 32, 64):
            for BK in (8, 16, 32):
                LD = BK + 8
                v_ld = BK // 4
                n_k_steps = (k_v + BK - 1) // BK
                k_eff = n_k_steps * BK
                pred_k = (k_v % BK) != 0
                for n_sg in (1, 2, 4):
                    max_wg = n_sg * cu.warp_size
                    if max_wg > cu.max_threads_per_tg or n_sg > cu.max_warps_per_cu:
                        continue
                    sg_grid = _sg8x8_subgroup_grid(BM, BN, n_sg)
                    if sg_grid is None:
                        continue
                    sg_m, sg_n = sg_grid
                    tm, tn = BM // sg_m, BN // sg_n
                    mr, nr = tm // 8, tn // 8

                    smA_elems = max(BM * LD, n_sg * 128)
                    smB_elems = BN * LD
                    sram_bytes = (smA_elems + smB_elems) * 2
                    if sram_bytes > cu.usable_sram_bytes:
                        continue

                    regs_raw = 24 + 2 * (mr * nr) + (mr + nr)
                    regs_per_thread = ((regs_raw + reg_gran - 1) // reg_gran) * reg_gran
                    if regs_per_thread > cu.max_regs_per_thread:
                        continue
                    reg_res = reg_file_words // max(1, regs_per_thread * n_sg * cu.warp_size)
                    sram_res = cu.usable_sram_bytes // max(1, sram_bytes)
                    warp_res = cu.max_warps_per_cu // max(1, n_sg)
                    w_res = min(cu.max_resident_tgs_per_cu, sram_res, warp_res, reg_res)
                    if w_res < 1:
                        continue

                    grid_m = (m_v + BM - 1) // BM
                    grid_n = (n_v + BN - 1) // BN
                    grid = b_v * grid_m * grid_n
                    cap_tgs = n_cores * w_res
                    n_waves = math.ceil(grid / cap_tgs)
                    full_waves = grid // cap_tgs
                    rem_tgs = grid - full_waves * cap_tgs

                    use_vec_a = (
                        a_bytes == 2
                        and (not pred_k)
                        and v_ld >= 2
                        and (LD % v_ld) == 0
                        and ((BM * 4) % max_wg) == 0
                    )
                    use_vec_b = (
                        b_bytes == 2
                        and (not pred_k)
                        and v_ld >= 2
                        and (LD % v_ld) == 0
                        and ((BN * 4) % max_wg) == 0
                    )
                    vec_eff_a = min(1.0, (2.0 * float(v_ld)) / 16.0) if use_vec_a else 0.25
                    vec_eff_b = min(1.0, (2.0 * float(v_ld)) / 16.0) if use_vec_b else 0.25
                    ops_a = (2.0 * float(BM * BK) / float(v_ld)) if use_vec_a else (4.0 * float(BM * BK))
                    ops_b = (2.0 * float(BN * BK) / float(v_ld)) if use_vec_b else (4.0 * float(BN * BK))
                    stage_ops_tg = float(n_k_steps) * (ops_a + ops_b)
                    sram_bytes_tg = float(n_k_steps) * 2.0 * float(BK) * float(BM + BN + sg_n * BM + sg_m * BN)
                    dram_time_tg_base = (
                        (float(BM) * float(k_eff) * float(a_bytes)) / (cu_mem_a_per_us * (0.5 + 0.5 * vec_eff_a))
                        + (float(BN) * float(k_eff) * float(b_bytes)) / (cu_mem_b_per_us * (0.5 + 0.5 * vec_eff_b))
                        + (float(BM) * float(BN) * float(o_bytes)) / cu_mem_o_per_us
                    )
                    n_barriers = max(1, 2 * n_k_steps - 1)

                    def _tg_us(occ_tgs: float) -> float:
                        sched_eff = min(1.0, (max(1.0, occ_tgs) * float(n_sg)) / float(max(1, cu.warp_schedulers)))
                        hide_eff = min(1.0, (max(1.0, occ_tgs) * float(n_sg)) / float(max(1, 2 * cu.warp_schedulers)))
                        cu_eff = sched_eff * (0.55 + 0.45 * hide_eff)
                        t_mma = (2.0 * float(BM) * float(BN) * float(k_eff)) / max(cu_mma_ops_per_us * cu_eff, 1e-6)
                        t_sram = (
                            sram_bytes_tg / max(sram_bytes_per_us * cu_eff, 1e-6)
                            + stage_ops_tg / max(cu_alu_ops_per_us * cu_eff, 1e-6)
                        )
                        t_dram = dram_time_tg_base / max(cu_eff, 1e-6)
                        t_sync = (float(n_barriers) * barrier_us) / max(1.0, occ_tgs)
                        return max(t_mma, t_dram, t_sram) + t_sync

                    cu_time_us = 0.0
                    if full_waves > 0:
                        cu_time_us += float(full_waves * w_res) * _tg_us(float(w_res))
                    if rem_tgs > 0:
                        tail_tgs_cu = (rem_tgs + n_cores - 1) // n_cores
                        tail_occ = min(float(w_res), float(rem_tgs) / float(n_cores))
                        cu_time_us += float(tail_tgs_cu) * _tg_us(max(1.0, tail_occ))

                    eff_passes_b = 1.0 + max(0, grid_m - 1) * (1.0 - l2_hit_b)
                    eff_passes_a = 1.0 + max(0, grid_n - 1) * (1.0 - l2_hit_a)
                    load_bw_eff = 0.65 + 0.35 * min(vec_eff_a, vec_eff_b)
                    t_global_dram = (a_tot * eff_passes_a + b_tot * eff_passes_b + o_tot) / (dram_bw_gbs * load_bw_eff * 1e3)
                    t_global_l2 = (float(grid_n) * a_tot + float(grid_m) * b_tot + o_tot) / (l2_bw_gbs * load_bw_eff * 1e3)
                    est_us = float(arch.launch_alpha_us) + max(cu_time_us, t_global_dram, t_global_l2)

                    cand = (est_us, cu_time_us, n_waves, -BK, sram_bytes, BM, BN, BK, n_sg)
                    if best is None or cand[0] < best[0] - 1e-9 or (
                        abs(cand[0] - best[0]) <= 1e-9 and cand[1:] < best[1:]
                    ):
                        best = cand

    if best is None:
        raise ValueError(
            f"No SRAM-feasible sg8x8 GEMM tile for node={arch.sku_id!r} "
            f"(usable_sram={cu.usable_sram_bytes}, M={M}, N={N}, K={K})"
        )
    return best[5], best[6], best[7], best[8]


def _select_sg8x8_attention_tile(
    Q_len: int,
    KV_len: int,
    D_k: int,
    D_v: int,
    *,
    batch: int = 1,
    node: NodeArch | None = None,
    q_bytes: int = 2,
    k_bytes: int = 2,
    v_bytes: int = 2,
    o_bytes: int = 2,
) -> tuple[int, int, int, int]:
    """Closed-form SRAM/register/wave-occupancy DP for ``sg8x8`` online-softmax attention.

    Returns hardware-legal ``(n_sg, BKV, BK_d, BV_d)`` with ``BQ = n_sg * 8``.
    """
    q_v = max(1, int(Q_len))
    kv_v = max(1, int(KV_len))
    dk_v = max(1, int(D_k))
    dv_v = max(1, int(D_v))
    b_v = max(1, int(batch))
    dv_pad = ((dv_v + 7) // 8) * 8
    n_dv_8 = dv_pad // 8

    arch = node if node is not None else AppleAirTileBackend().node
    cu = arch.primary_cu
    (
        n_cores,
        cu_mma_ops_per_us,
        cu_alu_ops_per_us,
        sram_bytes_per_us,
        dram_bw_gbs,
        l2_bw_gbs,
        l2_bytes,
        barrier_us,
        reg_file_words,
        reg_gran,
    ) = _sg8x8_hw_rates(arch)

    kv_tot = float(b_v * kv_v * (dk_v * k_bytes + dv_v * v_bytes))
    l2_hit_kv = min(0.95, l2_bytes / max(1.0, kv_tot))
    eff_bw_kv = l2_hit_kv * l2_bw_gbs + (1.0 - l2_hit_kv) * dram_bw_gbs
    cu_mem_kv_per_us = (eff_bw_kv * 1e3) / float(n_cores)
    cu_mem_qo_per_us = (dram_bw_gbs * 1e3) / float(n_cores)

    best: tuple[float, float, int, int, int, int, int, int] | None = None
    for n_sg in (1, 2, 4):
        BQ = n_sg * 8
        max_wg = n_sg * cu.warp_size
        if max_wg > cu.max_threads_per_tg or n_sg > cu.max_warps_per_cu:
            continue
        for BKV in (8, 16, 32):
            if BKV > cu.warp_size:
                continue
            n_kv_8 = BKV // 8
            LD_p = BKV + 8
            n_kv_tiles = (kv_v + BKV - 1) // BKV
            kv_eff = n_kv_tiles * BKV
            for BK_d in (8, 16, 32):
                LD_d = BK_d + 8
                v_ld_k = BK_d // 4
                n_dk_steps = (dk_v + BK_d - 1) // BK_d
                dk_eff = n_dk_steps * BK_d
                pred_dk = (dk_v % BK_d) != 0
                for BV_d in (8, 16, 32):
                    LD_v = BV_d + 8
                    v_ld_v = BV_d // 4
                    n_dv_steps = (dv_pad + BV_d - 1) // BV_d
                    dv_eff = n_dv_steps * BV_d
                    pred_dv = (dv_v % BV_d) != 0

                    sram_bytes = (
                        (BQ * LD_d + BKV * LD_d + BKV * LD_v + BQ * LD_p) * 2
                        + (n_sg * n_kv_8 * 64 + 3 * BQ) * 4
                    )
                    if sram_bytes > cu.usable_sram_bytes:
                        continue

                    regs_raw = 24 + 2 * n_dv_8 + 2 * n_kv_8
                    regs_per_thread = ((regs_raw + reg_gran - 1) // reg_gran) * reg_gran
                    if regs_per_thread > cu.max_regs_per_thread:
                        continue
                    reg_res = reg_file_words // max(1, regs_per_thread * n_sg * cu.warp_size)
                    sram_res = cu.usable_sram_bytes // max(1, sram_bytes)
                    warp_res = cu.max_warps_per_cu // max(1, n_sg)
                    w_res = min(cu.max_resident_tgs_per_cu, sram_res, warp_res, reg_res)
                    if w_res < 1:
                        continue

                    grid_q = (q_v + BQ - 1) // BQ
                    grid = b_v * grid_q
                    cap_tgs = n_cores * w_res
                    n_waves = math.ceil(grid / cap_tgs)
                    full_waves = grid // cap_tgs
                    rem_tgs = grid - full_waves * cap_tgs

                    vec_q = (q_bytes == 2) and (not pred_dk) and (v_ld_k >= 2) and ((LD_d % v_ld_k) == 0) and (((BQ * 4) % max_wg) == 0)
                    vec_k = (k_bytes == 2) and (not pred_dk) and (v_ld_k >= 2) and ((LD_d % v_ld_k) == 0) and (((BKV * 4) % max_wg) == 0)
                    vec_v = (v_bytes == 2) and (not pred_dv) and (v_ld_v >= 2) and ((LD_v % v_ld_v) == 0) and (((BKV * 4) % max_wg) == 0)
                    eff_k = min(1.0, (2.0 * float(v_ld_k)) / 16.0) if (vec_q and vec_k) else 0.25
                    eff_v = min(1.0, (2.0 * float(v_ld_v)) / 16.0) if vec_v else 0.25

                    mma_flops_tg = 2.0 * float(BQ) * float(kv_eff) * float(dk_eff + dv_eff)
                    sram_bytes_tg = float(n_kv_tiles) * (
                        float(n_dk_steps) * 2.0 * float(BK_d) * float(BQ + BKV + BQ + n_sg * BKV)
                        + float(n_dv_steps) * 2.0 * float(BV_d) * float(BKV + n_sg * BKV)
                        + float(BQ * BKV) * 4.0
                    )
                    dram_time_tg_base = (
                        (float(BQ) * float(dk_eff) * float(q_bytes) + float(BQ) * float(dv_eff) * float(o_bytes)) / cu_mem_qo_per_us
                        + (float(kv_eff) * float(dk_eff) * float(k_bytes)) / (cu_mem_kv_per_us * (0.5 + 0.5 * eff_k))
                        + (float(kv_eff) * float(dv_eff) * float(v_bytes)) / (cu_mem_kv_per_us * (0.5 + 0.5 * eff_v))
                    )
                    n_barriers = 1 + n_kv_tiles * (2 * n_dk_steps + 2 + n_dv_steps + 2 * n_dv_8)
                    softmax_ops_tg = float(BQ * kv_eff) * 8.0

                    def _tg_us(occ_tgs: float) -> float:
                        sched_eff = min(1.0, (max(1.0, occ_tgs) * float(n_sg)) / float(max(1, cu.warp_schedulers)))
                        hide_eff = min(1.0, (max(1.0, occ_tgs) * float(n_sg)) / float(max(1, 2 * cu.warp_schedulers)))
                        cu_eff = sched_eff * (0.55 + 0.45 * hide_eff)
                        t_mma = mma_flops_tg / max(cu_mma_ops_per_us * cu_eff, 1e-6)
                        t_sram = (
                            sram_bytes_tg / max(sram_bytes_per_us * cu_eff, 1e-6)
                            + softmax_ops_tg / max(cu_alu_ops_per_us * cu_eff, 1e-6)
                        )
                        t_dram = dram_time_tg_base / max(cu_eff, 1e-6)
                        t_sync = (float(n_barriers) * barrier_us) / max(1.0, occ_tgs)
                        return max(t_mma, t_dram, t_sram) + t_sync

                    cu_time_us = 0.0
                    if full_waves > 0:
                        cu_time_us += float(full_waves * w_res) * _tg_us(float(w_res))
                    if rem_tgs > 0:
                        tail_tgs_cu = (rem_tgs + n_cores - 1) // n_cores
                        tail_occ = min(float(w_res), float(rem_tgs) / float(n_cores))
                        cu_time_us += float(tail_tgs_cu) * _tg_us(max(1.0, tail_occ))

                    qo_tot = float(b_v * q_v * (dk_v * q_bytes + dv_v * o_bytes))
                    eff_passes_kv = 1.0 + max(0, grid_q - 1) * (1.0 - l2_hit_kv)
                    load_bw_eff = 0.65 + 0.35 * min(eff_k, eff_v)
                    t_global_dram = (qo_tot + kv_tot * eff_passes_kv) / (dram_bw_gbs * load_bw_eff * 1e3)
                    t_global_l2 = (qo_tot + float(grid_q) * kv_tot) / (l2_bw_gbs * load_bw_eff * 1e3)
                    est_us = float(arch.launch_alpha_us) + max(cu_time_us, t_global_dram, t_global_l2)

                    cand = (est_us, cu_time_us, n_waves, sram_bytes, n_sg, BKV, BK_d, BV_d)
                    if best is None or cand[0] < best[0] - 1e-9 or (
                        abs(cand[0] - best[0]) <= 1e-9 and cand[1:] < best[1:]
                    ):
                        best = cand

    if best is None:
        raise ValueError(
            f"No SRAM-feasible sg8x8 attention tile for node={arch.sku_id!r} "
            f"(usable_sram={cu.usable_sram_bytes}, Q={Q_len}, KV={KV_len}, D_k={D_k}, D_v={D_v})"
        )
    return best[4], best[5], best[6], best[7]


def _lower_c0_contract_sg8x8_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
    *,
    node: NodeArch | None = None,
) -> tuple[AirKernelSpec, str, int, int]:
    """Lower ``ALG_C0_COMM`` ``ContractNode`` using Apple ``air.simdgroup_matrix_8x8`` hardware MMA."""
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)

    a_atom, b_atom, o_atom = cn.lhs.primary_atom, cn.rhs.primary_atom, _out_atom(prog)
    _, a_dty, a_al = _atom_llvm_ty(a_atom)
    _, b_dty, b_al = _atom_llvm_ty(b_atom)
    _, o_dty, o_al = _atom_llvm_ty(o_atom)
    (sa_b, sa_m, sa_k), (sb_b, sb_n, sb_k) = _resolve_ab_strides(prog, cn, M, N, K)
    so_b, so_m, so_n = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)

    BM, BN, BK, nsg = _select_sg8x8_gemm_tile(
        M, N, K, batch=B, node=node, a_bytes=a_al, b_bytes=b_al, o_bytes=o_al,
    )
    max_wg = nsg * 32
    LD = BK + 8
    pred_m, pred_n, pred_k = (M % BM) != 0, (N % BN) != 0, (K % BK) != 0
    sg_grid = _sg8x8_subgroup_grid(BM, BN, nsg)
    if sg_grid is None:
        raise ValueError(f"Infeasible sg8x8 subgroup grid for BM={BM}, BN={BN}, nsg={nsg}")
    sg_m, sg_n = sg_grid
    tm, tn = BM // sg_m, BN // sg_n
    mr, nr, k_steps = tm // 8, tn // 8, BK // 8

    dyn_args = _c0_epilogue_dyn_args(
        [("buf_r", a_dty, "A"), ("buf_r", b_dty, "B"), ("buf_w", o_dty, "O")],
        plan, o_dty, [("tid", "", "tid"), ("group_u3", "", "group")],
    )
    em = _AirFuncEmitter(kernel_name)
    smA_elems, smB_elems = max(BM * LD, nsg * 128), BN * LD
    smA, smB = em.add_tg_array("sg_sma", smA_elems, "bfloat"), em.add_tg_array("sg_smb", smB_elems, "bfloat")
    ret_blk = em.extract_group_and_guard(3, (("gx", None), ("gy", None), ("gz", B)), do_pfx="do_blk")

    em.emit(f"  %row0 = shl nuw i32 %gx, {_log2_pow2(BM)}")
    em.emit(f"  %col0 = shl nuw i32 %gy, {_log2_pow2(BN)}")
    em.emit("  %sg = lshr i32 %tid, 5")
    em.emit("  %lane = and i32 %tid, 31")
    em.emit("  %sg64 = zext i32 %sg to i64")
    if sg_n == 1:
        em.emit("  %sg_r = add nuw i32 %sg, 0")
        em.emit("  %sg_c = add nuw i32 0, 0")
    else:
        em.emit(f"  %sg_r = lshr i32 %sg, {_log2_pow2(sg_n)}")
        em.emit(f"  %sg_c = and i32 %sg, {sg_n - 1}")
    em.emit(f"  %sg_m0 = shl nuw i32 %sg_r, {_log2_pow2(tm)}")
    em.emit(f"  %sg_n0 = shl nuw i32 %sg_c, {_log2_pow2(tn)}")
    em.emit(f"  %sg_a_base = mul nuw i64 {em.zext32('%sg_m0', 'sgm64')}, {LD}")
    em.emit(f"  %sg_b_base = mul nuw i64 {em.zext32('%sg_n0', 'sgn64')}, {LD}")
    boff_a = em.i64_add_const(em.linear_offset_i64([("%gz", sa_b)], "ba"), _layout_offset_elems(cn.lhs.layout), "bao")
    boff_b = em.i64_add_const(em.linear_offset_i64([("%gz", sb_b)], "bb"), _layout_offset_elems(cn.rhs.layout), "bbo")
    boff_o = em.i64_add_const(em.linear_offset_i64([("%gz", so_b)], "bo"), _layout_offset_elems(prog.epilogue.out_type.layout if prog.epilogue.out_type else None), "boo")

    init_c = [em.sg8x8_init_zero(f"c0_{mi}_{ni}") for mi in range(mr) for ni in range(nr)]
    kloop, ksync, epilogue = em.lbl("kloop"), em.lbl("k_sync"), em.lbl("epilogue")
    pre_blk = em.cur_block
    em.br(kloop)
    em.label(kloop)
    kb, kb_n = em.ssa("kb"), em.ssa("kbn")
    em.emit(f"  {kb} = phi i32 [ 0, %{pre_blk} ], [ {kb_n}, %{ksync} ]")
    phi_c = [em.ssa(f"cp_{i}") for i in range(mr * nr)]
    fin_c = [em.ssa(f"cf_{i}") for i in range(mr * nr)]
    for i in range(mr * nr):
        em.emit(f"  {phi_c[i]} = phi <64 x float> [ {init_c[i]}, %{pre_blk} ], [ {fin_c[i]}, %{ksync} ]")

    kb64 = em.zext32(kb, "kb64")
    _emit_sg8x8_tg_tile_copy(
        em, pfx="la", src_buf="%A", src_atom=a_atom, batch_off64=boff_a, row0_var="%row0", col0_var=kb, col0_64_var=kb64,
        R=BM, C_tile=BK, LD=LD, sm_sym=smA, sm_elems=smA_elems, max_wg=max_wg, row_lim=M, col_lim=K,
        pred_r=pred_m, pred_c=pred_k, s_r=sa_m, s_c=sa_k, s_b=sa_b,
    )
    _emit_sg8x8_tg_tile_copy(
        em, pfx="lb", src_buf="%B", src_atom=b_atom, batch_off64=boff_b, row0_var="%col0", col0_var=kb, col0_64_var=kb64,
        R=BN, C_tile=BK, LD=LD, sm_sym=smB, sm_elems=smB_elems, max_wg=max_wg, row_lim=N, col_lim=K,
        pred_r=pred_n, pred_c=pred_k, s_r=sb_n, s_c=sb_k, s_b=sb_b,
    )
    em.barrier()

    cur_c = list(phi_c)
    for ks in range(k_steps):
        kk = ks * 8
        ma_vars = [em.sg8x8_load_tg(smA, smA_elems, em.i64_add("%sg_a_base", mi * 8 * LD + kk, f"mao_{ks}_{mi}"), LD, pfx=f"ma_{ks}_{mi}") for mi in range(mr)]
        mb_vars = [em.sg8x8_load_tg(smB, smB_elems, em.i64_add("%sg_b_base", ni * 8 * LD + kk, f"mbo_{ks}_{ni}"), LD, transposed=True, pfx=f"mb_{ks}_{ni}") for ni in range(nr)]
        for mi in range(mr):
            for ni in range(nr):
                idx = mi * nr + ni
                if ks == k_steps - 1:
                    em.emit(
                        f"  {fin_c[idx]} = tail call fast <64 x float> "
                        f"@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32("
                        f"<64 x bfloat> {ma_vars[mi]}, <64 x bfloat> {mb_vars[ni]}, <64 x float> {cur_c[idx]}) #15"
                    )
                    cur_c[idx] = fin_c[idx]
                else:
                    cur_c[idx] = em.sg8x8_mma(ma_vars[mi], mb_vars[ni], cur_c[idx], f"c_{mi}_{ni}_s{ks + 1}")

    em.emit(f"  {kb_n} = add nuw i32 {kb}, {BK}")
    em.cbr(em.i32_cmp("ult", kb_n, K, "kmore"), ksync, epilogue)
    em.label(ksync)
    em.barrier()
    em.br(kloop)

    em.label(epilogue)
    y_sg_m, y_sg_n = em.i32_add("%row0", "%sg_m0", "ysm"), em.i32_add("%col0", "%sg_n0", "ysn")
    fast_direct = (not pred_m) and (not pred_n) and (not plan.has_bias) and (not plan.has_residual) and o_atom == TensorAtom.BF16 and so_n == 1
    if fast_direct:
        y_base = em.i64_add(boff_o, em.linear_offset_i64([(y_sg_m, so_m), (y_sg_n, 1)], "yb"), "ybase")
        for mi in range(mr):
            for ni in range(nr):
                tag, c_v = f"e_{mi}_{ni}", fin_c[mi * nr + ni]
                yp = em.op(f"{tag}_yp", f"getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 {em.i64_add(y_base, mi * 8 * so_m + ni * 8, f'{tag}_off')}")
                b_pair = []
                for ei in (0, 1):
                    fv = _emit_fused_epilogue_f32(
                        em, _emit_apply_maps_f32(em, maps, em.op(f"{tag}_f{ei}", f"extractelement <64 x float> {c_v}, i64 {ei}"), f"{tag}_m{ei}"),
                        plan, pfx=f"{tag}_ep{ei}",
                    )
                    b_pair.append(em.op(f"{tag}_b{ei}", f"fptrunc float {fv} to bfloat"))
                d0 = em.op(f"{tag}_d0", f"insertelement <64 x bfloat> undef, bfloat {b_pair[0]}, i64 0")
                d1 = em.op(f"{tag}_d1", f"insertelement <64 x bfloat> {d0}, bfloat {b_pair[1]}, i64 1")
                em.sg8x8_store_dev_bf16(d1, yp, so_m)
    else:
        em.barrier()
        sma_f = em.op("smaf", f"bitcast [{smA_elems} x bfloat] addrspace(3)* {smA} to float addrspace(3)*")
        smc_sg = em.op("smcsg", f"getelementptr inbounds float, float addrspace(3)* {sma_f}, i64 {em.op('sgco', 'shl nuw i64 %sg64, 6')}")
        l_r0, l_c0 = em.i32_lshr("%lane", 3, "lr0"), em.i32_and("%lane", 7, "lc0")
        l_r1 = em.i32_add(l_r0, 4, "lr1")
        lane64 = em.zext32("%lane", "l64")
        lane64_hi = em.i64_add(lane64, 32, "l64h")
        for mi in range(mr):
            for ni in range(nr):
                tag = f"tg_{mi}_{ni}"
                em.sg8x8_store_tg(fin_c[mi * nr + ni], smc_sg)
                em.barrier()
                for hi, (lr_v, lidx_v) in enumerate(((l_r0, lane64), (l_r1, lane64_hi))):
                    ht = f"{tag}_h{hi}"
                    gm = em.i32_add(em.i32_add(y_sg_m, mi * 8, f"{ht}_r0"), lr_v, f"{ht}_gm")
                    gn = em.i32_add(em.i32_add(y_sg_n, ni * 8, f"{ht}_c0"), l_c0, f"{ht}_gn")
                    ok = em.i1_and(em.i32_cmp("ult", gm, M, f"{ht}_mok"), em.i32_cmp("ult", gn, N, f"{ht}_nok"), f"{ht}_ok")

                    def _st_elem(r_v: str = gm, c_v: str = gn, li: str = lidx_v, t: str = ht) -> None:
                        sp = em.op(f"{t}_sp", f"getelementptr inbounds float, float addrspace(3)* {smc_sg}, i64 {li}")
                        fv = _emit_apply_maps_f32(em, maps, em.op(f"{t}_fv", f"load float, float addrspace(3)* {sp}, align 4"), f"{t}_mc")
                        o_idx = em.linear_offset_i64([("%gz", so_b), (r_v, so_m), (c_v, so_n)], f"{t}_oi")
                        fv = _emit_fused_epilogue_f32(
                            em, fv, plan,
                            bias_buf="%BIAS" if plan.has_bias else None,
                            bias_idx64=em.linear_offset_i64([(c_v, 1)], f"{t}_bi") if plan.has_bias else None,
                            res_buf="%RES" if plan.has_residual else None,
                            res_idx64=o_idx if plan.has_residual else None,
                            res_atom=o_atom, pfx=f"{t}_ep",
                        )
                        em.store_elem_f32("%O", o_idx, fv, o_atom, f"{t}_so", coherent=plan.direct_ring_publish)

                    em.emit_if(ok, _st_elem, pfx=ht)
                em.barrier()

    if plan.direct_ring_publish:
        em.emit_block(_emit_air_pub_epilogue_ir("%gx", pfx="sgpub"))
    em.br(ret_blk)
    spec, fn_ir = em.finish_kernel(dyn_args, ret_blk, max_wg=max_wg, fn_attr="#16")
    return spec, fn_ir, BM, BN


def _lower_c1_online_softmax_sg8x8_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
    *,
    node: NodeArch | None = None,
) -> tuple[AirKernelSpec, str, int, int]:
    """Lower ``ALG_C1_LIFTED`` ``online_softmax`` using ``air.simdgroup_matrix_8x8`` for both ``QK^T`` and ``PV``."""
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"online_softmax program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None
    B, Q_len, KV_len, D_k, D_v = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k), int(pv_node.n)
    save_lse = _save_lse_flag(prog)

    q_atom, k_atom, v_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom, _out_atom(prog)
    _, q_dty, q_al = _atom_llvm_ty(q_atom)
    _, k_dty, k_al = _atom_llvm_ty(k_atom)
    _, v_dty, v_al = _atom_llvm_ty(v_atom)
    _, o_dty, o_al = _atom_llvm_ty(o_atom)
    nsg, BKV, BK_d, BV_d = _select_sg8x8_attention_tile(
        Q_len, KV_len, D_k, D_v, batch=B, node=node,
        q_bytes=q_al, k_bytes=k_al, v_bytes=v_al, o_bytes=o_al,
    )
    BQ, max_wg = nsg * 8, nsg * 32
    n_kv_8 = BKV // 8
    D_v_pad = ((D_v + 7) // 8) * 8
    n_dv_8 = D_v_pad // 8
    LD_d, LD_p, LD_v = BK_d + 8, BKV + 8, BV_d + 8

    dyn_args_l: list[tuple[str, str, str]] = [
        ("buf_r", q_dty, "Q"),
        ("buf_r", k_dty, "K"),
        ("buf_r", v_dty, "V"),
        ("buf_w", o_dty, "O"),
    ]
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("tid", "", "tid"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    smQ_elems, smK_elems, smV_elems, smP_elems, smS_elems = BQ * LD_d, BKV * LD_d, BKV * LD_v, BQ * LD_p, nsg * n_kv_8 * 64
    smQ = em.add_tg_array("fa_smq", smQ_elems, "bfloat")
    smK = em.add_tg_array("fa_smk", smK_elems, "bfloat")
    smV = em.add_tg_array("fa_smv", smV_elems, "bfloat")
    smP = em.add_tg_array("fa_smp", smP_elems, "bfloat")
    smS = em.add_tg_array("fa_sms", smS_elems, "float")
    sm_m, sm_l, sm_a = em.add_tg_array("fa_m", BQ, "float"), em.add_tg_array("fa_l", BQ, "float"), em.add_tg_array("fa_a", BQ, "float")

    ret_blk = em.extract_group_and_guard(2, (("q_blk", None), ("b_idx", B)), do_pfx="do_tg")
    em.emit(f"  %q0 = shl nuw i32 %q_blk, {_log2_pow2(BQ)}")
    em.emit("  %sg = lshr i32 %tid, 5")
    em.emit("  %lane = and i32 %tid, 31")
    em.emit("  %sg64 = zext i32 %sg to i64")
    em.emit("  %lane64 = zext i32 %lane to i64")
    em.emit("  %lane64_hi = add nuw i64 %lane64, 32")
    em.emit("  %sg_q0 = shl nuw i32 %sg, 3")
    em.emit("  %sg_q0_64 = zext i32 %sg_q0 to i64")
    em.emit(f"  %sg_q_off = mul nuw i64 %sg_q0_64, {LD_d}")
    em.emit(f"  %sg_p_off = mul nuw i64 %sg_q0_64, {LD_p}")
    em.emit("  %lr0 = lshr i32 %lane, 3")
    em.emit("  %lc = and i32 %lane, 7")
    em.emit("  %lr1 = add nuw i32 %lr0, 4")
    em.emit("  %row_lr0 = add nuw i32 %sg_q0, %lr0")
    em.emit("  %row_lr1 = add nuw i32 %sg_q0, %lr1")
    em.emit("  %row_lr0_64 = zext i32 %row_lr0 to i64")
    em.emit("  %row_lr1_64 = zext i32 %row_lr1 to i64")

    q_b_off = em.linear_offset_i64([("%b_idx", Q_len * D_k)], "qbo")
    k_b_off = em.linear_offset_i64([("%b_idx", KV_len * D_k)], "kbo")
    v_b_off = em.linear_offset_i64([("%b_idx", KV_len * D_v)], "vbo")
    o_b_off = em.linear_offset_i64([("%b_idx", Q_len * D_v)], "obo")

    def _init_ml() -> None:
        t64 = em.zext32("%tid", "t64")
        em.tg_store_f32(sm_m, BQ, t64, _NEG_SENTINEL_F32, "im")
        em.tg_store_f32(sm_l, BQ, t64, _F32_ZERO, "il")

    em.emit_if(em.i32_cmp("ult", "%tid", BQ, "iml_ok"), _init_ml, pfx="iml")
    em.barrier()

    o_acc0, o_acc1 = em.alloc_f32_slots(n_dv_8, "oa0"), em.alloc_f32_slots(n_dv_8, "oa1")
    sg_s_base = em.i64_mul("%sg64", n_kv_8 * 64, "sgsb")
    sm_o_sg = em.tg_gep(smS, smS_elems, "float", em.op("sgoo", "shl nuw i64 %sg64, 6"), "smosg")

    def _kv_tile(k0: str, _: tuple[str, ...]) -> None:
        # Phase 1: S[BQ, BKV] = Q @ K^T via sg8x8
        s_inits = tuple((f"s{kj}", "<64 x float>", em.sg8x8_init_zero(f"s0_{kj}")) for kj in range(n_kv_8))

        def _dk_step(dk0: str, s_cur_t: tuple[str, ...]) -> tuple[str, ...]:
            dk0_64 = em.zext32(dk0, "dk0_64")
            _emit_sg8x8_tg_tile_copy(
                em, pfx="fq", src_buf="%Q", src_atom=q_atom, batch_off64=q_b_off, row0_var="%q0", col0_var=dk0, col0_64_var=dk0_64,
                R=BQ, C_tile=BK_d, LD=LD_d, sm_sym=smQ, sm_elems=smQ_elems, max_wg=max_wg,
                row_lim=Q_len, col_lim=D_k, pred_r=(Q_len % BQ) != 0, pred_c=(D_k % BK_d) != 0, s_r=D_k, s_c=1, s_b=Q_len * D_k,
            )
            _emit_sg8x8_tg_tile_copy(
                em, pfx="fk", src_buf="%K", src_atom=k_atom, batch_off64=k_b_off, row0_var=k0, col0_var=dk0, col0_64_var=dk0_64,
                R=BKV, C_tile=BK_d, LD=LD_d, sm_sym=smK, sm_elems=smK_elems, max_wg=max_wg,
                row_lim=KV_len, col_lim=D_k, pred_r=(KV_len % BKV) != 0, pred_c=(D_k % BK_d) != 0, s_r=D_k, s_c=1, s_b=KV_len * D_k,
            )
            em.barrier()
            cur_s = list(s_cur_t)
            for ks in range(BK_d // 8):
                kk = ks * 8
                mq = em.sg8x8_load_tg(smQ, smQ_elems, em.i64_add("%sg_q_off", kk, f"mqo_{ks}"), LD_d, pfx=f"mq_{ks}")
                for kj in range(n_kv_8):
                    mk = em.sg8x8_load_tg(smK, smK_elems, kj * 8 * LD_d + kk, LD_d, transposed=True, pfx=f"mk_{ks}_{kj}")
                    cur_s[kj] = em.sg8x8_mma(mq, mk, cur_s[kj], f"sc_{ks}_{kj}")
            em.barrier()
            return tuple(cur_s)

        s_done = em.emit_for_loop(0, D_k, BK_d, _dk_step, carried=s_inits, pfx="dk")
        for kj in range(n_kv_8):
            em.sg8x8_store_tg(s_done[kj], em.tg_gep(smS, smS_elems, "float", em.i64_add(sg_s_base, kj * 64, f"sso_{kj}"), f"ssp_{kj}"))
        em.barrier()

        # Phase 2: Per-row online softmax (m, l, alpha) & BF16 P staging into smP
        def _p2_row(r_phi: str, _: tuple[str, ...]) -> None:
            row_tg = em.i32_add("%sg_q0", r_phi, "rtg")
            row_tg64 = em.zext32(row_tg, "rtg64")
            qg, kg = em.i32_add("%q0", row_tg, "qg"), em.i32_add(k0, "%lane", "kg")
            lane_ok = em.i32_cmp("ult", "%lane", BKV, "lok")
            lane_cl = em.i32_sel(lane_ok, "%lane", 0, "lcl")
            kj_off = em.op("kjo", f"shl nuw i64 {em.zext32(em.i32_lshr(lane_cl, 3, 'kjl'), 'kjl64')}, 6")
            r8_off = em.op("r8o", f"shl nuw i64 {em.zext32(r_phi, 'r64')}, 3")
            s_idx = em.i64_add(em.i64_add(em.i64_add(sg_s_base, kj_off, "so0"), r8_off, "so1"), em.zext32(em.i32_and(lane_cl, 7, "kcl"), "kcl64"), "sidx")
            s_mod = em.tg_load_f32(smS, smS_elems, s_idx, "sraw")
            if score_map is not None:
                s_mod = _emit_map_coord_value_f32(em, score_map, s_mod, "fasm")
            g_ok = em.i1_and(lane_ok, em.i32_cmp("ult", kg, KV_len, "kin"), "lkok")
            if score_map is not None:
                g_ok = em.i1_and(g_ok, _emit_affine_guard_i1(em, score_map.guard, qg, kg, "fag"), "gok")

            tmax = em.air_f32("simd_max", em.f32_sel(g_ok, s_mod, _NEG_SENTINEL_F32, "smsk"), attr="#15", pfx="tmax")
            tval = em.f32_cmp("ogt", em.air_f32("simd_sum", em.f32_sel(g_ok, _F32_ONE, _F32_ZERO, "vone"), attr="#15", pfx="tcnt"), _F32_ZERO, "tval")
            mp, lp, ap = em.tg_gep(sm_m, BQ, "float", row_tg64, "mp"), em.tg_gep(sm_l, BQ, "float", row_tg64, "lp"), em.tg_gep(sm_a, BQ, "float", row_tg64, "ap")
            m_old = em.op("mold", f"load float, float addrspace(3)* {mp}, align 4")
            l_old = em.op("lold", f"load float, float addrspace(3)* {lp}, align 4")
            hprev = em.f32_cmp("ogt", l_old, _F32_ZERO, "hprev")
            m_new = em.f32_sel(tval, em.f32_sel(hprev, em.air_fmax(m_old, tmax, "mb"), tmax, "mc"), m_old, "mnew")
            a_exp = em.air_f32("fast_exp", em.f32_sub(m_old, m_new, "dmo"), pfx="aexp")
            alpha = em.f32_sel(em.i1_and(hprev, tval, "bv"), a_exp, em.f32_sel(hprev, _F32_ONE, _F32_ZERO, "an"), "alp")
            p_val = em.f32_sel(em.i1_and(g_ok, tval, "pok"), em.air_f32("fast_exp", em.f32_sub(s_mod, m_new, "dmc"), pfx="pexp"), _F32_ZERO, "pval")
            l_new = em.f32_add(em.f32_mul(l_old, alpha, "lsc"), em.air_f32("simd_sum", p_val, attr="#15", pfx="psum"), "lnew")

            def _st_p() -> None:
                p_ptr = em.tg_gep(smP, smP_elems, "bfloat", em.i64_add(em.i64_mul(row_tg64, LD_p, "pro"), "%lane64", "pi"), "pptr")
                em.emit(f"  store bfloat {em.op('pbf', f'fptrunc float {p_val} to bfloat')}, bfloat addrspace(3)* {p_ptr}, align 2")

            em.emit_if(lane_ok, _st_p, pfx="stp")
            em.emit_if(
                em.i32_cmp("eq", "%lane", 0, "isl0"),
                lambda: (
                    em.emit(f"  store float {m_new}, float addrspace(3)* {mp}, align 4"),
                    em.emit(f"  store float {l_new}, float addrspace(3)* {lp}, align 4"),
                    em.emit(f"  store float {alpha}, float addrspace(3)* {ap}, align 4"),
                ),
                pfx="stml",
            )

        em.emit_for_loop(0, 8, 1, _p2_row, pfx="p2")
        em.barrier()

        alp0, alp1 = em.tg_load_f32(sm_a, BQ, "%row_lr0_64", "alp0"), em.tg_load_f32(sm_a, BQ, "%row_lr1_64", "alp1")
        # Phase 3: dO = P @ V via sg8x8 and O = alpha * O + dO
        for dv0 in range(0, D_v_pad, BV_d):
            dv0_v = em.i32_add("0", dv0, f"dv0_{dv0}")
            _emit_sg8x8_tg_tile_copy(
                em, pfx=f"fv{dv0}", src_buf="%V", src_atom=v_atom, batch_off64=v_b_off, row0_var=k0, col0_var=dv0_v, col0_64_var=em.zext32(dv0_v, f"dv0_64_{dv0}"),
                R=BKV, C_tile=BV_d, LD=LD_v, sm_sym=smV, sm_elems=smV_elems, max_wg=max_wg,
                row_lim=KV_len, col_lim=D_v, pred_r=(KV_len % BKV) != 0, pred_c=(D_v % BV_d) != 0, s_r=D_v, s_c=1, s_b=KV_len * D_v,
            )
            em.barrier()
            for dj_loc in range(min(BV_d // 8, n_dv_8 - dv0 // 8)):
                dj = dv0 // 8 + dj_loc
                pv_acc = em.sg8x8_init_zero(f"pva0_{dj}")
                for ks in range(n_kv_8):
                    kk = ks * 8
                    mp_m = em.sg8x8_load_tg(smP, smP_elems, em.i64_add("%sg_p_off", kk, f"mpo_{dj}_{ks}"), LD_p, pfx=f"mp_{dj}_{ks}")
                    mv_m = em.sg8x8_load_tg(smV, smV_elems, kk * LD_v + dj_loc * 8, LD_v, pfx=f"mv_{dj}_{ks}")
                    pv_acc = em.sg8x8_mma(mp_m, mv_m, pv_acc, f"pva_{dj}_{ks + 1}")
                em.sg8x8_store_tg(pv_acc, sm_o_sg)
                em.barrier()
                for hi, (slot, alp_v, lidx_v) in enumerate(((o_acc0[dj], alp0, "%lane64"), (o_acc1[dj], alp1, "%lane64_hi"))):
                    op_p = em.op(f"op_{dj}_{hi}", f"getelementptr inbounds float, float addrspace(3)* {sm_o_sg}, i64 {lidx_v}")
                    dv_v = em.op(f"dv_{dj}_{hi}", f"load float, float addrspace(3)* {op_p}, align 4")
                    em.store_slot(slot, em.f32_add(em.f32_mul(em.load_slot(slot, f"ov_{dj}_{hi}"), alp_v, f"os_{dj}_{hi}"), dv_v, f"ou_{dj}_{hi}"))
                em.barrier()

    em.emit_for_loop(0, KV_len, BKV, _kv_tile, pfx="kv")

    # Phase 4: Finalize O = o_acc / l and optional LSE = m + log(l)
    inv_ls = [
        _emit_online_softmax_inv_l(em, em.tg_load_f32(sm_l, BQ, row_idx, f"lf{hi}"), f"inv{hi}")[2]
        for hi, row_idx in enumerate(("%row_lr0_64", "%row_lr1_64"))
    ]
    qg0, qg1 = em.i32_add("%q0", "%row_lr0", "qg0"), em.i32_add("%q0", "%row_lr1", "qg1")
    for dj in range(n_dv_8):
        dg = em.i32_add("%lc", dj * 8, f"dg_{dj}")
        dok = em.i32_cmp("ult", dg, D_v, f"dok_{dj}")
        for hi, (qg_v, slot, inv_v) in enumerate(((qg0, o_acc0[dj], inv_ls[0]), (qg1, o_acc1[dj], inv_ls[1]))):
            ok = em.i1_and(em.i32_cmp("ult", qg_v, Q_len, f"qok_{dj}_{hi}"), dok, f"ook_{dj}_{hi}")

            def _st_o(qv: str = qg_v, dv: str = dg, s: str = slot, iv: str = inv_v, t: str = f"{dj}_{hi}") -> None:
                on = _emit_fused_epilogue_f32(em, em.f32_mul(em.load_slot(s, f"fov_{t}"), iv, f"fon_{t}"), plan, pfx=f"faep_{t}")
                oi = em.i64_add(o_b_off, em.linear_offset_i64([(qv, D_v), (dv, 1)], f"foi_{t}"), f"foa_{t}")
                em.store_elem_f32("%O", oi, on, o_atom, f"fasto_{t}")

            em.emit_if(ok, _st_o, pfx=f"sto_{dj}_{hi}")

    if save_lse:
        rt_lse = em.i32_add("%sg_q0", "%lane", "rtlse")
        qg_lse = em.i32_add("%q0", rt_lse, "qglse")
        ok_lse = em.i1_and(em.i32_cmp("ult", "%lane", 8, "llt8"), em.i32_cmp("ult", qg_lse, Q_len, "qoklse"), "oklse")

        def _st_lse() -> None:
            rt64 = em.zext32(rt_lse, "rt64")
            mv_l, lv_l = em.tg_load_f32(sm_m, BQ, rt64, "mvl"), em.tg_load_f32(sm_l, BQ, rt64, "lvl")
            rok_l, lsf_l, _ = _emit_online_softmax_inv_l(em, lv_l, "flse")
            lse_fin = _emit_lse_value_f32(em, mv_l, lsf_l, rok_l, "flsv")
            em.store_elem_f32("%LSE", em.linear_offset_i64([("%b_idx", Q_len), (qg_lse, 1)], "lsei"), lse_fin, TensorAtom.FP32, "stlse")

        em.emit_if(ok_lse, _st_lse, pfx="stlse", done_lbl=ret_blk)
    else:
        em.br(ret_blk)

    spec, fn_ir = em.finish_kernel(dyn_args, ret_blk, max_wg=max_wg, fn_attr="#16")
    return spec, fn_ir, BQ, BKV


# ---------------------------------------------------------------------------
# 5c. First-Class IndirectTileDomain Lowering (grouped_moe, paged_kv, ragged_ep)
# ---------------------------------------------------------------------------


def _lower_indirect_grouped_moe_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
    *,
    weight_micro: CodecMicroProgram | None = None,
) -> tuple[AirKernelSpec, str]:
    """Lower ``IndirectTileDomain(mode="grouped_moe")`` (raw BF16/FP32 or ``CodecMicroIR`` weights + SwiGLU/GeGLU)."""
    ind = prog.indirect_domain
    if ind is None or ind.mode != "grouped_moe":
        raise ValueError(f"Expected IndirectTileDomain(mode='grouped_moe'), got {ind!r}")

    meta, ep_params = dict(prog.metadata), dict(prog.epilogue.params)
    H, E = int(meta.get("hidden_dim", prog.k)), int(meta.get("num_experts", ind.group_count))
    act_str = str(meta.get("activation", ep_params.get("activation", "")) or "").lower()
    is_gated = act_str in ("swiglu", "geglu") and ind.direction != "backward"
    inter_dim = int(meta.get("inter_dim", (prog.n // 2) if is_gated else prog.n))
    n_out = (2 * inter_dim) if is_gated else inter_dim
    if weight_micro is not None and (H <= 0 or (H % 64) != 0):
        raise ValueError(f"Codec-fused grouped_moe requires H > 0 and H % 64 == 0, got H={H}")
    h_blocks = H // 64 if weight_micro is not None else 0

    x_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.BF16
    w_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else x_atom
    o_atom = _out_atom(prog)

    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(x_atom)[1], "X")]
    dyn_args_l.extend(_codec_air_dyn_args(weight_micro, "W_") if weight_micro is not None else [("buf_r", _atom_llvm_ty(w_atom)[1], "W")])
    dyn_args_l.extend([("buf_r", "i32", "EXPERT_OFFSETS"), ("buf_r", "i32", "TOKEN_INDICES"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O")])
    if plan.has_bias:
        dyn_args_l.append(("buf_r", "float", "BIAS"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("col_idx", inter_dim), ("exp_idx", E)), do_pfx="do_exp")
    exp64 = em.zext32("%exp_idx", "exp64")
    r_start = em.load_g_i32("%EXPERT_OFFSETS", exp64, "rstart")
    r_end = em.load_g_i32("%EXPERT_OFFSETS", em.i64_add(exp64, 1, "expp1"), "rend")
    lane2 = em.i32_shl("%lane", 1, "lane2") if weight_micro is not None else ""
    lane2_1 = em.i32_or(lane2, 1, "lane2_1") if weight_micro is not None else ""
    w_tg_lut = _preload_codec_lut_to_tg(em, weight_micro, "W_", pfx="mlut") if weight_micro is not None else None

    def _emit_moe_dot(row_var: str, x_base64: str, pfx: str) -> str:
        if weight_micro is None:
            w_base = em.linear_offset_i64([("%exp_idx", n_out * H), (row_var, H)], f"{pfx}_wb")
            return _emit_contract_dot_f32(em, "%X", x_base64, 1, x_atom, "%W", w_base, 1, w_atom, H, cooperative_simd=True, pfx=f"{pfx}_dot")
        w_blk_base = em.linear_offset_i64([("%exp_idx", n_out * h_blocks), (row_var, h_blocks)], f"{pfx}_wbb")
        return _emit_codec_dot_loop(
            em, "%X", x_base64, 1, x_atom, weight_micro, "W_", w_blk_base, h_blocks, lane2, lane2_1, pfx, tg_lut_ptrs=w_tg_lut
        )

    def _tok_step(r_phi: str, _: tuple[str, ...]) -> None:
        tok_id = em.load_g_i32("%TOKEN_INDICES", em.zext32(r_phi, "r64"), "tokid")
        x_base = em.linear_offset_i64([(tok_id, H)], "xb")
        if is_gated:
            val = _emit_gated_act_f32(em, _emit_moe_dot("%col_idx", x_base, "gt"), _emit_moe_dot(em.i32_add("%col_idx", inter_dim, "upcol"), x_base, "up"), act_str, "mglu")
        else:
            val = _emit_moe_dot("%col_idx", x_base, "ln")
            if act_str in ("silu", "gelu", "relu", "tanh"):
                a_ir, val = _emit_scalar_epilogue_f32(val, EpilogueSpec(act=act_str), pfx=em.ssa("mact")[1:])
                em.emit_block(a_ir)
        val = _emit_fused_epilogue_f32(
            em, val, plan,
            bias_buf="%BIAS" if plan.has_bias else None,
            bias_idx64=em.linear_offset_i64([("%col_idx", 1)], "mbi") if plan.has_bias else None,
            pfx="mep",
        )
        em.emit_if(
            em.i32_cmp("eq", "%lane", 0, "isl0"),
            lambda: em.store_elem_f32("%O", em.linear_offset_i64([(r_phi, inter_dim), ("%col_idx", 1)], "oi"), val, o_atom, "sto"),
            pfx="st_o",
        )

    em.emit_for_loop(r_start, r_end, 1, _tok_step, pfx="r", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_indirect_paged_kv_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
    *,
    kv_micro: CodecMicroProgram | None = None,
) -> tuple[AirKernelSpec, str]:
    """Lower ``IndirectTileDomain(mode="paged_kv")`` to Paged FlashAttention (raw or ``CodecMicroIR`` KV)."""
    ind = prog.indirect_domain
    if ind is None or ind.mode != "paged_kv":
        raise ValueError(f"Expected IndirectTileDomain(mode='paged_kv'), got {ind!r}")
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"paged_kv program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None

    meta, ep_params = dict(prog.metadata), dict(prog.epilogue.params)
    B = int(meta.get("batch_seqs", ind.group_count))
    Hq = int(meta.get("num_q_heads", max(1, int(prog.batch) // max(1, B))))
    Hkv = int(meta.get("num_kv_heads", Hq))
    gqa_ratio, total_bh = max(1, Hq // max(1, Hkv)), B * Hq
    Q_len, S_max, P = int(qk_node.m), int(meta.get("max_seq_len", qk_node.n)), int(ind.page_size)
    max_pages = int(meta.get("max_pages_per_seq", (S_max + P - 1) // P))
    D_k, D_v = int(meta.get("D_k", qk_node.k)), int(meta.get("D_v", pv_node.n))
    causal, window_size = bool(meta.get("causal", True)), int(meta.get("window_size", 0))
    save_lse = bool(ep_params.get("save_lse", meta.get("save_lse", False)))
    if kv_micro is not None and (D_k <= 0 or (D_k % 64) != 0 or D_v <= 0 or (D_v % 64) != 0):
        raise ValueError(f"Codec-fused paged_kv requires D_k and D_v multiples of 64, got D_k={D_k}, D_v={D_v}")
    dk_blocks, dv_blocks = (D_k // 64, D_v // 64) if kv_micro is not None else (0, 0)

    q_atom, k_atom, v_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom, _out_atom(prog)
    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q")]
    if kv_micro is not None:
        dyn_args_l.extend(_codec_air_dyn_args(kv_micro, "K_"))
        dyn_args_l.extend(_codec_air_dyn_args(kv_micro, "V_"))
    else:
        dyn_args_l.extend([("buf_r", _atom_llvm_ty(k_atom)[1], "K_CACHE"), ("buf_r", _atom_llvm_ty(v_atom)[1], "V_CACHE")])
    dyn_args_l.extend([("buf_r", "i32", "BLOCK_TABLES"), ("buf_r", "i32", "SEQ_LENS"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O")])
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("bh_idx", total_bh)), do_pfx="do_q")
    b_seq, hq_idx = _emit_udiv_urem_const(em, "%bh_idx", Hq, "bh")
    hkv_idx = _emit_udiv_urem_const(em, hq_idx, gqa_ratio, "gqa")[0] if gqa_ratio > 1 else hq_idx
    q_base = em.linear_offset_i64([("%bh_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    o_base = em.linear_offset_i64([("%bh_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")
    pt_b_base = em.linear_offset_i64([(b_seq, max_pages)], "ptb")

    sl_raw = em.load_g_i32("%SEQ_LENS", em.zext32(b_seq, "b64"), "slraw")
    sl_p0 = em.i32_sel(em.i32_cmp("sgt", sl_raw, 0, "slpos"), sl_raw, 0, "slp0")
    seq_len = em.i32_sel(em.i32_cmp("ule", sl_p0, S_max, "slle"), sl_p0, S_max, "seqlen")

    base_pos = em.i32_sel(em.i32_cmp("uge", seq_len, Q_len, "geq"), em.i32_sub(seq_len, Q_len, "slsq", flags=""), 0, "bpos")
    q_abs = em.i32_add("%q_idx", base_pos, "qabs")
    if causal:
        qa_p1 = em.i32_add(q_abs, 1, "qap1")
        k_end = em.i32_sel(em.i32_cmp("ult", qa_p1, seq_len, "ltsl"), qa_p1, seq_len, "kend")
    else:
        k_end = seq_len
    if window_size > 0:
        k_start = em.i32_sel(em.i32_cmp("ugt", q_abs, window_size, "gtw"), em.i32_sub(q_abs, window_size, "qamw", flags=""), 0, "kstart")
        if not causal:
            qa_pw = em.i32_add(q_abs, window_size + 1, "qapw")
            k_end = em.i32_sel(em.i32_cmp("ult", qa_pw, k_end, "ltw"), qa_pw, k_end, "kendw")
    else:
        k_start = "0"

    m_slot, l_slot = em.alloca_f32(_NEG_SENTINEL_F32, "m_slot"), em.alloca_f32(_F32_ZERO, "l_slot")
    k_tg_lut: dict[str, tuple[str, str, int]] | None = None
    v_tg_lut: dict[str, tuple[str, str, int]] | None = None
    if kv_micro is not None:
        lane2 = em.i32_shl("%lane", 1, "lane2")
        lane2_1 = em.i32_or(lane2, 1, "lane2_1")
        o_slots_a, o_slots_b = em.alloc_f32_slots(dv_blocks, "poa"), em.alloc_f32_slots(dv_blocks, "pob")
        k_tg_lut = _preload_codec_lut_to_tg(em, kv_micro, "K_", pfx="pklut")
        v_tg_lut = _preload_codec_lut_to_tg(em, kv_micro, "V_", pfx="pvlut")
        n_d_iters, o_slots = 0, []
    else:
        lane2, lane2_1 = "", ""
        n_d_iters = (D_v + 31) // 32
        o_slots = em.alloc_f32_slots(n_d_iters, "po")
        o_slots_a, o_slots_b = [], []

    pg_start = "0" if k_start == "0" else _emit_udiv_urem_const(em, k_start, P, "pgs")[0]
    pg_has = em.i32_cmp("ugt", k_end, k_start, "pghas")
    pg_last, _ = _emit_udiv_urem_const(em, em.i32_sel(pg_has, em.i32_sub(k_end, 1, "kem1", flags=""), 0, "kes"), P, "pgl")
    pg_end = em.i32_sel(pg_has, em.i32_add(pg_last, 1, "pgp1"), pg_start, "pgend")

    def _page_step(pg_phi: str, _: tuple[str, ...]) -> None:
        phys_pg = em.load_g_i32("%BLOCK_TABLES", em.i64_offset(pt_b_base, pg_phi, 1, "pti"), "physpg")
        pg_kbase = em.i32_mul(pg_phi, P, "pgkb")
        slot_pg_base = em.linear_offset_i64([(phys_pg, Hkv * P), (hkv_idx, P)], "spgb")

        def _slot_step(po_phi: str, __: tuple[str, ...]) -> None:
            k_pos = em.i32_add(pg_kbase, po_phi, "kpos")
            k_valid = em.i32_cmp("ult", k_pos, k_end, "klt")
            if k_start != "0":
                k_valid = em.i1_and(em.i32_cmp("uge", k_pos, k_start, "kge"), k_valid, "kval")

            def _do_slot() -> None:
                slot64 = em.i64_add(slot_pg_base, em.zext32(po_phi, "po64"), "slot64")
                if kv_micro is not None:
                    score = _emit_codec_qk_dot(
                        em, q_base, q_atom, kv_micro, em.i64_mul(slot64, dk_blocks, "pkbb"), dk_blocks, lane2, lane2_1, "pqk",
                        tg_lut_ptrs=k_tg_lut,
                    )
                else:
                    score = _emit_contract_dot_f32(
                        em, "%Q", q_base, 1, q_atom, "%K_CACHE", em.i64_mul(slot64, D_k, "pkrb"), 1, k_atom, D_k, cooperative_simd=True, pfx="pqk"
                    )
                if score_map is not None:
                    score = _emit_map_coord_value_f32(em, score_map, score, "psmod")
                m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, em.load_slot(m_slot, "pmo"), em.load_slot(l_slot, "plo"), score, "psm")
                em.store_slot(m_slot, m_new)
                em.store_slot(l_slot, l_new)
                if kv_micro is not None:
                    _emit_codec_pv_accum(
                        em, kv_micro, em.i64_mul(slot64, dv_blocks, "pvbb"), dv_blocks, o_slots_a, o_slots_b, alpha, p_val, "ppv",
                        tg_lut_ptrs=v_tg_lut,
                    )
                else:
                    v_row = em.i64_mul(slot64, D_v, "pvrb")
                    for di in range(n_d_iters):
                        d_var = "%lane" if di == 0 else em.i32_add("%lane", di * 32, f"pdv_{di}")
                        em.emit_if(
                            em.i32_cmp("ult", d_var, D_v, f"pdok_{di}"),
                            lambda dv=d_var, i=di: _emit_slot_rescale_fma(
                                em, o_slots[i], alpha, p_val, em.load_elem_f32("%V_CACHE", em.i64_offset(v_row, dv, 1, f"pvi_{i}"), v_atom, f"pv{i}"), f"ppv{i}"
                            ),
                            pfx=f"ppv_{di}",
                        )

            em.emit_if(k_valid, _do_slot, pfx="po")

        em.emit_for_loop(0, P, 1, _slot_step, pfx="po")

    em.emit_for_loop(pg_start, pg_end, 1, _page_step, pfx="pg")
    m_fin, l_fin = em.load_slot(m_slot, "mfin"), em.load_slot(l_slot, "lfin")
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, "pinv")
    if kv_micro is not None:
        _emit_codec_o_slots_store(em, o_slots_a, o_slots_b, o_base, o_atom, inv_l, dv_blocks, lane2, lane2_1, plan, "post")
    else:
        _emit_o_slots_store(em, o_slots, o_base, "%O", o_atom, inv_l, D_v, plan, "post")
    if save_lse:
        _emit_lse_lane0_store(
            em, "%LSE", lambda: em.linear_offset_i64([("%bh_idx", Q_len), ("%q_idx", 1)], "plsei"),
            m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx="pstlse",
        )
    else:
        em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_indirect_ragged_ep_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower ``IndirectTileDomain(mode="ragged_ep")`` forward gather-dispatch & reverse weighted combine adjoint."""
    ind = prog.indirect_domain
    if ind is None or ind.mode != "ragged_ep":
        raise ValueError(f"Expected IndirectTileDomain(mode='ragged_ep'), got {ind!r}")
    meta = dict(prog.metadata)
    T, H = int(meta.get("max_tokens", prog.m)), int(meta.get("hidden_dim", prog.n))
    R, K_top = int(meta.get("num_ranks", ind.group_count)), int(meta.get("top_k", 1))
    total_routed = int(meta.get("total_routed", T * K_top))

    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    _, x_dty, _ = _atom_llvm_ty(x_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)
    em = _AirFuncEmitter(kernel_name)

    if ind.direction == "dispatch":
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", x_dty, "X"), ("buf_r", "i32", "RANK_OFFSETS"), ("buf_r", "i32", "DISPATCH_IDX"),
            ("buf_w", o_dty, "Y"), ("lane", "", "lane"), ("group_u2", "", "group"),
        )
        em.emit("  %h_blk = extractelement <2 x i32> %group, i64 0")
        em.emit("  %r_idx = extractelement <2 x i32> %group, i64 1")
        em.emit("  %h_idx = add nuw i32 " + em.i32_shl("%h_blk", 5, "hb") + ", %lane")
        do_disp, ret_blk = em.lbl("do_disp"), em.lbl("ret")
        em.cbr(em.i1_and(em.i32_cmp("ult", "%h_idx", H, "hok"), em.i32_cmp("ult", "%r_idx", R, "rok"), "hrok"), do_disp, ret_blk)
        em.label(do_disp)
        r64, h64 = em.zext32("%r_idx", "r64"), em.zext32("%h_idx", "h64")
        s_start = em.load_g_i32("%RANK_OFFSETS", r64, "sstart")
        s_end = em.load_g_i32("%RANK_OFFSETS", em.i64_add(r64, 1, "rp1"), "send")

        def _disp_step(s_phi: str, _: tuple[str, ...]) -> None:
            s64 = em.zext32(s_phi, "s64")
            src_tok = em.load_g_i32("%DISPATCH_IDX", s64, "srctok")

            def _copy() -> None:
                xv = _emit_fused_epilogue_f32(em, em.load_elem_f32("%X", em.i64_add(em.i64_mul(em.zext32(src_tok, "src64"), H, "xro"), h64, "xi"), x_atom, "dx"), plan, pfx="dep")
                em.store_elem_f32("%Y", em.i64_add(em.i64_mul(s64, H, "yro"), h64, "yi"), xv, o_atom, "dy")

            em.emit_if(em.i32_cmp("ult", src_tok, T, "tokok"), _copy, pfx="cp")

        em.emit_for_loop(s_start, s_end, 1, _disp_step, pfx="s", done_lbl=ret_blk)
        return em.finish_kernel(dyn_args, ret_blk)

    dyn_args = (
        ("buf_r", x_dty, "X_ROUTED"), ("buf_r", "i32", "COMBINE_IDX"), ("buf_r", "float", "WEIGHTS"),
        ("buf_w", o_dty, "Y"), ("lane", "", "lane"), ("group_u2", "", "group"),
    )
    em.emit("  %h_blk = extractelement <2 x i32> %group, i64 0")
    em.emit("  %t_idx = extractelement <2 x i32> %group, i64 1")
    em.emit("  %h_idx = add nuw i32 " + em.i32_shl("%h_blk", 5, "hb") + ", %lane")
    do_comb, ret_blk = em.lbl("do_comb"), em.lbl("ret")
    em.cbr(em.i1_and(em.i32_cmp("ult", "%h_idx", H, "hok"), em.i32_cmp("ult", "%t_idx", T, "tok"), "htok"), do_comb, ret_blk)
    em.label(do_comb)
    h64 = em.zext32("%h_idx", "h64")
    tk_base = em.linear_offset_i64([("%t_idx", K_top)], "tkb")
    acc_slot = em.alloca_f32(_F32_ZERO, "acc_slot")

    def _comb_step(k_phi: str, _: tuple[str, ...]) -> None:
        ci = em.i64_add(tk_base, em.zext32(k_phi, "k64"), "ci")
        slot = em.load_g_i32("%COMBINE_IDX", ci, "slot")

        def _add() -> None:
            wv = em.load_elem_f32("%WEIGHTS", ci, TensorAtom.FP32, "wv")
            xv = em.load_elem_f32("%X_ROUTED", em.i64_add(em.i64_mul(em.zext32(slot, "sl64"), H, "xro"), h64, "xi"), x_atom, "cx")
            em.store_slot(acc_slot, em.f32_fma(em.load_slot(acc_slot, "ac"), wv, xv, "acn"))

        em.emit_if(em.i32_cmp("ult", slot, total_routed, "slok"), _add, pfx="ka")

    em.emit_for_loop(0, K_top, 1, _comb_step, pfx="k")
    fin_v = _emit_fused_epilogue_f32(em, em.load_slot(acc_slot, "finv"), plan, pfx="cep")
    em.store_elem_f32("%Y", em.linear_offset_i64([("%t_idx", H), ("%h_idx", 1)], "yi"), fin_v, o_atom, "cy")
    em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
# 5d. 2-Stage Split-Reduction Lowerers (Split-K GEMM, Split-KV FlashDecoding, Split-Vocab LSE)
# ---------------------------------------------------------------------------


def _lower_split_c0_stage1_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    *,
    weight_micro: CodecMicroProgram | None = None,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 1 of Split-K GEMM (``C0_ADD``, raw or ``CodecMicroIR``) -> FP32 ``PARTIAL[B, S, M, N]``."""
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"Split-K Stage 1 program {prog.name!r} has no ContractNode in fold.body")
    cn, meta = contracts[0], dict(prog.metadata)
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    splits = max(1, int(meta.get("split_factor", prog.fold.split_factor)))
    a_atom, b_atom = cn.lhs.primary_atom, cn.rhs.primary_atom
    (sa_b, sa_m, sa_k), (sb_b, sb_n, sb_k) = _resolve_ab_strides(prog, cn, M, N, K)

    if weight_micro is not None:
        if K <= 0 or (K % 64) != 0:
            raise ValueError(f"Codec-fused Split-K Stage 1 requires K > 0 and K % 64 == 0, got K={K}")
        n_blocks = K // 64
        blocks_per_split = max(1, math.ceil(n_blocks / splits))
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", _atom_llvm_ty(a_atom)[1], "A"),
            *_codec_air_dyn_args(weight_micro, "W_"),
            ("buf_w", "float", "PARTIAL"),
            ("lane", "", "lane"),
            ("group_u3", "", "group"),
        )
        em = _AirFuncEmitter(kernel_name)
        em.emit("  %m_idx = extractelement <3 x i32> %group, i64 0")
        em.emit("  %n_idx = extractelement <3 x i32> %group, i64 1")
        em.emit("  %bs_idx = extractelement <3 x i32> %group, i64 2")
        em.emit(f"  %b_idx = udiv i32 %bs_idx, {splits}")
        em.emit(f"  %s_idx = urem i32 %bs_idx, {splits}")
        do_work, ret_blk = em.lbl("do_s1"), em.lbl("ret")
        all_ok = em.i1_and(
            em.i1_and(em.i32_cmp("ult", "%m_idx", M, "mok"), em.i32_cmp("ult", "%n_idx", N, "nok"), "mn"),
            em.i32_cmp("ult", "%b_idx", B, "bok"),
            "all",
        )
        em.cbr(all_ok, do_work, ret_blk)

        em.label(do_work)
        kb_sraw = em.i32_mul("%s_idx", blocks_per_split, "kbs_raw")
        kb_start = em.i32_sel(em.i32_cmp("ult", kb_sraw, n_blocks, "kbs_lt"), kb_sraw, n_blocks, "kb_s")
        kb_eraw = em.i32_add(kb_start, blocks_per_split, "kbe_raw")
        kb_end = em.i32_sel(em.i32_cmp("ult", kb_eraw, n_blocks, "kbe_lt"), kb_eraw, n_blocks, "kb_e")
        a_base = em.i64_add_const(
            em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab"),
            _layout_offset_elems(cn.lhs.layout),
            "abo",
        )
        w_row_blk_base = em.linear_offset_i64([("%b_idx", N * n_blocks), ("%n_idx", n_blocks)], "wbb")
        lane2 = em.i32_shl("%lane", 1, "lane2")
        lane2_1 = em.i32_or(lane2, 1, "lane2_1")
        tg_lut_ptrs = _preload_codec_lut_to_tg(em, weight_micro, "W_", pfx="sklut")
        val = _emit_apply_maps_f32(
            em,
            maps,
            _emit_codec_dot_loop(
                em, "%A", a_base, sa_k, a_atom, weight_micro, "W_", w_row_blk_base,
                kb_end, lane2, lane2_1, "skcd", kb_start=kb_start, tg_lut_ptrs=tg_lut_ptrs,
            ),
            "s1mc",
        )
        p_idx = em.linear_offset_i64([("%b_idx", splits * M * N), ("%s_idx", M * N), ("%m_idx", N), ("%n_idx", 1)], "pi")
        em.emit_if(
            em.i32_cmp("eq", "%lane", 0, "isl0"),
            lambda: em.store_elem_f32("%PARTIAL", p_idx, val, TensorAtom.FP32, "stp"),
            pfx="stp0",
            done_lbl=ret_blk,
        )
        return em.finish_kernel(dyn_args, ret_blk)

    chunk = max(1, int(meta.get("split_chunk", math.ceil(K / splits))))
    dyn_args = (
        ("buf_r", _atom_llvm_ty(a_atom)[1], "A"),
        ("buf_r", _atom_llvm_ty(b_atom)[1], "B"),
        ("buf_w", "float", "PARTIAL"),
        ("lane", "", "lane"),
        ("group_u3", "", "group"),
    )

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %m_idx = extractelement <3 x i32> %group, i64 0")
    em.emit("  %n_blk = extractelement <3 x i32> %group, i64 1")
    em.emit("  %bs_idx = extractelement <3 x i32> %group, i64 2")
    em.emit(f"  %b_idx = udiv i32 %bs_idx, {splits}")
    em.emit(f"  %s_idx = urem i32 %bs_idx, {splits}")
    em.emit("  %n_idx = add nuw i32 " + em.i32_shl("%n_blk", 5, "nb") + ", %lane")
    do_work, ret_blk = em.lbl("do_s1"), em.lbl("ret")
    all_ok = em.i1_and(em.i1_and(em.i32_cmp("ult", "%m_idx", M, "mok"), em.i32_cmp("ult", "%n_idx", N, "nok"), "mn"), em.i32_cmp("ult", "%b_idx", B, "bok"), "all")
    em.cbr(all_ok, do_work, ret_blk)

    em.label(do_work)
    k_start = em.i32_mul("%s_idx", chunk, "ks")
    k_eraw = em.i32_add(k_start, chunk, "ke_raw")
    k_end = em.i32_sel(em.i32_cmp("ult", k_eraw, K, "klt"), k_eraw, K, "ke")
    a_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab"), _layout_offset_elems(cn.lhs.layout), "abo")
    b_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sb_b), ("%n_idx", sb_n)], "bb"), _layout_offset_elems(cn.rhs.layout), "bbo")
    val = _emit_apply_maps_f32(
        em, maps, _emit_contract_dot_f32(em, "%A", a_base, sa_k, a_atom, "%B", b_base, sb_k, b_atom, k_end, k_start=k_start, pfx="sk"), "s1mc"
    )
    p_idx = em.linear_offset_i64([("%b_idx", splits * M * N), ("%s_idx", M * N), ("%m_idx", N), ("%n_idx", 1)], "pi")
    em.store_elem_f32("%PARTIAL", p_idx, val, TensorAtom.FP32, "stp")
    em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c0_stage2_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 2 of Split-K GEMM (``C0_ADD``) summing ``splits`` FP32 partials + fused epilogue."""
    meta = dict(prog.metadata)
    B, M, N = int(prog.batch), int(prog.m), int(prog.n)
    splits = max(1, int(meta.get("split_factor", prog.fold.domain_extent)))
    o_atom = _out_atom(prog)
    _, o_dty, _ = _atom_llvm_ty(o_atom)
    o_st = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)

    dyn_args = _c0_epilogue_dyn_args(
        [("buf_r", "float", "PARTIAL"), ("buf_w", o_dty, "O")], plan, o_dty, [("lane", "", "lane"), ("group_u3", "", "group")]
    )
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("n_blk", None), ("b_idx", B)), do_pfx="do_row")

    def _combine_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.i32_cmp("ult", n_var, N, f"{pfx}_nok")

        def _body() -> str:
            base_mn = em.linear_offset_i64([("%b_idx", splits * M * N), ("%m_idx", N), (n_var, 1)], f"{pfx}_pb")
            (acc,) = em.emit_for_loop(
                0, splits, 1,
                lambda s, c: (em.f32_add(c[0], em.load_elem_f32("%PARTIAL", em.i64_offset(base_mn, s, M * N, f"{pfx}_pi"), TensorAtom.FP32, f"{pfx}_p"), f"{pfx}_an"),),
                carried=(("a", "float", _F32_ZERO),), pfx=f"{pfx}_s",
            )
            return _emit_c0_epilogue_for_col(em, acc, (), plan, n_var, o_st, o_atom, f"{pfx}_ep")

        return em.emit_if_val(n_ok, _body, _F32_ZERO, pfx=pfx), n_ok

    so_b, so_m, so_n = o_st
    _emit_c0_col_dispatch_and_store(
        em, plan, _combine_col,
        lambda nv, vf, pf: em.store_elem_f32("%O", em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (nv, so_n)], f"{pf}_oi"), vf, o_atom, pf, coherent=plan.direct_ring_publish),
        ret_blk,
    )
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c1_softmax_stage1_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    *,
    kv_micro: CodecMicroProgram | None = None,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 1 of Split-KV FlashDecoding (``C1_ONLINE_SOFTMAX``) -> partial ``(O_s, LSE_s)``."""
    if kv_micro is not None:
        return _lower_c1_online_softmax_codec_kernel(prog, kernel_name, None, kv_micro, is_split_stage1=True)
    return _emit_c1_online_softmax_streaming(prog, kernel_name, None, is_split_stage1=True)


def _lower_split_c1_softmax_stage2_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 2 of Split-KV FlashDecoding: exact LSE-weighted combine of ``(O_s, LSE_s)``."""
    meta = dict(prog.metadata)
    B, Q_len, D_v = int(prog.batch), int(prog.m), int(meta.get("D_v", prog.n))
    splits = max(1, int(meta.get("split_factor", prog.fold.domain_extent)))
    save_lse, o_atom = _save_lse_flag(prog), _out_atom(prog)

    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", "float", "PARTIAL_O"), ("buf_r", "float", "PARTIAL_LSE"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O")]
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")
    po_b_base = em.linear_offset_i64([("%b_idx", splits * Q_len * D_v), ("%q_idx", D_v)], "pob")
    pl_b_base = em.linear_offset_i64([("%b_idx", splits * Q_len), ("%q_idx", 1)], "plb")
    o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")
    n_d_iters = (D_v + 31) // 32
    o_slots = em.alloc_f32_slots(n_d_iters, "o_reg")

    def _s_step(s_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        s64 = em.zext32(s_phi, "s64")
        lse_s = em.load_elem_f32("%PARTIAL_LSE", em.i64_add(pl_b_base, em.i64_mul(s64, Q_len, "plo"), "pli"), TensorAtom.FP32, "lses")
        is_valid = _emit_lse_valid_i1(em, lse_s, "true", "sv")

        def _combine() -> tuple[str, str]:
            m_new, l_new, alpha, w_s = _emit_online_softmax_step(em, m_cur, l_cur, lse_s, "cb")
            po_row = em.i64_add(po_b_base, em.i64_mul(s64, Q_len * D_v, "poso"), "porow")
            for di in range(n_d_iters):
                d_var = "%lane" if di == 0 else em.i32_add("%lane", di * 32, f"dv_{di}")
                em.emit_if(
                    em.i32_cmp("ult", d_var, D_v, f"dok_{di}"),
                    lambda dv=d_var, i=di: _emit_slot_rescale_fma(
                        em, o_slots[i], alpha, w_s, em.load_elem_f32("%PARTIAL_O", em.i64_offset(po_row, dv, 1, f"poi_{i}"), TensorAtom.FP32, f"po{i}"), f"cb{i}"
                    ),
                    pfx=f"cb_{di}",
                )
            return m_new, l_new

        return em.emit_if_vals(is_valid, _combine, (("float", m_cur), ("float", l_cur)), pfx="sg")

    m_fin, l_fin = em.emit_for_loop(0, splits, 1, _s_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="s")
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, "inv")
    _emit_o_slots_store(em, o_slots, o_base, "%O", o_atom, inv_l, D_v, plan, "ost")
    if save_lse:
        _emit_lse_lane0_store(
            em, "%LSE", lambda: em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei"),
            m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx="stlse",
        )
    else:
        em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c1_lse_stage1_kernel(prog: TileMonoidProgram, kernel_name: str) -> tuple[AirKernelSpec, str]:
    """Lower Stage 1 of Split-Vocab Online-LSE (``C1_ONLINE_LSE``) -> ``PARTIAL_LSE[B, S, M]``."""
    contracts, maps = _find_nodes(prog.fold)
    has_contract, meta = bool(contracts), dict(prog.metadata)
    B, M, dom_n = int(prog.batch), int(prog.m), int(prog.fold.domain_extent)
    splits = max(1, int(meta.get("split_factor", prog.fold.split_factor)))
    chunk = max(1, int(meta.get("split_chunk", math.ceil(dom_n / splits))))

    if has_contract:
        cn = contracts[0]
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", _atom_llvm_ty(cn.lhs.primary_atom)[1], "H"),
            ("buf_r", _atom_llvm_ty(cn.rhs.primary_atom)[1], "W"),
            ("buf_w", "float", "PARTIAL_LSE"), ("lane", "", "lane"), ("group_u3", "", "group"),
        )
        x_atom = TensorAtom.FP32
    else:
        x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
        dyn_args = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", "float", "PARTIAL_LSE"), ("lane", "", "lane"), ("group_u3", "", "group"))

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("s_idx", splits), ("b_idx", B)), do_pfx="do_row")
    v_start = em.i32_mul("%s_idx", chunk, "vs")
    v_eraw = em.i32_add(v_start, chunk, "ve_raw")
    v_end = em.i32_sel(em.i32_cmp("ult", v_eraw, dom_n, "vlt"), v_eraw, dom_n, "ve")
    j_init = em.i32_add(v_start, "%lane", "j_init")
    pl_idx = em.linear_offset_i64([("%b_idx", splits * M), ("%s_idx", M), ("%m_idx", 1)], "pli")
    base = (
        em.linear_offset_i64([("%b_idx", M * int(contracts[0].k)), ("%m_idx", int(contracts[0].k))], "hb")
        if has_contract
        else em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")
    )
    _emit_c1_lse_fold_and_store(
        em, j_init, v_end, lambda j: _emit_lse_leaf_from_fold(em, j, contracts, maps, base, x_atom, "slse"),
        "%PARTIAL_LSE", pl_idx, ret_blk, "slse",
    )
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c1_lse_stage2_kernel(prog: TileMonoidProgram, kernel_name: str) -> tuple[AirKernelSpec, str]:
    """Lower Stage 2 of Split-Vocab Online-LSE (``C1_ONLINE_LSE``): combine ``PARTIAL_LSE[B, S, M]`` -> ``LSE[B, M]``."""
    meta = dict(prog.metadata)
    B, M = int(prog.batch), int(prog.m)
    splits = max(1, int(meta.get("split_factor", prog.fold.domain_extent)))
    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", "float", "PARTIAL_LSE"), ("buf_w", "float", "LSE"), ("lane", "", "lane"), ("group_u2", "", "group"),
    )
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
    pl_base = em.linear_offset_i64([("%b_idx", splits * M), ("%m_idx", 1)], "plb")
    row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
    _emit_c1_lse_fold_and_store(
        em, "%lane", splits,
        lambda s: (em.load_elem_f32("%PARTIAL_LSE", em.i64_offset(pl_base, s, M, "pidx"), TensorAtom.FP32, "pe"), "true"),
        "%LSE", row_flat, ret_blk, "s2lse",
    )
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
# 6. Unified Dispatcher & Public API
# ---------------------------------------------------------------------------


def _emit_block_quant_pair(
    em: _AirFuncEmitter, v0: str, v1: str, qmax: float, s_buf: str, s_idx64: str, pfx: str = "bq"
) -> tuple[str, str]:
    ml = em.air_fmax(em.air_f32("fast_fabs", v0, pfx=f"{pfx}_a0"), em.air_f32("fast_fabs", v1, pfx=f"{pfx}_a1"), f"{pfx}_ml")
    sc = em.f32_mul(em.air_fmax(em.op(f"{pfx}_mb", f"call fast float @air.simd_max.f32(float {ml}) #15"), _EPS_SAFE_F32, f"{pfx}_ms"), _f32_llvm_hex(1.0 / qmax), f"{pfx}_sc")
    inv_s = em.f32_div(_F32_ONE, sc, f"{pfx}_is")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), lambda: em.store_elem_f32(s_buf, s_idx64, sc, TensorAtom.FP32, f"{pfx}_st"), pfx=f"{pfx}_s")
    return em.f32_mul(v0, inv_s, f"{pfx}_q0"), em.f32_mul(v1, inv_s, f"{pfx}_q1")


def _lower_rms_norm_kernel(prog: TileMonoidProgram, kernel_name: str, plan: _FusedEpiloguePlan) -> tuple[AirKernelSpec, str]:
    """Lower ``rms_norm`` (row sum-of-squares + rsqrt + weight + optional gemma/fwht64/quant_i8)."""
    B, R, D = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.n))
    meta, ep_p = dict(prog.metadata), dict(prog.epilogue.params)
    eps, gemma = float(meta.get("eps", ep_p.get("eps", 1e-6))), bool(meta.get("gemma_offset", ep_p.get("gemma_offset", False)))
    ep_kinds = tuple(str(k).lower() for k in (meta.get("epilogue_op_kinds") or ep_p.get("epilogue_op_kinds") or ()))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    w_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else x_atom
    do_fwht = bool(plan.emit_fwht64 or any("fwht" in k for k in ep_kinds))
    do_qi8 = bool(_out_atom(prog, x_atom) == TensorAtom.INT8_SYM or any("i8" in k or "quant" in k for k in ep_kinds))
    o_atom = TensorAtom.INT8_SYM if do_qi8 else _out_atom(prog, x_atom)
    args = [("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", _atom_llvm_ty(w_atom)[1], "W"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y")]
    args += ([("buf_w", "float", "SX")] if do_qi8 else []) + [("lane", "", "lane"), ("group_u2", "", "group")]
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("row_idx", R), ("b_idx", B)), do_pfx="do_rms")
    rbase = em.linear_offset_i64([("%b_idx", R * D), ("%row_idx", D)], "rb")
    (sq_acc,) = em.emit_for_loop(
        "%lane", D, 32,
        lambda k, c: (em.f32_fma(c[0], (xv := em.load_elem_f32("%X", em.i64_offset(rbase, k, 1, "xi"), x_atom, "x")), xv, "sq"),),
        carried=(("sq", "float", _F32_ZERO),), pfx="ss",
    )
    tot_sq = em.op("ssq", f"call fast float @air.simd_sum.f32(float {sq_acc}) #15")
    inv_rms = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(tot_sq, _f32_llvm_hex(1.0 / float(D)), "msq"), _f32_llvm_hex(eps), "meps"), pfx="irms")

    def _norm_at(col: str, pfx: str) -> str:
        xv, wv = em.load_elem_f32("%X", em.i64_offset(rbase, col, 1, f"{pfx}_xi"), x_atom, f"{pfx}_x"), em.load_elem_f32("%W", em.zext32(col, f"{pfx}_wi"), w_atom, f"{pfx}_w")
        return em.f32_mul(em.f32_mul(xv, inv_rms, f"{pfx}_xn"), em.f32_add(wv, _F32_ONE, f"{pfx}_wg") if gemma else wv, f"{pfx}_y")

    if do_fwht or do_qi8:
        n_blks = (D + 63) // 64
        sbase = em.linear_offset_i64([("%b_idx", R * n_blks), ("%row_idx", n_blks)], "sb")
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        if do_fwht:
            em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))

        def _blk_step(blk: str, _: tuple[str, ...]) -> None:
            c0 = em.i32_add(blk, "%lane2", "c0")
            c1 = em.i32_or(c0, 1, "c1")
            ok0, ok1 = em.i32_cmp("ult", c0, D, "ok0"), em.i32_cmp("ult", c1, D, "ok1")
            z0, z1 = em.emit_if_val(ok0, lambda: _norm_at(c0, "n0"), _F32_ZERO, pfx="v0"), em.emit_if_val(ok1, lambda: _norm_at(c1, "n1"), _F32_ZERO, pfx="v1")
            if do_fwht:
                fw_ir, z0, z1 = _emit_fwht64_ssa(z0, z1, "%lane", em.ssa("rfw")[1:], apply_sign=True)
                em.emit_block(fw_ir)
            if do_qi8:
                z0, z1 = _emit_block_quant_pair(em, z0, z1, 127.0, "%SX", em.i64_offset(sbase, em.i32_lshr(blk, 6, "bi"), 1, "si"), "rq")
            em.emit_if(ok0, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c0, 1, "y0"), z0, o_atom, "s0"), pfx="sy0")
            em.emit_if(ok1, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c1, 1, "y1"), z1, o_atom, "s1"), pfx="sy1")

        em.emit_for_loop(0, D, 64, _blk_step, pfx="rf", done_lbl=ret_blk)
    else:
        em.emit_for_loop("%lane", D, 32, lambda k, _: em.store_elem_f32("%Y", em.i64_offset(rbase, k, 1, "yi"), _norm_at(k, "n"), o_atom, "sty"), pfx="rn", done_lbl=ret_blk)
    return em.finish_kernel(tuple(args), ret_blk)


def _lower_pointwise_kernel(prog: TileMonoidProgram, kernel_name: str, plan: _FusedEpiloguePlan) -> tuple[AirKernelSpec, str]:
    """Lower 0-reduction map-only pointwise ops over flat ``numel`` elements."""
    _, maps = _find_nodes(prog.fold)
    meta = dict(prog.metadata)
    op = str(meta.get("op_kind", maps[0].expr_kind if maps else "add")).strip().lower()
    numel = max(1, int(meta.get("numel", int(prog.batch) * int(prog.m) * int(prog.n))))
    alpha, beta = float(meta.get("alpha", 1.0)), float(meta.get("beta", 0.0))
    x_atom, is_bin = (prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16), len(prog.inputs) >= 2
    y_atom, o_atom = (prog.inputs[1].primary_atom if is_bin else x_atom), _out_atom(prog, x_atom)
    args = [("buf_r", _atom_llvm_ty(x_atom)[1], "X")] + ([("buf_r", _atom_llvm_ty(y_atom)[1], "Y")] if is_bin else []) + [("buf_w", _atom_llvm_ty(o_atom)[1], "Z"), ("gid_u1", "", "gid")]
    em = _AirFuncEmitter(kernel_name)
    do_lbl, ret_blk = em.lbl("do_pw"), em.lbl("ret")
    em.cbr(em.i32_cmp("ult", "%gid", numel, "ok"), do_lbl, ret_blk)
    em.label(do_lbl)
    idx = em.zext32("%gid", "idx")
    vx, vy = em.load_elem_f32("%X", idx, x_atom, "vx"), (em.load_elem_f32("%Y", idx, y_atom, "vy") if is_bin else _F32_ZERO)
    bin_ops = {"add": em.f32_add, "sub": em.f32_sub, "mul": em.f32_mul}
    if op in bin_ops and is_bin:
        res = bin_ops[op](vx, vy, "r")
    elif op in ("add_scale", "res_scale") and is_bin:
        res = em.f32_add(em.f32_mul(vx, _f32_llvm_hex(alpha), "xa"), em.f32_mul(vy, _f32_llvm_hex(beta or 1.0), "yb"), "r")
    elif op in ("swiglu", "geglu"):
        res = _emit_gated_act_f32(em, vx, vy if is_bin else vx, op, "glu")
    elif op in ("silu", "gelu", "relu", "tanh", "softcap"):
        ir_txt, res = _emit_scalar_epilogue_f32(vx, EpilogueSpec(softcap=alpha or 30.0) if op == "softcap" else EpilogueSpec(act=op), pfx=em.ssa("pw")[1:])
        em.emit_block(ir_txt)
    elif op == "sigmoid":
        res = em.f32_div(_F32_ONE, em.f32_add(em.air_f32("fast_exp", em.f32_neg(vx, "nx"), pfx="ex"), _F32_ONE, "dn"), "sig")
    else:
        res = em.f32_mul(vx, _f32_llvm_hex(alpha), "r") if op == "scale" else vx
    em.store_elem_f32("%Z", idx, _emit_fused_epilogue_f32(em, res, plan, pfx="pwep"), o_atom, "stz")
    em.br(ret_blk)
    return em.finish_kernel(tuple(args), ret_blk, max_wg=256)


def _lower_rope_kernel(prog: TileMonoidProgram, kernel_name: str, plan: _FusedEpiloguePlan) -> tuple[AirKernelSpec, str]:
    """Lower SO(2) pairwise RoPE ``(x0*c - sign*x1*s, x1*c + sign*x0*s)``."""
    meta = dict(prog.metadata)
    rows, head_dim, total_rows = max(1, int(meta.get("rows", 1))), max(2, int(meta.get("head_dim", int(prog.n)))), max(1, int(prog.m))
    num_heads, half_d = max(1, int(meta.get("num_heads", max(1, total_rows // rows)))), max(1, head_dim // 2)
    sign = float(meta.get("rope_sign", -1.0 if meta.get("inverse", False) else 1.0))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    dyn_args = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", "float", "COS"), ("buf_r", "float", "SIN"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y"), ("gid_u2", "", "group"))
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("pair_idx", half_d), ("rh_idx", total_rows)), do_pfx="do_rope")
    row_idx = "%rh_idx" if num_heads <= 1 else _emit_udiv_urem_const(em, "%rh_idx", num_heads, "rh")[0]
    cs_idx = em.linear_offset_i64([(row_idx, half_d), ("%pair_idx", 1)], "csi")
    c, s_raw = em.load_elem_f32("%COS", cs_idx, TensorAtom.FP32, "cv"), em.load_elem_f32("%SIN", cs_idx, TensorAtom.FP32, "sv")
    s = em.f32_neg(s_raw, "sn") if sign < 0.0 else s_raw
    i0 = em.linear_offset_i64([("%rh_idx", head_dim), ("%pair_idx", 1)], "i0")
    i1 = em.i64_add_const(i0, half_d, "i1")
    x0, x1 = em.load_elem_f32("%X", i0, x_atom, "x0"), em.load_elem_f32("%X", i1, x_atom, "x1")
    em.store_elem_f32("%Y", i0, em.f32_sub(em.f32_mul(x0, c, "x0c"), em.f32_mul(x1, s, "x1s"), "y0"), o_atom, "sy0")
    em.store_elem_f32("%Y", i1, em.f32_add(em.f32_mul(x1, c, "x1c"), em.f32_mul(x0, s, "x0s"), "y1"), o_atom, "sy1")
    em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk, max_wg=64)


def _lower_repr_convert_kernel(prog: TileMonoidProgram, kernel_name: str, plan: _FusedEpiloguePlan) -> tuple[AirKernelSpec, str]:
    """Lower BF16 <-> I8/FP8/F32 + optional block-64 FWHT64 / RAD_FWHT64 / diagonal gauge conversion."""
    R, C = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    n_blks, meta = (C + 63) // 64, dict(prog.metadata)
    src_a = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    dst_a = _out_atom(prog, src_a)
    needs_fwht, needs_gauge = bool(meta.get("needs_fwht", False) or plan.emit_fwht64), bool(meta.get("needs_gauge", False))
    inv_g = str(meta.get("src_gauge", "unit")).lower() != "unit" and str(meta.get("dst_gauge", "unit")).lower() == "unit"
    q_atoms = (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM, TensorAtom.FP8_E4M3)
    src_q, dst_q = src_a in q_atoms, dst_a in q_atoms
    rad_m = int(plan.rad_sign_mask) & ((1 << 64) - 1)

    # Fast 4-SG (128-thread) vectorized <2 x bfloat> path for 64-aligned BF16 <-> BF16 FWHT64/RAD_FWHT64 seams
    if src_a == TensorAtom.BF16 and dst_a == TensorAtom.BF16 and not needs_gauge and (C % 64) == 0:
        args_v = (("buf_r", "bfloat", "X"), ("buf_w", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group"))
        em = _AirFuncEmitter(kernel_name)
        n_blk_tgs = max(1, (n_blks + 3) // 4)
        ret_blk = em.extract_group_and_guard(2, (("blk_tg", n_blk_tgs), ("row_idx", R)), do_pfx="do_rcv")
        em.emit("  %sg = lshr i32 %tid, 5")
        em.emit("  %lane = and i32 %tid, 31")
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        n_blk = em.i32_add(em.i32_shl("%blk_tg", 2, "btg4"), "%sg", "nblk")
        in_b = em.i32_cmp("ult", n_blk, n_blks, "nbok")

        def _vec_body() -> None:
            rbase = em.linear_offset_i64([("%row_idx", C)], "rb")
            c0 = em.i32_add(em.i32_shl(n_blk, 6, "nb6"), "%lane2", "c0")
            idx64 = em.i64_offset(rbase, c0, 1, "x0i")
            xp = em.op("xp", f"getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 {idx64}")
            xvp = em.op("xvp", f"bitcast bfloat addrspace(1)* {xp} to <2 x bfloat> addrspace(1)*")
            xv = em.op("xv", f"load <2 x bfloat>, <2 x bfloat> addrspace(1)* {xvp}, align 4")
            b0 = em.op("b0", f"extractelement <2 x bfloat> {xv}, i64 0")
            b1 = em.op("b1", f"extractelement <2 x bfloat> {xv}, i64 1")
            v0 = em.op("v0", f"fpext bfloat {b0} to float")
            v1 = em.op("v1", f"fpext bfloat {b1} to float")
            if needs_fwht:
                if rad_m != 0:
                    em.emit_block(_emit_rad_sign_hoist((~rad_m) & ((1 << 64) - 1)))
                    fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", "rcfw", apply_sign=True)
                else:
                    fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", "rcfw", apply_sign=False)
                em.emit_block(fw_ir)
            ob0 = em.op("ob0", f"fptrunc float {v0} to bfloat")
            ob1 = em.op("ob1", f"fptrunc float {v1} to bfloat")
            ov0 = em.op("ov0", f"insertelement <2 x bfloat> undef, bfloat {ob0}, i64 0")
            ov1 = em.op("ov1", f"insertelement <2 x bfloat> {ov0}, bfloat {ob1}, i64 1")
            yp = em.op("yp", f"getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 {idx64}")
            yvp = em.op("yvp", f"bitcast bfloat addrspace(1)* {yp} to <2 x bfloat> addrspace(1)*")
            em.emit(f"  store <2 x bfloat> {ov1}, <2 x bfloat> addrspace(1)* {yvp}, align 4")

        em.emit_if(in_b, _vec_body, pfx="vrc", done_lbl=ret_blk)
        return em.finish_kernel(args_v, ret_blk, max_wg=128)

    args = [("buf_r", _atom_llvm_ty(src_a)[1], "X")] + ([("buf_r", "float", "SX_IN")] if src_q else []) + ([("buf_r", "float", "GAUGE")] if needs_gauge else [])
    args += [("buf_w", _atom_llvm_ty(dst_a)[1], "Y")] + ([("buf_w", "float", "SY_OUT")] if dst_q else []) + [("lane", "", "lane"), ("group_u2", "", "group")]
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("n_blk", n_blks), ("row_idx", R)), do_pfx="do_rc")
    rbase, bflat = em.linear_offset_i64([("%row_idx", C)], "rb"), em.linear_offset_i64([("%row_idx", n_blks), ("%n_blk", 1)], "bf")
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    c0 = em.i32_add(em.i32_shl("%n_blk", 6, "nb6"), "%lane2", "c0")
    c1 = em.i32_or(c0, 1, "c1")
    ok0, ok1 = em.i32_cmp("ult", c0, C, "ok0"), em.i32_cmp("ult", c1, C, "ok1")
    v0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%X", em.i64_offset(rbase, c0, 1, "x0i"), src_a, "x0"), _F32_ZERO, pfx="v0")
    v1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%X", em.i64_offset(rbase, c1, 1, "x1i"), src_a, "x1"), _F32_ZERO, pfx="v1")
    if src_q:
        sxi = em.load_elem_f32("%SX_IN", bflat, TensorAtom.FP32, "sxi")
        v0, v1 = em.f32_mul(v0, sxi, "d0"), em.f32_mul(v1, sxi, "d1")
    if needs_gauge:
        gfn = em.f32_div if inv_g else em.f32_mul
        v0 = gfn(v0, em.emit_if_val(ok0, lambda: em.load_elem_f32("%GAUGE", em.zext32(c0, "g0i"), TensorAtom.FP32, "g0"), _F32_ONE, pfx="gv0"), "g0r")
        v1 = gfn(v1, em.emit_if_val(ok1, lambda: em.load_elem_f32("%GAUGE", em.zext32(c1, "g1i"), TensorAtom.FP32, "g1"), _F32_ONE, pfx="gv1"), "g1r")
    if needs_fwht:
        if rad_m != 0:
            em.emit_block(_emit_rad_sign_hoist((~rad_m) & ((1 << 64) - 1)))
            fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", "rcfw", apply_sign=True)
        else:
            fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", "rcfw", apply_sign=False)
        em.emit_block(fw_ir)
    if dst_q:
        v0, v1 = _emit_block_quant_pair(em, v0, v1, 448.0 if dst_a == TensorAtom.FP8_E4M3 else 127.0, "%SY_OUT", bflat, "rcq")
    em.emit_if(ok0, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c0, 1, "y0i"), v0, dst_a, "s0"), pfx="st0")
    em.emit_if(ok1, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c1, 1, "y1i"), v1, dst_a, "s1"), pfx="st1", done_lbl=ret_blk)
    return em.finish_kernel(tuple(args), ret_blk)


def _lower_recurrent_carry(prog: TileMonoidProgram, kname: str, plan: _FusedEpiloguePlan) -> tuple[AirKernelSpec, str]:
    """Native Apple AIR64 block-64 decay-aware Sigma-Delta recurrent carry step (32 lanes x 2 elems)."""
    del plan
    meta = dict(prog.metadata)
    R, D = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    n_blks = max(1, (D + 63) // 64)
    has_decay = len(prog.inputs) >= 5
    one_minus_decay = bool(meta.get("one_minus_decay", False))
    zero_carry_in = bool(meta.get("zero_carry_in", False))
    hb_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.BF16
    u_atom = prog.inputs[3].primary_atom if len(prog.inputs) >= 4 else TensorAtom.BF16
    a_atom = prog.inputs[4].primary_atom if has_decay else TensorAtom.BF16
    sc_hint = str(meta.get("scale_dtype", "")).strip().lower()
    if sc_hint in ("f16", "fp16", "half"):
        sc_ty, sc_al = "half", 2
    elif len(prog.inputs) >= 3 and prog.inputs[2].primary_atom == TensorAtom.BF16 and sc_hint not in ("f32", "fp32", "float"):
        sc_ty, sc_al = "bfloat", 2
    else:
        sc_ty, sc_al = "float", 4

    em = _AirFuncEmitter(kname)
    args: list[tuple[str, str, str]] = [
        ("buf_r", _atom_llvm_ty(hb_atom)[1], "H_base_in"),
        ("buf_r", "i8", "H_carry_in"),
        ("buf_r", sc_ty, "H_scale_in"),
        ("buf_r", _atom_llvm_ty(u_atom)[1], "U_in"),
    ]
    if has_decay:
        args.append(("buf_r", _atom_llvm_ty(a_atom)[1], "A_in"))
    args.extend([
        ("buf_w", "bfloat", "H_base_out"),
        ("buf_w", "i8", "H_carry_out"),
        ("buf_w", sc_ty, "H_scale_out"),
        ("lane", "", "lane"),
        ("group_u2", "", "group"),
    ])

    ret = em.extract_group_and_guard(2, (("blk", n_blks), ("row_idx", R)), do_pfx="rc")
    rb = em.linear_offset_i64([("%row_idx", D)], "rb")
    bf = em.linear_offset_i64([("%row_idx", n_blks), ("%blk", 1)], "bf")
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    c0 = em.i32_add(em.i32_shl("%blk", 6, "b6"), "%lane2", "c0")
    c1 = em.i32_or(c0, 1, "c1")
    ok0, ok1 = em.i32_cmp("ult", c0, D, "ok0"), em.i32_cmp("ult", c1, D, "ok1")

    sc_gp = em.op("scp", f"getelementptr inbounds {sc_ty}, {sc_ty} addrspace(1)* %H_scale_in, i64 {bf}")
    sc_raw = em.op("scr", f"load {sc_ty}, {sc_ty} addrspace(1)* {sc_gp}, align {sc_al}")
    hs = sc_raw if sc_ty == "float" else em.op("hs", f"fpext {sc_ty} {sc_raw} to float")

    def _step_elem(col: str, ok: str, idx_tag: str) -> tuple[str, str]:
        eidx = em.i64_offset(rb, col, 1, f"ei{idx_tag}")

        def _compute() -> str:
            hb = em.load_elem_f32("%H_base_in", eidx, hb_atom, f"hb{idx_tag}")
            if zero_carry_in:
                h_full = hb
            else:
                hc = em.load_elem_f32("%H_carry_in", eidx, TensorAtom.INT8_SYM, f"hc{idx_tag}")
                h_full = em.f32_fma(hb, hc, hs, f"hf{idx_tag}")
            u = em.load_elem_f32("%U_in", eidx, u_atom, f"u{idx_tag}")
            if has_decay:
                dv = em.load_elem_f32("%A_in", eidx, a_atom, f"d{idx_tag}")
                av = em.f32_sub(_F32_ONE, dv, f"omd{idx_tag}") if one_minus_decay else dv
                s = em.f32_fma(u, av, h_full, f"s{idx_tag}")
            else:
                s = em.f32_add(h_full, u, f"s{idx_tag}")
            ob_bf = em.op(f"ob{idx_tag}", f"fptrunc float {s} to bfloat")
            ob_p = em.op(f"obp{idx_tag}", f"getelementptr inbounds bfloat, bfloat addrspace(1)* %H_base_out, i64 {eidx}")
            em.emit(f"  store bfloat {ob_bf}, bfloat addrspace(1)* {ob_p}, align 2")
            ob_f = em.op(f"obf{idx_tag}", f"fpext bfloat {ob_bf} to float")
            return em.f32_sub(s, ob_f, f"rem{idx_tag}", fast=False)

        return eidx, em.emit_if_val(ok, _compute, _F32_ZERO, pfx=f"el{idx_tag}")

    eidx0, rem0 = _step_elem(c0, ok0, "0")
    eidx1, rem1 = _step_elem(c1, ok1, "1")
    ar0 = em.op("ar0", f"call fast float @air.fast_fabs.f32(float {rem0})")
    ar1 = em.op("ar1", f"call fast float @air.fast_fabs.f32(float {rem1})")
    amax = em.op("amax", f"call fast float @air.simd_max.f32(float {em.f32_max(ar0, ar1, 'lmx')}) #15")
    new_sc = em.f32_max(em.f32_div(amax, _f32_llvm_hex(127.0), "scd"), _f32_llvm_hex(1.0e-12), "nsc")

    def _store_scale() -> None:
        os_gp = em.op("osp", f"getelementptr inbounds {sc_ty}, {sc_ty} addrspace(1)* %H_scale_out, i64 {bf}")
        os_v = new_sc if sc_ty == "float" else em.op("osc", f"fptrunc float {new_sc} to {sc_ty}")
        em.emit(f"  store {sc_ty} {os_v}, {sc_ty} addrspace(1)* {os_gp}, align {sc_al}")

    em.emit_if(em.i32_cmp("eq", "%lane", 0, "l0"), _store_scale, pfx="ws")
    inv_sc = em.f32_div(_F32_ONE, new_sc, "isc")
    lo_c, hi_c = _f32_llvm_hex(-127.0), _f32_llvm_hex(127.0)
    for ok, eidx, rem, tg in ((ok0, eidx0, rem0, "0"), (ok1, eidx1, rem1, "1")):
        def _st_q(ei: str = eidx, rv: str = rem, t: str = tg) -> None:
            qr = em.op(f"qr{t}", f"call fast float @air.fast_rint.f32(float {em.f32_mul(rv, inv_sc, f'qf{t}')})")
            qc = em.op(f"qc{t}", f"call fast float @air.fast_clamp.f32(float {qr}, float {lo_c}, float {hi_c})")
            qi = em.op(f"qi{t}", f"call i8 @air.convert.s.i8.f.f32(float {qc})")
            cp = em.op(f"cp{t}", f"getelementptr inbounds i8, i8 addrspace(1)* %H_carry_out, i64 {ei}")
            em.emit(f"  store i8 {qi}, i8 addrspace(1)* {cp}, align 1")

        em.emit_if(ok, _st_q, pfx=f"wq{tg}")
    em.br(ret)
    return em.finish_kernel(tuple(args), ret)


_SIMT_LOWERERS = {"rms_norm": _lower_rms_norm_kernel, "pointwise": _lower_pointwise_kernel, "rope": _lower_rope_kernel, "repr_convert": _lower_repr_convert_kernel}


def _resolve_matrix_unit_choice(
    use_simdgroup_matrix: bool,
    use_matrix_units: bool | str | None,
    *,
    m: int,
    n: int,
    k: int,
    eligible: bool,
    node: NodeArch | None = None,
) -> bool:
    if not eligible or use_matrix_units is False:
        return False
    if use_matrix_units is True or use_simdgroup_matrix:
        return True
    if isinstance(use_matrix_units, str) and use_matrix_units.strip().lower() == "auto":
        arch = node if node is not None else AppleAirTileBackend().node
        cu = arch.primary_cu
        mma = cu.mma_for(HwOperand.BF16) or cu.mma_for(HwOperand.F16) or cu.mma_units[0]
        return (m >= mma.tile_m) and (n >= mma.tile_n) and (k >= mma.tile_k)
    return False


def _lower_program_into_builder(
    mb: AirModuleBuilder,
    prog: TileMonoidProgram,
    *,
    kernel_name: str | None = None,
    epilogue_expr: TileOpExpr | None = None,
    weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None,
    skip_fwht: bool = False,
    use_simdgroup_matrix: bool = False,
    use_matrix_units: bool | str | None = None,
) -> TileAirLoweringReport:
    """Recursively lower one ``TileMonoidProgram`` into ``mb`` and return its report."""
    node = _resolve_node_arch_from_cap(mb.cap)
    kname = _sanitize_ident(kernel_name or f"air_tm_{prog.name}")
    plan = _extract_epilogue_plan(prog, epilogue_expr)
    contracts, maps = _find_nodes(prog.fold)
    mon = prog.monoid
    alg_cls, mk = int(mon.alg_class), mon.combine_kind
    split_stage = int(dict(prog.metadata).get("split_stage", 0))
    map_ek = maps[0].expr_kind if maps else ""
    simt_kind = prog.kind if prog.kind in ("rms_norm", "pointwise", "rope", "repr_convert") else (map_ek if map_ek in ("rms_norm", "pointwise", "rope", "repr_convert") else ("pointwise" if prog.kind == "vector" else ""))

    eff_skip_fwht = bool(skip_fwht or plan.skip_fwht or dict(prog.metadata).get("skip_fwht", False))
    eff_wc = weight_codec if weight_codec is not None else prog.weight_codec
    eff_kc = kv_codec if kv_codec is not None else prog.kv_codec
    weight_micro = lower_codec_expr(eff_wc, direction="decode", skip_fwht=eff_skip_fwht) if eff_wc is not None else None
    kv_micro = lower_codec_expr(eff_kc, direction="decode", skip_fwht=eff_skip_fwht) if eff_kc is not None else None

    uses_sg8x8, tile_m, tile_n = False, 0, 0
    ind = prog.indirect_domain
    indirect_mode = ind.mode if ind is not None else ""
    num_strata = max((len(c.rhs.domain.strata) for c in contracts if c.rhs.domain.strata), default=1)
    sram_swizzle_bits = max((lm.swizzle_bits for _, lm in prog.sram_layouts), default=0)

    if split_stage == 1:
        if alg_cls == ALG_C0_COMM and mk == "sum":
            spec, fn_ir = _lower_split_c0_stage1_kernel(prog, kname, weight_micro=weight_micro)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
            spec, fn_ir = _lower_split_c1_softmax_stage1_kernel(prog, kname, kv_micro=kv_micro)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_lse":
            spec, fn_ir = _lower_split_c1_lse_stage1_kernel(prog, kname)
        else:
            raise ValueError(f"Unsupported SplitReduction Stage 1 monoid: alg_class={alg_cls}, combine_kind={mk!r}")
    elif split_stage == 2:
        if alg_cls == ALG_C0_COMM and mk == "sum":
            spec, fn_ir = _lower_split_c0_stage2_kernel(prog, kname, plan)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
            spec, fn_ir = _lower_split_c1_softmax_stage2_kernel(prog, kname, plan)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_lse":
            spec, fn_ir = _lower_split_c1_lse_stage2_kernel(prog, kname)
        else:
            raise ValueError(f"Unsupported SplitReduction Stage 2 monoid: alg_class={alg_cls}, combine_kind={mk!r}")
    elif ind is not None:
        if ind.mode == "grouped_moe":
            spec, fn_ir = _lower_indirect_grouped_moe_kernel(prog, kname, plan, weight_micro=weight_micro)
        elif ind.mode == "paged_kv":
            spec, fn_ir = _lower_indirect_paged_kv_kernel(prog, kname, plan, kv_micro=kv_micro)
        elif ind.mode == "ragged_ep":
            spec, fn_ir = _lower_indirect_ragged_ep_kernel(prog, kname, plan)
        else:
            raise ValueError(f"Unsupported IndirectTileDomain mode: {ind.mode!r}")
    elif prog.kind == "recurrent_carry" or mk == "recurrent_carry":
        spec, fn_ir = _lower_recurrent_carry(prog, kname, plan)
    elif not contracts and simt_kind in _SIMT_LOWERERS:
        spec, fn_ir = _SIMT_LOWERERS[simt_kind](prog, kname, plan)
    elif alg_cls == ALG_C0_COMM and mk == "sum":
        cn0 = contracts[0] if contracts else None
        eligible = (
            cn0 is not None
            and weight_micro is None
            and not cn0.rhs.is_multi_stratum
            and cn0.rhs.primary_atom in (TensorAtom.BF16, TensorAtom.FP32)
            and not plan.emit_fwht64
            and int(cn0.k) >= 8
        )
        if _resolve_matrix_unit_choice(
            use_simdgroup_matrix, use_matrix_units,
            m=int(cn0.m) if cn0 is not None else 0,
            n=int(cn0.n) if cn0 is not None else 0,
            k=int(cn0.k) if cn0 is not None else 0,
            eligible=eligible,
            node=node,
        ):
            spec, fn_ir, tile_m, tile_n = _lower_c0_contract_sg8x8_kernel(prog, kname, plan, node=node)
            uses_sg8x8 = True
        else:
            spec, fn_ir = _lower_c0_contract_kernel(prog, kname, plan, weight_micro=weight_micro)
    elif alg_cls == ALG_C1_LIFTED and mk in ("online_lse", "welford"):
        spec, fn_ir = _lower_c1_row_reduce_kernel(prog, kname, plan)
    elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
        qk0 = contracts[0] if len(contracts) >= 2 else None
        pv0 = contracts[1] if len(contracts) >= 2 else None
        eligible = qk0 is not None and pv0 is not None and kv_micro is None and prog.dual_view_kv is None and int(qk0.k) >= 8 and int(pv0.n) >= 8
        if _resolve_matrix_unit_choice(
            use_simdgroup_matrix, use_matrix_units,
            m=int(qk0.m) if qk0 is not None else 0,
            n=int(qk0.n) if qk0 is not None else 0,
            k=int(qk0.k) if qk0 is not None else 0,
            eligible=eligible,
            node=node,
        ):
            spec, fn_ir, tile_m, tile_n = _lower_c1_online_softmax_sg8x8_kernel(prog, kname, plan, node=node)
            uses_sg8x8 = True
        else:
            spec, fn_ir = _lower_c1_online_softmax_kernel(prog, kname, plan, kv_micro=kv_micro)
    elif alg_cls == ALG_C2_INTERVAL and mk == "affine_scan":
        spec, fn_ir = _lower_c2_affine_scan_kernel(prog, kname, plan)
    elif alg_cls == ALG_C2_INTERVAL and mk == "matrix_scan":
        spec, fn_ir = _lower_c2_matrix_scan_kernel(prog, kname, plan)
    else:
        raise ValueError(f"Unsupported TileMonoidProgram monoid: alg_class={alg_cls}, combine_kind={mk!r}")

    if uses_sg8x8:
        air_backend = AppleAirTileBackend(node=node)
        xor_masks = air_backend.derive_row_reduce_xor_masks(air_backend.node.primary_cu.mma_units[0])
    else:
        xor_masks = _resolve_row_reduce_xor_masks(32)

    mb._register(spec, fn_ir)
    return TileAirLoweringReport(
        kernel_name=spec.name,
        monoid_kind=mk,
        alg_class=alg_cls,
        has_contract=bool(contracts),
        has_fwht64=plan.has_fwht64,
        skip_fwht=eff_skip_fwht,
        ir_lines=len(fn_ir.splitlines()),
        metallib_bytes=0,
        max_wg_size=spec.max_wg_size,
        arg_schema=spec.dyn_args,
        weight_codec_bpe=weight_micro.effective_bpe if weight_micro is not None else None,
        kv_codec_bpe=kv_micro.effective_bpe if kv_micro is not None else None,
        uses_simdgroup_matrix=uses_sg8x8,
        tile_m=tile_m,
        tile_n=tile_n,
        indirect_mode=indirect_mode,
        is_dual_view_kv=(prog.dual_view_kv is not None),
        num_strata=num_strata,
        split_stage=split_stage,
        row_reduce_xor_masks=xor_masks,
        sram_swizzle_bits=sram_swizzle_bits,
    )


def lower_tile_monoid_to_air(
    prog: TileMonoidProgram,
    *,
    kernel_name: str | None = None,
    epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None,
    weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None,
    skip_fwht: bool = False,
    use_simdgroup_matrix: bool = False,
    use_matrix_units: bool | str | None = None,
) -> tuple[str, TileAirLoweringReport]:
    """Lower a single ``TileMonoidProgram`` + optional ``TileOpExpr`` & ``CodecExpr`` into AIR LLVM IR."""
    type_check_program(prog, skip_fwht=skip_fwht, weight_codec=weight_codec, kv_codec=kv_codec)
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    mb = AirModuleBuilder(resolved, module_name=f"tile_monoid_{_sanitize_ident(prog.name)}")
    report = _lower_program_into_builder(
        mb, prog, kernel_name=kernel_name, epilogue_expr=epilogue_expr,
        weight_codec=weight_codec, kv_codec=kv_codec, skip_fwht=skip_fwht,
        use_simdgroup_matrix=use_simdgroup_matrix, use_matrix_units=use_matrix_units,
    )
    ir_text = mb.build_ir()
    return ir_text, replace(report, ir_lines=len(ir_text.splitlines()))


def _resolve_per_program_codec(
    codec_arg: CodecExpr | Sequence[CodecExpr | None] | None,
    n_progs: int,
    arg_name: str,
) -> list[CodecExpr | None]:
    if codec_arg is None:
        return [None] * n_progs
    if isinstance(codec_arg, Sequence) and not isinstance(codec_arg, (str, bytes)):
        if len(codec_arg) != n_progs:
            raise ValueError(f"{arg_name} length ({len(codec_arg)}) != programs length ({n_progs})")
        return list(codec_arg)
    return [codec_arg] * n_progs


def _resolve_per_program_flag(flag_arg: Any, n_progs: int, arg_name: str) -> list[Any]:
    if isinstance(flag_arg, Sequence) and not isinstance(flag_arg, (str, bytes)):
        if len(flag_arg) != n_progs:
            raise ValueError(f"{arg_name} length ({len(flag_arg)}) != programs length ({n_progs})")
        return list(flag_arg)
    return [flag_arg] * n_progs


def compile_tile_monoid_air_metallib(
    programs: Sequence[TileMonoidProgram],
    *,
    kernel_names: Sequence[str | None] | None = None,
    epilogues: Sequence[TileOpExpr | None] | None = None,
    cap: AirCapability | None = None,
    validate: bool = True,
    weight_codec: CodecExpr | Sequence[CodecExpr | None] | None = None,
    kv_codec: CodecExpr | Sequence[CodecExpr | None] | None = None,
    skip_fwht: bool = False,
    use_simdgroup_matrix: bool | Sequence[bool] = False,
    use_matrix_units: bool | str | Sequence[bool | str | None] | None = None,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Lower and compile ALL ``programs`` into ONE validated Apple Metal 4 ``.metallib``."""
    if not programs:
        raise ValueError("compile_tile_monoid_air_metallib requires at least one program")
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    if kernel_names is not None and len(kernel_names) != len(programs):
        raise ValueError(f"kernel_names length ({len(kernel_names)}) != programs length ({len(programs)})")
    if epilogues is not None and len(epilogues) != len(programs):
        raise ValueError(f"epilogues length ({len(epilogues)}) != programs length ({len(programs)})")

    w_codecs = _resolve_per_program_codec(weight_codec, len(programs), "weight_codec")
    k_codecs = _resolve_per_program_codec(kv_codec, len(programs), "kv_codec")
    sg_flags = _resolve_per_program_flag(use_simdgroup_matrix, len(programs), "use_simdgroup_matrix")
    mu_flags = _resolve_per_program_flag(use_matrix_units, len(programs), "use_matrix_units")

    mb = AirModuleBuilder(resolved, module_name="mesh_tile_monoid_unified_air")
    used_names: set[str] = set()
    raw_reports: list[TileAirLoweringReport] = []

    for idx, prog in enumerate(programs):
        type_check_program(prog, skip_fwht=skip_fwht, weight_codec=w_codecs[idx], kv_codec=k_codecs[idx])
        req_name = kernel_names[idx] if kernel_names is not None else None
        ep_expr = epilogues[idx] if epilogues is not None else None
        base_name = _sanitize_ident(req_name or f"air_tm_{prog.name}")
        kname, suffix = base_name, 1
        while kname in used_names:
            kname = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(kname)
        raw_reports.append(
            _lower_program_into_builder(
                mb, prog, kernel_name=kname, epilogue_expr=ep_expr,
                weight_codec=w_codecs[idx], kv_codec=k_codecs[idx],
                skip_fwht=skip_fwht, use_simdgroup_matrix=bool(sg_flags[idx]), use_matrix_units=mu_flags[idx],
            )
        )

    blob = compile_air_metallib(mb.build_ir(), resolved, validate=validate)
    nbytes = len(blob)
    return blob, [replace(r, metallib_bytes=nbytes) for r in raw_reports]


def _lower_chunked_c2_affine_scan_air_pair(
    prog: TileMonoidProgram,
    splits: int,
    base_kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[tuple[AirKernelSpec, str], tuple[AirKernelSpec, str]]:
    """Zero-scratch 2-stage chunked associative C2 affine scan in Metal 4 AIR.

    Grid: ``(ceil(D / 32), splits, B)``, threadgroup ``(32, 1, 1)``, zero TGEMM SRAM.
    Stage 1 scans each chunk in registers, writes ``[B, splits, D]`` ``(chunk_a, chunk_b)``,
    and writes ``Y`` directly for the boundary chunk (``sp == 0`` fwd / ``splits-1`` rev).
    Stage 2 skips the boundary chunk, computes exact ``carry`` from ``(chunk_a, chunk_b)``,
    and streams ``Y`` directly.
    """
    meta, ep_params = dict(prog.metadata), dict(prog.epilogue.params)
    _, maps = _find_nodes(prog.fold)
    map_params = dict(maps[0].params) if maps else {}

    B, L, D = int(prog.batch), int(prog.fold.domain_extent), int(prog.n)
    S = int(splits)
    chunk = (L + S - 1) // S
    is_scalar = bool(prog.monoid.is_block_scalar_gain)
    is_rev = str(meta.get("scan_direction", ep_params.get("direction", map_params.get("direction", "forward")))) != "forward"
    first_sp = (S - 1) if is_rev else 0

    a_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.FP32
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else TensorAtom.BF16
    y_atom = _out_atom(prog, b_atom)

    common_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", _atom_llvm_ty(a_atom)[1], "A"),
        ("buf_r", _atom_llvm_ty(b_atom)[1], "B"),
        ("buf_w", "float", "CA"),
        ("buf_w", "float", "CB"),
        ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"),
        ("lane", "", "lane"),
        ("group_u3", "", "group"),
    )
    s2_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", _atom_llvm_ty(a_atom)[1], "A"),
        ("buf_r", _atom_llvm_ty(b_atom)[1], "B"),
        ("buf_r", "float", "CA"),
        ("buf_r", "float", "CB"),
        ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"),
        ("lane", "", "lane"),
        ("group_u3", "", "group"),
    )

    def _emit_step_a_and_b(
        em: _AirFuncEmitter,
        a_b_base: str,
        b_b_base: str,
        d64: str,
        t_v: str,
        pfx: str,
    ) -> tuple[str, str, str]:
        t64 = em.zext32(t_v, f"{pfx}_t64")
        if is_rev:
            is_first = em.i32_cmp("eq", t_v, L - 1, f"{pfx}_isf")
            a_t64 = em.zext32(em.i32_sel(is_first, L - 1, em.i32_add(t_v, 1, f"{pfx}_tp1"), f"{pfx}_at"), f"{pfx}_at64")
        else:
            is_first = em.i32_cmp("eq", t_v, 0, f"{pfx}_isf")
            a_t64 = t64
        if is_scalar:
            av_raw = em.load_elem_f32("%A", em.i64_add(a_b_base, a_t64, f"{pfx}_ai"), a_atom, f"{pfx}_ar")
        else:
            a_row = em.i64_add(a_b_base, em.i64_mul(a_t64, D, f"{pfx}_ao"), f"{pfx}_arb")
            av_raw = em.load_elem_f32("%A", em.i64_add(a_row, d64, f"{pfx}_ai"), a_atom, f"{pfx}_ar")
        av = em.f32_sel(is_first, _F32_ZERO, av_raw, f"{pfx}_av")
        bd_idx = em.i64_add(em.i64_add(b_b_base, em.i64_mul(t64, D, f"{pfx}_bo"), f"{pfx}_brb"), d64, f"{pfx}_bi")
        bv = em.load_elem_f32("%B", bd_idx, b_atom, f"{pfx}_bv")
        return av, bv, bd_idx

    # ---- Stage 1: zero-scratch register summary + direct write for boundary chunk ----
    s1_name = _sanitize_ident(f"{base_kernel_name}_z1_summary")
    em1 = _AirFuncEmitter(s1_name)
    ret1 = em1.extract_group_and_guard(3, (("d_blk", None), ("sp_idx", S), ("b_idx", B)), do_pfx="s1")
    em1.emit("  %d_base = shl nuw i32 %d_blk, 5")
    em1.emit("  %d_idx = add nuw i32 %d_base, %lane")
    d_ok1 = em1.i32_cmp("ult", "%d_idx", D, "s1_dok")

    def _s1_body() -> None:
        d64 = em1.zext32("%d_idx", "s1_d64")
        t_start = em1.i32_mul("%sp_idx", chunk, "s1_ts")
        ts_ok = em1.i32_cmp("ult", t_start, L, "s1_tsok")

        def _s1_run() -> None:
            t_end_raw = em1.i32_add(t_start, chunk, "s1_ter")
            te_lt = em1.i32_cmp("ult", t_end_raw, L, "s1_telt")
            t_end = em1.i32_sel(te_lt, t_end_raw, L, "s1_te")
            n_steps = em1.i32_sub(t_end, t_start, "s1_ns")
            a_b_base = em1.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], "s1_ab")
            b_b_base = em1.linear_offset_i64([("%b_idx", L * D)], "s1_bb")
            is_first_chk = em1.i32_cmp("eq", "%sp_idx", first_sp, "s1_ifc")

            def _s1_step(step_phi: str, c: tuple[str, ...]) -> tuple[str, str]:
                t_v = em1.i32_sub(em1.i32_sub(t_end, 1, "s1_tm1"), step_phi, "s1_tv") if is_rev else em1.i32_add(t_start, step_phi, "s1_tv")
                av, bv, bd_idx = _emit_step_a_and_b(em1, a_b_base, b_b_base, d64, t_v, "s1")
                pa_n = em1.f32_mul(c[0], av, "s1_pan")
                ls_n = em1.f32_add(em1.f32_mul(av, c[1], "s1_ah"), bv, "s1_lsn")
                em1.emit_if(
                    is_first_chk,
                    lambda: em1.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em1, ls_n, plan, pfx="s1_ep"), y_atom, "s1_st"),
                    pfx="s1_wy",
                )
                return pa_n, ls_n

            pa_fin, ls_fin = em1.emit_for_loop(
                0, n_steps, 1, _s1_step,
                carried=(("pa", "float", _F32_ONE), ("ls", "float", _F32_ZERO)),
                pfx="s1_lp",
            )
            c_base = em1.linear_offset_i64([("%b_idx", S * D), ("%sp_idx", D)], "s1_cb")
            c_idx = em1.i64_add(c_base, d64, "s1_ci")
            em1.store_elem_f32("%CA", c_idx, pa_fin, TensorAtom.FP32, "s1_sca")
            em1.store_elem_f32("%CB", c_idx, ls_fin, TensorAtom.FP32, "s1_scb")

        em1.emit_if(ts_ok, _s1_run, pfx="s1_tsg")

    em1.emit_if(d_ok1, _s1_body, pfx="s1_dg", done_lbl=ret1)
    k1 = em1.finish_kernel(common_args, ret1)

    # ---- Stage 2: carry combine in registers + stream final Y ----
    s2_name = _sanitize_ident(f"{base_kernel_name}_z2_apply")
    em2 = _AirFuncEmitter(s2_name)
    ret2 = em2.extract_group_and_guard(3, (("d_blk", None), ("sp_idx", S), ("b_idx", B)), do_pfx="s2")
    em2.emit("  %d_base = shl nuw i32 %d_blk, 5")
    em2.emit("  %d_idx = add nuw i32 %d_base, %lane")
    d_ok2 = em2.i32_cmp("ult", "%d_idx", D, "s2_dok")
    not_first = em2.i32_cmp("ne", "%sp_idx", first_sp, "s2_nf")
    run_ok2 = em2.op("s2_ok", f"and i1 {d_ok2}, {not_first}")

    def _s2_body() -> None:
        d64 = em2.zext32("%d_idx", "s2_d64")
        t_start = em2.i32_mul("%sp_idx", chunk, "s2_ts")
        ts_ok = em2.i32_cmp("ult", t_start, L, "s2_tsok")

        def _s2_run() -> None:
            t_end_raw = em2.i32_add(t_start, chunk, "s2_ter")
            te_lt = em2.i32_cmp("ult", t_end_raw, L, "s2_telt")
            t_end = em2.i32_sel(te_lt, t_end_raw, L, "s2_te")
            n_steps = em2.i32_sub(t_end, t_start, "s2_ns")
            c_b_base = em2.linear_offset_i64([("%b_idx", S * D)], "s2_cb")
            n_carry = em2.i32_sub(S - 1, "%sp_idx", "s2_nc") if is_rev else "%sp_idx"

            def _carry_step(k_phi: str, c: tuple[str, ...]) -> tuple[str]:
                k_sp = em2.i32_sub(S - 1, k_phi, "s2_ksp") if is_rev else k_phi
                ck = em2.i64_add(em2.i64_add(c_b_base, em2.i64_mul(em2.zext32(k_sp, "s2_k64"), D, "s2_ko"), "s2_kr"), d64, "s2_ci")
                ca_v = em2.load_elem_f32("%CA", ck, TensorAtom.FP32, "s2_ca")
                cb_v = em2.load_elem_f32("%CB", ck, TensorAtom.FP32, "s2_cbv")
                return (em2.f32_add(em2.f32_mul(ca_v, c[0], "s2_cam"), cb_v, "s2_cn"),)

            (carry_val,) = em2.emit_for_loop(0, n_carry, 1, _carry_step, carried=(("cy", "float", _F32_ZERO),), pfx="s2_cy")
            a_b_base = em2.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], "s2_ab")
            b_b_base = em2.linear_offset_i64([("%b_idx", L * D)], "s2_bb")

            def _s2_step(step_phi: str, c: tuple[str, ...]) -> tuple[str]:
                t_v = em2.i32_sub(em2.i32_sub(t_end, 1, "s2_tm1"), step_phi, "s2_tv") if is_rev else em2.i32_add(t_start, step_phi, "s2_tv")
                av, bv, bd_idx = _emit_step_a_and_b(em2, a_b_base, b_b_base, d64, t_v, "s2")
                st_n = em2.f32_add(em2.f32_mul(av, c[0], "s2_ah"), bv, "s2_stn")
                em2.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em2, st_n, plan, pfx="s2_ep"), y_atom, "s2_st")
                return (st_n,)

            em2.emit_for_loop(0, n_steps, 1, _s2_step, carried=(("st", "float", carry_val),), pfx="s2_lp")

        em2.emit_if(ts_ok, _s2_run, pfx="s2_tsg")

    em2.emit_if(run_ok2, _s2_body, pfx="s2_dg", done_lbl=ret2)
    k2 = em2.finish_kernel(s2_args, ret2)
    return k1, k2


def compile_chunked_c2_affine_scan_air_metallib(
    prog: TileMonoidProgram,
    *,
    splits: int = 16,
    kernel_prefix: str | None = None,
    epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None,
    validate: bool = True,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Compile a zero-scratch 2-stage chunked associative C2 affine scan into ONE validated ``.metallib``."""
    type_check_program(prog)
    eff_splits = int(splits)
    if eff_splits < 2:
        raise ValueError(f"splits must be >= 2 for chunked C2 AIR scan, got {eff_splits}")
    if prog.monoid.combine_kind != "affine_scan":
        raise ValueError(f"Expected affine_scan monoid, got {prog.monoid.combine_kind!r}")
    c = cap if cap is not None else resolve_air_capability()
    pfx = _sanitize_ident(kernel_prefix or f"air_tm_c2_chunked_{prog.name}_sp{eff_splits}")
    plan = _extract_epilogue_plan(prog, epilogue_expr)
    (sp1, ir1), (sp2, ir2) = _lower_chunked_c2_affine_scan_air_pair(prog, eff_splits, pfx, plan)
    mb = AirModuleBuilder(c, module_name="mesh_tile_monoid_c2_chunked_air")
    mb._register(sp1, ir1)
    mb._register(sp2, ir2)
    mlib = compile_air_metallib(mb.build_ir(), c, validate=validate)
    nbytes = len(mlib)
    reps: list[TileAirLoweringReport] = []
    for stage_idx, (sp, ir_txt) in enumerate(((sp1, ir1), (sp2, ir2)), start=1):
        reps.append(
            TileAirLoweringReport(
                kernel_name=sp.name,
                monoid_kind="affine_scan",
                alg_class=prog.monoid.alg_class,
                has_contract=False,
                has_fwht64=plan.has_fwht64,
                skip_fwht=False,
                ir_lines=len(ir_txt.splitlines()),
                metallib_bytes=nbytes,
                max_wg_size=sp.max_wg_size,
                arg_schema=sp.dyn_args,
                split_stage=stage_idx,
            )
        )
    return mlib, reps


def compile_split_reduction_air_metallib(
    split_plan: SplitReductionPlan,
    *,
    kernel_prefix: str | None = None,
    epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None,
    validate: bool = True,
    weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None,
    skip_fwht: bool = False,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Lower and compile BOTH stages of a ``SplitReductionPlan`` into ONE validated ``.metallib``."""
    if not isinstance(split_plan, SplitReductionPlan):
        raise TypeError(f"Expected SplitReductionPlan, got {type(split_plan)}")
    pfx = _sanitize_ident(kernel_prefix or f"air_tm_{split_plan.original_prog.name}_split{split_plan.splits}")
    return compile_tile_monoid_air_metallib(
        (split_plan.stage1_partial_prog, split_plan.stage2_combine_prog),
        kernel_names=(f"{pfx}_stage1", f"{pfx}_stage2"),
        epilogues=(None, epilogue_expr),
        cap=cap,
        validate=validate,
        weight_codec=(weight_codec, None),
        kv_codec=(kv_codec, None),
        skip_fwht=skip_fwht,
    )


def lower_coded_ir_to_air(
    coded_ir: Any,
    *,
    prefix: str = "coded",
) -> dict[str, Any]:
    """Sealed lowering entry point: accepts ONLY a solver-minted ``CodedIR``."""
    from .algebra import resolve_wire_op
    from .codec_algebra import ATOM_ZERO
    from .codec_micro_ir import emit_codec_air_ssa, emit_codec_air_ssa_i8, lower_codec_expr
    from .codec_registry import ExecCodomain
    from .magnitude_ir import AlgContractNode, AlgCrossingNode, AlgOnlineMonoidNode, require_coded_ir

    cir = require_coded_ir(coded_ir)
    kernels: list[dict[str, Any]] = []
    for nd in cir.alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            rw, rx = cir.representation_for(nd.rhs), cir.representation_for(nd.lhs)
            if rw.is_measure_zero or rx.is_measure_zero or rw.codec == ATOM_ZERO or rx.codec == ATOM_ZERO:
                kernels.append({
                    "node_id": nd.node_id,
                    "kind": "zero_elided_contract",
                    "weight_codec": rw.codec.label(),
                    "act_codec": rx.codec.label(),
                    "mma_intrinsic": "none_zero_elided",
                    "air_ssa": f"  ; {nd.node_id}: ATOM_ZERO measure-zero elided (0 payload bytes)\n  %{prefix}_{nd.node_id}_z = add i8 0, 0\n",
                    "payload_bytes": 0,
                })
                continue
            w_prog = lower_codec_expr(rw.codec, direction="decode", skip_fwht=True)
            x_prog = lower_codec_expr(rx.codec, direction="decode", skip_fwht=True)
            use_i8 = rw.exec_codomain == ExecCodomain.MPP_I8
            emit_fn = emit_codec_air_ssa_i8 if use_i8 else emit_codec_air_ssa
            kernels.append({
                "node_id": nd.node_id,
                "kind": "coded_contract",
                "weight_codec": rw.codec.label(),
                "act_codec": rx.codec.label(),
                "exec_codomain": rw.exec_codomain.name,
                "used_honest_default": bool(rw.used_honest_default or rx.used_honest_default),
                "mma_intrinsic": (
                    "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2"
                    if use_i8
                    else "@__tensorops_impl_matmul2d_op_run_cooperative_dv_bf16_dv_bf16_f32_v2"
                ),
                "weight_air_ssa": emit_fn(w_prog, f"{prefix}_{nd.node_id}_w"),
                "act_air_ssa": emit_fn(x_prog, f"{prefix}_{nd.node_id}_x"),
            })
        elif isinstance(nd, AlgCrossingNode):
            rc = cir.representation_for(nd.node_id)
            if rc.is_measure_zero or rc.codec == ATOM_ZERO:
                kernels.append({"node_id": nd.node_id, "kind": "zero_elided_crossing", "wire_op": 0, "wire_bytes": 0})
                continue
            kernels.append({
                "node_id": nd.node_id,
                "kind": "coded_crossing",
                "monoid": nd.monoid.kind.value,
                "wire_codec": rc.codec.label(),
                "wire_op": resolve_wire_op(nd.monoid, rc.codec),
                "effective_bpe": rc.effective_bpe,
                "slack_us": rc.slack_us,
                "shadow_price_us_per_byte": rc.shadow_price_us_per_byte,
            })
        elif isinstance(nd, AlgOnlineMonoidNode):
            kernels.append({
                "node_id": nd.node_id,
                "kind": "coded_online_monoid",
                "monoid": nd.monoid.kind.value,
                "reduce_extent": nd.reduce_extent,
            })
    return {
        "target": cir.target_name,
        "alg_hash": cir.alg_ir.structural_hash(),
        "total_payload_bytes": cir.total_payload_bytes(),
        "total_kl": cir.total_kl,
        "predicted_makespan_us": cir.predicted_makespan_us,
        "fixed_point_iters": cir.fixed_point_iters,
        "kernels": kernels,
    }


__all__ = [
    "TileAirLoweringReport",
    "compile_chunked_c2_affine_scan_air_metallib",
    "compile_split_reduction_air_metallib",
    "compile_tile_monoid_air_metallib",
    "lower_coded_ir_to_air",
    "lower_tile_monoid_to_air",
]
