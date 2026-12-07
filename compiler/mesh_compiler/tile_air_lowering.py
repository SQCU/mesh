# SPDX-License-Identifier: Apache-2.0
"""Unified IR-driven ``TileMonoidProgram x TileOpExpr -> Apple M5 Max AIR -> .metallib`` compiler.

Recursively lowers the 4 orthogonal TileMonoidIR primitives:
  1. ``ContractNode``: polymorphic BF16/FP32 bilinear contraction with FP32 accumulation
  2. ``MapCoordNode``: symbolic ``AffineGuard`` (causal/window/bounds) & coordinate maps
  3. ``MonoidFoldNode``: parameterized associative folds across ``ALG_C0_COMM``,
     ``ALG_C1_LIFTED``, and ``ALG_C2_INTERVAL``
  4. Transfer / Epilogue: composable fused epilogues, FWHT64, ``SKIP_FWHT``, and ``rms_norm_bwd``.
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
from .hardware_model import AirCapability, air_capability_for_node
from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL
from .basis_gauge_types import type_check_program
from .codec_algebra import CodecExpr
from .codec_micro_ir import BufferSpec, CodecMicroProgram, emit_codec_air_ssa, lower_codec_expr
from .contract_ir import EpilogueSpec, TensorAtom
from .hardware_model import NodeArch
from .tile_monoid_ir import (
    AffineGuard,
    AppleAirTileBackend,
    CanonicalEpiloguePlan,
    ContractNode,
    LayoutMorphism,
    MapCoordNode,
    MonoidFoldNode,
    MonoidSpec,
    ParetoTilePlan,
    SplitReductionPlan,
    TileMonoidProgram,
    TileOpExpr,
    derive_row_reduce_xor_masks_from_morphism,
    resolve_canonical_epilogue,
)
from .vreg_verifier import KernelLaunchContract

_NEG_SENTINEL_F32 = _f32_llvm_hex(-1.0e30)
_NEG_EMPTY_THRESH_F32 = _f32_llvm_hex(-1.0e29)
_EPS_SAFE_F32 = _f32_llvm_hex(1.0e-30)
_NEG_INF_I32_BITS = -8388608
_E2M1_TABLE_U32 = 0xC8643210
_F32_ZERO = "0.000000e+00"
_F32_ONE = "1.000000e+00"

_AIR_TG_LUT_BUDGET_BYTES = 1024
_AIR_CODEC_UNOFFSET_ROLES = frozenset({"global_scale", "lut", "codebook", "rans_lut"})
_AIR_CODEC_LUT_PRELOAD_ROLES = frozenset({"lut", "codebook"})
_AIR_CLAMP_S_I32_RE = re.compile(
    r"^(\s*)(%[A-Za-z0-9_]+)\s*=\s*call\s+i32\s+@air\.clamp\.s\.i32\(\s*i32\s+([^,]+),\s*i32\s+([^,]+),\s*i32\s+([^)]+)\s*\)\s*$"
)
_RMS_NORM_ALLOWED_OP_KINDS = frozenset({"fwht64", "ifwht64", "quant_i8"})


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
    split_stage: int = 0
    row_reduce_xor_masks: tuple[int, ...] = ()
    sram_swizzle_bits: int = 0

    def __post_init__(self) -> None:
        if self.launch_contract is None:
            wg = max(1, int(self.max_wg_size))
            object.__setattr__(
                self, "launch_contract",
                KernelLaunchContract(kernel_name=self.kernel_name, required_block_dim=(wg, 1, 1), min_smem_bytes=0, min_ptr_align_bytes=16),
            )


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip()) or "tile_kernel"
    return ("k_" + cleaned) if cleaned[0].isdigit() else cleaned


def _atom_llvm_ty(atom: TensorAtom) -> tuple[str, str, int]:
    """Return ``(llvm_ty, air_dyn_ty, align_bytes)`` for a ``TensorAtom``."""
    if atom == TensorAtom.FP32:
        return "float", "float", 4
    if atom in (TensorAtom.ZERO, TensorAtom.STREAM_LUT_I8, TensorAtom.INT8_SYM, TensorAtom.INT4_SYM, TensorAtom.FP8_E4M3, TensorAtom.NVFP4_E2M1):
        return "i8", "i8", 1
    return "bfloat", "bfloat", 2


_CODEC_BUF_TABLE: dict[str, tuple[str, str, int, str | None]] = {
    "u8": ("u8", "i8", 1, None), "i8": ("i8", "i8", 1, None), "f16": ("half", "half", 2, None),
    "f32": ("float", "float", 4, None), "u32": ("i32", "i32", 4, None), "i32": ("i32", "i32", 4, None),
    "u32_scalar": ("i32", "i32", 4, None), "u16": ("half", "half", 2, "i16"), "i16": ("half", "half", 2, "i16"),
    "bf16": ("bfloat", "bfloat", 2, "i16"),
}


def _air_codec_buf_info(spec: BufferSpec) -> tuple[str, str, int, str | None]:
    if spec.dtype not in _CODEC_BUF_TABLE:
        raise ValueError(f"Unsupported CodecMicroIR BufferSpec dtype for AIR: {spec.dtype!r}")
    return _CODEC_BUF_TABLE[spec.dtype]


def _codec_air_dyn_args(micro: CodecMicroProgram, arg_prefix: str) -> list[tuple[str, str, str]]:
    return [("buf_r", _air_codec_buf_info(s)[0], f"{arg_prefix}{s.name}") for s in micro.inputs]


def _unpack_3d_strides(layout: LayoutMorphism | None, d0: int, d1: int, d2: int) -> tuple[int, int, int]:
    if layout is None:
        return d0, d1, d2
    st = layout.strides
    return (st[-3] if len(st) >= 3 else d0, st[-2] if len(st) >= 2 else d1, st[-1])


def _resolve_ab_strides(prog: TileMonoidProgram, cn: ContractNode, M: int, N: int, K: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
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
    return 0 if layout is None else int(layout.offset_bytes) // max(1, int(layout.elem_bytes))


def _out_atom(prog: TileMonoidProgram, default: TensorAtom = TensorAtom.BF16) -> TensorAtom:
    return prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else default


def _save_lse_flag(prog: TileMonoidProgram) -> bool:
    return bool(dict(prog.epilogue.params).get("save_lse", dict(prog.metadata).get("save_lse", False)))


def _c0_epilogue_dyn_args(
    base_args: Sequence[tuple[str, str, str]], plan: CanonicalEpiloguePlan, o_dty: str, tail_args: Sequence[tuple[str, str, str]],
) -> tuple[tuple[str, str, str], ...]:
    out = [(("buf_rw", aty, anm) if (plan.direct_ring_publish and ak == "buf_w" and anm in ("O", "Y")) else (ak, aty, anm)) for ak, aty, anm in base_args]
    if plan.has_bias:
        out.append(("buf_r", "float", "BIAS"))
    if plan.has_residual:
        out.append(("buf_r", o_dty, "RES"))
    if plan.direct_ring_publish:
        out.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
    out.extend(tail_args)
    return tuple(out)


def _find_nodes(fold: MonoidFoldNode) -> tuple[list[ContractNode], list[MapCoordNode]]:
    return [n for n in fold.body if isinstance(n, ContractNode)], [n for n in fold.body if isinstance(n, MapCoordNode)]


def _log2_pow2(val: int) -> int:
    if val <= 0 or (val & (val - 1)) != 0:
        raise ValueError(f"Expected positive power of 2, got {val}")
    return val.bit_length() - 1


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
        self.lines.extend(ln for ln in raw_ir.splitlines() if ln.strip())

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

    # Integer / 64-bit / FP32 / AIR intrinsics
    def i32_add(self, a: str | int, b: str | int, pfx: str = "ia", flags: str = "nuw ") -> str: return self.op(pfx, f"add {flags}i32 {a}, {b}")
    def i32_sub(self, a: str | int, b: str | int, pfx: str = "is", flags: str = "nuw ") -> str: return self.op(pfx, f"sub {flags}i32 {a}, {b}")
    def i32_mul(self, a: str | int, b: str | int, pfx: str = "im", flags: str = "nuw ") -> str: return self.op(pfx, f"mul {flags}i32 {a}, {b}")
    def i32_shl(self, a: str, sh: int | str, pfx: str = "sh", flags: str = "nuw ") -> str: return self.op(pfx, f"shl {flags}i32 {a}, {sh}")
    def i32_lshr(self, a: str, sh: int | str, pfx: str = "sr") -> str: return self.op(pfx, f"lshr i32 {a}, {sh}")
    def i32_and(self, a: str, b: str | int, pfx: str = "an") -> str: return self.op(pfx, f"and i32 {a}, {b}")
    def i32_or(self, a: str, b: str | int, pfx: str = "or") -> str: return self.op(pfx, f"or i32 {a}, {b}")
    def i32_cmp(self, pred: str, a: str, b: str | int, pfx: str = "ic") -> str: return self.op(pfx, f"icmp {pred} i32 {a}, {b}")
    def i32_sel(self, cond: str, t_val: str | int, f_val: str | int, pfx: str = "isl") -> str: return self.op(pfx, f"select i1 {cond}, i32 {t_val}, i32 {f_val}")
    def zext32(self, v: str, pfx: str = "z64") -> str: return self.op(pfx, f"zext i32 {v} to i64")
    def i64_add(self, a: str, b: str | int, pfx: str = "a64") -> str: return self.op(pfx, f"add nuw i64 {a}, {b}")
    def i64_mul(self, a: str, b: str | int, pfx: str = "m64") -> str: return self.op(pfx, f"mul nuw i64 {a}, {b}")
    def f32_add(self, a: str, b: str, pfx: str = "fa", fast: bool = True) -> str: return self.op(pfx, f"fadd {'fast ' if fast else ''}float {a}, {b}")
    def f32_sub(self, a: str, b: str, pfx: str = "fs", fast: bool = True) -> str: return self.op(pfx, f"fsub {'fast ' if fast else ''}float {a}, {b}")
    def f32_mul(self, a: str, b: str, pfx: str = "fm", fast: bool = True) -> str: return self.op(pfx, f"fmul {'fast ' if fast else ''}float {a}, {b}")
    def f32_div(self, a: str, b: str, pfx: str = "fd") -> str: return self.op(pfx, f"fdiv fast float {a}, {b}")
    def f32_neg(self, a: str, pfx: str = "fn") -> str: return self.op(pfx, f"fneg fast float {a}")
    def f32_cmp(self, pred: str, a: str, b: str, pfx: str = "fc") -> str: return self.op(pfx, f"fcmp {pred} float {a}, {b}")
    def f32_sel(self, cond: str, t_val: str, f_val: str, pfx: str = "fsl") -> str: return self.op(pfx, f"select i1 {cond}, float {t_val}, float {f_val}")
    def f32_fma(self, acc: str, a: str, b: str, pfx: str = "fma") -> str: return self.f32_add(acc, self.f32_mul(a, b, f"{pfx}_p"), f"{pfx}_s")
    def air_f32(self, fn: str, arg: str, *, attr: str = "#11", pfx: str = "af") -> str: return self.op(pfx, f"call fast float @air.{fn}.f32(float {arg}) {attr}")
    def air_fmax(self, a: str, b: str, pfx: str = "fmx") -> str: return self.op(pfx, f"call fast float @air.fast_fmax.f32(float {a}, float {b}) #11")
    def air_shfl_xor(self, val: str, mask: int, pfx: str = "sx") -> str: return self.op(pfx, f"call fast float @air.simd_shuffle_xor.f32(float {val}, i16 {mask}) #15")

    def i1_and(self, a: str, b: str, pfx: str = "ba") -> str:
        return b if a == "true" else (a if b == "true" else self.op(pfx, f"and i1 {a}, {b}"))

    def i64_offset(self, base64: str, idx_i32: str, stride: int = 1, pfx: str = "io") -> str:
        v64 = self.zext32(idx_i32, f"{pfx}_z")
        off = v64 if stride == 1 else self.i64_mul(v64, int(stride), f"{pfx}_m")
        return off if base64 == "0" else self.i64_add(base64, off, f"{pfx}_a")

    def i64_add_const(self, base64: str, offset: int, pfx: str = "oc") -> str:
        return base64 if offset == 0 else (str(int(offset)) if base64 == "0" else self.i64_add(base64, int(offset), pfx))

    # Memory helpers (global, alloca, TG)
    def add_tg_array(self, suffix: str, count: int, ty: str = "float") -> str:
        sym = f"@tg_{self.kernel_name}_{suffix}"
        self.globals.append(f"{sym} = internal unnamed_addr addrspace(3) global [{count} x {ty}] undef, align 16")
        return sym

    def tg_gep(self, sym: str, count: int, ty: str, idx64: str | int, pfx: str = "tgp") -> str:
        return self.op(pfx, f"getelementptr inbounds [{count} x {ty}], [{count} x {ty}] addrspace(3)* {sym}, i64 0, i64 {idx64}")

    def tg_load_f32(self, sym: str, count: int, idx64: str | int, pfx: str = "tgl") -> str:
        return self.op(pfx, f"load float, float addrspace(3)* {self.tg_gep(sym, count, 'float', idx64, f'{pfx}_p')}, align 4")

    def tg_store_f32(self, sym: str, count: int, idx64: str | int, val: str, pfx: str = "tgs") -> None:
        self.emit(f"  store float {val}, float addrspace(3)* {self.tg_gep(sym, count, 'float', idx64, f'{pfx}_p')}, align 4")

    def alloca_f32(self, init: str = _F32_ZERO, pfx: str = "slot") -> str:
        al = self.op(pfx, "alloca float, align 4")
        self.emit(f"  store float {init}, float* {al}, align 4")
        return al

    def alloc_f32_slots(self, count: int, pfx: str = "o_reg") -> list[str]:
        return [self.alloca_f32(_F32_ZERO, f"{pfx}_{i}") for i in range(count)]

    def load_slot(self, slot: str, pfx: str = "sl") -> str: return self.op(pfx, f"load float, float* {slot}, align 4")
    def store_slot(self, slot: str, val: str) -> None: self.emit(f"  store float {val}, float* {slot}, align 4")

    def load_g_i32(self, buf: str, idx64: str, pfx: str = "li") -> str:
        return self.op(pfx, f"load i32, i32 addrspace(1)* {self.op(f'{pfx}_p', f'getelementptr inbounds i32, i32 addrspace(1)* {buf}, i64 {idx64}')}, align 4")

    def load_g_u8(self, buf: str, idx64: str, pfx: str = "lb") -> str:
        return self.op(pfx, f"load i8, i8 addrspace(1)* {self.op(f'{pfx}_p', f'getelementptr inbounds i8, i8 addrspace(1)* {buf}, i64 {idx64}')}, align 1")

    def load_elem_f32(self, buf: str, idx64: str, atom: TensorAtom, pfx: str = "ld") -> str:
        lty, _, al = _atom_llvm_ty(atom)
        raw = self.op(f"{pfx}_r", f"load {lty}, {lty} addrspace(1)* {self.op(f'{pfx}_p', f'getelementptr inbounds {lty}, {lty} addrspace(1)* {buf}, i64 {idx64}')}, align {al}")
        if atom == TensorAtom.FP32:
            return raw
        if atom == TensorAtom.FP8_E4M3:
            return _emit_e4m3_decode_f32(self, self.op(f"{pfx}_z", f"zext i8 {raw} to i32"), f"{pfx}_e4")
        return self.op(f"{pfx}_f", f"{'sitofp i8' if lty == 'i8' else 'fpext bfloat'} {raw} to float")

    def store_elem_f32(self, buf: str, idx64: str, val_f32: str, atom: TensorAtom, pfx: str = "st", *, coherent: bool = False) -> None:
        lty, _, al = _atom_llvm_ty(atom)
        ptr = self.op(f"{pfx}_p", f"getelementptr inbounds {lty}, {lty} addrspace(1)* {buf}, i64 {idx64}")
        if atom == TensorAtom.FP32:
            if coherent:
                self.emit(f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 {self.op(f'{pfx}_vi', f'bitcast float {val_f32} to i32')}, i32 addrspace(1)* noundef align 4 {self.op(f'{pfx}_pi', f'bitcast float addrspace(1)* {ptr} to i32 addrspace(1)*')}) #9")
            else:
                self.emit(f"  store float {val_f32}, float addrspace(1)* {ptr}, align 4")
        elif atom == TensorAtom.FP8_E4M3:
            b = self.op(f"{pfx}_b", f"bitcast float {self.op(f'{pfx}_cl', f'call fast float @air.fast_clamp.f32(float {val_f32}, float {_f32_llvm_hex(-448.0)}, float {_f32_llvm_hex(448.0)}) #11')} to i32")
            sgn, er, mn = self.i32_and(self.i32_lshr(b, 24, f"{pfx}_sr"), 128, f"{pfx}_sg"), self.i32_and(self.i32_lshr(b, 23, f"{pfx}_er0"), 255, f"{pfx}_er"), self.i32_and(self.i32_lshr(b, 20, f"{pfx}_mn0"), 7, f"{pfx}_mn")
            ea = self.i32_sub(er, 120, f"{pfx}_ea", flags="")
            ec = self.i32_sel(self.i32_cmp("ugt", ea, 15, f"{pfx}_ug"), 15, ea, f"{pfx}_ec")
            nb = self.i32_sel(self.i32_cmp("ult", er, 121, f"{pfx}_ul"), 0, self.i32_or(self.i32_shl(ec, 3, f"{pfx}_es", flags=""), mn, f"{pfx}_nb"), f"{pfx}_bd")
            o8 = self.i32_or(sgn, nb, f"{pfx}_o")
            self.emit(f"  store i8 {self.op(f'{pfx}_t', f'trunc i32 {o8} to i8')}, i8 addrspace(1)* {ptr}, align 1")
        elif lty == "i8":
            rn = self.air_f32("fast_rint", self.op(f"{pfx}_cl", f"call fast float @air.fast_clamp.f32(float {val_f32}, float -1.270000e+02, float 1.270000e+02) #11"), pfx=f"{pfx}_rn")
            self.emit(f"  store i8 {self.op(f'{pfx}_q', f'call i8 @air.convert.s.i8.f.f32(float {rn}) #11')}, i8 addrspace(1)* {ptr}, align 1")
        else:
            bf = self.op(f"{pfx}_bf", f"fptrunc float {val_f32} to bfloat")
            if coherent:
                self.emit(f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 {self.op(f'{pfx}_vi', f'bitcast bfloat {bf} to i16')}, i16 addrspace(1)* noundef align 2 {self.op(f'{pfx}_pi', f'bitcast bfloat addrspace(1)* {ptr} to i16 addrspace(1)*')}) #9")
            else:
                self.emit(f"  store bfloat {bf}, bfloat addrspace(1)* {ptr}, align {al}")

    def linear_offset_i64(self, terms: Sequence[tuple[str, int]], pfx: str = "off") -> str:
        acc: str | None = None
        for idx_i, (var, stride) in enumerate(terms):
            if stride == 0 or var == "0":
                continue
            v64 = var if var.endswith("_i64_val") else self.zext32(var, f"{pfx}_z{idx_i}")
            term = v64 if stride == 1 else self.i64_mul(v64, int(stride), f"{pfx}_m{idx_i}")
            acc = term if acc is None else self.i64_add(acc, term, f"{pfx}_a{idx_i}")
        return acc if acc is not None else "0"

    def extract_group_and_guard(self, dim: int, specs: Sequence[tuple[str, int | None]], *, do_pfx: str = "do_work") -> str:
        cond = "true"
        for lane_i, (name, limit) in enumerate(specs):
            self.emit(f"  %{name} = extractelement <{dim} x i32> %group, i64 {lane_i}")
            if limit is not None:
                cond = self.i1_and(cond, self.i32_cmp("ult", f"%{name}", int(limit), f"{name}_ok"), "g_ok")
        do_lbl, ret_blk = self.lbl(do_pfx), self.lbl("ret")
        self.br(do_lbl) if cond == "true" else self.cbr(cond, do_lbl, ret_blk)
        self.label(do_lbl)
        return ret_blk

    def emit_if(self, cond: str, then_fn: Callable[[], None], else_fn: Callable[[], None] | None = None, *, pfx: str = "if", done_lbl: str | None = None) -> None:
        if cond == "true":
            then_fn()
            if done_lbl is not None:
                self.br(done_lbl)
            return
        t_b, dn_b = self.lbl(f"{pfx}_t"), done_lbl or self.lbl(f"{pfx}_dn")
        if else_fn is None:
            self.cbr(cond, t_b, dn_b); self.label(t_b); then_fn(); self.br(dn_b)
        else:
            f_b = self.lbl(f"{pfx}_f")
            self.cbr(cond, t_b, f_b); self.label(t_b); then_fn(); self.br(dn_b); self.label(f_b); else_fn(); self.br(dn_b)
        if done_lbl is None:
            self.label(dn_b)

    def emit_if_vals(self, cond: str, then_fn: Callable[[], Sequence[str]], defaults: Sequence[tuple[str, str]], *, pfx: str = "ifv") -> tuple[str, ...]:
        if cond == "true":
            return tuple(then_fn())
        do_b, mg_b, skip_pred = self.lbl(f"{pfx}_do"), self.lbl(f"{pfx}_mg"), self.cur_block
        self.cbr(cond, do_b, mg_b); self.label(do_b)
        vals = tuple(then_fn())
        then_pred = self.cur_block
        self.br(mg_b); self.label(mg_b)
        return tuple(self.op(f"{pfx}_p{i}", f"phi {ty} [ {dv}, %{skip_pred} ], [ {v}, %{then_pred} ]") for i, ((ty, dv), v) in enumerate(zip(defaults, vals)))

    def emit_if_val(self, cond: str, then_fn: Callable[[], str], default_val: str = _F32_ZERO, ty: str = "float", *, pfx: str = "ifv") -> str:
        return self.emit_if_vals(cond, lambda: (then_fn(),), ((ty, default_val),), pfx=pfx)[0]

    def emit_for_loop(
        self, start: str | int, end: str | int, step: int,
        body_fn: Callable[[str, tuple[str, ...]], Sequence[str] | None],
        *, carried: Sequence[tuple[str, str, str]] = (), pfx: str = "lp", done_lbl: str | None = None,
    ) -> tuple[str, ...]:
        hdr, body, done, pred = self.lbl(f"{pfx}_hdr"), self.lbl(f"{pfx}_body"), done_lbl or self.lbl(f"{pfx}_done"), self.cur_block
        self.br(hdr); self.label(hdr)
        i_phi, i_nxt, i_lidx = self.ssa(f"{pfx}_i"), self.ssa(f"{pfx}_in"), len(self.lines)
        self.emit("")
        c_phis, c_lidxs = [], []
        for cpfx, _, _ in carried:
            c_phis.append(self.ssa(f"{pfx}_{cpfx}")); c_lidxs.append(len(self.lines)); self.emit("")
        self.cbr(self.i32_cmp("ult", i_phi, end, f"{pfx}_ok"), body, done)
        self.label(body)
        nxt_vals = body_fn(i_phi, tuple(c_phis))
        if carried:
            assert nxt_vals is not None and len(nxt_vals) == len(carried)
        self.emit(f"  {i_nxt} = add nuw i32 {i_phi}, {int(step)}")
        latch_blk = self.cur_block
        self.br(hdr)
        self.lines[i_lidx] = f"  {i_phi} = phi i32 [ {start}, %{pred} ], [ {i_nxt}, %{latch_blk} ]"
        for idx_k, ((_, cty, cinit), cp, lidx) in enumerate(zip(carried, c_phis, c_lidxs)):
            assert nxt_vals is not None
            self.lines[lidx] = f"  {cp} = phi {cty} [ {cinit}, %{pred} ], [ {nxt_vals[idx_k]}, %{latch_blk} ]"
        if done_lbl is None:
            self.label(done)
        return tuple(c_phis)

    def sg8x8_init_zero(self, pfx: str = "m0") -> str:
        return self.op(pfx, "tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00) #15")

    def sg8x8_load_tg(self, sym: str, elems: int, off64: str | int, ld: int, *, transposed: bool = False, pfx: str = "ml") -> str:
        ptr = self.tg_gep(sym, elems, "bfloat", off64, f"{pfx}_p")
        dims, strides = (f"<i64 8, i64 {ld}>", f"<i64 {ld}, i64 1>") if transposed else (f"<i64 {ld}, i64 8>", f"<i64 1, i64 {ld}>")
        return self.op(pfx, f"tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p3bf16(bfloat addrspace(3)* nocapture readonly {ptr}, <2 x i64> {dims}, <2 x i64> {strides}, <2 x i64> zeroinitializer) #17")

    def sg8x8_mma(self, ma: str, mb: str, acc: str, pfx: str = "mma") -> str:
        return self.op(pfx, f"tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat> {ma}, <64 x bfloat> {mb}, <64 x float> {acc}) #15")

    def sg8x8_store_tg(self, mat: str, ptr_f32_p3: str) -> None:
        self.emit(f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> {mat}, float addrspace(3)* nocapture writeonly {ptr_f32_p3}, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #18")

    def sg8x8_store_dev_bf16(self, mat_bf: str, ptr_bf_p1: str, ld: int) -> None:
        self.emit(f"  tail call void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16(<64 x bfloat> {mat_bf}, bfloat addrspace(1)* nocapture writeonly {ptr_bf_p1}, <2 x i64> <i64 {ld}, i64 8>, <2 x i64> <i64 1, i64 {ld}>, <2 x i64> zeroinitializer) #18")

    def finalize_function(self, dyn_args: Sequence[tuple[str, str, str]], *, fn_attr: str = "#0") -> str:
        params: list[str] = []
        for ak, aty, anm in dyn_args:
            if ak in ("buf_r", "buf_w", "buf_rw"):
                ir_ty = "i8" if aty == "u8" else aty
                qual = "readonly " if ak == "buf_r" else ("writeonly " if ak == "buf_w" else "")
                params.append(f'{ir_ty} addrspace(1)* nocapture noundef {qual}"air-buffer-no-alias" %{anm}')
            elif ak == "const_f32":
                params.append(f'float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %{anm}')
            elif ak in ("lane", "sg", "tid", "group_u1", "gid_u1"):
                params.append(f"i32 noundef %{anm}")
            elif ak in ("group_u2", "gid_u2"):
                params.append(f"<2 x i32> noundef %{anm}")
            elif ak == "group_u3":
                params.append(f"<3 x i32> noundef %{anm}")
            else:
                raise ValueError(f"Unsupported AIR dyn arg kind: {ak!r}")
        g_hdr = ("\n".join(self.globals) + "\n") if self.globals else ""
        return f"\n{g_hdr}define void @{self.kernel_name}({', '.join(params)}) local_unnamed_addr {fn_attr} {{\nentry:\n" + "\n".join(self.lines) + "\n}\n"

    def finish_kernel(self, dyn_args: tuple[tuple[str, str, str], ...], ret_blk: str, *, max_wg: int = 32, fn_attr: str = "#0") -> tuple[AirKernelSpec, str]:
        self.label(ret_blk); self.emit("  ret void")
        return AirKernelSpec(self.kernel_name, "air_dyn", max_wg, dyn_args), self.finalize_function(dyn_args, fn_attr=fn_attr)


# ---------------------------------------------------------------------------
# 3. Shared Primitive, Codec, Epilogue, FWHT64, & Monoid SSA Block Builders
# ---------------------------------------------------------------------------


def _preload_codec_lut_to_tg(
    em: _AirFuncEmitter, micro: CodecMicroProgram, arg_prefix: str, *, max_bytes: int = _AIR_TG_LUT_BUDGET_BYTES, pfx: str = "lutpl",
) -> dict[str, tuple[str, str, int]]:
    tg_lut_ptrs: dict[str, tuple[str, str, int]] = {}
    used_bytes, budget = 0, max(0, int(max_bytes))
    for spec in micro.inputs:
        if spec.is_scalar or spec.role not in _AIR_CODEC_LUT_PRELOAD_ROLES or spec.block_bytes <= 0:
            continue
        raw_bytes = int(spec.block_bytes)
        if used_bytes + raw_bytes > budget:
            continue
        _, llvm_ty, elem_bytes, cast_ty = _air_codec_buf_info(spec)
        n_elems = max(1, raw_bytes // elem_bytes)
        tg_sym = em.add_tg_array(f"lut_{_sanitize_ident(arg_prefix + spec.name)}", n_elems, llvm_ty)
        g_buf, spfx = f"%{arg_prefix}{spec.name}", f"{pfx}_{_sanitize_ident(spec.name)}"

        def _copy_one(idx_i32: str, *, _lty: str = llvm_ty, _eb: int = elem_bytes, _gb: str = g_buf, _ts: str = tg_sym, _ne: int = n_elems, _sp: str = spfx) -> None:
            idx64 = em.zext32(idx_i32, f"{_sp}_i64")
            gp = em.op(f"{_sp}_gp", f"getelementptr inbounds {_lty}, {_lty} addrspace(1)* {_gb}, i64 {idx64}")
            val = em.op(f"{_sp}_lv", f"load {_lty}, {_lty} addrspace(1)* {gp}, align {_eb}")
            em.emit(f"  store {_lty} {val}, {_lty} addrspace(3)* {em.tg_gep(_ts, _ne, _lty, idx64, f'{_sp}_tp')}, align {_eb}")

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
    em: _AirFuncEmitter, micro: CodecMicroProgram, arg_prefix: str, blk_idx64: str, k_blk64: str, pfx: str,
    *, tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> tuple[str, str]:
    tg_map, ptr_map = tg_lut_ptrs or {}, {}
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
                blk_ptr = em.op(f"{pfx}_bp_{spec.name}", f"getelementptr inbounds {llvm_ty}, {llvm_ty} addrspace(1)* {arg_var}, i64 {off64}")
        if cast_ty is not None:
            blk_ptr = em.op(f"{pfx}_bc_{spec.name}", f"bitcast {llvm_ty} addrspace(1)* {blk_ptr} to {cast_ty} addrspace(1)*")
        ptr_map[spec.name] = blk_ptr

    ssa_lines: list[str] = []
    for ln in emit_codec_air_ssa(micro, prefix=pfx).splitlines():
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
            gpat_all = re.compile(r"addrspace\(1\)\*\s+(" + "|".join(re.escape(gv) for gv in sorted(tg_gep_vars, key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
            ssa_lines = [gpat_all.sub(r"addrspace(3)* \1", ln) for ln in rewritten]
        else:
            ssa_lines = rewritten

    raw_ssa = "\n".join(ssa_lines)
    if ptr_map:
        combined = re.compile("|".join(rf"%{re.escape(nm)}(?![A-Za-z0-9_])" for nm in sorted(ptr_map, key=len, reverse=True)))
        raw_ssa = combined.sub(lambda m: ptr_map[m.group(0)[1:]], raw_ssa)
    em.emit_block(raw_ssa)
    return f"%{pfx}_out_a", f"%{pfx}_out_b"


def _emit_udiv_urem_const(em: _AirFuncEmitter, val_var: str, denom: int, pfx: str) -> tuple[str, str]:
    d = int(denom)
    if d <= 1:
        return "0", val_var
    if (d & (d - 1)) == 0:
        return em.i32_lshr(val_var, _log2_pow2(d), f"{pfx}_q"), em.i32_and(val_var, d - 1, f"{pfx}_r")
    return em.op(f"{pfx}_q", f"udiv i32 {val_var}, {d}"), em.op(f"{pfx}_r", f"urem i32 {val_var}, {d}")


def _emit_split_chunk_bounds(em: _AirFuncEmitter, s_idx: str, chunk: int, limit: int, pfx: str) -> tuple[str, str]:
    start = em.i32_mul(s_idx, chunk, f"{pfx}_s")
    eraw = em.i32_add(start, chunk, f"{pfx}_er")
    end = em.i32_sel(em.i32_cmp("ult", eraw, limit, f"{pfx}_lt"), eraw, limit, f"{pfx}_e")
    return start, end


def _emit_affine_guard_i1(em: _AirFuncEmitter, guard: AffineGuard, q_var: str, k_var: str, pfx: str = "grd") -> str:
    if guard.kind == "always_true":
        return "true"
    if guard.kind == "bounds":
        return em.i32_cmp("slt", k_var, int(guard.k_limit), f"{pfx}_bnd")
    if guard.kind == "causal":
        return em.i32_cmp("slt", k_var, em.i32_add(q_var, int(guard.diag), f"{pfx}_clim", flags="nsw "), f"{pfx}_csl")
    if guard.kind == "window":
        w = int(guard.window_size)
        return em.i1_and(
            em.i32_cmp("sge", k_var, em.i32_sub(q_var, w, f"{pfx}_wlo", flags="nsw "), f"{pfx}_oklo"),
            em.i32_cmp("sle", k_var, em.i32_add(q_var, w, f"{pfx}_whi", flags="nsw "), f"{pfx}_okhi"),
            f"{pfx}_win",
        )
    if guard.kind == "and":
        cur = "true"
        for idx, ch in enumerate(guard.children):
            cur = em.i1_and(cur, _emit_affine_guard_i1(em, ch, q_var, k_var, f"{pfx}_a{idx}"), f"{pfx}_and{idx}")
        return cur
    return "true"


def _emit_map_coord_value_f32(em: _AirFuncEmitter, node: MapCoordNode, val_var: str, pfx: str = "mc") -> str:
    pd = dict(node.params)
    ir_txt, out_var = _emit_scalar_epilogue_f32(val_var, EpilogueSpec(scale=float(pd.get("scale", 1.0)), softcap=float(pd.get("softcap", 0.0)), act=str(pd.get("act", "") or "")), pfx=em.ssa(pfx)[1:])
    em.emit_block(ir_txt)
    return out_var


def _emit_apply_maps_f32(em: _AirFuncEmitter, maps: Sequence[MapCoordNode], val: str, pfx: str = "mc") -> str:
    for mi, mnode in enumerate(maps):
        val = _emit_map_coord_value_f32(em, mnode, val, f"{pfx}{mi}")
    return val


def _emit_contract_dot_f32(
    em: _AirFuncEmitter, lhs_buf: str, lhs_base64: str, lhs_stride_k: int, lhs_atom: TensorAtom,
    rhs_buf: str, rhs_base64: str, rhs_stride_k: int, rhs_atom: TensorAtom, k_extent: int | str,
    *, k_start: int | str = 0, cooperative_simd: bool = False, lane_var: str = "%lane", pfx: str = "dot",
) -> str:
    init_k: str | int = lane_var if cooperative_simd else k_start
    def _step(k_phi: str, carried: tuple[str, ...]) -> tuple[str]:
        av = em.load_elem_f32(lhs_buf, em.i64_offset(lhs_base64, k_phi, lhs_stride_k, f"{pfx}_a"), lhs_atom, f"{pfx}_al")
        bv = em.load_elem_f32(rhs_buf, em.i64_offset(rhs_base64, k_phi, rhs_stride_k, f"{pfx}_b"), rhs_atom, f"{pfx}_bl")
        return (em.f32_fma(carried[0], av, bv, f"{pfx}_f"),)
    (acc,) = em.emit_for_loop(init_k, k_extent, 32 if cooperative_simd else 1, _step, carried=(("acc", "float", _F32_ZERO),), pfx=pfx)
    return em.air_f32("simd_sum", acc, attr="#15", pfx=f"{pfx}_sum") if cooperative_simd else acc


def _emit_codec_dot_loop(
    em: _AirFuncEmitter, x_buf: str, x_base64: str, x_stride_k: int, x_atom: TensorAtom,
    weight_micro: CodecMicroProgram, w_prefix: str, w_blk_base64: str, n_blocks: int | str,
    lane2: str, lane2_1: str, pfx: str = "cdot", *, kb_start: int | str = 0, tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> str:
    def _step(kb_phi: str, carried: tuple[str, ...]) -> tuple[str]:
        kb64 = em.zext32(kb_phi, f"{pfx}_kb64")
        w_a, w_b = _splice_codec_air_decode_block(em, weight_micro, w_prefix, em.i64_add(w_blk_base64, kb64, f"{pfx}_blk"), kb64, em.ssa(f"{pfx}_wd")[1:], tg_lut_ptrs=tg_lut_ptrs)
        k_base = em.i32_shl(kb_phi, 6, f"{pfx}_kbs")
        x_a = em.load_elem_f32(x_buf, em.i64_offset(x_base64, em.i32_add(k_base, lane2, f"{pfx}_k0"), x_stride_k, f"{pfx}_x0"), x_atom, f"{pfx}_xa")
        x_b = em.load_elem_f32(x_buf, em.i64_offset(x_base64, em.i32_add(k_base, lane2_1, f"{pfx}_k1"), x_stride_k, f"{pfx}_x1"), x_atom, f"{pfx}_xb")
        return (em.f32_fma(em.f32_fma(carried[0], x_a, w_a, f"{pfx}_m0"), x_b, w_b, f"{pfx}_m1"),)
    (acc,) = em.emit_for_loop(kb_start, n_blocks, 1, _step, carried=(("acc", "float", _F32_ZERO),), pfx=pfx)
    return em.air_f32("simd_sum", acc, attr="#15", pfx=f"{pfx}_sum")


def _emit_codec_qk_dot(
    em: _AirFuncEmitter, q_base64: str, q_atom: TensorAtom, kv_micro: CodecMicroProgram,
    k_blk_base64: str, dk_blocks: int, lane2: str, lane2_1: str, pfx: str = "cqk",
    *, tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> str:
    dot_acc = _F32_ZERO
    for kb in range(dk_blocks):
        k_a, k_b = _splice_codec_air_decode_block(em, kv_micro, "K_", em.i64_add_const(k_blk_base64, kb, f"{pfx}_kb_{kb}"), str(kb), em.ssa(f"{pfx}_kd{kb}")[1:], tg_lut_ptrs=tg_lut_ptrs)
        d0 = lane2 if kb == 0 else em.i32_add(lane2, kb * 64, f"{pfx}_d0_{kb}")
        d1 = lane2_1 if kb == 0 else em.i32_add(lane2_1, kb * 64, f"{pfx}_d1_{kb}")
        q_a = em.load_elem_f32("%Q", em.i64_offset(q_base64, d0, 1, f"{pfx}_q0_{kb}"), q_atom, f"{pfx}_qa{kb}")
        q_b = em.load_elem_f32("%Q", em.i64_offset(q_base64, d1, 1, f"{pfx}_q1_{kb}"), q_atom, f"{pfx}_qb{kb}")
        dot_acc = em.f32_fma(em.f32_fma(dot_acc, q_a, k_a, f"{pfx}_ma{kb}"), q_b, k_b, f"{pfx}_mb{kb}")
    return em.air_f32("simd_sum", dot_acc, attr="#15", pfx=f"{pfx}_sum")


def _emit_slot_rescale_fma(em: _AirFuncEmitter, slot: str, alpha: str, weight: str, val: str, pfx: str = "sr") -> None:
    em.store_slot(slot, em.f32_fma(em.f32_mul(em.load_slot(slot, f"{pfx}_o"), alpha, f"{pfx}_sc"), weight, val, f"{pfx}_u"))


def _emit_pv_strided_accum(
    em: _AirFuncEmitter, v_buf: str, v_row: str, v_atom: TensorAtom, d_v: int,
    o_slots: Sequence[str], alpha: str, weight: str, pfx: str = "pv",
) -> None:
    """Shared 32-lane strided PV online-softmax rescale+FMA across streaming, paged_kv, and split-KV stage2."""
    for di, slot in enumerate(o_slots):
        d_var = "%lane" if di == 0 else em.i32_add("%lane", di * 32, f"{pfx}_d{di}")
        def _upd(s: str = slot, dv: str = d_var, i: int = di) -> None:
            vv = em.load_elem_f32(v_buf, em.i64_offset(v_row, dv, 1, f"{pfx}_vi{i}"), v_atom, f"{pfx}_v{i}")
            _emit_slot_rescale_fma(em, s, alpha, weight, vv, f"{pfx}_u{i}")
        em.emit_if(em.i32_cmp("ult", d_var, d_v, f"{pfx}_ok{di}"), _upd, pfx=f"{pfx}_{di}")


def _emit_codec_pv_accum(
    em: _AirFuncEmitter, kv_micro: CodecMicroProgram, v_blk_base64: str, dv_blocks: int,
    o_slots_a: Sequence[str], o_slots_b: Sequence[str], alpha: str, p_val: str, pfx: str = "cpv",
    *, tg_lut_ptrs: dict[str, tuple[str, str, int]] | None = None,
) -> None:
    for vb in range(dv_blocks):
        v_a, v_b = _splice_codec_air_decode_block(em, kv_micro, "V_", em.i64_add_const(v_blk_base64, vb, f"{pfx}_vb_{vb}"), str(vb), em.ssa(f"{pfx}_vd{vb}")[1:], tg_lut_ptrs=tg_lut_ptrs)
        _emit_slot_rescale_fma(em, o_slots_a[vb], alpha, p_val, v_a, f"{pfx}_a{vb}")
        _emit_slot_rescale_fma(em, o_slots_b[vb], alpha, p_val, v_b, f"{pfx}_b{vb}")


def _emit_fused_epilogue_f32(
    em: _AirFuncEmitter, val_var: str, plan: CanonicalEpiloguePlan, *,
    bias_buf: str | None = None, bias_idx64: str | None = None, bias_atom: TensorAtom = TensorAtom.FP32,
    res_buf: str | None = None, res_idx64: str | None = None, res_atom: TensorAtom = TensorAtom.BF16, pfx: str = "ep",
) -> str:
    cur = em.f32_mul(val_var, _f32_llvm_hex(plan.scale), f"{pfx}_sc") if plan.scale != 1.0 else val_var
    if plan.has_bias and bias_buf is not None and bias_idx64 is not None:
        cur = em.f32_add(cur, em.load_elem_f32(bias_buf, bias_idx64, bias_atom, f"{pfx}_b"), f"{pfx}_ba")
    if plan.has_residual and res_buf is not None and res_idx64 is not None:
        rv = em.load_elem_f32(res_buf, res_idx64, res_atom, f"{pfx}_r")
        if plan.beta != 1.0:
            rv = em.f32_mul(rv, _f32_llvm_hex(plan.beta), f"{pfx}_rb")
        cur = em.f32_add(cur, rv, f"{pfx}_ra")
    if plan.softcap != 0.0 or plan.act:
        ir_txt, cur = _emit_scalar_epilogue_f32(cur, EpilogueSpec(scale=1.0, softcap=plan.softcap, act=plan.act or ""), pfx=em.ssa(pfx)[1:])
        em.emit_block(ir_txt)
    return cur


def _emit_c0_epilogue_for_col(
    em: _AirFuncEmitter, val: str, maps: Sequence[MapCoordNode], plan: CanonicalEpiloguePlan,
    n_var: str, o_strides: tuple[int, int, int], o_atom: TensorAtom, pfx: str = "ep",
) -> str:
    val = _emit_apply_maps_f32(em, maps, val, f"{pfx}_mc")
    so_b, so_m, so_n = o_strides
    return _emit_fused_epilogue_f32(
        em, val, plan,
        bias_buf="%BIAS" if plan.has_bias else None,
        bias_idx64=em.linear_offset_i64([(n_var, 1)], f"{pfx}_bi") if plan.has_bias else None,
        res_buf="%RES" if plan.has_residual else None,
        res_idx64=em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (n_var, so_n)], f"{pfx}_ri") if plan.has_residual else None,
        res_atom=o_atom, pfx=f"{pfx}_f",
    )


def _emit_c0_col_dispatch_and_store(
    em: _AirFuncEmitter, plan: CanonicalEpiloguePlan,
    compute_col_fn: Callable[[str, str], tuple[str, str]], store_col_fn: Callable[[str, str, str], None], ret_blk: str,
) -> None:
    if plan.emit_fwht64:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %n_base = shl nuw i32 %n_blk, 6\n  %n0 = add nuw i32 %n_base, %lane2\n  %n1 = or i32 %n0, 1")
        v0, ok0 = compute_col_fn("%n0", "c0")
        v1, ok1 = compute_col_fn("%n1", "c1")
        fwht_ir, z0, z1 = _emit_fwht64_ssa(v0, v1, "%lane", "fwht", apply_sign=True)
        em.emit_block(fwht_ir)
        em.emit_if(ok0, lambda: store_col_fn("%n0", z0, "s0"), pfx="st0")
        last_ok, last_fn, last_pfx = ok1, (lambda: store_col_fn("%n1", z1, "s1")), "st1"
    else:
        em.emit("  %n_base = shl nuw i32 %n_blk, 5\n  %n_idx = add nuw i32 %n_base, %lane")
        v0, ok0 = compute_col_fn("%n_idx", "c0")
        last_ok, last_fn, last_pfx = ok0, (lambda: store_col_fn("%n_idx", v0, "s0")), "st0"
    if plan.direct_ring_publish:
        em.emit_if(last_ok, last_fn, pfx=last_pfx)
        em.emit("  %tid = add i32 %lane, 0")
        em.emit_block(_emit_air_pub_epilogue_ir("%m_idx", pfx="c0pub", sync_contract=getattr(plan, "sync_contract", None)))
        em.br(ret_blk)
    else:
        em.emit_if(last_ok, last_fn, pfx=last_pfx, done_lbl=ret_blk)


# ---------------------------------------------------------------------------
# 4. Parameterized ALG_C1_LIFTED Monoid Combiners & Numeric Primitives
# ---------------------------------------------------------------------------


def _emit_c1_lse_combine(em: _AirFuncEmitter, m1: str, l1: str, m2: str, l2: str, pfx: str = "lse_c") -> tuple[str, str]:
    a_ok, b_ok = em.f32_cmp("ogt", l1, _F32_ZERO, f"{pfx}_aok"), em.f32_cmp("ogt", l2, _F32_ZERO, f"{pfx}_bok")
    both, m_max = em.i1_and(a_ok, b_ok, f"{pfx}_both"), em.air_fmax(m1, m2, f"{pfx}_mm")
    e1 = em.air_f32("fast_exp", em.f32_sub(m1, m_max, f"{pfx}_dm1"), pfx=f"{pfx}_e1")
    e2 = em.air_f32("fast_exp", em.f32_sub(m2, m_max, f"{pfx}_dm2"), pfx=f"{pfx}_e2")
    l_both = em.f32_add(em.f32_mul(l1, e1, f"{pfx}_s1"), em.f32_mul(l2, e2, f"{pfx}_s2"), f"{pfx}_lb")
    return em.f32_sel(both, m_max, em.f32_sel(a_ok, m1, m2, f"{pfx}_mab"), f"{pfx}_mo"), em.f32_sel(both, l_both, em.f32_sel(a_ok, l1, l2, f"{pfx}_lab"), f"{pfx}_lo")


def _emit_c1_welford_combine(em: _AirFuncEmitter, c1: str, mu1: str, m2_1: str, c2: str, mu2: str, m2_2: str, pfx: str = "wlf_c") -> tuple[str, str, str]:
    a_ok, b_ok = em.f32_cmp("ogt", c1, _F32_ZERO, f"{pfx}_aok"), em.f32_cmp("ogt", c2, _F32_ZERO, f"{pfx}_bok")
    both = em.i1_and(a_ok, b_ok, f"{pfx}_both")
    c_sum = em.f32_add(c1, c2, f"{pfx}_cs")
    c_safe = em.air_fmax(c_sum, _F32_ONE, f"{pfx}_csf")
    delta = em.f32_sub(mu2, mu1, f"{pfx}_dl")
    mu_both = em.f32_fma(mu1, delta, em.f32_div(c2, c_safe, f"{pfx}_w2"), f"{pfx}_mub")
    m2_both = em.f32_fma(em.f32_add(m2_1, m2_2, f"{pfx}_ms"), em.f32_mul(delta, delta, f"{pfx}_d2"), em.f32_div(em.f32_mul(c1, c2, f"{pfx}_c12"), c_safe, f"{pfx}_cf"), f"{pfx}_m2b")
    return (
        em.f32_sel(both, c_sum, em.f32_sel(a_ok, c1, c2, f"{pfx}_cab"), f"{pfx}_co"),
        em.f32_sel(both, mu_both, em.f32_sel(a_ok, mu1, mu2, f"{pfx}_muab"), f"{pfx}_muo"),
        em.f32_sel(both, m2_both, em.f32_sel(a_ok, m2_1, m2_2, f"{pfx}_m2ab"), f"{pfx}_m2o"),
    )


def _emit_lse_valid_i1(em: _AirFuncEmitter, elem: str, guard_ok: str = "true", pfx: str = "ev") -> str:
    is_dead = em.op(f"{pfx}_dd", f"or i1 {em.i32_cmp('eq', em.op(f'{pfx}_b', f'bitcast float {elem} to i32'), _NEG_INF_I32_BITS, f'{pfx}_ni')}, {em.f32_cmp('ole', elem, _NEG_EMPTY_THRESH_F32, f'{pfx}_tn')}")
    return em.i1_and(em.op(f"{pfx}_nd", f"xor i1 {is_dead}, true"), guard_ok, f"{pfx}_ok")


def _emit_online_softmax_step(em: _AirFuncEmitter, m_old: str, l_old: str, score: str, pfx: str = "sm") -> tuple[str, str, str, str]:
    has_prev = em.f32_cmp("ogt", l_old, _F32_ZERO, f"{pfx}_hp")
    m_new = em.f32_sel(has_prev, em.air_fmax(m_old, score, f"{pfx}_mc"), score, f"{pfx}_mn")
    alpha = em.f32_sel(has_prev, em.air_f32("fast_exp", em.f32_sub(m_old, m_new, f"{pfx}_dmo"), pfx=f"{pfx}_ar"), _F32_ZERO, f"{pfx}_al")
    p_val = em.f32_sel(has_prev, em.air_f32("fast_exp", em.f32_sub(score, m_new, f"{pfx}_dmn"), pfx=f"{pfx}_pr"), _F32_ONE, f"{pfx}_pv")
    return m_new, em.f32_add(em.f32_mul(l_old, alpha, f"{pfx}_ls"), p_val, f"{pfx}_ln"), alpha, p_val


def _emit_online_softmax_inv_l(em: _AirFuncEmitter, l_val: str, pfx: str = "inv") -> tuple[str, str, str]:
    row_ok = em.f32_cmp("ogt", l_val, _F32_ZERO, f"{pfx}_rok")
    l_safe = em.air_fmax(l_val, _EPS_SAFE_F32, f"{pfx}_lsf")
    return row_ok, l_safe, em.f32_sel(row_ok, em.f32_div(_F32_ONE, l_safe, f"{pfx}_raw"), _F32_ZERO, f"{pfx}_l")


def _emit_lse_value_f32(em: _AirFuncEmitter, m_val: str, l_safe: str, row_ok: str, pfx: str = "lse") -> str:
    lse_v = em.f32_add(m_val, em.air_f32("fast_log", l_safe, pfx=f"{pfx}_lg"), f"{pfx}_v")
    return em.f32_sel(row_ok, lse_v, em.op(f"{pfx}_ni", f"bitcast i32 {_NEG_INF_I32_BITS} to float"), f"{pfx}_out")


def _emit_lse_lane0_store(
    em: _AirFuncEmitter, buf: str, idx64_fn: Callable[[], str], m_val: str, l_val: str, ret_blk: str,
    *, row_ok: str | None = None, l_safe: str | None = None, pfx: str = "stlse",
) -> None:
    def _do_store() -> None:
        rok = row_ok if row_ok is not None else em.f32_cmp("ogt", l_val, _F32_ZERO, f"{pfx}_ha")
        lsf = l_safe if l_safe is not None else em.air_fmax(l_val, _EPS_SAFE_F32, f"{pfx}_ls")
        em.store_elem_f32(buf, idx64_fn(), _emit_lse_value_f32(em, m_val, lsf, rok, pfx), TensorAtom.FP32, f"{pfx}_st")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), _do_store, pfx=pfx, done_lbl=ret_blk)


def _emit_o_slots_store(
    em: _AirFuncEmitter, o_slots: Sequence[str], o_base64: str, o_buf: str, o_atom: TensorAtom,
    inv_l: str, d_v: int, plan: CanonicalEpiloguePlan | None, pfx: str = "ost",
) -> None:
    for di, slot in enumerate(o_slots):
        d_var = "%lane" if di == 0 else em.i32_add("%lane", di * 32, f"{pfx}_d{di}")
        def _store(s: str = slot, dv: str = d_var, i: int = di) -> None:
            on = em.f32_mul(em.load_slot(s, f"{pfx}_ov{i}"), inv_l, f"{pfx}_on{i}")
            if plan is not None:
                on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"{pfx}_ep{i}")
            em.store_elem_f32(o_buf, em.i64_offset(o_base64, dv, 1, f"{pfx}_i{i}"), on, o_atom, f"{pfx}_s{i}")
        em.emit_if(em.i32_cmp("ult", d_var, d_v, f"{pfx}_ok{di}"), _store, pfx=f"{pfx}_b{di}")


def _emit_codec_o_slots_store(
    em: _AirFuncEmitter, o_slots_a: Sequence[str], o_slots_b: Sequence[str], o_base64: str, o_atom: TensorAtom,
    inv_l: str, dv_blocks: int, lane2: str, lane2_1: str, plan: CanonicalEpiloguePlan | None, pfx: str = "cost", *, o_buf: str = "%O",
) -> None:
    for vb in range(dv_blocks):
        for slot, lvar, tag in ((o_slots_a[vb], lane2, f"a{vb}"), (o_slots_b[vb], lane2_1, f"b{vb}")):
            d_var = lvar if vb == 0 else em.i32_add(lvar, vb * 64, f"{pfx}_d_{tag}")
            on = em.f32_mul(em.load_slot(slot, f"{pfx}_ov_{tag}"), inv_l, f"{pfx}_on_{tag}")
            if plan is not None:
                on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"{pfx}_ep_{tag}")
            em.store_elem_f32(o_buf, em.i64_offset(o_base64, d_var, 1, f"{pfx}_i_{tag}"), on, o_atom, f"{pfx}_s_{tag}")


def _resolve_row_reduce_xor_masks(warp_size: int = 32, *, mma_morphism_fn: Callable[[int], tuple[tuple[int, int], ...]] | None = None) -> tuple[int, ...]:
    return tuple(reversed(derive_row_reduce_xor_masks_from_morphism(warp_size, mma_morphism_fn or (lambda lane: ((0, lane),)))))


def _emit_layout_swizzle_elem_offset(em: _AirFuncEmitter, layout: LayoutMorphism, elem_off_i32: str, pfx: str = "swz") -> str:
    if layout.swizzle_bits <= 0:
        return elem_off_i32
    eb = max(1, int(layout.elem_bytes))
    is_p2 = (eb & (eb - 1)) == 0
    byte_v = elem_off_i32 if eb == 1 else (em.i32_shl(elem_off_i32, eb.bit_length() - 1, f"{pfx}_b") if is_p2 else em.i32_mul(elem_off_i32, eb, f"{pfx}_b"))
    swz_b = em.ssa(f"{pfx}_sb")
    em.emit_block(layout.emit_swizzle_expr(byte_v, lang="air", int_ty="i32", out_var=swz_b))
    return swz_b if eb == 1 else (em.i32_lshr(swz_b, eb.bit_length() - 1, f"{pfx}_e") if is_p2 else em.op(f"{pfx}_e", f"udiv i32 {swz_b}, {eb}"))


def _emit_fast_sincos_f32(em: _AirFuncEmitter, angle_f32: str, pfx: str = "sc") -> tuple[str, str]:
    pi2_mid = 16232.0 / float(1 << 25)
    q_flt = em.air_f32("fast_rint", em.f32_mul(angle_f32, _f32_llvm_hex(2.0 / math.pi), f"{pfx}_qr"), pfx=f"{pfx}_qf")
    q_i32 = em.op(f"{pfx}_qi", f"fptosi float {q_flt} to i32")
    r = angle_f32
    for ci, coeff in enumerate((1.5703125, pi2_mid, math.pi / 2.0 - 1.5703125 - pi2_mid)):
        r = em.f32_sub(r, em.f32_mul(q_flt, _f32_llvm_hex(coeff), f"{pfx}_t{ci}", fast=False), f"{pfx}_r{ci}", fast=False)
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
    c_abs, s_abs = em.f32_sel(swap, s_poly, c_poly, f"{pfx}_ca"), em.f32_sel(swap, c_poly, s_poly, f"{pfx}_sa")
    neg_c = em.i32_cmp("ne", em.i32_and(em.i32_add(quad, 1, f"{pfx}_qp1", flags=""), 2, f"{pfx}_ncb"), 0, f"{pfx}_nc")
    neg_s = em.i32_cmp("ne", em.i32_and(quad, 2, f"{pfx}_nsb"), 0, f"{pfx}_ns")
    return em.f32_sel(neg_c, em.f32_neg(c_abs, f"{pfx}_cn"), c_abs, f"{pfx}_cos"), em.f32_sel(neg_s, em.f32_neg(s_abs, f"{pfx}_sn"), s_abs, f"{pfx}_sin")


def _emit_e2m1_decode_f32(em: _AirFuncEmitter, nib_i32: str, pfx: str = "e2m1") -> str:
    m2 = em.i32_and(em.op(f"{pfx}_lut", f"lshr i32 {_E2M1_TABLE_U32}, {em.i32_shl(em.i32_and(nib_i32, 7, f'{pfx}_m'), 2, f'{pfx}_sh')}"), 15, f"{pfx}_m2")
    pos = em.f32_mul(em.op(f"{pfx}_mf", f"uitofp i32 {m2} to float"), _f32_llvm_hex(0.5), f"{pfx}_pos")
    return em.f32_sel(em.i32_cmp("ne", em.i32_and(nib_i32, 8, f"{pfx}_sb"), 0, f"{pfx}_in"), em.f32_neg(pos, f"{pfx}_neg"), pos, f"{pfx}_v")


def _emit_e4m3_decode_f32(em: _AirFuncEmitter, u32_val: str, pfx: str = "e4m3") -> str:
    sb = em.i32_and(u32_val, 128, f"{pfx}_sb")
    s31 = em.i32_shl(sb, 24, f"{pfx}_s31", flags="")
    e, m = em.i32_and(em.i32_lshr(u32_val, 3, f"{pfx}_e0"), 15, f"{pfx}_e"), em.i32_and(u32_val, 7, f"{pfx}_m")
    issub, isnan = em.i32_cmp("eq", e, 0, f"{pfx}_sub"), em.i1_and(em.i32_cmp("eq", e, 15, f"{pfx}_e15"), em.i32_cmp("eq", m, 7, f"{pfx}_m7"), f"{pfx}_nan")
    smag = em.f32_mul(em.op(f"{pfx}_mf", f"uitofp i32 {m} to float"), _f32_llvm_hex(1.0 / 512.0), f"{pfx}_smag")
    subv = em.f32_sel(em.i32_cmp("ne", sb, 0, f"{pfx}_hs"), em.f32_neg(smag, f"{pfx}_sneg"), smag, f"{pfx}_subv")
    nv = em.op(f"{pfx}_nv", f"bitcast i32 {em.i32_or(em.i32_or(s31, em.i32_shl(em.i32_add(e, 120, f'{pfx}_ep'), 23, f'{pfx}_es', flags=''), f'{pfx}_nb0'), em.i32_shl(m, 20, f'{pfx}_ms', flags=''), f'{pfx}_nb')} to float")
    return em.f32_sel(isnan, _F32_ZERO, em.f32_sel(issub, subv, nv, f"{pfx}_v0"), f"{pfx}_v")


def _emit_c1_simd_butterfly_reduce(em: _AirFuncEmitter, combine_kind: str, carriers: tuple[str, ...], pfx: str = "bfly", *, xor_masks: Sequence[int] | None = None) -> tuple[str, ...]:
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
    ir_txt, g_act = _emit_scalar_epilogue_f32(gate_val, EpilogueSpec(act="silu" if act_kind == "swiglu" else "gelu"), pfx=em.ssa(f"{pfx}_g")[1:])
    em.emit_block(ir_txt)
    return em.f32_mul(g_act, up_val, f"{pfx}_glu")


def _emit_wg_sum_f32(em: _AirFuncEmitter, acc: str, nsg: int, sm_sym: str, pfx: str = "wgs") -> str:
    """Reduce an FP32 accumulator across 1 or ``nsg`` SIMD groups."""
    sg_sum = em.air_f32("simd_sum", acc, attr="#15", pfx=f"{pfx}_sg")
    if nsg <= 1:
        return sg_sum
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), lambda: em.tg_store_f32(sm_sym, nsg, em.zext32("%sg", f"{pfx}_sg64"), sg_sum, f"{pfx}_st"), pfx=f"{pfx}_s")
    em.barrier()
    lt = em.i32_cmp("ult", "%lane", nsg, f"{pfx}_lt")
    raw = em.tg_load_f32(sm_sym, nsg, em.zext32(em.i32_sel(lt, "%lane", 0, f"{pfx}_li"), f"{pfx}_l64"), f"{pfx}_ld")
    return em.air_f32("simd_sum", em.f32_sel(lt, raw, _F32_ZERO, f"{pfx}_mv"), attr="#15", pfx=f"{pfx}_tot")


# ---------------------------------------------------------------------------
# 5. Recursive Program Lowerers by Algebraic Class (C0, C1, C2)
# ---------------------------------------------------------------------------


def _lut_preload_budget(tile_plan: ParetoTilePlan | None) -> int:
    return int(tile_plan.lut_sram_bytes) if (tile_plan is not None and int(tile_plan.lut_sram_bytes) > 0) else _AIR_TG_LUT_BUDGET_BYTES


def _reject_unused_codecs(branch: str, *, weight_codec: Any = None, kv_codec: Any = None) -> None:
    if weight_codec is not None:
        raise ValueError(f"AIR lowering branch {branch!r} does not support weight_codec; refusing to silently drop it")
    if kv_codec is not None:
        raise ValueError(f"AIR lowering branch {branch!r} does not support kv_codec; refusing to silently drop it")


def _resolve_air_cap_for_lowering(cap: AirCapability | None, node: NodeArch | None) -> AirCapability:
    if cap is not None:
        return cap
    if node is not None:
        return air_capability_for_node(node)
    raise ValueError("AIR lowering requires an explicit AirCapability (cap=) or NodeArch (node=) operand; refusing host probing")


def _extract_attn_contracts(prog: TileMonoidProgram, label: str) -> tuple[ContractNode, ContractNode, MapCoordNode | None]:
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"{label} program {prog.name!r} requires QK and PV ContractNodes")
    return contracts[0], contracts[1], (maps[0] if maps else None)


def _lower_c0_contract_codec_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, weight_micro: CodecMicroProgram, *, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    if K <= 0 or (K % 64) != 0:
        raise ValueError(f"Codec-fused ContractNode requires K > 0 and K % 64 == 0, got K={K}")
    n_blocks, a_atom, o_atom = K // 64, cn.lhs.primary_atom, _out_atom(prog)
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)
    (sa_b, sa_m, sa_k), _ = _resolve_ab_strides(prog, cn, M, N, K)
    o_st = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)

    dyn_args = _c0_epilogue_dyn_args([("buf_r", a_dty, "A"), *_codec_air_dyn_args(weight_micro, "W_"), ("buf_w", o_dty, "O")], plan, o_dty, [("lane", "", "lane"), ("group_u3", "", "group")])
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("n_idx", N), ("b_idx", B)), do_pfx="do_elem")
    a_base = em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab")
    w_row_blk_base = em.linear_offset_i64([("%b_idx", N * n_blocks), ("%n_idx", n_blocks)], "wbb")
    lane2 = em.i32_shl("%lane", 1, "lane2")
    lane2_1 = em.i32_or(lane2, 1, "lane2_1")
    tg_lut = _preload_codec_lut_to_tg(em, weight_micro, "W_", max_bytes=_lut_preload_budget(tile_plan), pfx="wlut")
    val = _emit_c0_epilogue_for_col(em, _emit_codec_dot_loop(em, "%A", a_base, sa_k, a_atom, weight_micro, "W_", w_row_blk_base, n_blocks, lane2, lane2_1, "wcd", tg_lut_ptrs=tg_lut), maps, plan, "%n_idx", o_st, o_atom, "ep")
    so_b, so_m, so_n = o_st
    em.emit_if(em.i32_cmp("eq", "%lane", 0, "isl0"), lambda: em.store_elem_f32("%O", em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n_idx", so_n)], "o0"), val, o_atom, "sto"), pfx="st0", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c0_multi_stratum_contract_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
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
    a_off, o_off = _layout_offset_elems(cn.lhs.layout), _layout_offset_elems(prog.epilogue.out_type.layout if prog.epilogue.out_type else None)

    base_args: list[tuple[str, str, str]] = [("buf_r", a_dty, "A")]
    stratum_bufs: list[dict[str, Any]] = []
    for si, st in enumerate(strata):
        col_ext, atom, sg = int(st.col_extent), st.atom, int(st.scale_group)
        info: dict[str, Any] = {"idx": si, "col_start": int(st.col_start), "col_ext": col_ext, "atom": atom, "data_arg": "", "scale_arg": None, "n_groups": 0, "eff_sg": 0}
        if atom in (TensorAtom.BF16, TensorAtom.FP32):
            info["data_arg"] = f"B_S{si}"
            base_args.append(("buf_r", _atom_llvm_ty(atom)[1], info["data_arg"]))
        elif atom in (TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM, TensorAtom.INT8_SYM, TensorAtom.FP8_E4M3):
            if atom in (TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM) and (col_ext % 2) != 0:
                raise ValueError(f"Packed 4-bit stratum {si} requires even col_extent, got {col_ext}")
            info["data_arg"] = f"B_S{si}_DATA"
            base_args.append(("buf_r", "u8", info["data_arg"]))
            if sg != 0:
                eff_sg = col_ext if sg < 0 else sg
                info.update({"eff_sg": eff_sg, "n_groups": 1 if sg < 0 else (col_ext + eff_sg - 1) // eff_sg, "scale_arg": f"B_S{si}_SCALE"})
                base_args.append(("buf_r", "float", info["scale_arg"]))
        else:
            raise ValueError(f"Unsupported multi-stratum atom: {atom!r}")
        stratum_bufs.append(info)

    base_args.append(("buf_w", o_dty, "O"))
    dyn_args = _c0_epilogue_dyn_args(base_args, plan, o_dty, [("lane", "", "lane"), ("group_u3", "", "group")])
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("n_blk", None), ("b_idx", B)), do_pfx="do_row")
    a_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab"), a_off, "ab_off")

    def _ld_a(k_i32: str, pfx: str) -> str:
        return em.load_elem_f32("%A", em.i64_offset(a_base, k_i32, sa_k, f"{pfx}_a"), a_atom, f"{pfx}_al")

    def _ld_sc(scale_arg: str, s_base: str, n_groups: int, eff_sg: int, col_i32: str, pfx: str) -> str:
        if n_groups == 1:
            sc_idx = s_base
        else:
            g_i32 = em.i32_lshr(col_i32, eff_sg.bit_length() - 1, f"{pfx}_g") if (eff_sg & (eff_sg - 1)) == 0 else em.op(f"{pfx}_g", f"udiv i32 {col_i32}, {eff_sg}")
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
                data_buf, scale_arg, n_groups, eff_sg, spfx = f"%{info['data_arg']}", info["scale_arg"], info["n_groups"], info["eff_sg"], f"{pfx}_s{info['idx']}"
                s_base = em.linear_offset_i64([("%b_idx", N * n_groups), (n_var, n_groups)], f"{spfx}_sb") if scale_arg is not None else None
                if atom in (TensorAtom.BF16, TensorAtom.FP32):
                    b_base = em.linear_offset_i64([("%b_idx", N * col_ext), (n_var, col_ext)], f"{spfx}_bb")
                    def _step_fp(j: str, c: tuple[str, ...]) -> tuple[str]:
                        kv = j if col_start == 0 else em.i32_add(j, col_start, f"{spfx}_kg")
                        return (em.f32_fma(c[0], _ld_a(kv, f"{spfx}_al"), em.load_elem_f32(data_buf, em.i64_offset(b_base, j, 1, f"{spfx}_b"), atom, f"{spfx}_bl"), f"{spfx}_f"),)
                    (acc_cur,) = em.emit_for_loop(0, col_ext, 1, _step_fp, carried=(("acc", "float", acc_cur),), pfx=spfx)
                elif atom in (TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM):
                    n_bytes = col_ext // 2
                    d_base = em.linear_offset_i64([("%b_idx", N * n_bytes), (n_var, n_bytes)], f"{spfx}_db")
                    def _step_4b(bi: str, c: tuple[str, ...]) -> tuple[str]:
                        u32 = em.op(f"{spfx}_u32", f"zext i8 {em.load_g_u8(data_buf, em.i64_offset(d_base, bi, 1, f'{spfx}_d'), f'{spfx}_rb')} to i32")
                        lo, hi = em.i32_and(u32, 15, f"{spfx}_lo"), em.i32_lshr(u32, 4, f"{spfx}_hi")
                        if atom == TensorAtom.NVFP4_E2M1:
                            w0, w1 = _emit_e2m1_decode_f32(em, lo, f"{spfx}_w0"), _emit_e2m1_decode_f32(em, hi, f"{spfx}_w1")
                        else:
                            sh0 = em.i32_shl(lo, 28, f"{spfx}_sh0", flags="")
                            sh1 = em.i32_shl(hi, 28, f"{spfx}_sh1", flags="")
                            w0 = em.op(f"{spfx}_w0", f"sitofp i32 {em.op(f'{spfx}_sx0', f'ashr i32 {sh0}, 28')} to float")
                            w1 = em.op(f"{spfx}_w1", f"sitofp i32 {em.op(f'{spfx}_sx1', f'ashr i32 {sh1}, 28')} to float")
                        kl0 = em.i32_shl(bi, 1, f"{spfx}_kl0")
                        if scale_arg is not None and s_base is not None:
                            sc_v = _ld_sc(scale_arg, s_base, n_groups, eff_sg, kl0, spfx)
                            w0, w1 = em.f32_mul(w0, sc_v, f"{spfx}_w0s"), em.f32_mul(w1, sc_v, f"{spfx}_w1s")
                        kg0 = kl0 if col_start == 0 else em.i32_add(kl0, col_start, f"{spfx}_kg0")
                        return (em.f32_fma(em.f32_fma(c[0], _ld_a(kg0, f"{spfx}_a0"), w0, f"{spfx}_f0"), _ld_a(em.i32_add(kg0, 1, f"{spfx}_kg1"), f"{spfx}_a1"), w1, f"{spfx}_f1"),)
                    (acc_cur,) = em.emit_for_loop(0, n_bytes, 1, _step_4b, carried=(("acc", "float", acc_cur),), pfx=spfx)
                else:
                    d_base = em.linear_offset_i64([("%b_idx", N * col_ext), (n_var, col_ext)], f"{spfx}_db")
                    def _step_8b(j: str, c: tuple[str, ...]) -> tuple[str]:
                        raw = em.load_g_u8(data_buf, em.i64_offset(d_base, j, 1, f"{spfx}_d"), f"{spfx}_rb")
                        wv = em.op(f"{spfx}_wv", f"sitofp i8 {raw} to float") if atom == TensorAtom.INT8_SYM else _emit_e4m3_decode_f32(em, em.op(f"{spfx}_u32", f"zext i8 {raw} to i32"), f"{spfx}_fp8")
                        if scale_arg is not None and s_base is not None:
                            wv = em.f32_mul(wv, _ld_sc(scale_arg, s_base, n_groups, eff_sg, j, spfx), f"{spfx}_wvs")
                        return (em.f32_fma(c[0], _ld_a(j if col_start == 0 else em.i32_add(j, col_start, f"{spfx}_kg"), f"{spfx}_al"), wv, f"{spfx}_f"),)
                    (acc_cur,) = em.emit_for_loop(0, col_ext, 1, _step_8b, carried=(("acc", "float", acc_cur),), pfx=spfx)
            return _emit_c0_epilogue_for_col(em, acc_cur, maps, plan, n_var, o_st, o_atom, f"{pfx}_ep")
        return em.emit_if_val(n_ok, _body, _F32_ZERO, pfx=pfx), n_ok

    so_b, so_m, so_n = o_st
    _emit_c0_col_dispatch_and_store(
        em, plan, _compute_one_col,
        lambda nv, vf, pf: em.store_elem_f32("%O", em.i64_add_const(em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (nv, so_n)], f"{pf}_oi"), o_off, f"{pf}_oa"), vf, o_atom, f"{pf}_st", coherent=plan.direct_ring_publish),
        ret_blk,
    )
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c0_contract_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, weight_micro: CodecMicroProgram | None = None, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    if weight_micro is not None:
        return _lower_c0_contract_codec_kernel(prog, kernel_name, plan, weight_micro, tile_plan=tile_plan)
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    if cn.rhs.is_multi_stratum or cn.rhs.primary_atom not in (TensorAtom.BF16, TensorAtom.FP32):
        return _lower_c0_multi_stratum_contract_kernel(prog, kernel_name, plan)

    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    a_atom, b_atom, o_atom = cn.lhs.primary_atom, cn.rhs.primary_atom, _out_atom(prog)
    (sa_b, sa_m, sa_k), (sb_b, sb_n, sb_k) = _resolve_ab_strides(prog, cn, M, N, K)
    o_st = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)
    a_off, b_off = _layout_offset_elems(cn.lhs.layout), _layout_offset_elems(cn.rhs.layout)
    o_off = _layout_offset_elems(prog.epilogue.out_type.layout if prog.epilogue.out_type else None)

    o_dty = _atom_llvm_ty(o_atom)[1]
    dyn_args = _c0_epilogue_dyn_args([("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), ("buf_w", o_dty, "O")], plan, o_dty, [("lane", "", "lane"), ("group_u3", "", "group")])
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("n_blk", None), ("b_idx", B)), do_pfx="do_row")
    a_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab"), a_off, "ab_off")

    def _compute_one_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.i32_cmp("ult", n_var, N, f"{pfx}_nok")
        def _body() -> str:
            b_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sb_b), (n_var, sb_n)], f"{pfx}_bb"), b_off, f"{pfx}_bbo")
            return _emit_c0_epilogue_for_col(em, _emit_contract_dot_f32(em, "%A", a_base, sa_k, a_atom, "%B", b_base, sb_k, b_atom, K, pfx=f"{pfx}_dot"), maps, plan, n_var, o_st, o_atom, f"{pfx}_ep")
        return em.emit_if_val(n_ok, _body, _F32_ZERO, pfx=pfx), n_ok

    so_b, so_m, so_n = o_st
    _emit_c0_col_dispatch_and_store(
        em, plan, _compute_one_col,
        lambda nv, vf, pf: em.store_elem_f32("%O", em.i64_add_const(em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (nv, so_n)], f"{pf}_oi"), o_off, f"{pf}_oa"), vf, o_atom, f"{pf}_st", coherent=plan.direct_ring_publish),
        ret_blk,
    )
    return em.finish_kernel(dyn_args, ret_blk)


def _emit_c1_lse_fold_and_store(
    em: _AirFuncEmitter, j_start: str, j_end: str | int, elem_fn: Callable[[str], tuple[str, str]], out_buf: str, out_idx64: str, ret_blk: str, pfx: str = "lse",
) -> None:
    def _step(j_phi: str, c: tuple[str, ...]) -> tuple[str, str]:
        elem, guard_ok = elem_fn(j_phi)
        valid = _emit_lse_valid_i1(em, elem, guard_ok, f"{pfx}_ev")
        return _emit_c1_lse_combine(em, c[0], c[1], em.f32_sel(valid, elem, _NEG_SENTINEL_F32, f"{pfx}_lm"), em.f32_sel(valid, _F32_ONE, _F32_ZERO, f"{pfx}_ll"), f"{pfx}_st")
    m_acc, l_acc = em.emit_for_loop(j_start, j_end, 32, _step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx=pfx)
    fin_m, fin_l = _emit_c1_simd_butterfly_reduce(em, "online_lse", (m_acc, l_acc), f"{pfx}_bf")
    _emit_lse_lane0_store(em, out_buf, lambda: out_idx64, fin_m, fin_l, ret_blk, pfx=f"{pfx}_out")


def _emit_lse_leaf_from_fold(em: _AirFuncEmitter, j_phi: str, contracts: Sequence[ContractNode], maps: Sequence[MapCoordNode], base: str, x_atom: TensorAtom, pfx: str) -> tuple[str, str]:
    if contracts:
        cn = contracts[0]
        elem = _emit_contract_dot_f32(em, "%H", base, 1, cn.lhs.primary_atom, "%W", em.linear_offset_i64([(j_phi, int(cn.k))], f"{pfx}_wb"), 1, cn.rhs.primary_atom, int(cn.k), pfx=f"{pfx}_dot")
    else:
        elem = em.load_elem_f32("%X", em.i64_offset(base, j_phi, 1, f"{pfx}_x"), x_atom, f"{pfx}_xl")
    guard_ok = "true"
    for mi, mnode in enumerate(maps):
        guard_ok = em.i1_and(guard_ok, _emit_affine_guard_i1(em, mnode.guard, "%m_idx", j_phi, f"{pfx}_mg{mi}"), f"{pfx}_ga{mi}")
        if mnode.expr_kind in ("softcap", "score_mod", "act"):
            elem = _emit_map_coord_value_f32(em, mnode, elem, f"{pfx}_mc{mi}")
    return elem, guard_ok


def _lse_args_and_base(
    em: _AirFuncEmitter, prog: TileMonoidProgram, contracts: Sequence[ContractNode], M: int, dom_n: int, out_name: str, gdim: int,
) -> tuple[tuple[tuple[str, str, str], ...], TensorAtom, str]:
    if contracts:
        cn = contracts[0]
        dyn_c: tuple[tuple[str, str, str], ...] = (("buf_r", _atom_llvm_ty(cn.lhs.primary_atom)[1], "H"), ("buf_r", _atom_llvm_ty(cn.rhs.primary_atom)[1], "W"), ("buf_w", "float", out_name), ("lane", "", "lane"), (f"group_u{gdim}", "", "group"))
        return dyn_c, TensorAtom.FP32, em.linear_offset_i64([("%b_idx", M * int(cn.k)), ("%m_idx", int(cn.k))], "hb")
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
    dyn_x: tuple[tuple[str, str, str], ...] = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", "float", out_name), ("lane", "", "lane"), (f"group_u{gdim}", "", "group"))
    return dyn_x, x_atom, em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")


def _lower_c1_row_reduce_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    combine_kind = prog.monoid.combine_kind
    contracts, maps = _find_nodes(prog.fold)
    B, M, dom_n = int(prog.batch), int(prog.m), int(prog.fold.domain_extent)
    em = _AirFuncEmitter(kernel_name)

    if combine_kind == "online_lse":
        ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
        dyn_args, x_atom, base = _lse_args_and_base(em, prog, contracts, M, dom_n, "LSE", 2)
        row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
        _emit_c1_lse_fold_and_store(em, "%lane", dom_n, lambda j: _emit_lse_leaf_from_fold(em, j, contracts, maps, base, x_atom, "lse"), "%LSE", row_flat, ret_blk, "lse")
        return em.finish_kernel(dyn_args, ret_blk)

    if combine_kind != "welford":
        raise ValueError(f"Unsupported C1 row-reduce combine_kind: {combine_kind!r}")
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    dyn_args = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y"), ("buf_w", "float", "MEAN"), ("buf_w", "float", "VAR"), ("lane", "", "lane"), ("group_u2", "", "group"))
    ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
    row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
    x_base = em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")

    def _wlf_step(j: str, c: tuple[str, ...]) -> tuple[str, str, str]:
        elem, guard_ok = _emit_lse_leaf_from_fold(em, j, (), maps, x_base, x_atom, "wlf")
        lc = _F32_ONE if guard_ok == "true" else em.f32_sel(guard_ok, _F32_ONE, _F32_ZERO, "lc")
        lmu = elem if guard_ok == "true" else em.f32_sel(guard_ok, elem, _F32_ZERO, "lmu")
        return _emit_c1_welford_combine(em, c[0], c[1], c[2], lc, lmu, _F32_ZERO, "wlf_s")

    c_acc, mu_acc, m2_acc = em.emit_for_loop("%lane", dom_n, 32, _wlf_step, carried=(("c", "float", _F32_ZERO), ("mu", "float", _F32_ZERO), ("m2", "float", _F32_ZERO)), pfx="wlf")
    fin_c, fin_mu, fin_m2 = _emit_c1_simd_butterfly_reduce(em, "welford", (c_acc, mu_acc, m2_acc), "wlf_bf")
    var_f = em.f32_div(fin_m2, em.air_fmax(fin_c, _F32_ONE, "csafe"), "var")
    eps = float(dict(prog.metadata).get("eps", dict(prog.epilogue.params).get("eps", 1e-5)))
    inv_std = em.air_f32("fast_rsqrt", em.f32_add(var_f, _f32_llvm_hex(eps), "veps"), pfx="istd")

    def _store_mv() -> None:
        em.store_elem_f32("%MEAN", row_flat, fin_mu, TensorAtom.FP32, "stmu")
        em.store_elem_f32("%VAR", row_flat, var_f, TensorAtom.FP32, "stvr")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, "isl0"), _store_mv, pfx="stmv")

    def _norm_step(k2: str, _: tuple[str, ...]) -> None:
        xi2 = em.i64_offset(x_base, k2, 1, "xi2")
        normv = em.f32_mul(em.f32_sub(em.load_elem_f32("%X", xi2, x_atom, "x2"), fin_mu, "cent"), inv_std, "nv")
        em.store_elem_f32("%Y", xi2, _emit_fused_epilogue_f32(em, normv, plan, pfx="wep"), o_atom, "sty")
    em.emit_for_loop("%lane", dom_n, 32, _norm_step, pfx="p2", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _emit_softmax_finalize(
    em: _AirFuncEmitter, m_fin: str, l_fin: str, o_buf: str, o_base: str, o_atom: TensorAtom, d_v: int,
    save_lse: bool, lse_buf: str, lse_idx_fn: Callable[[], str], ret_blk: str, plan: CanonicalEpiloguePlan | None,
    *, o_slots: Sequence[str] | None = None, o_slots_ab: tuple[Sequence[str], Sequence[str], int, str, str] | None = None, pfx: str = "ost",
) -> None:
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, f"{pfx}_inv")
    if o_slots_ab is not None:
        sa, sb, dvb, l2, l21 = o_slots_ab
        _emit_codec_o_slots_store(em, sa, sb, o_base, o_atom, inv_l, dvb, l2, l21, plan, pfx, o_buf=o_buf)
    elif o_slots is not None:
        _emit_o_slots_store(em, o_slots, o_base, o_buf, o_atom, inv_l, d_v, plan, pfx)
    if save_lse:
        _emit_lse_lane0_store(em, lse_buf, lse_idx_fn, m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx=f"{pfx}_lse")
    else:
        em.br(ret_blk)


def _emit_c1_online_softmax_streaming(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan | None, *,
    kv_micro: CodecMicroProgram | None = None, is_split_stage1: bool = False, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    """Unified streaming ``C1_ONLINE_SOFTMAX`` lowerer (raw or ``CodecMicroIR`` KV, full or Split-KV Stage 1)."""
    qk_node, pv_node, score_map = _extract_attn_contracts(prog, "online_softmax")
    meta = dict(prog.metadata)
    B, Q_len, KV_len, D_k, D_v = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k), int(pv_node.n)
    if kv_micro is not None and (D_k <= 0 or (D_k % 64) != 0 or D_v <= 0 or (D_v % 64) != 0):
        raise ValueError(f"Codec-fused online_softmax requires D_k and D_v multiples of 64, got D_k={D_k}, D_v={D_v}")
    dk_blocks, dv_blocks = (D_k // 64, D_v // 64) if kv_micro is not None else (0, 0)
    q_atom, k_atom, v_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom
    o_atom = TensorAtom.FP32 if is_split_stage1 else _out_atom(prog)
    save_lse = True if is_split_stage1 else _save_lse_flag(prog)

    em = _AirFuncEmitter(kernel_name)
    kv_args = ([*_codec_air_dyn_args(kv_micro, "K_"), *_codec_air_dyn_args(kv_micro, "V_")] if kv_micro is not None
               else [("buf_r", _atom_llvm_ty(k_atom)[1], "K"), ("buf_r", _atom_llvm_ty(v_atom)[1], "V")])
    if is_split_stage1:
        splits = max(1, int(meta.get("split_factor", prog.selected_plan.split_factor if prog.selected_plan is not None else prog.fold.split_factor)))
        chunk = max(1, int(meta.get("split_chunk", math.ceil(KV_len / splits))))
        dyn_args: tuple[tuple[str, str, str], ...] = (("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), *kv_args, ("buf_w", "float", "PARTIAL_O"), ("buf_w", "float", "PARTIAL_LSE"), ("lane", "", "lane"), ("group_u3", "", "group"))
        ret_blk = em.extract_group_and_guard(3, (("q_idx", Q_len), ("s_idx", splits), ("b_idx", B)), do_pfx="do_q")
        k_start: str | int
        k_end: str | int
        k_start, k_end = _emit_split_chunk_bounds(em, "%s_idx", chunk, KV_len, "k")
        o_buf, lse_buf = "%PARTIAL_O", "%PARTIAL_LSE"
        o_base = em.linear_offset_i64([("%b_idx", splits * Q_len * D_v), ("%s_idx", Q_len * D_v), ("%q_idx", D_v)], "pob")
        lse_idx_fn: Callable[[], str] = lambda: em.linear_offset_i64([("%b_idx", splits * Q_len), ("%s_idx", Q_len), ("%q_idx", 1)], "pli")
    else:
        dyn_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), *kv_args, ("buf_w", _atom_llvm_ty(o_atom)[1], "O")]
        if save_lse:
            dyn_l.append(("buf_w", "float", "LSE"))
        dyn_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
        dyn_args = tuple(dyn_l)
        ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")
        k_start, k_end, o_buf, lse_buf = 0, KV_len, "%O", "%LSE"
        o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")
        lse_idx_fn = lambda: em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei")

    q_base = em.linear_offset_i64([("%b_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    if kv_micro is not None:
        k_b_base = em.linear_offset_i64([("%b_idx", KV_len * dk_blocks)], "kbb")
        v_b_base = em.linear_offset_i64([("%b_idx", KV_len * dv_blocks)], "vbb")
        lane2 = em.i32_shl("%lane", 1, "lane2")
        lane2_1 = em.i32_or(lane2, 1, "lane2_1")
        o_slots_a, o_slots_b = em.alloc_f32_slots(dv_blocks, "oa_reg"), em.alloc_f32_slots(dv_blocks, "ob_reg")
        lut_b = _lut_preload_budget(tile_plan)
        k_tg_lut, v_tg_lut = _preload_codec_lut_to_tg(em, kv_micro, "K_", max_bytes=lut_b, pfx="klut"), _preload_codec_lut_to_tg(em, kv_micro, "V_", max_bytes=lut_b, pfx="vlut")
        o_slots: list[str] = []
    else:
        k_b_base, v_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_k)], "kb"), em.linear_offset_i64([("%b_idx", KV_len * D_v)], "vb")
        lane2 = lane2_1 = ""
        o_slots_a, o_slots_b, k_tg_lut, v_tg_lut = [], [], None, None
        o_slots = em.alloc_f32_slots((D_v + 31) // 32, "o_reg")

    def _kv_step(k_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        guard_ok = _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "attn_g") if score_map else "true"
        def _do_kv() -> tuple[str, str]:
            if kv_micro is not None:
                score = _emit_codec_qk_dot(em, q_base, q_atom, kv_micro, em.i64_offset(k_b_base, k_phi, dk_blocks, "krb"), dk_blocks, lane2, lane2_1, "cqk", tg_lut_ptrs=k_tg_lut)
            else:
                score = _emit_contract_dot_f32(em, "%Q", q_base, 1, q_atom, "%K", em.i64_offset(k_b_base, k_phi, D_k, "kr"), 1, k_atom, D_k, cooperative_simd=True, pfx="qk")
            if score_map is not None:
                score = _emit_map_coord_value_f32(em, score_map, score, "smod")
            m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, m_cur, l_cur, score, "sm")
            if kv_micro is not None:
                _emit_codec_pv_accum(em, kv_micro, em.i64_offset(v_b_base, k_phi, dv_blocks, "vrb"), dv_blocks, o_slots_a, o_slots_b, alpha, p_val, "cpv", tg_lut_ptrs=v_tg_lut)
            else:
                _emit_pv_strided_accum(em, "%V", em.i64_offset(v_b_base, k_phi, D_v, "vr"), v_atom, D_v, o_slots, alpha, p_val, "pv")
            return m_new, l_new
        res = em.emit_if_vals(guard_ok, _do_kv, (("float", m_cur), ("float", l_cur)), pfx="kvg")
        return res[0], res[1]

    m_fin, l_fin = em.emit_for_loop(k_start, k_end, 1, _kv_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="kv")
    _emit_softmax_finalize(
        em, m_fin, l_fin, o_buf, o_base, o_atom, D_v, save_lse, lse_buf, lse_idx_fn, ret_blk,
        None if is_split_stage1 else plan,
        o_slots=None if kv_micro is not None else o_slots,
        o_slots_ab=(o_slots_a, o_slots_b, dv_blocks, lane2, lane2_1) if kv_micro is not None else None,
        pfx="ost",
    )
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c1_online_softmax_dual_view_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    """Lower Gemma-4 ``DualViewPayloadMorphism`` FlashAttention over ONE shared pool ``U``."""
    dv = prog.dual_view_kv
    if dv is None:
        raise ValueError(f"Dual-view lowerer requires prog.dual_view_kv, got None on {prog.name!r}")
    qk_node, pv_node, score_map = _extract_attn_contracts(prog, "Dual-view online_softmax")
    B, Q_len, KV_len, D = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k)
    if D != int(pv_node.n) or (D % 2) != 0:
        raise ValueError(f"Dual-view attention requires even D_k == D_v, got D_k={D}, D_v={pv_node.n}")
    half_d, save_lse, n_pair_iters = D // 2, _save_lse_flag(prog), (D // 2 + 31) // 32

    q_atom, u_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, _out_atom(prog)
    wk_atom = prog.inputs[2].primary_atom if (dv.apply_k_norm and len(prog.inputs) >= 3) else TensorAtom.FP32
    dyn_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), ("buf_r", _atom_llvm_ty(u_atom)[1], "U")]
    if dv.apply_k_norm:
        dyn_l.append(("buf_r", _atom_llvm_ty(wk_atom)[1], "W_K"))
    dyn_l.append(("buf_w", _atom_llvm_ty(o_atom)[1], "O"))
    if save_lse:
        dyn_l.append(("buf_w", "float", "LSE"))
    dyn_args = tuple(dyn_l + [("lane", "", "lane"), ("group_u2", "", "group")])

    sram_u_layout: LayoutMorphism | None = None
    for sname, lm in prog.sram_layouts:
        if sname in (f"s_{dv.shared_pool_name}", "s_U", "s_K", "s_V"):
            span = 1 << (lm.swizzle_base + lm.swizzle_bits)
            if lm.swizzle_bits > 0 and lm.swizzle_base >= 2 and lm.swizzle_shift >= (lm.swizzle_base + lm.swizzle_bits) and ((D * 4) % span) == 0:
                sram_u_layout = replace(lm, elem_bytes=4)
                break
    if sram_u_layout is None and tile_plan is not None and int(tile_plan.swizzle_bits) > 0:
        sb, base, shift = int(tile_plan.swizzle_bits), int(tile_plan.swizzle_base), int(tile_plan.swizzle_shift)
        if base >= 2 and shift >= (base + sb) and ((D * 4) % (1 << (base + sb))) == 0:
            sram_u_layout = LayoutMorphism((D,), (1,), 4, swizzle_bits=sb, swizzle_base=base, swizzle_shift=shift)

    em = _AirFuncEmitter(kernel_name)
    tg_u_sym = em.add_tg_array("dv_u", D, "float") if sram_u_layout is not None else None
    ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")
    q_base, u_b_base, o_base = em.linear_offset_i64([("%b_idx", Q_len * D), ("%q_idx", D)], "qb"), em.linear_offset_i64([("%b_idx", KV_len * D)], "ub"), em.linear_offset_i64([("%b_idx", Q_len * D), ("%q_idx", D)], "ob")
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
            for pi in range(n_pair_iters):
                p_var = "%lane" if pi == 0 else em.i32_add("%lane", pi * 32, f"p_{pi}")
                p_ok = em.i32_cmp("ult", p_var, half_d, f"pok_{pi}")
                d0_v, d1_v = _pair_dims(p_var, f"pd{pi}")
                def _ld_u(d0: str = d0_v, d1: str = d1_v, i: int = pi) -> tuple[str, str]:
                    u0, u1 = em.load_elem_f32("%U", em.i64_offset(u_row, d0, 1, f"ui0_{i}"), u_atom, f"u0_{i}"), em.load_elem_f32("%U", em.i64_offset(u_row, d1, 1, f"ui1_{i}"), u_atom, f"u1_{i}")
                    if tg_u_sym is not None and sram_u_layout is not None:
                        s0, s1 = em.zext32(_emit_layout_swizzle_elem_offset(em, sram_u_layout, d0, f"swu0_{i}"), f"sw0_{i}"), em.zext32(_emit_layout_swizzle_elem_offset(em, sram_u_layout, d1, f"swu1_{i}"), f"sw1_{i}")
                        em.tg_store_f32(tg_u_sym, D, s0, u0, f"tus0_{i}"); em.tg_store_f32(tg_u_sym, D, s1, u1, f"tus1_{i}")
                        u0, u1 = em.tg_load_f32(tg_u_sym, D, s0, f"tul0_{i}"), em.tg_load_f32(tg_u_sym, D, s1, f"tul1_{i}")
                    return u0, u1
                u0_v, u1_v = em.emit_if_vals(p_ok, _ld_u, (("float", _F32_ZERO), ("float", _F32_ZERO)), pfx=f"lu{pi}")
                pairs.append((p_var, p_ok, d0_v, d1_v, u0_v, u1_v))
                if dv.apply_k_norm:
                    sqp = em.f32_add(em.f32_mul(u0_v, u0_v, f"sq0_{pi}"), em.f32_mul(u1_v, u1_v, f"sq1_{pi}"), f"sqp_{pi}")
                    sq_acc = sqp if sq_acc == _F32_ZERO else em.f32_add(sq_acc, sqp, f"sqn_{pi}")

            inv_rms = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(em.air_f32("simd_sum", sq_acc, attr="#15", pfx="rsq"), _f32_llvm_hex(1.0 / float(D)), "msq"), _f32_llvm_hex(float(dv.norm_eps)), "meps"), pfx="irms") if dv.apply_k_norm else None
            k_pos_f = em.op("kpos_f", f"uitofp i32 {k_phi} to float") if dv.apply_k_rope else None
            dot_acc = _F32_ZERO
            for pi, (p_var, p_ok, d0_v, d1_v, u0_v, u1_v) in enumerate(pairs):
                def _dot_pair(pv: str = p_var, d0: str = d0_v, d1: str = d1_v, u0: str = u0_v, u1: str = u1_v, i: int = pi) -> str:
                    d0_64, d1_64, k0, k1 = em.zext32(d0, f"kd0_{i}"), em.zext32(d1, f"kd1_{i}"), u0, u1
                    if dv.apply_k_norm and inv_rms is not None:
                        k0 = em.f32_mul(em.f32_mul(k0, inv_rms, f"kn0_{i}"), em.load_elem_f32("%W_K", d0_64, wk_atom, f"wk0_{i}"), f"kw0_{i}")
                        k1 = em.f32_mul(em.f32_mul(k1, inv_rms, f"kn1_{i}"), em.load_elem_f32("%W_K", d1_64, wk_atom, f"wk1_{i}"), f"kw1_{i}")
                    if dv.apply_k_rope and k_pos_f is not None:
                        ang = em.f32_mul(k_pos_f, em.air_f32("fast_exp2", em.f32_mul(em.op(f"pf_{i}", f"uitofp i32 {pv} to float"), neg_log2_theta_over_d, f"ea_{i}"), pfx=f"if_{i}"), f"ang_{i}")
                        cos_a, sin_a = _emit_fast_sincos_f32(em, em.f32_neg(ang, f"nang_{i}") if dv.rope_inverse else ang, f"rp{i}")
                        k0, k1 = em.f32_sub(em.f32_mul(k0, cos_a, f"k0c_{i}"), em.f32_mul(k1, sin_a, f"k1s_{i}"), f"rk0_{i}"), em.f32_add(em.f32_mul(k0, sin_a, f"k0s_{i}"), em.f32_mul(k1, cos_a, f"k1c_{i}"), f"rk1_{i}")
                    q0, q1 = em.load_elem_f32("%Q", em.i64_add(q_base, d0_64, f"qi0_{i}"), q_atom, f"q0_{i}"), em.load_elem_f32("%Q", em.i64_add(q_base, d1_64, f"qi1_{i}"), q_atom, f"q1_{i}")
                    return em.f32_add(em.f32_mul(q0, k0, f"dp0_{i}"), em.f32_mul(q1, k1, f"dp1_{i}"), f"dpp_{i}")
                dp_v = em.emit_if_val(p_ok, _dot_pair, _F32_ZERO, pfx=f"dvp{pi}")
                dot_acc = dp_v if dot_acc == _F32_ZERO else em.f32_add(dot_acc, dp_v, f"dn_{pi}")

            score = em.air_f32("simd_sum", dot_acc, attr="#15", pfx="qk_sc")
            if score_map is not None:
                score = _emit_map_coord_value_f32(em, score_map, score, "smod")
            m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, m_cur, l_cur, score, "sm")
            for pi, (_, _, _, _, u0_v, u1_v) in enumerate(pairs):
                _emit_slot_rescale_fma(em, o_slots_0[pi], alpha, p_val, u0_v, f"pv0_{pi}")
                _emit_slot_rescale_fma(em, o_slots_1[pi], alpha, p_val, u1_v, f"pv1_{pi}")
            return m_new, l_new
        res = em.emit_if_vals(guard_ok, _do_kv, (("float", m_cur), ("float", l_cur)), pfx="kvg")
        return res[0], res[1]

    m_fin, l_fin = em.emit_for_loop(0, KV_len, 1, _kv_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="kv")
    row_ok, l_safe, inv_l = _emit_online_softmax_inv_l(em, l_fin, "inv")
    for pi in range(n_pair_iters):
        p_var = "%lane" if pi == 0 else em.i32_add("%lane", pi * 32, f"op_{pi}")
        def _store_pair(pv: str = p_var, i: int = pi) -> None:
            sd0, sd1 = _pair_dims(pv, f"osd{i}")
            for slot, dv_var, tag in ((o_slots_0[i], sd0, f"0_{i}"), (o_slots_1[i], sd1, f"1_{i}")):
                on = _emit_fused_epilogue_f32(em, em.f32_mul(em.load_slot(slot, f"ov_{tag}"), inv_l, f"on_{tag}"), plan, pfx=f"oep{tag}")
                em.store_elem_f32("%O", em.i64_offset(o_base, dv_var, 1, f"oi_{tag}"), on, o_atom, f"sto{tag}")
        em.emit_if(em.i32_cmp("ult", p_var, half_d, f"opok_{pi}"), _store_pair, pfx=f"stop{pi}")
    if save_lse:
        _emit_lse_lane0_store(em, "%LSE", lambda: em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei"), m_fin, l_fin, ret_blk, row_ok=row_ok, l_safe=l_safe, pfx="stlse")
    else:
        em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c1_online_softmax_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, kv_micro: CodecMicroProgram | None = None, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    if kv_micro is not None and prog.dual_view_kv is not None:
        raise ValueError(f"online_softmax program {prog.name!r} cannot combine kv_codec with dual_view_kv in AIR SIMT lowering")
    if prog.dual_view_kv is not None:
        return _lower_c1_online_softmax_dual_view_kernel(prog, kernel_name, plan, tile_plan=tile_plan)
    return _emit_c1_online_softmax_streaming(prog, kernel_name, plan, kv_micro=kv_micro, is_split_stage1=False, tile_plan=tile_plan)


def _parse_affine_scan_spec(prog: TileMonoidProgram) -> tuple[int, int, int, bool, bool, bool, TensorAtom, TensorAtom, TensorAtom]:
    meta, ep_params = dict(prog.metadata), dict(prog.epilogue.params)
    _, maps = _find_nodes(prog.fold)
    map_params = dict(maps[0].params) if maps else {}
    B, L, D = int(prog.batch), int(prog.fold.domain_extent), int(prog.n)
    is_scalar = bool(prog.monoid.is_block_scalar_gain)
    is_rev = str(meta.get("scan_direction", ep_params.get("direction", map_params.get("direction", "forward")))) != "forward"
    inclusive = bool(meta.get("inclusive", ep_params.get("inclusive", True)))
    a_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.FP32
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else TensorAtom.BF16
    return B, L, D, is_scalar, is_rev, inclusive, a_atom, b_atom, _out_atom(prog, b_atom)


def _emit_affine_scan_load_a(
    em: _AirFuncEmitter, a_b_base: str, a_atom: TensorAtom, is_scalar: bool, is_rev: bool, L: int, D: int,
    t_v: str, d64_list: Sequence[str], pfx: str, *, zero_at_fwd_t0: bool = False,
) -> tuple[str, list[str]]:
    t64 = em.zext32(t_v, f"{pfx}_t64")
    if is_rev:
        is_last = em.i32_cmp("eq", t_v, L - 1, f"{pfx}_isf")
        is_zero: str | None = is_last
        a_t64 = em.zext32(em.i32_sel(is_last, L - 1, em.i32_add(t_v, 1, f"{pfx}_tp1"), f"{pfx}_at"), f"{pfx}_at64")
    else:
        is_zero = em.i32_cmp("eq", t_v, 0, f"{pfx}_isf") if zero_at_fwd_t0 else None
        a_t64 = t64
    if is_scalar:
        av = em.load_elem_f32("%A", em.i64_add(a_b_base, a_t64, f"{pfx}_ai"), a_atom, f"{pfx}_a")
        if is_zero is not None:
            av = em.f32_sel(is_zero, _F32_ZERO, av, f"{pfx}_av")
        return t64, [av] * len(d64_list)
    a_row = em.i64_add(a_b_base, em.i64_mul(a_t64, D, f"{pfx}_ao"), f"{pfx}_arb")
    avs = []
    for ci, d64 in enumerate(d64_list):
        av = em.load_elem_f32("%A", em.i64_add(a_row, d64, f"{pfx}_ai{ci}"), a_atom, f"{pfx}_a{ci}")
        avs.append(em.f32_sel(is_zero, _F32_ZERO, av, f"{pfx}_av{ci}") if is_zero is not None else av)
    return t64, avs


def _lower_c2_affine_scan_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    B, L, D, is_scalar, is_rev, inclusive, a_atom, b_atom, y_atom = _parse_affine_scan_spec(prog)
    dyn_args = (("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"), ("lane", "", "lane"), ("group_u2", "", "group"))
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("d_blk", None), ("b_idx", B)), do_pfx="do_b")
    a_b_base = em.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], "ab")
    b_b_base = em.linear_offset_i64([("%b_idx", L * D)], "bb")

    if plan.emit_fwht64:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %d_base = shl nuw i32 %d_blk, 6\n  %d0 = add nuw i32 %d_base, %lane2\n  %d1 = or i32 %d0, 1")
        ok0, ok1 = em.i32_cmp("ult", "%d0", D, "ok0"), em.i32_cmp("ult", "%d1", D, "ok1")
        d0_64, d1_64 = em.zext32(em.i32_sel(ok0, "%d0", 0, "d0c"), "d0_64"), em.zext32(em.i32_sel(ok1, "%d1", 0, "d1c"), "d1_64")

        def _fw_step(st_phi: str, c: tuple[str, ...]) -> tuple[str, str]:
            t_v = em.i32_sub(L - 1, st_phi, "fw_t") if is_rev else st_phi
            t64, (av0, av1) = _emit_affine_scan_load_a(em, a_b_base, a_atom, is_scalar, is_rev, L, D, t_v, (d0_64, d1_64), "fw")
            b_rb = em.i64_add(b_b_base, em.i64_mul(t64, D, "brow"), "brb")
            bi0, bi1 = em.i64_add(b_rb, d0_64, "bi0"), em.i64_add(b_rb, d1_64, "bi1")
            h0_n = em.f32_add(em.f32_mul(av0, c[0], "ah0"), em.f32_sel(ok0, em.load_elem_f32("%B", bi0, b_atom, "fb0"), _F32_ZERO, "b0m"), "h0n")
            h1_n = em.f32_add(em.f32_mul(av1, c[1], "ah1"), em.f32_sel(ok1, em.load_elem_f32("%B", bi1, b_atom, "fb1"), _F32_ZERO, "b1m"), "h1n")
            fw_ir, z0, z1 = _emit_fwht64_ssa(h0_n, h1_n, "%lane", "scan_fw", apply_sign=True)
            em.emit_block(fw_ir)
            em.emit_if(ok0, lambda: em.store_elem_f32("%Y", bi0, z0, y_atom, "fs0"), pfx="fst0")
            em.emit_if(ok1, lambda: em.store_elem_f32("%Y", bi1, z1, y_atom, "fs1"), pfx="fst1")
            return h0_n, h1_n
        em.emit_for_loop(0, L, 1, _fw_step, carried=(("h0", "float", _F32_ZERO), ("h1", "float", _F32_ZERO)), pfx="fw", done_lbl=ret_blk)
    else:
        em.emit("  %d_base = shl nuw i32 %d_blk, 5\n  %d_idx = add nuw i32 %d_base, %lane")
        def _do_lane() -> None:
            d64 = em.zext32("%d_idx", "sc_d64")
            def _sc_step(step_phi: str, c: tuple[str, ...]) -> tuple[str]:
                t_v = em.i32_sub(L - 1, step_phi, "sc_t") if is_rev else step_phi
                t64, (av,) = _emit_affine_scan_load_a(em, a_b_base, a_atom, is_scalar, is_rev, L, D, t_v, (d64,), "sc")
                bd_idx = em.i64_add(em.i64_add(b_b_base, em.i64_mul(t64, D, "bdo"), "bdb"), d64, "bdi")
                ah = em.f32_mul(av, c[0], "sc_ah")
                h_nxt = em.f32_add(ah, em.load_elem_f32("%B", bd_idx, b_atom, "sc_b"), "sc_hn")
                em.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em, h_nxt if inclusive else (ah if is_rev else c[0]), plan, pfx="sc_ep"), y_atom, "sc_st")
                return (h_nxt,)
            em.emit_for_loop(0, L, 1, _sc_step, carried=(("h", "float", _F32_ZERO),), pfx="sc")
        em.emit_if(em.i32_cmp("ult", "%d_idx", D, "sc_dok"), _do_lane, pfx="scl", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_c2_matrix_scan_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    meta = dict(prog.metadata)
    B, L, Dk, Dv = int(prog.batch), int(meta.get("seq_len", prog.fold.domain_extent)), int(meta.get("D_k", prog.m)), int(meta.get("D_v", prog.n))
    wy_rank, is_rev = int(meta.get("wy_rank", 0)), str(meta.get("scan_direction", "forward")) == "reverse"
    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, in_atom)
    in_dty, o_dty = _atom_llvm_ty(in_atom)[1], _atom_llvm_ty(o_atom)[1]

    em = _AirFuncEmitter(kernel_name)
    sm_s, sm_n = em.add_tg_array("ms_s", Dk, "float"), em.add_tg_array("ms_n", Dk, "float")
    sm_u = em.add_tg_array("ms_u", max(1, wy_rank), "float") if wy_rank > 0 else ""
    dyn_args = ((("buf_r", in_dty, "WY_W"), ("buf_r", in_dty, "WY_Y")) if wy_rank > 0 else (("buf_r", in_dty, "A_MAT"),)) + (("buf_r", in_dty, "B_IN"), ("buf_w", o_dty, "S_OUT"), ("lane", "", "lane"), ("group_u2", "", "group"))

    ret_blk = em.extract_group_and_guard(2, (("dv_idx", Dv), ("b_idx", B)), do_pfx="do_col")
    dv64 = em.zext32("%dv_idx", "dv64")
    s_b_base, t_mat_base = em.linear_offset_i64([("%b_idx", L * Dk * Dv)], "sb"), em.linear_offset_i64([("%b_idx", L * Dk * (wy_rank if wy_rank > 0 else Dk))], "tmb")
    em.emit_for_loop("%lane", Dk, 32, lambda zr, _: em.tg_store_f32(sm_s, Dk, em.zext32(zr, "zr64"), _F32_ZERO, "z"), pfx="z")
    em.barrier()

    def _row_finish(rr64: str, trans_v: str, s_t_base: str, pfx: str) -> None:
        b_ri = em.i64_add(em.i64_add(s_t_base, em.i64_mul(rr64, Dv, f"{pfx}_ro"), f"{pfx}_rb"), dv64, f"{pfx}_ri")
        s_new = em.f32_add(trans_v, em.load_elem_f32("%B_IN", b_ri, in_atom, f"{pfx}_bi"), f"{pfx}_sn")
        em.store_elem_f32("%S_OUT", b_ri, _emit_fused_epilogue_f32(em, s_new, plan, pfx=f"{pfx}_ep"), o_atom, f"{pfx}_so")
        em.tg_store_f32(sm_n, Dk, rr64, s_new, f"{pfx}_np")

    def _time_step(step: str, _: tuple[str, ...]) -> None:
        is_first = em.i32_cmp("eq", step, 0, "isfirst")
        t_cur = em.i32_sub(L - 1, step, "tcur") if is_rev else step
        a_t = em.i32_sel(is_first, L - 1, em.i32_add(t_cur, 1, "tp1"), "at") if is_rev else step
        s_t_base, a_t64 = em.i64_offset(s_b_base, t_cur, Dk * Dv, "st"), em.zext32(a_t, "at64")
        if wy_rank > 0:
            wy_t_base = em.i64_add(t_mat_base, em.i64_mul(a_t64, Dk * wy_rank, "wyto"), "wytb")
            right_buf, left_buf = ("%WY_W", "%WY_Y") if is_rev else ("%WY_Y", "%WY_W")
            def _s1_u(uk: str, _: tuple[str, ...]) -> None:
                uk64 = em.zext32(uk, "uk64")
                (u_acc,) = em.emit_for_loop(0, Dk, 1, lambda ur, c: (em.f32_fma(c[0], em.load_elem_f32(right_buf, em.i64_add(em.i64_add(wy_t_base, em.i64_mul((ur64 := em.zext32(ur, "ur64")), wy_rank, "ryr"), "ryb"), uk64, "ryi"), in_atom, "ry"), em.tg_load_f32(sm_s, Dk, ur64, "usv"), "uf"),), carried=(("acc", "float", _F32_ZERO),), pfx="ur")
                em.tg_store_f32(sm_u, wy_rank, uk64, u_acc, "us")
            em.emit_for_loop("%lane", wy_rank, 32, _s1_u, pfx="u"); em.barrier()
            def _s2_wy(rr: str, _: tuple[str, ...]) -> None:
                rr64 = em.zext32(rr, "rr64")
                lw_row = em.i64_add(wy_t_base, em.i64_mul(rr64, wy_rank, "lwr"), "lwb")
                (w_acc,) = em.emit_for_loop(0, wy_rank, 1, lambda wk, c: (em.f32_fma(c[0], em.load_elem_f32(left_buf, em.i64_add(lw_row, (wk64 := em.zext32(wk, "wk64")), "lwi"), in_atom, "lw"), em.tg_load_f32(sm_u, wy_rank, wk64, "uv"), "wf"),), carried=(("acc", "float", _F32_ZERO),), pfx="wk")
                _row_finish(rr64, em.f32_sel(is_first, _F32_ZERO, em.f32_sub(em.tg_load_f32(sm_s, Dk, rr64, "sv2"), w_acc, "traw"), "tv"), s_t_base, "mw")
            em.emit_for_loop("%lane", Dk, 32, _s2_wy, pfx="r")
        else:
            a_t_base = em.i64_add(t_mat_base, em.i64_mul(a_t64, Dk * Dk, "ato"), "atb")
            def _s_dense(rr: str, _: tuple[str, ...]) -> None:
                rr64 = em.zext32(rr, "drr64")
                def _dc(cc: str, c: tuple[str, ...]) -> tuple[str]:
                    cc64 = em.zext32(cc, "dcc64")
                    r64, c64 = (cc64, rr64) if is_rev else (rr64, cc64)
                    return (em.f32_fma(c[0], em.load_elem_f32("%A_MAT", em.i64_add(em.i64_add(a_t_base, em.i64_mul(r64, Dk, "aro"), "arb"), c64, "ari"), in_atom, "da"), em.tg_load_f32(sm_s, Dk, cc64, "dsv"), "df"),)
                (c_acc,) = em.emit_for_loop(0, Dk, 1, _dc, carried=(("acc", "float", _F32_ZERO),), pfx="dc")
                _row_finish(rr64, em.f32_sel(is_first, _F32_ZERO, c_acc, "dtv"), s_t_base, "md")
            em.emit_for_loop("%lane", Dk, 32, _s_dense, pfx="dr")
        em.barrier()
        em.emit_for_loop("%lane", Dk, 32, lambda cr, _: em.tg_store_f32(sm_s, Dk, (cr64 := em.zext32(cr, "cr64")), em.tg_load_f32(sm_n, Dk, cr64, "cnv"), "csp"), pfx="cp")
        em.barrier()

    em.emit_for_loop(0, L, 1, _time_step, pfx="t", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
# 5b. Hardware Matrix Acceleration (air.simdgroup_matrix_8x8)
# ---------------------------------------------------------------------------


def _emit_sg8x8_tg_tile_copy(
    em: _AirFuncEmitter, *, pfx: str, src_buf: str, src_atom: TensorAtom, batch_off64: str,
    row0_var: str, col0_var: str, col0_64_var: str, R: int, C_tile: int, LD: int,
    sm_sym: str, sm_elems: int, max_wg: int, row_lim: int, col_lim: int,
    pred_r: bool, pred_c: bool, s_r: int, s_c: int, s_b: int,
) -> None:
    v_ld, total_chunks = C_tile // 4, R * 4
    if src_atom == TensorAtom.BF16 and s_c == 1 and not pred_c and v_ld >= 2 and (s_r % v_ld) == 0 and (LD % v_ld) == 0 and (total_chunks % max_wg) == 0:
        al_g, al_s = ((v_ld * 2) if (s_b % v_ld) == 0 else 2), v_ld * 2
        c64 = em.zext32(em.i32_shl(em.i32_and("%tid", 3, f"{pfx}_c0"), _log2_pow2(v_ld), f"{pfx}_c"), f"{pfx}_c64")
        rb, c_base = em.i32_lshr("%tid", 2, f"{pfx}_rb"), em.i64_add(col0_64_var, c64, f"{pfx}_cb")
        for ci in range(total_chunks // max_wg):
            rv = rb if ci == 0 else em.i32_add(rb, ci * (max_wg // 4), f"{pfx}_r{ci}")
            si = em.i64_add(em.i64_mul(em.zext32(rv, f"{pfx}_r64_{ci}"), LD, f"{pfx}_so_{ci}"), c64, f"{pfx}_si_{ci}")
            spv = em.op(f"{pfx}_spv_{ci}", f"bitcast bfloat addrspace(3)* {em.tg_gep(sm_sym, sm_elems, 'bfloat', si, f'{pfx}_sp_{ci}')} to <{v_ld} x bfloat> addrspace(3)*")
            gr = em.i32_add(row0_var, rv, f"{pfx}_gr_{ci}")
            def _vec_ld(g_row: str = gr, dst_p: str = spv, i: int = ci) -> None:
                go = em.i64_add(em.i64_offset(batch_off64, g_row, s_r, f"{pfx}_go_{i}"), c_base, f"{pfx}_ga_{i}")
                gpv = em.op(f"{pfx}_gpv_{i}", f"bitcast bfloat addrspace(1)* {em.op(f'{pfx}_gp_{i}', f'getelementptr inbounds bfloat, bfloat addrspace(1)* {src_buf}, i64 {go}')} to <{v_ld} x bfloat> addrspace(1)*")
                em.emit(f"  store <{v_ld} x bfloat> {em.op(f'{pfx}_gv_{i}', f'load <{v_ld} x bfloat>, <{v_ld} x bfloat> addrspace(1)* {gpv}, align {al_g}')}, <{v_ld} x bfloat> addrspace(3)* {dst_p}, align {al_s}")
            def _vec_zero(dst_p: str = spv) -> None:
                em.emit(f"  store <{v_ld} x bfloat> zeroinitializer, <{v_ld} x bfloat> addrspace(3)* {dst_p}, align {al_s}")
            em.emit_if(em.i32_cmp("ult", gr, row_lim, f"{pfx}_ok_{ci}"), _vec_ld, _vec_zero, pfx=f"{pfx}_v{ci}") if pred_r else _vec_ld()
        return

    total_el, r_sh, c_sh = R * C_tile, _log2_pow2(R), _log2_pow2(C_tile)
    need_idx_guard, (lty, _, al) = (total_el % max_wg) != 0, _atom_llvm_ty(src_atom)
    for ci in range((total_el + max_wg - 1) // max_wg):
        idx_v = "%tid" if ci == 0 else em.i32_add("%tid", ci * max_wg, f"{pfx}_i{ci}")
        def _do_el(iv: str = idx_v, i: int = ci) -> None:
            r_loc, c_loc = (em.i32_and(iv, R - 1, f"{pfx}_r{i}"), em.i32_lshr(iv, r_sh, f"{pfx}_c{i}")) if (s_r == 1 and s_c != 1) else (em.i32_lshr(iv, c_sh, f"{pfx}_r{i}"), em.i32_and(iv, C_tile - 1, f"{pfx}_c{i}"))
            sp = em.tg_gep(sm_sym, sm_elems, "bfloat", em.i64_add(em.i64_mul(em.zext32(r_loc, f"{pfx}_r64_{i}"), LD, f"{pfx}_so_{i}"), em.zext32(c_loc, f"{pfx}_c64_{i}"), f"{pfx}_si_{i}"), f"{pfx}_sp_{i}")
            gr, gc = em.i32_add(row0_var, r_loc, f"{pfx}_gr_{i}"), em.i32_add(col0_var, c_loc, f"{pfx}_gc_{i}")
            ok_cond = "true"
            if pred_r:
                ok_cond = em.i1_and(ok_cond, em.i32_cmp("ult", gr, row_lim, f"{pfx}_okr_{i}"), f"{pfx}_pr_{i}")
            if pred_c:
                ok_cond = em.i1_and(ok_cond, em.i32_cmp("ult", gc, col_lim, f"{pfx}_okc_{i}"), f"{pfx}_pc_{i}")
            def _ld_bf() -> None:
                go = em.i64_add(batch_off64, em.linear_offset_i64([(gr, s_r), (gc, s_c)], f"{pfx}_go_{i}"), f"{pfx}_ga_{i}")
                gv = em.op(f"{pfx}_gv_{i}", f"load {lty}, {lty} addrspace(1)* {em.op(f'{pfx}_gp_{i}', f'getelementptr inbounds {lty}, {lty} addrspace(1)* {src_buf}, i64 {go}')}, align {al}")
                bf = em.op(f"{pfx}_bf_{i}", f"fptrunc float {gv} to bfloat") if src_atom == TensorAtom.FP32 else gv
                em.emit(f"  store bfloat {bf}, bfloat addrspace(3)* {sp}, align 2")
            def _st_zero() -> None:
                em.emit(f"  store bfloat 0xR0000, bfloat addrspace(3)* {sp}, align 2")
            em.emit_if(ok_cond, _ld_bf, _st_zero if ok_cond != "true" else None, pfx=f"{pfx}_s{i}")
        em.emit_if(em.i32_cmp("ult", idx_v, total_el, f"{pfx}_ie_{ci}") if need_idx_guard else "true", _do_el, pfx=f"{pfx}_el{ci}")


def _sg8x8_subgroup_grid(bm: int, bn: int, n_sg: int, *, mma_m: int = 8, mma_n: int = 8) -> tuple[int, int] | None:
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


def _check_sg8x8_hw_limits(label: str, max_wg: int, sram_bytes: int, node: NodeArch | None) -> None:
    usable_sram = node.primary_cu.usable_sram_bytes if node is not None else 32768
    max_threads = node.primary_cu.max_threads_per_tg if node is not None else 1024
    if max_wg > max_threads or sram_bytes > usable_sram:
        raise ValueError(f"Solved {label} exceeds hardware limits (wg={max_wg}/{max_threads}, sram={sram_bytes}/{usable_sram})")


def _lower_c0_contract_sg8x8_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan, node: NodeArch | None = None,
) -> tuple[AirKernelSpec, str, int, int]:
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    a_atom, b_atom, o_atom = cn.lhs.primary_atom, cn.rhs.primary_atom, _out_atom(prog)
    (sa_b, sa_m, sa_k), (sb_b, sb_n, sb_k) = _resolve_ab_strides(prog, cn, M, N, K)
    so_b, so_m, so_n = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)

    BM, BN, BK, nsg = int(tile_plan.bm), int(tile_plan.bn), int(tile_plan.bk), int(tile_plan.num_subgroups)
    if BM < 8 or (BM & (BM - 1)) != 0 or BN < 8 or (BN & (BN - 1)) != 0 or BK < 8 or (BK % 8) != 0 or nsg < 1 or (nsg & (nsg - 1)) != 0:
        raise ValueError(f"Infeasible solved sg8x8 GEMM tile plan (BM={BM}, BN={BN}, BK={BK}, nsg={nsg}) for {prog.name!r}")
    max_wg, LD = nsg * 32, BK + 8
    pred_m, pred_n, pred_k = (M % BM) != 0, (N % BN) != 0, (K % BK) != 0
    if tile_plan.warp_grid != (0, 0):
        sg_m, sg_n = int(tile_plan.warp_grid[0]), int(tile_plan.warp_grid[1])
        if sg_m < 1 or sg_n < 1 or (sg_m * sg_n) != nsg or (BM % (sg_m * 8)) != 0 or (BN % (sg_n * 8)) != 0:
            raise ValueError(f"Infeasible solved tile_plan.warp_grid={(sg_m, sg_n)} for BM={BM}, BN={BN}, nsg={nsg}")
    else:
        sg_grid = _sg8x8_subgroup_grid(BM, BN, nsg)
        if sg_grid is None:
            raise ValueError(f"Infeasible sg8x8 subgroup grid for BM={BM}, BN={BN}, nsg={nsg}")
        sg_m, sg_n = sg_grid
    tm, tn, k_steps = BM // sg_m, BN // sg_n, BK // 8
    mr, nr = tm // 8, tn // 8
    smA_elems, smB_elems = max(BM * LD, nsg * 128), BN * LD
    _check_sg8x8_hw_limits(f"sg8x8 GEMM tile ({BM},{BN},{BK},nsg={nsg})", max_wg, (smA_elems + smB_elems) * 2, node)

    o_dty = _atom_llvm_ty(o_atom)[1]
    dyn_args = _c0_epilogue_dyn_args([("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), ("buf_w", o_dty, "O")], plan, o_dty, [("tid", "", "tid"), ("group_u3", "", "group")])
    em = _AirFuncEmitter(kernel_name)
    smA, smB = em.add_tg_array("sg_sma", smA_elems, "bfloat"), em.add_tg_array("sg_smb", smB_elems, "bfloat")
    ret_blk = em.extract_group_and_guard(3, (("gx", None), ("gy", None), ("gz", B)), do_pfx="do_blk")

    em.emit(f"  %row0 = shl nuw i32 %gx, {_log2_pow2(BM)}\n  %col0 = shl nuw i32 %gy, {_log2_pow2(BN)}\n  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %sg64 = zext i32 %sg to i64")
    em.emit("  %sg_r = add nuw i32 %sg, 0\n  %sg_c = add nuw i32 0, 0" if sg_n == 1 else f"  %sg_r = lshr i32 %sg, {_log2_pow2(sg_n)}\n  %sg_c = and i32 %sg, {sg_n - 1}")
    em.emit(f"  %sg_m0 = shl nuw i32 %sg_r, {_log2_pow2(tm)}\n  %sg_n0 = shl nuw i32 %sg_c, {_log2_pow2(tn)}")
    em.emit(f"  %sg_a_base = mul nuw i64 {em.zext32('%sg_m0', 'sgm64')}, {LD}\n  %sg_b_base = mul nuw i64 {em.zext32('%sg_n0', 'sgn64')}, {LD}")
    boff_a = em.i64_add_const(em.linear_offset_i64([("%gz", sa_b)], "ba"), _layout_offset_elems(cn.lhs.layout), "bao")
    boff_b = em.i64_add_const(em.linear_offset_i64([("%gz", sb_b)], "bb"), _layout_offset_elems(cn.rhs.layout), "bbo")
    boff_o = em.i64_add_const(em.linear_offset_i64([("%gz", so_b)], "bo"), _layout_offset_elems(prog.epilogue.out_type.layout if prog.epilogue.out_type else None), "boo")

    init_c = [em.sg8x8_init_zero(f"c0_{mi}_{ni}") for mi in range(mr) for ni in range(nr)]
    kloop, ksync, epilogue, pre_blk = em.lbl("kloop"), em.lbl("k_sync"), em.lbl("epilogue"), em.cur_block
    em.br(kloop); em.label(kloop)
    kb, kb_n = em.ssa("kb"), em.ssa("kbn")
    em.emit(f"  {kb} = phi i32 [ 0, %{pre_blk} ], [ {kb_n}, %{ksync} ]")
    phi_c, fin_c = [em.ssa(f"cp_{i}") for i in range(mr * nr)], [em.ssa(f"cf_{i}") for i in range(mr * nr)]
    for i in range(mr * nr):
        em.emit(f"  {phi_c[i]} = phi <64 x float> [ {init_c[i]}, %{pre_blk} ], [ {fin_c[i]}, %{ksync} ]")

    kb64 = em.zext32(kb, "kb64")
    _emit_sg8x8_tg_tile_copy(em, pfx="la", src_buf="%A", src_atom=a_atom, batch_off64=boff_a, row0_var="%row0", col0_var=kb, col0_64_var=kb64, R=BM, C_tile=BK, LD=LD, sm_sym=smA, sm_elems=smA_elems, max_wg=max_wg, row_lim=M, col_lim=K, pred_r=pred_m, pred_c=pred_k, s_r=sa_m, s_c=sa_k, s_b=sa_b)
    _emit_sg8x8_tg_tile_copy(em, pfx="lb", src_buf="%B", src_atom=b_atom, batch_off64=boff_b, row0_var="%col0", col0_var=kb, col0_64_var=kb64, R=BN, C_tile=BK, LD=LD, sm_sym=smB, sm_elems=smB_elems, max_wg=max_wg, row_lim=N, col_lim=K, pred_r=pred_n, pred_c=pred_k, s_r=sb_n, s_c=sb_k, s_b=sb_b)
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
                    em.emit(f"  {fin_c[idx]} = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat> {ma_vars[mi]}, <64 x bfloat> {mb_vars[ni]}, <64 x float> {cur_c[idx]}) #15")
                    cur_c[idx] = fin_c[idx]
                else:
                    cur_c[idx] = em.sg8x8_mma(ma_vars[mi], mb_vars[ni], cur_c[idx], f"c_{mi}_{ni}_s{ks + 1}")
    em.emit(f"  {kb_n} = add nuw i32 {kb}, {BK}")
    em.cbr(em.i32_cmp("ult", kb_n, K, "kmore"), ksync, epilogue)
    em.label(ksync); em.barrier(); em.br(kloop)

    em.label(epilogue)
    y_sg_m, y_sg_n = em.i32_add("%row0", "%sg_m0", "ysm"), em.i32_add("%col0", "%sg_n0", "ysn")
    if (not pred_m) and (not pred_n) and (not plan.has_bias) and (not plan.has_residual) and o_atom == TensorAtom.BF16 and so_n == 1:
        y_base = em.i64_add(boff_o, em.linear_offset_i64([(y_sg_m, so_m), (y_sg_n, 1)], "yb"), "ybase")
        for mi in range(mr):
            for ni in range(nr):
                tag, c_v = f"e_{mi}_{ni}", fin_c[mi * nr + ni]
                yp = em.op(f"{tag}_yp", f"getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 {em.i64_add(y_base, mi * 8 * so_m + ni * 8, f'{tag}_off')}")
                bp = [em.op(f"{tag}_b{ei}", f"fptrunc float {_emit_fused_epilogue_f32(em, _emit_apply_maps_f32(em, maps, em.op(f'{tag}_f{ei}', f'extractelement <64 x float> {c_v}, i64 {ei}'), f'{tag}_m{ei}'), plan, pfx=f'{tag}_ep{ei}')} to bfloat") for ei in (0, 1)]
                em.sg8x8_store_dev_bf16(em.op(f"{tag}_d1", f"insertelement <64 x bfloat> {em.op(f'{tag}_d0', f'insertelement <64 x bfloat> undef, bfloat {bp[0]}, i64 0')}, bfloat {bp[1]}, i64 1"), yp, so_m)
    else:
        em.barrier()
        sma_f = em.op("smaf", f"bitcast [{smA_elems} x bfloat] addrspace(3)* {smA} to float addrspace(3)*")
        smc_sg = em.op("smcsg", f"getelementptr inbounds float, float addrspace(3)* {sma_f}, i64 {em.op('sgco', 'shl nuw i64 %sg64, 6')}")
        l_r0, l_c0 = em.i32_lshr("%lane", 3, "lr0"), em.i32_and("%lane", 7, "lc0")
        l_r1, lane64 = em.i32_add(l_r0, 4, "lr1"), em.zext32("%lane", "l64")
        lane64_hi = em.i64_add(lane64, 32, "l64h")
        for mi in range(mr):
            for ni in range(nr):
                tag = f"tg_{mi}_{ni}"
                em.sg8x8_store_tg(fin_c[mi * nr + ni], smc_sg); em.barrier()
                for hi, (lr_v, lidx_v) in enumerate(((l_r0, lane64), (l_r1, lane64_hi))):
                    ht = f"{tag}_h{hi}"
                    gm, gn = em.i32_add(em.i32_add(y_sg_m, mi * 8, f"{ht}_r0"), lr_v, f"{ht}_gm"), em.i32_add(em.i32_add(y_sg_n, ni * 8, f"{ht}_c0"), l_c0, f"{ht}_gn")
                    def _st_elem(r_v: str = gm, c_v: str = gn, li: str = lidx_v, t: str = ht) -> None:
                        fv = _emit_apply_maps_f32(em, maps, em.op(f"{t}_fv", f"load float, float addrspace(3)* {em.op(f'{t}_sp', f'getelementptr inbounds float, float addrspace(3)* {smc_sg}, i64 {li}')}, align 4"), f"{t}_mc")
                        o_idx = em.linear_offset_i64([("%gz", so_b), (r_v, so_m), (c_v, so_n)], f"{t}_oi")
                        fv = _emit_fused_epilogue_f32(em, fv, plan, bias_buf="%BIAS" if plan.has_bias else None, bias_idx64=em.linear_offset_i64([(c_v, 1)], f"{t}_bi") if plan.has_bias else None, res_buf="%RES" if plan.has_residual else None, res_idx64=o_idx if plan.has_residual else None, res_atom=o_atom, pfx=f"{t}_ep")
                        em.store_elem_f32("%O", o_idx, fv, o_atom, f"{t}_so", coherent=plan.direct_ring_publish)
                    em.emit_if(em.i1_and(em.i32_cmp("ult", gm, M, f"{ht}_mok"), em.i32_cmp("ult", gn, N, f"{ht}_nok"), f"{ht}_ok"), _st_elem, pfx=ht)
                em.barrier()
    if plan.direct_ring_publish:
        em.emit_block(_emit_air_pub_epilogue_ir("%gx", pfx="sgpub", sync_contract=getattr(tile_plan, "sync_contract", None)))
    em.br(ret_blk)
    spec, fn_ir = em.finish_kernel(dyn_args, ret_blk, max_wg=max_wg, fn_attr="#16")
    return spec, fn_ir, BM, BN


def _lower_c1_online_softmax_sg8x8_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan, node: NodeArch | None = None,
) -> tuple[AirKernelSpec, str, int, int]:
    qk_node, pv_node, score_map = _extract_attn_contracts(prog, "online_softmax")
    B, Q_len, KV_len, D_k, D_v = int(prog.batch), int(qk_node.m), int(qk_node.n), int(qk_node.k), int(pv_node.n)
    save_lse = _save_lse_flag(prog)
    q_atom, k_atom, v_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom, _out_atom(prog)
    BQ, BKV, nsg = int(tile_plan.bm), int(tile_plan.bk), int(tile_plan.num_subgroups)
    if nsg < 1 or (nsg & (nsg - 1)) != 0 or BQ != nsg * 8 or BKV not in (8, 16, 32):
        raise ValueError(f"Infeasible solved sg8x8 attention tile plan (BQ={BQ}, BKV={BKV}, nsg={nsg}) for {prog.name!r}")
    BK_d = 32 if D_k >= 32 else (16 if D_k >= 16 else 8)
    dv_lim = min(D_v, int(tile_plan.bn)) if int(tile_plan.bn) > 0 else D_v
    BV_d = 32 if dv_lim >= 32 else (16 if dv_lim >= 16 else 8)
    max_wg, n_kv_8, D_v_pad = nsg * 32, BKV // 8, ((D_v + 7) // 8) * 8
    n_dv_8, LD_d, LD_p, LD_v = D_v_pad // 8, BK_d + 8, BKV + 8, BV_d + 8
    smQ_el, smK_el, smV_el, smP_el, smS_el = BQ * LD_d, BKV * LD_d, BKV * LD_v, BQ * LD_p, nsg * n_kv_8 * 64
    _check_sg8x8_hw_limits(f"sg8x8 attention tile (BQ={BQ}, BKV={BKV}, nsg={nsg})", max_wg, (smQ_el + smK_el + smV_el + smP_el) * 2 + (smS_el + 3 * BQ) * 4, node)

    dyn_l = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), ("buf_r", _atom_llvm_ty(k_atom)[1], "K"), ("buf_r", _atom_llvm_ty(v_atom)[1], "V"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O")]
    if save_lse:
        dyn_l.append(("buf_w", "float", "LSE"))
    dyn_args = tuple(dyn_l + [("tid", "", "tid"), ("group_u2", "", "group")])

    em = _AirFuncEmitter(kernel_name)
    smQ, smK, smV, smP, smS = em.add_tg_array("fa_smq", smQ_el, "bfloat"), em.add_tg_array("fa_smk", smK_el, "bfloat"), em.add_tg_array("fa_smv", smV_el, "bfloat"), em.add_tg_array("fa_smp", smP_el, "bfloat"), em.add_tg_array("fa_sms", smS_el, "float")
    sm_m, sm_l, sm_a = em.add_tg_array("fa_m", BQ, "float"), em.add_tg_array("fa_l", BQ, "float"), em.add_tg_array("fa_a", BQ, "float")

    ret_blk = em.extract_group_and_guard(2, (("q_blk", None), ("b_idx", B)), do_pfx="do_tg")
    em.emit(
        f"  %q0 = shl nuw i32 %q_blk, {_log2_pow2(BQ)}\n  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n"
        f"  %sg64 = zext i32 %sg to i64\n  %lane64 = zext i32 %lane to i64\n  %lane64_hi = add nuw i64 %lane64, 32\n"
        f"  %sg_q0 = shl nuw i32 %sg, 3\n  %sg_q0_64 = zext i32 %sg_q0 to i64\n  %sg_q_off = mul nuw i64 %sg_q0_64, {LD_d}\n"
        f"  %sg_p_off = mul nuw i64 %sg_q0_64, {LD_p}\n  %lr0 = lshr i32 %lane, 3\n  %lc = and i32 %lane, 7\n  %lr1 = add nuw i32 %lr0, 4\n"
        f"  %row_lr0 = add nuw i32 %sg_q0, %lr0\n  %row_lr1 = add nuw i32 %sg_q0, %lr1\n  %row_lr0_64 = zext i32 %row_lr0 to i64\n  %row_lr1_64 = zext i32 %row_lr1 to i64"
    )
    q_b_off, k_b_off = em.linear_offset_i64([("%b_idx", Q_len * D_k)], "qbo"), em.linear_offset_i64([("%b_idx", KV_len * D_k)], "kbo")
    v_b_off, o_b_off = em.linear_offset_i64([("%b_idx", KV_len * D_v)], "vbo"), em.linear_offset_i64([("%b_idx", Q_len * D_v)], "obo")

    def _init_ml() -> None:
        t64 = em.zext32("%tid", "t64")
        em.tg_store_f32(sm_m, BQ, t64, _NEG_SENTINEL_F32, "im"); em.tg_store_f32(sm_l, BQ, t64, _F32_ZERO, "il")
    em.emit_if(em.i32_cmp("ult", "%tid", BQ, "iml_ok"), _init_ml, pfx="iml"); em.barrier()

    o_acc0, o_acc1 = em.alloc_f32_slots(n_dv_8, "oa0"), em.alloc_f32_slots(n_dv_8, "oa1")
    sg_s_base, sm_o_sg = em.i64_mul("%sg64", n_kv_8 * 64, "sgsb"), em.tg_gep(smS, smS_el, "float", em.op("sgoo", "shl nuw i64 %sg64, 6"), "smosg")

    def _kv_tile(k0: str, _: tuple[str, ...]) -> None:
        s_inits = tuple((f"s{kj}", "<64 x float>", em.sg8x8_init_zero(f"s0_{kj}")) for kj in range(n_kv_8))
        def _dk_step(dk0: str, s_cur_t: tuple[str, ...]) -> tuple[str, ...]:
            dk0_64 = em.zext32(dk0, "dk0_64")
            _emit_sg8x8_tg_tile_copy(em, pfx="fq", src_buf="%Q", src_atom=q_atom, batch_off64=q_b_off, row0_var="%q0", col0_var=dk0, col0_64_var=dk0_64, R=BQ, C_tile=BK_d, LD=LD_d, sm_sym=smQ, sm_elems=smQ_el, max_wg=max_wg, row_lim=Q_len, col_lim=D_k, pred_r=(Q_len % BQ) != 0, pred_c=(D_k % BK_d) != 0, s_r=D_k, s_c=1, s_b=Q_len * D_k)
            _emit_sg8x8_tg_tile_copy(em, pfx="fk", src_buf="%K", src_atom=k_atom, batch_off64=k_b_off, row0_var=k0, col0_var=dk0, col0_64_var=dk0_64, R=BKV, C_tile=BK_d, LD=LD_d, sm_sym=smK, sm_elems=smK_el, max_wg=max_wg, row_lim=KV_len, col_lim=D_k, pred_r=(KV_len % BKV) != 0, pred_c=(D_k % BK_d) != 0, s_r=D_k, s_c=1, s_b=KV_len * D_k)
            em.barrier()
            cur_s = list(s_cur_t)
            for ks in range(BK_d // 8):
                kk = ks * 8
                mq = em.sg8x8_load_tg(smQ, smQ_el, em.i64_add("%sg_q_off", kk, f"mqo_{ks}"), LD_d, pfx=f"mq_{ks}")
                for kj in range(n_kv_8):
                    cur_s[kj] = em.sg8x8_mma(mq, em.sg8x8_load_tg(smK, smK_el, kj * 8 * LD_d + kk, LD_d, transposed=True, pfx=f"mk_{ks}_{kj}"), cur_s[kj], f"sc_{ks}_{kj}")
            em.barrier()
            return tuple(cur_s)
        s_done = em.emit_for_loop(0, D_k, BK_d, _dk_step, carried=s_inits, pfx="dk")
        for kj in range(n_kv_8):
            em.sg8x8_store_tg(s_done[kj], em.tg_gep(smS, smS_el, "float", em.i64_add(sg_s_base, kj * 64, f"sso_{kj}"), f"ssp_{kj}"))
        em.barrier()

        def _p2_row(r_phi: str, _: tuple[str, ...]) -> None:
            row_tg = em.i32_add("%sg_q0", r_phi, "rtg")
            row_tg64, qg, kg = em.zext32(row_tg, "rtg64"), em.i32_add("%q0", row_tg, "qg"), em.i32_add(k0, "%lane", "kg")
            lane_ok = em.i32_cmp("ult", "%lane", BKV, "lok")
            lane_cl = em.i32_sel(lane_ok, "%lane", 0, "lcl")
            s_idx = em.i64_add(em.i64_add(em.i64_add(sg_s_base, em.op("kjo", f"shl nuw i64 {em.zext32(em.i32_lshr(lane_cl, 3, 'kjl'), 'kjl64')}, 6"), "so0"), em.op("r8o", f"shl nuw i64 {em.zext32(r_phi, 'r64')}, 3"), "so1"), em.zext32(em.i32_and(lane_cl, 7, "kcl"), "kcl64"), "sidx")
            s_mod = em.tg_load_f32(smS, smS_el, s_idx, "sraw")
            if score_map is not None:
                s_mod = _emit_map_coord_value_f32(em, score_map, s_mod, "fasm")
            g_ok = em.i1_and(lane_ok, em.i32_cmp("ult", kg, KV_len, "kin"), "lkok")
            if score_map is not None:
                g_ok = em.i1_and(g_ok, _emit_affine_guard_i1(em, score_map.guard, qg, kg, "fag"), "gok")
            tmax = em.air_f32("simd_max", em.f32_sel(g_ok, s_mod, _NEG_SENTINEL_F32, "smsk"), attr="#15", pfx="tmax")
            tval = em.f32_cmp("ogt", em.air_f32("simd_sum", em.f32_sel(g_ok, _F32_ONE, _F32_ZERO, "vone"), attr="#15", pfx="tcnt"), _F32_ZERO, "tval")
            mp, lp, ap = em.tg_gep(sm_m, BQ, "float", row_tg64, "mp"), em.tg_gep(sm_l, BQ, "float", row_tg64, "lp"), em.tg_gep(sm_a, BQ, "float", row_tg64, "ap")
            m_old, l_old = em.op("mold", f"load float, float addrspace(3)* {mp}, align 4"), em.op("lold", f"load float, float addrspace(3)* {lp}, align 4")
            hprev = em.f32_cmp("ogt", l_old, _F32_ZERO, "hprev")
            m_new = em.f32_sel(tval, em.f32_sel(hprev, em.air_fmax(m_old, tmax, "mb"), tmax, "mc"), m_old, "mnew")
            alpha = em.f32_sel(em.i1_and(hprev, tval, "bv"), em.air_f32("fast_exp", em.f32_sub(m_old, m_new, "dmo"), pfx="aexp"), em.f32_sel(hprev, _F32_ONE, _F32_ZERO, "an"), "alp")
            p_val = em.f32_sel(em.i1_and(g_ok, tval, "pok"), em.air_f32("fast_exp", em.f32_sub(s_mod, m_new, "dmc"), pfx="pexp"), _F32_ZERO, "pval")
            l_new = em.f32_add(em.f32_mul(l_old, alpha, "lsc"), em.air_f32("simd_sum", p_val, attr="#15", pfx="psum"), "lnew")
            em.emit_if(lane_ok, lambda: em.emit(f"  store bfloat {em.op('pbf', f'fptrunc float {p_val} to bfloat')}, bfloat addrspace(3)* {em.tg_gep(smP, smP_el, 'bfloat', em.i64_add(em.i64_mul(row_tg64, LD_p, 'pro'), '%lane64', 'pi'), 'pptr')}, align 2"), pfx="stp")
            def _st_ml() -> None:
                em.emit(f"  store float {m_new}, float addrspace(3)* {mp}, align 4")
                em.emit(f"  store float {l_new}, float addrspace(3)* {lp}, align 4")
                em.emit(f"  store float {alpha}, float addrspace(3)* {ap}, align 4")
            em.emit_if(em.i32_cmp("eq", "%lane", 0, "isl0"), _st_ml, pfx="stml")

        em.emit_for_loop(0, 8, 1, _p2_row, pfx="p2"); em.barrier()
        alp0, alp1 = em.tg_load_f32(sm_a, BQ, "%row_lr0_64", "alp0"), em.tg_load_f32(sm_a, BQ, "%row_lr1_64", "alp1")
        for dv0 in range(0, D_v_pad, BV_d):
            dv0_v = em.i32_add("0", dv0, f"dv0_{dv0}")
            _emit_sg8x8_tg_tile_copy(em, pfx=f"fv{dv0}", src_buf="%V", src_atom=v_atom, batch_off64=v_b_off, row0_var=k0, col0_var=dv0_v, col0_64_var=em.zext32(dv0_v, f"dv0_64_{dv0}"), R=BKV, C_tile=BV_d, LD=LD_v, sm_sym=smV, sm_elems=smV_el, max_wg=max_wg, row_lim=KV_len, col_lim=D_v, pred_r=(KV_len % BKV) != 0, pred_c=(D_v % BV_d) != 0, s_r=D_v, s_c=1, s_b=KV_len * D_v)
            em.barrier()
            for dj_loc in range(min(BV_d // 8, n_dv_8 - dv0 // 8)):
                dj, pv_acc = dv0 // 8 + dj_loc, em.sg8x8_init_zero(f"pva0_{dv0 // 8 + dj_loc}")
                for ks in range(n_kv_8):
                    kk = ks * 8
                    pv_acc = em.sg8x8_mma(em.sg8x8_load_tg(smP, smP_el, em.i64_add("%sg_p_off", kk, f"mpo_{dj}_{ks}"), LD_p, pfx=f"mp_{dj}_{ks}"), em.sg8x8_load_tg(smV, smV_el, kk * LD_v + dj_loc * 8, LD_v, pfx=f"mv_{dj}_{ks}"), pv_acc, f"pva_{dj}_{ks + 1}")
                em.sg8x8_store_tg(pv_acc, sm_o_sg); em.barrier()
                for hi, (slot, alp_v, lidx_v) in enumerate(((o_acc0[dj], alp0, "%lane64"), (o_acc1[dj], alp1, "%lane64_hi"))):
                    dv_v = em.op(f"dv_{dj}_{hi}", f"load float, float addrspace(3)* {em.op(f'op_{dj}_{hi}', f'getelementptr inbounds float, float addrspace(3)* {sm_o_sg}, i64 {lidx_v}')}, align 4")
                    em.store_slot(slot, em.f32_add(em.f32_mul(em.load_slot(slot, f"ov_{dj}_{hi}"), alp_v, f"os_{dj}_{hi}"), dv_v, f"ou_{dj}_{hi}"))
                em.barrier()

    em.emit_for_loop(0, KV_len, BKV, _kv_tile, pfx="kv")
    inv_ls = [_emit_online_softmax_inv_l(em, em.tg_load_f32(sm_l, BQ, ridx, f"lf{hi}"), f"inv{hi}")[2] for hi, ridx in enumerate(("%row_lr0_64", "%row_lr1_64"))]
    qg0, qg1 = em.i32_add("%q0", "%row_lr0", "qg0"), em.i32_add("%q0", "%row_lr1", "qg1")
    for dj in range(n_dv_8):
        dg = em.i32_add("%lc", dj * 8, f"dg_{dj}")
        dok = em.i32_cmp("ult", dg, D_v, f"dok_{dj}")
        for hi, (qg_v, slot, inv_v) in enumerate(((qg0, o_acc0[dj], inv_ls[0]), (qg1, o_acc1[dj], inv_ls[1]))):
            def _st_o(qv: str = qg_v, dv: str = dg, s: str = slot, iv: str = inv_v, t: str = f"{dj}_{hi}") -> None:
                on = _emit_fused_epilogue_f32(em, em.f32_mul(em.load_slot(s, f"fov_{t}"), iv, f"fon_{t}"), plan, pfx=f"faep_{t}")
                em.store_elem_f32("%O", em.i64_add(o_b_off, em.linear_offset_i64([(qv, D_v), (dv, 1)], f"foi_{t}"), f"foa_{t}"), on, o_atom, f"fasto_{t}")
            em.emit_if(em.i1_and(em.i32_cmp("ult", qg_v, Q_len, f"qok_{dj}_{hi}"), dok, f"ook_{dj}_{hi}"), _st_o, pfx=f"sto_{dj}_{hi}")

    if save_lse:
        rt_lse = em.i32_add("%sg_q0", "%lane", "rtlse")
        qg_lse = em.i32_add("%q0", rt_lse, "qglse")
        def _st_lse() -> None:
            rt64 = em.zext32(rt_lse, "rt64")
            rok_l, lsf_l, _ = _emit_online_softmax_inv_l(em, em.tg_load_f32(sm_l, BQ, rt64, "lvl"), "flse")
            em.store_elem_f32("%LSE", em.linear_offset_i64([("%b_idx", Q_len), (qg_lse, 1)], "lsei"), _emit_lse_value_f32(em, em.tg_load_f32(sm_m, BQ, rt64, "mvl"), lsf_l, rok_l, "flsv"), TensorAtom.FP32, "stlse")
        em.emit_if(em.i1_and(em.i32_cmp("ult", "%lane", 8, "llt8"), em.i32_cmp("ult", qg_lse, Q_len, "qoklse"), "oklse"), _st_lse, pfx="stlse", done_lbl=ret_blk)
    else:
        em.br(ret_blk)
    spec, fn_ir = em.finish_kernel(dyn_args, ret_blk, max_wg=max_wg, fn_attr="#16")
    return spec, fn_ir, BQ, BKV


# ---------------------------------------------------------------------------
# 5c. First-Class IndirectTileDomain Lowering (grouped_moe, paged_kv, ragged_ep)
# ---------------------------------------------------------------------------


def _lower_indirect_grouped_moe_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, weight_micro: CodecMicroProgram | None = None, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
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

    dyn_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(x_atom)[1], "X")]
    dyn_l.extend(_codec_air_dyn_args(weight_micro, "W_") if weight_micro is not None else [("buf_r", _atom_llvm_ty(w_atom)[1], "W")])
    dyn_l.extend([("buf_r", "i32", "EXPERT_OFFSETS"), ("buf_r", "i32", "TOKEN_INDICES"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O")])
    if plan.has_bias:
        dyn_l.append(("buf_r", "float", "BIAS"))
    dyn_args = tuple(dyn_l + [("lane", "", "lane"), ("group_u2", "", "group")])

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("col_idx", inter_dim), ("exp_idx", E)), do_pfx="do_exp")
    exp64 = em.zext32("%exp_idx", "exp64")
    r_start, r_end = em.load_g_i32("%EXPERT_OFFSETS", exp64, "rstart"), em.load_g_i32("%EXPERT_OFFSETS", em.i64_add(exp64, 1, "expp1"), "rend")
    lane2 = em.i32_shl("%lane", 1, "lane2") if weight_micro is not None else ""
    lane2_1 = em.i32_or(lane2, 1, "lane2_1") if weight_micro is not None else ""
    w_tg_lut = _preload_codec_lut_to_tg(em, weight_micro, "W_", max_bytes=_lut_preload_budget(tile_plan), pfx="mlut") if weight_micro is not None else None

    def _moe_dot(row_var: str, x_base64: str, pfx: str) -> str:
        if weight_micro is None:
            return _emit_contract_dot_f32(em, "%X", x_base64, 1, x_atom, "%W", em.linear_offset_i64([("%exp_idx", n_out * H), (row_var, H)], f"{pfx}_wb"), 1, w_atom, H, cooperative_simd=True, pfx=f"{pfx}_dot")
        return _emit_codec_dot_loop(em, "%X", x_base64, 1, x_atom, weight_micro, "W_", em.linear_offset_i64([("%exp_idx", n_out * h_blocks), (row_var, h_blocks)], f"{pfx}_wbb"), h_blocks, lane2, lane2_1, pfx, tg_lut_ptrs=w_tg_lut)

    def _tok_step(r_phi: str, _: tuple[str, ...]) -> None:
        x_base = em.linear_offset_i64([(em.load_g_i32("%TOKEN_INDICES", em.zext32(r_phi, "r64"), "tokid"), H)], "xb")
        if is_gated:
            val = _emit_gated_act_f32(em, _moe_dot("%col_idx", x_base, "gt"), _moe_dot(em.i32_add("%col_idx", inter_dim, "upcol"), x_base, "up"), act_str, "mglu")
        else:
            val = _moe_dot("%col_idx", x_base, "ln")
            if act_str in ("silu", "gelu", "relu", "tanh"):
                a_ir, val = _emit_scalar_epilogue_f32(val, EpilogueSpec(act=act_str), pfx=em.ssa("mact")[1:])
                em.emit_block(a_ir)
        val = _emit_fused_epilogue_f32(em, val, plan, bias_buf="%BIAS" if plan.has_bias else None, bias_idx64=em.linear_offset_i64([("%col_idx", 1)], "mbi") if plan.has_bias else None, pfx="mep")
        em.emit_if(em.i32_cmp("eq", "%lane", 0, "isl0"), lambda: em.store_elem_f32("%O", em.linear_offset_i64([(r_phi, inter_dim), ("%col_idx", 1)], "oi"), val, o_atom, "sto"), pfx="st_o")

    em.emit_for_loop(r_start, r_end, 1, _tok_step, pfx="r", done_lbl=ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_indirect_paged_kv_kernel(
    prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, kv_micro: CodecMicroProgram | None = None, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    ind = prog.indirect_domain
    if ind is None or ind.mode != "paged_kv":
        raise ValueError(f"Expected IndirectTileDomain(mode='paged_kv'), got {ind!r}")
    qk_node, pv_node, score_map = _extract_attn_contracts(prog, "paged_kv")
    meta = dict(prog.metadata)
    B = int(meta.get("batch_seqs", ind.group_count))
    Hq = int(meta.get("num_q_heads", max(1, int(prog.batch) // max(1, B))))
    Hkv = int(meta.get("num_kv_heads", Hq))
    gqa_ratio, total_bh = max(1, Hq // max(1, Hkv)), B * Hq
    Q_len, S_max, P = int(qk_node.m), int(meta.get("max_seq_len", qk_node.n)), int(ind.page_size)
    max_pages = int(meta.get("max_pages_per_seq", (S_max + P - 1) // P))
    D_k, D_v = int(meta.get("D_k", qk_node.k)), int(meta.get("D_v", pv_node.n))
    causal, window_size, save_lse = bool(meta.get("causal", True)), int(meta.get("window_size", 0)), _save_lse_flag(prog)
    if kv_micro is not None and (D_k <= 0 or (D_k % 64) != 0 or D_v <= 0 or (D_v % 64) != 0):
        raise ValueError(f"Codec-fused paged_kv requires D_k and D_v multiples of 64, got D_k={D_k}, D_v={D_v}")
    dk_blocks, dv_blocks = (D_k // 64, D_v // 64) if kv_micro is not None else (0, 0)

    q_atom, k_atom, v_atom, o_atom = qk_node.lhs.primary_atom, qk_node.rhs.primary_atom, pv_node.rhs.primary_atom, _out_atom(prog)
    kv_args = ([*_codec_air_dyn_args(kv_micro, "K_"), *_codec_air_dyn_args(kv_micro, "V_")] if kv_micro is not None
               else [("buf_r", _atom_llvm_ty(k_atom)[1], "K_CACHE"), ("buf_r", _atom_llvm_ty(v_atom)[1], "V_CACHE")])
    dyn_l: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q"), *kv_args, ("buf_r", "i32", "BLOCK_TABLES"), ("buf_r", "i32", "SEQ_LENS"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O")]
    if save_lse:
        dyn_l.append(("buf_w", "float", "LSE"))
    dyn_args = tuple(dyn_l + [("lane", "", "lane"), ("group_u2", "", "group")])

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("bh_idx", total_bh)), do_pfx="do_q")
    b_seq, hq_idx = _emit_udiv_urem_const(em, "%bh_idx", Hq, "bh")
    hkv_idx = _emit_udiv_urem_const(em, hq_idx, gqa_ratio, "gqa")[0] if gqa_ratio > 1 else hq_idx
    q_base, o_base, pt_b_base = em.linear_offset_i64([("%bh_idx", Q_len * D_k), ("%q_idx", D_k)], "qb"), em.linear_offset_i64([("%bh_idx", Q_len * D_v), ("%q_idx", D_v)], "ob"), em.linear_offset_i64([(b_seq, max_pages)], "ptb")

    sl_raw = em.load_g_i32("%SEQ_LENS", em.zext32(b_seq, "b64"), "slraw")
    sl_p0 = em.i32_sel(em.i32_cmp("sgt", sl_raw, 0, "slpos"), sl_raw, 0, "slp0")
    seq_len = em.i32_sel(em.i32_cmp("ule", sl_p0, S_max, "slle"), sl_p0, S_max, "seqlen")
    q_abs = em.i32_add("%q_idx", em.i32_sel(em.i32_cmp("uge", seq_len, Q_len, "geq"), em.i32_sub(seq_len, Q_len, "slsq", flags=""), 0, "bpos"), "qabs")
    k_end = em.i32_sel(em.i32_cmp("ult", (qa_p1 := em.i32_add(q_abs, 1, "qap1")), seq_len, "ltsl"), qa_p1, seq_len, "kend") if causal else seq_len
    if window_size > 0:
        k_start = em.i32_sel(em.i32_cmp("ugt", q_abs, window_size, "gtw"), em.i32_sub(q_abs, window_size, "qamw", flags=""), 0, "kstart")
        if not causal:
            qa_pw = em.i32_add(q_abs, window_size + 1, "qapw")
            k_end = em.i32_sel(em.i32_cmp("ult", qa_pw, k_end, "ltw"), qa_pw, k_end, "kendw")
    else:
        k_start = "0"

    m_slot, l_slot = em.alloca_f32(_NEG_SENTINEL_F32, "m_slot"), em.alloca_f32(_F32_ZERO, "l_slot")
    if kv_micro is not None:
        lane2, lane2_1 = em.i32_shl("%lane", 1, "lane2"), ""
        lane2_1 = em.i32_or(lane2, 1, "lane2_1")
        o_slots_a, o_slots_b = em.alloc_f32_slots(dv_blocks, "poa"), em.alloc_f32_slots(dv_blocks, "pob")
        lut_b = _lut_preload_budget(tile_plan)
        k_tg_lut, v_tg_lut = _preload_codec_lut_to_tg(em, kv_micro, "K_", max_bytes=lut_b, pfx="pklut"), _preload_codec_lut_to_tg(em, kv_micro, "V_", max_bytes=lut_b, pfx="pvlut")
        o_slots: list[str] = []
    else:
        lane2 = lane2_1 = ""
        o_slots_a, o_slots_b, k_tg_lut, v_tg_lut = [], [], None, None
        o_slots = em.alloc_f32_slots((D_v + 31) // 32, "po")

    pg_start = "0" if k_start == "0" else _emit_udiv_urem_const(em, k_start, P, "pgs")[0]
    pg_has = em.i32_cmp("ugt", k_end, k_start, "pghas")
    pg_last, _ = _emit_udiv_urem_const(em, em.i32_sel(pg_has, em.i32_sub(k_end, 1, "kem1", flags=""), 0, "kes"), P, "pgl")
    pg_end = em.i32_sel(pg_has, em.i32_add(pg_last, 1, "pgp1"), pg_start, "pgend")

    def _page_step(pg_phi: str, _: tuple[str, ...]) -> None:
        phys_pg = em.load_g_i32("%BLOCK_TABLES", em.i64_offset(pt_b_base, pg_phi, 1, "pti"), "physpg")
        pg_kbase, slot_pg_base = em.i32_mul(pg_phi, P, "pgkb"), em.linear_offset_i64([(phys_pg, Hkv * P), (hkv_idx, P)], "spgb")
        def _slot_step(po_phi: str, __: tuple[str, ...]) -> None:
            k_pos = em.i32_add(pg_kbase, po_phi, "kpos")
            k_valid = em.i32_cmp("ult", k_pos, k_end, "klt")
            if k_start != "0":
                k_valid = em.i1_and(em.i32_cmp("uge", k_pos, k_start, "kge"), k_valid, "kval")
            def _do_slot() -> None:
                slot64 = em.i64_add(slot_pg_base, em.zext32(po_phi, "po64"), "slot64")
                if kv_micro is not None:
                    score = _emit_codec_qk_dot(em, q_base, q_atom, kv_micro, em.i64_mul(slot64, dk_blocks, "pkbb"), dk_blocks, lane2, lane2_1, "pqk", tg_lut_ptrs=k_tg_lut)
                else:
                    score = _emit_contract_dot_f32(em, "%Q", q_base, 1, q_atom, "%K_CACHE", em.i64_mul(slot64, D_k, "pkrb"), 1, k_atom, D_k, cooperative_simd=True, pfx="pqk")
                if score_map is not None:
                    score = _emit_map_coord_value_f32(em, score_map, score, "psmod")
                m_new, l_new, alpha, p_val = _emit_online_softmax_step(em, em.load_slot(m_slot, "pmo"), em.load_slot(l_slot, "plo"), score, "psm")
                em.store_slot(m_slot, m_new); em.store_slot(l_slot, l_new)
                if kv_micro is not None:
                    _emit_codec_pv_accum(em, kv_micro, em.i64_mul(slot64, dv_blocks, "pvbb"), dv_blocks, o_slots_a, o_slots_b, alpha, p_val, "ppv", tg_lut_ptrs=v_tg_lut)
                else:
                    _emit_pv_strided_accum(em, "%V_CACHE", em.i64_mul(slot64, D_v, "pvrb"), v_atom, D_v, o_slots, alpha, p_val, "ppv")
            em.emit_if(k_valid, _do_slot, pfx="po")
        em.emit_for_loop(0, P, 1, _slot_step, pfx="po")

    em.emit_for_loop(pg_start, pg_end, 1, _page_step, pfx="pg")
    _emit_softmax_finalize(
        em, em.load_slot(m_slot, "mfin"), em.load_slot(l_slot, "lfin"), "%O", o_base, o_atom, D_v, save_lse, "%LSE",
        lambda: em.linear_offset_i64([("%bh_idx", Q_len), ("%q_idx", 1)], "plsei"), ret_blk, plan,
        o_slots=None if kv_micro is not None else o_slots,
        o_slots_ab=(o_slots_a, o_slots_b, dv_blocks, lane2, lane2_1) if kv_micro is not None else None,
        pfx="post",
    )
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_indirect_ragged_ep_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    ind = prog.indirect_domain
    if ind is None or ind.mode != "ragged_ep":
        raise ValueError(f"Expected IndirectTileDomain(mode='ragged_ep'), got {ind!r}")
    meta = dict(prog.metadata)
    T, H = int(meta.get("max_tokens", prog.m)), int(meta.get("hidden_dim", prog.n))
    R, K_top = int(meta.get("num_ranks", ind.group_count)), int(meta.get("top_k", 1))
    total_routed = int(meta.get("total_routed", T * K_top))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    x_dty, o_dty = _atom_llvm_ty(x_atom)[1], _atom_llvm_ty(o_atom)[1]
    is_disp = ind.direction == "dispatch"

    em = _AirFuncEmitter(kernel_name)
    dyn_args = ((("buf_r", x_dty, "X"), ("buf_r", "i32", "RANK_OFFSETS"), ("buf_r", "i32", "DISPATCH_IDX")) if is_disp
                else (("buf_r", x_dty, "X_ROUTED"), ("buf_r", "i32", "COMBINE_IDX"), ("buf_r", "float", "WEIGHTS"))) + (("buf_w", o_dty, "Y"), ("lane", "", "lane"), ("group_u2", "", "group"))
    g1_nm, g1_lim = ("r_idx", R) if is_disp else ("t_idx", T)
    em.emit(f"  %h_blk = extractelement <2 x i32> %group, i64 0\n  %{g1_nm} = extractelement <2 x i32> %group, i64 1\n  %h_idx = add nuw i32 {em.i32_shl('%h_blk', 5, 'hb')}, %lane")
    do_blk, ret_blk = em.lbl("do_ep"), em.lbl("ret")
    em.cbr(em.i1_and(em.i32_cmp("ult", "%h_idx", H, "hok"), em.i32_cmp("ult", f"%{g1_nm}", g1_lim, "g1ok"), "epok"), do_blk, ret_blk)
    em.label(do_blk)
    h64 = em.zext32("%h_idx", "h64")

    if is_disp:
        r64 = em.zext32("%r_idx", "r64")
        s_start, s_end = em.load_g_i32("%RANK_OFFSETS", r64, "sstart"), em.load_g_i32("%RANK_OFFSETS", em.i64_add(r64, 1, "rp1"), "send")
        def _disp_step(s_phi: str, _: tuple[str, ...]) -> None:
            s64 = em.zext32(s_phi, "s64")
            src_tok = em.load_g_i32("%DISPATCH_IDX", s64, "srctok")
            def _copy() -> None:
                xv = _emit_fused_epilogue_f32(em, em.load_elem_f32("%X", em.i64_add(em.i64_mul(em.zext32(src_tok, "src64"), H, "xro"), h64, "xi"), x_atom, "dx"), plan, pfx="dep")
                em.store_elem_f32("%Y", em.i64_add(em.i64_mul(s64, H, "yro"), h64, "yi"), xv, o_atom, "dy")
            em.emit_if(em.i32_cmp("ult", src_tok, T, "tokok"), _copy, pfx="cp")
        em.emit_for_loop(s_start, s_end, 1, _disp_step, pfx="s", done_lbl=ret_blk)
        return em.finish_kernel(dyn_args, ret_blk)

    tk_base, acc_slot = em.linear_offset_i64([("%t_idx", K_top)], "tkb"), em.alloca_f32(_F32_ZERO, "acc_slot")
    def _comb_step(k_phi: str, _: tuple[str, ...]) -> None:
        ci = em.i64_add(tk_base, em.zext32(k_phi, "k64"), "ci")
        slot = em.load_g_i32("%COMBINE_IDX", ci, "slot")
        def _add() -> None:
            wv, xv = em.load_elem_f32("%WEIGHTS", ci, TensorAtom.FP32, "wv"), em.load_elem_f32("%X_ROUTED", em.i64_add(em.i64_mul(em.zext32(slot, "sl64"), H, "xro"), h64, "xi"), x_atom, "cx")
            em.store_slot(acc_slot, em.f32_fma(em.load_slot(acc_slot, "ac"), wv, xv, "acn"))
        em.emit_if(em.i32_cmp("ult", slot, total_routed, "slok"), _add, pfx="ka")
    em.emit_for_loop(0, K_top, 1, _comb_step, pfx="k")
    em.store_elem_f32("%Y", em.linear_offset_i64([("%t_idx", H), ("%h_idx", 1)], "yi"), _emit_fused_epilogue_f32(em, em.load_slot(acc_slot, "finv"), plan, pfx="cep"), o_atom, "cy")
    em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
# 5d. 2-Stage Split-Reduction Lowerers (Split-K GEMM, Split-KV FlashDecoding, Split-Vocab LSE)
# ---------------------------------------------------------------------------


def _lower_split_c0_stage1_kernel(
    prog: TileMonoidProgram, kernel_name: str, *, weight_micro: CodecMicroProgram | None = None, tile_plan: ParetoTilePlan | None = None,
) -> tuple[AirKernelSpec, str]:
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"Split-K Stage 1 program {prog.name!r} has no ContractNode in fold.body")
    cn, meta = contracts[0], dict(prog.metadata)
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    splits = max(1, int(meta.get("split_factor", prog.selected_plan.split_factor if prog.selected_plan is not None else prog.fold.split_factor)))
    if tile_plan is not None and int(tile_plan.split_factor) > 1 and int(tile_plan.split_factor) != splits:
        raise ValueError(f"Split-K Stage 1 split_factor mismatch: prog={splits} vs tile_plan={tile_plan.split_factor}")
    a_atom, b_atom = cn.lhs.primary_atom, cn.rhs.primary_atom
    (sa_b, sa_m, sa_k), (sb_b, sb_n, sb_k) = _resolve_ab_strides(prog, cn, M, N, K)
    is_codec = weight_micro is not None
    if is_codec and (K <= 0 or (K % 64) != 0):
        raise ValueError(f"Codec-fused Split-K Stage 1 requires K > 0 and K % 64 == 0, got K={K}")

    b_args = _codec_air_dyn_args(weight_micro, "W_") if weight_micro is not None else [("buf_r", _atom_llvm_ty(b_atom)[1], "B")]
    dyn_args: tuple[tuple[str, str, str], ...] = (("buf_r", _atom_llvm_ty(a_atom)[1], "A"), *b_args, ("buf_w", "float", "PARTIAL"), ("lane", "", "lane"), ("group_u3", "", "group"))
    em = _AirFuncEmitter(kernel_name)
    em.emit(f"  %m_idx = extractelement <3 x i32> %group, i64 0\n  %{'n_idx' if is_codec else 'n_blk'} = extractelement <3 x i32> %group, i64 1\n  %bs_idx = extractelement <3 x i32> %group, i64 2\n  %b_idx = udiv i32 %bs_idx, {splits}\n  %s_idx = urem i32 %bs_idx, {splits}")
    if not is_codec:
        em.emit(f"  %n_idx = add nuw i32 {em.i32_shl('%n_blk', 5, 'nb')}, %lane")
    do_work, ret_blk = em.lbl("do_s1"), em.lbl("ret")
    em.cbr(em.i1_and(em.i1_and(em.i32_cmp("ult", "%m_idx", M, "mok"), em.i32_cmp("ult", "%n_idx", N, "nok"), "mn"), em.i32_cmp("ult", "%b_idx", B, "bok"), "all"), do_work, ret_blk)
    em.label(do_work)

    a_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab"), _layout_offset_elems(cn.lhs.layout), "abo")
    p_idx = em.linear_offset_i64([("%b_idx", splits * M * N), ("%s_idx", M * N), ("%m_idx", N), ("%n_idx", 1)], "pi")
    if weight_micro is not None:
        n_blocks = K // 64
        bps = max(1, math.ceil(n_blocks / splits))
        kb_sraw = em.i32_mul("%s_idx", bps, "kbs_raw")
        kb_start = em.i32_sel(em.i32_cmp("ult", kb_sraw, n_blocks, "kbs_lt"), kb_sraw, n_blocks, "kb_s")
        kb_eraw = em.i32_add(kb_start, bps, "kbe_raw")
        kb_end = em.i32_sel(em.i32_cmp("ult", kb_eraw, n_blocks, "kbe_lt"), kb_eraw, n_blocks, "kb_e")
        lane2 = em.i32_shl("%lane", 1, "lane2")
        tg_lut = _preload_codec_lut_to_tg(em, weight_micro, "W_", max_bytes=_lut_preload_budget(tile_plan), pfx="sklut")
        raw_v = _emit_codec_dot_loop(em, "%A", a_base, sa_k, a_atom, weight_micro, "W_", em.linear_offset_i64([("%b_idx", N * n_blocks), ("%n_idx", n_blocks)], "wbb"), kb_end, lane2, em.i32_or(lane2, 1, "lane2_1"), "skcd", kb_start=kb_start, tg_lut_ptrs=tg_lut)
        val = _emit_apply_maps_f32(em, maps, raw_v, "s1mc")
        em.emit_if(em.i32_cmp("eq", "%lane", 0, "isl0"), lambda: em.store_elem_f32("%PARTIAL", p_idx, val, TensorAtom.FP32, "stp"), pfx="stp0", done_lbl=ret_blk)
    else:
        k_start, k_end = _emit_split_chunk_bounds(em, "%s_idx", max(1, int(meta.get("split_chunk", math.ceil(K / splits)))), K, "k")
        b_base = em.i64_add_const(em.linear_offset_i64([("%b_idx", sb_b), ("%n_idx", sb_n)], "bb"), _layout_offset_elems(cn.rhs.layout), "bbo")
        val = _emit_apply_maps_f32(em, maps, _emit_contract_dot_f32(em, "%A", a_base, sa_k, a_atom, "%B", b_base, sb_k, b_atom, k_end, k_start=k_start, pfx="sk"), "s1mc")
        em.store_elem_f32("%PARTIAL", p_idx, val, TensorAtom.FP32, "stp"); em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c0_stage2_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    B, M, N = int(prog.batch), int(prog.m), int(prog.n)
    splits = max(1, int(dict(prog.metadata).get("split_factor", prog.fold.domain_extent)))
    o_atom = _out_atom(prog)
    o_dty = _atom_llvm_ty(o_atom)[1]
    o_st = _unpack_3d_strides(prog.epilogue.out_type.layout if prog.epilogue.out_type else None, M * N, N, 1)
    dyn_args = _c0_epilogue_dyn_args([("buf_r", "float", "PARTIAL"), ("buf_w", o_dty, "O")], plan, o_dty, [("lane", "", "lane"), ("group_u3", "", "group")])
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("n_blk", None), ("b_idx", B)), do_pfx="do_row")

    def _combine_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.i32_cmp("ult", n_var, N, f"{pfx}_nok")
        def _body() -> str:
            base_mn = em.linear_offset_i64([("%b_idx", splits * M * N), ("%m_idx", N), (n_var, 1)], f"{pfx}_pb")
            (acc,) = em.emit_for_loop(0, splits, 1, lambda s, c: (em.f32_add(c[0], em.load_elem_f32("%PARTIAL", em.i64_offset(base_mn, s, M * N, f"{pfx}_pi"), TensorAtom.FP32, f"{pfx}_p"), f"{pfx}_an"),), carried=(("a", "float", _F32_ZERO),), pfx=f"{pfx}_s")
            return _emit_c0_epilogue_for_col(em, acc, (), plan, n_var, o_st, o_atom, f"{pfx}_ep")
        return em.emit_if_val(n_ok, _body, _F32_ZERO, pfx=pfx), n_ok

    so_b, so_m, so_n = o_st
    _emit_c0_col_dispatch_and_store(em, plan, _combine_col, lambda nv, vf, pf: em.store_elem_f32("%O", em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (nv, so_n)], f"{pf}_oi"), vf, o_atom, pf, coherent=plan.direct_ring_publish), ret_blk)
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c1_softmax_stage2_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan) -> tuple[AirKernelSpec, str]:
    meta = dict(prog.metadata)
    B, Q_len, D_v = int(prog.batch), int(prog.m), int(meta.get("D_v", prog.n))
    splits = max(1, int(meta.get("split_factor", prog.fold.domain_extent)))
    save_lse, o_atom = _save_lse_flag(prog), _out_atom(prog)
    dyn_l: list[tuple[str, str, str]] = [("buf_r", "float", "PARTIAL_O"), ("buf_r", "float", "PARTIAL_LSE"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O")]
    if save_lse:
        dyn_l.append(("buf_w", "float", "LSE"))
    dyn_args = tuple(dyn_l + [("lane", "", "lane"), ("group_u2", "", "group")])

    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("q_idx", Q_len), ("b_idx", B)), do_pfx="do_q")
    po_b_base, pl_b_base, o_base = em.linear_offset_i64([("%b_idx", splits * Q_len * D_v), ("%q_idx", D_v)], "pob"), em.linear_offset_i64([("%b_idx", splits * Q_len), ("%q_idx", 1)], "plb"), em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")
    o_slots = em.alloc_f32_slots((D_v + 31) // 32, "o_reg")

    def _s_step(s_phi: str, carried: tuple[str, ...]) -> tuple[str, str]:
        m_cur, l_cur = carried
        s64 = em.zext32(s_phi, "s64")
        lse_s = em.load_elem_f32("%PARTIAL_LSE", em.i64_add(pl_b_base, em.i64_mul(s64, Q_len, "plo"), "pli"), TensorAtom.FP32, "lses")
        def _combine() -> tuple[str, str]:
            m_new, l_new, alpha, w_s = _emit_online_softmax_step(em, m_cur, l_cur, lse_s, "cb")
            _emit_pv_strided_accum(em, "%PARTIAL_O", em.i64_add(po_b_base, em.i64_mul(s64, Q_len * D_v, "poso"), "porow"), TensorAtom.FP32, D_v, o_slots, alpha, w_s, "cb")
            return m_new, l_new
        res = em.emit_if_vals(_emit_lse_valid_i1(em, lse_s, "true", "sv"), _combine, (("float", m_cur), ("float", l_cur)), pfx="sg")
        return res[0], res[1]

    m_fin, l_fin = em.emit_for_loop(0, splits, 1, _s_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO)), pfx="s")
    _emit_softmax_finalize(em, m_fin, l_fin, "%O", o_base, o_atom, D_v, save_lse, "%LSE", lambda: em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei"), ret_blk, plan, o_slots=o_slots, pfx="ost")
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c1_lse_stage1_kernel(prog: TileMonoidProgram, kernel_name: str) -> tuple[AirKernelSpec, str]:
    contracts, maps = _find_nodes(prog.fold)
    meta = dict(prog.metadata)
    B, M, dom_n = int(prog.batch), int(prog.m), int(prog.fold.domain_extent)
    splits = max(1, int(meta.get("split_factor", prog.selected_plan.split_factor if prog.selected_plan is not None else prog.fold.split_factor)))
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(3, (("m_idx", M), ("s_idx", splits), ("b_idx", B)), do_pfx="do_row")
    dyn_args, x_atom, base = _lse_args_and_base(em, prog, contracts, M, dom_n, "PARTIAL_LSE", 3)
    v_start, v_end = _emit_split_chunk_bounds(em, "%s_idx", max(1, int(meta.get("split_chunk", math.ceil(dom_n / splits)))), dom_n, "v")
    pl_idx = em.linear_offset_i64([("%b_idx", splits * M), ("%s_idx", M), ("%m_idx", 1)], "pli")
    _emit_c1_lse_fold_and_store(em, em.i32_add(v_start, "%lane", "j_init"), v_end, lambda j: _emit_lse_leaf_from_fold(em, j, contracts, maps, base, x_atom, "slse"), "%PARTIAL_LSE", pl_idx, ret_blk, "slse")
    return em.finish_kernel(dyn_args, ret_blk)


def _lower_split_c1_lse_stage2_kernel(prog: TileMonoidProgram, kernel_name: str) -> tuple[AirKernelSpec, str]:
    B, M = int(prog.batch), int(prog.m)
    splits = max(1, int(dict(prog.metadata).get("split_factor", prog.fold.domain_extent)))
    dyn_args = (("buf_r", "float", "PARTIAL_LSE"), ("buf_w", "float", "LSE"), ("lane", "", "lane"), ("group_u2", "", "group"))
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("m_idx", M), ("b_idx", B)), do_pfx="do_row")
    pl_base, row_flat = em.linear_offset_i64([("%b_idx", splits * M), ("%m_idx", 1)], "plb"), em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
    _emit_c1_lse_fold_and_store(em, "%lane", splits, lambda s: (em.load_elem_f32("%PARTIAL_LSE", em.i64_offset(pl_base, s, M, "pidx"), TensorAtom.FP32, "pe"), "true"), "%LSE", row_flat, ret_blk, "s2lse")
    return em.finish_kernel(dyn_args, ret_blk)


# ---------------------------------------------------------------------------
# 6. SIMT Primitives (RMSNorm fwd/bwd, Pointwise, RoPE, ReprConvert, RecurrentCarry)
# ---------------------------------------------------------------------------


def _emit_block_quant_pair(em: _AirFuncEmitter, v0: str, v1: str, qmax: float, s_buf: str, s_idx64: str, pfx: str = "bq") -> tuple[str, str]:
    ml = em.air_fmax(em.air_f32("fast_fabs", v0, pfx=f"{pfx}_a0"), em.air_f32("fast_fabs", v1, pfx=f"{pfx}_a1"), f"{pfx}_ml")
    sc = em.f32_mul(em.air_fmax(em.air_f32("simd_max", ml, attr="#15", pfx=f"{pfx}_mb"), _EPS_SAFE_F32, f"{pfx}_ms"), _f32_llvm_hex(1.0 / qmax), f"{pfx}_sc")
    inv_s = em.f32_div(_F32_ONE, sc, f"{pfx}_is")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), lambda: em.store_elem_f32(s_buf, s_idx64, sc, TensorAtom.FP32, f"{pfx}_st"), pfx=f"{pfx}_s")
    return em.f32_mul(v0, inv_s, f"{pfx}_q0"), em.f32_mul(v1, inv_s, f"{pfx}_q1")


def _reject_unsupported_simt_epilogue(kind: str, prog: TileMonoidProgram, plan: CanonicalEpiloguePlan, *, allowed_op_kinds: frozenset[str] = frozenset(), allow_fwht: bool = False) -> CanonicalEpiloguePlan:
    for bad, msg in (
        (plan.scale != 1.0, f"scale={plan.scale!r}"), (bool(plan.act), f"act={plan.act!r}"),
        (plan.softcap != 0.0, f"softcap={plan.softcap!r}"), (plan.has_bias, "bias"),
        (plan.has_residual, f"residual/beta={plan.beta!r}"), (plan.direct_ring_publish, "direct_ring_publish"),
        (not allow_fwht and plan.emit_fwht64, "FWHT64 epilogue"),
    ):
        if bad:
            raise ValueError(f"{kind} kernel ({prog.name!r}) does not support fused epilogue {msg}")
    bad_ops = tuple(k for k in plan.op_kinds if k not in allowed_op_kinds)
    if bad_ops:
        raise ValueError(f"{kind} kernel ({prog.name!r}) does not support fused epilogue ops={bad_ops!r}")
    return plan


def _rms_norm_common_meta(prog: TileMonoidProgram, tile_plan: ParetoTilePlan | None, label: str) -> tuple[int, int, int, int, int, float, bool]:
    if tile_plan is None or int(tile_plan.num_subgroups) <= 0:
        raise ValueError(f"{label} kernel ({prog.name!r}) requires a solved ParetoTilePlan with num_subgroups > 0; refusing hardcoded default")
    nsg = int(tile_plan.num_subgroups)
    if nsg not in (1, 2, 4, 8):
        raise ValueError(f"{label} kernel ({prog.name!r}) requires num_subgroups in (1, 2, 4, 8), got {nsg}")
    B, R, D = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.n))
    meta, ep_p = dict(prog.metadata), dict(prog.epilogue.params)
    return nsg, nsg * 32, B, R, D, float(meta.get("eps", ep_p.get("eps", 1e-6))), bool(meta.get("gemma_offset", ep_p.get("gemma_offset", False)))


def _parse_streaming_ext_meta(meta: Mapping[str, Any], dim: int, label: str) -> tuple[tuple[int, int], int]:
    raw_rp = meta.get("radix_pack", (1, 1))
    rp = (int(raw_rp[0]), int(raw_rp[1])) if isinstance(raw_rp, (tuple, list)) and len(raw_rp) == 2 else (1, 1)
    if rp != (1, 1) and (rp[0] < 1 or rp[0] > 3 or rp[1] < 2 or rp[1] > 64):
        raise ValueError(f"{label} unsupported radix_pack={rp!r}; expected (1, 1) or valid carry-free (row_pack, base_a)")
    k_hi = max(0, int(meta.get("outlier_split_k", 0) or 0))
    if k_hi > 0 and (k_hi >= dim or ((dim - k_hi) % 64) != 0):
        raise ValueError(f"{label} requires 0 < outlier_split_k < dim and (dim - outlier_split_k) % 64 == 0, got dim={dim}, outlier_split_k={k_hi}")
    return rp, k_hi


def _emit_wg_max_f32(em: _AirFuncEmitter, val: str, nsg: int, sm_mx: str, pfx: str) -> str:
    sg_mx = em.op(f"{pfx}_sg", f"call fast float @air.simd_max.f32(float {val}) #15")
    if nsg == 1:
        return sg_mx
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), lambda: em.tg_store_f32(sm_mx, nsg, em.zext32("%sg", f"{pfx}_s64"), sg_mx, f"{pfx}_st"), pfx=f"{pfx}_w")
    em.barrier()
    lt_m = em.i32_cmp("ult", "%lane", nsg, f"{pfx}_lt")
    m_raw = em.tg_load_f32(sm_mx, nsg, em.zext32(em.i32_sel(lt_m, "%lane", 0, f"{pfx}_mi"), f"{pfx}_m64"), f"{pfx}_ld")
    return em.op(f"{pfx}_tot", f"call fast float @air.simd_max.f32(float {em.f32_sel(lt_m, m_raw, _F32_ZERO, f'{pfx}_mv')}) #15")


def _emit_ternary_quant_pack_i8(em: _AirFuncEmitter, y0: str, inv_thr0: str, y1: str, inv_thr1: str, has_r1: str, pfx: str, *, base_a: int = 8) -> tuple[str, str, str, str, str]:
    neg1, pos1 = _f32_llvm_hex(-1.0), _F32_ONE
    q0_f = em.op(f"{pfx}_q0f", f"call fast float @air.fast_clamp.f32(float {em.air_f32('fast_rint', em.f32_mul(y0, inv_thr0, f'{pfx}_s0'), pfx=f'{pfx}_r0')}, float {neg1}, float {pos1}) #11")
    q1_raw = em.op(f"{pfx}_q1r", f"call fast float @air.fast_clamp.f32(float {em.air_f32('fast_rint', em.f32_mul(y1, inv_thr1, f'{pfx}_s1'), pfx=f'{pfx}_r1')}, float {neg1}, float {pos1}) #11")
    q1_f = em.f32_sel(has_r1, q1_raw, _F32_ZERO, f"{pfx}_q1f")
    q0_i = em.op(f"{pfx}_q0i", f"call i8 @air.convert.s.i8.f.f32(float {q0_f}) #11")
    q1_i = em.op(f"{pfx}_q1i", f"call i8 @air.convert.s.i8.f.f32(float {q1_f}) #11")
    ba = max(2, int(base_a))
    if (ba & (ba - 1)) == 0:
        q1_s = em.op(f"{pfx}_q1s", f"shl i8 {q1_i}, {ba.bit_length() - 1}")
    else:
        q1_s = em.op(f"{pfx}_q1s", f"mul i8 {q1_i}, {ba}")
    pk = em.op(f"{pfx}_pk", f"add i8 {q0_i}, {q1_s}")
    return pk, q0_f, q1_f, em.air_f32("fast_fabs", q0_f, pfx=f"{pfx}_aq0"), em.air_f32("fast_fabs", q1_f, pfx=f"{pfx}_aq1")


def _lower_rms_norm_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    cep = _reject_unsupported_simt_epilogue("rms_norm", prog, plan, allowed_op_kinds=_RMS_NORM_ALLOWED_OP_KINDS, allow_fwht=True)
    nsg, max_wg, B, R, D, eps, gemma = _rms_norm_common_meta(prog, tile_plan, "rms_norm")
    meta = dict(prog.metadata)
    radix_pack, outlier_split_k = _parse_streaming_ext_meta(meta, D, f"rms_norm ({prog.name!r})")
    q_a_max = max(1, min(127, int(meta.get("q_a_max", 127) or 127)))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    w_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else x_atom
    do_fwht, do_qi8 = bool(plan.emit_fwht64), bool(_out_atom(prog, x_atom) == TensorAtom.INT8_SYM or ("quant_i8" in cep.op_kinds) or radix_pack[0] > 1 or outlier_split_k > 0)
    o_atom = TensorAtom.INT8_SYM if do_qi8 else _out_atom(prog, x_atom)
    t_init, t_step = ("%tid", max_wg) if nsg > 1 else ("%lane", 32)
    inv_d_hex = _f32_llvm_hex(1.0 / float(D))

    if radix_pack[0] == 2:
        R_pk = (R + 1) // 2
        vec2 = (x_atom == TensorAtom.BF16) and (w_atom == TensorAtom.BF16) and ((D % 2) == 0) and ((R % 2) == 0)
        args_rp = [("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", _atom_llvm_ty(w_atom)[1], "W"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SX")]
        args_rp += [("tid", "", "tid"), ("group_u2", "", "group")] if nsg > 1 else [("lane", "", "lane"), ("group_u2", "", "group")]
        em = _AirFuncEmitter(kernel_name)
        sm_r = tuple(em.add_tg_array(f"rms_rp{i}", nsg, "float") for i in range(4)) if nsg > 1 else ("", "", "", "")
        ret_blk = em.extract_group_and_guard(2, (("pair_idx", R_pk), ("b_idx", B)), do_pfx="do_rmsrp")
        if nsg > 1:
            em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
        row0 = em.i32_shl("%pair_idx", 1, "r0")
        row1 = em.i32_or(row0, 1, "r1")
        has_r1 = em.i32_cmp("ult", row1, R, "hr1")
        rbase0 = em.linear_offset_i64([("%b_idx", R * D), (row0, D)], "rb0")
        rbase1 = em.linear_offset_i64([("%b_idx", R * D), (row1, D)], "rb1")
        pbase = em.linear_offset_i64([("%b_idx", R_pk * D), ("%pair_idx", D)], "pb")

        if vec2:
            t_init2 = em.i32_shl(t_init, 1, "t2")
            t_step2 = t_step * 2
            def _rp_p1(k: str, c: tuple[str, ...]) -> tuple[str, str, str, str]:
                wa, wb = _load_bf16_pair_f32(em, "%W", em.zext32(k, "wi"), "w")
                wea = em.f32_add(wa, _F32_ONE, "wga") if gemma else wa
                web = em.f32_add(wb, _F32_ONE, "wgb") if gemma else wb
                x0a, x0b = _load_bf16_pair_f32(em, "%X", em.i64_offset(rbase0, k, 1, "x0i"), "x0")
                x1a, x1b = _load_bf16_pair_f32(em, "%X", em.i64_offset(rbase1, k, 1, "x1i"), "x1")
                x1a = em.f32_sel(has_r1, x1a, _F32_ZERO, "x1as")
                x1b = em.f32_sel(has_r1, x1b, _F32_ZERO, "x1bs")
                sq0 = em.f32_fma(em.f32_fma(c[0], x0a, x0a, "sq0a"), x0b, x0b, "sq0b")
                ab0 = em.f32_add(em.f32_add(c[1], em.air_f32("fast_fabs", em.f32_mul(x0a, wea, "xw0a"), pfx="ax0a"), "ab0a"), em.air_f32("fast_fabs", em.f32_mul(x0b, web, "xw0b"), pfx="ax0b"), "ab0b")
                sq1 = em.f32_fma(em.f32_fma(c[2], x1a, x1a, "sq1a"), x1b, x1b, "sq1b")
                ab1 = em.f32_add(em.f32_add(c[3], em.air_f32("fast_fabs", em.f32_mul(x1a, wea, "xw1a"), pfx="ax1a"), "ab1a"), em.air_f32("fast_fabs", em.f32_mul(x1b, web, "xw1b"), pfx="ax1b"), "ab1b")
                return sq0, ab0, sq1, ab1
            sq0, ab0, sq1, ab1 = em.emit_for_loop(t_init2, D, t_step2, _rp_p1, carried=(("sq0", "float", _F32_ZERO), ("ab0", "float", _F32_ZERO), ("sq1", "float", _F32_ZERO), ("ab1", "float", _F32_ZERO)), pfx="rp1")
        else:
            def _rp_p1(k: str, c: tuple[str, ...]) -> tuple[str, str, str, str]:
                wv = em.load_elem_f32("%W", em.zext32(k, "wi"), w_atom, "w")
                we = em.f32_add(wv, _F32_ONE, "wg") if gemma else wv
                x0 = em.load_elem_f32("%X", em.i64_offset(rbase0, k, 1, "x0i"), x_atom, "x0")
                x1 = em.emit_if_val(has_r1, lambda: em.load_elem_f32("%X", em.i64_offset(rbase1, k, 1, "x1i"), x_atom, "x1"), _F32_ZERO, pfx="lx1")
                return (
                    em.f32_fma(c[0], x0, x0, "sq0"),
                    em.f32_add(c[1], em.air_f32("fast_fabs", em.f32_mul(x0, we, "xw0"), pfx="ax0"), "ab0"),
                    em.f32_fma(c[2], x1, x1, "sq1"),
                    em.f32_add(c[3], em.air_f32("fast_fabs", em.f32_mul(x1, we, "xw1"), pfx="ax1"), "ab1"),
                )
            sq0, ab0, sq1, ab1 = em.emit_for_loop(t_init, D, t_step, _rp_p1, carried=(("sq0", "float", _F32_ZERO), ("ab0", "float", _F32_ZERO), ("sq1", "float", _F32_ZERO), ("ab1", "float", _F32_ZERO)), pfx="rp1")
        inv_rms0 = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(_emit_wg_sum_f32(em, sq0, nsg, sm_r[0], "s0"), inv_d_hex, "ms0"), _f32_llvm_hex(eps), "me0"), pfx="ir0")
        inv_rms1 = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(_emit_wg_sum_f32(em, sq1, nsg, sm_r[1], "s1"), inv_d_hex, "ms1"), _f32_llvm_hex(eps), "me1"), pfx="ir1")
        inv_thr0 = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(em.f32_mul(_emit_wg_sum_f32(em, ab0, nsg, sm_r[2], "a0"), inv_d_hex, "ma0"), inv_rms0, "t0"), _EPS_SAFE_F32, "ts0"), "it0")
        inv_thr1 = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(em.f32_mul(_emit_wg_sum_f32(em, ab1, nsg, sm_r[3], "a1"), inv_d_hex, "ma1"), inv_rms1, "t1"), _EPS_SAFE_F32, "ts1"), "it1")
        if nsg > 1:
            em.barrier()

        if vec2:
            def _rp_p2(k: str, c: tuple[str, ...]) -> tuple[str, str, str, str]:
                wa, wb = _load_bf16_pair_f32(em, "%W", em.zext32(k, "wi2"), "w2")
                wea = em.f32_add(wa, _F32_ONE, "wg2a") if gemma else wa
                web = em.f32_add(wb, _F32_ONE, "wg2b") if gemma else wb
                x0a, x0b = _load_bf16_pair_f32(em, "%X", em.i64_offset(rbase0, k, 1, "x0i2"), "x02")
                x1a, x1b = _load_bf16_pair_f32(em, "%X", em.i64_offset(rbase1, k, 1, "x1i2"), "x12")
                y0a, y0b = em.f32_mul(em.f32_mul(x0a, inv_rms0, "yn0a"), wea, "y0a"), em.f32_mul(em.f32_mul(x0b, inv_rms0, "yn0b"), web, "y0b")
                y1a, y1b = em.f32_mul(em.f32_mul(x1a, inv_rms1, "yn1a"), wea, "y1a"), em.f32_mul(em.f32_mul(x1b, inv_rms1, "yn1b"), web, "y1b")
                pka, q0a, q1a, aq0a, aq1a = _emit_ternary_quant_pack_i8(em, y0a, inv_thr0, y1a, inv_thr1, has_r1, "rqa", base_a=radix_pack[1])
                pkb, q0b, q1b, aq0b, aq1b = _emit_ternary_quant_pack_i8(em, y0b, inv_thr0, y1b, inv_thr1, has_r1, "rqb", base_a=radix_pack[1])
                pka16 = em.op("pka16", f"zext i8 {pka} to i16")
                pkb16 = em.op("pkb16", f"zext i8 {pkb} to i16")
                pk16 = em.op("pk16", f"or i16 {pka16}, {em.op('pkbsh', f'shl nuw i16 {pkb16}, 8')}")
                poff = em.i64_offset(pbase, k, 1, "pi")
                yp = em.op("yp", f"getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 {poff}")
                yp16 = em.op("yp16", f"bitcast i8 addrspace(1)* {yp} to i16 addrspace(1)*")
                em.emit(f"  store i16 {pk16}, i16 addrspace(1)* {yp16}, align 2")
                return (
                    em.f32_fma(em.f32_fma(c[0], y0a, q0a, "d0a"), y0b, q0b, "d0b"),
                    em.f32_add(em.f32_add(c[1], aq0a, "c0a"), aq0b, "c0b"),
                    em.f32_fma(em.f32_fma(c[2], y1a, q1a, "d1a"), y1b, q1b, "d1b"),
                    em.f32_add(em.f32_add(c[3], aq1a, "c1a"), aq1b, "c1b"),
                )
            d0, c0_s, d1, c1_s = em.emit_for_loop(t_init2, D, t_step2, _rp_p2, carried=(("d0", "float", _F32_ZERO), ("c0", "float", _F32_ZERO), ("d1", "float", _F32_ZERO), ("c1", "float", _F32_ZERO)), pfx="rp2")
        else:
            def _rp_p2(k: str, c: tuple[str, ...]) -> tuple[str, str, str, str]:
                wv = em.load_elem_f32("%W", em.zext32(k, "wi2"), w_atom, "w2")
                we = em.f32_add(wv, _F32_ONE, "wg2") if gemma else wv
                x0 = em.load_elem_f32("%X", em.i64_offset(rbase0, k, 1, "x0i2"), x_atom, "x02")
                x1 = em.emit_if_val(has_r1, lambda: em.load_elem_f32("%X", em.i64_offset(rbase1, k, 1, "x1i2"), x_atom, "x12"), _F32_ZERO, pfx="lx12")
                y0 = em.f32_mul(em.f32_mul(x0, inv_rms0, "yn0"), we, "y0")
                y1 = em.f32_mul(em.f32_mul(x1, inv_rms1, "yn1"), we, "y1")
                pk, q0_f, q1_f, aq0, aq1 = _emit_ternary_quant_pack_i8(em, y0, inv_thr0, y1, inv_thr1, has_r1, "rq", base_a=radix_pack[1])
                pptr = em.op("yp", f"getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 {em.i64_offset(pbase, k, 1, 'pi')}")
                em.emit(f"  store i8 {pk}, i8 addrspace(1)* {pptr}, align 1")
                return em.f32_fma(c[0], y0, q0_f, "d0"), em.f32_add(c[1], aq0, "c0"), em.f32_fma(c[2], y1, q1_f, "d1"), em.f32_add(c[3], aq1, "c1")
            d0, c0_s, d1, c1_s = em.emit_for_loop(t_init, D, t_step, _rp_p2, carried=(("d0", "float", _F32_ZERO), ("c0", "float", _F32_ZERO), ("d1", "float", _F32_ZERO), ("c1", "float", _F32_ZERO)), pfx="rp2")
        sc0 = em.f32_div(_emit_wg_sum_f32(em, d0, nsg, sm_r[0], "rd0"), em.air_fmax(_emit_wg_sum_f32(em, c0_s, nsg, sm_r[1], "rc0"), _F32_ONE, "cn0"), "sc0")
        sc1 = em.f32_div(_emit_wg_sum_f32(em, d1, nsg, sm_r[2], "rd1"), em.air_fmax(_emit_wg_sum_f32(em, c1_s, nsg, sm_r[3], "rc1"), _F32_ONE, "cn1"), "sc1")
        sb0 = em.linear_offset_i64([("%b_idx", R), (row0, 1)], "sr0")
        sb1 = em.linear_offset_i64([("%b_idx", R), (row1, 1)], "sr1")
        is_t0 = em.i32_cmp("eq", "%tid" if nsg > 1 else "%lane", 0, "ist0")
        def _st_scales() -> None:
            em.store_elem_f32("%SX", sb0, sc0, TensorAtom.FP32, "sts0")
            em.emit_if(has_r1, lambda: em.store_elem_f32("%SX", sb1, sc1, TensorAtom.FP32, "sts1"), pfx="st1")
        em.emit_if(is_t0, _st_scales, pfx="sr", done_lbl=ret_blk)
        return em.finish_kernel(tuple(args_rp), ret_blk, max_wg=max_wg)

    args = [("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", _atom_llvm_ty(w_atom)[1], "W"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y")]
    args += ([("buf_w", "float", "SX")] if do_qi8 else []) + ([("buf_w", "bfloat", "O_hi")] if outlier_split_k > 0 else [])
    args += [("tid", "", "tid"), ("group_u2", "", "group")] if nsg > 1 else [("lane", "", "lane"), ("group_u2", "", "group")]

    em = _AirFuncEmitter(kernel_name)
    sm_sq = em.add_tg_array("rms_sq", nsg, "float") if nsg > 1 else ""
    ret_blk = em.extract_group_and_guard(2, (("row_idx", R), ("b_idx", B)), do_pfx="do_rms")
    if nsg > 1:
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
    rbase = em.linear_offset_i64([("%b_idx", R * D), ("%row_idx", D)], "rb")
    (sq_acc,) = em.emit_for_loop(t_init, D, t_step, lambda k, c: (em.f32_fma(c[0], (xv := em.load_elem_f32("%X", em.i64_offset(rbase, k, 1, "xi"), x_atom, "x")), xv, "sq"),), carried=(("sq", "float", _F32_ZERO),), pfx="ss")
    inv_rms = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(_emit_wg_sum_f32(em, sq_acc, nsg, sm_sq, "ssq"), inv_d_hex, "msq"), _f32_llvm_hex(eps), "meps"), pfx="irms")

    def _norm_at(col: str, pfx: str) -> str:
        xv, wv = em.load_elem_f32("%X", em.i64_offset(rbase, col, 1, f"{pfx}_xi"), x_atom, f"{pfx}_x"), em.load_elem_f32("%W", em.zext32(col, f"{pfx}_wi"), w_atom, f"{pfx}_w")
        return em.f32_mul(em.f32_mul(xv, inv_rms, f"{pfx}_xn"), em.f32_add(wv, _F32_ONE, f"{pfx}_wg") if gemma else wv, f"{pfx}_y")

    if outlier_split_k > 0:
        em.emit_for_loop(t_init, outlier_split_k, t_step, lambda k, _: em.store_elem_f32("%O_hi", em.i64_offset(rbase, k, 1, "ohi"), _norm_at(k, "oh"), TensorAtom.BF16, "stoh"), pfx="os_hi")
        k_lo = D - outlier_split_k
        use_tg_cache = bool(tile_plan.use_tg_cache) if tile_plan is not None else (k_lo <= 4096)
        sm_buf = em.add_tg_array("rms_obuf", k_lo, "float") if use_tg_cache else ""
        sm_mx = em.add_tg_array("rms_omx", nsg, "float") if nsg > 1 else ""
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        if do_fwht:
            em.emit_block(_emit_rad_sign_hoist((~_effective_rad_walsh_mask(plan.walsh_row)) & ((1 << 64) - 1)))
        blk_init_os: str | int = em.i32_add(em.i32_shl("%sg", 6, "sgb0"), outlier_split_k, "osb0") if nsg > 1 else outlier_split_k

        def _os_pass1(blk: str, c: tuple[str, ...]) -> tuple[str, ...]:
            c0 = em.i32_add(blk, "%lane2", "o1_c0")
            c1 = em.i32_or(c0, 1, "o1_c1")
            z0, z1 = _norm_at(c0, "on0"), _norm_at(c1, "on1")
            if do_fwht:
                fw_ir, z0, z1 = _emit_fwht64_ssa(z0, z1, "%lane", em.ssa("orfw")[1:], apply_sign=True)
                em.emit_block(fw_ir)
            if use_tg_cache:
                em.tg_store_f32(sm_buf, k_lo, em.zext32(em.i32_sub(c0, outlier_split_k, "l0"), "b0i"), z0, "sb0")
                em.tg_store_f32(sm_buf, k_lo, em.zext32(em.i32_sub(c1, outlier_split_k, "l1"), "b1i"), z1, "sb1")
            m0 = em.air_fmax(em.air_f32("fast_fabs", z0, pfx="oa0"), em.air_f32("fast_fabs", z1, pfx="oa1"), "om0")
            return (em.air_fmax(c[0], m0, "omx"),)

        (mx_acc,) = em.emit_for_loop(blk_init_os, D, nsg * 64, _os_pass1, carried=(("ormx", "float", _F32_ZERO),), pfx="os1")
        tot_mx = _emit_wg_max_f32(em, mx_acc, nsg, sm_mx, "omx")
        if nsg == 1 and use_tg_cache:
            em.barrier()
        row_sc = em.f32_mul(em.air_fmax(tot_mx, _EPS_SAFE_F32, "mxsafe"), _f32_llvm_hex(1.0 / 127.0), "rsc")
        inv_sc = em.f32_div(_F32_ONE, row_sc, "irsc")
        srow_idx = em.linear_offset_i64([("%b_idx", R), ("%row_idx", 1)], "sri")
        em.emit_if(em.i32_cmp("eq", "%tid" if nsg > 1 else "%lane", 0, "is_t0"), lambda: em.store_elem_f32("%SX", srow_idx, row_sc, TensorAtom.FP32, "strsc"), pfx="sr")
        if use_tg_cache:
            em.emit_for_loop(t_init, k_lo, t_step, lambda j, _: em.store_elem_f32("%Y", em.i64_offset(rbase, em.i32_add(j, outlier_split_k, "colj"), 1, "y2i"), em.f32_mul(em.tg_load_f32(sm_buf, k_lo, em.zext32(j, "j64"), "lb"), inv_sc, "qv"), TensorAtom.INT8_SYM, "stq"), pfx="os2", done_lbl=ret_blk)
        else:
            def _os_pass2(blk: str, _: tuple[str, ...]) -> None:
                c0 = em.i32_add(blk, "%lane2", "o2_c0")
                c1 = em.i32_or(c0, 1, "o2_c1")
                z0, z1 = _norm_at(c0, "oq0"), _norm_at(c1, "oq1")
                if do_fwht:
                    fw_ir, z0, z1 = _emit_fwht64_ssa(z0, z1, "%lane", em.ssa("orfw2")[1:], apply_sign=True)
                    em.emit_block(fw_ir)
                em.store_elem_f32("%Y", em.i64_offset(rbase, c0, 1, "yq0"), em.f32_mul(z0, inv_sc, "qs0"), TensorAtom.INT8_SYM, "sq0")
                em.store_elem_f32("%Y", em.i64_offset(rbase, c1, 1, "yq1"), em.f32_mul(z1, inv_sc, "qs1"), TensorAtom.INT8_SYM, "sq1")
            em.emit_for_loop(blk_init_os, D, nsg * 64, _os_pass2, pfx="os2b", done_lbl=ret_blk)
        return em.finish_kernel(tuple(args), ret_blk, max_wg=max_wg)
    if do_fwht or do_qi8:
        scale_mode = str(dict(prog.metadata).get("scale_mode", "block64")).strip().lower()
        n_blks = (D + 63) // 64
        sbase = em.linear_offset_i64([("%b_idx", R * n_blks), ("%row_idx", n_blks)], "sb")
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        if do_fwht:
            em.emit_block(_emit_rad_sign_hoist((~_effective_rad_walsh_mask(plan.walsh_row)) & ((1 << 64) - 1)))
        if do_qi8 and scale_mode == "per_row" and q_a_max == 1 and not do_fwht:
            sm_r1 = tuple(em.add_tg_array(f"rms_t1_{i}", nsg, "float") for i in range(2)) if nsg > 1 else ("", "")
            (ab0,) = em.emit_for_loop(t_init, D, t_step, lambda k, c: (em.f32_add(c[0], em.air_f32("fast_fabs", _norm_at(k, "t1a"), pfx="ta"), "abs"),), carried=(("ab0", "float", _F32_ZERO),), pfx="tp1")
            inv_thr = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab0, nsg, sm_r1[0], "sa"), inv_d_hex, "ma"), _EPS_SAFE_F32, "ts"), "it")
            if nsg > 1: em.barrier()
            neg1 = _f32_llvm_hex(-1.0)
            def _t1_p2(k: str, c: tuple[str, ...]) -> tuple[str, str]:
                yv = _norm_at(k, "t2a")
                qf = em.op("qf", f"call fast float @air.fast_clamp.f32(float {em.air_f32('fast_rint', em.f32_mul(yv, inv_thr, 'qs'), pfx='qr')}, float {neg1}, float {_F32_ONE}) #11")
                qi = em.op("qi", f"call i8 @air.convert.s.i8.f.f32(float {qf}) #11")
                yp = em.op("yp", f"getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 {em.i64_offset(rbase, k, 1, 'yi')}")
                em.emit(f"  store i8 {qi}, i8 addrspace(1)* {yp}, align 1")
                return em.f32_fma(c[0], yv, qf, "d0"), em.f32_add(c[1], em.air_f32("fast_fabs", qf, pfx="aq"), "c0")
            d0, c0_s = em.emit_for_loop(t_init, D, t_step, _t1_p2, carried=(("d0", "float", _F32_ZERO), ("c0", "float", _F32_ZERO)), pfx="tp2")
            sc0 = em.f32_div(_emit_wg_sum_f32(em, d0, nsg, sm_r1[0], "rd0"), em.air_fmax(_emit_wg_sum_f32(em, c0_s, nsg, sm_r1[1], "rc0"), _F32_ONE, "cn0"), "sc0")
            srow_idx = em.linear_offset_i64([("%b_idx", R), ("%row_idx", 1)], "sri")
            em.emit_if(em.i32_cmp("eq", "%tid" if nsg > 1 else "%lane", 0, "is_t0"), lambda: em.store_elem_f32("%SX", srow_idx, sc0, TensorAtom.FP32, "strsc"), pfx="sr", done_lbl=ret_blk)
            return em.finish_kernel(tuple(args), ret_blk, max_wg=max_wg)
        if do_qi8 and scale_mode == "per_row":
            use_tg_cache = bool(tile_plan.use_tg_cache) if tile_plan is not None else (D <= 4096)
            sm_buf = em.add_tg_array("rms_buf", D, "float") if use_tg_cache else ""
            sm_mx = em.add_tg_array("rms_mx", nsg, "float") if nsg > 1 else ""
            blk_init_pr: str | int = em.i32_shl("%sg", 6, "sgb0") if nsg > 1 else 0

            def _pr_pass1(blk: str, c: tuple[str, ...]) -> tuple[str, ...]:
                c0 = em.i32_add(blk, "%lane2", "p1_c0")
                c1 = em.i32_or(c0, 1, "p1_c1")
                ok0, ok1 = em.i32_cmp("ult", c0, D, "p1_ok0"), em.i32_cmp("ult", c1, D, "p1_ok1")
                z0 = em.emit_if_val(ok0, lambda: _norm_at(c0, "n0"), _F32_ZERO, pfx="v0")
                z1 = em.emit_if_val(ok1, lambda: _norm_at(c1, "n1"), _F32_ZERO, pfx="v1")
                if do_fwht:
                    fw_ir, z0, z1 = _emit_fwht64_ssa(z0, z1, "%lane", em.ssa("rfw")[1:], apply_sign=True)
                    em.emit_block(fw_ir)
                if use_tg_cache:
                    em.emit_if(ok0, lambda: em.tg_store_f32(sm_buf, D, em.zext32(c0, "b0i"), z0, "sb0"), pfx="st0")
                    em.emit_if(ok1, lambda: em.tg_store_f32(sm_buf, D, em.zext32(c1, "b1i"), z1, "sb1"), pfx="st1")
                m0 = em.air_fmax(em.air_f32("fast_fabs", z0, pfx="a0"), em.air_f32("fast_fabs", z1, pfx="a1"), "m0")
                return (em.air_fmax(c[0], m0, "mx"),)

            (mx_acc,) = em.emit_for_loop(blk_init_pr, D, nsg * 64, _pr_pass1, carried=(("rmx", "float", _F32_ZERO),), pfx="r1")
            if nsg > 1:
                sg_mx = em.op("sgmx", f"call fast float @air.simd_max.f32(float {mx_acc}) #15")
                em.emit_if(em.i32_cmp("eq", "%lane", 0, "mxl0"), lambda: em.tg_store_f32(sm_mx, nsg, em.zext32("%sg", "mxs64"), sg_mx, "stmx"), pfx="smx")
                em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
                lt_m = em.i32_cmp("ult", "%lane", nsg, "ltm")
                m_raw = em.tg_load_f32(sm_mx, nsg, em.zext32(em.i32_sel(lt_m, "%lane", 0, "midx"), "m64"), "ldmx")
                tot_mx = em.op("totmx", f"call fast float @air.simd_max.f32(float {em.f32_sel(lt_m, m_raw, _F32_ZERO, 'mv')}) #15")
            else:
                tot_mx = em.op("totmx", f"call fast float @air.simd_max.f32(float {mx_acc}) #15")
                if use_tg_cache:
                    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
            row_sc = em.f32_mul(em.air_fmax(tot_mx, _EPS_SAFE_F32, "mxsafe"), _f32_llvm_hex(1.0 / float(q_a_max)), "rsc")
            inv_sc = em.f32_div(_F32_ONE, row_sc, "irsc")
            srow_idx = em.linear_offset_i64([("%b_idx", R), ("%row_idx", 1)], "sri")
            em.emit_if(em.i32_cmp("eq", "%tid" if nsg > 1 else "%lane", 0, "is_t0"), lambda: em.store_elem_f32("%SX", srow_idx, row_sc, TensorAtom.FP32, "strsc"), pfx="sr")
            if use_tg_cache:
                em.emit_for_loop(t_init, D, t_step, lambda k, _: em.store_elem_f32("%Y", em.i64_offset(rbase, k, 1, "y2i"), em.f32_mul(em.tg_load_f32(sm_buf, D, em.zext32(k, "k64"), "lb"), inv_sc, "qv"), o_atom, "stq"), pfx="r2", done_lbl=ret_blk)
            else:
                def _pr_pass2(blk: str, _: tuple[str, ...]) -> None:
                    c0 = em.i32_add(blk, "%lane2", "p2_c0")
                    c1 = em.i32_or(c0, 1, "p2_c1")
                    ok0, ok1 = em.i32_cmp("ult", c0, D, "p2_ok0"), em.i32_cmp("ult", c1, D, "p2_ok1")
                    z0 = em.emit_if_val(ok0, lambda: _norm_at(c0, "q0"), _F32_ZERO, pfx="qv0")
                    z1 = em.emit_if_val(ok1, lambda: _norm_at(c1, "q1"), _F32_ZERO, pfx="qv1")
                    if do_fwht:
                        fw_ir, z0, z1 = _emit_fwht64_ssa(z0, z1, "%lane", em.ssa("rfw2")[1:], apply_sign=True)
                        em.emit_block(fw_ir)
                    em.emit_if(ok0, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c0, 1, "yq0"), em.f32_mul(z0, inv_sc, "qs0"), o_atom, "sq0"), pfx="sqy0")
                    em.emit_if(ok1, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c1, 1, "yq1"), em.f32_mul(z1, inv_sc, "qs1"), o_atom, "sq1"), pfx="sqy1")
                em.emit_for_loop(blk_init_pr, D, nsg * 64, _pr_pass2, pfx="r2b", done_lbl=ret_blk)
        else:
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
            em.emit_for_loop(em.i32_shl("%sg", 6, "sgb0") if nsg > 1 else 0, D, nsg * 64, _blk_step, pfx="rf", done_lbl=ret_blk)
    else:
        em.emit_for_loop(t_init, D, t_step, lambda k, _: em.store_elem_f32("%Y", em.i64_offset(rbase, k, 1, "yi"), _norm_at(k, "n"), o_atom, "sty"), pfx="rn", done_lbl=ret_blk)
    return em.finish_kernel(tuple(args), ret_blk, max_wg=max_wg)


def _lower_rms_norm_bwd_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    """Lower ``rms_norm_bwd``: ``dx = inv_rms * (dy*w - x * mean(dy*w*x) * inv_rms^2)``."""
    _reject_unsupported_simt_epilogue("rms_norm_bwd", prog, plan)
    nsg, max_wg, B, R, D, eps, gemma = _rms_norm_common_meta(prog, tile_plan, "rms_norm_bwd")
    if len(prog.inputs) >= 3:
        dy_atom, x_atom, w_atom = prog.inputs[0].primary_atom, prog.inputs[1].primary_atom, prog.inputs[2].primary_atom
    else:
        dy_atom = x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
        w_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else x_atom
    dx_atom = _out_atom(prog, x_atom)
    args = [
        ("buf_r", _atom_llvm_ty(dy_atom)[1], "DY"), ("buf_r", _atom_llvm_ty(x_atom)[1], "X"),
        ("buf_r", _atom_llvm_ty(w_atom)[1], "W"), ("buf_w", _atom_llvm_ty(dx_atom)[1], "DX"),
    ] + ([("tid", "", "tid"), ("group_u2", "", "group")] if nsg > 1 else [("lane", "", "lane"), ("group_u2", "", "group")])

    em = _AirFuncEmitter(kernel_name)
    sm_sq = em.add_tg_array("rmsb_sq", nsg, "float") if nsg > 1 else ""
    sm_dot = em.add_tg_array("rmsb_dot", nsg, "float") if nsg > 1 else ""
    ret_blk = em.extract_group_and_guard(2, (("row_idx", R), ("b_idx", B)), do_pfx="do_rmsb")
    if nsg > 1:
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
    rbase = em.linear_offset_i64([("%b_idx", R * D), ("%row_idx", D)], "rb")
    t_init, t_step = ("%tid", max_wg) if nsg > 1 else ("%lane", 32)
    inv_d_hex = _f32_llvm_hex(1.0 / float(D))

    def _p1_step(k: str, c: tuple[str, ...]) -> tuple[str, str]:
        ri = em.i64_offset(rbase, k, 1, "ri")
        dyv = em.load_elem_f32("%DY", ri, dy_atom, "dy")
        xv = em.load_elem_f32("%X", ri, x_atom, "x")
        wv = em.load_elem_f32("%W", em.zext32(k, "wi"), w_atom, "w")
        we = em.f32_add(wv, _F32_ONE, "wg") if gemma else wv
        gv = em.f32_mul(dyv, we, "g")
        return em.f32_fma(c[0], xv, xv, "sq"), em.f32_fma(c[1], gv, xv, "dt")

    sq_acc, dot_acc = em.emit_for_loop(t_init, D, t_step, _p1_step, carried=(("sq", "float", _F32_ZERO), ("dt", "float", _F32_ZERO)), pfx="p1")
    tot_sq = _emit_wg_sum_f32(em, sq_acc, nsg, sm_sq, "bsq")
    tot_dot = _emit_wg_sum_f32(em, dot_acc, nsg, sm_dot, "bdt")
    inv_rms = em.air_f32("fast_rsqrt", em.f32_add(em.f32_mul(tot_sq, inv_d_hex, "msq"), _f32_llvm_hex(eps), "meps"), pfx="irms")
    coeff = em.f32_mul(em.f32_mul(tot_dot, inv_d_hex, "mdot"), em.f32_mul(inv_rms, inv_rms, "ir2"), "cf")

    def _p2_step(k: str, _: tuple[str, ...]) -> None:
        ri = em.i64_offset(rbase, k, 1, "ri2")
        dyv, xv = em.load_elem_f32("%DY", ri, dy_atom, "dy2"), em.load_elem_f32("%X", ri, x_atom, "x2")
        wv = em.load_elem_f32("%W", em.zext32(k, "wi2"), w_atom, "w2")
        we = em.f32_add(wv, _F32_ONE, "wg2") if gemma else wv
        dxv = em.f32_mul(inv_rms, em.f32_sub(em.f32_mul(dyv, we, "g2"), em.f32_mul(xv, coeff, "xc"), "df"), "dx")
        em.store_elem_f32("%DX", ri, dxv, dx_atom, "stdx")

    em.emit_for_loop(t_init, D, t_step, _p2_step, pfx="p2", done_lbl=ret_blk)
    return em.finish_kernel(tuple(args), ret_blk, max_wg=max_wg)


def _load_bf16_pair_f32(em: _AirFuncEmitter, buf: str, idx64: str, pfx: str) -> tuple[str, str]:
    xp = em.op(f"{pfx}_p", f"getelementptr inbounds bfloat, bfloat addrspace(1)* {buf}, i64 {idx64}")
    xvp = em.op(f"{pfx}_vp", f"bitcast bfloat addrspace(1)* {xp} to <2 x bfloat> addrspace(1)*")
    xv = em.op(f"{pfx}_v", f"load <2 x bfloat>, <2 x bfloat> addrspace(1)* {xvp}, align 4")
    v0 = em.op(f"{pfx}_f0", f"fpext bfloat {em.op(f'{pfx}_b0', f'extractelement <2 x bfloat> {xv}, i64 0')} to float")
    v1 = em.op(f"{pfx}_f1", f"fpext bfloat {em.op(f'{pfx}_b1', f'extractelement <2 x bfloat> {xv}, i64 1')} to float")
    return v0, v1


def _lower_pointwise_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    _, maps = _find_nodes(prog.fold)
    meta = dict(prog.metadata)
    op = str(meta.get("op_kind", maps[0].expr_kind if maps else "add")).strip().lower()
    numel = max(1, int(meta.get("numel", int(prog.batch) * int(prog.m) * int(prog.n))))
    alpha, beta = float(meta.get("alpha", 1.0)), float(meta.get("beta", 0.0))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    is_bin = len(prog.inputs) >= 2 or op in ("relu_bwd", "sigmoid_bwd", "silu_bwd", "tanh_bwd", "softcap_bwd", "gelu_bwd")
    y_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else x_atom
    R_pw, C_pw = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    radix_pack, outlier_split_k = _parse_streaming_ext_meta(meta, C_pw, f"pointwise ({prog.name!r})")
    q_a_max = max(1, min(127, int(meta.get("q_a_max", 127) or 127)))
    do_fwht = bool(plan.emit_fwht64)
    do_qi8 = bool(_out_atom(prog, x_atom) == TensorAtom.INT8_SYM or ("quant_i8" in plan.op_kinds) or radix_pack[0] > 1 or outlier_split_k > 0)
    o_atom = TensorAtom.INT8_SYM if do_qi8 else _out_atom(prog, x_atom)

    def _eval_pw(em: _AirFuncEmitter, vx: str, vy: str) -> str:
        def _sig(v: str) -> str:
            return em.f32_div(_F32_ONE, em.f32_add(em.air_f32("fast_exp", em.f32_neg(v, "nx"), pfx="ex"), _F32_ONE, "dn"), "sg")

        bin_ops = {"add": em.f32_add, "sub": em.f32_sub, "mul": em.f32_mul}
        if op in bin_ops and is_bin:
            return bin_ops[op](vx, vy, "r")
        if op in ("add_scale", "res_scale") and is_bin:
            return em.f32_add(em.f32_mul(vx, _f32_llvm_hex(alpha), "xa"), em.f32_mul(vy, _f32_llvm_hex(beta or 1.0), "yb"), "r")
        if op in ("swiglu", "geglu"):
            return _emit_gated_act_f32(em, vx, vy if is_bin else vx, op, "glu")
        if op in ("silu", "gelu", "relu", "tanh", "softcap"):
            ir_txt, res = _emit_scalar_epilogue_f32(vx, EpilogueSpec(softcap=alpha or 30.0) if op == "softcap" else EpilogueSpec(act=op), pfx=em.ssa("pw")[1:])
            em.emit_block(ir_txt)
            return res
        if op == "sigmoid":
            return _sig(vx)
        if op == "scale":
            return em.f32_mul(vx, _f32_llvm_hex(alpha), "r")
        if op == "add_const":
            return em.f32_add(vx, _f32_llvm_hex(alpha), "r")
        if op == "rsub_const":
            return em.f32_sub(_f32_llvm_hex(alpha), vx, "r")
        if op == "neg":
            return em.f32_neg(vx, "r")
        if op in ("copy", "cast"):
            return vx
        if op == "zero_f32":
            return _F32_ZERO
        if op == "relu_bwd" and is_bin:
            return em.f32_sel(em.op("rgt", f"fcmp fast ogt float {vy}, {_F32_ZERO}"), vx, _F32_ZERO, "rb")
        if op in ("sigmoid_bwd", "silu_bwd") and is_bin:
            s = _sig(vy)
            oms = em.f32_sub(_F32_ONE, s, "oms")
            return em.f32_mul(vx, em.f32_mul(s, oms if op == "sigmoid_bwd" else em.f32_add(_F32_ONE, em.f32_mul(vy, oms, "ym"), "op"), "ds"), "sb")
        if op in ("tanh_bwd", "softcap_bwd") and is_bin:
            t = em.air_f32("fast_tanh", vy if op == "tanh_bwd" else em.f32_div(vy, _f32_llvm_hex(alpha or 30.0), "vc"), pfx="th")
            return em.f32_mul(vx, em.f32_sub(_F32_ONE, em.f32_mul(t, t, "t2"), "dt"), "tb")
        if op == "gelu_bwd" and is_bin:
            k0, k1, k2 = _f32_llvm_hex(0.7978845608), _f32_llvm_hex(0.044715), _f32_llvm_hex(0.134145)
            y2 = em.f32_mul(vy, vy, "y2")
            t = em.air_f32("fast_tanh", em.f32_mul(k0, em.f32_add(vy, em.f32_mul(k1, em.f32_mul(y2, vy, "y3"), "cy"), "inner"), "u"), pfx="th")
            du = em.f32_mul(k0, em.f32_add(_F32_ONE, em.f32_mul(k2, y2, "c2"), "d1"), "du")
            sech2 = em.f32_sub(_F32_ONE, em.f32_mul(t, t, "t2"), "s2")
            return em.f32_mul(vx, em.f32_mul(_f32_llvm_hex(0.5), em.f32_add(em.f32_add(_F32_ONE, t, "ot"), em.f32_mul(vy, em.f32_mul(sech2, du, "sd"), "ys"), "gn"), "dg"), "gb")
        raise ValueError(f"Unsupported AIR pointwise op {op!r} (is_bin={is_bin})")

    y_mod = max(0, int(meta.get("y_mod", 0)))
    if radix_pack[0] == 2:
        R, C = R_pw, C_pw
        R_pk, pr_nsg, pr_wg = (R + 1) // 2, 4, 128
        vec2_pw = (x_atom == TensorAtom.BF16) and ((not is_bin) or y_atom == TensorAtom.BF16) and ((C % 2) == 0) and ((R % 2) == 0)
        args_rp = [("buf_r", _atom_llvm_ty(x_atom)[1], "X")] + ([("buf_r", _atom_llvm_ty(y_atom)[1], "Y")] if is_bin else []) + [("buf_w", "i8", "Z"), ("buf_w", "float", "SX"), ("tid", "", "tid"), ("group_u2", "", "group")]
        em = _AirFuncEmitter(kernel_name)
        sm_r = tuple(em.add_tg_array(f"pw_rp{i}", pr_nsg, "float") for i in range(4))
        ret_blk = em.extract_group_and_guard(2, (("pair_idx", R_pk), ("dummy_y", 1)), do_pfx="do_pwrp")
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
        row0 = em.i32_shl("%pair_idx", 1, "r0")
        row1 = em.i32_or(row0, 1, "r1")
        has_r1 = em.i32_cmp("ult", row1, R, "hr1")
        rbase0, rbase1 = em.linear_offset_i64([(row0, C)], "rb0"), em.linear_offset_i64([(row1, C)], "rb1")
        pbase = em.linear_offset_i64([("%pair_idx", C)], "pb")
        inv_c_hex = _f32_llvm_hex(1.0 / float(C))

        if vec2_pw:
            t_init2, t_step2 = em.i32_shl("%tid", 1, "t2"), pr_wg * 2
            def _pw_pair_at(rb: str, col: str, pfx: str) -> tuple[str, str]:
                ci = em.i64_offset(rb, col, 1, f"{pfx}_i")
                yi = em.zext32(col, f"{pfx}_yi") if (y_mod == C and y_mod > 0) else ci
                vxa, vxb = _load_bf16_pair_f32(em, "%X", ci, f"{pfx}_x")
                vya, vyb = _load_bf16_pair_f32(em, "%Y", yi, f"{pfx}_y") if is_bin else (_F32_ZERO, _F32_ZERO)
                return _eval_pw(em, vxa, vya), _eval_pw(em, vxb, vyb)
            def _pwrp_p1(k: str, c: tuple[str, ...]) -> tuple[str, str]:
                y0a, y0b = _pw_pair_at(rbase0, k, "p10")
                y1a, y1b = _pw_pair_at(rbase1, k, "p11")
                y1a, y1b = em.f32_sel(has_r1, y1a, _F32_ZERO, "y1as"), em.f32_sel(has_r1, y1b, _F32_ZERO, "y1bs")
                return (
                    em.f32_add(em.f32_add(c[0], em.air_f32("fast_fabs", y0a, pfx="a0a"), "ab0a"), em.air_f32("fast_fabs", y0b, pfx="a0b"), "ab0b"),
                    em.f32_add(em.f32_add(c[1], em.air_f32("fast_fabs", y1a, pfx="a1a"), "ab1a"), em.air_f32("fast_fabs", y1b, pfx="a1b"), "ab1b"),
                )
            ab0, ab1 = em.emit_for_loop(t_init2, C, t_step2, _pwrp_p1, carried=(("ab0", "float", _F32_ZERO), ("ab1", "float", _F32_ZERO)), pfx="p1")
            inv_thr0 = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab0, pr_nsg, sm_r[0], "a0"), inv_c_hex, "ma0"), _EPS_SAFE_F32, "ts0"), "it0")
            inv_thr1 = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab1, pr_nsg, sm_r[1], "a1"), inv_c_hex, "ma1"), _EPS_SAFE_F32, "ts1"), "it1")
            em.barrier()
            def _pwrp_p2(k: str, c: tuple[str, ...]) -> tuple[str, str, str, str]:
                y0a, y0b = _pw_pair_at(rbase0, k, "p20")
                y1a, y1b = _pw_pair_at(rbase1, k, "p21")
                pka, q0a, q1a, aq0a, aq1a = _emit_ternary_quant_pack_i8(em, y0a, inv_thr0, y1a, inv_thr1, has_r1, "pqa", base_a=radix_pack[1])
                pkb, q0b, q1b, aq0b, aq1b = _emit_ternary_quant_pack_i8(em, y0b, inv_thr0, y1b, inv_thr1, has_r1, "pqb", base_a=radix_pack[1])
                pka16 = em.op("pka16", f"zext i8 {pka} to i16")
                pkb16 = em.op("pkb16", f"zext i8 {pkb} to i16")
                pk16 = em.op("pk16", f"or i16 {pka16}, {em.op('pkbsh', f'shl nuw i16 {pkb16}, 8')}")
                poff = em.i64_offset(pbase, k, 1, "pi")
                zp = em.op("zp", f"getelementptr inbounds i8, i8 addrspace(1)* %Z, i64 {poff}")
                zp16 = em.op("zp16", f"bitcast i8 addrspace(1)* {zp} to i16 addrspace(1)*")
                em.emit(f"  store i16 {pk16}, i16 addrspace(1)* {zp16}, align 2")
                return (
                    em.f32_fma(em.f32_fma(c[0], y0a, q0a, "d0a"), y0b, q0b, "d0b"),
                    em.f32_add(em.f32_add(c[1], aq0a, "c0a"), aq0b, "c0b"),
                    em.f32_fma(em.f32_fma(c[2], y1a, q1a, "d1a"), y1b, q1b, "d1b"),
                    em.f32_add(em.f32_add(c[3], aq1a, "c1a"), aq1b, "c1b"),
                )
            d0, c0_s, d1, c1_s = em.emit_for_loop(t_init2, C, t_step2, _pwrp_p2, carried=(("d0", "float", _F32_ZERO), ("c0", "float", _F32_ZERO), ("d1", "float", _F32_ZERO), ("c1", "float", _F32_ZERO)), pfx="p2")
        else:
            def _pw_at(rb: str, col: str, pfx: str) -> str:
                ci = em.i64_offset(rb, col, 1, f"{pfx}_i")
                yi = em.zext32(col, f"{pfx}_yi") if (y_mod == C and y_mod > 0) else ci
                vx = em.load_elem_f32("%X", ci, x_atom, f"{pfx}_x")
                vy = em.load_elem_f32("%Y", yi, y_atom, f"{pfx}_y") if is_bin else _F32_ZERO
                return _eval_pw(em, vx, vy)

            def _pwrp_p1(k: str, c: tuple[str, ...]) -> tuple[str, str]:
                y0 = _pw_at(rbase0, k, "p10")
                y1 = em.emit_if_val(has_r1, lambda: _pw_at(rbase1, k, "p11"), _F32_ZERO, pfx="ly1")
                return em.f32_add(c[0], em.air_f32("fast_fabs", y0, pfx="a0"), "ab0"), em.f32_add(c[1], em.air_f32("fast_fabs", y1, pfx="a1"), "ab1")

            ab0, ab1 = em.emit_for_loop("%tid", C, pr_wg, _pwrp_p1, carried=(("ab0", "float", _F32_ZERO), ("ab1", "float", _F32_ZERO)), pfx="p1")
            inv_thr0 = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab0, pr_nsg, sm_r[0], "a0"), inv_c_hex, "ma0"), _EPS_SAFE_F32, "ts0"), "it0")
            inv_thr1 = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab1, pr_nsg, sm_r[1], "a1"), inv_c_hex, "ma1"), _EPS_SAFE_F32, "ts1"), "it1")
            em.barrier()

            def _pwrp_p2(k: str, c: tuple[str, ...]) -> tuple[str, str, str, str]:
                y0 = _pw_at(rbase0, k, "p20")
                y1 = em.emit_if_val(has_r1, lambda: _pw_at(rbase1, k, "p21"), _F32_ZERO, pfx="ly2")
                pk, q0_f, q1_f, aq0, aq1 = _emit_ternary_quant_pack_i8(em, y0, inv_thr0, y1, inv_thr1, has_r1, "pq", base_a=radix_pack[1])
                zptr = em.op("zp", f"getelementptr inbounds i8, i8 addrspace(1)* %Z, i64 {em.i64_offset(pbase, k, 1, 'pi')}")
                em.emit(f"  store i8 {pk}, i8 addrspace(1)* {zptr}, align 1")
                return em.f32_fma(c[0], y0, q0_f, "d0"), em.f32_add(c[1], aq0, "c0"), em.f32_fma(c[2], y1, q1_f, "d1"), em.f32_add(c[3], aq1, "c1")

            d0, c0_s, d1, c1_s = em.emit_for_loop("%tid", C, pr_wg, _pwrp_p2, carried=(("d0", "float", _F32_ZERO), ("c0", "float", _F32_ZERO), ("d1", "float", _F32_ZERO), ("c1", "float", _F32_ZERO)), pfx="p2")
        sc0 = em.f32_div(_emit_wg_sum_f32(em, d0, pr_nsg, sm_r[0], "rd0"), em.air_fmax(_emit_wg_sum_f32(em, c0_s, pr_nsg, sm_r[1], "rc0"), _F32_ONE, "cn0"), "sc0")
        sc1 = em.f32_div(_emit_wg_sum_f32(em, d1, pr_nsg, sm_r[2], "rd1"), em.air_fmax(_emit_wg_sum_f32(em, c1_s, pr_nsg, sm_r[3], "rc1"), _F32_ONE, "cn1"), "sc1")
        def _st_pw_sc() -> None:
            em.store_elem_f32("%SX", em.zext32(row0, "sr0"), sc0, TensorAtom.FP32, "sts0")
            em.emit_if(has_r1, lambda: em.store_elem_f32("%SX", em.zext32(row1, "sr1"), sc1, TensorAtom.FP32, "sts1"), pfx="st1")
        em.emit_if(em.i32_cmp("eq", "%tid", 0, "ist0"), _st_pw_sc, pfx="sr", done_lbl=ret_blk)
        return em.finish_kernel(tuple(args_rp), ret_blk, max_wg=pr_wg)

    if do_fwht or do_qi8 or outlier_split_k > 0:
        R, C = R_pw, C_pw
        pr_nsg, pr_wg = 4, 128
        scale_mode = str(meta.get("scale_mode", "per_row" if do_qi8 else "block64")).strip().lower()
        args_rw = [("buf_r", _atom_llvm_ty(x_atom)[1], "X")] + ([("buf_r", _atom_llvm_ty(y_atom)[1], "Y")] if is_bin else []) + [("buf_w", _atom_llvm_ty(o_atom)[1], "Z")]
        args_rw += ([("buf_w", "float", "SX")] if do_qi8 else []) + ([("buf_w", "bfloat", "O_hi")] if outlier_split_k > 0 else []) + [("tid", "", "tid"), ("group_u2", "", "group")]
        em = _AirFuncEmitter(kernel_name)
        ret_blk = em.extract_group_and_guard(2, (("row_idx", R), ("dummy_y", 1)), do_pfx="do_pwpr")
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1")
        rbase = em.linear_offset_i64([("%row_idx", C)], "rb")
        if do_fwht:
            rad_m = int(plan.rad_sign_mask) & ((1 << 64) - 1)
            eff_rad = (~rad_m if rad_m != 0 else ~_effective_rad_walsh_mask(plan.walsh_row)) & ((1 << 64) - 1)
            em.emit_block(_emit_rad_sign_hoist(eff_rad))
        blk_init = em.i32_shl("%sg", 6, "sgb0")
        vec_in = (x_atom == TensorAtom.BF16) and ((not is_bin) or y_atom == TensorAtom.BF16) and ((C % 64) == 0) and ((outlier_split_k % 2) == 0)

        def _pw_pair(blk: str, pfx: str) -> tuple[str, str, str, str, str | None, str | None]:
            c0 = em.i32_add(blk, "%lane2", f"{pfx}_c0")
            c1 = em.i32_or(c0, 1, f"{pfx}_c1")
            if vec_in:
                idx0 = em.i64_offset(rbase, c0, 1, f"{pfx}_xi")
                y_idx0 = em.zext32(c0, f"{pfx}_yi") if (y_mod == C and y_mod > 0) else idx0
                vx0, vx1 = _load_bf16_pair_f32(em, "%X", idx0, f"{pfx}_x")
                vy0, vy1 = _load_bf16_pair_f32(em, "%Y", y_idx0, f"{pfx}_y") if is_bin else (_F32_ZERO, _F32_ZERO)
                z0, z1 = _eval_pw(em, vx0, vy0), _eval_pw(em, vx1, vy1)
                ok0: str | None = None
                ok1: str | None = None
            else:
                ok0, ok1 = em.i32_cmp("ult", c0, C, f"{pfx}_ok0"), em.i32_cmp("ult", c1, C, f"{pfx}_ok1")
                def _one(col: str, sp: str) -> str:
                    ci = em.i64_offset(rbase, col, 1, f"{sp}_i")
                    yi = em.zext32(col, f"{sp}_yi") if (y_mod == C and y_mod > 0) else ci
                    vx = em.load_elem_f32("%X", ci, x_atom, f"{sp}_x")
                    vy = em.load_elem_f32("%Y", yi, y_atom, f"{sp}_y") if is_bin else _F32_ZERO
                    return _eval_pw(em, vx, vy)
                z0 = em.emit_if_val(ok0, lambda: _one(c0, f"{pfx}_0"), _F32_ZERO, pfx=f"{pfx}_v0")
                z1 = em.emit_if_val(ok1, lambda: _one(c1, f"{pfx}_1"), _F32_ZERO, pfx=f"{pfx}_v1")
            if do_fwht:
                fw_ir, z0, z1 = _emit_fwht64_ssa(z0, z1, "%lane", em.ssa("pwfw")[1:], apply_sign=True)
                em.emit_block(fw_ir)
            return c0, c1, z0, z1, ok0, ok1

        if outlier_split_k > 0:
            def _pw_hi_step(k: str, _: tuple[str, ...]) -> None:
                ci = em.i64_offset(rbase, k, 1, "ohi")
                vx = em.load_elem_f32("%X", ci, x_atom, "ohx")
                vy = em.load_elem_f32("%Y", ci, y_atom, "ohy") if is_bin else _F32_ZERO
                em.store_elem_f32("%O_hi", ci, _eval_pw(em, vx, vy), TensorAtom.BF16, "stoh")
            em.emit_for_loop("%tid", outlier_split_k, pr_wg, _pw_hi_step, pfx="os_hi")
            k_lo = C - outlier_split_k
            use_tg_cache = k_lo <= 4096
            sm_mx = em.add_tg_array("pw_omx", pr_nsg, "float")
            sm_buf = em.add_tg_array("pw_obuf", k_lo, "float") if use_tg_cache else ""
            blk_init_os = em.i32_add(blk_init, outlier_split_k, "osb0")

            def _pw_os_p1(blk: str, c: tuple[str, ...]) -> tuple[str, ...]:
                c0, c1, z0, z1, _, _ = _pw_pair(blk, "op1")
                if use_tg_cache:
                    em.tg_store_f32(sm_buf, k_lo, em.zext32(em.i32_sub(c0, outlier_split_k, "l0"), "b0i"), z0, "sb0")
                    em.tg_store_f32(sm_buf, k_lo, em.zext32(em.i32_sub(c1, outlier_split_k, "l1"), "b1i"), z1, "sb1")
                m0 = em.air_fmax(em.air_f32("fast_fabs", z0, pfx="oa0"), em.air_f32("fast_fabs", z1, pfx="oa1"), "om0")
                return (em.air_fmax(c[0], m0, "omx"),)

            (mx_acc,) = em.emit_for_loop(blk_init_os, C, pr_nsg * 64, _pw_os_p1, carried=(("ormx", "float", _F32_ZERO),), pfx="os1")
            tot_mx = _emit_wg_max_f32(em, mx_acc, pr_nsg, sm_mx, "omx")
            row_sc = em.f32_mul(em.air_fmax(tot_mx, _EPS_SAFE_F32, "mxsafe"), _f32_llvm_hex(1.0 / float(q_a_max)), "rsc")
            inv_sc = em.f32_div(_F32_ONE, row_sc, "irsc")
            em.emit_if(em.i32_cmp("eq", "%tid", 0, "is_t0"), lambda: em.store_elem_f32("%SX", em.zext32("%row_idx", "r64"), row_sc, TensorAtom.FP32, "strsc"), pfx="sr")
            if use_tg_cache:
                em.emit_for_loop("%tid", k_lo, pr_wg, lambda j, _: em.store_elem_f32("%Z", em.i64_offset(rbase, em.i32_add(j, outlier_split_k, "colj"), 1, "z2i"), em.f32_mul(em.tg_load_f32(sm_buf, k_lo, em.zext32(j, "j64"), "lb"), inv_sc, "qv"), TensorAtom.INT8_SYM, "stq"), pfx="os2", done_lbl=ret_blk)
            else:
                def _pw_os_p2(blk: str, _: tuple[str, ...]) -> None:
                    c0, c1, z0, z1, _, _ = _pw_pair(blk, "op2")
                    em.store_elem_f32("%Z", em.i64_offset(rbase, c0, 1, "zq0"), em.f32_mul(z0, inv_sc, "qs0"), TensorAtom.INT8_SYM, "sq0")
                    em.store_elem_f32("%Z", em.i64_offset(rbase, c1, 1, "zq1"), em.f32_mul(z1, inv_sc, "qs1"), TensorAtom.INT8_SYM, "sq1")
                em.emit_for_loop(blk_init_os, C, pr_nsg * 64, _pw_os_p2, pfx="os2b", done_lbl=ret_blk)
            return em.finish_kernel(tuple(args_rw), ret_blk, max_wg=pr_wg)

        if do_qi8 and scale_mode == "per_row" and q_a_max == 1 and not do_fwht:
            sm_r1 = tuple(em.add_tg_array(f"pw_t1_{i}", pr_nsg, "float") for i in range(2))
            inv_c_hex, neg1 = _f32_llvm_hex(1.0 / float(C)), _f32_llvm_hex(-1.0)
            def _pwt_at(col: str, pfx: str) -> str:
                ci = em.i64_offset(rbase, col, 1, f"{pfx}_i")
                yi = em.zext32(col, f"{pfx}_yi") if (y_mod == C and y_mod > 0) else ci
                vx = em.load_elem_f32("%X", ci, x_atom, f"{pfx}_x")
                vy = em.load_elem_f32("%Y", yi, y_atom, f"{pfx}_y") if is_bin else _F32_ZERO
                return _eval_pw(em, vx, vy)
            (ab0,) = em.emit_for_loop("%tid", C, pr_wg, lambda k, c: (em.f32_add(c[0], em.air_f32("fast_fabs", _pwt_at(k, "t1"), pfx="ta"), "abs"),), carried=(("ab0", "float", _F32_ZERO),), pfx="tp1")
            inv_thr = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab0, pr_nsg, sm_r1[0], "sa"), inv_c_hex, "ma"), _EPS_SAFE_F32, "ts"), "it")
            em.barrier()
            def _pwt_p2(k: str, c: tuple[str, ...]) -> tuple[str, str]:
                yv = _pwt_at(k, "t2")
                qf = em.op("qf", f"call fast float @air.fast_clamp.f32(float {em.air_f32('fast_rint', em.f32_mul(yv, inv_thr, 'qs'), pfx='qr')}, float {neg1}, float {_F32_ONE}) #11")
                qi = em.op("qi", f"call i8 @air.convert.s.i8.f.f32(float {qf}) #11")
                zp = em.op("zp", f"getelementptr inbounds i8, i8 addrspace(1)* %Z, i64 {em.i64_offset(rbase, k, 1, 'zi')}")
                em.emit(f"  store i8 {qi}, i8 addrspace(1)* {zp}, align 1")
                return em.f32_fma(c[0], yv, qf, "d0"), em.f32_add(c[1], em.air_f32("fast_fabs", qf, pfx="aq"), "c0")
            d0, c0_s = em.emit_for_loop("%tid", C, pr_wg, _pwt_p2, carried=(("d0", "float", _F32_ZERO), ("c0", "float", _F32_ZERO)), pfx="tp2")
            sc0 = em.f32_div(_emit_wg_sum_f32(em, d0, pr_nsg, sm_r1[0], "rd0"), em.air_fmax(_emit_wg_sum_f32(em, c0_s, pr_nsg, sm_r1[1], "rc0"), _F32_ONE, "cn0"), "sc0")
            em.emit_if(em.i32_cmp("eq", "%tid", 0, "is_t0"), lambda: em.store_elem_f32("%SX", em.zext32("%row_idx", "r64"), sc0, TensorAtom.FP32, "strsc"), pfx="sr", done_lbl=ret_blk)
            return em.finish_kernel(tuple(args_rw), ret_blk, max_wg=pr_wg)
        if do_qi8 and scale_mode == "per_row":
            use_tg_cache = bool(tile_plan.use_tg_cache) if tile_plan is not None else (C <= 4096)
            sm_mx = em.add_tg_array("pw_mx", pr_nsg, "float")
            sm_buf = em.add_tg_array("pw_buf", C, "float") if use_tg_cache else ""

            def _pw_pass1(blk: str, c: tuple[str, ...]) -> tuple[str, ...]:
                c0, c1, z0, z1, ok0, ok1 = _pw_pair(blk, "p1")
                if use_tg_cache:
                    if ok0 is None:
                        em.tg_store_f32(sm_buf, C, em.zext32(c0, "b0i"), z0, "sb0")
                        em.tg_store_f32(sm_buf, C, em.zext32(c1, "b1i"), z1, "sb1")
                    else:
                        em.emit_if(ok0, lambda: em.tg_store_f32(sm_buf, C, em.zext32(c0, "b0i"), z0, "sb0"), pfx="st0")
                        em.emit_if(ok1, lambda: em.tg_store_f32(sm_buf, C, em.zext32(c1, "b1i"), z1, "sb1"), pfx="st1")
                m0 = em.air_fmax(em.air_f32("fast_fabs", z0, pfx="a0"), em.air_f32("fast_fabs", z1, pfx="a1"), "m0")
                return (em.air_fmax(c[0], m0, "mx"),)

            (mx_acc,) = em.emit_for_loop(blk_init, C, pr_nsg * 64, _pw_pass1, carried=(("rmx", "float", _F32_ZERO),), pfx="p1")
            sg_mx = em.op("sgmx", f"call fast float @air.simd_max.f32(float {mx_acc}) #15")
            em.emit_if(em.i32_cmp("eq", "%lane", 0, "mxl0"), lambda: em.tg_store_f32(sm_mx, pr_nsg, em.zext32("%sg", "mxs64"), sg_mx, "stmx"), pfx="smx")
            em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
            lt_m = em.i32_cmp("ult", "%lane", pr_nsg, "ltm")
            m_raw = em.tg_load_f32(sm_mx, pr_nsg, em.zext32(em.i32_sel(lt_m, "%lane", 0, "midx"), "m64"), "ldmx")
            tot_mx = em.op("totmx", f"call fast float @air.simd_max.f32(float {em.f32_sel(lt_m, m_raw, _F32_ZERO, 'mv')}) #15")
            row_sc = em.f32_mul(em.air_fmax(tot_mx, _EPS_SAFE_F32, "mxsafe"), _f32_llvm_hex(1.0 / float(q_a_max)), "rsc")
            inv_sc = em.f32_div(_F32_ONE, row_sc, "irsc")
            em.emit_if(em.i32_cmp("eq", "%tid", 0, "is_t0"), lambda: em.store_elem_f32("%SX", em.zext32("%row_idx", "r64"), row_sc, TensorAtom.FP32, "strsc"), pfx="sr")
            if use_tg_cache:
                em.emit_for_loop("%tid", C, pr_wg, lambda k, _: em.store_elem_f32("%Z", em.i64_offset(rbase, k, 1, "z2i"), em.f32_mul(em.tg_load_f32(sm_buf, C, em.zext32(k, "k64"), "lb"), inv_sc, "qv"), o_atom, "stq"), pfx="p2", done_lbl=ret_blk)
            else:
                def _pw_pass2(blk: str, _: tuple[str, ...]) -> None:
                    c0, c1, z0, z1, ok0, ok1 = _pw_pair(blk, "p2")
                    if ok0 is None:
                        em.store_elem_f32("%Z", em.i64_offset(rbase, c0, 1, "zq0"), em.f32_mul(z0, inv_sc, "qs0"), o_atom, "sq0")
                        em.store_elem_f32("%Z", em.i64_offset(rbase, c1, 1, "zq1"), em.f32_mul(z1, inv_sc, "qs1"), o_atom, "sq1")
                    else:
                        em.emit_if(ok0, lambda: em.store_elem_f32("%Z", em.i64_offset(rbase, c0, 1, "zq0"), em.f32_mul(z0, inv_sc, "qs0"), o_atom, "sq0"), pfx="sqz0")
                        em.emit_if(ok1, lambda: em.store_elem_f32("%Z", em.i64_offset(rbase, c1, 1, "zq1"), em.f32_mul(z1, inv_sc, "qs1"), o_atom, "sq1"), pfx="sqz1")
                em.emit_for_loop(blk_init, C, pr_nsg * 64, _pw_pass2, pfx="p2b", done_lbl=ret_blk)
        else:
            n_blks = (C + 63) // 64
            sbase = em.linear_offset_i64([("%row_idx", n_blks)], "sb")
            def _pw_blk(blk: str, _: tuple[str, ...]) -> None:
                c0, c1, z0, z1, ok0, ok1 = _pw_pair(blk, "pb")
                if do_qi8:
                    z0, z1 = _emit_block_quant_pair(em, z0, z1, 127.0, "%SX", em.i64_offset(sbase, em.i32_lshr(blk, 6, "bi"), 1, "si"), "pq")
                if ok0 is None:
                    em.store_elem_f32("%Z", em.i64_offset(rbase, c0, 1, "z0"), z0, o_atom, "s0")
                    em.store_elem_f32("%Z", em.i64_offset(rbase, c1, 1, "z1"), z1, o_atom, "s1")
                else:
                    em.emit_if(ok0, lambda: em.store_elem_f32("%Z", em.i64_offset(rbase, c0, 1, "z0"), z0, o_atom, "s0"), pfx="sz0")
                    em.emit_if(ok1, lambda: em.store_elem_f32("%Z", em.i64_offset(rbase, c1, 1, "z1"), z1, o_atom, "s1"), pfx="sz1")
            em.emit_for_loop(blk_init, C, pr_nsg * 64, _pw_blk, pfx="pf", done_lbl=ret_blk)
        return em.finish_kernel(tuple(args_rw), ret_blk, max_wg=pr_wg)

    args = [("buf_r", _atom_llvm_ty(x_atom)[1], "X")] + ([("buf_r", _atom_llvm_ty(y_atom)[1], "Y")] if is_bin else []) + [("buf_w", _atom_llvm_ty(o_atom)[1], "Z"), ("gid_u1", "", "gid")]
    em = _AirFuncEmitter(kernel_name)
    do_lbl, ret_blk = em.lbl("do_pw"), em.lbl("ret")
    em.cbr(em.i32_cmp("ult", "%gid", numel, "ok"), do_lbl, ret_blk)
    em.label(do_lbl)
    idx = em.zext32("%gid", "idx")
    y_idx = em.zext32(em.op("ygid", f"urem i32 %gid, {y_mod}"), "yidx") if (is_bin and y_mod > 0) else idx
    vx, vy = em.load_elem_f32("%X", idx, x_atom, "vx"), (em.load_elem_f32("%Y", y_idx, y_atom, "vy") if is_bin else _F32_ZERO)
    res = _eval_pw(em, vx, vy)
    em.store_elem_f32("%Z", idx, _emit_fused_epilogue_f32(em, res, plan, pfx="pwep"), o_atom, "stz")
    em.br(ret_blk)
    return em.finish_kernel(tuple(args), ret_blk, max_wg=(int(tile_plan.num_subgroups) * 32) if (tile_plan is not None and int(tile_plan.num_subgroups) > 0) else 256)


def _lower_rope_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    _reject_unsupported_simt_epilogue("rope", prog, plan)
    meta = dict(prog.metadata)
    rows, head_dim, total_rows = max(1, int(meta.get("rows", 1))), max(2, int(meta.get("head_dim", int(prog.n)))), max(1, int(prog.m))
    num_heads, half_d = max(1, int(meta.get("num_heads", max(1, total_rows // rows)))), max(1, head_dim // 2)
    sign = float(meta.get("rope_sign", -1.0 if meta.get("inverse", False) else 1.0))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = _out_atom(prog, x_atom)
    dyn_args = (("buf_r", _atom_llvm_ty(x_atom)[1], "X"), ("buf_r", "float", "COS"), ("buf_r", "float", "SIN"), ("buf_w", _atom_llvm_ty(o_atom)[1], "Y"), ("gid_u2", "", "group"))
    em = _AirFuncEmitter(kernel_name)
    ret_blk = em.extract_group_and_guard(2, (("pair_idx", half_d), ("rh_idx", total_rows)), do_pfx="do_rope")
    cs_idx = em.linear_offset_i64([("%rh_idx" if num_heads <= 1 else _emit_udiv_urem_const(em, "%rh_idx", num_heads, "rh")[0], half_d), ("%pair_idx", 1)], "csi")
    c, s_raw = em.load_elem_f32("%COS", cs_idx, TensorAtom.FP32, "cv"), em.load_elem_f32("%SIN", cs_idx, TensorAtom.FP32, "sv")
    s = em.f32_neg(s_raw, "sn") if sign < 0.0 else s_raw
    i0 = em.linear_offset_i64([("%rh_idx", head_dim), ("%pair_idx", 1)], "i0")
    i1 = em.i64_add_const(i0, half_d, "i1")
    x0, x1 = em.load_elem_f32("%X", i0, x_atom, "x0"), em.load_elem_f32("%X", i1, x_atom, "x1")
    em.store_elem_f32("%Y", i0, em.f32_sub(em.f32_mul(x0, c, "x0c"), em.f32_mul(x1, s, "x1s"), "y0"), o_atom, "sy0")
    em.store_elem_f32("%Y", i1, em.f32_add(em.f32_mul(x1, c, "x1c"), em.f32_mul(x0, s, "x0s"), "y1"), o_atom, "sy1")
    em.br(ret_blk)
    return em.finish_kernel(dyn_args, ret_blk, max_wg=(int(tile_plan.num_subgroups) * 32) if (tile_plan is not None and int(tile_plan.num_subgroups) > 0) else 64)


def _lower_repr_convert_kernel(prog: TileMonoidProgram, kernel_name: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    R, C = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    n_blks, meta = (C + 63) // 64, dict(prog.metadata)
    src_a = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    dst_a = _out_atom(prog, src_a)
    needs_fwht, needs_gauge = bool(meta.get("needs_fwht", False) or plan.emit_fwht64), bool(meta.get("needs_gauge", False))
    inv_g = str(meta.get("src_gauge", "unit")).lower() != "unit" and str(meta.get("dst_gauge", "unit")).lower() == "unit"
    q_atoms = (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM, TensorAtom.FP8_E4M3)
    src_q, dst_q, rad_m = src_a in q_atoms, dst_a in q_atoms, int(plan.rad_sign_mask) & ((1 << 64) - 1)

    vec_feasible = src_a == TensorAtom.BF16 and dst_a == TensorAtom.BF16 and not needs_gauge and (C % 64) == 0
    if tile_plan is not None:
        use_vec_4sg = bool(tile_plan.use_vec_4sg)
        if use_vec_4sg and not vec_feasible:
            raise ValueError(f"Infeasible tile_plan.use_vec_4sg=True for repr_convert ({prog.name!r}): src={src_a}, dst={dst_a}, needs_gauge={needs_gauge}, C={C}")
    else:
        use_vec_4sg = vec_feasible

    def _apply_fwht(em: _AirFuncEmitter, v0: str, v1: str) -> tuple[str, str]:
        if not needs_fwht:
            return v0, v1
        if rad_m != 0:
            em.emit_block(_emit_rad_sign_hoist((~rad_m) & ((1 << 64) - 1)))
        fw_ir, z0, z1 = _emit_fwht64_ssa(v0, v1, "%lane", "rcfw", apply_sign=(rad_m != 0))
        em.emit_block(fw_ir)
        return z0, z1

    if use_vec_4sg:
        args_v = (("buf_r", "bfloat", "X"), ("buf_w", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group"))
        em = _AirFuncEmitter(kernel_name)
        ret_blk = em.extract_group_and_guard(2, (("blk_tg", max(1, (n_blks + 3) // 4)), ("row_idx", R)), do_pfx="do_rcv")
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1")
        n_blk = em.i32_add(em.i32_shl("%blk_tg", 2, "btg4"), "%sg", "nblk")
        def _vec_body() -> None:
            idx64 = em.i64_offset(em.linear_offset_i64([("%row_idx", C)], "rb"), em.i32_add(em.i32_shl(n_blk, 6, "nb6"), "%lane2", "c0"), 1, "x0i")
            xp = em.op("xp", f"getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 {idx64}")
            xv = em.op("xv", f"load <2 x bfloat>, <2 x bfloat> addrspace(1)* {em.op('xvp', f'bitcast bfloat addrspace(1)* {xp} to <2 x bfloat> addrspace(1)*')}, align 4")
            v0, v1 = _apply_fwht(em, em.op("v0", f"fpext bfloat {em.op('b0', f'extractelement <2 x bfloat> {xv}, i64 0')} to float"), em.op("v1", f"fpext bfloat {em.op('b1', f'extractelement <2 x bfloat> {xv}, i64 1')} to float"))
            ob0, ob1 = em.op("ob0", f"fptrunc float {v0} to bfloat"), em.op("ob1", f"fptrunc float {v1} to bfloat")
            ov0 = em.op("ov0", f"insertelement <2 x bfloat> undef, bfloat {ob0}, i64 0")
            ov = em.op("ov1", f"insertelement <2 x bfloat> {ov0}, bfloat {ob1}, i64 1")
            yvp = em.op("yvp", f"bitcast bfloat addrspace(1)* {em.op('yp', f'getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 {idx64}')} to <2 x bfloat> addrspace(1)*")
            em.emit(f"  store <2 x bfloat> {ov}, <2 x bfloat> addrspace(1)* {yvp}, align 4")
        em.emit_if(em.i32_cmp("ult", n_blk, n_blks, "nbok"), _vec_body, pfx="vrc", done_lbl=ret_blk)
        return em.finish_kernel(args_v, ret_blk, max_wg=128)

    scale_mode = str(meta.get("scale_mode", "block64")).strip().lower()
    radix_pack, _ = _parse_streaming_ext_meta(meta, C, f"repr_convert ({prog.name!r})")
    q_a_max = max(1, min(127, int(meta.get("q_a_max", 127) or 127)))
    if dst_a == TensorAtom.INT8_SYM and not src_q and not needs_gauge and radix_pack[0] == 2:
        R_pk, pr_nsg, pr_wg = (R + 1) // 2, 4, 128
        args_rp = (("buf_r", _atom_llvm_ty(src_a)[1], "X"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SY_OUT"), ("tid", "", "tid"), ("group_u2", "", "group"))
        em = _AirFuncEmitter(kernel_name)
        sm_r = tuple(em.add_tg_array(f"rc_rp{i}", pr_nsg, "float") for i in range(4))
        ret_blk = em.extract_group_and_guard(2, (("pair_idx", R_pk), ("dummy_y", 1)), do_pfx="do_rcrp")
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
        row0 = em.i32_shl("%pair_idx", 1, "r0")
        row1 = em.i32_or(row0, 1, "r1")
        has_r1 = em.i32_cmp("ult", row1, R, "hr1")
        rbase0, rbase1 = em.linear_offset_i64([(row0, C)], "rb0"), em.linear_offset_i64([(row1, C)], "rb1")
        pbase = em.linear_offset_i64([("%pair_idx", C)], "pb")
        inv_c_hex = _f32_llvm_hex(1.0 / float(C))
        def _rcrp_p1(k: str, c: tuple[str, ...]) -> tuple[str, str]:
            x0 = em.load_elem_f32("%X", em.i64_offset(rbase0, k, 1, "x0i"), src_a, "x0")
            x1 = em.emit_if_val(has_r1, lambda: em.load_elem_f32("%X", em.i64_offset(rbase1, k, 1, "x1i"), src_a, "x1"), _F32_ZERO, pfx="lx1")
            return em.f32_add(c[0], em.air_f32("fast_fabs", x0, pfx="a0"), "ab0"), em.f32_add(c[1], em.air_f32("fast_fabs", x1, pfx="a1"), "ab1")
        ab0, ab1 = em.emit_for_loop("%tid", C, pr_wg, _rcrp_p1, carried=(("ab0", "float", _F32_ZERO), ("ab1", "float", _F32_ZERO)), pfx="p1")
        inv_thr0 = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab0, pr_nsg, sm_r[0], "a0"), inv_c_hex, "ma0"), _EPS_SAFE_F32, "ts0"), "it0")
        inv_thr1 = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab1, pr_nsg, sm_r[1], "a1"), inv_c_hex, "ma1"), _EPS_SAFE_F32, "ts1"), "it1")
        em.barrier()
        def _rcrp_p2(k: str, c: tuple[str, ...]) -> tuple[str, str, str, str]:
            x0 = em.load_elem_f32("%X", em.i64_offset(rbase0, k, 1, "x0i2"), src_a, "x02")
            x1 = em.emit_if_val(has_r1, lambda: em.load_elem_f32("%X", em.i64_offset(rbase1, k, 1, "x1i2"), src_a, "x12"), _F32_ZERO, pfx="lx12")
            pk, q0_f, q1_f, aq0, aq1 = _emit_ternary_quant_pack_i8(em, x0, inv_thr0, x1, inv_thr1, has_r1, "rq", base_a=radix_pack[1])
            yp = em.op("yp", f"getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 {em.i64_offset(pbase, k, 1, 'pi')}")
            em.emit(f"  store i8 {pk}, i8 addrspace(1)* {yp}, align 1")
            return em.f32_fma(c[0], x0, q0_f, "d0"), em.f32_add(c[1], aq0, "c0"), em.f32_fma(c[2], x1, q1_f, "d1"), em.f32_add(c[3], aq1, "c1")
        d0, c0_s, d1, c1_s = em.emit_for_loop("%tid", C, pr_wg, _rcrp_p2, carried=(("d0", "float", _F32_ZERO), ("c0", "float", _F32_ZERO), ("d1", "float", _F32_ZERO), ("c1", "float", _F32_ZERO)), pfx="p2")
        sc0 = em.f32_div(_emit_wg_sum_f32(em, d0, pr_nsg, sm_r[0], "rd0"), em.air_fmax(_emit_wg_sum_f32(em, c0_s, pr_nsg, sm_r[1], "rc0"), _F32_ONE, "cn0"), "sc0")
        sc1 = em.f32_div(_emit_wg_sum_f32(em, d1, pr_nsg, sm_r[2], "rd1"), em.air_fmax(_emit_wg_sum_f32(em, c1_s, pr_nsg, sm_r[3], "rc1"), _F32_ONE, "cn1"), "sc1")
        def _st_rcrp_sc() -> None:
            em.store_elem_f32("%SY_OUT", em.zext32(row0, "sr0"), sc0, TensorAtom.FP32, "sts0")
            em.emit_if(has_r1, lambda: em.store_elem_f32("%SY_OUT", em.zext32(row1, "sr1"), sc1, TensorAtom.FP32, "sts1"), pfx="st1")
        em.emit_if(em.i32_cmp("eq", "%tid", 0, "ist0"), _st_rcrp_sc, pfx="sr", done_lbl=ret_blk)
        return em.finish_kernel(args_rp, ret_blk, max_wg=pr_wg)

    if dst_a == TensorAtom.INT8_SYM and not src_q and not needs_gauge and scale_mode == "per_row" and q_a_max == 1 and not needs_fwht:
        pr_nsg, pr_wg = 4, 128
        args_t1 = (("buf_r", _atom_llvm_ty(src_a)[1], "X"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SY_OUT"), ("tid", "", "tid"), ("group_u2", "", "group"))
        em = _AirFuncEmitter(kernel_name)
        sm_r1 = tuple(em.add_tg_array(f"rc_t1_{i}", pr_nsg, "float") for i in range(2))
        ret_blk = em.extract_group_and_guard(2, (("row_idx", R), ("dummy_y", 1)), do_pfx="do_rct1")
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31")
        rbase = em.linear_offset_i64([("%row_idx", C)], "rb")
        inv_c_hex, neg1 = _f32_llvm_hex(1.0 / float(C)), _f32_llvm_hex(-1.0)
        (ab0,) = em.emit_for_loop("%tid", C, pr_wg, lambda k, c: (em.f32_add(c[0], em.air_f32("fast_fabs", em.load_elem_f32("%X", em.i64_offset(rbase, k, 1, "x1i"), src_a, "x1"), pfx="ta"), "abs"),), carried=(("ab0", "float", _F32_ZERO),), pfx="tp1")
        inv_thr = em.f32_div(_F32_ONE, em.air_fmax(em.f32_mul(_emit_wg_sum_f32(em, ab0, pr_nsg, sm_r1[0], "sa"), inv_c_hex, "ma"), _EPS_SAFE_F32, "ts"), "it")
        em.barrier()
        def _rct1_p2(k: str, c: tuple[str, ...]) -> tuple[str, str]:
            xv = em.load_elem_f32("%X", em.i64_offset(rbase, k, 1, "x2i"), src_a, "x2")
            qf = em.op("qf", f"call fast float @air.fast_clamp.f32(float {em.air_f32('fast_rint', em.f32_mul(xv, inv_thr, 'qs'), pfx='qr')}, float {neg1}, float {_F32_ONE}) #11")
            qi = em.op("qi", f"call i8 @air.convert.s.i8.f.f32(float {qf}) #11")
            yp = em.op("yp", f"getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 {em.i64_offset(rbase, k, 1, 'yi')}")
            em.emit(f"  store i8 {qi}, i8 addrspace(1)* {yp}, align 1")
            return em.f32_fma(c[0], xv, qf, "d0"), em.f32_add(c[1], em.air_f32("fast_fabs", qf, pfx="aq"), "c0")
        d0, c0_s = em.emit_for_loop("%tid", C, pr_wg, _rct1_p2, carried=(("d0", "float", _F32_ZERO), ("c0", "float", _F32_ZERO)), pfx="tp2")
        sc0 = em.f32_div(_emit_wg_sum_f32(em, d0, pr_nsg, sm_r1[0], "rd0"), em.air_fmax(_emit_wg_sum_f32(em, c0_s, pr_nsg, sm_r1[1], "rc0"), _F32_ONE, "cn0"), "sc0")
        em.emit_if(em.i32_cmp("eq", "%tid", 0, "is_t0"), lambda: em.store_elem_f32("%SY_OUT", em.zext32("%row_idx", "r64"), sc0, TensorAtom.FP32, "strsc"), pfx="sr", done_lbl=ret_blk)
        return em.finish_kernel(args_t1, ret_blk, max_wg=pr_wg)

    if dst_a == TensorAtom.INT8_SYM and not src_q and not needs_gauge and scale_mode == "per_row":
        pr_nsg = 4
        pr_wg = pr_nsg * 32
        use_tg_cache = bool(tile_plan.use_tg_cache) if tile_plan is not None else (C <= 4096)
        args_pr = (("buf_r", _atom_llvm_ty(src_a)[1], "X"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SY_OUT"), ("tid", "", "tid"), ("group_u2", "", "group"))
        em = _AirFuncEmitter(kernel_name)
        sm_mx = em.add_tg_array("rc_mx", pr_nsg, "float")
        sm_buf = em.add_tg_array("rc_buf", C, "float") if use_tg_cache else ""
        ret_blk = em.extract_group_and_guard(2, (("row_idx", R), ("dummy_y", 1)), do_pfx="do_rcpr")
        em.emit("  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1")
        rbase = em.linear_offset_i64([("%row_idx", C)], "rb")
        if needs_fwht and rad_m != 0:
            em.emit_block(_emit_rad_sign_hoist((~rad_m) & ((1 << 64) - 1)))
        blk_init_pr = em.i32_shl("%sg", 6, "sgb0")
        vec_rc = (src_a == TensorAtom.BF16) and ((C % 64) == 0)

        def _rc_pass1(blk: str, c: tuple[str, ...]) -> tuple[str, ...]:
            c0 = em.i32_add(blk, "%lane2", "c0")
            c1 = em.i32_or(c0, 1, "c1")
            if vec_rc:
                v0, v1 = _load_bf16_pair_f32(em, "%X", em.i64_offset(rbase, c0, 1, "x0i"), "rcx")
                if needs_fwht:
                    fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", em.ssa("rcfw")[1:], apply_sign=(rad_m != 0))
                    em.emit_block(fw_ir)
                if use_tg_cache:
                    em.tg_store_f32(sm_buf, C, em.zext32(c0, "b0i"), v0, "sb0")
                    em.tg_store_f32(sm_buf, C, em.zext32(c1, "b1i"), v1, "sb1")
            else:
                ok0, ok1 = em.i32_cmp("ult", c0, C, "ok0"), em.i32_cmp("ult", c1, C, "ok1")
                v0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%X", em.i64_offset(rbase, c0, 1, "x0i"), src_a, "x0"), _F32_ZERO, pfx="v0")
                v1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%X", em.i64_offset(rbase, c1, 1, "x1i"), src_a, "x1"), _F32_ZERO, pfx="v1")
                if needs_fwht:
                    fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", em.ssa("rcfw")[1:], apply_sign=(rad_m != 0))
                    em.emit_block(fw_ir)
                if use_tg_cache:
                    em.emit_if(ok0, lambda: em.tg_store_f32(sm_buf, C, em.zext32(c0, "b0i"), v0, "sb0"), pfx="st0")
                    em.emit_if(ok1, lambda: em.tg_store_f32(sm_buf, C, em.zext32(c1, "b1i"), v1, "sb1"), pfx="st1")
            m0 = em.air_fmax(em.air_f32("fast_fabs", v0, pfx="a0"), em.air_f32("fast_fabs", v1, pfx="a1"), "m0")
            return (em.air_fmax(c[0], m0, "mx"),)

        (mx_acc,) = em.emit_for_loop(blk_init_pr, C, pr_nsg * 64, _rc_pass1, carried=(("rmx", "float", _F32_ZERO),), pfx="p1")
        sg_mx = em.op("sgmx", f"call fast float @air.simd_max.f32(float {mx_acc}) #15")
        em.emit_if(em.i32_cmp("eq", "%lane", 0, "mxl0"), lambda: em.tg_store_f32(sm_mx, pr_nsg, em.zext32("%sg", "mxs64"), sg_mx, "stmx"), pfx="smx")
        em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
        lt_m = em.i32_cmp("ult", "%lane", pr_nsg, "ltm")
        m_raw = em.tg_load_f32(sm_mx, pr_nsg, em.zext32(em.i32_sel(lt_m, "%lane", 0, "midx"), "m64"), "ldmx")
        tot_mx = em.op("totmx", f"call fast float @air.simd_max.f32(float {em.f32_sel(lt_m, m_raw, _F32_ZERO, 'mv')}) #15")
        row_sc = em.f32_mul(em.air_fmax(tot_mx, _EPS_SAFE_F32, "mxsafe"), _f32_llvm_hex(1.0 / float(q_a_max)), "rsc")
        inv_sc = em.f32_div(_F32_ONE, row_sc, "irsc")
        em.emit_if(em.i32_cmp("eq", "%tid", 0, "is_t0"), lambda: em.store_elem_f32("%SY_OUT", em.zext32("%row_idx", "r64"), row_sc, TensorAtom.FP32, "strsc"), pfx="sr")
        if use_tg_cache:
            em.emit_for_loop("%tid", C, pr_wg, lambda k, _: em.store_elem_f32("%Y", em.i64_offset(rbase, k, 1, "y2i"), em.f32_mul(em.tg_load_f32(sm_buf, C, em.zext32(k, "k64"), "lb"), inv_sc, "qv"), TensorAtom.INT8_SYM, "stq"), pfx="p2", done_lbl=ret_blk)
        else:
            def _rc_pass2(blk: str, _: tuple[str, ...]) -> None:
                c0 = em.i32_add(blk, "%lane2", "q_c0")
                c1 = em.i32_or(c0, 1, "q_c1")
                if vec_rc:
                    v0, v1 = _load_bf16_pair_f32(em, "%X", em.i64_offset(rbase, c0, 1, "qx0i"), "rcq")
                    if needs_fwht:
                        fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", em.ssa("rcfw2")[1:], apply_sign=(rad_m != 0))
                        em.emit_block(fw_ir)
                    em.store_elem_f32("%Y", em.i64_offset(rbase, c0, 1, "qy0i"), em.f32_mul(v0, inv_sc, "qs0"), TensorAtom.INT8_SYM, "sq0")
                    em.store_elem_f32("%Y", em.i64_offset(rbase, c1, 1, "qy1i"), em.f32_mul(v1, inv_sc, "qs1"), TensorAtom.INT8_SYM, "sq1")
                else:
                    ok0, ok1 = em.i32_cmp("ult", c0, C, "q_ok0"), em.i32_cmp("ult", c1, C, "q_ok1")
                    v0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%X", em.i64_offset(rbase, c0, 1, "qx0i"), src_a, "qx0"), _F32_ZERO, pfx="qv0")
                    v1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%X", em.i64_offset(rbase, c1, 1, "qx1i"), src_a, "qx1"), _F32_ZERO, pfx="qv1")
                    if needs_fwht:
                        fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", em.ssa("rcfw2")[1:], apply_sign=(rad_m != 0))
                        em.emit_block(fw_ir)
                    em.emit_if(ok0, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c0, 1, "qy0i"), em.f32_mul(v0, inv_sc, "qs0"), TensorAtom.INT8_SYM, "sq0"), pfx="sqy0")
                    em.emit_if(ok1, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c1, 1, "qy1i"), em.f32_mul(v1, inv_sc, "qs1"), TensorAtom.INT8_SYM, "sq1"), pfx="sqy1")
            em.emit_for_loop(blk_init_pr, C, pr_nsg * 64, _rc_pass2, pfx="p2b", done_lbl=ret_blk)
        return em.finish_kernel(args_pr, ret_blk, max_wg=pr_wg)

    args = [("buf_r", _atom_llvm_ty(src_a)[1], "X")] + ([("buf_r", "float", "SX_IN")] if src_q else []) + ([("buf_r", "float", "GAUGE")] if needs_gauge else []) + [("buf_w", _atom_llvm_ty(dst_a)[1], "Y")] + ([("buf_w", "float", "SY_OUT")] if dst_q else []) + [("lane", "", "lane"), ("group_u2", "", "group")]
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
        s_idx = em.zext32("%row_idx", "sr64") if str(meta.get("src_scale_mode", "")).strip().lower() == "per_row" else bflat
        sxi = em.load_elem_f32("%SX_IN", s_idx, TensorAtom.FP32, "sxi")
        v0, v1 = em.f32_mul(v0, sxi, "d0"), em.f32_mul(v1, sxi, "d1")
    if needs_gauge:
        gfn = em.f32_div if inv_g else em.f32_mul
        v0 = gfn(v0, em.emit_if_val(ok0, lambda: em.load_elem_f32("%GAUGE", em.zext32(c0, "g0i"), TensorAtom.FP32, "g0"), _F32_ONE, pfx="gv0"), "g0r")
        v1 = gfn(v1, em.emit_if_val(ok1, lambda: em.load_elem_f32("%GAUGE", em.zext32(c1, "g1i"), TensorAtom.FP32, "g1"), _F32_ONE, pfx="gv1"), "g1r")
    v0, v1 = _apply_fwht(em, v0, v1)
    if dst_q:
        v0, v1 = _emit_block_quant_pair(em, v0, v1, 448.0 if dst_a == TensorAtom.FP8_E4M3 else 127.0, "%SY_OUT", bflat, "rcq")
    em.emit_if(ok0, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c0, 1, "y0i"), v0, dst_a, "s0"), pfx="st0")
    em.emit_if(ok1, lambda: em.store_elem_f32("%Y", em.i64_offset(rbase, c1, 1, "y1i"), v1, dst_a, "s1"), pfx="st1", done_lbl=ret_blk)
    return em.finish_kernel(tuple(args), ret_blk)


def _lower_recurrent_carry(prog: TileMonoidProgram, kname: str, plan: CanonicalEpiloguePlan, *, tile_plan: ParetoTilePlan | None = None) -> tuple[AirKernelSpec, str]:
    _reject_unsupported_simt_epilogue("recurrent_carry", prog, plan)
    if tile_plan is not None:
        if int(tile_plan.num_subgroups) < 1:
            raise ValueError(f"recurrent_carry ({prog.name!r}) invalid num_subgroups={tile_plan.num_subgroups}")
        if int(tile_plan.split_factor) != 1:
            raise ValueError(f"recurrent_carry ({prog.name!r}) requires split_factor=1, got {tile_plan.split_factor}")
    meta = dict(prog.metadata)
    R, D = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    n_blks, has_decay = max(1, (D + 63) // 64), len(prog.inputs) >= 5
    one_minus_decay, zero_carry_in = bool(meta.get("one_minus_decay", False)), bool(meta.get("zero_carry_in", False))
    hb_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.BF16
    u_atom = prog.inputs[3].primary_atom if len(prog.inputs) >= 4 else TensorAtom.BF16
    a_atom = prog.inputs[4].primary_atom if has_decay else TensorAtom.BF16
    sc_hint = str(meta.get("scale_dtype", "")).strip().lower()
    sc_ty, sc_al = ("half", 2) if sc_hint in ("f16", "fp16", "half") else (("bfloat", 2) if (len(prog.inputs) >= 3 and prog.inputs[2].primary_atom == TensorAtom.BF16 and sc_hint not in ("f32", "fp32", "float")) else ("float", 4))

    em = _AirFuncEmitter(kname)
    args = [("buf_r", _atom_llvm_ty(hb_atom)[1], "H_base_in"), ("buf_r", "i8", "H_carry_in"), ("buf_r", sc_ty, "H_scale_in"), ("buf_r", _atom_llvm_ty(u_atom)[1], "U_in")] + ([("buf_r", _atom_llvm_ty(a_atom)[1], "A_in")] if has_decay else []) + [("buf_w", "bfloat", "H_base_out"), ("buf_w", "i8", "H_carry_out"), ("buf_w", sc_ty, "H_scale_out"), ("lane", "", "lane"), ("group_u2", "", "group")]
    ret = em.extract_group_and_guard(2, (("blk", n_blks), ("row_idx", R)), do_pfx="rc")
    rb, bf = em.linear_offset_i64([("%row_idx", D)], "rb"), em.linear_offset_i64([("%row_idx", n_blks), ("%blk", 1)], "bf")
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    c0 = em.i32_add(em.i32_shl("%blk", 6, "b6"), "%lane2", "c0")
    c1 = em.i32_or(c0, 1, "c1")
    ok0, ok1 = em.i32_cmp("ult", c0, D, "ok0"), em.i32_cmp("ult", c1, D, "ok1")
    sc_raw = em.op("scr", f"load {sc_ty}, {sc_ty} addrspace(1)* {em.op('scp', f'getelementptr inbounds {sc_ty}, {sc_ty} addrspace(1)* %H_scale_in, i64 {bf}')}, align {sc_al}")
    hs = sc_raw if sc_ty == "float" else em.op("hs", f"fpext {sc_ty} {sc_raw} to float")

    def _step_elem(col: str, ok: str, t: str) -> tuple[str, str]:
        eidx = em.i64_offset(rb, col, 1, f"ei{t}")
        def _compute() -> str:
            hb = em.load_elem_f32("%H_base_in", eidx, hb_atom, f"hb{t}")
            h_full = hb if zero_carry_in else em.f32_fma(hb, em.load_elem_f32("%H_carry_in", eidx, TensorAtom.INT8_SYM, f"hc{t}"), hs, f"hf{t}")
            u = em.load_elem_f32("%U_in", eidx, u_atom, f"u{t}")
            if has_decay:
                dv = em.load_elem_f32("%A_in", eidx, a_atom, f"d{t}")
                s = em.f32_fma(u, em.f32_sub(_F32_ONE, dv, f"omd{t}") if one_minus_decay else dv, h_full, f"s{t}")
            else:
                s = em.f32_add(h_full, u, f"s{t}")
            ob_bf = em.op(f"ob{t}", f"fptrunc float {s} to bfloat")
            em.emit(f"  store bfloat {ob_bf}, bfloat addrspace(1)* {em.op(f'obp{t}', f'getelementptr inbounds bfloat, bfloat addrspace(1)* %H_base_out, i64 {eidx}')}, align 2")
            return em.f32_sub(s, em.op(f"obf{t}", f"fpext bfloat {ob_bf} to float"), f"rem{t}", fast=False)
        return eidx, em.emit_if_val(ok, _compute, _F32_ZERO, pfx=f"el{t}")

    eidx0, rem0 = _step_elem(c0, ok0, "0")
    eidx1, rem1 = _step_elem(c1, ok1, "1")
    amax = em.air_f32("simd_max", em.air_fmax(em.air_f32("fast_fabs", rem0, pfx="ar0"), em.air_f32("fast_fabs", rem1, pfx="ar1"), "lmx"), attr="#15", pfx="amax")
    new_sc = em.air_fmax(em.f32_div(amax, _f32_llvm_hex(127.0), "scd"), _f32_llvm_hex(1.0e-12), "nsc")
    def _st_sc() -> None:
        os_v = new_sc if sc_ty == "float" else em.op("osc", f"fptrunc float {new_sc} to {sc_ty}")
        em.emit(f"  store {sc_ty} {os_v}, {sc_ty} addrspace(1)* {em.op('osp', f'getelementptr inbounds {sc_ty}, {sc_ty} addrspace(1)* %H_scale_out, i64 {bf}')}, align {sc_al}")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, "l0"), _st_sc, pfx="ws")
    inv_sc, lo_c, hi_c = em.f32_div(_F32_ONE, new_sc, "isc"), _f32_llvm_hex(-127.0), _f32_llvm_hex(127.0)
    for ok, eidx, rem, tg in ((ok0, eidx0, rem0, "0"), (ok1, eidx1, rem1, "1")):
        def _st_q(ei: str = eidx, rv: str = rem, t: str = tg) -> None:
            qc = em.op(f"qc{t}", f"call fast float @air.fast_clamp.f32(float {em.air_f32('fast_rint', em.f32_mul(rv, inv_sc, f'qf{t}'), pfx=f'qr{t}')}, float {lo_c}, float {hi_c}) #11")
            em.emit(f"  store i8 {em.op(f'qi{t}', f'call i8 @air.convert.s.i8.f.f32(float {qc}) #11')}, i8 addrspace(1)* {em.op(f'cp{t}', f'getelementptr inbounds i8, i8 addrspace(1)* %H_carry_out, i64 {ei}')}, align 1")
        em.emit_if(ok, _st_q, pfx=f"wq{tg}")
    em.br(ret)
    return em.finish_kernel(tuple(args), ret)


# ---------------------------------------------------------------------------
# 7. Unified Dispatcher & Public API
# ---------------------------------------------------------------------------

_SIMT_LOWERERS: dict[str, Callable[..., tuple[AirKernelSpec, str]]] = {
    "rms_norm": _lower_rms_norm_kernel,
    "rms_norm_bwd": _lower_rms_norm_bwd_kernel,
    "pointwise": _lower_pointwise_kernel,
    "rope": _lower_rope_kernel,
    "repr_convert": _lower_repr_convert_kernel,
}


def _no_sg8x8(want_sg8x8: bool, desc: str) -> None:
    if want_sg8x8:
        raise ValueError(f"SG8X8 matrix-unit lowering is unsupported for {desc}")


def _make_report(
    spec: AirKernelSpec, fn_ir: str, mk: str, alg_cls: int, *, has_contract: bool = False,
    has_fwht64: bool = False, skip_fwht: bool = False, metallib_bytes: int = 0,
    weight_bpe: float | None = None, kv_bpe: float | None = None, uses_sg8x8: bool = False,
    tile_m: int = 0, tile_n: int = 0, indirect_mode: str = "", is_dual_view_kv: bool = False,
    num_strata: int = 1, split_stage: int = 0, min_smem: int = 0, xor_masks: tuple[int, ...] = (), swz_bits: int = 0,
) -> TileAirLoweringReport:
    lc = KernelLaunchContract(kernel_name=spec.name, required_block_dim=(max(1, int(spec.max_wg_size)), 1, 1), min_smem_bytes=min_smem, min_ptr_align_bytes=16)
    return TileAirLoweringReport(
        kernel_name=spec.name, monoid_kind=mk, alg_class=alg_cls, has_contract=has_contract, has_fwht64=has_fwht64,
        skip_fwht=skip_fwht, ir_lines=len(fn_ir.splitlines()), metallib_bytes=metallib_bytes, max_wg_size=spec.max_wg_size,
        arg_schema=spec.dyn_args, weight_codec_bpe=weight_bpe, kv_codec_bpe=kv_bpe, uses_simdgroup_matrix=uses_sg8x8,
        tile_m=tile_m, tile_n=tile_n, indirect_mode=indirect_mode, is_dual_view_kv=is_dual_view_kv, num_strata=num_strata,
        launch_contract=lc, split_stage=split_stage, row_reduce_xor_masks=xor_masks, sram_swizzle_bits=swz_bits,
    )


def _lower_program_into_builder(
    mb: AirModuleBuilder, prog: TileMonoidProgram, *, kernel_name: str | None = None, epilogue_expr: TileOpExpr | None = None,
    weight_codec: CodecExpr | None = None, kv_codec: CodecExpr | None = None, skip_fwht: bool = False,
    use_simdgroup_matrix: bool = False, use_matrix_units: bool | None = None, plan: ParetoTilePlan | None = None, node: NodeArch | None = None,
) -> TileAirLoweringReport:
    if isinstance(use_matrix_units, str):
        raise ValueError(f"use_matrix_units={use_matrix_units!r} heuristic was removed; pass an explicit bool and a solved ParetoTilePlan")
    if use_simdgroup_matrix and use_matrix_units is False:
        raise ValueError("Conflicting flags: use_simdgroup_matrix=True and use_matrix_units=False")
    want_sg8x8 = (use_matrix_units is True) or (use_matrix_units is None and bool(use_simdgroup_matrix))

    eff_plan = plan if plan is not None else prog.selected_plan
    kname, ep_plan = _sanitize_ident(kernel_name or f"air_tm_{prog.name}"), resolve_canonical_epilogue(prog, epilogue_expr)
    contracts, maps = _find_nodes(prog.fold)
    alg_cls, mk = int(prog.monoid.alg_class), prog.monoid.combine_kind
    split_stage = int(dict(prog.metadata).get("split_stage", 0))
    map_ek = maps[0].expr_kind if maps else ""
    # Check prog.kind BEFORE map_ek so prog.kind == "rms_norm_bwd" never falls through to forward "rms_norm"!
    simt_kind = prog.kind if prog.kind in _SIMT_LOWERERS else (map_ek if map_ek in _SIMT_LOWERERS else ("pointwise" if prog.kind == "vector" else ""))

    eff_skip_fwht = bool(skip_fwht or ep_plan.skip_fwht or dict(prog.metadata).get("skip_fwht", False))
    eff_wc, eff_kc = (weight_codec if weight_codec is not None else prog.weight_codec), (kv_codec if kv_codec is not None else prog.kv_codec)
    weight_micro = lower_codec_expr(eff_wc, direction="decode", skip_fwht=eff_skip_fwht) if eff_wc is not None else None
    kv_micro = lower_codec_expr(eff_kc, direction="decode", skip_fwht=eff_skip_fwht) if eff_kc is not None else None

    uses_sg8x8, tile_m, tile_n, ind = False, 0, 0, prog.indirect_domain
    if split_stage == 1:
        _no_sg8x8(want_sg8x8, f"SplitReduction Stage 1 program {prog.name!r} (monoid={mk!r})")
        if alg_cls == ALG_C0_COMM and mk == "sum":
            _reject_unused_codecs("split_c0_stage1", kv_codec=eff_kc)
            spec, fn_ir = _lower_split_c0_stage1_kernel(prog, kname, weight_micro=weight_micro, tile_plan=eff_plan)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
            _reject_unused_codecs("split_c1_softmax_stage1", weight_codec=eff_wc)
            spec, fn_ir = _emit_c1_online_softmax_streaming(prog, kname, None, kv_micro=kv_micro, is_split_stage1=True, tile_plan=eff_plan)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_lse":
            _reject_unused_codecs("split_c1_lse_stage1", weight_codec=eff_wc, kv_codec=eff_kc)
            spec, fn_ir = _lower_split_c1_lse_stage1_kernel(prog, kname)
        else:
            raise ValueError(f"Unsupported SplitReduction Stage 1 monoid: alg_class={alg_cls}, combine_kind={mk!r}")
    elif split_stage == 2:
        _no_sg8x8(want_sg8x8, f"SplitReduction Stage 2 program {prog.name!r} (monoid={mk!r})")
        _reject_unused_codecs(f"split_stage2_{mk}", weight_codec=eff_wc, kv_codec=eff_kc)
        if alg_cls == ALG_C0_COMM and mk == "sum":
            spec, fn_ir = _lower_split_c0_stage2_kernel(prog, kname, ep_plan)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
            spec, fn_ir = _lower_split_c1_softmax_stage2_kernel(prog, kname, ep_plan)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_lse":
            spec, fn_ir = _lower_split_c1_lse_stage2_kernel(prog, kname)
        else:
            raise ValueError(f"Unsupported SplitReduction Stage 2 monoid: alg_class={alg_cls}, combine_kind={mk!r}")
    elif ind is not None:
        _no_sg8x8(want_sg8x8, f"IndirectTileDomain(mode={ind.mode!r}) program {prog.name!r}")
        if ind.mode == "grouped_moe":
            _reject_unused_codecs("indirect_grouped_moe", kv_codec=eff_kc)
            spec, fn_ir = _lower_indirect_grouped_moe_kernel(prog, kname, ep_plan, weight_micro=weight_micro, tile_plan=eff_plan)
        elif ind.mode == "paged_kv":
            _reject_unused_codecs("indirect_paged_kv", weight_codec=eff_wc)
            spec, fn_ir = _lower_indirect_paged_kv_kernel(prog, kname, ep_plan, kv_micro=kv_micro, tile_plan=eff_plan)
        elif ind.mode == "ragged_ep":
            _reject_unused_codecs("indirect_ragged_ep", weight_codec=eff_wc, kv_codec=eff_kc)
            spec, fn_ir = _lower_indirect_ragged_ep_kernel(prog, kname, ep_plan)
        else:
            raise ValueError(f"Unsupported IndirectTileDomain mode: {ind.mode!r}")
    elif prog.kind == "recurrent_carry" or mk == "recurrent_carry":
        _no_sg8x8(want_sg8x8, f"recurrent_carry program {prog.name!r}")
        _reject_unused_codecs("recurrent_carry", weight_codec=eff_wc, kv_codec=eff_kc)
        spec, fn_ir = _lower_recurrent_carry(prog, kname, ep_plan, tile_plan=eff_plan)
    elif not contracts and simt_kind in _SIMT_LOWERERS:
        _no_sg8x8(want_sg8x8, f"SIMT program {prog.name!r} (kind={simt_kind!r})")
        _reject_unused_codecs(f"simt_{simt_kind}", weight_codec=eff_wc, kv_codec=eff_kc)
        spec, fn_ir = _SIMT_LOWERERS[simt_kind](prog, kname, ep_plan, tile_plan=eff_plan)
    elif alg_cls == ALG_C0_COMM and mk == "sum":
        _reject_unused_codecs("c0_contract", kv_codec=eff_kc)
        cn0 = contracts[0] if contracts else None
        if want_sg8x8:
            if eff_plan is None:
                raise ValueError(f"SG8X8 GEMM lowering for {prog.name!r} requires a solved ParetoTilePlan")
            if not (cn0 is not None and weight_micro is None and not cn0.rhs.is_multi_stratum and cn0.rhs.primary_atom in (TensorAtom.BF16, TensorAtom.FP32) and not ep_plan.emit_fwht64 and int(cn0.k) >= 8):
                raise ValueError(f"Program {prog.name!r} is ineligible for SG8X8 GEMM lowering; refusing silent SIMT downgrade")
            spec, fn_ir, tile_m, tile_n = _lower_c0_contract_sg8x8_kernel(prog, kname, ep_plan, tile_plan=eff_plan, node=node)
            uses_sg8x8 = True
        else:
            spec, fn_ir = _lower_c0_contract_kernel(prog, kname, ep_plan, weight_micro=weight_micro, tile_plan=eff_plan)
    elif alg_cls == ALG_C1_LIFTED and mk in ("online_lse", "welford"):
        _no_sg8x8(want_sg8x8, f"C1 row reduction {mk!r} ({prog.name!r})")
        _reject_unused_codecs(f"c1_{mk}", weight_codec=eff_wc, kv_codec=eff_kc)
        spec, fn_ir = _lower_c1_row_reduce_kernel(prog, kname, ep_plan)
    elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
        _reject_unused_codecs("c1_online_softmax", weight_codec=eff_wc)
        qk0, pv0 = (contracts[0], contracts[1]) if len(contracts) >= 2 else (None, None)
        if want_sg8x8:
            if eff_plan is None:
                raise ValueError(f"SG8X8 attention lowering for {prog.name!r} requires a solved ParetoTilePlan")
            if not (qk0 is not None and pv0 is not None and kv_micro is None and prog.dual_view_kv is None and int(qk0.k) >= 8 and int(pv0.n) >= 8):
                raise ValueError(f"Program {prog.name!r} is ineligible for SG8X8 attention lowering; refusing silent SIMT downgrade")
            spec, fn_ir, tile_m, tile_n = _lower_c1_online_softmax_sg8x8_kernel(prog, kname, ep_plan, tile_plan=eff_plan, node=node)
            uses_sg8x8 = True
        else:
            spec, fn_ir = _lower_c1_online_softmax_kernel(prog, kname, ep_plan, kv_micro=kv_micro, tile_plan=eff_plan)
    elif alg_cls == ALG_C2_INTERVAL and mk == "affine_scan":
        _no_sg8x8(want_sg8x8, f"C2 affine_scan ({prog.name!r})")
        _reject_unused_codecs("c2_affine_scan", weight_codec=eff_wc, kv_codec=eff_kc)
        spec, fn_ir = _lower_c2_affine_scan_kernel(prog, kname, ep_plan)
    elif alg_cls == ALG_C2_INTERVAL and mk == "matrix_scan":
        _no_sg8x8(want_sg8x8, f"C2 matrix_scan ({prog.name!r})")
        _reject_unused_codecs("c2_matrix_scan", weight_codec=eff_wc, kv_codec=eff_kc)
        spec, fn_ir = _lower_c2_matrix_scan_kernel(prog, kname, ep_plan)
    else:
        raise ValueError(f"Unsupported TileMonoidProgram monoid: alg_class={alg_cls}, combine_kind={mk!r}")

    if uses_sg8x8:
        if node is None:
            raise ValueError(f"SG8X8 AIR lowering ({prog.name!r}) requires an explicit NodeArch (node=) operand")
        _be = AppleAirTileBackend(node=node)
        xor_masks = _be.derive_row_reduce_xor_masks(_be.node.primary_cu.mma_units[0])
    else:
        xor_masks = _resolve_row_reduce_xor_masks(32)
    mb._register(spec, fn_ir)
    return _make_report(
        spec, fn_ir, mk, alg_cls, has_contract=bool(contracts), has_fwht64=ep_plan.has_fwht64, skip_fwht=eff_skip_fwht,
        weight_bpe=weight_micro.effective_bpe if weight_micro is not None else None,
        kv_bpe=kv_micro.effective_bpe if kv_micro is not None else None, uses_sg8x8=uses_sg8x8, tile_m=tile_m, tile_n=tile_n,
        indirect_mode=ind.mode if ind is not None else "", is_dual_view_kv=(prog.dual_view_kv is not None),
        num_strata=max((len(c.rhs.domain.strata) for c in contracts if c.rhs.domain.strata), default=1),
        split_stage=split_stage, min_smem=max(0, int(eff_plan.sram_bytes)) if eff_plan is not None else 0,
        xor_masks=xor_masks, swz_bits=max(int(eff_plan.swizzle_bits) if eff_plan is not None else 0, max((lm.swizzle_bits for _, lm in prog.sram_layouts), default=0)),
    )


def lower_tile_monoid_to_air(
    prog: TileMonoidProgram, *, kernel_name: str | None = None, epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None, weight_codec: CodecExpr | None = None, kv_codec: CodecExpr | None = None,
    skip_fwht: bool = False, use_simdgroup_matrix: bool = False, use_matrix_units: bool | None = None,
    plan: ParetoTilePlan | None = None, node: NodeArch | None = None,
) -> tuple[str, TileAirLoweringReport]:
    """Lower a single ``TileMonoidProgram`` + optional ``TileOpExpr`` & ``CodecExpr`` into AIR LLVM IR."""
    type_check_program(prog, skip_fwht=skip_fwht, weight_codec=weight_codec, kv_codec=kv_codec)
    resolved = _resolve_air_cap_for_lowering(cap, node)
    mb = AirModuleBuilder(resolved, module_name=f"tile_monoid_{_sanitize_ident(prog.name)}")
    report = _lower_program_into_builder(mb, prog, kernel_name=kernel_name, epilogue_expr=epilogue_expr, weight_codec=weight_codec, kv_codec=kv_codec, skip_fwht=skip_fwht, use_simdgroup_matrix=use_simdgroup_matrix, use_matrix_units=use_matrix_units, plan=plan, node=node)
    ir_text = mb.build_ir()
    return ir_text, replace(report, ir_lines=len(ir_text.splitlines()))


def _resolve_per_program_arg(arg: Any, n_progs: int, arg_name: str, *, allow_none_seq: bool = False) -> list[Any]:
    if allow_none_seq and arg is None:
        return [None] * n_progs
    if isinstance(arg, Sequence) and not isinstance(arg, (str, bytes)):
        if len(arg) != n_progs:
            raise ValueError(f"{arg_name} length ({len(arg)}) != programs length ({n_progs})")
        return list(arg)
    return [arg] * n_progs


def compile_tile_monoid_air_metallib(
    programs: Sequence[TileMonoidProgram], *, kernel_names: Sequence[str | None] | None = None,
    epilogues: Sequence[TileOpExpr | None] | None = None, cap: AirCapability | None = None, validate: bool = True,
    weight_codec: CodecExpr | Sequence[CodecExpr | None] | None = None, kv_codec: CodecExpr | Sequence[CodecExpr | None] | None = None,
    skip_fwht: bool = False, use_simdgroup_matrix: bool | Sequence[bool] = False, use_matrix_units: bool | Sequence[bool | None] | None = None,
    plan: ParetoTilePlan | Sequence[ParetoTilePlan | None] | None = None, node: NodeArch | None = None,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Lower and compile ALL ``programs`` into ONE validated Apple Metal 4 ``.metallib``."""
    if not programs:
        raise ValueError("compile_tile_monoid_air_metallib requires at least one program")
    resolved = _resolve_air_cap_for_lowering(cap, node)
    n_p = len(programs)
    if kernel_names is not None and len(kernel_names) != n_p:
        raise ValueError(f"kernel_names length ({len(kernel_names)}) != programs length ({n_p})")
    if epilogues is not None and len(epilogues) != n_p:
        raise ValueError(f"epilogues length ({len(epilogues)}) != programs length ({n_p})")

    w_codecs = _resolve_per_program_arg(weight_codec, n_p, "weight_codec", allow_none_seq=True)
    k_codecs = _resolve_per_program_arg(kv_codec, n_p, "kv_codec", allow_none_seq=True)
    sg_flags = _resolve_per_program_arg(use_simdgroup_matrix, n_p, "use_simdgroup_matrix")
    mu_flags = _resolve_per_program_arg(use_matrix_units, n_p, "use_matrix_units")
    plans_list = _resolve_per_program_arg(plan, n_p, "plan")

    mb, used_names, raw_reports = AirModuleBuilder(resolved, module_name="mesh_tile_monoid_unified_air"), set(), []
    for idx, prog in enumerate(programs):
        type_check_program(prog, skip_fwht=skip_fwht, weight_codec=w_codecs[idx], kv_codec=k_codecs[idx])
        base_name = _sanitize_ident((kernel_names[idx] if kernel_names is not None else None) or f"air_tm_{prog.name}")
        kname, suffix = base_name, 1
        while kname in used_names:
            kname, suffix = f"{base_name}_{suffix}", suffix + 1
        used_names.add(kname)
        raw_reports.append(_lower_program_into_builder(mb, prog, kernel_name=kname, epilogue_expr=(epilogues[idx] if epilogues is not None else None), weight_codec=w_codecs[idx], kv_codec=k_codecs[idx], skip_fwht=skip_fwht, use_simdgroup_matrix=bool(sg_flags[idx]), use_matrix_units=mu_flags[idx], plan=plans_list[idx], node=node))

    blob = compile_air_metallib(mb.build_ir(), resolved, validate=validate)
    return blob, [replace(r, metallib_bytes=len(blob)) for r in raw_reports]


def _lower_chunked_c2_affine_scan_air_pair(
    prog: TileMonoidProgram, splits: int, base_kernel_name: str, plan: CanonicalEpiloguePlan,
) -> tuple[tuple[AirKernelSpec, str], tuple[AirKernelSpec, str]]:
    """Zero-scratch 2-stage chunked associative C2 affine scan in Metal 4 AIR."""
    if plan.emit_fwht64:
        raise ValueError(f"Chunked C2 affine scan ({prog.name!r}) does not support emit_fwht64=True; elide via skip_fwht=True or use single-stage C2 scan")
    B, L, D, is_scalar, is_rev, _, a_atom, b_atom, y_atom = _parse_affine_scan_spec(prog)
    S, chunk = int(splits), (L + int(splits) - 1) // int(splits)
    first_sp = (S - 1) if is_rev else 0

    def _build_stage(stage: int) -> tuple[AirKernelSpec, str]:
        p = f"s{stage}"
        ca_k = "buf_w" if stage == 1 else "buf_r"
        dyn_args = (("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), (ca_k, "float", "CA"), (ca_k, "float", "CB"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"), ("lane", "", "lane"), ("group_u3", "", "group"))
        em = _AirFuncEmitter(_sanitize_ident(f"{base_kernel_name}_{'z1_summary' if stage == 1 else 'z2_apply'}"))
        ret = em.extract_group_and_guard(3, (("d_blk", None), ("sp_idx", S), ("b_idx", B)), do_pfx=p)
        em.emit("  %d_base = shl nuw i32 %d_blk, 5\n  %d_idx = add nuw i32 %d_base, %lane")
        d_ok = em.i32_cmp("ult", "%d_idx", D, f"{p}_dok")
        run_ok = d_ok if stage == 1 else em.i1_and(d_ok, em.i32_cmp("ne", "%sp_idx", first_sp, f"{p}_nf"), f"{p}_ok")

        def _body() -> None:
            d64 = em.zext32("%d_idx", f"{p}_d64")
            t_start, t_end = _emit_split_chunk_bounds(em, "%sp_idx", chunk, L, f"{p}_t")
            def _run() -> None:
                n_steps = em.i32_sub(t_end, t_start, f"{p}_ns")
                a_b_base, b_b_base = em.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], f"{p}_ab"), em.linear_offset_i64([("%b_idx", L * D)], f"{p}_bb")
                def _load_ab(step_phi: str) -> tuple[str, str, str]:
                    t_v = em.i32_sub(em.i32_sub(t_end, 1, f"{p}_tm1"), step_phi, f"{p}_tv") if is_rev else em.i32_add(t_start, step_phi, f"{p}_tv")
                    t64, (av,) = _emit_affine_scan_load_a(em, a_b_base, a_atom, is_scalar, is_rev, L, D, t_v, (d64,), p, zero_at_fwd_t0=True)
                    bd_idx = em.i64_add(em.i64_add(b_b_base, em.i64_mul(t64, D, f"{p}_bo"), f"{p}_brb"), d64, f"{p}_bi")
                    return av, em.load_elem_f32("%B", bd_idx, b_atom, f"{p}_bv"), bd_idx

                if stage == 1:
                    is_fc = em.i32_cmp("eq", "%sp_idx", first_sp, "s1_ifc")
                    def _s1_step(step_phi: str, c: tuple[str, ...]) -> tuple[str, str]:
                        av, bv, bd_idx = _load_ab(step_phi)
                        ls_n = em.f32_add(em.f32_mul(av, c[1], "s1_ah"), bv, "s1_lsn")
                        em.emit_if(is_fc, lambda: em.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em, ls_n, plan, pfx="s1_ep"), y_atom, "s1_st"), pfx="s1_wy")
                        return em.f32_mul(c[0], av, "s1_pan"), ls_n
                    pa_fin, ls_fin = em.emit_for_loop(0, n_steps, 1, _s1_step, carried=(("pa", "float", _F32_ONE), ("ls", "float", _F32_ZERO)), pfx="s1_lp")
                    c_idx = em.i64_add(em.linear_offset_i64([("%b_idx", S * D), ("%sp_idx", D)], "s1_cb"), d64, "s1_ci")
                    em.store_elem_f32("%CA", c_idx, pa_fin, TensorAtom.FP32, "s1_sca")
                    em.store_elem_f32("%CB", c_idx, ls_fin, TensorAtom.FP32, "s1_scb")
                else:
                    c_b_base = em.linear_offset_i64([("%b_idx", S * D)], "s2_cb")
                    n_carry = em.i32_sub(S - 1, "%sp_idx", "s2_nc") if is_rev else "%sp_idx"
                    def _cy_step(k_phi: str, c: tuple[str, ...]) -> tuple[str]:
                        k_sp = em.i32_sub(S - 1, k_phi, "s2_ksp") if is_rev else k_phi
                        ck = em.i64_add(em.i64_add(c_b_base, em.i64_mul(em.zext32(k_sp, "s2_k64"), D, "s2_ko"), "s2_kr"), d64, "s2_ci")
                        return (em.f32_add(em.f32_mul(em.load_elem_f32("%CA", ck, TensorAtom.FP32, "s2_ca"), c[0], "s2_cam"), em.load_elem_f32("%CB", ck, TensorAtom.FP32, "s2_cbv"), "s2_cn"),)
                    (carry_val,) = em.emit_for_loop(0, n_carry, 1, _cy_step, carried=(("cy", "float", _F32_ZERO),), pfx="s2_cy")
                    def _s2_step(step_phi: str, c: tuple[str, ...]) -> tuple[str]:
                        av, bv, bd_idx = _load_ab(step_phi)
                        st_n = em.f32_add(em.f32_mul(av, c[0], "s2_ah"), bv, "s2_stn")
                        em.store_elem_f32("%Y", bd_idx, _emit_fused_epilogue_f32(em, st_n, plan, pfx="s2_ep"), y_atom, "s2_st")
                        return (st_n,)
                    em.emit_for_loop(0, n_steps, 1, _s2_step, carried=(("st", "float", carry_val),), pfx="s2_lp")
            em.emit_if(em.i32_cmp("ult", t_start, L, f"{p}_tsok"), _run, pfx=f"{p}_tsg")

        em.emit_if(run_ok, _body, pfx=f"{p}_dg", done_lbl=ret)
        return em.finish_kernel(dyn_args, ret)

    return _build_stage(1), _build_stage(2)


def compile_chunked_c2_affine_scan_air_metallib(
    prog: TileMonoidProgram, *, splits: int | None = None, kernel_prefix: str | None = None,
    epilogue_expr: TileOpExpr | None = None, cap: AirCapability | None = None, validate: bool = True,
    plan: ParetoTilePlan | None = None, node: NodeArch | None = None,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Compile a zero-scratch 2-stage chunked associative C2 affine scan into ONE validated ``.metallib``."""
    type_check_program(prog)
    _reject_unused_codecs("c2_chunked_affine_scan", weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
    eff_plan = plan if plan is not None else prog.selected_plan
    if splits is None:
        if eff_plan is None:
            raise ValueError(f"compile_chunked_c2_affine_scan_air_metallib({prog.name!r}) requires an explicit splits or solved ParetoTilePlan operand")
        eff_splits = int(eff_plan.split_factor)
    else:
        eff_splits = int(splits)
    if eff_splits < 2:
        raise ValueError(f"splits must be >= 2 for chunked C2 AIR scan, got {eff_splits}")
    if eff_plan is not None and int(eff_plan.num_subgroups) != 1:
        raise ValueError(f"Chunked C2 AIR scan requires num_subgroups=1, got {eff_plan.num_subgroups}")
    if prog.monoid.combine_kind != "affine_scan":
        raise ValueError(f"Expected affine_scan monoid, got {prog.monoid.combine_kind!r}")
    c = _resolve_air_cap_for_lowering(cap, node)
    pfx, ep_plan = _sanitize_ident(kernel_prefix or f"air_tm_c2_chunked_{prog.name}_sp{eff_splits}"), resolve_canonical_epilogue(prog, epilogue_expr)
    (sp1, ir1), (sp2, ir2) = _lower_chunked_c2_affine_scan_air_pair(prog, eff_splits, pfx, ep_plan)
    mb = AirModuleBuilder(c, module_name="mesh_tile_monoid_c2_chunked_air")
    mb._register(sp1, ir1); mb._register(sp2, ir2)
    mlib = compile_air_metallib(mb.build_ir(), c, validate=validate)
    swz_bits, min_smem, xor_masks = (int(eff_plan.swizzle_bits) if eff_plan is not None else 0), (max(0, int(eff_plan.sram_bytes)) if eff_plan is not None else 0), _resolve_row_reduce_xor_masks(32)
    return mlib, [_make_report(sp, ir_t, "affine_scan", prog.monoid.alg_class, has_fwht64=ep_plan.has_fwht64, skip_fwht=ep_plan.skip_fwht, metallib_bytes=len(mlib), split_stage=si, min_smem=min_smem, xor_masks=xor_masks, swz_bits=swz_bits) for si, (sp, ir_t) in enumerate(((sp1, ir1), (sp2, ir2)), start=1)]


def compile_split_reduction_air_metallib(
    split_plan: SplitReductionPlan, *, kernel_prefix: str | None = None, epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None, validate: bool = True, weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None, skip_fwht: bool = False, plan: ParetoTilePlan | None = None, node: NodeArch | None = None,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Lower and compile BOTH stages of a ``SplitReductionPlan`` into ONE validated ``.metallib``."""
    if not isinstance(split_plan, SplitReductionPlan):
        raise TypeError(f"Expected SplitReductionPlan, got {type(split_plan)}")
    eff_plan = plan if plan is not None else split_plan.original_prog.selected_plan
    pfx = _sanitize_ident(kernel_prefix or f"air_tm_{split_plan.original_prog.name}_split{split_plan.splits}")
    return compile_tile_monoid_air_metallib(
        (split_plan.stage1_partial_prog, split_plan.stage2_combine_prog), kernel_names=(f"{pfx}_stage1", f"{pfx}_stage2"),
        epilogues=(None, epilogue_expr), cap=cap, validate=validate, weight_codec=(weight_codec, None), kv_codec=(kv_codec, None),
        skip_fwht=skip_fwht, plan=(eff_plan, eff_plan), node=node,
    )


__all__ = [
    "TileAirLoweringReport",
    "compile_chunked_c2_affine_scan_air_metallib",
    "compile_split_reduction_air_metallib",
    "compile_tile_monoid_air_metallib",
    "lower_tile_monoid_to_air",
]
