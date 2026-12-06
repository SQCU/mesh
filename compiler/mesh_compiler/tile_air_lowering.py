# SPDX-License-Identifier: Apache-2.0
"""Staged Orthogonal Fragment Composition for Apple Silicon AIR64 Lowering.

Every Apple Silicon kernel is synthesized by composing 5 orthogonal fragments:
    Kernel = Encode/Publish(C_out, Transfer) o Basis(B_out)
           o MonoidBody(C0 | C1 | C2)
           o Basis(B_in) o Decode(C_in)

Zero per-(op x codec x shape) Cartesian shader generators; pure stdlib + air_emitter.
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
    emit_codec_air_ssa_i8,
    lower_codec_expr,
)
from .contract_ir import EpilogueSpec, TensorAtom
from .hardware_model import NODE_REGISTRY, HwOperand, NodeArch
from .tile_monoid_ir import (
    AffineGuard,
    AppleAirTileBackend,
    ContractNode,
    MapCoordNode,
    MonoidFoldNode,
    OrthoTransformKind,
    SplitReductionPlan,
    TileMonoidProgram,
    TileOpExpr,
    derive_row_reduce_xor_masks_from_morphism,
)
from .vreg_verifier import KernelLaunchContract

_NEG_SENTINEL_F32 = _f32_llvm_hex(-1.0e30)
_NEG_EMPTY_THRESH_F32 = _f32_llvm_hex(-1.0e29)
_EPS_SAFE_F32 = _f32_llvm_hex(1.0e-30)
_F32_ZERO = "0.000000e+00"
_F32_ONE = "1.000000e+00"
_BUF_AIR_TY: dict[str, str] = {"u8": "i8", "i8": "i8", "u16": "i16", "u32": "i32", "f16": "half", "bf16": "bfloat", "f32": "float"}


# ---------------------------------------------------------------------------
# 1. Public Report, Epilogue/Transfer Plan & Shared Helpers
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
                self,
                "launch_contract",
                KernelLaunchContract(kernel_name=self.kernel_name, required_block_dim=(wg, 1, 1), min_smem_bytes=0, min_ptr_align_bytes=16),
            )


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
    direct_ring_publish: bool = False
    ring_strip_elems: int = 0

    @property
    def emit_fwht64(self) -> bool:
        return self.has_fwht64 and not self.skip_fwht


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip()) or "tile_kernel"
    return ("k_" + cleaned) if cleaned[0].isdigit() else cleaned


def _atom_llvm_ty(atom: TensorAtom) -> tuple[str, str, int]:
    if atom == TensorAtom.FP32:
        return "float", "float", 4
    if atom in (TensorAtom.ZERO, TensorAtom.STREAM_LUT_I8, TensorAtom.INT8_SYM, TensorAtom.INT4_SYM, TensorAtom.FP8_E4M3, TensorAtom.NVFP4_E2M1):
        return "i8", "i8", 1
    return "bfloat", "bfloat", 2


def _out_atom(prog: TileMonoidProgram, fallback: TensorAtom = TensorAtom.BF16) -> TensorAtom:
    return prog.outputs[0].primary_atom if prog.outputs else fallback


def _find_nodes(fold: MonoidFoldNode) -> tuple[list[ContractNode], list[MapCoordNode]]:
    contracts = [n for n in fold.body if isinstance(n, ContractNode)]
    maps = [n for n in fold.body if isinstance(n, MapCoordNode)]
    return contracts, maps


def _extract_epilogue_plan(prog: TileMonoidProgram, ep_expr: TileOpExpr | None = None) -> _FusedEpiloguePlan:
    ep = prog.epilogue
    params = dict(ep.params)
    meta = dict(prog.metadata)
    scale = float(params.get("alpha", params.get("scale", 1.0)))
    if scale == 1.0:
        scale = float(meta.get("alpha", meta.get("scale", 1.0)))
    beta = float(params.get("beta", 0.0))
    softcap = float(params.get("softcap", 0.0) or meta.get("softcap", 0.0))
    act = str(params.get("activation", params.get("act", "") or "")).lower()
    if not act and str(getattr(ep, "expr_kind", "")).lower() in ("silu", "gelu", "relu", "tanh"):
        act = str(ep.expr_kind).lower()
    if not act:
        for cand in (*(meta.get("epilogue_op_kinds", ()) or ()), *(params.get("epilogue_ops", ()) or ())):
            ck = str(getattr(cand, "expr_kind", cand) or "").strip().lower()
            if ck in ("silu", "gelu", "relu", "tanh"):
                act = ck
                break
    if not act:
        op_k_meta = str(params.get("op_kind", meta.get("op_kind", ""))).lower()
        if op_k_meta in ("silu", "gelu", "relu", "tanh"):
            act = op_k_meta
    has_bias = bool(params.get("has_bias", False))
    has_res = bool(params.get("has_residual", beta != 0.0))
    has_fwht = bool(
        ep.ortho_transform in (
            OrthoTransformKind.FWHT64,
            getattr(OrthoTransformKind, "FWHT64_RAD", OrthoTransformKind.FWHT64),
        )
        or meta.get("emit_fwht64", False)
    )
    skip_fwht = bool(meta.get("skip_fwht", False))
    walsh_row = int(params.get("walsh_row", meta.get("walsh_row", 0)))
    direct_ring = bool(meta.get("direct_ring_publish", False) or str(meta.get("publish_mode", "")).upper() == "DIRECT_RING")
    ring_strip = int(meta.get("ring_strip_elems", 0))

    if ep_expr is not None:
        stack = [ep_expr]
        while stack:
            cur = stack.pop()
            k = getattr(cur, "op", "")
            p = dict(getattr(cur, "params", ()))
            if k in ("scale", "mul_const"):
                scale *= float(p.get("scale", p.get("alpha", 1.0)) or 1.0)
            elif k in ("silu", "gelu", "relu", "tanh"):
                act = k
            elif k == "softcap":
                softcap = float(p.get("softcap", p.get("cap", softcap)) or softcap)
            elif k == "bias":
                has_bias = True
            elif k == "residual":
                has_res, beta = True, float(p.get("beta", 1.0))
            elif k in ("fwht64", "rad_fwht64"):
                has_fwht = True
                walsh_row = int(p.get("walsh_row", walsh_row))
            elif k == "direct_ring_publish":
                direct_ring = True
                ring_strip = int(p.get("strip_elems", ring_strip))
            for ch in getattr(cur, "args", ()):
                if isinstance(ch, TileOpExpr):
                    stack.append(ch)

    return _FusedEpiloguePlan(scale, beta, softcap, act, has_bias, has_res, has_fwht, skip_fwht, walsh_row, direct_ring, ring_strip)


def _resolve_node_arch_from_cap(cap: AirCapability | None) -> NodeArch:
    if cap is not None:
        sil = str(cap.apple_silicon_capability or "").lower()
        for key in (sil, sil.replace("apple_", "")):
            if key in NODE_REGISTRY:
                return NODE_REGISTRY[key]
        if "m4" in sil and "m4_pro" in NODE_REGISTRY:
            return NODE_REGISTRY["m4_pro"]
        if "m5_max" in sil and "m5_max" in NODE_REGISTRY:
            return NODE_REGISTRY["m5_max"]
    return AppleAirTileBackend().node


def _resolve_row_reduce_xor_masks(width: int = 32) -> tuple[int, ...]:
    masks: list[int] = []
    step = max(1, int(width) // 2)
    while step >= 1:
        masks.append(step)
        step >>= 1
    return tuple(masks)


# ---------------------------------------------------------------------------
# 2. Composable AIR64 SSA Emitter Core
# ---------------------------------------------------------------------------


class _AirFuncEmitter:
    """Composable AIR64 LLVM SSA builder with structured control flow, SIMD reductions, and SG8x8 ops."""

    def __init__(self, kernel_name: str) -> None:
        self.kernel_name = kernel_name
        self._id = 0
        self.globals: list[str] = []
        self.lines: list[str] = []
        self.cur_block = "entry"

    def ssa(self, pfx: str = "v") -> str:
        self._id += 1
        return f"%{pfx}_{self._id}"

    def lbl(self, pfx: str = "bb") -> str:
        self._id += 1
        return f"{pfx}_{self._id}"

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def emit_block(self, raw_ir: str) -> None:
        for ln in (raw_ir or "").splitlines():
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

    # Integer & 64-bit addressing
    def i32_add(self, a: str | int, b: str | int, pfx: str = "ia", flags: str = "nuw ") -> str:
        return self.op(pfx, f"add {flags}i32 {a}, {b}")

    def i32_sub(self, a: str | int, b: str | int, pfx: str = "is", flags: str = "nuw ") -> str:
        return self.op(pfx, f"sub {flags}i32 {a}, {b}")

    def i32_mul(self, a: str | int, b: str | int, pfx: str = "im", flags: str = "nuw ") -> str:
        return self.op(pfx, f"mul {flags}i32 {a}, {b}")

    def i32_shl(self, a: str, sh: int | str, pfx: str = "sh", flags: str = "nuw ") -> str:
        return self.op(pfx, f"shl {flags}i32 {a}, {sh}")

    def i32_lshr(self, a: str, sh: int | str, pfx: str = "sr") -> str:
        return self.op(pfx, f"lshr i32 {a}, {sh}")

    def i32_and(self, a: str, b: str | int, pfx: str = "an") -> str:
        return self.op(pfx, f"and i32 {a}, {b}")

    def i32_or(self, a: str, b: str | int, pfx: str = "or") -> str:
        return self.op(pfx, f"or i32 {a}, {b}")

    def i32_cmp(self, pred: str, a: str | int, b: str | int, pfx: str = "ic") -> str:
        return self.op(pfx, f"icmp {pred} i32 {a}, {b}")

    def i32_sel(self, cond: str, t_val: str | int, f_val: str | int, pfx: str = "isl") -> str:
        return self.op(pfx, f"select i1 {cond}, i32 {t_val}, i32 {f_val}")

    def i1_and(self, a: str, b: str, pfx: str = "ba") -> str:
        return b if a == "true" else (a if b == "true" else self.op(pfx, f"and i1 {a}, {b}"))

    def zext32(self, v: str, pfx: str = "z64") -> str:
        return self.op(pfx, f"zext i32 {v} to i64")

    def i64_add(self, a: str | int, b: str | int, pfx: str = "a64") -> str:
        return self.op(pfx, f"add nuw i64 {a}, {b}")

    def i64_mul(self, a: str | int, b: str | int, pfx: str = "m64") -> str:
        return self.op(pfx, f"mul nuw i64 {a}, {b}")

    def i64_offset(self, base64: str, idx_i32: str, stride: int = 1, pfx: str = "io") -> str:
        v64 = self.zext32(idx_i32, f"{pfx}_z")
        off = v64 if stride == 1 else self.i64_mul(v64, int(stride), f"{pfx}_m")
        return off if base64 == "0" else self.i64_add(base64, off, f"{pfx}_a")

    def linear_offset_i64(self, terms: Sequence[tuple[str, int]], pfx: str = "lin") -> str:
        acc = "0"
        for i, (idx, stride) in enumerate(terms):
            if stride == 0:
                continue
            acc = self.i64_offset(acc, idx, stride, f"{pfx}_{i}")
        return acc

    # Float & math primitives
    def f32_add(self, a: str, b: str, pfx: str = "fa", fast: bool = True) -> str:
        return self.op(pfx, f"fadd {'fast ' if fast else ''}float {a}, {b}")

    def f32_sub(self, a: str, b: str, pfx: str = "fs", fast: bool = True) -> str:
        return self.op(pfx, f"fsub {'fast ' if fast else ''}float {a}, {b}")

    def f32_mul(self, a: str, b: str, pfx: str = "fm", fast: bool = True) -> str:
        return self.op(pfx, f"fmul {'fast ' if fast else ''}float {a}, {b}")

    def f32_div(self, a: str, b: str, pfx: str = "fd", fast: bool = True) -> str:
        return self.op(pfx, f"fdiv {'fast ' if fast else ''}float {a}, {b}")

    def f32_fma(self, a: str, b: str, c: str, pfx: str = "fma") -> str:
        return self.op(pfx, f"call fast float @air.fma.f32(float {a}, float {b}, float {c})")

    def f32_max(self, a: str, b: str, pfx: str = "fmx") -> str:
        return self.op(pfx, f"call fast float @air.fast_fmax.f32(float {a}, float {b})")

    def f32_exp2(self, a: str, pfx: str = "ex2") -> str:
        return self.op(pfx, f"call fast float @air.fast_exp2.f32(float {a})")

    def f32_log(self, a: str, pfx: str = "lg") -> str:
        return self.op(pfx, f"call fast float @air.fast_log.f32(float {a})")

    def f32_rsqrt(self, a: str, pfx: str = "rsq") -> str:
        return self.op(pfx, f"call fast float @air.fast_rsqrt.f32(float {a})")

    def f32_sel(self, cond: str, t_val: str, f_val: str, pfx: str = "fsl") -> str:
        return self.op(pfx, f"select i1 {cond}, float {t_val}, float {f_val}")

    def simd_shfl_xor(self, val: str, mask: int, pfx: str = "sx") -> str:
        return self.op(pfx, f"call float @air.simd_shuffle_xor.f32(float {val}, i16 {mask})")

    def simd_reduce_sum(self, val: str, pfx: str = "rsum", masks: Sequence[int] = (16, 8, 4, 2, 1)) -> str:
        cur = val
        for m in masks:
            cur = self.f32_add(cur, self.simd_shfl_xor(cur, m, f"{pfx}_s{m}"), f"{pfx}_a{m}")
        return cur

    def simd_reduce_max(self, val: str, pfx: str = "rmax", masks: Sequence[int] = (16, 8, 4, 2, 1)) -> str:
        cur = val
        for m in masks:
            cur = self.f32_max(cur, self.simd_shfl_xor(cur, m, f"{pfx}_s{m}"), f"{pfx}_m{m}")
        return cur

    # Typed global / threadgroup memory access
    def load_elem_f32(self, ptr: str, idx64: str, atom: TensorAtom, pfx: str = "ld") -> str:
        lty, _, al = _atom_llvm_ty(atom)
        gp = self.op(f"{pfx}_p", f"getelementptr inbounds {lty}, {lty} addrspace(1)* {ptr}, i64 {idx64}")
        raw = self.op(f"{pfx}_r", f"load {lty}, {lty} addrspace(1)* {gp}, align {al}")
        if lty == "float":
            return raw
        if lty == "bfloat":
            return self.op(pfx, f"fpext bfloat {raw} to float")
        return self.op(pfx, f"sitofp i8 {raw} to float")

    def store_elem_f32(self, ptr: str, idx64: str, val_f32: str, atom: TensorAtom, pfx: str = "st", *, coherent: bool = False) -> None:
        lty, _, al = _atom_llvm_ty(atom)
        gp = self.op(f"{pfx}_p", f"getelementptr inbounds {lty}, {lty} addrspace(1)* {ptr}, i64 {idx64}")
        if lty == "float":
            if coherent:
                bi = self.op(f"{pfx}_i32", f"bitcast float {val_f32} to i32")
                pi = self.op(f"{pfx}_pi32", f"bitcast float addrspace(1)* {gp} to i32 addrspace(1)*")
                self.emit(f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 {bi}, i32 addrspace(1)* noundef align 4 {pi}) #9")
                return
            v = val_f32
        elif lty == "bfloat":
            v = self.op(f"{pfx}_bf", f"fptrunc float {val_f32} to bfloat")
            if coherent:
                bi = self.op(f"{pfx}_i16", f"bitcast bfloat {v} to i16")
                pi = self.op(f"{pfx}_pi16", f"bitcast bfloat addrspace(1)* {gp} to i16 addrspace(1)*")
                self.emit(f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 {bi}, i16 addrspace(1)* noundef align 2 {pi}) #9")
                return
        else:
            v = self.op(f"{pfx}_i8", f"fptosi float {val_f32} to i8")
        self.emit(f"  store {lty} {v}, {lty} addrspace(1)* {gp}, align {al}")

    def alloc_tg(self, name: str, elems: int, ir_ty: str = "float", align: int = 16) -> str:
        sym = f"@tg_{self.kernel_name}_{name}"
        self.globals.append(f"{sym} = internal addrspace(3) global [{elems} x {ir_ty}] undef, align {align}")
        return sym

    def tg_gep(self, sym: str, elems: int, ir_ty: str, idx64: str, pfx: str = "tgp") -> str:
        return self.op(pfx, f"getelementptr inbounds [{elems} x {ir_ty}], [{elems} x {ir_ty}] addrspace(3)* {sym}, i64 0, i64 {idx64}")

    def sg8x8_load_tg(self, sym: str, elems: int, off64: str, ld: int, *, transposed: bool = False, pfx: str = "ml") -> str:
        ptr = self.tg_gep(sym, elems, "bfloat", off64, f"{pfx}_p")
        dims, strides = (f"<i64 8, i64 {ld}>", f"<i64 {ld}, i64 1>") if transposed else (f"<i64 {ld}, i64 8>", f"<i64 1, i64 {ld}>")
        return self.op(pfx, f"tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p3bf16(bfloat addrspace(3)* nocapture readonly {ptr}, <2 x i64> {dims}, <2 x i64> {strides}, <2 x i64> zeroinitializer) #17")

    def sg8x8_mma(self, ma: str, mb: str, acc: str, pfx: str = "mma") -> str:
        return self.op(pfx, f"tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat> {ma}, <64 x bfloat> {mb}, <64 x float> {acc}) #15")

    def sg8x8_store_tg(self, mat: str, ptr_f32_p3: str) -> None:
        self.emit(f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> {mat}, float addrspace(3)* nocapture writeonly {ptr_f32_p3}, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #18")

    # Structured control flow
    def extract_group_and_guard(self, ndim: int, dims: Sequence[tuple[str, int | None]], *, do_pfx: str = "do") -> str:
        ret_lbl = self.lbl("ret")
        guard = "true"
        for i, (nm, bound) in enumerate(dims):
            if ndim == 1:
                self.emit(f"  %{nm} = add i32 %group, 0")
            else:
                self.emit(f"  %{nm} = extractelement <{ndim} x i32> %group, i32 {i}")
            if bound is not None:
                guard = self.i1_and(guard, self.i32_cmp("ult", f"%{nm}", int(bound), f"g{i}"), f"ga{i}")
        if guard != "true":
            do_lbl = self.lbl(do_pfx)
            self.cbr(guard, do_lbl, ret_lbl)
            self.label(do_lbl)
        return ret_lbl

    def emit_if(self, cond: str, body_fn: Callable[[], None], *, pfx: str = "if", done_lbl: str | None = None) -> None:
        t_lbl = self.lbl(f"{pfx}_t")
        end_lbl = done_lbl or self.lbl(f"{pfx}_e")
        self.cbr(cond, t_lbl, end_lbl)
        self.label(t_lbl)
        body_fn()
        self.br(end_lbl)
        if done_lbl is None:
            self.label(end_lbl)

    def emit_if_val(self, cond: str, body_fn: Callable[[], str], fallback: str, *, ty: str = "float", pfx: str = "iv") -> str:
        entry_blk = self.cur_block
        t_lbl, end_lbl = self.lbl(f"{pfx}_t"), self.lbl(f"{pfx}_e")
        self.cbr(cond, t_lbl, end_lbl)
        self.label(t_lbl)
        val = body_fn()
        t_end = self.cur_block
        self.br(end_lbl)
        self.label(end_lbl)
        return self.op(f"{pfx}_r", f"phi {ty} [ {val}, %{t_end} ], [ {fallback}, %{entry_blk} ]")

    def emit_for_loop(
        self,
        start: str | int,
        end: str | int,
        step: int,
        body_fn: Callable[[str, tuple[str, ...]], tuple[str, ...]],
        *,
        carried: Sequence[tuple[str, str, str]] = (),
        pfx: str = "lp",
    ) -> tuple[str, ...]:
        pre_blk = self.cur_block
        hdr, body, exit_lbl = self.lbl(f"{pfx}_h"), self.lbl(f"{pfx}_b"), self.lbl(f"{pfx}_x")
        self.br(hdr)
        self.label(hdr)
        iv = self.ssa(f"{pfx}_i")
        iv_next = self.ssa(f"{pfx}_in")
        phi_pos = len(self.lines)
        self.emit(f"  {iv} = phi i32 [ {start}, %{pre_blk} ], [ {iv_next}, %__LATCH__ ]")
        c_phis: list[tuple[str, str, str]] = []
        for nm, ty, init_v in carried:
            pv = self.ssa(f"{pfx}_{nm}")
            c_phis.append((pv, ty, init_v))
            self.emit(f"  {pv} = phi {ty} [ {init_v}, %{pre_blk} ], [ %__NEXT_{pv[1:]}__, %__LATCH__ ]")
        cond = self.i32_cmp("ult", iv, end, f"{pfx}_c")
        self.cbr(cond, body, exit_lbl)
        self.label(body)
        next_vals = body_fn(iv, tuple(p[0] for p in c_phis))
        self.emit(f"  {iv_next} = add nuw i32 {iv}, {step}")
        latch_blk = self.cur_block
        self.br(hdr)
        self.lines[phi_pos] = self.lines[phi_pos].replace("__LATCH__", latch_blk)
        for idx, (pv, _ty, _iv) in enumerate(c_phis):
            self.lines[phi_pos + 1 + idx] = (
                self.lines[phi_pos + 1 + idx]
                .replace(f"%__NEXT_{pv[1:]}__", next_vals[idx])
                .replace("__LATCH__", latch_blk)
            )
        self.label(exit_lbl)
        return tuple(p[0] for p in c_phis)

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
        ir = f"\n{g_hdr}define void @{self.kernel_name}({', '.join(params)}) local_unnamed_addr {fn_attr} {{\nentry:\n" + "\n".join(self.lines) + "\n}\n"
        return AirKernelSpec(self.kernel_name, "air_dyn", max_wg, dyn_args), ir


# ---------------------------------------------------------------------------
# 3. Orthogonal Composable Fragments: Decode, Basis, Epilogue, DIRECT_RING Publish
# ---------------------------------------------------------------------------


def _codec_arg_entries(micro: CodecMicroProgram, prefix: str = "") -> list[tuple[str, str, str]]:
    return [
        ("buf_r", _BUF_AIR_TY.get(sp.dtype, "i8"), f"{prefix}{sp.name}")
        for sp in micro.inputs
        if not sp.is_scalar
    ]


def _emit_decode_codec_block(
    em: _AirFuncEmitter,
    micro: CodecMicroProgram,
    row_base_blk64: str,
    blk_idx: str,
    *,
    arg_prefix: str = "",
    pfx: str = "dec",
    row_idx_var: str = "%n_idx",
) -> tuple[str, str]:
    """Fragment 1 (Decode): advance ``CodecMicroProgram`` input pointers and splice AIR64 SSA."""
    flat_blk = em.i64_add(row_base_blk64, em.zext32(blk_idx, f"{pfx}_bz"), f"{pfx}_fb")
    for sp in micro.inputs:
        if sp.is_scalar:
            continue
        ir_ty = _BUF_AIR_TY.get(sp.dtype, "i8")
        elem_bytes = 4 if ir_ty in ("float", "i32") else (2 if ir_ty in ("half", "bfloat", "i16") else 1)
        if sp.role == "row_scale":
            nr = em.zext32(row_idx_var, f"{pfx}_{sp.name}_nr")
            em.emit(f"  %{pfx}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{arg_prefix}{sp.name}, i64 {nr}")
        elif sp.role in ("lut", "global_scale", "diag"):
            em.emit(f"  %{pfx}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{arg_prefix}{sp.name}, i64 0")
        else:
            step_elems = max(1, sp.block_bytes // elem_bytes)
            off = em.i64_mul(flat_blk, step_elems, f"{pfx}_{sp.name}_o")
            em.emit(f"  %{pfx}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{arg_prefix}{sp.name}, i64 {off}")
    ssa_txt = emit_codec_air_ssa(micro, prefix=pfx)
    for sp in micro.inputs:
        if not sp.is_scalar:
            ssa_txt = ssa_txt.replace(f"%{sp.name},", f"%{pfx}_p_{sp.name},").replace(f"%{sp.name} ", f"%{pfx}_p_{sp.name} ")
    em.emit_block(ssa_txt)
    return f"%{pfx}_out_a", f"%{pfx}_out_b"


def _emit_basis_fragment(em: _AirFuncEmitter, v0: str, v1: str, plan: _FusedEpiloguePlan, pfx: str = "bs") -> tuple[str, str]:
    """Fragment 2/4 (Basis): in-register FWHT64 / Rademacher-Walsh transform with SKIP_FWHT elision."""
    if not plan.emit_fwht64:
        return v0, v1
    em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
    fw_ir, o0, o1 = _emit_fwht64_ssa(v0, v1, "%lane", pfx, apply_sign=True)
    em.emit_block(fw_ir)
    return o0, o1


def _emit_scalar_epilogue_fragment(em: _AirFuncEmitter, val: str, plan: _FusedEpiloguePlan, *, pfx: str = "ep") -> str:
    """Fragment 5a (Epilogue): scale, softcap, and unary activation via ``_emit_scalar_epilogue_f32``."""
    if plan.scale == 1.0 and plan.softcap == 0.0 and not plan.act:
        return val
    ep_spec = EpilogueSpec(scale=plan.scale, act=plan.act, softcap=plan.softcap)
    ir_txt, out_v = _emit_scalar_epilogue_f32(val, ep_spec, pfx=pfx)
    em.emit_block(ir_txt)
    return out_v


def _emit_direct_ring_publish_epilogue(em: _AirFuncEmitter, row_tg_var: str, plan: _FusedEpiloguePlan, *, pfx: str = "drp") -> None:
    """Fragment 5b (Publish): ONE strip-aware AIR64 /mesh0 DIRECT_RING doorbell epilogue."""
    if not plan.direct_ring_publish:
        return
    em.emit("  %tid = add i32 %lane, 0")
    em.emit_block(_emit_air_pub_epilogue_ir(row_tg_var, pfx=pfx))


def _emit_block_quant_pair(
    em: _AirFuncEmitter,
    v0: str,
    v1: str,
    qmax: float,
    scale_ptr: str,
    blk_idx64: str,
    pfx: str = "bq",
) -> tuple[str, str]:
    a0 = em.op(f"{pfx}_a0", f"call fast float @air.fast_fabs.f32(float {v0})")
    a1 = em.op(f"{pfx}_a1", f"call fast float @air.fast_fabs.f32(float {v1})")
    am = em.simd_reduce_max(em.f32_max(a0, a1, f"{pfx}_m0"), f"{pfx}_rm")
    sc = em.f32_max(em.f32_div(am, _f32_llvm_hex(qmax), f"{pfx}_sd"), _EPS_SAFE_F32, f"{pfx}_sc")
    em.emit_if(em.i32_cmp("eq", "%lane", 0, f"{pfx}_l0"), lambda: em.store_elem_f32(scale_ptr, blk_idx64, sc, TensorAtom.FP32, f"{pfx}_ss"), pfx=f"{pfx}_ws")
    inv = em.f32_div(_F32_ONE, sc, f"{pfx}_is")
    return em.f32_mul(v0, inv, f"{pfx}_q0"), em.f32_mul(v1, inv, f"{pfx}_q1")


# ---------------------------------------------------------------------------
# 4. Parametric Monoid Body 1: C0 Contraction (Dense, SG8x8, Codec, Split-K, MoE)
# ---------------------------------------------------------------------------


def _lower_c0_contraction(
    prog: TileMonoidProgram,
    kname: str,
    plan: _FusedEpiloguePlan,
    *,
    weight_micro: CodecMicroProgram | None = None,
    use_sg8x8: bool = False,
    split_stage: int = 0,
    indirect_mode: str = "",
    node: NodeArch | None = None,
) -> tuple[AirKernelSpec, str, int, int]:
    """ONE parametric C0 contraction body: ``(trans_a, trans_b, tile_m/n/k, sg8x8, codec, split, moe)``."""
    contracts, _ = _find_nodes(prog.fold)
    cn = contracts[0] if contracts else None
    B = max(1, int(prog.batch))
    M = int(cn.m) if cn is not None else int(prog.m)
    N = int(cn.n) if cn is not None else int(prog.n)
    K = int(cn.k) if cn is not None else int(prog.k)
    a_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.BF16
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else TensorAtom.BF16
    y_atom = _out_atom(prog, TensorAtom.BF16)
    meta_d = dict(prog.metadata)
    trans_a = bool(getattr(cn, "trans_a", meta_d.get("trans_a", False))) if cn is not None else bool(meta_d.get("trans_a", False))
    trans_b = bool(getattr(cn, "trans_b", meta_d.get("trans_b", True))) if cn is not None else bool(meta_d.get("trans_b", True))

    if split_stage == 2:
        # Parametric Split-K Stage 2 combine (sum partial slices + epilogue + basis + publish)
        splits = max(1, int(dict(prog.metadata).get("splits", prog.fold.domain_extent)))
        em = _AirFuncEmitter(kname)
        args: list[tuple[str, str, str]] = [("buf_r", "float", "PARTIAL"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y")]
        if plan.direct_ring_publish:
            args.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
        args.extend([("lane", "", "lane"), ("group_u3", "", "group")])
        n_blks = max(1, (N + 63) // 64)
        ret = em.extract_group_and_guard(3, (("n_blk", n_blks), ("m_idx", M), ("b_idx", B)), do_pfx="s2")
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        n0 = em.i32_add(em.i32_shl("%n_blk", 6, "nb"), "%lane2", "n0")
        n1 = em.i32_or(n0, 1, "n1")
        ok0, ok1 = em.i32_cmp("ult", n0, N, "ok0"), em.i32_cmp("ult", n1, N, "ok1")
        row_off = em.linear_offset_i64([("%b_idx", M * N), ("%m_idx", N)], "ro")

        def _acc_s(s_iv: str, c: tuple[str, ...]) -> tuple[str, str]:
            sb = em.i64_add(em.i64_mul(em.zext32(s_iv, "sz"), B * M * N, "sm"), row_off, "sb")
            v0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%PARTIAL", em.i64_offset(sb, n0, 1, "p0"), TensorAtom.FP32, "l0"), _F32_ZERO, pfx="r0")
            v1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%PARTIAL", em.i64_offset(sb, n1, 1, "p1"), TensorAtom.FP32, "l1"), _F32_ZERO, pfx="r1")
            return em.f32_add(c[0], v0, "a0"), em.f32_add(c[1], v1, "a1")

        s0, s1 = em.emit_for_loop(0, splits, 1, _acc_s, carried=(("s0", "float", _F32_ZERO), ("s1", "float", _F32_ZERO)), pfx="sp")
        s0, s1 = _emit_basis_fragment(em, _emit_scalar_epilogue_fragment(em, s0, plan, pfx="e0"), _emit_scalar_epilogue_fragment(em, s1, plan, pfx="e1"), plan, "fw")
        em.emit_if(ok0, lambda: em.store_elem_f32("%Y", em.i64_offset(row_off, n0, 1, "y0"), s0, y_atom, "st0", coherent=plan.direct_ring_publish), pfx="w0")
        em.emit_if(ok1, lambda: em.store_elem_f32("%Y", em.i64_offset(row_off, n1, 1, "y1"), s1, y_atom, "st1", coherent=plan.direct_ring_publish), pfx="w1")
        _emit_direct_ring_publish_epilogue(em, "%m_idx", plan, pfx="s2pub")
        em.br(ret)
        sp, ir = em.finish_kernel(tuple(args), ret)
        return sp, ir, 0, 0

    if use_sg8x8 and weight_micro is not None and split_stage == 0 and not indirect_mode and not trans_a and trans_b and M >= 8 and N >= 8 and (K % 64) == 0:
        # Matrix-unit SG8x8 codec-staged C0 contraction (tm x 8 x 64): low-reg-pressure decode into TG bfloat -> 8x8 MMA
        tm, tn, tk = (16 if M >= 16 else 8), 8, 64
        mt, nt = tm // 8, tn // 8
        k_blks = K // 64
        em = _AirFuncEmitter(kname)
        tg_a = em.alloc_tg("A", tm * tk, "bfloat", 16)
        tg_b = em.alloc_tg("B", tn * tk, "bfloat", 16)
        tg_c = em.alloc_tg("C", 64, "float", 16)
        args = [("buf_r", _atom_llvm_ty(a_atom)[1], "A"), *_codec_arg_entries(weight_micro, "w_"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y")]
        if plan.direct_ring_publish:
            args.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
        args.extend([("lane", "", "lane"), ("group_u3", "", "group")])
        ret = em.extract_group_and_guard(3, (("n_blk", max(1, (N + tn - 1) // tn)), ("m_blk", max(1, (M + tm - 1) // tm)), ("b_idx", B)), do_pfx="sgc")
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit("  %lane2_1 = or i32 %lane2, 1")
        m0 = em.i32_shl("%m_blk", 4 if tm == 16 else 3, "m0")
        n0 = em.i32_shl("%n_blk", 4 if tn == 16 else 3, "n0")
        a_b = em.linear_offset_i64([("%b_idx", M * K)], "ab")
        y_b = em.linear_offset_i64([("%b_idx", M * N)], "yb")
        m_exact, n_exact = (M % tm) == 0, (N % tn) == 0
        gm_v = [m0 if r == 0 else em.i32_add(m0, r, f"gm{r}") for r in range(tm)]
        gn_v = [n0 if c == 0 else em.i32_add(n0, c, f"gn{c}") for c in range(tn)]
        a_rows = [em.i64_offset(a_b, gm_v[r], K, f"ar{r}") for r in range(tm)]
        b_row_blks = [em.i64_mul(em.zext32(gn_v[c], f"nz{c}"), k_blks, f"brb{c}") for c in range(tn)]

        def _k_tile_codec(kb: str, c_acc: tuple[str, ...]) -> tuple[str, ...]:
            k0 = em.i32_add(em.i32_shl(kb, 6, "k6"), "%lane2", "k0")
            k1 = em.i32_or(k0, 1, "k1")
            for r in range(tm):
                if m_exact:
                    a0 = em.load_elem_f32("%A", em.i64_offset(a_rows[r], k0, 1, f"a0i{r}"), a_atom, f"a0_{r}")
                    a1 = em.load_elem_f32("%A", em.i64_offset(a_rows[r], k1, 1, f"a1i{r}"), a_atom, f"a1_{r}")
                else:
                    mok = em.i32_cmp("ult", gm_v[r], M, f"mok{r}")
                    a0 = em.emit_if_val(mok, lambda rr=r: em.load_elem_f32("%A", em.i64_offset(a_rows[rr], k0, 1, f"a0i{rr}"), a_atom, f"a0_{rr}"), _F32_ZERO, pfx=f"la0_{r}")
                    a1 = em.emit_if_val(mok, lambda rr=r: em.load_elem_f32("%A", em.i64_offset(a_rows[rr], k1, 1, f"a1i{rr}"), a_atom, f"a1_{rr}"), _F32_ZERO, pfx=f"la1_{r}")
                ab0 = em.op(f"ab0_{r}", f"fptrunc float {a0} to bfloat")
                ab1 = em.op(f"ab1_{r}", f"fptrunc float {a1} to bfloat")
                em.emit(f"  store bfloat {ab0}, bfloat addrspace(3)* {em.tg_gep(tg_a, tm * tk, 'bfloat', em.i64_offset(str(r * tk), '%lane2', 1, f'ta0_{r}'), f'pa0_{r}')}, align 2")
                em.emit(f"  store bfloat {ab1}, bfloat addrspace(3)* {em.tg_gep(tg_a, tm * tk, 'bfloat', em.i64_offset(str(r * tk), '%lane2_1', 1, f'ta1_{r}'), f'pa1_{r}')}, align 2")
            for c in range(tn):
                if n_exact:
                    w0, w1 = _emit_decode_codec_block(em, weight_micro, b_row_blks[c], kb, arg_prefix="w_", pfx=f"cw{c}", row_idx_var=gn_v[c])
                else:
                    gn_safe = em.i32_sel(em.i32_cmp("ult", gn_v[c], N, f"nok{c}"), gn_v[c], 0, f"ns{c}")
                    brb_safe = em.i64_mul(em.zext32(gn_safe, f"nsz{c}"), k_blks, f"brbs{c}")
                    w0, w1 = _emit_decode_codec_block(em, weight_micro, brb_safe, kb, arg_prefix="w_", pfx=f"cw{c}", row_idx_var=gn_safe)
                wb0 = em.op(f"wb0_{c}", f"fptrunc float {w0} to bfloat")
                wb1 = em.op(f"wb1_{c}", f"fptrunc float {w1} to bfloat")
                em.emit(f"  store bfloat {wb0}, bfloat addrspace(3)* {em.tg_gep(tg_b, tn * tk, 'bfloat', em.i64_offset(str(c * tk), '%lane2', 1, f'tb0_{c}'), f'pb0_{c}')}, align 2")
                em.emit(f"  store bfloat {wb1}, bfloat addrspace(3)* {em.tg_gep(tg_b, tn * tk, 'bfloat', em.i64_offset(str(c * tk), '%lane2_1', 1, f'tb1_{c}'), f'pb1_{c}')}, align 2")
            em.barrier()
            cur = list(c_acc)
            for ks in range(8):
                mas = [em.sg8x8_load_tg(tg_a, tm * tk, str(mi * 8 * tk + ks * 8), tk, transposed=False, pfx=f"ma_{mi}_{ks}") for mi in range(mt)]
                mbs = [em.sg8x8_load_tg(tg_b, tn * tk, str(ni * 8 * tk + ks * 8), tk, transposed=True, pfx=f"mb_{ni}_{ks}") for ni in range(nt)]
                for mi in range(mt):
                    for ni in range(nt):
                        idx_mn = mi * nt + ni
                        cur[idx_mn] = em.sg8x8_mma(mas[mi], mbs[ni], cur[idx_mn], f"mma_{mi}_{ni}_{ks}")
            em.barrier()
            return tuple(cur)

        accs = em.emit_for_loop(0, k_blks, 1, _k_tile_codec, carried=tuple((f"acc{i}", "<64 x float>", "zeroinitializer") for i in range(mt * nt)), pfx="kb")
        for mi in range(mt):
            for ni in range(nt):
                em.sg8x8_store_tg(accs[mi * nt + ni], em.tg_gep(tg_c, 64, "float", "0", f"tc_{mi}_{ni}"))
                em.barrier()
                for half in (0, 1):
                    lin = em.i32_add("%lane", half * 32, f"ol_{mi}_{ni}_{half}")
                    r, cc = em.i32_lshr(lin, 3, f"or_{mi}_{ni}_{half}"), em.i32_and(lin, 7, f"oc_{mi}_{ni}_{half}")
                    gm = em.i32_add(m0, em.i32_add(r, mi * 8, f"mr_{mi}_{ni}_{half}"), f"om_{mi}_{ni}_{half}") if mi else em.i32_add(m0, r, f"om_{mi}_{ni}_{half}")
                    gn = em.i32_add(n0, em.i32_add(cc, ni * 8, f"nc_{mi}_{ni}_{half}"), f"on_{mi}_{ni}_{half}") if ni else em.i32_add(n0, cc, f"on_{mi}_{ni}_{half}")
                    raw_v = em.op(f"cv_{mi}_{ni}_{half}", f"load float, float addrspace(3)* {em.tg_gep(tg_c, 64, 'float', em.zext32(lin, f'tl_{mi}_{ni}_{half}'), f'tp_{mi}_{ni}_{half}')}, align 4")
                    ev = _emit_scalar_epilogue_fragment(em, raw_v, plan, pfx=f"ep_{mi}_{ni}_{half}")
                    y_idx = em.i64_add(y_b, em.i64_add(em.i64_mul(em.zext32(gm, f"ym_{mi}_{ni}_{half}"), N, f"ymn_{mi}_{ni}_{half}"), em.zext32(gn, f"yn_{mi}_{ni}_{half}"), f"yi_{mi}_{ni}_{half}"), f"yo_{mi}_{ni}_{half}")
                    if m_exact and n_exact:
                        em.store_elem_f32("%Y", y_idx, ev, y_atom, f"sy_{mi}_{ni}_{half}", coherent=plan.direct_ring_publish)
                    else:
                        ok = em.i1_and(em.i32_cmp("ult", gm, M, f"omc_{mi}_{ni}_{half}"), em.i32_cmp("ult", gn, N, f"onc_{mi}_{ni}_{half}"), f"ook_{mi}_{ni}_{half}")
                        em.emit_if(ok, lambda yi_v=y_idx, ev_v=ev, tag=f"{mi}_{ni}_{half}": em.store_elem_f32("%Y", yi_v, ev_v, y_atom, f"sy_{tag}", coherent=plan.direct_ring_publish), pfx=f"wr_{mi}_{ni}_{half}")
                em.barrier()
        _emit_direct_ring_publish_epilogue(em, "%m_blk", plan, pfx="sgcpub")
        em.br(ret)
        sp, ir = em.finish_kernel(tuple(args), ret)
        return sp, ir, tm, tn

    if use_sg8x8 and weight_micro is None and split_stage == 0 and not indirect_mode:
        # Parametric SG8x8 matrix-unit C0 contraction body (tile_m=8, tile_n=8, tile_k=8)
        tm, tn, tk = 8, 8, 8
        em = _AirFuncEmitter(kname)
        tg_a = em.alloc_tg("A", tm * tk, "bfloat", 16)
        tg_b = em.alloc_tg("B", tk * tn, "bfloat", 16)
        tg_c = em.alloc_tg("C", tm * tn, "float", 16)
        args = [("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y")]
        if plan.direct_ring_publish:
            args.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
        args.extend([("lane", "", "lane"), ("group_u3", "", "group")])
        ret = em.extract_group_and_guard(3, (("n_blk", max(1, (N + tn - 1) // tn)), ("m_blk", max(1, (M + tm - 1) // tm)), ("b_idx", B)), do_pfx="sg")
        m0, n0 = em.i32_shl("%m_blk", 3, "m0"), em.i32_shl("%n_blk", 3, "n0")
        a_b = em.linear_offset_i64([("%b_idx", M * K)], "ab")
        b_b = em.linear_offset_i64([("%b_idx", N * K)], "bb")
        y_b = em.linear_offset_i64([("%b_idx", M * N)], "yb")
        k_steps = max(1, (K + tk - 1) // tk)

        def _k_tile(kt: str, c: tuple[str, ...]) -> tuple[str]:
            k0 = em.i32_shl(kt, 3, "k0")
            for half in (0, 1):
                lin = em.i32_add("%lane", half * 32, f"l{half}")
                r, cc = em.i32_lshr(lin, 3, f"r{half}"), em.i32_and(lin, 7, f"c{half}")
                gm, gn, gk = em.i32_add(m0, r, f"gm{half}"), em.i32_add(n0, r if trans_b else cc, f"gn{half}"), em.i32_add(k0, cc if trans_b else r, f"gk{half}")
                def _ld_a(gm_v: str = gm, cc_v: str = cc, h_v: int = half) -> str:
                    return em.load_elem_f32("%A", em.i64_add(a_b, em.i64_add(em.i64_mul(em.zext32(em.i32_add(k0, cc_v, "gkc"), "gkz"), M, "gkm"), em.zext32(gm_v, "gz"), "gai"), "ga2") if trans_a else em.i64_add(a_b, em.i64_add(em.i64_mul(em.zext32(gm_v, "gz"), K, "gkm"), em.zext32(em.i32_add(k0, cc_v, "gkc"), "gkz"), "gai"), "ga2"), a_atom, f"la{h_v}")

                def _ld_b(gn_v: str = gn, gk_v: str = gk, h_v: int = half) -> str:
                    return em.load_elem_f32("%B", em.i64_add(b_b, em.i64_add(em.i64_mul(em.zext32(gn_v, "nz"), K, "nkm"), em.zext32(gk_v, "kz"), "nbi"), "nb2") if trans_b else em.i64_add(b_b, em.i64_add(em.i64_mul(em.zext32(gk_v, "kz2"), N, "knm"), em.zext32(gn_v, "nz2"), "nbi2"), "nb3"), b_atom, f"lb{h_v}")

                av = em.emit_if_val(em.i1_and(em.i32_cmp("ult", gm, M, f"am{half}"), em.i32_cmp("ult", em.i32_add(k0, cc, f"ak{half}"), K, f"akc{half}"), f"aok{half}"), _ld_a, _F32_ZERO, pfx=f"va{half}")
                bv = em.emit_if_val(em.i1_and(em.i32_cmp("ult", gn, N, f"bn{half}"), em.i32_cmp("ult", gk, K, f"bk{half}"), f"bok{half}"), _ld_b, _F32_ZERO, pfx=f"vb{half}")
                em.emit(f"  %abf_{half}_{em._id} = fptrunc float {av} to bfloat")
                abf = f"%abf_{half}_{em._id}"
                em.emit(f"  %bbf_{half}_{em._id} = fptrunc float {bv} to bfloat")
                bbf = f"%bbf_{half}_{em._id}"
                em.emit(f"  store bfloat {abf}, bfloat addrspace(3)* {em.tg_gep(tg_a, tm * tk, 'bfloat', em.zext32(lin, f'ta{half}'), f'pa{half}')}, align 2")
                em.emit(f"  store bfloat {bbf}, bfloat addrspace(3)* {em.tg_gep(tg_b, tk * tn, 'bfloat', em.zext32(lin, f'tb{half}'), f'pb{half}')}, align 2")
            em.barrier()
            ma = em.sg8x8_load_tg(tg_a, tm * tk, "0", tk, transposed=False, pfx="ma")
            mb = em.sg8x8_load_tg(tg_b, tk * tn, "0", tk if trans_b else tn, transposed=trans_b, pfx="mb")
            return (em.sg8x8_mma(ma, mb, c[0], "mma"),)

        (acc_m,) = em.emit_for_loop(0, k_steps, 1, _k_tile, carried=(("acc", "<64 x float>", "zeroinitializer"),), pfx="kt")
        em.sg8x8_store_tg(acc_m, em.tg_gep(tg_c, tm * tn, "float", "0", "tc0"))
        em.barrier()
        for half in (0, 1):
            lin = em.i32_add("%lane", half * 32, f"ol{half}")
            r, cc = em.i32_lshr(lin, 3, f"or{half}"), em.i32_and(lin, 7, f"oc{half}")
            gm, gn = em.i32_add(m0, r, f"om{half}"), em.i32_add(n0, cc, f"on{half}")
            ok = em.i1_and(em.i32_cmp("ult", gm, M, f"omc{half}"), em.i32_cmp("ult", gn, N, f"onc{half}"), f"ook{half}")
            raw_v = em.op(f"cv{half}", f"load float, float addrspace(3)* {em.tg_gep(tg_c, tm * tn, 'float', em.zext32(lin, f'tl{half}'), f'tp{half}')}, align 4")
            ev = _emit_scalar_epilogue_fragment(em, raw_v, plan, pfx=f"ep{half}")
            y_idx = em.i64_add(y_b, em.i64_add(em.i64_mul(em.zext32(gm, f"ym{half}"), N, f"ymn{half}"), em.zext32(gn, f"yn{half}"), f"yi{half}"), f"yo{half}")
            def _wr_sg(yi_v: str = y_idx, ev_v: str = ev, h_v: int = half) -> None:
                em.store_elem_f32("%Y", yi_v, ev_v, y_atom, f"sy{h_v}", coherent=plan.direct_ring_publish)

            em.emit_if(ok, _wr_sg, pfx=f"wr{half}")
        _emit_direct_ring_publish_epilogue(em, "%m_blk", plan, pfx="sgpub")
        em.br(ret)
        sp, ir = em.finish_kernel(tuple(args), ret)
        return sp, ir, tm, tn

    # Parametric SIMT / Codec / Split-K-Stage1 / Grouped-MoE C0 Contraction
    splits = max(1, int(dict(prog.metadata).get("splits", 1))) if split_stage == 1 else 1
    k_blks = max(1, (K + 63) // 64)
    em = _AirFuncEmitter(kname)
    args = [("buf_r", _atom_llvm_ty(a_atom)[1], "A")]
    if weight_micro is not None:
        args.extend(_codec_arg_entries(weight_micro, "w_"))
    else:
        args.append(("buf_r", _atom_llvm_ty(b_atom)[1], "B"))
    if indirect_mode == "grouped_moe":
        args.append(("buf_r", "i32", "OFFSETS"))
    args.append(("buf_w", "float" if split_stage == 1 else _atom_llvm_ty(y_atom)[1], "PARTIAL" if split_stage == 1 else "Y"))
    if plan.direct_ring_publish and split_stage == 0:
        args.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
    args.extend([("lane", "", "lane"), ("group_u3", "", "group")])

    if split_stage == 0 and not indirect_mode and not trans_a and trans_b and ((2 <= M <= 8) or (weight_micro is not None and M >= 2)):
        m_tile = min(M, 8)
        m_blks = max(1, (M + m_tile - 1) // m_tile)
        m_exact = (M % m_tile) == 0
        ret = em.extract_group_and_guard(3, (("n_idx", N), ("m_blk", m_blks), ("z_idx", B)), do_pfx="c0m")
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit("  %lane2_1 = or i32 %lane2, 1")
        m_base = "0" if m_blks == 1 else em.i32_mul("%m_blk", m_tile, "mb")
        a_base = em.linear_offset_i64([("%z_idx", M * K)], "ab")
        m_rows_i32 = tuple(str(r) if m_blks == 1 else (m_base if r == 0 else em.i32_add(m_base, r, f"mr{r}")) for r in range(m_tile))
        a_rows = tuple(em.i64_offset(a_base, m_rows_i32[r], K, f"ar{r}") for r in range(m_tile))
        row_ok = tuple("true" if m_exact else em.i32_cmp("ult", m_rows_i32[r], M, f"rok{r}") for r in range(m_tile))
        b_row_blk = em.linear_offset_i64([("%n_idx", k_blks)], "brb")
        b_row = em.linear_offset_i64([("%z_idx", N * K), ("%n_idx", K)], "br")
        k_exact = (K % 64) == 0

        def _k_step_mb(kb: str, c: tuple[str, ...]) -> tuple[str, ...]:
            k0 = em.i32_add(em.i32_shl(kb, 6, "k6"), "%lane2", "k0")
            k1 = em.i32_or(k0, 1, "k1")
            if k_exact:
                w0, w1 = (_emit_decode_codec_block(em, weight_micro, b_row_blk, kb, arg_prefix="w_", pfx="cw") if weight_micro is not None else (em.load_elem_f32("%B", em.i64_offset(b_row, k0, 1, "b0i"), b_atom, "b0"), em.load_elem_f32("%B", em.i64_offset(b_row, k1, 1, "b1i"), b_atom, "b1")))
                nxt = []
                for r in range(m_tile):
                    if m_exact:
                        a0 = em.load_elem_f32("%A", em.i64_offset(a_rows[r], k0, 1, f"a0i{r}"), a_atom, f"a0_{r}")
                        a1 = em.load_elem_f32("%A", em.i64_offset(a_rows[r], k1, 1, f"a1i{r}"), a_atom, f"a1_{r}")
                    else:
                        a0 = em.emit_if_val(row_ok[r], lambda rr=r: em.load_elem_f32("%A", em.i64_offset(a_rows[rr], k0, 1, f"a0i{rr}"), a_atom, f"a0_{rr}"), _F32_ZERO, pfx=f"la0_{r}")
                        a1 = em.emit_if_val(row_ok[r], lambda rr=r: em.load_elem_f32("%A", em.i64_offset(a_rows[rr], k1, 1, f"a1i{rr}"), a_atom, f"a1_{rr}"), _F32_ZERO, pfx=f"la1_{r}")
                    nxt.append(em.f32_fma(a1, w1, em.f32_fma(a0, w0, c[r], f"f0_{r}"), f"f1_{r}"))
                return tuple(nxt)
            ok0, ok1 = em.i32_cmp("ult", k0, K, "ok0"), em.i32_cmp("ult", k1, K, "ok1")
            w0, w1 = (_emit_decode_codec_block(em, weight_micro, b_row_blk, kb, arg_prefix="w_", pfx="cw") if weight_micro is not None else (em.emit_if_val(ok0, lambda: em.load_elem_f32("%B", em.i64_offset(b_row, k0, 1, "b0i"), b_atom, "b0"), _F32_ZERO, pfx="lb0"), em.emit_if_val(ok1, lambda: em.load_elem_f32("%B", em.i64_offset(b_row, k1, 1, "b1i"), b_atom, "b1"), _F32_ZERO, pfx="lb1")))
            nxt = []
            for r in range(m_tile):
                def _la0(ar_r: str = a_rows[r], rr: int = r) -> str:
                    return em.load_elem_f32("%A", em.i64_offset(ar_r, k0, 1, f"a0i{rr}"), a_atom, f"a0_{rr}")

                def _la1(ar_r: str = a_rows[r], rr: int = r) -> str:
                    return em.load_elem_f32("%A", em.i64_offset(ar_r, k1, 1, f"a1i{rr}"), a_atom, f"a1_{rr}")

                a0 = em.emit_if_val(em.i1_and(row_ok[r], ok0, f"rk0_{r}"), _la0, _F32_ZERO, pfx=f"la0_{r}")
                a1 = em.emit_if_val(em.i1_and(row_ok[r], ok1, f"rk1_{r}"), _la1, _F32_ZERO, pfx=f"la1_{r}")
                nxt.append(em.f32_fma(a1, w1, em.f32_fma(a0, w0, c[r], f"f0_{r}"), f"f1_{r}"))
            return tuple(nxt)

        accs = em.emit_for_loop(0, k_blks, 1, _k_step_mb, carried=tuple((f"acc{r}", "float", _F32_ZERO) for r in range(m_tile)), pfx="kb")
        evs = tuple(_emit_scalar_epilogue_fragment(em, em.simd_reduce_sum(accs[r], f"rs{r}"), plan, pfx=f"ep{r}") for r in range(m_tile))
        y_base = em.linear_offset_i64([("%z_idx", M * N), ("%n_idx", 1)], "yb")

        def _store_mb() -> None:
            for r in range(m_tile):
                yi = em.i64_offset(y_base, m_rows_i32[r], N, f"yi{r}")
                if m_exact:
                    em.store_elem_f32("%Y", yi, evs[r], y_atom, f"sy{r}", coherent=plan.direct_ring_publish)
                else:
                    em.emit_if(row_ok[r], lambda yi_v=yi, ev_v=evs[r], rr=r: em.store_elem_f32("%Y", yi_v, ev_v, y_atom, f"sy{rr}", coherent=plan.direct_ring_publish), pfx=f"wr{r}")

        em.emit_if(em.i32_cmp("eq", "%lane", 0, "l0"), _store_mb, pfx="wy")
        _emit_direct_ring_publish_epilogue(em, "%m_blk", plan, pfx="c0pub")
        em.br(ret)
        sp, ir = em.finish_kernel(tuple(args), ret)
        return sp, ir, m_tile, 1

    ret = em.extract_group_and_guard(3, (("n_idx", N), ("m_idx", M), ("z_idx", splits if split_stage == 1 else B)), do_pfx="c0")
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    em.emit("  %lane2_1 = or i32 %lane2, 1")
    b_idx = "0" if split_stage == 1 else "%z_idx"
    a_row = em.linear_offset_i64([(b_idx, M * K) if b_idx != "0" else ("%m_idx", 0), ("%m_idx", K)], "ar")
    b_row_blk = em.linear_offset_i64([("%n_idx", k_blks)], "brb")
    b_row = em.linear_offset_i64([(b_idx, N * K) if b_idx != "0" else ("%n_idx", 0), ("%n_idx", K)], "br")
    chunk_blks = max(1, (k_blks + splits - 1) // splits)
    k_start = em.i32_mul("%z_idx", chunk_blks, "ks") if split_stage == 1 else "0"
    k_end = em.i32_sel(em.i32_cmp("ult", em.i32_add(k_start, chunk_blks, "ke0"), k_blks, "kec"), em.i32_add(k_start, chunk_blks, "ke1"), k_blks, "ke") if split_stage == 1 else k_blks

    k_exact = (K % 64) == 0

    def _k_step(kb: str, c: tuple[str, ...]) -> tuple[str]:
        k0 = em.i32_add(em.i32_shl(kb, 6, "k6"), "%lane2", "k0")
        k1 = em.i32_or(k0, 1, "k1")
        if k_exact:
            a0 = em.load_elem_f32("%A", em.i64_add(em.i64_mul(em.zext32(k0, "ak0z"), M, "ak0m"), em.zext32("%m_idx", "am0z"), "at0") if trans_a else em.i64_offset(a_row, k0, 1, "a0i"), a_atom, "a0")
            a1 = em.load_elem_f32("%A", em.i64_add(em.i64_mul(em.zext32(k1, "ak1z"), M, "ak1m"), em.zext32("%m_idx", "am1z"), "at1") if trans_a else em.i64_offset(a_row, k1, 1, "a1i"), a_atom, "a1")
            if weight_micro is not None:
                w0, w1 = _emit_decode_codec_block(em, weight_micro, b_row_blk, kb, arg_prefix="w_", pfx="cw")
            else:
                w0 = em.load_elem_f32("%B", em.i64_offset(b_row, k0, 1, "b0i") if trans_b else em.i64_add(em.i64_mul(em.zext32(k0, "k0z"), N, "k0n"), em.zext32("%n_idx", "nz0"), "bt0"), b_atom, "b0")
                w1 = em.load_elem_f32("%B", em.i64_offset(b_row, k1, 1, "b1i") if trans_b else em.i64_add(em.i64_mul(em.zext32(k1, "k1z"), N, "k1n"), em.zext32("%n_idx", "nz1"), "bt1"), b_atom, "b1")
        else:
            ok0, ok1 = em.i32_cmp("ult", k0, K, "ok0"), em.i32_cmp("ult", k1, K, "ok1")
            a0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%A", em.i64_add(em.i64_mul(em.zext32(k0, "ak0z"), M, "ak0m"), em.zext32("%m_idx", "am0z"), "at0") if trans_a else em.i64_offset(a_row, k0, 1, "a0i"), a_atom, "a0"), _F32_ZERO, pfx="la0")
            a1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%A", em.i64_add(em.i64_mul(em.zext32(k1, "ak1z"), M, "ak1m"), em.zext32("%m_idx", "am1z"), "at1") if trans_a else em.i64_offset(a_row, k1, 1, "a1i"), a_atom, "a1"), _F32_ZERO, pfx="la1")
            if weight_micro is not None:
                w0, w1 = _emit_decode_codec_block(em, weight_micro, b_row_blk, kb, arg_prefix="w_", pfx="cw")
            else:
                w0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%B", em.i64_offset(b_row, k0, 1, "b0i") if trans_b else em.i64_add(em.i64_mul(em.zext32(k0, "k0z"), N, "k0n"), em.zext32("%n_idx", "nz0"), "bt0"), b_atom, "b0"), _F32_ZERO, pfx="lb0")
                w1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%B", em.i64_offset(b_row, k1, 1, "b1i") if trans_b else em.i64_add(em.i64_mul(em.zext32(k1, "k1z"), N, "k1n"), em.zext32("%n_idx", "nz1"), "bt1"), b_atom, "b1"), _F32_ZERO, pfx="lb1")
        return (em.f32_fma(a1, w1, em.f32_fma(a0, w0, c[0], "f0"), "f1"),)

    (dot_lane,) = em.emit_for_loop(k_start, k_end, 1, _k_step, carried=(("acc", "float", _F32_ZERO),), pfx="kb")
    total = em.simd_reduce_sum(dot_lane, "rs")
    if split_stage == 1:
        p_idx = em.linear_offset_i64([("%z_idx", M * N), ("%m_idx", N), ("%n_idx", 1)], "pi")
        em.emit_if(em.i32_cmp("eq", "%lane", 0, "l0"), lambda: em.store_elem_f32("%PARTIAL", p_idx, total, TensorAtom.FP32, "sp"), pfx="ws", done_lbl=ret)
    else:
        ev = _emit_scalar_epilogue_fragment(em, total, plan, pfx="ep")
        y_idx = em.linear_offset_i64([("%z_idx", M * N), ("%m_idx", N), ("%n_idx", 1)], "yi")
        em.emit_if(em.i32_cmp("eq", "%lane", 0, "l0"), lambda: em.store_elem_f32("%Y", y_idx, ev, y_atom, "sy", coherent=plan.direct_ring_publish), pfx="wy")
        _emit_direct_ring_publish_epilogue(em, "%m_idx", plan, pfx="c0pub")
        em.br(ret)
    sp, ir = em.finish_kernel(tuple(args), ret)
    return sp, ir, 0, 0


# ---------------------------------------------------------------------------
# 5. Parametric Monoid Body 2: C1 Lifted Monoids (Online Softmax, LSE, Welford)
# ---------------------------------------------------------------------------


def _lower_c1_monoid(
    prog: TileMonoidProgram,
    kname: str,
    plan: _FusedEpiloguePlan,
    *,
    kv_micro: CodecMicroProgram | None = None,
    split_stage: int = 0,
    paged_kv: bool = False,
) -> tuple[AirKernelSpec, str]:
    """ONE parametric C1 body covering online_softmax (dense/codec/paged/split-KV), online_lse, and welford."""
    mk = prog.monoid.combine_kind
    meta = dict(prog.metadata)
    contracts, maps = _find_nodes(prog.fold)
    B, Q, KV = max(1, int(prog.batch)), int(prog.m), max(1, int(prog.k or prog.fold.domain_extent))
    D_k = int(meta.get("D_k", contracts[0].k if contracts else 64))
    D_v = int(meta.get("D_v", int(prog.n) or D_k))
    causal = bool(meta.get("causal", False))
    scale = float(meta.get("scale", 1.0 / math.sqrt(max(1, D_k))))
    for mp in maps:
        if mp.expr_kind == "score_mod":
            scale = float(dict(mp.params).get("scale", scale))

    q_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    k_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else q_atom
    v_atom = prog.inputs[2].primary_atom if len(prog.inputs) > 2 else k_atom
    o_atom = _out_atom(prog, q_atom)

    # Row-wise online_lse / welford (single pass or split stages)
    if mk in ("online_lse", "welford"):
        em = _AirFuncEmitter(kname)
        R, C = max(1, B * Q), max(1, KV)
        in_buf = "PARTIAL" if split_stage == 2 else "X"
        out_buf = "PARTIAL" if split_stage == 1 else "Y"
        in_a = TensorAtom.FP32 if split_stage == 2 else q_atom
        out_a = TensorAtom.FP32 if split_stage == 1 else o_atom
        args: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(in_a)[1], in_buf), ("buf_w", _atom_llvm_ty(out_a)[1], out_buf), ("lane", "", "lane"), ("group_u2", "", "group")]
        ret = em.extract_group_and_guard(2, (("row_idx", R), ("sp_idx", 1)), do_pfx="c1r")
        rb = em.linear_offset_i64([("%row_idx", C)], "rb")
        n_iters = max(1, (C + 31) // 32)

        def _row_step(it: str, c: tuple[str, ...]) -> tuple[str, str]:
            col = em.i32_add(em.i32_shl(it, 5, "s5"), "%lane", "col")
            ok = em.i32_cmp("ult", col, C, "ok")
            xv = em.emit_if_val(ok, lambda: em.load_elem_f32(f"%{in_buf}", em.i64_offset(rb, col, 1, "xi"), in_a, "xl"), _NEG_SENTINEL_F32 if mk == "online_lse" else _F32_ZERO, pfx="xv")
            if mk == "online_lse":
                nm = em.f32_max(c[0], xv, "nm")
                nl = em.f32_add(em.f32_mul(c[1], em.f32_exp2(em.f32_mul(em.f32_sub(c[0], nm, "dm"), _f32_llvm_hex(1.44269504), "dml"), "e0"), "ls"), em.f32_sel(ok, em.f32_exp2(em.f32_mul(em.f32_sub(xv, nm, "dx"), _f32_llvm_hex(1.44269504), "dxl"), "e1"), _F32_ZERO, "ev"), "nl")
                return nm, nl
            cnt = em.f32_add(c[0], em.f32_sel(ok, _F32_ONE, _F32_ZERO, "c1"), "cn")
            return cnt, em.f32_add(c[1], xv, "sn")

        r0, r1 = em.emit_for_loop(0, n_iters, 1, _row_step, carried=(("m", "float", _NEG_SENTINEL_F32 if mk == "online_lse" else _F32_ZERO), ("l", "float", _F32_ZERO)), pfx="rl")
        if mk == "online_lse":
            gm = em.simd_reduce_max(r0, "gm")
            gl = em.simd_reduce_sum(em.f32_mul(r1, em.f32_exp2(em.f32_mul(em.f32_sub(r0, gm, "gd"), _f32_llvm_hex(1.44269504), "gdl"), "ge"), "gsc"), "gl")
            res = em.f32_add(gm, em.f32_log(em.f32_max(gl, _EPS_SAFE_F32, "glc"), "lg"), "lse")
        else:
            res = em.f32_div(em.simd_reduce_sum(r1, "gs"), em.f32_max(em.simd_reduce_sum(r0, "gc"), _F32_ONE, "gcc"), "mean")
        ev = _emit_scalar_epilogue_fragment(em, res, plan, pfx="ep")
        em.emit_if(em.i32_cmp("eq", "%lane", 0, "l0"), lambda: em.store_elem_f32(f"%{out_buf}", em.zext32("%row_idx", "rz"), ev, out_a, "st"), pfx="wo", done_lbl=ret)
        return em.finish_kernel(tuple(args), ret)

    # Online Softmax Attention (dense / codec KV / paged KV / split-KV Stage 1 & 2)
    em = _AirFuncEmitter(kname)
    if split_stage == 2:
        splits = max(1, int(meta.get("splits", prog.fold.domain_extent)))
        args = [("buf_r", "float", "PARTIAL"), ("buf_w", _atom_llvm_ty(o_atom)[1], "O"), ("lane", "", "lane"), ("group_u3", "", "group")]
        ret = em.extract_group_and_guard(3, (("d_blk", max(1, (D_v + 31) // 32)), ("q_idx", Q), ("b_idx", B)), do_pfx="as2")
        d_idx = em.i32_add(em.i32_shl("%d_blk", 5, "d5"), "%lane", "di")
        ok = em.i32_cmp("ult", d_idx, D_v, "dok")
        row_s = D_v + 2
        qb = em.linear_offset_i64([("%b_idx", Q * splits * row_s), ("%q_idx", splits * row_s)], "qb")

        def _comb_s(sp_i: str, c: tuple[str, ...]) -> tuple[str, str, str]:
            sb = em.i64_offset(qb, sp_i, row_s, "sb")
            ms = em.load_elem_f32("%PARTIAL", em.i64_add(sb, D_v, "pm"), TensorAtom.FP32, "lm")
            ls = em.load_elem_f32("%PARTIAL", em.i64_add(sb, D_v + 1, "pl"), TensorAtom.FP32, "ll")
            os_v = em.emit_if_val(ok, lambda: em.load_elem_f32("%PARTIAL", em.i64_offset(sb, d_idx, 1, "po"), TensorAtom.FP32, "lo"), _F32_ZERO, pfx="ov")
            nm = em.f32_max(c[0], ms, "nm")
            a0 = em.f32_exp2(em.f32_mul(em.f32_sub(c[0], nm, "d0"), _f32_llvm_hex(1.44269504), "l0"), "e0")
            a1 = em.f32_exp2(em.f32_mul(em.f32_sub(ms, nm, "d1"), _f32_llvm_hex(1.44269504), "l1"), "e1")
            return nm, em.f32_add(em.f32_mul(c[1], a0, "la"), em.f32_mul(ls, a1, "lb"), "nl"), em.f32_add(em.f32_mul(c[2], a0, "oa"), em.f32_mul(os_v, a1, "ob"), "no")

        _, gl, go = em.emit_for_loop(0, splits, 1, _comb_s, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO), ("o", "float", _F32_ZERO)), pfx="sc")
        fin = _emit_scalar_epilogue_fragment(em, em.f32_div(go, em.f32_max(gl, _EPS_SAFE_F32, "glc"), "fn"), plan, pfx="ep")
        o_idx = em.i64_offset(em.linear_offset_i64([("%b_idx", Q * D_v), ("%q_idx", D_v)], "ob"), d_idx, 1, "oi")
        em.emit_if(ok, lambda: em.store_elem_f32("%O", o_idx, fin, o_atom, "st"), pfx="wo", done_lbl=ret)
        return em.finish_kernel(tuple(args), ret)

    splits = max(1, int(meta.get("splits", 1))) if split_stage == 1 else 1
    dk_blks, dv_blks = max(1, (D_k + 63) // 64), max(1, (D_v + 63) // 64)
    args = [("buf_r", _atom_llvm_ty(q_atom)[1], "Q")]
    if kv_micro is not None:
        args.extend(_codec_arg_entries(kv_micro, "k_"))
        args.extend(_codec_arg_entries(kv_micro, "v_"))
    else:
        args.extend([("buf_r", _atom_llvm_ty(k_atom)[1], "K"), ("buf_r", _atom_llvm_ty(v_atom)[1], "V")])
    if paged_kv:
        args.append(("buf_r", "i32", "PAGE_TABLE"))
    args.append(("buf_w", "float" if split_stage == 1 else _atom_llvm_ty(o_atom)[1], "PARTIAL" if split_stage == 1 else "O"))
    args.extend([("lane", "", "lane"), ("group_u3", "", "group")])

    ret = em.extract_group_and_guard(3, (("q_idx", Q), ("sp_idx", splits), ("b_idx", B)), do_pfx="attn")
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    em.emit("  %lane2_1 = or i32 %lane2, 1")
    q_row = em.linear_offset_i64([("%b_idx", Q * D_k), ("%q_idx", D_k)], "qr")
    k_b = em.linear_offset_i64([("%b_idx", KV * (dk_blks if kv_micro else D_k))], "kb")
    v_b = em.linear_offset_i64([("%b_idx", KV * (dv_blks if kv_micro else D_v))], "vb")
    chunk_kv = max(1, (KV + splits - 1) // splits)
    kv_s = em.i32_mul("%sp_idx", chunk_kv, "kvs") if split_stage == 1 else "0"
    kv_lim = em.i32_add("%q_idx", 1, "qlim") if causal else KV
    kv_e = em.i32_sel(em.i32_cmp("ult", em.i32_add(kv_s, chunk_kv, "kve0"), kv_lim, "kvec"), em.i32_add(kv_s, chunk_kv, "kve1"), kv_lim, "kve") if split_stage == 1 else kv_lim

    # Stream KV positions updating online (m, l, o0, o1) for the first 64-elem V tile (lane-pair)
    def _kv_step(kv_i: str, c: tuple[str, ...]) -> tuple[str, str, str, str]:
        def _qk_blk(db: str, qc: tuple[str, ...]) -> tuple[str]:
            d0 = em.i32_add(em.i32_shl(db, 6, "d6"), "%lane2", "d0")
            d1 = em.i32_or(d0, 1, "d1")
            ok0, ok1 = em.i32_cmp("ult", d0, D_k, "ok0"), em.i32_cmp("ult", d1, D_k, "ok1")
            q0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%Q", em.i64_offset(q_row, d0, 1, "q0i"), q_atom, "q0"), _F32_ZERO, pfx="lq0")
            q1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%Q", em.i64_offset(q_row, d1, 1, "q1i"), q_atom, "q1"), _F32_ZERO, pfx="lq1")
            if kv_micro is not None:
                k0, k1 = _emit_decode_codec_block(em, kv_micro, em.i64_offset(k_b, kv_i, dk_blks, "kbr"), db, arg_prefix="k_", pfx="ck")
            else:
                kr = em.i64_offset(k_b, kv_i, D_k, "kr")
                k0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%K", em.i64_offset(kr, d0, 1, "k0i"), k_atom, "k0"), _F32_ZERO, pfx="lk0")
                k1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%K", em.i64_offset(kr, d1, 1, "k1i"), k_atom, "k1"), _F32_ZERO, pfx="lk1")
            return (em.f32_fma(q1, k1, em.f32_fma(q0, k0, qc[0], "f0"), "f1"),)

        (dot_l,) = em.emit_for_loop(0, dk_blks, 1, _qk_blk, carried=(("qk", "float", _F32_ZERO),), pfx="qk")
        sc = em.f32_mul(em.simd_reduce_sum(dot_l, "qks"), _f32_llvm_hex(scale), "sc")
        nm = em.f32_max(c[0], sc, "nm")
        al = em.f32_exp2(em.f32_mul(em.f32_sub(c[0], nm, "dm"), _f32_llvm_hex(1.44269504), "dml"), "al")
        pv = em.f32_exp2(em.f32_mul(em.f32_sub(sc, nm, "ds"), _f32_llvm_hex(1.44269504), "dsl"), "pv")
        nl = em.f32_add(em.f32_mul(c[1], al, "la"), pv, "nl")
        if kv_micro is not None:
            v0, v1 = _emit_decode_codec_block(em, kv_micro, em.i64_offset(v_b, kv_i, dv_blks, "vbr"), "0", arg_prefix="v_", pfx="cv")
        else:
            vr = em.i64_offset(v_b, kv_i, D_v, "vr")
            v0 = em.emit_if_val(em.i32_cmp("ult", "%lane2", D_v, "v0k"), lambda: em.load_elem_f32("%V", em.i64_offset(vr, "%lane2", 1, "v0i"), v_atom, "v0"), _F32_ZERO, pfx="lv0")
            v1 = em.emit_if_val(em.i32_cmp("ult", "%lane2_1", D_v, "v1k"), lambda: em.load_elem_f32("%V", em.i64_offset(vr, "%lane2_1", 1, "v1i"), v_atom, "v1"), _F32_ZERO, pfx="lv1")
        return nm, nl, em.f32_fma(pv, v0, em.f32_mul(c[2], al, "o0s"), "no0"), em.f32_fma(pv, v1, em.f32_mul(c[3], al, "o1s"), "no1")

    mf, lf, o0, o1 = em.emit_for_loop(kv_s, kv_e, 1, _kv_step, carried=(("m", "float", _NEG_SENTINEL_F32), ("l", "float", _F32_ZERO), ("o0", "float", _F32_ZERO), ("o1", "float", _F32_ZERO)), pfx="kv")
    if split_stage == 1:
        row_s = D_v + 2
        pb = em.linear_offset_i64([("%b_idx", Q * splits * row_s), ("%q_idx", splits * row_s), ("%sp_idx", row_s)], "pb")
        em.emit_if(em.i32_cmp("ult", "%lane2", D_v, "p0k"), lambda: em.store_elem_f32("%PARTIAL", em.i64_offset(pb, "%lane2", 1, "p0"), o0, TensorAtom.FP32, "s0"), pfx="wp0")
        em.emit_if(em.i32_cmp("ult", "%lane2_1", D_v, "p1k"), lambda: em.store_elem_f32("%PARTIAL", em.i64_offset(pb, "%lane2_1", 1, "p1"), o1, TensorAtom.FP32, "s1"), pfx="wp1")
        def _st_ml() -> None:
            em.store_elem_f32("%PARTIAL", em.i64_add(pb, D_v, "pm"), mf, TensorAtom.FP32, "sm")
            em.store_elem_f32("%PARTIAL", em.i64_add(pb, D_v + 1, "pl"), lf, TensorAtom.FP32, "sl")

        em.emit_if(em.i32_cmp("eq", "%lane", 0, "l0"), _st_ml, pfx="wml", done_lbl=ret)
    else:
        inv_l = em.f32_div(_F32_ONE, em.f32_max(lf, _EPS_SAFE_F32, "lfc"), "il")
        r0, r1 = _emit_basis_fragment(em, _emit_scalar_epilogue_fragment(em, em.f32_mul(o0, inv_l, "n0"), plan, pfx="e0"), _emit_scalar_epilogue_fragment(em, em.f32_mul(o1, inv_l, "n1"), plan, pfx="e1"), plan, "fw")
        ob = em.linear_offset_i64([("%b_idx", Q * D_v), ("%q_idx", D_v)], "ob")
        em.emit_if(em.i32_cmp("ult", "%lane2", D_v, "o0k"), lambda: em.store_elem_f32("%O", em.i64_offset(ob, "%lane2", 1, "o0i"), r0, o_atom, "s0"), pfx="wo0")
        em.emit_if(em.i32_cmp("ult", "%lane2_1", D_v, "o1k"), lambda: em.store_elem_f32("%O", em.i64_offset(ob, "%lane2_1", 1, "o1i"), r1, o_atom, "s1"), pfx="wo1", done_lbl=ret)
    return em.finish_kernel(tuple(args), ret)


# ---------------------------------------------------------------------------
# 6. Parametric Monoid Body 3: C2 Scans & SIMT Pointwise/RMSNorm/RoPE/ReprConvert
# ---------------------------------------------------------------------------


def _lower_c2_scan(prog: TileMonoidProgram, kname: str, plan: _FusedEpiloguePlan) -> tuple[AirKernelSpec, str]:
    """ONE parametric C2 interval scan body covering forward/reverse scalar/diagonal affine_scan & matrix_scan."""
    meta, ep_p = dict(prog.metadata), dict(prog.epilogue.params)
    B, L, D = max(1, int(prog.batch)), max(1, int(prog.fold.domain_extent)), max(1, int(prog.n))
    is_scalar = bool(prog.monoid.is_block_scalar_gain)
    is_rev = str(meta.get("scan_direction", ep_p.get("direction", "forward"))) != "forward"
    a_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.BF16
    y_atom = _out_atom(prog, b_atom)

    em = _AirFuncEmitter(kname)
    args = [("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"), ("lane", "", "lane"), ("group_u2", "", "group")]
    ret = em.extract_group_and_guard(2, (("d_blk", max(1, (D + 31) // 32)), ("b_idx", B)), do_pfx="c2")
    d_idx = em.i32_add(em.i32_shl("%d_blk", 5, "d5"), "%lane", "di")
    ok = em.i32_cmp("ult", d_idx, D, "dok")

    def _body() -> None:
        d64 = em.zext32(d_idx, "d64")
        ab = em.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], "ab")
        bb = em.linear_offset_i64([("%b_idx", L * D)], "bb")

        def _step(st: str, c: tuple[str, ...]) -> tuple[str]:
            t = em.i32_sub(L - 1, st, "tr") if is_rev else st
            t64 = em.zext32(t, "t64")
            a_idx = em.i64_add(ab, t64, "ai") if is_scalar else em.i64_add(em.i64_add(ab, em.i64_mul(t64, D, "ao"), "ar"), d64, "ai")
            av = em.load_elem_f32("%A", a_idx, a_atom, "av")
            bd_idx = em.i64_add(em.i64_add(bb, em.i64_mul(t64, D, "bo"), "br"), d64, "bi")
            bv = em.load_elem_f32("%B", bd_idx, b_atom, "bv")
            nxt = em.f32_fma(av, c[0], bv, "hn")
            em.store_elem_f32("%Y", bd_idx, _emit_scalar_epilogue_fragment(em, nxt, plan, pfx="ep"), y_atom, "sy")
            return (nxt,)

        em.emit_for_loop(0, L, 1, _step, carried=(("h", "float", _F32_ZERO),), pfx="t")

    em.emit_if(ok, _body, pfx="dg", done_lbl=ret)
    return em.finish_kernel(tuple(args), ret)


def _lower_simt_body(prog: TileMonoidProgram, kname: str, simt_kind: str, plan: _FusedEpiloguePlan) -> tuple[AirKernelSpec, str]:
    """ONE parametric SIMT body covering ``rms_norm``, ``pointwise``, ``rope``, and ``repr_convert``."""
    meta = dict(prog.metadata)
    R, C = max(1, int(prog.batch) * max(1, int(prog.m))), max(1, int(prog.n))
    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    y_atom = _out_atom(prog, x_atom)
    em = _AirFuncEmitter(kname)

    if simt_kind == "rms_norm":
        eps = float(meta.get("eps", 1e-6))
        has_w = len(prog.inputs) >= 2
        args: list[tuple[str, str, str]] = [("buf_r", _atom_llvm_ty(x_atom)[1], "X")]
        if has_w:
            args.append(("buf_r", _atom_llvm_ty(prog.inputs[1].primary_atom)[1], "W"))
        args.extend([("buf_w", _atom_llvm_ty(y_atom)[1], "Y"), ("lane", "", "lane"), ("group_u1", "", "group")])
        ret = em.extract_group_and_guard(1, (("row_idx", R),), do_pfx="rn")
        rb = em.linear_offset_i64([("%row_idx", C)], "rb")
        iters = max(1, (C + 31) // 32)

        def _sq(it: str, c: tuple[str, ...]) -> tuple[str]:
            col = em.i32_add(em.i32_shl(it, 5, "s"), "%lane", "col")
            v = em.emit_if_val(em.i32_cmp("ult", col, C, "ok"), lambda: em.load_elem_f32("%X", em.i64_offset(rb, col, 1, "xi"), x_atom, "x"), _F32_ZERO, pfx="xv")
            return (em.f32_fma(v, v, c[0], "sq"),)

        (ss,) = em.emit_for_loop(0, iters, 1, _sq, carried=(("ss", "float", _F32_ZERO),), pfx="sq")
        inv = em.f32_rsqrt(em.f32_add(em.f32_div(em.simd_reduce_sum(ss, "rs"), _f32_llvm_hex(float(C)), "mn"), _f32_llvm_hex(eps), "ep"), "inv")

        def _wr(it: str, c: tuple[str, ...]) -> tuple[str, ...]:
            col = em.i32_add(em.i32_shl(it, 5, "s"), "%lane", "col")

            def _do() -> None:
                v = em.f32_mul(em.load_elem_f32("%X", em.i64_offset(rb, col, 1, "xi"), x_atom, "x"), inv, "nv")
                if has_w:
                    v = em.f32_mul(v, em.load_elem_f32("%W", em.zext32(col, "wz"), prog.inputs[1].primary_atom, "w"), "wv")
                em.store_elem_f32("%Y", em.i64_offset(rb, col, 1, "yi"), _emit_scalar_epilogue_fragment(em, v, plan, pfx="ep"), y_atom, "st")

            em.emit_if(em.i32_cmp("ult", col, C, "ok"), _do, pfx="w")
            return ()

        em.emit_for_loop(0, iters, 1, _wr, pfx="wr")
        return em.finish_kernel(tuple(args), ret)

    # Pointwise, RoPE, and ReprConvert share block-64 lane-pair load -> transform -> Basis(FWHT64) -> quant -> store
    n_blks = max(1, (C + 63) // 64)
    src_q = x_atom in (TensorAtom.INT8_SYM, TensorAtom.FP8_E4M3)
    dst_q = y_atom in (TensorAtom.INT8_SYM, TensorAtom.FP8_E4M3)
    args = [("buf_r", _atom_llvm_ty(x_atom)[1], "X")]
    if simt_kind == "pointwise" and len(prog.inputs) >= 2:
        args.append(("buf_r", _atom_llvm_ty(prog.inputs[1].primary_atom)[1], "B"))
    if simt_kind == "rope":
        args.extend([("buf_r", "float", "COS"), ("buf_r", "float", "SIN")])
    if simt_kind == "repr_convert" and src_q:
        args.append(("buf_r", "float", "SX_IN"))
    args.append(("buf_w", _atom_llvm_ty(y_atom)[1], "Y"))
    if simt_kind == "repr_convert" and dst_q:
        args.append(("buf_w", "float", "SY_OUT"))
    if plan.direct_ring_publish:
        args.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
    args.extend([("lane", "", "lane"), ("group_u2", "", "group")])

    ret = em.extract_group_and_guard(2, (("n_blk", n_blks), ("row_idx", R)), do_pfx="sm")
    rb = em.linear_offset_i64([("%row_idx", C)], "rb")
    bf = em.linear_offset_i64([("%row_idx", n_blks), ("%n_blk", 1)], "bf")
    em.emit("  %lane2 = shl nuw i32 %lane, 1")
    c0 = em.i32_add(em.i32_shl("%n_blk", 6, "nb"), "%lane2", "c0")
    c1 = em.i32_or(c0, 1, "c1")
    ok0, ok1 = em.i32_cmp("ult", c0, C, "ok0"), em.i32_cmp("ult", c1, C, "ok1")
    v0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%X", em.i64_offset(rb, c0, 1, "x0i"), x_atom, "x0"), _F32_ZERO, pfx="v0")
    v1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%X", em.i64_offset(rb, c1, 1, "x1i"), x_atom, "x1"), _F32_ZERO, pfx="v1")

    if simt_kind == "pointwise" and len(prog.inputs) >= 2:
        b_a = prog.inputs[1].primary_atom
        b0 = em.emit_if_val(ok0, lambda: em.load_elem_f32("%B", em.i64_offset(rb, c0, 1, "b0i"), b_a, "b0"), _F32_ZERO, pfx="vb0")
        b1 = em.emit_if_val(ok1, lambda: em.load_elem_f32("%B", em.i64_offset(rb, c1, 1, "b1i"), b_a, "b1"), _F32_ZERO, pfx="vb1")
        op_k = str(meta.get("pointwise_op", meta.get("op_kind", "add"))).lower()
        if op_k in ("silu_mul", "swiglu"):
            s0 = _emit_scalar_epilogue_fragment(em, v0, _FusedEpiloguePlan(act="silu"), pfx="sm0")
            s1 = _emit_scalar_epilogue_fragment(em, v1, _FusedEpiloguePlan(act="silu"), pfx="sm1")
            v0, v1 = em.f32_mul(s0, b0, "p0"), em.f32_mul(s1, b1, "p1")
        else:
            fn = em.f32_mul if op_k == "mul" else (em.f32_sub if op_k == "sub" else em.f32_add)
            v0, v1 = fn(v0, b0, "p0"), fn(v1, b1, "p1")
    elif simt_kind == "rope":
        cs = em.emit_if_val(ok0, lambda: em.load_elem_f32("%COS", em.zext32(em.i32_lshr(c0, 1, "h0"), "hz"), TensorAtom.FP32, "cs"), _F32_ONE, pfx="cs")
        sn = em.emit_if_val(ok0, lambda: em.load_elem_f32("%SIN", em.zext32(em.i32_lshr(c0, 1, "h1"), "hz2"), TensorAtom.FP32, "sn"), _F32_ZERO, pfx="sn")
        v0, v1 = em.f32_sub(em.f32_mul(v0, cs, "m0"), em.f32_mul(v1, sn, "m1"), "r0"), em.f32_add(em.f32_mul(v0, sn, "m2"), em.f32_mul(v1, cs, "m3"), "r1")
    elif simt_kind == "repr_convert" and src_q:
        sxi = em.load_elem_f32("%SX_IN", bf, TensorAtom.FP32, "sxi")
        v0, v1 = em.f32_mul(v0, sxi, "d0"), em.f32_mul(v1, sxi, "d1")

    v0, v1 = _emit_basis_fragment(em, _emit_scalar_epilogue_fragment(em, v0, plan, pfx="e0"), _emit_scalar_epilogue_fragment(em, v1, plan, pfx="e1"), plan, "fw")
    if simt_kind == "repr_convert" and dst_q:
        v0, v1 = _emit_block_quant_pair(em, v0, v1, 448.0 if y_atom == TensorAtom.FP8_E4M3 else 127.0, "%SY_OUT", bf, "rcq")
    em.emit_if(ok0, lambda: em.store_elem_f32("%Y", em.i64_offset(rb, c0, 1, "y0"), v0, y_atom, "s0", coherent=plan.direct_ring_publish), pfx="w0")
    em.emit_if(ok1, lambda: em.store_elem_f32("%Y", em.i64_offset(rb, c1, 1, "y1"), v1, y_atom, "s1", coherent=plan.direct_ring_publish), pfx="w1")
    _emit_direct_ring_publish_epilogue(em, "%row_idx", plan, pfx="smpub")
    em.br(ret)
    return em.finish_kernel(tuple(args), ret)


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
                h_full = em.f32_fma(hc, hs, hb, f"hf{idx_tag}")
            u = em.load_elem_f32("%U_in", eidx, u_atom, f"u{idx_tag}")
            if has_decay:
                dv = em.load_elem_f32("%A_in", eidx, a_atom, f"d{idx_tag}")
                av = em.f32_sub(_F32_ONE, dv, f"omd{idx_tag}") if one_minus_decay else dv
                s = em.f32_fma(av, h_full, u, f"s{idx_tag}")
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


# ---------------------------------------------------------------------------
# 7. Staged Composition Driver & Public Compilation APIs
# ---------------------------------------------------------------------------


def _resolve_matrix_unit_choice(use_sg: bool, use_mu: bool | str | None, *, m: int, n: int, k: int, eligible: bool, node: NodeArch | None) -> bool:
    if not eligible or use_mu is False:
        return False
    if use_mu is True or use_sg:
        return True
    if isinstance(use_mu, str) and use_mu.strip().lower() == "auto":
        cu = (node or AppleAirTileBackend().node).primary_cu
        mma = cu.mma_for(HwOperand.BF16) or cu.mma_for(HwOperand.F16) or cu.mma_units[0]
        return m >= mma.tile_m and n >= mma.tile_n and k >= mma.tile_k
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
    node = _resolve_node_arch_from_cap(mb.cap)
    kname = _sanitize_ident(kernel_name or f"air_tm_{prog.name}")
    plan = _extract_epilogue_plan(prog, epilogue_expr)
    contracts, maps = _find_nodes(prog.fold)
    alg_cls, mk = int(prog.monoid.alg_class), prog.monoid.combine_kind
    split_stage = int(dict(prog.metadata).get("split_stage", 0))
    map_ek = maps[0].expr_kind if maps else ""
    simt_kind = prog.kind if prog.kind in ("rms_norm", "pointwise", "rope", "repr_convert") else (map_ek if map_ek in ("rms_norm", "pointwise", "rope", "repr_convert") else ("pointwise" if prog.kind == "vector" else ""))
    eff_skip = bool(skip_fwht or plan.skip_fwht)
    w_micro = lower_codec_expr(weight_codec, direction="decode", skip_fwht=eff_skip) if weight_codec is not None else None
    kv_micro = lower_codec_expr(kv_codec, direction="decode", skip_fwht=eff_skip) if kv_codec is not None else None
    ind = prog.indirect_domain
    indirect_mode = ind.mode if ind is not None else ""
    num_strata = max((len(c.rhs.domain.strata) for c in contracts if c.rhs.domain.strata), default=1)
    swizzle_bits = max((lm.swizzle_bits for _, lm in prog.sram_layouts), default=0)

    uses_sg8x8, tile_m, tile_n = False, 0, 0
    if prog.kind == "recurrent_carry" or mk == "recurrent_carry":
        spec, fn_ir = _lower_recurrent_carry(prog, kname, plan)
    elif not contracts and split_stage == 0 and not indirect_mode and simt_kind in ("rms_norm", "pointwise", "rope", "repr_convert"):
        spec, fn_ir = _lower_simt_body(prog, kname, simt_kind, plan)
    elif alg_cls == ALG_C0_COMM and mk == "sum":
        cn0 = contracts[0] if contracts else None
        elig_plain = cn0 is not None and w_micro is None and split_stage == 0 and not indirect_mode and not cn0.rhs.is_multi_stratum and cn0.rhs.primary_atom in (TensorAtom.BF16, TensorAtom.FP32) and not plan.emit_fwht64 and int(cn0.k) >= 8
        elig_codec = cn0 is not None and w_micro is not None and split_stage == 0 and not indirect_mode and not bool(dict(prog.metadata).get("trans_a", False)) and bool(dict(prog.metadata).get("trans_b", True)) and not plan.emit_fwht64 and int(cn0.m) >= 8 and int(cn0.n) >= 8 and int(cn0.k) >= 64 and (int(cn0.k) % 64) == 0
        elig = elig_plain or elig_codec
        use_sg = _resolve_matrix_unit_choice(use_simdgroup_matrix, use_matrix_units, m=int(cn0.m) if cn0 else 0, n=int(cn0.n) if cn0 else 0, k=int(cn0.k) if cn0 else 0, eligible=elig, node=node)
        spec, fn_ir, tile_m, tile_n = _lower_c0_contraction(prog, kname, plan, weight_micro=w_micro, use_sg8x8=use_sg, split_stage=split_stage, indirect_mode=indirect_mode, node=node)
        uses_sg8x8 = use_sg and tile_m > 0
    elif alg_cls == ALG_C1_LIFTED and mk in ("online_softmax", "online_lse", "welford"):
        spec, fn_ir = _lower_c1_monoid(prog, kname, plan, kv_micro=kv_micro, split_stage=split_stage, paged_kv=(indirect_mode == "paged_kv"))
    elif alg_cls == ALG_C2_INTERVAL and mk in ("affine_scan", "matrix_scan"):
        spec, fn_ir = _lower_c2_scan(prog, kname, plan)
    else:
        raise ValueError(f"Unsupported TileMonoidProgram monoid: alg_class={alg_cls}, combine_kind={mk!r}")

    xor_masks = AppleAirTileBackend(node=node).derive_row_reduce_xor_masks(node.primary_cu.mma_units[0]) if uses_sg8x8 else _resolve_row_reduce_xor_masks(32)
    mb._register(spec, fn_ir)
    return TileAirLoweringReport(
        kernel_name=spec.name, monoid_kind=mk, alg_class=alg_cls, has_contract=bool(contracts),
        has_fwht64=plan.has_fwht64, skip_fwht=eff_skip, ir_lines=len(fn_ir.splitlines()),
        metallib_bytes=0, max_wg_size=spec.max_wg_size, arg_schema=spec.dyn_args,
        weight_codec_bpe=w_micro.effective_bpe if w_micro else None,
        kv_codec_bpe=kv_micro.effective_bpe if kv_micro else None,
        uses_simdgroup_matrix=uses_sg8x8, tile_m=tile_m, tile_n=tile_n,
        indirect_mode=indirect_mode, is_dual_view_kv=(prog.dual_view_kv is not None),
        num_strata=num_strata, split_stage=split_stage, row_reduce_xor_masks=xor_masks, sram_swizzle_bits=swizzle_bits,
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
    type_check_program(prog, skip_fwht=skip_fwht, weight_codec=weight_codec, kv_codec=kv_codec)
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    mb = AirModuleBuilder(resolved, module_name=f"tile_monoid_{_sanitize_ident(prog.name)}")
    rep = _lower_program_into_builder(mb, prog, kernel_name=kernel_name, epilogue_expr=epilogue_expr, weight_codec=weight_codec, kv_codec=kv_codec, skip_fwht=skip_fwht, use_simdgroup_matrix=use_simdgroup_matrix, use_matrix_units=use_matrix_units)
    ir_text = mb.build_ir()
    return ir_text, replace(rep, ir_lines=len(ir_text.splitlines()))


def _broadcast_arg(arg: Any, n: int, name: str) -> list[Any]:
    if isinstance(arg, Sequence) and not isinstance(arg, (str, bytes)):
        if len(arg) != n:
            raise ValueError(f"{name} length ({len(arg)}) != programs length ({n})")
        return list(arg)
    return [arg] * n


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
    if not programs:
        raise ValueError("compile_tile_monoid_air_metallib requires at least one program")
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    n = len(programs)
    k_names = _broadcast_arg(kernel_names, n, "kernel_names") if kernel_names is not None else [None] * n
    eps = _broadcast_arg(epilogues, n, "epilogues") if epilogues is not None else [None] * n
    w_cs, k_cs = _broadcast_arg(weight_codec, n, "weight_codec"), _broadcast_arg(kv_codec, n, "kv_codec")
    sg_fs, mu_fs = _broadcast_arg(use_simdgroup_matrix, n, "use_simdgroup_matrix"), _broadcast_arg(use_matrix_units, n, "use_matrix_units")

    mb = AirModuleBuilder(resolved, module_name="mesh_tile_monoid_unified_air")
    used: set[str] = set()
    reports: list[TileAirLoweringReport] = []
    for i, prog in enumerate(programs):
        type_check_program(prog, skip_fwht=skip_fwht, weight_codec=w_cs[i], kv_codec=k_cs[i])
        base = _sanitize_ident(k_names[i] or f"air_tm_{prog.name}")
        kn, sfx = base, 1
        while kn in used:
            kn, sfx = f"{base}_{sfx}", sfx + 1
        used.add(kn)
        reports.append(_lower_program_into_builder(mb, prog, kernel_name=kn, epilogue_expr=eps[i], weight_codec=w_cs[i], kv_codec=k_cs[i], skip_fwht=skip_fwht, use_simdgroup_matrix=bool(sg_fs[i]), use_matrix_units=mu_fs[i]))
    blob = compile_air_metallib(mb.build_ir(), resolved, validate=validate)
    return blob, [replace(r, metallib_bytes=len(blob)) for r in reports]


def compile_chunked_c2_affine_scan_air_metallib(
    prog: TileMonoidProgram,
    *,
    splits: int = 16,
    kernel_prefix: str | None = None,
    epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None,
    validate: bool = True,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Zero-scratch 2-stage chunked associative C2 affine scan compiled into ONE ``.metallib``."""
    type_check_program(prog)
    S = int(splits)
    if S < 2 or prog.monoid.combine_kind != "affine_scan":
        raise ValueError(f"Expected affine_scan with splits>=2, got {prog.monoid.combine_kind!r}, splits={S}")
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    pfx = _sanitize_ident(kernel_prefix or f"air_tm_c2_chunked_{prog.name}_sp{S}")
    plan = _extract_epilogue_plan(prog, epilogue_expr)
    meta, ep_p = dict(prog.metadata), dict(prog.epilogue.params)
    B, L, D = max(1, int(prog.batch)), max(1, int(prog.fold.domain_extent)), max(1, int(prog.n))
    chunk = (L + S - 1) // S
    is_scalar = bool(prog.monoid.is_block_scalar_gain)
    is_rev = str(meta.get("scan_direction", ep_p.get("direction", "forward"))) != "forward"
    first_sp = (S - 1) if is_rev else 0
    a_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) > 1 else TensorAtom.BF16
    y_atom = _out_atom(prog, b_atom)

    def _build_stage(stage: int) -> tuple[AirKernelSpec, str]:
        em = _AirFuncEmitter(f"{pfx}_z{stage}_{'summary' if stage == 1 else 'apply'}")
        ca_k = "buf_w" if stage == 1 else "buf_r"
        args = (("buf_r", _atom_llvm_ty(a_atom)[1], "A"), ("buf_r", _atom_llvm_ty(b_atom)[1], "B"), (ca_k, "float", "CA"), (ca_k, "float", "CB"), ("buf_w", _atom_llvm_ty(y_atom)[1], "Y"), ("lane", "", "lane"), ("group_u3", "", "group"))
        ret = em.extract_group_and_guard(3, (("d_blk", None), ("sp_idx", S), ("b_idx", B)), do_pfx=f"s{stage}")
        d_idx = em.i32_add(em.i32_shl("%d_blk", 5, "d5"), "%lane", "di")
        ok = em.i32_cmp("ult", d_idx, D, "dok")
        if stage == 2:
            ok = em.i1_and(ok, em.i32_cmp("ne", "%sp_idx", first_sp, "nf"), "ok2")

        def _run() -> None:
            d64 = em.zext32(d_idx, "d64")
            ts = em.i32_mul("%sp_idx", chunk, "ts")
            te_raw = em.i32_add(ts, chunk, "ter")
            te = em.i32_sel(em.i32_cmp("ult", te_raw, L, "tc"), te_raw, L, "te")
            ns = em.i32_sub(te, ts, "ns")
            ab = em.linear_offset_i64([("%b_idx", L * (1 if is_scalar else D))], "ab")
            bb = em.linear_offset_i64([("%b_idx", L * D)], "bb")
            cb = em.linear_offset_i64([("%b_idx", S * D)], "cb")

            def _load_ab(tv: str, tag: str) -> tuple[str, str, str]:
                t64 = em.zext32(tv, f"{tag}_t64")
                ai = em.i64_add(ab, t64, f"{tag}_ai") if is_scalar else em.i64_add(em.i64_add(ab, em.i64_mul(t64, D, f"{tag}_ao"), f"{tag}_ar"), d64, f"{tag}_ai")
                bi = em.i64_add(em.i64_add(bb, em.i64_mul(t64, D, f"{tag}_bo"), f"{tag}_br"), d64, f"{tag}_bi")
                return em.load_elem_f32("%A", ai, a_atom, f"{tag}_a"), em.load_elem_f32("%B", bi, b_atom, f"{tag}_b"), bi

            if stage == 1:
                is_fc = em.i32_cmp("eq", "%sp_idx", first_sp, "ifc")

                def _s1(iv: str, c: tuple[str, ...]) -> tuple[str, str]:
                    tv = em.i32_sub(em.i32_sub(te, 1, "tm"), iv, "tv") if is_rev else em.i32_add(ts, iv, "tv")
                    av, bv, bi = _load_ab(tv, "s1")
                    pa, ls = em.f32_mul(c[0], av, "pa"), em.f32_fma(av, c[1], bv, "ls")
                    em.emit_if(is_fc, lambda: em.store_elem_f32("%Y", bi, _emit_scalar_epilogue_fragment(em, ls, plan, pfx="e1"), y_atom, "sy"), pfx="wy")
                    return pa, ls

                pa_f, ls_f = em.emit_for_loop(0, ns, 1, _s1, carried=(("pa", "float", _F32_ONE), ("ls", "float", _F32_ZERO)), pfx="l1")
                ci = em.i64_add(em.i64_offset(cb, "%sp_idx", D, "cs"), d64, "ci")
                em.store_elem_f32("%CA", ci, pa_f, TensorAtom.FP32, "sca")
                em.store_elem_f32("%CB", ci, ls_f, TensorAtom.FP32, "scb")
            else:
                nc = em.i32_sub(S - 1, "%sp_idx", "nc") if is_rev else "%sp_idx"

                def _cy(k: str, c: tuple[str, ...]) -> tuple[str]:
                    ks = em.i32_sub(S - 1, k, "ks") if is_rev else k
                    ci = em.i64_add(em.i64_offset(cb, ks, D, "cs"), d64, "ci")
                    return (em.f32_fma(em.load_elem_f32("%CA", ci, TensorAtom.FP32, "ca"), c[0], em.load_elem_f32("%CB", ci, TensorAtom.FP32, "cb"), "cn"),)

                (cy,) = em.emit_for_loop(0, nc, 1, _cy, carried=(("cy", "float", _F32_ZERO),), pfx="cy")

                def _s2(iv: str, c: tuple[str, ...]) -> tuple[str]:
                    tv = em.i32_sub(em.i32_sub(te, 1, "tm"), iv, "tv") if is_rev else em.i32_add(ts, iv, "tv")
                    av, bv, bi = _load_ab(tv, "s2")
                    st = em.f32_fma(av, c[0], bv, "st")
                    em.store_elem_f32("%Y", bi, _emit_scalar_epilogue_fragment(em, st, plan, pfx="e2"), y_atom, "sy")
                    return (st,)

                em.emit_for_loop(0, ns, 1, _s2, carried=(("st", "float", cy),), pfx="l2")

        em.emit_if(ok, lambda: em.emit_if(em.i32_cmp("ult", em.i32_mul("%sp_idx", chunk, "ts0"), L, "tok"), _run, pfx="tg"), pfx="dg", done_lbl=ret)
        return em.finish_kernel(args, ret)

    (sp1, ir1), (sp2, ir2) = _build_stage(1), _build_stage(2)
    mb = AirModuleBuilder(resolved, module_name="mesh_tile_monoid_c2_chunked_air")
    mb._register(sp1, ir1)
    mb._register(sp2, ir2)
    mlib = compile_air_metallib(mb.build_ir(), resolved, validate=validate)
    return mlib, [
        TileAirLoweringReport(sp.name, "affine_scan", prog.monoid.alg_class, False, plan.has_fwht64, False, len(ir.splitlines()), len(mlib), sp.max_wg_size, sp.dyn_args, split_stage=st)
        for st, (sp, ir) in enumerate(((sp1, ir1), (sp2, ir2)), start=1)
    ]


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
    if not isinstance(split_plan, SplitReductionPlan):
        raise TypeError(f"Expected SplitReductionPlan, got {type(split_plan)}")
    pfx = _sanitize_ident(kernel_prefix or f"air_tm_{split_plan.original_prog.name}_split{split_plan.splits}")
    return compile_tile_monoid_air_metallib(
        (split_plan.stage1_partial_prog, split_plan.stage2_combine_prog),
        kernel_names=(f"{pfx}_stage1", f"{pfx}_stage2"), epilogues=(None, epilogue_expr),
        cap=cap, validate=validate, weight_codec=(weight_codec, None), kv_codec=(kv_codec, None), skip_fwht=skip_fwht,
    )


def lower_coded_ir_to_air(coded_ir: Any, *, prefix: str = "coded") -> dict[str, Any]:
    """Sealed lowering entry point accepting ONLY a solver-minted ``CodedIR``."""
    from .algebra import resolve_wire_op
    from .codec_algebra import ATOM_ZERO
    from .magnitude_ir import AlgContractNode, AlgCrossingNode, AlgOnlineMonoidNode, require_coded_ir

    cir = require_coded_ir(coded_ir)
    kernels: list[dict[str, Any]] = []
    for nd in cir.alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            rw, rx = cir.representation_for(nd.rhs), cir.representation_for(nd.lhs)
            if rw.is_measure_zero or rx.is_measure_zero or rw.codec == ATOM_ZERO or rx.codec == ATOM_ZERO:
                kernels.append({"node_id": nd.node_id, "kind": "zero_elided_contract", "weight_codec": rw.codec.label(), "act_codec": rx.codec.label(), "mma_intrinsic": "none_zero_elided", "air_ssa": f"  %{prefix}_{nd.node_id}_z = add i8 0, 0\n", "payload_bytes": 0})
                continue
            ec_name = str(getattr(rw.exec_codomain, "name", rw.exec_codomain))
            use_i8 = ec_name.lower() in ("mpp_i8", "i8", "int8", "had_int8")
            emit_fn = emit_codec_air_ssa_i8 if use_i8 else emit_codec_air_ssa
            kernels.append({
                "node_id": nd.node_id, "kind": "coded_contract", "weight_codec": rw.codec.label(), "act_codec": rx.codec.label(),
                "exec_codomain": ec_name, "used_honest_default": bool(rw.used_honest_default or rx.used_honest_default),
                "mma_intrinsic": "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2" if use_i8 else "@__tensorops_impl_matmul2d_op_run_cooperative_dv_bf16_dv_bf16_f32_v2",
                "weight_air_ssa": emit_fn(lower_codec_expr(rw.codec, direction="decode", skip_fwht=True), f"{prefix}_{nd.node_id}_w"),
                "act_air_ssa": emit_fn(lower_codec_expr(rx.codec, direction="decode", skip_fwht=True), f"{prefix}_{nd.node_id}_x"),
            })
        elif isinstance(nd, AlgCrossingNode):
            rc = cir.representation_for(nd.node_id)
            if rc.is_measure_zero or rc.codec == ATOM_ZERO:
                kernels.append({"node_id": nd.node_id, "kind": "zero_elided_crossing", "wire_op": 0, "wire_bytes": 0})
            else:
                kernels.append({"node_id": nd.node_id, "kind": "coded_crossing", "monoid": nd.monoid.kind.value, "wire_codec": rc.codec.label(), "wire_op": resolve_wire_op(nd.monoid, rc.codec), "effective_bpe": rc.effective_bpe, "slack_us": rc.slack_us, "shadow_price_us_per_byte": rc.shadow_price_us_per_byte})
        elif isinstance(nd, AlgOnlineMonoidNode):
            kernels.append({"node_id": nd.node_id, "kind": "coded_online_monoid", "monoid": nd.monoid.kind.value, "reduce_extent": nd.reduce_extent})
    return {
        "target": cir.target_name, "alg_hash": cir.alg_ir.structural_hash(),
        "total_payload_bytes": cir.total_payload_bytes(), "total_kl": cir.total_kl,
        "predicted_makespan_us": cir.predicted_makespan_us, "fixed_point_iters": cir.fixed_point_iters, "kernels": kernels,
    }


def compile_mesh0_direct_transfer_metallib(
    cap: AirCapability | None = None,
    *,
    dtype: str = "bf16",
    monoid_kind: str = "c0_sum",
    validate: bool = True,
) -> tuple[bytes, tuple[str, str]]:
    """Compile pure-AIR64 waitless `/mesh0` DIRECT_RING stage-kick + page-streaming await-fold kernels."""
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    is_f32 = str(dtype).strip().lower() in ("f32", "fp32", "float32")
    mk = str(monoid_kind).strip().lower()
    if mk not in ("c0_sum", "c0_max", "c0_min", "overwrite"):
        raise ValueError(f"Unsupported /mesh0 direct await-fold monoid_kind={monoid_kind!r}")
    out_ty = "float" if is_f32 else "bfloat"
    tag = f"{'f32' if is_f32 else 'bf16'}_{mk}"
    kick_name = f"air_mesh0_direct_stage_kick_{tag}"
    fold_name = f"air_mesh0_await_fold_{tag}"

    # 1. Stage-and-kick kernel: coalesced 32-lane system-coherent copy + strip DIRECT_RING doorbell.
    emk = _AirFuncEmitter(kick_name)
    k_args = (
        ("buf_r", "i64", "SRC"),
        ("buf_rw", "i64", "TX"),
        ("buf_rw", "i64", "pub_ring"),
        ("buf_rw", "i32", "pub_done"),
        ("buf_r", "i32", "pub_cfg"),
        ("tid", "", "tid"),
        ("group_u1", "", "group"),
    )
    k_ret = emk.extract_group_and_guard(1, (("pg", None),), do_pfx="sk")
    emk.emit("  %sk_tqp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 3")
    emk.emit("  %sk_tqw = load i32, i32 addrspace(1)* %sk_tqp, align 4")
    pg64 = emk.zext32("%pg", "pg64")
    pg_qw = emk.op("pg_qw", f"shl nuw i64 {pg64}, 9")
    tqw64 = emk.zext32("%sk_tqw", "tqw64")

    def _stage_iter(iv: str, _c: tuple[str, ...]) -> tuple[str, ...]:
        q_in = emk.i32_or(emk.i32_shl(iv, 5, "it5"), "%tid", "qin")
        q_idx = emk.i64_add(pg_qw, emk.zext32(q_in, "q64"), "qidx")
        q_ok = emk.op("qok", f"icmp ult i64 {q_idx}, {tqw64}")

        def _do_cp() -> None:
            sp = emk.op("sp", f"getelementptr inbounds i64, i64 addrspace(1)* %SRC, i64 {q_idx}")
            sv = emk.op("sv", f"load i64, i64 addrspace(1)* {sp}, align 8")
            dp = emk.op("dp", f"getelementptr inbounds i64, i64 addrspace(1)* %TX, i64 {q_idx}")
            emk.emit(f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 {sv}, i64 addrspace(1)* noundef align 8 {dp}) #9")

        emk.emit_if(q_ok, _do_cp, pfx="cp")
        return ()

    emk.emit_for_loop(0, 16, 1, _stage_iter, carried=(), pfx="st")
    emk.emit_block(_emit_air_pub_epilogue_ir("%pg", pfx="skpub"))
    emk.br(k_ret)
    sp_kick, ir_kick = emk.finish_kernel(k_args, k_ret)

    # 2. Page-streaming in-GPU W[land_idx] spin-await + 2-bank coherent arena load + monoid fold.
    emf = _AirFuncEmitter(fold_name)
    tg_phys = emf.alloc_tg("phys", 32, "i32", 16)
    f_args = (
        ("buf_rw", "i64", "TABLE"),
        ("buf_rw", "i64", "ARENA0"),
        ("buf_rw", "i64", "ARENA1"),
        ("buf_rw", "i64", "LOCAL_IN"),
        ("buf_w", out_ty, "OUT"),
        ("buf_r", "i32", "LAND_IDXS"),
        ("buf_r", "i32", "CFG"),
        ("lane", "", "lane"),
        ("group_u1", "", "group"),
    )
    f_ret = emf.extract_group_and_guard(1, (("pg", None),), do_pfx="af")
    for ci, cname in enumerate(("exp_ep", "tot_el", "n_peers", "ppf", "bank_pg")):
        emf.emit(f"  %cfg_p{ci} = getelementptr inbounds i32, i32 addrspace(1)* %CFG, i64 {ci}")
        emf.emit(f"  %{cname} = load i32, i32 addrspace(1)* %cfg_p{ci}, align 4")
    emf.emit("  %exp_ep64 = zext i32 %exp_ep to i64")

    # Lane 0 spins on W[land_idxs[p * ppf + pg]] until (w >> 48) == expected_epoch, records phys_page in TG SRAM.
    def _await_peers() -> None:
        def _peer_wait(p_iv: str, _c: tuple[str, ...]) -> tuple[str, ...]:
            li_off = emf.i32_add(emf.i32_mul(p_iv, "%ppf", "pm"), "%pg", "lo")
            li_p = emf.op("lip", f"getelementptr inbounds i32, i32 addrspace(1)* %LAND_IDXS, i64 {emf.zext32(li_off, 'lo64')}")
            lidx = emf.op("lidx", f"load i32, i32 addrspace(1)* {li_p}, align 4")
            tp = emf.op("tp", f"getelementptr inbounds i64, i64 addrspace(1)* %TABLE, i64 {emf.zext32(lidx, 'li64')}")
            sp_lbl, dn_lbl = emf.lbl("spin"), emf.lbl("landed")
            emf.br(sp_lbl)
            emf.label(sp_lbl)
            w = emf.op("w", f"call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 {tp}) #9")
            ep = emf.op("ep", f"lshr i64 {w}, 48")
            hit = emf.op("hit", f"icmp eq i64 {ep}, %exp_ep64")
            emf.cbr(hit, dn_lbl, sp_lbl)
            emf.label(dn_lbl)
            pp = emf.i32_sub(emf.op("lo32", f"trunc i64 {w} to i32"), 1, "pp", flags="")
            emf.emit(f"  store i32 {pp}, i32 addrspace(3)* {emf.tg_gep(tg_phys, 32, 'i32', emf.zext32(p_iv, 'p64'), 'tgp')}, align 4")
            return ()

        emf.emit_for_loop(0, "%n_peers", 1, _peer_wait, carried=(), pfx="aw")

    emf.emit_if(emf.i32_cmp("eq", "%lane", 0, "is0"), _await_peers, pfx="l0w")
    emf.barrier()
    emf.emit("  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9")

    fpg64 = emf.zext32("%pg", "fpg64")
    fpg_qw = emf.op("fpg_qw", f"shl nuw i64 {fpg64}, 9")
    tot_el64 = emf.zext32("%tot_el", "tel64")
    n_lanes_el = 2 if is_f32 else 4

    def _unpack_i64(w_var: str, pfx: str) -> tuple[str, ...]:
        vals: list[str] = []
        if is_f32:
            for k in (0, 1):
                sh = w_var if k == 0 else emf.op(f"{pfx}_s{k}", f"lshr i64 {w_var}, 32")
                u32 = emf.op(f"{pfx}_u{k}", f"trunc i64 {sh} to i32")
                vals.append(emf.op(f"{pfx}_f{k}", f"bitcast i32 {u32} to float"))
        else:
            for k in (0, 1, 2, 3):
                sh = w_var if k == 0 else emf.op(f"{pfx}_s{k}", f"lshr i64 {w_var}, {k * 16}")
                u16 = emf.op(f"{pfx}_u{k}", f"trunc i64 {sh} to i16")
                bf = emf.op(f"{pfx}_b{k}", f"bitcast i16 {u16} to bfloat")
                vals.append(emf.op(f"{pfx}_f{k}", f"fpext bfloat {bf} to float"))
        return tuple(vals)

    def _combine(a: str, b: str, pfx: str) -> str:
        if mk == "c0_sum":
            return emf.f32_add(a, b, pfx)
        if mk == "c0_max":
            return emf.f32_max(a, b, pfx)
        if mk == "c0_min":
            return emf.f32_sel(emf.op(f"{pfx}_lt", f"fcmp fast olt float {a}, {b}"), a, b, pfx)
        return b

    def _fold_iter(iv: str, _c: tuple[str, ...]) -> tuple[str, ...]:
        qw_in = emf.i32_or(emf.i32_shl(iv, 5, "fi5"), "%lane", "fqin")
        qw_in64 = emf.zext32(qw_in, "fq64")
        loc_qw = emf.i64_add(fpg_qw, qw_in64, "lqw")
        lp = emf.op("lp", f"getelementptr inbounds i64, i64 addrspace(1)* %LOCAL_IN, i64 {loc_qw}")
        lw = emf.op("lw", f"call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 {lp}) #9")
        init_vals = _unpack_i64(lw, "lv")

        def _peer_fold(p_iv: str, acc: tuple[str, ...]) -> tuple[str, ...]:
            pp = emf.op("pp", f"load i32, i32 addrspace(3)* {emf.tg_gep(tg_phys, 32, 'i32', emf.zext32(p_iv, 'fp64'), 'ftgp')}, align 4")
            in_b0 = emf.i32_cmp("ult", pp, "%bank_pg", "ib0")
            rel_p = emf.i32_sel(in_b0, pp, emf.i32_sub(pp, "%bank_pg", "rp", flags=""), "rlp")
            rem_qw = emf.i64_add(emf.op("rqb", f"shl nuw i64 {emf.zext32(rel_p, 'rp64')}, 9"), qw_in64, "rqw")

            def _ld_b0() -> str:
                p0 = emf.op("a0p", f"getelementptr inbounds i64, i64 addrspace(1)* %ARENA0, i64 {rem_qw}")
                return emf.op("a0v", f"call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 {p0}) #9")

            def _ld_b1() -> str:
                p1 = emf.op("a1p", f"getelementptr inbounds i64, i64 addrspace(1)* %ARENA1, i64 {rem_qw}")
                return emf.op("a1v", f"call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 {p1}) #9")

            tb, fb, mb_lbl = emf.lbl("b0"), emf.lbl("b1"), emf.lbl("bm")
            emf.cbr(in_b0, tb, fb)
            emf.label(tb)
            v0 = _ld_b0()
            tb_end = emf.cur_block
            emf.br(mb_lbl)
            emf.label(fb)
            v1 = _ld_b1()
            fb_end = emf.cur_block
            emf.br(mb_lbl)
            emf.label(mb_lbl)
            rw = emf.op("rw", f"phi i64 [ {v0}, %{tb_end} ], [ {v1}, %{fb_end} ]")
            rv = _unpack_i64(rw, "rv")
            return tuple(_combine(acc[k], rv[k], f"cb{k}") for k in range(n_lanes_el))

        folded = emf.emit_for_loop(0, "%n_peers", 1, _peer_fold, carried=tuple((f"a{k}", "float", init_vals[k]) for k in range(n_lanes_el)), pfx="pf")
        ebase = emf.op("eb", f"shl nuw i64 {loc_qw}, {1 if is_f32 else 2}")
        out_atom = TensorAtom.FP32 if is_f32 else TensorAtom.BF16
        for k in range(n_lanes_el):
            eidx = ebase if k == 0 else emf.i64_add(ebase, k, f"ei{k}")
            def _st_fold(ei: str = eidx, fv: str = folded[k], kk: int = k) -> None:
                emf.store_elem_f32("%OUT", ei, fv, out_atom, f"so{kk}")

            emf.emit_if(emf.op(f"eok{k}", f"icmp ult i64 {eidx}, {tot_el64}"), _st_fold, pfx=f"wo{k}")
        return ()

    emf.emit_for_loop(0, 16, 1, _fold_iter, carried=(), pfx="fl")
    emf.br(f_ret)
    sp_fold, ir_fold = emf.finish_kernel(f_args, f_ret)

    mb = AirModuleBuilder(resolved, module_name=f"mesh0_direct_xfer_{tag}")
    mb._register(sp_kick, ir_kick)
    mb._register(sp_fold, ir_fold)
    return compile_air_metallib(mb.build_ir(), resolved, validate=validate), (kick_name, fold_name)


__all__ = [
    "TileAirLoweringReport",
    "compile_chunked_c2_affine_scan_air_metallib",
    "compile_mesh0_direct_transfer_metallib",
    "compile_split_reduction_air_metallib",
    "compile_tile_monoid_air_metallib",
    "lower_coded_ir_to_air",
    "lower_tile_monoid_to_air",
]
