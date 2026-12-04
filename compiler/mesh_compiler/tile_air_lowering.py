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

from dataclasses import dataclass, replace
import math
import re
from typing import Any, Callable, Sequence

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _effective_rad_walsh_mask,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    _emit_scalar_epilogue_f32,
    _f32_llvm_hex,
    compile_air_metallib,
)
from .air_target import AirCapability, resolve_air_capability
from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL
from .basis_gauge_types import type_check_program
from .vreg_verifier import KernelLaunchContract
from .codec_algebra import CodecExpr
from .codec_micro_ir import (
    BufferSpec,
    CodecMicroProgram,
    emit_codec_air_ssa,
    lower_codec_expr,
)
from .contract_ir import EpilogueSpec, TensorAtom
from .tile_monoid_ir import (
    AffineGuard,
    AppleAirTileBackend,
    ContractNode,
    DualViewPayloadMorphism,
    LayoutMorphism,
    MapCoordNode,
    MonoidFoldNode,
    MonoidSpec,
    OrthoTransformKind,
    SplitReductionPlan,
    TensorType,
    TileMonoidProgram,
    TileOpExpr,
    derive_row_reduce_xor_masks_from_morphism,
)

# Finite sentinel used inside fast-math AIR kernels so (-inf) - (-inf) can never produce NaN.
_NEG_SENTINEL_F32 = _f32_llvm_hex(-1.0e30)
_NEG_EMPTY_THRESH_F32 = _f32_llvm_hex(-1.0e29)
_NEG_INF_I32_BITS = -8388608  # 0xFF800000 as signed i32
_E2M1_TABLE_U32 = 0xC8643210  # Packed 2x magnitudes {0,1,2,3,4,6,8,12} -> *0.5 = {0,0.5,1,1.5,2,3,4,6}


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

    @property
    def emit_fwht64(self) -> bool:
        return self.has_fwht64 and not self.skip_fwht


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not cleaned:
        cleaned = "tile_kernel"
    if cleaned[0].isdigit():
        cleaned = "k_" + cleaned
    return cleaned


def _atom_llvm_ty(atom: TensorAtom) -> tuple[str, str, int]:
    """Return ``(llvm_ty, air_dyn_ty, align_bytes)`` for a ``TensorAtom``."""
    if atom == TensorAtom.FP32:
        return "float", "float", 4
    if atom in (TensorAtom.ZERO, TensorAtom.STREAM_LUT_I8, TensorAtom.INT8_SYM, TensorAtom.INT4_SYM, TensorAtom.FP8_E4M3, TensorAtom.NVFP4_E2M1):
        return "i8", "char", 1
    return "bfloat", "bfloat", 2


def _air_codec_buf_info(spec: BufferSpec) -> tuple[str, str, int, str | None]:
    """Map ``BufferSpec.dtype`` to ``(air_dyn_ty, llvm_ir_ty, elem_bytes, bitcast_to_ty)``."""
    dt = spec.dtype
    if dt == "u8":
        return "u8", "i8", 1, None
    if dt == "f16":
        return "half", "half", 2, None
    if dt == "f32":
        return "float", "float", 4, None
    if dt in ("u32", "u32_scalar"):
        return "i32", "i32", 4, None
    if dt == "u16":
        return "half", "half", 2, "i16"
    if dt == "bf16":
        return "bfloat", "bfloat", 2, "i16"
    raise ValueError(f"Unsupported CodecMicroIR BufferSpec dtype for AIR: {dt!r}")


def _codec_air_dyn_args(
    micro: CodecMicroProgram,
    arg_prefix: str,
) -> list[tuple[str, str, str]]:
    """Derive AIR ``dyn_args`` buffer entries directly from ``CodecMicroProgram.inputs``."""
    out: list[tuple[str, str, str]] = []
    for spec in micro.inputs:
        dyn_ty, _, _, _ = _air_codec_buf_info(spec)
        out.append(("buf_r", dyn_ty, f"{arg_prefix}{spec.name}"))
    return out


def _splice_codec_air_decode_block(
    em: _AirFuncEmitter,
    micro: CodecMicroProgram,
    arg_prefix: str,
    blk_idx64: str,
    k_blk64: str,
    pfx: str,
) -> tuple[str, str]:
    """Advance block pointers from ``micro.inputs`` and splice ``emit_codec_air_ssa``."""
    ptr_map: dict[str, str] = {}
    for spec in micro.inputs:
        arg_var = f"%{arg_prefix}{spec.name}"
        if spec.is_scalar:
            val_v = em.ssa(f"{pfx}_sc_{spec.name}")
            em.emit(f"  {val_v} = load i32, i32 addrspace(1)* {arg_var}, align 4")
            ptr_map[spec.name] = val_v
            continue
        _, llvm_ty, elem_bytes, cast_ty = _air_codec_buf_info(spec)
        elems_per_blk = max(1, spec.block_bytes // elem_bytes)
        if spec.role in ("global_scale", "lut"):
            blk_ptr = arg_var
        else:
            idx64 = k_blk64 if spec.role == "diag" else blk_idx64
            if idx64 == "0":
                blk_ptr = arg_var
            else:
                if elems_per_blk == 1:
                    off64 = idx64
                else:
                    off64 = em.ssa(f"{pfx}_off_{spec.name}")
                    em.emit(f"  {off64} = mul nuw i64 {idx64}, {elems_per_blk}")
                blk_ptr = em.ssa(f"{pfx}_bp_{spec.name}")
                em.emit(
                    f"  {blk_ptr} = getelementptr inbounds {llvm_ty}, "
                    f"{llvm_ty} addrspace(1)* {arg_var}, i64 {off64}"
                )
        if cast_ty is not None:
            bc = em.ssa(f"{pfx}_bc_{spec.name}")
            em.emit(
                f"  {bc} = bitcast {llvm_ty} addrspace(1)* {blk_ptr} to {cast_ty} addrspace(1)*"
            )
            blk_ptr = bc
        ptr_map[spec.name] = blk_ptr

    raw_ssa = emit_codec_air_ssa(micro, prefix=pfx)
    for spec in micro.inputs:
        raw_ssa = re.sub(
            rf"%{re.escape(spec.name)}(?![A-Za-z0-9_])",
            ptr_map[spec.name],
            raw_ssa,
        )
    em.emit_block(raw_ssa)
    return f"%{pfx}_out_a", f"%{pfx}_out_b"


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
    has_residual = bool(
        ep_params.get("has_residual", meta.get("has_accum", False)) or beta != 0.0
    )
    has_fwht64 = False
    skip_fwht = bool(meta.get("skip_fwht", False))
    walsh_row = int(meta.get("walsh_row", 0)) & 63

    # Check input/output strata for explicit fwht64 basis tags
    for t in prog.inputs:
        for st in t.domain.strata:
            if st.basis == "fwht64":
                has_fwht64 = True
    if prog.epilogue.out_type is not None:
        for st in prog.epilogue.out_type.domain.strata:
            if st.basis == "fwht64":
                has_fwht64 = True

    # Check attached fabric transfer edges for homomorphic SKIP_FWHT flags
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
            # Allow generic param overrides on any stage
            if "softcap" in pd and op != "softcap":
                softcap = float(pd["softcap"])
            if "act" in pd and op not in ("act", "activation"):
                act = str(pd["act"] or "")
            if "skip_fwht" in pd and bool(pd["skip_fwht"]):
                has_fwht64 = True
                skip_fwht = True

    if has_residual and beta == 0.0:
        beta = 1.0

    # Soundness guard: non-homomorphic monoids (diag-gain C2, matrix_scan) refuse FWHT elision
    if skip_fwht and not _monoid_is_had64_homomorphic(prog.monoid):
        skip_fwht = False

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
    )


# ---------------------------------------------------------------------------
# 2. Composable AIR SSA Function Builder
# ---------------------------------------------------------------------------


class _AirFuncEmitter:
    """Lightweight SSA IR builder with automatic unique naming and block tracking."""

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

    def add_tg_array(self, suffix: str, count: int, ty: str = "float") -> str:
        sym = f"@tg_{self.kernel_name}_{suffix}"
        self.globals.append(
            f"{sym} = internal unnamed_addr addrspace(3) global [{count} x {ty}] undef, align 16"
        )
        return sym

    def load_elem_f32(self, buf: str, idx64: str, atom: TensorAtom, pfx: str = "ld") -> str:
        lty, _, al = _atom_llvm_ty(atom)
        ptr = self.ssa(f"{pfx}_p")
        raw = self.ssa(f"{pfx}_r")
        self.emit(f"  {ptr} = getelementptr inbounds {lty}, {lty} addrspace(1)* {buf}, i64 {idx64}")
        self.emit(f"  {raw} = load {lty}, {lty} addrspace(1)* {ptr}, align {al}")
        if atom == TensorAtom.FP32:
            return raw
        ext = self.ssa(f"{pfx}_f")
        self.emit(f"  {ext} = fpext bfloat {raw} to float")
        return ext

    def store_elem_f32(self, buf: str, idx64: str, val_f32: str, atom: TensorAtom, pfx: str = "st") -> None:
        lty, _, al = _atom_llvm_ty(atom)
        ptr = self.ssa(f"{pfx}_p")
        self.emit(f"  {ptr} = getelementptr inbounds {lty}, {lty} addrspace(1)* {buf}, i64 {idx64}")
        if atom == TensorAtom.FP32:
            self.emit(f"  store float {val_f32}, float addrspace(1)* {ptr}, align 4")
        else:
            bf = self.ssa(f"{pfx}_bf")
            self.emit(f"  {bf} = fptrunc float {val_f32} to bfloat")
            self.emit(f"  store bfloat {bf}, bfloat addrspace(1)* {ptr}, align {al}")

    def linear_offset_i64(self, terms: Sequence[tuple[str, int]], pfx: str = "off") -> str:
        """Compute ``sum(var_i * stride_i)`` in i64, skipping zero strides."""
        acc: str | None = None
        for idx_i, (var, stride) in enumerate(terms):
            if stride == 0 or var == "0":
                continue
            v64 = var
            if not var.endswith("_i64_val"):
                v64 = self.ssa(f"{pfx}_z{idx_i}")
                self.emit(f"  {v64} = zext i32 {var} to i64")
            if stride == 1:
                term = v64
            else:
                term = self.ssa(f"{pfx}_m{idx_i}")
                self.emit(f"  {term} = mul nuw i64 {v64}, {int(stride)}")
            if acc is None:
                acc = term
            else:
                nxt = self.ssa(f"{pfx}_a{idx_i}")
                self.emit(f"  {nxt} = add nuw i64 {acc}, {term}")
                acc = nxt
        return acc if acc is not None else "0"

    def layout_offset_i64(
        self,
        layout: LayoutMorphism,
        coord_vars: Sequence[str],
        pfx: str = "loff",
    ) -> str:
        """Compute exact element offset from a ``LayoutMorphism`` (including ``offset_bytes``)."""
        terms = list(zip(coord_vars, layout.strides))
        lin = self.linear_offset_i64(terms, pfx)
        off_elems = int(layout.offset_bytes) // max(1, int(layout.elem_bytes))
        if off_elems == 0:
            return lin
        if lin == "0":
            return str(off_elems)
        tot = self.ssa(f"{pfx}_b")
        self.emit(f"  {tot} = add nuw i64 {lin}, {off_elems}")
        return tot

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


# ---------------------------------------------------------------------------
# 3. Orthogonal Primitive Lowerers: ContractNode, MapCoordNode, Epilogue/FWHT
# ---------------------------------------------------------------------------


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
        ok = em.ssa(f"{pfx}_bnd")
        em.emit(f"  {ok} = icmp slt i32 {k_var}, {int(guard.k_limit)}")
        return ok
    if guard.kind == "causal":
        lim = em.ssa(f"{pfx}_clim")
        ok = em.ssa(f"{pfx}_csl")
        em.emit(f"  {lim} = add nsw i32 {q_var}, {int(guard.diag)}")
        em.emit(f"  {ok} = icmp slt i32 {k_var}, {lim}")
        return ok
    if guard.kind == "window":
        w = int(guard.window_size)
        lo = em.ssa(f"{pfx}_wlo")
        hi = em.ssa(f"{pfx}_whi")
        ok_lo = em.ssa(f"{pfx}_oklo")
        ok_hi = em.ssa(f"{pfx}_okhi")
        ok = em.ssa(f"{pfx}_win")
        em.emit(f"  {lo} = sub nsw i32 {q_var}, {w}")
        em.emit(f"  {hi} = add nsw i32 {q_var}, {w}")
        em.emit(f"  {ok_lo} = icmp sge i32 {k_var}, {lo}")
        em.emit(f"  {ok_hi} = icmp sle i32 {k_var}, {hi}")
        em.emit(f"  {ok} = and i1 {ok_lo}, {ok_hi}")
        return ok
    if guard.kind == "and":
        cur: str | None = None
        for idx, ch in enumerate(guard.children):
            c_ok = _emit_affine_guard_i1(em, ch, q_var, k_var, f"{pfx}_a{idx}")
            if c_ok == "true":
                continue
            if cur is None:
                cur = c_ok
            else:
                nxt = em.ssa(f"{pfx}_and{idx}")
                em.emit(f"  {nxt} = and i1 {cur}, {c_ok}")
                cur = nxt
        return cur if cur is not None else "true"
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
    k_extent: int,
    *,
    cooperative_simd: bool = False,
    lane_var: str = "%lane",
    pfx: str = "dot",
) -> str:
    """Lower a ``ContractNode`` inner K-reduction into FP32 SSA (serial or 32-lane SIMD cooperative)."""
    hdr = em.lbl(f"{pfx}_hdr")
    body = em.lbl(f"{pfx}_body")
    done = em.lbl(f"{pfx}_done")
    pred_blk = em.cur_block
    k_init = lane_var if cooperative_simd else "0"
    k_step = 32 if cooperative_simd else 1

    em.emit(f"  br label %{hdr}")
    em.label(hdr)
    k_phi = em.ssa(f"{pfx}_k")
    acc_phi = em.ssa(f"{pfx}_acc")
    k_next = em.ssa(f"{pfx}_kn")
    acc_next = em.ssa(f"{pfx}_an")
    em.emit(f"  {k_phi} = phi i32 [ {k_init}, %{pred_blk} ], [ {k_next}, %{body} ]")
    em.emit(f"  {acc_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {acc_next}, %{body} ]")
    cond = em.ssa(f"{pfx}_cond")
    em.emit(f"  {cond} = icmp ult i32 {k_phi}, {int(k_extent)}")
    em.emit(f"  br i1 {cond}, label %{body}, label %{done}")

    em.label(body)
    k64 = em.ssa(f"{pfx}_k64")
    em.emit(f"  {k64} = zext i32 {k_phi} to i64")

    if lhs_stride_k == 1:
        a_off = k64
    else:
        a_off = em.ssa(f"{pfx}_ao")
        em.emit(f"  {a_off} = mul nuw i64 {k64}, {int(lhs_stride_k)}")
    a_idx = em.ssa(f"{pfx}_ai")
    em.emit(f"  {a_idx} = add nuw i64 {lhs_base64}, {a_off}")
    a_val = em.load_elem_f32(lhs_buf, a_idx, lhs_atom, f"{pfx}_a")

    if rhs_stride_k == 1:
        b_off = k64
    else:
        b_off = em.ssa(f"{pfx}_bo")
        em.emit(f"  {b_off} = mul nuw i64 {k64}, {int(rhs_stride_k)}")
    b_idx = em.ssa(f"{pfx}_bi")
    em.emit(f"  {b_idx} = add nuw i64 {rhs_base64}, {b_off}")
    b_val = em.load_elem_f32(rhs_buf, b_idx, rhs_atom, f"{pfx}_b")

    prod = em.ssa(f"{pfx}_p")
    em.emit(f"  {prod} = fmul fast float {a_val}, {b_val}")
    em.emit(f"  {acc_next} = fadd fast float {acc_phi}, {prod}")
    em.emit(f"  {k_next} = add nuw i32 {k_phi}, {k_step}")
    em.emit(f"  br label %{hdr}")

    em.label(done)
    if cooperative_simd:
        tot = em.ssa(f"{pfx}_sum")
        em.emit(f"  {tot} = call fast float @air.simd_sum.f32(float {acc_phi}) #15")
        return tot
    return acc_phi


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
        nxt = em.ssa(f"{pfx}_sc")
        em.emit(f"  {nxt} = fmul fast float {cur}, {_f32_llvm_hex(plan.scale)}")
        cur = nxt
    if plan.has_bias and bias_buf is not None and bias_idx64 is not None:
        bv = em.load_elem_f32(bias_buf, bias_idx64, bias_atom, f"{pfx}_b")
        nxt = em.ssa(f"{pfx}_ba")
        em.emit(f"  {nxt} = fadd fast float {cur}, {bv}")
        cur = nxt
    if plan.has_residual and res_buf is not None and res_idx64 is not None:
        rv = em.load_elem_f32(res_buf, res_idx64, res_atom, f"{pfx}_r")
        if plan.beta != 1.0:
            rb = em.ssa(f"{pfx}_rb")
            em.emit(f"  {rb} = fmul fast float {rv}, {_f32_llvm_hex(plan.beta)}")
            rv = rb
        nxt = em.ssa(f"{pfx}_ra")
        em.emit(f"  {nxt} = fadd fast float {cur}, {rv}")
        cur = nxt
    if plan.softcap != 0.0 or plan.act:
        ep = EpilogueSpec(scale=1.0, softcap=plan.softcap, act=plan.act)
        ir_txt, cur = _emit_scalar_epilogue_f32(cur, ep, pfx=em.ssa(pfx)[1:])
        em.emit_block(ir_txt)
    return cur


# ---------------------------------------------------------------------------
# 4. Parameterized ALG_C1_LIFTED Monoid Combiners (online_lse, welford, online_softmax)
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
    a_ok = em.ssa(f"{pfx}_aok")
    b_ok = em.ssa(f"{pfx}_bok")
    both = em.ssa(f"{pfx}_both")
    m_max = em.ssa(f"{pfx}_mm")
    dm1 = em.ssa(f"{pfx}_dm1")
    dm2 = em.ssa(f"{pfx}_dm2")
    e1 = em.ssa(f"{pfx}_e1")
    e2 = em.ssa(f"{pfx}_e2")
    s1 = em.ssa(f"{pfx}_s1")
    s2 = em.ssa(f"{pfx}_s2")
    l_both = em.ssa(f"{pfx}_lb")
    m_ab = em.ssa(f"{pfx}_mab")
    l_ab = em.ssa(f"{pfx}_lab")
    m_out = em.ssa(f"{pfx}_mo")
    l_out = em.ssa(f"{pfx}_lo")
    em.emit(f"  {a_ok} = fcmp ogt float {l1}, 0.000000e+00")
    em.emit(f"  {b_ok} = fcmp ogt float {l2}, 0.000000e+00")
    em.emit(f"  {both} = and i1 {a_ok}, {b_ok}")
    em.emit(f"  {m_max} = call fast float @air.fast_fmax.f32(float {m1}, float {m2}) #11")
    em.emit(f"  {dm1} = fsub fast float {m1}, {m_max}")
    em.emit(f"  {dm2} = fsub fast float {m2}, {m_max}")
    em.emit(f"  {e1} = call fast float @air.fast_exp.f32(float {dm1}) #11")
    em.emit(f"  {e2} = call fast float @air.fast_exp.f32(float {dm2}) #11")
    em.emit(f"  {s1} = fmul fast float {l1}, {e1}")
    em.emit(f"  {s2} = fmul fast float {l2}, {e2}")
    em.emit(f"  {l_both} = fadd fast float {s1}, {s2}")
    em.emit(f"  {m_ab} = select i1 {a_ok}, float {m1}, float {m2}")
    em.emit(f"  {l_ab} = select i1 {a_ok}, float {l1}, float {l2}")
    em.emit(f"  {m_out} = select i1 {both}, float {m_max}, float {m_ab}")
    em.emit(f"  {l_out} = select i1 {both}, float {l_both}, float {l_ab}")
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
    a_ok = em.ssa(f"{pfx}_aok")
    b_ok = em.ssa(f"{pfx}_bok")
    both = em.ssa(f"{pfx}_both")
    c_sum = em.ssa(f"{pfx}_cs")
    c_safe = em.ssa(f"{pfx}_csf")
    delta = em.ssa(f"{pfx}_dl")
    w2 = em.ssa(f"{pfx}_w2")
    d_w2 = em.ssa(f"{pfx}_dw2")
    mu_both = em.ssa(f"{pfx}_mub")
    d2 = em.ssa(f"{pfx}_d2")
    c12 = em.ssa(f"{pfx}_c12")
    c_fac = em.ssa(f"{pfx}_cf")
    m2_corr = em.ssa(f"{pfx}_mc")
    m2_sum = em.ssa(f"{pfx}_ms")
    m2_both = em.ssa(f"{pfx}_m2b")
    c_ab = em.ssa(f"{pfx}_cab")
    mu_ab = em.ssa(f"{pfx}_muab")
    m2_ab = em.ssa(f"{pfx}_m2ab")
    c_out = em.ssa(f"{pfx}_co")
    mu_out = em.ssa(f"{pfx}_muo")
    m2_out = em.ssa(f"{pfx}_m2o")
    em.emit(f"  {a_ok} = fcmp ogt float {c1}, 0.000000e+00")
    em.emit(f"  {b_ok} = fcmp ogt float {c2}, 0.000000e+00")
    em.emit(f"  {both} = and i1 {a_ok}, {b_ok}")
    em.emit(f"  {c_sum} = fadd fast float {c1}, {c2}")
    em.emit(f"  {c_safe} = call fast float @air.fast_fmax.f32(float {c_sum}, float 1.000000e+00) #11")
    em.emit(f"  {delta} = fsub fast float {mu2}, {mu1}")
    em.emit(f"  {w2} = fdiv fast float {c2}, {c_safe}")
    em.emit(f"  {d_w2} = fmul fast float {delta}, {w2}")
    em.emit(f"  {mu_both} = fadd fast float {mu1}, {d_w2}")
    em.emit(f"  {d2} = fmul fast float {delta}, {delta}")
    em.emit(f"  {c12} = fmul fast float {c1}, {c2}")
    em.emit(f"  {c_fac} = fdiv fast float {c12}, {c_safe}")
    em.emit(f"  {m2_corr} = fmul fast float {d2}, {c_fac}")
    em.emit(f"  {m2_sum} = fadd fast float {m2_1}, {m2_2}")
    em.emit(f"  {m2_both} = fadd fast float {m2_sum}, {m2_corr}")
    em.emit(f"  {c_ab} = select i1 {a_ok}, float {c1}, float {c2}")
    em.emit(f"  {mu_ab} = select i1 {a_ok}, float {mu1}, float {mu2}")
    em.emit(f"  {m2_ab} = select i1 {a_ok}, float {m2_1}, float {m2_2}")
    em.emit(f"  {c_out} = select i1 {both}, float {c_sum}, float {c_ab}")
    em.emit(f"  {mu_out} = select i1 {both}, float {mu_both}, float {mu_ab}")
    em.emit(f"  {m2_out} = select i1 {both}, float {m2_both}, float {m2_ab}")
    return c_out, mu_out, m2_out


def _resolve_row_reduce_xor_masks(
    warp_size: int = 32,
    *,
    mma_morphism_fn: Callable[[int], tuple[tuple[int, int], ...]] | None = None,
) -> tuple[int, ...]:
    """Derive exact butterfly XOR shuffle masks via ``derive_row_reduce_xor_masks_from_morphism``."""
    fn = mma_morphism_fn or (lambda lane: ((0, lane),))
    masks = derive_row_reduce_xor_masks_from_morphism(warp_size, fn)
    return tuple(reversed(masks))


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
    if eb == 1:
        byte_v = elem_off_i32
    elif (eb & (eb - 1)) == 0:
        sh = eb.bit_length() - 1
        byte_v = em.ssa(f"{pfx}_b")
        em.emit(f"  {byte_v} = shl nuw i32 {elem_off_i32}, {sh}")
    else:
        byte_v = em.ssa(f"{pfx}_b")
        em.emit(f"  {byte_v} = mul nuw i32 {elem_off_i32}, {eb}")
    swz_b = em.ssa(f"{pfx}_sb")
    em.emit_block(layout.emit_swizzle_expr(byte_v, lang="air", int_ty="i32", out_var=swz_b))
    if eb == 1:
        return swz_b
    out_e = em.ssa(f"{pfx}_e")
    if (eb & (eb - 1)) == 0:
        sh = eb.bit_length() - 1
        em.emit(f"  {out_e} = lshr i32 {swz_b}, {sh}")
    else:
        em.emit(f"  {out_e} = udiv i32 {swz_b}, {eb}")
    return out_e


def _emit_fast_sincos_f32(
    em: _AirFuncEmitter,
    angle_f32: str,
    pfx: str = "sc",
) -> tuple[str, str]:
    """Branchless FP32 Cody-Waite range-reduced ``(cos(angle), sin(angle))`` in pure AIR SSA."""
    # Exact 3-part Cody-Waite split of pi/2 (no fast-math reassoc on range reduction!)
    inv_pi2 = _f32_llvm_hex(2.0 / math.pi)
    pi2_hi = _f32_llvm_hex(1.5703125)
    pi2_mid = _f32_llvm_hex(16232.0 / float(1 << 25))
    pi2_lo = _f32_llvm_hex(math.pi / 2.0 - 1.5703125 - (16232.0 / float(1 << 25)))

    q_raw = em.ssa(f"{pfx}_qr")
    q_flt = em.ssa(f"{pfx}_qf")
    q_i32 = em.ssa(f"{pfx}_qi")
    t0 = em.ssa(f"{pfx}_t0")
    r0 = em.ssa(f"{pfx}_r0")
    t1 = em.ssa(f"{pfx}_t1")
    r1 = em.ssa(f"{pfx}_r1")
    t2 = em.ssa(f"{pfx}_t2")
    r = em.ssa(f"{pfx}_r")
    r2 = em.ssa(f"{pfx}_r2")

    em.emit(f"  {q_raw} = fmul fast float {angle_f32}, {inv_pi2}")
    em.emit(f"  {q_flt} = call fast float @air.fast_rint.f32(float {q_raw}) #11")
    em.emit(f"  {q_i32} = fptosi float {q_flt} to i32")
    em.emit(f"  {t0} = fmul float {q_flt}, {pi2_hi}")
    em.emit(f"  {r0} = fsub float {angle_f32}, {t0}")
    em.emit(f"  {t1} = fmul float {q_flt}, {pi2_mid}")
    em.emit(f"  {r1} = fsub float {r0}, {t1}")
    em.emit(f"  {t2} = fmul float {q_flt}, {pi2_lo}")
    em.emit(f"  {r} = fsub float {r1}, {t2}")
    em.emit(f"  {r2} = fmul fast float {r}, {r}")

    # Degree-9 Taylor/Horner for sin(r) on [-pi/4, pi/4]
    s3 = em.ssa(f"{pfx}_s3")
    s3a = em.ssa(f"{pfx}_s3a")
    s2 = em.ssa(f"{pfx}_s2")
    s2a = em.ssa(f"{pfx}_s2a")
    s1 = em.ssa(f"{pfx}_s1")
    s1a = em.ssa(f"{pfx}_s1a")
    r3 = em.ssa(f"{pfx}_r3")
    sp = em.ssa(f"{pfx}_sp")
    s_poly = em.ssa(f"{pfx}_s")
    em.emit(f"  {s3} = fmul fast float {r2}, {_f32_llvm_hex(1.0 / 362880.0)}")
    em.emit(f"  {s3a} = fadd fast float {s3}, {_f32_llvm_hex(-1.0 / 5040.0)}")
    em.emit(f"  {s2} = fmul fast float {r2}, {s3a}")
    em.emit(f"  {s2a} = fadd fast float {s2}, {_f32_llvm_hex(1.0 / 120.0)}")
    em.emit(f"  {s1} = fmul fast float {r2}, {s2a}")
    em.emit(f"  {s1a} = fadd fast float {s1}, {_f32_llvm_hex(-1.0 / 6.0)}")
    em.emit(f"  {r3} = fmul fast float {r}, {r2}")
    em.emit(f"  {sp} = fmul fast float {r3}, {s1a}")
    em.emit(f"  {s_poly} = fadd fast float {r}, {sp}")

    # Degree-8 Taylor/Horner for cos(r) on [-pi/4, pi/4]
    c3 = em.ssa(f"{pfx}_c3")
    c3a = em.ssa(f"{pfx}_c3a")
    c2 = em.ssa(f"{pfx}_c2")
    c2a = em.ssa(f"{pfx}_c2a")
    c1 = em.ssa(f"{pfx}_c1")
    c1a = em.ssa(f"{pfx}_c1a")
    cp = em.ssa(f"{pfx}_cp")
    c_poly = em.ssa(f"{pfx}_c")
    em.emit(f"  {c3} = fmul fast float {r2}, {_f32_llvm_hex(1.0 / 40320.0)}")
    em.emit(f"  {c3a} = fadd fast float {c3}, {_f32_llvm_hex(-1.0 / 720.0)}")
    em.emit(f"  {c2} = fmul fast float {r2}, {c3a}")
    em.emit(f"  {c2a} = fadd fast float {c2}, {_f32_llvm_hex(1.0 / 24.0)}")
    em.emit(f"  {c1} = fmul fast float {r2}, {c2a}")
    em.emit(f"  {c1a} = fadd fast float {c1}, {_f32_llvm_hex(-0.5)}")
    em.emit(f"  {cp} = fmul fast float {r2}, {c1a}")
    em.emit(f"  {c_poly} = fadd fast float 1.000000e+00, {cp}")

    # Exact branchless quadrant reconstruction
    quad = em.ssa(f"{pfx}_qd")
    qb0 = em.ssa(f"{pfx}_qb0")
    swap = em.ssa(f"{pfx}_swp")
    c_abs = em.ssa(f"{pfx}_ca")
    s_abs = em.ssa(f"{pfx}_sa")
    qp1 = em.ssa(f"{pfx}_qp1")
    ncb = em.ssa(f"{pfx}_ncb")
    neg_c = em.ssa(f"{pfx}_nc")
    nsb = em.ssa(f"{pfx}_nsb")
    neg_s = em.ssa(f"{pfx}_ns")
    c_neg = em.ssa(f"{pfx}_cn")
    s_neg = em.ssa(f"{pfx}_sn")
    cos_v = em.ssa(f"{pfx}_cos")
    sin_v = em.ssa(f"{pfx}_sin")
    em.emit(f"  {quad} = and i32 {q_i32}, 3")
    em.emit(f"  {qb0} = and i32 {quad}, 1")
    em.emit(f"  {swap} = icmp ne i32 {qb0}, 0")
    em.emit(f"  {c_abs} = select i1 {swap}, float {s_poly}, float {c_poly}")
    em.emit(f"  {s_abs} = select i1 {swap}, float {c_poly}, float {s_poly}")
    em.emit(f"  {qp1} = add i32 {quad}, 1")
    em.emit(f"  {ncb} = and i32 {qp1}, 2")
    em.emit(f"  {neg_c} = icmp ne i32 {ncb}, 0")
    em.emit(f"  {nsb} = and i32 {quad}, 2")
    em.emit(f"  {neg_s} = icmp ne i32 {nsb}, 0")
    em.emit(f"  {c_neg} = fneg fast float {c_abs}")
    em.emit(f"  {s_neg} = fneg fast float {s_abs}")
    em.emit(f"  {cos_v} = select i1 {neg_c}, float {c_neg}, float {c_abs}")
    em.emit(f"  {sin_v} = select i1 {neg_s}, float {s_neg}, float {s_abs}")
    return cos_v, sin_v


def _emit_e2m1_decode_f32(em: _AirFuncEmitter, nib_i32: str, pfx: str = "e2m1") -> str:
    """Exact NVFP4 E2M1 4-bit nibble -> FP32 decode via packed LUT ``0xC8643210``."""
    m = em.ssa(f"{pfx}_m")
    sh = em.ssa(f"{pfx}_sh")
    lut = em.ssa(f"{pfx}_lut")
    m2 = em.ssa(f"{pfx}_m2")
    mf = em.ssa(f"{pfx}_mf")
    pos = em.ssa(f"{pfx}_pos")
    neg = em.ssa(f"{pfx}_neg")
    sb = em.ssa(f"{pfx}_sb")
    isneg = em.ssa(f"{pfx}_in")
    out = em.ssa(f"{pfx}_v")
    em.emit(f"  {m} = and i32 {nib_i32}, 7")
    em.emit(f"  {sh} = shl nuw i32 {m}, 2")
    em.emit(f"  {lut} = lshr i32 {_E2M1_TABLE_U32}, {sh}")
    em.emit(f"  {m2} = and i32 {lut}, 15")
    em.emit(f"  {mf} = uitofp i32 {m2} to float")
    em.emit(f"  {pos} = fmul fast float {mf}, {_f32_llvm_hex(0.5)}")
    em.emit(f"  {neg} = fneg fast float {pos}")
    em.emit(f"  {sb} = and i32 {nib_i32}, 8")
    em.emit(f"  {isneg} = icmp ne i32 {sb}, 0")
    em.emit(f"  {out} = select i1 {isneg}, float {neg}, float {pos}")
    return out


def _emit_e4m3_decode_f32(em: _AirFuncEmitter, u32_val: str, pfx: str = "e4m3") -> str:
    """Exact FP8 E4M3FN byte (zero-extended i32) -> FP32 decode."""
    sb = em.ssa(f"{pfx}_sb")
    s31 = em.ssa(f"{pfx}_s31")
    e0 = em.ssa(f"{pfx}_e0")
    e = em.ssa(f"{pfx}_e")
    m = em.ssa(f"{pfx}_m")
    issub = em.ssa(f"{pfx}_sub")
    e15 = em.ssa(f"{pfx}_e15")
    m7 = em.ssa(f"{pfx}_m7")
    isnan = em.ssa(f"{pfx}_nan")
    mf = em.ssa(f"{pfx}_mf")
    smag = em.ssa(f"{pfx}_smag")
    sneg = em.ssa(f"{pfx}_sneg")
    hs = em.ssa(f"{pfx}_hs")
    subv = em.ssa(f"{pfx}_subv")
    ep = em.ssa(f"{pfx}_ep")
    es = em.ssa(f"{pfx}_es")
    ms = em.ssa(f"{pfx}_ms")
    nb0 = em.ssa(f"{pfx}_nb0")
    nb = em.ssa(f"{pfx}_nb")
    nv = em.ssa(f"{pfx}_nv")
    v0 = em.ssa(f"{pfx}_v0")
    out = em.ssa(f"{pfx}_v")
    em.emit(f"  {sb} = and i32 {u32_val}, 128")
    em.emit(f"  {s31} = shl i32 {sb}, 24")
    em.emit(f"  {e0} = lshr i32 {u32_val}, 3")
    em.emit(f"  {e} = and i32 {e0}, 15")
    em.emit(f"  {m} = and i32 {u32_val}, 7")
    em.emit(f"  {issub} = icmp eq i32 {e}, 0")
    em.emit(f"  {e15} = icmp eq i32 {e}, 15")
    em.emit(f"  {m7} = icmp eq i32 {m}, 7")
    em.emit(f"  {isnan} = and i1 {e15}, {m7}")
    em.emit(f"  {mf} = uitofp i32 {m} to float")
    em.emit(f"  {smag} = fmul fast float {mf}, {_f32_llvm_hex(1.0 / 512.0)}")
    em.emit(f"  {sneg} = fneg fast float {smag}")
    em.emit(f"  {hs} = icmp ne i32 {sb}, 0")
    em.emit(f"  {subv} = select i1 {hs}, float {sneg}, float {smag}")
    em.emit(f"  {ep} = add nuw i32 {e}, 120")
    em.emit(f"  {es} = shl i32 {ep}, 23")
    em.emit(f"  {ms} = shl i32 {m}, 20")
    em.emit(f"  {nb0} = or i32 {s31}, {es}")
    em.emit(f"  {nb} = or i32 {nb0}, {ms}")
    em.emit(f"  {nv} = bitcast i32 {nb} to float")
    em.emit(f"  {v0} = select i1 {issub}, float {subv}, float {nv}")
    em.emit(f"  {out} = select i1 {isnan}, float 0.000000e+00, float {v0}")
    return out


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
        peers: list[str] = []
        for ci, cvar in enumerate(cur):
            pv = em.ssa(f"{pfx}_s{st}_c{ci}")
            em.emit(f"  {pv} = call fast float @air.simd_shuffle_xor.f32(float {cvar}, i16 {mask}) #15")
            peers.append(pv)
        if combine_kind == "online_lse":
            cur = _emit_c1_lse_combine(em, cur[0], cur[1], peers[0], peers[1], f"{pfx}_s{st}")
        elif combine_kind == "welford":
            cur = _emit_c1_welford_combine(
                em, cur[0], cur[1], cur[2], peers[0], peers[1], peers[2], f"{pfx}_s{st}"
            )
        else:
            raise ValueError(f"Unsupported C1 butterfly combine_kind: {combine_kind!r}")
    return cur


# ---------------------------------------------------------------------------
# 5. Recursive Program Lowerers by Algebraic Class (C0, C1, C2)
# ---------------------------------------------------------------------------


def _find_nodes(fold: MonoidFoldNode) -> tuple[list[ContractNode], list[MapCoordNode]]:
    contracts = [nd for nd in fold.body if isinstance(nd, ContractNode)]
    maps = [nd for nd in fold.body if isinstance(nd, MapCoordNode)]
    return contracts, maps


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

    a_atom = cn.lhs.primary_atom
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else TensorAtom.BF16
    )
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    a_st = cn.lhs.layout.strides
    o_st = (
        prog.epilogue.out_type.layout.strides
        if prog.epilogue.out_type is not None
        else (M * N, N, 1)
    )
    sa_b, sa_m, sa_k = (
        a_st[-3] if len(a_st) >= 3 else M * K,
        a_st[-2] if len(a_st) >= 2 else K,
        a_st[-1],
    )
    so_b, so_m, so_n = (
        o_st[-3] if len(o_st) >= 3 else M * N,
        o_st[-2] if len(o_st) >= 2 else N,
        o_st[-1],
    )

    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", a_dty, "A")]
    dyn_args_l.extend(_codec_air_dyn_args(weight_micro, "W_"))
    dyn_args_l.append(("buf_w", o_dty, "O"))
    if plan.has_bias:
        dyn_args_l.append(("buf_r", "float", "BIAS"))
    if plan.has_residual:
        dyn_args_l.append(("buf_r", o_dty, "RES"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u3", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %m_idx = extractelement <3 x i32> %group, i64 0")
    em.emit("  %n_idx = extractelement <3 x i32> %group, i64 1")
    em.emit("  %b_idx = extractelement <3 x i32> %group, i64 2")

    m_ok = em.ssa("m_ok")
    n_ok = em.ssa("n_ok")
    b_ok = em.ssa("b_ok")
    mn_ok = em.ssa("mn_ok")
    all_ok = em.ssa("all_ok")
    em.emit(f"  {m_ok} = icmp ult i32 %m_idx, {M}")
    em.emit(f"  {n_ok} = icmp ult i32 %n_idx, {N}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {mn_ok} = and i1 {m_ok}, {n_ok}")
    em.emit(f"  {all_ok} = and i1 {mn_ok}, {b_ok}")
    do_elem = em.lbl("do_elem")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {all_ok}, label %{do_elem}, label %{ret_blk}")

    em.label(do_elem)
    a_base = em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab")
    w_row_blk_base = em.linear_offset_i64(
        [("%b_idx", N * n_blocks), ("%n_idx", n_blocks)], "wbb"
    )
    lane2 = em.ssa("lane2")
    lane2_1 = em.ssa("lane2_1")
    em.emit(f"  {lane2} = shl nuw i32 %lane, 1")
    em.emit(f"  {lane2_1} = or i32 {lane2}, 1")

    kb_hdr = em.lbl("kb_hdr")
    kb_body = em.lbl("kb_body")
    kb_done = em.lbl("kb_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{kb_hdr}")

    em.label(kb_hdr)
    kb_phi = em.ssa("kb")
    acc_phi = em.ssa("acc")
    kb_next = em.ssa("kbn")
    acc_next = em.ssa("accn")
    em.emit(f"  {kb_phi} = phi i32 [ 0, %{pred_blk} ], [ {kb_next}, %{kb_body} ]")
    em.emit(f"  {acc_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {acc_next}, %{kb_body} ]")
    kb_cond = em.ssa("kb_ok")
    em.emit(f"  {kb_cond} = icmp ult i32 {kb_phi}, {n_blocks}")
    em.emit(f"  br i1 {kb_cond}, label %{kb_body}, label %{kb_done}")

    em.label(kb_body)
    kb64 = em.ssa("kb64")
    blk_idx64 = em.ssa("blk64")
    em.emit(f"  {kb64} = zext i32 {kb_phi} to i64")
    em.emit(f"  {blk_idx64} = add nuw i64 {w_row_blk_base}, {kb64}")
    w_a, w_b = _splice_codec_air_decode_block(
        em, weight_micro, "W_", blk_idx64, kb64, em.ssa("wdec")[1:]
    )

    k_base = em.ssa("kbase")
    k0 = em.ssa("k0")
    k1 = em.ssa("k1")
    k0_64 = em.ssa("k0_64")
    k1_64 = em.ssa("k1_64")
    em.emit(f"  {k_base} = shl nuw i32 {kb_phi}, 6")
    em.emit(f"  {k0} = add nuw i32 {k_base}, {lane2}")
    em.emit(f"  {k1} = add nuw i32 {k_base}, {lane2_1}")
    em.emit(f"  {k0_64} = zext i32 {k0} to i64")
    em.emit(f"  {k1_64} = zext i32 {k1} to i64")
    if sa_k == 1:
        a0_off, a1_off = k0_64, k1_64
    else:
        a0_off = em.ssa("a0o")
        a1_off = em.ssa("a1o")
        em.emit(f"  {a0_off} = mul nuw i64 {k0_64}, {int(sa_k)}")
        em.emit(f"  {a1_off} = mul nuw i64 {k1_64}, {int(sa_k)}")
    a0_idx = em.ssa("a0i")
    a1_idx = em.ssa("a1i")
    em.emit(f"  {a0_idx} = add nuw i64 {a_base}, {a0_off}")
    em.emit(f"  {a1_idx} = add nuw i64 {a_base}, {a1_off}")
    a_a = em.load_elem_f32("%A", a0_idx, a_atom, "aa")
    a_b = em.load_elem_f32("%A", a1_idx, a_atom, "ab")

    p0 = em.ssa("p0")
    s0 = em.ssa("s0")
    p1 = em.ssa("p1")
    em.emit(f"  {p0} = fmul fast float {a_a}, {w_a}")
    em.emit(f"  {s0} = fadd fast float {acc_phi}, {p0}")
    em.emit(f"  {p1} = fmul fast float {a_b}, {w_b}")
    em.emit(f"  {acc_next} = fadd fast float {s0}, {p1}")
    em.emit(f"  {kb_next} = add nuw i32 {kb_phi}, 1")
    em.emit(f"  br label %{kb_hdr}")

    em.label(kb_done)
    val = em.ssa("dot_sum")
    em.emit(f"  {val} = call fast float @air.simd_sum.f32(float {acc_phi}) #15")
    for mi, mnode in enumerate(maps):
        val = _emit_map_coord_value_f32(em, mnode, val, f"mc{mi}")
    bias_idx = em.linear_offset_i64([("%n_idx", 1)], "bi") if plan.has_bias else None
    res_idx = (
        em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n_idx", so_n)], "ri")
        if plan.has_residual
        else None
    )
    val = _emit_fused_epilogue_f32(
        em,
        val,
        plan,
        bias_buf="%BIAS" if plan.has_bias else None,
        bias_idx64=bias_idx,
        bias_atom=TensorAtom.FP32,
        res_buf="%RES" if plan.has_residual else None,
        res_idx64=res_idx,
        res_atom=o_atom,
        pfx="ep",
    )

    is_l0 = em.ssa("isl0")
    st_blk = em.lbl("st0")
    em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
    em.emit(f"  br i1 {is_l0}, label %{st_blk}, label %{ret_blk}")

    em.label(st_blk)
    o_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n_idx", so_n)], "o0")
    em.store_elem_f32("%O", o_idx, val, o_atom, "sto")
    em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_c0_multi_stratum_contract_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower multi-stratum mixed-precision ``ContractNode`` (e.g. ``BF16 [0..K_hi) + NVFP4/INT8 [K_hi..K)``)
    accumulating ALL strata into ONE FP32 accumulator."""
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    strata = cn.rhs.domain.strata
    if not strata:
        raise ValueError(f"Multi-stratum ContractNode {cn.name!r} has empty rhs strata")

    a_atom = cn.lhs.primary_atom
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.BF16
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    a_st = cn.lhs.layout.strides
    o_st = prog.epilogue.out_type.layout.strides if prog.epilogue.out_type is not None else (M * N, N, 1)
    sa_b, sa_m, sa_k = (a_st[-3] if len(a_st) >= 3 else M * K, a_st[-2] if len(a_st) >= 2 else K, a_st[-1])
    so_b, so_m, so_n = (o_st[-3] if len(o_st) >= 3 else M * N, o_st[-2] if len(o_st) >= 2 else N, o_st[-1])
    a_off_elems = int(cn.lhs.layout.offset_bytes) // max(1, int(cn.lhs.layout.elem_bytes))
    o_off_elems = (
        int(prog.epilogue.out_type.layout.offset_bytes)
        // max(1, int(prog.epilogue.out_type.layout.elem_bytes))
        if prog.epilogue.out_type is not None
        else 0
    )

    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", a_dty, "A")]
    stratum_bufs: list[dict[str, Any]] = []
    for si, st in enumerate(strata):
        col_start = int(st.col_start)
        col_ext = int(st.col_extent)
        atom = st.atom
        sg = int(st.scale_group)
        info: dict[str, Any] = {
            "idx": si,
            "col_start": col_start,
            "col_ext": col_ext,
            "atom": atom,
            "scale_group": sg,
            "data_arg": "",
            "scale_arg": None,
            "n_groups": 0,
            "eff_sg": 0,
        }
        if atom in (TensorAtom.BF16, TensorAtom.FP32):
            _, s_dty, _ = _atom_llvm_ty(atom)
            nm = f"B_S{si}"
            dyn_args_l.append(("buf_r", s_dty, nm))
            info["data_arg"] = nm
        elif atom in (TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM):
            if (col_ext % 2) != 0:
                raise ValueError(f"Packed 4-bit stratum {si} requires even col_extent, got {col_ext}")
            dnm = f"B_S{si}_DATA"
            dyn_args_l.append(("buf_r", "u8", dnm))
            info["data_arg"] = dnm
            if sg != 0:
                eff_sg = col_ext if sg < 0 else sg
                n_groups = 1 if sg < 0 else (col_ext + eff_sg - 1) // eff_sg
                snm = f"B_S{si}_SCALE"
                dyn_args_l.append(("buf_r", "float", snm))
                info["scale_arg"] = snm
                info["n_groups"] = n_groups
                info["eff_sg"] = eff_sg
        elif atom in (TensorAtom.INT8_SYM, TensorAtom.FP8_E4M3):
            dnm = f"B_S{si}_DATA"
            dyn_args_l.append(("buf_r", "u8", dnm))
            info["data_arg"] = dnm
            if sg != 0:
                eff_sg = col_ext if sg < 0 else sg
                n_groups = 1 if sg < 0 else (col_ext + eff_sg - 1) // eff_sg
                snm = f"B_S{si}_SCALE"
                dyn_args_l.append(("buf_r", "float", snm))
                info["scale_arg"] = snm
                info["n_groups"] = n_groups
                info["eff_sg"] = eff_sg
        else:
            raise ValueError(f"Unsupported multi-stratum atom: {atom!r}")
        stratum_bufs.append(info)

    dyn_args_l.append(("buf_w", o_dty, "O"))
    if plan.has_bias:
        dyn_args_l.append(("buf_r", "float", "BIAS"))
    if plan.has_residual:
        dyn_args_l.append(("buf_r", o_dty, "RES"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u3", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %m_idx = extractelement <3 x i32> %group, i64 0")
    em.emit("  %n_blk = extractelement <3 x i32> %group, i64 1")
    em.emit("  %b_idx = extractelement <3 x i32> %group, i64 2")

    m_ok = em.ssa("m_ok")
    b_ok = em.ssa("b_ok")
    mb_ok = em.ssa("mb_ok")
    em.emit(f"  {m_ok} = icmp ult i32 %m_idx, {M}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {mb_ok} = and i1 {m_ok}, {b_ok}")
    do_row = em.lbl("do_row")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {mb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    a_base = em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab")
    if a_off_elems != 0:
        ab_adj = em.ssa("ab_off")
        em.emit(f"  {ab_adj} = add nuw i64 {a_base}, {a_off_elems}")
        a_base = ab_adj

    def _emit_a_load(k_i32: str, pfx: str) -> str:
        k64 = em.ssa(f"{pfx}_k64")
        em.emit(f"  {k64} = zext i32 {k_i32} to i64")
        if sa_k == 1:
            a_off = k64
        else:
            a_off = em.ssa(f"{pfx}_ao")
            em.emit(f"  {a_off} = mul nuw i64 {k64}, {int(sa_k)}")
        a_idx = em.ssa(f"{pfx}_ai")
        em.emit(f"  {a_idx} = add nuw i64 {a_base}, {a_off}")
        return em.load_elem_f32("%A", a_idx, a_atom, f"{pfx}_a")

    def _compute_one_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.ssa(f"{pfx}_nok")
        em.emit(f"  {n_ok} = icmp ult i32 {n_var}, {N}")
        do_c = em.lbl(f"{pfx}_do")
        mg_c = em.lbl(f"{pfx}_mg")
        skip_pred = em.cur_block
        em.emit(f"  br i1 {n_ok}, label %{do_c}, label %{mg_c}")

        em.label(do_c)
        acc_cur = "0.000000e+00"
        for info in stratum_bufs:
            si = info["idx"]
            col_start = info["col_start"]
            col_ext = info["col_ext"]
            atom = info["atom"]
            data_buf = f"%{info['data_arg']}"
            scale_arg = info["scale_arg"]
            n_groups = info["n_groups"]
            eff_sg = info["eff_sg"]
            spfx = f"{pfx}_s{si}"

            if col_ext <= 0:
                continue

            if atom in (TensorAtom.BF16, TensorAtom.FP32):
                b_base = em.linear_offset_i64([("%b_idx", N * col_ext), (n_var, col_ext)], f"{spfx}_bb")
                hdr = em.lbl(f"{spfx}_hdr")
                body = em.lbl(f"{spfx}_body")
                done = em.lbl(f"{spfx}_done")
                pred = em.cur_block
                em.emit(f"  br label %{hdr}")
                em.label(hdr)
                j_phi = em.ssa(f"{spfx}_j")
                a_phi = em.ssa(f"{spfx}_acc")
                j_nxt = em.ssa(f"{spfx}_jn")
                a_nxt = em.ssa(f"{spfx}_an")
                em.emit(f"  {j_phi} = phi i32 [ 0, %{pred} ], [ {j_nxt}, %{body} ]")
                em.emit(f"  {a_phi} = phi float [ {acc_cur}, %{pred} ], [ {a_nxt}, %{body} ]")
                cond = em.ssa(f"{spfx}_cnd")
                em.emit(f"  {cond} = icmp ult i32 {j_phi}, {col_ext}")
                em.emit(f"  br i1 {cond}, label %{body}, label %{done}")

                em.label(body)
                if col_start == 0:
                    k_var = j_phi
                else:
                    k_var = em.ssa(f"{spfx}_kg")
                    em.emit(f"  {k_var} = add nuw i32 {j_phi}, {col_start}")
                av = _emit_a_load(k_var, f"{spfx}_al")
                j64 = em.ssa(f"{spfx}_j64")
                b_idx = em.ssa(f"{spfx}_bi")
                em.emit(f"  {j64} = zext i32 {j_phi} to i64")
                em.emit(f"  {b_idx} = add nuw i64 {b_base}, {j64}")
                bv = em.load_elem_f32(data_buf, b_idx, atom, f"{spfx}_bl")
                prd = em.ssa(f"{spfx}_p")
                em.emit(f"  {prd} = fmul fast float {av}, {bv}")
                em.emit(f"  {a_nxt} = fadd fast float {a_phi}, {prd}")
                em.emit(f"  {j_nxt} = add nuw i32 {j_phi}, 1")
                em.emit(f"  br label %{hdr}")
                em.label(done)
                acc_cur = a_phi

            elif atom in (TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM):
                n_bytes = col_ext // 2
                d_base = em.linear_offset_i64([("%b_idx", N * n_bytes), (n_var, n_bytes)], f"{spfx}_db")
                s_base = (
                    em.linear_offset_i64([("%b_idx", N * n_groups), (n_var, n_groups)], f"{spfx}_sb")
                    if scale_arg is not None
                    else None
                )
                hdr = em.lbl(f"{spfx}_hdr")
                body = em.lbl(f"{spfx}_body")
                done = em.lbl(f"{spfx}_done")
                pred = em.cur_block
                em.emit(f"  br label %{hdr}")
                em.label(hdr)
                bi_phi = em.ssa(f"{spfx}_bi")
                a_phi = em.ssa(f"{spfx}_acc")
                bi_nxt = em.ssa(f"{spfx}_bin")
                a_nxt = em.ssa(f"{spfx}_an")
                em.emit(f"  {bi_phi} = phi i32 [ 0, %{pred} ], [ {bi_nxt}, %{body} ]")
                em.emit(f"  {a_phi} = phi float [ {acc_cur}, %{pred} ], [ {a_nxt}, %{body} ]")
                cond = em.ssa(f"{spfx}_cnd")
                em.emit(f"  {cond} = icmp ult i32 {bi_phi}, {n_bytes}")
                em.emit(f"  br i1 {cond}, label %{body}, label %{done}")

                em.label(body)
                bi64 = em.ssa(f"{spfx}_bi64")
                d_idx = em.ssa(f"{spfx}_di")
                d_ptr = em.ssa(f"{spfx}_dp")
                raw_b = em.ssa(f"{spfx}_rb")
                u32_b = em.ssa(f"{spfx}_u32")
                lo_nib = em.ssa(f"{spfx}_lo")
                hi_nib = em.ssa(f"{spfx}_hi")
                em.emit(f"  {bi64} = zext i32 {bi_phi} to i64")
                em.emit(f"  {d_idx} = add nuw i64 {d_base}, {bi64}")
                em.emit(f"  {d_ptr} = getelementptr inbounds i8, i8 addrspace(1)* {data_buf}, i64 {d_idx}")
                em.emit(f"  {raw_b} = load i8, i8 addrspace(1)* {d_ptr}, align 1")
                em.emit(f"  {u32_b} = zext i8 {raw_b} to i32")
                em.emit(f"  {lo_nib} = and i32 {u32_b}, 15")
                em.emit(f"  {hi_nib} = lshr i32 {u32_b}, 4")

                if atom == TensorAtom.NVFP4_E2M1:
                    w0 = _emit_e2m1_decode_f32(em, lo_nib, f"{spfx}_w0")
                    w1 = _emit_e2m1_decode_f32(em, hi_nib, f"{spfx}_w1")
                else:
                    sh0 = em.ssa(f"{spfx}_sh0")
                    sx0 = em.ssa(f"{spfx}_sx0")
                    w0 = em.ssa(f"{spfx}_w0")
                    sh1 = em.ssa(f"{spfx}_sh1")
                    sx1 = em.ssa(f"{spfx}_sx1")
                    w1 = em.ssa(f"{spfx}_w1")
                    em.emit(f"  {sh0} = shl i32 {lo_nib}, 28")
                    em.emit(f"  {sx0} = ashr i32 {sh0}, 28")
                    em.emit(f"  {w0} = sitofp i32 {sx0} to float")
                    em.emit(f"  {sh1} = shl i32 {hi_nib}, 28")
                    em.emit(f"  {sx1} = ashr i32 {sh1}, 28")
                    em.emit(f"  {w1} = sitofp i32 {sx1} to float")

                k_loc0 = em.ssa(f"{spfx}_kl0")
                em.emit(f"  {k_loc0} = shl nuw i32 {bi_phi}, 1")
                if scale_arg is not None and s_base is not None:
                    if n_groups == 1:
                        sc_idx = s_base
                    else:
                        g_i32 = em.ssa(f"{spfx}_g")
                        if (eff_sg & (eff_sg - 1)) == 0:
                            em.emit(f"  {g_i32} = lshr i32 {k_loc0}, {eff_sg.bit_length() - 1}")
                        else:
                            em.emit(f"  {g_i32} = udiv i32 {k_loc0}, {eff_sg}")
                        g64 = em.ssa(f"{spfx}_g64")
                        sc_idx = em.ssa(f"{spfx}_si")
                        em.emit(f"  {g64} = zext i32 {g_i32} to i64")
                        em.emit(f"  {sc_idx} = add nuw i64 {s_base}, {g64}")
                    sc_v = em.load_elem_f32(f"%{scale_arg}", sc_idx, TensorAtom.FP32, f"{spfx}_sc")
                    w0_s = em.ssa(f"{spfx}_w0s")
                    w1_s = em.ssa(f"{spfx}_w1s")
                    em.emit(f"  {w0_s} = fmul fast float {w0}, {sc_v}")
                    em.emit(f"  {w1_s} = fmul fast float {w1}, {sc_v}")
                    w0, w1 = w0_s, w1_s

                if col_start == 0:
                    kg0 = k_loc0
                else:
                    kg0 = em.ssa(f"{spfx}_kg0")
                    em.emit(f"  {kg0} = add nuw i32 {k_loc0}, {col_start}")
                kg1 = em.ssa(f"{spfx}_kg1")
                em.emit(f"  {kg1} = add nuw i32 {kg0}, 1")
                a0 = _emit_a_load(kg0, f"{spfx}_a0")
                a1 = _emit_a_load(kg1, f"{spfx}_a1")
                p0 = em.ssa(f"{spfx}_p0")
                p1 = em.ssa(f"{spfx}_p1")
                a_mid = em.ssa(f"{spfx}_am")
                em.emit(f"  {p0} = fmul fast float {a0}, {w0}")
                em.emit(f"  {p1} = fmul fast float {a1}, {w1}")
                em.emit(f"  {a_mid} = fadd fast float {a_phi}, {p0}")
                em.emit(f"  {a_nxt} = fadd fast float {a_mid}, {p1}")
                em.emit(f"  {bi_nxt} = add nuw i32 {bi_phi}, 1")
                em.emit(f"  br label %{hdr}")
                em.label(done)
                acc_cur = a_phi

            elif atom in (TensorAtom.INT8_SYM, TensorAtom.FP8_E4M3):
                d_base = em.linear_offset_i64([("%b_idx", N * col_ext), (n_var, col_ext)], f"{spfx}_db")
                s_base = (
                    em.linear_offset_i64([("%b_idx", N * n_groups), (n_var, n_groups)], f"{spfx}_sb")
                    if scale_arg is not None
                    else None
                )
                hdr = em.lbl(f"{spfx}_hdr")
                body = em.lbl(f"{spfx}_body")
                done = em.lbl(f"{spfx}_done")
                pred = em.cur_block
                em.emit(f"  br label %{hdr}")
                em.label(hdr)
                j_phi = em.ssa(f"{spfx}_j")
                a_phi = em.ssa(f"{spfx}_acc")
                j_nxt = em.ssa(f"{spfx}_jn")
                a_nxt = em.ssa(f"{spfx}_an")
                em.emit(f"  {j_phi} = phi i32 [ 0, %{pred} ], [ {j_nxt}, %{body} ]")
                em.emit(f"  {a_phi} = phi float [ {acc_cur}, %{pred} ], [ {a_nxt}, %{body} ]")
                cond = em.ssa(f"{spfx}_cnd")
                em.emit(f"  {cond} = icmp ult i32 {j_phi}, {col_ext}")
                em.emit(f"  br i1 {cond}, label %{body}, label %{done}")

                em.label(body)
                j64 = em.ssa(f"{spfx}_j64")
                d_idx = em.ssa(f"{spfx}_di")
                d_ptr = em.ssa(f"{spfx}_dp")
                raw_b = em.ssa(f"{spfx}_rb")
                em.emit(f"  {j64} = zext i32 {j_phi} to i64")
                em.emit(f"  {d_idx} = add nuw i64 {d_base}, {j64}")
                em.emit(f"  {d_ptr} = getelementptr inbounds i8, i8 addrspace(1)* {data_buf}, i64 {d_idx}")
                em.emit(f"  {raw_b} = load i8, i8 addrspace(1)* {d_ptr}, align 1")
                if atom == TensorAtom.INT8_SYM:
                    wv = em.ssa(f"{spfx}_wv")
                    em.emit(f"  {wv} = sitofp i8 {raw_b} to float")
                else:
                    u32_b = em.ssa(f"{spfx}_u32")
                    em.emit(f"  {u32_b} = zext i8 {raw_b} to i32")
                    wv = _emit_e4m3_decode_f32(em, u32_b, f"{spfx}_fp8")
                if scale_arg is not None and s_base is not None:
                    if n_groups == 1:
                        sc_idx = s_base
                    else:
                        g_i32 = em.ssa(f"{spfx}_g")
                        if (eff_sg & (eff_sg - 1)) == 0:
                            em.emit(f"  {g_i32} = lshr i32 {j_phi}, {eff_sg.bit_length() - 1}")
                        else:
                            em.emit(f"  {g_i32} = udiv i32 {j_phi}, {eff_sg}")
                        g64 = em.ssa(f"{spfx}_g64")
                        sc_idx = em.ssa(f"{spfx}_si")
                        em.emit(f"  {g64} = zext i32 {g_i32} to i64")
                        em.emit(f"  {sc_idx} = add nuw i64 {s_base}, {g64}")
                    sc_v = em.load_elem_f32(f"%{scale_arg}", sc_idx, TensorAtom.FP32, f"{spfx}_sc")
                    wvs = em.ssa(f"{spfx}_wvs")
                    em.emit(f"  {wvs} = fmul fast float {wv}, {sc_v}")
                    wv = wvs
                if col_start == 0:
                    k_var = j_phi
                else:
                    k_var = em.ssa(f"{spfx}_kg")
                    em.emit(f"  {k_var} = add nuw i32 {j_phi}, {col_start}")
                av = _emit_a_load(k_var, f"{spfx}_al")
                prd = em.ssa(f"{spfx}_p")
                em.emit(f"  {prd} = fmul fast float {av}, {wv}")
                em.emit(f"  {a_nxt} = fadd fast float {a_phi}, {prd}")
                em.emit(f"  {j_nxt} = add nuw i32 {j_phi}, 1")
                em.emit(f"  br label %{hdr}")
                em.label(done)
                acc_cur = a_phi

        val = acc_cur
        for mi, mnode in enumerate(maps):
            val = _emit_map_coord_value_f32(em, mnode, val, f"{pfx}_mc{mi}")
        bias_idx = em.linear_offset_i64([(n_var, 1)], f"{pfx}_bi") if plan.has_bias else None
        res_idx = (
            em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (n_var, so_n)], f"{pfx}_ri")
            if plan.has_residual
            else None
        )
        val = _emit_fused_epilogue_f32(
            em, val, plan,
            bias_buf="%BIAS" if plan.has_bias else None,
            bias_idx64=bias_idx,
            bias_atom=TensorAtom.FP32,
            res_buf="%RES" if plan.has_residual else None,
            res_idx64=res_idx,
            res_atom=o_atom,
            pfx=f"{pfx}_ep",
        )
        done_pred = em.cur_block
        em.emit(f"  br label %{mg_c}")

        em.label(mg_c)
        v_phi = em.ssa(f"{pfx}_v")
        em.emit(f"  {v_phi} = phi float [ 0.000000e+00, %{skip_pred} ], [ {val}, %{done_pred} ]")
        return v_phi, n_ok

    def _emit_o_store(n_var: str, val_f32: str, pfx: str) -> None:
        o_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (n_var, so_n)], f"{pfx}_oi")
        if o_off_elems != 0:
            o_adj = em.ssa(f"{pfx}_oa")
            em.emit(f"  {o_adj} = add nuw i64 {o_idx}, {o_off_elems}")
            o_idx = o_adj
        em.store_elem_f32("%O", o_idx, val_f32, o_atom, f"{pfx}_st")

    if plan.emit_fwht64:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %n_base = shl nuw i32 %n_blk, 6")
        em.emit("  %n0 = add nuw i32 %n_base, %lane2")
        em.emit("  %n1 = or i32 %n0, 1")
        v0, ok0 = _compute_one_col("%n0", "c0")
        v1, ok1 = _compute_one_col("%n1", "c1")
        fwht_ir, z0, z1 = _emit_fwht64_ssa(v0, v1, "%lane", "fwht", apply_sign=True)
        em.emit_block(fwht_ir)
        st0 = em.lbl("st0")
        chk1 = em.lbl("chk1")
        st1 = em.lbl("st1")
        em.emit(f"  br i1 {ok0}, label %{st0}, label %{chk1}")
        em.label(st0)
        _emit_o_store("%n0", z0, "s0")
        em.emit(f"  br label %{chk1}")
        em.label(chk1)
        em.emit(f"  br i1 {ok1}, label %{st1}, label %{ret_blk}")
        em.label(st1)
        _emit_o_store("%n1", z1, "s1")
        em.emit(f"  br label %{ret_blk}")
    else:
        em.emit("  %n_base = shl nuw i32 %n_blk, 5")
        em.emit("  %n_idx = add nuw i32 %n_base, %lane")
        v0, ok0 = _compute_one_col("%n_idx", "c0")
        st0 = em.lbl("st0")
        em.emit(f"  br i1 {ok0}, label %{st0}, label %{ret_blk}")
        em.label(st0)
        _emit_o_store("%n_idx", v0, "s0")
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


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

    a_atom = cn.lhs.primary_atom
    b_atom = cn.rhs.primary_atom
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.BF16
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, b_dty, _ = _atom_llvm_ty(b_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    a_st = cn.lhs.layout.strides
    b_st = cn.rhs.layout.strides
    o_st = prog.epilogue.out_type.layout.strides if prog.epilogue.out_type is not None else (M * N, N, 1)
    # Normalize to 3-tuple (batch_stride, row/col_stride, k_stride)
    sa_b, sa_m, sa_k = (a_st[-3] if len(a_st) >= 3 else M * K, a_st[-2] if len(a_st) >= 2 else K, a_st[-1])
    sb_b, sb_n, sb_k = (b_st[-3] if len(b_st) >= 3 else N * K, b_st[-2] if len(b_st) >= 2 else K, b_st[-1])
    so_b, so_m, so_n = (o_st[-3] if len(o_st) >= 3 else M * N, o_st[-2] if len(o_st) >= 2 else N, o_st[-1])
    a_off_elems = int(cn.lhs.layout.offset_bytes) // max(1, int(cn.lhs.layout.elem_bytes))
    b_off_elems = int(cn.rhs.layout.offset_bytes) // max(1, int(cn.rhs.layout.elem_bytes))
    o_off_elems = (
        int(prog.epilogue.out_type.layout.offset_bytes)
        // max(1, int(prog.epilogue.out_type.layout.elem_bytes))
        if prog.epilogue.out_type is not None
        else 0
    )

    dyn_args_l: list[tuple[str, str, str]] = [
        ("buf_r", a_dty, "A"),
        ("buf_r", b_dty, "B"),
        ("buf_w", o_dty, "O"),
    ]
    if plan.has_bias:
        dyn_args_l.append(("buf_r", "float", "BIAS"))
    if plan.has_residual:
        dyn_args_l.append(("buf_r", o_dty, "RES"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u3", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %m_idx = extractelement <3 x i32> %group, i64 0")
    em.emit("  %n_blk = extractelement <3 x i32> %group, i64 1")
    em.emit("  %b_idx = extractelement <3 x i32> %group, i64 2")

    m_ok = em.ssa("m_ok")
    b_ok = em.ssa("b_ok")
    mb_ok = em.ssa("mb_ok")
    em.emit(f"  {m_ok} = icmp ult i32 %m_idx, {M}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {mb_ok} = and i1 {m_ok}, {b_ok}")
    do_row = em.lbl("do_row")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {mb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    a_base = em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab")
    if a_off_elems != 0:
        ab_adj = em.ssa("ab_off")
        em.emit(f"  {ab_adj} = add nuw i64 {a_base}, {a_off_elems}")
        a_base = ab_adj

    def _compute_one_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.ssa(f"{pfx}_nok")
        em.emit(f"  {n_ok} = icmp ult i32 {n_var}, {N}")
        do_c = em.lbl(f"{pfx}_do")
        mg_c = em.lbl(f"{pfx}_mg")
        skip_pred = em.cur_block
        em.emit(f"  br i1 {n_ok}, label %{do_c}, label %{mg_c}")

        em.label(do_c)
        b_base = em.linear_offset_i64([("%b_idx", sb_b), (n_var, sb_n)], f"{pfx}_bb")
        if b_off_elems != 0:
            bb_adj = em.ssa(f"{pfx}_bbo")
            em.emit(f"  {bb_adj} = add nuw i64 {b_base}, {b_off_elems}")
            b_base = bb_adj
        val = _emit_contract_dot_f32(
            em, "%A", a_base, sa_k, a_atom, "%B", b_base, sb_k, b_atom, K,
            cooperative_simd=False, pfx=f"{pfx}_dot",
        )
        for mi, mnode in enumerate(maps):
            val = _emit_map_coord_value_f32(em, mnode, val, f"{pfx}_mc{mi}")
        bias_idx = em.linear_offset_i64([(n_var, 1)], f"{pfx}_bi") if plan.has_bias else None
        res_idx = (
            em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (n_var, so_n)], f"{pfx}_ri")
            if plan.has_residual
            else None
        )
        val = _emit_fused_epilogue_f32(
            em, val, plan,
            bias_buf="%BIAS" if plan.has_bias else None,
            bias_idx64=bias_idx,
            bias_atom=TensorAtom.FP32,
            res_buf="%RES" if plan.has_residual else None,
            res_idx64=res_idx,
            res_atom=o_atom,
            pfx=f"{pfx}_ep",
        )
        done_pred = em.cur_block
        em.emit(f"  br label %{mg_c}")

        em.label(mg_c)
        v_phi = em.ssa(f"{pfx}_v")
        em.emit(f"  {v_phi} = phi float [ 0.000000e+00, %{skip_pred} ], [ {val}, %{done_pred} ]")
        return v_phi, n_ok

    if plan.emit_fwht64:
        # 1 SIMD-group (32 lanes) handles 64 consecutive columns (2*lane, 2*lane+1) -> in-register FWHT64
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %n_base = shl nuw i32 %n_blk, 6")
        em.emit("  %n0 = add nuw i32 %n_base, %lane2")
        em.emit("  %n1 = or i32 %n0, 1")
        v0, ok0 = _compute_one_col("%n0", "c0")
        v1, ok1 = _compute_one_col("%n1", "c1")
        fwht_ir, z0, z1 = _emit_fwht64_ssa(v0, v1, "%lane", "fwht", apply_sign=True)
        em.emit_block(fwht_ir)
        st0 = em.lbl("st0")
        chk1 = em.lbl("chk1")
        st1 = em.lbl("st1")
        em.emit(f"  br i1 {ok0}, label %{st0}, label %{chk1}")
        em.label(st0)
        o0_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n0", so_n)], "o0")
        if o_off_elems != 0:
            o0_adj = em.ssa("o0_off")
            em.emit(f"  {o0_adj} = add nuw i64 {o0_idx}, {o_off_elems}")
            o0_idx = o0_adj
        em.store_elem_f32("%O", o0_idx, z0, o_atom, "s0")
        em.emit(f"  br label %{chk1}")
        em.label(chk1)
        em.emit(f"  br i1 {ok1}, label %{st1}, label %{ret_blk}")
        em.label(st1)
        o1_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n1", so_n)], "o1")
        if o_off_elems != 0:
            o1_adj = em.ssa("o1_off")
            em.emit(f"  {o1_adj} = add nuw i64 {o1_idx}, {o_off_elems}")
            o1_idx = o1_adj
        em.store_elem_f32("%O", o1_idx, z1, o_atom, "s1")
        em.emit(f"  br label %{ret_blk}")
    else:
        # 1 SIMD-group (32 lanes) handles 32 consecutive columns (n_blk*32 + lane)
        em.emit("  %n_base = shl nuw i32 %n_blk, 5")
        em.emit("  %n_idx = add nuw i32 %n_base, %lane")
        v0, ok0 = _compute_one_col("%n_idx", "c0")
        st0 = em.lbl("st0")
        em.emit(f"  br i1 {ok0}, label %{st0}, label %{ret_blk}")
        em.label(st0)
        o_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n_idx", so_n)], "o0")
        if o_off_elems != 0:
            o_adj = em.ssa("o0_off")
            em.emit(f"  {o_adj} = add nuw i64 {o_idx}, {o_off_elems}")
            o_idx = o_adj
        em.store_elem_f32("%O", o_idx, v0, o_atom, "s0")
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_c1_row_reduce_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Unified parameterized ``ALG_C1_LIFTED`` row reducer for ``online_lse`` and ``welford``."""
    combine_kind = prog.monoid.combine_kind
    contracts, maps = _find_nodes(prog.fold)
    has_contract = bool(contracts)

    B = int(prog.batch)
    M = int(prog.m)
    dom_n = int(prog.fold.domain_extent)
    meta = dict(prog.metadata)

    em = _AirFuncEmitter(kernel_name)

    if combine_kind == "online_lse":
        if has_contract:
            cn = contracts[0]
            h_atom = cn.lhs.primary_atom
            w_atom = cn.rhs.primary_atom
            D = int(cn.k)
            _, h_dty, _ = _atom_llvm_ty(h_atom)
            _, w_dty, _ = _atom_llvm_ty(w_atom)
            dyn_args: tuple[tuple[str, str, str], ...] = (
                ("buf_r", h_dty, "H"),
                ("buf_r", w_dty, "W"),
                ("buf_w", "float", "LSE"),
                ("lane", "", "lane"),
                ("group_u2", "", "group"),
            )
        else:
            x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
            _, x_dty, _ = _atom_llvm_ty(x_atom)
            dyn_args = (
                ("buf_r", x_dty, "X"),
                ("buf_w", "float", "LSE"),
                ("lane", "", "lane"),
                ("group_u2", "", "group"),
            )
    elif combine_kind == "welford":
        x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
        o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else x_atom
        _, x_dty, _ = _atom_llvm_ty(x_atom)
        _, o_dty, _ = _atom_llvm_ty(o_atom)
        dyn_args = (
            ("buf_r", x_dty, "X"),
            ("buf_w", o_dty, "Y"),
            ("buf_w", "float", "MEAN"),
            ("buf_w", "float", "VAR"),
            ("lane", "", "lane"),
            ("group_u2", "", "group"),
        )
    else:
        raise ValueError(f"Unsupported C1 row-reduce combine_kind: {combine_kind!r}")

    em.emit("  %m_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    m_ok = em.ssa("m_ok")
    b_ok = em.ssa("b_ok")
    mb_ok = em.ssa("mb_ok")
    em.emit(f"  {m_ok} = icmp ult i32 %m_idx, {M}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {mb_ok} = and i1 {m_ok}, {b_ok}")
    do_row = em.lbl("do_row")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {mb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")
    if combine_kind == "online_lse" and has_contract:
        cn = contracts[0]
        h_atom = cn.lhs.primary_atom
        w_atom = cn.rhs.primary_atom
        D = int(cn.k)
        h_base = em.linear_offset_i64([("%b_idx", M * D), ("%m_idx", D)], "hb")
    else:
        x_base = em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")

    # Strided per-lane sequential fold over domain [0, dom_n)
    loop_hdr = em.lbl("c1_hdr")
    loop_body = em.lbl("c1_body")
    loop_done = em.lbl("c1_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{loop_hdr}")

    em.label(loop_hdr)
    j_phi = em.ssa("j")
    j_next = em.ssa("jn")
    if combine_kind == "online_lse":
        m_phi = em.ssa("m_acc")
        l_phi = em.ssa("l_acc")
        m_nxt = em.ssa("m_upd")
        l_nxt = em.ssa("l_upd")
        em.emit(f"  {j_phi} = phi i32 [ %lane, %{pred_blk} ], [ {j_next}, %{loop_body}_latch ]")
        em.emit(f"  {m_phi} = phi float [ {_NEG_SENTINEL_F32}, %{pred_blk} ], [ {m_nxt}, %{loop_body}_latch ]")
        em.emit(f"  {l_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {l_nxt}, %{loop_body}_latch ]")
    else:
        c_phi = em.ssa("c_acc")
        mu_phi = em.ssa("mu_acc")
        m2_phi = em.ssa("m2_acc")
        c_nxt = em.ssa("c_upd")
        mu_nxt = em.ssa("mu_upd")
        m2_nxt = em.ssa("m2_upd")
        em.emit(f"  {j_phi} = phi i32 [ %lane, %{pred_blk} ], [ {j_next}, %{loop_body}_latch ]")
        em.emit(f"  {c_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {c_nxt}, %{loop_body}_latch ]")
        em.emit(f"  {mu_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {mu_nxt}, %{loop_body}_latch ]")
        em.emit(f"  {m2_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {m2_nxt}, %{loop_body}_latch ]")

    j_in = em.ssa("j_in")
    em.emit(f"  {j_in} = icmp ult i32 {j_phi}, {dom_n}")
    em.emit(f"  br i1 {j_in}, label %{loop_body}, label %{loop_done}")

    em.label(loop_body)
    # Leaf element computation: recursive over ContractNode + MapCoordNode in fold.body
    if combine_kind == "online_lse" and has_contract:
        cn = contracts[0]
        h_atom = cn.lhs.primary_atom
        w_atom = cn.rhs.primary_atom
        D = int(cn.k)
        w_base = em.linear_offset_i64([(j_phi, D)], "wb")
        elem = _emit_contract_dot_f32(
            em, "%H", h_base, 1, h_atom, "%W", w_base, 1, w_atom, D,
            cooperative_simd=False, pfx="lse_dot",
        )
    else:
        x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
        j64 = em.ssa("j64")
        em.emit(f"  {j64} = zext i32 {j_phi} to i64")
        x_idx = em.ssa("xi")
        em.emit(f"  {x_idx} = add nuw i64 {x_base}, {j64}")
        elem = em.load_elem_f32("%X", x_idx, x_atom, "x")

    guard_ok = "true"
    for mi, mnode in enumerate(maps):
        g_i = _emit_affine_guard_i1(em, mnode.guard, "%m_idx", j_phi, f"mg{mi}")
        if g_i != "true":
            if guard_ok == "true":
                guard_ok = g_i
            else:
                comb_g = em.ssa(f"gand{mi}")
                em.emit(f"  {comb_g} = and i1 {guard_ok}, {g_i}")
                guard_ok = comb_g
        if mnode.expr_kind in ("softcap", "score_mod", "act"):
            elem = _emit_map_coord_value_f32(em, mnode, elem, f"mc{mi}")

    if combine_kind == "online_lse":
        # Safe -inf / empty-partition detection via integer bit-pattern + finite threshold
        xbits = em.ssa("xbits")
        is_ninf = em.ssa("isninf")
        is_tiny = em.ssa("istiny")
        is_dead = em.ssa("isdead")
        valid_e = em.ssa("eval")
        em.emit(f"  {xbits} = bitcast float {elem} to i32")
        em.emit(f"  {is_ninf} = icmp eq i32 {xbits}, {_NEG_INF_I32_BITS}")
        em.emit(f"  {is_tiny} = fcmp ole float {elem}, {_NEG_EMPTY_THRESH_F32}")
        em.emit(f"  {is_dead} = or i1 {is_ninf}, {is_tiny}")
        if guard_ok == "true":
            em.emit(f"  {valid_e} = xor i1 {is_dead}, true")
        else:
            not_dead = em.ssa("ndead")
            em.emit(f"  {not_dead} = xor i1 {is_dead}, true")
            em.emit(f"  {valid_e} = and i1 {not_dead}, {guard_ok}")
        leaf_m = em.ssa("lm")
        leaf_l = em.ssa("ll")
        em.emit(f"  {leaf_m} = select i1 {valid_e}, float {elem}, float {_NEG_SENTINEL_F32}")
        em.emit(f"  {leaf_l} = select i1 {valid_e}, float 1.000000e+00, float 0.000000e+00")
        nm, nl = _emit_c1_lse_combine(em, m_phi, l_phi, leaf_m, leaf_l, "lse_step")
        em.emit(f"  br label %{loop_body}_latch")
        em.label(f"{loop_body}_latch")
        em.emit(f"  {m_nxt} = fadd fast float {nm}, 0.000000e+00")
        em.emit(f"  {l_nxt} = fadd fast float {nl}, 0.000000e+00")
    else:
        if guard_ok == "true":
            leaf_c = "1.000000e+00"
            leaf_mu = elem
        else:
            leaf_c = em.ssa("lc")
            leaf_mu = em.ssa("lmu")
            em.emit(f"  {leaf_c} = select i1 {guard_ok}, float 1.000000e+00, float 0.000000e+00")
            em.emit(f"  {leaf_mu} = select i1 {guard_ok}, float {elem}, float 0.000000e+00")
        nc, nmu, nm2 = _emit_c1_welford_combine(
            em, c_phi, mu_phi, m2_phi, leaf_c, leaf_mu, "0.000000e+00", "wlf_step"
        )
        em.emit(f"  br label %{loop_body}_latch")
        em.label(f"{loop_body}_latch")
        em.emit(f"  {c_nxt} = fadd fast float {nc}, 0.000000e+00")
        em.emit(f"  {mu_nxt} = fadd fast float {nmu}, 0.000000e+00")
        em.emit(f"  {m2_nxt} = fadd fast float {nm2}, 0.000000e+00")

    em.emit(f"  {j_next} = add nuw i32 {j_phi}, 32")
    em.emit(f"  br label %{loop_hdr}")

    em.label(loop_done)
    if combine_kind == "online_lse":
        fin_m, fin_l = _emit_c1_simd_butterfly_reduce(em, "online_lse", (m_phi, l_phi), "lse_bf")
        is_l0 = em.ssa("isl0")
        st_blk = em.lbl("st_lse")
        em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
        em.emit(f"  br i1 {is_l0}, label %{st_blk}, label %{ret_blk}")

        em.label(st_blk)
        has_any = em.ssa("has_any")
        l_safe = em.ssa("lsafe")
        log_l = em.ssa("logl")
        lse_fin = em.ssa("lse_fin")
        ninf_f = em.ssa("ninff")
        lse_out = em.ssa("lse_out")
        em.emit(f"  {has_any} = fcmp ogt float {fin_l}, 0.000000e+00")
        em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {fin_l}, float {_f32_llvm_hex(1e-30)}) #11")
        em.emit(f"  {log_l} = call fast float @air.fast_log.f32(float {l_safe}) #11")
        em.emit(f"  {lse_fin} = fadd fast float {fin_m}, {log_l}")
        em.emit(f"  {ninf_f} = bitcast i32 {_NEG_INF_I32_BITS} to float")
        em.emit(f"  {lse_out} = select i1 {has_any}, float {lse_fin}, float {ninf_f}")
        em.store_elem_f32("%LSE", row_flat, lse_out, TensorAtom.FP32, "stlse")
        em.emit(f"  br label %{ret_blk}")
    else:
        fin_c, fin_mu, fin_m2 = _emit_c1_simd_butterfly_reduce(
            em, "welford", (c_phi, mu_phi, m2_phi), "wlf_bf"
        )
        c_safe = em.ssa("csafe")
        var_f = em.ssa("var")
        eps = float(meta.get("eps", dict(prog.epilogue.params).get("eps", 1e-5)))
        var_eps = em.ssa("veps")
        inv_std = em.ssa("istd")
        em.emit(f"  {c_safe} = call fast float @air.fast_fmax.f32(float {fin_c}, float 1.000000e+00) #11")
        em.emit(f"  {var_f} = fdiv fast float {fin_m2}, {c_safe}")
        em.emit(f"  {var_eps} = fadd fast float {var_f}, {_f32_llvm_hex(eps)}")
        em.emit(f"  {inv_std} = call fast float @air.fast_rsqrt.f32(float {var_eps}) #11")

        is_l0 = em.ssa("isl0")
        st_mv = em.lbl("st_mv")
        norm_pre = em.lbl("norm_pre")
        em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
        em.emit(f"  br i1 {is_l0}, label %{st_mv}, label %{norm_pre}")
        em.label(st_mv)
        em.store_elem_f32("%MEAN", row_flat, fin_mu, TensorAtom.FP32, "stmu")
        em.store_elem_f32("%VAR", row_flat, var_f, TensorAtom.FP32, "stvr")
        em.emit(f"  br label %{norm_pre}")

        # Pass 2: write normalized row Y = (X - mean) * rsqrt(var + eps)
        em.label(norm_pre)
        x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
        o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else x_atom
        p2_hdr = em.lbl("p2_hdr")
        p2_body = em.lbl("p2_body")
        p2_pred = em.cur_block
        em.emit(f"  br label %{p2_hdr}")
        em.label(p2_hdr)
        k2 = em.ssa("k2")
        k2_n = em.ssa("k2n")
        em.emit(f"  {k2} = phi i32 [ %lane, %{p2_pred} ], [ {k2_n}, %{p2_body} ]")
        k2_ok = em.ssa("k2ok")
        em.emit(f"  {k2_ok} = icmp ult i32 {k2}, {dom_n}")
        em.emit(f"  br i1 {k2_ok}, label %{p2_body}, label %{ret_blk}")

        em.label(p2_body)
        k2_64 = em.ssa("k2_64")
        em.emit(f"  {k2_64} = zext i32 {k2} to i64")
        xi2 = em.ssa("xi2")
        em.emit(f"  {xi2} = add nuw i64 {x_base}, {k2_64}")
        xv2 = em.load_elem_f32("%X", xi2, x_atom, "x2")
        cent = em.ssa("cent")
        normv = em.ssa("normv")
        em.emit(f"  {cent} = fsub fast float {xv2}, {fin_mu}")
        em.emit(f"  {normv} = fmul fast float {cent}, {inv_std}")
        normv = _emit_fused_epilogue_f32(em, normv, plan, pfx="wep")
        em.store_elem_f32("%Y", xi2, normv, o_atom, "sty")
        em.emit(f"  {k2_n} = add nuw i32 {k2}, 32")
        em.emit(f"  br label %{p2_hdr}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_c1_online_softmax_codec_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
    kv_micro: CodecMicroProgram,
) -> tuple[AirKernelSpec, str]:
    """Lower ``ALG_C1_LIFTED`` ``online_softmax`` with spliced ``CodecMicroIR`` K/V decode."""
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"online_softmax program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None

    B = int(prog.batch)
    Q_len = int(qk_node.m)
    KV_len = int(qk_node.n)
    D_k = int(qk_node.k)
    D_v = int(pv_node.n)
    if D_k <= 0 or (D_k % 64) != 0 or D_v <= 0 or (D_v % 64) != 0:
        raise ValueError(
            f"Codec-fused online_softmax requires D_k and D_v multiples of 64, got D_k={D_k}, D_v={D_v}"
        )
    dk_blocks = D_k // 64
    dv_blocks = D_v // 64
    save_lse = bool(
        dict(prog.epilogue.params).get("save_lse", dict(prog.metadata).get("save_lse", False))
    )

    q_atom = qk_node.lhs.primary_atom
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else TensorAtom.BF16
    )
    _, q_dty, _ = _atom_llvm_ty(q_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", q_dty, "Q")]
    dyn_args_l.extend(_codec_air_dyn_args(kv_micro, "K_"))
    dyn_args_l.extend(_codec_air_dyn_args(kv_micro, "V_"))
    dyn_args_l.append(("buf_w", o_dty, "O"))
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %q_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    q_ok = em.ssa("q_ok")
    b_ok = em.ssa("b_ok")
    qb_ok = em.ssa("qb_ok")
    em.emit(f"  {q_ok} = icmp ult i32 %q_idx, {Q_len}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {qb_ok} = and i1 {q_ok}, {b_ok}")
    do_row = em.lbl("do_q")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {qb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    q_base = em.linear_offset_i64([("%b_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    k_b_blk_base = em.linear_offset_i64([("%b_idx", KV_len * dk_blocks)], "kbb")
    v_b_blk_base = em.linear_offset_i64([("%b_idx", KV_len * dv_blocks)], "vbb")
    o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")
    lane2 = em.ssa("lane2")
    lane2_1 = em.ssa("lane2_1")
    em.emit(f"  {lane2} = shl nuw i32 %lane, 1")
    em.emit(f"  {lane2_1} = or i32 {lane2}, 1")

    o_slots_a: list[str] = []
    o_slots_b: list[str] = []
    for vb in range(dv_blocks):
        ala = em.ssa(f"oa_reg_{vb}")
        alb = em.ssa(f"ob_reg_{vb}")
        em.emit(f"  {ala} = alloca float, align 4")
        em.emit(f"  {alb} = alloca float, align 4")
        em.emit(f"  store float 0.000000e+00, float* {ala}, align 4")
        em.emit(f"  store float 0.000000e+00, float* {alb}, align 4")
        o_slots_a.append(ala)
        o_slots_b.append(alb)

    kv_hdr = em.lbl("kv_hdr")
    kv_chk = em.lbl("kv_chk")
    kv_body = em.lbl("kv_body")
    kv_latch = em.lbl("kv_latch")
    kv_done = em.lbl("kv_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{kv_hdr}")

    em.label(kv_hdr)
    k_phi = em.ssa("k_idx")
    m_phi = em.ssa("m_cur")
    l_phi = em.ssa("l_cur")
    k_next = em.ssa("k_next")
    m_latch = em.ssa("m_lat")
    l_latch = em.ssa("l_lat")
    em.emit(f"  {k_phi} = phi i32 [ 0, %{pred_blk} ], [ {k_next}, %{kv_latch} ]")
    em.emit(f"  {m_phi} = phi float [ {_NEG_SENTINEL_F32}, %{pred_blk} ], [ {m_latch}, %{kv_latch} ]")
    em.emit(f"  {l_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {l_latch}, %{kv_latch} ]")
    k_in = em.ssa("k_in")
    em.emit(f"  {k_in} = icmp ult i32 {k_phi}, {KV_len}")
    em.emit(f"  br i1 {k_in}, label %{kv_chk}, label %{kv_done}")

    em.label(kv_chk)
    guard_ok = (
        _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "attn_g")
        if score_map is not None
        else "true"
    )
    chk_pred = em.cur_block
    if guard_ok == "true":
        em.emit(f"  br label %{kv_body}")
    else:
        em.emit(f"  br i1 {guard_ok}, label %{kv_body}, label %{kv_latch}")

    em.label(kv_body)
    # 1) QK dot product decoding K via CodecMicroIR
    k_row_blk_off = em.linear_offset_i64([(k_phi, dk_blocks)], "krb")
    k_row_blk_base = em.ssa("krbb")
    em.emit(f"  {k_row_blk_base} = add nuw i64 {k_b_blk_base}, {k_row_blk_off}")
    dot_acc = "0.000000e+00"
    for kb in range(dk_blocks):
        if kb == 0:
            k_blk64 = k_row_blk_base
        else:
            k_blk64 = em.ssa(f"kblk_{kb}")
            em.emit(f"  {k_blk64} = add nuw i64 {k_row_blk_base}, {kb}")
        k_a, k_b = _splice_codec_air_decode_block(
            em, kv_micro, "K_", k_blk64, str(kb), em.ssa(f"kdec{kb}")[1:]
        )
        d0 = em.ssa(f"kd0_{kb}")
        d1 = em.ssa(f"kd1_{kb}")
        d0_64 = em.ssa(f"kd0_64_{kb}")
        d1_64 = em.ssa(f"kd1_64_{kb}")
        q0_idx = em.ssa(f"qi0_{kb}")
        q1_idx = em.ssa(f"qi1_{kb}")
        if kb == 0:
            d0, d1 = lane2, lane2_1
        else:
            em.emit(f"  {d0} = add nuw i32 {lane2}, {kb * 64}")
            em.emit(f"  {d1} = add nuw i32 {lane2_1}, {kb * 64}")
        em.emit(f"  {d0_64} = zext i32 {d0} to i64")
        em.emit(f"  {d1_64} = zext i32 {d1} to i64")
        em.emit(f"  {q0_idx} = add nuw i64 {q_base}, {d0_64}")
        em.emit(f"  {q1_idx} = add nuw i64 {q_base}, {d1_64}")
        q_a = em.load_elem_f32("%Q", q0_idx, q_atom, f"qa{kb}")
        q_b = em.load_elem_f32("%Q", q1_idx, q_atom, f"qb{kb}")
        pa = em.ssa(f"qkp_a{kb}")
        pb = em.ssa(f"qkp_b{kb}")
        sa = em.ssa(f"qks_a{kb}")
        sb = em.ssa(f"qks_b{kb}")
        em.emit(f"  {pa} = fmul fast float {q_a}, {k_a}")
        em.emit(f"  {sa} = fadd fast float {dot_acc}, {pa}")
        em.emit(f"  {pb} = fmul fast float {q_b}, {k_b}")
        em.emit(f"  {sb} = fadd fast float {sa}, {pb}")
        dot_acc = sb

    score = em.ssa("qk_sum")
    em.emit(f"  {score} = call fast float @air.simd_sum.f32(float {dot_acc}) #15")

    if score_map is not None:
        score = _emit_map_coord_value_f32(em, score_map, score, "smod")

    has_prev = em.ssa("hprev")
    m_cand = em.ssa("mcand")
    m_new = em.ssa("mnew")
    dm_old = em.ssa("dmo")
    dm_new = em.ssa("dmn")
    a_raw = em.ssa("araw")
    alpha = em.ssa("alpha")
    p_raw = em.ssa("praw")
    p_val = em.ssa("pval")
    l_scaled = em.ssa("lsc")
    l_new = em.ssa("lnew")
    em.emit(f"  {has_prev} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {m_cand} = call fast float @air.fast_fmax.f32(float {m_phi}, float {score}) #11")
    em.emit(f"  {m_new} = select i1 {has_prev}, float {m_cand}, float {score}")
    em.emit(f"  {dm_old} = fsub fast float {m_phi}, {m_new}")
    em.emit(f"  {dm_new} = fsub fast float {score}, {m_new}")
    em.emit(f"  {a_raw} = call fast float @air.fast_exp.f32(float {dm_old}) #11")
    em.emit(f"  {alpha} = select i1 {has_prev}, float {a_raw}, float 0.000000e+00")
    em.emit(f"  {p_raw} = call fast float @air.fast_exp.f32(float {dm_new}) #11")
    em.emit(f"  {p_val} = select i1 {has_prev}, float {p_raw}, float 1.000000e+00")
    em.emit(f"  {l_scaled} = fmul fast float {l_phi}, {alpha}")
    em.emit(f"  {l_new} = fadd fast float {l_scaled}, {p_val}")

    # 2) PV accumulation decoding V via CodecMicroIR
    v_row_blk_off = em.linear_offset_i64([(k_phi, dv_blocks)], "vrb")
    v_row_blk_base = em.ssa("vrbb")
    em.emit(f"  {v_row_blk_base} = add nuw i64 {v_b_blk_base}, {v_row_blk_off}")
    for vb in range(dv_blocks):
        if vb == 0:
            v_blk64 = v_row_blk_base
        else:
            v_blk64 = em.ssa(f"vblk_{vb}")
            em.emit(f"  {v_blk64} = add nuw i64 {v_row_blk_base}, {vb}")
        v_a, v_b = _splice_codec_air_decode_block(
            em, kv_micro, "V_", v_blk64, str(vb), em.ssa(f"vdec{vb}")[1:]
        )
        for slot, vv, tag in ((o_slots_a[vb], v_a, f"a{vb}"), (o_slots_b[vb], v_b, f"b{vb}")):
            o_old = em.ssa(f"oo_{tag}")
            o_sc = em.ssa(f"osc_{tag}")
            pv_p = em.ssa(f"pvp_{tag}")
            o_upd = em.ssa(f"ou_{tag}")
            em.emit(f"  {o_old} = load float, float* {slot}, align 4")
            em.emit(f"  {o_sc} = fmul fast float {o_old}, {alpha}")
            em.emit(f"  {pv_p} = fmul fast float {p_val}, {vv}")
            em.emit(f"  {o_upd} = fadd fast float {o_sc}, {pv_p}")
            em.emit(f"  store float {o_upd}, float* {slot}, align 4")

    body_pred = em.cur_block
    em.emit(f"  br label %{kv_latch}")

    em.label(kv_latch)
    if guard_ok == "true":
        em.emit(f"  {m_latch} = fadd fast float {m_new}, 0.000000e+00")
        em.emit(f"  {l_latch} = fadd fast float {l_new}, 0.000000e+00")
    else:
        em.emit(f"  {m_latch} = phi float [ {m_phi}, %{chk_pred} ], [ {m_new}, %{body_pred} ]")
        em.emit(f"  {l_latch} = phi float [ {l_phi}, %{chk_pred} ], [ {l_new}, %{body_pred} ]")
    em.emit(f"  {k_next} = add nuw i32 {k_phi}, 1")
    em.emit(f"  br label %{kv_hdr}")

    em.label(kv_done)
    row_ok = em.ssa("row_nonempty")
    l_safe = em.ssa("l_safe")
    inv_raw = em.ssa("inv_raw")
    inv_l = em.ssa("inv_l")
    em.emit(f"  {row_ok} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {l_phi}, float {_f32_llvm_hex(1e-30)}) #11")
    em.emit(f"  {inv_raw} = fdiv fast float 1.000000e+00, {l_safe}")
    em.emit(f"  {inv_l} = select i1 {row_ok}, float {inv_raw}, float 0.000000e+00")

    for vb in range(dv_blocks):
        for slot, lvar, tag in ((o_slots_a[vb], lane2, f"a{vb}"), (o_slots_b[vb], lane2_1, f"b{vb}")):
            d_var = lvar if vb == 0 else em.ssa(f"od_{tag}")
            if vb > 0:
                em.emit(f"  {d_var} = add nuw i32 {lvar}, {vb * 64}")
            ov = em.ssa(f"ov_{tag}")
            on = em.ssa(f"on_{tag}")
            em.emit(f"  {ov} = load float, float* {slot}, align 4")
            em.emit(f"  {on} = fmul fast float {ov}, {inv_l}")
            on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"oep{tag}")
            d64 = em.ssa(f"od64_{tag}")
            o_idx = em.ssa(f"oi_{tag}")
            em.emit(f"  {d64} = zext i32 {d_var} to i64")
            em.emit(f"  {o_idx} = add nuw i64 {o_base}, {d64}")
            em.store_elem_f32("%O", o_idx, on, o_atom, f"sto{tag}")

    if save_lse:
        is_l0 = em.ssa("isl0")
        st_lse = em.lbl("st_lse")
        em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
        em.emit(f"  br i1 {is_l0}, label %{st_lse}, label %{ret_blk}")
        em.label(st_lse)
        lg = em.ssa("lg")
        lse_v = em.ssa("lsev")
        ninf = em.ssa("ninf")
        lse_fin = em.ssa("lsefin")
        lse_idx = em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei")
        em.emit(f"  {lg} = call fast float @air.fast_log.f32(float {l_safe}) #11")
        em.emit(f"  {lse_v} = fadd fast float {m_phi}, {lg}")
        em.emit(f"  {ninf} = bitcast i32 {_NEG_INF_I32_BITS} to float")
        em.emit(f"  {lse_fin} = select i1 {row_ok}, float {lse_v}, float {ninf}")
        em.store_elem_f32("%LSE", lse_idx, lse_fin, TensorAtom.FP32, "stlse")
        em.emit(f"  br label %{ret_blk}")
    else:
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_c1_online_softmax_dual_view_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower Gemma-4 ``DualViewPayloadMorphism`` FlashAttention over ONE shared pool ``U``.

    Materializes logical ``K = RoPE(RMSNorm(U, w_k))`` on the fly in registers/TG memory
    and reuses logical ``V = U`` directly with zero duplicate K/V storage.
    """
    dv = prog.dual_view_kv
    if dv is None:
        raise ValueError(f"Dual-view lowerer requires prog.dual_view_kv, got None on {prog.name!r}")
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"Dual-view online_softmax program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None

    B = int(prog.batch)
    Q_len = int(qk_node.m)
    KV_len = int(qk_node.n)
    D = int(qk_node.k)
    if D != int(pv_node.n):
        raise ValueError(f"Dual-view attention requires D_k == D_v, got {D} vs {pv_node.n}")
    if (D % 2) != 0:
        raise ValueError(f"Dual-view attention requires even head dim D, got D={D}")
    half_d = D // 2
    n_pair_iters = (half_d + 31) // 32
    save_lse = bool(dict(prog.epilogue.params).get("save_lse", dict(prog.metadata).get("save_lse", False)))

    q_atom = qk_node.lhs.primary_atom
    u_atom = qk_node.rhs.primary_atom
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.BF16
    wk_atom = prog.inputs[2].primary_atom if (dv.apply_k_norm and len(prog.inputs) >= 3) else TensorAtom.FP32

    _, q_dty, _ = _atom_llvm_ty(q_atom)
    _, u_dty, _ = _atom_llvm_ty(u_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)
    _, wk_dty, _ = _atom_llvm_ty(wk_atom)

    dyn_args_l: list[tuple[str, str, str]] = [
        ("buf_r", q_dty, "Q"),
        ("buf_r", u_dty, "U"),
    ]
    if dv.apply_k_norm:
        dyn_args_l.append(("buf_r", wk_dty, "W_K"))
    dyn_args_l.append(("buf_w", o_dty, "O"))
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    # Check if prog.sram_layouts supplies a bijective XOR-swizzled TG layout for U
    sram_u_layout: LayoutMorphism | None = None
    for sname, lm in prog.sram_layouts:
        if sname in (f"s_{dv.shared_pool_name}", "s_U", "s_K", "s_V"):
            span = 1 << (lm.swizzle_base + lm.swizzle_bits)
            if (
                lm.swizzle_bits > 0
                and lm.swizzle_base >= 2
                and lm.swizzle_shift >= (lm.swizzle_base + lm.swizzle_bits)
                and ((D * 4) % span) == 0
            ):
                sram_u_layout = replace(lm, elem_bytes=4)
                break

    em = _AirFuncEmitter(kernel_name)
    tg_u_sym = em.add_tg_array("dv_u", D, "float") if sram_u_layout is not None else None

    em.emit("  %q_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    q_ok = em.ssa("q_ok")
    b_ok = em.ssa("b_ok")
    qb_ok = em.ssa("qb_ok")
    em.emit(f"  {q_ok} = icmp ult i32 %q_idx, {Q_len}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {qb_ok} = and i1 {q_ok}, {b_ok}")
    do_row = em.lbl("do_q")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {qb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    q_base = em.linear_offset_i64([("%b_idx", Q_len * D), ("%q_idx", D)], "qb")
    u_b_base = em.linear_offset_i64([("%b_idx", KV_len * D)], "ub")
    o_base = em.linear_offset_i64([("%b_idx", Q_len * D), ("%q_idx", D)], "ob")

    # Two FP32 output accumulator slots per pair iteration (covering d0 and d1 of each RoPE pair)
    o_slots_0: list[str] = []
    o_slots_1: list[str] = []
    for pi in range(n_pair_iters):
        a0 = em.ssa(f"o0_reg_{pi}")
        a1 = em.ssa(f"o1_reg_{pi}")
        em.emit(f"  {a0} = alloca float, align 4")
        em.emit(f"  store float 0.000000e+00, float* {a0}, align 4")
        em.emit(f"  {a1} = alloca float, align 4")
        em.emit(f"  store float 0.000000e+00, float* {a1}, align 4")
        o_slots_0.append(a0)
        o_slots_1.append(a1)

    kv_hdr = em.lbl("kv_hdr")
    kv_chk = em.lbl("kv_chk")
    kv_body = em.lbl("kv_body")
    kv_latch = em.lbl("kv_latch")
    kv_done = em.lbl("kv_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{kv_hdr}")

    em.label(kv_hdr)
    k_phi = em.ssa("k_idx")
    m_phi = em.ssa("m_cur")
    l_phi = em.ssa("l_cur")
    k_next = em.ssa("k_next")
    m_latch = em.ssa("m_lat")
    l_latch = em.ssa("l_lat")
    em.emit(f"  {k_phi} = phi i32 [ 0, %{pred_blk} ], [ {k_next}, %{kv_latch} ]")
    em.emit(f"  {m_phi} = phi float [ {_NEG_SENTINEL_F32}, %{pred_blk} ], [ {m_latch}, %{kv_latch} ]")
    em.emit(f"  {l_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {l_latch}, %{kv_latch} ]")
    k_in = em.ssa("k_in")
    em.emit(f"  {k_in} = icmp ult i32 {k_phi}, {KV_len}")
    em.emit(f"  br i1 {k_in}, label %{kv_chk}, label %{kv_done}")

    em.label(kv_chk)
    guard_ok = (
        _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "dv_g")
        if score_map is not None
        else "true"
    )
    chk_pred = em.cur_block
    if guard_ok == "true":
        em.emit(f"  br label %{kv_body}")
    else:
        em.emit(f"  br i1 {guard_ok}, label %{kv_body}, label %{kv_latch}")

    em.label(kv_body)
    u_row_off = em.linear_offset_i64([(k_phi, D)], "ur")
    u_row_base = em.ssa("urb")
    em.emit(f"  {u_row_base} = add nuw i64 {u_b_base}, {u_row_off}")

    # Pass A: load shared payload U[b, k, :] ONCE (in pairs) and accumulate sum(u^2) for RMSNorm
    u0_vars: list[str] = []
    u1_vars: list[str] = []
    d0_vars: list[str] = []
    d1_vars: list[str] = []
    p_vars: list[str] = []
    pok_vars: list[str] = []
    sq_acc = "0.000000e+00"
    for pi in range(n_pair_iters):
        p_var = "%lane" if pi == 0 else em.ssa(f"p_{pi}")
        if pi > 0:
            em.emit(f"  {p_var} = add nuw i32 %lane, {pi * 32}")
        p_ok = em.ssa(f"pok_{pi}")
        em.emit(f"  {p_ok} = icmp ult i32 {p_var}, {half_d}")
        if dv.rope_layout == "half":
            d0_v = p_var
            d1_v = em.ssa(f"d1_{pi}")
            em.emit(f"  {d1_v} = add nuw i32 {p_var}, {half_d}")
        else:
            d0_v = em.ssa(f"d0_{pi}")
            d1_v = em.ssa(f"d1_{pi}")
            em.emit(f"  {d0_v} = shl nuw i32 {p_var}, 1")
            em.emit(f"  {d1_v} = or i32 {d0_v}, 1")
        p_vars.append(p_var)
        pok_vars.append(p_ok)
        d0_vars.append(d0_v)
        d1_vars.append(d1_v)

        ld_b = em.lbl(f"ldu_{pi}")
        mg_b = em.lbl(f"mgu_{pi}")
        spred = em.cur_block
        em.emit(f"  br i1 {p_ok}, label %{ld_b}, label %{mg_b}")
        em.label(ld_b)
        d0_64 = em.ssa(f"d0_64_{pi}")
        d1_64 = em.ssa(f"d1_64_{pi}")
        ui0 = em.ssa(f"ui0_{pi}")
        ui1 = em.ssa(f"ui1_{pi}")
        em.emit(f"  {d0_64} = zext i32 {d0_v} to i64")
        em.emit(f"  {d1_64} = zext i32 {d1_v} to i64")
        em.emit(f"  {ui0} = add nuw i64 {u_row_base}, {d0_64}")
        em.emit(f"  {ui1} = add nuw i64 {u_row_base}, {d1_64}")
        u0_ld = em.load_elem_f32("%U", ui0, u_atom, f"u0_{pi}")
        u1_ld = em.load_elem_f32("%U", ui1, u_atom, f"u1_{pi}")
        if tg_u_sym is not None and sram_u_layout is not None:
            sw0 = _emit_layout_swizzle_elem_offset(em, sram_u_layout, d0_v, f"swu0_{pi}")
            sw1 = _emit_layout_swizzle_elem_offset(em, sram_u_layout, d1_v, f"swu1_{pi}")
            sw0_64 = em.ssa(f"sw0_64_{pi}")
            sw1_64 = em.ssa(f"sw1_64_{pi}")
            tp0 = em.ssa(f"tp0_{pi}")
            tp1 = em.ssa(f"tp1_{pi}")
            em.emit(f"  {sw0_64} = zext i32 {sw0} to i64")
            em.emit(f"  {sw1_64} = zext i32 {sw1} to i64")
            em.emit(f"  {tp0} = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {tg_u_sym}, i64 0, i64 {sw0_64}")
            em.emit(f"  {tp1} = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* {tg_u_sym}, i64 0, i64 {sw1_64}")
            em.emit(f"  store float {u0_ld}, float addrspace(3)* {tp0}, align 4")
            em.emit(f"  store float {u1_ld}, float addrspace(3)* {tp1}, align 4")
            u0_rd = em.ssa(f"u0_tg_{pi}")
            u1_rd = em.ssa(f"u1_tg_{pi}")
            em.emit(f"  {u0_rd} = load float, float addrspace(3)* {tp0}, align 4")
            em.emit(f"  {u1_rd} = load float, float addrspace(3)* {tp1}, align 4")
            u0_ld, u1_ld = u0_rd, u1_rd
        ld_pred = em.cur_block
        em.emit(f"  br label %{mg_b}")
        em.label(mg_b)
        u0_v = em.ssa(f"u0_{pi}")
        u1_v = em.ssa(f"u1_{pi}")
        em.emit(f"  {u0_v} = phi float [ 0.000000e+00, %{spred} ], [ {u0_ld}, %{ld_pred} ]")
        em.emit(f"  {u1_v} = phi float [ 0.000000e+00, %{spred} ], [ {u1_ld}, %{ld_pred} ]")
        u0_vars.append(u0_v)
        u1_vars.append(u1_v)
        if dv.apply_k_norm:
            sq0 = em.ssa(f"sq0_{pi}")
            sq1 = em.ssa(f"sq1_{pi}")
            sqp = em.ssa(f"sqp_{pi}")
            em.emit(f"  {sq0} = fmul fast float {u0_v}, {u0_v}")
            em.emit(f"  {sq1} = fmul fast float {u1_v}, {u1_v}")
            em.emit(f"  {sqp} = fadd fast float {sq0}, {sq1}")
            if sq_acc == "0.000000e+00":
                sq_acc = sqp
            else:
                sq_n = em.ssa(f"sqn_{pi}")
                em.emit(f"  {sq_n} = fadd fast float {sq_acc}, {sqp}")
                sq_acc = sq_n

    inv_rms: str | None = None
    if dv.apply_k_norm:
        row_sq = em.ssa("row_sq")
        mean_sq = em.ssa("mean_sq")
        msq_eps = em.ssa("msq_eps")
        inv_rms = em.ssa("inv_rms")
        em.emit(f"  {row_sq} = call fast float @air.simd_sum.f32(float {sq_acc}) #15")
        em.emit(f"  {mean_sq} = fmul fast float {row_sq}, {_f32_llvm_hex(1.0 / float(D))}")
        em.emit(f"  {msq_eps} = fadd fast float {mean_sq}, {_f32_llvm_hex(float(dv.norm_eps))}")
        em.emit(f"  {inv_rms} = call fast float @air.fast_rsqrt.f32(float {msq_eps}) #11")

    # Pass B: materialize K = RoPE(RMSNorm(U, W_K)) on the fly & dot with Q
    k_pos_f: str | None = None
    neg_log2_theta_over_d = _f32_llvm_hex(-2.0 * math.log2(float(dv.rope_theta)) / float(D))
    if dv.apply_k_rope:
        k_pos_f = em.ssa("kpos_f")
        em.emit(f"  {k_pos_f} = uitofp i32 {k_phi} to float")

    dot_acc = "0.000000e+00"
    for pi in range(n_pair_iters):
        p_var = p_vars[pi]
        p_ok = pok_vars[pi]
        d0_v = d0_vars[pi]
        d1_v = d1_vars[pi]
        u0_v = u0_vars[pi]
        u1_v = u1_vars[pi]

        do_p = em.lbl(f"dvp_{pi}")
        mg_p = em.lbl(f"dvm_{pi}")
        spred = em.cur_block
        em.emit(f"  br i1 {p_ok}, label %{do_p}, label %{mg_p}")
        em.label(do_p)
        d0_64 = em.ssa(f"kd0_64_{pi}")
        d1_64 = em.ssa(f"kd1_64_{pi}")
        em.emit(f"  {d0_64} = zext i32 {d0_v} to i64")
        em.emit(f"  {d1_64} = zext i32 {d1_v} to i64")

        k0, k1 = u0_v, u1_v
        if dv.apply_k_norm and inv_rms is not None:
            wk0 = em.load_elem_f32("%W_K", d0_64, wk_atom, f"wk0_{pi}")
            wk1 = em.load_elem_f32("%W_K", d1_64, wk_atom, f"wk1_{pi}")
            kn0 = em.ssa(f"kn0_{pi}")
            kn1 = em.ssa(f"kn1_{pi}")
            kw0 = em.ssa(f"kw0_{pi}")
            kw1 = em.ssa(f"kw1_{pi}")
            em.emit(f"  {kn0} = fmul fast float {k0}, {inv_rms}")
            em.emit(f"  {kn1} = fmul fast float {k1}, {inv_rms}")
            em.emit(f"  {kw0} = fmul fast float {kn0}, {wk0}")
            em.emit(f"  {kw1} = fmul fast float {kn1}, {wk1}")
            k0, k1 = kw0, kw1

        if dv.apply_k_rope and k_pos_f is not None:
            pf = em.ssa(f"pf_{pi}")
            earg = em.ssa(f"earg_{pi}")
            invf = em.ssa(f"invf_{pi}")
            ang = em.ssa(f"ang_{pi}")
            em.emit(f"  {pf} = uitofp i32 {p_var} to float")
            em.emit(f"  {earg} = fmul fast float {pf}, {neg_log2_theta_over_d}")
            em.emit(f"  {invf} = call fast float @air.fast_exp2.f32(float {earg}) #11")
            em.emit(f"  {ang} = fmul fast float {k_pos_f}, {invf}")
            if dv.rope_inverse:
                nang = em.ssa(f"nang_{pi}")
                em.emit(f"  {nang} = fneg fast float {ang}")
                ang = nang
            cos_a, sin_a = _emit_fast_sincos_f32(em, ang, f"rp{pi}")
            k0c = em.ssa(f"k0c_{pi}")
            k1s = em.ssa(f"k1s_{pi}")
            rk0 = em.ssa(f"rk0_{pi}")
            k0s = em.ssa(f"k0s_{pi}")
            k1c = em.ssa(f"k1c_{pi}")
            rk1 = em.ssa(f"rk1_{pi}")
            em.emit(f"  {k0c} = fmul fast float {k0}, {cos_a}")
            em.emit(f"  {k1s} = fmul fast float {k1}, {sin_a}")
            em.emit(f"  {rk0} = fsub fast float {k0c}, {k1s}")
            em.emit(f"  {k0s} = fmul fast float {k0}, {sin_a}")
            em.emit(f"  {k1c} = fmul fast float {k1}, {cos_a}")
            em.emit(f"  {rk1} = fadd fast float {k0s}, {k1c}")
            k0, k1 = rk0, rk1

        qi0 = em.ssa(f"qi0_{pi}")
        qi1 = em.ssa(f"qi1_{pi}")
        em.emit(f"  {qi0} = add nuw i64 {q_base}, {d0_64}")
        em.emit(f"  {qi1} = add nuw i64 {q_base}, {d1_64}")
        q0 = em.load_elem_f32("%Q", qi0, q_atom, f"q0_{pi}")
        q1 = em.load_elem_f32("%Q", qi1, q_atom, f"q1_{pi}")
        dp0 = em.ssa(f"dp0_{pi}")
        dp1 = em.ssa(f"dp1_{pi}")
        dpp = em.ssa(f"dpp_{pi}")
        em.emit(f"  {dp0} = fmul fast float {q0}, {k0}")
        em.emit(f"  {dp1} = fmul fast float {q1}, {k1}")
        em.emit(f"  {dpp} = fadd fast float {dp0}, {dp1}")
        dp_pred = em.cur_block
        em.emit(f"  br label %{mg_p}")
        em.label(mg_p)
        dp_phi = em.ssa(f"dphi_{pi}")
        em.emit(f"  {dp_phi} = phi float [ 0.000000e+00, %{spred} ], [ {dpp}, %{dp_pred} ]")
        if dot_acc == "0.000000e+00":
            dot_acc = dp_phi
        else:
            dn = em.ssa(f"dn_{pi}")
            em.emit(f"  {dn} = fadd fast float {dot_acc}, {dp_phi}")
            dot_acc = dn

    score = em.ssa("qk_score")
    em.emit(f"  {score} = call fast float @air.simd_sum.f32(float {dot_acc}) #15")

    if score_map is not None:
        score = _emit_map_coord_value_f32(em, score_map, score, "smod")

    # Online softmax update
    has_prev = em.ssa("hprev")
    m_cand = em.ssa("mcand")
    m_new = em.ssa("mnew")
    dm_old = em.ssa("dmo")
    dm_new = em.ssa("dmn")
    a_raw = em.ssa("araw")
    alpha = em.ssa("alpha")
    p_raw = em.ssa("praw")
    p_val = em.ssa("pval")
    l_scaled = em.ssa("lsc")
    l_new = em.ssa("lnew")
    em.emit(f"  {has_prev} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {m_cand} = call fast float @air.fast_fmax.f32(float {m_phi}, float {score}) #11")
    em.emit(f"  {m_new} = select i1 {has_prev}, float {m_cand}, float {score}")
    em.emit(f"  {dm_old} = fsub fast float {m_phi}, {m_new}")
    em.emit(f"  {dm_new} = fsub fast float {score}, {m_new}")
    em.emit(f"  {a_raw} = call fast float @air.fast_exp.f32(float {dm_old}) #11")
    em.emit(f"  {alpha} = select i1 {has_prev}, float {a_raw}, float 0.000000e+00")
    em.emit(f"  {p_raw} = call fast float @air.fast_exp.f32(float {dm_new}) #11")
    em.emit(f"  {p_val} = select i1 {has_prev}, float {p_raw}, float 1.000000e+00")
    em.emit(f"  {l_scaled} = fmul fast float {l_phi}, {alpha}")
    em.emit(f"  {l_new} = fadd fast float {l_scaled}, {p_val}")

    # Pass C: V = U directly from already-loaded u0_vars / u1_vars (zero duplicate reads!)
    for pi in range(n_pair_iters):
        for slot, uval, tag in (
            (o_slots_0[pi], u0_vars[pi], f"0_{pi}"),
            (o_slots_1[pi], u1_vars[pi], f"1_{pi}"),
        ):
            o_old = em.ssa(f"oo_{tag}")
            o_sc = em.ssa(f"osc_{tag}")
            pv_p = em.ssa(f"pvp_{tag}")
            o_upd = em.ssa(f"ou_{tag}")
            em.emit(f"  {o_old} = load float, float* {slot}, align 4")
            em.emit(f"  {o_sc} = fmul fast float {o_old}, {alpha}")
            em.emit(f"  {pv_p} = fmul fast float {p_val}, {uval}")
            em.emit(f"  {o_upd} = fadd fast float {o_sc}, {pv_p}")
            em.emit(f"  store float {o_upd}, float* {slot}, align 4")

    body_pred = em.cur_block
    em.emit(f"  br label %{kv_latch}")

    em.label(kv_latch)
    if guard_ok == "true":
        em.emit(f"  {m_latch} = fadd fast float {m_new}, 0.000000e+00")
        em.emit(f"  {l_latch} = fadd fast float {l_new}, 0.000000e+00")
    else:
        em.emit(f"  {m_latch} = phi float [ {m_phi}, %{chk_pred} ], [ {m_new}, %{body_pred} ]")
        em.emit(f"  {l_latch} = phi float [ {l_phi}, %{chk_pred} ], [ {l_new}, %{body_pred} ]")
    em.emit(f"  {k_next} = add nuw i32 {k_phi}, 1")
    em.emit(f"  br label %{kv_hdr}")

    em.label(kv_done)
    row_ok = em.ssa("row_nonempty")
    l_safe = em.ssa("l_safe")
    inv_raw = em.ssa("inv_raw")
    inv_l = em.ssa("inv_l")
    em.emit(f"  {row_ok} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {l_phi}, float {_f32_llvm_hex(1e-30)}) #11")
    em.emit(f"  {inv_raw} = fdiv fast float 1.000000e+00, {l_safe}")
    em.emit(f"  {inv_l} = select i1 {row_ok}, float {inv_raw}, float 0.000000e+00")

    for pi in range(n_pair_iters):
        p_var = "%lane" if pi == 0 else em.ssa(f"op_{pi}")
        if pi > 0:
            em.emit(f"  {p_var} = add nuw i32 %lane, {pi * 32}")
        p_ok = em.ssa(f"opok_{pi}")
        do_s = em.lbl(f"sto_p{pi}")
        nx_s = em.lbl(f"nxo_p{pi}")
        em.emit(f"  {p_ok} = icmp ult i32 {p_var}, {half_d}")
        em.emit(f"  br i1 {p_ok}, label %{do_s}, label %{nx_s}")
        em.label(do_s)
        if dv.rope_layout == "half":
            sd0 = p_var
            sd1 = em.ssa(f"sd1_{pi}")
            em.emit(f"  {sd1} = add nuw i32 {p_var}, {half_d}")
        else:
            sd0 = em.ssa(f"sd0_{pi}")
            sd1 = em.ssa(f"sd1_{pi}")
            em.emit(f"  {sd0} = shl nuw i32 {p_var}, 1")
            em.emit(f"  {sd1} = or i32 {sd0}, 1")
        for slot, dv_var, tag in ((o_slots_0[pi], sd0, f"0_{pi}"), (o_slots_1[pi], sd1, f"1_{pi}")):
            ov = em.ssa(f"ov_{tag}")
            on = em.ssa(f"on_{tag}")
            em.emit(f"  {ov} = load float, float* {slot}, align 4")
            em.emit(f"  {on} = fmul fast float {ov}, {inv_l}")
            on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"oep{tag}")
            d64 = em.ssa(f"od64_{tag}")
            o_idx = em.ssa(f"oi_{tag}")
            em.emit(f"  {d64} = zext i32 {dv_var} to i64")
            em.emit(f"  {o_idx} = add nuw i64 {o_base}, {d64}")
            em.store_elem_f32("%O", o_idx, on, o_atom, f"sto{tag}")
        em.emit(f"  br label %{nx_s}")
        em.label(nx_s)

    if save_lse:
        is_l0 = em.ssa("isl0")
        st_lse = em.lbl("st_lse")
        em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
        em.emit(f"  br i1 {is_l0}, label %{st_lse}, label %{ret_blk}")
        em.label(st_lse)
        lg = em.ssa("lg")
        lse_v = em.ssa("lsev")
        ninf = em.ssa("ninf")
        lse_fin = em.ssa("lsefin")
        lse_idx = em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei")
        em.emit(f"  {lg} = call fast float @air.fast_log.f32(float {l_safe}) #11")
        em.emit(f"  {lse_v} = fadd fast float {m_phi}, {lg}")
        em.emit(f"  {ninf} = bitcast i32 {_NEG_INF_I32_BITS} to float")
        em.emit(f"  {lse_fin} = select i1 {row_ok}, float {lse_v}, float {ninf}")
        em.store_elem_f32("%LSE", lse_idx, lse_fin, TensorAtom.FP32, "stlse")
        em.emit(f"  br label %{ret_blk}")
    else:
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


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
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"online_softmax program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None

    B = int(prog.batch)
    Q_len = int(qk_node.m)
    KV_len = int(qk_node.n)
    D_k = int(qk_node.k)
    D_v = int(pv_node.n)
    save_lse = bool(dict(prog.epilogue.params).get("save_lse", dict(prog.metadata).get("save_lse", False)))

    q_atom = qk_node.lhs.primary_atom
    k_atom = qk_node.rhs.primary_atom
    v_atom = pv_node.rhs.primary_atom
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.BF16

    _, q_dty, _ = _atom_llvm_ty(q_atom)
    _, k_dty, _ = _atom_llvm_ty(k_atom)
    _, v_dty, _ = _atom_llvm_ty(v_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    dyn_args_l: list[tuple[str, str, str]] = [
        ("buf_r", q_dty, "Q"),
        ("buf_r", k_dty, "K"),
        ("buf_r", v_dty, "V"),
        ("buf_w", o_dty, "O"),
    ]
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %q_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    q_ok = em.ssa("q_ok")
    b_ok = em.ssa("b_ok")
    qb_ok = em.ssa("qb_ok")
    em.emit(f"  {q_ok} = icmp ult i32 %q_idx, {Q_len}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {qb_ok} = and i1 {q_ok}, {b_ok}")
    do_row = em.lbl("do_q")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {qb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    q_base = em.linear_offset_i64([("%b_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    k_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_k)], "kb")
    v_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_v)], "vb")
    o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")

    # Number of Dv elements per lane (1 SIMD-group of 32 lanes covers entire Dv in registers)
    n_d_iters = (D_v + 31) // 32
    o_slots: list[str] = []
    for di in range(n_d_iters):
        al = em.ssa(f"o_reg_{di}")
        em.emit(f"  {al} = alloca float, align 4")
        em.emit(f"  store float 0.000000e+00, float* {al}, align 4")
        o_slots.append(al)

    kv_hdr = em.lbl("kv_hdr")
    kv_chk = em.lbl("kv_chk")
    kv_body = em.lbl("kv_body")
    kv_latch = em.lbl("kv_latch")
    kv_done = em.lbl("kv_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{kv_hdr}")

    em.label(kv_hdr)
    k_phi = em.ssa("k_idx")
    m_phi = em.ssa("m_cur")
    l_phi = em.ssa("l_cur")
    k_next = em.ssa("k_next")
    m_latch = em.ssa("m_lat")
    l_latch = em.ssa("l_lat")
    em.emit(f"  {k_phi} = phi i32 [ 0, %{pred_blk} ], [ {k_next}, %{kv_latch} ]")
    em.emit(f"  {m_phi} = phi float [ {_NEG_SENTINEL_F32}, %{pred_blk} ], [ {m_latch}, %{kv_latch} ]")
    em.emit(f"  {l_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {l_latch}, %{kv_latch} ]")
    k_in = em.ssa("k_in")
    em.emit(f"  {k_in} = icmp ult i32 {k_phi}, {KV_len}")
    em.emit(f"  br i1 {k_in}, label %{kv_chk}, label %{kv_done}")

    # Evaluate MapCoordNode AffineGuard (causal / window / bounds) uniformly across SIMD-group
    em.label(kv_chk)
    guard_ok = (
        _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "attn_g")
        if score_map is not None
        else "true"
    )
    chk_pred = em.cur_block
    if guard_ok == "true":
        em.emit(f"  br label %{kv_body}")
    else:
        em.emit(f"  br i1 {guard_ok}, label %{kv_body}, label %{kv_latch}")

    em.label(kv_body)
    # 1) ContractNode(S_qk): cooperative 32-lane dot product Q[b, q, :] . K[b, k, :]
    k_row_off = em.linear_offset_i64([(k_phi, D_k)], "kr")
    k_row_base = em.ssa("krb")
    em.emit(f"  {k_row_base} = add nuw i64 {k_b_base}, {k_row_off}")
    score = _emit_contract_dot_f32(
        em, "%Q", q_base, 1, q_atom, "%K", k_row_base, 1, k_atom, D_k,
        cooperative_simd=True, lane_var="%lane", pfx="qk",
    )

    # 2) MapCoordNode(S_mod): scale + softcap
    if score_map is not None:
        score = _emit_map_coord_value_f32(em, score_map, score, "smod")

    # 3) C1 online_softmax empty-safe rescale: (m, l, o) (+) (score, 1.0, V[b, k, :])
    has_prev = em.ssa("hprev")
    m_cand = em.ssa("mcand")
    m_new = em.ssa("mnew")
    dm_old = em.ssa("dmo")
    dm_new = em.ssa("dmn")
    a_raw = em.ssa("araw")
    alpha = em.ssa("alpha")
    p_raw = em.ssa("praw")
    p_val = em.ssa("pval")
    l_scaled = em.ssa("lsc")
    l_new = em.ssa("lnew")
    em.emit(f"  {has_prev} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {m_cand} = call fast float @air.fast_fmax.f32(float {m_phi}, float {score}) #11")
    em.emit(f"  {m_new} = select i1 {has_prev}, float {m_cand}, float {score}")
    em.emit(f"  {dm_old} = fsub fast float {m_phi}, {m_new}")
    em.emit(f"  {dm_new} = fsub fast float {score}, {m_new}")
    em.emit(f"  {a_raw} = call fast float @air.fast_exp.f32(float {dm_old}) #11")
    em.emit(f"  {alpha} = select i1 {has_prev}, float {a_raw}, float 0.000000e+00")
    em.emit(f"  {p_raw} = call fast float @air.fast_exp.f32(float {dm_new}) #11")
    em.emit(f"  {p_val} = select i1 {has_prev}, float {p_raw}, float 1.000000e+00")
    em.emit(f"  {l_scaled} = fmul fast float {l_phi}, {alpha}")
    em.emit(f"  {l_new} = fadd fast float {l_scaled}, {p_val}")

    # 4) ContractNode(O_pv): rescale & accumulate p * V[b, k, d] across lane's Dv slice
    v_row_off = em.linear_offset_i64([(k_phi, D_v)], "vr")
    v_row_base = em.ssa("vrb")
    em.emit(f"  {v_row_base} = add nuw i64 {v_b_base}, {v_row_off}")
    for di in range(n_d_iters):
        d_var = "%lane" if di == 0 else em.ssa(f"dv_{di}")
        if di > 0:
            em.emit(f"  {d_var} = add nuw i32 %lane, {di * 32}")
        d_ok = em.ssa(f"dok_{di}")
        do_d = em.lbl(f"pv_d{di}")
        nx_d = em.lbl(f"pv_n{di}")
        em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D_v}")
        em.emit(f"  br i1 {d_ok}, label %{do_d}, label %{nx_d}")
        em.label(do_d)
        d64 = em.ssa(f"d64_{di}")
        v_idx = em.ssa(f"vi_{di}")
        em.emit(f"  {d64} = zext i32 {d_var} to i64")
        em.emit(f"  {v_idx} = add nuw i64 {v_row_base}, {d64}")
        vv = em.load_elem_f32("%V", v_idx, v_atom, f"v{di}")
        o_old = em.ssa(f"oo_{di}")
        o_sc = em.ssa(f"osc_{di}")
        pv_p = em.ssa(f"pvp_{di}")
        o_upd = em.ssa(f"ou_{di}")
        em.emit(f"  {o_old} = load float, float* {o_slots[di]}, align 4")
        em.emit(f"  {o_sc} = fmul fast float {o_old}, {alpha}")
        em.emit(f"  {pv_p} = fmul fast float {p_val}, {vv}")
        em.emit(f"  {o_upd} = fadd fast float {o_sc}, {pv_p}")
        em.emit(f"  store float {o_upd}, float* {o_slots[di]}, align 4")
        em.emit(f"  br label %{nx_d}")
        em.label(nx_d)

    body_pred = em.cur_block
    em.emit(f"  br label %{kv_latch}")

    em.label(kv_latch)
    if guard_ok == "true":
        em.emit(f"  {m_latch} = fadd fast float {m_new}, 0.000000e+00")
        em.emit(f"  {l_latch} = fadd fast float {l_new}, 0.000000e+00")
    else:
        em.emit(f"  {m_latch} = phi float [ {m_phi}, %{chk_pred} ], [ {m_new}, %{body_pred} ]")
        em.emit(f"  {l_latch} = phi float [ {l_phi}, %{chk_pred} ], [ {l_new}, %{body_pred} ]")
    em.emit(f"  {k_next} = add nuw i32 {k_phi}, 1")
    em.emit(f"  br label %{kv_hdr}")

    # EpilogueNode(normalize_lse): O = O_acc / l, optional LSE = m + log(l)
    em.label(kv_done)
    row_ok = em.ssa("row_nonempty")
    l_safe = em.ssa("l_safe")
    inv_raw = em.ssa("inv_raw")
    inv_l = em.ssa("inv_l")
    em.emit(f"  {row_ok} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {l_phi}, float {_f32_llvm_hex(1e-30)}) #11")
    em.emit(f"  {inv_raw} = fdiv fast float 1.000000e+00, {l_safe}")
    em.emit(f"  {inv_l} = select i1 {row_ok}, float {inv_raw}, float 0.000000e+00")

    for di in range(n_d_iters):
        d_var = "%lane" if di == 0 else em.ssa(f"od_{di}")
        if di > 0:
            em.emit(f"  {d_var} = add nuw i32 %lane, {di * 32}")
        d_ok = em.ssa(f"odok_{di}")
        do_s = em.lbl(f"st_d{di}")
        nx_s = em.lbl(f"nx_d{di}")
        em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D_v}")
        em.emit(f"  br i1 {d_ok}, label %{do_s}, label %{nx_s}")
        em.label(do_s)
        ov = em.ssa(f"ov_{di}")
        on = em.ssa(f"on_{di}")
        em.emit(f"  {ov} = load float, float* {o_slots[di]}, align 4")
        em.emit(f"  {on} = fmul fast float {ov}, {inv_l}")
        on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"oep{di}")
        d64 = em.ssa(f"od64_{di}")
        o_idx = em.ssa(f"oi_{di}")
        em.emit(f"  {d64} = zext i32 {d_var} to i64")
        em.emit(f"  {o_idx} = add nuw i64 {o_base}, {d64}")
        em.store_elem_f32("%O", o_idx, on, o_atom, f"sto{di}")
        em.emit(f"  br label %{nx_s}")
        em.label(nx_s)

    if save_lse:
        is_l0 = em.ssa("isl0")
        st_lse = em.lbl("st_lse")
        em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
        em.emit(f"  br i1 {is_l0}, label %{st_lse}, label %{ret_blk}")
        em.label(st_lse)
        lg = em.ssa("lg")
        lse_v = em.ssa("lsev")
        ninf = em.ssa("ninf")
        lse_fin = em.ssa("lsefin")
        lse_idx = em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei")
        em.emit(f"  {lg} = call fast float @air.fast_log.f32(float {l_safe}) #11")
        em.emit(f"  {lse_v} = fadd fast float {m_phi}, {lg}")
        em.emit(f"  {ninf} = bitcast i32 {_NEG_INF_I32_BITS} to float")
        em.emit(f"  {lse_fin} = select i1 {row_ok}, float {lse_v}, float {ninf}")
        em.store_elem_f32("%LSE", lse_idx, lse_fin, TensorAtom.FP32, "stlse")
        em.emit(f"  br label %{ret_blk}")
    else:
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_c2_affine_scan_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Native Apple M5 Max AIR lowering of ``ALG_C2_INTERVAL`` ``affine_scan``.

    Supports:
      - ``direction == "forward"``: ``h_t = a_t * h_{t-1} + b_t`` (inclusive or exclusive)
      - ``direction == "reverse"``: exact reverse-time adjoint ``dh_{t-1} = a_t * dh_t + g_{t-1}``
        (satisfies ``<F(b), g> == <b, F*(g)>`` identically!)
      - ``is_block_scalar_gain == True`` (``A_decay: [B, L, 1]``) AND
        ``is_block_scalar_gain == False`` (``A_decay: [B, L, D]`` per-channel diagonal gain)
      - Optional in-register FWHT64 on scalar-gain scans (and ``SKIP_FWHT`` homomorphic elision!).
    """
    meta = dict(prog.metadata)
    ep_params = dict(prog.epilogue.params)
    _, maps = _find_nodes(prog.fold)
    map_params = dict(maps[0].params) if maps else {}

    B = int(prog.batch)
    L = int(prog.fold.domain_extent)
    D = int(prog.n)
    is_scalar = bool(prog.monoid.is_block_scalar_gain)
    direction = str(
        meta.get("scan_direction", ep_params.get("direction", map_params.get("direction", "forward")))
    )
    inclusive = bool(meta.get("inclusive", ep_params.get("inclusive", True)))

    a_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.FP32
    b_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else TensorAtom.BF16
    y_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else b_atom

    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, b_dty, _ = _atom_llvm_ty(b_atom)
    _, y_dty, _ = _atom_llvm_ty(y_atom)

    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", a_dty, "A"),
        ("buf_r", b_dty, "B"),
        ("buf_w", y_dty, "Y"),
        ("lane", "", "lane"),
        ("group_u2", "", "group"),
    )

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %d_blk = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    b_ok = em.ssa("b_ok")
    do_b = em.lbl("do_b")
    ret_blk = em.lbl("ret")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  br i1 {b_ok}, label %{do_b}, label %{ret_blk}")

    em.label(do_b)
    a_cols = 1 if is_scalar else D
    a_b_base = em.linear_offset_i64([("%b_idx", L * a_cols)], "ab")
    b_b_base = em.linear_offset_i64([("%b_idx", L * D)], "bb")

    def _emit_scan_lane(d_var: str, pfx: str, apply_fwht_pair: bool = False) -> None:
        # When apply_fwht_pair is False, single-channel scan on d_var (guarded by d_var < D)
        d_ok = em.ssa(f"{pfx}_dok")
        do_d = em.lbl(f"{pfx}_do")
        done_d = em.lbl(f"{pfx}_done")
        em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D}")
        em.emit(f"  br i1 {d_ok}, label %{do_d}, label %{done_d}")

        em.label(do_d)
        d64 = em.ssa(f"{pfx}_d64")
        em.emit(f"  {d64} = zext i32 {d_var} to i64")

        hdr = em.lbl(f"{pfx}_hdr")
        body = em.lbl(f"{pfx}_body")
        pred_b = em.cur_block
        em.emit(f"  br label %{hdr}")

        em.label(hdr)
        step_phi = em.ssa(f"{pfx}_s")
        h_phi = em.ssa(f"{pfx}_h")
        step_nxt = em.ssa(f"{pfx}_sn")
        h_nxt = em.ssa(f"{pfx}_hn")
        em.emit(f"  {step_phi} = phi i32 [ 0, %{pred_b} ], [ {step_nxt}, %{body}_end ]")
        em.emit(f"  {h_phi} = phi float [ 0.000000e+00, %{pred_b} ], [ {h_nxt}, %{body}_end ]")
        in_l = em.ssa(f"{pfx}_inl")
        em.emit(f"  {in_l} = icmp ult i32 {step_phi}, {L}")
        em.emit(f"  br i1 {in_l}, label %{body}, label %{done_d}")

        em.label(body)
        if direction == "forward":
            t_var = step_phi
            # Load b[b, t, d] and a[b, t, 0 or d]
            t64 = em.ssa(f"{pfx}_t64")
            em.emit(f"  {t64} = zext i32 {t_var} to i64")
            bd_off = em.ssa(f"{pfx}_bdo")
            bd_b = em.ssa(f"{pfx}_bdb")
            bd_idx = em.ssa(f"{pfx}_bdi")
            em.emit(f"  {bd_off} = mul nuw i64 {t64}, {D}")
            em.emit(f"  {bd_b} = add nuw i64 {b_b_base}, {bd_off}")
            em.emit(f"  {bd_idx} = add nuw i64 {bd_b}, {d64}")
            bv = em.load_elem_f32("%B", bd_idx, b_atom, f"{pfx}_b")

            if is_scalar:
                a_idx = em.ssa(f"{pfx}_ai")
                em.emit(f"  {a_idx} = add nuw i64 {a_b_base}, {t64}")
            else:
                ao = em.ssa(f"{pfx}_ao")
                ab = em.ssa(f"{pfx}_ab")
                a_idx = em.ssa(f"{pfx}_ai")
                em.emit(f"  {ao} = mul nuw i64 {t64}, {D}")
                em.emit(f"  {ab} = add nuw i64 {a_b_base}, {ao}")
                em.emit(f"  {a_idx} = add nuw i64 {ab}, {d64}")
            av = em.load_elem_f32("%A", a_idx, a_atom, f"{pfx}_a")

            ah = em.ssa(f"{pfx}_ah")
            em.emit(f"  {ah} = fmul fast float {av}, {h_phi}")
            em.emit(f"  br label %{body}_end")
            em.label(f"{body}_end")
            em.emit(f"  {h_nxt} = fadd fast float {ah}, {bv}")
            out_v = h_nxt if inclusive else h_phi
            out_v = _emit_fused_epilogue_f32(em, out_v, plan, pfx=f"{pfx}_ep")
            em.store_elem_f32("%Y", bd_idx, out_v, y_atom, f"{pfx}_st")
        else:
            # Reverse-time adjoint scan:
            #   t = (L - 1) - step
            #   if step == 0 (t == L - 1): dh_{L-1} = g_{L-1}
            #   else:                      dh_t = a_{t+1} * dh_{t+1} + g_t
            t_var = em.ssa(f"{pfx}_t")
            em.emit(f"  {t_var} = sub nuw i32 {L - 1}, {step_phi}")
            t64 = em.ssa(f"{pfx}_t64")
            em.emit(f"  {t64} = zext i32 {t_var} to i64")
            bd_off = em.ssa(f"{pfx}_bdo")
            bd_b = em.ssa(f"{pfx}_bdb")
            bd_idx = em.ssa(f"{pfx}_bdi")
            em.emit(f"  {bd_off} = mul nuw i64 {t64}, {D}")
            em.emit(f"  {bd_b} = add nuw i64 {b_b_base}, {bd_off}")
            em.emit(f"  {bd_idx} = add nuw i64 {bd_b}, {d64}")
            gv = em.load_elem_f32("%B", bd_idx, b_atom, f"{pfx}_g")

            is_last = em.ssa(f"{pfx}_islast")
            em.emit(f"  {is_last} = icmp eq i32 {step_phi}, 0")
            # Clamp a_t = min(t + 1, L - 1) so address is always in-bounds; multiply by 0 on step 0
            tp1 = em.ssa(f"{pfx}_tp1")
            a_t = em.ssa(f"{pfx}_at")
            at64 = em.ssa(f"{pfx}_at64")
            em.emit(f"  {tp1} = add nuw i32 {t_var}, 1")
            em.emit(f"  {a_t} = select i1 {is_last}, i32 {L - 1}, i32 {tp1}")
            em.emit(f"  {at64} = zext i32 {a_t} to i64")
            if is_scalar:
                a_idx = em.ssa(f"{pfx}_ai")
                em.emit(f"  {a_idx} = add nuw i64 {a_b_base}, {at64}")
            else:
                ao = em.ssa(f"{pfx}_ao")
                ab = em.ssa(f"{pfx}_ab")
                a_idx = em.ssa(f"{pfx}_ai")
                em.emit(f"  {ao} = mul nuw i64 {at64}, {D}")
                em.emit(f"  {ab} = add nuw i64 {a_b_base}, {ao}")
                em.emit(f"  {a_idx} = add nuw i64 {ab}, {d64}")
            av_raw = em.load_elem_f32("%A", a_idx, a_atom, f"{pfx}_a")
            av = em.ssa(f"{pfx}_av")
            em.emit(f"  {av} = select i1 {is_last}, float 0.000000e+00, float {av_raw}")

            ah = em.ssa(f"{pfx}_ah")
            em.emit(f"  {ah} = fmul fast float {av}, {h_phi}")
            em.emit(f"  br label %{body}_end")
            em.label(f"{body}_end")
            em.emit(f"  {h_nxt} = fadd fast float {ah}, {gv}")
            out_v = h_nxt if inclusive else ah
            out_v = _emit_fused_epilogue_f32(em, out_v, plan, pfx=f"{pfx}_ep")
            em.store_elem_f32("%Y", bd_idx, out_v, y_atom, f"{pfx}_st")

        em.emit(f"  {step_nxt} = add nuw i32 {step_phi}, 1")
        em.emit(f"  br label %{hdr}")
        em.label(done_d)

    if plan.emit_fwht64:
        # Scalar-gain C2 scan with non-skipped FWHT64: 32 lanes handle 64 channels per step
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %d_base = shl nuw i32 %d_blk, 6")
        em.emit("  %d0 = add nuw i32 %d_base, %lane2")
        em.emit("  %d1 = or i32 %d0, 1")
        ok0 = em.ssa("ok0")
        ok1 = em.ssa("ok1")
        em.emit(f"  {ok0} = icmp ult i32 %d0, {D}")
        em.emit(f"  {ok1} = icmp ult i32 %d1, {D}")
        d0_64 = em.ssa("d0_64")
        d1_64 = em.ssa("d1_64")
        em.emit("  %d0_c = select i1 " + ok0 + ", i32 %d0, i32 0")
        em.emit("  %d1_c = select i1 " + ok1 + ", i32 %d1, i32 0")
        em.emit(f"  {d0_64} = zext i32 %d0_c to i64")
        em.emit(f"  {d1_64} = zext i32 %d1_c to i64")

        hdr = em.lbl("fw_hdr")
        body = em.lbl("fw_body")
        pred_b = em.cur_block
        em.emit(f"  br label %{hdr}")
        em.label(hdr)
        st_phi = em.ssa("st")
        h0_phi = em.ssa("h0")
        h1_phi = em.ssa("h1")
        st_n = em.ssa("stn")
        h0_n = em.ssa("h0n")
        h1_n = em.ssa("h1n")
        em.emit(f"  {st_phi} = phi i32 [ 0, %{pred_b} ], [ {st_n}, %{body}_end ]")
        em.emit(f"  {h0_phi} = phi float [ 0.000000e+00, %{pred_b} ], [ {h0_n}, %{body}_end ]")
        em.emit(f"  {h1_phi} = phi float [ 0.000000e+00, %{pred_b} ], [ {h1_n}, %{body}_end ]")
        in_l = em.ssa("inl")
        em.emit(f"  {in_l} = icmp ult i32 {st_phi}, {L}")
        em.emit(f"  br i1 {in_l}, label %{body}, label %{ret_blk}")

        em.label(body)
        t_v = st_phi if direction == "forward" else em.ssa("rt")
        if direction != "forward":
            em.emit(f"  {t_v} = sub nuw i32 {L - 1}, {st_phi}")
        t64 = em.ssa("t64")
        em.emit(f"  {t64} = zext i32 {t_v} to i64")
        b_row = em.ssa("brow")
        b_rb = em.ssa("brb")
        bi0 = em.ssa("bi0")
        bi1 = em.ssa("bi1")
        em.emit(f"  {b_row} = mul nuw i64 {t64}, {D}")
        em.emit(f"  {b_rb} = add nuw i64 {b_b_base}, {b_row}")
        em.emit(f"  {bi0} = add nuw i64 {b_rb}, {d0_64}")
        em.emit(f"  {bi1} = add nuw i64 {b_rb}, {d1_64}")
        b0_r = em.load_elem_f32("%B", bi0, b_atom, "fb0")
        b1_r = em.load_elem_f32("%B", bi1, b_atom, "fb1")
        b0 = em.ssa("b0m")
        b1 = em.ssa("b1m")
        em.emit(f"  {b0} = select i1 {ok0}, float {b0_r}, float 0.000000e+00")
        em.emit(f"  {b1} = select i1 {ok1}, float {b1_r}, float 0.000000e+00")

        if direction == "forward":
            a_t64 = t64
            is_last = None
        else:
            is_last = em.ssa("fisl")
            tp1 = em.ssa("ftp1")
            a_t = em.ssa("fat")
            a_t64 = em.ssa("fat64")
            em.emit(f"  {is_last} = icmp eq i32 {st_phi}, 0")
            em.emit(f"  {tp1} = add nuw i32 {t_v}, 1")
            em.emit(f"  {a_t} = select i1 {is_last}, i32 {L - 1}, i32 {tp1}")
            em.emit(f"  {a_t64} = zext i32 {a_t} to i64")

        if is_scalar:
            ai = em.ssa("fai")
            em.emit(f"  {ai} = add nuw i64 {a_b_base}, {a_t64}")
            av_r = em.load_elem_f32("%A", ai, a_atom, "fa")
            if is_last is not None:
                av0 = em.ssa("fav")
                em.emit(f"  {av0} = select i1 {is_last}, float 0.000000e+00, float {av_r}")
            else:
                av0 = av_r
            av1 = av0
        else:
            arow = em.ssa("farow")
            arb = em.ssa("farb")
            ai0 = em.ssa("fai0")
            ai1 = em.ssa("fai1")
            em.emit(f"  {arow} = mul nuw i64 {a_t64}, {D}")
            em.emit(f"  {arb} = add nuw i64 {a_b_base}, {arow}")
            em.emit(f"  {ai0} = add nuw i64 {arb}, {d0_64}")
            em.emit(f"  {ai1} = add nuw i64 {arb}, {d1_64}")
            av0_r = em.load_elem_f32("%A", ai0, a_atom, "fa0")
            av1_r = em.load_elem_f32("%A", ai1, a_atom, "fa1")
            if is_last is not None:
                av0 = em.ssa("fav0")
                av1 = em.ssa("fav1")
                em.emit(f"  {av0} = select i1 {is_last}, float 0.000000e+00, float {av0_r}")
                em.emit(f"  {av1} = select i1 {is_last}, float 0.000000e+00, float {av1_r}")
            else:
                av0, av1 = av0_r, av1_r

        ah0 = em.ssa("ah0")
        ah1 = em.ssa("ah1")
        em.emit(f"  {ah0} = fmul fast float {av0}, {h0_phi}")
        em.emit(f"  {ah1} = fmul fast float {av1}, {h1_phi}")
        em.emit(f"  br label %{body}_end")
        em.label(f"{body}_end")
        em.emit(f"  {h0_n} = fadd fast float {ah0}, {b0}")
        em.emit(f"  {h1_n} = fadd fast float {ah1}, {b1}")
        fw_ir, z0, z1 = _emit_fwht64_ssa(h0_n, h1_n, "%lane", "scan_fw", apply_sign=True)
        em.emit_block(fw_ir)
        st0 = em.lbl("fst0")
        chk1 = em.lbl("fchk1")
        st1 = em.lbl("fst1")
        nx_st = em.lbl("fnx")
        em.emit(f"  br i1 {ok0}, label %{st0}, label %{chk1}")
        em.label(st0)
        em.store_elem_f32("%Y", bi0, z0, y_atom, "fs0")
        em.emit(f"  br label %{chk1}")
        em.label(chk1)
        em.emit(f"  br i1 {ok1}, label %{st1}, label %{nx_st}")
        em.label(st1)
        em.store_elem_f32("%Y", bi1, z1, y_atom, "fs1")
        em.emit(f"  br label %{nx_st}")
        em.label(nx_st)
        em.emit(f"  {st_n} = add nuw i32 {st_phi}, 1")
        em.emit(f"  br label %{hdr}")
    else:
        em.emit("  %d_base = shl nuw i32 %d_blk, 5")
        em.emit("  %d_idx = add nuw i32 %d_base, %lane")
        _emit_scan_lane("%d_idx", "sc")
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_c2_matrix_scan_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Native Apple M5 Max AIR lowering of ``ALG_C2_INTERVAL`` ``matrix_scan`` (Dense & Compact-WY).

    Dense mode (``wy_rank == 0``):
      - Forward: ``S_t = A_t @ S_{t-1} + B_t``
      - Reverse: ``dS_{t-1} = A_t^T @ dS_t + G_{t-1}``
    Compact-WY mode (``wy_rank = R > 0``):
      - Forward: ``S_t = (I - W_t @ Y_t^T) @ S_{t-1} + B_t``
      - Reverse: ``dS_{t-1} = (I - Y_t @ W_t^T) @ dS_t + G_{t-1}``
    """
    meta = dict(prog.metadata)
    B = int(prog.batch)
    L = int(meta.get("seq_len", prog.fold.domain_extent))
    Dk = int(meta.get("D_k", prog.m))
    Dv = int(meta.get("D_v", prog.n))
    wy_rank = int(meta.get("wy_rank", 0))
    direction = str(meta.get("scan_direction", "forward"))
    is_rev = direction == "reverse"

    in_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else in_atom
    _, in_dty, _ = _atom_llvm_ty(in_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    em = _AirFuncEmitter(kernel_name)
    sm_s = em.add_tg_array("ms_s", Dk, "float")
    sm_n = em.add_tg_array("ms_n", Dk, "float")
    sm_u = em.add_tg_array("ms_u", max(1, wy_rank), "float") if wy_rank > 0 else ""

    if wy_rank > 0:
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", in_dty, "WY_W"),
            ("buf_r", in_dty, "WY_Y"),
            ("buf_r", in_dty, "B_IN"),
            ("buf_w", o_dty, "S_OUT"),
            ("lane", "", "lane"),
            ("group_u2", "", "group"),
        )
    else:
        dyn_args = (
            ("buf_r", in_dty, "A_MAT"),
            ("buf_r", in_dty, "B_IN"),
            ("buf_w", o_dty, "S_OUT"),
            ("lane", "", "lane"),
            ("group_u2", "", "group"),
        )

    # 1 SIMD-group (32 lanes) per independent (dv, b) state column
    em.emit("  %dv_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    dv_ok = em.ssa("dvok")
    b_ok = em.ssa("bok")
    ok = em.ssa("ok")
    do_col = em.lbl("do_col")
    ret_blk = em.lbl("ret")
    em.emit(f"  {dv_ok} = icmp ult i32 %dv_idx, {Dv}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {ok} = and i1 {dv_ok}, {b_ok}")
    em.emit(f"  br i1 {ok}, label %{do_col}, label %{ret_blk}")

    em.label(do_col)
    dv64 = em.ssa("dv64")
    em.emit(f"  {dv64} = zext i32 %dv_idx to i64")
    s_b_base = em.linear_offset_i64([("%b_idx", L * Dk * Dv)], "sb")
    if wy_rank > 0:
        wy_b_base = em.linear_offset_i64([("%b_idx", L * Dk * wy_rank)], "wyb")
    else:
        a_b_base = em.linear_offset_i64([("%b_idx", L * Dk * Dk)], "ab")

    # Zero-initialize sm_s[0..Dk-1]
    z_hdr = em.lbl("z_hdr")
    z_body = em.lbl("z_body")
    z_done = em.lbl("z_done")
    z_pred = em.cur_block
    em.emit(f"  br label %{z_hdr}")
    em.label(z_hdr)
    zr = em.ssa("zr")
    zr_n = em.ssa("zrn")
    em.emit(f"  {zr} = phi i32 [ %lane, %{z_pred} ], [ {zr_n}, %{z_body} ]")
    z_ok = em.ssa("zok")
    em.emit(f"  {z_ok} = icmp ult i32 {zr}, {Dk}")
    em.emit(f"  br i1 {z_ok}, label %{z_body}, label %{z_done}")
    em.label(z_body)
    zr64 = em.ssa("zr64")
    zp = em.ssa("zp")
    em.emit(f"  {zr64} = zext i32 {zr} to i64")
    em.emit(f"  {zp} = getelementptr inbounds [{Dk} x float], [{Dk} x float] addrspace(3)* {sm_s}, i64 0, i64 {zr64}")
    em.emit(f"  store float 0.000000e+00, float addrspace(3)* {zp}, align 4")
    em.emit(f"  {zr_n} = add nuw i32 {zr}, 32")
    em.emit(f"  br label %{z_hdr}")

    em.label(z_done)
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    t_hdr = em.lbl("t_hdr")
    t_body = em.lbl("t_body")
    t_pred = em.cur_block
    em.emit(f"  br label %{t_hdr}")
    em.label(t_hdr)
    step = em.ssa("st")
    step_n = em.ssa("stn")
    em.emit(f"  {step} = phi i32 [ 0, %{t_pred} ], [ {step_n}, %{t_body}_latch ]")
    t_ok = em.ssa("tok")
    em.emit(f"  {t_ok} = icmp ult i32 {step}, {L}")
    em.emit(f"  br i1 {t_ok}, label %{t_body}, label %{ret_blk}")

    em.label(t_body)
    if is_rev:
        t_cur = em.ssa("tcur")
        em.emit(f"  {t_cur} = sub nuw i32 {L - 1}, {step}")
        is_first = em.ssa("isfirst")
        em.emit(f"  {is_first} = icmp eq i32 {step}, 0")
        tp1 = em.ssa("tp1")
        a_t = em.ssa("at")
        em.emit(f"  {tp1} = add nuw i32 {t_cur}, 1")
        em.emit(f"  {a_t} = select i1 {is_first}, i32 {L - 1}, i32 {tp1}")
    else:
        t_cur = step
        is_first = em.ssa("isfirst")
        em.emit(f"  {is_first} = icmp eq i32 {step}, 0")
        a_t = t_cur

    t_cur64 = em.ssa("tc64")
    a_t64 = em.ssa("at64")
    em.emit(f"  {t_cur64} = zext i32 {t_cur} to i64")
    em.emit(f"  {a_t64} = zext i32 {a_t} to i64")
    s_t_off = em.ssa("sto")
    s_t_base = em.ssa("stb")
    em.emit(f"  {s_t_off} = mul nuw i64 {t_cur64}, {Dk * Dv}")
    em.emit(f"  {s_t_base} = add nuw i64 {s_b_base}, {s_t_off}")

    if wy_rank > 0:
        # Compact-WY: u = Y_t^T @ s (or W_t^T @ s for reverse), then s_new = s - W_t @ u + b_t
        wy_t_off = em.ssa("wyto")
        wy_t_base = em.ssa("wytb")
        em.emit(f"  {wy_t_off} = mul nuw i64 {a_t64}, {Dk * wy_rank}")
        em.emit(f"  {wy_t_base} = add nuw i64 {wy_b_base}, {wy_t_off}")
        right_buf = "%WY_W" if is_rev else "%WY_Y"
        left_buf = "%WY_Y" if is_rev else "%WY_W"

        # Stage 1: compute sm_u[k] = sum_r right_buf[r, k] * sm_s[r]
        u_hdr = em.lbl("u_hdr")
        u_body = em.lbl("u_body")
        u_done = em.lbl("u_done")
        u_pred = em.cur_block
        em.emit(f"  br label %{u_hdr}")
        em.label(u_hdr)
        uk = em.ssa("uk")
        uk_n = em.ssa("ukn")
        em.emit(f"  {uk} = phi i32 [ %lane, %{u_pred} ], [ {uk_n}, %{u_body}_end ]")
        uk_ok = em.ssa("ukok")
        em.emit(f"  {uk_ok} = icmp ult i32 {uk}, {wy_rank}")
        em.emit(f"  br i1 {uk_ok}, label %{u_body}, label %{u_done}")
        em.label(u_body)
        uk64 = em.ssa("uk64")
        em.emit(f"  {uk64} = zext i32 {uk} to i64")

        ur_hdr = em.lbl("ur_hdr")
        ur_body = em.lbl("ur_body")
        ur_done = em.lbl("ur_done")
        ur_pred = em.cur_block
        em.emit(f"  br label %{ur_hdr}")
        em.label(ur_hdr)
        ur = em.ssa("ur")
        u_acc = em.ssa("uacc")
        ur_n = em.ssa("urn")
        u_acc_n = em.ssa("uaccn")
        em.emit(f"  {ur} = phi i32 [ 0, %{ur_pred} ], [ {ur_n}, %{ur_body} ]")
        em.emit(f"  {u_acc} = phi float [ 0.000000e+00, %{ur_pred} ], [ {u_acc_n}, %{ur_body} ]")
        ur_ok = em.ssa("urok")
        em.emit(f"  {ur_ok} = icmp ult i32 {ur}, {Dk}")
        em.emit(f"  br i1 {ur_ok}, label %{ur_body}, label %{ur_done}")
        em.label(ur_body)
        ur64 = em.ssa("ur64")
        em.emit(f"  {ur64} = zext i32 {ur} to i64")
        sp = em.ssa("usp")
        sv = em.ssa("usv")
        em.emit(f"  {sp} = getelementptr inbounds [{Dk} x float], [{Dk} x float] addrspace(3)* {sm_s}, i64 0, i64 {ur64}")
        em.emit(f"  {sv} = load float, float addrspace(3)* {sp}, align 4")
        ry_r = em.ssa("ryr")
        ry_b = em.ssa("ryb")
        ry_i = em.ssa("ryi")
        em.emit(f"  {ry_r} = mul nuw i64 {ur64}, {wy_rank}")
        em.emit(f"  {ry_b} = add nuw i64 {wy_t_base}, {ry_r}")
        em.emit(f"  {ry_i} = add nuw i64 {ry_b}, {uk64}")
        ry_v = em.load_elem_f32(right_buf, ry_i, in_atom, "ry")
        up = em.ssa("up")
        em.emit(f"  {up} = fmul fast float {ry_v}, {sv}")
        em.emit(f"  {u_acc_n} = fadd fast float {u_acc}, {up}")
        em.emit(f"  {ur_n} = add nuw i32 {ur}, 1")
        em.emit(f"  br label %{ur_hdr}")
        em.label(ur_done)
        up_sm = em.ssa("upsm")
        em.emit(f"  {up_sm} = getelementptr inbounds [{wy_rank} x float], [{wy_rank} x float] addrspace(3)* {sm_u}, i64 0, i64 {uk64}")
        em.emit(f"  store float {u_acc}, float addrspace(3)* {up_sm}, align 4")
        em.emit(f"  br label %{u_body}_end")
        em.label(f"{u_body}_end")
        em.emit(f"  {uk_n} = add nuw i32 {uk}, 32")
        em.emit(f"  br label %{u_hdr}")

        em.label(u_done)
        em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

        # Stage 2: s_new[r] = (is_first ? 0 : s[r] - sum_k left_buf[r,k]*u[k]) + b_in[r, dv]
        r_hdr = em.lbl("r_hdr")
        r_body = em.lbl("r_body")
        r_done = em.lbl("r_done")
        r_pred = em.cur_block
        em.emit(f"  br label %{r_hdr}")
        em.label(r_hdr)
        rr = em.ssa("rr")
        rr_n = em.ssa("rrn")
        em.emit(f"  {rr} = phi i32 [ %lane, %{r_pred} ], [ {rr_n}, %{r_body}_end ]")
        rr_ok = em.ssa("rrok")
        em.emit(f"  {rr_ok} = icmp ult i32 {rr}, {Dk}")
        em.emit(f"  br i1 {rr_ok}, label %{r_body}, label %{r_done}")
        em.label(r_body)
        rr64 = em.ssa("rr64")
        em.emit(f"  {rr64} = zext i32 {rr} to i64")

        wk_hdr = em.lbl("wk_hdr")
        wk_body = em.lbl("wk_body")
        wk_done = em.lbl("wk_done")
        wk_pred = em.cur_block
        em.emit(f"  br label %{wk_hdr}")
        em.label(wk_hdr)
        wk = em.ssa("wk")
        w_acc = em.ssa("wacc")
        wk_n = em.ssa("wkn")
        w_acc_n = em.ssa("waccn")
        em.emit(f"  {wk} = phi i32 [ 0, %{wk_pred} ], [ {wk_n}, %{wk_body} ]")
        em.emit(f"  {w_acc} = phi float [ 0.000000e+00, %{wk_pred} ], [ {w_acc_n}, %{wk_body} ]")
        wk_ok = em.ssa("wkok")
        em.emit(f"  {wk_ok} = icmp ult i32 {wk}, {wy_rank}")
        em.emit(f"  br i1 {wk_ok}, label %{wk_body}, label %{wk_done}")
        em.label(wk_body)
        wk64 = em.ssa("wk64")
        em.emit(f"  {wk64} = zext i32 {wk} to i64")
        u_p = em.ssa("up2")
        u_v = em.ssa("uv2")
        em.emit(f"  {u_p} = getelementptr inbounds [{wy_rank} x float], [{wy_rank} x float] addrspace(3)* {sm_u}, i64 0, i64 {wk64}")
        em.emit(f"  {u_v} = load float, float addrspace(3)* {u_p}, align 4")
        lw_r = em.ssa("lwr")
        lw_b = em.ssa("lwb")
        lw_i = em.ssa("lwi")
        em.emit(f"  {lw_r} = mul nuw i64 {rr64}, {wy_rank}")
        em.emit(f"  {lw_b} = add nuw i64 {wy_t_base}, {lw_r}")
        em.emit(f"  {lw_i} = add nuw i64 {lw_b}, {wk64}")
        lw_v = em.load_elem_f32(left_buf, lw_i, in_atom, "lw")
        wp = em.ssa("wp")
        em.emit(f"  {wp} = fmul fast float {lw_v}, {u_v}")
        em.emit(f"  {w_acc_n} = fadd fast float {w_acc}, {wp}")
        em.emit(f"  {wk_n} = add nuw i32 {wk}, 1")
        em.emit(f"  br label %{wk_hdr}")

        em.label(wk_done)
        sp2 = em.ssa("sp2")
        sv2 = em.ssa("sv2")
        trans_raw = em.ssa("traw")
        trans_v = em.ssa("tv")
        em.emit(f"  {sp2} = getelementptr inbounds [{Dk} x float], [{Dk} x float] addrspace(3)* {sm_s}, i64 0, i64 {rr64}")
        em.emit(f"  {sv2} = load float, float addrspace(3)* {sp2}, align 4")
        em.emit(f"  {trans_raw} = fsub fast float {sv2}, {w_acc}")
        em.emit(f"  {trans_v} = select i1 {is_first}, float 0.000000e+00, float {trans_raw}")
        b_ro = em.ssa("bro")
        b_rb = em.ssa("brb")
        b_ri = em.ssa("bri")
        em.emit(f"  {b_ro} = mul nuw i64 {rr64}, {Dv}")
        em.emit(f"  {b_rb} = add nuw i64 {s_t_base}, {b_ro}")
        em.emit(f"  {b_ri} = add nuw i64 {b_rb}, {dv64}")
        bv = em.load_elem_f32("%B_IN", b_ri, in_atom, "bin")
        s_new = em.ssa("snew")
        em.emit(f"  {s_new} = fadd fast float {trans_v}, {bv}")
        s_out = _emit_fused_epilogue_f32(em, s_new, plan, pfx="mwep")
        em.store_elem_f32("%S_OUT", b_ri, s_out, o_atom, "stso")
        np2 = em.ssa("np2")
        em.emit(f"  {np2} = getelementptr inbounds [{Dk} x float], [{Dk} x float] addrspace(3)* {sm_n}, i64 0, i64 {rr64}")
        em.emit(f"  store float {s_new}, float addrspace(3)* {np2}, align 4")
        em.emit(f"  br label %{r_body}_end")
        em.label(f"{r_body}_end")
        em.emit(f"  {rr_n} = add nuw i32 {rr}, 32")
        em.emit(f"  br label %{r_hdr}")
        em.label(r_done)
    else:
        # Dense matrix scan: s_new[r] = sum_c A[b, a_t, r, c] * s[c] + B[b, t_cur, r, dv]
        # (for reverse: A[b, t+1, c, r] transposed!)
        a_t_off = em.ssa("ato")
        a_t_base = em.ssa("atb")
        em.emit(f"  {a_t_off} = mul nuw i64 {a_t64}, {Dk * Dk}")
        em.emit(f"  {a_t_base} = add nuw i64 {a_b_base}, {a_t_off}")

        r_hdr = em.lbl("dr_hdr")
        r_body = em.lbl("dr_body")
        r_done = em.lbl("dr_done")
        r_pred = em.cur_block
        em.emit(f"  br label %{r_hdr}")
        em.label(r_hdr)
        rr = em.ssa("drr")
        rr_n = em.ssa("drrn")
        em.emit(f"  {rr} = phi i32 [ %lane, %{r_pred} ], [ {rr_n}, %{r_body}_end ]")
        rr_ok = em.ssa("drrok")
        em.emit(f"  {rr_ok} = icmp ult i32 {rr}, {Dk}")
        em.emit(f"  br i1 {rr_ok}, label %{r_body}, label %{r_done}")
        em.label(r_body)
        rr64 = em.ssa("drr64")
        em.emit(f"  {rr64} = zext i32 {rr} to i64")

        c_hdr = em.lbl("dc_hdr")
        c_body = em.lbl("dc_body")
        c_done = em.lbl("dc_done")
        c_pred = em.cur_block
        em.emit(f"  br label %{c_hdr}")
        em.label(c_hdr)
        cc = em.ssa("dcc")
        c_acc = em.ssa("dacc")
        cc_n = em.ssa("dccn")
        c_acc_n = em.ssa("daccn")
        em.emit(f"  {cc} = phi i32 [ 0, %{c_pred} ], [ {cc_n}, %{c_body} ]")
        em.emit(f"  {c_acc} = phi float [ 0.000000e+00, %{c_pred} ], [ {c_acc_n}, %{c_body} ]")
        cc_ok = em.ssa("dccok")
        em.emit(f"  {cc_ok} = icmp ult i32 {cc}, {Dk}")
        em.emit(f"  br i1 {cc_ok}, label %{c_body}, label %{c_done}")
        em.label(c_body)
        cc64 = em.ssa("dcc64")
        em.emit(f"  {cc64} = zext i32 {cc} to i64")
        sp = em.ssa("dsp")
        sv = em.ssa("dsv")
        em.emit(f"  {sp} = getelementptr inbounds [{Dk} x float], [{Dk} x float] addrspace(3)* {sm_s}, i64 0, i64 {cc64}")
        em.emit(f"  {sv} = load float, float addrspace(3)* {sp}, align 4")
        if is_rev:
            # Transposed A[c, r]
            ar_o = em.ssa("aro")
            ar_b = em.ssa("arb")
            ar_i = em.ssa("ari")
            em.emit(f"  {ar_o} = mul nuw i64 {cc64}, {Dk}")
            em.emit(f"  {ar_b} = add nuw i64 {a_t_base}, {ar_o}")
            em.emit(f"  {ar_i} = add nuw i64 {ar_b}, {rr64}")
        else:
            ar_o = em.ssa("aro")
            ar_b = em.ssa("arb")
            ar_i = em.ssa("ari")
            em.emit(f"  {ar_o} = mul nuw i64 {rr64}, {Dk}")
            em.emit(f"  {ar_b} = add nuw i64 {a_t_base}, {ar_o}")
            em.emit(f"  {ar_i} = add nuw i64 {ar_b}, {cc64}")
        av = em.load_elem_f32("%A_MAT", ar_i, in_atom, "da")
        dp = em.ssa("dp")
        em.emit(f"  {dp} = fmul fast float {av}, {sv}")
        em.emit(f"  {c_acc_n} = fadd fast float {c_acc}, {dp}")
        em.emit(f"  {cc_n} = add nuw i32 {cc}, 1")
        em.emit(f"  br label %{c_hdr}")

        em.label(c_done)
        trans_v = em.ssa("dtv")
        em.emit(f"  {trans_v} = select i1 {is_first}, float 0.000000e+00, float {c_acc}")
        b_ro = em.ssa("dbro")
        b_rb = em.ssa("dbrb")
        b_ri = em.ssa("dbri")
        em.emit(f"  {b_ro} = mul nuw i64 {rr64}, {Dv}")
        em.emit(f"  {b_rb} = add nuw i64 {s_t_base}, {b_ro}")
        em.emit(f"  {b_ri} = add nuw i64 {b_rb}, {dv64}")
        bv = em.load_elem_f32("%B_IN", b_ri, in_atom, "dbin")
        s_new = em.ssa("dsnew")
        em.emit(f"  {s_new} = fadd fast float {trans_v}, {bv}")
        s_out = _emit_fused_epilogue_f32(em, s_new, plan, pfx="mdep")
        em.store_elem_f32("%S_OUT", b_ri, s_out, o_atom, "dstso")
        np2 = em.ssa("dnp2")
        em.emit(f"  {np2} = getelementptr inbounds [{Dk} x float], [{Dk} x float] addrspace(3)* {sm_n}, i64 0, i64 {rr64}")
        em.emit(f"  store float {s_new}, float addrspace(3)* {np2}, align 4")
        em.emit(f"  br label %{r_body}_end")
        em.label(f"{r_body}_end")
        em.emit(f"  {rr_n} = add nuw i32 {rr}, 32")
        em.emit(f"  br label %{r_hdr}")
        em.label(r_done)

    # Synchronize and copy sm_n -> sm_s before next step
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
    cp_hdr = em.lbl("cp_hdr")
    cp_body = em.lbl("cp_body")
    cp_pred = em.cur_block
    em.emit(f"  br label %{cp_hdr}")
    em.label(cp_hdr)
    cr = em.ssa("cr")
    cr_n = em.ssa("crn")
    em.emit(f"  {cr} = phi i32 [ %lane, %{cp_pred} ], [ {cr_n}, %{cp_body} ]")
    cr_ok = em.ssa("crok")
    em.emit(f"  {cr_ok} = icmp ult i32 {cr}, {Dk}")
    em.emit(f"  br i1 {cr_ok}, label %{cp_body}, label %{t_body}_latch")
    em.label(cp_body)
    cr64 = em.ssa("cr64")
    c_np = em.ssa("cnp")
    c_nv = em.ssa("cnv")
    c_sp = em.ssa("csp")
    em.emit(f"  {cr64} = zext i32 {cr} to i64")
    em.emit(f"  {c_np} = getelementptr inbounds [{Dk} x float], [{Dk} x float] addrspace(3)* {sm_n}, i64 0, i64 {cr64}")
    em.emit(f"  {c_nv} = load float, float addrspace(3)* {c_np}, align 4")
    em.emit(f"  {c_sp} = getelementptr inbounds [{Dk} x float], [{Dk} x float] addrspace(3)* {sm_s}, i64 0, i64 {cr64}")
    em.emit(f"  store float {c_nv}, float addrspace(3)* {c_sp}, align 4")
    em.emit(f"  {cr_n} = add nuw i32 {cr}, 32")
    em.emit(f"  br label %{cp_hdr}")

    em.label(f"{t_body}_latch")
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
    em.emit(f"  {step_n} = add nuw i32 {step}, 1")
    em.emit(f"  br label %{t_hdr}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


# ---------------------------------------------------------------------------
# 5b. Hardware Matrix Acceleration (air.simdgroup_matrix_8x8)
# ---------------------------------------------------------------------------


def _log2_pow2(val: int) -> int:
    if val <= 0 or (val & (val - 1)) != 0:
        raise ValueError(f"Expected positive power of 2, got {val}")
    return val.bit_length() - 1


def _emit_udiv_urem_const(
    em: _AirFuncEmitter,
    val_var: str,
    denom: int,
    pfx: str,
) -> tuple[str, str]:
    """Emit unsigned ``(val // denom, val % denom)`` using shifts/masks for powers of 2."""
    d = int(denom)
    if d <= 1:
        return "0", val_var
    if (d & (d - 1)) == 0:
        sh = _log2_pow2(d)
        q = em.ssa(f"{pfx}_q")
        r = em.ssa(f"{pfx}_r")
        em.emit(f"  {q} = lshr i32 {val_var}, {sh}")
        em.emit(f"  {r} = and i32 {val_var}, {d - 1}")
        return q, r
    q = em.ssa(f"{pfx}_q")
    r = em.ssa(f"{pfx}_r")
    em.emit(f"  {q} = udiv i32 {val_var}, {d}")
    em.emit(f"  {r} = urem i32 {val_var}, {d}")
    return q, r


def _emit_gated_act_f32(
    em: _AirFuncEmitter,
    gate_val: str,
    up_val: str,
    act_kind: str,
    pfx: str,
) -> str:
    """Emit fused SwiGLU (``silu(gate) * up``) or GeGLU (``gelu(gate) * up``)."""
    base_act = "silu" if act_kind == "swiglu" else "gelu"
    ir_txt, g_act = _emit_scalar_epilogue_f32(
        gate_val, EpilogueSpec(act=base_act), pfx=em.ssa(f"{pfx}_g")[1:]
    )
    em.emit_block(ir_txt)
    out = em.ssa(f"{pfx}_glu")
    em.emit(f"  {out} = fmul fast float {g_act}, {up_val}")
    return out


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
    v_ld = C_tile // 4
    total_chunks = R * 4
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
        n_ch = total_chunks // max_wg
        r_step = max_wg // 4
        c0 = em.ssa(f"{pfx}_c0")
        c_loc = em.ssa(f"{pfx}_c")
        c64 = em.ssa(f"{pfx}_c64")
        rb = em.ssa(f"{pfx}_rb")
        c_base = em.ssa(f"{pfx}_cb")
        em.emit(f"  {c0} = and i32 %tid, 3")
        em.emit(f"  {c_loc} = shl nuw i32 {c0}, {_log2_pow2(v_ld)}")
        em.emit(f"  {c64} = zext i32 {c_loc} to i64")
        em.emit(f"  {rb} = lshr i32 %tid, 2")
        em.emit(f"  {c_base} = add nuw i64 {col0_64_var}, {c64}")
        for ci in range(n_ch):
            rv = rb if ci == 0 else em.ssa(f"{pfx}_r{ci}")
            if ci > 0:
                em.emit(f"  {rv} = add nuw i32 {rb}, {ci * r_step}")
            r64 = em.ssa(f"{pfx}_r64_{ci}")
            so = em.ssa(f"{pfx}_so_{ci}")
            si = em.ssa(f"{pfx}_si_{ci}")
            sp = em.ssa(f"{pfx}_sp_{ci}")
            spv = em.ssa(f"{pfx}_spv_{ci}")
            gr = em.ssa(f"{pfx}_gr_{ci}")
            em.emit(f"  {r64} = zext i32 {rv} to i64")
            em.emit(f"  {so} = mul nuw i64 {r64}, {LD}")
            em.emit(f"  {si} = add nuw i64 {so}, {c64}")
            em.emit(
                f"  {sp} = getelementptr inbounds [{sm_elems} x bfloat], "
                f"[{sm_elems} x bfloat] addrspace(3)* {sm_sym}, i64 0, i64 {si}"
            )
            em.emit(f"  {spv} = bitcast bfloat addrspace(3)* {sp} to <{v_ld} x bfloat> addrspace(3)*")
            em.emit(f"  {gr} = add nuw i32 {row0_var}, {rv}")
            if pred_r:
                ok = em.ssa(f"{pfx}_ok_{ci}")
                ld_b = em.lbl(f"{pfx}_ld_{ci}")
                zr_b = em.lbl(f"{pfx}_zr_{ci}")
                dn_b = em.lbl(f"{pfx}_dn_{ci}")
                em.emit(f"  {ok} = icmp ult i32 {gr}, {row_lim}")
                em.emit(f"  br i1 {ok}, label %{ld_b}, label %{zr_b}")
                em.label(ld_b)
                gr64 = em.ssa(f"{pfx}_gr64_{ci}")
                go0 = em.ssa(f"{pfx}_go0_{ci}")
                go1 = em.ssa(f"{pfx}_go1_{ci}")
                go = em.ssa(f"{pfx}_go_{ci}")
                gp = em.ssa(f"{pfx}_gp_{ci}")
                gpv = em.ssa(f"{pfx}_gpv_{ci}")
                gv = em.ssa(f"{pfx}_gv_{ci}")
                em.emit(f"  {gr64} = zext i32 {gr} to i64")
                em.emit(f"  {go0} = mul nuw i64 {gr64}, {s_r}")
                em.emit(f"  {go1} = add nuw i64 {batch_off64}, {go0}")
                em.emit(f"  {go} = add nuw i64 {go1}, {c_base}")
                em.emit(f"  {gp} = getelementptr inbounds bfloat, bfloat addrspace(1)* {src_buf}, i64 {go}")
                em.emit(f"  {gpv} = bitcast bfloat addrspace(1)* {gp} to <{v_ld} x bfloat> addrspace(1)*")
                em.emit(
                    f"  {gv} = load <{v_ld} x bfloat>, <{v_ld} x bfloat> addrspace(1)* {gpv}, align {al_g}"
                )
                em.emit(
                    f"  store <{v_ld} x bfloat> {gv}, <{v_ld} x bfloat> addrspace(3)* {spv}, align {al_s}"
                )
                em.emit(f"  br label %{dn_b}")
                em.label(zr_b)
                em.emit(
                    f"  store <{v_ld} x bfloat> zeroinitializer, <{v_ld} x bfloat> addrspace(3)* {spv}, align {al_s}"
                )
                em.emit(f"  br label %{dn_b}")
                em.label(dn_b)
            else:
                gr64 = em.ssa(f"{pfx}_gr64_{ci}")
                go0 = em.ssa(f"{pfx}_go0_{ci}")
                go1 = em.ssa(f"{pfx}_go1_{ci}")
                go = em.ssa(f"{pfx}_go_{ci}")
                gp = em.ssa(f"{pfx}_gp_{ci}")
                gpv = em.ssa(f"{pfx}_gpv_{ci}")
                gv = em.ssa(f"{pfx}_gv_{ci}")
                em.emit(f"  {gr64} = zext i32 {gr} to i64")
                em.emit(f"  {go0} = mul nuw i64 {gr64}, {s_r}")
                em.emit(f"  {go1} = add nuw i64 {batch_off64}, {go0}")
                em.emit(f"  {go} = add nuw i64 {go1}, {c_base}")
                em.emit(f"  {gp} = getelementptr inbounds bfloat, bfloat addrspace(1)* {src_buf}, i64 {go}")
                em.emit(f"  {gpv} = bitcast bfloat addrspace(1)* {gp} to <{v_ld} x bfloat> addrspace(1)*")
                em.emit(
                    f"  {gv} = load <{v_ld} x bfloat>, <{v_ld} x bfloat> addrspace(1)* {gpv}, align {al_g}"
                )
                em.emit(
                    f"  store <{v_ld} x bfloat> {gv}, <{v_ld} x bfloat> addrspace(3)* {spv}, align {al_s}"
                )
        return

    # General strided / FP32-converting / K-predicated copy
    total_el = R * C_tile
    n_el = (total_el + max_wg - 1) // max_wg
    need_idx_guard = (total_el % max_wg) != 0
    r_sh = _log2_pow2(R)
    c_sh = _log2_pow2(C_tile)
    lty, _, al = _atom_llvm_ty(src_atom)

    for ci in range(n_el):
        idx_v = "%tid" if ci == 0 else em.ssa(f"{pfx}_i{ci}")
        if ci > 0:
            em.emit(f"  {idx_v} = add nuw i32 %tid, {ci * max_wg}")
        done_el: str | None = None
        if need_idx_guard:
            in_el = em.ssa(f"{pfx}_inel_{ci}")
            do_el = em.lbl(f"{pfx}_doel_{ci}")
            done_el = em.lbl(f"{pfx}_dnel_{ci}")
            em.emit(f"  {in_el} = icmp ult i32 {idx_v}, {total_el}")
            em.emit(f"  br i1 {in_el}, label %{do_el}, label %{done_el}")
            em.label(do_el)

        r_loc = em.ssa(f"{pfx}_r{ci}")
        c_loc = em.ssa(f"{pfx}_c{ci}")
        if s_r == 1 and s_c != 1:
            em.emit(f"  {r_loc} = and i32 {idx_v}, {R - 1}")
            em.emit(f"  {c_loc} = lshr i32 {idx_v}, {r_sh}")
        else:
            em.emit(f"  {r_loc} = lshr i32 {idx_v}, {c_sh}")
            em.emit(f"  {c_loc} = and i32 {idx_v}, {C_tile - 1}")
        r64 = em.ssa(f"{pfx}_r64_{ci}")
        c64 = em.ssa(f"{pfx}_c64_{ci}")
        so = em.ssa(f"{pfx}_so_{ci}")
        si = em.ssa(f"{pfx}_si_{ci}")
        sp = em.ssa(f"{pfx}_sp_{ci}")
        gr = em.ssa(f"{pfx}_gr_{ci}")
        gc = em.ssa(f"{pfx}_gc_{ci}")
        em.emit(f"  {r64} = zext i32 {r_loc} to i64")
        em.emit(f"  {c64} = zext i32 {c_loc} to i64")
        em.emit(f"  {so} = mul nuw i64 {r64}, {LD}")
        em.emit(f"  {si} = add nuw i64 {so}, {c64}")
        em.emit(
            f"  {sp} = getelementptr inbounds [{sm_elems} x bfloat], "
            f"[{sm_elems} x bfloat] addrspace(3)* {sm_sym}, i64 0, i64 {si}"
        )
        em.emit(f"  {gr} = add nuw i32 {row0_var}, {r_loc}")
        em.emit(f"  {gc} = add nuw i32 {col0_var}, {c_loc}")

        ok_cond: str | None = None
        if pred_r:
            ok_r = em.ssa(f"{pfx}_okr_{ci}")
            em.emit(f"  {ok_r} = icmp ult i32 {gr}, {row_lim}")
            ok_cond = ok_r
        if pred_c:
            ok_c = em.ssa(f"{pfx}_okc_{ci}")
            em.emit(f"  {ok_c} = icmp ult i32 {gc}, {col_lim}")
            if ok_cond is None:
                ok_cond = ok_c
            else:
                ok_both = em.ssa(f"{pfx}_okb_{ci}")
                em.emit(f"  {ok_both} = and i1 {ok_cond}, {ok_c}")
                ok_cond = ok_both

        def _emit_load_store_bf(tag: str) -> None:
            gr64 = em.ssa(f"{tag}_gr64")
            gc64 = em.ssa(f"{tag}_gc64")
            em.emit(f"  {gr64} = zext i32 {gr} to i64")
            em.emit(f"  {gc64} = zext i32 {gc} to i64")
            if s_r == 1:
                go0 = gr64
            else:
                go0 = em.ssa(f"{tag}_go0")
                em.emit(f"  {go0} = mul nuw i64 {gr64}, {s_r}")
            if s_c == 1:
                go1 = gc64
            else:
                go1 = em.ssa(f"{tag}_go1")
                em.emit(f"  {go1} = mul nuw i64 {gc64}, {s_c}")
            go2 = em.ssa(f"{tag}_go2")
            go = em.ssa(f"{tag}_go")
            gp = em.ssa(f"{tag}_gp")
            gv = em.ssa(f"{tag}_gv")
            em.emit(f"  {go2} = add nuw i64 {go0}, {go1}")
            em.emit(f"  {go} = add nuw i64 {batch_off64}, {go2}")
            em.emit(f"  {gp} = getelementptr inbounds {lty}, {lty} addrspace(1)* {src_buf}, i64 {go}")
            em.emit(f"  {gv} = load {lty}, {lty} addrspace(1)* {gp}, align {al}")
            if src_atom == TensorAtom.FP32:
                bf = em.ssa(f"{tag}_bf")
                em.emit(f"  {bf} = fptrunc float {gv} to bfloat")
                em.emit(f"  store bfloat {bf}, bfloat addrspace(3)* {sp}, align 2")
            else:
                em.emit(f"  store bfloat {gv}, bfloat addrspace(3)* {sp}, align 2")

        if ok_cond is not None:
            ld_b = em.lbl(f"{pfx}_sld_{ci}")
            zr_b = em.lbl(f"{pfx}_szr_{ci}")
            dn_b = em.lbl(f"{pfx}_sdn_{ci}")
            em.emit(f"  br i1 {ok_cond}, label %{ld_b}, label %{zr_b}")
            em.label(ld_b)
            _emit_load_store_bf(f"{pfx}_s{ci}")
            em.emit(f"  br label %{dn_b}")
            em.label(zr_b)
            em.emit(f"  store bfloat 0xR0000, bfloat addrspace(3)* {sp}, align 2")
            em.emit(f"  br label %{dn_b}")
            em.label(dn_b)
        else:
            _emit_load_store_bf(f"{pfx}_s{ci}")

        if done_el is not None:
            em.emit(f"  br label %{done_el}")
            em.label(done_el)


def _select_sg8x8_gemm_tile(M: int, N: int) -> tuple[int, int, int]:
    """Select ``(BM, BN, nsg)`` for Apple M5 Max ``simdgroup_matrix_8x8`` GEMM."""
    if M <= 16 and N <= 16:
        return 16, 16, 1
    if M <= 16:
        return 16, 32, 1
    if N <= 16:
        return 32, 16, 1
    if M >= 512 and N >= 512:
        return 64, 64, 4
    if M <= 32 or N <= 32:
        return 32, 32, 1
    # 32x32 (nsg=1) keeps all 40 Apple M5 Max GPU cores saturated for 64..256 tiles
    if M <= 256 and N <= 256:
        return 32, 32, 1
    return 32, 64, 2


def _lower_c0_contract_sg8x8_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str, int, int]:
    """Lower ``ALG_C0_COMM`` ``ContractNode`` using Apple ``air.simdgroup_matrix_8x8`` hardware MMA."""
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"C0 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)

    a_atom = cn.lhs.primary_atom
    b_atom = cn.rhs.primary_atom
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else TensorAtom.BF16
    )
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, b_dty, _ = _atom_llvm_ty(b_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    a_st = cn.lhs.layout.strides
    b_st = cn.rhs.layout.strides
    o_st = (
        prog.epilogue.out_type.layout.strides
        if prog.epilogue.out_type is not None
        else (M * N, N, 1)
    )
    sa_b, sa_m, sa_k = (
        a_st[-3] if len(a_st) >= 3 else M * K,
        a_st[-2] if len(a_st) >= 2 else K,
        a_st[-1],
    )
    sb_b, sb_n, sb_k = (
        b_st[-3] if len(b_st) >= 3 else N * K,
        b_st[-2] if len(b_st) >= 2 else K,
        b_st[-1],
    )
    so_b, so_m, so_n = (
        o_st[-3] if len(o_st) >= 3 else M * N,
        o_st[-2] if len(o_st) >= 2 else N,
        o_st[-1],
    )

    BM, BN, nsg = _select_sg8x8_gemm_tile(M, N)
    max_wg = nsg * 32
    BK = 32 if (K >= 32 and (K % 32) == 0) else (16 if (K >= 16 and (K % 16) == 0) else 8)
    LD = BK + 8
    pred_m = (M % BM) != 0
    pred_n = (N % BN) != 0
    pred_k = (K % BK) != 0
    pred = pred_m or pred_n

    if nsg == 1:
        sg_m, sg_n = 1, 1
    elif nsg == 2:
        sg_m, sg_n = (2, 1) if BM > BN else (1, 2)
    else:
        sg_m, sg_n = 2, 2
    tm = BM // sg_m
    tn = BN // sg_n
    mr = tm // 8
    nr = tn // 8
    k_steps = BK // 8

    dyn_args_l: list[tuple[str, str, str]] = [
        ("buf_r", a_dty, "A"),
        ("buf_r", b_dty, "B"),
        ("buf_w", o_dty, "O"),
    ]
    if plan.has_bias:
        dyn_args_l.append(("buf_r", "float", "BIAS"))
    if plan.has_residual:
        dyn_args_l.append(("buf_r", o_dty, "RES"))
    dyn_args_l.extend([("tid", "", "tid"), ("group_u3", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    smA_elems = max(BM * LD, nsg * 128)
    smB_elems = BN * LD
    smA = em.add_tg_array("sg_sma", smA_elems, "bfloat")
    smB = em.add_tg_array("sg_smb", smB_elems, "bfloat")

    em.emit("  %gx = extractelement <3 x i32> %group, i64 0")
    em.emit("  %gy = extractelement <3 x i32> %group, i64 1")
    em.emit("  %gz = extractelement <3 x i32> %group, i64 2")

    b_ok = em.ssa("bok")
    do_blk = em.lbl("do_blk")
    ret_blk = em.lbl("ret")
    em.emit(f"  {b_ok} = icmp ult i32 %gz, {B}")
    em.emit(f"  br i1 {b_ok}, label %{do_blk}, label %{ret_blk}")

    em.label(do_blk)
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
    em.emit("  %sg_m0_64 = zext i32 %sg_m0 to i64")
    em.emit("  %sg_n0_64 = zext i32 %sg_n0 to i64")
    em.emit(f"  %sg_a_base = mul nuw i64 %sg_m0_64, {LD}")
    em.emit(f"  %sg_b_base = mul nuw i64 %sg_n0_64, {LD}")

    boff_a = em.linear_offset_i64([("%gz", sa_b)], "ba")
    boff_b = em.linear_offset_i64([("%gz", sb_b)], "bb")
    boff_o = em.linear_offset_i64([("%gz", so_b)], "bo")

    init_c: dict[tuple[int, int], str] = {}
    for mi in range(mr):
        for ni in range(nr):
            cv = em.ssa(f"c0_{mi}_{ni}")
            em.emit(
                f"  {cv} = tail call fast <64 x float> "
                f"@air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00) #15"
            )
            init_c[(mi, ni)] = cv

    kloop = em.lbl("kloop")
    ksync = em.lbl("k_sync")
    epilogue = em.lbl("epilogue")
    pre_blk = em.cur_block
    em.emit(f"  br label %{kloop}")

    em.label(kloop)
    kb = em.ssa("kb")
    kb_n = em.ssa("kbn")
    em.emit(f"  {kb} = phi i32 [ 0, %{pre_blk} ], [ {kb_n}, %{ksync} ]")
    phi_c: dict[tuple[int, int], str] = {}
    fin_c: dict[tuple[int, int], str] = {}
    for mi in range(mr):
        for ni in range(nr):
            p_v = em.ssa(f"c_{mi}_{ni}_s0")
            f_v = em.ssa(f"c_{mi}_{ni}_sf")
            phi_c[(mi, ni)] = p_v
            fin_c[(mi, ni)] = f_v
            em.emit(f"  {p_v} = phi <64 x float> [ {init_c[(mi, ni)]}, %{pre_blk} ], [ {f_v}, %{ksync} ]")

    kb64 = em.ssa("kb64")
    em.emit(f"  {kb64} = zext i32 {kb} to i64")

    _emit_sg8x8_tg_tile_copy(
        em,
        pfx="la",
        src_buf="%A",
        src_atom=a_atom,
        batch_off64=boff_a,
        row0_var="%row0",
        col0_var=kb,
        col0_64_var=kb64,
        R=BM,
        C_tile=BK,
        LD=LD,
        sm_sym=smA,
        sm_elems=smA_elems,
        max_wg=max_wg,
        row_lim=M,
        col_lim=K,
        pred_r=pred_m,
        pred_c=pred_k,
        s_r=sa_m,
        s_c=sa_k,
        s_b=sa_b,
    )
    _emit_sg8x8_tg_tile_copy(
        em,
        pfx="lb",
        src_buf="%B",
        src_atom=b_atom,
        batch_off64=boff_b,
        row0_var="%col0",
        col0_var=kb,
        col0_64_var=kb64,
        R=BN,
        C_tile=BK,
        LD=LD,
        sm_sym=smB,
        sm_elems=smB_elems,
        max_wg=max_wg,
        row_lim=N,
        col_lim=K,
        pred_r=pred_n,
        pred_c=pred_k,
        s_r=sb_n,
        s_c=sb_k,
        s_b=sb_b,
    )
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    cur_c = dict(phi_c)
    for ks in range(k_steps):
        kk = ks * 8
        ma_vars: list[str] = []
        mb_vars: list[str] = []
        for mi in range(mr):
            off = em.ssa(f"mao_{ks}_{mi}")
            ptr = em.ssa(f"map_{ks}_{mi}")
            ma = em.ssa(f"ma_{ks}_{mi}")
            em.emit(f"  {off} = add nuw i64 %sg_a_base, {mi * 8 * LD + kk}")
            em.emit(
                f"  {ptr} = getelementptr inbounds [{smA_elems} x bfloat], "
                f"[{smA_elems} x bfloat] addrspace(3)* {smA}, i64 0, i64 {off}"
            )
            em.emit(
                f"  {ma} = tail call fast <64 x bfloat> "
                f"@air.simdgroup_matrix_8x8_load.v64bf16.p3bf16("
                f"bfloat addrspace(3)* nocapture readonly {ptr}, "
                f"<2 x i64> <i64 {LD}, i64 8>, <2 x i64> <i64 1, i64 {LD}>, "
                f"<2 x i64> zeroinitializer) #17"
            )
            ma_vars.append(ma)
        for ni in range(nr):
            off = em.ssa(f"mbo_{ks}_{ni}")
            ptr = em.ssa(f"mbp_{ks}_{ni}")
            mb_v = em.ssa(f"mb_{ks}_{ni}")
            em.emit(f"  {off} = add nuw i64 %sg_b_base, {ni * 8 * LD + kk}")
            em.emit(
                f"  {ptr} = getelementptr inbounds [{smB_elems} x bfloat], "
                f"[{smB_elems} x bfloat] addrspace(3)* {smB}, i64 0, i64 {off}"
            )
            em.emit(
                f"  {mb_v} = tail call fast <64 x bfloat> "
                f"@air.simdgroup_matrix_8x8_load.v64bf16.p3bf16("
                f"bfloat addrspace(3)* nocapture readonly {ptr}, "
                f"<2 x i64> <i64 8, i64 {LD}>, <2 x i64> <i64 {LD}, i64 1>, "
                f"<2 x i64> zeroinitializer) #17"
            )
            mb_vars.append(mb_v)
        for mi in range(mr):
            for ni in range(nr):
                nxt = fin_c[(mi, ni)] if ks == k_steps - 1 else em.ssa(f"c_{mi}_{ni}_s{ks + 1}")
                em.emit(
                    f"  {nxt} = tail call fast <64 x float> "
                    f"@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32("
                    f"<64 x bfloat> {ma_vars[mi]}, <64 x bfloat> {mb_vars[ni]}, "
                    f"<64 x float> {cur_c[(mi, ni)]}) #15"
                )
                cur_c[(mi, ni)] = nxt

    em.emit(f"  {kb_n} = add nuw i32 {kb}, {BK}")
    kmore = em.ssa("kmore")
    em.emit(f"  {kmore} = icmp ult i32 {kb_n}, {K}")
    em.emit(f"  br i1 {kmore}, label %{ksync}, label %{epilogue}")

    em.label(ksync)
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
    em.emit(f"  br label %{kloop}")

    em.label(epilogue)
    fast_direct_store = (
        (not pred)
        and (not plan.has_bias)
        and (not plan.has_residual)
        and (o_atom == TensorAtom.BF16)
        and (so_n == 1)
    )
    if fast_direct_store:
        em.emit("  %y_sg_m = add nuw i32 %row0, %sg_m0")
        em.emit("  %y_sg_n = add nuw i32 %col0, %sg_n0")
        em.emit("  %y_sg_m64 = zext i32 %y_sg_m to i64")
        em.emit("  %y_sg_n64 = zext i32 %y_sg_n to i64")
        em.emit(f"  %y_base0 = mul nuw i64 %y_sg_m64, {so_m}")
        em.emit("  %y_base1 = add nuw i64 %y_base0, %y_sg_n64")
        em.emit(f"  %y_base = add nuw i64 {boff_o}, %y_base1")
        for mi in range(mr):
            for ni in range(nr):
                tag = f"e_{mi}_{ni}"
                c_v = fin_c[(mi, ni)]
                tile_off = mi * 8 * so_m + ni * 8
                toff = em.ssa(f"{tag}_off")
                yp = em.ssa(f"{tag}_yp")
                f0 = em.ssa(f"{tag}_f0")
                f1 = em.ssa(f"{tag}_f1")
                em.emit(f"  {toff} = add nuw i64 %y_base, {tile_off}")
                em.emit(f"  {yp} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 {toff}")
                em.emit(f"  {f0} = extractelement <64 x float> {c_v}, i64 0")
                em.emit(f"  {f1} = extractelement <64 x float> {c_v}, i64 1")
                for mci, mnode in enumerate(maps):
                    f0 = _emit_map_coord_value_f32(em, mnode, f0, f"{tag}_m0_{mci}")
                    f1 = _emit_map_coord_value_f32(em, mnode, f1, f"{tag}_m1_{mci}")
                f0 = _emit_fused_epilogue_f32(em, f0, plan, pfx=f"{tag}_ep0")
                f1 = _emit_fused_epilogue_f32(em, f1, plan, pfx=f"{tag}_ep1")
                b0 = em.ssa(f"{tag}_b0")
                b1 = em.ssa(f"{tag}_b1")
                d0 = em.ssa(f"{tag}_d0")
                d1 = em.ssa(f"{tag}_d1")
                em.emit(f"  {b0} = fptrunc float {f0} to bfloat")
                em.emit(f"  {b1} = fptrunc float {f1} to bfloat")
                em.emit(f"  {d0} = insertelement <64 x bfloat> undef, bfloat {b0}, i64 0")
                em.emit(f"  {d1} = insertelement <64 x bfloat> {d0}, bfloat {b1}, i64 1")
                em.emit(
                    f"  tail call void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16("
                    f"<64 x bfloat> {d1}, bfloat addrspace(1)* nocapture writeonly {yp}, "
                    f"<2 x i64> <i64 {so_m}, i64 8>, <2 x i64> <i64 1, i64 {so_m}>, "
                    f"<2 x i64> zeroinitializer) #18"
                )
    else:
        em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
        em.emit(f"  %sma_f = bitcast [{smA_elems} x bfloat] addrspace(3)* {smA} to float addrspace(3)*")
        em.emit("  %sg_c_off = shl nuw i64 %sg64, 6")
        em.emit("  %smc_sg = getelementptr inbounds float, float addrspace(3)* %sma_f, i64 %sg_c_off")
        em.emit("  %l_r0 = lshr i32 %lane, 3")
        em.emit("  %l_c0 = and i32 %lane, 7")
        em.emit("  %l_r1 = add nuw i32 %l_r0, 4")
        em.emit("  %lane64 = zext i32 %lane to i64")
        em.emit("  %lane64_hi = add nuw i64 %lane64, 32")
        em.emit("  %y_sg_m = add nuw i32 %row0, %sg_m0")
        em.emit("  %y_sg_n = add nuw i32 %col0, %sg_n0")

        for mi in range(mr):
            for ni in range(nr):
                tag = f"tg_{mi}_{ni}"
                c_v = fin_c[(mi, ni)]
                em.emit(
                    f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32("
                    f"<64 x float> {c_v}, float addrspace(3)* nocapture writeonly %smc_sg, "
                    f"<2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, "
                    f"<2 x i64> zeroinitializer) #18"
                )
                em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
                for half_i, (lr_v, lidx_v) in enumerate((("%l_r0", "%lane64"), ("%l_r1", "%lane64_hi"))):
                    ht = f"{tag}_h{half_i}"
                    r0 = em.ssa(f"{ht}_r0")
                    gm = em.ssa(f"{ht}_gm")
                    c0 = em.ssa(f"{ht}_c0")
                    gn = em.ssa(f"{ht}_gn")
                    mok = em.ssa(f"{ht}_mok")
                    nok = em.ssa(f"{ht}_nok")
                    ok = em.ssa(f"{ht}_ok")
                    st_b = em.lbl(f"{ht}_st")
                    nx_b = em.lbl(f"{ht}_nx")
                    em.emit(f"  {r0} = add nuw i32 %y_sg_m, {mi * 8}")
                    em.emit(f"  {gm} = add nuw i32 {r0}, {lr_v}")
                    em.emit(f"  {c0} = add nuw i32 %y_sg_n, {ni * 8}")
                    em.emit(f"  {gn} = add nuw i32 {c0}, %l_c0")
                    em.emit(f"  {mok} = icmp ult i32 {gm}, {M}")
                    em.emit(f"  {nok} = icmp ult i32 {gn}, {N}")
                    em.emit(f"  {ok} = and i1 {mok}, {nok}")
                    em.emit(f"  br i1 {ok}, label %{st_b}, label %{nx_b}")
                    em.label(st_b)
                    sp = em.ssa(f"{ht}_sp")
                    fv = em.ssa(f"{ht}_fv")
                    em.emit(f"  {sp} = getelementptr inbounds float, float addrspace(3)* %smc_sg, i64 {lidx_v}")
                    em.emit(f"  {fv} = load float, float addrspace(3)* {sp}, align 4")
                    for mci, mnode in enumerate(maps):
                        fv = _emit_map_coord_value_f32(em, mnode, fv, f"{ht}_mc{mci}")
                    o_idx = em.linear_offset_i64([("%gz", so_b), (gm, so_m), (gn, so_n)], f"{ht}_oi")
                    bias_idx = em.linear_offset_i64([(gn, 1)], f"{ht}_bi") if plan.has_bias else None
                    fv = _emit_fused_epilogue_f32(
                        em,
                        fv,
                        plan,
                        bias_buf="%BIAS" if plan.has_bias else None,
                        bias_idx64=bias_idx,
                        bias_atom=TensorAtom.FP32,
                        res_buf="%RES" if plan.has_residual else None,
                        res_idx64=o_idx if plan.has_residual else None,
                        res_atom=o_atom,
                        pfx=f"{ht}_ep",
                    )
                    em.store_elem_f32("%O", o_idx, fv, o_atom, f"{ht}_so")
                    em.emit(f"  br label %{nx_b}")
                    em.label(nx_b)
                em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    em.emit(f"  br label %{ret_blk}")
    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", max_wg, dyn_args)
    return spec, em.finalize_function(dyn_args, fn_attr="#16"), BM, BN


def _lower_c1_online_softmax_sg8x8_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str, int, int]:
    """Lower ``ALG_C1_LIFTED`` ``online_softmax`` using ``air.simdgroup_matrix_8x8`` for both ``QK^T`` and ``PV``."""
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"online_softmax program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None

    B = int(prog.batch)
    Q_len = int(qk_node.m)
    KV_len = int(qk_node.n)
    D_k = int(qk_node.k)
    D_v = int(pv_node.n)
    save_lse = bool(
        dict(prog.epilogue.params).get("save_lse", dict(prog.metadata).get("save_lse", False))
    )

    q_atom = qk_node.lhs.primary_atom
    k_atom = qk_node.rhs.primary_atom
    v_atom = pv_node.rhs.primary_atom
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else TensorAtom.BF16
    )
    _, q_dty, _ = _atom_llvm_ty(q_atom)
    _, k_dty, _ = _atom_llvm_ty(k_atom)
    _, v_dty, _ = _atom_llvm_ty(v_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    nsg = 4 if Q_len >= 32 else (2 if Q_len >= 16 else 1)
    BQ = nsg * 8
    max_wg = nsg * 32
    BKV = 32 if KV_len >= 32 else (16 if KV_len >= 16 else 8)
    n_kv_8 = BKV // 8
    BK_d = 32 if D_k >= 32 else (16 if D_k >= 16 else 8)
    BV_d = 32 if D_v >= 32 else (16 if D_v >= 16 else 8)
    D_v_pad = ((D_v + 7) // 8) * 8
    n_dv_8 = D_v_pad // 8

    LD_d = BK_d + 8
    LD_p = BKV + 8
    LD_v = BV_d + 8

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
    smQ_elems = BQ * LD_d
    smK_elems = BKV * LD_d
    smV_elems = BKV * LD_v
    smP_elems = BQ * LD_p
    smS_elems = nsg * n_kv_8 * 64
    smQ = em.add_tg_array("fa_smq", smQ_elems, "bfloat")
    smK = em.add_tg_array("fa_smk", smK_elems, "bfloat")
    smV = em.add_tg_array("fa_smv", smV_elems, "bfloat")
    smP = em.add_tg_array("fa_smp", smP_elems, "bfloat")
    smS = em.add_tg_array("fa_sms", smS_elems, "float")
    sm_m = em.add_tg_array("fa_m", BQ, "float")
    sm_l = em.add_tg_array("fa_l", BQ, "float")
    sm_a = em.add_tg_array("fa_a", BQ, "float")

    em.emit("  %q_blk = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    b_ok = em.ssa("bok")
    do_tg = em.lbl("do_tg")
    ret_blk = em.lbl("ret")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  br i1 {b_ok}, label %{do_tg}, label %{ret_blk}")

    em.label(do_tg)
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

    # Initialize sm_m and sm_l
    init_ml_ok = em.ssa("iml_ok")
    init_ml_b = em.lbl("init_ml")
    init_ml_dn = em.lbl("init_ml_dn")
    em.emit(f"  {init_ml_ok} = icmp ult i32 %tid, {BQ}")
    em.emit(f"  br i1 {init_ml_ok}, label %{init_ml_b}, label %{init_ml_dn}")
    em.label(init_ml_b)
    t64 = em.ssa("t64")
    mp0 = em.ssa("mp0")
    lp0 = em.ssa("lp0")
    em.emit(f"  {t64} = zext i32 %tid to i64")
    em.emit(f"  {mp0} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 {t64}")
    em.emit(f"  {lp0} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 {t64}")
    em.emit(f"  store float {_NEG_SENTINEL_F32}, float addrspace(3)* {mp0}, align 4")
    em.emit(f"  store float 0.000000e+00, float addrspace(3)* {lp0}, align 4")
    em.emit(f"  br label %{init_ml_dn}")
    em.label(init_ml_dn)
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    # Per-lane FP32 O accumulators (2 floats per 8x8 Dv tile, promoted to registers)
    o_acc0: list[str] = []
    o_acc1: list[str] = []
    for dj in range(n_dv_8):
        a0 = em.ssa(f"oa0_{dj}")
        a1 = em.ssa(f"oa1_{dj}")
        em.emit(f"  {a0} = alloca float, align 4")
        em.emit(f"  {a1} = alloca float, align 4")
        em.emit(f"  store float 0.000000e+00, float* {a0}, align 4")
        em.emit(f"  store float 0.000000e+00, float* {a1}, align 4")
        o_acc0.append(a0)
        o_acc1.append(a1)

    # Outer loop over KV blocks [0, KV_len) step BKV
    kv_hdr = em.lbl("kv_hdr")
    kv_body = em.lbl("kv_body")
    kv_done = em.lbl("kv_done")
    kv_pred = em.cur_block
    em.emit(f"  br label %{kv_hdr}")

    em.label(kv_hdr)
    k0 = em.ssa("k0")
    k0_n = em.ssa("k0n")
    em.emit(f"  {k0} = phi i32 [ 0, %{kv_pred} ], [ {k0_n}, %{kv_body}_end ]")
    kv_ok = em.ssa("kvok")
    em.emit(f"  {kv_ok} = icmp ult i32 {k0}, {KV_len}")
    em.emit(f"  br i1 {kv_ok}, label %{kv_body}, label %{kv_done}")

    em.label(kv_body)
    # Phase 1: Hardware-matrix S[BQ, BKV] = Q[BQ, D_k] @ K[BKV, D_k]^T
    s_init: list[str] = []
    for kj in range(n_kv_8):
        sv = em.ssa(f"s0_{kj}")
        em.emit(
            f"  {sv} = tail call fast <64 x float> "
            f"@air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00) #15"
        )
        s_init.append(sv)

    dk_hdr = em.lbl("dk_hdr")
    dk_body = em.lbl("dk_body")
    dk_latch = em.lbl("dk_latch")
    dk_done = em.lbl("dk_done")
    dk_pred = em.cur_block
    em.emit(f"  br label %{dk_hdr}")

    em.label(dk_hdr)
    dk0 = em.ssa("dk0")
    dk0_n = em.ssa("dk0n")
    em.emit(f"  {dk0} = phi i32 [ 0, %{dk_pred} ], [ {dk0_n}, %{dk_latch} ]")
    s_phi: list[str] = []
    s_fin: list[str] = []
    for kj in range(n_kv_8):
        pv = em.ssa(f"sp_{kj}")
        fv = em.ssa(f"sf_{kj}")
        s_phi.append(pv)
        s_fin.append(fv)
        em.emit(f"  {pv} = phi <64 x float> [ {s_init[kj]}, %{dk_pred} ], [ {fv}, %{dk_latch} ]")
    dk_ok = em.ssa("dkok")
    em.emit(f"  {dk_ok} = icmp ult i32 {dk0}, {D_k}")
    em.emit(f"  br i1 {dk_ok}, label %{dk_body}, label %{dk_done}")

    em.label(dk_body)
    dk0_64 = em.ssa("dk0_64")
    em.emit(f"  {dk0_64} = zext i32 {dk0} to i64")
    _emit_sg8x8_tg_tile_copy(
        em,
        pfx="fq",
        src_buf="%Q",
        src_atom=q_atom,
        batch_off64=q_b_off,
        row0_var="%q0",
        col0_var=dk0,
        col0_64_var=dk0_64,
        R=BQ,
        C_tile=BK_d,
        LD=LD_d,
        sm_sym=smQ,
        sm_elems=smQ_elems,
        max_wg=max_wg,
        row_lim=Q_len,
        col_lim=D_k,
        pred_r=(Q_len % BQ) != 0,
        pred_c=(D_k % BK_d) != 0,
        s_r=D_k,
        s_c=1,
        s_b=Q_len * D_k,
    )
    _emit_sg8x8_tg_tile_copy(
        em,
        pfx="fk",
        src_buf="%K",
        src_atom=k_atom,
        batch_off64=k_b_off,
        row0_var=k0,
        col0_var=dk0,
        col0_64_var=dk0_64,
        R=BKV,
        C_tile=BK_d,
        LD=LD_d,
        sm_sym=smK,
        sm_elems=smK_elems,
        max_wg=max_wg,
        row_lim=KV_len,
        col_lim=D_k,
        pred_r=(KV_len % BKV) != 0,
        pred_c=(D_k % BK_d) != 0,
        s_r=D_k,
        s_c=1,
        s_b=KV_len * D_k,
    )
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    cur_s = list(s_phi)
    dk_steps = BK_d // 8
    for ks in range(dk_steps):
        kk = ks * 8
        qoff = em.ssa(f"mqo_{ks}")
        qp = em.ssa(f"mqp_{ks}")
        mq = em.ssa(f"mq_{ks}")
        em.emit(f"  {qoff} = add nuw i64 %sg_q_off, {kk}")
        em.emit(
            f"  {qp} = getelementptr inbounds [{smQ_elems} x bfloat], "
            f"[{smQ_elems} x bfloat] addrspace(3)* {smQ}, i64 0, i64 {qoff}"
        )
        em.emit(
            f"  {mq} = tail call fast <64 x bfloat> "
            f"@air.simdgroup_matrix_8x8_load.v64bf16.p3bf16("
            f"bfloat addrspace(3)* nocapture readonly {qp}, "
            f"<2 x i64> <i64 {LD_d}, i64 8>, <2 x i64> <i64 1, i64 {LD_d}>, "
            f"<2 x i64> zeroinitializer) #17"
        )
        for kj in range(n_kv_8):
            kp = em.ssa(f"mkp_{ks}_{kj}")
            mk = em.ssa(f"mk_{ks}_{kj}")
            em.emit(
                f"  {kp} = getelementptr inbounds [{smK_elems} x bfloat], "
                f"[{smK_elems} x bfloat] addrspace(3)* {smK}, i64 0, i64 {kj * 8 * LD_d + kk}"
            )
            em.emit(
                f"  {mk} = tail call fast <64 x bfloat> "
                f"@air.simdgroup_matrix_8x8_load.v64bf16.p3bf16("
                f"bfloat addrspace(3)* nocapture readonly {kp}, "
                f"<2 x i64> <i64 8, i64 {LD_d}>, <2 x i64> <i64 {LD_d}, i64 1>, "
                f"<2 x i64> zeroinitializer) #17"
            )
            nxt = s_fin[kj] if ks == dk_steps - 1 else em.ssa(f"sc_{ks}_{kj}")
            em.emit(
                f"  {nxt} = tail call fast <64 x float> "
                f"@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32("
                f"<64 x bfloat> {mq}, <64 x bfloat> {mk}, <64 x float> {cur_s[kj]}) #15"
            )
            cur_s[kj] = nxt

    em.emit(f"  br label %{dk_latch}")
    em.label(dk_latch)
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")
    em.emit(f"  {dk0_n} = add nuw i32 {dk0}, {BK_d}")
    em.emit(f"  br label %{dk_hdr}")

    # Store each 8x8 S tile into smS[sg][kj][0..63]
    em.label(dk_done)
    sg_s_base = em.ssa("sgsb")
    em.emit(f"  {sg_s_base} = mul nuw i64 %sg64, {n_kv_8 * 64}")
    for kj in range(n_kv_8):
        soff = em.ssa(f"sso_{kj}")
        sp = em.ssa(f"ssp_{kj}")
        em.emit(f"  {soff} = add nuw i64 {sg_s_base}, {kj * 64}")
        em.emit(
            f"  {sp} = getelementptr inbounds [{smS_elems} x float], "
            f"[{smS_elems} x float] addrspace(3)* {smS}, i64 0, i64 {soff}"
        )
        em.emit(
            f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32("
            f"<64 x float> {s_phi[kj]}, float addrspace(3)* nocapture writeonly {sp}, "
            f"<2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, "
            f"<2 x i64> zeroinitializer) #18"
        )
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    # Phase 2: Exact per-row online softmax (m, l, alpha) & BF16 P staging into smP
    p2_hdr = em.lbl("p2_hdr")
    p2_body = em.lbl("p2_body")
    p2_latch = em.lbl("p2_latch")
    p2_done = em.lbl("p2_done")
    p2_pred = em.cur_block
    em.emit(f"  br label %{p2_hdr}")

    em.label(p2_hdr)
    r_phi = em.ssa("r")
    r_nxt = em.ssa("rn")
    em.emit(f"  {r_phi} = phi i32 [ 0, %{p2_pred} ], [ {r_nxt}, %{p2_latch} ]")
    r_ok = em.ssa("rok")
    em.emit(f"  {r_ok} = icmp ult i32 {r_phi}, 8")
    em.emit(f"  br i1 {r_ok}, label %{p2_body}, label %{p2_done}")

    em.label(p2_body)
    row_tg = em.ssa("rtg")
    row_tg64 = em.ssa("rtg64")
    qg = em.ssa("qg")
    kg = em.ssa("kg")
    lane_ok = em.ssa("lok")
    lane_cl = em.ssa("lcl")
    kj_l = em.ssa("kjl")
    kc_l = em.ssa("kcl")
    kj_l64 = em.ssa("kjl64")
    kc_l64 = em.ssa("kcl64")
    r64 = em.ssa("r64")
    em.emit(f"  {row_tg} = add nuw i32 %sg_q0, {r_phi}")
    em.emit(f"  {row_tg64} = zext i32 {row_tg} to i64")
    em.emit(f"  {qg} = add nuw i32 %q0, {row_tg}")
    em.emit(f"  {kg} = add nuw i32 {k0}, %lane")
    em.emit(f"  {lane_ok} = icmp ult i32 %lane, {BKV}")
    em.emit(f"  {lane_cl} = select i1 {lane_ok}, i32 %lane, i32 0")
    em.emit(f"  {kj_l} = lshr i32 {lane_cl}, 3")
    em.emit(f"  {kc_l} = and i32 {lane_cl}, 7")
    em.emit(f"  {kj_l64} = zext i32 {kj_l} to i64")
    em.emit(f"  {kc_l64} = zext i32 {kc_l} to i64")
    em.emit(f"  {r64} = zext i32 {r_phi} to i64")

    kj_off = em.ssa("kjo")
    r8_off = em.ssa("r8o")
    s_o0 = em.ssa("so0")
    s_o1 = em.ssa("so1")
    s_idx = em.ssa("sidx")
    s_ptr = em.ssa("sptr")
    s_raw = em.ssa("sraw")
    em.emit(f"  {kj_off} = shl nuw i64 {kj_l64}, 6")
    em.emit(f"  {r8_off} = shl nuw i64 {r64}, 3")
    em.emit(f"  {s_o0} = add nuw i64 {sg_s_base}, {kj_off}")
    em.emit(f"  {s_o1} = add nuw i64 {s_o0}, {r8_off}")
    em.emit(f"  {s_idx} = add nuw i64 {s_o1}, {kc_l64}")
    em.emit(
        f"  {s_ptr} = getelementptr inbounds [{smS_elems} x float], "
        f"[{smS_elems} x float] addrspace(3)* {smS}, i64 0, i64 {s_idx}"
    )
    em.emit(f"  {s_raw} = load float, float addrspace(3)* {s_ptr}, align 4")

    s_mod = _emit_map_coord_value_f32(em, score_map, s_raw, "fasm") if score_map is not None else s_raw

    k_in = em.ssa("kin")
    lk_ok = em.ssa("lkok")
    em.emit(f"  {k_in} = icmp ult i32 {kg}, {KV_len}")
    em.emit(f"  {lk_ok} = and i1 {lane_ok}, {k_in}")
    aff_ok = (
        _emit_affine_guard_i1(em, score_map.guard, qg, kg, "fag")
        if score_map is not None
        else "true"
    )
    if aff_ok == "true":
        g_ok = lk_ok
    else:
        g_ok = em.ssa("gok")
        em.emit(f"  {g_ok} = and i1 {lk_ok}, {aff_ok}")

    s_msk = em.ssa("smsk")
    tmax = em.ssa("tmax")
    v_one = em.ssa("vone")
    tcnt = em.ssa("tcnt")
    tval = em.ssa("tval")
    mp = em.ssa("mp")
    lp = em.ssa("lp")
    ap = em.ssa("ap")
    m_old = em.ssa("mold")
    l_old = em.ssa("lold")
    hprev = em.ssa("hprev")
    mboth = em.ssa("mboth")
    mcand = em.ssa("mcand")
    m_new = em.ssa("mnew")
    dm_o = em.ssa("dmo")
    a_exp = em.ssa("aexp")
    bval = em.ssa("bval")
    a_nonew = em.ssa("anon")
    alpha = em.ssa("alp")
    dm_c = em.ssa("dmc")
    p_exp = em.ssa("pexp")
    p_ok = em.ssa("pok")
    p_val = em.ssa("pval")
    p_sum = em.ssa("psum")
    l_sc = em.ssa("lsc")
    l_new = em.ssa("lnew")
    em.emit(f"  {s_msk} = select i1 {g_ok}, float {s_mod}, float {_NEG_SENTINEL_F32}")
    em.emit(f"  {tmax} = call fast float @air.simd_max.f32(float {s_msk}) #15")
    em.emit(f"  {v_one} = select i1 {g_ok}, float 1.000000e+00, float 0.000000e+00")
    em.emit(f"  {tcnt} = call fast float @air.simd_sum.f32(float {v_one}) #15")
    em.emit(f"  {tval} = fcmp ogt float {tcnt}, 0.000000e+00")
    em.emit(f"  {mp} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 {row_tg64}")
    em.emit(f"  {lp} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 {row_tg64}")
    em.emit(f"  {ap} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 {row_tg64}")
    em.emit(f"  {m_old} = load float, float addrspace(3)* {mp}, align 4")
    em.emit(f"  {l_old} = load float, float addrspace(3)* {lp}, align 4")
    em.emit(f"  {hprev} = fcmp ogt float {l_old}, 0.000000e+00")
    em.emit(f"  {mboth} = call fast float @air.fast_fmax.f32(float {m_old}, float {tmax}) #11")
    em.emit(f"  {mcand} = select i1 {hprev}, float {mboth}, float {tmax}")
    em.emit(f"  {m_new} = select i1 {tval}, float {mcand}, float {m_old}")
    em.emit(f"  {dm_o} = fsub fast float {m_old}, {m_new}")
    em.emit(f"  {a_exp} = call fast float @air.fast_exp.f32(float {dm_o}) #11")
    em.emit(f"  {bval} = and i1 {hprev}, {tval}")
    em.emit(f"  {a_nonew} = select i1 {hprev}, float 1.000000e+00, float 0.000000e+00")
    em.emit(f"  {alpha} = select i1 {bval}, float {a_exp}, float {a_nonew}")
    em.emit(f"  {dm_c} = fsub fast float {s_mod}, {m_new}")
    em.emit(f"  {p_exp} = call fast float @air.fast_exp.f32(float {dm_c}) #11")
    em.emit(f"  {p_ok} = and i1 {g_ok}, {tval}")
    em.emit(f"  {p_val} = select i1 {p_ok}, float {p_exp}, float 0.000000e+00")
    em.emit(f"  {p_sum} = call fast float @air.simd_sum.f32(float {p_val}) #15")
    em.emit(f"  {l_sc} = fmul fast float {l_old}, {alpha}")
    em.emit(f"  {l_new} = fadd fast float {l_sc}, {p_sum}")

    # Store P[row_tg, lane] as bfloat into smP
    stp_b = em.lbl("stp_b")
    stml_chk = em.lbl("stml_chk")
    stml_b = em.lbl("stml_b")
    em.emit(f"  br i1 {lane_ok}, label %{stp_b}, label %{stml_chk}")
    em.label(stp_b)
    p_ro = em.ssa("pro")
    p_i = em.ssa("pi")
    p_ptr = em.ssa("pptr")
    p_bf = em.ssa("pbf")
    em.emit(f"  {p_ro} = mul nuw i64 {row_tg64}, {LD_p}")
    em.emit(f"  {p_i} = add nuw i64 {p_ro}, %lane64")
    em.emit(
        f"  {p_ptr} = getelementptr inbounds [{smP_elems} x bfloat], "
        f"[{smP_elems} x bfloat] addrspace(3)* {smP}, i64 0, i64 {p_i}"
    )
    em.emit(f"  {p_bf} = fptrunc float {p_val} to bfloat")
    em.emit(f"  store bfloat {p_bf}, bfloat addrspace(3)* {p_ptr}, align 2")
    em.emit(f"  br label %{stml_chk}")

    em.label(stml_chk)
    is_l0 = em.ssa("isl0")
    em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
    em.emit(f"  br i1 {is_l0}, label %{stml_b}, label %{p2_latch}")
    em.label(stml_b)
    em.emit(f"  store float {m_new}, float addrspace(3)* {mp}, align 4")
    em.emit(f"  store float {l_new}, float addrspace(3)* {lp}, align 4")
    em.emit(f"  store float {alpha}, float addrspace(3)* {ap}, align 4")
    em.emit(f"  br label %{p2_latch}")

    em.label(p2_latch)
    em.emit(f"  {r_nxt} = add nuw i32 {r_phi}, 1")
    em.emit(f"  br label %{p2_hdr}")

    em.label(p2_done)
    em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    # Load per-lane row rescale factors alpha0, alpha1 for this KV tile
    ap0 = em.ssa("ap0")
    ap1 = em.ssa("ap1")
    alp0 = em.ssa("alp0")
    alp1 = em.ssa("alp1")
    em.emit(f"  {ap0} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %row_lr0_64")
    em.emit(f"  {ap1} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %row_lr1_64")
    em.emit(f"  {alp0} = load float, float addrspace(3)* {ap0}, align 4")
    em.emit(f"  {alp1} = load float, float addrspace(3)* {ap1}, align 4")

    # Phase 3: Hardware-matrix dO = P @ V and O = alpha * O + dO (reusing smS as smO_tile)
    sg_o_off = em.ssa("sgoo")
    sm_o_sg = em.ssa("smosg")
    em.emit(f"  {sg_o_off} = shl nuw i64 %sg64, 6")
    em.emit(
        f"  {sm_o_sg} = getelementptr inbounds [{smS_elems} x float], "
        f"[{smS_elems} x float] addrspace(3)* {smS}, i64 0, i64 {sg_o_off}"
    )

    for dv0 in range(0, D_v_pad, BV_d):
        dv0_v = em.ssa(f"dv0_{dv0}")
        dv0_64 = em.ssa(f"dv0_64_{dv0}")
        em.emit(f"  {dv0_v} = add nuw i32 0, {dv0}")
        em.emit(f"  {dv0_64} = zext i32 {dv0_v} to i64")
        _emit_sg8x8_tg_tile_copy(
            em,
            pfx=f"fv{dv0}",
            src_buf="%V",
            src_atom=v_atom,
            batch_off64=v_b_off,
            row0_var=k0,
            col0_var=dv0_v,
            col0_64_var=dv0_64,
            R=BKV,
            C_tile=BV_d,
            LD=LD_v,
            sm_sym=smV,
            sm_elems=smV_elems,
            max_wg=max_wg,
            row_lim=KV_len,
            col_lim=D_v,
            pred_r=(KV_len % BKV) != 0,
            pred_c=(D_v % BV_d) != 0,
            s_r=D_v,
            s_c=1,
            s_b=KV_len * D_v,
        )
        em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

        n_loc = min(BV_d // 8, n_dv_8 - dv0 // 8)
        for dj_loc in range(n_loc):
            dj = dv0 // 8 + dj_loc
            pv_acc = em.ssa(f"pva0_{dj}")
            em.emit(
                f"  {pv_acc} = tail call fast <64 x float> "
                f"@air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00) #15"
            )
            for ks in range(n_kv_8):
                kk = ks * 8
                poff = em.ssa(f"mpo_{dj}_{ks}")
                pp = em.ssa(f"mpp_{dj}_{ks}")
                mp_m = em.ssa(f"mp_{dj}_{ks}")
                vp = em.ssa(f"mvp_{dj}_{ks}")
                mv_m = em.ssa(f"mv_{dj}_{ks}")
                pv_nxt = em.ssa(f"pva_{dj}_{ks + 1}")
                em.emit(f"  {poff} = add nuw i64 %sg_p_off, {kk}")
                em.emit(
                    f"  {pp} = getelementptr inbounds [{smP_elems} x bfloat], "
                    f"[{smP_elems} x bfloat] addrspace(3)* {smP}, i64 0, i64 {poff}"
                )
                em.emit(
                    f"  {mp_m} = tail call fast <64 x bfloat> "
                    f"@air.simdgroup_matrix_8x8_load.v64bf16.p3bf16("
                    f"bfloat addrspace(3)* nocapture readonly {pp}, "
                    f"<2 x i64> <i64 {LD_p}, i64 8>, <2 x i64> <i64 1, i64 {LD_p}>, "
                    f"<2 x i64> zeroinitializer) #17"
                )
                em.emit(
                    f"  {vp} = getelementptr inbounds [{smV_elems} x bfloat], "
                    f"[{smV_elems} x bfloat] addrspace(3)* {smV}, i64 0, i64 {kk * LD_v + dj_loc * 8}"
                )
                em.emit(
                    f"  {mv_m} = tail call fast <64 x bfloat> "
                    f"@air.simdgroup_matrix_8x8_load.v64bf16.p3bf16("
                    f"bfloat addrspace(3)* nocapture readonly {vp}, "
                    f"<2 x i64> <i64 {LD_v}, i64 8>, <2 x i64> <i64 1, i64 {LD_v}>, "
                    f"<2 x i64> zeroinitializer) #17"
                )
                em.emit(
                    f"  {pv_nxt} = tail call fast <64 x float> "
                    f"@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32("
                    f"<64 x bfloat> {mp_m}, <64 x bfloat> {mv_m}, <64 x float> {pv_acc}) #15"
                )
                pv_acc = pv_nxt

            em.emit(
                f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32("
                f"<64 x float> {pv_acc}, float addrspace(3)* nocapture writeonly {sm_o_sg}, "
                f"<2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, "
                f"<2 x i64> zeroinitializer) #18"
            )
            em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

            for half_i, (slot, alp_v, lidx_v) in enumerate(
                ((o_acc0[dj], alp0, "%lane64"), (o_acc1[dj], alp1, "%lane64_hi"))
            ):
                op = em.ssa(f"op_{dj}_{half_i}")
                dv = em.ssa(f"dv_{dj}_{half_i}")
                ov = em.ssa(f"ov_{dj}_{half_i}")
                os_v = em.ssa(f"os_{dj}_{half_i}")
                ou = em.ssa(f"ou_{dj}_{half_i}")
                em.emit(f"  {op} = getelementptr inbounds float, float addrspace(3)* {sm_o_sg}, i64 {lidx_v}")
                em.emit(f"  {dv} = load float, float addrspace(3)* {op}, align 4")
                em.emit(f"  {ov} = load float, float* {slot}, align 4")
                em.emit(f"  {os_v} = fmul fast float {ov}, {alp_v}")
                em.emit(f"  {ou} = fadd fast float {os_v}, {dv}")
                em.emit(f"  store float {ou}, float* {slot}, align 4")
            em.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")

    em.emit(f"  br label %{kv_body}_end")
    em.label(f"{kv_body}_end")
    em.emit(f"  {k0_n} = add nuw i32 {k0}, {BKV}")
    em.emit(f"  br label %{kv_hdr}")

    # Phase 4: Finalize O = o_acc / l and optional LSE = m + log(l)
    em.label(kv_done)
    lp0_f = em.ssa("lp0f")
    lp1_f = em.ssa("lp1f")
    l0_f = em.ssa("l0f")
    l1_f = em.ssa("l1f")
    em.emit(f"  {lp0_f} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %row_lr0_64")
    em.emit(f"  {lp1_f} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %row_lr1_64")
    em.emit(f"  {l0_f} = load float, float addrspace(3)* {lp0_f}, align 4")
    em.emit(f"  {l1_f} = load float, float addrspace(3)* {lp1_f}, align 4")

    inv_ls: list[str] = []
    for hi, lv in enumerate((l0_f, l1_f)):
        rok = em.ssa(f"rok{hi}")
        lsf = em.ssa(f"lsf{hi}")
        irw = em.ssa(f"irw{hi}")
        ilv = em.ssa(f"ilv{hi}")
        em.emit(f"  {rok} = fcmp ogt float {lv}, 0.000000e+00")
        em.emit(f"  {lsf} = call fast float @air.fast_fmax.f32(float {lv}, float {_f32_llvm_hex(1e-30)}) #11")
        em.emit(f"  {irw} = fdiv fast float 1.000000e+00, {lsf}")
        em.emit(f"  {ilv} = select i1 {rok}, float {irw}, float 0.000000e+00")
        inv_ls.append(ilv)

    qg0 = em.ssa("qg0")
    qg1 = em.ssa("qg1")
    em.emit(f"  {qg0} = add nuw i32 %q0, %row_lr0")
    em.emit(f"  {qg1} = add nuw i32 %q0, %row_lr1")

    for dj in range(n_dv_8):
        dg = em.ssa(f"dg_{dj}")
        dok = em.ssa(f"dok_{dj}")
        em.emit(f"  {dg} = add nuw i32 %lc, {dj * 8}")
        em.emit(f"  {dok} = icmp ult i32 {dg}, {D_v}")
        for hi, (qg_v, slot, inv_v) in enumerate(((qg0, o_acc0[dj], inv_ls[0]), (qg1, o_acc1[dj], inv_ls[1]))):
            qok = em.ssa(f"qok_{dj}_{hi}")
            ok = em.ssa(f"ook_{dj}_{hi}")
            st_b = em.lbl(f"sto_{dj}_{hi}")
            nx_b = em.lbl(f"nxo_{dj}_{hi}")
            em.emit(f"  {qok} = icmp ult i32 {qg_v}, {Q_len}")
            em.emit(f"  {ok} = and i1 {qok}, {dok}")
            em.emit(f"  br i1 {ok}, label %{st_b}, label %{nx_b}")
            em.label(st_b)
            ov = em.ssa(f"fov_{dj}_{hi}")
            on = em.ssa(f"fon_{dj}_{hi}")
            em.emit(f"  {ov} = load float, float* {slot}, align 4")
            em.emit(f"  {on} = fmul fast float {ov}, {inv_v}")
            on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"faep_{dj}_{hi}")
            q64 = em.ssa(f"fq64_{dj}_{hi}")
            d64 = em.ssa(f"fd64_{dj}_{hi}")
            qm = em.ssa(f"fqm_{dj}_{hi}")
            qmb = em.ssa(f"fqmb_{dj}_{hi}")
            oi = em.ssa(f"foi_{dj}_{hi}")
            em.emit(f"  {q64} = zext i32 {qg_v} to i64")
            em.emit(f"  {d64} = zext i32 {dg} to i64")
            em.emit(f"  {qm} = mul nuw i64 {q64}, {D_v}")
            em.emit(f"  {qmb} = add nuw i64 {o_b_off}, {qm}")
            em.emit(f"  {oi} = add nuw i64 {qmb}, {d64}")
            em.store_elem_f32("%O", oi, on, o_atom, f"fasto_{dj}_{hi}")
            em.emit(f"  br label %{nx_b}")
            em.label(nx_b)

    if save_lse:
        l_lt8 = em.ssa("llt8")
        rt_lse = em.ssa("rtlse")
        qg_lse = em.ssa("qglse")
        qok_lse = em.ssa("qoklse")
        ok_lse = em.ssa("oklse")
        st_lse = em.lbl("st_lse")
        em.emit(f"  {l_lt8} = icmp ult i32 %lane, 8")
        em.emit(f"  {rt_lse} = add nuw i32 %sg_q0, %lane")
        em.emit(f"  {qg_lse} = add nuw i32 %q0, {rt_lse}")
        em.emit(f"  {qok_lse} = icmp ult i32 {qg_lse}, {Q_len}")
        em.emit(f"  {ok_lse} = and i1 {l_lt8}, {qok_lse}")
        em.emit(f"  br i1 {ok_lse}, label %{st_lse}, label %{ret_blk}")
        em.label(st_lse)
        rt64 = em.ssa("rt64")
        mp_l = em.ssa("mpl")
        lp_l = em.ssa("lpl")
        mv_l = em.ssa("mvl")
        lv_l = em.ssa("lvl")
        rok_l = em.ssa("rokl")
        lsf_l = em.ssa("lsfl")
        lg_l = em.ssa("lgl")
        lsev = em.ssa("lsev")
        ninf = em.ssa("ninf")
        lse_fin = em.ssa("lsefin")
        em.emit(f"  {rt64} = zext i32 {rt_lse} to i64")
        em.emit(f"  {mp_l} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 {rt64}")
        em.emit(f"  {lp_l} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 {rt64}")
        em.emit(f"  {mv_l} = load float, float addrspace(3)* {mp_l}, align 4")
        em.emit(f"  {lv_l} = load float, float addrspace(3)* {lp_l}, align 4")
        em.emit(f"  {rok_l} = fcmp ogt float {lv_l}, 0.000000e+00")
        em.emit(f"  {lsf_l} = call fast float @air.fast_fmax.f32(float {lv_l}, float {_f32_llvm_hex(1e-30)}) #11")
        em.emit(f"  {lg_l} = call fast float @air.fast_log.f32(float {lsf_l}) #11")
        em.emit(f"  {lsev} = fadd fast float {mv_l}, {lg_l}")
        em.emit(f"  {ninf} = bitcast i32 {_NEG_INF_I32_BITS} to float")
        em.emit(f"  {lse_fin} = select i1 {rok_l}, float {lsev}, float {ninf}")
        lse_idx = em.linear_offset_i64([("%b_idx", Q_len), (qg_lse, 1)], "lsei")
        em.store_elem_f32("%LSE", lse_idx, lse_fin, TensorAtom.FP32, "stlse")
        em.emit(f"  br label %{ret_blk}")
    else:
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", max_wg, dyn_args)
    return spec, em.finalize_function(dyn_args, fn_attr="#16"), BQ, BKV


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

    meta = dict(prog.metadata)
    ep_params = dict(prog.epilogue.params)
    H = int(meta.get("hidden_dim", prog.k))
    E = int(meta.get("num_experts", ind.group_count))
    act_str = str(meta.get("activation", ep_params.get("activation", "")) or "").lower()
    is_gated = act_str in ("swiglu", "geglu") and ind.direction != "backward"
    I = int(meta.get("inter_dim", (prog.n // 2) if is_gated else prog.n))
    n_out = (2 * I) if is_gated else I

    if weight_micro is not None and (H <= 0 or (H % 64) != 0):
        raise ValueError(f"Codec-fused grouped_moe requires H > 0 and H % 64 == 0, got H={H}")
    h_blocks = H // 64 if weight_micro is not None else 0

    x_atom = prog.inputs[0].primary_atom if len(prog.inputs) >= 1 else TensorAtom.BF16
    w_atom = prog.inputs[1].primary_atom if len(prog.inputs) >= 2 else x_atom
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else TensorAtom.BF16
    )
    _, x_dty, _ = _atom_llvm_ty(x_atom)
    _, w_dty, _ = _atom_llvm_ty(w_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", x_dty, "X")]
    if weight_micro is not None:
        dyn_args_l.extend(_codec_air_dyn_args(weight_micro, "W_"))
    else:
        dyn_args_l.append(("buf_r", w_dty, "W"))
    dyn_args_l.extend(
        [
            ("buf_r", "i32", "EXPERT_OFFSETS"),
            ("buf_r", "i32", "TOKEN_INDICES"),
            ("buf_w", o_dty, "O"),
        ]
    )
    if plan.has_bias:
        dyn_args_l.append(("buf_r", "float", "BIAS"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %col_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %exp_idx = extractelement <2 x i32> %group, i64 1")
    c_ok = em.ssa("cok")
    e_ok = em.ssa("eok")
    ce_ok = em.ssa("ceok")
    do_exp = em.lbl("do_exp")
    ret_blk = em.lbl("ret")
    em.emit(f"  {c_ok} = icmp ult i32 %col_idx, {I}")
    em.emit(f"  {e_ok} = icmp ult i32 %exp_idx, {E}")
    em.emit(f"  {ce_ok} = and i1 {c_ok}, {e_ok}")
    em.emit(f"  br i1 {ce_ok}, label %{do_exp}, label %{ret_blk}")

    em.label(do_exp)
    exp64 = em.ssa("exp64")
    exp_p1 = em.ssa("expp1")
    off0_p = em.ssa("off0p")
    off1_p = em.ssa("off1p")
    r_start = em.ssa("rstart")
    r_end = em.ssa("rend")
    em.emit(f"  {exp64} = zext i32 %exp_idx to i64")
    em.emit(f"  {exp_p1} = add nuw i64 {exp64}, 1")
    em.emit(f"  {off0_p} = getelementptr inbounds i32, i32 addrspace(1)* %EXPERT_OFFSETS, i64 {exp64}")
    em.emit(f"  {off1_p} = getelementptr inbounds i32, i32 addrspace(1)* %EXPERT_OFFSETS, i64 {exp_p1}")
    em.emit(f"  {r_start} = load i32, i32 addrspace(1)* {off0_p}, align 4")
    em.emit(f"  {r_end} = load i32, i32 addrspace(1)* {off1_p}, align 4")

    if weight_micro is not None:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit("  %lane2_1 = or i32 %lane2, 1")

    def _emit_moe_dot(row_var: str, x_base64: str, pfx: str) -> str:
        if weight_micro is None:
            w_base = em.linear_offset_i64([("%exp_idx", n_out * H), (row_var, H)], f"{pfx}_wb")
            return _emit_contract_dot_f32(
                em,
                "%X",
                x_base64,
                1,
                x_atom,
                "%W",
                w_base,
                1,
                w_atom,
                H,
                cooperative_simd=True,
                lane_var="%lane",
                pfx=f"{pfx}_dot",
            )
        w_blk_base = em.linear_offset_i64(
            [("%exp_idx", n_out * h_blocks), (row_var, h_blocks)], f"{pfx}_wbb"
        )
        kb_hdr = em.lbl(f"{pfx}_kbh")
        kb_body = em.lbl(f"{pfx}_kbb")
        kb_done = em.lbl(f"{pfx}_kbd")
        pred_b = em.cur_block
        em.emit(f"  br label %{kb_hdr}")
        em.label(kb_hdr)
        kb = em.ssa(f"{pfx}_kb")
        acc = em.ssa(f"{pfx}_acc")
        kb_n = em.ssa(f"{pfx}_kbn")
        acc_n = em.ssa(f"{pfx}_accn")
        em.emit(f"  {kb} = phi i32 [ 0, %{pred_b} ], [ {kb_n}, %{kb_body} ]")
        em.emit(f"  {acc} = phi float [ 0.000000e+00, %{pred_b} ], [ {acc_n}, %{kb_body} ]")
        kb_ok = em.ssa(f"{pfx}_kbok")
        em.emit(f"  {kb_ok} = icmp ult i32 {kb}, {h_blocks}")
        em.emit(f"  br i1 {kb_ok}, label %{kb_body}, label %{kb_done}")
        em.label(kb_body)
        kb64 = em.ssa(f"{pfx}_kb64")
        blk64 = em.ssa(f"{pfx}_blk64")
        em.emit(f"  {kb64} = zext i32 {kb} to i64")
        em.emit(f"  {blk64} = add nuw i64 {w_blk_base}, {kb64}")
        w_a, w_b = _splice_codec_air_decode_block(
            em, weight_micro, "W_", blk64, kb64, em.ssa(f"{pfx}_wd")[1:]
        )
        k_base = em.ssa(f"{pfx}_kbs")
        k0 = em.ssa(f"{pfx}_k0")
        k1 = em.ssa(f"{pfx}_k1")
        k0_64 = em.ssa(f"{pfx}_k0_64")
        k1_64 = em.ssa(f"{pfx}_k1_64")
        x0_i = em.ssa(f"{pfx}_x0i")
        x1_i = em.ssa(f"{pfx}_x1i")
        em.emit(f"  {k_base} = shl nuw i32 {kb}, 6")
        em.emit(f"  {k0} = add nuw i32 {k_base}, %lane2")
        em.emit(f"  {k1} = add nuw i32 {k_base}, %lane2_1")
        em.emit(f"  {k0_64} = zext i32 {k0} to i64")
        em.emit(f"  {k1_64} = zext i32 {k1} to i64")
        em.emit(f"  {x0_i} = add nuw i64 {x_base64}, {k0_64}")
        em.emit(f"  {x1_i} = add nuw i64 {x_base64}, {k1_64}")
        x_a = em.load_elem_f32("%X", x0_i, x_atom, f"{pfx}_xa")
        x_b = em.load_elem_f32("%X", x1_i, x_atom, f"{pfx}_xb")
        p0 = em.ssa(f"{pfx}_p0")
        s0 = em.ssa(f"{pfx}_s0")
        p1 = em.ssa(f"{pfx}_p1")
        em.emit(f"  {p0} = fmul fast float {x_a}, {w_a}")
        em.emit(f"  {s0} = fadd fast float {acc}, {p0}")
        em.emit(f"  {p1} = fmul fast float {x_b}, {w_b}")
        em.emit(f"  {acc_n} = fadd fast float {s0}, {p1}")
        em.emit(f"  {kb_n} = add nuw i32 {kb}, 1")
        em.emit(f"  br label %{kb_hdr}")
        em.label(kb_done)
        tot = em.ssa(f"{pfx}_sum")
        em.emit(f"  {tot} = call fast float @air.simd_sum.f32(float {acc}) #15")
        return tot

    r_hdr = em.lbl("r_hdr")
    r_body = em.lbl("r_body")
    r_latch = em.lbl("r_latch")
    r_pred = em.cur_block
    em.emit(f"  br label %{r_hdr}")

    em.label(r_hdr)
    r_phi = em.ssa("r")
    r_nxt = em.ssa("rn")
    em.emit(f"  {r_phi} = phi i32 [ {r_start}, %{r_pred} ], [ {r_nxt}, %{r_latch} ]")
    r_ok = em.ssa("rok")
    em.emit(f"  {r_ok} = icmp ult i32 {r_phi}, {r_end}")
    em.emit(f"  br i1 {r_ok}, label %{r_body}, label %{ret_blk}")

    em.label(r_body)
    r64 = em.ssa("r64")
    ti_p = em.ssa("tip")
    tok_id = em.ssa("tokid")
    em.emit(f"  {r64} = zext i32 {r_phi} to i64")
    em.emit(f"  {ti_p} = getelementptr inbounds i32, i32 addrspace(1)* %TOKEN_INDICES, i64 {r64}")
    em.emit(f"  {tok_id} = load i32, i32 addrspace(1)* {ti_p}, align 4")
    x_base = em.linear_offset_i64([(tok_id, H)], "xb")

    if is_gated:
        gate_v = _emit_moe_dot("%col_idx", x_base, "gt")
        up_col = em.ssa("upcol")
        em.emit(f"  {up_col} = add nuw i32 %col_idx, {I}")
        up_v = _emit_moe_dot(up_col, x_base, "up")
        val = _emit_gated_act_f32(em, gate_v, up_v, act_str, "mglu")
    else:
        val = _emit_moe_dot("%col_idx", x_base, "ln")
        if act_str in ("silu", "gelu", "relu", "tanh"):
            a_ir, val = _emit_scalar_epilogue_f32(
                val, EpilogueSpec(act=act_str), pfx=em.ssa("mact")[1:]
            )
            em.emit_block(a_ir)

    bias_idx = em.linear_offset_i64([("%col_idx", 1)], "mbi") if plan.has_bias else None
    val = _emit_fused_epilogue_f32(
        em,
        val,
        plan,
        bias_buf="%BIAS" if plan.has_bias else None,
        bias_idx64=bias_idx,
        bias_atom=TensorAtom.FP32,
        pfx="mep",
    )

    is_l0 = em.ssa("isl0")
    st_b = em.lbl("st_o")
    em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
    em.emit(f"  br i1 {is_l0}, label %{st_b}, label %{r_latch}")
    em.label(st_b)
    o_idx = em.linear_offset_i64([(r_phi, I), ("%col_idx", 1)], "oi")
    em.store_elem_f32("%O", o_idx, val, o_atom, "sto")
    em.emit(f"  br label %{r_latch}")

    em.label(r_latch)
    em.emit(f"  {r_nxt} = add nuw i32 {r_phi}, 1")
    em.emit(f"  br label %{r_hdr}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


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

    meta = dict(prog.metadata)
    ep_params = dict(prog.epilogue.params)
    B = int(meta.get("batch_seqs", ind.group_count))
    Hq = int(meta.get("num_q_heads", max(1, int(prog.batch) // max(1, B))))
    Hkv = int(meta.get("num_kv_heads", Hq))
    gqa_ratio = max(1, Hq // max(1, Hkv))
    total_bh = B * Hq
    Q_len = int(qk_node.m)
    S_max = int(meta.get("max_seq_len", qk_node.n))
    P = int(ind.page_size)
    max_pages = int(meta.get("max_pages_per_seq", (S_max + P - 1) // P))
    D_k = int(meta.get("D_k", qk_node.k))
    D_v = int(meta.get("D_v", pv_node.n))
    causal = bool(meta.get("causal", True))
    window_size = int(meta.get("window_size", 0))
    save_lse = bool(ep_params.get("save_lse", meta.get("save_lse", False)))

    if kv_micro is not None and (D_k <= 0 or (D_k % 64) != 0 or D_v <= 0 or (D_v % 64) != 0):
        raise ValueError(
            f"Codec-fused paged_kv requires D_k and D_v multiples of 64, got D_k={D_k}, D_v={D_v}"
        )
    dk_blocks = D_k // 64 if kv_micro is not None else 0
    dv_blocks = D_v // 64 if kv_micro is not None else 0

    q_atom = qk_node.lhs.primary_atom
    k_atom = qk_node.rhs.primary_atom
    v_atom = pv_node.rhs.primary_atom
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else TensorAtom.BF16
    )
    _, q_dty, _ = _atom_llvm_ty(q_atom)
    _, k_dty, _ = _atom_llvm_ty(k_atom)
    _, v_dty, _ = _atom_llvm_ty(v_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    dyn_args_l: list[tuple[str, str, str]] = [("buf_r", q_dty, "Q")]
    if kv_micro is not None:
        dyn_args_l.extend(_codec_air_dyn_args(kv_micro, "K_"))
        dyn_args_l.extend(_codec_air_dyn_args(kv_micro, "V_"))
    else:
        dyn_args_l.extend([("buf_r", k_dty, "K_CACHE"), ("buf_r", v_dty, "V_CACHE")])
    dyn_args_l.extend(
        [
            ("buf_r", "i32", "BLOCK_TABLES"),
            ("buf_r", "i32", "SEQ_LENS"),
            ("buf_w", o_dty, "O"),
        ]
    )
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %q_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %bh_idx = extractelement <2 x i32> %group, i64 1")
    q_ok = em.ssa("qok")
    bh_ok = em.ssa("bhok")
    qbh_ok = em.ssa("qbhok")
    do_row = em.lbl("do_q")
    ret_blk = em.lbl("ret")
    em.emit(f"  {q_ok} = icmp ult i32 %q_idx, {Q_len}")
    em.emit(f"  {bh_ok} = icmp ult i32 %bh_idx, {total_bh}")
    em.emit(f"  {qbh_ok} = and i1 {q_ok}, {bh_ok}")
    em.emit(f"  br i1 {qbh_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    b_seq, hq_idx = _emit_udiv_urem_const(em, "%bh_idx", Hq, "bh")
    if gqa_ratio > 1:
        hkv_idx, _ = _emit_udiv_urem_const(em, hq_idx, gqa_ratio, "gqa")
    else:
        hkv_idx = hq_idx

    q_base = em.linear_offset_i64([("%bh_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    o_base = em.linear_offset_i64([("%bh_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")
    pt_b_base = em.linear_offset_i64([(b_seq, max_pages)], "ptb")

    # Load and clamp seq_len = clamp(SEQ_LENS[b_seq], 0, S_max)
    b64 = em.ssa("b64")
    sl_p = em.ssa("slp")
    sl_raw = em.ssa("slraw")
    sl_pos = em.ssa("slpos")
    sl_p0 = em.ssa("slp0")
    sl_le = em.ssa("slle")
    seq_len = em.ssa("seqlen")
    em.emit(f"  {b64} = zext i32 {b_seq} to i64")
    em.emit(f"  {sl_p} = getelementptr inbounds i32, i32 addrspace(1)* %SEQ_LENS, i64 {b64}")
    em.emit(f"  {sl_raw} = load i32, i32 addrspace(1)* {sl_p}, align 4")
    em.emit(f"  {sl_pos} = icmp sgt i32 {sl_raw}, 0")
    em.emit(f"  {sl_p0} = select i1 {sl_pos}, i32 {sl_raw}, i32 0")
    em.emit(f"  {sl_le} = icmp ule i32 {sl_p0}, {S_max}")
    em.emit(f"  {seq_len} = select i1 {sl_le}, i32 {sl_p0}, i32 {S_max}")

    # Exact dynamic causal / window key bounds [k_start, k_end)
    ge_q = em.ssa("geq")
    sl_sub_q = em.ssa("slsq")
    base_pos = em.ssa("bpos")
    q_abs = em.ssa("qabs")
    em.emit(f"  {ge_q} = icmp uge i32 {seq_len}, {Q_len}")
    em.emit(f"  {sl_sub_q} = sub i32 {seq_len}, {Q_len}")
    em.emit(f"  {base_pos} = select i1 {ge_q}, i32 {sl_sub_q}, i32 0")
    em.emit(f"  {q_abs} = add nuw i32 %q_idx, {base_pos}")

    if causal:
        qa_p1 = em.ssa("qap1")
        lt_sl = em.ssa("ltsl")
        k_end = em.ssa("kend")
        em.emit(f"  {qa_p1} = add nuw i32 {q_abs}, 1")
        em.emit(f"  {lt_sl} = icmp ult i32 {qa_p1}, {seq_len}")
        em.emit(f"  {k_end} = select i1 {lt_sl}, i32 {qa_p1}, i32 {seq_len}")
    else:
        k_end = seq_len

    if window_size > 0:
        gt_w = em.ssa("gtw")
        qa_mw = em.ssa("qamw")
        k_start = em.ssa("kstart")
        em.emit(f"  {gt_w} = icmp ugt i32 {q_abs}, {window_size}")
        em.emit(f"  {qa_mw} = sub i32 {q_abs}, {window_size}")
        em.emit(f"  {k_start} = select i1 {gt_w}, i32 {qa_mw}, i32 0")
        if not causal:
            qa_pw = em.ssa("qapw")
            lt_w = em.ssa("ltw")
            k_end_w = em.ssa("kendw")
            em.emit(f"  {qa_pw} = add nuw i32 {q_abs}, {window_size + 1}")
            em.emit(f"  {lt_w} = icmp ult i32 {qa_pw}, {k_end}")
            em.emit(f"  {k_end_w} = select i1 {lt_w}, i32 {qa_pw}, i32 {k_end}")
            k_end = k_end_w
    else:
        k_start = "0"

    # Running online-softmax state in register-promoted allocas
    m_slot = em.ssa("m_slot")
    l_slot = em.ssa("l_slot")
    em.emit(f"  {m_slot} = alloca float, align 4")
    em.emit(f"  {l_slot} = alloca float, align 4")
    em.emit(f"  store float {_NEG_SENTINEL_F32}, float* {m_slot}, align 4")
    em.emit(f"  store float 0.000000e+00, float* {l_slot}, align 4")

    if kv_micro is not None:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit("  %lane2_1 = or i32 %lane2, 1")
        o_slots_a: list[str] = []
        o_slots_b: list[str] = []
        for vb in range(dv_blocks):
            ala = em.ssa(f"poa_{vb}")
            alb = em.ssa(f"pob_{vb}")
            em.emit(f"  {ala} = alloca float, align 4")
            em.emit(f"  {alb} = alloca float, align 4")
            em.emit(f"  store float 0.000000e+00, float* {ala}, align 4")
            em.emit(f"  store float 0.000000e+00, float* {alb}, align 4")
            o_slots_a.append(ala)
            o_slots_b.append(alb)
        n_d_iters = 0
        o_slots: list[str] = []
    else:
        n_d_iters = (D_v + 31) // 32
        o_slots = []
        for di in range(n_d_iters):
            al = em.ssa(f"po_{di}")
            em.emit(f"  {al} = alloca float, align 4")
            em.emit(f"  store float 0.000000e+00, float* {al}, align 4")
            o_slots.append(al)
        o_slots_a, o_slots_b = [], []

    # Outer loop over pages [pg_start, pg_end) where phys_page = BLOCK_TABLES[b, pg_idx]
    if k_start == "0":
        pg_start = "0"
    else:
        pg_start, _ = _emit_udiv_urem_const(em, k_start, P, "pgs")
    pg_has = em.ssa("pghas")
    ke_m1 = em.ssa("kem1")
    ke_safe = em.ssa("kesafe")
    em.emit(f"  {pg_has} = icmp ugt i32 {k_end}, {k_start}")
    em.emit(f"  {ke_m1} = sub i32 {k_end}, 1")
    em.emit(f"  {ke_safe} = select i1 {pg_has}, i32 {ke_m1}, i32 0")
    pg_last, _ = _emit_udiv_urem_const(em, ke_safe, P, "pgl")
    pg_p1 = em.ssa("pgp1")
    pg_end = em.ssa("pgend")
    em.emit(f"  {pg_p1} = add nuw i32 {pg_last}, 1")
    em.emit(f"  {pg_end} = select i1 {pg_has}, i32 {pg_p1}, i32 {pg_start}")

    pg_hdr = em.lbl("pg_hdr")
    pg_body = em.lbl("pg_body")
    pg_latch = em.lbl("pg_latch")
    pg_done = em.lbl("pg_done")
    pg_pred = em.cur_block
    em.emit(f"  br label %{pg_hdr}")

    em.label(pg_hdr)
    pg_phi = em.ssa("pg")
    pg_nxt = em.ssa("pgn")
    em.emit(f"  {pg_phi} = phi i32 [ {pg_start}, %{pg_pred} ], [ {pg_nxt}, %{pg_latch} ]")
    pg_ok = em.ssa("pgok")
    em.emit(f"  {pg_ok} = icmp ult i32 {pg_phi}, {pg_end}")
    em.emit(f"  br i1 {pg_ok}, label %{pg_body}, label %{pg_done}")

    em.label(pg_body)
    pg64 = em.ssa("pg64")
    pt_i = em.ssa("pti")
    pt_p = em.ssa("ptp")
    phys_pg = em.ssa("physpg")
    pg_kbase = em.ssa("pgkb")
    em.emit(f"  {pg64} = zext i32 {pg_phi} to i64")
    em.emit(f"  {pt_i} = add nuw i64 {pt_b_base}, {pg64}")
    em.emit(f"  {pt_p} = getelementptr inbounds i32, i32 addrspace(1)* %BLOCK_TABLES, i64 {pt_i}")
    em.emit(f"  {phys_pg} = load i32, i32 addrspace(1)* {pt_p}, align 4")
    em.emit(f"  {pg_kbase} = mul nuw i32 {pg_phi}, {P}")
    # Physical slot base: (phys_page * Hkv + hkv_idx) * P
    slot_pg_base = em.linear_offset_i64([(phys_pg, Hkv * P), (hkv_idx, P)], "spgb")

    # Inner loop over page slots [0, P)
    po_hdr = em.lbl("po_hdr")
    po_chk = em.lbl("po_chk")
    po_body = em.lbl("po_body")
    po_latch = em.lbl("po_latch")
    po_pred = em.cur_block
    em.emit(f"  br label %{po_hdr}")

    em.label(po_hdr)
    po_phi = em.ssa("poff")
    po_nxt = em.ssa("poffn")
    em.emit(f"  {po_phi} = phi i32 [ 0, %{po_pred} ], [ {po_nxt}, %{po_latch} ]")
    po_ok = em.ssa("pook")
    em.emit(f"  {po_ok} = icmp ult i32 {po_phi}, {P}")
    em.emit(f"  br i1 {po_ok}, label %{po_chk}, label %{pg_latch}")

    em.label(po_chk)
    k_pos = em.ssa("kpos")
    k_lt = em.ssa("klt")
    em.emit(f"  {k_pos} = add nuw i32 {pg_kbase}, {po_phi}")
    em.emit(f"  {k_lt} = icmp ult i32 {k_pos}, {k_end}")
    if k_start != "0":
        k_ge = em.ssa("kge")
        k_valid = em.ssa("kval")
        em.emit(f"  {k_ge} = icmp uge i32 {k_pos}, {k_start}")
        em.emit(f"  {k_valid} = and i1 {k_ge}, {k_lt}")
    else:
        k_valid = k_lt
    em.emit(f"  br i1 {k_valid}, label %{po_body}, label %{po_latch}")

    em.label(po_body)
    po64 = em.ssa("po64")
    slot64 = em.ssa("slot64")
    em.emit(f"  {po64} = zext i32 {po_phi} to i64")
    em.emit(f"  {slot64} = add nuw i64 {slot_pg_base}, {po64}")

    if kv_micro is not None:
        k_blk_base = em.ssa("pkbb")
        em.emit(f"  {k_blk_base} = mul nuw i64 {slot64}, {dk_blocks}")
        dot_acc = "0.000000e+00"
        for kb in range(dk_blocks):
            if kb == 0:
                k_blk64 = k_blk_base
            else:
                k_blk64 = em.ssa(f"pkb_{kb}")
                em.emit(f"  {k_blk64} = add nuw i64 {k_blk_base}, {kb}")
            k_a, k_b = _splice_codec_air_decode_block(
                em, kv_micro, "K_", k_blk64, str(kb), em.ssa(f"pkd{kb}")[1:]
            )
            if kb == 0:
                d0, d1 = "%lane2", "%lane2_1"
            else:
                d0 = em.ssa(f"pkd0_{kb}")
                d1 = em.ssa(f"pkd1_{kb}")
                em.emit(f"  {d0} = add nuw i32 %lane2, {kb * 64}")
                em.emit(f"  {d1} = add nuw i32 %lane2_1, {kb * 64}")
            d0_64 = em.ssa(f"pkd0_64_{kb}")
            d1_64 = em.ssa(f"pkd1_64_{kb}")
            q0_i = em.ssa(f"pqi0_{kb}")
            q1_i = em.ssa(f"pqi1_{kb}")
            em.emit(f"  {d0_64} = zext i32 {d0} to i64")
            em.emit(f"  {d1_64} = zext i32 {d1} to i64")
            em.emit(f"  {q0_i} = add nuw i64 {q_base}, {d0_64}")
            em.emit(f"  {q1_i} = add nuw i64 {q_base}, {d1_64}")
            q_a = em.load_elem_f32("%Q", q0_i, q_atom, f"pqa{kb}")
            q_b = em.load_elem_f32("%Q", q1_i, q_atom, f"pqb{kb}")
            pa = em.ssa(f"pqpa{kb}")
            sa = em.ssa(f"pqsa{kb}")
            pb = em.ssa(f"pqpb{kb}")
            sb = em.ssa(f"pqsb{kb}")
            em.emit(f"  {pa} = fmul fast float {q_a}, {k_a}")
            em.emit(f"  {sa} = fadd fast float {dot_acc}, {pa}")
            em.emit(f"  {pb} = fmul fast float {q_b}, {k_b}")
            em.emit(f"  {sb} = fadd fast float {sa}, {pb}")
            dot_acc = sb
        score = em.ssa("pqk_sum")
        em.emit(f"  {score} = call fast float @air.simd_sum.f32(float {dot_acc}) #15")
    else:
        k_row_base = em.ssa("pkrb")
        em.emit(f"  {k_row_base} = mul nuw i64 {slot64}, {D_k}")
        score = _emit_contract_dot_f32(
            em,
            "%Q",
            q_base,
            1,
            q_atom,
            "%K_CACHE",
            k_row_base,
            1,
            k_atom,
            D_k,
            cooperative_simd=True,
            lane_var="%lane",
            pfx="pqk",
        )

    if score_map is not None:
        score = _emit_map_coord_value_f32(em, score_map, score, "psmod")

    m_old = em.ssa("pmold")
    l_old = em.ssa("plold")
    hprev = em.ssa("phprev")
    mcand = em.ssa("pmcand")
    m_new = em.ssa("pmnew")
    dmo = em.ssa("pdmo")
    dmn = em.ssa("pdmn")
    araw = em.ssa("paraw")
    alpha = em.ssa("palp")
    praw = em.ssa("ppraw")
    p_val = em.ssa("ppval")
    lsc = em.ssa("plsc")
    l_new = em.ssa("plnew")
    em.emit(f"  {m_old} = load float, float* {m_slot}, align 4")
    em.emit(f"  {l_old} = load float, float* {l_slot}, align 4")
    em.emit(f"  {hprev} = fcmp ogt float {l_old}, 0.000000e+00")
    em.emit(f"  {mcand} = call fast float @air.fast_fmax.f32(float {m_old}, float {score}) #11")
    em.emit(f"  {m_new} = select i1 {hprev}, float {mcand}, float {score}")
    em.emit(f"  {dmo} = fsub fast float {m_old}, {m_new}")
    em.emit(f"  {dmn} = fsub fast float {score}, {m_new}")
    em.emit(f"  {araw} = call fast float @air.fast_exp.f32(float {dmo}) #11")
    em.emit(f"  {alpha} = select i1 {hprev}, float {araw}, float 0.000000e+00")
    em.emit(f"  {praw} = call fast float @air.fast_exp.f32(float {dmn}) #11")
    em.emit(f"  {p_val} = select i1 {hprev}, float {praw}, float 1.000000e+00")
    em.emit(f"  {lsc} = fmul fast float {l_old}, {alpha}")
    em.emit(f"  {l_new} = fadd fast float {lsc}, {p_val}")
    em.emit(f"  store float {m_new}, float* {m_slot}, align 4")
    em.emit(f"  store float {l_new}, float* {l_slot}, align 4")

    if kv_micro is not None:
        v_blk_base = em.ssa("pvbb")
        em.emit(f"  {v_blk_base} = mul nuw i64 {slot64}, {dv_blocks}")
        for vb in range(dv_blocks):
            if vb == 0:
                v_blk64 = v_blk_base
            else:
                v_blk64 = em.ssa(f"pvb_{vb}")
                em.emit(f"  {v_blk64} = add nuw i64 {v_blk_base}, {vb}")
            v_a, v_b = _splice_codec_air_decode_block(
                em, kv_micro, "V_", v_blk64, str(vb), em.ssa(f"pvd{vb}")[1:]
            )
            for slot, vv, tag in ((o_slots_a[vb], v_a, f"a{vb}"), (o_slots_b[vb], v_b, f"b{vb}")):
                oo = em.ssa(f"poo_{tag}")
                os_v = em.ssa(f"pos_{tag}")
                pvp = em.ssa(f"ppvp_{tag}")
                ou = em.ssa(f"pou_{tag}")
                em.emit(f"  {oo} = load float, float* {slot}, align 4")
                em.emit(f"  {os_v} = fmul fast float {oo}, {alpha}")
                em.emit(f"  {pvp} = fmul fast float {p_val}, {vv}")
                em.emit(f"  {ou} = fadd fast float {os_v}, {pvp}")
                em.emit(f"  store float {ou}, float* {slot}, align 4")
    else:
        v_row_base = em.ssa("pvrb")
        em.emit(f"  {v_row_base} = mul nuw i64 {slot64}, {D_v}")
        for di in range(n_d_iters):
            d_var = "%lane" if di == 0 else em.ssa(f"pdv_{di}")
            if di > 0:
                em.emit(f"  {d_var} = add nuw i32 %lane, {di * 32}")
            d_ok = em.ssa(f"pdok_{di}")
            do_d = em.lbl(f"ppv_d{di}")
            nx_d = em.lbl(f"ppv_n{di}")
            em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D_v}")
            em.emit(f"  br i1 {d_ok}, label %{do_d}, label %{nx_d}")
            em.label(do_d)
            d64 = em.ssa(f"pd64_{di}")
            vi = em.ssa(f"pvi_{di}")
            em.emit(f"  {d64} = zext i32 {d_var} to i64")
            em.emit(f"  {vi} = add nuw i64 {v_row_base}, {d64}")
            vv = em.load_elem_f32("%V_CACHE", vi, v_atom, f"pv{di}")
            oo = em.ssa(f"poo_{di}")
            os_v = em.ssa(f"pos_{di}")
            pvp = em.ssa(f"ppvp_{di}")
            ou = em.ssa(f"pou_{di}")
            em.emit(f"  {oo} = load float, float* {o_slots[di]}, align 4")
            em.emit(f"  {os_v} = fmul fast float {oo}, {alpha}")
            em.emit(f"  {pvp} = fmul fast float {p_val}, {vv}")
            em.emit(f"  {ou} = fadd fast float {os_v}, {pvp}")
            em.emit(f"  store float {ou}, float* {o_slots[di]}, align 4")
            em.emit(f"  br label %{nx_d}")
            em.label(nx_d)

    em.emit(f"  br label %{po_latch}")
    em.label(po_latch)
    em.emit(f"  {po_nxt} = add nuw i32 {po_phi}, 1")
    em.emit(f"  br label %{po_hdr}")

    em.label(pg_latch)
    em.emit(f"  {pg_nxt} = add nuw i32 {pg_phi}, 1")
    em.emit(f"  br label %{pg_hdr}")

    em.label(pg_done)
    m_fin = em.ssa("mfin")
    l_fin = em.ssa("lfin")
    row_ok = em.ssa("rowok")
    l_safe = em.ssa("lsafe")
    inv_raw = em.ssa("invraw")
    inv_l = em.ssa("invl")
    em.emit(f"  {m_fin} = load float, float* {m_slot}, align 4")
    em.emit(f"  {l_fin} = load float, float* {l_slot}, align 4")
    em.emit(f"  {row_ok} = fcmp ogt float {l_fin}, 0.000000e+00")
    em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {l_fin}, float {_f32_llvm_hex(1e-30)}) #11")
    em.emit(f"  {inv_raw} = fdiv fast float 1.000000e+00, {l_safe}")
    em.emit(f"  {inv_l} = select i1 {row_ok}, float {inv_raw}, float 0.000000e+00")

    if kv_micro is not None:
        for vb in range(dv_blocks):
            for slot, lvar, tag in ((o_slots_a[vb], "%lane2", f"a{vb}"), (o_slots_b[vb], "%lane2_1", f"b{vb}")):
                d_var = lvar if vb == 0 else em.ssa(f"pod_{tag}")
                if vb > 0:
                    em.emit(f"  {d_var} = add nuw i32 {lvar}, {vb * 64}")
                ov = em.ssa(f"pov_{tag}")
                on = em.ssa(f"pon_{tag}")
                em.emit(f"  {ov} = load float, float* {slot}, align 4")
                em.emit(f"  {on} = fmul fast float {ov}, {inv_l}")
                on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"poep{tag}")
                d64 = em.ssa(f"pod64_{tag}")
                oi = em.ssa(f"poi_{tag}")
                em.emit(f"  {d64} = zext i32 {d_var} to i64")
                em.emit(f"  {oi} = add nuw i64 {o_base}, {d64}")
                em.store_elem_f32("%O", oi, on, o_atom, f"psto{tag}")
    else:
        for di in range(n_d_iters):
            d_var = "%lane" if di == 0 else em.ssa(f"pod_{di}")
            if di > 0:
                em.emit(f"  {d_var} = add nuw i32 %lane, {di * 32}")
            d_ok = em.ssa(f"podok_{di}")
            do_s = em.lbl(f"pst_d{di}")
            nx_s = em.lbl(f"pnx_d{di}")
            em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D_v}")
            em.emit(f"  br i1 {d_ok}, label %{do_s}, label %{nx_s}")
            em.label(do_s)
            ov = em.ssa(f"pov_{di}")
            on = em.ssa(f"pon_{di}")
            em.emit(f"  {ov} = load float, float* {o_slots[di]}, align 4")
            em.emit(f"  {on} = fmul fast float {ov}, {inv_l}")
            on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"poep{di}")
            d64 = em.ssa(f"pod64_{di}")
            oi = em.ssa(f"poi_{di}")
            em.emit(f"  {d64} = zext i32 {d_var} to i64")
            em.emit(f"  {oi} = add nuw i64 {o_base}, {d64}")
            em.store_elem_f32("%O", oi, on, o_atom, f"psto{di}")
            em.emit(f"  br label %{nx_s}")
            em.label(nx_s)

    if save_lse:
        is_l0 = em.ssa("isl0")
        st_lse = em.lbl("st_lse")
        em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
        em.emit(f"  br i1 {is_l0}, label %{st_lse}, label %{ret_blk}")
        em.label(st_lse)
        lg = em.ssa("lg")
        lsev = em.ssa("lsev")
        ninf = em.ssa("ninf")
        lse_fin = em.ssa("lsefin")
        lse_idx = em.linear_offset_i64([("%bh_idx", Q_len), ("%q_idx", 1)], "plsei")
        em.emit(f"  {lg} = call fast float @air.fast_log.f32(float {l_safe}) #11")
        em.emit(f"  {lsev} = fadd fast float {m_fin}, {lg}")
        em.emit(f"  {ninf} = bitcast i32 {_NEG_INF_I32_BITS} to float")
        em.emit(f"  {lse_fin} = select i1 {row_ok}, float {lsev}, float {ninf}")
        em.store_elem_f32("%LSE", lse_idx, lse_fin, TensorAtom.FP32, "pstlse")
        em.emit(f"  br label %{ret_blk}")
    else:
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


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
    T = int(meta.get("max_tokens", prog.m))
    H = int(meta.get("hidden_dim", prog.n))
    R = int(meta.get("num_ranks", ind.group_count))
    K_top = int(meta.get("top_k", 1))
    total_routed = int(meta.get("total_routed", T * K_top))
    is_dispatch = ind.direction == "dispatch"

    x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
    o_atom = (
        prog.epilogue.out_type.primary_atom
        if prog.epilogue.out_type is not None
        else x_atom
    )
    _, x_dty, _ = _atom_llvm_ty(x_atom)
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    em = _AirFuncEmitter(kernel_name)

    if is_dispatch:
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", x_dty, "X"),
            ("buf_r", "i32", "RANK_OFFSETS"),
            ("buf_r", "i32", "DISPATCH_IDX"),
            ("buf_w", o_dty, "Y"),
            ("lane", "", "lane"),
            ("group_u2", "", "group"),
        )
        em.emit("  %h_blk = extractelement <2 x i32> %group, i64 0")
        em.emit("  %r_idx = extractelement <2 x i32> %group, i64 1")
        em.emit("  %h_base = shl nuw i32 %h_blk, 5")
        em.emit("  %h_idx = add nuw i32 %h_base, %lane")
        h_ok = em.ssa("hok")
        r_ok = em.ssa("rok")
        hr_ok = em.ssa("hrok")
        do_disp = em.lbl("do_disp")
        ret_blk = em.lbl("ret")
        em.emit(f"  {h_ok} = icmp ult i32 %h_idx, {H}")
        em.emit(f"  {r_ok} = icmp ult i32 %r_idx, {R}")
        em.emit(f"  {hr_ok} = and i1 {h_ok}, {r_ok}")
        em.emit(f"  br i1 {hr_ok}, label %{do_disp}, label %{ret_blk}")

        em.label(do_disp)
        r64 = em.ssa("r64")
        rp1 = em.ssa("rp1")
        o0p = em.ssa("o0p")
        o1p = em.ssa("o1p")
        s_start = em.ssa("sstart")
        s_end = em.ssa("send")
        h64 = em.ssa("h64")
        em.emit(f"  {r64} = zext i32 %r_idx to i64")
        em.emit(f"  {rp1} = add nuw i64 {r64}, 1")
        em.emit(f"  {o0p} = getelementptr inbounds i32, i32 addrspace(1)* %RANK_OFFSETS, i64 {r64}")
        em.emit(f"  {o1p} = getelementptr inbounds i32, i32 addrspace(1)* %RANK_OFFSETS, i64 {rp1}")
        em.emit(f"  {s_start} = load i32, i32 addrspace(1)* {o0p}, align 4")
        em.emit(f"  {s_end} = load i32, i32 addrspace(1)* {o1p}, align 4")
        em.emit(f"  {h64} = zext i32 %h_idx to i64")

        s_hdr = em.lbl("s_hdr")
        s_body = em.lbl("s_body")
        s_copy = em.lbl("s_copy")
        s_latch = em.lbl("s_latch")
        s_pred = em.cur_block
        em.emit(f"  br label %{s_hdr}")
        em.label(s_hdr)
        s_phi = em.ssa("s")
        s_nxt = em.ssa("sn")
        em.emit(f"  {s_phi} = phi i32 [ {s_start}, %{s_pred} ], [ {s_nxt}, %{s_latch} ]")
        s_ok = em.ssa("sok")
        em.emit(f"  {s_ok} = icmp ult i32 {s_phi}, {s_end}")
        em.emit(f"  br i1 {s_ok}, label %{s_body}, label %{ret_blk}")

        em.label(s_body)
        s64 = em.ssa("s64")
        dp = em.ssa("dp")
        src_tok = em.ssa("srctok")
        tok_ok = em.ssa("tokok")
        em.emit(f"  {s64} = zext i32 {s_phi} to i64")
        em.emit(f"  {dp} = getelementptr inbounds i32, i32 addrspace(1)* %DISPATCH_IDX, i64 {s64}")
        em.emit(f"  {src_tok} = load i32, i32 addrspace(1)* {dp}, align 4")
        em.emit(f"  {tok_ok} = icmp ult i32 {src_tok}, {T}")
        em.emit(f"  br i1 {tok_ok}, label %{s_copy}, label %{s_latch}")

        em.label(s_copy)
        src64 = em.ssa("src64")
        x_ro = em.ssa("xro")
        x_i = em.ssa("xi")
        y_ro = em.ssa("yro")
        y_i = em.ssa("yi")
        em.emit(f"  {src64} = zext i32 {src_tok} to i64")
        em.emit(f"  {x_ro} = mul nuw i64 {src64}, {H}")
        em.emit(f"  {x_i} = add nuw i64 {x_ro}, {h64}")
        xv = em.load_elem_f32("%X", x_i, x_atom, "dx")
        xv = _emit_fused_epilogue_f32(em, xv, plan, pfx="dep")
        em.emit(f"  {y_ro} = mul nuw i64 {s64}, {H}")
        em.emit(f"  {y_i} = add nuw i64 {y_ro}, {h64}")
        em.store_elem_f32("%Y", y_i, xv, o_atom, "dy")
        em.emit(f"  br label %{s_latch}")

        em.label(s_latch)
        em.emit(f"  {s_nxt} = add nuw i32 {s_phi}, 1")
        em.emit(f"  br label %{s_hdr}")

        em.label(ret_blk)
        em.emit("  ret void")
        spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
        return spec, em.finalize_function(dyn_args)

    # Reverse adjoint: weighted top-k scatter-combine (race-free per-token reduction)
    dyn_args = (
        ("buf_r", x_dty, "X_ROUTED"),
        ("buf_r", "i32", "COMBINE_IDX"),
        ("buf_r", "float", "WEIGHTS"),
        ("buf_w", o_dty, "Y"),
        ("lane", "", "lane"),
        ("group_u2", "", "group"),
    )
    em.emit("  %h_blk = extractelement <2 x i32> %group, i64 0")
    em.emit("  %t_idx = extractelement <2 x i32> %group, i64 1")
    em.emit("  %h_base = shl nuw i32 %h_blk, 5")
    em.emit("  %h_idx = add nuw i32 %h_base, %lane")
    h_ok = em.ssa("hok")
    t_ok = em.ssa("tok")
    ht_ok = em.ssa("htok")
    do_comb = em.lbl("do_comb")
    ret_blk = em.lbl("ret")
    em.emit(f"  {h_ok} = icmp ult i32 %h_idx, {H}")
    em.emit(f"  {t_ok} = icmp ult i32 %t_idx, {T}")
    em.emit(f"  {ht_ok} = and i1 {h_ok}, {t_ok}")
    em.emit(f"  br i1 {ht_ok}, label %{do_comb}, label %{ret_blk}")

    em.label(do_comb)
    h64 = em.ssa("h64")
    tk_base = em.linear_offset_i64([("%t_idx", K_top)], "tkb")
    em.emit(f"  {h64} = zext i32 %h_idx to i64")

    acc_slot = em.ssa("acc_slot")
    em.emit(f"  {acc_slot} = alloca float, align 4")
    em.emit(f"  store float 0.000000e+00, float* {acc_slot}, align 4")

    k_hdr = em.lbl("k_hdr")
    k_body = em.lbl("k_body")
    k_add = em.lbl("k_add")
    k_latch = em.lbl("k_latch")
    k_done = em.lbl("k_done")
    k_pred = em.cur_block
    em.emit(f"  br label %{k_hdr}")

    em.label(k_hdr)
    k_phi = em.ssa("k")
    k_nxt = em.ssa("kn")
    em.emit(f"  {k_phi} = phi i32 [ 0, %{k_pred} ], [ {k_nxt}, %{k_latch} ]")
    k_ok = em.ssa("kok")
    em.emit(f"  {k_ok} = icmp ult i32 {k_phi}, {K_top}")
    em.emit(f"  br i1 {k_ok}, label %{k_body}, label %{k_done}")

    em.label(k_body)
    k64 = em.ssa("k64")
    ci = em.ssa("ci")
    cp = em.ssa("cp")
    slot = em.ssa("slot")
    sl_ok = em.ssa("slok")
    em.emit(f"  {k64} = zext i32 {k_phi} to i64")
    em.emit(f"  {ci} = add nuw i64 {tk_base}, {k64}")
    em.emit(f"  {cp} = getelementptr inbounds i32, i32 addrspace(1)* %COMBINE_IDX, i64 {ci}")
    em.emit(f"  {slot} = load i32, i32 addrspace(1)* {cp}, align 4")
    em.emit(f"  {sl_ok} = icmp ult i32 {slot}, {total_routed}")
    em.emit(f"  br i1 {sl_ok}, label %{k_add}, label %{k_latch}")

    em.label(k_add)
    wp = em.ssa("wp")
    wv = em.ssa("wv")
    sl64 = em.ssa("sl64")
    x_ro = em.ssa("xro")
    x_i = em.ssa("xi")
    em.emit(f"  {wp} = getelementptr inbounds float, float addrspace(1)* %WEIGHTS, i64 {ci}")
    em.emit(f"  {wv} = load float, float addrspace(1)* {wp}, align 4")
    em.emit(f"  {sl64} = zext i32 {slot} to i64")
    em.emit(f"  {x_ro} = mul nuw i64 {sl64}, {H}")
    em.emit(f"  {x_i} = add nuw i64 {x_ro}, {h64}")
    xv = em.load_elem_f32("%X_ROUTED", x_i, x_atom, "cx")
    wx = em.ssa("wx")
    ac = em.ssa("ac")
    acn = em.ssa("acn")
    em.emit(f"  {wx} = fmul fast float {wv}, {xv}")
    em.emit(f"  {ac} = load float, float* {acc_slot}, align 4")
    em.emit(f"  {acn} = fadd fast float {ac}, {wx}")
    em.emit(f"  store float {acn}, float* {acc_slot}, align 4")
    em.emit(f"  br label %{k_latch}")

    em.label(k_latch)
    em.emit(f"  {k_nxt} = add nuw i32 {k_phi}, 1")
    em.emit(f"  br label %{k_hdr}")

    em.label(k_done)
    fin_v = em.ssa("finv")
    em.emit(f"  {fin_v} = load float, float* {acc_slot}, align 4")
    fin_v = _emit_fused_epilogue_f32(em, fin_v, plan, pfx="cep")
    y_i = em.linear_offset_i64([("%t_idx", H), ("%h_idx", 1)], "yi")
    em.store_elem_f32("%Y", y_i, fin_v, o_atom, "cy")
    em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


# ---------------------------------------------------------------------------
# 5c. 2-Stage Split-Reduction Lowerers (Split-K GEMM, Split-KV FlashDecoding, Split-Vocab LSE)
# ---------------------------------------------------------------------------


def _lower_split_c0_stage1_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 1 of Split-K GEMM (``C0_ADD``) with deferred epilogue -> FP32 ``PARTIAL[B, S, M, N]``."""
    contracts, maps = _find_nodes(prog.fold)
    if not contracts:
        raise ValueError(f"Split-K Stage 1 program {prog.name!r} has no ContractNode in fold.body")
    cn = contracts[0]
    meta = dict(prog.metadata)
    B, M, N, K = int(prog.batch), int(cn.m), int(cn.n), int(cn.k)
    splits = max(1, int(meta.get("split_factor", prog.fold.split_factor)))
    chunk = max(1, int(meta.get("split_chunk", math.ceil(K / splits))))

    a_atom = cn.lhs.primary_atom
    b_atom = cn.rhs.primary_atom
    _, a_dty, _ = _atom_llvm_ty(a_atom)
    _, b_dty, _ = _atom_llvm_ty(b_atom)

    a_st = cn.lhs.layout.strides
    b_st = cn.rhs.layout.strides
    sa_b, sa_m, sa_k = (a_st[-3] if len(a_st) >= 3 else M * K, a_st[-2] if len(a_st) >= 2 else K, a_st[-1])
    sb_b, sb_n, sb_k = (b_st[-3] if len(b_st) >= 3 else N * K, b_st[-2] if len(b_st) >= 2 else K, b_st[-1])
    a_off_elems = int(cn.lhs.layout.offset_bytes) // max(1, int(cn.lhs.layout.elem_bytes))
    b_off_elems = int(cn.rhs.layout.offset_bytes) // max(1, int(cn.rhs.layout.elem_bytes))

    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", a_dty, "A"),
        ("buf_r", b_dty, "B"),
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
    em.emit("  %n_base = shl nuw i32 %n_blk, 5")
    em.emit("  %n_idx = add nuw i32 %n_base, %lane")

    m_ok = em.ssa("m_ok")
    n_ok = em.ssa("n_ok")
    b_ok = em.ssa("b_ok")
    mn_ok = em.ssa("mn_ok")
    all_ok = em.ssa("all_ok")
    em.emit(f"  {m_ok} = icmp ult i32 %m_idx, {M}")
    em.emit(f"  {n_ok} = icmp ult i32 %n_idx, {N}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {mn_ok} = and i1 {m_ok}, {n_ok}")
    em.emit(f"  {all_ok} = and i1 {mn_ok}, {b_ok}")
    do_work = em.lbl("do_s1")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {all_ok}, label %{do_work}, label %{ret_blk}")

    em.label(do_work)
    k_start = em.ssa("k_start")
    k_end_raw = em.ssa("k_eraw")
    k_lt = em.ssa("k_lt")
    k_end = em.ssa("k_end")
    em.emit(f"  {k_start} = mul nuw i32 %s_idx, {chunk}")
    em.emit(f"  {k_end_raw} = add nuw i32 {k_start}, {chunk}")
    em.emit(f"  {k_lt} = icmp ult i32 {k_end_raw}, {K}")
    em.emit(f"  {k_end} = select i1 {k_lt}, i32 {k_end_raw}, i32 {K}")

    a_base = em.linear_offset_i64([("%b_idx", sa_b), ("%m_idx", sa_m)], "ab")
    if a_off_elems != 0:
        ab_adj = em.ssa("ab_o")
        em.emit(f"  {ab_adj} = add nuw i64 {a_base}, {a_off_elems}")
        a_base = ab_adj
    b_base = em.linear_offset_i64([("%b_idx", sb_b), ("%n_idx", sb_n)], "bb")
    if b_off_elems != 0:
        bb_adj = em.ssa("bb_o")
        em.emit(f"  {bb_adj} = add nuw i64 {b_base}, {b_off_elems}")
        b_base = bb_adj

    hdr = em.lbl("sk_hdr")
    body = em.lbl("sk_body")
    done = em.lbl("sk_done")
    pred = em.cur_block
    em.emit(f"  br label %{hdr}")

    em.label(hdr)
    k_phi = em.ssa("k")
    acc_phi = em.ssa("acc")
    k_nxt = em.ssa("kn")
    acc_nxt = em.ssa("an")
    em.emit(f"  {k_phi} = phi i32 [ {k_start}, %{pred} ], [ {k_nxt}, %{body} ]")
    em.emit(f"  {acc_phi} = phi float [ 0.000000e+00, %{pred} ], [ {acc_nxt}, %{body} ]")
    k_cond = em.ssa("kc")
    em.emit(f"  {k_cond} = icmp ult i32 {k_phi}, {k_end}")
    em.emit(f"  br i1 {k_cond}, label %{body}, label %{done}")

    em.label(body)
    k64 = em.ssa("k64")
    em.emit(f"  {k64} = zext i32 {k_phi} to i64")
    a_off = k64 if sa_k == 1 else em.ssa("ao")
    if sa_k != 1:
        em.emit(f"  {a_off} = mul nuw i64 {k64}, {sa_k}")
    a_idx = em.ssa("ai")
    em.emit(f"  {a_idx} = add nuw i64 {a_base}, {a_off}")
    av = em.load_elem_f32("%A", a_idx, a_atom, "a")

    b_off = k64 if sb_k == 1 else em.ssa("bo")
    if sb_k != 1:
        em.emit(f"  {b_off} = mul nuw i64 {k64}, {sb_k}")
    b_idx = em.ssa("bi")
    em.emit(f"  {b_idx} = add nuw i64 {b_base}, {b_off}")
    bv = em.load_elem_f32("%B", b_idx, b_atom, "b")

    prd = em.ssa("prd")
    em.emit(f"  {prd} = fmul fast float {av}, {bv}")
    em.emit(f"  {acc_nxt} = fadd fast float {acc_phi}, {prd}")
    em.emit(f"  {k_nxt} = add nuw i32 {k_phi}, 1")
    em.emit(f"  br label %{hdr}")

    em.label(done)
    val = acc_phi
    for mi, mnode in enumerate(maps):
        val = _emit_map_coord_value_f32(em, mnode, val, f"s1mc{mi}")
    p_idx = em.linear_offset_i64(
        [("%b_idx", splits * M * N), ("%s_idx", M * N), ("%m_idx", N), ("%n_idx", 1)], "pi"
    )
    em.store_elem_f32("%PARTIAL", p_idx, val, TensorAtom.FP32, "stp")
    em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_split_c0_stage2_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 2 of Split-K GEMM (``C0_ADD``) summing ``splits`` FP32 partials + fused epilogue."""
    meta = dict(prog.metadata)
    B, M, N = int(prog.batch), int(prog.m), int(prog.n)
    splits = max(1, int(meta.get("split_factor", prog.fold.domain_extent)))
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.BF16
    _, o_dty, _ = _atom_llvm_ty(o_atom)
    o_st = prog.epilogue.out_type.layout.strides if prog.epilogue.out_type is not None else (M * N, N, 1)
    so_b, so_m, so_n = (o_st[-3] if len(o_st) >= 3 else M * N, o_st[-2] if len(o_st) >= 2 else N, o_st[-1])

    dyn_args_l: list[tuple[str, str, str]] = [
        ("buf_r", "float", "PARTIAL"),
        ("buf_w", o_dty, "O"),
    ]
    if plan.has_bias:
        dyn_args_l.append(("buf_r", "float", "BIAS"))
    if plan.has_residual:
        dyn_args_l.append(("buf_r", o_dty, "RES"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u3", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %m_idx = extractelement <3 x i32> %group, i64 0")
    em.emit("  %n_blk = extractelement <3 x i32> %group, i64 1")
    em.emit("  %b_idx = extractelement <3 x i32> %group, i64 2")

    m_ok = em.ssa("m_ok")
    b_ok = em.ssa("b_ok")
    mb_ok = em.ssa("mb_ok")
    em.emit(f"  {m_ok} = icmp ult i32 %m_idx, {M}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {mb_ok} = and i1 {m_ok}, {b_ok}")
    do_row = em.lbl("do_row")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {mb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)

    def _combine_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.ssa(f"{pfx}_nok")
        em.emit(f"  {n_ok} = icmp ult i32 {n_var}, {N}")
        do_c = em.lbl(f"{pfx}_do")
        mg_c = em.lbl(f"{pfx}_mg")
        skip_pred = em.cur_block
        em.emit(f"  br i1 {n_ok}, label %{do_c}, label %{mg_c}")

        em.label(do_c)
        base_mn = em.linear_offset_i64([("%b_idx", splits * M * N), ("%m_idx", N), (n_var, 1)], f"{pfx}_pb")
        hdr = em.lbl(f"{pfx}_sh")
        body = em.lbl(f"{pfx}_sb")
        done = em.lbl(f"{pfx}_sd")
        pred = em.cur_block
        em.emit(f"  br label %{hdr}")
        em.label(hdr)
        s_phi = em.ssa(f"{pfx}_s")
        a_phi = em.ssa(f"{pfx}_a")
        s_nxt = em.ssa(f"{pfx}_sn")
        a_nxt = em.ssa(f"{pfx}_an")
        em.emit(f"  {s_phi} = phi i32 [ 0, %{pred} ], [ {s_nxt}, %{body} ]")
        em.emit(f"  {a_phi} = phi float [ 0.000000e+00, %{pred} ], [ {a_nxt}, %{body} ]")
        scnd = em.ssa(f"{pfx}_sc")
        em.emit(f"  {scnd} = icmp ult i32 {s_phi}, {splits}")
        em.emit(f"  br i1 {scnd}, label %{body}, label %{done}")

        em.label(body)
        s64 = em.ssa(f"{pfx}_s64")
        soff = em.ssa(f"{pfx}_so")
        pidx = em.ssa(f"{pfx}_pi")
        em.emit(f"  {s64} = zext i32 {s_phi} to i64")
        em.emit(f"  {soff} = mul nuw i64 {s64}, {M * N}")
        em.emit(f"  {pidx} = add nuw i64 {base_mn}, {soff}")
        pv = em.load_elem_f32("%PARTIAL", pidx, TensorAtom.FP32, f"{pfx}_p")
        em.emit(f"  {a_nxt} = fadd fast float {a_phi}, {pv}")
        em.emit(f"  {s_nxt} = add nuw i32 {s_phi}, 1")
        em.emit(f"  br label %{hdr}")

        em.label(done)
        bias_idx = em.linear_offset_i64([(n_var, 1)], f"{pfx}_bi") if plan.has_bias else None
        res_idx = (
            em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), (n_var, so_n)], f"{pfx}_ri")
            if plan.has_residual
            else None
        )
        val = _emit_fused_epilogue_f32(
            em, a_phi, plan,
            bias_buf="%BIAS" if plan.has_bias else None,
            bias_idx64=bias_idx,
            bias_atom=TensorAtom.FP32,
            res_buf="%RES" if plan.has_residual else None,
            res_idx64=res_idx,
            res_atom=o_atom,
            pfx=f"{pfx}_ep",
        )
        done_pred = em.cur_block
        em.emit(f"  br label %{mg_c}")
        em.label(mg_c)
        v_phi = em.ssa(f"{pfx}_v")
        em.emit(f"  {v_phi} = phi float [ 0.000000e+00, %{skip_pred} ], [ {val}, %{done_pred} ]")
        return v_phi, n_ok

    if plan.emit_fwht64:
        em.emit("  %lane2 = shl nuw i32 %lane, 1")
        em.emit_block(_emit_rad_sign_hoist(_effective_rad_walsh_mask(plan.walsh_row)))
        em.emit("  %n_base = shl nuw i32 %n_blk, 6")
        em.emit("  %n0 = add nuw i32 %n_base, %lane2")
        em.emit("  %n1 = or i32 %n0, 1")
        v0, ok0 = _combine_col("%n0", "c0")
        v1, ok1 = _combine_col("%n1", "c1")
        fwht_ir, z0, z1 = _emit_fwht64_ssa(v0, v1, "%lane", "fwht", apply_sign=True)
        em.emit_block(fwht_ir)
        st0 = em.lbl("st0")
        chk1 = em.lbl("chk1")
        st1 = em.lbl("st1")
        em.emit(f"  br i1 {ok0}, label %{st0}, label %{chk1}")
        em.label(st0)
        o0_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n0", so_n)], "o0")
        em.store_elem_f32("%O", o0_idx, z0, o_atom, "s0")
        em.emit(f"  br label %{chk1}")
        em.label(chk1)
        em.emit(f"  br i1 {ok1}, label %{st1}, label %{ret_blk}")
        em.label(st1)
        o1_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n1", so_n)], "o1")
        em.store_elem_f32("%O", o1_idx, z1, o_atom, "s1")
        em.emit(f"  br label %{ret_blk}")
    else:
        em.emit("  %n_base = shl nuw i32 %n_blk, 5")
        em.emit("  %n_idx = add nuw i32 %n_base, %lane")
        v0, ok0 = _combine_col("%n_idx", "c0")
        st0 = em.lbl("st0")
        em.emit(f"  br i1 {ok0}, label %{st0}, label %{ret_blk}")
        em.label(st0)
        o_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n_idx", so_n)], "o0")
        em.store_elem_f32("%O", o_idx, v0, o_atom, "s0")
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_split_c1_softmax_stage1_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 1 of Split-KV FlashDecoding (``C1_ONLINE_SOFTMAX``) -> partial ``(O_s, LSE_s)``."""
    contracts, maps = _find_nodes(prog.fold)
    if len(contracts) < 2:
        raise ValueError(f"Split-KV Stage 1 program {prog.name!r} requires QK and PV ContractNodes")
    qk_node, pv_node = contracts[0], contracts[1]
    score_map = maps[0] if maps else None
    meta = dict(prog.metadata)

    B = int(prog.batch)
    Q_len = int(qk_node.m)
    KV_len = int(qk_node.n)
    D_k = int(qk_node.k)
    D_v = int(pv_node.n)
    splits = max(1, int(meta.get("split_factor", prog.fold.split_factor)))
    chunk = max(1, int(meta.get("split_chunk", math.ceil(KV_len / splits))))

    q_atom = qk_node.lhs.primary_atom
    k_atom = qk_node.rhs.primary_atom
    v_atom = pv_node.rhs.primary_atom
    _, q_dty, _ = _atom_llvm_ty(q_atom)
    _, k_dty, _ = _atom_llvm_ty(k_atom)
    _, v_dty, _ = _atom_llvm_ty(v_atom)

    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", q_dty, "Q"),
        ("buf_r", k_dty, "K"),
        ("buf_r", v_dty, "V"),
        ("buf_w", "float", "PARTIAL_O"),
        ("buf_w", "float", "PARTIAL_LSE"),
        ("lane", "", "lane"),
        ("group_u3", "", "group"),
    )

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %q_idx = extractelement <3 x i32> %group, i64 0")
    em.emit("  %s_idx = extractelement <3 x i32> %group, i64 1")
    em.emit("  %b_idx = extractelement <3 x i32> %group, i64 2")

    q_ok = em.ssa("q_ok")
    s_ok = em.ssa("s_ok")
    b_ok = em.ssa("b_ok")
    qs_ok = em.ssa("qs_ok")
    all_ok = em.ssa("all_ok")
    em.emit(f"  {q_ok} = icmp ult i32 %q_idx, {Q_len}")
    em.emit(f"  {s_ok} = icmp ult i32 %s_idx, {splits}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {qs_ok} = and i1 {q_ok}, {s_ok}")
    em.emit(f"  {all_ok} = and i1 {qs_ok}, {b_ok}")
    do_row = em.lbl("do_q")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {all_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    k_start = em.ssa("k_start")
    k_eraw = em.ssa("k_eraw")
    k_lt = em.ssa("k_lt")
    k_end = em.ssa("k_end")
    em.emit(f"  {k_start} = mul nuw i32 %s_idx, {chunk}")
    em.emit(f"  {k_eraw} = add nuw i32 {k_start}, {chunk}")
    em.emit(f"  {k_lt} = icmp ult i32 {k_eraw}, {KV_len}")
    em.emit(f"  {k_end} = select i1 {k_lt}, i32 {k_eraw}, i32 {KV_len}")

    q_base = em.linear_offset_i64([("%b_idx", Q_len * D_k), ("%q_idx", D_k)], "qb")
    k_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_k)], "kb")
    v_b_base = em.linear_offset_i64([("%b_idx", KV_len * D_v)], "vb")
    po_base = em.linear_offset_i64(
        [("%b_idx", splits * Q_len * D_v), ("%s_idx", Q_len * D_v), ("%q_idx", D_v)], "pob"
    )
    pl_idx = em.linear_offset_i64([("%b_idx", splits * Q_len), ("%s_idx", Q_len), ("%q_idx", 1)], "pli")

    n_d_iters = (D_v + 31) // 32
    o_slots: list[str] = []
    for di in range(n_d_iters):
        al = em.ssa(f"o_reg_{di}")
        em.emit(f"  {al} = alloca float, align 4")
        em.emit(f"  store float 0.000000e+00, float* {al}, align 4")
        o_slots.append(al)

    kv_hdr = em.lbl("kv_hdr")
    kv_chk = em.lbl("kv_chk")
    kv_body = em.lbl("kv_body")
    kv_latch = em.lbl("kv_latch")
    kv_done = em.lbl("kv_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{kv_hdr}")

    em.label(kv_hdr)
    k_phi = em.ssa("k_idx")
    m_phi = em.ssa("m_cur")
    l_phi = em.ssa("l_cur")
    k_next = em.ssa("k_next")
    m_latch = em.ssa("m_lat")
    l_latch = em.ssa("l_lat")
    em.emit(f"  {k_phi} = phi i32 [ {k_start}, %{pred_blk} ], [ {k_next}, %{kv_latch} ]")
    em.emit(f"  {m_phi} = phi float [ {_NEG_SENTINEL_F32}, %{pred_blk} ], [ {m_latch}, %{kv_latch} ]")
    em.emit(f"  {l_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {l_latch}, %{kv_latch} ]")
    k_in = em.ssa("k_in")
    em.emit(f"  {k_in} = icmp ult i32 {k_phi}, {k_end}")
    em.emit(f"  br i1 {k_in}, label %{kv_chk}, label %{kv_done}")

    em.label(kv_chk)
    guard_ok = (
        _emit_affine_guard_i1(em, score_map.guard, "%q_idx", k_phi, "skv_g")
        if score_map is not None
        else "true"
    )
    chk_pred = em.cur_block
    if guard_ok == "true":
        em.emit(f"  br label %{kv_body}")
    else:
        em.emit(f"  br i1 {guard_ok}, label %{kv_body}, label %{kv_latch}")

    em.label(kv_body)
    k_row_off = em.linear_offset_i64([(k_phi, D_k)], "kr")
    k_row_base = em.ssa("krb")
    em.emit(f"  {k_row_base} = add nuw i64 {k_b_base}, {k_row_off}")
    score = _emit_contract_dot_f32(
        em, "%Q", q_base, 1, q_atom, "%K", k_row_base, 1, k_atom, D_k,
        cooperative_simd=True, lane_var="%lane", pfx="qk",
    )
    if score_map is not None:
        score = _emit_map_coord_value_f32(em, score_map, score, "smod")

    has_prev = em.ssa("hprev")
    m_cand = em.ssa("mcand")
    m_new = em.ssa("mnew")
    dm_old = em.ssa("dmo")
    dm_new = em.ssa("dmn")
    a_raw = em.ssa("araw")
    alpha = em.ssa("alpha")
    p_raw = em.ssa("praw")
    p_val = em.ssa("pval")
    l_scaled = em.ssa("lsc")
    l_new = em.ssa("lnew")
    em.emit(f"  {has_prev} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {m_cand} = call fast float @air.fast_fmax.f32(float {m_phi}, float {score}) #11")
    em.emit(f"  {m_new} = select i1 {has_prev}, float {m_cand}, float {score}")
    em.emit(f"  {dm_old} = fsub fast float {m_phi}, {m_new}")
    em.emit(f"  {dm_new} = fsub fast float {score}, {m_new}")
    em.emit(f"  {a_raw} = call fast float @air.fast_exp.f32(float {dm_old}) #11")
    em.emit(f"  {alpha} = select i1 {has_prev}, float {a_raw}, float 0.000000e+00")
    em.emit(f"  {p_raw} = call fast float @air.fast_exp.f32(float {dm_new}) #11")
    em.emit(f"  {p_val} = select i1 {has_prev}, float {p_raw}, float 1.000000e+00")
    em.emit(f"  {l_scaled} = fmul fast float {l_phi}, {alpha}")
    em.emit(f"  {l_new} = fadd fast float {l_scaled}, {p_val}")

    v_row_off = em.linear_offset_i64([(k_phi, D_v)], "vr")
    v_row_base = em.ssa("vrb")
    em.emit(f"  {v_row_base} = add nuw i64 {v_b_base}, {v_row_off}")
    for di in range(n_d_iters):
        d_var = "%lane" if di == 0 else em.ssa(f"dv_{di}")
        if di > 0:
            em.emit(f"  {d_var} = add nuw i32 %lane, {di * 32}")
        d_ok = em.ssa(f"dok_{di}")
        do_d = em.lbl(f"pv_d{di}")
        nx_d = em.lbl(f"pv_n{di}")
        em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D_v}")
        em.emit(f"  br i1 {d_ok}, label %{do_d}, label %{nx_d}")
        em.label(do_d)
        d64 = em.ssa(f"d64_{di}")
        v_idx = em.ssa(f"vi_{di}")
        em.emit(f"  {d64} = zext i32 {d_var} to i64")
        em.emit(f"  {v_idx} = add nuw i64 {v_row_base}, {d64}")
        vv = em.load_elem_f32("%V", v_idx, v_atom, f"v{di}")
        o_old = em.ssa(f"oo_{di}")
        o_sc = em.ssa(f"osc_{di}")
        pv_p = em.ssa(f"pvp_{di}")
        o_upd = em.ssa(f"ou_{di}")
        em.emit(f"  {o_old} = load float, float* {o_slots[di]}, align 4")
        em.emit(f"  {o_sc} = fmul fast float {o_old}, {alpha}")
        em.emit(f"  {pv_p} = fmul fast float {p_val}, {vv}")
        em.emit(f"  {o_upd} = fadd fast float {o_sc}, {pv_p}")
        em.emit(f"  store float {o_upd}, float* {o_slots[di]}, align 4")
        em.emit(f"  br label %{nx_d}")
        em.label(nx_d)

    body_pred = em.cur_block
    em.emit(f"  br label %{kv_latch}")

    em.label(kv_latch)
    if guard_ok == "true":
        em.emit(f"  {m_latch} = fadd fast float {m_new}, 0.000000e+00")
        em.emit(f"  {l_latch} = fadd fast float {l_new}, 0.000000e+00")
    else:
        em.emit(f"  {m_latch} = phi float [ {m_phi}, %{chk_pred} ], [ {m_new}, %{body_pred} ]")
        em.emit(f"  {l_latch} = phi float [ {l_phi}, %{chk_pred} ], [ {l_new}, %{body_pred} ]")
    em.emit(f"  {k_next} = add nuw i32 {k_phi}, 1")
    em.emit(f"  br label %{kv_hdr}")

    em.label(kv_done)
    row_ok = em.ssa("row_nonempty")
    l_safe = em.ssa("l_safe")
    inv_raw = em.ssa("inv_raw")
    inv_l = em.ssa("inv_l")
    em.emit(f"  {row_ok} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {l_phi}, float {_f32_llvm_hex(1e-30)}) #11")
    em.emit(f"  {inv_raw} = fdiv fast float 1.000000e+00, {l_safe}")
    em.emit(f"  {inv_l} = select i1 {row_ok}, float {inv_raw}, float 0.000000e+00")

    for di in range(n_d_iters):
        d_var = "%lane" if di == 0 else em.ssa(f"od_{di}")
        if di > 0:
            em.emit(f"  {d_var} = add nuw i32 %lane, {di * 32}")
        d_ok = em.ssa(f"odok_{di}")
        do_s = em.lbl(f"st_d{di}")
        nx_s = em.lbl(f"nx_d{di}")
        em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D_v}")
        em.emit(f"  br i1 {d_ok}, label %{do_s}, label %{nx_s}")
        em.label(do_s)
        ov = em.ssa(f"ov_{di}")
        on = em.ssa(f"on_{di}")
        d64 = em.ssa(f"od64_{di}")
        po_idx = em.ssa(f"poi_{di}")
        em.emit(f"  {ov} = load float, float* {o_slots[di]}, align 4")
        em.emit(f"  {on} = fmul fast float {ov}, {inv_l}")
        em.emit(f"  {d64} = zext i32 {d_var} to i64")
        em.emit(f"  {po_idx} = add nuw i64 {po_base}, {d64}")
        em.store_elem_f32("%PARTIAL_O", po_idx, on, TensorAtom.FP32, f"stpo{di}")
        em.emit(f"  br label %{nx_s}")
        em.label(nx_s)

    is_l0 = em.ssa("isl0")
    st_lse = em.lbl("st_plse")
    em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
    em.emit(f"  br i1 {is_l0}, label %{st_lse}, label %{ret_blk}")
    em.label(st_lse)
    lg = em.ssa("lg")
    lse_v = em.ssa("lsev")
    ninf = em.ssa("ninf")
    lse_fin = em.ssa("lsefin")
    em.emit(f"  {lg} = call fast float @air.fast_log.f32(float {l_safe}) #11")
    em.emit(f"  {lse_v} = fadd fast float {m_phi}, {lg}")
    em.emit(f"  {ninf} = bitcast i32 {_NEG_INF_I32_BITS} to float")
    em.emit(f"  {lse_fin} = select i1 {row_ok}, float {lse_v}, float {ninf}")
    em.store_elem_f32("%PARTIAL_LSE", pl_idx, lse_fin, TensorAtom.FP32, "stpl")
    em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_split_c1_softmax_stage2_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
    plan: _FusedEpiloguePlan,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 2 of Split-KV FlashDecoding: exact LSE-weighted combine of ``(O_s, LSE_s)``."""
    meta = dict(prog.metadata)
    B = int(prog.batch)
    Q_len = int(prog.m)
    D_v = int(meta.get("D_v", prog.n))
    splits = max(1, int(meta.get("split_factor", prog.fold.domain_extent)))
    save_lse = bool(dict(prog.epilogue.params).get("save_lse", meta.get("save_lse", False)))
    o_atom = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.BF16
    _, o_dty, _ = _atom_llvm_ty(o_atom)

    dyn_args_l: list[tuple[str, str, str]] = [
        ("buf_r", "float", "PARTIAL_O"),
        ("buf_r", "float", "PARTIAL_LSE"),
        ("buf_w", o_dty, "O"),
    ]
    if save_lse:
        dyn_args_l.append(("buf_w", "float", "LSE"))
    dyn_args_l.extend([("lane", "", "lane"), ("group_u2", "", "group")])
    dyn_args = tuple(dyn_args_l)

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %q_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    q_ok = em.ssa("q_ok")
    b_ok = em.ssa("b_ok")
    qb_ok = em.ssa("qb_ok")
    em.emit(f"  {q_ok} = icmp ult i32 %q_idx, {Q_len}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {qb_ok} = and i1 {q_ok}, {b_ok}")
    do_row = em.lbl("do_q")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {qb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    po_b_base = em.linear_offset_i64([("%b_idx", splits * Q_len * D_v), ("%q_idx", D_v)], "pob")
    pl_b_base = em.linear_offset_i64([("%b_idx", splits * Q_len), ("%q_idx", 1)], "plb")
    o_base = em.linear_offset_i64([("%b_idx", Q_len * D_v), ("%q_idx", D_v)], "ob")

    n_d_iters = (D_v + 31) // 32
    o_slots: list[str] = []
    for di in range(n_d_iters):
        al = em.ssa(f"o_reg_{di}")
        em.emit(f"  {al} = alloca float, align 4")
        em.emit(f"  store float 0.000000e+00, float* {al}, align 4")
        o_slots.append(al)

    s_hdr = em.lbl("s_hdr")
    s_chk = em.lbl("s_chk")
    s_body = em.lbl("s_body")
    s_latch = em.lbl("s_latch")
    s_done = em.lbl("s_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{s_hdr}")

    em.label(s_hdr)
    s_phi = em.ssa("s_idx")
    m_phi = em.ssa("m_cur")
    l_phi = em.ssa("l_cur")
    s_next = em.ssa("s_next")
    m_latch = em.ssa("m_lat")
    l_latch = em.ssa("l_lat")
    em.emit(f"  {s_phi} = phi i32 [ 0, %{pred_blk} ], [ {s_next}, %{s_latch} ]")
    em.emit(f"  {m_phi} = phi float [ {_NEG_SENTINEL_F32}, %{pred_blk} ], [ {m_latch}, %{s_latch} ]")
    em.emit(f"  {l_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {l_latch}, %{s_latch} ]")
    s_in = em.ssa("s_in")
    em.emit(f"  {s_in} = icmp ult i32 {s_phi}, {splits}")
    em.emit(f"  br i1 {s_in}, label %{s_chk}, label %{s_done}")

    em.label(s_chk)
    s64 = em.ssa("s64")
    pl_off = em.ssa("pl_off")
    pl_idx = em.ssa("pl_idx")
    em.emit(f"  {s64} = zext i32 {s_phi} to i64")
    em.emit(f"  {pl_off} = mul nuw i64 {s64}, {Q_len}")
    em.emit(f"  {pl_idx} = add nuw i64 {pl_b_base}, {pl_off}")
    lse_s = em.load_elem_f32("%PARTIAL_LSE", pl_idx, TensorAtom.FP32, "lses")
    lbits = em.ssa("lbits")
    is_ninf = em.ssa("isninf")
    is_tiny = em.ssa("istiny")
    is_dead = em.ssa("isdead")
    is_valid = em.ssa("isval")
    em.emit(f"  {lbits} = bitcast float {lse_s} to i32")
    em.emit(f"  {is_ninf} = icmp eq i32 {lbits}, {_NEG_INF_I32_BITS}")
    em.emit(f"  {is_tiny} = fcmp ole float {lse_s}, {_NEG_EMPTY_THRESH_F32}")
    em.emit(f"  {is_dead} = or i1 {is_ninf}, {is_tiny}")
    em.emit(f"  {is_valid} = xor i1 {is_dead}, true")
    chk_pred = em.cur_block
    em.emit(f"  br i1 {is_valid}, label %{s_body}, label %{s_latch}")

    em.label(s_body)
    has_prev = em.ssa("hprev")
    m_cand = em.ssa("mcand")
    m_new = em.ssa("mnew")
    dm_old = em.ssa("dmo")
    dm_new = em.ssa("dmn")
    a_raw = em.ssa("araw")
    alpha = em.ssa("alpha")
    w_raw = em.ssa("wraw")
    w_s = em.ssa("ws")
    l_scaled = em.ssa("lsc")
    l_new = em.ssa("lnew")
    em.emit(f"  {has_prev} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {m_cand} = call fast float @air.fast_fmax.f32(float {m_phi}, float {lse_s}) #11")
    em.emit(f"  {m_new} = select i1 {has_prev}, float {m_cand}, float {lse_s}")
    em.emit(f"  {dm_old} = fsub fast float {m_phi}, {m_new}")
    em.emit(f"  {dm_new} = fsub fast float {lse_s}, {m_new}")
    em.emit(f"  {a_raw} = call fast float @air.fast_exp.f32(float {dm_old}) #11")
    em.emit(f"  {alpha} = select i1 {has_prev}, float {a_raw}, float 0.000000e+00")
    em.emit(f"  {w_raw} = call fast float @air.fast_exp.f32(float {dm_new}) #11")
    em.emit(f"  {w_s} = select i1 {has_prev}, float {w_raw}, float 1.000000e+00")
    em.emit(f"  {l_scaled} = fmul fast float {l_phi}, {alpha}")
    em.emit(f"  {l_new} = fadd fast float {l_scaled}, {w_s}")

    po_soff = em.ssa("po_so")
    po_row = em.ssa("po_row")
    em.emit(f"  {po_soff} = mul nuw i64 {s64}, {Q_len * D_v}")
    em.emit(f"  {po_row} = add nuw i64 {po_b_base}, {po_soff}")
    for di in range(n_d_iters):
        d_var = "%lane" if di == 0 else em.ssa(f"dv_{di}")
        if di > 0:
            em.emit(f"  {d_var} = add nuw i32 %lane, {di * 32}")
        d_ok = em.ssa(f"dok_{di}")
        do_d = em.lbl(f"cb_d{di}")
        nx_d = em.lbl(f"cb_n{di}")
        em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D_v}")
        em.emit(f"  br i1 {d_ok}, label %{do_d}, label %{nx_d}")
        em.label(do_d)
        d64 = em.ssa(f"d64_{di}")
        po_idx = em.ssa(f"poi_{di}")
        em.emit(f"  {d64} = zext i32 {d_var} to i64")
        em.emit(f"  {po_idx} = add nuw i64 {po_row}, {d64}")
        po_v = em.load_elem_f32("%PARTIAL_O", po_idx, TensorAtom.FP32, f"po{di}")
        o_old = em.ssa(f"oo_{di}")
        o_sc = em.ssa(f"osc_{di}")
        w_po = em.ssa(f"wpo_{di}")
        o_upd = em.ssa(f"ou_{di}")
        em.emit(f"  {o_old} = load float, float* {o_slots[di]}, align 4")
        em.emit(f"  {o_sc} = fmul fast float {o_old}, {alpha}")
        em.emit(f"  {w_po} = fmul fast float {w_s}, {po_v}")
        em.emit(f"  {o_upd} = fadd fast float {o_sc}, {w_po}")
        em.emit(f"  store float {o_upd}, float* {o_slots[di]}, align 4")
        em.emit(f"  br label %{nx_d}")
        em.label(nx_d)

    body_pred = em.cur_block
    em.emit(f"  br label %{s_latch}")

    em.label(s_latch)
    em.emit(f"  {m_latch} = phi float [ {m_phi}, %{chk_pred} ], [ {m_new}, %{body_pred} ]")
    em.emit(f"  {l_latch} = phi float [ {l_phi}, %{chk_pred} ], [ {l_new}, %{body_pred} ]")
    em.emit(f"  {s_next} = add nuw i32 {s_phi}, 1")
    em.emit(f"  br label %{s_hdr}")

    em.label(s_done)
    row_ok = em.ssa("row_nonempty")
    l_safe = em.ssa("l_safe")
    inv_raw = em.ssa("inv_raw")
    inv_l = em.ssa("inv_l")
    em.emit(f"  {row_ok} = fcmp ogt float {l_phi}, 0.000000e+00")
    em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {l_phi}, float {_f32_llvm_hex(1e-30)}) #11")
    em.emit(f"  {inv_raw} = fdiv fast float 1.000000e+00, {l_safe}")
    em.emit(f"  {inv_l} = select i1 {row_ok}, float {inv_raw}, float 0.000000e+00")

    for di in range(n_d_iters):
        d_var = "%lane" if di == 0 else em.ssa(f"od_{di}")
        if di > 0:
            em.emit(f"  {d_var} = add nuw i32 %lane, {di * 32}")
        d_ok = em.ssa(f"odok_{di}")
        do_s = em.lbl(f"st_d{di}")
        nx_s = em.lbl(f"nx_d{di}")
        em.emit(f"  {d_ok} = icmp ult i32 {d_var}, {D_v}")
        em.emit(f"  br i1 {d_ok}, label %{do_s}, label %{nx_s}")
        em.label(do_s)
        ov = em.ssa(f"ov_{di}")
        on = em.ssa(f"on_{di}")
        em.emit(f"  {ov} = load float, float* {o_slots[di]}, align 4")
        em.emit(f"  {on} = fmul fast float {ov}, {inv_l}")
        on = _emit_fused_epilogue_f32(em, on, plan, pfx=f"oep{di}")
        d64 = em.ssa(f"od64_{di}")
        o_idx = em.ssa(f"oi_{di}")
        em.emit(f"  {d64} = zext i32 {d_var} to i64")
        em.emit(f"  {o_idx} = add nuw i64 {o_base}, {d64}")
        em.store_elem_f32("%O", o_idx, on, o_atom, f"sto{di}")
        em.emit(f"  br label %{nx_s}")
        em.label(nx_s)

    if save_lse:
        is_l0 = em.ssa("isl0")
        st_lse = em.lbl("st_lse")
        em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
        em.emit(f"  br i1 {is_l0}, label %{st_lse}, label %{ret_blk}")
        em.label(st_lse)
        lg = em.ssa("lg")
        lse_v = em.ssa("lsev")
        ninf = em.ssa("ninf")
        lse_fin = em.ssa("lsefin")
        lse_idx = em.linear_offset_i64([("%b_idx", Q_len), ("%q_idx", 1)], "lsei")
        em.emit(f"  {lg} = call fast float @air.fast_log.f32(float {l_safe}) #11")
        em.emit(f"  {lse_v} = fadd fast float {m_phi}, {lg}")
        em.emit(f"  {ninf} = bitcast i32 {_NEG_INF_I32_BITS} to float")
        em.emit(f"  {lse_fin} = select i1 {row_ok}, float {lse_v}, float {ninf}")
        em.store_elem_f32("%LSE", lse_idx, lse_fin, TensorAtom.FP32, "stlse")
        em.emit(f"  br label %{ret_blk}")
    else:
        em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_split_c1_lse_stage1_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 1 of Split-Vocab Online-LSE (``C1_ONLINE_LSE``) -> ``PARTIAL_LSE[B, S, M]``."""
    contracts, maps = _find_nodes(prog.fold)
    has_contract = bool(contracts)
    meta = dict(prog.metadata)
    B = int(prog.batch)
    M = int(prog.m)
    dom_n = int(prog.fold.domain_extent)
    splits = max(1, int(meta.get("split_factor", prog.fold.split_factor)))
    chunk = max(1, int(meta.get("split_chunk", math.ceil(dom_n / splits))))

    if has_contract:
        cn = contracts[0]
        h_atom = cn.lhs.primary_atom
        w_atom = cn.rhs.primary_atom
        D = int(cn.k)
        _, h_dty, _ = _atom_llvm_ty(h_atom)
        _, w_dty, _ = _atom_llvm_ty(w_atom)
        dyn_args: tuple[tuple[str, str, str], ...] = (
            ("buf_r", h_dty, "H"),
            ("buf_r", w_dty, "W"),
            ("buf_w", "float", "PARTIAL_LSE"),
            ("lane", "", "lane"),
            ("group_u3", "", "group"),
        )
    else:
        x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
        _, x_dty, _ = _atom_llvm_ty(x_atom)
        dyn_args = (
            ("buf_r", x_dty, "X"),
            ("buf_w", "float", "PARTIAL_LSE"),
            ("lane", "", "lane"),
            ("group_u3", "", "group"),
        )

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %m_idx = extractelement <3 x i32> %group, i64 0")
    em.emit("  %s_idx = extractelement <3 x i32> %group, i64 1")
    em.emit("  %b_idx = extractelement <3 x i32> %group, i64 2")

    m_ok = em.ssa("m_ok")
    s_ok = em.ssa("s_ok")
    b_ok = em.ssa("b_ok")
    ms_ok = em.ssa("ms_ok")
    all_ok = em.ssa("all_ok")
    em.emit(f"  {m_ok} = icmp ult i32 %m_idx, {M}")
    em.emit(f"  {s_ok} = icmp ult i32 %s_idx, {splits}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {ms_ok} = and i1 {m_ok}, {s_ok}")
    em.emit(f"  {all_ok} = and i1 {ms_ok}, {b_ok}")
    do_row = em.lbl("do_row")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {all_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    v_start = em.ssa("v_start")
    v_eraw = em.ssa("v_eraw")
    v_lt = em.ssa("v_lt")
    v_end = em.ssa("v_end")
    j_init = em.ssa("j_init")
    em.emit(f"  {v_start} = mul nuw i32 %s_idx, {chunk}")
    em.emit(f"  {v_eraw} = add nuw i32 {v_start}, {chunk}")
    em.emit(f"  {v_lt} = icmp ult i32 {v_eraw}, {dom_n}")
    em.emit(f"  {v_end} = select i1 {v_lt}, i32 {v_eraw}, i32 {dom_n}")
    em.emit(f"  {j_init} = add nuw i32 {v_start}, %lane")

    pl_idx = em.linear_offset_i64([("%b_idx", splits * M), ("%s_idx", M), ("%m_idx", 1)], "pli")
    if has_contract:
        cn = contracts[0]
        h_atom = cn.lhs.primary_atom
        w_atom = cn.rhs.primary_atom
        D = int(cn.k)
        h_base = em.linear_offset_i64([("%b_idx", M * D), ("%m_idx", D)], "hb")
    else:
        x_base = em.linear_offset_i64([("%b_idx", M * dom_n), ("%m_idx", dom_n)], "xb")

    hdr = em.lbl("sl_hdr")
    body = em.lbl("sl_body")
    done = em.lbl("sl_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{hdr}")

    em.label(hdr)
    j_phi = em.ssa("j")
    m_phi = em.ssa("m_acc")
    l_phi = em.ssa("l_acc")
    j_nxt = em.ssa("jn")
    m_nxt = em.ssa("m_upd")
    l_nxt = em.ssa("l_upd")
    em.emit(f"  {j_phi} = phi i32 [ {j_init}, %{pred_blk} ], [ {j_nxt}, %{body}_latch ]")
    em.emit(f"  {m_phi} = phi float [ {_NEG_SENTINEL_F32}, %{pred_blk} ], [ {m_nxt}, %{body}_latch ]")
    em.emit(f"  {l_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {l_nxt}, %{body}_latch ]")
    j_in = em.ssa("j_in")
    em.emit(f"  {j_in} = icmp ult i32 {j_phi}, {v_end}")
    em.emit(f"  br i1 {j_in}, label %{body}, label %{done}")

    em.label(body)
    if has_contract:
        cn = contracts[0]
        w_base = em.linear_offset_i64([(j_phi, int(cn.k))], "wb")
        elem = _emit_contract_dot_f32(
            em, "%H", h_base, 1, cn.lhs.primary_atom, "%W", w_base, 1, cn.rhs.primary_atom, int(cn.k),
            cooperative_simd=False, pfx="slse_dot",
        )
    else:
        x_atom = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.FP32
        j64 = em.ssa("j64")
        x_idx = em.ssa("xi")
        em.emit(f"  {j64} = zext i32 {j_phi} to i64")
        em.emit(f"  {x_idx} = add nuw i64 {x_base}, {j64}")
        elem = em.load_elem_f32("%X", x_idx, x_atom, "x")

    guard_ok = "true"
    for mi, mnode in enumerate(maps):
        g_i = _emit_affine_guard_i1(em, mnode.guard, "%m_idx", j_phi, f"mg{mi}")
        if g_i != "true":
            if guard_ok == "true":
                guard_ok = g_i
            else:
                comb_g = em.ssa(f"gand{mi}")
                em.emit(f"  {comb_g} = and i1 {guard_ok}, {g_i}")
                guard_ok = comb_g
        if mnode.expr_kind in ("softcap", "score_mod", "act"):
            elem = _emit_map_coord_value_f32(em, mnode, elem, f"mc{mi}")

    xbits = em.ssa("xbits")
    is_ninf = em.ssa("isninf")
    is_tiny = em.ssa("istiny")
    is_dead = em.ssa("isdead")
    valid_e = em.ssa("eval")
    em.emit(f"  {xbits} = bitcast float {elem} to i32")
    em.emit(f"  {is_ninf} = icmp eq i32 {xbits}, {_NEG_INF_I32_BITS}")
    em.emit(f"  {is_tiny} = fcmp ole float {elem}, {_NEG_EMPTY_THRESH_F32}")
    em.emit(f"  {is_dead} = or i1 {is_ninf}, {is_tiny}")
    if guard_ok == "true":
        em.emit(f"  {valid_e} = xor i1 {is_dead}, true")
    else:
        nd = em.ssa("nd")
        em.emit(f"  {nd} = xor i1 {is_dead}, true")
        em.emit(f"  {valid_e} = and i1 {nd}, {guard_ok}")
    leaf_m = em.ssa("lm")
    leaf_l = em.ssa("ll")
    em.emit(f"  {leaf_m} = select i1 {valid_e}, float {elem}, float {_NEG_SENTINEL_F32}")
    em.emit(f"  {leaf_l} = select i1 {valid_e}, float 1.000000e+00, float 0.000000e+00")
    nm, nl = _emit_c1_lse_combine(em, m_phi, l_phi, leaf_m, leaf_l, "slse_st")
    em.emit(f"  br label %{body}_latch")
    em.label(f"{body}_latch")
    em.emit(f"  {m_nxt} = fadd fast float {nm}, 0.000000e+00")
    em.emit(f"  {l_nxt} = fadd fast float {nl}, 0.000000e+00")
    em.emit(f"  {j_nxt} = add nuw i32 {j_phi}, 32")
    em.emit(f"  br label %{hdr}")

    em.label(done)
    fin_m, fin_l = _emit_c1_simd_butterfly_reduce(em, "online_lse", (m_phi, l_phi), "slse_bf")
    is_l0 = em.ssa("isl0")
    st_blk = em.lbl("st_pl")
    em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
    em.emit(f"  br i1 {is_l0}, label %{st_blk}, label %{ret_blk}")
    em.label(st_blk)
    has_any = em.ssa("has_any")
    l_safe = em.ssa("lsafe")
    log_l = em.ssa("logl")
    lse_fin = em.ssa("lse_fin")
    ninf_f = em.ssa("ninff")
    lse_out = em.ssa("lse_out")
    em.emit(f"  {has_any} = fcmp ogt float {fin_l}, 0.000000e+00")
    em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {fin_l}, float {_f32_llvm_hex(1e-30)}) #11")
    em.emit(f"  {log_l} = call fast float @air.fast_log.f32(float {l_safe}) #11")
    em.emit(f"  {lse_fin} = fadd fast float {fin_m}, {log_l}")
    em.emit(f"  {ninf_f} = bitcast i32 {_NEG_INF_I32_BITS} to float")
    em.emit(f"  {lse_out} = select i1 {has_any}, float {lse_fin}, float {ninf_f}")
    em.store_elem_f32("%PARTIAL_LSE", pl_idx, lse_out, TensorAtom.FP32, "stpl")
    em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


def _lower_split_c1_lse_stage2_kernel(
    prog: TileMonoidProgram,
    kernel_name: str,
) -> tuple[AirKernelSpec, str]:
    """Lower Stage 2 of Split-Vocab Online-LSE (``C1_ONLINE_LSE``): combine ``PARTIAL_LSE[B, S, M]`` -> ``LSE[B, M]``."""
    meta = dict(prog.metadata)
    B = int(prog.batch)
    M = int(prog.m)
    splits = max(1, int(meta.get("split_factor", prog.fold.domain_extent)))

    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r", "float", "PARTIAL_LSE"),
        ("buf_w", "float", "LSE"),
        ("lane", "", "lane"),
        ("group_u2", "", "group"),
    )

    em = _AirFuncEmitter(kernel_name)
    em.emit("  %m_idx = extractelement <2 x i32> %group, i64 0")
    em.emit("  %b_idx = extractelement <2 x i32> %group, i64 1")
    m_ok = em.ssa("m_ok")
    b_ok = em.ssa("b_ok")
    mb_ok = em.ssa("mb_ok")
    em.emit(f"  {m_ok} = icmp ult i32 %m_idx, {M}")
    em.emit(f"  {b_ok} = icmp ult i32 %b_idx, {B}")
    em.emit(f"  {mb_ok} = and i1 {m_ok}, {b_ok}")
    do_row = em.lbl("do_row")
    ret_blk = em.lbl("ret")
    em.emit(f"  br i1 {mb_ok}, label %{do_row}, label %{ret_blk}")

    em.label(do_row)
    pl_base = em.linear_offset_i64([("%b_idx", splits * M), ("%m_idx", 1)], "plb")
    row_flat = em.linear_offset_i64([("%b_idx", M), ("%m_idx", 1)], "rflat")

    hdr = em.lbl("s2_hdr")
    body = em.lbl("s2_body")
    done = em.lbl("s2_done")
    pred_blk = em.cur_block
    em.emit(f"  br label %{hdr}")

    em.label(hdr)
    s_phi = em.ssa("s")
    m_phi = em.ssa("m_acc")
    l_phi = em.ssa("l_acc")
    s_nxt = em.ssa("sn")
    m_nxt = em.ssa("m_upd")
    l_nxt = em.ssa("l_upd")
    em.emit(f"  {s_phi} = phi i32 [ %lane, %{pred_blk} ], [ {s_nxt}, %{body}_latch ]")
    em.emit(f"  {m_phi} = phi float [ {_NEG_SENTINEL_F32}, %{pred_blk} ], [ {m_nxt}, %{body}_latch ]")
    em.emit(f"  {l_phi} = phi float [ 0.000000e+00, %{pred_blk} ], [ {l_nxt}, %{body}_latch ]")
    s_in = em.ssa("s_in")
    em.emit(f"  {s_in} = icmp ult i32 {s_phi}, {splits}")
    em.emit(f"  br i1 {s_in}, label %{body}, label %{done}")

    em.label(body)
    s64 = em.ssa("s64")
    soff = em.ssa("soff")
    pidx = em.ssa("pidx")
    em.emit(f"  {s64} = zext i32 {s_phi} to i64")
    em.emit(f"  {soff} = mul nuw i64 {s64}, {M}")
    em.emit(f"  {pidx} = add nuw i64 {pl_base}, {soff}")
    elem = em.load_elem_f32("%PARTIAL_LSE", pidx, TensorAtom.FP32, "pe")
    xbits = em.ssa("xbits")
    is_ninf = em.ssa("isninf")
    is_tiny = em.ssa("istiny")
    is_dead = em.ssa("isdead")
    valid_e = em.ssa("eval")
    em.emit(f"  {xbits} = bitcast float {elem} to i32")
    em.emit(f"  {is_ninf} = icmp eq i32 {xbits}, {_NEG_INF_I32_BITS}")
    em.emit(f"  {is_tiny} = fcmp ole float {elem}, {_NEG_EMPTY_THRESH_F32}")
    em.emit(f"  {is_dead} = or i1 {is_ninf}, {is_tiny}")
    em.emit(f"  {valid_e} = xor i1 {is_dead}, true")
    leaf_m = em.ssa("lm")
    leaf_l = em.ssa("ll")
    em.emit(f"  {leaf_m} = select i1 {valid_e}, float {elem}, float {_NEG_SENTINEL_F32}")
    em.emit(f"  {leaf_l} = select i1 {valid_e}, float 1.000000e+00, float 0.000000e+00")
    nm, nl = _emit_c1_lse_combine(em, m_phi, l_phi, leaf_m, leaf_l, "s2_st")
    em.emit(f"  br label %{body}_latch")
    em.label(f"{body}_latch")
    em.emit(f"  {m_nxt} = fadd fast float {nm}, 0.000000e+00")
    em.emit(f"  {l_nxt} = fadd fast float {nl}, 0.000000e+00")
    em.emit(f"  {s_nxt} = add nuw i32 {s_phi}, 32")
    em.emit(f"  br label %{hdr}")

    em.label(done)
    fin_m, fin_l = _emit_c1_simd_butterfly_reduce(em, "online_lse", (m_phi, l_phi), "s2lse_bf")
    is_l0 = em.ssa("isl0")
    st_blk = em.lbl("st_lse")
    em.emit(f"  {is_l0} = icmp eq i32 %lane, 0")
    em.emit(f"  br i1 {is_l0}, label %{st_blk}, label %{ret_blk}")
    em.label(st_blk)
    has_any = em.ssa("has_any")
    l_safe = em.ssa("lsafe")
    log_l = em.ssa("logl")
    lse_fin = em.ssa("lse_fin")
    ninf_f = em.ssa("ninff")
    lse_out = em.ssa("lse_out")
    em.emit(f"  {has_any} = fcmp ogt float {fin_l}, 0.000000e+00")
    em.emit(f"  {l_safe} = call fast float @air.fast_fmax.f32(float {fin_l}, float {_f32_llvm_hex(1e-30)}) #11")
    em.emit(f"  {log_l} = call fast float @air.fast_log.f32(float {l_safe}) #11")
    em.emit(f"  {lse_fin} = fadd fast float {fin_m}, {log_l}")
    em.emit(f"  {ninf_f} = bitcast i32 {_NEG_INF_I32_BITS} to float")
    em.emit(f"  {lse_out} = select i1 {has_any}, float {lse_fin}, float {ninf_f}")
    em.store_elem_f32("%LSE", row_flat, lse_out, TensorAtom.FP32, "stlse")
    em.emit(f"  br label %{ret_blk}")

    em.label(ret_blk)
    em.emit("  ret void")
    spec = AirKernelSpec(kernel_name, "air_dyn", 32, dyn_args)
    return spec, em.finalize_function(dyn_args)


# ---------------------------------------------------------------------------
# 6. Unified Dispatcher & Public API
# ---------------------------------------------------------------------------


def _resolve_matrix_unit_choice(
    use_simdgroup_matrix: bool,
    use_matrix_units: bool | str | None,
    *,
    m: int,
    n: int,
    k: int,
    eligible: bool,
) -> bool:
    if not eligible:
        return False
    if use_matrix_units is False:
        return False
    if use_matrix_units is True or use_simdgroup_matrix:
        return True
    if isinstance(use_matrix_units, str) and use_matrix_units.strip().lower() == "auto":
        return (m >= 16) and (n >= 16) and (k >= 16)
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
    kname = _sanitize_ident(kernel_name or f"air_tm_{prog.name}")
    plan = _extract_epilogue_plan(prog, epilogue_expr)
    contracts, _ = _find_nodes(prog.fold)
    mon = prog.monoid
    alg_cls = int(mon.alg_class)
    mk = mon.combine_kind
    meta = dict(prog.metadata)
    split_stage = int(meta.get("split_stage", 0))

    eff_skip_fwht = bool(skip_fwht or plan.skip_fwht)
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

    uses_sg8x8 = False
    tile_m = 0
    tile_n = 0
    ind = prog.indirect_domain
    indirect_mode = ind.mode if ind is not None else ""
    num_strata = max(
        (len(c.rhs.domain.strata) for c in contracts if c.rhs.domain.strata),
        default=1,
    )
    sram_swizzle_bits = max((lm.swizzle_bits for _, lm in prog.sram_layouts), default=0)

    if split_stage == 1:
        if alg_cls == ALG_C0_COMM and mk == "sum":
            spec, fn_ir = _lower_split_c0_stage1_kernel(prog, kname)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
            spec, fn_ir = _lower_split_c1_softmax_stage1_kernel(prog, kname)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_lse":
            spec, fn_ir = _lower_split_c1_lse_stage1_kernel(prog, kname)
        else:
            raise ValueError(
                f"Unsupported SplitReduction Stage 1 monoid: alg_class={alg_cls}, combine_kind={mk!r}"
            )
    elif split_stage == 2:
        if alg_cls == ALG_C0_COMM and mk == "sum":
            spec, fn_ir = _lower_split_c0_stage2_kernel(prog, kname, plan)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
            spec, fn_ir = _lower_split_c1_softmax_stage2_kernel(prog, kname, plan)
        elif alg_cls == ALG_C1_LIFTED and mk == "online_lse":
            spec, fn_ir = _lower_split_c1_lse_stage2_kernel(prog, kname)
        else:
            raise ValueError(
                f"Unsupported SplitReduction Stage 2 monoid: alg_class={alg_cls}, combine_kind={mk!r}"
            )
    elif ind is not None:
        if ind.mode == "grouped_moe":
            spec, fn_ir = _lower_indirect_grouped_moe_kernel(
                prog, kname, plan, weight_micro=weight_micro
            )
        elif ind.mode == "paged_kv":
            spec, fn_ir = _lower_indirect_paged_kv_kernel(
                prog, kname, plan, kv_micro=kv_micro
            )
        elif ind.mode == "ragged_ep":
            spec, fn_ir = _lower_indirect_ragged_ep_kernel(prog, kname, plan)
        else:
            raise ValueError(f"Unsupported IndirectTileDomain mode: {ind.mode!r}")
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
            use_simdgroup_matrix,
            use_matrix_units,
            m=int(cn0.m) if cn0 is not None else 0,
            n=int(cn0.n) if cn0 is not None else 0,
            k=int(cn0.k) if cn0 is not None else 0,
            eligible=eligible,
        ):
            spec, fn_ir, tile_m, tile_n = _lower_c0_contract_sg8x8_kernel(prog, kname, plan)
            uses_sg8x8 = True
        else:
            spec, fn_ir = _lower_c0_contract_kernel(prog, kname, plan, weight_micro=weight_micro)
    elif alg_cls == ALG_C1_LIFTED and mk in ("online_lse", "welford"):
        spec, fn_ir = _lower_c1_row_reduce_kernel(prog, kname, plan)
    elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
        qk0 = contracts[0] if len(contracts) >= 2 else None
        pv0 = contracts[1] if len(contracts) >= 2 else None
        eligible = (
            qk0 is not None
            and pv0 is not None
            and kv_micro is None
            and prog.dual_view_kv is None
            and int(qk0.k) >= 8
            and int(pv0.n) >= 8
        )
        if _resolve_matrix_unit_choice(
            use_simdgroup_matrix,
            use_matrix_units,
            m=int(qk0.m) if qk0 is not None else 0,
            n=int(qk0.n) if qk0 is not None else 0,
            k=int(qk0.k) if qk0 is not None else 0,
            eligible=eligible,
        ):
            spec, fn_ir, tile_m, tile_n = _lower_c1_online_softmax_sg8x8_kernel(prog, kname, plan)
            uses_sg8x8 = True
        else:
            spec, fn_ir = _lower_c1_online_softmax_kernel(prog, kname, plan, kv_micro=kv_micro)
    elif alg_cls == ALG_C2_INTERVAL and mk == "affine_scan":
        spec, fn_ir = _lower_c2_affine_scan_kernel(prog, kname, plan)
    elif alg_cls == ALG_C2_INTERVAL and mk == "matrix_scan":
        spec, fn_ir = _lower_c2_matrix_scan_kernel(prog, kname, plan)
    else:
        raise ValueError(
            f"Unsupported TileMonoidProgram monoid: alg_class={alg_cls}, combine_kind={mk!r}"
        )

    if uses_sg8x8:
        air_backend = AppleAirTileBackend()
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
    """Lower a single ``TileMonoidProgram`` + optional ``TileOpExpr`` & ``CodecExpr`` into AIR LLVM IR.

    Args:
        prog: Typed ``TileMonoidProgram`` produced by any ``tile_monoid_ir`` lifter
            (including ``IndirectTileDomain`` programs for ``grouped_moe``, ``paged_kv``, ``ragged_ep``).
        kernel_name: Optional override for the emitted AIR kernel symbol name.
        epilogue_expr: Optional composable ``TileOpExpr`` (softcap, bias, residual_add, act,
            ``ortho(FWHT64)``, or ``skip_fwht``).
        cap: Optional ``AirCapability`` (auto-resolved via ``resolve_air_capability()`` if omitted).
        weight_codec: Optional ``CodecExpr`` spliced into ``ContractNode`` / ``grouped_moe`` weight decode.
        kv_codec: Optional ``CodecExpr`` spliced into ``online_softmax`` / ``paged_kv`` K/V decode.
        skip_fwht: Homomorphically elide FWHT64 when activations are already in Hadamard basis.
        use_simdgroup_matrix: Emit Apple ``air.simdgroup_matrix_8x8`` hardware MMA kernels for
            eligible ``ContractNode`` GEMM and ``online_softmax`` FlashAttention programs.
        use_matrix_units: Explicit override (``True``, ``False``, ``"auto"`` when ``M,N,K >= 16``, or ``None``).

    Returns:
        ``(ir_text, report)`` where ``ir_text`` is a complete AIR LLVM IR module ready for
        ``compile_air_metallib(ir_text, cap, validate=True)``.
    """
    type_check_program(
        prog,
        skip_fwht=skip_fwht,
        weight_codec=weight_codec,
        kv_codec=kv_codec,
    )
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled Apple Silicon AirCapability available for current host")
    mb = AirModuleBuilder(resolved, module_name=f"tile_monoid_{_sanitize_ident(prog.name)}")
    report = _lower_program_into_builder(
        mb,
        prog,
        kernel_name=kernel_name,
        epilogue_expr=epilogue_expr,
        weight_codec=weight_codec,
        kv_codec=kv_codec,
        skip_fwht=skip_fwht,
        use_simdgroup_matrix=use_simdgroup_matrix,
        use_matrix_units=use_matrix_units,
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


def _resolve_per_program_flag(
    flag_arg: Any,
    n_progs: int,
    arg_name: str,
) -> list[Any]:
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
    """Lower and compile ALL ``programs`` into ONE validated Apple Metal 4 ``.metallib``.

    Args:
        programs: Sequence of ``TileMonoidProgram``s (spanning C0, C1, C2, and ``IndirectTileDomain``).
        kernel_names: Optional per-program kernel names (auto-deduplicated when omitted).
        epilogues: Optional per-program composable ``TileOpExpr`` epilogues.
        cap: Optional ``AirCapability`` (auto-resolved when omitted).
        validate: Whether to run Apple's ``air-validate`` on the compiled ``.metallib``.
        weight_codec: Optional ``CodecExpr`` (or per-program sequence) spliced into ``ContractNode`` / ``grouped_moe``.
        kv_codec: Optional ``CodecExpr`` (or per-program sequence) spliced into ``online_softmax`` / ``paged_kv``.
        skip_fwht: Homomorphically elide FWHT64 inside lowered ``CodecMicroProgram``s.
        use_simdgroup_matrix: Enable ``air.simdgroup_matrix_8x8`` hardware MMA (single bool or per-program).
        use_matrix_units: Optional override (``True``, ``False``, ``"auto"``, ``None``, or per-program sequence).

    Returns:
        ``(metallib_bytes, reports)`` with ``metallib_bytes`` populated on every report.
    """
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
        type_check_program(
            prog,
            skip_fwht=skip_fwht,
            weight_codec=w_codecs[idx],
            kv_codec=k_codecs[idx],
        )
        req_name = kernel_names[idx] if kernel_names is not None else None
        ep_expr = epilogues[idx] if epilogues is not None else None
        base_name = _sanitize_ident(req_name or f"air_tm_{prog.name}")
        kname = base_name
        suffix = 1
        while kname in used_names:
            kname = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(kname)
        rep = _lower_program_into_builder(
            mb,
            prog,
            kernel_name=kname,
            epilogue_expr=ep_expr,
            weight_codec=w_codecs[idx],
            kv_codec=k_codecs[idx],
            skip_fwht=skip_fwht,
            use_simdgroup_matrix=bool(sg_flags[idx]),
            use_matrix_units=mu_flags[idx],
        )
        raw_reports.append(rep)

    ir_text = mb.build_ir()
    blob = compile_air_metallib(ir_text, resolved, validate=validate)
    nbytes = len(blob)
    reports = [replace(r, metallib_bytes=nbytes) for r in raw_reports]
    return blob, reports


def compile_split_reduction_air_metallib(
    split_plan: SplitReductionPlan,
    *,
    kernel_prefix: str | None = None,
    epilogue_expr: TileOpExpr | None = None,
    cap: AirCapability | None = None,
    validate: bool = True,
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Lower and compile BOTH stages of a ``SplitReductionPlan`` into ONE validated ``.metallib``.

    Compiles Stage 1 (parallel partial fold with deferred epilogue) and Stage 2
    (monoid reduction across ``splits`` partials + fused original epilogue & optional
    ``epilogue_expr``) for Split-K GEMM (``C0_ADD``), Split-KV FlashDecoding
    (``C1_ONLINE_SOFTMAX``), and Split-Vocab Online-LSE (``C1_ONLINE_LSE``).
    """
    if not isinstance(split_plan, SplitReductionPlan):
        raise TypeError(f"Expected SplitReductionPlan, got {type(split_plan)}")
    pfx = _sanitize_ident(kernel_prefix or f"air_tm_{split_plan.original_prog.name}_split{split_plan.splits}")
    knames = (f"{pfx}_stage1", f"{pfx}_stage2")
    # Epilogue is strictly deferred to Stage 2
    return compile_tile_monoid_air_metallib(
        (split_plan.stage1_partial_prog, split_plan.stage2_combine_prog),
        kernel_names=knames,
        epilogues=(None, epilogue_expr),
        cap=cap,
        validate=validate,
    )


def lower_coded_ir_to_air(
    coded_ir: Any,
    *,
    prefix: str = "coded",
) -> dict[str, Any]:
    """Sealed lowering entry point: accepts ONLY a solver-minted ``CodedIR``.

    Rejects unsealed ``AlgIR``, raw ``fx.GraphModule``, or forged wrappers via
    ``require_coded_ir(coded_ir)``. Lowers every contraction through
    ``codec_micro_ir`` (emitting zero-load elision for ``ATOM_ZERO``, direct
    INT8-codomain SRAM/SIMD LUT AIR SSA for ``StreamLutCode(b)`` and the ``2@4``
    honest default targeting ``dv_i8_tg_i8_i32_v2``), and resolves every
    collective crossing through ``algebra.resolve_wire_op``.
    """
    from .algebra import resolve_wire_op
    from .codec_algebra import ATOM_ZERO
    from .codec_micro_ir import emit_codec_air_ssa, emit_codec_air_ssa_i8, lower_codec_expr
    from .codec_registry import ExecCodomain
    from .magnitude_ir import AlgContractNode, AlgCrossingNode, AlgOnlineMonoidNode, require_coded_ir

    cir = require_coded_ir(coded_ir)
    kernels: list[dict[str, Any]] = []
    for nd in cir.alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            rw = cir.representation_for(nd.rhs)
            rx = cir.representation_for(nd.lhs)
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
            w_ssa = emit_codec_air_ssa_i8(w_prog, f"{prefix}_{nd.node_id}_w") if use_i8 else emit_codec_air_ssa(w_prog, f"{prefix}_{nd.node_id}_w")
            x_ssa = emit_codec_air_ssa_i8(x_prog, f"{prefix}_{nd.node_id}_x") if use_i8 else emit_codec_air_ssa(x_prog, f"{prefix}_{nd.node_id}_x")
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
                "weight_air_ssa": w_ssa,
                "act_air_ssa": x_ssa,
            })
        elif isinstance(nd, AlgCrossingNode):
            rc = cir.representation_for(nd.node_id)
            if rc.is_measure_zero or rc.codec == ATOM_ZERO:
                kernels.append({
                    "node_id": nd.node_id,
                    "kind": "zero_elided_crossing",
                    "wire_op": 0,
                    "wire_bytes": 0,
                })
                continue
            wire_op = resolve_wire_op(nd.monoid, rc.codec)
            kernels.append({
                "node_id": nd.node_id,
                "kind": "coded_crossing",
                "monoid": nd.monoid.kind.value,
                "wire_codec": rc.codec.label(),
                "wire_op": wire_op,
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
    "lower_coded_ir_to_air",
    "lower_tile_monoid_to_air",
    "compile_tile_monoid_air_metallib",
    "compile_split_reduction_air_metallib",
]
