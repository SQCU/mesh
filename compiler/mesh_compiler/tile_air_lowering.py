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
import re
from typing import Any, Sequence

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
    ContractNode,
    MapCoordNode,
    MonoidFoldNode,
    MonoidSpec,
    OrthoTransformKind,
    TensorType,
    TileMonoidProgram,
    TileOpExpr,
)

# Finite sentinel used inside fast-math AIR kernels so (-inf) - (-inf) can never produce NaN.
_NEG_SENTINEL_F32 = _f32_llvm_hex(-1.0e30)
_NEG_EMPTY_THRESH_F32 = _f32_llvm_hex(-1.0e29)
_NEG_INF_I32_BITS = -8388608  # 0xFF800000 as signed i32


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
            elif op in ("bias", "add_bias"):
                has_bias = True
            elif op in ("residual", "add_residual"):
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

    def finalize_function(self, dyn_args: Sequence[tuple[str, str, str]]) -> str:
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
            f"\n{g_hdr}define void @{self.kernel_name}({', '.join(params)}) local_unnamed_addr #0 {{\n"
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


def _emit_c1_simd_butterfly_reduce(
    em: _AirFuncEmitter,
    combine_kind: str,
    carriers: tuple[str, ...],
    pfx: str = "bfly",
) -> tuple[str, ...]:
    """Unified 5-step in-register SIMD-group butterfly tree reduction for ANY ``ALG_C1_LIFTED`` monoid."""
    cur = carriers
    for st, mask in enumerate((16, 8, 4, 2, 1)):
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

    def _compute_one_col(n_var: str, pfx: str) -> tuple[str, str]:
        n_ok = em.ssa(f"{pfx}_nok")
        em.emit(f"  {n_ok} = icmp ult i32 {n_var}, {N}")
        do_c = em.lbl(f"{pfx}_do")
        mg_c = em.lbl(f"{pfx}_mg")
        skip_pred = em.cur_block
        em.emit(f"  br i1 {n_ok}, label %{do_c}, label %{mg_c}")

        em.label(do_c)
        b_base = em.linear_offset_i64([("%b_idx", sb_b), (n_var, sb_n)], f"{pfx}_bb")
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
        em.store_elem_f32("%O", o0_idx, z0, o_atom, "s0")
        em.emit(f"  br label %{chk1}")
        em.label(chk1)
        em.emit(f"  br i1 {ok1}, label %{st1}, label %{ret_blk}")
        em.label(st1)
        o1_idx = em.linear_offset_i64([("%b_idx", so_b), ("%m_idx", so_m), ("%n1", so_n)], "o1")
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
# 6. Unified Dispatcher & Public API
# ---------------------------------------------------------------------------


def _lower_program_into_builder(
    mb: AirModuleBuilder,
    prog: TileMonoidProgram,
    *,
    kernel_name: str | None = None,
    epilogue_expr: TileOpExpr | None = None,
    weight_codec: CodecExpr | None = None,
    kv_codec: CodecExpr | None = None,
    skip_fwht: bool = False,
) -> TileAirLoweringReport:
    """Recursively lower one ``TileMonoidProgram`` into ``mb`` and return its report."""
    kname = _sanitize_ident(kernel_name or f"air_tm_{prog.name}")
    plan = _extract_epilogue_plan(prog, epilogue_expr)
    contracts, _ = _find_nodes(prog.fold)
    mon = prog.monoid
    alg_cls = int(mon.alg_class)
    mk = mon.combine_kind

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

    if alg_cls == ALG_C0_COMM and mk == "sum":
        spec, fn_ir = _lower_c0_contract_kernel(prog, kname, plan, weight_micro=weight_micro)
    elif alg_cls == ALG_C1_LIFTED and mk in ("online_lse", "welford"):
        spec, fn_ir = _lower_c1_row_reduce_kernel(prog, kname, plan)
    elif alg_cls == ALG_C1_LIFTED and mk == "online_softmax":
        spec, fn_ir = _lower_c1_online_softmax_kernel(prog, kname, plan, kv_micro=kv_micro)
    elif alg_cls == ALG_C2_INTERVAL and mk == "affine_scan":
        spec, fn_ir = _lower_c2_affine_scan_kernel(prog, kname, plan)
    elif alg_cls == ALG_C2_INTERVAL and mk == "matrix_scan":
        spec, fn_ir = _lower_c2_matrix_scan_kernel(prog, kname, plan)
    else:
        raise ValueError(
            f"Unsupported TileMonoidProgram monoid: alg_class={alg_cls}, combine_kind={mk!r}"
        )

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
) -> tuple[str, TileAirLoweringReport]:
    """Lower a single ``TileMonoidProgram`` + optional ``TileOpExpr`` & ``CodecExpr`` into AIR LLVM IR.

    Args:
        prog: Typed ``TileMonoidProgram`` produced by any ``tile_monoid_ir`` lifter.
        kernel_name: Optional override for the emitted AIR kernel symbol name.
        epilogue_expr: Optional composable ``TileOpExpr`` (softcap, bias, residual, act,
            ``ortho(FWHT64)``, or ``skip_fwht``).
        cap: Optional ``AirCapability`` (auto-resolved via ``resolve_air_capability()`` if omitted).
        weight_codec: Optional ``CodecExpr`` spliced into ``ContractNode`` weight decode via ``CodecMicroIR``.
        kv_codec: Optional ``CodecExpr`` spliced into ``online_softmax`` K/V decode via ``CodecMicroIR``.
        skip_fwht: Homomorphically elide FWHT64 when activations are already in Hadamard basis.

    Returns:
        ``(ir_text, report)`` where ``ir_text`` is a complete AIR LLVM IR module ready for
        ``compile_air_metallib(ir_text, cap, validate=True)``.
    """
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
) -> tuple[bytes, list[TileAirLoweringReport]]:
    """Lower and compile ALL ``programs`` into ONE validated Apple Metal 4 ``.metallib``.

    Args:
        programs: Sequence of ``TileMonoidProgram``s (spanning any mix of C0, C1, C2).
        kernel_names: Optional per-program kernel names (auto-deduplicated when omitted).
        epilogues: Optional per-program composable ``TileOpExpr`` epilogues.
        cap: Optional ``AirCapability`` (auto-resolved when omitted).
        validate: Whether to run Apple's ``air-validate`` on the compiled ``.metallib``.
        weight_codec: Optional ``CodecExpr`` (or per-program sequence) spliced into ``ContractNode``.
        kv_codec: Optional ``CodecExpr`` (or per-program sequence) spliced into ``online_softmax``.
        skip_fwht: Homomorphically elide FWHT64 inside lowered ``CodecMicroProgram``s.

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

    mb = AirModuleBuilder(resolved, module_name="mesh_tile_monoid_unified_air")
    used_names: set[str] = set()
    raw_reports: list[TileAirLoweringReport] = []

    for idx, prog in enumerate(programs):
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
        )
        raw_reports.append(rep)

    ir_text = mb.build_ir()
    blob = compile_air_metallib(ir_text, resolved, validate=validate)
    nbytes = len(blob)
    reports = [replace(r, metallib_bytes=nbytes) for r in raw_reports]
    return blob, reports


__all__ = [
    "TileAirLoweringReport",
    "lower_tile_monoid_to_air",
    "compile_tile_monoid_air_metallib",
]
