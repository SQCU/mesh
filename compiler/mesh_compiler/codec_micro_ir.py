# SPDX-License-Identifier: Apache-2.0
"""Factored Compositional Micro-IR & Table-Driven Backend Visitors for ``CodecExpr``.

All 10 ``CodecExpr`` constructors lower recursively into ONE pure-functional SSA
``CodecMicroProgram`` AST, visited by compact table-driven emitters:
  - ``CodecAirVisitor``    -> ``emit_codec_air_ssa``, ``emit_codec_air_ssa_i8``
  - ``CodecCStyleVisitor`` -> ``emit_codec_cuda``, ``emit_codec_msl``, ``emit_codec_msl_i8``
  - ``emit_codec_ptx``     -> SM120 PTX visitor
  - ``eval_codec_micro_program`` -> pure-Python reference interpreter
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import struct
from typing import Any, Literal

from .codec_algebra import (
    AtomKind, BlockSplitSum, CodecAtom, CodecExpr, DiagonalGauge, KVCacheCodec,
    OrthoWrap, RecurrentCarryCodec, ResidualCode, ScaleFmt, SparseOutlierSplit,
    StreamLutCode, SubspaceSplitSum, WireCodecExpr, effective_bpe,
)
from .codec_algebra import IDENTITY_BASIS, OrthoKind, RAD_FWHT64_BASIS

_MASK64 = (1 << 64) - 1
_RAD_BASE_MASK64 = int(RAD_FWHT64_BASIS.rad_sign_mask) & _MASK64
_E2M1_LUT: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_BITS_TO_PACKING: dict[int, str] = {1: "packed_b1", 2: "packed_b2", 3: "packed_b3", 4: "nibble", 6: "packed6_3w8l"}


# ---------------------------------------------------------------------------
# 1. Immutable Typed Micro-IR AST
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BufferSpec:
    name: str
    dtype: str
    role: str
    block_bytes: int
    is_scalar: bool = False
    read_only: bool = True


@dataclass(frozen=True)
class LoadBitsOp:
    out: str
    buf_name: str
    bitwidth: int
    packing: str
    block_size: int = 64
    byte_offset: int = 0
    signed: bool = False
    stratum: str = ""


@dataclass(frozen=True)
class DequantAtomOp:
    out: str
    src: str
    atom_kind: str
    lut_buf: str | None = None
    bias: int = 0
    lut_entries: int = 16
    output_codomain: Literal["f32", "i8"] = "f32"
    rvq_stages: int = 1
    lattice_coset: str | None = None
    coset_buf: str | None = None
    entropy_wrap: str | None = None
    rans_words_buf: str | None = None
    rans_lut_buf: str | None = None
    rans_state_buf: str | None = None
    rans_count_buf: str | None = None
    mealy_alpha_idx: int = 4


@dataclass(frozen=True)
class ScaleApplyOp:
    out: str
    src: str
    scale_buf: str | None
    scale_fmt: str
    block_size: int = 64
    row_scale_buf: str | None = None
    global_scale_mode: str = "none"


@dataclass(frozen=True)
class DiagonalGaugeOp:
    out: str
    src: str
    diag_buf: str
    inverse: bool = True
    alpha: float = 0.5
    folded_into_norm: bool = True


@dataclass(frozen=True)
class OrthoTransformOp:
    out: str
    src: str
    kind: str
    block_size: int = 64
    rad_sign_mask: int = 0
    walsh_row: int = 0
    uses_trait_walsh: bool = False
    negate_sign_parity: bool = False
    apply_pre_sign: bool = False
    apply_post_sign: bool = False
    is_transposed: bool = False
    is_self_adjoint: bool = True


@dataclass(frozen=True)
class CombineStrataOp:
    out: str
    sources: tuple[str, ...]
    op: str = "add"
    stratum_ranges: tuple[tuple[int, int], ...] = ()
    selector: str | None = None
    kind: str = "generic"
    sparse_k: int = 0
    sparse_idx_buf: str | None = None
    sparse_val_buf: str | None = None
    sparse_val_dtype: str = "bf16"
    sparse_i8_codomain: bool = False
    saturate_i8: bool = False
    residual_rank: int = 0
    residual_scale_buf: str | None = None


@dataclass(frozen=True)
class QuantEncodeOp:
    out: str
    src: str
    out_buf: str
    scale_buf: str | None
    atom_kind: str
    scale_fmt: str
    bitwidth: int
    packing: str
    block_size: int = 64
    row_scale_buf: str | None = None
    global_scale_mode: str = "none"


@dataclass(frozen=True)
class ResidualSubOp:
    dst: str
    lhs: str
    rhs: str

    @property
    def out(self) -> str:
        return self.dst


@dataclass(frozen=True)
class SliceStratumOp:
    dst: str
    src: str
    col_start: int
    col_width: int

    @property
    def out(self) -> str:
        return self.dst


CodecMicroOp = (
    LoadBitsOp | DequantAtomOp | ScaleApplyOp | DiagonalGaugeOp | OrthoTransformOp
    | CombineStrataOp | QuantEncodeOp | ResidualSubOp | SliceStratumOp
)


@dataclass(frozen=True)
class CodecMicroProgram:
    ops: tuple[CodecMicroOp, ...]
    inputs: tuple[BufferSpec, ...]
    outputs: tuple[BufferSpec, ...]
    result_ssa: str
    direction: Literal["decode", "encode"]
    source_expr: CodecExpr
    effective_bpe: float
    is_adjoint: bool
    skip_fwht: bool = False
    block_size: int = 64
    metal4_kernel: str = ""
    metal4_helpers: tuple[str, ...] = ()
    fc_lut_bits: int | None = None
    fc_sparse_outlier: int = 0


# ---------------------------------------------------------------------------
# 2. Leaf Atom Physical Table & Recursive CodecExpr -> CodecMicroProgram
# ---------------------------------------------------------------------------

_ATOM_SPEC: dict[AtomKind, tuple[Any, ...]] = {
    AtomKind.FP4_E2M1: ("NVFP4", 4, "nibble", "u8", 32, False, 0, "e4m3", "u8", 16, 4, "global_f32", False),
    AtomKind.FP8_E4M3: ("MXFP8", 8, "byte", "u8", 64, False, 0, "e8m0", "u8", 32, 2, "none", False),
    AtomKind.INT8: ("INT8", 8, "byte", "u8", 64, True, 0, "fp16", "f16", 64, 2, "none", False),
    AtomKind.INT6: ("INT6", 6, "packed6_3w8l", "u32", 48, False, -31, "fp16", "f16", 64, 2, "none", False),
    AtomKind.INT4: ("INT4", 4, "nibble", "u8", 32, True, 0, "fp16", "f16", 64, 2, "none", False),
    AtomKind.LUT4_16: ("LUT16", 4, "nibble", "u8", 32, False, 0, "fp16", "f16", 64, 2, "none", True),
    AtomKind.RVQ_27B: ("LUT16", 4, "nibble", "u8", 32, False, 0, "fp16", "f16", 64, 2, "none", True),
    AtomKind.BF16: ("BF16", 16, "u16", "u16", 128, False, 0, "none", "", 64, 0, "none", False),
    AtomKind.FP32: ("FP32", 32, "u32", "u32", 256, False, 0, "none", "", 64, 0, "none", False),
    AtomKind.ZERO: ("ZERO", 0, "zero", "u8", 0, False, 0, "none", "", 64, 0, "none", False),
    AtomKind.STREAM_LUT_I8: ("LUT_I8", 2, "packed_b2", "u8", 16, False, 0, "none", "", 64, 0, "row_f32", True),
}


def _match_trait_walsh_row(rad_sign_mask: int) -> tuple[bool, int, bool]:
    from .codec_algebra import recover_walsh_row64

    r = recover_walsh_row64((int(rad_sign_mask) & _MASK64) ^ _RAD_BASE_MASK64)
    return (True, r, False) if r is not None else (False, 0, False)


def _expr_is_adjoint(expr: CodecExpr) -> bool:
    if isinstance(expr, (CodecAtom, StreamLutCode)):
        return bool(expr.is_adjoint)
    if isinstance(expr, DiagonalGauge):
        return _expr_is_adjoint(expr.inner)
    if isinstance(expr, OrthoWrap):
        return bool(expr.is_transposed) or _expr_is_adjoint(expr.inner)
    if isinstance(expr, BlockSplitSum):
        return bool(expr.is_adjoint) or any(_expr_is_adjoint(s.codec) for s in expr.strata)
    if isinstance(expr, WireCodecExpr):
        return bool(expr.is_adjoint) or _expr_is_adjoint(expr.payload)
    for cls, f1, f2 in ((SparseOutlierSplit, "bulk", "outlier"), (SubspaceSplitSum, "subspace", "complement"), (ResidualCode, "base", "residual"), (RecurrentCarryCodec, "base", "carry"), (KVCacheCodec, "hot", "cold")):
        if isinstance(expr, cls):
            return bool(getattr(expr, "is_adjoint", False)) or _expr_is_adjoint(getattr(expr, f1)) or _expr_is_adjoint(getattr(expr, f2))
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def _contains_stream_lut(expr: CodecExpr) -> bool:
    return isinstance(expr, StreamLutCode) or (isinstance(expr, (OrthoWrap, DiagonalGauge)) and _contains_stream_lut(expr.inner)) or (isinstance(expr, WireCodecExpr) and _contains_stream_lut(expr.payload))


class _LowerBuilder:
    def __init__(self, *, direction: Literal["decode", "encode"], skip_fwht: bool) -> None:
        self.direction, self.skip_fwht = direction, bool(skip_fwht)
        self.ops: list[CodecMicroOp] = []
        self.inputs: list[BufferSpec] = []
        self.outputs: list[BufferSpec] = []
        self._in_names: set[str] = set()
        self._out_names: set[str] = set()
        self._idx = self.fc_sparse_outlier = 0
        self.metal4_kernel: str = ""
        self.metal4_helpers: list[str] = []
        self.fc_lut_bits: int | None = None

    def next_ssa(self, tag: str) -> str:
        name = f"v{self._idx}_{tag}"
        self._idx += 1
        return name

    def add_input(self, spec: BufferSpec) -> None:
        if self.direction == "encode" and spec.name in self._out_names:
            return
        if spec.name not in self._in_names:
            self._in_names.add(spec.name)
            self.inputs.append(spec)

    def add_output(self, spec: BufferSpec) -> None:
        if spec.name not in self._out_names:
            self._out_names.add(spec.name)
            self.outputs.append(spec)

    def _emit_ortho(self, expr: OrthoWrap, src: str, *, is_encode: bool) -> str:
        basis = expr.basis
        if basis == IDENTITY_BASIS or basis.kind == OrthoKind.NONE or (self.skip_fwht and basis.is_hadamard):
            return src
        out = self.next_ssa("ortho")
        if basis.kind == OrthoKind.PLAIN_FWHT:
            self.ops.append(OrthoTransformOp(out, src, "fwht64" if is_encode else "ifwht64", basis.block_size, is_transposed=False, is_self_adjoint=True))
        elif basis.kind == OrthoKind.RADEMACHER_FWHT:
            mask = int(basis.rad_sign_mask) & _MASK64
            matched, wrow, neg = _match_trait_walsh_row(mask)
            self.ops.append(OrthoTransformOp(out, src, "rad_fwht64" if is_encode else "rad_ifwht64", basis.block_size, mask, wrow, matched, neg, is_encode, not is_encode, bool(expr.is_transposed), True))
        else:
            self.ops.append(OrthoTransformOp(out, src, basis.kind.value, basis.block_size, is_transposed=bool(expr.is_transposed) if is_encode else (not bool(expr.is_transposed)), is_self_adjoint=False))
        return out

    def _emit_stream_lut_scale(self, expr: StreamLutCode, src: str, pfx: str) -> str:
        if expr.scale_fmt == ScaleFmt.PER_ROW_FP32:
            rb, out = f"{pfx}rscale", self.next_ssa("sc")
            self.add_input(BufferSpec(rb, "f32", "row_scale", 4))
            self.ops.append(ScaleApplyOp(out, src, None, "none", expr.block_size, rb, "row_f32"))
            return out
        if expr.scale_fmt == ScaleFmt.BLK64_FP16:
            sb, out = f"{pfx}scale", self.next_ssa("sc")
            self.add_input(BufferSpec(sb, "f16", "scale", 2))
            self.ops.append(ScaleApplyOp(out, src, sb, "fp16", expr.block_size))
            return out
        return src

    def _lower_stream_lut_decode(self, expr: StreamLutCode, pfx: str, *, apply_scale: bool = True) -> str:
        b = int(expr.bits_per_index)
        pk, dt, bb = _BITS_TO_PACKING[b], ("u32" if b == 6 else "u8"), (64 * b) // 8
        is_i8 = expr.codebook_codomain == "int8"
        cd: Literal["f32", "i8"] = "i8" if is_i8 else "f32"
        self.metal4_kernel, self.fc_lut_bits = getattr(expr, "metal4_kernel_name", f"stream_lut_{b}b"), b
        for h in getattr(expr, "metal4_helper_names", ()):
            if h and h not in self.metal4_helpers:
                self.metal4_helpers.append(h)
        if expr.entropy_wrap in ("mealy_rans", "rans"):
            ent = expr.entropy_wrap
            wb, sb, cb, lb = f"{pfx}rans_words", f"{pfx}rans_states", f"{pfx}rans_counts", f"{pfx}rans_lut"
            for sp in (BufferSpec(wb, "u16", "payload", 64), BufferSpec(sb, "u32", "rans_state", 128), BufferSpec(cb, "u16", "rans_count", 64), BufferSpec(lb, "u32", "rans_lut", 8192 if ent == "mealy_rans" else 4096)):
                self.add_input(sp)
            rv, cur = self.next_ssa("rans_bits"), self.next_ssa("rans")
            self.ops.append(LoadBitsOp(rv, wb, 16, ent, expr.block_size, signed=False, stratum=pfx.rstrip("_")))
            self.ops.append(DequantAtomOp(cur, rv, "MEALY_RANS_I8" if ent == "mealy_rans" else "RANS_I8", lb, 0, 1024, cd, entropy_wrap=ent, rans_words_buf=wb, rans_lut_buf=lb, rans_state_buf=sb, rans_count_buf=cb))
        else:
            svals: list[str] = []
            for st in range(expr.stages):
                spfx = f"{pfx}s{st}_" if expr.stages > 1 else pfx
                dn, ln = f"{spfx}data", f"{spfx}lut"
                self.add_input(BufferSpec(dn, dt, "payload", bb))
                self.add_input(BufferSpec(ln, "i8" if is_i8 else "f32", "lut", expr.lut_entries * (1 if is_i8 else 4)))
                rv, dv = self.next_ssa(f"bits_s{st}" if expr.stages > 1 else "bits"), self.next_ssa(f"deq_s{st}" if expr.stages > 1 else "deq")
                self.ops.append(LoadBitsOp(rv, dn, b, pk, expr.block_size, signed=False, stratum=spfx.rstrip("_")))
                self.ops.append(DequantAtomOp(dv, rv, "LUT_I8" if is_i8 else "LUT16", ln, 0, expr.lut_entries, cd, expr.stages))
                svals.append(dv)
            cur = self.next_ssa("rvq") if expr.stages > 1 else svals[0]
            if expr.stages > 1:
                self.ops.append(CombineStrataOp(cur, tuple(svals), "add", kind="dual_rvq" if expr.stages == 2 else "rvq", saturate_i8=is_i8))
        if expr.lattice_coset in ("e8", "d8", "d4"):
            lat, cb, lv = expr.lattice_coset, f"{pfx}coset", self.next_ssa(f"lat_{expr.lattice_coset}")
            self.add_input(BufferSpec(cb, "u8", "coset", 8 if lat in ("e8", "d8") else 16))
            self.ops.append(DequantAtomOp(lv, cur, "LATTICE_E8_I8" if lat in ("e8", "d8") else "LATTICE_D4_I8", None, 0, 0, cd, lattice_coset=lat, coset_buf=cb))
            cur = lv
        return self._emit_stream_lut_scale(expr, cur, pfx) if apply_scale else cur

    def lower_decode(self, expr: CodecExpr, pfx: str = "") -> str:
        if isinstance(expr, StreamLutCode):
            return self._lower_stream_lut_decode(expr, pfx, apply_scale=True)
        if isinstance(expr, CodecAtom):
            if expr.kind == AtomKind.ZERO:
                self.metal4_kernel = self.metal4_kernel or "mg_wcodec_stream_lut_i8_nax_64"
                self.fc_lut_bits = 0 if self.fc_lut_bits is None else self.fc_lut_bits
                rv, dv = self.next_ssa("zero_bits"), self.next_ssa("zero")
                self.ops.extend([LoadBitsOp(rv, "", 0, "zero", 64, signed=False, stratum=pfx.rstrip("_")), DequantAtomOp(dv, rv, "ZERO", None, 0, 0, "i8")])
                return dv
            ak, bw, pk, dt, bb, sg, bias, sf, sdt, sbs, sbb, gm, nlut = _ATOM_SPEC[expr.kind]
            dn, rv, dv = f"{pfx}data", self.next_ssa("bits"), self.next_ssa("deq")
            self.add_input(BufferSpec(dn, dt, "payload", bb))
            lb = f"{pfx}lut" if nlut else None
            if lb:
                self.add_input(BufferSpec(lb, "f32", "lut", 64))
            self.ops.extend([LoadBitsOp(rv, dn, bw, pk, 64, signed=sg, stratum=pfx.rstrip("_")), DequantAtomOp(dv, rv, ak, lb, bias)])
            cur = dv
            if sf != "none" or gm != "none":
                sb, gb, sv = (f"{pfx}scale" if sf != "none" else None), (f"{pfx}gscale" if gm != "none" else None), self.next_ssa("sc")
                if sb:
                    self.add_input(BufferSpec(sb, sdt, "scale", sbb))
                if gb:
                    self.add_input(BufferSpec(gb, "f32", "global_scale", 4))
                self.ops.append(ScaleApplyOp(sv, cur, sb, sf, sbs, gb, gm))
                cur = sv
            return cur
        if isinstance(expr, OrthoWrap):
            return self._emit_ortho(expr, self.lower_decode(expr.inner, pfx), is_encode=False)
        if isinstance(expr, DiagonalGauge):
            inner, db, ov = self.lower_decode(expr.inner, pfx), f"{pfx}diag", self.next_ssa("diag")
            self.add_input(BufferSpec(db, "f32", "diag", 256))
            self.ops.append(DiagonalGaugeOp(ov, inner, db, True, float(expr.alpha), bool(expr.folded_into_norm)))
            return ov
        if isinstance(expr, BlockSplitSum):
            active = [s for s in expr.strata if s.width > 0]
            if not active:
                raise ValueError("BlockSplitSum has no active strata with width > 0")
            if len(active) == 1:
                return self.lower_decode(active[0].codec, pfx)
            vals = tuple(self.lower_decode(s.codec, f"{pfx}s{i}_") for i, s in enumerate(active))
            ranges, pos = [], 0
            for s in active:
                ranges.append((pos, pos + int(s.width)))
                pos += int(s.width)
            ov = self.next_ssa("bsplit")
            self.ops.append(CombineStrataOp(ov, vals, "add", tuple(ranges), kind="block_split"))
            return ov
        if isinstance(expr, SubspaceSplitSum):
            ov = self.next_ssa("subspace")
            self.ops.append(CombineStrataOp(ov, (self.lower_decode(expr.subspace, f"{pfx}sub_"), self.lower_decode(expr.complement, f"{pfx}comp_")), "add", kind="subspace_split"))
            return ov
        if isinstance(expr, ResidualCode):
            vb, vr, sv = self.lower_decode(expr.base, f"{pfx}base_"), self.lower_decode(expr.residual, f"{pfx}res_"), self.next_ssa("resadd")
            rsb = f"{pfx}res_scale" if expr.rank_r > 0 else None
            if rsb:
                self.add_input(BufferSpec(rsb, "f32", "global_scale", 4))
            self.ops.append(CombineStrataOp(sv, (vb, vr), "fma" if rsb else "add", kind="residual", residual_rank=int(expr.rank_r), residual_scale_buf=rsb))
            if expr.mmse_gauge:
                gb, ov = f"{pfx}mmse_gain", self.next_ssa("mmse")
                self.add_input(BufferSpec(gb, "f32", "global_scale", 4))
                self.ops.append(ScaleApplyOp(ov, sv, None, "none", 64, gb, "global_f32"))
                return ov
            return sv
        if isinstance(expr, SparseOutlierSplit):
            k_out = int(expr.k_outliers)
            if k_out > 0:
                if isinstance(expr.outlier, CodecAtom) and expr.outlier.kind == AtomKind.INT8 and (isinstance(expr.bulk, StreamLutCode) or _contains_stream_lut(expr.bulk)):
                    vb = self._lower_stream_lut_decode(expr.bulk, f"{pfx}bulk_", apply_scale=False) if isinstance(expr.bulk, StreamLutCode) else self.lower_decode(expr.bulk, f"{pfx}bulk_")
                    ib, valb, sv = f"{pfx}sp_idx", f"{pfx}sp_val", self.next_ssa("sparse")
                    self.add_input(BufferSpec(ib, "u8", "sparse_idx", k_out))
                    self.add_input(BufferSpec(valb, "i8", "sparse_val", k_out))
                    self.fc_sparse_outlier = k_out
                    if "mg_wcodec_sparse_outlier_dot_i8" not in self.metal4_helpers:
                        self.metal4_helpers.append("mg_wcodec_sparse_outlier_dot_i8")
                    self.ops.append(CombineStrataOp(sv, (vb,), "add", kind="sparse_outlier", sparse_k=k_out, sparse_idx_buf=ib, sparse_val_buf=valb, sparse_val_dtype="i8", sparse_i8_codomain=True, saturate_i8=True))
                    return self._emit_stream_lut_scale(expr.bulk, sv, f"{pfx}bulk_") if isinstance(expr.bulk, StreamLutCode) else sv
                vb = self.lower_decode(expr.bulk, f"{pfx}bulk_")
                ib, valb, sv = f"{pfx}sp_idx", f"{pfx}sp_val", self.next_ssa("sparse")
                out_atom = expr.outlier.kind if isinstance(expr.outlier, CodecAtom) else AtomKind.BF16
                sv_dt, sv_eb = ("f32", 4) if out_atom == AtomKind.FP32 else (("u8", 1) if out_atom == AtomKind.FP8_E4M3 else (("i8", 1) if out_atom == AtomKind.INT8 else ("bf16", 2)))
                self.add_input(BufferSpec(ib, "u8", "sparse_idx", k_out))
                self.add_input(BufferSpec(valb, sv_dt, "sparse_val", k_out * sv_eb))
                self.fc_sparse_outlier = max(self.fc_sparse_outlier, k_out)
                self.ops.append(CombineStrataOp(sv, (vb,), "add", kind="sparse_outlier", sparse_k=k_out, sparse_idx_buf=ib, sparse_val_buf=valb, sparse_val_dtype="fp8" if out_atom == AtomKind.FP8_E4M3 else sv_dt))
                return sv
            ov = self.next_ssa("sparse")
            self.ops.append(CombineStrataOp(ov, (self.lower_decode(expr.bulk, f"{pfx}bulk_"), self.lower_decode(expr.outlier, f"{pfx}out_")), "add", kind="sparse_outlier", sparse_k=0))
            return ov
        if isinstance(expr, RecurrentCarryCodec):
            ov = self.next_ssa("carry")
            self.ops.append(CombineStrataOp(ov, (self.lower_decode(expr.base, f"{pfx}base_"), self.lower_decode(expr.carry, f"{pfx}carry_")), "add", kind="recurrent_carry"))
            return ov
        if isinstance(expr, KVCacheCodec):
            vh, vc, sn, ov = self.lower_decode(expr.hot, f"{pfx}hot_"), self.lower_decode(expr.cold, f"{pfx}cold_"), f"{pfx}is_hot", self.next_ssa("kv")
            self.add_input(BufferSpec(sn, "u32_scalar", "selector", 0, is_scalar=True))
            self.ops.append(CombineStrataOp(ov, (vh, vc), "select", selector=sn, kind="kv_cache"))
            return ov
        if isinstance(expr, WireCodecExpr):
            return self.lower_decode(expr.payload, pfx)
        raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

    def lower_encode(self, expr: CodecExpr, src: str, pfx: str = "") -> str:
        if isinstance(expr, WireCodecExpr):
            return self.lower_encode(expr.payload, src, pfx)
        if isinstance(expr, DiagonalGauge):
            db, gv = f"{pfx}diag", self.next_ssa("diag")
            self.add_input(BufferSpec(db, "f32", "diag", 256))
            self.ops.append(DiagonalGaugeOp(gv, src, db, False, float(expr.alpha), bool(expr.folded_into_norm)))
            return self.lower_encode(expr.inner, gv, pfx)
        if isinstance(expr, OrthoWrap):
            return self.lower_encode(expr.inner, self._emit_ortho(expr, src, is_encode=True), pfx)
        if isinstance(expr, StreamLutCode):
            b = int(expr.bits_per_index)
            pk, dt, bb = _BITS_TO_PACKING[b], ("u32" if b == 6 else "u8"), (64 * b) // 8
            pfxs = [f"{pfx}s{st}_" for st in range(expr.stages)] if expr.stages > 1 else [pfx]
            qo = src
            for spfx in pfxs:
                ob = f"{spfx}data"
                self.add_output(BufferSpec(ob, dt, "output", bb, read_only=False))
                sb = f"{pfx}scale" if (expr.scale_fmt == ScaleFmt.BLK64_FP16 and spfx == pfxs[-1]) else None
                if sb:
                    self.add_output(BufferSpec(sb, "f16", "scale", 2, read_only=False))
                qo = self.next_ssa("qenc")
                self.ops.append(QuantEncodeOp(qo, src, ob, sb, "LUT_I8" if expr.codebook_codomain == "int8" else "LUT16", "fp16" if sb else "none", b, pk, expr.block_size))
            return qo
        if isinstance(expr, CodecAtom):
            if expr.kind == AtomKind.ZERO:
                return src
            ak, bw, pk, dt, bb, _sg, _bias, sf, sdt, sbs, sbb, gm, _nlut = _ATOM_SPEC[expr.kind]
            ob, sb, gb, qo = f"{pfx}data", (f"{pfx}scale" if sf != "none" else None), (f"{pfx}gscale" if gm != "none" else None), self.next_ssa("qenc")
            self.add_output(BufferSpec(ob, dt, "output", bb, read_only=False))
            if sb:
                self.add_output(BufferSpec(sb, sdt, "scale", sbb, read_only=False))
            if gb:
                self.add_output(BufferSpec(gb, "f32", "global_scale", 4, read_only=False))
            self.ops.append(QuantEncodeOp(qo, src, ob, sb, ak, sf, bw, pk, sbs, gb, gm))
            return qo
        if isinstance(expr, BlockSplitSum):
            active = [s for s in expr.strata if s.width > 0]
            if not active:
                raise ValueError("BlockSplitSum has no active strata with width > 0")
            if len(active) == 1:
                return self.lower_encode(active[0].codec, src, pfx)
            pos, last = 0, src
            for i, s in enumerate(active):
                sl = self.next_ssa(f"slice_s{i}")
                self.ops.append(SliceStratumOp(sl, src, pos, int(s.width)))
                last = self.lower_encode(s.codec, sl, f"{pfx}s{i}_")
                pos += int(s.width)
            return last
        if isinstance(expr, ResidualCode):
            self.lower_encode(expr.base, src, f"{pfx}base_")
            base_hat = self.lower_decode(expr.base, f"{pfx}base_")
            rem = self.next_ssa("rem")
            self.ops.append(ResidualSubOp(rem, src, base_hat))
            return self.lower_encode(expr.residual, rem, f"{pfx}res_")
        if isinstance(expr, RecurrentCarryCodec):
            self.lower_encode(expr.base, src, f"{pfx}base_")
            base_hat = self.lower_decode(expr.base, f"{pfx}base_")
            xi = self.next_ssa("carry_err")
            self.ops.append(ResidualSubOp(xi, src, base_hat))
            return self.lower_encode(expr.carry, xi, f"{pfx}carry_")
        for cls, fa, fb, pa, pb in ((SubspaceSplitSum, "subspace", "complement", "sub_", "comp_"), (SparseOutlierSplit, "bulk", "outlier", "bulk_", "out_"), (KVCacheCodec, "hot", "cold", "hot_", "cold_")):
            if isinstance(expr, cls):
                self.lower_encode(getattr(expr, fa), src, f"{pfx}{pa}")
                return self.lower_encode(getattr(expr, fb), src, f"{pfx}{pb}")
        raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def lower_codec_expr(expr: CodecExpr, *, direction: str = "decode", skip_fwht: bool = False) -> CodecMicroProgram:
    if direction not in ("decode", "encode"):
        raise ValueError(f"direction must be 'decode' or 'encode', got {direction!r}")
    dir_lit: Literal["decode", "encode"] = "decode" if direction == "decode" else "encode"
    b = _LowerBuilder(direction=dir_lit, skip_fwht=skip_fwht)
    res = b.lower_decode(expr) if dir_lit == "decode" else b.lower_encode(expr, "in_pair")
    outputs = (BufferSpec("out_pair", "f32", "output", 256, read_only=False),) if dir_lit == "decode" else tuple(b.outputs)
    return CodecMicroProgram(tuple(b.ops), tuple(b.inputs), outputs, res, dir_lit, expr, effective_bpe(expr), _expr_is_adjoint(expr), bool(skip_fwht), 64, b.metal4_kernel, tuple(b.metal4_helpers), b.fc_lut_bits, b.fc_sparse_outlier)


# ---------------------------------------------------------------------------
# 3. Backend Visitor A: Apple AIR64 LLVM SSA (f32 + i8 unified)
# ---------------------------------------------------------------------------

def _air_e4m3(u: str, out: str, p: str) -> str:
    return (
        f"  %{p}_s = shl i32 {u}, 24\n  %{p}_sgn = and i32 %{p}_s, -2147483648\n"
        f"  %{p}_e0 = lshr i32 {u}, 3\n  %{p}_e = and i32 %{p}_e0, 15\n  %{p}_m = and i32 {u}, 7\n"
        f"  %{p}_ez = icmp eq i32 %{p}_e, 0\n  %{p}_en = add i32 %{p}_e, 120\n"
        f"  %{p}_ns = shl i32 %{p}_en, 23\n  %{p}_ms = shl i32 %{p}_m, 20\n  %{p}_nb = or i32 %{p}_ns, %{p}_ms\n"
        f"  %{p}_mf = sitofp i32 %{p}_m to float\n  %{p}_sub = fmul fast float %{p}_mf, 0x3F60000000000000\n"
        f"  %{p}_si = bitcast float %{p}_sub to i32\n  %{p}_mag = select i1 %{p}_ez, i32 %{p}_si, i32 %{p}_nb\n"
        f"  %{p}_all = or i32 %{p}_sgn, %{p}_mag\n  {out} = bitcast i32 %{p}_all to float"
    )


def _air_e2m1(u: str, out: str, p: str) -> str:
    return (
        f"  %{p}_mag = and i32 {u}, 7\n  %{p}_neg = and i32 {u}, 8\n  %{p}_in = icmp ne i32 %{p}_neg, 0\n"
        f"  %{p}_sh = shl i32 %{p}_mag, 2\n  %{p}_enc = lshr i32 {0xC8643210}, %{p}_sh\n  %{p}_h = and i32 %{p}_enc, 15\n"
        f"  %{p}_hf = sitofp i32 %{p}_h to float\n  %{p}_v = fmul fast float %{p}_hf, 5.000000e-01\n"
        f"  %{p}_nv = fneg float %{p}_v\n  {out} = select i1 %{p}_in, float %{p}_nv, float %{p}_v"
    )


class CodecAirVisitor:
    """Table-driven AIR64 LLVM SSA emitter supporting ``f32`` and ``i8`` codomains."""

    def __init__(
        self,
        codomain: Literal["f32", "i8"] = "f32",
        tg_lut_bufs: Mapping[str, str] | None = None,
        *,
        defer_row_scale: bool = False,
    ) -> None:
        self.codomain = codomain
        self.tg_lut_bufs: dict[str, str] = dict(tg_lut_bufs) if tg_lut_bufs else {}
        self.defer_row_scale = bool(defer_row_scale)

    @staticmethod
    def _add_i8(lhs: str, rhs: str, dst: str, tag: str, *, saturate: bool) -> str:
        if not saturate:
            return f"  {dst} = add i8 {lhs}, {rhs}"
        return (
            f"  %{tag}_x = sext i8 {lhs} to i32\n"
            f"  %{tag}_y = sext i8 {rhs} to i32\n"
            f"  %{tag}_s = add nsw i32 %{tag}_x, %{tag}_y\n"
            f"  %{tag}_lo = icmp slt i32 %{tag}_s, -128\n"
            f"  %{tag}_c0 = select i1 %{tag}_lo, i32 -128, i32 %{tag}_s\n"
            f"  %{tag}_hi = icmp sgt i32 %{tag}_c0, 127\n"
            f"  %{tag}_c1 = select i1 %{tag}_hi, i32 127, i32 %{tag}_c0\n"
            f"  {dst} = trunc i32 %{tag}_c1 to i8"
        )

    def emit(self, prog: CodecMicroProgram, prefix: str = "c") -> str:
        if self.codomain == "i8" and prog.direction != "decode":
            raise ValueError("emit_codec_air_ssa_i8 requires direction='decode'")
        p = prefix
        out: list[str] = [
            f"  ; CodecMicroProgram ({prog.direction}, codomain={self.codomain}, bpe={prog.effective_bpe:.3f}, kernel={prog.metal4_kernel or 'generic'})",
            f"  %{p}_lane64 = zext i32 %lane to i64\n  %{p}_lane2 = shl nuw i32 %lane, 1\n  %{p}_lane2_1 = or i32 %{p}_lane2, 1\n  %{p}_lane2_64 = zext i32 %{p}_lane2 to i64\n  %{p}_lane2_1_64 = zext i32 %{p}_lane2_1 to i64",
        ]
        ssa: dict[str, tuple[str, str]] = {"in_pair": ("%in_pair_a", "%in_pair_b")} if prog.direction == "encode" else {}
        for op in prog.ops:
            q = f"{p}_{op.out}"
            if isinstance(op, LoadBitsOp):
                ssa[op.out] = self._load(op, p, q, out)
            elif isinstance(op, DequantAtomOp):
                ssa[op.out] = self._deq(op, ssa[op.src], p, q, out)
            elif isinstance(op, ScaleApplyOp):
                ssa[op.out] = self._scale(op, ssa[op.src], q, out)
            elif isinstance(op, DiagonalGaugeOp):
                ssa[op.out] = self._diag(op, ssa[op.src], p, q, out)
            elif isinstance(op, OrthoTransformOp):
                ssa[op.out] = self._ortho(op, ssa[op.src], p, q, out)
            elif isinstance(op, CombineStrataOp):
                ssa[op.out] = self._combine(op, [ssa[s] for s in op.sources], p, q, out)
            elif isinstance(op, QuantEncodeOp):
                if self.codomain == "i8":
                    raise NotImplementedError("QuantEncodeOp is unsupported in CodecAirVisitor(codomain='i8')")
                ssa[op.out] = self._qenc(op, ssa[op.src], p, q, out)
            elif isinstance(op, ResidualSubOp):
                if self.codomain == "i8":
                    raise NotImplementedError("ResidualSubOp is unsupported in CodecAirVisitor(codomain='i8')")
                la, lb = ssa[op.lhs]
                ra, rb = ssa[op.rhs]
                out.append(f"  %{q}_a = fsub fast float {la}, {ra}\n  %{q}_b = fsub fast float {lb}, {rb}")
                ssa[op.dst] = (f"%{q}_a", f"%{q}_b")
            elif isinstance(op, SliceStratumOp):
                if self.codomain == "i8":
                    raise NotImplementedError("SliceStratumOp is unsupported in CodecAirVisitor(codomain='i8')")
                sa, sb = ssa[op.src]
                lo, hi = int(op.col_start), int(op.col_start) + int(op.col_width)
                out.append(
                    f"  %{q}_age = icmp uge i32 %{p}_lane2, {lo}\n  %{q}_alt = icmp ult i32 %{p}_lane2, {hi}\n  %{q}_ain = and i1 %{q}_age, %{q}_alt\n  %{q}_a = select i1 %{q}_ain, float {sa}, float 0.000000e+00\n"
                    f"  %{q}_bge = icmp uge i32 %{p}_lane2_1, {lo}\n  %{q}_blt = icmp ult i32 %{p}_lane2_1, {hi}\n  %{q}_bin = and i1 %{q}_bge, %{q}_blt\n  %{q}_b = select i1 %{q}_bin, float {sb}, float 0.000000e+00"
                )
                ssa[op.dst] = (f"%{q}_a", f"%{q}_b")
        if self.codomain == "i8":
            ra, rb = ssa.get(prog.result_ssa, ("0", "0"))
            out.append(f"  %{p}_out_i8a = add i8 {ra}, 0\n  %{p}_out_i8b = add i8 {rb}, 0")
        elif prog.direction == "decode":
            ra, rb = ssa.get(prog.result_ssa, ("0.000000e+00", "0.000000e+00"))
            out.append(f"  %{p}_out_a = fadd fast float {ra}, 0.000000e+00\n  %{p}_out_b = fadd fast float {rb}, 0.000000e+00")
        return "\n".join(out) + "\n"

    def _load(self, op: LoadBitsOp, p: str, q: str, out: list[str]) -> tuple[str, str]:
        va, vb, pk = f"%{q}_a", f"%{q}_b", op.packing
        if pk in ("zero", "rans", "mealy_rans"):
            out.append(f"  {va} = add i32 0, 0\n  {vb} = add i32 0, 0")
        elif pk in ("packed_b1", "packed_b2"):
            sb, lm, sm, bw, vm = (2, 3, 1, 1, 1) if pk == "packed_b1" else (1, 1, 2, 2, 3)
            out.append(f"  %{q}_by = lshr i32 %lane, {sb}\n  %{q}_by64 = zext i32 %{q}_by to i64\n  %{q}_p = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{q}_by64\n  %{q}_byte = load i8, i8 addrspace(1)* %{q}_p, align 1\n  %{q}_u = zext i8 %{q}_byte to i32\n  %{q}_m = and i32 %lane, {lm}\n  %{q}_s0 = shl i32 %{q}_m, {sm}\n  %{q}_s1 = add nuw i32 %{q}_s0, {bw}\n  %{q}_r0 = lshr i32 %{q}_u, %{q}_s0\n  %{q}_r1 = lshr i32 %{q}_u, %{q}_s1\n  {va} = and i32 %{q}_r0, {vm}\n  {vb} = and i32 %{q}_r1, {vm}")
        elif pk == "packed_b3":
            out.append(f"  %{q}_bt = mul nuw i32 %lane, 6\n  %{q}_by = lshr i32 %{q}_bt, 3\n  %{q}_s0 = and i32 %{q}_bt, 7\n  %{q}_s1 = add nuw i32 %{q}_s0, 3\n  %{q}_b64 = zext i32 %{q}_by to i64\n  %{q}_b1 = add nuw i64 %{q}_b64, 1\n  %{q}_p0 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{q}_b64\n  %{q}_p1 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{q}_b1\n  %{q}_u0 = zext i8 (load i8, i8 addrspace(1)* %{q}_p0) to i32\n  %{q}_r0 = load i8, i8 addrspace(1)* %{q}_p0, align 1\n  %{q}_r1 = load i8, i8 addrspace(1)* %{q}_p1, align 1\n  %{q}_z0 = zext i8 %{q}_r0 to i32\n  %{q}_z1 = zext i8 %{q}_r1 to i32\n  %{q}_z1s = shl i32 %{q}_z1, 8\n  %{q}_w = or i32 %{q}_z0, %{q}_z1s\n  %{q}_x0 = lshr i32 %{q}_w, %{q}_s0\n  %{q}_x1 = lshr i32 %{q}_w, %{q}_s1\n  {va} = and i32 %{q}_x0, 7\n  {vb} = and i32 %{q}_x1, 7".replace(f"  %{q}_u0 = zext i8 (load i8, i8 addrspace(1)* %{q}_p0) to i32\n", ""))
        elif pk == "nibble":
            out.append(f"  %{q}_p = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{p}_lane64\n  %{q}_byte = load i8, i8 addrspace(1)* %{q}_p, align 1\n  %{q}_u = zext i8 %{q}_byte to i32\n  {va} = and i32 %{q}_u, 15\n  %{q}_h = lshr i32 %{q}_u, 4\n  {vb} = and i32 %{q}_h, 15")
        elif pk == "packed6_3w8l":
            out.append(f"  %{q}_bt = mul nuw i32 %lane, 12\n  %{q}_w = lshr i32 %{q}_bt, 5\n  %{q}_sh = and i32 %{q}_bt, 31\n  %{q}_w64 = zext i32 %{q}_w to i64\n  %{q}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{q}_w64\n  %{q}_lo = load i32, i32 addrspace(1)* %{q}_p0, align 4\n  %{q}_ov = icmp ugt i32 %{q}_sh, 20\n  %{q}_w1 = add nuw i32 %{q}_w, 1\n  %{q}_w1s = select i1 %{q}_ov, i32 %{q}_w1, i32 %{q}_w\n  %{q}_w164 = zext i32 %{q}_w1s to i64\n  %{q}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{q}_w164\n  %{q}_hi = load i32, i32 addrspace(1)* %{q}_p1, align 4\n  %{q}_rs = lshr i32 %{q}_lo, %{q}_sh\n  %{q}_lsn = sub i32 32, %{q}_sh\n  %{q}_ls = shl i32 %{q}_hi, %{q}_lsn\n  %{q}_cb = or i32 %{q}_rs, %{q}_ls\n  %{q}_u12 = select i1 %{q}_ov, i32 %{q}_cb, i32 %{q}_rs\n  {va} = and i32 %{q}_u12, 63\n  %{q}_h6 = lshr i32 %{q}_u12, 6\n  {vb} = and i32 %{q}_h6, 63")
        else:
            ty, al = ("i8", 1) if pk == "byte" else (("i16", 2) if pk == "u16" else ("i32", 4))
            for i, v, ls in ((0, va, f"%{p}_lane2_64"), (1, vb, f"%{p}_lane2_1_64")):
                cvt = f"add i32 %{q}_r{i}, 0" if ty == "i32" else f"zext {ty} %{q}_r{i} to i32"
                out.append(f"  %{q}_p{i} = getelementptr inbounds {ty}, {ty} addrspace(1)* %{op.buf_name}, i64 {ls}\n  %{q}_r{i} = load {ty}, {ty} addrspace(1)* %{q}_p{i}, align {al}\n  {v} = {cvt}")
        return (va, vb)

    def _deq(self, op: DequantAtomOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        sa, sb, va, vb, ak = src[0], src[1], f"%{q}_a", f"%{q}_b", op.atom_kind
        if self.codomain == "i8":
            if ak == "ZERO":
                out.append(f"  {va} = add i8 0, 0\n  {vb} = add i8 0, 0")
            elif ak == "LUT_I8" and op.lut_buf:
                tg_ptr = self.tg_lut_bufs.get(op.lut_buf)
                as_str = "addrspace(3)" if tg_ptr else "addrspace(1)"
                ptr_sym = tg_ptr if tg_ptr else f"%{op.lut_buf}"
                for i, s, v in ((0, sa, va), (1, sb, vb)):
                    out.append(f"  %{q}_i{i} = zext i32 {s} to i64\n  %{q}_lp{i} = getelementptr inbounds i8, i8 {as_str}* {ptr_sym}, i64 %{q}_i{i}\n  {v} = load i8, i8 {as_str}* %{q}_lp{i}, align 1")
            elif ak in ("LATTICE_E8_I8", "LATTICE_D4_I8") and op.coset_buf:
                sh = 2 if ak == "LATTICE_E8_I8" else 1
                out.append(f"  %{q}_ci = lshr i32 %lane, {sh}\n  %{q}_ci64 = zext i32 %{q}_ci to i64\n  %{q}_cp = getelementptr inbounds i8, i8 addrspace(1)* %{op.coset_buf}, i64 %{q}_ci64\n  %{q}_cb = load i8, i8 addrspace(1)* %{q}_cp, align 1\n  %{q}_m = and i8 %{q}_cb, 1\n  {va} = xor i8 {sa}, %{q}_m\n  {vb} = xor i8 {sb}, %{q}_m")
            elif ak in ("RANS_I8", "MEALY_RANS_I8") and op.rans_lut_buf and op.rans_state_buf:
                out.append(f"  %{q}_sp = getelementptr inbounds i32, i32 addrspace(1)* %{op.rans_state_buf}, i64 %{p}_lane64\n  %{q}_st = load i32, i32 addrspace(1)* %{q}_sp, align 4\n  %{q}_sl = and i32 %{q}_st, 1023\n  %{q}_s64 = zext i32 %{q}_sl to i64\n  %{q}_lp = getelementptr inbounds i32, i32 addrspace(1)* %{op.rans_lut_buf}, i64 %{q}_s64\n  %{q}_en = load i32, i32 addrspace(1)* %{q}_lp, align 4\n  {va} = trunc i32 %{q}_en to i8\n  %{q}_e2 = lshr i32 %{q}_en, 8\n  {vb} = trunc i32 %{q}_e2 to i8")
            elif ak == "INT8":
                out.append(f"  {va} = trunc i32 {sa} to i8\n  {vb} = trunc i32 {sb} to i8")
            elif ak == "INT4":
                for i, s, v in ((0, sa, va), (1, sb, vb)):
                    out.append(f"  %{q}_s{i} = shl i32 {s}, 28\n  %{q}_x{i} = ashr i32 %{q}_s{i}, 28\n  {v} = trunc i32 %{q}_x{i} to i8")
            elif ak == "INT6":
                out.append(f"  %{q}_c0 = add i32 {sa}, {op.bias}\n  {va} = trunc i32 %{q}_c0 to i8\n  %{q}_c1 = add i32 {sb}, {op.bias}\n  {vb} = trunc i32 %{q}_c1 to i8")
            else:
                raise NotImplementedError(f"DequantAtomOp(atom_kind={ak!r}) cannot be lowered in CodecAirVisitor(codomain='i8')")
            return (va, vb)
        if ak == "ZERO":
            out.append(f"  {va} = fadd fast float 0.000000e+00, 0.000000e+00\n  {vb} = fadd fast float 0.000000e+00, 0.000000e+00")
        elif ak == "NVFP4":
            out.append(_air_e2m1(sa, va, f"{q}_a") + "\n" + _air_e2m1(sb, vb, f"{q}_b"))
        elif ak == "MXFP8":
            out.append(_air_e4m3(sa, va, f"{q}_a") + "\n" + _air_e4m3(sb, vb, f"{q}_b"))
        elif ak in ("INT8", "INT4"):
            sh = 24 if ak == "INT8" else 28
            for i, s, v in ((0, sa, va), (1, sb, vb)):
                out.append(f"  %{q}_s{i} = shl i32 {s}, {sh}\n  %{q}_x{i} = ashr i32 %{q}_s{i}, {sh}\n  {v} = sitofp i32 %{q}_x{i} to float")
        elif ak == "INT6":
            out.append(f"  %{q}_c0 = add i32 {sa}, {op.bias}\n  {va} = sitofp i32 %{q}_c0 to float\n  %{q}_c1 = add i32 {sb}, {op.bias}\n  {vb} = sitofp i32 %{q}_c1 to float")
        elif ak == "BF16":
            out.append(f"  %{q}_s0 = shl i32 {sa}, 16\n  {va} = bitcast i32 %{q}_s0 to float\n  %{q}_s1 = shl i32 {sb}, 16\n  {vb} = bitcast i32 %{q}_s1 to float")
        elif ak == "FP32":
            out.append(f"  {va} = bitcast i32 {sa} to float\n  {vb} = bitcast i32 {sb} to float")
        elif ak in ("LUT16", "LUT_I8") and op.lut_buf:
            tg_ptr = self.tg_lut_bufs.get(op.lut_buf)
            as_str = "addrspace(3)" if tg_ptr else "addrspace(1)"
            ptr_sym = tg_ptr if tg_ptr else f"%{op.lut_buf}"
            for i, s, v in ((0, sa, va), (1, sb, vb)):
                if ak == "LUT_I8":
                    out.append(f"  %{q}_i{i} = zext i32 {s} to i64\n  %{q}_lp{i} = getelementptr inbounds i8, i8 {as_str}* {ptr_sym}, i64 %{q}_i{i}\n  %{q}_lv{i} = load i8, i8 {as_str}* %{q}_lp{i}, align 1\n  {v} = sitofp i8 %{q}_lv{i} to float")
                else:
                    out.append(f"  %{q}_i{i} = zext i32 {s} to i64\n  %{q}_lp{i} = getelementptr inbounds float, float {as_str}* {ptr_sym}, i64 %{q}_i{i}\n  {v} = load float, float {as_str}* %{q}_lp{i}, align 4")
        else:
            out.append(f"  {va} = sitofp i32 {sa} to float\n  {vb} = sitofp i32 {sb} to float")
        return (va, vb)

    def _scale(self, op: ScaleApplyOp, src: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        if self.codomain == "i8":
            has_blk = bool(op.scale_buf and op.scale_fmt != "none")
            has_glob = bool(op.row_scale_buf and op.global_scale_mode != "none")
            if not has_blk and not has_glob:
                return src
            if self.defer_row_scale and not has_blk and op.global_scale_mode == "row_f32":
                out.append(f"  ; deferred epilogue row_f32 scale %{op.row_scale_buf}")
                return src
            raise NotImplementedError(
                f"ScaleApplyOp(scale_fmt={op.scale_fmt!r}, global_scale_mode={op.global_scale_mode!r}) "
                "cannot be lowered in CodecAirVisitor(codomain='i8'); lower in f32 codomain or "
                "pass defer_row_scale=True for epilogue-factored row_f32 scales"
            )
        sc = "1.000000e+00"
        if op.scale_buf and op.scale_fmt != "none":
            idx = "0"
            if op.block_size in (16, 32):
                out.append(f"  %{q}_si = lshr i32 %lane, {3 if op.block_size == 16 else 4}\n  %{q}_si64 = zext i32 %{q}_si to i64")
                idx = f"%{q}_si64"
            if op.scale_fmt == "fp16":
                out.append(f"  %{q}_sp = getelementptr inbounds half, half addrspace(1)* %{op.scale_buf}, i64 {idx}\n  %{q}_sh = load half, half addrspace(1)* %{q}_sp, align 2\n  %{q}_sf = fpext half %{q}_sh to float")
            elif op.scale_fmt == "e4m3":
                out.append(f"  %{q}_sp = getelementptr inbounds i8, i8 addrspace(1)* %{op.scale_buf}, i64 {idx}\n  %{q}_sb = load i8, i8 addrspace(1)* %{q}_sp, align 1\n  %{q}_su = zext i8 %{q}_sb to i32\n" + _air_e4m3(f"%{q}_su", f"%{q}_sf", f"{q}_sc"))
            elif op.scale_fmt == "e8m0":
                out.append(f"  %{q}_sp = getelementptr inbounds i8, i8 addrspace(1)* %{op.scale_buf}, i64 {idx}\n  %{q}_sb = load i8, i8 addrspace(1)* %{q}_sp, align 1\n  %{q}_su = zext i8 %{q}_sb to i32\n  %{q}_sl = shl i32 %{q}_su, 23\n  %{q}_sf = bitcast i32 %{q}_sl to float")
            else:
                out.append(f"  %{q}_sp = getelementptr inbounds float, float addrspace(1)* %{op.scale_buf}, i64 {idx}\n  %{q}_sf = load float, float addrspace(1)* %{q}_sp, align 4")
            sc = f"%{q}_sf"
        if op.row_scale_buf and op.global_scale_mode != "none":
            out.append(f"  %{q}_gs = load float, float addrspace(1)* %{op.row_scale_buf}, align 4")
            if sc != "1.000000e+00":
                out.append(f"  %{q}_tot = fmul fast float {sc}, %{q}_gs")
                sc = f"%{q}_tot"
            else:
                sc = f"%{q}_gs"
        if sc == "1.000000e+00":
            return src
        out.append(f"  %{q}_a = fmul fast float {src[0]}, {sc}\n  %{q}_b = fmul fast float {src[1]}, {sc}")
        return (f"%{q}_a", f"%{q}_b")

    def _diag(self, op: DiagonalGaugeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if op.folded_into_norm:
            return src
        if self.codomain == "i8":
            raise NotImplementedError(
                f"Unfolded DiagonalGaugeOp(diag_buf={op.diag_buf!r}) cannot be lowered in CodecAirVisitor(codomain='i8')"
            )
        op_s = "fdiv fast" if op.inverse else "fmul fast"
        for i, s, v, ls in ((0, src[0], f"%{q}_a", f"%{p}_lane2_64"), (1, src[1], f"%{q}_b", f"%{p}_lane2_1_64")):
            out.append(f"  %{q}_dp{i} = getelementptr inbounds float, float addrspace(1)* %{op.diag_buf}, i64 {ls}\n  %{q}_dv{i} = load float, float addrspace(1)* %{q}_dp{i}, align 4\n  {v} = {op_s} float {s}, %{q}_dv{i}")
        return (f"%{q}_a", f"%{q}_b")

    def _ortho(self, op: OrthoTransformOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if self.codomain == "i8":
            raise NotImplementedError(
                f"OrthoTransformOp(kind={op.kind!r}) cannot be lowered in CodecAirVisitor(codomain='i8'); "
                "elide matching Hadamard basis via skip_fwht=True or lower in f32 codomain"
            )
        if op.kind not in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
            raise NotImplementedError(f"Unsupported OrthoTransformOp(kind={op.kind!r}) in CodecAirVisitor")
        a, b = src
        def _rad(x: str, y: str, sp: str) -> tuple[str, str]:
            m = op.rad_sign_mask & _MASK64
            out.append(f"  %{sp}_ba = lshr i64 {m}, %{p}_lane2_64\n  %{sp}_na = trunc i64 %{sp}_ba to i1\n  %{sp}_fa = fneg float {x}\n  %{sp}_oa = select i1 %{sp}_na, float %{sp}_fa, float {x}\n  %{sp}_bb = lshr i64 {m}, %{p}_lane2_1_64\n  %{sp}_nb = trunc i64 %{sp}_bb to i1\n  %{sp}_fb = fneg float {y}\n  %{sp}_ob = select i1 %{sp}_nb, float %{sp}_fb, float {y}")
            return (f"%{sp}_oa", f"%{sp}_ob")
        if op.apply_pre_sign and op.rad_sign_mask:
            a, b = _rad(a, b, f"{q}_pre")
        out.append(f"  %{q}_s0a = fadd fast float {a}, {b}\n  %{q}_s0b = fsub fast float {a}, {b}")
        ca, cb = f"%{q}_s0a", f"%{q}_s0b"
        for i, mask in enumerate((1, 2, 4, 8, 16), start=1):
            out.append(f"  %{q}_pa{i} = call float @air.simd_shuffle_xor.f32(float {ca}, i16 {mask})\n  %{q}_pb{i} = call float @air.simd_shuffle_xor.f32(float {cb}, i16 {mask})\n  %{q}_bt{i} = and i32 %lane, {mask}\n  %{q}_hi{i} = icmp ne i32 %{q}_bt{i}, 0\n  %{q}_da{i} = fsub fast float %{q}_pa{i}, {ca}\n  %{q}_sa{i} = fadd fast float {ca}, %{q}_pa{i}\n  %{q}_db{i} = fsub fast float %{q}_pb{i}, {cb}\n  %{q}_sb{i} = fadd fast float {cb}, %{q}_pb{i}\n  %{q}_na{i} = select i1 %{q}_hi{i}, float %{q}_da{i}, float %{q}_sa{i}\n  %{q}_nb{i} = select i1 %{q}_hi{i}, float %{q}_db{i}, float %{q}_sb{i}")
            ca, cb = f"%{q}_na{i}", f"%{q}_nb{i}"
        out.append(f"  %{q}_oa = fmul fast float {ca}, 1.250000e-01\n  %{q}_ob = fmul fast float {cb}, 1.250000e-01")
        return _rad(f"%{q}_oa", f"%{q}_ob", f"{q}_post") if (op.apply_post_sign and op.rad_sign_mask) else (f"%{q}_oa", f"%{q}_ob")

    def _combine(self, op: CombineStrataOp, srcs: list[tuple[str, str]], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if not srcs:
            return ("0", "0") if self.codomain == "i8" else ("0.000000e+00", "0.000000e+00")
        if op.op == "select" and len(srcs) >= 2 and op.selector:
            ty = "i8" if self.codomain == "i8" else "float"
            out.append(f"  %{q}_sel = icmp ne i32 %{op.selector}, 0\n  %{q}_a = select i1 %{q}_sel, {ty} {srcs[0][0]}, {ty} {srcs[1][0]}\n  %{q}_b = select i1 %{q}_sel, {ty} {srcs[0][1]}, {ty} {srcs[1][1]}")
            return (f"%{q}_a", f"%{q}_b")
        if op.kind == "block_split" and op.stratum_ranges and len(op.stratum_ranges) == len(srcs):
            ty, z = ("i8", "0") if self.codomain == "i8" else ("float", "0.000000e+00")
            ca, cb = z, z
            for i, ((xa, xb), (lo, hi)) in enumerate(zip(srcs, op.stratum_ranges)):
                out.append(
                    f"  %{q}_r{i}_age = icmp uge i32 %{p}_lane2, {lo}\n  %{q}_r{i}_alt = icmp ult i32 %{p}_lane2, {hi}\n  %{q}_r{i}_ain = and i1 %{q}_r{i}_age, %{q}_r{i}_alt\n  %{q}_r{i}_a = select i1 %{q}_r{i}_ain, {ty} {xa}, {ty} {ca}\n"
                    f"  %{q}_r{i}_bge = icmp uge i32 %{p}_lane2_1, {lo}\n  %{q}_r{i}_blt = icmp ult i32 %{p}_lane2_1, {hi}\n  %{q}_r{i}_bin = and i1 %{q}_r{i}_bge, %{q}_r{i}_blt\n  %{q}_r{i}_b = select i1 %{q}_r{i}_bin, {ty} {xb}, {ty} {cb}"
                )
                ca, cb = f"%{q}_r{i}_a", f"%{q}_r{i}_b"
            return (ca, cb)
        if op.kind == "sparse_outlier" and op.sparse_k > 0 and op.sparse_idx_buf and op.sparse_val_buf:
            ca, cb = srcs[0]
            svdt = op.sparse_val_dtype
            for si in range(int(op.sparse_k)):
                out.append(
                    f"  %{q}_ip{si} = getelementptr inbounds i8, i8 addrspace(1)* %{op.sparse_idx_buf}, i64 {si}\n"
                    f"  %{q}_ib{si} = load i8, i8 addrspace(1)* %{q}_ip{si}, align 1\n"
                    f"  %{q}_iu{si} = zext i8 %{q}_ib{si} to i32"
                )
                if self.codomain == "i8":
                    out.append(
                        f"  %{q}_vp{si} = getelementptr inbounds i8, i8 addrspace(1)* %{op.sparse_val_buf}, i64 {si}\n"
                        f"  %{q}_vv{si} = load i8, i8 addrspace(1)* %{q}_vp{si}, align 1\n"
                        f"  %{q}_ma{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2\n"
                        f"  %{q}_mb{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2_1\n"
                        f"  %{q}_da{si} = select i1 %{q}_ma{si}, i8 %{q}_vv{si}, i8 0\n"
                        f"  %{q}_db{si} = select i1 %{q}_mb{si}, i8 %{q}_vv{si}, i8 0\n"
                        + self._add_i8(ca, f"%{q}_da{si}", f"%{q}_na{si}", f"{q}_sa{si}", saturate=bool(op.saturate_i8)) + "\n"
                        + self._add_i8(cb, f"%{q}_db{si}", f"%{q}_nb{si}", f"{q}_sb{si}", saturate=bool(op.saturate_i8))
                    )
                else:
                    if svdt == "f32":
                        out.append(f"  %{q}_vp{si} = getelementptr inbounds float, float addrspace(1)* %{op.sparse_val_buf}, i64 {si}\n  %{q}_vf{si} = load float, float addrspace(1)* %{q}_vp{si}, align 4")
                    elif svdt == "i8":
                        out.append(f"  %{q}_vp{si} = getelementptr inbounds i8, i8 addrspace(1)* %{op.sparse_val_buf}, i64 {si}\n  %{q}_vb{si} = load i8, i8 addrspace(1)* %{q}_vp{si}, align 1\n  %{q}_vf{si} = sitofp i8 %{q}_vb{si} to float")
                    elif svdt == "fp8":
                        out.append(f"  %{q}_vp{si} = getelementptr inbounds i8, i8 addrspace(1)* %{op.sparse_val_buf}, i64 {si}\n  %{q}_vb{si} = load i8, i8 addrspace(1)* %{q}_vp{si}, align 1\n  %{q}_vu{si} = zext i8 %{q}_vb{si} to i32\n" + _air_e4m3(f"%{q}_vu{si}", f"%{q}_vf{si}", f"{q}_fp8_{si}"))
                    else:
                        out.append(f"  %{q}_vp{si} = getelementptr inbounds i16, i16 addrspace(1)* %{op.sparse_val_buf}, i64 {si}\n  %{q}_vh{si} = load i16, i16 addrspace(1)* %{q}_vp{si}, align 2\n  %{q}_vz{si} = zext i16 %{q}_vh{si} to i32\n  %{q}_vs{si} = shl i32 %{q}_vz{si}, 16\n  %{q}_vf{si} = bitcast i32 %{q}_vs{si} to float")
                    out.append(
                        f"  %{q}_ma{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2\n"
                        f"  %{q}_mb{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2_1\n"
                        f"  %{q}_da{si} = select i1 %{q}_ma{si}, float %{q}_vf{si}, float 0.000000e+00\n"
                        f"  %{q}_db{si} = select i1 %{q}_mb{si}, float %{q}_vf{si}, float 0.000000e+00\n"
                        f"  %{q}_na{si} = fadd fast float {ca}, %{q}_da{si}\n"
                        f"  %{q}_nb{si} = fadd fast float {cb}, %{q}_db{si}"
                    )
                ca, cb = f"%{q}_na{si}", f"%{q}_nb{si}"
            return (ca, cb)
        if op.op == "fma":
            if self.codomain == "i8":
                raise NotImplementedError(
                    "CombineStrataOp(op='fma') with FP32 residual_scale_buf cannot be lowered in CodecAirVisitor(codomain='i8')"
                )
            if not op.residual_scale_buf or len(srcs) < 2:
                raise ValueError(
                    f"CombineStrataOp(op='fma') requires residual_scale_buf and >=2 sources, got buf={op.residual_scale_buf!r}, n_srcs={len(srcs)}"
                )
            out.append(
                f"  %{q}_rs = load float, float addrspace(1)* %{op.residual_scale_buf}, align 4\n"
                f"  %{q}_fa = fmul fast float {srcs[1][0]}, %{q}_rs\n"
                f"  %{q}_fb = fmul fast float {srcs[1][1]}, %{q}_rs\n"
                f"  %{q}_s1a = fadd fast float {srcs[0][0]}, %{q}_fa\n"
                f"  %{q}_s1b = fadd fast float {srcs[0][1]}, %{q}_fb"
            )
            ca, cb = f"%{q}_s1a", f"%{q}_s1b"
            for i, (xa, xb) in enumerate(srcs[2:], start=2):
                out.append(f"  %{q}_s{i}a = fadd fast float {ca}, {xa}\n  %{q}_s{i}b = fadd fast float {cb}, {xb}")
                ca, cb = f"%{q}_s{i}a", f"%{q}_s{i}b"
            return (ca, cb)
        if op.op != "add":
            raise NotImplementedError(f"Unsupported CombineStrataOp(op={op.op!r}) in CodecAirVisitor")
        ca, cb = srcs[0]
        for i, (xa, xb) in enumerate(srcs[1:], start=1):
            if self.codomain == "i8":
                out.append(
                    self._add_i8(ca, xa, f"%{q}_s{i}a", f"{q}_s{i}a", saturate=bool(op.saturate_i8)) + "\n"
                    + self._add_i8(cb, xb, f"%{q}_s{i}b", f"{q}_s{i}b", saturate=bool(op.saturate_i8))
                )
            else:
                out.append(f"  %{q}_s{i}a = fadd fast float {ca}, {xa}\n  %{q}_s{i}b = fadd fast float {cb}, {xb}")
            ca, cb = f"%{q}_s{i}a", f"%{q}_s{i}b"
        return (ca, cb)

    def _qenc(self, op: QuantEncodeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        for i, s, ls in ((0, src[0], f"%{p}_lane2_64"), (1, src[1], f"%{p}_lane2_1_64")):
            if op.packing == "u16":
                out.append(f"  %{q}_bc{i} = bitcast float {s} to i32\n  %{q}_hi{i} = lshr i32 %{q}_bc{i}, 16\n  %{q}_tr{i} = trunc i32 %{q}_hi{i} to i16\n  %{q}_p{i} = getelementptr inbounds i16, i16 addrspace(1)* %{op.out_buf}, i64 {ls}\n  store i16 %{q}_tr{i}, i16 addrspace(1)* %{q}_p{i}, align 2")
            elif op.packing == "u32":
                out.append(f"  %{q}_bc{i} = bitcast float {s} to i32\n  %{q}_p{i} = getelementptr inbounds i32, i32 addrspace(1)* %{op.out_buf}, i64 {ls}\n  store i32 %{q}_bc{i}, i32 addrspace(1)* %{q}_p{i}, align 4")
            else:
                out.append(f"  %{q}_q{i} = fptosi float {s} to i8\n  %{q}_p{i} = getelementptr inbounds i8, i8 addrspace(1)* %{op.out_buf}, i64 {ls}\n  store i8 %{q}_q{i}, i8 addrspace(1)* %{q}_p{i}, align 1")
        return src


# ---------------------------------------------------------------------------
# 4. Backend Visitor B: SM120 CUDA / Metal MSL / SM120 PTX Visitors
# ---------------------------------------------------------------------------

_C_DTYPE: dict[str, str] = {"u8": "uint8_t", "i8": "int8_t", "u16": "uint16_t", "u32": "uint32_t", "f16": "uint16_t", "bf16": "uint16_t", "f32": "float"}


class CodecCStyleVisitor:
    """Table-driven CUDA (``sm_120``) & Metal 4 MSL (``f32``/``i8``) visitor."""

    def __init__(self, lang: Literal["cuda", "msl"], codomain: Literal["f32", "i8"] = "f32") -> None:
        self.lang, self.codomain = lang, codomain

    def _param(self, s: BufferSpec) -> str:
        if s.is_scalar:
            return f"uint32_t {s.name}"
        base = "half" if (self.lang == "msl" and s.dtype == "f16") else _C_DTYPE[s.dtype]
        const = "const " if s.read_only else ""
        return f"device {const}{base}* {s.name}" if self.lang == "msl" else f"{const}{base}* __restrict__ {s.name}"

    def emit(self, prog: CodecMicroProgram, fn_name: str) -> str:
        is_i8, out_ty = self.codomain == "i8", ("int8_t" if self.codomain == "i8" else "float")
        params = (["float in_pair_a", "float in_pair_b"] if prog.direction == "encode" else []) + [self._param(s) for s in prog.inputs] + ([self._param(s) for s in prog.outputs] if prog.direction == "encode" else []) + ["uint32_t lane"]
        if prog.direction == "decode":
            ref = f"thread {out_ty}&" if self.lang == "msl" else f"{out_ty}&"
            params.extend([f"{ref} out_a", f"{ref} out_b"])
        qual = "__device__ __forceinline__ void" if self.lang == "cuda" else "static inline void"
        shfl = (lambda v, m: f"__shfl_xor_sync(0xFFFFFFFFu, {v}, {m})") if self.lang == "cuda" else (lambda v, m: f"simd_shuffle_xor({v}, {m})")
        f16_ld = (lambda b, ix: f"float({b}[{ix}])") if self.lang == "msl" else (lambda b, ix: f"__half2float(*reinterpret_cast<const __half*>(&{b}[{ix}]))")
        lines = [f"{qual} {fn_name}(\n    " + ",\n    ".join(params) + ") {"]
        if prog.direction == "encode":
            lines.append("    float in_pair_a_v = in_pair_a, in_pair_b_v = in_pair_b;")
        vmap: dict[str, tuple[str, str]] = {"in_pair": ("in_pair_a_v", "in_pair_b_v")} if prog.direction == "encode" else {}
        for op in prog.ops:
            va, vb = f"{op.out}_a", f"{op.out}_b"
            if isinstance(op, LoadBitsOp):
                pk = op.packing
                if pk in ("zero", "rans", "mealy_rans"):
                    lines.append(f"    uint32_t {va} = 0u, {vb} = 0u;")
                elif pk in ("packed_b1", "packed_b2"):
                    sh_b, lm, sm, bw, vm = (2, 3, 2, 1, 1) if pk == "packed_b1" else (1, 1, 4, 2, 3)
                    lines.append(f"    uint32_t {op.out}_r = {op.buf_name}[lane >> {sh_b}u], {op.out}_s = (lane & {lm}u) * {sm}u;\n    uint32_t {va} = ({op.out}_r >> {op.out}_s) & {vm}u, {vb} = ({op.out}_r >> ({op.out}_s + {bw}u)) & {vm}u;")
                elif pk == "packed_b3":
                    lines.append(f"    uint32_t {op.out}_bit = lane * 6u, {op.out}_by = {op.out}_bit >> 3u, {op.out}_s = {op.out}_bit & 7u;\n    uint32_t {op.out}_w = (uint32_t){op.buf_name}[{op.out}_by] | ((uint32_t){op.buf_name}[{op.out}_by + 1u] << 8u);\n    uint32_t {va} = ({op.out}_w >> {op.out}_s) & 7u, {vb} = ({op.out}_w >> ({op.out}_s + 3u)) & 7u;")
                elif pk == "nibble":
                    lines.append(f"    uint32_t {op.out}_r = {op.buf_name}[lane];\n    uint32_t {va} = {op.out}_r & 0xFu, {vb} = ({op.out}_r >> 4u) & 0xFu;")
                elif pk == "packed6_3w8l":
                    lines.append(f"    uint32_t {op.out}_bit = lane * 12u, {op.out}_w = {op.out}_bit >> 5u, {op.out}_s = {op.out}_bit & 31u;\n    uint32_t {op.out}_u = (({op.buf_name}[{op.out}_w] >> {op.out}_s) | ({op.out}_s > 20u ? ({op.buf_name}[{op.out}_w + 1u] << (32u - {op.out}_s)) : 0u)) & 0xFFFu;\n    uint32_t {va} = {op.out}_u & 63u, {vb} = ({op.out}_u >> 6u) & 63u;")
                else:
                    lines.append(f"    uint32_t {va} = (uint32_t){op.buf_name}[lane * 2u], {vb} = (uint32_t){op.buf_name}[lane * 2u + 1u];")
                vmap[op.out] = (va, vb)
            elif isinstance(op, DequantAtomOp):
                sa, sb, ak = vmap[op.src][0], vmap[op.src][1], op.atom_kind
                if is_i8:
                    if ak == "ZERO":
                        lines.append(f"    int8_t {va} = 0, {vb} = 0;")
                    elif ak == "LUT_I8" and op.lut_buf:
                        lines.append(f"    int8_t {va} = {op.lut_buf}[{sa}], {vb} = {op.lut_buf}[{sb}];")
                    elif ak in ("LATTICE_E8_I8", "LATTICE_D4_I8") and op.coset_buf:
                        lines.append(f"    int8_t {op.out}_m = (int8_t)({op.coset_buf}[lane >> {2 if ak == 'LATTICE_E8_I8' else 1}u] & 1u);\n    int8_t {va} = (int8_t)({sa} ^ {op.out}_m), {vb} = (int8_t)({sb} ^ {op.out}_m);")
                    else:
                        lines.append(f"    int8_t {va} = (int8_t){sa}, {vb} = (int8_t){sb};")
                else:
                    if ak == "ZERO":
                        lines.append(f"    float {va} = 0.0f, {vb} = 0.0f;")
                    elif ak == "NVFP4":
                        lines.append(f"    auto {op.out}_d = [](uint32_t n) -> float {{ float v = 0.5f * float((0xC8643210u >> ((n & 7u) * 4u)) & 0xFu); return (n & 8u) ? -v : v; }};\n    float {va} = {op.out}_d({sa}), {vb} = {op.out}_d({sb});")
                    elif ak == "MXFP8":
                        lines.append(f"    auto {op.out}_d = [](uint32_t u) -> float {{ uint32_t e = (u >> 3u) & 0xFu, m = u & 7u; union {{ uint32_t i; float f; }} cv{{ ((u & 0x80u) << 24u) | ((e + 120u) << 23u) | (m << 20u) }}; return (e == 0u) ? ((u & 0x80u ? -1.0f : 1.0f) * float(m) * 0.001953125f) : cv.f; }};\n    float {va} = {op.out}_d({sa}), {vb} = {op.out}_d({sb});")
                    elif ak == "INT8":
                        lines.append(f"    float {va} = float((int8_t){sa}), {vb} = float((int8_t){sb});")
                    elif ak == "INT4":
                        lines.append(f"    float {va} = float(((int32_t)({sa} << 28u)) >> 28), {vb} = float(((int32_t)({sb} << 28u)) >> 28);")
                    elif ak == "INT6":
                        lines.append(f"    float {va} = float((int32_t){sa} + ({op.bias})), {vb} = float((int32_t){sb} + ({op.bias}));")
                    elif ak == "BF16":
                        lines.append(f"    union {{ uint32_t i; float f; }} {op.out}_ua{{ {sa} << 16u }}, {op.out}_ub{{ {sb} << 16u }};\n    float {va} = {op.out}_ua.f, {vb} = {op.out}_ub.f;")
                    elif ak == "FP32":
                        lines.append(f"    union {{ uint32_t i; float f; }} {op.out}_ua{{ {sa} }}, {op.out}_ub{{ {sb} }};\n    float {va} = {op.out}_ua.f, {vb} = {op.out}_ub.f;")
                    elif ak in ("LUT16", "LUT_I8") and op.lut_buf:
                        lines.append(f"    float {va} = float({op.lut_buf}[{sa}]), {vb} = float({op.lut_buf}[{sb}]);")
                    else:
                        lines.append(f"    float {va} = float((int32_t){sa}), {vb} = float((int32_t){sb});")
                vmap[op.out] = (va, vb)
            elif isinstance(op, ScaleApplyOp):
                sa, sb = vmap[op.src]
                if is_i8:
                    vmap[op.out] = (sa, sb)
                    continue
                idx, sc = ("lane >> 3u" if op.block_size == 16 else ("lane >> 4u" if op.block_size == 32 else "0u")), "1.0f"
                if op.scale_buf and op.scale_fmt != "none":
                    if op.scale_fmt == "fp16":
                        lines.append(f"    float {op.out}_sc = {f16_ld(op.scale_buf, idx)};")
                    elif op.scale_fmt == "e8m0":
                        lines.append(f"    union {{ uint32_t i; float f; }} {op.out}_su{{ ((uint32_t){op.scale_buf}[{idx}]) << 23u }}; float {op.out}_sc = {op.out}_su.f;")
                    elif op.scale_fmt == "e4m3":
                        lines.append(f"    uint32_t {op.out}_eu = {op.scale_buf}[{idx}], {op.out}_ee = ({op.out}_eu >> 3u) & 0xFu, {op.out}_em = {op.out}_eu & 7u;\n    union {{ uint32_t i; float f; }} {op.out}_su{{ (({op.out}_eu & 0x80u) << 24u) | (({op.out}_ee + 120u) << 23u) | ({op.out}_em << 20u) }};\n    float {op.out}_sc = ({op.out}_ee == 0u) ? (float({op.out}_em) * 0.001953125f) : {op.out}_su.f;")
                    else:
                        lines.append(f"    float {op.out}_sc = {op.scale_buf}[{idx}];")
                    sc = f"{op.out}_sc"
                if op.row_scale_buf and op.global_scale_mode != "none":
                    sc = f"({sc} * {op.row_scale_buf}[0])" if sc != "1.0f" else f"{op.row_scale_buf}[0]"
                lines.append(f"    float {va} = {sa} * {sc}, {vb} = {sb} * {sc};")
                vmap[op.out] = (va, vb)
            elif isinstance(op, DiagonalGaugeOp):
                sa, sb = vmap[op.src]
                if is_i8 or op.folded_into_norm:
                    vmap[op.out] = (sa, sb)
                else:
                    s = "/" if op.inverse else "*"
                    lines.append(f"    float {va} = {sa} {s} {op.diag_buf}[lane * 2u], {vb} = {sb} {s} {op.diag_buf}[lane * 2u + 1u];")
                    vmap[op.out] = (va, vb)
            elif isinstance(op, OrthoTransformOp):
                if is_i8:
                    raise NotImplementedError(
                        f"OrthoTransformOp(kind={op.kind!r}) cannot be lowered in CodecCStyleVisitor(lang={self.lang!r}, codomain='i8'); "
                        "elide matching Hadamard basis via skip_fwht=True or lower in f32 codomain"
                    )
                if op.kind not in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
                    raise NotImplementedError(
                        f"Unsupported OrthoTransformOp(kind={op.kind!r}) in CodecCStyleVisitor(lang={self.lang!r})"
                    )
                sa, sb = vmap[op.src]
                m = op.rad_sign_mask & _MASK64
                lines.append(f"    float {va} = {sa}, {vb} = {sb};")
                if op.apply_pre_sign and m:
                    lines.append(f"    if (({m}ULL >> (lane * 2u)) & 1ULL) {va} = -{va}; if (({m}ULL >> (lane * 2u + 1u)) & 1ULL) {vb} = -{vb};")
                lines.append(f"    {{ float _t = {va} + {vb}; {vb} = {va} - {vb}; {va} = _t; }}")
                for mask in (1, 2, 4, 8, 16):
                    lines.append(f"    {{ float _pa = {shfl(va, mask)}, _pb = {shfl(vb, mask)}; bool _hi = (lane & {mask}u) != 0u; {va} = _hi ? (_pa - {va}) : ({va} + _pa); {vb} = _hi ? (_pb - {vb}) : ({vb} + _pb); }}")
                lines.append(f"    {va} *= 0.125f; {vb} *= 0.125f;")
                if op.apply_post_sign and m:
                    lines.append(f"    if (({m}ULL >> (lane * 2u)) & 1ULL) {va} = -{va}; if (({m}ULL >> (lane * 2u + 1u)) & 1ULL) {vb} = -{vb};")
                vmap[op.out] = (va, vb)
            elif isinstance(op, CombineStrataOp):
                srcs = [vmap[s] for s in op.sources]
                if op.op == "select" and len(srcs) >= 2 and op.selector:
                    lines.append(f"    {out_ty} {va} = {op.selector} ? {srcs[0][0]} : {srcs[1][0]}, {vb} = {op.selector} ? {srcs[0][1]} : {srcs[1][1]};")
                elif op.kind == "block_split" and op.stratum_ranges and len(op.stratum_ranges) == len(srcs):
                    z = "0" if is_i8 else "0.0f"
                    lines.append(f"    {out_ty} {va} = {z}, {vb} = {z};")
                    for (sa, sb), (lo, hi) in zip(srcs, op.stratum_ranges):
                        lines.append(f"    if (lane * 2u >= {lo}u && lane * 2u < {hi}u) {va} = {sa}; if (lane * 2u + 1u >= {lo}u && lane * 2u + 1u < {hi}u) {vb} = {sb};")
                elif op.kind == "sparse_outlier" and op.sparse_k > 0 and op.sparse_idx_buf and op.sparse_val_buf:
                    lines.append(f"    {out_ty} {va} = {srcs[0][0]}, {vb} = {srcs[0][1]};")
                    svdt = op.sparse_val_dtype
                    for si in range(int(op.sparse_k)):
                        if is_i8:
                            lines.append(f"    {{ uint32_t _si = (uint32_t){op.sparse_idx_buf}[{si}]; int8_t _sv = (int8_t){op.sparse_val_buf}[{si}]; if (_si == lane * 2u) {va} = (int8_t)({va} + _sv); if (_si == lane * 2u + 1u) {vb} = (int8_t)({vb} + _sv); }}")
                        else:
                            if svdt == "f32":
                                vexpr = f"{op.sparse_val_buf}[{si}]"
                            elif svdt == "i8":
                                vexpr = f"float((int8_t){op.sparse_val_buf}[{si}])"
                            elif svdt == "fp8":
                                vexpr = f"fp8_e4m3_to_f32({op.sparse_val_buf}[{si}])"
                            else:
                                vexpr = f"__uint_as_float(((uint32_t){op.sparse_val_buf}[{si}]) << 16u)" if self.lang == "cuda" else f"as_type<float>(((uint32_t){op.sparse_val_buf}[{si}]) << 16u)"
                            lines.append(f"    {{ uint32_t _si = (uint32_t){op.sparse_idx_buf}[{si}]; float _sv = {vexpr}; if (_si == lane * 2u) {va} += _sv; if (_si == lane * 2u + 1u) {vb} += _sv; }}")
                else:
                    lines.append(f"    {out_ty} {va} = ({out_ty})({' + '.join(s[0] for s in srcs) or '0'}), {vb} = ({out_ty})({' + '.join(s[1] for s in srcs) or '0'});")
                vmap[op.out] = (va, vb)
            elif isinstance(op, QuantEncodeOp):
                sa, sb = vmap[op.src]
                if op.packing in ("u16", "u32"):
                    cast = "(uint16_t)({x} >> 16u)" if op.packing == "u16" else "{x}"
                    lines.append(f"    union {{ float f; uint32_t i; }} {op.out}_a{{ {sa} }}, {op.out}_b{{ {sb} }};\n    {op.out_buf}[lane * 2u] = {cast.format(x=f'{op.out}_a.i')}; {op.out_buf}[lane * 2u + 1u] = {cast.format(x=f'{op.out}_b.i')};")
                else:
                    lines.append(f"    {op.out_buf}[lane * 2u] = (uint8_t)(int8_t){sa}; {op.out_buf}[lane * 2u + 1u] = (uint8_t)(int8_t){sb};")
                vmap[op.out] = (sa, sb)
            elif isinstance(op, ResidualSubOp):
                la, lb = vmap[op.lhs]
                ra, rb = vmap[op.rhs]
                lines.append(f"    float {va} = {la} - {ra}, {vb} = {lb} - {rb};")
                vmap[op.dst] = (va, vb)
            elif isinstance(op, SliceStratumOp):
                sa, sb = vmap[op.src]
                lo, hi = int(op.col_start), int(op.col_start) + int(op.col_width)
                lines.append(f"    float {va} = (lane * 2u >= {lo}u && lane * 2u < {hi}u) ? {sa} : 0.0f, {vb} = (lane * 2u + 1u >= {lo}u && lane * 2u + 1u < {hi}u) ? {sb} : 0.0f;")
                vmap[op.dst] = (va, vb)
            else:
                raise NotImplementedError(f"Unsupported CodecMicroOp {type(op).__name__} in CodecCStyleVisitor(lang={self.lang!r})")
        if prog.direction == "decode":
            ra, rb = vmap.get(prog.result_ssa, ("0", "0"))
            lines.append(f"    out_a = {ra}; out_b = {rb};")
        lines.append("}")
        return "\n".join(lines) + "\n"


def emit_codec_ptx(prog: CodecMicroProgram, fn_name: str, *, emit_header: bool = True) -> str:
    """Emit a compact SM120 PTX device function directly from ``CodecMicroProgram``."""
    lines = [".version 8.7\n.target sm_120\n.address_size 64\n"] if emit_header else []
    params = ([".param .f32 in_pair_a", ".param .f32 in_pair_b"] if prog.direction == "encode" else []) + [f".param .{'u32' if s.is_scalar else 'u64'} {s.name}" for s in prog.inputs] + ([f".param .u64 {s.name}" for s in prog.outputs] if prog.direction == "encode" else []) + [".param .u32 lane"] + ([".param .u64 out_a_ptr", ".param .u64 out_b_ptr"] if prog.direction == "decode" else [])
    lines.append(f".visible .func {fn_name}(\n    " + ",\n    ".join(params) + "\n) {\n    .reg .pred %p<16>;\n    .reg .b32 %r<64>;\n    .reg .f32 %f<64>;\n    .reg .b64 %rd<32>;\n    ld.param.u32 %r0, [lane];\n    mov.f32 %f0, 0f00000000;\n    mov.f32 %f1, 0f00000000;")
    rd_idx, f_idx, ptr_reg = 1, 2, {}
    for s in prog.inputs:
        if not s.is_scalar:
            ptr_reg[s.name] = f"%rd{rd_idx}"
            lines.append(f"    ld.param.u64 %rd{rd_idx}, [{s.name}];")
            rd_idx += 1
    for op in prog.ops:
        if isinstance(op, LoadBitsOp):
            if op.packing == "zero":
                lines.append("    mov.u32 %r2, 0;\n    mov.u32 %r3, 0;")
            elif op.buf_name not in ptr_reg:
                raise NotImplementedError(f"emit_codec_ptx: missing pointer buffer {op.buf_name!r} for LoadBitsOp")
            elif op.packing in ("byte", "u16", "u32"):
                bp = ptr_reg[op.buf_name]
                sh, ty = (0, "u8") if op.packing == "byte" else ((1, "u16") if op.packing == "u16" else (2, "u32"))
                lines.append(f"    shl.b32 %r1, %r0, {sh + 1};\n    cvt.u64.u32 %rd30, %r1;\n    add.u64 %rd30, {bp}, %rd30;\n    ld.global.{ty} %r2, [%rd30];\n    ld.global.{ty} %r3, [%rd30+{1 << sh}];")
            elif op.packing == "nibble":
                bp = ptr_reg[op.buf_name]
                lines.append(f"    cvt.u64.u32 %rd30, %r0;\n    add.u64 %rd30, {bp}, %rd30;\n    ld.global.u8 %r2, [%rd30];\n    and.b32 %r4, %r2, 15;\n    shr.u32 %r3, %r2, 4;\n    mov.b32 %r2, %r4;")
            else:
                raise NotImplementedError(
                    f"emit_codec_ptx does not support LoadBitsOp(packing={op.packing!r}, bitwidth={op.bitwidth})"
                )
        elif isinstance(op, DequantAtomOp):
            fa, fb = f"%f{f_idx}", f"%f{f_idx + 1}"
            f_idx = min(60, f_idx + 2)
            if op.atom_kind == "ZERO":
                lines.append("    mov.f32 %f0, 0f00000000;\n    mov.f32 %f1, 0f00000000;")
            elif op.atom_kind == "INT8":
                lines.append(f"    shl.b32 %r5, %r2, 24;\n    shr.s32 %r5, %r5, 24;\n    shl.b32 %r6, %r3, 24;\n    shr.s32 %r6, %r6, 24;\n    cvt.rn.f32.s32 {fa}, %r5;\n    cvt.rn.f32.s32 {fb}, %r6;\n    mov.f32 %f0, {fa};\n    mov.f32 %f1, {fb};")
            elif op.atom_kind == "INT4":
                lines.append(f"    shl.b32 %r5, %r2, 28;\n    shr.s32 %r5, %r5, 28;\n    shl.b32 %r6, %r3, 28;\n    shr.s32 %r6, %r6, 28;\n    cvt.rn.f32.s32 {fa}, %r5;\n    cvt.rn.f32.s32 {fb}, %r6;\n    mov.f32 %f0, {fa};\n    mov.f32 %f1, {fb};")
            elif op.atom_kind == "BF16":
                lines.append("    shl.b32 %r5, %r2, 16;\n    mov.b32 %f0, %r5;\n    shl.b32 %r6, %r3, 16;\n    mov.b32 %f1, %r6;")
            elif op.atom_kind == "FP32":
                lines.append("    mov.b32 %f0, %r2;\n    mov.b32 %f1, %r3;")
            else:
                raise NotImplementedError(f"emit_codec_ptx does not support DequantAtomOp(atom_kind={op.atom_kind!r})")
        elif isinstance(op, OrthoTransformOp):
            if op.kind not in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
                raise NotImplementedError(f"emit_codec_ptx does not support OrthoTransformOp(kind={op.kind!r})")
            if (op.apply_pre_sign or op.apply_post_sign) and (op.rad_sign_mask & _MASK64) != 0:
                raise NotImplementedError(
                    f"emit_codec_ptx does not support non-zero rad_sign_mask={op.rad_sign_mask:#x} in OrthoTransformOp(kind={op.kind!r})"
                )
            lines.append("    add.f32 %f2, %f0, %f1;\n    sub.f32 %f3, %f0, %f1;\n    mov.f32 %f0, %f2;\n    mov.f32 %f1, %f3;")
            for mask in (1, 2, 4, 8, 16):
                lines.append(f"    shfl.sync.bfly.b32 %f4, %f0, {mask}, 31, 0xffffffff;\n    shfl.sync.bfly.b32 %f5, %f1, {mask}, 31, 0xffffffff;\n    and.b32 %r10, %r0, {mask};\n    setp.ne.u32 %p1, %r10, 0;\n    add.f32 %f6, %f0, %f4;\n    sub.f32 %f7, %f4, %f0;\n    selp.f32 %f0, %f7, %f6, %p1;\n    add.f32 %f8, %f1, %f5;\n    sub.f32 %f9, %f5, %f1;\n    selp.f32 %f1, %f9, %f8, %p1;")
            lines.append("    mul.f32 %f0, %f0, 0f3e000000;\n    mul.f32 %f1, %f1, 0f3e000000;")
        elif isinstance(op, ScaleApplyOp):
            if (op.scale_buf and op.scale_fmt != "none") or (op.row_scale_buf and op.global_scale_mode != "none"):
                raise NotImplementedError(
                    f"emit_codec_ptx does not support ScaleApplyOp(scale_fmt={op.scale_fmt!r}, global_scale_mode={op.global_scale_mode!r})"
                )
        elif isinstance(op, DiagonalGaugeOp):
            if not op.folded_into_norm:
                raise NotImplementedError(f"emit_codec_ptx does not support unfolded DiagonalGaugeOp(diag_buf={op.diag_buf!r})")
        elif isinstance(op, ResidualSubOp):
            lines.append("    sub.f32 %f0, %f0, %f2;\n    sub.f32 %f1, %f1, %f3;")
        elif isinstance(op, SliceStratumOp):
            lo, hi = int(op.col_start), int(op.col_start) + int(op.col_width)
            lines.append(f"    shl.b32 %r11, %r0, 1;\n    setp.ge.u32 %p2, %r11, {lo};\n    setp.lt.u32 %p3, %r11, {hi};\n    and.pred %p4, %p2, %p3;\n    selp.f32 %f0, %f0, 0f00000000, %p4;\n    add.u32 %r12, %r11, 1;\n    setp.ge.u32 %p5, %r12, {lo};\n    setp.lt.u32 %p6, %r12, {hi};\n    and.pred %p7, %p5, %p6;\n    selp.f32 %f1, %f1, 0f00000000, %p7;")
        else:
            raise NotImplementedError(f"emit_codec_ptx does not support {type(op).__name__}")
    if prog.direction == "decode":
        lines.append("    ld.param.u64 %rd30, [out_a_ptr];\n    ld.param.u64 %rd31, [out_b_ptr];\n    st.global.f32 [%rd30], %f0;\n    st.global.f32 [%rd31], %f1;")
    lines.append("    ret;\n}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 5. Public Wrappers + Pure-Python Reference Interpreter + Epilogue Spec
# ---------------------------------------------------------------------------

def emit_codec_air_ssa(
    prog: CodecMicroProgram, prefix: str = "c", *, tg_lut_bufs: Mapping[str, str] | None = None
) -> str:
    return CodecAirVisitor("f32", tg_lut_bufs=tg_lut_bufs).emit(prog, prefix)


def emit_codec_air_ssa_i8(
    prog: CodecMicroProgram,
    prefix: str = "ci8",
    *,
    tg_lut_bufs: Mapping[str, str] | None = None,
    defer_row_scale: bool = False,
) -> str:
    return CodecAirVisitor("i8", tg_lut_bufs=tg_lut_bufs, defer_row_scale=defer_row_scale).emit(prog, prefix)


def emit_codec_cuda(prog: CodecMicroProgram, fn_name: str) -> str:
    return CodecCStyleVisitor("cuda", "f32").emit(prog, fn_name)


def emit_codec_msl(prog: CodecMicroProgram, fn_name: str) -> str:
    return CodecCStyleVisitor("msl", "f32").emit(prog, fn_name)


def emit_codec_msl_i8(prog: CodecMicroProgram, fn_name: str) -> str:
    return CodecCStyleVisitor("msl", "i8").emit(prog, fn_name)


def _fwht64_py(vec: list[float]) -> list[float]:
    a, h = [float(x) for x in vec], 1
    while h < 64:
        for i in range(0, 64, h * 2):
            for j in range(i, i + h):
                a[j], a[j + h] = a[j] + a[j + h], a[j] - a[j + h]
        h <<= 1
    return [x * 0.125 for x in a]


def _e4m3_to_float(u: int) -> float:
    s, e, m = (u >> 7) & 1, (u >> 3) & 0xF, u & 7
    v = (m * (2.0**-9)) if e == 0 else ((1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return -v if s else v


_E4M3_POS_LUT: tuple[float, ...] = tuple(_e4m3_to_float(u) for u in range(127))
_LLOYD_MAX_G16_REF: tuple[float, ...] = (
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
    0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
)
_DYADIC_I8_REF: tuple[float, ...] = (-64.0, 0.0, 32.0, 64.0)


def _float_to_e4m3(x: float) -> int:
    sign = 0x80 if x < 0.0 else 0
    ax = min(abs(float(x)), 448.0)
    best_u = min(range(127), key=lambda u: abs(_E4M3_POS_LUT[u] - ax))
    return sign | best_u


def _float_to_fp16_u16(x: float) -> tuple[int, float]:
    clamped = max(-65504.0, min(65504.0, float(x)))
    u16 = struct.unpack("<H", struct.pack("<e", clamped))[0]
    val = float(struct.unpack("<e", struct.pack("<H", u16))[0])
    return int(u16), (val if abs(val) > 0.0 else 1e-8)


def _float_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def eval_codec_micro_program(
    prog: CodecMicroProgram, buffers: dict[str, Any], *, input_vec: list[float] | None = None
) -> tuple[list[float], dict[str, Any]]:
    """Pure-Python reference interpreter over a 64-element block."""
    env: dict[str, Sequence[float | int]] = {}
    out_bufs: dict[str, Any] = {}

    def _get_buf(name: str) -> Any:
        return out_bufs[name] if name in out_bufs else buffers.get(name, [])

    if prog.direction == "encode":
        if input_vec is None or len(input_vec) != 64:
            raise ValueError("eval_codec_micro_program(encode) requires 64-element input_vec")
        env["in_pair"] = [float(x) for x in input_vec]
    for op in prog.ops:
        if isinstance(op, LoadBitsOp):
            raw, vals, pk = _get_buf(op.buf_name), [0] * 64, op.packing
            if pk == "packed_b1":
                vals = [(int(raw[i >> 3]) >> (i & 7)) & 1 for i in range(64)]
            elif pk == "packed_b2":
                vals = [(int(raw[i >> 2]) >> ((i & 3) * 2)) & 3 for i in range(64)]
            elif pk == "packed_b3":
                for lane in range(32):
                    by, sh = (lane * 6) >> 3, (lane * 6) & 7
                    w = int(raw[by]) | (int(raw[by + 1]) << 8)
                    vals[2 * lane], vals[2 * lane + 1] = (w >> sh) & 7, (w >> (sh + 3)) & 7
            elif pk == "nibble":
                for lane in range(32):
                    vals[2 * lane], vals[2 * lane + 1] = int(raw[lane]) & 0xF, (int(raw[lane]) >> 4) & 0xF
            elif pk == "packed6_3w8l":
                for lane in range(32):
                    wi, sh = (lane * 12) >> 5, (lane * 12) & 31
                    u12 = ((int(raw[wi]) >> sh) | ((int(raw[wi + 1]) << (32 - sh)) if sh > 20 else 0)) & 0xFFF
                    vals[2 * lane], vals[2 * lane + 1] = u12 & 63, (u12 >> 6) & 63
            elif pk in ("byte", "u16", "u32"):
                vals = [int(raw[i]) for i in range(64)]
            env[op.out] = vals
        elif isinstance(op, DequantAtomOp):
            src, ak = [int(x) for x in env[op.src]], op.atom_kind
            if ak == "ZERO":
                env[op.out] = [0.0] * 64
            elif ak == "NVFP4":
                env[op.out] = [_E2M1_LUT[u & 0xF] for u in src]
            elif ak == "MXFP8":
                env[op.out] = [_e4m3_to_float(u & 0xFF) for u in src]
            elif ak == "INT8":
                env[op.out] = [float((u & 0xFF) - 256 if (u & 0x80) else (u & 0xFF)) for u in src]
            elif ak == "INT4":
                env[op.out] = [float((u & 0xF) - 16 if (u & 8) else (u & 0xF)) for u in src]
            elif ak == "INT6":
                env[op.out] = [float(u + op.bias) for u in src]
            elif ak == "BF16":
                env[op.out] = [float(struct.unpack("<f", struct.pack("<I", (u & 0xFFFF) << 16))[0]) for u in src]
            elif ak == "FP32":
                env[op.out] = [float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]) for u in src]
            elif ak in ("LUT16", "LUT_I8") and op.lut_buf:
                lut = _get_buf(op.lut_buf)
                if not lut:
                    lut = _DYADIC_I8_REF if ak == "LUT_I8" else _LLOYD_MAX_G16_REF
                env[op.out] = [float(lut[u % len(lut)]) for u in src]
            else:
                env[op.out] = [float(u) for u in src]
        elif isinstance(op, ScaleApplyOp):
            src_f = [float(x) for x in env[op.src]]
            gs = 1.0
            if op.row_scale_buf and op.global_scale_mode != "none":
                rb = _get_buf(op.row_scale_buf)
                if rb:
                    gs = float(rb[0])
            out_f = []
            sb_arr = _get_buf(op.scale_buf) if (op.scale_buf and op.scale_fmt != "none") else []
            for i, xv in enumerate(src_f):
                sc = 1.0
                if op.scale_buf and op.scale_fmt != "none" and sb_arr:
                    rs = sb_arr[i // op.block_size]
                    sc = float(struct.unpack("<e", struct.pack("<H", int(rs) & 0xFFFF))[0]) if (op.scale_fmt == "fp16" and isinstance(rs, int)) else (_e4m3_to_float(int(rs)) if op.scale_fmt == "e4m3" else (math.ldexp(1.0, int(rs) - 127) if op.scale_fmt == "e8m0" else float(rs)))
                out_f.append(xv * sc * gs)
            env[op.out] = out_f
        elif isinstance(op, DiagonalGaugeOp):
            src_f = [float(x) for x in env[op.src]]
            db = _get_buf(op.diag_buf)
            env[op.out] = src_f if (op.folded_into_norm or not db) else [(src_f[i] / float(db[i])) if op.inverse else (src_f[i] * float(db[i])) for i in range(64)]
        elif isinstance(op, OrthoTransformOp):
            cur = [float(x) for x in env[op.src]]
            if op.kind in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
                if op.apply_pre_sign and op.rad_sign_mask:
                    cur = [-cur[i] if ((op.rad_sign_mask >> i) & 1) else cur[i] for i in range(64)]
                cur = _fwht64_py(cur)
                if op.apply_post_sign and op.rad_sign_mask:
                    cur = [-cur[i] if ((op.rad_sign_mask >> i) & 1) else cur[i] for i in range(64)]
            env[op.out] = cur
        elif isinstance(op, ResidualSubOp):
            la, ra = [float(x) for x in env[op.lhs]], [float(x) for x in env[op.rhs]]
            env[op.dst] = [la[i] - ra[i] for i in range(64)]
        elif isinstance(op, SliceStratumOp):
            src_f = [float(x) for x in env[op.src]]
            lo, hi = int(op.col_start), int(op.col_start) + int(op.col_width)
            env[op.dst] = [src_f[i] if (lo <= i < hi) else 0.0 for i in range(64)]
        elif isinstance(op, CombineStrataOp):
            srcs = [[float(x) for x in env[s]] for s in op.sources]
            if op.op == "select" and len(srcs) >= 2 and op.selector:
                env[op.out] = srcs[0] if int(buffers.get(op.selector, 0)) else srcs[1]
            elif op.kind == "block_split" and op.stratum_ranges and len(op.stratum_ranges) == len(srcs):
                out_v = [0.0] * 64
                for s_vec, (lo, hi) in zip(srcs, op.stratum_ranges):
                    for i in range(max(0, int(lo)), min(64, int(hi))):
                        out_v[i] = s_vec[i]
                env[op.out] = out_v
            elif op.kind == "sparse_outlier" and op.sparse_k > 0 and op.sparse_idx_buf and op.sparse_val_buf:
                out_v = list(srcs[0])
                ib = _get_buf(op.sparse_idx_buf)
                vb_arr = _get_buf(op.sparse_val_buf)
                svdt = op.sparse_val_dtype
                for si in range(min(int(op.sparse_k), len(ib), len(vb_arr))):
                    pos = int(ib[si])
                    if 0 <= pos < 64:
                        rv = vb_arr[si]
                        if svdt == "f32":
                            fv = float(rv)
                        elif svdt == "i8":
                            iv = int(rv) & 0xFF
                            fv = float(iv - 256 if iv >= 128 else iv)
                        elif svdt == "fp8":
                            fv = _e4m3_to_float(int(rv) & 0xFF)
                        else:
                            fv = float(struct.unpack("<f", struct.pack("<I", (int(rv) & 0xFFFF) << 16))[0])
                        out_v[pos] += fv
                env[op.out] = out_v
            else:
                env[op.out] = [sum(s[i] for s in srcs) for i in range(64)] if srcs else [0.0] * 64
        elif isinstance(op, QuantEncodeOp):
            src_f = [float(x) for x in env[op.src]]
            ak = op.atom_kind
            if op.packing == "u16":
                out_bufs[op.out_buf] = [_float_to_bf16_u16(x) for x in src_f]
            elif op.packing == "u32":
                out_bufs[op.out_buf] = [struct.unpack("<I", struct.pack("<f", x))[0] for x in src_f]
            elif ak == "INT8":
                amax = max((abs(x) for x in src_f), default=0.0)
                sc_u16, sc_f = _float_to_fp16_u16(max(amax / 127.0, 1e-8))
                out_bufs[op.out_buf] = [max(-127, min(127, int(round(x / sc_f)))) & 0xFF for x in src_f]
                if op.scale_buf:
                    out_bufs[op.scale_buf] = [sc_u16]
            elif ak == "INT4":
                amax = max((abs(x) for x in src_f), default=0.0)
                sc_u16, sc_f = _float_to_fp16_u16(max(amax / 7.0, 1e-8))
                q4 = [max(-7, min(7, int(round(x / sc_f)))) & 0xF for x in src_f]
                out_bufs[op.out_buf] = [q4[2 * i] | (q4[2 * i + 1] << 4) for i in range(32)]
                if op.scale_buf:
                    out_bufs[op.scale_buf] = [sc_u16]
            elif ak == "INT6":
                amax = max((abs(x) for x in src_f), default=0.0)
                sc_u16, sc_f = _float_to_fp16_u16(max(amax / 31.0, 1e-8))
                q6 = [max(0, min(62, int(round(x / sc_f)) + 31)) for x in src_f]
                words = [0] * 13
                for lane in range(32):
                    u12 = (q6[2 * lane] & 63) | ((q6[2 * lane + 1] & 63) << 6)
                    wi, sh = (lane * 12) >> 5, (lane * 12) & 31
                    words[wi] |= (u12 << sh) & 0xFFFFFFFF
                    if sh > 20:
                        words[wi + 1] |= u12 >> (32 - sh)
                out_bufs[op.out_buf] = words[:12]
                if op.scale_buf:
                    out_bufs[op.scale_buf] = [sc_u16]
            elif ak == "NVFP4":
                amax = max((abs(x) for x in src_f), default=0.0)
                gsc = max(amax / (6.0 * 448.0), 1e-12)
                e4_scales: list[int] = []
                nibs: list[int] = []
                for blk in range(4):
                    sub = src_f[blk * 16 : (blk + 1) * 16]
                    bmax = max((abs(x) for x in sub), default=0.0)
                    sc_u8 = _float_to_e4m3(min(448.0, bmax / (6.0 * gsc)))
                    sc_val = max(_e4m3_to_float(sc_u8) * gsc, 1e-12)
                    e4_scales.append(sc_u8)
                    for x in sub:
                        z = x / sc_val
                        nibs.append(min(range(16), key=lambda idx: abs(_E2M1_LUT[idx] - z)))
                out_bufs[op.out_buf] = [nibs[2 * i] | (nibs[2 * i + 1] << 4) for i in range(32)]
                if op.scale_buf:
                    out_bufs[op.scale_buf] = e4_scales
                if op.row_scale_buf:
                    out_bufs[op.row_scale_buf] = [gsc]
            elif ak == "MXFP8":
                e8_scales: list[int] = []
                q8: list[int] = []
                for blk in range(2):
                    sub = src_f[blk * 32 : (blk + 1) * 32]
                    bmax = max((abs(x) for x in sub), default=0.0)
                    exp_i = max(-126, min(127, int(math.ceil(math.log2(max(bmax, 1e-12) / 448.0)))))
                    sc_val = math.ldexp(1.0, exp_i)
                    e8_scales.append(exp_i + 127)
                    for x in sub:
                        q8.append(_float_to_e4m3(x / sc_val))
                out_bufs[op.out_buf] = q8
                if op.scale_buf:
                    out_bufs[op.scale_buf] = e8_scales
            elif ak in ("LUT16", "LUT_I8"):
                lut = _DYADIC_I8_REF if ak == "LUT_I8" else _LLOYD_MAX_G16_REF
                rms = math.sqrt(sum(x * x for x in src_f) / 64.0)
                sc_u16, sc_f = _float_to_fp16_u16(max(rms, 1e-8) / (64.0 if ak == "LUT_I8" else 1.0))
                idxs = [min(range(len(lut)), key=lambda ci: abs(lut[ci] * sc_f - x)) for x in src_f]
                if op.packing == "packed_b2":
                    out_bufs[op.out_buf] = [
                        (idxs[4 * i] & 3) | ((idxs[4 * i + 1] & 3) << 2) | ((idxs[4 * i + 2] & 3) << 4) | ((idxs[4 * i + 3] & 3) << 6)
                        for i in range(16)
                    ]
                else:
                    out_bufs[op.out_buf] = [(idxs[2 * i] & 0xF) | ((idxs[2 * i + 1] & 0xF) << 4) for i in range(32)]
                if op.scale_buf:
                    out_bufs[op.scale_buf] = [sc_u16]
            else:
                out_bufs[op.out_buf] = [max(-128, min(127, int(round(x)))) & 0xFF for x in src_f]
            env[op.out] = src_f
    return [float(x) for x in env.get(prog.result_ssa, [0.0] * 64)], out_bufs


@dataclass(frozen=True)
class StreamLutScaleEpilogueSpec:
    has_stream_lut: bool
    bits_per_index: int
    stages: int
    codebook_codomain: str
    scale_fmt: str
    global_scale_mode: str
    block_size: int
    shift_bits: int
    factor_outside_k: bool
    needs_fwht64_epilogue: bool
    has_mmse_gain: bool
    has_sparse_outlier: bool
    sparse_k: int
    lattice_coset: str | None
    entropy_wrap: str | None
    online_monoid_scale_ops: tuple[CodecMicroOp, ...]
    c2_scan_carry_ops: tuple[CodecMicroOp, ...]
    inputs: tuple[BufferSpec, ...]
    has_residual: bool = False
    has_carry: bool = False
    residual_expr: CodecExpr | None = None
    carry_expr: CodecExpr | None = None


def emit_stream_lut_scale_epilogue_spec(codec_expr: CodecExpr, *, prefix: str = "") -> StreamLutScaleEpilogueSpec:
    sl, atom_leaf = None, None
    needs_fwht = has_diag = has_mmse = has_residual = has_carry = False
    residual_expr: CodecExpr | None = None
    carry_expr: CodecExpr | None = None
    diag_alpha, sparse_k, cur = 0.5, 0, codec_expr
    for _ in range(16):
        if isinstance(cur, WireCodecExpr):
            if cur.carry_codec is not None:
                has_carry, carry_expr = True, cur.carry_codec.carry
            cur = cur.payload
        elif isinstance(cur, OrthoWrap):
            needs_fwht, cur = needs_fwht or (cur.basis != IDENTITY_BASIS and bool(cur.basis.is_hadamard)), cur.inner
        elif isinstance(cur, DiagonalGauge):
            has_diag, diag_alpha, cur = has_diag or (not cur.folded_into_norm), float(cur.alpha), cur.inner
        elif isinstance(cur, SparseOutlierSplit):
            sparse_k, cur = max(sparse_k, int(cur.k_outliers)), cur.bulk
        elif isinstance(cur, ResidualCode):
            has_mmse, has_residual, residual_expr, cur = has_mmse or bool(cur.mmse_gauge), True, cur.residual, cur.base
        elif isinstance(cur, RecurrentCarryCodec):
            has_carry, carry_expr, cur = True, cur.carry, cur.base
        elif isinstance(cur, BlockSplitSum):
            active = [s for s in cur.strata if s.width > 0]
            cur = next((s.codec for s in active if _contains_stream_lut(s.codec)), active[0].codec if active else cur)
            if not active:
                break
        elif isinstance(cur, StreamLutCode):
            sl = cur
            break
        elif isinstance(cur, CodecAtom):
            atom_leaf = cur
            break
        else:
            break
    in_specs: list[BufferSpec] = []
    seen: set[str] = set()
    def _add(sp: BufferSpec) -> None:
        if sp.name not in seen:
            seen.add(sp.name)
            in_specs.append(sp)
    sb = rb = None
    sf, gm, bs, shift = "none", "none", (sl.block_size if sl else 64), 0
    if sl is not None:
        if sl.scale_fmt == ScaleFmt.PER_ROW_FP32:
            rb, gm = f"{prefix}rscale", "row_f32"
            _add(BufferSpec(rb, "f32", "global_scale", 4))
        elif sl.scale_fmt == ScaleFmt.BLK64_FP16:
            sb, sf = f"{prefix}scale", "fp16"
            _add(BufferSpec(sb, "f16", "scale", 2))
    elif atom_leaf is not None and atom_leaf.kind in _ATOM_SPEC:
        _, _, _, _, _, _, _, sf, sdt, bs, sbb, gm, _ = _ATOM_SPEC[atom_leaf.kind]
        shift = 4 if atom_leaf.kind == AtomKind.INT4 else (1 if atom_leaf.kind == AtomKind.INT6 else 0)
        if sf != "none":
            sb = f"{prefix}scale"
            _add(BufferSpec(sb, sdt, "scale", sbb))
        if gm != "none":
            rb = f"{prefix}gscale"
            _add(BufferSpec(rb, "f32", "global_scale", 4))
    def _ext(src_name: str, tag: str) -> list[CodecMicroOp]:
        ops_out: list[CodecMicroOp] = [ScaleApplyOp(f"{prefix}{tag}_sc", src_name, sb, sf, bs, rb, gm)]
        if has_diag:
            db = f"{prefix}diag"
            _add(BufferSpec(db, "f32", "diag", 256))
            ops_out.append(DiagonalGaugeOp(f"{prefix}{tag}_diag", ops_out[-1].out, db, True, diag_alpha, False))
        if has_mmse:
            mb = f"{prefix}mmse_gain"
            _add(BufferSpec(mb, "f32", "global_scale", 4))
            ops_out.append(ScaleApplyOp(f"{prefix}{tag}_mmse", ops_out[-1].out, None, "none", 64, mb, "global_f32"))
        return ops_out
    monoid_ops, carry_ops = _ext("acc_raw", "om"), _ext("carry_raw", "c2")
    if has_carry and carry_expr is not None:
        carry_ops.append(ResidualSubOp(f"{prefix}c2_err", "carry_raw", carry_ops[-1].out))
        carry_ops.append(QuantEncodeOp(f"{prefix}c2_carry_pack", f"{prefix}c2_err", f"{prefix}carry_out", f"{prefix}carry_scale", "INT8", "fp16", 8, "byte", 64))
    elif sl is not None:
        b = int(sl.bits_per_index)
        carry_ops.append(QuantEncodeOp(f"{prefix}c2_pack", carry_ops[-1].out, f"{prefix}carry_out", sb, "LUT_I8" if sl.codebook_codomain == "int8" else "LUT16", sf, b, _BITS_TO_PACKING[b], bs, rb, gm))
    return StreamLutScaleEpilogueSpec(
        sl is not None, int(sl.bits_per_index) if sl else 0, int(sl.stages) if sl else 1,
        sl.codebook_codomain if sl else "f32", sf, gm, bs, shift,
        bool(sl and sl.scale_fmt == ScaleFmt.PER_ROW_FP32), needs_fwht, has_mmse, sparse_k > 0, sparse_k,
        sl.lattice_coset if sl else None, sl.entropy_wrap if sl else None,
        tuple(monoid_ops), tuple(carry_ops), tuple(in_specs),
        has_residual=has_residual, has_carry=has_carry, residual_expr=residual_expr, carry_expr=carry_expr,
    )


lower_codec_expr_to_micro_ir = lower_codec_expr

__all__ = [
    "BufferSpec", "CodecAirVisitor", "CodecCStyleVisitor", "CodecMicroOp", "CodecMicroProgram",
    "CombineStrataOp", "DequantAtomOp", "DiagonalGaugeOp", "LoadBitsOp", "OrthoTransformOp",
    "QuantEncodeOp", "ResidualSubOp", "ScaleApplyOp", "SliceStratumOp", "StreamLutScaleEpilogueSpec",
    "emit_codec_air_ssa", "emit_codec_air_ssa_i8", "emit_codec_cuda", "emit_codec_msl",
    "emit_codec_msl_i8", "emit_codec_ptx", "emit_stream_lut_scale_epilogue_spec",
    "eval_codec_micro_program", "lower_codec_expr", "lower_codec_expr_to_micro_ir",
]
