# SPDX-License-Identifier: Apache-2.0
"""Factored Compositional Micro-IR & Table-Driven Backend Visitors for ``CodecExpr``.

All ``CodecExpr`` constructors lower recursively into ONE pure-functional SSA
``CodecMicroProgram`` AST, visited by compact table-driven emitters:
  - ``CodecAirVisitor``    -> ``emit_codec_air_ssa``, ``emit_codec_air_ssa_i8``
  - ``CodecCStyleVisitor`` -> ``emit_codec_cuda``
"""

from __future__ import annotations

import struct
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .codec_algebra import (
    IDENTITY_BASIS, RAD_FWHT64_BASIS, AtomKind, BlockSplitSum, CodecAtom, CodecExpr,
    DiagonalGauge, KVCacheCodec, MixedRadixPack, OrthoKind, OrthoWrap, RecurrentCarryCodec, ResidualCode,
    ScaleFmt, SparseOutlierSplit, StreamLutCode, SubspaceSplitSum, WireCodecExpr, effective_bpe,
)

_MASK64 = (1 << 64) - 1
_RAD_BASE_MASK64 = int(RAD_FWHT64_BASIS.rad_sign_mask) & _MASK64
_BITS_TO_PACKING: dict[int, str] = {1: "packed_b1", 2: "packed_b2", 3: "packed_b3", 4: "nibble", 6: "packed6_3w8l"}
_C_DTYPE: dict[str, str] = {"u8": "uint8_t", "i8": "int8_t", "u16": "uint16_t", "u32": "uint32_t", "f16": "uint16_t", "bf16": "uint16_t", "f32": "float"}

# 1. Immutable Typed Micro-IR AST
@dataclass(frozen=True)
class BufferSpec:
    name: str; dtype: str; role: str; block_bytes: int; is_scalar: bool = False; read_only: bool = True

@dataclass(frozen=True)
class LoadBitsOp:
    out: str; buf_name: str; bitwidth: int; packing: str; block_size: int = 64; byte_offset: int = 0; signed: bool = False; stratum: str = ""; group_dim: int = 1

@dataclass(frozen=True)
class DequantAtomOp:
    out: str; src: str; atom_kind: str; lut_buf: str | None = None; bias: int = 0; lut_entries: int = 16
    output_codomain: Literal["f32", "i8"] = "f32"; rvq_stages: int = 1; lattice_coset: str | None = None
    coset_buf: str | None = None; entropy_wrap: str | None = None; rans_words_buf: str | None = None
    rans_lut_buf: str | None = None; rans_state_buf: str | None = None; rans_count_buf: str | None = None; mealy_alpha_idx: int = 4
    group_dim: int = 1

@dataclass(frozen=True)
class ScaleApplyOp:
    out: str; src: str; scale_buf: str | None; scale_fmt: str; block_size: int = 64; row_scale_buf: str | None = None; global_scale_mode: str = "none"

@dataclass(frozen=True)
class DiagonalGaugeOp:
    out: str; src: str; diag_buf: str; inverse: bool = True; alpha: float = 0.5; folded_into_norm: bool = True

@dataclass(frozen=True)
class OrthoTransformOp:
    out: str; src: str; kind: str; block_size: int = 64; rad_sign_mask: int = 0; walsh_row: int = 0
    uses_trait_walsh: bool = False; negate_sign_parity: bool = False; apply_pre_sign: bool = False
    apply_post_sign: bool = False; is_transposed: bool = False; is_self_adjoint: bool = True

@dataclass(frozen=True)
class CombineStrataOp:
    out: str; sources: tuple[str, ...]; op: str = "add"; stratum_ranges: tuple[tuple[int, int], ...] = ()
    selector: str | None = None; kind: str = "generic"; sparse_k: int = 0; sparse_idx_buf: str | None = None
    sparse_val_buf: str | None = None; sparse_val_dtype: str = "bf16"; sparse_i8_codomain: bool = False
    saturate_i8: bool = False; residual_rank: int = 0; residual_scale_buf: str | None = None

@dataclass(frozen=True)
class QuantEncodeOp:
    out: str; src: str; out_buf: str; scale_buf: str | None; atom_kind: str; scale_fmt: str
    bitwidth: int; packing: str; block_size: int = 64; row_scale_buf: str | None = None; global_scale_mode: str = "none"
    lut_entries: int = 16; bias: int = 0

@dataclass(frozen=True)
class SparseSelectOp:
    out: str; src: str; sparse_k: int; idx_buf: str; val_buf: str; val_dtype: str = "bf16"

@dataclass(frozen=True)
class ResidualSubOp:
    dst: str; lhs: str; rhs: str
    @property
    def out(self) -> str: return self.dst

@dataclass(frozen=True)
class SliceStratumOp:
    dst: str; src: str; col_start: int; col_width: int
    @property
    def out(self) -> str: return self.dst

@dataclass(frozen=True)
class RadixPackOp:
    out: str; src: str; out_buf: str; scale_buf: str | None
    row_pack: int = 1; col_pack: int = 2; base_a: int = 1; base_w: int = 64
    q_a_max: int = 1; q_w_max: int = 1; k_window: int = 64

@dataclass(frozen=True)
class RadixUnpackOp:
    out: str; src: str; row_pack: int = 1; col_pack: int = 2; base_a: int = 1; base_w: int = 64
    slot_u: int = 0; slot_v: int = 0

CodecMicroOp = (
    LoadBitsOp | DequantAtomOp | ScaleApplyOp | DiagonalGaugeOp | OrthoTransformOp
    | CombineStrataOp | QuantEncodeOp | SparseSelectOp | ResidualSubOp | SliceStratumOp
    | RadixPackOp | RadixUnpackOp
)

@dataclass(frozen=True)
class CodecPageLayout:
    blocks_per_page: int
    block_bytes: int
    page_bytes: int
    effective_bpe: float
    stream_specs: tuple[tuple[str, str, int, int, int], ...]  # (name, dtype, blk_bytes, page_byte_off, align_bytes)
    def stream_map(self) -> dict[str, tuple[str, int, int, int]]:
        return {nm: (dt, bb, off, al) for nm, dt, bb, off, al in self.stream_specs}

@dataclass(frozen=True)
class CodecMicroProgram:
    ops: tuple[CodecMicroOp, ...]; inputs: tuple[BufferSpec, ...]; outputs: tuple[BufferSpec, ...]
    result_ssa: str; direction: Literal["decode", "encode"]; source_expr: CodecExpr
    effective_bpe: float; is_adjoint: bool; skip_fwht: bool = False; block_size: int = 64
    metal4_kernel: str = ""; metal4_helpers: tuple[str, ...] = (); fc_lut_bits: int | None = None; fc_sparse_outlier: int = 0

# 2. Leaf Atom Physical Table & Recursive CodecExpr -> CodecMicroProgram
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
    if isinstance(expr, (CodecAtom, StreamLutCode)): return bool(expr.is_adjoint)
    if isinstance(expr, MixedRadixPack): return bool(expr.is_adjoint) or _expr_is_adjoint(expr.inner)
    if isinstance(expr, DiagonalGauge): return _expr_is_adjoint(expr.inner)
    if isinstance(expr, OrthoWrap): return bool(expr.is_transposed) or _expr_is_adjoint(expr.inner)
    if isinstance(expr, BlockSplitSum): return bool(expr.is_adjoint) or any(_expr_is_adjoint(s.codec) for s in expr.strata)
    if isinstance(expr, WireCodecExpr): return bool(expr.is_adjoint) or _expr_is_adjoint(expr.payload)
    for cls, f1, f2 in ((SparseOutlierSplit, "bulk", "outlier"), (SubspaceSplitSum, "subspace", "complement"), (ResidualCode, "base", "residual"), (RecurrentCarryCodec, "base", "carry"), (KVCacheCodec, "hot", "cold")):
        if isinstance(expr, cls): return bool(getattr(expr, "is_adjoint", False)) or _expr_is_adjoint(getattr(expr, f1)) or _expr_is_adjoint(getattr(expr, f2))
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def _contains_stream_lut(expr: CodecExpr) -> bool:
    return isinstance(expr, StreamLutCode) or (isinstance(expr, (OrthoWrap, DiagonalGauge, MixedRadixPack)) and _contains_stream_lut(expr.inner)) or (isinstance(expr, WireCodecExpr) and _contains_stream_lut(expr.payload))


class _LowerBuilder:
    def __init__(self, *, direction: Literal["decode", "encode"], skip_fwht: bool, wire_page_mode: bool = False) -> None:
        self.direction, self.skip_fwht, self.wire_page_mode = direction, bool(skip_fwht), bool(wire_page_mode)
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
        name = f"v{self._idx}_{tag}"; self._idx += 1; return name

    def add_input(self, spec: BufferSpec) -> None:
        if not (self.direction == "encode" and spec.name in self._out_names) and spec.name not in self._in_names:
            self._in_names.add(spec.name); self.inputs.append(spec)

    def add_output(self, spec: BufferSpec) -> None:
        if spec.name not in self._out_names:
            self._out_names.add(spec.name); self.outputs.append(spec)

    def _emit_ortho(self, expr: OrthoWrap, src: str, *, is_encode: bool) -> str:
        basis = expr.basis
        if basis == IDENTITY_BASIS or basis.kind == OrthoKind.NONE or (self.skip_fwht and basis.is_hadamard): return src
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
        b, gd = int(expr.bits_per_index), int(expr.group_dim)
        pk = _BITS_TO_PACKING[b]
        dt = "u32" if (b == 6 and gd == 1) else "u8"
        bb = max(1, ((64 // gd) * b + 7) // 8)
        is_i8 = expr.codebook_codomain == "int8"
        cd: Literal["f32", "i8"] = "i8" if is_i8 else "f32"
        self.metal4_kernel, self.fc_lut_bits = getattr(expr, "metal4_kernel_name", f"stream_lut_{b}b"), b
        for h in getattr(expr, "metal4_helper_names", ()):
            if h and h not in self.metal4_helpers: self.metal4_helpers.append(h)
        if expr.entropy_wrap in ("mealy_rans", "rans"):
            ent = expr.entropy_wrap
            wb, sb, cb, lb = f"{pfx}rans_words", f"{pfx}rans_states", f"{pfx}rans_counts", f"{pfx}rans_lut"
            for sp in (BufferSpec(wb, "u16", "payload", 64), BufferSpec(sb, "u32", "rans_state", 128), BufferSpec(cb, "u16", "rans_count", 64), BufferSpec(lb, "u32", "rans_lut", 8192 if ent == "mealy_rans" else 4096)):
                self.add_input(sp)
            rv, cur = self.next_ssa("rans_bits"), self.next_ssa("rans")
            self.ops.extend([LoadBitsOp(rv, wb, 16, ent, expr.block_size, signed=False, stratum=pfx.rstrip("_")), DequantAtomOp(cur, rv, "MEALY_RANS_I8" if ent == "mealy_rans" else "RANS_I8", lb, 0, 1024, cd, entropy_wrap=ent, rans_words_buf=wb, rans_lut_buf=lb, rans_state_buf=sb, rans_count_buf=cb)])
        else:
            svals: list[str] = []
            use_static_lut = self.wire_page_mode and bool(expr.dyadic_default) and gd == 1 and expr.lattice_coset is None and expr.entropy_wrap is None
            for st in range(expr.stages):
                spfx = f"{pfx}s{st}_" if expr.stages > 1 else pfx
                dn, ln = f"{spfx}data", (None if use_static_lut else f"{spfx}lut")
                self.add_input(BufferSpec(dn, dt, "payload", bb))
                if ln is not None:
                    self.add_input(BufferSpec(ln, "i8" if is_i8 else "f32", "lut", expr.lut_entries * gd * (1 if is_i8 else 4)))
                rv, dv = self.next_ssa(f"bits_s{st}" if expr.stages > 1 else "bits"), self.next_ssa(f"deq_s{st}" if expr.stages > 1 else "deq")
                self.ops.extend([LoadBitsOp(rv, dn, b, pk, expr.block_size, signed=False, stratum=spfx.rstrip("_"), group_dim=gd), DequantAtomOp(dv, rv, "LUT_I8" if is_i8 else "LUT16", ln, 0, expr.lut_entries, cd, expr.stages, group_dim=gd)])
                if use_static_lut and expr.stages > 1:
                    sb_st, sv_st = f"{spfx}scale", self.next_ssa(f"sc_s{st}")
                    self.add_input(BufferSpec(sb_st, "f16", "scale", 2))
                    self.ops.append(ScaleApplyOp(sv_st, dv, sb_st, "fp16", expr.block_size))
                    svals.append(sv_st)
                else:
                    svals.append(dv)
            cur = self.next_ssa("rvq") if expr.stages > 1 else svals[0]
            if expr.stages > 1:
                self.ops.append(CombineStrataOp(cur, tuple(svals), "add", kind="dual_rvq" if expr.stages == 2 else "rvq", saturate_i8=(is_i8 and not use_static_lut)))
        if expr.lattice_coset in ("e8", "d8", "d4"):
            lat, cb, lv = expr.lattice_coset, f"{pfx}coset", self.next_ssa(f"lat_{expr.lattice_coset}")
            self.add_input(BufferSpec(cb, "u8", "coset", 8 if lat in ("e8", "d8") else 16))
            self.ops.append(DequantAtomOp(lv, cur, "LATTICE_E8_I8" if lat in ("e8", "d8") else "LATTICE_D4_I8", None, 0, 0, cd, lattice_coset=lat, coset_buf=cb))
            cur = lv
        if self.wire_page_mode and bool(expr.dyadic_default) and gd == 1:
            if expr.stages > 1:
                return cur
            sb_w, sv_w = f"{pfx}scale", self.next_ssa("sc")
            self.add_input(BufferSpec(sb_w, "f32", "scale", 4))
            self.ops.append(ScaleApplyOp(sv_w, cur, sb_w, "f32", expr.block_size))
            return sv_w
        return self._emit_stream_lut_scale(expr, cur, pfx) if apply_scale else cur

    def lower_decode(self, expr: CodecExpr, pfx: str = "") -> str:
        if isinstance(expr, StreamLutCode): return self._lower_stream_lut_decode(expr, pfx, apply_scale=True)
        if isinstance(expr, MixedRadixPack):
            dn, rb, rv, dv, sv = f"{pfx}data", f"{pfx}rscale", self.next_ssa("mr_bits"), self.next_ssa("mr_deq"), self.next_ssa("mr_sc")
            self.add_input(BufferSpec(dn, "i8", "payload", 64))
            self.add_input(BufferSpec(rb, "f32", "row_scale", 4))
            self.ops.extend([
                LoadBitsOp(rv, dn, 8, "byte", 64, signed=True, stratum=pfx.rstrip("_")),
                DequantAtomOp(dv, rv, "MIXED_RADIX_I8", None, 0, 0, "i8"),
                ScaleApplyOp(sv, dv, None, "none", 64, rb, "row_f32"),
            ])
            return sv
        if isinstance(expr, WireCodecExpr): return self.lower_decode(expr.payload, pfx)
        if isinstance(expr, OrthoWrap): return self._emit_ortho(expr, self.lower_decode(expr.inner, pfx), is_encode=False)
        if isinstance(expr, DiagonalGauge):
            inner, db, ov = self.lower_decode(expr.inner, pfx), f"{pfx}diag", self.next_ssa("diag")
            self.add_input(BufferSpec(db, "f32", "diag", 256))
            self.ops.append(DiagonalGaugeOp(ov, inner, db, True, float(expr.alpha), bool(expr.folded_into_norm)))
            return ov
        if isinstance(expr, CodecAtom):
            if expr.kind == AtomKind.ZERO:
                self.metal4_kernel = self.metal4_kernel or "mg_wcodec_stream_lut_i8_nax_64"
                self.fc_lut_bits = 0 if self.fc_lut_bits is None else self.fc_lut_bits
                rv, dv = self.next_ssa("zero_bits"), self.next_ssa("zero")
                self.ops.extend([LoadBitsOp(rv, "", 0, "zero", 64, signed=False, stratum=pfx.rstrip("_")), DequantAtomOp(dv, rv, "ZERO", None, 0, 0, "i8")])
                return dv
            ak, bw, pk, dt, bb, sg, bias, sf, sdt, sbs, sbb, gm, nlut = _ATOM_SPEC[expr.kind]
            if self.wire_page_mode and sf == "fp16":
                sf, sdt, sbb = "f32", "f32", 4
            use_static_lut = self.wire_page_mode and nlut and expr.kind in (AtomKind.LUT4_16, AtomKind.STREAM_LUT_I8)
            dn, rv, dv, lb = f"{pfx}data", self.next_ssa("bits"), self.next_ssa("deq"), (None if use_static_lut else (f"{pfx}lut" if nlut else None))
            self.add_input(BufferSpec(dn, dt, "payload", bb))
            if lb: self.add_input(BufferSpec(lb, "f32", "lut", 64))
            self.ops.extend([LoadBitsOp(rv, dn, bw, pk, 64, signed=sg, stratum=pfx.rstrip("_")), DequantAtomOp(dv, rv, ak, lb, bias, 16 if expr.kind != AtomKind.STREAM_LUT_I8 else 4)])
            if sf != "none" or gm != "none":
                sb, gb, sv = (f"{pfx}scale" if sf != "none" else None), (f"{pfx}gscale" if gm != "none" else None), self.next_ssa("sc")
                if sb: self.add_input(BufferSpec(sb, sdt, "scale", sbb))
                if gb: self.add_input(BufferSpec(gb, "f32", "global_scale", 4))
                self.ops.append(ScaleApplyOp(sv, dv, sb, sf, sbs, gb, gm))
                return sv
            return dv
        if isinstance(expr, BlockSplitSum):
            active = [s for s in expr.strata if s.width > 0]
            if not active: raise ValueError("BlockSplitSum has no active strata with width > 0")
            if len(active) == 1: return self.lower_decode(active[0].codec, pfx)
            vals = tuple(self.lower_decode(s.codec, f"{pfx}s{i}_") for i, s in enumerate(active))
            ranges, pos = [], 0
            for s in active: ranges.append((pos, pos + int(s.width))); pos += int(s.width)
            ov = self.next_ssa("bsplit")
            self.ops.append(CombineStrataOp(ov, vals, "add", tuple(ranges), kind="block_split"))
            return ov
        if isinstance(expr, ResidualCode):
            vb, vr, sv = self.lower_decode(expr.base, f"{pfx}base_"), self.lower_decode(expr.residual, f"{pfx}res_"), self.next_ssa("resadd")
            rsb = f"{pfx}res_scale" if expr.rank_r > 0 else None
            if rsb: self.add_input(BufferSpec(rsb, "f32", "global_scale", 4))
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
                ib, valb, sv = f"{pfx}sp_idx", f"{pfx}sp_val", self.next_ssa("sparse")
                if isinstance(expr.outlier, CodecAtom) and expr.outlier.kind == AtomKind.INT8 and (isinstance(expr.bulk, StreamLutCode) or _contains_stream_lut(expr.bulk)):
                    vb = self._lower_stream_lut_decode(expr.bulk, f"{pfx}bulk_", apply_scale=False) if isinstance(expr.bulk, StreamLutCode) else self.lower_decode(expr.bulk, f"{pfx}bulk_")
                    self.add_input(BufferSpec(ib, "u8", "sparse_idx", k_out)); self.add_input(BufferSpec(valb, "i8", "sparse_val", k_out))
                    self.fc_sparse_outlier = k_out
                    if "mg_wcodec_sparse_outlier_dot_i8" not in self.metal4_helpers: self.metal4_helpers.append("mg_wcodec_sparse_outlier_dot_i8")
                    self.ops.append(CombineStrataOp(sv, (vb,), "add", kind="sparse_outlier", sparse_k=k_out, sparse_idx_buf=ib, sparse_val_buf=valb, sparse_val_dtype="i8", sparse_i8_codomain=True, saturate_i8=True))
                    return self._emit_stream_lut_scale(expr.bulk, sv, f"{pfx}bulk_") if isinstance(expr.bulk, StreamLutCode) else sv
                vb = self.lower_decode(expr.bulk, f"{pfx}bulk_")
                out_atom = expr.outlier.kind if isinstance(expr.outlier, CodecAtom) else AtomKind.BF16
                sv_dt, sv_eb = ("f32", 4) if out_atom == AtomKind.FP32 else (("u8", 1) if out_atom == AtomKind.FP8_E4M3 else (("i8", 1) if out_atom == AtomKind.INT8 else ("bf16", 2)))
                self.add_input(BufferSpec(ib, "u8", "sparse_idx", k_out)); self.add_input(BufferSpec(valb, sv_dt, "sparse_val", k_out * sv_eb))
                self.fc_sparse_outlier = max(self.fc_sparse_outlier, k_out)
                self.ops.append(CombineStrataOp(sv, (vb,), "add", kind="sparse_outlier", sparse_k=k_out, sparse_idx_buf=ib, sparse_val_buf=valb, sparse_val_dtype="fp8" if out_atom == AtomKind.FP8_E4M3 else sv_dt, sparse_i8_codomain=(out_atom == AtomKind.INT8), saturate_i8=(out_atom == AtomKind.INT8)))
                return sv
            ov = self.next_ssa("sparse")
            self.ops.append(CombineStrataOp(ov, (self.lower_decode(expr.bulk, f"{pfx}bulk_"), self.lower_decode(expr.outlier, f"{pfx}out_")), "add", kind="sparse_outlier", sparse_k=0))
            return ov
        if isinstance(expr, KVCacheCodec):
            vh, vc, sn, ov = self.lower_decode(expr.hot, f"{pfx}hot_"), self.lower_decode(expr.cold, f"{pfx}cold_"), f"{pfx}is_hot", self.next_ssa("kv")
            self.add_input(BufferSpec(sn, "u32_scalar", "selector", 0, is_scalar=True))
            self.ops.append(CombineStrataOp(ov, (vh, vc), "select", selector=sn, kind="kv_cache"))
            return ov
        for cls, fa, fb, pa, pb, tag, kind in ((SubspaceSplitSum, "subspace", "complement", "sub_", "comp_", "subspace", "subspace_split"), (RecurrentCarryCodec, "base", "carry", "base_", "carry_", "carry", "recurrent_carry")):
            if isinstance(expr, cls):
                ov = self.next_ssa(tag)
                self.ops.append(CombineStrataOp(ov, (self.lower_decode(getattr(expr, fa), f"{pfx}{pa}"), self.lower_decode(getattr(expr, fb), f"{pfx}{pb}")), "add", kind=kind))
                return ov
        raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

    def lower_encode(self, expr: CodecExpr, src: str, pfx: str = "", *, need_recon: bool = False) -> str:
        if isinstance(expr, WireCodecExpr): return self.lower_encode(expr.payload, src, pfx, need_recon=need_recon)
        if isinstance(expr, MixedRadixPack):
            ob, sb, ro = f"{pfx}data", f"{pfx}rscale", self.next_ssa("rpack")
            self.add_output(BufferSpec(ob, "i8", "output", 64, read_only=False))
            self.add_output(BufferSpec(sb, "f32", "row_scale", 4, read_only=False))
            self.ops.append(RadixPackOp(ro, src, ob, sb, int(expr.row_pack), int(expr.col_pack), int(expr.base_a), int(expr.base_w), int(expr.q_a_max), int(expr.q_w_max), int(expr.k_window)))
            return ro
        if isinstance(expr, OrthoWrap):
            rec = self.lower_encode(expr.inner, self._emit_ortho(expr, src, is_encode=True), pfx, need_recon=need_recon)
            return self._emit_ortho(expr, rec, is_encode=False) if need_recon else rec
        if isinstance(expr, DiagonalGauge):
            db, gv = f"{pfx}diag", self.next_ssa("diag")
            self.add_input(BufferSpec(db, "f32", "diag", 256))
            self.ops.append(DiagonalGaugeOp(gv, src, db, False, float(expr.alpha), bool(expr.folded_into_norm)))
            return self.lower_encode(expr.inner, gv, pfx, need_recon=need_recon)
        if isinstance(expr, StreamLutCode):
            b, gd = int(expr.bits_per_index), int(expr.group_dim)
            pk, dt, bb = _BITS_TO_PACKING[b], ("u32" if (b == 6 and gd == 1) else "u8"), max(1, ((64 // gd) * b + 7) // 8)
            pfxs = [f"{pfx}s{st}_" for st in range(expr.stages)] if expr.stages > 1 else [pfx]
            cur_src, last_rec = src, src
            for st_i, spfx in enumerate(pfxs):
                ob = f"{spfx}data"; self.add_output(BufferSpec(ob, dt, "output", bb, read_only=False))
                if self.wire_page_mode and expr.stages > 1:
                    sb, sfmt, sdt_o, sbb_o = f"{spfx}scale", "fp16", "f16", 2
                elif self.wire_page_mode:
                    sb, sfmt, sdt_o, sbb_o = f"{pfx}scale", "f32", "f32", 4
                elif expr.scale_fmt == ScaleFmt.BLK64_FP16 and st_i == len(pfxs) - 1:
                    sb, sfmt, sdt_o, sbb_o = f"{pfx}scale", "fp16", "f16", 2
                else:
                    sb, sfmt, sdt_o, sbb_o = None, "none", "f32", 0
                if sb: self.add_output(BufferSpec(sb, sdt_o, "scale", sbb_o, read_only=False))
                qo = self.next_ssa(f"qenc_s{st_i}" if expr.stages > 1 else "qenc")
                self.ops.append(QuantEncodeOp(qo, cur_src, ob, sb, "LUT_I8" if expr.codebook_codomain == "int8" else "LUT16", sfmt, b, pk, expr.block_size, lut_entries=expr.lut_entries))
                last_rec = qo
                if st_i + 1 < len(pfxs):
                    rem = self.next_ssa(f"rvq_rem{st_i}")
                    self.ops.append(ResidualSubOp(rem, cur_src, qo))
                    cur_src = rem
            return last_rec
        if isinstance(expr, CodecAtom):
            if expr.kind == AtomKind.ZERO: return src
            ak, bw, pk, dt, bb, _sg, bias, sf, sdt, sbs, sbb, gm, _nlut = _ATOM_SPEC[expr.kind]
            if self.wire_page_mode and sf == "fp16":
                sf, sdt, sbb = "f32", "f32", 4
            ob, sb, gb, qo = f"{pfx}data", (f"{pfx}scale" if sf != "none" else None), (f"{pfx}gscale" if gm != "none" else None), self.next_ssa("qenc")
            self.add_output(BufferSpec(ob, dt, "output", bb, read_only=False))
            if sb: self.add_output(BufferSpec(sb, sdt, "scale", sbb, read_only=False))
            if gb: self.add_output(BufferSpec(gb, "f32", "global_scale", 4, read_only=False))
            self.ops.append(QuantEncodeOp(qo, src, ob, sb, ak, sf, bw, pk, sbs, gb, gm, lut_entries=(4 if expr.kind == AtomKind.STREAM_LUT_I8 else 16), bias=bias))
            return qo
        if isinstance(expr, SparseOutlierSplit):
            k_out = int(expr.k_outliers)
            if k_out > 0:
                ib, valb, sp_rem = f"{pfx}sp_idx", f"{pfx}sp_val", self.next_ssa("sp_rem")
                out_atom = expr.outlier.kind if isinstance(expr.outlier, CodecAtom) else AtomKind.BF16
                sv_dt, sv_eb = ("f32", 4) if out_atom == AtomKind.FP32 else (("fp8", 1) if out_atom == AtomKind.FP8_E4M3 else (("i8", 1) if out_atom == AtomKind.INT8 else ("bf16", 2)))
                self.add_output(BufferSpec(ib, "u8", "sparse_idx", k_out, read_only=False))
                self.add_output(BufferSpec(valb, "u8" if sv_dt == "fp8" else sv_dt, "sparse_val", k_out * sv_eb, read_only=False))
                self.fc_sparse_outlier = max(self.fc_sparse_outlier, k_out)
                self.ops.append(SparseSelectOp(sp_rem, src, k_out, ib, valb, sv_dt))
                return self.lower_encode(expr.bulk, sp_rem, f"{pfx}bulk_")
            b_rec = self.lower_encode(expr.bulk, src, f"{pfx}bulk_", need_recon=True)
            rem = self.next_ssa("sp0_rem")
            self.ops.append(ResidualSubOp(rem, src, b_rec))
            return self.lower_encode(expr.outlier, rem, f"{pfx}out_", need_recon=need_recon)
        if isinstance(expr, BlockSplitSum):
            active = [s for s in expr.strata if s.width > 0]
            if not active: raise ValueError("BlockSplitSum has no active strata with width > 0")
            if len(active) == 1: return self.lower_encode(active[0].codec, src, pfx, need_recon=need_recon)
            pos, last = 0, src
            for i, s in enumerate(active):
                sl = self.next_ssa(f"slice_s{i}")
                self.ops.append(SliceStratumOp(sl, src, pos, int(s.width)))
                last = self.lower_encode(s.codec, sl, f"{pfx}s{i}_", need_recon=need_recon); pos += int(s.width)
            return last
        for cls, fb, fr, pb, pr, tag in ((ResidualCode, "base", "residual", "base_", "res_", "rem"), (RecurrentCarryCodec, "base", "carry", "base_", "carry_", "carry_err")):
            if isinstance(expr, cls):
                b_expr = getattr(expr, fb)
                b_rec = self.lower_encode(b_expr, src, f"{pfx}{pb}", need_recon=True)
                rem = self.next_ssa(tag)
                self.ops.append(ResidualSubOp(rem, src, b_rec))
                return self.lower_encode(getattr(expr, fr), rem, f"{pfx}{pr}", need_recon=need_recon)
        for cls2, fa, fb, pa, pb in ((SubspaceSplitSum, "subspace", "complement", "sub_", "comp_"), (KVCacheCodec, "hot", "cold", "hot_", "cold_")):
            if isinstance(expr, cls2):
                self.lower_encode(getattr(expr, fa), src, f"{pfx}{pa}")
                return self.lower_encode(getattr(expr, fb), src, f"{pfx}{pb}")
        raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def lower_codec_expr(expr: CodecExpr, *, direction: str = "decode", skip_fwht: bool = False, wire_page_mode: bool = False) -> CodecMicroProgram:
    if direction not in ("decode", "encode"): raise ValueError(f"direction must be 'decode' or 'encode', got {direction!r}")
    dir_lit: Literal["decode", "encode"] = "decode" if direction == "decode" else "encode"
    b = _LowerBuilder(direction=dir_lit, skip_fwht=skip_fwht, wire_page_mode=wire_page_mode)
    res = b.lower_decode(expr) if dir_lit == "decode" else b.lower_encode(expr, "in_pair")
    outputs = (BufferSpec("out_pair", "f32", "output", 256, read_only=False),) if dir_lit == "decode" else tuple(b.outputs)
    return CodecMicroProgram(tuple(b.ops), tuple(b.inputs), outputs, res, dir_lit, expr, effective_bpe(expr), _expr_is_adjoint(expr), bool(skip_fwht), 64, b.metal4_kernel, tuple(b.metal4_helpers), b.fc_lut_bits, b.fc_sparse_outlier)


def codec_page_layout(expr_or_micro: CodecExpr | CodecMicroProgram, page_bytes: int = 4096) -> CodecPageLayout:
    """Derive exact 4KB RDMA page framing purely from ``CodecMicroProgram.outputs`` (zero whitelists)."""
    micro = expr_or_micro if isinstance(expr_or_micro, CodecMicroProgram) else lower_codec_expr(expr_or_micro, direction="encode", skip_fwht=True, wire_page_mode=True)
    # Order primary payload streams before scale/sparse metadata so legacy had8/had6_pk match bit-for-bit.
    role_ord = {"output": 0, "payload": 0, "scale": 1, "global_scale": 2, "sparse_idx": 3, "sparse_val": 4}
    raw_streams = sorted(micro.outputs, key=lambda s: (role_ord.get(s.role, 5), 0))
    if not raw_streams:
        return CodecPageLayout(max(1, page_bytes // 128), 128, page_bytes, 16.0, ())
    specs_meta: list[tuple[str, str, int, int]] = []
    for sp in raw_streams:
        raw_bb = max(1, int(sp.block_bytes))
        blk_bb = ((raw_bb + 1) // 2) * 2
        al = 4 if (sp.dtype in ("f32", "u32", "i32") or (blk_bb >= 4 and (blk_bb % 4) == 0)) else 2
        specs_meta.append((sp.name, sp.dtype, blk_bb, al))
    raw_blk_bytes = sum(bb for _, _, bb, _ in specs_meta)
    bpp = max(1, int(page_bytes) // max(1, raw_blk_bytes))
    while bpp > 1:
        off = 0
        for _, _, bb, al in specs_meta:
            off = ((off + al - 1) // al) * al + bpp * bb
        if off <= page_bytes:
            break
        bpp -= 1
    out_specs: list[tuple[str, str, int, int, int]] = []
    off = 0
    for nm, dt, bb, al in specs_meta:
        off = ((off + al - 1) // al) * al
        out_specs.append((nm, dt, bb, off, al))
        off += bpp * bb
    eff_bpe = round((float(page_bytes) * 8.0) / float(bpp * 64), 4)
    return CodecPageLayout(bpp, raw_blk_bytes, int(page_bytes), eff_bpe, tuple(out_specs))


# 3. Backend Visitor A: Apple AIR64 LLVM SSA (f32 + i8 unified, encode + decode + coherent)
_LLOYD_MAX_G16_MAG: tuple[float, ...] = (0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326)
_LLOYD_MAX_G16_MID: tuple[float, ...] = (0.2582, 0.5224, 0.7996, 1.0993, 1.4371, 1.8435, 2.4008)
_LLOYD_MAX_G4_MAG: tuple[float, ...] = (0.4528, 1.5104)
_LLOYD_MAX_G4_MID: float = 0.9816
_E2M1_MAG: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MID: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_SPEC_LLVM_TY: dict[str, str] = {"u8": "i8", "i8": "i8", "u16": "i16", "bf16": "bfloat", "f16": "half", "u32": "i32", "i32": "i32", "f32": "float"}


def _air_f32_hex(val: float) -> str:
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", float(f32)))[0]
    return f"0x{bits:016X}"


def _air_simd_xor_u16(val_i32: str, mask: int, tag: str, out: list[str]) -> str:
    out.append(
        f"  %{tag}_n = or i32 {val_i32}, 1065353216\n  %{tag}_f = bitcast i32 %{tag}_n to float\n"
        f"  %{tag}_xf = call fast float @air.simd_shuffle_xor.f32(float %{tag}_f, i16 {mask})\n"
        f"  %{tag}_xi = bitcast float %{tag}_xf to i32\n  %{tag}_x = and i32 %{tag}_xi, 65535"
    )
    return f"%{tag}_x"


def _air_sym_lut16_decode(idx_i32: str, mags: tuple[float, ...], tag: str, out: list[str], *, sign_mag: bool = False) -> str:
    """Branchless 4-level register decode for 16-entry anti-symmetric or sign-magnitude LUT."""
    if sign_mag:
        out.append(f"  %{tag}_neg = icmp uge i32 {idx_i32}, 8\n  %{tag}_m = and i32 {idx_i32}, 7")
    else:
        out.append(f"  %{tag}_neg = icmp ult i32 {idx_i32}, 8\n  %{tag}_m0 = sub i32 7, {idx_i32}\n  %{tag}_m1 = sub i32 {idx_i32}, 8\n  %{tag}_m = select i1 %{tag}_neg, i32 %{tag}_m0, i32 %{tag}_m1")
    out.append(f"  %{tag}_b0 = and i32 %{tag}_m, 1\n  %{tag}_i0 = icmp ne i32 %{tag}_b0, 0\n  %{tag}_b1 = and i32 %{tag}_m, 2\n  %{tag}_i1 = icmp ne i32 %{tag}_b1, 0\n  %{tag}_b2 = and i32 %{tag}_m, 4\n  %{tag}_i2 = icmp ne i32 %{tag}_b2, 0")
    h = [_air_f32_hex(v) for v in mags]
    out.append(
        f"  %{tag}_l0 = select i1 %{tag}_i0, float {h[1]}, float {h[0]}\n  %{tag}_l1 = select i1 %{tag}_i0, float {h[3]}, float {h[2]}\n"
        f"  %{tag}_l2 = select i1 %{tag}_i0, float {h[5]}, float {h[4]}\n  %{tag}_l3 = select i1 %{tag}_i0, float {h[7]}, float {h[6]}\n"
        f"  %{tag}_m01 = select i1 %{tag}_i1, float %{tag}_l1, float %{tag}_l0\n  %{tag}_m23 = select i1 %{tag}_i1, float %{tag}_l3, float %{tag}_l2\n"
        f"  %{tag}_v = select i1 %{tag}_i2, float %{tag}_m23, float %{tag}_m01\n  %{tag}_nv = fneg float %{tag}_v\n"
        f"  %{tag}_out = select i1 %{tag}_neg, float %{tag}_nv, float %{tag}_v"
    )
    return f"%{tag}_out"


def _air_sym_lut16_encode(u_var: str, mags: tuple[float, ...], mids: tuple[float, ...], tag: str, out: list[str], *, sign_mag: bool = False) -> tuple[str, str]:
    """Branchless 3-step binary search returning ``(idx_i32 in 0..15, recon_f32)``."""
    out.append(f"  %{tag}_neg = fcmp fast olt float {u_var}, 0.000000e+00\n  %{tag}_au = call fast float @air.fast_fabs.f32(float {u_var})")
    mh = [_air_f32_hex(v) for v in mids]
    vh = [_air_f32_hex(v) for v in mags]
    out.append(
        f"  %{tag}_gt3 = fcmp fast ogt float %{tag}_au, {mh[3]}\n"
        f"  %{tag}_gt1 = fcmp fast ogt float %{tag}_au, {mh[1]}\n  %{tag}_gt5 = fcmp fast ogt float %{tag}_au, {mh[5]}\n"
        f"  %{tag}_gt0 = fcmp fast ogt float %{tag}_au, {mh[0]}\n  %{tag}_gt2 = fcmp fast ogt float %{tag}_au, {mh[2]}\n"
        f"  %{tag}_gt4 = fcmp fast ogt float %{tag}_au, {mh[4]}\n  %{tag}_gt6 = fcmp fast ogt float %{tag}_au, {mh[6]}\n"
        f"  %{tag}_i01 = select i1 %{tag}_gt0, i32 1, i32 0\n  %{tag}_i23 = select i1 %{tag}_gt2, i32 3, i32 2\n"
        f"  %{tag}_i45 = select i1 %{tag}_gt4, i32 5, i32 4\n  %{tag}_i67 = select i1 %{tag}_gt6, i32 7, i32 6\n"
        f"  %{tag}_il = select i1 %{tag}_gt1, i32 %{tag}_i23, i32 %{tag}_i01\n  %{tag}_ih = select i1 %{tag}_gt5, i32 %{tag}_i67, i32 %{tag}_i45\n"
        f"  %{tag}_mi = select i1 %{tag}_gt3, i32 %{tag}_ih, i32 %{tag}_il\n"
        f"  %{tag}_v01 = select i1 %{tag}_gt0, float {vh[1]}, float {vh[0]}\n  %{tag}_v23 = select i1 %{tag}_gt2, float {vh[3]}, float {vh[2]}\n"
        f"  %{tag}_v45 = select i1 %{tag}_gt4, float {vh[5]}, float {vh[4]}\n  %{tag}_v67 = select i1 %{tag}_gt6, float {vh[7]}, float {vh[6]}\n"
        f"  %{tag}_vl = select i1 %{tag}_gt1, float %{tag}_v23, float %{tag}_v01\n  %{tag}_vh = select i1 %{tag}_gt5, float %{tag}_v67, float %{tag}_v45\n"
        f"  %{tag}_rv = select i1 %{tag}_gt3, float %{tag}_vh, float %{tag}_vl\n  %{tag}_nrv = fneg float %{tag}_rv\n"
        f"  %{tag}_rec = select i1 %{tag}_neg, float %{tag}_nrv, float %{tag}_rv"
    )
    if sign_mag:
        out.append(f"  %{tag}_ni = or i32 %{tag}_mi, 8\n  %{tag}_idx = select i1 %{tag}_neg, i32 %{tag}_ni, i32 %{tag}_mi")
    else:
        out.append(f"  %{tag}_ni = sub i32 7, %{tag}_mi\n  %{tag}_pi = add nuw i32 %{tag}_mi, 8\n  %{tag}_idx = select i1 %{tag}_neg, i32 %{tag}_ni, i32 %{tag}_pi")
    return (f"%{tag}_idx", f"%{tag}_rec")


def _air_f32_to_e4m3(val_f: str, tag: str, out: list[str]) -> tuple[str, str]:
    """Branchless IEEE FP8 E4M3fn encode returning ``(u8_in_i32, recon_f32)``."""
    out.append(
        f"  %{tag}_cl = call fast float @air.fast_clamp.f32(float {val_f}, float {_air_f32_hex(-448.0)}, float {_air_f32_hex(448.0)})\n"
        f"  %{tag}_neg = fcmp fast olt float %{tag}_cl, 0.000000e+00\n  %{tag}_ax = call fast float @air.fast_fabs.f32(float %{tag}_cl)\n"
        f"  %{tag}_bi = bitcast float %{tag}_ax to i32\n  %{tag}_e32s = lshr i32 %{tag}_bi, 23\n  %{tag}_e32 = and i32 %{tag}_e32s, 255\n"
        f"  %{tag}_m32 = and i32 %{tag}_bi, 8388607\n  %{tag}_sub_c = icmp ult i32 %{tag}_e32, 121\n"
        f"  %{tag}_sf = fmul fast float %{tag}_ax, {_air_f32_hex(512.0)}\n  %{tag}_sr = call fast float @air.fast_rint.f32(float %{tag}_sf)\n"
        f"  %{tag}_si0 = fptosi float %{tag}_sr to i32\n  %{tag}_si1 = icmp sgt i32 %{tag}_si0, 7\n  %{tag}_sub_m = select i1 %{tag}_si1, i32 7, i32 %{tag}_si0\n"
        f"  %{tag}_e8_0 = sub i32 %{tag}_e32, 120\n  %{tag}_mr = add i32 %{tag}_m32, 524288\n  %{tag}_m8_0 = lshr i32 %{tag}_mr, 20\n"
        f"  %{tag}_ov = icmp uge i32 %{tag}_m8_0, 8\n  %{tag}_e8_1 = add i32 %{tag}_e8_0, 1\n"
        f"  %{tag}_e8 = select i1 %{tag}_ov, i32 %{tag}_e8_1, i32 %{tag}_e8_0\n  %{tag}_m8 = select i1 %{tag}_ov, i32 0, i32 %{tag}_m8_0\n"
        f"  %{tag}_e8s = shl i32 %{tag}_e8, 3\n  %{tag}_nmag0 = or i32 %{tag}_e8s, %{tag}_m8\n  %{tag}_cap = icmp ugt i32 %{tag}_nmag0, 126\n"
        f"  %{tag}_nmag = select i1 %{tag}_cap, i32 126, i32 %{tag}_nmag0\n  %{tag}_mag = select i1 %{tag}_sub_c, i32 %{tag}_sub_m, i32 %{tag}_nmag\n"
        f"  %{tag}_sb = select i1 %{tag}_neg, i32 128, i32 0\n  %{tag}_u8 = or i32 %{tag}_sb, %{tag}_mag"
    )
    out.append(_air_e4m3(f"%{tag}_u8", f"%{tag}_rec", f"{tag}_d"))
    return (f"%{tag}_u8", f"%{tag}_rec")


def _air_e4m3(u: str, out: str, p: str) -> str:
    return (
        f"  %{p}_s = shl i32 {u}, 24\n  %{p}_sgn = and i32 %{p}_s, -2147483648\n  %{p}_e0 = lshr i32 {u}, 3\n  %{p}_e = and i32 %{p}_e0, 15\n  %{p}_m = and i32 {u}, 7\n"
        f"  %{p}_ez = icmp eq i32 %{p}_e, 0\n  %{p}_en = add i32 %{p}_e, 120\n  %{p}_ns = shl i32 %{p}_en, 23\n  %{p}_ms = shl i32 %{p}_m, 20\n  %{p}_nb = or i32 %{p}_ns, %{p}_ms\n"
        f"  %{p}_mf = sitofp i32 %{p}_m to float\n  %{p}_sub = fmul fast float %{p}_mf, 0x3F60000000000000\n  %{p}_si = bitcast float %{p}_sub to i32\n"
        f"  %{p}_mag = select i1 %{p}_ez, i32 %{p}_si, i32 %{p}_nb\n  %{p}_all = or i32 %{p}_sgn, %{p}_mag\n  {out} = bitcast i32 %{p}_all to float"
    )


def _air_e2m1(u: str, out: str, p: str) -> str:
    return (
        f"  %{p}_mag = and i32 {u}, 7\n  %{p}_neg = and i32 {u}, 8\n  %{p}_in = icmp ne i32 %{p}_neg, 0\n  %{p}_sh = shl i32 %{p}_mag, 2\n"
        f"  %{p}_enc = lshr i32 {0xC8643210}, %{p}_sh\n  %{p}_h = and i32 %{p}_enc, 15\n  %{p}_hf = sitofp i32 %{p}_h to float\n"
        f"  %{p}_v = fmul fast float %{p}_hf, 5.000000e-01\n  %{p}_nv = fneg float %{p}_v\n  {out} = select i1 %{p}_in, float %{p}_nv, float %{p}_v"
    )


def _air_gep_load(ty: str, ptr: str, idx: str, dst_p: str, dst_v: str, align: int, addrspace: str = "addrspace(1)", *, coherent: bool = False) -> str:
    if coherent and addrspace == "addrspace(1)" and ty in ("i16", "i32", "i64"):
        return f"  {dst_p} = getelementptr inbounds {ty}, {ty} addrspace(1)* {ptr}, i64 {idx}\n  {dst_v} = call {ty} @air.load.system_coherent.volatile.{ty}.p1{ty}({ty} addrspace(1)* noundef align {align} {dst_p})"
    return f"  {dst_p} = getelementptr inbounds {ty}, {ty} {addrspace}* {ptr}, i64 {idx}\n  {dst_v} = load {ty}, {ty} {addrspace}* {dst_p}, align {align}"


def _air_gep_store(ty: str, val: str, ptr: str, idx: str, dst_p: str, align: int, addrspace: str = "addrspace(1)", *, coherent: bool = False) -> str:
    if coherent and addrspace == "addrspace(1)" and ty in ("i16", "i32", "i64"):
        return f"  {dst_p} = getelementptr inbounds {ty}, {ty} addrspace(1)* {ptr}, i64 {idx}\n  call void @air.store.system_coherent.volatile.{ty}.p1{ty}({ty} {val}, {ty} addrspace(1)* noundef align {align} {dst_p})"
    return f"  {dst_p} = getelementptr inbounds {ty}, {ty} {addrspace}* {ptr}, i64 {idx}\n  store {ty} {val}, {ty} {addrspace}* {dst_p}, align {align}"


class CodecAirVisitor:
    """Table-driven AIR64 LLVM SSA emitter supporting ``f32`` and ``i8`` codomains, encode & decode, coherent & cached."""

    def __init__(
        self, codomain: Literal["f32", "i8"] = "f32", tg_lut_bufs: Mapping[str, str] | None = None, *,
        defer_row_scale: bool = False, defer_blk_scale: bool = False, coherent: bool = False,
        lane_var: str = "%lane", in_pair: tuple[str, str] = ("%in_pair_a", "%in_pair_b"),
        buf_map: Mapping[str, str] | None = None, buf_types: Mapping[str, str] | None = None,
    ) -> None:
        self.codomain, self.tg_lut_bufs = codomain, (dict(tg_lut_bufs) if tg_lut_bufs else {})
        self.defer_row_scale, self.defer_blk_scale = bool(defer_row_scale), bool(defer_blk_scale)
        self.coherent, self.lane_var, self.in_pair = bool(coherent), lane_var, in_pair
        self.buf_map: dict[str, str] = dict(buf_map) if buf_map else {}
        self.buf_types: dict[str, str] = dict(buf_types) if buf_types else {}
        self._spec_ty: dict[str, str] = {}

    def _ptr_as(self, buf_name: str, target_ty: str, tag: str, out: list[str]) -> str:
        raw = self.buf_map.get(buf_name, f"%{buf_name}")
        cur_ty = self.buf_types.get(buf_name, self._spec_ty.get(buf_name, target_ty))
        if cur_ty == target_ty:
            return raw
        out.append(f"  %{tag}_bc = bitcast {cur_ty} addrspace(1)* {raw} to {target_ty} addrspace(1)*")
        return f"%{tag}_bc"

    @staticmethod
    def _add_i8(lhs: str, rhs: str, dst: str, tag: str, *, saturate: bool) -> str:
        if not saturate: return f"  {dst} = add i8 {lhs}, {rhs}"
        return (
            f"  %{tag}_x = sext i8 {lhs} to i32\n  %{tag}_y = sext i8 {rhs} to i32\n  %{tag}_s = add nsw i32 %{tag}_x, %{tag}_y\n"
            f"  %{tag}_lo = icmp slt i32 %{tag}_s, -128\n  %{tag}_c0 = select i1 %{tag}_lo, i32 -128, i32 %{tag}_s\n"
            f"  %{tag}_hi = icmp sgt i32 %{tag}_c0, 127\n  %{tag}_c1 = select i1 %{tag}_hi, i32 127, i32 %{tag}_c0\n  {dst} = trunc i32 %{tag}_c1 to i8"
        )

    def emit(self, prog: CodecMicroProgram, prefix: str = "c") -> str:
        if self.codomain == "i8" and prog.direction != "decode": raise ValueError("emit_codec_air_ssa_i8 requires direction='decode'")
        self._spec_ty = {sp.name: _SPEC_LLVM_TY.get(sp.dtype, "i8") for sp in (*prog.inputs, *prog.outputs)}
        p, lv = prefix, self.lane_var
        out: list[str] = [
            f"  ; CodecMicroProgram ({prog.direction}, codomain={self.codomain}, bpe={prog.effective_bpe:.3f}, kernel={prog.metal4_kernel or 'generic'})",
            f"  %{p}_lane64 = zext i32 {lv} to i64\n  %{p}_lane2 = shl nuw i32 {lv}, 1\n  %{p}_lane2_1 = or i32 %{p}_lane2, 1\n  %{p}_lane2_64 = zext i32 %{p}_lane2 to i64\n  %{p}_lane2_1_64 = zext i32 %{p}_lane2_1 to i64",
        ]
        ssa: dict[str, tuple[str, str]] = {"in_pair": self.in_pair} if prog.direction == "encode" else {}
        for op in prog.ops:
            q = f"{p}_{op.out}"
            if isinstance(op, LoadBitsOp): ssa[op.out] = self._load(op, p, q, out)
            elif isinstance(op, DequantAtomOp): ssa[op.out] = self._deq(op, ssa[op.src], p, q, out)
            elif isinstance(op, ScaleApplyOp): ssa[op.out] = self._scale(op, ssa[op.src], q, out)
            elif isinstance(op, DiagonalGaugeOp): ssa[op.out] = self._diag(op, ssa[op.src], p, q, out)
            elif isinstance(op, OrthoTransformOp): ssa[op.out] = self._ortho(op, ssa[op.src], p, q, out)
            elif isinstance(op, CombineStrataOp): ssa[op.out] = self._combine(op, [ssa[s] for s in op.sources], p, q, out)
            elif isinstance(op, SparseSelectOp):
                if self.codomain == "i8": raise NotImplementedError("SparseSelectOp is unsupported in CodecAirVisitor(codomain='i8')")
                ssa[op.out] = self._sp_select(op, ssa[op.src], p, q, out)
            elif isinstance(op, QuantEncodeOp):
                if self.codomain == "i8": raise NotImplementedError("QuantEncodeOp is unsupported in CodecAirVisitor(codomain='i8')")
                ssa[op.out] = self._qenc(op, ssa[op.src], p, q, out)
            elif isinstance(op, ResidualSubOp):
                if self.codomain == "i8": raise NotImplementedError("ResidualSubOp is unsupported in CodecAirVisitor(codomain='i8')")
                (la, lb), (ra, rb) = ssa[op.lhs], ssa[op.rhs]
                out.append(f"  %{q}_a = fsub fast float {la}, {ra}\n  %{q}_b = fsub fast float {lb}, {rb}")
                ssa[op.dst] = (f"%{q}_a", f"%{q}_b")
            elif isinstance(op, SliceStratumOp):
                if self.codomain == "i8": raise NotImplementedError("SliceStratumOp is unsupported in CodecAirVisitor(codomain='i8')")
                (sa, sb), lo, hi = ssa[op.src], int(op.col_start), int(op.col_start) + int(op.col_width)
                out.append(
                    f"  %{q}_age = icmp uge i32 %{p}_lane2, {lo}\n  %{q}_alt = icmp ult i32 %{p}_lane2, {hi}\n  %{q}_ain = and i1 %{q}_age, %{q}_alt\n  %{q}_a = select i1 %{q}_ain, float {sa}, float 0.000000e+00\n"
                    f"  %{q}_bge = icmp uge i32 %{p}_lane2_1, {lo}\n  %{q}_blt = icmp ult i32 %{p}_lane2_1, {hi}\n  %{q}_bin = and i1 %{q}_bge, %{q}_blt\n  %{q}_b = select i1 %{q}_bin, float {sb}, float 0.000000e+00"
                )
                ssa[op.dst] = (f"%{q}_a", f"%{q}_b")
            elif isinstance(op, RadixPackOp):
                ssa[op.out] = self._qenc(QuantEncodeOp(op.out, op.src, op.out_buf, op.scale_buf, "INT8", "f32" if op.scale_buf else "none", 8, "byte", 64), ssa[op.src], p, q, out)
            elif isinstance(op, RadixUnpackOp):
                sa, sb = ssa[op.src]
                wt = float(int(op.base_a) ** int(op.slot_u) * int(op.base_w) ** int(op.slot_v))
                inv_w = _air_f32_hex(1.0 / max(1.0, wt))
                out.append(f"  %{q}_ra = fmul fast float {sa}, {inv_w}\n  %{q}_rb = fmul fast float {sb}, {inv_w}")
                ssa[op.out] = (f"%{q}_ra", f"%{q}_rb")
        if self.codomain == "i8":
            ra, rb = ssa.get(prog.result_ssa, ("0", "0"))
            out.append(f"  %{p}_out_i8a = add i8 {ra}, 0\n  %{p}_out_i8b = add i8 {rb}, 0")
        elif prog.direction == "decode":
            ra, rb = ssa.get(prog.result_ssa, ("0.000000e+00", "0.000000e+00"))
            out.append(f"  %{p}_out_a = fadd fast float {ra}, 0.000000e+00\n  %{p}_out_b = fadd fast float {rb}, 0.000000e+00")
        return "\n".join(out) + "\n"

    def _load(self, op: LoadBitsOp, p: str, q: str, out: list[str]) -> tuple[str, str]:
        va, vb, pk, gd, lv = f"%{q}_a", f"%{q}_b", op.packing, max(1, int(op.group_dim)), self.lane_var
        if pk in ("zero", "rans", "mealy_rans"):
            out.append(f"  {va} = add i32 0, 0\n  {vb} = add i32 0, 0")
        elif self.coherent and gd == 1 and pk in ("byte", "nibble", "packed_b2", "packed6_3w8l", "u16", "u32"):
            if pk == "byte":
                p32 = self._ptr_as(op.buf_name, "i32", f"{q}_b32", out)
                out.append(
                    f"  %{q}_evn = and i32 {lv}, 1\n  %{q}_do = icmp eq i32 %{q}_evn, 0\n  br i1 %{q}_do, label %{q}_ld, label %{q}_ldz\n"
                    f"{q}_ld:\n  %{q}_l2 = lshr i32 {lv}, 1\n  %{q}_o64 = zext i32 %{q}_l2 to i64\n"
                    + _air_gep_load("i32", p32, f"%{q}_o64", f"%{q}_p32", f"%{q}_w32", 4, coherent=True)
                    + f"\n  %{q}_wlo = and i32 %{q}_w32, 65535\n  %{q}_whi = lshr i32 %{q}_w32, 16\n  br label %{q}_ldm\n"
                    f"{q}_ldz:\n  br label %{q}_ldm\n{q}_ldm:\n"
                    f"  %{q}_lo = phi i32 [ %{q}_wlo, %{q}_ld ], [ 0, %{q}_ldz ]\n  %{q}_hi = phi i32 [ %{q}_whi, %{q}_ld ], [ 0, %{q}_ldz ]"
                )
                hx = _air_simd_xor_u16(f"%{q}_hi", 1, f"{q}_hx", out)
                out.append(f"  %{q}_pk = select i1 %{q}_do, i32 %{q}_lo, i32 {hx}\n  {va} = and i32 %{q}_pk, 255\n  %{q}_b1 = lshr i32 %{q}_pk, 8\n  {vb} = and i32 %{q}_b1, 255")
            elif pk == "nibble":
                p16 = self._ptr_as(op.buf_name, "i16", f"{q}_b16", out)
                out.append(
                    f"  %{q}_evn = and i32 {lv}, 1\n  %{q}_do = icmp eq i32 %{q}_evn, 0\n  br i1 %{q}_do, label %{q}_ld, label %{q}_ldz\n"
                    f"{q}_ld:\n  %{q}_l2 = lshr i32 {lv}, 1\n  %{q}_o64 = zext i32 %{q}_l2 to i64\n"
                    + _air_gep_load("i16", p16, f"%{q}_o64", f"%{q}_p16", f"%{q}_w16", 2, coherent=True)
                    + f"\n  %{q}_w32 = zext i16 %{q}_w16 to i32\n  %{q}_wlo = and i32 %{q}_w32, 255\n  %{q}_whi = lshr i32 %{q}_w32, 8\n  br label %{q}_ldm\n"
                    f"{q}_ldz:\n  br label %{q}_ldm\n{q}_ldm:\n"
                    f"  %{q}_lo = phi i32 [ %{q}_wlo, %{q}_ld ], [ 0, %{q}_ldz ]\n  %{q}_hi = phi i32 [ %{q}_whi, %{q}_ld ], [ 0, %{q}_ldz ]"
                )
                hx = _air_simd_xor_u16(f"%{q}_hi", 1, f"{q}_hx", out)
                out.append(f"  %{q}_by = select i1 %{q}_do, i32 %{q}_lo, i32 {hx}\n  {va} = and i32 %{q}_by, 15\n  %{q}_h = lshr i32 %{q}_by, 4\n  {vb} = and i32 %{q}_h, 15")
            elif pk == "packed_b2":
                p16 = self._ptr_as(op.buf_name, "i16", f"{q}_b16", out)
                out.append(
                    f"  %{q}_q = and i32 {lv}, 3\n  %{q}_do = icmp eq i32 %{q}_q, 0\n  br i1 %{q}_do, label %{q}_ld, label %{q}_ldz\n"
                    f"{q}_ld:\n  %{q}_g = lshr i32 {lv}, 2\n  %{q}_o64 = zext i32 %{q}_g to i64\n"
                    + _air_gep_load("i16", p16, f"%{q}_o64", f"%{q}_p16", f"%{q}_w16", 2, coherent=True)
                    + f"\n  %{q}_w32 = zext i16 %{q}_w16 to i32\n  br label %{q}_ldm\n{q}_ldz:\n  br label %{q}_ldm\n{q}_ldm:\n"
                    f"  %{q}_v0 = phi i32 [ %{q}_w32, %{q}_ld ], [ 0, %{q}_ldz ]"
                )
                v1 = _air_simd_xor_u16(f"%{q}_v0", 1, f"{q}_x1", out)
                out.append(f"  %{q}_v01 = or i32 %{q}_v0, {v1}")
                v2 = _air_simd_xor_u16(f"%{q}_v01", 2, f"{q}_x2", out)
                out.append(
                    f"  %{q}_all = or i32 %{q}_v01, {v2}\n  %{q}_sh = shl nuw i32 %{q}_q, 2\n  %{q}_nib = lshr i32 %{q}_all, %{q}_sh\n"
                    f"  {va} = and i32 %{q}_nib, 3\n  %{q}_b1 = lshr i32 %{q}_nib, 2\n  {vb} = and i32 %{q}_b1, 3"
                )
            elif pk == "packed6_3w8l":
                p16 = self._ptr_as(op.buf_name, "i16", f"{q}_b16", out)
                out.append(
                    f"  %{q}_q = and i32 {lv}, 3\n  %{q}_g = lshr i32 {lv}, 2\n  %{q}_rd = icmp ult i32 %{q}_q, 3\n  br i1 %{q}_rd, label %{q}_rdo, label %{q}_rdz\n"
                    f"{q}_rdo:\n  %{q}_g3 = mul nuw i32 %{q}_g, 3\n  %{q}_o16 = add nuw i32 %{q}_g3, %{q}_q\n  %{q}_o64 = zext i32 %{q}_o16 to i64\n"
                    + _air_gep_load("i16", p16, f"%{q}_o64", f"%{q}_sp16", f"%{q}_h16", 2, coherent=True)
                    + f"\n  %{q}_h32 = zext i16 %{q}_h16 to i32\n  br label %{q}_rdm\n{q}_rdz:\n  br label %{q}_rdm\n{q}_rdm:\n"
                    f"  %{q}_hv = phi i32 [ %{q}_h32, %{q}_rdo ], [ 0, %{q}_rdz ]"
                )
                hx1 = _air_simd_xor_u16(f"%{q}_hv", 1, f"{q}_x1", out)
                hx3 = _air_simd_xor_u16(hx1, 2, f"{q}_x3", out)
                out.append(
                    f"  %{q}_p0 = and i32 %{q}_hv, 4095\n  %{q}_p1a = lshr i32 {hx1}, 12\n  %{q}_p1b = and i32 %{q}_hv, 255\n"
                    f"  %{q}_p1bs = shl nuw i32 %{q}_p1b, 4\n  %{q}_p1 = or i32 %{q}_p1a, %{q}_p1bs\n"
                    f"  %{q}_p2a = lshr i32 {hx3}, 8\n  %{q}_p2b = and i32 %{q}_hv, 15\n  %{q}_p2bs = shl nuw i32 %{q}_p2b, 8\n"
                    f"  %{q}_p2 = or i32 %{q}_p2a, %{q}_p2bs\n  %{q}_p3 = lshr i32 {hx1}, 4\n"
                    f"  %{q}_is0 = icmp eq i32 %{q}_q, 0\n  %{q}_is1 = icmp eq i32 %{q}_q, 1\n  %{q}_is2 = icmp eq i32 %{q}_q, 2\n"
                    f"  %{q}_p23 = select i1 %{q}_is2, i32 %{q}_p2, i32 %{q}_p3\n  %{q}_p123 = select i1 %{q}_is1, i32 %{q}_p1, i32 %{q}_p23\n"
                    f"  %{q}_pv = select i1 %{q}_is0, i32 %{q}_p0, i32 %{q}_p123\n  {va} = and i32 %{q}_pv, 63\n  %{q}_u1s = lshr i32 %{q}_pv, 6\n  {vb} = and i32 %{q}_u1s, 63"
                )
            else:
                ty, al = ("i16", 2) if pk == "u16" else ("i32", 4)
                bp = self._ptr_as(op.buf_name, ty, f"{q}_bt", out)
                for i, v, ls in ((0, va, f"%{p}_lane2_64"), (1, vb, f"%{p}_lane2_1_64")):
                    cvt = f"add i32 %{q}_r{i}, 0" if ty == "i32" else f"zext {ty} %{q}_r{i} to i32"
                    out.append(_air_gep_load(ty, bp, ls, f"%{q}_p{i}", f"%{q}_r{i}", al, coherent=True) + f"\n  {v} = {cvt}")
        elif gd > 1:
            g_sh = (gd // 2).bit_length() - 1
            gi = lv if g_sh == 0 else f"%{q}_gi"
            pre = "" if g_sh == 0 else f"  {gi} = lshr i32 {lv}, {g_sh}\n"
            bw = int(op.bitwidth)
            bp8 = self._ptr_as(op.buf_name, "i8", f"{q}_b8", out)
            if bw in (1, 2, 4):
                by_sh, lm, sm, vm = {1: (3, 7, 0, 1), 2: (2, 3, 1, 3), 4: (1, 1, 2, 15)}[bw]
                sh_ir = f"  %{q}_s0 = and i32 {gi}, {lm}" if sm == 0 else f"  %{q}_m = and i32 {gi}, {lm}\n  %{q}_s0 = shl i32 %{q}_m, {sm}"
                out.append(f"{pre}  %{q}_by = lshr i32 {gi}, {by_sh}\n  %{q}_by64 = zext i32 %{q}_by to i64\n" + _air_gep_load("i8", bp8, f"%{q}_by64", f"%{q}_p", f"%{q}_byte", 1) + f"\n  %{q}_u = zext i8 %{q}_byte to i32\n{sh_ir}\n  %{q}_r0 = lshr i32 %{q}_u, %{q}_s0\n  {va} = and i32 %{q}_r0, {vm}\n  {vb} = add i32 {va}, 0")
            else:
                max_by, vm = max(0, ((64 // gd) * bw + 7) // 8 - 1), (1 << bw) - 1
                out.append(f"{pre}  %{q}_bt = mul nuw i32 {gi}, {bw}\n  %{q}_by = lshr i32 %{q}_bt, 3\n  %{q}_s0 = and i32 %{q}_bt, 7\n  %{q}_b1r = add nuw i32 %{q}_by, 1\n  %{q}_b1ok = icmp ule i32 %{q}_b1r, {max_by}\n  %{q}_b1c = select i1 %{q}_b1ok, i32 %{q}_b1r, i32 %{q}_by\n  %{q}_b64 = zext i32 %{q}_by to i64\n  %{q}_b1 = zext i32 %{q}_b1c to i64\n" + _air_gep_load("i8", bp8, f"%{q}_b64", f"%{q}_p0", f"%{q}_r0", 1) + "\n" + _air_gep_load("i8", bp8, f"%{q}_b1", f"%{q}_p1", f"%{q}_r1", 1) + f"\n  %{q}_z0 = zext i8 %{q}_r0 to i32\n  %{q}_z1 = zext i8 %{q}_r1 to i32\n  %{q}_z1s = shl i32 %{q}_z1, 8\n  %{q}_w = or i32 %{q}_z0, %{q}_z1s\n  %{q}_x0 = lshr i32 %{q}_w, %{q}_s0\n  {va} = and i32 %{q}_x0, {vm}\n  {vb} = add i32 {va}, 0")
        elif pk in ("packed_b1", "packed_b2"):
            bp8 = self._ptr_as(op.buf_name, "i8", f"{q}_b8", out)
            sb, lm, sm, bw, vm = (2, 3, 1, 1, 1) if pk == "packed_b1" else (1, 1, 2, 2, 3)
            out.append(f"  %{q}_by = lshr i32 {lv}, {sb}\n  %{q}_by64 = zext i32 %{q}_by to i64\n" + _air_gep_load("i8", bp8, f"%{q}_by64", f"%{q}_p", f"%{q}_byte", 1) + f"\n  %{q}_u = zext i8 %{q}_byte to i32\n  %{q}_m = and i32 {lv}, {lm}\n  %{q}_s0 = shl i32 %{q}_m, {sm}\n  %{q}_s1 = add nuw i32 %{q}_s0, {bw}\n  %{q}_r0 = lshr i32 %{q}_u, %{q}_s0\n  %{q}_r1 = lshr i32 %{q}_u, %{q}_s1\n  {va} = and i32 %{q}_r0, {vm}\n  {vb} = and i32 %{q}_r1, {vm}")
        elif pk == "packed_b3":
            bp8 = self._ptr_as(op.buf_name, "i8", f"{q}_b8", out)
            out.append(f"  %{q}_bt = mul nuw i32 {lv}, 6\n  %{q}_by = lshr i32 %{q}_bt, 3\n  %{q}_s0 = and i32 %{q}_bt, 7\n  %{q}_s1 = add nuw i32 %{q}_s0, 3\n  %{q}_b64 = zext i32 %{q}_by to i64\n  %{q}_b1 = add nuw i64 %{q}_b64, 1\n" + _air_gep_load("i8", bp8, f"%{q}_b64", f"%{q}_p0", f"%{q}_r0", 1) + "\n" + _air_gep_load("i8", bp8, f"%{q}_b1", f"%{q}_p1", f"%{q}_r1", 1) + f"\n  %{q}_z0 = zext i8 %{q}_r0 to i32\n  %{q}_z1 = zext i8 %{q}_r1 to i32\n  %{q}_z1s = shl i32 %{q}_z1, 8\n  %{q}_w = or i32 %{q}_z0, %{q}_z1s\n  %{q}_x0 = lshr i32 %{q}_w, %{q}_s0\n  %{q}_x1 = lshr i32 %{q}_w, %{q}_s1\n  {va} = and i32 %{q}_x0, 7\n  {vb} = and i32 %{q}_x1, 7")
        elif pk == "nibble":
            bp8 = self._ptr_as(op.buf_name, "i8", f"{q}_b8", out)
            out.append(_air_gep_load("i8", bp8, f"%{p}_lane64", f"%{q}_p", f"%{q}_byte", 1) + f"\n  %{q}_u = zext i8 %{q}_byte to i32\n  {va} = and i32 %{q}_u, 15\n  %{q}_h = lshr i32 %{q}_u, 4\n  {vb} = and i32 %{q}_h, 15")
        elif pk == "packed6_3w8l":
            p16 = self._ptr_as(op.buf_name, "i16", f"{q}_b16", out)
            out.append(
                f"  %{q}_q = and i32 {lv}, 3\n  %{q}_g = lshr i32 {lv}, 2\n  %{q}_rd = icmp ult i32 %{q}_q, 3\n  br i1 %{q}_rd, label %{q}_rdo, label %{q}_rdz\n"
                f"{q}_rdo:\n  %{q}_g3 = mul nuw i32 %{q}_g, 3\n  %{q}_o16 = add nuw i32 %{q}_g3, %{q}_q\n  %{q}_o64 = zext i32 %{q}_o16 to i64\n"
                + _air_gep_load("i16", p16, f"%{q}_o64", f"%{q}_sp16", f"%{q}_h16", 2, coherent=False)
                + f"\n  %{q}_h32 = zext i16 %{q}_h16 to i32\n  br label %{q}_rdm\n{q}_rdz:\n  br label %{q}_rdm\n{q}_rdm:\n"
                f"  %{q}_hv = phi i32 [ %{q}_h32, %{q}_rdo ], [ 0, %{q}_rdz ]"
            )
            hx1 = _air_simd_xor_u16(f"%{q}_hv", 1, f"{q}_x1", out)
            hx3 = _air_simd_xor_u16(hx1, 2, f"{q}_x3", out)
            out.append(
                f"  %{q}_p0 = and i32 %{q}_hv, 4095\n  %{q}_p1a = lshr i32 {hx1}, 12\n  %{q}_p1b = and i32 %{q}_hv, 255\n"
                f"  %{q}_p1bs = shl nuw i32 %{q}_p1b, 4\n  %{q}_p1 = or i32 %{q}_p1a, %{q}_p1bs\n"
                f"  %{q}_p2a = lshr i32 {hx3}, 8\n  %{q}_p2b = and i32 %{q}_hv, 15\n  %{q}_p2bs = shl nuw i32 %{q}_p2b, 8\n"
                f"  %{q}_p2 = or i32 %{q}_p2a, %{q}_p2bs\n  %{q}_p3 = lshr i32 {hx1}, 4\n"
                f"  %{q}_is0 = icmp eq i32 %{q}_q, 0\n  %{q}_is1 = icmp eq i32 %{q}_q, 1\n  %{q}_is2 = icmp eq i32 %{q}_q, 2\n"
                f"  %{q}_p23 = select i1 %{q}_is2, i32 %{q}_p2, i32 %{q}_p3\n  %{q}_p123 = select i1 %{q}_is1, i32 %{q}_p1, i32 %{q}_p23\n"
                f"  %{q}_pv = select i1 %{q}_is0, i32 %{q}_p0, i32 %{q}_p123\n  {va} = and i32 %{q}_pv, 63\n  %{q}_u1s = lshr i32 %{q}_pv, 6\n  {vb} = and i32 %{q}_u1s, 63"
            )
        else:
            ty, al = ("i8", 1) if pk == "byte" else (("i16", 2) if pk == "u16" else ("i32", 4))
            bp = self._ptr_as(op.buf_name, ty, f"{q}_bt", out)
            for i, v, ls in ((0, va, f"%{p}_lane2_64"), (1, vb, f"%{p}_lane2_1_64")):
                cvt = f"add i32 %{q}_r{i}, 0" if ty == "i32" else f"zext {ty} %{q}_r{i} to i32"
                out.append(_air_gep_load(ty, bp, ls, f"%{q}_p{i}", f"%{q}_r{i}", al) + f"\n  {v} = {cvt}")
        return (va, vb)

    def _lut_indices(self, sa: str, sb: str, gd: int, q: str, out: list[str]) -> tuple[str, str]:
        if gd <= 1:
            out.append(f"  %{q}_i0 = zext i32 {sa} to i64\n  %{q}_i1 = zext i32 {sb} to i64")
            return (f"%{q}_i0", f"%{q}_i1")
        gd_sh = gd.bit_length() - 1
        if gd == 2:
            out.append(f"  %{q}_gb = shl nuw i32 {sa}, 1\n  %{q}_i0 = zext i32 %{q}_gb to i64\n  %{q}_i1 = or i64 %{q}_i0, 1")
        else:
            out.append(f"  %{q}_gb = shl nuw i32 {sa}, {gd_sh}\n  %{q}_sg = and i32 {self.lane_var}, {(gd // 2) - 1}\n  %{q}_se = shl nuw i32 %{q}_sg, 1\n  %{q}_e0 = or i32 %{q}_gb, %{q}_se\n  %{q}_i0 = zext i32 %{q}_e0 to i64\n  %{q}_i1 = or i64 %{q}_i0, 1")
        return (f"%{q}_i0", f"%{q}_i1")

    def _deq(self, op: DequantAtomOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        sa, sb, va, vb, ak, gd = src[0], src[1], f"%{q}_a", f"%{q}_b", op.atom_kind, max(1, int(op.group_dim))
        if self.codomain == "i8":
            if ak == "ZERO": out.append(f"  {va} = add i8 0, 0\n  {vb} = add i8 0, 0")
            elif ak == "LUT_I8" and op.lut_buf:
                tg_ptr = self.tg_lut_bufs.get(op.lut_buf)
                as_s, ps = ("addrspace(3)", tg_ptr) if tg_ptr else ("addrspace(1)", self._ptr_as(op.lut_buf, "i8", f"{q}_l8", out))
                i0, i1 = self._lut_indices(sa, sb, gd, q, out)
                for i, ix, v in ((0, i0, va), (1, i1, vb)):
                    out.append(_air_gep_load("i8", ps, ix, f"%{q}_lp{i}", v, 1, as_s))
            elif ak == "LUT16" and op.lut_buf:
                tg_ptr = self.tg_lut_bufs.get(op.lut_buf)
                as_s, ps = ("addrspace(3)", tg_ptr) if tg_ptr else ("addrspace(1)", self._ptr_as(op.lut_buf, "float", f"{q}_lf", out))
                i0, i1 = self._lut_indices(sa, sb, gd, q, out)
                for i, ix, v in ((0, i0, va), (1, i1, vb)):
                    out.append(_air_gep_load("float", ps, ix, f"%{q}_lp{i}", f"%{q}_lf{i}", 4, as_s) + f"\n  %{q}_li{i} = fptosi float %{q}_lf{i} to i32\n  %{q}_lo{i} = icmp slt i32 %{q}_li{i}, -128\n  %{q}_c0{i} = select i1 %{q}_lo{i}, i32 -128, i32 %{q}_li{i}\n  %{q}_hi{i} = icmp sgt i32 %{q}_c0{i}, 127\n  %{q}_c1{i} = select i1 %{q}_hi{i}, i32 127, i32 %{q}_c0{i}\n  {v} = trunc i32 %{q}_c1{i} to i8")
            elif ak in ("LATTICE_E8_I8", "LATTICE_D4_I8") and op.coset_buf:
                cp = self._ptr_as(op.coset_buf, "i8", f"{q}_cs", out)
                out.append(f"  %{q}_ci = lshr i32 {self.lane_var}, {2 if ak == 'LATTICE_E8_I8' else 1}\n  %{q}_ci64 = zext i32 %{q}_ci to i64\n" + _air_gep_load("i8", cp, f"%{q}_ci64", f"%{q}_cp", f"%{q}_cb", 1) + f"\n  %{q}_m = and i8 %{q}_cb, 1\n  {va} = xor i8 {sa}, %{q}_m\n  {vb} = xor i8 {sb}, %{q}_m")
            elif ak in ("RANS_I8", "MEALY_RANS_I8") and op.rans_lut_buf and op.rans_state_buf:
                rsp = self._ptr_as(op.rans_state_buf, "i32", f"{q}_rs", out)
                rlp = self._ptr_as(op.rans_lut_buf, "i32", f"{q}_rl", out)
                out.append(_air_gep_load("i32", rsp, f"%{p}_lane64", f"%{q}_sp", f"%{q}_st", 4) + f"\n  %{q}_sl = and i32 %{q}_st, 1023\n  %{q}_s64 = zext i32 %{q}_sl to i64\n" + _air_gep_load("i32", rlp, f"%{q}_s64", f"%{q}_lp", f"%{q}_en", 4) + f"\n  {va} = trunc i32 %{q}_en to i8\n  %{q}_e2 = lshr i32 %{q}_en, 8\n  {vb} = trunc i32 %{q}_e2 to i8")
            elif ak in ("INT8", "MIXED_RADIX_I8"): out.append(f"  {va} = trunc i32 {sa} to i8\n  {vb} = trunc i32 {sb} to i8")
            elif ak == "INT4":
                for i, s, v in ((0, sa, va), (1, sb, vb)): out.append(f"  %{q}_s{i} = shl i32 {s}, 28\n  %{q}_x{i} = ashr i32 %{q}_s{i}, 28\n  {v} = trunc i32 %{q}_x{i} to i8")
            elif ak == "INT6": out.append(f"  %{q}_c0 = add i32 {sa}, {op.bias}\n  {va} = trunc i32 %{q}_c0 to i8\n  %{q}_c1 = add i32 {sb}, {op.bias}\n  {vb} = trunc i32 %{q}_c1 to i8")
            elif ak == "NVFP4":
                for i, s, v in ((0, sa, va), (1, sb, vb)):
                    out.append(f"  %{q}_mg{i} = and i32 {s}, 7\n  %{q}_ng{i} = and i32 {s}, 8\n  %{q}_in{i} = icmp ne i32 %{q}_ng{i}, 0\n  %{q}_sh{i} = shl i32 %{q}_mg{i}, 2\n  %{q}_en{i} = lshr i32 {0xC8643210}, %{q}_sh{i}\n  %{q}_h{i} = and i32 %{q}_en{i}, 15\n  %{q}_nh{i} = sub nsw i32 0, %{q}_h{i}\n  %{q}_sv{i} = select i1 %{q}_in{i}, i32 %{q}_nh{i}, i32 %{q}_h{i}\n  {v} = trunc i32 %{q}_sv{i} to i8")
            else: raise NotImplementedError(f"DequantAtomOp(atom_kind={ak!r}) cannot be lowered in CodecAirVisitor(codomain='i8')")
            return (va, vb)
        if ak == "ZERO": out.append(f"  {va} = fadd fast float 0.000000e+00, 0.000000e+00\n  {vb} = fadd fast float 0.000000e+00, 0.000000e+00")
        elif ak == "NVFP4": out.append(_air_e2m1(sa, va, f"{q}_a") + "\n" + _air_e2m1(sb, vb, f"{q}_b"))
        elif ak == "MXFP8": out.append(_air_e4m3(sa, va, f"{q}_a") + "\n" + _air_e4m3(sb, vb, f"{q}_b"))
        elif ak in ("INT8", "MIXED_RADIX_I8", "INT4"):
            sh = 28 if ak == "INT4" else 24
            for i, s, v in ((0, sa, va), (1, sb, vb)): out.append(f"  %{q}_s{i} = shl i32 {s}, {sh}\n  %{q}_x{i} = ashr i32 %{q}_s{i}, {sh}\n  {v} = sitofp i32 %{q}_x{i} to float")
        elif ak == "INT6": out.append(f"  %{q}_c0 = add i32 {sa}, {op.bias}\n  {va} = sitofp i32 %{q}_c0 to float\n  %{q}_c1 = add i32 {sb}, {op.bias}\n  {vb} = sitofp i32 %{q}_c1 to float")
        elif ak == "BF16": out.append(f"  %{q}_s0 = shl i32 {sa}, 16\n  {va} = bitcast i32 %{q}_s0 to float\n  %{q}_s1 = shl i32 {sb}, 16\n  {vb} = bitcast i32 %{q}_s1 to float")
        elif ak == "FP32": out.append(f"  {va} = bitcast i32 {sa} to float\n  {vb} = bitcast i32 {sb} to float")
        elif ak in ("LUT16", "LUT_I8") and op.lut_buf:
            tg_ptr = self.tg_lut_bufs.get(op.lut_buf)
            as_s, ps = ("addrspace(3)", tg_ptr) if tg_ptr else ("addrspace(1)", self._ptr_as(op.lut_buf, "i8" if ak == "LUT_I8" else "float", f"{q}_lb", out))
            i0, i1 = self._lut_indices(sa, sb, gd, q, out)
            for i, ix, v in ((0, i0, va), (1, i1, vb)):
                if ak == "LUT_I8": out.append(_air_gep_load("i8", ps, ix, f"%{q}_lp{i}", f"%{q}_lv{i}", 1, as_s) + f"\n  {v} = sitofp i8 %{q}_lv{i} to float")
                else: out.append(_air_gep_load("float", ps, ix, f"%{q}_lp{i}", v, 4, as_s))
        elif ak in ("LUT16", "LUT_I8") and not op.lut_buf:
            if int(op.lut_entries) == 4:
                h0, h1 = _air_f32_hex(_LLOYD_MAX_G4_MAG[0]), _air_f32_hex(_LLOYD_MAX_G4_MAG[1])
                for i, s, v in ((0, sa, va), (1, sb, vb)):
                    out.append(
                        f"  %{q}_g4n{i} = icmp ult i32 {s}, 2\n  %{q}_g4m0{i} = sub i32 1, {s}\n  %{q}_g4m1{i} = sub i32 {s}, 2\n"
                        f"  %{q}_g4m{i} = select i1 %{q}_g4n{i}, i32 %{q}_g4m0{i}, i32 %{q}_g4m1{i}\n  %{q}_g4hi{i} = icmp ne i32 %{q}_g4m{i}, 0\n"
                        f"  %{q}_g4v{i} = select i1 %{q}_g4hi{i}, float {h1}, float {h0}\n  %{q}_g4nv{i} = fneg float %{q}_g4v{i}\n"
                        f"  {v} = select i1 %{q}_g4n{i}, float %{q}_g4nv{i}, float %{q}_g4v{i}"
                    )
            else:
                da = _air_sym_lut16_decode(sa, _LLOYD_MAX_G16_MAG, f"{q}_da", out, sign_mag=False)
                db = _air_sym_lut16_decode(sb, _LLOYD_MAX_G16_MAG, f"{q}_db", out, sign_mag=False)
                return (da, db)
        else: out.append(f"  {va} = sitofp i32 {sa} to float\n  {vb} = sitofp i32 {sb} to float")
        return (va, vb)

    def _scale(self, op: ScaleApplyOp, src: tuple[str, str], q: str, out: list[str]) -> tuple[str, str]:
        if self.codomain == "i8":
            has_blk, has_glob = bool(op.scale_buf and op.scale_fmt != "none"), bool(op.row_scale_buf and op.global_scale_mode != "none")
            if not has_blk and not has_glob: return src
            if self.defer_row_scale and not has_blk and op.global_scale_mode == "row_f32":
                out.append(f"  ; deferred epilogue row_f32 scale %{op.row_scale_buf}"); return src
            if self.defer_blk_scale and op.scale_fmt in ("fp16", "none"):
                out.append(f"  ; deferred row-folded scale ({op.scale_fmt})"); return src
            raise NotImplementedError(f"ScaleApplyOp(scale_fmt={op.scale_fmt!r}, global_scale_mode={op.global_scale_mode!r}) cannot be lowered in CodecAirVisitor(codomain='i8')")
        sc, lv = "1.000000e+00", self.lane_var
        if op.scale_buf and op.scale_fmt != "none":
            if self.coherent:
                if op.scale_fmt == "fp16":
                    sp16 = self._ptr_as(op.scale_buf, "i16", f"{q}_sc16", out)
                    out.append(
                        f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_sld, label %{q}_slz\n"
                        f"{q}_sld:\n" + _air_gep_load("i16", sp16, "0", f"%{q}_sp", f"%{q}_su", 2, coherent=True)
                        + f"\n  %{q}_sh = bitcast i16 %{q}_su to half\n  %{q}_sf0 = fpext half %{q}_sh to float\n  br label %{q}_slm\n"
                        f"{q}_slz:\n  br label %{q}_slm\n{q}_slm:\n"
                        f"  %{q}_spv = phi float [ %{q}_sf0, %{q}_sld ], [ 0.000000e+00, %{q}_slz ]\n"
                        f"  %{q}_sf = call fast float @air.simd_sum.f32(float %{q}_spv)"
                    )
                elif op.scale_fmt == "e4m3":
                    sp32 = self._ptr_as(op.scale_buf, "i32", f"{q}_sc32", out)
                    out.append(
                        _air_gep_load("i32", sp32, "0", f"%{q}_sp", f"%{q}_sw", 4, coherent=True)
                        + f"\n  %{q}_si = lshr i32 {lv}, 3\n  %{q}_ss = shl nuw i32 %{q}_si, 3\n  %{q}_sr = lshr i32 %{q}_sw, %{q}_ss\n  %{q}_su = and i32 %{q}_sr, 255\n"
                        + _air_e4m3(f"%{q}_su", f"%{q}_sf", f"{q}_sc")
                    )
                elif op.scale_fmt == "e8m0":
                    sp16 = self._ptr_as(op.scale_buf, "i16", f"{q}_sc16", out)
                    out.append(
                        _air_gep_load("i16", sp16, "0", f"%{q}_sp", f"%{q}_sw16", 2, coherent=True)
                        + f"\n  %{q}_sw = zext i16 %{q}_sw16 to i32\n  %{q}_si = lshr i32 {lv}, 4\n  %{q}_ss = shl nuw i32 %{q}_si, 3\n"
                        + f"  %{q}_sr = lshr i32 %{q}_sw, %{q}_ss\n  %{q}_su = and i32 %{q}_sr, 255\n  %{q}_sl = shl i32 %{q}_su, 23\n  %{q}_sf = bitcast i32 %{q}_sl to float"
                    )
                else:
                    sp32 = self._ptr_as(op.scale_buf, "i32", f"{q}_sc32", out)
                    out.append(
                        f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_sld, label %{q}_slz\n"
                        f"{q}_sld:\n" + _air_gep_load("i32", sp32, "0", f"%{q}_sp", f"%{q}_su", 4, coherent=True)
                        + f"\n  %{q}_sf0 = bitcast i32 %{q}_su to float\n  br label %{q}_slm\n"
                        f"{q}_slz:\n  br label %{q}_slm\n{q}_slm:\n"
                        f"  %{q}_spv = phi float [ %{q}_sf0, %{q}_sld ], [ 0.000000e+00, %{q}_slz ]\n"
                        f"  %{q}_sf = call fast float @air.simd_sum.f32(float %{q}_spv)"
                    )
                sc = f"%{q}_sf"
            else:
                idx = "0"
                if op.block_size in (16, 32):
                    out.append(f"  %{q}_si = lshr i32 {lv}, {3 if op.block_size == 16 else 4}\n  %{q}_si64 = zext i32 %{q}_si to i64"); idx = f"%{q}_si64"
                if op.scale_fmt == "fp16":
                    sp = self._ptr_as(op.scale_buf, "half", f"{q}_sh", out)
                    out.append(_air_gep_load("half", sp, idx, f"%{q}_sp", f"%{q}_shv", 2) + f"\n  %{q}_sf = fpext half %{q}_shv to float")
                elif op.scale_fmt == "e4m3":
                    sp = self._ptr_as(op.scale_buf, "i8", f"{q}_sb", out)
                    out.append(_air_gep_load("i8", sp, idx, f"%{q}_sp", f"%{q}_sbv", 1) + f"\n  %{q}_su = zext i8 %{q}_sbv to i32\n" + _air_e4m3(f"%{q}_su", f"%{q}_sf", f"{q}_sc"))
                elif op.scale_fmt == "e8m0":
                    sp = self._ptr_as(op.scale_buf, "i8", f"{q}_sb", out)
                    out.append(_air_gep_load("i8", sp, idx, f"%{q}_sp", f"%{q}_sbv", 1) + f"\n  %{q}_su = zext i8 %{q}_sbv to i32\n  %{q}_sl = shl i32 %{q}_su, 23\n  %{q}_sf = bitcast i32 %{q}_sl to float")
                else:
                    sp = self._ptr_as(op.scale_buf, "float", f"{q}_sfp", out)
                    out.append(_air_gep_load("float", sp, idx, f"%{q}_sp", f"%{q}_sf", 4))
                sc = f"%{q}_sf"
        if op.row_scale_buf and op.global_scale_mode != "none":
            if self.coherent:
                gp32 = self._ptr_as(op.row_scale_buf, "i32", f"{q}_g32", out)
                out.append(
                    f"  %{q}_gl0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_gl0, label %{q}_gld, label %{q}_glz\n"
                    f"{q}_gld:\n" + _air_gep_load("i32", gp32, "0", f"%{q}_gp", f"%{q}_gu", 4, coherent=True)
                    + f"\n  %{q}_gf0 = bitcast i32 %{q}_gu to float\n  br label %{q}_glm\n"
                    f"{q}_glz:\n  br label %{q}_glm\n{q}_glm:\n"
                    f"  %{q}_gpv = phi float [ %{q}_gf0, %{q}_gld ], [ 0.000000e+00, %{q}_glz ]\n"
                    f"  %{q}_gs = call fast float @air.simd_sum.f32(float %{q}_gpv)"
                )
            else:
                gp = self._ptr_as(op.row_scale_buf, "float", f"{q}_gf", out)
                out.append(f"  %{q}_gs = load float, float addrspace(1)* {gp}, align 4")
            if sc != "1.000000e+00": out.append(f"  %{q}_tot = fmul fast float {sc}, %{q}_gs"); sc = f"%{q}_tot"
            else: sc = f"%{q}_gs"
        if sc == "1.000000e+00": return src
        out.append(f"  %{q}_a = fmul fast float {src[0]}, {sc}\n  %{q}_b = fmul fast float {src[1]}, {sc}")
        return (f"%{q}_a", f"%{q}_b")

    def _diag(self, op: DiagonalGaugeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if op.folded_into_norm: return src
        if self.codomain == "i8": raise NotImplementedError(f"Unfolded DiagonalGaugeOp(diag_buf={op.diag_buf!r}) cannot be lowered in CodecAirVisitor(codomain='i8')")
        op_s, dp = ("fdiv fast" if op.inverse else "fmul fast"), self._ptr_as(op.diag_buf, "float", f"{q}_dg", out)
        for i, s, v, ls in ((0, src[0], f"%{q}_a", f"%{p}_lane2_64"), (1, src[1], f"%{q}_b", f"%{p}_lane2_1_64")):
            out.append(_air_gep_load("float", dp, ls, f"%{q}_dp{i}", f"%{q}_dv{i}", 4) + f"\n  {v} = {op_s} float {s}, %{q}_dv{i}")
        return (f"%{q}_a", f"%{q}_b")

    def _ortho(self, op: OrthoTransformOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if self.codomain == "i8": raise NotImplementedError(f"OrthoTransformOp(kind={op.kind!r}) cannot be lowered in CodecAirVisitor(codomain='i8')")
        if op.kind not in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"): raise NotImplementedError(f"Unsupported OrthoTransformOp(kind={op.kind!r}) in CodecAirVisitor")
        a, b = src
        def _rad(x: str, y: str, sp: str) -> tuple[str, str]:
            m = op.rad_sign_mask & _MASK64
            out.append(f"  %{sp}_ba = lshr i64 {m}, %{p}_lane2_64\n  %{sp}_na = trunc i64 %{sp}_ba to i1\n  %{sp}_fa = fneg float {x}\n  %{sp}_oa = select i1 %{sp}_na, float %{sp}_fa, float {x}\n  %{sp}_bb = lshr i64 {m}, %{p}_lane2_1_64\n  %{sp}_nb = trunc i64 %{sp}_bb to i1\n  %{sp}_fb = fneg float {y}\n  %{sp}_ob = select i1 %{sp}_nb, float %{sp}_fb, float {y}")
            return (f"%{sp}_oa", f"%{sp}_ob")
        if op.apply_pre_sign and op.rad_sign_mask: a, b = _rad(a, b, f"{q}_pre")
        out.append(f"  %{q}_s0a = fadd fast float {a}, {b}\n  %{q}_s0b = fsub fast float {a}, {b}")
        ca, cb = f"%{q}_s0a", f"%{q}_s0b"
        for i, mask in enumerate((1, 2, 4, 8, 16), start=1):
            out.append(f"  %{q}_pa{i} = call float @air.simd_shuffle_xor.f32(float {ca}, i16 {mask})\n  %{q}_pb{i} = call float @air.simd_shuffle_xor.f32(float {cb}, i16 {mask})\n  %{q}_bt{i} = and i32 {self.lane_var}, {mask}\n  %{q}_hi{i} = icmp ne i32 %{q}_bt{i}, 0\n  %{q}_da{i} = fsub fast float %{q}_pa{i}, {ca}\n  %{q}_sa{i} = fadd fast float {ca}, %{q}_pa{i}\n  %{q}_db{i} = fsub fast float %{q}_pb{i}, {cb}\n  %{q}_sb{i} = fadd fast float {cb}, %{q}_pb{i}\n  %{q}_na{i} = select i1 %{q}_hi{i}, float %{q}_da{i}, float %{q}_sa{i}\n  %{q}_nb{i} = select i1 %{q}_hi{i}, float %{q}_db{i}, float %{q}_sb{i}")
            ca, cb = f"%{q}_na{i}", f"%{q}_nb{i}"
        out.append(f"  %{q}_oa = fmul fast float {ca}, 1.250000e-01\n  %{q}_ob = fmul fast float {cb}, 1.250000e-01")
        return _rad(f"%{q}_oa", f"%{q}_ob", f"{q}_post") if (op.apply_post_sign and op.rad_sign_mask) else (f"%{q}_oa", f"%{q}_ob")

    def _combine(self, op: CombineStrataOp, srcs: list[tuple[str, str]], p: str, q: str, out: list[str]) -> tuple[str, str]:
        if not srcs: return ("0", "0") if self.codomain == "i8" else ("0.000000e+00", "0.000000e+00")
        ty, z = ("i8", "0") if self.codomain == "i8" else ("float", "0.000000e+00")
        if op.op == "select" and len(srcs) >= 2 and op.selector:
            out.append(f"  %{q}_sel = icmp ne i32 %{op.selector}, 0\n  %{q}_a = select i1 %{q}_sel, {ty} {srcs[0][0]}, {ty} {srcs[1][0]}\n  %{q}_b = select i1 %{q}_sel, {ty} {srcs[0][1]}, {ty} {srcs[1][1]}")
            return (f"%{q}_a", f"%{q}_b")
        if op.kind == "block_split" and op.stratum_ranges and len(op.stratum_ranges) == len(srcs):
            ca, cb = z, z
            for i, ((xa, xb), (lo, hi)) in enumerate(zip(srcs, op.stratum_ranges)):
                out.append(
                    f"  %{q}_r{i}_age = icmp uge i32 %{p}_lane2, {lo}\n  %{q}_r{i}_alt = icmp ult i32 %{p}_lane2, {hi}\n  %{q}_r{i}_ain = and i1 %{q}_r{i}_age, %{q}_r{i}_alt\n  %{q}_r{i}_a = select i1 %{q}_r{i}_ain, {ty} {xa}, {ty} {ca}\n"
                    f"  %{q}_r{i}_bge = icmp uge i32 %{p}_lane2_1, {lo}\n  %{q}_r{i}_blt = icmp ult i32 %{p}_lane2_1, {hi}\n  %{q}_r{i}_bin = and i1 %{q}_r{i}_bge, %{q}_r{i}_blt\n  %{q}_r{i}_b = select i1 %{q}_r{i}_bin, {ty} {xb}, {ty} {cb}"
                )
                ca, cb = f"%{q}_r{i}_a", f"%{q}_r{i}_b"
            return (ca, cb)
        if op.kind == "sparse_outlier" and op.sparse_k > 0 and op.sparse_idx_buf and op.sparse_val_buf:
            ca, cb, svdt, k = srcs[0][0], srcs[0][1], op.sparse_val_dtype, int(op.sparse_k)
            if self.coherent and self.codomain == "f32":
                if k <= 2:
                    ip16 = self._ptr_as(op.sparse_idx_buf, "i16", f"{q}_si16", out)
                    out.append(_air_gep_load("i16", ip16, "0", f"%{q}_ixp", f"%{q}_ix16", 2, coherent=True) + f"\n  %{q}_ixw = zext i16 %{q}_ix16 to i32")
                elif k <= 4:
                    ip32 = self._ptr_as(op.sparse_idx_buf, "i32", f"{q}_si32", out)
                    out.append(_air_gep_load("i32", ip32, "0", f"%{q}_ixp", f"%{q}_ixw", 4, coherent=True))
                else:
                    ip16 = self._ptr_as(op.sparse_idx_buf, "i16", f"{q}_si16", out)
                if svdt in ("fp8", "i8"):
                    if k <= 2:
                        vp16 = self._ptr_as(op.sparse_val_buf, "i16", f"{q}_sv16", out)
                        out.append(_air_gep_load("i16", vp16, "0", f"%{q}_vwp", f"%{q}_vw16", 2, coherent=True) + f"\n  %{q}_vww = zext i16 %{q}_vw16 to i32")
                    elif k <= 4:
                        vp32 = self._ptr_as(op.sparse_val_buf, "i32", f"{q}_sv32", out)
                        out.append(_air_gep_load("i32", vp32, "0", f"%{q}_vwp", f"%{q}_vww", 4, coherent=True))
                    else:
                        vp16 = self._ptr_as(op.sparse_val_buf, "i16", f"{q}_sv16", out)
                elif svdt == "f32":
                    vp32 = self._ptr_as(op.sparse_val_buf, "i32", f"{q}_sv32", out)
                else:
                    vp16 = self._ptr_as(op.sparse_val_buf, "i16", f"{q}_sv16", out)
                for si in range(k):
                    if k <= 4:
                        out.append(f"  %{q}_is{si} = lshr i32 %{q}_ixw, {si * 8}\n  %{q}_iu{si} = and i32 %{q}_is{si}, 255")
                    else:
                        out.append(_air_gep_load("i16", ip16, str(si // 2), f"%{q}_ip{si}", f"%{q}_ih{si}", 2, coherent=True) + f"\n  %{q}_iz{si} = zext i16 %{q}_ih{si} to i32\n  %{q}_is{si} = lshr i32 %{q}_iz{si}, {(si & 1) * 8}\n  %{q}_iu{si} = and i32 %{q}_is{si}, 255")
                    if svdt == "f32":
                        out.append(_air_gep_load("i32", vp32, str(si), f"%{q}_vp{si}", f"%{q}_vu{si}", 4, coherent=True) + f"\n  %{q}_vf{si} = bitcast i32 %{q}_vu{si} to float")
                    elif svdt in ("fp8", "i8"):
                        if k <= 4:
                            out.append(f"  %{q}_vs{si} = lshr i32 %{q}_vww, {si * 8}\n  %{q}_vu{si} = and i32 %{q}_vs{si}, 255")
                        else:
                            out.append(_air_gep_load("i16", vp16, str(si // 2), f"%{q}_vp{si}", f"%{q}_vh{si}", 2, coherent=True) + f"\n  %{q}_vz{si} = zext i16 %{q}_vh{si} to i32\n  %{q}_vs{si} = lshr i32 %{q}_vz{si}, {(si & 1) * 8}\n  %{q}_vu{si} = and i32 %{q}_vs{si}, 255")
                        if svdt == "fp8":
                            out.append(_air_e4m3(f"%{q}_vu{si}", f"%{q}_vf{si}", f"{q}_fp8_{si}"))
                        else:
                            out.append(f"  %{q}_vsh{si} = shl i32 %{q}_vu{si}, 24\n  %{q}_vsx{si} = ashr i32 %{q}_vsh{si}, 24\n  %{q}_vf{si} = sitofp i32 %{q}_vsx{si} to float")
                    else:
                        out.append(_air_gep_load("i16", vp16, str(si), f"%{q}_vp{si}", f"%{q}_vh{si}", 2, coherent=True) + f"\n  %{q}_vz{si} = zext i16 %{q}_vh{si} to i32\n  %{q}_vs{si} = shl i32 %{q}_vz{si}, 16\n  %{q}_vf{si} = bitcast i32 %{q}_vs{si} to float")
                    out.append(f"  %{q}_ma{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2\n  %{q}_mb{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2_1\n  %{q}_da{si} = select i1 %{q}_ma{si}, float %{q}_vf{si}, float 0.000000e+00\n  %{q}_db{si} = select i1 %{q}_mb{si}, float %{q}_vf{si}, float 0.000000e+00\n  %{q}_na{si} = fadd fast float {ca}, %{q}_da{si}\n  %{q}_nb{si} = fadd fast float {cb}, %{q}_db{si}")
                    ca, cb = f"%{q}_na{si}", f"%{q}_nb{si}"
                return (ca, cb)
            ip8 = self._ptr_as(op.sparse_idx_buf, "i8", f"{q}_si8", out)
            for si in range(k):
                out.append(_air_gep_load("i8", ip8, str(si), f"%{q}_ip{si}", f"%{q}_ib{si}", 1) + f"\n  %{q}_iu{si} = zext i8 %{q}_ib{si} to i32")
                if self.codomain == "i8":
                    vp8 = self._ptr_as(op.sparse_val_buf, "i8", f"{q}_sv8_{si}", out)
                    out.append(_air_gep_load("i8", vp8, str(si), f"%{q}_vp{si}", f"%{q}_vv{si}", 1) + f"\n  %{q}_ma{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2\n  %{q}_mb{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2_1\n  %{q}_da{si} = select i1 %{q}_ma{si}, i8 %{q}_vv{si}, i8 0\n  %{q}_db{si} = select i1 %{q}_mb{si}, i8 %{q}_vv{si}, i8 0\n" + self._add_i8(ca, f"%{q}_da{si}", f"%{q}_na{si}", f"{q}_sa{si}", saturate=bool(op.saturate_i8)) + "\n" + self._add_i8(cb, f"%{q}_db{si}", f"%{q}_nb{si}", f"{q}_sb{si}", saturate=bool(op.saturate_i8)))
                else:
                    if svdt == "f32":
                        vp = self._ptr_as(op.sparse_val_buf, "float", f"{q}_svf_{si}", out)
                        out.append(_air_gep_load("float", vp, str(si), f"%{q}_vp{si}", f"%{q}_vf{si}", 4))
                    elif svdt == "i8":
                        vp = self._ptr_as(op.sparse_val_buf, "i8", f"{q}_sv8_{si}", out)
                        out.append(_air_gep_load("i8", vp, str(si), f"%{q}_vp{si}", f"%{q}_vb{si}", 1) + f"\n  %{q}_vf{si} = sitofp i8 %{q}_vb{si} to float")
                    elif svdt == "fp8":
                        vp = self._ptr_as(op.sparse_val_buf, "i8", f"{q}_sv8_{si}", out)
                        out.append(_air_gep_load("i8", vp, str(si), f"%{q}_vp{si}", f"%{q}_vb{si}", 1) + f"\n  %{q}_vu{si} = zext i8 %{q}_vb{si} to i32\n" + _air_e4m3(f"%{q}_vu{si}", f"%{q}_vf{si}", f"{q}_fp8_{si}"))
                    else:
                        vp = self._ptr_as(op.sparse_val_buf, "i16", f"{q}_sv16_{si}", out)
                        out.append(_air_gep_load("i16", vp, str(si), f"%{q}_vp{si}", f"%{q}_vh{si}", 2) + f"\n  %{q}_vz{si} = zext i16 %{q}_vh{si} to i32\n  %{q}_vs{si} = shl i32 %{q}_vz{si}, 16\n  %{q}_vf{si} = bitcast i32 %{q}_vs{si} to float")
                    out.append(f"  %{q}_ma{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2\n  %{q}_mb{si} = icmp eq i32 %{q}_iu{si}, %{p}_lane2_1\n  %{q}_da{si} = select i1 %{q}_ma{si}, float %{q}_vf{si}, float 0.000000e+00\n  %{q}_db{si} = select i1 %{q}_mb{si}, float %{q}_vf{si}, float 0.000000e+00\n  %{q}_na{si} = fadd fast float {ca}, %{q}_da{si}\n  %{q}_nb{si} = fadd fast float {cb}, %{q}_db{si}")
                ca, cb = f"%{q}_na{si}", f"%{q}_nb{si}"
            return (ca, cb)
        if op.op == "fma":
            if self.codomain == "i8": raise NotImplementedError("CombineStrataOp(op='fma') cannot be lowered in CodecAirVisitor(codomain='i8')")
            if not op.residual_scale_buf or len(srcs) < 2: raise ValueError("CombineStrataOp(op='fma') requires residual_scale_buf and >=2 sources")
            rsp = self._ptr_as(op.residual_scale_buf, "float", f"{q}_rsf", out)
            out.append(f"  %{q}_rs = load float, float addrspace(1)* {rsp}, align 4\n  %{q}_fa = fmul fast float {srcs[1][0]}, %{q}_rs\n  %{q}_fb = fmul fast float {srcs[1][1]}, %{q}_rs\n  %{q}_s1a = fadd fast float {srcs[0][0]}, %{q}_fa\n  %{q}_s1b = fadd fast float {srcs[0][1]}, %{q}_fb")
            ca, cb = f"%{q}_s1a", f"%{q}_s1b"
            for i, (xa, xb) in enumerate(srcs[2:], start=2):
                out.append(f"  %{q}_s{i}a = fadd fast float {ca}, {xa}\n  %{q}_s{i}b = fadd fast float {cb}, {xb}"); ca, cb = f"%{q}_s{i}a", f"%{q}_s{i}b"
            return (ca, cb)
        if op.op != "add": raise NotImplementedError(f"Unsupported CombineStrataOp(op={op.op!r}) in CodecAirVisitor")
        ca, cb = srcs[0]
        for i, (xa, xb) in enumerate(srcs[1:], start=1):
            if self.codomain == "i8": out.append(self._add_i8(ca, xa, f"%{q}_s{i}a", f"{q}_s{i}a", saturate=bool(op.saturate_i8)) + "\n" + self._add_i8(cb, xb, f"%{q}_s{i}b", f"{q}_s{i}b", saturate=bool(op.saturate_i8)))
            else: out.append(f"  %{q}_s{i}a = fadd fast float {ca}, {xa}\n  %{q}_s{i}b = fadd fast float {cb}, {xb}")
            ca, cb = f"%{q}_s{i}a", f"%{q}_s{i}b"
        return (ca, cb)

    def _sp_select(self, op: SparseSelectOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        k, svdt, lv = int(op.sparse_k), op.val_dtype, self.lane_var
        if k <= 0:
            return src
        ca, cb = src
        idxs: list[str] = []
        vals: list[str] = []
        for si in range(k):
            t = f"{q}_s{si}"
            out.append(
                f"  %{t}_aa = call fast float @air.fast_fabs.f32(float {ca})\n"
                f"  %{t}_ab = call fast float @air.fast_fabs.f32(float {cb})\n"
                f"  %{t}_isb = fcmp fast ogt float %{t}_ab, %{t}_aa\n"
                f"  %{t}_mm = select i1 %{t}_isb, float %{t}_ab, float %{t}_aa\n"
                f"  %{t}_mi = select i1 %{t}_isb, i32 %{p}_lane2_1, i32 %{p}_lane2\n"
                f"  %{t}_mv = select i1 %{t}_isb, float {cb}, float {ca}\n"
                f"  %{t}_wm = call fast float @air.simd_max.f32(float %{t}_mm)\n"
                f"  %{t}_eqm = fcmp fast oge float %{t}_mm, %{t}_wm\n"
                f"  %{t}_tki = sub nuw i32 64, %{t}_mi\n"
                f"  %{t}_tkf = sitofp i32 %{t}_tki to float\n"
                f"  %{t}_ts = select i1 %{t}_eqm, float %{t}_tkf, float 0.000000e+00\n"
                f"  %{t}_wt = call fast float @air.simd_max.f32(float %{t}_ts)\n"
                f"  %{t}_teq = fcmp fast oeq float %{t}_ts, %{t}_wt\n"
                f"  %{t}_win = and i1 %{t}_eqm, %{t}_teq\n"
                f"  %{t}_mif = sitofp i32 %{t}_mi to float\n"
                f"  %{t}_wi0 = select i1 %{t}_win, float %{t}_mif, float 0.000000e+00\n"
                f"  %{t}_wif = call fast float @air.simd_sum.f32(float %{t}_wi0)\n"
                f"  %{t}_wir = call fast float @air.fast_rint.f32(float %{t}_wif)\n"
                f"  %{t}_wi = fptosi float %{t}_wir to i32\n"
                f"  %{t}_wv0 = select i1 %{t}_win, float %{t}_mv, float 0.000000e+00\n"
                f"  %{t}_wv = call fast float @air.simd_sum.f32(float %{t}_wv0)"
            )
            if svdt == "f32":
                out.append(f"  %{t}_enc = bitcast float %{t}_wv to i32")
                enc_v, rec_v = f"%{t}_enc", f"%{t}_wv"
            elif svdt == "fp8":
                enc_v, rec_v = _air_f32_to_e4m3(f"%{t}_wv", f"{t}_f8", out)
            elif svdt == "i8":
                out.append(
                    f"  %{t}_cl = call fast float @air.fast_clamp.f32(float %{t}_wv, float {_air_f32_hex(-128.0)}, float {_air_f32_hex(127.0)})\n"
                    f"  %{t}_rn = call fast float @air.fast_rint.f32(float %{t}_cl)\n"
                    f"  %{t}_qi = fptosi float %{t}_rn to i32\n  %{t}_enc = and i32 %{t}_qi, 255\n  %{t}_rec = sitofp i32 %{t}_qi to float"
                )
                enc_v, rec_v = f"%{t}_enc", f"%{t}_rec"
            else:
                out.append(
                    f"  %{t}_wb = bitcast float %{t}_wv to i32\n  %{t}_wlo = lshr i32 %{t}_wb, 16\n  %{t}_wlsb = and i32 %{t}_wlo, 1\n"
                    f"  %{t}_wr0 = add i32 %{t}_wb, 32767\n  %{t}_wr1 = add i32 %{t}_wr0, %{t}_wlsb\n"
                    f"  %{t}_enc = lshr i32 %{t}_wr1, 16\n  %{t}_rsh = shl i32 %{t}_enc, 16\n  %{t}_rec = bitcast i32 %{t}_rsh to float"
                )
                enc_v, rec_v = f"%{t}_enc", f"%{t}_rec"
            out.append(
                f"  %{t}_nb = xor i1 %{t}_isb, true\n  %{t}_ha = and i1 %{t}_win, %{t}_nb\n  %{t}_hb = and i1 %{t}_win, %{t}_isb\n"
                f"  %{t}_sa = fsub fast float {ca}, {rec_v}\n  %{t}_sb = fsub fast float {cb}, {rec_v}\n"
                f"  %{t}_na = select i1 %{t}_ha, float %{t}_sa, float {ca}\n  %{t}_nbv = select i1 %{t}_hb, float %{t}_sb, float {cb}"
            )
            ca, cb = f"%{t}_na", f"%{t}_nbv"
            idxs.append(f"%{t}_wi")
            vals.append(enc_v)
        out.append(f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_st, label %{q}_dn\n{q}_st:")
        if k <= 2:
            ip16 = self._ptr_as(op.idx_buf, "i16", f"{q}_ip16", out)
            if k == 1:
                out.append(f"  %{q}_iw16 = trunc i32 {idxs[0]} to i16")
            else:
                out.append(f"  %{q}_ih = shl i32 {idxs[1]}, 8\n  %{q}_iw32 = or i32 {idxs[0]}, %{q}_ih\n  %{q}_iw16 = trunc i32 %{q}_iw32 to i16")
            out.append(_air_gep_store("i16", f"%{q}_iw16", ip16, "0", f"%{q}_isp", 2, coherent=self.coherent))
        elif k <= 4:
            ip32 = self._ptr_as(op.idx_buf, "i32", f"{q}_ip32", out)
            acc = idxs[0]
            for si in range(1, k):
                out.append(f"  %{q}_ish{si} = shl i32 {idxs[si]}, {si * 8}\n  %{q}_iac{si} = or i32 {acc}, %{q}_ish{si}")
                acc = f"%{q}_iac{si}"
            out.append(_air_gep_store("i32", acc, ip32, "0", f"%{q}_isp", 4, coherent=self.coherent))
        else:
            ip16 = self._ptr_as(op.idx_buf, "i16", f"{q}_ip16", out)
            for wi in range((k + 1) // 2):
                lo_i = idxs[2 * wi]
                if 2 * wi + 1 < k:
                    out.append(f"  %{q}_ih{wi} = shl i32 {idxs[2 * wi + 1]}, 8\n  %{q}_iw{wi} = or i32 {lo_i}, %{q}_ih{wi}\n  %{q}_i16_{wi} = trunc i32 %{q}_iw{wi} to i16")
                else:
                    out.append(f"  %{q}_i16_{wi} = trunc i32 {lo_i} to i16")
                out.append(_air_gep_store("i16", f"%{q}_i16_{wi}", ip16, str(wi), f"%{q}_isp{wi}", 2, coherent=self.coherent))
        if svdt == "f32":
            vp32 = self._ptr_as(op.val_buf, "i32", f"{q}_vp32", out)
            for si, ev in enumerate(vals):
                out.append(_air_gep_store("i32", ev, vp32, str(si), f"%{q}_vsp{si}", 4, coherent=self.coherent))
        elif svdt in ("fp8", "i8"):
            if k <= 2:
                vp16 = self._ptr_as(op.val_buf, "i16", f"{q}_vp16", out)
                if k == 1:
                    out.append(f"  %{q}_vw16 = trunc i32 {vals[0]} to i16")
                else:
                    out.append(f"  %{q}_vh = shl i32 {vals[1]}, 8\n  %{q}_vw32 = or i32 {vals[0]}, %{q}_vh\n  %{q}_vw16 = trunc i32 %{q}_vw32 to i16")
                out.append(_air_gep_store("i16", f"%{q}_vw16", vp16, "0", f"%{q}_vsp", 2, coherent=self.coherent))
            elif k <= 4:
                vp32 = self._ptr_as(op.val_buf, "i32", f"{q}_vp32", out)
                acc = vals[0]
                for si in range(1, k):
                    out.append(f"  %{q}_vsh{si} = shl i32 {vals[si]}, {si * 8}\n  %{q}_vac{si} = or i32 {acc}, %{q}_vsh{si}")
                    acc = f"%{q}_vac{si}"
                out.append(_air_gep_store("i32", acc, vp32, "0", f"%{q}_vsp", 4, coherent=self.coherent))
            else:
                vp16 = self._ptr_as(op.val_buf, "i16", f"{q}_vp16", out)
                for wi in range((k + 1) // 2):
                    lo_v = vals[2 * wi]
                    if 2 * wi + 1 < k:
                        out.append(f"  %{q}_vh{wi} = shl i32 {vals[2 * wi + 1]}, 8\n  %{q}_vw{wi} = or i32 {lo_v}, %{q}_vh{wi}\n  %{q}_v16_{wi} = trunc i32 %{q}_vw{wi} to i16")
                    else:
                        out.append(f"  %{q}_v16_{wi} = trunc i32 {lo_v} to i16")
                    out.append(_air_gep_store("i16", f"%{q}_v16_{wi}", vp16, str(wi), f"%{q}_vsp{wi}", 2, coherent=self.coherent))
        else:
            vp16 = self._ptr_as(op.val_buf, "i16", f"{q}_vp16", out)
            for si, ev in enumerate(vals):
                out.append(f"  %{q}_v16_{si} = trunc i32 {ev} to i16\n" + _air_gep_store("i16", f"%{q}_v16_{si}", vp16, str(si), f"%{q}_vsp{si}", 2, coherent=self.coherent))
        out.append(f"  br label %{q}_dn\n{q}_dn:")
        return (ca, cb)

    def _emit_store_scale_blk64(self, sc_var: str, buf_name: str | None, scale_fmt: str, q: str, out: list[str]) -> str:
        if not buf_name or scale_fmt == "none":
            return sc_var
        lv = self.lane_var
        if scale_fmt == "fp16":
            out.append(
                f"  %{q}_sch = fptrunc float {sc_var} to half\n  %{q}_scu = bitcast half %{q}_sch to i16\n"
                f"  %{q}_screc = fpext half %{q}_sch to float\n  %{q}_sl0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_sl0, label %{q}_sst, label %{q}_sdn\n{q}_sst:"
            )
            sp16 = self._ptr_as(buf_name, "i16", f"{q}_sp16", out)
            out.append(_air_gep_store("i16", f"%{q}_scu", sp16, "0", f"%{q}_ssp", 2, coherent=self.coherent) + f"\n  br label %{q}_sdn\n{q}_sdn:")
            return f"%{q}_screc"
        out.append(f"  %{q}_scu = bitcast float {sc_var} to i32\n  %{q}_sl0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_sl0, label %{q}_sst, label %{q}_sdn\n{q}_sst:")
        sp32 = self._ptr_as(buf_name, "i32", f"{q}_sp32", out)
        out.append(_air_gep_store("i32", f"%{q}_scu", sp32, "0", f"%{q}_ssp", 4, coherent=self.coherent) + f"\n  br label %{q}_sdn\n{q}_sdn:")
        return sc_var

    def _emit_pack_store(self, ua: str, ub: str, out_buf: str, pk: str, p: str, q: str, out: list[str]) -> None:
        lv = self.lane_var
        if pk == "byte":
            out.append(f"  %{q}_b1s = shl nuw i32 {ub}, 8\n  %{q}_pk16 = or i32 {ua}, %{q}_b1s")
            hi16 = _air_simd_xor_u16(f"%{q}_pk16", 1, f"{q}_bx", out)
            out.append(f"  %{q}_ev = and i32 {lv}, 1\n  %{q}_wr = icmp eq i32 %{q}_ev, 0\n  br i1 %{q}_wr, label %{q}_wst, label %{q}_wdn\n{q}_wst:")
            p32 = self._ptr_as(out_buf, "i32", f"{q}_op32", out)
            out.append(
                f"  %{q}_hi32 = shl i32 {hi16}, 16\n  %{q}_w32 = or i32 %{q}_pk16, %{q}_hi32\n"
                f"  %{q}_wi = lshr i32 {lv}, 1\n  %{q}_w64 = zext i32 %{q}_wi to i64\n"
                + _air_gep_store("i32", f"%{q}_w32", p32, f"%{q}_w64", f"%{q}_wp", 4, coherent=self.coherent)
                + f"\n  br label %{q}_wdn\n{q}_wdn:"
            )
        elif pk == "nibble":
            out.append(f"  %{q}_n1s = shl nuw i32 {ub}, 4\n  %{q}_by = or i32 {ua}, %{q}_n1s")
            hi8 = _air_simd_xor_u16(f"%{q}_by", 1, f"{q}_nx", out)
            out.append(f"  %{q}_ev = and i32 {lv}, 1\n  %{q}_wr = icmp eq i32 %{q}_ev, 0\n  br i1 %{q}_wr, label %{q}_wst, label %{q}_wdn\n{q}_wst:")
            p16 = self._ptr_as(out_buf, "i16", f"{q}_op16", out)
            out.append(
                f"  %{q}_hi = shl nuw i32 {hi8}, 8\n  %{q}_w32 = or i32 %{q}_by, %{q}_hi\n  %{q}_w16 = trunc i32 %{q}_w32 to i16\n"
                f"  %{q}_wi = lshr i32 {lv}, 1\n  %{q}_w64 = zext i32 %{q}_wi to i64\n"
                + _air_gep_store("i16", f"%{q}_w16", p16, f"%{q}_w64", f"%{q}_wp", 2, coherent=self.coherent)
                + f"\n  br label %{q}_wdn\n{q}_wdn:"
            )
        elif pk == "packed_b2":
            out.append(f"  %{q}_t1s = shl nuw i32 {ub}, 2\n  %{q}_nib = or i32 {ua}, %{q}_t1s")
            n1 = _air_simd_xor_u16(f"%{q}_nib", 1, f"{q}_x1", out)
            out.append(f"  %{q}_n1s = shl nuw i32 {n1}, 4\n  %{q}_b01 = or i32 %{q}_nib, %{q}_n1s")
            b23 = _air_simd_xor_u16(f"%{q}_b01", 2, f"{q}_x2", out)
            out.append(f"  %{q}_q4 = and i32 {lv}, 3\n  %{q}_wr = icmp eq i32 %{q}_q4, 0\n  br i1 %{q}_wr, label %{q}_wst, label %{q}_wdn\n{q}_wst:")
            p16 = self._ptr_as(out_buf, "i16", f"{q}_op16", out)
            out.append(
                f"  %{q}_hi = shl nuw i32 {b23}, 8\n  %{q}_w32 = or i32 %{q}_b01, %{q}_hi\n  %{q}_w16 = trunc i32 %{q}_w32 to i16\n"
                f"  %{q}_wi = lshr i32 {lv}, 2\n  %{q}_w64 = zext i32 %{q}_wi to i64\n"
                + _air_gep_store("i16", f"%{q}_w16", p16, f"%{q}_w64", f"%{q}_wp", 2, coherent=self.coherent)
                + f"\n  br label %{q}_wdn\n{q}_wdn:"
            )
        elif pk == "packed6_3w8l":
            out.append(f"  %{q}_u1s = shl nuw i32 {ub}, 6\n  %{q}_pk = or i32 {ua}, %{q}_u1s")
            x1 = _air_simd_xor_u16(f"%{q}_pk", 1, f"{q}_x1", out)
            x3 = _air_simd_xor_u16(x1, 2, f"{q}_x3", out)
            out.append(
                f"  %{q}_q4 = and i32 {lv}, 3\n  %{q}_g4 = lshr i32 {lv}, 2\n"
                f"  %{q}_x1lo4 = and i32 {x1}, 15\n  %{q}_x1sh12 = shl nuw i32 %{q}_x1lo4, 12\n  %{q}_w0 = or i32 %{q}_pk, %{q}_x1sh12\n"
                f"  %{q}_pkhi8 = lshr i32 %{q}_pk, 4\n  %{q}_x3lo8 = and i32 {x3}, 255\n  %{q}_x3sh8 = shl nuw i32 %{q}_x3lo8, 8\n  %{q}_w1 = or i32 %{q}_pkhi8, %{q}_x3sh8\n"
                f"  %{q}_pkhi4 = lshr i32 %{q}_pk, 8\n  %{q}_x1sh4 = shl nuw i32 {x1}, 4\n  %{q}_w2 = or i32 %{q}_pkhi4, %{q}_x1sh4\n"
                f"  %{q}_is0 = icmp eq i32 %{q}_q4, 0\n  %{q}_is1 = icmp eq i32 %{q}_q4, 1\n"
                f"  %{q}_w12 = select i1 %{q}_is1, i32 %{q}_w1, i32 %{q}_w2\n  %{q}_w = select i1 %{q}_is0, i32 %{q}_w0, i32 %{q}_w12\n"
                f"  %{q}_wr = icmp ult i32 %{q}_q4, 3\n  br i1 %{q}_wr, label %{q}_wst, label %{q}_wdn\n{q}_wst:"
            )
            p16 = self._ptr_as(out_buf, "i16", f"{q}_op16", out)
            out.append(
                f"  %{q}_w16 = trunc i32 %{q}_w to i16\n  %{q}_g3 = mul nuw i32 %{q}_g4, 3\n  %{q}_o16 = add nuw i32 %{q}_g3, %{q}_q4\n"
                f"  %{q}_o64 = zext i32 %{q}_o16 to i64\n"
                + _air_gep_store("i16", f"%{q}_w16", p16, f"%{q}_o64", f"%{q}_wp", 2, coherent=self.coherent)
                + f"\n  br label %{q}_wdn\n{q}_wdn:"
            )
        elif pk == "u16":
            p16 = self._ptr_as(out_buf, "i16", f"{q}_op16", out)
            for i, u, ls in ((0, ua, f"%{p}_lane2_64"), (1, ub, f"%{p}_lane2_1_64")):
                out.append(f"  %{q}_t{i} = trunc i32 {u} to i16\n" + _air_gep_store("i16", f"%{q}_t{i}", p16, ls, f"%{q}_wp{i}", 2, coherent=self.coherent))
        else:
            p32 = self._ptr_as(out_buf, "i32", f"{q}_op32", out)
            for i, u, ls in ((0, ua, f"%{p}_lane2_64"), (1, ub, f"%{p}_lane2_1_64")):
                out.append(_air_gep_store("i32", u, p32, ls, f"%{q}_wp{i}", 4, coherent=self.coherent))

    def _qenc(self, op: QuantEncodeOp, src: tuple[str, str], p: str, q: str, out: list[str]) -> tuple[str, str]:
        sa, sb, ak, pk, lv = src[0], src[1], op.atom_kind, op.packing, self.lane_var
        if ak in ("INT8", "INT6", "INT4", "MIXED_RADIX_I8"):
            qmax, mask_bits, bias_add = (127.0, 255, 0) if ak in ("INT8", "MIXED_RADIX_I8") else ((31.0, 63, -int(op.bias)) if ak == "INT6" else (7.0, 15, 0))
            hqm, hmqm, hinv_qm = _air_f32_hex(qmax), _air_f32_hex(-qmax), _air_f32_hex(1.0 / qmax)
            out.append(
                f"  %{q}_aa = call fast float @air.fast_fabs.f32(float {sa})\n  %{q}_ab = call fast float @air.fast_fabs.f32(float {sb})\n"
                f"  %{q}_lm = call fast float @air.fast_fmax.f32(float %{q}_aa, float %{q}_ab)\n  %{q}_bm = call fast float @air.simd_max.f32(float %{q}_lm)\n"
                f"  %{q}_nz = fcmp fast ogt float %{q}_bm, {_air_f32_hex(1e-12)}\n  %{q}_bms = select i1 %{q}_nz, float %{q}_bm, float 1.000000e+00\n"
                f"  %{q}_sc = fmul fast float %{q}_bm, {hinv_qm}\n  %{q}_inv0 = fdiv fast float {hqm}, %{q}_bms\n  %{q}_inv = select i1 %{q}_nz, float %{q}_inv0, float 0.000000e+00"
            )
            sc_rec = self._emit_store_scale_blk64(f"%{q}_sc", op.scale_buf, op.scale_fmt, q, out)
            us: list[str] = []
            recs: list[str] = []
            for i, s in ((0, sa), (1, sb)):
                out.append(
                    f"  %{q}_m{i} = fmul fast float {s}, %{q}_inv\n  %{q}_c{i} = call fast float @air.fast_clamp.f32(float %{q}_m{i}, float {hmqm}, float {hqm})\n"
                    f"  %{q}_r{i} = call fast float @air.fast_rint.f32(float %{q}_c{i})\n  %{q}_qi{i} = fptosi float %{q}_r{i} to i32\n"
                    f"  %{q}_qb{i} = add i32 %{q}_qi{i}, {bias_add}\n  %{q}_u{i} = and i32 %{q}_qb{i}, {mask_bits}\n  %{q}_rec{i} = fmul fast float %{q}_r{i}, {sc_rec}"
                )
                us.append(f"%{q}_u{i}"); recs.append(f"%{q}_rec{i}")
            self._emit_pack_store(us[0], us[1], op.out_buf, pk, p, q, out)
            return (recs[0], recs[1])
        if ak in ("LUT16", "LUT_I8"):
            out.append(
                f"  %{q}_sq0 = fmul fast float {sa}, {sa}\n  %{q}_sq1 = fmul fast float {sb}, {sb}\n  %{q}_sq = fadd fast float %{q}_sq0, %{q}_sq1\n"
                f"  %{q}_ssq = call fast float @air.simd_sum.f32(float %{q}_sq)\n  %{q}_msq = fmul fast float %{q}_ssq, {_air_f32_hex(1.0 / 64.0)}\n"
                f"  %{q}_nz = fcmp fast ogt float %{q}_msq, {_air_f32_hex(1e-12)}\n  %{q}_msqs = select i1 %{q}_nz, float %{q}_msq, float 1.000000e+00\n"
                f"  %{q}_ir0 = call fast float @air.fast_rsqrt.f32(float %{q}_msqs)\n  %{q}_ir = select i1 %{q}_nz, float %{q}_ir0, float 0.000000e+00\n"
                f"  %{q}_sg0 = fmul fast float %{q}_msqs, %{q}_ir0\n  %{q}_sg = select i1 %{q}_nz, float %{q}_sg0, float 0.000000e+00\n"
                f"  %{q}_na = fmul fast float {sa}, %{q}_ir\n  %{q}_nb = fmul fast float {sb}, %{q}_ir"
            )
            sc_rec = self._emit_store_scale_blk64(f"%{q}_sg", op.scale_buf, op.scale_fmt, q, out)
            if int(op.lut_entries) == 4:
                hmid, h0, h1 = _air_f32_hex(_LLOYD_MAX_G4_MID), _air_f32_hex(_LLOYD_MAX_G4_MAG[0]), _air_f32_hex(_LLOYD_MAX_G4_MAG[1])
                us, lrs = [], []
                for i, nv in ((0, f"%{q}_na"), (1, f"%{q}_nb")):
                    out.append(
                        f"  %{q}_g4n{i} = fcmp fast olt float {nv}, 0.000000e+00\n  %{q}_g4a{i} = call fast float @air.fast_fabs.f32(float {nv})\n"
                        f"  %{q}_g4h{i} = fcmp fast ogt float %{q}_g4a{i}, {hmid}\n  %{q}_g4in{i} = select i1 %{q}_g4h{i}, i32 0, i32 1\n"
                        f"  %{q}_g4ip{i} = select i1 %{q}_g4h{i}, i32 3, i32 2\n  %{q}_u{i} = select i1 %{q}_g4n{i}, i32 %{q}_g4in{i}, i32 %{q}_g4ip{i}\n"
                        f"  %{q}_g4v{i} = select i1 %{q}_g4h{i}, float {h1}, float {h0}\n  %{q}_g4nv{i} = fneg float %{q}_g4v{i}\n"
                        f"  %{q}_lr{i} = select i1 %{q}_g4n{i}, float %{q}_g4nv{i}, float %{q}_g4v{i}"
                    )
                    us.append(f"%{q}_u{i}"); lrs.append(f"%{q}_lr{i}")
            else:
                ua, lra = _air_sym_lut16_encode(f"%{q}_na", _LLOYD_MAX_G16_MAG, _LLOYD_MAX_G16_MID, f"{q}_l0", out, sign_mag=False)
                ub, lrb = _air_sym_lut16_encode(f"%{q}_nb", _LLOYD_MAX_G16_MAG, _LLOYD_MAX_G16_MID, f"{q}_l1", out, sign_mag=False)
                us, lrs = [ua, ub], [lra, lrb]
            self._emit_pack_store(us[0], us[1], op.out_buf, pk, p, q, out)
            out.append(f"  %{q}_rec0 = fmul fast float {lrs[0]}, {sc_rec}\n  %{q}_rec1 = fmul fast float {lrs[1]}, {sc_rec}")
            return (f"%{q}_rec0", f"%{q}_rec1")
        if ak == "NVFP4":
            out.append(
                f"  %{q}_aa = call fast float @air.fast_fabs.f32(float {sa})\n  %{q}_ab = call fast float @air.fast_fabs.f32(float {sb})\n"
                f"  %{q}_m0 = call fast float @air.fast_fmax.f32(float %{q}_aa, float %{q}_ab)\n  %{q}_bm = call fast float @air.simd_max.f32(float %{q}_m0)\n"
                f"  %{q}_gnz = fcmp fast ogt float %{q}_bm, {_air_f32_hex(1e-12)}\n  %{q}_bms = select i1 %{q}_gnz, float %{q}_bm, float 1.000000e+00\n"
                f"  %{q}_gsc = fmul fast float %{q}_bm, {_air_f32_hex(1.0 / (6.0 * 448.0))}\n"
                f"  %{q}_inv6g0 = fdiv fast float {_air_f32_hex(448.0)}, %{q}_bms\n  %{q}_inv6g = select i1 %{q}_gnz, float %{q}_inv6g0, float 0.000000e+00\n"
                f"  %{q}_x1 = call fast float @air.simd_shuffle_xor.f32(float %{q}_m0, i16 1)\n  %{q}_m1 = call fast float @air.fast_fmax.f32(float %{q}_m0, float %{q}_x1)\n"
                f"  %{q}_x2 = call fast float @air.simd_shuffle_xor.f32(float %{q}_m1, i16 2)\n  %{q}_m2 = call fast float @air.fast_fmax.f32(float %{q}_m1, float %{q}_x2)\n"
                f"  %{q}_x4 = call fast float @air.simd_shuffle_xor.f32(float %{q}_m2, i16 4)\n  %{q}_sbm = call fast float @air.fast_fmax.f32(float %{q}_m2, float %{q}_x4)\n"
                f"  %{q}_sbt = fmul fast float %{q}_sbm, %{q}_inv6g"
            )
            sb_u8, sb_rec = _air_f32_to_e4m3(f"%{q}_sbt", f"{q}_sbe", out)
            s8 = _air_simd_xor_u16(sb_u8, 8, f"{q}_sb8", out)
            out.append(f"  %{q}_s8s = shl nuw i32 {s8}, 8\n  %{q}_slo16 = or i32 {sb_u8}, %{q}_s8s")
            shi16 = _air_simd_xor_u16(f"%{q}_slo16", 16, f"{q}_sb16", out)
            out.append(
                f"  %{q}_shi32 = shl i32 {shi16}, 16\n  %{q}_sbw32 = or i32 %{q}_slo16, %{q}_shi32\n"
                f"  %{q}_gscu = bitcast float %{q}_gsc to i32\n  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_nvst, label %{q}_nvdn\n{q}_nvst:"
            )
            if op.scale_buf:
                sp32 = self._ptr_as(op.scale_buf, "i32", f"{q}_nvsp", out)
                out.append(_air_gep_store("i32", f"%{q}_sbw32", sp32, "0", f"%{q}_nvs_p", 4, coherent=self.coherent))
            if op.row_scale_buf:
                gp32 = self._ptr_as(op.row_scale_buf, "i32", f"{q}_nvgp", out)
                out.append(_air_gep_store("i32", f"%{q}_gscu", gp32, "0", f"%{q}_nvg_p", 4, coherent=self.coherent))
            out.append(
                f"  br label %{q}_nvdn\n{q}_nvdn:\n"
                f"  %{q}_eff = fmul fast float {sb_rec}, %{q}_gsc\n  %{q}_enz = fcmp fast ogt float %{q}_eff, {_air_f32_hex(1e-20)}\n"
                f"  %{q}_effs = select i1 %{q}_enz, float %{q}_eff, float 1.000000e+00\n  %{q}_ie0 = fdiv fast float 1.000000e+00, %{q}_effs\n"
                f"  %{q}_ie = select i1 %{q}_enz, float %{q}_ie0, float 0.000000e+00\n"
                f"  %{q}_na = fmul fast float {sa}, %{q}_ie\n  %{q}_nb = fmul fast float {sb}, %{q}_ie"
            )
            ua, lra = _air_sym_lut16_encode(f"%{q}_na", _E2M1_MAG, _E2M1_MID, f"{q}_e0", out, sign_mag=True)
            ub, lrb = _air_sym_lut16_encode(f"%{q}_nb", _E2M1_MAG, _E2M1_MID, f"{q}_e1", out, sign_mag=True)
            self._emit_pack_store(ua, ub, op.out_buf, pk, p, q, out)
            out.append(f"  %{q}_rec0 = fmul fast float {lra}, %{q}_eff\n  %{q}_rec1 = fmul fast float {lrb}, %{q}_eff")
            return (f"%{q}_rec0", f"%{q}_rec1")
        if ak == "MXFP8":
            out.append(
                f"  %{q}_aa = call fast float @air.fast_fabs.f32(float {sa})\n  %{q}_ab = call fast float @air.fast_fabs.f32(float {sb})\n"
                f"  %{q}_m0 = call fast float @air.fast_fmax.f32(float %{q}_aa, float %{q}_ab)\n"
                f"  %{q}_x1 = call fast float @air.simd_shuffle_xor.f32(float %{q}_m0, i16 1)\n  %{q}_m1 = call fast float @air.fast_fmax.f32(float %{q}_m0, float %{q}_x1)\n"
                f"  %{q}_x2 = call fast float @air.simd_shuffle_xor.f32(float %{q}_m1, i16 2)\n  %{q}_m2 = call fast float @air.fast_fmax.f32(float %{q}_m1, float %{q}_x2)\n"
                f"  %{q}_x4 = call fast float @air.simd_shuffle_xor.f32(float %{q}_m2, i16 4)\n  %{q}_m4 = call fast float @air.fast_fmax.f32(float %{q}_m2, float %{q}_x4)\n"
                f"  %{q}_x8 = call fast float @air.simd_shuffle_xor.f32(float %{q}_m4, i16 8)\n  %{q}_sbm = call fast float @air.fast_fmax.f32(float %{q}_m4, float %{q}_x8)\n"
                f"  %{q}_nz = fcmp fast ogt float %{q}_sbm, {_air_f32_hex(1e-20)}\n  %{q}_tgt = fmul fast float %{q}_sbm, {_air_f32_hex(1.0 / 448.0)}\n"
                f"  %{q}_tb = bitcast float %{q}_tgt to i32\n  %{q}_tr = add i32 %{q}_tb, 8388607\n  %{q}_e0 = lshr i32 %{q}_tr, 23\n  %{q}_e1 = and i32 %{q}_e0, 255\n"
                f"  %{q}_e2 = icmp ult i32 %{q}_e1, 1\n  %{q}_e3 = select i1 %{q}_e2, i32 1, i32 %{q}_e1\n  %{q}_e4 = icmp ugt i32 %{q}_e3, 254\n"
                f"  %{q}_e5 = select i1 %{q}_e4, i32 254, i32 %{q}_e3\n  %{q}_e8m0 = select i1 %{q}_nz, i32 %{q}_e5, i32 127\n"
                f"  %{q}_esl = shl i32 %{q}_e8m0, 23\n  %{q}_scf = bitcast i32 %{q}_esl to float\n  %{q}_ie = fdiv fast float 1.000000e+00, %{q}_scf\n"
                f"  %{q}_na = fmul fast float {sa}, %{q}_ie\n  %{q}_nb = fmul fast float {sb}, %{q}_ie"
            )
            e16 = _air_simd_xor_u16(f"%{q}_e8m0", 16, f"{q}_mx16", out)
            if op.scale_buf:
                out.append(f"  %{q}_l0 = icmp eq i32 {lv}, 0\n  br i1 %{q}_l0, label %{q}_mxst, label %{q}_mxdn\n{q}_mxst:")
                sp16 = self._ptr_as(op.scale_buf, "i16", f"{q}_mxsp", out)
                out.append(f"  %{q}_eh = shl nuw i32 {e16}, 8\n  %{q}_ew = or i32 %{q}_e8m0, %{q}_eh\n  %{q}_ew16 = trunc i32 %{q}_ew to i16\n" + _air_gep_store("i16", f"%{q}_ew16", sp16, "0", f"%{q}_mxs_p", 2, coherent=self.coherent) + f"\n  br label %{q}_mxdn\n{q}_mxdn:")
            ua, lra = _air_f32_to_e4m3(f"%{q}_na", f"{q}_m0", out)
            ub, lrb = _air_f32_to_e4m3(f"%{q}_nb", f"{q}_m1", out)
            self._emit_pack_store(ua, ub, op.out_buf, pk, p, q, out)
            out.append(f"  %{q}_rec0 = fmul fast float {lra}, %{q}_scf\n  %{q}_rec1 = fmul fast float {lrb}, %{q}_scf")
            return (f"%{q}_rec0", f"%{q}_rec1")
        if ak == "BF16" or pk == "u16":
            us, recs = [], []
            for i, s in ((0, sa), (1, sb)):
                out.append(
                    f"  %{q}_bc{i} = bitcast float {s} to i32\n  %{q}_lo{i} = lshr i32 %{q}_bc{i}, 16\n  %{q}_lsb{i} = and i32 %{q}_lo{i}, 1\n"
                    f"  %{q}_r0{i} = add i32 %{q}_bc{i}, 32767\n  %{q}_r1{i} = add i32 %{q}_r0{i}, %{q}_lsb{i}\n"
                    f"  %{q}_u{i} = lshr i32 %{q}_r1{i}, 16\n  %{q}_rs{i} = shl i32 %{q}_u{i}, 16\n  %{q}_rec{i} = bitcast i32 %{q}_rs{i} to float"
                )
                us.append(f"%{q}_u{i}"); recs.append(f"%{q}_rec{i}")
            self._emit_pack_store(us[0], us[1], op.out_buf, "u16", p, q, out)
            return (recs[0], recs[1])
        out.append(f"  %{q}_bc0 = bitcast float {sa} to i32\n  %{q}_bc1 = bitcast float {sb} to i32")
        self._emit_pack_store(f"%{q}_bc0", f"%{q}_bc1", op.out_buf, "u32", p, q, out)
        return src


# 4. Backend Visitor B: SM120 CUDA C-Style Visitor
class CodecCStyleVisitor:
    """Table-driven CUDA (``sm_120``) device-function emitter."""

    def __init__(self, lang: Literal["cuda", "msl"] = "cuda", codomain: Literal["f32", "i8"] = "f32") -> None:
        self.lang, self.codomain = lang, codomain

    def _param(self, s: BufferSpec) -> str:
        if s.is_scalar: return f"uint32_t {s.name}"
        base, const = ("half" if (self.lang == "msl" and s.dtype == "f16") else _C_DTYPE[s.dtype]), ("const " if s.read_only else "")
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
        if prog.direction == "encode": lines.append("    float in_pair_a_v = in_pair_a, in_pair_b_v = in_pair_b;")
        vmap: dict[str, tuple[str, str]] = {"in_pair": ("in_pair_a_v", "in_pair_b_v")} if prog.direction == "encode" else {}
        for op in prog.ops:
            va, vb = f"{op.out}_a", f"{op.out}_b"
            if isinstance(op, LoadBitsOp):
                pk, gd = op.packing, max(1, int(op.group_dim))
                if pk in ("zero", "rans", "mealy_rans"): lines.append(f"    uint32_t {va} = 0u, {vb} = 0u;")
                elif gd > 1:
                    g_sh, bw = (gd // 2).bit_length() - 1, int(op.bitwidth)
                    gi = f"(lane >> {g_sh}u)" if g_sh > 0 else "lane"
                    if bw in (1, 2, 4):
                        by_sh, lm, sm, vm = {1: (3, 7, 1, 1), 2: (2, 3, 2, 3), 4: (1, 1, 4, 15)}[bw]
                        lines.append(f"    uint32_t {op.out}_gi = {gi}, {va} = ((uint32_t){op.buf_name}[{op.out}_gi >> {by_sh}u] >> (({op.out}_gi & {lm}u) * {sm}u)) & {vm}u, {vb} = {va};")
                    else:
                        max_by, vm = max(0, ((64 // gd) * bw + 7) // 8 - 1), (1 << bw) - 1
                        lines.append(f"    uint32_t {op.out}_bt = ({gi}) * {bw}u, {op.out}_by = {op.out}_bt >> 3u, {op.out}_b1 = ({op.out}_by + 1u <= {max_by}u) ? ({op.out}_by + 1u) : {op.out}_by;\n    uint32_t {op.out}_w = (uint32_t){op.buf_name}[{op.out}_by] | ((uint32_t){op.buf_name}[{op.out}_b1] << 8u);\n    uint32_t {va} = ({op.out}_w >> ({op.out}_bt & 7u)) & {vm}u, {vb} = {va};")
                elif pk in ("packed_b1", "packed_b2"):
                    sh_b, lm, sm, bw, vm = (2, 3, 2, 1, 1) if pk == "packed_b1" else (1, 1, 4, 2, 3)
                    lines.append(f"    uint32_t {op.out}_r = {op.buf_name}[lane >> {sh_b}u], {op.out}_s = (lane & {lm}u) * {sm}u;\n    uint32_t {va} = ({op.out}_r >> {op.out}_s) & {vm}u, {vb} = ({op.out}_r >> ({op.out}_s + {bw}u)) & {vm}u;")
                elif pk == "packed_b3": lines.append(f"    uint32_t {op.out}_bit = lane * 6u, {op.out}_by = {op.out}_bit >> 3u, {op.out}_s = {op.out}_bit & 7u;\n    uint32_t {op.out}_w = (uint32_t){op.buf_name}[{op.out}_by] | ((uint32_t){op.buf_name}[{op.out}_by + 1u] << 8u);\n    uint32_t {va} = ({op.out}_w >> {op.out}_s) & 7u, {vb} = ({op.out}_w >> ({op.out}_s + 3u)) & 7u;")
                elif pk == "nibble": lines.append(f"    uint32_t {op.out}_r = {op.buf_name}[lane];\n    uint32_t {va} = {op.out}_r & 0xFu, {vb} = ({op.out}_r >> 4u) & 0xFu;")
                elif pk == "packed6_3w8l": lines.append(f"    uint32_t {op.out}_bit = lane * 12u, {op.out}_w = {op.out}_bit >> 5u, {op.out}_s = {op.out}_bit & 31u;\n    uint32_t {op.out}_u = (({op.buf_name}[{op.out}_w] >> {op.out}_s) | ({op.out}_s > 20u ? ({op.buf_name}[{op.out}_w + 1u] << (32u - {op.out}_s)) : 0u)) & 0xFFFu;\n    uint32_t {va} = {op.out}_u & 63u, {vb} = ({op.out}_u >> 6u) & 63u;")
                else: lines.append(f"    uint32_t {va} = (uint32_t){op.buf_name}[lane * 2u], {vb} = (uint32_t){op.buf_name}[lane * 2u + 1u];")
                vmap[op.out] = (va, vb)
            elif isinstance(op, DequantAtomOp):
                (sa, sb), ak, gd = vmap[op.src], op.atom_kind, max(1, int(op.group_dim))
                i0_c, i1_c = (f"(({sa}) * {gd}u + ((lane & {(gd // 2) - 1}u) << 1u))", f"(({sa}) * {gd}u + ((lane & {(gd // 2) - 1}u) << 1u) + 1u)") if gd > 2 else ((f"(({sa}) << 1u)", f"((({sa}) << 1u) | 1u)") if gd == 2 else (sa, sb))
                if is_i8:
                    if ak == "ZERO": lines.append(f"    int8_t {va} = 0, {vb} = 0;")
                    elif ak == "LUT_I8" and op.lut_buf: lines.append(f"    int8_t {va} = {op.lut_buf}[{i0_c}], {vb} = {op.lut_buf}[{i1_c}];")
                    elif ak in ("LATTICE_E8_I8", "LATTICE_D4_I8") and op.coset_buf: lines.append(f"    int8_t {op.out}_m = (int8_t)({op.coset_buf}[lane >> {2 if ak == 'LATTICE_E8_I8' else 1}u] & 1u);\n    int8_t {va} = (int8_t)({sa} ^ {op.out}_m), {vb} = (int8_t)({sb} ^ {op.out}_m);")
                    else: lines.append(f"    int8_t {va} = (int8_t){sa}, {vb} = (int8_t){sb};")
                else:
                    if ak == "ZERO": lines.append(f"    float {va} = 0.0f, {vb} = 0.0f;")
                    elif ak == "NVFP4": lines.append(f"    auto {op.out}_d = [](uint32_t n) -> float {{ float v = 0.5f * float((0xC8643210u >> ((n & 7u) * 4u)) & 0xFu); return (n & 8u) ? -v : v; }};\n    float {va} = {op.out}_d({sa}), {vb} = {op.out}_d({sb});")
                    elif ak == "MXFP8": lines.append(f"    auto {op.out}_d = [](uint32_t u) -> float {{ uint32_t e = (u >> 3u) & 0xFu, m = u & 7u; union {{ uint32_t i; float f; }} cv{{ ((u & 0x80u) << 24u) | ((e + 120u) << 23u) | (m << 20u) }}; return (e == 0u) ? ((u & 0x80u ? -1.0f : 1.0f) * float(m) * 0.001953125f) : cv.f; }};\n    float {va} = {op.out}_d({sa}), {vb} = {op.out}_d({sb});")
                    elif ak in ("INT8", "MIXED_RADIX_I8"): lines.append(f"    float {va} = float((int8_t){sa}), {vb} = float((int8_t){sb});")
                    elif ak == "INT4": lines.append(f"    float {va} = float(((int32_t)({sa} << 28u)) >> 28), {vb} = float(((int32_t)({sb} << 28u)) >> 28);")
                    elif ak == "INT6": lines.append(f"    float {va} = float((int32_t){sa} + ({op.bias})), {vb} = float((int32_t){sb} + ({op.bias}));")
                    elif ak in ("BF16", "FP32"):
                        shs = " << 16u" if ak == "BF16" else ""
                        lines.append(f"    union {{ uint32_t i; float f; }} {op.out}_ua{{ {sa}{shs} }}, {op.out}_ub{{ {sb}{shs} }};\n    float {va} = {op.out}_ua.f, {vb} = {op.out}_ub.f;")
                    elif ak in ("LUT16", "LUT_I8") and op.lut_buf: lines.append(f"    float {va} = float({op.lut_buf}[{i0_c}]), {vb} = float({op.lut_buf}[{i1_c}]);")
                    elif ak in ("LUT16", "LUT_I8") and not op.lut_buf:
                        if int(op.lut_entries) <= 4:
                            m0, m1 = _LLOYD_MAX_G4_MAG
                            lines.append(f"    auto {op.out}_l4 = [](uint32_t c) -> float {{ float v = ((c & 1u) == 0u || c == 3u) ? {m1}f : {m0}f; return (c < 2u) ? -v : v; }};\n    float {va} = {op.out}_l4({sa}), {vb} = {op.out}_l4({sb});")
                        else:
                            mags = ", ".join(f"{x}f" for x in _LLOYD_MAX_G16_MAG)
                            lines.append(f"    const float {op.out}_m[8] = {{ {mags} }};\n    auto {op.out}_l16 = [&](uint32_t c) -> float {{ uint32_t idx = (c < 8u) ? (7u - c) : (c - 8u); float v = {op.out}_m[idx & 7u]; return (c < 8u) ? -v : v; }};\n    float {va} = {op.out}_l16({sa}), {vb} = {op.out}_l16({sb});")
                    else: lines.append(f"    float {va} = float((int32_t){sa}), {vb} = float((int32_t){sb});")
                vmap[op.out] = (va, vb)
            elif isinstance(op, ScaleApplyOp):
                sa, sb = vmap[op.src]
                if is_i8: vmap[op.out] = (sa, sb); continue
                idx, sc = ("lane >> 3u" if op.block_size == 16 else ("lane >> 4u" if op.block_size == 32 else "0u")), "1.0f"
                if op.scale_buf and op.scale_fmt != "none":
                    if op.scale_fmt == "fp16": lines.append(f"    float {op.out}_sc = {f16_ld(op.scale_buf, idx)};")
                    elif op.scale_fmt == "e8m0": lines.append(f"    union {{ uint32_t i; float f; }} {op.out}_su{{ ((uint32_t){op.scale_buf}[{idx}]) << 23u }}; float {op.out}_sc = {op.out}_su.f;")
                    elif op.scale_fmt == "e4m3": lines.append(f"    uint32_t {op.out}_eu = {op.scale_buf}[{idx}], {op.out}_ee = ({op.out}_eu >> 3u) & 0xFu, {op.out}_em = {op.out}_eu & 7u;\n    union {{ uint32_t i; float f; }} {op.out}_su{{ (({op.out}_eu & 0x80u) << 24u) | (({op.out}_ee + 120u) << 23u) | ({op.out}_em << 20u) }};\n    float {op.out}_sc = ({op.out}_ee == 0u) ? (float({op.out}_em) * 0.001953125f) : {op.out}_su.f;")
                    else: lines.append(f"    float {op.out}_sc = {op.scale_buf}[{idx}];")
                    sc = f"{op.out}_sc"
                if op.row_scale_buf and op.global_scale_mode != "none": sc = f"({sc} * {op.row_scale_buf}[0])" if sc != "1.0f" else f"{op.row_scale_buf}[0]"
                lines.append(f"    float {va} = {sa} * {sc}, {vb} = {sb} * {sc};")
                vmap[op.out] = (va, vb)
            elif isinstance(op, DiagonalGaugeOp):
                sa, sb = vmap[op.src]
                if is_i8 or op.folded_into_norm: vmap[op.out] = (sa, sb)
                else:
                    s = "/" if op.inverse else "*"
                    lines.append(f"    float {va} = {sa} {s} {op.diag_buf}[lane * 2u], {vb} = {sb} {s} {op.diag_buf}[lane * 2u + 1u];")
                    vmap[op.out] = (va, vb)
            elif isinstance(op, OrthoTransformOp):
                if is_i8 or op.kind not in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
                    raise NotImplementedError(f"Unsupported OrthoTransformOp(kind={op.kind!r}, codomain={self.codomain!r}) in CodecCStyleVisitor")
                (sa, sb), m = vmap[op.src], op.rad_sign_mask & _MASK64
                lines.append(f"    float {va} = {sa}, {vb} = {sb};")
                if op.apply_pre_sign and m: lines.append(f"    if (({m}ULL >> (lane * 2u)) & 1ULL) {va} = -{va}; if (({m}ULL >> (lane * 2u + 1u)) & 1ULL) {vb} = -{vb};")
                lines.append(f"    {{ float _t = {va} + {vb}; {vb} = {va} - {vb}; {va} = _t; }}")
                for mask in (1, 2, 4, 8, 16):
                    lines.append(f"    {{ float _pa = {shfl(va, mask)}, _pb = {shfl(vb, mask)}; bool _hi = (lane & {mask}u) != 0u; {va} = _hi ? (_pa - {va}) : ({va} + _pa); {vb} = _hi ? (_pb - {vb}) : ({vb} + _pb); }}")
                lines.append(f"    {va} *= 0.125f; {vb} *= 0.125f;")
                if op.apply_post_sign and m: lines.append(f"    if (({m}ULL >> (lane * 2u)) & 1ULL) {va} = -{va}; if (({m}ULL >> (lane * 2u + 1u)) & 1ULL) {vb} = -{vb};")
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
                        if is_i8: lines.append(f"    {{ uint32_t _si = (uint32_t){op.sparse_idx_buf}[{si}]; int8_t _sv = (int8_t){op.sparse_val_buf}[{si}]; if (_si == lane * 2u) {va} = (int8_t)({va} + _sv); if (_si == lane * 2u + 1u) {vb} = (int8_t)({vb} + _sv); }}")
                        else:
                            vexpr = f"{op.sparse_val_buf}[{si}]" if svdt == "f32" else (f"float((int8_t){op.sparse_val_buf}[{si}])" if svdt == "i8" else (f"fp8_e4m3_to_f32({op.sparse_val_buf}[{si}])" if svdt == "fp8" else (f"__uint_as_float(((uint32_t){op.sparse_val_buf}[{si}]) << 16u)" if self.lang == "cuda" else f"as_type<float>(((uint32_t){op.sparse_val_buf}[{si}]) << 16u)")))
                            lines.append(f"    {{ uint32_t _si = (uint32_t){op.sparse_idx_buf}[{si}]; float _sv = {vexpr}; if (_si == lane * 2u) {va} += _sv; if (_si == lane * 2u + 1u) {vb} += _sv; }}")
                elif op.op == "fma" and len(srcs) >= 2 and op.residual_scale_buf:
                    if is_i8:
                        lines.append(f"    int32_t {op.out}_sa = (int32_t){srcs[0][0]} + (int32_t)rintf(float({srcs[1][0]}) * {op.residual_scale_buf}[0]), {op.out}_sb = (int32_t){srcs[0][1]} + (int32_t)rintf(float({srcs[1][1]}) * {op.residual_scale_buf}[0]);\n    int8_t {va} = (int8_t)max(-127, min(127, {op.out}_sa)), {vb} = (int8_t)max(-127, min(127, {op.out}_sb));")
                    else:
                        lines.append(f"    float {va} = {srcs[0][0]} + {srcs[1][0]} * {op.residual_scale_buf}[0], {vb} = {srcs[0][1]} + {srcs[1][1]} * {op.residual_scale_buf}[0];")
                elif is_i8 and op.saturate_i8:
                    sa_s = " + ".join(f"(int32_t){s[0]}" for s in srcs) or "0"
                    sb_s = " + ".join(f"(int32_t){s[1]}" for s in srcs) or "0"
                    lines.append(f"    int8_t {va} = (int8_t)max(-127, min(127, {sa_s})), {vb} = (int8_t)max(-127, min(127, {sb_s}));")
                else: lines.append(f"    {out_ty} {va} = ({out_ty})({' + '.join(s[0] for s in srcs) or '0'}), {vb} = ({out_ty})({' + '.join(s[1] for s in srcs) or '0'});")
                vmap[op.out] = (va, vb)
            elif isinstance(op, SparseSelectOp):
                sa, sb = vmap[op.src]
                k_out, svdt = int(op.sparse_k), op.val_dtype
                lines.append(f"    float {va} = {sa}, {vb} = {sb};")
                for ki in range(k_out):
                    lines.append(
                        f"    {{ float _aa = fabsf({va}), _ab = fabsf({vb}); float _bm = (_ab > _aa) ? _ab : _aa; uint32_t _bi = (_ab > _aa) ? (lane * 2u + 1u) : (lane * 2u); float _bv = (_ab > _aa) ? {vb} : {va};\n"
                        + "".join(f"      {{ float _om = {shfl('_bm', m)}; uint32_t _oi = {shfl('_bi', m)}; float _ov = {shfl('_bv', m)}; if (_om > _bm || (_om == _bm && _oi < _bi)) {{ _bm = _om; _bi = _oi; _bv = _ov; }} }}\n" for m in (16, 8, 4, 2, 1))
                        + f"      if (lane == 0u) {{ {op.idx_buf}[{ki}] = (uint8_t)_bi; "
                        + (f"{op.val_buf}[{ki}] = _bv;" if svdt == "f32" else (f"{op.val_buf}[{ki}] = (int8_t)max(-127, min(127, (int)rintf(_bv)));" if svdt == "i8" else (f"union {{ float f; uint32_t i; }} _cu{{ _bv }}; uint32_t _r = _cu.i + 0x7FFFu + ((_cu.i >> 16u) & 1u); {op.val_buf}[{ki}] = (uint16_t)(_r >> 16u);")))
                        + f" }}\n      if (_bi == lane * 2u) {va} = 0.0f; if (_bi == lane * 2u + 1u) {vb} = 0.0f; }}"
                    )
                vmap[op.out] = (va, vb)
            elif isinstance(op, QuantEncodeOp):
                sa, sb = vmap[op.src]
                ak, pk, q = op.atom_kind.upper(), op.packing, op.out
                if ak == "BF16" or pk == "u16":
                    lines.append(
                        f"    union {{ float f; uint32_t i; }} {q}_ua{{ {sa} }}, {q}_ub{{ {sb} }};\n"
                        f"    uint32_t {q}_ra = ({q}_ua.i + 0x7FFFu + (({q}_ua.i >> 16u) & 1u)) >> 16u, {q}_rb = ({q}_ub.i + 0x7FFFu + (({q}_ub.i >> 16u) & 1u)) >> 16u;\n"
                        f"    {op.out_buf}[lane * 2u] = (uint16_t){q}_ra; {op.out_buf}[lane * 2u + 1u] = (uint16_t){q}_rb;\n"
                        f"    union {{ uint32_t i; float f; }} {q}_fa{{ {q}_ra << 16u }}, {q}_fb{{ {q}_rb << 16u }};\n"
                        f"    float {va} = {q}_fa.f, {vb} = {q}_fb.f;"
                    )
                elif ak == "FP32" or pk == "u32":
                    lines.append(
                        f"    union {{ float f; uint32_t i; }} {q}_ua{{ {sa} }}, {q}_ub{{ {sb} }};\n"
                        f"    {op.out_buf}[lane * 2u] = {q}_ua.i; {op.out_buf}[lane * 2u + 1u] = {q}_ub.i;\n"
                        f"    float {va} = {sa}, {vb} = {sb};"
                    )
                elif ak in ("LUT16", "LUT_I8"):
                    lines.append(f"    float {q}_ss = ({sa}) * ({sa}) + ({sb}) * ({sb});")
                    for m in (16, 8, 4, 2, 1):
                        lines.append(f"    {q}_ss += {shfl(f'{q}_ss', m)};")
                    lines.append(f"    float {q}_rms = fmaxf(sqrtf({q}_ss * 0.015625f), 1e-7f), {q}_inv = 1.0f / {q}_rms;")
                    if op.scale_buf:
                        sc_st = f"*reinterpret_cast<__half*>(&{op.scale_buf}[0]) = __float2half({q}_rms);" if (op.scale_fmt == "fp16" and self.lang == "cuda") else (f"{op.scale_buf}[0] = half({q}_rms);" if op.scale_fmt == "fp16" else f"{op.scale_buf}[0] = {q}_rms;")
                        lines.append(f"    if (lane == 0u) {{ {sc_st} }}")
                    if int(op.lut_entries) <= 4:
                        m0, m1 = _LLOYD_MAX_G4_MAG
                        lines.append(
                            f"    auto {q}_q4 = [&](float x, float& rec) -> uint32_t {{ float z = x * {q}_inv, az = fabsf(z); bool hi = az >= {_LLOYD_MAX_G4_MID}f; uint32_t c = (z < 0.0f) ? (hi ? 0u : 1u) : (hi ? 3u : 2u); float rv = hi ? {m1}f : {m0}f; rec = ((z < 0.0f) ? -rv : rv) * {q}_rms; return c; }};\n"
                            f"    float {va} = 0.0f, {vb} = 0.0f; uint32_t {q}_c0 = {q}_q4({sa}, {va}), {q}_c1 = {q}_q4({sb}, {vb});\n"
                            f"    uint32_t {q}_p4 = ({q}_c0 & 3u) | (({q}_c1 & 3u) << 2u), {q}_pn = {shfl(f'{q}_p4', 1)};\n"
                            f"    if ((lane & 1u) == 0u) {op.out_buf}[lane >> 1u] = (uint8_t)({q}_p4 | ({q}_pn << 4u));"
                        )
                    else:
                        mags = ", ".join(f"{x}f" for x in _LLOYD_MAX_G16_MAG)
                        mids = ", ".join(f"{x}f" for x in _LLOYD_MAX_G16_MID)
                        lines.append(
                            f"    const float {q}_mg[8] = {{ {mags} }}, {q}_md[7] = {{ {mids} }};\n"
                            f"    auto {q}_q16 = [&](float x, float& rec) -> uint32_t {{ float z = x * {q}_inv, az = fabsf(z); uint32_t idx = 0u; for (uint32_t i = 0u; i < 7u; ++i) idx += (az >= {q}_md[i]) ? 1u : 0u; rec = ((z < 0.0f) ? -{q}_mg[idx] : {q}_mg[idx]) * {q}_rms; return (z < 0.0f) ? (7u - idx) : (8u + idx); }};\n"
                            f"    float {va} = 0.0f, {vb} = 0.0f; uint32_t {q}_c0 = {q}_q16({sa}, {va}), {q}_c1 = {q}_q16({sb}, {vb});\n"
                            f"    {op.out_buf}[lane] = (uint8_t)(({q}_c0 & 0xFu) | (({q}_c1 & 0xFu) << 4u));"
                        )
                elif ak in ("INT8", "INT6", "INT4"):
                    qmax = 127.0 if ak == "INT8" else (31.0 if ak == "INT6" else 7.0)
                    lines.append(f"    float {q}_mx = fmaxf(fabsf({sa}), fabsf({sb}));")
                    for m in (16, 8, 4, 2, 1):
                        lines.append(f"    {q}_mx = fmaxf({q}_mx, {shfl(f'{q}_mx', m)});")
                    lines.append(f"    float {q}_sc = fmaxf({q}_mx / {qmax}f, 1e-7f), {q}_inv = 1.0f / {q}_sc;")
                    if op.scale_buf:
                        sc_st = f"*reinterpret_cast<__half*>(&{op.scale_buf}[0]) = __float2half({q}_sc);" if (op.scale_fmt == "fp16" and self.lang == "cuda") else (f"{op.scale_buf}[0] = half({q}_sc);" if op.scale_fmt == "fp16" else f"{op.scale_buf}[0] = {q}_sc;")
                        lines.append(f"    if (lane == 0u) {{ {sc_st} }}")
                    lines.append(
                        f"    int32_t {q}_i0 = max(-{int(qmax)}, min({int(qmax)}, (int32_t)rintf({sa} * {q}_inv))), {q}_i1 = max(-{int(qmax)}, min({int(qmax)}, (int32_t)rintf({sb} * {q}_inv)));\n"
                        f"    float {va} = float({q}_i0) * {q}_sc, {vb} = float({q}_i1) * {q}_sc;"
                    )
                    if ak == "INT8":
                        lines.append(f"    {op.out_buf}[lane * 2u] = (uint8_t)(int8_t){q}_i0; {op.out_buf}[lane * 2u + 1u] = (uint8_t)(int8_t){q}_i1;")
                    elif ak == "INT4":
                        lines.append(f"    {op.out_buf}[lane] = (uint8_t)((((uint32_t){q}_i0) & 0xFu) | ((((uint32_t){q}_i1) & 0xFu) << 4u));")
                    else:
                        lines.append(
                            f"    uint32_t {q}_p12 = (((uint32_t)({q}_i0 + 31)) & 63u) | ((((uint32_t)({q}_i1 + 31)) & 63u) << 6u);\n"
                            f"    uint32_t {q}_gl = lane & 7u, {q}_gb = (lane >> 3u) * 3u;\n"
                            f"    uint32_t {q}_x1 = {shfl(f'{q}_p12', 1)}, {q}_x2 = {shfl(f'{q}_p12', 2)}, {q}_x3 = {shfl(f'{q}_p12', 3)};\n"
                            f"    uint32_t {q}_p2 = {q}_x2;\n"
                            f"    if ({q}_gl == 0u) {{ {op.out_buf}[{q}_gb] = {q}_p12 | ({q}_x1 << 12u) | (({q}_p2 & 0xFFu) << 24u); }}\n"
                            f"    if ({q}_gl == 3u) {{ uint32_t _p2 = {q}_x1, _p4 = {shfl(f'{q}_p12', 7)}, _p5 = {shfl(f'{q}_p12', 6)}; {op.out_buf}[{q}_gb + 1u] = (_p2 >> 8u) | ({q}_p12 << 4u) | (_p4 << 16u) | ((_p5 & 0xFu) << 28u); }}\n"
                            f"    if ({q}_gl == 6u) {{ uint32_t _p5 = {q}_x3, _p7 = {q}_x1; {op.out_buf}[{q}_gb + 2u] = (_p5 >> 4u) | ({q}_p12 << 8u) | (_p7 << 20u); }}"
                        )
                elif ak == "NVFP4":
                    lines.append(f"    float {q}_mx = fmaxf(fabsf({sa}), fabsf({sb}));")
                    for m in (4, 2, 1):
                        lines.append(f"    {q}_mx = fmaxf({q}_mx, {shfl(f'{q}_mx', m)});")
                    lines.append(
                        f"    float {q}_sc = fmaxf({q}_mx / 6.0f, 1e-7f), {q}_inv = 1.0f / {q}_sc;\n"
                        f"    auto {q}_fp4 = [&](float x, float& rec) -> uint32_t {{ float z = x * {q}_inv, az = fabsf(z); uint32_t mag = (az > 0.25f) + (az >= 0.75f) + (az > 1.25f) + (az >= 1.75f) + (az > 2.5f) + (az >= 3.5f) + (az > 5.0f); float rv = 0.5f * float((0xC8643210u >> (mag * 4u)) & 0xFu); rec = ((z < 0.0f) ? -rv : rv) * {q}_sc; return ((z < 0.0f) ? 8u : 0u) | mag; }};\n"
                        f"    float {va} = 0.0f, {vb} = 0.0f; uint32_t {q}_n0 = {q}_fp4({sa}, {va}), {q}_n1 = {q}_fp4({sb}, {vb});\n"
                        f"    {op.out_buf}[lane] = (uint8_t)(({q}_n0 & 0xFu) | (({q}_n1 & 0xFu) << 4u));"
                    )
                    if op.scale_buf:
                        lines.append(f"    if ((lane & 7u) == 0u) {{ union {{ float f; uint32_t i; }} _su{{ fminf({q}_sc, 448.0f) }}; uint32_t _e = ((_su.i >> 23u) & 0xFFu); uint32_t _e4 = (_e > 120u) ? min(15u, _e - 120u) : 0u; uint32_t _m3 = (_su.i >> 20u) & 7u; {op.scale_buf}[lane >> 3u] = (uint8_t)((_e4 << 3u) | _m3); }}")
                elif ak == "MXFP8":
                    lines.append(f"    float {q}_mx = fmaxf(fabsf({sa}), fabsf({sb}));")
                    for m in (8, 4, 2, 1):
                        lines.append(f"    {q}_mx = fmaxf({q}_mx, {shfl(f'{q}_mx', m)});")
                    lines.append(
                        f"    union {{ float f; uint32_t i; }} {q}_mu{{ fmaxf({q}_mx / 448.0f, 1e-12f) }}; uint32_t {q}_e8 = min(254u, (({q}_mu.i >> 23u) & 0xFFu) + 1u);\n"
                        f"    union {{ uint32_t i; float f; }} {q}_su{{ {q}_e8 << 23u }}; float {q}_sc = {q}_su.f, {q}_inv = 1.0f / {q}_sc;\n"
                        f"    auto {q}_f8 = [&](float x, float& rec) -> uint8_t {{ float z = fmaxf(-448.0f, fminf(448.0f, x * {q}_inv)); union {{ float f; uint32_t i; }} zu{{ z }}; uint32_t sg = (zu.i >> 24u) & 0x80u, e = (zu.i >> 23u) & 0xFFu, m3 = (zu.i >> 20u) & 7u; uint32_t e4 = (e > 120u) ? min(15u, e - 120u) : 0u; uint8_t c = (uint8_t)(sg | (e4 << 3u) | m3); rec = z * {q}_sc; return c; }};\n"
                        f"    float {va} = 0.0f, {vb} = 0.0f; {op.out_buf}[lane * 2u] = {q}_f8({sa}, {va}); {op.out_buf}[lane * 2u + 1u] = {q}_f8({sb}, {vb});"
                    )
                    if op.scale_buf:
                        lines.append(f"    if ((lane & 15u) == 0u) {op.scale_buf}[lane >> 4u] = (uint8_t){q}_e8;")
                else:
                    lines.append(f"    {op.out_buf}[lane * 2u] = (uint8_t)(int8_t){sa}; {op.out_buf}[lane * 2u + 1u] = (uint8_t)(int8_t){sb};\n    float {va} = {sa}, {vb} = {sb};")
                vmap[op.out] = (va, vb)
            elif isinstance(op, RadixPackOp):
                sa, sb = vmap[op.src]
                q, qmax = op.out, float(max(1, int(op.q_w_max)))
                lines.append(f"    float {q}_mx = fmaxf(fabsf({sa}), fabsf({sb}));")
                for m in (16, 8, 4, 2, 1):
                    lines.append(f"    {q}_mx = fmaxf({q}_mx, {shfl(f'{q}_mx', m)});")
                lines.append(
                    f"    float {q}_sc = fmaxf({q}_mx / {qmax}f, 1e-7f), {q}_inv = 1.0f / {q}_sc;\n"
                    f"    int32_t {q}_i0 = max(-{int(qmax)}, min({int(qmax)}, (int32_t)rintf({sa} * {q}_inv))), {q}_i1 = max(-{int(qmax)}, min({int(qmax)}, (int32_t)rintf({sb} * {q}_inv)));\n"
                    f"    {op.out_buf}[lane * 2u] = (int8_t){q}_i0; {op.out_buf}[lane * 2u + 1u] = (int8_t){q}_i1;\n"
                    f"    float {va} = float({q}_i0) * {q}_sc, {vb} = float({q}_i1) * {q}_sc;"
                )
                if op.scale_buf:
                    lines.append(f"    if (lane == 0u) {op.scale_buf}[0] = {q}_sc;")
                vmap[op.out] = (va, vb)
            elif isinstance(op, RadixUnpackOp):
                sa, sb = vmap[op.src]
                wt = float(int(op.base_a) ** int(op.slot_u) * int(op.base_w) ** int(op.slot_v))
                lines.append(f"    float {va} = {sa} * {1.0 / max(1.0, wt)}f, {vb} = {sb} * {1.0 / max(1.0, wt)}f;")
                vmap[op.out] = (va, vb)
            elif isinstance(op, ResidualSubOp):
                (la, lb), (ra, rb) = vmap[op.lhs], vmap[op.rhs]
                lines.append(f"    float {va} = {la} - {ra}, {vb} = {lb} - {rb};"); vmap[op.dst] = (va, vb)
            elif isinstance(op, SliceStratumOp):
                (sa, sb), lo, hi = vmap[op.src], int(op.col_start), int(op.col_start) + int(op.col_width)
                lines.append(f"    float {va} = (lane * 2u >= {lo}u && lane * 2u < {hi}u) ? {sa} : 0.0f, {vb} = (lane * 2u + 1u >= {lo}u && lane * 2u + 1u < {hi}u) ? {sb} : 0.0f;"); vmap[op.dst] = (va, vb)
            else: raise NotImplementedError(f"Unsupported CodecMicroOp {type(op).__name__} in CodecCStyleVisitor")
        if prog.direction == "decode":
            ra, rb = vmap.get(prog.result_ssa, ("0", "0"))
            lines.append(f"    out_a = {ra}; out_b = {rb};")
        lines.append("}")
        return "\n".join(lines) + "\n"


# 5. Public Wrappers
def emit_codec_air_ssa(
    prog: CodecMicroProgram,
    prefix: str = "c",
    *,
    tg_lut_bufs: Mapping[str, str] | None = None,
    target_atom: Literal["bf16", "f32", "i8"] = "bf16",
    defer_row_scale: bool = False,
    defer_blk_scale: bool = False,
    coherent: bool = False,
    lane_var: str = "%lane",
    in_pair: tuple[str, str] = ("%in_pair_a", "%in_pair_b"),
    buf_map: Mapping[str, str] | None = None,
    buf_types: Mapping[str, str] | None = None,
) -> str:
    if target_atom == "i8":
        return CodecAirVisitor("i8", tg_lut_bufs=tg_lut_bufs, defer_row_scale=defer_row_scale, defer_blk_scale=defer_blk_scale, coherent=coherent, lane_var=lane_var, in_pair=in_pair, buf_map=buf_map, buf_types=buf_types).emit(prog, prefix)
    if target_atom in ("bf16", "f32"):
        return CodecAirVisitor("f32", tg_lut_bufs=tg_lut_bufs, coherent=coherent, lane_var=lane_var, in_pair=in_pair, buf_map=buf_map, buf_types=buf_types).emit(prog, prefix)
    raise ValueError(f"Unsupported target_atom={target_atom!r}; expected 'bf16', 'f32', or 'i8'")

def emit_codec_cuda(prog: CodecMicroProgram, fn_name: str) -> str:
    return CodecCStyleVisitor("cuda", "f32").emit(prog, fn_name)


def emit_codec_page_pack_cuda(expr: CodecExpr, fn_name: str, *, page_bytes: int = 4096, skip_fwht: bool = True) -> str:
    """Emit a self-contained CUDA ``__device__`` 64-elem block page packer driven purely by ``codec_page_layout``."""
    prog = lower_codec_expr(expr, direction="encode", skip_fwht=skip_fwht, wire_page_mode=True)
    lay = codec_page_layout(prog, page_bytes=page_bytes)
    inner_fn = f"{fn_name}_core"
    core_src = CodecCStyleVisitor("cuda", "f32").emit(prog, inner_fn)
    smap = lay.stream_map()
    call_args = ["in_a", "in_b"]
    ptr_lines: list[str] = []
    for sp in prog.inputs:
        call_args.append("0u" if sp.is_scalar else "nullptr")
    for sp in prog.outputs:
        dt, bb, off, _al = smap[sp.name]
        cty = _C_DTYPE[dt]
        ptr_lines.append(f"    {cty}* p_{sp.name} = reinterpret_cast<{cty}*>(page_base + {off}u + blk_idx * {bb}u);")
        call_args.append(f"p_{sp.name}")
    call_args.append("lane")
    wrapper = (
        f"__device__ __forceinline__ void {fn_name}(float in_a, float in_b, uint8_t* __restrict__ page_base, uint32_t blk_idx, uint32_t lane) {{\n"
        + "\n".join(ptr_lines) + f"\n    {inner_fn}(" + ", ".join(call_args) + ");\n}\n"
    )
    return core_src + "\n" + wrapper


def emit_codec_page_unpack_cuda(expr: CodecExpr, fn_name: str, *, page_bytes: int = 4096, skip_fwht: bool = True) -> str:
    """Emit a self-contained CUDA ``__device__`` 64-elem block page unpacker driven purely by ``codec_page_layout``."""
    enc_prog = lower_codec_expr(expr, direction="encode", skip_fwht=skip_fwht, wire_page_mode=True)
    dec_prog = lower_codec_expr(expr, direction="decode", skip_fwht=skip_fwht, wire_page_mode=True)
    lay = codec_page_layout(enc_prog, page_bytes=page_bytes)
    inner_fn = f"{fn_name}_core"
    core_src = CodecCStyleVisitor("cuda", "f32").emit(dec_prog, inner_fn)
    smap = lay.stream_map()
    call_args: list[str] = []
    ptr_lines: list[str] = []
    for sp in dec_prog.inputs:
        if sp.is_scalar:
            call_args.append("0u")
        else:
            dt, bb, off, _al = smap[sp.name]
            cty = _C_DTYPE[dt]
            ptr_lines.append(f"    const {cty}* p_{sp.name} = reinterpret_cast<const {cty}*>(page_base + {off}u + blk_idx * {bb}u);")
            call_args.append(f"p_{sp.name}")
    call_args.extend(["lane", "out_a", "out_b"])
    wrapper = (
        f"__device__ __forceinline__ void {fn_name}(const uint8_t* __restrict__ page_base, uint32_t blk_idx, uint32_t lane, float& out_a, float& out_b) {{\n"
        + "\n".join(ptr_lines) + f"\n    {inner_fn}(" + ", ".join(call_args) + ");\n}\n"
    )
    return core_src + "\n" + wrapper


__all__ = [
    "BufferSpec", "CodecAirVisitor", "CodecCStyleVisitor", "CodecMicroOp", "CodecMicroProgram",
    "CodecPageLayout", "CombineStrataOp", "DequantAtomOp", "DiagonalGaugeOp", "LoadBitsOp", "OrthoTransformOp",
    "QuantEncodeOp", "RadixPackOp", "RadixUnpackOp", "ResidualSubOp", "ScaleApplyOp", "SliceStratumOp",
    "SparseSelectOp", "codec_page_layout", "emit_codec_air_ssa", "emit_codec_cuda",
    "emit_codec_page_pack_cuda", "emit_codec_page_unpack_cuda", "lower_codec_expr",
]
