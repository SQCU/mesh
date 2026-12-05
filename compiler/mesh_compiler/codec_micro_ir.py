# SPDX-License-Identifier: Apache-2.0
"""Compositional Micro-IR and Multi-Backend Code Emitters for ``CodecExpr``.

Recursively lowers EVERY ``CodecExpr`` variant (all 10 constructors in
``codec_algebra.py``) into an immutable, typed SSA micro-IR pipeline
(``CodecMicroProgram``) with ZERO monolithic codec switch tables and ZERO
``numpy`` imports:

    LoadBitsOp -> DequantAtomOp -> ScaleApplyOp -> OrthoTransformOp
               -> DiagonalGaugeOp -> CombineStrataOp -> QuantEncodeOp

Four independent backend code emitters consume ONLY ``CodecMicroProgram``:
  1. ``emit_codec_msl``     — Metal 4 MSL device function (calls ``fwht64_simd_pair`` /
                              ``fwht64_rad_simd_pair`` from ``rdma/mesh-fwht-traits.h``)
  2. ``emit_codec_cuda``    — SM120 CUDA ``__device__`` function
  3. ``emit_codec_air_ssa`` — Composable Apple AIR / LLVM IR SSA instructions
  4. ``emit_codec_ptx``     — SM120 PTX device function (``ptxas -arch=sm_120`` clean)
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any, Literal

from .codec_algebra import (
    AtomKind,
    BlockSplitSum,
    CodecAtom,
    CodecExpr,
    DiagonalGauge,
    KVCacheCodec,
    OrthoWrap,
    RecurrentCarryCodec,
    ResidualCode,
    ScaleFmt,
    SparseOutlierSplit,
    StreamLutCode,
    SubspaceSplitSum,
    WireCodecExpr,
    effective_bpe,
)
from .codec_registry import (
    IDENTITY_BASIS,
    OrthoKind,
    RAD_FWHT64_BASIS,
)


_MASK64 = (1 << 64) - 1
_RAD_BASE_MASK64 = int(RAD_FWHT64_BASIS.rad_sign_mask) & _MASK64
_E2M1_TABLE_U32 = 0xC8643210


# ---------------------------------------------------------------------------
# 1. Immutable Typed Micro-IR AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BufferSpec:
    """Typed buffer or scalar parameter in a ``CodecMicroProgram`` schema."""

    name: str
    dtype: str  # "u8" | "i8" | "u16" | "u32" | "f16" | "bf16" | "f32" | "u32_scalar"
    role: str  # "payload" | "scale" | "global_scale" | "diag" | "lut" | "coset" | "rans_lut" | "rans_state" | "rans_count" | "sparse_idx" | "sparse_val" | "selector" | "output"
    block_bytes: int
    is_scalar: bool = False
    read_only: bool = True


@dataclass(frozen=True)
class LoadBitsOp:
    """Packed byte/word load + lane-pair bitfield extraction (32 lanes x 2 elems = 64)."""

    out: str
    buf_name: str
    bitwidth: int  # 0 | 1 | 2 | 3 | 4 | 6 | 8 | 16 | 32
    packing: str  # "zero" | "packed_b1" | "packed_b2" | "packed_b3" | "nibble" | "packed6_3w8l" | "byte" | "u16" | "u32" | "rans" | "mealy_rans"
    block_size: int = 64
    byte_offset: int = 0
    signed: bool = False
    stratum: str = ""


@dataclass(frozen=True)
class DequantAtomOp:
    """Convert raw extracted lane-pair bit patterns to FP32 or INT8 values."""

    out: str
    src: str
    atom_kind: str  # "NVFP4" | "MXFP8" | "INT8" | "INT6" | "INT4" | "BF16" | "FP16" | "FP32" | "LUT16" | "LUT_I8" | "LATTICE_E8_I8" | "LATTICE_D4_I8" | "MEALY_RANS_I8" | "RANS_I8" | "ZERO"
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
    """Apply block scale (e4m3 / e8m0 / fp16 / fp32 / none) and optional row/global scale."""

    out: str
    src: str
    scale_buf: str | None
    scale_fmt: str  # "e4m3" | "e8m0" | "fp16" | "fp32" | "none"
    block_size: int = 64
    row_scale_buf: str | None = None
    global_scale_mode: str = "none"  # "none" | "global_f32" | "row_f32"


@dataclass(frozen=True)
class DiagonalGaugeOp:
    """Per-channel diagonal gauge rescale: D (encode) or D^{-1} (decode)."""

    out: str
    src: str
    diag_buf: str
    inverse: bool = True
    alpha: float = 0.5
    folded_into_norm: bool = True


@dataclass(frozen=True)
class OrthoTransformOp:
    """Orthogonal block-64 transform (FWHT64 / Rademacher-Walsh), honoring H^T = H."""

    out: str
    src: str
    kind: str  # "fwht64" | "ifwht64" | "rad_fwht64" | "rad_ifwht64" | "perm" | "rotation"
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
    """Combine multiple decoded/encoded SSA streams (add / masked direct-sum / select)."""

    out: str
    sources: tuple[str, ...]
    op: str = "add"  # "add" | "fma" | "select"
    stratum_ranges: tuple[tuple[int, int], ...] = ()
    selector: str | None = None
    kind: str = "generic"
    sparse_k: int = 0
    sparse_idx_buf: str | None = None
    sparse_val_buf: str | None = None
    sparse_i8_codomain: bool = False
    saturate_i8: bool = False
    residual_rank: int = 0
    residual_scale_buf: str | None = None


@dataclass(frozen=True)
class QuantEncodeOp:
    """Symmetric block quantize + bit-pack for wire / storage encoding."""

    out: str
    src: str
    out_buf: str
    scale_buf: str | None
    atom_kind: str  # "NVFP4" | "MXFP8" | "INT8" | "INT6" | "INT4" | "BF16" | "FP16" | "FP32" | "LUT16"
    scale_fmt: str  # "e4m3" | "e8m0" | "fp16" | "fp32" | "none"
    bitwidth: int
    packing: str  # "nibble" | "packed6_3w8l" | "byte" | "u16" | "u32"
    block_size: int = 64
    row_scale_buf: str | None = None
    global_scale_mode: str = "none"


CodecMicroOp = (
    LoadBitsOp
    | DequantAtomOp
    | ScaleApplyOp
    | DiagonalGaugeOp
    | OrthoTransformOp
    | CombineStrataOp
    | QuantEncodeOp
)


@dataclass(frozen=True)
class CodecMicroProgram:
    """Ordered SSA micro-IR program with buffer schema and algebraic metadata."""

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
# 2. Structural Helpers & Recursive Lowering (ALL 10 CodecExpr Variants)
# ---------------------------------------------------------------------------


def _match_trait_walsh_row(rad_sign_mask: int) -> tuple[bool, int, bool]:
    """Match a 64-bit sign mask to ``fwht64_rad_sign_walsh(j, walsh_row)`` (±1 parity).

    Returns ``(matched, walsh_row, negate_parity)``.
    """
    from .codec_algebra import recover_walsh_row64

    m = int(rad_sign_mask) & _MASK64
    xor_m = (m ^ _RAD_BASE_MASK64) & _MASK64
    r = recover_walsh_row64(xor_m)
    if r is not None:
        return (True, r, False)
    return (False, 0, False)


def _expr_is_adjoint(expr: CodecExpr) -> bool:
    """Recursively determine whether a ``CodecExpr`` carries adjoint/dual polarity."""
    if isinstance(expr, CodecAtom):
        return bool(expr.is_adjoint)
    if isinstance(expr, StreamLutCode):
        return bool(expr.is_adjoint)
    if isinstance(expr, DiagonalGauge):
        return _expr_is_adjoint(expr.inner)
    if isinstance(expr, OrthoWrap):
        return bool(expr.is_transposed) or _expr_is_adjoint(expr.inner)
    if isinstance(expr, SparseOutlierSplit):
        return _expr_is_adjoint(expr.bulk) or _expr_is_adjoint(expr.outlier)
    if isinstance(expr, BlockSplitSum):
        return bool(expr.is_adjoint) or any(_expr_is_adjoint(s.codec) for s in expr.strata)
    if isinstance(expr, SubspaceSplitSum):
        return bool(expr.is_adjoint) or _expr_is_adjoint(expr.subspace) or _expr_is_adjoint(expr.complement)
    if isinstance(expr, ResidualCode):
        return bool(expr.is_adjoint) or _expr_is_adjoint(expr.base) or _expr_is_adjoint(expr.residual)
    if isinstance(expr, RecurrentCarryCodec):
        return bool(expr.is_adjoint) or _expr_is_adjoint(expr.base) or _expr_is_adjoint(expr.carry)
    if isinstance(expr, KVCacheCodec):
        return bool(expr.is_adjoint) or _expr_is_adjoint(expr.hot) or _expr_is_adjoint(expr.cold)
    if isinstance(expr, WireCodecExpr):
        return bool(expr.is_adjoint) or _expr_is_adjoint(expr.payload)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


# Primitive atom physical layout metadata (leaf atoms only — zero composite codec switch tables).
_ATOM_PHYSICAL_SPEC: dict[AtomKind, dict[str, Any]] = {
    AtomKind.FP4_E2M1: {
        "atom_kind": "NVFP4",
        "bitwidth": 4,
        "packing": "nibble",
        "buf_dtype": "u8",
        "block_bytes": 32,
        "signed": False,
        "bias": 0,
        "scale_fmt": "e4m3",
        "scale_dtype": "u8",
        "scale_block_size": 16,
        "scale_block_bytes": 4,
        "global_scale_mode": "global_f32",
        "needs_lut": False,
    },
    AtomKind.FP8_E4M3: {
        "atom_kind": "MXFP8",
        "bitwidth": 8,
        "packing": "byte",
        "buf_dtype": "u8",
        "block_bytes": 64,
        "signed": False,
        "bias": 0,
        "scale_fmt": "e8m0",
        "scale_dtype": "u8",
        "scale_block_size": 32,
        "scale_block_bytes": 2,
        "global_scale_mode": "none",
        "needs_lut": False,
    },
    AtomKind.INT8: {
        "atom_kind": "INT8",
        "bitwidth": 8,
        "packing": "byte",
        "buf_dtype": "u8",
        "block_bytes": 64,
        "signed": True,
        "bias": 0,
        "scale_fmt": "fp16",
        "scale_dtype": "f16",
        "scale_block_size": 64,
        "scale_block_bytes": 2,
        "global_scale_mode": "none",
        "needs_lut": False,
    },
    AtomKind.INT6: {
        "atom_kind": "INT6",
        "bitwidth": 6,
        "packing": "packed6_3w8l",
        "buf_dtype": "u32",
        "block_bytes": 48,
        "signed": False,
        "bias": -31,
        "scale_fmt": "fp16",
        "scale_dtype": "f16",
        "scale_block_size": 64,
        "scale_block_bytes": 2,
        "global_scale_mode": "none",
        "needs_lut": False,
    },
    AtomKind.INT4: {
        "atom_kind": "INT4",
        "bitwidth": 4,
        "packing": "nibble",
        "buf_dtype": "u8",
        "block_bytes": 32,
        "signed": True,
        "bias": 0,
        "scale_fmt": "fp16",
        "scale_dtype": "f16",
        "scale_block_size": 64,
        "scale_block_bytes": 2,
        "global_scale_mode": "none",
        "needs_lut": False,
    },
    AtomKind.LUT4_16: {
        "atom_kind": "LUT16",
        "bitwidth": 4,
        "packing": "nibble",
        "buf_dtype": "u8",
        "block_bytes": 32,
        "signed": False,
        "bias": 0,
        "scale_fmt": "fp16",
        "scale_dtype": "f16",
        "scale_block_size": 64,
        "scale_block_bytes": 2,
        "global_scale_mode": "none",
        "needs_lut": True,
    },
    AtomKind.RVQ_27B: {
        "atom_kind": "LUT16",
        "bitwidth": 4,
        "packing": "nibble",
        "buf_dtype": "u8",
        "block_bytes": 32,
        "signed": False,
        "bias": 0,
        "scale_fmt": "fp16",
        "scale_dtype": "f16",
        "scale_block_size": 64,
        "scale_block_bytes": 2,
        "global_scale_mode": "none",
        "needs_lut": True,
    },
    AtomKind.BF16: {
        "atom_kind": "BF16",
        "bitwidth": 16,
        "packing": "u16",
        "buf_dtype": "u16",
        "block_bytes": 128,
        "signed": False,
        "bias": 0,
        "scale_fmt": "none",
        "scale_dtype": "",
        "scale_block_size": 64,
        "scale_block_bytes": 0,
        "global_scale_mode": "none",
        "needs_lut": False,
    },
    AtomKind.FP32: {
        "atom_kind": "FP32",
        "bitwidth": 32,
        "packing": "u32",
        "buf_dtype": "u32",
        "block_bytes": 256,
        "signed": False,
        "bias": 0,
        "scale_fmt": "none",
        "scale_dtype": "",
        "scale_block_size": 64,
        "scale_block_bytes": 0,
        "global_scale_mode": "none",
        "needs_lut": False,
    },
    AtomKind.ZERO: {
        "atom_kind": "ZERO",
        "bitwidth": 0,
        "packing": "zero",
        "buf_dtype": "u8",
        "block_bytes": 0,
        "signed": False,
        "bias": 0,
        "scale_fmt": "none",
        "scale_dtype": "",
        "scale_block_size": 64,
        "scale_block_bytes": 0,
        "global_scale_mode": "none",
        "needs_lut": False,
    },
    AtomKind.STREAM_LUT_I8: {
        "atom_kind": "LUT_I8",
        "bitwidth": 2,
        "packing": "packed_b2",
        "buf_dtype": "u8",
        "block_bytes": 16,
        "signed": False,
        "bias": 0,
        "scale_fmt": "none",
        "scale_dtype": "",
        "scale_block_size": 64,
        "scale_block_bytes": 0,
        "global_scale_mode": "row_f32",
        "needs_lut": True,
    },
}


def _contains_stream_lut(expr: CodecExpr) -> bool:
    if isinstance(expr, StreamLutCode):
        return True
    if isinstance(expr, (OrthoWrap, DiagonalGauge)):
        return _contains_stream_lut(expr.inner)
    if isinstance(expr, WireCodecExpr):
        return _contains_stream_lut(expr.payload)
    return False


class _LowerBuilder:
    def __init__(self, *, direction: Literal["decode", "encode"], skip_fwht: bool) -> None:
        self.direction = direction
        self.skip_fwht = bool(skip_fwht)
        self.ops: list[CodecMicroOp] = []
        self.inputs: list[BufferSpec] = []
        self.outputs: list[BufferSpec] = []
        self._input_names: set[str] = set()
        self._output_names: set[str] = set()
        self._ssa_idx = 0
        self.metal4_kernel: str = ""
        self.metal4_helpers: list[str] = []
        self.fc_lut_bits: int | None = None
        self.fc_sparse_outlier: int = 0

    def add_metal4_helper(self, name: str) -> None:
        if name and name not in self.metal4_helpers:
            self.metal4_helpers.append(name)

    def next_ssa(self, tag: str) -> str:
        name = f"v{self._ssa_idx}_{tag}"
        self._ssa_idx += 1
        return name

    def add_input(self, spec: BufferSpec) -> None:
        if spec.name not in self._input_names:
            self._input_names.add(spec.name)
            self.inputs.append(spec)

    def add_output(self, spec: BufferSpec) -> None:
        if spec.name not in self._output_names:
            self._output_names.add(spec.name)
            self.outputs.append(spec)

    def _emit_ortho(self, expr: OrthoWrap, src: str, *, is_encode: bool) -> str:
        basis = expr.basis
        if basis == IDENTITY_BASIS or basis.kind == OrthoKind.NONE:
            return src
        if self.skip_fwht and basis.is_hadamard:
            return src

        out = self.next_ssa("ortho")
        if basis.kind == OrthoKind.PLAIN_FWHT:
            # H^T = H and H^{-1} = H (exact self-adjoint involution).
            self.ops.append(
                OrthoTransformOp(
                    out=out,
                    src=src,
                    kind="fwht64" if is_encode else "ifwht64",
                    block_size=basis.block_size,
                    is_transposed=False,
                    is_self_adjoint=True,
                )
            )
            return out

        if basis.kind == OrthoKind.RADEMACHER_FWHT:
            # Forward U = H * S (pre-sign then FWHT64); inverse U^{-1} = S * H (FWHT64 then post-sign).
            mask = int(basis.rad_sign_mask) & _MASK64
            matched, wrow, neg_parity = _match_trait_walsh_row(mask)
            self.ops.append(
                OrthoTransformOp(
                    out=out,
                    src=src,
                    kind="rad_fwht64" if is_encode else "rad_ifwht64",
                    block_size=basis.block_size,
                    rad_sign_mask=mask,
                    walsh_row=wrow,
                    uses_trait_walsh=matched,
                    negate_sign_parity=neg_parity,
                    apply_pre_sign=is_encode,
                    apply_post_sign=not is_encode,
                    is_transposed=bool(expr.is_transposed),
                    is_self_adjoint=True,
                )
            )
            return out

        # Non-Hadamard orthogonal bases (PERM, ROTATION, ROPE, ROUTER_PROJ).
        self.ops.append(
            OrthoTransformOp(
                out=out,
                src=src,
                kind=basis.kind.value,
                block_size=basis.block_size,
                is_transposed=bool(expr.is_transposed) if is_encode else (not bool(expr.is_transposed)),
                is_self_adjoint=False,
            )
        )
        return out

    def _emit_stream_lut_scale(self, expr: StreamLutCode, src: str, pfx: str) -> str:
        cur = src
        if expr.scale_fmt == ScaleFmt.PER_ROW_FP32:
            rscale_buf = f"{pfx}rscale"
            self.add_input(
                BufferSpec(
                    name=rscale_buf,
                    dtype="f32",
                    role="global_scale",
                    block_bytes=4,
                )
            )
            sc_v = self.next_ssa("sc")
            self.ops.append(
                ScaleApplyOp(
                    out=sc_v,
                    src=cur,
                    scale_buf=None,
                    scale_fmt="none",
                    block_size=expr.block_size,
                    row_scale_buf=rscale_buf,
                    global_scale_mode="row_f32",
                )
            )
            cur = sc_v
        elif expr.scale_fmt == ScaleFmt.BLK64_FP16:
            scale_buf = f"{pfx}scale"
            self.add_input(
                BufferSpec(
                    name=scale_buf,
                    dtype="f16",
                    role="scale",
                    block_bytes=2,
                )
            )
            sc_v = self.next_ssa("sc")
            self.ops.append(
                ScaleApplyOp(
                    out=sc_v,
                    src=cur,
                    scale_buf=scale_buf,
                    scale_fmt="fp16",
                    block_size=expr.block_size,
                )
            )
            cur = sc_v
        return cur

    def _lower_stream_lut_decode(self, expr: StreamLutCode, pfx: str, *, apply_scale: bool = True) -> str:
        b = int(expr.bits_per_index)
        packing = {1: "packed_b1", 2: "packed_b2", 3: "packed_b3", 4: "nibble", 6: "packed6_3w8l"}[b]
        buf_dtype = "u32" if b == 6 else "u8"
        block_bytes = (64 * b) // 8
        is_i8 = expr.codebook_codomain == "int8"

        self.metal4_kernel = expr.metal4_kernel_name
        self.fc_lut_bits = b
        for helper in expr.metal4_helper_names:
            self.add_metal4_helper(helper)

        if expr.entropy_wrap in ("mealy_rans", "rans"):
            ent = expr.entropy_wrap
            words_buf = f"{pfx}rans_words"
            states_buf = f"{pfx}rans_states"
            counts_buf = f"{pfx}rans_counts"
            rlut_buf = f"{pfx}rans_lut"
            self.add_input(BufferSpec(name=words_buf, dtype="u16", role="payload", block_bytes=64))
            self.add_input(BufferSpec(name=states_buf, dtype="u32", role="rans_state", block_bytes=128))
            self.add_input(BufferSpec(name=counts_buf, dtype="u16", role="rans_count", block_bytes=64))
            self.add_input(
                BufferSpec(
                    name=rlut_buf,
                    dtype="u32",
                    role="rans_lut",
                    block_bytes=8192 if ent == "mealy_rans" else 4096,
                )
            )
            raw_v = self.next_ssa("rans_bits")
            self.ops.append(
                LoadBitsOp(
                    out=raw_v,
                    buf_name=words_buf,
                    bitwidth=16,
                    packing="mealy_rans" if ent == "mealy_rans" else "rans",
                    block_size=expr.block_size,
                    signed=False,
                    stratum=pfx.rstrip("_"),
                )
            )
            dq_v = self.next_ssa("rans")
            self.ops.append(
                DequantAtomOp(
                    out=dq_v,
                    src=raw_v,
                    atom_kind="MEALY_RANS_I8" if ent == "mealy_rans" else "RANS_I8",
                    lut_buf=rlut_buf,
                    bias=0,
                    lut_entries=1024,
                    output_codomain="i8" if is_i8 else "f32",
                    entropy_wrap=ent,
                    rans_words_buf=words_buf,
                    rans_lut_buf=rlut_buf,
                    rans_state_buf=states_buf,
                    rans_count_buf=counts_buf,
                )
            )
            cur = dq_v
        else:
            stage_vals: list[str] = []
            multi = expr.stages > 1
            for st in range(expr.stages):
                spfx = f"{pfx}s{st}_" if multi else pfx
                data_name, lut_buf = f"{spfx}data", f"{spfx}lut"
                self.add_input(BufferSpec(name=data_name, dtype=buf_dtype, role="payload", block_bytes=block_bytes))
                raw_v = self.next_ssa(f"bits_s{st}" if multi else "bits")
                self.ops.append(LoadBitsOp(out=raw_v, buf_name=data_name, bitwidth=b, packing=packing, block_size=expr.block_size, signed=False, stratum=spfx.rstrip("_")))
                self.add_input(BufferSpec(name=lut_buf, dtype="i8" if is_i8 else "f32", role="lut", block_bytes=expr.lut_entries * (1 if is_i8 else 4)))
                dq_v = self.next_ssa(f"deq_s{st}" if multi else "deq")
                self.ops.append(DequantAtomOp(out=dq_v, src=raw_v, atom_kind="LUT_I8" if is_i8 else "LUT16", lut_buf=lut_buf, bias=0, lut_entries=expr.lut_entries, output_codomain="i8" if is_i8 else "f32", rvq_stages=expr.stages))
                stage_vals.append(dq_v)
            if multi:
                cur = self.next_ssa("rvq")
                self.ops.append(CombineStrataOp(out=cur, sources=tuple(stage_vals), op="add", kind="dual_rvq" if expr.stages == 2 else "rvq", saturate_i8=is_i8))
            else:
                cur = stage_vals[0]

        if expr.lattice_coset in ("e8", "d8", "d4"):
            lat = expr.lattice_coset
            coset_buf = f"{pfx}coset"
            self.add_input(
                BufferSpec(
                    name=coset_buf,
                    dtype="u8",
                    role="coset",
                    block_bytes=8 if lat in ("e8", "d8") else 16,
                )
            )
            lat_v = self.next_ssa(f"lat_{lat}")
            self.ops.append(
                DequantAtomOp(
                    out=lat_v,
                    src=cur,
                    atom_kind="LATTICE_E8_I8" if lat in ("e8", "d8") else "LATTICE_D4_I8",
                    lut_buf=None,
                    bias=0,
                    lut_entries=0,
                    output_codomain="i8" if is_i8 else "f32",
                    lattice_coset=lat,
                    coset_buf=coset_buf,
                )
            )
            cur = lat_v

        if apply_scale:
            cur = self._emit_stream_lut_scale(expr, cur, pfx)
        return cur

    def lower_decode(self, expr: CodecExpr, pfx: str = "") -> str:
        if isinstance(expr, StreamLutCode):
            return self._lower_stream_lut_decode(expr, pfx, apply_scale=True)

        if isinstance(expr, CodecAtom):
            if expr.kind == AtomKind.ZERO:
                if not self.metal4_kernel:
                    self.metal4_kernel = "mg_wcodec_stream_lut_i8_nax_64"
                if self.fc_lut_bits is None:
                    self.fc_lut_bits = 0
                raw_v = self.next_ssa("zero_bits")
                self.ops.append(
                    LoadBitsOp(
                        out=raw_v,
                        buf_name="",
                        bitwidth=0,
                        packing="zero",
                        block_size=64,
                        signed=False,
                        stratum=pfx.rstrip("_"),
                    )
                )
                dq_v = self.next_ssa("zero")
                self.ops.append(
                    DequantAtomOp(
                        out=dq_v,
                        src=raw_v,
                        atom_kind="ZERO",
                        lut_buf=None,
                        bias=0,
                        lut_entries=0,
                        output_codomain="i8",
                    )
                )
                return dq_v
            spec = _ATOM_PHYSICAL_SPEC[expr.kind]
            data_name = f"{pfx}data"
            self.add_input(
                BufferSpec(
                    name=data_name,
                    dtype=spec["buf_dtype"],
                    role="payload",
                    block_bytes=spec["block_bytes"],
                )
            )
            raw_v = self.next_ssa("bits")
            self.ops.append(
                LoadBitsOp(
                    out=raw_v,
                    buf_name=data_name,
                    bitwidth=spec["bitwidth"],
                    packing=spec["packing"],
                    block_size=64,
                    signed=spec["signed"],
                    stratum=pfx.rstrip("_"),
                )
            )
            atom_lut_buf: str | None = None
            if spec["needs_lut"]:
                atom_lut_buf = f"{pfx}lut"
                self.add_input(
                    BufferSpec(
                        name=atom_lut_buf,
                        dtype="f32",
                        role="lut",
                        block_bytes=64,
                    )
                )
            dq_v = self.next_ssa("deq")
            self.ops.append(
                DequantAtomOp(
                    out=dq_v,
                    src=raw_v,
                    atom_kind=spec["atom_kind"],
                    lut_buf=atom_lut_buf,
                    bias=spec["bias"],
                )
            )
            cur = dq_v
            if spec["scale_fmt"] != "none" or spec["global_scale_mode"] != "none":
                atom_scale_buf: str | None = f"{pfx}scale" if spec["scale_fmt"] != "none" else None
                if atom_scale_buf is not None:
                    self.add_input(
                        BufferSpec(
                            name=atom_scale_buf,
                            dtype=spec["scale_dtype"],
                            role="scale",
                            block_bytes=spec["scale_block_bytes"],
                        )
                    )
                gscale_buf: str | None = None
                if spec["global_scale_mode"] != "none":
                    gscale_buf = f"{pfx}gscale"
                    self.add_input(
                        BufferSpec(
                            name=gscale_buf,
                            dtype="f32",
                            role="global_scale",
                            block_bytes=4,
                        )
                    )
                sc_v = self.next_ssa("sc")
                self.ops.append(
                    ScaleApplyOp(
                        out=sc_v,
                        src=cur,
                        scale_buf=atom_scale_buf,
                        scale_fmt=spec["scale_fmt"],
                        block_size=spec["scale_block_size"],
                        row_scale_buf=gscale_buf,
                        global_scale_mode=spec["global_scale_mode"],
                    )
                )
                cur = sc_v
            return cur

        if isinstance(expr, OrthoWrap):
            inner_v = self.lower_decode(expr.inner, pfx)
            return self._emit_ortho(expr, inner_v, is_encode=False)

        if isinstance(expr, DiagonalGauge):
            inner_v = self.lower_decode(expr.inner, pfx)
            diag_buf = f"{pfx}diag"
            self.add_input(
                BufferSpec(
                    name=diag_buf,
                    dtype="f32",
                    role="diag",
                    block_bytes=256,
                )
            )
            out_v = self.next_ssa("diag")
            self.ops.append(
                DiagonalGaugeOp(
                    out=out_v,
                    src=inner_v,
                    diag_buf=diag_buf,
                    inverse=True,
                    alpha=float(expr.alpha),
                    folded_into_norm=bool(expr.folded_into_norm),
                )
            )
            return out_v

        if isinstance(expr, BlockSplitSum):
            active = [s for s in expr.strata if s.width > 0]
            if not active:
                raise ValueError("BlockSplitSum has no active strata with width > 0")
            if len(active) == 1:
                return self.lower_decode(active[0].codec, pfx)
            vals = [
                self.lower_decode(s.codec, f"{pfx}s{i}_")
                for i, s in enumerate(active)
            ]
            tot = sum(s.width for s in active)
            ranges: list[tuple[int, int]] = []
            if tot == 64:
                cur_pos = 0
                for s in active:
                    ranges.append((cur_pos, cur_pos + s.width))
                    cur_pos += s.width
            out_v = self.next_ssa("bsplit")
            self.ops.append(
                CombineStrataOp(
                    out=out_v,
                    sources=tuple(vals),
                    op="add",
                    stratum_ranges=tuple(ranges),
                    kind="block_split",
                )
            )
            return out_v

        if isinstance(expr, SubspaceSplitSum):
            v_sub = self.lower_decode(expr.subspace, f"{pfx}sub_")
            v_comp = self.lower_decode(expr.complement, f"{pfx}comp_")
            out_v = self.next_ssa("subspace")
            self.ops.append(
                CombineStrataOp(
                    out=out_v,
                    sources=(v_sub, v_comp),
                    op="add",
                    kind="subspace_split",
                )
            )
            return out_v

        if isinstance(expr, ResidualCode):
            v_base = self.lower_decode(expr.base, f"{pfx}base_")
            v_res = self.lower_decode(expr.residual, f"{pfx}res_")
            sum_v = self.next_ssa("resadd")
            res_scale_buf: str | None = None
            if expr.rank_r > 0:
                res_scale_buf = f"{pfx}res_scale"
                self.add_input(
                    BufferSpec(name=res_scale_buf, dtype="f32", role="global_scale", block_bytes=4)
                )
            self.ops.append(
                CombineStrataOp(
                    out=sum_v,
                    sources=(v_base, v_res),
                    op="fma" if res_scale_buf is not None else "add",
                    kind="residual",
                    residual_rank=int(expr.rank_r),
                    residual_scale_buf=res_scale_buf,
                )
            )
            if expr.mmse_gauge:
                gain_buf = f"{pfx}mmse_gain"
                self.add_input(
                    BufferSpec(
                        name=gain_buf,
                        dtype="f32",
                        role="global_scale",
                        block_bytes=4,
                    )
                )
                out_v = self.next_ssa("mmse")
                self.ops.append(
                    ScaleApplyOp(
                        out=out_v,
                        src=sum_v,
                        scale_buf=None,
                        scale_fmt="none",
                        block_size=64,
                        row_scale_buf=gain_buf,
                        global_scale_mode="global_f32",
                    )
                )
                return out_v
            return sum_v

        if isinstance(expr, SparseOutlierSplit):
            if (
                isinstance(expr.outlier, CodecAtom)
                and expr.outlier.kind == AtomKind.INT8
                and expr.k_outliers > 0
                and (isinstance(expr.bulk, StreamLutCode) or _contains_stream_lut(expr.bulk))
            ):
                v_bulk = (
                    self._lower_stream_lut_decode(expr.bulk, f"{pfx}bulk_", apply_scale=False)
                    if isinstance(expr.bulk, StreamLutCode)
                    else self.lower_decode(expr.bulk, f"{pfx}bulk_")
                )
                sp_idx_buf, sp_val_buf = f"{pfx}sp_idx", f"{pfx}sp_val"
                self.add_input(BufferSpec(name=sp_idx_buf, dtype="u8", role="sparse_idx", block_bytes=int(expr.k_outliers)))
                self.add_input(BufferSpec(name=sp_val_buf, dtype="i8", role="sparse_val", block_bytes=int(expr.k_outliers)))
                self.fc_sparse_outlier = int(expr.k_outliers)
                self.add_metal4_helper("mg_wcodec_sparse_outlier_dot_i8")
                sp_v = self.next_ssa("sparse")
                self.ops.append(
                    CombineStrataOp(
                        out=sp_v, sources=(v_bulk,), op="add", kind="sparse_outlier",
                        sparse_k=int(expr.k_outliers), sparse_idx_buf=sp_idx_buf,
                        sparse_val_buf=sp_val_buf, sparse_i8_codomain=True, saturate_i8=True,
                    )
                )
                return self._emit_stream_lut_scale(expr.bulk, sp_v, f"{pfx}bulk_") if isinstance(expr.bulk, StreamLutCode) else sp_v
            v_bulk = self.lower_decode(expr.bulk, f"{pfx}bulk_")
            v_out = self.lower_decode(expr.outlier, f"{pfx}out_")
            out_v = self.next_ssa("sparse")
            self.ops.append(
                CombineStrataOp(
                    out=out_v,
                    sources=(v_bulk, v_out),
                    op="add",
                    kind="sparse_outlier",
                    sparse_k=int(expr.k_outliers),
                )
            )
            return out_v

        if isinstance(expr, RecurrentCarryCodec):
            v_base = self.lower_decode(expr.base, f"{pfx}base_")
            v_carry = self.lower_decode(expr.carry, f"{pfx}carry_")
            out_v = self.next_ssa("carry")
            self.ops.append(
                CombineStrataOp(
                    out=out_v,
                    sources=(v_base, v_carry),
                    op="add",
                    kind="recurrent_carry",
                )
            )
            return out_v

        if isinstance(expr, KVCacheCodec):
            v_hot = self.lower_decode(expr.hot, f"{pfx}hot_")
            v_cold = self.lower_decode(expr.cold, f"{pfx}cold_")
            sel_name = f"{pfx}is_hot"
            self.add_input(
                BufferSpec(
                    name=sel_name,
                    dtype="u32_scalar",
                    role="selector",
                    block_bytes=0,
                    is_scalar=True,
                )
            )
            out_v = self.next_ssa("kv")
            self.ops.append(
                CombineStrataOp(
                    out=out_v,
                    sources=(v_hot, v_cold),
                    op="select",
                    selector=sel_name,
                    kind="kv_cache",
                )
            )
            return out_v

        if isinstance(expr, WireCodecExpr):
            return self.lower_decode(expr.payload, pfx)

        raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

    def lower_encode(self, expr: CodecExpr, src: str, pfx: str = "") -> str:
        if isinstance(expr, WireCodecExpr):
            return self.lower_encode(expr.payload, src, pfx)

        if isinstance(expr, DiagonalGauge):
            diag_buf = f"{pfx}diag"
            self.add_input(
                BufferSpec(
                    name=diag_buf,
                    dtype="f32",
                    role="diag",
                    block_bytes=256,
                )
            )
            gauged = self.next_ssa("diag")
            self.ops.append(
                DiagonalGaugeOp(
                    out=gauged,
                    src=src,
                    diag_buf=diag_buf,
                    inverse=False,
                    alpha=float(expr.alpha),
                    folded_into_norm=bool(expr.folded_into_norm),
                )
            )
            return self.lower_encode(expr.inner, gauged, pfx)

        if isinstance(expr, OrthoWrap):
            rot = self._emit_ortho(expr, src, is_encode=True)
            return self.lower_encode(expr.inner, rot, pfx)

        if isinstance(expr, StreamLutCode):
            b = int(expr.bits_per_index)
            packing = {1: "packed_b1", 2: "packed_b2", 3: "packed_b3", 4: "nibble", 6: "packed6_3w8l"}[b]
            buf_dtype = "u32" if b == 6 else "u8"
            block_bytes = (64 * b) // 8
            stage_pfxs = [f"{pfx}s{st}_" for st in range(expr.stages)] if expr.stages > 1 else [pfx]
            q_out = src
            for spfx in stage_pfxs:
                out_buf = f"{spfx}data"
                self.add_output(BufferSpec(name=out_buf, dtype=buf_dtype, role="output", block_bytes=block_bytes, read_only=False))
                scale_buf = f"{pfx}scale" if (expr.scale_fmt == ScaleFmt.BLK64_FP16 and spfx == stage_pfxs[-1]) else None
                scale_fmt = "fp16" if scale_buf is not None else "none"
                if scale_buf is not None:
                    self.add_output(BufferSpec(name=scale_buf, dtype="f16", role="scale", block_bytes=2, read_only=False))
                q_out = self.next_ssa("qenc")
                self.ops.append(
                    QuantEncodeOp(
                        out=q_out, src=src, out_buf=out_buf, scale_buf=scale_buf,
                        atom_kind="LUT_I8" if expr.codebook_codomain == "int8" else "LUT16",
                        scale_fmt=scale_fmt, bitwidth=b, packing=packing, block_size=expr.block_size,
                    )
                )
            return q_out

        if isinstance(expr, CodecAtom):
            if expr.kind == AtomKind.ZERO:
                return src
            spec = _ATOM_PHYSICAL_SPEC[expr.kind]
            out_buf = f"{pfx}data"
            self.add_output(
                BufferSpec(
                    name=out_buf,
                    dtype=spec["buf_dtype"],
                    role="output",
                    block_bytes=spec["block_bytes"],
                    read_only=False,
                )
            )
            enc_scale_buf: str | None = None
            if spec["scale_fmt"] != "none":
                enc_scale_buf = f"{pfx}scale"
                self.add_output(
                    BufferSpec(
                        name=enc_scale_buf,
                        dtype=spec["scale_dtype"],
                        role="scale",
                        block_bytes=spec["scale_block_bytes"],
                        read_only=False,
                    )
                )
            gscale_buf: str | None = None
            if spec["global_scale_mode"] != "none":
                gscale_buf = f"{pfx}gscale"
                self.add_output(
                    BufferSpec(
                        name=gscale_buf,
                        dtype="f32",
                        role="global_scale",
                        block_bytes=4,
                        read_only=False,
                    )
                )
            q_out = self.next_ssa("qenc")
            self.ops.append(
                QuantEncodeOp(
                    out=q_out,
                    src=src,
                    out_buf=out_buf,
                    scale_buf=enc_scale_buf,
                    atom_kind=spec["atom_kind"],
                    scale_fmt=spec["scale_fmt"],
                    bitwidth=spec["bitwidth"],
                    packing=spec["packing"],
                    block_size=spec["scale_block_size"],
                    row_scale_buf=gscale_buf,
                    global_scale_mode=spec["global_scale_mode"],
                )
            )
            return q_out

        if isinstance(expr, BlockSplitSum):
            active = [s for s in expr.strata if s.width > 0]
            if not active:
                raise ValueError("BlockSplitSum has no active strata with width > 0")
            if len(active) == 1:
                return self.lower_encode(active[0].codec, src, pfx)
            last = src
            for i, s in enumerate(active):
                last = self.lower_encode(s.codec, src, f"{pfx}s{i}_")
            return last

        if isinstance(expr, SubspaceSplitSum):
            self.lower_encode(expr.subspace, src, f"{pfx}sub_")
            return self.lower_encode(expr.complement, src, f"{pfx}comp_")

        if isinstance(expr, ResidualCode):
            self.lower_encode(expr.base, src, f"{pfx}base_")
            return self.lower_encode(expr.residual, src, f"{pfx}res_")

        if isinstance(expr, SparseOutlierSplit):
            self.lower_encode(expr.bulk, src, f"{pfx}bulk_")
            return self.lower_encode(expr.outlier, src, f"{pfx}out_")

        if isinstance(expr, RecurrentCarryCodec):
            self.lower_encode(expr.base, src, f"{pfx}base_")
            return self.lower_encode(expr.carry, src, f"{pfx}carry_")

        if isinstance(expr, KVCacheCodec):
            self.lower_encode(expr.hot, src, f"{pfx}hot_")
            return self.lower_encode(expr.cold, src, f"{pfx}cold_")

        raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def lower_codec_expr(
    expr: CodecExpr,
    *,
    direction: str = "decode",
    skip_fwht: bool = False,
) -> CodecMicroProgram:
    """Recursively lower any ``CodecExpr`` into a compositional ``CodecMicroProgram``."""
    if direction not in ("decode", "encode"):
        raise ValueError(f"direction must be 'decode' or 'encode', got {direction!r}")
    dir_lit: Literal["decode", "encode"] = "decode" if direction == "decode" else "encode"
    builder = _LowerBuilder(direction=dir_lit, skip_fwht=skip_fwht)
    outputs: tuple[BufferSpec, ...]
    if dir_lit == "decode":
        res = builder.lower_decode(expr)
        outputs = (
            BufferSpec(
                name="out_pair",
                dtype="f32",
                role="output",
                block_bytes=256,
                read_only=False,
            ),
        )
    else:
        res = builder.lower_encode(expr, "in_pair")
        outputs = tuple(builder.outputs)

    return CodecMicroProgram(
        ops=tuple(builder.ops),
        inputs=tuple(builder.inputs),
        outputs=outputs,
        result_ssa=res,
        direction=dir_lit,
        source_expr=expr,
        effective_bpe=effective_bpe(expr),
        is_adjoint=_expr_is_adjoint(expr),
        skip_fwht=bool(skip_fwht),
        block_size=64,
        metal4_kernel=builder.metal4_kernel,
        metal4_helpers=tuple(builder.metal4_helpers),
        fc_lut_bits=builder.fc_lut_bits,
        fc_sparse_outlier=builder.fc_sparse_outlier,
    )


# ---------------------------------------------------------------------------
# 3. Backend Emitter 1: Metal 4 MSL (calls rdma/mesh-fwht-traits.h)
# ---------------------------------------------------------------------------


def _msl_param_type(spec: BufferSpec) -> str:
    if spec.is_scalar:
        return "uint"
    qual = "device const" if spec.read_only else "device"
    dt_map = {
        "u8": "uchar",
        "i8": "char",
        "u16": "ushort",
        "u32": "uint",
        "f16": "half",
        "bf16": "bfloat",
        "f32": "float",
    }
    return f"{qual} {dt_map[spec.dtype]}*"


def _msl_e4m3_decode_expr(u8_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint {pfx}_u = uint({u8_var});",
        f"    const uint {pfx}_s = ({pfx}_u & 0x80u) << 24u;",
        f"    const uint {pfx}_e = ({pfx}_u >> 3u) & 0xFu;",
        f"    const uint {pfx}_m = {pfx}_u & 0x7u;",
        f"    float {out_var} = 0.0f;",
        f"    if ({pfx}_e == 0u) {{",
        f"        float {pfx}_sub = float({pfx}_m) * (1.0f / 512.0f);",
        f"        {out_var} = {pfx}_s ? -{pfx}_sub : {pfx}_sub;",
        f"    }} else if (!({pfx}_e == 15u && {pfx}_m == 7u)) {{",
        f"        {out_var} = as_type<float>({pfx}_s | (({pfx}_e + 120u) << 23u) | ({pfx}_m << 20u));",
        f"    }}",
    ]


def _msl_e8m0_decode_expr(u8_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint {pfx}_e8 = uint({u8_var});",
        f"    const float {out_var} = ({pfx}_e8 == 255u) ? 0.0f : (({pfx}_e8 == 0u) ? as_type<float>(0x00400000u) : as_type<float>({pfx}_e8 << 23u));",
    ]


def _msl_e2m1_decode_expr(nib_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint {pfx}_mag2 = (0xC8643210u >> (({nib_var} & 7u) << 2u)) & 0xFu;",
        f"    const float {pfx}_mag = float({pfx}_mag2) * 0.5f;",
        f"    const float {out_var} = ({nib_var} & 8u) ? -{pfx}_mag : {pfx}_mag;",
    ]


def _msl_e2m1_encode_lines(val_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint {pfx}_sg = (as_type<uint>({val_var}) >> 28u) & 8u;",
        f"    const float {pfx}_av = fabs({val_var});",
        f"    uint {pfx}_mg = 0u;",
        f"    if ({pfx}_av > 0.25f) {pfx}_mg = 1u;",
        f"    if ({pfx}_av >= 0.75f) {pfx}_mg = 2u;",
        f"    if ({pfx}_av > 1.25f) {pfx}_mg = 3u;",
        f"    if ({pfx}_av >= 1.75f) {pfx}_mg = 4u;",
        f"    if ({pfx}_av > 2.5f) {pfx}_mg = 5u;",
        f"    if ({pfx}_av >= 3.5f) {pfx}_mg = 6u;",
        f"    if ({pfx}_av > 5.0f) {pfx}_mg = 7u;",
        f"    const uint {out_var} = {pfx}_sg | {pfx}_mg;",
    ]


def _msl_e4m3_encode_lines(val_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint {pfx}_es = (as_type<uint>({val_var}) >> 24u) & 0x80u;",
        f"    const float {pfx}_ea = clamp(fabs({val_var}), 0.0f, 448.0f);",
        f"    uchar {out_var};",
        f"    if ({pfx}_ea < (1.0f / 64.0f)) {{",
        f"        uint {pfx}_em = uint(clamp(int(rint({pfx}_ea * 512.0f)), 0, 8));",
        f"        {out_var} = ({pfx}_em == 8u) ? uchar({pfx}_es | (1u << 3u)) : uchar({pfx}_es | {pfx}_em);",
        f"    }} else {{",
        f"        uint {pfx}_fb = as_type<uint>({pfx}_ea);",
        f"        int {pfx}_ex = int(({pfx}_fb >> 23u) & 0xFFu) - 120;",
        f"        uint {pfx}_m23 = {pfx}_fb & 0x7FFFFFu;",
        f"        uint {pfx}_em = {pfx}_m23 >> 20u;",
        f"        uint {pfx}_rem = {pfx}_m23 & 0xFFFFFu;",
        f"        if ({pfx}_rem > 0x80000u || ({pfx}_rem == 0x80000u && ({pfx}_em & 1u) != 0u)) {{",
        f"            {pfx}_em++;",
        f"            if ({pfx}_em == 8u) {{ {pfx}_em = 0u; {pfx}_ex++; }}",
        f"        }}",
        f"        if ({pfx}_ex >= 15 && {pfx}_em >= 6u) {{ {pfx}_ex = 15; {pfx}_em = 6u; }}",
        f"        {out_var} = uchar({pfx}_es | (uint({pfx}_ex) << 3u) | {pfx}_em);",
        f"    }}",
    ]


def emit_codec_msl(prog: CodecMicroProgram, fn_name: str) -> str:
    """Emit a compilable Metal 4 MSL device function consuming ONLY ``CodecMicroProgram``.

    Expects ``kMeshFwhtCoreMSL`` from ``rdma/mesh-fwht-traits.h`` to be prepended.
    """
    params: list[str] = []
    if prog.direction == "encode":
        params.extend(["float in_pair_a", "float in_pair_b"])
    for spec in prog.inputs:
        params.append(f"{_msl_param_type(spec)} {spec.name}")
    if prog.direction == "encode":
        for spec in prog.outputs:
            params.append(f"{_msl_param_type(spec)} {spec.name}")
    params.append("uint lane")
    if prog.direction == "decode":
        params.extend(["thread float& out_a", "thread float& out_b"])

    lines: list[str] = []
    if prog.metal4_kernel or prog.metal4_helpers:
        helpers_s = ", ".join(prog.metal4_helpers) if prog.metal4_helpers else "none"
        lines.append(
            f"// Metal 4 dispatch: kernel={prog.metal4_kernel or 'generic'} "
            f"FC_LUT_BITS={prog.fc_lut_bits} FC_SPARSE_OUTLIER={prog.fc_sparse_outlier} "
            f"helpers=[{helpers_s}]"
        )
    lines.extend([
        f"inline void {fn_name}(",
        "    " + ",\n    ".join(params) + ") {",
    ])

    for op in prog.ops:
        if isinstance(op, LoadBitsOp):
            va, vb = f"{op.out}_a", f"{op.out}_b"
            if op.packing in ("rans", "mealy_rans"):
                continue
            elif op.packing == "zero":
                lines.append(f"    const uint {va} = 0u;")
                lines.append(f"    const uint {vb} = 0u;")
            elif op.packing == "packed_b1":
                lines.append(f"    const uchar {op.out}_raw = {op.buf_name}[lane >> 2u];")
                lines.append(f"    const uint {op.out}_sh = (lane & 3u) * 2u;")
                lines.append(f"    const uint {va} = uint(({op.out}_raw >> {op.out}_sh) & 1u);")
                lines.append(f"    const uint {vb} = uint(({op.out}_raw >> ({op.out}_sh + 1u)) & 1u);")
            elif op.packing == "packed_b2":
                lines.append(f"    const uchar {op.out}_raw = {op.buf_name}[lane >> 1u];")
                lines.append(f"    const uint {op.out}_sh = (lane & 1u) * 4u;")
                lines.append(f"    const uint {va} = uint(({op.out}_raw >> {op.out}_sh) & 3u);")
                lines.append(f"    const uint {vb} = uint(({op.out}_raw >> ({op.out}_sh + 2u)) & 3u);")
            elif op.packing == "packed_b3":
                lines.append(f"    const uint {op.out}_bit = lane * 6u;")
                lines.append(f"    const uint {op.out}_by = {op.out}_bit >> 3u;")
                lines.append(f"    const uint {op.out}_sh = {op.out}_bit & 7u;")
                lines.append(f"    const uint {op.out}_w = uint({op.buf_name}[{op.out}_by]) | (uint({op.buf_name}[{op.out}_by + 1u]) << 8u);")
                lines.append(f"    const uint {va} = ({op.out}_w >> {op.out}_sh) & 7u;")
                lines.append(f"    const uint {vb} = ({op.out}_w >> ({op.out}_sh + 3u)) & 7u;")
            elif op.packing == "nibble":
                lines.append(f"    const uchar {op.out}_raw = {op.buf_name}[lane];")
                lines.append(f"    const uint {va} = uint({op.out}_raw & 0xFu);")
                lines.append(f"    const uint {vb} = uint(({op.out}_raw >> 4u) & 0xFu);")
            elif op.packing == "packed6_3w8l":
                lines.append(f"    const uint {op.out}_bit = lane * 12u;")
                lines.append(f"    const uint {op.out}_word = {op.out}_bit >> 5u;")
                lines.append(f"    const uint {op.out}_sh = {op.out}_bit & 31u;")
                lines.append(f"    const uint {op.out}_lo = {op.buf_name}[{op.out}_word];")
                lines.append(
                    f"    const uint {op.out}_hi = ({op.out}_sh > 20u) ? {op.buf_name}[{op.out}_word + 1u] : 0u;"
                )
                lines.append(
                    f"    const uint {op.out}_u12 = (({op.out}_lo >> {op.out}_sh) | (({op.out}_sh > 20u) ? ({op.out}_hi << (32u - {op.out}_sh)) : 0u)) & 0xFFFu;"
                )
                lines.append(f"    const uint {va} = {op.out}_u12 & 63u;")
                lines.append(f"    const uint {vb} = ({op.out}_u12 >> 6u) & 63u;")
            elif op.packing == "byte":
                lines.append(f"    const uint {va} = uint({op.buf_name}[lane * 2u]);")
                lines.append(f"    const uint {vb} = uint({op.buf_name}[lane * 2u + 1u]);")
            elif op.packing == "u16":
                lines.append(f"    const uint {va} = uint({op.buf_name}[lane * 2u]);")
                lines.append(f"    const uint {vb} = uint({op.buf_name}[lane * 2u + 1u]);")
            elif op.packing == "u32":
                lines.append(f"    const uint {va} = {op.buf_name}[lane * 2u];")
                lines.append(f"    const uint {vb} = {op.buf_name}[lane * 2u + 1u];")
            else:
                raise ValueError(f"Unsupported packing: {op.packing!r}")

        elif isinstance(op, DequantAtomOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            da, db = f"{op.out}_a", f"{op.out}_b"
            if op.atom_kind == "NVFP4":
                lines.extend(_msl_e2m1_decode_expr(sa, da, f"{op.out}_pa"))
                lines.extend(_msl_e2m1_decode_expr(sb, db, f"{op.out}_pb"))
            elif op.atom_kind == "MXFP8":
                lines.extend(_msl_e4m3_decode_expr(sa, da, f"{op.out}_pa"))
                lines.extend(_msl_e4m3_decode_expr(sb, db, f"{op.out}_pb"))
            elif op.atom_kind == "INT8":
                lines.append(f"    const float {da} = float(char({sa}));")
                lines.append(f"    const float {db} = float(char({sb}));")
            elif op.atom_kind == "INT6":
                lines.append(f"    const float {da} = float(int({sa} & 63u) + ({op.bias}));")
                lines.append(f"    const float {db} = float(int({sb} & 63u) + ({op.bias}));")
            elif op.atom_kind == "INT4":
                lines.append(f"    const float {da} = float(int({sa} & 15u) - (({sa} & 8u) ? 16 : 0));")
                lines.append(f"    const float {db} = float(int({sb} & 15u) - (({sb} & 8u) ? 16 : 0));")
            elif op.atom_kind == "BF16":
                lines.append(f"    const float {da} = as_type<float>({sa} << 16u);")
                lines.append(f"    const float {db} = as_type<float>({sb} << 16u);")
            elif op.atom_kind == "FP16":
                lines.append(f"    const float {da} = float(as_type<half>(ushort({sa})));")
                lines.append(f"    const float {db} = float(as_type<half>(ushort({sb})));")
            elif op.atom_kind == "FP32":
                lines.append(f"    const float {da} = as_type<float>({sa});")
                lines.append(f"    const float {db} = as_type<float>({sb});")
            elif op.atom_kind == "ZERO":
                lines.append(f"    const float {da} = 0.0f;")
                lines.append(f"    const float {db} = 0.0f;")
            elif op.atom_kind == "LUT_I8":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"    const float {da} = float({op.lut_buf}[{sa} & {mask}u]);")
                lines.append(f"    const float {db} = float({op.lut_buf}[{sb} & {mask}u]);")
            elif op.atom_kind in ("LATTICE_E8_I8", "LATTICE_D4_I8"):
                assert op.coset_buf is not None
                c_sh = 2 if op.atom_kind == "LATTICE_E8_I8" else 1
                helper = "mg_wcodec_lattice_e8_unpack_i8" if op.atom_kind == "LATTICE_E8_I8" else "mg_wcodec_lattice_d4_unpack_i8"
                lines.append(f"    // Metal 4 helper: {helper}")
                lines.append(f"    const int {op.out}_cb = int({op.coset_buf}[lane >> {c_sh}u] & 1u);")
                lines.append(f"    const float {da} = float(clamp((int(rint({sa})) << 1) + {op.out}_cb, -127, 127));")
                lines.append(f"    const float {db} = float(clamp((int(rint({sb})) << 1) + {op.out}_cb, -127, 127));")
            elif op.atom_kind in ("MEALY_RANS_I8", "RANS_I8"):
                assert op.rans_words_buf is not None and op.rans_lut_buf is not None
                assert op.rans_state_buf is not None and op.rans_count_buf is not None
                is_mealy = op.atom_kind == "MEALY_RANS_I8"
                helper = "mg_wcodec_mealy_rans_decode_i8" if is_mealy else "mg_wcodec_rans_decode_i8"
                lines.append(f"    // Metal 4 helper: {helper}")
                lines.append(f"    uint {op.out}_st = {op.rans_state_buf}[lane];")
                lines.append(f"    int {op.out}_ptr = int({op.rans_count_buf}[lane]);")
                lines.append(f"    const uint {op.out}_pk0 = {op.rans_lut_buf}[{op.out}_st & 1023u];")
                lines.append(f"    const int {op.out}_q0 = int(char({op.out}_pk0 & 0xFFu));")
                lines.append(f"    {op.out}_st = (({op.out}_pk0 >> 8u) & 0xFFFu) * ({op.out}_st >> 10u) + ({op.out}_pk0 >> 20u);")
                lines.append(f"    if ({op.out}_st < 65536u) {{ {op.out}_st = ({op.out}_st << 16u) | uint({op.rans_words_buf}[((--{op.out}_ptr) << 5u) + lane]); }}")
                if is_mealy:
                    lines.append(f"    const uint {op.out}_ctx1 = (abs({op.out}_q0) > 1) ? 1024u : 0u;")
                    lines.append(f"    const uint {op.out}_pk1 = {op.rans_lut_buf}[{op.out}_ctx1 + ({op.out}_st & 1023u)];")
                else:
                    lines.append(f"    const uint {op.out}_pk1 = {op.rans_lut_buf}[{op.out}_st & 1023u];")
                lines.append(f"    const int {op.out}_q1 = int(char({op.out}_pk1 & 0xFFu));")
                lines.append(f"    {op.out}_st = (({op.out}_pk1 >> 8u) & 0xFFFu) * ({op.out}_st >> 10u) + ({op.out}_pk1 >> 20u);")
                lines.append(f"    if ({op.out}_st < 65536u) {{ {op.out}_st = ({op.out}_st << 16u) | uint({op.rans_words_buf}[((--{op.out}_ptr) << 5u) + lane]); }}")
                if is_mealy:
                    alpha_q4 = (0, 4, 8, 10, 12, 14, 15, 16)[op.mealy_alpha_idx & 7]
                    lines.append(f"    const int {op.out}_r1 = clamp((({alpha_q4} * {op.out}_q0) >> 4) + {op.out}_q1, -127, 127);")
                    lines.append(f"    const float {da} = float({op.out}_q0);")
                    lines.append(f"    const float {db} = float({op.out}_r1);")
                else:
                    lines.append(f"    const float {da} = float({op.out}_q0);")
                    lines.append(f"    const float {db} = float({op.out}_q1);")
            elif op.atom_kind == "LUT16":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"    const float {da} = {op.lut_buf}[{sa} & {mask}u];")
                lines.append(f"    const float {db} = {op.lut_buf}[{sb} & {mask}u];")
            else:
                raise ValueError(f"Unsupported atom_kind: {op.atom_kind!r}")

        elif isinstance(op, ScaleApplyOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            da, db = f"{op.out}_a", f"{op.out}_b"
            s_idx = "0u" if op.block_size >= 64 else f"((lane * 2u) / {op.block_size}u)"
            if op.scale_fmt == "none":
                lines.append(f"    float {op.out}_sc = 1.0f;")
            elif op.scale_fmt == "e4m3":
                assert op.scale_buf is not None
                lines.extend(_msl_e4m3_decode_expr(f"{op.scale_buf}[{s_idx}]", f"{op.out}_sc", f"{op.out}_s"))
            elif op.scale_fmt == "e8m0":
                assert op.scale_buf is not None
                lines.extend(_msl_e8m0_decode_expr(f"{op.scale_buf}[{s_idx}]", f"{op.out}_sc", f"{op.out}_s"))
            elif op.scale_fmt == "fp16":
                assert op.scale_buf is not None
                lines.append(f"    float {op.out}_sc = float({op.scale_buf}[{s_idx}]);")
            elif op.scale_fmt == "fp32":
                assert op.scale_buf is not None
                lines.append(f"    float {op.out}_sc = {op.scale_buf}[{s_idx}];")
            else:
                raise ValueError(f"Unsupported scale_fmt: {op.scale_fmt!r}")
            if op.row_scale_buf is not None and op.global_scale_mode != "none":
                lines.append(f"    {op.out}_sc *= {op.row_scale_buf}[0];")
            lines.append(f"    const float {da} = {sa} * {op.out}_sc;")
            lines.append(f"    const float {db} = {sb} * {op.out}_sc;")

        elif isinstance(op, DiagonalGaugeOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            da, db = f"{op.out}_a", f"{op.out}_b"
            lines.append(f"    const float {op.out}_d0 = {op.diag_buf}[lane * 2u];")
            lines.append(f"    const float {op.out}_d1 = {op.diag_buf}[lane * 2u + 1u];")
            if op.inverse:
                lines.append(f"    const float {da} = ({op.out}_d0 != 0.0f) ? ({sa} / {op.out}_d0) : 0.0f;")
                lines.append(f"    const float {db} = ({op.out}_d1 != 0.0f) ? ({sb} / {op.out}_d1) : 0.0f;")
            else:
                lines.append(f"    const float {da} = {sa} * {op.out}_d0;")
                lines.append(f"    const float {db} = {sb} * {op.out}_d1;")

        elif isinstance(op, OrthoTransformOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            da, db = f"{op.out}_a", f"{op.out}_b"
            lines.append(f"    float {da} = {sa};")
            lines.append(f"    float {db} = {sb};")
            if op.kind in ("fwht64", "ifwht64"):
                lines.append(f"    fwht64_simd_pair({da}, {db}, lane);")
            elif op.kind in ("rad_fwht64", "rad_ifwht64"):
                if op.uses_trait_walsh:
                    pre = "true" if op.apply_pre_sign else "false"
                    post = "true" if op.apply_post_sign else "false"
                    lines.append(
                        f"    fwht64_rad_simd_pair({da}, {db}, lane, {pre}, {post}, {op.walsh_row}u);"
                    )
                    if op.negate_sign_parity:
                        lines.append(f"    {da} = -{da}; {db} = -{db};")
                else:
                    mask_hex = f"0x{op.rad_sign_mask & _MASK64:016x}ul"
                    if op.apply_pre_sign:
                        lines.append(
                            f"    {da} *= (({mask_hex} >> (lane * 2u)) & 1ul) ? 1.0f : -1.0f;"
                        )
                        lines.append(
                            f"    {db} *= (({mask_hex} >> (lane * 2u + 1u)) & 1ul) ? 1.0f : -1.0f;"
                        )
                    lines.append(f"    fwht64_simd_pair({da}, {db}, lane);")
                    if op.apply_post_sign:
                        lines.append(
                            f"    {da} *= (({mask_hex} >> (lane * 2u)) & 1ul) ? 1.0f : -1.0f;"
                        )
                        lines.append(
                            f"    {db} *= (({mask_hex} >> (lane * 2u + 1u)) & 1ul) ? 1.0f : -1.0f;"
                        )
            else:
                # Non-FWHT orthogonal identity placeholder when basis operates externally
                pass

        elif isinstance(op, CombineStrataOp):
            da, db = f"{op.out}_a", f"{op.out}_b"
            if op.op == "select":
                assert op.selector is not None and len(op.sources) == 2
                s0, s1 = op.sources
                lines.append(f"    const float {da} = ({op.selector} != 0u) ? {s0}_a : {s1}_a;")
                lines.append(f"    const float {db} = ({op.selector} != 0u) ? {s0}_b : {s1}_b;")
            elif op.op == "fma":
                assert len(op.sources) == 2
                s0, s1 = op.sources
                if op.residual_scale_buf is not None:
                    lines.append(f"    const float {op.out}_rs = {op.residual_scale_buf}[0];")
                    lines.append(f"    const float {da} = fma({op.out}_rs, {s1}_a, {s0}_a);")
                    lines.append(f"    const float {db} = fma({op.out}_rs, {s1}_b, {s0}_b);")
                else:
                    lines.append(f"    const float {da} = {s0}_a + {s1}_a;")
                    lines.append(f"    const float {db} = {s0}_b + {s1}_b;")
            elif op.op == "add":
                if op.sparse_idx_buf is not None and op.sparse_val_buf is not None and op.sparse_k > 0:
                    s0 = op.sources[0]
                    lines.append(f"    // Metal 4 FC_SPARSE_OUTLIER={op.sparse_k} epilogue: mg_wcodec_sparse_outlier_dot_i8")
                    lines.append(f"    float {da} = {s0}_a;")
                    lines.append(f"    float {db} = {s0}_b;")
                    lines.append(f"    const uint {op.out}_j0 = lane * 2u;")
                    lines.append(f"    const uint {op.out}_j1 = lane * 2u + 1u;")
                    lines.append(f"    for (uint {op.out}_si = 0u; {op.out}_si < {op.sparse_k}u; ++{op.out}_si) {{")
                    lines.append(f"        const uint {op.out}_ix = uint({op.sparse_idx_buf}[{op.out}_si] & 63u);")
                    lines.append(f"        const float {op.out}_sv = float({op.sparse_val_buf}[{op.out}_si]);")
                    lines.append(f"        if ({op.out}_ix == {op.out}_j0) {{ {da} += {op.out}_sv; }}")
                    lines.append(f"        if ({op.out}_ix == {op.out}_j1) {{ {db} += {op.out}_sv; }}")
                    lines.append("    }")
                elif op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                    lines.append(f"    const uint {op.out}_j0 = lane * 2u;")
                    lines.append(f"    const uint {op.out}_j1 = lane * 2u + 1u;")
                    terms_a = [
                        f"(({op.out}_j0 < {hi}u) ? {s}_a : 0.0f)"
                        if lo == 0
                        else f"(({op.out}_j0 >= {lo}u && {op.out}_j0 < {hi}u) ? {s}_a : 0.0f)"
                        for s, (lo, hi) in zip(op.sources, op.stratum_ranges)
                    ]
                    terms_b = [
                        f"(({op.out}_j1 < {hi}u) ? {s}_b : 0.0f)"
                        if lo == 0
                        else f"(({op.out}_j1 >= {lo}u && {op.out}_j1 < {hi}u) ? {s}_b : 0.0f)"
                        for s, (lo, hi) in zip(op.sources, op.stratum_ranges)
                    ]
                    lines.append(f"    const float {da} = " + " + ".join(terms_a) + ";")
                    lines.append(f"    const float {db} = " + " + ".join(terms_b) + ";")
                else:
                    if op.kind == "dual_rvq":
                        lines.append("    // Metal 4 RVQ2 kernel: mg_wcodec_stream_lut_rvq2_i8_nax_64 / mg_wcodec_dual_rvq_unpack_i8")
                    lines.append(f"    const float {da} = " + " + ".join(f"{s}_a" for s in op.sources) + ";")
                    lines.append(f"    const float {db} = " + " + ".join(f"{s}_b" for s in op.sources) + ";")
            else:
                raise ValueError(f"Unsupported CombineStrataOp op: {op.op!r}")

        elif isinstance(op, QuantEncodeOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            p = op.out
            if op.atom_kind == "INT8":
                lines.append(f"    const float {p}_am = simd_max(max(fabs({sa}), fabs({sb})));")
                lines.append(
                    f"    const half {p}_sh = half({p}_am > 0.0f ? min({p}_am * (1.0f / 127.0f), 65504.0f) : 0.0f);"
                )
                lines.append(f"    const float {p}_sf = float({p}_sh);")
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.append(f"    {op.out_buf}[lane * 2u] = uchar(char(clamp(int(rint({sa} * {p}_is)), -127, 127)));")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = uchar(char(clamp(int(rint({sb} * {p}_is)), -127, 127)));")
                if op.scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {p}_sh; }}")
            elif op.atom_kind == "INT6":
                lines.append(f"    const float {p}_am = simd_max(max(fabs({sa}), fabs({sb})));")
                lines.append(
                    f"    const half {p}_sh = half({p}_am > 0.0f ? min({p}_am * (1.0f / 31.0f), 65504.0f) : 0.0f);"
                )
                lines.append(f"    const float {p}_sf = float({p}_sh);")
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.append(f"    const uint {p}_ua = uint(clamp(int(rint({sa} * {p}_is)), -31, 31) + 31);")
                lines.append(f"    const uint {p}_ub = uint(clamp(int(rint({sb} * {p}_is)), -31, 31) + 31);")
                lines.append(f"    const uint {p}_u12 = ({p}_ua & 63u) | (({p}_ub & 63u) << 6u);")
                lines.append(f"    const uint {p}_g = lane >> 3u; const uint {p}_sub = lane & 7u; const uint {p}_b0 = {p}_g << 3u;")
                for k in range(8):
                    lines.append(f"    const uint {p}_v{k} = simd_shuffle({p}_u12, ushort({p}_b0 + {k}u));")
                lines.append(f"    if ({p}_sub == 0u) {{ {op.out_buf}[{p}_g * 3u + 0u] = {p}_v0 | ({p}_v1 << 12u) | (({p}_v2 & 0xFFu) << 24u); }}")
                lines.append(f"    else if ({p}_sub == 1u) {{ {op.out_buf}[{p}_g * 3u + 1u] = ({p}_v2 >> 8u) | ({p}_v3 << 4u) | ({p}_v4 << 16u) | (({p}_v5 & 0xFu) << 28u); }}")
                lines.append(f"    else if ({p}_sub == 2u) {{ {op.out_buf}[{p}_g * 3u + 2u] = ({p}_v5 >> 4u) | ({p}_v6 << 8u) | ({p}_v7 << 20u); }}")
                if op.scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {p}_sh; }}")
            elif op.atom_kind == "INT4":
                lines.append(f"    const float {p}_am = simd_max(max(fabs({sa}), fabs({sb})));")
                lines.append(
                    f"    const half {p}_sh = half({p}_am > 0.0f ? min({p}_am * (1.0f / 7.0f), 65504.0f) : 0.0f);"
                )
                lines.append(f"    const float {p}_sf = float({p}_sh);")
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.append(f"    const uint {p}_qa = uint(clamp(int(rint({sa} * {p}_is)), -7, 7)) & 0xFu;")
                lines.append(f"    const uint {p}_qb = uint(clamp(int(rint({sb} * {p}_is)), -7, 7)) & 0xFu;")
                lines.append(f"    {op.out_buf}[lane] = uchar({p}_qa | ({p}_qb << 4u));")
                if op.scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {p}_sh; }}")
            elif op.atom_kind == "NVFP4":
                # 16-element sub-block amax via 3-step intra-group xor shuffle (lanes 0..7, 8..15, 16..23, 24..31)
                lines.append(f"    float {p}_am = max(fabs({sa}), fabs({sb}));")
                lines.append(f"    {p}_am = max({p}_am, simd_shuffle_xor({p}_am, ushort(1u)));")
                lines.append(f"    {p}_am = max({p}_am, simd_shuffle_xor({p}_am, ushort(2u)));")
                lines.append(f"    {p}_am = max({p}_am, simd_shuffle_xor({p}_am, ushort(4u)));")
                lines.append(f"    const float {p}_req = ({p}_am > 0.0f) ? ({p}_am * (1.0f / 6.0f)) : 0.0f;")
                lines.extend(_msl_e4m3_encode_lines(f"{p}_req", f"{p}_se4", f"{p}_enc"))
                lines.extend(_msl_e4m3_decode_expr(f"{p}_se4", f"{p}_sf", f"{p}_dec"))
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.extend(_msl_e2m1_encode_lines(f"({sa} * {p}_is)", f"{p}_na", f"{p}_qa"))
                lines.extend(_msl_e2m1_encode_lines(f"({sb} * {p}_is)", f"{p}_nb", f"{p}_qb"))
                lines.append(f"    {op.out_buf}[lane] = uchar(({p}_na & 0xFu) | (({p}_nb & 0xFu) << 4u));")
                if op.scale_buf is not None:
                    lines.append(f"    if ((lane & 7u) == 0u) {{ {op.scale_buf}[lane >> 3u] = {p}_se4; }}")
                if op.row_scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.row_scale_buf}[0] = 1.0f; }}")
            elif op.atom_kind == "MXFP8":
                # 32-element sub-block amax via 4-step xor shuffle (lanes 0..15, 16..31)
                lines.append(f"    float {p}_am = max(fabs({sa}), fabs({sb}));")
                lines.append(f"    {p}_am = max({p}_am, simd_shuffle_xor({p}_am, ushort(1u)));")
                lines.append(f"    {p}_am = max({p}_am, simd_shuffle_xor({p}_am, ushort(2u)));")
                lines.append(f"    {p}_am = max({p}_am, simd_shuffle_xor({p}_am, ushort(4u)));")
                lines.append(f"    {p}_am = max({p}_am, simd_shuffle_xor({p}_am, ushort(8u)));")
                lines.append(f"    uint {p}_e8 = 127u;")
                lines.append(f"    if ({p}_am > 0.0f) {{")
                lines.append(f"        uint {p}_fb = as_type<uint>(max({p}_am * (1.0f / 448.0f), 1e-30f));")
                lines.append(f"        {p}_e8 = ({p}_fb >> 23u) & 0xFFu;")
                lines.append(f"        if (({p}_fb & 0x7FFFFFu) != 0u) {p}_e8++;")
                lines.append(f"        {p}_e8 = clamp({p}_e8, 1u, 254u);")
                lines.append(f"    }}")
                lines.append(f"    const float {p}_sf = as_type<float>({p}_e8 << 23u);")
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.extend(_msl_e4m3_encode_lines(f"({sa} * {p}_is)", f"{p}_qa", f"{p}_ea"))
                lines.extend(_msl_e4m3_encode_lines(f"({sb} * {p}_is)", f"{p}_qb", f"{p}_eb"))
                lines.append(f"    {op.out_buf}[lane * 2u] = {p}_qa;")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = {p}_qb;")
                if op.scale_buf is not None:
                    lines.append(f"    if ((lane & 15u) == 0u) {{ {op.scale_buf}[lane >> 4u] = uchar({p}_e8); }}")
            elif op.atom_kind == "BF16":
                lines.append(f"    {op.out_buf}[lane * 2u] = ushort(as_type<uint>({sa}) >> 16u);")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = ushort(as_type<uint>({sb}) >> 16u);")
            elif op.atom_kind == "FP16":
                lines.append(f"    {op.out_buf}[lane * 2u] = as_type<ushort>(half({sa}));")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = as_type<ushort>(half({sb}));")
            elif op.atom_kind == "FP32":
                lines.append(f"    {op.out_buf}[lane * 2u] = as_type<uint>({sa});")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = as_type<uint>({sb});")
            elif op.atom_kind in ("LUT16", "LUT_I8"):
                lines.append(f"    const float {p}_am = simd_max(max(fabs({sa}), fabs({sb})));")
                q_max_val = max(1, (1 << max(1, int(op.bitwidth) - 1)) - 1) if op.atom_kind == "LUT_I8" else 7
                q_lim = (1 << max(1, int(op.bitwidth))) - 1 if op.atom_kind == "LUT_I8" else 15
                lines.append(f"    const half {p}_sh = half({p}_am > 0.0f ? min({p}_am * (1.0f / {float(q_max_val):.1f}f), 65504.0f) : 0.0f);")
                lines.append(f"    const float {p}_is = (float({p}_sh) > 0.0f) ? (1.0f / float({p}_sh)) : 0.0f;")
                lines.append(f"    const uint {p}_qa = uint(clamp(int(rint({sa} * {p}_is)) + {q_max_val}, 0, {q_lim}));")
                lines.append(f"    const uint {p}_qb = uint(clamp(int(rint({sb} * {p}_is)) + {q_max_val}, 0, {q_lim}));")
                if op.packing == "nibble":
                    lines.append(f"    {op.out_buf}[lane] = uchar({p}_qa | ({p}_qb << 4u));")
                elif op.packing == "packed_b2":
                    lines.append(f"    const uint {p}_p4 = ({p}_qa & 3u) | (({p}_qb & 3u) << 2u);")
                    lines.append(f"    const uint {p}_hi4 = simd_shuffle_xor({p}_p4, ushort(1u));")
                    lines.append(f"    if ((lane & 1u) == 0u) {{ {op.out_buf}[lane >> 1u] = uchar({p}_p4 | ({p}_hi4 << 4u)); }}")
                else:
                    lines.append(f"    {op.out_buf}[lane] = uchar({p}_qa | ({p}_qb << 4u));")
                if op.scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {p}_sh; }}")
            else:
                raise ValueError(f"Unsupported QuantEncodeOp atom_kind: {op.atom_kind!r}")

    if prog.direction == "decode":
        lines.append(f"    out_a = {prog.result_ssa}_a;")
        lines.append(f"    out_b = {prog.result_ssa}_b;")
    lines.append("}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. Backend Emitter 2: SM120 CUDA __device__ Function
# ---------------------------------------------------------------------------


def _cuda_param_type(spec: BufferSpec) -> str:
    if spec.is_scalar:
        return "uint32_t"
    qual = "const " if spec.read_only else ""
    dt_map = {
        "u8": "uint8_t",
        "i8": "int8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "f16": "__half",
        "bf16": "uint16_t",
        "f32": "float",
    }
    return f"{qual}{dt_map[spec.dtype]}*"


def _cuda_e4m3_decode_lines(u8_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint32_t {pfx}_u = static_cast<uint32_t>({u8_var});",
        f"    const uint32_t {pfx}_s = ({pfx}_u & 0x80u) << 24u;",
        f"    const uint32_t {pfx}_e = ({pfx}_u >> 3u) & 0xFu;",
        f"    const uint32_t {pfx}_m = {pfx}_u & 0x7u;",
        f"    float {out_var} = 0.0f;",
        f"    if ({pfx}_e == 0u) {{",
        f"        float {pfx}_sub = static_cast<float>({pfx}_m) * (1.0f / 512.0f);",
        f"        {out_var} = {pfx}_s ? -{pfx}_sub : {pfx}_sub;",
        f"    }} else if (!({pfx}_e == 15u && {pfx}_m == 7u)) {{",
        f"        {out_var} = __uint_as_float({pfx}_s | (({pfx}_e + 120u) << 23u) | ({pfx}_m << 20u));",
        f"    }}",
    ]


def _cuda_e8m0_decode_lines(u8_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint32_t {pfx}_e8 = static_cast<uint32_t>({u8_var});",
        f"    const float {out_var} = ({pfx}_e8 == 255u) ? 0.0f : (({pfx}_e8 == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float({pfx}_e8 << 23u));",
    ]


def _cuda_e2m1_decode_lines(nib_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint32_t {pfx}_mag2 = (0xC8643210u >> (({nib_var} & 7u) << 2u)) & 0xFu;",
        f"    const float {pfx}_mag = static_cast<float>({pfx}_mag2) * 0.5f;",
        f"    const float {out_var} = ({nib_var} & 8u) ? -{pfx}_mag : {pfx}_mag;",
    ]


def _cuda_e2m1_encode_lines(val_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint32_t {pfx}_sg = (__float_as_uint({val_var}) >> 28u) & 8u;",
        f"    const float {pfx}_av = fabsf({val_var});",
        f"    uint32_t {pfx}_mg = 0u;",
        f"    if ({pfx}_av > 0.25f) {pfx}_mg = 1u;",
        f"    if ({pfx}_av >= 0.75f) {pfx}_mg = 2u;",
        f"    if ({pfx}_av > 1.25f) {pfx}_mg = 3u;",
        f"    if ({pfx}_av >= 1.75f) {pfx}_mg = 4u;",
        f"    if ({pfx}_av > 2.5f) {pfx}_mg = 5u;",
        f"    if ({pfx}_av >= 3.5f) {pfx}_mg = 6u;",
        f"    if ({pfx}_av > 5.0f) {pfx}_mg = 7u;",
        f"    const uint32_t {out_var} = {pfx}_sg | {pfx}_mg;",
    ]


def _cuda_e4m3_encode_lines(val_var: str, out_var: str, pfx: str) -> list[str]:
    return [
        f"    const uint32_t {pfx}_es = (__float_as_uint({val_var}) >> 24u) & 0x80u;",
        f"    const float {pfx}_ea = fminf(fabsf({val_var}), 448.0f);",
        f"    uint8_t {out_var};",
        f"    if ({pfx}_ea < (1.0f / 64.0f)) {{",
        f"        int {pfx}_mi = __float2int_rn({pfx}_ea * 512.0f);",
        f"        if ({pfx}_mi < 0) {pfx}_mi = 0; if ({pfx}_mi > 8) {pfx}_mi = 8;",
        f"        uint32_t {pfx}_em = static_cast<uint32_t>({pfx}_mi);",
        f"        {out_var} = ({pfx}_em == 8u) ? static_cast<uint8_t>({pfx}_es | (1u << 3u)) : static_cast<uint8_t>({pfx}_es | {pfx}_em);",
        f"    }} else {{",
        f"        uint32_t {pfx}_fb = __float_as_uint({pfx}_ea);",
        f"        int {pfx}_ex = static_cast<int>(({pfx}_fb >> 23u) & 0xFFu) - 120;",
        f"        uint32_t {pfx}_m23 = {pfx}_fb & 0x7FFFFFu;",
        f"        uint32_t {pfx}_em = {pfx}_m23 >> 20u;",
        f"        uint32_t {pfx}_rem = {pfx}_m23 & 0xFFFFFu;",
        f"        if ({pfx}_rem > 0x80000u || ({pfx}_rem == 0x80000u && ({pfx}_em & 1u) != 0u)) {{",
        f"            {pfx}_em++;",
        f"            if ({pfx}_em == 8u) {{ {pfx}_em = 0u; {pfx}_ex++; }}",
        f"        }}",
        f"        if ({pfx}_ex >= 15 && {pfx}_em >= 6u) {{ {pfx}_ex = 15; {pfx}_em = 6u; }}",
        f"        {out_var} = static_cast<uint8_t>({pfx}_es | (static_cast<uint32_t>({pfx}_ex) << 3u) | {pfx}_em);",
        f"    }}",
    ]


def _cuda_warp_max_lines(val_var: str, pfx: str, stages: tuple[int, ...] = (1, 2, 4, 8, 16)) -> list[str]:
    out = [f"    float {pfx}_am = {val_var};"]
    for m in stages:
        out.append(f"    {pfx}_am = fmaxf({pfx}_am, __shfl_xor_sync(0xFFFFFFFFu, {pfx}_am, {m}));")
    return out


def emit_codec_cuda(prog: CodecMicroProgram, fn_name: str) -> str:
    """Emit a compilable SM120 CUDA ``__device__`` function consuming ONLY ``CodecMicroProgram``."""
    params: list[str] = []
    if prog.direction == "encode":
        params.extend(["float in_pair_a", "float in_pair_b"])
    for spec in prog.inputs:
        params.append(f"{_cuda_param_type(spec)} {spec.name}")
    if prog.direction == "encode":
        for spec in prog.outputs:
            params.append(f"{_cuda_param_type(spec)} {spec.name}")
    params.append("uint32_t lane")
    if prog.direction == "decode":
        params.extend(["float& out_a", "float& out_b"])

    lines: list[str] = []
    if prog.metal4_kernel or prog.metal4_helpers:
        helpers_s = ", ".join(prog.metal4_helpers) if prog.metal4_helpers else "none"
        lines.append(
            f"// Codec parity with Metal 4: kernel={prog.metal4_kernel or 'generic'} "
            f"FC_LUT_BITS={prog.fc_lut_bits} FC_SPARSE_OUTLIER={prog.fc_sparse_outlier} "
            f"helpers=[{helpers_s}]"
        )
    lines.extend([
        f"__device__ __forceinline__ void {fn_name}(",
        "    " + ",\n    ".join(params) + ") {",
    ])

    for op in prog.ops:
        if isinstance(op, LoadBitsOp):
            va, vb = f"{op.out}_a", f"{op.out}_b"
            if op.packing in ("rans", "mealy_rans"):
                continue
            elif op.packing == "zero":
                lines.append(f"    const uint32_t {va} = 0u;")
                lines.append(f"    const uint32_t {vb} = 0u;")
            elif op.packing == "packed_b1":
                lines.append(f"    const uint8_t {op.out}_raw = {op.buf_name}[lane >> 2u];")
                lines.append(f"    const uint32_t {op.out}_sh = (lane & 3u) * 2u;")
                lines.append(f"    const uint32_t {va} = static_cast<uint32_t>(({op.out}_raw >> {op.out}_sh) & 1u);")
                lines.append(f"    const uint32_t {vb} = static_cast<uint32_t>(({op.out}_raw >> ({op.out}_sh + 1u)) & 1u);")
            elif op.packing == "packed_b2":
                lines.append(f"    const uint8_t {op.out}_raw = {op.buf_name}[lane >> 1u];")
                lines.append(f"    const uint32_t {op.out}_sh = (lane & 1u) * 4u;")
                lines.append(f"    const uint32_t {va} = static_cast<uint32_t>(({op.out}_raw >> {op.out}_sh) & 3u);")
                lines.append(f"    const uint32_t {vb} = static_cast<uint32_t>(({op.out}_raw >> ({op.out}_sh + 2u)) & 3u);")
            elif op.packing == "packed_b3":
                lines.append(f"    const uint32_t {op.out}_bit = lane * 6u;")
                lines.append(f"    const uint32_t {op.out}_by = {op.out}_bit >> 3u;")
                lines.append(f"    const uint32_t {op.out}_sh = {op.out}_bit & 7u;")
                lines.append(f"    const uint32_t {op.out}_w = static_cast<uint32_t>({op.buf_name}[{op.out}_by]) | (static_cast<uint32_t>({op.buf_name}[{op.out}_by + 1u]) << 8u);")
                lines.append(f"    const uint32_t {va} = ({op.out}_w >> {op.out}_sh) & 7u;")
                lines.append(f"    const uint32_t {vb} = ({op.out}_w >> ({op.out}_sh + 3u)) & 7u;")
            elif op.packing == "nibble":
                lines.append(f"    const uint8_t {op.out}_raw = {op.buf_name}[lane];")
                lines.append(f"    const uint32_t {va} = static_cast<uint32_t>({op.out}_raw & 0xFu);")
                lines.append(f"    const uint32_t {vb} = static_cast<uint32_t>(({op.out}_raw >> 4u) & 0xFu);")
            elif op.packing == "packed6_3w8l":
                lines.append(f"    const uint32_t {op.out}_bit = lane * 12u;")
                lines.append(f"    const uint32_t {op.out}_word = {op.out}_bit >> 5u;")
                lines.append(f"    const uint32_t {op.out}_sh = {op.out}_bit & 31u;")
                lines.append(f"    const uint32_t {op.out}_lo = {op.buf_name}[{op.out}_word];")
                lines.append(
                    f"    const uint32_t {op.out}_hi = ({op.out}_sh > 20u) ? {op.buf_name}[{op.out}_word + 1u] : 0u;"
                )
                lines.append(
                    f"    const uint32_t {op.out}_u12 = (({op.out}_lo >> {op.out}_sh) | (({op.out}_sh > 20u) ? ({op.out}_hi << (32u - {op.out}_sh)) : 0u)) & 0xFFFu;"
                )
                lines.append(f"    const uint32_t {va} = {op.out}_u12 & 63u;")
                lines.append(f"    const uint32_t {vb} = ({op.out}_u12 >> 6u) & 63u;")
            elif op.packing in ("byte", "u16"):
                lines.append(f"    const uint32_t {va} = static_cast<uint32_t>({op.buf_name}[lane * 2u]);")
                lines.append(f"    const uint32_t {vb} = static_cast<uint32_t>({op.buf_name}[lane * 2u + 1u]);")
            elif op.packing == "u32":
                lines.append(f"    const uint32_t {va} = {op.buf_name}[lane * 2u];")
                lines.append(f"    const uint32_t {vb} = {op.buf_name}[lane * 2u + 1u];")
            else:
                raise ValueError(f"Unsupported packing: {op.packing!r}")

        elif isinstance(op, DequantAtomOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            da, db = f"{op.out}_a", f"{op.out}_b"
            if op.atom_kind == "NVFP4":
                lines.extend(_cuda_e2m1_decode_lines(sa, da, f"{op.out}_pa"))
                lines.extend(_cuda_e2m1_decode_lines(sb, db, f"{op.out}_pb"))
            elif op.atom_kind == "MXFP8":
                lines.extend(_cuda_e4m3_decode_lines(sa, da, f"{op.out}_pa"))
                lines.extend(_cuda_e4m3_decode_lines(sb, db, f"{op.out}_pb"))
            elif op.atom_kind == "INT8":
                lines.append(f"    const float {da} = static_cast<float>(static_cast<int8_t>({sa}));")
                lines.append(f"    const float {db} = static_cast<float>(static_cast<int8_t>({sb}));")
            elif op.atom_kind == "INT6":
                lines.append(f"    const float {da} = static_cast<float>(static_cast<int32_t>({sa} & 63u) + ({op.bias}));")
                lines.append(f"    const float {db} = static_cast<float>(static_cast<int32_t>({sb} & 63u) + ({op.bias}));")
            elif op.atom_kind == "INT4":
                lines.append(
                    f"    const float {da} = static_cast<float>(static_cast<int32_t>({sa} & 15u) - (({sa} & 8u) ? 16 : 0));"
                )
                lines.append(
                    f"    const float {db} = static_cast<float>(static_cast<int32_t>({sb} & 15u) - (({sb} & 8u) ? 16 : 0));"
                )
            elif op.atom_kind == "BF16":
                lines.append(f"    const float {da} = __uint_as_float({sa} << 16u);")
                lines.append(f"    const float {db} = __uint_as_float({sb} << 16u);")
            elif op.atom_kind == "FP16":
                lines.append(f"    const float {da} = __half2float(__ushort_as_half(static_cast<uint16_t>({sa})));")
                lines.append(f"    const float {db} = __half2float(__ushort_as_half(static_cast<uint16_t>({sb})));")
            elif op.atom_kind == "FP32":
                lines.append(f"    const float {da} = __uint_as_float({sa});")
                lines.append(f"    const float {db} = __uint_as_float({sb});")
            elif op.atom_kind == "ZERO":
                lines.append(f"    const float {da} = 0.0f;")
                lines.append(f"    const float {db} = 0.0f;")
            elif op.atom_kind == "LUT_I8":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"    const float {da} = static_cast<float>({op.lut_buf}[{sa} & {mask}u]);")
                lines.append(f"    const float {db} = static_cast<float>({op.lut_buf}[{sb} & {mask}u]);")
            elif op.atom_kind in ("LATTICE_E8_I8", "LATTICE_D4_I8"):
                assert op.coset_buf is not None
                c_sh = 2 if op.atom_kind == "LATTICE_E8_I8" else 1
                helper = "mg_wcodec_lattice_e8_unpack_i8" if op.atom_kind == "LATTICE_E8_I8" else "mg_wcodec_lattice_d4_unpack_i8"
                lines.append(f"    // Metal 4 parity helper: {helper}")
                lines.append(f"    const int {op.out}_cb = static_cast<int>({op.coset_buf}[lane >> {c_sh}u] & 1u);")
                lines.append(f"    int {op.out}_ia = (__float2int_rn({sa}) << 1) + {op.out}_cb; if ({op.out}_ia < -127) {op.out}_ia = -127; if ({op.out}_ia > 127) {op.out}_ia = 127;")
                lines.append(f"    int {op.out}_ib = (__float2int_rn({sb}) << 1) + {op.out}_cb; if ({op.out}_ib < -127) {op.out}_ib = -127; if ({op.out}_ib > 127) {op.out}_ib = 127;")
                lines.append(f"    const float {da} = static_cast<float>({op.out}_ia);")
                lines.append(f"    const float {db} = static_cast<float>({op.out}_ib);")
            elif op.atom_kind in ("MEALY_RANS_I8", "RANS_I8"):
                assert op.rans_words_buf is not None and op.rans_lut_buf is not None
                assert op.rans_state_buf is not None and op.rans_count_buf is not None
                is_mealy = op.atom_kind == "MEALY_RANS_I8"
                helper = "mg_wcodec_mealy_rans_decode_i8" if is_mealy else "mg_wcodec_rans_decode_i8"
                lines.append(f"    // Metal 4 parity helper: {helper}")
                lines.append(f"    uint32_t {op.out}_st = {op.rans_state_buf}[lane];")
                lines.append(f"    int {op.out}_ptr = static_cast<int>({op.rans_count_buf}[lane]);")
                lines.append(f"    const uint32_t {op.out}_pk0 = {op.rans_lut_buf}[{op.out}_st & 1023u];")
                lines.append(f"    const int {op.out}_q0 = static_cast<int>(static_cast<int8_t>({op.out}_pk0 & 0xFFu));")
                lines.append(f"    {op.out}_st = (({op.out}_pk0 >> 8u) & 0xFFFu) * ({op.out}_st >> 10u) + ({op.out}_pk0 >> 20u);")
                lines.append(f"    if ({op.out}_st < 65536u) {{ {op.out}_st = ({op.out}_st << 16u) | static_cast<uint32_t>({op.rans_words_buf}[((--{op.out}_ptr) << 5u) + lane]); }}")
                if is_mealy:
                    lines.append(f"    const uint32_t {op.out}_ctx1 = (abs({op.out}_q0) > 1) ? 1024u : 0u;")
                    lines.append(f"    const uint32_t {op.out}_pk1 = {op.rans_lut_buf}[{op.out}_ctx1 + ({op.out}_st & 1023u)];")
                else:
                    lines.append(f"    const uint32_t {op.out}_pk1 = {op.rans_lut_buf}[{op.out}_st & 1023u];")
                lines.append(f"    const int {op.out}_q1 = static_cast<int>(static_cast<int8_t>({op.out}_pk1 & 0xFFu));")
                lines.append(f"    {op.out}_st = (({op.out}_pk1 >> 8u) & 0xFFFu) * ({op.out}_st >> 10u) + ({op.out}_pk1 >> 20u);")
                lines.append(f"    if ({op.out}_st < 65536u) {{ {op.out}_st = ({op.out}_st << 16u) | static_cast<uint32_t>({op.rans_words_buf}[((--{op.out}_ptr) << 5u) + lane]); }}")
                if is_mealy:
                    alpha_q4 = (0, 4, 8, 10, 12, 14, 15, 16)[op.mealy_alpha_idx & 7]
                    lines.append(f"    int {op.out}_r1 = (({alpha_q4} * {op.out}_q0) >> 4) + {op.out}_q1; if ({op.out}_r1 < -127) {op.out}_r1 = -127; if ({op.out}_r1 > 127) {op.out}_r1 = 127;")
                    lines.append(f"    const float {da} = static_cast<float>({op.out}_q0);")
                    lines.append(f"    const float {db} = static_cast<float>({op.out}_r1);")
                else:
                    lines.append(f"    const float {da} = static_cast<float>({op.out}_q0);")
                    lines.append(f"    const float {db} = static_cast<float>({op.out}_q1);")
            elif op.atom_kind == "LUT16":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"    const float {da} = {op.lut_buf}[{sa} & {mask}u];")
                lines.append(f"    const float {db} = {op.lut_buf}[{sb} & {mask}u];")
            else:
                raise ValueError(f"Unsupported atom_kind: {op.atom_kind!r}")

        elif isinstance(op, ScaleApplyOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            da, db = f"{op.out}_a", f"{op.out}_b"
            s_idx = "0u" if op.block_size >= 64 else f"((lane * 2u) / {op.block_size}u)"
            if op.scale_fmt == "none":
                lines.append(f"    float {op.out}_sc = 1.0f;")
            elif op.scale_fmt == "e4m3":
                assert op.scale_buf is not None
                lines.extend(_cuda_e4m3_decode_lines(f"{op.scale_buf}[{s_idx}]", f"{op.out}_sc", f"{op.out}_s"))
            elif op.scale_fmt == "e8m0":
                assert op.scale_buf is not None
                lines.extend(_cuda_e8m0_decode_lines(f"{op.scale_buf}[{s_idx}]", f"{op.out}_sc", f"{op.out}_s"))
            elif op.scale_fmt == "fp16":
                assert op.scale_buf is not None
                lines.append(f"    float {op.out}_sc = __half2float({op.scale_buf}[{s_idx}]);")
            elif op.scale_fmt == "fp32":
                assert op.scale_buf is not None
                lines.append(f"    float {op.out}_sc = {op.scale_buf}[{s_idx}];")
            else:
                raise ValueError(f"Unsupported scale_fmt: {op.scale_fmt!r}")
            if op.row_scale_buf is not None and op.global_scale_mode != "none":
                lines.append(f"    {op.out}_sc *= {op.row_scale_buf}[0];")
            lines.append(f"    const float {da} = {sa} * {op.out}_sc;")
            lines.append(f"    const float {db} = {sb} * {op.out}_sc;")

        elif isinstance(op, DiagonalGaugeOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            da, db = f"{op.out}_a", f"{op.out}_b"
            lines.append(f"    const float {op.out}_d0 = {op.diag_buf}[lane * 2u];")
            lines.append(f"    const float {op.out}_d1 = {op.diag_buf}[lane * 2u + 1u];")
            if op.inverse:
                lines.append(f"    const float {da} = ({op.out}_d0 != 0.0f) ? ({sa} / {op.out}_d0) : 0.0f;")
                lines.append(f"    const float {db} = ({op.out}_d1 != 0.0f) ? ({sb} / {op.out}_d1) : 0.0f;")
            else:
                lines.append(f"    const float {da} = {sa} * {op.out}_d0;")
                lines.append(f"    const float {db} = {sb} * {op.out}_d1;")

        elif isinstance(op, OrthoTransformOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            da, db = f"{op.out}_a", f"{op.out}_b"
            lines.append(f"    float {da} = {sa};")
            lines.append(f"    float {db} = {sb};")
            if op.kind in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
                mask_hex = f"0x{op.rad_sign_mask & _MASK64:016x}ULL"
                if op.apply_pre_sign and op.kind in ("rad_fwht64", "rad_ifwht64"):
                    lines.append(f"    {da} *= (({mask_hex} >> (lane * 2u)) & 1ULL) ? 1.0f : -1.0f;")
                    lines.append(f"    {db} *= (({mask_hex} >> (lane * 2u + 1u)) & 1ULL) ? 1.0f : -1.0f;")
                lines.append(f"    {{")
                lines.append(f"        float _s = {da} + {db}; float _d = {da} - {db};")
                lines.append(f"        {da} = _s; {db} = _d;")
                lines.append(f"        #pragma unroll")
                lines.append(f"        for (uint32_t _m = 1u; _m <= 16u; _m <<= 1u) {{")
                lines.append(f"            float _oa = __shfl_xor_sync(0xFFFFFFFFu, {da}, _m);")
                lines.append(f"            float _ob = __shfl_xor_sync(0xFFFFFFFFu, {db}, _m);")
                lines.append(f"            bool _hi = (lane & _m) != 0u;")
                lines.append(f"            {da} = _hi ? (_oa - {da}) : ({da} + _oa);")
                lines.append(f"            {db} = _hi ? (_ob - {db}) : ({db} + _ob);")
                lines.append(f"        }}")
                lines.append(f"        {da} *= 0.125f; {db} *= 0.125f;")
                lines.append(f"    }}")
                if op.apply_post_sign and op.kind in ("rad_fwht64", "rad_ifwht64"):
                    lines.append(f"    {da} *= (({mask_hex} >> (lane * 2u)) & 1ULL) ? 1.0f : -1.0f;")
                    lines.append(f"    {db} *= (({mask_hex} >> (lane * 2u + 1u)) & 1ULL) ? 1.0f : -1.0f;")

        elif isinstance(op, CombineStrataOp):
            da, db = f"{op.out}_a", f"{op.out}_b"
            if op.op == "select":
                assert op.selector is not None and len(op.sources) == 2
                s0, s1 = op.sources
                lines.append(f"    const float {da} = ({op.selector} != 0u) ? {s0}_a : {s1}_a;")
                lines.append(f"    const float {db} = ({op.selector} != 0u) ? {s0}_b : {s1}_b;")
            elif op.op == "fma":
                assert len(op.sources) == 2
                s0, s1 = op.sources
                if op.residual_scale_buf is not None:
                    lines.append(f"    const float {op.out}_rs = {op.residual_scale_buf}[0];")
                    lines.append(f"    const float {da} = fmaf({op.out}_rs, {s1}_a, {s0}_a);")
                    lines.append(f"    const float {db} = fmaf({op.out}_rs, {s1}_b, {s0}_b);")
                else:
                    lines.append(f"    const float {da} = {s0}_a + {s1}_a;")
                    lines.append(f"    const float {db} = {s0}_b + {s1}_b;")
            elif op.op == "add":
                if op.sparse_idx_buf is not None and op.sparse_val_buf is not None and op.sparse_k > 0:
                    s0 = op.sources[0]
                    lines.append(f"    // Metal 4 FC_SPARSE_OUTLIER={op.sparse_k} parity: mg_wcodec_sparse_outlier_dot_i8")
                    lines.append(f"    float {da} = {s0}_a;")
                    lines.append(f"    float {db} = {s0}_b;")
                    lines.append(f"    const uint32_t {op.out}_j0 = lane * 2u;")
                    lines.append(f"    const uint32_t {op.out}_j1 = lane * 2u + 1u;")
                    lines.append(f"    for (uint32_t {op.out}_si = 0u; {op.out}_si < {op.sparse_k}u; ++{op.out}_si) {{")
                    lines.append(f"        const uint32_t {op.out}_ix = static_cast<uint32_t>({op.sparse_idx_buf}[{op.out}_si] & 63u);")
                    lines.append(f"        const float {op.out}_sv = static_cast<float>({op.sparse_val_buf}[{op.out}_si]);")
                    lines.append(f"        if ({op.out}_ix == {op.out}_j0) {{ {da} += {op.out}_sv; }}")
                    lines.append(f"        if ({op.out}_ix == {op.out}_j1) {{ {db} += {op.out}_sv; }}")
                    lines.append("    }")
                elif op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                    lines.append(f"    const uint32_t {op.out}_j0 = lane * 2u;")
                    lines.append(f"    const uint32_t {op.out}_j1 = lane * 2u + 1u;")
                    terms_a = [
                        f"(({op.out}_j0 < {hi}u) ? {s}_a : 0.0f)"
                        if lo == 0
                        else f"(({op.out}_j0 >= {lo}u && {op.out}_j0 < {hi}u) ? {s}_a : 0.0f)"
                        for s, (lo, hi) in zip(op.sources, op.stratum_ranges)
                    ]
                    terms_b = [
                        f"(({op.out}_j1 < {hi}u) ? {s}_b : 0.0f)"
                        if lo == 0
                        else f"(({op.out}_j1 >= {lo}u && {op.out}_j1 < {hi}u) ? {s}_b : 0.0f)"
                        for s, (lo, hi) in zip(op.sources, op.stratum_ranges)
                    ]
                    lines.append(f"    const float {da} = " + " + ".join(terms_a) + ";")
                    lines.append(f"    const float {db} = " + " + ".join(terms_b) + ";")
                else:
                    if op.kind == "dual_rvq":
                        lines.append("    // Metal 4 RVQ2 parity: mg_wcodec_stream_lut_rvq2_i8_nax_64 / mg_wcodec_dual_rvq_unpack_i8")
                    lines.append(f"    const float {da} = " + " + ".join(f"{s}_a" for s in op.sources) + ";")
                    lines.append(f"    const float {db} = " + " + ".join(f"{s}_b" for s in op.sources) + ";")
            else:
                raise ValueError(f"Unsupported CombineStrataOp op: {op.op!r}")

        elif isinstance(op, QuantEncodeOp):
            sa, sb = f"{op.src}_a", f"{op.src}_b"
            p = op.out
            if op.atom_kind == "INT8":
                lines.extend(_cuda_warp_max_lines(f"fmaxf(fabsf({sa}), fabsf({sb}))", p))
                lines.append(f"    const __half {p}_sh = __float2half({p}_am > 0.0f ? fminf({p}_am * (1.0f / 127.0f), 65504.0f) : 0.0f);")
                lines.append(f"    const float {p}_sf = __half2float({p}_sh);")
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.append(f"    int {p}_qa = __float2int_rn({sa} * {p}_is); if ({p}_qa < -127) {p}_qa = -127; if ({p}_qa > 127) {p}_qa = 127;")
                lines.append(f"    int {p}_qb = __float2int_rn({sb} * {p}_is); if ({p}_qb < -127) {p}_qb = -127; if ({p}_qb > 127) {p}_qb = 127;")
                lines.append(f"    {op.out_buf}[lane * 2u] = static_cast<uint8_t>(static_cast<int8_t>({p}_qa));")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = static_cast<uint8_t>(static_cast<int8_t>({p}_qb));")
                if op.scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {p}_sh; }}")
            elif op.atom_kind == "INT6":
                lines.extend(_cuda_warp_max_lines(f"fmaxf(fabsf({sa}), fabsf({sb}))", p))
                lines.append(f"    const __half {p}_sh = __float2half({p}_am > 0.0f ? fminf({p}_am * (1.0f / 31.0f), 65504.0f) : 0.0f);")
                lines.append(f"    const float {p}_sf = __half2float({p}_sh);")
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.append(f"    int {p}_qa = __float2int_rn({sa} * {p}_is); if ({p}_qa < -31) {p}_qa = -31; if ({p}_qa > 31) {p}_qa = 31;")
                lines.append(f"    int {p}_qb = __float2int_rn({sb} * {p}_is); if ({p}_qb < -31) {p}_qb = -31; if ({p}_qb > 31) {p}_qb = 31;")
                lines.append(f"    const uint32_t {p}_u12 = (static_cast<uint32_t>({p}_qa + 31) & 63u) | ((static_cast<uint32_t>({p}_qb + 31) & 63u) << 6u);")
                lines.append(f"    const uint32_t {p}_g = lane >> 3u; const uint32_t {p}_sub = lane & 7u; const uint32_t {p}_b0 = {p}_g << 3u;")
                for k in range(8):
                    lines.append(f"    const uint32_t {p}_v{k} = __shfl_sync(0xFFFFFFFFu, {p}_u12, {p}_b0 + {k}u);")
                lines.append(f"    if ({p}_sub == 0u) {{ {op.out_buf}[{p}_g * 3u + 0u] = {p}_v0 | ({p}_v1 << 12u) | (({p}_v2 & 0xFFu) << 24u); }}")
                lines.append(f"    else if ({p}_sub == 1u) {{ {op.out_buf}[{p}_g * 3u + 1u] = ({p}_v2 >> 8u) | ({p}_v3 << 4u) | ({p}_v4 << 16u) | (({p}_v5 & 0xFu) << 28u); }}")
                lines.append(f"    else if ({p}_sub == 2u) {{ {op.out_buf}[{p}_g * 3u + 2u] = ({p}_v5 >> 4u) | ({p}_v6 << 8u) | ({p}_v7 << 20u); }}")
                if op.scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {p}_sh; }}")
            elif op.atom_kind == "INT4":
                lines.extend(_cuda_warp_max_lines(f"fmaxf(fabsf({sa}), fabsf({sb}))", p))
                lines.append(f"    const __half {p}_sh = __float2half({p}_am > 0.0f ? fminf({p}_am * (1.0f / 7.0f), 65504.0f) : 0.0f);")
                lines.append(f"    const float {p}_sf = __half2float({p}_sh);")
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.append(f"    int {p}_qa = __float2int_rn({sa} * {p}_is); if ({p}_qa < -7) {p}_qa = -7; if ({p}_qa > 7) {p}_qa = 7;")
                lines.append(f"    int {p}_qb = __float2int_rn({sb} * {p}_is); if ({p}_qb < -7) {p}_qb = -7; if ({p}_qb > 7) {p}_qb = 7;")
                lines.append(f"    {op.out_buf}[lane] = static_cast<uint8_t>((static_cast<uint32_t>({p}_qa) & 0xFu) | ((static_cast<uint32_t>({p}_qb) & 0xFu) << 4u));")
                if op.scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {p}_sh; }}")
            elif op.atom_kind == "NVFP4":
                lines.extend(_cuda_warp_max_lines(f"fmaxf(fabsf({sa}), fabsf({sb}))", p, stages=(1, 2, 4)))
                lines.append(f"    const float {p}_req = ({p}_am > 0.0f) ? ({p}_am * (1.0f / 6.0f)) : 0.0f;")
                lines.extend(_cuda_e4m3_encode_lines(f"{p}_req", f"{p}_se4", f"{p}_enc"))
                lines.extend(_cuda_e4m3_decode_lines(f"{p}_se4", f"{p}_sf", f"{p}_dec"))
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.extend(_cuda_e2m1_encode_lines(f"({sa} * {p}_is)", f"{p}_na", f"{p}_qa"))
                lines.extend(_cuda_e2m1_encode_lines(f"({sb} * {p}_is)", f"{p}_nb", f"{p}_qb"))
                lines.append(f"    {op.out_buf}[lane] = static_cast<uint8_t>(({p}_na & 0xFu) | (({p}_nb & 0xFu) << 4u));")
                if op.scale_buf is not None:
                    lines.append(f"    if ((lane & 7u) == 0u) {{ {op.scale_buf}[lane >> 3u] = {p}_se4; }}")
                if op.row_scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.row_scale_buf}[0] = 1.0f; }}")
            elif op.atom_kind == "MXFP8":
                lines.extend(_cuda_warp_max_lines(f"fmaxf(fabsf({sa}), fabsf({sb}))", p, stages=(1, 2, 4, 8)))
                lines.append(f"    uint32_t {p}_e8 = 127u;")
                lines.append(f"    if ({p}_am > 0.0f) {{")
                lines.append(f"        uint32_t {p}_fb = __float_as_uint(fmaxf({p}_am * (1.0f / 448.0f), 1e-30f));")
                lines.append(f"        {p}_e8 = ({p}_fb >> 23u) & 0xFFu;")
                lines.append(f"        if (({p}_fb & 0x7FFFFFu) != 0u) {p}_e8++;")
                lines.append(f"        if ({p}_e8 < 1u) {p}_e8 = 1u; if ({p}_e8 > 254u) {p}_e8 = 254u;")
                lines.append(f"    }}")
                lines.append(f"    const float {p}_sf = __uint_as_float({p}_e8 << 23u);")
                lines.append(f"    const float {p}_is = ({p}_sf > 0.0f) ? (1.0f / {p}_sf) : 0.0f;")
                lines.extend(_cuda_e4m3_encode_lines(f"({sa} * {p}_is)", f"{p}_qa", f"{p}_ea"))
                lines.extend(_cuda_e4m3_encode_lines(f"({sb} * {p}_is)", f"{p}_qb", f"{p}_eb"))
                lines.append(f"    {op.out_buf}[lane * 2u] = {p}_qa;")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = {p}_qb;")
                if op.scale_buf is not None:
                    lines.append(f"    if ((lane & 15u) == 0u) {{ {op.scale_buf}[lane >> 4u] = static_cast<uint8_t>({p}_e8); }}")
            elif op.atom_kind == "BF16":
                lines.append(f"    {op.out_buf}[lane * 2u] = static_cast<uint16_t>(__float_as_uint({sa}) >> 16u);")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = static_cast<uint16_t>(__float_as_uint({sb}) >> 16u);")
            elif op.atom_kind == "FP16":
                lines.append(f"    {op.out_buf}[lane * 2u] = __half_as_ushort(__float2half({sa}));")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = __half_as_ushort(__float2half({sb}));")
            elif op.atom_kind == "FP32":
                lines.append(f"    {op.out_buf}[lane * 2u] = __float_as_uint({sa});")
                lines.append(f"    {op.out_buf}[lane * 2u + 1u] = __float_as_uint({sb});")
            elif op.atom_kind in ("LUT16", "LUT_I8"):
                lines.extend(_cuda_warp_max_lines(f"fmaxf(fabsf({sa}), fabsf({sb}))", p))
                q_max_val = max(1, (1 << max(1, int(op.bitwidth) - 1)) - 1) if op.atom_kind == "LUT_I8" else 7
                q_lim = (1 << max(1, int(op.bitwidth))) - 1 if op.atom_kind == "LUT_I8" else 15
                lines.append(f"    const __half {p}_sh = __float2half({p}_am > 0.0f ? fminf({p}_am * (1.0f / {float(q_max_val):.1f}f), 65504.0f) : 0.0f);")
                lines.append(f"    const float {p}_is = (__half2float({p}_sh) > 0.0f) ? (1.0f / __half2float({p}_sh)) : 0.0f;")
                lines.append(f"    int {p}_qa = __float2int_rn({sa} * {p}_is) + {q_max_val}; if ({p}_qa < 0) {p}_qa = 0; if ({p}_qa > {q_lim}) {p}_qa = {q_lim};")
                lines.append(f"    int {p}_qb = __float2int_rn({sb} * {p}_is) + {q_max_val}; if ({p}_qb < 0) {p}_qb = 0; if ({p}_qb > {q_lim}) {p}_qb = {q_lim};")
                if op.packing == "packed_b2":
                    lines.append(f"    const uint32_t {p}_p4 = (static_cast<uint32_t>({p}_qa) & 3u) | ((static_cast<uint32_t>({p}_qb) & 3u) << 2u);")
                    lines.append(f"    const uint32_t {p}_hi4 = __shfl_xor_sync(0xFFFFFFFFu, {p}_p4, 1);")
                    lines.append(f"    if ((lane & 1u) == 0u) {{ {op.out_buf}[lane >> 1u] = static_cast<uint8_t>({p}_p4 | ({p}_hi4 << 4u)); }}")
                else:
                    lines.append(f"    {op.out_buf}[lane] = static_cast<uint8_t>({p}_qa | ({p}_qb << 4));")
                if op.scale_buf is not None:
                    lines.append(f"    if (lane == 0u) {{ {op.scale_buf}[0] = {p}_sh; }}")
            else:
                raise ValueError(f"Unsupported QuantEncodeOp atom_kind: {op.atom_kind!r}")

    if prog.direction == "decode":
        lines.append(f"    out_a = {prog.result_ssa}_a;")
        lines.append(f"    out_b = {prog.result_ssa}_b;")
    lines.append("}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 5. Backend Emitter 3: Apple AIR / LLVM IR SSA
# ---------------------------------------------------------------------------


def _llvm_f32(val: float) -> str:
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", float(f32)))[0]
    return f"0x{bits:016X}"


def _air_e2m1_decode_ssa(nib: str, out: str, pfx: str) -> list[str]:
    return [
        f"  %{pfx}_m = and i32 {nib}, 7",
        f"  %{pfx}_sh = shl nuw i32 %{pfx}_m, 2",
        f"  %{pfx}_lut = lshr i32 {_E2M1_TABLE_U32}, %{pfx}_sh",
        f"  %{pfx}_m2 = and i32 %{pfx}_lut, 15",
        f"  %{pfx}_mf = uitofp i32 %{pfx}_m2 to float",
        f"  %{pfx}_pos = fmul fast float %{pfx}_mf, {_llvm_f32(0.5)}",
        f"  %{pfx}_neg = fneg fast float %{pfx}_pos",
        f"  %{pfx}_sb = and i32 {nib}, 8",
        f"  %{pfx}_isneg = icmp ne i32 %{pfx}_sb, 0",
        f"  {out} = select i1 %{pfx}_isneg, float %{pfx}_neg, float %{pfx}_pos",
    ]


def _air_e4m3_decode_ssa(u32_val: str, out: str, pfx: str) -> list[str]:
    return [
        f"  %{pfx}_sb = and i32 {u32_val}, 128",
        f"  %{pfx}_s31 = shl i32 %{pfx}_sb, 24",
        f"  %{pfx}_e0 = lshr i32 {u32_val}, 3",
        f"  %{pfx}_e = and i32 %{pfx}_e0, 15",
        f"  %{pfx}_m = and i32 {u32_val}, 7",
        f"  %{pfx}_issub = icmp eq i32 %{pfx}_e, 0",
        f"  %{pfx}_e15 = icmp eq i32 %{pfx}_e, 15",
        f"  %{pfx}_m7 = icmp eq i32 %{pfx}_m, 7",
        f"  %{pfx}_isnan = and i1 %{pfx}_e15, %{pfx}_m7",
        f"  %{pfx}_mf = uitofp i32 %{pfx}_m to float",
        f"  %{pfx}_smag = fmul fast float %{pfx}_mf, {_llvm_f32(1.0 / 512.0)}",
        f"  %{pfx}_sneg = fneg fast float %{pfx}_smag",
        f"  %{pfx}_hassign = icmp ne i32 %{pfx}_sb, 0",
        f"  %{pfx}_subv = select i1 %{pfx}_hassign, float %{pfx}_sneg, float %{pfx}_smag",
        f"  %{pfx}_ep = add nuw i32 %{pfx}_e, 120",
        f"  %{pfx}_es = shl i32 %{pfx}_ep, 23",
        f"  %{pfx}_ms = shl i32 %{pfx}_m, 20",
        f"  %{pfx}_nb0 = or i32 %{pfx}_s31, %{pfx}_es",
        f"  %{pfx}_nb = or i32 %{pfx}_nb0, %{pfx}_ms",
        f"  %{pfx}_normv = bitcast i32 %{pfx}_nb to float",
        f"  %{pfx}_v0 = select i1 %{pfx}_issub, float %{pfx}_subv, float %{pfx}_normv",
        f"  {out} = select i1 %{pfx}_isnan, float 0.000000e+00, float %{pfx}_v0",
    ]


def _air_e8m0_decode_ssa(u32_val: str, out: str, pfx: str) -> list[str]:
    return [
        f"  %{pfx}_isnan = icmp eq i32 {u32_val}, 255",
        f"  %{pfx}_iszero = icmp eq i32 {u32_val}, 0",
        f"  %{pfx}_sh = shl i32 {u32_val}, 23",
        f"  %{pfx}_b0 = select i1 %{pfx}_iszero, i32 4194304, i32 %{pfx}_sh",
        f"  %{pfx}_b1 = select i1 %{pfx}_isnan, i32 0, i32 %{pfx}_b0",
        f"  {out} = bitcast i32 %{pfx}_b1 to float",
    ]


def emit_codec_air_ssa(prog: CodecMicroProgram, prefix: str = "c") -> str:
    """Emit composable Apple AIR / LLVM IR SSA instructions from ``CodecMicroProgram``.

    Assumes the enclosing AIR kernel defines ``%lane`` (``i32`` in ``0..31``),
    typed ``addrspace(1)*`` buffer arguments matching ``prog.inputs`` (and
    ``prog.outputs`` for encode), and ``%in_pair_a`` / ``%in_pair_b`` (``float``)
    when ``prog.direction == "encode"``.
    For ``decode``, the final decoded SSA values are ``%{prefix}_out_a`` and
    ``%{prefix}_out_b`` (both ``float``).
    """
    p = prefix
    helpers_s = ", ".join(prog.metal4_helpers) if prog.metal4_helpers else "none"
    lines: list[str] = [
        f"  ; CodecMicroProgram ({prog.direction}, bpe={prog.effective_bpe:.3f}, adjoint={prog.is_adjoint})",
        f"  ; Metal 4 dispatch: kernel={prog.metal4_kernel or 'generic'} FC_LUT_BITS={prog.fc_lut_bits} FC_SPARSE_OUTLIER={prog.fc_sparse_outlier} helpers=[{helpers_s}]",
        f"  %{p}_lane64 = zext i32 %lane to i64",
        f"  %{p}_lane2 = shl nuw i32 %lane, 1",
        f"  %{p}_lane2_1 = or i32 %{p}_lane2, 1",
        f"  %{p}_lane2_64 = zext i32 %{p}_lane2 to i64",
        f"  %{p}_lane2_1_64 = zext i32 %{p}_lane2_1 to i64",
    ]

    ssa_map: dict[str, tuple[str, str]] = {}
    if prog.direction == "encode":
        ssa_map["in_pair"] = ("%in_pair_a", "%in_pair_b")

    for op in prog.ops:
        op_p = f"{p}_{op.out}"
        if isinstance(op, LoadBitsOp):
            va, vb = f"%{op_p}_a", f"%{op_p}_b"
            if op.packing in ("zero", "rans", "mealy_rans"):
                lines.append(f"  {va} = add i32 0, 0")
                lines.append(f"  {vb} = add i32 0, 0")
            elif op.packing == "packed_b1":
                lines.append(f"  %{op_p}_by = lshr i32 %lane, 2")
                lines.append(f"  %{op_p}_by64 = zext i32 %{op_p}_by to i64")
                lines.append(f"  %{op_p}_ptr = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{op_p}_by64")
                lines.append(f"  %{op_p}_b8 = load i8, i8 addrspace(1)* %{op_p}_ptr, align 1")
                lines.append(f"  %{op_p}_u32 = zext i8 %{op_p}_b8 to i32")
                lines.append(f"  %{op_p}_lm = and i32 %lane, 3")
                lines.append(f"  %{op_p}_sh0 = shl i32 %{op_p}_lm, 1")
                lines.append(f"  %{op_p}_sh1 = add nuw i32 %{op_p}_sh0, 1")
                lines.append(f"  %{op_p}_s0 = lshr i32 %{op_p}_u32, %{op_p}_sh0")
                lines.append(f"  %{op_p}_s1 = lshr i32 %{op_p}_u32, %{op_p}_sh1")
                lines.append(f"  {va} = and i32 %{op_p}_s0, 1")
                lines.append(f"  {vb} = and i32 %{op_p}_s1, 1")
            elif op.packing == "packed_b2":
                lines.append(f"  %{op_p}_by = lshr i32 %lane, 1")
                lines.append(f"  %{op_p}_by64 = zext i32 %{op_p}_by to i64")
                lines.append(f"  %{op_p}_ptr = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{op_p}_by64")
                lines.append(f"  %{op_p}_b8 = load i8, i8 addrspace(1)* %{op_p}_ptr, align 1")
                lines.append(f"  %{op_p}_u32 = zext i8 %{op_p}_b8 to i32")
                lines.append(f"  %{op_p}_lm = and i32 %lane, 1")
                lines.append(f"  %{op_p}_sh0 = shl i32 %{op_p}_lm, 2")
                lines.append(f"  %{op_p}_sh1 = add nuw i32 %{op_p}_sh0, 2")
                lines.append(f"  %{op_p}_s0 = lshr i32 %{op_p}_u32, %{op_p}_sh0")
                lines.append(f"  %{op_p}_s1 = lshr i32 %{op_p}_u32, %{op_p}_sh1")
                lines.append(f"  {va} = and i32 %{op_p}_s0, 3")
                lines.append(f"  {vb} = and i32 %{op_p}_s1, 3")
            elif op.packing == "packed_b3":
                lines.append(f"  %{op_p}_bit = mul nuw i32 %lane, 6")
                lines.append(f"  %{op_p}_by = lshr i32 %{op_p}_bit, 3")
                lines.append(f"  %{op_p}_sh0 = and i32 %{op_p}_bit, 7")
                lines.append(f"  %{op_p}_sh1 = add nuw i32 %{op_p}_sh0, 3")
                lines.append(f"  %{op_p}_by64 = zext i32 %{op_p}_by to i64")
                lines.append(f"  %{op_p}_by1_64 = add nuw i64 %{op_p}_by64, 1")
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{op_p}_by64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{op_p}_by1_64")
                lines.append(f"  %{op_p}_b0 = load i8, i8 addrspace(1)* %{op_p}_p0, align 1")
                lines.append(f"  %{op_p}_b1 = load i8, i8 addrspace(1)* %{op_p}_p1, align 1")
                lines.append(f"  %{op_p}_u0 = zext i8 %{op_p}_b0 to i32")
                lines.append(f"  %{op_p}_u1 = zext i8 %{op_p}_b1 to i32")
                lines.append(f"  %{op_p}_u1s = shl i32 %{op_p}_u1, 8")
                lines.append(f"  %{op_p}_w = or i32 %{op_p}_u0, %{op_p}_u1s")
                lines.append(f"  %{op_p}_s0 = lshr i32 %{op_p}_w, %{op_p}_sh0")
                lines.append(f"  %{op_p}_s1 = lshr i32 %{op_p}_w, %{op_p}_sh1")
                lines.append(f"  {va} = and i32 %{op_p}_s0, 7")
                lines.append(f"  {vb} = and i32 %{op_p}_s1, 7")
            elif op.packing == "nibble":
                lines.append(f"  %{op_p}_ptr = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{p}_lane64")
                lines.append(f"  %{op_p}_b8 = load i8, i8 addrspace(1)* %{op_p}_ptr, align 1")
                lines.append(f"  %{op_p}_u32 = zext i8 %{op_p}_b8 to i32")
                lines.append(f"  {va} = and i32 %{op_p}_u32, 15")
                lines.append(f"  %{op_p}_hi = lshr i32 %{op_p}_u32, 4")
                lines.append(f"  {vb} = and i32 %{op_p}_hi, 15")
            elif op.packing == "packed6_3w8l":
                lines.append(f"  %{op_p}_bit = mul nuw i32 %lane, 12")
                lines.append(f"  %{op_p}_w = lshr i32 %{op_p}_bit, 5")
                lines.append(f"  %{op_p}_sh = and i32 %{op_p}_bit, 31")
                lines.append(f"  %{op_p}_w64 = zext i32 %{op_p}_w to i64")
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{op_p}_w64")
                lines.append(f"  %{op_p}_lo = load i32, i32 addrspace(1)* %{op_p}_p0, align 4")
                lines.append(f"  %{op_p}_need = icmp ugt i32 %{op_p}_sh, 20")
                lines.append(f"  %{op_p}_wn = add nuw i32 %{op_p}_w, 1")
                lines.append(f"  %{op_p}_w1 = select i1 %{op_p}_need, i32 %{op_p}_wn, i32 %{op_p}_w")
                lines.append(f"  %{op_p}_w1_64 = zext i32 %{op_p}_w1 to i64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{op_p}_w1_64")
                lines.append(f"  %{op_p}_hi = load i32, i32 addrspace(1)* %{op_p}_p1, align 4")
                lines.append(f"  %{op_p}_lo_s = lshr i32 %{op_p}_lo, %{op_p}_sh")
                lines.append(f"  %{op_p}_rsh = sub i32 32, %{op_p}_sh")
                lines.append(f"  %{op_p}_hi_s = shl i32 %{op_p}_hi, %{op_p}_rsh")
                lines.append(f"  %{op_p}_hi_m = select i1 %{op_p}_need, i32 %{op_p}_hi_s, i32 0")
                lines.append(f"  %{op_p}_comb = or i32 %{op_p}_lo_s, %{op_p}_hi_m")
                lines.append(f"  %{op_p}_u12 = and i32 %{op_p}_comb, 4095")
                lines.append(f"  {va} = and i32 %{op_p}_u12, 63")
                lines.append(f"  %{op_p}_u12h = lshr i32 %{op_p}_u12, 6")
                lines.append(f"  {vb} = and i32 %{op_p}_u12h, 63")
            elif op.packing == "byte":
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_1_64")
                lines.append(f"  %{op_p}_b0 = load i8, i8 addrspace(1)* %{op_p}_p0, align 1")
                lines.append(f"  %{op_p}_b1 = load i8, i8 addrspace(1)* %{op_p}_p1, align 1")
                lines.append(f"  {va} = zext i8 %{op_p}_b0 to i32")
                lines.append(f"  {vb} = zext i8 %{op_p}_b1 to i32")
            elif op.packing == "u16":
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i16, i16 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i16, i16 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_1_64")
                lines.append(f"  %{op_p}_w0 = load i16, i16 addrspace(1)* %{op_p}_p0, align 2")
                lines.append(f"  %{op_p}_w1 = load i16, i16 addrspace(1)* %{op_p}_p1, align 2")
                lines.append(f"  {va} = zext i16 %{op_p}_w0 to i32")
                lines.append(f"  {vb} = zext i16 %{op_p}_w1 to i32")
            elif op.packing == "u32":
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_1_64")
                lines.append(f"  {va} = load i32, i32 addrspace(1)* %{op_p}_p0, align 4")
                lines.append(f"  {vb} = load i32, i32 addrspace(1)* %{op_p}_p1, align 4")
            else:
                raise ValueError(f"Unsupported packing: {op.packing!r}")
            ssa_map[op.out] = (va, vb)

        elif isinstance(op, DequantAtomOp):
            sa, sb = ssa_map[op.src]
            da, db = f"%{op_p}_a", f"%{op_p}_b"
            if op.atom_kind == "NVFP4":
                lines.extend(_air_e2m1_decode_ssa(sa, da, f"{op_p}_pa"))
                lines.extend(_air_e2m1_decode_ssa(sb, db, f"{op_p}_pb"))
            elif op.atom_kind == "MXFP8":
                lines.extend(_air_e4m3_decode_ssa(sa, da, f"{op_p}_pa"))
                lines.extend(_air_e4m3_decode_ssa(sb, db, f"{op_p}_pb"))
            elif op.atom_kind == "INT8":
                lines.append(f"  %{op_p}_t0 = trunc i32 {sa} to i8")
                lines.append(f"  %{op_p}_t1 = trunc i32 {sb} to i8")
                lines.append(f"  {da} = sitofp i8 %{op_p}_t0 to float")
                lines.append(f"  {db} = sitofp i8 %{op_p}_t1 to float")
            elif op.atom_kind == "INT6":
                lines.append(f"  %{op_p}_m0 = and i32 {sa}, 63")
                lines.append(f"  %{op_p}_m1 = and i32 {sb}, 63")
                lines.append(f"  %{op_p}_s0 = add i32 %{op_p}_m0, {op.bias}")
                lines.append(f"  %{op_p}_s1 = add i32 %{op_p}_m1, {op.bias}")
                lines.append(f"  {da} = sitofp i32 %{op_p}_s0 to float")
                lines.append(f"  {db} = sitofp i32 %{op_p}_s1 to float")
            elif op.atom_kind == "INT4":
                lines.append(f"  %{op_p}_sh0 = shl i32 {sa}, 28")
                lines.append(f"  %{op_p}_sx0 = ashr i32 %{op_p}_sh0, 28")
                lines.append(f"  %{op_p}_sh1 = shl i32 {sb}, 28")
                lines.append(f"  %{op_p}_sx1 = ashr i32 %{op_p}_sh1, 28")
                lines.append(f"  {da} = sitofp i32 %{op_p}_sx0 to float")
                lines.append(f"  {db} = sitofp i32 %{op_p}_sx1 to float")
            elif op.atom_kind == "BF16":
                lines.append(f"  %{op_p}_b0 = shl i32 {sa}, 16")
                lines.append(f"  %{op_p}_b1 = shl i32 {sb}, 16")
                lines.append(f"  {da} = bitcast i32 %{op_p}_b0 to float")
                lines.append(f"  {db} = bitcast i32 %{op_p}_b1 to float")
            elif op.atom_kind == "FP16":
                lines.append(f"  %{op_p}_t0 = trunc i32 {sa} to i16")
                lines.append(f"  %{op_p}_t1 = trunc i32 {sb} to i16")
                lines.append(f"  %{op_p}_h0 = bitcast i16 %{op_p}_t0 to half")
                lines.append(f"  %{op_p}_h1 = bitcast i16 %{op_p}_t1 to half")
                lines.append(f"  {da} = fpext half %{op_p}_h0 to float")
                lines.append(f"  {db} = fpext half %{op_p}_h1 to float")
            elif op.atom_kind == "FP32":
                lines.append(f"  {da} = bitcast i32 {sa} to float")
                lines.append(f"  {db} = bitcast i32 {sb} to float")
            elif op.atom_kind == "ZERO":
                lines.append(f"  {da} = fadd float 0.0, 0.0")
                lines.append(f"  {db} = fadd float 0.0, 0.0")
            elif op.atom_kind == "LUT_I8":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"  %{op_p}_i0 = and i32 {sa}, {mask}")
                lines.append(f"  %{op_p}_i1 = and i32 {sb}, {mask}")
                lines.append(f"  %{op_p}_i0_64 = zext i32 %{op_p}_i0 to i64")
                lines.append(f"  %{op_p}_i1_64 = zext i32 %{op_p}_i1 to i64")
                lines.append(f"  %{op_p}_lp0 = getelementptr inbounds i8, i8 addrspace(1)* %{op.lut_buf}, i64 %{op_p}_i0_64")
                lines.append(f"  %{op_p}_lp1 = getelementptr inbounds i8, i8 addrspace(1)* %{op.lut_buf}, i64 %{op_p}_i1_64")
                lines.append(f"  %{op_p}_lv0 = load i8, i8 addrspace(1)* %{op_p}_lp0, align 1")
                lines.append(f"  %{op_p}_lv1 = load i8, i8 addrspace(1)* %{op_p}_lp1, align 1")
                lines.append(f"  {da} = sitofp i8 %{op_p}_lv0 to float")
                lines.append(f"  {db} = sitofp i8 %{op_p}_lv1 to float")
            elif op.atom_kind in ("LATTICE_E8_I8", "LATTICE_D4_I8"):
                assert op.coset_buf is not None
                c_sh = 2 if op.atom_kind == "LATTICE_E8_I8" else 1
                helper = "mg_wcodec_lattice_e8_unpack_i8" if op.atom_kind == "LATTICE_E8_I8" else "mg_wcodec_lattice_d4_unpack_i8"
                lines.append(f"  ; Metal 4 helper: {helper}")
                lines.append(f"  %{op_p}_ci = lshr i32 %lane, {c_sh}")
                lines.append(f"  %{op_p}_ci64 = zext i32 %{op_p}_ci to i64")
                lines.append(f"  %{op_p}_cp = getelementptr inbounds i8, i8 addrspace(1)* %{op.coset_buf}, i64 %{op_p}_ci64")
                lines.append(f"  %{op_p}_cb8 = load i8, i8 addrspace(1)* %{op_p}_cp, align 1")
                lines.append(f"  %{op_p}_cb32 = zext i8 %{op_p}_cb8 to i32")
                lines.append(f"  %{op_p}_cb = and i32 %{op_p}_cb32, 1")
                lines.append(f"  %{op_p}_ia0 = fptosi float {sa} to i32")
                lines.append(f"  %{op_p}_ib0 = fptosi float {sb} to i32")
                lines.append(f"  %{op_p}_ia1 = shl i32 %{op_p}_ia0, 1")
                lines.append(f"  %{op_p}_ib1 = shl i32 %{op_p}_ib0, 1")
                lines.append(f"  %{op_p}_ia2 = add i32 %{op_p}_ia1, %{op_p}_cb")
                lines.append(f"  %{op_p}_ib2 = add i32 %{op_p}_ib1, %{op_p}_cb")
                lines.append(f"  %{op_p}_ia3 = call i32 @air.clamp.s.i32(i32 %{op_p}_ia2, i32 -127, i32 127)")
                lines.append(f"  %{op_p}_ib3 = call i32 @air.clamp.s.i32(i32 %{op_p}_ib2, i32 -127, i32 127)")
                lines.append(f"  {da} = sitofp i32 %{op_p}_ia3 to float")
                lines.append(f"  {db} = sitofp i32 %{op_p}_ib3 to float")
            elif op.atom_kind in ("MEALY_RANS_I8", "RANS_I8"):
                assert op.rans_words_buf is not None and op.rans_lut_buf is not None
                assert op.rans_state_buf is not None and op.rans_count_buf is not None
                is_mealy = op.atom_kind == "MEALY_RANS_I8"
                helper = "mg_wcodec_mealy_rans_decode_i8" if is_mealy else "mg_wcodec_rans_decode_i8"
                lines.append(f"  ; Metal 4 helper: {helper}")
                lines.append(f"  %{op_p}_stp = getelementptr inbounds i32, i32 addrspace(1)* %{op.rans_state_buf}, i64 %{p}_lane64")
                lines.append(f"  %{op_p}_st0 = load i32, i32 addrspace(1)* %{op_p}_stp, align 4")
                lines.append(f"  %{op_p}_ctp = getelementptr inbounds i16, i16 addrspace(1)* %{op.rans_count_buf}, i64 %{p}_lane64")
                lines.append(f"  %{op_p}_ct16 = load i16, i16 addrspace(1)* %{op_p}_ctp, align 2")
                lines.append(f"  %{op_p}_ptr0 = zext i16 %{op_p}_ct16 to i32")
                lines.append(f"  %{op_p}_sl0 = and i32 %{op_p}_st0, 1023")
                lines.append(f"  %{op_p}_sl0_64 = zext i32 %{op_p}_sl0 to i64")
                lines.append(f"  %{op_p}_lp0 = getelementptr inbounds i32, i32 addrspace(1)* %{op.rans_lut_buf}, i64 %{op_p}_sl0_64")
                lines.append(f"  %{op_p}_pk0 = load i32, i32 addrspace(1)* %{op_p}_lp0, align 4")
                lines.append(f"  %{op_p}_q0_8 = trunc i32 %{op_p}_pk0 to i8")
                lines.append(f"  %{op_p}_q0 = sext i8 %{op_p}_q0_8 to i32")
                lines.append(f"  %{op_p}_f0s = lshr i32 %{op_p}_pk0, 8")
                lines.append(f"  %{op_p}_f0 = and i32 %{op_p}_f0s, 4095")
                lines.append(f"  %{op_p}_b0 = lshr i32 %{op_p}_pk0, 20")
                lines.append(f"  %{op_p}_sh0 = lshr i32 %{op_p}_st0, 10")
                lines.append(f"  %{op_p}_m0 = mul i32 %{op_p}_f0, %{op_p}_sh0")
                lines.append(f"  %{op_p}_st1_a = add i32 %{op_p}_m0, %{op_p}_b0")
                lines.append(f"  %{op_p}_rn0 = icmp ult i32 %{op_p}_st1_a, 65536")
                lines.append(f"  %{op_p}_pm0 = sub i32 %{op_p}_ptr0, 1")
                lines.append(f"  %{op_p}_pi0 = select i1 %{op_p}_rn0, i32 %{op_p}_pm0, i32 0")
                lines.append(f"  %{op_p}_wo0 = add i32 %lane, 0")
                lines.append(f"  %{op_p}_ws0 = shl i32 %{op_p}_pi0, 5")
                lines.append(f"  %{op_p}_wi0 = add i32 %{op_p}_ws0, %{op_p}_wo0")
                lines.append(f"  %{op_p}_wi0_64 = zext i32 %{op_p}_wi0 to i64")
                lines.append(f"  %{op_p}_wp0 = getelementptr inbounds i16, i16 addrspace(1)* %{op.rans_words_buf}, i64 %{op_p}_wi0_64")
                lines.append(f"  %{op_p}_w0_16 = load i16, i16 addrspace(1)* %{op_p}_wp0, align 2")
                lines.append(f"  %{op_p}_w0 = zext i16 %{op_p}_w0_16 to i32")
                lines.append(f"  %{op_p}_st1_sh = shl i32 %{op_p}_st1_a, 16")
                lines.append(f"  %{op_p}_st1_rn = or i32 %{op_p}_st1_sh, %{op_p}_w0")
                lines.append(f"  %{op_p}_st1 = select i1 %{op_p}_rn0, i32 %{op_p}_st1_rn, i32 %{op_p}_st1_a")
                lines.append(f"  %{op_p}_sl1_raw = and i32 %{op_p}_st1, 1023")
                if is_mealy:
                    lines.append(f"  %{op_p}_q0n = sub i32 0, %{op_p}_q0")
                    lines.append(f"  %{op_p}_q0neg = icmp slt i32 %{op_p}_q0, 0")
                    lines.append(f"  %{op_p}_q0abs = select i1 %{op_p}_q0neg, i32 %{op_p}_q0n, i32 %{op_p}_q0")
                    lines.append(f"  %{op_p}_hi1 = icmp sgt i32 %{op_p}_q0abs, 1")
                    lines.append(f"  %{op_p}_ctx1 = select i1 %{op_p}_hi1, i32 1024, i32 0")
                    lines.append(f"  %{op_p}_sl1 = add i32 %{op_p}_ctx1, %{op_p}_sl1_raw")
                else:
                    lines.append(f"  %{op_p}_sl1 = add i32 %{op_p}_sl1_raw, 0")
                lines.append(f"  %{op_p}_sl1_64 = zext i32 %{op_p}_sl1 to i64")
                lines.append(f"  %{op_p}_lp1 = getelementptr inbounds i32, i32 addrspace(1)* %{op.rans_lut_buf}, i64 %{op_p}_sl1_64")
                lines.append(f"  %{op_p}_pk1 = load i32, i32 addrspace(1)* %{op_p}_lp1, align 4")
                lines.append(f"  %{op_p}_q1_8 = trunc i32 %{op_p}_pk1 to i8")
                lines.append(f"  %{op_p}_q1 = sext i8 %{op_p}_q1_8 to i32")
                if is_mealy:
                    alpha_q4 = (0, 4, 8, 10, 12, 14, 15, 16)[op.mealy_alpha_idx & 7]
                    lines.append(f"  %{op_p}_pm = mul i32 %{op_p}_q0, {alpha_q4}")
                    lines.append(f"  %{op_p}_pr = ashr i32 %{op_p}_pm, 4")
                    lines.append(f"  %{op_p}_r1_raw = add i32 %{op_p}_pr, %{op_p}_q1")
                    lines.append(f"  %{op_p}_r1 = call i32 @air.clamp.s.i32(i32 %{op_p}_r1_raw, i32 -127, i32 127)")
                    lines.append(f"  {da} = sitofp i32 %{op_p}_q0 to float")
                    lines.append(f"  {db} = sitofp i32 %{op_p}_r1 to float")
                else:
                    lines.append(f"  {da} = sitofp i32 %{op_p}_q0 to float")
                    lines.append(f"  {db} = sitofp i32 %{op_p}_q1 to float")
            elif op.atom_kind == "LUT16":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"  %{op_p}_i0 = and i32 {sa}, {mask}")
                lines.append(f"  %{op_p}_i1 = and i32 {sb}, {mask}")
                lines.append(f"  %{op_p}_i0_64 = zext i32 %{op_p}_i0 to i64")
                lines.append(f"  %{op_p}_i1_64 = zext i32 %{op_p}_i1 to i64")
                lines.append(f"  %{op_p}_lp0 = getelementptr inbounds float, float addrspace(1)* %{op.lut_buf}, i64 %{op_p}_i0_64")
                lines.append(f"  %{op_p}_lp1 = getelementptr inbounds float, float addrspace(1)* %{op.lut_buf}, i64 %{op_p}_i1_64")
                lines.append(f"  {da} = load float, float addrspace(1)* %{op_p}_lp0, align 4")
                lines.append(f"  {db} = load float, float addrspace(1)* %{op_p}_lp1, align 4")
            else:
                raise ValueError(f"Unsupported atom_kind: {op.atom_kind!r}")
            ssa_map[op.out] = (da, db)

        elif isinstance(op, ScaleApplyOp):
            sa, sb = ssa_map[op.src]
            da, db = f"%{op_p}_a", f"%{op_p}_b"
            if op.block_size >= 64:
                sidx64 = "0"
            else:
                shift = (op.block_size // 2).bit_length() - 1
                lines.append(f"  %{op_p}_si32 = lshr i32 %lane, {shift}")
                lines.append(f"  %{op_p}_si64 = zext i32 %{op_p}_si32 to i64")
                sidx64 = f"%{op_p}_si64"

            if op.scale_fmt == "none":
                sc_var = _llvm_f32(1.0)
            elif op.scale_fmt == "e4m3":
                assert op.scale_buf is not None
                lines.append(f"  %{op_p}_sp = getelementptr inbounds i8, i8 addrspace(1)* %{op.scale_buf}, i64 {sidx64}")
                lines.append(f"  %{op_p}_sb8 = load i8, i8 addrspace(1)* %{op_p}_sp, align 1")
                lines.append(f"  %{op_p}_su = zext i8 %{op_p}_sb8 to i32")
                lines.extend(_air_e4m3_decode_ssa(f"%{op_p}_su", f"%{op_p}_sc0", f"{op_p}_sdec"))
                sc_var = f"%{op_p}_sc0"
            elif op.scale_fmt == "e8m0":
                assert op.scale_buf is not None
                lines.append(f"  %{op_p}_sp = getelementptr inbounds i8, i8 addrspace(1)* %{op.scale_buf}, i64 {sidx64}")
                lines.append(f"  %{op_p}_sb8 = load i8, i8 addrspace(1)* %{op_p}_sp, align 1")
                lines.append(f"  %{op_p}_su = zext i8 %{op_p}_sb8 to i32")
                lines.extend(_air_e8m0_decode_ssa(f"%{op_p}_su", f"%{op_p}_sc0", f"{op_p}_sdec"))
                sc_var = f"%{op_p}_sc0"
            elif op.scale_fmt == "fp16":
                assert op.scale_buf is not None
                lines.append(f"  %{op_p}_sp = getelementptr inbounds half, half addrspace(1)* %{op.scale_buf}, i64 {sidx64}")
                lines.append(f"  %{op_p}_sh = load half, half addrspace(1)* %{op_p}_sp, align 2")
                lines.append(f"  %{op_p}_sc0 = fpext half %{op_p}_sh to float")
                sc_var = f"%{op_p}_sc0"
            elif op.scale_fmt == "fp32":
                assert op.scale_buf is not None
                lines.append(f"  %{op_p}_sp = getelementptr inbounds float, float addrspace(1)* %{op.scale_buf}, i64 {sidx64}")
                lines.append(f"  %{op_p}_sc0 = load float, float addrspace(1)* %{op_p}_sp, align 4")
                sc_var = f"%{op_p}_sc0"
            else:
                raise ValueError(f"Unsupported scale_fmt: {op.scale_fmt!r}")

            if op.row_scale_buf is not None and op.global_scale_mode != "none":
                lines.append(f"  %{op_p}_gs = load float, float addrspace(1)* %{op.row_scale_buf}, align 4")
                if op.scale_fmt == "none":
                    sc_var = f"%{op_p}_gs"
                else:
                    lines.append(f"  %{op_p}_sc = fmul fast float {sc_var}, %{op_p}_gs")
                    sc_var = f"%{op_p}_sc"

            lines.append(f"  {da} = fmul fast float {sa}, {sc_var}")
            lines.append(f"  {db} = fmul fast float {sb}, {sc_var}")
            ssa_map[op.out] = (da, db)

        elif isinstance(op, DiagonalGaugeOp):
            sa, sb = ssa_map[op.src]
            da, db = f"%{op_p}_a", f"%{op_p}_b"
            lines.append(f"  %{op_p}_dp0 = getelementptr inbounds float, float addrspace(1)* %{op.diag_buf}, i64 %{p}_lane2_64")
            lines.append(f"  %{op_p}_dp1 = getelementptr inbounds float, float addrspace(1)* %{op.diag_buf}, i64 %{p}_lane2_1_64")
            lines.append(f"  %{op_p}_d0 = load float, float addrspace(1)* %{op_p}_dp0, align 4")
            lines.append(f"  %{op_p}_d1 = load float, float addrspace(1)* %{op_p}_dp1, align 4")
            if op.inverse:
                lines.append(f"  %{op_p}_nz0 = fcmp one float %{op_p}_d0, 0.000000e+00")
                lines.append(f"  %{op_p}_nz1 = fcmp one float %{op_p}_d1, 0.000000e+00")
                lines.append(f"  %{op_p}_q0 = fdiv fast float {sa}, %{op_p}_d0")
                lines.append(f"  %{op_p}_q1 = fdiv fast float {sb}, %{op_p}_d1")
                lines.append(f"  {da} = select i1 %{op_p}_nz0, float %{op_p}_q0, float 0.000000e+00")
                lines.append(f"  {db} = select i1 %{op_p}_nz1, float %{op_p}_q1, float 0.000000e+00")
            else:
                lines.append(f"  {da} = fmul fast float {sa}, %{op_p}_d0")
                lines.append(f"  {db} = fmul fast float {sb}, %{op_p}_d1")
            ssa_map[op.out] = (da, db)

        elif isinstance(op, OrthoTransformOp):
            ca, cb = ssa_map[op.src]
            if op.kind in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
                mask_u64 = op.rad_sign_mask & _MASK64
                if op.kind in ("rad_fwht64", "rad_ifwht64"):
                    lines.append(f"  %{op_p}_rb0 = lshr i64 {mask_u64}, %{p}_lane2_64")
                    lines.append(f"  %{op_p}_rp0 = and i64 %{op_p}_rb0, 1")
                    lines.append(f"  %{op_p}_rc0 = icmp ne i64 %{op_p}_rp0, 0")
                    lines.append(f"  %{op_p}_rs0 = select i1 %{op_p}_rc0, float 1.000000e+00, float -1.000000e+00")
                    lines.append(f"  %{op_p}_rb1 = lshr i64 {mask_u64}, %{p}_lane2_1_64")
                    lines.append(f"  %{op_p}_rp1 = and i64 %{op_p}_rb1, 1")
                    lines.append(f"  %{op_p}_rc1 = icmp ne i64 %{op_p}_rp1, 0")
                    lines.append(f"  %{op_p}_rs1 = select i1 %{op_p}_rc1, float 1.000000e+00, float -1.000000e+00")
                    if op.apply_pre_sign:
                        lines.append(f"  %{op_p}_pa = fmul fast float {ca}, %{op_p}_rs0")
                        lines.append(f"  %{op_p}_pb = fmul fast float {cb}, %{op_p}_rs1")
                        ca, cb = f"%{op_p}_pa", f"%{op_p}_pb"

                lines.append(f"  %{op_p}_s0a = fadd fast float {ca}, {cb}")
                lines.append(f"  %{op_p}_s0b = fsub fast float {ca}, {cb}")
                ca, cb = f"%{op_p}_s0a", f"%{op_p}_s0b"
                for st, m in enumerate((1, 2, 4, 8, 16), start=1):
                    lines.append(f"  %{op_p}_oa{st} = call fast float @air.simd_shuffle_xor.f32(float {ca}, i16 {m})")
                    lines.append(f"  %{op_p}_ob{st} = call fast float @air.simd_shuffle_xor.f32(float {cb}, i16 {m})")
                    lines.append(f"  %{op_p}_bm{st} = and i32 %lane, {m}")
                    lines.append(f"  %{op_p}_hi{st} = icmp ne i32 %{op_p}_bm{st}, 0")
                    lines.append(f"  %{op_p}_pa{st} = fadd fast float {ca}, %{op_p}_oa{st}")
                    lines.append(f"  %{op_p}_ma{st} = fsub fast float %{op_p}_oa{st}, {ca}")
                    lines.append(f"  %{op_p}_na{st} = select i1 %{op_p}_hi{st}, float %{op_p}_ma{st}, float %{op_p}_pa{st}")
                    lines.append(f"  %{op_p}_pb{st} = fadd fast float {cb}, %{op_p}_ob{st}")
                    lines.append(f"  %{op_p}_mb{st} = fsub fast float %{op_p}_ob{st}, {cb}")
                    lines.append(f"  %{op_p}_nb{st} = select i1 %{op_p}_hi{st}, float %{op_p}_mb{st}, float %{op_p}_pb{st}")
                    ca, cb = f"%{op_p}_na{st}", f"%{op_p}_nb{st}"
                lines.append(f"  %{op_p}_za = fmul fast float {ca}, {_llvm_f32(0.125)}")
                lines.append(f"  %{op_p}_zb = fmul fast float {cb}, {_llvm_f32(0.125)}")
                ca, cb = f"%{op_p}_za", f"%{op_p}_zb"
                if op.apply_post_sign and op.kind in ("rad_fwht64", "rad_ifwht64"):
                    lines.append(f"  %{op_p}_a = fmul fast float {ca}, %{op_p}_rs0")
                    lines.append(f"  %{op_p}_b = fmul fast float {cb}, %{op_p}_rs1")
                    ca, cb = f"%{op_p}_a", f"%{op_p}_b"
            ssa_map[op.out] = (ca, cb)

        elif isinstance(op, CombineStrataOp):
            da, db = f"%{op_p}_a", f"%{op_p}_b"
            if op.op == "select":
                assert op.selector is not None and len(op.sources) == 2
                (s0a, s0b), (s1a, s1b) = ssa_map[op.sources[0]], ssa_map[op.sources[1]]
                lines.append(f"  %{op_p}_cond = icmp ne i32 %{op.selector}, 0")
                lines.append(f"  {da} = select i1 %{op_p}_cond, float {s0a}, float {s1a}")
                lines.append(f"  {db} = select i1 %{op_p}_cond, float {s0b}, float {s1b}")
            elif op.op == "fma":
                assert len(op.sources) == 2
                (s0a, s0b), (s1a, s1b) = ssa_map[op.sources[0]], ssa_map[op.sources[1]]
                if op.residual_scale_buf is not None:
                    lines.append(f"  %{op_p}_rs = load float, float addrspace(1)* %{op.residual_scale_buf}, align 4")
                    lines.append(f"  %{op_p}_pa = fmul fast float %{op_p}_rs, {s1a}")
                    lines.append(f"  %{op_p}_pb = fmul fast float %{op_p}_rs, {s1b}")
                    lines.append(f"  {da} = fadd fast float {s0a}, %{op_p}_pa")
                    lines.append(f"  {db} = fadd fast float {s0b}, %{op_p}_pb")
                else:
                    lines.append(f"  {da} = fadd fast float {s0a}, {s1a}")
                    lines.append(f"  {db} = fadd fast float {s0b}, {s1b}")
            elif op.op == "add":
                if op.sparse_idx_buf is not None and op.sparse_val_buf is not None and op.sparse_k > 0:
                    lines.append(f"  ; Metal 4 FC_SPARSE_OUTLIER={op.sparse_k} epilogue: mg_wcodec_sparse_outlier_dot_i8")
                    acc_a, acc_b = ssa_map[op.sources[0]]
                    for si in range(op.sparse_k):
                        is_last = si == op.sparse_k - 1
                        ta = da if is_last else f"%{op_p}_spa{si}"
                        tb = db if is_last else f"%{op_p}_spb{si}"
                        lines.append(f"  %{op_p}_ip{si} = getelementptr inbounds i8, i8 addrspace(1)* %{op.sparse_idx_buf}, i64 {si}")
                        lines.append(f"  %{op_p}_vp{si} = getelementptr inbounds i8, i8 addrspace(1)* %{op.sparse_val_buf}, i64 {si}")
                        lines.append(f"  %{op_p}_ib{si} = load i8, i8 addrspace(1)* %{op_p}_ip{si}, align 1")
                        lines.append(f"  %{op_p}_vb{si} = load i8, i8 addrspace(1)* %{op_p}_vp{si}, align 1")
                        lines.append(f"  %{op_p}_iu{si} = zext i8 %{op_p}_ib{si} to i32")
                        lines.append(f"  %{op_p}_ix{si} = and i32 %{op_p}_iu{si}, 63")
                        lines.append(f"  %{op_p}_vf{si} = sitofp i8 %{op_p}_vb{si} to float")
                        lines.append(f"  %{op_p}_m0_{si} = icmp eq i32 %{op_p}_ix{si}, %{p}_lane2")
                        lines.append(f"  %{op_p}_m1_{si} = icmp eq i32 %{op_p}_ix{si}, %{p}_lane2_1")
                        lines.append(f"  %{op_p}_d0_{si} = select i1 %{op_p}_m0_{si}, float %{op_p}_vf{si}, float 0.000000e+00")
                        lines.append(f"  %{op_p}_d1_{si} = select i1 %{op_p}_m1_{si}, float %{op_p}_vf{si}, float 0.000000e+00")
                        lines.append(f"  {ta} = fadd fast float {acc_a}, %{op_p}_d0_{si}")
                        lines.append(f"  {tb} = fadd fast float {acc_b}, %{op_p}_d1_{si}")
                        acc_a, acc_b = ta, tb
                else:
                    if op.kind == "dual_rvq":
                        lines.append("  ; Metal 4 RVQ2 kernel: mg_wcodec_stream_lut_rvq2_i8_nax_64 / mg_wcodec_dual_rvq_unpack_i8")
                    masked_pairs: list[tuple[str, str]] = []
                    if op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                        for idx, (src_name, (lo, hi)) in enumerate(zip(op.sources, op.stratum_ranges)):
                            sa, sb = ssa_map[src_name]
                            lines.append(f"  %{op_p}_ge0_{idx} = icmp uge i32 %{p}_lane2, {lo}")
                            lines.append(f"  %{op_p}_lt0_{idx} = icmp ult i32 %{p}_lane2, {hi}")
                            lines.append(f"  %{op_p}_in0_{idx} = and i1 %{op_p}_ge0_{idx}, %{op_p}_lt0_{idx}")
                            lines.append(f"  %{op_p}_m0_{idx} = select i1 %{op_p}_in0_{idx}, float {sa}, float 0.000000e+00")
                            lines.append(f"  %{op_p}_ge1_{idx} = icmp uge i32 %{p}_lane2_1, {lo}")
                            lines.append(f"  %{op_p}_lt1_{idx} = icmp ult i32 %{p}_lane2_1, {hi}")
                            lines.append(f"  %{op_p}_in1_{idx} = and i1 %{op_p}_ge1_{idx}, %{op_p}_lt1_{idx}")
                            lines.append(f"  %{op_p}_m1_{idx} = select i1 %{op_p}_in1_{idx}, float {sb}, float 0.000000e+00")
                            masked_pairs.append((f"%{op_p}_m0_{idx}", f"%{op_p}_m1_{idx}"))
                    else:
                        masked_pairs = [ssa_map[s] for s in op.sources]
                    acc_a, acc_b = masked_pairs[0]
                    for idx, (na, nb) in enumerate(masked_pairs[1:], start=1):
                        is_last = idx == len(masked_pairs) - 1
                        ta = da if is_last else f"%{op_p}_acc_a{idx}"
                        tb = db if is_last else f"%{op_p}_acc_b{idx}"
                        lines.append(f"  {ta} = fadd fast float {acc_a}, {na}")
                        lines.append(f"  {tb} = fadd fast float {acc_b}, {nb}")
                        acc_a, acc_b = ta, tb
                    if len(masked_pairs) == 1:
                        lines.append(f"  {da} = fadd fast float {acc_a}, 0.000000e+00")
                        lines.append(f"  {db} = fadd fast float {acc_b}, 0.000000e+00")
            else:
                raise ValueError(f"Unsupported CombineStrataOp op: {op.op!r}")
            ssa_map[op.out] = (da, db)

        elif isinstance(op, QuantEncodeOp):
            sa, sb = ssa_map[op.src]
            lines.append(f"  %{op_p}_aba = call fast float @air.fast_fabs.f32(float {sa})")
            lines.append(f"  %{op_p}_abb = call fast float @air.fast_fabs.f32(float {sb})")
            lines.append(f"  %{op_p}_ab = call fast float @air.fast_fmax.f32(float %{op_p}_aba, float %{op_p}_abb)")
            lines.append(f"  %{op_p}_amax = call fast float @air.simd_max.f32(float %{op_p}_ab)")
            qmax = 127.0 if op.atom_kind == "INT8" else (31.0 if op.atom_kind == "INT6" else (7.0 if op.atom_kind == "INT4" else 6.0))
            lines.append(f"  %{op_p}_sc = fmul fast float %{op_p}_amax, {_llvm_f32(1.0 / qmax)}")
            lines.append(f"  %{op_p}_sc_pos = fcmp ogt float %{op_p}_sc, 0.000000e+00")
            lines.append(f"  %{op_p}_inv0 = fdiv fast float 1.000000e+00, %{op_p}_sc")
            lines.append(f"  %{op_p}_inv = select i1 %{op_p}_sc_pos, float %{op_p}_inv0, float 0.000000e+00")
            lines.append(f"  %{op_p}_qa = fmul fast float {sa}, %{op_p}_inv")
            lines.append(f"  %{op_p}_qb = fmul fast float {sb}, %{op_p}_inv")
            if op.atom_kind == "INT8":
                lines.append(f"  %{op_p}_ra = call fast float @air.fast_rint.f32(float %{op_p}_qa)")
                lines.append(f"  %{op_p}_rb = call fast float @air.fast_rint.f32(float %{op_p}_qb)")
                lines.append(f"  %{op_p}_ca = call fast float @air.fast_clamp.f32(float %{op_p}_ra, float {_llvm_f32(-127.0)}, float {_llvm_f32(127.0)})")
                lines.append(f"  %{op_p}_cb = call fast float @air.fast_clamp.f32(float %{op_p}_rb, float {_llvm_f32(-127.0)}, float {_llvm_f32(127.0)})")
                lines.append(f"  %{op_p}_i8a = fptosi float %{op_p}_ca to i8")
                lines.append(f"  %{op_p}_i8b = fptosi float %{op_p}_cb to i8")
                lines.append(f"  %{op_p}_op0 = getelementptr inbounds i8, i8 addrspace(1)* %{op.out_buf}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_op1 = getelementptr inbounds i8, i8 addrspace(1)* %{op.out_buf}, i64 %{p}_lane2_1_64")
                lines.append(f"  store i8 %{op_p}_i8a, i8 addrspace(1)* %{op_p}_op0, align 1")
                lines.append(f"  store i8 %{op_p}_i8b, i8 addrspace(1)* %{op_p}_op1, align 1")
                if op.scale_buf is not None:
                    lines.append(f"  %{op_p}_sh = fptrunc float %{op_p}_sc to half")
                    lines.append(f"  store half %{op_p}_sh, half addrspace(1)* %{op.scale_buf}, align 2")
            elif op.atom_kind == "BF16":
                lines.append(f"  %{op_p}_ua = bitcast float {sa} to i32")
                lines.append(f"  %{op_p}_ub = bitcast float {sb} to i32")
                lines.append(f"  %{op_p}_ba = lshr i32 %{op_p}_ua, 16")
                lines.append(f"  %{op_p}_bb = lshr i32 %{op_p}_ub, 16")
                lines.append(f"  %{op_p}_ta = trunc i32 %{op_p}_ba to i16")
                lines.append(f"  %{op_p}_tb = trunc i32 %{op_p}_bb to i16")
                lines.append(f"  %{op_p}_op0 = getelementptr inbounds i16, i16 addrspace(1)* %{op.out_buf}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_op1 = getelementptr inbounds i16, i16 addrspace(1)* %{op.out_buf}, i64 %{p}_lane2_1_64")
                lines.append(f"  store i16 %{op_p}_ta, i16 addrspace(1)* %{op_p}_op0, align 2")
                lines.append(f"  store i16 %{op_p}_tb, i16 addrspace(1)* %{op_p}_op1, align 2")
            elif op.atom_kind == "FP32":
                lines.append(f"  %{op_p}_ua = bitcast float {sa} to i32")
                lines.append(f"  %{op_p}_ub = bitcast float {sb} to i32")
                lines.append(f"  %{op_p}_op0 = getelementptr inbounds i32, i32 addrspace(1)* %{op.out_buf}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_op1 = getelementptr inbounds i32, i32 addrspace(1)* %{op.out_buf}, i64 %{p}_lane2_1_64")
                lines.append(f"  store i32 %{op_p}_ua, i32 addrspace(1)* %{op_p}_op0, align 4")
                lines.append(f"  store i32 %{op_p}_ub, i32 addrspace(1)* %{op_p}_op1, align 4")
            else:
                # Packed sub-byte / nibble encode SSA (INT4, NVFP4, INT6, MXFP8, LUT16)
                lines.append(f"  %{op_p}_ra = call fast float @air.fast_rint.f32(float %{op_p}_qa)")
                lines.append(f"  %{op_p}_rb = call fast float @air.fast_rint.f32(float %{op_p}_qb)")
                lines.append(f"  %{op_p}_ia = fptosi float %{op_p}_ra to i32")
                lines.append(f"  %{op_p}_ib = fptosi float %{op_p}_rb to i32")
                if op.packing == "nibble":
                    lines.append(f"  %{op_p}_na = and i32 %{op_p}_ia, 15")
                    lines.append(f"  %{op_p}_nb = shl i32 %{op_p}_ib, 4")
                    lines.append(f"  %{op_p}_pk = or i32 %{op_p}_na, %{op_p}_nb")
                    lines.append(f"  %{op_p}_pk8 = trunc i32 %{op_p}_pk to i8")
                    lines.append(f"  %{op_p}_op = getelementptr inbounds i8, i8 addrspace(1)* %{op.out_buf}, i64 %{p}_lane64")
                    lines.append(f"  store i8 %{op_p}_pk8, i8 addrspace(1)* %{op_p}_op, align 1")
            ssa_map[op.out] = (f"%{op_p}_qa", f"%{op_p}_qb")

    if prog.direction == "decode":
        ra, rb = ssa_map[prog.result_ssa]
        lines.append(f"  %{p}_out_a = fadd fast float {ra}, 0.000000e+00")
        lines.append(f"  %{p}_out_b = fadd fast float {rb}, 0.000000e+00")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 6. Backend Emitter 4: SM120 PTX Device Micro-Sequence (ptxas -arch=sm_120)
# ---------------------------------------------------------------------------


def _ptx_f32(val: float) -> str:
    bits = struct.unpack(">I", struct.pack(">f", float(val)))[0]
    return f"0f{bits:08X}"


class _PtxRegAlloc:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {
            "u32": 0,
            "s32": 0,
            "b32": 0,
            "u64": 0,
            "b64": 0,
            "f32": 0,
            "b16": 0,
            "pred": 0,
        }
        self._prefixes = {
            "u32": "%ru",
            "s32": "%rs",
            "b32": "%rb",
            "u64": "%rd",
            "b64": "%rq",
            "f32": "%rf",
            "b16": "%rh",
            "pred": "%rp",
        }

    def alloc(self, ty: str) -> str:
        idx = self.counts[ty]
        self.counts[ty] = idx + 1
        return f"{self._prefixes[ty]}{idx}"

    def decls(self) -> list[str]:
        out: list[str] = []
        for ty, cnt in self.counts.items():
            if cnt > 0:
                out.append(f"    .reg .{ty} {self._prefixes[ty]}<{cnt}>;")
        return out


def _ptx_e2m1_decode(reg: _PtxRegAlloc, body: list[str], nib_u32: str) -> str:
    m = reg.alloc("u32")
    sh = reg.alloc("u32")
    lut = reg.alloc("u32")
    m2 = reg.alloc("u32")
    mf = reg.alloc("f32")
    pos = reg.alloc("f32")
    neg = reg.alloc("f32")
    sb = reg.alloc("u32")
    pneg = reg.alloc("pred")
    out = reg.alloc("f32")
    body.extend([
        f"    and.b32 {m}, {nib_u32}, 7;",
        f"    shl.b32 {sh}, {m}, 2;",
        f"    shr.u32 {lut}, 0xC8643210, {sh};",
        f"    and.b32 {m2}, {lut}, 15;",
        f"    cvt.rn.f32.u32 {mf}, {m2};",
        f"    mul.f32 {pos}, {mf}, {_ptx_f32(0.5)};",
        f"    neg.f32 {neg}, {pos};",
        f"    and.b32 {sb}, {nib_u32}, 8;",
        f"    setp.ne.u32 {pneg}, {sb}, 0;",
        f"    selp.f32 {out}, {neg}, {pos}, {pneg};",
    ])
    return out


def _ptx_e4m3_decode(reg: _PtxRegAlloc, body: list[str], u_u32: str) -> str:
    sb = reg.alloc("u32")
    s31 = reg.alloc("u32")
    e0 = reg.alloc("u32")
    e = reg.alloc("u32")
    m = reg.alloc("u32")
    psub = reg.alloc("pred")
    pe15 = reg.alloc("pred")
    pm7 = reg.alloc("pred")
    pnan = reg.alloc("pred")
    psign = reg.alloc("pred")
    mf = reg.alloc("f32")
    smag = reg.alloc("f32")
    sneg = reg.alloc("f32")
    subv = reg.alloc("f32")
    ep = reg.alloc("u32")
    es = reg.alloc("u32")
    ms = reg.alloc("u32")
    nb0 = reg.alloc("u32")
    nb = reg.alloc("u32")
    nb_b = reg.alloc("b32")
    normv = reg.alloc("f32")
    v0 = reg.alloc("f32")
    out = reg.alloc("f32")
    body.extend([
        f"    and.b32 {sb}, {u_u32}, 128;",
        f"    shl.b32 {s31}, {sb}, 24;",
        f"    shr.u32 {e0}, {u_u32}, 3;",
        f"    and.b32 {e}, {e0}, 15;",
        f"    and.b32 {m}, {u_u32}, 7;",
        f"    setp.eq.u32 {psub}, {e}, 0;",
        f"    setp.eq.u32 {pe15}, {e}, 15;",
        f"    setp.eq.u32 {pm7}, {m}, 7;",
        f"    and.pred {pnan}, {pe15}, {pm7};",
        f"    setp.ne.u32 {psign}, {sb}, 0;",
        f"    cvt.rn.f32.u32 {mf}, {m};",
        f"    mul.f32 {smag}, {mf}, {_ptx_f32(1.0 / 512.0)};",
        f"    neg.f32 {sneg}, {smag};",
        f"    selp.f32 {subv}, {sneg}, {smag}, {psign};",
        f"    add.u32 {ep}, {e}, 120;",
        f"    shl.b32 {es}, {ep}, 23;",
        f"    shl.b32 {ms}, {m}, 20;",
        f"    or.b32 {nb0}, {s31}, {es};",
        f"    or.b32 {nb}, {nb0}, {ms};",
        f"    mov.b32 {nb_b}, {nb};",
        f"    mov.b32 {normv}, {nb_b};",
        f"    selp.f32 {v0}, {subv}, {normv}, {psub};",
        f"    selp.f32 {out}, {_ptx_f32(0.0)}, {v0}, {pnan};",
    ])
    return out


def _ptx_e8m0_decode(reg: _PtxRegAlloc, body: list[str], e_u32: str) -> str:
    pnan = reg.alloc("pred")
    pzero = reg.alloc("pred")
    sh = reg.alloc("u32")
    b0 = reg.alloc("u32")
    b1 = reg.alloc("u32")
    bb = reg.alloc("b32")
    out = reg.alloc("f32")
    body.extend([
        f"    setp.eq.u32 {pnan}, {e_u32}, 255;",
        f"    setp.eq.u32 {pzero}, {e_u32}, 0;",
        f"    shl.b32 {sh}, {e_u32}, 23;",
        f"    selp.u32 {b0}, 0x00400000, {sh}, {pzero};",
        f"    selp.u32 {b1}, 0, {b0}, {pnan};",
        f"    mov.b32 {bb}, {b1};",
        f"    mov.b32 {out}, {bb};",
    ])
    return out


def emit_codec_ptx(
    prog: CodecMicroProgram,
    fn_name: str,
    *,
    emit_header: bool = True,
) -> str:
    """Emit a real SM120 PTX device function consuming ONLY ``CodecMicroProgram``."""
    reg = _PtxRegAlloc()
    body: list[str] = []

    params: list[str] = []
    if prog.direction == "encode":
        params.extend([".param .f32 p_in_a", ".param .f32 p_in_b"])
    for spec in prog.inputs:
        pty = ".u32" if spec.is_scalar else ".u64"
        params.append(f".param {pty} p_{spec.name}")
    if prog.direction == "encode":
        for spec in prog.outputs:
            params.append(f".param .u64 p_{spec.name}")
    params.append(".param .u32 p_lane")

    # Load parameters into registers
    r_lane = reg.alloc("u32")
    r_lane2 = reg.alloc("u32")
    r_lane2_1 = reg.alloc("u32")
    rd_lane = reg.alloc("u64")
    rd_lane2 = reg.alloc("u64")
    rd_lane2_1 = reg.alloc("u64")
    body.extend([
        f"    ld.param.u32 {r_lane}, [p_lane];",
        f"    shl.b32 {r_lane2}, {r_lane}, 1;",
        f"    or.b32 {r_lane2_1}, {r_lane2}, 1;",
        f"    cvt.u64.u32 {rd_lane}, {r_lane};",
        f"    cvt.u64.u32 {rd_lane2}, {r_lane2};",
        f"    cvt.u64.u32 {rd_lane2_1}, {r_lane2_1};",
    ])

    buf_regs: dict[str, str] = {}
    for spec in prog.inputs:
        if spec.is_scalar:
            rv = reg.alloc("u32")
            body.append(f"    ld.param.u32 {rv}, [p_{spec.name}];")
            buf_regs[spec.name] = rv
        else:
            rv = reg.alloc("u64")
            body.append(f"    ld.param.u64 {rv}, [p_{spec.name}];")
            buf_regs[spec.name] = rv
    if prog.direction == "encode":
        for spec in prog.outputs:
            rv = reg.alloc("u64")
            body.append(f"    ld.param.u64 {rv}, [p_{spec.name}];")
            buf_regs[spec.name] = rv

    ssa: dict[str, tuple[str, str]] = {}
    if prog.direction == "encode":
        fa = reg.alloc("f32")
        fb = reg.alloc("f32")
        body.append(f"    ld.param.f32 {fa}, [p_in_a];")
        body.append(f"    ld.param.f32 {fb}, [p_in_b];")
        ssa["in_pair"] = (fa, fb)

    for op in prog.ops:
        if isinstance(op, LoadBitsOp):
            va, vb = reg.alloc("u32"), reg.alloc("u32")
            if op.packing in ("zero", "rans", "mealy_rans"):
                body.extend([f"    mov.u32 {va}, 0;", f"    mov.u32 {vb}, 0;"])
            elif op.packing == "packed_b1":
                base = buf_regs[op.buf_name]
                by = reg.alloc("u32")
                by64 = reg.alloc("u64")
                addr = reg.alloc("u64")
                raw = reg.alloc("u32")
                lm = reg.alloc("u32")
                sh0 = reg.alloc("u32")
                sh1 = reg.alloc("u32")
                s0 = reg.alloc("u32")
                s1 = reg.alloc("u32")
                body.extend([
                    f"    shr.u32 {by}, {r_lane}, 2;",
                    f"    cvt.u64.u32 {by64}, {by};",
                    f"    add.u64 {addr}, {base}, {by64};",
                    f"    ld.global.u8 {raw}, [{addr}];",
                    f"    and.b32 {lm}, {r_lane}, 3;",
                    f"    shl.b32 {sh0}, {lm}, 1;",
                    f"    add.u32 {sh1}, {sh0}, 1;",
                    f"    shr.u32 {s0}, {raw}, {sh0};",
                    f"    shr.u32 {s1}, {raw}, {sh1};",
                    f"    and.b32 {va}, {s0}, 1;",
                    f"    and.b32 {vb}, {s1}, 1;",
                ])
            elif op.packing == "packed_b2":
                base = buf_regs[op.buf_name]
                by = reg.alloc("u32")
                by64 = reg.alloc("u64")
                addr = reg.alloc("u64")
                raw = reg.alloc("u32")
                lm = reg.alloc("u32")
                sh0 = reg.alloc("u32")
                sh1 = reg.alloc("u32")
                s0 = reg.alloc("u32")
                s1 = reg.alloc("u32")
                body.extend([
                    f"    shr.u32 {by}, {r_lane}, 1;",
                    f"    cvt.u64.u32 {by64}, {by};",
                    f"    add.u64 {addr}, {base}, {by64};",
                    f"    ld.global.u8 {raw}, [{addr}];",
                    f"    and.b32 {lm}, {r_lane}, 1;",
                    f"    shl.b32 {sh0}, {lm}, 2;",
                    f"    add.u32 {sh1}, {sh0}, 2;",
                    f"    shr.u32 {s0}, {raw}, {sh0};",
                    f"    shr.u32 {s1}, {raw}, {sh1};",
                    f"    and.b32 {va}, {s0}, 3;",
                    f"    and.b32 {vb}, {s1}, 3;",
                ])
            elif op.packing == "packed_b3":
                base = buf_regs[op.buf_name]
                bit = reg.alloc("u32")
                by = reg.alloc("u32")
                sh0 = reg.alloc("u32")
                sh1 = reg.alloc("u32")
                by64 = reg.alloc("u64")
                by1_64 = reg.alloc("u64")
                a0 = reg.alloc("u64")
                a1 = reg.alloc("u64")
                b0 = reg.alloc("u32")
                b1 = reg.alloc("u32")
                b1s = reg.alloc("u32")
                w = reg.alloc("u32")
                s0 = reg.alloc("u32")
                s1 = reg.alloc("u32")
                body.extend([
                    f"    mul.lo.u32 {bit}, {r_lane}, 6;",
                    f"    shr.u32 {by}, {bit}, 3;",
                    f"    and.b32 {sh0}, {bit}, 7;",
                    f"    add.u32 {sh1}, {sh0}, 3;",
                    f"    cvt.u64.u32 {by64}, {by};",
                    f"    add.u64 {by1_64}, {by64}, 1;",
                    f"    add.u64 {a0}, {base}, {by64};",
                    f"    add.u64 {a1}, {base}, {by1_64};",
                    f"    ld.global.u8 {b0}, [{a0}];",
                    f"    ld.global.u8 {b1}, [{a1}];",
                    f"    shl.b32 {b1s}, {b1}, 8;",
                    f"    or.b32 {w}, {b0}, {b1s};",
                    f"    shr.u32 {s0}, {w}, {sh0};",
                    f"    shr.u32 {s1}, {w}, {sh1};",
                    f"    and.b32 {va}, {s0}, 7;",
                    f"    and.b32 {vb}, {s1}, 7;",
                ])
            elif op.packing == "nibble":
                base = buf_regs[op.buf_name]
                addr = reg.alloc("u64")
                raw = reg.alloc("u32")
                hi = reg.alloc("u32")
                body.extend([
                    f"    add.u64 {addr}, {base}, {rd_lane};",
                    f"    ld.global.u8 {raw}, [{addr}];",
                    f"    and.b32 {va}, {raw}, 15;",
                    f"    shr.u32 {hi}, {raw}, 4;",
                    f"    and.b32 {vb}, {hi}, 15;",
                ])
            elif op.packing == "packed6_3w8l":
                base = buf_regs[op.buf_name]
                bit = reg.alloc("u32")
                w = reg.alloc("u32")
                sh = reg.alloc("u32")
                wn = reg.alloc("u32")
                w1 = reg.alloc("u32")
                pneed = reg.alloc("pred")
                off0 = reg.alloc("u64")
                off1 = reg.alloc("u64")
                addr0 = reg.alloc("u64")
                addr1 = reg.alloc("u64")
                lo = reg.alloc("u32")
                hi = reg.alloc("u32")
                lo_s = reg.alloc("u32")
                rsh = reg.alloc("u32")
                hi_s = reg.alloc("u32")
                hi_m = reg.alloc("u32")
                u12 = reg.alloc("u32")
                u12h = reg.alloc("u32")
                body.extend([
                    f"    mul.lo.u32 {bit}, {r_lane}, 12;",
                    f"    shr.u32 {w}, {bit}, 5;",
                    f"    and.b32 {sh}, {bit}, 31;",
                    f"    mul.wide.u32 {off0}, {w}, 4;",
                    f"    add.u64 {addr0}, {base}, {off0};",
                    f"    ld.global.u32 {lo}, [{addr0}];",
                    f"    setp.gt.u32 {pneed}, {sh}, 20;",
                    f"    add.u32 {wn}, {w}, 1;",
                    f"    selp.u32 {w1}, {wn}, {w}, {pneed};",
                    f"    mul.wide.u32 {off1}, {w1}, 4;",
                    f"    add.u64 {addr1}, {base}, {off1};",
                    f"    ld.global.u32 {hi}, [{addr1}];",
                    f"    shr.u32 {lo_s}, {lo}, {sh};",
                    f"    sub.u32 {rsh}, 32, {sh};",
                    f"    shl.b32 {hi_s}, {hi}, {rsh};",
                    f"    selp.u32 {hi_m}, {hi_s}, 0, {pneed};",
                    f"    or.b32 {u12}, {lo_s}, {hi_m};",
                    f"    and.b32 {u12}, {u12}, 4095;",
                    f"    and.b32 {va}, {u12}, 63;",
                    f"    shr.u32 {u12h}, {u12}, 6;",
                    f"    and.b32 {vb}, {u12h}, 63;",
                ])
            elif op.packing == "byte":
                base = buf_regs[op.buf_name]
                a0, a1 = reg.alloc("u64"), reg.alloc("u64")
                body.extend([
                    f"    add.u64 {a0}, {base}, {rd_lane2};",
                    f"    add.u64 {a1}, {base}, {rd_lane2_1};",
                    f"    ld.global.u8 {va}, [{a0}];",
                    f"    ld.global.u8 {vb}, [{a1}];",
                ])
            elif op.packing == "u16":
                base = buf_regs[op.buf_name]
                o0, o1 = reg.alloc("u64"), reg.alloc("u64")
                a0, a1 = reg.alloc("u64"), reg.alloc("u64")
                body.extend([
                    f"    mul.wide.u32 {o0}, {r_lane2}, 2;",
                    f"    mul.wide.u32 {o1}, {r_lane2_1}, 2;",
                    f"    add.u64 {a0}, {base}, {o0};",
                    f"    add.u64 {a1}, {base}, {o1};",
                    f"    ld.global.u16 {va}, [{a0}];",
                    f"    ld.global.u16 {vb}, [{a1}];",
                ])
            elif op.packing == "u32":
                base = buf_regs[op.buf_name]
                o0, o1 = reg.alloc("u64"), reg.alloc("u64")
                a0, a1 = reg.alloc("u64"), reg.alloc("u64")
                body.extend([
                    f"    mul.wide.u32 {o0}, {r_lane2}, 4;",
                    f"    mul.wide.u32 {o1}, {r_lane2_1}, 4;",
                    f"    add.u64 {a0}, {base}, {o0};",
                    f"    add.u64 {a1}, {base}, {o1};",
                    f"    ld.global.u32 {va}, [{a0}];",
                    f"    ld.global.u32 {vb}, [{a1}];",
                ])
            else:
                raise ValueError(f"Unsupported packing: {op.packing!r}")
            ssa[op.out] = (va, vb)

        elif isinstance(op, DequantAtomOp):
            sa, sb = ssa[op.src]
            if op.atom_kind == "NVFP4":
                da = _ptx_e2m1_decode(reg, body, sa)
                db = _ptx_e2m1_decode(reg, body, sb)
            elif op.atom_kind == "MXFP8":
                da = _ptx_e4m3_decode(reg, body, sa)
                db = _ptx_e4m3_decode(reg, body, sb)
            elif op.atom_kind == "INT8":
                da, db = reg.alloc("f32"), reg.alloc("f32")
                sh0, sh1 = reg.alloc("u32"), reg.alloc("u32")
                sx0, sx1 = reg.alloc("s32"), reg.alloc("s32")
                body.extend([
                    f"    shl.b32 {sh0}, {sa}, 24;",
                    f"    mov.b32 {sx0}, {sh0};",
                    f"    shr.s32 {sx0}, {sx0}, 24;",
                    f"    cvt.rn.f32.s32 {da}, {sx0};",
                    f"    shl.b32 {sh1}, {sb}, 24;",
                    f"    mov.b32 {sx1}, {sh1};",
                    f"    shr.s32 {sx1}, {sx1}, 24;",
                    f"    cvt.rn.f32.s32 {db}, {sx1};",
                ])
            elif op.atom_kind == "INT6":
                da, db = reg.alloc("f32"), reg.alloc("f32")
                m0, m1 = reg.alloc("u32"), reg.alloc("u32")
                s0, s1 = reg.alloc("s32"), reg.alloc("s32")
                body.extend([
                    f"    and.b32 {m0}, {sa}, 63;",
                    f"    mov.b32 {s0}, {m0};",
                    f"    add.s32 {s0}, {s0}, {op.bias};",
                    f"    cvt.rn.f32.s32 {da}, {s0};",
                    f"    and.b32 {m1}, {sb}, 63;",
                    f"    mov.b32 {s1}, {m1};",
                    f"    add.s32 {s1}, {s1}, {op.bias};",
                    f"    cvt.rn.f32.s32 {db}, {s1};",
                ])
            elif op.atom_kind == "INT4":
                da, db = reg.alloc("f32"), reg.alloc("f32")
                sh0, sh1 = reg.alloc("u32"), reg.alloc("u32")
                sx0, sx1 = reg.alloc("s32"), reg.alloc("s32")
                body.extend([
                    f"    shl.b32 {sh0}, {sa}, 28;",
                    f"    mov.b32 {sx0}, {sh0};",
                    f"    shr.s32 {sx0}, {sx0}, 28;",
                    f"    cvt.rn.f32.s32 {da}, {sx0};",
                    f"    shl.b32 {sh1}, {sb}, 28;",
                    f"    mov.b32 {sx1}, {sh1};",
                    f"    shr.s32 {sx1}, {sx1}, 28;",
                    f"    cvt.rn.f32.s32 {db}, {sx1};",
                ])
            elif op.atom_kind == "BF16":
                da, db = reg.alloc("f32"), reg.alloc("f32")
                b0, b1 = reg.alloc("u32"), reg.alloc("u32")
                body.extend([
                    f"    shl.b32 {b0}, {sa}, 16;",
                    f"    mov.b32 {da}, {b0};",
                    f"    shl.b32 {b1}, {sb}, 16;",
                    f"    mov.b32 {db}, {b1};",
                ])
            elif op.atom_kind == "FP16":
                da, db = reg.alloc("f32"), reg.alloc("f32")
                h0, h1 = reg.alloc("b16"), reg.alloc("b16")
                body.extend([
                    f"    cvt.u16.u32 {h0}, {sa};",
                    f"    cvt.f32.f16 {da}, {h0};",
                    f"    cvt.u16.u32 {h1}, {sb};",
                    f"    cvt.f32.f16 {db}, {h1};",
                ])
            elif op.atom_kind == "FP32":
                da, db = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    mov.b32 {da}, {sa};",
                    f"    mov.b32 {db}, {sb};",
                ])
            elif op.atom_kind == "ZERO":
                da, db = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    mov.f32 {da}, 0f00000000;",
                    f"    mov.f32 {db}, 0f00000000;",
                ])
            elif op.atom_kind == "LUT_I8":
                assert op.lut_buf is not None
                base = buf_regs[op.lut_buf]
                mask = max(1, int(op.lut_entries) - 1)
                i0, i1 = reg.alloc("u32"), reg.alloc("u32")
                o0, o1 = reg.alloc("u64"), reg.alloc("u64")
                a0, a1 = reg.alloc("u64"), reg.alloc("u64")
                v0, v1 = reg.alloc("s32"), reg.alloc("s32")
                da, db = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    and.b32 {i0}, {sa}, {mask};",
                    f"    and.b32 {i1}, {sb}, {mask};",
                    f"    cvt.u64.u32 {o0}, {i0};",
                    f"    cvt.u64.u32 {o1}, {i1};",
                    f"    add.u64 {a0}, {base}, {o0};",
                    f"    add.u64 {a1}, {base}, {o1};",
                    f"    ld.global.s8 {v0}, [{a0}];",
                    f"    ld.global.s8 {v1}, [{a1}];",
                    f"    cvt.rn.f32.s32 {da}, {v0};",
                    f"    cvt.rn.f32.s32 {db}, {v1};",
                ])
            elif op.atom_kind in ("LATTICE_E8_I8", "LATTICE_D4_I8"):
                assert op.coset_buf is not None
                c_sh = 2 if op.atom_kind == "LATTICE_E8_I8" else 1
                helper = "mg_wcodec_lattice_e8_unpack_i8" if op.atom_kind == "LATTICE_E8_I8" else "mg_wcodec_lattice_d4_unpack_i8"
                cbase = buf_regs[op.coset_buf]
                ci = reg.alloc("u32")
                ci64 = reg.alloc("u64")
                caddr = reg.alloc("u64")
                cb_u = reg.alloc("u32")
                cb_s = reg.alloc("s32")
                ia, ib = reg.alloc("s32"), reg.alloc("s32")
                da, db = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    // Metal 4 parity helper: {helper}",
                    f"    shr.u32 {ci}, {r_lane}, {c_sh};",
                    f"    cvt.u64.u32 {ci64}, {ci};",
                    f"    add.u64 {caddr}, {cbase}, {ci64};",
                    f"    ld.global.u8 {cb_u}, [{caddr}];",
                    f"    and.b32 {cb_u}, {cb_u}, 1;",
                    f"    mov.b32 {cb_s}, {cb_u};",
                    f"    cvt.rni.s32.f32 {ia}, {sa};",
                    f"    cvt.rni.s32.f32 {ib}, {sb};",
                    f"    shl.b32 {ia}, {ia}, 1;",
                    f"    shl.b32 {ib}, {ib}, 1;",
                    f"    add.s32 {ia}, {ia}, {cb_s};",
                    f"    add.s32 {ib}, {ib}, {cb_s};",
                    f"    min.s32 {ia}, {ia}, 127;",
                    f"    max.s32 {ia}, {ia}, -127;",
                    f"    min.s32 {ib}, {ib}, 127;",
                    f"    max.s32 {ib}, {ib}, -127;",
                    f"    cvt.rn.f32.s32 {da}, {ia};",
                    f"    cvt.rn.f32.s32 {db}, {ib};",
                ])
            elif op.atom_kind in ("MEALY_RANS_I8", "RANS_I8"):
                assert op.rans_words_buf is not None and op.rans_lut_buf is not None
                assert op.rans_state_buf is not None and op.rans_count_buf is not None
                is_mealy = op.atom_kind == "MEALY_RANS_I8"
                helper = "mg_wcodec_mealy_rans_decode_i8" if is_mealy else "mg_wcodec_rans_decode_i8"
                wbase = buf_regs[op.rans_words_buf]
                lbase = buf_regs[op.rans_lut_buf]
                sbase = buf_regs[op.rans_state_buf]
                cbase = buf_regs[op.rans_count_buf]
                off4 = reg.alloc("u64")
                off2 = reg.alloc("u64")
                saddr = reg.alloc("u64")
                caddr = reg.alloc("u64")
                st = reg.alloc("u32")
                ptr = reg.alloc("u32")
                sl0 = reg.alloc("u32")
                lo0 = reg.alloc("u64")
                la0 = reg.alloc("u64")
                pk0 = reg.alloc("u32")
                q0_sh = reg.alloc("u32")
                q0 = reg.alloc("s32")
                f0 = reg.alloc("u32")
                b0 = reg.alloc("u32")
                st_hi = reg.alloc("u32")
                st_m = reg.alloc("u32")
                st_n = reg.alloc("u32")
                prn = reg.alloc("pred")
                pm0 = reg.alloc("u32")
                pi0 = reg.alloc("u32")
                ws0 = reg.alloc("u32")
                wi0 = reg.alloc("u32")
                wo0 = reg.alloc("u64")
                wa0 = reg.alloc("u64")
                w0 = reg.alloc("u32")
                st_sh = reg.alloc("u32")
                st_rn = reg.alloc("u32")
                st1 = reg.alloc("u32")
                sl1 = reg.alloc("u32")
                lo1 = reg.alloc("u64")
                la1 = reg.alloc("u64")
                pk1 = reg.alloc("u32")
                q1_sh = reg.alloc("u32")
                q1 = reg.alloc("s32")
                da, db = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    // Metal 4 parity helper: {helper}",
                    f"    mul.wide.u32 {off4}, {r_lane}, 4;",
                    f"    mul.wide.u32 {off2}, {r_lane}, 2;",
                    f"    add.u64 {saddr}, {sbase}, {off4};",
                    f"    add.u64 {caddr}, {cbase}, {off2};",
                    f"    ld.global.u32 {st}, [{saddr}];",
                    f"    ld.global.u16 {ptr}, [{caddr}];",
                    f"    and.b32 {sl0}, {st}, 1023;",
                    f"    mul.wide.u32 {lo0}, {sl0}, 4;",
                    f"    add.u64 {la0}, {lbase}, {lo0};",
                    f"    ld.global.u32 {pk0}, [{la0}];",
                    f"    shl.b32 {q0_sh}, {pk0}, 24;",
                    f"    mov.b32 {q0}, {q0_sh};",
                    f"    shr.s32 {q0}, {q0}, 24;",
                    f"    shr.u32 {f0}, {pk0}, 8;",
                    f"    and.b32 {f0}, {f0}, 4095;",
                    f"    shr.u32 {b0}, {pk0}, 20;",
                    f"    shr.u32 {st_hi}, {st}, 10;",
                    f"    mul.lo.u32 {st_m}, {f0}, {st_hi};",
                    f"    add.u32 {st_n}, {st_m}, {b0};",
                    f"    setp.lt.u32 {prn}, {st_n}, 65536;",
                    f"    sub.u32 {pm0}, {ptr}, 1;",
                    f"    selp.u32 {pi0}, {pm0}, 0, {prn};",
                    f"    shl.b32 {ws0}, {pi0}, 5;",
                    f"    add.u32 {wi0}, {ws0}, {r_lane};",
                    f"    mul.wide.u32 {wo0}, {wi0}, 2;",
                    f"    add.u64 {wa0}, {wbase}, {wo0};",
                    f"    ld.global.u16 {w0}, [{wa0}];",
                    f"    shl.b32 {st_sh}, {st_n}, 16;",
                    f"    or.b32 {st_rn}, {st_sh}, {w0};",
                    f"    selp.u32 {st1}, {st_rn}, {st_n}, {prn};",
                    f"    and.b32 {sl1}, {st1}, 1023;",
                ])
                if is_mealy:
                    q0a = reg.alloc("s32")
                    phi = reg.alloc("pred")
                    ctx1 = reg.alloc("u32")
                    body.extend([
                        f"    abs.s32 {q0a}, {q0};",
                        f"    setp.gt.s32 {phi}, {q0a}, 1;",
                        f"    selp.u32 {ctx1}, 1024, 0, {phi};",
                        f"    add.u32 {sl1}, {sl1}, {ctx1};",
                    ])
                body.extend([
                    f"    mul.wide.u32 {lo1}, {sl1}, 4;",
                    f"    add.u64 {la1}, {lbase}, {lo1};",
                    f"    ld.global.u32 {pk1}, [{la1}];",
                    f"    shl.b32 {q1_sh}, {pk1}, 24;",
                    f"    mov.b32 {q1}, {q1_sh};",
                    f"    shr.s32 {q1}, {q1}, 24;",
                    f"    cvt.rn.f32.s32 {da}, {q0};",
                ])
                if is_mealy:
                    alpha_q4 = (0, 4, 8, 10, 12, 14, 15, 16)[op.mealy_alpha_idx & 7]
                    pm = reg.alloc("s32")
                    pr = reg.alloc("s32")
                    r1 = reg.alloc("s32")
                    body.extend([
                        f"    mul.lo.s32 {pm}, {q0}, {alpha_q4};",
                        f"    shr.s32 {pr}, {pm}, 4;",
                        f"    add.s32 {r1}, {pr}, {q1};",
                        f"    min.s32 {r1}, {r1}, 127;",
                        f"    max.s32 {r1}, {r1}, -127;",
                        f"    cvt.rn.f32.s32 {db}, {r1};",
                    ])
                else:
                    body.append(f"    cvt.rn.f32.s32 {db}, {q1};")
            elif op.atom_kind == "LUT16":
                assert op.lut_buf is not None
                base = buf_regs[op.lut_buf]
                mask = max(1, int(op.lut_entries) - 1)
                i0, i1 = reg.alloc("u32"), reg.alloc("u32")
                o0, o1 = reg.alloc("u64"), reg.alloc("u64")
                a0, a1 = reg.alloc("u64"), reg.alloc("u64")
                da, db = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    and.b32 {i0}, {sa}, {mask};",
                    f"    and.b32 {i1}, {sb}, {mask};",
                    f"    mul.wide.u32 {o0}, {i0}, 4;",
                    f"    mul.wide.u32 {o1}, {i1}, 4;",
                    f"    add.u64 {a0}, {base}, {o0};",
                    f"    add.u64 {a1}, {base}, {o1};",
                    f"    ld.global.f32 {da}, [{a0}];",
                    f"    ld.global.f32 {db}, [{a1}];",
                ])
            else:
                raise ValueError(f"Unsupported atom_kind: {op.atom_kind!r}")
            ssa[op.out] = (da, db)

        elif isinstance(op, ScaleApplyOp):
            sa, sb = ssa[op.src]
            da, db = reg.alloc("f32"), reg.alloc("f32")
            if op.scale_fmt == "none":
                sc = reg.alloc("f32")
                body.append(f"    mov.f32 {sc}, {_ptx_f32(1.0)};")
            else:
                assert op.scale_buf is not None
                sbase = buf_regs[op.scale_buf]
                if op.block_size >= 64:
                    saddr = sbase
                else:
                    shift = (op.block_size // 2).bit_length() - 1
                    elem_bytes = 1 if op.scale_fmt in ("e4m3", "e8m0") else (2 if op.scale_fmt == "fp16" else 4)
                    si = reg.alloc("u32")
                    soff = reg.alloc("u64")
                    saddr = reg.alloc("u64")
                    body.extend([
                        f"    shr.u32 {si}, {r_lane}, {shift};",
                        f"    mul.wide.u32 {soff}, {si}, {elem_bytes};",
                        f"    add.u64 {saddr}, {sbase}, {soff};",
                    ])
                if op.scale_fmt == "e4m3":
                    su = reg.alloc("u32")
                    body.append(f"    ld.global.u8 {su}, [{saddr}];")
                    sc = _ptx_e4m3_decode(reg, body, su)
                elif op.scale_fmt == "e8m0":
                    su = reg.alloc("u32")
                    body.append(f"    ld.global.u8 {su}, [{saddr}];")
                    sc = _ptx_e8m0_decode(reg, body, su)
                elif op.scale_fmt == "fp16":
                    sh = reg.alloc("b16")
                    sc = reg.alloc("f32")
                    body.extend([
                        f"    ld.global.b16 {sh}, [{saddr}];",
                        f"    cvt.f32.f16 {sc}, {sh};",
                    ])
                elif op.scale_fmt == "fp32":
                    sc = reg.alloc("f32")
                    body.append(f"    ld.global.f32 {sc}, [{saddr}];")
                else:
                    raise ValueError(f"Unsupported scale_fmt: {op.scale_fmt!r}")

            if op.row_scale_buf is not None and op.global_scale_mode != "none":
                gbase = buf_regs[op.row_scale_buf]
                gs = reg.alloc("f32")
                sc2 = reg.alloc("f32")
                body.extend([
                    f"    ld.global.f32 {gs}, [{gbase}];",
                    f"    mul.f32 {sc2}, {sc}, {gs};",
                ])
                sc = sc2

            body.extend([
                f"    mul.f32 {da}, {sa}, {sc};",
                f"    mul.f32 {db}, {sb}, {sc};",
            ])
            ssa[op.out] = (da, db)

        elif isinstance(op, DiagonalGaugeOp):
            sa, sb = ssa[op.src]
            da, db = reg.alloc("f32"), reg.alloc("f32")
            dbase = buf_regs[op.diag_buf]
            o0, o1 = reg.alloc("u64"), reg.alloc("u64")
            a0, a1 = reg.alloc("u64"), reg.alloc("u64")
            d0, d1 = reg.alloc("f32"), reg.alloc("f32")
            body.extend([
                f"    mul.wide.u32 {o0}, {r_lane2}, 4;",
                f"    mul.wide.u32 {o1}, {r_lane2_1}, 4;",
                f"    add.u64 {a0}, {dbase}, {o0};",
                f"    add.u64 {a1}, {dbase}, {o1};",
                f"    ld.global.f32 {d0}, [{a0}];",
                f"    ld.global.f32 {d1}, [{a1}];",
            ])
            if op.inverse:
                pnz0, pnz1 = reg.alloc("pred"), reg.alloc("pred")
                q0, q1 = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    setp.ne.f32 {pnz0}, {d0}, {_ptx_f32(0.0)};",
                    f"    setp.ne.f32 {pnz1}, {d1}, {_ptx_f32(0.0)};",
                    f"    div.rn.f32 {q0}, {sa}, {d0};",
                    f"    div.rn.f32 {q1}, {sb}, {d1};",
                    f"    selp.f32 {da}, {q0}, {_ptx_f32(0.0)}, {pnz0};",
                    f"    selp.f32 {db}, {q1}, {_ptx_f32(0.0)}, {pnz1};",
                ])
            else:
                body.extend([
                    f"    mul.f32 {da}, {sa}, {d0};",
                    f"    mul.f32 {db}, {sb}, {d1};",
                ])
            ssa[op.out] = (da, db)

        elif isinstance(op, OrthoTransformOp):
            ca, cb = ssa[op.src]
            if op.kind in ("fwht64", "ifwht64", "rad_fwht64", "rad_ifwht64"):
                rs0 = rs1 = ""
                if op.kind in ("rad_fwht64", "rad_ifwht64"):
                    mask_u64 = op.rad_sign_mask & _MASK64
                    rmask = reg.alloc("b64")
                    sh0, sh1 = reg.alloc("b64"), reg.alloc("b64")
                    b0, b1 = reg.alloc("b64"), reg.alloc("b64")
                    p0, p1 = reg.alloc("pred"), reg.alloc("pred")
                    rs0, rs1 = reg.alloc("f32"), reg.alloc("f32")
                    body.extend([
                        f"    mov.b64 {rmask}, 0x{mask_u64:016X};",
                        f"    shr.b64 {sh0}, {rmask}, {r_lane2};",
                        f"    and.b64 {b0}, {sh0}, 1;",
                        f"    setp.ne.u64 {p0}, {b0}, 0;",
                        f"    selp.f32 {rs0}, {_ptx_f32(1.0)}, {_ptx_f32(-1.0)}, {p0};",
                        f"    shr.b64 {sh1}, {rmask}, {r_lane2_1};",
                        f"    and.b64 {b1}, {sh1}, 1;",
                        f"    setp.ne.u64 {p1}, {b1}, 0;",
                        f"    selp.f32 {rs1}, {_ptx_f32(1.0)}, {_ptx_f32(-1.0)}, {p1};",
                    ])
                    if op.apply_pre_sign:
                        na, nb = reg.alloc("f32"), reg.alloc("f32")
                        body.extend([
                            f"    mul.f32 {na}, {ca}, {rs0};",
                            f"    mul.f32 {nb}, {cb}, {rs1};",
                        ])
                        ca, cb = na, nb

                s0a, s0b = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    add.f32 {s0a}, {ca}, {cb};",
                    f"    sub.f32 {s0b}, {ca}, {cb};",
                ])
                ca, cb = s0a, s0b
                for m in (1, 2, 4, 8, 16):
                    ba, bb = reg.alloc("b32"), reg.alloc("b32")
                    oba, obb = reg.alloc("b32"), reg.alloc("b32")
                    oa, ob = reg.alloc("f32"), reg.alloc("f32")
                    bm = reg.alloc("u32")
                    phi = reg.alloc("pred")
                    pa, ma = reg.alloc("f32"), reg.alloc("f32")
                    pb, mb = reg.alloc("f32"), reg.alloc("f32")
                    na, nb = reg.alloc("f32"), reg.alloc("f32")
                    body.extend([
                        f"    mov.b32 {ba}, {ca};",
                        f"    mov.b32 {bb}, {cb};",
                        f"    shfl.sync.bfly.b32 {oba}, {ba}, {m}, 31, 0xffffffff;",
                        f"    shfl.sync.bfly.b32 {obb}, {bb}, {m}, 31, 0xffffffff;",
                        f"    mov.b32 {oa}, {oba};",
                        f"    mov.b32 {ob}, {obb};",
                        f"    and.b32 {bm}, {r_lane}, {m};",
                        f"    setp.ne.u32 {phi}, {bm}, 0;",
                        f"    add.f32 {pa}, {ca}, {oa};",
                        f"    sub.f32 {ma}, {oa}, {ca};",
                        f"    selp.f32 {na}, {ma}, {pa}, {phi};",
                        f"    add.f32 {pb}, {cb}, {ob};",
                        f"    sub.f32 {mb}, {ob}, {cb};",
                        f"    selp.f32 {nb}, {mb}, {pb}, {phi};",
                    ])
                    ca, cb = na, nb
                za, zb = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    mul.f32 {za}, {ca}, {_ptx_f32(0.125)};",
                    f"    mul.f32 {zb}, {cb}, {_ptx_f32(0.125)};",
                ])
                ca, cb = za, zb
                if op.apply_post_sign and op.kind in ("rad_fwht64", "rad_ifwht64"):
                    fa, fb = reg.alloc("f32"), reg.alloc("f32")
                    body.extend([
                        f"    mul.f32 {fa}, {ca}, {rs0};",
                        f"    mul.f32 {fb}, {cb}, {rs1};",
                    ])
                    ca, cb = fa, fb
            ssa[op.out] = (ca, cb)

        elif isinstance(op, CombineStrataOp):
            if op.op == "select":
                assert op.selector is not None and len(op.sources) == 2
                (s0a, s0b), (s1a, s1b) = ssa[op.sources[0]], ssa[op.sources[1]]
                psel = reg.alloc("pred")
                da, db = reg.alloc("f32"), reg.alloc("f32")
                body.extend([
                    f"    setp.ne.u32 {psel}, {buf_regs[op.selector]}, 0;",
                    f"    selp.f32 {da}, {s0a}, {s1a}, {psel};",
                    f"    selp.f32 {db}, {s0b}, {s1b}, {psel};",
                ])
                ssa[op.out] = (da, db)
            elif op.op == "fma":
                assert len(op.sources) == 2
                (s0a, s0b), (s1a, s1b) = ssa[op.sources[0]], ssa[op.sources[1]]
                da, db = reg.alloc("f32"), reg.alloc("f32")
                if op.residual_scale_buf is not None:
                    rs = reg.alloc("f32")
                    body.extend([
                        f"    ld.global.f32 {rs}, [{buf_regs[op.residual_scale_buf]}];",
                        f"    fma.rn.f32 {da}, {rs}, {s1a}, {s0a};",
                        f"    fma.rn.f32 {db}, {rs}, {s1b}, {s0b};",
                    ])
                else:
                    body.extend([f"    add.f32 {da}, {s0a}, {s1a};", f"    add.f32 {db}, {s0b}, {s1b};"])
                ssa[op.out] = (da, db)
            elif op.op == "add":
                if op.sparse_idx_buf is not None and op.sparse_val_buf is not None and op.sparse_k > 0:
                    acc_a, acc_b = ssa[op.sources[0]]
                    ib_base = buf_regs[op.sparse_idx_buf]
                    vb_base = buf_regs[op.sparse_val_buf]
                    body.append(f"    // Metal 4 FC_SPARSE_OUTLIER={op.sparse_k} parity: mg_wcodec_sparse_outlier_dot_i8")
                    for sp_idx in range(op.sparse_k):
                        ia = reg.alloc("u64")
                        va_p = reg.alloc("u64")
                        ix = reg.alloc("u32")
                        vs = reg.alloc("s32")
                        vf = reg.alloc("f32")
                        pm0, pm1 = reg.alloc("pred"), reg.alloc("pred")
                        d0, d1 = reg.alloc("f32"), reg.alloc("f32")
                        ta, tb = reg.alloc("f32"), reg.alloc("f32")
                        body.extend([
                            f"    add.u64 {ia}, {ib_base}, {sp_idx};",
                            f"    add.u64 {va_p}, {vb_base}, {sp_idx};",
                            f"    ld.global.u8 {ix}, [{ia}];",
                            f"    and.b32 {ix}, {ix}, 63;",
                            f"    ld.global.s8 {vs}, [{va_p}];",
                            f"    cvt.rn.f32.s32 {vf}, {vs};",
                            f"    setp.eq.u32 {pm0}, {ix}, {r_lane2};",
                            f"    setp.eq.u32 {pm1}, {ix}, {r_lane2_1};",
                            f"    selp.f32 {d0}, {vf}, {_ptx_f32(0.0)}, {pm0};",
                            f"    selp.f32 {d1}, {vf}, {_ptx_f32(0.0)}, {pm1};",
                            f"    add.f32 {ta}, {acc_a}, {d0};",
                            f"    add.f32 {tb}, {acc_b}, {d1};",
                        ])
                        acc_a, acc_b = ta, tb
                    ssa[op.out] = (acc_a, acc_b)
                else:
                    if op.kind == "dual_rvq":
                        body.append("    // Metal 4 RVQ2 parity: mg_wcodec_stream_lut_rvq2_i8_nax_64 / mg_wcodec_dual_rvq_unpack_i8")
                    pairs: list[tuple[str, str]] = []
                    if op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                        for src_name, (r_lo, r_hi) in zip(op.sources, op.stratum_ranges):
                            sa, sb = ssa[src_name]
                            pge0, plt0, pin0 = reg.alloc("pred"), reg.alloc("pred"), reg.alloc("pred")
                            pge1, plt1, pin1 = reg.alloc("pred"), reg.alloc("pred"), reg.alloc("pred")
                            m0, m1 = reg.alloc("f32"), reg.alloc("f32")
                            body.extend([
                                f"    setp.ge.u32 {pge0}, {r_lane2}, {r_lo};",
                                f"    setp.lt.u32 {plt0}, {r_lane2}, {r_hi};",
                                f"    and.pred {pin0}, {pge0}, {plt0};",
                                f"    selp.f32 {m0}, {sa}, {_ptx_f32(0.0)}, {pin0};",
                                f"    setp.ge.u32 {pge1}, {r_lane2_1}, {r_lo};",
                                f"    setp.lt.u32 {plt1}, {r_lane2_1}, {r_hi};",
                                f"    and.pred {pin1}, {pge1}, {plt1};",
                                f"    selp.f32 {m1}, {sb}, {_ptx_f32(0.0)}, {pin1};",
                            ])
                            pairs.append((m0, m1))
                    else:
                        pairs = [ssa[s] for s in op.sources]
                    acc_a, acc_b = pairs[0]
                    for na, nb in pairs[1:]:
                        ta, tb = reg.alloc("f32"), reg.alloc("f32")
                        body.extend([
                            f"    add.f32 {ta}, {acc_a}, {na};",
                            f"    add.f32 {tb}, {acc_b}, {nb};",
                        ])
                        acc_a, acc_b = ta, tb
                    ssa[op.out] = (acc_a, acc_b)
            else:
                raise ValueError(f"Unsupported CombineStrataOp op: {op.op!r}")

        elif isinstance(op, QuantEncodeOp):
            sa, sb = ssa[op.src]
            aba, abb, am = reg.alloc("f32"), reg.alloc("f32"), reg.alloc("f32")
            body.extend([
                f"    abs.f32 {aba}, {sa};",
                f"    abs.f32 {abb}, {sb};",
                f"    max.f32 {am}, {aba}, {abb};",
            ])
            for m in (1, 2, 4, 8, 16):
                bm, om_b, om = reg.alloc("b32"), reg.alloc("b32"), reg.alloc("f32")
                body.extend([
                    f"    mov.b32 {bm}, {am};",
                    f"    shfl.sync.bfly.b32 {om_b}, {bm}, {m}, 31, 0xffffffff;",
                    f"    mov.b32 {om}, {om_b};",
                    f"    max.f32 {am}, {am}, {om};",
                ])
            qmax = 127.0 if op.atom_kind == "INT8" else (31.0 if op.atom_kind == "INT6" else (7.0 if op.atom_kind == "INT4" else 6.0))
            sc = reg.alloc("f32")
            ppos = reg.alloc("pred")
            inv0, inv = reg.alloc("f32"), reg.alloc("f32")
            qa, qb = reg.alloc("f32"), reg.alloc("f32")
            body.extend([
                f"    mul.f32 {sc}, {am}, {_ptx_f32(1.0 / qmax)};",
                f"    setp.gt.f32 {ppos}, {sc}, {_ptx_f32(0.0)};",
                f"    div.rn.f32 {inv0}, {_ptx_f32(1.0)}, {sc};",
                f"    selp.f32 {inv}, {inv0}, {_ptx_f32(0.0)}, {ppos};",
                f"    mul.f32 {qa}, {sa}, {inv};",
                f"    mul.f32 {qb}, {sb}, {inv};",
            ])
            obase = buf_regs[op.out_buf]
            if op.atom_kind == "INT8":
                ia, ib = reg.alloc("s32"), reg.alloc("s32")
                ua, ub = reg.alloc("u32"), reg.alloc("u32")
                a0, a1 = reg.alloc("u64"), reg.alloc("u64")
                body.extend([
                    f"    cvt.rni.s32.f32 {ia}, {qa};",
                    f"    min.s32 {ia}, {ia}, 127;",
                    f"    max.s32 {ia}, {ia}, -127;",
                    f"    cvt.rni.s32.f32 {ib}, {qb};",
                    f"    min.s32 {ib}, {ib}, 127;",
                    f"    max.s32 {ib}, {ib}, -127;",
                    f"    mov.b32 {ua}, {ia};",
                    f"    mov.b32 {ub}, {ib};",
                    f"    add.u64 {a0}, {obase}, {rd_lane2};",
                    f"    add.u64 {a1}, {obase}, {rd_lane2_1};",
                    f"    st.global.u8 [{a0}], {ua};",
                    f"    st.global.u8 [{a1}], {ub};",
                ])
                if op.scale_buf is not None:
                    pl0 = reg.alloc("pred")
                    sh = reg.alloc("b16")
                    body.extend([
                        f"    setp.eq.u32 {pl0}, {r_lane}, 0;",
                        f"    cvt.rn.f16.f32 {sh}, {sc};",
                        f"    @{pl0} st.global.b16 [{buf_regs[op.scale_buf]}], {sh};",
                    ])
            elif op.packing == "nibble":
                ia, ib = reg.alloc("s32"), reg.alloc("s32")
                ua, ub, pk = reg.alloc("u32"), reg.alloc("u32"), reg.alloc("u32")
                a0 = reg.alloc("u64")
                body.extend([
                    f"    cvt.rni.s32.f32 {ia}, {qa};",
                    f"    cvt.rni.s32.f32 {ib}, {qb};",
                    f"    mov.b32 {ua}, {ia};",
                    f"    mov.b32 {ub}, {ib};",
                    f"    and.b32 {ua}, {ua}, 15;",
                    f"    shl.b32 {ub}, {ub}, 4;",
                    f"    or.b32 {pk}, {ua}, {ub};",
                    f"    add.u64 {a0}, {obase}, {rd_lane};",
                    f"    st.global.u8 [{a0}], {pk};",
                ])
            elif op.atom_kind == "BF16":
                ua, ub = reg.alloc("u32"), reg.alloc("u32")
                o0, o1 = reg.alloc("u64"), reg.alloc("u64")
                a0, a1 = reg.alloc("u64"), reg.alloc("u64")
                body.extend([
                    f"    mov.b32 {ua}, {sa};",
                    f"    mov.b32 {ub}, {sb};",
                    f"    shr.u32 {ua}, {ua}, 16;",
                    f"    shr.u32 {ub}, {ub}, 16;",
                    f"    mul.wide.u32 {o0}, {r_lane2}, 2;",
                    f"    mul.wide.u32 {o1}, {r_lane2_1}, 2;",
                    f"    add.u64 {a0}, {obase}, {o0};",
                    f"    add.u64 {a1}, {obase}, {o1};",
                    f"    st.global.u16 [{a0}], {ua};",
                    f"    st.global.u16 [{a1}], {ub};",
                ])
            elif op.atom_kind == "FP32":
                ua, ub = reg.alloc("u32"), reg.alloc("u32")
                o0, o1 = reg.alloc("u64"), reg.alloc("u64")
                a0, a1 = reg.alloc("u64"), reg.alloc("u64")
                body.extend([
                    f"    mov.b32 {ua}, {sa};",
                    f"    mov.b32 {ub}, {sb};",
                    f"    mul.wide.u32 {o0}, {r_lane2}, 4;",
                    f"    mul.wide.u32 {o1}, {r_lane2_1}, 4;",
                    f"    add.u64 {a0}, {obase}, {o0};",
                    f"    add.u64 {a1}, {obase}, {o1};",
                    f"    st.global.u32 [{a0}], {ua};",
                    f"    st.global.u32 [{a1}], {ub};",
                ])
            ssa[op.out] = (qa, qb)

    if prog.direction == "decode":
        ra, rb = ssa[prog.result_ssa]
        ba, bb = reg.alloc("b32"), reg.alloc("b32")
        rpair = reg.alloc("b64")
        body.extend([
            f"    mov.b32 {ba}, {ra};",
            f"    mov.b32 {bb}, {rb};",
            f"    mov.b64 {rpair}, {{{ba}, {bb}}};",
            f"    st.param.b64 [out_pair], {rpair};",
        ])
    body.append("    ret;")

    out_lines: list[str] = []
    if emit_header:
        out_lines.extend([
            ".version 8.7",
            ".target sm_120",
            ".address_size 64",
            "",
        ])
    if prog.direction == "decode":
        sig_head = f".visible .func (.param .b64 out_pair) {fn_name}("
    else:
        sig_head = f".visible .func {fn_name}("
    out_lines.append(sig_head)
    out_lines.append("    " + ",\n    ".join(params))
    out_lines.append(")")
    out_lines.append("{")
    out_lines.extend(reg.decls())
    out_lines.extend(body)
    out_lines.append("}")
    return "\n".join(out_lines) + "\n"


def emit_codec_msl_i8(prog: CodecMicroProgram, fn_name: str) -> str:
    """Emit a direct INT8-codomain Metal 4 MSL streaming decoder (for INT8@INT8 NAX).

    Decodes any bit-width ``StreamLutCode(b in {1,2,3,4,6}, codomain='int8')``,
    multi-stage RVQ (``mg_wcodec_dual_rvq_unpack_i8``), E8/D4 lattice coset
    (``mg_wcodec_lattice_e8_unpack_i8`` / ``mg_wcodec_lattice_d4_unpack_i8``),
    Mealy-rANS / rANS (``mg_wcodec_mealy_rans_decode_i8`` / ``mg_wcodec_rans_decode_i8``),
    ``SparseOutlierSplit(ATOM_INT8, StreamLutCode)`` (``FC_SPARSE_OUTLIER`` /
    ``mg_wcodec_sparse_outlier_dot_i8``), ``INT4``, ``INT6``, ``INT8``, or ``ZERO``
    directly into ``(char out_a, char out_b)`` with zero FP32 round-trip.
    """
    if prog.direction != "decode":
        raise ValueError("emit_codec_msl_i8 requires direction='decode'")
    params: list[str] = []
    for spec in prog.inputs:
        if spec.role == "lut" and spec.dtype == "i8":
            params.append(f"threadgroup const char* {spec.name}")
        elif spec.role == "rans_lut":
            params.append(f"threadgroup const uint* {spec.name}")
        elif spec.role in (
            "payload",
            "lut",
            "coset",
            "rans_state",
            "rans_count",
            "sparse_idx",
            "sparse_val",
            "selector",
        ):
            params.append(f"{_msl_param_type(spec)} {spec.name}")
    params.extend(["uint lane", "thread char& out_a", "thread char& out_b"])

    deq_by_out: dict[str, DequantAtomOp] = {
        op.out: op for op in prog.ops if isinstance(op, DequantAtomOp)
    }
    fused_rvq2_deqs: set[str] = set()
    fused_rvq2_ops: dict[str, tuple[DequantAtomOp, DequantAtomOp]] = {}
    for op in prog.ops:
        if isinstance(op, CombineStrataOp) and op.kind == "dual_rvq" and len(op.sources) == 2:
            d0 = deq_by_out.get(op.sources[0])
            d1 = deq_by_out.get(op.sources[1])
            if (
                d0 is not None
                and d1 is not None
                and d0.atom_kind == "LUT_I8"
                and d1.atom_kind == "LUT_I8"
                and d0.lut_buf is not None
                and d1.lut_buf is not None
                and d0.lut_entries == d1.lut_entries
            ):
                fused_rvq2_deqs.add(d0.out)
                fused_rvq2_deqs.add(d1.out)
                fused_rvq2_ops[op.out] = (d0, d1)

    lines: list[str] = []
    if prog.metal4_kernel or prog.metal4_helpers:
        helpers_s = ", ".join(prog.metal4_helpers) if prog.metal4_helpers else "none"
        lines.append(
            f"// Metal 4 INT8-codomain dispatch: kernel={prog.metal4_kernel or 'generic'} "
            f"FC_LUT_BITS={prog.fc_lut_bits} FC_SPARSE_OUTLIER={prog.fc_sparse_outlier} "
            f"helpers=[{helpers_s}]"
        )
    lines.extend([
        f"inline void {fn_name}(",
        "    " + ",\n    ".join(params) + ") {",
    ])

    ssa_map: dict[str, tuple[str, str]] = {}
    for op in prog.ops:
        if isinstance(op, LoadBitsOp):
            va, vb = f"{op.out}_a", f"{op.out}_b"
            if op.packing in ("rans", "mealy_rans"):
                ssa_map[op.out] = ("0u", "0u")
                continue
            elif op.packing == "zero":
                lines.append(f"    const uint {va} = 0u;")
                lines.append(f"    const uint {vb} = 0u;")
            elif op.packing == "packed_b1":
                lines.append(f"    const uchar {op.out}_raw = {op.buf_name}[lane >> 2u];")
                lines.append(f"    const uint {op.out}_sh = (lane & 3u) * 2u;")
                lines.append(f"    const uint {va} = uint(({op.out}_raw >> {op.out}_sh) & 1u);")
                lines.append(f"    const uint {vb} = uint(({op.out}_raw >> ({op.out}_sh + 1u)) & 1u);")
            elif op.packing == "packed_b2":
                lines.append(f"    const uchar {op.out}_raw = {op.buf_name}[lane >> 1u];")
                lines.append(f"    const uint {op.out}_sh = (lane & 1u) * 4u;")
                lines.append(f"    const uint {va} = uint(({op.out}_raw >> {op.out}_sh) & 3u);")
                lines.append(f"    const uint {vb} = uint(({op.out}_raw >> ({op.out}_sh + 2u)) & 3u);")
            elif op.packing == "packed_b3":
                lines.append(f"    const uint {op.out}_bit = lane * 6u;")
                lines.append(f"    const uint {op.out}_by = {op.out}_bit >> 3u;")
                lines.append(f"    const uint {op.out}_sh = {op.out}_bit & 7u;")
                lines.append(f"    const uint {op.out}_w = uint({op.buf_name}[{op.out}_by]) | (uint({op.buf_name}[{op.out}_by + 1u]) << 8u);")
                lines.append(f"    const uint {va} = ({op.out}_w >> {op.out}_sh) & 7u;")
                lines.append(f"    const uint {vb} = ({op.out}_w >> ({op.out}_sh + 3u)) & 7u;")
            elif op.packing == "nibble":
                lines.append(f"    const uchar {op.out}_raw = {op.buf_name}[lane];")
                lines.append(f"    const uint {va} = uint({op.out}_raw & 0xFu);")
                lines.append(f"    const uint {vb} = uint(({op.out}_raw >> 4u) & 0xFu);")
            elif op.packing == "packed6_3w8l":
                lines.append(f"    const uint {op.out}_bit = lane * 12u;")
                lines.append(f"    const uint {op.out}_word = {op.out}_bit >> 5u;")
                lines.append(f"    const uint {op.out}_sh = {op.out}_bit & 31u;")
                lines.append(f"    const uint {op.out}_lo = {op.buf_name}[{op.out}_word];")
                lines.append(f"    const uint {op.out}_hi = ({op.out}_sh > 20u) ? {op.buf_name}[{op.out}_word + 1u] : 0u;")
                lines.append(f"    const uint {op.out}_u12 = (({op.out}_lo >> {op.out}_sh) | (({op.out}_sh > 20u) ? ({op.out}_hi << (32u - {op.out}_sh)) : 0u)) & 0xFFFu;")
                lines.append(f"    const uint {va} = {op.out}_u12 & 63u;")
                lines.append(f"    const uint {vb} = ({op.out}_u12 >> 6u) & 63u;")
            elif op.packing == "byte":
                lines.append(f"    const uint {va} = uint({op.buf_name}[lane * 2u]);")
                lines.append(f"    const uint {vb} = uint({op.buf_name}[lane * 2u + 1u]);")
            elif op.packing in ("u16", "u32"):
                lines.append(f"    const uint {va} = uint({op.buf_name}[lane * 2u]);")
                lines.append(f"    const uint {vb} = uint({op.buf_name}[lane * 2u + 1u]);")
            else:
                raise ValueError(f"emit_codec_msl_i8 unsupported packing: {op.packing!r}")
            ssa_map[op.out] = (va, vb)

        elif isinstance(op, DequantAtomOp):
            if op.out in fused_rvq2_deqs:
                ssa_map[op.out] = ssa_map[op.src]
                continue
            sa, sb = ssa_map[op.src]
            da, db = f"{op.out}_a", f"{op.out}_b"
            if op.atom_kind == "ZERO":
                lines.append(f"    const char {da} = char(0);")
                lines.append(f"    const char {db} = char(0);")
            elif op.atom_kind == "LUT_I8":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                if op.lut_entries <= 32:
                    lines.append(f"    const int {op.out}_lane_val = (lane < {op.lut_entries}u) ? int({op.lut_buf}[lane]) : 0;")
                    lines.append(f"    const char {da} = char(simd_shuffle({op.out}_lane_val, ushort({sa} & {mask}u)));")
                    lines.append(f"    const char {db} = char(simd_shuffle({op.out}_lane_val, ushort({sb} & {mask}u)));")
                else:
                    lines.append(f"    const char {da} = {op.lut_buf}[{sa} & {mask}u];")
                    lines.append(f"    const char {db} = {op.lut_buf}[{sb} & {mask}u];")
            elif op.atom_kind == "LATTICE_E8_I8":
                assert op.coset_buf is not None
                lines.append(f"    char {da}, {db};")
                lines.append(f"    mg_wcodec_lattice_e8_unpack_i8(int({sa}), int({sb}), {op.coset_buf}[lane >> 2u], {da}, {db});")
            elif op.atom_kind == "LATTICE_D4_I8":
                assert op.coset_buf is not None
                lines.append(f"    char {da}, {db};")
                lines.append(f"    mg_wcodec_lattice_d4_unpack_i8(int({sa}), int({sb}), {op.coset_buf}[lane >> 1u], {da}, {db});")
            elif op.atom_kind == "MEALY_RANS_I8":
                assert op.rans_words_buf is not None and op.rans_lut_buf is not None
                assert op.rans_state_buf is not None and op.rans_count_buf is not None
                lines.append(f"    uint {op.out}_st = {op.rans_state_buf}[lane];")
                lines.append(f"    int {op.out}_ptr = int({op.rans_count_buf}[lane]);")
                lines.append(
                    f"    const char {da} = char(mg_wcodec_mealy_rans_decode_i8("
                    f"{op.out}_st, {op.out}_ptr, {op.rans_words_buf} + lane, {op.rans_lut_buf}, "
                    f"{op.rans_lut_buf} + 1024u, int8_t(0), {op.mealy_alpha_idx}u, 1, true));"
                )
                lines.append(
                    f"    const char {db} = char(mg_wcodec_mealy_rans_decode_i8("
                    f"{op.out}_st, {op.out}_ptr, {op.rans_words_buf} + lane, {op.rans_lut_buf}, "
                    f"{op.rans_lut_buf} + 1024u, int8_t({da}), {op.mealy_alpha_idx}u, 1, false));"
                )
            elif op.atom_kind == "RANS_I8":
                assert op.rans_words_buf is not None and op.rans_lut_buf is not None
                assert op.rans_state_buf is not None and op.rans_count_buf is not None
                lines.append(f"    uint {op.out}_st = {op.rans_state_buf}[lane];")
                lines.append(f"    int {op.out}_ptr = int({op.rans_count_buf}[lane]);")
                lines.append(
                    f"    const char {da} = char(mg_wcodec_rans_decode_i8("
                    f"{op.out}_st, {op.out}_ptr, {op.rans_words_buf} + lane, {op.rans_lut_buf}));"
                )
                lines.append(
                    f"    const char {db} = char(mg_wcodec_rans_decode_i8("
                    f"{op.out}_st, {op.out}_ptr, {op.rans_words_buf} + lane, {op.rans_lut_buf}));"
                )
            elif op.atom_kind == "INT8":
                lines.append(f"    const char {da} = char({sa});")
                lines.append(f"    const char {db} = char({sb});")
            elif op.atom_kind == "INT6":
                lines.append(f"    const char {da} = char((int({sa} & 63u) + ({op.bias})) << 1);")
                lines.append(f"    const char {db} = char((int({sb} & 63u) + ({op.bias})) << 1);")
            elif op.atom_kind == "INT4":
                lines.append(f"    const char {da} = char((int({sa} & 15u) - (({sa} & 8u) ? 16 : 0)) << 4);")
                lines.append(f"    const char {db} = char((int({sb} & 15u) - (({sb} & 8u) ? 16 : 0)) << 4);")
            elif op.atom_kind == "LUT16":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"    const char {da} = char(clamp(int(rint({op.lut_buf}[{sa} & {mask}u])), -127, 127));")
                lines.append(f"    const char {db} = char(clamp(int(rint({op.lut_buf}[{sb} & {mask}u])), -127, 127));")
            elif op.atom_kind in ("BF16", "FP16", "FP32"):
                f_a = f"as_type<float>({sa} << 16u)" if op.atom_kind == "BF16" else (f"float(as_type<half>(ushort({sa})))" if op.atom_kind == "FP16" else f"as_type<float>({sa})")
                f_b = f"as_type<float>({sb} << 16u)" if op.atom_kind == "BF16" else (f"float(as_type<half>(ushort({sb})))" if op.atom_kind == "FP16" else f"as_type<float>({sb})")
                lines.append(f"    const char {da} = char(clamp(int(rint({f_a})), -127, 127));")
                lines.append(f"    const char {db} = char(clamp(int(rint({f_b})), -127, 127));")
            else:
                raise ValueError(f"emit_codec_msl_i8 unsupported atom_kind: {op.atom_kind!r}")
            ssa_map[op.out] = (da, db)

        elif isinstance(op, (ScaleApplyOp, OrthoTransformOp, DiagonalGaugeOp)):
            # Per-row scales and GF(2)^6 FWHT64 factor outside the INT8@INT8 NAX inner K-loop.
            ssa_map[op.out] = ssa_map[op.src]

        elif isinstance(op, CombineStrataOp):
            da, db = f"{op.out}_a", f"{op.out}_b"
            if op.out in fused_rvq2_ops:
                d0, d1 = fused_rvq2_ops[op.out]
                assert d0.lut_buf is not None and d1.lut_buf is not None
                s0a, s0b = ssa_map[d0.src]
                s1a, s1b = ssa_map[d1.src]
                mask = max(1, int(d0.lut_entries) - 1)
                lines.append("    // Metal 4 RVQ2 kernel: mg_wcodec_stream_lut_rvq2_i8_nax_64")
                lines.append(
                    f"    const char {da} = char(mg_wcodec_dual_rvq_unpack_i8("
                    f"{d0.lut_buf}, {d1.lut_buf}, {s0a}, {s1a}, {mask}u));"
                )
                lines.append(
                    f"    const char {db} = char(mg_wcodec_dual_rvq_unpack_i8("
                    f"{d0.lut_buf}, {d1.lut_buf}, {s0b}, {s1b}, {mask}u));"
                )
            elif op.op == "select":
                assert op.selector is not None and len(op.sources) == 2
                (s0a, s0b), (s1a, s1b) = ssa_map[op.sources[0]], ssa_map[op.sources[1]]
                lines.append(f"    const char {da} = ({op.selector} != 0u) ? {s0a} : {s1a};")
                lines.append(f"    const char {db} = ({op.selector} != 0u) ? {s0b} : {s1b};")
            elif op.sparse_idx_buf is not None and op.sparse_val_buf is not None and op.sparse_k > 0:
                s0a, s0b = ssa_map[op.sources[0]]
                lines.append(f"    // Metal 4 FC_SPARSE_OUTLIER={op.sparse_k} epilogue: mg_wcodec_sparse_outlier_dot_i8")
                lines.append(f"    int {op.out}_acc_a = int({s0a});")
                lines.append(f"    int {op.out}_acc_b = int({s0b});")
                lines.append(f"    const uint {op.out}_j0 = lane * 2u;")
                lines.append(f"    const uint {op.out}_j1 = lane * 2u + 1u;")
                lines.append(f"    for (uint {op.out}_si = 0u; {op.out}_si < {op.sparse_k}u; ++{op.out}_si) {{")
                lines.append(f"        const uint {op.out}_ix = uint({op.sparse_idx_buf}[{op.out}_si] & 63u);")
                lines.append(f"        const int {op.out}_sv = int({op.sparse_val_buf}[{op.out}_si]);")
                lines.append(f"        if ({op.out}_ix == {op.out}_j0) {{ {op.out}_acc_a += {op.out}_sv; }}")
                lines.append(f"        if ({op.out}_ix == {op.out}_j1) {{ {op.out}_acc_b += {op.out}_sv; }}")
                lines.append("    }")
                lines.append(f"    const char {da} = char(clamp({op.out}_acc_a, -127, 127));")
                lines.append(f"    const char {db} = char(clamp({op.out}_acc_b, -127, 127));")
            elif op.op in ("add", "fma"):
                if op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                    lines.append(f"    const uint {op.out}_j0 = lane * 2u;")
                    lines.append(f"    const uint {op.out}_j1 = lane * 2u + 1u;")
                    terms_a = [
                        f"(({op.out}_j0 < {hi}u) ? int({ssa_map[s][0]}) : 0)"
                        if lo == 0
                        else f"(({op.out}_j0 >= {lo}u && {op.out}_j0 < {hi}u) ? int({ssa_map[s][0]}) : 0)"
                        for s, (lo, hi) in zip(op.sources, op.stratum_ranges)
                    ]
                    terms_b = [
                        f"(({op.out}_j1 < {hi}u) ? int({ssa_map[s][1]}) : 0)"
                        if lo == 0
                        else f"(({op.out}_j1 >= {lo}u && {op.out}_j1 < {hi}u) ? int({ssa_map[s][1]}) : 0)"
                        for s, (lo, hi) in zip(op.sources, op.stratum_ranges)
                    ]
                    lines.append(f"    const char {da} = char(clamp(" + " + ".join(terms_a) + ", -127, 127));")
                    lines.append(f"    const char {db} = char(clamp(" + " + ".join(terms_b) + ", -127, 127));")
                else:
                    terms_a = [f"int({ssa_map[s][0]})" for s in op.sources]
                    terms_b = [f"int({ssa_map[s][1]})" for s in op.sources]
                    lines.append(f"    const char {da} = char(clamp(" + " + ".join(terms_a) + ", -127, 127));")
                    lines.append(f"    const char {db} = char(clamp(" + " + ".join(terms_b) + ", -127, 127));")
            else:
                raise ValueError(f"emit_codec_msl_i8 unsupported CombineStrataOp op: {op.op!r}")
            ssa_map[op.out] = (da, db)

    res_a, res_b = ssa_map.get(prog.result_ssa, ("char(0)", "char(0)"))
    lines.append(f"    out_a = {res_a};")
    lines.append(f"    out_b = {res_b};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_codec_air_ssa_i8(prog: CodecMicroProgram, prefix: str = "ci8") -> str:
    """Emit composable Apple AIR LLVM SSA decoding directly to ``(i8, i8)`` for ``dv_i8_tg_i8_i32_v2``."""
    if prog.direction != "decode":
        raise ValueError("emit_codec_air_ssa_i8 requires direction='decode'")
    p = prefix
    helpers_s = ", ".join(prog.metal4_helpers) if prog.metal4_helpers else "none"
    lines: list[str] = [
        f"  ; CodecMicroIR INT8-codomain decode: {prog.source_expr.label()}",
        f"  ; Metal 4 dispatch: kernel={prog.metal4_kernel or 'generic'} FC_LUT_BITS={prog.fc_lut_bits} FC_SPARSE_OUTLIER={prog.fc_sparse_outlier} helpers=[{helpers_s}]",
        f"  %{p}_lane64 = zext i32 %lane to i64",
        f"  %{p}_lane2 = shl nuw i32 %lane, 1",
        f"  %{p}_lane2_1 = or i32 %{p}_lane2, 1",
        f"  %{p}_lane2_64 = zext i32 %{p}_lane2 to i64",
        f"  %{p}_lane2_1_64 = zext i32 %{p}_lane2_1 to i64",
    ]
    ssa_map: dict[str, tuple[str, str]] = {}
    for op in prog.ops:
        op_p = f"{p}_{op.out}"
        if isinstance(op, LoadBitsOp):
            va, vb = f"%{op_p}_a", f"%{op_p}_b"
            if op.packing in ("zero", "rans", "mealy_rans"):
                lines.append(f"  {va} = add i32 0, 0")
                lines.append(f"  {vb} = add i32 0, 0")
            elif op.packing == "packed_b1":
                lines.append(f"  %{op_p}_by = lshr i32 %lane, 2")
                lines.append(f"  %{op_p}_by64 = zext i32 %{op_p}_by to i64")
                lines.append(f"  %{op_p}_ptr = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{op_p}_by64")
                lines.append(f"  %{op_p}_b8 = load i8, i8 addrspace(1)* %{op_p}_ptr, align 1")
                lines.append(f"  %{op_p}_u32 = zext i8 %{op_p}_b8 to i32")
                lines.append(f"  %{op_p}_lm = and i32 %lane, 3")
                lines.append(f"  %{op_p}_sh0 = shl i32 %{op_p}_lm, 1")
                lines.append(f"  %{op_p}_sh1 = add nuw i32 %{op_p}_sh0, 1")
                lines.append(f"  %{op_p}_s0 = lshr i32 %{op_p}_u32, %{op_p}_sh0")
                lines.append(f"  %{op_p}_s1 = lshr i32 %{op_p}_u32, %{op_p}_sh1")
                lines.append(f"  {va} = and i32 %{op_p}_s0, 1")
                lines.append(f"  {vb} = and i32 %{op_p}_s1, 1")
            elif op.packing == "packed_b2":
                lines.append(f"  %{op_p}_by = lshr i32 %lane, 1")
                lines.append(f"  %{op_p}_by64 = zext i32 %{op_p}_by to i64")
                lines.append(f"  %{op_p}_ptr = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{op_p}_by64")
                lines.append(f"  %{op_p}_b8 = load i8, i8 addrspace(1)* %{op_p}_ptr, align 1")
                lines.append(f"  %{op_p}_u32 = zext i8 %{op_p}_b8 to i32")
                lines.append(f"  %{op_p}_lm = and i32 %lane, 1")
                lines.append(f"  %{op_p}_sh0 = shl i32 %{op_p}_lm, 2")
                lines.append(f"  %{op_p}_sh1 = add nuw i32 %{op_p}_sh0, 2")
                lines.append(f"  %{op_p}_s0 = lshr i32 %{op_p}_u32, %{op_p}_sh0")
                lines.append(f"  %{op_p}_s1 = lshr i32 %{op_p}_u32, %{op_p}_sh1")
                lines.append(f"  {va} = and i32 %{op_p}_s0, 3")
                lines.append(f"  {vb} = and i32 %{op_p}_s1, 3")
            elif op.packing == "packed_b3":
                lines.append(f"  %{op_p}_bit = mul nuw i32 %lane, 6")
                lines.append(f"  %{op_p}_by = lshr i32 %{op_p}_bit, 3")
                lines.append(f"  %{op_p}_sh0 = and i32 %{op_p}_bit, 7")
                lines.append(f"  %{op_p}_sh1 = add nuw i32 %{op_p}_sh0, 3")
                lines.append(f"  %{op_p}_by64 = zext i32 %{op_p}_by to i64")
                lines.append(f"  %{op_p}_by1_64 = add nuw i64 %{op_p}_by64, 1")
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{op_p}_by64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{op_p}_by1_64")
                lines.append(f"  %{op_p}_b0 = load i8, i8 addrspace(1)* %{op_p}_p0, align 1")
                lines.append(f"  %{op_p}_b1 = load i8, i8 addrspace(1)* %{op_p}_p1, align 1")
                lines.append(f"  %{op_p}_u0 = zext i8 %{op_p}_b0 to i32")
                lines.append(f"  %{op_p}_u1 = zext i8 %{op_p}_b1 to i32")
                lines.append(f"  %{op_p}_u1s = shl i32 %{op_p}_u1, 8")
                lines.append(f"  %{op_p}_w = or i32 %{op_p}_u0, %{op_p}_u1s")
                lines.append(f"  %{op_p}_s0 = lshr i32 %{op_p}_w, %{op_p}_sh0")
                lines.append(f"  %{op_p}_s1 = lshr i32 %{op_p}_w, %{op_p}_sh1")
                lines.append(f"  {va} = and i32 %{op_p}_s0, 7")
                lines.append(f"  {vb} = and i32 %{op_p}_s1, 7")
            elif op.packing == "nibble":
                lines.append(f"  %{op_p}_ptr = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{p}_lane64")
                lines.append(f"  %{op_p}_b8 = load i8, i8 addrspace(1)* %{op_p}_ptr, align 1")
                lines.append(f"  %{op_p}_u32 = zext i8 %{op_p}_b8 to i32")
                lines.append(f"  {va} = and i32 %{op_p}_u32, 15")
                lines.append(f"  %{op_p}_hi = lshr i32 %{op_p}_u32, 4")
                lines.append(f"  {vb} = and i32 %{op_p}_hi, 15")
            elif op.packing == "packed6_3w8l":
                lines.append(f"  %{op_p}_bit = mul nuw i32 %lane, 12")
                lines.append(f"  %{op_p}_w = lshr i32 %{op_p}_bit, 5")
                lines.append(f"  %{op_p}_sh = and i32 %{op_p}_bit, 31")
                lines.append(f"  %{op_p}_w64 = zext i32 %{op_p}_w to i64")
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{op_p}_w64")
                lines.append(f"  %{op_p}_lo = load i32, i32 addrspace(1)* %{op_p}_p0, align 4")
                lines.append(f"  %{op_p}_need = icmp ugt i32 %{op_p}_sh, 20")
                lines.append(f"  %{op_p}_wn = add nuw i32 %{op_p}_w, 1")
                lines.append(f"  %{op_p}_w1 = select i1 %{op_p}_need, i32 %{op_p}_wn, i32 %{op_p}_w")
                lines.append(f"  %{op_p}_w1_64 = zext i32 %{op_p}_w1 to i64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{op_p}_w1_64")
                lines.append(f"  %{op_p}_hi = load i32, i32 addrspace(1)* %{op_p}_p1, align 4")
                lines.append(f"  %{op_p}_lo_s = lshr i32 %{op_p}_lo, %{op_p}_sh")
                lines.append(f"  %{op_p}_rsh = sub i32 32, %{op_p}_sh")
                lines.append(f"  %{op_p}_hi_s = shl i32 %{op_p}_hi, %{op_p}_rsh")
                lines.append(f"  %{op_p}_hi_m = select i1 %{op_p}_need, i32 %{op_p}_hi_s, i32 0")
                lines.append(f"  %{op_p}_comb = or i32 %{op_p}_lo_s, %{op_p}_hi_m")
                lines.append(f"  %{op_p}_u12 = and i32 %{op_p}_comb, 4095")
                lines.append(f"  {va} = and i32 %{op_p}_u12, 63")
                lines.append(f"  %{op_p}_u12h = lshr i32 %{op_p}_u12, 6")
                lines.append(f"  {vb} = and i32 %{op_p}_u12h, 63")
            elif op.packing == "byte":
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i8, i8 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_1_64")
                lines.append(f"  %{op_p}_b0 = load i8, i8 addrspace(1)* %{op_p}_p0, align 1")
                lines.append(f"  %{op_p}_b1 = load i8, i8 addrspace(1)* %{op_p}_p1, align 1")
                lines.append(f"  {va} = zext i8 %{op_p}_b0 to i32")
                lines.append(f"  {vb} = zext i8 %{op_p}_b1 to i32")
            elif op.packing == "u16":
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i16, i16 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i16, i16 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_1_64")
                lines.append(f"  %{op_p}_w0 = load i16, i16 addrspace(1)* %{op_p}_p0, align 2")
                lines.append(f"  %{op_p}_w1 = load i16, i16 addrspace(1)* %{op_p}_p1, align 2")
                lines.append(f"  {va} = zext i16 %{op_p}_w0 to i32")
                lines.append(f"  {vb} = zext i16 %{op_p}_w1 to i32")
            elif op.packing == "u32":
                lines.append(f"  %{op_p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_64")
                lines.append(f"  %{op_p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{op.buf_name}, i64 %{p}_lane2_1_64")
                lines.append(f"  {va} = load i32, i32 addrspace(1)* %{op_p}_p0, align 4")
                lines.append(f"  {vb} = load i32, i32 addrspace(1)* %{op_p}_p1, align 4")
            else:
                lines.append(f"  {va} = add i32 0, 0")
                lines.append(f"  {vb} = add i32 0, 0")
            ssa_map[op.out] = (va, vb)

        elif isinstance(op, DequantAtomOp):
            sa, sb = ssa_map[op.src]
            da, db = f"%{op_p}_i8a", f"%{op_p}_i8b"
            if op.atom_kind == "ZERO":
                lines.append(f"  {da} = add i8 0, 0")
                lines.append(f"  {db} = add i8 0, 0")
            elif op.atom_kind == "LUT_I8":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"  %{op_p}_i0 = and i32 {sa}, {mask}")
                lines.append(f"  %{op_p}_i1 = and i32 {sb}, {mask}")
                lines.append(f"  %{op_p}_i0_64 = zext i32 %{op_p}_i0 to i64")
                lines.append(f"  %{op_p}_i1_64 = zext i32 %{op_p}_i1 to i64")
                lines.append(f"  %{op_p}_lp0 = getelementptr inbounds i8, i8 addrspace(3)* %{op.lut_buf}, i64 %{op_p}_i0_64")
                lines.append(f"  %{op_p}_lp1 = getelementptr inbounds i8, i8 addrspace(3)* %{op.lut_buf}, i64 %{op_p}_i1_64")
                lines.append(f"  {da} = load i8, i8 addrspace(3)* %{op_p}_lp0, align 1")
                lines.append(f"  {db} = load i8, i8 addrspace(3)* %{op_p}_lp1, align 1")
            elif op.atom_kind in ("LATTICE_E8_I8", "LATTICE_D4_I8"):
                assert op.coset_buf is not None
                c_sh = 2 if op.atom_kind == "LATTICE_E8_I8" else 1
                helper = "mg_wcodec_lattice_e8_unpack_i8" if op.atom_kind == "LATTICE_E8_I8" else "mg_wcodec_lattice_d4_unpack_i8"
                lines.append(f"  ; Metal 4 helper: {helper}")
                lines.append(f"  %{op_p}_ci = lshr i32 %lane, {c_sh}")
                lines.append(f"  %{op_p}_ci64 = zext i32 %{op_p}_ci to i64")
                lines.append(f"  %{op_p}_cp = getelementptr inbounds i8, i8 addrspace(1)* %{op.coset_buf}, i64 %{op_p}_ci64")
                lines.append(f"  %{op_p}_cb8 = load i8, i8 addrspace(1)* %{op_p}_cp, align 1")
                lines.append(f"  %{op_p}_cb32 = zext i8 %{op_p}_cb8 to i32")
                lines.append(f"  %{op_p}_cb = and i32 %{op_p}_cb32, 1")
                lines.append(f"  %{op_p}_za = sext i8 {sa} to i32")
                lines.append(f"  %{op_p}_zb = sext i8 {sb} to i32")
                lines.append(f"  %{op_p}_sa1 = shl i32 %{op_p}_za, 1")
                lines.append(f"  %{op_p}_sb1 = shl i32 %{op_p}_zb, 1")
                lines.append(f"  %{op_p}_sa2 = add i32 %{op_p}_sa1, %{op_p}_cb")
                lines.append(f"  %{op_p}_sb2 = add i32 %{op_p}_sb1, %{op_p}_cb")
                lines.append(f"  %{op_p}_ca = call i32 @air.clamp.s.i32(i32 %{op_p}_sa2, i32 -127, i32 127)")
                lines.append(f"  %{op_p}_cbv = call i32 @air.clamp.s.i32(i32 %{op_p}_sb2, i32 -127, i32 127)")
                lines.append(f"  {da} = trunc i32 %{op_p}_ca to i8")
                lines.append(f"  {db} = trunc i32 %{op_p}_cbv to i8")
            elif op.atom_kind in ("MEALY_RANS_I8", "RANS_I8"):
                assert op.rans_words_buf is not None and op.rans_lut_buf is not None
                assert op.rans_state_buf is not None and op.rans_count_buf is not None
                is_mealy = op.atom_kind == "MEALY_RANS_I8"
                helper = "mg_wcodec_mealy_rans_decode_i8" if is_mealy else "mg_wcodec_rans_decode_i8"
                lines.append(f"  ; Metal 4 helper: {helper}")
                lines.append(f"  %{op_p}_stp = getelementptr inbounds i32, i32 addrspace(1)* %{op.rans_state_buf}, i64 %{p}_lane64")
                lines.append(f"  %{op_p}_st0 = load i32, i32 addrspace(1)* %{op_p}_stp, align 4")
                lines.append(f"  %{op_p}_ctp = getelementptr inbounds i16, i16 addrspace(1)* %{op.rans_count_buf}, i64 %{p}_lane64")
                lines.append(f"  %{op_p}_ct16 = load i16, i16 addrspace(1)* %{op_p}_ctp, align 2")
                lines.append(f"  %{op_p}_ptr0 = zext i16 %{op_p}_ct16 to i32")
                lines.append(f"  %{op_p}_sl0 = and i32 %{op_p}_st0, 1023")
                lines.append(f"  %{op_p}_sl0_64 = zext i32 %{op_p}_sl0 to i64")
                lines.append(f"  %{op_p}_lp0 = getelementptr inbounds i32, i32 addrspace(3)* %{op.rans_lut_buf}, i64 %{op_p}_sl0_64")
                lines.append(f"  %{op_p}_pk0 = load i32, i32 addrspace(3)* %{op_p}_lp0, align 4")
                lines.append(f"  {da} = trunc i32 %{op_p}_pk0 to i8")
                lines.append(f"  %{op_p}_q0 = sext i8 {da} to i32")
                lines.append(f"  %{op_p}_f0s = lshr i32 %{op_p}_pk0, 8")
                lines.append(f"  %{op_p}_f0 = and i32 %{op_p}_f0s, 4095")
                lines.append(f"  %{op_p}_b0 = lshr i32 %{op_p}_pk0, 20")
                lines.append(f"  %{op_p}_sh0 = lshr i32 %{op_p}_st0, 10")
                lines.append(f"  %{op_p}_m0 = mul i32 %{op_p}_f0, %{op_p}_sh0")
                lines.append(f"  %{op_p}_st1_a = add i32 %{op_p}_m0, %{op_p}_b0")
                lines.append(f"  %{op_p}_rn0 = icmp ult i32 %{op_p}_st1_a, 65536")
                lines.append(f"  %{op_p}_pm0 = sub i32 %{op_p}_ptr0, 1")
                lines.append(f"  %{op_p}_pi0 = select i1 %{op_p}_rn0, i32 %{op_p}_pm0, i32 0")
                lines.append(f"  %{op_p}_ws0 = shl i32 %{op_p}_pi0, 5")
                lines.append(f"  %{op_p}_wi0 = add i32 %{op_p}_ws0, %lane")
                lines.append(f"  %{op_p}_wi0_64 = zext i32 %{op_p}_wi0 to i64")
                lines.append(f"  %{op_p}_wp0 = getelementptr inbounds i16, i16 addrspace(1)* %{op.rans_words_buf}, i64 %{op_p}_wi0_64")
                lines.append(f"  %{op_p}_w0_16 = load i16, i16 addrspace(1)* %{op_p}_wp0, align 2")
                lines.append(f"  %{op_p}_w0 = zext i16 %{op_p}_w0_16 to i32")
                lines.append(f"  %{op_p}_st1_sh = shl i32 %{op_p}_st1_a, 16")
                lines.append(f"  %{op_p}_st1_rn = or i32 %{op_p}_st1_sh, %{op_p}_w0")
                lines.append(f"  %{op_p}_st1 = select i1 %{op_p}_rn0, i32 %{op_p}_st1_rn, i32 %{op_p}_st1_a")
                lines.append(f"  %{op_p}_sl1_raw = and i32 %{op_p}_st1, 1023")
                if is_mealy:
                    lines.append(f"  %{op_p}_q0n = sub i32 0, %{op_p}_q0")
                    lines.append(f"  %{op_p}_q0neg = icmp slt i32 %{op_p}_q0, 0")
                    lines.append(f"  %{op_p}_q0abs = select i1 %{op_p}_q0neg, i32 %{op_p}_q0n, i32 %{op_p}_q0")
                    lines.append(f"  %{op_p}_hi1 = icmp sgt i32 %{op_p}_q0abs, 1")
                    lines.append(f"  %{op_p}_ctx1 = select i1 %{op_p}_hi1, i32 1024, i32 0")
                    lines.append(f"  %{op_p}_sl1 = add i32 %{op_p}_ctx1, %{op_p}_sl1_raw")
                else:
                    lines.append(f"  %{op_p}_sl1 = add i32 %{op_p}_sl1_raw, 0")
                lines.append(f"  %{op_p}_sl1_64 = zext i32 %{op_p}_sl1 to i64")
                lines.append(f"  %{op_p}_lp1 = getelementptr inbounds i32, i32 addrspace(3)* %{op.rans_lut_buf}, i64 %{op_p}_sl1_64")
                lines.append(f"  %{op_p}_pk1 = load i32, i32 addrspace(3)* %{op_p}_lp1, align 4")
                if is_mealy:
                    alpha_q4 = (0, 4, 8, 10, 12, 14, 15, 16)[op.mealy_alpha_idx & 7]
                    lines.append(f"  %{op_p}_q1_8 = trunc i32 %{op_p}_pk1 to i8")
                    lines.append(f"  %{op_p}_q1 = sext i8 %{op_p}_q1_8 to i32")
                    lines.append(f"  %{op_p}_pm = mul i32 %{op_p}_q0, {alpha_q4}")
                    lines.append(f"  %{op_p}_pr = ashr i32 %{op_p}_pm, 4")
                    lines.append(f"  %{op_p}_r1_raw = add i32 %{op_p}_pr, %{op_p}_q1")
                    lines.append(f"  %{op_p}_r1 = call i32 @air.clamp.s.i32(i32 %{op_p}_r1_raw, i32 -127, i32 127)")
                    lines.append(f"  {db} = trunc i32 %{op_p}_r1 to i8")
                else:
                    lines.append(f"  {db} = trunc i32 %{op_p}_pk1 to i8")
            elif op.atom_kind == "INT8":
                lines.append(f"  {da} = trunc i32 {sa} to i8")
                lines.append(f"  {db} = trunc i32 {sb} to i8")
            elif op.atom_kind == "INT6":
                lines.append(f"  %{op_p}_m0 = and i32 {sa}, 63")
                lines.append(f"  %{op_p}_m1 = and i32 {sb}, 63")
                lines.append(f"  %{op_p}_s0 = add i32 %{op_p}_m0, {op.bias}")
                lines.append(f"  %{op_p}_s1 = add i32 %{op_p}_m1, {op.bias}")
                lines.append(f"  %{op_p}_sh0 = shl i32 %{op_p}_s0, 1")
                lines.append(f"  %{op_p}_sh1 = shl i32 %{op_p}_s1, 1")
                lines.append(f"  {da} = trunc i32 %{op_p}_sh0 to i8")
                lines.append(f"  {db} = trunc i32 %{op_p}_sh1 to i8")
            elif op.atom_kind == "INT4":
                lines.append(f"  %{op_p}_sh0 = shl i32 {sa}, 28")
                lines.append(f"  %{op_p}_sx0 = ashr i32 %{op_p}_sh0, 24")
                lines.append(f"  %{op_p}_sh1 = shl i32 {sb}, 28")
                lines.append(f"  %{op_p}_sx1 = ashr i32 %{op_p}_sh1, 24")
                lines.append(f"  {da} = trunc i32 %{op_p}_sx0 to i8")
                lines.append(f"  {db} = trunc i32 %{op_p}_sx1 to i8")
            elif op.atom_kind == "LUT16":
                assert op.lut_buf is not None
                mask = max(1, int(op.lut_entries) - 1)
                lines.append(f"  %{op_p}_i0 = and i32 {sa}, {mask}")
                lines.append(f"  %{op_p}_i1 = and i32 {sb}, {mask}")
                lines.append(f"  %{op_p}_i0_64 = zext i32 %{op_p}_i0 to i64")
                lines.append(f"  %{op_p}_i1_64 = zext i32 %{op_p}_i1 to i64")
                lines.append(f"  %{op_p}_lp0 = getelementptr inbounds float, float addrspace(1)* %{op.lut_buf}, i64 %{op_p}_i0_64")
                lines.append(f"  %{op_p}_lp1 = getelementptr inbounds float, float addrspace(1)* %{op.lut_buf}, i64 %{op_p}_i1_64")
                lines.append(f"  %{op_p}_f0 = load float, float addrspace(1)* %{op_p}_lp0, align 4")
                lines.append(f"  %{op_p}_f1 = load float, float addrspace(1)* %{op_p}_lp1, align 4")
                lines.append(f"  %{op_p}_q0 = fptosi float %{op_p}_f0 to i32")
                lines.append(f"  %{op_p}_q1 = fptosi float %{op_p}_f1 to i32")
                lines.append(f"  %{op_p}_c0 = call i32 @air.clamp.s.i32(i32 %{op_p}_q0, i32 -127, i32 127)")
                lines.append(f"  %{op_p}_c1 = call i32 @air.clamp.s.i32(i32 %{op_p}_q1, i32 -127, i32 127)")
                lines.append(f"  {da} = trunc i32 %{op_p}_c0 to i8")
                lines.append(f"  {db} = trunc i32 %{op_p}_c1 to i8")
            else:
                lines.append(f"  {da} = trunc i32 {sa} to i8")
                lines.append(f"  {db} = trunc i32 {sb} to i8")
            ssa_map[op.out] = (da, db)

        elif isinstance(op, (ScaleApplyOp, OrthoTransformOp, DiagonalGaugeOp)):
            ssa_map[op.out] = ssa_map[op.src]

        elif isinstance(op, CombineStrataOp):
            da, db = f"%{op_p}_i8a", f"%{op_p}_i8b"
            if op.op == "select":
                assert op.selector is not None and len(op.sources) == 2
                (s0a, s0b), (s1a, s1b) = ssa_map[op.sources[0]], ssa_map[op.sources[1]]
                lines.append(f"  %{op_p}_cond = icmp ne i32 %{op.selector}, 0")
                lines.append(f"  {da} = select i1 %{op_p}_cond, i8 {s0a}, i8 {s1a}")
                lines.append(f"  {db} = select i1 %{op_p}_cond, i8 {s0b}, i8 {s1b}")
            elif op.sparse_idx_buf is not None and op.sparse_val_buf is not None and op.sparse_k > 0:
                s0a, s0b = ssa_map[op.sources[0]]
                lines.append(f"  ; Metal 4 FC_SPARSE_OUTLIER={op.sparse_k} epilogue: mg_wcodec_sparse_outlier_dot_i8")
                lines.append(f"  %{op_p}_acc_a0 = sext i8 {s0a} to i32")
                lines.append(f"  %{op_p}_acc_b0 = sext i8 {s0b} to i32")
                cur_a, cur_b = f"%{op_p}_acc_a0", f"%{op_p}_acc_b0"
                for si in range(op.sparse_k):
                    lines.append(f"  %{op_p}_ip{si} = getelementptr inbounds i8, i8 addrspace(1)* %{op.sparse_idx_buf}, i64 {si}")
                    lines.append(f"  %{op_p}_vp{si} = getelementptr inbounds i8, i8 addrspace(1)* %{op.sparse_val_buf}, i64 {si}")
                    lines.append(f"  %{op_p}_ib{si} = load i8, i8 addrspace(1)* %{op_p}_ip{si}, align 1")
                    lines.append(f"  %{op_p}_vb{si} = load i8, i8 addrspace(1)* %{op_p}_vp{si}, align 1")
                    lines.append(f"  %{op_p}_iu{si} = zext i8 %{op_p}_ib{si} to i32")
                    lines.append(f"  %{op_p}_ix{si} = and i32 %{op_p}_iu{si}, 63")
                    lines.append(f"  %{op_p}_vs{si} = sext i8 %{op_p}_vb{si} to i32")
                    lines.append(f"  %{op_p}_m0_{si} = icmp eq i32 %{op_p}_ix{si}, %{p}_lane2")
                    lines.append(f"  %{op_p}_m1_{si} = icmp eq i32 %{op_p}_ix{si}, %{p}_lane2_1")
                    lines.append(f"  %{op_p}_d0_{si} = select i1 %{op_p}_m0_{si}, i32 %{op_p}_vs{si}, i32 0")
                    lines.append(f"  %{op_p}_d1_{si} = select i1 %{op_p}_m1_{si}, i32 %{op_p}_vs{si}, i32 0")
                    na = f"%{op_p}_acc_a{si + 1}"
                    nb = f"%{op_p}_acc_b{si + 1}"
                    lines.append(f"  {na} = add i32 {cur_a}, %{op_p}_d0_{si}")
                    lines.append(f"  {nb} = add i32 {cur_b}, %{op_p}_d1_{si}")
                    cur_a, cur_b = na, nb
                lines.append(f"  %{op_p}_cl_a = call i32 @air.clamp.s.i32(i32 {cur_a}, i32 -127, i32 127)")
                lines.append(f"  %{op_p}_cl_b = call i32 @air.clamp.s.i32(i32 {cur_b}, i32 -127, i32 127)")
                lines.append(f"  {da} = trunc i32 %{op_p}_cl_a to i8")
                lines.append(f"  {db} = trunc i32 %{op_p}_cl_b to i8")
            elif op.op in ("add", "fma"):
                if op.kind == "dual_rvq":
                    lines.append("  ; Metal 4 RVQ2 kernel: mg_wcodec_stream_lut_rvq2_i8_nax_64 / mg_wcodec_dual_rvq_unpack_i8")
                ext_pairs: list[tuple[str, str]] = []
                if op.stratum_ranges and len(op.stratum_ranges) == len(op.sources):
                    for idx, (src_name, (lo, hi)) in enumerate(zip(op.sources, op.stratum_ranges)):
                        sa, sb = ssa_map[src_name]
                        lines.append(f"  %{op_p}_sa{idx} = sext i8 {sa} to i32")
                        lines.append(f"  %{op_p}_sb{idx} = sext i8 {sb} to i32")
                        lines.append(f"  %{op_p}_ge0_{idx} = icmp uge i32 %{p}_lane2, {lo}")
                        lines.append(f"  %{op_p}_lt0_{idx} = icmp ult i32 %{p}_lane2, {hi}")
                        lines.append(f"  %{op_p}_in0_{idx} = and i1 %{op_p}_ge0_{idx}, %{op_p}_lt0_{idx}")
                        lines.append(f"  %{op_p}_m0_{idx} = select i1 %{op_p}_in0_{idx}, i32 %{op_p}_sa{idx}, i32 0")
                        lines.append(f"  %{op_p}_ge1_{idx} = icmp uge i32 %{p}_lane2_1, {lo}")
                        lines.append(f"  %{op_p}_lt1_{idx} = icmp ult i32 %{p}_lane2_1, {hi}")
                        lines.append(f"  %{op_p}_in1_{idx} = and i1 %{op_p}_ge1_{idx}, %{op_p}_lt1_{idx}")
                        lines.append(f"  %{op_p}_m1_{idx} = select i1 %{op_p}_in1_{idx}, i32 %{op_p}_sb{idx}, i32 0")
                        ext_pairs.append((f"%{op_p}_m0_{idx}", f"%{op_p}_m1_{idx}"))
                else:
                    for idx, src_name in enumerate(op.sources):
                        sa, sb = ssa_map[src_name]
                        lines.append(f"  %{op_p}_sa{idx} = sext i8 {sa} to i32")
                        lines.append(f"  %{op_p}_sb{idx} = sext i8 {sb} to i32")
                        ext_pairs.append((f"%{op_p}_sa{idx}", f"%{op_p}_sb{idx}"))
                cur_a, cur_b = ext_pairs[0]
                for idx, (na, nb) in enumerate(ext_pairs[1:], start=1):
                    ta = f"%{op_p}_sum_a{idx}"
                    tb = f"%{op_p}_sum_b{idx}"
                    lines.append(f"  {ta} = add i32 {cur_a}, {na}")
                    lines.append(f"  {tb} = add i32 {cur_b}, {nb}")
                    cur_a, cur_b = ta, tb
                lines.append(f"  %{op_p}_cl_a = call i32 @air.clamp.s.i32(i32 {cur_a}, i32 -127, i32 127)")
                lines.append(f"  %{op_p}_cl_b = call i32 @air.clamp.s.i32(i32 {cur_b}, i32 -127, i32 127)")
                lines.append(f"  {da} = trunc i32 %{op_p}_cl_a to i8")
                lines.append(f"  {db} = trunc i32 %{op_p}_cl_b to i8")
            else:
                raise ValueError(f"emit_codec_air_ssa_i8 unsupported CombineStrataOp op: {op.op!r}")
            ssa_map[op.out] = (da, db)

    last_pair = ssa_map.get(prog.result_ssa, ("0", "0"))
    lines.append(f"  %{p}_out_i8a = add i8 {last_pair[0]}, 0")
    lines.append(f"  %{p}_out_i8b = add i8 {last_pair[1]}, 0")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class StreamLutScaleEpilogueSpec:
    """Exterior scale/shift & carry micro-IR ops for composing ``StreamLutCode`` with OnlineMonoid & C2 scans."""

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


def emit_stream_lut_scale_epilogue_spec(
    codec_expr: CodecExpr,
    *,
    prefix: str = "",
) -> StreamLutScaleEpilogueSpec:
    """Return exact exterior scale-factor / shift micro-IR ops for OnlineMonoid & C2 scan carries."""
    sl: StreamLutCode | None = None
    atom_leaf: CodecAtom | None = None
    needs_fwht = False
    has_diag = False
    diag_alpha = 0.5
    has_mmse = False
    sparse_k = 0
    cur: CodecExpr = codec_expr
    for _ in range(16):
        if isinstance(cur, WireCodecExpr):
            cur = cur.payload
        elif isinstance(cur, OrthoWrap):
            needs_fwht = needs_fwht or (cur.basis != IDENTITY_BASIS and bool(cur.basis.is_hadamard))
            cur = cur.inner
        elif isinstance(cur, DiagonalGauge):
            has_diag = has_diag or (not cur.folded_into_norm)
            diag_alpha = float(cur.alpha)
            cur = cur.inner
        elif isinstance(cur, SparseOutlierSplit):
            sparse_k = max(sparse_k, int(cur.k_outliers))
            cur = cur.bulk
        elif isinstance(cur, ResidualCode):
            has_mmse = has_mmse or bool(cur.mmse_gauge)
            cur = cur.base
        elif isinstance(cur, RecurrentCarryCodec):
            cur = cur.base
        elif isinstance(cur, BlockSplitSum):
            active = [s for s in cur.strata if s.width > 0]
            sl_match = next((s.codec for s in active if _contains_stream_lut(s.codec)), None)
            if sl_match is not None:
                cur = sl_match
            elif active:
                cur = active[0].codec
            else:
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

    def _add_in(sp: BufferSpec) -> None:
        if sp.name not in seen:
            seen.add(sp.name)
            in_specs.append(sp)

    scale_buf: str | None = None
    row_scale_buf: str | None = None
    scale_fmt = "none"
    global_mode = "none"
    block_size = sl.block_size if sl is not None else 64
    shift_bits = 0
    if sl is not None:
        if sl.scale_fmt == ScaleFmt.PER_ROW_FP32:
            row_scale_buf = f"{prefix}rscale"
            global_mode = "row_f32"
            _add_in(BufferSpec(name=row_scale_buf, dtype="f32", role="global_scale", block_bytes=4))
        elif sl.scale_fmt == ScaleFmt.BLK64_FP16:
            scale_buf = f"{prefix}scale"
            scale_fmt = "fp16"
            _add_in(BufferSpec(name=scale_buf, dtype="f16", role="scale", block_bytes=2))
    elif atom_leaf is not None and atom_leaf.kind in _ATOM_PHYSICAL_SPEC:
        sp_meta = _ATOM_PHYSICAL_SPEC[atom_leaf.kind]
        scale_fmt = str(sp_meta["scale_fmt"])
        global_mode = str(sp_meta["global_scale_mode"])
        block_size = int(sp_meta["scale_block_size"])
        shift_bits = 4 if atom_leaf.kind == AtomKind.INT4 else (1 if atom_leaf.kind == AtomKind.INT6 else 0)
        if scale_fmt != "none":
            scale_buf = f"{prefix}scale"
            _add_in(BufferSpec(name=scale_buf, dtype=str(sp_meta["scale_dtype"]), role="scale", block_bytes=int(sp_meta["scale_block_bytes"])))
        if global_mode != "none":
            row_scale_buf = f"{prefix}gscale"
            _add_in(BufferSpec(name=row_scale_buf, dtype="f32", role="global_scale", block_bytes=4))

    def _build_exterior(src_name: str, tag: str) -> list[CodecMicroOp]:
        ops_out: list[CodecMicroOp] = []
        v = src_name
        sc_out = f"{prefix}{tag}_sc"
        ops_out.append(ScaleApplyOp(out=sc_out, src=v, scale_buf=scale_buf, scale_fmt=scale_fmt, block_size=block_size, row_scale_buf=row_scale_buf, global_scale_mode=global_mode))
        v = sc_out
        if has_diag:
            dbuf = f"{prefix}diag"
            _add_in(BufferSpec(name=dbuf, dtype="f32", role="diag", block_bytes=256))
            d_out = f"{prefix}{tag}_diag"
            ops_out.append(DiagonalGaugeOp(out=d_out, src=v, diag_buf=dbuf, inverse=True, alpha=diag_alpha, folded_into_norm=False))
            v = d_out
        if has_mmse:
            mbuf = f"{prefix}mmse_gain"
            _add_in(BufferSpec(name=mbuf, dtype="f32", role="global_scale", block_bytes=4))
            m_out = f"{prefix}{tag}_mmse"
            ops_out.append(ScaleApplyOp(out=m_out, src=v, scale_buf=None, scale_fmt="none", block_size=64, row_scale_buf=mbuf, global_scale_mode="global_f32"))
        return ops_out

    monoid_ops = _build_exterior("acc_raw", "om")
    carry_ops = _build_exterior("carry_raw", "c2")
    if sl is not None:
        b = int(sl.bits_per_index)
        packing = {1: "packed_b1", 2: "packed_b2", 3: "packed_b3", 4: "nibble", 6: "packed6_3w8l"}[b]
        carry_ops.append(
            QuantEncodeOp(
                out=f"{prefix}c2_pack", src=carry_ops[-1].out, out_buf=f"{prefix}carry_out",
                scale_buf=scale_buf, atom_kind="LUT_I8" if sl.codebook_codomain == "int8" else "LUT16",
                scale_fmt=scale_fmt, bitwidth=b, packing=packing, block_size=block_size,
                row_scale_buf=row_scale_buf, global_scale_mode=global_mode,
            )
        )
    return StreamLutScaleEpilogueSpec(
        has_stream_lut=sl is not None,
        bits_per_index=int(sl.bits_per_index) if sl is not None else 0,
        stages=int(sl.stages) if sl is not None else 1,
        codebook_codomain=sl.codebook_codomain if sl is not None else "f32",
        scale_fmt=scale_fmt,
        global_scale_mode=global_mode,
        block_size=block_size,
        shift_bits=shift_bits,
        factor_outside_k=bool(sl is not None and sl.scale_fmt == ScaleFmt.PER_ROW_FP32),
        needs_fwht64_epilogue=needs_fwht,
        has_mmse_gain=has_mmse,
        has_sparse_outlier=sparse_k > 0,
        sparse_k=sparse_k,
        lattice_coset=sl.lattice_coset if sl is not None else None,
        entropy_wrap=sl.entropy_wrap if sl is not None else None,
        online_monoid_scale_ops=tuple(monoid_ops),
        c2_scan_carry_ops=tuple(carry_ops),
        inputs=tuple(in_specs),
    )


lower_codec_expr_to_micro_ir = lower_codec_expr


__all__ = [
    "BufferSpec",
    "CodecMicroOp",
    "CodecMicroProgram",
    "CombineStrataOp",
    "DequantAtomOp",
    "DiagonalGaugeOp",
    "LoadBitsOp",
    "OrthoTransformOp",
    "QuantEncodeOp",
    "ScaleApplyOp",
    "StreamLutScaleEpilogueSpec",
    "emit_codec_air_ssa",
    "emit_codec_air_ssa_i8",
    "emit_codec_cuda",
    "emit_codec_msl",
    "emit_codec_msl_i8",
    "emit_codec_ptx",
    "emit_stream_lut_scale_epilogue_spec",
    "lower_codec_expr",
    "lower_codec_expr_to_micro_ir",
]
