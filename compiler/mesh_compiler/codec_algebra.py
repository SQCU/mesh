# SPDX-License-Identifier: Apache-2.0
"""Inductive Algebraic Representation of Composable Multi-Dtype Tensor Codecs.

Instead of a flat, combinatorially exploding enum of hardcoded hybrid codecs
(e.g., `SEL2_HAD_INT4`, `BS46`, `ROUTER_SUBSPACE_4B`) or piggish dense
`BF16`/`FP16` storage, every tensor representation is a recursive `CodecExpr`
closed under orthogonal transformation, per-block sparse outlier extraction,
arbitrary multi-stratum `BlockSplit` column/tile direct sums, and low-rank
exact-FP32 subspace projections:

    CodecExpr ::=
      | CodecAtom(atom, bpe, snr_db, kl_ref, exec_codomain)
      | OrthoWrap(basis, inner: CodecExpr)
      | SparseOutlierSplit(k_outliers, block_size, outlier: CodecExpr, bulk: CodecExpr)
      | BlockSplitSum(strata: tuple[BlockStratum, ...], perm_indices: tuple[int, ...])
      | SubspaceSplitSum(rank_r, sub: CodecExpr, comp: CodecExpr)

Any `BlockStratum` inside a `BlockSplitSum` may hold ANY `CodecExpr` — including
a `SparseOutlierSplit`, another `BlockSplitSum`, or `SubspaceSplitSum`.
Compositional catamorphisms (`effective_bpe`, `estimate_snr_db`, `estimate_kl`,
`estimate_time_us`) evaluate any tree from actual per-channel energy spectra and
our empirically calibrated FP32-referenced distortion laws (never assuming dense
`BF16` has zero distortion).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, IntEnum
import math
from typing import Any, Sequence

from .codec_registry import (
    DataDomain,
    ExecCodomain,
    IDENTITY_BASIS,
    NoFeasiblePlanError,
    OrthoBasis,
    OrthoKind,
    RAD_FWHT64_BASIS,
    STORAGE_CODEC_STRUCTURES,
    StorageCodec,
)
from .hardware_model import (
    CodecStructure,
    HwOperand,
    M5_ULTRA_NODE,
    NodeArch,
    derive_local_linear_cost,
    get_node_arch,
)


_MASK64 = (1 << 64) - 1


def walsh_row_mask64(row_idx: int) -> int:
    """Return the exact 64-bit antithetic Walsh-Hadamard sign mask for ``row_idx % 64``.

    Decomposes ``r = row_idx & 63`` into pair index ``p = r >> 1`` and pair parity
    ``parity = r & 1``:
        ``bit[j] = ((p & j).bit_count() ^ parity) & 1`` for all ``j in 0..63``.

    Across every adjacent pair ``(2p, 2p + 1)`` (and therefore every even or
    power-of-2 depth window ``L = 2m``), ALL 64 coordinates INCLUDING ``j = 0``
    flip sign and satisfy ``sum_{l=0}^{L-1} s_{l, j} == 0`` at ``+0.00 bpe``.
    """
    r = int(row_idx) & 63
    p = r >> 1
    parity = r & 1
    mask = 0
    for j in range(64):
        if (((p & j).bit_count() ^ parity) & 1) != 0:
            mask |= 1 << j
    return mask


def recover_walsh_row64(xor_mask: int) -> int | None:
    """Invert ``walsh_row_mask64(r)`` from a 64-bit XOR mask, or return ``None``."""
    m = int(xor_mask) & _MASK64
    parity = m & 1
    unflipped = m ^ (_MASK64 if parity else 0)
    p = sum((((unflipped >> (1 << k)) & 1) << k) for k in range(5))
    r = (p << 1) | parity
    return r if walsh_row_mask64(r) == m else None


def verify_antithetic_pair_correlation(
    basis: OrthoBasis,
    partner_bases: Sequence[OrthoBasis] | None = None,
    *,
    base_rho: float = 0.12,
) -> float:
    """Compute honest residual cross-layer correlation from paired sign schedules.

    Returns ``0.0`` ONLY when ``partner_bases`` contains compatible Rademacher-FWHT
    partner(s) whose combined sign schedule cancels ALL 64 coordinates (including
    ``j == 0``). Without a verified partner, returns the honest uncancelled
    ``base_rho``. For partial cancellation, returns the coordinate-averaged
    residual squared-mean factor ``base_rho * (1/64) * sum_j (mean_l s_{l, j})^2``.
    """
    if basis.kind != OrthoKind.RADEMACHER_FWHT or not partner_bases:
        return float(base_rho)
    group_masks = [int(basis.rad_sign_mask) & _MASK64]
    for pb in partner_bases:
        if (
            pb.kind == OrthoKind.RADEMACHER_FWHT
            and pb.block_size == basis.block_size
            and pb.axis == basis.axis
        ):
            group_masks.append(int(pb.rad_sign_mask) & _MASK64)
    if len(group_masks) < 2:
        return float(base_rho)
    n_layers = float(len(group_masks))
    residual_sq_sum = 0.0
    for j in range(64):
        s_sum = 0.0
        for m in group_masks:
            s_sum += 1.0 if ((m >> j) & 1) else -1.0
        mean_s = s_sum / n_layers
        residual_sq_sum += mean_s * mean_s
    residual_frac = residual_sq_sum / 64.0
    if residual_frac <= 1e-12:
        return 0.0
    return float(base_rho) * residual_frac


def antithetic_fwht64_basis(depth_idx: int, *, axis: int = -1) -> OrthoBasis:
    """Depth-indexed Walsh-antithetic Rademacher-FWHT64 basis (zero extra BPE)."""
    d = int(depth_idx) & 63
    return OrthoBasis(
        kind=OrthoKind.RADEMACHER_FWHT,
        axis=int(axis),
        block_size=64,
        block_origin=0,
        perm_id=None,
        rad_sign_mask=(RAD_FWHT64_BASIS.rad_sign_mask ^ walsh_row_mask64(d)),
        norm_factor=RAD_FWHT64_BASIS.norm_factor,
    )


class RoundingMode(str, Enum):
    """Offline parameter rounding algorithm (zero runtime BPE/latency overhead)."""

    RTN = "rtn"
    LDLQ_HESSIAN = "ldlq_hessian"


class AtomKind(str, Enum):
    """Primitive atomic numeric storage leaves (no hardcoded composite hybrids)."""

    INT4 = "int4"
    INT6 = "int6"
    INT8 = "int8"
    FP4_E2M1 = "fp4_e2m1"
    FP8_E4M3 = "fp8_e4m3"
    LUT4_16 = "lut4_16"
    RVQ_27B = "rvq_27b"
    BF16 = "bf16"
    FP32 = "fp32"
    ZERO = "zero"
    STREAM_LUT_I8 = "stream_lut_i8"


class _MicroIRMixin:
    """Thin delegation mixin exposing ``.to_micro_ir(...)`` and ``.unwrap_transforms()`` on every ``CodecExpr``."""

    def to_micro_ir(self, *, direction: str = "decode", skip_fwht: bool = False) -> Any:
        return lower_to_micro_ir(self, direction=direction, skip_fwht=skip_fwht)  # type: ignore[arg-type]

    def unwrap_transforms(self) -> UnwrappedCodecExpr:
        return unwrap_codec_transforms(self)  # type: ignore[arg-type]


@dataclass(frozen=True)
class CodecAtom(_MicroIRMixin):
    """Hardware-independent leaf numeric atom with data-only distortion & rounding mode.

    Zero silicon TFLOP/s or GB/s fields: hardware performance is derived
    functionally on any ``NodeArch`` via ``hardware_model.derive_local_linear_cost``.
    """

    kind: AtomKind
    bpe: float
    snr_db: float
    kl_weight: float
    exec_codomain: ExecCodomain
    is_orthogonal_friendly: bool = True
    rounding: RoundingMode = RoundingMode.RTN
    is_adjoint: bool = False

    def label(self) -> str:
        suf = "/ldlq" if self.rounding == RoundingMode.LDLQ_HESSIAN else ""
        adj = "^T" if self.is_adjoint else ""
        return f"{self.kind.value}{suf}{adj}"

    def with_rounding(self, mode: RoundingMode) -> CodecAtom:
        return CodecAtom(
            kind=self.kind,
            bpe=self.bpe,
            snr_db=self.snr_db,
            kl_weight=self.kl_weight,
            exec_codomain=self.exec_codomain,
            is_orthogonal_friendly=self.is_orthogonal_friendly,
            rounding=mode,
            is_adjoint=self.is_adjoint,
        )

    def codec_structure(self) -> CodecStructure:
        sc = _ATOM_TO_STORAGE.get(self.kind)
        if sc is not None and sc in STORAGE_CODEC_STRUCTURES:
            return STORAGE_CODEC_STRUCTURES[sc]
        return CodecStructure(
            bpe_payload=self.bpe,
            block_elems=1 if self.kind == AtomKind.FP32 else 64,
            k_align=1 if self.kind == AtomKind.FP32 else 64,
            basis_ops_per_elem=0.0,
            unpack_ops_by_operand=((HwOperand.F32, 0.0), (HwOperand.BF16, 1.0)),
            pack_ops_per_elem=0.0,
        )


_ATOM_TO_STORAGE: dict[AtomKind, StorageCodec] = {
    AtomKind.INT4: StorageCodec.HAD_INT4,
    AtomKind.INT6: StorageCodec.HAD_INT6,
    AtomKind.INT8: StorageCodec.HAD_INT8,
    AtomKind.FP4_E2M1: StorageCodec.NVFP4,
    AtomKind.FP8_E4M3: StorageCodec.MXFP8,
    AtomKind.LUT4_16: StorageCodec.LUT4_16,
    AtomKind.RVQ_27B: StorageCodec.RVQ_27B,
    AtomKind.BF16: StorageCodec.BF16,
    AtomKind.ZERO: StorageCodec.ZERO,
    AtomKind.STREAM_LUT_I8: StorageCodec.STREAM_LUT_I8,
}


# Empirically calibrated FP32-referenced atomic leaves (data-only distortion, hardware-free).
# Dense BF16/FP16 are intentionally excluded from weight synthesis; ATOM_WIRE_BF16 is used
# exclusively for KV hot windows and uncompressed collective wire baselines.
ATOM_WIRE_BF16 = CodecAtom(
    kind=AtomKind.BF16,
    bpe=16.00,
    snr_db=48.0,
    kl_weight=0.0,
    exec_codomain=ExecCodomain.MPP_F16,
    is_orthogonal_friendly=False,
)
ATOM_FP32 = CodecAtom(
    kind=AtomKind.FP32,
    bpe=32.00,
    snr_db=140.0,
    kl_weight=0.0,
    exec_codomain=ExecCodomain.SIMD_GEMV,
    is_orthogonal_friendly=False,
)
ATOM_INT8 = CodecAtom(
    kind=AtomKind.INT8,
    bpe=8.25,
    snr_db=45.8,
    kl_weight=0.000562,
    exec_codomain=ExecCodomain.MPP_I8,
)
ATOM_INT6 = CodecAtom(
    kind=AtomKind.INT6,
    bpe=6.25,
    snr_db=34.5,
    kl_weight=0.007092,
    exec_codomain=ExecCodomain.MPP_I8,
)
ATOM_INT4 = CodecAtom(
    kind=AtomKind.INT4,
    bpe=4.25,
    snr_db=21.7,
    kl_weight=0.115249,
    exec_codomain=ExecCodomain.MPP_I8,
)
ATOM_LUT4_16 = CodecAtom(
    kind=AtomKind.LUT4_16,
    bpe=4.25,
    snr_db=24.6,
    kl_weight=0.032000,
    exec_codomain=ExecCodomain.MPP_F16,
    is_orthogonal_friendly=True,
)
ATOM_RVQ_27B = CodecAtom(
    kind=AtomKind.RVQ_27B,
    bpe=3.75,
    snr_db=21.2,
    kl_weight=0.055000,
    exec_codomain=ExecCodomain.ADC_LUT,
    is_orthogonal_friendly=False,
)
ATOM_FP8_E4M3 = CodecAtom(
    kind=AtomKind.FP8_E4M3,
    bpe=8.25,
    snr_db=33.2,
    kl_weight=0.007179,
    exec_codomain=ExecCodomain.MPP_F16,
    is_orthogonal_friendly=False,
)
ATOM_FP4_E2M1 = CodecAtom(
    kind=AtomKind.FP4_E2M1,
    bpe=4.50,
    snr_db=22.6,
    kl_weight=0.106946,
    exec_codomain=ExecCodomain.MPP_F16,
    is_orthogonal_friendly=False,
)
# Measure-zero / NullSupport atom: 0 payload bytes on DRAM and wire regardless of nominal frontend precision.
ATOM_ZERO = CodecAtom(
    kind=AtomKind.ZERO,
    bpe=0.0,
    snr_db=140.0,
    kl_weight=0.0,
    exec_codomain=ExecCodomain.MPP_I8,
    is_orthogonal_friendly=True,
)


class ScaleFmt(IntEnum):
    """Per-block or per-row scale tensor format orthogonal to terminal atom."""

    NONE = 0
    BLK64_FP16 = 1
    BLK16_FP8_E4M3 = 2
    BLK32_E8M0 = 3
    BLK64_FP16_ZP = 4
    PER_ROW_FP32 = 5


# Canonical signed dyadic 4-entry int8 codebook ({-64, 0, +32, +64})
# representing minimal halving/doubling/noop/zeroing discrete multiplicative algebra.
DYADIC_LUT2_I8: tuple[int, int, int, int] = (-64, 0, 32, 64)


@dataclass(frozen=True)
class StreamLutCode(_MicroIRMixin):
    """Bit-width-independent SRAM/SIMD-register LUT codec feeding INT8@INT8 NAX.

    Decouples streaming LUT / VQ / lattice / rANS coding from fixed bit-widths:
    any ``bits_per_index`` in ``{1, 2, 3, 4, 6}`` decodes from threadgroup SRAM or
    SIMD-lane ``simd_shuffle`` tables directly into ``int8`` inside the GF(2)^6
    FWHT-64 basis so per-row scales factor outside the inner K-loop (unlocking
    122-139 dTOPS ``dv_i8_tg_i8_i32_v2`` INT8@INT8 NAX on M5 Ultra).
    """

    bits_per_index: int = 2
    group_dim: int = 1
    stages: int = 1
    codebook_codomain: str = "int8"  # "int8" (MPP_I8 NAX) | "f32"
    dyadic_default: bool = True
    lattice_coset: str | None = None  # None | "e8" | "d8" | "d4"
    entropy_wrap: str | None = None  # None | "mealy_rans" | "rans"
    block_size: int = 64
    scale_fmt: ScaleFmt = ScaleFmt.PER_ROW_FP32
    is_adjoint: bool = False

    def __post_init__(self) -> None:
        if self.bits_per_index not in (1, 2, 3, 4, 6):
            raise ValueError(f"StreamLutCode bits_per_index must be in (1,2,3,4,6), got {self.bits_per_index}")
        if self.group_dim not in (1, 2, 4, 8):
            raise ValueError(f"StreamLutCode group_dim must be in (1,2,4,8), got {self.group_dim}")
        if self.stages < 1 or self.stages > 4:
            raise ValueError(f"StreamLutCode stages must be in 1..4, got {self.stages}")
        if self.codebook_codomain not in ("int8", "f32"):
            raise ValueError(f"Unsupported codebook_codomain: {self.codebook_codomain!r}")
        if self.lattice_coset not in (None, "e8", "d8", "d4"):
            raise ValueError(f"Unsupported lattice_coset: {self.lattice_coset!r}")
        if self.entropy_wrap not in (None, "mealy_rans", "rans"):
            raise ValueError(f"Unsupported entropy_wrap: {self.entropy_wrap!r}")

    @property
    def lut_entries(self) -> int:
        return 1 << int(self.bits_per_index)

    @property
    def metal4_kernel_name(self) -> str:
        if self.stages == 2:
            return "mg_wcodec_stream_lut_rvq2_i8_nax_64"
        return "mg_wcodec_stream_lut_i8_nax_64"

    @property
    def metal4_helper_names(self) -> tuple[str, ...]:
        helpers: list[str] = []
        if self.stages == 2:
            helpers.append("mg_wcodec_dual_rvq_unpack_i8")
        elif self.stages == 4:
            helpers.append("mg_wcodec_dual_rvq4_unpack_i8")
        if self.lattice_coset in ("e8", "d8"):
            helpers.append("mg_wcodec_lattice_e8_unpack_i8")
        elif self.lattice_coset == "d4":
            helpers.append("mg_wcodec_lattice_d4_unpack_i8")
        if self.entropy_wrap == "mealy_rans":
            helpers.append("mg_wcodec_mealy_rans_decode_i8")
        elif self.entropy_wrap == "rans":
            helpers.append("mg_wcodec_rans_decode_i8")
        return tuple(helpers)

    @property
    def effective_rate_bpe(self) -> float:
        raw = float(self.bits_per_index * self.stages) / float(self.group_dim)
        if self.entropy_wrap == "mealy_rans":
            raw *= 0.85
        elif self.entropy_wrap == "rans":
            raw *= 0.90
        scale_bpe = 0.0 if self.scale_fmt in (ScaleFmt.NONE, ScaleFmt.PER_ROW_FP32) else (16.0 / max(1, self.block_size))
        if self.lattice_coset in ("e8", "d8"):
            coset_bpe = 1.0 / float(max(8, self.group_dim))
        elif self.lattice_coset == "d4":
            coset_bpe = 1.0 / float(max(4, self.group_dim))
        else:
            coset_bpe = 0.0
        return raw + scale_bpe + coset_bpe

    @property
    def estimated_snr_db(self) -> float:
        r = max(0.5, float(self.bits_per_index * self.stages) / float(self.group_dim))
        # Lloyd-Max Gaussian optimal distortion scaling (~5.6 dB/bit) + lattice shaping gain
        shaping_db = (
            1.4
            if self.lattice_coset == "e8"
            else (0.8 if self.lattice_coset == "d8" else (0.5 if self.lattice_coset == "d4" else 0.0))
        )
        dyadic_penalty = 1.2 if (self.dyadic_default and self.bits_per_index <= 2 and self.stages == 1) else 0.0
        return max(6.0, 6.02 * r - 1.2 + shaping_db - dyadic_penalty)

    @property
    def exec_codomain(self) -> ExecCodomain:
        return ExecCodomain.MPP_I8 if self.codebook_codomain == "int8" else ExecCodomain.MPP_F16

    def codec_structure(self) -> CodecStructure:
        bpe = self.effective_rate_bpe
        unpack_i8 = 1.2 + 0.35 * float(self.stages) + (0.8 if self.entropy_wrap else 0.0)
        lut_bytes = self.lut_entries * self.group_dim * self.stages * (1 if self.codebook_codomain == "int8" else 4)
        return CodecStructure(
            bpe_payload=bpe,
            block_elems=self.block_size,
            k_align=self.block_size,
            basis_ops_per_elem=18.0,
            unpack_ops_by_operand=(
                (HwOperand.I8, unpack_i8),
                (HwOperand.BF16, unpack_i8 + 2.0),
                (HwOperand.F16, unpack_i8 + 2.0),
            ),
            pack_ops_per_elem=14000.0,
            sram_lut_bytes=max(4, lut_bytes),
            requires_aot=True,
            supports_had_passthrough=True,
            load_efficiency=0.97,
            store_efficiency=0.85,
        )

    def label(self) -> str:
        s_tag = f"x{self.stages}" if self.stages > 1 else ""
        d_tag = f"v{self.group_dim}" if self.group_dim > 1 else ""
        lat = f"+{self.lattice_coset}" if self.lattice_coset else ""
        ent = f"+{self.entropy_wrap}" if self.entropy_wrap else ""
        adj = "^T" if self.is_adjoint else ""
        return f"stream_lut{self.bits_per_index}b{s_tag}{d_tag}_{self.codebook_codomain}{lat}{ent}{adj}"


@dataclass(frozen=True)
class DiagonalGauge(_MicroIRMixin):
    """SmoothQuant / AWQ-style diagonal gauge W' = W D, X' = X D^{-1}.

    When ``folded_into_norm=True``, D^{-1} is absorbed into the preceding
    RMSNorm/LayerNorm weight gamma at +0.00 bpe and +0.00 us runtime cost,
    equalizing activation/weight dynamic ranges before OrthoWrap or BlockSplitSum.
    """

    inner: CodecExpr
    alpha: float = 0.5
    folded_into_norm: bool = True

    def label(self) -> str:
        tag = "DiagFold" if self.folded_into_norm else "DiagScale"
        return f"{tag}({self.inner.label()})"


@dataclass(frozen=True)
class OrthoWrap(_MicroIRMixin):
    """Orthogonal basis whitening wrapper: U @ x before inner CodecExpr."""

    basis: OrthoBasis
    inner: CodecExpr
    is_transposed: bool = False

    def label(self) -> str:
        if self.basis == IDENTITY_BASIS:
            return self.inner.label()
        t_suf = "^T" if self.is_transposed else ""
        return f"FWHT64{t_suf}({self.inner.label()})"


@dataclass(frozen=True)
class SparseOutlierSplit(_MicroIRMixin):
    """Per-block sparse top-k outlier extraction: k_outliers in `outlier`, rest in `bulk`."""

    k_outliers: int
    block_size: int
    outlier: CodecExpr
    bulk: CodecExpr
    meta_bits_per_block: float | None = None

    @property
    def effective_meta_bits_per_block(self) -> float:
        if self.meta_bits_per_block is not None:
            return float(self.meta_bits_per_block)
        val_bits = 16.0
        if isinstance(self.outlier, CodecAtom):
            if self.outlier.kind == AtomKind.FP32:
                val_bits = 32.0
            elif self.outlier.kind in (AtomKind.INT8, AtomKind.FP8_E4M3):
                val_bits = 8.0
            else:
                val_bits = 16.0
        return float(max(0, self.k_outliers)) * (8.0 + val_bits)

    def label(self) -> str:
        return f"SparseTop{self.k_outliers}[{self.outlier.label()}+{self.bulk.label()}]"


@dataclass(frozen=True)
class BlockStratum:
    """One disjoint coordinate/tile stratum inside a recursive BlockSplitSum."""

    name: str
    width: int
    codec: CodecExpr


@dataclass(frozen=True)
class BlockSplitSum(_MicroIRMixin):
    """Recursive direct-sum partition X = (+) P_s^T Q_s(P_s X) over arbitrary nested CodecExprs."""

    strata: tuple[BlockStratum, ...]
    perm_indices: tuple[int, ...] = ()
    k_total: int = 0
    is_adjoint: bool = False

    def label(self) -> str:
        parts = [f"{s.name}:{s.width}@{s.codec.label()}" for s in self.strata if s.width > 0]
        adj = "^T" if self.is_adjoint else ""
        return f"BlockSplit{adj}(" + " ⊕ ".join(parts) + ")"


@dataclass(frozen=True)
class SubspaceSplitSum(_MicroIRMixin):
    """Low-rank exact subspace projection + arbitrary CodecExpr on orthogonal complement."""

    rank_r: int
    k_total: int
    subspace: CodecExpr
    complement: CodecExpr
    is_adjoint: bool = False

    def label(self) -> str:
        adj = "^T" if self.is_adjoint else ""
        return f"Subspace{adj}(r={self.rank_r}@{self.subspace.label()} ⊕ {self.complement.label()})"


@dataclass(frozen=True)
class ResidualCode(_MicroIRMixin):
    """Recursive multi-stage static residual codec: W ≈ g * (Q_base(W) + Q_res(W - Q_base(W))).

    When `rank_r > 0`, `residual` encodes a rank-`r` spectral factor (U_r @ V_r^T) of the
    quantization defect `R = W - Q_base(W)`, annihilating Fisher-aligned outlier bias in
    `O(r*(N+K))` parameters (~0.1–0.3 bpe). When `mmse_gauge=True`, folds the exact
    Hilbert-projection gain `g = <W, W_hat> / ||W_hat||^2` so `<W - g*W_hat, g*W_hat> == 0`.
    """

    base: CodecExpr
    residual: CodecExpr
    rank_r: int = 0
    n_total: int = 0
    k_total: int = 0
    mmse_gauge: bool = True
    is_adjoint: bool = False

    def label(self) -> str:
        g = "MMSE·" if self.mmse_gauge else ""
        adj = "^T" if self.is_adjoint else ""
        if self.rank_r > 0:
            return f"{g}Residual{adj}({self.base.label()} ⊕ LR[r={self.rank_r}@{self.residual.label()}])"
        return f"{g}Residual{adj}({self.base.label()} ⊕ {self.residual.label()})"


@dataclass(frozen=True)
class RecurrentCarryCodec(_MicroIRMixin):
    """Recurrently-typed ΣΔ error-feedback product state H_t = (c_t, ξ_t) ∈ C_base × C_carry.

    Applies uniformly to ANY gated affine recurrence `h_{t+1} = a_t ⊙ h_t + u_t`:
      - Pre-Norm ResNets / MTP drafters: a_t ≡ 1
      - minGRU filtering probes: a_t = 1 - z_t
      - Diagonal SSM / EMA filters: a_t = exp(-Δ_t α)

    By Theorem 3 (`design/rate-distortion-resnet-fixed-points.md`), updating
    `s = a_t * (h_base + h_carry) + u_t; h_base' = Q_base(s); h_carry' = Q_carry(s - h_base')`
    telescopes first-order quantization bias identically (`h̃_T - h_T = -ξ_T`) and
    yields additive effective mantissa precision `b_base + b_carry` without dense FP32.
    """

    base: CodecExpr
    carry: CodecExpr
    decay_aware: bool = True
    block_size: int = 64
    is_adjoint: bool = False

    def label(self) -> str:
        mode = "DecayΣΔ" if self.decay_aware else "ΣΔ"
        adj = "^T" if self.is_adjoint else ""
        return f"{mode}{adj}({self.base.label()} × carry:{self.carry.label()})"


@dataclass(frozen=True)
class KVCacheCodec(_MicroIRMixin):
    """First-class KV-cache domain combinator for arbitrary per-layer attention geometries.

    Supports every KV topology without model-specific special cases:
      - ``kv_mode="standard"`` (default, ``kv_storage_factor=1.0``): separate K & V caches
        (Qwen2.5/3, Llama, standard Gemma, Inkling sliding layers).
      - ``kv_mode="tied_kv"`` / ``key_value_tied=True`` (``kv_storage_factor=0.5``):
        shared K=V global layers (Gemma-4 global, Inkling-2 global).
      - ``kv_mode="mla_latent"`` (``kv_storage_factor=(d_c + d_rope)/(2*H_kv*d_head)``):
        DeepSeek V3 / V4.1 / Flash / 1017 compressed latent KV + decoupled RoPE key.
      - ``window_len > 0``: sliding-window attention bounded to ``min(max_seq_len, window_len)``.
      - ``basis_hoisted_qk=True``: Q is FWHT-rotated once so K dots execute in the Hadamard
        domain without per-token inverse FWHT64 decode overhead.
    """

    hot: CodecExpr
    cold: CodecExpr
    hot_window: int = 128
    max_seq_len: int = 4096
    key_value_tied: bool = False
    preserve_sink: int = 4
    kv_mode: str = "standard"  # "standard" | "tied_kv" | "mla_latent" | "sliding"
    kv_storage_factor: float | None = None
    window_len: int = 0
    basis_hoisted_qk: bool = True
    is_adjoint: bool = False

    @property
    def effective_seq_len(self) -> int:
        if self.window_len > 0:
            return min(max(1, int(self.max_seq_len)), int(self.window_len))
        return max(1, int(self.max_seq_len))

    @property
    def effective_storage_factor(self) -> float:
        if self.kv_storage_factor is not None:
            return max(0.0, float(self.kv_storage_factor))
        if self.key_value_tied or self.kv_mode == "tied_kv":
            return 0.5
        return 1.0

    @property
    def hot_fraction(self) -> float:
        return min(1.0, float(self.hot_window + self.preserve_sink) / float(self.effective_seq_len))

    def label(self) -> str:
        sf = self.effective_storage_factor
        if self.kv_mode == "mla_latent":
            tag = f"MLA[{sf:.3f}x]·"
        elif self.key_value_tied or self.kv_mode == "tied_kv" or abs(sf - 0.5) < 1e-6:
            tag = "K=V·"
        elif self.window_len > 0 or self.kv_mode == "sliding":
            tag = f"SW[{self.effective_seq_len}]·"
        else:
            tag = "KV·"
        adj = "^T" if self.is_adjoint else ""
        return f"{tag}{adj}(hot[{self.hot_window}]:{self.hot.label()} | cold:{self.cold.label()})"


@dataclass(frozen=True)
class WireCodecExpr(_MicroIRMixin):
    """First-class collective wire domain combinator over physical fabric links.

    Couples a payload ``CodecExpr`` with the runtime-evaluable physical link cut
    ``(link_gbs, latency_us)`` and transport mode (``pipelined``, ``in_switch_reduce``,
    ``error_feedback``), deriving encode/wire/decode latency purely from ``NodeArch``.
    """

    payload: CodecExpr
    link_gbs: float = 10.0
    latency_us: float = 1.5
    pipelined: bool = True
    in_switch_reduce: bool = False
    error_feedback: bool = False
    is_adjoint: bool = False

    def label(self) -> str:
        ef = "+EF" if self.error_feedback else ""
        sw = "+SW" if self.in_switch_reduce else ""
        adj = "^T" if self.is_adjoint else ""
        return f"Wire{adj}({self.payload.label()}{ef}{sw}@{self.link_gbs:.1f}GB/s)"


CodecExpr = (
    CodecAtom
    | StreamLutCode
    | DiagonalGauge
    | OrthoWrap
    | SparseOutlierSplit
    | BlockSplitSum
    | SubspaceSplitSum
    | ResidualCode
    | RecurrentCarryCodec
    | KVCacheCodec
    | WireCodecExpr
)


@dataclass(frozen=True)
class UnwrappedCodecExpr:
    """Canonical decomposition of outer ``DiagonalGauge`` and ``OrthoWrap`` transforms."""

    core: CodecExpr
    gauges: tuple[DiagonalGauge, ...]
    ortho_bases: tuple[OrthoBasis, ...]
    ortho_wraps: tuple[OrthoWrap, ...]
    outer_to_inner: tuple[DiagonalGauge | OrthoWrap, ...]


def unwrap_codec_transforms(expr: CodecExpr) -> UnwrappedCodecExpr:
    """Peel all outer ``DiagonalGauge`` and ``OrthoWrap`` wrappers in outer-to-inner order."""
    gauges: list[DiagonalGauge] = []
    ortho_bases: list[OrthoBasis] = []
    ortho_wraps: list[OrthoWrap] = []
    outer_to_inner: list[DiagonalGauge | OrthoWrap] = []
    cur: CodecExpr = expr
    while isinstance(cur, (DiagonalGauge, OrthoWrap)):
        outer_to_inner.append(cur)
        if isinstance(cur, DiagonalGauge):
            gauges.append(cur)
        else:
            ortho_wraps.append(cur)
            ortho_bases.append(cur.basis)
        cur = cur.inner
    return UnwrappedCodecExpr(
        core=cur,
        gauges=tuple(gauges),
        ortho_bases=tuple(ortho_bases),
        ortho_wraps=tuple(ortho_wraps),
        outer_to_inner=tuple(outer_to_inner),
    )


@dataclass(frozen=True)
class OperatorMoments:
    """Local O(NK) distortion moments separating coherent bias from unbiased variance."""

    bpe: float
    bias_rms: float
    variance_eps: float
    cross_layer_rho: float
    lyapunov_shift: float
    snr_db: float

    def analytical_kl(
        self,
        *,
        depth_L: int = 1,
        temperature: float = 0.7,
        kappa_bias: float = 18.0,
        kappa_var: float = 14.0,
    ) -> float:
        """Theorem 2 closed-form on-policy KL bound at depth L and temperature T > 0."""
        t = max(float(temperature), 0.05)
        L = max(1, int(depth_L))
        # Coherent bias scales with max(0, rho_bar * L); antithetic bases drive rho_bar <= 0!
        coherent_factor = max(0.0, self.cross_layer_rho * float(L))
        bias_term = kappa_bias * coherent_factor * (self.bias_rms * self.bias_rms)
        var_term = kappa_var * self.variance_eps
        return (bias_term + var_term) / (2.0 * t * t)

    def lyapunov_stable(self, max_shift: float = 0.015) -> bool:
        return self.lyapunov_shift <= float(max_shift)


# ---- Compositional Catamorphisms over CodecExpr ----

def effective_bpe(expr: CodecExpr) -> float:
    """Exact storage bits-per-element by structural recursion."""
    if isinstance(expr, CodecAtom):
        return expr.bpe
    if isinstance(expr, StreamLutCode):
        return expr.effective_rate_bpe
    if isinstance(expr, DiagonalGauge):
        # Folded into preceding RMSNorm weight gamma -> +0.00 bpe!
        return effective_bpe(expr.inner)
    if isinstance(expr, OrthoWrap):
        return effective_bpe(expr.inner)
    if isinstance(expr, SparseOutlierSplit):
        # Per-block sparse top-k metadata: k * (idx_bits + outlier_val_bits) / block_size
        return effective_bpe(expr.bulk) + (expr.effective_meta_bits_per_block / max(1, expr.block_size))
    if isinstance(expr, BlockSplitSum):
        tot = sum(s.width for s in expr.strata)
        if tot <= 0:
            return 0.0
        return sum(s.width * effective_bpe(s.codec) for s in expr.strata) / float(tot)
    if isinstance(expr, SubspaceSplitSum):
        if expr.k_total <= 0:
            return 0.0
        f_sub = min(1.0, float(expr.rank_r) / float(expr.k_total))
        return f_sub * effective_bpe(expr.subspace) + (1.0 - f_sub) * effective_bpe(expr.complement)
    if isinstance(expr, ResidualCode):
        b_base = effective_bpe(expr.base)
        b_res = effective_bpe(expr.residual)
        if expr.rank_r > 0 and expr.n_total > 0 and expr.k_total > 0:
            frac = float(expr.rank_r * (expr.n_total + expr.k_total)) / float(expr.n_total * expr.k_total)
            return b_base + frac * b_res
        return b_base + b_res
    if isinstance(expr, RecurrentCarryCodec):
        return effective_bpe(expr.base) + effective_bpe(expr.carry)
    if isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        raw = hf * effective_bpe(expr.hot) + (1.0 - hf) * effective_bpe(expr.cold)
        return raw * expr.effective_storage_factor
    if isinstance(expr, WireCodecExpr):
        return effective_bpe(expr.payload)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def _leaf_moments(
    expr: CodecExpr,
    *,
    tensor_moments: TensorMoments | None = None,
    inside_basis: bool = False,
    inside_sparse_k: int = 0,
    partner_bases: Sequence[OrthoBasis] | None = None,
) -> tuple[float, float, float, float]:
    """Return `(bias_rms, variance_eps, cross_layer_rho, lyapunov_shift)` by structural recursion."""
    if isinstance(expr, CodecAtom):
        eps = 10.0 ** (-expr.snr_db / 10.0)
        ldlq_var_mult = 0.48 if expr.rounding == RoundingMode.LDLQ_HESSIAN else 1.0
        ldlq_bias_mult = 0.58 if expr.rounding == RoundingMode.LDLQ_HESSIAN else 1.0
        tail_mult = 1.0
        if tensor_moments is not None and expr.kind not in (AtomKind.FP32, AtomKind.BF16):
            peak_r2, e_top = tensor_moments.lookup(rotated=inside_basis, k_outliers=inside_sparse_k)
            tail_mult = max(0.15, (peak_r2 / 7.3) * (1.0 - e_top))
        if expr.kind == AtomKind.ZERO:
            return (0.0, 0.0, 0.0, 0.0)
        if expr.kind == AtomKind.FP32:
            return (0.0, 1e-14, 0.0, 0.0)
        if expr.kind == AtomKind.BF16:
            return (0.0, 1e-5, 0.0, 0.0)
        if expr.kind in (AtomKind.FP4_E2M1, AtomKind.FP8_E4M3):
            b_rms = math.sqrt(eps * tail_mult) * (0.48 if expr.kind == AtomKind.FP4_E2M1 else 0.34) * ldlq_bias_mult
            rho = 0.45 if expr.kind == AtomKind.FP4_E2M1 else 0.30
            lyap = (0.018 if expr.kind == AtomKind.FP4_E2M1 else 0.006) * ldlq_bias_mult * math.sqrt(tail_mult)
            return (b_rms, eps * 0.85 * ldlq_var_mult * tail_mult, rho, lyap)
        if expr.kind == AtomKind.LUT4_16:
            b_rms = math.sqrt(eps * tail_mult) * 0.09 * ldlq_bias_mult
            return (b_rms, eps * ldlq_var_mult * tail_mult, 0.10, 0.0028 * math.sqrt(eps * tail_mult) * 10.0 * ldlq_bias_mult)
        if expr.kind == AtomKind.RVQ_27B:
            b_rms = math.sqrt(eps * tail_mult) * 0.12 * ldlq_bias_mult
            return (b_rms, eps * ldlq_var_mult * tail_mult, 0.12, 0.0035 * math.sqrt(eps * tail_mult) * 10.0 * ldlq_bias_mult)
        b_rms = math.sqrt(eps * tail_mult) * 0.14 * ldlq_bias_mult
        return (b_rms, eps * ldlq_var_mult * tail_mult, 0.15, 0.004 * math.sqrt(eps * tail_mult) * 10.0 * ldlq_bias_mult)
    if isinstance(expr, StreamLutCode):
        eps = 10.0 ** (-expr.estimated_snr_db / 10.0)
        tail_mult = 1.0
        if tensor_moments is not None:
            peak_r2, e_top = tensor_moments.lookup(rotated=inside_basis, k_outliers=inside_sparse_k)
            tail_mult = max(0.15, (peak_r2 / 7.3) * (1.0 - e_top))
        b_rms = math.sqrt(eps * tail_mult) * 0.10
        return (b_rms, eps * tail_mult, 0.10, 0.003 * math.sqrt(eps * tail_mult) * 10.0)
    if isinstance(expr, DiagonalGauge):
        b_in, eps_in, rho_in, lyap_in = _leaf_moments(
            expr.inner,
            tensor_moments=tensor_moments,
            inside_basis=inside_basis,
            inside_sparse_k=inside_sparse_k,
            partner_bases=partner_bases,
        )
        return (b_in * 0.65, eps_in * 0.72, rho_in * 0.75, lyap_in * 0.60)
    if isinstance(expr, OrthoWrap):
        rot_here = expr.basis != IDENTITY_BASIS
        b_in, eps_in, rho_in, lyap_in = _leaf_moments(
            expr.inner,
            tensor_moments=tensor_moments,
            inside_basis=rot_here,
            inside_sparse_k=inside_sparse_k,
            partner_bases=partner_bases,
        )
        if expr.basis == IDENTITY_BASIS and isinstance(expr.inner, CodecAtom) and expr.inner.is_orthogonal_friendly:
            if tensor_moments is None:
                return (b_in * 2.0, eps_in * 3.162, max(rho_in, 0.40), lyap_in * 2.5)
            return (b_in * 1.4, eps_in * 1.5, max(rho_in, 0.40), lyap_in * 1.6)
        uncancelled_rho = min(rho_in, 0.12)
        if expr.basis.kind == OrthoKind.RADEMACHER_FWHT and partner_bases:
            eff_rho = verify_antithetic_pair_correlation(
                expr.basis, partner_bases, base_rho=uncancelled_rho
            )
        else:
            eff_rho = uncancelled_rho
        return (b_in * 0.55, eps_in, eff_rho, lyap_in * 0.45)
    if isinstance(expr, SparseOutlierSplit):
        b_o, eps_o, rho_o, lyap_o = _leaf_moments(expr.outlier)
        if tensor_moments is not None:
            b_b, eps_b, rho_b, lyap_b = _leaf_moments(
                expr.bulk,
                tensor_moments=tensor_moments,
                inside_basis=inside_basis,
                inside_sparse_k=expr.k_outliers,
                partner_bases=partner_bases,
            )
            _, e_top = tensor_moments.lookup(
                rotated=inside_basis or _expr_has_basis(expr.bulk), k_outliers=expr.k_outliers
            )
            out_cut = max(0.10, 1.0 - 0.42 * expr.k_outliers)
            return (
                b_b * out_cut + e_top * b_o,
                eps_b + e_top * eps_o,
                min(rho_b, 0.06) + e_top * rho_o,
                lyap_b * out_cut + e_top * lyap_o,
            )
        b_b, eps_b, rho_b, lyap_b = _leaf_moments(
            expr.bulk, inside_basis=inside_basis, partner_bases=partner_bases
        )
        k_frac = min(0.85, 0.22 * expr.k_outliers)
        out_cut = max(0.15, 1.0 - 0.38 * expr.k_outliers)
        return (
            b_b * out_cut + k_frac * b_o,
            (1.0 - k_frac) * eps_b + k_frac * eps_o,
            min(rho_b, 0.08) + k_frac * rho_o,
            lyap_b * out_cut + k_frac * lyap_o,
        )
    if isinstance(expr, BlockSplitSum):
        tot = max(1, sum(s.width for s in expr.strata))
        b_acc = eps_acc = rho_acc = lyap_acc = 0.0
        for s in expr.strata:
            if s.width <= 0:
                continue
            w = float(s.width) / float(tot)
            bs, es, rs, ls = _leaf_moments(s.codec, partner_bases=partner_bases)
            b_acc += w * bs
            eps_acc += w * es
            rho_acc += w * rs
            lyap_acc += w * ls
        return (b_acc, eps_acc, rho_acc, lyap_acc)
    if isinstance(expr, SubspaceSplitSum):
        f_sub = min(1.0, float(expr.rank_r) / max(1.0, float(expr.k_total)))
        bs, es, rs, ls = _leaf_moments(expr.subspace, partner_bases=partner_bases)
        bc, ec, rc, lc = _leaf_moments(expr.complement, partner_bases=partner_bases)
        # Capturing the top-r singular subspace cuts coherent bias & Lyapunov shift dramatically
        return (
            f_sub * bs + (1.0 - f_sub) * bc * 0.25,
            f_sub * es + (1.0 - f_sub) * ec,
            rc * 0.25,
            f_sub * ls + (1.0 - f_sub) * lc * 0.20,
        )
    if isinstance(expr, ResidualCode):
        b_b, eps_b, rho_b, lyap_b = _leaf_moments(expr.base, partner_bases=partner_bases)
        b_r, eps_r, rho_r, lyap_r = _leaf_moments(expr.residual, partner_bases=partner_bases)
        # Second-stage residual code encodes R = W - Q_base(W): variance multiplies by residual distortion!
        if expr.rank_r > 0:
            # Marchenko-Pastur top-r capture of nearly isotropic residual noise scales as ~3*r/min(N,K),
            # while coherent low-rank bias / Lyapunov drift drops faster with rank_r.
            d_min = (
                float(min(expr.n_total, expr.k_total))
                if (expr.n_total > 0 and expr.k_total > 0)
                else 2048.0
            )
            var_cap = min(0.35, 3.0 * float(expr.rank_r) / max(1.0, d_min))
            bias_cap = min(0.75, 0.15 + 0.015 * expr.rank_r)
            b_eff = b_b * (1.0 - bias_cap) + b_r * bias_cap
            eps_eff = eps_b * (1.0 - var_cap) + eps_b * eps_r * var_cap
            lyap_eff = lyap_b * (1.0 - bias_cap) + lyap_r * bias_cap
        else:
            b_eff = b_b * math.sqrt(max(eps_r, 1e-12)) + b_r * math.sqrt(max(eps_b, 1e-12))
            eps_eff = eps_b * eps_r
            lyap_eff = lyap_b * math.sqrt(max(eps_r, 1e-12))
        if expr.mmse_gauge:
            b_eff *= 0.60
            lyap_eff *= 0.50
        return (b_eff, eps_eff, min(rho_b, rho_r) * 0.35, lyap_eff)
    if isinstance(expr, RecurrentCarryCodec):
        # Theorem 3: ΣΔ carry telescopes first-order bias identically -> second-order carry error only!
        _, eps_b, _, _ = _leaf_moments(expr.base)
        b_c, eps_c, _, lyap_c = _leaf_moments(expr.carry)
        eps_2nd = eps_b * eps_c
        return (b_c * math.sqrt(max(eps_b, 1e-12)), eps_2nd, 0.0, lyap_c * math.sqrt(max(eps_b, 1e-12)))
    if isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        bh, eh, rh, lh = _leaf_moments(expr.hot)
        bc, ec, rc, lc = _leaf_moments(expr.cold)
        # Sink preservation suppresses coherent attention-score drift across heads.
        sink_cut = 0.65 if expr.preserve_sink >= 4 else 1.0
        return (
            hf * bh + (1.0 - hf) * bc * sink_cut,
            hf * eh + (1.0 - hf) * ec,
            min(0.05, hf * rh + (1.0 - hf) * rc * 0.5),
            hf * lh + (1.0 - hf) * lc * sink_cut,
        )
    if isinstance(expr, WireCodecExpr):
        bp, ep, rp, lp = _leaf_moments(expr.payload)
        if expr.error_feedback:
            return (bp * 0.35, ep * 0.65, 0.0, lp * 0.30)
        return (bp, ep, rp, lp)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def _expr_has_basis(expr: CodecExpr) -> bool:
    cur: Any = expr
    while True:
        if isinstance(cur, DiagonalGauge):
            cur = cur.inner
        elif isinstance(cur, OrthoWrap):
            return cur.basis != IDENTITY_BASIS
        elif isinstance(cur, SparseOutlierSplit):
            cur = cur.bulk
        else:
            return False


def evaluate_operator_moments(
    expr: CodecExpr,
    *,
    channel_energies: Sequence[float] | None = None,
    tensor_moments: TensorMoments | None = None,
    partner_bases: Sequence[OrthoBasis] | None = None,
) -> OperatorMoments:
    """Compute local O(NK) bias/variance/Lyapunov moments for any recursive CodecExpr."""
    bpe = effective_bpe(expr)
    if isinstance(expr, BlockSplitSum) and channel_energies is not None and len(channel_energies) > 0:
        if expr.perm_indices and len(expr.perm_indices) == len(channel_energies):
            ordered = [float(channel_energies[i]) for i in expr.perm_indices]
        else:
            ordered = [float(x) for x in channel_energies]
        tot_e = max(sum(ordered), 1e-18)
        cursor = 0
        b2_acc = eps_acc = rho_acc = lyap_acc = 0.0
        for s in expr.strata:
            if s.width <= 0:
                continue
            seg_e = sum(ordered[cursor : cursor + s.width])
            cursor += s.width
            e_frac = seg_e / tot_e
            bs, es, rs, ls = _leaf_moments(
                s.codec, tensor_moments=tensor_moments, partner_bases=partner_bases
            )
            b2_acc += e_frac * (bs * bs)
            eps_acc += e_frac * es
            rho_acc += e_frac * rs
            lyap_acc += e_frac * ls
        b_rms = math.sqrt(max(b2_acc, 0.0))
        snr_db = 10.0 * math.log10(1.0 / max(eps_acc + b2_acc, 1e-30))
        return OperatorMoments(
            bpe=round(bpe, 3),
            bias_rms=b_rms,
            variance_eps=eps_acc,
            cross_layer_rho=rho_acc,
            lyapunov_shift=lyap_acc,
            snr_db=round(snr_db, 2),
        )
    b_rms, eps, rho, lyap = _leaf_moments(
        expr, tensor_moments=tensor_moments, partner_bases=partner_bases
    )
    snr_db = 10.0 * math.log10(1.0 / max(eps + b_rms * b_rms, 1e-30))
    return OperatorMoments(
        bpe=round(bpe, 3),
        bias_rms=b_rms,
        variance_eps=eps,
        cross_layer_rho=rho,
        lyapunov_shift=lyap,
        snr_db=round(snr_db, 2),
    )


def _leaf_noise_and_kl(expr: CodecExpr) -> tuple[float, float]:
    """Return `(relative_noise_variance_eps, analytical_kl_T1)` via local operator moments."""
    mom = evaluate_operator_moments(expr)
    return (mom.variance_eps + mom.bias_rms * mom.bias_rms, mom.analytical_kl(depth_L=3, temperature=1.0))


def _codec_expr_structure(expr: CodecExpr) -> CodecStructure:
    """Derive hardware-independent ``CodecStructure`` for a single-kernel ``CodecExpr``."""
    if isinstance(expr, DiagonalGauge):
        return _codec_expr_structure(expr.inner)
    if isinstance(expr, CodecAtom):
        return expr.codec_structure()
    if isinstance(expr, StreamLutCode):
        return expr.codec_structure()
    if isinstance(expr, OrthoWrap):
        base = _codec_expr_structure(expr.inner)
        return CodecStructure(
            bpe_payload=base.bpe_payload,
            block_elems=base.block_elems,
            k_align=base.k_align,
            header_bytes_fixed=base.header_bytes_fixed,
            basis_ops_per_elem=18.0 if expr.basis.is_hadamard else base.basis_ops_per_elem,
            unpack_ops_by_operand=base.unpack_ops_by_operand,
            pack_ops_per_elem=base.pack_ops_per_elem,
            sram_lut_bytes=base.sram_lut_bytes,
            requires_aot=base.requires_aot,
            supports_had_passthrough=expr.basis.is_hadamard or base.supports_had_passthrough,
            load_efficiency=base.load_efficiency,
            store_efficiency=base.store_efficiency,
        )
    if isinstance(expr, SparseOutlierSplit):
        sc = lower_atom_to_storage_codec(expr)
        if sc is not None and sc in STORAGE_CODEC_STRUCTURES:
            return STORAGE_CODEC_STRUCTURES[sc]
        bulk_s = _codec_expr_structure(expr.bulk)
        extra_ops = 1.5 * float(expr.k_outliers)
        return CodecStructure(
            bpe_payload=effective_bpe(expr),
            block_elems=expr.block_size,
            k_align=expr.block_size,
            basis_ops_per_elem=bulk_s.basis_ops_per_elem,
            unpack_ops_by_operand=tuple(
                (op, ops + extra_ops) for op, ops in bulk_s.unpack_ops_by_operand
            ),
            pack_ops_per_elem=bulk_s.pack_ops_per_elem + 3.0 * float(expr.k_outliers),
            sram_lut_bytes=bulk_s.sram_lut_bytes,
            requires_aot=bulk_s.requires_aot,
            supports_had_passthrough=bulk_s.supports_had_passthrough,
            load_efficiency=max(0.82, bulk_s.load_efficiency - 0.04),
            store_efficiency=max(0.80, bulk_s.store_efficiency - 0.05),
        )
    return CodecStructure(bpe_payload=effective_bpe(expr))


def evaluate_codec_expr(
    expr: CodecExpr,
    *,
    channel_energies: Sequence[float] | None = None,
    tensor_moments: TensorMoments | None = None,
    partner_bases: Sequence[OrthoBasis] | None = None,
    m: int = 8,
    n: int = 4096,
    k: int = 4096,
    bw_gbs: float | None = None,
    node_arch: str | NodeArch = M5_ULTRA_NODE,
    basis_hoisted: bool = True,
    depth_L: int = 3,
    temperature: float = 0.7,
) -> tuple[float, float, float, float]:
    """Compositional evaluation returning ``(bpe, snr_db, analytical_kl, predicted_us)``.

    Hardware latency is derived purely from ``NodeArch`` x ``CodecStructure``
    via ``hardware_model.derive_local_linear_cost`` (zero hardcoded M5 multipliers).
    """
    node = get_node_arch(node_arch)
    mom = evaluate_operator_moments(
        expr,
        channel_energies=channel_energies,
        tensor_moments=tensor_moments,
        partner_bases=partner_bases,
    )
    bpe = mom.bpe
    snr_db = mom.snr_db
    kl_val = mom.analytical_kl(depth_L=depth_L, temperature=temperature)

    if isinstance(expr, DiagonalGauge):
        _, _, _, t_in = evaluate_codec_expr(
            expr.inner,
            channel_energies=channel_energies,
            m=m,
            n=n,
            k=k,
            bw_gbs=bw_gbs,
            node_arch=node,
            basis_hoisted=basis_hoisted,
            depth_L=depth_L,
            temperature=temperature,
        )
        # Folded into preceding RMSNorm -> +0.0 us; unfolded -> one elementwise pass over X.
        if expr.folded_into_norm:
            t_us = t_in
        else:
            x_bytes = float(m) * float(k) * 4.0
            eff_bw = (bw_gbs if bw_gbs is not None else node.total_dram_bw_gbs) * node.mem_bw_efficiency
            t_us = t_in + node.launch_alpha_us + (x_bytes / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        eff_bw = (bw_gbs if bw_gbs is not None else node.total_dram_bw_gbs) * node.mem_bw_efficiency
        n_act = len(active)
        if n_act > 1:
            # CompiledCodecLinear lowers each stratum via:
            #   1) aten::index_select -> MG_OP_BLOCK_SPLIT_PACK gather (read+write m*w BF16 + launch)
            #   2) unhoisted per-stratum FWHT64 (cannot CSE across distinct sliced widths)
            #   3) per-stratum WCODEC_LINEAR matmul
            #   4) (n_act - 1) ELEMENTWISE output-add ops (read y + read part + write y + launch)
            gather_us = sum(
                node.launch_alpha_us + (float(m) * float(s.width) * 4.0 / (eff_bw * 1e9)) * 1e6
                for s in active
            )
            add_us = float(n_act - 1) * (
                node.launch_alpha_us + (float(m) * float(n) * 6.0 / (eff_bw * 1e9)) * 1e6
            )
            t_us = gather_us + add_us
        else:
            t_us = 0.0
        for s in active:
            _, _, _, ts = evaluate_codec_expr(
                s.codec,
                m=m,
                n=n,
                k=s.width,
                bw_gbs=bw_gbs,
                node_arch=node,
                basis_hoisted=(n_act == 1 and basis_hoisted),
                depth_L=depth_L,
                temperature=temperature,
            )
            t_us += ts
    elif isinstance(expr, SubspaceSplitSum):
        _, _, _, t_comp = evaluate_codec_expr(
            expr.complement,
            m=m,
            n=n,
            k=k,
            bw_gbs=bw_gbs,
            node_arch=node,
            basis_hoisted=basis_hoisted,
            depth_L=depth_L,
            temperature=temperature,
        )
        sub_struct = _codec_expr_structure(expr.subspace)
        # Project X onto rank-r subspace + reconstruct: [M, K]@[r, K]^T + [M, r]@[N, r]^T
        c_proj = derive_local_linear_cost(node, sub_struct, m, expr.rank_r, k, basis_hoisted=True)
        c_rec = derive_local_linear_cost(node, sub_struct, m, n, expr.rank_r, basis_hoisted=True)
        t_us = t_comp + c_proj.time_us + c_rec.time_us
    elif isinstance(expr, ResidualCode):
        _, _, _, t_base = evaluate_codec_expr(
            expr.base,
            m=m,
            n=n,
            k=k,
            bw_gbs=bw_gbs,
            node_arch=node,
            basis_hoisted=basis_hoisted,
            depth_L=depth_L,
            temperature=temperature,
        )
        if expr.rank_r > 0:
            res_struct = _codec_expr_structure(expr.residual)
            c_v = derive_local_linear_cost(node, res_struct, m, expr.rank_r, k, basis_hoisted=True)
            c_u = derive_local_linear_cost(node, res_struct, m, n, expr.rank_r, basis_hoisted=True)
            t_us = t_base + c_v.time_us + c_u.time_us
        else:
            _, _, _, t_res = evaluate_codec_expr(
                expr.residual,
                m=m,
                n=n,
                k=k,
                bw_gbs=bw_gbs,
                node_arch=node,
                basis_hoisted=basis_hoisted,
                depth_L=depth_L,
                temperature=temperature,
            )
            t_us = t_base + t_res
    elif isinstance(expr, RecurrentCarryCodec):
        # Single fused MG_OP_RECURRENT_CARRY_STEP kernel: reads/writes base + carry once.
        elem_bytes = float(m) * float(k) * (bpe / 8.0) * 2.0
        eff_bw = (bw_gbs if bw_gbs is not None else node.total_dram_bw_gbs) * node.mem_bw_efficiency
        t_us = node.launch_alpha_us + (elem_bytes / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, KVCacheCodec):
        # KV decode attention scan over effective_seq_len (bounded by window_len for sliding layers).
        # Total elements = 2 * effective_seq_len * H_kv * d_head * effective_storage_factor.
        from .hardware_model import derive_codec_bw

        hf = expr.hot_fraction
        tot_elems = float(m) * float(expr.effective_seq_len) * float(n) * float(k) * 2.0 * expr.effective_storage_factor
        hot_s = _codec_expr_structure(expr.hot)
        cold_s = _codec_expr_structure(expr.cold)
        # When basis_hoisted_qk=True, Q is FWHT-rotated once so K scan avoids per-token inverse FWHT;
        # standard separate K/V pays hoisted BW on K and decode BW on V (average); K=V/MLA shares one read.
        _, hot_dec_gbs = derive_codec_bw(node, hot_s, basis_hoisted=expr.basis_hoisted_qk)
        _, cold_dec_gbs = derive_codec_bw(node, cold_s, basis_hoisted=expr.basis_hoisted_qk)
        eff_dram_gbs = max((bw_gbs if bw_gbs is not None else node.total_dram_bw_gbs) * node.mem_bw_efficiency, 1.0)
        hot_bw = hot_dec_gbs if hot_dec_gbs > 0.0 else eff_dram_gbs
        cold_bw = cold_dec_gbs if cold_dec_gbs > 0.0 else eff_dram_gbs
        t_hot = (hf * tot_elems * 2.0 / (hot_bw * 1e9)) * 1e6
        t_cold = ((1.0 - hf) * tot_elems * 2.0 / (cold_bw * 1e9)) * 1e6
        t_us = node.launch_alpha_us + t_hot + t_cold
    elif isinstance(expr, WireCodecExpr):
        from .hardware_model import derive_codec_bw

        p_struct = _codec_expr_structure(expr.payload)
        bf16_bytes = float(m) * float(n) * 2.0
        wire_bytes = p_struct.header_bytes_fixed + float(m) * float(n) * (bpe / 8.0)
        enc_gbs, dec_gbs = derive_codec_bw(node, p_struct, basis_hoisted=basis_hoisted)
        t_enc = 0.0 if bpe >= 16.0 else (node.launch_alpha_us + (bf16_bytes / (max(enc_gbs, 1.0) * 1e9)) * 1e6)
        t_dec = 0.0 if bpe >= 16.0 else (node.launch_alpha_us + (bf16_bytes / (max(dec_gbs, 1.0) * 1e9)) * 1e6)
        t_wire = (wire_bytes / (max(expr.link_gbs, 0.1) * 1e9)) * 1e6
        t_us = expr.latency_us + t_enc + (max(t_wire, t_dec) if expr.pipelined else (t_wire + t_dec))
    else:
        struct = _codec_expr_structure(expr)
        cost = derive_local_linear_cost(
            node,
            struct,
            m,
            n,
            k,
            basis_hoisted=basis_hoisted,
        )
        t_us = cost.time_us

    return (round(bpe, 3), round(snr_db, 2), kl_val, round(t_us, 3))


# ---- Factorized 32-bit CodecDescriptor ABI (Orthogonal Axes, Zero Composite Enum Explosion) ----

CODEC_DESC_MAGIC: int = 1 << 31


class AtomId(IntEnum):
    """Pure primitive terminal numerical data types (never composite hybrids)."""

    BF16 = 0
    INT4_SYM = 1
    INT6_SYM = 2
    INT8_SYM = 3
    LUT4_16 = 4
    FP4_E2M1 = 5
    FP8_E4M3 = 6
    INT4_ASYM_ZP = 7
    RVQ_27B = 8
    QJL_1B = 9
    FP16 = 10
    FP32 = 11
    ZERO = 12
    STREAM_LUT_I8 = 13


class BasisKind(IntEnum):
    """Orthogonal input/weight whitening basis."""

    IDENTITY = 0
    FWHT64 = 1
    RHT64 = 2


class SparseDtype(IntEnum):
    """Value storage format for per-block top-k sparse outlier overlay."""

    BF16 = 0
    FP16 = 1
    FP32 = 2
    INT8 = 3


class LutKind(IntEnum):
    """Fixed header prefix at byte 0 of w_meta before any per-block sparse outlier records."""

    NONE = 0
    LUT16_F32 = 1      # 16 x float32 = 64 bytes (1 cache line)
    NVFP4_GSCALE = 2   # 1 x float32 padded to 16 bytes
    LUT_I8_SRAM = 3    # 2^b x int8 SRAM/SIMD-shuffle codebook for StreamLutCode


_ATOM_KIND_TO_ID: dict[AtomKind, AtomId] = {
    AtomKind.BF16: AtomId.BF16,
    AtomKind.INT4: AtomId.INT4_SYM,
    AtomKind.INT6: AtomId.INT6_SYM,
    AtomKind.INT8: AtomId.INT8_SYM,
    AtomKind.LUT4_16: AtomId.LUT4_16,
    AtomKind.FP4_E2M1: AtomId.FP4_E2M1,
    AtomKind.FP8_E4M3: AtomId.FP8_E4M3,
    AtomKind.RVQ_27B: AtomId.RVQ_27B,
    AtomKind.FP32: AtomId.FP32,
    AtomKind.ZERO: AtomId.ZERO,
    AtomKind.STREAM_LUT_I8: AtomId.STREAM_LUT_I8,
}

_ATOM_ID_TO_KIND: dict[AtomId, AtomKind] = {v: k for k, v in _ATOM_KIND_TO_ID.items()}

_ATOM_DEFAULT_SCALE: dict[AtomId, ScaleFmt] = {
    AtomId.BF16: ScaleFmt.NONE,
    AtomId.FP16: ScaleFmt.NONE,
    AtomId.FP32: ScaleFmt.NONE,
    AtomId.INT4_SYM: ScaleFmt.BLK64_FP16,
    AtomId.INT6_SYM: ScaleFmt.BLK64_FP16,
    AtomId.INT8_SYM: ScaleFmt.BLK64_FP16,
    AtomId.LUT4_16: ScaleFmt.BLK64_FP16,
    AtomId.FP4_E2M1: ScaleFmt.BLK16_FP8_E4M3,
    AtomId.FP8_E4M3: ScaleFmt.BLK32_E8M0,
    AtomId.INT4_ASYM_ZP: ScaleFmt.BLK64_FP16_ZP,
    AtomId.RVQ_27B: ScaleFmt.BLK64_FP16,
    AtomId.QJL_1B: ScaleFmt.BLK64_FP16,
    AtomId.ZERO: ScaleFmt.NONE,
    AtomId.STREAM_LUT_I8: ScaleFmt.PER_ROW_FP32,
}

_ATOM_DEFAULT_LUT: dict[AtomId, LutKind] = {
    AtomId.LUT4_16: LutKind.LUT16_F32,
    AtomId.FP4_E2M1: LutKind.NVFP4_GSCALE,
    AtomId.STREAM_LUT_I8: LutKind.LUT_I8_SRAM,
}


@dataclass(frozen=True)
class CodecDescriptor:
    """Factorized hardware ABI descriptor: (Atom x ScaleFmt x Basis(walsh) x SparseK(dt) x LutHeader).

    Packs losslessly into a single uint32 with bit 31 set (`CODEC_DESC_MAGIC`) so
    Metal 4 `[[function_constant]]` kernels and SM120 PTX stage emitters specialize
    every valid composition without flat monolithic enums or string lookup tables.
    """

    atom: AtomId
    scale_fmt: ScaleFmt = ScaleFmt.BLK64_FP16
    basis: BasisKind = BasisKind.IDENTITY
    walsh_row: int = 0
    sparse_k: int = 0
    sparse_dt: SparseDtype = SparseDtype.BF16
    lut_kind: LutKind = LutKind.NONE

    def pack_u32(self) -> int:
        return (
            CODEC_DESC_MAGIC
            | (int(self.atom) & 0xF)
            | ((int(self.scale_fmt) & 0x7) << 4)
            | ((int(self.basis) & 0x7) << 7)
            | ((int(self.walsh_row) & 0x3F) << 10)
            | ((int(self.sparse_k) & 0x7) << 16)
            | ((int(self.sparse_dt) & 0x3) << 19)
            | ((int(self.lut_kind) & 0x3) << 21)
        )

    @classmethod
    def from_u32(
        cls,
        val: CodecDescriptor | StorageCodec | int,
        *,
        depth_idx: int = 0,
    ) -> CodecDescriptor:
        """Canonical u32 decoder handling packed ``CODEC_DESC_MAGIC`` words and legacy IDs."""
        if isinstance(val, CodecDescriptor):
            return val
        w = int(val)
        if w & CODEC_DESC_MAGIC:
            return cls(
                atom=AtomId(w & 0xF),
                scale_fmt=ScaleFmt((w >> 4) & 0x7),
                basis=BasisKind((w >> 7) & 0x7),
                walsh_row=(w >> 10) & 0x3F,
                sparse_k=(w >> 16) & 0x7,
                sparse_dt=SparseDtype((w >> 19) & 0x3),
                lut_kind=LutKind((w >> 21) & 0x3),
            )
        return cls.from_legacy(StorageCodec(w & 0xFFFF), depth_idx=int(depth_idx) & 0x3F)

    @classmethod
    def unpack_u32(cls, word: int) -> CodecDescriptor:
        return cls.from_u32(word)

    def to_codec_expr(self) -> CodecExpr:
        """Lift this factorized 32-bit descriptor into its canonical ``CodecExpr``."""
        if self.atom == AtomId.STREAM_LUT_I8:
            core: CodecExpr = StreamLutCode(
                bits_per_index=2,
                group_dim=1,
                stages=1,
                codebook_codomain="int8" if self.lut_kind == LutKind.LUT_I8_SRAM else "f32",
                dyadic_default=True,
                block_size=64,
                scale_fmt=self.scale_fmt,
            )
        elif self.atom == AtomId.QJL_1B:
            core = StreamLutCode(
                bits_per_index=1,
                group_dim=1,
                stages=1,
                codebook_codomain="int8",
                dyadic_default=True,
                block_size=64,
                scale_fmt=self.scale_fmt,
            )
        else:
            atom_map: dict[AtomId, CodecAtom] = {
                AtomId.BF16: ATOM_WIRE_BF16,
                AtomId.FP16: ATOM_WIRE_BF16,
                AtomId.FP32: ATOM_FP32,
                AtomId.INT4_SYM: ATOM_INT4,
                AtomId.INT4_ASYM_ZP: ATOM_INT4,
                AtomId.INT6_SYM: ATOM_INT6,
                AtomId.INT8_SYM: ATOM_INT8,
                AtomId.LUT4_16: ATOM_LUT4_16,
                AtomId.FP4_E2M1: ATOM_FP4_E2M1,
                AtomId.FP8_E4M3: ATOM_FP8_E4M3,
                AtomId.RVQ_27B: ATOM_RVQ_27B,
                AtomId.ZERO: ATOM_ZERO,
            }
            core = atom_map[self.atom]

        expr: CodecExpr = core
        if self.sparse_k > 0:
            out_atom = (
                ATOM_INT8
                if self.sparse_dt == SparseDtype.INT8
                else (ATOM_FP32 if self.sparse_dt == SparseDtype.FP32 else ATOM_WIRE_BF16)
            )
            meta_bits = float(self.sparse_k * (8 + self.sparse_val_bytes * 8))
            expr = SparseOutlierSplit(
                k_outliers=self.sparse_k,
                block_size=64,
                outlier=out_atom,
                bulk=expr,
                meta_bits_per_block=meta_bits,
            )
        if self.basis == BasisKind.FWHT64:
            basis = antithetic_fwht64_basis(self.walsh_row) if self.walsh_row else RAD_FWHT64_BASIS
            expr = OrthoWrap(basis=basis, inner=expr)
        elif self.basis == BasisKind.RHT64:
            basis = OrthoBasis(kind=OrthoKind.ROTATION, axis=-1, block_size=64)
            expr = OrthoWrap(basis=basis, inner=expr)
        return expr

    @classmethod
    def from_legacy(cls, codec: StorageCodec | int, depth_idx: int = 0) -> CodecDescriptor:
        if isinstance(codec, int) and (codec & CODEC_DESC_MAGIC):
            return cls.unpack_u32(codec)
        sc = StorageCodec(int(codec))
        wr = int(depth_idx) & 0x3F
        if sc == StorageCodec.BF16:
            return cls(AtomId.BF16, ScaleFmt.NONE, BasisKind.IDENTITY, 0, 0, SparseDtype.BF16, LutKind.NONE)
        if sc == StorageCodec.HAD_INT4:
            return cls(AtomId.INT4_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
        if sc == StorageCodec.SEL2_HAD_INT4:
            return cls(AtomId.INT4_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr, sparse_k=2)
        if sc == StorageCodec.HAD_INT6:
            return cls(AtomId.INT6_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
        if sc == StorageCodec.SEL2_HAD_INT6:
            return cls(AtomId.INT6_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr, sparse_k=2)
        if sc == StorageCodec.HAD_INT8:
            return cls(AtomId.INT8_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
        if sc == StorageCodec.LUT4_16:
            return cls(AtomId.LUT4_16, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr, lut_kind=LutKind.LUT16_F32)
        if sc == StorageCodec.NVFP4:
            return cls(AtomId.FP4_E2M1, ScaleFmt.BLK16_FP8_E4M3, BasisKind.IDENTITY, 0, lut_kind=LutKind.NVFP4_GSCALE)
        if sc == StorageCodec.MXFP8:
            return cls(AtomId.FP8_E4M3, ScaleFmt.BLK32_E8M0, BasisKind.IDENTITY, 0)
        if sc == StorageCodec.INT4_RHT_ZP:
            return cls(AtomId.INT4_ASYM_ZP, ScaleFmt.BLK64_FP16_ZP, BasisKind.RHT64, wr)
        if sc == StorageCodec.RVQ_27B:
            return cls(AtomId.RVQ_27B, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
        if sc == StorageCodec.ROUTER_SUBSPACE_4B:
            return cls(AtomId.INT4_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
        if sc == StorageCodec.ROUTER_SUBSPACE_6B:
            return cls(AtomId.INT6_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
        if sc == StorageCodec.ZERO:
            return cls(AtomId.ZERO, ScaleFmt.NONE, BasisKind.IDENTITY, 0)
        if sc == StorageCodec.STREAM_LUT_I8:
            return cls(AtomId.STREAM_LUT_I8, ScaleFmt.PER_ROW_FP32, BasisKind.FWHT64, wr, lut_kind=LutKind.LUT_I8_SRAM)
        return cls(AtomId.STREAM_LUT_I8, ScaleFmt.PER_ROW_FP32, BasisKind.FWHT64, wr, sparse_k=2, lut_kind=LutKind.LUT_I8_SRAM)

    @property
    def is_rotated(self) -> bool:
        return self.basis != BasisKind.IDENTITY

    @property
    def sparse_val_bytes(self) -> int:
        if self.sparse_dt == SparseDtype.FP32:
            return 4
        if self.sparse_dt == SparseDtype.INT8:
            return 1
        return 2

    def block64_data_bytes(self) -> int:
        return {
            AtomId.BF16: 128,
            AtomId.FP16: 128,
            AtomId.FP32: 256,
            AtomId.INT4_SYM: 32,
            AtomId.INT4_ASYM_ZP: 32,
            AtomId.LUT4_16: 32,
            AtomId.FP4_E2M1: 32,
            AtomId.INT6_SYM: 48,
            AtomId.INT8_SYM: 64,
            AtomId.FP8_E4M3: 64,
            AtomId.RVQ_27B: 27,
            AtomId.QJL_1B: 8,
            AtomId.ZERO: 0,
            AtomId.STREAM_LUT_I8: 16,
        }[self.atom]

    def block64_scale_bytes(self) -> int:
        return {
            ScaleFmt.NONE: 0,
            ScaleFmt.BLK64_FP16: 2,
            ScaleFmt.BLK16_FP8_E4M3: 4,
            ScaleFmt.BLK32_E8M0: 2,
            ScaleFmt.BLK64_FP16_ZP: 4,
            ScaleFmt.PER_ROW_FP32: 0,
        }[self.scale_fmt]

    def meta_header_bytes(self) -> int:
        if self.lut_kind == LutKind.LUT16_F32:
            return 64
        if self.lut_kind == LutKind.NVFP4_GSCALE:
            return 16
        if self.lut_kind == LutKind.LUT_I8_SRAM:
            return 64
        return 0

    def block64_sparse_bytes(self) -> int:
        if self.sparse_k <= 0:
            return 0
        # Layout per block: [k x uint8 idx] + [k x val_bytes] -> matches SEL2 (2 + 4 = 6B) identically!
        return int(self.sparse_k) * (1 + self.sparse_val_bytes)

    def meta_total_bytes(self, n_out: int, k_in: int) -> int:
        n_blks = max(1, (int(n_out) * int(k_in)) // 64)
        hdr = self.meta_header_bytes()
        sp = n_blks * self.block64_sparse_bytes()
        return max(64, hdr + sp) if (hdr + sp) > 0 else 64

    def bpe(self) -> float:
        bits = 8.0 * (self.block64_data_bytes() + self.block64_scale_bytes() + self.block64_sparse_bytes())
        return bits / 64.0

    def label(self) -> str:
        parts: list[str] = []
        if self.sparse_k > 0:
            parts.append(f"sel{self.sparse_k}({self.sparse_dt.name.lower()})")
        if self.basis != BasisKind.IDENTITY:
            w = f"w{self.walsh_row}" if self.walsh_row else ""
            parts.append(f"{self.basis.name.lower()}{w}")
        if self.scale_fmt == ScaleFmt.PER_ROW_FP32:
            parts.append("rowf32")
        parts.append(self.atom.name.lower())
        return "+".join(parts)

    def to_legacy_storage_codec(self) -> StorageCodec | None:
        if self.atom == AtomId.ZERO:
            return StorageCodec.ZERO
        if self.atom == AtomId.STREAM_LUT_I8:
            return None
        if self.scale_fmt == ScaleFmt.PER_ROW_FP32:
            return None
        if self.sparse_k == 0 and self.basis == BasisKind.IDENTITY:
            return {
                AtomId.BF16: StorageCodec.BF16,
                AtomId.FP4_E2M1: StorageCodec.NVFP4,
                AtomId.FP8_E4M3: StorageCodec.MXFP8,
            }.get(self.atom)
        if self.sparse_k == 0 and self.basis == BasisKind.FWHT64:
            return {
                AtomId.INT4_SYM: StorageCodec.HAD_INT4,
                AtomId.INT6_SYM: StorageCodec.HAD_INT6,
                AtomId.INT8_SYM: StorageCodec.HAD_INT8,
                AtomId.LUT4_16: StorageCodec.LUT4_16,
                AtomId.RVQ_27B: StorageCodec.RVQ_27B,
            }.get(self.atom)
        if self.sparse_k == 2 and self.sparse_dt == SparseDtype.BF16 and self.basis == BasisKind.FWHT64:
            return {
                AtomId.INT4_SYM: StorageCodec.SEL2_HAD_INT4,
                AtomId.INT6_SYM: StorageCodec.SEL2_HAD_INT6,
            }.get(self.atom)
        return None


@dataclass(frozen=True)
class TensorMoments:
    """Data-measured O(NK) block-64 dynamic-range & outlier energy spectrum.

    Quantifies both unrotated and FWHT-64 rotated peak-to-rms^2 (`E[max(b^2)] / E[mean(b^2)]`,
    which is ~7.3 for i.i.d. Gaussian 64-blocks) and cumulative top-k outlier energy fractions
    for k in (0, 1, 2, 4). Enables `evaluate_operator_moments` to price ANY composition of
    `OrthoWrap(basis) x SparseOutlierSplit(k) x CodecAtom` directly from real checkpoint tails.
    """

    raw_bulk_peak_to_rms2: tuple[float, float, float, float] = (7.3, 5.1, 4.0, 3.0)
    raw_topk_energy_frac: tuple[float, float, float, float] = (0.0, 0.11, 0.19, 0.30)
    rot_bulk_peak_to_rms2: tuple[float, float, float, float] = (7.3, 5.1, 4.0, 3.0)
    rot_topk_energy_frac: tuple[float, float, float, float] = (0.0, 0.11, 0.19, 0.30)

    def lookup(self, *, rotated: bool, k_outliers: int) -> tuple[float, float]:
        peaks = self.rot_bulk_peak_to_rms2 if rotated else self.raw_bulk_peak_to_rms2
        efracs = self.rot_topk_energy_frac if rotated else self.raw_topk_energy_frac
        k = int(max(0, k_outliers))
        if k == 0:
            return peaks[0], efracs[0]
        if k == 1:
            return peaks[1], efracs[1]
        if k == 2:
            return peaks[2], efracs[2]
        if k == 3:
            return 0.5 * (peaks[2] + peaks[3]), 0.5 * (efracs[2] + efracs[3])
        return peaks[3], efracs[3]


def lower_expr_to_descriptor(expr: CodecExpr) -> CodecDescriptor | None:
    """Factorize ANY single-stratum CodecExpr into its exact 32-bit CodecDescriptor.

    Handles arbitrary nesting order of `DiagonalGauge`, `SparseOutlierSplit(k)`,
    `OrthoWrap(basis, walsh_row)`, `WireCodecExpr`, `KVCacheCodec`, and EVERY
    terminal `CodecAtom` (including `SEL2 + LUT4_16`, `SEL4 + LUT4_16`,
    `SEL2 + NVFP4`, `SEL2 + MXFP8`, `SEL2 + INT8`, `SEL1/2/4 + INT4/6`, etc.).
    Returns `None` only for multi-term structural combinators (`BlockSplitSum`,
    `ResidualCode`, `SubspaceSplitSum`) which lower recursively into sums of descriptors.
    """
    basis = BasisKind.IDENTITY
    walsh_row = 0
    sparse_k = 0
    sparse_dt = SparseDtype.BF16

    cur: Any = expr
    while True:
        if isinstance(cur, DiagonalGauge):
            cur = cur.inner
        elif isinstance(cur, WireCodecExpr):
            cur = cur.payload
        elif isinstance(cur, KVCacheCodec):
            cur = cur.cold
        elif isinstance(cur, OrthoWrap):
            if cur.basis.kind == OrthoKind.RADEMACHER_FWHT:
                basis = BasisKind.FWHT64
                xor_mask = int(cur.basis.rad_sign_mask) ^ int(RAD_FWHT64_BASIS.rad_sign_mask)
                d_rec = recover_walsh_row64(xor_mask)
                if d_rec is not None:
                    walsh_row = d_rec
            elif cur.basis.kind == OrthoKind.PLAIN_FWHT:
                basis = BasisKind.FWHT64
            elif cur.basis.kind == OrthoKind.ROTATION:
                basis = BasisKind.RHT64
            cur = cur.inner
        elif isinstance(cur, SparseOutlierSplit):
            if cur.block_size != 64 or cur.k_outliers < 0 or cur.k_outliers > 7:
                return None
            sparse_k = int(cur.k_outliers)
            if isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.INT8:
                sparse_dt = SparseDtype.INT8
            elif isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.FP32:
                # Default Metal/CUDA sparse overlay stores BF16 (2B) unless FP32 explicitly requested via 32b meta
                sparse_dt = (
                    SparseDtype.FP32
                    if (cur.meta_bits_per_block is not None and cur.meta_bits_per_block >= sparse_k * 40.0)
                    else SparseDtype.BF16
                )
            else:
                sparse_dt = SparseDtype.BF16
            cur = cur.bulk
        else:
            break

    if isinstance(cur, StreamLutCode):
        return CodecDescriptor(
            atom=AtomId.STREAM_LUT_I8,
            scale_fmt=cur.scale_fmt,
            basis=basis,
            walsh_row=walsh_row,
            sparse_k=sparse_k,
            sparse_dt=sparse_dt,
            lut_kind=LutKind.LUT_I8_SRAM if cur.codebook_codomain == "int8" else LutKind.LUT16_F32,
        )
    if not isinstance(cur, CodecAtom):
        return None
    atom_id = _ATOM_KIND_TO_ID.get(cur.kind)
    if atom_id is None:
        return None
    scale_fmt = _ATOM_DEFAULT_SCALE[atom_id]
    lut_kind = _ATOM_DEFAULT_LUT.get(atom_id, LutKind.NONE)
    return CodecDescriptor(
        atom=atom_id,
        scale_fmt=scale_fmt,
        basis=basis,
        walsh_row=walsh_row,
        sparse_k=sparse_k,
        sparse_dt=sparse_dt,
        lut_kind=lut_kind,
    )


def lower_atom_to_storage_codec(expr: CodecExpr) -> StorageCodec | None:
    """Map a single-stratum CodecExpr to a legacy StorageCodec ID when one exists."""
    desc = lower_expr_to_descriptor(expr)
    if desc is None:
        return None
    return desc.to_legacy_storage_codec()


def project_wire_codec_expr(expr: CodecExpr) -> tuple[str, str, float, int]:
    """Project any ``CodecExpr`` into canonical wire metadata ``(name, basis, bpe, block_elems)``."""
    payload = expr.payload if isinstance(expr, WireCodecExpr) else expr
    unwrapped = unwrap_codec_transforms(payload)
    basis = "id"
    for b in unwrapped.ortho_bases:
        if b.kind in (OrthoKind.RADEMACHER_FWHT, OrthoKind.PLAIN_FWHT):
            basis = "fwht64"
            break
        if b.kind == OrthoKind.ROTATION:
            basis = "rht64"
            break
    core = unwrapped.core
    if isinstance(core, CodecAtom):
        if basis == "fwht64":
            name = {AtomKind.INT8: "had8", AtomKind.INT6: "had6_pk", AtomKind.INT4: "had4"}.get(
                core.kind, f"had_{core.kind.value}"
            )
        elif core.kind == AtomKind.FP4_E2M1:
            name = "nvfp4"
        else:
            name = core.kind.value
        if core.kind in (AtomKind.BF16, AtomKind.FP32, AtomKind.ZERO):
            block_elems = 1
        elif core.kind == AtomKind.FP4_E2M1:
            block_elems = 16
        elif core.kind == AtomKind.FP8_E4M3:
            block_elems = 32
        else:
            block_elems = 64
    else:
        name = payload.label()
        if isinstance(core, (StreamLutCode, SparseOutlierSplit)):
            block_elems = max(1, int(core.block_size))
        else:
            block_elems = 64 if basis != "id" else 1
    return name, basis, float(effective_bpe(expr)), block_elems


def infer_wire_codec_expr(name: str, bits_per_elem: float, basis: str) -> CodecExpr:
    """Infer canonical ``CodecExpr`` from legacy ``(name, bits_per_elem, basis)`` wire fields."""
    key = name.strip().lower()
    bkey = basis.strip().lower()
    if key in ("zero", "null", "atom_zero") or (bits_per_elem >= 0.0 and bits_per_elem == 0.0):
        return ATOM_ZERO
    _name_atoms: dict[str, CodecAtom] = {
        "bf16": ATOM_WIRE_BF16, "bfloat16": ATOM_WIRE_BF16,
        "fp32": ATOM_FP32, "f32": ATOM_FP32, "float32": ATOM_FP32,
        "raw_u8": ATOM_INT8, "int8": ATOM_INT8, "i8": ATOM_INT8,
        "had8": ATOM_INT8, "had8_gather": ATOM_INT8, "had_int8": ATOM_INT8, "had_int8_wire_v1": ATOM_INT8,
        "int6": ATOM_INT6, "i6": ATOM_INT6, "had6": ATOM_INT6, "had6_pk": ATOM_INT6,
        "had_int6": ATOM_INT6, "had_int6_pk": ATOM_INT6, "had_int6_wire_v1": ATOM_INT6,
        "int4": ATOM_INT4, "i4": ATOM_INT4, "had4": ATOM_INT4, "had_int4": ATOM_INT4,
        "fp8": ATOM_FP8_E4M3, "fp8_e4m3": ATOM_FP8_E4M3, "mxfp8": ATOM_FP8_E4M3,
        "had_fp8": ATOM_FP8_E4M3, "had_fp8_e4m3": ATOM_FP8_E4M3,
        "nvfp4": ATOM_FP4_E2M1, "nvfp4_wire_v1": ATOM_FP4_E2M1, "nvfp4_pk": ATOM_FP4_E2M1,
        "fp4": ATOM_FP4_E2M1, "fp4_e2m1": ATOM_FP4_E2M1, "had_fp4": ATOM_FP4_E2M1, "had_fp4_e2m1": ATOM_FP4_E2M1,
        "lut4": ATOM_LUT4_16, "lut4_16": ATOM_LUT4_16, "had_lut4": ATOM_LUT4_16, "had_lut4_16": ATOM_LUT4_16,
        "rvq_27b": ATOM_RVQ_27B, "rvq27b": ATOM_RVQ_27B,
    }
    core: CodecExpr
    if key in _name_atoms:
        core = _name_atoms[key]
    elif bits_per_elem <= 0.0:
        return ATOM_ZERO
    elif bits_per_elem <= 4.5:
        core = ATOM_INT4
    elif bits_per_elem <= 6.5:
        core = ATOM_INT6
    elif bits_per_elem <= 8.5:
        core = ATOM_INT8
    elif bits_per_elem <= 16.0:
        core = ATOM_WIRE_BF16
    else:
        core = ATOM_FP32
    if bkey in ("fwht64", "had64", "fwht"):
        return OrthoWrap(RAD_FWHT64_BASIS, core)
    if bkey in ("rht64", "rot", "rotation"):
        return OrthoWrap(OrthoBasis(OrthoKind.ROTATION, axis=-1, block_size=64), core)
    return core


def resolve_wire_codec_fields(
    name: str,
    bits_per_elem: float,
    basis: str,
    codec_expr: CodecExpr | None,
) -> tuple[str, str, float, CodecExpr]:
    """Resolve ``(derived_name, basis, bits_per_elem, codec_expr)`` for ``WireCodecSpec``."""
    if codec_expr is not None:
        d_name, d_basis, d_bpe, _ = project_wire_codec_expr(codec_expr)
        return d_name, (basis or d_basis), (bits_per_elem if bits_per_elem >= 0.0 else d_bpe), codec_expr
    eff_basis = basis or "fwht64"
    inferred = infer_wire_codec_expr(name, bits_per_elem, eff_basis)
    return name, eff_basis, (bits_per_elem if bits_per_elem >= 0.0 else float(effective_bpe(inferred))), inferred


@dataclass(frozen=True)
class CodecSynthesisResult:
    expr: CodecExpr
    bpe: float
    snr_db: float
    kl_weight: float
    predicted_us: float
    candidates_evaluated: int
    eff_tflops: float = 0.0
    eff_bw_gbs: float = 0.0


def synthesize_codec_expr(
    channel_norms: Sequence[float] | None,
    *,
    m: int,
    n: int,
    k: int,
    max_kl: float = 0.008,
    min_snr_db: float = 30.0,
    max_bpe: float | None = None,
    allow_residual_code: bool = True,
    allow_subspace_split: bool = True,
    allow_diagonal_gauge: bool = True,
    allow_ldlq: bool = True,
    allow_lut_atoms: bool = True,
    allow_two_term_residual: bool = True,
    depth_L: int = 3,
    depth_idx: int = 0,
    temperature: float = 0.7,
    max_lyapunov_shift: float = 0.015,
    bw_gbs: float | None = None,
    node_arch: str | NodeArch = M5_ULTRA_NODE,
    basis_hoisted: bool = True,
) -> CodecSynthesisResult:
    """Higher-order compositional synthesizer over recursive ``CodecExpr`` trees.

    Evaluates ALL combinators functionally on ``node_arch`` (via ``hardware_model``)
    and Theorem 2 local operator moments + Lyapunov stability gate:
      - Norm-folded ``DiagonalGauge`` + offline Hessian ``RoundingMode.LDLQ_HESSIAN``
      - Depth-indexed Walsh-antithetic ``OrthoWrap(antithetic_fwht64_basis(depth_idx))``
      - Generalized ``SparseOutlierSplit`` (over INT4, LUT4_16, INT6, FP4 bulk)
      - Low-rank SVD AND 2-term full-rank ``ResidualCode`` with MMSE gauge
      - ``SubspaceSplitSum`` (exact sensitive subspace + compressed complement)
      - Recursively nested ``BlockSplitSum`` including ``ResidualCode`` /
        ``SparseOutlierSplit`` bulk strata with optional zero-HP-tail (``k_hp=0``).
    """
    node = get_node_arch(node_arch)
    kt = int(k)
    nt = int(n)
    if channel_norms is not None and len(channel_norms) == kt:
        energies = [float(v) * float(v) for v in channel_norms]
    else:
        energies = [10.0 / ((i + 1) ** 1.15) for i in range(kt)]

    ranked_asc = tuple(sorted(range(kt), key=lambda idx: energies[idx]))

    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    rmode = RoundingMode.LDLQ_HESSIAN if allow_ldlq else RoundingMode.RTN

    a_i4 = ATOM_INT4.with_rounding(rmode)
    a_i6 = ATOM_INT6.with_rounding(rmode)
    a_i8 = ATOM_INT8.with_rounding(rmode)
    a_fp4 = ATOM_FP4_E2M1.with_rounding(rmode)
    a_fp8 = ATOM_FP8_E4M3.with_rounding(rmode)
    a_lut4 = ATOM_LUT4_16.with_rounding(rmode)

    def _wrap_gauge(ex: CodecExpr) -> CodecExpr:
        return DiagonalGauge(ex, alpha=0.5, folded_into_norm=True) if allow_diagonal_gauge else ex

    fwht_i4 = _wrap_gauge(OrthoWrap(basis, a_i4))
    fwht_i6 = _wrap_gauge(OrthoWrap(basis, a_i6))
    fwht_i8 = _wrap_gauge(OrthoWrap(basis, a_i8))
    fwht_lut4 = _wrap_gauge(OrthoWrap(basis, a_lut4))
    g_fp4 = _wrap_gauge(a_fp4)
    g_fp8 = _wrap_gauge(a_fp8)

    hp_outlier = g_fp8 if node.supports_mma(HwOperand.FP8) else fwht_i8
    sel2_i4 = SparseOutlierSplit(2, 64, hp_outlier, fwht_i4)
    sel2_i6 = SparseOutlierSplit(2, 64, hp_outlier, fwht_i6)
    sel2_lut4 = SparseOutlierSplit(2, 64, hp_outlier, fwht_lut4)

    candidates: list[CodecExpr] = [
        sel2_i6,
        sel2_i4,
    ]
    if allow_lut_atoms:
        candidates.append(sel2_lut4)
    if kt < 64:
        candidates.extend([fwht_i8, fwht_i6, g_fp8, g_fp4, fwht_i4])
        if allow_lut_atoms:
            candidates.append(fwht_lut4)

    # 1. Higher-order ResidualCode: both low-rank SVD (eliminates coherent outlier bias
    #    in ~0.1–0.3 bpe) AND full-rank 2-term residual quantization (e.g. NVFP4 ⊕ NVFP4).
    res_candidates: list[CodecExpr] = []
    if allow_residual_code and min(nt, kt) >= 128:
        res_bases: list[CodecExpr] = [g_fp4, fwht_i4, fwht_i6]
        if allow_lut_atoms:
            res_bases.append(fwht_lut4)
        for base_c in res_bases:
            for r in (16, 32):
                if r * 4 < min(nt, kt):
                    rc = ResidualCode(
                        base=base_c,
                        residual=ATOM_INT8,
                        rank_r=r,
                        n_total=nt,
                        k_total=kt,
                        mmse_gauge=True,
                    )
                    res_candidates.append(rc)
                    candidates.append(rc)
        if allow_two_term_residual:
            for base_c, sec_c in ((g_fp4, g_fp4), (fwht_i4, fwht_i4)):
                rc2 = ResidualCode(
                    base=base_c,
                    residual=sec_c,
                    rank_r=0,
                    n_total=nt,
                    k_total=kt,
                    mmse_gauge=True,
                )
                candidates.append(rc2)

    # 2. Higher-order SubspaceSplitSum: high-precision non-BF16 subspace + compressed complement.
    if allow_subspace_split and kt >= 256:
        comp_choices: list[CodecExpr] = [fwht_i4, sel2_i4, fwht_i6, g_fp4]
        if allow_lut_atoms:
            comp_choices.append(fwht_lut4)
        for r in (16, 32, 64):
            if r * 8 <= kt:
                for comp in comp_choices:
                    candidates.append(
                        SubspaceSplitSum(
                            rank_r=r,
                            k_total=kt,
                            subspace=hp_outlier,
                            complement=comp,
                        )
                    )

    # 3. Recursively composed BlockSplitSum: ALWAYS enabled for every kt >= 128 (multiple of 64)
    #    including D=128 attention heads, nested SparseOutlierSplit, ResidualCode, and k_hp=0!
    if kt >= 128 and (kt % 64) == 0:
        hp_widths = sorted({w for w in (0, 16, 32, 64, 128) if w < kt})
        mid_fracs = (0.0, 0.0625, 0.125, 0.25)
        bulk_choices: list[CodecExpr] = [fwht_i4, sel2_i4, fwht_i6, sel2_i6, g_fp4]
        if allow_lut_atoms:
            bulk_choices.append(fwht_lut4)
        if allow_residual_code and min(nt, kt) >= 256:
            bulk_choices.append(
                ResidualCode(
                    base=g_fp4 if node.supports_mma(HwOperand.FP4) else fwht_i4,
                    residual=ATOM_INT8,
                    rank_r=16,
                    n_total=nt,
                    k_total=kt,
                    mmse_gauge=True,
                )
            )
        mid_choices: tuple[CodecExpr, ...] = (fwht_i6, sel2_i6, g_fp8, fwht_i8)
        for k_hp in hp_widths:
            rem = kt - k_hp
            for mf in mid_fracs:
                k_mid = (int(rem * mf) // 64) * 64
                k_bulk = ((rem - k_mid) // 64) * 64
                k_hp_eff = kt - k_bulk - k_mid
                if k_bulk <= 0 or (k_mid == 0 and k_hp_eff == 0):
                    continue
                for bc in bulk_choices:
                    strata_list: list[BlockStratum] = [BlockStratum("bulk", k_bulk, bc)]
                    if k_mid == 0:
                        if k_hp_eff > 0:
                            strata_list.append(BlockStratum("hp", k_hp_eff, hp_outlier))
                            candidates.append(
                                BlockSplitSum(
                                    strata=tuple(strata_list),
                                    perm_indices=ranked_asc,
                                    k_total=kt,
                                )
                            )
                    else:
                        for mc in mid_choices:
                            if effective_bpe(mc) <= effective_bpe(bc):
                                continue
                            s_full = [BlockStratum("bulk", k_bulk, bc), BlockStratum("mid", k_mid, mc)]
                            if k_hp_eff > 0:
                                s_full.append(BlockStratum("hp", k_hp_eff, hp_outlier))
                            candidates.append(
                                BlockSplitSum(
                                    strata=tuple(s_full),
                                    perm_indices=ranked_asc,
                                    k_total=kt,
                                )
                            )

    flops = 2.0 * float(m) * float(nt) * float(kt)
    bf16_bytes = float(nt) * float(kt) * 2.0 + float(m) * float(kt) * 2.0 + float(m) * float(nt) * 2.0
    scored: list[tuple[CodecExpr, float, float, float, float, bool]] = []
    for expr in candidates:
        mom = evaluate_operator_moments(expr, channel_energies=energies)
        bpe, snr_db, kl_val, t_us = evaluate_codec_expr(
            expr,
            channel_energies=energies,
            m=m,
            n=nt,
            k=kt,
            bw_gbs=bw_gbs,
            node_arch=node,
            basis_hoisted=basis_hoisted,
            depth_L=depth_L,
            temperature=temperature,
        )
        scored.append((expr, bpe, snr_db, kl_val, t_us, mom.lyapunov_stable(max_lyapunov_shift)))

    stable = [row for row in scored if row[5]] or scored
    feasible = [
        row
        for row in stable
        if row[2] >= float(min_snr_db)
        and row[3] <= float(max_kl)
        and (max_bpe is None or row[1] <= float(max_bpe))
    ]
    if feasible:
        best = min(feasible, key=lambda r: (r[4], r[3], r[1]))
    elif max_bpe is not None:
        fit = [row for row in stable if row[1] <= float(max_bpe)]
        if fit:
            min_kl = min(r[3] for r in fit)
            near_min_kl = [r for r in fit if r[3] <= max(min_kl * 1.25, min_kl + 5e-4)]
            best = min(near_min_kl, key=lambda r: (r[4], r[3], r[1]))
        else:
            best = min(stable, key=lambda r: (r[1], r[3]))
    else:
        best = min(stable, key=lambda r: (r[3], r[4]))

    best_t = max(best[4], 1e-6)
    return CodecSynthesisResult(
        expr=best[0],
        bpe=best[1],
        snr_db=best[2],
        kl_weight=best[3],
        predicted_us=best[4],
        candidates_evaluated=len(scored),
        eff_tflops=round(flops / (best_t * 1e6), 2),
        eff_bw_gbs=round(bf16_bytes / (best_t * 1e3), 1),
    )




# ---- Closed-Form Proof of Dense Uniform BF16 Suboptimality ----


def prove_bf16_suboptimality(
    dim: int = 1024,
    outlier_kappa: float = 100.0,
    outlier_frac: float = 0.05,
    total_elems: int = 10**7,
) -> dict[str, Any]:
    """Closed-form rate-distortion proof that dense uniform BF16 is strictly dominated.

    Proves for any adaptive-optimization tensor (``dim >= 64``) with bulk variance 1
    and an ``outlier_frac`` fraction of outlier channels scaled by ``outlier_kappa``:
      1. BF16's 8-bit exponent exposes 254 normal binades (~764 dB), of which
         >= 90% (>= 234/254 = 92.1% at kappa=100) are mathematically dead.
      2. Per-element exponent entropy waste is >= 3.7 bpp vs shared block-64 scales.
      3. Reverse-waterfilling multi-dtype BlockSplit allocation achieves equal or
         superior SQNR (``>= 48.0 dB``) at ``4.5-6.5 bpp`` for heavy-tailed tensors
         (and ``< 8.5 bpp < 16.0 bpp`` even for isotropic ``kappa = 1``).
    """
    d = max(1, int(dim))
    kappa = max(1.0, float(outlier_kappa))
    p = min(max(float(outlier_frac), 1e-4), 0.49)
    n_tot = max(64, int(total_elems))

    total_bf16_normal_binades = 254
    # Bulk dynamic range from 2^-10*sigma energy floor up to Gaussian max sqrt(2 ln N)*sigma
    noise_floor_binades = 10
    bulk_peak_sigma = math.sqrt(2.0 * math.log(float(n_tot)))
    bulk_tail_binades = math.ceil(math.log2(max(2.0, bulk_peak_sigma)))
    outlier_binades = math.ceil(math.log2(kappa)) if kappa > 1.0 else 0
    active_binades = min(
        total_bf16_normal_binades,
        noise_floor_binades + bulk_tail_binades + outlier_binades,
    )
    dead_binades = total_bf16_normal_binades - active_binades
    dead_binade_fraction = dead_binades / float(total_bf16_normal_binades)

    # Exponent Shannon entropy of a Gaussian (+ p-mixture shifted by log2(kappa)) vs 8.0 raw bits.
    h_binary = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    h_exp_bpp = min(
        8.0,
        2.10 + ((h_binary + 0.12 * math.log2(kappa)) if kappa > 1.0 else 0.0),
    )
    exponent_entropy_waste_bpp = max(0.0, 8.0 - h_exp_bpp)

    # Reverse-waterfilling allocation targeting +0.5 dB margin over BF16 (48.0 dB).
    bf16_bpp = 16.0
    bf16_sqnr_db = float(ATOM_WIRE_BF16.snr_db)  # 48.0 dB
    target_sqnr_db = bf16_sqnr_db + 0.5
    p_tot = (1.0 - p) * 1.0 + p * (kappa * kappa)
    water_level = (10.0 ** (-target_sqnr_db / 10.0)) * p_tot

    r_bulk_rw = max(0.0, 0.5 * math.log2(max(1.0 / max(water_level, 1e-30), 1.0)))
    r_out_rw = max(0.0, 0.5 * math.log2(max((kappa * kappa) / max(water_level, 1e-30), 1.0)))

    # Floor bulk stratum at hardware-native 4-bit atom (NVFP4/INT4) when kappa produces
    # ultra-low theoretical bulk rate, giving even higher realized SQNR at 4.5-6.5 bpp.
    r_bulk_eff = max(4.0, r_bulk_rw) if kappa > 1.0 else r_bulk_rw
    r_out_eff = max(8.0, r_out_rw) if kappa > 1.0 else r_out_rw
    scale_overhead_bpp = 16.0 / 64.0  # shared block-64 scale trailer (0.25 bpp)
    multi_dtype_bpp = (1.0 - p) * r_bulk_eff + p * r_out_eff + scale_overhead_bpp

    realized_mse = (
        (1.0 - p) * (2.0 ** (-2.0 * r_bulk_eff))
        + p * (kappa * kappa) * (2.0 ** (-2.0 * r_out_eff))
    )
    multi_dtype_sqnr_db = 10.0 * math.log10(p_tot / max(realized_mse, 1e-30))

    return {
        "dim": d,
        "outlier_kappa": kappa,
        "outlier_frac": p,
        "total_elems": n_tot,
        "total_bf16_normal_binades": total_bf16_normal_binades,
        "active_binades": active_binades,
        "dead_binades": dead_binades,
        "dead_binade_fraction": round(dead_binade_fraction, 6),
        "exponent_entropy_bpp": round(h_exp_bpp, 4),
        "exponent_entropy_waste_bpp": round(exponent_entropy_waste_bpp, 4),
        "bf16_bpp": bf16_bpp,
        "bf16_sqnr_db": round(bf16_sqnr_db, 3),
        "bulk_stratum_bpp": round(r_bulk_eff, 3),
        "outlier_stratum_bpp": round(r_out_eff, 3),
        "multi_dtype_bpp": round(multi_dtype_bpp, 3),
        "multi_dtype_sqnr_db": round(multi_dtype_sqnr_db, 3),
        "compression_ratio": round(bf16_bpp / max(multi_dtype_bpp, 1e-6), 3),
        "bf16_strictly_dominated": bool(
            d >= 64 and multi_dtype_bpp < bf16_bpp and multi_dtype_sqnr_db >= bf16_sqnr_db
        ),
    }


_TARGET_ALIASES: dict[str, str] = {
    "sm120": "sm120_rtx5090",
    "cuda_sm120": "sm120_rtx5090",
    "rtx_5090": "sm120_rtx5090",
    "m5": "m5_ultra",
    "metal": "m5_ultra",
    "as5": "as5_metal4",
}


def resolve_target_node(target: str | NodeArch) -> NodeArch:
    """Resolve canonical and shorthand hardware targets (e.g. ``'sm120'``) to ``NodeArch``."""
    if isinstance(target, NodeArch):
        return target
    key = target.strip().lower().replace("-", "_")
    return get_node_arch(_TARGET_ALIASES.get(key, key))


# ---- Adjoint & Monoid Homomorphism Algebra over CodecExpr ----

_OVERWRITE_MONOIDS: frozenset[str] = frozenset({"overwrite"})
_LINEAR_SCALAR_MONOIDS: frozenset[str] = frozenset(
    {
        "overwrite",
        "c0_add",
        "c0_sum",
        "sum",
        "add",
        "c1_online_softmax",
        "online_softmax",
        "c1_online_lse",
        "online_lse",
        "c1_welford",
        "welford",
    }
)
_AFFINE_SCAN_MONOIDS: frozenset[str] = frozenset({"c2_affine_scan", "affine_scan"})
_ELEMENTWISE_NONLINEAR_MONOIDS: frozenset[str] = frozenset(
    {"c0_max", "max", "c0_min", "min", "c0_prod", "prod", "mul"}
)
_ALL_KNOWN_MONOIDS: frozenset[str] = (
    _LINEAR_SCALAR_MONOIDS | _AFFINE_SCAN_MONOIDS | _ELEMENTWISE_NONLINEAR_MONOIDS
)

_ORTHO_INVARIANT_OPS: frozenset[str] = frozenset(
    {
        "rms_norm",
        "rmsnorm",
        "l2_norm",
        "l2norm",
        "dot",
        "dot_qk",
        "qk_dot",
        "softmax_qk",
        "qk_softmax",
        "grad_norm_sq",
        "norm_sq",
        "cosine_sim",
    }
)

_WEIGHT_ABSORBABLE_OPS: frozenset[str] = frozenset(
    {
        "linear",
        "matmul",
        "gemm",
        "gemv",
        "bmm",
        "mm",
        "wcodec_linear",
        "moe_linear",
        "grouped_gemm",
    }
)


def adjoint_codec_expr(expr: CodecExpr) -> CodecExpr:
    """Compute the exact algebraic adjoint (dual/transpose) of any ``CodecExpr``.

    Preserves exact involution ``adjoint_codec_expr(adjoint_codec_expr(e)) == e``:
      - ``OrthoWrap`` with Hadamard / identity basis exploits self-adjointness ``H^T = H``
        (basis stays untransposed; adjoint propagates into ``inner``). Non-symmetric
        orthogonal bases (e.g. ``ROTATION``, ``PERM``, ``ROPE``) toggle ``is_transposed``.
      - ``DiagonalGauge`` exploits diagonal self-adjointness ``D^T = D`` and propagates
        directly into ``inner``.
      - ``ResidualCode`` swaps ``(n_total, k_total)`` for low-rank factors ``(U_r V_r^T)^T = V_r U_r^T``.
      - ``BlockSplitSum``, ``SubspaceSplitSum``, ``SparseOutlierSplit``,
        ``RecurrentCarryCodec``, ``KVCacheCodec``, ``WireCodecExpr``, and ``CodecAtom``
        recursively propagate dual/transpose metadata without mutating frozen dataclasses.
    """
    if isinstance(expr, CodecAtom):
        return replace(expr, is_adjoint=not expr.is_adjoint)
    if isinstance(expr, StreamLutCode):
        return replace(expr, is_adjoint=not expr.is_adjoint)
    if isinstance(expr, DiagonalGauge):
        return DiagonalGauge(
            inner=adjoint_codec_expr(expr.inner),
            alpha=expr.alpha,
            folded_into_norm=expr.folded_into_norm,
        )
    if isinstance(expr, OrthoWrap):
        is_self_adjoint = (
            expr.basis == IDENTITY_BASIS
            or expr.basis.is_hadamard
            or expr.basis.kind == OrthoKind.NONE
        )
        return OrthoWrap(
            basis=expr.basis,
            inner=adjoint_codec_expr(expr.inner),
            is_transposed=expr.is_transposed if is_self_adjoint else (not expr.is_transposed),
        )
    if isinstance(expr, SparseOutlierSplit):
        return SparseOutlierSplit(
            k_outliers=expr.k_outliers,
            block_size=expr.block_size,
            outlier=adjoint_codec_expr(expr.outlier),
            bulk=adjoint_codec_expr(expr.bulk),
            meta_bits_per_block=expr.meta_bits_per_block,
        )
    if isinstance(expr, BlockSplitSum):
        return BlockSplitSum(
            strata=tuple(
                BlockStratum(s.name, s.width, adjoint_codec_expr(s.codec))
                for s in expr.strata
            ),
            perm_indices=expr.perm_indices,
            k_total=expr.k_total,
            is_adjoint=not expr.is_adjoint,
        )
    if isinstance(expr, SubspaceSplitSum):
        return SubspaceSplitSum(
            rank_r=expr.rank_r,
            k_total=expr.k_total,
            subspace=adjoint_codec_expr(expr.subspace),
            complement=adjoint_codec_expr(expr.complement),
            is_adjoint=not expr.is_adjoint,
        )
    if isinstance(expr, ResidualCode):
        return ResidualCode(
            base=adjoint_codec_expr(expr.base),
            residual=adjoint_codec_expr(expr.residual),
            rank_r=expr.rank_r,
            n_total=expr.k_total,
            k_total=expr.n_total,
            mmse_gauge=expr.mmse_gauge,
            is_adjoint=not expr.is_adjoint,
        )
    if isinstance(expr, RecurrentCarryCodec):
        return RecurrentCarryCodec(
            base=adjoint_codec_expr(expr.base),
            carry=adjoint_codec_expr(expr.carry),
            decay_aware=expr.decay_aware,
            block_size=expr.block_size,
            is_adjoint=not expr.is_adjoint,
        )
    if isinstance(expr, KVCacheCodec):
        return replace(
            expr,
            hot=adjoint_codec_expr(expr.hot),
            cold=adjoint_codec_expr(expr.cold),
            is_adjoint=not expr.is_adjoint,
        )
    if isinstance(expr, WireCodecExpr):
        return replace(
            expr,
            payload=adjoint_codec_expr(expr.payload),
            is_adjoint=not expr.is_adjoint,
        )
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def is_homomorphic_for_monoid(
    expr: CodecExpr,
    monoid_kind: str,
    *,
    block_scalar_gain: bool = True,
) -> bool:
    """Canonical decision procedure for whether ``expr`` commutes with a monoid combine.

    Supports ``overwrite``, ``c0_add``/``sum``, ``c1_online_softmax``, ``c1_welford``,
    ``c1_online_lse``, and ``c2_affine_scan``. Fail-closed (returns ``False``) for
    unknown monoids and elementwise nonlinearities under orthogonal bases:
      - ``OrthoWrap`` (``fwht64`` / Hadamard / orthogonal rotation):
        - ``True`` for ``overwrite``, ``c0_add``/``sum``, ``c1_online_softmax``,
          ``c1_online_lse``, ``c1_welford``, and ``c2_affine_scan`` **only** when
          ``block_scalar_gain=True`` (``False`` for diagonal per-channel gain ``D_a``
          since ``H D_a H^T != D_a``).
        - ``False`` for elementwise nonlinear ``c0_max``/``c0_min``/``c0_prod``.
    """
    mk = str(monoid_kind).strip().lower()
    if mk not in _ALL_KNOWN_MONOIDS:
        return False

    if isinstance(expr, WireCodecExpr):
        return is_homomorphic_for_monoid(
            expr.payload, mk, block_scalar_gain=block_scalar_gain
        )
    if isinstance(expr, CodecAtom):
        if mk in _OVERWRITE_MONOIDS:
            return True
        if mk in _ELEMENTWISE_NONLINEAR_MONOIDS:
            # Vector-quantized RVQ_27B mixes coordinates across elements; scalar atoms preserve order.
            return expr.kind != AtomKind.RVQ_27B
        return True
    if isinstance(expr, StreamLutCode):
        if mk in _OVERWRITE_MONOIDS:
            return True
        if mk in _ELEMENTWISE_NONLINEAR_MONOIDS:
            return expr.group_dim == 1 and expr.lattice_coset is None and expr.entropy_wrap is None
        return True
    if isinstance(expr, OrthoWrap):
        if expr.basis == IDENTITY_BASIS or expr.basis.kind == OrthoKind.NONE:
            return is_homomorphic_for_monoid(
                expr.inner, mk, block_scalar_gain=block_scalar_gain
            )
        if expr.basis.kind == OrthoKind.PERM:
            return is_homomorphic_for_monoid(
                expr.inner, mk, block_scalar_gain=block_scalar_gain
            )
        if expr.basis.kind in (
            OrthoKind.RADEMACHER_FWHT,
            OrthoKind.PLAIN_FWHT,
            OrthoKind.ROTATION,
        ):
            if mk in _ELEMENTWISE_NONLINEAR_MONOIDS:
                return False
            if mk in _AFFINE_SCAN_MONOIDS:
                if not block_scalar_gain:
                    return False
                return is_homomorphic_for_monoid(
                    expr.inner, mk, block_scalar_gain=block_scalar_gain
                )
            if mk in _LINEAR_SCALAR_MONOIDS:
                return is_homomorphic_for_monoid(
                    expr.inner, mk, block_scalar_gain=block_scalar_gain
                )
            return False
        # Position-dependent RoPE or non-square RouterProj only commute with overwrite / same-pos sum.
        if mk in _OVERWRITE_MONOIDS or mk in {"c0_add", "c0_sum", "sum", "add"}:
            return is_homomorphic_for_monoid(
                expr.inner, mk, block_scalar_gain=block_scalar_gain
            )
        return False
    if isinstance(expr, DiagonalGauge):
        if mk in {"c1_welford", "welford"} and expr.alpha != 0.0:
            return False
        if mk in _ELEMENTWISE_NONLINEAR_MONOIDS and mk in {"c0_prod", "prod", "mul"}:
            return False
        return is_homomorphic_for_monoid(
            expr.inner, mk, block_scalar_gain=block_scalar_gain
        )
    if isinstance(expr, SparseOutlierSplit):
        if mk in _ELEMENTWISE_NONLINEAR_MONOIDS:
            return False
        return is_homomorphic_for_monoid(
            expr.outlier, mk, block_scalar_gain=block_scalar_gain
        ) and is_homomorphic_for_monoid(
            expr.bulk, mk, block_scalar_gain=block_scalar_gain
        )
    if isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if not active:
            return True
        return all(
            is_homomorphic_for_monoid(s.codec, mk, block_scalar_gain=block_scalar_gain)
            for s in active
        )
    if isinstance(expr, SubspaceSplitSum):
        if mk in _ELEMENTWISE_NONLINEAR_MONOIDS:
            return False
        if mk in _AFFINE_SCAN_MONOIDS and not block_scalar_gain:
            return False
        return is_homomorphic_for_monoid(
            expr.subspace, mk, block_scalar_gain=block_scalar_gain
        ) and is_homomorphic_for_monoid(
            expr.complement, mk, block_scalar_gain=block_scalar_gain
        )
    if isinstance(expr, ResidualCode):
        if mk in _ELEMENTWISE_NONLINEAR_MONOIDS:
            return False
        if mk in _AFFINE_SCAN_MONOIDS and expr.rank_r > 0 and not block_scalar_gain:
            return False
        return is_homomorphic_for_monoid(
            expr.base, mk, block_scalar_gain=block_scalar_gain
        ) and is_homomorphic_for_monoid(
            expr.residual, mk, block_scalar_gain=block_scalar_gain
        )
    if isinstance(expr, RecurrentCarryCodec):
        if mk in _ELEMENTWISE_NONLINEAR_MONOIDS:
            return False
        return is_homomorphic_for_monoid(
            expr.base, mk, block_scalar_gain=block_scalar_gain
        ) and is_homomorphic_for_monoid(
            expr.carry, mk, block_scalar_gain=block_scalar_gain
        )
    if isinstance(expr, KVCacheCodec):
        return is_homomorphic_for_monoid(
            expr.hot, mk, block_scalar_gain=block_scalar_gain
        ) and is_homomorphic_for_monoid(
            expr.cold, mk, block_scalar_gain=block_scalar_gain
        )
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def is_ortho_invariant_op(op_name: str) -> bool:
    """Return ``True`` if ``op_name`` is invariant under orthogonal basis rotation ``H``."""
    return str(op_name).strip().lower() in _ORTHO_INVARIANT_OPS


def can_absorb_ortho_into_weight(op_name: str) -> bool:
    """Return ``True`` if ``op_name`` supports weight absorption ``W x = (W H^T)(H x)``."""
    return str(op_name).strip().lower() in _WEIGHT_ABSORBABLE_OPS


def lower_to_micro_ir(
    expr: CodecExpr,
    *,
    direction: str = "decode",
    skip_fwht: bool = False,
) -> Any:
    """Thin delegation helper lowering any ``CodecExpr`` to ``CodecMicroProgram``."""
    from .codec_micro_ir import lower_codec_expr

    return lower_codec_expr(expr, direction=direction, skip_fwht=skip_fwht)


# Bottom-of-lattice honest computable default (2-bit SRAM/SIMD LUT weight @ 4-bit split activation -> INT@INT).
# Any internal pass or uncontracted edge that has no authority to negotiate distortion with downstream
# numerics-users lands here rather than receiving a silent BF16/FP32 bailout.
DEFAULT_MINIMAL_WEIGHT_CODEC: CodecExpr = OrthoWrap(
    RAD_FWHT64_BASIS,
    SparseOutlierSplit(
        k_outliers=2,
        block_size=64,
        outlier=ATOM_INT8,
        bulk=StreamLutCode(
            bits_per_index=2,
            group_dim=1,
            stages=1,
            codebook_codomain="int8",
            dyadic_default=True,
            block_size=64,
            scale_fmt=ScaleFmt.PER_ROW_FP32,
        ),
    ),
)

DEFAULT_MINIMAL_ACT_CODEC: CodecExpr = OrthoWrap(
    RAD_FWHT64_BASIS,
    SparseOutlierSplit(
        k_outliers=2,
        block_size=64,
        outlier=ATOM_INT8,
        bulk=ATOM_INT4,
    ),
)


def make_default_minimal_weight_codec(k_total: int = 0, *, depth_idx: int = 0) -> CodecExpr:
    """Construct the canonical 2-bit SRAM-LUT + outlier/block-split weight default."""
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    bulk_lut = StreamLutCode(
        bits_per_index=2,
        group_dim=1,
        stages=1,
        codebook_codomain="int8",
        dyadic_default=True,
        block_size=64,
        scale_fmt=ScaleFmt.PER_ROW_FP32,
    )
    single = OrthoWrap(basis, SparseOutlierSplit(k_outliers=2, block_size=64, outlier=ATOM_INT8, bulk=bulk_lut))
    if k_total >= 128 and (k_total % 64) == 0:
        hi_w = min(64, max(64, (k_total // 16) // 64 * 64))
        lo_w = k_total - hi_w
        if lo_w >= 64:
            hi_lut = StreamLutCode(
                bits_per_index=4,
                group_dim=1,
                stages=1,
                codebook_codomain="int8",
                dyadic_default=False,
                block_size=64,
                scale_fmt=ScaleFmt.PER_ROW_FP32,
            )
            return BlockSplitSum(
                strata=(
                    BlockStratum(name="outlier_hi", width=hi_w, codec=OrthoWrap(basis, hi_lut)),
                    BlockStratum(name="bulk_lo", width=lo_w, codec=single),
                ),
            )
    return single


def make_default_minimal_act_codec(k_total: int = 0, *, depth_idx: int = 0) -> CodecExpr:
    """Construct the canonical 4-bit split-block + outlier-split activation default."""
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    single = OrthoWrap(basis, SparseOutlierSplit(k_outliers=2, block_size=64, outlier=ATOM_INT8, bulk=ATOM_INT4))
    if k_total >= 128 and (k_total % 64) == 0:
        hi_w = min(64, max(64, (k_total // 16) // 64 * 64))
        lo_w = k_total - hi_w
        if lo_w >= 64:
            return BlockSplitSum(
                strata=(
                    BlockStratum(name="outlier_hi", width=hi_w, codec=OrthoWrap(basis, ATOM_INT8)),
                    BlockStratum(name="bulk_lo", width=lo_w, codec=single),
                ),
            )
    return single


__all__ = [
    "ATOM_FP32",
    "ATOM_FP4_E2M1",
    "ATOM_FP8_E4M3",
    "ATOM_INT4",
    "ATOM_INT6",
    "ATOM_INT8",
    "ATOM_LUT4_16",
    "ATOM_RVQ_27B",
    "ATOM_WIRE_BF16",
    "ATOM_ZERO",
    "AtomId",
    "AtomKind",
    "BasisKind",
    "BlockSplitSum",
    "BlockStratum",
    "CodecAtom",
    "CodecDescriptor",
    "CodecExpr",
    "CodecSynthesisResult",
    "DEFAULT_MINIMAL_ACT_CODEC",
    "DEFAULT_MINIMAL_WEIGHT_CODEC",
    "DYADIC_LUT2_I8",
    "DiagonalGauge",
    "KVCacheCodec",
    "LutKind",
    "OperatorMoments",
    "OrthoWrap",
    "RecurrentCarryCodec",
    "ResidualCode",
    "RoundingMode",
    "ScaleFmt",
    "SparseDtype",
    "SparseOutlierSplit",
    "StreamLutCode",
    "SubspaceSplitSum",
    "TensorMoments",
    "UnwrappedCodecExpr",
    "WireCodecExpr",
    "adjoint_codec_expr",
    "antithetic_fwht64_basis",
    "can_absorb_ortho_into_weight",
    "effective_bpe",
    "evaluate_codec_expr",
    "evaluate_operator_moments",
    "infer_wire_codec_expr",
    "is_homomorphic_for_monoid",
    "is_ortho_invariant_op",
    "lower_atom_to_storage_codec",
    "lower_expr_to_descriptor",
    "lower_to_micro_ir",
    "make_default_minimal_act_codec",
    "make_default_minimal_weight_codec",
    "project_wire_codec_expr",
    "prove_bf16_suboptimality",
    "recover_walsh_row64",
    "resolve_target_node",
    "resolve_wire_codec_fields",
    "synthesize_codec_expr",
    "unwrap_codec_transforms",
    "verify_antithetic_pair_correlation",
    "walsh_row_mask64",
]
