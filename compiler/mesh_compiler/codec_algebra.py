# SPDX-License-Identifier: Apache-2.0
"""Inductive Algebraic Representation of Composable Multi-Dtype Tensor Codecs.

Every tensor representation across weights, activations, KV-cache, and wire
transfers is a recursive ``CodecExpr`` lowering to a factorized 32-bit
``CodecDescriptor`` (``abi_schema``) or ``CodecMicroProgram`` (``codec_micro_ir``).
Hardware execution capabilities are matched directly against ``NodeArch`` /
``HwOperand`` with zero flat combinatorial codec/dtype tables.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Any

from .abi_schema import (
    CODEC_DESC_MAGIC,
    AtomId,
    BasisKind,
    CodecDescriptor,
    LutKind,
    ScaleFmt,
    SparseDtype,
)
from .algebra import ALG_C0_COMM
from .basis_gauge_types import IDENTITY_BASIS, RAD_FWHT64_BASIS, OrthoBasis, OrthoKind
from .hardware_model import (
    CodecStructure,
    HwOperand,
    M5_ULTRA_NODE,
    NodeArch,
    derive_codec_bw,
    derive_local_linear_cost,
    get_node_arch,
)
from .topology import DirectedLink

# ============================================================================
# 1. Canonical Domain, Memory, Sharding, and Contract Types
# ============================================================================


class NoFeasiblePlanError(RuntimeError):
    """Raised fail-closed when no codec, kernel, or plan meets constraints."""


class DataDomain(str, Enum):
    WEIGHT = "weight"
    LM_HEAD_PROJ = "lm_head_proj"
    EMBED_LOOKUP = "embed_lookup"
    RESIDUAL_ACT = "residual_act"
    KV_HOT = "kv_hot"
    KV_COLD = "kv_cold"
    ROUTER_ACT = "router_act"
    WIRE_COMM = "wire_comm"


class KernelScope(str, Enum):
    LINEAR_GEMM = "linear_gemm"
    MOE_GEMM = "moe_gemm"
    ATTN_GLOBAL = "attn_global"
    ATTN_SLIDING = "attn_sliding"
    ACT_COMM = "act_comm"
    GRAD_COMM = "grad_comm"


class KVViewMode(str, Enum):
    IDENTICAL = "identical"
    SHARED_PAYLOAD_DUAL_VIEW = "shared_payload_dual_view"


@dataclass(frozen=True)
class KVViewSpec:
    mode: KVViewMode = KVViewMode.IDENTICAL
    k_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    has_k_norm: bool = False
    has_k_rope: bool = False

    def validate(self) -> None:
        if self.mode == KVViewMode.SHARED_PAYLOAD_DUAL_VIEW and not (self.has_k_norm or self.has_k_rope):
            raise NoFeasiblePlanError("SHARED_PAYLOAD_DUAL_VIEW requires has_k_norm or has_k_rope")


class MemScope(str, Enum):
    LOCAL_HBM = "local_hbm"
    TRANSIENT_ARENA = "transient_arena"
    KV_POOL = "kv_pool"
    P2P_VISIBLE = "p2p_visible"
    DEVICE_EPOCH_STATE = "device_epoch_state"


@dataclass(frozen=True)
class ShardSpec:
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    axis: int = -1
    local_start: int = 0
    local_count: int = 0


@dataclass(frozen=True)
class NumericalProvenance:
    source_dtype: str = "bf16"
    has_bf16_downcast: bool = True
    artifact_digest: str = ""
    evidence_id: str = ""

    @property
    def is_fp32_true(self) -> bool:
        return self.source_dtype == "fp32" and not self.has_bf16_downcast


@dataclass(frozen=True)
class CostParams:
    peak_tflops: float = 0.0
    bw_gBps: float = 0.0
    link_gbps: float = 0.0
    enc_gBps: float = 0.0
    dec_gBps: float = 0.0
    alpha_us: float = 0.0
    alpha_enc_us: float = 0.0
    alpha_dec_us: float = 0.0


@dataclass(frozen=True)
class QualityEvidence:
    stratum: str = "gemma4_26b"
    kl_weight: float = 0.0
    kl_act: float = 0.0
    kl_kv: float = 0.0
    kl_router: float = 0.0
    snr_db: float = 52.0
    source_provenance: str = "bf16"


class NumericsContract(str, Enum):
    BIT_EXACT = "bit_exact"
    BOUNDED_ROUNDING = "bounded_rounding"
    TRUTH_RELATIVE_REFINEMENT = "truth_relative_refinement"
    APPROX_VARIANT = "approx_variant"


@dataclass(frozen=True)
class WorkloadContract:
    numerics: NumericsContract = NumericsContract.APPROX_VARIANT
    mandatory_features: tuple[str, ...] = ()
    allow_bf16_auto: bool = False


@dataclass(frozen=True)
class CollectiveEffect:
    kind: str
    alg_class: int = ALG_C0_COMM
    red_op: int | str = 0
    group_ranks: tuple[int, ...] = ()
    group_name: str = ""
    payload_count: int = 1
    sync_mode: str = "event"


@dataclass(frozen=True)
class EffectSpec:
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    mutates: tuple[str, ...] = ()
    fence_scope: str = "NONE"
    collective: CollectiveEffect | None = None
    engine: str = "default"


def effects_conflict(a: EffectSpec, b: EffectSpec) -> bool:
    if {*a.writes, *a.mutates}.intersection(b.writes + b.mutates):
        return True
    if a.engine not in ("", "default") and a.engine == b.engine:
        return True
    x, y = a.collective, b.collective
    if x is None or y is None:
        return False
    if x.group_name and y.group_name:
        return x.group_name == y.group_name
    return bool(x.group_ranks and set(x.group_ranks) == set(y.group_ranks))


@dataclass(frozen=True)
class EquivalenceWitness:
    kind: str
    rule: str
    achieved_snr_db: float = 52.0
    eps_kl: float = 0.0
    cast_points: tuple[str, ...] = ()
    avg_bpe: float | None = None
    max_row_l2_err: float | None = None
    max_abs_err_per_softcap: float | None = None


@dataclass(frozen=True)
class LoweringCertificate:
    node_idx: int
    witnesses: tuple[EquivalenceWitness, ...] = ()
    uniform_barrier_ok: bool = True
    p2p_sync_cert: dict[str, Any] | None = None
    alignment_ok: bool = True
    workspace_scope_id: str | None = None


# ============================================================================
# 2. Antithetic Walsh-Hadamard Basis Algebra
# ============================================================================

_MASK64 = (1 << 64) - 1


def walsh_row_mask64(row_idx: int) -> int:
    r = int(row_idx) & 63
    p, parity, mask = r >> 1, r & 1, 0
    for j in range(64):
        if (((p & j).bit_count() ^ parity) & 1) != 0:
            mask |= 1 << j
    return mask


def recover_walsh_row64(xor_mask: int) -> int | None:
    m = int(xor_mask) & _MASK64
    parity = m & 1
    unflipped = m ^ (_MASK64 if parity else 0)
    r = (sum((((unflipped >> (1 << k)) & 1) << k) for k in range(5)) << 1) | parity
    return r if walsh_row_mask64(r) == m else None


def verify_antithetic_pair_correlation(
    basis: OrthoBasis, partner_bases: Sequence[OrthoBasis] | None = None, *, base_rho: float = 0.12
) -> float:
    if basis.kind != OrthoKind.RADEMACHER_FWHT or not partner_bases:
        return float(base_rho)
    masks = [int(basis.rad_sign_mask) & _MASK64] + [
        int(pb.rad_sign_mask) & _MASK64 for pb in partner_bases
        if pb.kind == OrthoKind.RADEMACHER_FWHT and pb.block_size == basis.block_size and pb.axis == basis.axis
    ]
    if len(masks) < 2:
        return float(base_rho)
    n_l = float(len(masks))
    res = sum(((sum(1.0 if ((m >> j) & 1) else -1.0 for m in masks) / n_l) ** 2) for j in range(64)) / 64.0
    return 0.0 if res <= 1e-12 else float(base_rho) * res


def antithetic_fwht64_basis(depth_idx: int, *, axis: int = -1) -> OrthoBasis:
    return OrthoBasis(
        kind=OrthoKind.RADEMACHER_FWHT, axis=int(axis), block_size=64, block_origin=0,
        rad_sign_mask=(RAD_FWHT64_BASIS.rad_sign_mask ^ walsh_row_mask64(int(depth_idx) & 63)),
        norm_factor=RAD_FWHT64_BASIS.norm_factor,
    )


# ============================================================================
# 3. Inductive CodecExpr ADT (Sole Representation Across All Domains)
# ============================================================================


class RoundingMode(str, Enum):
    RTN = "rtn"
    LDLQ_HESSIAN = "ldlq_hessian"


class AtomKind(str, Enum):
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
    def to_micro_ir(self, *, direction: str = "decode", skip_fwht: bool = False) -> Any:
        return lower_to_micro_ir(self, direction=direction, skip_fwht=skip_fwht)  # type: ignore[arg-type]

    def unwrap_transforms(self) -> UnwrappedCodecExpr:
        return unwrap_codec_transforms(self)  # type: ignore[arg-type]


_ATOM_STRUCTURES: dict[AtomKind, CodecStructure] = {
    AtomKind.BF16: CodecStructure(bpe_payload=16.0, block_elems=1, k_align=8, unpack_ops_by_operand=((HwOperand.BF16, 0.0), (HwOperand.F16, 0.0))),
    AtomKind.FP32: CodecStructure(bpe_payload=32.0, block_elems=1, k_align=1, unpack_ops_by_operand=((HwOperand.F32, 0.0), (HwOperand.BF16, 1.0))),
    AtomKind.INT4: CodecStructure(bpe_payload=4.25, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.I8, 2.0), (HwOperand.BF16, 4.0)), pack_ops_per_elem=4.0, supports_had_passthrough=True),
    AtomKind.INT6: CodecStructure(bpe_payload=6.25, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.I8, 3.5), (HwOperand.BF16, 5.0)), pack_ops_per_elem=6.0, supports_had_passthrough=True),
    AtomKind.INT8: CodecStructure(bpe_payload=8.25, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.I8, 0.5), (HwOperand.BF16, 2.0)), pack_ops_per_elem=2.5, supports_had_passthrough=True),
    AtomKind.FP4_E2M1: CodecStructure(bpe_payload=4.50, block_elems=16, k_align=64, unpack_ops_by_operand=((HwOperand.FP4, 0.5), (HwOperand.I8, 2.5), (HwOperand.BF16, 3.0)), pack_ops_per_elem=4.0),
    AtomKind.FP8_E4M3: CodecStructure(bpe_payload=8.25, block_elems=32, k_align=64, unpack_ops_by_operand=((HwOperand.FP8, 0.5), (HwOperand.BF16, 2.0)), pack_ops_per_elem=2.0),
    AtomKind.LUT4_16: CodecStructure(bpe_payload=4.25, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.I8, 2.0), (HwOperand.BF16, 3.5), (HwOperand.F16, 3.5)), pack_ops_per_elem=12000.0, sram_lut_bytes=64, requires_aot=True, supports_had_passthrough=True),
    AtomKind.RVQ_27B: CodecStructure(bpe_payload=3.75, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.I8, 2.5), (HwOperand.BF16, 3.0)), pack_ops_per_elem=15000.0, sram_lut_bytes=4096, requires_aot=True),
    AtomKind.STREAM_LUT_I8: CodecStructure(bpe_payload=2.0, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.I8, 1.55), (HwOperand.BF16, 3.55), (HwOperand.F16, 3.55)), pack_ops_per_elem=14000.0, sram_lut_bytes=4, requires_aot=True, supports_had_passthrough=True),
    AtomKind.ZERO: CodecStructure(bpe_payload=0.0, block_elems=1, k_align=1, unpack_ops_by_operand=((HwOperand.I8, 0.0), (HwOperand.BF16, 0.0))),
}


@dataclass(frozen=True)
class CodecAtom(_MicroIRMixin):
    kind: AtomKind
    bpe: float
    snr_db: float
    kl_weight: float
    is_orthogonal_friendly: bool = True
    rounding: RoundingMode = RoundingMode.RTN
    is_adjoint: bool = False

    def label(self) -> str:
        suf = "/ldlq" if self.rounding == RoundingMode.LDLQ_HESSIAN else ""
        return f"{self.kind.value}{suf}{'^T' if self.is_adjoint else ''}"

    def with_rounding(self, mode: RoundingMode) -> CodecAtom:
        return replace(self, rounding=mode)

    def codec_structure(self) -> CodecStructure:
        return _ATOM_STRUCTURES.get(
            self.kind,
            CodecStructure(bpe_payload=self.bpe, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.BF16, 1.0),)),
        )

    def supported_hw_operands(self) -> tuple[HwOperand, ...]:
        return self.codec_structure().supported_operands()

    def best_hw_operand(self, node: NodeArch) -> HwOperand:
        best = node.best_mma_operand(self.supported_hw_operands())
        if best is not None:
            return best
        return HwOperand.BF16 if node.supports_mma(HwOperand.BF16) else HwOperand.F32


ATOM_WIRE_BF16 = CodecAtom(AtomKind.BF16, 16.00, 48.0, 0.0, False)
ATOM_FP32 = CodecAtom(AtomKind.FP32, 32.00, 140.0, 0.0, False)
ATOM_INT8 = CodecAtom(AtomKind.INT8, 8.25, 45.8, 0.000562)
ATOM_INT6 = CodecAtom(AtomKind.INT6, 6.25, 34.5, 0.007092)
ATOM_INT4 = CodecAtom(AtomKind.INT4, 4.25, 21.7, 0.115249)
ATOM_LUT4_16 = CodecAtom(AtomKind.LUT4_16, 4.25, 24.6, 0.032000, True)
ATOM_RVQ_27B = CodecAtom(AtomKind.RVQ_27B, 3.75, 21.2, 0.055000, False)
ATOM_FP8_E4M3 = CodecAtom(AtomKind.FP8_E4M3, 8.25, 33.2, 0.007179, False)
ATOM_FP4_E2M1 = CodecAtom(AtomKind.FP4_E2M1, 4.50, 22.6, 0.106946, False)
ATOM_ZERO = CodecAtom(AtomKind.ZERO, 0.0, 140.0, 0.0, True)
DYADIC_LUT2_I8: tuple[int, int, int, int] = (-64, 0, 32, 64)


@dataclass(frozen=True)
class StreamLutCode(_MicroIRMixin):
    bits_per_index: int = 2
    group_dim: int = 1
    stages: int = 1
    codebook_codomain: str = "int8"
    dyadic_default: bool = True
    lattice_coset: str | None = None
    entropy_wrap: str | None = None
    block_size: int = 64
    scale_fmt: ScaleFmt = ScaleFmt.PER_ROW_FP32
    is_adjoint: bool = False

    def __post_init__(self) -> None:
        if self.bits_per_index not in (1, 2, 3, 4, 6) or self.group_dim not in (1, 2, 4, 8) or not (1 <= self.stages <= 4):
            raise ValueError(f"Invalid StreamLutCode geometry: {self}")
        if self.codebook_codomain not in ("int8", "f32") or self.lattice_coset not in (None, "e8", "d8", "d4") or self.entropy_wrap not in (None, "mealy_rans", "rans"):
            raise ValueError(f"Invalid StreamLutCode options: {self}")

    @property
    def lut_entries(self) -> int:
        return 1 << int(self.bits_per_index)

    @property
    def effective_rate_bpe(self) -> float:
        raw = float(self.bits_per_index * self.stages) / float(self.group_dim)
        raw *= 0.85 if self.entropy_wrap == "mealy_rans" else (0.90 if self.entropy_wrap == "rans" else 1.0)
        scale_bpe = 0.0 if self.scale_fmt in (ScaleFmt.NONE, ScaleFmt.PER_ROW_FP32) else (16.0 / max(1, self.block_size))
        coset_bpe = (1.0 / float(max(8, self.group_dim))) if self.lattice_coset in ("e8", "d8") else ((1.0 / float(max(4, self.group_dim))) if self.lattice_coset == "d4" else 0.0)
        return raw + scale_bpe + coset_bpe

    @property
    def estimated_snr_db(self) -> float:
        r = max(0.5, float(self.bits_per_index * self.stages) / float(self.group_dim))
        shaping = {"e8": 1.4, "d8": 0.8, "d4": 0.5}.get(self.lattice_coset or "", 0.0)
        pen = 1.2 if (self.dyadic_default and self.bits_per_index <= 2 and self.stages == 1) else 0.0
        return max(6.0, 6.02 * r - 1.2 + shaping - pen)

    def supported_hw_operands(self) -> tuple[HwOperand, ...]:
        return (HwOperand.I8, HwOperand.BF16, HwOperand.F16) if self.codebook_codomain == "int8" else (HwOperand.BF16, HwOperand.F16)

    def best_hw_operand(self, node: NodeArch) -> HwOperand:
        if self.codebook_codomain == "int8" and node.supports_mma(HwOperand.I8):
            return HwOperand.I8
        best = node.best_mma_operand(self.supported_hw_operands())
        return best if best is not None else (HwOperand.BF16 if node.supports_mma(HwOperand.BF16) else HwOperand.F32)

    def codec_structure(self) -> CodecStructure:
        unpack_i8 = 1.2 + 0.35 * float(self.stages) + (0.8 if self.entropy_wrap else 0.0)
        lut_b = self.lut_entries * self.group_dim * self.stages * (1 if self.codebook_codomain == "int8" else 4)
        return CodecStructure(
            bpe_payload=self.effective_rate_bpe, block_elems=self.block_size, k_align=self.block_size,
            basis_ops_per_elem=0.0,
            unpack_ops_by_operand=((HwOperand.I8, unpack_i8), (HwOperand.BF16, unpack_i8 + 2.0), (HwOperand.F16, unpack_i8 + 2.0)),
            pack_ops_per_elem=14000.0, sram_lut_bytes=max(4, lut_b), requires_aot=True,
            supports_had_passthrough=True, load_efficiency=0.97, store_efficiency=0.85,
        )

    def label(self) -> str:
        s = f"x{self.stages}" if self.stages > 1 else ""
        d = f"v{self.group_dim}" if self.group_dim > 1 else ""
        lat = f"+{self.lattice_coset}" if self.lattice_coset else ""
        ent = f"+{self.entropy_wrap}" if self.entropy_wrap else ""
        return f"stream_lut{self.bits_per_index}b{s}{d}_{self.codebook_codomain}{lat}{ent}{'^T' if self.is_adjoint else ''}"


@dataclass(frozen=True)
class DiagonalGauge(_MicroIRMixin):
    inner: CodecExpr
    alpha: float = 0.5
    folded_into_norm: bool = True

    def label(self) -> str:
        return f"{'DiagFold' if self.folded_into_norm else 'DiagScale'}({self.inner.label()})"


@dataclass(frozen=True)
class OrthoWrap(_MicroIRMixin):
    basis: OrthoBasis
    inner: CodecExpr
    is_transposed: bool = False

    def label(self) -> str:
        return self.inner.label() if self.basis == IDENTITY_BASIS else f"FWHT64{'^T' if self.is_transposed else ''}({self.inner.label()})"


@dataclass(frozen=True)
class SparseOutlierSplit(_MicroIRMixin):
    k_outliers: int
    block_size: int
    outlier: CodecExpr
    bulk: CodecExpr
    meta_bits_per_block: float | None = None

    @property
    def effective_meta_bits_per_block(self) -> float:
        if self.meta_bits_per_block is not None:
            return float(self.meta_bits_per_block)
        vb = 32.0 if (isinstance(self.outlier, CodecAtom) and self.outlier.kind == AtomKind.FP32) else (
            8.0 if (isinstance(self.outlier, CodecAtom) and self.outlier.kind in (AtomKind.INT8, AtomKind.FP8_E4M3)) else 16.0
        )
        return float(max(0, self.k_outliers)) * (8.0 + vb)

    def label(self) -> str:
        return f"SparseTop{self.k_outliers}[{self.outlier.label()}+{self.bulk.label()}]"


@dataclass(frozen=True)
class BlockStratum:
    name: str
    width: int
    codec: CodecExpr


@dataclass(frozen=True)
class BlockSplitSum(_MicroIRMixin):
    strata: tuple[BlockStratum, ...]
    perm_indices: tuple[int, ...] = ()
    k_total: int = 0
    is_adjoint: bool = False

    def label(self) -> str:
        parts = [f"{s.name}:{s.width}@{s.codec.label()}" for s in self.strata if s.width > 0]
        return f"BlockSplit{'^T' if self.is_adjoint else ''}(" + " + ".join(parts) + ")"


@dataclass(frozen=True)
class SubspaceSplitSum(_MicroIRMixin):
    rank_r: int
    k_total: int
    subspace: CodecExpr
    complement: CodecExpr
    is_adjoint: bool = False

    def label(self) -> str:
        return f"Subspace{'^T' if self.is_adjoint else ''}(r={self.rank_r}@{self.subspace.label()} + {self.complement.label()})"


@dataclass(frozen=True)
class ResidualCode(_MicroIRMixin):
    base: CodecExpr
    residual: CodecExpr
    rank_r: int = 0
    n_total: int = 0
    k_total: int = 0
    mmse_gauge: bool = True
    is_adjoint: bool = False

    def label(self) -> str:
        g, a = ("MMSE." if self.mmse_gauge else ""), ("^T" if self.is_adjoint else "")
        rhs = f"LR[r={self.rank_r}@{self.residual.label()}]" if self.rank_r > 0 else self.residual.label()
        return f"{g}Residual{a}({self.base.label()} + {rhs})"


@dataclass(frozen=True)
class RecurrentCarryCodec(_MicroIRMixin):
    base: CodecExpr
    carry: CodecExpr
    decay_aware: bool = True
    block_size: int = 64
    is_adjoint: bool = False

    def label(self) -> str:
        return f"{'DecaySD' if self.decay_aware else 'SD'}{'^T' if self.is_adjoint else ''}({self.base.label()} x carry:{self.carry.label()})"


@dataclass(frozen=True)
class KVCacheCodec(_MicroIRMixin):
    hot: CodecExpr
    cold: CodecExpr
    hot_window: int = 128
    max_seq_len: int = 4096
    key_value_tied: bool = False
    preserve_sink: int = 4
    kv_mode: str = "standard"
    kv_storage_factor: float | None = None
    window_len: int = 0
    basis_hoisted_qk: bool = True
    is_adjoint: bool = False

    @property
    def effective_seq_len(self) -> int:
        return min(max(1, int(self.max_seq_len)), int(self.window_len)) if self.window_len > 0 else max(1, int(self.max_seq_len))

    @property
    def effective_storage_factor(self) -> float:
        if self.kv_storage_factor is not None:
            return max(0.0, float(self.kv_storage_factor))
        return 0.5 if (self.key_value_tied or self.kv_mode == "tied_kv") else 1.0

    @property
    def hot_fraction(self) -> float:
        return min(1.0, float(self.hot_window + self.preserve_sink) / float(self.effective_seq_len))

    def label(self) -> str:
        tag = f"MLA[{self.effective_storage_factor:.3f}x]" if self.kv_mode == "mla_latent" else ("K=V" if self.key_value_tied or self.kv_mode == "tied_kv" else "KV")
        return f"{tag}{'^T' if self.is_adjoint else ''}(hot[{self.hot_window}]:{self.hot.label()}|cold:{self.cold.label()})"


@dataclass(frozen=True)
class WireCodecExpr(_MicroIRMixin):
    payload: CodecExpr
    link_gbs: float = 10.0
    latency_us: float = 1.5
    pipelined: bool = True
    in_switch_reduce: bool = False
    carry_codec: RecurrentCarryCodec | None = None
    is_adjoint: bool = False

    def label(self) -> str:
        c = f"+carry:{self.carry_codec.carry.label()}" if self.carry_codec is not None else ""
        return f"Wire{'^T' if self.is_adjoint else ''}({self.payload.label()}{c}@{self.link_gbs:.1f}GB/s)"


CodecExpr = (
    CodecAtom | StreamLutCode | DiagonalGauge | OrthoWrap | SparseOutlierSplit
    | BlockSplitSum | SubspaceSplitSum | ResidualCode | RecurrentCarryCodec
    | KVCacheCodec | WireCodecExpr
)


@dataclass(frozen=True)
class UnwrappedCodecExpr:
    core: CodecExpr
    gauges: tuple[DiagonalGauge, ...]
    ortho_bases: tuple[OrthoBasis, ...]
    ortho_wraps: tuple[OrthoWrap, ...]
    outer_to_inner: tuple[DiagonalGauge | OrthoWrap, ...]


def unwrap_codec_transforms(expr: CodecExpr) -> UnwrappedCodecExpr:
    gauges: list[DiagonalGauge] = []
    bases: list[OrthoBasis] = []
    wraps: list[OrthoWrap] = []
    seq: list[DiagonalGauge | OrthoWrap] = []
    cur: CodecExpr = expr
    while isinstance(cur, (DiagonalGauge, OrthoWrap)):
        seq.append(cur)
        if isinstance(cur, DiagonalGauge):
            gauges.append(cur)
        else:
            wraps.append(cur)
            bases.append(cur.basis)
        cur = cur.inner
    return UnwrappedCodecExpr(cur, tuple(gauges), tuple(bases), tuple(wraps), tuple(seq))


def resolve_k_axis_block_split_strata(
    expr: CodecExpr, k_dim: int,
) -> tuple[tuple[int, int, CodecExpr], ...] | None:
    """Resolve a multi-stratum ``BlockSplitSum`` into 64-aligned K-axis direct-sum partitions.

    Returns ``((k_start, k_len, stratum_codec), ...)`` with ``sum(k_len) == k_dim`` and
    every ``k_len >= 64`` divisible by 64, or ``None`` if ``expr`` is not a multi-stratum
    ``BlockSplitSum`` or ``k_dim`` cannot host at least one 64-block per active stratum.
    Outer 64-block orthogonal wrappers (e.g. ``FWHT64``) distribute block-diagonally onto
    each stratum.
    """
    k_i = int(k_dim)
    if k_i < 128 or (k_i % 64) != 0:
        return None
    base_e: CodecExpr = expr.payload if isinstance(expr, WireCodecExpr) else expr
    unw = unwrap_codec_transforms(base_e)
    if any(not g.folded_into_norm for g in unw.gauges) or not isinstance(unw.core, BlockSplitSum):
        return None
    if any((not b.is_hadamard) or int(b.block_size) != 64 for b in unw.ortho_bases):
        return None
    active = [s for s in unw.core.strata if int(s.width) > 0]
    if len(active) < 2:
        return None
    nb = k_i // 64
    if nb < len(active):
        return None
    tot_w = sum(int(s.width) for s in active)
    if tot_w == k_i and all((int(s.width) % 64) == 0 for s in active):
        widths = [int(s.width) for s in active]
    else:
        blks = [max(1, int(round(nb * float(s.width) / float(tot_w)))) for s in active]
        diff = nb - sum(blks)
        if diff != 0:
            # Adjust the widest stratum (keeping >= 1 block everywhere)
            idx_adj = max(range(len(blks)), key=lambda i: blks[i])
            if blks[idx_adj] + diff >= 1:
                blks[idx_adj] += diff
            else:
                for i in range(len(blks) - 1, -1, -1):
                    take = min(blks[i] - 1, -diff) if diff < 0 else diff
                    blks[i] += take if diff > 0 else -take
                    diff += -take if diff > 0 else take
                    if diff == 0:
                        break
        if sum(blks) != nb or any(b < 1 for b in blks):
            return None
        widths = [b * 64 for b in blks]

    def _rewrap(c: CodecExpr) -> CodecExpr:
        out_c = c
        for ow in reversed(unw.ortho_wraps):
            out_c = OrthoWrap(ow.basis, out_c)
        return out_c

    res: list[tuple[int, int, CodecExpr]] = []
    pos = 0
    for s, w_s in zip(active, widths):
        res.append((pos, w_s, _rewrap(s.codec)))
        pos += w_s
    return tuple(res)


# ============================================================================
# 4. Compositional Catamorphisms (BPE, Bulk BPE, Operator Moments, Latency)
# ============================================================================


@dataclass(frozen=True)
class OperatorMoments:
    bpe: float
    bias_rms: float
    variance_eps: float
    cross_layer_rho: float
    lyapunov_shift: float
    snr_db: float

    def analytical_kl(
        self, *, depth_L: int = 1, temperature: float = 0.7, kappa_bias: float = 18.0, kappa_var: float = 14.0
    ) -> float:
        t = max(float(temperature), 0.05)
        coh = max(0.0, self.cross_layer_rho * float(max(1, int(depth_L))))
        return (kappa_bias * coh * (self.bias_rms ** 2) + kappa_var * self.variance_eps) / (2.0 * t * t)

    def lyapunov_stable(self, max_shift: float = 0.015) -> bool:
        return self.lyapunov_shift <= float(max_shift)


@dataclass(frozen=True)
class TensorMoments:
    raw_bulk_peak_to_rms2: tuple[float, float, float, float] = (7.3, 5.1, 4.0, 3.0)
    raw_topk_energy_frac: tuple[float, float, float, float] = (0.0, 0.11, 0.19, 0.30)
    rot_bulk_peak_to_rms2: tuple[float, float, float, float] = (7.3, 5.1, 4.0, 3.0)
    rot_topk_energy_frac: tuple[float, float, float, float] = (0.0, 0.11, 0.19, 0.30)

    def lookup(self, *, rotated: bool, k_outliers: int) -> tuple[float, float]:
        peaks = self.rot_bulk_peak_to_rms2 if rotated else self.raw_bulk_peak_to_rms2
        efracs = self.rot_topk_energy_frac if rotated else self.raw_topk_energy_frac
        k = max(0, int(k_outliers))
        if k <= 2:
            return peaks[k], efracs[k]
        return (0.5 * (peaks[2] + peaks[3]), 0.5 * (efracs[2] + efracs[3])) if k == 3 else (peaks[3], efracs[3])


def effective_bpe(expr: CodecExpr) -> float:
    if isinstance(expr, CodecAtom):
        return expr.bpe
    if isinstance(expr, StreamLutCode):
        return expr.effective_rate_bpe
    if isinstance(expr, (DiagonalGauge, OrthoWrap)):
        return effective_bpe(expr.inner)
    if isinstance(expr, WireCodecExpr):
        return effective_bpe(expr.payload)
    if isinstance(expr, SparseOutlierSplit):
        return effective_bpe(expr.bulk) + expr.effective_meta_bits_per_block / max(1, expr.block_size)
    if isinstance(expr, BlockSplitSum):
        tot = sum(s.width for s in expr.strata)
        return (sum(s.width * effective_bpe(s.codec) for s in expr.strata) / float(tot)) if tot > 0 else 0.0
    if isinstance(expr, SubspaceSplitSum):
        if expr.k_total <= 0:
            return 0.0
        f = min(1.0, float(expr.rank_r) / float(expr.k_total))
        return f * effective_bpe(expr.subspace) + (1.0 - f) * effective_bpe(expr.complement)
    if isinstance(expr, ResidualCode):
        b0, br = effective_bpe(expr.base), effective_bpe(expr.residual)
        if expr.rank_r > 0 and expr.n_total > 0 and expr.k_total > 0:
            return b0 + (float(expr.rank_r * (expr.n_total + expr.k_total)) / float(expr.n_total * expr.k_total)) * br
        return b0 + br
    if isinstance(expr, RecurrentCarryCodec):
        return effective_bpe(expr.base) + effective_bpe(expr.carry)
    if isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        return (hf * effective_bpe(expr.hot) + (1.0 - hf) * effective_bpe(expr.cold)) * expr.effective_storage_factor
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def bulk_bpe_of(expr: CodecExpr) -> float:
    """Return the non-outlier bulk bits/elem of any compositional ``CodecExpr``."""
    if isinstance(expr, CodecAtom):
        return expr.bpe
    if isinstance(expr, StreamLutCode):
        return expr.effective_rate_bpe
    if isinstance(expr, (DiagonalGauge, OrthoWrap)):
        return bulk_bpe_of(expr.inner)
    if isinstance(expr, WireCodecExpr):
        return bulk_bpe_of(expr.payload)
    if isinstance(expr, SparseOutlierSplit):
        return bulk_bpe_of(expr.bulk)
    if isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if not active:
            return 0.0
        widest = max(active, key=lambda s: s.width)
        return bulk_bpe_of(widest.codec)
    if isinstance(expr, SubspaceSplitSum):
        return bulk_bpe_of(expr.complement)
    if isinstance(expr, ResidualCode):
        return bulk_bpe_of(expr.base)
    if isinstance(expr, RecurrentCarryCodec):
        return bulk_bpe_of(expr.base)
    if isinstance(expr, KVCacheCodec):
        return bulk_bpe_of(expr.cold)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def _leaf_moments(
    expr: CodecExpr, *, tensor_moments: TensorMoments | None = None,
    inside_basis: bool = False, inside_sparse_k: int = 0, partner_bases: Sequence[OrthoBasis] | None = None,
) -> tuple[float, float, float, float]:
    if isinstance(expr, CodecAtom):
        if expr.kind == AtomKind.ZERO:
            return (0.0, 0.0, 0.0, 0.0)
        if expr.kind == AtomKind.FP32:
            return (0.0, 1e-14, 0.0, 0.0)
        if expr.kind == AtomKind.BF16:
            return (0.0, 1e-5, 0.0, 0.0)
        eps = 10.0 ** (-expr.snr_db / 10.0)
        lv = 0.48 if expr.rounding == RoundingMode.LDLQ_HESSIAN else 1.0
        lb = 0.58 if expr.rounding == RoundingMode.LDLQ_HESSIAN else 1.0
        tm = 1.0
        if tensor_moments is not None:
            pr2, et = tensor_moments.lookup(rotated=inside_basis, k_outliers=inside_sparse_k)
            tm = max(0.15, (pr2 / 7.3) * (1.0 - et))
        _coeffs = {
            AtomKind.FP4_E2M1: (0.48, 0.85, 0.45, 0.018),
            AtomKind.FP8_E4M3: (0.34, 0.85, 0.30, 0.006),
            AtomKind.LUT4_16: (0.09, 1.0, 0.10, 0.028 * math.sqrt(eps)),
            AtomKind.RVQ_27B: (0.12, 1.0, 0.12, 0.035 * math.sqrt(eps)),
        }
        cb, cv, rho, ly0 = _coeffs.get(expr.kind, (0.14, 1.0, 0.15, 0.04 * math.sqrt(eps)))
        return (math.sqrt(eps * tm) * cb * lb, eps * cv * lv * tm, rho, ly0 * lb * math.sqrt(tm))
    if isinstance(expr, StreamLutCode):
        eps = 10.0 ** (-expr.estimated_snr_db / 10.0)
        tm = 1.0
        if tensor_moments is not None:
            pr2, et = tensor_moments.lookup(rotated=inside_basis, k_outliers=inside_sparse_k)
            tm = max(0.15, (pr2 / 7.3) * (1.0 - et))
        return (math.sqrt(eps * tm) * 0.10, eps * tm, 0.10, 0.03 * math.sqrt(eps * tm))
    if isinstance(expr, DiagonalGauge):
        b, e, r, l = _leaf_moments(expr.inner, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases)
        return (b * 0.65, e * 0.72, r * 0.75, l * 0.60)
    if isinstance(expr, OrthoWrap):
        rot = expr.basis != IDENTITY_BASIS
        b, e, r, l = _leaf_moments(expr.inner, tensor_moments=tensor_moments, inside_basis=rot, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases)
        if not rot and isinstance(expr.inner, CodecAtom) and expr.inner.is_orthogonal_friendly:
            return (b * (2.0 if tensor_moments is None else 1.4), e * (3.162 if tensor_moments is None else 1.5), max(r, 0.40), l * (2.5 if tensor_moments is None else 1.6))
        unc = min(r, 0.12)
        eff_r = verify_antithetic_pair_correlation(expr.basis, partner_bases, base_rho=unc) if (expr.basis.kind == OrthoKind.RADEMACHER_FWHT and partner_bases) else unc
        return (b * 0.55, e, eff_r, l * 0.45)
    if isinstance(expr, SparseOutlierSplit):
        bo, eo, ro, lo = _leaf_moments(expr.outlier)
        bb, eb, rb, lb = _leaf_moments(expr.bulk, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=expr.k_outliers, partner_bases=partner_bases)
        if tensor_moments is not None:
            _, et = tensor_moments.lookup(rotated=inside_basis or bool(unwrap_codec_transforms(expr.bulk).ortho_bases), k_outliers=expr.k_outliers)
            cut = max(0.10, 1.0 - 0.42 * expr.k_outliers)
            return (bb * cut + et * bo, eb + et * eo, min(rb, 0.06) + et * ro, lb * cut + et * lo)
        kf, cut = min(0.85, 0.22 * expr.k_outliers), max(0.15, 1.0 - 0.38 * expr.k_outliers)
        return (bb * cut + kf * bo, (1.0 - kf) * eb + kf * eo, min(rb, 0.08) + kf * ro, lb * cut + kf * lo)
    if isinstance(expr, BlockSplitSum):
        tot = max(1, sum(s.width for s in expr.strata))
        acc = [0.0, 0.0, 0.0, 0.0]
        for s in expr.strata:
            if s.width > 0:
                w = float(s.width) / float(tot)
                for i, v in enumerate(_leaf_moments(s.codec, tensor_moments=tensor_moments, partner_bases=partner_bases)):
                    acc[i] += w * v
        return (acc[0], acc[1], acc[2], acc[3])
    if isinstance(expr, SubspaceSplitSum):
        f = min(1.0, float(expr.rank_r) / max(1.0, float(expr.k_total)))
        bs, es, _, ls = _leaf_moments(expr.subspace, partner_bases=partner_bases)
        bc, ec, rc, lc = _leaf_moments(expr.complement, tensor_moments=tensor_moments, partner_bases=partner_bases)
        return (f * bs + (1.0 - f) * bc * 0.25, f * es + (1.0 - f) * ec, rc * 0.25, f * ls + (1.0 - f) * lc * 0.20)
    if isinstance(expr, ResidualCode):
        bb, eb, rb, lb = _leaf_moments(expr.base, tensor_moments=tensor_moments, partner_bases=partner_bases)
        br, er, rr, lr = _leaf_moments(expr.residual, partner_bases=partner_bases)
        if expr.rank_r > 0:
            dm = float(min(expr.n_total, expr.k_total)) if (expr.n_total > 0 and expr.k_total > 0) else 2048.0
            vc, bc_ = min(0.35, 3.0 * float(expr.rank_r) / max(1.0, dm)), min(0.75, 0.15 + 0.015 * expr.rank_r)
            be, ee, le = bb * (1.0 - bc_) + br * bc_, eb * (1.0 - vc) + eb * er * vc, lb * (1.0 - bc_) + lr * bc_
        else:
            sr, sb = math.sqrt(max(er, 1e-12)), math.sqrt(max(eb, 1e-12))
            be, ee, le = bb * sr + br * sb, eb * er, lb * sr
        return (be * (0.60 if expr.mmse_gauge else 1.0), ee, min(rb, rr) * 0.35, le * (0.50 if expr.mmse_gauge else 1.0))
    if isinstance(expr, RecurrentCarryCodec):
        _, eb, _, _ = _leaf_moments(expr.base, tensor_moments=tensor_moments, partner_bases=partner_bases)
        bc, ec, _, lc = _leaf_moments(expr.carry)
        sb = math.sqrt(max(eb, 1e-12))
        return (bc * sb, eb * ec, 0.0, lc * sb)
    if isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        bh, eh, rh, lh = _leaf_moments(expr.hot, tensor_moments=tensor_moments)
        bc, ec, rc, lc = _leaf_moments(expr.cold, tensor_moments=tensor_moments)
        sc = 0.65 if expr.preserve_sink >= 4 else 1.0
        return (hf * bh + (1.0 - hf) * bc * sc, hf * eh + (1.0 - hf) * ec, min(0.05, hf * rh + (1.0 - hf) * rc * 0.5), hf * lh + (1.0 - hf) * lc * sc)
    if isinstance(expr, WireCodecExpr):
        bp, ep, rp, lp = _leaf_moments(expr.payload, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases)
        if expr.carry_codec is not None:
            bc, ec, _, lc = _leaf_moments(expr.carry_codec.carry)
            sb = math.sqrt(max(ep, 1e-12))
            return (min(bp, bc * sb), min(ep, ep * ec), 0.0, min(lp, lc * sb))
        return (bp, ep, rp, lp)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def evaluate_operator_moments(
    expr: CodecExpr, *, channel_energies: Sequence[float] | None = None,
    tensor_moments: TensorMoments | None = None, partner_bases: Sequence[OrthoBasis] | None = None,
) -> OperatorMoments:
    bpe = effective_bpe(expr)
    if isinstance(expr, BlockSplitSum) and channel_energies:
        ordered = [float(channel_energies[i]) for i in expr.perm_indices] if len(expr.perm_indices) == len(channel_energies) else [float(x) for x in channel_energies]
        tot_e, cur = max(sum(ordered), 1e-18), 0
        b2 = eps = rho = lyap = 0.0
        for s in expr.strata:
            if s.width <= 0:
                continue
            ef = sum(ordered[cur : cur + s.width]) / tot_e
            cur += s.width
            bs, es, rs, ls = _leaf_moments(s.codec, tensor_moments=tensor_moments, partner_bases=partner_bases)
            b2, eps, rho, lyap = b2 + ef * bs * bs, eps + ef * es, rho + ef * rs, lyap + ef * ls
        b_rms = math.sqrt(max(b2, 0.0))
        return OperatorMoments(round(bpe, 3), b_rms, eps, rho, lyap, round(10.0 * math.log10(1.0 / max(eps + b2, 1e-30)), 2))
    b_rms, eps, rho, lyap = _leaf_moments(expr, tensor_moments=tensor_moments, partner_bases=partner_bases)
    return OperatorMoments(round(bpe, 3), b_rms, eps, rho, lyap, round(10.0 * math.log10(1.0 / max(eps + b_rms * b_rms, 1e-30)), 2))


def codec_expr_structure(expr: CodecExpr) -> CodecStructure:
    if isinstance(expr, DiagonalGauge):
        return codec_expr_structure(expr.inner)
    if isinstance(expr, WireCodecExpr):
        return codec_expr_structure(expr.payload)
    if isinstance(expr, (CodecAtom, StreamLutCode)):
        return expr.codec_structure()
    if isinstance(expr, OrthoWrap):
        b = codec_expr_structure(expr.inner)
        return replace(b, basis_ops_per_elem=18.0 if expr.basis.is_hadamard else b.basis_ops_per_elem, supports_had_passthrough=expr.basis.is_hadamard or b.supports_had_passthrough)
    if isinstance(expr, SparseOutlierSplit):
        b = codec_expr_structure(expr.bulk)
        ex = 1.5 * float(expr.k_outliers)
        return replace(
            b, bpe_payload=effective_bpe(expr), block_elems=expr.block_size, k_align=expr.block_size,
            unpack_ops_by_operand=tuple((op, ops + ex) for op, ops in b.unpack_ops_by_operand),
            pack_ops_per_elem=b.pack_ops_per_elem + 3.0 * float(expr.k_outliers),
            load_efficiency=max(0.82, b.load_efficiency - 0.04), store_efficiency=max(0.80, b.store_efficiency - 0.05),
        )
    if isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if active:
            widest = max(active, key=lambda s: s.width)
            b = codec_expr_structure(widest.codec)
            return replace(b, bpe_payload=effective_bpe(expr), load_efficiency=max(0.85, b.load_efficiency - 0.03))
    if isinstance(expr, ResidualCode):
        b = codec_expr_structure(expr.base)
        r = codec_expr_structure(expr.residual)
        return replace(
            b, bpe_payload=effective_bpe(expr),
            pack_ops_per_elem=b.pack_ops_per_elem + r.pack_ops_per_elem + 2.0,
            requires_aot=b.requires_aot or r.requires_aot,
            load_efficiency=max(0.82, b.load_efficiency - 0.04),
        )
    if isinstance(expr, SubspaceSplitSum):
        b = codec_expr_structure(expr.complement)
        return replace(b, bpe_payload=effective_bpe(expr))
    if isinstance(expr, RecurrentCarryCodec):
        b = codec_expr_structure(expr.base)
        return replace(b, bpe_payload=effective_bpe(expr))
    if isinstance(expr, KVCacheCodec):
        b = codec_expr_structure(expr.cold)
        return replace(b, bpe_payload=effective_bpe(expr))
    return CodecStructure(bpe_payload=effective_bpe(expr))


_codec_expr_structure = codec_expr_structure


def best_hw_operand_for_codec(expr: CodecExpr, node: str | NodeArch) -> HwOperand:
    """Match a ``CodecExpr`` to the fastest supported ``HwOperand`` on ``node``."""
    arch = resolve_target_node(node)
    unw = unwrap_codec_transforms(expr.payload if isinstance(expr, WireCodecExpr) else expr)
    if isinstance(unw.core, (CodecAtom, StreamLutCode)):
        return unw.core.best_hw_operand(arch)
    st = codec_expr_structure(expr)
    best = arch.best_mma_operand(st.supported_operands())
    if best is not None:
        return best
    return HwOperand.BF16 if arch.supports_mma(HwOperand.BF16) else HwOperand.F32


def evaluate_codec_expr(
    expr: CodecExpr, *, channel_energies: Sequence[float] | None = None,
    tensor_moments: TensorMoments | None = None, partner_bases: Sequence[OrthoBasis] | None = None,
    m: int = 8, n: int = 4096, k: int = 4096, bw_gbs: float | None = None,
    node_arch: str | NodeArch = M5_ULTRA_NODE, basis_hoisted: bool = True,
    depth_L: int = 3, temperature: float = 0.7,
) -> tuple[float, float, float, float]:
    node = resolve_target_node(node_arch)
    mom = evaluate_operator_moments(expr, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases)
    kl_val = mom.analytical_kl(depth_L=depth_L, temperature=temperature)
    eff_bw = max((bw_gbs if bw_gbs is not None else node.total_dram_bw_gbs) * node.mem_bw_efficiency, 1.0)

    def _sub_t(
        sub: CodecExpr,
        *,
        ce: Sequence[float] | None = None,
        k_val: int = k,
        bh: bool = basis_hoisted,
    ) -> float:
        return evaluate_codec_expr(
            sub, channel_energies=ce, m=m, n=n, k=k_val, bw_gbs=bw_gbs,
            node_arch=node, basis_hoisted=bh, depth_L=depth_L, temperature=temperature,
        )[3]

    if isinstance(expr, DiagonalGauge):
        t_in = _sub_t(expr.inner, ce=channel_energies)
        t_us = t_in if expr.folded_into_norm else (t_in + node.launch_alpha_us + (float(m) * float(k) * 4.0 / (eff_bw * 1e9)) * 1e6)
    elif isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if not active:
            t_us = 0.0
        else:
            t_us = node.launch_alpha_us + sum(
                max(0.0, _sub_t(s.codec, k_val=s.width, bh=basis_hoisted) - node.launch_alpha_us)
                for s in active
            )
    elif isinstance(expr, SubspaceSplitSum):
        t_c = _sub_t(expr.complement)
        st = codec_expr_structure(expr.subspace)
        t_us = t_c + derive_local_linear_cost(node, st, m, expr.rank_r, k, basis_hoisted=True).time_us + derive_local_linear_cost(node, st, m, n, expr.rank_r, basis_hoisted=True).time_us
    elif isinstance(expr, ResidualCode):
        t_b = _sub_t(expr.base)
        if expr.rank_r > 0:
            st = codec_expr_structure(expr.residual)
            t_us = t_b + derive_local_linear_cost(node, st, m, expr.rank_r, k, basis_hoisted=True).time_us + derive_local_linear_cost(node, st, m, n, expr.rank_r, basis_hoisted=True).time_us
        else:
            t_us = t_b + max(0.0, _sub_t(expr.residual) - node.launch_alpha_us)
    elif isinstance(expr, RecurrentCarryCodec):
        t_us = node.launch_alpha_us + (float(m) * float(k) * (mom.bpe / 8.0) * 2.0 / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        tot_e = float(m) * float(expr.effective_seq_len) * float(n) * float(k) * 2.0 * expr.effective_storage_factor
        _, hbw = derive_codec_bw(node, codec_expr_structure(expr.hot), basis_hoisted=expr.basis_hoisted_qk)
        _, cbw = derive_codec_bw(node, codec_expr_structure(expr.cold), basis_hoisted=expr.basis_hoisted_qk)
        t_us = node.launch_alpha_us + (hf * tot_e * 2.0 / ((hbw or eff_bw) * 1e9) + (1.0 - hf) * tot_e * 2.0 / ((cbw or eff_bw) * 1e9)) * 1e6
    elif isinstance(expr, WireCodecExpr):
        ps = codec_expr_structure(expr.payload)
        bf16_b = float(m) * float(n) * 2.0
        wire_b = ps.header_bytes_fixed + float(m) * float(n) * (mom.bpe / 8.0)
        enc_g, dec_g = derive_codec_bw(node, ps, basis_hoisted=basis_hoisted)
        t_enc = 0.0 if mom.bpe >= 16.0 else (node.launch_alpha_us + (bf16_b / (max(enc_g, 1.0) * 1e9)) * 1e6)
        t_dec = 0.0 if mom.bpe >= 16.0 else (node.launch_alpha_us + (bf16_b / (max(dec_g, 1.0) * 1e9)) * 1e6)
        t_wire = (wire_b / (max(expr.link_gbs, 0.1) * 1e9)) * 1e6
        t_us = expr.latency_us + t_enc + (max(t_wire, t_dec) if expr.pipelined else (t_wire + t_dec))
    else:
        t_us = derive_local_linear_cost(node, codec_expr_structure(expr), m, n, k, basis_hoisted=basis_hoisted).time_us
    return (round(mom.bpe, 3), round(mom.snr_db, 2), kl_val, round(t_us, 3))


# ============================================================================
# 5. CodecExpr <-> CodecDescriptor Factorized Lowering & Wire Projection
# ============================================================================

_ATOM_KIND_TO_ID: dict[AtomKind, AtomId] = {
    AtomKind.BF16: AtomId.BF16, AtomKind.INT4: AtomId.INT4_SYM, AtomKind.INT6: AtomId.INT6_SYM,
    AtomKind.INT8: AtomId.INT8_SYM, AtomKind.LUT4_16: AtomId.LUT4_16, AtomKind.FP4_E2M1: AtomId.FP4_E2M1,
    AtomKind.FP8_E4M3: AtomId.FP8_E4M3, AtomKind.RVQ_27B: AtomId.RVQ_27B, AtomKind.FP32: AtomId.FP32,
    AtomKind.ZERO: AtomId.ZERO, AtomKind.STREAM_LUT_I8: AtomId.STREAM_LUT_I8,
}
_ATOM_ID_TO_ATOM: dict[AtomId, CodecAtom] = {
    AtomId.BF16: ATOM_WIRE_BF16, AtomId.FP16: ATOM_WIRE_BF16, AtomId.FP32: ATOM_FP32,
    AtomId.INT4_SYM: ATOM_INT4, AtomId.INT4_ASYM_ZP: ATOM_INT4, AtomId.INT6_SYM: ATOM_INT6,
    AtomId.INT8_SYM: ATOM_INT8, AtomId.LUT4_16: ATOM_LUT4_16, AtomId.FP4_E2M1: ATOM_FP4_E2M1,
    AtomId.FP8_E4M3: ATOM_FP8_E4M3, AtomId.RVQ_27B: ATOM_RVQ_27B, AtomId.ZERO: ATOM_ZERO,
}
_ATOM_DEFAULT_SCALE: dict[AtomId, ScaleFmt] = {
    AtomId.BF16: ScaleFmt.NONE, AtomId.FP16: ScaleFmt.NONE, AtomId.FP32: ScaleFmt.NONE,
    AtomId.INT4_SYM: ScaleFmt.BLK64_FP16, AtomId.INT6_SYM: ScaleFmt.BLK64_FP16, AtomId.INT8_SYM: ScaleFmt.BLK64_FP16,
    AtomId.LUT4_16: ScaleFmt.BLK64_FP16, AtomId.FP4_E2M1: ScaleFmt.BLK16_FP8_E4M3, AtomId.FP8_E4M3: ScaleFmt.BLK32_E8M0,
    AtomId.INT4_ASYM_ZP: ScaleFmt.BLK64_FP16_ZP, AtomId.RVQ_27B: ScaleFmt.BLK64_FP16, AtomId.QJL_1B: ScaleFmt.BLK64_FP16,
    AtomId.ZERO: ScaleFmt.NONE, AtomId.STREAM_LUT_I8: ScaleFmt.PER_ROW_FP32,
}
_ATOM_DEFAULT_LUT: dict[AtomId, LutKind] = {
    AtomId.LUT4_16: LutKind.LUT16_F32, AtomId.FP4_E2M1: LutKind.NVFP4_GSCALE, AtomId.STREAM_LUT_I8: LutKind.LUT_I8_SRAM,
}


def descriptor_to_codec_expr(desc: CodecDescriptor) -> CodecExpr:
    if desc.atom == AtomId.STREAM_LUT_I8:
        core: CodecExpr = StreamLutCode(2, 1, 1, "int8" if desc.lut_kind == LutKind.LUT_I8_SRAM else "f32", True, block_size=64, scale_fmt=desc.scale_fmt)
    elif desc.atom == AtomId.QJL_1B:
        core = StreamLutCode(1, 1, 1, "int8", True, block_size=64, scale_fmt=desc.scale_fmt)
    else:
        core = _ATOM_ID_TO_ATOM[desc.atom]
    expr: CodecExpr = core
    if desc.sparse_k > 0:
        out_atom = ATOM_INT8 if desc.sparse_dt == SparseDtype.INT8 else (ATOM_FP32 if desc.sparse_dt == SparseDtype.FP32 else ATOM_WIRE_BF16)
        expr = SparseOutlierSplit(desc.sparse_k, 64, out_atom, expr, float(desc.sparse_k * (8 + desc.sparse_val_bytes * 8)))
    if desc.basis == BasisKind.FWHT64:
        expr = OrthoWrap(antithetic_fwht64_basis(desc.walsh_row) if desc.walsh_row else RAD_FWHT64_BASIS, expr)
    elif desc.basis == BasisKind.RHT64:
        expr = OrthoWrap(OrthoBasis(OrthoKind.ROTATION, axis=-1, block_size=64), expr)
    return expr


def lower_expr_to_descriptor(expr: CodecExpr) -> CodecDescriptor | None:
    basis, walsh_row, sparse_k, sparse_dt = BasisKind.IDENTITY, 0, 0, SparseDtype.BF16
    cur: Any = expr
    while True:
        if isinstance(cur, DiagonalGauge):
            cur = cur.inner
        elif isinstance(cur, WireCodecExpr):
            if cur.carry_codec is not None:
                return None
            cur = cur.payload
        elif isinstance(cur, KVCacheCodec):
            cur = cur.cold
        elif isinstance(cur, OrthoWrap):
            if cur.basis.kind == OrthoKind.RADEMACHER_FWHT:
                basis = BasisKind.FWHT64
                if (d_rec := recover_walsh_row64(int(cur.basis.rad_sign_mask) ^ int(RAD_FWHT64_BASIS.rad_sign_mask))) is not None:
                    walsh_row = d_rec
            elif cur.basis.kind == OrthoKind.PLAIN_FWHT:
                basis = BasisKind.FWHT64
            elif cur.basis.kind == OrthoKind.ROTATION:
                basis = BasisKind.RHT64
            cur = cur.inner
        elif isinstance(cur, SparseOutlierSplit):
            if cur.block_size != 64 or not (0 <= cur.k_outliers <= 7):
                return None
            sparse_k = int(cur.k_outliers)
            if isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.INT8:
                sparse_dt = SparseDtype.INT8
            elif isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.FP32 and cur.meta_bits_per_block and cur.meta_bits_per_block >= sparse_k * 40.0:
                sparse_dt = SparseDtype.FP32
            else:
                sparse_dt = SparseDtype.BF16
            cur = cur.bulk
        else:
            break
    if isinstance(cur, StreamLutCode):
        return CodecDescriptor(
            AtomId.STREAM_LUT_I8, cur.scale_fmt, basis, walsh_row, sparse_k, sparse_dt,
            LutKind.LUT_I8_SRAM if cur.codebook_codomain == "int8" else LutKind.LUT16_F32,
        )
    if not isinstance(cur, CodecAtom) or cur.kind not in _ATOM_KIND_TO_ID:
        return None
    aid = _ATOM_KIND_TO_ID[cur.kind]
    return CodecDescriptor(aid, _ATOM_DEFAULT_SCALE[aid], basis, walsh_row, sparse_k, sparse_dt, _ATOM_DEFAULT_LUT.get(aid, LutKind.NONE))


def codec_expr_to_wire_codec_name(expr: CodecExpr) -> str:
    """Map any composed ``CodecExpr`` to its canonical ABI wire codec tag."""
    payload = expr.payload if isinstance(expr, WireCodecExpr) else expr
    unw = unwrap_codec_transforms(payload)
    has_had = any(b.is_hadamard for b in unw.ortho_bases)
    core: CodecExpr = unw.core
    sparse_k = 0
    if isinstance(core, SparseOutlierSplit):
        sparse_k = int(core.k_outliers)
        bu = unwrap_codec_transforms(core.bulk)
        has_had = has_had or any(b.is_hadamard for b in bu.ortho_bases)
        core = bu.core
    elif isinstance(core, BlockSplitSum):
        active = [s for s in core.strata if s.width > 0]
        if active:
            widest = max(active, key=lambda s: s.width)
            return codec_expr_to_wire_codec_name(widest.codec)
    elif isinstance(core, ResidualCode):
        return codec_expr_to_wire_codec_name(core.base)
    elif isinstance(core, RecurrentCarryCodec):
        return codec_expr_to_wire_codec_name(core.base)
    elif isinstance(core, KVCacheCodec):
        return codec_expr_to_wire_codec_name(core.cold)

    if isinstance(core, CodecAtom):
        if core.kind == AtomKind.BF16:
            base = "bf16"
        elif core.kind == AtomKind.FP32:
            base = "fp32"
        elif core.kind == AtomKind.ZERO:
            base = "zero"
        elif core.kind == AtomKind.FP4_E2M1:
            base = "nvfp4_pk"
        elif core.kind == AtomKind.FP8_E4M3:
            base = "fp8"
        elif core.kind == AtomKind.INT8:
            base = "had8" if has_had else "int8"
        elif core.kind == AtomKind.INT6:
            base = "had6_pk" if has_had else "int6"
        elif core.kind == AtomKind.INT4:
            base = "had4" if has_had else "int4"
        elif core.kind == AtomKind.LUT4_16:
            base = "had_lut4" if has_had else "lut4"
        else:
            base = core.kind.value
    elif isinstance(core, StreamLutCode):
        base = f"had_slut{core.bits_per_index}b" if has_had else f"slut{core.bits_per_index}b"
    else:
        base = payload.label()
    return f"sp{sparse_k}_{base}" if sparse_k > 0 else base


def project_wire_codec_expr(expr: CodecExpr) -> tuple[str, str, float, int]:
    payload = expr.payload if isinstance(expr, WireCodecExpr) else expr
    unw = unwrap_codec_transforms(payload)
    basis = next(
        ("fwht64" if b.is_hadamard else "rht64" for b in unw.ortho_bases if b.is_hadamard or b.kind == OrthoKind.ROTATION),
        "id",
    )
    core = unw.core
    if isinstance(core, SparseOutlierSplit):
        bu = unwrap_codec_transforms(core.bulk)
        if basis == "id" and any(b.is_hadamard for b in bu.ortho_bases):
            basis = "fwht64"
        return codec_expr_to_wire_codec_name(payload), basis, float(effective_bpe(expr)), max(1, int(core.block_size))
    if isinstance(core, CodecAtom):
        name = codec_expr_to_wire_codec_name(payload)
        blk = {AtomKind.BF16: 1, AtomKind.FP32: 1, AtomKind.ZERO: 1, AtomKind.FP4_E2M1: 16, AtomKind.FP8_E4M3: 32}.get(core.kind, 64)
    else:
        name = codec_expr_to_wire_codec_name(payload)
        blk = max(1, int(core.block_size)) if isinstance(core, StreamLutCode) else (64 if basis != "id" else 1)
    return name, basis, float(effective_bpe(expr)), blk


def infer_wire_codec_expr(name: str, bits_per_elem: float, basis: str) -> CodecExpr:
    key, bkey = name.strip().lower(), basis.strip().lower()
    if key in ("zero", "null", "atom_zero") or bits_per_elem == 0.0:
        return ATOM_ZERO
    sparse_k = 0
    if key.startswith("sp") and "_" in key:
        head, tail = key.split("_", 1)
        if head[2:].isdigit():
            sparse_k, key = int(head[2:]), tail
    elif key.startswith("sel_top") or key.startswith("sel"):
        for k_cand in (4, 2, 1):
            if f"top{k_cand}" in key or f"sel{k_cand}" in key:
                sparse_k = k_cand
                break
    use_had = bkey in ("fwht64", "had64", "fwht") or ("had" in key) or ("slut" in key) or ("stream_lut" in key)
    use_rot = bkey in ("rht64", "rot", "rotation")
    if "bf16" in key or "bfloat16" in key:
        core: CodecExpr = ATOM_WIRE_BF16
        use_had = False
    elif "fp32" in key or "f32" in key or "float32" in key:
        core = ATOM_FP32
        use_had = False
    elif "nvfp4" in key or "fp4" in key:
        core = ATOM_FP4_E2M1
    elif "fp8" in key or "mxfp8" in key:
        core = ATOM_FP8_E4M3
    elif "slut" in key or "stream_lut" in key:
        bits = 4 if "4b" in key else (3 if "3b" in key else 2)
        core = StreamLutCode(bits_per_index=bits, codebook_codomain="int8", dyadic_default=(bits <= 2), scale_fmt=ScaleFmt.PER_ROW_FP32)
    elif "lut4" in key:
        core = ATOM_LUT4_16
    elif "rvq" in key:
        core = ATOM_RVQ_27B
    elif "int4" in key or "had4" in key or key == "i4":
        core = ATOM_INT4
    elif "int6" in key or "had6" in key or key == "i6":
        core = ATOM_INT6
    elif "int8" in key or "had8" in key or "raw_u8" in key or key == "i8":
        core = ATOM_INT8
    elif bits_per_elem > 0.0:
        core = ATOM_INT4 if bits_per_elem <= 4.5 else (ATOM_INT6 if bits_per_elem <= 6.5 else (ATOM_INT8 if bits_per_elem <= 8.5 else (ATOM_WIRE_BF16 if bits_per_elem <= 16.0 else ATOM_FP32)))
    else:
        core = ATOM_WIRE_BF16
    if sparse_k > 0:
        core = SparseOutlierSplit(sparse_k, 64, ATOM_WIRE_BF16, core)
    if use_had:
        return OrthoWrap(RAD_FWHT64_BASIS, core)
    if use_rot:
        return OrthoWrap(OrthoBasis(OrthoKind.ROTATION, axis=-1, block_size=64), core)
    return core


def resolve_wire_codec_fields(
    name: str, bits_per_elem: float, basis: str, codec_expr: CodecExpr | None
) -> tuple[str, str, float, CodecExpr]:
    if codec_expr is not None:
        dn, db, dbpe, _ = project_wire_codec_expr(codec_expr)
        return dn, (basis or db), (bits_per_elem if bits_per_elem >= 0.0 else dbpe), codec_expr
    eb = basis or ("fwht64" if "had" in name.lower() else "id")
    inf = infer_wire_codec_expr(name, bits_per_elem, eb)
    return name, eb, (bits_per_elem if bits_per_elem >= 0.0 else float(effective_bpe(inf))), inf


# ============================================================================
# 6. Pareto Image Synthesis, Wire Codec Selection, and Compositional Helpers
# ============================================================================


@dataclass(frozen=True)
class CodecFrontierPoint:
    expr: CodecExpr
    bpe: float
    snr_db: float
    kl: float
    time_us: float
    lyapunov_shift: float
    bulk_bpe: float
    is_high_prec_fallback: bool = False
    infeasibility_certificate: str = ""


def _convex_lower_hull_2d(pts: list[CodecFrontierPoint], x_attr: str) -> list[CodecFrontierPoint]:
    pareto: list[CodecFrontierPoint] = []
    best_kl = math.inf
    for p in sorted(pts, key=lambda pt: (float(getattr(pt, x_attr)), pt.kl, pt.time_us, pt.bpe)):
        if p.kl < best_kl - 1e-12:
            pareto.append(p)
            best_kl = p.kl
    hull: list[CodecFrontierPoint] = []
    for p in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            xa, xb, xp = float(getattr(a, x_attr)), float(getattr(b, x_attr)), float(getattr(p, x_attr))
            if (b.kl - a.kl) * (xp - xb) >= (p.kl - b.kl) * (xb - xa):
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def synthesize_codec_frontier(
    node_or_link: str | NodeArch | DirectedLink,
    *,
    tensor_moments: TensorMoments | None = None,
    max_bulk_bpe: float = 4.5,
    allow_high_prec_fallback: bool = False,
    depth_L: int = 3,
    temperature: float = 0.7,
    m: int = 8,
    n: int = 4096,
    k: int = 4096,
    max_lyapunov_shift: float = 0.015,
) -> tuple[CodecFrontierPoint, ...]:
    """Return the convex Pareto image in ``(bpe, snr_db/kl, time_us)`` composed
    from ~4 bpe non-outlier bulk atoms + ``OrthoWrap(FWHT64)`` +
    ``SparseOutlierSplit(k in {0,1,2,4})`` + ``BlockSplitSum`` + ``ResidualCode``.

    High-precision bulk (``bulk_bpe > max_bulk_bpe``) is admitted ONLY when
    ``allow_high_prec_fallback=True`` or no ``<= max_bulk_bpe`` candidate is
    Lyapunov-feasible.
    """
    if isinstance(node_or_link, DirectedLink):
        is_link, node = True, M5_ULTRA_NODE
        link_gbs, link_lat = float(node_or_link.rate_gbs), float(node_or_link.latency_us)
    else:
        is_link, node = False, resolve_target_node(node_or_link)
        link_gbs, link_lat = 0.0, 0.0
    nt, kt = max(1, int(n)), max(1, int(k))

    def _maybe_wire(ex: CodecExpr) -> CodecExpr:
        return WireCodecExpr(ex, link_gbs=link_gbs, latency_us=link_lat, pipelined=True) if is_link else ex

    lut4_i8 = StreamLutCode(bits_per_index=4, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.PER_ROW_FP32)
    lut2_i8 = StreamLutCode(bits_per_index=2, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.PER_ROW_FP32)
    bulk_atoms: list[CodecExpr] = [
        ATOM_INT4,
        ATOM_FP4_E2M1,
        lut4_i8,
        lut2_i8,
        ATOM_LUT4_16,
    ]
    low_bulk_leaves = [a for a in bulk_atoms if bulk_bpe_of(a) <= max_bulk_bpe + 1e-9]
    outliers: tuple[CodecAtom, ...] = (ATOM_FP8_E4M3, ATOM_WIRE_BF16) if node.supports_mma(HwOperand.FP8) else (ATOM_WIRE_BF16, ATOM_FP8_E4M3)
    hp_stratum: CodecExpr = ATOM_FP8_E4M3 if node.supports_mma(HwOperand.FP8) else ATOM_WIRE_BF16

    low_cands: list[CodecExpr] = []
    for leaf in low_bulk_leaves:
        low_cands.append(_maybe_wire(leaf))
        low_cands.append(_maybe_wire(OrthoWrap(RAD_FWHT64_BASIS, leaf)))
        for k_out in (1, 2, 4):
            for out_atom in outliers:
                low_cands.append(_maybe_wire(OrthoWrap(RAD_FWHT64_BASIS, SparseOutlierSplit(k_out, 64, out_atom, leaf))))
    if not is_link and kt >= 128 and (kt % 64) == 0:
        for k_hp in (64, 128):
            if k_hp < kt and (kt - k_hp) >= kt // 2:
                k_blk = kt - k_hp
                for bc in (
                    ATOM_INT4,
                    OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4),
                    ATOM_FP4_E2M1,
                    lut4_i8,
                    OrthoWrap(RAD_FWHT64_BASIS, lut4_i8),
                    lut2_i8,
                    OrthoWrap(RAD_FWHT64_BASIS, lut2_i8),
                    OrthoWrap(RAD_FWHT64_BASIS, ATOM_LUT4_16),
                ):
                    if bulk_bpe_of(bc) <= max_bulk_bpe + 1e-9:
                        low_cands.append(BlockSplitSum((BlockStratum("hi", k_hp, hp_stratum), BlockStratum("bulk", k_blk, bc)), k_total=kt))
    if not is_link and min(nt, kt) >= 128:
        for bc in (OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4), ATOM_FP4_E2M1):
            if bulk_bpe_of(bc) <= max_bulk_bpe + 1e-9:
                low_cands.append(ResidualCode(bc, ATOM_INT8, rank_r=16, n_total=nt, k_total=kt, mmse_gauge=True))
                low_cands.append(ResidualCode(bc, bc, rank_r=0, n_total=nt, k_total=kt, mmse_gauge=True))
    elif is_link:
        low_cands.append(_maybe_wire(ResidualCode(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4), OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4), 0, nt, kt, True)))

    def _score(exprs: Sequence[CodecExpr], *, is_fallback: bool, cert: str) -> list[CodecFrontierPoint]:
        pts: list[CodecFrontierPoint] = []
        for ex in exprs:
            mom = evaluate_operator_moments(ex, tensor_moments=tensor_moments)
            bpe, snr, kl, tus = evaluate_codec_expr(
                ex, tensor_moments=tensor_moments, m=m, n=nt, k=kt,
                node_arch=node, basis_hoisted=not is_link, depth_L=depth_L, temperature=temperature,
            )
            pts.append(CodecFrontierPoint(
                expr=ex, bpe=bpe, snr_db=snr, kl=kl, time_us=tus,
                lyapunov_shift=mom.lyapunov_shift, bulk_bpe=round(bulk_bpe_of(ex), 3),
                is_high_prec_fallback=is_fallback, infeasibility_certificate=cert,
            ))
        return pts

    low_scored = _score(low_cands, is_fallback=False, cert="")
    low_feasible = [p for p in low_scored if p.lyapunov_shift <= max_lyapunov_shift]

    pool: list[CodecFrontierPoint] = list(low_feasible)
    need_fallback = allow_high_prec_fallback or (len(low_feasible) == 0)
    if need_fallback:
        cert = ""
        if not low_feasible and not allow_high_prec_fallback:
            min_sh = min((p.lyapunov_shift for p in low_scored), default=math.inf)
            cert = f"no_bulk_le_{max_bulk_bpe:.2f}_lyapunov_feasible(min_shift={min_sh:.6g}>{max_lyapunov_shift:.6g})"
        hp_cands: list[CodecExpr] = [
            _maybe_wire(ATOM_INT6),
            _maybe_wire(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)),
            _maybe_wire(OrthoWrap(RAD_FWHT64_BASIS, SparseOutlierSplit(2, 64, ATOM_WIRE_BF16, ATOM_INT6))),
            _maybe_wire(ATOM_INT8),
            _maybe_wire(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT8)),
            _maybe_wire(ATOM_FP8_E4M3),
            _maybe_wire(ATOM_WIRE_BF16),
        ]
        hp_scored = _score(hp_cands, is_fallback=not allow_high_prec_fallback, cert=cert)
        pool.extend([p for p in hp_scored if p.lyapunov_shift <= max_lyapunov_shift] or hp_scored)

    if not pool:
        pool = low_scored

    hull_bpe = _convex_lower_hull_2d(pool, "bpe")
    hull_time = _convex_lower_hull_2d(pool, "time_us")
    merged: dict[str, CodecFrontierPoint] = {}
    for p in (*hull_bpe, *hull_time):
        key = p.expr.label()
        if key not in merged or (p.time_us, p.kl, p.bpe) < (merged[key].time_us, merged[key].kl, merged[key].bpe):
            merged[key] = p
    return tuple(sorted(merged.values(), key=lambda p: (p.bpe, p.time_us, p.kl)))


def select_wire_codec_expr(
    nbytes_bf16: int,
    link_gbs: float,
    latency_us: float = 1.5,
    *,
    node: str | NodeArch = "m5_max",
    max_kl: float = 0.01,
    max_bulk_bpe: float = 4.5,
    pipelined: bool = True,
    tensor_moments: TensorMoments | None = None,
) -> WireCodecExpr:
    """Select the fastest KL-feasible Pareto-optimal ``WireCodecExpr`` directly
    from ``synthesize_codec_frontier`` (including ~4 bpe bulk + sparse-outlier
    wire codecs).
    """
    arch = resolve_target_node(node)
    n_elems = max(1, int(nbytes_bf16) // 2)
    bf16_wire = WireCodecExpr(ATOM_WIRE_BF16, link_gbs=float(link_gbs), latency_us=float(latency_us), pipelined=bool(pipelined))
    if n_elems < 64 or (n_elems % 64) != 0 or max_kl <= 0.0:
        return bf16_wire

    wire_link = DirectedLink(0, 1, 1, max(0.1, float(link_gbs)), max(0.0, float(latency_us)))
    frontier = synthesize_codec_frontier(
        wire_link, tensor_moments=tensor_moments, max_bulk_bpe=max_bulk_bpe,
        allow_high_prec_fallback=False, depth_L=1, m=1, n=n_elems, k=64,
    )
    online_ok = [pt for pt in frontier if pt.kl <= max_kl and not codec_expr_structure(pt.expr).requires_aot]
    if not online_ok:
        frontier_hp = synthesize_codec_frontier(
            wire_link, tensor_moments=tensor_moments, max_bulk_bpe=max_bulk_bpe,
            allow_high_prec_fallback=True, depth_L=1, m=1, n=n_elems, k=64,
        )
        online_ok = [pt for pt in frontier_hp if pt.kl <= max_kl and not codec_expr_structure(pt.expr).requires_aot]

    candidates: list[WireCodecExpr] = [bf16_wire] + [
        WireCodecExpr(
            pt.expr.payload if isinstance(pt.expr, WireCodecExpr) else pt.expr,
            link_gbs=float(link_gbs), latency_us=float(latency_us), pipelined=bool(pipelined),
        )
        for pt in online_ok
    ]
    best_expr = bf16_wire
    best_key = (math.inf, math.inf, math.inf)
    for wexpr in candidates:
        bpe, _, kl, t_us = evaluate_codec_expr(
            wexpr, tensor_moments=tensor_moments, m=1, n=n_elems, k=64,
            node_arch=arch, basis_hoisted=False, depth_L=1,
        )
        if kl <= max_kl + 1e-12:
            key = (t_us, kl, bpe)
            if key < best_key:
                best_key, best_expr = key, wexpr
    return best_expr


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
    channel_norms: Sequence[float] | None, *, m: int, n: int, k: int,
    max_kl: float = 0.008, min_snr_db: float = 30.0, max_bpe: float | None = None,
    allow_residual_code: bool = True, allow_subspace_split: bool = True,
    allow_diagonal_gauge: bool = True, allow_ldlq: bool = True, allow_lut_atoms: bool = True,
    allow_two_term_residual: bool = True, depth_L: int = 3, depth_idx: int = 0,
    temperature: float = 0.7, max_lyapunov_shift: float = 0.015, bw_gbs: float | None = None,
    node_arch: str | NodeArch = M5_ULTRA_NODE, basis_hoisted: bool = True,
) -> CodecSynthesisResult:
    node, kt, nt = resolve_target_node(node_arch), int(k), int(n)
    energies = [float(v) ** 2 for v in channel_norms] if (channel_norms is not None and len(channel_norms) == kt) else [10.0 / ((i + 1) ** 1.15) for i in range(kt)]
    ranked_asc = tuple(sorted(range(kt), key=lambda i: energies[i]))
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    rm = RoundingMode.LDLQ_HESSIAN if allow_ldlq else RoundingMode.RTN
    wrap = (lambda e: DiagonalGauge(e, 0.5, True)) if allow_diagonal_gauge else (lambda e: e)
    lut4_i8 = StreamLutCode(bits_per_index=4, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.PER_ROW_FP32)
    lut2_i8 = StreamLutCode(bits_per_index=2, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.PER_ROW_FP32)
    fwht_i4, fwht_i6, fwht_i8 = wrap(OrthoWrap(basis, ATOM_INT4.with_rounding(rm))), wrap(OrthoWrap(basis, ATOM_INT6.with_rounding(rm))), wrap(OrthoWrap(basis, ATOM_INT8.with_rounding(rm)))
    fwht_lut4, fwht_lut4_i8, fwht_lut2_i8 = wrap(OrthoWrap(basis, ATOM_LUT4_16.with_rounding(rm))), wrap(OrthoWrap(basis, lut4_i8)), wrap(OrthoWrap(basis, lut2_i8))
    g_fp4, g_fp8 = wrap(ATOM_FP4_E2M1.with_rounding(rm)), wrap(ATOM_FP8_E4M3.with_rounding(rm))
    hp = g_fp8 if node.supports_mma(HwOperand.FP8) else ATOM_WIRE_BF16
    sel2_i4, sel2_i6, sel2_lut4 = SparseOutlierSplit(2, 64, hp, fwht_i4), SparseOutlierSplit(2, 64, hp, fwht_i6), SparseOutlierSplit(2, 64, hp, fwht_lut4)

    cands: list[CodecExpr] = [
        ATOM_INT8.with_rounding(rm), ATOM_INT6.with_rounding(rm), ATOM_INT4.with_rounding(rm),
        fwht_i8, fwht_i6, fwht_i4, g_fp8, g_fp4, sel2_i6, sel2_i4,
    ]
    if allow_lut_atoms:
        cands.extend((lut4_i8, lut2_i8, fwht_lut4_i8, fwht_lut2_i8, fwht_lut4, sel2_lut4))
    if allow_residual_code and min(nt, kt) >= 128:
        for base_c in ([g_fp4, fwht_i4, fwht_i6] + ([fwht_lut4_i8, fwht_lut4] if allow_lut_atoms else [])):
            for r in (16, 32):
                if r * 4 < min(nt, kt):
                    cands.append(ResidualCode(base_c, ATOM_INT8, r, nt, kt, True))
        if allow_two_term_residual:
            cands.extend((ResidualCode(g_fp4, g_fp4, 0, nt, kt, True), ResidualCode(fwht_i4, fwht_i4, 0, nt, kt, True)))
    if allow_subspace_split and kt >= 256:
        for r in (16, 32, 64):
            if r * 8 <= kt:
                for comp in ([fwht_i4, sel2_i4, fwht_i6, g_fp4] + ([fwht_lut4_i8, fwht_lut4] if allow_lut_atoms else [])):
                    cands.append(SubspaceSplitSum(r, kt, hp, comp))
    if kt >= 128 and (kt % 64) == 0:
        bulks: list[CodecExpr] = [ATOM_INT4.with_rounding(rm), fwht_i4, sel2_i4, ATOM_INT6.with_rounding(rm), fwht_i6, sel2_i6, g_fp4] + ([lut4_i8, fwht_lut4_i8, lut2_i8, fwht_lut2_i8, fwht_lut4] if allow_lut_atoms else [])
        mids: tuple[CodecExpr, ...] = (fwht_i6, sel2_i6, g_fp8, fwht_i8)
        for k_hp in sorted({w for w in (0, 64, 128) if w < kt}):
            rem = kt - k_hp
            for mf in (0.0, 0.0625, 0.125, 0.25):
                k_mid = (int(rem * mf) // 64) * 64
                k_bulk = ((rem - k_mid) // 64) * 64
                k_hpe = kt - k_bulk - k_mid
                if k_bulk <= 0 or (k_mid == 0 and k_hpe == 0):
                    continue
                for bc in bulks:
                    if k_mid == 0 and k_hpe > 0:
                        cands.append(BlockSplitSum((BlockStratum("hi", k_hpe, hp), BlockStratum("bulk", k_bulk, bc)), ranked_asc, kt))
                    elif k_mid > 0:
                        for mc in mids:
                            if effective_bpe(mc) > effective_bpe(bc):
                                strata = ((BlockStratum("hi", k_hpe, hp),) if k_hpe > 0 else ()) + (BlockStratum("mid", k_mid, mc), BlockStratum("bulk", k_bulk, bc))
                                cands.append(BlockSplitSum(strata, ranked_asc, kt))

    scored = [
        (e, *evaluate_codec_expr(e, channel_energies=energies, m=m, n=nt, k=kt, bw_gbs=bw_gbs, node_arch=node, basis_hoisted=basis_hoisted, depth_L=depth_L, temperature=temperature), evaluate_operator_moments(e, channel_energies=energies).lyapunov_stable(max_lyapunov_shift))
        for e in cands
    ]
    stable = [r for r in scored if r[5]] or scored
    feas = [r for r in stable if r[2] >= min_snr_db and r[3] <= max_kl and (max_bpe is None or r[1] <= max_bpe)]
    if feas:
        best = min(feas, key=lambda r: (r[4], r[3], r[1]))
    elif max_bpe is not None and (fit := [r for r in stable if r[1] <= max_bpe]):
        mk = min(r[3] for r in fit)
        best = min([r for r in fit if r[3] <= max(mk * 1.25, mk + 5e-4)], key=lambda r: (r[4], r[3], r[1]))
    else:
        best = min(stable, key=lambda r: (r[3], r[4]))
    bt = max(best[4], 1e-6)
    flops = 2.0 * float(m) * float(nt) * float(kt)
    bf16_b = 2.0 * (float(nt) * float(kt) + float(m) * float(kt) + float(m) * float(nt))
    return CodecSynthesisResult(best[0], best[1], best[2], best[3], best[4], len(scored), round(flops / (bt * 1e6), 2), round(bf16_b / (bt * 1e3), 1))


_TARGET_ALIASES: dict[str, str] = {
    "sm120": "sm120_rtx5090", "cuda_sm120": "sm120_rtx5090", "rtx_5090": "sm120_rtx5090",
    "m5": "m5_ultra", "metal": "m5_ultra", "as5": "as5_metal4",
}


def resolve_target_node(target: str | NodeArch) -> NodeArch:
    if isinstance(target, NodeArch):
        return target
    key = target.strip().lower().replace("-", "_")
    return get_node_arch(_TARGET_ALIASES.get(key, key))


_OVERWRITE_MONOIDS = frozenset({"overwrite"})
_LINEAR_SCALAR_MONOIDS = frozenset({"overwrite", "c0_add", "c0_sum", "sum", "add", "c1_online_softmax", "online_softmax", "c1_online_lse", "online_lse", "c1_welford", "welford"})
_AFFINE_SCAN_MONOIDS = frozenset({"c2_affine_scan", "affine_scan"})
_NONLINEAR_MONOIDS = frozenset({"c0_max", "max", "c0_min", "min", "c0_prod", "prod", "mul"})
_ALL_MONOIDS = _LINEAR_SCALAR_MONOIDS | _AFFINE_SCAN_MONOIDS | _NONLINEAR_MONOIDS
_ORTHO_INVARIANT_OPS = frozenset({"rms_norm", "rmsnorm", "l2_norm", "l2norm", "dot", "dot_qk", "qk_dot", "softmax_qk", "qk_softmax", "grad_norm_sq", "norm_sq", "cosine_sim"})
_WEIGHT_ABSORBABLE_OPS = frozenset({"linear", "matmul", "gemm", "gemv", "bmm", "mm", "wcodec_linear", "moe_linear", "grouped_gemm"})


def adjoint_codec_expr(expr: CodecExpr) -> CodecExpr:
    if isinstance(expr, (CodecAtom, StreamLutCode)):
        return replace(expr, is_adjoint=not expr.is_adjoint)
    if isinstance(expr, DiagonalGauge):
        return replace(expr, inner=adjoint_codec_expr(expr.inner))
    if isinstance(expr, OrthoWrap):
        self_adj = expr.basis == IDENTITY_BASIS or expr.basis.is_hadamard or expr.basis.kind == OrthoKind.NONE
        return replace(expr, inner=adjoint_codec_expr(expr.inner), is_transposed=expr.is_transposed if self_adj else (not expr.is_transposed))
    if isinstance(expr, SparseOutlierSplit):
        return replace(expr, outlier=adjoint_codec_expr(expr.outlier), bulk=adjoint_codec_expr(expr.bulk))
    if isinstance(expr, BlockSplitSum):
        return replace(expr, strata=tuple(BlockStratum(s.name, s.width, adjoint_codec_expr(s.codec)) for s in expr.strata), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, SubspaceSplitSum):
        return replace(expr, subspace=adjoint_codec_expr(expr.subspace), complement=adjoint_codec_expr(expr.complement), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, ResidualCode):
        return replace(expr, base=adjoint_codec_expr(expr.base), residual=adjoint_codec_expr(expr.residual), n_total=expr.k_total, k_total=expr.n_total, is_adjoint=not expr.is_adjoint)
    if isinstance(expr, RecurrentCarryCodec):
        return replace(expr, base=adjoint_codec_expr(expr.base), carry=adjoint_codec_expr(expr.carry), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, KVCacheCodec):
        return replace(expr, hot=adjoint_codec_expr(expr.hot), cold=adjoint_codec_expr(expr.cold), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, WireCodecExpr):
        adj_carry = (
            replace(expr.carry_codec, base=adjoint_codec_expr(expr.carry_codec.base), carry=adjoint_codec_expr(expr.carry_codec.carry), is_adjoint=not expr.carry_codec.is_adjoint)
            if expr.carry_codec is not None else None
        )
        return replace(expr, payload=adjoint_codec_expr(expr.payload), carry_codec=adj_carry, is_adjoint=not expr.is_adjoint)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def is_homomorphic_for_monoid(expr: CodecExpr, monoid_kind: str, *, block_scalar_gain: bool = True) -> bool:
    mk = str(monoid_kind).strip().lower()
    if mk not in _ALL_MONOIDS:
        return False
    if isinstance(expr, WireCodecExpr):
        return is_homomorphic_for_monoid(expr.payload, mk, block_scalar_gain=block_scalar_gain)
    if isinstance(expr, CodecAtom):
        return True if mk in _OVERWRITE_MONOIDS else (expr.kind != AtomKind.RVQ_27B if mk in _NONLINEAR_MONOIDS else True)
    if isinstance(expr, StreamLutCode):
        return True if mk in _OVERWRITE_MONOIDS else ((expr.group_dim == 1 and expr.lattice_coset is None and expr.entropy_wrap is None) if mk in _NONLINEAR_MONOIDS else True)
    if isinstance(expr, OrthoWrap):
        if expr.basis == IDENTITY_BASIS or expr.basis.kind in (OrthoKind.NONE, OrthoKind.PERM):
            return is_homomorphic_for_monoid(expr.inner, mk, block_scalar_gain=block_scalar_gain)
        if expr.basis.kind in (OrthoKind.RADEMACHER_FWHT, OrthoKind.PLAIN_FWHT, OrthoKind.ROTATION):
            if mk in _NONLINEAR_MONOIDS or (mk in _AFFINE_SCAN_MONOIDS and not block_scalar_gain):
                return False
            return is_homomorphic_for_monoid(expr.inner, mk, block_scalar_gain=block_scalar_gain)
        return is_homomorphic_for_monoid(expr.inner, mk, block_scalar_gain=block_scalar_gain) if mk in (_OVERWRITE_MONOIDS | {"c0_add", "c0_sum", "sum", "add"}) else False
    if isinstance(expr, DiagonalGauge):
        if (mk in {"c1_welford", "welford"} and expr.alpha != 0.0) or mk in {"c0_prod", "prod", "mul"}:
            return False
        return is_homomorphic_for_monoid(expr.inner, mk, block_scalar_gain=block_scalar_gain)
    if isinstance(expr, SparseOutlierSplit):
        return False if mk in _NONLINEAR_MONOIDS else (is_homomorphic_for_monoid(expr.outlier, mk, block_scalar_gain=block_scalar_gain) and is_homomorphic_for_monoid(expr.bulk, mk, block_scalar_gain=block_scalar_gain))
    if isinstance(expr, BlockSplitSum):
        return all(is_homomorphic_for_monoid(s.codec, mk, block_scalar_gain=block_scalar_gain) for s in expr.strata if s.width > 0)
    if isinstance(expr, SubspaceSplitSum):
        if mk in _NONLINEAR_MONOIDS or (mk in _AFFINE_SCAN_MONOIDS and not block_scalar_gain):
            return False
        return is_homomorphic_for_monoid(expr.subspace, mk, block_scalar_gain=block_scalar_gain) and is_homomorphic_for_monoid(expr.complement, mk, block_scalar_gain=block_scalar_gain)
    if isinstance(expr, ResidualCode):
        if mk in _NONLINEAR_MONOIDS or (mk in _AFFINE_SCAN_MONOIDS and expr.rank_r > 0 and not block_scalar_gain):
            return False
        return is_homomorphic_for_monoid(expr.base, mk, block_scalar_gain=block_scalar_gain) and is_homomorphic_for_monoid(expr.residual, mk, block_scalar_gain=block_scalar_gain)
    if isinstance(expr, RecurrentCarryCodec):
        return False if mk in _NONLINEAR_MONOIDS else (is_homomorphic_for_monoid(expr.base, mk, block_scalar_gain=block_scalar_gain) and is_homomorphic_for_monoid(expr.carry, mk, block_scalar_gain=block_scalar_gain))
    if isinstance(expr, KVCacheCodec):
        return is_homomorphic_for_monoid(expr.hot, mk, block_scalar_gain=block_scalar_gain) and is_homomorphic_for_monoid(expr.cold, mk, block_scalar_gain=block_scalar_gain)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")


def is_ortho_invariant_op(op_name: str) -> bool:
    return str(op_name).strip().lower() in _ORTHO_INVARIANT_OPS


def can_absorb_ortho_into_weight(op_name: str) -> bool:
    return str(op_name).strip().lower() in _WEIGHT_ABSORBABLE_OPS


def lower_to_micro_ir(expr: CodecExpr, *, direction: str = "decode", skip_fwht: bool = False) -> Any:
    from .codec_micro_ir import lower_codec_expr

    return lower_codec_expr(expr, direction=direction, skip_fwht=skip_fwht)


DEFAULT_MINIMAL_WEIGHT_CODEC: CodecExpr = OrthoWrap(
    RAD_FWHT64_BASIS,
    SparseOutlierSplit(2, 64, ATOM_INT8, StreamLutCode(2, 1, 1, "int8", True, block_size=64, scale_fmt=ScaleFmt.PER_ROW_FP32)),
)
DEFAULT_MINIMAL_ACT_CODEC: CodecExpr = OrthoWrap(
    RAD_FWHT64_BASIS,
    SparseOutlierSplit(2, 64, ATOM_INT8, ATOM_INT4),
)


def make_default_minimal_weight_codec(k_total: int = 0, *, depth_idx: int = 0) -> CodecExpr:
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    single: CodecExpr = OrthoWrap(basis, SparseOutlierSplit(2, 64, ATOM_INT8, StreamLutCode(2, 1, 1, "int8", True, block_size=64, scale_fmt=ScaleFmt.PER_ROW_FP32)))
    if k_total >= 128 and (k_total % 64) == 0:
        hi_w = min(64, max(64, (k_total // 16) // 64 * 64))
        if (lo_w := k_total - hi_w) >= 64:
            hi = OrthoWrap(basis, StreamLutCode(4, 1, 1, "int8", False, block_size=64, scale_fmt=ScaleFmt.PER_ROW_FP32))
            return BlockSplitSum((BlockStratum("outlier_hi", hi_w, hi), BlockStratum("bulk_lo", lo_w, single)))
    return single


def make_default_minimal_act_codec(k_total: int = 0, *, depth_idx: int = 0) -> CodecExpr:
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    single: CodecExpr = OrthoWrap(basis, SparseOutlierSplit(2, 64, ATOM_INT8, ATOM_INT4))
    if k_total >= 128 and (k_total % 64) == 0:
        hi_w = min(64, max(64, (k_total // 16) // 64 * 64))
        if (lo_w := k_total - hi_w) >= 64:
            return BlockSplitSum((BlockStratum("outlier_hi", hi_w, OrthoWrap(basis, ATOM_INT8)), BlockStratum("bulk_lo", lo_w, single)))
    return single


def make_fractional_rope_kv_codec(head_dim: int = 512, *, rope_frac: float = 0.25) -> BlockSplitSum:
    """Express fractional-RoPE KV-cache compositionally as ``BlockSplitSum``."""
    hd = max(64, int(head_dim))
    rope_w = max(64, min(hd - 64, (int(round(hd * rope_frac)) // 64) * 64)) if hd >= 128 else hd
    nope_w = hd - rope_w
    strata: list[BlockStratum] = [BlockStratum("rope_hi", rope_w, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6))]
    if nope_w > 0:
        strata.append(BlockStratum("nope_bulk", nope_w, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4)))
    return BlockSplitSum(tuple(strata), k_total=hd)


def make_lm_head_block_split_codec(hidden_size: int = 2816) -> BlockSplitSum:
    """Express ``lm_head`` mixed precision compositionally as ``BlockSplitSum``."""
    k = max(64, int(hidden_size))
    hp_w = max(64, min(k - 64, (int(round(k * 0.125)) // 64) * 64)) if k >= 128 else k
    bulk_w = k - hp_w
    strata: list[BlockStratum] = [BlockStratum("outlier_hp", hp_w, ATOM_FP8_E4M3)]
    if bulk_w > 0:
        strata.append(BlockStratum("bulk_fp4", bulk_w, ATOM_FP4_E2M1))
    return BlockSplitSum(tuple(strata), k_total=k)


__all__ = [
    "ALG_C0_COMM", "ATOM_FP32", "ATOM_FP4_E2M1", "ATOM_FP8_E4M3", "ATOM_INT4", "ATOM_INT6",
    "ATOM_INT8", "ATOM_LUT4_16", "ATOM_RVQ_27B", "ATOM_WIRE_BF16", "ATOM_ZERO", "AtomId",
    "AtomKind", "BasisKind", "BlockSplitSum", "BlockStratum",
    "CODEC_DESC_MAGIC", "CodecAtom", "CodecDescriptor", "CodecExpr", "CodecFrontierPoint",
    "CodecSynthesisResult", "CollectiveEffect", "CostParams", "DEFAULT_MINIMAL_ACT_CODEC",
    "DEFAULT_MINIMAL_WEIGHT_CODEC", "DYADIC_LUT2_I8", "DataDomain", "DiagonalGauge",
    "EffectSpec", "EquivalenceWitness", "IDENTITY_BASIS", "KVCacheCodec", "KVViewMode", "KVViewSpec",
    "KernelScope", "LoweringCertificate", "LutKind", "MemScope", "NoFeasiblePlanError",
    "NumericalProvenance", "NumericsContract", "OperatorMoments", "OrthoBasis", "OrthoKind",
    "OrthoWrap", "QualityEvidence", "RAD_FWHT64_BASIS", "RecurrentCarryCodec", "ResidualCode",
    "RoundingMode", "ScaleFmt", "ShardSpec", "SparseDtype", "SparseOutlierSplit", "StreamLutCode",
    "SubspaceSplitSum", "TensorMoments", "UnwrappedCodecExpr",
    "WireCodecExpr", "WorkloadContract", "adjoint_codec_expr", "antithetic_fwht64_basis",
    "best_hw_operand_for_codec", "bulk_bpe_of", "can_absorb_ortho_into_weight",
    "codec_expr_structure", "codec_expr_to_wire_codec_name", "descriptor_to_codec_expr",
    "effective_bpe", "effects_conflict", "evaluate_codec_expr", "evaluate_operator_moments",
    "infer_wire_codec_expr", "is_homomorphic_for_monoid", "is_ortho_invariant_op",
    "lower_expr_to_descriptor", "lower_to_micro_ir",
    "make_default_minimal_act_codec", "make_default_minimal_weight_codec",
    "make_fractional_rope_kv_codec", "make_lm_head_block_split_codec",
    "project_wire_codec_expr", "recover_walsh_row64", "resolve_k_axis_block_split_strata", "resolve_target_node",
    "resolve_wire_codec_fields", "select_wire_codec_expr", "synthesize_codec_expr",
    "synthesize_codec_frontier", "unwrap_codec_transforms", "verify_antithetic_pair_correlation",
    "walsh_row_mask64",
]
