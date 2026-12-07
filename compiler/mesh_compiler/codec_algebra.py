# SPDX-License-Identifier: Apache-2.0
"""Inductive Algebraic Representation of Composable Multi-Dtype Tensor Codecs.

Every tensor representation across weights, activations, KV-cache, and wire
transfers is a recursive ``CodecExpr`` lowering to a factorized 32-bit
``CodecDescriptor`` (``abi_schema``) or ``CodecMicroProgram`` (``codec_micro_ir``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from .abi_schema import CODEC_DESC_MAGIC, AtomId, BasisKind, CodecDescriptor, LutKind, ScaleFmt, SparseDtype
from .algebra import ALG_C0_COMM
from .basis_gauge_types import IDENTITY_BASIS, RAD_FWHT64_BASIS, OrthoBasis, OrthoKind
from .hardware_model import CodecStructure, HwOperand, M5_ULTRA_NODE, NodeArch, derive_codec_bw, derive_local_linear_cost, get_node_arch
from .topology import DirectedLink

# 1. Canonical Domain, Memory, Sharding, and Contract Types
class NoFeasiblePlanError(RuntimeError):
    """Raised fail-closed when no codec, kernel, or plan meets constraints."""

class DataDomain(str, Enum):
    WEIGHT, LM_HEAD_PROJ, EMBED_LOOKUP, RESIDUAL_ACT = "weight", "lm_head_proj", "embed_lookup", "residual_act"
    KV_HOT, KV_COLD, ROUTER_ACT, WIRE_COMM = "kv_hot", "kv_cold", "router_act", "wire_comm"

class KernelScope(str, Enum):
    LINEAR_GEMM, MOE_GEMM, ATTN_GLOBAL, ATTN_SLIDING, ACT_COMM, GRAD_COMM = "linear_gemm", "moe_gemm", "attn_global", "attn_sliding", "act_comm", "grad_comm"

class KVViewMode(str, Enum):
    IDENTICAL, SHARED_PAYLOAD_DUAL_VIEW = "identical", "shared_payload_dual_view"

@dataclass(frozen=True)
class KVViewSpec:
    mode: KVViewMode = KVViewMode.IDENTICAL; k_norm_eps: float = 1e-6; rope_theta: float = 1_000_000.0; has_k_norm: bool = False; has_k_rope: bool = False
    def validate(self) -> None:
        if self.mode == KVViewMode.SHARED_PAYLOAD_DUAL_VIEW and not (self.has_k_norm or self.has_k_rope):
            raise NoFeasiblePlanError("SHARED_PAYLOAD_DUAL_VIEW requires has_k_norm or has_k_rope")

class MemScope(str, Enum):
    LOCAL_HBM, TRANSIENT_ARENA, KV_POOL, P2P_VISIBLE, DEVICE_EPOCH_STATE = "local_hbm", "transient_arena", "kv_pool", "p2p_visible", "device_epoch_state"

@dataclass(frozen=True)
class ShardSpec:
    tp_size: int = 1; tp_rank: int = 0; ep_size: int = 1; ep_rank: int = 0; axis: int = -1; local_start: int = 0; local_count: int = 0

@dataclass(frozen=True)
class NumericalProvenance:
    source_dtype: str = "bf16"; has_bf16_downcast: bool = True; artifact_digest: str = ""; evidence_id: str = ""
    @property
    def is_fp32_true(self) -> bool: return self.source_dtype == "fp32" and not self.has_bf16_downcast

class NumericsContract(str, Enum):
    BIT_EXACT, BOUNDED_ROUNDING, TRUTH_RELATIVE_REFINEMENT, APPROX_VARIANT = "bit_exact", "bounded_rounding", "truth_relative_refinement", "approx_variant"

@dataclass(frozen=True)
class WorkloadContract:
    numerics: NumericsContract = NumericsContract.APPROX_VARIANT; mandatory_features: tuple[str, ...] = ()

@dataclass(frozen=True)
class CollectiveEffect:
    kind: str; alg_class: int = ALG_C0_COMM; red_op: int | str = 0; group_ranks: tuple[int, ...] = ()
    group_name: str = ""; payload_count: int = 1; sync_mode: str = "event"

@dataclass(frozen=True)
class EffectSpec:
    reads: tuple[str, ...] = (); writes: tuple[str, ...] = (); mutates: tuple[str, ...] = ()
    fence_scope: str = "NONE"; collective: CollectiveEffect | None = None; engine: str = "default"

def effects_conflict(a: EffectSpec, b: EffectSpec) -> bool:
    if {*a.writes, *a.mutates}.intersection(b.writes + b.mutates): return True
    if a.engine not in ("", "default") and a.engine == b.engine: return True
    x, y = a.collective, b.collective
    if x is None or y is None: return False
    return (x.group_name == y.group_name) if (x.group_name and y.group_name) else bool(x.group_ranks and set(x.group_ranks) == set(y.group_ranks))

@dataclass(frozen=True)
class EquivalenceWitness:
    kind: str; rule: str; achieved_snr_db: float = 52.0; eps_kl: float = 0.0; cast_points: tuple[str, ...] = ()
    avg_bpe: float | None = None; max_row_l2_err: float | None = None; max_abs_err_per_softcap: float | None = None

@dataclass(frozen=True)
class LoweringCertificate:
    node_idx: int; witnesses: tuple[EquivalenceWitness, ...] = (); uniform_barrier_ok: bool = True
    p2p_sync_cert: dict[str, Any] | None = None; alignment_ok: bool = True; workspace_scope_id: str | None = None


# 2. Antithetic Walsh-Hadamard Basis Algebra
_MASK64 = (1 << 64) - 1

def walsh_row_mask64(row_idx: int) -> int:
    r = int(row_idx) & 63
    p, parity = r >> 1, r & 1
    return sum((1 << j) for j in range(64) if (((p & j).bit_count() ^ parity) & 1) != 0)

def recover_walsh_row64(xor_mask: int) -> int | None:
    m = int(xor_mask) & _MASK64
    parity = m & 1
    unflipped = m ^ (_MASK64 if parity else 0)
    r = (sum((((unflipped >> (1 << k)) & 1) << k) for k in range(5)) << 1) | parity
    return r if walsh_row_mask64(r) == m else None

def verify_antithetic_pair_correlation(basis: OrthoBasis, partner_bases: Sequence[OrthoBasis] | None = None, *, base_rho: float = 0.12) -> float:
    if basis.kind != OrthoKind.RADEMACHER_FWHT or not partner_bases: return float(base_rho)
    masks = [int(basis.rad_sign_mask) & _MASK64] + [int(pb.rad_sign_mask) & _MASK64 for pb in partner_bases if pb.kind == OrthoKind.RADEMACHER_FWHT and pb.block_size == basis.block_size and pb.axis == basis.axis]
    if len(masks) < 2: return float(base_rho)
    n_l = float(len(masks))
    res = sum(((sum(1.0 if ((m >> j) & 1) else -1.0 for m in masks) / n_l) ** 2) for j in range(64)) / 64.0
    return 0.0 if res <= 1e-12 else float(base_rho) * res

def antithetic_fwht64_basis(depth_idx: int, *, axis: int = -1) -> OrthoBasis:
    return OrthoBasis(kind=OrthoKind.RADEMACHER_FWHT, axis=int(axis), block_size=64, block_origin=0, rad_sign_mask=RAD_FWHT64_BASIS.rad_sign_mask ^ walsh_row_mask64(int(depth_idx) & 63), norm_factor=RAD_FWHT64_BASIS.norm_factor)


# 3. Inductive CodecExpr ADT (Sole Representation Across All Domains)
class RoundingMode(str, Enum):
    RTN, LDLQ_HESSIAN = "rtn", "ldlq_hessian"

class AtomKind(str, Enum):
    INT4, INT4_ASYM, INT6, INT8, FP4_E2M1, FP8_E4M3 = "int4", "int4_asym", "int6", "int8", "fp4_e2m1", "fp8_e4m3"
    LUT4_16, RVQ_27B, BF16, FP32, ZERO, STREAM_LUT_I8 = "lut4_16", "rvq_27b", "bf16", "fp32", "zero", "stream_lut_i8"

class _MicroIRMixin:
    def to_micro_ir(self, *, direction: str = "decode", skip_fwht: bool = False) -> Any:
        return lower_to_micro_ir(self, direction=direction, skip_fwht=skip_fwht)  # type: ignore[arg-type]
    def unwrap_transforms(self) -> UnwrappedCodecExpr:
        return unwrap_codec_transforms(self)  # type: ignore[arg-type]

_ATOM_STRUCTURES: dict[AtomKind, CodecStructure] = {
    AtomKind.BF16: CodecStructure(16.0, 1, 8, unpack_ops_by_operand=((HwOperand.BF16, 0.0), (HwOperand.F16, 0.0))),
    AtomKind.FP32: CodecStructure(32.0, 1, 1, unpack_ops_by_operand=((HwOperand.F32, 0.0), (HwOperand.BF16, 1.0))),
    AtomKind.INT4: CodecStructure(4.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 2.0), (HwOperand.BF16, 4.0)), pack_ops_per_elem=4.0, supports_had_passthrough=True),
    AtomKind.INT4_ASYM: CodecStructure(4.50, 64, 64, unpack_ops_by_operand=((HwOperand.F16, 2.5), (HwOperand.BF16, 3.5)), pack_ops_per_elem=4.5, supports_had_passthrough=True),
    AtomKind.INT6: CodecStructure(6.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 3.5), (HwOperand.BF16, 5.0)), pack_ops_per_elem=6.0, supports_had_passthrough=True),
    AtomKind.INT8: CodecStructure(8.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 0.5), (HwOperand.BF16, 2.0)), pack_ops_per_elem=2.5, supports_had_passthrough=True),
    AtomKind.FP4_E2M1: CodecStructure(4.50, 16, 64, unpack_ops_by_operand=((HwOperand.FP4, 0.5), (HwOperand.I8, 2.5), (HwOperand.BF16, 3.0)), pack_ops_per_elem=4.0),
    AtomKind.FP8_E4M3: CodecStructure(8.25, 32, 64, unpack_ops_by_operand=((HwOperand.FP8, 0.5), (HwOperand.BF16, 2.0)), pack_ops_per_elem=2.0),
    AtomKind.LUT4_16: CodecStructure(4.25, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 2.0), (HwOperand.BF16, 3.5), (HwOperand.F16, 3.5)), pack_ops_per_elem=6.0, sram_lut_bytes=64, requires_aot=False, supports_had_passthrough=True),
    AtomKind.RVQ_27B: CodecStructure(3.75, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 2.5), (HwOperand.BF16, 3.0)), pack_ops_per_elem=15000.0, sram_lut_bytes=4096, requires_aot=True),
    AtomKind.STREAM_LUT_I8: CodecStructure(2.0, 64, 64, unpack_ops_by_operand=((HwOperand.I8, 1.55), (HwOperand.BF16, 3.55), (HwOperand.F16, 3.55)), pack_ops_per_elem=14000.0, sram_lut_bytes=4, requires_aot=True, supports_had_passthrough=True),
    AtomKind.ZERO: CodecStructure(0.0, 1, 1, unpack_ops_by_operand=((HwOperand.I8, 0.0), (HwOperand.BF16, 0.0))),
}

@dataclass(frozen=True)
class CodecAtom(_MicroIRMixin):
    kind: AtomKind; bpe: float; snr_db: float; kl_weight: float
    is_orthogonal_friendly: bool = True; rounding: RoundingMode = RoundingMode.RTN; is_adjoint: bool = False
    def label(self) -> str: return f"{self.kind.value}{'/ldlq' if self.rounding == RoundingMode.LDLQ_HESSIAN else ''}{'^T' if self.is_adjoint else ''}"
    def with_rounding(self, mode: RoundingMode) -> CodecAtom: return replace(self, rounding=mode)
    def codec_structure(self) -> CodecStructure: return _ATOM_STRUCTURES.get(self.kind, CodecStructure(self.bpe, 64, 64, unpack_ops_by_operand=((HwOperand.BF16, 1.0),)))
    def supported_hw_operands(self) -> tuple[HwOperand, ...]: return self.codec_structure().supported_operands()
    def best_hw_operand(self, node: NodeArch) -> HwOperand:
        return best if (best := node.best_mma_operand(self.supported_hw_operands())) is not None else (HwOperand.BF16 if node.supports_mma(HwOperand.BF16) else HwOperand.F32)

ATOM_WIRE_BF16 = CodecAtom(AtomKind.BF16, 16.00, 48.0, 0.0, False)
ATOM_FP32 = CodecAtom(AtomKind.FP32, 32.00, 140.0, 0.0, False)
ATOM_INT8 = CodecAtom(AtomKind.INT8, 8.25, 44.5, 0.000562)
ATOM_INT6 = CodecAtom(AtomKind.INT6, 6.25, 32.3, 0.007092)
ATOM_INT4 = CodecAtom(AtomKind.INT4, 4.25, 19.35, 0.115249)
ATOM_INT4_ASYM = CodecAtom(AtomKind.INT4_ASYM, 4.50, 22.80, 0.052000)
ATOM_LUT4_16 = CodecAtom(AtomKind.LUT4_16, 4.25, 20.35, 0.032000, True)
ATOM_RVQ_27B = CodecAtom(AtomKind.RVQ_27B, 3.75, 21.2, 0.055000, False)
ATOM_FP8_E4M3 = CodecAtom(AtomKind.FP8_E4M3, 8.25, 33.2, 0.007179, False)
ATOM_FP4_E2M1 = CodecAtom(AtomKind.FP4_E2M1, 4.50, 20.4, 0.106946, False)
ATOM_ZERO = CodecAtom(AtomKind.ZERO, 0.0, 140.0, 0.0, True)
DYADIC_LUT2_I8: tuple[int, int, int, int] = (-64, 0, 32, 64)

@dataclass(frozen=True)
class StreamLutCode(_MicroIRMixin):
    bits_per_index: int = 2; group_dim: int = 1; stages: int = 1; codebook_codomain: str = "int8"
    dyadic_default: bool = True; lattice_coset: str | None = None; entropy_wrap: str | None = None
    block_size: int = 64; scale_fmt: ScaleFmt = ScaleFmt.PER_ROW_FP32; is_adjoint: bool = False
    def __post_init__(self) -> None:
        if self.bits_per_index not in (1, 2, 3, 4, 6) or self.group_dim not in (1, 2, 4, 8, 16, 32, 64) or not (1 <= self.stages <= 4):
            raise ValueError(f"Invalid StreamLutCode geometry: {self}")
        if self.codebook_codomain not in ("int8", "f32") or self.lattice_coset not in (None, "e8", "d8", "d4") or self.entropy_wrap not in (None, "mealy_rans", "rans"):
            raise ValueError(f"Invalid StreamLutCode options: {self}")
    @property
    def lut_entries(self) -> int: return 1 << int(self.bits_per_index)
    @property
    def effective_rate_bpe(self) -> float:
        raw = (float(self.bits_per_index * self.stages) / float(self.group_dim)) * (0.85 if self.entropy_wrap == "mealy_rans" else (0.90 if self.entropy_wrap == "rans" else 1.0))
        scale_bpe = 0.0 if self.scale_fmt in (ScaleFmt.NONE, ScaleFmt.PER_ROW_FP32) else (16.0 / max(1, self.block_size))
        coset_bpe = (1.0 / float(max(8, self.group_dim))) if self.lattice_coset in ("e8", "d8") else ((1.0 / float(max(4, self.group_dim))) if self.lattice_coset == "d4" else 0.0)
        return raw + scale_bpe + coset_bpe
    @property
    def estimated_snr_db(self) -> float:
        r = max(0.5, float(self.bits_per_index * self.stages) / float(self.group_dim))
        shaping = {"e8": 1.4, "d8": 0.8, "d4": 0.5}.get(self.lattice_coset or "", 0.0)
        if int(self.group_dim) == 1:
            base_map = {1: 4.4, 2: 9.3, 3: 14.6, 4: 20.4, 6: 32.0}
            s0 = base_map.get(int(self.bits_per_index), 6.02 * float(self.bits_per_index) - 3.6)
            res_gain = float(max(0, int(self.stages) - 1)) * (5.75 * float(self.bits_per_index))
            dy_pen = 1.1 if (self.dyadic_default and self.bits_per_index <= 2 and self.stages == 1) else 0.0
            return max(4.0, s0 + res_gain + shaping - dy_pen)
        return max(6.0, 6.02 * r - 1.2 + shaping - (1.2 if (self.dyadic_default and self.bits_per_index <= 2 and self.stages == 1) else 0.0))
    def supported_hw_operands(self) -> tuple[HwOperand, ...]: return (HwOperand.I8, HwOperand.BF16, HwOperand.F16) if self.codebook_codomain == "int8" else (HwOperand.BF16, HwOperand.F16)
    def best_hw_operand(self, node: NodeArch) -> HwOperand:
        if self.codebook_codomain == "int8" and node.supports_mma(HwOperand.I8): return HwOperand.I8
        return best if (best := node.best_mma_operand(self.supported_hw_operands())) is not None else (HwOperand.BF16 if node.supports_mma(HwOperand.BF16) else HwOperand.F32)
    def codec_structure(self) -> CodecStructure:
        ui8 = 1.2 + 0.35 * float(self.stages) + (0.8 if self.entropy_wrap else 0.0)
        lut_b = self.lut_entries * self.group_dim * self.stages * (1 if self.codebook_codomain == "int8" else 4)
        is_online_dyadic = bool(self.dyadic_default) and int(self.group_dim) == 1 and self.lattice_coset is None and self.entropy_wrap is None
        pk_ops = (1.5 * float(self.bits_per_index) + 2.0) * float(self.stages) if is_online_dyadic else 14000.0
        return CodecStructure(self.effective_rate_bpe, self.block_size, self.block_size, 0.0, ((HwOperand.I8, ui8), (HwOperand.BF16, ui8 + 2.0), (HwOperand.F16, ui8 + 2.0)), pk_ops, 0.0, max(4, lut_b), not is_online_dyadic, True, None, 0.97, 0.85)
    def label(self) -> str:
        return f"stream_lut{self.bits_per_index}b{f'x{self.stages}' if self.stages > 1 else ''}{f'v{self.group_dim}' if self.group_dim > 1 else ''}_{self.codebook_codomain}{f'+{self.lattice_coset}' if self.lattice_coset else ''}{f'+{self.entropy_wrap}' if self.entropy_wrap else ''}{'^T' if self.is_adjoint else ''}"

@dataclass(frozen=True)
class LogRangeCode(_MicroIRMixin):
    """Minimum-bitrate relative-MSE log2-domain scalar quantizer for multiplicative 1D operands (norms, gauges, scales)."""
    bits: int = 8; block_size: int = 64; signed: bool = False; meta_bits_per_block: float = 32.0; is_adjoint: bool = False
    def __post_init__(self) -> None:
        if int(self.bits) < 3 or int(self.bits) > 12:
            raise ValueError(f"LogRangeCode bits must be in [3, 12], got {self.bits}")
        if int(self.block_size) < 0:
            raise ValueError(f"LogRangeCode block_size must be >= 0, got {self.block_size}")
    @property
    def mag_bits(self) -> int: return int(self.bits) - (1 if self.signed else 0)
    @property
    def effective_rate_bpe(self) -> float:
        meta = (float(self.meta_bits_per_block) / float(self.block_size)) if int(self.block_size) > 0 else 0.0
        return float(self.bits) + meta
    def analytical_rel_mse(self, log2_span: float) -> float:
        levels = max(1.0, float((1 << max(1, self.mag_bits)) - 2))
        step = max(0.0, float(log2_span)) / levels
        return (math.log(2.0) ** 2 / 12.0) * (step * step)
    def codec_structure(self) -> CodecStructure:
        return CodecStructure(self.effective_rate_bpe, max(1, int(self.block_size) or 1), 1, unpack_ops_by_operand=((HwOperand.F32, 3.0), (HwOperand.F16, 3.0), (HwOperand.BF16, 3.0)), pack_ops_per_elem=4.0, requires_aot=False)
    def label(self) -> str:
        blk = f"_g{self.block_size}" if int(self.block_size) > 0 else ""
        sgn = "s" if self.signed else "u"
        return f"{sgn}log{self.bits}{blk}{'^T' if self.is_adjoint else ''}"

@dataclass(frozen=True)
class DiagonalGauge(_MicroIRMixin):
    inner: CodecExpr; alpha: float = 0.5; folded_into_norm: bool = True
    norm_codec: CodecExpr | None = None; fused_inline: bool = True
    def label(self) -> str:
        if self.folded_into_norm: return f"DiagFold({self.inner.label()})"
        nc = f"+{self.norm_codec.label()}" if self.norm_codec is not None else ""
        return f"DiagScale({self.inner.label()}{nc})"

@dataclass(frozen=True)
class OrthoWrap(_MicroIRMixin):
    basis: OrthoBasis; inner: CodecExpr; is_transposed: bool = False
    def label(self) -> str: return self.inner.label() if self.basis == IDENTITY_BASIS else f"FWHT64{'^T' if self.is_transposed else ''}({self.inner.label()})"

@dataclass(frozen=True)
class SparseOutlierSplit(_MicroIRMixin):
    k_outliers: int; block_size: int; outlier: CodecExpr; bulk: CodecExpr; meta_bits_per_block: float | None = None
    @property
    def effective_meta_bits_per_block(self) -> float:
        if self.meta_bits_per_block is not None: return float(self.meta_bits_per_block)
        vb = 32.0 if (isinstance(self.outlier, CodecAtom) and self.outlier.kind == AtomKind.FP32) else (8.0 if (isinstance(self.outlier, CodecAtom) and self.outlier.kind in (AtomKind.INT8, AtomKind.FP8_E4M3)) else 16.0)
        return float(max(0, self.k_outliers)) * (8.0 + vb)
    def label(self) -> str: return f"SparseTop{self.k_outliers}[{self.outlier.label()}+{self.bulk.label()}]"

@dataclass(frozen=True)
class BlockStratum:
    name: str; width: int; codec: CodecExpr

@dataclass(frozen=True)
class BlockSplitSum(_MicroIRMixin):
    strata: tuple[BlockStratum, ...]; perm_indices: tuple[int, ...] = (); k_total: int = 0; is_adjoint: bool = False
    def label(self) -> str: return f"BlockSplit{'^T' if self.is_adjoint else ''}(" + " + ".join(f"{s.name}:{s.width}@{s.codec.label()}" for s in self.strata if s.width > 0) + ")"

@dataclass(frozen=True)
class SubspaceSplitSum(_MicroIRMixin):
    rank_r: int; k_total: int; subspace: CodecExpr; complement: CodecExpr; is_adjoint: bool = False
    def label(self) -> str: return f"Subspace{'^T' if self.is_adjoint else ''}(r={self.rank_r}@{self.subspace.label()} + {self.complement.label()})"

@dataclass(frozen=True)
class ResidualCode(_MicroIRMixin):
    base: CodecExpr; residual: CodecExpr; rank_r: int = 0; n_total: int = 0; k_total: int = 0; mmse_gauge: bool = True; is_adjoint: bool = False
    def label(self) -> str:
        rhs = f"LR[r={self.rank_r}@{self.residual.label()}]" if self.rank_r > 0 else self.residual.label()
        return f"{'MMSE.' if self.mmse_gauge else ''}Residual{'^T' if self.is_adjoint else ''}({self.base.label()} + {rhs})"

@dataclass(frozen=True)
class RecurrentCarryCodec(_MicroIRMixin):
    base: CodecExpr; carry: CodecExpr; decay_aware: bool = True; block_size: int = 64; is_adjoint: bool = False
    def label(self) -> str: return f"{'DecaySD' if self.decay_aware else 'SD'}{'^T' if self.is_adjoint else ''}({self.base.label()} x carry:{self.carry.label()})"

@dataclass(frozen=True)
class KVCacheCodec(_MicroIRMixin):
    hot: CodecExpr; cold: CodecExpr; hot_window: int = 128; max_seq_len: int = 4096; key_value_tied: bool = False
    preserve_sink: int = 4; kv_mode: str = "standard"; kv_storage_factor: float | None = None
    window_len: int = 0; basis_hoisted_qk: bool = True; is_adjoint: bool = False
    @property
    def effective_seq_len(self) -> int: return min(max(1, int(self.max_seq_len)), int(self.window_len)) if self.window_len > 0 else max(1, int(self.max_seq_len))
    @property
    def effective_storage_factor(self) -> float: return max(0.0, float(self.kv_storage_factor)) if self.kv_storage_factor is not None else (0.5 if (self.key_value_tied or self.kv_mode == "tied_kv") else 1.0)
    @property
    def hot_fraction(self) -> float: return min(1.0, float(self.hot_window + self.preserve_sink) / float(self.effective_seq_len))
    def label(self) -> str:
        tag = f"MLA[{self.effective_storage_factor:.3f}x]" if self.kv_mode == "mla_latent" else ("K=V" if self.key_value_tied or self.kv_mode == "tied_kv" else "KV")
        return f"{tag}{'^T' if self.is_adjoint else ''}(hot[{self.hot_window}]:{self.hot.label()}|cold:{self.cold.label()})"

class HomomorphismClass(str, Enum):
    EXACT = "exact"
    FRAME_EQUIVARIANT = "frame_equivariant"
    DECODE_ONLY = "decode_only"


@dataclass(frozen=True)
class RadixSpec:
    """Carry-free Kronecker polynomial / mixed-radix packing law."""
    row_pack: int = 1; col_pack: int = 1; base_a: int = 1; base_w: int = 2
    q_a_max: int = 1; q_w_max: int = 1; k_window: int = 64
    hw_a_bits: int = 8; hw_w_bits: int = 8; acc_bits: int = 32; active_fraction: float = 1.0

    def sorted_product_weights(self) -> tuple[int, ...]:
        return tuple(sorted(int(self.base_a) ** u * int(self.base_w) ** v for u in range(int(self.row_pack)) for v in range(int(self.col_pack))))

    def min_radix_ratio(self) -> float:
        ws = self.sorted_product_weights()
        return math.inf if len(ws) <= 1 else min(float(ws[i + 1]) / max(1.0, float(ws[i])) for i in range(len(ws) - 1))

    def overflow_prob(self, *, peak_to_rms2: float = 7.3) -> float:
        qa, qw, kw = int(self.q_a_max), int(self.q_w_max), max(1, int(self.k_window))
        half_gap, dense_peak = 0.5 * self.min_radix_ratio(), float(kw * qa * qw)
        if dense_peak < half_gap: return 0.0
        pr2 = max(4.0, float(peak_to_rms2))
        va = 0.54 if qa <= 1 else float(qa * qa) / pr2
        vw = 0.54 if qw <= 1 else float(qw * qw) / pr2
        var_win = max(1e-6, float(kw) * max(1e-3, float(self.active_fraction)) * va * vw)
        return min(1.0, 2.0 * math.exp(-(half_gap * half_gap) / (2.0 * var_win)))


def _legal_radix_bases(q_max: int, pack: int, q_hw_max: int, min_base: int) -> tuple[int, ...]:
    if pack <= 1: return (max(1, min_base),)
    lo = max(2, int(min_base), 2 * int(q_max) + 1)
    max_b = 0
    for b in range(lo, int(q_hw_max) + 1):
        if int(q_max) * sum(b ** i for i in range(pack)) <= int(q_hw_max):
            max_b = b
        else:
            break
    if max_b < lo: return ()
    cands: list[int] = [lo, max_b]
    sq_b = math.isqrt(max(1, int(q_hw_max) // max(1, int(q_max))))
    if lo <= sq_b <= max_b:
        cands.append(sq_b)
    p2 = 1
    while p2 <= max_b:
        if p2 >= lo: cands.append(p2)
        p2 <<= 1
    return tuple(sorted(set(cands)))


def synthesize_radix_configs(
    *, q_a_max: int = 1, q_w_max: int = 1, hw_a_bits: int = 8, hw_w_bits: int = 8,
    acc_bits: int = 32, k_windows: Sequence[int] = (16, 32, 64), active_fraction: float = 1.0,
) -> tuple[RadixSpec, ...]:
    out: list[RadixSpec] = []; seen: set[tuple[int, int, int, int, int, int, int]] = set()
    q_hw_a, q_hw_w = (1 << (int(hw_a_bits) - 1)) - 1, (1 << (int(hw_w_bits) - 1)) - 1
    for ra in (1, 2, 3):
        for rw in (1, 2, 3):
            if ra == 1 and rw == 1: continue
            ba_list = (1,) if ra == 1 else _legal_radix_bases(q_a_max, ra, q_hw_a, 2)
            for ba in ba_list:
                min_bw = (ba ** ra) if ra > 1 else 2
                bw_list = (max(2, min_bw),) if rw == 1 else _legal_radix_bases(q_w_max, rw, q_hw_w, min_bw)
                for bw in bw_list:
                    for kw in k_windows:
                        sp = RadixSpec(ra, rw, ba, bw, q_a_max, q_w_max, int(kw), hw_a_bits, hw_w_bits, acc_bits, active_fraction)
                        key = (ra, rw, ba, bw, int(q_a_max), int(q_w_max), int(kw))
                        if len(set(sp.sorted_product_weights())) == ra * rw and key not in seen:
                            seen.add(key); out.append(sp)
    return tuple(out)


@dataclass(frozen=True)
class MixedRadixPack(_MicroIRMixin):
    inner: CodecExpr; row_pack: int = 1; col_pack: int = 2; base_a: int = 1; base_w: int = 64
    k_window: int = 64; active_fraction: float = 1.0; is_adjoint: bool = False
    q_a_max: int = 1; q_w_max: int = 1; hw_a_bits: int = 8; hw_w_bits: int = 8; acc_bits: int = 32
    def __post_init__(self) -> None:
        if int(self.row_pack) < 1 or int(self.col_pack) < 1 or int(self.base_a) < 1 or int(self.base_w) < 2:
            raise ValueError(f"Invalid MixedRadixPack geometry: {self}")
        if int(self.k_window) < 0 or not (0.0 < float(self.active_fraction) <= 1.0):
            raise ValueError(f"Invalid MixedRadixPack parameters: {self}")
    @property
    def radix_spec(self) -> RadixSpec:
        return RadixSpec(self.row_pack, self.col_pack, self.base_a, self.base_w, self.q_a_max, self.q_w_max, max(1, self.k_window), self.hw_a_bits, self.hw_w_bits, self.acc_bits, self.active_fraction)
    @property
    def digit_bits(self) -> float: return math.log2(float(2 * max(1, int(self.q_w_max)) + 1))
    @property
    def macs_per_hw_op(self) -> float: return float(int(self.row_pack) * int(self.col_pack))
    @property
    def pack_mode(self) -> str: return f"{int(self.row_pack)}x{int(self.col_pack)}"
    @property
    def acc_guard_k(self) -> int: return int(self.k_window)
    def label(self) -> str:
        return f"MixedRadix[{self.row_pack}x{self.col_pack},b=({self.base_a},{self.base_w}),kw={self.k_window}]{'^T' if self.is_adjoint else ''}({self.inner.label()})"

@dataclass(frozen=True)
class WireCodecExpr(_MicroIRMixin):
    payload: CodecExpr; link_gbs: float = 10.0; latency_us: float = 1.5; pipelined: bool = True
    in_switch_reduce: bool = False; carry_codec: RecurrentCarryCodec | None = None; is_adjoint: bool = False
    def label(self) -> str:
        c = f"+carry:{self.carry_codec.carry.label()}" if self.carry_codec is not None else ""
        return f"Wire{'^T' if self.is_adjoint else ''}({self.payload.label()}{c}@{self.link_gbs:.1f}GB/s)"

CodecExpr = (
    CodecAtom | StreamLutCode | LogRangeCode | MixedRadixPack | DiagonalGauge | OrthoWrap | SparseOutlierSplit
    | BlockSplitSum | SubspaceSplitSum | ResidualCode | RecurrentCarryCodec | KVCacheCodec | WireCodecExpr
)

@dataclass(frozen=True)
class UnwrappedCodecExpr:
    core: CodecExpr; gauges: tuple[DiagonalGauge, ...]; ortho_bases: tuple[OrthoBasis, ...]
    ortho_wraps: tuple[OrthoWrap, ...]; outer_to_inner: tuple[DiagonalGauge | OrthoWrap, ...]

def unwrap_codec_transforms(expr: CodecExpr) -> UnwrappedCodecExpr:
    gauges: list[DiagonalGauge] = []; bases: list[OrthoBasis] = []; wraps: list[OrthoWrap] = []; seq: list[DiagonalGauge | OrthoWrap] = []
    cur: CodecExpr = expr
    while isinstance(cur, (DiagonalGauge, OrthoWrap)):
        seq.append(cur)
        if isinstance(cur, DiagonalGauge): gauges.append(cur)
        else: wraps.append(cur); bases.append(cur.basis)
        cur = cur.inner
    return UnwrappedCodecExpr(cur, tuple(gauges), tuple(bases), tuple(wraps), tuple(seq))

def resolve_k_axis_block_split_strata(expr: CodecExpr, k_dim: int) -> tuple[tuple[int, int, CodecExpr], ...] | None:
    """Resolve a multi-stratum ``BlockSplitSum`` into 64-aligned K-axis direct-sum partitions."""
    k_i = int(k_dim)
    if k_i < 128 or (k_i % 64) != 0: return None
    unw = unwrap_codec_transforms(expr.payload if isinstance(expr, WireCodecExpr) else expr)
    if any(not g.folded_into_norm for g in unw.gauges) or not isinstance(unw.core, BlockSplitSum) or any((not b.is_hadamard) or int(b.block_size) != 64 for b in unw.ortho_bases):
        return None
    active, nb = [s for s in unw.core.strata if int(s.width) > 0], k_i // 64
    if len(active) < 2 or nb < len(active): return None
    tot_w = sum(int(s.width) for s in active)
    if tot_w == k_i and all((int(s.width) % 64) == 0 for s in active):
        widths = [int(s.width) for s in active]
    else:
        blks = [max(1, int(round(nb * float(s.width) / float(tot_w)))) for s in active]
        if (diff := nb - sum(blks)) != 0:
            idx_adj = max(range(len(blks)), key=lambda i: blks[i])
            if blks[idx_adj] + diff >= 1: blks[idx_adj] += diff
            else:
                for i in range(len(blks) - 1, -1, -1):
                    take = min(blks[i] - 1, -diff) if diff < 0 else diff
                    blks[i] += take if diff > 0 else -take; diff += -take if diff > 0 else take
                    if diff == 0: break
        if sum(blks) != nb or any(b < 1 for b in blks): return None
        widths = [b * 64 for b in blks]
    res: list[tuple[int, int, CodecExpr]] = []; pos = 0
    for s, w_s in zip(active, widths):
        c = s.codec
        for ow in reversed(unw.ortho_wraps): c = OrthoWrap(ow.basis, c)
        res.append((pos, w_s, c)); pos += w_s
    return tuple(res)


# 4. Compositional Catamorphisms (BPE, Bulk BPE, Operator Moments, Latency)
@dataclass(frozen=True)
class OperatorMoments:
    bpe: float; bias_rms: float; variance_eps: float; cross_layer_rho: float; lyapunov_shift: float; snr_db: float
    def analytical_kl(self, *, depth_L: int = 1, temperature: float = 0.7, kappa_bias: float = 18.0, kappa_var: float = 14.0) -> float:
        t = max(float(temperature), 0.05)
        return (kappa_bias * max(0.0, self.cross_layer_rho * float(max(1, int(depth_L)))) * (self.bias_rms ** 2) + kappa_var * self.variance_eps) / (2.0 * t * t)
    def lyapunov_stable(self, max_shift: float = 0.015) -> bool: return self.lyapunov_shift <= float(max_shift)

@dataclass(frozen=True)
class TensorMoments:
    raw_bulk_peak_to_rms2: tuple[float, float, float, float] = (7.3, 5.1, 4.0, 3.0)
    raw_topk_energy_frac: tuple[float, float, float, float] = (0.0, 0.11, 0.19, 0.30)
    rot_bulk_peak_to_rms2: tuple[float, float, float, float] = (7.3, 5.1, 4.0, 3.0)
    rot_topk_energy_frac: tuple[float, float, float, float] = (0.0, 0.11, 0.19, 0.30)
    is_measured: bool = False
    fold_distortion_ratio_raw: float = 1.0
    fold_distortion_ratio_rot: float = 1.0
    rot_vs_raw_mse_ratio_unfolded: float = 1.0
    rot_vs_raw_mse_ratio_folded: float = 1.0
    norm_dynamic_range: float = 1.0
    norm_log2_span_global: float = 0.0
    norm_log2_span_blk64: float = 0.0
    norm_has_neg: bool = False
    measured_codec_mse: tuple[tuple[str, float], ...] = ()
    def lookup(self, *, rotated: bool, k_outliers: int) -> tuple[float, float]:
        peaks = self.rot_bulk_peak_to_rms2 if rotated else self.raw_bulk_peak_to_rms2
        efracs = self.rot_topk_energy_frac if rotated else self.raw_topk_energy_frac
        k = max(0, int(k_outliers))
        return (peaks[k], efracs[k]) if k <= 2 else ((0.5 * (peaks[2] + peaks[3]), 0.5 * (efracs[2] + efracs[3])) if k == 3 else (peaks[3], efracs[3]))
    def lookup_measured_mse(self, key: str) -> float | None:
        for k, v in self.measured_codec_mse:
            if k == key: return float(v)
        return None

def _bpe_of(expr: CodecExpr, bulk: bool) -> float:
    if isinstance(expr, CodecAtom): return expr.bpe
    if isinstance(expr, (StreamLutCode, LogRangeCode)): return expr.effective_rate_bpe
    if isinstance(expr, MixedRadixPack): return (float(expr.hw_w_bits) / float(expr.col_pack)) if expr.col_pack > 1 else _bpe_of(expr.inner, bulk)
    if isinstance(expr, (DiagonalGauge, OrthoWrap)): return _bpe_of(expr.inner, bulk)
    if isinstance(expr, WireCodecExpr): return _bpe_of(expr.payload, bulk)
    if isinstance(expr, SparseOutlierSplit): return _bpe_of(expr.bulk, bulk) + (0.0 if bulk else expr.effective_meta_bits_per_block / max(1, expr.block_size))
    if isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if not active: return 0.0
        return _bpe_of(max(active, key=lambda s: s.width).codec, True) if bulk else sum(s.width * _bpe_of(s.codec, False) for s in active) / float(sum(s.width for s in active))
    if isinstance(expr, SubspaceSplitSum):
        if bulk: return _bpe_of(expr.complement, True)
        f = min(1.0, float(expr.rank_r) / float(expr.k_total)) if expr.k_total > 0 else 0.0
        return (f * _bpe_of(expr.subspace, False) + (1.0 - f) * _bpe_of(expr.complement, False)) if expr.k_total > 0 else 0.0
    if isinstance(expr, ResidualCode):
        b0 = _bpe_of(expr.base, bulk)
        if bulk: return b0
        br = _bpe_of(expr.residual, False)
        return b0 + (float(expr.rank_r * (expr.n_total + expr.k_total)) / float(expr.n_total * expr.k_total)) * br if (expr.rank_r > 0 and expr.n_total > 0 and expr.k_total > 0) else b0 + br
    if isinstance(expr, RecurrentCarryCodec): return _bpe_of(expr.base, bulk) + (0.0 if bulk else _bpe_of(expr.carry, False))
    if isinstance(expr, KVCacheCodec):
        if bulk: return _bpe_of(expr.cold, True)
        hf = expr.hot_fraction
        return (hf * _bpe_of(expr.hot, False) + (1.0 - hf) * _bpe_of(expr.cold, False)) * expr.effective_storage_factor
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def effective_bpe(expr: CodecExpr) -> float: return _bpe_of(expr, False)
def bulk_bpe_of(expr: CodecExpr) -> float: return _bpe_of(expr, True)

def _leaf_moments(expr: CodecExpr, *, tensor_moments: TensorMoments | None = None, inside_basis: bool = False, inside_sparse_k: int = 0, partner_bases: Sequence[OrthoBasis] | None = None) -> tuple[float, float, float, float]:
    def _tm(rot: bool, sk: int) -> float:
        if tensor_moments is None: return 1.0
        pr2, et = tensor_moments.lookup(rotated=rot, k_outliers=sk)
        return max(0.15, (pr2 / 7.3) * (1.0 - et))
    if isinstance(expr, CodecAtom):
        if expr.kind in (AtomKind.ZERO, AtomKind.FP32, AtomKind.BF16):
            return (0.0, 0.0 if expr.kind == AtomKind.ZERO else (1e-14 if expr.kind == AtomKind.FP32 else 1e-5), 0.0, 0.0)
        if tensor_moments is not None and tensor_moments.is_measured:
            mk = f"{'rot' if inside_basis else 'raw'}:{expr.kind.value}"
            if (mm := tensor_moments.lookup_measured_mse(mk)) is not None:
                return (math.sqrt(mm) * 0.12, mm, 0.10 if inside_basis else 0.15, 0.035 * math.sqrt(mm))
        eps, tm = 10.0 ** (-expr.snr_db / 10.0), _tm(inside_basis, inside_sparse_k)
        lv, lb = (0.48, 0.58) if expr.rounding == RoundingMode.LDLQ_HESSIAN else (1.0, 1.0)
        cb, cv, rho, ly0 = {
            AtomKind.FP4_E2M1: (0.48, 0.85, 0.45, 0.018), AtomKind.FP8_E4M3: (0.34, 0.85, 0.30, 0.006),
            AtomKind.LUT4_16: (0.09, 1.0, 0.10, 0.028 * math.sqrt(eps)), AtomKind.RVQ_27B: (0.12, 1.0, 0.12, 0.035 * math.sqrt(eps)),
        }.get(expr.kind, (0.14, 1.0, 0.15, 0.04 * math.sqrt(eps)))
        return (math.sqrt(eps * tm) * cb * lb, eps * cv * lv * tm, rho, ly0 * lb * math.sqrt(tm))
    if isinstance(expr, StreamLutCode):
        if tensor_moments is not None and tensor_moments.is_measured:
            mk = f"{'rot' if inside_basis else 'raw'}:{expr.label()}"
            if (mm := tensor_moments.lookup_measured_mse(mk)) is not None:
                return (math.sqrt(mm) * 0.10, mm, 0.10, 0.03 * math.sqrt(mm))
        eps, tm = 10.0 ** (-expr.estimated_snr_db / 10.0), _tm(inside_basis, inside_sparse_k)
        return (math.sqrt(eps * tm) * 0.10, eps * tm, 0.10, 0.03 * math.sqrt(eps * tm))
    if isinstance(expr, LogRangeCode):
        if tensor_moments is not None and tensor_moments.is_measured:
            if (mm := tensor_moments.lookup_measured_mse(expr.label())) is not None:
                return (math.sqrt(mm) * 0.08, mm, 0.05, 0.02 * math.sqrt(mm))
            span = tensor_moments.norm_log2_span_blk64 if (int(expr.block_size) > 0 and tensor_moments.norm_log2_span_blk64 > 0.0) else tensor_moments.norm_log2_span_global
            if span <= 0.0: span = math.log2(max(1.0, float(tensor_moments.norm_dynamic_range)))
            eff_code = replace(expr, signed=bool(expr.signed or tensor_moments.norm_has_neg))
            eps = eff_code.analytical_rel_mse(span)
            return (math.sqrt(eps) * 0.08, eps, 0.05, 0.02 * math.sqrt(eps))
        eps = expr.analytical_rel_mse(8.0)
        return (math.sqrt(eps) * 0.08, eps, 0.05, 0.02 * math.sqrt(eps))
    if isinstance(expr, MixedRadixPack):
        if tensor_moments is not None and tensor_moments.is_measured:
            mk = f"{'rot' if inside_basis else 'raw'}:{expr.label()}"
            if (mm := tensor_moments.lookup_measured_mse(mk)) is not None:
                return (math.sqrt(mm) * 0.14, mm, 0.12, 0.035 * math.sqrt(mm))
        # Drop-on-overflow reparameterization eliminates carry corruption from distortion
        # (overflow rate p_ov is priced as re-execution overhead in evaluate_codec_expr).
        digit_snr = max(8.5, 6.02 * expr.digit_bits - 0.5)
        eps = min(1.0, 10.0 ** (-digit_snr / 10.0)) * _tm(inside_basis, inside_sparse_k)
        return (math.sqrt(eps) * 0.14, eps, 0.12, 0.035 * math.sqrt(eps))
    if isinstance(expr, DiagonalGauge):
        unw_in = unwrap_codec_transforms(expr.inner)
        in_rot = inside_basis or any(b != IDENTITY_BASIS for b in unw_in.ortho_bases)
        if tensor_moments is not None and tensor_moments.is_measured:
            mode = "folded" if expr.folded_into_norm else "unfolded"
            bas = "rot" if in_rot else "raw"
            if (mm := tensor_moments.lookup_measured_mse(f"{mode}:{bas}:{unw_in.core.label()}")) is not None:
                eb, bb, rb, lb = mm, math.sqrt(mm) * 0.10, (0.08 if in_rot else 0.15), 0.03 * math.sqrt(mm)
                if not expr.folded_into_norm and expr.norm_codec is not None:
                    bn, en, rn, ln = _leaf_moments(expr.norm_codec, tensor_moments=tensor_moments)
                    return (math.hypot(bb, bn), eb + en, max(rb, rn), lb + ln)
                return (bb, eb, rb, lb)
            if isinstance(unw_in.core, CodecAtom) and (mm := tensor_moments.lookup_measured_mse(f"{mode}:{bas}:{unw_in.core.kind.value}")) is not None:
                eb, bb, rb, lb = mm, math.sqrt(mm) * 0.10, (0.08 if in_rot else 0.15), 0.03 * math.sqrt(mm)
                if not expr.folded_into_norm and expr.norm_codec is not None:
                    bn, en, rn, ln = _leaf_moments(expr.norm_codec, tensor_moments=tensor_moments)
                    return (math.hypot(bb, bn), eb + en, max(rb, rn), lb + ln)
                return (bb, eb, rb, lb)
        b, e, r, l = _leaf_moments(expr.inner, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases)
        if expr.folded_into_norm:
            if tensor_moments is not None and tensor_moments.is_measured:
                fr = max(0.25, float(tensor_moments.fold_distortion_ratio_rot if in_rot else tensor_moments.fold_distortion_ratio_raw))
                sf = math.sqrt(fr)
                return (b * sf, e * fr, min(0.95, r * (1.0 if fr <= 1.5 else 1.5)), l * sf)
            g_fac = max(0.55, 1.0 - 0.55 * min(1.0, abs(float(expr.alpha))))
            return (b * g_fac, e * (g_fac ** 1.15), r * (0.75 + 0.25 * g_fac), l * g_fac)
        if expr.norm_codec is not None:
            bn, en, rn, ln = _leaf_moments(expr.norm_codec, tensor_moments=tensor_moments)
            return (math.hypot(b, bn), e + en, max(r, rn), l + ln)
        return (b, e, r, l)
    if isinstance(expr, OrthoWrap):
        rot = expr.basis != IDENTITY_BASIS
        b, e, r, l = _leaf_moments(expr.inner, tensor_moments=tensor_moments, inside_basis=rot, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases)
        if tensor_moments is not None and tensor_moments.is_measured:
            if rot:
                ratio = max(0.10, float(tensor_moments.rot_vs_raw_mse_ratio_unfolded))
                unc = min(r, 0.12)
                eff_r = verify_antithetic_pair_correlation(expr.basis, partner_bases, base_rho=unc) if (expr.basis.kind == OrthoKind.RADEMACHER_FWHT and partner_bases) else unc
                return (b * math.sqrt(ratio), e * ratio, eff_r, l * math.sqrt(ratio))
            return (b, e, r, l)
        if not rot and isinstance(expr.inner, CodecAtom) and expr.inner.is_orthogonal_friendly:
            return (b * (2.0 if tensor_moments is None else 1.4), e * (3.162 if tensor_moments is None else 1.5), max(r, 0.40), l * (2.5 if tensor_moments is None else 1.6))
        unc = min(r, 0.12)
        eff_r = verify_antithetic_pair_correlation(expr.basis, partner_bases, base_rho=unc) if (expr.basis.kind == OrthoKind.RADEMACHER_FWHT and partner_bases) else unc
        return (b * 0.55, e, eff_r, l * 0.45)
    if isinstance(expr, SparseOutlierSplit):
        bo, eo, ro, lo = _leaf_moments(expr.outlier)
        bb, eb, rb, lb = _leaf_moments(expr.bulk, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=expr.k_outliers, partner_bases=partner_bases)
        k_o = max(0, int(expr.k_outliers))
        if tensor_moments is not None:
            _, et = tensor_moments.lookup(rotated=inside_basis, k_outliers=k_o)
            cut = max(0.10, 1.0 - et)
            return (bb * cut + et * bo, eb * (1.0 - et) + et * eo, min(rb, 0.06) + et * ro, lb * cut + et * lo)
        # Calibrated to exact order-statistic variance share: post-FWHT Gaussian top-k captures only
        # (0, 11%, 19%, 25%, 30%) of block variance (+0.5..+1.55 dB); pre-FWHT heavy-tailed captures (0, 42%, 68%, 80%, 88%).
        et_tbl = (0.0, 0.11, 0.19, 0.25, 0.30) if inside_basis else (0.0, 0.42, 0.68, 0.80, 0.88)
        et = et_tbl[min(k_o, 4)]
        cut = max(0.12, 1.0 - et)
        return (bb * cut + et * bo, (1.0 - et) * eb + et * eo, min(rb, 0.08) + et * ro, lb * cut + et * lo)
    if isinstance(expr, BlockSplitSum):
        tot, acc = max(1, sum(s.width for s in expr.strata)), [0.0, 0.0, 0.0, 0.0]
        for s in expr.strata:
            if s.width > 0:
                w = float(s.width) / float(tot)
                for i, v in enumerate(_leaf_moments(s.codec, tensor_moments=tensor_moments, partner_bases=partner_bases)): acc[i] += w * v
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
        hf, sc = expr.hot_fraction, (0.65 if expr.preserve_sink >= 4 else 1.0)
        bh, eh, rh, lh = _leaf_moments(expr.hot, tensor_moments=tensor_moments)
        bc, ec, rc, lc = _leaf_moments(expr.cold, tensor_moments=tensor_moments)
        return (hf * bh + (1.0 - hf) * bc * sc, hf * eh + (1.0 - hf) * ec, min(0.05, hf * rh + (1.0 - hf) * rc * 0.5), hf * lh + (1.0 - hf) * lc * sc)
    if isinstance(expr, WireCodecExpr):
        bp, ep, rp, lp = _leaf_moments(expr.payload, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases)
        if expr.carry_codec is not None:
            bc, ec, _, lc = _leaf_moments(expr.carry_codec.carry); sb = math.sqrt(max(ep, 1e-12))
            return (min(bp, bc * sb), min(ep, ep * ec), 0.0, min(lp, lc * sb))
        return (bp, ep, rp, lp)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def evaluate_operator_moments(expr: CodecExpr, *, channel_energies: Sequence[float] | None = None, tensor_moments: TensorMoments | None = None, partner_bases: Sequence[OrthoBasis] | None = None) -> OperatorMoments:
    bpe = effective_bpe(expr)
    if isinstance(expr, BlockSplitSum) and channel_energies:
        ordered = [float(channel_energies[i]) for i in expr.perm_indices] if len(expr.perm_indices) == len(channel_energies) else [float(x) for x in channel_energies]
        tot_e, cur, b2, eps, rho, lyap = max(sum(ordered), 1e-18), 0, 0.0, 0.0, 0.0, 0.0
        for s in expr.strata:
            if s.width <= 0: continue
            ef = sum(ordered[cur : cur + s.width]) / tot_e; cur += s.width
            bs, es, rs, ls = _leaf_moments(s.codec, tensor_moments=tensor_moments, partner_bases=partner_bases)
            b2, eps, rho, lyap = b2 + ef * bs * bs, eps + ef * es, rho + ef * rs, lyap + ef * ls
        return OperatorMoments(round(bpe, 3), math.sqrt(max(b2, 0.0)), eps, rho, lyap, round(10.0 * math.log10(1.0 / max(eps + b2, 1e-30)), 2))
    b_rms, eps, rho, lyap = _leaf_moments(expr, tensor_moments=tensor_moments, partner_bases=partner_bases)
    return OperatorMoments(round(bpe, 3), b_rms, eps, rho, lyap, round(10.0 * math.log10(1.0 / max(eps + b_rms * b_rms, 1e-30)), 2))

def _combine_weighted_roofline(parts: Sequence[tuple[float, tuple[float, float, int]]]) -> tuple[float, float, int]:
    tot_w = sum(w for w, _ in parts if w > 0.0)
    if tot_w <= 0.0: return (1.0, 1.0, 0)
    inv_rate, af_sum, min_gk = 0.0, 0.0, 0
    for w, (m, af, gk) in parts:
        if w <= 0.0: continue
        wf, rate = w / tot_w, max(1e-6, float(m)) / max(1e-6, float(af))
        inv_rate += wf / rate
        af_sum += wf * max(1e-6, float(af))
        if gk > 0: min_gk = gk if min_gk == 0 else min(min_gk, gk)
    eff_af = max(1e-6, min(1.0, af_sum))
    return ((1.0 / max(1e-9, inv_rate)) * eff_af, eff_af, min_gk)

def codec_roofline_factors(expr: CodecExpr) -> tuple[float, float, int]:
    """Structural roofline throughput factors ``(macs_per_hw_op, active_fraction, acc_guard_k)``."""
    if isinstance(expr, (CodecAtom, StreamLutCode, LogRangeCode)): return (1.0, 1.0, 0)
    if isinstance(expr, MixedRadixPack):
        im, iaf, igk = codec_roofline_factors(expr.inner)
        gk = int(expr.k_window) if igk <= 0 else (igk if int(expr.k_window) <= 0 else min(int(expr.k_window), igk))
        return (float(expr.macs_per_hw_op) * im, max(1e-6, min(1.0, float(expr.active_fraction) * iaf)), gk)
    if isinstance(expr, (DiagonalGauge, OrthoWrap)): return codec_roofline_factors(expr.inner)
    if isinstance(expr, WireCodecExpr): return codec_roofline_factors(expr.payload)
    if isinstance(expr, SparseOutlierSplit): return codec_roofline_factors(expr.bulk)
    if isinstance(expr, BlockSplitSum):
        return _combine_weighted_roofline([(float(s.width), codec_roofline_factors(s.codec)) for s in expr.strata if s.width > 0])
    if isinstance(expr, SubspaceSplitSum):
        f = min(1.0, float(expr.rank_r) / max(1.0, float(expr.k_total))) if expr.k_total > 0 else 0.0
        return _combine_weighted_roofline([(f, codec_roofline_factors(expr.subspace)), (1.0 - f, codec_roofline_factors(expr.complement))])
    if isinstance(expr, (ResidualCode, RecurrentCarryCodec)): return codec_roofline_factors(expr.base)
    if isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        return _combine_weighted_roofline([(hf, codec_roofline_factors(expr.hot)), (1.0 - hf, codec_roofline_factors(expr.cold))])
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def codec_expr_structure(expr: CodecExpr) -> CodecStructure:
    if isinstance(expr, DiagonalGauge): return codec_expr_structure(expr.inner)
    if isinstance(expr, WireCodecExpr): return codec_expr_structure(expr.payload)
    if isinstance(expr, (CodecAtom, StreamLutCode, LogRangeCode)): return expr.codec_structure()
    if isinstance(expr, MixedRadixPack):
        b = codec_expr_structure(expr.inner)
        m, af, gk = codec_roofline_factors(expr)
        return replace(b, bpe_payload=effective_bpe(expr), unpack_ops_by_operand=((HwOperand.I8, 0.0), (HwOperand.BF16, 2.0)), supports_had_passthrough=True, macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af)
    if isinstance(expr, OrthoWrap):
        b = codec_expr_structure(expr.inner)
        return replace(b, basis_ops_per_elem=18.0 if expr.basis.is_hadamard else b.basis_ops_per_elem, supports_had_passthrough=expr.basis.is_hadamard or b.supports_had_passthrough)
    if isinstance(expr, SparseOutlierSplit):
        b, ex_dec, ex_pk = codec_expr_structure(expr.bulk), 2.5 * float(expr.k_outliers), 12.0 * float(expr.k_outliers)
        return replace(b, bpe_payload=effective_bpe(expr), block_elems=expr.block_size, k_align=expr.block_size, unpack_ops_by_operand=tuple((op, ops + ex_dec) for op, ops in b.unpack_ops_by_operand), pack_ops_per_elem=b.pack_ops_per_elem + ex_pk, load_efficiency=max(0.80, b.load_efficiency - 0.04), store_efficiency=max(0.78, b.store_efficiency - 0.05))
    if isinstance(expr, BlockSplitSum):
        if (active := [s for s in expr.strata if s.width > 0]):
            tot_w = float(sum(s.width for s in active))
            sts = [(float(s.width) / tot_w, codec_expr_structure(s.codec)) for s in active]
            b = max(sts, key=lambda pair: pair[0])[1]
            m, af, gk = codec_roofline_factors(expr)
            pk_w = sum(wf * st.pack_ops_per_elem for wf, st in sts)
            bas_w = sum(wf * st.basis_ops_per_elem for wf, st in sts)
            unp_map: dict[HwOperand, float] = {}
            for wf, st in sts:
                for op_hw, ops in st.unpack_ops_by_operand:
                    unp_map[op_hw] = unp_map.get(op_hw, 0.0) + wf * ops
            return replace(
                b, bpe_payload=effective_bpe(expr), pack_ops_per_elem=pk_w, basis_ops_per_elem=bas_w,
                unpack_ops_by_operand=tuple(unp_map.items()) or b.unpack_ops_by_operand,
                sram_lut_bytes=max(st.sram_lut_bytes for _, st in sts),
                requires_aot=any(st.requires_aot for _, st in sts),
                load_efficiency=max(0.85, sum(wf * st.load_efficiency for wf, st in sts) - 0.02),
                macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af,
            )
    if isinstance(expr, ResidualCode):
        b, r = codec_expr_structure(expr.base), codec_expr_structure(expr.residual)
        r_unp = dict(r.unpack_ops_by_operand)
        unp = tuple((op_hw, ops + r_unp.get(op_hw, 2.0) + 0.5) for op_hw, ops in b.unpack_ops_by_operand)
        return replace(
            b, bpe_payload=effective_bpe(expr), unpack_ops_by_operand=unp,
            pack_ops_per_elem=b.pack_ops_per_elem + r.pack_ops_per_elem + 2.5,
            sram_lut_bytes=max(b.sram_lut_bytes, r.sram_lut_bytes),
            requires_aot=b.requires_aot or r.requires_aot, load_efficiency=max(0.82, b.load_efficiency - 0.04),
        )
    if isinstance(expr, SubspaceSplitSum):
        m, af, gk = codec_roofline_factors(expr)
        return replace(codec_expr_structure(expr.complement), bpe_payload=effective_bpe(expr), macs_per_hw_op=m, acc_guard_k=gk, active_fraction=af)
    if isinstance(expr, RecurrentCarryCodec): return replace(codec_expr_structure(expr.base), bpe_payload=effective_bpe(expr))
    if isinstance(expr, KVCacheCodec): return replace(codec_expr_structure(expr.cold), bpe_payload=effective_bpe(expr))
    return CodecStructure(bpe_payload=effective_bpe(expr))

_codec_expr_structure = codec_expr_structure

def best_hw_operand_for_codec(expr: CodecExpr, node: str | NodeArch) -> HwOperand:
    arch = resolve_target_node(node)
    unw = unwrap_codec_transforms(expr.payload if isinstance(expr, WireCodecExpr) else expr)
    if isinstance(unw.core, (CodecAtom, StreamLutCode)): return unw.core.best_hw_operand(arch)
    return best if (best := arch.best_mma_operand(codec_expr_structure(expr).supported_operands())) is not None else (HwOperand.BF16 if arch.supports_mma(HwOperand.BF16) else HwOperand.F32)

def evaluate_codec_expr(
    expr: CodecExpr, *, channel_energies: Sequence[float] | None = None, tensor_moments: TensorMoments | None = None,
    partner_bases: Sequence[OrthoBasis] | None = None, m: int = 8, n: int = 4096, k: int = 4096,
    bw_gbs: float | None = None, node_arch: str | NodeArch = M5_ULTRA_NODE, basis_hoisted: bool = True, depth_L: int = 3, temperature: float = 0.7,
) -> tuple[float, float, float, float]:
    node = resolve_target_node(node_arch)
    mom = evaluate_operator_moments(expr, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases)
    kl_val, eff_bw = mom.analytical_kl(depth_L=depth_L, temperature=temperature), max((bw_gbs if bw_gbs is not None else node.total_dram_bw_gbs) * node.mem_bw_efficiency, 1.0)
    def _sub_t(sub: CodecExpr, *, ce: Sequence[float] | None = None, k_val: int = k, bh: bool = basis_hoisted) -> float:
        return evaluate_codec_expr(sub, channel_energies=ce, m=m, n=n, k=k_val, bw_gbs=bw_gbs, node_arch=node, basis_hoisted=bh, depth_L=depth_L, temperature=temperature)[3]
    if isinstance(expr, DiagonalGauge):
        t_in = _sub_t(expr.inner, ce=channel_energies)
        if expr.folded_into_norm:
            t_us = t_in
        elif expr.fused_inline:
            nc_bpe = effective_bpe(expr.norm_codec) if expr.norm_codec is not None else 8.5
            t_us = t_in + (float(k) * (nc_bpe / 8.0) / (eff_bw * 1e9)) * 1e6
        else:
            t_us = t_in + node.launch_alpha_us + (float(m) * float(k) * 4.0 / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, LogRangeCode):
        t_us = (float(k) * (mom.bpe / 8.0) / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        t_us = 0.0 if not active else (node.launch_alpha_us + sum(max(0.0, _sub_t(s.codec, k_val=s.width, bh=basis_hoisted) - node.launch_alpha_us) for s in active))
    elif isinstance(expr, SubspaceSplitSum):
        st = codec_expr_structure(expr.subspace)
        t_us = _sub_t(expr.complement) + derive_local_linear_cost(node, st, m, expr.rank_r, k, basis_hoisted=True).time_us + derive_local_linear_cost(node, st, m, n, expr.rank_r, basis_hoisted=True).time_us
    elif isinstance(expr, ResidualCode):
        t_b = _sub_t(expr.base)
        if expr.rank_r > 0:
            st = codec_expr_structure(expr.residual)
            t_us = t_b + derive_local_linear_cost(node, st, m, expr.rank_r, k, basis_hoisted=True).time_us + derive_local_linear_cost(node, st, m, n, expr.rank_r, basis_hoisted=True).time_us
        else: t_us = t_b + max(0.0, _sub_t(expr.residual) - node.launch_alpha_us)
    elif isinstance(expr, RecurrentCarryCodec):
        t_us = node.launch_alpha_us + (float(m) * float(k) * (mom.bpe / 8.0) * 2.0 / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, KVCacheCodec):
        hf, tot_e = expr.hot_fraction, float(m) * float(expr.effective_seq_len) * float(n) * float(k) * 2.0 * expr.effective_storage_factor
        _, hbw = derive_codec_bw(node, codec_expr_structure(expr.hot), basis_hoisted=expr.basis_hoisted_qk)
        _, cbw = derive_codec_bw(node, codec_expr_structure(expr.cold), basis_hoisted=expr.basis_hoisted_qk)
        t_us = node.launch_alpha_us + (hf * tot_e * 2.0 / ((hbw or eff_bw) * 1e9) + (1.0 - hf) * tot_e * 2.0 / ((cbw or eff_bw) * 1e9)) * 1e6
    elif isinstance(expr, WireCodecExpr):
        ps, bf16_b = codec_expr_structure(expr.payload), float(m) * float(n) * 2.0
        wire_b = ps.header_bytes_fixed + float(m) * float(n) * (mom.bpe / 8.0)
        enc_g, dec_g = derive_codec_bw(node, ps, basis_hoisted=basis_hoisted)
        t_enc = 0.0 if mom.bpe >= 16.0 else (node.launch_alpha_us + (bf16_b / (max(enc_g, 1.0) * 1e9)) * 1e6)
        t_dec = 0.0 if mom.bpe >= 16.0 else (node.launch_alpha_us + (bf16_b / (max(dec_g, 1.0) * 1e9)) * 1e6)
        t_wire = (wire_b / (max(expr.link_gbs, 0.1) * 1e9)) * 1e6
        t_us = expr.latency_us + t_enc + (max(t_wire, t_dec) if expr.pipelined else (t_wire + t_dec))
    else:
        t_us = derive_local_linear_cost(node, codec_expr_structure(expr), m, n, k, basis_hoisted=basis_hoisted).time_us
        unw_c = unwrap_codec_transforms(expr)
        if isinstance(unw_c.core, MixedRadixPack):
            in_rot = any(b != IDENTITY_BASIS for b in unw_c.ortho_bases)
            pr2 = tensor_moments.lookup(rotated=in_rot, k_outliers=0)[0] if tensor_moments is not None else 7.3
            p_ov = unw_c.core.radix_spec.overflow_prob(peak_to_rms2=pr2)
            t_us *= (1.0 + 1.5 * p_ov)
    return (round(mom.bpe, 3), round(mom.snr_db, 2), kl_val, round(t_us, 3))


# 5. CodecExpr <-> CodecDescriptor Factorized Lowering & Wire Projection
_ATOM_KIND_TO_ID: dict[AtomKind, AtomId] = {
    AtomKind.BF16: AtomId.BF16, AtomKind.INT4: AtomId.INT4_SYM, AtomKind.INT4_ASYM: AtomId.INT4_ASYM_ZP, AtomKind.INT6: AtomId.INT6_SYM,
    AtomKind.INT8: AtomId.INT8_SYM, AtomKind.LUT4_16: AtomId.LUT4_16, AtomKind.FP4_E2M1: AtomId.FP4_E2M1,
    AtomKind.FP8_E4M3: AtomId.FP8_E4M3, AtomKind.RVQ_27B: AtomId.RVQ_27B, AtomKind.FP32: AtomId.FP32,
    AtomKind.ZERO: AtomId.ZERO, AtomKind.STREAM_LUT_I8: AtomId.STREAM_LUT_I8,
}
_ATOM_ID_TO_ATOM: dict[AtomId, CodecAtom] = {
    AtomId.BF16: ATOM_WIRE_BF16, AtomId.FP16: ATOM_WIRE_BF16, AtomId.FP32: ATOM_FP32,
    AtomId.INT4_SYM: ATOM_INT4, AtomId.INT4_ASYM_ZP: ATOM_INT4_ASYM, AtomId.INT6_SYM: ATOM_INT6,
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
_ATOM_DEFAULT_LUT: dict[AtomId, LutKind] = {AtomId.LUT4_16: LutKind.LUT16_F32, AtomId.FP4_E2M1: LutKind.NVFP4_GSCALE, AtomId.STREAM_LUT_I8: LutKind.LUT_I8_SRAM}
_WIRE_NAME_TABLE: dict[AtomKind, tuple[str, str]] = {
    AtomKind.BF16: ("bf16", "bf16"), AtomKind.FP32: ("fp32", "fp32"), AtomKind.ZERO: ("zero", "zero"),
    AtomKind.FP4_E2M1: ("nvfp4_pk", "nvfp4_pk"), AtomKind.FP8_E4M3: ("fp8", "fp8"),
    AtomKind.INT8: ("int8", "had8"), AtomKind.INT6: ("int6", "had6_pk"), AtomKind.INT4: ("int4", "had4"), AtomKind.INT4_ASYM: ("asym4", "had_asym4"), AtomKind.LUT4_16: ("lut4", "had_lut4"),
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
        return OrthoWrap(antithetic_fwht64_basis(desc.walsh_row) if desc.walsh_row else RAD_FWHT64_BASIS, expr)
    return OrthoWrap(OrthoBasis(OrthoKind.ROTATION, axis=-1, block_size=64), expr) if desc.basis == BasisKind.RHT64 else expr

def lower_expr_to_descriptor(expr: CodecExpr) -> CodecDescriptor | None:
    basis, walsh_row, sparse_k, sparse_dt, cur = BasisKind.IDENTITY, 0, 0, SparseDtype.BF16, expr
    while True:
        if isinstance(cur, DiagonalGauge): cur = cur.inner
        elif isinstance(cur, WireCodecExpr):
            if cur.carry_codec is not None: return None
            cur = cur.payload
        elif isinstance(cur, KVCacheCodec): cur = cur.cold
        elif isinstance(cur, OrthoWrap):
            if cur.basis.kind == OrthoKind.RADEMACHER_FWHT:
                basis = BasisKind.FWHT64
                if (d_rec := recover_walsh_row64(int(cur.basis.rad_sign_mask) ^ int(RAD_FWHT64_BASIS.rad_sign_mask))) is not None: walsh_row = d_rec
            elif cur.basis.kind == OrthoKind.PLAIN_FWHT: basis = BasisKind.FWHT64
            elif cur.basis.kind == OrthoKind.ROTATION: basis = BasisKind.RHT64
            cur = cur.inner
        elif isinstance(cur, SparseOutlierSplit):
            if cur.block_size != 64 or not (0 <= cur.k_outliers <= 7): return None
            sparse_k = int(cur.k_outliers)
            sparse_dt = SparseDtype.INT8 if (isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.INT8) else (SparseDtype.FP32 if (isinstance(cur.outlier, CodecAtom) and cur.outlier.kind == AtomKind.FP32 and cur.meta_bits_per_block and cur.meta_bits_per_block >= sparse_k * 40.0) else SparseDtype.BF16)
            cur = cur.bulk
        else: break
    if isinstance(cur, StreamLutCode):
        return CodecDescriptor(AtomId.STREAM_LUT_I8, cur.scale_fmt, basis, walsh_row, sparse_k, sparse_dt, LutKind.LUT_I8_SRAM if cur.codebook_codomain == "int8" else LutKind.LUT16_F32)
    if not isinstance(cur, CodecAtom) or cur.kind not in _ATOM_KIND_TO_ID: return None
    aid = _ATOM_KIND_TO_ID[cur.kind]
    return CodecDescriptor(aid, _ATOM_DEFAULT_SCALE[aid], basis, walsh_row, sparse_k, sparse_dt, _ATOM_DEFAULT_LUT.get(aid, LutKind.NONE))

def codec_expr_to_wire_codec_name(expr: CodecExpr) -> str:
    payload = expr.payload if isinstance(expr, WireCodecExpr) else expr
    unw = unwrap_codec_transforms(payload)
    has_had, core, sparse_k, sparse_tag = any(b.is_hadamard for b in unw.ortho_bases), unw.core, 0, ""
    if isinstance(core, SparseOutlierSplit):
        sparse_k, out_ex, bu = int(core.k_outliers), core.outlier, unwrap_codec_transforms(core.bulk)
        has_had, core = has_had or any(b.is_hadamard for b in bu.ortho_bases), bu.core
        oa = out_ex.kind if isinstance(out_ex, CodecAtom) else AtomKind.BF16
        sparse_tag = "fp8" if oa == AtomKind.FP8_E4M3 else ("i8" if oa == AtomKind.INT8 else ("f32" if oa == AtomKind.FP32 else ""))
    elif isinstance(core, BlockSplitSum) and (active := [s for s in core.strata if s.width > 0]):
        return codec_expr_to_wire_codec_name(max(active, key=lambda s: s.width).codec)
    elif isinstance(core, ResidualCode):
        b_ex = OrthoWrap(unw.ortho_bases[0], core.base) if (has_had and not any(b.is_hadamard for b in unwrap_codec_transforms(core.base).ortho_bases)) else core.base
        r_ex = OrthoWrap(unw.ortho_bases[0], core.residual) if (has_had and not any(b.is_hadamard for b in unwrap_codec_transforms(core.residual).ortho_bases)) else core.residual
        return f"res_{codec_expr_to_wire_codec_name(b_ex)}__{codec_expr_to_wire_codec_name(r_ex)}"
    elif isinstance(core, RecurrentCarryCodec): return codec_expr_to_wire_codec_name(core.base)
    elif isinstance(core, KVCacheCodec): return codec_expr_to_wire_codec_name(core.cold)
    if isinstance(core, CodecAtom):
        pair = _WIRE_NAME_TABLE.get(core.kind)
        base = (pair[1] if has_had else pair[0]) if pair is not None else core.kind.value
    elif isinstance(core, StreamLutCode):
        st_s = f"x{core.stages}" if int(core.stages) > 1 else ""
        base = f"{'had_' if has_had else ''}slut{core.bits_per_index}b{st_s}"
    elif isinstance(core, LogRangeCode): base = core.label()
    elif isinstance(core, MixedRadixPack): base = f"{'had_' if has_had else ''}mr{core.row_pack}x{core.col_pack}_{codec_expr_to_wire_codec_name(core.inner)}"
    else: base = payload.label()
    return f"sp{sparse_k}{sparse_tag}_{base}" if sparse_k > 0 else base

def project_wire_codec_expr(expr: CodecExpr) -> tuple[str, str, float, int]:
    payload = expr.payload if isinstance(expr, WireCodecExpr) else expr
    unw = unwrap_codec_transforms(payload)
    basis = next(("fwht64" if b.is_hadamard else "rht64" for b in unw.ortho_bases if b.is_hadamard or b.kind == OrthoKind.ROTATION), "id")
    core, name, bpe = unw.core, codec_expr_to_wire_codec_name(payload), float(effective_bpe(expr))
    if isinstance(core, SparseOutlierSplit):
        if basis == "id" and any(b.is_hadamard for b in unwrap_codec_transforms(core.bulk).ortho_bases): basis = "fwht64"
        return name, basis, bpe, max(1, int(core.block_size))
    if isinstance(core, CodecAtom):
        blk = {AtomKind.BF16: 1, AtomKind.FP32: 1, AtomKind.ZERO: 1, AtomKind.FP4_E2M1: 16, AtomKind.FP8_E4M3: 32}.get(core.kind, 64)
    else:
        blk = max(1, int(core.block_size)) if isinstance(core, StreamLutCode) else (64 if basis != "id" else 1)
    return name, basis, bpe, blk

def infer_wire_codec_expr(name: str, bits_per_elem: float = -1.0, basis: str = "") -> CodecExpr:
    key, bkey = name.strip().lower(), basis.strip().lower()
    if key in ("zero", "null", "atom_zero") or bits_per_elem == 0.0: return ATOM_ZERO
    if key.startswith("res_") and "__" in key:
        p0, p1 = key[4:].split("__", 1)
        e0, e1 = infer_wire_codec_expr(p0, -1.0, bkey), infer_wire_codec_expr(p1, -1.0, bkey)
        if isinstance(e0, OrthoWrap) and isinstance(e1, OrthoWrap) and e0.basis == e1.basis:
            return OrthoWrap(e0.basis, ResidualCode(e0.inner, e1.inner, 0, 0, 0, False))
        return ResidualCode(e0, e1, 0, 0, 0, False)
    sparse_k, sparse_out = 0, ATOM_WIRE_BF16
    if key.startswith("sp") and "_" in key:
        head, tail = key.split("_", 1)
        n_dig = 0
        while 2 + n_dig < len(head) and head[2 + n_dig].isdigit():
            n_dig += 1
        digits, sfx = head[2:2 + n_dig], head[2 + n_dig:]
        if digits and sfx in ("", "bf", "fp8", "i8", "f32"):
            sparse_k, key = int(digits), tail
            sparse_out = {"fp8": ATOM_FP8_E4M3, "i8": ATOM_INT8, "f32": ATOM_FP32}.get(sfx, ATOM_WIRE_BF16)
    elif key.startswith(("sel_top", "sel")):
        sparse_k = next((kc for kc in (4, 2, 1) if f"top{kc}" in key or f"sel{kc}" in key), 0)
    use_had = bkey in ("fwht64", "had64", "fwht") or ("had" in key) or ("slut" in key) or ("stream_lut" in key)
    use_rot = bkey in ("rht64", "rot", "rotation")
    if "bf16" in key or "bfloat16" in key: core: CodecExpr = ATOM_WIRE_BF16; use_had = False
    elif "fp32" in key or "f32" in key or "float32" in key: core = ATOM_FP32; use_had = False
    elif "nvfp4" in key or "fp4" in key: core = ATOM_FP4_E2M1
    elif "fp8" in key or "mxfp8" in key: core = ATOM_FP8_E4M3
    elif "slut" in key or "stream_lut" in key:
        bits = 4 if "4b" in key else (3 if "3b" in key else 2)
        st_n = 2 if "x2" in key else (3 if "x3" in key else 1)
        core = StreamLutCode(bits_per_index=bits, stages=st_n, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.BLK64_FP16)
    elif "lut4" in key: core = ATOM_LUT4_16
    elif "rvq" in key: core = ATOM_RVQ_27B
    elif key.startswith("mr") and "_" in key and "x" in key.split("_", 1)[0]:
        mr_head, mr_tail = key.split("_", 1)
        rp_s, cp_s = mr_head[2:].split("x", 1)
        if not (rp_s.isdigit() and cp_s.isdigit()):
            raise ValueError(f"Invalid mixed-radix wire codec specification: {name!r}")
        core = MixedRadixPack(infer_wire_codec_expr(mr_tail, -1.0, "id"), row_pack=int(rp_s), col_pack=int(cp_s))
    elif "int4" in key or "had4" in key or key == "i4": core = ATOM_INT4
    elif "int6" in key or "had6" in key or key == "i6": core = ATOM_INT6
    elif "int8" in key or "had8" in key or "raw_u8" in key or key == "i8": core = ATOM_INT8
    elif bits_per_elem > 0.0: core = ATOM_INT4 if bits_per_elem <= 4.5 else (ATOM_INT6 if bits_per_elem <= 6.5 else (ATOM_INT8 if bits_per_elem <= 8.5 else (ATOM_WIRE_BF16 if bits_per_elem <= 16.0 else ATOM_FP32)))
    else: raise ValueError(f"Unrecognized wire codec specification: {name!r}")
    if sparse_k > 0: core = SparseOutlierSplit(sparse_k, 64, sparse_out, core)
    if use_had: return OrthoWrap(RAD_FWHT64_BASIS, core)
    return OrthoWrap(OrthoBasis(OrthoKind.ROTATION, axis=-1, block_size=64), core) if use_rot else core

def resolve_wire_codec_fields(name: str, bits_per_elem: float, basis: str, codec_expr: CodecExpr | None) -> tuple[str, str, float, CodecExpr]:
    if codec_expr is not None:
        dn, db, dbpe, _ = project_wire_codec_expr(codec_expr)
        return dn, (basis or db), (bits_per_elem if bits_per_elem >= 0.0 else dbpe), codec_expr
    eb = basis or ("fwht64" if "had" in name.lower() else "id")
    inf = infer_wire_codec_expr(name, bits_per_elem, eb)
    return name, eb, (bits_per_elem if bits_per_elem >= 0.0 else float(effective_bpe(inf))), inf


# 6. Pareto Image Synthesis, Wire Codec Selection, and Compositional Helpers
@dataclass(frozen=True)
class BilinearTerm:
    name: str; support_kind: str; width: int; total_width: int; codec: CodecExpr
    ortho_bases: tuple[OrthoBasis, ...] = (); gauge_alpha: float = 0.0; gauge_folded: bool = True
    radix_spec: RadixSpec | None = None; stage_idx: int = 0; k_outliers: int = 0; rank_r: int = 0; energy_frac: float = 1.0
    @property
    def width_frac(self) -> float: return float(self.width) / float(max(1, self.total_width))
    @property
    def is_hadamard(self) -> bool: return any(b.is_hadamard for b in self.ortho_bases)

@dataclass(frozen=True)
class BilinearTermExpr:
    source: CodecExpr; terms: tuple[BilinearTerm, ...]; total_width: int = 4096
    @property
    def is_multi_stratum(self) -> bool: return sum(1 for t in self.terms if t.support_kind == "interval") > 1

@dataclass(frozen=True)
class BilinearPairSpec:
    a_expr: CodecExpr; w_expr: CodecExpr; active_pairs: tuple[tuple[int, int], ...]
    coupled_mse: float; coupled_snr_db: float; coupled_kl: float; total_us: float
    total_bpe: float; mma_operand: HwOperand; basis_cancelled: bool

@dataclass(frozen=True)
class ChainHomomorphicCost:
    stay_encoded_us: float; premature_decode_us: float; premature_decode_penalty_us: float
    stratum_decode_steps: tuple[tuple[str, tuple[int, ...]], ...]
    stratum_homomorphic_ratios: tuple[tuple[str, float], ...]

@dataclass(frozen=True)
class OperandTupleChoice:
    act_codec: CodecExpr; weight_codec: CodecExpr; total_bpe: float; coupled_snr_db: float
    coupled_kl: float; total_us: float; mma_operand: HwOperand; basis_cancelled: bool


def to_bilinear_terms(expr: CodecExpr, *, total_width: int = 4096, channel_energies: Sequence[float] | None = None) -> BilinearTermExpr:
    tw = max(1, int(total_width))
    ordered_e = [float(x) for x in channel_energies] if channel_energies else None
    tot_e, out = (max(sum(ordered_e), 1e-18) if ordered_e else 1.0), []
    _tag = lambda nm, sfx: f"{nm}:{sfx}" if nm else sfx

    def _emit(sub: CodecExpr, name: str, sup: str, w: int, e_off: int, e_frac: float, bases: tuple[OrthoBasis, ...], ga: float, gf: bool, stage: int) -> None:
        if isinstance(sub, WireCodecExpr): _emit(sub.payload, name, sup, w, e_off, e_frac, bases, ga, gf, stage); return
        unw = unwrap_codec_transforms(sub)
        nb, nga, ngf, core = bases + unw.ortho_bases, (unw.gauges[-1].alpha if unw.gauges else ga), (all(g.folded_into_norm for g in unw.gauges) if unw.gauges else gf), unw.core
        if isinstance(core, BlockSplitSum):
            if not (active := [s for s in core.strata if int(s.width) > 0]): return
            sw_sum = max(1, sum(int(s.width) for s in active))
            perm_e = [ordered_e[i] for i in core.perm_indices] if (ordered_e and len(core.perm_indices) == len(ordered_e)) else ordered_e
            cur_e = e_off
            for s in active:
                sw = int(s.width) if sw_sum == w else max(1, int(round(w * float(s.width) / float(sw_sum))))
                ef = (sum(perm_e[cur_e : cur_e + sw]) / tot_e) if (perm_e is not None and cur_e + sw <= len(perm_e)) else (e_frac * float(sw) / float(max(1, w)))
                _emit(s.codec, _tag(name, s.name), "interval", sw, cur_e, ef, nb, nga, ngf, stage); cur_e += sw
        elif isinstance(core, SparseOutlierSplit):
            k_o = max(0, int(core.k_outliers))
            in_rot = any(b.is_hadamard or b.kind == OrthoKind.ROTATION for b in nb)
            et = ((0.0, 0.11, 0.19, 0.25, 0.30) if in_rot else (0.0, 0.42, 0.68, 0.80, 0.88))[min(k_o, 4)]
            out.append(BilinearTerm(_tag(name, f"sp{k_o}"), "topk_mask", w, tw, core.outlier, nb, nga, ngf, None, stage, k_o, 0, e_frac * et))
            _emit(core.bulk, _tag(name, "bulk"), sup, w, e_off, e_frac * (1.0 - et), nb, nga, ngf, stage)
        elif isinstance(core, ResidualCode):
            _emit(core.base, _tag(name, f"s{stage}"), sup, w, e_off, e_frac, nb, nga, ngf, stage)
            bb_m, eb_m, _, _ = _leaf_moments(core.base, inside_basis=any(b.is_hadamard for b in nb))
            out.append(BilinearTerm(_tag(name, f"res{stage+1}"), "low_rank" if int(core.rank_r) > 0 else "full_plane", w, tw, core.residual, nb, nga, ngf, None, stage + 1, 0, int(core.rank_r), e_frac * min(0.25, max(1e-7, eb_m + bb_m * bb_m))))
        elif isinstance(core, SubspaceSplitSum):
            f = min(1.0, float(core.rank_r) / max(1.0, float(core.k_total or w)))
            out.append(BilinearTerm(_tag(name, "sub"), "low_rank", w, tw, core.subspace, nb, nga, ngf, None, stage, 0, int(core.rank_r), e_frac * f))
            _emit(core.complement, _tag(name, "comp"), sup, w, e_off, e_frac * (1.0 - f), nb, nga, ngf, stage)
        elif isinstance(core, StreamLutCode) and int(core.stages) > 1:
            st_leaf = replace(core, stages=1)
            out.extend(BilinearTerm(_tag(name, f"rvq{i}"), "full_plane", w, tw, st_leaf, nb, nga, ngf, None, stage + i, 0, 0, e_frac * (0.05 ** i)) for i in range(int(core.stages)))
        elif isinstance(core, MixedRadixPack):
            out.append(BilinearTerm(name or "mr", sup, w, tw, core, nb, nga, ngf, core.radix_spec, stage, 0, 0, e_frac))
        elif isinstance(core, RecurrentCarryCodec):
            _emit(core.base, _tag(name, "base"), sup, w, e_off, e_frac, nb, nga, ngf, stage)
            out.append(BilinearTerm(_tag(name, "carry"), "full_plane", w, tw, core.carry, nb, nga, ngf, None, stage + 1, 0, 0, e_frac * 0.01))
        elif isinstance(core, KVCacheCodec):
            hf = core.hot_fraction; hw = max(1, int(round(w * hf)))
            _emit(core.hot, _tag(name, "hot"), "seq_window", hw, e_off, e_frac * hf, nb, nga, ngf, stage)
            _emit(core.cold, _tag(name, "cold"), "seq_window", max(1, w - hw), e_off, e_frac * (1.0 - hf), nb, nga, ngf, stage)
        else:
            out.append(BilinearTerm(name or "main", sup, w, tw, core, nb, nga, ngf, None, stage, 0, 0, e_frac))

    _emit(expr, "", "interval", tw, 0, 1.0, (), 0.0, True, 0)
    return BilinearTermExpr(expr, tuple(out), tw)


def term_homomorphic_classes(expr: CodecExpr, monoid_kind: str, *, block_scalar_gain: bool = True, total_width: int = 4096) -> tuple[tuple[BilinearTerm, HomomorphismClass], ...]:
    mk = str(monoid_kind).strip().lower()
    res: list[tuple[BilinearTerm, HomomorphismClass]] = []
    for t in to_bilinear_terms(expr, total_width=total_width).terms:
        has_rot = any(b.is_hadamard or b.kind == OrthoKind.ROTATION for b in t.ortho_bases)
        if mk not in _ALL_MONOIDS: cls = HomomorphismClass.DECODE_ONLY
        elif mk in _OVERWRITE_MONOIDS: cls = HomomorphismClass.EXACT
        elif mk in _NONLINEAR_MONOIDS:
            bad = has_rot or t.radix_spec is not None or t.support_kind in ("topk_mask", "low_rank") or (isinstance(t.codec, CodecAtom) and t.codec.kind == AtomKind.RVQ_27B) or (isinstance(t.codec, StreamLutCode) and (t.codec.group_dim > 1 or t.codec.lattice_coset or t.codec.entropy_wrap))
            cls = HomomorphismClass.DECODE_ONLY if bad else HomomorphismClass.EXACT
        elif (mk in _AFFINE_SCAN_MONOIDS and (has_rot or t.rank_r > 0) and not block_scalar_gain) or (mk in {"c1_welford", "welford"} and t.gauge_alpha != 0.0 and not t.gauge_folded):
            cls = HomomorphismClass.DECODE_ONLY
        else: cls = HomomorphismClass.FRAME_EQUIVARIANT if has_rot else HomomorphismClass.EXACT
        res.append((t, cls))
    return tuple(res)


def price_chain_homomorphic_flow(
    expr: CodecExpr, op_chain: Sequence[tuple[str, str]], *, node_arch: str | NodeArch = M5_ULTRA_NODE,
    num_elems: int = 256 * 4096, link_gbs: float = 0.0, channel_energies: Sequence[float] | None = None, total_width: int = 4096,
) -> ChainHomomorphicCost:
    node, n_el = resolve_target_node(node_arch), max(1, int(num_elems))
    dram_b_us = max(1e-6, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency) * 1e3)
    link_b_us = max(1e-6, float(link_gbs) * 1e3) if link_gbs > 0.0 else 0.0
    stay_us, prem_us, dec_steps_out, hom_ratios_out = 0.0, 0.0, [], []
    for t in to_bilinear_terms(expr, total_width=total_width, channel_energies=channel_energies).terms:
        el_t, st = float(n_el) * t.width_frac, codec_expr_structure(t.codec)
        if t.is_hadamard: st = replace(st, basis_ops_per_elem=18.0)
        enc_g, dec_g = derive_codec_bw(node, st, basis_hoisted=False)
        bpe_t, raw_b = effective_bpe(t.codec), el_t * 2.0
        coded_b = el_t * (bpe_t / 8.0)
        t_dec_one = 0.0 if (bpe_t >= 16.0 and not t.is_hadamard) else (raw_b / max(1e-6, dec_g * 1e3))
        t_enc_one = 0.0 if (bpe_t >= 16.0 and not t.is_hadamard) else (raw_b / max(1e-6, enc_g * 1e3))
        encoded, dec_steps, hom_ok = True, [], 0
        for step_i, (op_k, mk) in enumerate(op_chain):
            op_l, mk_l = op_k.strip().lower(), mk.strip().lower()
            is_comm = op_l in ("transfer", "allreduce", "reducescatter", "allgather", "broadcast", "p2p")
            bw_use = link_b_us if (is_comm and link_b_us > 0.0) else dram_b_us
            if op_l in ("silu", "gelu", "relu", "tanh", "sigmoid", "softcap", "swiglu", "geglu") or mk_l in _NONLINEAR_MONOIDS:
                cls = HomomorphismClass.DECODE_ONLY if (t.is_hadamard or bpe_t < 16.0 or t.radix_spec is not None) else HomomorphismClass.EXACT
            elif op_l in _WEIGHT_ABSORBABLE_OPS or op_l in _ORTHO_INVARIANT_OPS:
                cls = HomomorphismClass.FRAME_EQUIVARIANT if t.is_hadamard else HomomorphismClass.EXACT
            else:
                cls = term_homomorphic_classes(OrthoWrap(t.ortho_bases[0], t.codec) if t.is_hadamard else t.codec, mk_l or "c0_sum")[0][1]
            if cls != HomomorphismClass.DECODE_ONLY:
                hom_ok += 1
                if not encoded and is_comm and link_b_us > 0.0 and (t_enc_one + coded_b / link_b_us) < (raw_b / link_b_us):
                    stay_us += t_enc_one; encoded = True
                stay_us += (coded_b if encoded else raw_b) / bw_use
            else:
                if encoded: stay_us += t_dec_one; dec_steps.append(step_i); encoded = False
                stay_us += raw_b / bw_use
            prem_us += raw_b / bw_use
        prem_us += t_dec_one
        dec_steps_out.append((t.name, tuple(dec_steps)))
        hom_ratios_out.append((t.name, round(float(hom_ok) / float(max(1, len(op_chain))), 3)))
    return ChainHomomorphicCost(round(stay_us, 4), round(prem_us, 4), round(max(0.0, prem_us - stay_us), 4), tuple(dec_steps_out), tuple(hom_ratios_out))


def evaluate_bilinear_pair(
    a_expr: CodecExpr, w_expr: CodecExpr, *, node_arch: str | NodeArch = M5_ULTRA_NODE,
    m: int = 8, n: int = 4096, k: int = 4096, trunc_stage: int | None = None,
    channel_energies: Sequence[float] | None = None, tensor_moments_a: TensorMoments | None = None,
    tensor_moments_w: TensorMoments | None = None, depth_L: int = 3, temperature: float = 0.7,
) -> BilinearPairSpec:
    node = resolve_target_node(node_arch)
    ta, tw = to_bilinear_terms(a_expr, total_width=k, channel_energies=channel_energies), to_bilinear_terms(w_expr, total_width=k, channel_energies=channel_energies)
    a_iv = [i for i, t in enumerate(ta.terms) if t.support_kind == "interval"]
    diag_only = len(a_iv) > 1 and len(a_iv) == sum(1 for t in tw.terms if t.support_kind == "interval")
    active_pairs, coupled_mse, tot_us, basis_all_cancel, best_op = [], 0.0, 0.0, True, HwOperand.BF16
    for i, at in enumerate(ta.terms):
        am = evaluate_operator_moments(OrthoWrap(at.ortho_bases[0], at.codec) if at.is_hadamard else at.codec, tensor_moments=tensor_moments_a)
        eps_a = am.variance_eps + am.bias_rms * am.bias_rms
        for j, wt in enumerate(tw.terms):
            if diag_only and at.support_kind == "interval" and wt.support_kind == "interval" and i != j: continue
            if trunc_stage is not None and (at.stage_idx + wt.stage_idx) > int(trunc_stage):
                coupled_mse += at.energy_frac * wt.energy_frac; continue
            active_pairs.append((i, j))
            w_ex = OrthoWrap(wt.ortho_bases[0], wt.codec) if wt.is_hadamard else wt.codec
            wm = evaluate_operator_moments(w_ex, tensor_moments=tensor_moments_w, partner_bases=at.ortho_bases or None)
            eps_w = wm.variance_eps + wm.bias_rms * wm.bias_rms
            pair_e = min(at.energy_frac, wt.energy_frac) if diag_only else at.energy_frac * wt.energy_frac
            rho = verify_antithetic_pair_correlation(wt.ortho_bases[0], at.ortho_bases) if (at.is_hadamard and wt.is_hadamard) else 0.0
            coupled_mse += pair_e * (eps_a + eps_w + eps_a * eps_w + 2.0 * rho * math.sqrt(max(0.0, eps_a * eps_w)))
            b_cancel = (at.ortho_bases == wt.ortho_bases) or (not at.is_hadamard and not wt.is_hadamard)
            basis_all_cancel = basis_all_cancel and b_cancel
            if (c_op := best_hw_operand_for_codec(w_ex, node)) in (HwOperand.FP4, HwOperand.I8, HwOperand.FP8): best_op = c_op
            tot_us += derive_local_linear_cost(node, codec_expr_structure(w_ex), m, n, max(1, min(at.width, wt.width) if diag_only else k), basis_hoisted=b_cancel).time_us
    t_temp = max(float(temperature), 0.05)
    return BilinearPairSpec(a_expr, w_expr, tuple(active_pairs), coupled_mse, round(10.0 * math.log10(1.0 / max(coupled_mse, 1e-30)), 2), (14.0 * coupled_mse) / (2.0 * t_temp * t_temp), round(tot_us, 3), round(effective_bpe(a_expr) + effective_bpe(w_expr), 3), best_op, basis_all_cancel)


def solve_blocksplit_waterfilling(
    channel_energies: Sequence[float], codec_pool: Sequence[CodecExpr], *, k_total: int, target_kl: float = 0.01,
    node_arch: str | NodeArch = M5_ULTRA_NODE, m: int = 8, n: int = 4096, align_k: int = 64,
    depth_L: int = 3, temperature: float = 0.7,
) -> tuple[BlockSplitSum, ...]:
    kt, ak = int(k_total), max(1, int(align_k))
    if kt < 2 * ak or (kt % ak) != 0 or len(channel_energies) != kt or not codec_pool: return ()
    node = resolve_target_node(node_arch)
    ranked_desc = sorted(range(kt), key=lambda i: float(channel_energies[i]), reverse=True)
    blk_e = [sum(float(channel_energies[ranked_desc[b * ak + j]]) for j in range(ak)) for b in range(kt // ak)]
    tot_e = max(sum(blk_e), 1e-18); blk_ef = [e / tot_e for e in blk_e]
    scored = [(c, *evaluate_codec_expr(c, m=m, n=n, k=ak, node_arch=node, basis_hoisted=True, depth_L=depth_L, temperature=temperature)) for c in codec_pool]
    pareto_pool: list[tuple[CodecExpr, float, float, float]] = []; best_kl = math.inf
    for c, bpe, _, kl_c, tus in sorted(scored, key=lambda x: (x[1], x[4], x[3])):
        if kl_c < best_kl - 1e-12: pareto_pool.append((c, bpe, kl_c, tus)); best_kl = kl_c
    if len(pareto_pool) < 2: return ()
    out_splits: list[BlockSplitSum] = []; seen_sig: set[tuple[tuple[int, str], ...]] = set(); perm_hi = tuple(ranked_desc)
    for lam_exp in (-2, -1, 0, 1, 2, 3, 4, 5):
        lam = 10.0 ** float(lam_exp); runs: list[tuple[int, int]] = []
        for ef in blk_ef:
            ci = min(range(len(pareto_pool)), key=lambda idx: pareto_pool[idx][1] + lam * ef * pareto_pool[idx][2])
            if runs and runs[-1][0] == ci: runs[-1] = (ci, runs[-1][1] + ak)
            else: runs.append((ci, ak))
        if len(runs) < 2 or (sig := tuple((w_r, pareto_pool[ci_r][0].label()) for ci_r, w_r in runs)) in seen_sig: continue
        seen_sig.add(sig)
        names = ("hi", "mid", "bulk") if len(runs) == 3 else (("hi", "bulk") if len(runs) == 2 else tuple(f"s{i}" for i in range(len(runs))))
        out_splits.append(BlockSplitSum(tuple(BlockStratum(names[ri], w_r, pareto_pool[ci_r][0]) for ri, (ci_r, w_r) in enumerate(runs)), perm_hi, kt))
    return tuple(out_splits)


@dataclass(frozen=True)
class CodecFrontierPoint:
    expr: CodecExpr; bpe: float; snr_db: float; kl: float; time_us: float; lyapunov_shift: float; bulk_bpe: float

def _convex_lower_hull_2d(pts: list[CodecFrontierPoint], x_attr: str) -> list[CodecFrontierPoint]:
    pareto, best_kl = [], math.inf
    for p in sorted(pts, key=lambda pt: (float(getattr(pt, x_attr)), pt.kl, pt.time_us, pt.bpe)):
        if p.kl < best_kl - 1e-12: pareto.append(p); best_kl = p.kl
    hull: list[CodecFrontierPoint] = []
    for p in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (b.kl - a.kl) * (float(getattr(p, x_attr)) - float(getattr(b, x_attr))) >= (p.kl - b.kl) * (float(getattr(b, x_attr)) - float(getattr(a, x_attr))): hull.pop()
            else: break
        hull.append(p)
    return hull


_BARE_DENSE_ATOM_KINDS: frozenset[AtomKind] = frozenset({
    AtomKind.BF16, AtomKind.FP32, AtomKind.INT8, AtomKind.FP8_E4M3,
    AtomKind.INT4, AtomKind.INT4_ASYM, AtomKind.FP4_E2M1,
})
FP16_EQUIV_KL: float = 1e-4


def is_bare_dense_codec(expr: CodecExpr) -> bool:
    """True iff ``expr`` is an uncomposed uniform dense 16/8/4-bit tensor representation."""
    cur: CodecExpr = expr.payload if isinstance(expr, WireCodecExpr) else expr
    core = unwrap_codec_transforms(cur).core
    if isinstance(core, CodecAtom):
        return core.kind in _BARE_DENSE_ATOM_KINDS
    if isinstance(core, BlockSplitSum):
        active = [s for s in core.strata if int(s.width) > 0]
        if not active:
            return True
        if len(active) == 1 or len({s.codec.label() for s in active}) == 1:
            return is_bare_dense_codec(active[0].codec)
        return False
    if isinstance(core, SparseOutlierSplit):
        return int(core.k_outliers) <= 0 and is_bare_dense_codec(core.bulk)
    if isinstance(core, KVCacheCodec):
        return is_bare_dense_codec(core.cold)
    return False


def select_roofline_pareto_optimal(
    pts: Sequence[CodecFrontierPoint], *, max_kl: float = FP16_EQUIV_KL,
    min_snr_db: float | None = None, max_bpe: float | None = None,
    latency_slack_frac: float = 0.02,
) -> CodecFrontierPoint:
    """Select the end-to-end latency roofline winner that Pareto-dominates in KL reduction for free."""
    if not pts:
        raise NoFeasiblePlanError("Empty codec frontier")
    feas = [
        p for p in pts
        if p.kl <= max_kl + 1e-12
        and (min_snr_db is None or p.snr_db >= min_snr_db)
        and (max_bpe is None or p.bpe <= max_bpe + 1e-9)
    ]
    if feas:
        t_min = min(p.time_us for p in feas)
        t_cap = t_min * (1.0 + max(0.0, float(latency_slack_frac))) + 1e-9
        return min((p for p in feas if p.time_us <= t_cap), key=lambda p: (p.kl, p.time_us, p.bpe))
    if max_bpe is not None and (fit := [p for p in pts if p.bpe <= max_bpe + 1e-9]):
        mk = min(p.kl for p in fit)
        near = [p for p in fit if p.kl <= max(mk * 1.25, mk + 5e-4)]
        t_min = min(p.time_us for p in near)
        t_cap = t_min * (1.0 + max(0.0, float(latency_slack_frac))) + 1e-9
        return min((p for p in near if p.time_us <= t_cap), key=lambda p: (p.kl, p.time_us, p.bpe))
    return min(pts, key=lambda p: (p.kl, p.time_us, p.bpe))


def solve_compositional_codec_dp(
    node_or_link: str | NodeArch | DirectedLink, *, channel_energies: Sequence[float] | None = None,
    tensor_moments: TensorMoments | None = None, partner_bases: Sequence[OrthoBasis] | None = None,
    depth_L: int = 3, depth_idx: int = 0, temperature: float = 0.7, m: int = 8, n: int = 4096, k: int = 4096,
    bw_gbs: float | None = None, basis_hoisted: bool | None = None, max_lyapunov_shift: float = 0.015,
    op_chain: Sequence[tuple[str, str]] | None = None, require_measured: bool = False,
    node: str | NodeArch | None = None,
) -> tuple[CodecFrontierPoint, ...]:
    if require_measured and (tensor_moments is None or not tensor_moments.is_measured):
        raise NoFeasiblePlanError("solve_compositional_codec_dp requires measured TensorMoments (is_measured=True)")
    is_link = isinstance(node_or_link, DirectedLink)
    arch, link_gbs, link_lat = (resolve_target_node(node) if node is not None else M5_ULTRA_NODE, float(node_or_link.rate_gbs), float(node_or_link.latency_us)) if isinstance(node_or_link, DirectedLink) else (resolve_target_node(node_or_link), 0.0, 0.0)
    nt, kt, eff_bh = max(1, int(n)), max(1, int(k)), ((not is_link) if basis_hoisted is None else bool(basis_hoisted))
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    rm = RoundingMode.RTN if is_link else RoundingMode.LDLQ_HESSIAN
    _w = (lambda ex: WireCodecExpr(ex, link_gbs=link_gbs, latency_us=link_lat, pipelined=True)) if is_link else (lambda ex: ex)
    has_norm_gauge = bool(tensor_moments is not None and tensor_moments.is_measured and tensor_moments.norm_dynamic_range > 1.001)
    norm_has_neg = bool(tensor_moments.norm_has_neg) if tensor_moments is not None else False
    log_cands: tuple[CodecExpr, ...] = (
        LogRangeCode(4, 64, norm_has_neg, 32.0), LogRangeCode(6, 64, norm_has_neg, 32.0),
        LogRangeCode(8, 0, norm_has_neg, 0.0), LogRangeCode(8, 64, norm_has_neg, 32.0),
        LogRangeCode(10, 0, norm_has_neg, 0.0), LogRangeCode(10, 64, norm_has_neg, 32.0),
        LogRangeCode(12, 0, norm_has_neg, 0.0),
    )
    norm_cands: tuple[CodecExpr, ...] = (LogRangeCode(8, 64, norm_has_neg, 32.0), LogRangeCode(8, 0, norm_has_neg, 0.0), LogRangeCode(6, 64, norm_has_neg, 32.0))
    _g_fold = (lambda ex: DiagonalGauge(ex, 1.0, True)) if not is_link else (lambda ex: ex)
    _g_unfold = (lambda ex, nc: DiagonalGauge(ex, 0.0, False, norm_codec=nc, fused_inline=True)) if not is_link else (lambda ex, nc: ex)
    fold_bad = bool(tensor_moments is not None and tensor_moments.is_measured and max(tensor_moments.fold_distortion_ratio_raw, tensor_moments.fold_distortion_ratio_rot) > 2.0)
    _g = (lambda ex: _g_unfold(ex, norm_cands[0])) if (has_norm_gauge and fold_bad) else _g_fold
    sfmt = ScaleFmt.BLK64_FP16 if is_link else ScaleFmt.PER_ROW_FP32
    lut4_i8, lut2_i8 = StreamLutCode(4, 1, 1, "int8", True, scale_fmt=sfmt), StreamLutCode(2, 1, 1, "int8", True, scale_fmt=sfmt)
    rvq2_4b, rvq2_2b = StreamLutCode(4, 1, 2, "int8", True, scale_fmt=sfmt), StreamLutCode(2, 1, 2, "int8", True, scale_fmt=sfmt)

    l0_atoms: list[CodecExpr] = [a.with_rounding(rm) if isinstance(a, CodecAtom) else a for a in (ATOM_INT4, ATOM_INT4_ASYM, ATOM_FP4_E2M1, lut4_i8, lut2_i8, ATOM_LUT4_16, rvq2_2b, ATOM_INT6, ATOM_INT8, ATOM_FP8_E4M3, ATOM_WIRE_BF16)]
    if not is_link and tensor_moments is not None and tensor_moments.is_measured and (tensor_moments.norm_log2_span_global > 0.0 or tensor_moments.norm_log2_span_blk64 > 0.0):
        l0_atoms.extend(log_cands)
    mr_atoms: list[MixedRadixPack] = []
    if not is_link and arch.supports_mma(HwOperand.I8):
        for qa, qw in ((1, 1), (3, 1), (3, 2), (7, 1), (7, 3)):
            for rsp in synthesize_radix_configs(q_a_max=qa, q_w_max=qw, hw_a_bits=8, hw_w_bits=8, k_windows=(16, 32, 64, 128), active_fraction=1.0):
                mr_ex = MixedRadixPack(ATOM_INT8, rsp.row_pack, rsp.col_pack, rsp.base_a, rsp.base_w, rsp.k_window, rsp.active_fraction, q_a_max=rsp.q_a_max, q_w_max=rsp.q_w_max)
                mr_atoms.append(mr_ex)
                l0_atoms.append(mr_ex)
    outliers = (ATOM_FP8_E4M3, ATOM_WIRE_BF16) if arch.supports_mma(HwOperand.FP8) else (ATOM_WIRE_BF16, ATOM_FP8_E4M3)
    hp_stratum: CodecExpr = _g_unfold(outliers[0].with_rounding(rm), norm_cands[0]) if has_norm_gauge else _g(outliers[0].with_rounding(rm))

    cands: list[CodecExpr] = []
    for lv in l0_atoms:
        if not is_bare_dense_codec(lv):
            cands.append(_w(lv))
            if not is_link:
                cands.append(_g_fold(lv))
                cands.append(_g_fold(OrthoWrap(basis, lv)))
                if has_norm_gauge:
                    for nc in norm_cands:
                        cands.append(_g_unfold(lv, nc))
                        cands.append(_g_unfold(OrthoWrap(basis, lv), nc))
            else:
                cands.append(_w(OrthoWrap(basis, lv)))
        if bulk_bpe_of(lv) < 12.0:
            for ko in (1, 2, 4):
                for oa in outliers:
                    cands.append(_w(_g(OrthoWrap(basis, SparseOutlierSplit(ko, 64, oa, lv)))))
                    if not is_link:
                        cands.append(_g(SparseOutlierSplit(ko, 64, oa, OrthoWrap(basis, lv))))
                        if has_norm_gauge:
                            cands.append(_g_unfold(SparseOutlierSplit(ko, 64, oa, lv), norm_cands[0]))
    cands.extend((_w(_g(OrthoWrap(basis, ResidualCode(ATOM_LUT4_16, lut2_i8, 0, nt, kt, not is_link)))), _w(_g(OrthoWrap(basis, rvq2_4b)))))
    cands.append(_w(_g(OrthoWrap(basis, ResidualCode(ATOM_INT4.with_rounding(rm), ATOM_INT4.with_rounding(rm), 0, nt, kt, not is_link)))))
    best_mr_by_mode: dict[tuple[int, int], MixedRadixPack] = {}
    if mr_atoms:
        for mrx in mr_atoms:
            mkey = (mrx.row_pack, mrx.col_pack)
            if mkey not in best_mr_by_mode or (mrx.digit_bits, -mrx.radix_spec.overflow_prob()) > (best_mr_by_mode[mkey].digit_bits, -best_mr_by_mode[mkey].radix_spec.overflow_prob()):
                best_mr_by_mode[mkey] = mrx
        for mrx in best_mr_by_mode.values():
            cands.append(_g(OrthoWrap(basis, ResidualCode(mrx, mrx, 0, nt, kt, True))))
    if not is_link and min(nt, kt) >= 128:
        for bc in (_g(OrthoWrap(basis, ATOM_INT4.with_rounding(rm))), _g(ATOM_FP4_E2M1.with_rounding(rm)), _g(OrthoWrap(basis, ATOM_LUT4_16))):
            cands.extend(ResidualCode(bc, ATOM_INT8, r, nt, kt, True) for r in (16, 32) if r * 4 < min(nt, kt))
        cands.extend((ResidualCode(_g(ATOM_FP4_E2M1.with_rounding(rm)), _g(ATOM_FP4_E2M1.with_rounding(rm)), 0, nt, kt, True), OrthoWrap(basis, ResidualCode(ATOM_INT8, ATOM_INT8, 0, nt, kt, True))))
    if not is_link and kt >= 256:
        comps = (_g(OrthoWrap(basis, ATOM_INT4.with_rounding(rm))), _g(ATOM_FP4_E2M1.with_rounding(rm)), _g(OrthoWrap(basis, ATOM_LUT4_16)))
        cands.extend(SubspaceSplitSum(r, kt, hp_stratum, comp) for r in (16, 32, 64) if r * 8 <= kt for comp in comps)
    if not is_link and kt >= 128 and (kt % 64) == 0:
        if channel_energies is not None and len(channel_energies) == kt:
            mr_wf = tuple(_g(OrthoWrap(basis, mrx)) for mrx in best_mr_by_mode.values()) if best_mr_by_mode else ()
            wf_pool: list[CodecExpr] = [hp_stratum, _g(OrthoWrap(basis, ATOM_INT8.with_rounding(rm))), _g(OrthoWrap(basis, ATOM_INT6.with_rounding(rm))), _g(OrthoWrap(basis, ATOM_INT4.with_rounding(rm))), _g(ATOM_FP4_E2M1.with_rounding(rm)), _g(OrthoWrap(basis, lut4_i8)), _g(OrthoWrap(basis, lut2_i8)), _g(OrthoWrap(basis, ATOM_LUT4_16)), *mr_wf]
            cands.extend(solve_blocksplit_waterfilling(list(channel_energies), wf_pool, k_total=kt, node_arch=arch, m=m, n=nt, align_k=64, depth_L=depth_L, temperature=temperature))
        elif require_measured:
            raise NoFeasiblePlanError(f"solve_compositional_codec_dp(require_measured=True) requires measured channel_energies of length {kt}")

    scored: list[CodecFrontierPoint] = []; seen_l: set[str] = set()
    for ex in cands:
        if is_bare_dense_codec(ex) or (lbl := ex.label()) in seen_l: continue
        seen_l.add(lbl)
        mom = evaluate_operator_moments(ex, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases)
        bpe, snr, kl, tus = evaluate_codec_expr(ex, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases, m=m, n=nt, k=kt, bw_gbs=bw_gbs, node_arch=arch, basis_hoisted=eff_bh, depth_L=depth_L, temperature=temperature)
        if op_chain:
            tus = round(tus + price_chain_homomorphic_flow(ex, op_chain, node_arch=arch, num_elems=max(64, m * nt), link_gbs=link_gbs, channel_energies=channel_energies, total_width=kt).stay_encoded_us, 3)
        scored.append(CodecFrontierPoint(ex, bpe, snr, kl, tus, mom.lyapunov_shift, round(bulk_bpe_of(ex), 3)))

    pool = [p for p in scored if p.lyapunov_shift <= max_lyapunov_shift] or scored
    merged: dict[str, CodecFrontierPoint] = {}
    for p in (*_convex_lower_hull_2d(pool, "bpe"), *_convex_lower_hull_2d(pool, "time_us")):
        key = p.expr.label()
        if key not in merged or (p.time_us, p.kl, p.bpe) < (merged[key].time_us, merged[key].kl, merged[key].bpe): merged[key] = p
    return tuple(sorted(merged.values(), key=lambda p: (p.bpe, p.time_us, p.kl)))


def solve_operand_tuple_dp(
    node_arch: str | NodeArch, *, m: int = 8, n: int = 4096, k: int = 4096, max_kl: float = 0.01,
    tensor_moments_a: TensorMoments | None = None, tensor_moments_w: TensorMoments | None = None,
    channel_energies: Sequence[float] | None = None, trunc_stage: int | None = None, depth_L: int = 3, temperature: float = 0.7,
) -> tuple[OperandTupleChoice, ...]:
    node = resolve_target_node(node_arch)
    fa = solve_compositional_codec_dp(node, tensor_moments=tensor_moments_a, m=m, n=k, k=k, depth_L=depth_L, temperature=temperature)
    fw = solve_compositional_codec_dp(node, channel_energies=channel_energies, tensor_moments=tensor_moments_w, m=m, n=n, k=k, depth_L=depth_L, temperature=temperature)
    raw = [OperandTupleChoice(pa.expr, pw.expr, bp.total_bpe, bp.coupled_snr_db, bp.coupled_kl, bp.total_us, bp.mma_operand, bp.basis_cancelled) for pa in fa for pw in fw if (bp := evaluate_bilinear_pair(pa.expr, pw.expr, node_arch=node, m=m, n=n, k=k, trunc_stage=trunc_stage, channel_energies=channel_energies, tensor_moments_a=tensor_moments_a, tensor_moments_w=tensor_moments_w, depth_L=depth_L, temperature=temperature)).coupled_kl <= max_kl + 1e-12]
    pareto: list[OperandTupleChoice] = []; best_kl = math.inf
    for ch in sorted(raw, key=lambda c: (c.total_us, c.coupled_kl, c.total_bpe)):
        if ch.coupled_kl < best_kl - 1e-12: pareto.append(ch); best_kl = ch.coupled_kl
    return tuple(pareto)


def synthesize_codec_frontier(
    node_or_link: str | NodeArch | DirectedLink, *, tensor_moments: TensorMoments | None = None,
    depth_L: int = 3, temperature: float = 0.7, m: int = 8, n: int = 4096, k: int = 4096,
    max_lyapunov_shift: float = 0.015, node: str | NodeArch | None = None,
) -> tuple[CodecFrontierPoint, ...]:
    return solve_compositional_codec_dp(node_or_link, tensor_moments=tensor_moments, depth_L=depth_L, temperature=temperature, m=m, n=n, k=k, max_lyapunov_shift=max_lyapunov_shift, node=node)


def select_wire_codec_expr(
    nbytes_bf16: int, link_gbs: float, latency_us: float = 1.5, *, node: str | NodeArch = "m5_max",
    max_kl: float = 0.01, pipelined: bool = True, tensor_moments: TensorMoments | None = None,
) -> WireCodecExpr:
    arch, n_elems = resolve_target_node(node), max(1, int(nbytes_bf16) // 2)
    i6_wire = WireCodecExpr(ATOM_INT6, float(link_gbs), float(latency_us), bool(pipelined))
    if n_elems < 64 or (n_elems % 64) != 0:
        return i6_wire
    wire_link = DirectedLink(0, 1, 1, max(0.1, float(link_gbs)), max(0.0, float(latency_us)))
    fr = synthesize_codec_frontier(wire_link, tensor_moments=tensor_moments, depth_L=1, m=1, n=n_elems, k=64, node=arch)
    online_ok = [pt for pt in fr if not codec_expr_structure(pt.expr).requires_aot and not is_bare_dense_codec(pt.expr)]
    scored_w: list[tuple[WireCodecExpr, float, float, float]] = []
    for pt in online_ok:
        wexpr = WireCodecExpr(pt.expr.payload if isinstance(pt.expr, WireCodecExpr) else pt.expr, float(link_gbs), float(latency_us), bool(pipelined))
        bpe, _, kl, t_us = evaluate_codec_expr(wexpr, tensor_moments=tensor_moments, m=1, n=n_elems, k=64, node_arch=arch, basis_hoisted=False, depth_L=1)
        scored_w.append((wexpr, t_us, kl, bpe))
    if not scored_w:
        return WireCodecExpr(OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6), float(link_gbs), float(latency_us), bool(pipelined))
    feas_w = [x for x in scored_w if x[2] <= max_kl + 1e-12]
    pool_w = feas_w or scored_w
    t_min = min(x[1] for x in pool_w)
    t_cap = t_min * 1.02 + 1e-9
    return min((x for x in pool_w if x[1] <= t_cap), key=lambda x: (x[2], x[1], x[3]))[0]


@dataclass(frozen=True)
class CodecSynthesisResult:
    expr: CodecExpr; bpe: float; snr_db: float; kl_weight: float; predicted_us: float; candidates_evaluated: int
    eff_tflops: float = 0.0; eff_bw_gbs: float = 0.0


def synthesize_codec_expr(
    channel_norms: Sequence[float] | None, *, m: int, n: int, k: int, max_kl: float = 0.008, min_snr_db: float = 30.0,
    max_bpe: float | None = None, depth_L: int = 3, depth_idx: int = 0, temperature: float = 0.7,
    max_lyapunov_shift: float = 0.015, bw_gbs: float | None = None, node_arch: str | NodeArch = M5_ULTRA_NODE, basis_hoisted: bool = True,
) -> CodecSynthesisResult:
    node, kt, nt = resolve_target_node(node_arch), int(k), int(n)
    energies = [float(v) ** 2 for v in channel_norms] if (channel_norms is not None and len(channel_norms) == kt) else None
    pts = solve_compositional_codec_dp(
        node, channel_energies=energies, depth_L=depth_L, depth_idx=depth_idx, temperature=temperature,
        m=m, n=nt, k=kt, bw_gbs=bw_gbs, basis_hoisted=basis_hoisted, max_lyapunov_shift=max_lyapunov_shift,
    )
    stable = [p for p in pts if p.lyapunov_shift <= max_lyapunov_shift] or list(pts)
    best = select_roofline_pareto_optimal(stable, max_kl=max_kl, min_snr_db=min_snr_db, max_bpe=max_bpe)
    bt = max(best.time_us, 1e-6)
    return CodecSynthesisResult(best.expr, best.bpe, best.snr_db, best.kl, best.time_us, len(pts), round(2.0 * float(m) * float(nt) * float(kt) / (bt * 1e6), 2), round(2.0 * (float(nt) * float(kt) + float(m) * float(kt) + float(m) * float(nt)) / (bt * 1e3), 1))

_TARGET_ALIASES: dict[str, str] = {"sm120": "sm120_rtx5090", "cuda_sm120": "sm120_rtx5090", "rtx_5090": "sm120_rtx5090", "m5": "m5_ultra", "metal": "m5_ultra", "as5": "as5_metal4"}

def resolve_target_node(target: str | NodeArch) -> NodeArch:
    if isinstance(target, NodeArch): return target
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
    if isinstance(expr, (CodecAtom, StreamLutCode, LogRangeCode)): return replace(expr, is_adjoint=not expr.is_adjoint)
    if isinstance(expr, MixedRadixPack): return replace(expr, inner=adjoint_codec_expr(expr.inner), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, DiagonalGauge): return replace(expr, inner=adjoint_codec_expr(expr.inner))
    if isinstance(expr, OrthoWrap):
        self_adj = expr.basis == IDENTITY_BASIS or expr.basis.is_hadamard or expr.basis.kind == OrthoKind.NONE
        return replace(expr, inner=adjoint_codec_expr(expr.inner), is_transposed=expr.is_transposed if self_adj else (not expr.is_transposed))
    if isinstance(expr, SparseOutlierSplit): return replace(expr, outlier=adjoint_codec_expr(expr.outlier), bulk=adjoint_codec_expr(expr.bulk))
    if isinstance(expr, BlockSplitSum): return replace(expr, strata=tuple(BlockStratum(s.name, s.width, adjoint_codec_expr(s.codec)) for s in expr.strata), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, SubspaceSplitSum): return replace(expr, subspace=adjoint_codec_expr(expr.subspace), complement=adjoint_codec_expr(expr.complement), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, ResidualCode): return replace(expr, base=adjoint_codec_expr(expr.base), residual=adjoint_codec_expr(expr.residual), n_total=expr.k_total, k_total=expr.n_total, is_adjoint=not expr.is_adjoint)
    if isinstance(expr, RecurrentCarryCodec): return replace(expr, base=adjoint_codec_expr(expr.base), carry=adjoint_codec_expr(expr.carry), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, KVCacheCodec): return replace(expr, hot=adjoint_codec_expr(expr.hot), cold=adjoint_codec_expr(expr.cold), is_adjoint=not expr.is_adjoint)
    if isinstance(expr, WireCodecExpr):
        adj_carry = replace(expr.carry_codec, base=adjoint_codec_expr(expr.carry_codec.base), carry=adjoint_codec_expr(expr.carry_codec.carry), is_adjoint=not expr.carry_codec.is_adjoint) if expr.carry_codec is not None else None
        return replace(expr, payload=adjoint_codec_expr(expr.payload), carry_codec=adj_carry, is_adjoint=not expr.is_adjoint)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def is_homomorphic_for_monoid(expr: CodecExpr, monoid_kind: str, *, block_scalar_gain: bool = True) -> bool:
    mk = str(monoid_kind).strip().lower()
    if mk not in _ALL_MONOIDS: return False
    rec = lambda sub: is_homomorphic_for_monoid(sub, mk, block_scalar_gain=block_scalar_gain)
    if isinstance(expr, WireCodecExpr): return rec(expr.payload)
    if isinstance(expr, CodecAtom): return True if mk in _OVERWRITE_MONOIDS else (expr.kind != AtomKind.RVQ_27B if mk in _NONLINEAR_MONOIDS else True)
    if isinstance(expr, StreamLutCode): return True if mk in _OVERWRITE_MONOIDS else ((expr.group_dim == 1 and expr.lattice_coset is None and expr.entropy_wrap is None) if mk in _NONLINEAR_MONOIDS else True)
    if isinstance(expr, LogRangeCode): return True if mk in _OVERWRITE_MONOIDS else (mk not in _NONLINEAR_MONOIDS)
    if isinstance(expr, MixedRadixPack): return True if mk in _OVERWRITE_MONOIDS else (False if mk in _NONLINEAR_MONOIDS else rec(expr.inner))
    if isinstance(expr, OrthoWrap):
        if expr.basis == IDENTITY_BASIS or expr.basis.kind in (OrthoKind.NONE, OrthoKind.PERM): return rec(expr.inner)
        if expr.basis.kind in (OrthoKind.RADEMACHER_FWHT, OrthoKind.PLAIN_FWHT, OrthoKind.ROTATION):
            return False if (mk in _NONLINEAR_MONOIDS or (mk in _AFFINE_SCAN_MONOIDS and not block_scalar_gain)) else rec(expr.inner)
        return rec(expr.inner) if mk in (_OVERWRITE_MONOIDS | {"c0_add", "c0_sum", "sum", "add"}) else False
    if isinstance(expr, DiagonalGauge):
        return False if ((mk in {"c1_welford", "welford"} and expr.alpha != 0.0) or mk in {"c0_prod", "prod", "mul"}) else rec(expr.inner)
    if isinstance(expr, SparseOutlierSplit): return False if mk in _NONLINEAR_MONOIDS else (rec(expr.outlier) and rec(expr.bulk))
    if isinstance(expr, BlockSplitSum): return all(rec(s.codec) for s in expr.strata if s.width > 0)
    if isinstance(expr, SubspaceSplitSum): return False if (mk in _NONLINEAR_MONOIDS or (mk in _AFFINE_SCAN_MONOIDS and not block_scalar_gain)) else (rec(expr.subspace) and rec(expr.complement))
    if isinstance(expr, ResidualCode): return False if (mk in _NONLINEAR_MONOIDS or (mk in _AFFINE_SCAN_MONOIDS and expr.rank_r > 0 and not block_scalar_gain)) else (rec(expr.base) and rec(expr.residual))
    if isinstance(expr, RecurrentCarryCodec): return False if mk in _NONLINEAR_MONOIDS else (rec(expr.base) and rec(expr.carry))
    if isinstance(expr, KVCacheCodec): return rec(expr.hot) and rec(expr.cold)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def is_ortho_invariant_op(op_name: str) -> bool: return str(op_name).strip().lower() in _ORTHO_INVARIANT_OPS
def can_absorb_ortho_into_weight(op_name: str) -> bool: return str(op_name).strip().lower() in _WEIGHT_ABSORBABLE_OPS

def lower_to_micro_ir(expr: CodecExpr, *, direction: str = "decode", skip_fwht: bool = False) -> Any:
    from .codec_micro_ir import lower_codec_expr
    return lower_codec_expr(expr, direction=direction, skip_fwht=skip_fwht)

__all__ = [
    "ALG_C0_COMM", "ATOM_FP32", "ATOM_FP4_E2M1", "ATOM_FP8_E4M3", "ATOM_INT4", "ATOM_INT4_ASYM", "ATOM_INT6",
    "ATOM_INT8", "ATOM_LUT4_16", "ATOM_RVQ_27B", "ATOM_WIRE_BF16", "ATOM_ZERO", "AtomId",
    "AtomKind", "BasisKind", "BilinearPairSpec", "BilinearTerm", "BilinearTermExpr",
    "BlockSplitSum", "BlockStratum",
    "CODEC_DESC_MAGIC", "ChainHomomorphicCost", "CodecAtom", "CodecDescriptor", "CodecExpr", "CodecFrontierPoint",
    "CodecSynthesisResult", "CollectiveEffect", "DYADIC_LUT2_I8", "DataDomain", "DiagonalGauge",
    "EffectSpec", "EquivalenceWitness", "FP16_EQUIV_KL", "HomomorphismClass", "IDENTITY_BASIS", "KVCacheCodec", "KVViewMode", "KVViewSpec",
    "KernelScope", "LogRangeCode", "LoweringCertificate", "LutKind", "MemScope", "MixedRadixPack", "NoFeasiblePlanError",
    "NumericalProvenance", "NumericsContract", "OperandTupleChoice", "OperatorMoments", "OrthoBasis", "OrthoKind",
    "OrthoWrap", "RAD_FWHT64_BASIS", "RadixSpec", "RecurrentCarryCodec", "ResidualCode",
    "RoundingMode", "ScaleFmt", "ShardSpec", "SparseDtype", "SparseOutlierSplit", "StreamLutCode",
    "SubspaceSplitSum", "TensorMoments", "UnwrappedCodecExpr",
    "WireCodecExpr", "WorkloadContract", "adjoint_codec_expr", "antithetic_fwht64_basis",
    "best_hw_operand_for_codec", "bulk_bpe_of", "can_absorb_ortho_into_weight",
    "codec_expr_structure", "codec_expr_to_wire_codec_name", "codec_roofline_factors", "descriptor_to_codec_expr",
    "effective_bpe", "effects_conflict", "evaluate_bilinear_pair", "evaluate_codec_expr", "evaluate_operator_moments",
    "infer_wire_codec_expr", "is_bare_dense_codec", "is_homomorphic_for_monoid", "is_ortho_invariant_op",
    "lower_expr_to_descriptor", "lower_to_micro_ir", "price_chain_homomorphic_flow",
    "project_wire_codec_expr", "recover_walsh_row64", "resolve_k_axis_block_split_strata", "resolve_target_node",
    "resolve_wire_codec_fields", "select_roofline_pareto_optimal", "select_wire_codec_expr", "solve_blocksplit_waterfilling",
    "solve_compositional_codec_dp", "solve_operand_tuple_dp", "synthesize_radix_configs",
    "synthesize_codec_expr", "synthesize_codec_frontier", "term_homomorphic_classes", "to_bilinear_terms",
    "unwrap_codec_transforms", "verify_antithetic_pair_correlation", "walsh_row_mask64",
]
