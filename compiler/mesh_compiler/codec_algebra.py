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
    numerics: NumericsContract = NumericsContract.APPROX_VARIANT; mandatory_features: tuple[str, ...] = (); allow_bf16_auto: bool = False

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
    INT4, INT6, INT8, FP4_E2M1, FP8_E4M3 = "int4", "int6", "int8", "fp4_e2m1", "fp8_e4m3"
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
        if self.bits_per_index not in (1, 2, 3, 4, 6) or self.group_dim not in (1, 2, 4, 8) or not (1 <= self.stages <= 4):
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
class DiagonalGauge(_MicroIRMixin):
    inner: CodecExpr; alpha: float = 0.5; folded_into_norm: bool = True
    def label(self) -> str: return f"{'DiagFold' if self.folded_into_norm else 'DiagScale'}({self.inner.label()})"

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
        if len(ws) <= 1:
            return math.inf
        return min(float(ws[i + 1]) / max(1.0, float(ws[i])) for i in range(len(ws) - 1))

    def check_carry_free(self, *, strict_dense: bool = False) -> tuple[bool, str, float]:
        ra, rw, ba, bw = int(self.row_pack), int(self.col_pack), int(self.base_a), int(self.base_w)
        qa, qw, kw = int(self.q_a_max), int(self.q_w_max), max(1, int(self.k_window))
        q_hw_a, q_hw_w = (1 << (int(self.hw_a_bits) - 1)) - 1, (1 << (int(self.hw_w_bits) - 1)) - 1
        max_a = qa * sum(ba ** u for u in range(ra)) if ra > 1 else qa
        max_w = qw * sum(bw ** v for v in range(rw)) if rw > 1 else qw
        if ra > 1 and max_a > q_hw_a:
            return (False, f"a_container_overflow({max_a}>{q_hw_a})", 1.0)
        if rw > 1 and max_w > q_hw_w:
            return (False, f"w_container_overflow({max_w}>{q_hw_w})", 1.0)
        ws = self.sorted_product_weights()
        if len(set(ws)) != len(ws):
            return (False, f"aliased_radix_weights({ws})", 1.0)
        acc_peak = kw * qa * qw * sum(ws)
        acc_lim = (1 << (int(self.acc_bits) - 1)) - 1
        if acc_peak > acc_lim:
            return (False, f"acc_overflow({acc_peak}>{acc_lim})", 1.0)
        min_r = self.min_radix_ratio()
        half_gap = 0.5 * min_r
        dense_peak = float(kw * qa * qw)
        if dense_peak < half_gap:
            return (True, "strict_carry_free", 0.0)
        if strict_dense:
            return (False, f"dense_carry_alias(peak={dense_peak}>={half_gap})", 1.0)
        var_win = max(1e-6, float(kw) * max(1e-3, float(self.active_fraction)) * float((qa * qw) ** 2))
        p_ov = min(1.0, 2.0 * math.exp(-(half_gap * half_gap) / (2.0 * var_win)))
        return (True, "bounded_window_carry_free", p_ov)


def synthesize_carry_free_radix_configs(
    *, q_a_max: int = 1, q_w_max: int = 1, hw_a_bits: int = 8, hw_w_bits: int = 8,
    acc_bits: int = 32, k_windows: Sequence[int] = (16, 32, 64), active_fraction: float = 0.5,
) -> tuple[RadixSpec, ...]:
    """Parametrically synthesize all non-aliased carry-free Kronecker packing configs."""
    out: list[RadixSpec] = []
    seen: set[tuple[int, int, int, int, int]] = set()
    for ra in (1, 2, 3):
        a_bases = (1,) if ra == 1 else (4, 8, 16)
        for rw in (1, 2, 3):
            if ra == 1 and rw == 1:
                continue
            for ba in a_bases:
                min_bw = max(4, (ba ** ra) if ra > 1 else 4)
                for bw in (4, 8, 16, 32, 64):
                    if bw < min_bw:
                        continue
                    for kw in k_windows:
                        sp = RadixSpec(ra, rw, ba, bw, q_a_max, q_w_max, int(kw), hw_a_bits, hw_w_bits, acc_bits, active_fraction)
                        ok, _, p_ov = sp.check_carry_free(strict_dense=False)
                        key = (ra, rw, ba, bw, int(kw))
                        if ok and p_ov < 0.05 and key not in seen:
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
        ok, reason, _ = self.radix_spec.check_carry_free(strict_dense=False)
        if not ok:
            raise ValueError(f"MixedRadixPack violates Carry-Free Kronecker Theorem ({reason}): {self}")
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
    CodecAtom | StreamLutCode | MixedRadixPack | DiagonalGauge | OrthoWrap | SparseOutlierSplit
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
    def lookup(self, *, rotated: bool, k_outliers: int) -> tuple[float, float]:
        peaks = self.rot_bulk_peak_to_rms2 if rotated else self.raw_bulk_peak_to_rms2
        efracs = self.rot_topk_energy_frac if rotated else self.raw_topk_energy_frac
        k = max(0, int(k_outliers))
        return (peaks[k], efracs[k]) if k <= 2 else ((0.5 * (peaks[2] + peaks[3]), 0.5 * (efracs[2] + efracs[3])) if k == 3 else (peaks[3], efracs[3]))

def effective_bpe(expr: CodecExpr) -> float:
    if isinstance(expr, CodecAtom): return expr.bpe
    if isinstance(expr, StreamLutCode): return expr.effective_rate_bpe
    if isinstance(expr, MixedRadixPack): return (float(expr.hw_w_bits) / float(expr.col_pack)) if expr.col_pack > 1 else effective_bpe(expr.inner)
    if isinstance(expr, (DiagonalGauge, OrthoWrap)): return effective_bpe(expr.inner)
    if isinstance(expr, WireCodecExpr): return effective_bpe(expr.payload)
    if isinstance(expr, SparseOutlierSplit): return effective_bpe(expr.bulk) + expr.effective_meta_bits_per_block / max(1, expr.block_size)
    if isinstance(expr, BlockSplitSum):
        tot = sum(s.width for s in expr.strata)
        return (sum(s.width * effective_bpe(s.codec) for s in expr.strata) / float(tot)) if tot > 0 else 0.0
    if isinstance(expr, SubspaceSplitSum):
        if expr.k_total <= 0: return 0.0
        f = min(1.0, float(expr.rank_r) / float(expr.k_total))
        return f * effective_bpe(expr.subspace) + (1.0 - f) * effective_bpe(expr.complement)
    if isinstance(expr, ResidualCode):
        b0, br = effective_bpe(expr.base), effective_bpe(expr.residual)
        return b0 + (float(expr.rank_r * (expr.n_total + expr.k_total)) / float(expr.n_total * expr.k_total)) * br if (expr.rank_r > 0 and expr.n_total > 0 and expr.k_total > 0) else b0 + br
    if isinstance(expr, RecurrentCarryCodec): return effective_bpe(expr.base) + effective_bpe(expr.carry)
    if isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        return (hf * effective_bpe(expr.hot) + (1.0 - hf) * effective_bpe(expr.cold)) * expr.effective_storage_factor
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def bulk_bpe_of(expr: CodecExpr) -> float:
    if isinstance(expr, CodecAtom): return expr.bpe
    if isinstance(expr, StreamLutCode): return expr.effective_rate_bpe
    if isinstance(expr, MixedRadixPack): return (float(expr.hw_w_bits) / float(expr.col_pack)) if expr.col_pack > 1 else bulk_bpe_of(expr.inner)
    if isinstance(expr, (DiagonalGauge, OrthoWrap)): return bulk_bpe_of(expr.inner)
    if isinstance(expr, WireCodecExpr): return bulk_bpe_of(expr.payload)
    if isinstance(expr, SparseOutlierSplit): return bulk_bpe_of(expr.bulk)
    if isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        return bulk_bpe_of(max(active, key=lambda s: s.width).codec) if active else 0.0
    if isinstance(expr, SubspaceSplitSum): return bulk_bpe_of(expr.complement)
    if isinstance(expr, (ResidualCode, RecurrentCarryCodec)): return bulk_bpe_of(expr.base)
    if isinstance(expr, KVCacheCodec): return bulk_bpe_of(expr.cold)
    raise TypeError(f"Unsupported CodecExpr: {type(expr)}")

def _leaf_moments(expr: CodecExpr, *, tensor_moments: TensorMoments | None = None, inside_basis: bool = False, inside_sparse_k: int = 0, partner_bases: Sequence[OrthoBasis] | None = None) -> tuple[float, float, float, float]:
    def _tm(rot: bool, sk: int) -> float:
        if tensor_moments is None: return 1.0
        pr2, et = tensor_moments.lookup(rotated=rot, k_outliers=sk)
        return max(0.15, (pr2 / 7.3) * (1.0 - et))
    if isinstance(expr, CodecAtom):
        if expr.kind in (AtomKind.ZERO, AtomKind.FP32, AtomKind.BF16):
            return (0.0, 0.0 if expr.kind == AtomKind.ZERO else (1e-14 if expr.kind == AtomKind.FP32 else 1e-5), 0.0, 0.0)
        eps, tm = 10.0 ** (-expr.snr_db / 10.0), _tm(inside_basis, inside_sparse_k)
        lv, lb = (0.48, 0.58) if expr.rounding == RoundingMode.LDLQ_HESSIAN else (1.0, 1.0)
        cb, cv, rho, ly0 = {
            AtomKind.FP4_E2M1: (0.48, 0.85, 0.45, 0.018), AtomKind.FP8_E4M3: (0.34, 0.85, 0.30, 0.006),
            AtomKind.LUT4_16: (0.09, 1.0, 0.10, 0.028 * math.sqrt(eps)), AtomKind.RVQ_27B: (0.12, 1.0, 0.12, 0.035 * math.sqrt(eps)),
        }.get(expr.kind, (0.14, 1.0, 0.15, 0.04 * math.sqrt(eps)))
        return (math.sqrt(eps * tm) * cb * lb, eps * cv * lv * tm, rho, ly0 * lb * math.sqrt(tm))
    if isinstance(expr, StreamLutCode):
        eps, tm = 10.0 ** (-expr.estimated_snr_db / 10.0), _tm(inside_basis, inside_sparse_k)
        return (math.sqrt(eps * tm) * 0.10, eps * tm, 0.10, 0.03 * math.sqrt(eps * tm))
    if isinstance(expr, MixedRadixPack):
        _, _, p_ov = expr.radix_spec.check_carry_free(strict_dense=False)
        digit_snr = max(6.0, 6.02 * expr.digit_bits - 1.5)
        eps = min(1.0, (10.0 ** (-digit_snr / 10.0)) + 0.5 * p_ov) * _tm(inside_basis, inside_sparse_k)
        return (math.sqrt(eps) * 0.14, eps, 0.12, 0.035 * math.sqrt(eps))
    if isinstance(expr, DiagonalGauge):
        b, e, r, l = _leaf_moments(expr.inner, tensor_moments=tensor_moments, inside_basis=inside_basis, inside_sparse_k=inside_sparse_k, partner_bases=partner_bases)
        g_fac = max(0.55, 1.0 - 0.55 * min(1.0, abs(float(expr.alpha))))
        return (b * g_fac, e * (g_fac ** 1.15), r * (0.75 + 0.25 * g_fac), l * g_fac)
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
    if isinstance(expr, (CodecAtom, StreamLutCode)): return (1.0, 1.0, 0)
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
    if isinstance(expr, (CodecAtom, StreamLutCode)): return expr.codec_structure()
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
        t_us = t_in if expr.folded_into_norm else (t_in + node.launch_alpha_us + (float(m) * float(k) * 4.0 / (eff_bw * 1e9)) * 1e6)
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
    return (round(mom.bpe, 3), round(mom.snr_db, 2), kl_val, round(t_us, 3))


# 5. CodecExpr <-> CodecDescriptor Factorized Lowering & Wire Projection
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
_ATOM_DEFAULT_LUT: dict[AtomId, LutKind] = {AtomId.LUT4_16: LutKind.LUT16_F32, AtomId.FP4_E2M1: LutKind.NVFP4_GSCALE, AtomId.STREAM_LUT_I8: LutKind.LUT_I8_SRAM}
_WIRE_NAME_TABLE: dict[AtomKind, tuple[str, str]] = {
    AtomKind.BF16: ("bf16", "bf16"), AtomKind.FP32: ("fp32", "fp32"), AtomKind.ZERO: ("zero", "zero"),
    AtomKind.FP4_E2M1: ("nvfp4_pk", "nvfp4_pk"), AtomKind.FP8_E4M3: ("fp8", "fp8"),
    AtomKind.INT8: ("int8", "had8"), AtomKind.INT6: ("int6", "had6_pk"), AtomKind.INT4: ("int4", "had4"), AtomKind.LUT4_16: ("lut4", "had_lut4"),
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
    elif "int4" in key or "had4" in key or key == "i4": core = ATOM_INT4
    elif "int6" in key or "had6" in key or key == "i6": core = ATOM_INT6
    elif "int8" in key or "had8" in key or "raw_u8" in key or key == "i8": core = ATOM_INT8
    elif bits_per_elem > 0.0: core = ATOM_INT4 if bits_per_elem <= 4.5 else (ATOM_INT6 if bits_per_elem <= 6.5 else (ATOM_INT8 if bits_per_elem <= 8.5 else (ATOM_WIRE_BF16 if bits_per_elem <= 16.0 else ATOM_FP32)))
    else: core = ATOM_WIRE_BF16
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
def _lut_i8_pair() -> tuple[StreamLutCode, StreamLutCode]:
    return (
        StreamLutCode(bits_per_index=4, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.PER_ROW_FP32),
        StreamLutCode(bits_per_index=2, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.PER_ROW_FP32),
    )

@dataclass(frozen=True)
class BilinearTerm:
    """Single canonical term in a Direct-Sum / Kronecker-Radix Bilinear Term decomposition."""
    name: str; support_kind: str; width: int; total_width: int; codec: CodecExpr
    ortho_bases: tuple[OrthoBasis, ...] = (); gauge_alpha: float = 0.0; gauge_folded: bool = True
    radix_spec: RadixSpec | None = None; stage_idx: int = 0; k_outliers: int = 0; rank_r: int = 0
    energy_frac: float = 1.0
    @property
    def width_frac(self) -> float: return float(self.width) / float(max(1, self.total_width))
    @property
    def is_hadamard(self) -> bool: return any(b.is_hadamard for b in self.ortho_bases)


@dataclass(frozen=True)
class BilinearTermExpr:
    """Canonical direct sum of typed bilinear terms subsuming BlockSplit, Sparse, Residual, RVQ, Ozaki & MixedRadix."""
    source: CodecExpr; terms: tuple[BilinearTerm, ...]; total_width: int = 4096
    @property
    def is_multi_stratum(self) -> bool: return sum(1 for t in self.terms if t.support_kind == "interval") > 1


@dataclass(frozen=True)
class BilinearPairSpec:
    """Coupled 2-operand contraction (A_expr @ W_expr^T) with optional Ozaki upper-triangular plane truncation."""
    a_expr: CodecExpr; w_expr: CodecExpr; active_pairs: tuple[tuple[int, int], ...]
    coupled_mse: float; coupled_snr_db: float; coupled_kl: float; total_us: float
    total_bpe: float; mma_operand: HwOperand; basis_cancelled: bool


@dataclass(frozen=True)
class ChainHomomorphicCost:
    """Per-stratum cost of staying homomorphically encoded vs prematurely decoding across a multi-op chain."""
    stay_encoded_us: float; premature_decode_us: float; premature_decode_penalty_us: float
    stratum_decode_steps: tuple[tuple[str, tuple[int, ...]], ...]
    stratum_homomorphic_ratios: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class OperandTupleChoice:
    act_codec: CodecExpr; weight_codec: CodecExpr; total_bpe: float; coupled_snr_db: float
    coupled_kl: float; total_us: float; mma_operand: HwOperand; basis_cancelled: bool


def to_bilinear_terms(
    expr: CodecExpr, *, total_width: int = 4096, channel_energies: Sequence[float] | None = None,
) -> BilinearTermExpr:
    """Mechanically flatten any recursive ``CodecExpr`` into canonical ``BilinearTerm`` direct-sum normal form."""
    tw = max(1, int(total_width))
    ordered_e = [float(x) for x in channel_energies] if channel_energies else None
    tot_e = max(sum(ordered_e), 1e-18) if ordered_e else 1.0
    out: list[BilinearTerm] = []

    def _emit(
        sub: CodecExpr, *, name: str, sup: str, w: int, e_off: int, e_frac: float,
        bases: tuple[OrthoBasis, ...], ga: float, gf: bool, stage: int,
    ) -> None:
        if isinstance(sub, WireCodecExpr):
            _emit(sub.payload, name=name, sup=sup, w=w, e_off=e_off, e_frac=e_frac, bases=bases, ga=ga, gf=gf, stage=stage)
            return
        unw = unwrap_codec_transforms(sub)
        nb = bases + unw.ortho_bases
        nga = unw.gauges[-1].alpha if unw.gauges else ga
        ngf = all(g.folded_into_norm for g in unw.gauges) if unw.gauges else gf
        core = unw.core
        if isinstance(core, BlockSplitSum):
            active = [s for s in core.strata if int(s.width) > 0]
            if not active:
                return
            sw_sum = max(1, sum(int(s.width) for s in active))
            perm_e = ([ordered_e[i] for i in core.perm_indices] if (ordered_e and len(core.perm_indices) == len(ordered_e)) else ordered_e)
            cur_e = e_off
            for s in active:
                sw = int(s.width) if sw_sum == w else max(1, int(round(w * float(s.width) / float(sw_sum))))
                ef = (sum(perm_e[cur_e : cur_e + sw]) / tot_e) if (perm_e is not None and cur_e + sw <= len(perm_e)) else (e_frac * float(sw) / float(max(1, w)))
                _emit(s.codec, name=f"{name}:{s.name}" if name else s.name, sup="interval", w=sw, e_off=cur_e, e_frac=ef, bases=nb, ga=nga, gf=ngf, stage=stage)
                cur_e += sw
            return
        if isinstance(core, SparseOutlierSplit):
            k_o = max(0, int(core.k_outliers))
            in_rot = any(b.is_hadamard or b.kind == OrthoKind.ROTATION for b in nb)
            et = (0.0, 0.11, 0.19, 0.25, 0.30)[min(k_o, 4)] if in_rot else (0.0, 0.42, 0.68, 0.80, 0.88)[min(k_o, 4)]
            out.append(BilinearTerm(f"{name}:sp{k_o}" if name else f"sp{k_o}", "topk_mask", w, tw, core.outlier, nb, nga, ngf, None, stage, k_o, 0, e_frac * et))
            _emit(core.bulk, name=f"{name}:bulk" if name else "bulk", sup=sup, w=w, e_off=e_off, e_frac=e_frac * (1.0 - et), bases=nb, ga=nga, gf=ngf, stage=stage)
            return
        if isinstance(core, ResidualCode):
            _emit(core.base, name=f"{name}:s{stage}" if name else f"s{stage}", sup=sup, w=w, e_off=e_off, e_frac=e_frac, bases=nb, ga=nga, gf=ngf, stage=stage)
            sup_r = "low_rank" if int(core.rank_r) > 0 else "full_plane"
            bb_m, eb_m, _, _ = _leaf_moments(core.base, inside_basis=any(b.is_hadamard for b in nb))
            res_ef = min(0.25, max(1e-7, eb_m + bb_m * bb_m))
            out.append(BilinearTerm(f"{name}:res{stage+1}" if name else f"res{stage+1}", sup_r, w, tw, core.residual, nb, nga, ngf, None, stage + 1, 0, int(core.rank_r), e_frac * res_ef))
            return
        if isinstance(core, SubspaceSplitSum):
            f = min(1.0, float(core.rank_r) / max(1.0, float(core.k_total or w)))
            out.append(BilinearTerm(f"{name}:sub" if name else "sub", "low_rank", w, tw, core.subspace, nb, nga, ngf, None, stage, 0, int(core.rank_r), e_frac * f))
            _emit(core.complement, name=f"{name}:comp" if name else "comp", sup=sup, w=w, e_off=e_off, e_frac=e_frac * (1.0 - f), bases=nb, ga=nga, gf=ngf, stage=stage)
            return
        if isinstance(core, StreamLutCode) and int(core.stages) > 1:
            for st_i in range(int(core.stages)):
                st_leaf = replace(core, stages=1)
                out.append(BilinearTerm(f"{name}:rvq{st_i}" if name else f"rvq{st_i}", "full_plane", w, tw, st_leaf, nb, nga, ngf, None, stage + st_i, 0, 0, e_frac * (0.05 ** st_i)))
            return
        if isinstance(core, MixedRadixPack):
            out.append(BilinearTerm(name or "mr", sup, w, tw, core, nb, nga, ngf, core.radix_spec, stage, 0, 0, e_frac))
            return
        if isinstance(core, RecurrentCarryCodec):
            _emit(core.base, name=f"{name}:base" if name else "base", sup=sup, w=w, e_off=e_off, e_frac=e_frac, bases=nb, ga=nga, gf=ngf, stage=stage)
            out.append(BilinearTerm(f"{name}:carry" if name else "carry", "full_plane", w, tw, core.carry, nb, nga, ngf, None, stage + 1, 0, 0, e_frac * 0.01))
            return
        if isinstance(core, KVCacheCodec):
            hf = core.hot_fraction
            _emit(core.hot, name=f"{name}:hot" if name else "hot", sup="seq_window", w=max(1, int(round(w * hf))), e_off=e_off, e_frac=e_frac * hf, bases=nb, ga=nga, gf=ngf, stage=stage)
            _emit(core.cold, name=f"{name}:cold" if name else "cold", sup="seq_window", w=max(1, w - max(1, int(round(w * hf)))), e_off=e_off, e_frac=e_frac * (1.0 - hf), bases=nb, ga=nga, gf=ngf, stage=stage)
            return
        out.append(BilinearTerm(name or "main", sup, w, tw, core, nb, nga, ngf, None, stage, 0, 0, e_frac))

    _emit(expr, name="", sup="interval", w=tw, e_off=0, e_frac=1.0, bases=(), ga=0.0, gf=True, stage=0)
    return BilinearTermExpr(expr, tuple(out), tw)


def term_homomorphic_classes(
    expr: CodecExpr, monoid_kind: str, *, block_scalar_gain: bool = True, total_width: int = 4096,
) -> tuple[tuple[BilinearTerm, HomomorphismClass], ...]:
    """Per-term homomorphic closure (never lets one non-homomorphic stratum erase closure of bulk strata)."""
    mk = str(monoid_kind).strip().lower()
    bt = to_bilinear_terms(expr, total_width=total_width)
    res: list[tuple[BilinearTerm, HomomorphismClass]] = []
    for t in bt.terms:
        if mk not in _ALL_MONOIDS:
            res.append((t, HomomorphismClass.DECODE_ONLY)); continue
        if mk in _OVERWRITE_MONOIDS:
            res.append((t, HomomorphismClass.EXACT)); continue
        has_rot = any(b.is_hadamard or b.kind == OrthoKind.ROTATION for b in t.ortho_bases)
        if mk in _NONLINEAR_MONOIDS:
            if has_rot or t.radix_spec is not None or t.support_kind in ("topk_mask", "low_rank") or (isinstance(t.codec, CodecAtom) and t.codec.kind == AtomKind.RVQ_27B) or (isinstance(t.codec, StreamLutCode) and (t.codec.group_dim > 1 or t.codec.lattice_coset or t.codec.entropy_wrap)):
                res.append((t, HomomorphismClass.DECODE_ONLY))
            else:
                res.append((t, HomomorphismClass.EXACT))
            continue
        if mk in _AFFINE_SCAN_MONOIDS and (has_rot or t.rank_r > 0) and not block_scalar_gain:
            res.append((t, HomomorphismClass.DECODE_ONLY)); continue
        if mk in {"c1_welford", "welford"} and t.gauge_alpha != 0.0 and not t.gauge_folded:
            res.append((t, HomomorphismClass.DECODE_ONLY)); continue
        res.append((t, HomomorphismClass.FRAME_EQUIVARIANT if has_rot else HomomorphismClass.EXACT))
    return tuple(res)


def price_chain_homomorphic_flow(
    expr: CodecExpr,
    op_chain: Sequence[tuple[str, str]],
    *,
    node_arch: str | NodeArch = M5_ULTRA_NODE,
    num_elems: int = 256 * 4096,
    link_gbs: float = 0.0,
    channel_energies: Sequence[float] | None = None,
    total_width: int = 4096,
) -> ChainHomomorphicCost:
    """Price exact per-stratum encode/decode + premature-decode penalty across a chain of ops ``(op_kind, monoid_kind)``."""
    node = resolve_target_node(node_arch)
    bt = to_bilinear_terms(expr, total_width=total_width, channel_energies=channel_energies)
    dram_b_us = max(1e-6, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency) * 1e3)
    link_b_us = max(1e-6, float(link_gbs) * 1e3) if link_gbs > 0.0 else 0.0
    n_el = max(1, int(num_elems))

    stay_us, prem_us = 0.0, 0.0
    dec_steps_out: list[tuple[str, tuple[int, ...]]] = []
    hom_ratios_out: list[tuple[str, float]] = []

    for t in bt.terms:
        el_t = float(n_el) * t.width_frac
        st = codec_expr_structure(t.codec)
        if t.is_hadamard:
            st = replace(st, basis_ops_per_elem=18.0)
        enc_g, dec_g = derive_codec_bw(node, st, basis_hoisted=False)
        enc_b_us = max(1e-6, enc_g * 1e3)
        dec_b_us = max(1e-6, dec_g * 1e3)
        bpe_t = effective_bpe(t.codec)
        coded_bytes = el_t * (bpe_t / 8.0)
        raw_bytes = el_t * 2.0
        t_dec_one = 0.0 if bpe_t >= 16.0 and not t.is_hadamard else (raw_bytes / dec_b_us)
        t_enc_one = 0.0 if bpe_t >= 16.0 and not t.is_hadamard else (raw_bytes / enc_b_us)

        encoded = True
        dec_steps: list[int] = []
        hom_ok = 0
        for step_i, (op_k, mk) in enumerate(op_chain):
            op_l, mk_l = op_k.strip().lower(), mk.strip().lower()
            is_comm = op_l in ("transfer", "allreduce", "reducescatter", "allgather", "broadcast", "p2p")
            is_nonlin = op_l in ("silu", "gelu", "relu", "tanh", "sigmoid", "softcap", "swiglu", "geglu") or mk_l in _NONLINEAR_MONOIDS
            is_lin = op_l in _WEIGHT_ABSORBABLE_OPS or op_l in _ORTHO_INVARIANT_OPS
            if is_nonlin:
                cls = HomomorphismClass.DECODE_ONLY if (t.is_hadamard or bpe_t < 16.0 or t.radix_spec is not None) else HomomorphismClass.EXACT
            elif is_lin:
                cls = HomomorphismClass.FRAME_EQUIVARIANT if t.is_hadamard else HomomorphismClass.EXACT
            else:
                cls = term_homomorphic_classes(t.codec if not t.is_hadamard else OrthoWrap(t.ortho_bases[0], t.codec), mk_l or "c0_sum")[0][1]

            if cls != HomomorphismClass.DECODE_ONLY:
                hom_ok += 1
                if not encoded:
                    # Stay decoded if already decoded; no need to re-encode unless a comm/compute op saves more
                    if is_comm and link_b_us > 0.0 and (t_enc_one + coded_bytes / link_b_us) < (raw_bytes / link_b_us):
                        stay_us += t_enc_one; encoded = True
                stay_us += (coded_bytes / link_b_us) if (is_comm and link_b_us > 0.0 and encoded) else ((raw_bytes / link_b_us) if (is_comm and link_b_us > 0.0) else ((coded_bytes if encoded else raw_bytes) / dram_b_us))
            else:
                if encoded:
                    stay_us += t_dec_one
                    dec_steps.append(step_i)
                    encoded = False
                stay_us += (raw_bytes / link_b_us) if (is_comm and link_b_us > 0.0) else (raw_bytes / dram_b_us)

            # Premature-decode baseline: decoded before step 0, pays uncompressed raw_bytes at every op!
            prem_us += (raw_bytes / link_b_us) if (is_comm and link_b_us > 0.0) else (raw_bytes / dram_b_us)
        prem_us += t_dec_one
        dec_steps_out.append((t.name, tuple(dec_steps)))
        hom_ratios_out.append((t.name, round(float(hom_ok) / float(max(1, len(op_chain))), 3)))

    return ChainHomomorphicCost(
        round(stay_us, 4), round(prem_us, 4), round(max(0.0, prem_us - stay_us), 4),
        tuple(dec_steps_out), tuple(hom_ratios_out),
    )


def evaluate_bilinear_pair(
    a_expr: CodecExpr,
    w_expr: CodecExpr,
    *,
    node_arch: str | NodeArch = M5_ULTRA_NODE,
    m: int = 8,
    n: int = 4096,
    k: int = 4096,
    trunc_stage: int | None = None,
    channel_energies: Sequence[float] | None = None,
    tensor_moments_a: TensorMoments | None = None,
    tensor_moments_w: TensorMoments | None = None,
    depth_L: int = 3,
    temperature: float = 0.7,
) -> BilinearPairSpec:
    """Exact coupled 2-operand distortion + Ozaki upper-triangular plane truncation + Parseval cancellation."""
    node = resolve_target_node(node_arch)
    ta = to_bilinear_terms(a_expr, total_width=k, channel_energies=channel_energies)
    tw = to_bilinear_terms(w_expr, total_width=k, channel_energies=channel_energies)

    a_intervals = [i for i, t in enumerate(ta.terms) if t.support_kind == "interval"]
    w_intervals = [j for j, t in enumerate(tw.terms) if t.support_kind == "interval"]
    diag_only = len(a_intervals) > 1 and len(a_intervals) == len(w_intervals)

    active_pairs: list[tuple[int, int]] = []
    coupled_mse, tot_us, basis_all_cancel = 0.0, 0.0, True
    best_op = HwOperand.BF16

    for i, at in enumerate(ta.terms):
        am = evaluate_operator_moments(at.codec if not at.is_hadamard else OrthoWrap(at.ortho_bases[0], at.codec), tensor_moments=tensor_moments_a)
        eps_a = am.variance_eps + am.bias_rms * am.bias_rms
        for j, wt in enumerate(tw.terms):
            if diag_only and at.support_kind == "interval" and wt.support_kind == "interval" and i != j:
                continue
            if trunc_stage is not None and (at.stage_idx + wt.stage_idx) > int(trunc_stage):
                coupled_mse += at.energy_frac * wt.energy_frac
                continue
            active_pairs.append((i, j))
            w_ex = wt.codec if not wt.is_hadamard else OrthoWrap(wt.ortho_bases[0], wt.codec)
            wm = evaluate_operator_moments(w_ex, tensor_moments=tensor_moments_w, partner_bases=at.ortho_bases or None)
            eps_w = wm.variance_eps + wm.bias_rms * wm.bias_rms
            pair_e = at.energy_frac * wt.energy_frac if not diag_only else min(at.energy_frac, wt.energy_frac)
            rho = verify_antithetic_pair_correlation(wt.ortho_bases[0], at.ortho_bases) if (at.is_hadamard and wt.is_hadamard) else 0.0
            coupled_mse += pair_e * (eps_a + eps_w + eps_a * eps_w + 2.0 * rho * math.sqrt(max(0.0, eps_a * eps_w)))
            b_cancel = (at.ortho_bases == wt.ortho_bases) or (not at.is_hadamard and not wt.is_hadamard)
            basis_all_cancel = basis_all_cancel and b_cancel
            k_pair = min(at.width, wt.width) if diag_only else k
            st_w = codec_expr_structure(w_ex)
            c_op = best_hw_operand_for_codec(w_ex, node)
            if c_op in (HwOperand.FP4, HwOperand.I8, HwOperand.FP8):
                best_op = c_op
            tot_us += derive_local_linear_cost(node, st_w, m, n, max(1, k_pair), basis_hoisted=b_cancel).time_us

    snr_db = round(10.0 * math.log10(1.0 / max(coupled_mse, 1e-30)), 2)
    t_temp = max(float(temperature), 0.05)
    kl = (14.0 * coupled_mse) / (2.0 * t_temp * t_temp)
    tot_bpe = round(effective_bpe(a_expr) + effective_bpe(w_expr), 3)
    return BilinearPairSpec(a_expr, w_expr, tuple(active_pairs), coupled_mse, snr_db, kl, round(tot_us, 3), tot_bpe, best_op, basis_all_cancel)


def solve_blocksplit_waterfilling(
    channel_energies: Sequence[float],
    codec_pool: Sequence[CodecExpr],
    *,
    k_total: int,
    target_kl: float = 0.01,
    node_arch: str | NodeArch = M5_ULTRA_NODE,
    m: int = 8,
    n: int = 4096,
    align_k: int = 64,
    max_strata: int = 3,
    depth_L: int = 3,
    temperature: float = 0.7,
) -> tuple[BlockSplitSum, ...]:
    """Lagrangian Reverse Water-Filling over channel energy blocks + HW-aligned stratum merge."""
    kt, ak = int(k_total), max(1, int(align_k))
    if kt < 2 * ak or (kt % ak) != 0 or len(channel_energies) != kt or not codec_pool:
        return ()
    node = resolve_target_node(node_arch)
    ranked_desc = sorted(range(kt), key=lambda i: float(channel_energies[i]), reverse=True)
    n_blks = kt // ak
    blk_e = [sum(float(channel_energies[ranked_desc[b * ak + j]]) for j in range(ak)) for b in range(n_blks)]
    tot_e = max(sum(blk_e), 1e-18)
    blk_ef = [e / tot_e for e in blk_e]

    # Pre-score each codec in pool on (bpe, kl, time_per_blk)
    scored: list[tuple[CodecExpr, float, float, float]] = []
    for c in codec_pool:
        bpe, _, kl_c, tus = evaluate_codec_expr(c, m=m, n=n, k=ak, node_arch=node, basis_hoisted=True, depth_L=depth_L, temperature=temperature)
        scored.append((c, bpe, kl_c, tus))
    # Sort pool by ascending bpe, keeping KL-monotone Pareto frontier
    pareto_pool: list[tuple[CodecExpr, float, float, float]] = []
    best_kl = math.inf
    for item in sorted(scored, key=lambda x: (x[1], x[3], x[2])):
        if item[2] < best_kl - 1e-12:
            pareto_pool.append(item); best_kl = item[2]
    if len(pareto_pool) < 2:
        return ()

    # Sweep Lagrangian shadow prices lambda to trace the exact multi-stratum Pareto curve!
    out_splits: list[BlockSplitSum] = []
    seen_sig: set[tuple[tuple[int, str], ...]] = set()
    # Order ascending by energy for canonical perm_indices (matching existing convention: bulk low -> hi high, or hi -> bulk)
    perm_hi_first = tuple(ranked_desc)
    for lam_exp in (-2, -1, 0, 1, 2, 3, 4, 5):
        lam = 10.0 ** float(lam_exp)
        assign: list[int] = []
        for ef in blk_ef:
            best_i = min(range(len(pareto_pool)), key=lambda ci: pareto_pool[ci][1] + lam * ef * pareto_pool[ci][2])
            assign.append(best_i)
        # Merge contiguous runs of identical codec index
        runs: list[tuple[int, int]] = []
        for ci in assign:
            if runs and runs[-1][0] == ci:
                runs[-1] = (ci, runs[-1][1] + ak)
            else:
                runs.append((ci, ak))
        # Collapse smallest runs if > max_strata
        while len(runs) > max_strata:
            idx_m = min(range(len(runs)), key=lambda ri: runs[ri][1])
            ci_m, w_m = runs.pop(idx_m)
            nbr = idx_m - 1 if idx_m > 0 else 0
            runs[nbr] = (max(runs[nbr][0], ci_m), runs[nbr][1] + w_m)
        if len(runs) < 2:
            continue
        sig = tuple((w_r, pareto_pool[ci_r][0].label()) for ci_r, w_r in runs)
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        names = ("hi", "mid", "bulk") if len(runs) == 3 else (("hi", "bulk") if len(runs) == 2 else tuple(f"s{i}" for i in range(len(runs))))
        strata = tuple(BlockStratum(names[ri], w_r, pareto_pool[ci_r][0]) for ri, (ci_r, w_r) in enumerate(runs))
        out_splits.append(BlockSplitSum(strata, perm_hi_first, kt))
    return tuple(out_splits)


@dataclass(frozen=True)
class CodecFrontierPoint:
    expr: CodecExpr; bpe: float; snr_db: float; kl: float; time_us: float; lyapunov_shift: float; bulk_bpe: float
    is_high_prec_fallback: bool = False; infeasibility_certificate: str = ""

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


def solve_compositional_codec_dp(
    node_or_link: str | NodeArch | DirectedLink,
    *,
    channel_energies: Sequence[float] | None = None,
    tensor_moments: TensorMoments | None = None,
    partner_bases: Sequence[OrthoBasis] | None = None,
    max_bulk_bpe: float = 4.5,
    allow_high_prec_fallback: bool = False,
    allow_ldlq: bool = False,
    allow_lut_atoms: bool = True,
    allow_diagonal_gauge: bool = False,
    allow_residual_code: bool = True,
    allow_subspace_split: bool = True,
    allow_mixed_radix: bool = True,
    depth_L: int = 3,
    depth_idx: int = 0,
    temperature: float = 0.7,
    m: int = 8,
    n: int = 4096,
    k: int = 4096,
    bw_gbs: float | None = None,
    basis_hoisted: bool | None = None,
    max_lyapunov_shift: float = 0.015,
    op_chain: Sequence[tuple[str, str]] | None = None,
) -> tuple[CodecFrontierPoint, ...]:
    """Bottom-up 4-level compositional Pareto DP over the BilinearTerm / CodecExpr grammar."""
    if isinstance(node_or_link, DirectedLink):
        is_link, node, link_gbs, link_lat = True, M5_ULTRA_NODE, float(node_or_link.rate_gbs), float(node_or_link.latency_us)
    else:
        is_link, node, link_gbs, link_lat = False, resolve_target_node(node_or_link), 0.0, 0.0
    nt, kt = max(1, int(n)), max(1, int(k))
    eff_bh = (not is_link) if basis_hoisted is None else bool(basis_hoisted)
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    rm = RoundingMode.LDLQ_HESSIAN if (allow_ldlq and not is_link) else RoundingMode.RTN
    _w = (lambda ex: WireCodecExpr(ex, link_gbs=link_gbs, latency_us=link_lat, pipelined=True)) if is_link else (lambda ex: ex)
    _g = (lambda ex: DiagonalGauge(ex, 0.5, True)) if (allow_diagonal_gauge and not is_link) else (lambda ex: ex)

    lut4_i8, lut2_i8 = _lut_i8_pair()
    if is_link:
        lut4_i8 = replace(lut4_i8, scale_fmt=ScaleFmt.BLK64_FP16)
        lut2_i8 = replace(lut2_i8, scale_fmt=ScaleFmt.BLK64_FP16)
    rvq2_4b = StreamLutCode(bits_per_index=4, stages=2, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.BLK64_FP16 if is_link else ScaleFmt.PER_ROW_FP32)
    rvq2_2b = StreamLutCode(bits_per_index=2, stages=2, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.BLK64_FP16 if is_link else ScaleFmt.PER_ROW_FP32)

    # Level 0: Base atoms + Carry-Free MixedRadixPack configs
    l0_low: list[CodecExpr] = [a.with_rounding(rm) if isinstance(a, CodecAtom) else a for a in (ATOM_INT4, ATOM_FP4_E2M1, *((lut4_i8, lut2_i8, ATOM_LUT4_16, rvq2_2b) if allow_lut_atoms else ())) if bulk_bpe_of(a) <= max_bulk_bpe + 1e-9]
    if allow_mixed_radix and not is_link and node.supports_mma(HwOperand.I8):
        for rsp in synthesize_carry_free_radix_configs(q_a_max=1, q_w_max=1, hw_a_bits=8, hw_w_bits=8, k_windows=(64,), active_fraction=0.5):
            if rsp.row_pack <= 2 and rsp.col_pack <= 2:
                mr = MixedRadixPack(ATOM_INT8, rsp.row_pack, rsp.col_pack, rsp.base_a, rsp.base_w, rsp.k_window, rsp.active_fraction)
                if bulk_bpe_of(mr) <= max_bulk_bpe + 1e-9:
                    l0_low.append(mr)
    outliers = (ATOM_FP8_E4M3, ATOM_WIRE_BF16) if node.supports_mma(HwOperand.FP8) else (ATOM_WIRE_BF16, ATOM_FP8_E4M3)
    hp_stratum: CodecExpr = _g(outliers[0].with_rounding(rm)) if isinstance(outliers[0], CodecAtom) else outliers[0]

    # Level 1: Unary transforms (OrthoWrap + DiagonalGauge)
    l1_cands: list[CodecExpr] = []
    for lv in l0_low:
        l1_cands.append(_w(_g(lv)))
        if not isinstance(lv, MixedRadixPack):
            l1_cands.append(_w(_g(OrthoWrap(basis, lv))))

    # Level 2: Nested combinators — SparseOutlierSplit (pre-FWHT & post-FWHT) + Homomorphic ResidualCode (including 4b+2b RVQ & Ozaki planes!)
    l2_cands: list[CodecExpr] = list(l1_cands)
    for lv in l0_low:
        if isinstance(lv, MixedRadixPack):
            continue
        for ko in (1, 2, 4):
            for oa in outliers:
                # Post-FWHT sparse split (directly wire-homomorphic!)
                l2_cands.append(_w(_g(OrthoWrap(basis, SparseOutlierSplit(ko, 64, oa, lv)))))
                # Pre-FWHT spatial outlier split (captures heavy-tailed spatial outliers BEFORE rotation!)
                if not is_link:
                    l2_cands.append(_g(SparseOutlierSplit(ko, 64, oa, OrthoWrap(basis, lv))))

    if allow_residual_code:
        # Homomorphically fused 2-stage residuals inside FWHT64: 4b+2b RVQ (~6.0 bpe, ~30 dB), 4b+4b (~8.5 bpe, ~42 dB), FP4+FP4
        if allow_lut_atoms:
            l2_cands.append(_w(_g(OrthoWrap(basis, ResidualCode(ATOM_LUT4_16, lut2_i8, 0, nt, kt, not is_link)))))
            l2_cands.append(_w(_g(OrthoWrap(basis, rvq2_4b))))
        l2_cands.append(_w(_g(OrthoWrap(basis, ResidualCode(ATOM_INT4.with_rounding(rm), ATOM_INT4.with_rounding(rm), 0, nt, kt, not is_link)))))
        if not is_link and min(nt, kt) >= 128:
            for bc in (_g(OrthoWrap(basis, ATOM_INT4.with_rounding(rm))), _g(ATOM_FP4_E2M1.with_rounding(rm)), *([_g(OrthoWrap(basis, ATOM_LUT4_16))] if allow_lut_atoms else [])):
                for r in (16, 32):
                    if r * 4 < min(nt, kt):
                        l2_cands.append(ResidualCode(bc, ATOM_INT8, r, nt, kt, True))
            l2_cands.append(ResidualCode(_g(ATOM_FP4_E2M1.with_rounding(rm)), _g(ATOM_FP4_E2M1.with_rounding(rm)), 0, nt, kt, True))
            # Ozaki 2-plane INT8 residual for high-precision compute on INT8 MMA units
            l2_cands.append(OrthoWrap(basis, ResidualCode(ATOM_INT8, ATOM_INT8, 0, nt, kt, True)))

    if allow_subspace_split and not is_link and kt >= 256:
        for r in (16, 32, 64):
            if r * 8 <= kt:
                for comp in (_g(OrthoWrap(basis, ATOM_INT4.with_rounding(rm))), _g(ATOM_FP4_E2M1.with_rounding(rm)), *([_g(OrthoWrap(basis, ATOM_LUT4_16))] if allow_lut_atoms else [])):
                    l2_cands.append(SubspaceSplitSum(r, kt, hp_stratum, comp))

    # Level 3: Lagrangian Reverse Water-Filling BlockSplitSum (mixed homomorphic + non-homomorphic strata!)
    l3_cands: list[CodecExpr] = list(l2_cands)
    if not is_link and kt >= 128 and (kt % 64) == 0:
        eff_e = list(channel_energies) if (channel_energies is not None and len(channel_energies) == kt) else [10.0 / ((i + 1) ** 1.15) for i in range(kt)]
        wf_pool: list[CodecExpr] = [hp_stratum, _g(OrthoWrap(basis, ATOM_INT8.with_rounding(rm))), _g(OrthoWrap(basis, ATOM_INT6.with_rounding(rm))), _g(OrthoWrap(basis, ATOM_INT4.with_rounding(rm))), _g(ATOM_FP4_E2M1.with_rounding(rm))]
        if allow_lut_atoms:
            wf_pool.extend((_g(OrthoWrap(basis, lut4_i8)), _g(OrthoWrap(basis, lut2_i8)), _g(OrthoWrap(basis, ATOM_LUT4_16))))
        if allow_mixed_radix and node.supports_mma(HwOperand.I8):
            wf_pool.append(MixedRadixPack(ATOM_INT8, 1, 2, 1, 64, 64, 1.0))
        l3_cands.extend(solve_blocksplit_waterfilling(eff_e, wf_pool, k_total=kt, node_arch=node, m=m, n=nt, align_k=64, max_strata=3, depth_L=depth_L, temperature=temperature))

    def _score(exprs: Sequence[CodecExpr], *, is_fallback: bool, cert: str) -> list[CodecFrontierPoint]:
        pts: list[CodecFrontierPoint] = []
        seen_l: set[str] = set()
        for ex in exprs:
            lbl = ex.label()
            if lbl in seen_l:
                continue
            seen_l.add(lbl)
            mom = evaluate_operator_moments(ex, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases)
            bpe, snr, kl, tus = evaluate_codec_expr(ex, channel_energies=channel_energies, tensor_moments=tensor_moments, partner_bases=partner_bases, m=m, n=nt, k=kt, bw_gbs=bw_gbs, node_arch=node, basis_hoisted=eff_bh, depth_L=depth_L, temperature=temperature)
            if op_chain:
                ch_c = price_chain_homomorphic_flow(ex, op_chain, node_arch=node, num_elems=max(64, m * nt), link_gbs=link_gbs, channel_energies=channel_energies, total_width=kt)
                tus = round(tus + ch_c.stay_encoded_us, 3)
            pts.append(CodecFrontierPoint(ex, bpe, snr, kl, tus, mom.lyapunov_shift, round(bulk_bpe_of(ex), 3), is_fallback, cert))
        return pts

    low_scored = _score(l3_cands, is_fallback=False, cert="")
    low_feasible = [p for p in low_scored if p.lyapunov_shift <= max_lyapunov_shift]
    pool = list(low_feasible)
    if allow_high_prec_fallback or not low_feasible:
        cert = "" if (low_feasible or allow_high_prec_fallback) else f"no_bulk_le_{max_bulk_bpe:.2f}_lyapunov_feasible(min_shift={min((p.lyapunov_shift for p in low_scored), default=math.inf):.6g}>{max_lyapunov_shift:.6g})"
        hp_cands = [_w(_g(e)) for e in (ATOM_INT6.with_rounding(rm), OrthoWrap(basis, ATOM_INT6.with_rounding(rm)), OrthoWrap(basis, SparseOutlierSplit(2, 64, ATOM_WIRE_BF16, ATOM_INT6.with_rounding(rm))), ATOM_INT8.with_rounding(rm), OrthoWrap(basis, ATOM_INT8.with_rounding(rm)), ATOM_FP8_E4M3.with_rounding(rm), ATOM_WIRE_BF16)]
        hp_scored = _score(hp_cands, is_fallback=not allow_high_prec_fallback, cert=cert)
        pool.extend([p for p in hp_scored if p.lyapunov_shift <= max_lyapunov_shift] or hp_scored)
    pool = pool or low_scored
    merged: dict[str, CodecFrontierPoint] = {}
    for p in (*_convex_lower_hull_2d(pool, "bpe"), *_convex_lower_hull_2d(pool, "time_us")):
        key = p.expr.label()
        if key not in merged or (p.time_us, p.kl, p.bpe) < (merged[key].time_us, merged[key].kl, merged[key].bpe):
            merged[key] = p
    return tuple(sorted(merged.values(), key=lambda p: (p.bpe, p.time_us, p.kl)))


def solve_operand_tuple_dp(
    node_arch: str | NodeArch,
    *,
    m: int = 8,
    n: int = 4096,
    k: int = 4096,
    max_kl: float = 0.01,
    tensor_moments_a: TensorMoments | None = None,
    tensor_moments_w: TensorMoments | None = None,
    channel_energies: Sequence[float] | None = None,
    trunc_stage: int | None = None,
    depth_L: int = 3,
    temperature: float = 0.7,
) -> tuple[OperandTupleChoice, ...]:
    """Jointly solve coupled ``(act_codec, weight_codec)`` tuples with Parseval cancellation & Ozaki truncation."""
    node = resolve_target_node(node_arch)
    fa = solve_compositional_codec_dp(node, tensor_moments=tensor_moments_a, allow_high_prec_fallback=True, allow_mixed_radix=False, m=m, n=k, k=k, depth_L=depth_L, temperature=temperature)
    fw = solve_compositional_codec_dp(node, channel_energies=channel_energies, tensor_moments=tensor_moments_w, allow_high_prec_fallback=True, allow_mixed_radix=True, m=m, n=n, k=k, depth_L=depth_L, temperature=temperature)
    raw: list[OperandTupleChoice] = []
    for pa in fa:
        for pw in fw:
            bp = evaluate_bilinear_pair(pa.expr, pw.expr, node_arch=node, m=m, n=n, k=k, trunc_stage=trunc_stage, channel_energies=channel_energies, tensor_moments_a=tensor_moments_a, tensor_moments_w=tensor_moments_w, depth_L=depth_L, temperature=temperature)
            if bp.coupled_kl <= max_kl + 1e-12:
                raw.append(OperandTupleChoice(pa.expr, pw.expr, bp.total_bpe, bp.coupled_snr_db, bp.coupled_kl, bp.total_us, bp.mma_operand, bp.basis_cancelled))
    # Prune dominated (total_us, coupled_kl) points
    pareto: list[OperandTupleChoice] = []
    best_kl = math.inf
    for ch in sorted(raw, key=lambda c: (c.total_us, c.coupled_kl, c.total_bpe)):
        if ch.coupled_kl < best_kl - 1e-12:
            pareto.append(ch); best_kl = ch.coupled_kl
    return tuple(pareto)


def synthesize_codec_frontier(
    node_or_link: str | NodeArch | DirectedLink, *, tensor_moments: TensorMoments | None = None,
    max_bulk_bpe: float = 4.5, allow_high_prec_fallback: bool = False, depth_L: int = 3, temperature: float = 0.7,
    m: int = 8, n: int = 4096, k: int = 4096, max_lyapunov_shift: float = 0.015,
) -> tuple[CodecFrontierPoint, ...]:
    return solve_compositional_codec_dp(
        node_or_link, tensor_moments=tensor_moments, max_bulk_bpe=max_bulk_bpe,
        allow_high_prec_fallback=allow_high_prec_fallback, depth_L=depth_L, temperature=temperature,
        m=m, n=n, k=k, max_lyapunov_shift=max_lyapunov_shift,
    )


def select_wire_codec_expr(
    nbytes_bf16: int, link_gbs: float, latency_us: float = 1.5, *, node: str | NodeArch = "m5_max",
    max_kl: float = 0.01, max_bulk_bpe: float = 4.5, pipelined: bool = True, tensor_moments: TensorMoments | None = None,
) -> WireCodecExpr:
    arch, n_elems = resolve_target_node(node), max(1, int(nbytes_bf16) // 2)
    bf16_wire = WireCodecExpr(ATOM_WIRE_BF16, float(link_gbs), float(latency_us), bool(pipelined))
    if n_elems < 64 or (n_elems % 64) != 0 or max_kl <= 0.0: return bf16_wire
    wire_link = DirectedLink(0, 1, 1, max(0.1, float(link_gbs)), max(0.0, float(latency_us)))
    online_ok: list[CodecFrontierPoint] = []
    for fb in (False, True):
        fr = synthesize_codec_frontier(wire_link, tensor_moments=tensor_moments, max_bulk_bpe=max_bulk_bpe, allow_high_prec_fallback=fb, depth_L=1, m=1, n=n_elems, k=64)
        if (online_ok := [pt for pt in fr if pt.kl <= max_kl and not codec_expr_structure(pt.expr).requires_aot]): break
    best_expr, best_key = bf16_wire, (math.inf, math.inf, math.inf)
    for wexpr in [bf16_wire] + [WireCodecExpr(pt.expr.payload if isinstance(pt.expr, WireCodecExpr) else pt.expr, float(link_gbs), float(latency_us), bool(pipelined)) for pt in online_ok]:
        bpe, _, kl, t_us = evaluate_codec_expr(wexpr, tensor_moments=tensor_moments, m=1, n=n_elems, k=64, node_arch=arch, basis_hoisted=False, depth_L=1)
        if kl <= max_kl + 1e-12 and (key := (t_us, kl, bpe)) < best_key: best_key, best_expr = key, wexpr
    return best_expr


@dataclass(frozen=True)
class CodecSynthesisResult:
    expr: CodecExpr; bpe: float; snr_db: float; kl_weight: float; predicted_us: float; candidates_evaluated: int
    eff_tflops: float = 0.0; eff_bw_gbs: float = 0.0


def synthesize_codec_expr(
    channel_norms: Sequence[float] | None, *, m: int, n: int, k: int, max_kl: float = 0.008, min_snr_db: float = 30.0,
    max_bpe: float | None = None, allow_residual_code: bool = True, allow_subspace_split: bool = True,
    allow_diagonal_gauge: bool = True, allow_ldlq: bool = True, allow_lut_atoms: bool = True,
    allow_two_term_residual: bool = True, depth_L: int = 3, depth_idx: int = 0, temperature: float = 0.7,
    max_lyapunov_shift: float = 0.015, bw_gbs: float | None = None, node_arch: str | NodeArch = M5_ULTRA_NODE, basis_hoisted: bool = True,
) -> CodecSynthesisResult:
    node, kt, nt = resolve_target_node(node_arch), int(k), int(n)
    energies = [float(v) ** 2 for v in channel_norms] if (channel_norms is not None and len(channel_norms) == kt) else [10.0 / ((i + 1) ** 1.15) for i in range(kt)]
    pts = solve_compositional_codec_dp(
        node, channel_energies=energies, allow_high_prec_fallback=True, allow_ldlq=allow_ldlq,
        allow_lut_atoms=allow_lut_atoms, allow_diagonal_gauge=allow_diagonal_gauge,
        allow_residual_code=allow_residual_code and allow_two_term_residual,
        allow_subspace_split=allow_subspace_split, allow_mixed_radix=True,
        depth_L=depth_L, depth_idx=depth_idx, temperature=temperature,
        m=m, n=nt, k=kt, bw_gbs=bw_gbs, basis_hoisted=basis_hoisted, max_lyapunov_shift=max_lyapunov_shift,
    )
    stable = [p for p in pts if p.lyapunov_shift <= max_lyapunov_shift] or list(pts)
    if (feas := [p for p in stable if p.snr_db >= min_snr_db and p.kl <= max_kl and (max_bpe is None or p.bpe <= max_bpe)]):
        best = min(feas, key=lambda p: (p.time_us, p.kl, p.bpe))
    elif max_bpe is not None and (fit := [p for p in stable if p.bpe <= max_bpe]):
        mk = min(p.kl for p in fit)
        best = min([p for p in fit if p.kl <= max(mk * 1.25, mk + 5e-4)], key=lambda p: (p.time_us, p.kl, p.bpe))
    else:
        best = min(stable, key=lambda p: (p.kl, p.time_us))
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
    if isinstance(expr, (CodecAtom, StreamLutCode)): return replace(expr, is_adjoint=not expr.is_adjoint)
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

DEFAULT_MINIMAL_WEIGHT_CODEC: CodecExpr = OrthoWrap(RAD_FWHT64_BASIS, SparseOutlierSplit(2, 64, ATOM_INT8, StreamLutCode(2, 1, 1, "int8", True, block_size=64, scale_fmt=ScaleFmt.PER_ROW_FP32)))
DEFAULT_MINIMAL_ACT_CODEC: CodecExpr = OrthoWrap(RAD_FWHT64_BASIS, SparseOutlierSplit(2, 64, ATOM_INT8, ATOM_INT4))

def _maybe_split_minimal(single: CodecExpr, hi: CodecExpr, k_total: int) -> CodecExpr:
    if k_total >= 128 and (k_total % 64) == 0:
        hi_w = min(64, max(64, (k_total // 16) // 64 * 64))
        if (lo_w := k_total - hi_w) >= 64:
            return BlockSplitSum((BlockStratum("outlier_hi", hi_w, hi), BlockStratum("bulk_lo", lo_w, single)))
    return single

def make_default_minimal_weight_codec(k_total: int = 0, *, depth_idx: int = 0) -> CodecExpr:
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    return _maybe_split_minimal(OrthoWrap(basis, SparseOutlierSplit(2, 64, ATOM_INT8, StreamLutCode(2, 1, 1, "int8", True, block_size=64, scale_fmt=ScaleFmt.PER_ROW_FP32))), OrthoWrap(basis, StreamLutCode(4, 1, 1, "int8", False, block_size=64, scale_fmt=ScaleFmt.PER_ROW_FP32)), k_total)

def make_default_minimal_act_codec(k_total: int = 0, *, depth_idx: int = 0) -> CodecExpr:
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    return _maybe_split_minimal(OrthoWrap(basis, SparseOutlierSplit(2, 64, ATOM_INT8, ATOM_INT4)), OrthoWrap(basis, ATOM_INT8), k_total)

def make_fractional_rope_kv_codec(head_dim: int = 512, *, rope_frac: float = 0.25) -> BlockSplitSum:
    hd = max(64, int(head_dim))
    rw = max(64, min(hd - 64, (int(round(hd * rope_frac)) // 64) * 64)) if hd >= 128 else hd
    return BlockSplitSum((BlockStratum("rope_hi", rw, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT6)), *((BlockStratum("nope_bulk", hd - rw, OrthoWrap(RAD_FWHT64_BASIS, ATOM_INT4)),) if hd > rw else ())), k_total=hd)

def make_lm_head_block_split_codec(hidden_size: int = 2816) -> BlockSplitSum:
    k = max(64, int(hidden_size))
    hw = max(64, min(k - 64, (int(round(k * 0.125)) // 64) * 64)) if k >= 128 else k
    return BlockSplitSum((BlockStratum("outlier_hp", hw, ATOM_FP8_E4M3), *((BlockStratum("bulk_fp4", k - hw, ATOM_FP4_E2M1),) if k > hw else ())), k_total=k)

__all__ = [
    "ALG_C0_COMM", "ATOM_FP32", "ATOM_FP4_E2M1", "ATOM_FP8_E4M3", "ATOM_INT4", "ATOM_INT6",
    "ATOM_INT8", "ATOM_LUT4_16", "ATOM_RVQ_27B", "ATOM_WIRE_BF16", "ATOM_ZERO", "AtomId",
    "AtomKind", "BasisKind", "BilinearPairSpec", "BilinearTerm", "BilinearTermExpr",
    "BlockSplitSum", "BlockStratum",
    "CODEC_DESC_MAGIC", "ChainHomomorphicCost", "CodecAtom", "CodecDescriptor", "CodecExpr", "CodecFrontierPoint",
    "CodecSynthesisResult", "CollectiveEffect", "DEFAULT_MINIMAL_ACT_CODEC",
    "DEFAULT_MINIMAL_WEIGHT_CODEC", "DYADIC_LUT2_I8", "DataDomain", "DiagonalGauge",
    "EffectSpec", "EquivalenceWitness", "HomomorphismClass", "IDENTITY_BASIS", "KVCacheCodec", "KVViewMode", "KVViewSpec",
    "KernelScope", "LoweringCertificate", "LutKind", "MemScope", "MixedRadixPack", "NoFeasiblePlanError",
    "NumericalProvenance", "NumericsContract", "OperandTupleChoice", "OperatorMoments", "OrthoBasis", "OrthoKind",
    "OrthoWrap", "RAD_FWHT64_BASIS", "RadixSpec", "RecurrentCarryCodec", "ResidualCode",
    "RoundingMode", "ScaleFmt", "ShardSpec", "SparseDtype", "SparseOutlierSplit", "StreamLutCode",
    "SubspaceSplitSum", "TensorMoments", "UnwrappedCodecExpr",
    "WireCodecExpr", "WorkloadContract", "adjoint_codec_expr", "antithetic_fwht64_basis",
    "best_hw_operand_for_codec", "bulk_bpe_of", "can_absorb_ortho_into_weight",
    "codec_expr_structure", "codec_expr_to_wire_codec_name", "codec_roofline_factors", "descriptor_to_codec_expr",
    "effective_bpe", "effects_conflict", "evaluate_bilinear_pair", "evaluate_codec_expr", "evaluate_operator_moments",
    "infer_wire_codec_expr", "is_homomorphic_for_monoid", "is_ortho_invariant_op",
    "lower_expr_to_descriptor", "lower_to_micro_ir",
    "make_default_minimal_act_codec", "make_default_minimal_weight_codec",
    "make_fractional_rope_kv_codec", "make_lm_head_block_split_codec", "price_chain_homomorphic_flow",
    "project_wire_codec_expr", "recover_walsh_row64", "resolve_k_axis_block_split_strata", "resolve_target_node",
    "resolve_wire_codec_fields", "select_wire_codec_expr", "solve_blocksplit_waterfilling",
    "solve_compositional_codec_dp", "solve_operand_tuple_dp", "synthesize_carry_free_radix_configs",
    "synthesize_codec_expr", "synthesize_codec_frontier", "term_homomorphic_classes", "to_bilinear_terms",
    "unwrap_codec_transforms", "verify_antithetic_pair_correlation", "walsh_row_mask64",
]
