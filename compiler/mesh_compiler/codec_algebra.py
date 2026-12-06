# SPDX-License-Identifier: Apache-2.0
"""Inductive Algebraic Representation of Composable Multi-Dtype Tensor Codecs.

Every tensor representation is a recursive ``CodecExpr`` lowering to a single
factorized 32-bit ``CodecDescriptor`` (from ``abi_schema``) — zero flat legacy
enum cross-products. Pure Python stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
import math
from types import MappingProxyType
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
from .algebra import ALG_C0_COMM, RED_NONE, RED_SUM_F16, RED_SUM_F32, RED_SUM_HAD_I6, RED_SUM_HAD_I8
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

# ============================================================================
# 1. Canonical Domain, Memory, Sharding, and Wire-Policy Types
# ============================================================================


class NoFeasiblePlanError(RuntimeError):
    """Raised fail-closed when no codec, kernel, or plan meets constraints."""


class StorageCodec(IntEnum):
    BF16 = 0
    HAD_INT4 = 1
    SEL2_HAD_INT4 = 2
    HAD_INT6 = 3
    HAD_INT8 = 4
    LUT4_16 = 5
    NVFP4 = 6
    MXFP8 = 7
    RVQ_27B = 8
    BS46 = 9
    TURBOQUANT_4B = 10
    INT4_RHT_ZP = 11
    SEL2_HAD_INT6 = 12
    ROUTER_SUBSPACE_4B = 13
    ROUTER_SUBSPACE_6B = 14
    ZERO = 15
    STREAM_LUT_I8 = 16


class ExecCodomain(IntEnum):
    AUTO = 0
    SIMD_GEMV = 1
    MPP_I8 = 2
    MPP_F16 = 3
    ADC_LUT = 4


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


@dataclass(frozen=True)
class CodecDefinition:
    canonical_id: str
    family: str
    avg_bpe_payload: float
    block_elems: int
    block_bytes: int
    k_align: int
    basis: OrthoBasis
    abi_ids: Mapping[str, int]
    storage_codec: StorageCodec | None = None
    kl_ref: float = 0.0
    snr_db: float = 52.0
    structure: CodecStructure | None = None

    def codec_structure(self) -> CodecStructure:
        if self.structure is not None:
            return self.structure
        if self.storage_codec is not None and self.storage_codec in STORAGE_CODEC_STRUCTURES:
            base = STORAGE_CODEC_STRUCTURES[self.storage_codec]
            return replace(
                base,
                bpe_payload=self.avg_bpe_payload,
                block_elems=self.block_elems,
                k_align=self.k_align,
                basis_ops_per_elem=18.0 if self.basis.is_hadamard else 0.0,
            )
        return CodecStructure(
            bpe_payload=self.avg_bpe_payload,
            block_elems=self.block_elems,
            k_align=self.k_align,
            basis_ops_per_elem=18.0 if self.basis.is_hadamard else 0.0,
        )


@dataclass(frozen=True)
class ImplementationProfile:
    recipe_id: str
    target: str
    backend_kind: str
    scope: KernelScope
    admitted_pairs: tuple[tuple[str, ExecCodomain], ...]
    accepted_input_dtypes: tuple[str, ...]
    m_range: tuple[int, int]
    supports_softcap: bool
    cudagraph_safe: bool
    cost: CostParams
    quality_evidence: tuple[QualityEvidence, ...] = ()

    @property
    def fp32_native(self) -> bool:
        return "fp32" in self.accepted_input_dtypes


STORAGE_CODEC_STRUCTURES: dict[StorageCodec, CodecStructure] = {
    StorageCodec.BF16: CodecStructure(bpe_payload=16.00, block_elems=1, k_align=8, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 0.0), (HwOperand.F16, 0.5)), pack_ops_per_elem=0.0, load_efficiency=1.0, store_efficiency=1.0),
    StorageCodec.HAD_INT4: CodecStructure(bpe_payload=4.25, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 2.5), (HwOperand.FP8, 4.0), (HwOperand.FP4, 3.0), (HwOperand.BF16, 4.0), (HwOperand.F16, 4.0)), pack_ops_per_elem=4.0, supports_had_passthrough=True, load_efficiency=0.96, store_efficiency=0.92),
    StorageCodec.SEL2_HAD_INT4: CodecStructure(bpe_payload=5.00, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.BF16, 7.0), (HwOperand.F16, 7.0)), pack_ops_per_elem=10.0, supports_had_passthrough=True, load_efficiency=0.92, store_efficiency=0.86),
    StorageCodec.HAD_INT6: CodecStructure(bpe_payload=6.25, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 4.5), (HwOperand.FP8, 5.0), (HwOperand.BF16, 5.5), (HwOperand.F16, 5.5)), pack_ops_per_elem=7.0, supports_had_passthrough=True, load_efficiency=0.95, store_efficiency=0.88),
    StorageCodec.SEL2_HAD_INT6: CodecStructure(bpe_payload=7.00, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.BF16, 8.5), (HwOperand.F16, 8.5)), pack_ops_per_elem=13.0, supports_had_passthrough=True, load_efficiency=0.90, store_efficiency=0.84),
    StorageCodec.HAD_INT8: CodecStructure(bpe_payload=8.25, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 1.0), (HwOperand.FP8, 2.0), (HwOperand.BF16, 2.5), (HwOperand.F16, 2.5)), pack_ops_per_elem=3.0, supports_had_passthrough=True, load_efficiency=0.98, store_efficiency=0.95),
    StorageCodec.LUT4_16: CodecStructure(bpe_payload=4.25, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 2.0), (HwOperand.FP8, 4.5), (HwOperand.BF16, 4.5), (HwOperand.F16, 4.5)), pack_ops_per_elem=12000.0, sram_lut_bytes=64, requires_aot=True, supports_had_passthrough=True, load_efficiency=0.95, store_efficiency=0.80),
    StorageCodec.NVFP4: CodecStructure(bpe_payload=4.50, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.FP4, 0.0), (HwOperand.BF16, 7.5), (HwOperand.F16, 7.5)), pack_ops_per_elem=6.0, supports_had_passthrough=True, load_efficiency=0.97, store_efficiency=0.92),
    StorageCodec.MXFP8: CodecStructure(bpe_payload=8.25, block_elems=64, k_align=16, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.FP8, 0.0), (HwOperand.BF16, 2.5), (HwOperand.F16, 2.5)), pack_ops_per_elem=3.0, load_efficiency=0.98, store_efficiency=0.95),
    StorageCodec.RVQ_27B: CodecStructure(bpe_payload=3.75, block_elems=64, k_align=64, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.I8, 3.0), (HwOperand.BF16, 3.0), (HwOperand.F16, 3.0)), pack_ops_per_elem=15000.0, sram_lut_bytes=4096, requires_aot=True, load_efficiency=0.96, store_efficiency=0.80),
    StorageCodec.ZERO: CodecStructure(bpe_payload=0.0, block_elems=64, k_align=1, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.I8, 0.0), (HwOperand.BF16, 0.0), (HwOperand.F16, 0.0)), pack_ops_per_elem=0.0, supports_had_passthrough=True, load_efficiency=1.0, store_efficiency=1.0),
    StorageCodec.STREAM_LUT_I8: CodecStructure(bpe_payload=2.0, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 1.5), (HwOperand.BF16, 3.5), (HwOperand.F16, 3.5)), pack_ops_per_elem=14000.0, sram_lut_bytes=64, requires_aot=True, supports_had_passthrough=True, load_efficiency=0.97, store_efficiency=0.85),
    StorageCodec.BS46: CodecStructure(bpe_payload=5.25, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.BF16, 6.0), (HwOperand.F16, 6.0)), pack_ops_per_elem=8.0, supports_had_passthrough=True, load_efficiency=0.92, store_efficiency=0.88),
    StorageCodec.TURBOQUANT_4B: CodecStructure(bpe_payload=4.25, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.BF16, 5.5), (HwOperand.F16, 5.5)), pack_ops_per_elem=12.0, load_efficiency=0.94, store_efficiency=0.86),
    StorageCodec.INT4_RHT_ZP: CodecStructure(bpe_payload=4.50, block_elems=64, k_align=64, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.BF16, 4.5), (HwOperand.F16, 4.5)), pack_ops_per_elem=6.0, supports_had_passthrough=True, load_efficiency=0.94, store_efficiency=0.90),
    StorageCodec.ROUTER_SUBSPACE_4B: CodecStructure(bpe_payload=5.06, block_elems=64, k_align=64, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 9.0), (HwOperand.F16, 9.0)), pack_ops_per_elem=14.0, load_efficiency=0.90, store_efficiency=0.86),
    StorageCodec.ROUTER_SUBSPACE_6B: CodecStructure(bpe_payload=7.06, block_elems=64, k_align=64, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 10.5), (HwOperand.F16, 10.5)), pack_ops_per_elem=16.0, load_efficiency=0.90, store_efficiency=0.85),
}

STORAGE_CODEC_TO_CANONICAL: dict[StorageCodec, str] = {
    StorageCodec.BF16: "bf16",
    StorageCodec.HAD_INT4: "had_int4_w34b64_v1",
    StorageCodec.SEL2_HAD_INT4: "sel2_had_int4_w40b64_v1",
    StorageCodec.HAD_INT6: "had_int6_w50b64_v1",
    StorageCodec.HAD_INT8: "had_int8_w66b64_v1",
    StorageCodec.LUT4_16: "lut_27b_w_v1",
    StorageCodec.NVFP4: "nvfp4_w_v1",
    StorageCodec.MXFP8: "mxfp8_w_v1",
    StorageCodec.BS46: "keqv_bs46_v1",
    StorageCodec.ROUTER_SUBSPACE_4B: "router_subspace_5b_v1",
    StorageCodec.ROUTER_SUBSPACE_6B: "router_subspace_7b_v1",
    StorageCodec.ZERO: "zero_null_v1",
    StorageCodec.STREAM_LUT_I8: "stream_lut_i8_b2_v1",
}


def _cdef(cid: str, fam: str, bpe: float, be: int, bb: int, ka: int, basis: OrthoBasis, abi: dict[str, int], sc: StorageCodec | None, kl: float, snr: float) -> CodecDefinition:
    return CodecDefinition(cid, fam, bpe, be, bb, ka, basis, MappingProxyType(abi), sc, kl, snr)


CODEC_DEFINITIONS: dict[str, CodecDefinition] = {
    d.canonical_id: d
    for d in (
        _cdef("bf16", "weight", 16.00, 1, 2, 8, IDENTITY_BASIS, {"mesh_wcodec_h": 0, "sm120_pareto_h": 0}, StorageCodec.BF16, 0.0, 52.0),
        _cdef("had_int4_w34b64_v1", "weight", 4.25, 64, 34, 64, RAD_FWHT64_BASIS, {"mesh_wcodec_h": 1, "sm120_wcodec_cu": 0}, StorageCodec.HAD_INT4, 0.0055, 19.4),
        _cdef("sel2_had_int4_w40b64_v1", "weight", 5.00, 64, 40, 64, RAD_FWHT64_BASIS, {"mesh_wcodec_h": 2, "sm120_wcodec_cu": 1}, StorageCodec.SEL2_HAD_INT4, 0.0032, 22.8),
        _cdef("had_int6_w50b64_v1", "weight", 6.25, 64, 50, 64, RAD_FWHT64_BASIS, {"mesh_wcodec_h": 3, "sm120_wcodec_cu": 2}, StorageCodec.HAD_INT6, 0.0010, 31.9),
        _cdef("had_int8_w66b64_v1", "weight", 8.25, 64, 66, 64, RAD_FWHT64_BASIS, {"mesh_wcodec_h": 4, "sm120_wcodec_cu": 3}, StorageCodec.HAD_INT8, 0.0003, 39.7),
        _cdef("nvfp4_w_v1", "weight", 4.50, 64, 36, 64, RAD_FWHT64_BASIS, {"mesh_wcodec_h": 6}, StorageCodec.NVFP4, 0.0045, 22.5),
        _cdef("nvfp4_2term_w_v1", "weight", 9.00, 64, 72, 64, RAD_FWHT64_BASIS, {"sm120_wcodec_cu": 4}, StorageCodec.NVFP4, 0.0038, 20.8),
        _cdef("lut_27b_w_v1", "weight", 4.25, 64, 34, 64, RAD_FWHT64_BASIS, {"mesh_wcodec_h": 5, "sm120_wcodec_cu": 5}, StorageCodec.LUT4_16, 0.0046, 19.9),
        _cdef("mxfp8_w_v1", "weight", 8.25, 64, 66, 16, IDENTITY_BASIS, {"mesh_wcodec_h": 7}, StorageCodec.MXFP8, 0.0005, 34.0),
        _cdef("zero_null_v1", "weight", 0.0, 64, 0, 1, IDENTITY_BASIS, {"mesh_wcodec_h": 15}, StorageCodec.ZERO, 0.0, 140.0),
        _cdef("stream_lut_i8_b2_v1", "weight", 2.0, 64, 16, 64, RAD_FWHT64_BASIS, {"mesh_wcodec_h": 16}, StorageCodec.STREAM_LUT_I8, 0.085, 15.5),
        _cdef("keqv_had6_v1", "kv_cache", 6.25, 64, 50, 64, RAD_FWHT64_BASIS, {}, StorageCodec.HAD_INT6, 0.0015, 32.4),
        _cdef("keqv_bs46_v1", "kv_cache", 4.75, 64, 38, 64, RAD_FWHT64_BASIS, {"mesh_wcodec_h": 9}, StorageCodec.BS46, 0.0016, 27.5),
        _cdef("keqv_kalomaze_v1", "kv_cache", 4.125, 64, 33, 64, RAD_FWHT64_BASIS, {}, StorageCodec.BS46, 0.0063, 24.5),
        _cdef("kv_fp8_v1", "kv_cache", 8.0, 64, 64, 16, IDENTITY_BASIS, {}, StorageCodec.MXFP8, 0.0020, 28.4),
        _cdef("sw_had6_v1", "kv_cache", 6.25, 64, 50, 64, RAD_FWHT64_BASIS, {}, StorageCodec.HAD_INT6, 0.0010, 32.0),
        _cdef("sw_had4_v1", "kv_cache", 4.25, 64, 34, 64, RAD_FWHT64_BASIS, {}, StorageCodec.HAD_INT4, 0.0045, 19.2),
        _cdef("lm_head_bs_lt8_v1", "weight", 5.89, 64, 47, 64, IDENTITY_BASIS, {}, StorageCodec.NVFP4, 0.0004, 21.9),
        _cdef("had_int8_wire_v1", "activation_wire", 8.50, 64, 68, 64, RAD_FWHT64_BASIS, {"sm120_wcodec_wire_cu": 1, "sm120_pareto_h": 1}, StorageCodec.HAD_INT8, 0.00103, 38.0),
        _cdef("had_int6_wire_v1", "activation_wire", 6.50, 64, 52, 64, RAD_FWHT64_BASIS, {"sm120_wcodec_wire_cu": 2, "sm120_pareto_h": 2}, StorageCodec.HAD_INT6, 0.00420, 32.5),
        _cdef("had_int4_wire_v1", "activation_wire", 4.50, 64, 36, 64, RAD_FWHT64_BASIS, {"sm120_wcodec_wire_cu": 3, "sm120_pareto_h": 11}, StorageCodec.HAD_INT4, 0.01200, 19.4),
        _cdef("sel_top2_had_int6_wire_v1", "activation_wire", 7.25, 64, 58, 64, RAD_FWHT64_BASIS, {"sm120_pareto_h": 9}, StorageCodec.SEL2_HAD_INT6, 0.00180, 33.5),
        _cdef("sel_top2_had_int4_wire_v1", "activation_wire", 5.25, 64, 42, 64, RAD_FWHT64_BASIS, {"sm120_pareto_h": 10}, StorageCodec.SEL2_HAD_INT4, 0.00650, 20.2),
        _cdef("router_subspace_5b_v1", "activation_wire", 5.06, 64, 40, 64, IDENTITY_BASIS, {"mesh_wcodec_h": 13, "sm120_pareto_h": 12}, StorageCodec.ROUTER_SUBSPACE_4B, 0.00010, 28.0),
        _cdef("router_subspace_7b_v1", "activation_wire", 7.06, 64, 56, 64, IDENTITY_BASIS, {"mesh_wcodec_h": 14, "sm120_pareto_h": 13}, StorageCodec.ROUTER_SUBSPACE_6B, 0.00001, 36.0),
        _cdef("nvfp4_wire_v1", "quant_commuted_wire", 4.50, 16, 9, 16, IDENTITY_BASIS, {}, StorageCodec.NVFP4, 0.0, 60.0),
    )
}
for _mname, _canon_id in (("had_int8", "had_int8_wire_v1"), ("had_int6_pk", "had_int6_wire_v1")):
    CODEC_DEFINITIONS[_mname] = replace(CODEC_DEFINITIONS[_canon_id], canonical_id=_mname, family="metal_activation_wire", abi_ids=MappingProxyType({}))


def derive_profile_cost(
    target: str | NodeArch,
    canonical_id: str,
    *,
    operand: HwOperand | None = None,
    use_simd: bool = False,
    link_gbps: float = 0.0,
    basis_hoisted: bool = False,
) -> CostParams:
    node = get_node_arch(target)
    struct = CODEC_DEFINITIONS[canonical_id].codec_structure()
    enc_gbs, dec_gbs = derive_codec_bw(node, struct, basis_hoisted=basis_hoisted)
    if use_simd:
        peak_tf = node.alu_f32_tflops
    elif operand is not None and node.supports_mma(operand):
        peak_tf = node.mma_tflops(operand)
    else:
        best_op = node.best_mma_operand(struct.supported_operands())
        peak_tf = node.mma_tflops(best_op) if best_op is not None else node.alu_f32_tflops
    return CostParams(
        peak_tflops=round(peak_tf, 2),
        bw_gBps=round(node.total_dram_bw_gbs, 2),
        link_gbps=link_gbps,
        enc_gBps=enc_gbs,
        dec_gBps=dec_gbs,
        alpha_us=node.launch_alpha_us,
    )


_METAL_I8_PAIRS: tuple[tuple[str, ExecCodomain], ...] = (
    ("bf16", ExecCodomain.MPP_F16), ("bf16", ExecCodomain.SIMD_GEMV),
    ("had_int4_w34b64_v1", ExecCodomain.MPP_I8), ("had_int4_w34b64_v1", ExecCodomain.SIMD_GEMV),
    ("sel2_had_int4_w40b64_v1", ExecCodomain.MPP_F16), ("sel2_had_int4_w40b64_v1", ExecCodomain.SIMD_GEMV),
    ("had_int6_w50b64_v1", ExecCodomain.MPP_I8), ("had_int6_w50b64_v1", ExecCodomain.SIMD_GEMV),
    ("had_int8_w66b64_v1", ExecCodomain.MPP_I8), ("had_int8_w66b64_v1", ExecCodomain.SIMD_GEMV),
    ("nvfp4_w_v1", ExecCodomain.MPP_F16), ("mxfp8_w_v1", ExecCodomain.MPP_F16), ("lut_27b_w_v1", ExecCodomain.MPP_F16),
)
_METAL_F16_PAIRS: tuple[tuple[str, ExecCodomain], ...] = tuple(
    (cid, ExecCodomain.MPP_F16 if ec == ExecCodomain.MPP_I8 else ec) for cid, ec in _METAL_I8_PAIRS
)

IMPLEMENTATION_PROFILES: dict[str, ImplementationProfile] = {
    p.recipe_id: p
    for p in (
        ImplementationProfile("sm120_sass_bf16_gemv_v1", "sm120_rtx5090", "sm120_literal_sass", KernelScope.LINEAR_GEMM, (("bf16", ExecCodomain.SIMD_GEMV),), ("bf16",), (1, 16), False, True, derive_profile_cost("sm120_rtx5090", "bf16", use_simd=True), (QualityEvidence("gemma4_26b", snr_db=52.0, source_provenance="bf16"),)),
        ImplementationProfile("sm120_sass_block_split_gemv_v1", "sm120_rtx5090", "sm120_literal_sass", KernelScope.LINEAR_GEMM, (("nvfp4_w_v1", ExecCodomain.SIMD_GEMV), ("bf16", ExecCodomain.SIMD_GEMV)), ("bf16",), (1, 16), False, True, derive_profile_cost("sm120_rtx5090", "nvfp4_w_v1", use_simd=True), (QualityEvidence("gemma4_26b", snr_db=28.0, source_provenance="bf16"),)),
        ImplementationProfile("sm120_sass_block_split_tiled_v1", "sm120_rtx5090", "sm120_literal_sass", KernelScope.LINEAR_GEMM, (("nvfp4_w_v1", ExecCodomain.SIMD_GEMV), ("bf16", ExecCodomain.SIMD_GEMV)), ("bf16",), (1, 16), True, True, derive_profile_cost("sm120_rtx5090", "nvfp4_w_v1", use_simd=True)),
        ImplementationProfile("sm120_sass_moe_grouped_me8_v1", "sm120_rtx5090", "sm120_literal_sass", KernelScope.MOE_GEMM, (("nvfp4_w_v1", ExecCodomain.SIMD_GEMV),), ("bf16",), (1, 8), True, True, derive_profile_cost("sm120_rtx5090", "nvfp4_w_v1", use_simd=True), (QualityEvidence("gemma4_26b", snr_db=24.0, source_provenance="bf16"),)),
        ImplementationProfile("sm120_tc_wcodec_gemm_s8_v1", "sm120_rtx5090", "sm120_certified_tc_cuda", KernelScope.LINEAR_GEMM, (("had_int4_w34b64_v1", ExecCodomain.MPP_I8), ("had_int6_w50b64_v1", ExecCodomain.MPP_I8), ("had_int8_w66b64_v1", ExecCodomain.MPP_I8)), ("bf16",), (17, 65536), False, True, derive_profile_cost("sm120_rtx5090", "had_int6_w50b64_v1", operand=HwOperand.I8), (QualityEvidence("gemma4_26b", kl_weight=0.0010, snr_db=31.9, source_provenance="bf16"),)),
        ImplementationProfile("sm120_tc_wcodec_gemm_bf16_v1", "sm120_rtx5090", "sm120_certified_tc_cuda", KernelScope.LINEAR_GEMM, (("had_int4_w34b64_v1", ExecCodomain.SIMD_GEMV), ("sel2_had_int4_w40b64_v1", ExecCodomain.SIMD_GEMV), ("sel2_had_int4_w40b64_v1", ExecCodomain.MPP_F16), ("had_int6_w50b64_v1", ExecCodomain.SIMD_GEMV), ("had_int8_w66b64_v1", ExecCodomain.SIMD_GEMV)), ("bf16",), (1, 65536), False, True, derive_profile_cost("sm120_rtx5090", "sel2_had_int4_w40b64_v1", operand=HwOperand.BF16), (QualityEvidence("gemma4_26b", kl_weight=0.0032, snr_db=21.6, source_provenance="bf16"),)),
        ImplementationProfile("sm120_tc_wcodec_gemm_nvfp4_v1", "sm120_rtx5090", "sm120_certified_tc_cuda", KernelScope.LINEAR_GEMM, (("had_int4_w34b64_v1", ExecCodomain.MPP_F16), ("had_int6_w50b64_v1", ExecCodomain.MPP_F16), ("nvfp4_2term_w_v1", ExecCodomain.MPP_F16), ("lut_27b_w_v1", ExecCodomain.MPP_F16)), ("bf16",), (1, 65536), False, True, derive_profile_cost("sm120_rtx5090", "nvfp4_2term_w_v1", operand=HwOperand.FP4), (QualityEvidence("gemma4_26b", kl_weight=0.0038, snr_db=20.8, source_provenance="bf16"),)),
        ImplementationProfile("sm120_tc_wcodec_gemm_f8f6f4_v1", "sm120_rtx5090", "sm120_certified_tc_cuda", KernelScope.LINEAR_GEMM, (("had_int4_w34b64_v1", ExecCodomain.MPP_F16), ("had_int6_w50b64_v1", ExecCodomain.MPP_F16), ("had_int8_w66b64_v1", ExecCodomain.MPP_F16), ("lut_27b_w_v1", ExecCodomain.MPP_F16)), ("bf16",), (1, 65536), False, True, derive_profile_cost("sm120_rtx5090", "had_int6_w50b64_v1", operand=HwOperand.FP8), (QualityEvidence("gemma4_26b", kl_weight=0.0014, snr_db=27.1, source_provenance="bf16"),)),
        ImplementationProfile("sm120_tc_fwht64_nvfp4_f32_v1", "sm120_rtx5090", "sm120_certified_tc_cuda", KernelScope.LINEAR_GEMM, (("nvfp4_w_v1", ExecCodomain.MPP_F16),), ("fp32", "bf16"), (1, 65536), False, True, derive_profile_cost("sm120_rtx5090", "nvfp4_w_v1", operand=HwOperand.FP4), (QualityEvidence("gemma4_26b", kl_weight=0.0045, snr_db=22.5, source_provenance="fp32"),)),
        ImplementationProfile("sm120_tc_keqv_had6_wmma_q8_v1", "sm120_rtx5090", "sm120_certified_tc_cuda", KernelScope.ATTN_GLOBAL, (("keqv_had6_v1", ExecCodomain.MPP_F16), ("keqv_bs46_v1", ExecCodomain.MPP_F16)), ("bf16",), (1, 65536), True, True, derive_profile_cost("sm120_rtx5090", "keqv_had6_v1", operand=HwOperand.BF16), (QualityEvidence("gemma4_26b", kl_kv=0.0015, snr_db=32.4, source_provenance="bf16"),)),
        ImplementationProfile("sm120_act_wire_comm_v1", "sm120_rtx5090", "sm120_certified_tc_cuda", KernelScope.ACT_COMM, (("bf16", ExecCodomain.MPP_F16), ("had_int8_wire_v1", ExecCodomain.MPP_I8), ("had_int6_wire_v1", ExecCodomain.MPP_I8), ("had_int4_wire_v1", ExecCodomain.MPP_I8), ("sel_top2_had_int6_wire_v1", ExecCodomain.MPP_F16), ("sel_top2_had_int4_wire_v1", ExecCodomain.MPP_F16), ("router_subspace_5b_v1", ExecCodomain.MPP_F16), ("router_subspace_7b_v1", ExecCodomain.MPP_F16)), ("fp32", "bf16"), (1, 65536), False, True, derive_profile_cost("sm120_rtx5090", "had_int8_wire_v1", link_gbps=80.0)),
        ImplementationProfile("m5_ultra_metal_msl_v1", "m5_ultra", "metal_msl", KernelScope.LINEAR_GEMM, _METAL_I8_PAIRS, ("fp32", "bf16", "fp16"), (1, 65536), True, False, derive_profile_cost("m5_ultra", "had_int8_w66b64_v1", operand=HwOperand.BF16, link_gbps=80.0)),
        ImplementationProfile("m5_max_metal_msl_v1", "m5_max", "metal_msl", KernelScope.LINEAR_GEMM, _METAL_I8_PAIRS, ("fp32", "bf16", "fp16"), (1, 65536), True, False, derive_profile_cost("m5_max", "had_int8_w66b64_v1", operand=HwOperand.BF16, link_gbps=80.0)),
        ImplementationProfile("m4_pro_metal_msl_v1", "m4_pro", "metal_msl", KernelScope.LINEAR_GEMM, _METAL_F16_PAIRS, ("fp32", "bf16", "fp16"), (1, 65536), True, False, derive_profile_cost("m4_pro", "had_int8_w66b64_v1", operand=HwOperand.BF16, link_gbps=80.0)),
        ImplementationProfile("m6_metal_msl_v1", "m6", "metal_msl", KernelScope.LINEAR_GEMM, _METAL_I8_PAIRS, ("fp32", "bf16", "fp16"), (1, 65536), True, False, derive_profile_cost("m6", "had_int8_w66b64_v1", operand=HwOperand.BF16, link_gbps=37.9)),
    )
}


def admit_codec_pair(
    canonical_id: str,
    exec_codomain: ExecCodomain,
    *,
    target: str = "sm120_rtx5090",
    require_fp32_native: bool = False,
) -> ImplementationProfile:
    if canonical_id not in CODEC_DEFINITIONS:
        raise NoFeasiblePlanError(f"Unknown canonical codec {canonical_id!r}")
    for profile in IMPLEMENTATION_PROFILES.values():
        if profile.target != target:
            continue
        if require_fp32_native and not profile.fp32_native:
            continue
        if (canonical_id, exec_codomain) in profile.admitted_pairs:
            return profile
    raise NoFeasiblePlanError(
        f"Codec pair ({canonical_id!r}, {exec_codomain.name}) is not admitted on "
        f"target={target!r} (require_fp32_native={require_fp32_native})"
    )


def admit_storage_codec_pair(
    codec: StorageCodec,
    exec_codomain: ExecCodomain,
    *,
    target: str = "sm120_rtx5090",
    require_fp32_native: bool = False,
) -> ImplementationProfile:
    canonical_id = STORAGE_CODEC_TO_CANONICAL.get(codec)
    if canonical_id is None:
        raise NoFeasiblePlanError(f"StorageCodec.{codec.name} has no canonical mapping for admission")
    return admit_codec_pair(canonical_id, exec_codomain, target=target, require_fp32_native=require_fp32_native)


# ---- Parametric Wire Codec Routing (folded from deleted codec.py) ----

CODEC_BF16 = 0
CODEC_HAD_INT8 = 1
CODEC_HAD_INT6_PK = 2
WORKLOAD_ACT = 0
WORKLOAD_KV = 1
DEEP_LAYER_KL_SCALE = 0.189


@dataclass(frozen=True)
class CodecSpec:
    codec_id: int
    name: str
    bpe_inf: float
    hdr_bytes_fixed: float
    enc_gbps_bf16: float
    dec_gbps_bf16: float
    sw_red_gbps_bf16: float
    alpha_enc_us: float
    alpha_dec_us: float
    kl_act: float
    kl_kv: float
    requires_aot: bool
    in_switch_op: int | None = None


@dataclass(frozen=True)
class CodecPolicy:
    mode: str = "sync"
    workload: int = WORKLOAD_ACT
    max_kl: float = 0.01
    layer_idx: int | None = None
    n_layers: int | None = None
    allow_aot: bool = False
    allow_error_feedback: bool = False
    preserve_bos: bool = True
    require_in_switch_reduce: bool = False
    force_codec: int | None = None


@dataclass(frozen=True)
class CodecRouteDecision:
    codec_id: int
    codec_name: str
    mode: str
    bpe: float
    wire_ratio: float
    num_chunks: int
    preserve_bos: bool
    predicted_us: float
    wire_op: int


_WIRE_STRUCTURES: tuple[tuple[int, str, CodecStructure, float, float, float, int | None], ...] = (
    (CODEC_BF16, "bf16", CodecStructure(bpe_payload=16.0, unpack_ops_by_operand=((HwOperand.BF16, 0.0),)), 1.0, 0.0, 0.0, RED_SUM_F16),
    (CODEC_HAD_INT8, "had_int8", CodecStructure(bpe_payload=8.5, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 1.0), (HwOperand.BF16, 2.5)), pack_ops_per_elem=3.0, supports_had_passthrough=True, load_efficiency=0.98, store_efficiency=0.95), 0.78, 0.00103, 0.00083, RED_SUM_HAD_I8),
    (CODEC_HAD_INT6_PK, "had_int6_pk", CodecStructure(bpe_payload=6.5, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 4.5), (HwOperand.BF16, 5.5)), pack_ops_per_elem=7.0, supports_had_passthrough=True, load_efficiency=0.95, store_efficiency=0.88), 0.18, 0.00420, 0.00150, RED_SUM_HAD_I6),
)


def build_wire_codec_table(target: str | NodeArch = "m5_max", *, sw_base_gbps: float = 45.0) -> tuple[CodecSpec, ...]:
    node = get_node_arch(target)
    specs: list[CodecSpec] = []
    for cid, name, st, sw_frac, kl_act, kl_kv, sw_op in _WIRE_STRUCTURES:
        enc_g, dec_g = derive_codec_bw(node, st, basis_hoisted=False)
        a_enc = 0.0 if cid == CODEC_BF16 else round(node.launch_alpha_us + (0.8 if st.basis_ops_per_elem > 0 else 0.0), 2)
        a_dec = 0.0 if cid == CODEC_BF16 else round(node.launch_alpha_us + (0.8 if st.basis_ops_per_elem > 0 else 0.0), 2)
        specs.append(CodecSpec(cid, name, st.bpe_payload, st.header_bytes_fixed, enc_g, dec_g, round(sw_base_gbps * sw_frac, 2), a_enc, a_dec, kl_act, kl_kv, st.requires_aot, sw_op))
    return tuple(specs)


def codec_time_us(
    spec: CodecSpec, nbytes_bf16: int, link_gbps: float,
    slack_us: float = 0.0, pipelined_rx: bool = False, in_switch_reduce: bool = False, rtt_us: float = 0.0,
) -> float:
    bf16_b = float(nbytes_bf16)
    t_enc = (spec.alpha_enc_us + (bf16_b / (spec.enc_gbps_bf16 * 1e9)) * 1e6) if spec.enc_gbps_bf16 > 0.0 else 0.0
    t_dec = (spec.alpha_dec_us + (bf16_b / (spec.dec_gbps_bf16 * 1e9)) * 1e6) if spec.dec_gbps_bf16 > 0.0 else 0.0
    t_wire = ((spec.hdr_bytes_fixed + bf16_b * (spec.bpe_inf / 16.0)) / (max(link_gbps, 1.0) * 1e9 / 8.0)) * 1e6
    if in_switch_reduce and spec.sw_red_gbps_bf16 > 0.0:
        t_wire = max(t_wire, (bf16_b / (spec.sw_red_gbps_bf16 * 1e9)) * 1e6)
    exp_enc = max(0.0, t_enc - slack_us)
    return rtt_us + exp_enc + (max(t_wire, t_dec) if pipelined_rx else (t_wire + t_dec))


def select_codec_route(
    nbytes_bf16: int, link_gbps: float, policy: CodecPolicy,
    *, slack_us: float = 0.0, base_op: int = RED_NONE, table: tuple[CodecSpec, ...] | None = None,
    node: str | NodeArch | None = None, rtt_us: float | None = None, doorbell_alpha_us: float | None = None,
) -> CodecRouteDecision:
    if policy.mode not in ("sync", "async"):
        raise ValueError(f"mode must be 'sync' or 'async', got {policy.mode!r}")
    eff_table = table if table is not None else build_wire_codec_table(node if node is not None else "m6")
    by_id = {c.codec_id: c for c in eff_table}
    if rtt_us is None or doorbell_alpha_us is None:
        from .hardware_model import DmaDriverCaps

        live = DmaDriverCaps.from_live_mesh0()
        eff_rtt = float(rtt_us) if rtt_us is not None else float(live.hop_alpha_us) * 2.0
        eff_db = float(doorbell_alpha_us) if doorbell_alpha_us is not None else float(live.doorbell_alpha_us)
    else:
        eff_rtt, eff_db = float(rtt_us), float(doorbell_alpha_us)
    link_Bps = max(link_gbps, 1.0) * 1e9 / 8.0
    pipelined = policy.mode == "async"
    early = (
        policy.layer_idx is not None and policy.n_layers is not None
        and policy.n_layers >= 6 and policy.layer_idx < (policy.n_layers // 3)
    )

    def _op(spec: CodecSpec) -> int:
        if base_op in (RED_SUM_F32, RED_SUM_F16, RED_SUM_HAD_I8, RED_SUM_HAD_I6) and spec.codec_id != CODEC_BF16 and spec.in_switch_op is not None:
            return spec.in_switch_op
        return base_op

    def _chunks(spec: CodecSpec) -> int:
        if not pipelined or spec.codec_id == CODEC_BF16 or nbytes_bf16 < 32768:
            return 1
        t_w = ((spec.hdr_bytes_fixed + float(nbytes_bf16) * (spec.bpe_inf / 16.0)) / link_Bps) * 1e6
        return 4 if (t_w * 0.5 > max(0.05, eff_db) * 3.0 and (nbytes_bf16 // 4) >= 4096) else 1

    if policy.force_codec is not None:
        spec = by_id[policy.force_codec]
        t = codec_time_us(spec, nbytes_bf16, link_gbps, slack_us if pipelined else 0.0, pipelined, policy.require_in_switch_reduce, eff_rtt)
        return CodecRouteDecision(spec.codec_id, spec.name, policy.mode, spec.bpe_inf, spec.bpe_inf / 16.0, _chunks(spec), policy.preserve_bos and spec.codec_id != CODEC_BF16, round(t, 3), _op(spec))
    if policy.workload == WORKLOAD_ACT and early and policy.max_kl <= 0.015 and not policy.allow_error_feedback:
        raw_us = eff_rtt + (float(nbytes_bf16) / link_Bps) * 1e6
        return CodecRouteDecision(CODEC_BF16, "bf16", policy.mode, 16.0, 1.0, 1, False, round(raw_us, 3), base_op)
    kl_scale = DEEP_LAYER_KL_SCALE if (policy.workload == WORKLOAD_ACT and policy.layer_idx is not None and not early) else 1.0
    best, best_t = by_id[CODEC_BF16], math.inf
    for spec in eff_table:
        if policy.require_in_switch_reduce and (spec.in_switch_op is None or spec.sw_red_gbps_bf16 <= 0.0):
            continue
        if spec.requires_aot and not policy.allow_aot:
            continue
        kl = (spec.kl_act if policy.workload == WORKLOAD_ACT else spec.kl_kv) * kl_scale
        if not policy.allow_error_feedback and kl > policy.max_kl:
            continue
        t = codec_time_us(spec, nbytes_bf16, link_gbps, slack_us if pipelined else 0.0, pipelined, policy.require_in_switch_reduce, eff_rtt)
        if t < best_t:
            best, best_t = spec, t
    return CodecRouteDecision(best.codec_id, best.name, policy.mode, best.bpe_inf, best.bpe_inf / 16.0, _chunks(best), policy.preserve_bos and best.codec_id != CODEC_BF16, round(best_t, 3), _op(best))


select_wire_codec = select_codec_route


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
# 3. Inductive CodecExpr ADT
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
    AtomKind.FP4_E2M1: CodecStructure(bpe_payload=4.50, block_elems=16, k_align=64, unpack_ops_by_operand=((HwOperand.FP4, 0.5), (HwOperand.BF16, 3.0)), pack_ops_per_elem=4.0),
    AtomKind.FP8_E4M3: CodecStructure(bpe_payload=8.25, block_elems=32, k_align=64, unpack_ops_by_operand=((HwOperand.FP8, 0.5), (HwOperand.BF16, 2.0)), pack_ops_per_elem=2.0),
    AtomKind.LUT4_16: CodecStructure(bpe_payload=4.25, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.BF16, 3.5), (HwOperand.F16, 3.5)), sram_lut_bytes=64, requires_aot=True, supports_had_passthrough=True),
    AtomKind.RVQ_27B: CodecStructure(bpe_payload=3.75, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.BF16, 3.0),), sram_lut_bytes=4096, requires_aot=True),
    AtomKind.ZERO: CodecStructure(bpe_payload=0.0, block_elems=1, k_align=1, unpack_ops_by_operand=((HwOperand.I8, 0.0), (HwOperand.BF16, 0.0))),
}


@dataclass(frozen=True)
class CodecAtom(_MicroIRMixin):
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
        return f"{self.kind.value}{suf}{'^T' if self.is_adjoint else ''}"

    def with_rounding(self, mode: RoundingMode) -> CodecAtom:
        return replace(self, rounding=mode)

    def codec_structure(self) -> CodecStructure:
        return _ATOM_STRUCTURES.get(
            self.kind,
            CodecStructure(bpe_payload=self.bpe, block_elems=64, k_align=64, unpack_ops_by_operand=((HwOperand.BF16, 1.0),)),
        )


ATOM_WIRE_BF16 = CodecAtom(AtomKind.BF16, 16.00, 48.0, 0.0, ExecCodomain.MPP_F16, False)
ATOM_FP32 = CodecAtom(AtomKind.FP32, 32.00, 140.0, 0.0, ExecCodomain.SIMD_GEMV, False)
ATOM_INT8 = CodecAtom(AtomKind.INT8, 8.25, 45.8, 0.000562, ExecCodomain.MPP_I8)
ATOM_INT6 = CodecAtom(AtomKind.INT6, 6.25, 34.5, 0.007092, ExecCodomain.MPP_I8)
ATOM_INT4 = CodecAtom(AtomKind.INT4, 4.25, 21.7, 0.115249, ExecCodomain.MPP_I8)
ATOM_LUT4_16 = CodecAtom(AtomKind.LUT4_16, 4.25, 24.6, 0.032000, ExecCodomain.MPP_F16, True)
ATOM_RVQ_27B = CodecAtom(AtomKind.RVQ_27B, 3.75, 21.2, 0.055000, ExecCodomain.ADC_LUT, False)
ATOM_FP8_E4M3 = CodecAtom(AtomKind.FP8_E4M3, 8.25, 33.2, 0.007179, ExecCodomain.MPP_F16, False)
ATOM_FP4_E2M1 = CodecAtom(AtomKind.FP4_E2M1, 4.50, 22.6, 0.106946, ExecCodomain.MPP_F16, False)
ATOM_ZERO = CodecAtom(AtomKind.ZERO, 0.0, 140.0, 0.0, ExecCodomain.MPP_I8, True)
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

    @property
    def exec_codomain(self) -> ExecCodomain:
        return ExecCodomain.MPP_I8 if self.codebook_codomain == "int8" else ExecCodomain.MPP_F16

    def codec_structure(self) -> CodecStructure:
        unpack_i8 = 1.2 + 0.35 * float(self.stages) + (0.8 if self.entropy_wrap else 0.0)
        lut_b = self.lut_entries * self.group_dim * self.stages * (1 if self.codebook_codomain == "int8" else 4)
        return CodecStructure(
            bpe_payload=self.effective_rate_bpe, block_elems=self.block_size, k_align=self.block_size,
            basis_ops_per_elem=18.0,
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
    error_feedback: bool = False
    is_adjoint: bool = False

    def label(self) -> str:
        return f"Wire{'^T' if self.is_adjoint else ''}({self.payload.label()}@{self.link_gbs:.1f}GB/s)"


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
    gauges, bases, wraps, seq = [], [], [], []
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


# ============================================================================
# 4. Compositional Catamorphisms (BPE, Operator Moments, Latency)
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
                for i, v in enumerate(_leaf_moments(s.codec, partner_bases=partner_bases)):
                    acc[i] += w * v
        return (acc[0], acc[1], acc[2], acc[3])
    if isinstance(expr, SubspaceSplitSum):
        f = min(1.0, float(expr.rank_r) / max(1.0, float(expr.k_total)))
        bs, es, _, ls = _leaf_moments(expr.subspace, partner_bases=partner_bases)
        bc, ec, rc, lc = _leaf_moments(expr.complement, partner_bases=partner_bases)
        return (f * bs + (1.0 - f) * bc * 0.25, f * es + (1.0 - f) * ec, rc * 0.25, f * ls + (1.0 - f) * lc * 0.20)
    if isinstance(expr, ResidualCode):
        bb, eb, rb, lb = _leaf_moments(expr.base, partner_bases=partner_bases)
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
        _, eb, _, _ = _leaf_moments(expr.base)
        bc, ec, _, lc = _leaf_moments(expr.carry)
        sb = math.sqrt(max(eb, 1e-12))
        return (bc * sb, eb * ec, 0.0, lc * sb)
    if isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        bh, eh, rh, lh = _leaf_moments(expr.hot)
        bc, ec, rc, lc = _leaf_moments(expr.cold)
        sc = 0.65 if expr.preserve_sink >= 4 else 1.0
        return (hf * bh + (1.0 - hf) * bc * sc, hf * eh + (1.0 - hf) * ec, min(0.05, hf * rh + (1.0 - hf) * rc * 0.5), hf * lh + (1.0 - hf) * lc * sc)
    if isinstance(expr, WireCodecExpr):
        bp, ep, rp, lp = _leaf_moments(expr.payload)
        return (bp * 0.35, ep * 0.65, 0.0, lp * 0.30) if expr.error_feedback else (bp, ep, rp, lp)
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


def _codec_expr_structure(expr: CodecExpr) -> CodecStructure:
    if isinstance(expr, DiagonalGauge):
        return _codec_expr_structure(expr.inner)
    if isinstance(expr, (CodecAtom, StreamLutCode)):
        return expr.codec_structure()
    if isinstance(expr, OrthoWrap):
        b = _codec_expr_structure(expr.inner)
        return replace(b, basis_ops_per_elem=18.0 if expr.basis.is_hadamard else b.basis_ops_per_elem, supports_had_passthrough=expr.basis.is_hadamard or b.supports_had_passthrough)
    if isinstance(expr, SparseOutlierSplit):
        b = _codec_expr_structure(expr.bulk)
        ex = 1.5 * float(expr.k_outliers)
        return replace(
            b, bpe_payload=effective_bpe(expr), block_elems=expr.block_size, k_align=expr.block_size,
            unpack_ops_by_operand=tuple((op, ops + ex) for op, ops in b.unpack_ops_by_operand),
            pack_ops_per_elem=b.pack_ops_per_elem + 3.0 * float(expr.k_outliers),
            load_efficiency=max(0.82, b.load_efficiency - 0.04), store_efficiency=max(0.80, b.store_efficiency - 0.05),
        )
    return CodecStructure(bpe_payload=effective_bpe(expr))


def evaluate_codec_expr(
    expr: CodecExpr, *, channel_energies: Sequence[float] | None = None,
    tensor_moments: TensorMoments | None = None, partner_bases: Sequence[OrthoBasis] | None = None,
    m: int = 8, n: int = 4096, k: int = 4096, bw_gbs: float | None = None,
    node_arch: str | NodeArch = M5_ULTRA_NODE, basis_hoisted: bool = True,
    depth_L: int = 3, temperature: float = 0.7,
) -> tuple[float, float, float, float]:
    node = get_node_arch(node_arch)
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
            sub,
            channel_energies=ce,
            m=m,
            n=n,
            k=k_val,
            bw_gbs=bw_gbs,
            node_arch=node,
            basis_hoisted=bh,
            depth_L=depth_L,
            temperature=temperature,
        )[3]

    if isinstance(expr, DiagonalGauge):
        t_in = _sub_t(expr.inner, ce=channel_energies)
        t_us = t_in if expr.folded_into_norm else (t_in + node.launch_alpha_us + (float(m) * float(k) * 4.0 / (eff_bw * 1e9)) * 1e6)
    elif isinstance(expr, BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        n_act = len(active)
        t_us = (
            sum(node.launch_alpha_us + (float(m) * float(s.width) * 4.0 / (eff_bw * 1e9)) * 1e6 for s in active)
            + float(n_act - 1) * (node.launch_alpha_us + (float(m) * float(n) * 6.0 / (eff_bw * 1e9)) * 1e6)
        ) if n_act > 1 else 0.0
        for s in active:
            t_us += _sub_t(s.codec, k_val=s.width, bh=n_act == 1 and basis_hoisted)
    elif isinstance(expr, SubspaceSplitSum):
        t_c = _sub_t(expr.complement)
        st = _codec_expr_structure(expr.subspace)
        t_us = t_c + derive_local_linear_cost(node, st, m, expr.rank_r, k, basis_hoisted=True).time_us + derive_local_linear_cost(node, st, m, n, expr.rank_r, basis_hoisted=True).time_us
    elif isinstance(expr, ResidualCode):
        t_b = _sub_t(expr.base)
        if expr.rank_r > 0:
            st = _codec_expr_structure(expr.residual)
            t_us = t_b + derive_local_linear_cost(node, st, m, expr.rank_r, k, basis_hoisted=True).time_us + derive_local_linear_cost(node, st, m, n, expr.rank_r, basis_hoisted=True).time_us
        else:
            t_us = t_b + _sub_t(expr.residual)
    elif isinstance(expr, RecurrentCarryCodec):
        t_us = node.launch_alpha_us + (float(m) * float(k) * (mom.bpe / 8.0) * 2.0 / (eff_bw * 1e9)) * 1e6
    elif isinstance(expr, KVCacheCodec):
        hf = expr.hot_fraction
        tot_e = float(m) * float(expr.effective_seq_len) * float(n) * float(k) * 2.0 * expr.effective_storage_factor
        _, hbw = derive_codec_bw(node, _codec_expr_structure(expr.hot), basis_hoisted=expr.basis_hoisted_qk)
        _, cbw = derive_codec_bw(node, _codec_expr_structure(expr.cold), basis_hoisted=expr.basis_hoisted_qk)
        t_us = node.launch_alpha_us + (hf * tot_e * 2.0 / ((hbw or eff_bw) * 1e9) + (1.0 - hf) * tot_e * 2.0 / ((cbw or eff_bw) * 1e9)) * 1e6
    elif isinstance(expr, WireCodecExpr):
        ps = _codec_expr_structure(expr.payload)
        bf16_b = float(m) * float(n) * 2.0
        wire_b = ps.header_bytes_fixed + float(m) * float(n) * (mom.bpe / 8.0)
        enc_g, dec_g = derive_codec_bw(node, ps, basis_hoisted=basis_hoisted)
        t_enc = 0.0 if mom.bpe >= 16.0 else (node.launch_alpha_us + (bf16_b / (max(enc_g, 1.0) * 1e9)) * 1e6)
        t_dec = 0.0 if mom.bpe >= 16.0 else (node.launch_alpha_us + (bf16_b / (max(dec_g, 1.0) * 1e9)) * 1e6)
        t_wire = (wire_b / (max(expr.link_gbs, 0.1) * 1e9)) * 1e6
        t_us = expr.latency_us + t_enc + (max(t_wire, t_dec) if expr.pipelined else (t_wire + t_dec))
    else:
        t_us = derive_local_linear_cost(node, _codec_expr_structure(expr), m, n, k, basis_hoisted=basis_hoisted).time_us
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


def descriptor_from_storage_codec(codec: StorageCodec | int, depth_idx: int = 0) -> CodecDescriptor:
    if isinstance(codec, int) and (codec & CODEC_DESC_MAGIC):
        return CodecDescriptor.unpack_u32(codec)
    sc = StorageCodec(int(codec))
    wr = int(depth_idx) & 0x3F
    if sc == StorageCodec.BF16:
        return CodecDescriptor(AtomId.BF16, ScaleFmt.NONE, BasisKind.IDENTITY, 0, 0, SparseDtype.BF16, LutKind.NONE)
    if sc == StorageCodec.HAD_INT4:
        return CodecDescriptor(AtomId.INT4_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
    if sc == StorageCodec.SEL2_HAD_INT4:
        return CodecDescriptor(AtomId.INT4_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr, sparse_k=2)
    if sc == StorageCodec.HAD_INT6:
        return CodecDescriptor(AtomId.INT6_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
    if sc == StorageCodec.SEL2_HAD_INT6:
        return CodecDescriptor(AtomId.INT6_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr, sparse_k=2)
    if sc == StorageCodec.HAD_INT8:
        return CodecDescriptor(AtomId.INT8_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
    if sc == StorageCodec.LUT4_16:
        return CodecDescriptor(AtomId.LUT4_16, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr, lut_kind=LutKind.LUT16_F32)
    if sc == StorageCodec.NVFP4:
        return CodecDescriptor(AtomId.FP4_E2M1, ScaleFmt.BLK16_FP8_E4M3, BasisKind.IDENTITY, 0, lut_kind=LutKind.NVFP4_GSCALE)
    if sc == StorageCodec.MXFP8:
        return CodecDescriptor(AtomId.FP8_E4M3, ScaleFmt.BLK32_E8M0, BasisKind.IDENTITY, 0)
    if sc == StorageCodec.INT4_RHT_ZP:
        return CodecDescriptor(AtomId.INT4_ASYM_ZP, ScaleFmt.BLK64_FP16_ZP, BasisKind.RHT64, wr)
    if sc == StorageCodec.RVQ_27B:
        return CodecDescriptor(AtomId.RVQ_27B, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
    if sc == StorageCodec.ROUTER_SUBSPACE_4B:
        return CodecDescriptor(AtomId.INT4_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
    if sc == StorageCodec.ROUTER_SUBSPACE_6B:
        return CodecDescriptor(AtomId.INT6_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, wr)
    if sc == StorageCodec.ZERO:
        return CodecDescriptor(AtomId.ZERO, ScaleFmt.NONE, BasisKind.IDENTITY, 0)
    if sc == StorageCodec.STREAM_LUT_I8:
        return CodecDescriptor(AtomId.STREAM_LUT_I8, ScaleFmt.PER_ROW_FP32, BasisKind.FWHT64, wr, lut_kind=LutKind.LUT_I8_SRAM)
    return CodecDescriptor(AtomId.STREAM_LUT_I8, ScaleFmt.PER_ROW_FP32, BasisKind.FWHT64, wr, sparse_k=2, lut_kind=LutKind.LUT_I8_SRAM)


def descriptor_to_storage_codec(desc: CodecDescriptor) -> StorageCodec | None:
    if desc.atom == AtomId.ZERO:
        return StorageCodec.ZERO
    if desc.atom == AtomId.STREAM_LUT_I8 or desc.scale_fmt == ScaleFmt.PER_ROW_FP32:
        return None
    if desc.sparse_k == 0 and desc.basis == BasisKind.IDENTITY:
        return {
            AtomId.BF16: StorageCodec.BF16,
            AtomId.FP4_E2M1: StorageCodec.NVFP4,
            AtomId.FP8_E4M3: StorageCodec.MXFP8,
        }.get(desc.atom)
    if desc.sparse_k == 0 and desc.basis == BasisKind.FWHT64:
        return {
            AtomId.INT4_SYM: StorageCodec.HAD_INT4,
            AtomId.INT6_SYM: StorageCodec.HAD_INT6,
            AtomId.INT8_SYM: StorageCodec.HAD_INT8,
            AtomId.LUT4_16: StorageCodec.LUT4_16,
            AtomId.RVQ_27B: StorageCodec.RVQ_27B,
        }.get(desc.atom)
    if desc.sparse_k == 2 and desc.sparse_dt == SparseDtype.BF16 and desc.basis == BasisKind.FWHT64:
        return {
            AtomId.INT4_SYM: StorageCodec.SEL2_HAD_INT4,
            AtomId.INT6_SYM: StorageCodec.SEL2_HAD_INT6,
        }.get(desc.atom)
    return None


def lower_atom_to_storage_codec(expr: CodecExpr) -> StorageCodec | None:
    desc = lower_expr_to_descriptor(expr)
    return descriptor_to_storage_codec(desc) if desc is not None else None


def project_wire_codec_expr(expr: CodecExpr) -> tuple[str, str, float, int]:
    payload = expr.payload if isinstance(expr, WireCodecExpr) else expr
    unw = unwrap_codec_transforms(payload)
    basis = next(
        ("fwht64" if b.is_hadamard else "rht64" for b in unw.ortho_bases if b.is_hadamard or b.kind == OrthoKind.ROTATION),
        "id",
    )
    core = unw.core
    if isinstance(core, CodecAtom):
        if basis == "fwht64":
            name = {AtomKind.INT8: "had8", AtomKind.INT6: "had6_pk", AtomKind.INT4: "had4"}.get(core.kind, f"had_{core.kind.value}")
        else:
            name = "nvfp4" if core.kind == AtomKind.FP4_E2M1 else core.kind.value
        blk = {AtomKind.BF16: 1, AtomKind.FP32: 1, AtomKind.ZERO: 1, AtomKind.FP4_E2M1: 16, AtomKind.FP8_E4M3: 32}.get(core.kind, 64)
    else:
        name = payload.label()
        blk = max(1, int(core.block_size)) if isinstance(core, (StreamLutCode, SparseOutlierSplit)) else (64 if basis != "id" else 1)
    return name, basis, float(effective_bpe(expr)), blk


_WIRE_NAME_ATOMS: dict[str, CodecAtom] = {
    "bf16": ATOM_WIRE_BF16, "bfloat16": ATOM_WIRE_BF16, "fp32": ATOM_FP32, "f32": ATOM_FP32, "float32": ATOM_FP32,
    "raw_u8": ATOM_INT8, "int8": ATOM_INT8, "i8": ATOM_INT8, "had8": ATOM_INT8, "had8_gather": ATOM_INT8, "had_int8": ATOM_INT8, "had_int8_wire_v1": ATOM_INT8,
    "int6": ATOM_INT6, "i6": ATOM_INT6, "had6": ATOM_INT6, "had6_pk": ATOM_INT6, "had_int6": ATOM_INT6, "had_int6_pk": ATOM_INT6, "had_int6_wire_v1": ATOM_INT6,
    "int4": ATOM_INT4, "i4": ATOM_INT4, "had4": ATOM_INT4, "had_int4": ATOM_INT4,
    "fp8": ATOM_FP8_E4M3, "fp8_e4m3": ATOM_FP8_E4M3, "mxfp8": ATOM_FP8_E4M3, "had_fp8": ATOM_FP8_E4M3,
    "nvfp4": ATOM_FP4_E2M1, "nvfp4_wire_v1": ATOM_FP4_E2M1, "nvfp4_pk": ATOM_FP4_E2M1, "fp4": ATOM_FP4_E2M1, "fp4_e2m1": ATOM_FP4_E2M1,
    "lut4": ATOM_LUT4_16, "lut4_16": ATOM_LUT4_16, "rvq_27b": ATOM_RVQ_27B, "rvq27b": ATOM_RVQ_27B,
}


def infer_wire_codec_expr(name: str, bits_per_elem: float, basis: str) -> CodecExpr:
    key, bkey = name.strip().lower(), basis.strip().lower()
    if key in ("zero", "null", "atom_zero") or bits_per_elem == 0.0:
        return ATOM_ZERO
    core: CodecExpr = _WIRE_NAME_ATOMS.get(
        key,
        ATOM_ZERO if bits_per_elem <= 0.0 else (ATOM_INT4 if bits_per_elem <= 4.5 else (ATOM_INT6 if bits_per_elem <= 6.5 else (ATOM_INT8 if bits_per_elem <= 8.5 else (ATOM_WIRE_BF16 if bits_per_elem <= 16.0 else ATOM_FP32)))),
    )
    if bkey in ("fwht64", "had64", "fwht"):
        return OrthoWrap(RAD_FWHT64_BASIS, core)
    if bkey in ("rht64", "rot", "rotation"):
        return OrthoWrap(OrthoBasis(OrthoKind.ROTATION, axis=-1, block_size=64), core)
    return core


def resolve_wire_codec_fields(
    name: str, bits_per_elem: float, basis: str, codec_expr: CodecExpr | None
) -> tuple[str, str, float, CodecExpr]:
    if codec_expr is not None:
        dn, db, dbpe, _ = project_wire_codec_expr(codec_expr)
        return dn, (basis or db), (bits_per_elem if bits_per_elem >= 0.0 else dbpe), codec_expr
    eb = basis or "fwht64"
    inf = infer_wire_codec_expr(name, bits_per_elem, eb)
    return name, eb, (bits_per_elem if bits_per_elem >= 0.0 else float(effective_bpe(inf))), inf


# ============================================================================
# 6. Synthesis, Target Resolution, Adjoint, and Monoid Homomorphism Algebra
# ============================================================================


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
    node, kt, nt = get_node_arch(node_arch), int(k), int(n)
    energies = [float(v) ** 2 for v in channel_norms] if (channel_norms is not None and len(channel_norms) == kt) else [10.0 / ((i + 1) ** 1.15) for i in range(kt)]
    ranked_asc = tuple(sorted(range(kt), key=lambda i: energies[i]))
    basis = antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
    rm = RoundingMode.LDLQ_HESSIAN if allow_ldlq else RoundingMode.RTN
    wrap = (lambda e: DiagonalGauge(e, 0.5, True)) if allow_diagonal_gauge else (lambda e: e)
    fwht_i4, fwht_i6, fwht_i8 = wrap(OrthoWrap(basis, ATOM_INT4.with_rounding(rm))), wrap(OrthoWrap(basis, ATOM_INT6.with_rounding(rm))), wrap(OrthoWrap(basis, ATOM_INT8.with_rounding(rm)))
    fwht_lut4, g_fp4, g_fp8 = wrap(OrthoWrap(basis, ATOM_LUT4_16.with_rounding(rm))), wrap(ATOM_FP4_E2M1.with_rounding(rm)), wrap(ATOM_FP8_E4M3.with_rounding(rm))
    hp = g_fp8 if node.supports_mma(HwOperand.FP8) else fwht_i8
    sel2_i4, sel2_i6, sel2_lut4 = SparseOutlierSplit(2, 64, hp, fwht_i4), SparseOutlierSplit(2, 64, hp, fwht_i6), SparseOutlierSplit(2, 64, hp, fwht_lut4)

    cands: list[CodecExpr] = [sel2_i6, sel2_i4]
    if allow_lut_atoms:
        cands.append(sel2_lut4)
    if kt < 64:
        cands.extend([fwht_i8, fwht_i6, g_fp8, g_fp4, fwht_i4] + ([fwht_lut4] if allow_lut_atoms else []))
    if allow_residual_code and min(nt, kt) >= 128:
        for base_c in ([g_fp4, fwht_i4, fwht_i6] + ([fwht_lut4] if allow_lut_atoms else [])):
            for r in (16, 32):
                if r * 4 < min(nt, kt):
                    cands.append(ResidualCode(base_c, ATOM_INT8, r, nt, kt, True))
        if allow_two_term_residual:
            cands.extend((ResidualCode(g_fp4, g_fp4, 0, nt, kt, True), ResidualCode(fwht_i4, fwht_i4, 0, nt, kt, True)))
    if allow_subspace_split and kt >= 256:
        for r in (16, 32, 64):
            if r * 8 <= kt:
                for comp in ([fwht_i4, sel2_i4, fwht_i6, g_fp4] + ([fwht_lut4] if allow_lut_atoms else [])):
                    cands.append(SubspaceSplitSum(r, kt, hp, comp))
    if kt >= 128 and (kt % 64) == 0:
        bulks: list[CodecExpr] = [fwht_i4, sel2_i4, fwht_i6, sel2_i6, g_fp4] + ([fwht_lut4] if allow_lut_atoms else [])
        mids: tuple[CodecExpr, ...] = (fwht_i6, sel2_i6, g_fp8, fwht_i8)
        for k_hp in sorted({w for w in (0, 16, 32, 64, 128) if w < kt}):
            rem = kt - k_hp
            for mf in (0.0, 0.0625, 0.125, 0.25):
                k_mid = (int(rem * mf) // 64) * 64
                k_bulk = ((rem - k_mid) // 64) * 64
                k_hpe = kt - k_bulk - k_mid
                if k_bulk <= 0 or (k_mid == 0 and k_hpe == 0):
                    continue
                for bc in bulks:
                    if k_mid == 0 and k_hpe > 0:
                        cands.append(BlockSplitSum((BlockStratum("bulk", k_bulk, bc), BlockStratum("hp", k_hpe, hp)), ranked_asc, kt))
                    elif k_mid > 0:
                        for mc in mids:
                            if effective_bpe(mc) > effective_bpe(bc):
                                strata = (BlockStratum("bulk", k_bulk, bc), BlockStratum("mid", k_mid, mc)) + ((BlockStratum("hp", k_hpe, hp),) if k_hpe > 0 else ())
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
        return replace(expr, payload=adjoint_codec_expr(expr.payload), is_adjoint=not expr.is_adjoint)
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


__all__ = [
    "ALG_C0_COMM", "ATOM_FP32", "ATOM_FP4_E2M1", "ATOM_FP8_E4M3", "ATOM_INT4", "ATOM_INT6",
    "ATOM_INT8", "ATOM_LUT4_16", "ATOM_RVQ_27B", "ATOM_WIRE_BF16", "ATOM_ZERO", "AtomId",
    "AtomKind", "BasisKind", "BlockSplitSum", "BlockStratum", "CODEC_BF16", "CODEC_DEFINITIONS",
    "CODEC_DESC_MAGIC", "CODEC_HAD_INT6_PK", "CODEC_HAD_INT8", "CodecAtom", "CodecDefinition",
    "CodecDescriptor", "CodecExpr", "CodecPolicy", "CodecRouteDecision", "CodecSpec",
    "CodecSynthesisResult", "CollectiveEffect", "CostParams", "DEFAULT_MINIMAL_ACT_CODEC",
    "DEFAULT_MINIMAL_WEIGHT_CODEC", "DYADIC_LUT2_I8", "DataDomain", "DiagonalGauge",
    "EffectSpec", "EquivalenceWitness", "ExecCodomain", "IDENTITY_BASIS",
    "IMPLEMENTATION_PROFILES", "ImplementationProfile", "KVCacheCodec", "KVViewMode", "KVViewSpec",
    "KernelScope", "LoweringCertificate", "LutKind", "MemScope", "NoFeasiblePlanError",
    "NumericalProvenance", "NumericsContract", "OperatorMoments", "OrthoBasis", "OrthoKind",
    "OrthoWrap", "QualityEvidence", "RAD_FWHT64_BASIS", "RecurrentCarryCodec", "ResidualCode",
    "RoundingMode", "STORAGE_CODEC_STRUCTURES", "STORAGE_CODEC_TO_CANONICAL", "ScaleFmt",
    "ShardSpec", "SparseDtype", "SparseOutlierSplit", "StorageCodec", "StreamLutCode",
    "SubspaceSplitSum", "TensorMoments", "UnwrappedCodecExpr", "WORKLOAD_ACT", "WORKLOAD_KV",
    "WireCodecExpr", "WorkloadContract", "adjoint_codec_expr", "admit_codec_pair",
    "admit_storage_codec_pair", "antithetic_fwht64_basis", "build_wire_codec_table",
    "can_absorb_ortho_into_weight", "codec_time_us", "derive_profile_cost",
    "descriptor_from_storage_codec", "descriptor_to_codec_expr", "descriptor_to_storage_codec",
    "effective_bpe", "effects_conflict", "evaluate_codec_expr",
    "evaluate_operator_moments", "infer_wire_codec_expr", "is_homomorphic_for_monoid",
    "is_ortho_invariant_op", "lower_atom_to_storage_codec", "lower_expr_to_descriptor", "lower_to_micro_ir",
    "make_default_minimal_act_codec", "make_default_minimal_weight_codec",
    "project_wire_codec_expr", "recover_walsh_row64", "resolve_target_node",
    "resolve_wire_codec_fields", "select_codec_route", "select_wire_codec",
    "synthesize_codec_expr", "unwrap_codec_transforms", "verify_antithetic_pair_correlation",
    "walsh_row_mask64",
]
