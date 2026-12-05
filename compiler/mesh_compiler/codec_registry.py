# SPDX-License-Identifier: Apache-2.0
# Canonical 3-Record Codec Authority & Checked 4-Table ABI Registry for MeshIR.
#
# Preserves legacy C/CUDA binary enum integers across all 4 ABI namespaces:
#   - "mesh_wcodec_h"        (dox/mesh/rdma/mesh-wcodec.h)
#   - "sm120_wcodec_cu"      (sm120-chudlets/fabric/cuda/sm120_wcodec_gemm.cu)
#   - "sm120_wcodec_wire_cu" (sm120-chudlets/fabric/cuda/sm120_wcodec_gemm.cu wire)
#   - "sm120_pareto_h"       (sm120-chudlets/fabric/include/sm120_pareto_codec.h)
# without renumbering precompiled .so/.dylib tables.
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from types import MappingProxyType
from typing import Any

from .hardware_model import (
    CodecStructure,
    HwOperand,
    NodeArch,
    derive_codec_bw,
    get_node_arch,
)

# Algebraic collective classes matching rdma/mesh-call.h & algebra.py
ALG_NONE = 0
ALG_C0_COMM = 1
ALG_C1_LIFTED = 2
ALG_C2_INTERVAL = 3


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
    """Distinguishes equal logical K==V from Gemma-4 shared-payload dual views."""

    IDENTICAL = "identical"
    SHARED_PAYLOAD_DUAL_VIEW = "shared_payload_dual_view"


@dataclass(frozen=True)
class KVViewSpec:
    """Explicit logical K/V view contract over a single versioned KV payload.

    In ``IDENTICAL`` mode, both logical K and V equal the unpacked stored tensor.
    In ``SHARED_PAYLOAD_DUAL_VIEW`` mode (Gemma-4 ``keqv_had6`` / ``keqv_bs46``),
    the stored payload is pre-RoPE ``U = v_norm(K_raw)``; logical ``V = U`` while
    logical ``K = RoPE(RMSNorm(U, k_norm_weight))``.
    """

    mode: KVViewMode = KVViewMode.IDENTICAL
    k_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    has_k_norm: bool = False
    has_k_rope: bool = False

    def validate(self) -> None:
        if self.mode == KVViewMode.SHARED_PAYLOAD_DUAL_VIEW and not (
            self.has_k_norm or self.has_k_rope
        ):
            raise NoFeasiblePlanError(
                "SHARED_PAYLOAD_DUAL_VIEW requires at least one K-only transform "
                "(has_k_norm or has_k_rope)"
            )


class NumericsContract(str, Enum):
    BIT_EXACT = "bit_exact"
    BOUNDED_ROUNDING = "bounded_rounding"
    TRUTH_RELATIVE_REFINEMENT = "truth_relative_refinement"
    APPROX_VARIANT = "approx_variant"


class OrthoKind(str, Enum):
    NONE = "none"
    RADEMACHER_FWHT = "rademacher_fwht"
    PLAIN_FWHT = "plain_fwht"
    PERM = "perm"
    ROPE = "rope"
    ROUTER_PROJ = "router_proj"
    ROTATION = "rotation"


@dataclass(frozen=True)
class OrthoBasis:
    """Exact orthogonal transform descriptor (cancellation requires equality)."""

    kind: OrthoKind = OrthoKind.NONE
    axis: int = -1
    block_size: int = 1
    block_origin: int = 0
    perm_id: str | None = None
    rad_sign_mask: int = 0
    norm_factor: float = 1.0

    @property
    def is_hadamard(self) -> bool:
        return self.kind in (OrthoKind.RADEMACHER_FWHT, OrthoKind.PLAIN_FWHT)

    @property
    def commutes_with_scalar_norm(self) -> bool:
        return self.kind in (
            OrthoKind.NONE,
            OrthoKind.RADEMACHER_FWHT,
            OrthoKind.PLAIN_FWHT,
            OrthoKind.PERM,
            OrthoKind.ROTATION,
        )


IDENTITY_BASIS = OrthoBasis()
RAD_FWHT64_BASIS = OrthoBasis(
    kind=OrthoKind.RADEMACHER_FWHT,
    axis=-1,
    block_size=64,
    block_origin=0,
    perm_id=None,
    rad_sign_mask=0x965A3C69A5C3695A,
    norm_factor=0.125,
)


@dataclass(frozen=True)
class CostParams:
    """Hardware cost parameters with explicit byte/s vs bit/s units.

    Attributes:
        peak_tflops: Sustained compute throughput (TFLOPS).
        bw_gBps: Memory bandwidth in gigabytes/sec (1e9 bytes/s).
        link_gbps: Interconnect bandwidth in gigabits/sec (1e9 bits/s).
        enc_gBps: Online encoder throughput in gigabytes/sec (1e9 bytes/s).
        dec_gBps: Online decoder throughput in gigabytes/sec (1e9 bytes/s).
        alpha_us: Fixed kernel launch latency (microseconds).
        alpha_enc_us: Fixed encoder launch overhead (microseconds).
        alpha_dec_us: Fixed decoder launch overhead (microseconds).
    """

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
    """Stratified empirical quality measurements for a codec or recipe."""

    stratum: str = "gemma4_26b"
    kl_weight: float = 0.0
    kl_act: float = 0.0
    kl_kv: float = 0.0
    kl_router: float = 0.0
    snr_db: float = 52.0
    source_provenance: str = "bf16"


@dataclass(frozen=True)
class CodecDefinition:
    """Canonical physical codec layout, alignment, basis, and ABI IDs."""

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
        """Return hardware-independent structural work/layout descriptor."""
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
    """Target-specific kernel implementation recipe and admission contract."""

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
        """True iff FP32 inputs are consumed directly without BF16 downcast."""
        return "fp32" in self.accepted_input_dtypes


@dataclass(frozen=True)
class WorkloadContract:
    """Fail-closed numerical and feature contract for IR planning."""

    numerics: NumericsContract = NumericsContract.APPROX_VARIANT
    mandatory_features: tuple[str, ...] = ()
    allow_bf16_auto: bool = False


class MemScope(str, Enum):
    """Explicit memory scope / visibility domain for MeshIR values and slots."""

    LOCAL_HBM = "local_hbm"
    TRANSIENT_ARENA = "transient_arena"
    KV_POOL = "kv_pool"
    P2P_VISIBLE = "p2p_visible"
    DEVICE_EPOCH_STATE = "device_epoch_state"


@dataclass(frozen=True)
class ShardSpec:
    """Tensor/expert sharding layout for an IR value."""

    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    axis: int = -1
    local_start: int = 0
    local_count: int = 0


@dataclass(frozen=True)
class NumericalProvenance:
    """Tracks whether an IR value/weight originates from true FP32 or BF16 downcast."""

    source_dtype: str = "bf16"
    has_bf16_downcast: bool = True
    artifact_digest: str = ""
    evidence_id: str = ""

    @property
    def is_fp32_true(self) -> bool:
        """True iff originating directly from FP32 with zero BF16 downcast."""
        return self.source_dtype == "fp32" and not self.has_bf16_downcast


@dataclass(frozen=True)
class CollectiveEffect:
    """Structured collective side-effect descriptor attached to an IR node."""

    kind: str
    alg_class: int = ALG_C0_COMM
    red_op: int | str = 0
    group_ranks: tuple[int, ...] = ()
    group_name: str = ""
    payload_count: int = 1
    sync_mode: str = "event"


@dataclass(frozen=True)
class EffectSpec:
    """Memory read/write/mutation, fence, and collective effect signature."""

    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    mutates: tuple[str, ...] = ()
    fence_scope: str = "NONE"
    collective: CollectiveEffect | None = None
    engine: str = "default"


def effects_conflict(a: EffectSpec, b: EffectSpec) -> bool:
    """Exclusive effect resources, independent of SSA and read dependencies."""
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
    """Formal equivalence or numerical-refinement witness for a rewrite."""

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
    """Verifiable per-node lowering certificate emitted by MeshIR passes."""

    node_idx: int
    witnesses: tuple[EquivalenceWitness, ...] = ()
    uniform_barrier_ok: bool = True
    p2p_sync_cert: dict[str, Any] | None = None
    alignment_ok: bool = True
    workspace_scope_id: str | None = None


ABI_NAMESPACES: tuple[str, ...] = (
    "mesh_wcodec_h",
    "sm120_wcodec_cu",
    "sm120_wcodec_wire_cu",
    "sm120_pareto_h",
)

CODEC_DEFINITIONS: dict[str, CodecDefinition] = {
    "bf16": CodecDefinition(
        canonical_id="bf16",
        family="weight",
        avg_bpe_payload=16.00,
        block_elems=1,
        block_bytes=2,
        k_align=8,
        basis=IDENTITY_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 0, "sm120_pareto_h": 0}),
        storage_codec=StorageCodec.BF16,
        kl_ref=0.0,
        snr_db=52.0,
    ),
    "had_int4_w34b64_v1": CodecDefinition(
        canonical_id="had_int4_w34b64_v1",
        family="weight",
        avg_bpe_payload=4.25,
        block_elems=64,
        block_bytes=34,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 1, "sm120_wcodec_cu": 0}),
        storage_codec=StorageCodec.HAD_INT4,
        kl_ref=0.0055,
        snr_db=19.4,
    ),
    "sel2_had_int4_w40b64_v1": CodecDefinition(
        canonical_id="sel2_had_int4_w40b64_v1",
        family="weight",
        avg_bpe_payload=5.00,
        block_elems=64,
        block_bytes=40,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 2, "sm120_wcodec_cu": 1}),
        storage_codec=StorageCodec.SEL2_HAD_INT4,
        kl_ref=0.0032,
        snr_db=22.8,
    ),
    "had_int6_w50b64_v1": CodecDefinition(
        canonical_id="had_int6_w50b64_v1",
        family="weight",
        avg_bpe_payload=6.25,
        block_elems=64,
        block_bytes=50,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 3, "sm120_wcodec_cu": 2}),
        storage_codec=StorageCodec.HAD_INT6,
        kl_ref=0.0010,
        snr_db=31.9,
    ),
    "had_int8_w66b64_v1": CodecDefinition(
        canonical_id="had_int8_w66b64_v1",
        family="weight",
        avg_bpe_payload=8.25,
        block_elems=64,
        block_bytes=66,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 4, "sm120_wcodec_cu": 3}),
        storage_codec=StorageCodec.HAD_INT8,
        kl_ref=0.0003,
        snr_db=39.7,
    ),
    "nvfp4_w_v1": CodecDefinition(
        canonical_id="nvfp4_w_v1",
        family="weight",
        avg_bpe_payload=4.50,
        block_elems=64,
        block_bytes=36,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 6}),
        storage_codec=StorageCodec.NVFP4,
        kl_ref=0.0045,
        snr_db=22.5,
    ),
    "nvfp4_2term_w_v1": CodecDefinition(
        canonical_id="nvfp4_2term_w_v1",
        family="weight",
        avg_bpe_payload=9.00,
        block_elems=64,
        block_bytes=72,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"sm120_wcodec_cu": 4}),
        storage_codec=StorageCodec.NVFP4,
        kl_ref=0.0038,
        snr_db=20.8,
    ),
    "lut_27b_w_v1": CodecDefinition(
        canonical_id="lut_27b_w_v1",
        family="weight",
        avg_bpe_payload=4.25,
        block_elems=64,
        block_bytes=34,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 5, "sm120_wcodec_cu": 5}),
        storage_codec=StorageCodec.LUT4_16,
        kl_ref=0.0046,
        snr_db=19.9,
    ),
    "mxfp8_w_v1": CodecDefinition(
        canonical_id="mxfp8_w_v1",
        family="weight",
        avg_bpe_payload=8.25,
        block_elems=64,
        block_bytes=66,
        k_align=16,
        basis=IDENTITY_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 7}),
        storage_codec=StorageCodec.MXFP8,
        kl_ref=0.0005,
        snr_db=34.0,
    ),
    "zero_null_v1": CodecDefinition(
        canonical_id="zero_null_v1",
        family="weight",
        avg_bpe_payload=0.0,
        block_elems=64,
        block_bytes=0,
        k_align=1,
        basis=IDENTITY_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 15}),
        storage_codec=StorageCodec.ZERO,
        kl_ref=0.0,
        snr_db=140.0,
    ),
    "stream_lut_i8_b2_v1": CodecDefinition(
        canonical_id="stream_lut_i8_b2_v1",
        family="weight",
        avg_bpe_payload=2.0,
        block_elems=64,
        block_bytes=16,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 16}),
        storage_codec=StorageCodec.STREAM_LUT_I8,
        kl_ref=0.085,
        snr_db=15.5,
    ),
    "keqv_had6_v1": CodecDefinition(
        canonical_id="keqv_had6_v1",
        family="kv_cache",
        avg_bpe_payload=6.25,
        block_elems=64,
        block_bytes=50,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({}),
        storage_codec=StorageCodec.HAD_INT6,
        kl_ref=0.0015,
        snr_db=32.4,
    ),
    "keqv_bs46_v1": CodecDefinition(
        canonical_id="keqv_bs46_v1",
        family="kv_cache",
        avg_bpe_payload=4.75,
        block_elems=64,
        block_bytes=38,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 9}),
        storage_codec=StorageCodec.BS46,
        kl_ref=0.0016,
        snr_db=27.5,
    ),
    "keqv_kalomaze_v1": CodecDefinition(
        canonical_id="keqv_kalomaze_v1",
        family="kv_cache",
        avg_bpe_payload=4.125,
        block_elems=64,
        block_bytes=33,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({}),
        storage_codec=StorageCodec.BS46,
        kl_ref=0.0063,
        snr_db=24.5,
    ),
    "kv_fp8_v1": CodecDefinition(
        canonical_id="kv_fp8_v1",
        family="kv_cache",
        avg_bpe_payload=8.0,
        block_elems=64,
        block_bytes=64,
        k_align=16,
        basis=IDENTITY_BASIS,
        abi_ids=MappingProxyType({}),
        storage_codec=StorageCodec.MXFP8,
        kl_ref=0.0020,
        snr_db=28.4,
    ),
    "sw_had6_v1": CodecDefinition(
        canonical_id="sw_had6_v1",
        family="kv_cache",
        avg_bpe_payload=6.25,
        block_elems=64,
        block_bytes=50,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({}),
        storage_codec=StorageCodec.HAD_INT6,
        kl_ref=0.0010,
        snr_db=32.0,
    ),
    "sw_had4_v1": CodecDefinition(
        canonical_id="sw_had4_v1",
        family="kv_cache",
        avg_bpe_payload=4.25,
        block_elems=64,
        block_bytes=34,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({}),
        storage_codec=StorageCodec.HAD_INT4,
        kl_ref=0.0045,
        snr_db=19.2,
    ),
    "lm_head_bs_lt8_v1": CodecDefinition(
        canonical_id="lm_head_bs_lt8_v1",
        family="weight",
        avg_bpe_payload=5.89,
        block_elems=64,
        block_bytes=47,
        k_align=64,
        basis=IDENTITY_BASIS,
        abi_ids=MappingProxyType({}),
        storage_codec=StorageCodec.NVFP4,
        kl_ref=0.0004,
        snr_db=21.9,
    ),
    "had_int8_wire_v1": CodecDefinition(
        canonical_id="had_int8_wire_v1",
        family="activation_wire",
        avg_bpe_payload=8.50,
        block_elems=64,
        block_bytes=68,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"sm120_wcodec_wire_cu": 1, "sm120_pareto_h": 1}),
        storage_codec=StorageCodec.HAD_INT8,
        kl_ref=0.00103,
        snr_db=38.0,
    ),
    "had_int6_wire_v1": CodecDefinition(
        canonical_id="had_int6_wire_v1",
        family="activation_wire",
        avg_bpe_payload=6.50,
        block_elems=64,
        block_bytes=52,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"sm120_wcodec_wire_cu": 2, "sm120_pareto_h": 2}),
        storage_codec=StorageCodec.HAD_INT6,
        kl_ref=0.00420,
        snr_db=32.5,
    ),
    "had_int4_wire_v1": CodecDefinition(
        canonical_id="had_int4_wire_v1",
        family="activation_wire",
        avg_bpe_payload=4.50,
        block_elems=64,
        block_bytes=36,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"sm120_wcodec_wire_cu": 3, "sm120_pareto_h": 11}),
        storage_codec=StorageCodec.HAD_INT4,
        kl_ref=0.01200,
        snr_db=19.4,
    ),
    "sel_top2_had_int6_wire_v1": CodecDefinition(
        canonical_id="sel_top2_had_int6_wire_v1",
        family="activation_wire",
        avg_bpe_payload=7.25,
        block_elems=64,
        block_bytes=58,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"sm120_pareto_h": 9}),
        storage_codec=StorageCodec.SEL2_HAD_INT6,
        kl_ref=0.00180,
        snr_db=33.5,
    ),
    "sel_top2_had_int4_wire_v1": CodecDefinition(
        canonical_id="sel_top2_had_int4_wire_v1",
        family="activation_wire",
        avg_bpe_payload=5.25,
        block_elems=64,
        block_bytes=42,
        k_align=64,
        basis=RAD_FWHT64_BASIS,
        abi_ids=MappingProxyType({"sm120_pareto_h": 10}),
        storage_codec=StorageCodec.SEL2_HAD_INT4,
        kl_ref=0.00650,
        snr_db=20.2,
    ),
    "router_subspace_5b_v1": CodecDefinition(
        canonical_id="router_subspace_5b_v1",
        family="activation_wire",
        avg_bpe_payload=5.06,
        block_elems=64,
        block_bytes=40,
        k_align=64,
        basis=IDENTITY_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 13, "sm120_pareto_h": 12}),
        storage_codec=StorageCodec.ROUTER_SUBSPACE_4B,
        kl_ref=0.00010,
        snr_db=28.0,
    ),
    "router_subspace_7b_v1": CodecDefinition(
        canonical_id="router_subspace_7b_v1",
        family="activation_wire",
        avg_bpe_payload=7.06,
        block_elems=64,
        block_bytes=56,
        k_align=64,
        basis=IDENTITY_BASIS,
        abi_ids=MappingProxyType({"mesh_wcodec_h": 14, "sm120_pareto_h": 13}),
        storage_codec=StorageCodec.ROUTER_SUBSPACE_6B,
        kl_ref=0.00001,
        snr_db=36.0,
    ),
    "nvfp4_wire_v1": CodecDefinition(
        canonical_id="nvfp4_wire_v1",
        family="quant_commuted_wire",
        avg_bpe_payload=4.50,
        block_elems=16,
        block_bytes=9,
        k_align=16,
        basis=IDENTITY_BASIS,
        abi_ids=MappingProxyType({}),
        storage_codec=StorageCodec.NVFP4,
        kl_ref=0.0,
        snr_db=60.0,
    ),
}


# Metal transport names describe the same payload blocks under a separate ABI.
for metal_name, canonical in (
    ("had_int8", "had_int8_wire_v1"),
    ("had_int6_pk", "had_int6_wire_v1"),
):
    CODEC_DEFINITIONS[metal_name] = replace(
        CODEC_DEFINITIONS[canonical],
        canonical_id=metal_name,
        family="metal_activation_wire",
        abi_ids=MappingProxyType({}),
    )


def validate_abi_tables(
    definitions: Mapping[str, CodecDefinition] = CODEC_DEFINITIONS,
) -> None:
    """Fail closed on duplicate ABI IDs within any namespace or unknown namespaces."""
    seen: dict[str, dict[int, str]] = {ns: {} for ns in ABI_NAMESPACES}
    for canonical_id, defn in definitions.items():
        if defn.canonical_id != canonical_id:
            raise ValueError(
                f"Mismatched canonical_id key={canonical_id!r} vs {defn.canonical_id!r}"
            )
        for ns, abi_id in defn.abi_ids.items():
            if ns not in seen:
                raise ValueError(
                    f"Unknown ABI namespace {ns!r} on codec {canonical_id!r}"
                )
            if abi_id in seen[ns]:
                raise ValueError(
                    f"Duplicate ABI id {abi_id} in namespace {ns!r}: "
                    f"{seen[ns][abi_id]!r} vs {canonical_id!r}"
                )
            seen[ns][abi_id] = canonical_id


def resolve_abi_id(canonical_id: str, namespace: str) -> int:
    """Translate a canonical codec ID to its integer ABI enum in `namespace`."""
    if namespace not in ABI_NAMESPACES:
        raise ValueError(f"Unknown ABI namespace {namespace!r}; valid={ABI_NAMESPACES}")
    defn = CODEC_DEFINITIONS.get(canonical_id)
    if defn is None:
        raise ValueError(f"Unknown canonical codec {canonical_id!r}")
    if namespace not in defn.abi_ids:
        raise ValueError(
            f"Codec {canonical_id!r} has no ABI ID in namespace {namespace!r}"
        )
    return defn.abi_ids[namespace]


def from_abi_id(abi_id: int, namespace: str) -> CodecDefinition:
    """Resolve an integer ABI ID in `namespace` back to its `CodecDefinition`."""
    if namespace not in ABI_NAMESPACES:
        raise ValueError(f"Unknown ABI namespace {namespace!r}; valid={ABI_NAMESPACES}")
    matches = [
        defn
        for defn in CODEC_DEFINITIONS.values()
        if defn.abi_ids.get(namespace) == abi_id
    ]
    if len(matches) > 1:
        ids = [m.canonical_id for m in matches]
        raise ValueError(f"Ambiguous ABI id {abi_id} in namespace {namespace!r}: {ids}")
    if not matches:
        raise ValueError(f"Unknown ABI id {abi_id} in namespace {namespace!r}")
    return matches[0]


def verify_named_abi_table(
    name_to_id: Mapping[str, int],
    name_to_canonical: Mapping[str, str],
    namespace: str,
) -> None:
    """Verify a legacy name->int ABI dict against canonical `CODEC_DEFINITIONS`."""
    validate_abi_tables()
    for name, abi_id in name_to_id.items():
        if name not in name_to_canonical:
            raise ValueError(
                f"Legacy ABI entry {name!r} missing from canonical map "
                f"for {namespace!r}"
            )
        expected = resolve_abi_id(name_to_canonical[name], namespace)
        if abi_id != expected:
            raise ValueError(
                f"ABI mismatch for {name!r} in {namespace!r}: "
                f"got {abi_id}, expected {expected} ({name_to_canonical[name]})"
            )


STORAGE_CODEC_STRUCTURES: dict[StorageCodec, CodecStructure] = {
    StorageCodec.BF16: CodecStructure(
        bpe_payload=16.00,
        block_elems=1,
        k_align=8,
        basis_ops_per_elem=0.0,
        unpack_ops_by_operand=((HwOperand.BF16, 0.0), (HwOperand.F16, 0.5)),
        pack_ops_per_elem=0.0,
        load_efficiency=1.0,
        store_efficiency=1.0,
    ),
    StorageCodec.HAD_INT4: CodecStructure(
        bpe_payload=4.25,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=(
            (HwOperand.I8, 2.5),
            (HwOperand.FP8, 4.0),
            (HwOperand.FP4, 3.0),
            (HwOperand.BF16, 4.0),
            (HwOperand.F16, 4.0),
        ),
        pack_ops_per_elem=4.0,
        supports_had_passthrough=True,
        load_efficiency=0.96,
        store_efficiency=0.92,
    ),
    StorageCodec.SEL2_HAD_INT4: CodecStructure(
        bpe_payload=5.00,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=(
            (HwOperand.BF16, 7.0),
            (HwOperand.F16, 7.0),
        ),
        pack_ops_per_elem=10.0,
        supports_had_passthrough=True,
        load_efficiency=0.92,
        store_efficiency=0.86,
    ),
    StorageCodec.HAD_INT6: CodecStructure(
        bpe_payload=6.25,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=(
            (HwOperand.I8, 4.5),
            (HwOperand.FP8, 5.0),
            (HwOperand.BF16, 5.5),
            (HwOperand.F16, 5.5),
        ),
        pack_ops_per_elem=7.0,
        supports_had_passthrough=True,
        load_efficiency=0.95,
        store_efficiency=0.88,
    ),
    StorageCodec.SEL2_HAD_INT6: CodecStructure(
        bpe_payload=7.00,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=(
            (HwOperand.BF16, 8.5),
            (HwOperand.F16, 8.5),
        ),
        pack_ops_per_elem=13.0,
        supports_had_passthrough=True,
        load_efficiency=0.90,
        store_efficiency=0.84,
    ),
    StorageCodec.HAD_INT8: CodecStructure(
        bpe_payload=8.25,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=(
            (HwOperand.I8, 1.0),
            (HwOperand.FP8, 2.0),
            (HwOperand.BF16, 2.5),
            (HwOperand.F16, 2.5),
        ),
        pack_ops_per_elem=3.0,
        supports_had_passthrough=True,
        load_efficiency=0.98,
        store_efficiency=0.95,
    ),
    StorageCodec.LUT4_16: CodecStructure(
        bpe_payload=4.25,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=(
            (HwOperand.I8, 2.0),
            (HwOperand.FP8, 4.5),
            (HwOperand.BF16, 4.5),
            (HwOperand.F16, 4.5),
        ),
        pack_ops_per_elem=12000.0,
        sram_lut_bytes=64,
        requires_aot=True,
        supports_had_passthrough=True,
        load_efficiency=0.95,
        store_efficiency=0.80,
    ),
    StorageCodec.NVFP4: CodecStructure(
        bpe_payload=4.50,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=(
            (HwOperand.FP4, 0.0),
            (HwOperand.BF16, 7.5),
            (HwOperand.F16, 7.5),
        ),
        pack_ops_per_elem=6.0,
        supports_had_passthrough=True,
        load_efficiency=0.97,
        store_efficiency=0.92,
    ),
    StorageCodec.MXFP8: CodecStructure(
        bpe_payload=8.25,
        block_elems=64,
        k_align=16,
        basis_ops_per_elem=0.0,
        unpack_ops_by_operand=(
            (HwOperand.FP8, 0.0),
            (HwOperand.BF16, 2.5),
            (HwOperand.F16, 2.5),
        ),
        pack_ops_per_elem=3.0,
        load_efficiency=0.98,
        store_efficiency=0.95,
    ),
    StorageCodec.RVQ_27B: CodecStructure(
        bpe_payload=3.75,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=0.0,
        unpack_ops_by_operand=(
            (HwOperand.I8, 3.0),
            (HwOperand.BF16, 3.0),
            (HwOperand.F16, 3.0),
        ),
        pack_ops_per_elem=15000.0,
        sram_lut_bytes=4096,
        requires_aot=True,
        load_efficiency=0.96,
        store_efficiency=0.80,
    ),
    StorageCodec.ZERO: CodecStructure(
        bpe_payload=0.0,
        block_elems=64,
        k_align=1,
        basis_ops_per_elem=0.0,
        unpack_ops_by_operand=(
            (HwOperand.I8, 0.0),
            (HwOperand.BF16, 0.0),
            (HwOperand.F16, 0.0),
        ),
        pack_ops_per_elem=0.0,
        supports_had_passthrough=True,
        load_efficiency=1.0,
        store_efficiency=1.0,
    ),
    StorageCodec.STREAM_LUT_I8: CodecStructure(
        bpe_payload=2.0,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=(
            (HwOperand.I8, 1.5),
            (HwOperand.BF16, 3.5),
            (HwOperand.F16, 3.5),
        ),
        pack_ops_per_elem=14000.0,
        sram_lut_bytes=64,
        requires_aot=True,
        supports_had_passthrough=True,
        load_efficiency=0.97,
        store_efficiency=0.85,
    ),
    StorageCodec.BS46: CodecStructure(
        bpe_payload=5.25,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=((HwOperand.BF16, 6.0), (HwOperand.F16, 6.0)),
        pack_ops_per_elem=8.0,
        supports_had_passthrough=True,
        load_efficiency=0.92,
        store_efficiency=0.88,
    ),
    StorageCodec.TURBOQUANT_4B: CodecStructure(
        bpe_payload=4.25,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=((HwOperand.BF16, 5.5), (HwOperand.F16, 5.5)),
        pack_ops_per_elem=12.0,
        load_efficiency=0.94,
        store_efficiency=0.86,
    ),
    StorageCodec.INT4_RHT_ZP: CodecStructure(
        bpe_payload=4.50,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=18.0,
        unpack_ops_by_operand=((HwOperand.BF16, 4.5), (HwOperand.F16, 4.5)),
        pack_ops_per_elem=6.0,
        supports_had_passthrough=True,
        load_efficiency=0.94,
        store_efficiency=0.90,
    ),
    StorageCodec.ROUTER_SUBSPACE_4B: CodecStructure(
        bpe_payload=5.06,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=0.0,
        unpack_ops_by_operand=((HwOperand.BF16, 9.0), (HwOperand.F16, 9.0)),
        pack_ops_per_elem=14.0,
        load_efficiency=0.90,
        store_efficiency=0.86,
    ),
    StorageCodec.ROUTER_SUBSPACE_6B: CodecStructure(
        bpe_payload=7.06,
        block_elems=64,
        k_align=64,
        basis_ops_per_elem=0.0,
        unpack_ops_by_operand=((HwOperand.BF16, 10.5), (HwOperand.F16, 10.5)),
        pack_ops_per_elem=16.0,
        load_efficiency=0.90,
        store_efficiency=0.85,
    ),
}


def derive_profile_cost(
    target: str | NodeArch,
    canonical_id: str,
    *,
    operand: HwOperand | None = None,
    use_simd: bool = False,
    link_gbps: float = 0.0,
    basis_hoisted: bool = False,
) -> CostParams:
    """Derive ``CostParams`` functionally from ``NodeArch`` x ``CodecStructure``.

    Eliminates hardcoded per-algorithm cost entries in ``IMPLEMENTATION_PROFILES``.
    """
    node = get_node_arch(target)
    defn = CODEC_DEFINITIONS[canonical_id]
    struct = defn.codec_structure()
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


# Notice:
# - All current sm120_wcodec_gemm kernels called via _wcodec_linear_op cast inputs
#   to BF16 (`accepted_input_dtypes=("bf16",)`, so `fp32_native=False`).
# - `(sel2_had_int4_w40b64_v1, ExecCodomain.MPP_I8)` is explicitly EXCLUDED from
#   sm120_tc_wcodec_gemm_s8_v1 because `sm120_wcodec_gemm_s8` returns -1 on codec 1.
IMPLEMENTATION_PROFILES: dict[str, ImplementationProfile] = {
    "sm120_sass_bf16_gemv_v1": ImplementationProfile(
        recipe_id="sm120_sass_bf16_gemv_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_literal_sass",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(("bf16", ExecCodomain.SIMD_GEMV),),
        accepted_input_dtypes=("bf16",),
        m_range=(1, 16),
        supports_softcap=False,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "bf16", use_simd=True),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b", snr_db=52.0, source_provenance="bf16"
            ),
        ),
    ),
    "sm120_sass_block_split_gemv_v1": ImplementationProfile(
        recipe_id="sm120_sass_block_split_gemv_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_literal_sass",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("nvfp4_w_v1", ExecCodomain.SIMD_GEMV),
            ("bf16", ExecCodomain.SIMD_GEMV),
        ),
        accepted_input_dtypes=("bf16",),
        m_range=(1, 16),
        supports_softcap=False,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "nvfp4_w_v1", use_simd=True),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b", snr_db=28.0, source_provenance="bf16"
            ),
        ),
    ),
    "sm120_sass_block_split_tiled_v1": ImplementationProfile(
        recipe_id="sm120_sass_block_split_tiled_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_literal_sass",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("nvfp4_w_v1", ExecCodomain.SIMD_GEMV),
            ("bf16", ExecCodomain.SIMD_GEMV),
        ),
        accepted_input_dtypes=("bf16",),
        m_range=(1, 16),
        supports_softcap=True,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "nvfp4_w_v1", use_simd=True),
    ),
    "sm120_sass_moe_grouped_me8_v1": ImplementationProfile(
        recipe_id="sm120_sass_moe_grouped_me8_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_literal_sass",
        scope=KernelScope.MOE_GEMM,
        admitted_pairs=(("nvfp4_w_v1", ExecCodomain.SIMD_GEMV),),
        accepted_input_dtypes=("bf16",),
        m_range=(1, 8),
        supports_softcap=True,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "nvfp4_w_v1", use_simd=True),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b", snr_db=24.0, source_provenance="bf16"
            ),
        ),
    ),
    "sm120_tc_wcodec_gemm_s8_v1": ImplementationProfile(
        recipe_id="sm120_tc_wcodec_gemm_s8_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_certified_tc_cuda",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("had_int4_w34b64_v1", ExecCodomain.MPP_I8),
            ("had_int6_w50b64_v1", ExecCodomain.MPP_I8),
            ("had_int8_w66b64_v1", ExecCodomain.MPP_I8),
        ),
        accepted_input_dtypes=("bf16",),
        m_range=(17, 65536),
        supports_softcap=False,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "had_int6_w50b64_v1", operand=HwOperand.I8),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b",
                kl_weight=0.0010,
                snr_db=31.9,
                source_provenance="bf16",
            ),
        ),
    ),
    "sm120_tc_wcodec_gemm_bf16_v1": ImplementationProfile(
        recipe_id="sm120_tc_wcodec_gemm_bf16_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_certified_tc_cuda",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("had_int4_w34b64_v1", ExecCodomain.SIMD_GEMV),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.SIMD_GEMV),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.MPP_F16),
            ("had_int6_w50b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int8_w66b64_v1", ExecCodomain.SIMD_GEMV),
        ),
        accepted_input_dtypes=("bf16",),
        m_range=(1, 65536),
        supports_softcap=False,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "sel2_had_int4_w40b64_v1", operand=HwOperand.BF16),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b",
                kl_weight=0.0032,
                snr_db=21.6,
                source_provenance="bf16",
            ),
        ),
    ),
    "sm120_tc_wcodec_gemm_nvfp4_v1": ImplementationProfile(
        recipe_id="sm120_tc_wcodec_gemm_nvfp4_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_certified_tc_cuda",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("had_int4_w34b64_v1", ExecCodomain.MPP_F16),
            ("had_int6_w50b64_v1", ExecCodomain.MPP_F16),
            ("nvfp4_2term_w_v1", ExecCodomain.MPP_F16),
            ("lut_27b_w_v1", ExecCodomain.MPP_F16),
        ),
        accepted_input_dtypes=("bf16",),
        m_range=(1, 65536),
        supports_softcap=False,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "nvfp4_2term_w_v1", operand=HwOperand.FP4),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b",
                kl_weight=0.0038,
                snr_db=20.8,
                source_provenance="bf16",
            ),
        ),
    ),
    "sm120_tc_wcodec_gemm_f8f6f4_v1": ImplementationProfile(
        recipe_id="sm120_tc_wcodec_gemm_f8f6f4_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_certified_tc_cuda",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("had_int4_w34b64_v1", ExecCodomain.MPP_F16),
            ("had_int6_w50b64_v1", ExecCodomain.MPP_F16),
            ("had_int8_w66b64_v1", ExecCodomain.MPP_F16),
            ("lut_27b_w_v1", ExecCodomain.MPP_F16),
        ),
        accepted_input_dtypes=("bf16",),
        m_range=(1, 65536),
        supports_softcap=False,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "had_int6_w50b64_v1", operand=HwOperand.FP8),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b",
                kl_weight=0.0014,
                snr_db=27.1,
                source_provenance="bf16",
            ),
        ),
    ),
    "sm120_tc_fwht64_nvfp4_f32_v1": ImplementationProfile(
        recipe_id="sm120_tc_fwht64_nvfp4_f32_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_certified_tc_cuda",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(("nvfp4_w_v1", ExecCodomain.MPP_F16),),
        accepted_input_dtypes=("fp32", "bf16"),
        m_range=(1, 65536),
        supports_softcap=False,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "nvfp4_w_v1", operand=HwOperand.FP4),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b",
                kl_weight=0.0045,
                snr_db=22.5,
                source_provenance="fp32",
            ),
        ),
    ),
    "sm120_tc_keqv_had6_wmma_q8_v1": ImplementationProfile(
        recipe_id="sm120_tc_keqv_had6_wmma_q8_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_certified_tc_cuda",
        scope=KernelScope.ATTN_GLOBAL,
        admitted_pairs=(
            ("keqv_had6_v1", ExecCodomain.MPP_F16),
            ("keqv_bs46_v1", ExecCodomain.MPP_F16),
        ),
        accepted_input_dtypes=("bf16",),
        m_range=(1, 65536),
        supports_softcap=True,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "keqv_had6_v1", operand=HwOperand.BF16),
        quality_evidence=(
            QualityEvidence(
                stratum="gemma4_26b",
                kl_kv=0.0015,
                snr_db=32.4,
                source_provenance="bf16",
            ),
        ),
    ),
    "sm120_act_wire_comm_v1": ImplementationProfile(
        recipe_id="sm120_act_wire_comm_v1",
        target="sm120_rtx5090",
        backend_kind="sm120_certified_tc_cuda",
        scope=KernelScope.ACT_COMM,
        admitted_pairs=(
            ("bf16", ExecCodomain.MPP_F16),
            ("had_int8_wire_v1", ExecCodomain.MPP_I8),
            ("had_int6_wire_v1", ExecCodomain.MPP_I8),
            ("had_int4_wire_v1", ExecCodomain.MPP_I8),
            ("sel_top2_had_int6_wire_v1", ExecCodomain.MPP_F16),
            ("sel_top2_had_int4_wire_v1", ExecCodomain.MPP_F16),
            ("router_subspace_5b_v1", ExecCodomain.MPP_F16),
            ("router_subspace_7b_v1", ExecCodomain.MPP_F16),
        ),
        accepted_input_dtypes=("fp32", "bf16"),
        m_range=(1, 65536),
        supports_softcap=False,
        cudagraph_safe=True,
        cost=derive_profile_cost("sm120_rtx5090", "had_int8_wire_v1", link_gbps=80.0),
    ),
    "m5_ultra_metal_msl_v1": ImplementationProfile(
        recipe_id="m5_ultra_metal_msl_v1",
        target="m5_ultra",
        backend_kind="metal_msl",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("bf16", ExecCodomain.MPP_F16),
            ("bf16", ExecCodomain.SIMD_GEMV),
            ("had_int4_w34b64_v1", ExecCodomain.MPP_I8),
            ("had_int4_w34b64_v1", ExecCodomain.SIMD_GEMV),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.MPP_F16),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int6_w50b64_v1", ExecCodomain.MPP_I8),
            ("had_int6_w50b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int8_w66b64_v1", ExecCodomain.MPP_I8),
            ("had_int8_w66b64_v1", ExecCodomain.SIMD_GEMV),
            ("nvfp4_w_v1", ExecCodomain.MPP_F16),
            ("mxfp8_w_v1", ExecCodomain.MPP_F16),
            ("lut_27b_w_v1", ExecCodomain.MPP_F16),
        ),
        accepted_input_dtypes=("fp32", "bf16", "fp16"),
        m_range=(1, 65536),
        supports_softcap=True,
        cudagraph_safe=False,
        cost=derive_profile_cost("m5_ultra", "had_int8_w66b64_v1", operand=HwOperand.BF16, link_gbps=80.0),
    ),
    "m5_max_metal_msl_v1": ImplementationProfile(
        recipe_id="m5_max_metal_msl_v1",
        target="m5_max",
        backend_kind="metal_msl",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("bf16", ExecCodomain.MPP_F16),
            ("bf16", ExecCodomain.SIMD_GEMV),
            ("had_int4_w34b64_v1", ExecCodomain.MPP_I8),
            ("had_int4_w34b64_v1", ExecCodomain.SIMD_GEMV),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.MPP_F16),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int6_w50b64_v1", ExecCodomain.MPP_I8),
            ("had_int6_w50b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int8_w66b64_v1", ExecCodomain.MPP_I8),
            ("had_int8_w66b64_v1", ExecCodomain.SIMD_GEMV),
            ("nvfp4_w_v1", ExecCodomain.MPP_F16),
            ("mxfp8_w_v1", ExecCodomain.MPP_F16),
            ("lut_27b_w_v1", ExecCodomain.MPP_F16),
        ),
        accepted_input_dtypes=("fp32", "bf16", "fp16"),
        m_range=(1, 65536),
        supports_softcap=True,
        cudagraph_safe=False,
        cost=derive_profile_cost("m5_max", "had_int8_w66b64_v1", operand=HwOperand.BF16, link_gbps=80.0),
    ),
    "m4_pro_metal_msl_v1": ImplementationProfile(
        recipe_id="m4_pro_metal_msl_v1",
        target="m4_pro",
        backend_kind="metal_msl",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            # M4 Pro lacks NAX I8; admits F16/BF16 & SIMD_GEMV only!
            ("bf16", ExecCodomain.MPP_F16),
            ("bf16", ExecCodomain.SIMD_GEMV),
            ("had_int4_w34b64_v1", ExecCodomain.MPP_F16),
            ("had_int4_w34b64_v1", ExecCodomain.SIMD_GEMV),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.MPP_F16),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int6_w50b64_v1", ExecCodomain.MPP_F16),
            ("had_int6_w50b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int8_w66b64_v1", ExecCodomain.MPP_F16),
            ("had_int8_w66b64_v1", ExecCodomain.SIMD_GEMV),
            ("nvfp4_w_v1", ExecCodomain.MPP_F16),
            ("mxfp8_w_v1", ExecCodomain.MPP_F16),
            ("lut_27b_w_v1", ExecCodomain.MPP_F16),
        ),
        accepted_input_dtypes=("fp32", "bf16", "fp16"),
        m_range=(1, 65536),
        supports_softcap=True,
        cudagraph_safe=False,
        cost=derive_profile_cost("m4_pro", "had_int8_w66b64_v1", operand=HwOperand.BF16, link_gbps=80.0),
    ),
    "m6_metal_msl_v1": ImplementationProfile(
        recipe_id="m6_metal_msl_v1",
        target="m6",
        backend_kind="metal_msl",
        scope=KernelScope.LINEAR_GEMM,
        admitted_pairs=(
            ("bf16", ExecCodomain.MPP_F16),
            ("bf16", ExecCodomain.SIMD_GEMV),
            ("had_int4_w34b64_v1", ExecCodomain.MPP_I8),
            ("had_int4_w34b64_v1", ExecCodomain.SIMD_GEMV),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.MPP_F16),
            ("sel2_had_int4_w40b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int6_w50b64_v1", ExecCodomain.MPP_I8),
            ("had_int6_w50b64_v1", ExecCodomain.SIMD_GEMV),
            ("had_int8_w66b64_v1", ExecCodomain.MPP_I8),
            ("had_int8_w66b64_v1", ExecCodomain.SIMD_GEMV),
            ("nvfp4_w_v1", ExecCodomain.MPP_F16),
            ("mxfp8_w_v1", ExecCodomain.MPP_F16),
            ("lut_27b_w_v1", ExecCodomain.MPP_F16),
        ),
        accepted_input_dtypes=("fp32", "bf16", "fp16"),
        m_range=(1, 65536),
        supports_softcap=True,
        cudagraph_safe=False,
        cost=derive_profile_cost("m6", "had_int8_w66b64_v1", operand=HwOperand.BF16, link_gbps=37.9),
    ),
}


def admit_codec_pair(
    canonical_id: str,
    exec_codomain: ExecCodomain,
    *,
    target: str = "sm120_rtx5090",
    require_fp32_native: bool = False,
) -> ImplementationProfile:
    """Return admitting profile or fail closed with NoFeasiblePlanError."""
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
    """Check `(StorageCodec, ExecCodomain)` against `IMPLEMENTATION_PROFILES`."""
    canonical_id = STORAGE_CODEC_TO_CANONICAL.get(codec)
    if canonical_id is None:
        raise NoFeasiblePlanError(
            f"StorageCodec.{codec.name} has no canonical mapping for admission"
        )
    return admit_codec_pair(
        canonical_id,
        exec_codomain,
        target=target,
        require_fp32_native=require_fp32_native,
    )


validate_abi_tables()
