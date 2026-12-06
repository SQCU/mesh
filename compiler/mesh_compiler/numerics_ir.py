# Numerics IR, Apple Silicon M5 Roofline/Pareto Codec Selector, and IR Optimization Passes.
# Shared codec & execution codomain algebra matching C++ rdma/mesh-wcodec.h, mesh-kvcodec.h,
# and rdma/mesh-graph.h (MG_BUF_TRANSIENT=4, MG_OP_WCODEC_LINEAR=67 .. MG_OP_STOCHASTIC_SAMPLE_VERIFY=78).
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import IntEnum
import math
from typing import Any, Callable

from .codec_registry import (
    ABI_NAMESPACES,
    ALG_C0_COMM,
    ALG_C1_LIFTED,
    ALG_C2_INTERVAL,
    ALG_NONE,
    CODEC_DEFINITIONS,
    IDENTITY_BASIS,
    IMPLEMENTATION_PROFILES,
    RAD_FWHT64_BASIS,
    STORAGE_CODEC_STRUCTURES,
    STORAGE_CODEC_TO_CANONICAL,
    CodecDefinition,
    CollectiveEffect,
    CostParams,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    ImplementationProfile,
    KernelScope,
    KVViewMode,
    KVViewSpec,
    LoweringCertificate,
    MemScope,
    NoFeasiblePlanError,
    NumericalProvenance,
    NumericsContract,
    OrthoBasis,
    OrthoKind,
    QualityEvidence,
    ShardSpec,
    StorageCodec,
    WorkloadContract,
    admit_codec_pair,
    admit_storage_codec_pair,
    from_abi_id,
    resolve_abi_id,
    validate_abi_tables,
    verify_named_abi_table,
)
from .hardware_model import (
    HwOperand,
    M4_PRO_NODE,
    M5_MAX_NODE,
    M5_ULTRA_NODE,
    M6_NODE,
    NODE_REGISTRY,
    NodeArch,
    RTX_5090_NODE,
    derive_codec_bw,
    derive_gemv_mma_crossover_m,
    derive_local_linear_cost,
    derive_tiling_and_occupancy,
    get_node_arch,
    solve_tile_plan,
)

# ---- Buffer, dtype, wire, and op constants matching rdma/mesh-graph.h ----
MG_BUF_WEIGHT = 0
MG_BUF_ARENA = 1
MG_BUF_STATE = 2
MG_BUF_VIEW = 3
MG_BUF_TRANSIENT = 4
MG_BUF_PAGETABLE = 5

MG_DTYPE_BF16 = 0
MG_DTYPE_F16 = 1
MG_DTYPE_F32 = 2
MG_DTYPE_I32 = 3
MG_DTYPE_U32 = 4

MG_WIRE_BF16 = 0
MG_WIRE_F32 = 1
MG_WIRE_GATHER = 2
MG_WIRE_HAD8 = 3
MG_WIRE_HAD8_GATHER = 4
MG_WIRE_AUTO = 5
MG_WIRE_HAD6_PK = 6

MG_OP_EMBEDDING = 1
MG_OP_LINEAR = 2
MG_OP_LINEAR_PUBLISH = 3
MG_OP_CROSSING_SUM_NORM = 4
MG_OP_RMS_NORM = 5
MG_OP_HEAD_NORM_ROPE = 6
MG_OP_KV_SDPA_DECODE = 7
MG_OP_GATE_UP_ACT = 8
MG_OP_PLE_GATE = 9
MG_OP_ELEMENTWISE = 10
MG_OP_VOCAB_ARGMAX = 11
MG_OP_ALLREDUCE = 12
MG_OP_CONCAT = 13
MG_OP_SPEC_VERIFY_COMMIT = 14
MG_OP_WRITE_TOK_SLOT = 15
MG_OP_MP_NORM = 18
MG_OP_LINEAR_DX = 29
MG_OP_LINEAR_DW = 30
MG_OP_ZERO_F32 = 42

# New SRAM-amortized weight/KV/wire/routing/speculation ops (67..78)
MG_OP_WCODEC_LINEAR = 67
MG_OP_WCODEC_LINEAR_PUBLISH = 68
MG_OP_BLOCK_SPLIT_PACK = 69
MG_OP_MOE_GROUPED_WCODEC = 70
MG_OP_ACT_WIRE_CODEC = 71
MG_OP_WIRE_TO_WCODEC_ACT = 72
MG_OP_KV_COMPRESSED_STORE = 73
MG_OP_PAGED_MIXED_ATTENTION = 74
MG_OP_SCONV_UPDATE = 75
MG_OP_ATTN_RES_MIX = 76
MG_OP_ROUTER_SUBSPACE_ALLREDUCE = 77
MG_OP_STOCHASTIC_SAMPLE_VERIFY = 78

# Inkling-2 specialized Metal 4 ops (82..86)
MG_OP_INKLING2_QKVR_PREP = 82
MG_OP_LOOP_GATE_NORM = 83
MG_OP_MP_NORM_PAIR_CAT = 84
MG_OP_MOE_GROUPED_WCODEC_PUBLISH = 85
MG_OP_CROSSING_SUM_SCONV = 86
MG_OP_CTRL_PAIR_DOWN = 93
MG_OP_CTRL_UP_GATE_NORM = 94
MG_OP_EP_RDMA_DISPATCH = 95
MG_OP_EP_RDMA_COMBINE = 96
MG_OP_MARKOV_CHAIN = 97
MG_OP_HIER_SOFTMAX_REDUCE = 98
MG_OP_SCONV_COMMIT = 99
MG_OP_TRANSPOSE = 100
MG_OP_GATHER_ROWS = 101
MG_OP_WEIGHT_RING_FETCH = 102
MG_OP_RECURRENT_CARRY_STEP = 103

# Inkling-2 AOT Metal 4 backward & dense-attention ops (104..114)
MG_OP_RMS_NORM_BWD = 104
MG_OP_ATTN_RES_MIX_BWD = 105
MG_OP_LOOP_GATE_NORM_BWD = 106
MG_OP_SCONV_BWD = 107
MG_OP_INKLING2_QKVR_PREP_BWD = 108
MG_OP_INKLING2_DENSE_ATTN_FWD = 109
MG_OP_INKLING2_DENSE_ATTN_BWD_Q = 110
MG_OP_INKLING2_DENSE_ATTN_BWD_KV = 111
MG_OP_MOE_GROUPED_WCODEC_BWD = 112
MG_OP_LM_HEAD_CE_BWD = 113
MG_OP_VOCAB_GRAD_TOP1 = 114

# Factorized speculative draft AOT ops (115..119, matching rdma/mesh-graph.h)
MG_OP_DRAFT_GATHER_GQA_FWD = 115
MG_OP_DRAFT_GATHER_GQA_BWD = 116
MG_OP_LM_HEAD_TOPK_CE_BWD = 117
MG_OP_DRAFT_GATHER_GQA_BWD_CTX = 118
MG_OP_OPT_ADAMW = 119

# Split Primal/Adjoint KV-Cache & On-Policy Boltzmann Vocab Sampling ops (120..124, 126..127)
MG_OP_INKLING2_SPLIT_ATTN_FWD = 120
MG_OP_INKLING2_SPLIT_ATTN_BWD_Q = 121
MG_OP_INKLING2_SPLIT_ATTN_BWD_KV = 122
MG_OP_VOCAB_BOLTZMANN_SAMPLE = 123
MG_OP_LOGITS_STATS_SAMPLE = 124

# Muon Newton-Schulz / Polar Express orthogonalization optimizer op (125; unambiguous, avoids 120 collision)
MG_OP_OPT_MUON_NS = 125

# Compiled Metal 4 literal top-p AG-cache & resident Sinkhorn/WL graph-comparison ops (126..127, 129)
MG_OP_PAGED_TOPP_AGCACHE = 126
MG_OP_GRAPH_SINKHORN_COMPARE = 127
MG_OP_UNIFORM_PORT_STATS = 129

MG_DRAFT_MASK_PARALLEL = 0
MG_DRAFT_MASK_CAUSAL = 1
MG_DRAFT_MASK_BLOCK_RECURRENT = 2

# Reserved cross-backend MeshIR opcodes (87..92, matching rdma/mesh-graph.h)
MG_OP_PARALLEL_FORK = 87
MG_OP_PARALLEL_JOIN = 88
MG_OP_DUAL_CROSSING_NORM = 89
MG_OP_ATTN_SPLIT_MERGE = 90
MG_OP_MOE_ROUTE_BUCKET = 91
MG_OP_QUANT_MATERIALIZE = 92

# Wire Hadamard layout flags matching rdma/mesh-wcodec.h (mg_wire_had_flags)
MG_WIRE_F32_SCALE = 1 << 0
MG_WIRE_WRITE_F16 = 1 << 1
MG_WIRE_USE_PAGE_TABLE = 1 << 2
MG_WIRE_TRAILER_SCALE = 1 << 3

MG_EW_ADD = 0
MG_EW_MUL = 1
MG_EW_SCALE = 2
MG_EW_ADD_SCALE = 3
MG_EW_GELU = 4
MG_EW_SILU = 5
MG_EW_RELU = 6
MG_EW_COPY = 7
MG_EW_MUL_SLICE = 8
MG_EW_RES_SCALE = 9
MG_EW_TANH = 10
MG_EW_SOFTCAP = 11
MG_EW_SIGMOID = 12
MG_EW_SUB = 13
MG_EW_ADD_CONST = 14
MG_EW_RSUB_CONST = 15


# ---- Shared Codec, Execution Codomain, and Data Domain Enums ----
# Re-exported from .codec_registry (canonical 3-record authority).


HADAMARD_CODECS: frozenset[StorageCodec] = frozenset({
    StorageCodec.HAD_INT4,
    StorageCodec.SEL2_HAD_INT4,
    StorageCodec.HAD_INT6,
    StorageCodec.HAD_INT8,
    StorageCodec.LUT4_16,
    StorageCodec.BS46,
    StorageCodec.INT4_RHT_ZP,
    StorageCodec.SEL2_HAD_INT6,
    StorageCodec.STREAM_LUT_I8,
})

MPP_I8_CODECS: frozenset[StorageCodec] = frozenset({
    StorageCodec.HAD_INT4,
    StorageCodec.HAD_INT6,
    StorageCodec.HAD_INT8,
    StorageCodec.STREAM_LUT_I8,
})

MPP_F16_CODECS: frozenset[StorageCodec] = frozenset({
    StorageCodec.BF16,
    StorageCodec.SEL2_HAD_INT4,
    StorageCodec.LUT4_16,
    StorageCodec.NVFP4,
    StorageCodec.MXFP8,
    StorageCodec.RVQ_27B,
    StorageCodec.BS46,
    StorageCodec.TURBOQUANT_4B,
    StorageCodec.INT4_RHT_ZP,
    StorageCodec.SEL2_HAD_INT6,
})

CODEC_BPE: dict[StorageCodec, float] = {
    StorageCodec.BF16: 16.00,
    StorageCodec.HAD_INT4: 4.25,
    StorageCodec.SEL2_HAD_INT4: 5.00,
    StorageCodec.HAD_INT6: 6.25,
    StorageCodec.HAD_INT8: 8.25,
    StorageCodec.LUT4_16: 4.00,
    StorageCodec.NVFP4: 4.50,
    StorageCodec.MXFP8: 8.25,
    StorageCodec.RVQ_27B: 3.75,
    StorageCodec.BS46: 5.25,
    StorageCodec.TURBOQUANT_4B: 4.25,
    StorageCodec.INT4_RHT_ZP: 4.50,
    StorageCodec.SEL2_HAD_INT6: 7.00,
    StorageCodec.ROUTER_SUBSPACE_4B: 5.00,
    StorageCodec.ROUTER_SUBSPACE_6B: 7.00,
    StorageCodec.STREAM_LUT_I8: 2.00,
}

CODEC_SNR_DB: dict[StorageCodec, float] = {
    StorageCodec.BF16: 52.0,
    StorageCodec.HAD_INT4: 19.4,
    StorageCodec.SEL2_HAD_INT4: 22.8,
    StorageCodec.HAD_INT6: 31.9,
    StorageCodec.HAD_INT8: 39.7,
    StorageCodec.LUT4_16: 21.0,
    StorageCodec.NVFP4: 22.5,
    StorageCodec.MXFP8: 34.0,
    StorageCodec.RVQ_27B: 18.8,
    StorageCodec.BS46: 27.5,
    StorageCodec.TURBOQUANT_4B: 21.8,
    StorageCodec.INT4_RHT_ZP: 22.0,
    StorageCodec.SEL2_HAD_INT6: 34.5,
    StorageCodec.ROUTER_SUBSPACE_4B: 23.0,
    StorageCodec.ROUTER_SUBSPACE_6B: 33.0,
    StorageCodec.STREAM_LUT_I8: 15.5,
}


# ---- Calibrated Apple Silicon M5 (M5 Ultra / M5 Max / M4 Pro) Hardware Roofline ----
@dataclass(frozen=True)
class AS5KernelSpec:
    name: str
    codec: StorageCodec
    exec_codomain: ExecCodomain
    domains: tuple[DataDomain, ...]
    bpe_storage: float
    bpe_act: float
    peak_tflops: float
    bw_gbs: float
    enc_gbs: float
    dec_gbs: float
    alpha_enc_us: float
    alpha_dec_us: float
    alpha_launch_us: float
    kl_weight: float
    kl_act: float
    kl_kv: float
    kl_router: float
    snr_db: float
    requires_aot: bool = False
    hdr_bytes_fixed: float = 0.0
    supports_had_passthrough: bool = False
    fp32_native: bool = False

    def kl_for_domain(self, domain: DataDomain) -> float:
        if domain == DataDomain.WEIGHT:
            return self.kl_weight
        if domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
            return self.kl_kv
        if domain == DataDomain.ROUTER_ACT:
            return self.kl_router
        return self.kl_act

    def linear_time_us(
        self,
        m: int,
        n: int,
        k: int,
        *,
        slack_us: float = 0.0,
        skip_had_enc: bool = False,
    ) -> float:
        flops = 2.0 * float(m) * float(n) * float(k)
        # Small-M SIMD_GEMV is bandwidth-bound; large-M uses NAX MPP.
        eff_tf = self.peak_tflops if m > 8 else min(self.peak_tflops, max(4.0, self.peak_tflops * 0.25))
        t_comp = (flops / (eff_tf * 1e12)) * 1e6 if eff_tf > 0.0 else 1e9
        w_bytes = float(n) * float(k) * (self.bpe_storage / 8.0)
        a_bytes = float(m) * float(k) * (self.bpe_act / 8.0)
        o_bytes = float(m) * float(n) * 2.0
        t_mem = ((w_bytes + a_bytes + o_bytes) / (self.bw_gbs * 1e9)) * 1e6
        # Fused register/SRAM-amortized weight unpack eliminates BF16 HBM writeback present in standalone dec_gbs.
        fused_dec_gbs = self.dec_gbs * (1.0 + self.bpe_storage / 16.0)
        t_dec = ((w_bytes / (fused_dec_gbs * 1e9)) * 1e6) if fused_dec_gbs > 0.0 else 0.0
        if skip_had_enc and self.supports_had_passthrough:
            t_enc = 0.0
        elif self.enc_gbs > 0.0 and not self.requires_aot and self.bpe_act < 16.0:
            a_bf16_bytes = float(m) * float(k) * 2.0
            t_enc = self.alpha_enc_us + (a_bf16_bytes / (self.enc_gbs * 1e9)) * 1e6
        else:
            t_enc = 0.0
        exposed_enc = max(0.0, t_enc - slack_us)
        return self.alpha_launch_us + exposed_enc + max(t_comp, t_mem, t_dec)

    def kv_time_us(
        self,
        bs: int,
        q_len: int,
        kv_len: int,
        n_q: int,
        n_kv: int,
        head_dim: int,
        *,
        is_hot: bool = False,
        slack_us: float = 0.0,
    ) -> float:
        flops = 4.0 * float(bs) * float(n_q) * float(q_len) * float(kv_len) * float(head_dim)
        t_comp = (flops / (self.peak_tflops * 1e12)) * 1e6 if self.peak_tflops > 0.0 else 1e9
        q_tiles = max(1, (q_len + 3) // 4) if q_len > 1 else 1
        # K and V both stored (factor 2) unless K=V; fused SRAM/ADC_LUT decode avoids BF16 HBM writeback.
        kv_elems = 2.0 * float(bs) * float(n_kv) * float(kv_len) * float(head_dim)
        kv_bytes = kv_elems * (self.bpe_storage / 8.0) * q_tiles
        qo_bytes = 2.0 * float(bs) * float(n_q) * float(q_len) * float(head_dim) * 2.0
        t_mem = ((kv_bytes + qo_bytes) / (self.bw_gbs * 1e9)) * 1e6
        fused_dec_gbs = self.dec_gbs * (1.0 + self.bpe_storage / 16.0)
        t_dec = ((kv_bytes / (fused_dec_gbs * 1e9)) * 1e6) if fused_dec_gbs > 0.0 else 0.0
        # Hot KV pays online write-encode cost for newly appended tokens; cold KV amortizes encode across many decode steps.
        if is_hot and self.enc_gbs > 0.0:
            new_kv_bf16 = 2.0 * float(bs) * float(n_kv) * float(max(1, q_len)) * float(head_dim) * 2.0
            t_enc = self.alpha_enc_us + (new_kv_bf16 / (self.enc_gbs * 1e9)) * 1e6
        else:
            t_enc = 0.0
        exposed_enc = max(0.0, t_enc - slack_us)
        return self.alpha_launch_us + exposed_enc + max(t_comp, t_mem, t_dec)

    def comm_time_us(
        self,
        n_elems: int,
        link_gbps: float,
        *,
        slack_us: float = 0.0,
        pipelined: bool = True,
    ) -> float:
        bf16_bytes = float(n_elems) * 2.0
        t_enc = (
            (self.alpha_enc_us + (bf16_bytes / (self.enc_gbs * 1e9)) * 1e6)
            if self.enc_gbs > 0.0
            else 0.0
        )
        t_dec = (
            (self.alpha_dec_us + (bf16_bytes / (self.dec_gbs * 1e9)) * 1e6)
            if self.dec_gbs > 0.0
            else 0.0
        )
        wire_bytes = self.hdr_bytes_fixed + bf16_bytes * (self.bpe_storage / 16.0)
        # link_gbps is in Gbps (gigabits/sec) -> bytes/us = (link_gbps * 1e9 / 8) / 1e6 = link_gbps * 125.0
        t_wire = wire_bytes / (max(link_gbps, 1.0) * 125.0)
        exposed_enc = max(0.0, t_enc - slack_us)
        if pipelined:
            return exposed_enc + max(t_wire, t_dec)
        return exposed_enc + t_wire + t_dec

    def time_us(
        self,
        domain: DataDomain,
        shape: tuple[int, ...],
        *,
        link_gbps: float = 80.0,
        slack_us: float = 0.0,
        skip_had_enc: bool = False,
        pipelined: bool = True,
    ) -> float:
        if domain == DataDomain.WEIGHT:
            if len(shape) == 3:
                m, n, k = int(shape[0]), int(shape[1]), int(shape[2])
            elif len(shape) == 2:
                m, n, k = 1, int(shape[0]), int(shape[1])
            else:
                raise ValueError(f"WEIGHT domain expects (M, N, K) or (N, K), got {shape}")
            return self.linear_time_us(m, n, k, slack_us=slack_us, skip_had_enc=skip_had_enc)
        if domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
            if len(shape) == 6:
                bs, q_len, kv_len, n_q, n_kv, head_dim = (int(x) for x in shape)
            elif len(shape) == 4:
                bs, kv_len, n_kv, head_dim = (int(x) for x in shape)
                q_len, n_q = 1, n_kv * 4
            elif len(shape) == 2:
                kv_len, head_dim = int(shape[0]), int(shape[1])
                bs, q_len, n_q, n_kv = 1, 1, 16, 4
            else:
                raise ValueError(f"KV domain expects 6-, 4-, or 2-tuple shape, got {shape}")
            return self.kv_time_us(
                bs, q_len, kv_len, n_q, n_kv, head_dim,
                is_hot=(domain == DataDomain.KV_HOT),
                slack_us=slack_us,
            )
        n_elems = math.prod(int(x) for x in shape)
        return self.comm_time_us(n_elems, link_gbps, slack_us=slack_us, pipelined=pipelined)


@dataclass(frozen=True)
class _CodecQualityPrior:
    """Hardware-independent domain/distortion metadata for a StorageCodec.

    Contains ZERO hardware speeds (TFLOP/s, GB/s, launch latencies). All
    hardware performance parameters are derived functionally by
    ``build_node_kernel_specs(node_arch)``.
    """

    name: str
    codec: StorageCodec
    preferred_codomain: ExecCodomain
    preferred_operand: HwOperand
    domains: tuple[DataDomain, ...]
    bpe_act: float
    kl_weight: float
    kl_act: float
    kl_kv: float
    kl_router: float
    snr_db: float
    fp32_native_sm120: bool = False


# Empirical FP32-referenced Inkling-2-Mini & Gemma-4 distortion priors (data-only,
# independent of silicon):
_CODEC_QUALITY_PRIORS: tuple[_CodecQualityPrior, ...] = (
    _CodecQualityPrior(
        "bf16", StorageCodec.BF16, ExecCodomain.MPP_F16, HwOperand.BF16,
        (DataDomain.WEIGHT, DataDomain.RESIDUAL_ACT, DataDomain.KV_HOT, DataDomain.KV_COLD, DataDomain.ROUTER_ACT, DataDomain.WIRE_COMM),
        16.00, 0.000074, 0.00020, 0.00010, 0.00010, 53.2, False,
    ),
    _CodecQualityPrior(
        "had_int8", StorageCodec.HAD_INT8, ExecCodomain.MPP_I8, HwOperand.I8,
        (DataDomain.WEIGHT, DataDomain.RESIDUAL_ACT, DataDomain.KV_HOT, DataDomain.KV_COLD, DataDomain.WIRE_COMM),
        8.25, 0.000562, 0.00103, 0.00083, 0.00450, 45.8, False,
    ),
    _CodecQualityPrior(
        "had_int6_pk", StorageCodec.HAD_INT6, ExecCodomain.MPP_I8, HwOperand.I8,
        (DataDomain.WEIGHT, DataDomain.RESIDUAL_ACT, DataDomain.KV_HOT, DataDomain.KV_COLD, DataDomain.WIRE_COMM),
        8.00, 0.007092, 0.00420, 0.00150, 0.01200, 34.5, False,
    ),
    _CodecQualityPrior(
        "had_int4_pk", StorageCodec.HAD_INT4, ExecCodomain.MPP_I8, HwOperand.I8,
        (DataDomain.WEIGHT, DataDomain.KV_COLD, DataDomain.WIRE_COMM),
        8.00, 0.115249, 0.01200, 0.00480, 0.03500, 21.7, False,
    ),
    _CodecQualityPrior(
        "sel2_had_int4", StorageCodec.SEL2_HAD_INT4, ExecCodomain.MPP_F16, HwOperand.BF16,
        (DataDomain.WEIGHT, DataDomain.KV_COLD, DataDomain.WIRE_COMM),
        16.00, 0.060481, 0.00650, 0.00240, 0.02000, 23.9, False,
    ),
    _CodecQualityPrior(
        "sel2_had_int6", StorageCodec.SEL2_HAD_INT6, ExecCodomain.MPP_F16, HwOperand.BF16,
        (DataDomain.WEIGHT, DataDomain.KV_HOT, DataDomain.KV_COLD),
        16.00, 0.003986, 0.00180, 0.00095, 0.00600, 36.7, False,
    ),
    _CodecQualityPrior(
        "lut4_16_rvq2s", StorageCodec.LUT4_16, ExecCodomain.MPP_F16, HwOperand.FP8,
        (DataDomain.WEIGHT, DataDomain.KV_COLD),
        16.00, 0.00320, 0.03000, 0.01176, 0.04000, 21.0, False,
    ),
    _CodecQualityPrior(
        "nvfp4", StorageCodec.NVFP4, ExecCodomain.MPP_F16, HwOperand.FP4,
        (DataDomain.WEIGHT,),
        4.50, 0.106946, 0.00800, 0.00420, 0.02500, 22.6, True,
    ),
    _CodecQualityPrior(
        "mxfp8", StorageCodec.MXFP8, ExecCodomain.MPP_F16, HwOperand.FP8,
        (DataDomain.WEIGHT, DataDomain.RESIDUAL_ACT, DataDomain.KV_HOT),
        8.00, 0.007179, 0.00120, 0.00080, 0.00350, 33.2, True,
    ),
    _CodecQualityPrior(
        "kalomaze_27b_adc", StorageCodec.RVQ_27B, ExecCodomain.ADC_LUT, HwOperand.BF16,
        (DataDomain.KV_COLD,),
        16.00, 0.02500, 0.02500, 0.00633, 0.05000, 18.8, False,
    ),
    _CodecQualityPrior(
        "bs46", StorageCodec.BS46, ExecCodomain.MPP_F16, HwOperand.BF16,
        (DataDomain.WEIGHT, DataDomain.KV_COLD),
        16.00, 0.00110, 0.00300, 0.00160, 0.01500, 27.5, False,
    ),
    _CodecQualityPrior(
        "turboquant_4b", StorageCodec.TURBOQUANT_4B, ExecCodomain.MPP_F16, HwOperand.BF16,
        (DataDomain.KV_COLD,),
        16.00, 0.00400, 0.01400, 0.00320, 0.03000, 21.8, False,
    ),
    _CodecQualityPrior(
        "int4_rht_zp", StorageCodec.INT4_RHT_ZP, ExecCodomain.MPP_F16, HwOperand.BF16,
        (DataDomain.WEIGHT, DataDomain.KV_HOT, DataDomain.KV_COLD),
        16.00, 0.00340, 0.00950, 0.00280, 0.02500, 22.0, False,
    ),
    _CodecQualityPrior(
        "router_subspace_4b", StorageCodec.ROUTER_SUBSPACE_4B, ExecCodomain.MPP_F16, HwOperand.BF16,
        (DataDomain.ROUTER_ACT, DataDomain.WIRE_COMM),
        5.06, 0.00500, 0.00010, 0.00500, 0.0, 28.0, True,
    ),
    _CodecQualityPrior(
        "router_subspace_6b", StorageCodec.ROUTER_SUBSPACE_6B, ExecCodomain.MPP_F16, HwOperand.BF16,
        (DataDomain.ROUTER_ACT, DataDomain.WIRE_COMM),
        7.06, 0.00120, 0.00001, 0.00150, 0.0, 36.0, True,
    ),
    _CodecQualityPrior(
        "stream_lut_i8_b2", StorageCodec.STREAM_LUT_I8, ExecCodomain.MPP_I8, HwOperand.I8,
        (DataDomain.WEIGHT, DataDomain.KV_COLD),
        4.25, 0.08500, 0.08500, 0.02500, 0.09500, 15.5, False,
    ),
)


def build_node_kernel_specs(
    target: str | NodeArch,
    *,
    name_prefix: str | None = None,
) -> tuple[AS5KernelSpec, ...]:
    """Functionally derive ``AS5KernelSpec`` entries from ``NodeArch`` x ``CodecStructure``.

    Replaces hardcoded ``AS5_M5_MAX_REGISTRY``, ``_scale_registry``,
    ``AS5_M5_ULTRA_REGISTRY``, ``AS5_M4_PRO_REGISTRY``, and ``SM120_RTX5090_REGISTRY``.
    Automatically adapts execution codomain and throughput to the node's native
    MMA units (e.g. M4 Pro has no NAX I8 -> MPP_F16; SM120 has native FP4 -> 1040T).
    """
    node = get_node_arch(target)
    prefix = (
        f"{node.sku_id}_"
        if name_prefix is None and node.sku_id != "m5_max"
        else (f"{name_prefix}_" if name_prefix else "")
    )
    is_sm120 = node.backend == "cuda_sm120"
    out: list[AS5KernelSpec] = []
    for p in _CODEC_QUALITY_PRIORS:
        struct = STORAGE_CODEC_STRUCTURES[p.codec]
        enc_gbs, dec_gbs = derive_codec_bw(node, struct, basis_hoisted=False)

        # Select native hardware operand supported on THIS node.
        operand = p.preferred_operand
        if not node.supports_mma(operand):
            best_op = node.best_mma_operand(struct.supported_operands())
            operand = best_op if best_op is not None else HwOperand.BF16

        # Select execution codomain consistent with native hardware support.
        if is_sm120 and p.codec == StorageCodec.BF16:
            codomain = ExecCodomain.SIMD_GEMV
            peak_tf = node.alu_f32_tflops
        elif p.preferred_codomain == ExecCodomain.ADC_LUT:
            codomain = ExecCodomain.ADC_LUT
            peak_tf = node.mma_tflops(HwOperand.BF16) or node.alu_f32_tflops
        elif operand == HwOperand.I8 and node.supports_mma(HwOperand.I8):
            codomain = ExecCodomain.MPP_I8
            # Account for unpack ALU ceiling on bit-packed formats if tighter than MMA.
            raw_tf = node.mma_tflops(HwOperand.I8)
            unpack_ops = struct.unpack_ops(HwOperand.I8) or 0.0
            peak_tf = raw_tf if unpack_ops <= 1.5 else raw_tf / (1.0 + 0.12 * unpack_ops)
        elif node.supports_mma(operand):
            codomain = ExecCodomain.MPP_F16
            raw_tf = node.mma_tflops(operand)
            unpack_ops = struct.unpack_ops(operand) or 0.0
            peak_tf = raw_tf if unpack_ops <= 1.0 else raw_tf / (1.0 + 0.08 * unpack_ops)
        else:
            codomain = ExecCodomain.SIMD_GEMV
            peak_tf = node.alu_f32_tflops

        bpe_act = p.bpe_act
        if not node.supports_mma(HwOperand.FP4) and p.codec == StorageCodec.NVFP4:
            bpe_act = 16.0
        if not node.supports_mma(HwOperand.FP8) and p.codec == StorageCodec.MXFP8:
            bpe_act = 16.0

        alpha_enc = 0.0 if p.codec == StorageCodec.BF16 else round(node.launch_alpha_us + (1.0 if struct.basis_ops_per_elem > 0 else 0.3) + (10.0 if struct.requires_aot else 0.0), 2)
        alpha_dec = 0.0 if p.codec == StorageCodec.BF16 else round(node.launch_alpha_us + (0.6 if struct.basis_ops_per_elem > 0 else 0.2) + (3.0 if struct.sram_lut_bytes > 0 else 0.0), 2)
        fp32_native = p.fp32_native_sm120 if is_sm120 else True
        out.append(
            AS5KernelSpec(
                name=f"{prefix}{p.name}",
                codec=p.codec,
                exec_codomain=codomain,
                domains=p.domains,
                bpe_storage=struct.bpe_payload,
                bpe_act=bpe_act,
                peak_tflops=round(peak_tf, 2),
                bw_gbs=round(node.total_dram_bw_gbs, 2),
                enc_gbs=enc_gbs,
                dec_gbs=dec_gbs,
                alpha_enc_us=alpha_enc,
                alpha_dec_us=alpha_dec,
                alpha_launch_us=node.launch_alpha_us,
                kl_weight=p.kl_weight,
                kl_act=p.kl_act,
                kl_kv=p.kl_kv,
                kl_router=p.kl_router,
                snr_db=p.snr_db,
                requires_aot=struct.requires_aot,
                hdr_bytes_fixed=struct.header_bytes_fixed,
                supports_had_passthrough=struct.supports_had_passthrough,
                fp32_native=fp32_native,
            )
        )
    return tuple(out)


AS5_M5_MAX_REGISTRY: tuple[AS5KernelSpec, ...] = build_node_kernel_specs(
    M5_MAX_NODE, name_prefix=""
)
AS5_M5_ULTRA_REGISTRY: tuple[AS5KernelSpec, ...] = build_node_kernel_specs(
    M5_ULTRA_NODE, name_prefix="m5ultra"
)
AS5_M4_PRO_REGISTRY: tuple[AS5KernelSpec, ...] = build_node_kernel_specs(
    M4_PRO_NODE, name_prefix="m4pro"
)
SM120_RTX5090_REGISTRY: tuple[AS5KernelSpec, ...] = build_node_kernel_specs(
    RTX_5090_NODE, name_prefix="sm120_rtx5090"
)

AS5_HARDWARE_REGISTRIES: dict[str, tuple[AS5KernelSpec, ...]] = {
    "m5_ultra": AS5_M5_ULTRA_REGISTRY,
    "m5_max": AS5_M5_MAX_REGISTRY,
    "m4_pro": AS5_M4_PRO_REGISTRY,
    "sm120_rtx5090": SM120_RTX5090_REGISTRY,
}
HARDWARE_REGISTRIES = AS5_HARDWARE_REGISTRIES


def get_hardware_registry(target: str | NodeArch) -> tuple[AS5KernelSpec, ...]:
    """Return derived ``AS5KernelSpec`` tuple for any registered or custom ``NodeArch``."""
    if isinstance(target, NodeArch):
        return build_node_kernel_specs(target)
    key = target.strip().lower().replace("-", "_")
    if key in AS5_HARDWARE_REGISTRIES:
        return AS5_HARDWARE_REGISTRIES[key]
    return build_node_kernel_specs(get_node_arch(key))


def _resolve_kernel_registry(
    registry: tuple[AS5KernelSpec, ...] | None = None,
    node: str | NodeArch | None = None,
) -> tuple[AS5KernelSpec, ...]:
    """Derive the active ``AS5KernelSpec`` table from ``NodeArch`` unless explicitly supplied."""
    if registry is not None:
        return registry
    return get_hardware_registry(node if node is not None else M5_ULTRA_NODE)


def resolve_exec_codomain(
    codec: StorageCodec,
    m: int,
    *,
    is_qk_dot: bool = False,
    target: str | None = None,
) -> ExecCodomain:
    """Resolve ExecCodomain.AUTO using exact hardware roofline & admission rules."""
    if is_qk_dot and codec == StorageCodec.RVQ_27B:
        ec = ExecCodomain.ADC_LUT
    elif m <= 8:
        ec = ExecCodomain.SIMD_GEMV
    elif codec in MPP_I8_CODECS:
        ec = ExecCodomain.MPP_I8
    else:
        ec = ExecCodomain.MPP_F16
    if target is not None:
        admit_storage_codec_pair(codec, ec, target=target)
    return ec


def resolve_exec_codomain_checked(
    codec: StorageCodec,
    exec_codomain: ExecCodomain,
    m: int,
    *,
    is_qk_dot: bool = False,
    target: str = "sm120_rtx5090",
    require_fp32_native: bool = False,
) -> ExecCodomain:
    """Resolve `AUTO` or validate an explicit `(StorageCodec, ExecCodomain)` pair."""
    if exec_codomain == ExecCodomain.AUTO:
        ec = resolve_exec_codomain(codec, m, is_qk_dot=is_qk_dot)
    else:
        ec = exec_codomain
    admit_storage_codec_pair(
        codec,
        ec,
        target=target,
        require_fp32_native=require_fp32_native,
    )
    return ec


@dataclass(frozen=True)
class AS5CodecSelection:
    spec: AS5KernelSpec
    codec: StorageCodec
    exec_codomain: ExecCodomain
    predicted_us: float
    kl: float
    bpe: float
    domain: DataDomain
    pareto_frontier: tuple[str, ...] = ()


def prune_as5_pareto(
    candidates: list[AS5KernelSpec],
    score_fn: Callable[[AS5KernelSpec], float],
    domain: DataDomain,
) -> list[AS5KernelSpec]:
    """Exact Pareto-undominated subset minimizing (latency_us, kl_for_domain, bpe_storage)."""
    pts = [(c, float(score_fn(c)), c.kl_for_domain(domain), c.bpe_storage) for c in candidates]
    hull: list[AS5KernelSpec] = []
    for i, (ci, ti, ki, bi) in enumerate(pts):
        dominated = False
        for j, (cj, tj, kj, bj) in enumerate(pts):
            if i == j:
                continue
            if tj <= ti and kj <= ki and bj <= bi and (tj < ti or kj < ki or bj < bi):
                dominated = True
                break
        if not dominated:
            hull.append(ci)
    hull.sort(key=lambda c: float(score_fn(c)))
    return hull


def select_as5_codec(
    domain: DataDomain,
    shape: tuple[int, ...],
    link_gbps: float = 80.0,
    max_kl: float = 0.005,
    slack_us: float = 0.0,
    allow_aot: bool = True,
    *,
    min_snr_db: float | None = None,
    max_bpe: float | None = None,
    max_latency_us: float | None = None,
    allowed_codecs: frozenset[StorageCodec] | None = None,
    registry: tuple[AS5KernelSpec, ...] | None = None,
    node: str | NodeArch | None = None,
    skip_had_enc: bool = False,
    pipelined: bool = True,
    fail_closed: bool = False,
    contract: WorkloadContract | None = None,
) -> AS5CodecSelection:
    """Closed-form Pareto selector choosing domain-specialized codecs from distortion, latency, & capacity bounds.

    Explicitly separates RESIDUAL_ACT / WIRE_COMM, KV_HOT, KV_COLD, WEIGHT, and ROUTER_ACT:
      - ROUTER_ACT: preserves exact FP32 router subspace (ROUTER_SUBSPACE_4B / 6B, kl_router=0).
      - KV_HOT: rejects offline AOT codecs; favors fast online-encodable HAD_INT8 / HAD_INT6 / BF16.
      - KV_COLD: exploits SRAM-amortized ADC_LUT (RVQ_27B) or TURBOQUANT_4B / HAD_INT6 under max_kl & min_snr_db.
      - WEIGHT: minimizes linear GEMV/MPP roofline latency subject to min_snr_db, max_kl, and wired-memory max_bpe.
      - RESIDUAL_ACT / WIRE_COMM: optimizes encode + wire + decode on link_gbps with async slack_us.
    """
    eff_registry = _resolve_kernel_registry(registry, node)
    eff_fail_closed = fail_closed or (
        contract is not None and not contract.allow_bf16_auto
    )
    require_fp32_native = (
        contract is not None and "fp32_native" in contract.mandatory_features
    )
    eff_allow_aot = allow_aot and (domain in (DataDomain.WEIGHT, DataDomain.KV_COLD))
    cands = [
        c
        for c in eff_registry
        if domain in c.domains
        and c.kl_for_domain(domain) <= max_kl
        and (min_snr_db is None or c.snr_db >= float(min_snr_db))
        and (max_bpe is None or c.bpe_storage <= float(max_bpe))
        and (allowed_codecs is None or c.codec in allowed_codecs)
        and (eff_allow_aot or not c.requires_aot)
        and (not require_fp32_native or c.fp32_native)
    ]
    if max_latency_us is not None and cands:
        lat_ok = [
            c
            for c in cands
            if c.time_us(
                domain,
                shape,
                link_gbps=link_gbps,
                slack_us=slack_us,
                skip_had_enc=skip_had_enc,
                pipelined=pipelined,
            )
            <= float(max_latency_us)
        ]
        if lat_ok or eff_fail_closed:
            cands = lat_ok
    # For ROUTER_ACT, prefer subspace-preserving codecs unless payload is tiny (<= 16 KiB BF16).
    if domain == DataDomain.ROUTER_ACT:
        n_elems = math.prod(int(x) for x in shape)
        if n_elems * 2 > 16384:
            subspace_cands = [
                c for c in cands if c.codec in (StorageCodec.ROUTER_SUBSPACE_4B, StorageCodec.ROUTER_SUBSPACE_6B)
            ]
            if subspace_cands:
                cands = subspace_cands

    if not cands:
        if eff_fail_closed:
            raise NoFeasiblePlanError(
                f"No feasible codec for domain={domain.value}, max_kl={max_kl}, "
                f"min_snr_db={min_snr_db}, max_bpe={max_bpe}, max_latency_us={max_latency_us}, "
                f"allow_aot={allow_aot}, require_fp32_native={require_fp32_native}"
            )
        # If max_bpe ruled out everything at the requested KL/SNR, filter to the minimum-KL band
        # (within 1.35x of best achievable KL under max_bpe) so distributional shift — not naive SNR —
        # governs capacity-constrained selection before breaking ties by roofline latency.
        if max_bpe is not None:
            fit_bpe = [
                c
                for c in eff_registry
                if domain in c.domains
                and c.bpe_storage <= float(max_bpe)
                and (allowed_codecs is None or c.codec in allowed_codecs)
                and (eff_allow_aot or not c.requires_aot)
            ]
            if fit_bpe:
                best_kl = min(c.kl_for_domain(domain) for c in fit_bpe)
                cands = [c for c in fit_bpe if c.kl_for_domain(domain) <= max(best_kl * 1.35, best_kl + 1e-4)]
        if not cands:
            cands = [c for c in eff_registry if c.codec == StorageCodec.BF16]
        if not cands:
            raise NoFeasiblePlanError(
                f"No feasible codec and no BF16 entry in registry for domain={domain.value}"
            )

    def _score(c: AS5KernelSpec) -> float:
        return c.time_us(
            domain,
            shape,
            link_gbps=link_gbps,
            slack_us=slack_us,
            skip_had_enc=skip_had_enc,
            pipelined=pipelined,
        )

    frontier = prune_as5_pareto(cands, _score, domain)
    best = min(cands, key=lambda c: (_score(c), c.kl_for_domain(domain), c.bpe_storage))
    t_best = _score(best)

    if domain == DataDomain.WEIGHT:
        m = int(shape[0]) if len(shape) == 3 else 1
        ec = resolve_exec_codomain(best.codec, m)
        if node is not None and ec == ExecCodomain.MPP_I8 and not get_node_arch(node).supports_mma(HwOperand.I8):
            ec = best.exec_codomain
    elif domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
        ec = ExecCodomain.ADC_LUT if best.codec == StorageCodec.RVQ_27B else best.exec_codomain
    else:
        ec = best.exec_codomain

    return AS5CodecSelection(
        spec=best,
        codec=best.codec,
        exec_codomain=ec,
        predicted_us=round(t_best, 3),
        kl=best.kl_for_domain(domain),
        bpe=best.bpe_storage,
        domain=domain,
        pareto_frontier=tuple(c.name for c in frontier),
    )


# ---- TP-Safe BlockSplit Column Partition Solver ----
@dataclass(frozen=True)
class AS5BlockSplitPlan:
    """TP-safe [K_bulk | K_mid | K_hp] column partition with upward-only remainder alignment."""

    k_total: int
    k_local: int
    k_bulk: int
    k_mid: int
    k_hp: int
    bulk_codec: StorageCodec
    mid_codec: StorageCodec
    hp_codec: StorageCodec
    tp_size: int
    tp_rank: int
    perm_indices: tuple[int, ...]
    predicted_us: float
    predicted_snr_db: float


def _find_codec_spec(
    codec: StorageCodec,
    registry: tuple[AS5KernelSpec, ...],
    *,
    fail_closed: bool = False,
) -> AS5KernelSpec:
    for s in registry:
        if s.codec == codec:
            return s
    if fail_closed:
        raise NoFeasiblePlanError(
            f"StorageCodec.{codec.name} is not available in target hardware registry"
        )
    for s in registry:
        if s.codec == StorageCodec.BF16:
            return s
    if not registry:
        raise NoFeasiblePlanError("Hardware registry is empty")
    return registry[0]


def solve_as5_block_split(
    channel_norms: list[float] | tuple[float, ...] | None,
    k_total: int,
    min_snr_db: float = 28.0,
    tp_size: int = 1,
    tp_rank: int = 0,
    *,
    m: int = 1,
    n: int = 4096,
    bulk_codec: StorageCodec = StorageCodec.HAD_INT4,
    mid_codec: StorageCodec = StorageCodec.HAD_INT6,
    hp_codec: StorageCodec = StorageCodec.BF16,
    align_bulk: int = 64,
    align_mid: int = 64,
    registry: tuple[AS5KernelSpec, ...] | None = None,
    node: str | NodeArch | None = None,
    fail_closed: bool = False,
    contract: WorkloadContract | None = None,
) -> AS5BlockSplitPlan:
    """Solve optimal [K_bulk | K_mid | K_hp] column partition with TP-safe upward alignment.

    Remainder channels are ALWAYS promoted upward (bulk -> mid -> hp), never demoted to a
    lower-precision tier, guaranteeing SNR >= min_snr_db and identical tier alignment across TP ranks.
    """
    eff_registry = _resolve_kernel_registry(registry, node)
    eff_fail_closed = fail_closed or (contract is not None)
    tp = max(1, int(tp_size))
    rank = max(0, min(int(tp_rank), tp - 1))
    kt = int(k_total)
    if kt <= 0:
        raise ValueError(f"k_total must be positive, got {kt}")

    if channel_norms is None:
        # Heavy-tailed Zipf outlier distribution matching LLM down_proj / gate_up_proj activations.
        norms = [math.sqrt(10.0 / ((i + 1) ** 1.15)) for i in range(kt)]
    else:
        norms = [float(x) for x in channel_norms]
        if len(norms) != kt:
            raise ValueError(f"channel_norms length {len(norms)} != k_total {kt}")

    # Shard channels across TP ranks (contiguous rank slices) so each rank partitions its exact local K.
    base_k = kt // tp
    rem_k = kt % tp
    start_k = rank * base_k + min(rank, rem_k)
    k_local = base_k + (1 if rank < rem_k else 0)
    local_norms = norms[start_k : start_k + k_local]

    # Sort local channels descending by energy (norm^2) so highest-energy outliers go to HP.
    ranked_desc = sorted(range(k_local), key=lambda idx: local_norms[idx] * local_norms[idx], reverse=True)
    energies_desc = [local_norms[i] * local_norms[i] for i in ranked_desc]
    tot_e = max(sum(energies_desc), 1e-12)
    pref = [0.0] * (k_local + 1)
    for i, e in enumerate(energies_desc):
        pref[i + 1] = pref[i] + e

    spec_bulk = _find_codec_spec(bulk_codec, eff_registry, fail_closed=eff_fail_closed)
    spec_mid = _find_codec_spec(mid_codec, eff_registry, fail_closed=eff_fail_closed)
    spec_hp = _find_codec_spec(hp_codec, eff_registry, fail_closed=eff_fail_closed)

    eps_bulk = 10.0 ** (-spec_bulk.snr_db / 10.0)
    eps_mid = 10.0 ** (-spec_mid.snr_db / 10.0)
    eps_hp = 10.0 ** (-spec_hp.snr_db / 10.0)

    # TP-safe upward alignment: bulk is floored to align_bulk (excess promoted to mid);
    # mid is floored to align_mid (excess promoted to hp -> NEVER demotes a channel!).
    best_tuple: tuple[float, int, int, int, float] | None = None
    hp_cands = sorted(set([0, 16, 32, 64, 128, 256, 512, k_local] + [x for x in range(0, k_local + 1, align_mid)]))

    for raw_hp in hp_cands:
        if raw_hp > k_local:
            continue
        rem_after_hp = k_local - raw_hp
        # Bulk candidates aligned to align_bulk; any remainder promotes upward into mid/hp!
        max_bulk = (rem_after_hp // align_bulk) * align_bulk
        for k_bulk in range(0, max_bulk + 1, align_bulk):
            rem_mid_hp = k_local - k_bulk
            raw_mid = rem_mid_hp - raw_hp
            if raw_mid < 0:
                continue
            # Promote any non-align_mid remainder upward from mid into hp!
            k_mid = (raw_mid // align_mid) * align_mid
            k_hp = k_local - k_bulk - k_mid

            e_hp = pref[k_hp]
            e_mid = pref[k_hp + k_mid] - e_hp
            e_bulk = tot_e - pref[k_hp + k_mid]
            noise = e_hp * eps_hp + e_mid * eps_mid + e_bulk * eps_bulk
            snr = 10.0 * math.log10(tot_e / max(noise, 1e-30))
            if snr < min_snr_db:
                continue

            active_tiers = int(k_bulk > 0) + int(k_mid > 0) + int(k_hp > 0)
            t_us = 1.8 if active_tiers > 1 else 0.0  # MG_OP_BLOCK_SPLIT_PACK overhead
            if k_bulk > 0:
                t_us += spec_bulk.linear_time_us(m, n, k_bulk)
            if k_mid > 0:
                t_us += spec_mid.linear_time_us(m, n, k_mid)
            if k_hp > 0:
                t_us += spec_hp.linear_time_us(m, n, k_hp)

            if best_tuple is None or t_us < best_tuple[0]:
                best_tuple = (t_us, k_bulk, k_mid, k_hp, snr)

    if best_tuple is None:
        if eff_fail_closed:
            raise NoFeasiblePlanError(
                f"No feasible BlockSplit partition satisfies min_snr_db={min_snr_db} "
                f"for k_local={k_local} (hp_codec={hp_codec.name}, snr={spec_hp.snr_db})"
            )
        # Unconstrained mode: promote all local channels to HP (exact BF16).
        t_hp = spec_hp.linear_time_us(m, n, k_local)
        best_tuple = (t_hp, 0, 0, k_local, spec_hp.snr_db)

    t_best, k_bulk, k_mid, k_hp, snr_best = best_tuple
    # Build permutation in [K_bulk | K_mid | K_hp] layout:
    # ranked_desc has [highest-energy HP | mid | lowest-energy bulk].
    hp_cols = ranked_desc[:k_hp]
    mid_cols = ranked_desc[k_hp : k_hp + k_mid]
    bulk_cols = ranked_desc[k_hp + k_mid :]
    perm = tuple(bulk_cols + mid_cols + hp_cols)

    return AS5BlockSplitPlan(
        k_total=kt,
        k_local=k_local,
        k_bulk=k_bulk,
        k_mid=k_mid,
        k_hp=k_hp,
        bulk_codec=bulk_codec,
        mid_codec=mid_codec,
        hp_codec=hp_codec,
        tp_size=tp,
        tp_rank=rank,
        perm_indices=perm,
        predicted_us=round(t_best, 3),
        predicted_snr_db=round(snr_best, 2),
    )


# ---- Heterogeneous Mixed-Precision Paged KV Policy ----
@dataclass(frozen=True)
class MixedKVPolicy:
    bos_codec: StorageCodec = StorageCodec.BF16
    hot_codec: StorageCodec = StorageCodec.HAD_INT8
    cold_codec: StorageCodec = StorageCodec.RVQ_27B
    hot_window_pages: int = 8
    column_split_hi_blocks: int = 1
    compact_slots: bool = False

    def codec_for_page(self, page_idx: int, total_pages: int, *, has_bos: bool = False) -> StorageCodec:
        if has_bos or page_idx == 0:
            return self.bos_codec
        if total_pages - page_idx <= self.hot_window_pages:
            return self.hot_codec
        return self.cold_codec

    @classmethod
    def from_pareto(
        cls,
        *,
        kv_len: int = 8192,
        n_q: int = 24,
        n_kv: int = 8,
        head_dim: int = 128,
        max_kl_hot: float = 0.0015,
        max_kl_cold: float = 0.0080,
        allow_aot: bool = True,
        hot_window_pages: int = 8,
        column_split_hi_blocks: int = 1,
        registry: tuple[AS5KernelSpec, ...] | None = None,
        node: str | NodeArch | None = None,
    ) -> MixedKVPolicy:
        eff_registry = _resolve_kernel_registry(registry, node)
        hot_sel = select_as5_codec(
            DataDomain.KV_HOT,
            (1, 1, min(kv_len, hot_window_pages * 16), n_q, n_kv, head_dim),
            max_kl=max_kl_hot,
            allow_aot=False,
            registry=eff_registry,
            node=node,
        )
        cold_sel = select_as5_codec(
            DataDomain.KV_COLD,
            (1, 1, kv_len, n_q, n_kv, head_dim),
            max_kl=max_kl_cold,
            allow_aot=allow_aot,
            registry=eff_registry,
            node=node,
        )
        return cls(
            bos_codec=StorageCodec.BF16,
            hot_codec=hot_sel.codec,
            cold_codec=cold_sel.codec,
            hot_window_pages=hot_window_pages,
            column_split_hi_blocks=column_split_hi_blocks,
        )


# ---- Explicit Mesh IR Data Structures ----
_GLOBAL_FENCE_SCOPES = frozenset({"SYSTEM", "ALL", "GLOBAL", "BARRIER"})


def _collectives_share_communicator(c1: CollectiveEffect, c2: CollectiveEffect) -> bool:
    """Return True iff two CollectiveEffects operate on overlapping communicators."""
    if c1.group_name and c2.group_name:
        return c1.group_name == c2.group_name
    if c1.group_ranks and c2.group_ranks:
        return bool(set(c1.group_ranks) & set(c2.group_ranks))
    return (not c1.group_name and not c1.group_ranks) or (
        not c2.group_name and not c2.group_ranks
    )


def _effective_collective_for_node(node: IRNode) -> CollectiveEffect | None:
    if node.effects.collective is not None:
        return node.effects.collective
    if node.kind in (
        MG_OP_ALLREDUCE,
        MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
        MG_OP_DUAL_CROSSING_NORM,
        1003,
        1006,
    ):
        ranks = tuple(int(r) for r in node.attrs.get("group_ranks", ()))
        if not ranks and node.attrs.get("explicit_tp2_p2p"):
            ranks = (0, 1)
        gname = str(
            node.attrs.get("group_name", "tp" if node.attrs.get("explicit_tp2_p2p") else "")
        )
        return CollectiveEffect(
            kind="allreduce",
            alg_class=ALG_C0_COMM,
            red_op=int(node.attrs.get("red_op", 0)),
            group_ranks=ranks,
            group_name=gname,
            payload_count=int(
                node.attrs.get(
                    "payload_count",
                    2 if node.kind in (MG_OP_DUAL_CROSSING_NORM, 1006) else 1,
                )
            ),
            sync_mode=str(node.attrs.get("sync_mode", "event")),
        )
    return None


@dataclass
class IRValue:
    name: str
    shape: tuple[int, ...]
    mg_dtype: int
    nbytes: int
    buf_id: int = -1
    buf_kind: int = MG_BUF_ARENA
    is_persistent: bool = False
    alias_of: str | None = None
    alias_byte_off: int = 0
    domain: DataDomain = DataDomain.RESIDUAL_ACT
    storage_codec: StorageCodec = StorageCodec.STREAM_LUT_I8
    in_hadamard_basis: bool = False
    basis: OrthoBasis = IDENTITY_BASIS
    shard: ShardSpec | None = None
    mem_scope: MemScope = MemScope.LOCAL_HBM
    tied_param_id: str | None = None
    provenance: NumericalProvenance | None = None
    codec_id: str = STORAGE_CODEC_TO_CANONICAL[StorageCodec.STREAM_LUT_I8]
    codec_expr: Any = None
    mixed_domain: Any = None

    def __post_init__(self) -> None:
        if self.in_hadamard_basis and self.basis == IDENTITY_BASIS:
            self.basis = RAD_FWHT64_BASIS
        elif not self.in_hadamard_basis and self.basis.is_hadamard:
            self.in_hadamard_basis = True
        default_cid = STORAGE_CODEC_TO_CANONICAL[StorageCodec.STREAM_LUT_I8]
        if self.codec_id == default_cid and self.storage_codec != StorageCodec.STREAM_LUT_I8:
            self.codec_id = STORAGE_CODEC_TO_CANONICAL.get(
                self.storage_codec, self.codec_id
            )
        elif self.storage_codec == StorageCodec.STREAM_LUT_I8 and self.codec_id != default_cid:
            cdef = CODEC_DEFINITIONS.get(self.codec_id)
            if cdef is not None and cdef.storage_codec is not None:
                self.storage_codec = cdef.storage_codec


@dataclass
class IRNode:
    kind: int
    mg_dtype: int
    inputs: list[str | None]
    outputs: list[str | None]
    u: list[int] = field(default_factory=lambda: [0] * 8)
    f: list[float] = field(default_factory=lambda: [0.0] * 4)
    crossing_spec: tuple[int, int, int, int] | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    region_id: int = 0
    branch_id: int = 0
    effects: EffectSpec = field(default_factory=EffectSpec)
    numerics: NumericsContract = NumericsContract.BIT_EXACT
    cert: LoweringCertificate | None = None


@dataclass
class MeshIRGraph:
    nodes: list[IRNode]
    values: dict[str, IRValue]
    pass_log: list[str] = field(default_factory=list)
    preds: dict[int, frozenset[int]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    _non_collective_preds: dict[int, frozenset[int]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def _root_buffer_name(self, val_name: str) -> str:
        cur = val_name
        seen: set[str] = set()
        while cur not in seen:
            seen.add(cur)
            val = self.values.get(cur)
            if val is None or val.alias_of is None:
                return cur
            cur = val.alias_of
        return val_name

    def _node_rw_roots(self, idx: int) -> tuple[set[str], set[str]]:
        node = self.nodes[idx]
        reads = [x for x in node.inputs if x is not None] + [
            x for x in node.effects.reads if x
        ]
        writes = [x for x in node.outputs if x is not None] + [
            x for x in node.effects.writes if x
        ]
        mutates = [x for x in node.effects.mutates if x]
        read_roots = {self._root_buffer_name(x) for x in reads + mutates}
        write_roots = {self._root_buffer_name(x) for x in writes + mutates}
        return read_roots, write_roots

    def _fork_structure(
        self,
    ) -> tuple[list[tuple[int, int, int]], dict[int, int | None]]:
        stack: list[tuple[int, int]] = []
        fork_pairs: list[tuple[int, int, int]] = []
        enclosing_fork: dict[int, int | None] = {}
        for i, node in enumerate(self.nodes):
            if node.kind == MG_OP_PARALLEL_FORK:
                enclosing_fork[i] = stack[-1][0] if stack else None
                stack.append((i, node.region_id))
            elif node.kind == MG_OP_PARALLEL_JOIN:
                matched_pos: int | None = None
                if stack:
                    if node.region_id != 0:
                        for pos in range(len(stack) - 1, -1, -1):
                            if stack[pos][1] == node.region_id:
                                matched_pos = pos
                                break
                    if matched_pos is None:
                        matched_pos = len(stack) - 1
                if matched_pos is not None:
                    f_idx, f_reg = stack.pop(matched_pos)
                    fork_pairs.append((f_idx, i, f_reg))
                enclosing_fork[i] = stack[-1][0] if stack else None
            else:
                enc: int | None = stack[-1][0] if stack else None
                if node.region_id != 0 and stack:
                    for f_idx, f_reg in reversed(stack):
                        if f_reg == node.region_id:
                            enc = f_idx
                            break
                enclosing_fork[i] = enc
        return fork_pairs, enclosing_fork

    def build_partial_order(self) -> dict[int, frozenset[int]]:
        """Build exact root-alias-aware causal partial order over nodes."""
        n_nodes = len(self.nodes)
        adj_preds: dict[int, set[int]] = {i: set() for i in range(n_nodes)}
        if n_nodes == 0:
            self.preds = {}
            self._non_collective_preds = {}
            return self.preds

        # 1. SSA def-use & RAW/WAR/WAW root-buffer hazards (via alias_of closure)
        last_writer: dict[str, int] = {}
        readers_since_write: dict[str, list[int]] = {}
        for j in range(n_nodes):
            read_roots, write_roots = self._node_rw_roots(j)
            for r in read_roots:
                lw = last_writer.get(r)
                if lw is not None and lw != j:
                    adj_preds[j].add(lw)
            for r in write_roots:
                lw = last_writer.get(r)
                if lw is not None and lw != j:
                    adj_preds[j].add(lw)
                for rd in readers_since_write.get(r, ()):
                    if rd != j:
                        adj_preds[j].add(rd)
            for r in read_roots - write_roots:
                readers_since_write.setdefault(r, []).append(j)
            for r in write_roots:
                last_writer[r] = j
                readers_since_write[r] = []

        # 2. Structured concurrency delimiters (MG_OP_PARALLEL_FORK / MG_OP_PARALLEL_JOIN)
        fork_pairs, enclosing_fork = self._fork_structure()
        for f_idx, j_idx, _f_reg in fork_pairs:
            for k in range(f_idx + 1, j_idx):
                if enclosing_fork.get(k) == f_idx:
                    adj_preds[k].add(f_idx)
                    adj_preds[j_idx].add(k)
            adj_preds[j_idx].add(f_idx)

            parent_f = enclosing_fork.get(f_idx)
            parent_b = self.nodes[f_idx].branch_id
            for p in range(f_idx):
                if enclosing_fork.get(p) == parent_f and (
                    parent_f is None
                    or parent_b == 0
                    or self.nodes[p].branch_id in (0, parent_b)
                ):
                    adj_preds[f_idx].add(p)
            for q in range(j_idx + 1, n_nodes):
                if enclosing_fork.get(q) == parent_f and (
                    parent_f is None
                    or parent_b == 0
                    or self.nodes[q].branch_id in (0, parent_b)
                ):
                    adj_preds[q].add(j_idx)

        # 3. Fences (fence_scope != "NONE")
        for f in range(n_nodes):
            f_scope = (self.nodes[f].effects.fence_scope or "NONE").upper()
            if f_scope == "NONE":
                continue
            enc_f = enclosing_fork.get(f)
            b_f = self.nodes[f].branch_id
            is_global = enc_f is None or b_f == 0 or f_scope in _GLOBAL_FENCE_SCOPES
            for p in range(f):
                if enclosing_fork.get(p) == enc_f and (
                    is_global or self.nodes[p].branch_id in (0, b_f)
                ):
                    adj_preds[f].add(p)
            for q in range(f + 1, n_nodes):
                if enclosing_fork.get(q) == enc_f and (
                    is_global or self.nodes[q].branch_id in (0, b_f)
                ):
                    adj_preds[q].add(f)

        self._non_collective_preds = {k: frozenset(v) for k, v in adj_preds.items()}

        # 4. Ordered collectives on the same group_name / overlapping group_ranks
        # Sibling branches inside the same PARALLEL_FORK remain unordered w.r.t.
        # shared-group collectives so product-monoid coalescing can prove
        # Mazurkiewicz independence and coalesce them into MG_OP_DUAL_CROSSING_NORM.
        prev_collectives: list[tuple[int, CollectiveEffect]] = []
        for j in range(n_nodes):
            c_j = _effective_collective_for_node(self.nodes[j])
            if c_j is None:
                continue
            for i, c_i in prev_collectives:
                if _collectives_share_communicator(
                    c_i, c_j
                ) and not self._are_sibling_fork_branches(i, j, enclosing_fork):
                    adj_preds[j].add(i)
            prev_collectives.append((j, c_j))

        self.preds = {k: frozenset(v) for k, v in adj_preds.items()}
        return self.preds

    def _are_sibling_fork_branches(
        self, a: int, b: int, enclosing_fork: dict[int, int | None]
    ) -> bool:
        enc_a = enclosing_fork.get(a)
        enc_b = enclosing_fork.get(b)
        if enc_a is None or enc_a != enc_b:
            return False
        ba = self.nodes[a].branch_id
        bb = self.nodes[b].branch_id
        return ba != 0 and bb != 0 and ba != bb

    def _ensure_preds(self) -> dict[int, frozenset[int]]:
        if not self.preds or len(self.preds) != len(self.nodes):
            return self.build_partial_order()
        return self.preds

    def _transitive_preds(
        self, *, use_non_collective: bool = False
    ) -> dict[int, frozenset[int]]:
        preds = self._ensure_preds()
        if use_non_collective and len(self._non_collective_preds) == len(self.nodes):
            preds = self._non_collective_preds
        memo: dict[int, frozenset[int]] = {}

        def _reach(node_idx: int, visiting: set[int]) -> frozenset[int]:
            if node_idx in memo:
                return memo[node_idx]
            if node_idx in visiting:
                return frozenset()
            visiting.add(node_idx)
            acc: set[int] = set(preds.get(node_idx, ()))
            for p in list(acc):
                acc.update(_reach(p, visiting))
            visiting.remove(node_idx)
            res = frozenset(acc)
            memo[node_idx] = res
            return res

        for i in range(len(self.nodes)):
            _reach(i, set())
        return memo

    def are_independent(
        self, a: int, b: int, *, allow_shared_collective: bool = False
    ) -> bool:
        """Return True iff `a` and `b` are unordered, write-disjoint, and sync-disjoint."""
        n_nodes = len(self.nodes)
        if not (0 <= a < n_nodes and 0 <= b < n_nodes):
            raise IndexError(f"Node index out of range: a={a}, b={b}, n={n_nodes}")
        if a == b:
            return False
        closure = self._transitive_preds(use_non_collective=allow_shared_collective)
        if a in closure[b] or b in closure[a]:
            return False

        ra, wa = self._node_rw_roots(a)
        rb, wb = self._node_rw_roots(b)
        if (wa & (rb | wb)) or (wb & (ra | wa)):
            return False

        fa = (self.nodes[a].effects.fence_scope or "NONE").upper()
        fb = (self.nodes[b].effects.fence_scope or "NONE").upper()
        if fa != "NONE" and fb != "NONE":
            return False
        if fa in _GLOBAL_FENCE_SCOPES or fb in _GLOBAL_FENCE_SCOPES:
            return False

        ca = _effective_collective_for_node(self.nodes[a])
        cb = _effective_collective_for_node(self.nodes[b])
        if (
            not allow_shared_collective
            and ca is not None
            and cb is not None
            and _collectives_share_communicator(ca, cb)
        ):
            _, enclosing_fork = self._fork_structure()
            if not self._are_sibling_fork_branches(a, b, enclosing_fork):
                return False
        return True

    def _value_birth_and_deaths(
        self,
        val_name: str,
        closure: dict[int, frozenset[int]],
        fork_pairs: list[tuple[int, int, int]],
    ) -> tuple[int | None, set[int], bool]:
        root_target = self._root_buffer_name(val_name)
        birth: int | None = None
        deaths: set[int] = set()
        never_dies = False

        val_obj = self.values.get(val_name)
        if val_obj is not None and val_obj.is_persistent:
            never_dies = True

        for idx, node in enumerate(self.nodes):
            writes = [x for x in node.outputs if x is not None] + [
                x for x in node.effects.writes if x
            ]
            reads = [x for x in node.inputs if x is not None] + [
                x for x in node.effects.reads if x
            ]
            mutates = [x for x in node.effects.mutates if x]

            writes_val = any(
                x == val_name or self._root_buffer_name(x) == root_target
                for x in writes + mutates
            )
            reads_val = any(
                x == val_name or self._root_buffer_name(x) == root_target
                for x in reads + mutates
            )

            if writes_val:
                if birth is None:
                    birth = idx
                deaths.add(idx)
            if reads_val:
                deaths.add(idx)
                if node.attrs.get("is_graph_output"):
                    never_dies = True

        if val_obj is not None and val_obj.mem_scope == MemScope.P2P_VISIBLE and not never_dies:
            if birth is not None and not deaths:
                deaths.add(birth)
            # 1) Extend to enclosing JOIN if born or used inside any FORK..JOIN region
            enclosing_joins = [
                j_idx
                for f_idx, j_idx, _ in fork_pairs
                if any(f_idx < d < j_idx for d in deaths)
            ]
            if enclosing_joins:
                for j_idx in enclosing_joins:
                    deaths.add(j_idx)
            else:
                # 2) Otherwise extend to earliest Retire/fence following all base deaths
                retire_cands: list[int] = []
                for idx, node in enumerate(self.nodes):
                    is_retire = (
                        node.kind == MG_OP_PARALLEL_JOIN
                        or (node.effects.fence_scope or "NONE").upper() != "NONE"
                        or bool(node.attrs.get("p2p_retire"))
                        or bool(node.attrs.get("retire"))
                    )
                    if not is_retire:
                        continue
                    if deaths and all(
                        d == idx or d in closure.get(idx, frozenset())
                        for d in deaths
                    ):
                        retire_cands.append(idx)
                if not retire_cands:
                    never_dies = True
                else:
                    minimal_retires = {
                        r
                        for r in retire_cands
                        if not any(
                            other != r and other in closure.get(r, frozenset())
                            for other in retire_cands
                        )
                    }
                    deaths = minimal_retires

        return birth, deaths, never_dies

    def is_co_reachable(self, val_a: str, val_b: str) -> bool:
        """Exact partial-order interference: `not (death(a) < birth(b) or death(b) < birth(a))`."""
        if val_a == val_b:
            return True
        closure = self._transitive_preds()
        fork_pairs, _ = self._fork_structure()
        birth_a, deaths_a, never_a = self._value_birth_and_deaths(
            val_a, closure, fork_pairs
        )
        birth_b, deaths_b, never_b = self._value_birth_and_deaths(
            val_b, closure, fork_pairs
        )

        a_before_b = (
            not never_a
            and birth_b is not None
            and bool(deaths_a)
            and all(d in closure.get(birth_b, frozenset()) for d in deaths_a)
        )
        b_before_a = (
            not never_b
            and birth_a is not None
            and bool(deaths_b)
            and all(d in closure.get(birth_a, frozenset()) for d in deaths_b)
        )
        return not (a_before_b or b_before_a)

    def users_of(self, val_name: str) -> list[int]:
        return [i for i, n in enumerate(self.nodes) if val_name in n.inputs]

    def producer_of(self, val_name: str) -> int | None:
        for i, n in enumerate(self.nodes):
            if val_name in n.outputs:
                return i
        return None

    def replace_all_uses(self, old_name: str, new_name: str) -> None:
        for n in self.nodes:
            for idx, inp in enumerate(n.inputs):
                if inp == old_name:
                    n.inputs[idx] = new_name


def _mg_dtype_itemsize(mg_dt: int) -> int:
    return 2 if mg_dt in (MG_DTYPE_BF16, MG_DTYPE_F16) else 4


# ---- Explicit IR Mutation & Optimization Passes ----
class PassAutoBlockSplitLinear:
    """Rewrites high-kurtosis / policy-annotated linear ops into MG_OP_BLOCK_SPLIT_PACK
    + 1..3 accumulating MG_OP_WCODEC_LINEAR ops with Pareto-selected (StorageCodec, ExecCodomain)
    and accum_out=1 on tiers 1 and 2."""

    def __init__(
        self,
        *,
        kurtosis_threshold: float = 12.0,
        min_snr_db: float = 28.0,
        tp_size: int = 1,
        tp_rank: int = 0,
        registry: tuple[AS5KernelSpec, ...] | None = None,
        node: str | NodeArch | None = None,
    ) -> None:
        self.kurtosis_threshold = kurtosis_threshold
        self.min_snr_db = min_snr_db
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.node = node
        self.registry = _resolve_kernel_registry(registry, node)

    def run(self, graph: MeshIRGraph) -> int:
        new_nodes: list[IRNode] = []
        rewrites = 0
        for idx, node in enumerate(graph.nodes):
            is_candidate = node.kind in (MG_OP_LINEAR, MG_OP_WCODEC_LINEAR)
            cnorms = node.attrs.get("channel_norms")
            ex_kurt = 0.0
            if is_candidate and cnorms is not None and len(cnorms) >= 64:
                n_c = float(len(cnorms))
                mu_c = sum(float(v) for v in cnorms) / n_c
                m2_c = sum((float(v) - mu_c) ** 2 for v in cnorms) / n_c
                if m2_c > 1e-18:
                    m4_c = sum((float(v) - mu_c) ** 4 for v in cnorms) / n_c
                    ex_kurt = (m4_c / (m2_c * m2_c)) - 3.0
                node.attrs["excess_kurtosis"] = ex_kurt
            explicit_bs = bool(
                node.attrs.get("block_split", False)
                or node.attrs.get("block_split_plan") is not None
                or node.attrs.get("w_bulk_buf") is not None
            )
            has_split_weights = node.attrs.get("w_bulk_buf") is not None
            kurt_bs = has_split_weights and (ex_kurt >= float(self.kurtosis_threshold))
            if not (is_candidate and (explicit_bs or kurt_bs)):
                new_nodes.append(node)
                continue

            x_name = node.inputs[0]
            out_name = node.outputs[0]
            if x_name is None or out_name is None:
                new_nodes.append(node)
                continue

            M, N, K = int(node.u[0]), int(node.u[1]), int(node.u[2])
            plan: AS5BlockSplitPlan | None = node.attrs.get("block_split_plan")
            if plan is None:
                bulk_c = StorageCodec(int(node.attrs.get("bulk_codec", StorageCodec.HAD_INT4)))
                mid_c = StorageCodec(int(node.attrs.get("mid_codec", StorageCodec.HAD_INT6)))
                hp_c = StorageCodec(int(node.attrs.get("hp_codec", StorageCodec.BF16)))
                plan = solve_as5_block_split(
                    node.attrs.get("channel_norms"),
                    K,
                    min_snr_db=float(node.attrs.get("min_snr_db", self.min_snr_db)),
                    tp_size=int(node.attrs.get("tp_size", self.tp_size)),
                    tp_rank=int(node.attrs.get("tp_rank", self.tp_rank)),
                    m=M,
                    n=N,
                    bulk_codec=bulk_c,
                    mid_codec=mid_c,
                    hp_codec=hp_c,
                    registry=self.registry,
                )

            x_val = graph.values[x_name]
            esize = _mg_dtype_itemsize(x_val.mg_dtype)
            perm_name = node.attrs.get("perm_buf")

            # Allocate packed tier activation buffers [M, k_tier].
            tier_defs: list[tuple[str, int, StorageCodec, str | None, str | None, str | None]] = [
                ("bulk", plan.k_bulk, plan.bulk_codec, node.attrs.get("w_bulk_buf"), node.attrs.get("s_bulk_buf"), node.attrs.get("w_bulk_meta_buf")),
                ("mid", plan.k_mid, plan.mid_codec, node.attrs.get("w_mid_buf"), node.attrs.get("s_mid_buf"), node.attrs.get("w_mid_meta_buf")),
                ("hp", plan.k_hp, plan.hp_codec, node.attrs.get("w_hp_buf"), node.attrs.get("s_hp_buf"), None),
            ]

            pack_outs: list[str | None] = [None, None, None]
            active_tiers: list[tuple[str, int, StorageCodec, str | None, str | None, str | None]] = []
            for ti, (tlabel, k_tier, codec_tier, w_buf, s_buf, m_buf) in enumerate(tier_defs):
                if k_tier <= 0:
                    continue
                act_name = f"{out_name}__bs_{tlabel}_x_{idx}"
                w_is_f32 = (
                    tlabel == "hp"
                    and w_buf is not None
                    and w_buf in graph.values
                    and graph.values[w_buf].mg_dtype == MG_DTYPE_F32
                )
                act_dt = MG_DTYPE_F32 if w_is_f32 else x_val.mg_dtype
                act_esize = _mg_dtype_itemsize(act_dt)
                graph.values[act_name] = IRValue(
                    name=act_name,
                    shape=(M, k_tier),
                    mg_dtype=act_dt,
                    nbytes=M * k_tier * act_esize,
                    buf_kind=MG_BUF_TRANSIENT,
                    domain=DataDomain.RESIDUAL_ACT,
                    storage_codec=codec_tier,
                    in_hadamard_basis=(codec_tier in HADAMARD_CODECS),
                )
                pack_outs[ti] = act_name
                # Default to original weight buffer if tier-specific weights were not pre-split.
                eff_w = w_buf if w_buf is not None else (node.inputs[1] if len(node.inputs) > 1 else None)
                eff_s = s_buf if s_buf is not None else (node.inputs[2] if len(node.inputs) > 2 else None)
                active_tiers.append((act_name, k_tier, codec_tier, eff_w, eff_s, m_buf))

            if not active_tiers:
                new_nodes.append(node)
                continue

            hp_is_f32 = (
                pack_outs[2] is not None
                and pack_outs[2] in graph.values
                and graph.values[pack_outs[2]].mg_dtype == MG_DTYPE_F32
            )
            walsh_row = int(node.attrs.get("antithetic_depth_idx", 0)) & 63
            new_nodes.append(
                IRNode(
                    kind=MG_OP_BLOCK_SPLIT_PACK,
                    mg_dtype=x_val.mg_dtype,
                    inputs=[x_name, perm_name],
                    outputs=pack_outs,
                    u=[
                        M,
                        plan.k_local,
                        plan.k_bulk,
                        plan.k_mid,
                        plan.k_hp,
                        int(plan.bulk_codec),
                        int(plan.mid_codec),
                        int(plan.hp_codec) | (0x100 if hp_is_f32 else 0) | (walsh_row << 16),
                    ],
                    f=[0.0, 0.0, 0.0, 0.0],
                    attrs={"block_split_plan": plan, "antithetic_depth_idx": walsh_row},
                )
            )

            softcap = float(node.f[0]) if node.kind == MG_OP_WCODEC_LINEAR else float(node.attrs.get("softcap", 0.0))
            scale = float(node.f[1]) if node.kind == MG_OP_WCODEC_LINEAR else float(node.attrs.get("scale", 0.0))

            for t_idx, (act_name, k_tier, codec_tier, w_buf, s_buf, m_buf) in enumerate(active_tiers):
                accum_out = 1 if t_idx > 0 else 0
                is_last = t_idx == (len(active_tiers) - 1)
                act_is_f32 = (act_name in graph.values and graph.values[act_name].mg_dtype == MG_DTYPE_F32)
                w_is_f32 = (
                    codec_tier == StorageCodec.BF16
                    and w_buf is not None
                    and w_buf in graph.values
                    and graph.values[w_buf].mg_dtype == MG_DTYPE_F32
                )
                u6_flags = (
                    (1 if codec_tier in HADAMARD_CODECS else 0)
                    | (16 if act_is_f32 else 0)
                    | (32 if w_is_f32 else 0)
                )
                new_nodes.append(
                    IRNode(
                        kind=MG_OP_WCODEC_LINEAR,
                        mg_dtype=node.mg_dtype,
                        inputs=[act_name, w_buf, s_buf, m_buf, out_name if accum_out else None],
                        outputs=[out_name],
                        u=[
                            M,
                            N,
                            k_tier,
                            int(codec_tier),
                            int(ExecCodomain.AUTO),
                            accum_out,
                            u6_flags,
                            0,
                        ],
                        # Apply epilogue softcap/scale only on the final accumulating tier!
                        f=[softcap if is_last else 0.0, scale if is_last else 0.0, 0.0, 0.0],
                        attrs={
                            "codec": codec_tier,
                            "tier_index": t_idx,
                            "from_block_split": True,
                            "antithetic_depth_idx": walsh_row,
                        },
                    )
                )
            rewrites += 1

        graph.nodes = new_nodes
        graph.pass_log.append(f"PassAutoBlockSplitLinear(rewrites={rewrites})")
        return rewrites


class PassCancelOrthogonalTransforms:
    """Eliminates redundant inv_fwht64 + fwd_fwht64 HBM roundtrips when a typed Hadamard-domain
    wire packet feeds a matching HAD_* WCODEC_LINEAR consumer, rewriting to
    MG_OP_WIRE_TO_WCODEC_ACT with an explicit out[1] scale buffer and verified OrthoBasis."""

    _SUPPORTED_WIRE_SRC_CODECS = frozenset({
        int(StorageCodec.HAD_INT4),
        int(StorageCodec.HAD_INT6),
        int(StorageCodec.HAD_INT8),
    })

    def __init__(
        self,
        *,
        allow_folded_norm: bool = False,
        emit_f16_output: bool = False,
    ) -> None:
        self.allow_folded_norm = allow_folded_norm
        self.emit_f16_output = emit_f16_output

    def run(self, graph: MeshIRGraph) -> int:
        rewrites = 0
        removed: set[int] = set()
        replacements: dict[int, list[IRNode]] = {}

        def _is_had_wcodec_consumer(n: IRNode) -> bool:
            if n.kind not in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC):
                return False
            from .codec_algebra import CodecDescriptor

            codec_id = int(n.u[3]) if n.kind != MG_OP_MOE_GROUPED_WCODEC else int(n.u[4])
            try:
                return CodecDescriptor.from_legacy(codec_id).is_rotated
            except ValueError:
                return False

        def _consumer_codec(n: IRNode) -> int:
            return int(n.u[3]) if n.kind != MG_OP_MOE_GROUPED_WCODEC else int(n.u[4])

        def _consumer_basis(n: IRNode) -> OrthoBasis:
            explicit = n.attrs.get("ortho_basis")
            if isinstance(explicit, OrthoBasis):
                return explicit
            return RAD_FWHT64_BASIS

        def _wire_layout_flags(src_codec: int, node_attrs: dict[str, Any]) -> int:
            if "wire_flags" in node_attrs:
                return int(node_attrs["wire_flags"])
            if src_codec == int(StorageCodec.HAD_INT8):
                # Default HAD_INT8 wire blocks use dual-FP16 header scales unless trailer is declared.
                return (
                    (MG_WIRE_F32_SCALE | MG_WIRE_TRAILER_SCALE)
                    if bool(node_attrs.get("trailer_scale", False))
                    else 0
                )
            return MG_WIRE_F32_SCALE | MG_WIRE_TRAILER_SCALE

        for i, node in enumerate(graph.nodes):
            if i in removed:
                continue

            # Case 1: MG_OP_ACT_WIRE_CODEC(unpack, HAD_*) -> HAD_* WCODEC_LINEAR
            is_wire_unpack = (
                node.kind == MG_OP_ACT_WIRE_CODEC
                and int(node.u[0]) == 1  # u[0]==1 => unpack
                and int(node.u[3]) in self._SUPPORTED_WIRE_SRC_CODECS
            )
            # Case 2: MG_OP_CROSSING_SUM_NORM ONLY when producer explicitly emits a typed wire packet!
            # Unpacked BF16/F16 CROSSING_SUM_NORM outputs are NEVER wire packets.
            wire_mode = int(node.attrs.get("wire_mode", node.u[4]))
            is_had_crossing = (
                node.kind == MG_OP_CROSSING_SUM_NORM
                and wire_mode in (MG_WIRE_HAD8, MG_WIRE_HAD8_GATHER)
                and bool(node.attrs.get("emits_wire_packet", False))
            )

            if not (is_wire_unpack or is_had_crossing):
                continue

            # Identify the typed wire-packet source and unpacked logical output.
            if is_wire_unpack:
                prod_out = node.outputs[0]
                src_pkt = node.inputs[0]
                src_codec = int(node.u[3])
                M, K = int(node.u[1]), int(node.u[2])
            else:
                prod_out = node.outputs[1] if (len(node.outputs) > 1 and node.outputs[1] is not None) else node.outputs[0]
                src_pkt = node.attrs.get("wire_packet_buf")
                if not isinstance(src_pkt, str) or src_pkt not in graph.values:
                    continue
                src_codec = int(node.attrs.get("wire_packet_codec", StorageCodec.HAD_INT8))
                if src_codec not in self._SUPPORTED_WIRE_SRC_CODECS:
                    continue
                M, K = int(node.u[1]), int(node.u[2])

            if prod_out is None or src_pkt is None or src_pkt not in graph.values:
                continue

            src_val = graph.values[src_pkt]
            src_basis = src_val.basis if src_val.basis != IDENTITY_BASIS else RAD_FWHT64_BASIS
            if not src_basis.is_hadamard:
                continue

            users = [u for u in graph.users_of(prod_out) if u not in removed]
            if len(users) != 1:
                continue
            u_idx = users[0]
            u_node = graph.nodes[u_idx]

            norm_idx: int | None = None
            eps = 0.0
            scalar_gain = 1.0
            target_idx = u_idx
            target_node = u_node

            # Only fold scalar RMSNorm when backend explicitly advertises folded-norm support.
            if (
                self.allow_folded_norm
                and u_node.kind == MG_OP_RMS_NORM
                and u_node.inputs[0] == prod_out
            ):
                w_inp = u_node.inputs[2] if len(u_node.inputs) > 2 else None
                foldable = (w_inp is None) or bool(u_node.attrs.get("scalar_weight", False))
                norm_out = u_node.outputs[0]
                if foldable and norm_out is not None:
                    norm_users = [nu for nu in graph.users_of(norm_out) if nu not in removed]
                    if len(norm_users) == 1 and _is_had_wcodec_consumer(graph.nodes[norm_users[0]]):
                        norm_idx = u_idx
                        eps = float(u_node.f[0])
                        scalar_gain = float(u_node.attrs.get("scalar_gain", 1.0))
                        target_idx = norm_users[0]
                        target_node = graph.nodes[target_idx]

            if not _is_had_wcodec_consumer(target_node):
                continue

            # Require exact OrthoBasis equality (axis, block_size, origin, perm, rad_sign_mask, norm).
            dst_basis = _consumer_basis(target_node)
            if src_basis != dst_basis:
                continue

            dst_codec = _consumer_codec(target_node)
            bridged_name = f"{prod_out}__wire_to_wcodec_{i}"
            scale_name = f"{bridged_name}__scale"
            base_val = graph.values[prod_out]
            graph.values[bridged_name] = IRValue(
                name=bridged_name,
                shape=base_val.shape,
                mg_dtype=base_val.mg_dtype,
                nbytes=M * K,
                buf_kind=MG_BUF_TRANSIENT,
                domain=DataDomain.RESIDUAL_ACT,
                storage_codec=StorageCodec(dst_codec),
                in_hadamard_basis=True,
                basis=dst_basis,
            )
            graph.values[scale_name] = IRValue(
                name=scale_name,
                shape=(M,),
                mg_dtype=MG_DTYPE_F32,
                nbytes=max(M, 1) * 4,
                buf_kind=MG_BUF_TRANSIENT,
                domain=DataDomain.RESIDUAL_ACT,
                storage_codec=StorageCodec.BF16,
                in_hadamard_basis=False,
                basis=IDENTITY_BASIS,
            )

            wire_flags = _wire_layout_flags(src_codec, node.attrs)
            bridge_outputs: list[str | None] = [bridged_name, scale_name]
            consumer_input_name = bridged_name
            consumer_flag_bits = 1  # skip_fwd_fwht=1
            if self.emit_f16_output:
                f16_name = f"{bridged_name}__f16"
                graph.values[f16_name] = IRValue(
                    name=f16_name,
                    shape=base_val.shape,
                    mg_dtype=MG_DTYPE_F16,
                    nbytes=M * K * 2,
                    buf_kind=MG_BUF_TRANSIENT,
                    domain=DataDomain.RESIDUAL_ACT,
                    storage_codec=StorageCodec(dst_codec),
                    in_hadamard_basis=True,
                    basis=dst_basis,
                )
                bridge_outputs.append(f16_name)
                wire_flags |= MG_WIRE_WRITE_F16
                consumer_input_name = f16_name
                consumer_flag_bits = 3  # skip_fwd_fwht=1 | x_is_f16=2

            bridge_op = IRNode(
                kind=MG_OP_WIRE_TO_WCODEC_ACT,
                mg_dtype=base_val.mg_dtype,
                inputs=[src_pkt, None, None],
                outputs=bridge_outputs,
                u=[M, K, src_codec, dst_codec, 1 if norm_idx is not None else 0, 0, wire_flags, 0],
                f=[eps, scalar_gain, 0.0, 0.0],
                attrs={
                    "cancelled_fwht_pair": True,
                    "folded_scalar_rmsnorm": norm_idx is not None,
                    "ortho_basis": dst_basis,
                    "scale_output": scale_name,
                },
            )

            if is_wire_unpack:
                replacements[i] = [bridge_op]
            else:
                node.u[5] = 1
                replacements[i] = [node, bridge_op]

            if norm_idx is not None:
                removed.add(norm_idx)

            target_node.inputs[0] = consumer_input_name
            target_node.u[6] = int(target_node.u[6]) | consumer_flag_bits
            target_node.attrs["skip_fwd_fwht"] = True
            target_node.attrs["act_scale_buf"] = scale_name
            rewrites += 1

        if rewrites > 0:
            out_nodes: list[IRNode] = []
            for i, n in enumerate(graph.nodes):
                if i in removed:
                    continue
                if i in replacements:
                    out_nodes.extend(replacements[i])
                else:
                    out_nodes.append(n)
            graph.nodes = out_nodes

        graph.pass_log.append(f"PassCancelOrthogonalTransforms(rewrites={rewrites})")
        return rewrites


class PassFuseSoftcapAndActivations:
    """Folds trailing tanh(x / cap) * cap softcapping and scalar mul directly into
    MG_OP_WCODEC_LINEAR / MG_OP_WCODEC_LINEAR_PUBLISH / MG_OP_MOE_GROUPED_WCODEC epilogue
    parameters (f[0]=softcap, f[1]=scale)."""

    _FUSABLE_PRODUCERS = frozenset({
        MG_OP_WCODEC_LINEAR,
        MG_OP_WCODEC_LINEAR_PUBLISH,
        MG_OP_MOE_GROUPED_WCODEC,
    })

    def run(self, graph: MeshIRGraph) -> int:
        rewrites = 0
        removed: set[int] = set()

        for i, node in enumerate(graph.nodes):
            if i in removed or node.kind not in self._FUSABLE_PRODUCERS:
                continue
            cur_out = node.outputs[0]
            if cur_out is None:
                continue

            changed = True
            while changed:
                if cur_out is None:
                    break
                changed = False
                users = [u for u in graph.users_of(cur_out) if u not in removed]
                if len(users) != 1:
                    break
                u1_idx = users[0]
                u1 = graph.nodes[u1_idx]
                if u1.kind != MG_OP_ELEMENTWISE:
                    break

                sub1 = int(u1.u[1])
                # Pattern 1: Explicit MG_EW_SOFTCAP (f[0] = cap)
                if sub1 == MG_EW_SOFTCAP and node.f[0] == 0.0 and u1.f[0] > 0.0:
                    node.f[0] = float(u1.f[0])
                    final_out = u1.outputs[0]
                    node.outputs[0] = final_out
                    removed.add(u1_idx)
                    cur_out = final_out
                    rewrites += 1
                    changed = True
                    continue

                # Pattern 2: 3-op decomposed softcap: SCALE(1/cap) -> TANH -> SCALE(cap)
                if sub1 == MG_EW_SCALE and node.f[0] == 0.0 and u1.f[0] > 0.0:
                    o1 = u1.outputs[0]
                    u2_list = [u for u in graph.users_of(o1) if u not in removed] if o1 is not None else []
                    if len(u2_list) == 1:
                        u2_idx = u2_list[0]
                        u2 = graph.nodes[u2_idx]
                        if u2.kind == MG_OP_ELEMENTWISE and int(u2.u[1]) == MG_EW_TANH:
                            o2 = u2.outputs[0]
                            u3_list = [u for u in graph.users_of(o2) if u not in removed] if o2 is not None else []
                            if len(u3_list) == 1:
                                u3_idx = u3_list[0]
                                u3 = graph.nodes[u3_idx]
                                if u3.kind == MG_OP_ELEMENTWISE and int(u3.u[1]) == MG_EW_SCALE:
                                    cap = float(u3.f[0])
                                    if cap > 0.0 and abs(float(u1.f[0]) * cap - 1.0) < 1e-3:
                                        node.f[0] = cap
                                        final_out = u3.outputs[0]
                                        node.outputs[0] = final_out
                                        removed.update((u1_idx, u2_idx, u3_idx))
                                        cur_out = final_out
                                        rewrites += 1
                                        changed = True
                                        continue

                # Pattern 3: Trailing scalar mul (MG_EW_SCALE) -> fold into f[1] (scale) on MG_OP_LINEAR only
                if sub1 == MG_EW_SCALE and node.kind not in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
                    s_val = float(u1.f[0])
                    node.f[1] = (float(node.f[1]) * s_val) if node.f[1] != 0.0 else s_val
                    final_out = u1.outputs[0]
                    node.outputs[0] = final_out
                    removed.add(u1_idx)
                    cur_out = final_out
                    rewrites += 1
                    changed = True
                    continue

        # Pattern 4: Collapse 3-op decomposed softcap (SCALE(1/cap) -> TANH -> SCALE(cap)) into 1 MG_EW_SOFTCAP on ANY producer!
        for i, u1 in enumerate(graph.nodes):
            if i in removed or u1.kind != MG_OP_ELEMENTWISE or int(u1.u[1]) != MG_EW_SCALE or float(u1.f[0]) <= 0.0:
                continue
            o1 = u1.outputs[0]
            u2_list = [u for u in graph.users_of(o1) if u not in removed] if o1 is not None else []
            if len(u2_list) != 1:
                continue
            u2_idx = u2_list[0]
            u2 = graph.nodes[u2_idx]
            if u2.kind != MG_OP_ELEMENTWISE or int(u2.u[1]) != MG_EW_TANH:
                continue
            o2 = u2.outputs[0]
            u3_list = [u for u in graph.users_of(o2) if u not in removed] if o2 is not None else []
            if len(u3_list) != 1:
                continue
            u3_idx = u3_list[0]
            u3 = graph.nodes[u3_idx]
            if u3.kind != MG_OP_ELEMENTWISE or int(u3.u[1]) != MG_EW_SCALE:
                continue
            cap = float(u3.f[0])
            if cap > 0.0 and abs(float(u1.f[0]) * cap - 1.0) < 1e-3:
                u1.u[1] = MG_EW_SOFTCAP
                u1.f[0] = cap
                u1.outputs[0] = u3.outputs[0]
                removed.update((u2_idx, u3_idx))
                rewrites += 1

        if removed:
            graph.nodes = [n for i, n in enumerate(graph.nodes) if i not in removed]

        graph.pass_log.append(f"PassFuseSoftcapAndActivations(rewrites={rewrites})")
        return rewrites


def solve_norm_sg_count(
    node: NodeArch,
    K: int,
    row_bytes_per_elem: int = 2,
) -> int:
    """Closed-form ``NodeArch`` DP solving optimal simdgroup count ``n_sg in {1, 2, 4, 8}``
    for row-wise norms and fused row pipelines by minimizing ``T_mem + T_tree_reduce(n_sg)``
    subject to ``n_sg * warp_size <= cu.max_threads_per_tg`` and ``K >= n_sg * warp_size``.
    """
    cu = node.primary_cu
    warp_size = max(1, int(cu.warp_size))
    k_v = max(1, int(K))
    elem_bytes = max(1, int(row_bytes_per_elem))
    feasible = [
        sg
        for sg in (1, 2, 4, 8)
        if sg * warp_size <= int(cu.max_threads_per_tg) and k_v >= sg * warp_size
    ]
    if not feasible:
        return 1

    clock_ghz = max(0.1, float(node.primary_die.clock_ghz))
    n_cores = max(1, int(node.total_cus))
    dram_bw_gbs = max(1e-6, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency))
    cu_mem_bytes_per_us = (dram_bw_gbs * 1e3) / float(n_cores)
    sram_bytes_per_us = max(1e-6, float(cu.sram_bw_bytes_per_cycle) * clock_ghz * 1e3)
    cacheline = max(1, int(cu.cacheline_bytes))
    target_warps = float(
        max(1, min(int(cu.max_warps_per_cu), 2 * max(1, int(cu.warp_schedulers))))
    )

    t_warp_red = (math.log2(max(2, warp_size)) * 2.0) / (clock_ghz * 1e3)
    t_barrier = 64.0 / (clock_ghz * 1e3)
    raw_row_bytes = float(k_v * elem_bytes)

    best_sg = feasible[0]
    best_us = math.inf
    for n_sg in feasible:
        per_warp_bytes = raw_row_bytes / float(n_sg)
        warp_fetch_bytes = math.ceil(per_warp_bytes / float(cacheline)) * float(cacheline)
        eff_row_bytes = 2.0 * float(n_sg) * warp_fetch_bytes
        mlp = min(1.0, float(n_sg) / target_warps)
        t_mem = eff_row_bytes / max(cu_mem_bytes_per_us * mlp, 1e-6)

        if n_sg == 1:
            t_tree_reduce = t_warp_red
        else:
            t_sram = (2.0 * float(n_sg) * 4.0) / sram_bytes_per_us
            t_tree = (float(n_sg.bit_length() - 1) * 4.0) / (clock_ghz * 1e3)
            t_tree_reduce = t_warp_red + t_barrier + t_sram + t_tree

        total_us = t_mem + t_tree_reduce
        if total_us < best_us - 1e-12:
            best_us = total_us
            best_sg = n_sg
    return best_sg


def _tri_engine_rates_for_node(
    node: NodeArch,
    kind: str,
    rates: Mapping[str, float] | None = None,
) -> tuple[float, float, float]:
    """Derive sustained ``(r_ane, r_sme, r_gpu)`` in T/s from ``NodeArch`` or capability rates."""
    if rates is not None:
        if kind == "i8":
            return float(rates["ane_i8"]), float(rates["sme_i8"]), float(rates["gpu_i8"])
        if kind == "i4":
            return float(rates["ane_i4"]), float(rates["sme_i8"]), float(rates["gpu_i8"]) * 0.85
        if kind == "db64":
            return float(rates["ane_bf16"]), float(rates["sme_bf16"]), float(rates["gpu_bf16"]) * 0.82
        return float(rates["ane_bf16"]), float(rates["sme_bf16"]), float(rates["gpu_bf16"])

    if node.memory_model != "unified_zero_copy" or "as5" not in node.backend:
        r_gpu_only = (
            node.mma_tflops(HwOperand.I8)
            or node.mma_tflops(HwOperand.BF16)
            or node.mma_tflops(HwOperand.F16)
            or node.alu_f32_tflops
        )
        return 0.0, 0.0, max(1e-6, float(r_gpu_only))

    ane_scale = float(max(1, node.num_dies))
    sme_units = float(2 * max(1, node.num_dies))
    if kind == "i8":
        r_gpu = node.mma_tflops(HwOperand.I8) or node.mma_tflops(HwOperand.BF16) or node.alu_f32_tflops
        return 11.0 * ane_scale, 3.45 * sme_units, max(1e-6, float(r_gpu))
    if kind == "i4":
        r_gpu = (node.mma_tflops(HwOperand.I8) or node.mma_tflops(HwOperand.BF16) or node.alu_f32_tflops) * 0.85
        return 14.0 * ane_scale, 3.45 * sme_units, max(1e-6, float(r_gpu))
    if kind == "db64":
        r_gpu = (node.mma_tflops(HwOperand.BF16) or node.mma_tflops(HwOperand.F16) or node.alu_f32_tflops) * 0.82
        return 8.0 * ane_scale, 2.15 * sme_units, max(1e-6, float(r_gpu))
    r_gpu = node.mma_tflops(HwOperand.BF16) or node.mma_tflops(HwOperand.F16) or node.alu_f32_tflops
    return 8.0 * ane_scale, 2.15 * sme_units, max(1e-6, float(r_gpu))


def _solve_tri_engine_plan(
    node: NodeArch,
    M: int,
    N: int,
    K: int,
    *,
    kind: str = "bf16",
    rates: Mapping[str, float] | None = None,
    op_mult: int = 1,
) -> tuple[bool, int, int, int, float, float]:
    """Closed-form heterogeneous makespan comparison ``T_hetero(gpu, sme, ane) < T_gpu_only``.

    Models shared unified DRAM bandwidth, MMA ``tile_m`` padding, per-engine dispatch/sync
    overhead derived from ``node.launch_alpha_us``, and exact water-filling column allocation
    quantized to ``node.fwht_quantum``.
    Returns ``(feasible, n_ane, n_sme, n_gpu, t_hetero_us, t_gpu_only_us)``.
    """
    m_v, n_v, k_v = int(M), int(N), int(K)
    col_grain = max(1, int(node.fwht_quantum))
    if m_v <= 0 or n_v <= 0 or k_v <= 0 or (n_v % col_grain) != 0:
        return (False, 0, 0, max(0, n_v), math.inf, math.inf)

    r_ane, r_sme, r_gpu = _tri_engine_rates_for_node(node, kind, rates)
    bw_gbs = max(1e-6, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency))
    w_bpe = 1.0 if kind in ("i8", "db64") else (0.5 if kind == "i4" else 2.0)
    x_bpe = 1.0 if kind in ("i8", "i4") else 2.0
    y_bpe = 2.0
    mult = float(max(1, int(op_mult)))

    cu = node.primary_cu
    mma_op = HwOperand.I8 if kind in ("i8", "i4") else HwOperand.BF16
    mma_spec = (
        cu.mma_for(mma_op)
        or cu.mma_for(HwOperand.BF16)
        or cu.mma_for(HwOperand.F16)
        or cu.mma_units[0]
    )
    m_pad_gpu = ((m_v + int(mma_spec.tile_m) - 1) // int(mma_spec.tile_m)) * int(mma_spec.tile_m)

    alpha_gpu = float(node.launch_alpha_us)
    alpha_sme = 4.0 * alpha_gpu
    alpha_ane = 25.0 * alpha_gpu

    gpu_comp_only = (2.0 * mult * float(m_pad_gpu) * float(n_v) * float(k_v)) / (max(r_gpu, 1e-6) * 1e6)
    gpu_bytes_only = (
        mult * float(n_v) * float(k_v) * w_bpe
        + float(m_v) * float(k_v) * x_bpe
        + float(m_v) * float(n_v) * y_bpe
    )
    gpu_mem_only = gpu_bytes_only / (bw_gbs * 1e3)
    t_gpu_only = alpha_gpu + max(gpu_comp_only, gpu_mem_only)

    if n_v < 2 * col_grain or (r_ane <= 0.0 and r_sme <= 0.0):
        return (False, 0, 0, n_v, t_gpu_only, t_gpu_only)

    denom_m = max(1e-6, 2.0 * mult * float(m_v) * float(k_v))
    denom_gpu = max(1e-6, 2.0 * mult * float(m_pad_gpu) * float(k_v))
    c_map = {
        "ane": (r_ane * 1e6) / denom_m if r_ane > 0.0 else 0.0,
        "sme": (r_sme * 1e6) / denom_m if r_sme > 0.0 else 0.0,
        "gpu": (r_gpu * 1e6) / denom_gpu if r_gpu > 0.0 else 0.0,
    }
    a_map = {"ane": alpha_ane, "sme": alpha_sme, "gpu": alpha_gpu}

    def _eval_split(na: int, ns: int, ng: int) -> float:
        active = (1 if na > 0 else 0) + (1 if ns > 0 else 0) + (1 if ng > 0 else 0)
        shared_bytes = (
            mult * float(n_v) * float(k_v) * w_bpe
            + float(active) * float(m_v) * float(k_v) * x_bpe
            + float(m_v) * float(n_v) * y_bpe
        )
        t_dram = shared_bytes / (bw_gbs * 1e3)
        sync_us = alpha_gpu if active > 1 else 0.0
        t_e = 0.0
        if na > 0:
            t_e = max(t_e, alpha_ane + (float(na) / max(c_map["ane"], 1e-9)))
        if ns > 0:
            t_e = max(t_e, alpha_sme + (float(ns) / max(c_map["sme"], 1e-9)))
        if ng > 0:
            t_e = max(t_e, alpha_gpu + (float(ng) / max(c_map["gpu"], 1e-9)))
        return max(t_e, alpha_gpu + t_dram) + sync_us

    def _q_grain(val: float) -> int:
        return max(col_grain, ((int(round(val)) + (col_grain // 2)) // col_grain) * col_grain)

    best_t = t_gpu_only
    best_split = (0, 0, n_v)

    for subset in (("ane", "sme", "gpu"), ("ane", "gpu"), ("sme", "gpu"), ("ane", "sme")):
        if len(subset) * col_grain > n_v:
            continue
        if any(c_map[e] <= 0.0 for e in subset):
            continue
        c_sum = sum(c_map[e] for e in subset)
        t_star = (float(n_v) + sum(a_map[e] * c_map[e] for e in subset)) / c_sum
        if any(t_star <= a_map[e] for e in subset):
            continue

        raw = {e: (t_star - a_map[e]) * c_map[e] for e in subset}
        na = _q_grain(raw["ane"]) if "ane" in subset else 0
        ns = _q_grain(raw["sme"]) if "sme" in subset else 0
        if "gpu" in subset:
            if na + ns > n_v - col_grain:
                avail = n_v - col_grain
                if na > 0 and ns > 0:
                    na = max(col_grain, min(avail - col_grain, _q_grain(avail * raw["ane"] / max(raw["ane"] + raw["sme"], 1e-9))))
                    ns = avail - na
                elif na > 0:
                    na = avail
                else:
                    ns = avail
            ng = n_v - na - ns
        else:
            if na > 0 and ns > 0:
                na = max(col_grain, min(n_v - col_grain, na))
                ns = n_v - na
            elif na > 0:
                na = n_v
            else:
                ns = n_v
            ng = 0

        if na < 0 or ns < 0 or ng < 0 or (na + ns + ng) != n_v:
            continue
        t_cand = _eval_split(na, ns, ng)
        if t_cand < best_t - 1e-6:
            best_t = t_cand
            best_split = (na, ns, ng)

    feasible = best_t < t_gpu_only - 1e-6 and (best_split[0] > 0 or best_split[1] > 0)
    return (feasible, best_split[0], best_split[1], best_split[2], best_t, t_gpu_only)


def solve_tri_engine_feasible(
    node: NodeArch,
    M: int,
    N: int,
    K: int,
    *,
    kind: str = "bf16",
    rates: Mapping[str, float] | None = None,
    op_mult: int = 1,
) -> bool:
    """Return ``True`` iff heterogeneous ``(GPU, SME, ANE)`` makespan strictly beats ``T_gpu_only``."""
    feasible, _, _, _, _, _ = _solve_tri_engine_plan(
        node, M, N, K, kind=kind, rates=rates, op_mult=op_mult
    )
    return feasible


def _ctrl_pair_down_feasible(arch: NodeArch, M: int, R: int, D: int) -> bool:
    """Closed-form ``NodeArch`` feasibility & makespan check for ``MG_OP_CTRL_PAIR_DOWN``."""
    if M < 1 or R < 1 or D < 1:
        return False
    cu = arch.primary_cu
    max_r = max(1, (int(cu.sram_banks) * int(cu.sram_bank_width_bytes) * 4) // 4)
    if R > max_r:
        return False
    bf16_struct = STORAGE_CODEC_STRUCTURES[StorageCodec.BF16]
    bw = max(1e-6, float(arch.total_dram_bw_gbs) * float(arch.mem_bw_efficiency))
    l2_bw = max(bw, float(sum(d.l2_bw_gbs for d in arch.dies)))
    c_lin = derive_local_linear_cost(arch, bf16_struct, M, R, 2 * D)
    t_norm = float(arch.launch_alpha_us) + (4.0 * float(M) * float(D) * 2.0) / (bw * 1e3)
    t_unfused = c_lin.time_us + t_norm
    t_f_dram = (2.0 * float(R) * float(D) * 2.0 + 2.0 * float(M) * float(D) * 2.0 + float(M) * float(R) * 2.0) / (bw * 1e3)
    t_f_l2 = (float(M) * 2.0 * float(R) * float(D) * 2.0) / (l2_bw * 1e3)
    t_f_alu = (4.0 * float(M) * float(R) * float(D)) / (max(arch.alu_f32_tflops, 1e-6) * 1e6)
    t_fused = float(arch.launch_alpha_us) + max(t_f_dram, t_f_l2, t_f_alu)
    return t_fused < t_unfused


def _ctrl_up_gate_norm_feasible(
    arch: NodeArch,
    M: int,
    D: int,
    R: int,
    *,
    separate_weights: bool = False,
) -> bool:
    """Closed-form ``NodeArch`` SRAM capacity & makespan check for ``MG_OP_CTRL_UP_GATE_NORM``."""
    if M < 1 or D < 1 or R < 1:
        return False
    cu = arch.primary_cu
    max_m_slot = max(1, int(cu.max_threads_per_tg) // (2 * max(1, int(cu.warp_size))))
    if M > max_m_slot:
        return False
    red_reserve_bytes = int(cu.usable_sram_bytes) // 16
    if (D * 4 + red_reserve_bytes) > int(cu.usable_sram_bytes):
        return False
    max_r = max(1, (2 * int(cu.cacheline_bytes)) // 4)
    if R > max_r:
        return False
    bf16_struct = STORAGE_CODEC_STRUCTURES[StorageCodec.BF16]
    bw = max(1e-6, float(arch.total_dram_bw_gbs) * float(arch.mem_bw_efficiency))
    l2_bw = max(bw, float(sum(d.l2_bw_gbs for d in arch.dies)))
    if separate_weights:
        t_lin = 2.0 * derive_local_linear_cost(arch, bf16_struct, M, D, R).time_us
    else:
        t_lin = derive_local_linear_cost(arch, bf16_struct, M, 2 * D, R).time_us
    t_lgn = float(arch.launch_alpha_us) + (5.0 * float(M) * float(D) * 2.0 + float(D) * 2.0) / (bw * 1e3)
    t_unfused = t_lin + t_lgn
    t_f_dram = (2.0 * float(D) * float(R) * 2.0 + 3.0 * float(M) * float(D) * 2.0 + float(M) * float(R) * 2.0 + float(D) * 2.0) / (bw * 1e3)
    t_f_l2 = (float(M) * 2.0 * float(D) * float(R) * 2.0) / (l2_bw * 1e3)
    t_f_alu = (4.0 * float(M) * float(D) * float(R)) / (max(arch.alu_f32_tflops, 1e-6) * 1e6)
    t_fused = 2.0 * float(arch.launch_alpha_us) + max(t_f_dram, t_f_l2, t_f_alu)
    return t_fused < t_unfused


class PassCSEAndFuseNormPairCat:
    """General AOT pass:
    1) CSE identical pure MG_OP_MP_NORM(x, eps) ops (eliminating duplicate destination norms).
    2) Fuse MG_OP_MP_NORM(a, eps) + MG_OP_MP_NORM(b, eps) + MG_OP_CONCAT(na, nb) along last dim
       into a single-pass MG_OP_MP_NORM_PAIR_CAT(a, b, eps), pruning dead unary norms."""

    def __init__(self, *, node_arch: str | NodeArch | None = None) -> None:
        self.node_arch = node_arch

    def run(self, graph: MeshIRGraph) -> int:
        arch = _resolve_node_arch_for_schedule(self.node_arch or graph.metadata.get("node_arch"))
        cu = arch.primary_cu
        cse_hits = 0
        fused_pairs = 0

        # 1. Pure CSE for MG_OP_MP_NORM(x, eps)
        seen_mp: dict[tuple[str, float, int], str] = {}
        dead: set[int] = set()
        for i, node in enumerate(graph.nodes):
            # Invalidate cache if any op writes a buffer
            for out_nm in node.outputs:
                if out_nm is not None:
                    seen_mp = {k: v for k, v in seen_mp.items() if k[0] != out_nm}
            if node.kind == MG_OP_MP_NORM and node.inputs and node.inputs[0] is not None and node.outputs and node.outputs[0] is not None:
                key = (node.inputs[0], round(float(node.f[0]), 12), int(node.mg_dtype))
                prev = seen_mp.get(key)
                if prev is not None:
                    graph.replace_all_uses(node.outputs[0], prev)
                    dead.add(i)
                    cse_hits += 1
                else:
                    seen_mp[key] = node.outputs[0]
        if dead:
            graph.nodes = [n for i, n in enumerate(graph.nodes) if i not in dead]

        # 2. Fuse MG_OP_CONCAT(mp_norm(a), mp_norm(b)) -> MG_OP_MP_NORM_PAIR_CAT(a, b)
        mp_prod: dict[str, int] = {}
        for i, node in enumerate(graph.nodes):
            if node.kind == MG_OP_MP_NORM and node.outputs and node.outputs[0] is not None:
                mp_prod[node.outputs[0]] = i

        for i, node in enumerate(graph.nodes):
            if node.kind != MG_OP_CONCAT or len(node.inputs) < 2:
                continue
            a_nm, b_nm = node.inputs[0], node.inputs[1]
            if a_nm not in mp_prod or b_nm not in mp_prod:
                continue
            pa = graph.nodes[mp_prod[a_nm]]
            pb = graph.nodes[mp_prod[b_nm]]
            # Match same (rows, dim, eps, dtype) and concat K0 == K1 == dim
            if (
                pa.mg_dtype == pb.mg_dtype == node.mg_dtype == MG_DTYPE_BF16
                and int(pa.u[0]) == int(pb.u[0]) == int(node.u[0])
                and int(pa.u[1]) == int(pb.u[1]) == int(node.u[1]) == int(node.u[2])
                and abs(float(pa.f[0]) - float(pb.f[0])) < 1e-12
            ):
                node.kind = MG_OP_MP_NORM_PAIR_CAT
                node.inputs = [pa.inputs[0], pb.inputs[0]]
                node.u = [int(pa.u[0]), int(pa.u[1]), 0, 0, 0, 0, 0, 0]
                node.f = [float(pa.f[0]), 0.0, 0.0, 0.0]
                fused_pairs += 1

        # 3. Dead-code eliminate any MG_OP_MP_NORM whose output now has 0 users
        if fused_pairs > 0:
            used: set[str] = set()
            for node in graph.nodes:
                for inp in node.inputs:
                    if inp is not None:
                        used.add(inp)
            graph.nodes = [
                n for n in graph.nodes
                if not (n.kind == MG_OP_MP_NORM and n.outputs and n.outputs[0] not in used)
            ]

        # 4. Fuse MG_OP_MP_NORM_PAIR_CAT(dest, msg) -> MG_OP_LINEAR(pair, W_down) into MG_OP_CTRL_PAIR_DOWN (M<=16)
        use_cnt: dict[str, int] = {}
        for node in graph.nodes:
            for inp in node.inputs:
                if inp is not None:
                    use_cnt[inp] = use_cnt.get(inp, 0) + 1
                    if inp in graph.values:
                        base = graph.values[inp].alias_of
                        if base is not None:
                            use_cnt[base] = use_cnt.get(base, 0) + 1

        pair_prod: dict[str, int] = {}
        for i, node in enumerate(graph.nodes):
            if node.kind == MG_OP_MP_NORM_PAIR_CAT and node.outputs and node.outputs[0] is not None:
                pair_prod[node.outputs[0]] = i

        ctrl_down_fused = 0
        dead_idx: set[int] = set()
        for i, node in enumerate(graph.nodes):
            if node.kind != MG_OP_LINEAR or len(node.inputs) < 2 or not node.outputs:
                continue
            p_nm = node.inputs[0]
            if p_nm not in pair_prod or use_cnt.get(p_nm, 0) != 1:
                continue
            pi = pair_prod[p_nm]
            pn = graph.nodes[pi]
            M, R, K = int(node.u[0]), int(node.u[1]), int(node.u[2])
            D = int(pn.u[1])
            if (
                int(pn.u[0]) == M and K == 2 * D and (D % 4 == 0)
                and node.mg_dtype == MG_DTYPE_BF16 and pn.mg_dtype == MG_DTYPE_BF16
                and _ctrl_pair_down_feasible(arch, M, R, D)
            ):
                node.kind = MG_OP_CTRL_PAIR_DOWN
                node.inputs = [pn.inputs[0], pn.inputs[1], node.inputs[1]]
                node.u = [M, R, D, 0, 0, 0, 0, 0]
                node.f = [float(pn.f[0]), 0.0, 0.0, 0.0]
                dead_idx.add(pi)
                ctrl_down_fused += 1

        # 5. Fuse controller up-projections -> MG_OP_LOOP_GATE_NORM into MG_OP_CTRL_UP_GATE_NORM
        #    when SRAM capacity and NodeArch fused-vs-unfused makespan admit it.
        lin_prod: dict[str, int] = {}
        for i, node in enumerate(graph.nodes):
            if i not in dead_idx and node.kind == MG_OP_LINEAR and node.outputs and node.outputs[0] is not None:
                lin_prod[node.outputs[0]] = i

        ctrl_red_reserve = int(cu.usable_sram_bytes) // 16
        ctrl_up_fused = 0
        for i, node in enumerate(graph.nodes):
            if node.kind != MG_OP_LOOP_GATE_NORM or len(node.inputs) < 5 or not node.outputs:
                continue
            dest_nm, msg_nm, g_nm, f_nm, nw_nm = node.inputs[:5]
            M, D = int(node.u[0]), int(node.u[1])
            if not (M >= 1 and (D % 4 == 0) and (D * 4 + ctrl_red_reserve) <= int(cu.usable_sram_bytes) and node.mg_dtype == MG_DTYPE_BF16):
                continue
            if g_nm in graph.values and f_nm in graph.values:
                gv, fv = graph.values[g_nm], graph.values[f_nm]
                if gv.alias_of is not None and gv.alias_of == fv.alias_of:
                    gf_nm = gv.alias_of
                    if gf_nm in lin_prod and use_cnt.get(gf_nm, 0) == 2:
                        li = lin_prod[gf_nm]
                        ln = graph.nodes[li]
                        lM, lN, lK = int(ln.u[0]), int(ln.u[1]), int(ln.u[2])
                        if (
                            lM == 1 and lM == M and lN == 2 * D and (lK % 4 == 0)
                            and gv.alias_byte_off == 0 and fv.alias_byte_off == D * 2
                            and ln.mg_dtype == MG_DTYPE_BF16
                            and _ctrl_up_gate_norm_feasible(arch, M, D, lK, separate_weights=False)
                        ):
                            node.kind = MG_OP_CTRL_UP_GATE_NORM
                            node.inputs = [dest_nm, msg_nm, ln.inputs[0], ln.inputs[1], ln.inputs[1], nw_nm]
                            node.u = [M, D, lK, ctrl_up_fused & 15, 1, 0, 0, 0]
                            dead_idx.add(li)
                            ctrl_up_fused += 1
                            continue
            if (
                g_nm in lin_prod and f_nm in lin_prod
                and use_cnt.get(g_nm, 0) == 1 and use_cnt.get(f_nm, 0) == 1
            ):
                gi, fi = lin_prod[g_nm], lin_prod[f_nm]
                gn, fn = graph.nodes[gi], graph.nodes[fi]
                rk = int(gn.u[2])
                if (
                    gn.inputs[0] == fn.inputs[0]
                    and int(gn.u[0]) == M and int(fn.u[0]) == M
                    and int(gn.u[1]) == D and int(fn.u[1]) == D
                    and rk == int(fn.u[2]) and (rk % 4 == 0)
                    and gn.mg_dtype == MG_DTYPE_BF16 and fn.mg_dtype == MG_DTYPE_BF16
                    and _ctrl_up_gate_norm_feasible(arch, M, D, rk, separate_weights=True)
                ):
                    node.kind = MG_OP_CTRL_UP_GATE_NORM
                    node.inputs = [dest_nm, msg_nm, gn.inputs[0], gn.inputs[1], fn.inputs[1], nw_nm]
                    node.u = [M, D, rk, ctrl_up_fused & 15, 0, 0, 0, 0]
                    dead_idx.add(gi)
                    dead_idx.add(fi)
                    ctrl_up_fused += 1

        if dead_idx:
            graph.nodes = [n for i, n in enumerate(graph.nodes) if i not in dead_idx]

        total = cse_hits + fused_pairs + ctrl_down_fused + ctrl_up_fused
        graph.pass_log.append(
            f"PassCSEAndFuseNormPairCat(cse={cse_hits}, fused={fused_pairs}, "
            f"ctrl_down={ctrl_down_fused}, ctrl_up={ctrl_up_fused})"
        )
        return total


class PassSelectExecCodomain:
    """Derives ExecCodomain and Metal4/SM120 launch schedule bits from ``NodeArch``.

    Populates ``u[4]`` (ExecCodomain) using ``derive_gemv_mma_crossover_m(node, struct, N, K)``
    and encodes ``NodeArch``-derived schedule hints into ``u[6]`` bits 8..14:
      - bits 8..11: ``sg_per_tg`` (1, 2, or 4) from ``derive_tiling_and_occupancy(node, n_output=N)``
      - bit 12 (0x1000): ``compiler_exec_decided`` (runtime obeys ``u[4]`` without re-guessing M)
      - bits 13..14: ``tsm_code`` (1=16, 2=32)
    so ``rdma/mesh-graph.mm`` acts as a thin command encoder rather than a second compiler.
    """

    def __init__(
        self,
        *,
        target: str | None = None,
        node_arch: str | NodeArch | None = None,
    ) -> None:
        self.target = target
        self.node_arch = node_arch

    def run(self, graph: MeshIRGraph) -> int:
        resolved = 0
        for node in graph.nodes:
            target = node.attrs.get("target", self.target)
            arch_hint = node.attrs.get("node_arch", self.node_arch or target)
            arch = get_node_arch(arch_hint) if arch_hint is not None else M5_ULTRA_NODE
            if node.kind in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
                from .codec_algebra import AtomId, CodecDescriptor, ScaleFmt

                m, n_out, k_in = int(node.u[0]), int(node.u[1]), int(node.u[2])
                raw_c = int(node.u[3])
                cd = CodecDescriptor.from_legacy(raw_c, int(node.attrs.get("antithetic_depth_idx", 0)))
                legacy_sc = cd.to_legacy_storage_codec()
                cur_ec = ExecCodomain(int(node.u[4]))
                struct = STORAGE_CODEC_STRUCTURES.get(legacy_sc) if legacy_sc is not None else None
                if struct is None:
                    from .hardware_model import CodecStructure
                    struct = CodecStructure(
                        bpe_payload=cd.bpe(),
                        block_elems=64,
                        k_align=64,
                        basis_ops_per_elem=6.0 if cd.is_rotated else 0.0,
                        unpack_ops_by_operand=((HwOperand.BF16, 2.0 + 1.5 * float(cd.sparse_k)),),
                        sram_lut_bytes=64 if cd.atom == AtomId.LUT4_16 else 0,
                    )
                if cur_ec == ExecCodomain.AUTO:
                    if not bool(node.attrs.get("is_qk_dot", False)):
                        m_cross = derive_gemv_mma_crossover_m(arch, struct, max(n_out, 64), max(k_in, 64))
                        if m < m_cross:
                            ec = ExecCodomain.SIMD_GEMV
                        elif (
                            cd.sparse_k == 0
                            and cd.scale_fmt == ScaleFmt.PER_ROW_FP32
                            and cd.atom in (AtomId.INT4_SYM, AtomId.INT6_SYM, AtomId.INT8_SYM)
                            and arch.supports_mma(HwOperand.I8)
                            and m >= 32
                        ):
                            ec = ExecCodomain.MPP_I8
                        else:
                            ec = ExecCodomain.MPP_F16
                    else:
                        ec = resolve_exec_codomain(
                            legacy_sc if legacy_sc is not None else StorageCodec.LUT4_16,
                            m,
                            is_qk_dot=bool(node.attrs.get("is_qk_dot", False)),
                            target=target,
                        )
                    node.u[4] = int(ec)
                    node.attrs["exec_codomain"] = ec
                    resolved += 1
                elif target is not None and legacy_sc is not None:
                    admit_storage_codec_pair(legacy_sc, cur_ec, target=target)

                # Emit NodeArch-derived schedule hints into u[6] bits 8..14.
                feas = derive_tiling_and_occupancy(arch, n_output=max(n_out, 1))
                sg_tg = feas.recommended_sg_per_tg
                tsm_code = 1 if m <= 16 else 2
                sched_bits = ((sg_tg & 15) << 8) | 0x1000 | ((tsm_code & 3) << 13)
                node.u[6] = (int(node.u[6]) & ~0x7F00) | sched_bits
                node.attrs["launch_schedule"] = {
                    "node_sku": arch.sku_id,
                    "sg_per_tg": sg_tg,
                    "tsm": 16 if tsm_code == 1 else 32,
                    "exec_codomain": ExecCodomain(int(node.u[4])).name,
                }
            elif node.kind == MG_OP_MOE_GROUPED_WCODEC:
                m = int(node.u[0])
                codec = StorageCodec(int(node.u[4]))
                cur_ec = ExecCodomain(int(node.u[5]))
                if cur_ec == ExecCodomain.AUTO:
                    # Effective rows per active expert = M * top_k / max(1, active_experts) -> use M
                    ec = resolve_exec_codomain(codec, m, target=target)
                    node.u[5] = int(ec)
                    node.attrs["exec_codomain"] = ec
                    resolved += 1
                elif target is not None:
                    admit_storage_codec_pair(codec, cur_ec, target=target)
            elif node.kind == MG_OP_PAGED_MIXED_ATTENTION:
                if int(node.u[7]) == int(ExecCodomain.AUTO):
                    cold_c = node.attrs.get("cold_codec", StorageCodec.STREAM_LUT_I8)
                    ec = ExecCodomain.ADC_LUT if cold_c == StorageCodec.RVQ_27B else ExecCodomain.MPP_F16
                    node.u[7] = int(ec)
                    node.attrs["exec_codomain"] = ec
                    resolved += 1

        graph.pass_log.append(f"PassSelectExecCodomain(resolved={resolved})")
        return resolved


class PassBuildPartialOrderAndEffects:
    """Infers missing EffectSpecs on IR nodes and computes the causal partial order."""

    def run(self, graph: MeshIRGraph) -> int:
        for node in graph.nodes:
            if node.effects == EffectSpec():
                reads = tuple(x for x in node.inputs if x is not None)
                writes = tuple(x for x in node.outputs if x is not None)
                mutates = tuple(str(x) for x in node.attrs.get("mutates", ()) if x)
                fence = str(
                    node.attrs.get(
                        "fence_scope",
                        "P2P_RETIRE" if node.attrs.get("p2p_retire") else "NONE",
                    )
                )
                coll = _effective_collective_for_node(node)
                if reads or writes or mutates or fence != "NONE" or coll is not None:
                    node.effects = EffectSpec(
                        reads=reads,
                        writes=writes,
                        mutates=mutates,
                        fence_scope=fence,
                        collective=coll,
                    )
        preds = graph.build_partial_order()
        edges = sum(len(p) for p in preds.values())
        graph.pass_log.append(
            f"PassBuildPartialOrderAndEffects(nodes={len(graph.nodes)}, edges={edges})"
        )
        return edges


class PassCollapseAppendAndCopyBisim:
    """Pass 1: Weak-bisimulation elision of read-only MG_EW_COPY and destination-passing
    collapse of dim-0 MG_OP_CONCAT trees & growing prefix append chains (e.g. AttnRes stack_t,
    taps_cat, sconv_ins). Rewrites repeated concat copies into zero-copy MG_BUF_VIEW slices of
    one contiguous root buffer."""

    _MUTATING_OPS = frozenset({
        MG_OP_SCONV_UPDATE,
        MG_OP_CROSSING_SUM_SCONV,
        MG_OP_SCONV_COMMIT,
        MG_OP_KV_COMPRESSED_STORE,
        MG_OP_HEAD_NORM_ROPE,
        MG_OP_SPEC_VERIFY_COMMIT,
        MG_OP_STOCHASTIC_SAMPLE_VERIFY,
        MG_OP_WRITE_TOK_SLOT,
        MG_OP_VOCAB_ARGMAX,
    })

    def run(self, graph: MeshIRGraph) -> int:
        total_rewrites = 0
        total_rewrites += self._elide_readonly_copies(graph)
        total_rewrites += self._collapse_dim0_concats(graph)
        graph.pass_log.append(f"PassCollapseAppendAndCopyBisim(rewrites={total_rewrites})")
        return total_rewrites

    def _mutated_roots(self, graph: MeshIRGraph) -> set[str]:
        def _root(nm: str) -> str:
            cur = nm
            while cur in graph.values and graph.values[cur].alias_of is not None:
                cur = graph.values[cur].alias_of  # type: ignore[assignment]
            return cur

        muts: set[str] = set()
        for node in graph.nodes:
            if node.kind in self._MUTATING_OPS:
                for nm in node.outputs:
                    if nm is not None:
                        muts.add(_root(nm))
                if node.kind in (MG_OP_SPEC_VERIFY_COMMIT, MG_OP_STOCHASTIC_SAMPLE_VERIFY, MG_OP_WRITE_TOK_SLOT, MG_OP_VOCAB_ARGMAX):
                    for nm in node.inputs:
                        if nm is not None:
                            muts.add(_root(nm))
            if node.effects is not None:
                for nm in node.effects.mutates:
                    muts.add(_root(nm))
        return muts

    def _elide_readonly_copies(self, graph: MeshIRGraph) -> int:
        muts = self._mutated_roots(graph)

        def _root(nm: str) -> str:
            cur = nm
            while cur in graph.values and graph.values[cur].alias_of is not None:
                cur = graph.values[cur].alias_of  # type: ignore[assignment]
            return cur

        has_child: set[str] = set()
        for v in graph.values.values():
            if v.alias_of is not None:
                has_child.add(v.alias_of)

        repl: dict[str, str] = {}
        new_nodes: list[IRNode] = []
        elided = 0
        for node in graph.nodes:
            # Rewrite inputs using already-elided copies
            for i, nm in enumerate(node.inputs):
                if nm is not None and nm in repl:
                    node.inputs[i] = repl[nm]
            if (
                node.kind == MG_OP_ELEMENTWISE
                and len(node.u) >= 2
                and node.u[1] == MG_EW_COPY
                and node.inputs
                and node.inputs[0] is not None
                and node.outputs
                and node.outputs[0] is not None
            ):
                src = node.inputs[0]
                dst = node.outputs[0]
                sv = graph.values.get(src)
                dv = graph.values.get(dst)
                if (
                    sv is not None
                    and dv is not None
                    and not dv.is_persistent
                    and dv.alias_of is None
                    and dst not in has_child
                    and _root(src) not in muts
                    and _root(dst) not in muts
                    and sv.nbytes == dv.nbytes
                    and sv.mg_dtype == dv.mg_dtype
                ):
                    repl[dst] = src
                    elided += 1
                    continue
            new_nodes.append(node)
        if elided:
            graph.nodes = new_nodes
        return elided

    def _collapse_dim0_concats(self, graph: MeshIRGraph) -> int:
        muts = self._mutated_roots(graph)

        def _root(nm: str) -> str:
            cur = nm
            while cur in graph.values and graph.values[cur].alias_of is not None:
                cur = graph.values[cur].alias_of  # type: ignore[assignment]
            return cur

        # Map value -> producer node index & count of writers
        prod_idx: dict[str, int] = {}
        write_cnt: dict[str, int] = {}
        for i, nd in enumerate(graph.nodes):
            for o in nd.outputs:
                if o is not None:
                    prod_idx[o] = i
                    write_cnt[o] = write_cnt.get(o, 0) + 1

        # Identify dim-0 MG_OP_CONCAT nodes (M == 1, 2 inputs, 1 output)
        def _is_dim0_concat(nd: IRNode) -> bool:
            return (
                nd.kind == MG_OP_CONCAT
                and len(nd.u) >= 3
                and nd.u[0] == 1
                and len(nd.inputs) >= 2
                and nd.inputs[0] is not None
                and nd.inputs[1] is not None
                and len(nd.outputs) >= 1
                and nd.outputs[0] is not None
            )

        concat_by_out: dict[str, int] = {}
        concat_child_use_cnt: dict[str, int] = {}
        for i, nd in enumerate(graph.nodes):
            if _is_dim0_concat(nd):
                out_nm = nd.outputs[0]
                assert out_nm is not None
                concat_by_out[out_nm] = i
        for i, nd in enumerate(graph.nodes):
            if _is_dim0_concat(nd):
                a, b = nd.inputs[0], nd.inputs[1]
                if a in concat_by_out:
                    concat_child_use_cnt[a] = concat_child_use_cnt.get(a, 0) + 1  # type: ignore[arg-type]
                if b in concat_by_out:
                    concat_child_use_cnt[b] = concat_child_use_cnt.get(b, 0) + 1  # type: ignore[arg-type]

        # Root concats are maximal dim-0 concats OR shared sub-concats (e.g. prelude_stack_t used by multiple loop passes)
        root_concats = [
            nm for nm in concat_by_out
            if concat_child_use_cnt.get(nm, 0) != 1
        ]
        if not root_concats:
            return 0

        has_child_alias: set[str] = set()
        for v in graph.values.values():
            if v.alias_of is not None:
                has_child_alias.add(v.alias_of)

        # Track non-concat uses of intermediate concat nodes (e.g. stack_k read by attn_res_mix)
        non_concat_users: dict[str, list[int]] = {}
        for i, nd in enumerate(graph.nodes):
            if _is_dim0_concat(nd):
                continue
            for inp in nd.inputs:
                if inp is not None and inp in concat_by_out:
                    non_concat_users.setdefault(inp, []).append(i)

        dead_ops: set[int] = set()
        insert_after: dict[int, list[IRNode]] = {}
        redirected_leaves: set[str] = set()
        collapsed = 0
        copy_seq = 0

        for root_nm in root_concats:
            root_val = graph.values.get(root_nm)
            if root_val is None or root_val.alias_of is not None or _root(root_nm) in muts:
                continue

            # Flatten binary concat tree into ordered leaves and track every intermediate node's byte span
            leaves: list[tuple[str, int, int]] = []  # (leaf_name, byte_off, nbytes)
            inter_spans: list[tuple[str, int, int]] = []  # (inter_concat_name, byte_off, nbytes)
            tree_ops: list[int] = []
            valid_tree = True
            seen_nodes: set[str] = set()

            def _flatten(nm: str, base_off: int) -> int:
                nonlocal valid_tree
                if not valid_tree or nm in seen_nodes:
                    valid_tree = False
                    return 0
                v = graph.values.get(nm)
                if v is None:
                    valid_tree = False
                    return 0
                if nm in concat_by_out and (nm == root_nm or concat_child_use_cnt.get(nm, 0) == 1):
                    ci = concat_by_out[nm]
                    if ci in dead_ops:
                        valid_tree = False
                        return 0
                    seen_nodes.add(nm)
                    tree_ops.append(ci)
                    cnd = graph.nodes[ci]
                    a, b = cnd.inputs[0], cnd.inputs[1]
                    assert a is not None and b is not None
                    nb_a = _flatten(a, base_off)
                    nb_b = _flatten(b, base_off + nb_a)
                    tot = nb_a + nb_b
                    if tot != v.nbytes:
                        valid_tree = False
                        return 0
                    if nm != root_nm:
                        inter_spans.append((nm, base_off, tot))
                    return tot
                leaves.append((nm, base_off, v.nbytes))
                return v.nbytes

            total_nb = _flatten(root_nm, 0)
            if not valid_tree or total_nb != root_val.nbytes or len(leaves) < 2:
                continue
            # Ensure no intermediate concat node is itself a persistent graph output (only root_nm may be)
            if any(graph.values[inm].is_persistent for inm, _, _ in inter_spans):
                continue

            # Rewrite intermediate concat nodes (e.g. stack_0..stack_{B-2}) into zero-copy prefix views of root_nm!
            for inm, boff, nb in inter_spans:
                iv = graph.values[inm]
                iv.alias_of = root_nm
                iv.alias_byte_off = boff
                iv.buf_kind = MG_BUF_VIEW

            # Redirect each eligible leaf's producer directly into MG_BUF_VIEW(root_nm, boff),
            # or emit a single flat 1x MG_EW_COPY into view(root_nm, boff) when leaf is shared/persistent.
            leaf_counts: dict[str, int] = {}
            for lnm, _, _ in leaves:
                leaf_counts[lnm] = leaf_counts.get(lnm, 0) + 1

            # Also prevent redirecting a leaf if any op after leaf's producer would write before root_nm exists
            # (root_nm is allocated for the full span of all views; only verify leaf is single-def & unaliased).
            for lnm, boff, nb in leaves:
                lv = graph.values[lnm]
                pi = prod_idx.get(lnm, -1)
                pnode = graph.nodes[pi] if pi >= 0 else None
                can_redirect = (
                    pnode is not None
                    and write_cnt.get(lnm, 0) == 1
                    and leaf_counts[lnm] == 1
                    and lnm not in redirected_leaves
                    and not lv.is_persistent
                    and lv.alias_of is None
                    and lnm not in has_child_alias
                    and _root(lnm) not in muts
                    and pnode.kind not in self._MUTATING_OPS
                    and pnode.kind not in (MG_OP_CONCAT, MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM)
                    and (boff % 16) == 0
                )
                if can_redirect:
                    lv.alias_of = root_nm
                    lv.alias_byte_off = boff
                    lv.buf_kind = MG_BUF_VIEW
                    redirected_leaves.add(lnm)
                else:
                    # Emit ONE flat 1x MG_EW_COPY right after leaf is produced (or at op 0 if placeholder)
                    copy_seq += 1
                    vnm = f"{root_nm}__dp_slot_{copy_seq}"
                    graph.values[vnm] = IRValue(
                        vnm,
                        lv.shape,
                        lv.mg_dtype,
                        nb,
                        buf_kind=MG_BUF_VIEW,
                        alias_of=root_nm,
                        alias_byte_off=boff,
                    )
                    n_el = math.prod(lv.shape) if lv.shape else (nb // max(1, 2 if lv.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F16) else 4))
                    cp_op = IRNode(
                        MG_OP_ELEMENTWISE,
                        lv.mg_dtype,
                        inputs=[lnm, None],
                        outputs=[vnm],
                        u=[n_el, MG_EW_COPY, 0, 0, 0, 0, 0, 0],
                    )
                    anchor = pi if pi >= 0 else prod_idx.get(_root(lnm), -1)
                    insert_after.setdefault(anchor, []).append(cp_op)

            for ci in tree_ops:
                dead_ops.add(ci)
            collapsed += len(tree_ops)

        if collapsed > 0:
            new_nodes: list[IRNode] = []
            if -1 in insert_after:
                new_nodes.extend(insert_after[-1])
            for i, nd in enumerate(graph.nodes):
                if i not in dead_ops:
                    new_nodes.append(nd)
                if i in insert_after:
                    new_nodes.extend(insert_after[i])
            graph.nodes = new_nodes
        return collapsed


class PassBridgeTypedBisimRewrites:
    """Pass 2A: Bridges Tier-1 weak_bisim rewrites (bisim_rewrites.py) directly onto MeshIRGraph:
      1. CoalesceLinearAllReduce: AR(A) + AR(B) -> AR(A + B) when two standalone MG_OP_ALLREDUCE
         outputs meet at MG_EW_ADD with no other consumers.
      2. CommuteSoftcapBeforeArgmax: elides monotone MG_EW_SOFTCAP immediately preceding
         MG_OP_VOCAB_ARGMAX when the softcapped logits have no other consumer."""

    def run(self, graph: MeshIRGraph) -> int:
        applied = 0
        # Build consumer counts
        use_cnt: dict[str, int] = {}
        prod: dict[str, int] = {}
        for i, nd in enumerate(graph.nodes):
            for inp in nd.inputs:
                if inp is not None:
                    use_cnt[inp] = use_cnt.get(inp, 0) + 1
            for o in nd.outputs:
                if o is not None:
                    prod[o] = i

        dead: set[int] = set()
        insert_after: dict[int, list[IRNode]] = {}

        # Rule 1: AR(A) + AR(B) -> AR(A + B)
        for i, nd in enumerate(graph.nodes):
            if (
                nd.kind == MG_OP_ELEMENTWISE
                and len(nd.u) >= 2
                and nd.u[1] == MG_EW_ADD
                and len(nd.inputs) >= 2
                and nd.inputs[0] is not None
                and nd.inputs[1] is not None
                and nd.outputs
                and nd.outputs[0] is not None
            ):
                a_nm, b_nm = nd.inputs[0], nd.inputs[1]
                pa = prod.get(a_nm, -1)
                pb = prod.get(b_nm, -1)
                if (
                    pa >= 0
                    and pb >= 0
                    and pa != pb
                    and pa not in dead
                    and pb not in dead
                    and graph.nodes[pa].kind == MG_OP_ALLREDUCE
                    and graph.nodes[pb].kind == MG_OP_ALLREDUCE
                    and use_cnt.get(a_nm, 0) == 1
                    and use_cnt.get(b_nm, 0) == 1
                    and not graph.values[a_nm].is_persistent
                    and not graph.values[b_nm].is_persistent
                ):
                    na = graph.nodes[pa]
                    nb = graph.nodes[pb]
                    if na.inputs[0] is not None and nb.inputs[0] is not None and na.crossing_spec == nb.crossing_spec:
                        out_nm = nd.outputs[0]
                        sum_nm = f"{out_nm}__pre_ar_sum"
                        ov = graph.values[out_nm]
                        graph.values[sum_nm] = IRValue(sum_nm, ov.shape, ov.mg_dtype, ov.nbytes)
                        nd.inputs[0] = na.inputs[0]
                        nd.inputs[1] = nb.inputs[0]
                        nd.outputs[0] = sum_nm
                        ar_node = IRNode(
                            MG_OP_ALLREDUCE,
                            ov.mg_dtype,
                            inputs=[sum_nm, None, None, None],
                            outputs=[out_nm, None],
                            u=list(na.u),
                            crossing_spec=na.crossing_spec,
                            attrs={**na.attrs, "bisim_witness": "coalesce_linear_allreduce"},
                        )
                        dead.add(pa)
                        dead.add(pb)
                        insert_after.setdefault(i, []).append(ar_node)
                        applied += 1

        # Rule 2: Elide monotone MG_EW_SOFTCAP feeding only MG_OP_VOCAB_ARGMAX (argmax(cap*tanh(x/cap)) == argmax(x))
        for i, nd in enumerate(graph.nodes):
            if nd.kind == MG_OP_VOCAB_ARGMAX and nd.inputs and nd.inputs[0] is not None:
                src = nd.inputs[0]
                ps = prod.get(src, -1)
                if (
                    ps >= 0
                    and ps not in dead
                    and graph.nodes[ps].kind == MG_OP_ELEMENTWISE
                    and len(graph.nodes[ps].u) >= 2
                    and graph.nodes[ps].u[1] == MG_EW_SOFTCAP
                    and use_cnt.get(src, 0) == 1
                    and not graph.values[src].is_persistent
                    and graph.nodes[ps].inputs[0] is not None
                ):
                    nd.inputs[0] = graph.nodes[ps].inputs[0]
                    nd.attrs["bisim_witness"] = "elide_monotone_softcap_before_argmax"
                    dead.add(ps)
                    applied += 1

        if applied > 0:
            new_nodes: list[IRNode] = []
            for i, nd in enumerate(graph.nodes):
                if i not in dead:
                    new_nodes.append(nd)
                if i in insert_after:
                    new_nodes.extend(insert_after[i])
            graph.nodes = new_nodes

        graph.pass_log.append(f"PassBridgeTypedBisimRewrites(applied={applied})")
        return applied


class PassHoistTransientBuffers:
    """Marks all non-persistent intermediate activations as MG_BUF_TRANSIENT so libmesh-graph.dylib's
    wave-aware plan_transient_aliasing packs them onto a shared MTLHeap safely under MTLDispatchTypeConcurrent."""

    def run(self, graph: MeshIRGraph) -> int:
        referenced: set[str] = set()
        for node in graph.nodes:
            for nm in node.inputs:
                if nm is not None:
                    referenced.add(nm)
            for nm in node.outputs:
                if nm is not None:
                    referenced.add(nm)

        has_child_alias: set[str] = set()
        for val in graph.values.values():
            cur = val.alias_of
            while cur is not None:
                has_child_alias.add(cur)
                pv = graph.values.get(cur)
                cur = pv.alias_of if pv is not None else None

        hoisted = 0
        for name, val in graph.values.items():
            if val.is_persistent or val.alias_of is not None or name in has_child_alias:
                continue
            if name not in referenced:
                continue
            val.buf_kind = MG_BUF_TRANSIENT
            if val.mem_scope == MemScope.LOCAL_HBM:
                val.mem_scope = MemScope.TRANSIENT_ARENA
            hoisted += 1

        graph.pass_log.append(f"PassHoistTransientBuffers(hoisted={hoisted})")
        return hoisted


class PassTileAlgebraify:
    """Backend-neutral IR->IR tile algebraification for ALL matmul-flavored ops.

    Runs uniformly across PyTorch->FX->AS5 Metal 4 (``run_numerics_ir_pipeline``)
    and PyTorch->FX->SM120 CUDA/SASS (``run_sm120_ir_pipeline``):
      1. Derives ``MatmulTileFactorization`` purely from ``HardwareTileAlgebra``
         + op codec/dtype for every linear, wcodec, MoE, attention/KV, and
         SM120-internal matmul node.
      2. Propagates algebraic zero-padding extents through zero-preserving
         elementwise/residual ops (``f(0) == 0``), cancels redundant
         intermediate ``slice -> pad`` pairs with ``BIT_EXACT`` (``eps_kl=0.0``)
         witnesses at downstream matmul consumers, and marks pure redundant
         copy/slice/pad ops with ``tile_elidable_slice_pad = True``.
      3. Annotates non-zero-preserving boundary ops (norms, softmax, vocab
         sampling, opaque uses) with ``tile_valid_extent`` so norms divide by
         the valid extent and softmax/argmax mask padded lanes to ``-inf``.
    """

    _MATMUL_OP_FAMILY: dict[int, str] = {
        MG_OP_LINEAR: "linear",
        MG_OP_LINEAR_PUBLISH: "linear",
        MG_OP_WCODEC_LINEAR: "wcodec_linear",
        MG_OP_WCODEC_LINEAR_PUBLISH: "wcodec_linear",
        MG_OP_MOE_GROUPED_WCODEC: "moe_routed",
        MG_OP_MOE_GROUPED_WCODEC_PUBLISH: "moe_routed",
        MG_OP_KV_SDPA_DECODE: "attention",
        MG_OP_PAGED_MIXED_ATTENTION: "attention",
        MG_OP_KV_COMPRESSED_STORE: "kv_store",
        MG_OP_CTRL_PAIR_DOWN: "linear",
        MG_OP_CTRL_UP_GATE_NORM: "linear",
        MG_OP_MARKOV_CHAIN: "linear",
        # SM120 internal matmul opcodes (skinny GEMV, block-split GEMV/tiled)
        1002: "linear",
        1005: "block_split_linear",
        1008: "block_split_linear",
    }

    _ZERO_PRESERVING_EW: frozenset[int] = frozenset(
        {
            MG_EW_ADD,
            MG_EW_MUL,
            MG_EW_SCALE,
            MG_EW_ADD_SCALE,
            MG_EW_GELU,
            MG_EW_SILU,
            MG_EW_RELU,
            MG_EW_COPY,
            MG_EW_MUL_SLICE,
            MG_EW_RES_SCALE,
            MG_EW_TANH,
            MG_EW_SOFTCAP,
        }
    )

    _BOUNDARY_OPS: frozenset[int] = frozenset(
        {
            MG_OP_RMS_NORM,
            MG_OP_CROSSING_SUM_NORM,
            MG_OP_MP_NORM,
            MG_OP_DUAL_CROSSING_NORM,
            MG_OP_VOCAB_ARGMAX,
            MG_OP_STOCHASTIC_SAMPLE_VERIFY,
            MG_OP_HIER_SOFTMAX_REDUCE,
            # SM120 internal boundary opcodes (fused norms, P2P norms, opaque uses)
            1001,
            1003,
            1004,
            1006,
            1007,
        }
    )

    def __init__(
        self,
        algebra: Any = None,
        *,
        extra_matmul_ops: dict[int, str] | set[int] | frozenset[int] | None = None,
        extra_boundary_ops: set[int] | frozenset[int] | None = None,
    ) -> None:
        from .tile_algebra import AS5_METAL4_TILE_ALGEBRA, tile_algebra_for_target

        self.algebra = (
            AS5_METAL4_TILE_ALGEBRA
            if algebra is None
            else tile_algebra_for_target(algebra)
        )
        self._matmul_ops = dict(self._MATMUL_OP_FAMILY)
        if isinstance(extra_matmul_ops, dict):
            self._matmul_ops.update(extra_matmul_ops)
        elif extra_matmul_ops is not None:
            for op_code in extra_matmul_ops:
                self._matmul_ops[int(op_code)] = "linear"
        self._boundary_ops = set(self._BOUNDARY_OPS)
        if extra_boundary_ops is not None:
            self._boundary_ops.update(int(op_code) for op_code in extra_boundary_ops)

    @staticmethod
    def _codec_hint(node: IRNode) -> str | int | None:
        if "weight_codec" in node.attrs:
            return node.attrs["weight_codec"]
        if "kv_codec" in node.attrs:
            return node.attrs["kv_codec"]
        if "codec" in node.attrs:
            return node.attrs["codec"]
        if node.kind in (1005, 1008):
            return "block_split"
        if node.kind in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
            if len(node.u) > 3 and int(node.u[3]) > 0:
                return int(node.u[3])
            return "wcodec"
        if node.kind in (MG_OP_MOE_GROUPED_WCODEC, MG_OP_MOE_GROUPED_WCODEC_PUBLISH):
            if len(node.u) > 4 and int(node.u[4]) > 0:
                return int(node.u[4])
            return "nvfp4"
        if node.kind == MG_OP_KV_COMPRESSED_STORE:
            return "had_kv"
        return None

    @staticmethod
    def _infer_mnk(
        node: IRNode, values: dict[str, IRValue]
    ) -> tuple[int | str, int | str, int | str]:
        in0 = values.get(node.inputs[0]) if node.inputs and node.inputs[0] else None
        out0 = values.get(node.outputs[0]) if node.outputs and node.outputs[0] else None
        m_dim: int | str = (
            int(math.prod(in0.shape[:-1]))
            if (
                in0 is not None
                and len(in0.shape) >= 2
                and all(isinstance(d, int) and d > 0 for d in in0.shape[:-1])
            )
            else (
                in0.shape[0]
                if (in0 is not None and in0.shape and isinstance(in0.shape[0], int) and in0.shape[0] > 0)
                else (int(node.u[0]) if (len(node.u) > 0 and int(node.u[0]) > 0) else "M")
            )
        )
        k_dim: int | str = (
            in0.shape[-1]
            if (in0 is not None and in0.shape and isinstance(in0.shape[-1], int) and in0.shape[-1] > 0)
            else (int(node.u[2]) if (len(node.u) > 2 and int(node.u[2]) > 0) else "K")
        )
        n_dim: int | str = (
            out0.shape[-1]
            if (out0 is not None and out0.shape and isinstance(out0.shape[-1], int) and out0.shape[-1] > 0)
            else (int(node.u[1]) if (len(node.u) > 1 and int(node.u[1]) > 0) else k_dim)
        )
        return m_dim, n_dim, k_dim

    def _is_zero_preserving(self, node: IRNode) -> bool:
        if node.kind == MG_OP_ELEMENTWISE:
            ew_code = int(node.u[1]) if len(node.u) > 1 else -1
            return ew_code in self._ZERO_PRESERVING_EW
        return node.kind in (
            MG_OP_GATE_UP_ACT,
            MG_OP_PLE_GATE,
            MG_OP_PARALLEL_FORK,
            MG_OP_PARALLEL_JOIN,
        )

    @staticmethod
    def _is_copy_slice_or_pad(node: IRNode) -> bool:
        if node.kind != MG_OP_ELEMENTWISE:
            return False
        ew_code = int(node.u[1]) if len(node.u) > 1 else -1
        return bool(
            ew_code == MG_EW_COPY
            or node.attrs.get("tile_pad_op")
            or node.attrs.get("tile_slice_op")
        )

    def run(self, graph: MeshIRGraph) -> int:
        from .tile_algebra import factorize_matmul_dims

        padded_extents: dict[str, tuple[int, int]] = {}
        factorized = 0
        propagated = 0
        cancelled = 0
        boundary_masks = 0
        elidable_slice_pads = 0

        candidate_elide_idxs: list[int] = []
        cancelled_matmul_idxs: set[int] = set()

        for idx, node in enumerate(graph.nodes):
            in_names = [nm for nm in node.inputs if nm is not None]
            out_names = [nm for nm in node.outputs if nm is not None]
            fam = self._matmul_ops.get(node.kind)
            if fam is None and node.kind == MG_OP_AIR_KERNEL:
                if "contract" in node.attrs:
                    fam = "linear"
                elif "dual_contract_act" in node.attrs:
                    fam = "linear"
            if fam is not None:
                if node.kind == MG_OP_AIR_KERNEL and "contract" in node.attrs:
                    _ec = node.attrs["contract"]
                    m_dim, n_dim, k_dim = int(_ec.M), int(_ec.N), int(_ec.K)
                elif node.kind == MG_OP_AIR_KERNEL and "dual_contract_act" in node.attrs:
                    _du = node.attrs["dual_contract_act"]
                    m_dim, n_dim, k_dim = int(_du.M), int(_du.N), int(_du.K)
                else:
                    m_dim, n_dim, k_dim = self._infer_mnk(node, graph.values)
                codec_hint = self._codec_hint(node)
                factor = factorize_matmul_dims(
                    self.algebra,
                    m=m_dim,
                    n=n_dim,
                    k=k_dim,
                    op_family=fam,
                    dtype_or_codec=codec_hint,
                )
                node.attrs["tile_factorization"] = factor.to_dict()
                factorized += 1

                # Check if an incoming padded activation cancels slice -> pad!
                for nm in in_names:
                    ext = padded_extents.get(nm)
                    if (
                        ext is not None
                        and isinstance(factor.k_valid, int)
                        and isinstance(factor.k_aligned, int)
                        and (ext[0] == factor.k_valid or ext[1] == factor.k_valid)
                        and (ext[1] % factor.tile_k == 0 or ext[1] == factor.k_aligned)
                    ):
                        node.attrs["tile_pad_slice_cancelled"] = True
                        node.attrs["tile_pad_bisim_witness"] = {
                            "rule_id": "tile_pad_cancel_bisim",
                            "contract": NumericsContract.BIT_EXACT.value,
                            "eps_kl": 0.0,
                            "valid_extent": ext[0],
                            "aligned_extent": ext[1],
                        }
                        cancelled += 1
                        cancelled_matmul_idxs.add(idx)
                        break

                if (
                    factor.pad_n > 0
                    and isinstance(factor.n_valid, int)
                    and isinstance(factor.n_aligned, int)
                ):
                    for onm in out_names:
                        padded_extents[onm] = (factor.n_valid, factor.n_aligned)
                continue

            incoming_pad = next(
                (padded_extents[nm] for nm in in_names if nm in padded_extents), None
            )

            # Explicit standalone last-dim zero pad establishes a padded extent even
            # when its input was not previously tile-padded.
            if incoming_pad is None and node.attrs.get("tile_pad_op"):
                v_ext = int(node.attrs.get("tile_pad_valid", 0))
                a_ext = int(node.attrs.get("tile_pad_aligned", 0))
                if a_ext > v_ext > 0:
                    for onm in out_names:
                        padded_extents[onm] = (v_ext, a_ext)
                    node.attrs["tile_pad_propagated"] = {
                        "valid_extent": v_ext,
                        "aligned_extent": a_ext,
                    }
                    propagated += 1
                continue

            if incoming_pad is None:
                continue

            if self._is_zero_preserving(node):
                valid_ext, aligned_ext = incoming_pad
                if node.attrs.get("tile_pad_op"):
                    pad_a = int(node.attrs.get("tile_pad_aligned", aligned_ext))
                    if pad_a == aligned_ext:
                        candidate_elide_idxs.append(idx)
                    elif pad_a > aligned_ext:
                        aligned_ext = pad_a
                elif self._is_copy_slice_or_pad(node):
                    candidate_elide_idxs.append(idx)

                node.attrs["tile_pad_propagated"] = {
                    "valid_extent": valid_ext,
                    "aligned_extent": aligned_ext,
                }
                for onm in out_names:
                    padded_extents[onm] = (valid_ext, aligned_ext)
                propagated += 1
            elif node.kind in self._boundary_ops or any(
                graph.values.get(onm) is not None and graph.values[onm].is_persistent
                for onm in out_names
            ):
                node.attrs["tile_valid_extent"] = incoming_pad[0]
                node.attrs["tile_aligned_extent"] = incoming_pad[1]
                boundary_masks += 1

        # Backward check: mark redundant copy/slice/pad ops whose non-persistent output
        # feeds exclusively into tile-aligned cancelled matmuls (or other elidable ops).
        if candidate_elide_idxs and cancelled_matmul_idxs:
            val_users: dict[str, list[int]] = {}
            for u_idx, u_node in enumerate(graph.nodes):
                for inp in u_node.inputs:
                    if inp is not None:
                        val_users.setdefault(inp, []).append(u_idx)

            elidable_idxs: set[int] = set()
            for c_idx in reversed(candidate_elide_idxs):
                c_node = graph.nodes[c_idx]
                c_outs = [nm for nm in c_node.outputs if nm is not None]
                c_ins = [nm for nm in c_node.inputs if nm is not None]
                if len(c_outs) != 1 or not c_ins:
                    continue
                out_nm = c_outs[0]
                out_val = graph.values.get(out_nm)
                if out_val is None or out_val.is_persistent or out_val.alias_of is not None:
                    continue
                users = val_users.get(out_nm, [])
                if users and all(
                    (u in cancelled_matmul_idxs or u in elidable_idxs) for u in users
                ):
                    c_node.attrs["tile_elidable_slice_pad"] = True
                    elidable_idxs.add(c_idx)
                    elidable_slice_pads += 1

        graph.metadata["tile_value_extents"] = dict(padded_extents)
        graph.metadata["tile_algebra_stats"] = {
            "target": self.algebra.target,
            "annotated_matmuls": factorized,
            "cancelled_pad_slices": cancelled,
            "propagated_ops": propagated,
            "boundary_masks": boundary_masks,
            "elidable_slice_pads": elidable_slice_pads,
        }
        graph.pass_log.append(
            f"PassTileAlgebraify(target={self.algebra.target}, "
            f"factorized={factorized}, pad_propagated={propagated}, "
            f"pad_cancelled={cancelled}, boundary_masks={boundary_masks}, "
            f"elidable_slice_pads={elidable_slice_pads})"
        )
        return factorized


class PassCoalesceCollectivesAndScheduleStreams:
    """EffectSpec-driven parallel diamond stream scheduler & collective owner planner.

    Uses ``EffectSpec``, ``CollectiveEffect``, ``MeshIRGraph.build_partial_order()``,
    and ``graph.are_independent(a, b, allow_shared_collective=True)`` to discover
    arbitrary disjoint parallel diamonds (``src -> [Branch A] + [Branch B] -> join``)
    without hardcoding MLP/MoE topologies:
      1. Assigns concurrent stream schedules (``scheduled_stream = 0`` vs ``1``)
         and ``parallel_region_id`` on discovered branches and their join.
      2. Pairs matching shared-communicator collectives across independent branches
         with ``collective_owner = "dual_collective_coalesced"`` and
         ``dual_collective_partner = partner_idx``.
      3. Marks standalone linear-chain collectives with
         ``collective_owner = "single_collective"``.
      4. Records the structured plan in ``graph.metadata["collective_stream_plan"]``.
    """

    @staticmethod
    def _is_join_candidate(node: IRNode) -> bool:
        if node.kind == MG_OP_PARALLEL_JOIN:
            return True
        return node.kind == MG_OP_ELEMENTWISE and len(node.u) > 1 and int(node.u[1]) == MG_EW_ADD

    def run(self, graph: MeshIRGraph) -> int:
        graph.build_partial_order()
        n_nodes = len(graph.nodes)
        non_coll_closure = graph._transitive_preds(use_non_collective=True)

        producer_of: dict[str, int] = {}
        for idx, node in enumerate(graph.nodes):
            for out_nm in node.outputs:
                if out_nm is not None:
                    producer_of[out_nm] = idx

        claimed_nodes: set[int] = set()
        regions: list[dict[str, Any]] = []
        all_dual_pairs: list[tuple[int, int]] = []
        region_counter = 0

        for j_idx, j_node in enumerate(graph.nodes):
            if j_idx in claimed_nodes or not self._is_join_candidate(j_node):
                continue
            valid_ins = [nm for nm in j_node.inputs if nm is not None]
            if len(valid_ins) < 2:
                continue
            in_a, in_b = valid_ins[0], valid_ins[1]
            if in_a == in_b:
                continue
            pa = producer_of.get(in_a)
            pb = producer_of.get(in_b)
            if pa is None or pb is None or pa == pb:
                continue

            anc_a = {pa} | set(non_coll_closure.get(pa, ()))
            anc_b = {pb} | set(non_coll_closure.get(pb, ()))
            common = anc_a & anc_b
            branch_a = sorted(
                i
                for i in (anc_a - anc_b)
                if graph.nodes[i].kind not in (MG_OP_PARALLEL_FORK, MG_OP_PARALLEL_JOIN)
            )
            branch_b = sorted(
                i
                for i in (anc_b - anc_a)
                if graph.nodes[i].kind not in (MG_OP_PARALLEL_FORK, MG_OP_PARALLEL_JOIN)
            )
            if not branch_a or not branch_b:
                continue
            if any(i in claimed_nodes for i in branch_a) or any(
                i in claimed_nodes for i in branch_b
            ):
                continue

            # Prove pairwise EffectSpec independence across the two branches.
            if any(
                not graph.are_independent(a, b, allow_shared_collective=True)
                for a in branch_a
                for b in branch_b
            ):
                continue

            region_counter += 1
            region_id = region_counter

            for a in branch_a:
                graph.nodes[a].attrs["scheduled_stream"] = 0
                graph.nodes[a].attrs["parallel_region_id"] = region_id
            for b in branch_b:
                graph.nodes[b].attrs["scheduled_stream"] = 1
                graph.nodes[b].attrs["parallel_region_id"] = region_id
            j_node.attrs["scheduled_stream"] = 0
            j_node.attrs["parallel_region_id"] = region_id
            j_node.attrs["parallel_join_streams"] = (0, 1)

            claimed_nodes.update(branch_a)
            claimed_nodes.update(branch_b)
            claimed_nodes.add(j_idx)

            colls_a = [
                (a, c)
                for a in branch_a
                if (c := _effective_collective_for_node(graph.nodes[a])) is not None
            ]
            colls_b = [
                (b, c)
                for b in branch_b
                if (c := _effective_collective_for_node(graph.nodes[b])) is not None
            ]
            used_b: set[int] = set()
            region_dual_pairs: list[tuple[int, int]] = []
            for a_idx, ca in colls_a:
                for b_idx, cb in colls_b:
                    if b_idx in used_b:
                        continue
                    if (
                        ca.kind == cb.kind
                        and ca.alg_class == cb.alg_class
                        and _collectives_share_communicator(ca, cb)
                    ):
                        graph.nodes[a_idx].attrs["collective_owner"] = (
                            "dual_collective_coalesced"
                        )
                        graph.nodes[a_idx].attrs["dual_collective_partner"] = b_idx
                        graph.nodes[b_idx].attrs["collective_owner"] = (
                            "dual_collective_coalesced"
                        )
                        graph.nodes[b_idx].attrs["dual_collective_partner"] = a_idx
                        used_b.add(b_idx)
                        region_dual_pairs.append((a_idx, b_idx))
                        all_dual_pairs.append((a_idx, b_idx))
                        break

            # Identify immediate fork source(s) (common ancestors feeding branch_a/b).
            branch_inputs = {
                inp
                for idx in (*branch_a, *branch_b)
                for inp in graph.nodes[idx].inputs
                if inp is not None
            }
            src_indices = sorted(
                c_idx
                for c_idx in common
                if any(out_nm in branch_inputs for out_nm in graph.nodes[c_idx].outputs)
                or graph.nodes[c_idx].kind == MG_OP_PARALLEL_FORK
            )
            regions.append(
                {
                    "region_id": region_id,
                    "src_indices": src_indices,
                    "branch_a": branch_a,
                    "branch_b": branch_b,
                    "join_idx": j_idx,
                    "streams": {"branch_a": 0, "branch_b": 1, "join": 0},
                    "dual_collective_pairs": region_dual_pairs,
                }
            )

        # Mark remaining standalone collectives on linear chains as single_collective.
        single_collectives: list[int] = []
        for idx, node in enumerate(graph.nodes):
            eff = _effective_collective_for_node(node)
            if eff is None:
                continue
            if "collective_owner" not in node.attrs:
                if node.kind in (MG_OP_DUAL_CROSSING_NORM, 1006) or eff.payload_count >= 2:
                    node.attrs["collective_owner"] = "dual_collective_coalesced"
                else:
                    node.attrs["collective_owner"] = "single_collective"
                    single_collectives.append(idx)
            node.attrs.setdefault("scheduled_stream", 0)

        stream_schedule = {
            idx: int(node.attrs["scheduled_stream"])
            for idx, node in enumerate(graph.nodes)
            if "scheduled_stream" in node.attrs
        }
        collective_owners = {
            idx: str(node.attrs["collective_owner"])
            for idx, node in enumerate(graph.nodes)
            if "collective_owner" in node.attrs
        }
        graph.metadata["collective_stream_plan"] = {
            "num_nodes": n_nodes,
            "regions": regions,
            "stream_schedule": stream_schedule,
            "collective_owners": collective_owners,
            "dual_collective_pairs": all_dual_pairs,
            "single_collectives": single_collectives,
        }
        graph.pass_log.append(
            f"PassCoalesceCollectivesAndScheduleStreams("
            f"regions={len(regions)}, dual_pairs={len(all_dual_pairs)}, "
            f"single_collectives={len(single_collectives)})"
        )
        return len(regions)


class PassTypeRecurrentCodecs:
    """Uniform IR typing & Theorem 2/3 analytical KL/Lyapunov certification pass.

    Applies identically to ANY compiled FX graph (minGRU filtering probes, ResNets,
    MTP drafters, Transformers):
      1. Types every `MG_OP_RECURRENT_CARRY_STEP` state pair with `RecurrentCarryCodec`
         (exact decay-aware ΣΔ telescoping, Theorem 3).
      2. Types every `MG_OP_WCODEC_LINEAR` weight buffer with its recursive `CodecExpr`
         and assigns depth-indexed Walsh-antithetic `antithetic_fwht64_basis(depth_idx)`
         across sequential Hadamard stages (killing cross-layer ρ̄ at +0.00 bpe).
      3. Emits a closed-form local-moment KL & Lyapunov stability certificate into
         `graph.metadata['recurrent_codec_certificate']` without any FP32@FP32 sweep.
    """

    def __init__(self, *, temperature: float = 0.7, max_lyapunov_shift: float = 0.015) -> None:
        self.temperature = float(temperature)
        self.max_lyapunov_shift = float(max_lyapunov_shift)

    def run(self, graph: MeshIRGraph) -> int:
        from .codec_algebra import (
            ATOM_FP4_E2M1,
            ATOM_FP8_E4M3,
            ATOM_FP32,
            ATOM_INT4,
            ATOM_INT6,
            ATOM_INT8,
            OrthoWrap,
            RecurrentCarryCodec,
            ResidualCode,
            SparseOutlierSplit,
            antithetic_fwht64_basis,
            evaluate_operator_moments,
        )

        typed_ops = 0
        carry_steps = 0
        residual_linears = 0
        had_depth = 0
        layer_moments = []

        def _expr_for_wcodec(sc: StorageCodec, depth_i: int):
            basis = antithetic_fwht64_basis(depth_i)
            if sc == StorageCodec.NVFP4:
                return ATOM_FP4_E2M1
            if sc == StorageCodec.MXFP8:
                return ATOM_FP8_E4M3
            if sc == StorageCodec.HAD_INT4:
                return OrthoWrap(basis, ATOM_INT4)
            if sc == StorageCodec.HAD_INT6:
                return OrthoWrap(basis, ATOM_INT6)
            if sc == StorageCodec.HAD_INT8:
                return OrthoWrap(basis, ATOM_INT8)
            if sc == StorageCodec.SEL2_HAD_INT4:
                return SparseOutlierSplit(2, 64, ATOM_FP32, OrthoWrap(basis, ATOM_INT4))
            if sc == StorageCodec.SEL2_HAD_INT6:
                return SparseOutlierSplit(2, 64, ATOM_FP32, OrthoWrap(basis, ATOM_INT6))
            return ATOM_FP32

        for node in graph.nodes:
            if node.kind == MG_OP_RECURRENT_CARRY_STEP:
                has_decay = len(node.inputs) > 4 and node.inputs[4] is not None
                carry_expr = RecurrentCarryCodec(
                    base=ATOM_INT8,
                    carry=ATOM_INT8,
                    decay_aware=has_decay,
                    block_size=64,
                )
                for onm in node.outputs:
                    if onm and onm in graph.values:
                        graph.values[onm].codec_expr = carry_expr
                node.attrs["codec_expr"] = carry_expr
                layer_moments.append(evaluate_operator_moments(carry_expr))
                carry_steps += 1
                typed_ops += 1
            elif node.kind in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
                from .codec_algebra import AtomId, CodecDescriptor, SparseOutlierSplit, ATOM_WIRE_BF16

                cd = CodecDescriptor.from_legacy(int(node.u[3]), int(node.attrs.get("antithetic_depth_idx", 0)))
                sc = cd.to_legacy_storage_codec()
                if cd.atom == AtomId.BF16 and cd.sparse_k == 0 and (int(node.u[6]) & 32) == 0:
                    continue
                base_e = _expr_for_wcodec(sc if sc is not None else StorageCodec.LUT4_16, had_depth)
                if sc is None and cd.sparse_k > 0:
                    base_e = SparseOutlierSplit(cd.sparse_k, 64, ATOM_WIRE_BF16, base_e)
                if node.attrs.get("residual_rank", 0) > 0:
                    ex = ResidualCode(
                        base=base_e,
                        residual=ATOM_INT8,
                        rank_r=int(node.attrs["residual_rank"]),
                        n_total=int(node.u[1]),
                        k_total=int(node.u[2]),
                        mmse_gauge=True,
                    )
                    residual_linears += 1
                else:
                    ex = base_e
                if cd.is_rotated:
                    if "antithetic_depth_idx" not in node.attrs:
                        node.attrs["antithetic_depth_idx"] = cd.walsh_row if cd.walsh_row else had_depth
                    had_depth += 1
                w_nm = node.inputs[1] if len(node.inputs) > 1 else None
                if w_nm and w_nm in graph.values:
                    graph.values[w_nm].codec_expr = ex
                node.attrs["codec_expr"] = ex
                layer_moments.append(evaluate_operator_moments(ex))
                typed_ops += 1

        depth_L = max(1, len(layer_moments))
        max_lyap = max((m.lyapunov_shift for m in layer_moments), default=0.0)
        kl_T = (
            sum(m.analytical_kl(depth_L=depth_L, temperature=self.temperature) for m in layer_moments)
            / float(depth_L)
            if layer_moments
            else 0.0
        )
        cert = {
            "typed_ops": typed_ops,
            "carry_steps": carry_steps,
            "residual_linears": residual_linears,
            "antithetic_had_layers": had_depth,
            "depth_L": depth_L,
            "temperature": self.temperature,
            "max_lyapunov_shift": round(max_lyap, 6),
            "lyapunov_stable": bool(max_lyap <= self.max_lyapunov_shift),
            "analytical_kl": round(kl_T, 6),
        }
        graph.metadata["recurrent_codec_certificate"] = cert
        graph.pass_log.append(
            f"PassTypeRecurrentCodecs(typed={typed_ops}, carry={carry_steps}, "
            f"res_lin={residual_linears}, antithetic={had_depth}, "
            f"kl_T{self.temperature:.1f}={kl_T:.5f}, lyap_ok={cert['lyapunov_stable']})"
        )
        return typed_ops


class PassHoistOrthoBasisTransforms:
    """IR-to-IR basis-transform hoisting & CSE pass (shared by AS5 Metal 4 & SM120 SASS).

    Lifts orthogonal input whitening (`X_rot = FWHT64(X)`) OUT of individual GEMV/GEMM
    kernels into a single explicit, CSE-shared `MG_OP_BLOCK_SPLIT_PACK` IR node per
    unique `(x_name, M, K)`. Multiple consumers sharing `X` (e.g. Q/K/V, Gate/Up,
    minGRU `proj_z`/`proj_h`) reuse ONE rotated activation buffer in the unified page
    table (`0 B` hidden kernel scratch), and every downstream matmul kernel runs pure
    coalesced load + MMA/FMA with `skip_fwd_fwht = 1`.
    """

    _FAST_HAD_CODECS = (
        StorageCodec.HAD_INT4,
        StorageCodec.SEL2_HAD_INT4,
        StorageCodec.HAD_INT6,
        StorageCodec.SEL2_HAD_INT6,
        StorageCodec.HAD_INT8,
        StorageCodec.LUT4_16,
    )

    def __init__(self, *, node_arch: str | NodeArch | None = None) -> None:
        self.node_arch = node_arch

    def run(self, graph: MeshIRGraph) -> int:
        from .codec_algebra import ScaleFmt, antithetic_fwht64_basis

        arch = _resolve_node_arch_for_schedule(self.node_arch or graph.metadata.get("node_arch"))
        cu_sram = int(arch.primary_cu.usable_sram_bytes)
        fwht_q = max(1, int(arch.fwht_quantum))

        # Pre-scan standalone RMSNorm producers so PER_ROW_FP32 MPP_I8 ops still hoist when fusable into RMSNorm+FWHT64,
        # while unfusable single-consumer PER_ROW_FP32 ops let mg_wcodec_rot_quant_x_i8 fuse FWHT64+INT8 in 1 pass!
        rms_outputs: set[str] = {
            nd.outputs[0]
            for nd in graph.nodes
            if nd.kind == MG_OP_RMS_NORM
            and nd.mg_dtype == MG_DTYPE_BF16
            and (len(nd.inputs) < 2 or nd.inputs[1] is None)
            and nd.outputs
            and nd.outputs[0] is not None
        }
        # Track the latest rotated transient for (x_name, M, K, walsh_row); invalidate if x_name is overwritten!
        rot_cache: dict[tuple[str, int, int, int], str] = {}
        new_nodes: list[IRNode] = []
        hoisted = 0
        reused = 0

        for idx, node in enumerate(graph.nodes):
            if node.kind in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
                from .codec_algebra import AtomId, CodecDescriptor

                M, N, K = int(node.u[0]), int(node.u[1]), int(node.u[2])
                cd = CodecDescriptor.from_legacy(int(node.u[3]), int(node.attrs.get("antithetic_depth_idx", 0)))
                u6 = int(node.u[6])
                skip_fwht = (u6 & 1) != 0
                x_is_f16 = (u6 & 2) != 0
                x_is_f32 = (u6 & 16) != 0
                act_mode = (u6 >> 2) & 3
                has_i8_x = (act_mode == 0 and len(node.inputs) > 5 and node.inputs[5] is not None)
                x_nm = node.inputs[0] if node.inputs else None
                x_val = graph.values.get(x_nm) if x_nm else None
                skip_hoist_for_i8_fuse = (
                    cd.scale_fmt == ScaleFmt.PER_ROW_FP32
                    and cd.sparse_k == 0
                    and M >= 32
                    and x_nm not in rms_outputs
                )
                if (
                    cd.is_rotated
                    and not skip_hoist_for_i8_fuse
                    and int(cd.atom) <= int(AtomId.INT4_ASYM_ZP)
                    and not skip_fwht
                    and not x_is_f16
                    and not x_is_f32
                    and not has_i8_x
                    and (K % 64) == 0
                    and x_nm is not None
                    and x_val is not None
                    and x_val.mg_dtype == MG_DTYPE_BF16
                ):
                    walsh_row = (cd.walsh_row or int(node.attrs.get("antithetic_depth_idx", 0))) & 63
                    basis = antithetic_fwht64_basis(walsh_row) if walsh_row > 0 else RAD_FWHT64_BASIS
                    key = (x_nm, M, K, walsh_row)
                    rot_nm = rot_cache.get(key)
                    if rot_nm is None:
                        rot_nm = f"{x_nm}__fwht64_w{walsh_row}_{idx}"
                        graph.values[rot_nm] = IRValue(
                            name=rot_nm,
                            shape=(M, K),
                            mg_dtype=MG_DTYPE_BF16,
                            nbytes=M * K * 2,
                            buf_kind=MG_BUF_TRANSIENT,
                            domain=DataDomain.RESIDUAL_ACT,
                            storage_codec=StorageCodec.BF16,
                            in_hadamard_basis=True,
                            basis=basis,
                        )
                        new_nodes.append(
                            IRNode(
                                kind=MG_OP_BLOCK_SPLIT_PACK,
                                mg_dtype=MG_DTYPE_BF16,
                                inputs=[x_nm, None],
                                outputs=[rot_nm, None, None],
                                u=[M, K, K, 0, 0, int(StorageCodec.HAD_INT4), 0, walsh_row << 16],
                                f=[0.0, 0.0, 0.0, 0.0],
                                attrs={
                                    "hoisted_fwht64": True,
                                    "antithetic_depth_idx": walsh_row,
                                    "ortho_basis": basis,
                                },
                            )
                        )
                        rot_cache[key] = rot_nm
                        hoisted += 1
                    else:
                        reused += 1
                    node.inputs[0] = rot_nm
                    node.u[6] = u6 | 1  # skip_fwd_fwht = 1 (pure matmul!)
                    node.attrs["hoisted_fwht64_input"] = rot_nm

            new_nodes.append(node)
            # Invalidate cache entries if any output mutates an existing activation buffer
            for onm in node.outputs:
                if onm is not None:
                    dead = [k for k in rot_cache if k[0] == onm]
                    for k in dead:
                        del rot_cache[k]

        # Fuse standalone MG_OP_RMS_NORM -> sole-consumer hoisted FWHT64 into 1-pass mg_rmsnorm_fwht64_bf16!
        # Eliminates the MG_OP_BLOCK_SPLIT_PACK launch, intermediate DRAM pass, and wave barrier.
        use_counts: dict[str, int] = {}
        producers: dict[str, int] = {}
        aliased: set[str] = {v.alias_of for v in graph.values.values() if v.alias_of is not None}
        persistent: set[str] = {nm for nm, v in graph.values.items() if v.is_persistent}
        for ni, nd in enumerate(new_nodes):
            for inp in nd.inputs:
                if inp is not None:
                    use_counts[inp] = use_counts.get(inp, 0) + 1
            for outp in nd.outputs:
                if outp is not None:
                    producers[outp] = ni
        dead_packs: set[int] = set()
        fused_rms = 0
        for pi, pnd in enumerate(new_nodes):
            if pnd.kind != MG_OP_BLOCK_SPLIT_PACK or not pnd.attrs.get("hoisted_fwht64"):
                continue
            x_nm = pnd.inputs[0] if pnd.inputs else None
            rot_nm = pnd.outputs[0] if pnd.outputs else None
            if (
                x_nm is None
                or rot_nm is None
                or x_nm in persistent
                or x_nm in aliased
                or use_counts.get(x_nm, 0) != 1
            ):
                continue
            ri = producers.get(x_nm)
            if ri is None or ri >= pi:
                continue
            rnd = new_nodes[ri]
            if (
                rnd.kind == MG_OP_RMS_NORM
                and rnd.mg_dtype == MG_DTYPE_BF16
                and (len(rnd.inputs) < 2 or rnd.inputs[1] is None)
                and (len(rnd.outputs) < 2 or rnd.outputs[1] is None)
                and rnd.outputs[0] == x_nm
                and (int(rnd.u[1]) % 64) == 0
                and int(rnd.u[3]) == 0
            ):
                wrow = int(pnd.attrs.get("antithetic_depth_idx", 0)) & 63
                rnd.u[3] = 1 | (wrow << 8)
                rnd.outputs[0] = rot_nm
                rnd.attrs["fused_fwht64"] = wrow
                dead_packs.add(pi)
                fused_rms += 1
        if dead_packs:
            new_nodes = [nd for ni, nd in enumerate(new_nodes) if ni not in dead_packs]

        # CSE-hoist shared (X_i8, SX) per-row activation quantization for PER_ROW_FP32 MPP_I8 consumers (M >= 32)!
        # Eliminates redundant per-op quantization AND eliminates g->wcodec_scratch wave serialization across
        # concurrent Q/K/V, Gate/Up, and MoE expert projections.
        i8_cache: dict[tuple[str, int, int, int, int], tuple[str, str]] = {}
        final_nodes: list[IRNode] = []
        hoisted_i8 = 0
        reused_i8 = 0
        for idx2, nd in enumerate(new_nodes):
            if nd.kind in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
                from .codec_algebra import AtomId, CodecDescriptor

                M, N, K = int(nd.u[0]), int(nd.u[1]), int(nd.u[2])
                cd = CodecDescriptor.from_legacy(int(nd.u[3]), int(nd.attrs.get("antithetic_depth_idx", 0)))
                u6 = int(nd.u[6])
                skip_fwht = (u6 & 1) != 0
                x_is_f16 = (u6 & 2) != 0
                x_is_f32 = (u6 & 16) != 0
                act_mode = (u6 >> 2) & 3
                has_i8_x = (act_mode == 0 and len(nd.inputs) > 5 and nd.inputs[5] is not None)
                x_nm = nd.inputs[0] if nd.inputs else None
                x_val = graph.values.get(x_nm) if x_nm else None
                if (
                    cd.scale_fmt == ScaleFmt.PER_ROW_FP32
                    and cd.sparse_k == 0
                    and cd.atom in (AtomId.INT4_SYM, AtomId.INT6_SYM, AtomId.INT8_SYM)
                    and act_mode == 0
                    and not x_is_f16
                    and not x_is_f32
                    and not has_i8_x
                    and M >= 32
                    and (K % 64) == 0
                    and x_nm is not None
                    and x_val is not None
                    and x_val.mg_dtype == MG_DTYPE_BF16
                ):
                    do_rot = 1 if (cd.is_rotated and not skip_fwht) else 0
                    wrow = ((cd.walsh_row or int(nd.attrs.get("antithetic_depth_idx", 0))) & 63) if do_rot else 0
                    ikey = (x_nm, M, K, wrow, do_rot)
                    pair = i8_cache.get(ikey)
                    if pair is None:
                        xi8_nm = f"{x_nm}__i8q_w{wrow}_r{do_rot}_{idx2}"
                        sx_nm = f"{x_nm}__i8sx_w{wrow}_r{do_rot}_{idx2}"
                        graph.values[xi8_nm] = IRValue(
                            name=xi8_nm,
                            shape=(M, K),
                            mg_dtype=MG_DTYPE_U32,
                            nbytes=max(256, (M * K + 255) & ~255),
                            buf_kind=MG_BUF_TRANSIENT,
                            domain=DataDomain.RESIDUAL_ACT,
                            storage_codec=StorageCodec.HAD_INT8,
                        )
                        graph.values[sx_nm] = IRValue(
                            name=sx_nm,
                            shape=(M,),
                            mg_dtype=MG_DTYPE_F32,
                            nbytes=max(256, (M * 4 + 255) & ~255),
                            buf_kind=MG_BUF_TRANSIENT,
                            domain=DataDomain.RESIDUAL_ACT,
                            storage_codec=StorageCodec.BF16,
                        )
                        final_nodes.append(
                            IRNode(
                                kind=MG_OP_BLOCK_SPLIT_PACK,
                                mg_dtype=MG_DTYPE_BF16,
                                inputs=[x_nm, None],
                                outputs=[xi8_nm, sx_nm, None],
                                u=[M, K, K, 0, 0, int(StorageCodec.HAD_INT8), 0, 2 | (4 if do_rot else 0) | (wrow << 16)],
                                f=[0.0, 0.0, 0.0, 0.0],
                                attrs={"hoisted_i8_quant": True, "do_rot": do_rot, "antithetic_depth_idx": wrow},
                            )
                        )
                        pair = (xi8_nm, sx_nm)
                        i8_cache[ikey] = pair
                        hoisted_i8 += 1
                    else:
                        reused_i8 += 1
                    while len(nd.inputs) < 6:
                        nd.inputs.append(None)
                    nd.inputs[0] = pair[0]
                    nd.inputs[5] = pair[1]
                    nd.u[6] = u6 | 1  # already rotated/quantized
                    nd.attrs["hoisted_i8_input"] = pair[0]
            final_nodes.append(nd)
            for onm in nd.outputs:
                if onm is not None:
                    dead_i = [k for k in i8_cache if k[0] == onm]
                    for k in dead_i:
                        del i8_cache[k]

        # Fuse MG_OP_RMS_NORM (fused_fwht64, u[3] & 1) -> sole-consumer hoisted_i8_quant
        # (do_rot == 0) into ONE 1-pass op (u[3] |= 2, outputs=[X_i8, SX])!
        use_c2: dict[str, int] = {}
        prod2: dict[str, int] = {}
        for ni2, nd2 in enumerate(final_nodes):
            for inp in nd2.inputs:
                if inp is not None:
                    use_c2[inp] = use_c2.get(inp, 0) + 1
            for outp in nd2.outputs:
                if outp is not None:
                    prod2[outp] = ni2
        dead_q: set[int] = set()
        fused_rms_qi8 = 0
        for qi, qnd in enumerate(final_nodes):
            if qnd.kind != MG_OP_BLOCK_SPLIT_PACK or not qnd.attrs.get("hoisted_i8_quant"):
                continue
            if int(qnd.attrs.get("do_rot", 1)) != 0:
                continue
            rot_nm = qnd.inputs[0] if qnd.inputs else None
            xi8_nm = qnd.outputs[0] if qnd.outputs else None
            sx_nm = qnd.outputs[1] if len(qnd.outputs) > 1 else None
            if (
                rot_nm is None
                or xi8_nm is None
                or sx_nm is None
                or rot_nm in persistent
                or rot_nm in aliased
                or use_c2.get(rot_nm, 0) != 1
            ):
                continue
            ri2 = prod2.get(rot_nm)
            if ri2 is None or ri2 >= qi:
                continue
            rnd2 = final_nodes[ri2]
            if (
                rnd2.kind == MG_OP_RMS_NORM
                and rnd2.mg_dtype == MG_DTYPE_BF16
                and (int(rnd2.u[3]) & 3) == 1
                and len(rnd2.inputs) >= 3
                and rnd2.inputs[2] is not None
                and (len(rnd2.inputs) < 2 or rnd2.inputs[1] is None)
                and (int(rnd2.u[1]) % (8 * fwht_q)) == 0
                and int(rnd2.u[1]) * 4 <= cu_sram
            ):
                rnd2.u[3] = int(rnd2.u[3]) | 2
                while len(rnd2.outputs) < 2:
                    rnd2.outputs.append(None)
                rnd2.outputs[0] = xi8_nm
                rnd2.outputs[1] = sx_nm
                rnd2.attrs["fused_fwht64_qi8"] = True
                dead_q.add(qi)
                fused_rms_qi8 += 1
        if dead_q:
            final_nodes = [nd for ni, nd in enumerate(final_nodes) if ni not in dead_q]

        # Fuse MG_OP_ELEMENTWISE(SILU) -> MG_OP_ELEMENTWISE(MUL) -> sole-consumer
        # hoisted_i8_quant into ONE 1-pass SwiGLU + [FWHT64] + INT8 quantize op (u[7] |= 8)!
        use_c3: dict[str, int] = {}
        prod3: dict[str, int] = {}
        for ni3, nd3 in enumerate(final_nodes):
            for inp in nd3.inputs:
                if inp is not None:
                    use_c3[inp] = use_c3.get(inp, 0) + 1
            for outp in nd3.outputs:
                if outp is not None:
                    prod3[outp] = ni3
        dead_sw: set[int] = set()
        fused_swiglu_qi8 = 0
        for qi, qnd in enumerate(final_nodes):
            if qnd.kind != MG_OP_BLOCK_SPLIT_PACK or not qnd.attrs.get("hoisted_i8_quant"):
                continue
            K_q = int(qnd.u[1])
            if (K_q % fwht_q) != 0 or K_q * 2 > cu_sram:
                continue
            act_nm = qnd.inputs[0] if qnd.inputs else None
            if act_nm is None or act_nm in persistent or act_nm in aliased or use_c3.get(act_nm, 0) != 1:
                continue
            mi = prod3.get(act_nm)
            if mi is None or mi >= qi or mi in dead_sw:
                continue
            mnd = final_nodes[mi]
            if (
                mnd.kind != MG_OP_ELEMENTWISE
                or int(mnd.u[1]) != MG_EW_MUL
                or mnd.mg_dtype != MG_DTYPE_BF16
                or len(mnd.inputs) < 2
                or mnd.inputs[0] is None
                or mnd.inputs[1] is None
            ):
                continue
            # Match either silu(gate) * up or up * silu(gate)
            si = None
            gate_nm = None
            up_nm = None
            for cand_idx, other_idx in ((0, 1), (1, 0)):
                cnm = mnd.inputs[cand_idx]
                if cnm in persistent or cnm in aliased or use_c3.get(cnm, 0) != 1:
                    continue
                ci = prod3.get(cnm)
                if ci is not None and ci < mi and ci not in dead_sw:
                    cnd = final_nodes[ci]
                    if (
                        cnd.kind == MG_OP_ELEMENTWISE
                        and int(cnd.u[1]) == MG_EW_SILU
                        and cnd.mg_dtype == MG_DTYPE_BF16
                        and cnd.inputs
                        and cnd.inputs[0] is not None
                    ):
                        si = ci
                        gate_nm = cnd.inputs[0]
                        up_nm = mnd.inputs[other_idx]
                        break
            if si is None or gate_nm is None or up_nm is None:
                continue
            qnd.inputs[0] = gate_nm
            while len(qnd.inputs) < 2:
                qnd.inputs.append(None)
            qnd.inputs[1] = up_nm
            qnd.u[7] = int(qnd.u[7]) | 8
            qnd.attrs["fused_swiglu_qi8"] = True
            dead_sw.add(si)
            dead_sw.add(mi)
            fused_swiglu_qi8 += 1
        if dead_sw:
            final_nodes = [nd for ni, nd in enumerate(final_nodes) if ni not in dead_sw]

        graph.nodes = final_nodes
        graph.pass_log.append(
            f"PassHoistOrthoBasisTransforms(hoisted={hoisted}, cse_reused={reused}, fused_rmsnorm={fused_rms}, i8_hoisted={hoisted_i8}, i8_reused={reused_i8}, fused_rmsnorm_qi8={fused_rms_qi8}, fused_swiglu_qi8={fused_swiglu_qi8})"
        )
        return hoisted + hoisted_i8 + fused_rms_qi8 + fused_swiglu_qi8


class PassFuseWcodecResidualAdd:
    """Fuses `y = WCODEC_LINEAR(...)` + `z = EW_ADD(res, y)` into in-place `accum_out = 1`.

    Eliminates the residual elementwise-add dispatch, DRAM round-trip, and wave barrier
    whenever `res` is a non-aliased transient with no reads or writes after `y_op` except
    the `add_op` itself, and `z` is not an external graph output name.
    """

    def run(self, graph: MeshIRGraph) -> int:
        nodes = graph.nodes
        persistent: set[str] = {nm for nm, v in graph.values.items() if v.is_persistent}
        aliased: set[str] = {v.alias_of for v in graph.values.values() if v.alias_of is not None}

        # Map each value to list of reader node indices and latest producer index.
        val_uses: dict[str, list[int]] = {}
        val_prod: dict[str, int] = {}
        for i, nd in enumerate(nodes):
            for inp in nd.inputs:
                if inp is not None:
                    val_uses.setdefault(inp, []).append(i)
            for outp in nd.outputs:
                if outp is not None:
                    val_prod[outp] = i

        dead_adds: set[int] = set()
        replace_map: dict[str, str] = {}
        fused = 0

        for ai, add_n in enumerate(nodes):
            if (
                add_n.kind != MG_OP_ELEMENTWISE
                or len(add_n.u) <= 1
                or int(add_n.u[1]) != MG_EW_ADD
                or add_n.mg_dtype != MG_DTYPE_BF16
                or len(add_n.inputs) < 2
                or not add_n.outputs
                or add_n.outputs[0] is None
            ):
                continue
            a_nm, b_nm = add_n.inputs[0], add_n.inputs[1]
            z_nm = add_n.outputs[0]
            if a_nm is None or b_nm is None or a_nm == b_nm or z_nm in persistent or z_nm in aliased:
                continue
            a_nm = replace_map.get(a_nm, a_nm)
            b_nm = replace_map.get(b_nm, b_nm)

            # Pick which operand is the single-user WCODEC_LINEAR output `y` and which is residual `res`.
            chosen = None
            for y_cand, r_cand in ((b_nm, a_nm), (a_nm, b_nm)):
                yi = val_prod.get(y_cand)
                if yi is None or yi >= ai:
                    continue
                ynd = nodes[yi]
                if (
                    ynd.kind != MG_OP_WCODEC_LINEAR
                    or ynd.mg_dtype != MG_DTYPE_BF16
                    or int(ynd.u[5]) != 0
                    or ((int(ynd.u[6]) >> 2) & 3) != 0
                    or float(ynd.f[0]) != 0.0
                ):
                    continue
                if y_cand in persistent or y_cand in aliased or val_uses.get(y_cand) != [ai]:
                    continue
                rv = graph.values.get(r_cand)
                yv = graph.values.get(y_cand)
                if (
                    rv is None
                    or yv is None
                    or rv.is_persistent
                    or rv.mg_dtype != MG_DTYPE_BF16
                    or rv.shape != yv.shape
                    or rv.alias_of is not None
                    or r_cand in persistent
                    or r_cand in aliased
                ):
                    continue
                # Ensure `res` is produced strictly before `y_op`, and has NO reads/writes in [yi, +inf) except `ai`.
                ri = val_prod.get(r_cand)
                if ri is None or ri >= yi:
                    continue
                r_uses_after = [u for u in val_uses.get(r_cand, ()) if u >= yi]
                if r_uses_after != [ai]:
                    continue
                # Also ensure `y_op` does not read `r_cand` itself (would alias input & accum output!).
                if r_cand in ynd.inputs:
                    continue
                chosen = (yi, ynd, y_cand, r_cand)
                break

            if chosen is None:
                continue
            yi, ynd, y_cand, r_cand = chosen
            ynd.outputs[0] = r_cand
            ynd.u[5] = 1  # accum_out = 1 (in-place accumulate into residual!)
            ynd.attrs["fused_residual_add"] = z_nm
            dead_adds.add(ai)
            replace_map[z_nm] = r_cand
            # Propagate z_nm uses to r_cand for subsequent nodes and update val_uses/val_prod!
            z_uses = val_uses.get(z_nm, [])
            for ui in z_uses:
                und = nodes[ui]
                und.inputs = [r_cand if x == z_nm else x for x in und.inputs]
            val_uses[r_cand] = [u for u in val_uses.get(r_cand, ()) if u != ai] + list(z_uses)
            val_prod[r_cand] = yi
            fused += 1

        if dead_adds:
            graph.nodes = [nd for i, nd in enumerate(nodes) if i not in dead_adds]
        graph.pass_log.append(f"PassFuseWcodecResidualAdd(fused={fused})")
        return fused


class PassRewriteRecurrentCarry:
    """Automatic O(sqrt(L)) Decay-ΣΔ rewrite pass over ordinary MeshIR graphs.

    Uniformly recognizes standard residual & gated recurrences without requiring
    manual ``torch.ops.mesh.recurrent_carry_step`` calls:
      1. Gated recurrence (minGRU / diagonal SSM):
           ``a = MG_EW_RSUB_CONST(z, 1.0)`` -> ``p = MG_EW_MUL(a, h_cur)`` -> ``h_next = MG_EW_ADD(p, u)``
         Fuses all 3 ops into ONE ``MG_OP_RECURRENT_CARRY_STEP`` with
         ``one_minus_decay=1`` (exact ``1 - z`` in FP32 registers) and threads a
         ``bf16×i8_blk64`` (3.03 B/elem) error-feedback carry state!
      2. Explicit or chained residual addition (Pre-Norm ResNet / Transformer):
           ``h_next = MG_EW_ADD(h_cur, u)`` on nodes marked ``rewrite_recurrent_carry=True``
           (or when ``enable_auto_residual_chains=True`` on chains of depth >= 2).
    """

    def __init__(self, *, enable_auto_residual_chains: bool = False) -> None:
        self.enable_auto_residual_chains = bool(enable_auto_residual_chains)

    def run(self, graph: MeshIRGraph) -> int:
        rewrites = 0
        gated_fused = 0
        residual_fused = 0

        # Track (carry_i8, carry_scale) attached to each logical hidden state tensor.
        carry_map: dict[str, tuple[str, str]] = {}
        prod_by_name: dict[str, int] = {}
        for idx, n in enumerate(graph.nodes):
            if n.outputs and n.outputs[0] is not None:
                prod_by_name[n.outputs[0]] = idx

        use_counts: dict[str, int] = {}
        for n in graph.nodes:
            for inp in n.inputs:
                if inp is not None:
                    use_counts[inp] = use_counts.get(inp, 0) + 1

        # Detect residual ADD chains if auto-chaining is enabled.
        add_chain_nodes: set[int] = set()
        if self.enable_auto_residual_chains:
            add_depth: dict[str, int] = {}
            add_sources: dict[str, list[int]] = {}
            for idx, n in enumerate(graph.nodes):
                if n.kind == MG_OP_ELEMENTWISE and int(n.u[1]) == MG_EW_ADD and len(n.inputs) >= 2 and n.outputs and n.outputs[0]:
                    a, b = n.inputs[0], n.inputs[1]
                    d_a = add_depth.get(a, 0) if a else 0
                    d_b = add_depth.get(b, 0) if b else 0
                    d = max(d_a, d_b) + 1
                    out = n.outputs[0]
                    add_depth[out] = d
                    prev = add_sources.get(a if d_a >= d_b else b, [])
                    add_sources[out] = [*prev, idx]
                    if d >= 2:
                        add_chain_nodes.update(add_sources[out])

        dead: set[int] = set()
        replacements: dict[int, IRNode] = {}

        def _alloc_carry_pair(tag: str, shape: tuple[int, ...], m_rows: int, d_dim: int) -> tuple[str, str]:
            ci8 = f"{tag}__sd_i8"
            csc = f"{tag}__sd_sc"
            n_blks = max(1, (d_dim + 63) // 64)
            graph.values[ci8] = IRValue(
                name=ci8,
                shape=shape,
                mg_dtype=MG_DTYPE_U32,
                nbytes=m_rows * d_dim,
                buf_kind=MG_BUF_TRANSIENT,
                domain=DataDomain.RESIDUAL_ACT,
                storage_codec=StorageCodec.HAD_INT8,
            )
            graph.values[csc] = IRValue(
                name=csc,
                shape=(*shape[:-1], n_blks),
                mg_dtype=MG_DTYPE_F16,
                nbytes=m_rows * n_blks * 2,
                buf_kind=MG_BUF_TRANSIENT,
                domain=DataDomain.RESIDUAL_ACT,
                storage_codec=StorageCodec.BF16,
            )
            return (ci8, csc)

        for idx, node in enumerate(graph.nodes):
            if idx in dead or node.kind != MG_OP_ELEMENTWISE or int(node.u[1]) != MG_EW_ADD:
                continue
            if len(node.inputs) < 2 or not node.outputs or node.outputs[0] is None:
                continue
            out_nm = node.outputs[0]
            out_val = graph.values.get(out_nm)
            if out_val is None or out_val.mg_dtype != MG_DTYPE_BF16 or not out_val.shape:
                continue
            n_elems = int(node.u[0])
            d_dim = int(out_val.shape[-1])
            if n_elems <= 0 or d_dim <= 0 or (d_dim % 64) != 0 or (n_elems % d_dim) != 0:
                continue
            m_rows = n_elems // d_dim

            # Pattern 1: Gated recurrence ADD(MUL(RSUB_CONST(z, 1.0), h_cur), u)
            matched_gated = False
            for p_pos, u_pos in ((0, 1), (1, 0)):
                p_nm = node.inputs[p_pos]
                u_nm = node.inputs[u_pos]
                if p_nm is None or u_nm is None or p_nm not in prod_by_name:
                    continue
                p_idx = prod_by_name[p_nm]
                p_node = graph.nodes[p_idx]
                if (
                    p_node.kind == MG_OP_ELEMENTWISE
                    and int(p_node.u[1]) == MG_EW_MUL
                    and len(p_node.inputs) >= 2
                    and use_counts.get(p_nm, 0) == 1
                ):
                    for a_pos, h_pos in ((0, 1), (1, 0)):
                        a_nm = p_node.inputs[a_pos]
                        h_nm = p_node.inputs[h_pos]
                        if a_nm is None or h_nm is None or a_nm not in prod_by_name:
                            continue
                        a_idx = prod_by_name[a_nm]
                        a_node = graph.nodes[a_idx]
                        if (
                            a_node.kind == MG_OP_ELEMENTWISE
                            and int(a_node.u[1]) == MG_EW_RSUB_CONST
                            and abs(float(a_node.f[0]) - 1.0) < 1e-5
                            and a_node.inputs
                            and a_node.inputs[0] is not None
                        ):
                            z_nm = a_node.inputs[0]
                            in_ci8, in_csc = carry_map.get(h_nm, (None, None))
                            out_ci8, out_csc = _alloc_carry_pair(out_nm, out_val.shape, m_rows, d_dim)
                            carry_map[out_nm] = (out_ci8, out_csc)
                            replacements[idx] = IRNode(
                                kind=MG_OP_RECURRENT_CARRY_STEP,
                                mg_dtype=MG_DTYPE_BF16,
                                inputs=[h_nm, in_ci8, in_csc, u_nm, z_nm],
                                outputs=[out_nm, out_ci8, out_csc],
                                u=[m_rows, d_dim, 4, 0, 0, 0, 0, 0],  # u[2]=4 -> one_minus_decay (has_decay/init_zero from in[])
                                f=[0.0, 0.0, 0.0, 0.0],
                                attrs={
                                    "auto_rewritten_carry": True,
                                    "carry_pattern": "gated_one_minus_z",
                                },
                            )
                            dead.add(p_idx)
                            if use_counts.get(a_nm, 0) == 1:
                                dead.add(a_idx)
                            gated_fused += 1
                            rewrites += 1
                            matched_gated = True
                            break
                if matched_gated:
                    break

            if matched_gated:
                continue

            # Pattern 2: Residual stream addition h_next = h_cur + u
            if bool(node.attrs.get("rewrite_recurrent_carry", False)) or (idx in add_chain_nodes):
                h_nm, u_nm = node.inputs[0], node.inputs[1]
                if h_nm is None or u_nm is None:
                    continue
                if u_nm in carry_map and h_nm not in carry_map:
                    h_nm, u_nm = u_nm, h_nm
                in_ci8, in_csc = carry_map.get(h_nm, (None, None))
                out_ci8, out_csc = _alloc_carry_pair(out_nm, out_val.shape, m_rows, d_dim)
                carry_map[out_nm] = (out_ci8, out_csc)
                replacements[idx] = IRNode(
                    kind=MG_OP_RECURRENT_CARRY_STEP,
                    mg_dtype=MG_DTYPE_BF16,
                    inputs=[h_nm, in_ci8, in_csc, u_nm, None],
                    outputs=[out_nm, out_ci8, out_csc],
                    u=[m_rows, d_dim, 0, 0, 0, 0, 0, 0],
                    f=[0.0, 0.0, 0.0, 0.0],
                    attrs={
                        "auto_rewritten_carry": True,
                        "carry_pattern": "residual_sum",
                    },
                )
                residual_fused += 1
                rewrites += 1

        if rewrites > 0:
            new_nodes: list[IRNode] = []
            for idx, n in enumerate(graph.nodes):
                if idx in dead:
                    continue
                new_nodes.append(replacements.get(idx, n))
            graph.nodes = new_nodes

        graph.pass_log.append(
            f"PassRewriteRecurrentCarry(rewrites={rewrites}, gated={gated_fused}, residual={residual_fused})"
        )
        return rewrites


class PassLowerCodecExpr:
    """Recursive IR lowering pass for arbitrary composed ``CodecExpr`` trees.

    Lowers any ``MG_OP_LINEAR`` or ``MG_OP_WCODEC_LINEAR`` node carrying an
    explicit ``attrs['codec_expr']`` (``DiagonalGauge``, ``OrthoWrap``,
    ``SparseOutlierSplit``, ``BlockSplitSum`` with arbitrary S strata,
    ``ResidualCode`` low-rank or 2-term, ``SubspaceSplitSum``) uniformly into
    ``MeshIR`` ops shared by AS5 Metal 4 and SM120 CUDA SASS.
    """

    def run(self, graph: MeshIRGraph) -> int:
        from .codec_algebra import (
            BlockSplitSum,
            DiagonalGauge,
            ResidualCode,
            SubspaceSplitSum,
            lower_atom_to_storage_codec,
            recover_walsh_row64,
            unwrap_codec_transforms,
        )

        rewrites = 0
        new_nodes: list[IRNode] = []

        # Map output buffer -> index in new_nodes to fold DiagonalGauge into preceding RMSNorm.
        norm_by_out: dict[str, int] = {}

        def _unwrap_gauge_and_ortho(expr, x_nm: str, node: IRNode, idx: int) -> tuple[Any, str, int, OrthoBasis]:
            walsh_row = int(node.attrs.get("antithetic_depth_idx", 0)) & 63
            basis = RAD_FWHT64_BASIS
            unwrapped = unwrap_codec_transforms(expr)
            for wrapper in unwrapped.outer_to_inner:
                if isinstance(wrapper, DiagonalGauge):
                    if wrapper.folded_into_norm and x_nm in norm_by_out:
                        new_nodes[norm_by_out[x_nm]].attrs["diagonal_gauge_folded"] = True
                    elif not wrapper.folded_into_norm and node.attrs.get("gauge_scale_buf"):
                        sc_out = f"{x_nm}__dg_{idx}"
                        xv = graph.values.get(x_nm)
                        graph.values[sc_out] = IRValue(
                            name=sc_out,
                            shape=xv.shape if xv else (int(node.u[0]), int(node.u[2])),
                            mg_dtype=xv.mg_dtype if xv else MG_DTYPE_BF16,
                            nbytes=xv.nbytes if xv else int(node.u[0]) * int(node.u[2]) * 2,
                            buf_kind=MG_BUF_TRANSIENT,
                            domain=DataDomain.RESIDUAL_ACT,
                        )
                        new_nodes.append(
                            IRNode(
                                kind=MG_OP_ELEMENTWISE,
                                mg_dtype=MG_DTYPE_BF16,
                                inputs=[x_nm, node.attrs["gauge_scale_buf"]],
                                outputs=[sc_out],
                                u=[int(node.u[0]) * int(node.u[2]), MG_EW_MUL, 0, 0, 0, 0, 0, 0],
                                attrs={"diagonal_gauge_unfolded": True},
                            )
                        )
                        x_nm = sc_out
                else:
                    basis = wrapper.basis
                    if basis.kind == OrthoKind.RADEMACHER_FWHT:
                        xor_mask = basis.rad_sign_mask ^ RAD_FWHT64_BASIS.rad_sign_mask
                        d_rec = recover_walsh_row64(xor_mask)
                        if d_rec is not None:
                            walsh_row = d_rec
            return unwrapped.core, x_nm, walsh_row, basis

        for idx, node in enumerate(graph.nodes):
            if node.kind == MG_OP_RMS_NORM and node.outputs and node.outputs[0]:
                norm_by_out[node.outputs[0]] = len(new_nodes)
                new_nodes.append(node)
                continue

            expr = node.attrs.get("codec_expr")
            if (
                expr is None
                or node.kind not in (MG_OP_LINEAR, MG_OP_WCODEC_LINEAR)
                or not bool(node.attrs.get("lower_codec_expr", False))
            ):
                new_nodes.append(node)
                continue

            M, N, K = int(node.u[0]), int(node.u[1]), int(node.u[2])
            x_nm = node.inputs[0]
            out_nm = node.outputs[0]
            if x_nm is None or out_nm is None:
                new_nodes.append(node)
                continue

            core, eff_x, walsh_row, basis = _unwrap_gauge_and_ortho(expr, x_nm, node, idx)
            softcap = float(node.f[0])
            scale = float(node.f[1])

            if isinstance(core, BlockSplitSum):
                active = [s for s in core.strata if s.width > 0]
                stratum_bufs: dict[str, tuple[str | None, str | None, str | None]] = node.attrs.get(
                    "stratum_weight_bufs", {}
                )
                perm_buf = node.attrs.get("perm_buf")
                # Emit one MG_OP_BLOCK_SPLIT_PACK covering arbitrary S strata (packed in batches of 3).
                tier_nodes: list[IRNode] = []
                for s_i, st in enumerate(active):
                    st_core, _, st_walsh, st_basis = _unwrap_gauge_and_ortho(st.codec, eff_x, node, idx)
                    sc_resolved = lower_atom_to_storage_codec(st_core)
                    sc = sc_resolved if sc_resolved is not None else StorageCodec.STREAM_LUT_I8
                    act_s = f"{eff_x}__cs_{idx}_{s_i}"
                    st_dtype = MG_DTYPE_F32 if sc == StorageCodec.BF16 and getattr(st_core, "kind", None) == "fp32" else MG_DTYPE_BF16
                    graph.values[act_s] = IRValue(
                        name=act_s,
                        shape=(M, st.width),
                        mg_dtype=st_dtype,
                        nbytes=M * st.width * (4 if st_dtype == MG_DTYPE_F32 else 2),
                        buf_kind=MG_BUF_TRANSIENT,
                        domain=DataDomain.RESIDUAL_ACT,
                        storage_codec=sc,
                        in_hadamard_basis=(sc in HADAMARD_CODECS),
                        basis=st_basis if sc in HADAMARD_CODECS else IDENTITY_BASIS,
                    )
                    new_nodes.append(
                        IRNode(
                            kind=MG_OP_BLOCK_SPLIT_PACK,
                            mg_dtype=st_dtype,
                            inputs=[eff_x, perm_buf],
                            outputs=[act_s, None, None],
                            u=[M, K, st.width, 0, 0, int(sc), 0, (st_walsh << 16) | (0x100 if st_dtype == MG_DTYPE_F32 else 0)],
                            attrs={
                                "stratum_name": st.name,
                                "antithetic_depth_idx": st_walsh,
                                "from_codec_expr": True,
                            },
                        )
                    )
                    wb, sb, mb = stratum_bufs.get(st.name, (node.inputs[1], None, None))
                    accum = 1 if s_i > 0 else 0
                    is_last = s_i == (len(active) - 1)
                    ec = resolve_exec_codomain(sc, M)
                    tier_nodes.append(
                        IRNode(
                            kind=MG_OP_WCODEC_LINEAR,
                            mg_dtype=node.mg_dtype,
                            inputs=[act_s, wb, sb, mb, out_nm if accum else None],
                            outputs=[out_nm],
                            u=[M, N, st.width, int(sc), int(ec), accum, 1 if sc in HADAMARD_CODECS else 0, 0],
                            f=[softcap if is_last else 0.0, scale if is_last else 0.0, 0.0, 0.0],
                            attrs={
                                "codec": sc,
                                "codec_expr": st.codec,
                                "stratum_name": st.name,
                                "antithetic_depth_idx": st_walsh,
                                "from_codec_expr": True,
                            },
                        )
                    )
                new_nodes.extend(tier_nodes)
                rewrites += 1
            elif isinstance(core, (ResidualCode, SubspaceSplitSum)):
                base_expr = core.base if isinstance(core, ResidualCode) else core.complement
                base_core, _, base_walsh, base_basis = _unwrap_gauge_and_ortho(base_expr, eff_x, node, idx)
                base_sc_resolved = lower_atom_to_storage_codec(base_core)
                base_sc = base_sc_resolved if base_sc_resolved is not None else StorageCodec.STREAM_LUT_I8
                ec = resolve_exec_codomain(base_sc, M)
                mmse_gain = float(node.attrs.get("mmse_gain", 1.0)) if getattr(core, "mmse_gauge", False) else 1.0
                eff_scale = (scale * mmse_gain) if scale != 0.0 else (mmse_gain if abs(mmse_gain - 1.0) > 1e-6 else 0.0)
                r = int(core.rank_r)
                w_base = node.inputs[1]
                s_base = node.inputs[2] if len(node.inputs) > 2 else None
                m_base = node.inputs[3] if len(node.inputs) > 3 else None

                # Base projection
                new_nodes.append(
                    IRNode(
                        kind=MG_OP_WCODEC_LINEAR,
                        mg_dtype=node.mg_dtype,
                        inputs=[eff_x, w_base, s_base, m_base, None],
                        outputs=[out_nm],
                        u=[M, N, K, int(base_sc), int(ExecCodomain.AUTO), 0, 0, 0],
                        f=[0.0, 0.0, 0.0, 0.0],
                        attrs={
                            "codec": base_sc,
                            "codec_expr": base_expr,
                            "antithetic_depth_idx": base_walsh,
                            "ortho_basis": base_basis,
                            "residual_rank": r,
                            "from_codec_expr": True,
                        },
                    )
                )
                if r > 0:
                    # Low-rank residual / subspace branch: t = X @ V_r^T ([M, r]), out += t @ U_r^T ([M, N])
                    vr_buf = node.attrs.get("vr_buf")
                    ur_buf = node.attrs.get("ur_buf")
                    mid_nm = f"{out_nm}__lr_mid_{idx}"
                    graph.values[mid_nm] = IRValue(
                        name=mid_nm,
                        shape=(M, r),
                        mg_dtype=MG_DTYPE_BF16,
                        nbytes=M * r * 2,
                        buf_kind=MG_BUF_TRANSIENT,
                        domain=DataDomain.RESIDUAL_ACT,
                    )
                    new_nodes.append(
                        IRNode(
                            kind=MG_OP_LINEAR,
                            mg_dtype=MG_DTYPE_BF16,
                            inputs=[eff_x, vr_buf],
                            outputs=[mid_nm],
                            u=[M, r, K, 0, 0, 0, 0, 0],
                            attrs={"from_codec_expr": True, "residual_stage": "v_proj", "rank_r": r},
                        )
                    )
                    new_nodes.append(
                        IRNode(
                            kind=MG_OP_WCODEC_LINEAR,
                            mg_dtype=node.mg_dtype,
                            inputs=[mid_nm, ur_buf, None, None, out_nm],
                            outputs=[out_nm],
                            u=[M, N, r, int(StorageCodec.BF16), int(ExecCodomain.SIMD_GEMV), 1, 0, 0],
                            f=[softcap, eff_scale, 0.0, 0.0],
                            attrs={"from_codec_expr": True, "residual_stage": "u_accum", "rank_r": r},
                        )
                    )
                else:
                    # Full-rank 2-term residual: out += X @ W_res^T
                    res_core, _, res_walsh, _ = _unwrap_gauge_and_ortho(core.residual, eff_x, node, idx)
                    res_sc_resolved = lower_atom_to_storage_codec(res_core)
                    res_sc = res_sc_resolved if res_sc_resolved is not None else base_sc
                    new_nodes.append(
                        IRNode(
                            kind=MG_OP_WCODEC_LINEAR,
                            mg_dtype=node.mg_dtype,
                            inputs=[eff_x, node.attrs.get("w_res_buf"), node.attrs.get("s_res_buf"), None, out_nm],
                            outputs=[out_nm],
                            u=[M, N, K, int(res_sc), int(ExecCodomain.AUTO), 1, 0, 0],
                            f=[softcap, eff_scale, 0.0, 0.0],
                            attrs={
                                "codec": res_sc,
                                "antithetic_depth_idx": res_walsh,
                                "from_codec_expr": True,
                                "residual_stage": "two_term_accum",
                            },
                        )
                    )
                rewrites += 1
            else:
                # Single-stratum composed leaf (DiagonalGauge ∘ OrthoWrap(antithetic) ∘ Atom/SparseOutlierSplit)
                sc_resolved = lower_atom_to_storage_codec(core)
                sc = sc_resolved if sc_resolved is not None else StorageCodec.STREAM_LUT_I8
                node.kind = MG_OP_WCODEC_LINEAR
                node.inputs[0] = eff_x
                node.u[3] = int(sc)
                node.u[4] = int(ExecCodomain.AUTO)
                node.attrs["codec"] = sc
                node.attrs["antithetic_depth_idx"] = walsh_row
                node.attrs["ortho_basis"] = basis
                node.attrs["from_codec_expr"] = True
                new_nodes.append(node)
                rewrites += 1

        graph.nodes = new_nodes
        graph.pass_log.append(f"PassLowerCodecExpr(rewrites={rewrites})")
        return rewrites


MG_OP_AIR_KERNEL = 128


class PassFuseContractionChains:
    """Algebraic IR fusion pass for general tensor contractions & streaming online-monoid chains.

    Operates purely on geometric contraction semantics (no named ``sdpa`` / ``swiglu`` ops required):
      A. Streaming Online-Softmax Contraction Fusion:
           ``C1(Q, K) -> [scale / softcap / causal / window] -> softmax(L) -> C2(P, V)``
         folds into ONE zero-O(Q*KV)-HBM ``MG_OP_AIR_KERNEL`` (``streaming_softmax``).
      B. Register-Fused Dual-Contraction Activation:
           ``act(X @ Wg^T) * (X @ Wu^T)`` (from any sibling contractions sharing X)
         folds into ONE ``MG_OP_AIR_KERNEL`` (``dual_contract_act``) loading X once.
      C. Composable Epilogue Folding:
           single-use ``scale`` / ``softcap`` / ``silu`` / ``gelu`` / ``relu`` / ``tanh``
         folds directly into ``TensorContract.epilogue`` (zero extra HBM round-trips).
    """

    def run(self, graph: MeshIRGraph) -> int:
        from dataclasses import replace as _dc_replace
        from .contract_ir import (
            DualContractionActSpec,
            EpilogueSpec,
            match_streaming_softmax_pair,
        )

        fused_flash = 0
        fused_dual = 0
        fused_epi = 0

        def _rebuild_maps():
            prod: dict[str, int] = {}
            uses: dict[str, list[int]] = {}
            for i, nd in enumerate(graph.nodes):
                for o in nd.outputs:
                    if o is not None:
                        prod[o] = i
                for inp in nd.inputs:
                    if inp is not None:
                        uses.setdefault(inp, []).append(i)
            return prod, uses

        persistent = {nm for nm, v in graph.values.items() if v.is_persistent}
        aliased = {v.alias_of for v in graph.values.values() if v.alias_of is not None}

        # ---- Sub-pass A: Streaming Online-Softmax Contraction Fusion ----
        prod, uses = _rebuild_maps()
        dead_idxs: set[int] = set()
        dead_vals: set[str] = set()
        for sm_i, sm_nd in enumerate(graph.nodes):
            if sm_i in dead_idxs or int(sm_nd.kind) != MG_OP_AIR_KERNEL:
                continue
            if "softmax_dim" not in sm_nd.attrs:
                continue
            if not sm_nd.inputs or sm_nd.inputs[0] is None or not sm_nd.outputs or sm_nd.outputs[0] is None:
                continue
            p_nm = sm_nd.outputs[0]
            if p_nm in persistent or p_nm in aliased:
                continue
            p_users = [u for u in uses.get(p_nm, []) if u not in dead_idxs]
            if len(p_users) != 1:
                continue
            c2_i = p_users[0]
            c2_nd = graph.nodes[c2_i]
            if int(c2_nd.kind) != MG_OP_AIR_KERNEL or "contract" not in c2_nd.attrs:
                continue
            if len(c2_nd.inputs) < 2 or c2_nd.inputs[0] != p_nm or c2_nd.inputs[1] is None:
                continue
            c2 = c2_nd.attrs["contract"]
            if not c2.epilogue.is_identity:
                continue

            # Walk backward from sm_nd.inputs[0] through single-use pointwise modifiers to C1.
            cur_val = sm_nd.inputs[0]
            chain_idxs: list[int] = [sm_i]
            chain_vals: list[str] = [p_nm]
            scale = 1.0
            softcap = 0.0
            causal = False
            causal_diag = 1
            window_size = 0
            c1_i: int | None = None
            ok = True
            while True:
                if cur_val in persistent or cur_val in aliased:
                    ok = False
                    break
                cur_users = [u for u in uses.get(cur_val, []) if u not in dead_idxs]
                if len(cur_users) != 1:
                    ok = False
                    break
                pi = prod.get(cur_val)
                if pi is None or pi in dead_idxs:
                    ok = False
                    break
                pnd = graph.nodes[pi]
                if int(pnd.kind) == MG_OP_AIR_KERNEL and "contract" in pnd.attrs:
                    c1_i = pi
                    chain_vals.append(cur_val)
                    break
                # Causal mask node emitted by FX lowering of `x + triu(full(-inf), diag)`
                if int(pnd.kind) == MG_OP_AIR_KERNEL and "causal_mask_diag" in pnd.attrs:
                    causal = True
                    causal_diag = int(pnd.attrs["causal_mask_diag"])
                    chain_idxs.append(pi)
                    chain_vals.append(cur_val)
                    cur_val = pnd.inputs[0]
                    continue
                if int(pnd.kind) == MG_OP_AIR_KERNEL and "window_size" in pnd.attrs:
                    window_size = int(pnd.attrs["window_size"])
                    chain_idxs.append(pi)
                    chain_vals.append(cur_val)
                    cur_val = pnd.inputs[0]
                    continue
                if int(pnd.kind) == MG_OP_ELEMENTWISE and len(pnd.u) > 1:
                    sub = int(pnd.u[1])
                    if sub == MG_EW_SOFTCAP and softcap == 0.0:
                        softcap = float(pnd.f[0])
                        chain_idxs.append(pi)
                        chain_vals.append(cur_val)
                        cur_val = pnd.inputs[0]
                        continue
                    if sub == MG_EW_SCALE:
                        sv = float(pnd.f[0])
                        # Check for unfused softcap pattern: scale(1/c) -> tanh -> scale(c)
                        if softcap == 0.0 and sv > 0.0 and pnd.inputs and pnd.inputs[0] is not None:
                            t_val = pnd.inputs[0]
                            ti = prod.get(t_val)
                            if (
                                ti is not None
                                and ti not in dead_idxs
                                and t_val not in persistent
                                and t_val not in aliased
                                and len([u for u in uses.get(t_val, []) if u not in dead_idxs]) == 1
                                and int(graph.nodes[ti].kind) == MG_OP_ELEMENTWISE
                                and len(graph.nodes[ti].u) > 1
                                and int(graph.nodes[ti].u[1]) == MG_EW_TANH
                            ):
                                d_val = graph.nodes[ti].inputs[0]
                                di = prod.get(d_val) if d_val is not None else None
                                if (
                                    di is not None
                                    and di not in dead_idxs
                                    and d_val not in persistent
                                    and d_val not in aliased
                                    and len([u for u in uses.get(d_val, []) if u not in dead_idxs]) == 1
                                    and int(graph.nodes[di].kind) == MG_OP_ELEMENTWISE
                                    and len(graph.nodes[di].u) > 1
                                    and int(graph.nodes[di].u[1]) == MG_EW_SCALE
                                    and abs(float(graph.nodes[di].f[0]) * sv - 1.0) < 1e-3
                                ):
                                    softcap = sv
                                    chain_idxs.extend([pi, ti, di])
                                    chain_vals.extend([cur_val, t_val, d_val])
                                    cur_val = graph.nodes[di].inputs[0]
                                    continue
                        scale *= sv
                        chain_idxs.append(pi)
                        chain_vals.append(cur_val)
                        cur_val = pnd.inputs[0]
                        continue
                ok = False
                break

            if not ok or c1_i is None:
                continue
            c1_nd = graph.nodes[c1_i]
            c1 = c1_nd.attrs["contract"]
            if not c1.epilogue.is_identity:
                continue
            sc = match_streaming_softmax_pair(
                c1,
                c2,
                int(sm_nd.attrs["softmax_dim"]),
                scale=scale,
                softcap=softcap,
                causal=causal,
                causal_diag=causal_diag,
                window_size=window_size,
            )
            if sc is None:
                continue
            if len(c1_nd.inputs) < 2 or c1_nd.inputs[0] is None or c1_nd.inputs[1] is None:
                continue

            # Replace C2 in-place with the fused streaming online-monoid contraction!
            c2_nd.inputs = [c1_nd.inputs[0], c1_nd.inputs[1], c2_nd.inputs[1]]
            c2_nd.attrs = {"streaming_softmax": sc}
            dead_idxs.add(c1_i)
            dead_idxs.update(chain_idxs)
            dead_vals.update(chain_vals)
            fused_flash += 1

        if dead_idxs:
            graph.nodes = [nd for i, nd in enumerate(graph.nodes) if i not in dead_idxs]
            for dv in dead_vals:
                graph.values.pop(dv, None)

        # ---- Sub-pass B: Register-Fused Dual-Contraction Activation: act(X @ Wg^T) * (X @ Wu^T) ----
        prod, uses = _rebuild_maps()
        dead_idxs = set()
        dead_vals = set()
        for mi, mnd in enumerate(graph.nodes):
            if mi in dead_idxs or int(mnd.kind) != MG_OP_ELEMENTWISE:
                continue
            if len(mnd.u) <= 1 or int(mnd.u[1]) != MG_EW_MUL or len(mnd.inputs) < 2:
                continue
            a_nm, b_nm = mnd.inputs[0], mnd.inputs[1]
            if a_nm is None or b_nm is None or a_nm == b_nm:
                continue
            matched = None
            for act_cand, up_cand in ((a_nm, b_nm), (b_nm, a_nm)):
                if act_cand in persistent or act_cand in aliased or up_cand in persistent or up_cand in aliased:
                    continue
                if len([u for u in uses.get(act_cand, []) if u not in dead_idxs]) != 1:
                    continue
                if len([u for u in uses.get(up_cand, []) if u not in dead_idxs]) != 1:
                    continue
                ai = prod.get(act_cand)
                ui = prod.get(up_cand)
                if ai is None or ui is None or ai in dead_idxs or ui in dead_idxs:
                    continue
                and_ = graph.nodes[ai]
                und_ = graph.nodes[ui]
                if int(and_.kind) != MG_OP_ELEMENTWISE or len(and_.u) <= 1 or int(and_.u[1]) not in (MG_EW_SILU, MG_EW_GELU):
                    continue
                act_kind = 1 if int(and_.u[1]) == MG_EW_SILU else 0
                g_cand = and_.inputs[0]
                if g_cand is None or g_cand in persistent or g_cand in aliased:
                    continue
                if len([u for u in uses.get(g_cand, []) if u not in dead_idxs]) != 1:
                    continue
                gi = prod.get(g_cand)
                if gi is None or gi in dead_idxs or gi == ui:
                    continue
                gnd_ = graph.nodes[gi]
                if int(gnd_.kind) != MG_OP_AIR_KERNEL or "contract" not in gnd_.attrs:
                    continue
                if int(und_.kind) != MG_OP_AIR_KERNEL or "contract" not in und_.attrs:
                    continue
                if gnd_.inputs[0] is None or gnd_.inputs[0] != und_.inputs[0]:
                    continue
                cg = gnd_.attrs["contract"]
                cu = und_.attrs["contract"]
                if (
                    (cg.a_domain is not None and cg.b_domain is not None and cg.a_domain.mma_flavor(cg.b_domain) != "16@16_bf16")
                    or (cu.a_domain is not None and cu.b_domain is not None and cu.a_domain.mma_flavor(cu.b_domain) != "16@16_bf16")
                ):
                    continue
                if (
                    cg.total_batch != 1
                    or cu.total_batch != 1
                    or cg.trans_a
                    or cu.trans_a
                    or not cg.epilogue.is_identity
                    or not cu.epilogue.is_identity
                    or (cg.M, cg.N, cg.K) != (cu.M, cu.N, cu.K)
                    or (cg.stride_a_m, cg.stride_a_k) != (cu.stride_a_m, cu.stride_a_k)
                    or cg.stride_o_n != 1
                    or cu.stride_o_n != 1
                ):
                    continue
                matched = (ai, gi, ui, act_kind, act_cand, g_cand, up_cand, gnd_, und_, cg, cu)
                break
            if matched is None:
                continue
            ai, gi, ui, act_kind, act_cand, g_cand, up_cand, gnd_, und_, cg, cu = matched
            du = DualContractionActSpec(
                M=cg.M,
                N=cg.N,
                K=cg.K,
                act_kind=act_kind,
                stride_x_m=cg.stride_a_m,
                stride_x_k=cg.stride_a_k,
                stride_wg_n=cg.stride_b_n,
                stride_wg_k=cg.stride_b_k,
                stride_wu_n=cu.stride_b_n,
                stride_wu_k=cu.stride_b_k,
                stride_o_m=cg.stride_o_m,
                stride_o_n=cg.stride_o_n,
                trans_b_g=cg.trans_b,
                trans_b_u=cu.trans_b,
                x_domain=cg.a_domain,
                wg_domain=cg.b_domain,
                wu_domain=cu.b_domain,
            )
            mnd.kind = MG_OP_AIR_KERNEL
            mnd.inputs = [gnd_.inputs[0], gnd_.inputs[1], und_.inputs[1]]
            mnd.u = [0] * 8
            mnd.f = [0.0] * 4
            mnd.attrs = {"dual_contract_act": du}
            dead_idxs.update((ai, gi, ui))
            dead_vals.update((act_cand, g_cand, up_cand))
            fused_dual += 1

        if dead_idxs:
            graph.nodes = [nd for i, nd in enumerate(graph.nodes) if i not in dead_idxs]
            for dv in dead_vals:
                graph.values.pop(dv, None)

        # ---- Sub-pass C: Composable Epilogue Folding into TensorContract ----
        prod, uses = _rebuild_maps()
        dead_idxs = set()
        dead_vals = set()
        _ACT_MAP = {
            MG_EW_SILU: "silu",
            MG_EW_GELU: "gelu",
            MG_EW_RELU: "relu",
            MG_EW_TANH: "tanh",
        }
        for ci, cnd in enumerate(graph.nodes):
            if ci in dead_idxs or int(cnd.kind) != MG_OP_AIR_KERNEL or "contract" not in cnd.attrs:
                continue
            c = cnd.attrs["contract"]
            ad_c, bd_c = c.a_domain, c.b_domain
            flav_c = ad_c.mma_flavor(bd_c) if (ad_c is not None and bd_c is not None) else ""
            can_fuse_act = (flav_c in ("", "16@16_bf16", "32@32_f32"))
            epi = c.epilogue
            cur_out = cnd.outputs[0]
            changed = False
            while cur_out is not None and cur_out not in persistent and cur_out not in aliased:
                u_list = [u for u in uses.get(cur_out, []) if u not in dead_idxs]
                if len(u_list) != 1:
                    break
                ui = u_list[0]
                und = graph.nodes[ui]
                if int(und.kind) != MG_OP_ELEMENTWISE or len(und.u) <= 1 or not und.outputs or und.outputs[0] is None:
                    break
                sub = int(und.u[1])
                if sub == MG_EW_SCALE and epi.softcap == 0.0 and not epi.act and not epi.accum_out and can_fuse_act:
                    epi = _dc_replace(epi, scale=epi.scale * float(und.f[0]))
                    dead_idxs.add(ui)
                    dead_vals.add(cur_out)
                    cur_out = und.outputs[0]
                    changed = True
                elif sub == MG_EW_SOFTCAP and epi.softcap == 0.0 and not epi.act:
                    epi = _dc_replace(epi, softcap=float(und.f[0]))
                    dead_idxs.add(ui)
                    dead_vals.add(cur_out)
                    cur_out = und.outputs[0]
                    changed = True
                elif sub in _ACT_MAP and not epi.act and can_fuse_act:
                    epi = _dc_replace(epi, act=_ACT_MAP[sub])
                    dead_idxs.add(ui)
                    dead_vals.add(cur_out)
                    cur_out = und.outputs[0]
                    changed = True
                else:
                    break
            if changed:
                cnd.attrs["contract"] = _dc_replace(c, epilogue=epi)
                cnd.outputs[0] = cur_out
                fused_epi += 1

        if dead_idxs:
            graph.nodes = [nd for i, nd in enumerate(graph.nodes) if i not in dead_idxs]
            for dv in dead_vals:
                graph.values.pop(dv, None)

        total = fused_flash + fused_dual + fused_epi
        graph.pass_log.append(
            f"PassFuseContractionChains(flash={fused_flash},dual={fused_dual},epilogue={fused_epi})"
        )
        return total


class AirAbiTag(IntEnum):
    """Canonical buffer-binding ABI tags shared by PassPlanAirLowering and rdma/mesh-graph.mm."""
    NONE = 0
    GEMM_I8 = 1
    GEMM_BF16 = 2
    GEMM_DB64 = 3
    SEL2_BF16 = 4
    SEL2_I8 = 5
    RMSNORM_QI8 = 6
    RMSNORM_BF16 = 7
    ROT_QI8 = 8
    ROT_BF16 = 9
    SWIGLU_QI8 = 10
    EW = 11
    CONCAT = 12
    EMBEDDING = 13
    GEMM_I8_SC = 14
    GEMM_BF16_SC = 15
    GEMM_DB64_SC = 16
    GEMM_DB64_SP = 17
    GATE_UP_SLICE = 18
    GENERIC_AIR = 20
    CROSSING_ALLREDUCE = 21
    CROSSING_SUM_NORM = 22
    GENERIC_AIR_PUB = 23


class AirWeightTransform(IntEnum):
    """Compile-time algebraic weight-layout bijections applied during AIR upload."""
    NONE = 0
    XOR_0X88_INT4_TC = 1


@dataclass(frozen=True)
class AirOpPlan:
    """Compiler-owned AIR dispatch & codegen plan attached to a MeshIRNode."""
    kernel: str
    grid: tuple[int, int, int]
    tg: tuple[int, int, int]
    abi_tag: int
    weight_transform: int = 0
    post_kernel: str = ""
    post_grid: tuple[int, int, int] = (0, 0, 0)
    post_tg: tuple[int, int, int] = (0, 0, 0)
    post_abi_tag: int = 0
    emitter_spec: dict[str, Any] = field(default_factory=dict)
    post_emitter_spec: dict[str, Any] = field(default_factory=dict)
    as4_hetero_mode: int = 0
    as4_n_ane: int = 0
    as4_n_sme: int = 0
    as4_n_gpu: int = 0


def air_gemm_kernel_name(weight_kind: str, BM: int, BN: int, K: int, N: int, accum_out: bool) -> str:
    return f"air_{weight_kind}_{BM}x{BN}_{K}x{N}_a{1 if accum_out else 0}"


def air_bf16_db64_kernel_name(atom: int, K: int, N: int, accum_out: bool) -> str:
    return f"air_bf16_db64_a{atom}_64x64_{K}x{N}_a{1 if accum_out else 0}"


def air_rmsnorm_fwht_qi8_name(K: int, walsh_row: int = 0) -> str:
    return f"air_rmsnorm_fwht64_qi8_{K}_w{walsh_row & 63}"


def air_rmsnorm_bf16_name(K: int, fwht: bool = False, walsh_row: int = 0) -> str:
    return f"air_rmsnorm_fwht64_bf16_{K}_w{walsh_row & 63}" if fwht else f"air_rmsnorm_bf16_{K}"


def air_rot_quant_x_i8_name(K: int, do_rot: bool, walsh_row: int = 0) -> str:
    return f"air_rot_quant_x_i8_{K}_r{1 if do_rot else 0}_w{walsh_row & 63}"


def air_rot_x_bf16_name(K: int, walsh_row: int = 0) -> str:
    return f"air_rot_x_bf16_{K}_w{walsh_row & 63}"


def air_swiglu_fwht_qi8_name(K: int, do_rot: bool = True, walsh_row: int = 0) -> str:
    return f"air_swiglu_fwht64_qi8_{K}_r{1 if do_rot else 0}_w{walsh_row & 63}"


def air_ew_kernel_name(ew_op: int, is_f32: bool = False) -> str:
    return f"air_ew_{'f32' if is_f32 else 'bf16'}_op{ew_op}"


def air_concat_2d_bf16_name(K0: int, K1: int) -> str:
    return f"air_concat_2d_bf16_{K0}_{K1}"


class PassPlanAirLowering:
    """Whole-graph IR-level AIR lowering planner (roofline, layout bijection, sparse split).

    Pulls all lowering decisions UP into the IR stage so ``air_emitter.py`` is a pure
    IR-plan code generator and ``rdma/mesh-graph.mm`` executes the compiler's exact
    (kernel, grid, tg, abi, weight_transform, post_kernel) plan with zero duplicated
    tile heuristics.
    """

    def __init__(
        self, cap: Any, *, as4_hetero: bool = True, as4_fused_reducer: bool = True,
        as4_mode: str = "tri", as4_split: str = "",
    ) -> None:
        self.cap = cap
        self.as4_hetero = bool(as4_hetero)
        self.as4_fused_reducer = bool(as4_fused_reducer)
        self.as4_mode = as4_mode.strip().lower() or "tri"
        self.as4_split = as4_split.strip()

    def run(self, graph: MeshIRGraph) -> int:
        cap = self.cap
        planned = 0
        hw_i4 = bool(cap.has_feature("nax_i8_i4_hw_fullk"))

        for nd in graph.nodes:
            nd.attrs.pop("air_plan", None)
            plan = self._plan_node(nd, cap, hw_i4=hw_i4)
            if plan is not None:
                nd.attrs["air_plan"] = plan
                planned += 1

        if cap.has_feature("as4_hetero_engine"):
            reducers = self._detect_as4_fused_reducers(
                graph, cap,
                as4_hetero=self.as4_hetero, as4_fused_reducer=self.as4_fused_reducer, as4_mode=self.as4_mode,
            )
            if reducers:
                graph.metadata["as4_fused_reducers"] = reducers
            else:
                graph.metadata.pop("as4_fused_reducers", None)
        else:
            graph.metadata.pop("as4_fused_reducers", None)

        # Fuse one-sided /mesh0 publish directly into AIR64 contraction epilogues (GENERIC_AIR_PUB):
        _PUB_CAPABLE_KINDS = {
            "gemv_i8_row_air",
            "gemv_bf16_row_air",
            "gemm_i8_ks4",
            "gemm_bf16_ks4",
            "gemm_i8_fullk",
            "gemm_bf16_fullk",
            "strided_contract_f32",
        }
        _out_to_crossing: dict[str, IRNode] = {}
        for nd_c in graph.nodes:
            if (
                int(nd_c.kind) in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM)
                and nd_c.inputs
                and nd_c.inputs[0] is not None
                and int(nd_c.u[4]) != 1
                and (int(nd_c.u[3]) & 1) == 0
                and nd_c.crossing_spec is not None
            ):
                wm_c = int(nd_c.crossing_spec[2]) if len(nd_c.crossing_spec) >= 3 else -1
                if wm_c in (-1, 2, 5):
                    _out_to_crossing[nd_c.inputs[0]] = nd_c
        if _out_to_crossing:
            for nd_p in graph.nodes:
                if int(nd_p.kind) != MG_OP_AIR_KERNEL or not nd_p.outputs or nd_p.outputs[0] is None:
                    continue
                if nd_p.outputs[0] not in _out_to_crossing:
                    continue
                pl = nd_p.attrs.get("air_plan")
                if pl is None or int(pl.abi_tag) != int(AirAbiTag.GENERIC_AIR):
                    continue
                es = pl.emitter_spec or {}
                sk = es.get("kind", "")
                if sk not in _PUB_CAPABLE_KINDS or es.get("accum_out", False):
                    continue
                is_gemv_pub = sk in ("gemv_i8_row_air", "gemv_bf16_row_air")
                new_es = dict(es)
                new_es["pub_mode"] = True
                nd_p.attrs["air_plan"] = AirOpPlan(
                    kernel=f"{pl.kernel}_pub",
                    grid=pl.grid,
                    tg=pl.tg,
                    abi_tag=int(AirAbiTag.GENERIC_AIR_PUB),
                    weight_transform=pl.weight_transform,
                    post_kernel=pl.post_kernel,
                    post_grid=pl.post_grid,
                    post_tg=pl.post_tg,
                    post_abi_tag=(1 if is_gemv_pub else 0),
                    emitter_spec=new_es,
                    post_emitter_spec=pl.post_emitter_spec,
                )

        graph.pass_log.append(f"PassPlanAirLowering(cap={cap.key},planned={planned}/{len(graph.nodes)})")
        return planned

    @staticmethod
    def _detect_as4_fused_reducers(
        graph: MeshIRGraph, cap: Any, *,
        as4_hetero: bool = True, as4_fused_reducer: bool = True, as4_mode: str = "tri",
    ) -> list[tuple[int, int, int, int, int, int]]:
        """Detect 4-op W8A8 Streaming Reducer motifs:
            (op_g: I8@I8, op_u: I8@I8 sharing X,SX) -> op_s: SWIGLU_QI8 -> op_r: I8@I8[_PUBLISH]
        Eligible for whole-block zero-DRAM ANE fusion (compile-time FWHT64 un-rotation of W_red).
        Returns list of (op_g, op_u, op_s, op_r, act_kind, walsh_row_red).
        """
        if not as4_hetero or not as4_fused_reducer or as4_mode.strip().lower() == "gpu":
            return []
        from .codec_algebra import AtomId, CodecDescriptor, ScaleFmt

        reducers: list[tuple[int, int, int, int, int, int]] = []
        used_ops: set[int] = set()
        for op_s, nd_s in enumerate(graph.nodes):
            if op_s in used_ops or int(nd_s.kind) != MG_OP_BLOCK_SPLIT_PACK:
                continue
            u7 = int(nd_s.u[7])
            if (u7 & 8) == 0:  # not fused SwiGLU+INT8
                continue
            if len(nd_s.inputs) < 2 or nd_s.inputs[0] is None or nd_s.inputs[1] is None:
                continue
            if len(nd_s.outputs) < 2 or nd_s.outputs[0] is None or nd_s.outputs[1] is None:
                continue
            g_val, u_val = nd_s.inputs[0], nd_s.inputs[1]
            q_val, sq_val = nd_s.outputs[0], nd_s.outputs[1]
            op_g = graph.producer_of(g_val)
            op_u = graph.producer_of(u_val)
            if op_g is None or op_u is None or op_g == op_u or op_g in used_ops or op_u in used_ops:
                continue
            if graph.users_of(g_val) != [op_s] or graph.users_of(u_val) != [op_s]:
                continue
            q_users = graph.users_of(q_val)
            if len(q_users) != 1:
                continue
            op_r = q_users[0]
            if op_r in used_ops:
                continue
            nd_g, nd_u, nd_r = graph.nodes[op_g], graph.nodes[op_u], graph.nodes[op_r]
            if int(nd_g.kind) != MG_OP_WCODEC_LINEAR or int(nd_u.kind) != MG_OP_WCODEC_LINEAR:
                continue
            if int(nd_r.kind) not in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
                continue
            # Check shared X, SX on gate & up, and reducer consuming q_val, sq_val
            if len(nd_g.inputs) <= 5 or len(nd_u.inputs) <= 5 or len(nd_r.inputs) <= 5:
                continue
            if nd_g.inputs[0] is None or nd_g.inputs[5] is None:
                continue
            if nd_g.inputs[0] != nd_u.inputs[0] or nd_g.inputs[5] != nd_u.inputs[5]:
                continue
            if nd_r.inputs[0] != q_val or nd_r.inputs[5] != sq_val:
                continue
            # Check shapes & codecs
            M, D_mid, D_in = int(nd_g.u[0]), int(nd_g.u[1]), int(nd_g.u[2])
            if (int(nd_u.u[0]), int(nd_u.u[1]), int(nd_u.u[2])) != (M, D_mid, D_in):
                continue
            M_r, D_out, K_r = int(nd_r.u[0]), int(nd_r.u[1]), int(nd_r.u[2])
            if M_r != M or K_r != D_mid:
                continue
            if int(nd_g.u[5]) != 0 or int(nd_u.u[5]) != 0:
                continue
            if (nd_g.f and float(nd_g.f[0]) != 0.0) or (nd_u.f and float(nd_u.f[0]) != 0.0):
                continue
            node_arch = _node_arch_from_air_cap(cap)
            q = max(1, int(node_arch.fwht_quantum))
            cu_sram = int(node_arch.primary_cu.usable_sram_bytes)
            if not (
                (D_in % q) == 0 and (D_mid % q) == 0 and (D_out % q) == 0
                and max(D_in, D_mid, D_out) * 8 <= cu_sram
                and solve_tri_engine_feasible(
                    node_arch, M, D_mid, D_in, kind="i8", rates=cap.as4_ridgeline_rates, op_mult=2
                )
            ):
                continue
            ok_codecs = True
            for nd_lin in (nd_g, nd_u, nd_r):
                cd = CodecDescriptor.from_legacy(int(nd_lin.u[3]), int(nd_lin.attrs.get("antithetic_depth_idx", 0)))
                if cd.atom != AtomId.INT8_SYM or cd.scale_fmt != ScaleFmt.PER_ROW_FP32 or cd.sparse_k > 0:
                    ok_codecs = False
                    break
            if not ok_codecs:
                continue
            do_rot = (u7 & 4) != 0
            wrow_red = ((u7 >> 16) & 63) if do_rot else -1
            act_kind = 1  # SiLU (SWIGLU_QI8; matches MG_OP_GATE_UP_ACT: 1=SiLU, 0=GeLU)
            reducers.append((op_g, op_u, op_s, op_r, act_kind, wrow_red))
            used_ops.update((op_g, op_u, op_s, op_r))
        return reducers

    def _as4_split_cols(
        self, N: int, cap: Any, *, kind: str, M: int, K: int = 0, op_mult: int = 1,
        as4_mode: str | None = None, as4_split: str | None = None,
    ) -> tuple[int, int, int]:
        node_arch = _node_arch_from_air_cap(cap)
        col_grain = max(1, int(node_arch.fwht_quantum))
        mode = (self.as4_mode if as4_mode is None else as4_mode).strip().lower() or "tri"
        if mode == "gpu" or (N % col_grain) != 0:
            return 0, 0, N
        if mode == "ane":
            return N, 0, 0
        if mode == "sme":
            return 0, N, 0
        rates = cap.as4_ridgeline_rates
        r_ane, r_sme, r_gpu = _tri_engine_rates_for_node(node_arch, kind, rates)
        if mode == "ane_sme":
            if N < 2 * col_grain:
                return 0, 0, N
            fa = r_ane / max(1e-6, r_ane + r_sme)
            n_ane = max(
                col_grain,
                min(N - col_grain, ((int(round(N * fa)) + (col_grain // 2)) // col_grain) * col_grain),
            )
            return n_ane, N - n_ane, 0
        custom = (self.as4_split if as4_split is None else as4_split).strip()
        if custom and "," in custom:
            parts = custom.split(",")
            fa, fs = float(parts[0]), float(parts[1])
            n_ane = max(col_grain, ((int(round(N * fa)) + (col_grain // 2)) // col_grain) * col_grain) if fa > 0.0 else 0
            n_sme = max(col_grain, ((int(round(N * fs)) + (col_grain // 2)) // col_grain) * col_grain) if fs > 0.0 else 0
            if n_ane + n_sme > N:
                n_ane = max(col_grain, (N // (2 * col_grain)) * col_grain)
                n_sme = N - n_ane
                return n_ane, n_sme, 0
            return n_ane, n_sme, N - n_ane - n_sme
        k_eff = int(K) if int(K) > 0 else N
        feasible, n_ane, n_sme, n_gpu, _, _ = _solve_tri_engine_plan(
            node_arch, M, N, k_eff, kind=kind, rates=rates, op_mult=op_mult
        )
        if not feasible:
            return 0, 0, N
        return n_ane, n_sme, n_gpu

    def _plan_node(
        self,
        nd: IRNode,
        cap: Any,
        *,
        hw_i4: bool,
    ) -> AirOpPlan | None:
        k = int(nd.kind)
        node_arch = _node_arch_from_air_cap(cap)
        cu = node_arch.primary_cu
        fwht_q = max(1, int(node_arch.fwht_quantum))
        warp_sz = max(1, int(cu.warp_size))

        # ---- 0. Op-agnostic compiler-synthesized AIR kernels (strictly typed lowering) ----
        if k == MG_OP_AIR_KERNEL:
            import hashlib as _hl

            if "bias_add" in nd.attrs:
                ba = nd.attrs["bias_add"]
                r_b, c_b = int(ba["rows"]), int(ba["cols"])
                return AirOpPlan(
                    kernel=f"air_bias_{r_b}x{c_b}",
                    grid=(r_b, 1, 1),
                    tg=(128, 1, 1),
                    abi_tag=int(AirAbiTag.GENERIC_AIR),
                    emitter_spec={"kind": "bias_add", "rows": r_b, "cols": c_b},
                )
            for _attr_k, _mode_k in (
                ("pack_domain", "raw"),
                ("rmsnorm_pack_domain", "rmsnorm"),
                ("act_mul_pack_domain", "act_mul"),
            ):
                if _attr_k in nd.attrs:
                    ps = nd.attrs[_attr_k]
                    pk = ps["kind"]
                    if pk not in ("quant_row_i8", "pack_mixed_stratum"):
                        raise TypeError(f"Unsupported Apple AIR {_attr_k} kind={pk!r}")
                    rows_p, k_p = int(ps["rows"]), int(ps["K"])
                    k_raw = int(ps.get("K_raw", k_p))
                    k_bf = int(ps.get("k_bf16", 0))
                    qb = int(ps.get("q_bits", 8))
                    has_perm = bool(ps.get("perm_buf"))
                    has_w = (_mode_k == "rmsnorm" and len(nd.inputs) > 1 and nd.inputs[1] is not None)
                    w_is_f32 = bool(ps.get("w_is_f32", False))
                    eps = float(ps.get("eps", 1e-6))
                    add_one = int(ps.get("add_one", 0))
                    act_k = int(ps.get("act_kind", 1))
                    if _mode_k == "raw" and not has_perm and k_raw == k_p:
                        if pk == "quant_row_i8":
                            if 1024 <= k_p <= 8192 and (k_p % 1024) == 0:
                                return AirOpPlan(
                                    kernel=f"air_qrow_i8_{rows_p}x{k_p}_s8",
                                    grid=(rows_p, 1, 1),
                                    tg=(256, 1, 1),
                                    abi_tag=int(AirAbiTag.GENERIC_AIR),
                                    emitter_spec={
                                        "kind": "quant_row_i8",
                                        "rows": rows_p,
                                        "K": k_p,
                                        "rows_per_tg": 1,
                                        "nsg_per_row": 8,
                                    },
                                )
                            if 512 <= k_p <= 4096 and (k_p % 512) == 0:
                                return AirOpPlan(
                                    kernel=f"air_qrow_i8_{rows_p}x{k_p}_s4",
                                    grid=(rows_p, 1, 1),
                                    tg=(128, 1, 1),
                                    abi_tag=int(AirAbiTag.GENERIC_AIR),
                                    emitter_spec={
                                        "kind": "quant_row_i8",
                                        "rows": rows_p,
                                        "K": k_p,
                                        "rows_per_tg": 1,
                                        "nsg_per_row": 4,
                                    },
                                )
                            rows_per_tg = 4 if (k_p >= 512 and rows_p > 320) else 1
                            return AirOpPlan(
                                kernel=f"air_qrow_i8_{rows_p}x{k_p}_r{rows_per_tg}",
                                grid=((rows_p + rows_per_tg - 1) // rows_per_tg, 1, 1),
                                tg=(rows_per_tg * 32, 1, 1),
                                abi_tag=int(AirAbiTag.GENERIC_AIR),
                                emitter_spec={
                                    "kind": "quant_row_i8",
                                    "rows": rows_p,
                                    "K": k_p,
                                    "rows_per_tg": rows_per_tg,
                                    "nsg_per_row": 1,
                                },
                            )
                        if rows_p > 64 or k_p < 1024:
                            return AirOpPlan(
                                kernel=f"air_pmix_{rows_p}x{k_p}_h{k_bf}_q{qb}",
                                grid=(rows_p, 1, 1), tg=(32, 1, 1), abi_tag=int(AirAbiTag.GENERIC_AIR),
                                emitter_spec={"kind": "pack_mixed_stratum", "rows": rows_p, "K": k_p, "k_bf16": k_bf, "q_bits": qb},
                            )
                    nsg_fpk = 8 if (rows_p <= 64 and k_p >= 1024) else 1
                    eps_tag = _hl.md5(f"{eps:.3e}".encode()).hexdigest()[:6] if _mode_k == "rmsnorm" else ""
                    kn = f"air_fpk_{_mode_k}_{pk}_{rows_p}x{k_p}_r{k_raw}_h{k_bf}_q{qb}_p{int(has_perm)}_w{int(has_w)}{int(w_is_f32)}_a{add_one}{act_k}_s{nsg_fpk}{eps_tag}"
                    return AirOpPlan(
                        kernel=kn,
                        grid=(rows_p, 1, 1), tg=(nsg_fpk * 32, 1, 1), abi_tag=int(AirAbiTag.GENERIC_AIR),
                        emitter_spec={
                            "kind": "fused_pack", "mode": _mode_k, "pack_kind": pk,
                            "rows": rows_p, "K": k_p, "K_raw": k_raw, "k_bf16": k_bf, "q_bits": qb,
                            "has_perm": has_perm, "has_w": has_w, "w_is_f32": w_is_f32,
                            "eps": eps, "add_one": add_one, "act_kind": act_k,
                            "nsg_per_row": nsg_fpk,
                        },
                    )
            if "streaming_softmax" in nd.attrs:
                sc = nd.attrs["streaming_softmax"]
                sched = sc.schedule
                if sched is None or sc.q_domain is None or sc.k_domain is None:
                    raise TypeError(f"Untyped streaming_softmax reached Apple AIR lowering: {sc!r}")
                flav = sc.q_domain.mma_flavor(sc.k_domain)
                BQ = int(sched.bq)
                D_v = int(sc.D_v)
                BV = 128 if (sched.full_dv_resident and D_v > 64) else (64 if D_v > 32 else 32)
                if flav == "8@8_i8":
                    if len(nd.inputs) != 5:
                        raise TypeError(f"streaming_softmax 8@8_i8 requires 5 typed inputs, got {len(nd.inputs)}")
                elif flav == "16@16_bf16":
                    if len(nd.inputs) != 3:
                        raise TypeError(f"streaming_softmax 16@16_bf16 requires 3 inputs, got {len(nd.inputs)}")
                else:
                    raise TypeError(f"Unsupported Apple AIR streaming_softmax domain flavor={flav!r}")
                split_kv = max(1, int(nd.attrs.get("split_kv", 1)))
                sig = _hl.blake2b(f"streaming_softmax:{flav}:{sc!r}:{sched!r}:skv{split_kv}".encode("utf-8"), digest_size=6).hexdigest()
                kn = f"air_fa4_{'i8' if flav == '8@8_i8' else 'bf16'}_q{sc.Q_len}_k{sc.KV_len}_d{sc.D_k}x{sc.D_v}_{sig}"
                return AirOpPlan(
                    kernel=kn,
                    grid=((int(sc.Q_len) + BQ - 1) // BQ, (D_v + BV - 1) // BV, int(sc.total_batch)),
                    tg=(128, 1, 1),
                    abi_tag=int(AirAbiTag.GENERIC_AIR),
                    emitter_spec={"kind": "streaming_softmax", "sc": sc, "split_kv": split_kv},
                )
            if "dual_contract_act" in nd.attrs:
                du = nd.attrs["dual_contract_act"]
                if du.x_domain is None or du.wg_domain is None or du.x_domain.mma_flavor(du.wg_domain) != "16@16_bf16":
                    raise TypeError(f"Non-BF16 dual_contract_act reached BF16 AIR lowering: {du!r}")
                bm, bn, nsg, _ = _solve_air_tile_from_monoid(cap, "bf16", int(du.M), int(du.N), int(du.K))
                sig = _hl.blake2b(f"{du!r}:{bm}:{bn}:{nsg}".encode("utf-8"), digest_size=6).hexdigest()
                kn = f"air_dual_{du.M}x{du.N}x{du.K}_{sig}"
                return AirOpPlan(
                    kernel=kn,
                    grid=((int(du.M) + bm - 1) // bm, (int(du.N) + bn - 1) // bn, 1),
                    tg=(nsg * 32, 1, 1),
                    abi_tag=int(AirAbiTag.GENERIC_AIR),
                    emitter_spec={"kind": "dual_contract_act_bf16", "dual": du, "BM": bm, "BN": bn, "nsg": nsg},
                )
            if "cast_float" in nd.attrs:
                cf = nd.attrs["cast_float"]
                src_f32 = bool(cf["src_f32"])
                n_el = int(cf["n_elems"])
                tag = "f32_bf16" if src_f32 else "bf16_f32"
                return AirOpPlan(
                    kernel=f"air_cast_{tag}_n{n_el}",
                    grid=((n_el + 255) // 256, 1, 1),
                    tg=(256, 1, 1),
                    abi_tag=int(AirAbiTag.GENERIC_AIR),
                    emitter_spec={"kind": "cast_float", "src_f32": src_f32, "n_elems": n_el},
                )
            if "contract" in nd.attrs:
                from .contract_ir import TensorAtom
                from .tile_monoid_ir import compile_tile_monoid_program, lift_contract_to_tile_ir

                c = nd.attrs["contract"]
                if int(nd.mg_dtype) == MG_DTYPE_F32:
                    sig = _hl.blake2b(f"f32:{c!r}".encode("utf-8"), digest_size=6).hexdigest()
                    kn = f"air_mm_f32_{c.M}x{c.N}x{c.K}_{sig}"
                    return AirOpPlan(
                        kernel=kn,
                        grid=((int(c.M) + 7) // 8, (int(c.N) + 7) // 8, int(c.total_batch)),
                        tg=(64, 1, 1),
                        abi_tag=int(AirAbiTag.GENERIC_AIR),
                        emitter_spec={"kind": "strided_contract_f32", "contract": c},
                    )
                ad, bd = c.a_domain, c.b_domain
                if ad is None or bd is None:
                    raise TypeError(f"Untyped TensorContract reached Apple AIR lowering: {c!r}")
                flav = ad.mma_flavor(bd)
                prog = nd.attrs.get("tile_program")
                if prog is None or prog.selected_plan is None:
                    prog = compile_tile_monoid_program(
                        lift_contract_to_tile_ir(c),
                        _node_arch_from_air_cap(cap),
                    )
                    nd.attrs["tile_program"] = prog
                plan = prog.selected_plan
                assert plan is not None
                exec_mode = str(plan.exec_mode)
                split_k = int(prog.fold.split_factor)
                allow_128 = bool(cap.has_feature("allow_128x64_tile")) if cap is not None else False
                max_bm = 128 if allow_128 else 64
                bm_mma = max(32, min(int(plan.bm), max_bm))
                bn_mma = max(32, min(int(plan.bn), 64))
                if bm_mma == 128 and bn_mma == 64:
                    nsg_mma = 4
                else:
                    bm_mma = min(bm_mma, 64)
                    nsg_mma = max(1, (bm_mma // 32) * (bn_mma // 32))

                if flav == "mixed_strata":
                    if len(nd.inputs) != 6 or int(c.total_batch) != 1:
                        raise TypeError(f"mixed_strata contraction requires 6 typed inputs and batch=1, got {len(nd.inputs)}")
                    k_bf16 = sum(int(s.col_extent) for s in ad.strata if s.atom == TensorAtom.BF16)
                    k_q = int(c.K) - k_bf16
                    q_bits = 4 if any(s.atom == TensorAtom.INT4_SYM for s in bd.strata) else 8
                    sc_val = float(c.scale_a) * float(c.epilogue.scale)
                    if exec_mode == "gemv":
                        m_tile = min(int(c.M), max(1, int(plan.bm)))
                        sig = _hl.blake2b(
                            f"gmx:{c.M}x{c.N}x{k_bf16}+{k_q}:q{q_bits}:mt{m_tile}:{sc_val}".encode("utf-8"),
                            digest_size=6,
                        ).hexdigest()
                        kn = f"air_gemv_mx_{c.M}x{c.N}_mt{m_tile}_h{k_bf16}_q{k_q}_b{q_bits}_{sig}"
                        return AirOpPlan(
                            kernel=kn,
                            grid=((int(c.N) + 3) // 4, (int(c.M) + m_tile - 1) // m_tile, 1),
                            tg=(128, 1, 1),
                            abi_tag=int(AirAbiTag.GENERIC_AIR),
                            emitter_spec={
                                "kind": "gemv_mixed_stratum_air",
                                "M": int(c.M),
                                "N": int(c.N),
                                "K_bf16": k_bf16,
                                "K_q": k_q,
                                "q_bits": q_bits,
                                "scale": sc_val,
                                "m_tile": m_tile,
                            },
                        )
                    if (
                        split_k > 1
                        and k_q >= 256
                        and (k_q % 64) == 0
                        and cap.has_feature("nax_i8_i8_fullk")
                        and not (q_bits == 4 and cap.abi_version < 2)
                    ):
                        sig = _hl.blake2b(
                            f"mxks4:{c.M}x{c.N}x{k_bf16}+{k_q}:q{q_bits}:{sc_val}".encode("utf-8"),
                            digest_size=6,
                        ).hexdigest()
                        kn = f"air_mx_ks4_32x32_{c.M}x{c.N}_h{k_bf16}_q{k_q}_b{q_bits}_{sig}"
                        return AirOpPlan(
                            kernel=kn,
                            grid=((int(c.M) + 31) // 32, (int(c.N) + 31) // 32, 1),
                            tg=(128, 1, 1),
                            abi_tag=int(AirAbiTag.GENERIC_AIR),
                            emitter_spec={
                                "kind": "mixed_stratum_ks4_air",
                                "M": int(c.M),
                                "N": int(c.N),
                                "K_bf16": k_bf16,
                                "K_q": k_q,
                                "q_bits": q_bits,
                                "scale": sc_val,
                            },
                        )
                    bm_mx, bn_mx, nsg_mx = (
                        (64, 64, 4) if bm_mma == 128
                        else ((32, 64, 2) if (bm_mma == 64 and bn_mma == 32) else (bm_mma, bn_mma, nsg_mma))
                    )
                    sig = _hl.blake2b(
                        f"mx:{c.M}x{c.N}x{k_bf16}+{k_q}:q{q_bits}:{bm_mx}x{bn_mx}:{nsg_mx}:{sc_val}".encode("utf-8"),
                        digest_size=6,
                    ).hexdigest()
                    kn = f"air_mx_{bm_mx}x{bn_mx}_{c.M}x{c.N}_h{k_bf16}_q{k_q}_b{q_bits}_{sig}"
                    return AirOpPlan(
                        kernel=kn,
                        grid=((int(c.M) + bm_mx - 1) // bm_mx, (int(c.N) + bn_mx - 1) // bn_mx, 1),
                        tg=(nsg_mx * 32, 1, 1),
                        abi_tag=int(AirAbiTag.GENERIC_AIR),
                        emitter_spec={
                            "kind": "mixed_stratum_air",
                            "M": int(c.M),
                            "N": int(c.N),
                            "K_bf16": k_bf16,
                            "K_q": k_q,
                            "q_bits": q_bits,
                            "scale": sc_val,
                            "BM": bm_mx,
                            "BN": bn_mx,
                            "nsg": nsg_mx,
                        },
                    )
                if flav == "8@8_i8":
                    if len(nd.inputs) != 4 or int(c.total_batch) != 1:
                        raise TypeError(f"8@8_i8 contraction requires 4 typed inputs and batch=1, got {len(nd.inputs)}")
                    if exec_mode == "gemv":
                        m_tile = min(int(c.M), max(1, int(plan.bm)))
                        kn = f"air_gemv_i8_{c.M}x{c.N}x{c.K}_mt{m_tile}"
                        return AirOpPlan(
                            kernel=kn,
                            grid=((int(c.N) + 3) // 4, (int(c.M) + m_tile - 1) // m_tile, 1),
                            tg=(128, 1, 1),
                            abi_tag=int(AirAbiTag.GENERIC_AIR),
                            emitter_spec={
                                "kind": "gemv_i8_row_air",
                                "M": int(c.M),
                                "N": int(c.N),
                                "K": int(c.K),
                                "m_tile": m_tile,
                            },
                        )
                    if split_k > 1 and int(c.K) >= 256 and (int(c.K) % 64) == 0 and cap.has_feature("nax_i8_i8_fullk"):
                        pred = (int(c.M) % 32) != 0 or (int(c.N) % 32) != 0
                        m_sfx = f"_m{c.M}" if pred else ""
                        kn = f"air_i8_ks4_32x32{m_sfx}_k{c.K}_n{c.N}"
                        return AirOpPlan(
                            kernel=kn,
                            grid=((int(c.M) + 31) // 32, (int(c.N) + 31) // 32, 1),
                            tg=(128, 1, 1),
                            abi_tag=int(AirAbiTag.GENERIC_AIR),
                            emitter_spec={
                                "kind": "gemm_i8_ks4",
                                "K": int(c.K),
                                "N": int(c.N),
                                "b_is_i4": False,
                                "accum_out": False,
                                "M_exact": int(c.M) if pred else None,
                                "has_softcap": False,
                            },
                        )
                    pred = (int(c.M) % bm_mma) != 0 or (int(c.N) % bn_mma) != 0
                    m_sfx = f"_m{c.M}" if pred else ""
                    kn = f"air_mm_i8_{bm_mma}x{bn_mma}_k{c.K}_n{c.N}{m_sfx}"
                    return AirOpPlan(
                        kernel=kn,
                        grid=((int(c.M) + bm_mma - 1) // bm_mma, (int(c.N) + bn_mma - 1) // bn_mma, 1),
                        tg=(nsg_mma * 32, 1, 1),
                        abi_tag=int(AirAbiTag.GENERIC_AIR),
                        emitter_spec={
                            "kind": "gemm_i8_fullk",
                            "K": int(c.K),
                            "N": int(c.N),
                            "BM": bm_mma,
                            "BN": bn_mma,
                            "nsg": nsg_mma,
                            "b_is_i4": False,
                            "accum_out": False,
                            "M_exact": int(c.M) if pred else None,
                            "has_softcap": False,
                        },
                    )
                if flav != "16@16_bf16":
                    raise TypeError(f"Unsupported Apple AIR contraction domain flavor={flav!r}")
                is_dense_2d_nt = (
                    int(c.total_batch) == 1
                    and bool(c.trans_b)
                    and not bool(c.trans_a)
                    and int(c.stride_a_k) == 1
                    and int(c.stride_b_k) == 1
                    and int(c.stride_o_n) == 1
                    and c.epilogue.act == ""
                    and float(c.epilogue.softcap) == 0.0
                    and not bool(c.epilogue.sym_upper_mirror)
                )
                if exec_mode == "gemv" and is_dense_2d_nt and (int(c.K) % 64) == 0:
                    m_tile = min(int(c.M), max(1, int(plan.bm)))
                    sc_val = float(c.scale_a) * float(c.epilogue.scale)
                    sig = _hl.blake2b(f"gbf16:{c.M}x{c.N}x{c.K}:mt{m_tile}:{sc_val}".encode("utf-8"), digest_size=6).hexdigest()
                    kn = f"air_gemv_bf16_{c.M}x{c.N}x{c.K}_mt{m_tile}_{sig}"
                    return AirOpPlan(
                        kernel=kn,
                        grid=((int(c.N) + 3) // 4, (int(c.M) + m_tile - 1) // m_tile, 1),
                        tg=(128, 1, 1),
                        abi_tag=int(AirAbiTag.GENERIC_AIR),
                        emitter_spec={
                            "kind": "gemv_bf16_row_air",
                            "M": int(c.M),
                            "N": int(c.N),
                            "K": int(c.K),
                            "scale": sc_val,
                            "m_tile": m_tile,
                        },
                    )
                if (
                    split_k > 1
                    and is_dense_2d_nt
                    and c.epilogue.is_identity
                    and int(c.K) >= 256
                    and (int(c.K) % 64) == 0
                    and cap.has_feature("nax_b16_b16_fullk")
                    and cap.has_feature("nax_i8_2x")
                ):
                    pred = (int(c.M) % 32) != 0 or (int(c.N) % 32) != 0
                    m_sfx = f"_m{c.M}" if pred else ""
                    kn = f"air_bf16_ks4_32x32{m_sfx}_k{c.K}_n{c.N}"
                    return AirOpPlan(
                        kernel=kn,
                        grid=((int(c.M) + 31) // 32, (int(c.N) + 31) // 32, 1),
                        tg=(128, 1, 1),
                        abi_tag=int(AirAbiTag.GENERIC_AIR),
                        emitter_spec={
                            "kind": "gemm_bf16_ks4",
                            "K": int(c.K),
                            "N": int(c.N),
                            "accum_out": False,
                            "M_exact": int(c.M) if pred else None,
                            "has_softcap": False,
                        },
                    )
                sig = _hl.blake2b(f"{c!r}:{bm_mma}:{bn_mma}:{nsg_mma}".encode("utf-8"), digest_size=6).hexdigest()
                kn = f"air_mm_{c.M}x{c.N}x{c.K}_{sig}"
                return AirOpPlan(
                    kernel=kn,
                    grid=((int(c.M) + bm_mma - 1) // bm_mma, (int(c.N) + bn_mma - 1) // bn_mma, int(c.total_batch)),
                    tg=(nsg_mma * 32, 1, 1),
                    abi_tag=int(AirAbiTag.GENERIC_AIR),
                    emitter_spec={"kind": "strided_contract_bf16", "contract": c, "BM": bm_mma, "BN": bn_mma, "nsg": nsg_mma},
                )
            return None

        # ---- 1. WCODEC_LINEAR / WCODEC_LINEAR_PUBLISH ----
        if k in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
            from .codec_algebra import AtomId, BasisKind, CodecDescriptor, ScaleFmt

            M, N, K = int(nd.u[0]), int(nd.u[1]), int(nd.u[2])
            codec_u = int(nd.u[3])
            exec_cd = int(nd.u[4])
            accum_out = int(nd.u[5]) != 0
            u6 = int(nd.u[6])
            skip_fwd_fwht = (u6 & 1) != 0
            act_mode = (u6 >> 2) & 3
            out_dt = (u6 >> 5) & 3
            x_dt = 3 if (act_mode == 0 and len(nd.inputs) > 5 and nd.inputs[5] is not None) else 0
            softcap = float(nd.f[0]) if nd.f else 0.0
            has_sc = softcap != 0.0
            if act_mode != 0 or out_dt != 0 or (K % 64) != 0 or M <= 0 or N <= 0:
                return None

            cd = CodecDescriptor.from_legacy(codec_u, int(nd.attrs.get("antithetic_depth_idx", 0)))
            x_is_rotated = (cd.basis == BasisKind.IDENTITY) or skip_fwd_fwht or (x_dt == 3)

            # Sparse outlier algebraic decomposition: X(W_q + W_s)^T = X W_q^T + X W_s^T
            has_sparse = cd.sparse_k > 0
            post_kernel = ""
            post_grid = (0, 0, 0)
            post_tg = (0, 0, 0)
            post_abi = int(AirAbiTag.NONE)
            post_spec: dict[str, Any] = {}
            if has_sparse:
                if cd.sparse_k not in (1, 2, 4) or int(cd.sparse_dt) not in (0, 1) or int(cd.lut_kind) != 0 or not x_is_rotated:
                    return None
                if has_sc:
                    raise NotImplementedError(
                        "softcap + sparse outlier decomposition is not yet supported in literal AIR emitter"
                    )

            # (a) MPP_I8 execution codomain: INT8 / INT6 / INT4 with PER_ROW_FP32 scales
            if exec_cd in (0, int(ExecCodomain.MPP_I8)) and cd.scale_fmt == ScaleFmt.PER_ROW_FP32:
                if has_sparse:
                    post_kernel = f"air_sel2_i8_s{cd.sparse_k}_dt{int(cd.sparse_dt)}_{M}x{K}x{N}"
                    post_grid = ((M + 3) // 4, (N + 3) // 4, 1)
                    post_tg = (128, 1, 1)
                    post_abi = int(AirAbiTag.SEL2_I8)
                    post_spec = {
                        "kind": "sel2_accum", "x_is_i8": True, "M": M, "K": K, "N": N,
                        "sparse_k": int(cd.sparse_k), "sparse_dt": int(cd.sparse_dt),
                    }
                abi_i8 = int(AirAbiTag.GEMM_I8_SC if has_sc else AirAbiTag.GEMM_I8)

                # Regime 1: Small-batch decode GEMV derived from NodeArch GEMV-vs-MMA crossover
                if cd.atom in (AtomId.INT8_SYM, AtomId.INT4_SYM):
                    sc_gemv = StorageCodec.HAD_INT8 if cd.atom == AtomId.INT8_SYM else StorageCodec.HAD_INT4
                    m_cross_i8 = derive_gemv_mma_crossover_m(
                        node_arch, STORAGE_CODEC_STRUCTURES[sc_gemv], max(N, fwht_q), max(K, fwht_q)
                    )
                    if M < m_cross_i8:
                        a_tag = "i8" if cd.atom == AtomId.INT8_SYM else "i4"
                        sc_sfx = "_sc" if has_sc else ""
                        m_2c_cap = max(1, cu.max_regs_per_thread_for(4, 2) // 32)
                        use_2c = (M <= m_2c_cap and (N % 8) == 0)
                        cps = 2 if use_2c else 1
                        c_sfx = "_2c" if use_2c else ""
                        kn = f"air_gemv_{a_tag}{c_sfx}_m{M}_{K}x{N}_a{1 if accum_out else 0}{sc_sfx}"
                        return AirOpPlan(
                            kernel=kn,
                            grid=((N // 8) if use_2c else ((N + 3) // 4), 1, 1),
                            tg=(4 * warp_sz, 1, 1),
                            abi_tag=abi_i8,
                            weight_transform=int(AirWeightTransform.NONE),
                            post_kernel=post_kernel, post_grid=post_grid, post_tg=post_tg, post_abi_tag=post_abi,
                            emitter_spec={
                                "kind": "gemv_i8", "atom": int(cd.atom), "M": M, "K": K, "N": N,
                                "accum_out": accum_out, "has_softcap": has_sc, "cols_per_sg": cps,
                            },
                            post_emitter_spec=post_spec,
                        )

                # Regime 2 & 3: INT8_SYM or Direct-HW INT4_SYM (via compile-time XOR 0x88 bijection!)
                if cd.atom == AtomId.INT8_SYM or (cd.atom == AtomId.INT4_SYM and hw_i4):
                    b_is_i4 = (cd.atom == AtomId.INT4_SYM)
                    wt_xform = int(AirWeightTransform.XOR_0X88_INT4_TC if b_is_i4 else AirWeightTransform.NONE)
                    wkind = "i4_hw" if b_is_i4 else "i8"
                    sc_sfx = "_sc" if has_sc else ""

                    # AS4 Tri-Engine Heterogeneous Path (exact NodeArch makespan T_hetero < T_gpu_only)
                    if (
                        not b_is_i4
                        and not has_sparse
                        and x_dt == 3
                        and cap.has_feature("as4_hetero_engine")
                        and self.as4_hetero
                        and (N % fwht_q) == 0
                    ):
                        n_ane, n_sme, n_gpu = self._as4_split_cols(N, cap, kind="i8", M=M, K=K)
                        if n_ane > 0 or n_sme > 0:
                            if n_gpu > 0:
                                n_off = n_ane + n_sme
                                bm, bn, nsg, _ = _solve_air_tile_from_monoid(cap, "i8", M, n_gpu, K)
                                pred = ((M % bm) != 0) or ((n_gpu % bn) != 0)
                                m_sfx = f"_m{M}" if pred else ""
                                kn = f"{air_gemm_kernel_name('i8', bm, bn, K, N, accum_out)}_off{n_off}{m_sfx}{sc_sfx}"
                                return AirOpPlan(
                                    kernel=kn,
                                    grid=((M + bm - 1) // bm, (n_gpu + bn - 1) // bn, 1),
                                    tg=(nsg * 32, 1, 1),
                                    abi_tag=abi_i8,
                                    weight_transform=wt_xform,
                                    emitter_spec={
                                        "kind": "gemm_i8_fullk", "K": K, "N": N, "BM": bm, "BN": bn, "nsg": nsg,
                                        "b_is_i4": False, "accum_out": accum_out,
                                        "M_exact": M if pred else None, "has_softcap": has_sc,
                                        "n_col_offset": n_off,
                                    },
                                    as4_hetero_mode=1,
                                    as4_n_ane=n_ane,
                                    as4_n_sme=n_sme,
                                    as4_n_gpu=n_gpu,
                                )
                            return AirOpPlan(
                                kernel="",
                                grid=(0, 0, 0),
                                tg=(0, 0, 0),
                                abi_tag=abi_i8,
                                as4_hetero_mode=1,
                                as4_n_ane=n_ane,
                                as4_n_sme=n_sme,
                                as4_n_gpu=0,
                            )

                    tp_wc = solve_tile_plan(node_arch, M, N, K, bpe=4.0 if b_is_i4 else 8.0)
                    bm_wc, bn_wc, nsg_wc, _ = _solve_air_tile_from_monoid(cap, wkind, M, N, K)
                    use_ks4_wc = (
                        tp_wc.split_k > 1
                        and (K % fwht_q) == 0
                        and K >= 4 * fwht_q
                        and tp_wc.sram_bytes <= int(cu.usable_sram_bytes)
                    )
                    if use_ks4_wc:
                        pred = ((M % 32) != 0) or ((N % 32) != 0)
                        m_sfx = f"_m{M}" if pred else ""
                        kn = f"air_{wkind}_ks4_32x32{m_sfx}_{K}x{N}_a{1 if accum_out else 0}{sc_sfx}"
                        return AirOpPlan(
                            kernel=kn,
                            grid=((M + 31) // 32, (N + 31) // 32, 1),
                            tg=(4 * warp_sz, 1, 1),
                            abi_tag=abi_i8,
                            weight_transform=wt_xform,
                            post_kernel=post_kernel, post_grid=post_grid, post_tg=post_tg, post_abi_tag=post_abi,
                            emitter_spec={
                                "kind": "gemm_i8_ks4", "K": K, "N": N, "b_is_i4": b_is_i4,
                                "accum_out": accum_out, "M_exact": M if pred else None, "has_softcap": has_sc,
                            },
                            post_emitter_spec=post_spec,
                        )
                    bm, bn, nsg = bm_wc, bn_wc, nsg_wc
                    pred = ((M % bm) != 0) or ((N % bn) != 0)
                    m_sfx = f"_m{M}" if pred else ""
                    kn = f"{air_gemm_kernel_name(wkind, bm, bn, K, N, accum_out)}{m_sfx}{sc_sfx}"
                    return AirOpPlan(
                        kernel=kn,
                        grid=((M + bm - 1) // bm, (N + bn - 1) // bn, 1),
                        tg=(nsg * warp_sz, 1, 1),
                        abi_tag=abi_i8,
                        weight_transform=wt_xform,
                        post_kernel=post_kernel, post_grid=post_grid, post_tg=post_tg, post_abi_tag=post_abi,
                        emitter_spec={
                            "kind": "gemm_i8_fullk", "K": K, "N": N, "BM": bm, "BN": bn, "nsg": nsg,
                            "b_is_i4": b_is_i4, "accum_out": accum_out,
                            "M_exact": M if pred else None, "has_softcap": has_sc,
                        },
                        post_emitter_spec=post_spec,
                    )

                # Regime 4: Double-buffered inlined-SSA 64x64 (INT6, or INT4 on ABI v1 / M4 Pro)
                if cd.atom in (AtomId.INT6_SYM, AtomId.INT4_SYM) and (M % 64) == 0 and (N % 64) == 0 and (K % 128) == 0 and not has_sc:
                    # AS4 Tri-Engine W4A8 Path (exact NodeArch makespan T_hetero < T_gpu_only)
                    if (
                        cd.atom == AtomId.INT4_SYM
                        and not has_sparse
                        and x_dt == 3
                        and cap.has_feature("as4_hetero_engine")
                        and cap.has_feature("ane_w4a8")
                        and self.as4_hetero
                    ):
                        n_ane, n_sme, n_gpu = self._as4_split_cols(N, cap, kind="i4", M=M, K=K)
                        if n_ane > 0 or n_sme > 0:
                            if n_gpu > 0:
                                n_off = n_ane + n_sme
                                kn = f"{air_gemm_kernel_name('i4_fc', 64, 64, K, N, accum_out)}_off{n_off}"
                                return AirOpPlan(
                                    kernel=kn,
                                    grid=(M // 64, n_gpu // 64, 1),
                                    tg=(128, 1, 1),
                                    abi_tag=int(AirAbiTag.GEMM_I8),
                                    emitter_spec={
                                        "kind": "gemm_i8_fc64", "atom": int(cd.atom), "K": K, "N": N,
                                        "accum_out": accum_out, "n_col_offset": n_off,
                                    },
                                    as4_hetero_mode=4,
                                    as4_n_ane=n_ane,
                                    as4_n_sme=n_sme,
                                    as4_n_gpu=n_gpu,
                                )
                            return AirOpPlan(
                                kernel="",
                                grid=(0, 0, 0),
                                tg=(0, 0, 0),
                                abi_tag=int(AirAbiTag.GEMM_I8),
                                as4_hetero_mode=4,
                                as4_n_ane=n_ane,
                                as4_n_sme=n_sme,
                                as4_n_gpu=0,
                            )
                    wk = "i6_fc" if cd.atom == AtomId.INT6_SYM else "i4_fc"
                    kn = air_gemm_kernel_name(wk, 64, 64, K, N, accum_out)
                    return AirOpPlan(
                        kernel=kn,
                        grid=(M // 64, N // 64, 1),
                        tg=(128, 1, 1),
                        abi_tag=int(AirAbiTag.GEMM_I8),
                        post_kernel=post_kernel, post_grid=post_grid, post_tg=post_tg, post_abi_tag=post_abi,
                        emitter_spec={
                            "kind": "gemm_i8_fc64", "atom": int(cd.atom), "K": K, "N": N, "accum_out": accum_out,
                        },
                        post_emitter_spec=post_spec,
                    )

            # (b) Dense BF16 weight codec
            if cd.atom == AtomId.BF16 and not has_sparse:
                return self._plan_bf16_linear(
                    M, N, K, accum_out=accum_out, has_sc=has_sc, cap=cap,
                )

            # (c) Block-64 FP16-scale BF16 NAX (BLK64_FP16 x {INT4, INT6, INT8}, with optional SEL2 sparse!)
            if (
                cd.scale_fmt == ScaleFmt.BLK64_FP16
                and cd.atom in (AtomId.INT4_SYM, AtomId.INT6_SYM, AtomId.INT8_SYM)
                and x_dt == 0
                and x_is_rotated
            ):
                if has_sparse:
                    post_kernel = f"air_sel2_bf16_s{cd.sparse_k}_dt{int(cd.sparse_dt)}_{M}x{K}x{N}"
                    post_grid = ((M + 3) // 4, (N + 3) // 4, 1)
                    post_tg = (128, 1, 1)
                    post_abi = int(AirAbiTag.SEL2_BF16)
                    post_spec = {
                        "kind": "sel2_accum", "x_is_i8": False, "M": M, "K": K, "N": N,
                        "sparse_k": int(cd.sparse_k), "sparse_dt": int(cd.sparse_dt),
                    }
                if cd.atom in (AtomId.INT4_SYM, AtomId.INT8_SYM):
                    sc_db64 = StorageCodec.HAD_INT4 if cd.atom == AtomId.INT4_SYM else StorageCodec.HAD_INT8
                    m_cross_db64 = derive_gemv_mma_crossover_m(
                        node_arch, STORAGE_CODEC_STRUCTURES[sc_db64], max(N, fwht_q), max(K, fwht_q)
                    )
                    if M < m_cross_db64:
                        sc_sfx = "_sc" if has_sc else ""
                        kn = f"air_gemv_db64_a{int(cd.atom)}_m{M}_{K}x{N}_a{1 if accum_out else 0}{sc_sfx}"
                        return AirOpPlan(
                            kernel=kn,
                            grid=((N + 3) // 4, 1, 1),
                            tg=(4 * warp_sz, 1, 1),
                            abi_tag=int(AirAbiTag.GEMM_DB64_SC if has_sc else AirAbiTag.GEMM_DB64),
                            post_kernel=post_kernel, post_grid=post_grid, post_tg=post_tg, post_abi_tag=post_abi,
                            emitter_spec={
                                "kind": "gemv_db64", "atom": int(cd.atom), "M": M, "K": K, "N": N,
                                "accum_out": accum_out, "has_softcap": has_sc,
                            },
                            post_emitter_spec=post_spec,
                        )
                if (M % 64) == 0 and (N % 64) == 0 and (K % 128) == 0 and not has_sc:
                    if has_sparse:
                        kn = f"{air_bf16_db64_kernel_name(int(cd.atom), K, N, accum_out)}_s{cd.sparse_k}_dt{int(cd.sparse_dt)}"
                        return AirOpPlan(
                            kernel=kn,
                            grid=(M // 64, N // 64, 1),
                            tg=(128, 1, 1),
                            abi_tag=int(AirAbiTag.GEMM_DB64_SP),
                            emitter_spec={
                                "kind": "gemm_bf16_db64", "atom": int(cd.atom), "K": K, "N": N,
                                "accum_out": accum_out, "sparse_k": int(cd.sparse_k), "sparse_dt": int(cd.sparse_dt),
                            },
                        )
                    # AS4 Tri-Engine BLK64_FP16 Path (exact NodeArch makespan T_hetero < T_gpu_only)
                    if (
                        cd.atom in (AtomId.INT4_SYM, AtomId.INT8_SYM)
                        and cap.has_feature("as4_hetero_engine")
                        and self.as4_hetero
                    ):
                        n_ane, n_sme, n_gpu = self._as4_split_cols(N, cap, kind="db64", M=M, K=K)
                        if n_ane > 0 or n_sme > 0:
                            if n_gpu > 0:
                                n_off = n_ane + n_sme
                                kn = f"{air_bf16_db64_kernel_name(int(cd.atom), K, N, accum_out)}_off{n_off}"
                                return AirOpPlan(
                                    kernel=kn,
                                    grid=(M // 64, n_gpu // 64, 1),
                                    tg=(128, 1, 1),
                                    abi_tag=int(AirAbiTag.GEMM_DB64),
                                    emitter_spec={
                                        "kind": "gemm_bf16_db64", "atom": int(cd.atom), "K": K, "N": N,
                                        "accum_out": accum_out, "n_col_offset": n_off,
                                    },
                                    as4_hetero_mode=5,
                                    as4_n_ane=n_ane,
                                    as4_n_sme=n_sme,
                                    as4_n_gpu=n_gpu,
                                )
                            return AirOpPlan(
                                kernel="",
                                grid=(0, 0, 0),
                                tg=(0, 0, 0),
                                abi_tag=int(AirAbiTag.GEMM_DB64),
                                as4_hetero_mode=5,
                                as4_n_ane=n_ane,
                                as4_n_sme=n_sme,
                                as4_n_gpu=0,
                            )
                    kn = air_bf16_db64_kernel_name(int(cd.atom), K, N, accum_out)
                    return AirOpPlan(
                        kernel=kn,
                        grid=(M // 64, N // 64, 1),
                        tg=(128, 1, 1),
                        abi_tag=int(AirAbiTag.GEMM_DB64),
                        emitter_spec={
                            "kind": "gemm_bf16_db64", "atom": int(cd.atom), "K": K, "N": N, "accum_out": accum_out,
                        },
                    )
            return None

        # ---- 2. Dense BF16 LINEAR / LINEAR_PUBLISH (supports arbitrary K > 0 via predicated K-tail) ----
        if k in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH):
            M, N, K = int(nd.u[0]), int(nd.u[1]), int(nd.u[2])
            if nd.mg_dtype == MG_DTYPE_BF16 and M > 0 and N > 0 and K > 0:
                k_pad = int(nd.attrs.get("k_padded", ((K + 63) // 64) * 64 if (K % 64) != 0 else K))
                return self._plan_bf16_linear(
                    M, N, K, accum_out=False, has_sc=False, cap=cap,
                    k_padded=k_pad,
                )
            return None

        # ---- 2b. Fused MG_OP_GATE_UP_ACT (SwiGLU / GeGLU) AS4 Tri-Engine ----
        if k == MG_OP_GATE_UP_ACT:
            M, N, K, act_kind = int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), int(nd.u[3])
            if (
                nd.mg_dtype == MG_DTYPE_BF16
                and cap.has_feature("as4_hetero_engine")
                and self.as4_hetero
                and (N % fwht_q) == 0
                and (K % fwht_q) == 0
            ):
                n_ane, n_sme, n_gpu = self._as4_split_cols(N, cap, kind="bf16", M=M, K=K, op_mult=2)
                if n_ane > 0 or n_sme > 0:
                    if n_gpu > 0:
                        n_off = n_ane + n_sme
                        bm, bn, nsg, _ = _solve_air_tile_from_monoid(cap, "bf16", M, n_gpu, K)
                        pred = ((M % bm) != 0) or ((n_gpu % bn) != 0)
                        m_sfx = f"_m{M}" if pred else ""
                        kn = f"{air_gemm_kernel_name('bf16', bm, bn, K, N, False)}_off{n_off}{m_sfx}"
                        pkn = f"air_gu_slice_bf16_a{act_kind}_{N}_off{n_off}"
                        ng4 = n_gpu // 4
                        return AirOpPlan(
                            kernel=kn,
                            grid=((M + bm - 1) // bm, (n_gpu + bn - 1) // bn, 1),
                            tg=(nsg * 32, 1, 1),
                            abi_tag=int(AirAbiTag.GATE_UP_SLICE),
                            post_kernel=pkn,
                            post_grid=(ng4, M, 1),
                            post_tg=(min(256, ng4), 1, 1),
                            post_abi_tag=int(AirAbiTag.GATE_UP_SLICE),
                            emitter_spec={
                                "kind": "gemm_bf16_fullk", "K": K, "N": N, "BM": bm, "BN": bn, "nsg": nsg,
                                "accum_out": False, "M_exact": M if pred else None,
                                "has_softcap": False, "n_col_offset": n_off,
                            },
                            post_emitter_spec={
                                "kind": "gate_up_slice_bf16", "N": N, "n_off": n_off, "act_kind": act_kind,
                            },
                            as4_hetero_mode=3,
                            as4_n_ane=n_ane,
                            as4_n_sme=n_sme,
                            as4_n_gpu=n_gpu,
                        )
                    return AirOpPlan(
                        kernel="",
                        grid=(0, 0, 0),
                        tg=(0, 0, 0),
                        abi_tag=int(AirAbiTag.GATE_UP_SLICE),
                        as4_hetero_mode=3,
                        as4_n_ane=n_ane,
                        as4_n_sme=n_sme,
                        as4_n_gpu=0,
                    )
            if nd.mg_dtype == MG_DTYPE_BF16 and M > 0 and N > 0 and K >= 64 and (K % 64) == 0:
                import hashlib as _hl
                from .contract_ir import DualContractionActSpec, MixedTensorDomain, TensorAtom

                bf_d = MixedTensorDomain.uniform(K, TensorAtom.BF16)
                du = DualContractionActSpec(
                    M=M, N=N, K=K, act_kind=act_kind,
                    stride_x_m=K, stride_x_k=1,
                    stride_wg_n=K, stride_wg_k=1,
                    stride_wu_n=K, stride_wu_k=1,
                    stride_o_m=N, stride_o_n=1,
                    trans_b_g=True, trans_b_u=True,
                    x_domain=bf_d, wg_domain=bf_d, wu_domain=bf_d,
                )
                bm, bn, nsg, _ = _solve_air_tile_from_monoid(cap, "bf16", M, N, K)
                sig = _hl.blake2b(f"{du!r}:{bm}:{bn}:{nsg}".encode("utf-8"), digest_size=6).hexdigest()
                kn = f"air_dual_{M}x{N}x{K}_{sig}"
                return AirOpPlan(
                    kernel=kn,
                    grid=((M + bm - 1) // bm, (N + bn - 1) // bn, 1),
                    tg=(nsg * 32, 1, 1),
                    abi_tag=int(AirAbiTag.GENERIC_AIR),
                    emitter_spec={"kind": "dual_contract_act_bf16", "dual": du, "BM": bm, "BN": bn, "nsg": nsg},
                )
            return None

        # ---- 3. RMS_NORM (+ optional FWHT64 + optional INT8 quant) ----
        if k == MG_OP_RMS_NORM:
            rows, dim = int(nd.u[0]), int(nd.u[1])
            fwht_flags = int(nd.u[3])
            has_res = len(nd.inputs) > 1 and nd.inputs[1] is not None
            has_w1 = len(nd.inputs) > 2 and nd.inputs[2] is not None
            has_out1 = len(nd.outputs) > 1 and nd.outputs[1] is not None
            if nd.mg_dtype == MG_DTYPE_BF16 and not has_res and has_w1 and (dim % fwht_q) == 0:
                wrow = (fwht_flags >> 8) & 63
                if (fwht_flags & 3) == 3 and has_out1 and (dim % (8 * fwht_q)) == 0 and dim * 4 <= int(cu.usable_sram_bytes):
                    kn = air_rmsnorm_fwht_qi8_name(dim, wrow)
                    n_sg = solve_norm_sg_count(node_arch, dim, row_bytes_per_elem=2)
                    return AirOpPlan(
                        kernel=kn, grid=(rows, 1, 1), tg=(n_sg * warp_sz, 1, 1), abi_tag=int(AirAbiTag.RMSNORM_QI8),
                        emitter_spec={"kind": "rmsnorm_fwht_qi8", "K": dim, "walsh_row": wrow},
                    )
                if (fwht_flags & 1) != 0 and not has_out1:
                    kn = air_rmsnorm_bf16_name(dim, fwht=True, walsh_row=wrow)
                    n_sg = solve_norm_sg_count(node_arch, dim, row_bytes_per_elem=2)
                    return AirOpPlan(
                        kernel=kn, grid=(rows, 1, 1), tg=(n_sg * warp_sz, 1, 1), abi_tag=int(AirAbiTag.RMSNORM_BF16),
                        emitter_spec={"kind": "rmsnorm_bf16", "K": dim, "fwht": True, "walsh_row": wrow},
                    )
                if (fwht_flags & 3) == 0 and not has_out1:
                    kn = air_rmsnorm_bf16_name(dim, fwht=False, walsh_row=0)
                    n_sg = solve_norm_sg_count(node_arch, dim, row_bytes_per_elem=2)
                    return AirOpPlan(
                        kernel=kn, grid=(rows, 1, 1), tg=(n_sg * warp_sz, 1, 1), abi_tag=int(AirAbiTag.RMSNORM_BF16),
                        emitter_spec={"kind": "rmsnorm_bf16", "K": dim, "fwht": False, "walsh_row": 0},
                    )
            has_in3 = len(nd.inputs) > 3 and nd.inputs[3] is not None
            has_in4 = len(nd.inputs) > 4 and nd.inputs[4] is not None
            if (fwht_flags & 3) == 0 and not has_in3 and not has_in4 and nd.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F32) and rows > 0 and dim > 0:
                is_f32 = (nd.mg_dtype == MG_DTYPE_F32)
                nsg_g = solve_norm_sg_count(node_arch, dim, row_bytes_per_elem=4 if is_f32 else 2)
                kn = f"air_rmsnorm_gen_{'f32' if is_f32 else 'bf16'}_{dim}_r{int(has_res)}_w{int(has_w1)}_o{int(has_out1)}"
                return AirOpPlan(
                    kernel=kn, grid=(rows, 1, 1), tg=(nsg_g * warp_sz, 1, 1), abi_tag=int(AirAbiTag.RMSNORM_BF16),
                    emitter_spec={
                        "kind": "rmsnorm_general", "K": dim,
                        "has_res": has_res, "has_w": has_w1, "has_out1": has_out1, "is_f32": is_f32,
                    },
                )
            return None

        # ---- 4. BLOCK_SPLIT_PACK (SwiGLU+FWHT+INT8, RotQuantI8, RotBF16) ----
        if k == MG_OP_BLOCK_SPLIT_PACK:
            M, K = int(nd.u[0]), int(nd.u[1])
            K_bulk, K_mid, K_hp = int(nd.u[2]), int(nd.u[3]), int(nd.u[4])
            u7 = int(nd.u[7])
            wrow = (u7 >> 16) & 63
            has_in1 = len(nd.inputs) > 1 and nd.inputs[1] is not None
            has_out1 = len(nd.outputs) > 1 and nd.outputs[1] is not None
            if (K % fwht_q) != 0 or M <= 0:
                return None
            if (u7 & 8) != 0 and has_in1 and has_out1 and K * 2 <= int(cu.usable_sram_bytes):
                do_rot = (u7 & 4) != 0
                kn = air_swiglu_fwht_qi8_name(K, do_rot=do_rot, walsh_row=wrow)
                n_sg = solve_norm_sg_count(node_arch, K, row_bytes_per_elem=2)
                return AirOpPlan(
                    kernel=kn, grid=(M, 1, 1), tg=(n_sg * warp_sz, 1, 1), abi_tag=int(AirAbiTag.SWIGLU_QI8),
                    emitter_spec={"kind": "swiglu_qi8", "K": K, "do_rot": do_rot, "walsh_row": wrow},
                )
            if (u7 & 2) != 0 and not has_in1 and has_out1 and K * 2 <= int(cu.usable_sram_bytes):
                do_rot = (u7 & 4) != 0
                kn = air_rot_quant_x_i8_name(K, do_rot=do_rot, walsh_row=wrow)
                n_sg = solve_norm_sg_count(node_arch, K, row_bytes_per_elem=2)
                return AirOpPlan(
                    kernel=kn, grid=(M, 1, 1), tg=(n_sg * warp_sz, 1, 1), abi_tag=int(AirAbiTag.ROT_QI8),
                    emitter_spec={"kind": "rot_qi8", "K": K, "do_rot": do_rot, "walsh_row": wrow},
                )
            if (
                not has_in1
                and K_mid == 0
                and K_hp == 0
                and K_bulk == K
                and nd.mg_dtype == MG_DTYPE_BF16
            ):
                kn = air_rot_x_bf16_name(K, walsh_row=wrow)
                return AirOpPlan(
                    kernel=kn, grid=((K // 64 + 3) // 4, M, 1), tg=(128, 1, 1), abi_tag=int(AirAbiTag.ROT_BF16),
                    emitter_spec={"kind": "rot_bf16", "K": K, "walsh_row": wrow},
                )
            return None

        # ---- 5. ELEMENTWISE (ALL 16 subops 0..15 & ALL sizes lowered to AIR) ----
        if k == MG_OP_ELEMENTWISE:
            n_el = int(nd.u[0])
            ew_op = int(nd.u[1])
            if 0 <= ew_op <= 15 and nd.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F32) and n_el > 0:
                is_f32 = (nd.mg_dtype == MG_DTYPE_F32)
                if ew_op == 8:
                    ew_dim, ew_stride, ew_layer = int(nd.u[2]), int(nd.u[3]), int(nd.u[4])
                    if ew_dim > 0:
                        kn = f"air_ew_mulslice_{'f32' if is_f32 else 'bf16'}_{n_el}_{ew_dim}_{ew_stride}_{ew_layer}"
                        return AirOpPlan(
                            kernel=kn, grid=(n_el, 1, 1), tg=(min(256, n_el), 1, 1), abi_tag=int(AirAbiTag.EW),
                            emitter_spec={
                                "kind": "ew_scalar", "ew_op": ew_op, "is_f32": is_f32, "n_elems": n_el,
                                "dim": ew_dim, "stride": ew_stride, "layer": ew_layer,
                            },
                        )
                elif (n_el % 4) == 0:
                    kn = air_ew_kernel_name(ew_op, is_f32=is_f32)
                    n_vec = n_el // 4
                    return AirOpPlan(
                        kernel=kn, grid=(n_vec, 1, 1), tg=(min(256, n_vec), 1, 1), abi_tag=int(AirAbiTag.EW),
                        emitter_spec={"kind": "ew", "ew_op": ew_op, "is_f32": is_f32, "n_elems": n_el},
                    )
                else:
                    kn = f"{air_ew_kernel_name(ew_op, is_f32=is_f32)}_s{n_el}"
                    return AirOpPlan(
                        kernel=kn, grid=(n_el, 1, 1), tg=(min(256, n_el), 1, 1), abi_tag=int(AirAbiTag.EW),
                        emitter_spec={"kind": "ew_scalar", "ew_op": ew_op, "is_f32": is_f32, "n_elems": n_el},
                    )
            return None

        # ---- 6. CONCAT (ALL dims and BF16/F32 lowered to AIR) ----
        if k == MG_OP_CONCAT:
            rows, d0, d1 = int(nd.u[0]), int(nd.u[1]), int(nd.u[2])
            if nd.mg_dtype == MG_DTYPE_BF16 and (d0 % 2) == 0 and (d1 % 2) == 0 and rows > 0:
                kn = air_concat_2d_bf16_name(d0, d1)
                d_tot2 = (d0 + d1) // 2
                return AirOpPlan(
                    kernel=kn, grid=(d_tot2, rows, 1), tg=(min(256, d_tot2), 1, 1), abi_tag=int(AirAbiTag.CONCAT),
                    emitter_spec={"kind": "concat_2d_bf16", "d0": d0, "d1": d1},
                )
            if nd.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F32) and rows > 0 and d0 > 0 and d1 > 0:
                is_f32 = (nd.mg_dtype == MG_DTYPE_F32)
                dtot = d0 + d1
                kn = f"air_concat_s_{'f32' if is_f32 else 'bf16'}_{d0}_{d1}"
                return AirOpPlan(
                    kernel=kn, grid=(dtot, rows, 1), tg=(min(256, dtot), 1, 1), abi_tag=int(AirAbiTag.CONCAT),
                    emitter_spec={"kind": "concat_2d_scalar", "d0": d0, "d1": d1, "is_f32": is_f32},
                )
            return None

        # ---- 7. EMBEDDING (ALL dims and BF16/F32 lowered to AIR) ----
        if k == MG_OP_EMBEDDING:
            B, D = int(nd.u[0]), int(nd.u[1])
            if nd.mg_dtype == MG_DTYPE_BF16 and (D % 4) == 0 and B > 0 and D > 0:
                kn = f"air_embed_bf16_{D}"
                d4 = D // 4
                return AirOpPlan(
                    kernel=kn, grid=(d4, B, 1), tg=(min(256, d4), 1, 1), abi_tag=int(AirAbiTag.EMBEDDING),
                    emitter_spec={"kind": "embedding_bf16", "D": D},
                )
            if nd.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F32) and B > 0 and D > 0:
                is_f32 = (nd.mg_dtype == MG_DTYPE_F32)
                kn = f"air_embed_s_{'f32' if is_f32 else 'bf16'}_{D}"
                return AirOpPlan(
                    kernel=kn, grid=(D, B, 1), tg=(min(256, D), 1, 1), abi_tag=int(AirAbiTag.EMBEDDING),
                    emitter_spec={"kind": "embedding_scalar", "D": D, "is_f32": is_f32},
                )
            return None

        # ---- 8. One-sided /mesh0 ALLREDUCE & CROSSING_SUM_NORM (native AIR64) ----
        if k == MG_OP_ALLREDUCE:
            rows, dim = int(nd.u[1]), int(nd.u[2])
            split_phase = int(nd.u[4])
            emit_qi8 = (len(nd.outputs) >= 3 and nd.outputs[1] is not None and nd.outputs[2] is not None)
            wm = int(nd.crossing_spec[2]) if nd.crossing_spec is not None and len(nd.crossing_spec) >= 3 else -1
            if (
                rows > 0 and dim > 0
                and split_phase != 1
                and not emit_qi8
                and nd.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F16, MG_DTYPE_F32)
                and wm in (-1, 2, 5)
            ):
                dt_tag = "f32" if nd.mg_dtype == MG_DTYPE_F32 else ("f16" if nd.mg_dtype == MG_DTYPE_F16 else "bf16")
                esz = 4 if nd.mg_dtype == MG_DTYPE_F32 else 2
                nbytes = rows * dim * esz
                ppf = max(1, (nbytes + 4095) // 4096)
                kn = f"air_crossing_allreduce_{dt_tag}"
                return AirOpPlan(
                    kernel=kn,
                    grid=(ppf, 1, 1),
                    tg=(256, 1, 1),
                    abi_tag=int(AirAbiTag.CROSSING_ALLREDUCE),
                    emitter_spec={"kind": "crossing_allreduce_sum", "dtype": dt_tag},
                )
            return None

        if k == MG_OP_CROSSING_SUM_NORM:
            rows, dim = int(nd.u[1]), int(nd.u[2])
            flags_u3 = int(nd.u[3])
            split_phase = int(nd.u[4])
            pre_norm = (flags_u3 & 4) != 0
            has_res = (len(nd.inputs) > 1 and nd.inputs[1] is not None)
            has_w2 = (len(nd.inputs) > 3 and nd.inputs[3] is not None)
            emit_qi8 = (len(nd.outputs) >= 3 and nd.outputs[1] is not None and nd.outputs[2] is not None)
            wm = int(nd.crossing_spec[2]) if nd.crossing_spec is not None and len(nd.crossing_spec) >= 3 else -1
            _max_csn_dim = 7168 if nd.mg_dtype == MG_DTYPE_F32 else 8064
            if (
                pre_norm
                and rows > 0 and dim > 0 and dim <= _max_csn_dim and (dim % 64) == 0
                and split_phase != 1
                and nd.mg_dtype in (MG_DTYPE_BF16, MG_DTYPE_F32)
                and wm in (-1, 2, 5)
            ):
                dt_tag = "f32" if nd.mg_dtype == MG_DTYPE_F32 else "bf16"
                kn = f"air_csn_{dt_tag}_d{dim}_r{int(has_res)}_n{int(has_w2)}_q{int(emit_qi8)}"
                return AirOpPlan(
                    kernel=kn,
                    grid=(rows, 1, 1),
                    tg=(256, 1, 1),
                    abi_tag=int(AirAbiTag.CROSSING_SUM_NORM),
                    emitter_spec={
                        "kind": "crossing_sum_norm",
                        "dim": dim,
                        "dtype": dt_tag,
                        "has_res": has_res,
                        "has_norm": has_w2,
                        "emit_qi8": emit_qi8,
                    },
                )
            return None

        return None

    def _plan_bf16_linear(
        self,
        M: int,
        N: int,
        K: int,
        *,
        accum_out: bool,
        has_sc: bool,
        cap: Any,
        k_padded: int = 0,
    ) -> AirOpPlan:
        node_arch = _node_arch_from_air_cap(cap)
        cu = node_arch.primary_cu
        fwht_q = max(1, int(node_arch.fwht_quantum))
        warp_sz = max(1, int(cu.warp_size))
        abi_bf = int(AirAbiTag.GEMM_BF16_SC if has_sc else AirAbiTag.GEMM_BF16)
        sc_sfx = "_sc" if has_sc else ""
        k_aligned_64 = (K % fwht_q) == 0
        eff_k_padded = int(k_padded) if int(k_padded) >= K else (((K + fwht_q - 1) // fwht_q) * fwht_q if not k_aligned_64 else K)
        m_cross_bf = derive_gemv_mma_crossover_m(
            node_arch, STORAGE_CODEC_STRUCTURES[StorageCodec.BF16], max(N, fwht_q), max(K, fwht_q)
        )
        if M < m_cross_bf and k_aligned_64:
            kn = f"air_gemv_bf16_m{M}_{K}x{N}_a{1 if accum_out else 0}{sc_sfx}"
            return AirOpPlan(
                kernel=kn,
                grid=((N + 3) // 4, 1, 1),
                tg=(4 * warp_sz, 1, 1),
                abi_tag=abi_bf,
                emitter_spec={
                    "kind": "gemv_bf16", "M": M, "K": K, "N": N,
                    "accum_out": accum_out, "has_softcap": has_sc,
                },
            )
        # AS4 Tri-Engine Heterogeneous Path (exact NodeArch makespan T_hetero < T_gpu_only)
        if (
            k_aligned_64
            and cap.has_feature("as4_hetero_engine")
            and self.as4_hetero
            and (N % fwht_q) == 0
        ):
            n_ane, n_sme, n_gpu = self._as4_split_cols(N, cap, kind="bf16", M=M, K=K)
            if n_ane > 0 or n_sme > 0:
                if n_gpu > 0:
                    n_off = n_ane + n_sme
                    bm, bn, nsg, _ = _solve_air_tile_from_monoid(cap, "bf16", M, n_gpu, K)
                    pred = ((M % bm) != 0) or ((n_gpu % bn) != 0)
                    m_sfx = f"_m{M}" if pred else ""
                    kn = f"{air_gemm_kernel_name('bf16', bm, bn, K, N, accum_out)}_off{n_off}{m_sfx}{sc_sfx}"
                    return AirOpPlan(
                        kernel=kn,
                        grid=((M + bm - 1) // bm, (n_gpu + bn - 1) // bn, 1),
                        tg=(nsg * warp_sz, 1, 1),
                        abi_tag=abi_bf,
                        emitter_spec={
                            "kind": "gemm_bf16_fullk", "K": K, "N": N, "BM": bm, "BN": bn, "nsg": nsg,
                            "accum_out": accum_out, "M_exact": M if pred else None,
                            "has_softcap": has_sc, "n_col_offset": n_off,
                        },
                        as4_hetero_mode=2,
                        as4_n_ane=n_ane,
                        as4_n_sme=n_sme,
                        as4_n_gpu=n_gpu,
                    )
                return AirOpPlan(
                    kernel="",
                    grid=(0, 0, 0),
                    tg=(0, 0, 0),
                    abi_tag=abi_bf,
                    as4_hetero_mode=2,
                    as4_n_ane=n_ane,
                    as4_n_sme=n_sme,
                    as4_n_gpu=0,
                )
        tp_bf = solve_tile_plan(node_arch, M, N, K, bpe=16.0)
        bm, bn, nsg, _ = _solve_air_tile_from_monoid(cap, "bf16", M, N, K)
        use_ks4_bf = (
            tp_bf.split_k > 1
            and k_aligned_64
            and K >= 4 * fwht_q
            and tp_bf.sram_bytes <= int(cu.usable_sram_bytes)
        )
        if use_ks4_bf:
            pred = ((M % 32) != 0) or ((N % 32) != 0)
            m_sfx = f"_m{M}" if pred else ""
            kn = f"air_bf16_ks4_32x32{m_sfx}_{K}x{N}_a{1 if accum_out else 0}{sc_sfx}"
            return AirOpPlan(
                kernel=kn,
                grid=((M + 31) // 32, (N + 31) // 32, 1),
                tg=(4 * warp_sz, 1, 1),
                abi_tag=abi_bf,
                emitter_spec={
                    "kind": "gemm_bf16_ks4", "K": K, "N": N,
                    "accum_out": accum_out, "M_exact": M if pred else None, "has_softcap": has_sc,
                },
            )
        pred = ((M % bm) != 0) or ((N % bn) != 0)
        m_sfx = f"_m{M}" if pred else ""
        k_sfx = f"_ke{K}" if not k_aligned_64 else ""
        kn = f"{air_gemm_kernel_name('bf16', bm, bn, K, N, accum_out)}{m_sfx}{k_sfx}{sc_sfx}"
        emitter_spec: dict[str, Any] = {
            "kind": "gemm_bf16_fullk", "K": K, "N": N, "BM": bm, "BN": bn, "nsg": nsg,
            "accum_out": accum_out, "M_exact": M if pred else None, "has_softcap": has_sc,
            "k_padded": eff_k_padded,
        }
        if not k_aligned_64:
            emitter_spec["K_exact"] = K
        return AirOpPlan(
            kernel=kn,
            grid=((M + bm - 1) // bm, (N + bn - 1) // bn, 1),
            tg=(nsg * 32, 1, 1),
            abi_tag=abi_bf,
            emitter_spec=emitter_spec,
        )


class PassSynthesizeBlockSplitDomains:
    """Transform 1 (Early): Unified BlockSplit Domain Synthesis & Typed Graph Rewriting.

    Solves ONE Pareto-optimal ``MixedTensorDomain`` for every contraction
    (``StreamingSoftmaxContract``, ``TensorContract``, ``DualContractionAct``,
    uncompressed ``MG_OP_LINEAR``) and rewrites the IR graph in place with
    deduplicated, first-class ``pack_domain`` IR nodes so downstream passes
    (constant-folding, CSE, ortho-hoisting, fusion, transient hoisting) operate
    directly on the typed strata.
    """

    def __init__(
        self,
        *,
        min_snr_db: float = 28.0,
        registry: tuple[AS5KernelSpec, ...] | None = None,
        node_arch: str | NodeArch | None = None,
        node: str | NodeArch | None = None,
    ) -> None:
        eff_node = node if node is not None else node_arch
        self.min_snr_db = float(min_snr_db)
        self.node_arch = eff_node
        self.registry = _resolve_kernel_registry(registry, eff_node)

    def _resolve_target(self) -> tuple[str, int]:
        if isinstance(self.node_arch, NodeArch):
            if self.node_arch.backend == "cuda_sm120":
                return "sm120_sass", 2
            if not self.node_arch.supports_mma(HwOperand.I8):
                return "apple_air", 1
            return "apple_air", 2
        arch_s = str(self.node_arch or "").lower()
        first_reg = str(self.registry[0].name).lower() if self.registry else ""
        if self.registry is SM120_RTX5090_REGISTRY or "sm120" in first_reg or any(
            tok in arch_s for tok in ("rtx", "5090", "sm120", "blackwell", "cuda")
        ):
            return "sm120_sass", 2
        if "m4pro" in first_reg or any(tok in arch_s for tok in ("m4", "as4")):
            return "apple_air", 1
        return "apple_air", 2

    def run(self, graph: MeshIRGraph) -> int:
        from dataclasses import replace as _dc_replace
        from .contract_ir import (
            EpilogueSpec,
            MixedTensorDomain,
            TensorAtom,
            TensorContract,
            select_streaming_softmax_schedule,
            solve_optimal_attention_domains,
            solve_optimal_gemm_domains,
        )

        target, abi_ver = self._resolve_target()
        new_nodes: list[IRNode] = []
        pack_cache: dict[tuple[Any, ...], tuple[str | None, ...]] = {}
        seq = 0
        rewrites = 0

        def _next_id() -> int:
            nonlocal seq
            seq += 1
            return seq

        def _val_is_bf16(nm: str | None) -> bool:
            return nm is not None and nm in graph.values and graph.values[nm].mg_dtype == MG_DTYPE_BF16

        def _val_is_f32(nm: str | None) -> bool:
            return nm is not None and nm in graph.values and graph.values[nm].mg_dtype == MG_DTYPE_F32

        def _ensure_perm_buf(perm: tuple[int, ...]) -> str | None:
            if not perm:
                return None
            pkey = ("__perm__", perm)
            if pkey in pack_cache:
                return pack_cache[pkey][0]
            pid = _next_id()
            pnm = f"__td_perm_{pid}"
            graph.values[pnm] = IRValue(
                pnm, (len(perm),), MG_DTYPE_I32, len(perm) * 4,
                buf_kind=MG_BUF_WEIGHT, is_persistent=True, domain=DataDomain.WEIGHT,
            )
            pack_cache[pkey] = (pnm,)
            return pnm

        def _pack_operand(
            src_nm: str, pack_kind: str, rows: int, K: int, dom: MixedTensorDomain,
            *, k_bf16: int = 0, q_bits: int = 8, batch: int = 1, seq_len: int = 0,
            k_raw: int = 0, perm_indices: tuple[int, ...] = (),
        ) -> tuple[str | None, ...]:
            eff_k_raw = int(k_raw) if k_raw > 0 else int(K)
            key = (src_nm, pack_kind, rows, K, eff_k_raw, k_bf16, q_bits, batch, seq_len, perm_indices)
            if key in pack_cache:
                return pack_cache[key]
            pid = _next_id()
            perm_nm = _ensure_perm_buf(perm_indices)
            if pack_kind == "quant_row_i8":
                q_nm, s_nm = f"__td_i8_{pid}", f"__td_si8_{pid}"
                graph.values[q_nm] = IRValue(q_nm, (rows, K), MG_DTYPE_U32, rows * K, storage_codec=StorageCodec.HAD_INT8, codec_id="i8_sym", mixed_domain=dom)
                graph.values[s_nm] = IRValue(s_nm, (rows,), MG_DTYPE_F32, rows * 4)
                outs: tuple[str | None, ...] = (q_nm, s_nm)
            elif pack_kind == "quant_row_fp8":
                q_nm, s_nm = f"__td_fp8_{pid}", f"__td_sfp8_{pid}"
                graph.values[q_nm] = IRValue(q_nm, (rows, K), MG_DTYPE_U32, rows * K, storage_codec=StorageCodec.MXFP8, codec_id="fp8_e4m3", mixed_domain=dom)
                graph.values[s_nm] = IRValue(s_nm, (rows,), MG_DTYPE_F32, rows * 4)
                outs = (q_nm, s_nm)
            elif pack_kind == "quant_col_vt_fp8":
                q_nm, s_nm = f"__td_vfp8_{pid}", f"__td_svfp8_{pid}"
                graph.values[q_nm] = IRValue(q_nm, (batch, K, seq_len), MG_DTYPE_U32, batch * K * seq_len, storage_codec=StorageCodec.MXFP8, codec_id="fp8_e4m3", mixed_domain=dom)
                graph.values[s_nm] = IRValue(s_nm, (batch, K), MG_DTYPE_F32, batch * K * 4)
                outs = (q_nm, s_nm)
            elif pack_kind == "quant_tensor_fp8":
                q_nm, s_nm = f"__td_tfp8_{pid}", f"__td_stfp8_{pid}"
                graph.values[q_nm] = IRValue(q_nm, (rows, K), MG_DTYPE_U32, rows * K, storage_codec=StorageCodec.MXFP8, codec_id="fp8_e4m3", mixed_domain=dom)
                graph.values[s_nm] = IRValue(s_nm, (1,), MG_DTYPE_F32, 4)
                outs = (q_nm, s_nm)
            elif pack_kind == "pack_mixed_stratum":
                k_q = K - k_bf16
                lo_stride = (k_q // 2) if q_bits == 4 else k_q
                hi_nm, lo_nm, s_nm = f"__td_hi_{pid}", f"__td_lo_{pid}", f"__td_smx_{pid}"
                graph.values[hi_nm] = IRValue(hi_nm, (rows, k_bf16), MG_DTYPE_BF16, rows * k_bf16 * 2, mixed_domain=dom)
                graph.values[lo_nm] = IRValue(lo_nm, (rows, lo_stride), MG_DTYPE_U32, rows * lo_stride, storage_codec=StorageCodec.HAD_INT4 if q_bits == 4 else StorageCodec.HAD_INT8, codec_id="i4_sym" if q_bits == 4 else "i8_sym", mixed_domain=dom)
                graph.values[s_nm] = IRValue(s_nm, (rows,), MG_DTYPE_F32, rows * 4)
                outs = (hi_nm, lo_nm, s_nm)
            elif pack_kind == "pack_mixed_bf16_nvfp4":
                k_fp4 = K - k_bf16
                hi_nm: str | None = f"__td_hi_{pid}" if k_bf16 > 0 else None
                lo_nm, s_nm = f"__td_fp4_{pid}", f"__td_sfp4_{pid}"
                if hi_nm is not None:
                    graph.values[hi_nm] = IRValue(hi_nm, (rows, k_bf16), MG_DTYPE_BF16, rows * k_bf16 * 2, mixed_domain=dom)
                graph.values[lo_nm] = IRValue(lo_nm, (rows, k_fp4 // 2), MG_DTYPE_U32, rows * (k_fp4 // 2), storage_codec=StorageCodec.NVFP4, codec_id="nvfp4_e2m1", mixed_domain=dom)
                graph.values[s_nm] = IRValue(s_nm, (rows, k_fp4 // 16), MG_DTYPE_U32, rows * (k_fp4 // 16))
                outs = (hi_nm, lo_nm, s_nm)
            else:
                raise ValueError(f"Unknown pack_domain kind={pack_kind!r}")
            inps = [src_nm, perm_nm] if perm_nm is not None else [src_nm]
            new_nodes.append(IRNode(
                kind=MG_OP_AIR_KERNEL,
                mg_dtype=MG_DTYPE_U32,
                inputs=inps,
                outputs=list(outs),
                attrs={"pack_domain": {
                    "kind": pack_kind, "rows": rows, "K": K, "K_raw": eff_k_raw,
                    "k_bf16": k_bf16, "q_bits": q_bits, "batch": batch, "seq_len": seq_len,
                    "perm_indices": perm_indices, "perm_buf": perm_nm,
                }},
            ))
            pack_cache[key] = outs
            return outs

        _ACT_EW = {"silu": MG_EW_SILU, "gelu": MG_EW_GELU, "relu": MG_EW_RELU, "tanh": MG_EW_TANH}

        def _emit_trailing_epilogue(
            cur_nm: str, out_nm: str, M_i: int, N_i: int, *,
            bias_nm: str | None = None, accum_nm: str | None = None,
            alpha: float = 1.0, beta: float = 1.0,
            softcap: float = 0.0, act: str = "",
        ) -> list[IRNode]:
            steps: list[tuple[str, Any]] = []
            if abs(float(alpha) - 1.0) > 1e-7:
                steps.append(("scale", float(alpha)))
            if bias_nm is not None:
                steps.append(("bias", bias_nm))
            if accum_nm is not None:
                steps.append(("accum", (accum_nm, float(beta))))
            if float(softcap) > 0.0:
                steps.append(("softcap", float(softcap)))
            act_l = str(act or "").strip().lower()
            if act_l in _ACT_EW:
                steps.append(("act", _ACT_EW[act_l]))
            out_nodes: list[IRNode] = []
            numel = M_i * N_i
            for si, (sk, sv) in enumerate(steps):
                dst = out_nm if si == len(steps) - 1 else f"__td_ep_{_next_id()}"
                if dst != out_nm:
                    graph.values[dst] = IRValue(dst, (M_i, N_i), MG_DTYPE_BF16, numel * 2)
                if sk == "scale":
                    out_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [cur_nm, None], [dst], u=[numel, MG_EW_SCALE, 0, 0, 0, 0, 0, 0], f=[sv, 0.0, 0.0, 0.0]))
                elif sk == "bias":
                    out_nodes.append(IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, [cur_nm, sv], [dst], attrs={"bias_add": {"rows": M_i, "cols": N_i}}))
                elif sk == "accum":
                    ac_nm, b_sc = sv
                    if abs(b_sc - 1.0) > 1e-7:
                        sc_nm = f"__td_sc_{_next_id()}"
                        graph.values[sc_nm] = IRValue(sc_nm, (M_i, N_i), MG_DTYPE_BF16, numel * 2)
                        out_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [ac_nm, None], [sc_nm], u=[numel, MG_EW_SCALE, 0, 0, 0, 0, 0, 0], f=[b_sc, 0.0, 0.0, 0.0]))
                        ac_nm = sc_nm
                    out_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [cur_nm, ac_nm], [dst], u=[numel, MG_EW_ADD, 0, 0, 0, 0, 0, 0]))
                elif sk == "softcap":
                    out_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [cur_nm, None], [dst], u=[numel, MG_EW_SOFTCAP, 0, 0, 0, 0, 0, 0], f=[sv, 0.0, 0.0, 0.0]))
                elif sk == "act":
                    out_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [cur_nm, None], [dst], u=[numel, int(sv), 0, 0, 0, 0, 0, 0]))
                cur_nm = dst
            return out_nodes

        def _rewrite_contraction(
            ec: Any, a_nm: str, b_nm: str, c_nm: str | None, out_nm: str, op_snr: float, norms: Any,
            *, bias_nm: str | None = None,
        ) -> list[IRNode]:
            nonlocal rewrites
            M_i, N_i, K_raw = int(ec.M), int(ec.N), int(ec.K)
            is_2d_bf16 = (
                int(ec.total_batch) == 1
                and not ec.trans_a
                and not getattr(ec, "sym_upper_mirror", False)
                and _val_is_bf16(a_nm)
                and _val_is_bf16(b_nm)
            )
            eff_b_nm = b_nm
            eff_ec = ec
            pre_nodes: list[IRNode] = []
            # Decompose trans_b == False (B is [K, N]) via MG_OP_TRANSPOSE -> [N, K] so it gets full BlockSplit!
            if is_2d_bf16 and not ec.trans_b and K_raw >= 64:
                bt_key = ("__bt__", b_nm, K_raw, N_i)
                if bt_key in pack_cache:
                    eff_b_nm = pack_cache[bt_key][0]  # type: ignore[assignment]
                else:
                    bt_nm = f"__td_bt_{_next_id()}"
                    graph.values[bt_nm] = IRValue(bt_nm, (N_i, K_raw), MG_DTYPE_BF16, N_i * K_raw * 2, domain=graph.values[b_nm].domain)
                    pre_nodes.append(IRNode(MG_OP_TRANSPOSE, MG_DTYPE_BF16, [b_nm], [bt_nm], u=[K_raw, N_i, 1, 2, 1, 0, 0, 0]))
                    pack_cache[bt_key] = (bt_nm,)
                    eff_b_nm = bt_nm
                eff_ec = _dc_replace(ec, trans_b=True, stride_b_k=1, stride_b_n=K_raw)

            can_typed = is_2d_bf16 and eff_ec.trans_b and K_raw >= 64
            if eff_ec.a_domain is None or eff_ec.b_domain is None:
                ad, bd, _, _ = solve_optimal_gemm_domains(
                    K_raw, M_i, N_i, target=target, abi_version=abi_ver, min_snr_db=op_snr,
                    channel_norms=norms, can_mixed=can_typed, can_i8=can_typed, can_fp8=can_typed,
                    node_arch=self.node_arch,
                )
            else:
                ad, bd = eff_ec.a_domain, eff_ec.b_domain

            flav = ad.mma_flavor(bd)
            eff_alpha = float(eff_ec.epilogue.scale) * float(eff_ec.epilogue.scale_a)
            eff_beta = float(eff_ec.epilogue.scale_b) if float(eff_ec.epilogue.scale_b) != 0.0 else 1.0
            has_ep = (
                bias_nm is not None
                or c_nm is not None
                or bool(eff_ec.epilogue.act)
                or float(eff_ec.epilogue.softcap) != 0.0
                or abs(eff_alpha - 1.0) > 1e-7
            )
            if flav != "16@16_bf16" and can_typed:
                K_pad = int(ad.k_pad)
                core_out = f"__td_mm_{_next_id()}" if has_ep else out_nm
                if core_out != out_nm:
                    graph.values[core_out] = IRValue(core_out, (M_i, N_i), MG_DTYPE_BF16, M_i * N_i * 2)
                ec_clean = _dc_replace(
                    eff_ec, K=K_pad, stride_a_m=K_pad, stride_b_n=K_pad,
                    a_domain=ad, b_domain=bd, epilogue=EpilogueSpec(), accum_src=None,
                )
                perm = ad.perm_indices
                new_nodes.extend(pre_nodes)
                if flav in ("mixed_strata", "4@4_nvfp4"):
                    k_bf16 = sum(int(s.col_extent) for s in ad.strata if s.atom == TensorAtom.BF16)
                    if target == "sm120_sass":
                        ahi, alo, sa = _pack_operand(a_nm, "pack_mixed_bf16_nvfp4", M_i, K_pad, ad, k_bf16=k_bf16, k_raw=K_raw, perm_indices=perm)
                        bhi, blo, sb = _pack_operand(eff_b_nm, "pack_mixed_bf16_nvfp4", N_i, K_pad, bd, k_bf16=k_bf16, k_raw=K_raw, perm_indices=perm)
                    else:
                        b_is_i4 = any(s.atom == TensorAtom.INT4_SYM for s in bd.strata)
                        ahi, alo, sa = _pack_operand(a_nm, "pack_mixed_stratum", M_i, K_pad, ad, k_bf16=k_bf16, q_bits=8, k_raw=K_raw, perm_indices=perm)
                        bhi, blo, sb = _pack_operand(eff_b_nm, "pack_mixed_stratum", N_i, K_pad, bd, k_bf16=k_bf16, q_bits=4 if b_is_i4 else 8, k_raw=K_raw, perm_indices=perm)
                    mm_node = IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, [ahi, bhi, alo, blo, sa, sb], [core_out], attrs={"contract": ec_clean})
                elif flav == "8@8_i8" and target == "apple_air":
                    ai8, sa = _pack_operand(a_nm, "quant_row_i8", M_i, K_pad, ad, k_raw=K_raw, perm_indices=perm)
                    bi8, sb = _pack_operand(eff_b_nm, "quant_row_i8", N_i, K_pad, bd, k_raw=K_raw, perm_indices=perm)
                    mm_node = IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, [ai8, bi8, sa, sb], [core_out], attrs={"contract": ec_clean})
                elif flav == "8@8_fp8" and target == "sm120_sass":
                    af8, sa = _pack_operand(a_nm, "quant_tensor_fp8", M_i, K_pad, ad, k_raw=K_raw, perm_indices=perm)
                    bf8, sb = _pack_operand(eff_b_nm, "quant_tensor_fp8", N_i, K_pad, bd, k_raw=K_raw, perm_indices=perm)
                    mm_node = IRNode(
                        MG_OP_AIR_KERNEL, MG_DTYPE_BF16, [af8, bf8, sa, sb], [core_out],
                        attrs={"contract": _dc_replace(ec_clean, compute_atom=TensorAtom.FP8_E4M3)},
                    )
                else:
                    eff_out_dt = graph.values[out_nm].mg_dtype if out_nm in graph.values else MG_DTYPE_BF16
                    mm_node = IRNode(MG_OP_AIR_KERNEL, eff_out_dt, [a_nm, eff_b_nm], [core_out], attrs={"contract": ec_clean})
                rewrites += 1
                ep_nodes = _emit_trailing_epilogue(
                    core_out, out_nm, M_i, N_i,
                    bias_nm=bias_nm, accum_nm=c_nm,
                    alpha=eff_alpha, beta=eff_beta,
                    softcap=float(eff_ec.epilogue.softcap), act=eff_ec.epilogue.act,
                ) if has_ep else []
                return [mm_node, *ep_nodes]

            ec_typed = _dc_replace(ec, a_domain=ad, b_domain=bd)
            for nm, dm in ((a_nm, ad), (b_nm, bd)):
                if nm in graph.values:
                    graph.values[nm].mixed_domain = dm
            inps = [a_nm, b_nm] + ([c_nm] if c_nm is not None else [])
            rewrites += 1
            eff_out_dt = graph.values[out_nm].mg_dtype if out_nm in graph.values else MG_DTYPE_BF16
            mm_node = IRNode(MG_OP_AIR_KERNEL, eff_out_dt, inps, [out_nm if bias_nm is None else f"__td_mm_{_next_id()}"], attrs={"contract": ec_typed})
            if bias_nm is not None:
                core_out = mm_node.outputs[0]
                graph.values[core_out] = IRValue(core_out, (M_i, N_i), eff_out_dt, M_i * N_i * (4 if eff_out_dt == MG_DTYPE_F32 else 2))
                return [mm_node, *_emit_trailing_epilogue(core_out, out_nm, M_i, N_i, bias_nm=bias_nm)]
            return [mm_node]

        for node in graph.nodes:
            op_snr = float(node.attrs.get("min_snr_db", self.min_snr_db))
            norms = node.attrs.get("channel_norms")

            if node.kind == MG_OP_AIR_KERNEL and "streaming_softmax" in node.attrs:
                sc = node.attrs["streaming_softmax"]
                if sc.index_gather is not None:
                    new_nodes.append(node)
                    continue
                if sc.q_domain is None or sc.k_domain is None or sc.v_domain is None:
                    qd, kd, vd, _, _ = solve_optimal_attention_domains(
                        sc, target=target, abi_version=abi_ver, min_snr_db=op_snr,
                        channel_norms=norms, node_arch=self.node_arch,
                    )
                else:
                    qd, kd, vd = sc.q_domain, sc.k_domain, sc.v_domain
                sched = select_streaming_softmax_schedule(
                    sc, target=target, abi_version=abi_ver, min_snr_db=op_snr,
                    q_domain=qd, k_domain=kd, v_domain=vd, node_arch=self.node_arch,
                )
                node.attrs["streaming_softmax"] = _dc_replace(sc, q_domain=qd, k_domain=kd, v_domain=vd, schedule=sched)
                flav = qd.mma_flavor(kd)
                if flav == "8@8_fp8" and vd.is_uniform and vd.primary_atom == TensorAtom.FP8_E4M3:
                    flav = "8@8_fp8_full"
                if len(node.inputs) == 3 and _val_is_bf16(node.inputs[0]) and _val_is_bf16(node.inputs[1]):
                    q_nm, k_nm, v_nm = node.inputs[0], node.inputs[1], node.inputs[2]
                    q_rows = int(sc.total_batch) * int(sc.Q_len)
                    k_rows = int(sc.total_batch) * int(sc.KV_len)
                    dk = int(sc.D_k)
                    if flav == "8@8_i8":
                        qi8, sq = _pack_operand(q_nm, "quant_row_i8", q_rows, dk, qd)
                        ki8, sk = _pack_operand(k_nm, "quant_row_i8", k_rows, dk, kd)
                        node.inputs = [qi8, ki8, v_nm, sq, sk]
                    elif flav == "8@8_fp8_full":
                        qf8, sq = _pack_operand(q_nm, "quant_row_fp8", q_rows, dk, qd)
                        kf8, sk = _pack_operand(k_nm, "quant_row_fp8", k_rows, dk, kd)
                        vf8, sv = _pack_operand(v_nm, "quant_col_vt_fp8", int(sc.total_batch) * int(sc.D_v), int(sc.D_v), vd, batch=int(sc.total_batch), seq_len=int(sc.KV_len))
                        node.inputs = [qf8, kf8, vf8, sq, sk, sv]
                    elif flav == "8@8_fp8":
                        qf8, sq = _pack_operand(q_nm, "quant_row_fp8", q_rows, dk, qd)
                        kf8, sk = _pack_operand(k_nm, "quant_row_fp8", k_rows, dk, kd)
                        node.inputs = [qf8, kf8, v_nm, sq, sk]
                    elif flav in ("4@4_nvfp4", "mixed_strata"):
                        d_bf16 = sum(int(s.col_extent) for s in qd.strata if s.atom == TensorAtom.BF16)
                        qhi, qlo, sq = _pack_operand(q_nm, "pack_mixed_bf16_nvfp4", q_rows, dk, qd, k_bf16=d_bf16, perm_indices=qd.perm_indices)
                        khi, klo, sk = _pack_operand(k_nm, "pack_mixed_bf16_nvfp4", k_rows, dk, kd, k_bf16=d_bf16, perm_indices=kd.perm_indices)
                        node.inputs = [qhi, khi, qlo, klo, sq, sk, v_nm]
                    else:
                        for nm, dm in ((q_nm, qd), (k_nm, kd), (v_nm, vd)):
                            if nm in graph.values:
                                graph.values[nm].mixed_domain = dm
                rewrites += 1
                new_nodes.append(node)

            elif node.kind == MG_OP_AIR_KERNEL and "contract" in node.attrs:
                ec = node.attrs["contract"]
                c_nm = ec.accum_src if ec.accum_src else (node.inputs[2] if len(node.inputs) > 2 else None)
                new_nodes.extend(_rewrite_contraction(ec, node.inputs[0], node.inputs[1], c_nm, node.outputs[0], op_snr, norms))

            elif node.kind == MG_OP_AIR_KERNEL and "dual_contract_act" in node.attrs:
                du = node.attrs["dual_contract_act"]
                M_i, N_i, K_i = int(du.M), int(du.N), int(du.K)
                can_low = du.trans_b_g and du.trans_b_u and K_i >= 64 and _val_is_bf16(node.inputs[0]) and _val_is_bf16(node.inputs[1]) and _val_is_bf16(node.inputs[2])
                if du.x_domain is None or du.wg_domain is None or du.wu_domain is None:
                    xd, wd, _, _ = solve_optimal_gemm_domains(
                        K_i, M_i, N_i, target=target, abi_version=abi_ver, min_snr_db=op_snr,
                        channel_norms=norms, can_mixed=can_low, can_i8=can_low, can_fp8=can_low,
                        node_arch=self.node_arch,
                    )
                else:
                    xd, wd = du.x_domain, du.wg_domain
                flav = xd.mma_flavor(wd)
                if flav != "16@16_bf16" and can_low:
                    x_nm, wg_nm, wu_nm = node.inputs[0], node.inputs[1], node.inputs[2]
                    out_nm = node.outputs[0]
                    pid = _next_id()
                    g_nm, ga_nm, u_nm = f"__td_dug_{pid}", f"__td_duga_{pid}", f"__td_duu_{pid}"
                    for tnm in (g_nm, ga_nm, u_nm):
                        graph.values[tnm] = IRValue(tnm, (M_i, N_i), MG_DTYPE_BF16, M_i * N_i * 2)
                    base_ec = TensorContract.from_matmul((M_i, K_i), (N_i, K_i), trans_b=True, a_domain=xd, b_domain=wd)
                    new_nodes.extend(_rewrite_contraction(base_ec, x_nm, wg_nm, None, g_nm, op_snr, norms))
                    new_nodes.extend(_rewrite_contraction(base_ec, x_nm, wu_nm, None, u_nm, op_snr, norms))
                    ew_act = MG_EW_SILU if int(du.act_kind) == 1 else MG_EW_GELU
                    new_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [g_nm, None], [ga_nm], u=[M_i * N_i, ew_act, 0, 0, 0, 0, 0, 0]))
                    new_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [ga_nm, u_nm], [out_nm], u=[M_i * N_i, MG_EW_MUL, 0, 0, 0, 0, 0, 0]))
                else:
                    node.attrs["dual_contract_act"] = _dc_replace(du, x_domain=xd, wg_domain=wd, wu_domain=wd)
                    for nm, dm in ((node.inputs[0], xd), (node.inputs[1], wd), (node.inputs[2], wd)):
                        if nm in graph.values:
                            graph.values[nm].mixed_domain = dm
                    rewrites += 1
                    new_nodes.append(node)

            elif node.kind == MG_OP_GATE_UP_ACT:
                M_i, N_i, K_i, act_k = int(node.u[0]), int(node.u[1]), int(node.u[2]), int(node.u[3])
                can_low = K_i >= 64 and _val_is_bf16(node.inputs[0]) and _val_is_bf16(node.inputs[1]) and _val_is_bf16(node.inputs[2])
                xd, wd, _, _ = solve_optimal_gemm_domains(
                    K_i, M_i, N_i, target=target, abi_version=abi_ver, min_snr_db=op_snr,
                    channel_norms=norms, can_mixed=can_low, can_i8=can_low, can_fp8=can_low,
                    node_arch=self.node_arch,
                )
                if xd.mma_flavor(wd) != "16@16_bf16" and can_low:
                    x_nm, wg_nm, wu_nm = node.inputs[0], node.inputs[1], node.inputs[2]
                    out_nm = node.outputs[0]
                    pid = _next_id()
                    g_nm, ga_nm, u_nm = f"__td_gug_{pid}", f"__td_guga_{pid}", f"__td_guu_{pid}"
                    for tnm in (g_nm, ga_nm, u_nm):
                        graph.values[tnm] = IRValue(tnm, (M_i, N_i), MG_DTYPE_BF16, M_i * N_i * 2)
                    base_ec = TensorContract.from_matmul((M_i, K_i), (N_i, K_i), trans_b=True, a_domain=xd, b_domain=wd)
                    new_nodes.extend(_rewrite_contraction(base_ec, x_nm, wg_nm, None, g_nm, op_snr, norms))
                    new_nodes.extend(_rewrite_contraction(base_ec, x_nm, wu_nm, None, u_nm, op_snr, norms))
                    ew_act = MG_EW_SILU if act_k == 1 else MG_EW_GELU
                    new_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [g_nm, None], [ga_nm], u=[M_i * N_i, ew_act, 0, 0, 0, 0, 0, 0]))
                    new_nodes.append(IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [ga_nm, u_nm], [out_nm], u=[M_i * N_i, MG_EW_MUL, 0, 0, 0, 0, 0, 0]))
                else:
                    node.attrs["linear_domain"] = (xd, wd)
                    rewrites += 1
                    new_nodes.append(node)

            elif node.kind in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH):
                M_i, N_i, K_i = int(node.u[0]), int(node.u[1]), int(node.u[2])
                is_lin_pub = (node.kind == MG_OP_LINEAR_PUBLISH)
                bias_nm = None if is_lin_pub else (node.inputs[2] if (len(node.inputs) > 2 and node.inputs[2] is not None) else None)
                softcap = float(node.f[0]) if node.f else 0.0
                accum_nm = None if is_lin_pub else (node.outputs[0] if int(node.u[3]) != 0 else None)
                if K_i >= 64 and _val_is_bf16(node.inputs[0]) and _val_is_bf16(node.inputs[1]):
                    # Uniform typed lowering for BOTH MG_OP_LINEAR and MG_OP_LINEAR_PUBLISH:
                    # transfer any crossing_spec onto its downstream crossing op (published=0) so
                    # row-parallel TP GEMMs go through the exact same typed I8/Mixed/AIR pipeline!
                    if is_lin_pub and node.crossing_spec is not None and node.outputs:
                        out_val = node.outputs[0]
                        for cand in graph.nodes:
                            if (
                                cand.kind in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_CROSSING_SUM_SCONV)
                                and cand.inputs
                                and cand.inputs[0] == out_val
                            ):
                                if cand.crossing_spec is None:
                                    cand.crossing_spec = node.crossing_spec
                                cand.u[3] = 0  # consumer publishes via zero-copy /mesh0 or packed wire
                                break
                    ec_lin = TensorContract.from_matmul(
                        (M_i, K_i), (N_i, K_i), trans_b=True, epilogue=EpilogueSpec(softcap=softcap)
                    )
                    new_nodes.extend(_rewrite_contraction(
                        ec_lin, node.inputs[0], node.inputs[1], accum_nm, node.outputs[0], op_snr, norms,
                        bias_nm=bias_nm,
                    ))
                elif K_i >= 16 and _val_is_f32(node.inputs[0]) and _val_is_f32(node.inputs[1]) and bias_nm is None and accum_nm is None:
                    if is_lin_pub and node.crossing_spec is not None and node.outputs:
                        out_val = node.outputs[0]
                        for cand in graph.nodes:
                            if (
                                cand.kind in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_CROSSING_SUM_SCONV)
                                and cand.inputs
                                and cand.inputs[0] == out_val
                            ):
                                if cand.crossing_spec is None:
                                    cand.crossing_spec = node.crossing_spec
                                cand.u[3] = 0
                                break
                    f32_dom = MixedTensorDomain.uniform(max(1, K_i), TensorAtom.FP32)
                    ec_lin = TensorContract.from_matmul(
                        (M_i, K_i), (N_i, K_i), trans_b=True, epilogue=EpilogueSpec(softcap=softcap),
                        a_domain=f32_dom, b_domain=f32_dom,
                    )
                    new_nodes.append(IRNode(
                        kind=MG_OP_AIR_KERNEL,
                        mg_dtype=MG_DTYPE_F32,
                        inputs=[node.inputs[0], node.inputs[1]],
                        outputs=[node.outputs[0]],
                        attrs={"contract": ec_lin},
                    ))
                    rewrites += 1
                else:
                    bf = MixedTensorDomain.uniform(max(1, K_i), TensorAtom.BF16)
                    node.attrs["linear_domain"] = (bf, bf)
                    new_nodes.append(node)

            else:
                new_nodes.append(node)

        graph.nodes = new_nodes
        graph.pass_log.append(f"PassSynthesizeBlockSplitDomains(target={target},rewrites={rewrites},packs={len(pack_cache)})")
        return rewrites


class PassFuseProducerPackDomain:
    """Middle Dataflow Pass: Fuse single-consumer ``RMSNorm`` and ``SiLU/GeLU * Mul`` producers
    directly into ``pack_domain`` so intermediate BF16 tensors never roundtrip through HBM."""

    _FUSABLE_PACKS = frozenset({
        "quant_row_i8", "quant_row_fp8", "quant_tensor_fp8",
        "pack_mixed_stratum", "pack_mixed_bf16_nvfp4",
    })

    def run(self, graph: MeshIRGraph) -> int:
        # Count every consumer of every IRValue across all nodes.
        use_count: dict[str, int] = {}
        for nd in graph.nodes:
            for inp in nd.inputs:
                if inp is not None:
                    use_count[inp] = use_count.get(inp, 0) + 1

        def _is_ephemeral_single_use(nm: str | None) -> bool:
            if nm is None or nm not in graph.values:
                return False
            v = graph.values[nm]
            return (not v.is_persistent) and (v.buf_kind != MG_BUF_STATE) and use_count.get(nm, 0) == 1

        # Build producer index: value_name -> node index
        prod_idx: dict[str, int] = {}
        for i, nd in enumerate(graph.nodes):
            for o in nd.outputs:
                if o is not None:
                    prod_idx[o] = i

        dead_indices: set[int] = set()
        replacements: dict[int, IRNode] = {}
        fused_rms = 0
        fused_act = 0

        for i, nd in enumerate(graph.nodes):
            if nd.kind != MG_OP_AIR_KERNEL or "pack_domain" not in nd.attrs:
                continue
            ps = nd.attrs["pack_domain"]
            if ps.get("kind") not in self._FUSABLE_PACKS:
                continue
            src_nm = nd.inputs[0] if nd.inputs else None
            if not _is_ephemeral_single_use(src_nm) or src_nm not in prod_idx:
                continue
            pi = prod_idx[src_nm]
            if pi in dead_indices or pi in replacements:
                continue
            pnode = graph.nodes[pi]
            perm_nm = nd.inputs[1] if len(nd.inputs) > 1 else None

            # Pattern A: MG_OP_RMS_NORM(x, None, w, None, None) -> y -> pack_domain(y)
            if (
                pnode.kind == MG_OP_RMS_NORM
                and pnode.mg_dtype == MG_DTYPE_BF16
                and (len(pnode.inputs) < 2 or pnode.inputs[1] is None)
                and (len(pnode.inputs) < 4 or pnode.inputs[3] is None)
                and (len(pnode.outputs) < 2 or pnode.outputs[1] is None)
                and int(pnode.u[0]) == int(ps["rows"])
                and int(pnode.u[1]) == int(ps.get("K_raw", ps["K"]))
            ):
                x_nm = pnode.inputs[0]
                w_nm = pnode.inputs[2] if len(pnode.inputs) > 2 else None
                if x_nm is not None and x_nm in graph.values and graph.values[x_nm].mg_dtype == MG_DTYPE_BF16:
                    w_is_f32 = (w_nm is not None and w_nm in graph.values and graph.values[w_nm].mg_dtype == MG_DTYPE_F32)
                    eps = float(pnode.f[0]) if pnode.f and float(pnode.f[0]) > 0.0 else 1e-6
                    add_one = 1 if bool(pnode.attrs.get("gemma_offset", False)) else 0
                    dead_indices.add(pi)
                    replacements[i] = IRNode(
                        kind=MG_OP_AIR_KERNEL,
                        mg_dtype=MG_DTYPE_U32,
                        inputs=[x_nm, w_nm, perm_nm],
                        outputs=list(nd.outputs),
                        attrs={"rmsnorm_pack_domain": {
                            **ps, "eps": eps, "add_one": add_one, "w_is_f32": w_is_f32,
                        }},
                    )
                    fused_rms += 1
                    continue

            # Pattern B: SILU/GELU(g) -> ga; MUL(ga, u) -> y -> pack_domain(y)
            if (
                pnode.kind == MG_OP_ELEMENTWISE
                and pnode.mg_dtype == MG_DTYPE_BF16
                and int(pnode.u[1]) == MG_EW_MUL
                and len(pnode.inputs) >= 2
                and pnode.inputs[0] is not None
                and pnode.inputs[1] is not None
                and int(pnode.u[0]) == int(ps["rows"]) * int(ps.get("K_raw", ps["K"]))
            ):
                m_a, m_b = pnode.inputs[0], pnode.inputs[1]
                act_idx: int | None = None
                g_nm: str | None = None
                u_nm: str | None = None
                act_kind = -1
                for cand_act, cand_other in ((m_a, m_b), (m_b, m_a)):
                    if _is_ephemeral_single_use(cand_act) and cand_act in prod_idx:
                        ai = prod_idx[cand_act]
                        if ai not in dead_indices and ai not in replacements:
                            anode = graph.nodes[ai]
                            if (
                                anode.kind == MG_OP_ELEMENTWISE
                                and anode.mg_dtype == MG_DTYPE_BF16
                                and int(anode.u[1]) in (MG_EW_SILU, MG_EW_GELU)
                                and int(anode.u[0]) == int(pnode.u[0])
                                and anode.inputs
                                and anode.inputs[0] is not None
                            ):
                                act_idx = ai
                                g_nm = anode.inputs[0]
                                u_nm = cand_other
                                act_kind = 1 if int(anode.u[1]) == MG_EW_SILU else 0
                                break
                if act_idx is not None and g_nm is not None and u_nm is not None:
                    dead_indices.add(act_idx)
                    dead_indices.add(pi)
                    replacements[i] = IRNode(
                        kind=MG_OP_AIR_KERNEL,
                        mg_dtype=MG_DTYPE_U32,
                        inputs=[g_nm, u_nm, perm_nm],
                        outputs=list(nd.outputs),
                        attrs={"act_mul_pack_domain": {**ps, "act_kind": act_kind}},
                    )
                    fused_act += 1

        if dead_indices:
            new_nodes: list[IRNode] = []
            for i, nd in enumerate(graph.nodes):
                if i in dead_indices:
                    continue
                new_nodes.append(replacements.get(i, nd))
            graph.nodes = new_nodes
        graph.pass_log.append(f"PassFuseProducerPackDomain(rmsnorm={fused_rms},act_mul={fused_act})")
        return fused_rms + fused_act


class PassVerifyTypedDomains:
    """Transform 2 (Late): Structural Typed-Domain Verification (zero solver calls, zero stickers).

    Verifies that every contraction reaching backend lowering physically carries
    typed input buffers matching its solved ``MixedTensorDomain``.
    """

    def run(self, graph: MeshIRGraph) -> int:
        from .contract_ir import TensorAtom

        checked = 0
        for idx, node in enumerate(graph.nodes):
            if node.kind == MG_OP_AIR_KERNEL and "streaming_softmax" in node.attrs:
                sc = node.attrs["streaming_softmax"]
                if sc.index_gather is not None:
                    continue
                if sc.q_domain is None or sc.k_domain is None or sc.v_domain is None or sc.schedule is None:
                    raise TypeError(f"Node #{idx}: untyped streaming_softmax reached late lowering")
                flav = sc.q_domain.mma_flavor(sc.k_domain)
                if flav == "8@8_fp8" and sc.v_domain.is_uniform and sc.v_domain.primary_atom == TensorAtom.FP8_E4M3:
                    flav = "8@8_fp8_full"
                expected = {"16@16_bf16": 3, "8@8_i8": 5, "8@8_fp8": 5, "8@8_fp8_full": 6, "4@4_nvfp4": 7, "mixed_strata": 7}[flav]
                if len(node.inputs) != expected:
                    raise TypeError(f"Node #{idx}: streaming_softmax({flav}) expected {expected} typed inputs, got {len(node.inputs)}")
                checked += 1
            elif node.kind == MG_OP_AIR_KERNEL and "contract" in node.attrs:
                ec = node.attrs["contract"]
                if ec.a_domain is None or ec.b_domain is None:
                    raise TypeError(f"Node #{idx}: untyped TensorContract reached late lowering")
                flav = ec.a_domain.mma_flavor(ec.b_domain)
                if flav in ("mixed_strata", "4@4_nvfp4") and len(node.inputs) != 6:
                    raise TypeError(f"Node #{idx}: contract({flav}) expected 6 typed inputs, got {len(node.inputs)}")
                if flav == "8@8_i8" and len(node.inputs) != 4:
                    raise TypeError(f"Node #{idx}: contract(8@8_i8) expected 4 typed inputs, got {len(node.inputs)}")
                if flav == "8@8_fp8" and len(node.inputs) < 4:
                    raise TypeError(f"Node #{idx}: contract(8@8_fp8) expected >=4 typed inputs, got {len(node.inputs)}")
                checked += 1
            elif node.kind == MG_OP_AIR_KERNEL and "dual_contract_act" in node.attrs:
                du = node.attrs["dual_contract_act"]
                if du.x_domain is None or du.wg_domain is None or du.x_domain.mma_flavor(du.wg_domain) != "16@16_bf16":
                    raise TypeError(f"Node #{idx}: non-BF16 or untyped dual_contract_act survived into late lowering")
                checked += 1
            elif node.kind in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH, MG_OP_GATE_UP_ACT):
                if "linear_domain" not in node.attrs:
                    raise TypeError(f"Node #{idx}: untyped {node.kind} reached late lowering")
                checked += 1
        graph.pass_log.append(f"PassVerifyTypedDomains(checked={checked})")
        return checked


class PassSolveHardwareSchedule:
    """Unified ``NodeArch``-driven hardware scheduling pass combining ExecCodomain selection,
    HardwareTileAlgebra factorization/zero-pad cancellation, and ``derive_split_k`` occupancy."""

    def __init__(
        self,
        *,
        node_arch: str | NodeArch | None = None,
        node: str | NodeArch | None = None,
        registry: tuple[AS5KernelSpec, ...] | None = None,
        tile_algebra: Any = None,
    ) -> None:
        from .hardware_model import derive_split_k
        from .tile_algebra import tile_algebra_for_target

        self._derive_split_k = derive_split_k
        eff_node = node if node is not None else node_arch
        eff_registry = _resolve_kernel_registry(registry, eff_node)
        self.arch = _resolve_node_arch_for_schedule(eff_node, eff_registry)
        self.algebra = (
            tile_algebra_for_target(self.arch)
            if tile_algebra is None
            else tile_algebra_for_target(tile_algebra)
        )

    def run(self, graph: MeshIRGraph) -> int:
        from .tile_monoid_ir import (
            compile_tile_monoid_program,
            lift_contract_to_tile_ir,
            lift_streaming_softmax_to_tile_ir,
        )

        PassSelectExecCodomain(node_arch=self.arch).run(graph)
        PassTileAlgebraify(self.algebra).run(graph)
        scheduled = 0
        for nd in graph.nodes:
            k = int(nd.kind)
            if k == MG_OP_AIR_KERNEL and "contract" in nd.attrs:
                c = nd.attrs["contract"]
                prog = compile_tile_monoid_program(lift_contract_to_tile_ir(c), self.arch)
                nd.attrs["tile_program"] = prog
                nd.attrs["split_k"] = int(prog.fold.split_factor)
                nd.attrs["split_kv"] = 1
                nd.attrs["k_padded"] = int(prog.k)
                scheduled += 1
            elif k == MG_OP_AIR_KERNEL and "streaming_softmax" in nd.attrs:
                sc = nd.attrs["streaming_softmax"]
                prog = compile_tile_monoid_program(lift_streaming_softmax_to_tile_ir(sc), self.arch)
                nd.attrs["tile_program"] = prog
                nd.attrs["split_kv"] = int(prog.fold.split_factor)
                nd.attrs["split_k"] = 1
                nd.attrs["k_padded"] = ((int(sc.D_k) + 63) // 64) * 64 if (int(sc.D_k) % 64) != 0 else int(sc.D_k)
                scheduled += 1
            elif k in (MG_OP_KV_SDPA_DECODE, MG_OP_DRAFT_GATHER_GQA_FWD):
                tb = max(1, int(nd.u[0])) * max(1, int(nd.u[1] if k == MG_OP_KV_SDPA_DECODE else nd.u[2]))
                seq_l = max(1, int(nd.u[4] if k == MG_OP_KV_SDPA_DECODE else nd.u[5]))
                nd.attrs["split_kv"] = self._derive_split_k(self.arch, base_ctas=tb, seq_len=seq_l, tile_k=128, max_splits=16, target_waves=2)
                scheduled += 1
            elif "tile_factorization" in nd.attrs:
                tf = nd.attrs["tile_factorization"]
                ka = int(tf.get("k_aligned", 0))
                mv = int(tf.get("m_valid", 1))
                tm = max(1, int(tf.get("tile_m", 32)))
                nt = max(1, int(tf.get("n_tiles_n", 1)))
                nd.attrs["k_padded"] = ka
                base_ctas = max(1, ((mv + tm - 1) // tm) * nt)
                nd.attrs["split_k"] = self._derive_split_k(self.arch, base_ctas=base_ctas, seq_len=ka, tile_k=256, max_splits=16 if self.arch.backend == "cuda_sm120" else 4, target_waves=2)
                nd.attrs["split_kv"] = 1
                scheduled += 1
        graph.pass_log.append(f"PassSolveHardwareSchedule(arch={self.arch.sku_id},scheduled={scheduled})")
        return scheduled


def _node_arch_from_air_cap(cap: Any) -> NodeArch:
    if cap is None:
        return M5_ULTRA_NODE
    sil = str(getattr(cap, "apple_silicon_capability", "") or getattr(cap, "key", "")).lower()
    if "m5_ultra" in sil:
        base = M5_ULTRA_NODE
    elif "m6" in sil:
        base = M6_NODE
    elif "m5" in sil:
        base = M5_MAX_NODE
    elif "m4" in sil or int(getattr(cap, "abi_version", 2)) < 2:
        base = M4_PRO_NODE
    else:
        base = M5_ULTRA_NODE
    det_cores = int(getattr(cap, "gpu_cores", 0) or 0)
    if det_cores > 0 and det_cores != base.total_cus and len(base.dies) > 0:
        per_die = max(1, det_cores // len(base.dies))
        rem = det_cores - per_die * len(base.dies)
        new_dies = tuple(
            replace(d, cus_per_die=per_die + (1 if i < rem else 0))
            for i, d in enumerate(base.dies)
        )
        return replace(base, dies=new_dies)
    return base


def _solve_air_tile_from_monoid(
    cap: Any,
    weight_kind: str,
    M: int,
    N: int,
    K: int,
) -> tuple[int, int, int, bool]:
    """Canonical Apple AIR MMA tile + Split-K solver derived from TileMonoidProgram."""
    from .contract_ir import MixedTensorDomain, TensorAtom, TensorContract
    from .tile_monoid_ir import compile_tile_monoid_program, lift_contract_to_tile_ir

    wk = str(weight_kind).lower()
    if wk in ("i8", "int8"):
        a_dom = MixedTensorDomain.uniform(int(K), TensorAtom.INT8_SYM, scale_group=-1)
        b_dom = MixedTensorDomain.uniform(int(K), TensorAtom.INT8_SYM, scale_group=-1)
    elif wk in ("i4_hw", "i4_fc", "i4"):
        a_dom = MixedTensorDomain.uniform(int(K), TensorAtom.INT8_SYM, scale_group=-1)
        b_dom = MixedTensorDomain.uniform(int(K), TensorAtom.INT4_SYM, scale_group=-1)
    else:
        a_dom = MixedTensorDomain.uniform(int(K), TensorAtom.BF16, scale_group=0)
        b_dom = MixedTensorDomain.uniform(int(K), TensorAtom.BF16, scale_group=0)
    c = TensorContract.from_matmul(
        (int(M), int(K)), (int(N), int(K)),
        trans_b=True, a_domain=a_dom, b_domain=b_dom,
    )
    prog = compile_tile_monoid_program(lift_contract_to_tile_ir(c), _node_arch_from_air_cap(cap))
    plan = prog.selected_plan
    assert plan is not None
    allow_128 = bool(cap.has_feature("allow_128x64_tile")) if cap is not None else False
    max_bm = 128 if allow_128 else 64
    bm = max(32, min(int(plan.bm), max_bm))
    bn = max(32, min(int(plan.bn), 64))
    if bm == 128 and bn == 64:
        nsg = 4
    else:
        bm = min(bm, 64)
        nsg = max(1, (bm // 32) * (bn // 32))
    use_ks4 = (int(prog.fold.split_factor) > 1) and (str(plan.exec_mode) != "gemv")
    return bm, bn, nsg, use_ks4


def _resolve_node_arch_for_schedule(
    node_arch: str | NodeArch | None,
    registry: tuple[AS5KernelSpec, ...] | None = None,
) -> NodeArch:
    if isinstance(node_arch, NodeArch):
        return node_arch
    first_reg = str(registry[0].name).lower() if registry else ""
    if registry is SM120_RTX5090_REGISTRY or "sm120" in first_reg or any(
        tok in str(node_arch or "").lower() for tok in ("rtx", "5090", "sm120", "blackwell", "cuda")
    ):
        return RTX_5090_NODE
    if isinstance(node_arch, str) and node_arch.strip():
        try:
            return get_node_arch(node_arch)
        except KeyError:
            pass
    if "m4pro" in first_reg or "m4_pro" in first_reg:
        return M4_PRO_NODE
    if first_reg and not first_reg.startswith("m5ultra") and not first_reg.startswith("m5_ultra"):
        if first_reg.startswith("m5_max") or first_reg == "bf16":
            return M5_MAX_NODE
    return M5_ULTRA_NODE


def run_numerics_ir_pipeline(
    graph: MeshIRGraph,
    *,
    kurtosis_threshold: float = 12.0,
    min_snr_db: float = 28.0,
    tp_size: int = 1,
    tp_rank: int = 0,
    registry: tuple[AS5KernelSpec, ...] | None = None,
    tile_algebra: Any = None,
    node_arch: str | NodeArch | None = None,
    node: str | NodeArch | None = None,
    enable_auto_residual_carry: bool = False,
    allow_air_kernels: bool = True,
) -> MeshIRGraph:
    """Run the complete two-transform typed numerics IR optimization pipeline."""
    eff_node = node if node is not None else node_arch
    eff_registry = _resolve_kernel_registry(registry, eff_node)
    # Stage 1: Front-end codec lowering & structural contraction fusion
    PassLowerCodecExpr().run(graph)
    PassAutoBlockSplitLinear(
        kurtosis_threshold=kurtosis_threshold,
        min_snr_db=min_snr_db,
        tp_size=tp_size,
        tp_rank=tp_rank,
        registry=eff_registry,
        node=eff_node,
    ).run(graph)
    if allow_air_kernels:
        PassFuseContractionChains().run(graph)

        # Transform 1 (Early): Unified BlockSplit Domain Synthesis & Typed Graph Rewrite
        PassSynthesizeBlockSplitDomains(
            min_snr_db=min_snr_db,
            registry=eff_registry,
            node_arch=eff_node,
        ).run(graph)

        # Re-run structural contraction fusion now that MG_OP_LINEAR -> MG_OP_AIR_KERNEL("contract")
        PassFuseContractionChains().run(graph)

        # Middle dataflow passes operating ON the typed BlockSplit IR graph
        PassFuseProducerPackDomain().run(graph)
    else:
        from .contract_ir import MixedTensorDomain, TensorAtom

        for nd in graph.nodes:
            if nd.kind in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH, MG_OP_GATE_UP_ACT) and "linear_domain" not in nd.attrs:
                k_d = max(1, int(nd.u[2])) if len(nd.u) > 2 else 1
                bf = MixedTensorDomain.uniform(k_d, TensorAtom.BF16)
                nd.attrs["linear_domain"] = (bf, bf)
    PassRewriteRecurrentCarry(enable_auto_residual_chains=enable_auto_residual_carry).run(graph)
    PassTypeRecurrentCodecs().run(graph)
    PassHoistOrthoBasisTransforms(node_arch=eff_node).run(graph)
    PassFuseWcodecResidualAdd().run(graph)
    PassCancelOrthogonalTransforms().run(graph)
    PassCSEAndFuseNormPairCat(node_arch=eff_node).run(graph)
    PassFuseSoftcapAndActivations().run(graph)
    PassCollapseAppendAndCopyBisim().run(graph)
    PassBridgeTypedBisimRewrites().run(graph)
    PassSolveHardwareSchedule(node_arch=eff_node, registry=eff_registry, tile_algebra=tile_algebra).run(graph)

    # Transform 2 (Late): Structural Typed-Domain Verification before backend codegen
    PassVerifyTypedDomains().run(graph)

    PassHoistTransientBuffers().run(graph)
    PassBuildPartialOrderAndEffects().run(graph)
    return graph


solve_numerics_plan = run_numerics_ir_pipeline


from .compiled_plan import (  # noqa: E402, F401
    CompiledOpPlan,
    EntrypointKind,
    ScopedWorkspaceOwner,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
    build_compiled_op_plan,
)
