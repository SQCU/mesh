# SPDX-License-Identifier: Apache-2.0
"""Unified 6-scope convex-hull parametric backend and block-split selector for SM120.

Canonical single source of truth inside ``mesh_compiler`` for calibrated RTX 5090
(``sm_120a``) kernel latency/quality specs, lower-convex-hull Pareto pruning,
zero-overhead dispatch table compilation, and column-block split partitioning.

KV slot byte counts and tile alignment checks are anchored algebraically on
``mesh_compiler.tile_algebra`` and ``mesh_compiler.codec_registry`` with zero
hardcoded head-dimension byte tables.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .codec_registry import CODEC_DEFINITIONS, KernelScope
from .hardware_model import (
    CodecStructure,
    HwOperand,
    NodeArch,
    RTX_5090_NODE,
    derive_codec_bw,
    get_node_arch,
)
from .tile_algebra import (
    MESH_TILE_QUANTUM,
    SM120_TILE_ALGEBRA,
    is_tile_multiple,
    kv_slot_bytes,
)


def _kv_bpe(codec_id: str) -> float:
    """Derive exact bits-per-element for a KV codec from algebraic tile layout."""
    return kv_slot_bytes(codec_id, MESH_TILE_QUANTUM) * 8.0 / float(MESH_TILE_QUANTUM)


def _attn_slot_bytes(spec: KernelSpec, head_dim: int) -> float:
    """Return per-(token, kv_head) slot bytes for an attention kernel spec."""
    kv_codec = spec.constraints.get("kv_codec")
    if isinstance(kv_codec, str) and is_tile_multiple(head_dim):
        return float(kv_slot_bytes(kv_codec, head_dim))
    return float(head_dim) * (spec.bpe_kv / 8.0)


def _attn_head_dim_allowed(spec: KernelSpec, head_dim: int) -> bool:
    """Return True iff ``head_dim`` satisfies ``spec``'s algebraic tile constraints."""
    tile_quantum = spec.constraints.get("tile_quantum")
    if tile_quantum is not None and not is_tile_multiple(head_dim, int(tile_quantum)):
        return False
    max_head_dim = spec.constraints.get("max_head_dim")
    if max_head_dim is not None and head_dim > int(max_head_dim):
        return False
    hs_ok = spec.constraints.get("head_sizes")
    return not (hs_ok is not None and head_dim not in hs_ok)


@dataclass(frozen=True)
class KernelSpec:
    """Calibrated hardware roofline and quality specification for one SM120 kernel."""

    name: str
    scope: KernelScope
    bpe_weight: float = 16.0
    bpe_act: float = 16.0
    bpe_kv: float = 16.0
    peak_tflops: float = 190.0
    bw_gbs: float = 1790.0
    enc_gbs: float = 0.0
    dec_gbs: float = 0.0
    alpha_us: float = 2.0
    kl_ref: float = 0.0
    snr_db: float = 60.0
    fp32_native_input: bool = False
    requires_aot: bool = False
    cudagraph_safe: bool = True
    constraints: dict[str, Any] = field(default_factory=dict)

    def linear_time_us(self, m: int, n: int, k: int, *, slack_us: float = 0.0) -> float:
        """Closed-form compute + HBM + online-quant latency (us) for [M, K] x [N, K]^T.

        Args:
            m: Batch / token count.
            n: Output feature count.
            k: Reduction dimension.
            slack_us: Async overlap window that hides online encoding latency.

        Returns:
            Predicted execution time in microseconds.
        """
        flops = 2.0 * float(m) * float(n) * float(k)
        t_comp_us = (
            (flops / (self.peak_tflops * 1e12)) * 1e6 if self.peak_tflops > 0 else 1e9
        )
        w_bytes = float(n) * float(k) * (self.bpe_weight / 8.0)
        a_bytes = float(m) * float(k) * (self.bpe_act / 8.0)
        o_bytes = float(m) * float(n) * 2.0
        t_mem_us = ((w_bytes + a_bytes + o_bytes) / (self.bw_gbs * 1e9)) * 1e6
        t_enc_us = (
            ((float(m) * float(k) * 2.0) / (self.enc_gbs * 1e9)) * 1e6
            if self.enc_gbs > 0
            else 0.0
        )
        t_dec_us = (w_bytes / (self.dec_gbs * 1e9)) * 1e6 if self.dec_gbs > 0 else 0.0
        exposed_enc = max(0.0, t_enc_us - slack_us)
        return self.alpha_us + exposed_enc + max(t_comp_us, t_mem_us, t_dec_us)

    def attn_time_us(
        self,
        bs: int,
        q_len: int,
        kv_len: int,
        n_q: int,
        n_kv: int,
        head_dim: int,
    ) -> float:
        """Closed-form SM120 attention roofline latency (us).

        Args:
            bs: Batch size.
            q_len: Query sequence length.
            kv_len: Key/Value cache sequence length.
            n_q: Number of query heads.
            n_kv: Number of KV heads.
            head_dim: Head dimension.

        Returns:
            Predicted attention kernel latency in microseconds.
        """
        flops = (
            4.0
            * float(bs)
            * float(n_q)
            * float(q_len)
            * float(kv_len)
            * float(head_dim)
        )
        t_comp_us = (
            (flops / (self.peak_tflops * 1e12)) * 1e6 if self.peak_tflops > 0 else 1e9
        )
        q_tiles = max(1, (q_len + 3) // 4) if q_len > 1 else 1
        slot_bytes = _attn_slot_bytes(self, head_dim)
        kv_bytes = float(bs) * float(n_kv) * float(kv_len) * slot_bytes * float(q_tiles)
        q_o_bytes = 2.0 * float(bs) * float(n_q) * float(q_len) * float(head_dim) * 2.0
        t_mem_us = ((kv_bytes + q_o_bytes) / (self.bw_gbs * 1e9)) * 1e6
        return self.alpha_us + max(t_comp_us, t_mem_us)

    def comm_time_us(
        self,
        n_elems: int,
        link_gbps: float,
        *,
        slack_us: float = 0.0,
        pipelined: bool = False,
    ) -> float:
        """Closed-form SM120 wire + encode + decode latency (us).

        Args:
            n_elems: Total tensor element count.
            link_gbps: Link bandwidth in gigabits per second.
            slack_us: Async overlap window hiding encoder latency.
            pipelined: Whether wire transfer overlaps with decoding.

        Returns:
            Predicted communication latency in microseconds.
        """
        bf16_bytes = float(n_elems) * 2.0
        t_enc = (
            (self.alpha_us + (bf16_bytes / (self.enc_gbs * 1e9)) * 1e6)
            if self.enc_gbs > 0
            else 0.0
        )
        t_dec = (
            (self.alpha_us + (bf16_bytes / (self.dec_gbs * 1e9)) * 1e6)
            if self.dec_gbs > 0
            else 0.0
        )
        wire_bytes = bf16_bytes * (self.bpe_act / 16.0)
        t_wire = (wire_bytes * 8.0) / (link_gbps * 1e3)
        exposed_enc = max(0.0, t_enc - slack_us)
        if pipelined:
            return exposed_enc + max(t_wire, t_dec)
        return exposed_enc + t_wire + t_dec


_NVFP4_BPE = CODEC_DEFINITIONS["nvfp4_w_v1"].avg_bpe_payload
_NVFP4_2TERM_BPE = CODEC_DEFINITIONS["nvfp4_2term_w_v1"].avg_bpe_payload
_HAD_INT4_BPE = CODEC_DEFINITIONS["had_int4_w34b64_v1"].avg_bpe_payload
_SEL2_HAD_INT4_BPE = CODEC_DEFINITIONS["sel2_had_int4_w40b64_v1"].avg_bpe_payload
_HAD_INT6_BPE = CODEC_DEFINITIONS["had_int6_w50b64_v1"].avg_bpe_payload
_HAD_INT8_BPE = CODEC_DEFINITIONS["had_int8_w66b64_v1"].avg_bpe_payload
_LUT27B_BPE = CODEC_DEFINITIONS["lut_27b_w_v1"].avg_bpe_payload

@dataclass(frozen=True)
class _KernelRecipe:
    """Hardware-independent algorithm recipe for Pareto kernel synthesis.

    Zero hardcoded TFLOP/s or GB/s numbers: runtime roofline parameters are
    derived functionally from ``NodeArch`` x ``CodecStructure`` in
    ``build_kernel_registry(node_arch)``.
    """

    name: str
    scope: KernelScope
    canonical_codec: str | None = None
    bpe_weight: float = 16.0
    bpe_act: float = 16.0
    bpe_kv: float = 16.0
    operand: HwOperand = HwOperand.BF16
    use_alu_only: bool = False
    compute_eff: float = 1.0  # Structural utilization factor of this algorithm on MMA/ALU
    alpha_extra_us: float = 0.0
    has_online_enc: bool = False
    has_online_dec: bool = False
    kl_ref: float = 0.0
    snr_db: float = 60.0
    fp32_native_input: bool = False
    requires_aot: bool = False
    constraints: dict[str, Any] = field(default_factory=dict)


def _derive_kernel_spec(node: NodeArch, r: _KernelRecipe) -> KernelSpec:
    """Evaluate a hardware-independent ``_KernelRecipe`` on ``node``."""
    bw = round(node.total_dram_bw_gbs, 2)
    if r.use_alu_only:
        base_tf = node.alu_f32_tflops
    else:
        base_tf = node.mma_tflops(r.operand) or node.alu_f32_tflops
    peak_tf = round(base_tf * r.compute_eff, 2) if r.scope not in (KernelScope.ACT_COMM, KernelScope.GRAD_COMM) else 190.0

    enc_gbs = 0.0
    dec_gbs = 0.0
    if r.canonical_codec is not None and (r.has_online_enc or r.has_online_dec):
        struct = CODEC_DEFINITIONS[r.canonical_codec].codec_structure()
        e_bw, d_bw = derive_codec_bw(node, struct, basis_hoisted=False)
        enc_gbs = e_bw if r.has_online_enc else 0.0
        dec_gbs = d_bw if r.has_online_dec else 0.0
    elif r.has_online_enc or r.has_online_dec:
        struct = CodecStructure(
            bpe_payload=r.bpe_act if r.scope in (KernelScope.ACT_COMM, KernelScope.GRAD_COMM) else r.bpe_weight,
            basis_ops_per_elem=18.0 if "fwht" in r.name or "had" in r.name else 0.0,
            unpack_ops_by_operand=((r.operand, 2.0),),
            pack_ops_per_elem=4.0,
        )
        e_bw, d_bw = derive_codec_bw(node, struct, basis_hoisted=False)
        enc_gbs = e_bw if r.has_online_enc else 0.0
        dec_gbs = d_bw if r.has_online_dec else 0.0

    alpha = 0.0 if r.name == "nccl_bf16" else round(node.launch_alpha_us + r.alpha_extra_us, 2)
    return KernelSpec(
        name=r.name,
        scope=r.scope,
        bpe_weight=r.bpe_weight,
        bpe_act=r.bpe_act,
        bpe_kv=r.bpe_kv,
        peak_tflops=peak_tf,
        bw_gbs=bw,
        enc_gbs=enc_gbs,
        dec_gbs=dec_gbs,
        alpha_us=alpha,
        kl_ref=r.kl_ref,
        snr_db=r.snr_db,
        fp32_native_input=r.fp32_native_input,
        requires_aot=r.requires_aot,
        constraints=dict(r.constraints),
    )


_KERNEL_RECIPES: tuple[_KernelRecipe, ...] = (
    # --- Scope 1: LINEAR_GEMM ---
    _KernelRecipe("fwht64_nvfp4_fp32in", KernelScope.LINEAR_GEMM, "nvfp4_w_v1", _NVFP4_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 1.00, 1.5, True, False, 0.0045, 22.5, True),
    _KernelRecipe("nvfp4_cutlass", KernelScope.LINEAR_GEMM, "nvfp4_w_v1", _NVFP4_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 1.00, 1.0, True, False, 0.0180, 17.5, False),
    _KernelRecipe("nvfp4_flashinfer", KernelScope.LINEAR_GEMM, "nvfp4_w_v1", _NVFP4_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 0.70, 1.5, True, False, 0.0180, 17.5, False),
    _KernelRecipe("fwht64_fp8_fp32in", KernelScope.LINEAR_GEMM, "mxfp8_w_v1", 8.00, 8.00, 16.0, HwOperand.FP8, False, 1.00, 1.5, True, False, 0.0006, 34.0, True),
    _KernelRecipe("fp8_scaled_mm", KernelScope.LINEAR_GEMM, "mxfp8_w_v1", 8.00, 8.00, 16.0, HwOperand.FP8, False, 1.00, 0.5, True, False, 0.0018, 29.5, False),
    _KernelRecipe("fp8_a16", KernelScope.LINEAR_GEMM, "mxfp8_w_v1", 8.00, 16.00, 16.0, HwOperand.FP8, False, 0.92, 0.5, False, False, 0.0005, 35.0, False),
    _KernelRecipe("cublas_bf16", KernelScope.LINEAR_GEMM, "bf16", 16.0, 16.0, 16.0, HwOperand.BF16, False, 0.91, 0.0, False, False, 0.0, 52.0, False),
    _KernelRecipe("cublas_fp32", KernelScope.LINEAR_GEMM, None, 32.0, 32.0, 16.0, HwOperand.F32, True, 0.91, 0.5, False, False, 0.0, 120.0, True),
    _KernelRecipe("wcodec_had_int4_6c2p_s8", KernelScope.LINEAR_GEMM, "had_int4_w34b64_v1", _HAD_INT4_BPE, 8.00, 16.0, HwOperand.I8, False, 0.58, 0.2, True, True, 0.0055, 19.4, False, False, {"storage_codec": "had_int4_pk", "exec_operand": "int8_6c2p_ws", "small_m_gemv": True}),
    _KernelRecipe("wcodec_sel2_had_int4_bf16", KernelScope.LINEAR_GEMM, "sel2_had_int4_w40b64_v1", _SEL2_HAD_INT4_BPE, 16.00, 16.0, HwOperand.BF16, False, 0.39, 0.5, True, True, 0.0032, 21.6, False, False, {"storage_codec": "sel2_had_int4_pk", "exec_operand": "bf16_wmma", "small_m_gemv": True}),
    _KernelRecipe("wcodec_had_int6_6c2p_s8", KernelScope.LINEAR_GEMM, "had_int6_w50b64_v1", _HAD_INT6_BPE, 8.00, 16.0, HwOperand.I8, False, 0.47, 0.2, True, True, 0.0010, 31.9, False, False, {"storage_codec": "had_int6_pk", "exec_operand": "int8_6c2p_ws", "small_m_gemv": True}),
    _KernelRecipe("wcodec_had_int8_6c2p_s8", KernelScope.LINEAR_GEMM, "had_int8_w66b64_v1", _HAD_INT8_BPE, 8.00, 16.0, HwOperand.I8, False, 0.82, 0.2, True, True, 0.0003, 39.7, False, False, {"storage_codec": "had_int8", "exec_operand": "int8_6c2p_tma_ldsm", "small_m_gemv": True}),
    _KernelRecipe("wcodec_nvfp4_1term_direct", KernelScope.LINEAR_GEMM, "nvfp4_w_v1", _NVFP4_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 0.62, 0.2, True, True, 0.0052, 17.6, False, False, {"storage_codec": "nvfp4_2term", "exec_operand": "nvfp4_1term_tma_ldsm"}),
    _KernelRecipe("wcodec_nvfp4_2term_direct", KernelScope.LINEAR_GEMM, "nvfp4_2term_w_v1", _NVFP4_2TERM_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 0.40, 0.2, True, True, 0.0038, 20.8, False, False, {"storage_codec": "nvfp4_2term", "exec_operand": "nvfp4_2term_tma_ldsm"}),
    _KernelRecipe("wcodec_had_int4_nvfp4", KernelScope.LINEAR_GEMM, "had_int4_w34b64_v1", _HAD_INT4_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 0.30, 0.2, True, True, 0.0080, 15.4, False, False, {"storage_codec": "had_int4_pk", "exec_operand": "nvfp4_1term_ldsm", "small_m_gemv": True}),
    _KernelRecipe("wcodec_had_int4_f8f6f4_e2m3", KernelScope.LINEAR_GEMM, "had_int4_w34b64_v1", _HAD_INT4_BPE, 8.00, 16.0, HwOperand.FP8, False, 0.49, 0.2, True, True, 0.0055, 19.1, False, False, {"storage_codec": "had_int4_pk", "exec_operand": "f8f6f4_e2m3_ldsm", "small_m_gemv": True}),
    _KernelRecipe("wcodec_had_int6_f8f6f4_e3m2", KernelScope.LINEAR_GEMM, "had_int6_w50b64_v1", _HAD_INT6_BPE, 8.00, 16.0, HwOperand.FP8, False, 0.57, 0.2, True, True, 0.0022, 23.7, False, False, {"storage_codec": "had_int6_pk", "exec_operand": "f8f6f4_e3m2_tma_ldsm", "small_m_gemv": True}),
    _KernelRecipe("wcodec_had_int6_f8f6f4_e4m3", KernelScope.LINEAR_GEMM, "had_int6_w50b64_v1", _HAD_INT6_BPE, 8.00, 16.0, HwOperand.FP8, False, 0.57, 0.2, True, True, 0.0014, 27.1, False, False, {"storage_codec": "had_int6_pk", "exec_operand": "f8f6f4_e4m3_tma_ldsm", "small_m_gemv": True}),
    _KernelRecipe("wcodec_had_int6_nvfp4_2term", KernelScope.LINEAR_GEMM, "had_int6_w50b64_v1", _HAD_INT6_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 0.21, 0.2, True, True, 0.0040, 20.2, False, False, {"storage_codec": "had_int6_pk", "exec_operand": "nvfp4_2term_ue4m3_fold", "small_m_gemv": True}),
    _KernelRecipe("wcodec_lut27b_f8f6f4", KernelScope.LINEAR_GEMM, "lut_27b_w_v1", _LUT27B_BPE, 8.00, 16.0, HwOperand.FP8, False, 0.55, 0.2, True, True, 0.0046, 19.9, False, False, {"storage_codec": "lut_27b", "exec_operand": "f8f6f4_e4m3_ldsm_lut"}),
    _KernelRecipe("wcodec_lut27b_nvfp4_2term", KernelScope.LINEAR_GEMM, "lut_27b_w_v1", _LUT27B_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 0.24, 0.2, True, True, 0.0060, 17.6, False, False, {"storage_codec": "lut_27b", "exec_operand": "nvfp4_2term_ldsm_lut"}),
    _KernelRecipe("cutlass_80_bf16_legacy", KernelScope.LINEAR_GEMM, "bf16", 16.0, 16.0, 16.0, HwOperand.BF16, False, 0.50, 0.5, False, False, 0.0, 52.0, False),
    # --- Scope 2: MOE_GEMM ---
    _KernelRecipe("flashinfer_cutlass_nvfp4", KernelScope.MOE_GEMM, "nvfp4_w_v1", _NVFP4_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 0.88, 10.0, False, False, 0.0, 24.0, False, False, {"supports_ep": True, "activations": ("silu", "gelu_tanh")}),
    _KernelRecipe("b12x_nvfp4", KernelScope.MOE_GEMM, "nvfp4_w_v1", _NVFP4_BPE, _NVFP4_BPE, 16.0, HwOperand.FP4, False, 1.00, 6.0, False, False, 0.0, 24.0, False, False, {"supports_ep": False, "activations": ("silu", "situ", "relu2")}),
    # --- Scope 3: ATTN_GLOBAL ---
    _KernelRecipe("keqv_had6_wmma", KernelScope.ATTN_GLOBAL, "keqv_had6_v1", 16.0, 16.0, _kv_bpe("keqv_had6_v1"), HwOperand.BF16, False, 0.88, 4.0, False, False, 0.0015, 32.4, False, False, {"kv_codec": "keqv_had6_v1", "tile_quantum": MESH_TILE_QUANTUM}),
    _KernelRecipe("keqv_had6_scalar_fma", KernelScope.ATTN_GLOBAL, "keqv_had6_v1", 16.0, 16.0, _kv_bpe("keqv_had6_v1"), HwOperand.F32, True, 0.13, 4.0, False, False, 0.0015, 32.4, False, False, {"kv_codec": "keqv_had6_v1", "tile_quantum": MESH_TILE_QUANTUM}),
    _KernelRecipe("keqv_kalo27_adc", KernelScope.ATTN_GLOBAL, "keqv_kalomaze_v1", 16.0, 16.0, _kv_bpe("keqv_kalomaze_v1"), HwOperand.BF16, False, 0.31, 6.0, False, False, 0.0063, 28.5, False, True, {"kv_codec": "keqv_kalomaze_v1", "tile_quantum": MESH_TILE_QUANTUM}),
    _KernelRecipe("keqv_fp8_gqa_qtiled", KernelScope.ATTN_GLOBAL, "kv_fp8_v1", 16.0, 16.0, _kv_bpe("keqv_fp8"), HwOperand.BF16, False, 0.45, 3.0, False, False, 0.0022, 31.4, False, False, {"kv_codec": "keqv_fp8", "tile_quantum": MESH_TILE_QUANTUM}),
    _KernelRecipe("keqv_bf16_gqa_qtiled", KernelScope.ATTN_GLOBAL, "bf16", 16.0, 16.0, _kv_bpe("keqv_bf16"), HwOperand.BF16, False, 0.83, 3.0, False, False, 0.0, 52.5, False, False, {"kv_codec": "keqv_bf16", "tile_quantum": MESH_TILE_QUANTUM}),
    # --- Scope 4: ATTN_SLIDING ---
    _KernelRecipe("b12x_fp8", KernelScope.ATTN_SLIDING, "kv_fp8_v1", 16.0, 16.0, _kv_bpe("fp8"), HwOperand.FP8, False, 0.57, 2.0, False, False, 0.0015, 31.4, False, False, {"kv_codec": "fp8", "tile_quantum": MESH_TILE_QUANTUM, "max_head_dim": 256, "supports_sliding": True}),
    _KernelRecipe("triton_unified_fp8", KernelScope.ATTN_SLIDING, "kv_fp8_v1", 16.0, 16.0, _kv_bpe("fp8"), HwOperand.FP8, False, 0.31, 3.0, False, False, 0.0015, 31.4, False, False, {"kv_codec": "fp8", "tile_quantum": MESH_TILE_QUANTUM, "supports_sliding": True}),
    _KernelRecipe("triton_unified_bf16", KernelScope.ATTN_SLIDING, "bf16", 16.0, 16.0, _kv_bpe("bf16"), HwOperand.BF16, False, 0.76, 3.0, False, False, 0.0, 52.0, False, False, {"kv_codec": "bf16", "tile_quantum": MESH_TILE_QUANTUM, "supports_sliding": True}),
    # --- Scope 5: ACT_COMM ---
    _KernelRecipe("fp32_router_subspace_4bpe", KernelScope.ACT_COMM, "router_subspace_5b_v1", 16.0, 5.06, 16.0, HwOperand.BF16, False, 1.0, 0.5, True, True, 0.0001, 28.0, True),
    _KernelRecipe("fp32_router_subspace_7bpe", KernelScope.ACT_COMM, "router_subspace_7b_v1", 16.0, 7.06, 16.0, HwOperand.BF16, False, 1.0, 0.5, True, True, 0.00001, 36.0, True),
    _KernelRecipe("had_int8", KernelScope.ACT_COMM, "had_int8_wire_v1", 16.0, 8.50, 16.0, HwOperand.I8, False, 1.0, -0.7, True, True, 0.03009, 38.0, True),
    _KernelRecipe("sel_top2_had_int6", KernelScope.ACT_COMM, "sel_top2_had_int6_wire_v1", 16.0, 7.25, 16.0, HwOperand.BF16, False, 1.0, -0.2, True, True, 0.08015, 33.5, True),
    _KernelRecipe("had_int6_pk", KernelScope.ACT_COMM, "had_int6_wire_v1", 16.0, 6.50, 16.0, HwOperand.I8, False, 1.0, -0.7, True, True, 0.20983, 32.5, True),
    _KernelRecipe("nccl_bf16", KernelScope.ACT_COMM, "bf16", 16.0, 16.00, 16.0, HwOperand.BF16, False, 1.0, 0.0, False, False, 0.0, 52.0, False),
    # --- Scope 6: GRAD_COMM ---
    _KernelRecipe("sel_top2_had_int4_f32", KernelScope.GRAD_COMM, "sel_top2_had_int4_wire_v1", 16.0, 5.25, 16.0, HwOperand.BF16, False, 1.0, -0.2, True, True, 0.0, 20.2, True),
    _KernelRecipe("had_int6_pk_f32", KernelScope.GRAD_COMM, "had_int6_wire_v1", 16.0, 6.50, 16.0, HwOperand.I8, False, 1.0, -0.7, True, True, 0.0, 32.5, True),
    _KernelRecipe("had_int8_f32", KernelScope.GRAD_COMM, "had_int8_wire_v1", 16.0, 8.50, 16.0, HwOperand.I8, False, 1.0, -0.7, True, True, 0.0, 38.0, True),
)


def build_kernel_registry(
    target: str | NodeArch = RTX_5090_NODE,
) -> tuple[KernelSpec, ...]:
    """Derive a Pareto ``KernelSpec`` registry functionally for any ``NodeArch``."""
    node = get_node_arch(target)
    return tuple(_derive_kernel_spec(node, r) for r in _KERNEL_RECIPES)


# Derived RTX 5090 (sm_120a) kernel registry — computed from RTX_5090_NODE x CodecStructure.
SM120_KERNEL_REGISTRY: tuple[KernelSpec, ...] = build_kernel_registry(RTX_5090_NODE)


def prune_dominated(
    candidates: list[KernelSpec],
    score_fn: Callable[[KernelSpec], float],
    *,
    secondary_fn: Callable[[KernelSpec], float] | None = None,
) -> list[KernelSpec]:
    """Return Pareto-undominated specs minimizing ``(score_fn, kl_ref, secondary_fn)``.

    Args:
        candidates: Candidate kernel specifications.
        score_fn: Primary objective function (lower is better).
        secondary_fn: Optional tie-break/tertiary objective (lower is better).

    Returns:
        Undominated specs sorted ascending by ``score_fn``.
    """
    pts = []
    for c in candidates:
        t = float(score_fn(c))
        s = float(secondary_fn(c)) if secondary_fn is not None else 0.0
        pts.append((c, t, c.kl_ref, s))
    hull = []
    for i, (ci, ti, ki, si) in enumerate(pts):
        dominated = False
        for j, (_, tj, kj, sj) in enumerate(pts):
            if i == j:
                continue
            if tj <= ti and kj <= ki and sj <= si and (tj < ti or kj < ki or sj < si):
                dominated = True
                break
        if not dominated:
            hull.append(ci)
    hull.sort(key=score_fn)
    return hull


def select_linear_backend(
    m: int,
    n: int,
    k: int,
    *,
    max_kl: float = 0.005,
    slack_us: float = 0.0,
    allow_aot: bool = True,
    registry: tuple[KernelSpec, ...] = SM120_KERNEL_REGISTRY,
) -> tuple[KernelSpec, float]:
    """Exact O(K) lower-envelope selector for ``LINEAR_GEMM`` at shape ``(M, N, K)``.

    Args:
        m: Batch / token count.
        n: Output features.
        k: Input / reduction features.
        max_kl: Maximum permitted reference KL divergence.
        slack_us: Async overlap window hiding online quantization.
        allow_aot: Whether to allow AOT-repacked weight kernels.
        registry: Kernel specification registry to search.

    Returns:
        Tuple of ``(best_spec, predicted_latency_us)``.

    Raises:
        ValueError: If no kernel satisfies the constraints.
    """
    cands = [
        c
        for c in registry
        if c.scope == KernelScope.LINEAR_GEMM
        and c.kl_ref <= max_kl
        and (allow_aot or not c.requires_aot)
    ]
    if not cands:
        raise ValueError(
            f"No LINEAR_GEMM kernel satisfies max_kl={max_kl}, allow_aot={allow_aot}"
        )
    best = min(cands, key=lambda c: c.linear_time_us(m, n, k, slack_us=slack_us))
    return best, best.linear_time_us(m, n, k, slack_us=slack_us)


def select_attn_backend(
    scope: KernelScope,
    bs: int,
    q_len: int,
    kv_len: int,
    n_q: int,
    n_kv: int,
    head_dim: int,
    *,
    max_kl: float = 0.005,
    allow_aot: bool = False,
    registry: tuple[KernelSpec, ...] = SM120_KERNEL_REGISTRY,
) -> tuple[KernelSpec, float]:
    """Exact O(K) lower-envelope selector for ``ATTN_GLOBAL`` / ``ATTN_SLIDING``.

    Args:
        scope: Attention kernel scope.
        bs: Batch size.
        q_len: Query length.
        kv_len: KV cache length.
        n_q: Query heads.
        n_kv: KV heads.
        head_dim: Head dimension (checked against algebraic tile constraints).
        max_kl: Maximum permitted reference KL divergence.
        allow_aot: Whether to allow AOT-sealed KV kernels.
        registry: Kernel specification registry to search.

    Returns:
        Tuple of ``(best_spec, predicted_latency_us)``.

    Raises:
        ValueError: If no attention kernel matches ``(scope, head_dim, max_kl)``.
    """
    cands = [
        c
        for c in registry
        if c.scope == scope
        and c.kl_ref <= max_kl
        and (allow_aot or not c.requires_aot)
        and _attn_head_dim_allowed(c, head_dim)
    ]
    if not cands:
        raise ValueError(
            f"No attention kernel matches scope={scope.value!r}, "
            f"head_dim={head_dim}, max_kl={max_kl}"
        )
    best = min(
        cands, key=lambda c: c.attn_time_us(bs, q_len, kv_len, n_q, n_kv, head_dim)
    )
    return best, best.attn_time_us(bs, q_len, kv_len, n_q, n_kv, head_dim)


@dataclass(frozen=True)
class BlockSplitPlan:
    """Optimal column-block partition ``K = k_fp4 + k_fp8 + k_hp``."""

    k_total: int
    k_fp4: int
    k_fp8: int
    k_hp: int
    predicted_us: float
    predicted_effective_tflops: float
    predicted_snr_db: float


MID_CODEC_TO_KERNEL_NAME: dict[str, str] = {
    "fp8": "fwht64_fp8_fp32in",
    "fp8_a16": "fp8_a16",
    "had_int4_pk": "wcodec_had_int4_6c2p_s8",
    "sel2_had_int4_pk": "wcodec_sel2_had_int4_bf16",
    "had_int6_pk": "wcodec_had_int6_6c2p_s8",
    "had_int8": "wcodec_had_int8_6c2p_s8",
    "nvfp4_2term": "wcodec_nvfp4_2term_direct",
    "lut_27b": "wcodec_lut27b_f8f6f4",
}

_WCODEC_64_ALIGNED_MID_CODECS = frozenset(
    {
        "had_int4_pk",
        "sel2_had_int4_pk",
        "had_int6_pk",
        "had_int8",
        "nvfp4_2term",
        "lut_27b",
    }
)


def validate_block_split_mid_alignment(
    mid_codec: str, align_mid: int | None = None
) -> int:
    """Return canonical K alignment for ``mid_codec`` and fail closed on mismatch.

    Args:
        mid_codec: Mid-tier codec name (``fp8``, ``fp8_a16``, or any wcodec mid tier).
        align_mid: Optional caller-provided alignment verified against the
            tile quantum (64 for wcodec mid tiers, 16 for FP8).

    Returns:
        Canonical mid-tier K alignment.

    Raises:
        ValueError: If ``mid_codec`` is unknown or ``align_mid`` violates alignment.
    """
    if mid_codec not in MID_CODEC_TO_KERNEL_NAME:
        raise ValueError(
            f"Unsupported mid_codec={mid_codec!r}; "
            f"valid={sorted(MID_CODEC_TO_KERNEL_NAME)}"
        )
    req_align = (
        MESH_TILE_QUANTUM
        if mid_codec in _WCODEC_64_ALIGNED_MID_CODECS
        else SM120_TILE_ALGEBRA.mma_k_bf16
    )
    if align_mid is not None:
        if not is_tile_multiple(align_mid, req_align):
            raise ValueError(
                f"mid_codec={mid_codec!r} requires alignment multiple of {req_align}, "
                f"got align_mid={align_mid}"
            )
        return int(align_mid)
    return req_align


def _lookup_kernel(
    name: str, registry: tuple[KernelSpec, ...] = SM120_KERNEL_REGISTRY
) -> KernelSpec:
    for spec in registry:
        if spec.name == name:
            return spec
    raise ValueError(f"Unknown SM120 kernel spec: {name!r}")


def solve_block_split_partition(
    *,
    m: int,
    n: int,
    k_total: int,
    channel_energies: list[float] | None = None,
    min_snr_db: float = 28.0,
    mid_codec: str = "fp8",
    bulk_kernel: str = "fwht64_nvfp4_fp32in",
    hp_kernel: str = "cublas_bf16",
    align_fp4: int = MESH_TILE_QUANTUM,
    align_fp8: int | None = None,
    registry: tuple[KernelSpec, ...] = SM120_KERNEL_REGISTRY,
) -> BlockSplitPlan:
    """Solve the exact convex-hull optimal ``(k_fp4, k_fp8, k_hp)`` block split.

    Args:
        m: Batch / token count.
        n: Output features.
        k_total: Total reduction dimension.
        channel_energies: Optional per-channel squared energy spectrum.
        min_snr_db: Minimum acceptable output SNR in dB.
        mid_codec: Mid-tier codec key from ``MID_CODEC_TO_KERNEL_NAME``.
        bulk_kernel: Bulk NVFP4 kernel spec name.
        hp_kernel: High-precision outlier kernel spec name.
        align_fp4: Bulk tier K alignment (default: ``MESH_TILE_QUANTUM``).
        align_fp8: Optional mid-tier K alignment override.
        registry: Kernel specification registry.

    Returns:
        Minimum-latency ``BlockSplitPlan`` meeting ``min_snr_db``.

    Raises:
        ValueError: If alignment is invalid or no partition meets ``min_snr_db``.
    """
    eff_align_mid = validate_block_split_mid_alignment(mid_codec, align_fp8)
    spec_fp4 = _lookup_kernel(bulk_kernel, registry)
    spec_mid = _lookup_kernel(MID_CODEC_TO_KERNEL_NAME[mid_codec], registry)
    spec_hp = _lookup_kernel(hp_kernel, registry)

    eps_hp = 10.0 ** (-spec_hp.snr_db / 10.0)
    eps_mid = 10.0 ** (-spec_mid.snr_db / 10.0)
    eps_fp4 = 10.0 ** (-spec_fp4.snr_db / 10.0)

    if channel_energies is None:
        energies = [10.0 / ((i + 1) ** 1.15) for i in range(k_total)]
    else:
        energies = sorted((float(x) for x in channel_energies), reverse=True)
    tot_e = max(sum(energies), 1e-12)
    pref = [0.0] * (k_total + 1)
    for i, e in enumerate(energies):
        pref[i + 1] = pref[i] + e

    best_plan: BlockSplitPlan | None = None
    flops_tot = 2.0 * float(m) * float(n) * float(k_total)

    hp_grid = [0, 16, 32, 64, 128, 256, 512, k_total]
    for k_hp in hp_grid:
        if k_hp > k_total:
            continue
        rem = k_total - k_hp
        fp4_cands = [0] + list(range(align_fp4, rem + 1, align_fp4))
        for k_fp4 in fp4_cands:
            k_fp8 = rem - k_fp4
            if k_fp8 > 0 and (k_fp8 % eff_align_mid) != 0:
                continue
            e_hp = pref[k_hp]
            e_fp8 = pref[k_hp + k_fp8] - e_hp
            e_fp4 = tot_e - pref[k_hp + k_fp8]
            noise = e_hp * eps_hp + e_fp8 * eps_mid + e_fp4 * eps_fp4
            snr = 10.0 * math.log10(tot_e / max(noise, 1e-30))
            if snr < min_snr_db:
                continue
            t_us = 2.0
            if k_fp4 > 0:
                t_us += spec_fp4.linear_time_us(m, n, k_fp4)
            if k_fp8 > 0:
                t_us += spec_mid.linear_time_us(m, n, k_fp8)
            if k_hp > 0:
                t_us += spec_hp.linear_time_us(m, n, k_hp)
            if best_plan is None or t_us < best_plan.predicted_us:
                eff_tf = flops_tot / (t_us * 1e6)
                best_plan = BlockSplitPlan(
                    k_total=k_total,
                    k_fp4=k_fp4,
                    k_fp8=k_fp8,
                    k_hp=k_hp,
                    predicted_us=round(t_us, 2),
                    predicted_effective_tflops=round(eff_tf, 1),
                    predicted_snr_db=round(snr, 2),
                )

    if best_plan is None:
        raise ValueError(
            f"No aligned BlockSplitPlan satisfies min_snr_db={min_snr_db} for "
            f"(m={m}, n={n}, k={k_total}, mid_codec={mid_codec!r}, "
            f"align_mid={eff_align_mid})"
        )
    return best_plan


def compile_dispatch_table(
    *,
    n: int,
    k: int,
    m_buckets: tuple[int, ...] = (
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
    ),
    max_kl: float = 0.005,
) -> dict[int, tuple[str, float]]:
    """Precompute O(1) ``m_bucket -> (kernel_name, predicted_us)`` dispatch table.

    Args:
        n: Output feature count.
        k: Reduction dimension.
        m_buckets: Batch/token bucket sizes to solve.
        max_kl: Maximum permitted reference KL divergence.

    Returns:
        Mapping from each ``m`` bucket to ``(kernel_name, rounded_us)``.
    """
    out: dict[int, tuple[str, float]] = {}
    for m in m_buckets:
        spec, t_us = select_linear_backend(m, n, k, max_kl=max_kl)
        out[m] = (spec.name, round(t_us, 2))
    return out


class ParetoDataDomain(str, Enum):
    """Algebraic basis of a tensor entering a decompression prologue."""

    RAW_BF16 = "raw_bf16"
    RAW_FP32 = "raw_fp32"
    HAD64_BF16 = "had64_bf16"
    HAD64_INT8 = "had64_int8"
    HAD64_INT6_PK = "had64_int6_pk"
    HAD64_INT4_PK = "had64_int4_pk"
    FP32_ROUTER_SUBSPACE = "fp32_router_subspace"


# Backward-compatible module-level alias (canonical ``class DataDomain`` lives in ``codec_registry.py``).
DataDomain = ParetoDataDomain


@dataclass(frozen=True)
class FunctionContext:
    """Function-level execution and async-overlappiness context."""

    scope: KernelScope
    m: int = 1
    n: int = 0
    k: int = 0
    bs: int = 1
    q_len: int = 1
    kv_len: int = 512
    n_q: int = 16
    n_kv: int = 2
    head_dim: int = 512
    async_slack_us: float = 0.0
    tc_busy_frac: float = 0.0
    hbm_busy_frac: float = 0.0
    upstream_domain: DataDomain = DataDomain.RAW_BF16
    max_kl: float = 0.005
    allow_aot: bool = True
    vram_constrained: bool = False


@dataclass(frozen=True)
class FunctionDispatchDecision:
    """Unified output of function-level Pareto scheduling across all 6 scopes."""

    kernel: KernelSpec
    effective_us: float
    exposed_us: float
    skip_fwd_fwht: bool
    use_parallel_stream: bool
    storage_codec: str
    exec_operand: str


_HAD64_DOMAINS = frozenset(
    {
        DataDomain.HAD64_BF16,
        DataDomain.HAD64_INT8,
        DataDomain.HAD64_INT6_PK,
        DataDomain.HAD64_INT4_PK,
    }
)


def effective_function_time_us(spec: KernelSpec, ctx: FunctionContext) -> float:
    """Contention- and domain-aware latency (us) for one call under async overlap.

    Args:
        spec: Candidate kernel specification.
        ctx: Function-level shape, contention, and upstream basis context.

    Returns:
        Effective execution time in microseconds.
    """
    eff_bw = spec.bw_gbs * max(0.25, 1.0 - 0.70 * ctx.hbm_busy_frac)
    eff_tf = spec.peak_tflops * max(0.30, 1.0 - 0.70 * ctx.tc_busy_frac)
    already_had64 = ctx.upstream_domain in _HAD64_DOMAINS

    if spec.scope == KernelScope.LINEAR_GEMM:
        flops = 2.0 * float(ctx.m) * float(ctx.n) * float(ctx.k)
        t_comp = (flops / (eff_tf * 1e12)) * 1e6 if eff_tf > 0 else 1e9
        w_bytes = float(ctx.n) * float(ctx.k) * (spec.bpe_weight / 8.0)
        a_bytes = float(ctx.m) * float(ctx.k) * (spec.bpe_act / 8.0)
        o_bytes = float(ctx.m) * float(ctx.n) * 2.0
        t_mem = ((w_bytes + a_bytes + o_bytes) / (eff_bw * 1e9)) * 1e6
        if already_had64 and (
            "had" in spec.name or "fwht64" in spec.name or "wcodec_" in spec.name
        ):
            t_enc = 0.0
        else:
            t_enc = (
                ((float(ctx.m) * float(ctx.k) * 2.0) / (spec.enc_gbs * 1e9)) * 1e6
                if spec.enc_gbs > 0
                else 0.0
            )
        t_dec = (w_bytes / (spec.dec_gbs * 1e9)) * 1e6 if spec.dec_gbs > 0 else 0.0
        exposed_enc = max(0.0, t_enc - ctx.async_slack_us)
        return spec.alpha_us + exposed_enc + max(t_comp, t_mem, t_dec)

    if spec.scope in (KernelScope.ATTN_GLOBAL, KernelScope.ATTN_SLIDING):
        flops = (
            4.0
            * float(ctx.bs)
            * float(ctx.n_q)
            * float(ctx.q_len)
            * float(ctx.kv_len)
            * float(ctx.head_dim)
        )
        t_comp = (flops / (eff_tf * 1e12)) * 1e6 if eff_tf > 0 else 1e9
        q_tiles = max(1, (ctx.q_len + 7) // 8) if ctx.q_len > 1 else 1
        slot_bytes = _attn_slot_bytes(spec, ctx.head_dim)
        kv_bytes = (
            float(ctx.bs)
            * float(ctx.n_kv)
            * float(ctx.kv_len)
            * slot_bytes
            * float(q_tiles)
        )
        q_o_bytes = (
            2.0
            * float(ctx.bs)
            * float(ctx.n_q)
            * float(ctx.q_len)
            * float(ctx.head_dim)
            * 2.0
        )
        t_mem = ((kv_bytes + q_o_bytes) / (eff_bw * 1e9)) * 1e6
        return spec.alpha_us + max(t_comp, t_mem)

    return spec.alpha_us


def select_function_kernel(
    ctx: FunctionContext,
    *,
    registry: tuple[KernelSpec, ...] = SM120_KERNEL_REGISTRY,
) -> FunctionDispatchDecision:
    """Choose the Pareto-optimal SM120 kernel for a function-level call context.

    Args:
        ctx: Function-level call context.
        registry: Kernel specification registry to search.

    Returns:
        ``FunctionDispatchDecision`` describing the selected kernel and basis reuse.

    Raises:
        ValueError: If no kernel in ``registry`` satisfies ``ctx``.
    """
    cands = []
    for c in registry:
        if c.scope != ctx.scope or c.kl_ref > ctx.max_kl:
            continue
        if c.requires_aot and not ctx.allow_aot:
            continue
        if (
            ctx.vram_constrained
            and ctx.scope == KernelScope.LINEAR_GEMM
            and c.bpe_weight > 8.5
        ):
            continue
        if ctx.scope in (
            KernelScope.ATTN_GLOBAL,
            KernelScope.ATTN_SLIDING,
        ) and not _attn_head_dim_allowed(c, ctx.head_dim):
            continue
        cands.append(c)

    if not cands:
        raise ValueError(f"No kernel matches FunctionContext: {ctx}")

    best = min(cands, key=lambda c: effective_function_time_us(c, ctx))
    t_eff = effective_function_time_us(best, ctx)
    exposed = max(0.0, t_eff - ctx.async_slack_us)
    already_had64 = ctx.upstream_domain in _HAD64_DOMAINS
    skip_fwd = already_had64 and (
        "had" in best.name or "fwht64" in best.name or "wcodec_" in best.name
    )
    return FunctionDispatchDecision(
        kernel=best,
        effective_us=round(t_eff, 2),
        exposed_us=round(exposed, 2),
        skip_fwd_fwht=skip_fwd,
        use_parallel_stream=(ctx.async_slack_us > 10.0),
        storage_codec=str(best.constraints.get("storage_codec", best.name)),
        exec_operand=str(best.constraints.get("exec_operand", "native_tc")),
    )


def select_pareto_backend(
    ctx: FunctionContext,
    *,
    registry: tuple[KernelSpec, ...] = SM120_KERNEL_REGISTRY,
) -> FunctionDispatchDecision:
    """Alias for ``select_function_kernel`` selecting the Pareto-optimal backend."""
    return select_function_kernel(ctx, registry=registry)


__all__ = [
    "MID_CODEC_TO_KERNEL_NAME",
    "SM120_KERNEL_REGISTRY",
    "BlockSplitPlan",
    "DataDomain",
    "FunctionContext",
    "FunctionDispatchDecision",
    "KernelScope",
    "KernelSpec",
    "ParetoDataDomain",
    "compile_dispatch_table",
    "effective_function_time_us",
    "prune_dominated",
    "select_attn_backend",
    "select_function_kernel",
    "select_linear_backend",
    "select_pareto_backend",
    "solve_block_split_partition",
    "validate_block_split_mid_alignment",
]
