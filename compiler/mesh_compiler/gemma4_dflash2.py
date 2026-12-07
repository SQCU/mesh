# SPDX-License-Identifier: Apache-2.0
"""Hardware FP16 simdgroup_matrix_8x8 (B=8, B=16) Gemma-4-E2B Verifier & DFlash-2 Concurrent Block-Diffusion Drafter.

Targets >1,000 tok/s/stream single-stream decode on Apple M5 Max (Mac17,6, 40 CUs, 614 GB/s) by combining:
  1. Hardware FP16 `simdgroup_matrix_8x8` MMA (`@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16...`)
     directly over existing offline FWHT64 `.megapack` weights (`slut4b`, `slut2b`, `bin1b`) with zero re-packing,
     amortizing the entire 35-layer + 262k lm_head weight stream across B=8 or B=16 verification tokens in ONE pass.
  2. Lightweight 5-layer DFlash-2 / DFly-2 parallel block-diffusion draft model (`D=1536, FF=3072`, `slut2b`
     = 32.4 MB total weights, 100% SLC-resident on M5 Max!) with zero separate draft KV cache (attends directly
     to target's tapped hidden-state context `[layers 1, 9, 17, 25, 33]` + shared KV cache) and tied target `lm_head`.
  3. Concurrent dual-queue `MTLSharedEvent`-pipelined execution: Queue 1 starts DFlash-2 drafting on GPU immediately
     after target Layer 34 finishes, overlapping draft layers concurrently with target's 262k `lm_head` verification.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import torch

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _effective_rad_walsh_mask,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    _f32_llvm_hex,
    _format_air_sig,
    compile_air_metallib,
    find_air_toolchain,
)
from .artifact_cache import ArtifactCache, ArtifactKey, sha256_hex
from .gemma4_megakernel import (
    _ALIGN,
    _F32_ONE,
    _F32_ZERO,
    _MEGA_MAGIC,
    _alloc_private_shared_buffer,
    _codec_params,
    _emit_gelu_clamp_ir,
    _emit_stage_postnorm_kernel,
    _megakernel_act_layout,
    pack_blk128_codec,
)
from .hardware_model import NodeArch, air_capability_for_node

DFLASH2_TAP_LAYERS: tuple[int, ...] = (1, 9, 17, 25, 33)


# =============================================================================
# Hardware FP16 simdgroup_matrix_8x8 Codec-GEMM Emitter (B = 8 or B = 16)
# =============================================================================

_SM_STR = 136  # 136 halves = 272 bytes = 68 banks -> ZERO 8-way Apple TG-SRAM bank conflicts!


def _mma_act_layout(B: int, D: int = 1536) -> dict[str, int]:
    """Scratch layout with 4-strip TMP (O_proj split-K<=4), 6-strip YP (W_down split-K<=6), and 3-strip PA (PLE gate split-K=3)."""
    str_d, str_q, str_ao, str_hact, str_pa, str_ep, str_xrot = 2048, 6144, 4096, 12288, 256, 256, D
    off_x = 0
    off_res = B * str_d
    off_tmp = 2 * B * str_d            # 4 strips for O_proj split-K<=4
    off_yp = 6 * B * str_d             # 6 strips for W_down split-K<=6
    off_q = 12 * B * str_d
    off_ao = off_q + B * str_q
    off_hact = off_ao + B * str_ao
    off_pa = off_hact + B * str_hact   # 3 strips for PLE gate split-K=3
    off_ep = off_pa + 3 * B * str_pa
    off_xrot = off_ep + B * str_ep
    return {
        "STR_D": str_d, "STR_Q": str_q, "STR_AO": str_ao, "STR_HACT": str_hact,
        "STR_PA": str_pa, "STR_EP": str_ep, "STR_XROT": str_xrot,
        "OFF_X": off_x, "OFF_RES": off_res, "OFF_TMP": off_tmp, "OFF_YP": off_yp,
        "OFF_Q": off_q, "OFF_AO": off_ao, "OFF_HACT": off_hact, "OFF_PA": off_pa,
        "OFF_EP": off_ep, "OFF_XROT": off_xrot, "TOTAL": off_xrot + B * str_xrot + 2048,
    }


def _emit_mma_x_load_128(
    *,
    B: int,
    n_threads: int,
    x_buf: str,
    x_base_off: int,
    x_stride: int,
    sub_k_var: str,
    x_is_half: bool,
    x_scale64: bool,
    sm_x_buf_off: int,
    pfx: str,
) -> str:
    """Cooperatively load X[B, 128] into @sm_x[sm_x_buf_off + b*136 + k] (bank-conflict-free stride 136!)."""
    n_v4 = B * 32
    iters = n_v4 // n_threads
    if n_v4 % n_threads != 0:
        raise ValueError(f"B*32={n_v4} must be divisible by n_threads={n_threads}")
    lines: list[str] = []
    for it in range(iters):
        lines.append(
            f"  %{pfx}_v_{it} = add nuw i32 %tid, {it * n_threads}\n"
            f"  %{pfx}_b_{it} = lshr i32 %{pfx}_v_{it}, 5\n"
            f"  %{pfx}_k4_{it} = and i32 %{pfx}_v_{it}, 31\n"
            f"  %{pfx}_k_{it} = shl nuw i32 %{pfx}_k4_{it}, 2\n"
            f"  %{pfx}_b64_{it} = zext i32 %{pfx}_b_{it} to i64\n"
            f"  %{pfx}_k64_{it} = zext i32 %{pfx}_k_{it} to i64\n"
            f"  %{pfx}_gk_{it} = add nuw i64 {sub_k_var}, %{pfx}_k64_{it}\n"
            f"  %{pfx}_bs_{it} = mul nuw i64 %{pfx}_b64_{it}, {x_stride}\n"
            f"  %{pfx}_gi0_{it} = add nuw i64 %{pfx}_bs_{it}, %{pfx}_gk_{it}\n"
            f"  %{pfx}_gi_{it} = add nuw i64 %{pfx}_gi0_{it}, {x_base_off}\n"
            f"  %{pfx}_sb_{it} = mul nuw i64 %{pfx}_b64_{it}, {_SM_STR}\n"
            f"  %{pfx}_si0_{it} = add nuw i64 %{pfx}_sb_{it}, %{pfx}_k64_{it}\n"
            f"  %{pfx}_si_{it} = add nuw i64 %{pfx}_si0_{it}, {sm_x_buf_off}\n"
            f"  %{pfx}_sp_{it} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_si_{it}\n"
            f"  %{pfx}_sv_{it} = bitcast half addrspace(3)* %{pfx}_sp_{it} to <4 x half> addrspace(3)*\n"
        )
        if x_is_half:
            lines.append(
                f"  %{pfx}_gp_{it} = getelementptr inbounds half, half addrspace(1)* {x_buf}, i64 %{pfx}_gi_{it}\n"
                f"  %{pfx}_gv_{it} = bitcast half addrspace(1)* %{pfx}_gp_{it} to <4 x half> addrspace(1)*\n"
                f"  %{pfx}_val_{it} = load <4 x half>, <4 x half> addrspace(1)* %{pfx}_gv_{it}, align 8\n"
                f"  store <4 x half> %{pfx}_val_{it}, <4 x half> addrspace(3)* %{pfx}_sv_{it}, align 8\n"
            )
        else:
            sc_ir = (
                f"  %{pfx}_xs_{it} = fmul fast <4 x float> %{pfx}_xf_{it}, "
                "<float 0x3F90000000000000, float 0x3F90000000000000, float 0x3F90000000000000, float 0x3F90000000000000>\n"
                if x_scale64
                else f"  %{pfx}_xs_{it} = fadd fast <4 x float> %{pfx}_xf_{it}, zeroinitializer\n"
            )
            lines.append(
                f"  %{pfx}_gp_{it} = getelementptr inbounds bfloat, bfloat addrspace(1)* {x_buf}, i64 %{pfx}_gi_{it}\n"
                f"  %{pfx}_gv_{it} = bitcast bfloat addrspace(1)* %{pfx}_gp_{it} to <4 x i16> addrspace(1)*\n"
                f"  %{pfx}_xb_{it} = load <4 x i16>, <4 x i16> addrspace(1)* %{pfx}_gv_{it}, align 8\n"
                f"  %{pfx}_x32_{it} = zext <4 x i16> %{pfx}_xb_{it} to <4 x i32>\n"
                f"  %{pfx}_xsh_{it} = shl nuw <4 x i32> %{pfx}_x32_{it}, <i32 16, i32 16, i32 16, i32 16>\n"
                f"  %{pfx}_xf_{it} = bitcast <4 x i32> %{pfx}_xsh_{it} to <4 x float>\n"
                f"{sc_ir}"
                f"  %{pfx}_xh_{it} = fptrunc <4 x float> %{pfx}_xs_{it} to <4 x half>\n"
                f"  store <4 x half> %{pfx}_xh_{it}, <4 x half> addrspace(3)* %{pfx}_sv_{it}, align 8\n"
            )
    lines.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
    return "".join(lines)


def _emit_mma_k_loop_ir(
    *,
    codec: str,
    B: int,
    n_sgs: int,
    K_start_var: str,
    K_end_var: str,
    wpr64_var: str,
    spr64_var: str,
    w_off_var: str,
    sw_off_var: str,
    row0_var: str,
    n_lim_var: str,
    x_buf: str,
    x_base_off: int,
    x_stride: int,
    x_is_half: bool,
    x_scale64: bool,
    pfx: str,
) -> tuple[str, list[str], str]:
    """Zero-bank-conflict, low-register, double-buffered @sm_x FP16 simdgroup_matrix_8x8 K-loop!"""
    nb = B // 8
    n_threads = n_sgs * 32
    wpu, s_sh, _ = _codec_params(codec)
    k_chunk = 256 if codec == "slut4b" else 512
    n_sub = k_chunk // 128

    lines: list[str] = []
    for r in range(8):
        lines.append(
            f"  %{pfx}_rr_{r} = add nuw i32 {row0_var}, {r}\n"
            f"  %{pfx}_ok_{r} = icmp ult i32 %{pfx}_rr_{r}, {n_lim_var}\n"
            f"  %{pfx}_rc_{r} = select i1 %{pfx}_ok_{r}, i32 %{pfx}_rr_{r}, i32 0\n"
            f"  %{pfx}_r64_{r} = zext i32 %{pfx}_rc_{r} to i64\n"
            f"  %{pfx}_wb0_{r} = mul nuw i64 %{pfx}_r64_{r}, {wpr64_var}\n"
            f"  %{pfx}_wb_{r} = add nuw i64 {w_off_var}, %{pfx}_wb0_{r}\n"
            f"  %{pfx}_sb0_{r} = mul nuw i64 %{pfx}_r64_{r}, {spr64_var}\n"
            f"  %{pfx}_sb_{r} = add nuw i64 {sw_off_var}, %{pfx}_sb0_{r}\n"
        )
    for bt in range(nb):
        lines.append(f"  %{pfx}_cinit_{bt} = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00) #15\n")
    lines.append(f"  br label %{pfx}_pre\n{pfx}_pre:\n  br label %{pfx}_kh\n{pfx}_kh:\n")
    lines.append(f"  %{pfx}_kc = phi i32 [ {K_start_var}, %{pfx}_pre ], [ %{pfx}_kcn, %{pfx}_kl ]\n")
    for bt in range(nb):
        lines.append(f"  %{pfx}_c_{bt} = phi <64 x float> [ %{pfx}_cinit_{bt}, %{pfx}_pre ], [ %{pfx}_cn_{bt}, %{pfx}_kl ]\n")
    lines.append(
        f"  %{pfx}_kok = icmp ult i32 %{pfx}_kc, {K_end_var}\n"
        f"  br i1 %{pfx}_kok, label %{pfx}_kb, label %{pfx}_kd\n"
        f"{pfx}_kb:\n"
        f"  %{pfx}_kc64 = zext i32 %{pfx}_kc to i64\n"
    )
    if codec == "bin1b":
        lines.append(f"  %{pfx}_w0 = lshr i32 %{pfx}_kc, 5\n  %{pfx}_wi = add nuw i32 %{pfx}_w0, %l16\n")
    else:
        wsh = 3 if codec == "slut4b" else 4
        lines.append(f"  %{pfx}_w0 = lshr i32 %{pfx}_kc, {wsh}\n  %{pfx}_wi = add nuw i32 %{pfx}_w0, %lane\n")
    lines.append(
        f"  %{pfx}_wi64 = zext i32 %{pfx}_wi to i64\n"
        f"  %{pfx}_si = lshr i32 %{pfx}_wi, {s_sh}\n"
        f"  %{pfx}_si64 = zext i32 %{pfx}_si to i64\n"
    )
    # Keep ONLY scalar pk_r (i32) & sh_r (half) live across sub-tiles -> 12 scalar regs instead of 48 vector regs!
    for r in range(8):
        lines.append(
            f"  %{pfx}_widx_{r} = add nuw i64 %{pfx}_wb_{r}, %{pfx}_wi64\n"
            f"  %{pfx}_wp_{r} = getelementptr inbounds i32, i32 addrspace(1)* %W_U32, i64 %{pfx}_widx_{r}\n"
            f"  %{pfx}_pk_{r} = load i32, i32 addrspace(1)* %{pfx}_wp_{r}, align 4\n"
            f"  %{pfx}_sidx_{r} = add nuw i64 %{pfx}_sb_{r}, %{pfx}_si64\n"
            f"  %{pfx}_sp_{r} = getelementptr inbounds half, half addrspace(1)* %W_F16, i64 %{pfx}_sidx_{r}\n"
            f"  %{pfx}_sh_{r} = load half, half addrspace(1)* %{pfx}_sp_{r}, align 2\n"
        )

    cur_c = [f"%{pfx}_c_{bt}" for bt in range(nb)]
    for g in range(n_sub):
        buf_off = (g & 1) * (B * _SM_STR)  # Double-buffered @sm_x -> ONLY 1 wg.barrier per 128 K!
        lines.append(f"  %{pfx}_sk_{g} = add nuw i64 %{pfx}_kc64, {g * 128}\n")
        lines.append(_emit_mma_x_load_128(
            B=B, n_threads=n_threads, x_buf=x_buf, x_base_off=x_base_off, x_stride=x_stride,
            sub_k_var=f"%{pfx}_sk_{g}", x_is_half=x_is_half, x_scale64=x_scale64, sm_x_buf_off=buf_off, pfx=f"{pfx}_lx{g}",
        ))
        if codec == "bin1b":
            # Compute bin1b shift vector ONCE per g (not 8x!)
            lines.append(
                f"  %{pfx}_shb_{g} = add nuw i32 %hhi4, {g * 8}\n"
                f"  %{pfx}_sh0_{g} = insertelement <4 x i32> undef, i32 %{pfx}_shb_{g}, i64 0\n"
                f"  %{pfx}_shv_{g} = shufflevector <4 x i32> %{pfx}_sh0_{g}, <4 x i32> undef, <4 x i32> zeroinitializer\n"
                f"  %{pfx}_shf_{g} = add nuw <4 x i32> %{pfx}_shv_{g}, <i32 0, i32 1, i32 2, i32 3>\n"
            )
        for r in range(8):
            lines.append(
                f"  %{pfx}_p0_{r}_{g} = insertelement <4 x i32> undef, i32 %{pfx}_pk_{r}, i64 0\n"
                f"  %{pfx}_pv_{r}_{g} = shufflevector <4 x i32> %{pfx}_p0_{r}_{g}, <4 x i32> undef, <4 x i32> zeroinitializer\n"
                f"  %{pfx}_s0_{r}_{g} = insertelement <4 x half> undef, half %{pfx}_sh_{r}, i64 0\n"
                f"  %{pfx}_sv_{r}_{g} = shufflevector <4 x half> %{pfx}_s0_{r}_{g}, <4 x half> undef, <4 x i32> zeroinitializer\n"
            )
            if codec == "slut4b":
                sh0 = g * 16
                lines.append(
                    f"  %{pfx}_ls_{r}_{g} = lshr <4 x i32> %{pfx}_pv_{r}_{g}, <i32 {sh0}, i32 {sh0+4}, i32 {sh0+8}, i32 {sh0+12}>\n"
                    f"  %{pfx}_an_{r}_{g} = and <4 x i32> %{pfx}_ls_{r}_{g}, <i32 15, i32 15, i32 15, i32 15>\n"
                    f"  %{pfx}_qi_{r}_{g} = trunc <4 x i32> %{pfx}_an_{r}_{g} to <4 x i16>\n"
                    f"  %{pfx}_qh_{r}_{g} = uitofp <4 x i16> %{pfx}_qi_{r}_{g} to <4 x half>\n"
                    f"  %{pfx}_qc_{r}_{g} = fadd fast <4 x half> %{pfx}_qh_{r}_{g}, <half 0xHC780, half 0xHC780, half 0xHC780, half 0xHC780>\n"
                    f"  %{pfx}_wh_{r}_{g} = fmul fast <4 x half> %{pfx}_qc_{r}_{g}, %{pfx}_sv_{r}_{g}\n"
                )
            elif codec == "slut2b":
                sh0 = g * 8
                lines.append(
                    f"  %{pfx}_ls_{r}_{g} = lshr <4 x i32> %{pfx}_pv_{r}_{g}, <i32 {sh0}, i32 {sh0+2}, i32 {sh0+4}, i32 {sh0+6}>\n"
                    f"  %{pfx}_an_{r}_{g} = and <4 x i32> %{pfx}_ls_{r}_{g}, <i32 3, i32 3, i32 3, i32 3>\n"
                    f"  %{pfx}_qi_{r}_{g} = trunc <4 x i32> %{pfx}_an_{r}_{g} to <4 x i16>\n"
                    f"  %{pfx}_qh_{r}_{g} = uitofp <4 x i16> %{pfx}_qi_{r}_{g} to <4 x half>\n"
                    f"  %{pfx}_qc_{r}_{g} = fadd fast <4 x half> %{pfx}_qh_{r}_{g}, <half 0xHBE00, half 0xHBE00, half 0xHBE00, half 0xHBE00>\n"
                    f"  %{pfx}_wh_{r}_{g} = fmul fast <4 x half> %{pfx}_qc_{r}_{g}, %{pfx}_sv_{r}_{g}\n"
                )
            elif codec == "bin1b":
                lines.append(
                    f"  %{pfx}_si16_{r}_{g} = bitcast <4 x half> %{pfx}_sv_{r}_{g} to <4 x i16>\n"
                    f"  %{pfx}_ls_{r}_{g} = lshr <4 x i32> %{pfx}_pv_{r}_{g}, %{pfx}_shf_{g}\n"
                    f"  %{pfx}_qi_{r}_{g} = trunc <4 x i32> %{pfx}_ls_{r}_{g} to <4 x i16>\n"
                    f"  %{pfx}_sg_{r}_{g} = shl <4 x i16> %{pfx}_qi_{r}_{g}, <i16 15, i16 15, i16 15, i16 15>\n"
                    f"  %{pfx}_xx_{r}_{g} = xor <4 x i16> %{pfx}_si16_{r}_{g}, %{pfx}_sg_{r}_{g}\n"
                    f"  %{pfx}_wh_{r}_{g} = bitcast <4 x i16> %{pfx}_xx_{r}_{g} to <4 x half>\n"
                )
            lines.append(
                f"  %{pfx}_swo_{r}_{g} = add nuw i64 %sg_w_off, {r * _SM_STR}\n"
                f"  %{pfx}_swi_{r}_{g} = add nuw i64 %{pfx}_swo_{r}_{g}, %l4_64\n"
                f"  %{pfx}_swp_{r}_{g} = getelementptr inbounds half, half addrspace(3)* %sm_w, i64 %{pfx}_swi_{r}_{g}\n"
                f"  %{pfx}_swv_{r}_{g} = bitcast half addrspace(3)* %{pfx}_swp_{r}_{g} to <4 x half> addrspace(3)*\n"
                f"  store <4 x half> %{pfx}_wh_{r}_{g}, <4 x half> addrspace(3)* %{pfx}_swv_{r}_{g}, align 8\n"
            )
        for k8 in range(0, 128, 8):
            lines.append(
                f"  %{pfx}_wko_{g}_{k8} = add nuw i64 %sg_w_off, {k8}\n"
                f"  %{pfx}_wkp_{g}_{k8} = getelementptr inbounds half, half addrspace(3)* %sm_w, i64 %{pfx}_wko_{g}_{k8}\n"
                f"  %{pfx}_mb_{g}_{k8} = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(half addrspace(3)* nocapture readonly %{pfx}_wkp_{g}_{k8}, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 {_SM_STR}, i64 1>, <2 x i64> zeroinitializer) #17\n"
            )
            for bt in range(nb):
                lines.append(
                    f"  %{pfx}_xkp_{g}_{k8}_{bt} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 {buf_off + bt * 8 * _SM_STR + k8}\n"
                    f"  %{pfx}_ma_{g}_{k8}_{bt} = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(half addrspace(3)* nocapture readonly %{pfx}_xkp_{g}_{k8}_{bt}, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 {_SM_STR}>, <2 x i64> zeroinitializer) #17\n"
                    f"  %{pfx}_cm_{g}_{k8}_{bt} = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %{pfx}_ma_{g}_{k8}_{bt}, <64 x half> %{pfx}_mb_{g}_{k8}, <64 x float> {cur_c[bt]}) #15\n"
                )
                cur_c[bt] = f"%{pfx}_cm_{g}_{k8}_{bt}"

    lines.append(f"  br label %{pfx}_kl\n{pfx}_kl:\n")
    for bt in range(nb):
        lines.append(f"  %{pfx}_cn_{bt} = fadd fast <64 x float> {cur_c[bt]}, zeroinitializer\n")
    lines.append(f"  %{pfx}_kcn = add nuw i32 %{pfx}_kc, {k_chunk}\n  br label %{pfx}_kh\n{pfx}_kd:\n")
    return "".join(lines), [f"%{pfx}_c_{bt}" for bt in range(nb)], f"{pfx}_kd"


def _objc_msgsend_addr(rt: Any) -> int:
    return int(ctypes.cast(rt.msg_void, ctypes.c_void_p).value or 0)


def _signal_shared_event_cpu(rt: Any, ev_handle: int, value: int) -> None:
    if not hasattr(rt, "_msg_void_u64"):
        rt._msg_void_u64 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)(
            _objc_msgsend_addr(rt)
        )
    rt._msg_void_u64(ev_handle, rt.sel(b"setSignaledValue:"), int(value))


def _wait_cbs_gpu_ms(cbs: list[Any]) -> tuple[float, list[tuple[float, float]]]:
    """Wait on MetalPendingCommandBuffers and return (gpu_span_ms, [(start_s, end_s), ...])."""
    if not cbs:
        return 0.0, []
    rt = cbs[0]._rt
    if not hasattr(rt, "_msg_f64"):
        rt._msg_f64 = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p)(
            _objc_msgsend_addr(rt)
        )
    sel_s = rt.sel(b"GPUStartTime")
    sel_e = rt.sel(b"GPUEndTime")
    wins: list[tuple[float, float]] = []
    for cb in cbs:
        h = cb._cmd_buf
        if h:
            rt.v(h, b"waitUntilCompleted")
            ts = float(rt._msg_f64(h, sel_s))
            te = float(rt._msg_f64(h, sel_e))
            wins.append((ts, te))
        cb.wait()
    if not wins:
        return 0.0, []
    valid = [(s, e) for s, e in wins if e > s and s > 0.0]
    if not valid:
        return 0.0, wins
    span_ms = (max(e for _, e in valid) - min(s for s, _ in valid)) * 1e3
    return span_ms, wins


def _emit_mma_linear_kernel(
    builder: AirModuleBuilder,
    name: str,
    *,
    codec: str,
    B: int,
    n_sgs: int,
    w_meta_idx: int,
    sw_meta_idx: int,
    n_expr: str | int,
    k_expr: str | int,
    x_base_off: int,
    x_stride: int,
    x_is_half: bool,
    x_scale64: bool,
    out_act_off: int,
    out_stride: int,
    post_scale: float = 1.0,
    epilogue: str = "bf16",  # "bf16" | "geglu_half_div64" | "ple_gelu_mul_ep"
    ep_off: int = 0,
    ep_stride: int = 256,
    separate_x_buf: bool = False,
    k_splits: int = 1,
    x_ple_strips: int = 0,
) -> str:
    """Emit a standalone FP16 simdgroup_matrix_8x8 linear kernel (8 rows/sg x B tokens, double-buffered @sm_x, optional split-K)."""
    wpu, _, _ = _codec_params(codec)
    nb = B // 8
    n_threads = n_sgs * 32
    sm_x_h = 2 * B * _SM_STR
    sm_w_h = n_sgs * 8 * _SM_STR
    sm_c_f = n_sgs * 64
    ks = max(1, int(k_splits))
    args_l: list[tuple[str, str, str]] = [
        ("buf_r",  "i32",    "W_U32"),
        ("buf_r",  "half",   "W_F16"),
        ("buf_r",  "i64",    "META"),
        ("buf_rw", "bfloat", "ACT"),
    ]
    if separate_x_buf:
        args_l.append(("buf_r", "bfloat", "X_IN"))
    args_l.extend([("buf_r", "i32", "LYR_CFG"), ("tid", "", "tid"), ("group_u1", "", "group")])
    dyn_args = tuple(args_l)
    tg_decls = (
        f"@{name}_smx = internal unnamed_addr addrspace(3) global [{sm_x_h} x half] undef, align 16\n"
        f"@{name}_smw = internal unnamed_addr addrspace(3) global [{sm_w_h} x half] undef, align 16\n"
        f"@{name}_smc = internal unnamed_addr addrspace(3) global [{sm_c_f} x float] undef, align 16\n"
    )
    def _ld_m(idx: int, nm: str) -> str:
        return (
            f"  %mp_{nm} = add nuw i64 %mbase, {idx}\n"
            f"  %mptr_{nm} = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 %mp_{nm}\n"
            f"  %{nm} = load i64, i64 addrspace(1)* %mptr_{nm}, align 8\n"
        )

    lines: list[str] = [
        f"  %sm_x = bitcast [{sm_x_h} x half] addrspace(3)* @{name}_smx to half addrspace(3)*\n"
        f"  %sm_w = bitcast [{sm_w_h} x half] addrspace(3)* @{name}_smw to half addrspace(3)*\n"
        f"  %sm_c = bitcast [{sm_c_f} x float] addrspace(3)* @{name}_smc to float addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n"
        "  %lane = and i32 %tid, 31\n"
        "  %l16 = and i32 %lane, 15\n"
        "  %hhi = lshr i32 %lane, 4\n"
        "  %hhi4 = shl nuw i32 %hhi, 2\n"
        "  %l4 = shl nuw i32 %lane, 2\n"
        "  %l4_64 = zext i32 %l4 to i64\n"
        "  %sg64 = zext i32 %sg to i64\n"
        f"  %sg_w_off = mul nuw i64 %sg64, {8 * _SM_STR}\n"
        "  %sg_c_off = shl nuw i64 %sg64, 6\n"
        "  %lyr = load i32, i32 addrspace(1)* %LYR_CFG, align 4\n"
        "  %lyr64 = zext i32 %lyr to i64\n"
        "  %mbase = mul nuw i64 %lyr64, 24\n"
        + _ld_m(w_meta_idx, "o_w") + _ld_m(sw_meta_idx, "o_sw")
    ]
    if isinstance(n_expr, int):
        n_var = str(n_expr)
    else:
        idx_n = int(n_expr.split(":")[1])
        mul_n = int(n_expr.split(":")[2]) if len(n_expr.split(":")) > 2 else 1
        lines.append(_ld_m(idx_n, "n64") + "  %n_raw = trunc i64 %n64 to i32\n")
        if mul_n > 1:
            lines.append(f"  %n_val = mul nuw i32 %n_raw, {mul_n}\n")
            n_var = "%n_val"
        else:
            n_var = "%n_raw"
    if isinstance(k_expr, int):
        k_var = str(k_expr)
    else:
        idx_k = int(k_expr.split(":")[1])
        lines.append(_ld_m(idx_k, "k64") + "  %k_val = trunc i64 %k64 to i32\n")
        k_var = "%k_val"

    if ks > 1:
        lines.append(
            f"  %split_id = urem i32 %group, {ks}\n"
            f"  %row_grp = udiv i32 %group, {ks}\n"
            f"  %k_len = udiv i32 {k_var}, {ks}\n"
            "  %k_start = mul nuw i32 %split_id, %k_len\n"
            "  %k_end = add nuw i32 %k_start, %k_len\n"
            "  %split64 = zext i32 %split_id to i64\n"
            f"  %strip_off = mul nuw i64 %split64, {B * out_stride}\n"
            f"  %out_base = add nuw i64 %strip_off, {out_act_off}\n"
        )
        k_start_var, k_end_var, grp_var, out_base_var = "%k_start", "%k_end", "%row_grp", "%out_base"
    else:
        k_start_var, k_end_var, grp_var, out_base_var = "0", k_var, "%group", str(out_act_off)

    lines.append(
        f"  %wpr = udiv i32 {k_var}, {wpu}\n"
        f"  %spr = lshr i32 {k_var}, 7\n"
        "  %wpr64 = zext i32 %wpr to i64\n"
        "  %spr64 = zext i32 %spr to i64\n"
        f"  %tg_r0 = mul nuw i32 {grp_var}, {n_sgs * 8}\n"
        "  %sg_r0 = shl nuw i32 %sg, 3\n"
        "  %row0 = add nuw i32 %tg_r0, %sg_r0\n"
        f"  %do_sg = icmp ult i32 %row0, {n_var}\n"
        "  br i1 %do_sg, label %go, label %exit\n"
        "go:\n"
    )
    k_ir, c_vars, _ = _emit_mma_k_loop_ir(
        codec=codec, B=B, n_sgs=n_sgs, K_start_var=k_start_var, K_end_var=k_end_var,
        wpr64_var="%wpr64", spr64_var="%spr64",
        w_off_var="%o_w", sw_off_var="%o_sw", row0_var="%row0", n_lim_var=n_var,
        x_buf=("%X_IN" if separate_x_buf else ("%ACT_H" if x_is_half else "%ACT")), x_base_off=x_base_off, x_stride=x_stride,
        x_is_half=x_is_half, x_scale64=x_scale64, pfx="mm",
    )
    lines.append(k_ir)

    # Epilogue: store each 8x8 C tile into private @sm_c[sg*64] and write outputs!
    ps_hex = _f32_llvm_hex(post_scale)
    lines.append("  %smc_p = getelementptr inbounds float, float addrspace(3)* %sm_c, i64 %sg_c_off\n")
    for bt in range(nb):
        lines.append(
            f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> {c_vars[bt]}, float addrspace(3)* nocapture writeonly %smc_p, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #18\n"
        )
        if epilogue == "geglu_half_div64":
            lines.append(
                f"  %eb_{bt} = lshr i32 %lane, 2\n"
                f"  %ej_{bt} = and i32 %lane, 3\n"
                f"  %eg_c_{bt} = shl nuw i32 %ej_{bt}, 1\n"
                f"  %eb8_{bt} = shl nuw i32 %eb_{bt}, 3\n"
                f"  %egi_{bt} = or i32 %eb8_{bt}, %eg_c_{bt}\n"
                f"  %eui_{bt} = or i32 %egi_{bt}, 1\n"
                f"  %egi64_{bt} = zext i32 %egi_{bt} to i64\n"
                f"  %eui64_{bt} = zext i32 %eui_{bt} to i64\n"
                f"  %egp_{bt} = getelementptr inbounds float, float addrspace(3)* %smc_p, i64 %egi64_{bt}\n"
                f"  %eup_{bt} = getelementptr inbounds float, float addrspace(3)* %smc_p, i64 %eui64_{bt}\n"
                f"  %egv_{bt} = load float, float addrspace(3)* %egp_{bt}, align 4\n"
                f"  %euv_{bt} = load float, float addrspace(3)* %eup_{bt}, align 4\n"
            )
            ge_ir, ge_v = _emit_gelu_clamp_ir(f"%egv_{bt}", f"ge_{bt}")
            lines.append(
                ge_ir
                + f"  %eh0_{bt} = fmul fast float {ge_v}, %euv_{bt}\n"
                f"  %ehs_{bt} = fmul fast float %eh0_{bt}, 0x3F90000000000000\n"
                f"  %ehh_{bt} = fptrunc float %ehs_{bt} to half\n"
                f"  %rbase_{bt} = lshr i32 %row0, 1\n"
                f"  %rff_{bt} = add nuw i32 %rbase_{bt}, %ej_{bt}\n"
                f"  %rff64_{bt} = zext i32 %rff_{bt} to i64\n"
                f"  %bg_{bt} = add nuw i32 %eb_{bt}, {bt * 8}\n"
                f"  %bg64_{bt} = zext i32 %bg_{bt} to i64\n"
                f"  %bo_{bt} = mul nuw i64 %bg64_{bt}, {out_stride}\n"
                f"  %oi0_{bt} = add nuw i64 %bo_{bt}, %rff64_{bt}\n"
                f"  %oi_{bt} = add nuw i64 %oi0_{bt}, {out_base_var}\n"
                f"  %op_{bt} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %oi_{bt}\n"
                f"  store half %ehh_{bt}, half addrspace(1)* %op_{bt}, align 2\n"
            )
        else:
            for h in range(2):
                lines.append(
                    f"  %el_{bt}_{h} = add nuw i32 %lane, {h * 32}\n"
                    f"  %el64_{bt}_{h} = zext i32 %el_{bt}_{h} to i64\n"
                    f"  %eb_{bt}_{h} = lshr i32 %el_{bt}_{h}, 3\n"
                    f"  %er_{bt}_{h} = and i32 %el_{bt}_{h}, 7\n"
                    f"  %gr_{bt}_{h} = add nuw i32 %row0, %er_{bt}_{h}\n"
                    f"  %rok_{bt}_{h} = icmp ult i32 %gr_{bt}_{h}, {n_var}\n"
                    f"  br i1 %rok_{bt}_{h}, label %st_{bt}_{h}, label %sn_{bt}_{h}\n"
                    f"st_{bt}_{h}:\n"
                    f"  %cp_{bt}_{h} = getelementptr inbounds float, float addrspace(3)* %smc_p, i64 %el64_{bt}_{h}\n"
                    f"  %cv0_{bt}_{h} = load float, float addrspace(3)* %cp_{bt}_{h}, align 4\n"
                )
                val_s = f"%cv0_{bt}_{h}"
                if post_scale != 1.0:
                    lines.append(f"  %cvs_{bt}_{h} = fmul fast float {val_s}, {ps_hex}\n")
                    val_s = f"%cvs_{bt}_{h}"
                lines.append(
                    f"  %gr64_{bt}_{h} = zext i32 %gr_{bt}_{h} to i64\n"
                    f"  %bg_{bt}_{h} = add nuw i32 %eb_{bt}_{h}, {bt * 8}\n"
                    f"  %bg64_{bt}_{h} = zext i32 %bg_{bt}_{h} to i64\n"
                )
                if epilogue == "ple_gelu_mul_ep":
                    ge_ir, ge_v = _emit_gelu_clamp_ir(val_s, f"pge_{bt}_{h}")
                    lines.append(
                        ge_ir
                        + f"  %epbo_{bt}_{h} = mul nuw i64 %bg64_{bt}_{h}, {ep_stride}\n"
                        f"  %epi0_{bt}_{h} = add nuw i64 %epbo_{bt}_{h}, %gr64_{bt}_{h}\n"
                        f"  %epi_{bt}_{h} = add nuw i64 %epi0_{bt}_{h}, {ep_off}\n"
                        f"  %epp_{bt}_{h} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %epi_{bt}_{h}\n"
                        f"  %epb_{bt}_{h} = load bfloat, bfloat addrspace(1)* %epp_{bt}_{h}, align 2\n"
                        f"  %epf_{bt}_{h} = fpext bfloat %epb_{bt}_{h} to float\n"
                        f"  %mv_{bt}_{h} = fmul fast float {ge_v}, %epf_{bt}_{h}\n"
                    )
                    val_s = f"%mv_{bt}_{h}"
                lines.append(
                    f"  %ob_{bt}_{h} = fptrunc float {val_s} to bfloat\n"
                    f"  %bo_{bt}_{h} = mul nuw i64 %bg64_{bt}_{h}, {out_stride}\n"
                    f"  %oi0_{bt}_{h} = add nuw i64 %bo_{bt}_{h}, %gr64_{bt}_{h}\n"
                    f"  %oi_{bt}_{h} = add nuw i64 %oi0_{bt}_{h}, {out_base_var}\n"
                    f"  %op_{bt}_{h} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %oi_{bt}_{h}\n"
                    f"  store bfloat %ob_{bt}_{h}, bfloat addrspace(1)* %op_{bt}_{h}, align 2\n"
                    f"  br label %sn_{bt}_{h}\nsn_{bt}_{h}:\n"
                )
    lines.append("  br label %exit\nexit:\n  ret void\n}\n")
    ir = f"\n{tg_decls}define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n{''.join(lines)}"
    builder._register(AirKernelSpec(name, "air_dyn", n_threads, dyn_args=dyn_args), ir)
    return name


def _emit_mma_lm_head_topk_kernel(
    builder: AirModuleBuilder,
    name: str,
    *,
    codec: str,
    B: int,
    G: int = 256,
    D: int = 1536,
    xrot_off: int = 0,
    softcap: float = 30.0,
) -> str:
    """Hardware FP16 simdgroup_matrix_8x8 262k fused lm_head + softcap(30) + per-TG argmax for B=8/16!"""
    wpu, _, _ = _codec_params(codec)
    WPR = D // wpu
    SPR = D // 128
    nb = B // 8
    n_sgs = 4
    n_threads = n_sgs * 32
    sm_x_h = 2 * B * _SM_STR
    sm_w_h = n_sgs * 8 * _SM_STR
    sm_c_f = n_sgs * 64
    neg_inf = _f32_llvm_hex(-1e30)
    sc_h = _f32_llvm_hex(softcap)
    inv_sc_h = _f32_llvm_hex(1.0 / softcap) if softcap > 0.0 else _F32_ONE
    c_n15, c_p15 = _f32_llvm_hex(-15.0), _f32_llvm_hex(15.0)

    dyn_args = (
        ("buf_r",  "i32",    "W_U32"),
        ("buf_r",  "half",   "W_F16"),
        ("buf_r",  "i64",    "LM_META"),
        ("buf_r",  "bfloat", "ACT"),
        ("buf_w",  "float",  "OUT_VAL"),
        ("buf_w",  "i32",    "OUT_ID"),
        ("tid",    "",       "tid"),
        ("group_u1", "",     "group"),
    )
    tg_decls = (
        f"@{name}_smx = internal unnamed_addr addrspace(3) global [{sm_x_h} x half] undef, align 16\n"
        f"@{name}_smw = internal unnamed_addr addrspace(3) global [{sm_w_h} x half] undef, align 16\n"
        f"@{name}_smc = internal unnamed_addr addrspace(3) global [{sm_c_f} x float] undef, align 16\n"
        f"@{name}_bv = internal unnamed_addr addrspace(3) global [{B * n_sgs} x float] undef, align 16\n"
        f"@{name}_bi = internal unnamed_addr addrspace(3) global [{B * n_sgs} x i32] undef, align 16\n"
    )
    lines: list[str] = [
        f"  %sm_x = bitcast [{sm_x_h} x half] addrspace(3)* @{name}_smx to half addrspace(3)*\n"
        f"  %sm_w = bitcast [{sm_w_h} x half] addrspace(3)* @{name}_smw to half addrspace(3)*\n"
        f"  %sm_c = bitcast [{sm_c_f} x float] addrspace(3)* @{name}_smc to float addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %l16 = and i32 %lane, 15\n"
        "  %hhi = lshr i32 %lane, 4\n  %hhi4 = shl nuw i32 %hhi, 2\n  %l4 = shl nuw i32 %lane, 2\n  %l4_64 = zext i32 %l4 to i64\n"
        "  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n"
        f"  %sg_w_off = mul nuw i64 %sg64, {8 * _SM_STR}\n  %sg_c_off = shl nuw i64 %sg64, 6\n"
        "  %smc_p = getelementptr inbounds float, float addrspace(3)* %sm_c, i64 %sg_c_off\n"
        "  %lm_wo = load i64, i64 addrspace(1)* %LM_META, align 8\n"
        "  %lm_sp = getelementptr inbounds i64, i64 addrspace(1)* %LM_META, i64 1\n"
        "  %lm_so = load i64, i64 addrspace(1)* %lm_sp, align 8\n"
        "  %lm_vp = getelementptr inbounds i64, i64 addrspace(1)* %LM_META, i64 2\n"
        "  %lm_v64 = load i64, i64 addrspace(1)* %lm_vp, align 8\n"
        "  %lm_v = trunc i64 %lm_v64 to i32\n"
        f"  %rtg0 = add nuw i32 %lm_v, {G - 1}\n  %rtg1 = udiv i32 %rtg0, {G}\n"
        f"  %rtg2 = add nuw i32 %rtg1, {n_sgs * 8 - 1}\n  %rtg = and i32 %rtg2, -{n_sgs * 8}\n"
        "  %rb = mul nuw i32 %group, %rtg\n  %re0 = add nuw i32 %rb, %rtg\n"
        "  %rlt = icmp ult i32 %re0, %lm_v\n  %re = select i1 %rlt, i32 %re0, i32 %lm_v\n"
        "  %sg_r0 = shl nuw i32 %sg, 3\n  %r0_init = add nuw i32 %rb, %sg_r0\n"
        f"  %is_blane = icmp ult i32 %lane, {B}\n"
        "  br label %rh\nrh:\n"
        "  %row = phi i32 [ %r0_init, %entry ], [ %rown, %rl ]\n"
    ]
    lines.append(
        f"  %bv = phi float [ {neg_inf}, %entry ], [ %bv_n, %rl ]\n"
        "  %bi = phi i32 [ 0, %entry ], [ %bi_n, %rl ]\n"
        "  %rok = icmp ult i32 %row, %re\n  br i1 %rok, label %rbody, label %rdone\nrbody:\n"
    )
    k_ir, c_vars, _ = _emit_mma_k_loop_ir(
        codec=codec, B=B, n_sgs=n_sgs, K_start_var="0", K_end_var=str(D), wpr64_var=str(WPR), spr64_var=str(SPR),
        w_off_var="%lm_wo", sw_off_var="%lm_so", row0_var="%row", n_lim_var="%re",
        x_buf="%ACT_H", x_base_off=xrot_off, x_stride=D, x_is_half=True, x_scale64=False, pfx="lm",
    )
    lines.append(k_ir)
    # Each lane l in 0..B-1 scans the 8 output rows for its OWN batch token b=l!
    cur_bv, cur_bi = "%bv", "%bi"
    for bt in range(nb):
        lines.append(
            f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> {c_vars[bt]}, float addrspace(3)* nocapture writeonly %smc_p, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #18\n"
            f"  %in_bt_{bt} = icmp uge i32 %lane, {bt * 8}\n"
            f"  %in_bt2_{bt} = icmp ult i32 %lane, {(bt + 1) * 8}\n"
            f"  %do_bt_{bt} = and i1 %in_bt_{bt}, %in_bt2_{bt}\n"
            f"  %bl_{bt} = sub i32 %lane, {bt * 8}\n"
            f"  %blc_{bt} = select i1 %do_bt_{bt}, i32 %bl_{bt}, i32 0\n"
            f"  %bl8_{bt} = shl nuw i32 %blc_{bt}, 3\n"
        )
        for c_i in range(8):
            lines.append(
                f"  %ci_{bt}_{c_i} = or i32 %bl8_{bt}, {c_i}\n"
                f"  %ci64_{bt}_{c_i} = zext i32 %ci_{bt}_{c_i} to i64\n"
                f"  %cp_{bt}_{c_i} = getelementptr inbounds float, float addrspace(3)* %smc_p, i64 %ci64_{bt}_{c_i}\n"
                f"  %cv_{bt}_{c_i} = load float, float addrspace(3)* %cp_{bt}_{c_i}, align 4\n"
                f"  %rr_{bt}_{c_i} = add nuw i32 %row, {c_i}\n"
                f"  %rvok_{bt}_{c_i} = icmp ult i32 %rr_{bt}_{c_i}, %re\n"
                f"  %vok_{bt}_{c_i} = and i1 %do_bt_{bt}, %rvok_{bt}_{c_i}\n"
            )
            if softcap > 0.0:
                lines.append(
                    f"  %sd0_{bt}_{c_i} = fmul fast float %cv_{bt}_{c_i}, {inv_sc_h}\n"
                    f"  %sd_{bt}_{c_i} = call fast float @air.fast_clamp.f32(float %sd0_{bt}_{c_i}, float {c_n15}, float {c_p15}) #11\n"
                    f"  %st_{bt}_{c_i} = call fast float @air.fast_tanh.f32(float %sd_{bt}_{c_i}) #11\n"
                    f"  %lg0_{bt}_{c_i} = fmul fast float %st_{bt}_{c_i}, {sc_h}\n"
                )
                lv = f"%lg0_{bt}_{c_i}"
            else:
                lv = f"%cv_{bt}_{c_i}"
            lines.append(
                f"  %lg_{bt}_{c_i} = select i1 %vok_{bt}_{c_i}, float {lv}, float {neg_inf}\n"
                f"  %gt_{bt}_{c_i} = fcmp fast ogt float %lg_{bt}_{c_i}, {cur_bv}\n"
                f"  %nbv_{bt}_{c_i} = select i1 %gt_{bt}_{c_i}, float %lg_{bt}_{c_i}, float {cur_bv}\n"
                f"  %nbi_{bt}_{c_i} = select i1 %gt_{bt}_{c_i}, i32 %rr_{bt}_{c_i}, i32 {cur_bi}\n"
            )
            cur_bv, cur_bi = f"%nbv_{bt}_{c_i}", f"%nbi_{bt}_{c_i}"
    lines.append(
        f"  br label %rl\nrl:\n"
        f"  %bv_n = fadd fast float {cur_bv}, {_F32_ZERO}\n"
        f"  %bi_n = add i32 {cur_bi}, 0\n"
        f"  %rown = add nuw i32 %row, {n_sgs * 8}\n"
        "  br label %rh\nrdone:\n"
        "  br i1 %is_blane, label %st_sg, label %st_dn\nst_sg:\n"
        f"  %l64 = zext i32 %lane to i64\n  %sbo = mul nuw i64 %sg64, {B}\n  %sbi = add nuw i64 %sbo, %l64\n"
        f"  %bvp = getelementptr inbounds [{B * n_sgs} x float], [{B * n_sgs} x float] addrspace(3)* @{name}_bv, i64 0, i64 %sbi\n"
        f"  %bip = getelementptr inbounds [{B * n_sgs} x i32], [{B * n_sgs} x i32] addrspace(3)* @{name}_bi, i64 0, i64 %sbi\n"
        "  store float %bv, float addrspace(3)* %bvp, align 4\n"
        "  store i32 %bi, i32 addrspace(3)* %bip, align 4\n"
        "  br label %st_dn\nst_dn:\n"
        "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %do_out = icmp ult i32 %tid, {B}\n"
        "  br i1 %do_out, label %red, label %exit\nred:\n"
        "  %t64 = zext i32 %tid to i64\n"
        f"  %rv0p = getelementptr inbounds [{B * n_sgs} x float], [{B * n_sgs} x float] addrspace(3)* @{name}_bv, i64 0, i64 %t64\n"
        f"  %ri0p = getelementptr inbounds [{B * n_sgs} x i32], [{B * n_sgs} x i32] addrspace(3)* @{name}_bi, i64 0, i64 %t64\n"
        "  %fv0 = load float, float addrspace(3)* %rv0p, align 4\n"
        "  %fi0 = load i32, i32 addrspace(3)* %ri0p, align 4\n"
    )
    fv_c, fi_c = "%fv0", "%fi0"
    for si in range(1, n_sgs):
        lines.append(
            f"  %si_{si} = add nuw i64 %t64, {si * B}\n"
            f"  %rvp_{si} = getelementptr inbounds [{B * n_sgs} x float], [{B * n_sgs} x float] addrspace(3)* @{name}_bv, i64 0, i64 %si_{si}\n"
            f"  %rip_{si} = getelementptr inbounds [{B * n_sgs} x i32], [{B * n_sgs} x i32] addrspace(3)* @{name}_bi, i64 0, i64 %si_{si}\n"
            f"  %fvs_{si} = load float, float addrspace(3)* %rvp_{si}, align 4\n"
            f"  %fis_{si} = load i32, i32 addrspace(3)* %rip_{si}, align 4\n"
            f"  %fc_{si} = fcmp fast ogt float %fvs_{si}, {fv_c}\n"
            f"  %fv_{si} = select i1 %fc_{si}, float %fvs_{si}, float {fv_c}\n"
            f"  %fi_{si} = select i1 %fc_{si}, i32 %fis_{si}, i32 {fi_c}\n"
        )
        fv_c, fi_c = f"%fv_{si}", f"%fi_{si}"
    lines.append(
        f"  %bo_out = mul nuw i64 %t64, {G}\n  %oi_out = add nuw i64 %bo_out, %g64\n"
        "  %ovp = getelementptr inbounds float, float addrspace(1)* %OUT_VAL, i64 %oi_out\n"
        "  %oip = getelementptr inbounds i32, i32 addrspace(1)* %OUT_ID, i64 %oi_out\n"
        f"  store float {fv_c}, float addrspace(1)* %ovp, align 4\n"
        f"  store i32 {fi_c}, i32 addrspace(1)* %oip, align 4\n"
        "  br label %exit\nexit:\n  ret void\n}\n"
    )
    ir = f"\n{tg_decls}define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n{''.join(lines)}"
    builder._register(AirKernelSpec(name, "air_dyn", n_threads, dyn_args=dyn_args), ir)
    return name


def _emit_mma_aux_kernels(
    builder: AirModuleBuilder,
    *,
    D: int,
    B: int,
    use_fwht64: bool,
    kv_len_sliding: int,
    kv_len_global: int,
    mqa_splits: int,
    lay: Mapping[str, int],
    oproj_splits: int = 2,
    wd_splits: int = 4,
) -> list[str]:
    """Emit init RMS+FWHT64, MQA split/combine (sliding & global), 3 PostNorms, and hidden-state tap copy."""
    OFF_X, OFF_RES, OFF_TMP, OFF_YP = lay["OFF_X"], lay["OFF_RES"], lay["OFF_TMP"], lay["OFF_YP"]
    OFF_Q, OFF_AO, OFF_XROT = lay["OFF_Q"], lay["OFF_AO"], lay["OFF_XROT"]
    STR_D, STR_Q, STR_AO, STR_XROT = lay["STR_D"], lay["STR_Q"], lay["STR_AO"], lay["STR_XROT"]
    eff_mask = (~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)
    rad_hoist = _emit_rad_sign_hoist(eff_mask) + "\n" if use_fwht64 else ""
    inv_d, eps_h = _f32_llvm_hex(1.0 / float(D)), _f32_llvm_hex(1e-6)
    knames: list[str] = []

    # 1. st_init_rms
    init_args = (("buf_rw", "bfloat", "ACT"), ("tid", "", "tid"), ("group_u1", "", "group"))
    init_lines = [
        f"@m_init_smf = internal unnamed_addr addrspace(3) global [{D} x float] undef, align 16\n"
        "@m_init_smr = internal unnamed_addr addrspace(3) global [8 x float] undef, align 16\n"
        f"define void @st_init_rms({_format_air_sig(init_args)}) local_unnamed_addr #0 {{\nentry:\n"
        f"  %sm_f = bitcast [{D} x float] addrspace(3)* @m_init_smf to float addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n  %sg64_sh = shl nuw i32 %sg, 6\n"
        "  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n"
        "  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n  %is_l0 = icmp eq i32 %lane, 0\n"
        f"{rad_hoist}"
        f"  %xb = mul nuw i64 %g64, {STR_D}\n  %rb = mul nuw i64 %g64, {STR_XROT}\n  %ro = add nuw i64 %rb, {OFF_XROT}\n"
        "  br label %h\nh:\n  %ix = phi i32 [ %tid, %entry ], [ %ixn, %b ]\n"
        f"  %sq = phi float [ {_F32_ZERO}, %entry ], [ %sqn, %b ]\n"
        f"  %ok = icmp ult i32 %ix, {D}\n  br i1 %ok, label %b, label %d\nb:\n"
        "  %ix64 = zext i32 %ix to i64\n  %ixi = add nuw i64 %xb, %ix64\n"
        "  %ixp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %ixi\n"
        "  %ixb = load bfloat, bfloat addrspace(1)* %ixp, align 2\n  %ixf = fpext bfloat %ixb to float\n"
        "  %sfp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ix64\n"
        "  store float %ixf, float addrspace(3)* %sfp, align 4\n"
        "  %sqn = call fast float @air.fma.f32(float %ixf, float %ixf, float %sq) #11\n"
        "  %ixn = add nuw i32 %ix, 256\n  br label %h\nd:\n"
        "  %sgs = call fast float @air.simd_sum.f32(float %sq) #15\n  br i1 %is_l0, label %st, label %sd\nst:\n"
        "  %rp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @m_init_smr, i64 0, i64 %sg64\n"
        "  store float %sgs, float addrspace(3)* %rp, align 4\n  br label %sd\nsd:\n"
        "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        "  %lt = icmp ult i32 %lane, 8\n  %li = select i1 %lt, i32 %lane, i32 0\n  %li64 = zext i32 %li to i64\n"
        "  %lp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @m_init_smr, i64 0, i64 %li64\n"
        f"  %lv = load float, float addrspace(3)* %lp, align 4\n  %lm = select i1 %lt, float %lv, float {_F32_ZERO}\n"
        f"  %tot = call fast float @air.simd_sum.f32(float %lm) #15\n  %ms = fmul fast float %tot, {inv_d}\n"
        f"  %me = fadd fast float %ms, {eps_h}\n  %irms = call fast float @air.fast_rsqrt.f32(float %me) #11\n"
    ]
    for bi in range(D // 512):
        init_lines.append(
            f"  %c0_{bi} = add nuw i32 %sg64_sh, {bi * 512}\n  %c0l_{bi} = add nuw i32 %c0_{bi}, %lane2\n"
            f"  %c1l_{bi} = or i32 %c0l_{bi}, 1\n  %i0_{bi} = zext i32 %c0l_{bi} to i64\n  %i1_{bi} = zext i32 %c1l_{bi} to i64\n"
            f"  %p0_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %i0_{bi}\n"
            f"  %p1_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %i1_{bi}\n"
            f"  %v0_{bi} = load float, float addrspace(3)* %p0_{bi}, align 4\n  %v1_{bi} = load float, float addrspace(3)* %p1_{bi}, align 4\n"
            f"  %n0_{bi} = fmul fast float %v0_{bi}, %irms\n  %n1_{bi} = fmul fast float %v1_{bi}, %irms\n"
        )
        v0, v1 = f"%n0_{bi}", f"%n1_{bi}"
        if use_fwht64:
            fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", f"fw{bi}", apply_sign=True)
            init_lines.append(fw_ir + "\n")
        init_lines.append(
            f"  %h0_{bi} = fptrunc float {v0} to half\n  %h1_{bi} = fptrunc float {v1} to half\n"
            f"  %gi0_{bi} = add nuw i64 %i0_{bi}, %ro\n  %gi1_{bi} = add nuw i64 %i1_{bi}, %ro\n"
            f"  %gp0_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %gi0_{bi}\n"
            f"  %gp1_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %gi1_{bi}\n"
            f"  store half %h0_{bi}, half addrspace(1)* %gp0_{bi}, align 2\n  store half %h1_{bi}, half addrspace(1)* %gp1_{bi}, align 2\n"
        )
    init_lines.append("  ret void\n}\n")
    builder._register(AirKernelSpec("st_init_rms", "air_dyn", 256, dyn_args=init_args), "\n" + "".join(init_lines))
    knames.append("st_init_rms")

    # 2. MQA split + combine (sliding Dh=256, global Dh=512)
    for tag, hd, kvl in (("s", 256, kv_len_sliding), ("g", 512, kv_len_global)):
        v4_l = (hd // 32) // 4
        sc_h = _f32_llvm_hex(1.0 / math.sqrt(float(hd)))
        neg_inf, eps_s = _f32_llvm_hex(-1e30), _f32_llvm_hex(1e-9)
        tot_sp = B * mqa_splits
        chunk = (kvl + mqa_splits - 1) // mqa_splits
        mp_off = tot_sp * 8 * 512
        lp_off = mp_off + tot_sp * 8
        sp_args = (("buf_r", "bfloat", "ACT"), ("buf_r", "bfloat", "K_B"), ("buf_r", "bfloat", "V_B"), ("buf_w", "float", "MQA_P"), ("tid", "", "tid"), ("group_u1", "", "group"))
        sl = [
            f"\n@mmqa_{tag}_sm = internal unnamed_addr addrspace(3) global [1024 x half] undef, align 16\n"
            f"define void @st_mqa_split_{tag}({_format_air_sig(sp_args)}) local_unnamed_addr #0 {{\nentry:\n"
            f"  %sm_x = bitcast [1024 x half] addrspace(3)* @mmqa_{tag}_sm to half addrspace(3)*\n"
            "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %l4 = shl nuw i32 %lane, 2\n  %l4_64 = zext i32 %l4 to i64\n"
            "  %tid64 = zext i32 %tid to i64\n  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n  %is_l0 = icmp eq i32 %lane, 0\n"
            f"  %bid = udiv i32 %group, {mqa_splits}\n  %sid = urem i32 %group, {mqa_splits}\n  %bid64 = zext i32 %bid to i64\n"
            f"  %qbo = mul nuw i64 %bid64, {STR_Q}\n  %qb0 = mul nuw i64 %sg64, {hd}\n  %qb1 = add nuw i64 %qb0, %qbo\n  %qb = add nuw i64 %qb1, {OFF_Q}\n"
        ]
        qv4 = []
        for g in range(v4_l):
            sl.append(
                f"  %qi_{g} = add nuw i64 %qb, {g * 128}\n  %qix_{g} = add nuw i64 %qi_{g}, %l4_64\n"
                f"  %qp_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %qix_{g}\n"
                f"  %qvp_{g} = bitcast bfloat addrspace(1)* %qp_{g} to <4 x bfloat> addrspace(1)*\n"
                f"  %qbb_{g} = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %qvp_{g}, align 8\n"
                f"  %qf_{g} = fpext <4 x bfloat> %qbb_{g} to <4 x float>\n"
                f"  %qs_{g} = fmul fast <4 x float> %qf_{g}, <float {sc_h}, float {sc_h}, float {sc_h}, float {sc_h}>\n"
            )
            qv4.append(f"%qs_{g}")
        sl.append(
            f"  %ps = mul nuw i32 %sid, {chunk}\n  %pe0 = add nuw i32 %ps, {chunk}\n  %plt = icmp ult i32 %pe0, {kvl}\n  %pe = select i1 %plt, i32 %pe0, i32 {kvl}\n"
            f"  br label %kvh\nkvh:\n  %pos = phi i32 [ %ps, %entry ], [ %posn, %kvb ]\n  %ma = phi float [ {neg_inf}, %entry ], [ %mn, %kvb ]\n  %la = phi float [ {_F32_ZERO}, %entry ], [ %ln, %kvb ]\n"
        )
        for g in range(v4_l):
            sl.append(f"  %oa_{g} = phi <4 x float> [ zeroinitializer, %entry ], [ %on_{g}, %kvb ]\n")
        sl.append(f"  %pok = icmp ult i32 %pos, %pe\n  br i1 %pok, label %kvb, label %kvd\nkvb:\n  %pos64 = zext i32 %pos to i64\n  %kvb0 = mul nuw i64 %pos64, {hd}\n")
        for ei in range(hd // 256):
            sl.append(
                f"  %te_{ei} = add nuw i64 %tid64, {ei * 256}\n  %kvi_{ei} = add nuw i64 %kvb0, %te_{ei}\n"
                f"  %kp_{ei} = getelementptr inbounds bfloat, bfloat addrspace(1)* %K_B, i64 %kvi_{ei}\n"
                f"  %vp_{ei} = getelementptr inbounds bfloat, bfloat addrspace(1)* %V_B, i64 %kvi_{ei}\n"
                f"  %kb_{ei} = load bfloat, bfloat addrspace(1)* %kp_{ei}, align 2\n  %vb_{ei} = load bfloat, bfloat addrspace(1)* %vp_{ei}, align 2\n"
                f"  %kf_{ei} = fpext bfloat %kb_{ei} to float\n  %vf_{ei} = fpext bfloat %vb_{ei} to float\n"
                f"  %kh_{ei} = fptrunc float %kf_{ei} to half\n  %vh_{ei} = fptrunc float %vf_{ei} to half\n"
                f"  %skp_{ei} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %te_{ei}\n"
                f"  %svi_{ei} = add nuw i64 %te_{ei}, 512\n  %svp_{ei} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %svi_{ei}\n"
                f"  store half %kh_{ei}, half addrspace(3)* %skp_{ei}, align 2\n  store half %vh_{ei}, half addrspace(3)* %svp_{ei}, align 2\n"
            )
        sl.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
        dv = ""
        for g in range(v4_l):
            sl.append(
                f"  %si_{g} = add nuw i64 %l4_64, {g * 128}\n  %skg_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %si_{g}\n"
                f"  %skvp_{g} = bitcast half addrspace(3)* %skg_{g} to <4 x half> addrspace(3)*\n"
                f"  %skh_{g} = load <4 x half>, <4 x half> addrspace(3)* %skvp_{g}, align 8\n  %skv_{g} = fpext <4 x half> %skh_{g} to <4 x float>\n"
            )
            if g == 0:
                sl.append(f"  %dv_0 = fmul fast <4 x float> {qv4[0]}, %skv_0\n")
                dv = "%dv_0"
            else:
                sl.append(f"  %dv_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> {qv4[g]}, <4 x float> %skv_{g}, <4 x float> {dv}) #11\n")
                dv = f"%dv_{g}"
        sl.append(
            f"  %e0 = extractelement <4 x float> {dv}, i64 0\n  %e1 = extractelement <4 x float> {dv}, i64 1\n"
            f"  %e2 = extractelement <4 x float> {dv}, i64 2\n  %e3 = extractelement <4 x float> {dv}, i64 3\n"
            "  %s01 = fadd fast float %e0, %e1\n  %s23 = fadd fast float %e2, %e3\n  %s03 = fadd fast float %s01, %s23\n"
            "  %sc = call fast float @air.simd_sum.f32(float %s03) #15\n  %mn = call fast float @air.fast_fmax.f32(float %ma, float %sc) #11\n"
            "  %dmo = fsub fast float %ma, %mn\n  %dmc = fsub fast float %sc, %mn\n"
            "  %al = call fast float @air.fast_exp.f32(float %dmo) #11\n  %pw = call fast float @air.fast_exp.f32(float %dmc) #11\n"
            "  %ln = call fast float @air.fma.f32(float %la, float %al, float %pw) #11\n"
            "  %av0 = insertelement <4 x float> undef, float %al, i64 0\n  %av = shufflevector <4 x float> %av0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            "  %pv0 = insertelement <4 x float> undef, float %pw, i64 0\n  %pv = shufflevector <4 x float> %pv0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        )
        for g in range(v4_l):
            sl.append(
                f"  %svo_{g} = add nuw i64 %si_{g}, 512\n  %svg_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %svo_{g}\n"
                f"  %svvp_{g} = bitcast half addrspace(3)* %svg_{g} to <4 x half> addrspace(3)*\n"
                f"  %svh_{g} = load <4 x half>, <4 x half> addrspace(3)* %svvp_{g}, align 8\n  %svv_{g} = fpext <4 x half> %svh_{g} to <4 x float>\n"
                f"  %os_{g} = fmul fast <4 x float> %oa_{g}, %av\n  %on_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> %pv, <4 x float> %svv_{g}, <4 x float> %os_{g}) #11\n"
            )
        sl.append(f"  call void @air.wg.barrier(i32 2, i32 1) #15\n  %posn = add nuw i32 %pos, 1\n  br label %kvh\nkvd:\n  %sho = mul nuw i64 %g64, 8\n  %shi = add nuw i64 %sho, %sg64\n  %obb = mul nuw i64 %shi, {hd}\n")
        for g in range(v4_l):
            sl.append(
                f"  %oi_{g} = add nuw i64 %obb, {g * 128}\n  %oix_{g} = add nuw i64 %oi_{g}, %l4_64\n"
                f"  %op_{g} = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %oix_{g}\n"
                f"  %ovp_{g} = bitcast float addrspace(1)* %op_{g} to <4 x float> addrspace(1)*\n"
                f"  store <4 x float> %oa_{g}, <4 x float> addrspace(1)* %ovp_{g}, align 16\n"
            )
        sl.append(
            f"  br i1 %is_l0, label %stml, label %ex\nstml:\n  %mi = add nuw i64 %shi, {mp_off}\n  %li = add nuw i64 %shi, {lp_off}\n"
            "  %mp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %mi\n  %lp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %li\n"
            "  store float %ma, float addrspace(1)* %mp, align 4\n  store float %la, float addrspace(1)* %lp, align 4\n  br label %ex\nex:\n  ret void\n}\n"
        )
        builder._register(AirKernelSpec(f"st_mqa_split_{tag}", "air_dyn", 256, dyn_args=sp_args), "".join(sl))
        knames.append(f"st_mqa_split_{tag}")

        cb_args = (("buf_r", "float", "MQA_P"), ("buf_w", "bfloat", "ACT"), ("tid", "", "tid"), ("group_u1", "", "group"))
        cl = [
            f"\ndefine void @st_mqa_comb_{tag}({_format_air_sig(cb_args)}) local_unnamed_addr #0 {{\nentry:\n"
            "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %l4 = shl nuw i32 %lane, 2\n  %l4_64 = zext i32 %l4 to i64\n"
            "  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n"
            f"  %sbase = mul nuw i32 %group, {mqa_splits}\n  br label %cbh\ncbh:\n"
            f"  %s = phi i32 [ 0, %entry ], [ %sn, %cbb ]\n  %mg = phi float [ {neg_inf}, %entry ], [ %mgn, %cbb ]\n  %lg = phi float [ {_F32_ZERO}, %entry ], [ %lgn, %cbb ]\n"
        ]
        for g in range(v4_l):
            cl.append(f"  %og_{g} = phi <4 x float> [ zeroinitializer, %entry ], [ %ogn_{g}, %cbb ]\n")
        cl.append(
            f"  %sok = icmp ult i32 %s, {mqa_splits}\n  br i1 %sok, label %cbb, label %cbd\ncbb:\n"
            f"  %sgid = add nuw i32 %sbase, %s\n  %s64 = zext i32 %sgid to i64\n  %csho = mul nuw i64 %s64, 8\n  %cshi = add nuw i64 %csho, %sg64\n"
            f"  %cmi = add nuw i64 %cshi, {mp_off}\n  %cli = add nuw i64 %cshi, {lp_off}\n"
            "  %cmp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %cmi\n  %clp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %cli\n"
            "  %ms = load float, float addrspace(1)* %cmp, align 4\n  %ls = load float, float addrspace(1)* %clp, align 4\n"
            "  %mgn = call fast float @air.fast_fmax.f32(float %mg, float %ms) #11\n  %do1 = fsub fast float %mg, %mgn\n  %dc1 = fsub fast float %ms, %mgn\n"
            "  %ao1 = call fast float @air.fast_exp.f32(float %do1) #11\n  %ac1 = call fast float @air.fast_exp.f32(float %dc1) #11\n"
            "  %ls1 = fmul fast float %lg, %ao1\n  %lgn = call fast float @air.fma.f32(float %ls, float %ac1, float %ls1) #11\n"
            "  %ao0 = insertelement <4 x float> undef, float %ao1, i64 0\n  %aov = shufflevector <4 x float> %ao0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            "  %ac0 = insertelement <4 x float> undef, float %ac1, i64 0\n  %acv = shufflevector <4 x float> %ac0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            f"  %cobb = mul nuw i64 %cshi, {hd}\n"
        )
        for g in range(v4_l):
            cl.append(
                f"  %coi_{g} = add nuw i64 %cobb, {g * 128}\n  %coix_{g} = add nuw i64 %coi_{g}, %l4_64\n"
                f"  %cop_{g} = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %coix_{g}\n"
                f"  %covp_{g} = bitcast float addrspace(1)* %cop_{g} to <4 x float> addrspace(1)*\n"
                f"  %cov_{g} = load <4 x float>, <4 x float> addrspace(1)* %covp_{g}, align 16\n"
                f"  %cos_{g} = fmul fast <4 x float> %og_{g}, %aov\n  %ogn_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> %acv, <4 x float> %cov_{g}, <4 x float> %cos_{g}) #11\n"
            )
        cl.append(
            f"  %sn = add nuw i32 %s, 1\n  br label %cbh\ncbd:\n  %lsf = call fast float @air.fast_fmax.f32(float %lg, float {eps_s}) #11\n"
            f"  %il = fdiv fast float {_F32_ONE}, %lsf\n  %iv0 = insertelement <4 x float> undef, float %il, i64 0\n"
            "  %iv = shufflevector <4 x float> %iv0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            f"  %aobo = mul nuw i64 %g64, {STR_AO}\n  %aob0 = mul nuw i64 %sg64, {hd}\n  %aob1 = add nuw i64 %aob0, %aobo\n  %aob = add nuw i64 %aob1, {OFF_AO}\n"
        )
        for g in range(v4_l):
            cl.append(
                f"  %aon_{g} = fmul fast <4 x float> %og_{g}, %iv\n  %aobf_{g} = fptrunc <4 x float> %aon_{g} to <4 x bfloat>\n"
                f"  %aoi_{g} = add nuw i64 %aob, {g * 128}\n  %aoix_{g} = add nuw i64 %aoi_{g}, %l4_64\n"
                f"  %aop_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %aoix_{g}\n"
                f"  %aovp_{g} = bitcast bfloat addrspace(1)* %aop_{g} to <4 x bfloat> addrspace(1)*\n"
                f"  store <4 x bfloat> %aobf_{g}, <4 x bfloat> addrspace(1)* %aovp_{g}, align 8\n"
            )
        cl.append("  ret void\n}\n")
        builder._register(AirKernelSpec(f"st_mqa_comb_{tag}", "air_dyn", 256, dyn_args=cb_args), "".join(cl))
        knames.append(f"st_mqa_comb_{tag}")

    # 3. PostNorms (inline multi-strip split-K reduction for O_proj and W_down!)
    knames.append(_emit_stage_postnorm_kernel(
        builder, "st_pa_norm", D=D, B=B, y_off=OFF_TMP, y_stride=STR_D, res_off=OFF_X, res_stride=STR_D,
        out_off=OFF_RES, out_stride=STR_D, xrot_off=OFF_XROT, xrot_stride=STR_XROT,
        nw_meta_idx=4, lsc_meta_idx=None, apply_rms=True, apply_fwht64=use_fwht64, separate_y_buf=False,
        n_strips=oproj_splits, strip_stride=B * STR_D,
    ))
    knames.append(_emit_stage_postnorm_kernel(
        builder, "st_pffn_norm", D=D, B=B, y_off=OFF_YP, y_stride=STR_D, res_off=OFF_RES, res_stride=STR_D,
        out_off=OFF_TMP, out_stride=STR_D, xrot_off=OFF_XROT, xrot_stride=STR_XROT,
        nw_meta_idx=11, lsc_meta_idx=None, apply_rms=False, apply_fwht64=False, separate_y_buf=False,
        n_strips=wd_splits, strip_stride=B * STR_D,
    ))
    knames.append(_emit_stage_postnorm_kernel(
        builder, "st_pple_norm", D=D, B=B, y_off=OFF_YP, y_stride=STR_D, res_off=OFF_TMP, res_stride=STR_D,
        out_off=OFF_X, out_stride=STR_D, xrot_off=OFF_XROT, xrot_stride=STR_XROT,
        nw_meta_idx=16, lsc_meta_idx=17, apply_rms=True, apply_fwht64=use_fwht64, separate_y_buf=False,
    ))
    return knames


# =============================================================================
# Apple M5+ Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) Engine
# =============================================================================

_METAL4_NA_CACHE = ArtifactCache(namespace="metal4_na")


def _compile_metal4_metallib(src: str, cap: Any) -> bytes:
    """Compile Metal 4 (`-std=metal4.0`) source into a cached .metallib using the discovered Metal toolchain."""
    tc = find_air_toolchain()
    if tc is None:
        raise RuntimeError("Apple Metal toolchain not found; install Xcode Metal Toolchain.")
    metal_bin = os.path.join(tc.tool_dir, "metal")
    if not os.path.exists(metal_bin):
        raise RuntimeError(f"Metal 4 compiler not found at {metal_bin}")
    key = ArtifactKey(
        target_arch=cap.key,
        ir_hash=sha256_hex(src),
        toolchain_hash=sha256_hex(f"{metal_bin}:metal4.0:O3"),
        artifact_kind="metal4_na_metallib",
        ext=".metallib",
    )

    def _build() -> bytes:
        env = os.environ.copy()
        if tc.developer_dir:
            env["DEVELOPER_DIR"] = tc.developer_dir
        with tempfile.TemporaryDirectory(prefix="mesh_m4_") as td:
            mp = os.path.join(td, "mod.metal")
            lp = os.path.join(td, "mod.metallib")
            Path(mp).write_text(src, encoding="utf-8")
            r = subprocess.run([metal_bin, "-std=metal4.0", "-O3", mp, "-o", lp], env=env, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"Metal 4 compilation failed (rc={r.returncode}):\n{r.stderr[:2000]}")
            return Path(lp).read_bytes()

    return _METAL4_NA_CACHE.get_or_build(key, _build)


def _metal4_common_header(eff_mask: int) -> str:
    return f"""#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline half4 dq_slut2b(uint pk, uint sh, half sc) {{
    half4 q = half4((pk >> sh) & 3u, (pk >> (sh + 2u)) & 3u, (pk >> (sh + 4u)) & 3u, (pk >> (sh + 6u)) & 3u);
    return fma(q, half4(sc), half4(-1.5h * sc));
}}
inline half4 dq_slut4b(uint pk, uint sh, half sc) {{
    half4 q = half4((pk >> sh) & 15u, (pk >> (sh + 4u)) & 15u, (pk >> (sh + 8u)) & 15u, (pk >> (sh + 12u)) & 15u);
    return fma(q, half4(sc), half4(-7.5h * sc));
}}
inline half4 dq_asym4_g64(uint pk, uint sh, half2 sz) {{
    half4 q = half4((pk >> sh) & 15u, (pk >> (sh + 4u)) & 15u, (pk >> (sh + 8u)) & 15u, (pk >> (sh + 12u)) & 15u);
    return fma(q, half4(sz.x), half4(sz.y));
}}
inline float decode_norm_val(device const bfloat* W_BF16, long c_off, long m_off, bool is_blk64, uint d) {{
    if (c_off < 0l) return 1.0f;
    if (m_off == -2l) return float(W_BF16[ulong(c_off) + ulong(d)]);
    device const uchar* W_U8 = (device const uchar*)W_BF16;
    device const half* W_F16 = (device const half*)W_BF16;
    uchar c = W_U8[ulong(c_off) + ulong(d)];
    ulong b = is_blk64 ? ulong(d >> 6) : 0ul;
    float lmin = float(W_F16[ulong(m_off) + b * 2ul]);
    float sstep = float(W_F16[ulong(m_off) + b * 2ul + 1ul]);
    bool is_neg_blk = (sstep < 0.0f);
    uint mag = is_neg_blk ? (uint(c) & 127u) : uint(c);
    if (mag == 0u) return 0.0f;
    float sgn = (is_neg_blk && ((uint(c) & 128u) != 0u)) ? -1.0f : 1.0f;
    return sgn * exp2(fma(float(mag - 1u), fabs(sstep), lmin));
}}
inline half4 dq_bin1b(uint pk, uint sh, half sc) {{
    ushort4 s16 = as_type<ushort4>(half4(sc));
    ushort4 b = ushort4(
        ((pk >> sh) & 1u) << 15, ((pk >> (sh + 1u)) & 1u) << 15,
        ((pk >> (sh + 2u)) & 1u) << 15, ((pk >> (sh + 3u)) & 1u) << 15
    );
    return as_type<half4>(ushort4(s16 ^ b));
}}
inline float gelu_tanh_clamp(float g) {{
    float inner = clamp(0.7978845608f * fma(0.044715f * g * g, g, g), -15.0f, 15.0f);
    return 0.5f * g * (1.0f + fast::tanh(inner));
}}
inline void fwht64_pair(thread float& a, thread float& b, uint lane) {{
    constexpr ulong EFF_MASK = {eff_mask}ul;
    float rs0 = ((EFF_MASK >> (lane * 2u)) & 1ul) ? 1.0f : -1.0f;
    float rs1 = ((EFF_MASK >> (lane * 2u + 1u)) & 1ul) ? 1.0f : -1.0f;
    a *= rs0;
    b *= rs1;
    float s0a = a + b, s0b = a - b;
    a = s0a;
    b = s0b;
    #pragma clang loop unroll(full)
    for (ushort m = 1; m <= 16; m <<= 1) {{
        float oa = simd_shuffle_xor(a, m);
        float ob = simd_shuffle_xor(b, m);
        bool neg = (lane & m) != 0u;
        a = neg ? (oa - a) : (a + oa);
        b = neg ? (ob - b) : (b + ob);
    }}
    a *= 0.125f;
    b *= 0.125f;
}}
"""


def _metal4_na_linear_src(
    name: str,
    *,
    codec: str,
    B: int,
    NT: int,
    w_meta_idx: int,
    sw_meta_idx: int,
    n_expr: str | int,
    k_expr: str | int,
    x_base_off: int,
    x_stride: int,
    x_is_half: bool,
    x_scale64: bool,
    out_act_off: int,
    out_stride: int,
    post_scale: float = 1.0,
    epilogue: str = "bf16",
    ep_off: int = 0,
    ep_stride: int = 256,
    separate_x_buf: bool = False,
    k_splits: int = 1,
    x_ple_strips: int = 0,
    meta_stride: int = 24,
) -> str:
    wpu, s_sh, _ = _codec_params(codec)
    is_asym4 = codec == "asym4_g64"
    kchunk = 256 if codec in ("slut4b", "asym4_g64") else 512
    nsub = kchunk // 128
    sh_step = 16 if codec in ("slut4b", "asym4_g64") else 8
    wsh = 3 if codec in ("slut4b", "asym4_g64") else (4 if codec == "slut2b" else 5)
    dq_fn = {"asym4_g64": "dq_asym4_g64", "slut4b": "dq_slut4b", "slut2b": "dq_slut2b", "bin1b": "dq_bin1b"}[codec]
    wi_e = "((kc >> 5) + ((s32 & 1u) * 8u) + l8)" if codec == "bin1b" else f"((kc >> {wsh}) + s32 * 8u + l8)"
    sh0_e = "((s32 >> 1) << 2)" if codec == "bin1b" else "0u"
    r_per_g8 = NT // 16
    if NT % 16 != 0:
        raise ValueError(f"NT={NT} must be divisible by 16")
    ks = max(1, int(k_splits))

    if isinstance(n_expr, int):
        n_decl = f"    const uint N_val = {n_expr}u;"
    else:
        parts = n_expr.split(":")
        idx_n, mul_n = int(parts[1]), (int(parts[2]) if len(parts) > 2 else 1)
        n_decl = f"    const uint N_val = uint(META[mbase + {idx_n}]) * {mul_n}u;"
    if isinstance(k_expr, int):
        k_decl = f"    const uint K_val = {k_expr}u;"
    else:
        idx_k = int(k_expr.split(":")[1])
        k_decl = f"    const uint K_val = uint(META[mbase + {idx_k}]);"

    x_arg = "    device const bfloat* X_IN [[buffer(4)]],\n    device const int* LYR_CFG [[buffer(5)]]," if separate_x_buf else "    device const int* LYR_CFG [[buffer(4)]],"
    if x_ple_strips > 0:
        s_expr = " + ".join(
            f"float4(*(device const bfloat4*)(&ACT[{x_base_off + si * B * x_stride}ul + ulong(b) * {x_stride}ul + ulong(kg + k4)]))"
            for si in range(x_ple_strips)
        )
        x_load_body = (
            f"([&]() -> half4 {{ float4 _s = {s_expr}; "
            f"float4 _e = float4(*(device const bfloat4*)(&ACT[{ep_off}ul + ulong(b) * {ep_stride}ul + ulong(kg + k4)])); "
            f"return half4(float4(gelu_tanh_clamp(_s.x), gelu_tanh_clamp(_s.y), gelu_tanh_clamp(_s.z), gelu_tanh_clamp(_s.w)) * _e); }})()"
        )
    elif x_is_half:
        x_load_body = f"*(device const half4*)(&ACT_H[{x_base_off}ul + ulong(b) * {x_stride}ul + ulong(kg + k4)])"
    elif x_scale64:
        x_load_body = f"half4(float4(*(device const bfloat4*)(&{'X_IN' if separate_x_buf else 'ACT'}[{x_base_off}ul + ulong(b) * {x_stride}ul + ulong(kg + k4)])) * (1.0f / 64.0f))"
    else:
        x_load_body = f"half4(float4(*(device const bfloat4*)(&{'X_IN' if separate_x_buf else 'ACT'}[{x_base_off}ul + ulong(b) * {x_stride}ul + ulong(kg + k4)])))"
    x_guard = "" if (B * 8 == 128) else f"if (tid < {B * 8}u) "

    if is_asym4:
        pk_loads = "\n".join(
            f"            uint rr{r} = min(row0 + g8 * {r_per_g8}u + {r}u, N_val - 1u);\n"
            f"            uint pk{r} = W_U32[o_w + ulong(rr{r}) * WPR + ulong(wi)];"
            for r in range(r_per_g8)
        )
        dq_stores = "\n".join(
            f"                half2 sz{r} = *(device const half2*)(&W_F16[o_sw + ulong(rr{r}) * SPR + ulong(blk64) * 2ul]);\n"
            f"                *(threadgroup half4*)(&sm.ab.b[bi][(g8 * {r_per_g8}u + {r}u) * 32u + l8 * 4u]) = dq_asym4_g64(pk{r}, sh, sz{r});"
            for r in range(r_per_g8)
        )
    else:
        pk_loads = "\n".join(
            f"            uint rr{r} = min(row0 + g8 * {r_per_g8}u + {r}u, N_val - 1u);\n"
            f"            uint pk{r} = W_U32[o_w + ulong(rr{r}) * WPR + ulong(wi)];\n"
            f"            half sc{r} = W_F16[o_sw + ulong(rr{r}) * SPR + ulong(si)];"
            for r in range(r_per_g8)
        )
        dq_stores = "\n".join(
            f"                *(threadgroup half4*)(&sm.ab.b[bi][(g8 * {r_per_g8}u + {r}u) * 32u + l8 * 4u]) = {dq_fn}(pk{r}, sh, sc{r});"
            for r in range(r_per_g8)
        )

    if epilogue == "geglu_half_div64":
        ep_code = f"""    const uint n_pairs = {B * (NT // 2)}u;
    for (uint idx = tid; idx < n_pairs; idx += 128u) {{
        uint b = idx / {NT // 2}u;
        uint j = idx % {NT // 2}u;
        float gv = sm.c[b * {NT}u + j * 2u];
        float uv = sm.c[b * {NT}u + j * 2u + 1u];
        float hv = gelu_tanh_clamp(gv) * uv * (1.0f / 64.0f);
        uint rff = (row0 >> 1) + j;
        if (rff < (N_val >> 1)) {{
            ACT_H[out_base + ulong(b) * {out_stride}ul + ulong(rff)] = half(hv);
        }}
    }}"""
    elif epilogue == "ple_gelu_mul_ep":
        ep_code = f"""    const uint n_tot = {B * NT}u;
    for (uint idx = tid; idx < n_tot; idx += 128u) {{
        uint b = idx / {NT}u;
        uint c = idx % {NT}u;
        uint gr = row0 + c;
        if (gr < N_val) {{
            float v = gelu_tanh_clamp(sm.c[idx] * {float(post_scale):.9e}f);
            float epv = float(ACT[{ep_off}ul + ulong(b) * {ep_stride}ul + ulong(gr)]);
            ACT[out_base + ulong(b) * {out_stride}ul + ulong(gr)] = bfloat(v * epv);
        }}
    }}"""
    else:
        sc_expr = f" * {float(post_scale):.9e}f" if post_scale != 1.0 else ""
        ep_code = f"""    const uint n_tot = {B * NT}u;
    for (uint idx = tid; idx < n_tot; idx += 128u) {{
        uint b = idx / {NT}u;
        uint c = idx % {NT}u;
        uint gr = row0 + c;
        if (gr < N_val) {{
            ACT[out_base + ulong(b) * {out_stride}ul + ulong(gr)] = bfloat(sm.c[idx]{sc_expr});
        }}
    }}"""

    return f"""
kernel void {name}(
    device const uint* W_U32 [[buffer(0)]],
    device const half* W_F16 [[buffer(1)]],
    device const long* META [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
{x_arg}
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{{
    device half* ACT_H = (device half*)ACT;
    const ulong mbase = ulong(LYR_CFG[0]) * {meta_stride}ul;
    const ulong o_w = ulong(META[mbase + {w_meta_idx}]);
    const ulong o_sw = ulong(META[mbase + {sw_meta_idx}]);
{n_decl}
{k_decl}
    const uint split_id = {f"gid % {ks}u" if ks > 1 else "0u"};
    const uint row_grp = {f"gid / {ks}u" if ks > 1 else "gid"};
    const uint row0 = row_grp * {NT}u;
    if (row0 >= N_val) return;
    const uint k_len = {f"K_val / {ks}u" if ks > 1 else "K_val"};
    const uint k_start = {f"split_id * k_len" if ks > 1 else "0u"};
    const uint k_end = k_start + k_len;
    const ulong out_base = {out_act_off}ul + ulong(split_id) * {B * out_stride}ul;
    const ulong WPR = ulong(K_val / {wpu}u);
    const ulong SPR = ulong({"K_val >> 5" if is_asym4 else "K_val >> 7"});

    threadgroup union {{
        struct {{ half a[2][{B * 32}]; half b[2][{NT * 32}]; }} ab;
        float c[{B * NT}];
    }} sm;

    constexpr auto desc = matmul2d_descriptor({B}, {NT}, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(sm.ab.a[0], dextents<int, 2>(32, {B}));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB0(sm.ab.b[0], dextents<int, 2>(32, {NT}));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(sm.ab.a[1], dextents<int, 2>(32, {B}));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB1(sm.ab.b[1], dextents<int, 2>(32, {NT}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cT.get_capacity(); ++i) {{ cT[i] = 0.0f; }}

    const uint g8 = tid >> 3;
    const uint l8 = tid & 7u;
    for (uint kc = k_start; kc < k_end; kc += {kchunk}u) {{
        #pragma clang loop unroll(disable)
        for (uint s32 = 0u; s32 < 4u; ++s32) {{
            const uint wi = {wi_e};
            const uint si = wi >> {s_sh}u;
            const uint sh0 = {sh0_e};
{pk_loads}
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < {nsub}u; ++g) {{
                const uint kg = kc + g * 128u + s32 * 32u;
                const uint bi = g & 1u;
                {x_guard}{{
                    uint b = tid >> 3;
                    uint k4 = (tid & 7u) << 2;
                    *(threadgroup half4*)(&sm.ab.a[bi][b * 32u + k4]) = {x_load_body};
                }}
                const uint sh = sh0 + g * {sh_step}u;
                {"const uint blk64 = (kc >> 6) + (g << 1) + (s32 >> 1);" if is_asym4 else ""}
{dq_stores}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (bi == 0u) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tC(sm.c, dextents<int, 2>({NT}, {B}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
{ep_code}
}}
"""


def _metal4_na_lm_head_src(
    name: str,
    *,
    codec: str,
    B: int,
    G: int = 256,
    D: int = 1536,
    xrot_off: int = 0,
    softcap: float = 30.0,
) -> str:
    wpu, s_sh, _ = _codec_params(codec)
    is_asym4 = codec == "asym4_g64"
    kchunk = 256 if codec in ("slut4b", "asym4_g64") else 512
    nsub = kchunk // 128
    sh_step = 16 if codec in ("slut4b", "asym4_g64") else 8
    wsh = 3 if codec in ("slut4b", "asym4_g64") else (4 if codec == "slut2b" else 5)
    dq_fn = {"asym4_g64": "dq_asym4_g64", "slut4b": "dq_slut4b", "slut2b": "dq_slut2b", "bin1b": "dq_bin1b"}[codec]
    wi_e = "((kc >> 5) + ((s32 & 1u) * 8u) + l8)" if codec == "bin1b" else f"((kc >> {wsh}) + s32 * 8u + l8)"
    sh0_e = "((s32 >> 1) << 2)" if codec == "bin1b" else "0u"
    WPR, SPR = D // wpu, (D // 32 if is_asym4 else D // 128)
    x_guard = "" if (B * 8 == 128) else f"if (tid < {B * 8}u) "
    tpb = 128 // B  # 16 threads/token for B=8, 8 threads/token for B=16
    cpt = 64 // tpb # 4 cols/thread for B=8, 8 cols/thread for B=16
    sc_post = (
        f"final_v = {softcap:.9e}f * precise::tanh(clamp(final_v * {1.0/softcap:.9e}f, -15.0f, 15.0f));"
        if softcap > 0.0
        else ""
    )
    if is_asym4:
        lm_pk_loads = "\n".join(
            f"                uint r{r} = min(row0 + g8 * 4u + {r}u, re - 1u); uint pk{r} = W_U32[lm_wo + ulong(r{r}) * {WPR}ul + ulong(wi)];"
            for r in range(4)
        )
        lm_dq_stores = "                    const uint blk64 = (kc >> 6) + (g << 1) + (s32 >> 1);\n" + "\n".join(
            f"                    half2 sz{r} = *(device const half2*)(&W_F16[lm_so + ulong(r{r}) * {SPR}ul + ulong(blk64) * 2ul]);\n"
            f"                    *(threadgroup half4*)(&sm.ab.b[bi][(g8 * 4u + {r}u) * 32u + l8 * 4u]) = dq_asym4_g64(pk{r}, sh, sz{r});"
            for r in range(4)
        )
    else:
        lm_pk_loads = "\n".join(
            f"                uint r{r} = min(row0 + g8 * 4u + {r}u, re - 1u); uint pk{r} = W_U32[lm_wo + ulong(r{r}) * {WPR}ul + ulong(wi)]; half sc{r} = W_F16[lm_so + ulong(r{r}) * {SPR}ul + ulong(si)];"
            for r in range(4)
        )
        lm_dq_stores = "\n".join(
            f"                    *(threadgroup half4*)(&sm.ab.b[bi][(g8 * 4u + {r}u) * 32u + l8 * 4u]) = {dq_fn}(pk{r}, sh, sc{r});"
            for r in range(4)
        )
    return f"""
kernel void {name}(
    device const uint* W_U32 [[buffer(0)]],
    device const half* W_F16 [[buffer(1)]],
    device const long* LM_META [[buffer(2)]],
    device const bfloat* ACT [[buffer(3)]],
    device float* OUT_VAL [[buffer(4)]],
    device int* OUT_ID [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{{
    device const half* ACT_H = (device const half*)ACT;
    const ulong lm_wo = ulong(LM_META[0]);
    const ulong lm_so = ulong(LM_META[1]);
    const uint lm_v = uint(LM_META[2]);
    const uint rtg = (((lm_v + {G - 1}u) / {G}u) + 63u) & ~63u;
    const uint rb = gid * rtg;
    const uint re = min(rb + rtg, lm_v);

    threadgroup union {{
        struct {{ half a[2][{B * 32}]; half b[2][64 * 32]; }} ab;
        float c[{B * 64}];
    }} sm;
    threadgroup float red_v[128];
    threadgroup int red_i[128];

    constexpr auto desc = matmul2d_descriptor({B}, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA0(sm.ab.a[0], dextents<int, 2>(32, {B}));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB0(sm.ab.b[0], dextents<int, 2>(32, 64));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(sm.ab.a[1], dextents<int, 2>(32, {B}));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB1(sm.ab.b[1], dextents<int, 2>(32, 64));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tC(sm.c, dextents<int, 2>(64, {B}));

    const uint g8 = tid >> 3;
    const uint l8 = tid & 7u;
    const uint my_b = tid / {tpb}u;
    const uint my_t = tid % {tpb}u;
    float best_v = -1e30f;
    int best_i = 0;

    for (uint row0 = rb; row0 < re; row0 += 64u) {{
        auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cT.get_capacity(); ++i) {{ cT[i] = 0.0f; }}
        for (uint kc = 0u; kc < {D}u; kc += {kchunk}u) {{
            #pragma clang loop unroll(disable)
            for (uint s32 = 0u; s32 < 4u; ++s32) {{
                const uint wi = {wi_e};
                const uint si = wi >> {s_sh}u;
                const uint sh0 = {sh0_e};
{lm_pk_loads}
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < {nsub}u; ++g) {{
                    const uint kg = kc + g * 128u + s32 * 32u;
                    const uint bi = g & 1u;
                    {x_guard}{{
                        uint b = tid >> 3;
                        uint k4 = (tid & 7u) << 2;
                        *(threadgroup half4*)(&sm.ab.a[bi][b * 32u + k4]) = *(device const half4*)(&ACT_H[{xrot_off}ul + ulong(b) * {D}ul + ulong(kg + k4)]);
                    }}
                    const uint sh = sh0 + g * {sh_step}u;
{lm_dq_stores}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (bi == 0u) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Track raw max logit (softcap 30*tanh(x/30) is strictly monotonic -> apply ONCE at exit!)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < {cpt}u; ++c) {{
            uint col = my_t * {cpt}u + c;
            uint rr = row0 + col;
            if (rr < re) {{
                float lv = sm.c[my_b * 64u + col];
                if (lv > best_v) {{ best_v = lv; best_i = int(rr); }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    red_v[tid] = best_v;
    red_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < {B}u) {{
        uint base = tid * {tpb}u;
        float final_v = red_v[base];
        int final_i = red_i[base];
        for (uint t = 1u; t < {tpb}u; ++t) {{
            float vv = red_v[base + t];
            if (vv > final_v) {{ final_v = vv; final_i = red_i[base + t]; }}
        }}
        {sc_post}
        OUT_VAL[ulong(tid) * {G}ul + ulong(gid)] = final_v;
        OUT_ID[ulong(tid) * {G}ul + ulong(gid)] = final_i;
    }}
}}
"""


def _metal4_aux_src(
    *,
    D: int,
    B: int,
    use_fwht64: bool,
    kv_len_sliding: int,
    kv_len_global: int,
    mqa_splits: int,
    lay: Mapping[str, int],
    oproj_splits: int = 4,
    wd_splits: int = 6,
    include_draft_pffn: bool = False,
    solved_v2: bool = False,
) -> str:
    OFF_X, OFF_RES, OFF_TMP, OFF_YP = lay["OFF_X"], lay["OFF_RES"], lay["OFF_TMP"], lay["OFF_YP"]
    OFF_Q, OFF_AO, OFF_XROT = lay["OFF_Q"], lay["OFF_AO"], lay["OFF_XROT"]
    STR_D, STR_Q, STR_AO, STR_XROT = lay["STR_D"], lay["STR_Q"], lay["STR_AO"], lay["STR_XROT"]
    inv_d = 1.0 / float(D)
    fw_call = "fwht64_pair(v0, v1, lane);" if use_fwht64 else ""
    parts: list[str] = []

    # 1. st_init_rms
    if solved_v2:
        parts.append(f"""
kernel void st_init_rms(
    device const bfloat* W_BF16 [[buffer(0)]],
    device const long* META [[buffer(1)]],
    device bfloat* ACT [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{{
    threadgroup float sm_f[{D}];
    threadgroup float sm_r[8];
    device half* ACT_H = (device half*)ACT;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const long in_c = META[24];
    const long in_m = META[25];
    const ulong flg = ulong(META[31]);
    const bool in_b64 = ((flg >> 2) & 1ul) != 0ul;
    const bool do_fw = (flg & 1ul) != 0ul;
    const ulong xb = ulong(gid) * {STR_D}ul;
    const ulong ro = ulong(gid) * {STR_XROT}ul + {OFF_XROT}ul;
    float sq = 0.0f;
    for (uint d = tid; d < {D}u; d += 256u) {{
        float v = float(ACT[xb + d]);
        sm_f[d] = v;
        sq = fma(v, v, sq);
    }}
    float sgs = simd_sum(sq);
    if (lane == 0u) sm_r[sg] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum(lane < 8u ? sm_r[lane] : 0.0f);
    float irms = rsqrt(tot * {inv_d:.9e}f + 1e-6f);
    #pragma clang loop unroll(full)
    for (uint bi = 0u; bi < {D // 512}u; ++bi) {{
        uint c0 = bi * 512u + sg * 64u + lane * 2u;
        float v0 = sm_f[c0] * irms * decode_norm_val(W_BF16, in_c, in_m, in_b64, c0);
        float v1 = sm_f[c0 + 1u] * irms * decode_norm_val(W_BF16, in_c, in_m, in_b64, c0 + 1u);
        if (do_fw) fwht64_pair(v0, v1, lane);
        ACT_H[ro + c0] = half(v0);
        ACT_H[ro + c0 + 1u] = half(v1);
    }}
}}
""")
    else:
        parts.append(f"""
kernel void st_init_rms(device bfloat* ACT [[buffer(0)]], uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {{
    threadgroup float sm_f[{D}];
    threadgroup float sm_r[8];
    device half* ACT_H = (device half*)ACT;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const ulong xb = ulong(gid) * {STR_D}ul;
    const ulong ro = ulong(gid) * {STR_XROT}ul + {OFF_XROT}ul;
    float sq = 0.0f;
    for (uint d = tid; d < {D}u; d += 256u) {{
        float v = float(ACT[xb + d]);
        sm_f[d] = v;
        sq = fma(v, v, sq);
    }}
    float sgs = simd_sum(sq);
    if (lane == 0u) sm_r[sg] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum(lane < 8u ? sm_r[lane] : 0.0f);
    float irms = rsqrt(tot * {inv_d:.9e}f + 1e-6f);
    #pragma clang loop unroll(full)
    for (uint bi = 0u; bi < {D // 512}u; ++bi) {{
        uint c0 = bi * 512u + sg * 64u + lane * 2u;
        float v0 = sm_f[c0] * irms;
        float v1 = sm_f[c0 + 1u] * irms;
        {fw_call}
        ACT_H[ro + c0] = half(v0);
        ACT_H[ro + c0 + 1u] = half(v1);
    }}
}}
""")

    # 2. M5 Neural Accelerator FlashAttention MQA split + combine (Q@K^T & P@V on mpp::matmul2d!)
    for tag, hd, kvl in (("s", 256, kv_len_sliding), ("g", 512, kv_len_global)):
        v4_l = (hd // 32) // 4
        sc_f = 1.0 / math.sqrt(float(hd))
        chunk = (kvl + mqa_splits - 1) // mqa_splits
        tot_slots = B * mqa_splits * 8
        mp_off = tot_slots * hd
        lp_off = mp_off + tot_slots
        x_q_guard = "" if (B * 8 == 128) else f"if (tid < {B * 8}u) "
        parts.append(f"""
kernel void st_mqa_split_{tag}(
    device const bfloat* ACT [[buffer(0)]],
    device const bfloat* K_B [[buffer(1)]],
    device const bfloat* V_B [[buffer(2)]],
    device float* MQA_P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{{
    const uint hid = gid / {mqa_splits}u;
    const uint sid = gid % {mqa_splits}u;
    const uint ps = sid * {chunk}u;
    const uint pe = min(ps + {chunk}u, {kvl}u);

    threadgroup half smA[{B} * 32];
    threadgroup half smB[32 * 64];
    threadgroup float smC[{B} * 64];
    threadgroup float tg_m[{B}];
    threadgroup float tg_l[{B}];
    threadgroup float tg_al[{B}];
    if (tid < {B}u) {{ tg_m[tid] = -1e30f; tg_l[tid] = 0.0f; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto d_qk = matmul2d_descriptor({B}, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(smA, dextents<int, 2>(32, {B}));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tK(smB, dextents<int, 2>(32, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tS(smC, dextents<int, 2>(32, {B}));

    constexpr auto d_pv = matmul2d_descriptor({B}, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_pv, execution_simdgroups<4>> op_pv;
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(smA, dextents<int, 2>(32, {B}));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tV(smB, dextents<int, 2>(64, 32));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tC(smC, dextents<int, 2>(64, {B}));

    bool first_tile = true;
    for (uint pos = ps; pos < pe; pos += 32u) {{
        const uint valid_k = min(32u, pe - pos);
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cS.get_capacity(); ++i) cS[i] = 0.0f;
        for (uint dk = 0u; dk < {hd}u; dk += 32u) {{
            {x_q_guard}{{
                uint b = tid >> 3; uint k4 = (tid & 7u) << 2;
                *(threadgroup half4*)(&smA[b * 32u + k4]) = half4(float4(*(device const bfloat4*)(&ACT[{OFF_Q}ul + ulong(b) * {STR_Q}ul + ulong(hid) * {hd}ul + dk + k4])) * {sc_f:.9e}f);
            }}
            for (uint idx = tid; idx < 256u; idx += 128u) {{
                uint r = idx >> 3; uint k4 = (idx & 7u) << 2;
                uint kr = min(pos + r, {kvl - 1}u);
                *(threadgroup half4*)(&smB[r * 32u + k4]) = half4(float4(*(device const bfloat4*)(&K_B[ulong(kr) * {hd}ul + dk + k4])));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        for (uint b = sg; b < {B}u; b += 4u) {{
            float sc = (lane < valid_k) ? smC[b * 32u + lane] : -1e30f;
            float mx = simd_max(sc);
            float m_old = tg_m[b];
            float m_new = max(m_old, mx);
            float al = first_tile ? 0.0f : fast::exp(m_old - m_new);
            float pw = (lane < valid_k) ? fast::exp(sc - m_new) : 0.0f;
            float l_sum = simd_sum(pw);
            smA[b * 32u + lane] = half(pw);
            if (lane == 0u) {{
                tg_al[b] = al;
                tg_l[b] = first_tile ? l_sum : fma(tg_l[b], al, l_sum);
                tg_m[b] = m_new;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dc = 0u; dc < {hd}u; dc += 64u) {{
            for (uint idx = tid; idx < 512u; idx += 128u) {{
                uint r = idx >> 4; uint c4 = (idx & 15u) << 2;
                uint vr = min(pos + r, {kvl - 1}u);
                *(threadgroup half4*)(&smB[r * 64u + c4]) = half4(float4(*(device const bfloat4*)(&V_B[ulong(vr) * {hd}ul + dc + c4])));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;
            op_pv.run(tP, tV, cO);
            cO.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < {B * 16}u; idx += 128u) {{
                uint b = idx >> 4; uint c4 = (idx & 15u) << 2;
                ulong slot = (ulong(b) * {mqa_splits}ul + ulong(sid)) * 8ul + ulong(hid);
                float4 cur = *(threadgroup float4*)(&smC[b * 64u + c4]);
                if (!first_tile) {{
                    float4 prev = *(device const float4*)(&MQA_P[slot * {hd}ul + dc + c4]);
                    cur = fma(prev, float4(tg_al[b]), cur);
                }}
                *(device float4*)(&MQA_P[slot * {hd}ul + dc + c4]) = cur;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        first_tile = false;
    }}
    if (tid < {B}u) {{
        ulong slot = (ulong(tid) * {mqa_splits}ul + ulong(sid)) * 8ul + ulong(hid);
        MQA_P[{mp_off}ul + slot] = tg_m[tid];
        MQA_P[{lp_off}ul + slot] = tg_l[tid];
    }}
}}

kernel void st_mqa_comb_{tag}(
    device const float* MQA_P [[buffer(0)]],
    device bfloat* ACT [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{{
    const uint hid = tid >> 5;
    const uint lane = tid & 31u;
    float mg = -1e30f, lg = 0.0f;
    float4 og[{v4_l}];
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < {v4_l}u; ++g) og[g] = float4(0.0f);
    for (uint s = 0u; s < {mqa_splits}u; ++s) {{
        ulong slot = (ulong(gid) * {mqa_splits}ul + ulong(s)) * 8ul + ulong(hid);
        float ms = MQA_P[{mp_off}ul + slot];
        float ls = MQA_P[{lp_off}ul + slot];
        float mgn = max(mg, ms);
        float ao = fast::exp(mg - mgn);
        float ac = fast::exp(ms - mgn);
        lg = fma(ls, ac, lg * ao);
        mg = mgn;
        ulong obb = slot * {hd}ul;
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < {v4_l}u; ++g) {{
            float4 cov = *(device const float4*)(&MQA_P[obb + g * 128u + lane * 4u]);
            og[g] = fma(float4(ac), cov, og[g] * ao);
        }}
    }}
    float il = 1.0f / max(lg, 1e-9f);
    ulong aob = {OFF_AO}ul + ulong(gid) * {STR_AO}ul + ulong(hid) * {hd}ul;
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < {v4_l}u; ++g) {{
        *(device bfloat4*)(&ACT[aob + g * 128u + lane * 4u]) = bfloat4(og[g] * il);
    }}
}}
""")

    # 3. Vectorized PostNorms with inline multi-strip split-K reduction + fused CTX_TAP write (ZERO blit switches!)
    def _postnorm(
        nm: str, y_off: int, res_off: int, out_off: int, nw_idx: int,
        lsc_idx: int | None, apply_rms: bool, apply_fw: bool, n_strips: int, has_tap: bool,
        nw_meta_idx: int = -1, nw_b64_bit: int = -1,
        next_nw_kind: str = "",  # "" | "ffn" | "next_in"
    ) -> str:
        m_str = 32 if solved_v2 else 24
        strip_sum = " + ".join(f"float(ACT[yb + {si * B * STR_D}ul + d])" for si in range(max(1, n_strips)))
        lsc_load = f"    const float lscf = float(W_BF16[ulong(META[mbase + {lsc_idx}])]);" if lsc_idx is not None else ""
        lsc_mul = " * lscf" if lsc_idx is not None else ""
        tap_arg = "    device bfloat* CTX_TAP [[buffer(4)]],\n" if has_tap else ""
        tap_decl = "    const int tap_slot = LYR_CFG[1];\n" if has_tap else ""
        tap_st = (
            f"        if (tap_slot >= 0) CTX_TAP[ulong(gid) * {len(DFLASH2_TAP_LAYERS) * D}ul + ulong(tap_slot) * {D}ul + d] = ob;\n"
            if has_tap else ""
        )
        if solved_v2:
            nw_setup = (
                f"    const long o_nw = META[mbase + {nw_idx}];\n"
                f"    const long o_nwm = META[mbase + {nw_meta_idx}];\n"
                f"    const ulong flg = ulong(META[mbase + 31]);\n"
                f"    const bool nw_b64 = ((flg >> {nw_b64_bit}) & 1ul) != 0ul;"
            )
            nw_read = "decode_norm_val(W_BF16, o_nw, o_nwm, nw_b64, d)"
        else:
            nw_setup = f"    const ulong o_nw = ulong(META[mbase + {nw_idx}]);"
            nw_read = "float(W_BF16[o_nw + d])"

        if apply_rms and solved_v2 and next_nw_kind == "ffn":
            tail = f"""    float sgs2 = simd_sum(sq2);
    if (lane == 0u) sm_r[sg] = sgs2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = simd_sum(lane < 8u ? sm_r[lane] : 0.0f);
    float irms2 = rsqrt(tot2 * {inv_d:.9e}f + 1e-6f);
    const long nx_c = META[mbase + 26];
    const long nx_m = META[mbase + 27];
    const bool nx_b64 = ((flg >> 3) & 1ul) != 0ul;
    const bool nx_fw = ((flg >> 1) & 1ul) != 0ul;
    #pragma clang loop unroll(full)
    for (uint bi = 0u; bi < {D // 512}u; ++bi) {{
        uint c0 = bi * 512u + sg * 64u + lane * 2u;
        float v0 = sm_f[c0] * irms2 * decode_norm_val(W_BF16, nx_c, nx_m, nx_b64, c0);
        float v1 = sm_f[c0 + 1u] * irms2 * decode_norm_val(W_BF16, nx_c, nx_m, nx_b64, c0 + 1u);
        if (nx_fw) fwht64_pair(v0, v1, lane);
        ACT_H[xb + c0] = half(v0);
        ACT_H[xb + c0 + 1u] = half(v1);
    }}"""
        elif apply_rms and solved_v2 and next_nw_kind == "next_in":
            tail = f"""    float sgs2 = simd_sum(sq2);
    if (lane == 0u) sm_r[sg] = sgs2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = simd_sum(lane < 8u ? sm_r[lane] : 0.0f);
    float irms2 = rsqrt(tot2 * {inv_d:.9e}f + 1e-6f);
    const ulong nbase = ulong(LYR_CFG[0] + 1) * 32ul;
    const long nx_c = META[nbase + 24];
    const long nx_m = META[nbase + 25];
    const ulong nflg = ulong(META[nbase + 31]);
    const bool nx_b64 = ((nflg >> 2) & 1ul) != 0ul;
    const bool nx_fw = (nflg & 1ul) != 0ul;
    #pragma clang loop unroll(full)
    for (uint bi = 0u; bi < {D // 512}u; ++bi) {{
        uint c0 = bi * 512u + sg * 64u + lane * 2u;
        float v0 = sm_f[c0] * irms2 * decode_norm_val(W_BF16, nx_c, nx_m, nx_b64, c0);
        float v1 = sm_f[c0 + 1u] * irms2 * decode_norm_val(W_BF16, nx_c, nx_m, nx_b64, c0 + 1u);
        if (nx_fw) fwht64_pair(v0, v1, lane);
        ACT_H[xb + c0] = half(v0);
        ACT_H[xb + c0 + 1u] = half(v1);
    }}"""
        elif apply_rms:
            fw_c = "fwht64_pair(v0, v1, lane);" if apply_fw else ""
            tail = f"""    float sgs2 = simd_sum(sq2);
    if (lane == 0u) sm_r[sg] = sgs2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = simd_sum(lane < 8u ? sm_r[lane] : 0.0f);
    float irms2 = rsqrt(tot2 * {inv_d:.9e}f + 1e-6f);
    #pragma clang loop unroll(full)
    for (uint bi = 0u; bi < {D // 512}u; ++bi) {{
        uint c0 = bi * 512u + sg * 64u + lane * 2u;
        float v0 = sm_f[c0] * irms2;
        float v1 = sm_f[c0 + 1u] * irms2;
        {fw_c}
        ACT_H[xb + c0] = half(v0);
        ACT_H[xb + c0 + 1u] = half(v1);
    }}"""
        else:
            tail = ""
        xrot_direct = "        ACT_H[xb + d] = half(ov);\n" if not apply_rms else ""
        return f"""
kernel void {nm}(
    device const bfloat* W_BF16 [[buffer(0)]],
    device const long* META [[buffer(1)]],
    device bfloat* ACT [[buffer(2)]],
    device const int* LYR_CFG [[buffer(3)]],
{tap_arg}    uint tid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{{
    threadgroup float sm_f[{D}];
    threadgroup float sm_r[8];
    device half* ACT_H = (device half*)ACT;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const ulong mbase = ulong(LYR_CFG[0]) * {m_str}ul;
{nw_setup}
{lsc_load}
{tap_decl}    const ulong yb = {y_off}ul + ulong(gid) * {STR_D}ul;
    const ulong rb = {res_off}ul + ulong(gid) * {STR_D}ul;
    const ulong ob_base = {out_off}ul + ulong(gid) * {STR_D}ul;
    const ulong xb = {OFF_XROT}ul + ulong(gid) * {STR_XROT}ul;
    float sq1 = 0.0f;
    for (uint d = tid; d < {D}u; d += 256u) {{
        float yv = {strip_sum};
        sm_f[d] = yv;
        sq1 = fma(yv, yv, sq1);
    }}
    float sgs1 = simd_sum(sq1);
    if (lane == 0u) sm_r[sg] = sgs1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot1 = simd_sum(lane < 8u ? sm_r[lane] : 0.0f);
    float irms1 = rsqrt(tot1 * {inv_d:.9e}f + 1e-6f);
    float sq2 = 0.0f;
    for (uint d = tid; d < {D}u; d += 256u) {{
        float yw = sm_f[d] * irms1 * {nw_read};
        float ov = (yw + float(ACT[rb + d])){lsc_mul};
        sm_f[d] = ov;
        sq2 = fma(ov, ov, sq2);
        bfloat ob = bfloat(ov);
        ACT[ob_base + d] = ob;
{xrot_direct}{tap_st}    }}
{tail}
}}
"""

    parts.append(_postnorm("st_pa_norm", OFF_TMP, OFF_X, OFF_RES, 4, None, True, use_fwht64, oproj_splits, False, nw_meta_idx=28, nw_b64_bit=4, next_nw_kind="ffn"))
    parts.append(_postnorm("st_pffn_norm", OFF_YP, OFF_RES, OFF_TMP, 11, None, False, False, wd_splits, False, nw_meta_idx=29, nw_b64_bit=5))
    parts.append(_postnorm("st_pple_norm", OFF_YP, OFF_TMP, OFF_X, 16, 17, True, use_fwht64, 1, True, nw_meta_idx=30, nw_b64_bit=6, next_nw_kind="next_in"))
    if include_draft_pffn:
        parts.append(_postnorm("df_pffn_rms", OFF_YP, OFF_RES, OFF_X, 11, None, True, True, wd_splits, False))
    return "".join(parts)


class CompiledGemma4MMAVerifier:
    """Hardware M5 Neural Accelerator (Metal 4 `mpp::matmul2d`) & FP16 `simdgroup_matrix_8x8` Gemma-4-E2B verifier."""

    def __init__(
        self,
        megapack_path: str | Path,
        *,
        node_arch: NodeArch,
        batch_size: int = 8,
        kv_len_sliding: int = 512,
        kv_len_global: int = 512,
        mqa_splits: int = 16,
        G_lm: int = 256,
        backend: str = "metal4_na",
        dev: Any = None,
    ) -> None:
        from .metal_solved_exec import MetalDevice

        if batch_size not in (8, 16):
            raise ValueError(f"CompiledGemma4MMAVerifier requires batch_size in (8, 16), got {batch_size}")
        if backend not in ("metal4_na", "air_mma"):
            raise ValueError(f"Unsupported backend={backend!r}, expected 'metal4_na' or 'air_mma'")
        self.B = int(batch_size)
        self.node_arch = node_arch
        self.backend = str(backend)
        self.kv_len_sliding = int(kv_len_sliding)
        self.kv_len_global = int(kv_len_global)
        self.mqa_splits = int(mqa_splits)
        self.G_lm = int(G_lm)

        p = Path(megapack_path)
        with open(p, "rb") as f:
            if f.read(8) != _MEGA_MAGIC:
                raise ValueError(f"Invalid .megapack magic in {p}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            self.meta = json.loads(f.read(hlen))
            hdr_pad = (-(16 + hlen)) % _ALIGN
            f.seek(16 + hlen + hdr_pad)
            blob = f.read()

        m = self.meta
        self.D = int(m["D"])
        self.PLE = int(m["PLE"])
        self.n_layers = int(m["n_layers"])
        self._is_v2 = m.get("format") == "megapack_v2_solved"
        self._meta_stride = int(m.get("layer_meta_stride", 32 if self._is_v2 else 24))
        self._oproj_splits = 4 if self.backend == "metal4_na" else 2
        self._wd_splits = 6 if self.backend == "metal4_na" else 4
        self._lay = _mma_act_layout(self.B, self.D)
        lay = self._lay

        self.dev = dev if dev is not None else MetalDevice()
        self.weight_blob = _alloc_private_shared_buffer(self.dev, max(_ALIGN, len(blob)))
        self.weight_blob.copy_from_tensor(torch.frombuffer(bytearray(blob), dtype=torch.uint8), 0)

        cap = air_capability_for_node(node_arch)
        self._id_to_codec = ("asym4_g64", "slut4b", "slut2b", "bin1b")
        if self.backend == "metal4_na":
            eff_mask = (~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)
            src_parts = [
                _metal4_common_header(eff_mask),
                _metal4_aux_src(
                    D=self.D, B=self.B, use_fwht64=bool(m.get("use_fwht64", False)),
                    kv_len_sliding=self.kv_len_sliding, kv_len_global=self.kv_len_global,
                    mqa_splits=self.mqa_splits, lay=lay,
                    oproj_splits=self._oproj_splits, wd_splits=self._wd_splits,
                    solved_v2=self._is_v2,
                ),
            ]
            knames = [
                "st_init_rms", "st_mqa_split_s", "st_mqa_comb_s", "st_mqa_split_g", "st_mqa_comb_g",
                "st_pa_norm", "st_pffn_norm", "st_pple_norm",
            ]
            if self._is_v2:
                lmeta_rows = m["layer_meta"]
                def _used(shift: int) -> list[str]:
                    return sorted({self._id_to_codec[(int(r[31]) >> shift) & 3] for r in lmeta_rows})
                for c in _used(7):
                    kn = f"mm_qkv_{c}"; knames.append(kn)
                    src_parts.append(_metal4_na_linear_src(
                        kn, codec=c, B=self.B, NT=32, w_meta_idx=0, sw_meta_idx=1,
                        n_expr="meta:19", k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_Q"], out_stride=lay["STR_Q"],
                        meta_stride=self._meta_stride,
                    ))
                for c in _used(9):
                    kn = f"mm_oproj_{c}"; knames.append(kn)
                    src_parts.append(_metal4_na_linear_src(
                        kn, codec=c, B=self.B, NT=64, w_meta_idx=2, sw_meta_idx=3,
                        n_expr=self.D, k_expr="meta:22", x_base_off=lay["OFF_AO"], x_stride=lay["STR_AO"],
                        x_is_half=False, x_scale64=False, out_act_off=lay["OFF_TMP"], out_stride=lay["STR_D"],
                        post_scale=1.0, k_splits=self._oproj_splits, meta_stride=self._meta_stride,
                    ))
                for c in _used(11):
                    kn = f"mm_gu_{c}"; knames.append(kn)
                    src_parts.append(_metal4_na_linear_src(
                        kn, codec=c, B=self.B, NT=64, w_meta_idx=5, sw_meta_idx=6,
                        n_expr="meta:20:2", k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_HACT"], out_stride=lay["STR_HACT"],
                        epilogue="geglu_half_div64", meta_stride=self._meta_stride,
                    ))
                for c in _used(13):
                    kn = f"mm_wd_{c}"; knames.append(kn)
                    src_parts.append(_metal4_na_linear_src(
                        kn, codec=c, B=self.B, NT=64, w_meta_idx=9, sw_meta_idx=10,
                        n_expr=self.D, k_expr="meta:20", x_base_off=lay["OFF_HACT"], x_stride=lay["STR_HACT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
                        post_scale=64.0, k_splits=self._wd_splits, meta_stride=self._meta_stride,
                    ))
                for c in _used(15):
                    kn = f"mm_ple_gate_{c}"; knames.append(kn)
                    src_parts.append(_metal4_na_linear_src(
                        kn, codec=c, B=self.B, NT=16, w_meta_idx=12, sw_meta_idx=13,
                        n_expr=self.PLE, k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_PA"], out_stride=lay["STR_PA"],
                        k_splits=3, meta_stride=self._meta_stride,
                    ))
                for c in _used(17):
                    kn = f"mm_ple_proj_{c}"; knames.append(kn)
                    src_parts.append(_metal4_na_linear_src(
                        kn, codec=c, B=self.B, NT=32, w_meta_idx=14, sw_meta_idx=15,
                        n_expr=self.D, k_expr=self.PLE, x_base_off=lay["OFF_PA"], x_stride=lay["STR_PA"],
                        x_is_half=False, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
                        ep_off=lay["OFF_EP"], ep_stride=lay["STR_EP"], x_ple_strips=3, meta_stride=self._meta_stride,
                    ))
                knames.append("mm_lm_head")
                src_parts.append(_metal4_na_lm_head_src(
                    "mm_lm_head", codec=m["lm_head_codec"], B=self.B, G=self.G_lm, D=self.D, xrot_off=lay["OFF_XROT"],
                ))
            else:
                src_parts.extend([
                    _metal4_na_linear_src(
                        "mm_qkv", codec=m["attn_codec"], B=self.B, NT=32, w_meta_idx=0, sw_meta_idx=1,
                        n_expr="meta:19", k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_Q"], out_stride=lay["STR_Q"],
                    ),
                    _metal4_na_linear_src(
                        "mm_oproj", codec=m["attn_codec"], B=self.B, NT=64, w_meta_idx=2, sw_meta_idx=3,
                        n_expr=self.D, k_expr="meta:22", x_base_off=lay["OFF_AO"], x_stride=lay["STR_AO"],
                        x_is_half=False, x_scale64=False, out_act_off=lay["OFF_TMP"], out_stride=lay["STR_D"],
                        post_scale=1.0, k_splits=self._oproj_splits,
                    ),
                    _metal4_na_linear_src(
                        "mm_gu_base", codec=m["ffn_base_codec"], B=self.B, NT=64, w_meta_idx=5, sw_meta_idx=6,
                        n_expr="meta:20:2", k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_HACT"], out_stride=lay["STR_HACT"],
                        epilogue="geglu_half_div64",
                    ),
                    _metal4_na_linear_src(
                        "mm_wd_base", codec=m["ffn_base_codec"], B=self.B, NT=64, w_meta_idx=9, sw_meta_idx=10,
                        n_expr=self.D, k_expr="meta:20", x_base_off=lay["OFF_HACT"], x_stride=lay["STR_HACT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
                        post_scale=64.0, k_splits=self._wd_splits,
                    ),
                    _metal4_na_linear_src(
                        "mm_gu_wide", codec=m["ffn_wide_codec"], B=self.B, NT=64, w_meta_idx=5, sw_meta_idx=6,
                        n_expr="meta:20:2", k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_HACT"], out_stride=lay["STR_HACT"],
                        epilogue="geglu_half_div64",
                    ),
                    _metal4_na_linear_src(
                        "mm_wd_wide", codec=m["ffn_wide_codec"], B=self.B, NT=64, w_meta_idx=9, sw_meta_idx=10,
                        n_expr=self.D, k_expr="meta:20", x_base_off=lay["OFF_HACT"], x_stride=lay["STR_HACT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
                        post_scale=64.0, k_splits=self._wd_splits,
                    ),
                    _metal4_na_linear_src(
                        "mm_ple_gate", codec=m["ple_codec"], B=self.B, NT=16, w_meta_idx=12, sw_meta_idx=13,
                        n_expr=self.PLE, k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                        x_is_half=True, x_scale64=False, out_act_off=lay["OFF_PA"], out_stride=lay["STR_PA"],
                        k_splits=3,
                    ),
                    _metal4_na_linear_src(
                        "mm_ple_proj", codec=m["ple_codec"], B=self.B, NT=32, w_meta_idx=14, sw_meta_idx=15,
                        n_expr=self.D, k_expr=self.PLE, x_base_off=lay["OFF_PA"], x_stride=lay["STR_PA"],
                        x_is_half=False, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
                        ep_off=lay["OFF_EP"], ep_stride=lay["STR_EP"], x_ple_strips=3,
                    ),
                    _metal4_na_lm_head_src(
                        "mm_lm_head", codec=m["lm_head_codec"], B=self.B, G=self.G_lm, D=self.D, xrot_off=lay["OFF_XROT"],
                    ),
                ])
                knames.extend([
                    "mm_qkv", "mm_oproj", "mm_gu_base", "mm_wd_base", "mm_gu_wide", "mm_wd_wide",
                    "mm_ple_gate", "mm_ple_proj", "mm_lm_head",
                ])
            self.metallib = _compile_metal4_metallib("".join(src_parts), cap)
        else:
            b = AirModuleBuilder(cap, module_name=f"g4mma2_{m['profile']}_b{self.B}")
            knames = _emit_mma_aux_kernels(
                b, D=self.D, B=self.B, use_fwht64=bool(m["use_fwht64"]),
                kv_len_sliding=self.kv_len_sliding, kv_len_global=self.kv_len_global,
                mqa_splits=self.mqa_splits, lay=lay,
                oproj_splits=self._oproj_splits, wd_splits=self._wd_splits,
            )
            knames.append(_emit_mma_linear_kernel(
                b, "mm_qkv", codec=m["attn_codec"], B=self.B, n_sgs=4, w_meta_idx=0, sw_meta_idx=1,
                n_expr="meta:19", k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                x_is_half=True, x_scale64=False, out_act_off=lay["OFF_Q"], out_stride=lay["STR_Q"],
            ))
            knames.append(_emit_mma_linear_kernel(
                b, "mm_oproj", codec=m["attn_codec"], B=self.B, n_sgs=4, w_meta_idx=2, sw_meta_idx=3,
                n_expr=self.D, k_expr="meta:22", x_base_off=lay["OFF_AO"], x_stride=lay["STR_AO"],
                x_is_half=False, x_scale64=True, out_act_off=lay["OFF_TMP"], out_stride=lay["STR_D"],
                post_scale=64.0, k_splits=self._oproj_splits,
            ))
            for tag, fc in (("base", m["ffn_base_codec"]), ("wide", m["ffn_wide_codec"])):
                knames.append(_emit_mma_linear_kernel(
                    b, f"mm_gu_{tag}", codec=fc, B=self.B, n_sgs=4, w_meta_idx=5, sw_meta_idx=6,
                    n_expr="meta:20:2", k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                    x_is_half=True, x_scale64=False, out_act_off=lay["OFF_HACT"], out_stride=lay["STR_HACT"],
                    epilogue="geglu_half_div64",
                ))
                knames.append(_emit_mma_linear_kernel(
                    b, f"mm_wd_{tag}", codec=fc, B=self.B, n_sgs=4, w_meta_idx=9, sw_meta_idx=10,
                    n_expr=self.D, k_expr="meta:20", x_base_off=lay["OFF_HACT"], x_stride=lay["STR_HACT"],
                    x_is_half=True, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
                    post_scale=64.0, k_splits=self._wd_splits,
                ))
            knames.append(_emit_mma_linear_kernel(
                b, "mm_ple_gate", codec=m["ple_codec"], B=self.B, n_sgs=2, w_meta_idx=12, sw_meta_idx=13,
                n_expr=self.PLE, k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                x_is_half=True, x_scale64=False, out_act_off=lay["OFF_PA"], out_stride=lay["STR_PA"],
                epilogue="ple_gelu_mul_ep", ep_off=lay["OFF_EP"], ep_stride=lay["STR_EP"],
            ))
            knames.append(_emit_mma_linear_kernel(
                b, "mm_ple_proj", codec=m["ple_codec"], B=self.B, n_sgs=2, w_meta_idx=14, sw_meta_idx=15,
                n_expr=self.D, k_expr=self.PLE, x_base_off=lay["OFF_PA"], x_stride=lay["STR_PA"],
                x_is_half=False, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
            ))
            knames.append(_emit_mma_lm_head_topk_kernel(
                b, "mm_lm_head", codec=m["lm_head_codec"], B=self.B, G=self.G_lm, D=self.D, xrot_off=lay["OFF_XROT"],
            ))
            self.metallib = compile_air_metallib(b.build_ir(), cap, validate=True)
        self.pipes = self.dev.compile_metallib_pipelines(self.metallib, knames)

        flat = [int(v) for row in m["layer_meta"] for v in row]
        if self._is_v2:
            # Sentinel row at index n_layers carries final_nw + lm_head_fwht64 so st_pple_norm needs zero branches!
            sentinel = [0] * 32
            sentinel[24] = int(m.get("final_nw_c_off", -1))
            sentinel[25] = int(m.get("final_nw_m_off", -1))
            sentinel[31] = (int(bool(m.get("lm_head_fwht64", False))) << 0) | (int(bool(m.get("final_nw_is_blk64", False))) << 2)
            flat.extend(sentinel)
        self.b_meta = _alloc_private_shared_buffer(self.dev, len(flat) * 8)
        self.b_meta.copy_from_tensor(torch.tensor(flat, dtype=torch.int64), 0)
        self.b_lm_meta = _alloc_private_shared_buffer(self.dev, 32)
        self.b_lm_meta.copy_from_tensor(torch.tensor([int(m["lm_w_off"]), int(m["lm_sw_off"]), int(m["V_shard"]), 0], dtype=torch.int64), 0)

        self._cfg_stride = 256
        tap_idx = {lyr: ti for ti, lyr in enumerate(DFLASH2_TAP_LAYERS)}
        cfg_t = torch.zeros(self.n_layers * (self._cfg_stride // 4), dtype=torch.int32)
        for l in range(self.n_layers):
            cfg_t[l * (self._cfg_stride // 4)] = l
            cfg_t[l * (self._cfg_stride // 4) + 1] = tap_idx.get(l, -1)
        self.b_lyr_cfg = _alloc_private_shared_buffer(self.dev, int(cfg_t.numel()) * 4)
        self.b_lyr_cfg.copy_from_tensor(cfg_t, 0)

        self.b_act = _alloc_private_shared_buffer(self.dev, lay["TOTAL"] * 2)
        self.b_k_slid = _alloc_private_shared_buffer(self.dev, self.kv_len_sliding * 256 * 2)
        self.b_v_slid = _alloc_private_shared_buffer(self.dev, self.kv_len_sliding * 256 * 2)
        self.b_k_glob = _alloc_private_shared_buffer(self.dev, self.kv_len_global * 512 * 2)
        self.b_v_glob = _alloc_private_shared_buffer(self.dev, self.kv_len_global * 512 * 2)
        tot_sp = self.B * self.mqa_splits
        self.b_mqa_p = _alloc_private_shared_buffer(self.dev, (tot_sp * 8 * 512 + tot_sp * 16) * 4)
        self.b_out_val = _alloc_private_shared_buffer(self.dev, max(64, self.B * self.G_lm * 4))
        self.b_out_id = _alloc_private_shared_buffer(self.dev, max(64, self.B * self.G_lm * 4))
        # Shared DFlash-2 context tap buffer: [5 tap layers, B, D] bfloat16 (zero-copy GPU blit from ACT[OFF_X])
        self.b_ctx_tap = _alloc_private_shared_buffer(self.dev, len(DFLASH2_TAP_LAYERS) * self.B * self.D * 2)

        self.b_act.copy_from_tensor(torch.zeros(lay["TOTAL"], dtype=torch.bfloat16), 0)
        torch.manual_seed(42)
        for buf, n in [
            (self.b_k_slid, self.kv_len_sliding * 256), (self.b_v_slid, self.kv_len_sliding * 256),
            (self.b_k_glob, self.kv_len_global * 512), (self.b_v_glob, self.kv_len_global * 512),
        ]:
            buf.copy_from_tensor((torch.randn(n, dtype=torch.bfloat16) * 0.05).contiguous(), 0)

    def set_input(self, x_in: torch.Tensor) -> None:
        x2 = x_in.to(torch.bfloat16).contiguous().view(-1, self.D)
        for b_i in range(self.B):
            self.b_act.copy_from_tensor(x2[b_i if b_i < int(x2.shape[0]) else 0].contiguous(), b_i * self._lay["STR_D"] * 2)

    def encode_body(self, enc: Any, *, tap_ctx: bool = True) -> None:
        """Encode all 35 Gemma-4-E2B layers into `enc` (optionally tapping 5 hidden states for DFlash-2)."""
        p = self.pipes
        ltypes = self.meta["layer_types"]
        first_sh = int(self.meta["first_shared"])
        lmeta = self.meta["layer_meta"]
        tap_idx = {lyr: ti for ti, lyr in enumerate(DFLASH2_TAP_LAYERS)}

        enc.set_pipeline(p["st_init_rms"])
        if self._is_v2 and self.backend == "metal4_na":
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.b_meta, 0, 1); enc.set_buffer(self.b_act, 0, 2)
        else:
            enc.set_buffer(self.b_act, 0, 0)
        enc.dispatch((self.B, 1, 1), (256, 1, 1))

        is_na = self.backend == "metal4_na"
        nt_main = 64 if is_na else 32
        nt_qkv = 32
        nt_ple_g = 16
        ple_g_splits = 3 if is_na else 1
        nt_ple_p = 32 if is_na else 16
        thr_ple = 128 if is_na else 64
        mqa_grid = (8 * self.mqa_splits) if is_na else (self.B * self.mqa_splits)
        mqa_thr = 128 if is_na else 256

        for l in range(self.n_layers):
            co = l * self._cfg_stride
            is_g = ltypes[l] == "full_attention"
            is_sh = l >= first_sh
            qkv_n = int(lmeta[l][19])
            ff_l = int(lmeta[l][20])
            if self._is_v2 and is_na:
                fl = int(lmeta[l][31])
                k_qkv = f"mm_qkv_{self._id_to_codec[(fl >> 7) & 3]}"
                k_op = f"mm_oproj_{self._id_to_codec[(fl >> 9) & 3]}"
                k_gu = f"mm_gu_{self._id_to_codec[(fl >> 11) & 3]}"
                k_wd = f"mm_wd_{self._id_to_codec[(fl >> 13) & 3]}"
                k_pg = f"mm_ple_gate_{self._id_to_codec[(fl >> 15) & 3]}"
                k_pp = f"mm_ple_proj_{self._id_to_codec[(fl >> 17) & 3]}"
            else:
                ft = "wide" if is_sh else "base"
                k_qkv, k_op, k_gu, k_wd, k_pg, k_pp = "mm_qkv", "mm_oproj", f"mm_gu_{ft}", f"mm_wd_{ft}", "mm_ple_gate", "mm_ple_proj"

            enc.set_pipeline(p[k_qkv])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch(((qkv_n + nt_qkv - 1) // nt_qkv, 1, 1), (128, 1, 1))
            mt = "g" if is_g else "s"
            enc.set_pipeline(p[f"st_mqa_split_{mt}"])
            enc.set_buffer(self.b_act, 0, 0); enc.set_buffer(self.b_k_glob if is_g else self.b_k_slid, 0, 1); enc.set_buffer(self.b_v_glob if is_g else self.b_v_slid, 0, 2); enc.set_buffer(self.b_mqa_p, 0, 3)
            enc.dispatch((mqa_grid, 1, 1), (mqa_thr, 1, 1))
            enc.set_pipeline(p[f"st_mqa_comb_{mt}"])
            enc.set_buffer(self.b_mqa_p, 0, 0); enc.set_buffer(self.b_act, 0, 1)
            enc.dispatch((self.B, 1, 1), (256, 1, 1))
            enc.set_pipeline(p[k_op])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch((((self.D + nt_main - 1) // nt_main) * self._oproj_splits, 1, 1), (128, 1, 1))
            enc.set_pipeline(p["st_pa_norm"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.b_meta, 0, 1); enc.set_buffer(self.b_act, 0, 2); enc.set_buffer(self.b_lyr_cfg, co, 3)
            enc.dispatch((self.B, 1, 1), (256, 1, 1))
            enc.set_pipeline(p[k_gu])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch(((2 * ff_l + nt_main - 1) // nt_main, 1, 1), (128, 1, 1))
            enc.set_pipeline(p[k_wd])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch((((self.D + nt_main - 1) // nt_main) * self._wd_splits, 1, 1), (128, 1, 1))
            enc.set_pipeline(p["st_pffn_norm"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.b_meta, 0, 1); enc.set_buffer(self.b_act, 0, 2); enc.set_buffer(self.b_lyr_cfg, co, 3)
            enc.dispatch((self.B, 1, 1), (256, 1, 1))
            enc.set_pipeline(p[k_pg])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch((((self.PLE + nt_ple_g - 1) // nt_ple_g) * ple_g_splits, 1, 1), (thr_ple, 1, 1))
            enc.set_pipeline(p[k_pp])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch(((self.D + nt_ple_p - 1) // nt_ple_p, 1, 1), (thr_ple, 1, 1))
            enc.set_pipeline(p["st_pple_norm"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.b_meta, 0, 1); enc.set_buffer(self.b_act, 0, 2); enc.set_buffer(self.b_lyr_cfg, co, 3)
            if is_na:
                enc.set_buffer(self.b_ctx_tap, 0, 4)
            enc.dispatch((self.B, 1, 1), (256, 1, 1))
            if (not is_na) and tap_ctx and l in tap_idx:
                ti = tap_idx[l]
                enc.blit_copy(self.b_act, 0, self.b_ctx_tap, ti * self.B * self.D * 2, self.B * self.D * 2)

    def encode_lm_head(self, enc: Any) -> None:
        enc.set_pipeline(self.pipes["mm_lm_head"])
        enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1)
        enc.set_buffer(self.b_lm_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3)
        enc.set_buffer(self.b_out_val, 0, 4); enc.set_buffer(self.b_out_id, 0, 5)
        enc.dispatch((self.G_lm, 1, 1), (128, 1, 1))

    def run_verify_step(self, x_in: torch.Tensor | None = None, *, include_lm_head: bool = True, tap_ctx: bool = True) -> float:
        if x_in is not None:
            self.set_input(x_in)
        enc = self.dev.new_command_encoder()
        self.encode_body(enc, tap_ctx=tap_ctx)
        if include_lm_head:
            self.encode_lm_head(enc)
        cb = enc.commit_async()
        gpu_ms, _ = _wait_cbs_gpu_ms([cb])
        return gpu_ms

    def top1_tokens(self) -> list[tuple[int, float]]:
        vals = self.b_out_val.as_tensor((self.B, self.G_lm), torch.float32).tolist()
        ids = self.b_out_id.as_tensor((self.B, self.G_lm), torch.int32).tolist()
        v_off = int(self.meta["V_offset"])
        out: list[tuple[int, float]] = []
        for b_i in range(self.B):
            bi = max(range(self.G_lm), key=vals[b_i].__getitem__)
            out.append((int(ids[b_i][bi]) + v_off, float(vals[b_i][bi])))
        return out


# =============================================================================
# DFlash-2 / DFly-2 5-Layer Block-Diffusion Drafter (Shared Target KV + Tied LM Head)
# =============================================================================

class CompiledDFlash2Drafter:
    """5-layer parallel block-diffusion DFlash-2 drafter (`D=1536, FF=3072`, `slut2b` = 32.4 MB SLC-resident!).

    Zero separate draft KV cache: projects target's 5 tapped hidden states via `fc_ctx` (`[1536, 5*1536]`)
    and shares target's sliding KV buffer (`b_k_slid, b_v_slid`) plus target's tied 262k `lm_head` (`weight_blob`).
    Executes on its OWN Metal command queue (`draft_queue`) so it can overlap concurrently with Target's `lm_head`
    via hardware `MTLSharedEvent` handoff!
    """

    def __init__(
        self,
        target: CompiledGemma4MMAVerifier,
        *,
        n_draft_layers: int = 5,
        ff_draft: int = 3072,
        draft_codec: str = "slut2b",
        draft_lm_vocab: int | None = None,
    ) -> None:
        from .eager_guard import allow_compiler_frontend
        from .metal_solved_exec import MetalCommandEncoder

        self.target = target
        self.dev = target.dev
        self.B = target.B
        self.D = target.D
        self.n_layers = int(n_draft_layers)
        self.ff_draft = int(ff_draft)
        self.draft_codec = str(draft_codec)
        self.draft_lm_vocab = int(draft_lm_vocab) if draft_lm_vocab is not None else int(target.meta["V_shard"])
        self.backend = target.backend
        if self.backend == "metal4_na":
            self._oproj_splits = 4
            self._wd_splits = 6 if (self.ff_draft % 3072 == 0) else (3 if (self.ff_draft % 1536 == 0) else 1)
        else:
            self._oproj_splits = 2
            self._wd_splits = 3 if (self.ff_draft % 1536 == 0) else (2 if (self.ff_draft % 1024 == 0) else 1)
        self._lay = _mma_act_layout(self.B, self.D)
        lay = self._lay

        # Dedicated parallel Metal command queue for true GPU-concurrent DFly-2 drafting!
        self._draft_queue = int(self.dev._rt.p(self.dev.device_handle, b"newCommandQueue") or 0)
        if not self._draft_queue:
            raise RuntimeError("Failed to create secondary MTLCommandQueue for DFlash-2 drafter")
        self._ev = self.dev.new_shared_event()
        self._ev_gen = 0
        self._cmd_enc_cls = MetalCommandEncoder

        # Pack realistic-shaped DFlash-2 weights (fc_ctx + 5 layers of QKV/O/GateUp/Down + norms) in slut2b (~32.4 MB!)
        blobs: list[bytes] = []
        cur_off = 0
        def _add(t: torch.Tensor) -> int:
            nonlocal cur_off
            tc = t.contiguous()
            nbytes = int(tc.numel()) * int(tc.element_size())
            raw = ctypes.string_at(tc.data_ptr(), nbytes)
            pad = (-len(raw)) % 256
            off = cur_off
            blobs.append(raw + (b"\x00" * pad))
            cur_off += len(raw) + pad
            return off

        layer_meta: list[list[int]] = []
        with allow_compiler_frontend("dflash2_pack"):
            torch.manual_seed(2026)
            # fc_ctx: [D=1536, 5*D=7680] -> projects concatenated 5 target tap layers into shared draft context
            w_ctx = torch.randn(self.D, len(DFLASH2_TAP_LAYERS) * self.D, dtype=torch.float32) * 0.02
            p_ctx, s_ctx = pack_blk128_codec(w_ctx, self.draft_codec, fwht64=False)
            self._o_wctx = _add(p_ctx) // 4
            self._o_swctx = _add(s_ctx) // 2

            for _ in range(self.n_layers):
                wqkv = torch.randn(3072, self.D, dtype=torch.float32) * 0.02
                wo = torch.randn(self.D, 2048, dtype=torch.float32) * 0.02
                wgu = torch.randn(2 * self.ff_draft, self.D, dtype=torch.float32) * 0.02
                wd = torch.randn(self.D, self.ff_draft, dtype=torch.float32) * 0.02
                pqkv, sqkv = pack_blk128_codec(wqkv, self.draft_codec, fwht64=True)
                po, so = pack_blk128_codec(wo, self.draft_codec, fwht64=False)
                pgu, sgu = pack_blk128_codec(wgu, self.draft_codec, fwht64=True)
                pwd, swd = pack_blk128_codec(wd, self.draft_codec, fwht64=False)
                nw_ones = torch.ones(self.D, dtype=torch.bfloat16)
                o_wqkv, o_swqkv = _add(pqkv) // 4, _add(sqkv) // 2
                o_wo, o_swo = _add(po) // 4, _add(so) // 2
                o_panw = _add(nw_ones) // 2
                o_wgu, o_swgu = _add(pgu) // 4, _add(sgu) // 2
                o_wd, o_swd = _add(pwd) // 4, _add(swd) // 2
                o_pfnw = _add(nw_ones) // 2
                o_lsc = _add(torch.ones(1, dtype=torch.bfloat16)) // 2
                layer_meta.append([
                    o_wqkv, o_swqkv, o_wo, o_swo, o_panw,
                    o_wgu, o_swgu, o_wgu, o_swgu, o_wd, o_swd, o_pfnw,
                    0, 0, 0, 0, o_pfnw, o_lsc,
                    0, 3072, self.ff_draft, 0, 2048, 1,
                ])

        self.weight_bytes = cur_off
        raw_all = b"".join(blobs)
        self.weight_blob = _alloc_private_shared_buffer(self.dev, max(_ALIGN, len(raw_all)))
        self.weight_blob.copy_from_tensor(torch.frombuffer(bytearray(raw_all), dtype=torch.uint8), 0)

        cap = air_capability_for_node(target.node_arch)
        if self.backend == "metal4_na":
            eff_mask = (~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)
            src_parts = [
                _metal4_common_header(eff_mask),
                _metal4_aux_src(
                    D=self.D, B=self.B, use_fwht64=True,
                    kv_len_sliding=target.kv_len_sliding, kv_len_global=target.kv_len_global,
                    mqa_splits=target.mqa_splits, lay=lay,
                    oproj_splits=self._oproj_splits, wd_splits=self._wd_splits,
                    include_draft_pffn=True,
                ),
                _metal4_na_linear_src(
                    "df_ctx_proj", codec=self.draft_codec, B=self.B, NT=32, w_meta_idx=0, sw_meta_idx=1,
                    n_expr=self.D, k_expr=len(DFLASH2_TAP_LAYERS) * self.D, x_base_off=0,
                    x_stride=len(DFLASH2_TAP_LAYERS) * self.D, x_is_half=False, x_scale64=False,
                    out_act_off=lay["OFF_X"], out_stride=lay["STR_D"], separate_x_buf=True,
                ),
                _metal4_na_linear_src(
                    "df_qkv", codec=self.draft_codec, B=self.B, NT=32, w_meta_idx=0, sw_meta_idx=1,
                    n_expr=3072, k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                    x_is_half=True, x_scale64=False, out_act_off=lay["OFF_Q"], out_stride=lay["STR_Q"],
                ),
                _metal4_na_linear_src(
                    "df_oproj", codec=self.draft_codec, B=self.B, NT=64, w_meta_idx=2, sw_meta_idx=3,
                    n_expr=self.D, k_expr=2048, x_base_off=lay["OFF_AO"], x_stride=lay["STR_AO"],
                    x_is_half=False, x_scale64=False, out_act_off=lay["OFF_TMP"], out_stride=lay["STR_D"],
                    post_scale=1.0, k_splits=self._oproj_splits,
                ),
                _metal4_na_linear_src(
                    "df_gu", codec=self.draft_codec, B=self.B, NT=64, w_meta_idx=5, sw_meta_idx=6,
                    n_expr=2 * self.ff_draft, k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                    x_is_half=True, x_scale64=False, out_act_off=lay["OFF_HACT"], out_stride=lay["STR_HACT"],
                    epilogue="geglu_half_div64",
                ),
                _metal4_na_linear_src(
                    "df_wd", codec=self.draft_codec, B=self.B, NT=64, w_meta_idx=9, sw_meta_idx=10,
                    n_expr=self.D, k_expr=self.ff_draft, x_base_off=lay["OFF_HACT"], x_stride=lay["STR_HACT"],
                    x_is_half=True, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
                    post_scale=64.0, k_splits=self._wd_splits,
                ),
            ]
            knames = [
                "st_init_rms", "st_mqa_split_s", "st_mqa_comb_s", "st_pa_norm", "df_pffn_rms",
                "df_ctx_proj", "df_qkv", "df_oproj", "df_gu", "df_wd",
            ]
            self.metallib = _compile_metal4_metallib("".join(src_parts), cap)
        else:
            b = AirModuleBuilder(cap, module_name=f"dflash2v2_{self.draft_codec}_b{self.B}_l{self.n_layers}")
            knames = _emit_mma_aux_kernels(
                b, D=self.D, B=self.B, use_fwht64=True,
                kv_len_sliding=target.kv_len_sliding, kv_len_global=target.kv_len_global,
                mqa_splits=target.mqa_splits, lay=lay,
                oproj_splits=self._oproj_splits, wd_splits=self._wd_splits,
            )
            knames.append(_emit_mma_linear_kernel(
                b, "df_ctx_proj", codec=self.draft_codec, B=self.B, n_sgs=4, w_meta_idx=0, sw_meta_idx=1,
                n_expr=self.D, k_expr=len(DFLASH2_TAP_LAYERS) * self.D, x_base_off=0, x_stride=len(DFLASH2_TAP_LAYERS) * self.D,
                x_is_half=False, x_scale64=False, out_act_off=lay["OFF_X"], out_stride=lay["STR_D"],
                separate_x_buf=True,
            ))
            knames.append(_emit_mma_linear_kernel(
                b, "df_qkv", codec=self.draft_codec, B=self.B, n_sgs=4, w_meta_idx=0, sw_meta_idx=1,
                n_expr=3072, k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                x_is_half=True, x_scale64=False, out_act_off=lay["OFF_Q"], out_stride=lay["STR_Q"],
            ))
            knames.append(_emit_mma_linear_kernel(
                b, "df_oproj", codec=self.draft_codec, B=self.B, n_sgs=4, w_meta_idx=2, sw_meta_idx=3,
                n_expr=self.D, k_expr=2048, x_base_off=lay["OFF_AO"], x_stride=lay["STR_AO"],
                x_is_half=False, x_scale64=True, out_act_off=lay["OFF_TMP"], out_stride=lay["STR_D"],
                post_scale=64.0, k_splits=self._oproj_splits,
            ))
            knames.append(_emit_mma_linear_kernel(
                b, "df_gu", codec=self.draft_codec, B=self.B, n_sgs=4, w_meta_idx=5, sw_meta_idx=6,
                n_expr=2 * self.ff_draft, k_expr=self.D, x_base_off=lay["OFF_XROT"], x_stride=lay["STR_XROT"],
                x_is_half=True, x_scale64=False, out_act_off=lay["OFF_HACT"], out_stride=lay["STR_HACT"],
                epilogue="geglu_half_div64",
            ))
            knames.append(_emit_mma_linear_kernel(
                b, "df_wd", codec=self.draft_codec, B=self.B, n_sgs=4, w_meta_idx=9, sw_meta_idx=10,
                n_expr=self.D, k_expr=self.ff_draft, x_base_off=lay["OFF_HACT"], x_stride=lay["STR_HACT"],
                x_is_half=True, x_scale64=False, out_act_off=lay["OFF_YP"], out_stride=lay["STR_D"],
                post_scale=64.0, k_splits=self._wd_splits,
            ))
            knames.append(_emit_stage_postnorm_kernel(
                b, "df_pffn_rms", D=self.D, B=self.B, y_off=lay["OFF_YP"], y_stride=lay["STR_D"],
                res_off=lay["OFF_RES"], res_stride=lay["STR_D"], out_off=lay["OFF_X"], out_stride=lay["STR_D"],
                xrot_off=lay["OFF_XROT"], xrot_stride=lay["STR_XROT"], nw_meta_idx=11, lsc_meta_idx=None,
                apply_rms=True, apply_fwht64=True, separate_y_buf=False,
                n_strips=self._wd_splits, strip_stride=self.B * lay["STR_D"],
            ))
            self.metallib = compile_air_metallib(b.build_ir(), cap, validate=True)
        self.pipes = self.dev.compile_metallib_pipelines(self.metallib, knames)

        # Metadata + scratch buffers (reuses target's shared KV cache + target's tied 262k lm_head!)
        flat = [int(v) for row in layer_meta for v in row]
        self.b_meta = _alloc_private_shared_buffer(self.dev, len(flat) * 8)
        self.b_meta.copy_from_tensor(torch.tensor(flat, dtype=torch.int64), 0)
        ctx_meta = [self._o_wctx, self._o_swctx] + [0] * 22
        self.b_ctx_meta = _alloc_private_shared_buffer(self.dev, 24 * 8)
        self.b_ctx_meta.copy_from_tensor(torch.tensor(ctx_meta, dtype=torch.int64), 0)

        self._cfg_stride = 256
        cfg_t = torch.zeros(self.n_layers * (self._cfg_stride // 4), dtype=torch.int32)
        for l in range(self.n_layers):
            cfg_t[l * (self._cfg_stride // 4)] = l
        self.b_lyr_cfg = _alloc_private_shared_buffer(self.dev, int(cfg_t.numel()) * 4)
        self.b_lyr_cfg.copy_from_tensor(cfg_t, 0)

        self.b_act = _alloc_private_shared_buffer(self.dev, lay["TOTAL"] * 2)
        self.b_act.copy_from_tensor(torch.zeros(lay["TOTAL"], dtype=torch.bfloat16), 0)
        tot_sp = self.B * target.mqa_splits
        self.b_mqa_p = _alloc_private_shared_buffer(self.dev, (tot_sp * 8 * 512 + tot_sp * 16) * 4)
        self.b_out_val = _alloc_private_shared_buffer(self.dev, max(64, self.B * target.G_lm * 4))
        self.b_out_id = _alloc_private_shared_buffer(self.dev, max(64, self.B * target.G_lm * 4))
        self.b_draft_lm_meta = _alloc_private_shared_buffer(self.dev, 32)
        tm = target.meta
        v_eff = min(self.draft_lm_vocab, int(tm["V_shard"]))
        self.b_draft_lm_meta.copy_from_tensor(torch.tensor([int(tm["lm_w_off"]), int(tm["lm_sw_off"]), v_eff, 0], dtype=torch.int64), 0)

    def _new_draft_encoder(self) -> Any:
        class _QProxy:
            __slots__ = ("queue_handle",)
            def __init__(self, qh: int) -> None:
                self.queue_handle = qh
        return self._cmd_enc_cls(_QProxy(self._draft_queue))

    def encode_draft(self, enc: Any, *, include_lm_head: bool = True) -> None:
        """Encode full 5-layer DFlash-2 block-diffusion draft pass (+ optional tied target 262k/shortlist lm_head)."""
        p = self.pipes
        is_na = self.backend == "metal4_na"
        nt_main = 64 if is_na else 32
        mqa_grid = (8 * self.target.mqa_splits) if is_na else (self.B * self.target.mqa_splits)
        mqa_thr = 128 if is_na else 256
        # 1. Context feature projection (tapped 5 target hidden states in target.b_ctx_tap -> draft hidden stream!)
        enc.set_pipeline(p["df_ctx_proj"])
        enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1)
        enc.set_buffer(self.b_ctx_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3)
        enc.set_buffer(self.target.b_ctx_tap, 0, 4); enc.set_buffer(self.b_lyr_cfg, 0, 5)
        enc.dispatch(((self.D + 31) // 32, 1, 1), (128, 1, 1))

        enc.set_pipeline(p["st_init_rms"])
        enc.set_buffer(self.b_act, 0, 0)
        enc.dispatch((self.B, 1, 1), (256, 1, 1))

        # 2. 5 parallel block-diffusion layers sharing target's KV cache (self.target.b_k_slid / b_v_slid)
        for l in range(self.n_layers):
            co = l * self._cfg_stride
            enc.set_pipeline(p["df_qkv"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch(((3072 + 31) // 32, 1, 1), (128, 1, 1))
            enc.set_pipeline(p["st_mqa_split_s"])
            enc.set_buffer(self.b_act, 0, 0); enc.set_buffer(self.target.b_k_slid, 0, 1); enc.set_buffer(self.target.b_v_slid, 0, 2); enc.set_buffer(self.b_mqa_p, 0, 3)
            enc.dispatch((mqa_grid, 1, 1), (mqa_thr, 1, 1))
            enc.set_pipeline(p["st_mqa_comb_s"])
            enc.set_buffer(self.b_mqa_p, 0, 0); enc.set_buffer(self.b_act, 0, 1)
            enc.dispatch((self.B, 1, 1), (256, 1, 1))
            enc.set_pipeline(p["df_oproj"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch((((self.D + nt_main - 1) // nt_main) * self._oproj_splits, 1, 1), (128, 1, 1))
            enc.set_pipeline(p["st_pa_norm"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.b_meta, 0, 1); enc.set_buffer(self.b_act, 0, 2); enc.set_buffer(self.b_lyr_cfg, co, 3)
            enc.dispatch((self.B, 1, 1), (256, 1, 1))
            enc.set_pipeline(p["df_gu"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch(((2 * self.ff_draft + nt_main - 1) // nt_main, 1, 1), (128, 1, 1))
            enc.set_pipeline(p["df_wd"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.weight_blob, 0, 1); enc.set_buffer(self.b_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3); enc.set_buffer(self.b_lyr_cfg, co, 4)
            enc.dispatch((((self.D + nt_main - 1) // nt_main) * self._wd_splits, 1, 1), (128, 1, 1))
            enc.set_pipeline(p["df_pffn_rms"])
            enc.set_buffer(self.weight_blob, 0, 0); enc.set_buffer(self.b_meta, 0, 1); enc.set_buffer(self.b_act, 0, 2); enc.set_buffer(self.b_lyr_cfg, co, 3)
            enc.dispatch((self.B, 1, 1), (256, 1, 1))

        # 3. Reuse target's TIED lm_head (full 262k or top-K shortlist, zero duplicate embedding weights!)
        if include_lm_head:
            enc.set_pipeline(self.target.pipes["mm_lm_head"])
            enc.set_buffer(self.target.weight_blob, 0, 0); enc.set_buffer(self.target.weight_blob, 0, 1)
            enc.set_buffer(self.b_draft_lm_meta, 0, 2); enc.set_buffer(self.b_act, 0, 3)
            enc.set_buffer(self.b_out_val, 0, 4); enc.set_buffer(self.b_out_id, 0, 5)
            enc.dispatch((self.target.G_lm, 1, 1), (128, 1, 1))

    def run_draft_only(self, *, include_lm_head: bool = True) -> float:
        enc = self._new_draft_encoder()
        self.encode_draft(enc, include_lm_head=include_lm_head)
        cb = enc.commit_async()
        gpu_ms, _ = _wait_cbs_gpu_ms([cb])
        return gpu_ms

    def run_concurrent_verify_and_draft(self, x_in: torch.Tensor | None = None, *, overlap_mode: str = "tail") -> float:
        """Execute ONE complete SpecDec cycle (Target Verify B tokens + DFlash-2 Draft B tokens) and return GPU span ms.

        overlap_mode:
          - "seq": single-queue sequential (Target body + lm_head -> DFlash-2 5L + tied lm_head)
          - "tail": dual-queue MTLSharedEvent handoff right after Target Layer 34 -> DFlash-2 runs
            CONCURRENTLY on Queue 1 while Target executes its 262k lm_head on Queue 0!
          - "full_concurrent": DFly-2 optimistic parallel lookahead (Queue 1 drafts next block
            concurrently with Target Verify on Queue 0, hiding draft compute behind Target body!).
        """
        if x_in is not None:
            self.target.set_input(x_in)
        if overlap_mode == "seq":
            enc = self.dev.new_command_encoder()
            self.target.encode_body(enc, tap_ctx=True)
            self.target.encode_lm_head(enc)
            self.encode_draft(enc, include_lm_head=True)
            cb = enc.commit_async()
            gpu_ms, _ = _wait_cbs_gpu_ms([cb])
            return gpu_ms

        if overlap_mode == "tail":
            self._ev_gen += 1
            ev_v = self._ev_gen
            enc_t1 = self.dev.new_command_encoder()
            self.target.encode_body(enc_t1, tap_ctx=True)
            enc_t1.encode_signal_event(self._ev, ev_v)
            cb_t1 = enc_t1.commit_async()

            enc_t2 = self.dev.new_command_encoder()
            self.target.encode_lm_head(enc_t2)
            cb_t2 = enc_t2.commit_async()

            enc_d = self._new_draft_encoder()
            enc_d.encode_wait_event(self._ev, ev_v)
            self.encode_draft(enc_d, include_lm_head=True)
            cb_d = enc_d.commit_async()

            gpu_ms, _ = _wait_cbs_gpu_ms([cb_t1, cb_t2, cb_d])
            return gpu_ms

        if overlap_mode == "full_concurrent":
            # Signal a CPU->GPU MTLSharedEvent gate after committing both queues so Queue 0 (target)
            # and Queue 1 (draft) start executing simultaneously on GPU with zero CPU encoding skew!
            self._ev_gen += 1
            ev_go = self._ev_gen
            enc_t = self.dev.new_command_encoder()
            enc_t.encode_wait_event(self._ev, ev_go)
            self.target.encode_body(enc_t, tap_ctx=True)
            self.target.encode_lm_head(enc_t)
            cb_t = enc_t.commit_async()

            enc_d = self._new_draft_encoder()
            enc_d.encode_wait_event(self._ev, ev_go)
            self.encode_draft(enc_d, include_lm_head=True)
            cb_d = enc_d.commit_async()

            _signal_shared_event_cpu(self.dev._rt, self._ev.handle, ev_go)
            gpu_ms, _ = _wait_cbs_gpu_ms([cb_t, cb_d])
            return gpu_ms

        raise ValueError(f"Unsupported overlap_mode={overlap_mode!r}")

    def close(self) -> None:
        if self._draft_queue:
            self.dev._rt.release(self._draft_queue)
            self._draft_queue = 0
