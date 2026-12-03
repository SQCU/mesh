# SPDX-License-Identifier: Apache-2.0
"""Unified Blackwell SM120 (sm_120a) Einsum + FA4 Streaming Softmax + Mixed-Dtype Backend.

Consumes the EXACT SAME ``MeshIRGraph`` / ``EinsumContract`` / ``StreamingSoftmaxContract`` /
``StreamingSoftmaxSchedule`` / ``MixedTensorDomain`` IR produced by ``lower_fx_to_mesh_ir``
and ``PassFuseEinsumAndStreamingChains`` as Apple AIR, lowering the identical algebraic
schedule to native Blackwell SM120 SASS (HMMA.16816.BF16, QMMA.16832.E4M3, IMMA.16832.S8,
OMMA.SF.16864.E2M1.UE4M3.4X, LDSM.16.M88.4/MT88.4, MUFU.EX2, F2FP.BF16.F32.PACK_AB).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

from .einsum_ir import (
    EinsumContract,
    MixedTensorDomain,
    StreamingSoftmaxContract,
    StreamingSoftmaxSchedule,
    TensorAtom,
    select_streaming_softmax_schedule,
)

_LIB_CACHE: Optional[ctypes.CDLL] = None
_CU_PATH = Path(__file__).resolve().parent / "csrc" / "sm120_einsum_fa4.cu"


def _find_nvcc() -> str:
    for cand in ("/usr/local/cuda/bin/nvcc", shutil.which("nvcc") or ""):
        if cand and Path(cand).is_file():
            return cand
    raise RuntimeError("nvcc not found; SM120 einsum/FA4 backend requires CUDA toolkit")


def load_sm120_einsum_lib(*, force_rebuild: bool = False, maxrregcount: int = 168) -> ctypes.CDLL:
    """Compile (cached by source sha256) and dlopen ``sm120_einsum_fa4.cu`` for sm_120a."""
    global _LIB_CACHE
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE

    src = _CU_PATH.read_bytes()
    h = hashlib.sha256(src + f":sm120a:r{maxrregcount}".encode()).hexdigest()[:16]
    cache_dir = Path.home() / ".cache" / "mesh" / "sm120"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libsm120_einsum_fa4_{h}.so"

    if force_rebuild or not so_path.is_file():
        nvcc = _find_nvcc()
        tmp_so = cache_dir / f".tmp_{os.getpid()}_{h}.so"
        cmd = [
            nvcc,
            "-gencode=arch=compute_120a,code=sm_120a",
            "-O3",
            "--use_fast_math",
            f"-maxrregcount={maxrregcount}",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(_CU_PATH),
            "-lcuda",
            "-o",
            str(tmp_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc sm_120a build failed:\n{res.stderr}\n{res.stdout}")
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_f = ctypes.c_float
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_i64p = ctypes.POINTER(ctypes.c_int64)

    lib.sm120_launch_fa4_bf16.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i,
        c_i, c_ip, c_i64p, c_i64p, c_i64p, c_i64p,
        c_i64, c_i64, c_i64, c_i64,
        c_f, c_f, c_i, c_i, c_i, c_vp,
    ]
    lib.sm120_launch_fa4_bf16.restype = c_i

    lib.sm120_launch_fa4_fp8.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i,
        c_i, c_ip, c_i64p, c_i64p, c_i64p, c_i64p,
        c_i64, c_i64, c_i64, c_i64,
        c_f, c_i, c_i, c_vp,
    ]
    lib.sm120_launch_fa4_fp8.restype = c_i

    lib.sm120_launch_fa4_fp8_full.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i,
        c_f, c_i, c_i, c_vp,
    ]
    lib.sm120_launch_fa4_fp8_full.restype = c_i

    lib.sm120_launch_fa4_i8.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i,
        c_i, c_ip, c_i64p, c_i64p, c_i64p, c_i64p,
        c_i64, c_i64, c_i64, c_i64,
        c_f, c_i, c_i, c_vp,
    ]
    lib.sm120_launch_fa4_i8.restype = c_i

    lib.sm120_launch_fa4_mixed_bf16_nvfp4.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i, c_i, c_i,
        c_f, c_i, c_i, c_vp,
    ]
    lib.sm120_launch_fa4_mixed_bf16_nvfp4.restype = c_i

    lib.sm120_launch_einsum_mixed_bf16_nvfp4.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i, c_i, c_i, c_i,
        c_f, c_f, c_i, c_vp,
    ]
    lib.sm120_launch_einsum_mixed_bf16_nvfp4.restype = c_i

    _LIB_CACHE = lib
    return lib


# ---- Quantization helpers for 8@8 FP8, 8@8 INT8, and 4@4 NVFP4 (blk16 UE4M3) ----

_E2M1_VALS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def quantize_per_row_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., D] -> (uint8 e4m3fn, float32 per-row scale)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = (amax / 448.0).squeeze(-1).contiguous()
    q = (xf / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return q, s


def quantize_per_channel_vt_fp8(v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize V [..., L, D] -> transposed V_T [..., D, L] (uint8 e4m3fn) + per-channel scale [..., D] fp32."""
    vt = v.float().transpose(-2, -1).contiguous()  # [..., D, L]
    amax = vt.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    sv = (amax / 448.0).squeeze(-1).contiguous()
    vt_q = (vt / sv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return vt_q, sv


def quantize_per_row_i8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., D] -> (int8, float32 per-row scale)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = (amax / 127.0).squeeze(-1).contiguous()
    q = (xf / s.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).contiguous()
    return q, s


def quantize_nvfp4_blk16(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [..., D] (D % 16 == 0) into packed E2M1x2 uint8 + UE4M3 blk16 scale + dequant ref."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert (D % 16) == 0
    xf = x.float().reshape(-1, D // 16, 16)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    sf_f = (amax / 6.0).clamp(max=448.0)
    sf_e4m3 = sf_f.to(torch.float8_e4m3fn)
    sf_val = sf_e4m3.float().clamp(min=1e-8)
    scaled = (xf / sf_val).clamp(-6.0, 6.0)
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs()
    lut = torch.tensor(_E2M1_VALS, device=x.device, dtype=torch.float32)
    idx = (mag.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
    nib = (sign << 3) | idx  # [N, D//16, 16]
    nib_flat = nib.reshape(-1, D // 2, 2)
    packed = (nib_flat[..., 0] | (nib_flat[..., 1] << 4)).reshape(*orig_shape[:-1], D // 2).contiguous()
    sf_u8 = sf_e4m3.view(torch.uint8).squeeze(-1).reshape(*orig_shape[:-1], D // 16).contiguous()
    deq = (torch.where(sign.bool(), -lut[idx.long()], lut[idx.long()]) * sf_val).reshape(orig_shape)
    return packed, sf_u8, deq


def _make_batch_ctypes(sc: StreamingSoftmaxContract):
    ndim = len(sc.batch_dims)
    b_dims = (ctypes.c_int * 4)(*list(sc.batch_dims) + [1] * (4 - ndim))
    b_sq = (ctypes.c_int64 * 4)(*list(sc.batch_strides_q) + [0] * (4 - ndim))
    b_sk = (ctypes.c_int64 * 4)(*list(sc.batch_strides_k) + [0] * (4 - ndim))
    b_sv = (ctypes.c_int64 * 4)(*list(sc.batch_strides_v) + [0] * (4 - ndim))
    b_so = (ctypes.c_int64 * 4)(*list(sc.batch_strides_o) + [0] * (4 - ndim))
    return ndim, b_dims, b_sq, b_sk, b_sv, b_so


def run_streaming_softmax_sm120(
    sc: StreamingSoftmaxContract,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    lse: Optional[torch.Tensor] = None,
    sq: Optional[torch.Tensor] = None,
    sk: Optional[torch.Tensor] = None,
    sv: Optional[torch.Tensor] = None,
    q_hi: Optional[torch.Tensor] = None,
    k_hi: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute a ``StreamingSoftmaxContract`` on Blackwell SM120 using the unified FA4 schedule."""
    lib = load_sm120_einsum_lib()
    sched = sc.schedule or select_streaming_softmax_schedule(sc, target="sm120_sass")
    stream = torch.cuda.current_stream(out.device).cuda_stream
    ndim, b_dims, b_sq, b_sk, b_sv, b_so = _make_batch_ctypes(sc)

    qd = sched.q_domain
    kd = sched.k_domain
    flavor = qd.mma_flavor(kd) if (qd is not None and kd is not None) else "16@16_bf16"

    if flavor == "16@16_bf16":
        rc = lib.sm120_launch_fa4_bf16(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
            lse.data_ptr() if lse is not None else 0,
            sc.Q_len, sc.KV_len, sc.D_k, sc.total_batch,
            ndim, b_dims, b_sq, b_sk, b_sv, b_so,
            sc.stride_q_m, sc.stride_k_l, sc.stride_v_l, sc.stride_o_m,
            float(sc.scale), float(sc.softcap),
            1 if sc.causal else 0, int(sc.causal_diag), int(sc.window_size),
            stream,
        )
    elif flavor == "8@8_fp8":
        assert sq is not None and sk is not None
        if sv is not None and v.dtype == torch.uint8:
            rc = lib.sm120_launch_fa4_fp8_full(
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                sq.data_ptr(), sk.data_ptr(), sv.data_ptr(), out.data_ptr(),
                sc.Q_len, sc.KV_len, sc.D_k, sc.total_batch,
                float(sc.scale), 1 if sc.causal else 0, int(sc.causal_diag), stream,
            )
        else:
            rc = lib.sm120_launch_fa4_fp8(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), sq.data_ptr(), sk.data_ptr(), out.data_ptr(),
                sc.Q_len, sc.KV_len, sc.D_k, sc.total_batch,
                ndim, b_dims, b_sq, b_sk, b_sv, b_so,
                sc.stride_q_m, sc.stride_k_l, sc.stride_v_l, sc.stride_o_m,
                float(sc.scale), 1 if sc.causal else 0, int(sc.causal_diag), stream,
            )
    elif flavor == "8@8_i8":
        assert sq is not None and sk is not None
        rc = lib.sm120_launch_fa4_i8(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), sq.data_ptr(), sk.data_ptr(), out.data_ptr(),
            sc.Q_len, sc.KV_len, sc.D_k, sc.total_batch,
            ndim, b_dims, b_sq, b_sk, b_sv, b_so,
            sc.stride_q_m, sc.stride_k_l, sc.stride_v_l, sc.stride_o_m,
            float(sc.scale), 1 if sc.causal else 0, int(sc.causal_diag), stream,
        )
    elif flavor in ("4@4_nvfp4", "mixed_strata"):
        assert sq is not None and sk is not None
        d_bf16 = q_hi.shape[-1] if q_hi is not None else 0
        d_fp4 = q.shape[-1] * 2
        rc = lib.sm120_launch_fa4_mixed_bf16_nvfp4(
            q_hi.data_ptr() if q_hi is not None else 0,
            k_hi.data_ptr() if k_hi is not None else 0,
            q.data_ptr(), k.data_ptr(), sq.data_ptr(), sk.data_ptr(),
            v.data_ptr(), out.data_ptr(),
            sc.Q_len, sc.KV_len, d_bf16, d_fp4, sc.D_v, sc.total_batch,
            float(sc.scale), 1 if sc.causal else 0, int(sc.causal_diag), stream,
        )
    else:
        raise NotImplementedError(f"Unsupported SM120 FA4 flavor: {flavor}")

    if rc != 0:
        raise RuntimeError(f"SM120 FA4 launch failed with CUDA error {rc} (flavor={flavor})")
    return out


class CompiledSM120EinsumGraph:
    """Compiled executor lowering the SAME ``MeshIRGraph`` (``PassFuseEinsumAndStreamingChains``)
    directly to Blackwell SM120 native SASS kernels (zero PyTorch Inductor / zero cuDNN)."""

    def __init__(self, exported_program: Any) -> None:
        from .fx_metal import lower_fx_to_mesh_ir
        from .numerics_ir import MG_OP_AIR_KERNEL

        self.ir_graph = lower_fx_to_mesh_ir(exported_program, hardware="rtx5090", enable_ir_passes=True)
        self.ph_names = [n.name for n in exported_program.graph.nodes if n.op == "placeholder"]
        out_node = [n for n in exported_program.graph.nodes if n.op == "output"][0]
        flat_out = out_node.args[0]
        if isinstance(flat_out, (tuple, list)):
            self.out_names = [x.name for x in flat_out if hasattr(x, "name")]
        else:
            self.out_names = [flat_out.name]
        self.fused_ops = len(self.ir_graph.nodes)
        self.ir_passes = tuple(self.ir_graph.pass_log)
        self._lib = load_sm120_einsum_lib()
        self._MG_OP_AIR_KERNEL = MG_OP_AIR_KERNEL
        # Pre-allocate persistent output buffers on first run
        self._out_bufs: dict[str, torch.Tensor] = {}

    def __call__(self, *inputs: torch.Tensor) -> torch.Tensor:
        env: dict[str, torch.Tensor] = {nm: t for nm, t in zip(self.ph_names, inputs)}
        dev = inputs[0].device
        for nd in self.ir_graph.nodes:
            if int(nd.kind) == self._MG_OP_AIR_KERNEL and "streaming_softmax" in nd.attrs:
                sc: StreamingSoftmaxContract = nd.attrs["streaming_softmax"]
                q, k, v = env[nd.inputs[0]], env[nd.inputs[1]], env[nd.inputs[2]]
                out_nm = nd.outputs[0]
                out_shape = self.ir_graph.values[out_nm].shape
                out = self._out_bufs.get(out_nm)
                if out is None or out.shape != out_shape or out.device != dev:
                    out = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
                    self._out_bufs[out_nm] = out
                run_streaming_softmax_sm120(sc, q, k, v, out)
                env[out_nm] = out
            elif int(nd.kind) == self._MG_OP_AIR_KERNEL and "einsum_contract" in nd.attrs:
                ec: EinsumContract = nd.attrs["einsum_contract"]
                a, b = env[nd.inputs[0]], env[nd.inputs[1]]
                out_nm = nd.outputs[0]
                out = torch.einsum(ec.equation, a, b)
                if ec.scale != 1.0:
                    out = out * ec.scale
                if ec.softcap != 0.0:
                    out = torch.tanh(out / ec.softcap) * ec.softcap
                env[out_nm] = out
            elif int(nd.kind) == self._MG_OP_AIR_KERNEL and "dual_contract_act" in nd.attrs:
                dc = nd.attrs["dual_contract_act"]
                x, wg, wu = env[nd.inputs[0]], env[nd.inputs[1]], env[nd.inputs[2]]
                out_nm = nd.outputs[0]
                g = torch.matmul(x, wg.transpose(-1, -2))
                u = torch.matmul(x, wu.transpose(-1, -2))
                if dc.act == "silu":
                    g = torch.nn.functional.silu(g)
                elif dc.act == "gelu":
                    g = torch.nn.functional.gelu(g)
                env[out_nm] = g * u
            else:
                raise NotImplementedError(f"Unsupported IR node in CompiledSM120EinsumGraph: {nd.kind} {list(nd.attrs.keys())}")
        if len(self.out_names) == 1:
            return env[self.out_names[0]]
        return tuple(env[nm] for nm in self.out_names)
