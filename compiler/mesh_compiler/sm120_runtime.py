# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA Driver API (libcuda.so.1) loader & CUDA-graph-capturable PyTorch custom ops for SM120 SASS.

Loads pure-Python emitted SM120 ELF64 cubins via ``cuModuleLoadData`` and launches
them directly on ``torch.cuda.current_stream().cuda_stream`` via ``cuLaunchKernel``.
Modules are cached per ``(cubin_sha256, kernel_name, device_index, cu_context)``
under a thread lock, preloaded before CUDA graph capture, and validated for exact
shape, device, alignment, view-flag, and P2P stream-event synchronization contracts.
"""

from __future__ import annotations

import ctypes
import math
import struct
import threading
from dataclasses import dataclass
from typing import Any

import torch

from .sm120_assembler import AssembledCubin
from .sm120_block_split_sass import (
    BLOCK_SPLIT_SASS_MAX_K,
    BLOCK_SPLIT_THREADS_PER_CTA,
    BLOCK_SPLIT_WARPS_PER_CTA,
    block_split_smem_row_bytes,
    build_block_split_gemv_bf16_cubin,
)
from .sm120_glue_sass import (
    GLUE_MAX_H,
    GLUE_THREADS_PER_CTA,
    build_dual_p2p_ar_norm_post_ffn_bf16_cubin,
    build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin,
    build_post_ffn_fused_chain_bf16_cubin,
    build_stage_dual_p2p_slot_bf16_cubin,
    build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin,
    build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin,
    dual_p2p_smem_bytes,
    post_ffn_chain_smem_bytes,
)
from .sm120_kernels import (
    build_fused_add_rmsnorm_bf16_cubin,
    build_skinny_gemv_bf16_cubin,
    build_skinny_gemv_bf16_m1_coop_cubin,
    build_tp2_p2p_ar_rmsnorm_bf16_cubin,
)
from .sm120_moe_sass import (
    MOE_SASS_MAX_DIM,
    MOE_SASS_THREADS_PER_CTA,
    MOE_SASS_WARPS_PER_CTA,
    build_moe_nvfp4_fc1_geglu_cubin,
    build_moe_nvfp4_fc2_reduce_cubin,
    moe_sass_smem_bytes,
)

_LIBCUDA: ctypes.CDLL | None = None
_LIBCUDART: ctypes.CDLL | None = None
_P2P_LOCK = threading.Lock()
_P2P_ACCESS_CACHE: dict[tuple[int, int], bool] = {}

_CUDA_SUCCESS = 0
_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704


def _get_libcuda() -> ctypes.CDLL:
    global _LIBCUDA
    if _LIBCUDA is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cuCtxGetCurrent.restype = ctypes.c_int
        lib.cuModuleLoadData.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        lib.cuModuleUnload.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,  # f
            ctypes.c_uint,  # gridDimX
            ctypes.c_uint,  # gridDimY
            ctypes.c_uint,  # gridDimZ
            ctypes.c_uint,  # blockDimX
            ctypes.c_uint,  # blockDimY
            ctypes.c_uint,  # blockDimZ
            ctypes.c_uint,  # sharedMemBytes
            ctypes.c_void_p,  # hStream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.POINTER(ctypes.c_void_p),  # extra
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int
        lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuGetErrorName.restype = ctypes.c_int
        _LIBCUDA = lib
    return _LIBCUDA


def _get_libcudart() -> ctypes.CDLL | None:
    global _LIBCUDART
    if _LIBCUDART is None:
        for cand in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
            try:
                lib = ctypes.CDLL(cand)
                lib.cudaDeviceCanAccessPeer.argtypes = [
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.cudaDeviceCanAccessPeer.restype = ctypes.c_int
                lib.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
                lib.cudaDeviceEnablePeerAccess.restype = ctypes.c_int
                lib.cudaGetLastError.argtypes = []
                lib.cudaGetLastError.restype = ctypes.c_int
                _LIBCUDART = lib
                break
            except OSError:
                continue
    return _LIBCUDART


def _check_cu(rc: int, op: str) -> None:
    if rc == 0:
        return
    lib = _get_libcuda()
    name = ctypes.c_char_p()
    lib.cuGetErrorName(rc, ctypes.byref(name))
    err_str = name.value.decode() if name.value else f"code={rc}"
    raise RuntimeError(f"CUDA Driver API {op} failed: {err_str} ({rc})")


def _current_ctx_id() -> int:
    lib = _get_libcuda()
    ctx = ctypes.c_void_p()
    _check_cu(lib.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
    return int(ctx.value or 0)


def is_sm120_cuda_device(device: torch.device | int | None = None) -> bool:
    """Return True iff the device is an exact SM120 (compute capability 12.0) CUDA GPU."""
    if not torch.cuda.is_available():
        return False
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        dev_idx = (
            torch.cuda.current_device() if device.index is None else int(device.index)
        )
    elif device is None:
        dev_idx = torch.cuda.current_device()
    else:
        dev_idx = int(device)
    major, minor = torch.cuda.get_device_capability(dev_idx)
    return (major, minor) == (12, 0)


def _enable_directed_peer(src_dev: int, dst_dev: int) -> bool:
    lib = _get_libcudart()
    if lib is None:
        return False
    can = ctypes.c_int(0)
    if lib.cudaDeviceCanAccessPeer(ctypes.byref(can), src_dev, dst_dev) != _CUDA_SUCCESS:
        return False
    if not can.value:
        return False
    with torch.cuda.device(src_dev):
        rc = lib.cudaDeviceEnablePeerAccess(dst_dev, 0)
        if rc == _CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
            lib.cudaGetLastError()
            return True
        return rc == _CUDA_SUCCESS


def enable_p2p_peer_access(
    src_dev: int, dst_dev: int, *, bidirectional: bool = True
) -> bool:
    """Verify, enable, and cache CUDA P2P access between two GPUs (call before capture)."""
    if src_dev == dst_dev:
        return True
    if not torch.cuda.is_available() or torch.cuda.device_count() <= max(src_dev, dst_dev):
        return False
    key = (int(src_dev), int(dst_dev))
    rev_key = (int(dst_dev), int(src_dev))
    with _P2P_LOCK:
        if key in _P2P_ACCESS_CACHE and (not bidirectional or rev_key in _P2P_ACCESS_CACHE):
            ok = _P2P_ACCESS_CACHE[key]
            return ok and (_P2P_ACCESS_CACHE[rev_key] if bidirectional else True)
        if torch.cuda.is_current_stream_capturing():
            # Never call cudaDeviceEnablePeerAccess during CUDA graph capture.
            return False
        ok_fwd = _enable_directed_peer(src_dev, dst_dev)
        _P2P_ACCESS_CACHE[key] = ok_fwd
        if bidirectional:
            ok_rev = _enable_directed_peer(dst_dev, src_dev)
            _P2P_ACCESS_CACHE[rev_key] = ok_rev
            return ok_fwd and ok_rev
        return ok_fwd


@dataclass(frozen=True)
class LoadedKernel:
    """Pinned CUDA Driver API module + function handle kept alive for CUDA graph replay."""

    assembled: AssembledCubin
    module_handle: int
    func_handle: int
    cubin_ref: bytes


class Sm120KernelCache:
    """Thread-safe per-(cubin_sha256, name, device_index, cu_context) cache of loaded SM120 cubins."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str, int, int], LoadedKernel] = {}

    def get_or_load(self, assembled: AssembledCubin, device_index: int) -> LoadedKernel:
        with torch.cuda.device(device_index):
            if not torch.cuda.is_initialized():
                torch.cuda.init()
            ctx_id = _current_ctx_id()
            if ctx_id == 0:
                _ = torch.empty(1, device=f"cuda:{device_index}")
                ctx_id = _current_ctx_id()
            key = (assembled.cubin_sha256, assembled.name, device_index, ctx_id)
            loaded = self._cache.get(key)
            if loaded is not None:
                return loaded
            with self._lock:
                loaded = self._cache.get(key)
                if loaded is not None:
                    return loaded
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        f"SM120 SASS kernel {assembled.name!r} was not preloaded before "
                        "CUDA graph capture; call preload_sm120_kernels() before capture."
                    )
                lib = _get_libcuda()
                mod = ctypes.c_void_p()
                buf = ctypes.create_string_buffer(assembled.cubin)
                _check_cu(
                    lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)),
                    f"cuModuleLoadData({assembled.name})",
                )
                fn = ctypes.c_void_p()
                try:
                    _check_cu(
                        lib.cuModuleGetFunction(
                            ctypes.byref(fn), mod, assembled.name.encode("ascii")
                        ),
                        f"cuModuleGetFunction({assembled.name})",
                    )
                except Exception:
                    lib.cuModuleUnload(mod)
                    raise
                loaded = LoadedKernel(
                    assembled=assembled,
                    module_handle=int(mod.value or 0),
                    func_handle=int(fn.value or 0),
                    cubin_ref=assembled.cubin,
                )
                self._cache[key] = loaded
                return loaded

    def launch(
        self,
        assembled: AssembledCubin,
        device_index: int,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        param_values: dict[str, Any],
        stream_ptr: int | None = None,
        smem_bytes: int = 0,
    ) -> None:
        if any(g <= 0 for g in grid) or any(b <= 0 for b in block):
            raise ValueError(f"Grid {grid} and block {block} dimensions must be positive")
        if assembled.required_block_dim is not None and block != assembled.required_block_dim:
            raise ValueError(
                f"Kernel {assembled.name!r} requires block={assembled.required_block_dim}, got {block}"
            )
        # Keep the target device context current across lookup, stream query, AND launch!
        with torch.cuda.device(device_index):
            loaded = self.get_or_load(assembled, device_index)
            layout = loaded.assembled.param_layout
            c_vals: list[Any] = []
            for p in layout.params:
                val = param_values[p.name]
                if p.kind == "u64":
                    iv = int(val)
                    if not (0 <= iv <= 0xFFFFFFFFFFFFFFFF):
                        raise OverflowError(f"u64 param {p.name!r} out of range: {iv}")
                    c_vals.append(ctypes.c_uint64(iv))
                elif p.kind == "u32":
                    iv = int(val)
                    if not (0 <= iv <= 0xFFFFFFFF):
                        raise OverflowError(f"u32 param {p.name!r} out of range: {iv}")
                    c_vals.append(ctypes.c_uint32(iv))
                elif p.kind == "f32":
                    c_vals.append(ctypes.c_float(float(val)))
                else:
                    raise ValueError(f"Unsupported param kind {p.kind!r}")
            arg_ptrs = (ctypes.c_void_p * len(c_vals))(*(ctypes.addressof(v) for v in c_vals))
            if stream_ptr is None:
                stream_ptr = int(torch.cuda.current_stream(device_index).cuda_stream)
            lib = _get_libcuda()
            _check_cu(
                lib.cuLaunchKernel(
                    ctypes.c_void_p(loaded.func_handle),
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    int(smem_bytes),
                    ctypes.c_void_p(stream_ptr),
                    arg_ptrs,
                    None,
                ),
                f"cuLaunchKernel({loaded.assembled.name})",
            )


_KERNEL_CACHE = Sm120KernelCache()


def preload_sm120_kernels(device: torch.device | int | None = None) -> None:
    """Preload all SM120 literal-SASS kernels into the CUDA context before capture."""
    if not is_sm120_cuda_device(device):
        return
    if isinstance(device, torch.device):
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    elif device is None:
        dev_idx = torch.cuda.current_device()
    else:
        dev_idx = int(device)
    _KERNEL_CACHE.get_or_load(build_fused_add_rmsnorm_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_tp2_p2p_ar_rmsnorm_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_dual_p2p_ar_norm_post_ffn_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_stage_dual_p2p_slot_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_skinny_gemv_bf16_m1_coop_cubin(), dev_idx)
    for m_unroll in (1, 2, 3, 4):
        _KERNEL_CACHE.get_or_load(build_skinny_gemv_bf16_cubin(m_unroll), dev_idx)
        _KERNEL_CACHE.get_or_load(build_block_split_gemv_bf16_cubin(m_unroll), dev_idx)
    _KERNEL_CACHE.get_or_load(build_moe_nvfp4_fc1_geglu_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_moe_nvfp4_fc2_reduce_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_post_ffn_fused_chain_bf16_cubin(), dev_idx)


def _is_raw_bf16_launchable(
    t: torch.Tensor, *, expected_device: torch.device, align_bytes: int = 16
) -> bool:
    """Verify device equality, BF16 dtype, contiguous storage, alignment, and no lazy view bits."""
    return (
        t.is_cuda
        and t.device == expected_device
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and not t.is_neg()
        and not t.is_conj()
        and (t.data_ptr() % align_bytes) == 0
    )


def _ref_fused_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    res_f = x.float() + residual.float()
    res_out = res_f.to(x.dtype).contiguous()
    inv_rms = torch.rsqrt(res_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = (res_out.float() * inv_rms * weight.float()).to(x.dtype).contiguous()
    return y, res_out


def _ref_tp2_p2p_ar_rmsnorm(
    local_x: torch.Tensor,
    peer_x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    peer_local = peer_x.to(local_x.device) if peer_x.device != local_x.device else peer_x
    res_f = (local_x.float() + peer_local.float()) + residual.float()
    res_out = res_f.to(local_x.dtype).contiguous()
    inv_rms = torch.rsqrt(res_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = (res_out.float() * inv_rms * weight.float()).to(local_x.dtype).contiguous()
    return y, res_out


# ---- CUDA-Graph-Capturable PyTorch Custom Ops (vllm_sasser::*) ----


@torch.library.custom_op("vllm_sasser::fused_add_rmsnorm_bf16", mutates_args=())
def fused_add_rmsnorm_bf16(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got shape {tuple(x.shape)}")
    orig_shape = x.shape
    h = int(orig_shape[-1])
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    if m == 0 or h == 0:
        out_shape = torch.broadcast_shapes(x.shape, residual.shape)
        return (
            torch.empty(out_shape, dtype=x.dtype, device=x.device),
            torch.empty(out_shape, dtype=x.dtype, device=x.device),
        )

    if (
        x.shape == residual.shape
        and weight.ndim == 1
        and int(weight.shape[0]) == h
        and is_sm120_cuda_device(x.device)
        and (h % 8) == 0
        and _is_raw_bf16_launchable(x, expected_device=x.device)
        and _is_raw_bf16_launchable(residual, expected_device=x.device)
        and _is_raw_bf16_launchable(weight, expected_device=x.device)
    ):
        x2 = x.reshape(m, h)
        r2 = residual.reshape(m, h)
        out_y = torch.empty((m, h), dtype=torch.bfloat16, device=x.device)
        out_res = torch.empty((m, h), dtype=torch.bfloat16, device=x.device)
        _KERNEL_CACHE.launch(
            build_fused_add_rmsnorm_bf16_cubin(),
            x.device.index,
            grid=(m, 1, 1),
            block=(128, 1, 1),
            param_values={
                "p_x": x2.data_ptr(),
                "p_res": r2.data_ptr(),
                "p_w": weight.data_ptr(),
                "p_out_y": out_y.data_ptr(),
                "p_out_res": out_res.data_ptr(),
                "h_vecs": h // 8,
                "row_stride_bytes": h * 2,
                "inv_h": 1.0 / float(h),
                "eps": float(eps),
            },
        )
        return out_y.reshape(orig_shape), out_res.reshape(orig_shape)

    return _ref_fused_add_rmsnorm(x, residual, weight, eps)


@fused_add_rmsnorm_bf16.register_fake
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = torch.broadcast_shapes(x.shape, residual.shape)
    return (
        torch.empty(out_shape, dtype=x.dtype, device=x.device),
        torch.empty(out_shape, dtype=x.dtype, device=x.device),
    )


@torch.library.custom_op("vllm_sasser::skinny_gemv_bf16", mutates_args=())
def skinny_gemv_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    if x.ndim < 1 or weight.ndim != 2:
        raise ValueError(
            f"Expected x.ndim>=1 and weight.ndim==2, got {tuple(x.shape)} and {tuple(weight.shape)}"
        )
    orig_shape = x.shape
    k = int(orig_shape[-1])
    n = int(weight.shape[0])
    if int(weight.shape[1]) != k:
        raise ValueError(f"Inner dim mismatch: x.shape[-1]={k} != weight.shape[1]={weight.shape[1]}")
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    out_shape = (*orig_shape[:-1], n)
    if m == 0 or n == 0:
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)
    if k == 0:
        return torch.zeros(out_shape, dtype=x.dtype, device=x.device)

    if (
        1 <= m <= 4
        and not (m == 4 and (128 < n < 512 or n > 4096))
        and is_sm120_cuda_device(x.device)
        and (k % 8) == 0
        and _is_raw_bf16_launchable(x, expected_device=x.device)
        and _is_raw_bf16_launchable(weight, expected_device=x.device)
    ):
        x2 = x.reshape(m, k)
        out_y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if m == 1 and n <= 512 and k >= 512:
            _KERNEL_CACHE.launch(
                build_skinny_gemv_bf16_m1_coop_cubin(),
                x.device.index,
                grid=(n, 1, 1),
                block=(128, 1, 1),
                param_values={
                    "p_x": x2.data_ptr(),
                    "p_w": weight.data_ptr(),
                    "p_y": out_y.data_ptr(),
                    "k_vecs": k // 8,
                    "k_bytes": k * 2,
                },
            )
            return out_y.reshape(out_shape)
        grid_x = (n + 3) // 4
        _KERNEL_CACHE.launch(
            build_skinny_gemv_bf16_cubin(m),
            x.device.index,
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            param_values={
                "p_x": x2.data_ptr(),
                "p_w": weight.data_ptr(),
                "p_y": out_y.data_ptr(),
                "n_out": n,
                "k_vecs": k // 8,
                "k_bytes": k * 2,
            },
        )
        return out_y.reshape(out_shape)

    if x.is_cuda and x.dtype == weight.dtype == torch.bfloat16:
        return torch.nn.functional.linear(x.reshape(m, k), weight).reshape(out_shape)

    return (
        torch.nn.functional.linear(x.reshape(m, k).float(), weight.float())
        .to(x.dtype)
        .contiguous()
        .reshape(out_shape)
    )


@skinny_gemv_bf16.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)


@torch.library.custom_op("vllm_sasser::tp2_p2p_ar_rmsnorm_bf16", mutates_args=())
def tp2_p2p_ar_rmsnorm_bf16(
    local_x: torch.Tensor,
    peer_x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if local_x.ndim < 1:
        raise ValueError(f"Expected local_x.ndim >= 1, got shape {tuple(local_x.shape)}")
    orig_shape = local_x.shape
    h = int(orig_shape[-1])
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    if m == 0 or h == 0:
        out_shape = torch.broadcast_shapes(local_x.shape, peer_x.shape, residual.shape)
        return (
            torch.empty(out_shape, dtype=local_x.dtype, device=local_x.device),
            torch.empty(out_shape, dtype=local_x.dtype, device=local_x.device),
        )

    same_device = local_x.device == peer_x.device
    can_p2p = same_device or (
        local_x.is_cuda
        and peer_x.is_cuda
        and enable_p2p_peer_access(local_x.device.index, peer_x.device.index, bidirectional=False)
    )
    if (
        can_p2p
        and local_x.shape == peer_x.shape == residual.shape
        and weight.ndim == 1
        and int(weight.shape[0]) == h
        and is_sm120_cuda_device(local_x.device)
        and (h % 8) == 0
        and _is_raw_bf16_launchable(local_x, expected_device=local_x.device)
        and _is_raw_bf16_launchable(peer_x, expected_device=peer_x.device)
        and _is_raw_bf16_launchable(residual, expected_device=local_x.device)
        and _is_raw_bf16_launchable(weight, expected_device=local_x.device)
    ):
        lx2 = local_x.reshape(m, h)
        px2 = peer_x.reshape(m, h)
        r2 = residual.reshape(m, h)
        out_y = torch.empty((m, h), dtype=torch.bfloat16, device=local_x.device)
        out_res = torch.empty((m, h), dtype=torch.bfloat16, device=local_x.device)
        dev_idx = local_x.device.index
        local_stream = torch.cuda.current_stream(dev_idx)

        # Explicit cross-GPU producer-ready & consumer-done event synchronization:
        # 1) Order remote producer writes on peer_stream BEFORE local P2P LDG.E.128.STRONG.SYS.
        # 2) Retain peer_x storage lifetime until local_stream finishes reading.
        # 3) Order subsequent peer_stream overwrites/reuse AFTER consumer completion.
        peer_stream = None
        if not same_device:
            peer_stream = torch.cuda.current_stream(peer_x.device.index)
            ready_evt = torch.cuda.Event()
            ready_evt.record(peer_stream)
            local_stream.wait_event(ready_evt)

        _KERNEL_CACHE.launch(
            build_tp2_p2p_ar_rmsnorm_bf16_cubin(),
            dev_idx,
            grid=(m, 1, 1),
            block=(128, 1, 1),
            param_values={
                "p_local_x": lx2.data_ptr(),
                "p_peer_x": px2.data_ptr(),
                "p_res": r2.data_ptr(),
                "p_w": weight.data_ptr(),
                "p_out_y": out_y.data_ptr(),
                "p_out_res": out_res.data_ptr(),
                "h_vecs": h // 8,
                "row_stride_bytes": h * 2,
                "inv_h": 1.0 / float(h),
                "eps": float(eps),
            },
            stream_ptr=int(local_stream.cuda_stream),
        )

        if peer_stream is not None:
            peer_x.record_stream(local_stream)
            done_evt = torch.cuda.Event()
            done_evt.record(local_stream)
            peer_stream.wait_event(done_evt)

        return out_y.reshape(orig_shape), out_res.reshape(orig_shape)

    return _ref_tp2_p2p_ar_rmsnorm(local_x, peer_x, residual, weight, eps)


@tp2_p2p_ar_rmsnorm_bf16.register_fake
def _(
    local_x: torch.Tensor,
    peer_x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = torch.broadcast_shapes(local_x.shape, peer_x.shape, residual.shape)
    return (
        torch.empty(out_shape, dtype=local_x.dtype, device=local_x.device),
        torch.empty(out_shape, dtype=local_x.dtype, device=local_x.device),
    )


@torch.library.custom_op("vllm_sasser::p2p_peer_reduce", mutates_args=())
def p2p_peer_reduce(local_x: torch.Tensor, peer_x: torch.Tensor) -> torch.Tensor:
    """Explicit 2-buffer TP=2 peer sum op (source contract for TP2 P2P AR+RMSNorm fusion)."""
    peer_local = peer_x.to(local_x.device) if peer_x.device != local_x.device else peer_x
    return (local_x.float() + peer_local.float()).to(local_x.dtype).contiguous()


@p2p_peer_reduce.register_fake
def _(local_x: torch.Tensor, peer_x: torch.Tensor) -> torch.Tensor:
    out_shape = torch.broadcast_shapes(local_x.shape, peer_x.shape)
    return torch.empty(out_shape, dtype=local_x.dtype, device=local_x.device)


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


@torch.library.custom_op("vllm_sasser::block_split_gemv_bf16", mutates_args=())
def block_split_gemv_bf16(
    x: torch.Tensor,
    perm: torch.Tensor,
    w_fp4: torch.Tensor,
    w_fp4_sf: torch.Tensor,
    w_fp4_inv_gscale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_scale: torch.Tensor,
    w_mid_codec_data: torch.Tensor,
    w_mid_codec_scale: torch.Tensor,
    w_hp: torch.Tensor,
    bias: torch.Tensor,
    k_fp4: int,
    k_fp8: int,
    k_hp: int,
    mid_codec_id: int,
    out_features: int,
) -> torch.Tensor:
    """Single-launch SM120 literal-SASS BlockSplit GEMV (M=1..4) with CUTLASS fallback."""
    orig_shape = x.shape[:-1]
    k_total = int(x.shape[-1])
    x2d = x.reshape(-1, k_total)
    m = int(x2d.shape[0])
    dev = x2d.device
    fp4_ok = (
        k_fp4 == 0
        or (
            w_fp4.is_cuda
            and w_fp4.device == dev
            and w_fp4.dtype == torch.uint8
            and w_fp4.is_contiguous()
            and tuple(w_fp4.shape) == (out_features, k_fp4 // 2)
            and (w_fp4.data_ptr() % 4) == 0
            and w_fp4_sf.is_cuda
            and w_fp4_sf.device == dev
            and w_fp4_sf.is_contiguous()
            and w_fp4_sf.element_size() == 1
            and (w_fp4_sf.data_ptr() % 4) == 0
            and w_fp4_sf.numel()
            >= ((out_features + 127) // 128) * (k_fp4 // 64) * 512
            and w_fp4_inv_gscale.is_cuda
            and w_fp4_inv_gscale.device == dev
            and w_fp4_inv_gscale.dtype == torch.float32
            and w_fp4_inv_gscale.is_contiguous()
            and (w_fp4_inv_gscale.data_ptr() % 8) == 0
            and w_fp4_inv_gscale.numel() >= 2
        )
    )
    fp8_ok = (
        k_fp8 == 0
        or (
            w_fp8.is_cuda
            and w_fp8.device == dev
            and w_fp8.dtype == torch.float8_e4m3fn
            and w_fp8.is_contiguous()
            and tuple(w_fp8.shape) == (out_features, k_fp8)
            and (w_fp8.data_ptr() % 4) == 0
            and w_fp8_scale.is_cuda
            and w_fp8_scale.device == dev
            and w_fp8_scale.dtype == torch.float32
            and w_fp8_scale.is_contiguous()
            and (w_fp8_scale.data_ptr() % 4) == 0
            and w_fp8_scale.numel() == out_features
        )
    )
    hp_ok = (
        k_hp == 0
        or (
            _is_raw_bf16_launchable(w_hp, expected_device=dev, align_bytes=16)
            and tuple(w_hp.shape) == (out_features, k_hp)
        )
    )
    bias_ok = (
        bias.numel() == 0
        or (
            _is_raw_bf16_launchable(bias, expected_device=dev, align_bytes=2)
            and bias.numel() == out_features
        )
    )
    perm_ok = (
        perm.is_cuda
        and perm.device == dev
        and perm.dtype == torch.int32
        and perm.is_contiguous()
        and (perm.data_ptr() % 8) == 0
        and perm.numel() == k_total
    )
    if (
        1 <= m <= 4
        and mid_codec_id == -1
        and k_total <= BLOCK_SPLIT_SASS_MAX_K
        and (k_fp4 % 64) == 0
        and (k_fp8 % 16) == 0
        and (k_hp % 8) == 0
        and (k_fp4 + k_fp8 + k_hp) == k_total
        and is_sm120_cuda_device(dev)
        and _is_raw_bf16_launchable(x2d, expected_device=dev, align_bytes=2)
        and perm_ok
        and fp4_ok
        and fp8_ok
        and hp_ok
        and bias_ok
    ):
        y = torch.empty((m, out_features), dtype=torch.bfloat16, device=x2d.device)
        grid_x = (out_features + BLOCK_SPLIT_WARPS_PER_CTA - 1) // BLOCK_SPLIT_WARPS_PER_CTA
        dyn_smem = m * block_split_smem_row_bytes(k_total)
        _KERNEL_CACHE.launch(
            build_block_split_gemv_bf16_cubin(m),
            x2d.device.index,
            grid=(grid_x, 1, 1),
            block=(BLOCK_SPLIT_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_x": x2d.data_ptr(),
                "p_perm": perm.data_ptr(),
                "p_w_fp4": w_fp4.data_ptr() if w_fp4.numel() > 0 else 0,
                "p_w_fp4_sf": w_fp4_sf.data_ptr() if w_fp4_sf.numel() > 0 else 0,
                "p_w_fp4_inv_gscale": (
                    w_fp4_inv_gscale.data_ptr() if w_fp4_inv_gscale.numel() > 0 else 0
                ),
                "p_w_fp8": w_fp8.data_ptr() if w_fp8.numel() > 0 else 0,
                "p_w_fp8_scale": w_fp8_scale.data_ptr() if w_fp8_scale.numel() > 0 else 0,
                "p_w_hp": w_hp.data_ptr() if w_hp.numel() > 0 else 0,
                "p_bias": bias.data_ptr() if bias.numel() > 0 else 0,
                "p_y": y.data_ptr(),
                "n_out": out_features,
                "k_fp4": k_fp4,
                "k_fp8": k_fp8,
                "k_hp": k_hp,
                "k_total": k_total,
                "has_bias": 1 if bias.numel() > 0 else 0,
            },
            smem_bytes=dyn_smem,
        )
        return y.reshape(*orig_shape, out_features)

    return torch.ops.sm120.block_split_linear(
        x,
        perm,
        w_fp4,
        w_fp4_sf,
        w_fp4_inv_gscale,
        w_fp8,
        w_fp8_scale,
        w_mid_codec_data,
        w_mid_codec_scale,
        w_hp,
        bias,
        k_fp4,
        k_fp8,
        k_hp,
        mid_codec_id,
        out_features,
    )


@block_split_gemv_bf16.register_fake
def _(
    x: torch.Tensor,
    perm: torch.Tensor,
    w_fp4: torch.Tensor,
    w_fp4_sf: torch.Tensor,
    w_fp4_inv_gscale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_scale: torch.Tensor,
    w_mid_codec_data: torch.Tensor,
    w_mid_codec_scale: torch.Tensor,
    w_hp: torch.Tensor,
    bias: torch.Tensor,
    k_fp4: int,
    k_fp8: int,
    k_hp: int,
    mid_codec_id: int,
    out_features: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], out_features), dtype=torch.bfloat16)


@torch.library.custom_op("vllm_sasser::moe_nvfp4_geglu_bf16", mutates_args=())
def moe_nvfp4_geglu_bf16(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    ep_start: int,
    num_local_experts: int,
) -> torch.Tensor:
    """Two-kernel SM120 literal-SASS NVFP4 MoE (FC1+MUFU.TANH GeGLU + FC2+Reduce)."""
    m, h_dim = int(x.shape[0]), int(x.shape[1])
    topk = int(topk_ids.shape[1])
    i_dim = int(w13.shape[1]) // 2
    out = torch.empty((m, h_dim), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    dev = x.device
    w13_sf_rows = ((2 * i_dim + 127) // 128) * 128
    w2_sf_rows = ((h_dim + 127) // 128) * 128
    if (
        x.ndim != 2
        or topk_ids.ndim != 2
        or topk_weights.ndim != 2
        or topk_ids.shape != (m, topk)
        or topk_weights.shape != (m, topk)
        or x.dtype != torch.bfloat16
        or h_dim > MOE_SASS_MAX_DIM
        or i_dim > MOE_SASS_MAX_DIM
        or (h_dim % 64) != 0
        or (i_dim % 64) != 0
        or not is_sm120_cuda_device(dev)
        or not (w13.is_cuda and w13.device == dev and w13.dtype == torch.uint8 and w13.is_contiguous())
        or tuple(w13.shape) != (num_local_experts, 2 * i_dim, h_dim // 2)
        or not (w2.is_cuda and w2.device == dev and w2.dtype == torch.uint8 and w2.is_contiguous())
        or tuple(w2.shape) != (num_local_experts, h_dim, i_dim // 2)
        or not (w13_sf.is_cuda and w13_sf.device == dev and w13_sf.is_contiguous() and w13_sf.element_size() == 1)
        or tuple(w13_sf.shape) != (num_local_experts, w13_sf_rows, h_dim // 16)
        or not (w2_sf.is_cuda and w2_sf.device == dev and w2_sf.is_contiguous() and w2_sf.element_size() == 1)
        or tuple(w2_sf.shape) != (num_local_experts, w2_sf_rows, i_dim // 16)
        or any(
            not (t.is_cuda and t.device == dev and t.dtype == torch.float32 and t.is_contiguous() and t.numel() == num_local_experts)
            for t in (g1_alphas, a1_gscale, g2_alphas, a2_gscale)
        )
    ):
        raise ValueError(
            f"Unsupported SM120 SASS MoE operands: M={m} H={h_dim} I={i_dim} topk={topk}"
        )

    dev_idx = dev.index
    x_c = x.contiguous()
    if x_c.is_neg() or x_c.is_conj() or (x_c.data_ptr() % 16) != 0:
        x_c = x_c.clone(memory_format=torch.contiguous_format)
    ids_c = (
        topk_ids.to(torch.int32).contiguous()
        if topk_ids.dtype != torch.int32
        else topk_ids.contiguous()
    )
    tw_c = (
        topk_weights.to(torch.float32).contiguous()
        if topk_weights.dtype != torch.float32
        else topk_weights.contiguous()
    )
    # Allocate per-call from CUDA caching / graph capture pool: zero cross-stream aliasing
    # and zero dangling pointers, while graph capture automatically reuses L2-hot addresses.
    inter_buf = torch.empty((m, topk, i_dim), dtype=torch.bfloat16, device=dev)

    w13_sf_stride = int(w13_sf.stride(0)) * int(w13_sf.element_size())
    w2_sf_stride = int(w2_sf.stride(0)) * int(w2_sf.element_size())
    stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)

    _KERNEL_CACHE.launch(
        build_moe_nvfp4_fc1_geglu_cubin(),
        dev_idx,
        grid=((i_dim + MOE_SASS_WARPS_PER_CTA - 1) // MOE_SASS_WARPS_PER_CTA, topk, m),
        block=(MOE_SASS_THREADS_PER_CTA, 1, 1),
        param_values={
            "p_x": x_c.data_ptr(),
            "p_topk_ids": ids_c.data_ptr(),
            "p_w13": w13.data_ptr(),
            "p_w13_sf": w13_sf.data_ptr(),
            "p_g1_alphas": g1_alphas.data_ptr(),
            "p_a1_gscale": a1_gscale.data_ptr(),
            "p_inter": inter_buf.data_ptr(),
            "h_dim": h_dim,
            "i_dim": i_dim,
            "topk": topk,
            "ep_start": ep_start,
            "num_local_experts": num_local_experts,
            "w13_sf_expert_stride": w13_sf_stride,
        },
        stream_ptr=stream_ptr,
        smem_bytes=moe_sass_smem_bytes(h_dim),
    )

    _KERNEL_CACHE.launch(
        build_moe_nvfp4_fc2_reduce_cubin(),
        dev_idx,
        grid=((h_dim + MOE_SASS_WARPS_PER_CTA - 1) // MOE_SASS_WARPS_PER_CTA, m, 1),
        block=(MOE_SASS_THREADS_PER_CTA, 1, 1),
        param_values={
            "p_inter": inter_buf.data_ptr(),
            "p_topk_ids": ids_c.data_ptr(),
            "p_topk_weights": tw_c.data_ptr(),
            "p_w2": w2.data_ptr(),
            "p_w2_sf": w2_sf.data_ptr(),
            "p_g2_alphas": g2_alphas.data_ptr(),
            "p_a2_gscale": a2_gscale.data_ptr(),
            "p_out": out.data_ptr(),
            "h_dim": h_dim,
            "i_dim": i_dim,
            "topk": topk,
            "ep_start": ep_start,
            "num_local_experts": num_local_experts,
            "w2_sf_expert_stride": w2_sf_stride,
        },
        stream_ptr=stream_ptr,
        smem_bytes=moe_sass_smem_bytes(i_dim),
    )
    return out


@moe_nvfp4_geglu_bf16.register_fake
def _(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    ep_start: int,
    num_local_experts: int,
) -> torch.Tensor:
    return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)


def _ref_post_ffn_chain(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    has_scalar = layer_scalar.numel() > 0
    has_next = w_next.numel() > 0
    s = (h1.float() + h2.float()).to(h1.dtype)
    sf = s.float()
    y_norm = (
        sf
        * torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        * w_post.float()
    )
    y_sum = y_norm + residual.float()
    if has_scalar:
        y_sum = y_sum * layer_scalar.float()
    out_res = y_sum.to(h1.dtype).contiguous()
    if has_next:
        rf = out_res.float()
        out_next = (
            rf
            * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
            * w_next.float()
        ).to(h1.dtype).contiguous()
    else:
        out_next = torch.empty((0,), dtype=h1.dtype, device=h1.device)
    return out_res, out_next


def _ref_dual_p2p_ar_norm_post_ffn(
    h1_local: torch.Tensor,
    h1_peer: torch.Tensor,
    h2_local: torch.Tensor,
    h2_peer: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = residual.device
    p1 = h1_peer.to(dev) if h1_peer.device != dev else h1_peer
    p2 = h2_peer.to(dev) if h2_peer.device != dev else h2_peer
    x1 = (h1_local.float() + p1.float()).to(residual.dtype)
    x2 = (h2_local.float() + p2.float()).to(residual.dtype)
    x1f = x1.float()
    x2f = x2.float()
    n1 = (
        x1f
        * torch.rsqrt(x1f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        * w1.float()
    ).to(residual.dtype)
    n2 = (
        x2f
        * torch.rsqrt(x2f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        * w2.float()
    ).to(residual.dtype)
    return _ref_post_ffn_chain(n1, n2, residual, w_post, layer_scalar, w_next, eps)


@torch.library.custom_op("vllm_sasser::post_ffn_fused_chain_bf16", mutates_args=())
def post_ffn_fused_chain_bf16(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch SM120 SASS: (RMSNorm(h1+h2, w_post)+res)*scalar + optional next RMSNorm."""
    orig_shape = h1.shape
    h_dim = int(orig_shape[-1])
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    has_next = w_next.numel() > 0
    has_scalar = layer_scalar.numel() > 0
    if m == 0 or h_dim == 0:
        out_res = torch.empty(orig_shape, dtype=h1.dtype, device=h1.device)
        out_next = (
            torch.empty(orig_shape, dtype=h1.dtype, device=h1.device)
            if has_next
            else torch.empty((0,), dtype=h1.dtype, device=h1.device)
        )
        return out_res, out_next

    scalar_ok = (not has_scalar) or (
        layer_scalar.is_cuda
        and layer_scalar.device == h1.device
        and layer_scalar.dtype in (torch.bfloat16, torch.float32)
        and layer_scalar.numel() == 1
        and not layer_scalar.is_neg()
        and not layer_scalar.is_conj()
    )
    if (
        is_sm120_cuda_device(h1.device)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and h1.shape == h2.shape == residual.shape
        and w_post.ndim == 1
        and int(w_post.shape[0]) == h_dim
        and _is_raw_bf16_launchable(h1, expected_device=h1.device)
        and _is_raw_bf16_launchable(h2, expected_device=h1.device)
        and _is_raw_bf16_launchable(residual, expected_device=h1.device)
        and _is_raw_bf16_launchable(w_post, expected_device=h1.device)
        and scalar_ok
        and (
            not has_next
            or (
                w_next.ndim == 1
                and int(w_next.shape[0]) == h_dim
                and _is_raw_bf16_launchable(w_next, expected_device=h1.device)
            )
        )
    ):
        out_res = torch.empty((m, h_dim), dtype=torch.bfloat16, device=h1.device)
        out_next = (
            torch.empty((m, h_dim), dtype=torch.bfloat16, device=h1.device)
            if has_next
            else torch.empty((0,), dtype=torch.bfloat16, device=h1.device)
        )
        _KERNEL_CACHE.launch(
            build_post_ffn_fused_chain_bf16_cubin(),
            h1.device.index,
            grid=(m, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_h1": h1.data_ptr(),
                "p_h2": h2.data_ptr(),
                "p_res": residual.data_ptr(),
                "p_w_post": w_post.data_ptr(),
                "p_scalar": layer_scalar.data_ptr() if has_scalar else 0,
                "p_w_next": w_next.data_ptr() if has_next else 0,
                "p_out_res": out_res.data_ptr(),
                "p_out_next": out_next.data_ptr() if has_next else 0,
                "h_dim": h_dim,
                "eps_bits": _f32_bits(eps),
                "inv_h_bits": _f32_bits(1.0 / float(h_dim)),
                "has_next_norm": 1 if has_next else 0,
                "has_scalar": 1 if has_scalar else 0,
                "scalar_is_bf16": (
                    1 if (has_scalar and layer_scalar.dtype == torch.bfloat16) else 0
                ),
            },
            smem_bytes=post_ffn_chain_smem_bytes(h_dim),
        )
        return (
            out_res.reshape(orig_shape),
            out_next.reshape(orig_shape) if has_next else out_next,
        )

    return _ref_post_ffn_chain(h1, h2, residual, w_post, layer_scalar, w_next, eps)


@post_ffn_fused_chain_bf16.register_fake
def _(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_res = torch.empty(h1.shape, dtype=h1.dtype, device=h1.device)
    out_next = (
        torch.empty(h1.shape, dtype=h1.dtype, device=h1.device)
        if w_next.numel() > 0
        else torch.empty((0,), dtype=h1.dtype, device=h1.device)
    )
    return out_res, out_next


def _is_valid_int32_flag(t: torch.Tensor, *, expected_device: torch.device, min_numel: int) -> bool:
    return (
        t.is_cuda
        and t.device == expected_device
        and t.dtype == torch.int32
        and t.is_contiguous()
        and t.numel() >= min_numel
        and (t.data_ptr() % 4) == 0
    )


def _resolve_slot_tensors(
    local_t: torch.Tensor,
    peer_t: torch.Tensor,
    residual: torch.Tensor,
) -> tuple[bool, int]:
    """Validate single-slot (M, H) or ping-pong 2-slot (2, M, H) staging shapes."""
    if local_t.shape == peer_t.shape == residual.shape:
        return True, 0
    if (
        local_t.ndim >= 2
        and local_t.shape == peer_t.shape
        and int(local_t.shape[0]) == 2
        and tuple(local_t.shape[1:]) == tuple(residual.shape)
    ):
        return True, int(residual.numel()) * 2
    return False, 0


@torch.library.custom_op(
    "vllm_sasser::tp2_p2p_ar_rmsnorm_spin_bf16", mutates_args=("peer_flag",)
)
def tp2_p2p_ar_rmsnorm_spin_bf16(
    local_x: torch.Tensor,
    peer_x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    local_flag: torch.Tensor,
    peer_flag: torch.Tensor,
    eps: float,
    epoch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Legacy scalar-epoch spin-poll TP=2 P2P AllReduce + Residual Add + RMSNorm (BF16).

    Rejects CUDA graph capture; prefer ``tp2_p2p_ar_rmsnorm_monotonic_spin_bf16`` for graphs.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "tp2_p2p_ar_rmsnorm_spin_bf16 uses a static epoch value and must not be "
            "captured into a replayed CUDA graph; use "
            "tp2_p2p_ar_rmsnorm_monotonic_spin_bf16 instead."
        )
    orig_shape = local_x.shape
    h_dim = int(orig_shape[-1])
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    out_norm = torch.empty((m, h_dim), dtype=torch.bfloat16, device=local_x.device)
    out_res = torch.empty((m, h_dim), dtype=torch.bfloat16, device=local_x.device)
    if m == 0 or h_dim == 0:
        return out_norm.reshape(orig_shape), out_res.reshape(orig_shape)

    same_device = local_x.device == peer_x.device
    can_p2p = same_device or (
        local_x.is_cuda
        and peer_x.is_cuda
        and enable_p2p_peer_access(
            local_x.device.index, peer_x.device.index, bidirectional=True
        )
    )
    if not (
        can_p2p
        and is_sm120_cuda_device(local_x.device)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and local_x.shape == peer_x.shape == residual.shape
        and weight.ndim == 1
        and int(weight.shape[0]) == h_dim
        and _is_raw_bf16_launchable(local_x, expected_device=local_x.device)
        and _is_raw_bf16_launchable(peer_x, expected_device=peer_x.device)
        and _is_raw_bf16_launchable(residual, expected_device=local_x.device)
        and _is_raw_bf16_launchable(weight, expected_device=local_x.device)
        and _is_valid_int32_flag(local_flag, expected_device=local_x.device, min_numel=1)
        and _is_valid_int32_flag(peer_flag, expected_device=peer_x.device, min_numel=1)
        and epoch > 0
    ):
        raise ValueError(
            "tp2_p2p_ar_rmsnorm_spin_bf16 requires SM120 P2P-enabled contiguous "
            "16B-aligned BF16 tensors with H%8==0, H<=8192, int32 flags, and epoch>0."
        )

    _KERNEL_CACHE.launch(
        build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin(),
        local_x.device.index,
        grid=(m, 1, 1),
        block=(GLUE_THREADS_PER_CTA, 1, 1),
        param_values={
            "p_local": local_x.data_ptr(),
            "p_peer": peer_x.data_ptr(),
            "p_res": residual.data_ptr(),
            "p_weight": weight.data_ptr(),
            "p_norm_out": out_norm.data_ptr(),
            "p_res_out": out_res.data_ptr(),
            "p_local_flag": local_flag.data_ptr(),
            "p_peer_flag": peer_flag.data_ptr(),
            "h_dim": h_dim,
            "eps_bits": _f32_bits(eps),
            "inv_h_bits": _f32_bits(1.0 / float(h_dim)),
            "epoch": int(epoch),
        },
        smem_bytes=post_ffn_chain_smem_bytes(h_dim),
    )
    return out_norm.reshape(orig_shape), out_res.reshape(orig_shape)


@tp2_p2p_ar_rmsnorm_spin_bf16.register_fake
def _(
    local_x: torch.Tensor,
    peer_x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    local_flag: torch.Tensor,
    peer_flag: torch.Tensor,
    eps: float,
    epoch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(local_x.shape, dtype=torch.bfloat16, device=local_x.device),
        torch.empty(local_x.shape, dtype=torch.bfloat16, device=local_x.device),
    )


@torch.library.custom_op(
    "vllm_sasser::tp2_p2p_ar_rmsnorm_monotonic_spin_bf16",
    mutates_args=("local_gen", "peer_pub_flag", "peer_retire_flag"),
)
def tp2_p2p_ar_rmsnorm_monotonic_spin_bf16(
    local_x: torch.Tensor,
    peer_x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    local_gen: torch.Tensor,
    local_pub_flag: torch.Tensor,
    peer_pub_flag: torch.Tensor,
    local_retire_flag: torch.Tensor,
    peer_retire_flag: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay-safe device-monotonic N_SLOTS=2 spin-poll TP=2 P2P AR + RMSNorm."""
    orig_shape = residual.shape
    h_dim = int(orig_shape[-1])
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    out_norm = torch.empty((m, h_dim), dtype=torch.bfloat16, device=residual.device)
    out_res = torch.empty((m, h_dim), dtype=torch.bfloat16, device=residual.device)
    if m == 0 or h_dim == 0:
        return out_norm.reshape(orig_shape), out_res.reshape(orig_shape)

    shape_ok, slot_stride_bytes = _resolve_slot_tensors(local_x, peer_x, residual)
    same_device = local_x.device == peer_x.device
    can_p2p = same_device or (
        local_x.is_cuda
        and peer_x.is_cuda
        and enable_p2p_peer_access(
            local_x.device.index, peer_x.device.index, bidirectional=True
        )
    )
    if not (
        can_p2p
        and shape_ok
        and is_sm120_cuda_device(residual.device)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and weight.ndim == 1
        and int(weight.shape[0]) == h_dim
        and _is_raw_bf16_launchable(local_x, expected_device=residual.device)
        and _is_raw_bf16_launchable(peer_x, expected_device=peer_x.device)
        and _is_raw_bf16_launchable(residual, expected_device=residual.device)
        and _is_raw_bf16_launchable(weight, expected_device=residual.device)
        and _is_valid_int32_flag(local_gen, expected_device=residual.device, min_numel=1)
        and _is_valid_int32_flag(local_pub_flag, expected_device=residual.device, min_numel=2)
        and _is_valid_int32_flag(peer_pub_flag, expected_device=peer_x.device, min_numel=2)
        and _is_valid_int32_flag(
            local_retire_flag, expected_device=residual.device, min_numel=2
        )
        and _is_valid_int32_flag(
            peer_retire_flag, expected_device=peer_x.device, min_numel=2
        )
    ):
        raise ValueError(
            "tp2_p2p_ar_rmsnorm_monotonic_spin_bf16 requires SM120 P2P-enabled "
            "contiguous 16B-aligned BF16 tensors with H%8==0, H<=8192, int32 "
            "local_gen[1], and N_SLOTS=2 pub/retire flags."
        )

    cubin = build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin()
    dev_idx = residual.device.index
    stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    base_params = {
        "p_local": local_x.data_ptr(),
        "p_peer": peer_x.data_ptr(),
        "p_res": residual.data_ptr(),
        "p_weight": weight.data_ptr(),
        "p_norm_out": out_norm.data_ptr(),
        "p_res_out": out_res.data_ptr(),
        "p_local_gen": local_gen.data_ptr(),
        "p_local_pub_flag": local_pub_flag.data_ptr(),
        "p_peer_pub_flag": peer_pub_flag.data_ptr(),
        "p_local_retire_flag": local_retire_flag.data_ptr(),
        "p_peer_retire_flag": peer_retire_flag.data_ptr(),
        "h_dim": h_dim,
        "eps_bits": _f32_bits(eps),
        "inv_h_bits": _f32_bits(1.0 / float(h_dim)),
        "slot_stride_bytes": slot_stride_bytes,
    }
    smem = post_ffn_chain_smem_bytes(h_dim)
    phases = ((1, 7),) if m == 1 else ((1, 1), (m, 2), (1, 4))
    for grid_m, pmask in phases:
        _KERNEL_CACHE.launch(
            cubin,
            dev_idx,
            grid=(grid_m, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={**base_params, "phase_mask": pmask},
            stream_ptr=stream_ptr,
            smem_bytes=smem,
        )
    return out_norm.reshape(orig_shape), out_res.reshape(orig_shape)


@tp2_p2p_ar_rmsnorm_monotonic_spin_bf16.register_fake
def _(
    local_x: torch.Tensor,
    peer_x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    local_gen: torch.Tensor,
    local_pub_flag: torch.Tensor,
    peer_pub_flag: torch.Tensor,
    local_retire_flag: torch.Tensor,
    peer_retire_flag: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device),
        torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device),
    )


@torch.library.custom_op("vllm_sasser::dual_p2p_ar_norm_post_ffn_bf16", mutates_args=())
def dual_p2p_ar_norm_post_ffn_bf16(
    h1_local: torch.Tensor,
    h1_peer: torch.Tensor,
    h2_local: torch.Tensor,
    h2_peer: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 4a: Event-based dual-payload TP=2 P2P AR + dual RMSNorm + post-FFN chain."""
    orig_shape = residual.shape
    h_dim = int(orig_shape[-1])
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    has_next = w_next.numel() > 0
    has_scalar = layer_scalar.numel() > 0
    if m == 0 or h_dim == 0:
        out_res = torch.empty(orig_shape, dtype=residual.dtype, device=residual.device)
        out_next = (
            torch.empty(orig_shape, dtype=residual.dtype, device=residual.device)
            if has_next
            else torch.empty((0,), dtype=residual.dtype, device=residual.device)
        )
        return out_res, out_next

    dev = residual.device
    peer_dev = h1_peer.device
    same_device = dev == peer_dev and dev == h2_peer.device
    can_p2p = same_device or (
        h1_local.is_cuda
        and h1_peer.is_cuda
        and h2_peer.is_cuda
        and peer_dev == h2_peer.device
        and enable_p2p_peer_access(dev.index, peer_dev.index, bidirectional=False)
    )
    scalar_ok = (not has_scalar) or (
        layer_scalar.is_cuda
        and layer_scalar.device == dev
        and layer_scalar.dtype in (torch.bfloat16, torch.float32)
        and layer_scalar.numel() == 1
        and not layer_scalar.is_neg()
        and not layer_scalar.is_conj()
    )
    if (
        can_p2p
        and is_sm120_cuda_device(dev)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and h1_local.shape == h1_peer.shape == h2_local.shape == h2_peer.shape == orig_shape
        and w1.ndim == 1
        and w2.ndim == 1
        and w_post.ndim == 1
        and int(w1.shape[0]) == h_dim
        and int(w2.shape[0]) == h_dim
        and int(w_post.shape[0]) == h_dim
        and _is_raw_bf16_launchable(h1_local, expected_device=dev)
        and _is_raw_bf16_launchable(h2_local, expected_device=dev)
        and _is_raw_bf16_launchable(h1_peer, expected_device=peer_dev)
        and _is_raw_bf16_launchable(h2_peer, expected_device=peer_dev)
        and _is_raw_bf16_launchable(residual, expected_device=dev)
        and _is_raw_bf16_launchable(w1, expected_device=dev)
        and _is_raw_bf16_launchable(w2, expected_device=dev)
        and _is_raw_bf16_launchable(w_post, expected_device=dev)
        and scalar_ok
        and (
            not has_next
            or (
                w_next.ndim == 1
                and int(w_next.shape[0]) == h_dim
                and _is_raw_bf16_launchable(w_next, expected_device=dev)
            )
        )
    ):
        out_res = torch.empty((m, h_dim), dtype=torch.bfloat16, device=dev)
        out_next = (
            torch.empty((m, h_dim), dtype=torch.bfloat16, device=dev)
            if has_next
            else torch.empty((0,), dtype=torch.bfloat16, device=dev)
        )
        local_stream = torch.cuda.current_stream(dev.index)
        peer_stream = None
        if not same_device:
            peer_stream = torch.cuda.current_stream(peer_dev.index)
            ready_evt = torch.cuda.Event()
            ready_evt.record(peer_stream)
            local_stream.wait_event(ready_evt)

        _KERNEL_CACHE.launch(
            build_dual_p2p_ar_norm_post_ffn_bf16_cubin(),
            dev.index,
            grid=(m, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_h1_local": h1_local.data_ptr(),
                "p_h1_peer": h1_peer.data_ptr(),
                "p_h2_local": h2_local.data_ptr(),
                "p_h2_peer": h2_peer.data_ptr(),
                "p_res": residual.data_ptr(),
                "p_w1": w1.data_ptr(),
                "p_w2": w2.data_ptr(),
                "p_w_post": w_post.data_ptr(),
                "p_scalar": layer_scalar.data_ptr() if has_scalar else 0,
                "p_w_next": w_next.data_ptr() if has_next else 0,
                "p_out_res": out_res.data_ptr(),
                "p_out_next": out_next.data_ptr() if has_next else 0,
                "h_dim": h_dim,
                "eps_bits": _f32_bits(eps),
                "inv_h_bits": _f32_bits(1.0 / float(h_dim)),
                "has_next_norm": 1 if has_next else 0,
                "has_scalar": 1 if has_scalar else 0,
                "scalar_is_bf16": (
                    1 if (has_scalar and layer_scalar.dtype == torch.bfloat16) else 0
                ),
            },
            stream_ptr=int(local_stream.cuda_stream),
            smem_bytes=dual_p2p_smem_bytes(h_dim),
        )

        if peer_stream is not None:
            h1_peer.record_stream(local_stream)
            h2_peer.record_stream(local_stream)
            done_evt = torch.cuda.Event()
            done_evt.record(local_stream)
            peer_stream.wait_event(done_evt)

        return (
            out_res.reshape(orig_shape),
            out_next.reshape(orig_shape) if has_next else out_next,
        )

    return _ref_dual_p2p_ar_norm_post_ffn(
        h1_local,
        h1_peer,
        h2_local,
        h2_peer,
        residual,
        w1,
        w2,
        w_post,
        layer_scalar,
        w_next,
        eps,
    )


@dual_p2p_ar_norm_post_ffn_bf16.register_fake
def _(
    h1_local: torch.Tensor,
    h1_peer: torch.Tensor,
    h2_local: torch.Tensor,
    h2_peer: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_res = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
    out_next = (
        torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
        if w_next.numel() > 0
        else torch.empty((0,), dtype=residual.dtype, device=residual.device)
    )
    return out_res, out_next


@torch.library.custom_op(
    "vllm_sasser::dual_p2p_ar_norm_post_ffn_spin_bf16",
    mutates_args=("local_gen", "peer_pub_flag", "peer_retire_flag"),
)
def dual_p2p_ar_norm_post_ffn_spin_bf16(
    h1_local: torch.Tensor,
    h1_peer: torch.Tensor,
    h2_local: torch.Tensor,
    h2_peer: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    local_gen: torch.Tensor,
    local_pub_flag: torch.Tensor,
    peer_pub_flag: torch.Tensor,
    local_retire_flag: torch.Tensor,
    peer_retire_flag: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 4b: Replay-safe device-monotonic N_SLOTS=2 spin-poll dual P2P + post-FFN."""
    orig_shape = residual.shape
    h_dim = int(orig_shape[-1])
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    has_next = w_next.numel() > 0
    has_scalar = layer_scalar.numel() > 0
    if m == 0 or h_dim == 0:
        out_res = torch.empty(orig_shape, dtype=residual.dtype, device=residual.device)
        out_next = (
            torch.empty(orig_shape, dtype=residual.dtype, device=residual.device)
            if has_next
            else torch.empty((0,), dtype=residual.dtype, device=residual.device)
        )
        return out_res, out_next

    s1_ok, slot_stride_1 = _resolve_slot_tensors(h1_local, h1_peer, residual)
    s2_ok, slot_stride_2 = _resolve_slot_tensors(h2_local, h2_peer, residual)
    dev = residual.device
    peer_dev = h1_peer.device
    same_device = dev == peer_dev and dev == h2_peer.device
    can_p2p = same_device or (
        h1_local.is_cuda
        and h1_peer.is_cuda
        and h2_peer.is_cuda
        and peer_dev == h2_peer.device
        and enable_p2p_peer_access(dev.index, peer_dev.index, bidirectional=True)
    )
    scalar_ok = (not has_scalar) or (
        layer_scalar.is_cuda
        and layer_scalar.device == dev
        and layer_scalar.dtype in (torch.bfloat16, torch.float32)
        and layer_scalar.numel() == 1
        and not layer_scalar.is_neg()
        and not layer_scalar.is_conj()
    )
    if not (
        can_p2p
        and s1_ok
        and s2_ok
        and slot_stride_1 == slot_stride_2
        and is_sm120_cuda_device(dev)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and w1.ndim == 1
        and w2.ndim == 1
        and w_post.ndim == 1
        and int(w1.shape[0]) == h_dim
        and int(w2.shape[0]) == h_dim
        and int(w_post.shape[0]) == h_dim
        and _is_raw_bf16_launchable(h1_local, expected_device=dev)
        and _is_raw_bf16_launchable(h2_local, expected_device=dev)
        and _is_raw_bf16_launchable(h1_peer, expected_device=peer_dev)
        and _is_raw_bf16_launchable(h2_peer, expected_device=peer_dev)
        and _is_raw_bf16_launchable(residual, expected_device=dev)
        and _is_raw_bf16_launchable(w1, expected_device=dev)
        and _is_raw_bf16_launchable(w2, expected_device=dev)
        and _is_raw_bf16_launchable(w_post, expected_device=dev)
        and scalar_ok
        and _is_valid_int32_flag(local_gen, expected_device=dev, min_numel=1)
        and _is_valid_int32_flag(local_pub_flag, expected_device=dev, min_numel=2)
        and _is_valid_int32_flag(peer_pub_flag, expected_device=peer_dev, min_numel=2)
        and _is_valid_int32_flag(local_retire_flag, expected_device=dev, min_numel=2)
        and _is_valid_int32_flag(peer_retire_flag, expected_device=peer_dev, min_numel=2)
        and (
            not has_next
            or (
                w_next.ndim == 1
                and int(w_next.shape[0]) == h_dim
                and _is_raw_bf16_launchable(w_next, expected_device=dev)
            )
        )
    ):
        raise ValueError(
            "dual_p2p_ar_norm_post_ffn_spin_bf16 requires SM120 P2P-enabled "
            "contiguous 16B-aligned BF16 tensors with H%8==0, H<=8192, int32 "
            "local_gen[1], and N_SLOTS=2 pub/retire flags."
        )

    out_res = torch.empty((m, h_dim), dtype=torch.bfloat16, device=dev)
    out_next = (
        torch.empty((m, h_dim), dtype=torch.bfloat16, device=dev)
        if has_next
        else torch.empty((0,), dtype=torch.bfloat16, device=dev)
    )
    cubin = build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin()
    stream_ptr = int(torch.cuda.current_stream(dev.index).cuda_stream)
    base_params = {
        "p_h1_local": h1_local.data_ptr(),
        "p_h1_peer": h1_peer.data_ptr(),
        "p_h2_local": h2_local.data_ptr(),
        "p_h2_peer": h2_peer.data_ptr(),
        "p_res": residual.data_ptr(),
        "p_w1": w1.data_ptr(),
        "p_w2": w2.data_ptr(),
        "p_w_post": w_post.data_ptr(),
        "p_scalar": layer_scalar.data_ptr() if has_scalar else 0,
        "p_w_next": w_next.data_ptr() if has_next else 0,
        "p_out_res": out_res.data_ptr(),
        "p_out_next": out_next.data_ptr() if has_next else 0,
        "p_local_gen": local_gen.data_ptr(),
        "p_local_pub_flag": local_pub_flag.data_ptr(),
        "p_peer_pub_flag": peer_pub_flag.data_ptr(),
        "p_local_retire_flag": local_retire_flag.data_ptr(),
        "p_peer_retire_flag": peer_retire_flag.data_ptr(),
        "h_dim": h_dim,
        "eps_bits": _f32_bits(eps),
        "inv_h_bits": _f32_bits(1.0 / float(h_dim)),
        "has_next_norm": 1 if has_next else 0,
        "has_scalar": 1 if has_scalar else 0,
        "scalar_is_bf16": (
            1 if (has_scalar and layer_scalar.dtype == torch.bfloat16) else 0
        ),
        "slot_stride_bytes": slot_stride_1,
    }
    smem = dual_p2p_smem_bytes(h_dim)
    phases = ((1, 7),) if m == 1 else ((1, 1), (m, 2), (1, 4))
    for grid_m, pmask in phases:
        _KERNEL_CACHE.launch(
            cubin,
            dev.index,
            grid=(grid_m, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={**base_params, "phase_mask": pmask},
            stream_ptr=stream_ptr,
            smem_bytes=smem,
        )
    return (
        out_res.reshape(orig_shape),
        out_next.reshape(orig_shape) if has_next else out_next,
    )


@dual_p2p_ar_norm_post_ffn_spin_bf16.register_fake
def _(
    h1_local: torch.Tensor,
    h1_peer: torch.Tensor,
    h2_local: torch.Tensor,
    h2_peer: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    local_gen: torch.Tensor,
    local_pub_flag: torch.Tensor,
    peer_pub_flag: torch.Tensor,
    local_retire_flag: torch.Tensor,
    peer_retire_flag: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_res = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
    out_next = (
        torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
        if w_next.numel() > 0
        else torch.empty((0,), dtype=residual.dtype, device=residual.device)
    )
    return out_res, out_next


@dataclass
class _DualP2PGroupWorkspace:
    rank: int
    dev_idx: int
    slot_bytes: int
    local_gen: torch.Tensor
    flags_ptrs: list[int]
    h1_stage_ptrs: list[int]
    h2_stage_ptrs: list[int]


def _maybe_get_dual_p2p_workspace(
    group: Any, dev: torch.device, payload_bytes: int
) -> _DualP2PGroupWorkspace | None:
    ws = getattr(group, "_sm120_sasser_dual_p2p_ws", None)
    if ws is False:
        return None
    if ws is not None:
        return ws if payload_bytes <= ws.slot_bytes else None
    if torch.cuda.is_current_stream_capturing():
        return None
    dc = getattr(group, "device_communicator", None)
    ca = getattr(dc, "ca_comm", None) if dc is not None else None
    if (
        ca is None
        or getattr(ca, "disabled", True)
        or getattr(group, "world_size", 0) != 2
        or not is_sm120_cuda_device(dev)
    ):
        group._sm120_sasser_dual_p2p_ws = False
        return None
    try:
        slot_bytes = max(int(payload_bytes), 4 * 1024 * 1024)
        # Rank-owned uncached 64B flags: [pub0, pub1, retire0, retire1]
        flags_ptrs = ca.create_shared_buffer(64, group=group, uncached=True)
        # Peer-accessible 2-slot ping-pong staging buffers for (h1, h2)
        h1_ptrs = ca.create_shared_buffer(2 * slot_bytes, group=group)
        h2_ptrs = ca.create_shared_buffer(2 * slot_bytes, group=group)
        local_gen = torch.zeros((1,), dtype=torch.int32, device=dev)
        # Zero rank's own flag segment before peers ever observe it.
        torch.cuda.synchronize(dev)
        ws = _DualP2PGroupWorkspace(
            rank=int(ca.rank),
            dev_idx=int(dev.index),
            slot_bytes=slot_bytes,
            local_gen=local_gen,
            flags_ptrs=[int(p) for p in flags_ptrs],
            h1_stage_ptrs=[int(p) for p in h1_ptrs],
            h2_stage_ptrs=[int(p) for p in h2_ptrs],
        )
        group._sm120_sasser_dual_p2p_ws = ws
        return ws
    except Exception:
        group._sm120_sasser_dual_p2p_ws = False
        return None


def _rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (
        xf
        * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        * weight.float()
    ).to(x.dtype)


@torch.library.custom_op("vllm_sasser::tp2_group_dual_p2p_ar_norm_post_ffn_bf16", mutates_args=())
def tp2_group_dual_p2p_ar_norm_post_ffn_bf16(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    eps: float,
    group_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Product-monoid dual collective coalescing + dual RMSNorm + post-FFN chain.

    On TP=2 SM120 with CustomAllreduce P2P enabled, executes Stage 4b hardware
    device-monotonic N_SLOTS=2 spin-poll dual P2P + fused post-FFN SASS. Otherwise
    coalesces the two collectives into one packed ``group._all_reduce_out_place``
    followed by per-branch RMSNorm and ``post_ffn_fused_chain_bf16``.
    """
    from vllm.distributed import parallel_state

    group_ref = parallel_state._groups.get(group_name)
    group = group_ref() if group_ref is not None else None
    if group is None:
        raise ValueError(f"Group {group_name} is not found or destroyed.")

    orig_shape = residual.shape
    h_dim = int(orig_shape[-1])
    m = math.prod(int(s) for s in orig_shape[:-1]) if len(orig_shape) > 1 else 1
    has_next = w_next.numel() > 0
    has_scalar = layer_scalar.numel() > 0
    if m == 0 or h_dim == 0:
        out_res = torch.empty(orig_shape, dtype=residual.dtype, device=residual.device)
        out_next = (
            torch.empty(orig_shape, dtype=residual.dtype, device=residual.device)
            if has_next
            else torch.empty((0,), dtype=residual.dtype, device=residual.device)
        )
        return out_res, out_next

    dev = residual.device
    payload_bytes = m * h_dim * 2
    scalar_ok = (not has_scalar) or (
        layer_scalar.is_cuda
        and layer_scalar.device == dev
        and layer_scalar.dtype in (torch.bfloat16, torch.float32)
        and layer_scalar.numel() == 1
        and not layer_scalar.is_neg()
        and not layer_scalar.is_conj()
    )
    can_sass_spin = (
        is_sm120_cuda_device(dev)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and h1.shape == h2.shape == orig_shape
        and _is_raw_bf16_launchable(h1, expected_device=dev)
        and _is_raw_bf16_launchable(h2, expected_device=dev)
        and _is_raw_bf16_launchable(residual, expected_device=dev)
        and _is_raw_bf16_launchable(w1, expected_device=dev)
        and _is_raw_bf16_launchable(w2, expected_device=dev)
        and _is_raw_bf16_launchable(w_post, expected_device=dev)
        and scalar_ok
        and (
            not has_next
            or (
                w_next.ndim == 1
                and int(w_next.shape[0]) == h_dim
                and _is_raw_bf16_launchable(w_next, expected_device=dev)
            )
        )
    )
    ws = (
        _maybe_get_dual_p2p_workspace(group, dev, payload_bytes)
        if can_sass_spin
        else None
    )
    if ws is not None:
        rank = ws.rank
        peer = 1 - rank
        stream_ptr = int(torch.cuda.current_stream(dev.index).cuda_stream)
        _KERNEL_CACHE.launch(
            build_stage_dual_p2p_slot_bf16_cubin(),
            dev.index,
            grid=(m, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_h1_src": h1.data_ptr(),
                "p_h2_src": h2.data_ptr(),
                "p_h1_dst": ws.h1_stage_ptrs[rank],
                "p_h2_dst": ws.h2_stage_ptrs[rank],
                "p_local_gen": ws.local_gen.data_ptr(),
                "h_bytes": h_dim * 2,
                "slot_stride_bytes": payload_bytes,
            },
            stream_ptr=stream_ptr,
        )
        out_res = torch.empty((m, h_dim), dtype=torch.bfloat16, device=dev)
        out_next = (
            torch.empty((m, h_dim), dtype=torch.bfloat16, device=dev)
            if has_next
            else torch.empty((0,), dtype=torch.bfloat16, device=dev)
        )
        cubin = build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin()
        base_params = {
            "p_h1_local": ws.h1_stage_ptrs[rank],
            "p_h1_peer": ws.h1_stage_ptrs[peer],
            "p_h2_local": ws.h2_stage_ptrs[rank],
            "p_h2_peer": ws.h2_stage_ptrs[peer],
            "p_res": residual.data_ptr(),
            "p_w1": w1.data_ptr(),
            "p_w2": w2.data_ptr(),
            "p_w_post": w_post.data_ptr(),
            "p_scalar": layer_scalar.data_ptr() if has_scalar else 0,
            "p_w_next": w_next.data_ptr() if has_next else 0,
            "p_out_res": out_res.data_ptr(),
            "p_out_next": out_next.data_ptr() if has_next else 0,
            "p_local_gen": ws.local_gen.data_ptr(),
            "p_local_pub_flag": ws.flags_ptrs[rank],
            "p_peer_pub_flag": ws.flags_ptrs[peer],
            "p_local_retire_flag": ws.flags_ptrs[rank] + 8,
            "p_peer_retire_flag": ws.flags_ptrs[peer] + 8,
            "h_dim": h_dim,
            "eps_bits": _f32_bits(eps),
            "inv_h_bits": _f32_bits(1.0 / float(h_dim)),
            "has_next_norm": 1 if has_next else 0,
            "has_scalar": 1 if has_scalar else 0,
            "scalar_is_bf16": (
                1 if (has_scalar and layer_scalar.dtype == torch.bfloat16) else 0
            ),
            "slot_stride_bytes": payload_bytes,
        }
        smem = dual_p2p_smem_bytes(h_dim)
        phases = ((1, 7),) if m == 1 else ((1, 1), (m, 2), (1, 4))
        for grid_m, pmask in phases:
            _KERNEL_CACHE.launch(
                cubin,
                dev.index,
                grid=(grid_m, 1, 1),
                block=(GLUE_THREADS_PER_CTA, 1, 1),
                param_values={**base_params, "phase_mask": pmask},
                stream_ptr=stream_ptr,
                smem_bytes=smem,
            )
        return (
            out_res.reshape(orig_shape),
            out_next.reshape(orig_shape) if has_next else out_next,
        )

    # Generic fallback across any world_size / communicator: 1 packed collective + SASS chain
    if group.world_size == 1:
        h1_ar, h2_ar = h1, h2
    else:
        packed = torch.cat((h1, h2), dim=-1)
        packed_ar = group._all_reduce_out_place(packed)
        h1_ar, h2_ar = packed_ar.split(h_dim, dim=-1)
    n1 = _rms_norm_bf16(h1_ar, w1, eps).contiguous()
    n2 = _rms_norm_bf16(h2_ar, w2, eps).contiguous()
    return post_ffn_fused_chain_bf16(n1, n2, residual, w_post, layer_scalar, w_next, eps)


@tp2_group_dual_p2p_ar_norm_post_ffn_bf16.register_fake
def _(
    h1: torch.Tensor,
    h2: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    eps: float,
    group_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_res = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
    out_next = (
        torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
        if w_next.numel() > 0
        else torch.empty((0,), dtype=residual.dtype, device=residual.device)
    )
    return out_res, out_next
