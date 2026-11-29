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
import threading
from dataclasses import dataclass
from typing import Any

import torch

from .sm120_assembler import AssembledCubin
from .sm120_kernels import (
    build_fused_add_rmsnorm_bf16_cubin,
    build_skinny_gemv_bf16_cubin,
    build_skinny_gemv_bf16_m1_coop_cubin,
    build_tp2_p2p_ar_rmsnorm_bf16_cubin,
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
                    module_handle=int(mod.value),
                    func_handle=int(fn.value),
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
                    0,
                    ctypes.c_void_p(stream_ptr),
                    arg_ptrs,
                    None,
                ),
                f"cuLaunchKernel({loaded.assembled.name})",
            )


_KERNEL_CACHE = Sm120KernelCache()


def preload_sm120_kernels(device: torch.device | int | None = None) -> None:
    """Preload all SM120 literal-SASS kernels into the CUDA context before CUDA graph capture."""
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
    _KERNEL_CACHE.get_or_load(build_skinny_gemv_bf16_m1_coop_cubin(), dev_idx)
    for m_unroll in (1, 2, 3, 4):
        _KERNEL_CACHE.get_or_load(build_skinny_gemv_bf16_cubin(m_unroll), dev_idx)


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
