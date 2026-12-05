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
import hashlib
import math
import struct
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import torch

from .codec_registry import (
    IMPLEMENTATION_PROFILES,
    RAD_FWHT64_BASIS,
    CostParams,
    ExecCodomain,
    ImplementationProfile,
    KernelScope,
    NoFeasiblePlanError,
    from_abi_id,
)
from .compiled_plan import ScopedWorkspaceOwner, ScopedWorkspacePlan, WorkspaceSlotSpec
from .sm120_assembler import AssembledCubin
from .sm120_block_split_sass import (
    BLOCK_SPLIT_SASS_MAX_K,
    BLOCK_SPLIT_THREADS_PER_CTA,
    BLOCK_SPLIT_TILED_ROWS,
    BLOCK_SPLIT_TILED_WARPS,
    BLOCK_SPLIT_WARPS_PER_CTA,
    block_split_smem_row_bytes,
    build_block_split_gemv_bf16_cubin,
    build_block_split_tiled_sass_cubin,
)
from .sm120_glue_sass import (
    GLUE_MAX_H,
    GLUE_THREADS_PER_CTA,
    build_dual_norm_post_ffn_bf16_cubin,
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
    MOE_SASS_SUPPORTED_ACTIVATIONS,
    MOE_SASS_THREADS_PER_CTA,
    MOE_SASS_WARPS_PER_CTA,
    build_moe_nvfp4_fc1_cubin,
    build_moe_nvfp4_fc2_reduce_cubin,
    moe_sass_smem_bytes,
)
from .sm120_nvrtc_runtime import (
    CUDA_SUCCESS as _CUDA_SUCCESS,
    CudaDriverBinding,
    find_library,
    pack_kernel_args,
)
from .vreg_verifier import KernelLaunchContract, KernelLaunchContractError

_CUDA_DRIVER: CudaDriverBinding | None = None
_LIBCUDART: ctypes.CDLL | None = None
_DRIVER_LOCK = threading.Lock()
_P2P_LOCK = threading.Lock()
_P2P_ACCESS_CACHE: dict[tuple[int, int], bool] = {}

_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704


def _get_cuda_driver() -> CudaDriverBinding:
    """Return the shared ``CudaDriverBinding`` singleton from ``sm120_nvrtc_runtime``."""
    global _CUDA_DRIVER
    if _CUDA_DRIVER is None:
        with _DRIVER_LOCK:
            if _CUDA_DRIVER is None:
                drv = CudaDriverBinding()
                lib = drv.lib
                if hasattr(lib, "cuGetErrorName"):
                    lib.cuGetErrorName.argtypes = [
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_char_p),
                    ]
                    lib.cuGetErrorName.restype = ctypes.c_int
                if hasattr(lib, "cuMemsetD8_v2"):
                    lib.cuMemsetD8_v2.argtypes = [
                        ctypes.c_uint64,
                        ctypes.c_ubyte,
                        ctypes.c_size_t,
                    ]
                    lib.cuMemsetD8_v2.restype = ctypes.c_int
                _CUDA_DRIVER = drv
    return _CUDA_DRIVER


def _get_libcuda() -> ctypes.CDLL:
    return _get_cuda_driver().lib


def _get_libcudart() -> ctypes.CDLL | None:
    global _LIBCUDART
    if _LIBCUDART is None:
        lib = find_library(
            "SM120_CUDART_LIB",
            ("libcudart.so", "libcudart.so.13", "libcudart.so.12"),
        )
        if lib is not None:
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
    return _LIBCUDART


def _check_cu(rc: int, op: str) -> None:
    if rc == _CUDA_SUCCESS:
        return
    lib = _get_libcuda()
    err_str = f"code={rc}"
    if hasattr(lib, "cuGetErrorName"):
        name = ctypes.c_char_p()
        lib.cuGetErrorName(rc, ctypes.byref(name))
        if name.value:
            err_str = name.value.decode()
    raise RuntimeError(f"CUDA Driver API {op} failed: {err_str} ({rc})")


def _current_ctx_id() -> int:
    ctx = ctypes.c_void_p()
    _check_cu(_get_libcuda().cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
    return int(ctx.value or 0)


def _ensure_cuda_ctx_id(device_index: int) -> int:
    """Ensure PyTorch has initialized a CUDA context on ``device_index`` and return its handle."""
    if not torch.cuda.is_initialized():
        torch.cuda.init()
    ctx_id = _current_ctx_id()
    if ctx_id == 0:
        _ = torch.empty(1, device=f"cuda:{device_index}")
        ctx_id = _current_ctx_id()
    return ctx_id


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


_PARAM_LAYOUT_TO_CTYPE: dict[str, str] = {"u64": "ptr", "u32": "u32", "f32": "f32"}


def _pack_assembled_params(
    assembled: AssembledCubin, param_values: Mapping[str, Any]
) -> list[ctypes._SimpleCData]:
    """Validate bounds and pack ``AssembledCubin.param_layout`` via ``pack_kernel_args``."""
    kinds: list[str] = []
    vals: list[Any] = []
    for p in assembled.param_layout.params:
        val = param_values[p.name]
        if p.kind == "u64":
            iv = int(val)
            if not (0 <= iv <= 0xFFFFFFFFFFFFFFFF):
                raise OverflowError(f"u64 param {p.name!r} out of range: {iv}")
            vals.append(iv)
        elif p.kind == "u32":
            iv = int(val)
            if not (0 <= iv <= 0xFFFFFFFF):
                raise OverflowError(f"u32 param {p.name!r} out of range: {iv}")
            vals.append(iv)
        elif p.kind == "f32":
            vals.append(float(val))
        else:
            raise ValueError(f"Unsupported param kind {p.kind!r}")
        kinds.append(_PARAM_LAYOUT_TO_CTYPE[p.kind])
    return pack_kernel_args(kinds, vals, label=assembled.name)


class Sm120KernelCache:
    """Thread-safe per-(cubin_sha256, name, device_index, cu_context) cache of loaded SM120 cubins.

    Delegates module loading, ``KernelLaunchContract`` enforcement, argument
    packing, and ``cuLaunchKernel`` to ``sm120_nvrtc_runtime.CudaDriverBinding``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str, int, int], LoadedKernel] = {}

    def get_or_load(self, assembled: AssembledCubin, device_index: int) -> LoadedKernel:
        with torch.cuda.device(device_index):
            ctx_id = _ensure_cuda_ctx_id(device_index)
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
                mod_h, fn_h = _get_cuda_driver().load_module_data(
                    assembled.cubin,
                    assembled.name,
                    smem_bytes=0,
                    use_ex=False,
                )
                loaded = LoadedKernel(
                    assembled=assembled,
                    module_handle=mod_h,
                    func_handle=fn_h,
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
        param_values: Mapping[str, Any],
        stream_ptr: int | None = None,
        smem_bytes: int = 0,
        *,
        ptr_addrs: Mapping[str, int] | None = None,
        shape_dims: Mapping[str, int] | None = None,
    ) -> None:
        if any(g <= 0 for g in grid) or any(b <= 0 for b in block):
            raise ValueError(f"Grid {grid} and block {block} dimensions must be positive")
        if assembled.required_block_dim is not None and block != assembled.required_block_dim:
            raise ValueError(
                f"Kernel {assembled.name!r} requires block={assembled.required_block_dim}, got {block}"
            )
        if assembled.launch_contract is not None:
            assembled.launch_contract.validate_launch(
                block_dim=block,
                smem_bytes=int(smem_bytes),
                ptr_addrs=ptr_addrs,
                shape_dims=shape_dims,
            )
        c_vals = _pack_assembled_params(assembled, param_values)
        # Keep the target device context current across lookup, stream query, AND launch!
        with torch.cuda.device(device_index):
            loaded = self.get_or_load(assembled, device_index)
            if stream_ptr is None:
                stream_ptr = int(torch.cuda.current_stream(device_index).cuda_stream)
            _get_cuda_driver().launch_kernel(
                loaded.func_handle,
                grid,
                block,
                c_vals,
                smem_bytes=int(smem_bytes),
                stream=int(stream_ptr),
                contract=assembled.launch_contract,
                ptr_addrs=ptr_addrs,
                shape_dims=shape_dims,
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
    _KERNEL_CACHE.get_or_load(build_dual_norm_post_ffn_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_dual_p2p_ar_norm_post_ffn_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_stage_dual_p2p_slot_bf16_cubin(), dev_idx)
    _KERNEL_CACHE.get_or_load(build_skinny_gemv_bf16_m1_coop_cubin(), dev_idx)
    for m_unroll in (1, 2, 3, 4):
        _KERNEL_CACHE.get_or_load(build_skinny_gemv_bf16_cubin(m_unroll), dev_idx)
        _KERNEL_CACHE.get_or_load(build_block_split_gemv_bf16_cubin(m_unroll), dev_idx)
    for rows in BLOCK_SPLIT_TILED_ROWS:
        for softcap in (0.0, 1.0):
            _KERNEL_CACHE.get_or_load(
                build_block_split_tiled_sass_cubin(rows, softcap), dev_idx
            )
    for act in MOE_SASS_SUPPORTED_ACTIVATIONS:
        _KERNEL_CACHE.get_or_load(build_moe_nvfp4_fc1_cubin(act), dev_idx)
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


def _is_valid_layer_scalar(t: torch.Tensor, expected_device: torch.device) -> bool:
    return (t.numel() == 0) or (
        t.is_cuda
        and t.device == expected_device
        and t.dtype in (torch.bfloat16, torch.float32)
        and t.numel() == 1
        and not t.is_neg()
        and not t.is_conj()
    )


def _is_valid_1d_bf16_weight(
    w: torch.Tensor, h_dim: int, expected_device: torch.device, *, optional: bool = False
) -> bool:
    if optional and w.numel() == 0:
        return True
    return (
        w.ndim == 1
        and int(w.shape[0]) == h_dim
        and _is_raw_bf16_launchable(w, expected_device=expected_device)
    )


def _can_p2p_peer(
    local_dev: torch.device,
    *peer_tensors: torch.Tensor,
    bidirectional: bool = False,
) -> tuple[bool, bool]:
    """Return ``(same_device, can_p2p)`` for one or more peer tensors on a common peer device."""
    peer_dev = peer_tensors[0].device
    same_dev = all(t.device == local_dev for t in peer_tensors)
    if same_dev:
        return True, True
    can_p2p = (
        local_dev.type == "cuda"
        and all(t.is_cuda and t.device == peer_dev for t in peer_tensors)
        and enable_p2p_peer_access(
            int(local_dev.index), int(peer_dev.index), bidirectional=bidirectional
        )
    )
    return False, can_p2p


def _alloc_post_ffn_outputs(
    shape: tuple[int, ...], has_next: bool, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    out_res = torch.empty(shape, dtype=dtype, device=device)
    out_next = (
        torch.empty(shape, dtype=dtype, device=device)
        if has_next
        else torch.empty((0,), dtype=dtype, device=device)
    )
    return out_res, out_next


def _post_ffn_common_params(
    residual: torch.Tensor,
    w_post: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next: torch.Tensor,
    out_res: torch.Tensor,
    out_next: torch.Tensor,
    h_dim: int,
    eps: float,
) -> dict[str, int]:
    has_scalar = layer_scalar.numel() > 0
    has_next = w_next.numel() > 0
    return {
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
    }


def _launch_with_peer_events(
    local_stream: torch.cuda.Stream,
    peer_tensors: Sequence[torch.Tensor],
    same_device: bool,
    launch_fn: Callable[[], None],
) -> None:
    """Bracket a P2P consumer kernel launch with cross-GPU producer-ready & consumer-done events."""
    peer_stream = None
    if not same_device:
        peer_stream = torch.cuda.current_stream(peer_tensors[0].device.index)
        ready_evt = torch.cuda.Event()
        ready_evt.record(peer_stream)
        local_stream.wait_event(ready_evt)
    launch_fn()
    if peer_stream is not None:
        for pt in peer_tensors:
            pt.record_stream(local_stream)
        done_evt = torch.cuda.Event()
        done_evt.record(local_stream)
        peer_stream.wait_event(done_evt)


def _launch_monotonic_spin_phases(
    cubin: AssembledCubin,
    dev_idx: int,
    m: int,
    base_params: Mapping[str, Any],
    stream_ptr: int,
    smem_bytes: int,
) -> None:
    """Launch 1-phase (M=1) or 3-phase (M>1) device-monotonic N_SLOTS=2 spin-poll kernel."""
    phases = ((1, 7),) if m == 1 else ((1, 1), (m, 2), (1, 4))
    for grid_m, pmask in phases:
        _KERNEL_CACHE.launch(
            cubin,
            dev_idx,
            grid=(grid_m, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={**base_params, "phase_mask": pmask},
            stream_ptr=stream_ptr,
            smem_bytes=smem_bytes,
        )


def _rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (
        xf
        * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        * weight.float()
    ).to(x.dtype)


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


_SOLVED_GEMM_CACHE: dict[tuple[Any, ...], Any] = {}
_SOLVED_GEMM_LOCK = threading.Lock()


def _run_sm120_solved_gemm(
    a: torch.Tensor, b: torch.Tensor | None, *, n: int, k: int,
    out: torch.Tensor | None = None, residual: torch.Tensor | None = None,
    softcap: float = 0.0, weight_codec: Any = None,
    codec_buffers: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Execute a compiled SM120 BF16 or CodecExpr GEMM via ``solver_dispatch.solve_and_lower``."""
    from .contract_ir import EpilogueSpec, MixedTensorDomain, TensorAtom, TensorContract
    from .hardware_model import RTX_5090_NODE
    from .sm120_jit_codegen import get_default_sm120_jit_cache
    from .sm120_tc_jit import get_default_sm120_tc_jit_cache
    from .solver_dispatch import solve_and_lower
    from .tile_monoid_ir import LoweringISA, lift_contract_to_tile_ir

    m, ni, ki, cap = int(a.shape[0]), int(n), int(k), float(softcap)
    dev_idx, has_res = int(a.device.index or 0), residual is not None
    cache_key = (m, ni, ki, has_res, cap, weight_codec)
    with _SOLVED_GEMM_LOCK:
        art = _SOLVED_GEMM_CACHE.get(cache_key)
        if art is None:
            dom = MixedTensorDomain.uniform(ki, TensorAtom.BF16)
            ec = TensorContract.from_matmul(
                (m, ki), (ni, ki), trans_b=True,
                epilogue=EpilogueSpec(scale=1.0, scale_b=1.0 if has_res else 0.0, softcap=cap),
                a_domain=dom, b_domain=dom,
            )
            prog = lift_contract_to_tile_ir(ec, out_domain=MixedTensorDomain.uniform(ni, TensorAtom.BF16))
            if weight_codec is not None:
                prog = replace(prog, weight_codec=weight_codec)
            art = _SOLVED_GEMM_CACHE[cache_key] = solve_and_lower(prog, RTX_5090_NODE)

    out_y = out if out is not None else torch.empty((m, ni), dtype=torch.bfloat16, device=a.device)
    stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    vals: dict[str, Any] = {"A": a, "O": out_y, "batch": 1, "M": m, "N": ni, "K": ki}
    if b is not None:
        vals["B"] = b
    if residual is not None:
        vals["residual"] = residual
    if codec_buffers:
        vals.update(codec_buffers)

    if art.isa is LoweringISA.SM120_TC_JIT_SPLITK:
        s1, s2 = art.cuda_sources
        tc_c = get_default_sm120_tc_jit_cache()
        ck1, ck2 = tc_c.get_or_compile(s1, device=dev_idx), tc_c.get_or_compile(s2, device=dev_idx)
        tc1 = dict(s1.tile_config)
        bm, bn, sk = int(tc1["bm"]), int(tc1["bn"]), int(tc1["split_k"])
        vals["Partial"] = torch.empty((sk, m, ni), dtype=torch.float32, device=a.device)
        ck1.launch(((ni + bn - 1) // bn, (m + bm - 1) // bm, sk), [vals[p] for p in s1.param_names], stream=stream_ptr)
        ck2.launch(((m * ni + 255) // 256, 1, 1), [vals[p] for p in s2.param_names], stream=stream_ptr)
    elif art.isa is LoweringISA.SM120_TC_JIT_UNSPLIT:
        s1 = art.cuda_sources[0]
        ck1 = get_default_sm120_tc_jit_cache().get_or_compile(s1, device=dev_idx)
        tc1 = dict(s1.tile_config)
        bm, bn = int(tc1["bm"]), int(tc1["bn"])
        ck1.launch(((ni + bn - 1) // bn, (m + bm - 1) // bm, 1), [vals[p] for p in s1.param_names], stream=stream_ptr)
    elif art.isa is LoweringISA.SM120_SIMT_JIT:
        s1 = art.cuda_sources[0]
        ck1 = get_default_sm120_jit_cache().get_or_compile(s1, device=dev_idx)
        tx, ty = max(1, int(s1.default_block[0])), max(1, int(s1.default_block[1]))
        ck1.launch(((ni + tx - 1) // tx, (m + ty - 1) // ty, 1), [vals[p] for p in s1.param_names], stream=stream_ptr)
    else:
        raise KernelLaunchContractError(f"Unsupported SM120 solved GEMM ISA {art.isa!r} for M={m}, N={ni}, K={ki}")
    return out_y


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

    if is_sm120_cuda_device(x.device):
        if (
            weight.device != x.device
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
        ):
            raise KernelLaunchContractError(
                "SM120 skinny_gemv_bf16 requires same-device SM120 CUDA BF16 tensors; "
                "refusing silent eager PyTorch fallback."
            )
        x2 = x.reshape(m, k) if x.is_contiguous() else x.contiguous().reshape(m, k)
        w2 = weight if weight.is_contiguous() else weight.contiguous()
        return _run_sm120_solved_gemm(x2, w2, n=n, k=k).reshape(out_shape)

    raise KernelLaunchContractError(
        f"SM120 skinny_gemv_bf16 requires SM120 CUDA BF16 tensors (got {x.device}, {x.dtype}); "
        "refusing silent eager PyTorch fallback."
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

    same_device, can_p2p = _can_p2p_peer(local_x.device, peer_x, bidirectional=False)
    if (
        can_p2p
        and local_x.shape == peer_x.shape == residual.shape
        and is_sm120_cuda_device(local_x.device)
        and (h % 8) == 0
        and _is_valid_1d_bf16_weight(weight, h, local_x.device)
        and _is_raw_bf16_launchable(local_x, expected_device=local_x.device)
        and _is_raw_bf16_launchable(peer_x, expected_device=peer_x.device)
        and _is_raw_bf16_launchable(residual, expected_device=local_x.device)
    ):
        lx2 = local_x.reshape(m, h)
        px2 = peer_x.reshape(m, h)
        r2 = residual.reshape(m, h)
        out_y = torch.empty((m, h), dtype=torch.bfloat16, device=local_x.device)
        out_res = torch.empty((m, h), dtype=torch.bfloat16, device=local_x.device)
        dev_idx = local_x.device.index
        local_stream = torch.cuda.current_stream(dev_idx)
        _launch_with_peer_events(
            local_stream,
            (peer_x,),
            same_device,
            lambda: _KERNEL_CACHE.launch(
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
            ),
        )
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


def _block_split_buffers_ok(
    x2d: torch.Tensor,
    perm: torch.Tensor,
    w_fp4: torch.Tensor,
    w_fp4_sf: torch.Tensor,
    w_fp4_inv_gscale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_scale: torch.Tensor,
    w_hp: torch.Tensor,
    bias: torch.Tensor,
    k_fp4: int,
    k_fp8: int,
    k_hp: int,
    out_features: int,
) -> bool:
    k_total = x2d.shape[-1]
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
    return (
        _is_raw_bf16_launchable(x2d, expected_device=dev, align_bytes=2)
        and perm_ok
        and fp4_ok
        and fp8_ok
        and hp_ok
        and bias_ok
    )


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
    dynamic_max_tiled_m: int | None = None,
) -> torch.Tensor:
    """Single-launch SM120 literal-SASS BlockSplit GEMV (M=1..4) with CUTLASS fallback."""
    orig_shape = x.shape[:-1]
    k_total = int(x.shape[-1])
    x2d = x.reshape(-1, k_total)
    m = int(x2d.shape[0])
    if (
        1 <= m <= 4
        and mid_codec_id == -1
        and k_total <= BLOCK_SPLIT_SASS_MAX_K
        and (k_fp4 % 64) == 0
        and (k_fp8 % 16) == 0
        and (k_hp % 8) == 0
        and (k_fp4 + k_fp8 + k_hp) == k_total
        and is_sm120_cuda_device(x2d.device)
        and _block_split_buffers_ok(
            x2d,
            perm,
            w_fp4,
            w_fp4_sf,
            w_fp4_inv_gscale,
            w_fp8,
            w_fp8_scale,
            w_hp,
            bias,
            k_fp4,
            k_fp8,
            k_hp,
            out_features,
        )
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

    args = (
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
    if (
        dynamic_max_tiled_m is not None
        and x.is_contiguous()
        and k_total > BLOCK_SPLIT_SASS_MAX_K
        and block_split_tiled_shape_supported(k_total, k_fp4, k_fp8, k_hp, out_features)
        and 1 <= m <= min(dynamic_max_tiled_m, 8)
        and mid_codec_id == -1
    ):
        return block_split_tiled_bf16(*args)
    return torch.ops.sm120.block_split_linear(*args)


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
    dynamic_max_tiled_m: int | None = None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], out_features), dtype=torch.bfloat16)


BLOCK_SPLIT_TILED_MAX_M = 16
BLOCK_SPLIT_TC_MAX_M = 48
BLOCK_SPLIT_MAX_N = 262144

_TC_WCODEC_PROFILE = IMPLEMENTATION_PROFILES["sm120_tc_wcodec_gemm_s8_v1"]
TILED_BLOCK_SPLIT = ImplementationProfile(
    recipe_id="sm120_tc_block_split_tiled_v1",
    target="sm120_rtx5090",
    backend_kind="sm120_certified_tc_cuda",
    scope=KernelScope.LINEAR_GEMM,
    admitted_pairs=(
        ("nvfp4_w_v1", ExecCodomain.MPP_F16),
        ("fp8_e4m3fn_rowwise", ExecCodomain.MPP_F16),
        ("bf16", ExecCodomain.MPP_F16),
        *_TC_WCODEC_PROFILE.admitted_pairs,
    ),
    accepted_input_dtypes=("bf16",),
    m_range=(BLOCK_SPLIT_TILED_MAX_M + 1, BLOCK_SPLIT_TC_MAX_M),
    supports_softcap=True,
    cudagraph_safe=True,
    cost=CostParams(peak_tflops=190.0, bw_gBps=1790.0, alpha_us=3.5),
)


def block_split_tiled_shape_supported(
    k: int, k_fp4: int, k_mid: int, k_hp: int, n: int
) -> bool:
    return (
        0 < k <= (1 << 31) - 256
        and 0 < n <= BLOCK_SPLIT_MAX_N
        and min(k_fp4, k_mid, k_hp) >= 0
        and k == k_fp4 + k_mid + k_hp
        and k_fp4 % 64 == k_mid % 16 == 0
    )


def select_block_split_tc_profile(
    m: int, n: int, k_fp4: int, k_mid: int, k_hp: int, mid_codec_id: int
) -> ImplementationProfile | None:
    """Admit only geometries and codec/codomain pairs served by the native ABI."""
    m_lo, m_hi = TILED_BLOCK_SPLIT.m_range
    if not m_lo <= m <= m_hi or (k_fp4 and n % 32) or (k_mid and n % 16) or k_hp % 8:
        return None
    if mid_codec_id == -1:
        return TILED_BLOCK_SPLIT
    if not 0 < k_mid <= 12224 or k_mid % 64 or mid_codec_id < 0:
        return None
    try:
        definition = from_abi_id(mid_codec_id, "sm120_wcodec_cu")
    except ValueError:
        return None
    pair = (definition.canonical_id, ExecCodomain.MPP_I8)
    return TILED_BLOCK_SPLIT if pair in _TC_WCODEC_PROFILE.admitted_pairs else None


@lru_cache(maxsize=128)
def _block_split_tc_workspace(
    m: int, n: int, k_fp4: int, k_mid: int, k_hp: int, wcodec: bool, softcap: bool
) -> ScopedWorkspacePlan:
    sizes = {
        "bulk": m * k_fp4 // 2,
        "bulk_scale": 128 * k_fp4 // 16,
        "mid": m * k_mid * 2,
        "mid_quant": m * k_mid,
        "mid_scale": m * 4 if k_mid else 0,
        "mid_amax": m * 4 if k_mid and not wcodec else 0,
        "hp": m * k_hp * 2,
        "mid_output": m * n * 2 if k_fp4 and k_mid and not wcodec else 0,
        "softcap": m * n * 4 if softcap else 0,
    }
    offset = 0
    slots: list[WorkspaceSlotSpec] = []
    for name, size in sizes.items():
        if size:
            offset = (offset + 255) & ~255
            slots.append(
                WorkspaceSlotSpec(len(slots), offset, size, value_names=(name,))
            )
            offset += size
    return ScopedWorkspacePlan(
        scope_id=TILED_BLOCK_SPLIT.recipe_id,
        stream_key="current",
        capture_safe=True,
        total_bytes=offset,
        slots=tuple(slots),
    )


def block_split_wire_packet_bytes(k_mid: int, wire_codec_id: int) -> int:
    definition = from_abi_id(wire_codec_id, "sm120_wcodec_wire_cu")
    return k_mid // definition.block_elems * definition.block_bytes


def _run_block_split_tc(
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
    k_mid: int,
    k_hp: int,
    mid_codec_id: int,
    y: torch.Tensor,
    softcap: float,
    wire_packet: torch.Tensor | None,
    wire_codec_id: int,
) -> None:
    from vllm.v1.attention.ops.sm120_block_matmul import _get_split_lib, _get_wcodec_lib

    m, k = x.shape
    n = y.shape[1]
    wcodec = mid_codec_id >= 0
    plan = _block_split_tc_workspace(m, n, k_fp4, k_mid, k_hp, wcodec, softcap > 0)
    owner = ScopedWorkspaceOwner()
    views = owner.slot_views(
        plan, device=x.device, stream_key=owner.default_stream_key(x.device)
    )
    scratch = {slot.value_names[0]: views[slot.slot_id] for slot in plan.slots}

    def ptr(name: str) -> int:
        return scratch[name].data_ptr() if name in scratch else 0

    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    if wire_packet is None or k_fp4 or k_hp:
        lib = _get_split_lib()
        args = (
            ptr("mid"),
            0 if wcodec else ptr("mid_quant"),
            0,
            ptr("hp"),
            ptr("mid_amax"),
            ptr("mid_scale"),
            m,
            k,
            k_fp4,
            k_mid,
            k_hp,
            stream,
        )
        if k_fp4:
            rc = lib.sm120_block_split_rowwise_direct_fp4_bf16(
                x.data_ptr(),
                perm.data_ptr(),
                ptr("bulk"),
                ptr("bulk_scale"),
                w_fp4_inv_gscale.data_ptr(),
                *args,
            )
        else:
            rc = lib.sm120_block_split_rowwise_bf16(
                x.data_ptr(), perm.data_ptr(), 0, *args
            )
        if rc:
            raise RuntimeError(f"SM120 BlockSplit preparation failed (rc={rc})")

    if k_fp4:
        torch.ops._C.cutlass_scaled_fp4_mm(
            y,
            scratch["bulk"].view(m, k_fp4 // 2),
            w_fp4,
            scratch["bulk_scale"].view(torch.float8_e4m3fn).view(128, k_fp4 // 16),
            w_fp4_sf.view(torch.float8_e4m3fn).view(-1, k_fp4 // 16),
            w_fp4_inv_gscale.view(-1)[1:2],
        )

    if wcodec:
        wlib = _get_wcodec_lib()
        if wire_packet is None:
            rc = wlib.sm120_act_fwht64_quant_s8_bf16(
                ptr("mid"),
                ptr("mid_quant"),
                ptr("mid_scale"),
                m,
                k_mid,
                stream,
            )
        else:
            rc = wlib.sm120_wire_had64_pkt_to_s8(
                wire_codec_id,
                wire_packet.data_ptr(),
                ptr("mid_quant"),
                ptr("mid_scale"),
                m,
                k_mid,
                stream,
            )
        if rc:
            raise RuntimeError(f"SM120 BlockSplit mid quantization failed (rc={rc})")
        rc = wlib.sm120_wcodec_gemm_s8(
            mid_codec_id,
            int(k_fp4 > 0),
            ptr("mid_quant"),
            ptr("mid_scale"),
            w_mid_codec_data.data_ptr(),
            w_mid_codec_scale.data_ptr(),
            y.data_ptr(),
            m,
            n,
            k_mid,
            stream,
        )
        if rc:
            raise RuntimeError(f"SM120 BlockSplit wcodec GEMM failed (rc={rc})")
    elif k_mid:
        y_mid = scratch["mid_output"].view(torch.bfloat16).view(m, n) if k_fp4 else y
        torch.ops.aten._scaled_mm.out(
            scratch["mid_quant"].view(torch.float8_e4m3fn).view(m, k_mid),
            w_fp8.t(),
            scratch["mid_scale"].view(torch.float32).view(m, 1),
            w_fp8_scale.view(1, n),
            out_dtype=torch.bfloat16,
            out=y_mid,
        )
        if k_fp4:
            y.add_(y_mid)

    if k_hp:
        hp = scratch["hp"].view(torch.bfloat16).view(m, k_hp)
        _run_sm120_solved_gemm(
            hp,
            w_hp,
            n=n,
            k=k_hp,
            out=y,
            residual=y if (k_fp4 or k_mid) else None,
        )
    if bias.numel():
        y.add_(bias.view(n))
    if softcap:
        scores = scratch["softcap"].view(torch.float32).view(m, n)
        scores.copy_(y)
        scores.div_(softcap).tanh_().mul_(softcap)
        y.copy_(scores)


def _ref_block_split_tiled(
    x: torch.Tensor,
    perm: torch.Tensor,
    w_fp4: torch.Tensor,
    w_fp4_sf: torch.Tensor,
    w_fp4_inv_gscale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_scale: torch.Tensor,
    w_hp: torch.Tensor,
    bias: torch.Tensor,
    k_fp4: int,
    k_mid: int,
    k_hp: int,
    n: int,
    softcap: float,
) -> torch.Tensor:
    act = x.index_select(-1, perm.long()).float()
    y = act.new_zeros((*act.shape[:-1], n))
    if k_fp4:
        mask = RAD_FWHT64_BASIS.rad_sign_mask
        signs = act.new_tensor([2 * ((mask >> i) & 1) - 1 for i in range(64)])
        bulk = act[..., :k_fp4].unflatten(-1, (-1, 64)) * signs
        for stride in (1, 2, 4, 8, 16, 32):
            lo, hi = bulk.reshape(*bulk.shape[:-1], -1, 2, stride).unbind(-2)
            bulk = torch.stack((lo + hi, lo - hi), dim=-2).flatten(-3)
        bulk = (bulk.flatten(-2) * 0.125).to(torch.bfloat16).float()

        lut = act.new_tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )
        weights = lut[torch.stack((w_fp4 & 15, w_fp4 >> 4), dim=-1).long()].flatten(1)
        rows = torch.arange(n)[:, None]
        blocks = torch.arange(k_fp4 // 64)[None, :]
        sf_offset = ((rows // 128) * (k_fp4 // 64) + blocks) * 512
        sf_offset += (rows % 32) * 16 + ((rows % 128) // 32) * 4
        sf_bytes = w_fp4_sf.view(torch.uint8).flatten()
        sf = sf_bytes[sf_offset[..., None] + torch.arange(4)]
        sf = (
            sf.view(torch.float8_e4m3fn).float().flatten(1).repeat_interleave(16, dim=1)
        )
        y.add_((bulk @ (weights * sf).t()) * w_fp4_inv_gscale.flatten()[:2].prod())
    if k_mid:
        mid = act[..., k_fp4 : k_fp4 + k_mid] @ w_fp8.float().t()
        y.add_(mid * w_fp8_scale.reshape(n))
    if k_hp:
        y.add_(act[..., -k_hp:] @ w_hp.float().t())
    if bias.numel():
        y.add_(bias.reshape(n))
    if softcap:
        y.div_(softcap).tanh_().mul_(softcap)
    return y.to(torch.bfloat16)


@torch.library.custom_op("vllm_sasser::block_split_tiled_bf16", mutates_args=())
def block_split_tiled_bf16(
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
    softcap: float = 0.0,
    wire_packet: torch.Tensor | None = None,
    wire_codec_id: int = 0,
) -> torch.Tensor:
    """Run literal SASS at M<=16 and the scoped tensor-core recipe at M=17..48."""
    k = x.shape[-1]
    m = math.prod(x.shape[:-1])
    tc_profile = select_block_split_tc_profile(
        m, out_features, k_fp4, k_fp8, k_hp, mid_codec_id
    )
    if (
        x.dtype != torch.bfloat16
        or not 1 <= m <= BLOCK_SPLIT_TC_MAX_M
        or not block_split_tiled_shape_supported(k, k_fp4, k_fp8, k_hp, out_features)
        or not valid_block_split_softcap(softcap)
    ):
        raise NoFeasiblePlanError(
            "Unsupported tiled BlockSplit shape, dtype or softcap"
        )
    if x.device.type == "cpu" and mid_codec_id == -1 and wire_packet is None:
        return _ref_block_split_tiled(
            x,
            perm,
            w_fp4,
            w_fp4_sf,
            w_fp4_inv_gscale,
            w_fp8,
            w_fp8_scale,
            w_hp,
            bias,
            k_fp4,
            k_fp8,
            k_hp,
            out_features,
            softcap,
        )
    if not x.is_contiguous() or not is_sm120_cuda_device(x.device):
        raise NoFeasiblePlanError(
            "Tiled BlockSplit requires contiguous SM120 BF16 input"
        )
    if bias.numel() and tuple(bias.shape) not in ((out_features,), (1, out_features)):
        raise NoFeasiblePlanError("Tiled BlockSplit requires a per-column bias")
    x2d = x.view(m, k)
    if not _block_split_buffers_ok(
        x2d,
        perm,
        w_fp4,
        w_fp4_sf,
        w_fp4_inv_gscale,
        w_fp8,
        w_fp8_scale,
        w_hp,
        bias,
        k_fp4,
        k_fp8 if mid_codec_id == -1 else 0,
        k_hp,
        out_features,
    ):
        raise NoFeasiblePlanError("Unsupported tiled BlockSplit buffer layout")
    if wire_packet is not None and (
        mid_codec_id < 0
        or wire_codec_id not in (1, 2, 3)
        or wire_packet.dtype != torch.uint8
        or wire_packet.device != x.device
        or not wire_packet.is_contiguous()
        or wire_packet.data_ptr() % 4
        or wire_packet.numel()
        != m * block_split_wire_packet_bytes(k_fp8, wire_codec_id)
    ):
        raise NoFeasiblePlanError("Unsupported tiled BlockSplit wire packet layout")
    if m <= BLOCK_SPLIT_TILED_MAX_M:
        if mid_codec_id != -1:
            raise NoFeasiblePlanError("Tiled BlockSplit SASS requires an FP8 mid tier")
        rows = next(r for r in BLOCK_SPLIT_TILED_ROWS if r >= min(8, m))
        cubin = build_block_split_tiled_sass_cubin(rows, float(softcap > 0))
        y = x.new_empty((m, out_features))
        params: dict[str, int | float] = {
            "p_x": x.data_ptr(),
            "p_perm": perm.data_ptr(),
            "p_y": y.data_ptr(),
            "p_w_fp4": w_fp4.data_ptr(),
            "p_w_fp4_sf": w_fp4_sf.data_ptr(),
            "p_w_fp4_inv_gscale": w_fp4_inv_gscale.data_ptr(),
            "p_w_fp8": w_fp8.data_ptr(),
            "p_w_fp8_scale": w_fp8_scale.data_ptr(),
            "p_w_hp": w_hp.data_ptr(),
            "p_bias": bias.data_ptr(),
            "n_out": out_features,
            "k_fp4": k_fp4,
            "k_fp8": k_fp8,
            "k_hp": k_hp,
            "k_total": k,
            "m": m,
            "has_bias": int(bias.numel() > 0),
        }
        if softcap:
            params.update(softcap=softcap, inv_softcap=1.0 / softcap)
        device_index = x.device.index
        assert device_index is not None
        _KERNEL_CACHE.launch(
            cubin,
            device_index,
            grid=(
                (out_features + BLOCK_SPLIT_TILED_WARPS - 1) // BLOCK_SPLIT_TILED_WARPS,
                (m + rows - 1) // rows,
                1,
            ),
            block=(BLOCK_SPLIT_TILED_WARPS * 32, 1, 1),
            param_values=params,
        )
    else:
        if tc_profile is None:
            raise NoFeasiblePlanError(
                "No certified SM120 tensor-core BlockSplit recipe"
            )
        if mid_codec_id >= 0:
            payload = (32, 0, 48, 64)[mid_codec_id]
            blocks = k_fp8 // 64
            if (
                w_mid_codec_data.dtype != torch.uint8
                or w_mid_codec_data.shape != (out_features, blocks, payload)
                or w_mid_codec_scale.dtype != torch.float16
                or w_mid_codec_scale.shape != (out_features, blocks)
                or any(
                    t.device != x.device or not t.is_contiguous() or t.data_ptr() % 4
                    for t in (w_mid_codec_data, w_mid_codec_scale)
                )
            ):
                raise NoFeasiblePlanError("Unsupported SM120 wcodec weight layout")
        y = x.new_empty((m, out_features))
        with torch.cuda.device(x.device):
            _run_block_split_tc(
                x2d,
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
                y,
                softcap,
                wire_packet,
                wire_codec_id,
            )
    return y.view(*x.shape[:-1], out_features)


def valid_block_split_softcap(softcap: float) -> bool:
    return softcap == 0.0 or 2.0**-126 <= softcap <= 2.0**127


@block_split_tiled_bf16.register_fake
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
    softcap: float = 0.0,
    wire_packet: torch.Tensor | None = None,
    wire_codec_id: int = 0,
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
    activation: str = "gelu_tanh",
) -> torch.Tensor:
    """Two-kernel SM120 literal-SASS NVFP4 MoE (FC1+gated act + FC2+Reduce)."""
    fc1_cubin = build_moe_nvfp4_fc1_cubin(activation)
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
        fc1_cubin,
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
    activation: str = "gelu_tanh",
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
    y_norm = sf * torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * w_post.float()
    y_sum = y_norm + residual.float()
    if has_scalar:
        y_sum = y_sum * layer_scalar.float()
    out_res = y_sum.to(h1.dtype).contiguous()
    out_next = (
        _rms_norm_bf16(out_res, w_next, eps).contiguous()
        if has_next
        else torch.empty((0,), dtype=h1.dtype, device=h1.device)
    )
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
    n1 = _rms_norm_bf16(x1, w1, eps)
    n2 = _rms_norm_bf16(x2, w2, eps)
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
    if m == 0 or h_dim == 0:
        return _alloc_post_ffn_outputs(tuple(orig_shape), has_next, h1.dtype, h1.device)

    dev = h1.device
    if (
        is_sm120_cuda_device(dev)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and h1.shape == h2.shape == residual.shape
        and _is_raw_bf16_launchable(h1, expected_device=dev)
        and _is_raw_bf16_launchable(h2, expected_device=dev)
        and _is_raw_bf16_launchable(residual, expected_device=dev)
        and _is_valid_1d_bf16_weight(w_post, h_dim, dev)
        and _is_valid_layer_scalar(layer_scalar, dev)
        and _is_valid_1d_bf16_weight(w_next, h_dim, dev, optional=True)
    ):
        out_res, out_next = _alloc_post_ffn_outputs((m, h_dim), has_next, torch.bfloat16, dev)
        _KERNEL_CACHE.launch(
            build_post_ffn_fused_chain_bf16_cubin(),
            dev.index,
            grid=(m, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_h1": h1.data_ptr(),
                "p_h2": h2.data_ptr(),
                **_post_ffn_common_params(
                    residual, w_post, layer_scalar, w_next, out_res, out_next, h_dim, eps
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
    _launch_monotonic_spin_phases(
        cubin, dev_idx, m, base_params, stream_ptr, post_ffn_chain_smem_bytes(h_dim)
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
    if m == 0 or h_dim == 0:
        return _alloc_post_ffn_outputs(tuple(orig_shape), has_next, residual.dtype, residual.device)

    dev = residual.device
    peer_dev = h1_peer.device
    same_device, can_p2p = _can_p2p_peer(dev, h1_peer, h2_peer, bidirectional=False)
    if (
        can_p2p
        and is_sm120_cuda_device(dev)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and h1_local.shape == h1_peer.shape == h2_local.shape == h2_peer.shape == orig_shape
        and _is_raw_bf16_launchable(h1_local, expected_device=dev)
        and _is_raw_bf16_launchable(h2_local, expected_device=dev)
        and _is_raw_bf16_launchable(h1_peer, expected_device=peer_dev)
        and _is_raw_bf16_launchable(h2_peer, expected_device=peer_dev)
        and _is_raw_bf16_launchable(residual, expected_device=dev)
        and _is_valid_1d_bf16_weight(w1, h_dim, dev)
        and _is_valid_1d_bf16_weight(w2, h_dim, dev)
        and _is_valid_1d_bf16_weight(w_post, h_dim, dev)
        and _is_valid_layer_scalar(layer_scalar, dev)
        and _is_valid_1d_bf16_weight(w_next, h_dim, dev, optional=True)
    ):
        out_res, out_next = _alloc_post_ffn_outputs((m, h_dim), has_next, torch.bfloat16, dev)
        local_stream = torch.cuda.current_stream(dev.index)
        _launch_with_peer_events(
            local_stream,
            (h1_peer, h2_peer),
            same_device,
            lambda: _KERNEL_CACHE.launch(
                build_dual_p2p_ar_norm_post_ffn_bf16_cubin(),
                dev.index,
                grid=(m, 1, 1),
                block=(GLUE_THREADS_PER_CTA, 1, 1),
                param_values={
                    "p_h1_local": h1_local.data_ptr(),
                    "p_h1_peer": h1_peer.data_ptr(),
                    "p_h2_local": h2_local.data_ptr(),
                    "p_h2_peer": h2_peer.data_ptr(),
                    "p_w1": w1.data_ptr(),
                    "p_w2": w2.data_ptr(),
                    **_post_ffn_common_params(
                        residual, w_post, layer_scalar, w_next, out_res, out_next, h_dim, eps
                    ),
                },
                stream_ptr=int(local_stream.cuda_stream),
                smem_bytes=dual_p2p_smem_bytes(h_dim),
            ),
        )
        return (
            out_res.reshape(orig_shape),
            out_next.reshape(orig_shape) if has_next else out_next,
        )

    return _ref_dual_p2p_ar_norm_post_ffn(
        h1_local, h1_peer, h2_local, h2_peer, residual, w1, w2, w_post, layer_scalar, w_next, eps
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
    if m == 0 or h_dim == 0:
        return _alloc_post_ffn_outputs(tuple(orig_shape), has_next, residual.dtype, residual.device)

    s1_ok, slot_stride_1 = _resolve_slot_tensors(h1_local, h1_peer, residual)
    s2_ok, slot_stride_2 = _resolve_slot_tensors(h2_local, h2_peer, residual)
    dev = residual.device
    peer_dev = h1_peer.device
    _, can_p2p = _can_p2p_peer(dev, h1_peer, h2_peer, bidirectional=True)
    if not (
        can_p2p
        and s1_ok
        and s2_ok
        and slot_stride_1 == slot_stride_2
        and is_sm120_cuda_device(dev)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and _is_raw_bf16_launchable(h1_local, expected_device=dev)
        and _is_raw_bf16_launchable(h2_local, expected_device=dev)
        and _is_raw_bf16_launchable(h1_peer, expected_device=peer_dev)
        and _is_raw_bf16_launchable(h2_peer, expected_device=peer_dev)
        and _is_raw_bf16_launchable(residual, expected_device=dev)
        and _is_valid_1d_bf16_weight(w1, h_dim, dev)
        and _is_valid_1d_bf16_weight(w2, h_dim, dev)
        and _is_valid_1d_bf16_weight(w_post, h_dim, dev)
        and _is_valid_layer_scalar(layer_scalar, dev)
        and _is_valid_1d_bf16_weight(w_next, h_dim, dev, optional=True)
        and _is_valid_int32_flag(local_gen, expected_device=dev, min_numel=1)
        and _is_valid_int32_flag(local_pub_flag, expected_device=dev, min_numel=2)
        and _is_valid_int32_flag(peer_pub_flag, expected_device=peer_dev, min_numel=2)
        and _is_valid_int32_flag(local_retire_flag, expected_device=dev, min_numel=2)
        and _is_valid_int32_flag(peer_retire_flag, expected_device=peer_dev, min_numel=2)
    ):
        raise ValueError(
            "dual_p2p_ar_norm_post_ffn_spin_bf16 requires SM120 P2P-enabled "
            "contiguous 16B-aligned BF16 tensors with H%8==0, H<=8192, int32 "
            "local_gen[1], and N_SLOTS=2 pub/retire flags."
        )

    out_res, out_next = _alloc_post_ffn_outputs((m, h_dim), has_next, torch.bfloat16, dev)
    base_params = {
        "p_h1_local": h1_local.data_ptr(),
        "p_h1_peer": h1_peer.data_ptr(),
        "p_h2_local": h2_local.data_ptr(),
        "p_h2_peer": h2_peer.data_ptr(),
        "p_w1": w1.data_ptr(),
        "p_w2": w2.data_ptr(),
        "p_local_gen": local_gen.data_ptr(),
        "p_local_pub_flag": local_pub_flag.data_ptr(),
        "p_peer_pub_flag": peer_pub_flag.data_ptr(),
        "p_local_retire_flag": local_retire_flag.data_ptr(),
        "p_peer_retire_flag": peer_retire_flag.data_ptr(),
        "slot_stride_bytes": slot_stride_1,
        **_post_ffn_common_params(
            residual, w_post, layer_scalar, w_next, out_res, out_next, h_dim, eps
        ),
    }
    _launch_monotonic_spin_phases(
        build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin(),
        dev.index,
        m,
        base_params,
        int(torch.cuda.current_stream(dev.index).cuda_stream),
        dual_p2p_smem_bytes(h_dim),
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
        pg = getattr(group, "cpu_group", None) or getattr(ca, "group", None)
        slot_bytes = max(int(payload_bytes), 8 * 1024 * 1024)
        # Rank-owned uncached 64B flags: [pub0, pub1, retire0, retire1]
        flags_ptrs = ca.create_shared_buffer(64, group=pg, uncached=True)
        # Peer-accessible 2-slot ping-pong staging buffers for (h1, h2)
        h1_ptrs = ca.create_shared_buffer(2 * slot_bytes, group=pg)
        h2_ptrs = ca.create_shared_buffer(2 * slot_bytes, group=pg)
        rank = int(ca.rank)
        local_gen = torch.zeros((1,), dtype=torch.int32, device=dev)
        # Explicitly zero rank's own 64B flag segment and barrier before peers observe it.
        with torch.cuda.device(dev):
            _check_cu(
                _get_libcuda().cuMemsetD8_v2(
                    ctypes.c_uint64(int(flags_ptrs[rank])),
                    ctypes.c_ubyte(0),
                    ctypes.c_size_t(64),
                ),
                "cuMemsetD8_v2(dual_p2p_flags)",
            )
            torch.cuda.synchronize(dev)
        if pg is not None and torch.distributed.is_initialized():
            torch.distributed.barrier(group=pg)
        ws = _DualP2PGroupWorkspace(
            rank=rank,
            dev_idx=int(dev.index),
            slot_bytes=slot_bytes,
            local_gen=local_gen,
            flags_ptrs=[int(p) for p in flags_ptrs],
            h1_stage_ptrs=[int(p) for p in h1_ptrs],
            h2_stage_ptrs=[int(p) for p in h2_ptrs],
        )
        group._sm120_sasser_dual_p2p_ws = ws
        return ws
    except Exception as exc:
        import warnings

        warnings.warn(
            f"SM120 dual-P2P spin-poll workspace init failed; falling back to "
            f"packed group AllReduce + SASS chain: {exc!r}",
            RuntimeWarning,
            stacklevel=2,
        )
        group._sm120_sasser_dual_p2p_ws = False
        return None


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
    if m == 0 or h_dim == 0:
        return _alloc_post_ffn_outputs(tuple(orig_shape), has_next, residual.dtype, residual.device)

    dev = residual.device
    payload_bytes = m * h_dim * 2
    can_sass_spin = (
        is_sm120_cuda_device(dev)
        and (h_dim % 8) == 0
        and h_dim <= GLUE_MAX_H
        and h1.shape == h2.shape == orig_shape
        and _is_raw_bf16_launchable(h1, expected_device=dev)
        and _is_raw_bf16_launchable(h2, expected_device=dev)
        and _is_raw_bf16_launchable(residual, expected_device=dev)
        and _is_valid_1d_bf16_weight(w1, h_dim, dev)
        and _is_valid_1d_bf16_weight(w2, h_dim, dev)
        and _is_valid_1d_bf16_weight(w_post, h_dim, dev)
        and _is_valid_layer_scalar(layer_scalar, dev)
        and _is_valid_1d_bf16_weight(w_next, h_dim, dev, optional=True)
    )
    ws = (
        _maybe_get_dual_p2p_workspace(group, dev, payload_bytes)
        if (can_sass_spin and m == 1)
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
        out_res, out_next = _alloc_post_ffn_outputs((m, h_dim), has_next, torch.bfloat16, dev)
        _KERNEL_CACHE.launch(
            build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin(),
            dev.index,
            grid=(1, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_h1_local": ws.h1_stage_ptrs[rank],
                "p_h1_peer": ws.h1_stage_ptrs[peer],
                "p_h2_local": ws.h2_stage_ptrs[rank],
                "p_h2_peer": ws.h2_stage_ptrs[peer],
                "p_w1": w1.data_ptr(),
                "p_w2": w2.data_ptr(),
                "p_local_gen": ws.local_gen.data_ptr(),
                "p_local_pub_flag": ws.flags_ptrs[rank],
                "p_peer_pub_flag": ws.flags_ptrs[peer],
                "p_local_retire_flag": ws.flags_ptrs[rank] + 8,
                "p_peer_retire_flag": ws.flags_ptrs[peer] + 8,
                "slot_stride_bytes": payload_bytes,
                "phase_mask": 7,
                **_post_ffn_common_params(
                    residual, w_post, layer_scalar, w_next, out_res, out_next, h_dim, eps
                ),
            },
            stream_ptr=stream_ptr,
            smem_bytes=dual_p2p_smem_bytes(h_dim),
        )
        return (
            out_res.reshape(orig_shape),
            out_next.reshape(orig_shape) if has_next else out_next,
        )

    # Coalesced packed collective (cuts AR barriers in half) + single-launch SM120 dual-norm+post-FFN SASS.
    if group.world_size == 1:
        h1_ar, h2_ar = h1, h2
    else:
        packed = torch.stack((h1, h2), dim=0)
        packed_ar = group._all_reduce_out_place(packed)
        h1_ar, h2_ar = packed_ar[0], packed_ar[1]

    if can_sass_spin and _is_raw_bf16_launchable(h1_ar, expected_device=dev) and _is_raw_bf16_launchable(h2_ar, expected_device=dev):
        stream_ptr = int(torch.cuda.current_stream(dev.index).cuda_stream)
        out_res, out_next = _alloc_post_ffn_outputs((m, h_dim), has_next, torch.bfloat16, dev)
        _KERNEL_CACHE.launch(
            build_dual_norm_post_ffn_bf16_cubin(),
            dev.index,
            grid=(m, 1, 1),
            block=(GLUE_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_h1_local": h1_ar.data_ptr(),
                "p_h2_local": h2_ar.data_ptr(),
                "p_w1": w1.data_ptr(),
                "p_w2": w2.data_ptr(),
                **_post_ffn_common_params(
                    residual, w_post, layer_scalar, w_next, out_res, out_next, h_dim, eps
                ),
            },
            stream_ptr=stream_ptr,
            smem_bytes=dual_p2p_smem_bytes(h_dim),
        )
        return (
            out_res.reshape(orig_shape),
            out_next.reshape(orig_shape) if has_next else out_next,
        )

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


# ---------------------------------------------------------------------------
# SM120 PTX 8.7 Driver-API Loader & Parity Ops (Recurrent Carry, Antithetic
# FWHT-64 Pack, and Coalesced Block-64 WCodec Linear incl. LUT4_16 / SEL2)
# ---------------------------------------------------------------------------


class Sm120PtxKernelCache:
    """Thread-safe CUDA Driver API PTX -> CUBIN JIT cache via ``CudaDriverBinding``.

    Enforces ``KernelLaunchContract.validate_launch`` prior to ``cuLaunchKernel``
    and delegates module loading + argument packing to ``sm120_nvrtc_runtime``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str, int, int], tuple[int, int, bytes]] = {}

    def launch(
        self,
        ptx_src: str,
        kernel_name: str,
        device_index: int,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        c_args: Sequence[ctypes._SimpleCData] | None = None,
        param_ctypes: Sequence[str] | None = None,
        args: Sequence[Any] | None = None,
        stream_ptr: int,
        smem_bytes: int = 0,
        contract: KernelLaunchContract | None = None,
        ptr_addrs: Mapping[str, int] | None = None,
        shape_dims: Mapping[str, int] | None = None,
    ) -> None:
        if any(g <= 0 for g in grid) or any(b <= 0 for b in block):
            raise ValueError(f"Grid {grid} and block {block} dimensions must be positive")
        if contract is not None:
            contract.validate_launch(
                block_dim=block,
                smem_bytes=int(smem_bytes),
                ptr_addrs=ptr_addrs,
                shape_dims=shape_dims,
            )
        if c_args is not None:
            packed = list(c_args)
        elif param_ctypes is not None and args is not None:
            packed = pack_kernel_args(param_ctypes, args, label=kernel_name)
        else:
            raise ValueError("Sm120PtxKernelCache.launch requires c_args or (param_ctypes, args)")

        ptx_bytes = ptx_src.encode("utf-8") + b"\x00"
        digest = hashlib.sha256(ptx_bytes).hexdigest()
        with torch.cuda.device(device_index):
            ctx_id = _ensure_cuda_ctx_id(device_index)
            key = (digest, kernel_name, int(device_index), ctx_id)
            driver = _get_cuda_driver()
            with self._lock:
                entry = self._cache.get(key)
                if entry is None:
                    mod_h, fn_h = driver.load_module_data(
                        ptx_bytes, kernel_name, smem_bytes=int(smem_bytes), use_ex=False
                    )
                    entry = (mod_h, fn_h, ptx_bytes)
                    self._cache[key] = entry
            _, fn_ptr, _ = entry
            driver.launch_kernel(
                fn_ptr,
                grid,
                block,
                packed,
                smem_bytes=int(smem_bytes),
                stream=int(stream_ptr),
                contract=contract,
                ptr_addrs=ptr_addrs,
                shape_dims=shape_dims,
            )


_PTX_KERNEL_CACHE = Sm120PtxKernelCache()

_PTX_RECURRENT_CARRY_CONTRACT = KernelLaunchContract(
    kernel_name="sm120_recurrent_carry_step_bf16_i8",
    required_block_dim=(64, 1, 1),
    min_smem_bytes=0,
    min_ptr_align_bytes=2,
)
_PTX_FWHT64_PACK_CONTRACT = KernelLaunchContract(
    kernel_name="sm120_fwht64_antithetic_pack_bf16",
    required_block_dim=(32, 1, 1),
    min_smem_bytes=0,
    min_ptr_align_bytes=2,
    divisibility_constraints=(("K", 64),),
)
_PTX_WCODEC_GEMV_CONTRACT = KernelLaunchContract(
    kernel_name="sm120_wcodec_blk64_gemv",
    required_block_dim=(128, 1, 1),
    min_smem_bytes=0,
    min_ptr_align_bytes=2,
    divisibility_constraints=(("K", 64),),
)


def emit_sm120_fwht64_antithetic_pack_ptx() -> str:
    """Emit SM120 PTX 8.7 Walsh-antithetic FWHT-64 pack kernel (mirror of ``mg_rad_sign64_walsh``)."""
    return """.version 8.7
.target sm_120a
.address_size 64

.visible .entry sm120_fwht64_antithetic_pack_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_rad_mask_lo,
    .param .u32 p_rad_mask_hi
) {
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<16>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<10>;

    mov.u32 %r0, %tid.x;          // lane 0..31 (1 warp per 64-elem block)
    mov.u32 %r1, %ctaid.x;        // blk_in_row
    mov.u32 %r2, %ctaid.y;        // row
    ld.param.u32 %r3, [p_M];
    ld.param.u32 %r4, [p_K];
    setp.ge.u32 %p0, %r2, %r3;
    @%p0 bra DONE;

    shl.b32 %r5, %r1, 6;          // blk * 64
    shl.b32 %r6, %r0, 1;          // lane * 2
    add.u32 %r7, %r5, %r6;        // col0
    setp.ge.u32 %p1, %r7, %r4;
    @%p1 bra DONE;

    mul.wide.u32 %rd0, %r2, %r4;
    cvt.u64.u32 %rd1, %r7;
    add.u64 %rd0, %rd0, %rd1;
    shl.b64 %rd2, %rd0, 1;
    ld.param.u64 %rd3, [p_src];
    add.u64 %rd3, %rd3, %rd2;
    ld.global.u16 %h0, [%rd3];
    ld.global.u16 %h1, [%rd3 + 2];
    cvt.u32.u16 %r8, %h0; shl.b32 %r8, %r8, 16; mov.b32 %f0, %r8;
    cvt.u32.u16 %r9, %h1; shl.b32 %r9, %r9, 16; mov.b32 %f1, %r9;

    // Apply 64-bit effective Rademacher XOR Walsh sign mask to (j=2*lane, j+1).
    ld.param.u32 %r10, [p_rad_mask_lo];
    ld.param.u32 %r11, [p_rad_mask_hi];
    setp.lt.u32 %p2, %r6, 32;
    selp.u32 %r12, %r10, %r11, %p2;
    and.b32 %r13, %r6, 31;
    shr.u32 %r14, %r12, %r13;
    and.b32 %r15, %r14, 1;
    setp.eq.u32 %p3, %r15, 0;
    @%p3 neg.f32 %f0, %f0;
    shr.u32 %r14, %r14, 1;
    and.b32 %r15, %r14, 1;
    setp.eq.u32 %p4, %r15, 0;
    @%p4 neg.f32 %f1, %f1;

    // Stage 0 (within pair)
    add.f32 %f2, %f0, %f1;
    sub.f32 %f3, %f0, %f1;
    mov.f32 %f0, %f2;
    mov.f32 %f1, %f3;

    // Stages 1..5 via warp shfl.sync.bfly.b32
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %f5, %f1, 1, 31, 0xffffffff;
    and.b32 %r8, %r0, 1; setp.ne.u32 %p2, %r8, 0;
    add.f32 %f6, %f0, %f4; sub.f32 %f7, %f4, %f0; selp.f32 %f0, %f7, %f6, %p2;
    add.f32 %f6, %f1, %f5; sub.f32 %f7, %f5, %f1; selp.f32 %f1, %f7, %f6, %p2;

    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %f5, %f1, 2, 31, 0xffffffff;
    and.b32 %r8, %r0, 2; setp.ne.u32 %p2, %r8, 0;
    add.f32 %f6, %f0, %f4; sub.f32 %f7, %f4, %f0; selp.f32 %f0, %f7, %f6, %p2;
    add.f32 %f6, %f1, %f5; sub.f32 %f7, %f5, %f1; selp.f32 %f1, %f7, %f6, %p2;

    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %f5, %f1, 4, 31, 0xffffffff;
    and.b32 %r8, %r0, 4; setp.ne.u32 %p2, %r8, 0;
    add.f32 %f6, %f0, %f4; sub.f32 %f7, %f4, %f0; selp.f32 %f0, %f7, %f6, %p2;
    add.f32 %f6, %f1, %f5; sub.f32 %f7, %f5, %f1; selp.f32 %f1, %f7, %f6, %p2;

    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %f5, %f1, 8, 31, 0xffffffff;
    and.b32 %r8, %r0, 8; setp.ne.u32 %p2, %r8, 0;
    add.f32 %f6, %f0, %f4; sub.f32 %f7, %f4, %f0; selp.f32 %f0, %f7, %f6, %p2;
    add.f32 %f6, %f1, %f5; sub.f32 %f7, %f5, %f1; selp.f32 %f1, %f7, %f6, %p2;

    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff;
    and.b32 %r8, %r0, 16; setp.ne.u32 %p2, %r8, 0;
    add.f32 %f6, %f0, %f4; sub.f32 %f7, %f4, %f0; selp.f32 %f0, %f7, %f6, %p2;
    add.f32 %f6, %f1, %f5; sub.f32 %f7, %f5, %f1; selp.f32 %f1, %f7, %f6, %p2;

    mul.f32 %f0, %f0, 0f3E000000; // * 0.125
    mul.f32 %f1, %f1, 0f3E000000;
    cvt.rn.bf16.f32 %h2, %f0;
    cvt.rn.bf16.f32 %h3, %f1;
    ld.param.u64 %rd4, [p_dst];
    add.u64 %rd4, %rd4, %rd2;
    st.global.u16 [%rd4], %h2;
    st.global.u16 [%rd4 + 2], %h3;

DONE:
    ret;
}
"""


def emit_sm120_codec_descriptor_gemv_ptx(
    desc: Any, *, softcap: float = 0.0
) -> tuple[str, str]:
    """Compositional SM120 PTX 8.7 emitter parameterized directly by ``CodecDescriptor``.

    Generates branchless, specialized ``sm_120a`` PTX for ANY composition of
    ``(AtomId x ScaleFmt x SparseK(0..7) x SparseDtype x LutKind)`` with zero
    runtime mode switches and zero hardcoded hybrid enum tables.
    """
    from .codec_algebra import AtomId, CodecDescriptor, LutKind, SparseDtype

    cd = desc if isinstance(desc, CodecDescriptor) else CodecDescriptor.from_legacy(desc)
    entry = f"sm120_blk64_{cd.pack_u32():08x}"
    cap = float(softcap)
    softcap_stage = ""
    if cap > 0.0:
        cap_hex = f"{struct.unpack('>I', struct.pack('>f', cap))[0]:08x}"
        inv_hex = f"{struct.unpack('>I', struct.pack('>f', 1.0 / cap))[0]:08x}"
        entry = f"{entry}_sc{cap_hex}"
        softcap_stage = (
            f"    mul.f32 %f10, %f10, 0f{inv_hex};\n"
            "    tanh.approx.f32 %f10, %f10;\n"
            f"    mul.f32 %f10, %f10, 0f{cap_hex};\n"
        )
    has_lut = cd.lut_kind == LutKind.LUT16_F32
    hdr_b = cd.meta_header_bytes()
    val_b = cd.sparse_val_bytes
    rec_b = cd.block64_sparse_bytes()

    lut_decl = "    .shared .align 4 .f32 sm_cb[16];\n" if has_lut else ""
    lut_load = ""
    if has_lut:
        lut_load = """    setp.lt.u32 %p0, %r0, 16;
    @!%p0 bra SKIP_CB;
    ld.param.u64 %rd0, [p_w_meta];
    cvt.u64.u32 %rd1, %r0;
    shl.b64 %rd1, %rd1, 2;
    add.u64 %rd0, %rd0, %rd1;
    ld.global.f32 %f0, [%rd0];
    shl.b32 %r9, %r0, 2;
    st.shared.f32 [sm_cb + %r9], %f0;
SKIP_CB:
    bar.sync 0;
"""

    if cd.atom == AtomId.BF16:
        scale_and_decode = """    ld.param.u64 %rd7, [p_w_data];
    shl.b64 %rd8, %rd4, 7;
    shl.b32 %r22, %r1, 2;
    cvt.u64.u32 %rd9, %r22;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd7, %rd9;
    ld.global.u16 %h6, [%rd7];
    ld.global.u16 %h7, [%rd7 + 2];
    cvt.u32.u16 %r16, %h6; shl.b32 %r16, %r16, 16; mov.b32 %f2, %r16;
    cvt.u32.u16 %r17, %h7; shl.b32 %r17, %r17, 16; mov.b32 %f3, %r17;
"""
    elif cd.atom == AtomId.INT4_ASYM_ZP:
        scale_and_decode = """    ld.param.u64 %rd5, [p_w_scale];
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.b16 %h0, [%rd5];
    ld.global.b16 %h6, [%rd5 + 2];
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f16, %h6;
    ld.param.u64 %rd7, [p_w_data];
    shl.b64 %rd8, %rd4, 5;
    cvt.u64.u32 %rd9, %r1;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd7, %rd9;
    ld.global.u8 %r13, [%rd7];
    and.b32 %r14, %r13, 15;
    shr.u32 %r15, %r13, 4;
    cvt.rn.f32.u32 %f2, %r14;
    cvt.rn.f32.u32 %f3, %r15;
    fma.rn.f32 %f2, %f2, %f1, %f16;
    fma.rn.f32 %f3, %f3, %f1, %f16;
"""
    elif cd.atom == AtomId.LUT4_16:
        scale_and_decode = """    ld.param.u64 %rd5, [p_w_scale];
    shl.b64 %rd6, %rd4, 1;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f1, %h0;
    ld.param.u64 %rd7, [p_w_data];
    shl.b64 %rd8, %rd4, 5;
    cvt.u64.u32 %rd9, %r1;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd7, %rd9;
    ld.global.u8 %r13, [%rd7];
    and.b32 %r14, %r13, 15;
    shr.u32 %r15, %r13, 4;
    shl.b32 %r16, %r14, 2; ld.shared.f32 %f2, [sm_cb + %r16];
    shl.b32 %r17, %r15, 2; ld.shared.f32 %f3, [sm_cb + %r17];
    mul.f32 %f2, %f2, %f1;
    mul.f32 %f3, %f3, %f1;
"""
    elif cd.atom == AtomId.INT4_SYM:
        scale_and_decode = """    ld.param.u64 %rd5, [p_w_scale];
    shl.b64 %rd6, %rd4, 1;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f1, %h0;
    ld.param.u64 %rd7, [p_w_data];
    shl.b64 %rd8, %rd4, 5;
    cvt.u64.u32 %rd9, %r1;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd7, %rd9;
    ld.global.u8 %r13, [%rd7];
    and.b32 %r14, %r13, 15;
    shr.u32 %r15, %r13, 4;
    sub.s32 %r16, %r14, 8; cvt.rn.f32.s32 %f2, %r16;
    sub.s32 %r17, %r15, 8; cvt.rn.f32.s32 %f3, %r17;
    mul.f32 %f2, %f2, %f1;
    mul.f32 %f3, %f3, %f1;
"""
    elif cd.atom == AtomId.INT6_SYM:
        scale_and_decode = """    ld.param.u64 %rd5, [p_w_scale];
    shl.b64 %rd6, %rd4, 1;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f1, %h0;
    ld.param.u64 %rd7, [p_w_data];
    mul.lo.u64 %rd8, %rd4, 48;
    add.u64 %rd7, %rd7, %rd8;
    mul.lo.u32 %r22, %r1, 12;
    shr.u32 %r23, %r22, 3;
    and.b32 %r24, %r22, 7;
    cvt.u64.u32 %rd10, %r23;
    add.u64 %rd7, %rd7, %rd10;
    ld.global.u8 %r25, [%rd7];
    ld.global.u8 %r26, [%rd7 + 1];
    shl.b32 %r26, %r26, 8;
    or.b32 %r27, %r25, %r26;
    shr.u32 %r27, %r27, %r24;
    and.b32 %r14, %r27, 63;
    shr.u32 %r15, %r27, 6;
    and.b32 %r15, %r15, 63;
    sub.s32 %r16, %r14, 31; cvt.rn.f32.s32 %f2, %r16;
    sub.s32 %r17, %r15, 31; cvt.rn.f32.s32 %f3, %r17;
    mul.f32 %f2, %f2, %f1;
    mul.f32 %f3, %f3, %f1;
"""
    elif cd.atom == AtomId.INT8_SYM:
        scale_and_decode = """    ld.param.u64 %rd5, [p_w_scale];
    shl.b64 %rd6, %rd4, 1;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f1, %h0;
    ld.param.u64 %rd7, [p_w_data];
    shl.b64 %rd8, %rd4, 6;
    shl.b32 %r22, %r1, 1;
    cvt.u64.u32 %rd9, %r22;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd7, %rd9;
    ld.global.s8 %r16, [%rd7];
    ld.global.s8 %r17, [%rd7 + 1];
    cvt.rn.f32.s32 %f2, %r16;
    cvt.rn.f32.s32 %f3, %r17;
    mul.f32 %f2, %f2, %f1;
    mul.f32 %f3, %f3, %f1;
"""
    else:
        raise ValueError(f"SM120 PTX emitter: atom {cd.atom.name} uses host/CUTLASS fallback")

    sparse_stage = ""
    if cd.sparse_k > 0:
        lines = [
            "    setp.eq.u32 %p11, %r1, 0;",
            "    @!%p11 bra NEXT_KB;",
            "    ld.param.u64 %rd16, [p_w_meta];",
            f"    add.u64 %rd16, %rd16, {hdr_b};" if hdr_b > 0 else "",
            f"    mul.lo.u64 %rd17, %rd4, {rec_b};",
            "    add.u64 %rd16, %rd16, %rd17;",
            "    shl.b32 %r34, %r12, 6;",
        ]
        for si in range(cd.sparse_k):
            v_off = cd.sparse_k + si * val_b
            lines.append(f"    ld.global.u8 %r28, [%rd16 + {si}];")
            lines.append("    and.b32 %r28, %r28, 63;")
            lines.append("    add.u32 %r28, %r28, %r34;")
            if cd.sparse_dt == SparseDtype.FP32:
                lines.append(f"    ld.global.u8 %r30, [%rd16 + {v_off}];")
                lines.append(f"    ld.global.u8 %r31, [%rd16 + {v_off + 1}]; shl.b32 %r31, %r31, 8; or.b32 %r30, %r30, %r31;")
                lines.append(f"    ld.global.u8 %r31, [%rd16 + {v_off + 2}]; shl.b32 %r31, %r31, 16; or.b32 %r30, %r30, %r31;")
                lines.append(f"    ld.global.u8 %r31, [%rd16 + {v_off + 3}]; shl.b32 %r31, %r31, 24; or.b32 %r30, %r30, %r31;")
                lines.append("    mov.b32 %f12, %r30;")
            elif cd.sparse_dt == SparseDtype.FP16:
                lines.append(f"    ld.global.u8 %r30, [%rd16 + {v_off}];")
                lines.append(f"    ld.global.u8 %r31, [%rd16 + {v_off + 1}]; shl.b32 %r31, %r31, 8; or.b32 %r30, %r30, %r31;")
                lines.append("    cvt.u16.u32 %h4, %r30; cvt.f32.f16 %f12, %h4;")
            else:
                lines.append(f"    ld.global.u8 %r30, [%rd16 + {v_off}];")
                lines.append(f"    ld.global.u8 %r31, [%rd16 + {v_off + 1}]; shl.b32 %r31, %r31, 8; or.b32 %r30, %r30, %r31;")
                lines.append("    shl.b32 %r30, %r30, 16; mov.b32 %f12, %r30;")
            lines.append("    cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 1; add.u64 %rd12, %rd15, %rd11;")
            lines.append("    ld.global.u16 %h5, [%rd12]; cvt.u32.u16 %r35, %h5; shl.b32 %r35, %r35, 16; mov.b32 %f14, %r35;")
            lines.append("    fma.rn.f32 %f10, %f12, %f14, %f10;")
        sparse_stage = "\n".join(l for l in lines if l) + "\n"

    ptx = f""".version 8.7
.target sm_120a
.address_size 64

.visible .entry {entry}(
    .param .u64 p_X,
    .param .u64 p_w_data,
    .param .u64 p_w_scale,
    .param .u64 p_w_meta,
    .param .u64 p_Y,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
) {{
{lut_decl}    .reg .pred %p<12>;
    .reg .b16 %h<8>;
    .reg .b32 %r<36>;
    .reg .f32 %f<18>;
    .reg .b64 %rd<18>;

    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 31;
    shr.u32 %r2, %r0, 5;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r4, %r3, 2;
    add.u32 %r4, %r4, %r2;
    mov.u32 %r11, %ctaid.y;

    ld.param.u32 %r5, [p_M];
    ld.param.u32 %r6, [p_N];
    ld.param.u32 %r7, [p_K];

{lut_load}    setp.ge.u32 %p3, %r4, %r6;
    setp.ge.u32 %p4, %r11, %r5;
    or.pred %p3, %p3, %p4;
    @%p3 bra DONE;

    shr.u32 %r10, %r7, 6;
    mul.wide.u32 %rd2, %r4, %r10;
    mul.wide.u32 %rd14, %r11, %r7;
    ld.param.u64 %rd15, [p_X];
    shl.b64 %rd14, %rd14, 1;
    add.u64 %rd15, %rd15, %rd14;

    mov.f32 %f10, 0f00000000;
    mov.u32 %r12, 0;
K_LOOP:
    setp.ge.u32 %p5, %r12, %r10;
    @%p5 bra K_DONE;
    cvt.u64.u32 %rd3, %r12;
    add.u64 %rd4, %rd2, %rd3;

{scale_and_decode}
    shl.b32 %r18, %r12, 6;
    shl.b32 %r19, %r1, 1;
    add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd11, %r18;
    shl.b64 %rd11, %rd11, 1;
    add.u64 %rd12, %rd15, %rd11;
    ld.global.u16 %h1, [%rd12];
    ld.global.u16 %h2, [%rd12 + 2];
    cvt.u32.u16 %r20, %h1; shl.b32 %r20, %r20, 16; mov.b32 %f4, %r20;
    cvt.u32.u16 %r21, %h2; shl.b32 %r21, %r21, 16; mov.b32 %f5, %r21;
    fma.rn.f32 %f10, %f2, %f4, %f10;
    fma.rn.f32 %f10, %f3, %f5, %f10;

{sparse_stage}NEXT_KB:
    add.u32 %r12, %r12, 1;
    bra K_LOOP;

K_DONE:
    shfl.sync.bfly.b32 %f6, %f10, 16, 31, 0xffffffff; add.f32 %f10, %f10, %f6;
    shfl.sync.bfly.b32 %f6, %f10, 8,  31, 0xffffffff; add.f32 %f10, %f10, %f6;
    shfl.sync.bfly.b32 %f6, %f10, 4,  31, 0xffffffff; add.f32 %f10, %f10, %f6;
    shfl.sync.bfly.b32 %f6, %f10, 2,  31, 0xffffffff; add.f32 %f10, %f10, %f6;
    shfl.sync.bfly.b32 %f6, %f10, 1,  31, 0xffffffff; add.f32 %f10, %f10, %f6;
    setp.eq.u32 %p6, %r1, 0;
    @!%p6 bra DONE;
{softcap_stage}    cvt.rn.bf16.f32 %h3, %f10;
    mul.wide.u32 %rd13, %r11, %r6;
    cvt.u64.u32 %rd11, %r4;
    add.u64 %rd13, %rd13, %rd11;
    shl.b64 %rd13, %rd13, 1;
    ld.param.u64 %rd12, [p_Y];
    add.u64 %rd12, %rd12, %rd13;
    st.global.u16 [%rd12], %h3;

DONE:
    ret;
}}
"""
    return ptx, entry


def emit_sm120_wcodec_blk64_lut4_gemv_ptx() -> str:
    """Backward-compat helper returning specialized PTX for ``LUT4_16``."""
    from .codec_registry import StorageCodec

    ptx, _ = emit_sm120_codec_descriptor_gemv_ptx(StorageCodec.LUT4_16)
    return ptx


@torch.library.custom_op("vllm_sasser::recurrent_carry_step_bf16_i8", mutates_args=())
def recurrent_carry_step_bf16_i8(
    h_base: torch.Tensor,
    h_carry_q: torch.Tensor | None,
    h_carry_scale: torch.Tensor | None,
    u_in: torch.Tensor,
    decay: torch.Tensor | None = None,
    one_minus_decay: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SM120 PTX 8.7 decay-aware ΣΔ carry step (fail-closed contract on SM120, CPU ref elsewhere)."""
    orig_shape = h_base.shape
    d_dim = int(orig_shape[-1])
    m_rows = int(h_base.numel() // max(1, d_dim))
    n_blk = (d_dim + 63) // 64

    if is_sm120_cuda_device(h_base.device):
        if not (
            h_base.dtype == torch.bfloat16
            and u_in.dtype == torch.bfloat16
            and h_base.is_contiguous()
            and u_in.is_contiguous()
            and (decay is None or (decay.dtype == torch.bfloat16 and decay.is_contiguous()))
        ):
            raise KernelLaunchContractError(
                "SM120 recurrent_carry_step_bf16_i8 requires contiguous BF16 tensors; "
                "refusing silent eager CUDA fallback."
            )
        from .fx_cuda_sass import emit_sm120_recurrent_carry_ptx

        out_b = torch.empty(orig_shape, dtype=torch.bfloat16, device=h_base.device)
        out_q = torch.empty(orig_shape, dtype=torch.int8, device=h_base.device)
        out_s = torch.empty((*orig_shape[:-1], n_blk), dtype=torch.float16, device=h_base.device)
        has_carry = h_carry_q is not None and h_carry_scale is not None
        flags = (1 if decay is not None else 0) | (0 if has_carry else 2) | (4 if one_minus_decay else 0)
        stream_ptr = int(torch.cuda.current_stream(h_base.device.index).cuda_stream)
        _PTX_KERNEL_CACHE.launch(
            emit_sm120_recurrent_carry_ptx(),
            "sm120_recurrent_carry_step_bf16_i8",
            int(h_base.device.index),
            grid=(n_blk, m_rows, 1),
            block=(64, 1, 1),
            param_ctypes=("ptr", "ptr", "ptr", "ptr", "ptr", "ptr", "ptr", "ptr", "u32", "u32", "u32"),
            args=(
                h_base,
                h_carry_q if has_carry else 0,
                h_carry_scale if has_carry else 0,
                u_in,
                decay if decay is not None else 0,
                out_b,
                out_q,
                out_s,
                m_rows,
                d_dim,
                flags,
            ),
            stream_ptr=stream_ptr,
            contract=_PTX_RECURRENT_CARRY_CONTRACT,
            ptr_addrs={"h_base": h_base.data_ptr(), "u_in": u_in.data_ptr(), "out_b": out_b.data_ptr()},
        )
        return out_b, out_q, out_s

    hb = h_base.reshape(m_rows, d_dim).float()
    u = u_in.reshape(m_rows, d_dim).float()
    if h_carry_q is not None and h_carry_scale is not None:
        sc_exp = h_carry_scale.reshape(m_rows, n_blk).float().repeat_interleave(64, dim=-1)[:, :d_dim]
        hc = h_carry_q.reshape(m_rows, d_dim).float() * sc_exp
    else:
        hc = torch.zeros_like(hb)
    if decay is not None:
        a = (1.0 - decay.reshape(m_rows, d_dim).float()) if one_minus_decay else decay.reshape(m_rows, d_dim).float()
        s = a * (hb + hc) + u
    else:
        s = (hb + hc) + u
    qb = s.to(torch.bfloat16)
    rem = s - qb.float()
    pad = n_blk * 64 - d_dim
    rem_pad = torch.nn.functional.pad(rem, (0, pad)) if pad > 0 else rem
    rem_blk = rem_pad.reshape(m_rows, n_blk, 64)
    sc_out = (rem_blk.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
    q_carry = torch.round(rem_blk / sc_out.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(m_rows, n_blk * 64)[:, :d_dim]
    return (
        qb.reshape(orig_shape).contiguous(),
        q_carry.reshape(orig_shape).contiguous(),
        sc_out.to(torch.float16).reshape(*orig_shape[:-1], n_blk).contiguous(),
    )


@recurrent_carry_step_bf16_i8.register_fake
def _(h_base, h_carry_q, h_carry_scale, u_in, decay=None, one_minus_decay=False):
    d_dim = int(h_base.shape[-1])
    n_blk = (d_dim + 63) // 64
    return (
        torch.empty(h_base.shape, dtype=torch.bfloat16, device=h_base.device),
        torch.empty(h_base.shape, dtype=torch.int8, device=h_base.device),
        torch.empty((*h_base.shape[:-1], n_blk), dtype=torch.float16, device=h_base.device),
    )


@torch.library.custom_op("vllm_sasser::fwht64_antithetic_pack_bf16", mutates_args=())
def fwht64_antithetic_pack_bf16(x: torch.Tensor, walsh_row: int = 0) -> torch.Tensor:
    """SM120 PTX 8.7 Walsh-antithetic FWHT-64 activation pack (exact match to Metal 4 ``mg_rad_sign64_walsh``)."""
    from .codec_algebra import walsh_row_mask64
    from .codec_optimizer import fwht64_antithetic_torch

    d_idx = int(walsh_row) & 63
    orig_shape = x.shape
    k_dim = int(orig_shape[-1])
    m_rows = int(x.numel() // max(1, k_dim))
    if is_sm120_cuda_device(x.device):
        if not (x.dtype == torch.bfloat16 and x.is_contiguous()):
            raise KernelLaunchContractError(
                "SM120 fwht64_antithetic_pack_bf16 requires contiguous BF16 input; "
                "refusing silent eager CUDA fallback."
            )
        mask = int(RAD_FWHT64_BASIS.rad_sign_mask) ^ int(walsh_row_mask64(d_idx))
        out = torch.empty(orig_shape, dtype=torch.bfloat16, device=x.device)
        stream_ptr = int(torch.cuda.current_stream(x.device.index).cuda_stream)
        _PTX_KERNEL_CACHE.launch(
            emit_sm120_fwht64_antithetic_pack_ptx(),
            "sm120_fwht64_antithetic_pack_bf16",
            int(x.device.index),
            grid=(max(1, k_dim // 64), m_rows, 1),
            block=(32, 1, 1),
            param_ctypes=("ptr", "ptr", "u32", "u32", "u32", "u32"),
            args=(x, out, m_rows, k_dim, mask & 0xFFFFFFFF, (mask >> 32) & 0xFFFFFFFF),
            stream_ptr=stream_ptr,
            contract=_PTX_FWHT64_PACK_CONTRACT,
            ptr_addrs={"x": x.data_ptr(), "out": out.data_ptr()},
            shape_dims={"K": k_dim},
        )
        return out
    return fwht64_antithetic_torch(x, depth_idx=d_idx, inverse=False).to(x.dtype).contiguous()


@fwht64_antithetic_pack_bf16.register_fake
def _(x, walsh_row=0):
    return torch.empty_like(x)


@torch.library.custom_op("vllm_sasser::wcodec_blk64_linear", mutates_args=())
def wcodec_blk64_linear(
    x: torch.Tensor,
    w_data: torch.Tensor,
    w_scale: torch.Tensor | None,
    w_meta: torch.Tensor | None,
    codec_id: int,
    n_out: int,
    k_in: int,
    softcap: float = 0.0,
    depth_idx: int = 0,
    skip_fwht: bool = False,
) -> torch.Tensor:
    """SM120 compositional Block-64 WCodec linear for ANY ``CodecDescriptor`` (Atom x Basis x SparseK)."""
    from .codec_algebra import (
        ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_INT6, ATOM_INT8, ATOM_LUT4_16, ATOM_WIRE_BF16,
        AtomId, CodecDescriptor,
    )

    cd = CodecDescriptor.from_legacy(int(codec_id), depth_idx=int(depth_idx) & 63)
    orig_shape, m_rows, cap = x.shape, int(x.numel() // max(1, int(k_in))), float(softcap)
    if cd.atom == AtomId.ZERO:
        return torch.zeros((*orig_shape[:-1], int(n_out)), dtype=x.dtype, device=x.device)
    if not (is_sm120_cuda_device(x.device) and x.dtype == torch.bfloat16 and x.is_contiguous() and m_rows >= 1):
        raise KernelLaunchContractError(
            f"SM120 wcodec_blk64_linear requires contiguous SM120 CUDA BF16 input (got {x.device}, {x.dtype}); "
            "refusing silent eager PyTorch fallback."
        )
    x_eff = fwht64_antithetic_pack_bf16(x, int(cd.walsh_row) & 63) if (cd.is_rotated and not skip_fwht) else x

    _tc_map = {
        AtomId.FP4_E2M1: ATOM_FP4_E2M1, AtomId.FP8_E4M3: ATOM_FP8_E4M3,
        AtomId.INT6_SYM: ATOM_INT6, AtomId.INT8_SYM: ATOM_INT8,
        AtomId.LUT4_16: ATOM_LUT4_16, AtomId.BF16: ATOM_WIRE_BF16,
    }
    if cd.sparse_k == 0 and (int(k_in) % 64) == 0 and cd.atom in _tc_map and (cd.atom in (AtomId.FP4_E2M1, AtomId.FP8_E4M3) or m_rows >= 16):
        cbufs: dict[str, torch.Tensor] = {"W_data": w_data}
        if cd.atom in (AtomId.LUT4_16, AtomId.FP4_E2M1):
            if w_scale is None or w_meta is None:
                raise KernelLaunchContractError(f"SM120 {cd.atom.name} codec requires non-null w_scale and w_meta.")
            cbufs["W_scale"] = w_scale
            cbufs["W_lut" if cd.atom == AtomId.LUT4_16 else "W_gscale"] = w_meta
        elif cd.atom != AtomId.BF16:
            if w_scale is None:
                raise KernelLaunchContractError(f"SM120 {cd.atom.name} codec requires non-null w_scale.")
            cbufs["W_scale"] = w_scale
        return _run_sm120_solved_gemm(
            x_eff.reshape(m_rows, int(k_in)), None, n=int(n_out), k=int(k_in),
            softcap=cap, weight_codec=_tc_map[cd.atom], codec_buffers=cbufs,
        ).reshape((*orig_shape[:-1], int(n_out)))

    _ptx_atoms = (AtomId.BF16, AtomId.INT4_SYM, AtomId.INT4_ASYM_ZP, AtomId.LUT4_16, AtomId.INT6_SYM, AtomId.INT8_SYM)
    if cd.atom not in _ptx_atoms or (cd.atom != AtomId.BF16 and w_scale is None):
        raise KernelLaunchContractError(
            f"SM120 wcodec_blk64_linear has no compiled kernel for atom={cd.atom.name}; refusing silent eager fallback."
        )
    ptx_src, entry_name = emit_sm120_codec_descriptor_gemv_ptx(cd, softcap=cap)
    out = torch.empty((*orig_shape[:-1], int(n_out)), dtype=torch.bfloat16, device=x.device)
    _PTX_KERNEL_CACHE.launch(
        ptx_src, entry_name, int(x.device.index),
        grid=((int(n_out) + 3) // 4, m_rows, 1), block=(128, 1, 1),
        param_ctypes=("ptr", "ptr", "ptr", "ptr", "ptr", "u32", "u32", "u32"),
        args=(x_eff, w_data, w_scale if w_scale is not None else 0, w_meta if w_meta is not None else 0, out, m_rows, int(n_out), int(k_in)),
        stream_ptr=int(torch.cuda.current_stream(x.device.index).cuda_stream),
        contract=_PTX_WCODEC_GEMV_CONTRACT,
        ptr_addrs={"x": x_eff.data_ptr(), "out": out.data_ptr()}, shape_dims={"K": int(k_in)},
    )
    return out


@wcodec_blk64_linear.register_fake
def _(x, w_data, w_scale, w_meta, codec_id, n_out, k_in, softcap=0.0, depth_idx=0, skip_fwht=False):
    return torch.empty((*x.shape[:-1], int(n_out)), dtype=x.dtype, device=x.device)


# =============================================================================
# Unified SM120 Compiler Dispatcher
#   Routes TileMonoidProgram, CodecExpr GEMV/row glue, and multi-wave flow
#   schedules across:
#     1. sm120_tc_jit       (large-M BF16 GEMM & online_softmax FlashAttention)
#     2. sm120_jit_codegen  (quantized/codec ContractNode, C1_WELFORD,
#                            C1_ONLINE_LSE, C2_AFFINE_SCAN, C2_MATRIX_SCAN,
#                            IndirectTileDomain, transfer-fused folds)
#     3. sm120_vreg_ir      (small-M / decode codec GEMV & row glue pipelines)
#     4. flow_graph         (fx_cuda_sass.lower_flow_schedule_to_sm120_graph_ops
#                            backed by wave_arena_ir.pass_allocate_wave_arena_slots)
# =============================================================================

_VREG_GEMV_ACTIVATIONS = frozenset({"", "none", "id", "identity", "silu", "relu", "tanh"})


def _lower_via_solver_dispatch(
    prog: Any, target_isa: Any, *, epilogue_ops: Any = (), kernel_name: str | None = None,
    transfer_node: Any | None = None, weight_codec: Any | None = None, kv_codec: Any | None = None,
    out_bf16: bool | None = None, tc_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Fold overrides onto ``prog`` and lower strictly through ``solver_dispatch.EMITTERS``."""
    from .contract_ir import MixedTensorDomain, TensorAtom
    from .hardware_model import RTX_5090_NODE
    from .sm120_jit_codegen import normalize_epilogue_ops
    from .solver_dispatch import EMITTERS
    from .tile_monoid_ir import LoweringISA, MapCoordNode, ParetoTilePlan, pass_select_pareto_tile_plans

    kw, upd = tc_kwargs or {}, {}
    if kernel_name:
        upd["name"] = kernel_name
    if weight_codec is not None and getattr(prog, "weight_codec", None) is None:
        upd["weight_codec"] = weight_codec
    if kv_codec is not None and getattr(prog, "kv_codec", None) is None:
        upd["kv_codec"] = kv_codec
    if transfer_node is not None and prog.collective_spec is None and not prog.collective_schedule and prog.fabric_schedule is None:
        upd["collective_schedule"] = (transfer_node,)

    orig_meta = dict(getattr(prog, "metadata", ()))
    meta = dict(orig_meta)
    for sk, dk in (("head_dim", "D_k"), ("causal", "causal"), ("softcap", "softcap"), ("window_size", "window_size"), ("save_lse", "save_lse")):
        if kw.get(sk) is not None:
            meta[dk] = kw[sk]
    if meta != orig_meta:
        upd["metadata"] = tuple(sorted(meta.items()))

    fa_sc = {k: kw[k] for k in ("causal", "causal_diag", "window_size", "softcap", "scale") if kw.get(k) is not None}
    if fa_sc and getattr(prog, "fold", None) is not None:
        body, hit = [], False
        for nd in prog.fold.body:
            if isinstance(nd, MapCoordNode) and not hit:
                body.append(replace(nd, params=tuple(sorted({**dict(nd.params), **fa_sc}.items()))))
                hit = True
            else:
                body.append(nd)
        if hit:
            upd["fold"] = replace(prog.fold, body=tuple(body))

    ep = getattr(prog, "epilogue", None)
    if ep is not None:
        ep_p = dict(ep.params)
        for op in normalize_epilogue_ops(epilogue_ops or ()):
            pd = op.param_dict()
            if op.kind == "scale":
                ep_p["alpha"] = float(pd.get("alpha", pd.get("value", 1.0)))
            elif op.kind == "residual_add":
                ep_p["beta"] = float(pd.get("beta", pd.get("value", 1.0)))
            elif op.kind == "softcap":
                ep_p["softcap"] = float(pd.get("cap", pd.get("softcap", pd.get("value", 0.0))))
            elif op.kind in ("silu", "gelu", "relu"):
                ep_p["act"] = op.kind
        if kw.get("save_lse") is not None:
            ep_p["save_lse"] = bool(kw["save_lse"])
        ep_u: dict[str, Any] = {}
        if ep_p != dict(ep.params):
            ep_u["params"] = tuple(sorted(ep_p.items()))
        if out_bf16 is not None and ep.out_type is not None:
            ep_u["out_type"] = replace(ep.out_type, domain=MixedTensorDomain.uniform(int(prog.n), TensorAtom.BF16 if out_bf16 else TensorAtom.FP32))
        if ep_u:
            upd["epilogue"] = replace(ep, **ep_u)

    solved = pass_select_pareto_tile_plans(replace(prog, **upd) if upd else prog, RTX_5090_NODE)
    plan = solved.selected_plan or ParetoTilePlan(
        way_tag=str(target_isa.value), bm=64, bn=64, bk=64, stages=2, num_subgroups=4,
        split_factor=1, q_in_regs=False, swizzle_bits=0, swizzle_base=0, swizzle_shift=0,
        sram_bytes=0, est_regs_per_thread=64, active_tgs_per_cu=1, total_tgs=1,
        arithmetic_intensity=1.0, est_us=1.0, uses_hw_oob_zero=False,
        exec_mode="vector" if target_isa is LoweringISA.SM120_SIMT_JIT else "mma", lowering_isa=target_isa,
    )
    p_upd: dict[str, Any] = {"lowering_isa": target_isa}
    if target_isa is LoweringISA.SM120_TC_FA:
        p_upd.update(bm=int(kw.get("bq", 64)), bk=int(kw.get("bkv", 64)))
    elif target_isa is LoweringISA.SM120_TC_JIT_UNSPLIT:
        p_upd.update({k_nm: int(kw[k_nm]) for k_nm in ("bm", "bn", "bk", "stages") if kw.get(k_nm) is not None})
    return EMITTERS[target_isa](solved, replace(plan, **p_upd), RTX_5090_NODE).cuda_sources[0]


@dataclass(frozen=True)
class Sm120DispatchResult:
    """Result returned by ``Sm120UnifiedCompilerDispatcher`` routing."""

    target: str  # "tc_jit" | "jit_codegen" | "vreg_ir" | "flow_graph"
    reason: str
    artifact: Any
    kernel_name: str
    flow_plan: Any | None = None
    arena_plan: Any | None = None


def _extract_vreg_gemv_epilogue(
    prog: Any,
    epilogue_ops: Any,
) -> tuple[bool, str | None, float]:
    """Return ``(compatible, activation, softcap)`` for ``compose_vreg_codec_gemv_cubin``."""
    activation: str | None = None
    softcap = 0.0
    items: list[tuple[str, dict[str, Any]]] = []

    if prog is not None and getattr(prog, "epilogue", None) is not None:
        ekind = str(getattr(prog.epilogue, "expr_kind", "")).strip().lower()
        eparams = dict(getattr(prog.epilogue, "params", ()))
        if ekind == "linear_epilogue":
            alpha = float(eparams.get("alpha", 1.0))
            beta = float(eparams.get("beta", 0.0))
            sym = bool(eparams.get("sym_upper_mirror", False))
            if abs(alpha - 1.0) > 1e-6 or abs(beta) > 1e-6 or sym:
                return False, None, 0.0
            sc = float(eparams.get("softcap", 0.0))
            if sc > 0.0:
                items.append(("softcap", {"softcap": sc}))
            act_p = str(eparams.get("act", "")).strip().lower()
            if act_p and act_p not in ("none", "id", "identity"):
                items.append((act_p, {}))
        elif ekind and ekind not in ("none", "id", "identity", "linear", "store"):
            items.append((ekind, eparams))

    for op in epilogue_ops or ():
        if isinstance(op, str):
            k = op.strip().lower()
            if k not in ("", "none", "id", "identity"):
                items.append((k, {}))
        elif isinstance(op, dict):
            k = str(op.get("kind", "")).strip().lower()
            items.append((k, {kk: vv for kk, vv in op.items() if kk != "kind"}))
        elif hasattr(op, "kind"):
            k = str(op.kind).strip().lower()
            p = dict(getattr(op, "params", ()))
            items.append((k, p))
        else:
            return False, None, 0.0

    for kind, params in items:
        if kind == "softcap":
            val = float(params.get("softcap", params.get("cap", params.get("value", 0.0))))
            if softcap > 0.0 and val > 0.0 and abs(val - softcap) > 1e-6:
                return False, None, 0.0
            softcap = max(softcap, val)
        elif kind in _VREG_GEMV_ACTIVATIONS:
            if kind not in ("", "none", "id", "identity"):
                if activation is not None and activation != kind:
                    return False, None, 0.0
                activation = kind
        else:
            return False, None, 0.0

    return True, activation, softcap


class Sm120UnifiedCompilerDispatcher:
    """First-class unified SM120 compiler router across TC-JIT, JIT-Codegen, VReg-IR, and Flow-Graph.

    All compiler backends are lazily imported inside dispatch methods so this
    module introduces zero circular dependencies and zero eager tensor work
    (100% compatible with ``EagerPyTorchGuardMode``).
    """

    def __init__(
        self,
        *,
        tc_min_m: int = 16,
        vreg_max_m: int = 4,
        default_tc_bm: int = 64,
        default_tc_bn: int = 64,
        default_tc_bk: int = 32,
        default_tc_stages: int = 2,
        max_aux_lanes: int = 7,
    ) -> None:
        if tc_min_m < 1:
            raise ValueError(f"tc_min_m must be >= 1, got {tc_min_m}")
        if vreg_max_m < 0:
            raise ValueError(f"vreg_max_m must be >= 0, got {vreg_max_m}")
        self.tc_min_m = int(tc_min_m)
        self.vreg_max_m = int(vreg_max_m)
        self.default_tc_bm = int(default_tc_bm)
        self.default_tc_bn = int(default_tc_bn)
        self.default_tc_bk = int(default_tc_bk)
        self.default_tc_stages = int(default_tc_stages)
        self.max_aux_lanes = max(1, min(7, int(max_aux_lanes)))
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {
            "tc_jit": 0,
            "jit_codegen": 0,
            "vreg_ir": 0,
            "flow_graph": 0,
            "whole_graph": 0,
        }

    def _record(self, target: str) -> None:
        with self._lock:
            self._counts[target] = self._counts.get(target, 0) + 1

    @property
    def dispatch_counts(self) -> dict[str, int]:
        """Return a snapshot of dispatch counts per compiler target."""
        with self._lock:
            return dict(self._counts)

    def reset_stats(self) -> None:
        """Reset per-target dispatch telemetry counters."""
        with self._lock:
            for k in self._counts:
                self._counts[k] = 0

    def classify_tile_monoid_program(
        self,
        prog: Any,
        *,
        epilogue_ops: Any = (),
        transfer_node: Any | None = None,
        weight_codec: Any | None = None,
        kv_codec: Any | None = None,
    ) -> tuple[str, str]:
        """Classify a ``TileMonoidProgram`` into ``(target, reason)`` without compiling."""
        from .tile_monoid_ir import ContractNode

        meta = dict(getattr(prog, "metadata", ()))
        kind = str(getattr(prog, "kind", "")).lower()

        if kind == "flow_schedule" or (
            getattr(prog, "fold", None) is None
            and getattr(prog, "fabric_schedule", None) is not None
        ):
            return ("flow_graph", "multi-wave flow schedule")

        if kind == "row_pipeline" or "row_stages" in meta:
            return ("vreg_ir", "row glue pipeline")

        if getattr(prog, "indirect_domain", None) is not None:
            mode = getattr(prog.indirect_domain, "mode", "indirect")
            return ("jit_codegen", f"IndirectTileDomain({mode})")

        mon_kind = str(prog.fold.monoid.combine_kind).lower()
        has_contract = any(isinstance(n, ContractNode) for n in prog.fold.body)
        has_transfer = (
            transfer_node is not None
            or getattr(prog, "collective_spec", None) is not None
        )

        if mon_kind in ("welford", "online_lse", "affine_scan", "matrix_scan"):
            return ("jit_codegen", f"monoid={mon_kind}")

        if mon_kind == "online_softmax":
            if kv_codec is None and not has_transfer:
                return (
                    "tc_jit",
                    "ReduceNode(online_softmax) Tensor-Core FlashAttention",
                )
            return (
                "jit_codegen",
                "online_softmax with kv_codec or transfer fusion",
            )

        if mon_kind == "sum" and has_contract:
            if weight_codec is not None:
                vreg_ok, _act, _sc = _extract_vreg_gemv_epilogue(prog, epilogue_ops)
                if (
                    not has_transfer
                    and vreg_ok
                    and 1 <= int(prog.m) <= self.vreg_max_m
                    and int(prog.k) > 0
                    and (int(prog.k) % 64) == 0
                ):
                    return (
                        "vreg_ir",
                        f"small-M decode codec GEMV (M={prog.m} <= {self.vreg_max_m})",
                    )
                return (
                    "jit_codegen",
                    f"quantized/codec ContractNode (M={prog.m})",
                )
            if not has_transfer and int(prog.m) >= self.tc_min_m:
                return (
                    "tc_jit",
                    f"large-M ContractNode GEMM (M={prog.m} >= {self.tc_min_m})",
                )
            return (
                "jit_codegen",
                f"ContractNode (M={prog.m}, transfer={has_transfer})",
            )

        return ("jit_codegen", f"C0 reduction ({mon_kind})")

    def dispatch_tile_monoid_program(
        self,
        prog: Any,
        *,
        epilogue_ops: Any = (),
        kernel_name: str | None = None,
        transfer_node: Any | None = None,
        weight_codec: Any | None = None,
        kv_codec: Any | None = None,
        skip_fwht: bool = False,
        out_bf16: bool | None = None,
        include_flow_plan: bool = True,
        max_regs: int = 252,
        **tc_kwargs: Any,
    ) -> Sm120DispatchResult:
        """Route a ``TileMonoidProgram`` to the optimal SM120 compiler backend."""
        target, reason = self.classify_tile_monoid_program(
            prog,
            epilogue_ops=epilogue_ops,
            transfer_node=transfer_node,
            weight_codec=weight_codec,
            kv_codec=kv_codec,
        )

        if target == "flow_graph":
            return self.dispatch_flow_schedule(
                prog.fabric_schedule,
                max_aux_lanes=tc_kwargs.get("max_aux_lanes"),
            )

        flow_plan = None
        arena_plan = None
        if (
            include_flow_plan
            and getattr(prog, "fabric_schedule", None) is not None
        ):
            flow_res = self.dispatch_flow_schedule(
                prog.fabric_schedule,
                max_aux_lanes=tc_kwargs.get("max_aux_lanes"),
            )
            flow_plan = flow_res.flow_plan
            arena_plan = flow_res.arena_plan

        if target == "tc_jit":
            from .tile_monoid_ir import LoweringISA

            mon_kind = str(prog.fold.monoid.combine_kind).lower()
            if mon_kind == "online_softmax":
                src = _lower_via_solver_dispatch(
                    prog, LoweringISA.SM120_TC_FA, epilogue_ops=epilogue_ops,
                    kernel_name=kernel_name, tc_kwargs=tc_kwargs,
                )
            else:
                gemm_kw = {
                    "bm": int(tc_kwargs.get("bm", self.default_tc_bm)),
                    "bn": int(tc_kwargs.get("bn", self.default_tc_bn)),
                    "bk": int(tc_kwargs.get("bk", self.default_tc_bk)),
                    "stages": int(tc_kwargs.get("stages", self.default_tc_stages)),
                }
                src = _lower_via_solver_dispatch(
                    prog, LoweringISA.SM120_TC_JIT_UNSPLIT, epilogue_ops=epilogue_ops,
                    kernel_name=kernel_name, weight_codec=weight_codec, out_bf16=out_bf16,
                    tc_kwargs=gemm_kw,
                )
            self._record("tc_jit")
            return Sm120DispatchResult(
                target="tc_jit", reason=reason, artifact=src,
                kernel_name=src.kernel_name, flow_plan=flow_plan, arena_plan=arena_plan,
            )

        if target == "vreg_ir":
            from .sm120_vreg_ir import (
                compose_vreg_codec_gemv_cubin,
                compose_vreg_row_pipeline,
            )

            meta = dict(getattr(prog, "metadata", ()))
            if "row_stages" in meta or str(getattr(prog, "kind", "")).lower() == "row_pipeline":
                stages = tuple(meta.get("row_stages", ()))
                emit_res_out = meta.get("emit_res_out", None)
                kname = kernel_name or f"sass_vreg_row_{getattr(prog, 'name', 'pipe')}"
                cubin = compose_vreg_row_pipeline(
                    kname,
                    stages,
                    emit_res_out=emit_res_out,
                    max_regs=max_regs,
                )
            else:
                assert weight_codec is not None
                _ok, act, sc = _extract_vreg_gemv_epilogue(prog, epilogue_ops)
                kname = kernel_name or f"sass_vreg_gemv_{getattr(prog, 'name', 'codec')}"
                cubin = compose_vreg_codec_gemv_cubin(
                    kname,
                    weight_codec,
                    activation=act,
                    skip_fwht=skip_fwht,
                    softcap=sc,
                    max_regs=max_regs,
                )
            self._record("vreg_ir")
            return Sm120DispatchResult(
                target="vreg_ir",
                reason=reason,
                artifact=cubin,
                kernel_name=cubin.name,
                flow_plan=flow_plan,
                arena_plan=arena_plan,
            )

        from .tile_monoid_ir import LoweringISA

        mon_kind = str(prog.fold.monoid.combine_kind).lower()
        use_tc_codec = weight_codec is not None and mon_kind == "sum" and transfer_node is None and getattr(prog, "indirect_domain", None) is None
        src = _lower_via_solver_dispatch(
            prog, LoweringISA.SM120_TC_JIT_UNSPLIT if use_tc_codec else LoweringISA.SM120_SIMT_JIT,
            epilogue_ops=epilogue_ops, kernel_name=kernel_name, transfer_node=transfer_node,
            weight_codec=weight_codec, kv_codec=kv_codec, out_bf16=out_bf16,
        )
        self._record("jit_codegen")
        return Sm120DispatchResult(
            target="jit_codegen", reason=reason, artifact=src,
            kernel_name=src.kernel_name, flow_plan=flow_plan, arena_plan=arena_plan,
        )

    def dispatch_codec_gemv(
        self,
        weight_codec: Any,
        *,
        name: str | None = None,
        m: int = 1,
        n: int = 0,
        k: int = 0,
        activation: str | None = None,
        skip_fwht: bool = False,
        softcap: float = 0.0,
        epilogue_ops: Any = (),
        max_regs: int = 252,
    ) -> Sm120DispatchResult:
        """Dispatch a codec-encoded GEMV/GEMM to ``sm120_vreg_ir`` (small-M) or ``sm120_jit_codegen`` (large-M)."""
        act_norm = (activation or "").strip().lower()
        eff_epilogues: list[Any] = list(epilogue_ops or ())
        if softcap > 0.0:
            eff_epilogues.append({"kind": "softcap", "softcap": float(softcap)})
        if act_norm and act_norm not in ("none", "id", "identity"):
            eff_epilogues.append(act_norm)

        vreg_ok, vreg_act, vreg_sc = _extract_vreg_gemv_epilogue(None, eff_epilogues)
        k_ok = (int(k) == 0) or (int(k) > 0 and (int(k) % 64) == 0)

        if vreg_ok and k_ok and 1 <= int(m) <= self.vreg_max_m:
            from .sm120_vreg_ir import compose_vreg_codec_gemv_cubin

            if name is None:
                sig = f"{weight_codec!r}|{vreg_act or ''}|{int(skip_fwht)}|{vreg_sc:.6g}"
                digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
                name = f"sass_vreg_codec_gemv_{digest}"
            cubin = compose_vreg_codec_gemv_cubin(
                name,
                weight_codec,
                activation=vreg_act,
                skip_fwht=skip_fwht,
                softcap=vreg_sc,
                max_regs=max_regs,
            )
            self._record("vreg_ir")
            return Sm120DispatchResult(
                target="vreg_ir",
                reason=f"small-M decode codec GEMV (M={m} <= {self.vreg_max_m})",
                artifact=cubin,
                kernel_name=cubin.name,
            )

        from .contract_ir import TensorContract
        from .tile_monoid_ir import lift_contract_to_tile_ir

        eff_n = int(n) if int(n) > 0 else 256
        eff_k = int(k) if int(k) > 0 else 256
        tc = TensorContract(
            a_shape=(int(m), eff_k),
            b_shape=(eff_n, eff_k),
            out_shape=(int(m), eff_n),
            batch_dims=(),
            batch_strides_a=(),
            batch_strides_b=(),
            batch_strides_o=(),
            M=int(m),
            N=eff_n,
            K=eff_k,
            stride_a_m=eff_k,
            stride_a_k=1,
            stride_b_k=1,
            stride_b_n=eff_k,
            stride_o_m=eff_n,
            stride_o_n=1,
            trans_a=False,
            trans_b=True,
        )
        prog = lift_contract_to_tile_ir(tc)
        return self.dispatch_tile_monoid_program(
            prog,
            epilogue_ops=eff_epilogues,
            kernel_name=name,
            weight_codec=weight_codec,
            skip_fwht=skip_fwht,
        )

    def dispatch_row_pipeline(
        self,
        name: str,
        stages: Any,
        *,
        emit_res_out: bool | None = None,
        max_regs: int = 252,
    ) -> Sm120DispatchResult:
        """Dispatch an arbitrary BF16 row glue pipeline directly onto ``sm120_vreg_ir``."""
        from .sm120_vreg_ir import compose_vreg_row_pipeline

        cubin = compose_vreg_row_pipeline(
            name,
            tuple(stages),
            emit_res_out=emit_res_out,
            max_regs=max_regs,
        )
        self._record("vreg_ir")
        return Sm120DispatchResult(
            target="vreg_ir",
            reason=f"VReg row glue pipeline ({', '.join(stages)})",
            artifact=cubin,
            kernel_name=cubin.name,
        )

    def dispatch_flow_schedule(
        self,
        schedule: Any,
        *,
        buffer_lifetimes: Any = (),
        arena_plan: Any | None = None,
        slot_map: dict[Any, int] | None = None,
        max_aux_lanes: int | None = None,
        retire_guard_waves: int = 1,
        max_activation_bytes: int | None = None,
    ) -> Sm120DispatchResult:
        """Lower a multi-wave coflow / dependent-flow schedule into SM120 graph ops + wave arena."""
        from .fx_cuda_sass import (
            _normalize_flow_schedule_units,
            lower_flow_schedule_to_sm120_graph_ops,
        )
        from .wave_arena_ir import (
            WaveSlabLifetime,
            pass_allocate_wave_arena_slots,
        )

        eff_lanes = (
            self.max_aux_lanes
            if max_aux_lanes is None
            else max(1, min(7, int(max_aux_lanes)))
        )

        eff_arena_plan = arena_plan
        if eff_arena_plan is None and (
            buffer_lifetimes
            or int(retire_guard_waves) != 1
            or max_activation_bytes is not None
        ):
            units = _normalize_flow_schedule_units(schedule)
            slab_lifetimes = [
                WaveSlabLifetime(
                    slab_id=u.slab_id,
                    size_bytes=max(64, int(u.wire_bytes)),
                    publish_wave=int(u.wave),
                    max_peer_retire_wave=int(u.wave)
                    + (2 if (u.is_nic or u.peer_mask != 0) else 1),
                    vc_id=int(u.vc_id),
                    peer_mask=int(u.peer_mask),
                )
                for u in units
            ]
            eff_arena_plan = pass_allocate_wave_arena_slots(
                tuple(buffer_lifetimes),
                slab_lifetimes,
                retire_guard_waves=int(retire_guard_waves),
                max_activation_bytes=max_activation_bytes,
            )

        plan = lower_flow_schedule_to_sm120_graph_ops(
            schedule,
            arena_plan=eff_arena_plan,
            slot_map=slot_map,
            max_aux_lanes=eff_lanes,
        )
        self._record("flow_graph")
        return Sm120DispatchResult(
            target="flow_graph",
            reason=(
                f"multi-wave flow schedule (waves={plan.num_waves}, "
                f"intra={plan.num_intra_ops}, nic={plan.num_nic_ops}, "
                f"joins={plan.num_stream_joins}, slab_safe={plan.slab_safety_verified})"
            ),
            artifact=plan,
            kernel_name=f"sm120_flow_graph_w{plan.num_waves}",
            flow_plan=plan,
            arena_plan=plan.arena_plan,
        )

    def dispatch_whole_graph(
        self,
        graph_or_program: Any,
        *,
        sample_inputs: Sequence[torch.Tensor] | None = None,
        use_cuda_graph: bool = True,
        **compile_kwargs: Any,
    ) -> Sm120DispatchResult:
        """Canonical SM120 whole-graph compiled fast path (``CompiledSM120MeshGraph`` + CUDA Graph replay)."""
        from .sm120_backend import CompiledSM120MeshGraph

        compiled = CompiledSM120MeshGraph(
            graph_or_program,
            sample_inputs=sample_inputs,
            use_cuda_graph=bool(use_cuda_graph),
            **compile_kwargs,
        )
        self._record("whole_graph")
        return Sm120DispatchResult(
            target="whole_graph",
            reason=f"CompiledSM120MeshGraph (cuda_graph={bool(use_cuda_graph)})",
            artifact=compiled,
            kernel_name="sm120_compiled_mesh_graph",
        )


_DEFAULT_UNIFIED_DISPATCHER = Sm120UnifiedCompilerDispatcher()


def get_default_unified_dispatcher() -> Sm120UnifiedCompilerDispatcher:
    """Return the process-wide default ``Sm120UnifiedCompilerDispatcher``."""
    return _DEFAULT_UNIFIED_DISPATCHER


def compile_sm120_mesh_graph(
    graph_or_program: Any,
    *,
    sample_inputs: Sequence[torch.Tensor] | None = None,
    use_cuda_graph: bool = True,
    **compile_kwargs: Any,
) -> Any:
    """Compile a ``MeshIRGraph`` / ``ExportedProgram`` / ``GraphModule`` / ``nn.Module`` onto ``CompiledSM120MeshGraph``."""
    return _DEFAULT_UNIFIED_DISPATCHER.dispatch_whole_graph(
        graph_or_program,
        sample_inputs=sample_inputs,
        use_cuda_graph=use_cuda_graph,
        **compile_kwargs,
    ).artifact


def dispatch_tile_monoid_program(
    prog: Any,
    *,
    epilogue_ops: Any = (),
    kernel_name: str | None = None,
    transfer_node: Any | None = None,
    weight_codec: Any | None = None,
    kv_codec: Any | None = None,
    skip_fwht: bool = False,
    out_bf16: bool | None = None,
    include_flow_plan: bool = True,
    max_regs: int = 252,
    **tc_kwargs: Any,
) -> Sm120DispatchResult:
    """Convenience wrapper around ``get_default_unified_dispatcher().dispatch_tile_monoid_program``."""
    return _DEFAULT_UNIFIED_DISPATCHER.dispatch_tile_monoid_program(
        prog,
        epilogue_ops=epilogue_ops,
        kernel_name=kernel_name,
        transfer_node=transfer_node,
        weight_codec=weight_codec,
        kv_codec=kv_codec,
        skip_fwht=skip_fwht,
        out_bf16=out_bf16,
        include_flow_plan=include_flow_plan,
        max_regs=max_regs,
        **tc_kwargs,
    )


def dispatch_flow_schedule(
    schedule: Any,
    *,
    buffer_lifetimes: Any = (),
    arena_plan: Any | None = None,
    slot_map: dict[Any, int] | None = None,
    max_aux_lanes: int | None = None,
    retire_guard_waves: int = 1,
    max_activation_bytes: int | None = None,
) -> Sm120DispatchResult:
    """Convenience wrapper around ``get_default_unified_dispatcher().dispatch_flow_schedule``."""
    return _DEFAULT_UNIFIED_DISPATCHER.dispatch_flow_schedule(
        schedule,
        buffer_lifetimes=buffer_lifetimes,
        arena_plan=arena_plan,
        slot_map=slot_map,
        max_aux_lanes=max_aux_lanes,
        retire_guard_waves=retire_guard_waves,
        max_activation_bytes=max_activation_bytes,
    )


def dispatch_codec_gemv(
    weight_codec: Any,
    *,
    name: str | None = None,
    m: int = 1,
    n: int = 0,
    k: int = 0,
    activation: str | None = None,
    skip_fwht: bool = False,
    softcap: float = 0.0,
    epilogue_ops: Any = (),
    max_regs: int = 252,
) -> Sm120DispatchResult:
    """Convenience wrapper around ``get_default_unified_dispatcher().dispatch_codec_gemv``."""
    return _DEFAULT_UNIFIED_DISPATCHER.dispatch_codec_gemv(
        weight_codec,
        name=name,
        m=m,
        n=n,
        k=k,
        activation=activation,
        skip_fwht=skip_fwht,
        softcap=softcap,
        epilogue_ops=epilogue_ops,
        max_regs=max_regs,
    )


def dispatch_row_pipeline(
    name: str,
    stages: Any,
    *,
    emit_res_out: bool | None = None,
    max_regs: int = 252,
) -> Sm120DispatchResult:
    """Convenience wrapper around ``get_default_unified_dispatcher().dispatch_row_pipeline``."""
    return _DEFAULT_UNIFIED_DISPATCHER.dispatch_row_pipeline(
        name,
        stages,
        emit_res_out=emit_res_out,
        max_regs=max_regs,
    )
