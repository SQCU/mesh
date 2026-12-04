# SPDX-License-Identifier: Apache-2.0
"""Compiler-owned CUDA-IPC P2P EP=2 lowering for SM120 (RTX 5090).

Provides:
  - System-scope CUDA-IPC P2P kernel compilation & loading (``libsm120_ep_ipc.so``)
  - Entry-B ``CompiledOpPlan`` attestation (``build_ep_ipc_compiled_plan``)
  - Zero-copy symmetric-memory ``MeshIpcP2pEpAll2AllManager`` (CUDA + CPU sim)
  - vLLM P6 construction providers: ``build_all2all_manager`` and
    ``build_moe_prepare_finalize``
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .codec_registry import (
    ALG_C0_COMM,
    CollectiveEffect,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    LoweringCertificate,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
    StorageCodec,
    WorkloadContract,
)
from .compiled_plan import (
    CompiledOpPlan,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
    build_compiled_op_plan,
)
from .numerics_ir import (
    MG_BUF_TRANSIENT,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_OP_ACT_WIRE_CODEC,
    MG_OP_ALLREDUCE,
    IRNode,
    IRValue,
    MeshIRGraph,
)

try:
    from vllm.distributed.device_communicators.base_device_communicator import (
        All2AllManagerBase as _VllmAll2AllManagerBase,
    )
except ImportError:  # pragma: no cover - standalone mesh_compiler test environments
    _VllmAll2AllManagerBase = object  # type: ignore[misc, assignment]

_SUPPORTED_EP_SIZE = 2
_WIRE_CODEC_ALIASES = {
    "had_int8_wire_v1": "had_int8",
    "had_int6_wire_v1": "had_int6_pk",
}
_SUPPORTED_WIRE_CODECS = frozenset(
    {"bf16", "had_int8", "had_int6_pk", *_WIRE_CODEC_ALIASES}
)
_COMPRESSED_WIRE_CODECS = frozenset({"had_int8", "had_int6_pk"})
DEFAULT_MIN_COMPRESS_BYTES = 512 * 1024
DEFAULT_NVFP4_DISPATCH_MIN_M_POST = 96
DEFAULT_DISPATCH_HAD6_MIN_M = 16
_HAD_BLOCK_ELEMS = 64
_HAD8_BLOCK_BYTES = 68
_HAD6_PK_BLOCK_BYTES = 52
_ARENA_ALIGN_BYTES = 256
_FLAG_STRIDE_BYTES = 128
_FLAGS_REGION_BYTES = 384
_DISPATCH_META_BYTES_PER_TOKEN = 512
_SIM_WAIT_TIMEOUT_S = 5.0

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_P2P_LOCK = threading.Lock()
_P2P_ENABLED_DEVICES: set[tuple[int, int]] = set()
_LIBCUDART_CACHE: ctypes.CDLL | None = None

_CUDA_SUCCESS = 0
_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704

_NVCC_BUILD_HINT = (
    "nvcc -O3 -arch=sm_120a --shared -Xcompiler -fPIC "
    "sm120_ep_ipc.cu -o libsm120_ep_ipc.so"
)


class EpIpcPlanError(NoFeasiblePlanError, ValueError):
    """Fail-closed exception compatible with both NoFeasiblePlanError & ValueError."""


def _align_up(value: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    if value <= 0:
        return 0
    return ((value + align - 1) // align) * align


def _validate_ep_ipc_options(
    *,
    ep_size: int,
    wire_codec: str,
    min_compress_bytes: int = DEFAULT_MIN_COMPRESS_BYTES,
) -> None:
    if isinstance(ep_size, bool) or int(ep_size) != _SUPPORTED_EP_SIZE:
        raise EpIpcPlanError(
            f"sm120_ep_ipc only supports ep_size={_SUPPORTED_EP_SIZE}, got {ep_size!r}"
        )
    if wire_codec not in _SUPPORTED_WIRE_CODECS:
        raise EpIpcPlanError(
            f"Unsupported wire_codec={wire_codec!r} for sm120_ep_ipc; "
            f"expected one of {sorted(_SUPPORTED_WIRE_CODECS)}"
        )
    if isinstance(min_compress_bytes, bool) or int(min_compress_bytes) < 0:
        raise EpIpcPlanError(
            f"min_compress_bytes must be a non-negative integer, got "
            f"{min_compress_bytes!r}"
        )


def _normalize_wire_codec(wire_codec: str) -> str:
    return _WIRE_CODEC_ALIASES.get(wire_codec, wire_codec)


def _wire_block_bytes(wire_codec: str) -> int:
    wire_codec = _normalize_wire_codec(wire_codec)
    if wire_codec == "had_int8":
        return _HAD8_BLOCK_BYTES
    if wire_codec == "had_int6_pk":
        return _HAD6_PK_BLOCK_BYTES
    return 2


def _wire_row_bytes(row_elems: int, wire_codec: str) -> int:
    wire_codec = _normalize_wire_codec(wire_codec)
    if row_elems <= 0:
        return 0
    if wire_codec == "bf16":
        return int(row_elems) * 2
    n_blocks = (int(row_elems) + _HAD_BLOCK_ELEMS - 1) // _HAD_BLOCK_ELEMS
    return n_blocks * _wire_block_bytes(wire_codec)


def fwht64_orthonormal(x: torch.Tensor) -> torch.Tensor:
    """Apply orthonormal block-64 Walsh-Hadamard transform (H_64 / 8)."""
    if x.ndim < 1:
        raise EpIpcPlanError("fwht64_orthonormal requires at least 1 dimension")
    cols = int(x.shape[-1])
    if cols <= 0:
        raise EpIpcPlanError(f"fwht64_orthonormal requires cols > 0, got {cols}")
    k_pad = _align_up(cols, _HAD_BLOCK_ELEMS)
    xf = x.float()
    if k_pad != cols:
        xf = torch.nn.functional.pad(xf, (0, k_pad - cols))
    leading = xf.shape[:-1]
    n_blocks = k_pad // _HAD_BLOCK_ELEMS
    y = xf.reshape(*leading, n_blocks, _HAD_BLOCK_ELEMS)
    h = 1
    while h < _HAD_BLOCK_ELEMS:
        y = y.reshape(*leading, n_blocks, _HAD_BLOCK_ELEMS // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(
            *leading, n_blocks, _HAD_BLOCK_ELEMS
        )
        h *= 2
    return (y * 0.125).reshape(*leading, k_pad)


def encode_combine_fwht64(x: torch.Tensor, wire_codec: str) -> torch.Tensor:
    """Encode ``[rows, cols]`` activations into packed FWHT-64 wire bytes.

    Layouts per 64-element block (little-endian, 4-byte aligned):
      - ``had_int8``: 64 x int8 + 2B fp16 scale + 2B pad = 68 B (8.5 bpe, 1.88x)
      - ``had_int6_pk``: 48B 6-bit packed [-31, 31] + 2B fp16 scale + 2B pad
        = 52 B (6.5 bpe, 2.46x)
    """
    if wire_codec not in _COMPRESSED_WIRE_CODECS:
        raise EpIpcPlanError(f"Unsupported compressed wire_codec={wire_codec!r}")
    if x.ndim != 2:
        raise EpIpcPlanError(
            f"encode_combine_fwht64 expects 2D tensor [rows, cols], got "
            f"{tuple(x.shape)}"
        )
    rows, cols = int(x.shape[0]), int(x.shape[1])
    if rows == 0 or cols == 0:
        return torch.empty((0,), dtype=torch.uint8, device=x.device)

    rot = fwht64_orthonormal(x)
    n_blocks = rot.shape[-1] // _HAD_BLOCK_ELEMS
    blocks = rot.reshape(rows, n_blocks, _HAD_BLOCK_ELEMS)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    qmax = 127.0 if wire_codec == "had_int8" else 31.0
    scales_f16 = (amax / qmax).clamp_max(65504.0).to(torch.float16)
    scales_f32 = scales_f16.float()
    inv_s = torch.where(
        scales_f32 > 0.0,
        1.0 / scales_f32.clamp_min(1e-38),
        torch.zeros_like(scales_f32),
    )
    scaled = torch.round(blocks * inv_s)
    pad = torch.zeros((rows, n_blocks, 2), dtype=torch.uint8, device=x.device)
    s_u8 = scales_f16.view(torch.uint8)

    if wire_codec == "had_int8":
        q_i8 = scaled.clamp(-127, 127).to(torch.int8)
        return (
            torch.cat((q_i8.view(torch.uint8), s_u8, pad), dim=-1)
            .contiguous()
            .reshape(-1)
        )

    q_i32 = scaled.clamp(-31, 31).to(torch.int32)
    u = (q_i32 + 31).reshape(rows, n_blocks, 16, 4)
    b0 = (u[..., 0] | ((u[..., 1] & 0x03) << 6)).to(torch.uint8)
    b1 = (((u[..., 1] >> 2) & 0x0F) | ((u[..., 2] & 0x0F) << 4)).to(torch.uint8)
    b2 = (((u[..., 2] >> 4) & 0x03) | (u[..., 3] << 2)).to(torch.uint8)
    q_pk = torch.stack((b0, b1, b2), dim=-1).reshape(rows, n_blocks, 48)
    return torch.cat((q_pk, s_u8, pad), dim=-1).contiguous().reshape(-1)


def decode_combine_fwht64(
    packet: torch.Tensor,
    wire_codec: str,
    rows: int,
    cols: int,
    *,
    local_partial: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode packed FWHT-64 wire bytes and optionally add ``local_partial``."""
    if wire_codec not in _COMPRESSED_WIRE_CODECS:
        raise EpIpcPlanError(f"Unsupported compressed wire_codec={wire_codec!r}")
    if rows < 0 or cols <= 0:
        raise EpIpcPlanError(f"Invalid decode shape rows={rows}, cols={cols}")
    if rows == 0:
        return torch.empty((0, cols), dtype=out_dtype, device=packet.device)

    k_pad = _align_up(cols, _HAD_BLOCK_ELEMS)
    n_blocks = k_pad // _HAD_BLOCK_ELEMS
    blk_bytes = _wire_block_bytes(wire_codec)
    need = rows * n_blocks * blk_bytes
    if int(packet.numel()) < need:
        raise EpIpcPlanError(
            f"Truncated {wire_codec} packet: {int(packet.numel())} < {need}"
        )
    blk = packet[:need].contiguous().reshape(rows, n_blocks, blk_bytes)

    if wire_codec == "had_int8":
        q = blk[..., :64].contiguous().view(torch.int8).float()
        scales = blk[..., 64:66].contiguous().view(torch.float16).float()
        rot_hat = q * scales
    else:
        g = blk[..., :48].reshape(rows, n_blocks, 16, 3).to(torch.int32)
        v0 = g[..., 0] & 0x3F
        v1 = ((g[..., 0] >> 6) & 0x03) | ((g[..., 1] & 0x0F) << 2)
        v2 = ((g[..., 1] >> 4) & 0x0F) | ((g[..., 2] & 0x03) << 4)
        v3 = (g[..., 2] >> 2) & 0x3F
        q = torch.stack((v0, v1, v2, v3), dim=-1).reshape(rows, n_blocks, 64) - 31
        scales = blk[..., 48:50].contiguous().view(torch.float16).float()
        rot_hat = q.float() * scales

    decoded = fwht64_orthonormal(rot_hat.reshape(rows, k_pad))[..., :cols]
    if local_partial is not None:
        decoded = local_partial.float() + decoded
    return decoded.to(out_dtype)


def compact_peer_mask_cpu(
    topk_ids: torch.Tensor, expert_map: torch.Tensor
) -> torch.Tensor:
    """Return sorted ``int32`` indices of tokens routing to >= 1 peer expert."""
    if topk_ids.ndim != 2:
        raise EpIpcPlanError(
            f"topk_ids must be 2D [M_local, topk], got {tuple(topk_ids.shape)}"
        )
    if expert_map.ndim != 1:
        raise EpIpcPlanError(
            f"expert_map must be 1D [num_experts], got {tuple(expert_map.shape)}"
        )
    m_local = int(topk_ids.shape[0])
    num_experts = int(expert_map.shape[0])
    if m_local == 0 or int(topk_ids.shape[1]) == 0 or num_experts == 0:
        return torch.empty((0,), dtype=torch.int32, device=topk_ids.device)
    ids = topk_ids.to(torch.int64)
    in_bounds = (ids >= 0) & (ids < num_experts)
    clamped = ids.clamp(0, num_experts - 1)
    mapped = expert_map[clamped]
    is_peer = (in_bounds & (mapped < 0)).any(dim=-1)
    return torch.nonzero(is_peer, as_tuple=False).reshape(-1).to(torch.int32)


def _c_source_path() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "sm120_ep_ipc.cu"


def _candidate_lib_paths(lib_path: str | Path | None = None) -> tuple[Path, ...]:
    candidates: list[Path] = []
    if lib_path is not None:
        candidates.append(Path(lib_path))
    env_path = os.environ.get("SM120_EP_IPC_LIB")
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve().parent
    candidates.extend(
        (
            here / "libsm120_ep_ipc.so",
            here / "csrc" / "libsm120_ep_ipc.so",
            Path("/usr/local/lib/libsm120_ep_ipc.so"),
        )
    )
    return tuple(candidates)


def compile_sm120_ep_ipc_lib(
    output_path: str | Path | None = None,
    *,
    nvcc: str = "nvcc",
    arch: str = "sm_120a",
) -> Path:
    """Compile ``csrc/sm120_ep_ipc.cu`` into ``libsm120_ep_ipc.so``."""
    cu_path = _c_source_path()
    if not cu_path.is_file():
        raise FileNotFoundError(f"CUDA source not found: {cu_path}")
    nvcc_bin = shutil.which(nvcc)
    if nvcc_bin is None:
        raise RuntimeError(
            f"nvcc compiler {nvcc!r} not found in PATH; cannot compile {cu_path}"
        )
    out = (
        Path(output_path).resolve()
        if output_path is not None
        else Path(__file__).resolve().parent / "libsm120_ep_ipc.so"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        nvcc_bin,
        "-O3",
        f"-arch={arch}",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        str(cu_path),
        "-o",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"nvcc failed (exit={res.returncode}) compiling {cu_path}:\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    return out


def _bind_lib_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_rc = ctypes.c_int

    lib.sm120_ep_ipc_copy_u8.argtypes = [c_vp, c_vp, c_vp, c_i64, c_vp]
    lib.sm120_ep_ipc_copy_u8.restype = c_rc

    lib.sm120_ep_ipc_push_u8.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_push_u8.restype = c_rc

    lib.sm120_ep_ipc_dispatch_push_4.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_dispatch_push_4.restype = c_rc

    lib.sm120_ep_ipc_dispatch_gather_push_4.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_dispatch_gather_push_4.restype = c_rc

    lib.sm120_ep_ipc_wait_and_bump.argtypes = [c_vp, c_vp, c_vp]
    lib.sm120_ep_ipc_wait_and_bump.restype = c_rc

    lib.sm120_ep_ipc_combine_push_bf16.argtypes = [
        c_vp,
        c_vp,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_combine_push_bf16.restype = c_rc

    lib.sm120_ep_ipc_combine_add_bf16.argtypes = [c_vp, c_vp, c_vp, c_i64, c_vp]
    lib.sm120_ep_ipc_combine_add_bf16.restype = c_rc

    lib.sm120_ep_ipc_combine_push_had8.argtypes = [
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_combine_push_had8.restype = c_rc

    lib.sm120_ep_ipc_combine_wait_add_had8.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_combine_wait_add_had8.restype = c_rc

    lib.sm120_ep_ipc_combine_wait_scatter_add_had8.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_combine_wait_scatter_add_had8.restype = c_rc

    lib.sm120_ep_ipc_combine_push_had6_pk.argtypes = [
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_combine_push_had6_pk.restype = c_rc

    lib.sm120_ep_ipc_combine_wait_add_had6_pk.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_combine_wait_add_had6_pk.restype = c_rc

    lib.sm120_ep_ipc_combine_wait_scatter_add_had6_pk.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_combine_wait_scatter_add_had6_pk.restype = c_rc

    lib.sm120_ep_ipc_compact_peer_mask.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
        c_vp,
    ]
    lib.sm120_ep_ipc_compact_peer_mask.restype = c_rc

    lib.sm120_ep_ipc_scatter_add_bf16.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_vp,
    ]
    lib.sm120_ep_ipc_scatter_add_bf16.restype = c_rc

    lib.sm120_ep_ipc_dispatch_push_had6_pk.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_i64,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_dispatch_push_had6_pk.restype = c_rc

    lib.sm120_ep_ipc_dispatch_wait_decode_had6_pk.argtypes = [
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sm120_ep_ipc_dispatch_wait_decode_had6_pk.restype = c_rc

    # Orthogonal 2-primitive tile-transport API + AS5 <-> SM120 parity kernels
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    _optional_sigs = {
        "sm120_tile_publish": [c_vp, c_vp],
        "sm120_tile_await_fold": [c_vp, c_vp],
        "sm120_nic_rail_create": [
            ctypes.c_int, c_u64, ctypes.c_int, c_vp, c_vp, c_vp, c_vp, c_u32, c_vp
        ],
        "sm120_nic_rail_get_vc_ptrs": [c_vp, ctypes.c_int, c_vp],
        "sm120_nic_rail_set_vc_bytes": [c_vp, ctypes.c_int, c_u64],
        "sm120_nic_rail_bind_vc_rail": [c_vp, ctypes.c_int, ctypes.c_int],
        "sm120_nic_rail_destroy": [c_vp],
        "sm120_fwht64_antithetic_pack_bf16": [c_vp, c_vp, c_i64, c_i64, c_u32, c_vp],
        "sm120_sel2_had_int4_encode": [c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_u32, c_vp],
        "sm120_sel2_had_int6_encode": [c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_u32, c_vp],
        "sm120_router_subspace_5b_encode": [c_vp, c_vp, c_vp, c_i64, c_i64, c_vp],
        "sm120_router_subspace_7b_encode": [c_vp, c_vp, c_vp, c_i64, c_i64, c_vp],
        "sm120_lut4_16_gemv_bf16": [c_vp, c_vp, c_vp, c_vp, c_vp, c_i64, c_i64, c_i64, c_vp],
        "sm120_recurrent_carry_step_bf16_i8": [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_u32, c_u32, c_u32, c_vp
        ],
    }
    for sym, argtypes in _optional_sigs.items():
        if hasattr(lib, sym):
            fn = getattr(lib, sym)
            fn.argtypes = argtypes
            fn.restype = c_rc
    return lib


class Sm120TilePublishDesc(ctypes.Structure):
    """POD descriptor for ``sm120_tile_publish`` (WireCodec x IndexMap x Aux x VirtualChannel)."""

    _fields_ = [
        ("src", ctypes.c_void_p),
        ("local_dst", ctypes.c_void_p),
        ("peer_dst", ctypes.c_void_p),
        ("num_rows", ctypes.c_int64),
        ("row_elems", ctypes.c_int64),
        ("wire_codec", ctypes.c_int32),
        ("index_mode", ctypes.c_int32),
        ("row_indices", ctypes.c_void_p),
        ("dev_row_count", ctypes.c_void_p),
        ("peer_count_dst", ctypes.c_void_p),
        ("src_row_limit", ctypes.c_int64),
        ("num_aux", ctypes.c_int32),
        ("aux_src", ctypes.c_void_p * 3),
        ("aux_local_dst", ctypes.c_void_p * 3),
        ("aux_peer_dst", ctypes.c_void_p * 3),
        ("aux_row_bytes", ctypes.c_int64 * 3),
        ("vc_id", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("dev_seq", ctypes.c_void_p),
        ("dev_done", ctypes.c_void_p),
        ("peer_flag", ctypes.c_void_p),
    ]


class Sm120TileAwaitFoldDesc(ctypes.Structure):
    """POD descriptor for ``sm120_tile_await_fold`` (VirtualChannel x WireCodec x IndexMap x MonoidOp)."""

    _fields_ = [
        ("out", ctypes.c_void_p),
        ("local_src", ctypes.c_void_p),
        ("peer_src", ctypes.c_void_p),
        ("local_aux", ctypes.c_void_p),
        ("peer_aux", ctypes.c_void_p),
        ("out_aux", ctypes.c_void_p),
        ("row_indices", ctypes.c_void_p),
        ("num_rows", ctypes.c_int64),
        ("row_elems", ctypes.c_int64),
        ("wire_codec", ctypes.c_int32),
        ("index_mode", ctypes.c_int32),
        ("monoid_op", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("vc_id", ctypes.c_int32),
        ("local_flag", ctypes.c_void_p),
        ("dev_seq", ctypes.c_void_p),
    ]


SM120_TILE_CODEC_RAW_U8, SM120_TILE_CODEC_BF16, SM120_TILE_CODEC_HAD8, SM120_TILE_CODEC_HAD6_PK = 0, 1, 2, 3
SM120_TILE_IDX_CONTIG, SM120_TILE_IDX_GATHER, SM120_TILE_IDX_SCATTER = 0, 1, 2
SM120_TILE_MONOID_OVERWRITE = 0
SM120_TILE_MONOID_C0_ADD = 1
SM120_TILE_MONOID_C1_ONLINE_SOFTMAX = 2
SM120_TILE_MONOID_C2_AFFINE_SCAN = 3
SM120_TILE_MONOID_C0_MAX = 4
SM120_TILE_MONOID_C0_MIN = 5
SM120_TILE_MONOID_C1_WELFORD = 6
SM120_TILE_MONOID_C1_ONLINE_LSE = 7

SM120_TILE_FLAG_LSE_BASE_E = 1 << 0
SM120_TILE_FLAG_SKIP_FWHT = 1 << 1
SM120_TILE_FLAG_C2_LOCAL_LEFT = 1 << 2
SM120_TILE_FLAG_C2_DIAG_GAIN = 1 << 3


def _wire_codec_to_tile_enum(codec: str | int) -> int:
    if isinstance(codec, int) and not isinstance(codec, bool):
        return int(codec)
    norm = _normalize_wire_codec(str(codec))
    if norm == "had_int8":
        return SM120_TILE_CODEC_HAD8
    if norm == "had_int6_pk":
        return SM120_TILE_CODEC_HAD6_PK
    return SM120_TILE_CODEC_BF16


def load_sm120_ep_ipc_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Locate and load ``libsm120_ep_ipc.so``, failing closed if absent."""
    candidates = _candidate_lib_paths(lib_path)
    chosen = next((p.resolve() for p in candidates if p.is_file()), None)
    if chosen is None:
        searched = ", ".join(str(p) for p in candidates)
        raise RuntimeError(
            f"Missing compiled CUDA-IPC library libsm120_ep_ipc.so; "
            f"searched [{searched}]. Build with `{_NVCC_BUILD_HINT}` or call "
            f"`compile_sm120_ep_ipc_lib()`."
        )
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(chosen)
        if cached is None:
            cached = _bind_lib_symbols(ctypes.CDLL(str(chosen)))
            _LIB_CACHE[chosen] = cached
        return cached


def _get_libcudart() -> ctypes.CDLL | None:
    global _LIBCUDART_CACHE
    if _LIBCUDART_CACHE is None:
        for cand in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
            try:
                lib = ctypes.CDLL(cand)
                lib.cudaDeviceCanAccessPeer.argtypes = [
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.cudaDeviceCanAccessPeer.restype = ctypes.c_int
                lib.cudaDeviceEnablePeerAccess.argtypes = [
                    ctypes.c_int,
                    ctypes.c_uint,
                ]
                lib.cudaDeviceEnablePeerAccess.restype = ctypes.c_int
                lib.cudaGetLastError.argtypes = []
                lib.cudaGetLastError.restype = ctypes.c_int
                _LIBCUDART_CACHE = lib
                break
            except OSError:
                continue
    return _LIBCUDART_CACHE


def _enable_p2p_peer(src_dev: int, dst_dev: int) -> None:
    if src_dev == dst_dev:
        return
    key = (int(src_dev), int(dst_dev))
    with _P2P_LOCK:
        if key in _P2P_ENABLED_DEVICES:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        lib = _get_libcudart()
        if lib is None:
            return
        can = ctypes.c_int(0)
        if (
            lib.cudaDeviceCanAccessPeer(ctypes.byref(can), src_dev, dst_dev)
            != _CUDA_SUCCESS
            or not can.value
        ):
            return
        with torch.cuda.device(src_dev):
            rc = lib.cudaDeviceEnablePeerAccess(dst_dev, 0)
            if rc == _CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
                lib.cudaGetLastError()
            elif rc != _CUDA_SUCCESS:
                return
        _P2P_ENABLED_DEVICES.add(key)


def _check_cuda_rc(rc: int, op_name: str) -> None:
    if rc != _CUDA_SUCCESS:
        raise RuntimeError(f"{op_name} failed with cudaError_t={rc}")


@dataclass(frozen=True)
class _ArenaLayout:
    dispatch_offset: int
    dispatch_bytes: int
    combine_offset: int
    combine_bytes: int
    flags_offset: int
    flags_bytes: int
    total_bytes: int
    dispatch_flag_offset: int
    combine_flag_offset: int
    peer_count_offset: int


def _compute_arena_layout(
    *, dispatch_bytes: int, combine_bytes: int
) -> _ArenaLayout:
    d_bytes = _align_up(dispatch_bytes, _ARENA_ALIGN_BYTES)
    c_bytes = _align_up(combine_bytes, _ARENA_ALIGN_BYTES)
    c_off = d_bytes
    f_off = c_off + c_bytes
    total = f_off + _FLAGS_REGION_BYTES
    return _ArenaLayout(
        dispatch_offset=0,
        dispatch_bytes=d_bytes,
        combine_offset=c_off,
        combine_bytes=c_bytes,
        flags_offset=f_off,
        flags_bytes=_FLAGS_REGION_BYTES,
        total_bytes=total,
        dispatch_flag_offset=f_off,
        combine_flag_offset=f_off + _FLAG_STRIDE_BYTES,
        peer_count_offset=f_off + 2 * _FLAG_STRIDE_BYTES,
    )


def build_ep_ipc_compiled_plan(
    *,
    max_tokens: int = 8192,
    hidden_dim: int = 2816,
    topk: int = 8,
    ep_size: int = 2,
    wire_codec: str = "bf16",
    quant_dtype: str | None = "nvfp4",
    min_compress_bytes: int = DEFAULT_MIN_COMPRESS_BYTES,
    scope_id: str = "ep_ipc_p2p",
    stream_key: str = "moe",
    target: str = "sm120_rtx5090",
    profile_id: str = "sm120_act_wire_comm_v1",
    digest: str = "",
) -> CompiledOpPlan:
    """Build and fail-closed verify an Entry-B ``CompiledOpPlan`` for EP=2 IPC P2P.

    Args:
        max_tokens: Maximum cross-rank combined token capacity in the arena.
        hidden_dim: Model hidden dimension per token.
        topk: Number of routed experts per token.
        ep_size: Expert-parallel group size (must equal 2).
        wire_codec: Combine wire codec (``"bf16"``, ``"had_int8"``, or
            ``"had_int6_pk"``).
        quant_dtype: Dispatched activation carrier (``"nvfp4"``, ``"bf16"``, or None).
        min_compress_bytes: Payload byte threshold enabling FWHT-64 combine
            compression when ``wire_codec`` is ``"had_int8"`` or ``"had_int6_pk"``.
        scope_id: Scoped workspace identifier.
        stream_key: Stream ownership key for workspace isolation.
        target: Target hardware profile identifier.
        profile_id: Certified ``ImplementationProfile`` key.
        digest: Optional external digest label.

    Returns:
        Verified Entry-B ``CompiledOpPlan`` with ``ScopedWorkspacePlan`` and
        disjoint ``EffectSpec`` / ``CollectiveEffect(group_name="ep_ipc_p2p")``.
    """
    _validate_ep_ipc_options(
        ep_size=ep_size,
        wire_codec=wire_codec,
        min_compress_bytes=min_compress_bytes,
    )
    if max_tokens <= 0 or hidden_dim <= 0 or topk <= 0:
        raise EpIpcPlanError(
            f"Positive geometry required, got max_tokens={max_tokens}, "
            f"hidden_dim={hidden_dim}, topk={topk}"
        )
    if quant_dtype not in ("nvfp4", "bf16", None):
        raise EpIpcPlanError(
            f"Unsupported quant_dtype={quant_dtype!r} for sm120_ep_ipc"
        )
    if quant_dtype == "nvfp4" and (hidden_dim % 16) != 0:
        raise EpIpcPlanError(
            f"NVFP4 dispatch requires hidden_dim % 16 == 0, got {hidden_dim}"
        )

    has_scale = quant_dtype == "nvfp4"
    act_row_bytes = hidden_dim // 2 if has_scale else hidden_dim * 2
    scale_row_bytes = hidden_dim // 16 if has_scale else 0
    weights_row_bytes = topk * 4
    ids_row_bytes = topk * 8

    seg_a1q = _align_up(max_tokens * act_row_bytes, _ARENA_ALIGN_BYTES)
    seg_w = _align_up(max_tokens * weights_row_bytes, _ARENA_ALIGN_BYTES)
    seg_ids = _align_up(max_tokens * ids_row_bytes, _ARENA_ALIGN_BYTES)
    seg_scale = (
        _align_up(max_tokens * scale_row_bytes, _ARENA_ALIGN_BYTES)
        if has_scale
        else 0
    )
    dispatch_bytes = seg_a1q + seg_w + seg_ids + seg_scale
    bf16_combine_bytes = max_tokens * hidden_dim * 2
    codec_combine_bytes = max_tokens * _wire_row_bytes(hidden_dim, wire_codec)
    combine_bytes = _align_up(
        max(bf16_combine_bytes, codec_combine_bytes), _ARENA_ALIGN_BYTES
    )

    layout = _compute_arena_layout(
        dispatch_bytes=dispatch_bytes, combine_bytes=combine_bytes
    )

    slots = (
        WorkspaceSlotSpec(
            slot_id=0,
            byte_offset=layout.dispatch_offset,
            nbytes=layout.dispatch_bytes,
            align=_ARENA_ALIGN_BYTES,
            value_names=("dispatch_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        WorkspaceSlotSpec(
            slot_id=1,
            byte_offset=layout.combine_offset,
            nbytes=layout.combine_bytes,
            align=_ARENA_ALIGN_BYTES,
            value_names=("combine_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        WorkspaceSlotSpec(
            slot_id=2,
            byte_offset=layout.flags_offset,
            nbytes=layout.flags_bytes,
            align=_ARENA_ALIGN_BYTES,
            value_names=("flags_buf",),
            mem_scope=MemScope.P2P_VISIBLE,
        ),
    )

    escaped = [
        "a1q",
        "topk_weights",
        "topk_ids",
        "dispatched_a1q",
        "dispatched_topk_weights",
        "dispatched_topk_ids",
        "partial_out",
        "combined_out",
    ]
    if has_scale:
        escaped.extend(["a1q_scale", "dispatched_scale"])

    workspace_plan = ScopedWorkspacePlan(
        scope_id=scope_id,
        stream_key=stream_key,
        capture_safe=True,
        total_bytes=layout.total_bytes,
        slots=slots,
        escaped_values=tuple(escaped),
    )

    act_shape = (max_tokens, hidden_dim // 2) if has_scale else (max_tokens, hidden_dim)
    act_codec = StorageCodec.NVFP4 if has_scale else StorageCodec.BF16
    values: dict[str, IRValue] = {
        "a1q": IRValue(
            "a1q",
            act_shape,
            MG_DTYPE_BF16,
            max_tokens * act_row_bytes,
            is_persistent=True,
            domain=DataDomain.WIRE_COMM,
            storage_codec=act_codec,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "topk_weights": IRValue(
            "topk_weights",
            (max_tokens, topk),
            MG_DTYPE_F32,
            max_tokens * weights_row_bytes,
            is_persistent=True,
            domain=DataDomain.ROUTER_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "topk_ids": IRValue(
            "topk_ids",
            (max_tokens, topk),
            MG_DTYPE_I32,
            max_tokens * ids_row_bytes,
            is_persistent=True,
            domain=DataDomain.ROUTER_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "dispatch_buf": IRValue(
            "dispatch_buf",
            (layout.dispatch_bytes,),
            MG_DTYPE_BF16,
            layout.dispatch_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "combine_buf": IRValue(
            "combine_buf",
            (layout.combine_bytes,),
            MG_DTYPE_BF16,
            layout.combine_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "flags_buf": IRValue(
            "flags_buf",
            (layout.flags_bytes,),
            MG_DTYPE_I32,
            layout.flags_bytes,
            buf_kind=MG_BUF_TRANSIENT,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.P2P_VISIBLE,
        ),
        "dispatched_a1q": IRValue(
            "dispatched_a1q",
            act_shape,
            MG_DTYPE_BF16,
            max_tokens * act_row_bytes,
            is_persistent=True,
            domain=DataDomain.WIRE_COMM,
            storage_codec=act_codec,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "dispatched_topk_weights": IRValue(
            "dispatched_topk_weights",
            (max_tokens, topk),
            MG_DTYPE_F32,
            max_tokens * weights_row_bytes,
            is_persistent=True,
            domain=DataDomain.ROUTER_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "dispatched_topk_ids": IRValue(
            "dispatched_topk_ids",
            (max_tokens, topk),
            MG_DTYPE_I32,
            max_tokens * ids_row_bytes,
            is_persistent=True,
            domain=DataDomain.ROUTER_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "partial_out": IRValue(
            "partial_out",
            (max_tokens, hidden_dim),
            MG_DTYPE_BF16,
            max_tokens * hidden_dim * 2,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
        "combined_out": IRValue(
            "combined_out",
            (max_tokens, hidden_dim),
            MG_DTYPE_BF16,
            max_tokens * hidden_dim * 2,
            is_persistent=True,
            domain=DataDomain.RESIDUAL_ACT,
            mem_scope=MemScope.LOCAL_HBM,
        ),
    }
    if has_scale:
        values["a1q_scale"] = IRValue(
            "a1q_scale",
            (max_tokens, hidden_dim // 16),
            MG_DTYPE_BF16,
            max_tokens * scale_row_bytes,
            is_persistent=True,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.LOCAL_HBM,
        )
        values["dispatched_scale"] = IRValue(
            "dispatched_scale",
            (max_tokens, hidden_dim // 16),
            MG_DTYPE_BF16,
            max_tokens * scale_row_bytes,
            is_persistent=True,
            domain=DataDomain.WIRE_COMM,
            mem_scope=MemScope.LOCAL_HBM,
        )

    dispatch_inputs = ["a1q", "topk_weights", "topk_ids"]
    dispatch_outputs = [
        "dispatched_a1q",
        "dispatched_topk_weights",
        "dispatched_topk_ids",
    ]
    if has_scale:
        dispatch_inputs.append("a1q_scale")
        dispatch_outputs.append("dispatched_scale")

    dispatch_witness = EquivalenceWitness(
        kind="weak_bisim",
        rule="ep_ipc_p2p_ag_rs_bisim",
        achieved_snr_db=52.0,
        eps_kl=0.0,
    )
    norm_wire = _normalize_wire_codec(wire_codec)
    if norm_wire == "bf16":
        combine_witness = dispatch_witness
        combine_numerics = NumericsContract.BIT_EXACT
        combine_codec_id = "bf16"
        combine_codomain = ExecCodomain.MPP_F16
        plan_numerics = NumericsContract.BIT_EXACT
        plan_witnesses: tuple[EquivalenceWitness, ...] = (dispatch_witness,)
        combine_extra_attrs: dict[str, Any] = {}
    else:
        codec_meta = {
            "had_int8": ("had_int8_wire_v1", 38.0, 0.00103, 8.5, _HAD8_BLOCK_BYTES),
            "had_int6_pk": (
                "had_int6_wire_v1",
                32.5,
                0.00420,
                6.5,
                _HAD6_PK_BLOCK_BYTES,
            ),
        }[norm_wire]
        cid, snr_db, eps_kl, bpe, blk_bytes = codec_meta
        combine_witness = EquivalenceWitness(
            kind="approx_variant",
            rule=f"ep_ipc_p2p_fwht64_{wire_codec}_combine",
            achieved_snr_db=snr_db,
            eps_kl=eps_kl,
            avg_bpe=bpe,
        )
        combine_numerics = NumericsContract.APPROX_VARIANT
        combine_codec_id = cid
        combine_codomain = ExecCodomain.MPP_I8
        plan_numerics = NumericsContract.APPROX_VARIANT
        plan_witnesses = (dispatch_witness, combine_witness)
        combine_extra_attrs = {
            "wire_codec": wire_codec,
            "min_compress_bytes": int(min_compress_bytes),
            "block_elems": _HAD_BLOCK_ELEMS,
            "block_bytes": blk_bytes,
            "wire_compression_ratio": 16.0 / bpe,
        }

    sync_cert = {
        "uniform_barrier_ok": True,
        "rank_pairing_ok": True,
        "sync_mode": "device_monotonic_epoch",
        "retire_verified": True,
        "comm_group": "ep_ipc_p2p",
        "scope": "system_ptx_release_acquire",
    }

    dispatch_node = IRNode(
        kind=MG_OP_ACT_WIRE_CODEC,
        mg_dtype=MG_DTYPE_BF16,
        inputs=dispatch_inputs,
        outputs=dispatch_outputs,
        u=[max_tokens, hidden_dim, topk, ep_size, 0, 0, 0, 0],
        effects=EffectSpec(
            reads=tuple(dispatch_inputs),
            writes=tuple(dispatch_outputs),
            mutates=("dispatch_buf", "flags_buf"),
            collective=CollectiveEffect(
                kind="ep_ipc_dispatch",
                alg_class=ALG_C0_COMM,
                red_op=0,
                group_ranks=(0, 1),
                group_name="ep_ipc_p2p",
                payload_count=len(dispatch_inputs),
                sync_mode="device_monotonic_epoch",
            ),
        ),
        numerics=NumericsContract.BIT_EXACT,
        attrs={
            "codec_id": "bf16",
            "exec_codomain": int(ExecCodomain.MPP_F16),
            "comm_group": "ep_ipc_p2p",
            "ep_size": ep_size,
            "peer_compaction_eager": True,
        },
    )
    combine_node = IRNode(
        kind=MG_OP_ALLREDUCE,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["partial_out"],
        outputs=["combined_out"],
        u=[max_tokens, hidden_dim, ep_size, 0, 0, 0, 0, 0],
        effects=EffectSpec(
            reads=("partial_out",),
            writes=("combined_out",),
            mutates=("combine_buf", "flags_buf"),
            collective=CollectiveEffect(
                kind="ep_ipc_combine",
                alg_class=ALG_C0_COMM,
                red_op=0,
                group_ranks=(0, 1),
                group_name="ep_ipc_p2p",
                payload_count=1,
                sync_mode="device_monotonic_epoch",
            ),
        ),
        numerics=combine_numerics,
        attrs={
            "codec_id": combine_codec_id,
            "exec_codomain": int(combine_codomain),
            "comm_group": "ep_ipc_p2p",
            "ep_size": ep_size,
            **combine_extra_attrs,
        },
    )

    certs = (
        LoweringCertificate(
            node_idx=0,
            witnesses=(dispatch_witness,),
            uniform_barrier_ok=True,
            p2p_sync_cert=dict(sync_cert),
            alignment_ok=True,
            workspace_scope_id=scope_id,
        ),
        LoweringCertificate(
            node_idx=1,
            witnesses=(combine_witness,),
            uniform_barrier_ok=True,
            p2p_sync_cert=dict(sync_cert),
            alignment_ok=True,
            workspace_scope_id=scope_id,
        ),
    )

    ir_graph = MeshIRGraph(nodes=[dispatch_node, combine_node], values=values)
    contract = WorkloadContract(
        numerics=plan_numerics,
        mandatory_features=("cudagraph",),
    )
    eff_digest = (
        digest or f"ep{ep_size}_ipc_{wire_codec}_m{max_tokens}_h{hidden_dim}"
    )
    return build_compiled_op_plan(
        op_kind="ep_ipc_p2p_all2all",
        target=target,
        contract=contract,
        profile_id=profile_id,
        ir_graph=ir_graph,
        workspace_plan=workspace_plan,
        witnesses=plan_witnesses,
        digest=eff_digest,
        certificates=certs,
    )


@dataclass(frozen=True)
class _CompactionContext:
    m_local: int
    m_peer_sent: int
    m_peer_recv: int
    peer_indices: torch.Tensor


class MeshIpcP2pEpAll2AllManager(_VllmAll2AllManagerBase):  # type: ignore[misc]
    """Two-rank CUDA-IPC P2P EP all2all manager implementing ``All2AllManagerBase``.

    Uses two disjoint symmetric regions (``dispatch_buf`` and ``combine_buf``)
    with separate system-scope monotonic sequence flags (``dispatch_flag`` and
    ``combine_flag``) and device-resident ``dev_seq``/``dev_done`` counters,
    guaranteeing zero cross-layer data races and full CUDA graph replay safety.
    """

    def __init__(
        self,
        cpu_group: Any,
        device_group: Any = None,
        tcp_store_group: Any = None,
        device_communicator: Any = None,
        *,
        ep_size: int = 2,
        wire_codec: str = "bf16",
        min_compress_bytes: int = DEFAULT_MIN_COMPRESS_BYTES,
        bundle_digest: str = "",
        max_tokens: int = 8192,
        max_hidden_bytes: int = 16384,
        enable_peer_compaction: bool | None = None,
        nvfp4_dispatch_min_m_post: int = DEFAULT_NVFP4_DISPATCH_MIN_M_POST,
        dispatch_had6_min_m: int = DEFAULT_DISPATCH_HAD6_MIN_M,
        lib_path: str | Path | None = None,
        _cpu_sim_state: dict[str, Any] | None = None,
    ) -> None:
        _validate_ep_ipc_options(
            ep_size=ep_size,
            wire_codec=wire_codec,
            min_compress_bytes=min_compress_bytes,
        )
        if max_tokens <= 0 or max_hidden_bytes <= 0:
            raise EpIpcPlanError(
                f"max_tokens and max_hidden_bytes must be positive, got "
                f"({max_tokens}, {max_hidden_bytes})"
            )
        if enable_peer_compaction is not None and not isinstance(
            enable_peer_compaction, bool
        ):
            raise EpIpcPlanError(
                "enable_peer_compaction must be a bool or None, got "
                f"{enable_peer_compaction!r}"
            )
        if (
            isinstance(nvfp4_dispatch_min_m_post, bool)
            or not isinstance(nvfp4_dispatch_min_m_post, int)
            or nvfp4_dispatch_min_m_post < 0
        ):
            raise EpIpcPlanError(
                "nvfp4_dispatch_min_m_post must be a non-negative int, got "
                f"{nvfp4_dispatch_min_m_post!r}"
            )
        if (
            isinstance(dispatch_had6_min_m, bool)
            or not isinstance(dispatch_had6_min_m, int)
            or dispatch_had6_min_m < 0
        ):
            raise EpIpcPlanError(
                "dispatch_had6_min_m must be a non-negative int, got "
                f"{dispatch_had6_min_m!r}"
            )

        self.ep_size = int(ep_size)
        self.wire_codec = str(wire_codec)
        self.min_compress_bytes = int(min_compress_bytes)
        self.bundle_digest = str(bundle_digest)
        self.max_tokens = int(max_tokens)
        self.tile_rows = self.max_tokens
        self.max_hidden_bytes = int(max_hidden_bytes)
        self.enable_peer_compaction: bool | None = enable_peer_compaction
        self.nvfp4_dispatch_min_m_post = int(nvfp4_dispatch_min_m_post)
        self.dispatch_had6_min_m = int(dispatch_had6_min_m)
        self.vc_id: int = 0
        self._destroyed = False
        self._active_compaction: _CompactionContext | None = None
        self.last_dispatch_wire_bytes: int = 0
        self.last_dispatch_bf16_baseline_bytes: int = 0
        self.last_dispatch_codec_used: str = "bf16"
        self.last_dispatch_quant_commuted: bool = False
        self.last_combine_wire_bytes: int = 0
        self.last_combine_bf16_baseline_bytes: int = 0
        self.last_combine_codec_used: str = "bf16"
        self.last_peer_tokens_sent: int = 0
        self.last_peer_tokens_received: int = 0

        min_codec_row_bytes = _wire_row_bytes(
            max(1, self.max_hidden_bytes // 2), self.wire_codec
        )
        eff_combine_row_bytes = max(self.max_hidden_bytes, min_codec_row_bytes)
        layout = _compute_arena_layout(
            dispatch_bytes=self.max_tokens
            * (self.max_hidden_bytes + _DISPATCH_META_BYTES_PER_TOKEN),
            combine_bytes=self.max_tokens * eff_combine_row_bytes,
        )
        self._layout = layout
        self.dispatch_capacity_bytes = layout.dispatch_bytes
        self.combine_capacity_bytes = layout.combine_bytes
        self.total_arena_bytes = layout.total_bytes

        if _cpu_sim_state is not None:
            self._init_cpu_sim_backend(_cpu_sim_state)
            return

        if _VllmAll2AllManagerBase is object:
            raise RuntimeError(
                "vllm.distributed All2AllManagerBase is required for "
                "non-simulated MeshIpcP2pEpAll2AllManager initialization"
            )
        super().__init__(cpu_group, tcp_store_group)

        from vllm.distributed.parallel_state import get_pcp_group

        self.pcp_group = get_pcp_group()
        self.pcp_world_size = self.pcp_group.world_size
        self.pcp_rank = self.pcp_group.rank_in_group

        if self.world_size != _SUPPORTED_EP_SIZE:
            raise EpIpcPlanError(
                f"MeshIpcP2pEpAll2AllManager requires world_size=2, "
                f"got {self.world_size}"
            )
        if self.internode:
            raise EpIpcPlanError(
                "MeshIpcP2pEpAll2AllManager requires intra-node ranks"
            )

        resolved_dg = (
            device_group
            if device_group is not None
            else getattr(device_communicator, "device_group", None)
        )
        if resolved_dg is None:
            raise EpIpcPlanError(
                "MeshIpcP2pEpAll2AllManager requires a valid CUDA device_group"
            )
        self.device_group = resolved_dg
        self.device_communicator = device_communicator

        dev = getattr(device_communicator, "device", None)
        if dev is None:
            if not torch.cuda.is_available():
                raise EpIpcPlanError(
                    "MeshIpcP2pEpAll2AllManager requires CUDA when not in CPU sim"
                )
            dev = torch.device("cuda", torch.cuda.current_device())
        else:
            dev = torch.device(dev)
        if dev.type != "cuda":
            raise EpIpcPlanError(
                f"MeshIpcP2pEpAll2AllManager requires a CUDA device, got {dev}"
            )
        self.device = dev
        self.peer_rank = 1 - self.rank
        self._sizes_provider: Callable[[int], list[int]] | None = None
        self._backend = "cuda"
        self._init_cuda_backend(lib_path=lib_path)

    def _init_cpu_sim_backend(self, sim: dict[str, Any]) -> None:
        self.cpu_group = None
        self.device_group = None
        self.tcp_store_group = None
        self.device_communicator = None
        self.rank = int(sim["rank"])
        self.world_size = _SUPPORTED_EP_SIZE
        self.peer_rank = 1 - self.rank
        self.dp_world_size = int(sim["dp_world_size"])
        self.dp_rank = self.rank if self.dp_world_size > 1 else 0
        self.pcp_world_size = 1
        self.pcp_rank = 0
        self.internode = False
        self.support_fault_tolerance = False
        self.device = torch.device("cpu")
        self._backend = "cpu_sim"
        self._sizes_provider = sim.get("sizes_provider")

        self._lib = None
        self.symm_arena = sim["local_arena"]
        self.peer_arena = sim["peer_arena"]
        self.handle = None
        self.ctrl_local = torch.zeros((16,), dtype=torch.uint32, device="cpu")
        self._sim_dispatch_cond: threading.Condition = sim["dispatch_cond"]
        self._sim_combine_cond: threading.Condition = sim["combine_cond"]
        self._local_dispatch_buf = self.symm_arena[
            self._layout.dispatch_offset : self._layout.dispatch_offset
            + self._layout.dispatch_bytes
        ]
        self._peer_dispatch_buf = self.peer_arena[
            self._layout.dispatch_offset : self._layout.dispatch_offset
            + self._layout.dispatch_bytes
        ]
        self._local_combine_buf = self.symm_arena[
            self._layout.combine_offset : self._layout.combine_offset
            + self._layout.combine_bytes
        ]
        self._peer_combine_buf = self.peer_arena[
            self._layout.combine_offset : self._layout.combine_offset
            + self._layout.combine_bytes
        ]
        pc_off = self._layout.peer_count_offset
        self._local_peer_count_view = self.symm_arena[
            pc_off : pc_off + 8
        ].view(torch.int64)
        self._compact_counts_view = self.symm_arena[
            pc_off : pc_off + 16
        ].view(torch.int64)
        self._compact_cnt_dev = self.symm_arena[
            pc_off + 8 : pc_off + 12
        ].view(torch.int32)
        self._peer_peer_count_view = self.peer_arena[
            pc_off : pc_off + 8
        ].view(torch.int64)

    def _init_cuda_backend(self, *, lib_path: str | Path | None) -> None:
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self._lib = load_sm120_ep_ipc_lib(lib_path)

        local_idx = (
            torch.cuda.current_device()
            if self.device.index is None
            else int(self.device.index)
        )
        peer_idx_tensor = torch.tensor(
            [local_idx], dtype=torch.int32, device=self.device
        )
        gathered_idx = [torch.empty_like(peer_idx_tensor) for _ in range(2)]
        dist.all_gather(gathered_idx, peer_idx_tensor, group=self.device_group)
        peer_idx = int(gathered_idx[self.peer_rank].item())
        _enable_p2p_peer(local_idx, peer_idx)

        self.symm_arena = symm_mem.empty(
            (self.total_arena_bytes,), dtype=torch.uint8, device=self.device
        )
        self.handle = symm_mem.rendezvous(
            self.symm_arena, self.device_group.group_name
        )
        self.peer_arena = self.handle.get_buffer(
            self.peer_rank, self.symm_arena.shape, torch.uint8
        )
        self.symm_arena[self._layout.flags_offset :].zero_()
        self.ctrl_local = torch.zeros((16,), dtype=torch.uint32, device=self.device)
        self._compact_idx_buf = torch.empty(
            (self.max_tokens,), dtype=torch.int32, device=self.device
        )
        self.handle.barrier()

        self._local_dispatch_buf = self.symm_arena[
            self._layout.dispatch_offset : self._layout.dispatch_offset
            + self._layout.dispatch_bytes
        ]
        self._local_combine_buf = self.symm_arena[
            self._layout.combine_offset : self._layout.combine_offset
            + self._layout.combine_bytes
        ]
        pc_off = self._layout.peer_count_offset
        self._local_peer_count_view = self.symm_arena[
            pc_off : pc_off + 8
        ].view(torch.int64)
        self._compact_counts_view = self.symm_arena[
            pc_off : pc_off + 16
        ].view(torch.int64)
        self._compact_cnt_dev = self.symm_arena[
            pc_off + 8 : pc_off + 12
        ].view(torch.int32)

        local_base = int(self.symm_arena.data_ptr())
        peer_base = int(self.peer_arena.data_ptr())
        ctrl_base = int(self.ctrl_local.data_ptr())

        self._local_dispatch_ptr = local_base + self._layout.dispatch_offset
        self._peer_dispatch_ptr = peer_base + self._layout.dispatch_offset
        self._local_combine_ptr = local_base + self._layout.combine_offset
        self._peer_combine_ptr = peer_base + self._layout.combine_offset
        self._local_dispatch_flag_ptr = local_base + self._layout.dispatch_flag_offset
        self._peer_dispatch_flag_ptr = peer_base + self._layout.dispatch_flag_offset
        self._local_combine_flag_ptr = local_base + self._layout.combine_flag_offset
        self._peer_combine_flag_ptr = peer_base + self._layout.combine_flag_offset
        self._local_peer_count_ptr = local_base + pc_off
        self._peer_peer_count_ptr = peer_base + pc_off

        self._dev_dispatch_seq_ptr = ctrl_base + 0
        self._dev_dispatch_done_ptr = ctrl_base + 4
        self._dev_combine_seq_ptr = ctrl_base + 8
        self._dev_combine_done_ptr = ctrl_base + 12

    @classmethod
    def create_cpu_pair(
        cls,
        *,
        max_tokens: int = 8192,
        max_hidden_bytes: int = 16384,
        ep_size: int = 2,
        wire_codec: str = "bf16",
        min_compress_bytes: int = DEFAULT_MIN_COMPRESS_BYTES,
        bundle_digest: str = "",
        dp_world_size: int = 2,
        enable_peer_compaction: bool | None = None,
        nvfp4_dispatch_min_m_post: int = DEFAULT_NVFP4_DISPATCH_MIN_M_POST,
        dispatch_had6_min_m: int = DEFAULT_DISPATCH_HAD6_MIN_M,
        sizes_provider: Callable[[int], list[int]] | None = None,
    ) -> tuple[MeshIpcP2pEpAll2AllManager, MeshIpcP2pEpAll2AllManager]:
        """Construct a paired two-rank CPU-simulated IPC arena for unit tests."""
        _validate_ep_ipc_options(
            ep_size=ep_size,
            wire_codec=wire_codec,
            min_compress_bytes=min_compress_bytes,
        )
        min_codec_row_bytes = _wire_row_bytes(
            max(1, max_hidden_bytes // 2), wire_codec
        )
        eff_combine_row_bytes = max(max_hidden_bytes, min_codec_row_bytes)
        layout = _compute_arena_layout(
            dispatch_bytes=max_tokens
            * (max_hidden_bytes + _DISPATCH_META_BYTES_PER_TOKEN),
            combine_bytes=max_tokens * eff_combine_row_bytes,
        )
        arena0 = torch.zeros((layout.total_bytes,), dtype=torch.uint8, device="cpu")
        arena1 = torch.zeros((layout.total_bytes,), dtype=torch.uint8, device="cpu")
        dispatch_cond = threading.Condition()
        combine_cond = threading.Condition()

        mgr0 = cls(
            cpu_group=None,
            ep_size=ep_size,
            wire_codec=wire_codec,
            min_compress_bytes=min_compress_bytes,
            bundle_digest=bundle_digest,
            max_tokens=max_tokens,
            max_hidden_bytes=max_hidden_bytes,
            enable_peer_compaction=enable_peer_compaction,
            nvfp4_dispatch_min_m_post=nvfp4_dispatch_min_m_post,
            dispatch_had6_min_m=dispatch_had6_min_m,
            _cpu_sim_state={
                "rank": 0,
                "dp_world_size": dp_world_size,
                "local_arena": arena0,
                "peer_arena": arena1,
                "dispatch_cond": dispatch_cond,
                "combine_cond": combine_cond,
                "sizes_provider": sizes_provider,
            },
        )
        mgr1 = cls(
            cpu_group=None,
            ep_size=ep_size,
            wire_codec=wire_codec,
            min_compress_bytes=min_compress_bytes,
            bundle_digest=bundle_digest,
            max_tokens=max_tokens,
            max_hidden_bytes=max_hidden_bytes,
            enable_peer_compaction=enable_peer_compaction,
            nvfp4_dispatch_min_m_post=nvfp4_dispatch_min_m_post,
            dispatch_had6_min_m=dispatch_had6_min_m,
            _cpu_sim_state={
                "rank": 1,
                "dp_world_size": dp_world_size,
                "local_arena": arena1,
                "peer_arena": arena0,
                "dispatch_cond": dispatch_cond,
                "combine_cond": combine_cond,
                "sizes_provider": sizes_provider,
            },
        )
        return mgr0, mgr1

    def _ensure_alive(self) -> None:
        if self._destroyed:
            raise RuntimeError("MeshIpcP2pEpAll2AllManager has been destroyed")

    def _get_comm_group(self, is_sequence_parallel: bool) -> Any:
        from vllm.distributed.parallel_state import (
            get_dp_group,
            get_ep_group,
            get_pcp_group,
        )

        if is_sequence_parallel:
            return get_ep_group()
        if self.dp_world_size > 1:
            return get_dp_group()
        return get_pcp_group()

    def _get_sizes(
        self, num_local_tokens: int, is_sequence_parallel: bool
    ) -> list[int]:
        if self._sizes_provider is not None:
            sizes = list(self._sizes_provider(num_local_tokens))
        elif self.dp_world_size == 1:
            comm_group = (
                self._get_comm_group(is_sequence_parallel)
                if self._backend == "cuda"
                else None
            )
            w_size = (
                comm_group.world_size
                if comm_group is not None
                else self.world_size
            )
            sizes = [int(num_local_tokens)] * w_size
        else:
            from vllm.forward_context import get_forward_context

            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is None:
                raise RuntimeError("dp_metadata is required for DP > 1 dispatch")
            raw_sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
            if raw_sizes is None:
                raise RuntimeError("dp_metadata local_sizes is None")
            sizes = [int(s) for s in raw_sizes]

        if len(sizes) != _SUPPORTED_EP_SIZE or any(s < 0 for s in sizes):
            raise EpIpcPlanError(
                f"Expected 2 non-negative rank token counts, got {sizes!r}"
            )
        return sizes

    def _cuda_stream_ptr(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(torch.cuda.current_stream(self.device).cuda_stream))

    def _sim_barrier_exchange(
        self,
        cond: threading.Condition,
        *,
        flag_offset: int,
        seq_slot: int,
        label: str,
    ) -> None:
        target = int(self.ctrl_local[seq_slot].item()) + 1
        peer_flag = self.peer_arena[flag_offset : flag_offset + 4].view(torch.uint32)
        local_flag = self.symm_arena[flag_offset : flag_offset + 4].view(torch.uint32)
        with cond:
            peer_flag[0] = target
            cond.notify_all()
            ok = cond.wait_for(
                lambda: int(local_flag[0].item()) >= target,
                timeout=_SIM_WAIT_TIMEOUT_S,
            )
            if not ok:
                raise TimeoutError(
                    f"Rank {self.rank} timed out waiting on {label}_flag={target}"
                )
        self.ctrl_local[seq_slot] = target

    def _run_dispatch_push_and_wait(
        self,
        segments: list[tuple[torch.Tensor, int, int, int]],
        *,
        peer_only: bool = False,
    ) -> None:
        if self._backend == "cpu_sim":
            for tensor, write_off, write_bytes, _seg_off in segments:
                if write_bytes > 0:
                    src_u8 = tensor.view(torch.uint8).reshape(-1)
                    if not peer_only:
                        self._local_dispatch_buf[
                            write_off : write_off + write_bytes
                        ].copy_(src_u8)
                    self._peer_dispatch_buf[
                        write_off : write_off + write_bytes
                    ].copy_(src_u8)
            self._sim_barrier_exchange(
                self._sim_dispatch_cond,
                flag_offset=self._layout.dispatch_flag_offset,
                seq_slot=0,
                label="dispatch",
            )
            return

        assert self._lib is not None
        stream = self._cuda_stream_ptr()

        if len(segments) > 4:
            for tensor, write_off, write_bytes, _seg_off in segments[:-4]:
                if write_bytes > 0:
                    local_dst = (
                        0 if peer_only else self._local_dispatch_ptr + write_off
                    )
                    rc = self._lib.sm120_ep_ipc_copy_u8(
                        ctypes.c_void_p(int(tensor.data_ptr())),
                        ctypes.c_void_p(local_dst),
                        ctypes.c_void_p(self._peer_dispatch_ptr + write_off),
                        ctypes.c_int64(write_bytes),
                        stream,
                    )
                    _check_cuda_rc(rc, "sm120_ep_ipc_copy_u8")

        tail_segs = segments[-4:]
        pub = Sm120TilePublishDesc()
        pub.wire_codec = SM120_TILE_CODEC_RAW_U8
        pub.index_mode = SM120_TILE_IDX_CONTIG
        pub.vc_id = self.vc_id
        pub.dev_seq = ctypes.c_void_p(self._dev_dispatch_seq_ptr)
        pub.dev_done = ctypes.c_void_p(self._dev_dispatch_done_ptr)
        pub.peer_flag = ctypes.c_void_p(self._peer_dispatch_flag_ptr)
        if tail_segs:
            t0, w0, b0, _ = tail_segs[0]
            if b0 > 0:
                pub.src = ctypes.c_void_p(int(t0.data_ptr()))
                pub.local_dst = ctypes.c_void_p(
                    0 if peer_only else self._local_dispatch_ptr + w0
                )
                pub.peer_dst = ctypes.c_void_p(self._peer_dispatch_ptr + w0)
                pub.num_rows = 1
                pub.row_elems = b0
            aux_count = 0
            for t_i, w_i, b_i, _ in tail_segs[1:]:
                if b_i > 0:
                    pub.aux_src[aux_count] = ctypes.c_void_p(int(t_i.data_ptr()))
                    pub.aux_local_dst[aux_count] = ctypes.c_void_p(
                        0 if peer_only else self._local_dispatch_ptr + w_i
                    )
                    pub.aux_peer_dst[aux_count] = ctypes.c_void_p(
                        self._peer_dispatch_ptr + w_i
                    )
                    pub.aux_row_bytes[aux_count] = b_i
                    aux_count += 1
            pub.num_aux = aux_count
        rc = self._lib.sm120_tile_publish(ctypes.byref(pub), stream)
        _check_cuda_rc(rc, "sm120_tile_publish(dispatch_raw)")

        wait = Sm120TileAwaitFoldDesc()
        wait.vc_id = self.vc_id
        wait.local_flag = ctypes.c_void_p(self._local_dispatch_flag_ptr)
        wait.dev_seq = ctypes.c_void_p(self._dev_dispatch_seq_ptr)
        rc = self._lib.sm120_tile_await_fold(ctypes.byref(wait), stream)
        _check_cuda_rc(rc, "sm120_tile_await_fold(dispatch_wait)")

    def _compute_peer_indices(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor,
    ) -> torch.Tensor:
        if topk_ids.device != self.device or expert_map.device != self.device:
            raise EpIpcPlanError(
                f"Compaction tensors must live on {self.device}, got "
                f"{topk_ids.device} and {expert_map.device}"
            )
        if topk_ids.ndim != 2:
            raise EpIpcPlanError(
                f"topk_ids must be 2D [M_local, topk], got {tuple(topk_ids.shape)}"
            )
        if expert_map.ndim != 1:
            raise EpIpcPlanError(
                f"expert_map must be 1D [num_experts], got {tuple(expert_map.shape)}"
            )
        if self._backend == "cpu_sim":
            return compact_peer_mask_cpu(topk_ids, expert_map)

        assert self._lib is not None
        m_local = int(topk_ids.shape[0])
        topk = int(topk_ids.shape[1])
        num_experts = int(expert_map.shape[0])
        if m_local == 0 or topk == 0 or num_experts == 0:
            self._compact_cnt_dev.zero_()
            return self._compact_idx_buf[:0]
        if m_local > int(self._compact_idx_buf.numel()):
            self._compact_idx_buf = torch.empty(
                (m_local,), dtype=torch.int32, device=self.device
            )
        ids_c = topk_ids.contiguous()
        emap_c = expert_map.to(torch.int32).contiguous()
        is_i64 = 1 if ids_c.dtype == torch.int64 else 0
        if not is_i64 and ids_c.dtype != torch.int32:
            ids_c = ids_c.to(torch.int32)
        stream = self._cuda_stream_ptr()
        rc = self._lib.sm120_ep_ipc_compact_peer_mask(
            ctypes.c_void_p(int(ids_c.data_ptr())),
            ctypes.c_void_p(int(emap_c.data_ptr())),
            ctypes.c_void_p(int(self._compact_idx_buf.data_ptr())),
            ctypes.c_void_p(int(self._compact_cnt_dev.data_ptr())),
            ctypes.c_int64(m_local),
            ctypes.c_int(topk),
            ctypes.c_int(num_experts),
            ctypes.c_int(is_i64),
            stream,
        )
        _check_cuda_rc(rc, "sm120_ep_ipc_compact_peer_mask")
        return self._compact_idx_buf

    def _gather_segments_compacted(
        self,
        tensors: list[torch.Tensor],
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor,
        *,
        is_sequence_parallel: bool = False,
    ) -> list[torch.Tensor]:
        self._ensure_alive()
        num_local_tokens = int(tensors[0].shape[0])
        sizes = self._get_sizes(num_local_tokens, is_sequence_parallel)
        if sizes[self.rank] != num_local_tokens:
            raise EpIpcPlanError(
                f"Rank {self.rank} token count {num_local_tokens} != "
                f"expected sizes[{self.rank}]={sizes[self.rank]}"
            )
        total_m = sizes[0] + sizes[1]
        if total_m > self.max_tokens:
            raise EpIpcPlanError(
                f"Total dispatched tokens {total_m} exceeds arena "
                f"max_tokens={self.max_tokens}"
            )
        m_peer_local = sizes[self.peer_rank]

        prepared: list[
            tuple[torch.Tensor, int, int, tuple[int, ...], torch.dtype]
        ] = []
        cur_off = 0
        row_bytes_sum = 0
        for t in tensors:
            if t.device != self.device:
                raise EpIpcPlanError(
                    f"Tensor device {t.device} != manager device {self.device}"
                )
            if int(t.shape[0]) != num_local_tokens:
                raise EpIpcPlanError(
                    f"All dispatched tensors must share dim 0={num_local_tokens}, "
                    f"got {tuple(t.shape)}"
                )
            tc = t.contiguous()
            tail = tuple(int(d) for d in tc.shape[1:])
            row_bytes = math.prod(tail) * tc.element_size()
            seg_total_bytes = total_m * row_bytes
            seg_off = cur_off
            cur_off = _align_up(seg_off + seg_total_bytes, _ARENA_ALIGN_BYTES)
            prepared.append((tc, seg_off, row_bytes, tail, tc.dtype))
            row_bytes_sum += row_bytes

        if cur_off > self.dispatch_capacity_bytes:
            raise EpIpcPlanError(
                f"Compacted dispatch payload {cur_off} bytes exceeds arena capacity "
                f"{self.dispatch_capacity_bytes} bytes"
            )

        peer_indices = self._compute_peer_indices(topk_ids, expert_map)
        if self._backend == "cpu_sim":
            p_self = int(peer_indices.numel())
            idx_i64 = peer_indices.to(torch.int64) if p_self > 0 else None
            self._peer_peer_count_view[0] = p_self
            for tc, seg_off, row_bytes, _tail, _dtype in prepared:
                if num_local_tokens > 0 and row_bytes > 0:
                    self._local_dispatch_buf[
                        seg_off : seg_off + num_local_tokens * row_bytes
                    ].copy_(tc.view(torch.uint8).reshape(-1))
                if idx_i64 is not None and row_bytes > 0:
                    peer_off = seg_off + m_peer_local * row_bytes
                    self._peer_dispatch_buf[
                        peer_off : peer_off + p_self * row_bytes
                    ].copy_(tc[idx_i64].contiguous().view(torch.uint8).reshape(-1))
            self._sim_barrier_exchange(
                self._sim_dispatch_cond,
                flag_offset=self._layout.dispatch_flag_offset,
                seq_slot=0,
                label="dispatch",
            )
            p_peer = int(self._local_peer_count_view[0].item())
        else:
            assert self._lib is not None
            stream = self._cuda_stream_ptr()
            peer_idx_ptr = (
                int(peer_indices.data_ptr()) if num_local_tokens > 0 else 0
            )
            dev_cnt_ptr = int(self._compact_cnt_dev.data_ptr())
            for chunk_start in range(0, max(1, len(prepared)), 4):
                chunk = prepared[chunk_start : chunk_start + 4]
                is_last = chunk_start + 4 >= len(prepared)
                pub = Sm120TilePublishDesc()
                pub.wire_codec = SM120_TILE_CODEC_RAW_U8
                pub.index_mode = SM120_TILE_IDX_GATHER
                pub.row_indices = ctypes.c_void_p(peer_idx_ptr)
                pub.dev_row_count = ctypes.c_void_p(dev_cnt_ptr)
                pub.peer_count_dst = ctypes.c_void_p(
                    self._peer_peer_count_ptr if is_last else 0
                )
                pub.src_row_limit = num_local_tokens
                pub.vc_id = self.vc_id
                pub.dev_seq = ctypes.c_void_p(
                    self._dev_dispatch_seq_ptr if is_last else 0
                )
                pub.dev_done = ctypes.c_void_p(
                    self._dev_dispatch_done_ptr if is_last else 0
                )
                pub.peer_flag = ctypes.c_void_p(
                    self._peer_dispatch_flag_ptr if is_last else 0
                )
                if chunk:
                    tc0, seg0, rb0, _t0, _d0 = chunk[0]
                    if num_local_tokens > 0 and rb0 > 0:
                        pub.src = ctypes.c_void_p(int(tc0.data_ptr()))
                        pub.local_dst = ctypes.c_void_p(
                            self._local_dispatch_ptr + seg0
                        )
                        pub.peer_dst = ctypes.c_void_p(
                            self._peer_dispatch_ptr + seg0 + m_peer_local * rb0
                        )
                        pub.row_elems = rb0
                    aux_count = 0
                    for tc_i, seg_i, rb_i, _ti, _di in chunk[1:]:
                        if num_local_tokens > 0 and rb_i > 0:
                            pub.aux_src[aux_count] = ctypes.c_void_p(
                                int(tc_i.data_ptr())
                            )
                            pub.aux_local_dst[aux_count] = ctypes.c_void_p(
                                self._local_dispatch_ptr + seg_i
                            )
                            pub.aux_peer_dst[aux_count] = ctypes.c_void_p(
                                self._peer_dispatch_ptr + seg_i + m_peer_local * rb_i
                            )
                            pub.aux_row_bytes[aux_count] = rb_i
                            aux_count += 1
                    pub.num_aux = aux_count
                rc = self._lib.sm120_tile_publish(ctypes.byref(pub), stream)
                _check_cuda_rc(rc, "sm120_tile_publish(dispatch_gather)")

            wait = Sm120TileAwaitFoldDesc()
            wait.vc_id = self.vc_id
            wait.local_flag = ctypes.c_void_p(self._local_dispatch_flag_ptr)
            wait.dev_seq = ctypes.c_void_p(self._dev_dispatch_seq_ptr)
            rc = self._lib.sm120_tile_await_fold(ctypes.byref(wait), stream)
            _check_cuda_rc(rc, "sm120_tile_await_fold(dispatch_gather_wait)")
            p_peer, p_self = (int(v) for v in self._compact_counts_view.tolist())
            peer_indices = peer_indices[:p_self]

        if p_peer < 0 or p_peer > m_peer_local or p_peer > self.max_tokens:
            raise EpIpcPlanError(
                f"Received compacted peer token count {p_peer} exceeds "
                f"bounds (m_peer_local={m_peer_local}, max_tokens={self.max_tokens})"
            )
        if p_self < 0 or p_self > num_local_tokens:
            raise EpIpcPlanError(
                f"Computed compacted local peer token count {p_self} exceeds "
                f"m_local={num_local_tokens}"
            )

        self.last_dispatch_wire_bytes = p_self * row_bytes_sum
        self.last_dispatch_bf16_baseline_bytes = p_self * row_bytes_sum
        self.last_dispatch_codec_used = "bf16"
        self.last_peer_tokens_sent = p_self
        self.last_peer_tokens_received = p_peer
        self._active_compaction = _CompactionContext(
            m_local=num_local_tokens,
            m_peer_sent=p_self,
            m_peer_recv=p_peer,
            peer_indices=peer_indices,
        )

        total_out_rows = num_local_tokens + p_peer
        views: list[torch.Tensor] = []
        for _tc, seg_off, row_bytes, tail, dtype in prepared:
            seg_bytes = total_out_rows * row_bytes
            raw = self._local_dispatch_buf[seg_off : seg_off + seg_bytes]
            views.append(raw.view(dtype).reshape((total_out_rows, *tail)))
        return views

    @staticmethod
    def _build_strip_mine_chunks(
        sizes: list[int], max_tile_total: int
    ) -> list[tuple[int, int, int, int]]:
        """Partition ``sizes=[m0, m1]`` into synchronized ``(s0, e0, s1, e1)`` tiles.

        Every tile satisfies ``(e0 - s0) + (e1 - s1) <= max_tile_total``, and
        both ranks derive the exact same tile schedule from ``sizes``.
        """
        m0, m1 = int(sizes[0]), int(sizes[1])
        if max_tile_total >= 2:
            chunk_cap = max_tile_total // 2
            n_chunks = max(
                1,
                (m0 + chunk_cap - 1) // chunk_cap,
                (m1 + chunk_cap - 1) // chunk_cap,
            )
            chunks: list[tuple[int, int, int, int]] = []
            for k in range(n_chunks):
                s0 = min(k * chunk_cap, m0)
                e0 = min(s0 + chunk_cap, m0)
                s1 = min(k * chunk_cap, m1)
                e1 = min(s1 + chunk_cap, m1)
                chunks.append((s0, e0, s1, e1))
            return chunks
        chunks = [(i, i + 1, 0, 0) for i in range(m0)]
        chunks.extend((m0, m0, j, j + 1) for j in range(m1))
        return chunks or [(0, 0, 0, 0)]

    def _retire_dispatch_chunk(self) -> None:
        """Retire local reads of ``_local_dispatch_buf`` before the next chunk."""
        self._run_dispatch_push_and_wait([])

    def _retire_combine_chunk(self) -> None:
        """Retire local reads of ``_local_combine_buf`` before the next chunk."""
        if self._backend == "cpu_sim":
            self._sim_barrier_exchange(
                self._sim_combine_cond,
                flag_offset=self._layout.combine_flag_offset,
                seq_slot=2,
                label="combine",
            )
            return
        assert self._lib is not None
        stream = self._cuda_stream_ptr()
        rc = self._lib.sm120_ep_ipc_combine_push_bf16(
            ctypes.c_void_p(0),
            ctypes.c_void_p(self._peer_combine_ptr),
            ctypes.c_int64(0),
            ctypes.c_void_p(self._dev_combine_seq_ptr),
            ctypes.c_void_p(self._dev_combine_done_ptr),
            ctypes.c_void_p(self._peer_combine_flag_ptr),
            stream,
        )
        _check_cuda_rc(rc, "sm120_ep_ipc_combine_push_bf16(retire)")
        rc = self._lib.sm120_ep_ipc_wait_and_bump(
            ctypes.c_void_p(self._local_combine_flag_ptr),
            ctypes.c_void_p(self._dev_combine_seq_ptr),
            stream,
        )
        _check_cuda_rc(rc, "sm120_ep_ipc_wait_and_bump(combine_retire)")

    def _gather_segments_strip_mined(
        self,
        tensors: list[torch.Tensor],
        *,
        sizes: list[int],
    ) -> list[torch.Tensor]:
        """Strip-mine eager dispatch across bounded ``tile_rows`` staging windows."""
        total_m = sizes[0] + sizes[1]
        tails = [tuple(int(d) for d in t.shape[1:]) for t in tensors]
        row_bytes_list = [
            math.prod(tail) * t.element_size() for t, tail in zip(tensors, tails)
        ]
        row_bytes_sum = sum(row_bytes_list)
        max_tile_total = self.max_tokens
        if row_bytes_sum > 0:

            def _chunk_layout_bytes(n_rows: int) -> int:
                return sum(
                    _align_up(n_rows * rb, _ARENA_ALIGN_BYTES)
                    for rb in row_bytes_list
                )

            if _chunk_layout_bytes(max_tile_total) > self.dispatch_capacity_bytes:
                align_pad = len(tensors) * _ARENA_ALIGN_BYTES
                avail = self.dispatch_capacity_bytes - align_pad
                approx = max(1, avail // row_bytes_sum) if avail > 0 else 1
                max_tile_total = min(max_tile_total, approx)
                while (
                    max_tile_total > 0
                    and _chunk_layout_bytes(max_tile_total)
                    > self.dispatch_capacity_bytes
                ):
                    max_tile_total -= 1
                if max_tile_total <= 0:
                    raise EpIpcPlanError(
                        f"Single dispatch row ({row_bytes_sum} bytes) exceeds "
                        f"arena capacity {self.dispatch_capacity_bytes} bytes"
                    )

        chunks = self._build_strip_mine_chunks(sizes, max_tile_total)
        outputs = [
            torch.empty((total_m, *tail), dtype=t.dtype, device=self.device)
            for t, tail in zip(tensors, tails)
        ]
        total_wire_bytes = 0
        for chunk_idx, (s0, e0, s1, e1) in enumerate(chunks):
            c0 = e0 - s0
            c1 = e1 - s1
            c_tot = c0 + c1
            my_s, my_e = (s0, e0) if self.rank == 0 else (s1, e1)
            my_c = my_e - my_s
            my_row_offset = 0 if self.rank == 0 else c0

            prepared: list[
                tuple[torch.Tensor, int, int, int, tuple[int, ...], torch.dtype]
            ] = []
            cur_off = 0
            for t, tail, row_bytes in zip(tensors, tails, row_bytes_list):
                tc = t[my_s:my_e].contiguous()
                seg_total_bytes = c_tot * row_bytes
                seg_off = cur_off
                cur_off = _align_up(seg_off + seg_total_bytes, _ARENA_ALIGN_BYTES)
                write_off = seg_off + my_row_offset * row_bytes
                write_bytes = my_c * row_bytes
                prepared.append((tc, write_off, write_bytes, seg_off, tail, tc.dtype))
                total_wire_bytes += write_bytes

            self._run_dispatch_push_and_wait(
                [(tc, wo, wb, so) for tc, wo, wb, so, _, _ in prepared]
            )
            for idx, (_tc, _wo, _wb, seg_off, tail, dtype) in enumerate(prepared):
                row_bytes = row_bytes_list[idx]
                seg_total_bytes = c_tot * row_bytes
                raw = self._local_dispatch_buf[seg_off : seg_off + seg_total_bytes]
                view = raw.view(dtype).reshape((c_tot, *tail))
                if c0 > 0:
                    outputs[idx][s0:e0].copy_(view[:c0])
                if c1 > 0:
                    outputs[idx][sizes[0] + s1 : sizes[0] + e1].copy_(
                        view[c0 : c0 + c1]
                    )
            if chunk_idx + 1 < len(chunks):
                self._retire_dispatch_chunk()

        self.last_dispatch_wire_bytes = total_wire_bytes
        self.last_dispatch_bf16_baseline_bytes = total_wire_bytes
        self.last_dispatch_codec_used = "bf16"
        self.last_peer_tokens_sent = sizes[self.rank]
        self.last_peer_tokens_received = sizes[self.peer_rank]
        return outputs

    def _gather_segments(
        self,
        tensors: list[torch.Tensor],
        *,
        is_sequence_parallel: bool,
    ) -> list[torch.Tensor]:
        self._ensure_alive()
        self._active_compaction = None
        num_local_tokens = int(tensors[0].shape[0])
        sizes = self._get_sizes(num_local_tokens, is_sequence_parallel)
        if sizes[self.rank] != num_local_tokens:
            raise EpIpcPlanError(
                f"Rank {self.rank} token count {num_local_tokens} != "
                f"expected sizes[{self.rank}]={sizes[self.rank]}"
            )
        total_m = sizes[0] + sizes[1]
        my_row_offset = 0 if self.rank == 0 else sizes[0]

        for t in tensors:
            if t.device != self.device:
                raise EpIpcPlanError(
                    f"Tensor device {t.device} != manager device {self.device}"
                )
            if int(t.shape[0]) != num_local_tokens:
                raise EpIpcPlanError(
                    f"All dispatched tensors must share dim 0={num_local_tokens}, "
                    f"got {tuple(t.shape)}"
                )

        if total_m > self.max_tokens:
            if self._backend == "cuda" and torch.cuda.is_current_stream_capturing():
                raise EpIpcPlanError(
                    f"Total dispatched tokens {total_m} exceeds arena "
                    f"max_tokens={self.max_tokens} during CUDA graph capture"
                )
            return self._gather_segments_strip_mined(tensors, sizes=sizes)

        prepared: list[
            tuple[torch.Tensor, int, int, int, tuple[int, ...], torch.dtype]
        ] = []
        cur_off = 0
        wire_bytes = 0
        for t in tensors:
            tc = t.contiguous()
            tail = tuple(int(d) for d in tc.shape[1:])
            row_bytes = math.prod(tail) * tc.element_size()
            seg_total_bytes = total_m * row_bytes
            seg_off = cur_off
            cur_off = _align_up(seg_off + seg_total_bytes, _ARENA_ALIGN_BYTES)
            write_off = seg_off + my_row_offset * row_bytes
            write_bytes = num_local_tokens * row_bytes
            prepared.append((tc, write_off, write_bytes, seg_off, tail, tc.dtype))
            wire_bytes += write_bytes

        if cur_off > self.dispatch_capacity_bytes:
            if self._backend == "cuda" and torch.cuda.is_current_stream_capturing():
                raise EpIpcPlanError(
                    f"Dispatch payload {cur_off} bytes exceeds arena capacity "
                    f"{self.dispatch_capacity_bytes} bytes during CUDA graph capture"
                )
            return self._gather_segments_strip_mined(tensors, sizes=sizes)

        self._run_dispatch_push_and_wait(
            [(tc, wo, wb, so) for tc, wo, wb, so, _, _ in prepared]
        )
        self.last_dispatch_wire_bytes = wire_bytes
        self.last_dispatch_bf16_baseline_bytes = wire_bytes
        self.last_dispatch_codec_used = "bf16"
        self.last_peer_tokens_sent = num_local_tokens
        self.last_peer_tokens_received = sizes[self.peer_rank]

        views: list[torch.Tensor] = []
        for _tc, _wo, _wb, seg_off, tail, dtype in prepared:
            row_bytes = math.prod(tail) * dtype.itemsize
            seg_total_bytes = total_m * row_bytes
            raw = self._local_dispatch_buf[seg_off : seg_off + seg_total_bytes]
            views.append(raw.view(dtype).reshape((total_m, *tail)))
        return views

    def should_commute_nvfp4_before_dispatch(
        self,
        a1: torch.Tensor,
        quant_config: Any,
        *,
        defer_input_quant: bool,
        is_sequence_parallel: bool,
        num_experts: int | None = None,
    ) -> bool:
        """Rank-symmetric gate for ``PassCommuteQuantBeforeDispatch`` (zero sync).

        Uses exact synchronized global DP sizes ``sum(sizes)`` so both ranks
        always make identical pre-dispatch quantization decisions even under
        skewed per-rank token counts.
        """
        if not defer_input_quant:
            return False
        if quant_config is None or not bool(
            getattr(quant_config, "use_nvfp4_w4a4", False)
        ):
            return False
        if (
            a1.ndim != 2
            or a1.dtype != torch.bfloat16
            or int(a1.shape[1]) <= 0
            or (int(a1.shape[1]) % 16) != 0
        ):
            return False
        sizes = self._get_sizes(int(a1.shape[0]), is_sequence_parallel)
        m_post = sizes[0] + sizes[1]
        threshold = self.nvfp4_dispatch_min_m_post
        if (
            num_experts is not None
            and num_experts >= 32
            and threshold == DEFAULT_NVFP4_DISPATCH_MIN_M_POST
        ):
            # Sparse MoE compiled plan uses SIMD_GEMV (m_post <= 4) then MPP_FP4.
            threshold = 4
        return m_post > threshold

    def _gather_segments_had6_pk(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        sizes: list[int],
        hs_seg_off: int,
        t1_seg_off: int,
        t2_seg_off: int,
        wire_off: int,
    ) -> list[torch.Tensor]:
        self._ensure_alive()
        self._active_compaction = None
        m_local = sizes[self.rank]
        m_peer = sizes[self.peer_rank]
        total_m = sizes[0] + sizes[1]
        my_row_off = 0 if self.rank == 0 else sizes[0]
        peer_row_off = sizes[0] if self.rank == 0 else 0

        for t in (hidden_states, topk_weights, topk_ids):
            if t.device != self.device:
                raise EpIpcPlanError(
                    f"Tensor device {t.device} != manager device {self.device}"
                )
            if int(t.shape[0]) != m_local:
                raise EpIpcPlanError(
                    f"All dispatched tensors must share dim 0={m_local}, "
                    f"got {tuple(t.shape)}"
                )

        hs_c = hidden_states.contiguous()
        t1_c = topk_weights.contiguous()
        t2_c = topk_ids.contiguous()
        hs_tail = tuple(int(d) for d in hs_c.shape[1:])
        t1_tail = tuple(int(d) for d in t1_c.shape[1:])
        t2_tail = tuple(int(d) for d in t2_c.shape[1:])
        row_elems = math.prod(hs_tail)
        hs_row_bytes = row_elems * 2
        t1_row_bytes = math.prod(t1_tail) * t1_c.element_size()
        t2_row_bytes = math.prod(t2_tail) * t2_c.element_size()
        wire_row_bytes = _wire_row_bytes(row_elems, "had_int6_pk")

        local_hs_write_off = hs_seg_off + my_row_off * hs_row_bytes
        local_peer_hs_off = hs_seg_off + peer_row_off * hs_row_bytes
        t1_write_off = t1_seg_off + my_row_off * t1_row_bytes
        t2_write_off = t2_seg_off + my_row_off * t2_row_bytes
        t1_bytes = m_local * t1_row_bytes
        t2_bytes = m_local * t2_row_bytes
        push_wire_bytes = m_local * wire_row_bytes
        recv_wire_bytes = m_peer * wire_row_bytes

        if self._backend == "cpu_sim":
            if m_local > 0 and hs_row_bytes > 0:
                self._local_dispatch_buf[
                    local_hs_write_off : local_hs_write_off + m_local * hs_row_bytes
                ].copy_(hs_c.view(torch.uint8).reshape(-1))
                pkt = encode_combine_fwht64(
                    hs_c.reshape(m_local, row_elems), "had_int6_pk"
                )
                self._peer_dispatch_buf[
                    wire_off : wire_off + int(pkt.numel())
                ].copy_(pkt)
            if t1_bytes > 0:
                t1_u8 = t1_c.view(torch.uint8).reshape(-1)
                self._local_dispatch_buf[
                    t1_write_off : t1_write_off + t1_bytes
                ].copy_(t1_u8)
                self._peer_dispatch_buf[
                    t1_write_off : t1_write_off + t1_bytes
                ].copy_(t1_u8)
            if t2_bytes > 0:
                t2_u8 = t2_c.view(torch.uint8).reshape(-1)
                self._local_dispatch_buf[
                    t2_write_off : t2_write_off + t2_bytes
                ].copy_(t2_u8)
                self._peer_dispatch_buf[
                    t2_write_off : t2_write_off + t2_bytes
                ].copy_(t2_u8)
            self._sim_barrier_exchange(
                self._sim_dispatch_cond,
                flag_offset=self._layout.dispatch_flag_offset,
                seq_slot=0,
                label="dispatch",
            )
            if m_peer > 0 and row_elems > 0:
                decoded = decode_combine_fwht64(
                    self._local_dispatch_buf[wire_off : wire_off + recv_wire_bytes],
                    "had_int6_pk",
                    m_peer,
                    row_elems,
                    out_dtype=torch.bfloat16,
                )
                self._local_dispatch_buf[
                    local_peer_hs_off : local_peer_hs_off + m_peer * hs_row_bytes
                ].copy_(decoded.view(torch.uint8).reshape(-1))
        else:
            assert self._lib is not None
            stream = self._cuda_stream_ptr()
            pub = Sm120TilePublishDesc()
            pub.src = ctypes.c_void_p(int(hs_c.data_ptr()) if m_local > 0 else 0)
            pub.local_dst = ctypes.c_void_p(
                self._local_dispatch_ptr + local_hs_write_off if m_local > 0 else 0
            )
            pub.peer_dst = ctypes.c_void_p(
                self._peer_dispatch_ptr + wire_off if m_local > 0 else 0
            )
            pub.num_rows = m_local
            pub.row_elems = row_elems
            pub.wire_codec = SM120_TILE_CODEC_HAD6_PK
            pub.index_mode = SM120_TILE_IDX_CONTIG
            pub.num_aux = 2
            pub.aux_src[0] = ctypes.c_void_p(int(t1_c.data_ptr()) if t1_bytes > 0 else 0)
            pub.aux_local_dst[0] = ctypes.c_void_p(
                self._local_dispatch_ptr + t1_write_off if t1_bytes > 0 else 0
            )
            pub.aux_peer_dst[0] = ctypes.c_void_p(
                self._peer_dispatch_ptr + t1_write_off if t1_bytes > 0 else 0
            )
            pub.aux_row_bytes[0] = t1_bytes
            pub.aux_src[1] = ctypes.c_void_p(int(t2_c.data_ptr()) if t2_bytes > 0 else 0)
            pub.aux_local_dst[1] = ctypes.c_void_p(
                self._local_dispatch_ptr + t2_write_off if t2_bytes > 0 else 0
            )
            pub.aux_peer_dst[1] = ctypes.c_void_p(
                self._peer_dispatch_ptr + t2_write_off if t2_bytes > 0 else 0
            )
            pub.aux_row_bytes[1] = t2_bytes
            pub.vc_id = self.vc_id
            pub.dev_seq = ctypes.c_void_p(self._dev_dispatch_seq_ptr)
            pub.peer_flag = ctypes.c_void_p(self._peer_dispatch_flag_ptr)
            rc = self._lib.sm120_tile_publish(ctypes.byref(pub), stream)
            _check_cuda_rc(rc, "sm120_tile_publish(dispatch_had6_pk)")

            fold = Sm120TileAwaitFoldDesc()
            fold.out = ctypes.c_void_p(
                self._local_dispatch_ptr + local_peer_hs_off if m_peer > 0 else 0
            )
            fold.peer_src = ctypes.c_void_p(
                self._local_dispatch_ptr + wire_off if m_peer > 0 else 0
            )
            fold.num_rows = m_peer
            fold.row_elems = row_elems
            fold.wire_codec = SM120_TILE_CODEC_HAD6_PK
            fold.index_mode = SM120_TILE_IDX_CONTIG
            fold.monoid_op = SM120_TILE_MONOID_OVERWRITE
            fold.vc_id = self.vc_id
            fold.local_flag = ctypes.c_void_p(self._local_dispatch_flag_ptr)
            fold.dev_seq = ctypes.c_void_p(self._dev_dispatch_seq_ptr)
            rc = self._lib.sm120_tile_await_fold(ctypes.byref(fold), stream)
            _check_cuda_rc(rc, "sm120_tile_await_fold(dispatch_had6_pk)")

        self.last_dispatch_wire_bytes = push_wire_bytes + t1_bytes + t2_bytes
        self.last_dispatch_bf16_baseline_bytes = (
            m_local * hs_row_bytes + t1_bytes + t2_bytes
        )
        self.last_dispatch_codec_used = "had_int6_pk"
        self.last_peer_tokens_sent = m_local
        self.last_peer_tokens_received = m_peer

        hs_view = (
            self._local_dispatch_buf[hs_seg_off : hs_seg_off + total_m * hs_row_bytes]
            .view(torch.bfloat16)
            .reshape((total_m, *hs_tail))
        )
        t1_view = (
            self._local_dispatch_buf[t1_seg_off : t1_seg_off + total_m * t1_row_bytes]
            .view(t1_c.dtype)
            .reshape((total_m, *t1_tail))
        )
        t2_view = (
            self._local_dispatch_buf[t2_seg_off : t2_seg_off + total_m * t2_row_bytes]
            .view(t2_c.dtype)
            .reshape((total_m, *t2_tail))
        )
        return [hs_view, t1_view, t2_view]

    def _try_had6_dispatch_layout(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        is_sequence_parallel: bool,
        extra_tensors: list[torch.Tensor] | None,
    ) -> tuple[list[int], int, int, int, int] | None:
        if extra_tensors is not None:
            return None
        if _normalize_wire_codec(self.wire_codec) != "had_int6_pk":
            return None
        if hidden_states.dtype != torch.bfloat16 or hidden_states.ndim < 2:
            return None
        row_elems = math.prod(int(d) for d in hidden_states.shape[1:])
        if row_elems <= 0 or (row_elems % _HAD_BLOCK_ELEMS) != 0:
            return None
        num_local_tokens = int(hidden_states.shape[0])
        sizes = self._get_sizes(num_local_tokens, is_sequence_parallel)
        if sizes[self.rank] != num_local_tokens:
            return None
        if min(sizes) < self.dispatch_had6_min_m or min(sizes) <= 0:
            return None
        total_m = sizes[0] + sizes[1]
        if total_m > self.max_tokens:
            return None
        hs_row_bytes = row_elems * 2
        t1_row_bytes = (
            math.prod(int(d) for d in topk_weights.shape[1:])
            * topk_weights.element_size()
        )
        t2_row_bytes = (
            math.prod(int(d) for d in topk_ids.shape[1:]) * topk_ids.element_size()
        )
        wire_row_bytes = _wire_row_bytes(row_elems, "had_int6_pk")
        hs_seg_off = 0
        t1_seg_off = _align_up(total_m * hs_row_bytes, _ARENA_ALIGN_BYTES)
        t2_seg_off = _align_up(t1_seg_off + total_m * t1_row_bytes, _ARENA_ALIGN_BYTES)
        wire_off = _align_up(t2_seg_off + total_m * t2_row_bytes, _ARENA_ALIGN_BYTES)
        wire_need = wire_off + max(sizes) * wire_row_bytes
        if wire_need > self.dispatch_capacity_bytes:
            return None
        return sizes, hs_seg_off, t1_seg_off, t2_seg_off, wire_off

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """Gather ``hidden_states``, ``router_logits``, and optional extras."""
        tensors = [hidden_states, router_logits]
        if extra_tensors is not None:
            tensors.extend(extra_tensors)
        gathered = self._gather_segments(
            tensors, is_sequence_parallel=is_sequence_parallel
        )
        if extra_tensors is not None:
            return gathered[0], gathered[1], gathered[2:]
        return gathered[0], gathered[1]

    def _should_compact(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        *,
        is_capturing: bool,
        is_profiling: bool,
    ) -> bool:
        if expert_map is None or is_capturing or is_profiling:
            return False
        if self.enable_peer_compaction is False:
            return False
        if self.enable_peer_compaction is True:
            return True
        if topk_ids.ndim != 2:
            raise EpIpcPlanError(
                f"topk_ids must be 2D [M_local, topk], got {tuple(topk_ids.shape)}"
            )
        expected_local_only = (1.0 / self.ep_size) ** int(topk_ids.shape[1])
        return expected_local_only >= 0.15

    def _try_had6_strip_mine_tile_total(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        sizes: list[int],
        extra_tensors: list[torch.Tensor] | None,
    ) -> int | None:
        if extra_tensors is not None:
            return None
        if _normalize_wire_codec(self.wire_codec) != "had_int6_pk":
            return None
        if hidden_states.dtype != torch.bfloat16 or hidden_states.ndim < 2:
            return None
        row_elems = math.prod(int(d) for d in hidden_states.shape[1:])
        if row_elems <= 0 or (row_elems % _HAD_BLOCK_ELEMS) != 0:
            return None
        if sizes[self.rank] != int(hidden_states.shape[0]):
            return None
        if min(sizes) < self.dispatch_had6_min_m or min(sizes) <= 0:
            return None
        hs_row_bytes = row_elems * 2
        t1_row_bytes = (
            math.prod(int(d) for d in topk_weights.shape[1:])
            * topk_weights.element_size()
        )
        t2_row_bytes = (
            math.prod(int(d) for d in topk_ids.shape[1:]) * topk_ids.element_size()
        )
        wire_row_bytes = _wire_row_bytes(row_elems, "had_int6_pk")

        def _need_bytes(tile_total: int) -> int:
            per_rank = max(1, tile_total // 2) if tile_total >= 2 else 1
            t1_off = _align_up(tile_total * hs_row_bytes, _ARENA_ALIGN_BYTES)
            t2_off = _align_up(t1_off + tile_total * t1_row_bytes, _ARENA_ALIGN_BYTES)
            w_off = _align_up(t2_off + tile_total * t2_row_bytes, _ARENA_ALIGN_BYTES)
            return w_off + per_rank * wire_row_bytes

        tile_total = self.max_tokens
        if _need_bytes(tile_total) > self.dispatch_capacity_bytes:
            per_tok = hs_row_bytes + t1_row_bytes + t2_row_bytes + wire_row_bytes
            avail = self.dispatch_capacity_bytes - 3 * _ARENA_ALIGN_BYTES
            approx = max(1, avail // max(1, per_tok)) if avail > 0 else 1
            tile_total = min(tile_total, approx)
            while (
                tile_total > 0
                and _need_bytes(tile_total) > self.dispatch_capacity_bytes
            ):
                tile_total -= 1
        return tile_total if tile_total >= 1 else None

    def _gather_segments_had6_pk_strip_mined(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        sizes: list[int],
        max_tile_total: int,
    ) -> list[torch.Tensor]:
        total_m = sizes[0] + sizes[1]
        tensors = (hidden_states, topk_weights, topk_ids)
        for t in tensors:
            if t.device != self.device:
                raise EpIpcPlanError(
                    f"Tensor device {t.device} != manager device {self.device}"
                )
            if int(t.shape[0]) != sizes[self.rank]:
                raise EpIpcPlanError(
                    f"All dispatched tensors must share dim 0={sizes[self.rank]}, "
                    f"got {tuple(t.shape)}"
                )
        row_elems = math.prod(int(d) for d in hidden_states.shape[1:])
        hs_row_bytes = row_elems * 2
        t1_row_bytes = (
            math.prod(int(d) for d in topk_weights.shape[1:])
            * topk_weights.element_size()
        )
        t2_row_bytes = (
            math.prod(int(d) for d in topk_ids.shape[1:]) * topk_ids.element_size()
        )

        chunks = self._build_strip_mine_chunks(sizes, max_tile_total)
        outputs = [
            torch.empty((total_m, *t.shape[1:]), dtype=t.dtype, device=self.device)
            for t in tensors
        ]
        total_wire_bytes = 0
        total_bf16_bytes = 0
        for chunk_idx, (s0, e0, s1, e1) in enumerate(chunks):
            c0 = e0 - s0
            c1 = e1 - s1
            c_tot = c0 + c1
            my_s, my_e = (s0, e0) if self.rank == 0 else (s1, e1)
            hs_seg_off = 0
            t1_seg_off = _align_up(c_tot * hs_row_bytes, _ARENA_ALIGN_BYTES)
            t2_seg_off = _align_up(
                t1_seg_off + c_tot * t1_row_bytes, _ARENA_ALIGN_BYTES
            )
            wire_off = _align_up(t2_seg_off + c_tot * t2_row_bytes, _ARENA_ALIGN_BYTES)
            chunk_views = self._gather_segments_had6_pk(
                hidden_states[my_s:my_e],
                topk_weights[my_s:my_e],
                topk_ids[my_s:my_e],
                sizes=[c0, c1],
                hs_seg_off=hs_seg_off,
                t1_seg_off=t1_seg_off,
                t2_seg_off=t2_seg_off,
                wire_off=wire_off,
            )
            total_wire_bytes += self.last_dispatch_wire_bytes
            total_bf16_bytes += self.last_dispatch_bf16_baseline_bytes
            for idx, view in enumerate(chunk_views):
                if c0 > 0:
                    outputs[idx][s0:e0].copy_(view[:c0])
                if c1 > 0:
                    outputs[idx][sizes[0] + s1 : sizes[0] + e1].copy_(
                        view[c0 : c0 + c1]
                    )
            if chunk_idx + 1 < len(chunks):
                self._retire_dispatch_chunk()

        self.last_dispatch_wire_bytes = total_wire_bytes
        self.last_dispatch_bf16_baseline_bytes = total_bf16_bytes
        self.last_dispatch_codec_used = "had_int6_pk"
        self.last_peer_tokens_sent = sizes[self.rank]
        self.last_peer_tokens_received = sizes[self.peer_rank]
        return outputs

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
        *,
        expert_map: torch.Tensor | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """Gather activations, routing weights/ids, and optional scales/LoRA maps."""
        tensors = [hidden_states, topk_weights, topk_ids]
        if extra_tensors is not None:
            tensors.extend(extra_tensors)
        is_capturing = (
            self._backend == "cuda" and torch.cuda.is_current_stream_capturing()
        )
        num_local_tokens = int(hidden_states.shape[0])
        sizes = self._get_sizes(num_local_tokens, is_sequence_parallel)
        total_m = sizes[0] + sizes[1]
        if total_m > self.max_tokens:
            if is_capturing:
                raise EpIpcPlanError(
                    f"Total dispatched tokens {total_m} exceeds arena "
                    f"max_tokens={self.max_tokens} during CUDA graph capture"
                )
            # Disable peer compaction on strip-mined dispatches so combine
            # operates over exact synchronized per-rank chunk ranges.
            self._active_compaction = None
            had6_tile = self._try_had6_strip_mine_tile_total(
                hidden_states,
                topk_weights,
                topk_ids,
                sizes=sizes,
                extra_tensors=extra_tensors,
            )
            if had6_tile is not None:
                gathered = self._gather_segments_had6_pk_strip_mined(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    sizes=sizes,
                    max_tile_total=had6_tile,
                )
            else:
                gathered = self._gather_segments(
                    tensors, is_sequence_parallel=is_sequence_parallel
                )
            if extra_tensors is not None:
                return gathered[0], gathered[1], gathered[2], gathered[3:]
            return gathered[0], gathered[1], gathered[2]

        is_profiling = False
        if self._backend == "cuda":
            try:
                from vllm.forward_context import get_forward_context

                is_profiling = get_forward_context().attn_metadata is None
            except Exception:
                is_profiling = False
        if self._should_compact(
            topk_ids,
            expert_map,
            is_capturing=is_capturing,
            is_profiling=is_profiling,
        ):
            assert expert_map is not None
            gathered = self._gather_segments_compacted(
                tensors,
                topk_ids=topk_ids,
                expert_map=expert_map,
                is_sequence_parallel=is_sequence_parallel,
            )
        else:
            had6_layout = self._try_had6_dispatch_layout(
                hidden_states,
                topk_weights,
                topk_ids,
                is_sequence_parallel=is_sequence_parallel,
                extra_tensors=extra_tensors,
            )
            if had6_layout is not None:
                sizes, hs_seg_off, t1_seg_off, t2_seg_off, wire_off = had6_layout
                gathered = self._gather_segments_had6_pk(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    sizes=sizes,
                    hs_seg_off=hs_seg_off,
                    t1_seg_off=t1_seg_off,
                    t2_seg_off=t2_seg_off,
                    wire_off=wire_off,
                )
            else:
                gathered = self._gather_segments(
                    tensors, is_sequence_parallel=is_sequence_parallel
                )
        if extra_tensors is not None:
            return gathered[0], gathered[1], gathered[2], gathered[3:]
        return gathered[0], gathered[1], gathered[2]

    def _select_combine_codec(
        self, bf16_bytes: int, dtype: torch.dtype
    ) -> str:
        norm = _normalize_wire_codec(self.wire_codec)
        if (
            norm in _COMPRESSED_WIRE_CODECS
            and dtype == torch.bfloat16
            and bf16_bytes > 0
            and bf16_bytes >= self.min_compress_bytes
        ):
            return norm
        return "bf16"

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """Reduce-scatter partial MoE outputs back to each rank's local rows."""
        self._ensure_alive()
        if self._active_compaction is not None:
            local_rows = self._active_compaction.m_local
        else:
            sizes = self._get_sizes(
                int(hidden_states.shape[0]) // self.world_size, is_sequence_parallel
            )
            local_rows = sizes[self.rank]
        output = torch.empty(
            (local_rows, *hidden_states.shape[1:]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        return self.combine_into_output(
            hidden_states, output, is_sequence_parallel=is_sequence_parallel
        )

    def _combine_cpu_sim(
        self,
        *,
        comp: _CompactionContext | None,
        local_partial: torch.Tensor,
        peer_slice: torch.Tensor,
        out_target: torch.Tensor,
        m_local: int,
        m_push: int,
        m_recv: int,
        row_elems: int,
        push_codec: str,
        recv_codec: str,
        push_wire_bytes: int,
        recv_wire_bytes: int,
        recv_bf16_bytes: int,
        hs_dtype: torch.dtype,
    ) -> None:
        if push_wire_bytes > 0:
            if push_codec == "bf16":
                self._peer_combine_buf[:push_wire_bytes].copy_(
                    peer_slice.view(torch.uint8).reshape(-1)
                )
            else:
                pkt = encode_combine_fwht64(
                    peer_slice.reshape(m_push, row_elems), push_codec
                )
                self._peer_combine_buf[: int(pkt.numel())].copy_(pkt)
        self._sim_barrier_exchange(
            self._sim_combine_cond,
            flag_offset=self._layout.combine_flag_offset,
            seq_slot=2,
            label="combine",
        )
        if comp is not None:
            if m_local > 0 and row_elems > 0:
                out_target.copy_(local_partial)
            if m_recv > 0 and row_elems > 0:
                if recv_codec == "bf16":
                    peer_rows = (
                        self._local_combine_buf[:recv_bf16_bytes]
                        .view(hs_dtype)
                        .reshape((m_recv, row_elems))
                    )
                else:
                    peer_rows = decode_combine_fwht64(
                        self._local_combine_buf[:recv_wire_bytes],
                        recv_codec,
                        m_recv,
                        row_elems,
                        out_dtype=out_target.dtype,
                    )
                idx_i64 = comp.peer_indices.to(torch.int64)
                out_2d = out_target.reshape(m_local, row_elems)
                out_2d[idx_i64] = out_2d[idx_i64] + peer_rows
            return
        if m_local > 0 and row_elems > 0:
            if recv_codec == "bf16":
                peer_recv = (
                    self._local_combine_buf[:recv_bf16_bytes]
                    .view(hs_dtype)
                    .reshape(out_target.shape)
                )
                torch.add(local_partial, peer_recv, out=out_target)
            else:
                decoded = decode_combine_fwht64(
                    self._local_combine_buf[:recv_wire_bytes],
                    recv_codec,
                    m_local,
                    row_elems,
                    local_partial=local_partial.reshape(m_local, row_elems),
                    out_dtype=out_target.dtype,
                )
                out_target.copy_(decoded.reshape(out_target.shape))

    def _combine_cuda(
        self,
        *,
        comp: _CompactionContext | None,
        local_partial: torch.Tensor,
        peer_slice: torch.Tensor,
        out_target: torch.Tensor,
        m_local: int,
        m_push: int,
        m_recv: int,
        row_elems: int,
        push_codec: str,
        recv_codec: str,
        push_wire_bytes: int,
        push_bf16_bytes: int,
        recv_bf16_bytes: int,
        hs_dtype: torch.dtype,
    ) -> None:
        assert self._lib is not None
        stream = self._cuda_stream_ptr()
        src_ptr = int(peer_slice.data_ptr()) if push_wire_bytes > 0 else 0

        pub = Sm120TilePublishDesc()
        pub.src = ctypes.c_void_p(src_ptr)
        pub.peer_dst = ctypes.c_void_p(self._peer_combine_ptr)
        if push_codec == "bf16":
            pub.wire_codec = SM120_TILE_CODEC_RAW_U8
            pub.num_rows = 1 if push_bf16_bytes > 0 else 0
            pub.row_elems = push_bf16_bytes
        else:
            pub.wire_codec = _wire_codec_to_tile_enum(push_codec)
            pub.num_rows = m_push
            pub.row_elems = row_elems
        pub.index_mode = SM120_TILE_IDX_CONTIG
        pub.vc_id = self.vc_id
        pub.dev_seq = ctypes.c_void_p(self._dev_combine_seq_ptr)
        pub.dev_done = ctypes.c_void_p(self._dev_combine_done_ptr)
        pub.peer_flag = ctypes.c_void_p(self._peer_combine_flag_ptr)
        rc = self._lib.sm120_tile_publish(ctypes.byref(pub), stream)
        _check_cuda_rc(rc, f"sm120_tile_publish(combine,{push_codec})")

        is_scatter = comp is not None
        if (
            is_scatter
            and m_local > 0
            and row_elems > 0
            and out_target.data_ptr() != local_partial.data_ptr()
        ):
            out_target.copy_(local_partial)

        fold_rows = m_recv if is_scatter else m_local
        use_native_fold = (
            fold_rows > 0
            and row_elems > 0
            and (recv_codec != "bf16" or hs_dtype == torch.bfloat16)
        )
        fold = Sm120TileAwaitFoldDesc()
        fold.vc_id = self.vc_id
        fold.local_flag = ctypes.c_void_p(self._local_combine_flag_ptr)
        fold.dev_seq = ctypes.c_void_p(self._dev_combine_seq_ptr)
        if use_native_fold:
            fold.out = ctypes.c_void_p(int(out_target.data_ptr()))
            fold.local_src = ctypes.c_void_p(
                0 if is_scatter else int(local_partial.data_ptr())
            )
            fold.peer_src = ctypes.c_void_p(self._local_combine_ptr)
            fold.row_indices = ctypes.c_void_p(
                int(comp.peer_indices.data_ptr()) if comp is not None else 0
            )
            fold.num_rows = fold_rows
            fold.row_elems = row_elems
            fold.wire_codec = _wire_codec_to_tile_enum(recv_codec)
            fold.index_mode = (
                SM120_TILE_IDX_SCATTER if is_scatter else SM120_TILE_IDX_CONTIG
            )
            fold.monoid_op = SM120_TILE_MONOID_C0_ADD
        rc = self._lib.sm120_tile_await_fold(ctypes.byref(fold), stream)
        _check_cuda_rc(
            rc,
            f"sm120_tile_await_fold(combine,{recv_codec},scatter={is_scatter})",
        )
        if not use_native_fold and fold_rows > 0 and row_elems > 0:
            if comp is not None:
                peer_rows = (
                    self._local_combine_buf[:recv_bf16_bytes]
                    .view(hs_dtype)
                    .reshape((m_recv, row_elems))
                )
                idx_i64 = comp.peer_indices.to(torch.int64)
                out_2d = out_target.reshape(m_local, row_elems)
                out_2d[idx_i64] = out_2d[idx_i64] + peer_rows
            else:
                peer_recv = (
                    self._local_combine_buf[:recv_bf16_bytes]
                    .view(hs_dtype)
                    .reshape(out_target.shape)
                )
                torch.add(local_partial, peer_recv, out=out_target)

    def combine_into_output(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        """Push peer rows via IPC P2P and combine into ``output``."""
        self._ensure_alive()
        comp = self._active_compaction
        if comp is not None:
            self._active_compaction = None
            m_local = comp.m_local
            total_m = m_local + comp.m_peer_recv
            m_push = comp.m_peer_recv
            m_recv = comp.m_peer_sent
        else:
            sizes = self._get_sizes(int(output.shape[0]), is_sequence_parallel)
            total_m = sizes[0] + sizes[1]
            m_local = sizes[self.rank]
            m_push = sizes[self.peer_rank]
            m_recv = m_local

        if int(hidden_states.shape[0]) != total_m:
            raise EpIpcPlanError(
                f"combine hidden_states rows={int(hidden_states.shape[0])} != "
                f"expected {total_m}"
            )
        if int(output.shape[0]) != m_local:
            raise EpIpcPlanError(
                f"combine output rows={int(output.shape[0])} != "
                f"local rows={m_local}"
            )
        if tuple(output.shape[1:]) != tuple(hidden_states.shape[1:]):
            raise EpIpcPlanError(
                f"combine shape mismatch: hidden={tuple(hidden_states.shape)} vs "
                f"output={tuple(output.shape)}"
            )
        if output.dtype != hidden_states.dtype:
            raise EpIpcPlanError(
                f"combine dtype mismatch: {hidden_states.dtype} vs {output.dtype}"
            )
        if hidden_states.device != self.device or output.device != self.device:
            raise EpIpcPlanError(
                f"combine tensors must live on {self.device}, got "
                f"{hidden_states.device} and {output.device}"
            )

        hs_c = hidden_states.contiguous()
        row_elems = math.prod(int(d) for d in hs_c.shape[1:])
        row_bytes = row_elems * hs_c.element_size()
        push_bf16_bytes = m_push * row_bytes
        recv_bf16_bytes = m_recv * row_bytes
        push_codec = self._select_combine_codec(push_bf16_bytes, hs_c.dtype)
        recv_codec = self._select_combine_codec(recv_bf16_bytes, hs_c.dtype)

        push_wire_bytes = (
            m_push * _wire_row_bytes(row_elems, push_codec)
            if (m_push > 0 and row_elems > 0)
            else 0
        )
        recv_wire_bytes = (
            m_recv * _wire_row_bytes(row_elems, recv_codec)
            if (m_recv > 0 and row_elems > 0)
            else 0
        )
        needs_strip_mine = comp is None and (
            total_m > self.max_tokens
            or push_wire_bytes > self.combine_capacity_bytes
            or recv_wire_bytes > self.combine_capacity_bytes
        )
        if not needs_strip_mine and (
            push_wire_bytes > self.combine_capacity_bytes
            or recv_wire_bytes > self.combine_capacity_bytes
        ):
            raise EpIpcPlanError(
                f"Combine payload ({push_wire_bytes}, {recv_wire_bytes}) bytes "
                f"exceeds arena capacity {self.combine_capacity_bytes} bytes"
            )

        if comp is not None:
            local_partial = hs_c[:m_local]
            peer_slice = hs_c[m_local : m_local + m_push]
        else:
            my_row_off = 0 if self.rank == 0 else sizes[0]
            peer_row_off = sizes[0] if self.rank == 0 else 0
            local_partial = hs_c[my_row_off : my_row_off + m_local]
            peer_slice = hs_c[peer_row_off : peer_row_off + m_push]

        self.last_combine_wire_bytes = push_wire_bytes
        self.last_combine_bf16_baseline_bytes = push_bf16_bytes
        self.last_combine_codec_used = push_codec

        out_target = (
            output
            if output.is_contiguous()
            else torch.empty_like(output, memory_format=torch.contiguous_format)
        )
        if needs_strip_mine:
            if self._backend == "cuda" and torch.cuda.is_current_stream_capturing():
                raise EpIpcPlanError(
                    f"Combine total_m={total_m} / payload "
                    f"({push_wire_bytes}, {recv_wire_bytes}) bytes exceeds arena "
                    f"staging window max_tokens={self.max_tokens} / "
                    f"{self.combine_capacity_bytes} bytes during CUDA graph capture"
                )
            push_row_wire = (
                _wire_row_bytes(row_elems, push_codec) if row_elems > 0 else 0
            )
            recv_row_wire = (
                _wire_row_bytes(row_elems, recv_codec) if row_elems > 0 else 0
            )
            # Symmetric across ranks: {push_codec, recv_codec} is rank-invariant.
            max_row_wire = max(push_row_wire, recv_row_wire, row_bytes)
            if max_row_wire > self.combine_capacity_bytes:
                raise EpIpcPlanError(
                    f"Single combine row ({max_row_wire} bytes) exceeds arena "
                    f"capacity {self.combine_capacity_bytes} bytes"
                )
            row_cap = max(1, self.max_tokens // self.world_size)
            byte_cap = (
                self.combine_capacity_bytes // max_row_wire
                if max_row_wire > 0
                else row_cap
            )
            chunk_cap = max(1, min(row_cap, byte_cap))
            n_chunks = max(
                1,
                (sizes[0] + chunk_cap - 1) // chunk_cap,
                (sizes[1] + chunk_cap - 1) // chunk_cap,
            )
            for k in range(n_chunks):
                s0 = min(k * chunk_cap, sizes[0])
                e0 = min(s0 + chunk_cap, sizes[0])
                s1 = min(k * chunk_cap, sizes[1])
                e1 = min(s1 + chunk_cap, sizes[1])
                if self.rank == 0:
                    my_s, my_e = s0, e0
                    peer_s, peer_e = s1, e1
                else:
                    my_s, my_e = s1, e1
                    peer_s, peer_e = s0, e0
                c_local = my_e - my_s
                c_push = peer_e - peer_s
                c_recv = c_local
                lp_k = local_partial[my_s:my_e]
                ps_k = peer_slice[peer_s:peer_e]
                out_k = out_target[my_s:my_e]
                c_push_bf16 = c_push * row_bytes
                c_recv_bf16 = c_recv * row_bytes
                c_push_wire = c_push * push_row_wire if c_push > 0 else 0
                c_recv_wire = c_recv * recv_row_wire if c_recv > 0 else 0
                if self._backend == "cpu_sim":
                    self._combine_cpu_sim(
                        comp=None,
                        local_partial=lp_k,
                        peer_slice=ps_k,
                        out_target=out_k,
                        m_local=c_local,
                        m_push=c_push,
                        m_recv=c_recv,
                        row_elems=row_elems,
                        push_codec=push_codec,
                        recv_codec=recv_codec,
                        push_wire_bytes=c_push_wire,
                        recv_wire_bytes=c_recv_wire,
                        recv_bf16_bytes=c_recv_bf16,
                        hs_dtype=hs_c.dtype,
                    )
                else:
                    self._combine_cuda(
                        comp=None,
                        local_partial=lp_k,
                        peer_slice=ps_k,
                        out_target=out_k,
                        m_local=c_local,
                        m_push=c_push,
                        m_recv=c_recv,
                        row_elems=row_elems,
                        push_codec=push_codec,
                        recv_codec=recv_codec,
                        push_wire_bytes=c_push_wire,
                        push_bf16_bytes=c_push_bf16,
                        recv_bf16_bytes=c_recv_bf16,
                        hs_dtype=hs_c.dtype,
                    )
                if k + 1 < n_chunks:
                    self._retire_combine_chunk()
        elif self._backend == "cpu_sim":
            self._combine_cpu_sim(
                comp=comp,
                local_partial=local_partial,
                peer_slice=peer_slice,
                out_target=out_target,
                m_local=m_local,
                m_push=m_push,
                m_recv=m_recv,
                row_elems=row_elems,
                push_codec=push_codec,
                recv_codec=recv_codec,
                push_wire_bytes=push_wire_bytes,
                recv_wire_bytes=recv_wire_bytes,
                recv_bf16_bytes=recv_bf16_bytes,
                hs_dtype=hs_c.dtype,
            )
        else:
            self._combine_cuda(
                comp=comp,
                local_partial=local_partial,
                peer_slice=peer_slice,
                out_target=out_target,
                m_local=m_local,
                m_push=m_push,
                m_recv=m_recv,
                row_elems=row_elems,
                push_codec=push_codec,
                recv_codec=recv_codec,
                push_wire_bytes=push_wire_bytes,
                push_bf16_bytes=push_bf16_bytes,
                recv_bf16_bytes=recv_bf16_bytes,
                hs_dtype=hs_c.dtype,
            )

        if out_target is not output:
            output.copy_(out_target)
        return output

    def get_handle(self, kwargs: dict[str, Any]) -> MeshIpcP2pEpAll2AllManager:
        del kwargs
        self._ensure_alive()
        return self

    def destroy(self) -> None:
        self._destroyed = True
        self._active_compaction = None
        self.symm_arena = None
        self.peer_arena = None
        self.handle = None
        self.ctrl_local = None


def _make_prepare_finalize_instance(
    *,
    all2all_manager: MeshIpcP2pEpAll2AllManager,
    is_sequence_parallel: bool,
    use_monolithic: bool,
) -> Any:
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
        MoEPrepareAndFinalizeNaiveDPEPMonolithic,
        _quantize_and_setup_dispatch,
        _unwrap_scale_and_prepare_for_moe,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceContiguous,
        TopKWeightAndReduceDelegate,
    )

    if use_monolithic:

        class MeshIpcP2pPrepareAndFinalizeMonolithic(
            MoEPrepareAndFinalizeNaiveDPEPMonolithic
        ):
            """Monolithic Prepare/Finalize bound directly to MeshIpcP2pEpAll2All."""

            def __init__(self) -> None:
                super().__init__(
                    is_sequence_parallel=is_sequence_parallel,
                    num_dispatchers=all2all_manager.world_size,
                )
                self.all2all_manager = all2all_manager

            def prepare(
                self,
                a1: torch.Tensor,
                router_logits: torch.Tensor,
                quant_config: Any,
                defer_input_quant: bool = False,
            ) -> mk.PrepareMonolithicResultType:
                commute_nvfp4 = (
                    self.all2all_manager.should_commute_nvfp4_before_dispatch(
                        a1,
                        quant_config,
                        defer_input_quant=defer_input_quant,
                        is_sequence_parallel=self.is_sequence_parallel,
                    )
                )
                eff_defer = False if commute_nvfp4 else defer_input_quant
                a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
                    a1, quant_config, eff_defer
                )
                if scales is not None:
                    scales = [s.contiguous() for s in scales]
                res = self.all2all_manager.dispatch_router_logits(
                    a1q,
                    router_logits,
                    is_sequence_parallel=self.is_sequence_parallel,
                    extra_tensors=scales,
                )
                self.all2all_manager.last_dispatch_quant_commuted = commute_nvfp4
                if commute_nvfp4 and a1q.dtype == torch.uint8:
                    self.all2all_manager.last_dispatch_codec_used = "nvfp4_wire_v1"
                    self.all2all_manager.last_dispatch_bf16_baseline_bytes = (
                        int(a1.shape[0]) * int(a1.shape[1]) * 2
                        + int(router_logits.numel()) * router_logits.element_size()
                    )
                if scales is None:
                    a1q_out, logits_out = res  # type: ignore[misc]
                    a1q_scale = a1q_scale_orig
                else:
                    a1q_out, logits_out, gathered_scales = res  # type: ignore[misc]
                    a1q_scale = _unwrap_scale_and_prepare_for_moe(
                        gathered_scales, quant_config
                    )
                return a1q_out, a1q_scale, logits_out

            def finalize(self, fused_expert_output: torch.Tensor) -> torch.Tensor:
                return self.all2all_manager.combine(
                    fused_expert_output, is_sequence_parallel=self.is_sequence_parallel
                )

        return MeshIpcP2pPrepareAndFinalizeMonolithic()

    class MeshIpcP2pPrepareAndFinalizeModular(
        MoEPrepareAndFinalizeNaiveDPEPModular
    ):
        """Modular Prepare/Finalize bound directly to MeshIpcP2pEpAll2AllManager."""

        def __init__(self) -> None:
            super().__init__(
                is_sequence_parallel=is_sequence_parallel,
                num_dispatchers=all2all_manager.world_size,
            )
            self.all2all_manager = all2all_manager

        def prepare(
            self,
            a1: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            num_experts: int,
            expert_map: torch.Tensor | None,
            apply_router_weight_on_input: bool,
            quant_config: Any,
            defer_input_quant: bool = False,
        ) -> mk.PrepareResultType:
            if apply_router_weight_on_input:
                if topk_ids.size(1) != 1:
                    raise ValueError(
                        "apply_router_weight_on_input requires topk == 1"
                    )
                a1 = a1 * topk_weights.to(a1.dtype)

            commute_nvfp4 = self.all2all_manager.should_commute_nvfp4_before_dispatch(
                a1,
                quant_config,
                defer_input_quant=defer_input_quant,
                is_sequence_parallel=self.is_sequence_parallel,
                num_experts=num_experts,
            )
            eff_defer = False if commute_nvfp4 else defer_input_quant
            a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
                a1, quant_config, eff_defer
            )
            if scales is not None:
                scales = [s.contiguous() for s in scales]
            lora_ctx = self._lora_context
            local_lora = None
            if lora_ctx is not None:
                local_lora = (
                    lora_ctx.punica_wrapper.token_mapping_meta.token_lora_mapping[
                        : a1.shape[0]
                    ]
                )

            extra_tensors: list[torch.Tensor] | None = None
            if scales is not None:
                extra_tensors = list(scales)
            if local_lora is not None:
                if extra_tensors is None:
                    extra_tensors = []
                extra_tensors.append(local_lora)

            res = self.all2all_manager.dispatch(
                a1q,
                topk_weights,
                topk_ids,
                is_sequence_parallel=self.is_sequence_parallel,
                extra_tensors=extra_tensors,
                expert_map=expert_map,
            )
            self.all2all_manager.last_dispatch_quant_commuted = commute_nvfp4
            if commute_nvfp4 and a1q.dtype == torch.uint8:
                self.all2all_manager.last_dispatch_codec_used = "nvfp4_wire_v1"
                self.all2all_manager.last_dispatch_bf16_baseline_bytes = (
                    int(a1.shape[0]) * int(a1.shape[1]) * 2
                    + int(topk_weights.numel()) * topk_weights.element_size()
                    + int(topk_ids.numel()) * topk_ids.element_size()
                )
            if extra_tensors is None:
                a1q_out, weights_out, ids_out = res  # type: ignore[misc]
                a1q_scale = a1q_scale_orig
            else:
                a1q_out, weights_out, ids_out, extras = res  # type: ignore[misc]
                extras_list = list(extras)
                if local_lora is not None:
                    lora_ctx.local_token_lora_mapping = extras_list.pop()
                a1q_scale = (
                    _unwrap_scale_and_prepare_for_moe(extras_list, quant_config)
                    if scales is not None
                    else a1q_scale_orig
                )
            return a1q_out, a1q_scale, None, ids_out, weights_out

        def finalize(
            self,
            output: torch.Tensor,
            fused_expert_output: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            apply_router_weight_on_input: bool,
            weight_and_reduce_impl: mk.TopKWeightAndReduce,
        ) -> None:
            if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
                weight_and_reduce_impl = TopKWeightAndReduceContiguous()
            out = weight_and_reduce_impl.apply(
                output=None,
                fused_expert_output=fused_expert_output,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )
            self.all2all_manager.combine_into_output(
                out, output, is_sequence_parallel=self.is_sequence_parallel
            )

    return MeshIpcP2pPrepareAndFinalizeModular()


def build_all2all_manager(
    cpu_group: Any,
    device_group: Any,
    tcp_store_group: Any,
    device_communicator: Any,
    *,
    ep_size: int = 2,
    wire_codec: str = "bf16",
    min_compress_bytes: int = DEFAULT_MIN_COMPRESS_BYTES,
    bundle_digest: str = "",
    max_tokens: int = 16384,
    max_hidden_bytes: int | None = None,
    hidden_size: int | None = None,
    enable_peer_compaction: bool | None = None,
    nvfp4_dispatch_min_m_post: int = DEFAULT_NVFP4_DISPATCH_MIN_M_POST,
    dispatch_had6_min_m: int = DEFAULT_DISPATCH_HAD6_MIN_M,
) -> MeshIpcP2pEpAll2AllManager:
    """vLLM P6 provider entrypoint constructing ``MeshIpcP2pEpAll2AllManager``.

    ``max_tokens`` configures the bounded IPC staging tile window (``tile_rows``),
    NOT a hard logical token ceiling: eager steps exceeding ``tile_rows``
    transparently strip-mine across synchronized row tiles.
    """
    if hidden_size is not None:
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or (
            hidden_size <= 0
        ):
            raise EpIpcPlanError(
                f"hidden_size must be a positive int, got {hidden_size!r}"
            )
        derived_hidden_bytes = max(
            16384, _align_up(int(hidden_size) * 2, _ARENA_ALIGN_BYTES)
        )
        if max_hidden_bytes is None:
            eff_max_hidden_bytes = derived_hidden_bytes
        elif max_hidden_bytes > 0:
            eff_max_hidden_bytes = max(int(max_hidden_bytes), derived_hidden_bytes)
        else:
            eff_max_hidden_bytes = int(max_hidden_bytes)
    else:
        eff_max_hidden_bytes = (
            16384 if max_hidden_bytes is None else int(max_hidden_bytes)
        )
    return MeshIpcP2pEpAll2AllManager(
        cpu_group=cpu_group,
        device_group=device_group,
        tcp_store_group=tcp_store_group,
        device_communicator=device_communicator,
        ep_size=ep_size,
        wire_codec=wire_codec,
        min_compress_bytes=min_compress_bytes,
        bundle_digest=bundle_digest,
        max_tokens=max_tokens,
        max_hidden_bytes=eff_max_hidden_bytes,
        enable_peer_compaction=enable_peer_compaction,
        nvfp4_dispatch_min_m_post=nvfp4_dispatch_min_m_post,
        dispatch_had6_min_m=dispatch_had6_min_m,
    )


def build_moe_prepare_finalize(
    moe: Any,
    quant_config: Any,
    routing_tables: Any,
    all2all_manager: Any,
    use_monolithic: bool,
    *,
    ep_size: int = 2,
    wire_codec: str = "bf16",
    min_compress_bytes: int | None = None,
    bundle_digest: str = "",
) -> Any:
    """vLLM P6 provider entrypoint binding MoE Prepare/Finalize to EP=2 IPC P2P."""
    del quant_config, routing_tables
    _validate_ep_ipc_options(
        ep_size=ep_size,
        wire_codec=wire_codec,
        min_compress_bytes=(
            DEFAULT_MIN_COMPRESS_BYTES
            if min_compress_bytes is None
            else min_compress_bytes
        ),
    )
    if not isinstance(all2all_manager, MeshIpcP2pEpAll2AllManager):
        raise EpIpcPlanError(
            "build_moe_prepare_finalize requires a MeshIpcP2pEpAll2AllManager "
            f"instance, got {type(all2all_manager).__name__}"
        )
    if all2all_manager.ep_size != ep_size or _normalize_wire_codec(
        all2all_manager.wire_codec
    ) != _normalize_wire_codec(wire_codec):
        raise EpIpcPlanError(
            f"EP/wire mismatch between prepare_finalize (ep={ep_size}, "
            f"wire={wire_codec!r}) and manager (ep={all2all_manager.ep_size}, "
            f"wire={all2all_manager.wire_codec!r})"
        )
    if (
        min_compress_bytes is not None
        and all2all_manager.min_compress_bytes != int(min_compress_bytes)
    ):
        raise EpIpcPlanError(
            f"min_compress_bytes mismatch: {min_compress_bytes} != "
            f"{all2all_manager.min_compress_bytes}"
        )
    if (
        bundle_digest
        and all2all_manager.bundle_digest
        and bundle_digest != all2all_manager.bundle_digest
    ):
        raise EpIpcPlanError(
            f"ClusterPlan bundle_digest mismatch: {bundle_digest!r} != "
            f"{all2all_manager.bundle_digest!r}"
        )

    moe_par = getattr(moe, "moe_parallel_config", None)
    if moe_par is not None:
        moe_ep = int(getattr(moe_par, "ep_size", ep_size))
        if moe_ep != ep_size:
            raise EpIpcPlanError(
                f"MoE ep_size={moe_ep} != expected ep_size={ep_size}"
            )
        is_sp = bool(getattr(moe_par, "is_sequence_parallel", False))
    else:
        is_sp = False

    return _make_prepare_finalize_instance(
        all2all_manager=all2all_manager,
        is_sequence_parallel=is_sp,
        use_monolithic=bool(use_monolithic),
    )


def _check_cuda_rc(rc: int, name: str) -> None:
    if int(rc) != 0:
        raise RuntimeError(f"{name} failed with cudaError={int(rc)}")


def launch_sm120_tile_publish(
    src: torch.Tensor,
    peer_dst: torch.Tensor,
    *,
    local_dst: torch.Tensor | None = None,
    wire_codec: str | int = "bf16",
    index_mode: int = SM120_TILE_IDX_CONTIG,
    row_indices: torch.Tensor | None = None,
    dev_row_count: torch.Tensor | None = None,
    peer_count_dst: torch.Tensor | None = None,
    src_row_limit: int | None = None,
    aux_src: torch.Tensor | None = None,
    aux_local_dst: torch.Tensor | None = None,
    aux_peer_dst: torch.Tensor | None = None,
    vc_id: int = 0,
    skip_fwht: bool = False,
    c2_diag_gain: bool = False,
    flags: int = 0,
    dev_seq: torch.Tensor | None = None,
    dev_done: torch.Tensor | None = None,
    peer_flag: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
    lib_path: str | Path | None = None,
) -> None:
    """Launch ``sm120_tile_publish`` for BF16/HAD8/HAD6_PK with optional FP32 aux."""
    lib = load_sm120_ep_ipc_lib(lib_path)
    num_rows = int(src.shape[0])
    row_elems = int(src.shape[-1]) if src.ndim >= 2 else int(src.numel() // max(1, num_rows))
    eff_flags = int(flags)
    if c2_diag_gain:
        eff_flags |= SM120_TILE_FLAG_C2_DIAG_GAIN
    if skip_fwht and not (eff_flags & SM120_TILE_FLAG_C2_DIAG_GAIN):
        eff_flags |= SM120_TILE_FLAG_SKIP_FWHT
    elif eff_flags & SM120_TILE_FLAG_C2_DIAG_GAIN:
        eff_flags &= ~SM120_TILE_FLAG_SKIP_FWHT

    pub = Sm120TilePublishDesc()
    pub.src = ctypes.c_void_p(int(src.data_ptr()))
    pub.local_dst = ctypes.c_void_p(int(local_dst.data_ptr())) if local_dst is not None else ctypes.c_void_p(0)
    pub.peer_dst = ctypes.c_void_p(int(peer_dst.data_ptr()))
    pub.num_rows = num_rows
    pub.row_elems = row_elems
    pub.wire_codec = _wire_codec_to_tile_enum(wire_codec)
    pub.index_mode = int(index_mode)
    if row_indices is not None:
        pub.row_indices = ctypes.c_void_p(int(row_indices.data_ptr()))
    if dev_row_count is not None:
        pub.dev_row_count = ctypes.c_void_p(int(dev_row_count.data_ptr()))
    if peer_count_dst is not None:
        pub.peer_count_dst = ctypes.c_void_p(int(peer_count_dst.data_ptr()))
    pub.src_row_limit = num_rows if src_row_limit is None else int(src_row_limit)
    if aux_src is not None:
        pub.num_aux = 1
        pub.aux_src[0] = ctypes.c_void_p(int(aux_src.data_ptr()))
        if aux_local_dst is not None:
            pub.aux_local_dst[0] = ctypes.c_void_p(int(aux_local_dst.data_ptr()))
        if aux_peer_dst is not None:
            pub.aux_peer_dst[0] = ctypes.c_void_p(int(aux_peer_dst.data_ptr()))
        pub.aux_row_bytes[0] = (
            int(aux_src.numel() // max(1, num_rows)) * aux_src.element_size()
            if int(index_mode) == SM120_TILE_IDX_GATHER
            else int(aux_src.numel()) * aux_src.element_size()
        )
    pub.vc_id = int(vc_id)
    pub.flags = eff_flags
    if dev_seq is not None:
        pub.dev_seq = ctypes.c_void_p(int(dev_seq.data_ptr()))
    if dev_done is not None:
        pub.dev_done = ctypes.c_void_p(int(dev_done.data_ptr()))
    if peer_flag is not None:
        pub.peer_flag = ctypes.c_void_p(int(peer_flag.data_ptr()))
    st_ptr = ctypes.c_void_p(
        int(stream.cuda_stream if stream is not None else torch.cuda.current_stream(src.device).cuda_stream)
    )
    _check_cuda_rc(lib.sm120_tile_publish(ctypes.byref(pub), st_ptr), "sm120_tile_publish")


def launch_sm120_tile_await_fold(
    out: torch.Tensor,
    peer_src: torch.Tensor,
    *,
    local_src: torch.Tensor | None = None,
    local_aux: torch.Tensor | None = None,
    peer_aux: torch.Tensor | None = None,
    out_aux: torch.Tensor | None = None,
    row_indices: torch.Tensor | None = None,
    num_rows: int | None = None,
    row_elems: int | None = None,
    wire_codec: str | int = "bf16",
    index_mode: int = SM120_TILE_IDX_CONTIG,
    monoid_op: int = SM120_TILE_MONOID_C0_ADD,
    lse_base_e: bool = False,
    skip_fwht: bool = False,
    c2_local_left: bool = False,
    c2_diag_gain: bool = False,
    flags: int = 0,
    vc_id: int = 0,
    local_flag: torch.Tensor | None = None,
    dev_seq: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
    lib_path: str | Path | None = None,
) -> None:
    """Launch ``sm120_tile_await_fold`` for all 8 monoid ops & ordered/diag C2 flags.

    Monoid ops & FP32 aux layouts (lockstep with Metal 4 ``rdma/mesh-tile-transfer.h``):
      - ``0 OVERWRITE``, ``1 C0_ADD``, ``4 C0_MAX``, ``5 C0_MIN``: no aux required
      - ``2 C1_ONLINE_SOFTMAX``: ``aux[row]`` (LSE in log2 or ln via ``lse_base_e``)
      - ``3 C2_AFFINE_SCAN``: scalar ``aux[row]`` or diagonal ``aux[row, col]``
        (``c2_diag_gain=True``; enforces ``skip_fwht=False``). ``c2_local_left=False`` computes
        ``peer (+) local = (a_p*a_l, a_p*b_l + b_p)``; ``True`` computes
        ``local (+) peer = (a_l*a_p, a_l*b_p + b_l)``.
      - ``6 C1_WELFORD``: ``aux[row, 3] = [count, mean, m2]`` (Chan parallel combine);
        payload merges via ``(n_a/n)*local + (n_b/n)*peer`` when ``local_src`` is provided.
      - ``7 C1_ONLINE_LSE``: ``aux[row]`` merged via ``max(la,lb) + log(1 + exp(-|la-lb|))``
        (ln or log2 via ``lse_base_e``); payload selects argmax side if ``local_src`` is provided.
    """
    lib = load_sm120_ep_ipc_lib(lib_path)
    ref = local_src if local_src is not None else out
    eff_rows = int(ref.shape[0]) if num_rows is None else int(num_rows)
    eff_cols = (
        int(ref.shape[-1]) if ref.ndim >= 2 else int(ref.numel() // max(1, eff_rows))
    ) if row_elems is None else int(row_elems)
    eff_flags = int(flags)
    if lse_base_e:
        eff_flags |= SM120_TILE_FLAG_LSE_BASE_E
    if skip_fwht:
        eff_flags |= SM120_TILE_FLAG_SKIP_FWHT
    if c2_local_left:
        eff_flags |= SM120_TILE_FLAG_C2_LOCAL_LEFT
    if c2_diag_gain:
        eff_flags |= SM120_TILE_FLAG_C2_DIAG_GAIN
    if (eff_flags & SM120_TILE_FLAG_C2_DIAG_GAIN) or int(monoid_op) in (
        SM120_TILE_MONOID_C0_MAX,
        SM120_TILE_MONOID_C0_MIN,
    ):
        eff_flags &= ~SM120_TILE_FLAG_SKIP_FWHT

    fold = Sm120TileAwaitFoldDesc()
    fold.out = ctypes.c_void_p(int(out.data_ptr()))
    fold.local_src = ctypes.c_void_p(int(local_src.data_ptr())) if local_src is not None else ctypes.c_void_p(0)
    fold.peer_src = ctypes.c_void_p(int(peer_src.data_ptr()))
    if local_aux is not None:
        fold.local_aux = ctypes.c_void_p(int(local_aux.data_ptr()))
    if peer_aux is not None:
        fold.peer_aux = ctypes.c_void_p(int(peer_aux.data_ptr()))
    if out_aux is not None:
        fold.out_aux = ctypes.c_void_p(int(out_aux.data_ptr()))
    if row_indices is not None:
        fold.row_indices = ctypes.c_void_p(int(row_indices.data_ptr()))
    fold.num_rows = eff_rows
    fold.row_elems = eff_cols
    fold.wire_codec = _wire_codec_to_tile_enum(wire_codec)
    fold.index_mode = int(index_mode)
    fold.monoid_op = int(monoid_op)
    fold.flags = eff_flags
    fold.vc_id = int(vc_id)
    if local_flag is not None:
        fold.local_flag = ctypes.c_void_p(int(local_flag.data_ptr()))
    if dev_seq is not None:
        fold.dev_seq = ctypes.c_void_p(int(dev_seq.data_ptr()))
    st_ptr = ctypes.c_void_p(
        int(stream.cuda_stream if stream is not None else torch.cuda.current_stream(out.device).cuda_stream)
    )
    _check_cuda_rc(lib.sm120_tile_await_fold(ctypes.byref(fold), st_ptr), "sm120_tile_await_fold")


def launch_sm120_fwht64_antithetic_pack(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    walsh_row: int = 0,
    lib_path: str | Path | None = None,
) -> None:
    lib = load_sm120_ep_ipc_lib(lib_path)
    k = int(src.shape[-1])
    m = int(src.numel() // max(1, k))
    stream = int(torch.cuda.current_stream(src.device).cuda_stream)
    _check_cuda_rc(
        lib.sm120_fwht64_antithetic_pack_bf16(
            src.data_ptr(), dst.data_ptr(), m, k, int(walsh_row) & 63, stream
        ),
        "sm120_fwht64_antithetic_pack_bf16",
    )


def launch_sm120_sel2_had_encode(
    w_src: torch.Tensor,
    w_data: torch.Tensor,
    w_scale: torch.Tensor,
    w_meta: torch.Tensor,
    *,
    bits: int = 4,
    walsh_row: int = 0,
    lib_path: str | Path | None = None,
) -> None:
    lib = load_sm120_ep_ipc_lib(lib_path)
    n, k = int(w_src.shape[0]), int(w_src.shape[1])
    stream = int(torch.cuda.current_stream(w_src.device).cuda_stream)
    fn_name = "sm120_sel2_had_int4_encode" if int(bits) == 4 else "sm120_sel2_had_int6_encode"
    _check_cuda_rc(
        getattr(lib, fn_name)(
            w_src.data_ptr(),
            w_data.data_ptr(),
            w_scale.data_ptr(),
            w_meta.data_ptr(),
            n,
            k,
            int(walsh_row) & 63,
            stream,
        ),
        fn_name,
    )


def launch_sm120_router_subspace_encode(
    src: torch.Tensor,
    dst_q: torch.Tensor,
    dst_scale: torch.Tensor,
    *,
    bits: int = 5,
    lib_path: str | Path | None = None,
) -> None:
    lib = load_sm120_ep_ipc_lib(lib_path)
    k = int(src.shape[-1])
    n = int(src.numel() // max(1, k))
    stream = int(torch.cuda.current_stream(src.device).cuda_stream)
    fn_name = "sm120_router_subspace_5b_encode" if int(bits) == 5 else "sm120_router_subspace_7b_encode"
    _check_cuda_rc(
        getattr(lib, fn_name)(src.data_ptr(), dst_q.data_ptr(), dst_scale.data_ptr(), n, k, stream),
        fn_name,
    )


def launch_sm120_lut4_16_gemv(
    x: torch.Tensor,
    w_data: torch.Tensor,
    w_scale: torch.Tensor,
    w_codebook16: torch.Tensor,
    y: torch.Tensor,
    *,
    lib_path: str | Path | None = None,
) -> None:
    lib = load_sm120_ep_ipc_lib(lib_path)
    k = int(x.shape[-1])
    m = int(x.numel() // max(1, k))
    n = int(y.shape[-1])
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    _check_cuda_rc(
        lib.sm120_lut4_16_gemv_bf16(
            x.data_ptr(), w_data.data_ptr(), w_scale.data_ptr(), w_codebook16.data_ptr(), y.data_ptr(), m, n, k, stream
        ),
        "sm120_lut4_16_gemv_bf16",
    )


def launch_sm120_recurrent_carry_step(
    h_base: torch.Tensor,
    h_carry_q: torch.Tensor | None,
    h_carry_sc: torch.Tensor | None,
    u_in: torch.Tensor,
    decay: torch.Tensor | None,
    out_base: torch.Tensor,
    out_carry_q: torch.Tensor,
    out_carry_sc: torch.Tensor,
    *,
    one_minus_decay: bool = False,
    lib_path: str | Path | None = None,
) -> None:
    lib = load_sm120_ep_ipc_lib(lib_path)
    d = int(h_base.shape[-1])
    m = int(h_base.numel() // max(1, d))
    has_carry = h_carry_q is not None and h_carry_sc is not None
    flags = (1 if decay is not None else 0) | (0 if has_carry else 2) | (4 if one_minus_decay else 0)
    stream = int(torch.cuda.current_stream(h_base.device).cuda_stream)
    _check_cuda_rc(
        lib.sm120_recurrent_carry_step_bf16_i8(
            h_base.data_ptr(),
            h_carry_q.data_ptr() if has_carry else 0,
            h_carry_sc.data_ptr() if has_carry else 0,
            u_in.data_ptr(),
            decay.data_ptr() if decay is not None else 0,
            out_base.data_ptr(),
            out_carry_q.data_ptr(),
            out_carry_sc.data_ptr(),
            m,
            d,
            flags,
            stream,
        ),
        "sm120_recurrent_carry_step_bf16_i8",
    )


class Sm120NicRailVcPtrs(ctypes.Structure):
    """Device-accessible pinned-ring pointers for one cross-node NIC VirtualChannel."""

    _fields_ = [
        ("tx_buf", ctypes.c_void_p),
        ("rx_buf", ctypes.c_void_p),
        ("tx_doorbell_base", ctypes.c_void_p),
        ("rx_doorbell_base", ctypes.c_void_p),
        ("tx_seq_dev", ctypes.c_void_p),
        ("tx_done_dev", ctypes.c_void_p),
        ("rx_seq_dev", ctypes.c_void_p),
        ("slot_bytes", ctypes.c_uint64),
    ]


class Sm120NicRailTransport:
    """Cross-node multi-rail pinned-ring NIC transport for ``sm120_tile_publish`` / ``sm120_tile_await_fold``.

    Executes the EXACT SAME CUDA wire-codec + monoid-fold kernels as intra-node PCIe5 P2P
    across 1..4 TCP_NODELAY rails (e.g. ws-1 <-> ws-2 40G thunderbolt0 + 10G enp12s0).
    """

    def __init__(
        self,
        rails: Sequence[tuple[str, int, str, int, bool]],
        *,
        num_vcs: int = 4,
        slot_bytes: int = 2 * 1024 * 1024,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib = load_sm120_ep_ipc_lib(lib_path)
        self.num_vcs = int(num_vcs)
        self.num_rails = len(rails)
        if self.num_rails <= 0 or self.num_rails > 4:
            raise EpIpcPlanError(f"Expected 1..4 NIC rails, got {self.num_rails}")
        lip_arr = (ctypes.c_char_p * self.num_rails)(*[r[0].encode("utf-8") for r in rails])
        lp_arr = (ctypes.c_int * self.num_rails)(*[int(r[1]) for r in rails])
        pip_arr = (ctypes.c_char_p * self.num_rails)(*[r[2].encode("utf-8") for r in rails])
        pp_arr = (ctypes.c_int * self.num_rails)(*[int(r[3]) for r in rails])
        srv_mask = 0
        for i, r in enumerate(rails):
            if r[4]:
                srv_mask |= 1 << i
        handle = ctypes.c_void_p(0)
        rc = self._lib.sm120_nic_rail_create(
            self.num_vcs,
            int(slot_bytes),
            self.num_rails,
            lip_arr,
            lp_arr,
            pip_arr,
            pp_arr,
            srv_mask,
            ctypes.byref(handle),
        )
        _check_cuda_rc(rc, "sm120_nic_rail_create")
        self._handle = handle
        self._vc_ptrs: list[Sm120NicRailVcPtrs] = []
        for vc in range(self.num_vcs):
            ptrs = Sm120NicRailVcPtrs()
            _check_cuda_rc(
                self._lib.sm120_nic_rail_get_vc_ptrs(self._handle, vc, ctypes.byref(ptrs)),
                f"sm120_nic_rail_get_vc_ptrs(vc={vc})",
            )
            self._vc_ptrs.append(ptrs)

    def vc_ptrs(self, vc_id: int) -> Sm120NicRailVcPtrs:
        return self._vc_ptrs[int(vc_id)]

    def bind_vc_rail(self, vc_id: int, rail_idx: int) -> None:
        """Bind ``vc_id`` explicitly to physical NIC rail ``rail_idx`` (from FabricTileTransferSchedule)."""
        _check_cuda_rc(
            self._lib.sm120_nic_rail_bind_vc_rail(self._handle, int(vc_id), int(rail_idx)),
            f"sm120_nic_rail_bind_vc_rail(vc={vc_id},rail={rail_idx})",
        )

    def publish(
        self,
        local_src: torch.Tensor,
        *,
        vc_id: int = 0,
        wire_codec: str = "had_int6_pk",
        local_aux: torch.Tensor | None = None,
        skip_fwht: bool = False,
        c2_diag_gain: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> int:
        """Async non-blocking publish of ``local_src`` (+ optional FP32 aux) onto NIC rail(s)."""
        ptrs = self._vc_ptrs[int(vc_id)]
        st_ptr = ctypes.c_void_p(
            int(stream.cuda_stream if stream is not None else torch.cuda.current_stream(local_src.device).cuda_stream)
        )
        num_rows = int(local_src.shape[0])
        row_elems = int(local_src.numel() // max(1, num_rows))
        codec_id = _wire_codec_to_tile_enum(wire_codec)
        main_wire = num_rows * _wire_row_bytes(row_elems, wire_codec)
        aux_off = _align_up(main_wire, 16)
        aux_bytes = int(local_aux.numel() * local_aux.element_size()) if local_aux is not None else 0
        total_frame = aux_off + aux_bytes if aux_bytes > 0 else main_wire
        _check_cuda_rc(
            self._lib.sm120_nic_rail_set_vc_bytes(self._handle, int(vc_id), int(total_frame)),
            "sm120_nic_rail_set_vc_bytes",
        )

        pub = Sm120TilePublishDesc()
        pub.src = ctypes.c_void_p(int(local_src.data_ptr()))
        pub.peer_dst = ctypes.c_void_p(int(ptrs.tx_buf))
        pub.num_rows = num_rows
        pub.row_elems = row_elems
        pub.wire_codec = codec_id
        pub.index_mode = SM120_TILE_IDX_CONTIG
        if local_aux is not None and aux_bytes > 0:
            pub.num_aux = 1
            pub.aux_src[0] = ctypes.c_void_p(int(local_aux.data_ptr()))
            pub.aux_peer_dst[0] = ctypes.c_void_p(int(ptrs.tx_buf) + aux_off)
            pub.aux_row_bytes[0] = aux_bytes
        pub.vc_id = int(vc_id)
        pub_flags = (SM120_TILE_FLAG_C2_DIAG_GAIN if c2_diag_gain else 0)
        if skip_fwht and not c2_diag_gain:
            pub_flags |= SM120_TILE_FLAG_SKIP_FWHT
        pub.flags = pub_flags
        pub.dev_seq = ctypes.c_void_p(int(ptrs.tx_seq_dev))
        pub.dev_done = ctypes.c_void_p(int(ptrs.tx_done_dev))
        pub.peer_flag = ctypes.c_void_p(int(ptrs.tx_doorbell_base))
        _check_cuda_rc(
            self._lib.sm120_tile_publish(ctypes.byref(pub), st_ptr),
            f"sm120_tile_publish(nic_rail,vc={vc_id})",
        )
        return aux_off

    def await_fold(
        self,
        local_src: torch.Tensor,
        out: torch.Tensor,
        *,
        vc_id: int = 0,
        wire_codec: str = "had_int6_pk",
        monoid_op: int = SM120_TILE_MONOID_C0_ADD,
        local_aux: torch.Tensor | None = None,
        out_aux: torch.Tensor | None = None,
        flags: int = 1,
        skip_fwht: bool = False,
        c2_local_left: bool = False,
        c2_diag_gain: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Await peer NIC arrival on ``vc_id`` and fold into ``out`` (+ optional ``out_aux``)."""
        ptrs = self._vc_ptrs[int(vc_id)]
        st_ptr = ctypes.c_void_p(
            int(stream.cuda_stream if stream is not None else torch.cuda.current_stream(local_src.device).cuda_stream)
        )
        num_rows = int(local_src.shape[0])
        row_elems = int(local_src.numel() // max(1, num_rows))
        codec_id = _wire_codec_to_tile_enum(wire_codec)
        main_wire = num_rows * _wire_row_bytes(row_elems, wire_codec)
        aux_off = _align_up(main_wire, 16)
        aux_bytes = int(local_aux.numel() * local_aux.element_size()) if local_aux is not None else 0

        eff_flags = int(flags)
        if skip_fwht:
            eff_flags |= SM120_TILE_FLAG_SKIP_FWHT
        if c2_local_left:
            eff_flags |= SM120_TILE_FLAG_C2_LOCAL_LEFT
        if c2_diag_gain:
            eff_flags |= SM120_TILE_FLAG_C2_DIAG_GAIN
        if eff_flags & SM120_TILE_FLAG_C2_DIAG_GAIN:
            eff_flags &= ~SM120_TILE_FLAG_SKIP_FWHT

        fold = Sm120TileAwaitFoldDesc()
        fold.out = ctypes.c_void_p(int(out.data_ptr()))
        fold.local_src = ctypes.c_void_p(int(local_src.data_ptr()))
        fold.peer_src = ctypes.c_void_p(int(ptrs.rx_buf))
        if local_aux is not None and aux_bytes > 0:
            fold.local_aux = ctypes.c_void_p(int(local_aux.data_ptr()))
            fold.peer_aux = ctypes.c_void_p(int(ptrs.rx_buf) + aux_off)
        if out_aux is not None:
            fold.out_aux = ctypes.c_void_p(int(out_aux.data_ptr()))
        fold.num_rows = num_rows
        fold.row_elems = row_elems
        fold.wire_codec = codec_id
        fold.index_mode = SM120_TILE_IDX_CONTIG
        fold.monoid_op = int(monoid_op)
        fold.flags = eff_flags
        fold.vc_id = int(vc_id)
        fold.local_flag = ctypes.c_void_p(int(ptrs.rx_doorbell_base))
        fold.dev_seq = ctypes.c_void_p(int(ptrs.rx_seq_dev))
        _check_cuda_rc(
            self._lib.sm120_tile_await_fold(ctypes.byref(fold), st_ptr),
            f"sm120_tile_await_fold(nic_rail,vc={vc_id})",
        )

    def exchange_fold(
        self,
        local_src: torch.Tensor,
        out: torch.Tensor,
        *,
        vc_id: int = 0,
        wire_codec: str = "had_int6_pk",
        monoid_op: int = SM120_TILE_MONOID_C0_ADD,
        local_aux: torch.Tensor | None = None,
        out_aux: torch.Tensor | None = None,
        flags: int = 1,
        skip_fwht: bool = False,
        c2_local_left: bool = False,
        c2_diag_gain: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Publish ``local_src`` (+ optional FP32 aux) across NIC rail(s) and fold peer into ``out``."""
        self.publish(
            local_src,
            vc_id=vc_id,
            wire_codec=wire_codec,
            local_aux=local_aux,
            skip_fwht=skip_fwht,
            c2_diag_gain=c2_diag_gain,
            stream=stream,
        )
        self.await_fold(
            local_src,
            out,
            vc_id=vc_id,
            wire_codec=wire_codec,
            monoid_op=monoid_op,
            local_aux=local_aux,
            out_aux=out_aux,
            flags=flags,
            skip_fwht=skip_fwht,
            c2_local_left=c2_local_left,
            c2_diag_gain=c2_diag_gain,
            stream=stream,
        )

    def destroy(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.sm120_nic_rail_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)


from .sm120_jit_codegen import (  # noqa: E402
    EpilogueOp,
    Sm120CompiledKernel,
    Sm120JitCache,
    Sm120JitKernelSource,
    get_default_sm120_jit_cache,
    lower_tile_monoid_to_sm120_cuda,
)


def lower_custom_tile_monoid_fold(
    prog: Any,
    *,
    epilogue_ops: tuple[Any, ...] = (),
    kernel_name: str | None = None,
    transfer_node: Any | None = None,
) -> Sm120JitKernelSource:
    """Lower a custom ``TileMonoidProgram`` fold/epilogue into a specialized SM120 kernel."""
    return lower_tile_monoid_to_sm120_cuda(
        prog,
        epilogue_ops=epilogue_ops,
        kernel_name=kernel_name,
        transfer_node=transfer_node,
    )


def compile_custom_tile_monoid_fold(
    prog: Any,
    *,
    epilogue_ops: tuple[Any, ...] = (),
    kernel_name: str | None = None,
    transfer_node: Any | None = None,
    cache: Sm120JitCache | None = None,
    device: int = 0,
    arch: str | None = None,
) -> Sm120CompiledKernel:
    """JIT-compile a custom ``TileMonoidProgram`` fold/epilogue via NVRTC/PTX cache."""
    jit = cache if cache is not None else get_default_sm120_jit_cache()
    return jit.compile_program(
        prog,
        epilogue_ops=epilogue_ops,
        kernel_name=kernel_name,
        transfer_node=transfer_node,
        device=device,
        arch=arch,
    )


__all__ = [
    "DEFAULT_DISPATCH_HAD6_MIN_M",
    "DEFAULT_MIN_COMPRESS_BYTES",
    "DEFAULT_NVFP4_DISPATCH_MIN_M_POST",
    "EpIpcPlanError",
    "EpilogueOp",
    "MeshIpcP2pEpAll2AllManager",
    "SM120_TILE_CODEC_BF16",
    "SM120_TILE_CODEC_HAD6_PK",
    "SM120_TILE_CODEC_HAD8",
    "SM120_TILE_CODEC_RAW_U8",
    "SM120_TILE_FLAG_C2_DIAG_GAIN",
    "SM120_TILE_FLAG_C2_LOCAL_LEFT",
    "SM120_TILE_FLAG_LSE_BASE_E",
    "SM120_TILE_FLAG_SKIP_FWHT",
    "SM120_TILE_IDX_CONTIG",
    "SM120_TILE_IDX_GATHER",
    "SM120_TILE_IDX_SCATTER",
    "SM120_TILE_MONOID_C0_ADD",
    "SM120_TILE_MONOID_C0_MAX",
    "SM120_TILE_MONOID_C0_MIN",
    "SM120_TILE_MONOID_C1_ONLINE_LSE",
    "SM120_TILE_MONOID_C1_ONLINE_SOFTMAX",
    "SM120_TILE_MONOID_C1_WELFORD",
    "SM120_TILE_MONOID_C2_AFFINE_SCAN",
    "SM120_TILE_MONOID_OVERWRITE",
    "Sm120CompiledKernel",
    "Sm120JitCache",
    "Sm120JitKernelSource",
    "Sm120NicRailTransport",
    "Sm120NicRailVcPtrs",
    "Sm120TileAwaitFoldDesc",
    "Sm120TilePublishDesc",
    "build_all2all_manager",
    "build_ep_ipc_compiled_plan",
    "build_moe_prepare_finalize",
    "compact_peer_mask_cpu",
    "compile_custom_tile_monoid_fold",
    "compile_sm120_ep_ipc_lib",
    "decode_combine_fwht64",
    "encode_combine_fwht64",
    "fwht64_orthonormal",
    "get_default_sm120_jit_cache",
    "launch_sm120_fwht64_antithetic_pack",
    "launch_sm120_lut4_16_gemv",
    "launch_sm120_recurrent_carry_step",
    "launch_sm120_router_subspace_encode",
    "launch_sm120_sel2_had_encode",
    "launch_sm120_tile_await_fold",
    "launch_sm120_tile_publish",
    "load_sm120_ep_ipc_lib",
    "lower_custom_tile_monoid_fold",
    "lower_tile_monoid_to_sm120_cuda",
]
