# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Blackwell SM120 (sm_120a) Strictly-Library-Dtype Einsum, FA4, Draft & Optimizer Backend.

Consumes the 4 generalized IR contracts from ``einsum_ir.py``:
  1. ``EinsumContract``           -> ``libsm120_einsum_ops.so`` (BF16 / FP8_E4M3 MMA + SYRK / Polar-Express)
                                     & ``libsm120_einsum_fa4.so`` (mixed BF16+NVFP4)
  2. ``StreamingSoftmaxContract`` -> ``libsm120_einsum_fa4.so`` (dense FA4 BF16/FP8/INT8/NVFP4/mixed)
                                     & ``libsm120_einsum_ops.so`` (indexed gather-GQA fwd/bwd)
  3. ``ChunkedOnlineLSEContract`` -> ``libsm120_einsum_ops.so`` (zero-[N,V] HBM top-K CE fwd+bwd)
  4. ``StateUpdateContract``      -> ``libsm120_einsum_ops.so`` (single-launch AdamW, Muon-NS,
                                     global grad-norm clip, Polyak EMA)

Strictly canonical library dtypes only (BF16, FP8_E4M3 with DYNAMIC_PO2_GAUGE, INT8_SYM,
NVFP4_E2M1, FP32). Both shared libraries build and load lazily (safe on macOS/CPU).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, replace as _dc_replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple

import torch

from . import numerics_ir as _numerics_ir
from .codec_registry import MemScope
from .compiled_plan import ScopedWorkspaceOwner, ScopedWorkspacePlan, WorkspaceSlotSpec
from .einsum_ir import (
    ChunkedOnlineLSEContract,
    DualContractionActSpec,
    EinsumContract,
    EpilogueSpec,
    StateUpdateContract,
    StreamingSoftmaxContract,
    TensorAtom,
    parse_binary_einsum,
    select_streaming_softmax_schedule,
    validate_library_compute_atom,
)

# Canonical IR opcodes, dtypes, elementwise sub-ops & draft attention mask enums
MG_DTYPE_BF16: int = int(getattr(_numerics_ir, "MG_DTYPE_BF16", 0))
MG_DTYPE_F32: int = int(getattr(_numerics_ir, "MG_DTYPE_F32", 2))
MG_DTYPE_I32: int = int(getattr(_numerics_ir, "MG_DTYPE_I32", 3))
MG_DTYPE_U32: int = int(getattr(_numerics_ir, "MG_DTYPE_U32", 4))

MG_OP_EMBEDDING: int = int(getattr(_numerics_ir, "MG_OP_EMBEDDING", 1))
MG_OP_LINEAR: int = int(getattr(_numerics_ir, "MG_OP_LINEAR", 2))
MG_OP_LINEAR_PUBLISH: int = int(getattr(_numerics_ir, "MG_OP_LINEAR_PUBLISH", 3))
MG_OP_CROSSING_SUM_NORM: int = int(getattr(_numerics_ir, "MG_OP_CROSSING_SUM_NORM", 4))
MG_OP_RMS_NORM: int = int(getattr(_numerics_ir, "MG_OP_RMS_NORM", 5))
MG_OP_HEAD_NORM_ROPE: int = int(getattr(_numerics_ir, "MG_OP_HEAD_NORM_ROPE", 6))
MG_OP_GATE_UP_ACT: int = int(getattr(_numerics_ir, "MG_OP_GATE_UP_ACT", 8))
MG_OP_ELEMENTWISE: int = int(getattr(_numerics_ir, "MG_OP_ELEMENTWISE", 10))
MG_OP_ALLREDUCE: int = int(getattr(_numerics_ir, "MG_OP_ALLREDUCE", 12))
MG_OP_CONCAT: int = int(getattr(_numerics_ir, "MG_OP_CONCAT", 13))
MG_OP_LINEAR_DX: int = int(getattr(_numerics_ir, "MG_OP_LINEAR_DX", 29))
MG_OP_LINEAR_DW: int = int(getattr(_numerics_ir, "MG_OP_LINEAR_DW", 30))
MG_OP_ZERO_F32: int = int(getattr(_numerics_ir, "MG_OP_ZERO_F32", 42))
MG_OP_TRANSPOSE: int = int(getattr(_numerics_ir, "MG_OP_TRANSPOSE", 100))
MG_OP_GATHER_ROWS: int = int(getattr(_numerics_ir, "MG_OP_GATHER_ROWS", 101))
MG_OP_DRAFT_GATHER_GQA_FWD: int = int(getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_FWD", 115))
MG_OP_DRAFT_GATHER_GQA_BWD: int = int(getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD", 116))
MG_OP_LM_HEAD_TOPK_CE_BWD: int = int(getattr(_numerics_ir, "MG_OP_LM_HEAD_TOPK_CE_BWD", 117))
MG_OP_DRAFT_GATHER_GQA_BWD_CTX: int = int(getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", 118))
MG_OP_OPT_ADAMW: int = int(getattr(_numerics_ir, "MG_OP_OPT_ADAMW", 119))
MG_OP_OPT_MUON_NS: int = int(getattr(_numerics_ir, "MG_OP_OPT_MUON_NS", 125))
MG_OP_AIR_KERNEL: int = int(getattr(_numerics_ir, "MG_OP_AIR_KERNEL", 128))

# Native C++ Whole-Graph Executor OpKinds (1-for-1 match with csrc/sm120_graph_exec.cu)
SM120_GRAPH_OP_LINEAR: int = 1
SM120_GRAPH_OP_EINSUM: int = 2
SM120_GRAPH_OP_GATE_UP_ACT: int = 3
SM120_GRAPH_OP_RMS_NORM: int = 4
SM120_GRAPH_OP_CROSSING_SUM_NORM: int = 5
SM120_GRAPH_OP_HEAD_NORM_ROPE: int = 6
SM120_GRAPH_OP_ELEMENTWISE: int = 7
SM120_GRAPH_OP_EMBEDDING: int = 8
SM120_GRAPH_OP_GATHER_ROWS: int = 9
SM120_GRAPH_OP_CONCAT: int = 10
SM120_GRAPH_OP_TRANSPOSE: int = 11
SM120_GRAPH_OP_ZERO_F32: int = 12
SM120_GRAPH_OP_FA4_BF16: int = 13
SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD: int = 14
SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD: int = 15
SM120_GRAPH_OP_OPT_ADAMW: int = 16
SM120_GRAPH_OP_OPT_MUON_NS: int = 17
SM120_GRAPH_OP_EINSUM_FP8: int = 18
SM120_GRAPH_OP_PACK_DOMAIN: int = 19
SM120_GRAPH_OP_FA4_TYPED: int = 20
SM120_GRAPH_OP_EINSUM_MIXED_NVFP4: int = 21

_PACK_DOMAIN_CODE: dict[str, int] = {
    "quant_row_fp8": 0,
    "quant_col_vt_fp8": 1,
    "quant_row_i8": 2,
    "pack_mixed_bf16_nvfp4": 3,
    "quant_tensor_fp8": 4,
}


class Sm120Fa4FnTable(ctypes.Structure):
    _fields_ = [
        ("fa4_bf16", ctypes.c_void_p),
        ("fa4_fp8", ctypes.c_void_p),
        ("fa4_fp8_full", ctypes.c_void_p),
        ("fa4_i8", ctypes.c_void_p),
        ("fa4_mixed_nvfp4", ctypes.c_void_p),
        ("einsum_mixed_nvfp4", ctypes.c_void_p),
    ]

# Native Elementwise Sub-Ops (0..15 match MG_EW_*, 16..24 extended)
SM120_EW_ADD: int = 0
SM120_EW_MUL: int = 1
SM120_EW_SCALE: int = 2
SM120_EW_ADD_SCALE: int = 3
SM120_EW_GELU: int = 4
SM120_EW_SILU: int = 5
SM120_EW_RELU: int = 6
SM120_EW_COPY: int = 7
SM120_EW_MUL_SLICE: int = 8
SM120_EW_RES_SCALE: int = 9
SM120_EW_TANH: int = 10
SM120_EW_SOFTCAP: int = 11
SM120_EW_SIGMOID: int = 12
SM120_EW_SUB: int = 13
SM120_EW_ADD_CONST: int = 14
SM120_EW_RSUB_CONST: int = 15
SM120_EW_DIV: int = 16
SM120_EW_EXP: int = 17
SM120_EW_RSQRT: int = 18
SM120_EW_NEG: int = 19
SM120_EW_CLAMP: int = 20
SM120_EW_SILU_MUL: int = 21
SM120_EW_GELU_MUL: int = 22
SM120_EW_CAST_BF16_F32: int = 23
SM120_EW_CAST_F32_BF16: int = 24


class UnsupportedMeshIROpError(RuntimeError):
    """Fail-closed compile-time error raised when a MeshIRGraph node cannot be lowered to SM120."""


class Sm120OpDesc(ctypes.Structure):
    """Flat POD C++ descriptor matching ``struct Sm120OpDesc`` in ``csrc/sm120_graph_exec.cu``."""

    _fields_ = [
        ("op_kind", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("in_slots", ctypes.c_int32 * 8),
        ("out_slots", ctypes.c_int32 * 4),
        ("u", ctypes.c_int64 * 8),
        ("f", ctypes.c_float * 4),
    ]


assert ctypes.sizeof(Sm120OpDesc) == 136, f"Sm120OpDesc ABI mismatch: {ctypes.sizeof(Sm120OpDesc)}"

DRAFT_MASK_PARALLEL: int = 0
DRAFT_MASK_CAUSAL: int = 1
DRAFT_MASK_BLOCK_RECURRENT: int = 2

_MASK_MODE_MAP: dict[str, int] = {
    "parallel": DRAFT_MASK_PARALLEL,
    "causal": DRAFT_MASK_CAUSAL,
    "block_recurrent": DRAFT_MASK_BLOCK_RECURRENT,
}
_ACT_KIND_MAP: dict[str, int] = {"": 0, "none": 0, "silu": 1, "gelu": 2, "relu": 3, "tanh": 4}
_FAR_BIAS_NONE, _FAR_BIAS_PER_HEAD_FULL, _FAR_BIAS_SHARED_TAIL = 0, 1, 2
_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 256, 512})
_ARENA_ALIGN_BYTES: int = 256
_ADAMW_BLOCK_ELEMS: int = 4096

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_FA4_CU_PATH = _CSRC_DIR / "sm120_einsum_fa4.cu"
_OPS_CU_PATH = _CSRC_DIR / "sm120_einsum_ops.cu"
_GRAPH_EXEC_CU_PATH = _CSRC_DIR / "sm120_graph_exec.cu"

_LIB_LOCK = threading.Lock()
_FA4_LIB_CACHE: Optional[ctypes.CDLL] = None
_OPS_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_DEFAULT_OPS_LIB: Optional[ctypes.CDLL] = None


def parse_draft_mask_mode(
    mask_mode: int | str | None = None, *, causal_draft: bool = False
) -> int:
    """Normalize string/int ``mask_mode`` + legacy ``causal_draft`` to enum int."""
    if mask_mode is None:
        return DRAFT_MASK_CAUSAL if causal_draft else DRAFT_MASK_PARALLEL
    if isinstance(mask_mode, int) and not isinstance(mask_mode, bool):
        if mask_mode not in (DRAFT_MASK_PARALLEL, DRAFT_MASK_CAUSAL, DRAFT_MASK_BLOCK_RECURRENT):
            raise ValueError(f"Unsupported draft mask_mode int: {mask_mode}")
        return DRAFT_MASK_CAUSAL if (mask_mode == DRAFT_MASK_PARALLEL and causal_draft) else mask_mode
    key = str(mask_mode).strip().lower()
    if key not in _MASK_MODE_MAP:
        raise ValueError(f"Unsupported draft mask_mode={mask_mode!r}; expected one of {sorted(_MASK_MODE_MAP)}")
    mode = _MASK_MODE_MAP[key]
    return DRAFT_MASK_CAUSAL if (mode == DRAFT_MASK_PARALLEL and causal_draft) else mode


def _align_up(value: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    return 0 if value <= 0 else ((value + align - 1) // align) * align


def _find_nvcc(nvcc: str = "nvcc") -> str | None:
    found = shutil.which(nvcc)
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.3/bin/nvcc",
        "/usr/local/cuda-13/bin/nvcc",
        "/usr/local/cuda-12/bin/nvcc",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _current_cuda_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _check_cuda_rc(rc: int, op_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op_name} failed with CUDA error code {rc}")


def _resolve_gencode_flag(arch: str) -> str:
    a = str(arch).strip().lower()
    if a.startswith("sm_"):
        return f"-gencode=arch=compute_{a[3:]},code={a}"
    return a if a.startswith("-gencode=") else f"-arch={a}"


# ============================================================================
# Native Libraries: libsm120_einsum_fa4.so & libsm120_einsum_ops.so
# ============================================================================


def _bind_fa4_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, ci64, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
    cip, ci64p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64)
    specs = {
        "sm120_launch_fa4_bf16": [vp] * 5 + [ci] * 5 + [cip] + [ci64p] * 4 + [ci64] * 4 + [cf, cf, ci, ci, ci, vp],
        "sm120_launch_fa4_fp8": [vp] * 6 + [ci] * 5 + [cip] + [ci64p] * 4 + [ci64] * 4 + [cf, ci, ci, vp],
        "sm120_launch_fa4_fp8_full": [vp] * 7 + [ci] * 4 + [cf, ci, ci, vp],
        "sm120_launch_fa4_i8": [vp] * 6 + [ci] * 5 + [cip] + [ci64p] * 4 + [ci64] * 4 + [cf, ci, ci, vp],
        "sm120_launch_fa4_mixed_bf16_nvfp4": [vp] * 8 + [ci] * 6 + [cf, ci, ci, vp],
        "sm120_launch_einsum_mixed_bf16_nvfp4": [vp] * 7 + [ci] * 4 + [cf, cf, ci, vp],
    }
    for name, argtypes in specs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ci
    return lib


def compile_sm120_einsum_fa4_lib(
    output_path: str | Path | None = None,
    *,
    arch: str = "sm_120a",
    nvcc: str = "nvcc",
    maxrregcount: int = 168,
    force: bool = False,
) -> Path:
    """Compile ``csrc/sm120_einsum_fa4.cu`` into ``libsm120_einsum_fa4.so``."""
    h = hashlib.sha256(_FA4_CU_PATH.read_bytes() + f":{arch}:r{maxrregcount}".encode()).hexdigest()[:16]
    if output_path is not None:
        so_path = Path(output_path)
        so_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        cache_dir = Path.home() / ".cache" / "mesh" / "sm120"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libsm120_einsum_fa4_{h}.so"
    if not force and so_path.is_file():
        return so_path
    nvcc_bin = _find_nvcc(nvcc)
    if nvcc_bin is None:
        raise RuntimeError("nvcc not found; SM120 FA4 backend requires CUDA toolkit")
    tmp_so = so_path.parent / f".tmp_{os.getpid()}_{h}.so"
    cmd = [
        nvcc_bin, _resolve_gencode_flag(arch), "-O3", "--use_fast_math",
        f"-maxrregcount={int(maxrregcount)}", "--shared", "-Xcompiler", "-fPIC",
        str(_FA4_CU_PATH), "-lcuda", "-o", str(tmp_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f"nvcc {arch} build failed for sm120_einsum_fa4.cu:\n{res.stderr}\n{res.stdout}")
    os.replace(tmp_so, so_path)
    return so_path


def load_sm120_einsum_lib(*, force_rebuild: bool = False, maxrregcount: int = 168) -> ctypes.CDLL:
    """Compile (cached by source sha256) and dlopen ``libsm120_einsum_fa4.so``."""
    global _FA4_LIB_CACHE
    if _FA4_LIB_CACHE is not None and not force_rebuild:
        return _FA4_LIB_CACHE
    with _LIB_LOCK:
        if _FA4_LIB_CACHE is not None and not force_rebuild:
            return _FA4_LIB_CACHE
        env_lib = os.environ.get("SM120_EINSUM_FA4_LIB")
        so_path = (
            Path(env_lib)
            if (env_lib and not force_rebuild and Path(env_lib).is_file())
            else compile_sm120_einsum_fa4_lib(maxrregcount=maxrregcount, force=force_rebuild)
        )
        _FA4_LIB_CACHE = _bind_fa4_symbols(ctypes.CDLL(str(so_path)))
        return _FA4_LIB_CACHE


def _bind_ops_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, i32, i64, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int64, ctypes.c_float
    specs: dict[str, tuple[list[Any], Any]] = {
        "sm120_muon_ns_scratch_bytes": ([i32, i32], i64),
        "sm120_lm_head_topk_ce_bwd_scratch_bytes": ([i32, i32, i32], i64),
        "sm120_draft_gather_gqa_bwd_scratch_bytes": ([i32, i32, i32, i32], i64),
        "sm120_einsum_gemm_bf16": ([vp] * 4 + [i32] * 4 + [i64] * 8 + [i32] * 3 + [cf] * 3 + [i32, vp], ci),
        "sm120_einsum_gemm_fp8_e4m3": ([vp] * 6 + [i32] * 3 + [i64] * 4 + [i32, cf, cf, vp], ci),
        "sm120_polar_express_bf16": ([vp, vp, vp, i64, i32, i32, i32, vp, cf, i32, vp], ci),
        "sm120_fused_muon_ns_step_bf16": ([vp] * 5 + [i64, i32, i32, i32, vp] + [cf] * 6 + [i32] * 3 + [vp], ci),
        "sm120_fused_muon_ns_batched_bf16": ([vp] * 5 + [i32, vp, vp, i64, i32, vp] + [cf] * 6 + [i32] * 3 + [vp], ci),
        "sm120_draft_gather_gqa_fwd_bf16": ([vp] * 11 + [i64] * 26 + [cf] + [i32] * 12 + [vp], ci),
        "sm120_draft_gather_gqa_bwd_bf16": ([vp] * 18 + [i64] * 44 + [cf] + [i32] * 13 + [vp], ci),
        "sm120_lm_head_topk_ce_bwd_bf16": ([vp] * 9 + [i64] + [i32] * 4 + [cf, i32, vp], ci),
        "sm120_grad_norm_sq_flat_bf16": ([vp, vp, i64, vp], ci),
        "sm120_grad_norm_sq_multi_bf16": ([vp] * 6 + [i32, i32, vp], ci),
        "sm120_fused_adamw_flat_bf16": ([vp] * 5 + [cf] * 8 + [i32, i32, i64, vp], ci),
        "sm120_fused_adamw_multi_bf16": ([vp] * 9 + [cf] * 8 + [i32] * 4 + [vp], ci),
        "sm120_polyak_ema_multi_bf16": ([vp] * 5 + [cf, i32, i32, vp], ci),
        "sm120_graph_create": ([vp, i32, vp, i32, i32, vp, vp, i64, i32, vp, vp, i32, vp, i32], vp),
        "sm120_graph_run": ([vp, vp, i32, vp], ci),
        "sm120_graph_destroy": ([vp], None),
        "sm120_graph_arena_bytes": ([vp], i64),
        "sm120_graph_num_ops": ([vp], i32),
        "sm120_graph_is_captured": ([vp], i32),
    }
    for name, (argtypes, restype) in specs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def _ops_source_sha256(arch: str) -> str:
    h = hashlib.sha256(arch.encode("utf-8"))
    h.update(b"\0")
    h.update(_OPS_CU_PATH.read_bytes())
    h.update(b"\0")
    if _GRAPH_EXEC_CU_PATH.is_file():
        h.update(_GRAPH_EXEC_CU_PATH.read_bytes())
    return h.hexdigest()[:16]


def _candidate_ops_lib_paths(lib_path: str | Path | None = None, arch: str = "sm_120a") -> tuple[Path, ...]:
    cands: list[Path] = []
    if lib_path is not None:
        cands.append(Path(lib_path))
    for env_key in ("SM120_EINSUM_OPS_LIB", "SM120_DRAFT_KERNELS_LIB"):
        env_v = os.environ.get(env_key)
        if env_v:
            cands.append(Path(env_v))
    if _OPS_CU_PATH.is_file() and _GRAPH_EXEC_CU_PATH.is_file():
        h = _ops_source_sha256(arch)
        cands.append(Path.home() / ".cache" / "mesh" / "sm120" / f"libsm120_einsum_ops_{h}.so")
    cands.extend((
        _CSRC_DIR / "libsm120_einsum_ops.so",
        Path(__file__).resolve().parent / "libsm120_einsum_ops.so",
        Path("/usr/local/lib/libsm120_einsum_ops.so"),
    ))
    return tuple(cands)


def compile_sm120_ops_lib(
    output_path: str | Path | None = None,
    *,
    arch: str = "sm_120a",
    nvcc: str = "nvcc",
    force: bool = False,
) -> Path:
    """Compile ``csrc/sm120_einsum_ops.cu`` + ``csrc/sm120_graph_exec.cu`` into ``libsm120_einsum_ops.so``."""
    if not _OPS_CU_PATH.is_file():
        raise FileNotFoundError(f"Missing SM120 ops CUDA source: {_OPS_CU_PATH}")
    if not _GRAPH_EXEC_CU_PATH.is_file():
        raise FileNotFoundError(f"Missing SM120 whole-graph executor CUDA source: {_GRAPH_EXEC_CU_PATH}")
    h = _ops_source_sha256(arch)
    if output_path is not None:
        so_path = Path(output_path)
        so_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        cache_dir = Path.home() / ".cache" / "mesh" / "sm120"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libsm120_einsum_ops_{h}.so"
    if not force and so_path.is_file():
        return so_path
    nvcc_bin = _find_nvcc(nvcc)
    if nvcc_bin is None:
        raise RuntimeError("nvcc not found; SM120 ops backend requires CUDA toolkit")
    tmp_so = so_path.parent / f".tmp_{os.getpid()}_{h}.so"
    cmd = [
        nvcc_bin, _resolve_gencode_flag(arch), "-O3", "--use_fast_math",
        "--shared", "-Xcompiler", "-fPIC",
        str(_OPS_CU_PATH), str(_GRAPH_EXEC_CU_PATH), "-o", str(tmp_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(
            f"nvcc {arch} build failed for sm120_einsum_ops.cu + sm120_graph_exec.cu:\n{res.stderr}\n{res.stdout}"
        )
    os.replace(tmp_so, so_path)
    return so_path


def load_sm120_ops_lib(
    lib_path: str | Path | None = None,
    *,
    auto_compile: bool = True,
    force_rebuild: bool = False,
) -> ctypes.CDLL:
    """Locate (or JIT-compile once) and dlopen ``libsm120_einsum_ops.so``."""
    global _DEFAULT_OPS_LIB
    if lib_path is None and _DEFAULT_OPS_LIB is not None and not force_rebuild:
        return _DEFAULT_OPS_LIB
    with _LIB_LOCK:
        if not force_rebuild:
            for cand in _candidate_ops_lib_paths(lib_path):
                resolved = cand.resolve()
                if resolved in _OPS_LIB_CACHE:
                    lib = _OPS_LIB_CACHE[resolved]
                    if lib_path is None:
                        _DEFAULT_OPS_LIB = lib
                    return lib
                if resolved.is_file():
                    lib = _bind_ops_symbols(ctypes.CDLL(str(resolved)))
                    _OPS_LIB_CACHE[resolved] = lib
                    if lib_path is None:
                        _DEFAULT_OPS_LIB = lib
                    return lib
    if auto_compile and _OPS_CU_PATH.is_file() and _find_nvcc() is not None:
        built = compile_sm120_ops_lib(lib_path, force=force_rebuild).resolve()
        with _LIB_LOCK:
            lib = _bind_ops_symbols(ctypes.CDLL(str(built)))
            _OPS_LIB_CACHE[built] = lib
            if lib_path is None:
                _DEFAULT_OPS_LIB = lib
            return lib
    raise FileNotFoundError(
        "Missing compiled SM120 ops library libsm120_einsum_ops.so; "
        "build with `compile_sm120_ops_lib()` on an SM120 host."
    )


def is_sm120_ops_backend_available(device: Any = None) -> bool:
    """Return True iff CUDA is active and ``libsm120_einsum_ops.so`` is loadable."""
    if not torch.cuda.is_available():
        return False
    try:
        dev = torch.device(device) if device is not None else torch.device("cuda")
        if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] < 8:
            return False
        load_sm120_ops_lib(auto_compile=True)
        return True
    except Exception:
        return False


compile_sm120_draft_kernels_lib = compile_sm120_ops_lib
load_sm120_draft_kernels_lib = load_sm120_ops_lib
is_sm120_draft_backend_available = is_sm120_ops_backend_available


# ============================================================================
# Static Scratch Estimators & ScopedWorkspacePlan Manager (CUDA-Graph-Safe)
# ============================================================================


def estimate_draft_gqa_fwd_scratch_bytes(
    nb: int, h_kv: int, g: int, blk: int, k_ctx: int, d: int
) -> int:
    _ = (nb, h_kv, g, blk, k_ctx, d)
    return _ARENA_ALIGN_BYTES


def estimate_draft_gqa_bwd_scratch_bytes(
    nb: int, h_kv: int, g: int, blk: int, k_ctx: int, d: int
) -> int:
    """Exact mirror of ``sm120_draft_gather_gqa_bwd_scratch_bytes``."""
    _ = (g, k_ctx)
    if nb <= 0 or h_kv <= 0 or blk <= 0 or d <= 0:
        return _ARENA_ALIGN_BYTES
    return 2 * _align_up(int(nb) * int(h_kv) * int(blk) * int(d) * 4) + _ARENA_ALIGN_BYTES


def estimate_lm_head_topk_ce_scratch_bytes(n: int, d: int, v: int) -> int:
    """Exact mirror of ``sm120_lm_head_topk_ce_bwd_scratch_bytes``."""
    if n <= 0 or d <= 0 or v <= 0:
        return _ARENA_ALIGN_BYTES
    vc = 1024 if n > 1024 else (2048 if n > 512 else (4096 if n > 256 else 8192))
    if d > 0:
        vc = min(vc, max(64, ((64 * 1024 * 1024) // (2 * d) // 64) * 64))
    if vc > v:
        vc = ((v + 63) // 64) * 64
    vc = max(64, vc)
    nbn = (vc + 63) // 64
    return (
        _align_up(n * vc * 2)
        + _align_up(n * d * 4)
        + 2 * _align_up(n * nbn * 4)
        + _align_up(n * 3 * 4)
    )


def estimate_muon_ns_scratch_bytes(rows: int, cols: int) -> int:
    """Exact mirror of ``sm120_muon_ns_scratch_bytes`` (BF16 + FP8 staging)."""
    if rows <= 0 or cols <= 0:
        return _ARENA_ALIGN_BYTES
    m, n = min(int(rows), int(cols)), max(int(rows), int(cols))
    mp, np_ = ((m + 63) // 64) * 64, ((n + 63) // 64) * 64
    return (
        2 * _align_up(mp * np_ * 2)
        + 2 * _align_up(mp * mp * 2)
        + _align_up(mp * np_)
        + _align_up(mp * mp)
        + _ARENA_ALIGN_BYTES
    )


class SM120DraftWorkspaceManager:
    """Per-scope static ``ScopedWorkspacePlan`` scratch owner (CUDA-graph-safe)."""

    def __init__(self, scope_prefix: str = "sm120_einsum") -> None:
        self._scope_prefix = scope_prefix
        self._owner = ScopedWorkspaceOwner()
        self._lock = threading.Lock()
        self._high_water: dict[str, int] = {}
        self._plans: dict[tuple[str, str], ScopedWorkspacePlan] = {}
        self._fast_cache: dict[tuple[int, int, str], tuple[torch.Tensor, int, int]] = {}

    def plan_for(
        self, scope_tag: str, required_bytes: int, *, device: torch.device
    ) -> ScopedWorkspacePlan:
        stream_key = ScopedWorkspaceOwner.default_stream_key(device)
        scope_id = f"{self._scope_prefix}:{scope_tag}"
        aligned = max(_ARENA_ALIGN_BYTES, _align_up(int(required_bytes)))
        with self._lock:
            hw = max(self._high_water.get(scope_id, 0), aligned)
            self._high_water[scope_id] = hw
            key = (stream_key, scope_id)
            prev = self._plans.get(key)
            if prev is not None and prev.total_bytes >= hw:
                return prev
            plan = ScopedWorkspacePlan(
                scope_id=scope_id,
                stream_key=stream_key,
                capture_safe=True,
                total_bytes=hw,
                slots=(
                    WorkspaceSlotSpec(
                        slot_id=0, byte_offset=0, nbytes=hw,
                        align=_ARENA_ALIGN_BYTES, value_names=(scope_id,),
                        mem_scope=MemScope.TRANSIENT_ARENA,
                    ),
                ),
            )
            plan.validate()
            self._plans[key] = plan
            return plan

    def acquire_scratch(
        self, scope_tag: str, required_bytes: int, *, device: torch.device
    ) -> tuple[torch.Tensor, ScopedWorkspacePlan]:
        plan = self.plan_for(scope_tag, required_bytes, device=device)
        return self._owner.acquire_buffer(plan, device=device, stream_key=plan.stream_key), plan

    def acquire_scratch_fast(
        self, scope_tag: str, required_bytes: int, *, device: torch.device, stream_ptr: int
    ) -> tuple[int, int]:
        fkey = (0 if device.index is None else int(device.index), stream_ptr, scope_tag)
        hit = self._fast_cache.get(fkey)
        if hit is not None and hit[2] >= required_bytes:
            return hit[1], hit[2]
        buf, _ = self.acquire_scratch(scope_tag, required_bytes, device=device)
        ptr, nb = int(buf.data_ptr()), int(buf.numel())
        self._fast_cache[fkey] = (buf, ptr, nb)
        return ptr, nb

    def preallocate(
        self,
        *,
        device: torch.device,
        gqa_fwd_bytes: int = 0,
        gqa_bwd_bytes: int = 0,
        lm_head_bytes: int = 0,
        muon_ns_bytes: int = 0,
    ) -> dict[str, ScopedWorkspacePlan]:
        plans: dict[str, ScopedWorkspacePlan] = {}
        for tag, nbytes in (
            ("gqa_fwd", gqa_fwd_bytes),
            ("gqa_bwd", gqa_bwd_bytes),
            ("lm_head", lm_head_bytes),
            ("muon_ns", muon_ns_bytes),
        ):
            if nbytes > 0:
                _, plans[tag] = self.acquire_scratch(tag, nbytes, device=device)
        return plans

    def release_all(self) -> None:
        self._owner.release()
        with self._lock:
            self._plans.clear()
            self._high_water.clear()
            self._fast_cache.clear()


SM120WorkspaceManager = SM120DraftWorkspaceManager
_DEFAULT_WORKSPACE = SM120DraftWorkspaceManager("sm120_einsum_default")


def get_default_draft_workspace() -> SM120DraftWorkspaceManager:
    return _DEFAULT_WORKSPACE


# ============================================================================
# Quantization Helpers (8@8 FP8_E4M3, 8@8 INT8, 4@4 NVFP4 blk16 UE4M3)
# ============================================================================

_E2M1_VALS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def quantize_per_row_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    s = (xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0).squeeze(-1).contiguous()
    q = (xf / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return q, s


def quantize_per_channel_vt_fp8(v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    vt = v.float().transpose(-2, -1).contiguous()
    sv = (vt.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0).squeeze(-1).contiguous()
    vt_q = (vt / sv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return vt_q, sv


def quantize_per_row_i8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    s = (xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).squeeze(-1).contiguous()
    q = (xf / s.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).contiguous()
    return q, s


def quantize_nvfp4_blk16(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    d = orig_shape[-1]
    assert (d % 16) == 0
    xf = x.float().reshape(-1, d // 16, 16)
    sf_e4m3 = (xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf_val = sf_e4m3.float().clamp(min=1e-8)
    scaled = (xf / sf_val).clamp(-6.0, 6.0)
    sign = (scaled < 0).to(torch.uint8)
    lut = torch.tensor(_E2M1_VALS, device=x.device, dtype=torch.float32)
    idx = (scaled.abs().unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
    nib_flat = ((sign << 3) | idx).reshape(-1, d // 2, 2)
    packed = (nib_flat[..., 0] | (nib_flat[..., 1] << 4)).reshape(*orig_shape[:-1], d // 2).contiguous()
    sf_u8 = sf_e4m3.view(torch.uint8).squeeze(-1).reshape(*orig_shape[:-1], d // 16).contiguous()
    deq = (torch.where(sign.bool(), -lut[idx.long()], lut[idx.long()]) * sf_val).reshape(orig_shape)
    return packed, sf_u8, deq


# ============================================================================
# CONTRACT 1: EinsumContract & Polar-Express / Newton-Schulz Orthogonalization
# ============================================================================


def run_einsum_contract_sm120(
    ec: EinsumContract,
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    c: Optional[torch.Tensor] = None,
    sa: Optional[torch.Tensor] = None,
    sb: Optional[torch.Tensor] = None,
    a_hi: Optional[torch.Tensor] = None,
    b_hi: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute an ``EinsumContract`` on SM120 using strictly canonical library dtypes."""
    atom = validate_library_compute_atom(ec.compute_atom)
    if out is None:
        out = torch.empty(ec.out_shape, dtype=torch.bfloat16, device=a.device)
    stream = _current_cuda_stream_ptr(out.device)
    sym = 1 if (ec.sym_upper_mirror or ec.epilogue.sym_upper_mirror) else 0
    alpha = float(ec.scale_a) * float(ec.epilogue.scale)
    beta = float(ec.scale_b) if c is not None else 0.0
    if beta == 0.0 and ec.epilogue.accum_out and c is not None:
        beta = 1.0
    softcap = float(ec.epilogue.softcap)
    act_kind = _ACT_KIND_MAP.get(str(ec.epilogue.act).strip().lower(), 0)

    ad, bd = ec.a_domain, ec.b_domain
    flavor = ad.mma_flavor(bd) if (ad is not None and bd is not None) else ""
    if flavor in ("4@4_nvfp4", "mixed_strata"):
        assert sa is not None and sb is not None
        fa4 = load_sm120_einsum_lib()
        d_bf16 = int(a_hi.shape[-1]) if a_hi is not None else 0
        rc = fa4.sm120_launch_einsum_mixed_bf16_nvfp4(
            a_hi.data_ptr() if a_hi is not None else 0,
            b_hi.data_ptr() if b_hi is not None else 0,
            a.data_ptr(), b.data_ptr(), sa.data_ptr(), sb.data_ptr(), out.data_ptr(),
            int(ec.M), int(ec.N), d_bf16, int(a.shape[-1]) * 2, alpha, softcap, act_kind, stream,
        )
        _check_cuda_rc(rc, "sm120_launch_einsum_mixed_bf16_nvfp4")
        return out

    ops = load_sm120_ops_lib()
    lda = int(ec.stride_a_k if ec.trans_a else ec.stride_a_m)
    ldb = int(ec.stride_b_n if ec.trans_b else ec.stride_b_k)
    ldc = int(c.stride(-2)) if (c is not None and c.ndim >= 2) else int(ec.stride_o_m)
    ldo = int(ec.stride_o_m)

    if atom == TensorAtom.FP8_E4M3 or (a.dtype == torch.uint8 and sa is not None and sb is not None):
        rc = ops.sm120_einsum_gemm_fp8_e4m3(
            a.data_ptr(), b.data_ptr(),
            sa.data_ptr() if sa is not None else 0, sb.data_ptr() if sb is not None else 0,
            c.data_ptr() if c is not None else 0, out.data_ptr(),
            int(ec.M), int(ec.N), int(ec.K), lda, ldb, ldc, ldo, sym, alpha, beta, stream,
        )
        _check_cuda_rc(rc, "sm120_einsum_gemm_fp8_e4m3")
        return out

    a_b = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
    b_b = b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16)
    c_b = (c if c.dtype == torch.bfloat16 else c.to(torch.bfloat16)) if c is not None else None
    ba = int(ec.batch_strides_a[-1]) if ec.batch_strides_a else 0
    bb = int(ec.batch_strides_b[-1]) if ec.batch_strides_b else 0
    bo = int(ec.batch_strides_o[-1]) if ec.batch_strides_o else 0
    bc = int(c_b.stride(-3)) if (c_b is not None and c_b.ndim >= 3) else bo
    rc = ops.sm120_einsum_gemm_bf16(
        a_b.data_ptr(), b_b.data_ptr(), c_b.data_ptr() if c_b is not None else 0, out.data_ptr(),
        int(ec.total_batch), int(ec.M), int(ec.N), int(ec.K),
        lda, ldb, ldc, ldo, ba, bb, bc, bo,
        1 if ec.trans_a else 0, 1 if ec.trans_b else 0, sym, alpha, beta, softcap, act_kind, stream,
    )
    _check_cuda_rc(rc, "sm120_einsum_gemm_bf16")
    return out


POLAR_EXPRESS_COEFFS_3: tuple[tuple[float, float, float], ...] = (
    (7.49282252, -20.91639868, 15.03421161),
    (3.81528045, -3.12256096, 0.67222959),
    (2.69008443, -2.00605884, 0.45810482),
)
POLAR_EXPRESS_COEFFS_5: tuple[tuple[float, float, float], ...] = (
    (7.49282252, -20.91639868, 15.03421161),
    (4.11994231, -3.47715443, 0.75562985),
    (3.21602224, -2.42973236, 0.50975850),
    (2.19904298, -1.55580524, 0.39519118),
    (1.89016945, -1.27176970, 0.38158923),
)
MUON_QUINTIC_COEFFS_5: tuple[tuple[float, float, float], ...] = ((3.4445, -4.7750, 2.0315),) * 5


def _resolve_ns_coeffs_ctypes(
    steps: int, coeffs: Any = None, mode: str = "polar_express"
) -> tuple[Any, int]:
    if steps <= 0 or steps > 16:
        raise ValueError(f"steps must be in [1, 16], got {steps}")
    if coeffs is not None:
        flat = [float(v) for a, b, c in coeffs for v in (a, b, c)]
        if len(flat) != 3 * steps:
            raise ValueError(f"Expected {steps} (a, b, c) triples, got {len(flat) // 3}")
        arr = (ctypes.c_float * len(flat))(*flat)
        return arr, ctypes.addressof(arr)
    mode_l = str(mode).strip().lower()
    if mode_l in ("polar_express", "pe", "default"):
        if steps in (3, 5):
            return None, 0
        seq = ((3.4445, -4.7750, 2.0315),) * steps
    elif mode_l in ("muon", "muon_quintic", "quintic"):
        seq = ((3.4445, -4.7750, 2.0315),) * steps
    else:
        raise ValueError(f"Unsupported Newton-Schulz mode={mode!r}")
    flat = [float(v) for triple in seq for v in triple]
    arr = (ctypes.c_float * len(flat))(*flat)
    return arr, ctypes.addressof(arr)


def sm120_polar_express_bf16(
    g: torch.Tensor,
    *,
    steps: int = 3,
    coeffs: Any = None,
    mode: str = "polar_express",
    eps: float = 1e-7,
    use_fp8: bool = False,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> torch.Tensor:
    """Strictly library-dtype (BF16 or FP8_E4M3 PO2-gauge MMA) Polar-Express orthogonalization."""
    if g.ndim != 2 or not g.is_cuda:
        raise ValueError(f"Expected 2D CUDA tensor, got shape={tuple(g.shape)} device={g.device}")
    g_b = g if (g.dtype == torch.bfloat16 and g.is_contiguous()) else g.to(torch.bfloat16).contiguous()
    rows, cols = int(g_b.shape[0]), int(g_b.shape[1])
    out = torch.empty_like(g_b)
    if rows <= 0 or cols <= 0:
        return out
    ws, lib = workspace or _DEFAULT_WORKSPACE, load_sm120_ops_lib()
    st = _current_cuda_stream_ptr(g_b.device)
    sp, sb = ws.acquire_scratch_fast("muon_ns", int(lib.sm120_muon_ns_scratch_bytes(rows, cols)), device=g_b.device, stream_ptr=st)
    c_arr, c_ptr = _resolve_ns_coeffs_ctypes(int(steps), coeffs=coeffs, mode=mode)
    rc = lib.sm120_polar_express_bf16(
        g_b.data_ptr(), out.data_ptr(), sp, sb, rows, cols, int(steps), c_ptr, float(eps), 1 if use_fp8 else 0, st
    )
    _ = c_arr
    _check_cuda_rc(rc, "sm120_polar_express_bf16")
    return out


sm120_polar_express_ns = sm120_polar_express_bf16


def opt_muon_ns_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    momentum_buf: torch.Tensor,
    grad_norm_sq: torch.Tensor | None = None,
    *,
    lr: float = 0.02,
    momentum: float = 0.95,
    weight_decay: float = 0.01,
    steps: int = 3,
    rms_scale: float = 0.0,
    max_grad_norm: float = 0.0,
    eps: float = 1e-7,
    nesterov: bool = True,
    mode: str = "polar_express",
    coeffs: Any = None,
    zero_grad_after: bool = False,
    use_fp8: bool = False,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> None:
    """Canonical SM120 ``MG_OP_OPT_MUON_NS (125)`` 2D Muon / Polar Express step."""
    if param.ndim != 2 or grad.ndim != 2 or momentum_buf.ndim != 2:
        raise ValueError(f"opt_muon_ns_step expects 2D tensors, got {tuple(param.shape)}, {tuple(grad.shape)}, {tuple(momentum_buf.shape)}")
    if not (param.is_cuda and param.dtype == torch.bfloat16 and grad.dtype == torch.bfloat16 and momentum_buf.dtype == torch.bfloat16):
        raise ValueError("opt_muon_ns_step requires CUDA bfloat16 param, grad, and momentum_buf")
    if not (param.is_contiguous() and grad.is_contiguous() and momentum_buf.is_contiguous()):
        raise ValueError("opt_muon_ns_step requires contiguous param, grad, and momentum_buf")
    rows, cols = int(param.shape[0]), int(param.shape[1])
    if rows <= 0 or cols <= 0:
        return
    ws, lib = workspace or _DEFAULT_WORKSPACE, load_sm120_ops_lib()
    st = _current_cuda_stream_ptr(param.device)
    sp, sb = ws.acquire_scratch_fast("muon_ns", int(lib.sm120_muon_ns_scratch_bytes(rows, cols)), device=param.device, stream_ptr=st)
    gnsq_ptr = int(grad_norm_sq.data_ptr()) if (grad_norm_sq is not None and grad_norm_sq.numel() > 0) else 0
    eff_gn = float(max_grad_norm) if (gnsq_ptr != 0 and max_grad_norm > 0.0) else 0.0
    c_arr, c_ptr = _resolve_ns_coeffs_ctypes(int(steps), coeffs=coeffs, mode=mode)
    rc = lib.sm120_fused_muon_ns_step_bf16(
        param.data_ptr(), grad.data_ptr(), momentum_buf.data_ptr(), gnsq_ptr,
        sp, sb, rows, cols, int(steps), c_ptr, float(lr), float(momentum), float(weight_decay),
        float(rms_scale), eff_gn, float(eps), 1 if nesterov else 0, 1 if zero_grad_after else 0,
        1 if use_fp8 else 0, st,
    )
    _ = c_arr
    _check_cuda_rc(rc, "sm120_fused_muon_ns_step_bf16")


# ============================================================================
# CONTRACT 2: StreamingSoftmaxContract (Dense FA4 + Indexed Gather-GQA)
# ============================================================================


def _make_batch_ctypes(sc: StreamingSoftmaxContract):
    ndim = len(sc.batch_dims)
    b_dims = (ctypes.c_int * 4)(*list(sc.batch_dims) + [1] * (4 - ndim))
    b_sq = (ctypes.c_int64 * 4)(*list(sc.batch_strides_q) + [0] * (4 - ndim))
    b_sk = (ctypes.c_int64 * 4)(*list(sc.batch_strides_k) + [0] * (4 - ndim))
    b_sv = (ctypes.c_int64 * 4)(*list(sc.batch_strides_v) + [0] * (4 - ndim))
    b_so = (ctypes.c_int64 * 4)(*list(sc.batch_strides_o) + [0] * (4 - ndim))
    return ndim, b_dims, b_sq, b_sk, b_sv, b_so


def _prepare_far_bias(
    far_bias: torch.Tensor | None, nb: int, h_q: int, k_ctx: int, k_base: int
) -> tuple[torch.Tensor | None, int, int, int, int, int]:
    if far_bias is None or far_bias.numel() == 0:
        return None, _FAR_BIAS_NONE, int(k_base), 0, 0, 0
    fb = far_bias.float().contiguous()
    if fb.ndim == 3:
        if fb.shape != (nb, h_q, k_ctx):
            raise ValueError(f"3D far_bias expected shape {(nb, h_q, k_ctx)}, got {tuple(fb.shape)}")
        return fb, _FAR_BIAS_PER_HEAD_FULL, 0, k_ctx, int(fb.stride(0)), int(fb.stride(1))
    if fb.ndim == 2:
        if fb.shape[0] != nb:
            raise ValueError(f"2D far_bias expected batch dim {nb}, got {tuple(fb.shape)}")
        return fb, _FAR_BIAS_SHARED_TAIL, int(k_base), int(fb.shape[1]), int(fb.stride(0)), 0
    raise ValueError(f"Unsupported far_bias rank {fb.ndim}, expected 2 or 3")


def _launch_gather_gqa_fwd_strided(
    *,
    q: torch.Tensor, q_strides: tuple[int, int, int, int],
    k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_draft: torch.Tensor, kd_strides: tuple[int, int, int],
    v_draft: torch.Tensor, vd_strides: tuple[int, int, int],
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
    out: torch.Tensor, o_strides: tuple[int, int, int, int],
    lse: torch.Tensor, lse_strides: tuple[int, int, int, int],
    nb: int, h_kv: int, g: int, blk: int, d: int, k_base: int,
    scale: float, mask_mode: int, sub_block_size: int,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if d not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(f"SM120 draft gather-GQA supports head_dim in {sorted(_SUPPORTED_HEAD_DIMS)}, got {d}")
    if q.dtype != torch.bfloat16 or not q.is_cuda:
        raise ValueError(f"Expected CUDA bf16 q, got {q.dtype} on {q.device}")
    if k_pool.stride(-1) != 1 or v_pool.stride(-1) != 1:
        k_pool, v_pool = k_pool.contiguous(), v_pool.contiguous()
    k_pool = k_pool if k_pool.dtype == torch.bfloat16 else k_pool.to(torch.bfloat16)
    v_pool = v_pool if v_pool.dtype == torch.bfloat16 else v_pool.to(torch.bfloat16)
    k_draft = k_draft if k_draft.dtype == torch.bfloat16 else k_draft.to(torch.bfloat16)
    v_draft = v_draft if v_draft.dtype == torch.bfloat16 else v_draft.to(torch.bfloat16)
    if ctx_idx.dtype not in (torch.int32, torch.int64):
        ctx_idx = ctx_idx.to(torch.int64)
    ctx_idx = ctx_idx.contiguous()
    ctx_valid = (ctx_valid if ctx_valid.dtype == torch.uint8 else ctx_valid.to(torch.uint8)).contiguous()
    k_ctx = int(ctx_idx.shape[1])
    fb, fb_mode, eff_k_base, k_far, fb_sb, fb_sh = _prepare_far_bias(far_bias, nb, h_kv * g, k_ctx, k_base)

    lib, ws = load_sm120_ops_lib(), workspace or _DEFAULT_WORKSPACE
    st = _current_cuda_stream_ptr(q.device)
    sp, sb = ws.acquire_scratch_fast("gqa_fwd", estimate_draft_gqa_fwd_scratch_bytes(nb, h_kv, g, blk, k_ctx, d), device=q.device, stream_ptr=st)
    rc = lib.sm120_draft_gather_gqa_fwd_bf16(
        q.data_ptr(), k_pool.data_ptr(), v_pool.data_ptr(), k_draft.data_ptr(), v_draft.data_ptr(),
        ctx_idx.data_ptr(), ctx_valid.data_ptr(), fb.data_ptr() if fb is not None else 0,
        out.data_ptr(), lse.data_ptr(), sp, sb,
        *q_strides, int(k_pool.stride(0)), int(k_pool.stride(1)), int(v_pool.stride(0)), int(v_pool.stride(1)),
        *kd_strides, *vd_strides, *o_strides, *lse_strides, int(ctx_idx.stride(0)), fb_sb, fb_sh,
        float(scale), int(nb), int(h_kv), int(g), int(blk), int(d), int(k_ctx), int(eff_k_base),
        int(k_far), int(mask_mode), int(sub_block_size), int(fb_mode), 1 if ctx_idx.dtype == torch.int64 else 0, st,
    )
    _check_cuda_rc(rc, "sm120_draft_gather_gqa_fwd_bf16")
    return out, lse


def _launch_gather_gqa_bwd_strided(
    *,
    q: torch.Tensor, q_strides: tuple[int, int, int, int],
    out: torch.Tensor, o_strides: tuple[int, int, int, int],
    grad_out: torch.Tensor, do_strides: tuple[int, int, int, int],
    lse: torch.Tensor, lse_strides: tuple[int, int, int, int],
    k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_draft: torch.Tensor, kd_strides: tuple[int, int, int],
    v_draft: torch.Tensor, vd_strides: tuple[int, int, int],
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
    dq: torch.Tensor, dq_strides: tuple[int, int, int, int],
    dk_draft: torch.Tensor, dkd_strides: tuple[int, int, int],
    dv_draft: torch.Tensor, dvd_strides: tuple[int, int, int],
    nb: int, h_kv: int, g: int, blk: int, d: int, k_base: int,
    scale: float, mask_mode: int, sub_block_size: int,
    need_ctx_grad: bool = False,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if d not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(f"SM120 draft gather-GQA bwd supports head_dim in {sorted(_SUPPORTED_HEAD_DIMS)}, got {d}")
    if k_pool.stride(-1) != 1 or v_pool.stride(-1) != 1:
        k_pool, v_pool = k_pool.contiguous(), v_pool.contiguous()
    k_pool = k_pool if k_pool.dtype == torch.bfloat16 else k_pool.to(torch.bfloat16)
    v_pool = v_pool if v_pool.dtype == torch.bfloat16 else v_pool.to(torch.bfloat16)
    if ctx_idx.dtype not in (torch.int32, torch.int64):
        ctx_idx = ctx_idx.to(torch.int64)
    ctx_idx = ctx_idx.contiguous()
    ctx_valid = (ctx_valid if ctx_valid.dtype == torch.uint8 else ctx_valid.to(torch.uint8)).contiguous()
    k_ctx = int(ctx_idx.shape[1])
    fb, fb_mode, eff_k_base, k_far, fb_sb, fb_sh = _prepare_far_bias(far_bias, nb, h_kv * g, k_ctx, k_base)
    d_fb = torch.zeros_like(fb, dtype=torch.float32) if fb is not None else None
    d_ck = torch.zeros(k_pool.shape, dtype=torch.float32, device=q.device) if need_ctx_grad else None
    d_cv = torch.zeros(v_pool.shape, dtype=torch.float32, device=q.device) if need_ctx_grad else None

    lib, ws = load_sm120_ops_lib(), workspace or _DEFAULT_WORKSPACE
    st = _current_cuda_stream_ptr(q.device)
    need_b = int(lib.sm120_draft_gather_gqa_bwd_scratch_bytes(nb, h_kv, blk, d))
    sp, sb = ws.acquire_scratch_fast("gqa_bwd", need_b, device=q.device, stream_ptr=st)
    rc = lib.sm120_draft_gather_gqa_bwd_bf16(
        q.data_ptr(), out.data_ptr(), grad_out.data_ptr(), lse.data_ptr(),
        k_pool.data_ptr(), v_pool.data_ptr(), k_draft.data_ptr(), v_draft.data_ptr(),
        ctx_idx.data_ptr(), ctx_valid.data_ptr(), fb.data_ptr() if fb is not None else 0,
        dq.data_ptr(), dk_draft.data_ptr(), dv_draft.data_ptr(),
        d_fb.data_ptr() if d_fb is not None else 0,
        d_ck.data_ptr() if d_ck is not None else 0,
        d_cv.data_ptr() if d_cv is not None else 0,
        sp, sb,
        *q_strides, *o_strides, *do_strides, *dq_strides, *lse_strides,
        int(k_pool.stride(0)), int(k_pool.stride(1)), int(v_pool.stride(0)), int(v_pool.stride(1)),
        *kd_strides, *vd_strides, *dkd_strides, *dvd_strides,
        int(d_ck.stride(0)) if d_ck is not None else 0, int(d_ck.stride(1)) if d_ck is not None else 0,
        int(d_cv.stride(0)) if d_cv is not None else 0, int(d_cv.stride(1)) if d_cv is not None else 0,
        int(ctx_idx.stride(0)), fb_sb, fb_sh,
        float(scale), int(nb), int(h_kv), int(g), int(blk), int(d), int(k_ctx), int(eff_k_base),
        int(k_far), int(mask_mode), int(sub_block_size), int(fb_mode),
        1 if ctx_idx.dtype == torch.int64 else 0, 1 if need_ctx_grad else 0, st,
    )
    _check_cuda_rc(rc, "sm120_draft_gather_gqa_bwd_bf16")
    return dq, dk_draft, dv_draft, d_fb, d_ck, d_cv


def draft_gather_gqa_fwd(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None = None,
    *,
    k_base: int = 0, scale: float | None = None,
    mask_mode: int | str = DRAFT_MASK_PARALLEL, sub_block_size: int = 1,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical SM120 ``MG_OP_DRAFT_GATHER_GQA_FWD (115)`` forward pass."""
    q_c, kd_c, vd_c = q.contiguous(), k_draft.contiguous(), v_draft.contiguous()
    nb = int(ctx_idx.shape[0])
    total_tok, h_q, d = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
    h_kv = int(kd_c.shape[1])
    if total_tok % nb != 0 or h_q % h_kv != 0:
        raise ValueError(f"Invalid shapes: total_tok={total_tok}, nb={nb}, H_q={h_q}, H_kv={h_kv}")
    blk, g = total_tok // nb, h_q // h_kv
    q_st = (blk * h_q * d, g * d, d, h_q * d)
    kd_st = (blk * h_kv * d, d, h_kv * d)
    lse_st = (blk * h_q, g, 1, h_q)
    return _launch_gather_gqa_fwd_strided(
        q=q_c, q_strides=q_st, k_pool=k_pool, v_pool=v_pool,
        k_draft=kd_c, kd_strides=kd_st, v_draft=vd_c, vd_strides=kd_st,
        ctx_idx=ctx_idx, ctx_valid=ctx_valid, far_bias=far_bias,
        out=torch.empty_like(q_c), o_strides=q_st,
        lse=torch.empty((total_tok, h_q), dtype=torch.float32, device=q_c.device), lse_strides=lse_st,
        nb=nb, h_kv=h_kv, g=g, blk=blk, d=d, k_base=k_base,
        scale=(d**-0.5) if scale is None else float(scale),
        mask_mode=parse_draft_mask_mode(mask_mode), sub_block_size=int(sub_block_size),
        workspace=workspace,
    )


def draft_gather_gqa_bwd(
    q: torch.Tensor, out: torch.Tensor, grad_out: torch.Tensor, lse: torch.Tensor,
    k_pool: torch.Tensor, v_pool: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None = None,
    *,
    k_base: int = 0, scale: float | None = None,
    mask_mode: int | str = DRAFT_MASK_PARALLEL, sub_block_size: int = 1,
    need_ctx_grad: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Canonical SM120 ``MG_OP_DRAFT_GATHER_GQA_BWD (116/118)`` backward pass."""
    q_c, o_c = q.contiguous(), out.contiguous()
    do_c, lse_c = grad_out.to(q_c.dtype).contiguous(), lse.float().contiguous()
    kd_c, vd_c = k_draft.contiguous(), v_draft.contiguous()
    nb = int(ctx_idx.shape[0])
    total_tok, h_q, d = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
    h_kv = int(kd_c.shape[1])
    blk, g = total_tok // nb, h_q // h_kv
    q_st = (blk * h_q * d, g * d, d, h_q * d)
    kd_st = (blk * h_kv * d, d, h_kv * d)
    lse_st = (blk * h_q, g, 1, h_q)
    return _launch_gather_gqa_bwd_strided(
        q=q_c, q_strides=q_st, out=o_c, o_strides=q_st, grad_out=do_c, do_strides=q_st,
        lse=lse_c, lse_strides=lse_st, k_pool=k_pool, v_pool=v_pool,
        k_draft=kd_c, kd_strides=kd_st, v_draft=vd_c, vd_strides=kd_st,
        ctx_idx=ctx_idx, ctx_valid=ctx_valid, far_bias=far_bias,
        dq=torch.empty_like(q_c), dq_strides=q_st,
        dk_draft=torch.empty_like(kd_c), dkd_strides=kd_st,
        dv_draft=torch.empty_like(vd_c), dvd_strides=kd_st,
        nb=nb, h_kv=h_kv, g=g, blk=blk, d=d, k_base=k_base,
        scale=(d**-0.5) if scale is None else float(scale),
        mask_mode=parse_draft_mask_mode(mask_mode), sub_block_size=int(sub_block_size),
        need_ctx_grad=bool(need_ctx_grad), workspace=workspace,
    )


def kvshare_gather_gqa_sm120_fwd(
    qr: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None = None,
    k_base: int = 0, scale: float = 1.0,
    mask_mode: int | str = DRAFT_MASK_PARALLEL, sub_block_size: int = 1,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy ``kvshare_attn_ops`` layout ([nb, H_kv, G*B, D]) SM120 forward."""
    qr_c, kd_c, vd_c = qr.contiguous(), k_draft.contiguous(), v_draft.contiguous()
    nb, h_kv, m_q, d = (int(x) for x in qr_c.shape)
    blk = int(kd_c.shape[2])
    if m_q % blk != 0:
        raise ValueError(f"M_Q={m_q} not divisible by B_draft={blk}")
    g = m_q // blk
    q_st = (int(qr_c.stride(0)), int(qr_c.stride(1)), blk * d, d)
    kd_st = (int(kd_c.stride(0)), int(kd_c.stride(1)), int(kd_c.stride(2)))
    vd_st = (int(vd_c.stride(0)), int(vd_c.stride(1)), int(vd_c.stride(2)))
    lse_st = (h_kv * m_q, m_q, blk, 1)
    return _launch_gather_gqa_fwd_strided(
        q=qr_c, q_strides=q_st, k_pool=k_pool, v_pool=v_pool,
        k_draft=kd_c, kd_strides=kd_st, v_draft=vd_c, vd_strides=vd_st,
        ctx_idx=ctx_idx, ctx_valid=ctx_valid, far_bias=far_bias,
        out=torch.empty_like(qr_c), o_strides=q_st,
        lse=torch.empty((nb, h_kv, m_q), dtype=torch.float32, device=qr_c.device), lse_strides=lse_st,
        nb=nb, h_kv=h_kv, g=g, blk=blk, d=d, k_base=k_base, scale=float(scale),
        mask_mode=parse_draft_mask_mode(mask_mode), sub_block_size=int(sub_block_size),
        workspace=workspace,
    )


def kvshare_gather_gqa_sm120_bwd(
    qr: torch.Tensor, out: torch.Tensor, grad_out: torch.Tensor, lse: torch.Tensor,
    k_pool: torch.Tensor, v_pool: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None = None,
    k_base: int = 0, scale: float = 1.0,
    mask_mode: int | str = DRAFT_MASK_PARALLEL, sub_block_size: int = 1,
    need_ctx_grad: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Zero-copy ``kvshare_attn_ops`` layout ([nb, H_kv, G*B, D]) SM120 backward."""
    qr_c, o_c = qr.contiguous(), out.contiguous()
    do_c, lse_c = grad_out.to(qr_c.dtype).contiguous(), lse.float().contiguous()
    kd_c, vd_c = k_draft.contiguous(), v_draft.contiguous()
    nb, h_kv, m_q, d = (int(x) for x in qr_c.shape)
    blk = int(kd_c.shape[2])
    g = m_q // blk
    q_st = (int(qr_c.stride(0)), int(qr_c.stride(1)), blk * d, d)
    kd_st = (int(kd_c.stride(0)), int(kd_c.stride(1)), int(kd_c.stride(2)))
    vd_st = (int(vd_c.stride(0)), int(vd_c.stride(1)), int(vd_c.stride(2)))
    lse_st = (h_kv * m_q, m_q, blk, 1)
    return _launch_gather_gqa_bwd_strided(
        q=qr_c, q_strides=q_st, out=o_c, o_strides=q_st, grad_out=do_c, do_strides=q_st,
        lse=lse_c, lse_strides=lse_st, k_pool=k_pool, v_pool=v_pool,
        k_draft=kd_c, kd_strides=kd_st, v_draft=vd_c, vd_strides=vd_st,
        ctx_idx=ctx_idx, ctx_valid=ctx_valid, far_bias=far_bias,
        dq=torch.empty_like(qr_c), dq_strides=q_st,
        dk_draft=torch.empty_like(kd_c), dkd_strides=kd_st,
        dv_draft=torch.empty_like(vd_c), dvd_strides=vd_st,
        nb=nb, h_kv=h_kv, g=g, blk=blk, d=d, k_base=k_base, scale=float(scale),
        mask_mode=parse_draft_mask_mode(mask_mode), sub_block_size=int(sub_block_size),
        need_ctx_grad=bool(need_ctx_grad), workspace=workspace,
    )


sm120_gather_gqa_fwd = draft_gather_gqa_fwd
sm120_gather_gqa_bwd = draft_gather_gqa_bwd


def run_streaming_softmax_sm120(
    sc: StreamingSoftmaxContract,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    lse: Optional[torch.Tensor] = None,
    sq: Optional[torch.Tensor] = None,
    sk: Optional[torch.Tensor] = None,
    sv: Optional[torch.Tensor] = None,
    q_hi: Optional[torch.Tensor] = None,
    k_hi: Optional[torch.Tensor] = None,
    k_draft: Optional[torch.Tensor] = None,
    v_draft: Optional[torch.Tensor] = None,
    ctx_idx: Optional[torch.Tensor] = None,
    ctx_valid: Optional[torch.Tensor] = None,
    far_bias: Optional[torch.Tensor] = None,
    workspace: Optional[SM120DraftWorkspaceManager] = None,
) -> torch.Tensor:
    """Execute a ``StreamingSoftmaxContract`` on SM120 (dense FA4 OR indexed gather-GQA)."""
    if sc.index_gather is not None:
        ig = sc.index_gather
        assert k_draft is not None and v_draft is not None and ctx_idx is not None and ctx_valid is not None
        res_out, res_lse = draft_gather_gqa_fwd(
            q, k, v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias=far_bias,
            k_base=int(ig.k_base), scale=float(sc.scale), mask_mode=int(ig.topology_id),
            sub_block_size=int(ig.sub_block_size), workspace=workspace,
        )
        if out is not None and out.data_ptr() != res_out.data_ptr():
            out.copy_(res_out)
            res_out = out
        if lse is not None:
            lse.copy_(res_lse)
        return res_out

    assert out is not None
    lib = load_sm120_einsum_lib()
    sched = sc.schedule or select_streaming_softmax_schedule(sc, target="sm120_sass")
    stream = _current_cuda_stream_ptr(out.device)
    ndim, b_dims, b_sq, b_sk, b_sv, b_so = _make_batch_ctypes(sc)
    qd, kd, vd = sched.q_domain, sched.k_domain, sched.v_domain
    flavor = qd.mma_flavor(kd) if (qd is not None and kd is not None) else "16@16_bf16"

    if flavor == "16@16_bf16":
        rc = lib.sm120_launch_fa4_bf16(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
            lse.data_ptr() if lse is not None else 0,
            sc.Q_len, sc.KV_len, sc.D_k, sc.total_batch,
            ndim, b_dims, b_sq, b_sk, b_sv, b_so,
            sc.stride_q_m, sc.stride_k_l, sc.stride_v_l, sc.stride_o_m,
            float(sc.scale), float(sc.softcap), 1 if sc.causal else 0, int(sc.causal_diag), int(sc.window_size), stream,
        )
    elif flavor == "8@8_fp8":
        assert sq is not None and sk is not None
        if sv is not None and v.dtype == torch.uint8:
            rc = lib.sm120_launch_fa4_fp8_full(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), sq.data_ptr(), sk.data_ptr(), sv.data_ptr(), out.data_ptr(),
                sc.Q_len, sc.KV_len, sc.D_k, sc.total_batch, float(sc.scale), 1 if sc.causal else 0, int(sc.causal_diag), stream,
            )
        else:
            rc = lib.sm120_launch_fa4_fp8(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), sq.data_ptr(), sk.data_ptr(), out.data_ptr(),
                sc.Q_len, sc.KV_len, sc.D_k, sc.total_batch, ndim, b_dims, b_sq, b_sk, b_sv, b_so,
                sc.stride_q_m, sc.stride_k_l, sc.stride_v_l, sc.stride_o_m,
                float(sc.scale), 1 if sc.causal else 0, int(sc.causal_diag), stream,
            )
    elif flavor == "8@8_i8":
        assert sq is not None and sk is not None
        rc = lib.sm120_launch_fa4_i8(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), sq.data_ptr(), sk.data_ptr(), out.data_ptr(),
            sc.Q_len, sc.KV_len, sc.D_k, sc.total_batch, ndim, b_dims, b_sq, b_sk, b_sv, b_so,
            sc.stride_q_m, sc.stride_k_l, sc.stride_v_l, sc.stride_o_m,
            float(sc.scale), 1 if sc.causal else 0, int(sc.causal_diag), stream,
        )
    elif flavor in ("4@4_nvfp4", "mixed_strata"):
        assert sq is not None and sk is not None
        rc = lib.sm120_launch_fa4_mixed_bf16_nvfp4(
            q_hi.data_ptr() if q_hi is not None else 0, k_hi.data_ptr() if k_hi is not None else 0,
            q.data_ptr(), k.data_ptr(), sq.data_ptr(), sk.data_ptr(), v.data_ptr(), out.data_ptr(),
            sc.Q_len, sc.KV_len, q_hi.shape[-1] if q_hi is not None else 0, q.shape[-1] * 2,
            sc.D_v, sc.total_batch, float(sc.scale), 1 if sc.causal else 0, int(sc.causal_diag), stream,
        )
    else:
        raise NotImplementedError(f"Unsupported SM120 FA4 flavor: {flavor}")
    if rc != 0:
        raise RuntimeError(f"SM120 FA4 launch failed with CUDA error {rc} (flavor={flavor})")
    return out


# ============================================================================
# CONTRACT 3: ChunkedOnlineLSEContract (Zero-[N,V] HBM Streaming Top-K CE)
# ============================================================================


def lm_head_topk_ce_bwd(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    tids: torch.Tensor,
    tprobs: torch.Tensor,
    row_w: torch.Tensor,
    *,
    softcap: float = 30.0,
    return_lse: bool = False,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, ...]:
    """Zero-logits-HBM SM120 ``MG_OP_LM_HEAD_TOPK_CE_BWD (117)`` fused fwd+bwd."""
    orig_shape = hidden.shape
    d = int(orig_shape[-1])
    n, v, k = int(hidden.numel() // d), int(weight.shape[0]), int(tids.shape[-1])
    h_c = hidden.reshape(n, d)
    h_c = (h_c if h_c.dtype == torch.bfloat16 else h_c.to(torch.bfloat16)).contiguous()
    w_c = weight if (weight.dtype == torch.bfloat16 and weight.is_contiguous()) else weight.to(torch.bfloat16).contiguous()
    tids_c = (tids if tids.dtype in (torch.int32, torch.int64) else tids.to(torch.int32)).reshape(n, k).contiguous()
    tprobs_c = tprobs.reshape(n, k).float().contiguous()
    rw_c = row_w.reshape(n).float().contiguous()

    tok_ce = torch.empty((n,), dtype=torch.float32, device=h_c.device)
    d_hidden = torch.empty((n, d), dtype=torch.bfloat16, device=h_c.device)
    lse_out = torch.empty((n,), dtype=torch.float32, device=h_c.device) if return_lse else None

    lib, ws = load_sm120_ops_lib(), workspace or _DEFAULT_WORKSPACE
    st = _current_cuda_stream_ptr(h_c.device)
    sp, sb = ws.acquire_scratch_fast("lm_head", int(lib.sm120_lm_head_topk_ce_bwd_scratch_bytes(n, d, v)), device=h_c.device, stream_ptr=st)
    rc = lib.sm120_lm_head_topk_ce_bwd_bf16(
        h_c.data_ptr(), w_c.data_ptr(), tids_c.data_ptr(), tprobs_c.data_ptr(), rw_c.data_ptr(),
        tok_ce.data_ptr(), d_hidden.data_ptr(), lse_out.data_ptr() if lse_out is not None else 0,
        sp, sb, int(n), int(d), int(v), int(k), float(softcap), 1 if tids_c.dtype == torch.int64 else 0, st,
    )
    _check_cuda_rc(rc, "sm120_lm_head_topk_ce_bwd_bf16")
    if return_lse:
        assert lse_out is not None
        return tok_ce, d_hidden.view(orig_shape), lse_out
    return tok_ce, d_hidden.view(orig_shape)


sm120_lm_head_topk_ce_bwd = lm_head_topk_ce_bwd


def run_chunked_online_lse_sm120(
    lc: ChunkedOnlineLSEContract,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    tids: torch.Tensor,
    tprobs: torch.Tensor,
    row_w: torch.Tensor,
    *,
    workspace: Optional[SM120DraftWorkspaceManager] = None,
) -> tuple[torch.Tensor, ...]:
    validate_library_compute_atom(lc.compute_atom)
    return lm_head_topk_ce_bwd(
        hidden, weight, tids, tprobs, row_w,
        softcap=float(lc.softcap), return_lse=bool(lc.save_lse), workspace=workspace,
    )


# ============================================================================
# CONTRACT 4: StateUpdateContract (Fused AdamW, Muon-NS, Grad-Norm, Polyak EMA)
# ============================================================================


def opt_adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    grad_norm_sq: torch.Tensor | None = None,
    *,
    max_grad_norm: float = 1.0,
    lr: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    bc1_inv: float = 1.0,
    bc2_inv: float = 1.0,
    zero_grad_after: bool = False,
) -> None:
    """Single-launch SM120 fused decoupled AdamW step (``MG_OP_OPT_ADAMW = 119``)."""
    if not (param.is_cuda and param.dtype == torch.bfloat16 and param.is_contiguous() and grad.is_contiguous()):
        raise ValueError("opt_adamw_step requires contiguous CUDA bf16 param and grad")
    if exp_avg.dtype != exp_avg_sq.dtype or exp_avg.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"exp_avg/exp_avg_sq must both be float32 or bfloat16, got {exp_avg.dtype}/{exp_avg_sq.dtype}")
    total_numel = int(param.numel())
    if total_numel <= 0:
        return
    lib = load_sm120_ops_lib()
    gnsq_ptr = int(grad_norm_sq.data_ptr()) if (grad_norm_sq is not None and grad_norm_sq.numel() > 0) else 0
    eff_gn = float(max_grad_norm) if (gnsq_ptr != 0 and max_grad_norm > 0.0) else 0.0
    rc = lib.sm120_fused_adamw_flat_bf16(
        param.data_ptr(), grad.data_ptr(), exp_avg.data_ptr(), exp_avg_sq.data_ptr(), gnsq_ptr,
        eff_gn, float(lr), float(beta1), float(beta2), float(eps), float(weight_decay),
        float(bc1_inv), float(bc2_inv), 1 if exp_avg.dtype == torch.bfloat16 else 0,
        1 if zero_grad_after else 0, total_numel, _current_cuda_stream_ptr(param.device),
    )
    _check_cuda_rc(rc, "sm120_fused_adamw_flat_bf16")


sm120_fused_adamw = opt_adamw_step


def polyak_ema_multi_step(
    shadows: Sequence[torch.Tensor], sources: Sequence[torch.Tensor], *, decay: float = 0.999
) -> None:
    """Single-launch multi-tensor Polyak EMA shadow update on SM120."""
    if len(shadows) != len(sources):
        raise ValueError("shadows and sources must have equal length")
    if not shadows:
        return
    dev = shadows[0].device
    sh_ptrs, sr_ptrs, numels, b2t, boff, keep = [], [], [], [], [], []
    for idx, (sh, sr) in enumerate(zip(shadows, sources)):
        if not (sh.is_cuda and sh.dtype == torch.bfloat16 and sh.is_contiguous()):
            raise ValueError("polyak_ema_multi_step requires contiguous CUDA bf16 shadow tensors")
        if sr.dtype != torch.bfloat16 or not sr.is_contiguous():
            sr = sr.to(torch.bfloat16).contiguous()
            keep.append(sr)
        n = int(sh.numel())
        sh_ptrs.append(int(sh.data_ptr()))
        sr_ptrs.append(int(sr.data_ptr()))
        numels.append(n)
        for b in range((n + _ADAMW_BLOCK_ELEMS - 1) // _ADAMW_BLOCK_ELEMS):
            b2t.append(idx)
            boff.append(b * _ADAMW_BLOCK_ELEMS)
    if not b2t:
        return
    sh_d = torch.tensor(sh_ptrs, dtype=torch.int64, device=dev)
    sr_d = torch.tensor(sr_ptrs, dtype=torch.int64, device=dev)
    nm_d = torch.tensor(numels, dtype=torch.int64, device=dev)
    b2t_d = torch.tensor(b2t, dtype=torch.int32, device=dev)
    boff_d = torch.tensor(boff, dtype=torch.int64, device=dev)
    rc = load_sm120_ops_lib().sm120_polyak_ema_multi_bf16(
        sh_d.data_ptr(), sr_d.data_ptr(), nm_d.data_ptr(), b2t_d.data_ptr(), boff_d.data_ptr(),
        float(decay), len(shadows), len(b2t), _current_cuda_stream_ptr(dev),
    )
    _ = keep
    _check_cuda_rc(rc, "sm120_polyak_ema_multi_bf16")


def run_state_update_sm120(
    su: StateUpdateContract,
    *tensors: torch.Tensor,
    grad_norm_sq: Optional[torch.Tensor] = None,
    bc1_inv: float = 1.0,
    bc2_inv: float = 1.0,
    decay: float = 0.999,
    workspace: Optional[SM120DraftWorkspaceManager] = None,
) -> Optional[torch.Tensor]:
    validate_library_compute_atom(su.compute_atom)
    validate_library_compute_atom(su.moments_atom)
    if su.op_kind == "adamw":
        opt_adamw_step(
            *tensors[:4], grad_norm_sq, max_grad_norm=float(su.max_grad_norm), lr=float(su.lr),
            beta1=float(su.beta1), beta2=float(su.beta2), eps=float(su.eps),
            weight_decay=float(su.weight_decay), bc1_inv=float(bc1_inv), bc2_inv=float(bc2_inv),
            zero_grad_after=bool(su.zero_grad_after),
        )
        return None
    if su.op_kind in ("muon_ns", "muon_mom_prep"):
        opt_muon_ns_step(
            *tensors[:3], grad_norm_sq, lr=float(su.lr), momentum=float(su.momentum),
            weight_decay=float(su.weight_decay), steps=int(su.ns_steps), rms_scale=float(su.rms_scale),
            max_grad_norm=float(su.max_grad_norm), eps=float(su.eps), nesterov=bool(su.nesterov),
            zero_grad_after=bool(su.zero_grad_after), use_fp8=(su.compute_atom == TensorAtom.FP8_E4M3),
            workspace=workspace,
        )
        return None
    if su.op_kind == "grad_norm_clip":
        grad = tensors[0]
        out_sq = grad_norm_sq if grad_norm_sq is not None else torch.zeros((1,), dtype=torch.float32, device=grad.device)
        rc = load_sm120_ops_lib().sm120_grad_norm_sq_flat_bf16(
            grad.data_ptr(), out_sq.data_ptr(), int(grad.numel()), _current_cuda_stream_ptr(grad.device)
        )
        _check_cuda_rc(rc, "sm120_grad_norm_sq_flat_bf16")
        return out_sq
    if su.op_kind == "polyak_ema":
        half = len(tensors) // 2
        polyak_ema_multi_step(tensors[:half], tensors[half:], decay=float(decay))
        return None
    raise ValueError(f"Unsupported StateUpdateContract op_kind={su.op_kind!r}")


def _dedup_trainable_params(params: Any) -> list[torch.Tensor]:
    raw: list[torch.Tensor] = []
    for item in params:
        raw.extend(list(item["params"]) if isinstance(item, dict) else [item])
    seen: set[int] = set()
    out: list[torch.Tensor] = []
    for p in raw:
        if isinstance(p, torch.Tensor) and p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out


class SM120FusedAdamW:
    """Drop-in single-launch SM120 fused decoupled AdamW + on-device grad-norm clip."""

    def __init__(
        self,
        params: Any,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        moments_dtype: torch.dtype = torch.float32,
        pack_flat_buffers: bool = True,
        zero_grad_after: bool = False,
    ) -> None:
        if moments_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"moments_dtype must be float32 or bfloat16, got {moments_dtype}")
        unique_params = _dedup_trainable_params(params)
        if not unique_params:
            raise ValueError("SM120FusedAdamW got an empty parameter list")
        device = unique_params[0].device
        for p in unique_params:
            if not p.is_cuda or p.device != device:
                raise ValueError(f"All parameters must be on CUDA device {device}, got {p.device}")
            if p.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"SM120FusedAdamW supports bf16/fp32 params, got {p.dtype}")

        self.device = device
        self.moments_dtype = moments_dtype
        self.moments_bf16 = moments_dtype == torch.bfloat16
        self.pack_flat_buffers = bool(pack_flat_buffers)
        self.zero_grad_after = bool(zero_grad_after)
        self._step = 0
        self._params = unique_params
        self.param_groups: list[dict[str, Any]] = [{
            "params": unique_params, "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])), "eps": float(eps), "weight_decay": float(weight_decay),
        }]
        self._grad_norm_sq = torch.zeros((1,), dtype=torch.float32, device=device)
        self._lib = load_sm120_ops_lib()

        self._has_flat = False
        self._param_flat = self._grad_flat = self._m_flat = self._v_flat = None
        self._flat_grad_views: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        self._m_list: list[torch.Tensor] = []
        self._v_list: list[torch.Tensor] = []
        self._param_ptrs_dev = self._grad_ptrs_dev = self._m_ptrs_dev = self._v_ptrs_dev = None
        self._numel_dev = self._b2t_dev = self._boff_dev = self._is_fp32_dev = None
        self._num_blocks = 0
        self._last_grad_ptrs: tuple[int, ...] = ()

        if self.pack_flat_buffers and all(p.dtype == torch.bfloat16 for p in unique_params):
            self._init_flat_buffers()
        else:
            self._init_multi_buffers()

    def _init_flat_buffers(self) -> None:
        offsets, cur = [], 0
        for p in self._params:
            offsets.append(cur)
            cur += ((int(p.numel()) + 127) // 128) * 128
        param_flat = torch.zeros((cur,), dtype=torch.bfloat16, device=self.device)
        grad_flat = torch.zeros((cur,), dtype=torch.bfloat16, device=self.device)
        m_flat = torch.zeros((cur,), dtype=self.moments_dtype, device=self.device)
        v_flat = torch.zeros((cur,), dtype=self.moments_dtype, device=self.device)
        views, m_list, v_list = [], [], []
        with torch.no_grad():
            for p, off in zip(self._params, offsets):
                n = int(p.numel())
                pv = param_flat[off : off + n].view(p.shape)
                pv.copy_(p.data)
                p.data = pv
                gv = grad_flat[off : off + n].view(p.shape)
                p.grad = gv
                views.append((p, gv, int(gv.data_ptr())))
                m_list.append(m_flat[off : off + n].view(p.shape))
                v_list.append(v_flat[off : off + n].view(p.shape))
        self._has_flat = True
        self._param_flat, self._grad_flat, self._m_flat, self._v_flat = param_flat, grad_flat, m_flat, v_flat
        self._flat_grad_views, self._m_list, self._v_list = views, m_list, v_list

    def _init_multi_buffers(self) -> None:
        if not self._m_list:
            for p in self._params:
                dt = torch.float32 if p.dtype == torch.float32 else self.moments_dtype
                self._m_list.append(torch.zeros_like(p, dtype=dt))
                self._v_list.append(torch.zeros_like(p, dtype=dt))
        self._build_multi_tables()

    def _build_multi_tables(self) -> None:
        p_ptrs, m_ptrs, v_ptrs, numels, is_f32, b2t, boff = [], [], [], [], [], [], []
        for idx, (p, m, v) in enumerate(zip(self._params, self._m_list, self._v_list)):
            n = int(p.numel())
            p_ptrs.append(int(p.data_ptr()))
            m_ptrs.append(int(m.data_ptr()))
            v_ptrs.append(int(v.data_ptr()))
            numels.append(n)
            is_f32.append(1 if p.dtype == torch.float32 else 0)
            for b in range((n + _ADAMW_BLOCK_ELEMS - 1) // _ADAMW_BLOCK_ELEMS):
                b2t.append(idx)
                boff.append(b * _ADAMW_BLOCK_ELEMS)
        self._num_blocks = len(b2t)
        self._param_ptrs_dev = torch.tensor(p_ptrs, dtype=torch.int64, device=self.device)
        self._grad_ptrs_dev = torch.zeros((len(p_ptrs),), dtype=torch.int64, device=self.device)
        self._m_ptrs_dev = torch.tensor(m_ptrs, dtype=torch.int64, device=self.device)
        self._v_ptrs_dev = torch.tensor(v_ptrs, dtype=torch.int64, device=self.device)
        self._numel_dev = torch.tensor(numels, dtype=torch.int64, device=self.device)
        self._b2t_dev = torch.tensor(b2t, dtype=torch.int32, device=self.device)
        self._boff_dev = torch.tensor(boff, dtype=torch.int64, device=self.device)
        self._is_fp32_dev = torch.tensor(is_f32, dtype=torch.uint8, device=self.device)
        self._last_grad_ptrs = ()

    @property
    def grad_norm_sq(self) -> torch.Tensor:
        return self._grad_norm_sq

    def zero_grad(self, set_to_none: bool = False) -> None:
        if set_to_none:
            for p in self._params:
                p.grad = None
            return
        if self._has_flat and self._grad_flat is not None:
            self._grad_flat.zero_()
            for p, gv, ptr in self._flat_grad_views:
                if p.grad is None or int(p.grad.data_ptr()) != ptr:
                    p.grad = gv
            return
        for p in self._params:
            if p.grad is not None:
                p.grad.zero_()

    def _can_use_flat_fastpath(self) -> bool:
        return self._has_flat and all(
            p.grad is not None and int(p.grad.data_ptr()) == ptr
            for p, _gv, ptr in self._flat_grad_views
        )

    def step(self, *, max_grad_norm: float | None = 1.0) -> None:
        self._step += 1
        grp = self.param_groups[0]
        lr, (b1, b2) = float(grp["lr"]), (float(grp["betas"][0]), float(grp["betas"][1]))
        eps, wd = float(grp["eps"]), float(grp["weight_decay"])
        bc1, bc2 = 1.0 / (1.0 - (b1**self._step)), 1.0 / (1.0 - (b2**self._step))
        do_clip = max_grad_norm is not None and float(max_grad_norm) > 0.0
        eff_gn = float(max_grad_norm) if do_clip else 0.0
        st = _current_cuda_stream_ptr(self.device)

        if self._can_use_flat_fastpath():
            assert self._param_flat is not None and self._grad_flat is not None
            assert self._m_flat is not None and self._v_flat is not None
            tot = int(self._param_flat.numel())
            if do_clip:
                _check_cuda_rc(
                    self._lib.sm120_grad_norm_sq_flat_bf16(self._grad_flat.data_ptr(), self._grad_norm_sq.data_ptr(), tot, st),
                    "sm120_grad_norm_sq_flat_bf16",
                )
            _check_cuda_rc(
                self._lib.sm120_fused_adamw_flat_bf16(
                    self._param_flat.data_ptr(), self._grad_flat.data_ptr(), self._m_flat.data_ptr(), self._v_flat.data_ptr(),
                    self._grad_norm_sq.data_ptr() if do_clip else 0, eff_gn, lr, b1, b2, eps, wd, bc1, bc2,
                    1 if self.moments_bf16 else 0, 1 if self.zero_grad_after else 0, tot, st,
                ),
                "sm120_fused_adamw_flat_bf16",
            )
            return

        if self._param_ptrs_dev is None:
            self._build_multi_tables()
        assert self._param_ptrs_dev is not None and self._grad_ptrs_dev is not None
        assert self._m_ptrs_dev is not None and self._v_ptrs_dev is not None
        assert self._numel_dev is not None and self._b2t_dev is not None
        assert self._boff_dev is not None and self._is_fp32_dev is not None

        g_ptrs, keep, any_g = [], [], False
        for p in self._params:
            g = p.grad
            if g is None:
                g_ptrs.append(0)
            else:
                any_g = True
                if g.dtype != p.dtype or not g.is_contiguous():
                    g = g.to(p.dtype).contiguous()
                    keep.append(g)
                g_ptrs.append(int(g.data_ptr()))
        if not any_g:
            return
        gtup = tuple(g_ptrs)
        if gtup != self._last_grad_ptrs:
            self._grad_ptrs_dev.copy_(torch.tensor(g_ptrs, dtype=torch.int64), non_blocking=True)
            self._last_grad_ptrs = gtup
        nt = len(self._params)
        if do_clip:
            _check_cuda_rc(
                self._lib.sm120_grad_norm_sq_multi_bf16(
                    self._grad_ptrs_dev.data_ptr(), self._numel_dev.data_ptr(), self._b2t_dev.data_ptr(),
                    self._boff_dev.data_ptr(), self._is_fp32_dev.data_ptr(), self._grad_norm_sq.data_ptr(),
                    nt, self._num_blocks, st,
                ),
                "sm120_grad_norm_sq_multi_bf16",
            )
        _check_cuda_rc(
            self._lib.sm120_fused_adamw_multi_bf16(
                self._param_ptrs_dev.data_ptr(), self._grad_ptrs_dev.data_ptr(), self._m_ptrs_dev.data_ptr(),
                self._v_ptrs_dev.data_ptr(), self._numel_dev.data_ptr(), self._b2t_dev.data_ptr(),
                self._boff_dev.data_ptr(), self._is_fp32_dev.data_ptr(),
                self._grad_norm_sq.data_ptr() if do_clip else 0, eff_gn, lr, b1, b2, eps, wd, bc1, bc2,
                1 if self.moments_bf16 else 0, 1 if self.zero_grad_after else 0, nt, self._num_blocks, st,
            ),
            "sm120_fused_adamw_multi_bf16",
        )
        _ = keep


class SM120FusedMuonNS:
    """Drop-in hybrid SM120 Muon (strictly library BF16/FP8_E4M3 Polar-Express) + Fused AdamW."""

    def __init__(
        self,
        params: Any,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        *,
        steps: int = 3,
        mode: str = "polar_express",
        coeffs: Any = None,
        nesterov: bool = True,
        rms_scale: float = 0.0,
        eps: float = 1e-7,
        min_2d_dim: int = 64,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.01,
        adamw_moments_dtype: torch.dtype = torch.bfloat16,
        zero_grad_after: bool = False,
        use_fp8: bool = False,
        workspace: SM120DraftWorkspaceManager | None = None,
    ) -> None:
        unique_params = _dedup_trainable_params(params)
        if not unique_params:
            raise ValueError("SM120FusedMuonNS got an empty parameter list")
        device = unique_params[0].device
        for p in unique_params:
            if not p.is_cuda or p.device != device:
                raise ValueError(f"All parameters must be on CUDA device {device}, got {p.device}")

        self.device = device
        self.lr, self.adamw_lr = float(lr), float(adamw_lr)
        self.momentum, self.weight_decay = float(momentum), float(weight_decay)
        self.steps, self.mode = int(steps), str(mode)
        self.nesterov, self.rms_scale, self.eps = bool(nesterov), float(rms_scale), float(eps)
        self.zero_grad_after, self.use_fp8 = bool(zero_grad_after), bool(use_fp8)
        self._step = 0
        self._lib = load_sm120_ops_lib()
        self._workspace = workspace or SM120DraftWorkspaceManager("sm120_muon_ns")
        self._coeffs_arr, self._coeffs_ptr = _resolve_ns_coeffs_ctypes(self.steps, coeffs=coeffs, mode=self.mode)

        self.muon_params: list[torch.Tensor] = []
        self.adamw_params: list[torch.Tensor] = []
        for p in unique_params:
            if p.ndim == 2 and min(int(p.shape[0]), int(p.shape[1])) >= int(min_2d_dim) and p.dtype == torch.bfloat16:
                if not p.is_contiguous():
                    p.data = p.data.contiguous()
                self.muon_params.append(p)
            else:
                self.adamw_params.append(p)

        self._muon_bufs = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.muon_params]
        self._muon_max_scratch_bytes = max(
            (int(self._lib.sm120_muon_ns_scratch_bytes(int(p.shape[0]), int(p.shape[1]))) for p in self.muon_params),
            default=0,
        )
        nm = len(self.muon_params)
        self._p_host = (ctypes.c_uint64 * nm)(*(int(p.data_ptr()) for p in self.muon_params))
        self._g_host = (ctypes.c_uint64 * nm)(*([0] * nm))
        self._b_host = (ctypes.c_uint64 * nm)(*(int(b.data_ptr()) for b in self._muon_bufs))
        self._rows_host = (ctypes.c_int32 * nm)(*(int(p.shape[0]) for p in self.muon_params))
        self._cols_host = (ctypes.c_int32 * nm)(*(int(p.shape[1]) for p in self.muon_params))

        if self._muon_max_scratch_bytes > 0:
            self._workspace.acquire_scratch("muon_ns", self._muon_max_scratch_bytes, device=self.device)
        self._adamw: SM120FusedAdamW | None = (
            SM120FusedAdamW(
                self.adamw_params, lr=self.adamw_lr, betas=adamw_betas, eps=adamw_eps,
                weight_decay=adamw_weight_decay, moments_dtype=adamw_moments_dtype,
                pack_flat_buffers=True, zero_grad_after=self.zero_grad_after,
            )
            if self.adamw_params
            else None
        )
        self.param_groups: list[dict[str, Any]] = [
            {"name": "muon_2d", "params": self.muon_params, "lr": self.lr, "momentum": self.momentum, "weight_decay": self.weight_decay, "steps": self.steps},
            {"name": "adamw_aux", "params": self.adamw_params, "lr": self.adamw_lr, "betas": (float(adamw_betas[0]), float(adamw_betas[1])), "eps": float(adamw_eps), "weight_decay": float(adamw_weight_decay)},
        ]

    @property
    def muon_scratch_bytes(self) -> int:
        return self._muon_max_scratch_bytes

    def preallocate_workspace(self) -> ScopedWorkspacePlan | None:
        if self._muon_max_scratch_bytes <= 0:
            return None
        return self._workspace.acquire_scratch("muon_ns", self._muon_max_scratch_bytes, device=self.device)[1]

    def zero_grad(self, set_to_none: bool = False) -> None:
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        if self._adamw is not None:
            self._adamw.zero_grad(set_to_none=set_to_none)

    def step(self, *, lr_scale: float = 1.0, max_grad_norm: float | None = 1.0) -> None:
        self._step += 1
        eff_lr = float(self.param_groups[0]["lr"]) * float(lr_scale)
        eff_mom, eff_wd = float(self.param_groups[0]["momentum"]), float(self.param_groups[0]["weight_decay"])
        st = _current_cuda_stream_ptr(self.device)

        if self.muon_params and self._muon_max_scratch_bytes > 0:
            sp, sb = self._workspace.acquire_scratch_fast("muon_ns", self._muon_max_scratch_bytes, device=self.device, stream_ptr=st)
            keep, any_g = [], False
            for idx, p in enumerate(self.muon_params):
                self._p_host[idx] = int(p.data_ptr())
                g = p.grad
                if g is None:
                    self._g_host[idx] = 0
                else:
                    any_g = True
                    if g.dtype != torch.bfloat16 or not g.is_contiguous():
                        g = g.to(torch.bfloat16).contiguous()
                        keep.append(g)
                    self._g_host[idx] = int(g.data_ptr())
            if any_g:
                rc = self._lib.sm120_fused_muon_ns_batched_bf16(
                    ctypes.addressof(self._p_host), ctypes.addressof(self._g_host), ctypes.addressof(self._b_host),
                    ctypes.addressof(self._rows_host), ctypes.addressof(self._cols_host), len(self.muon_params),
                    0, sp, sb, self.steps, self._coeffs_ptr, eff_lr, eff_mom, eff_wd,
                    self.rms_scale, 0.0, self.eps, 1 if self.nesterov else 0,
                    1 if self.zero_grad_after else 0, 1 if self.use_fp8 else 0, st,
                )
                _check_cuda_rc(rc, "sm120_fused_muon_ns_batched_bf16")
            _ = keep

        if self._adamw is not None:
            self._adamw.param_groups[0]["lr"] = float(self.param_groups[1]["lr"]) * float(lr_scale)
            self._adamw.param_groups[0]["weight_decay"] = float(self.param_groups[1]["weight_decay"])
            self._adamw.step(max_grad_norm=max_grad_norm)

    def release_workspace(self) -> None:
        self._workspace.release_all()


SM120PolarMuonOptimizer = SM120FusedMuonNS


# ============================================================================
# Autograd Wrappers
# ============================================================================


class DraftGatherGQAAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
        far_bias: torch.Tensor | None, k_pool: torch.Tensor, v_pool: torch.Tensor,
        ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
        k_base: int, scale: float, mask_mode: int, sub_block_size: int,
    ) -> torch.Tensor:
        out, lse = draft_gather_gqa_fwd(
            q, k_pool, v_pool, k_draft, v_draft, ctx_idx, ctx_valid,
            far_bias=far_bias, k_base=k_base, scale=scale, mask_mode=mask_mode, sub_block_size=sub_block_size,
        )
        ctx.k_base, ctx.scale, ctx.mask_mode, ctx.sub_block_size = int(k_base), float(scale), int(mask_mode), int(sub_block_size)
        ctx.has_far_bias = far_bias is not None and far_bias.numel() > 0
        fb_save = far_bias.float().contiguous() if (ctx.has_far_bias and far_bias is not None) else torch.empty((0,), dtype=torch.float32, device=q.device)
        ctx.save_for_backward(q, out, lse, k_pool, v_pool, k_draft, v_draft, ctx_idx, ctx_valid, fb_save)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        q, out, lse, k_pool, v_pool, k_draft, v_draft, ctx_idx, ctx_valid, fb_save = ctx.saved_tensors
        need_ctx = bool(ctx.needs_input_grad[4] or ctx.needs_input_grad[5])
        dq, dkd, dvd, dfb, dck, dcv = draft_gather_gqa_bwd(
            q, out, grad_out, lse, k_pool, v_pool, k_draft, v_draft, ctx_idx, ctx_valid,
            far_bias=fb_save if ctx.has_far_bias else None, k_base=ctx.k_base, scale=ctx.scale,
            mask_mode=ctx.mask_mode, sub_block_size=ctx.sub_block_size, need_ctx_grad=need_ctx,
        )
        return (
            dq, dkd, dvd, dfb if ctx.has_far_bias else None,
            dck.to(k_pool.dtype) if (dck is not None and ctx.needs_input_grad[4]) else None,
            dcv.to(v_pool.dtype) if (dcv is not None and ctx.needs_input_grad[5]) else None,
            None, None, None, None, None, None,
        )


def draft_gather_gqa(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None = None,
    *, k_base: int = 0, scale: float | None = None,
    mask_mode: int | str = DRAFT_MASK_PARALLEL, sub_block_size: int = 1,
) -> torch.Tensor:
    d = int(q.shape[-1])
    return DraftGatherGQAAutograd.apply(
        q, k_draft, v_draft, far_bias, k_pool, v_pool, ctx_idx, ctx_valid,
        int(k_base), (d**-0.5) if scale is None else float(scale), parse_draft_mask_mode(mask_mode), int(sub_block_size),
    )


class LMHeadTopKCEAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, hidden: torch.Tensor, weight: torch.Tensor, tids: torch.Tensor,
        tprobs: torch.Tensor, row_w: torch.Tensor, softcap: float,
    ) -> torch.Tensor:
        tok_ce, d_hidden = lm_head_topk_ce_bwd(hidden, weight, tids, tprobs, row_w, softcap=float(softcap))
        ctx.save_for_backward(d_hidden)
        return tok_ce.sum()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        (d_hidden,) = ctx.saved_tensors
        return d_hidden * grad_output.to(d_hidden.dtype), None, None, None, None, None


def lm_head_topk_ce(
    hidden: torch.Tensor, weight: torch.Tensor, tids: torch.Tensor,
    tprobs: torch.Tensor, row_w: torch.Tensor, *, softcap: float = 30.0,
) -> torch.Tensor:
    return LMHeadTopKCEAutograd.apply(hidden, weight, tids, tprobs, row_w, float(softcap))


# ============================================================================
# Custom Op Registrations: torch.ops.vllm_sasser.* & guarded torch.ops.mesh.*
# ============================================================================


@torch.library.custom_op("vllm_sasser::draft_gather_gqa_fwd", mutates_args=())
def _vllm_sasser_draft_gather_gqa_fwd(
    q: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor,
    k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
    scale: float, block_size: int, mask_mode: int, sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ = block_size
    return draft_gather_gqa_fwd(
        q, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid,
        far_bias=far_bias, k_base=0, scale=scale, mask_mode=mask_mode, sub_block_size=sub_block_size,
    )


@_vllm_sasser_draft_gather_gqa_fwd.register_fake
def _(
    q: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor,
    k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
    scale: float, block_size: int, mask_mode: int, sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)


@torch.library.custom_op("vllm_sasser::draft_gather_gqa_bwd", mutates_args=())
def _vllm_sasser_draft_gather_gqa_bwd(
    d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
    ctx_k: torch.Tensor, ctx_v: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
    scale: float, block_size: int, mask_mode: int, sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = block_size
    dq, dkd, dvd, dfb, _, _ = draft_gather_gqa_bwd(
        q, out, d_out, lse, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid,
        far_bias=far_bias, k_base=0, scale=scale, mask_mode=mask_mode, sub_block_size=sub_block_size, need_ctx_grad=False,
    )
    return dq, dkd, dvd, dfb if dfb is not None else torch.empty((1,), dtype=q.dtype, device=q.device)


@_vllm_sasser_draft_gather_gqa_bwd.register_fake
def _(
    d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
    ctx_k: torch.Tensor, ctx_v: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
    scale: float, block_size: int, mask_mode: int, sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d_fb = torch.empty_like(far_bias) if far_bias is not None else torch.empty((1,), dtype=q.dtype, device=q.device)
    return torch.empty_like(q), torch.empty_like(k_draft), torch.empty_like(v_draft), d_fb


@torch.library.custom_op("vllm_sasser::draft_gather_gqa_bwd_ctx", mutates_args=())
def _vllm_sasser_draft_gather_gqa_bwd_ctx(
    d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
    ctx_k: torch.Tensor, ctx_v: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None, scale: float, block_size: int, mask_mode: int, sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ = block_size
    dummy_kv = torch.zeros((int(q.shape[0]), int(ctx_k.shape[1]), int(q.shape[2])), dtype=q.dtype, device=q.device)
    _, _, _, _, dck, dcv = draft_gather_gqa_bwd(
        q, out, d_out, lse, ctx_k, ctx_v, dummy_kv, dummy_kv, ctx_idx, ctx_valid,
        far_bias=far_bias, k_base=0, scale=scale, mask_mode=mask_mode, sub_block_size=sub_block_size, need_ctx_grad=True,
    )
    assert dck is not None and dcv is not None
    return dck.to(ctx_k.dtype), dcv.to(ctx_v.dtype)


@_vllm_sasser_draft_gather_gqa_bwd_ctx.register_fake
def _(
    d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
    ctx_k: torch.Tensor, ctx_v: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None, scale: float, block_size: int, mask_mode: int, sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(ctx_k), torch.empty_like(ctx_v)


@torch.library.custom_op("vllm_sasser::lm_head_topk_ce_bwd", mutates_args=())
def _vllm_sasser_lm_head_topk_ce_bwd(
    hidden: torch.Tensor, weight: torch.Tensor, topk_ids: torch.Tensor,
    topk_probs: torch.Tensor, row_weights: torch.Tensor, softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    tok_ce, d_h = lm_head_topk_ce_bwd(hidden, weight, topk_ids, topk_probs, row_weights, softcap=float(softcap))
    return tok_ce, d_h


@_vllm_sasser_lm_head_topk_ce_bwd.register_fake
def _(
    hidden: torch.Tensor, weight: torch.Tensor, topk_ids: torch.Tensor,
    topk_probs: torch.Tensor, row_weights: torch.Tensor, softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = hidden.numel() // hidden.shape[-1]
    return torch.empty((n,), dtype=torch.float32, device=hidden.device), torch.empty_like(hidden)


@torch.library.custom_op("vllm_sasser::opt_adamw_step", mutates_args=("param", "exp_avg", "exp_avg_sq"))
def _vllm_sasser_opt_adamw_step(
    param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor, exp_avg_sq: torch.Tensor,
    grad_norm_sq: torch.Tensor | None, max_grad_norm: float, lr: float,
    beta1: float, beta2: float, eps: float, weight_decay: float, bc1_inv: float, bc2_inv: float,
) -> None:
    opt_adamw_step(
        param, grad, exp_avg, exp_avg_sq, grad_norm_sq, max_grad_norm=float(max_grad_norm),
        lr=float(lr), beta1=float(beta1), beta2=float(beta2), eps=float(eps),
        weight_decay=float(weight_decay), bc1_inv=float(bc1_inv), bc2_inv=float(bc2_inv),
    )


@_vllm_sasser_opt_adamw_step.register_fake
def _(
    param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor, exp_avg_sq: torch.Tensor,
    grad_norm_sq: torch.Tensor | None, max_grad_norm: float, lr: float,
    beta1: float, beta2: float, eps: float, weight_decay: float, bc1_inv: float, bc2_inv: float,
) -> None:
    return None


@torch.library.custom_op("vllm_sasser::opt_muon_ns_step", mutates_args=("param", "momentum_buf"))
def _vllm_sasser_opt_muon_ns_step(
    param: torch.Tensor, grad: torch.Tensor, momentum_buf: torch.Tensor,
    grad_norm_sq: torch.Tensor | None, lr: float, momentum: float, weight_decay: float,
    steps: int, rms_scale: float, max_grad_norm: float, eps: float,
    nesterov: bool, use_polar_express: bool,
) -> None:
    opt_muon_ns_step(
        param, grad, momentum_buf, grad_norm_sq, lr=float(lr), momentum=float(momentum),
        weight_decay=float(weight_decay), steps=int(steps), rms_scale=float(rms_scale),
        max_grad_norm=float(max_grad_norm), eps=float(eps), nesterov=bool(nesterov),
        mode="polar_express" if use_polar_express else "muon_quintic",
    )


@_vllm_sasser_opt_muon_ns_step.register_fake
def _(
    param: torch.Tensor, grad: torch.Tensor, momentum_buf: torch.Tensor,
    grad_norm_sq: torch.Tensor | None, lr: float, momentum: float, weight_decay: float,
    steps: int, rms_scale: float, max_grad_norm: float, eps: float,
    nesterov: bool, use_polar_express: bool,
) -> None:
    return None


def _register_mesh_draft_ops_if_absent() -> None:
    """Register ``torch.ops.mesh.*`` draft/opt ops iff not already registered by ``fx_metal``."""
    has_mesh = hasattr(torch.ops, "mesh")
    if not (has_mesh and hasattr(torch.ops.mesh, "draft_gather_gqa_fwd")):
        @torch.library.custom_op("mesh::draft_gather_gqa_fwd", mutates_args=())
        def _m_fwd(
            q: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor,
            k_draft: torch.Tensor, v_draft: torch.Tensor,
            ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
            scale: float, block_size: int, mask_mode: int, sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _vllm_sasser_draft_gather_gqa_fwd(
                q, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size
            )

        @_m_fwd.register_fake
        def _(
            q: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor,
            k_draft: torch.Tensor, v_draft: torch.Tensor,
            ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
            scale: float, block_size: int, mask_mode: int, sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(q), torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)

    if not (has_mesh and hasattr(torch.ops.mesh, "draft_gather_gqa_bwd")):
        @torch.library.custom_op("mesh::draft_gather_gqa_bwd", mutates_args=())
        def _m_bwd(
            d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
            ctx_k: torch.Tensor, ctx_v: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
            ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
            scale: float, block_size: int, mask_mode: int, sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _vllm_sasser_draft_gather_gqa_bwd(
                d_out, q, out, lse, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size
            )

        @_m_bwd.register_fake
        def _(
            d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
            ctx_k: torch.Tensor, ctx_v: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
            ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
            scale: float, block_size: int, mask_mode: int, sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            d_fb = torch.empty_like(far_bias) if far_bias is not None else torch.empty((1,), dtype=q.dtype, device=q.device)
            return torch.empty_like(q), torch.empty_like(k_draft), torch.empty_like(v_draft), d_fb

    if not (has_mesh and hasattr(torch.ops.mesh, "draft_gather_gqa_bwd_ctx")):
        @torch.library.custom_op("mesh::draft_gather_gqa_bwd_ctx", mutates_args=())
        def _m_bwd_ctx(
            d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
            ctx_k: torch.Tensor, ctx_v: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
            far_bias: torch.Tensor | None, scale: float, block_size: int, mask_mode: int, sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _vllm_sasser_draft_gather_gqa_bwd_ctx(
                d_out, q, out, lse, ctx_k, ctx_v, ctx_idx, ctx_valid, far_bias, scale, block_size, mask_mode, sub_block_size
            )

        @_m_bwd_ctx.register_fake
        def _(
            d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
            ctx_k: torch.Tensor, ctx_v: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
            far_bias: torch.Tensor | None, scale: float, block_size: int, mask_mode: int, sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(ctx_k), torch.empty_like(ctx_v)

    if not (has_mesh and hasattr(torch.ops.mesh, "lm_head_topk_ce_bwd")):
        @torch.library.custom_op("mesh::lm_head_topk_ce_bwd", mutates_args=())
        def _m_ce(
            hidden: torch.Tensor, weight: torch.Tensor, topk_ids: torch.Tensor,
            topk_probs: torch.Tensor, row_weights: torch.Tensor, softcap: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _vllm_sasser_lm_head_topk_ce_bwd(hidden, weight, topk_ids, topk_probs, row_weights, softcap)

        @_m_ce.register_fake
        def _(
            hidden: torch.Tensor, weight: torch.Tensor, topk_ids: torch.Tensor,
            topk_probs: torch.Tensor, row_weights: torch.Tensor, softcap: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            n = hidden.numel() // hidden.shape[-1]
            return torch.empty((n,), dtype=torch.float32, device=hidden.device), torch.empty_like(hidden)

    if not (has_mesh and hasattr(torch.ops.mesh, "opt_adamw_step")):
        @torch.library.custom_op("mesh::opt_adamw_step", mutates_args=("param", "exp_avg", "exp_avg_sq"))
        def _m_adamw(
            param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor, exp_avg_sq: torch.Tensor,
            grad_norm_sq: torch.Tensor | None, max_grad_norm: float, lr: float,
            beta1: float, beta2: float, eps: float, weight_decay: float, bc1_inv: float, bc2_inv: float,
        ) -> None:
            _vllm_sasser_opt_adamw_step(
                param, grad, exp_avg, exp_avg_sq, grad_norm_sq, max_grad_norm, lr, beta1, beta2, eps, weight_decay, bc1_inv, bc2_inv
            )

        @_m_adamw.register_fake
        def _(
            param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor, exp_avg_sq: torch.Tensor,
            grad_norm_sq: torch.Tensor | None, max_grad_norm: float, lr: float,
            beta1: float, beta2: float, eps: float, weight_decay: float, bc1_inv: float, bc2_inv: float,
        ) -> None:
            return None

    if not (has_mesh and hasattr(torch.ops.mesh, "opt_muon_ns_step")):
        @torch.library.custom_op("mesh::opt_muon_ns_step", mutates_args=("param", "momentum_buf"))
        def _m_muon(
            param: torch.Tensor, grad: torch.Tensor, momentum_buf: torch.Tensor,
            grad_norm_sq: torch.Tensor | None, lr: float, momentum: float, weight_decay: float,
            steps: int, rms_scale: float, max_grad_norm: float, eps: float, nesterov: bool, use_polar_express: bool,
        ) -> None:
            _vllm_sasser_opt_muon_ns_step(
                param, grad, momentum_buf, grad_norm_sq, lr, momentum, weight_decay, steps, rms_scale, max_grad_norm, eps, nesterov, use_polar_express
            )

        @_m_muon.register_fake
        def _(
            param: torch.Tensor, grad: torch.Tensor, momentum_buf: torch.Tensor,
            grad_norm_sq: torch.Tensor | None, lr: float, momentum: float, weight_decay: float,
            steps: int, rms_scale: float, max_grad_norm: float, eps: float, nesterov: bool, use_polar_express: bool,
        ) -> None:
            return None


_register_mesh_draft_ops_if_absent()


# ============================================================================
# Canonical Whole-Graph Native C++ / CUDA-Graph MeshIRGraph Executor (SM120)
# ============================================================================


def _mg_dtype_to_torch(mg_dtype: int) -> torch.dtype:
    if mg_dtype == MG_DTYPE_BF16:
        return torch.bfloat16
    if mg_dtype == MG_DTYPE_F32:
        return torch.float32
    if mg_dtype in (MG_DTYPE_I32, MG_DTYPE_U32):
        return torch.int32
    raise UnsupportedMeshIROpError(
        f"Non-library or unsupported MeshIR dtype id={mg_dtype} in CompiledSM120MeshGraph"
    )


def _mg_dtype_itemsize(mg_dtype: int) -> int:
    if mg_dtype == MG_DTYPE_BF16:
        return 2
    if mg_dtype in (MG_DTYPE_F32, MG_DTYPE_I32, MG_DTYPE_U32):
        return 4
    raise UnsupportedMeshIROpError(
        f"Non-library or unsupported MeshIR dtype id={mg_dtype} in CompiledSM120MeshGraph"
    )


def _make_op_desc(
    op_kind: int,
    *,
    flags: int = 0,
    in_slots: Sequence[int] = (),
    out_slots: Sequence[int] = (),
    u: Sequence[int] = (),
    f: Sequence[float] = (),
) -> Sm120OpDesc:
    desc = Sm120OpDesc()
    desc.op_kind = int(op_kind)
    desc.flags = int(flags)
    for idx in range(8):
        desc.in_slots[idx] = int(in_slots[idx]) if idx < len(in_slots) else -1
    for idx in range(4):
        desc.out_slots[idx] = int(out_slots[idx]) if idx < len(out_slots) else -1
    for idx in range(8):
        desc.u[idx] = int(u[idx]) if idx < len(u) else 0
    for idx in range(4):
        desc.f[idx] = float(f[idx]) if idx < len(f) else 0.0
    return desc


class _GraphModuleExportAdapter:
    """Minimal adapter exposing a plain ATen ``torch.fx.GraphModule`` as an ``ExportedProgram``
    so it flows through the single canonical ``fx_metal.lower_fx_to_mesh_ir`` frontend."""

    def __init__(self, gm: torch.fx.GraphModule) -> None:
        from torch.export.graph_signature import InputKind

        @dataclass
        class _Arg:
            name: str

        @dataclass
        class _Spec:
            kind: Any
            arg: Any
            target: Optional[str] = None

        @dataclass
        class _Sig:
            input_specs: list[Any]

        self.graph_module = gm
        self.graph = gm.graph
        self.state_dict: dict[str, torch.Tensor] = {}
        self.constants: dict[str, torch.Tensor] = {}
        for nm, p in gm.named_parameters():
            self.state_dict[nm] = p
        for nm, b in gm.named_buffers():
            self.state_dict[nm] = b
        specs: list[Any] = []
        for nd in gm.graph.nodes:
            if nd.op == "placeholder":
                if nd.meta.get("val") is None:
                    raise ValueError(
                        f"Plain torch.fx.GraphModule placeholder {nd.name!r} lacks meta['val']; "
                        "pass sample_inputs=(...) to CompiledSM120MeshGraph."
                    )
                if nd.name in self.state_dict:
                    specs.append(_Spec(kind=InputKind.PARAMETER, arg=_Arg(nd.name), target=nd.name))
                else:
                    specs.append(_Spec(kind=InputKind.USER_INPUT, arg=_Arg(nd.name), target=None))
        self.graph_signature = _Sig(input_specs=specs)


class CompiledSM120MeshGraph:
    """Canonical whole-graph native C++ / CUDA-Graph ``MeshIRGraph`` executor for Blackwell SM120.

    Lowers ANY general ``torch.fx.GraphModule``, ``torch.export.ExportedProgram``, or
    ``MeshIRGraph`` ONCE into a flat C++ ``Sm120OpDesc[]`` schedule + static GPU arena
    inside ``csrc/sm120_graph_exec.cu`` (linked in ``libsm120_einsum_ops.so``).

    At runtime, ``__call__(*inputs)`` executes the ENTIRE graph in ONE single native C++
    call (``sm120_graph_run``) with optional native ``cudaGraphExec_t`` capture & replay:
      - ZERO per-node Python loop
      - ZERO eager PyTorch ops at runtime
      - ZERO fallbacks (fails closed at compile time with ``UnsupportedMeshIROpError``)
      - Strictly library dtypes only (BF16, FP8_E4M3, FP32)
    """

    def __init__(
        self,
        graph_or_program: Any,
        *,
        min_snr_db: float = 28.0,
        use_cuda_graph: bool = False,
        sample_inputs: Sequence[torch.Tensor] | None = None,
        input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None,
        param_tensors: dict[str, torch.Tensor] | None = None,
        world_size: int = 1,
        workspace: Optional[SM120DraftWorkspaceManager] = None,
    ) -> None:
        from .fx_metal import lower_fx_to_mesh_ir
        from .numerics_ir import (
            MeshIRGraph,
            PassFuseEinsumAndStreamingChains,
            PassSynthesizeBlockSplitDomains,
            PassVerifyTypedDomains,
        )

        self.min_snr_db = float(min_snr_db)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.world_size = int(world_size)
        self.workspace = workspace or SM120DraftWorkspaceManager("compiled_sm120_mesh_graph")
        self._lib: Optional[ctypes.CDLL] = None
        self._handle: int = 0
        self._device: Optional[torch.device] = None
        self._device_params: list[tuple[int, torch.Tensor, int]] = []
        self._out_bufs: list[torch.Tensor] = []
        self._io_ptrs_buf: Any = None
        self.param_tensors: dict[str, torch.Tensor] = dict(param_tensors or {})
        self._fx_val_dtypes: dict[str, torch.dtype] = {}
        self.ph_names: list[str] = []
        self.user_ph_names: list[str] = []
        self.out_names: list[str] = []

        if isinstance(graph_or_program, MeshIRGraph):
            self.ir_graph = graph_or_program
            if not any("PassFuseEinsumAndStreamingChains" in p for p in self.ir_graph.pass_log):
                PassFuseEinsumAndStreamingChains().run(self.ir_graph)
            if not any("PassSynthesizeBlockSplitDomains" in p for p in self.ir_graph.pass_log):
                PassSynthesizeBlockSplitDomains(
                    min_snr_db=self.min_snr_db, node_arch="rtx5090"
                ).run(self.ir_graph)
            PassVerifyTypedDomains().run(self.ir_graph)

            produced = {o for nd in self.ir_graph.nodes for o in nd.outputs if o is not None}
            consumed_order: list[str] = []
            for nd in self.ir_graph.nodes:
                for inp in nd.inputs:
                    if inp is not None and inp not in produced and inp not in consumed_order:
                        consumed_order.append(inp)
            self.ph_names = list(input_names) if input_names is not None else consumed_order
            self.user_ph_names = [nm for nm in self.ph_names if nm not in self.param_tensors]
            if output_names is not None:
                self.out_names = list(output_names)
            else:
                last_outs = [o for o in (self.ir_graph.nodes[-1].outputs if self.ir_graph.nodes else ()) if o is not None]
                self.out_names = last_outs
        else:
            ep = self._normalize_to_exported_program(graph_or_program, sample_inputs)
            try:
                self.ir_graph = lower_fx_to_mesh_ir(
                    ep,
                    hardware="rtx5090",
                    min_snr_db=self.min_snr_db,
                    world_size=self.world_size,
                )
            except NotImplementedError as exc:
                raise UnsupportedMeshIROpError(
                    f"Cannot lower FX graph to MeshIRGraph on SM120 (zero fallbacks allowed): {exc}"
                ) from exc

            for fx_nd in ep.graph_module.graph.nodes:
                v_meta = fx_nd.meta.get("val")
                if isinstance(v_meta, torch.Tensor):
                    self._fx_val_dtypes[fx_nd.name] = v_meta.dtype
            self.ph_names = [n.name for n in ep.graph_module.graph.nodes if n.op == "placeholder"]
            sig = getattr(ep, "graph_signature", None)
            if sig is not None and hasattr(sig, "input_specs"):
                sd = getattr(ep, "state_dict", {}) or {}
                consts = getattr(ep, "constants", {}) or {}
                for spec in sig.input_specs:
                    nm = spec.arg.name
                    tgt = getattr(spec, "target", None)
                    if tgt is not None and tgt in sd:
                        self.param_tensors[nm] = sd[tgt]
                    elif tgt is not None and tgt in consts:
                        self.param_tensors[nm] = consts[tgt]
                    else:
                        self.user_ph_names.append(nm)
            else:
                self.user_ph_names = list(self.ph_names)
            out_nodes = [n for n in ep.graph_module.graph.nodes if n.op == "output"]
            if not out_nodes:
                raise UnsupportedMeshIROpError("FX graph has no output node")
            flat_out = out_nodes[0].args[0]
            self.out_names = (
                [x.name for x in flat_out if hasattr(x, "name")]
                if isinstance(flat_out, (tuple, list))
                else ([flat_out.name] if hasattr(flat_out, "name") else [])
            )

        self.ir_passes = tuple(self.ir_graph.pass_log)

        # Native C++ whole-graph schedule state (compiled ONCE here; zero runtime Python lowering)
        self.op_descs: tuple[Sm120OpDesc, ...] = ()
        self.slot_names: tuple[str, ...] = ()
        self.slot_bytes: tuple[int, ...] = ()
        self.slot_alias_base: tuple[int, ...] = ()
        self.slot_alias_offset: tuple[int, ...] = ()
        self.aux_i64: tuple[int, ...] = ()
        self.aux_f32: tuple[float, ...] = ()
        self.num_io: int = 0
        self.num_slots: int = 0
        self.arena_bytes: int = 0
        self.scratch_bytes: int = 0
        self._needs_fa4: bool = False
        self._io_param_slots: list[tuple[int, str]] = []
        self._io_output_specs: list[tuple[int, str, tuple[int, ...], torch.dtype]] = []

        self._compile_ir_to_native_schedule()
        self.fused_ops = len(self.op_descs)
        self.num_ops = len(self.op_descs)

        # Lazy native C++ runtime handle (created on first CUDA call)
        self._lib: Optional[ctypes.CDLL] = None
        self._handle: int = 0
        self._device: Optional[torch.device] = None
        self._device_params: list[tuple[int, torch.Tensor, int]] = []
        self._out_bufs: list[torch.Tensor] = []
        self._io_ptrs_buf: Any = None

    @staticmethod
    def _normalize_to_exported_program(
        graph_or_program: Any, sample_inputs: Sequence[torch.Tensor] | None
    ) -> Any:
        if hasattr(graph_or_program, "graph_signature") and hasattr(graph_or_program, "graph_module"):
            return graph_or_program
        if isinstance(graph_or_program, (torch.fx.GraphModule, torch.nn.Module)):
            if sample_inputs is not None:
                return torch.export.export(graph_or_program, tuple(sample_inputs))
            if isinstance(graph_or_program, torch.fx.GraphModule):
                return _GraphModuleExportAdapter(graph_or_program)
            raise ValueError(
                "Compiling an nn.Module with CompiledSM120MeshGraph requires sample_inputs=(...)."
            )
        raise TypeError(
            f"CompiledSM120MeshGraph expects MeshIRGraph, ExportedProgram, GraphModule, or nn.Module; "
            f"got {type(graph_or_program).__name__}"
        )

    def _val_is_i64(self, name: Optional[str]) -> bool:
        if name is None:
            return False
        dt = self._fx_val_dtypes.get(name)
        if dt is not None:
            return dt == torch.int64
        pt = self.param_tensors.get(name)
        if pt is not None:
            return pt.dtype == torch.int64
        return False

    def _val_is_f32(self, name: Optional[str]) -> bool:
        if name is None:
            return False
        dt = self._fx_val_dtypes.get(name)
        if dt is not None:
            return dt == torch.float32
        v = self.ir_graph.values.get(name)
        return (v is not None) and (int(v.mg_dtype) == MG_DTYPE_F32)

    def _resolve_alias_chain(self, name: str) -> tuple[str, int]:
        vals = self.ir_graph.values
        cur, off = name, 0
        seen: set[str] = set()
        while cur not in seen:
            seen.add(cur)
            v = vals.get(cur)
            if v is None or v.alias_of is None:
                return cur, off
            off += int(v.alias_byte_off)
            cur = v.alias_of
        return name, 0

    def _fold_static_weight_packs(self) -> None:
        """Compile-time constant-folding of ``pack_domain`` ops on static parameters (zero runtime weight packing)."""
        kept = []
        for nd in self.ir_graph.nodes:
            if "pack_domain" not in nd.attrs or not nd.inputs or nd.inputs[0] not in self.param_tensors:
                kept.append(nd)
                continue
            ps = nd.attrs["pack_domain"]
            pk = ps["kind"]
            src = self.param_tensors[nd.inputs[0]].detach()
            rows, K, k_bf16 = int(ps["rows"]), int(ps["K"]), int(ps.get("k_bf16", 0))
            if pk == "pack_mixed_bf16_nvfp4":
                mat = src.reshape(rows, K)
                if k_bf16 > 0 and nd.outputs[0] is not None:
                    self.param_tensors[nd.outputs[0]] = mat[:, :k_bf16].to(torch.bfloat16).contiguous()
                fp4_p, sf_p, _ = quantize_nvfp4_blk16(mat[:, k_bf16:].contiguous())
                self.param_tensors[nd.outputs[1]] = fp4_p
                self.param_tensors[nd.outputs[2]] = sf_p
            elif pk == "quant_tensor_fp8":
                mat = src.reshape(rows, K).float()
                sc = (mat.abs().amax().clamp(min=1e-8) / 448.0).reshape(1).contiguous()
                q = (mat / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
                self.param_tensors[nd.outputs[0]] = q
                self.param_tensors[nd.outputs[1]] = sc
            elif pk == "quant_row_fp8":
                q, sc = quantize_per_row_fp8(src.reshape(rows, K))
                self.param_tensors[nd.outputs[0]] = q
                self.param_tensors[nd.outputs[1]] = sc
            elif pk == "quant_row_i8":
                q, sc = quantize_per_row_i8(src.reshape(rows, K))
                self.param_tensors[nd.outputs[0]] = q
                self.param_tensors[nd.outputs[1]] = sc
            else:
                kept.append(nd)
        self.ir_graph.nodes = kept

    def _compile_ir_to_native_schedule(self) -> None:
        self._fold_static_weight_packs()
        vals = self.ir_graph.values
        nodes = self.ir_graph.nodes

        # 1. Assign external IO slots: [user inputs] + [referenced params] + [graph outputs]
        slot_of: dict[str, int] = {}
        slot_names: list[str] = []
        slot_bytes: list[int] = []
        slot_alias_base: list[int] = []
        slot_alias_offset: list[int] = []

        def _val_nbytes(nm: str) -> int:
            v = vals.get(nm)
            if v is not None and int(v.nbytes) > 0:
                return int(v.nbytes)
            pt = self.param_tensors.get(nm)
            if pt is not None:
                return int(pt.numel() * pt.element_size())
            return _ARENA_ALIGN_BYTES

        def _add_slot(nm: str, nbytes: int, alias_base: int = -1, alias_off: int = 0) -> int:
            sid = len(slot_names)
            slot_of[nm] = sid
            slot_names.append(nm)
            slot_bytes.append(max(0, int(nbytes)))
            slot_alias_base.append(int(alias_base))
            slot_alias_offset.append(int(alias_off))
            return sid

        for nm in self.user_ph_names:
            _add_slot(nm, _val_nbytes(nm))

        referenced: set[str] = set()
        for nd in nodes:
            for nm in nd.inputs:
                if nm is not None:
                    referenced.add(nm)
                    root_nm, _ = self._resolve_alias_chain(nm)
                    referenced.add(root_nm)
            for nm in nd.outputs:
                if nm is not None:
                    referenced.add(nm)
        for nm in self.out_names:
            referenced.add(nm)
            root_nm, _ = self._resolve_alias_chain(nm)
            referenced.add(root_nm)

        self._io_param_slots = []
        for nm in self.param_tensors:
            if nm in referenced and nm not in slot_of:
                sid = _add_slot(nm, _val_nbytes(nm))
                self._io_param_slots.append((sid, nm))

        self._io_output_specs = []
        trailing_copies: list[tuple[str, int, int, bool]] = []
        for out_idx, out_nm in enumerate(self.out_names):
            ov = vals.get(out_nm)
            out_sh = tuple(int(x) for x in ov.shape) if ov is not None else ()
            out_dt = self._fx_val_dtypes.get(out_nm) or (
                _mg_dtype_to_torch(int(ov.mg_dtype)) if ov is not None else torch.bfloat16
            )
            root_nm, root_off = self._resolve_alias_chain(out_nm)
            rv = vals.get(root_nm)
            full_alias = (
                root_off == 0
                and ov is not None
                and rv is not None
                and int(ov.nbytes) == int(rv.nbytes)
            )
            if full_alias and root_nm not in slot_of:
                sid = _add_slot(root_nm, _val_nbytes(root_nm))
                if out_nm != root_nm:
                    slot_of[out_nm] = sid
                self._io_output_specs.append((sid, out_nm, out_sh, out_dt))
            elif out_nm not in slot_of and root_nm == out_nm:
                sid = _add_slot(out_nm, _val_nbytes(out_nm))
                self._io_output_specs.append((sid, out_nm, out_sh, out_dt))
            elif root_nm in slot_of and root_off == 0 and (ov is None or rv is None or int(ov.nbytes) == int(rv.nbytes)):
                sid = slot_of[root_nm]
                self._io_output_specs.append((sid, out_nm, out_sh, out_dt))
            else:
                copy_nm = f"__sm120_out_{out_idx}_{out_nm}"
                sid = _add_slot(copy_nm, _val_nbytes(out_nm))
                self._io_output_specs.append((sid, out_nm, out_sh, out_dt))
                numel = 1
                for d in out_sh:
                    numel *= d
                trailing_copies.append((out_nm, sid, numel, out_dt == torch.float32))

        self.num_io = len(slot_names)

        # 2. Linear-scan liveness arena coloring for non-IO intermediate roots
        first_def: dict[str, int] = {}
        last_use: dict[str, int] = {}
        for op_idx, nd in enumerate(nodes):
            for nm in nd.outputs:
                if nm is None:
                    continue
                rn, _ = self._resolve_alias_chain(nm)
                if rn not in slot_of:
                    first_def.setdefault(rn, op_idx)
                    last_use[rn] = max(last_use.get(rn, op_idx), op_idx)
            for nm in nd.inputs:
                if nm is None:
                    continue
                rn, _ = self._resolve_alias_chain(nm)
                if rn not in slot_of:
                    first_def.setdefault(rn, op_idx)
                    last_use[rn] = max(last_use.get(rn, op_idx), op_idx)
        for src_nm, _, _, _ in trailing_copies:
            rn, _ = self._resolve_alias_chain(src_nm)
            if rn not in slot_of:
                last_use[rn] = len(nodes)

        active_phys: list[tuple[int, int]] = []
        free_phys: list[int] = []
        for rn, fd in sorted(first_def.items(), key=lambda kv: kv[1]):
            still_live: list[tuple[int, int]] = []
            for lu, psid in active_phys:
                if lu < fd:
                    free_phys.append(psid)
                else:
                    still_live.append((lu, psid))
            active_phys = still_live
            nb = _val_nbytes(rn)
            if free_phys:
                psid = free_phys.pop()
                slot_bytes[psid] = max(slot_bytes[psid], nb)
                _add_slot(rn, nb, alias_base=psid, alias_off=0)
            else:
                psid = _add_slot(rn, nb, alias_base=-1, alias_off=0)
            active_phys.append((last_use.get(rn, fd), psid))

        def _ensure_slot(nm: Optional[str]) -> int:
            if nm is None:
                return -1
            if nm in slot_of:
                return slot_of[nm]
            rn, roff = self._resolve_alias_chain(nm)
            if rn != nm:
                base_sid = _ensure_slot(rn)
                return _add_slot(nm, _val_nbytes(nm), alias_base=base_sid, alias_off=roff)
            return _add_slot(nm, _val_nbytes(nm), alias_base=-1, alias_off=0)

        def _alloc_arena_scratch_slot(tag: str, nbytes: int) -> int:
            return _add_slot(tag, max(_ARENA_ALIGN_BYTES, int(nbytes)), alias_base=-1, alias_off=0)

        # 3. Lower EVERY IRNode -> Sm120OpDesc (FAIL CLOSED on any unsupported node!)
        descs: list[Sm120OpDesc] = []
        aux_i64: list[int] = []
        aux_f32: list[float] = []
        max_scratch = 0
        self._needs_fa4 = False

        for idx, nd in enumerate(nodes):
            attrs = nd.attrs
            kind = int(nd.kind)

            if "pack_domain" in attrs:
                ps = attrs["pack_domain"]
                pk = ps["kind"]
                if pk not in _PACK_DOMAIN_CODE:
                    raise UnsupportedMeshIROpError(f"Node #{idx} unsupported SM120 pack_domain kind={pk!r}")
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_PACK_DOMAIN,
                    in_slots=[_ensure_slot(nd.inputs[0])],
                    out_slots=[_ensure_slot(o) for o in nd.outputs],
                    u=[
                        _PACK_DOMAIN_CODE[pk],
                        int(ps["rows"]),
                        int(ps["K"]),
                        int(ps.get("k_bf16", 0)),
                        int(ps.get("batch", 1)),
                        int(ps.get("seq_len", 0)),
                    ],
                ))

            elif "streaming_softmax" in attrs:
                sc: StreamingSoftmaxContract = attrs["streaming_softmax"]
                if sc.index_gather is not None:
                    ig = sc.index_gather
                    if len(nd.inputs) < 7 or any(nd.inputs[k] is None for k in range(7)):
                        raise UnsupportedMeshIROpError(
                            f"Node #{idx} streaming_softmax index_gather requires 7 inputs, got {len(nd.inputs)}"
                        )
                    q_v = vals.get(nd.inputs[0] or "")
                    kd_v = vals.get(nd.inputs[3] or "")
                    ci_v = vals.get(nd.inputs[5] or "")
                    if q_v is None or kd_v is None or ci_v is None:
                        raise UnsupportedMeshIROpError(f"Node #{idx} missing shapes for gather-GQA")
                    nb = int(ci_v.shape[0])
                    k_ctx = int(ci_v.shape[1]) if len(ci_v.shape) >= 2 else 0
                    tot_tok, h_q, d = int(q_v.shape[0]), int(q_v.shape[1]), int(q_v.shape[2])
                    h_kv = int(kd_v.shape[1])
                    blk = tot_tok // max(1, nb)
                    if d not in _SUPPORTED_HEAD_DIMS:
                        raise UnsupportedMeshIROpError(f"Node #{idx} unsupported gather-GQA head_dim={d}")
                    fb_nm = nd.inputs[7] if len(nd.inputs) > 7 else None
                    has_fb = fb_nm is not None
                    fb_3d = has_fb and (vals.get(fb_nm) is not None) and len(vals[fb_nm].shape) == 3
                    u7 = (
                        (int(ig.topology_id) & 3)
                        | (4 if has_fb else 0)
                        | ((max(1, int(ig.sub_block_size)) & 0xFF) << 8)
                    )
                    flags = (1 if self._val_is_i64(nd.inputs[5]) else 0) | (2 if fb_3d else 0)
                    lse_slot = (
                        _ensure_slot(nd.outputs[1])
                        if (len(nd.outputs) > 1 and nd.outputs[1] is not None)
                        else _alloc_arena_scratch_slot(f"__gqa_lse_{idx}", tot_tok * h_q * 4)
                    )
                    max_scratch = max(
                        max_scratch,
                        estimate_draft_gqa_fwd_scratch_bytes(nb, h_kv, h_q // max(1, h_kv), blk, k_ctx, d),
                    )
                    descs.append(_make_op_desc(
                        SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD,
                        flags=flags,
                        in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(8)],
                        out_slots=[_ensure_slot(nd.outputs[0]), lse_slot],
                        u=[nb, blk, h_q, h_kv, d, k_ctx, int(ig.k_base), u7],
                        f=[float(sc.scale)],
                    ))
                else:
                    if int(sc.D_k) not in (64, 128, 256) or int(sc.D_v) != int(sc.D_k):
                        raise UnsupportedMeshIROpError(
                            f"Node #{idx} FA4 requires D_k==D_v in {{64,128,256}}, got ({sc.D_k}, {sc.D_v})"
                        )
                    qd, kd, vd = sc.q_domain, sc.k_domain, sc.v_domain
                    if qd is None or kd is None or vd is None:
                        raise TypeError(f"Node #{idx} untyped streaming_softmax reached SM120 lowering")
                    flav = qd.mma_flavor(kd)
                    if flav == "8@8_fp8" and vd.is_uniform and vd.primary_atom == TensorAtom.FP8_E4M3:
                        flav = "8@8_fp8_full"
                    self._needs_fa4 = True
                    if flav == "8@8_fp8_full":
                        descs.append(_make_op_desc(
                            SM120_GRAPH_OP_FA4_TYPED,
                            flags=(1 if sc.causal else 0) | (1 << 4),
                            in_slots=[_ensure_slot(nd.inputs[k]) for k in range(6)],
                            out_slots=[_ensure_slot(nd.outputs[0])],
                            u=[int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.total_batch), 0, int(sc.causal_diag), 0, 0],
                            f=[float(sc.scale), 0.0],
                        ))
                    elif flav in ("8@8_fp8", "8@8_i8"):
                        ndim = len(sc.batch_dims)
                        aoff = len(aux_i64)
                        aux_i64.append(ndim)
                        aux_i64.extend(list(sc.batch_dims) + [1] * (4 - ndim))
                        # Packed Q/K are contiguous [B..., S, D]
                        q_bs, k_bs = [], []
                        sq_acc, sk_acc = int(sc.Q_len) * int(sc.D_k), int(sc.KV_len) * int(sc.D_k)
                        for bd_i in reversed(sc.batch_dims):
                            q_bs.append(sq_acc)
                            k_bs.append(sk_acc)
                            sq_acc *= int(bd_i)
                            sk_acc *= int(bd_i)
                        q_bs.reverse()
                        k_bs.reverse()
                        aux_i64.extend(q_bs + [0] * (4 - ndim))
                        aux_i64.extend(k_bs + [0] * (4 - ndim))
                        aux_i64.extend(list(sc.batch_strides_v) + [0] * (4 - ndim))
                        aux_i64.extend(list(sc.batch_strides_o) + [0] * (4 - ndim))
                        aux_i64.extend([int(sc.D_k), int(sc.D_k), int(sc.stride_v_l), int(sc.stride_o_m)])
                        sub_code = 2 if flav == "8@8_fp8" else 3
                        descs.append(_make_op_desc(
                            SM120_GRAPH_OP_FA4_TYPED,
                            flags=(1 if sc.causal else 0) | (sub_code << 4),
                            in_slots=[_ensure_slot(nd.inputs[k]) for k in range(5)],
                            out_slots=[_ensure_slot(nd.outputs[0])],
                            u=[int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.total_batch), 0, int(sc.causal_diag), 0, aoff],
                            f=[float(sc.scale), 0.0],
                        ))
                    elif flav in ("4@4_nvfp4", "mixed_strata"):
                        d_bf16 = sum(int(s.col_extent) for s in qd.strata if s.atom == TensorAtom.BF16)
                        d_fp4 = int(sc.D_k) - d_bf16
                        descs.append(_make_op_desc(
                            SM120_GRAPH_OP_FA4_TYPED,
                            flags=(1 if sc.causal else 0) | (4 << 4),
                            in_slots=[_ensure_slot(nd.inputs[k]) for k in range(7)],
                            out_slots=[_ensure_slot(nd.outputs[0])],
                            u=[int(sc.Q_len), int(sc.KV_len), int(sc.D_v), int(sc.total_batch), d_bf16, int(sc.causal_diag), d_fp4, 0],
                            f=[float(sc.scale), 0.0],
                        ))
                    else:
                        ndim = len(sc.batch_dims)
                        if ndim > 4:
                            raise UnsupportedMeshIROpError(f"Node #{idx} FA4 supports <= 4 batch dims, got {ndim}")
                        aoff = len(aux_i64)
                        aux_i64.append(ndim)
                        aux_i64.extend(list(sc.batch_dims) + [1] * (4 - ndim))
                        aux_i64.extend(list(sc.batch_strides_q) + [0] * (4 - ndim))
                        aux_i64.extend(list(sc.batch_strides_k) + [0] * (4 - ndim))
                        aux_i64.extend(list(sc.batch_strides_v) + [0] * (4 - ndim))
                        aux_i64.extend(list(sc.batch_strides_o) + [0] * (4 - ndim))
                        aux_i64.extend([int(sc.stride_q_m), int(sc.stride_k_l), int(sc.stride_v_l), int(sc.stride_o_m)])
                        descs.append(_make_op_desc(
                            SM120_GRAPH_OP_FA4_BF16,
                            flags=1 if sc.causal else 0,
                            in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1]), _ensure_slot(nd.inputs[2])],
                            out_slots=[
                                _ensure_slot(nd.outputs[0]),
                                _ensure_slot(nd.outputs[1]) if len(nd.outputs) > 1 else -1,
                            ],
                            u=[
                                int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.total_batch),
                                int(sc.window_size), int(sc.causal_diag), 0, aoff,
                            ],
                            f=[float(sc.scale), float(sc.softcap)],
                        ))

            elif "dual_contract_act" in attrs:
                du: DualContractionActSpec = attrs["dual_contract_act"]
                act_gemm = 1 if int(du.act_kind) == 1 else 2
                tbg = 1 if du.trans_b_g else 0
                tbu = 1 if du.trans_b_u else 0
                ldg = int(du.stride_wg_n if tbg else du.stride_wg_k)
                ldu = int(du.stride_wu_n if tbu else du.stride_wu_k)
                up_scr_slot = (
                    _ensure_slot(nd.outputs[1])
                    if (len(nd.outputs) > 1 and nd.outputs[1] is not None)
                    else _alloc_arena_scratch_slot(f"__dual_up_scr_{idx}", int(du.M) * int(du.N) * 2)
                )
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_GATE_UP_ACT,
                    flags=tbg | (tbu << 1),
                    in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1]), _ensure_slot(nd.inputs[2])],
                    out_slots=[_ensure_slot(nd.outputs[0]), up_scr_slot],
                    u=[int(du.M), int(du.N), int(du.K), act_gemm, int(du.stride_x_m), ldg, ldu, 0],
                ))

            elif kind == MG_OP_GATE_UP_ACT:
                M, N, K, act_raw = int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), int(nd.u[3])
                act_gemm = 1 if act_raw == 1 else 2
                up_scr_slot = (
                    _ensure_slot(nd.outputs[1])
                    if (len(nd.outputs) > 1 and nd.outputs[1] is not None)
                    else _alloc_arena_scratch_slot(f"__gate_up_scr_{idx}", M * N * 2)
                )
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_GATE_UP_ACT,
                    flags=3,
                    in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1]), _ensure_slot(nd.inputs[2])],
                    out_slots=[_ensure_slot(nd.outputs[0]), up_scr_slot],
                    u=[M, N, K, act_gemm, K, K, K, 0],
                ))

            elif "einsum_contract" in attrs or "einsum" in attrs:
                ec: EinsumContract = attrs.get("einsum_contract") or attrs["einsum"]
                atom = validate_library_compute_atom(ec.compute_atom)
                ad, bd = ec.a_domain, ec.b_domain
                flav = ad.mma_flavor(bd) if (ad is not None and bd is not None) else "16@16_bf16"
                alpha = float(ec.scale_a) * float(ec.epilogue.scale)
                act_k = _ACT_KIND_MAP.get(str(ec.epilogue.act).strip().lower(), 0)
                if flav in ("mixed_strata", "4@4_nvfp4"):
                    if len(nd.inputs) != 6:
                        raise TypeError(f"Node #{idx} einsum_contract({flav}) requires 6 typed inputs, got {len(nd.inputs)}")
                    k_bf16 = sum(int(s.col_extent) for s in ad.strata if s.atom == TensorAtom.BF16)
                    k_fp4 = int(ec.K) - k_bf16
                    self._needs_fa4 = True
                    descs.append(_make_op_desc(
                        SM120_GRAPH_OP_EINSUM_MIXED_NVFP4,
                        in_slots=[_ensure_slot(nd.inputs[k]) for k in range(6)],
                        out_slots=[_ensure_slot(nd.outputs[0])],
                        u=[int(ec.M), int(ec.N), k_bf16, k_fp4, act_k],
                        f=[alpha, float(ec.epilogue.softcap)],
                    ))
                elif flav == "8@8_fp8" or (atom == TensorAtom.FP8_E4M3 and len(nd.inputs) >= 4):
                    lda = int(ec.stride_a_k if ec.trans_a else ec.stride_a_m)
                    ldb = int(ec.stride_b_n if ec.trans_b else ec.stride_b_k)
                    ldo = int(ec.stride_o_m)
                    sym = 1 if (ec.sym_upper_mirror or ec.epilogue.sym_upper_mirror) else 0
                    c_fp8 = nd.inputs[4] if len(nd.inputs) > 4 else None
                    beta = float(ec.scale_b) if c_fp8 is not None else 0.0
                    descs.append(_make_op_desc(
                        SM120_GRAPH_OP_EINSUM_FP8,
                        flags=(sym << 2),
                        in_slots=[
                            _ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1]),
                            _ensure_slot(nd.inputs[2]), _ensure_slot(nd.inputs[3]),
                            _ensure_slot(c_fp8),
                        ],
                        out_slots=[_ensure_slot(nd.outputs[0])],
                        u=[1, int(ec.M), int(ec.N), int(ec.K), lda, ldb, ldo, ldo],
                        f=[alpha, beta, 0.0, 0.0],
                    ))
                else:
                    lda = int(ec.stride_a_k if ec.trans_a else ec.stride_a_m)
                    ldb = int(ec.stride_b_n if ec.trans_b else ec.stride_b_k)
                    ldo = int(ec.stride_o_m)
                    c_nm = ec.accum_src if ec.accum_src else (nd.inputs[2] if len(nd.inputs) > 2 else None)
                    ldc = ldo
                    sym = 1 if (ec.sym_upper_mirror or ec.epilogue.sym_upper_mirror) else 0
                    beta = float(ec.scale_b) if c_nm is not None else 0.0
                    if beta == 0.0 and ec.epilogue.accum_out and c_nm is not None:
                        beta = 1.0
                    flags = (1 if ec.trans_a else 0) | ((1 if ec.trans_b else 0) << 1) | (sym << 2) | (act_k << 4)
                    if int(ec.total_batch) > 1:
                        ba = int(ec.batch_strides_a[-1]) if ec.batch_strides_a else 0
                        bb = int(ec.batch_strides_b[-1]) if ec.batch_strides_b else 0
                        bo = int(ec.batch_strides_o[-1]) if ec.batch_strides_o else 0
                        aoff = len(aux_i64)
                        aux_i64.extend([ba, bb, bo, bo])
                        flags |= (1 << 9) | (aoff << 12)
                    descs.append(_make_op_desc(
                        SM120_GRAPH_OP_EINSUM,
                        flags=flags,
                        in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1]), _ensure_slot(c_nm)],
                        out_slots=[_ensure_slot(nd.outputs[0])],
                        u=[int(ec.total_batch), int(ec.M), int(ec.N), int(ec.K), lda, ldb, ldc, ldo],
                        f=[alpha, beta, float(ec.epilogue.softcap), 0.0],
                    ))

            elif kind in (MG_OP_LINEAR, MG_OP_LINEAR_DX, MG_OP_LINEAR_DW, MG_OP_LINEAR_PUBLISH):
                if kind == MG_OP_LINEAR_PUBLISH and self.world_size > 1:
                    raise UnsupportedMeshIROpError(
                        f"Node #{idx} MG_OP_LINEAR_PUBLISH with world_size={self.world_size} > 1 requires RDMA lowering"
                    )
                if kind == MG_OP_LINEAR_DW and int(nd.mg_dtype) == MG_DTYPE_F32:
                    raise UnsupportedMeshIROpError(
                        f"Node #{idx} MG_OP_LINEAR_DW with FP32 output is not supported by BF16 GEMM schedule"
                    )
                M, N, K = int(nd.u[0]), int(nd.u[1]), int(nd.u[2])
                c_nm = nd.inputs[2] if len(nd.inputs) > 2 else None
                c_val = vals.get(c_nm) if c_nm is not None else None
                has_1d_bias = (c_val is not None) and (len(c_val.shape) == 1) and (int(c_val.shape[0]) == N)
                ta = 1 if kind == MG_OP_LINEAR_DW else 0
                tb = 0 if kind in (MG_OP_LINEAR_DX, MG_OP_LINEAR_DW) else 1
                lda = M if ta else K
                ldb = K if tb else N
                act_k = int(attrs.get("act_kind", 0))
                softcap = float(attrs.get("softcap", nd.f[0] if nd.f else 0.0))
                flags = ta | (tb << 1) | (act_k << 4) | ((1 << 8) if has_1d_bias else 0)
                beta = 0.0 if (c_nm is None or has_1d_bias) else 1.0
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_LINEAR if kind in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH) else SM120_GRAPH_OP_EINSUM,
                    flags=flags,
                    in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1]), _ensure_slot(c_nm)],
                    out_slots=[_ensure_slot(nd.outputs[0])],
                    u=[1, M, N, K, lda, ldb, N, N],
                    f=[1.0, beta, softcap, 0.0],
                ))

            elif kind in (MG_OP_RMS_NORM, MG_OP_CROSSING_SUM_NORM):
                if kind == MG_OP_CROSSING_SUM_NORM and self.world_size > 1:
                    raise UnsupportedMeshIROpError(
                        f"Node #{idx} MG_OP_CROSSING_SUM_NORM with world_size={self.world_size} > 1 requires collective lowering"
                    )
                if kind == MG_OP_CROSSING_SUM_NORM:
                    rows, dim = int(nd.u[1]), int(nd.u[2])
                    x_nm = nd.inputs[0] if len(nd.inputs) > 0 else None
                    res_nm = nd.inputs[1] if len(nd.inputs) > 1 else None
                    w1_nm = nd.inputs[2] if len(nd.inputs) > 2 else None
                    scal_nm = None
                    w2_nm = nd.inputs[3] if len(nd.inputs) > 3 else None
                else:
                    rows, dim = int(nd.u[0]), int(nd.u[1])
                    x_nm = nd.inputs[0] if len(nd.inputs) > 0 else None
                    res_nm = nd.inputs[1] if len(nd.inputs) > 1 else None
                    w1_nm = nd.inputs[2] if len(nd.inputs) > 2 else None
                    scal_nm = nd.inputs[3] if len(nd.inputs) > 3 else None
                    w2_nm = nd.inputs[4] if len(nd.inputs) > 4 else None
                eps = float(nd.f[0]) if nd.f and float(nd.f[0]) > 0.0 else 1e-6
                flags = (
                    (1 if attrs.get("gemma_offset", False) else 0)
                    | (2 if attrs.get("pre_add_residual", False) else 0)
                    | (4 if self._val_is_f32(w1_nm) else 0)
                    | (8 if self._val_is_f32(w2_nm) else 0)
                    | (16 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0)
                    | (32 if self._val_is_f32(scal_nm) else 0)
                )
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_CROSSING_SUM_NORM if kind == MG_OP_CROSSING_SUM_NORM else SM120_GRAPH_OP_RMS_NORM,
                    flags=flags,
                    in_slots=[
                        _ensure_slot(x_nm), _ensure_slot(res_nm), _ensure_slot(w1_nm),
                        _ensure_slot(scal_nm), _ensure_slot(w2_nm),
                    ],
                    out_slots=[
                        _ensure_slot(nd.outputs[0]),
                        _ensure_slot(nd.outputs[1]) if len(nd.outputs) > 1 else -1,
                    ],
                    u=[rows, dim],
                    f=[eps],
                ))

            elif kind == MG_OP_HEAD_NORM_ROPE:
                standalone = bool(attrs.get("standalone_rope", False))
                if standalone:
                    cs_f32 = 1 if self._val_is_f32(nd.inputs[1] if len(nd.inputs) > 1 else None) else 0
                    descs.append(_make_op_desc(
                        SM120_GRAPH_OP_HEAD_NORM_ROPE,
                        flags=1 | (cs_f32 << 1),
                        in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(4)],
                        out_slots=[_ensure_slot(nd.outputs[0])],
                        u=list(nd.u[:8]),
                        f=list(nd.f[:4]),
                    ))
                else:
                    pos_i64 = 1 if self._val_is_i64(nd.inputs[3] if len(nd.inputs) > 3 else None) else 0
                    descs.append(_make_op_desc(
                        SM120_GRAPH_OP_HEAD_NORM_ROPE,
                        flags=(pos_i64 << 2),
                        in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(5)],
                        out_slots=[_ensure_slot(nd.outputs[k] if k < len(nd.outputs) else None) for k in range(3)],
                        u=list(nd.u[:8]),
                        f=list(nd.f[:4]),
                    ))

            elif kind == MG_OP_ELEMENTWISE:
                numel = int(nd.u[0])
                sub = int(nd.u[1])
                if sub < 0 or sub > SM120_EW_CAST_F32_BF16:
                    raise UnsupportedMeshIROpError(f"Node #{idx} unsupported elementwise sub_op={sub}")
                b_nm = nd.inputs[1] if len(nd.inputs) > 1 else None
                u2, u3 = int(nd.u[2]), int(nd.u[3])
                tile_slice = bool(attrs.get("tile_slice_op", False))
                tile_pad = bool(attrs.get("tile_pad_op", False))
                if not tile_slice and not tile_pad and b_nm is not None and b_nm in vals and u2 == 0:
                    b_numel = 1
                    for d in vals[b_nm].shape:
                        b_numel *= int(d)
                    if b_numel != numel:
                        u2 = b_numel
                flags = (
                    (1 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0)
                    | (2 if self._val_is_f32(b_nm) else 0)
                    | (4 if tile_slice else 0)
                    | (8 if tile_pad else 0)
                )
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_ELEMENTWISE,
                    flags=flags,
                    in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(b_nm)],
                    out_slots=[_ensure_slot(nd.outputs[0])],
                    u=[numel, sub, u2, u3],
                    f=list(nd.f[:4]),
                ))

            elif kind == MG_OP_EMBEDDING:
                idx_nm, w_nm = nd.inputs[0], nd.inputs[1]
                B, D = int(nd.u[0]), int(nd.u[1])
                V = int(nd.u[2]) if int(nd.u[2]) > 0 else (int(vals[w_nm].shape[0]) if (w_nm and w_nm in vals) else 0)
                scale = float(nd.f[0]) if nd.f and float(nd.f[0]) != 0.0 else 1.0
                flags = (1 if self._val_is_i64(idx_nm) else 0) | (2 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0)
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_EMBEDDING,
                    flags=flags,
                    in_slots=[_ensure_slot(idx_nm), _ensure_slot(w_nm)],
                    out_slots=[_ensure_slot(nd.outputs[0])],
                    u=[B, D, V],
                    f=[scale],
                ))

            elif kind == MG_OP_GATHER_ROWS:
                tbl_nm, idx_nm = nd.inputs[0], nd.inputs[1]
                flags = (1 if self._val_is_i64(idx_nm) else 0) | (2 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0)
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_GATHER_ROWS,
                    flags=flags,
                    in_slots=[_ensure_slot(tbl_nm), _ensure_slot(idx_nm)],
                    out_slots=[_ensure_slot(nd.outputs[0])],
                    u=list(nd.u[:4]),
                ))

            elif kind == MG_OP_CONCAT:
                eb = _mg_dtype_itemsize(int(nd.mg_dtype))
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_CONCAT,
                    in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1])],
                    out_slots=[_ensure_slot(nd.outputs[0])],
                    u=[int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), eb],
                ))

            elif kind == MG_OP_TRANSPOSE:
                eb = int(nd.u[3]) if int(nd.u[3]) > 0 else _mg_dtype_itemsize(int(nd.mg_dtype))
                bt = int(nd.u[4]) if int(nd.u[4]) > 0 else 1
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_TRANSPOSE,
                    in_slots=[_ensure_slot(nd.inputs[0])],
                    out_slots=[_ensure_slot(nd.outputs[0])],
                    u=[int(nd.u[0]), int(nd.u[1]), max(1, int(nd.u[2])), eb, bt],
                ))

            elif kind == MG_OP_ZERO_F32:
                eb = _mg_dtype_itemsize(int(nd.mg_dtype))
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_ZERO_F32,
                    out_slots=[_ensure_slot(nd.outputs[0])],
                    u=[int(nd.u[0]), eb],
                ))

            elif kind == MG_OP_ALLREDUCE:
                if self.world_size > 1:
                    raise UnsupportedMeshIROpError(
                        f"Node #{idx} MG_OP_ALLREDUCE with world_size={self.world_size} > 1 requires collective lowering"
                    )
                numel = int(nd.u[1]) * max(1, int(nd.u[2]))
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_ELEMENTWISE,
                    flags=1 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0,
                    in_slots=[_ensure_slot(nd.inputs[0])],
                    out_slots=[_ensure_slot(nd.outputs[0])],
                    u=[numel, SM120_EW_COPY, 0, 0],
                ))

            elif kind == MG_OP_DRAFT_GATHER_GQA_FWD:
                nb, blk, h_q, h_kv, d, k_ctx = (int(nd.u[k]) for k in range(6))
                if d not in _SUPPORTED_HEAD_DIMS:
                    raise UnsupportedMeshIROpError(f"Node #{idx} unsupported gather-GQA head_dim={d}")
                fb_nm = nd.inputs[7] if len(nd.inputs) > 7 else None
                fb_3d = fb_nm is not None and fb_nm in vals and len(vals[fb_nm].shape) == 3
                flags = (1 if self._val_is_i64(nd.inputs[5]) else 0) | (2 if fb_3d else 0)
                lse_slot = (
                    _ensure_slot(nd.outputs[1])
                    if (len(nd.outputs) > 1 and nd.outputs[1] is not None)
                    else _alloc_arena_scratch_slot(f"__gqa_lse_{idx}", nb * blk * h_q * 4)
                )
                max_scratch = max(
                    max_scratch,
                    estimate_draft_gqa_fwd_scratch_bytes(nb, h_kv, h_q // max(1, h_kv), blk, k_ctx, d),
                )
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD,
                    flags=flags,
                    in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(8)],
                    out_slots=[_ensure_slot(nd.outputs[0]), lse_slot],
                    u=[nb, blk, h_q, h_kv, d, k_ctx, int(attrs.get("k_base", 0)), int(nd.u[7])],
                    f=[float(nd.f[0]) if nd.f and float(nd.f[0]) > 0.0 else (d**-0.5)],
                ))

            elif kind == MG_OP_LM_HEAD_TOPK_CE_BWD or "chunked_online_lse" in attrs:
                if "chunked_online_lse" in attrs:
                    lc: ChunkedOnlineLSEContract = attrs["chunked_online_lse"]
                    validate_library_compute_atom(lc.compute_atom)
                    N, D, V, K_top = int(lc.N), int(lc.D), int(lc.V), int(lc.K_top)
                    softcap = float(lc.softcap)
                else:
                    N, D, V, K_top = int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), int(nd.u[3])
                    softcap = float(attrs.get("softcap", nd.f[0] if nd.f else 30.0))
                tids_i64 = 1 if self._val_is_i64(nd.inputs[2] if len(nd.inputs) > 2 else None) else 0
                max_scratch = max(max_scratch, estimate_lm_head_topk_ce_scratch_bytes(N, D, V))
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD,
                    flags=tids_i64,
                    in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(5)],
                    out_slots=[_ensure_slot(nd.outputs[k] if k < len(nd.outputs) else None) for k in range(3)],
                    u=[N, D, V, K_top],
                    f=[softcap],
                ))

            elif kind == MG_OP_OPT_ADAMW or ("state_update" in attrs and attrs["state_update"].op_kind == "adamw"):
                if "state_update" in attrs:
                    su: StateUpdateContract = attrs["state_update"]
                    validate_library_compute_atom(su.compute_atom)
                    validate_library_compute_atom(su.moments_atom)
                    numel = int(su.numel)
                    mom_bf16 = 1 if su.moments_atom == TensorAtom.BF16 else 0
                    zero_g = 1 if su.zero_grad_after else 0
                    fp_vals = [
                        float(su.max_grad_norm), float(su.lr), float(su.beta1), float(su.beta2),
                        float(su.eps), float(su.weight_decay), 1.0, 1.0,
                    ]
                else:
                    numel = int(nd.u[0])
                    mom_bf16 = 0 if self._val_is_f32(nd.inputs[2] if len(nd.inputs) > 2 else None) else 1
                    zero_g = 1 if attrs.get("zero_grad_after", False) else 0
                    fp_vals = [
                        float(attrs.get("max_grad_norm", 0.0)),
                        float(attrs.get("lr", 1e-4)),
                        float(nd.f[0]) if len(nd.f) > 0 and nd.f[0] != 0.0 else float(attrs.get("beta1", 0.9)),
                        float(nd.f[1]) if len(nd.f) > 1 and nd.f[1] != 0.0 else float(attrs.get("beta2", 0.95)),
                        float(nd.f[2]) if len(nd.f) > 2 and nd.f[2] != 0.0 else float(attrs.get("eps", 1e-8)),
                        float(nd.f[3]) if len(nd.f) > 3 else float(attrs.get("weight_decay", 0.01)),
                        float(attrs.get("bc1_inv", 1.0)),
                        float(attrs.get("bc2_inv", 1.0)),
                    ]
                foff = len(aux_f32)
                aux_f32.extend(fp_vals)
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_OPT_ADAMW,
                    in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(5)],
                    out_slots=[_ensure_slot(nd.outputs[k] if k < len(nd.outputs) else None) for k in range(3)],
                    u=[numel, mom_bf16, zero_g, 0, foff],
                ))

            elif kind == MG_OP_OPT_MUON_NS or (
                "state_update" in attrs and attrs["state_update"].op_kind in ("muon_ns", "muon_mom_prep")
            ):
                if "state_update" in attrs:
                    su_m: StateUpdateContract = attrs["state_update"]
                    validate_library_compute_atom(su_m.compute_atom)
                    rows, cols = int(su_m.rows), int(su_m.cols)
                    steps = int(su_m.ns_steps)
                    nest = 1 if su_m.nesterov else 0
                    zero_g = 1 if su_m.zero_grad_after else 0
                    use_fp8 = 1 if su_m.compute_atom == TensorAtom.FP8_E4M3 else 0
                    is_polar_only = len(nd.inputs) < 3 or nd.inputs[2] is None
                    fp_vals = [
                        float(su_m.lr), float(su_m.momentum), float(su_m.weight_decay),
                        float(su_m.rms_scale), float(su_m.max_grad_norm), float(su_m.eps),
                    ]
                else:
                    p_v = vals.get(nd.inputs[0] or "")
                    rows = int(p_v.shape[0]) if (p_v is not None and len(p_v.shape) >= 2) else int(nd.u[0])
                    cols = int(p_v.shape[1]) if (p_v is not None and len(p_v.shape) >= 2) else int(nd.u[1])
                    steps = int(attrs.get("steps", 3))
                    nest = 1 if attrs.get("nesterov", True) else 0
                    zero_g = 1 if attrs.get("zero_grad_after", False) else 0
                    use_fp8 = 1 if attrs.get("compute_dtype") == "FP8_E4M3" or attrs.get("use_fp8", False) else 0
                    is_polar_only = len(nd.inputs) < 3 or nd.inputs[2] is None
                    fp_vals = [
                        float(attrs.get("lr", 0.02)), float(attrs.get("momentum", 0.95)),
                        float(attrs.get("weight_decay", 0.01)), float(attrs.get("rms_scale", 0.0)),
                        float(attrs.get("max_grad_norm", 0.0)), float(attrs.get("eps", 1e-7)),
                    ]
                max_scratch = max(max_scratch, estimate_muon_ns_scratch_bytes(rows, cols))
                foff = len(aux_f32)
                aux_f32.extend(fp_vals)
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_OPT_MUON_NS,
                    flags=1 if is_polar_only else 0,
                    in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(4)],
                    out_slots=[_ensure_slot(nd.outputs[0]) if nd.outputs else -1],
                    u=[rows, cols, steps, nest, zero_g, use_fp8, foff],
                    f=[fp_vals[5]],
                ))

            else:
                raise UnsupportedMeshIROpError(
                    f"Cannot lower MeshIRGraph node #{idx} (kind={nd.kind}, attrs={sorted(attrs.keys())}) "
                    "to native SM120 Sm120OpDesc: zero fallbacks allowed."
                )

        # Emit any trailing native copies for non-full-alias / passthrough outputs
        for src_nm, dst_sid, numel, is_f32 in trailing_copies:
            descs.append(_make_op_desc(
                SM120_GRAPH_OP_ELEMENTWISE,
                flags=1 if is_f32 else 0,
                in_slots=[_ensure_slot(src_nm)],
                out_slots=[dst_sid],
                u=[numel, SM120_EW_COPY, 0, 0],
            ))

        self.op_descs = tuple(descs)
        self.slot_names = tuple(slot_names)
        self.slot_bytes = tuple(slot_bytes)
        self.slot_alias_base = tuple(slot_alias_base)
        self.slot_alias_offset = tuple(slot_alias_offset)
        self.aux_i64 = tuple(aux_i64)
        self.aux_f32 = tuple(aux_f32)
        self.num_slots = len(slot_names)
        self.scratch_bytes = _align_up(max_scratch) if max_scratch > 0 else 0
        self.arena_bytes = sum(
            max(_ARENA_ALIGN_BYTES, _align_up(self.slot_bytes[s]))
            for s in range(self.num_io, self.num_slots)
            if self.slot_alias_base[s] < 0
        )

    def _ensure_native_handle(self, device: torch.device) -> None:
        if self._handle != 0 and self._device == device:
            return
        if self._handle != 0:
            self.close()
        lib = load_sm120_ops_lib()
        fa4_tbl = None
        if self._needs_fa4:
            fa4_lib = load_sm120_einsum_lib()
            def _sym_ptr(sym: str) -> int:
                return int(ctypes.cast(getattr(fa4_lib, sym), ctypes.c_void_p).value or 0)
            fa4_tbl = Sm120Fa4FnTable(
                fa4_bf16=_sym_ptr("sm120_launch_fa4_bf16"),
                fa4_fp8=_sym_ptr("sm120_launch_fa4_fp8"),
                fa4_fp8_full=_sym_ptr("sm120_launch_fa4_fp8_full"),
                fa4_i8=_sym_ptr("sm120_launch_fa4_i8"),
                fa4_mixed_nvfp4=_sym_ptr("sm120_launch_fa4_mixed_bf16_nvfp4"),
                einsum_mixed_nvfp4=_sym_ptr("sm120_launch_einsum_mixed_bf16_nvfp4"),
            )

        n_ops = len(self.op_descs)
        ops_arr = (Sm120OpDesc * max(1, n_ops))(*self.op_descs) if n_ops > 0 else None
        sb_arr = (ctypes.c_int64 * max(1, self.num_slots))(*self.slot_bytes) if self.num_slots > 0 else None
        ab_arr = (ctypes.c_int32 * max(1, self.num_slots))(*self.slot_alias_base) if self.num_slots > 0 else None
        ao_arr = (ctypes.c_int64 * max(1, self.num_slots))(*self.slot_alias_offset) if self.num_slots > 0 else None
        ai_arr = (ctypes.c_int64 * len(self.aux_i64))(*self.aux_i64) if self.aux_i64 else None
        af_arr = (ctypes.c_float * len(self.aux_f32))(*self.aux_f32) if self.aux_f32 else None

        with torch.cuda.device(device):
            handle = lib.sm120_graph_create(
                ctypes.byref(ops_arr) if ops_arr is not None else None,
                n_ops,
                ctypes.byref(sb_arr) if sb_arr is not None else None,
                self.num_slots,
                self.num_io,
                ctypes.byref(ab_arr) if ab_arr is not None else None,
                ctypes.byref(ao_arr) if ao_arr is not None else None,
                int(self.scratch_bytes),
                1 if self.use_cuda_graph else 0,
                ctypes.byref(fa4_tbl) if fa4_tbl is not None else None,
                ctypes.byref(ai_arr) if ai_arr is not None else None,
                len(self.aux_i64),
                ctypes.byref(af_arr) if af_arr is not None else None,
                len(self.aux_f32),
            )
        if not handle:
            raise RuntimeError(
                f"sm120_graph_create failed closed (num_ops={n_ops}, num_slots={self.num_slots}, "
                f"arena_bytes={self.arena_bytes}, scratch_bytes={self.scratch_bytes})"
            )
        self._lib = lib
        self._handle = int(handle)
        self._device = device
        self._io_ptrs_buf = (ctypes.c_void_p * max(1, self.num_io))()
        self._device_params = []
        self._out_bufs = []
        try:
            from .eager_guard import allow_compiler_frontend as _allow_fe
        except ImportError:
            import contextlib as _ctxlib
            _allow_fe = _ctxlib.nullcontext  # type: ignore[assignment]
        with _allow_fe("sm120_graph_static_io_bind"):
            for sid, nm in self._io_param_slots:
                pt = self.param_tensors[nm]
                if pt.device == device and pt.is_contiguous():
                    t_dev = pt
                else:
                    t_dev = pt.detach().to(device=device).contiguous()
                self._device_params.append((sid, t_dev, int(t_dev.data_ptr())))
                self._io_ptrs_buf[sid] = int(t_dev.data_ptr())
            for sid, _nm, sh, dt in self._io_output_specs:
                if sid < len(self.user_ph_names) or any(psid == sid for psid, _ in self._io_param_slots):
                    self._out_bufs.append(torch.empty((0,), dtype=dt, device=device))
                else:
                    buf = torch.empty(sh, dtype=dt, device=device)
                    self._out_bufs.append(buf)
                    self._io_ptrs_buf[sid] = int(buf.data_ptr())

    @property
    def is_cuda_graph_captured(self) -> bool:
        if self._lib is None or self._handle == 0:
            return False
        return bool(self._lib.sm120_graph_is_captured(ctypes.c_void_p(self._handle)))

    def capture(self, *sample_inputs: torch.Tensor) -> None:
        """Enable native C++ ``cudaGraphExec_t`` capture and run one capture+launch pass."""
        if not sample_inputs or not sample_inputs[0].is_cuda:
            raise RuntimeError("CUDA Graph capture requires CUDA input tensors")
        if not self.use_cuda_graph:
            self.use_cuda_graph = True
            self.close()
        _ = self(*sample_inputs)

    def __call__(self, *inputs: torch.Tensor) -> Any:
        if len(inputs) != len(self.user_ph_names):
            raise ValueError(
                f"CompiledSM120MeshGraph expected {len(self.user_ph_names)} user inputs "
                f"({self.user_ph_names}), got {len(inputs)}"
            )
        dev = inputs[0].device if inputs else (
            next(iter(self.param_tensors.values())).device if self.param_tensors else torch.device("cuda")
        )
        if dev.type != "cuda":
            raise RuntimeError(
                f"CompiledSM120MeshGraph requires CUDA tensors (zero CPU/PyTorch fallbacks allowed); got {dev}"
            )
        self._ensure_native_handle(dev)
        assert self._lib is not None and self._handle != 0

        keep_contig: list[torch.Tensor] = []
        for i, t in enumerate(inputs):
            if not t.is_contiguous():
                t = t.contiguous()
                keep_contig.append(t)
            self._io_ptrs_buf[i] = int(t.data_ptr())

        rc = self._lib.sm120_graph_run(
            ctypes.c_void_p(self._handle),
            ctypes.byref(self._io_ptrs_buf),
            self.num_io,
            ctypes.c_void_p(_current_cuda_stream_ptr(dev)),
        )
        _ = keep_contig
        _check_cuda_rc(rc, "sm120_graph_run")

        outs: list[torch.Tensor] = []
        for idx, (sid, _nm, sh, _dt) in enumerate(self._io_output_specs):
            if sid < len(self.user_ph_names):
                outs.append(inputs[sid].view(sh) if sh else inputs[sid])
            else:
                param_hit = next((pt for psid, pt, _ in self._device_params if psid == sid), None)
                if param_hit is not None:
                    outs.append(param_hit.view(sh) if sh else param_hit)
                else:
                    outs.append(self._out_bufs[idx])
        return outs[0] if len(outs) == 1 else tuple(outs)

    def close(self) -> None:
        lib = getattr(self, "_lib", None)
        handle = getattr(self, "_handle", 0)
        if lib is not None and handle != 0:
            try:
                lib.sm120_graph_destroy(ctypes.c_void_p(handle))
            except Exception:
                pass
        self._handle = 0
        self._device = None
        if hasattr(self, "_device_params"):
            self._device_params.clear()
        if hasattr(self, "_out_bufs"):
            self._out_bufs.clear()
        self._io_ptrs_buf = None

    def __del__(self) -> None:
        self.close()


CompiledSM120EinsumGraph = CompiledSM120MeshGraph


@dataclass
class CompiledSM120DraftStep:
    """Zero-Triton SM120 compiled step for factorized draft serving & training."""

    backbone: Any
    lm_head_weight: torch.Tensor
    d2t: torch.Tensor | None = None
    packed_sass_lm_head: Any = None
    softcap: float = 30.0
    mask_mode: int = DRAFT_MASK_PARALLEL
    sub_block_size: int = 1
    workspace: SM120DraftWorkspaceManager | None = None

    def __post_init__(self) -> None:
        self.mask_mode = parse_draft_mask_mode(self.mask_mode)
        if self.workspace is None:
            self.workspace = SM120DraftWorkspaceManager("compiled_sm120_draft_step")
        if self.d2t is not None and self.d2t.numel() > 0:
            self._effective_weight = self.lm_head_weight.index_select(
                0, self.d2t.to(device=self.lm_head_weight.device, dtype=torch.long)
            ).contiguous()
        else:
            self._effective_weight = self.lm_head_weight.to(torch.bfloat16).contiguous()

    @property
    def effective_vocab_size(self) -> int:
        return int(self._effective_weight.shape[0])

    def preallocate_workspaces(
        self, *, nb: int, blk: int, h_q: int, h_kv: int, head_dim: int, k_ctx: int,
        hidden_dim: int, device: torch.device | None = None,
    ) -> dict[str, ScopedWorkspacePlan]:
        assert self.workspace is not None
        g = h_q // h_kv
        return self.workspace.preallocate(
            device=device or self._effective_weight.device,
            gqa_fwd_bytes=estimate_draft_gqa_fwd_scratch_bytes(nb, h_kv, g, blk, k_ctx, head_dim),
            gqa_bwd_bytes=estimate_draft_gqa_bwd_scratch_bytes(nb, h_kv, g, blk, k_ctx, head_dim),
            lm_head_bytes=estimate_lm_head_topk_ce_scratch_bytes(nb * blk, hidden_dim, self.effective_vocab_size),
        )

    def serve_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.packed_sass_lm_head is not None:
            from .sm120_lm_head_sass import run_lm_head_block_split
            return run_lm_head_block_split(hidden, self.packed_sass_lm_head, softcap=float(self.softcap))
        logits = torch.matmul(hidden.to(torch.bfloat16), self._effective_weight.t())
        return float(self.softcap) * torch.tanh(logits.float() / float(self.softcap)) if self.softcap > 0.0 else logits

    def gather_gqa(
        self, q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
        k_draft: torch.Tensor, v_draft: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
        far_bias: torch.Tensor | None = None, *, k_base: int = 0, scale: float | None = None,
    ) -> torch.Tensor:
        return draft_gather_gqa(
            q, k_pool, v_pool, k_draft, v_draft, ctx_idx, ctx_valid, far_bias=far_bias,
            k_base=k_base, scale=scale, mask_mode=self.mask_mode, sub_block_size=self.sub_block_size,
        )

    def train_loss_and_d_hidden(
        self, hidden: torch.Tensor, tids: torch.Tensor, tprobs: torch.Tensor, row_w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tok_ce, d_h = lm_head_topk_ce_bwd(
            hidden, self._effective_weight, tids, tprobs, row_w, softcap=float(self.softcap), workspace=self.workspace
        )
        return tok_ce, d_h

    def train_step(
        self, *backbone_args: Any, tids: torch.Tensor, tprobs: torch.Tensor, row_w: torch.Tensor, **backbone_kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.train_loss_and_d_hidden(self.backbone(*backbone_args, **backbone_kwargs), tids, tprobs, row_w)


@dataclass
class CompiledFactorizedDraftCUDA:
    """SM120 compiled factorized draft step lowered via ``fx_cuda_sass`` + ``libsm120_einsum_ops.so``."""

    cfg: Any
    graph_module: torch.fx.GraphModule
    report: Any
    workspace: SM120DraftWorkspaceManager
    compile_bwd: bool = True
    weight_loader: Callable[[str], torch.Tensor] | None = None
    use_cuda_graph: bool = False
    _cg: Any = None
    _cg_in_bufs: tuple[torch.Tensor, ...] = ()
    _cg_out: Any = None
    _cg_sig: tuple[tuple[tuple[int, ...], torch.dtype, torch.device], ...] = ()

    def preallocate_workspaces(self, device: torch.device) -> dict[str, ScopedWorkspacePlan]:
        nb, blk = int(getattr(self.cfg, "num_blocks", 1)), int(getattr(self.cfg, "block_size", 8))
        h_q, h_kv = int(getattr(self.cfg, "num_heads", 8)), int(getattr(self.cfg, "num_kv_heads", 4))
        d, k_ctx = int(getattr(self.cfg, "head_dim", 64)), int(getattr(self.cfg, "k_ctx", 32))
        hidden, vocab = int(getattr(self.cfg, "hidden_size", 512)), int(getattr(self.cfg, "vocab_size", 16384))
        g = max(1, h_q // max(1, h_kv))
        return self.workspace.preallocate(
            device=device,
            gqa_fwd_bytes=estimate_draft_gqa_fwd_scratch_bytes(nb, h_kv, g, blk, k_ctx, d),
            gqa_bwd_bytes=estimate_draft_gqa_bwd_scratch_bytes(nb, h_kv, g, blk, k_ctx, d),
            lm_head_bytes=estimate_lm_head_topk_ce_scratch_bytes(nb * blk, hidden, vocab),
        )

    def __call__(self, *args: torch.Tensor) -> Any:
        if self.use_cuda_graph and args and args[0].is_cuda:
            sig = tuple((tuple(t.shape), t.dtype, t.device) for t in args)
            if self._cg is None or sig != self._cg_sig:
                self.preallocate_workspaces(args[0].device)
                in_bufs = tuple(t.detach().clone() for t in args)
                _ = self.graph_module(*in_bufs)
                torch.cuda.synchronize(args[0].device)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    out = self.graph_module(*in_bufs)
                self._cg, self._cg_in_bufs, self._cg_out, self._cg_sig = cg, in_bufs, out, sig
            for dst, src in zip(self._cg_in_bufs, args):
                dst.copy_(src)
            self._cg.replay()
            return self._cg_out
        return self.graph_module(*args)


def compile_factorized_draft_cuda(
    cfg: Any,
    ep: Any,
    *,
    compile_bwd: bool = True,
    weight_loader: Callable[[str], torch.Tensor] | None = None,
    config: Any = None,
    use_cuda_graph: bool = False,
    **kwargs: Any,
) -> CompiledFactorizedDraftCUDA:
    """Compile an exported factorized draft ``ExportedProgram`` to SM120 SASS + ``libsm120_einsum_ops.so``."""
    _ = kwargs
    from .fx_cuda_sass import compile_fx_cuda_sass

    gm, report = compile_fx_cuda_sass(ep.graph_module, config=config)
    return CompiledFactorizedDraftCUDA(
        cfg=cfg,
        graph_module=gm,
        report=report,
        workspace=SM120DraftWorkspaceManager("factorized_draft_cuda"),
        compile_bwd=bool(compile_bwd),
        weight_loader=weight_loader,
        use_cuda_graph=bool(use_cuda_graph),
    )


__all__ = [
    "DRAFT_MASK_BLOCK_RECURRENT", "DRAFT_MASK_CAUSAL", "DRAFT_MASK_PARALLEL",
    "MG_OP_DRAFT_GATHER_GQA_BWD", "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", "MG_OP_DRAFT_GATHER_GQA_FWD",
    "MG_OP_LINEAR_DW", "MG_OP_LM_HEAD_TOPK_CE_BWD", "MG_OP_OPT_ADAMW", "MG_OP_OPT_MUON_NS", "MG_OP_ZERO_F32",
    "MUON_QUINTIC_COEFFS_5", "POLAR_EXPRESS_COEFFS_3", "POLAR_EXPRESS_COEFFS_5",
    "SM120_EW_ADD", "SM120_EW_ADD_CONST", "SM120_EW_ADD_SCALE", "SM120_EW_CAST_BF16_F32", "SM120_EW_CAST_F32_BF16",
    "SM120_EW_CLAMP", "SM120_EW_COPY", "SM120_EW_DIV", "SM120_EW_EXP", "SM120_EW_GELU", "SM120_EW_GELU_MUL",
    "SM120_EW_MUL", "SM120_EW_MUL_SLICE", "SM120_EW_NEG", "SM120_EW_RELU", "SM120_EW_RES_SCALE", "SM120_EW_RSQRT",
    "SM120_EW_RSUB_CONST", "SM120_EW_SCALE", "SM120_EW_SIGMOID", "SM120_EW_SILU", "SM120_EW_SILU_MUL",
    "SM120_EW_SOFTCAP", "SM120_EW_SUB", "SM120_EW_TANH",
    "SM120_GRAPH_OP_CONCAT", "SM120_GRAPH_OP_CROSSING_SUM_NORM", "SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD",
    "SM120_GRAPH_OP_EINSUM", "SM120_GRAPH_OP_EINSUM_FP8", "SM120_GRAPH_OP_ELEMENTWISE",
    "SM120_GRAPH_OP_EMBEDDING", "SM120_GRAPH_OP_FA4_BF16", "SM120_GRAPH_OP_GATE_UP_ACT",
    "SM120_GRAPH_OP_GATHER_ROWS", "SM120_GRAPH_OP_HEAD_NORM_ROPE", "SM120_GRAPH_OP_LINEAR",
    "SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD", "SM120_GRAPH_OP_OPT_ADAMW", "SM120_GRAPH_OP_OPT_MUON_NS",
    "SM120_GRAPH_OP_RMS_NORM", "SM120_GRAPH_OP_TRANSPOSE", "SM120_GRAPH_OP_ZERO_F32",
    "CompiledFactorizedDraftCUDA", "CompiledSM120DraftStep", "CompiledSM120EinsumGraph", "CompiledSM120MeshGraph",
    "DraftGatherGQAAutograd", "LMHeadTopKCEAutograd",
    "SM120DraftWorkspaceManager", "SM120FusedAdamW", "SM120FusedMuonNS",
    "SM120PolarMuonOptimizer", "SM120WorkspaceManager", "Sm120OpDesc", "UnsupportedMeshIROpError",
    "compile_factorized_draft_cuda", "compile_sm120_draft_kernels_lib",
    "compile_sm120_einsum_fa4_lib", "compile_sm120_ops_lib",
    "draft_gather_gqa", "draft_gather_gqa_bwd", "draft_gather_gqa_fwd",
    "estimate_draft_gqa_bwd_scratch_bytes", "estimate_draft_gqa_fwd_scratch_bytes",
    "estimate_lm_head_topk_ce_scratch_bytes", "estimate_muon_ns_scratch_bytes",
    "get_default_draft_workspace", "is_sm120_draft_backend_available", "is_sm120_ops_backend_available",
    "kvshare_gather_gqa_sm120_bwd", "kvshare_gather_gqa_sm120_fwd",
    "lm_head_topk_ce", "lm_head_topk_ce_bwd",
    "load_sm120_draft_kernels_lib", "load_sm120_einsum_lib", "load_sm120_ops_lib",
    "opt_adamw_step", "opt_muon_ns_step", "parse_draft_mask_mode", "polyak_ema_multi_step",
    "quantize_nvfp4_blk16", "quantize_per_channel_vt_fp8", "quantize_per_row_fp8", "quantize_per_row_i8",
    "run_chunked_online_lse_sm120", "run_einsum_contract_sm120", "run_state_update_sm120", "run_streaming_softmax_sm120",
    "sm120_fused_adamw", "sm120_gather_gqa_bwd", "sm120_gather_gqa_fwd",
    "sm120_lm_head_topk_ce_bwd", "sm120_polar_express_bf16", "sm120_polar_express_ns",
]
