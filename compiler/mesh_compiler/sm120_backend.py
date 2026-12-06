# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Blackwell SM120 (sm_120a) Strictly-Library-Dtype Contract, FA4, Draft & Optimizer Backend.

Consumes the 4 generalized IR contracts from ``contract_ir.py``:
  1. ``TensorContract``           -> ``libsm120_contract_ops.so`` (3 roofline GEMM families:
                                     skinny Split-K, medium Split-K MMA, 128x128 3-stage BF16 &
                                     FP8_E4M3 MMA + native PO2-gauge BF16->FP8 + Polar-Express)
                                     & ``libsm120_fa4_ops.so`` (mixed BF16+NVFP4)
  2. ``StreamingSoftmaxContract`` -> ``libsm120_fa4_ops.so`` (dense FA4 BF16/Split-KV/FP8/INT8/NVFP4)
                                     & ``libsm120_contract_ops.so`` (indexed gather-GQA fwd/bwd)
  3. ``ChunkedOnlineLSEContract`` -> ``libsm120_contract_ops.so`` (3-stage 128x64 zero-[N,V] HBM top-K CE)
  4. ``StateUpdateContract``      -> ``libsm120_contract_ops.so`` (single-launch AdamW, Muon-NS,
                                     global grad-norm clip, Polyak EMA)

Strictly canonical library dtypes only (BF16, FP8_E4M3 with DYNAMIC_PO2_GAUGE, INT8_SYM,
NVFP4_E2M1, FP32), verified structurally by ``PassVerifyTypedDomains``.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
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
from .contract_ir import (
    ChunkedOnlineLSEContract,
    DualContractionActSpec,
    MixedTensorDomain,
    StateUpdateContract,
    StreamingSoftmaxContract,
    TensorAtom,
    TensorContract,
    select_streaming_softmax_schedule,
    validate_library_compute_atom,
)
from .fx_lower import (
    estimate_draft_gqa_bwd_scratch_bytes,
    estimate_draft_gqa_fwd_scratch_bytes,
    estimate_lm_head_topk_ce_scratch_bytes,
    estimate_muon_ns_scratch_bytes,
    parse_draft_mask_mode,
)

# Canonical IR opcodes, dtypes, and Native Whole-Graph Executor OpKinds (1..21 match sm120_graph_exec.cu)
_ir = lambda name, default: int(getattr(_numerics_ir, name, default))
MG_DTYPE_BF16, MG_DTYPE_F32, MG_DTYPE_I32, MG_DTYPE_U32 = _ir("MG_DTYPE_BF16", 0), _ir("MG_DTYPE_F32", 2), _ir("MG_DTYPE_I32", 3), _ir("MG_DTYPE_U32", 4)
MG_OP_EMBEDDING, MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH = _ir("MG_OP_EMBEDDING", 1), _ir("MG_OP_LINEAR", 2), _ir("MG_OP_LINEAR_PUBLISH", 3)
MG_OP_CROSSING_SUM_NORM, MG_OP_RMS_NORM, MG_OP_HEAD_NORM_ROPE = _ir("MG_OP_CROSSING_SUM_NORM", 4), _ir("MG_OP_RMS_NORM", 5), _ir("MG_OP_HEAD_NORM_ROPE", 6)
MG_OP_GATE_UP_ACT, MG_OP_ELEMENTWISE, MG_OP_ALLREDUCE, MG_OP_CONCAT = _ir("MG_OP_GATE_UP_ACT", 8), _ir("MG_OP_ELEMENTWISE", 10), _ir("MG_OP_ALLREDUCE", 12), _ir("MG_OP_CONCAT", 13)
MG_OP_LINEAR_DX, MG_OP_LINEAR_DW, MG_OP_ZERO_F32 = _ir("MG_OP_LINEAR_DX", 29), _ir("MG_OP_LINEAR_DW", 30), _ir("MG_OP_ZERO_F32", 42)
MG_OP_WCODEC_LINEAR = _ir("MG_OP_WCODEC_LINEAR", 67)
MG_OP_TRANSPOSE, MG_OP_GATHER_ROWS = _ir("MG_OP_TRANSPOSE", 100), _ir("MG_OP_GATHER_ROWS", 101)
MG_OP_DRAFT_GATHER_GQA_FWD, MG_OP_DRAFT_GATHER_GQA_BWD = _ir("MG_OP_DRAFT_GATHER_GQA_FWD", 115), _ir("MG_OP_DRAFT_GATHER_GQA_BWD", 116)
MG_OP_LM_HEAD_TOPK_CE_BWD, MG_OP_DRAFT_GATHER_GQA_BWD_CTX = _ir("MG_OP_LM_HEAD_TOPK_CE_BWD", 117), _ir("MG_OP_DRAFT_GATHER_GQA_BWD_CTX", 118)
MG_OP_OPT_ADAMW, MG_OP_OPT_MUON_NS, MG_OP_AIR_KERNEL = _ir("MG_OP_OPT_ADAMW", 119), _ir("MG_OP_OPT_MUON_NS", 125), _ir("MG_OP_AIR_KERNEL", 128)

from .abi_schema import (
    SM120_CU_FUNC_FLAG_BIND_SLOTS,
    SM120_CU_FUNC_MAX_PARAMS,
    SM120_EW_ADD,
    SM120_EW_ADD_CONST,
    SM120_EW_ADD_SCALE,
    SM120_EW_CAST_BF16_F32,
    SM120_EW_CAST_F32_BF16,
    SM120_EW_CLAMP,
    SM120_EW_COPY,
    SM120_EW_DIV,
    SM120_EW_EXP,
    SM120_EW_GELU,
    SM120_EW_GELU_MUL,
    SM120_EW_MUL,
    SM120_EW_MUL_SLICE,
    SM120_EW_NEG,
    SM120_EW_RELU,
    SM120_EW_RES_SCALE,
    SM120_EW_RSQRT,
    SM120_EW_RSUB_CONST,
    SM120_EW_SCALE,
    SM120_EW_SIGMOID,
    SM120_EW_SILU,
    SM120_EW_SILU_MUL,
    SM120_EW_SOFTCAP,
    SM120_EW_SUB,
    SM120_EW_TANH,
    SM120_GRAPH_OP_CONCAT,
    SM120_GRAPH_OP_CONTRACT,
    SM120_GRAPH_OP_CONTRACT_FP8,
    SM120_GRAPH_OP_CONTRACT_MIXED_NVFP4,
    SM120_GRAPH_OP_CROSSING_SUM_NORM,
    SM120_GRAPH_OP_CU_FUNCTION,
    SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD,
    SM120_GRAPH_OP_ELEMENTWISE,
    SM120_GRAPH_OP_EMBEDDING,
    SM120_GRAPH_OP_FA4_BF16,
    SM120_GRAPH_OP_FA4_TYPED,
    SM120_GRAPH_OP_GATE_UP_ACT,
    SM120_GRAPH_OP_GATHER_ROWS,
    SM120_GRAPH_OP_HEAD_NORM_ROPE,
    SM120_GRAPH_OP_LINEAR,
    SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD,
    SM120_GRAPH_OP_NIC_AWAIT_FOLD,
    SM120_GRAPH_OP_NIC_PUBLISH,
    SM120_GRAPH_OP_OPT_ADAMW,
    SM120_GRAPH_OP_OPT_MUON_NS,
    SM120_GRAPH_OP_PACK_DOMAIN,
    SM120_GRAPH_OP_RMS_NORM,
    SM120_GRAPH_OP_STREAM_JOIN,
    SM120_GRAPH_OP_TILE_AWAIT_FOLD,
    SM120_GRAPH_OP_TILE_PUBLISH,
    SM120_GRAPH_OP_TRANSPOSE,
    SM120_GRAPH_OP_ZERO_F32,
    SM120_TILE_IDX_CONTIG,
    Sm120CuFuncLaunchDesc,
    Sm120Fa4FnTable,
    Sm120OpDesc,
    pack_sm120_tile_flags,
    pack_sm120_tile_fold_op_flags,
    pack_sm120_tile_publish_op_flags,
    resolve_tile_monoid_op,
    resolve_tile_wire_codec,
)

_PACK_DOMAIN_CODE: dict[str, int] = {"quant_row_fp8": 0, "quant_col_vt_fp8": 1, "quant_row_i8": 2, "pack_mixed_bf16_nvfp4": 3, "quant_tensor_fp8": 4}


class UnsupportedMeshIROpError(RuntimeError):
    """Fail-closed compile-time error raised when a MeshIRGraph node cannot be lowered to SM120."""


assert ctypes.sizeof(Sm120OpDesc) == 136, f"Sm120OpDesc ABI mismatch: {ctypes.sizeof(Sm120OpDesc)}"
assert ctypes.sizeof(Sm120CuFuncLaunchDesc) == 48, f"Sm120CuFuncLaunchDesc ABI mismatch: {ctypes.sizeof(Sm120CuFuncLaunchDesc)}"

DRAFT_MASK_PARALLEL, DRAFT_MASK_CAUSAL, DRAFT_MASK_BLOCK_RECURRENT = 0, 1, 2
_ACT_KIND_MAP: dict[str, int] = {"": 0, "none": 0, "silu": 1, "gelu": 2, "relu": 3, "tanh": 4}
_FAR_BIAS_NONE, _FAR_BIAS_PER_HEAD_FULL, _FAR_BIAS_SHARED_TAIL = 0, 1, 2
_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 256, 512})
_ARENA_ALIGN_BYTES: int = 256
_ADAMW_BLOCK_ELEMS: int = 4096

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_FA4_CU_PATH = _CSRC_DIR / "sm120_fa4_ops.cu"
_OPS_CU_PATH = _CSRC_DIR / "sm120_contract_ops.cu"
_GRAPH_EXEC_CU_PATH = _CSRC_DIR / "sm120_graph_exec.cu"
_TILE_ABI_H_PATH = _CSRC_DIR / "sm120_tile_abi.h"
_CACHE_DIR = Path.home() / ".cache" / "mesh" / "sm120"

_LIB_LOCK = threading.Lock()
_FA4_LIB_CACHE: Optional[ctypes.CDLL] = None
_OPS_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_DEFAULT_OPS_LIB: Optional[ctypes.CDLL] = None


def _align_up(value: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    return 0 if value <= 0 else ((value + align - 1) // align) * align


def _find_nvcc(nvcc: str = "nvcc") -> str | None:
    if found := shutil.which(nvcc):
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.3/bin/nvcc", "/usr/local/cuda-13/bin/nvcc", "/usr/local/cuda-12/bin/nvcc"):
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
    return f"-gencode=arch=compute_{a[3:]},code={a}" if a.startswith("sm_") else (a if a.startswith("-gencode=") else f"-arch={a}")


# ============================================================================
# Native Libraries: libsm120_fa4_ops.so & libsm120_contract_ops.so
# ============================================================================


def _sources_sha256(sources: Sequence[Path], tag: str) -> str:
    h = hashlib.sha256(tag.encode("utf-8"))
    for p in sources:
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _build_cached_cuda_so(
    sources: Sequence[Path],
    lib_stem: str,
    tag: str,
    *,
    output_path: str | Path | None = None,
    arch: str = "sm_120a",
    nvcc: str = "nvcc",
    extra_flags: Sequence[str] = (),
    hash_deps: Sequence[Path] = (),
    force: bool = False,
) -> Path:
    for src in (*sources, *hash_deps):
        if not src.is_file():
            raise FileNotFoundError(f"Missing SM120 CUDA source: {src}")
    h = _sources_sha256((*sources, *hash_deps), tag)
    so_path = Path(output_path) if output_path is not None else (_CACHE_DIR / f"{lib_stem}_{h}.so")
    so_path.parent.mkdir(parents=True, exist_ok=True)
    if not force and so_path.is_file():
        return so_path
    nvcc_bin = _find_nvcc(nvcc)
    if nvcc_bin is None:
        raise RuntimeError(f"nvcc not found; {lib_stem} requires CUDA toolkit")
    tmp_so = so_path.parent / f".tmp_{os.getpid()}_{h}.so"
    cmd = [
        nvcc_bin, _resolve_gencode_flag(arch), "-O3", "--use_fast_math",
        *extra_flags, "--shared", "-Xcompiler", "-fPIC",
        *(str(s) for s in sources), "-o", str(tmp_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        names = " + ".join(s.name for s in sources)
        raise RuntimeError(f"nvcc {arch} build failed for {names}:\n{res.stderr}\n{res.stdout}")
    os.replace(tmp_so, so_path)
    return so_path


def _bind_symbols(lib: ctypes.CDLL, specs: dict[str, tuple[list[Any], Any]]) -> ctypes.CDLL:
    for name, (argtypes, restype) in specs.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = argtypes, restype
    return lib


def _bind_fa4_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, i64, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
    cip, i64p = ctypes.POINTER(ci), ctypes.POINTER(i64)
    return _bind_symbols(lib, {
        "sm120_launch_fa4_bf16": ([vp] * 5 + [ci] * 5 + [cip] + [i64p] * 4 + [i64] * 4 + [cf, cf, ci, ci, ci, vp], ci),
        "sm120_launch_fa4_fp8": ([vp] * 6 + [ci] * 5 + [cip] + [i64p] * 4 + [i64] * 4 + [cf, ci, ci, vp], ci),
        "sm120_launch_fa4_fp8_full": ([vp] * 7 + [ci] * 4 + [cf, ci, ci, vp], ci),
        "sm120_launch_fa4_i8": ([vp] * 6 + [ci] * 5 + [cip] + [i64p] * 4 + [i64] * 4 + [cf, ci, ci, vp], ci),
        "sm120_launch_fa4_mixed_bf16_nvfp4": ([vp] * 8 + [ci] * 6 + [cf, ci, ci, vp], ci),
        "sm120_launch_contract_mixed_bf16_nvfp4": ([vp] * 7 + [ci] * 4 + [cf, cf] + [ci] * 6 + [vp, i64, vp], ci),
    })


def _bind_ops_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, i32, i64, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int64, ctypes.c_float
    return _bind_symbols(lib, {
        "sm120_contract_gemm_scratch_bytes": ([i32] * 7, i64),
        "sm120_muon_ns_scratch_bytes": ([i32, i32], i64),
        "sm120_lm_head_topk_ce_bwd_scratch_bytes": ([i32, i32, i32], i64),
        "sm120_draft_gather_gqa_bwd_scratch_bytes": ([i32, i32, i32, i32], i64),
        "sm120_contract_gemm_bf16": ([vp] * 4 + [i32] * 4 + [i64] * 8 + [i32] * 3 + [cf] * 3 + [i32, vp], ci),
        "sm120_contract_gemm_bf16_ex": ([vp] * 4 + [i32] * 4 + [i64] * 8 + [i32] * 3 + [cf] * 3 + [i32, vp, i64, vp], ci),
        "sm120_contract_gemm_fp8_e4m3": ([vp] * 6 + [i32] * 3 + [i64] * 4 + [i32, cf, cf, vp], ci),
        "sm120_contract_gemm_fp8_e4m3_ex": ([vp] * 6 + [i32] * 3 + [i64] * 4 + [i32, cf, cf, cf, i32, vp, i64, vp], ci),
        "sm120_contract_gemm_fp8_e4m3_way": ([vp] * 6 + [i32] * 3 + [i64] * 4 + [i32, i32, cf, cf, cf, i32, vp, i64, vp], ci),
        "sm120_contract_gemm_bf16_to_fp8_e4m3": ([vp] * 4 + [i32] * 3 + [i64] * 4 + [i32] * 3 + [cf] * 3 + [i32, vp], ci),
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
    })


def compile_sm120_fa4_lib(
    output_path: str | Path | None = None,
    *, arch: str = "sm_120a", nvcc: str = "nvcc", maxrregcount: int = 168, force: bool = False,
) -> Path:
    """Compile ``csrc/sm120_fa4_ops.cu`` into ``libsm120_fa4_ops.so``."""
    return _build_cached_cuda_so(
        (_FA4_CU_PATH,), "libsm120_fa4_ops", f"{arch}:r{maxrregcount}",
        output_path=output_path, arch=arch, nvcc=nvcc,
        extra_flags=(f"-maxrregcount={int(maxrregcount)}", "-lcuda"), force=force,
    )


def load_sm120_fa4_lib(*, force_rebuild: bool = False, maxrregcount: int = 168) -> ctypes.CDLL:
    """Compile (cached by source sha256) and dlopen ``libsm120_fa4_ops.so``."""
    global _FA4_LIB_CACHE
    if _FA4_LIB_CACHE is not None and not force_rebuild:
        return _FA4_LIB_CACHE
    with _LIB_LOCK:
        if _FA4_LIB_CACHE is not None and not force_rebuild:
            return _FA4_LIB_CACHE
        env_lib = os.environ.get("SM120_FA4_OPS_LIB")
        so_path = Path(env_lib) if (env_lib and not force_rebuild and Path(env_lib).is_file()) else compile_sm120_fa4_lib(maxrregcount=maxrregcount, force=force_rebuild)
        _FA4_LIB_CACHE = _bind_fa4_symbols(ctypes.CDLL(str(so_path)))
        return _FA4_LIB_CACHE


def compile_sm120_ops_lib(
    output_path: str | Path | None = None, *, arch: str = "sm_120a", nvcc: str = "nvcc", force: bool = False,
) -> Path:
    """Compile ``csrc/sm120_contract_ops.cu`` + ``csrc/sm120_graph_exec.cu`` into ``libsm120_contract_ops.so``."""
    deps = (_TILE_ABI_H_PATH,) if _TILE_ABI_H_PATH.is_file() else ()
    return _build_cached_cuda_so(
        (_OPS_CU_PATH, _GRAPH_EXEC_CU_PATH), "libsm120_contract_ops", arch,
        output_path=output_path, arch=arch, nvcc=nvcc, extra_flags=("-lcuda",), hash_deps=deps, force=force,
    )


def _candidate_ops_lib_paths(lib_path: str | Path | None = None, arch: str = "sm_120a") -> tuple[Path, ...]:
    cands: list[Path] = [Path(lib_path)] if lib_path is not None else []
    for k in ("SM120_CONTRACT_OPS_LIB", "SM120_DRAFT_KERNELS_LIB"):
        if v := os.environ.get(k):
            cands.append(Path(v))
    if _OPS_CU_PATH.is_file() and _GRAPH_EXEC_CU_PATH.is_file():
        hash_srcs = (
            (_OPS_CU_PATH, _GRAPH_EXEC_CU_PATH, _TILE_ABI_H_PATH)
            if _TILE_ABI_H_PATH.is_file()
            else (_OPS_CU_PATH, _GRAPH_EXEC_CU_PATH)
        )
        cands.append(_CACHE_DIR / f"libsm120_contract_ops_{_sources_sha256(hash_srcs, arch)}.so")
    cands.extend((_CSRC_DIR / "libsm120_contract_ops.so", Path(__file__).resolve().parent / "libsm120_contract_ops.so", Path("/usr/local/lib/libsm120_contract_ops.so")))
    return tuple(cands)


def load_sm120_ops_lib(
    lib_path: str | Path | None = None, *, auto_compile: bool = True, force_rebuild: bool = False,
) -> ctypes.CDLL:
    """Locate (or JIT-compile once) and dlopen ``libsm120_contract_ops.so``."""
    global _DEFAULT_OPS_LIB
    if lib_path is None and _DEFAULT_OPS_LIB is not None and not force_rebuild:
        return _DEFAULT_OPS_LIB
    with _LIB_LOCK:
        if not force_rebuild:
            for cand in _candidate_ops_lib_paths(lib_path):
                resolved = cand.resolve()
                if resolved in _OPS_LIB_CACHE:
                    lib = _OPS_LIB_CACHE[resolved]
                elif resolved.is_file():
                    lib = _bind_ops_symbols(ctypes.CDLL(str(resolved)))
                    _OPS_LIB_CACHE[resolved] = lib
                else:
                    continue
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
    raise FileNotFoundError("Missing compiled SM120 ops library libsm120_contract_ops.so; build with `compile_sm120_ops_lib()`.")


def is_sm120_ops_backend_available(device: Any = None) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        dev = torch.device(device) if device is not None else torch.device("cuda")
        if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] < 8:
            return False
        load_sm120_ops_lib(auto_compile=True)
        return True
    except (OSError, RuntimeError, ImportError):
        return False


compile_sm120_draft_kernels_lib = compile_sm120_ops_lib
load_sm120_draft_kernels_lib = load_sm120_ops_lib
is_sm120_draft_backend_available = is_sm120_ops_backend_available


# ============================================================================
# Static Scratch Estimators (from fx_lower) & ScopedWorkspacePlan Manager
# ============================================================================


class SM120DraftWorkspaceManager:
    """Per-scope static ``ScopedWorkspacePlan`` scratch owner (CUDA-graph-safe)."""

    def __init__(self, scope_prefix: str = "sm120_contract") -> None:
        self._scope_prefix = scope_prefix
        self._owner = ScopedWorkspaceOwner()
        self._lock = threading.Lock()
        self._high_water: dict[str, int] = {}
        self._plans: dict[tuple[str, str], ScopedWorkspacePlan] = {}
        self._fast_cache: dict[tuple[int, int, str], tuple[torch.Tensor, int, int]] = {}

    def plan_for(self, scope_tag: str, required_bytes: int, *, device: torch.device) -> ScopedWorkspacePlan:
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
                scope_id=scope_id, stream_key=stream_key, capture_safe=True, total_bytes=hw,
                slots=(WorkspaceSlotSpec(slot_id=0, byte_offset=0, nbytes=hw, align=_ARENA_ALIGN_BYTES, value_names=(scope_id,), mem_scope=MemScope.TRANSIENT_ARENA),),
            )
            plan.validate()
            self._plans[key] = plan
            return plan

    def acquire_scratch(self, scope_tag: str, required_bytes: int, *, device: torch.device) -> tuple[torch.Tensor, ScopedWorkspacePlan]:
        plan = self.plan_for(scope_tag, required_bytes, device=device)
        return self._owner.acquire_buffer(plan, device=device, stream_key=plan.stream_key), plan

    def acquire_scratch_fast(self, scope_tag: str, required_bytes: int, *, device: torch.device, stream_ptr: int) -> tuple[int, int]:
        fkey = (0 if device.index is None else int(device.index), stream_ptr, scope_tag)
        hit = self._fast_cache.get(fkey)
        if hit is not None and hit[2] >= required_bytes:
            return hit[1], hit[2]
        buf, _ = self.acquire_scratch(scope_tag, required_bytes, device=device)
        ptr, nb = int(buf.data_ptr()), int(buf.numel())
        self._fast_cache[fkey] = (buf, ptr, nb)
        return ptr, nb

    def preallocate(
        self, *, device: torch.device, gqa_fwd_bytes: int = 0, gqa_bwd_bytes: int = 0, lm_head_bytes: int = 0, muon_ns_bytes: int = 0,
    ) -> dict[str, ScopedWorkspacePlan]:
        return {
            tag: self.acquire_scratch(tag, nb, device=device)[1]
            for tag, nb in (("gqa_fwd", gqa_fwd_bytes), ("gqa_bwd", gqa_bwd_bytes), ("lm_head", lm_head_bytes), ("muon_ns", muon_ns_bytes))
            if nb > 0
        }

    def release_all(self) -> None:
        self._owner.release()
        with self._lock:
            self._plans.clear()
            self._high_water.clear()
            self._fast_cache.clear()


SM120WorkspaceManager = SM120DraftWorkspaceManager
_DEFAULT_WORKSPACE = SM120DraftWorkspaceManager("sm120_contract_default")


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
    orig_shape, d = x.shape, x.shape[-1]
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
# CONTRACT 1: TensorContract & Polar-Express / Newton-Schulz Orthogonalization
# ============================================================================


_FP8_TMA_WAY_MAP: dict[tuple[int, int, int], int] = {
    (64, 64, 64): 0,
    (128, 64, 64): 1,
    (64, 128, 64): 2,
    (128, 128, 128): 3,
    (64, 256, 64): 4,
    (128, 128, 64): 5,
}
_FP8_TMA_PARETO_CACHE: dict[tuple[int, int, int, int, int], tuple[int, int]] = {}


def _extract_tile_plan_fields(tp: Any, plan: Any = None) -> tuple[int, int, int, int, int, str]:
    sel = (getattr(tp, "selected_plan", None) if tp is not None else None) or plan
    if sel is None:
        return 0, 0, 0, 0, 0, ""
    return (
        int(getattr(sel, "bm", 0) or 0),
        int(getattr(sel, "bn", 0) or 0),
        int(getattr(sel, "bk", 0) or 0),
        int(getattr(sel, "stages", 0) or 0),
        int(getattr(sel, "split_factor", 0) or 0),
        str(getattr(sel, "exec_mode", "") or "").strip().lower(),
    )


def _splitk_occupancy_scratch(out_f32: int, base: int, max_k: int, max_sk: int, *, is_gemv: bool, node_arch: Any = None) -> int:
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        node_arch = RTX_5090_NODE
    num_cus, scratch_cap = max(1, int(node_arch.total_cus)), int(node_arch.total_l2_bytes) // 3
    if max_k <= 1 or scratch_cap < out_f32 * 2:
        return 0
    sat_ctas, target_ctas = (2 * num_cus, 2 * num_cus) if is_gemv else (num_cus, (num_cus * 3 + 1) // 2)
    if base >= sat_ctas:
        return 0
    eff_sk = min(max_sk, scratch_cap // out_f32, max_k, (target_ctas + base - 1) // base)
    return _align_up(eff_sk * out_f32) if eff_sk > 1 else 0


def _estimate_mixed_nvfp4_splitk_scratch(
    m: int, n: int, k_bf16: int, k_fp4: int, bm: int, bn: int, sk: int, is_gemv: bool, *, node_arch: Any = None,
) -> int:
    if m <= 0 or n <= 0 or (k_bf16 <= 0 and k_fp4 <= 0):
        return 0
    out_f32 = m * n * 4
    max_k = max(1, (k_fp4 + 1023) // 1024, (k_bf16 + 255) // 256) if is_gemv else max(1, (k_fp4 + 127) // 128, (k_bf16 + 31) // 32)
    if sk > 1:
        eff_sk = min(16 if is_gemv else sk, sk, max_k)
        return _align_up(eff_sk * out_f32) if eff_sk > 1 else 0
    tb_m, tb_n = (bm if bm > 0 else 64), (bn if bn > 0 else 64)
    base = (n + 7) // 8 if is_gemv else ((m + tb_m - 1) // tb_m) * ((n + tb_n - 1) // tb_n)
    return _splitk_occupancy_scratch(out_f32, base, max_k, 16 if is_gemv else 8, is_gemv=is_gemv, node_arch=node_arch)


def _estimate_fp8_splitk_scratch(
    m: int, n: int, k: int, sym: int, bm: int, bn: int, bk: int, sk: int, is_gemv: bool, *, node_arch: Any = None,
) -> int:
    if sym or m <= 0 or n <= 0 or k <= 0:
        return 0
    out_f32, eff_bk = m * n * 4, 512 if is_gemv else (bk if bk > 0 else 64)
    max_k = max(1, (k + eff_bk - 1) // eff_bk)
    if sk > 1:
        eff_sk = min(sk, max_k)
        return _align_up(eff_sk * out_f32) if eff_sk > 1 else 0
    tb_m, tb_n = (bm if bm > 0 else 64), (bn if bn > 0 else 64)
    base = (n + 7) // 8 if is_gemv else ((m + tb_m - 1) // tb_m) * ((n + tb_n - 1) // tb_n)
    return _splitk_occupancy_scratch(out_f32, base, max_k, 16 if is_gemv else 8, is_gemv=is_gemv, node_arch=node_arch)


POLAR_EXPRESS_COEFFS_3: tuple[tuple[float, float, float], ...] = (
    (7.49282252, -20.91639868, 15.03421161), (3.81528045, -3.12256096, 0.67222959), (2.69008443, -2.00605884, 0.45810482),
)
POLAR_EXPRESS_COEFFS_5: tuple[tuple[float, float, float], ...] = (
    (7.49282252, -20.91639868, 15.03421161), (4.11994231, -3.47715443, 0.75562985),
    (3.21602224, -2.42973236, 0.50975850), (2.19904298, -1.55580524, 0.39519118), (1.89016945, -1.27176970, 0.38158923),
)
MUON_QUINTIC_COEFFS_5: tuple[tuple[float, float, float], ...] = ((3.4445, -4.7750, 2.0315),) * 5


def _resolve_ns_coeffs_ctypes(steps: int, coeffs: Any = None, mode: str = "polar_express") -> tuple[Any, int]:
    if steps <= 0 or steps > 16:
        raise ValueError(f"steps must be in [1, 16], got {steps}")
    if coeffs is not None:
        flat = [float(v) for a, b, c in coeffs for v in (a, b, c)]
        if len(flat) != 3 * steps:
            raise ValueError(f"Expected {steps} (a, b, c) triples, got {len(flat) // 3}")
        arr = (ctypes.c_float * len(flat))(*flat)
        return arr, ctypes.addressof(arr)
    mode_l = str(mode).strip().lower()
    if mode_l in ("polar_express", "pe", "default") and steps in (3, 5):
        return None, 0
    if mode_l not in ("polar_express", "pe", "default", "muon", "muon_quintic", "quintic"):
        raise ValueError(f"Unsupported Newton-Schulz mode={mode!r}")
    flat = [float(v) for _ in range(steps) for v in (3.4445, -4.7750, 2.0315)]
    arr = (ctypes.c_float * len(flat))(*flat)
    return arr, ctypes.addressof(arr)


def sm120_polar_express_bf16(
    g: torch.Tensor, *, steps: int = 3, coeffs: Any = None, mode: str = "polar_express",
    eps: float = 1e-7, use_fp8: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
) -> torch.Tensor:
    """Strictly library-dtype (BF16 or FP8_E4M3 PO2-gauge MMA) Polar-Express orthogonalization."""
    if g.ndim != 2 or not g.is_cuda:
        raise ValueError(f"Expected 2D CUDA tensor, got shape={tuple(g.shape)} device={g.device}")
    g_b = g if (g.dtype == torch.bfloat16 and g.is_contiguous()) else g.to(torch.bfloat16).contiguous()
    rows, cols = int(g_b.shape[0]), int(g_b.shape[1])
    out = torch.empty_like(g_b)
    if rows <= 0 or cols <= 0:
        return out
    ws, lib, st = workspace or _DEFAULT_WORKSPACE, load_sm120_ops_lib(), _current_cuda_stream_ptr(g_b.device)
    sp, sb = ws.acquire_scratch_fast("muon_ns", int(lib.sm120_muon_ns_scratch_bytes(rows, cols)), device=g_b.device, stream_ptr=st)
    c_arr, c_ptr = _resolve_ns_coeffs_ctypes(int(steps), coeffs=coeffs, mode=mode)
    rc = lib.sm120_polar_express_bf16(g_b.data_ptr(), out.data_ptr(), sp, sb, rows, cols, int(steps), c_ptr, float(eps), 1 if use_fp8 else 0, st)
    _ = c_arr
    _check_cuda_rc(rc, "sm120_polar_express_bf16")
    return out


sm120_polar_express_ns = sm120_polar_express_bf16


def opt_muon_ns_step(
    param: torch.Tensor, grad: torch.Tensor, momentum_buf: torch.Tensor, grad_norm_sq: torch.Tensor | None = None,
    *, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.01, steps: int = 3,
    rms_scale: float = 0.0, max_grad_norm: float = 0.0, eps: float = 1e-7, nesterov: bool = True,
    mode: str = "polar_express", coeffs: Any = None, zero_grad_after: bool = False,
    use_fp8: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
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
    ws, lib, st = workspace or _DEFAULT_WORKSPACE, load_sm120_ops_lib(), _current_cuda_stream_ptr(param.device)
    sp, sb = ws.acquire_scratch_fast("muon_ns", int(lib.sm120_muon_ns_scratch_bytes(rows, cols)), device=param.device, stream_ptr=st)
    gnsq_ptr = int(grad_norm_sq.data_ptr()) if (grad_norm_sq is not None and grad_norm_sq.numel() > 0) else 0
    eff_gn = float(max_grad_norm) if (gnsq_ptr != 0 and max_grad_norm > 0.0) else 0.0
    c_arr, c_ptr = _resolve_ns_coeffs_ctypes(int(steps), coeffs=coeffs, mode=mode)
    rc = lib.sm120_fused_muon_ns_step_bf16(
        param.data_ptr(), grad.data_ptr(), momentum_buf.data_ptr(), gnsq_ptr, sp, sb, rows, cols,
        int(steps), c_ptr, float(lr), float(momentum), float(weight_decay), float(rms_scale), eff_gn, float(eps),
        1 if nesterov else 0, 1 if zero_grad_after else 0, 1 if use_fp8 else 0, st,
    )
    _ = c_arr
    _check_cuda_rc(rc, "sm120_fused_muon_ns_step_bf16")


# ============================================================================
# CONTRACT 2: StreamingSoftmaxContract (Dense FA4 + Indexed Gather-GQA)
# ============================================================================


def _make_batch_ctypes(sc: StreamingSoftmaxContract):
    ndim = len(sc.batch_dims)
    return (
        ndim,
        (ctypes.c_int * 4)(*list(sc.batch_dims) + [1] * (4 - ndim)),
        (ctypes.c_int64 * 4)(*list(sc.batch_strides_q) + [0] * (4 - ndim)),
        (ctypes.c_int64 * 4)(*list(sc.batch_strides_k) + [0] * (4 - ndim)),
        (ctypes.c_int64 * 4)(*list(sc.batch_strides_v) + [0] * (4 - ndim)),
        (ctypes.c_int64 * 4)(*list(sc.batch_strides_o) + [0] * (4 - ndim)),
    )


def _prepare_far_bias(far_bias: torch.Tensor | None, nb: int, h_q: int, k_ctx: int, k_base: int) -> tuple[torch.Tensor | None, int, int, int, int, int]:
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


def _prep_gqa_common(
    k_pool: torch.Tensor, v_pool: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None, nb: int, h_q: int, k_base: int, d: int,
):
    if d not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(f"SM120 draft gather-GQA supports head_dim in {sorted(_SUPPORTED_HEAD_DIMS)}, got {d}")
    if k_pool.stride(-1) != 1 or v_pool.stride(-1) != 1:
        k_pool, v_pool = k_pool.contiguous(), v_pool.contiguous()
    k_pool = k_pool if k_pool.dtype == torch.bfloat16 else k_pool.to(torch.bfloat16)
    v_pool = v_pool if v_pool.dtype == torch.bfloat16 else v_pool.to(torch.bfloat16)
    ctx_idx = (ctx_idx if ctx_idx.dtype in (torch.int32, torch.int64) else ctx_idx.to(torch.int64)).contiguous()
    ctx_valid = (ctx_valid if ctx_valid.dtype == torch.uint8 else ctx_valid.to(torch.uint8)).contiguous()
    k_ctx = int(ctx_idx.shape[1])
    fb_info = _prepare_far_bias(far_bias, nb, h_q, k_ctx, k_base)
    return k_pool, v_pool, ctx_idx, ctx_valid, k_ctx, fb_info


def _launch_gather_gqa_fwd_strided(
    *, q: torch.Tensor, q_strides: tuple[int, int, int, int],
    k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_draft: torch.Tensor, kd_strides: tuple[int, int, int],
    v_draft: torch.Tensor, vd_strides: tuple[int, int, int],
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
    out: torch.Tensor, o_strides: tuple[int, int, int, int],
    lse: torch.Tensor, lse_strides: tuple[int, int, int, int],
    nb: int, h_kv: int, g: int, blk: int, d: int, k_base: int,
    scale: float, mask_mode: int, sub_block_size: int, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.dtype != torch.bfloat16 or not q.is_cuda:
        raise ValueError(f"Expected CUDA bf16 q, got {q.dtype} on {q.device}")
    k_pool, v_pool, ctx_idx, ctx_valid, k_ctx, (fb, fb_mode, eff_k_base, k_far, fb_sb, fb_sh) = _prep_gqa_common(
        k_pool, v_pool, ctx_idx, ctx_valid, far_bias, nb, h_kv * g, k_base, d
    )
    k_draft = k_draft if k_draft.dtype == torch.bfloat16 else k_draft.to(torch.bfloat16)
    v_draft = v_draft if v_draft.dtype == torch.bfloat16 else v_draft.to(torch.bfloat16)
    lib, ws, st = load_sm120_ops_lib(), workspace or _DEFAULT_WORKSPACE, _current_cuda_stream_ptr(q.device)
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
    *, q: torch.Tensor, q_strides: tuple[int, int, int, int],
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
    need_ctx_grad: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    k_pool, v_pool, ctx_idx, ctx_valid, k_ctx, (fb, fb_mode, eff_k_base, k_far, fb_sb, fb_sh) = _prep_gqa_common(
        k_pool, v_pool, ctx_idx, ctx_valid, far_bias, nb, h_kv * g, k_base, d
    )
    d_fb = torch.zeros_like(fb, dtype=torch.float32) if fb is not None else None
    d_ck = torch.zeros(k_pool.shape, dtype=torch.float32, device=q.device) if need_ctx_grad else None
    d_cv = torch.zeros(v_pool.shape, dtype=torch.float32, device=q.device) if need_ctx_grad else None
    lib, ws, st = load_sm120_ops_lib(), workspace or _DEFAULT_WORKSPACE, _current_cuda_stream_ptr(q.device)
    sp, sb = ws.acquire_scratch_fast("gqa_bwd", int(lib.sm120_draft_gather_gqa_bwd_scratch_bytes(nb, h_kv, blk, d)), device=q.device, stream_ptr=st)
    rc = lib.sm120_draft_gather_gqa_bwd_bf16(
        q.data_ptr(), out.data_ptr(), grad_out.data_ptr(), lse.data_ptr(),
        k_pool.data_ptr(), v_pool.data_ptr(), k_draft.data_ptr(), v_draft.data_ptr(),
        ctx_idx.data_ptr(), ctx_valid.data_ptr(), fb.data_ptr() if fb is not None else 0,
        dq.data_ptr(), dk_draft.data_ptr(), dv_draft.data_ptr(),
        d_fb.data_ptr() if d_fb is not None else 0, d_ck.data_ptr() if d_ck is not None else 0, d_cv.data_ptr() if d_cv is not None else 0,
        sp, sb, *q_strides, *o_strides, *do_strides, *dq_strides, *lse_strides,
        int(k_pool.stride(0)), int(k_pool.stride(1)), int(v_pool.stride(0)), int(v_pool.stride(1)),
        *kd_strides, *vd_strides, *dkd_strides, *dvd_strides,
        int(d_ck.stride(0)) if d_ck is not None else 0, int(d_ck.stride(1)) if d_ck is not None else 0,
        int(d_cv.stride(0)) if d_cv is not None else 0, int(d_cv.stride(1)) if d_cv is not None else 0,
        int(ctx_idx.stride(0)), fb_sb, fb_sh, float(scale), int(nb), int(h_kv), int(g), int(blk), int(d),
        int(k_ctx), int(eff_k_base), int(k_far), int(mask_mode), int(sub_block_size), int(fb_mode),
        1 if ctx_idx.dtype == torch.int64 else 0, 1 if need_ctx_grad else 0, st,
    )
    _check_cuda_rc(rc, "sm120_draft_gather_gqa_bwd_bf16")
    return dq, dk_draft, dv_draft, d_fb, d_ck, d_cv


def _draft_layout_strides(q_c: torch.Tensor, kd_c: torch.Tensor, ctx_idx: torch.Tensor):
    nb, total_tok, h_q, d, h_kv = int(ctx_idx.shape[0]), int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2]), int(kd_c.shape[1])
    if total_tok % nb != 0 or h_q % h_kv != 0:
        raise ValueError(f"Invalid shapes: total_tok={total_tok}, nb={nb}, H_q={h_q}, H_kv={h_kv}")
    blk, g = total_tok // nb, h_q // h_kv
    return nb, h_kv, g, blk, d, (blk * h_q * d, g * d, d, h_q * d), (blk * h_kv * d, d, h_kv * d), (blk * h_q, g, 1, h_q), (total_tok, h_q)


def _kvshare_layout_strides(qr_c: torch.Tensor, kd_c: torch.Tensor, vd_c: torch.Tensor):
    nb, h_kv, m_q, d = (int(x) for x in qr_c.shape)
    blk = int(kd_c.shape[2])
    if m_q % blk != 0:
        raise ValueError(f"M_Q={m_q} not divisible by B_draft={blk}")
    g = m_q // blk
    q_st = (int(qr_c.stride(0)), int(qr_c.stride(1)), blk * d, d)
    kd_st = (int(kd_c.stride(0)), int(kd_c.stride(1)), int(kd_c.stride(2)))
    vd_st = (int(vd_c.stride(0)), int(vd_c.stride(1)), int(vd_c.stride(2)))
    return nb, h_kv, g, blk, d, q_st, kd_st, vd_st, (h_kv * m_q, m_q, blk, 1), (nb, h_kv, m_q)


def draft_gather_gqa_fwd(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None = None,
    *, k_base: int = 0, scale: float | None = None, mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical SM120 ``MG_OP_DRAFT_GATHER_GQA_FWD (115)`` forward pass."""
    q_c, kd_c, vd_c = q.contiguous(), k_draft.contiguous(), v_draft.contiguous()
    nb, h_kv, g, blk, d, q_st, kd_st, lse_st, lse_sh = _draft_layout_strides(q_c, kd_c, ctx_idx)
    return _launch_gather_gqa_fwd_strided(
        q=q_c, q_strides=q_st, k_pool=k_pool, v_pool=v_pool, k_draft=kd_c, kd_strides=kd_st, v_draft=vd_c, vd_strides=kd_st,
        ctx_idx=ctx_idx, ctx_valid=ctx_valid, far_bias=far_bias, out=torch.empty_like(q_c), o_strides=q_st,
        lse=torch.empty(lse_sh, dtype=torch.float32, device=q_c.device), lse_strides=lse_st,
        nb=nb, h_kv=h_kv, g=g, blk=blk, d=d, k_base=k_base, scale=(d**-0.5) if scale is None else float(scale),
        mask_mode=parse_draft_mask_mode(mask_mode), sub_block_size=int(sub_block_size), workspace=workspace,
    )


def draft_gather_gqa_bwd(
    q: torch.Tensor, out: torch.Tensor, grad_out: torch.Tensor, lse: torch.Tensor,
    k_pool: torch.Tensor, v_pool: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None = None,
    *, k_base: int = 0, scale: float | None = None, mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1, need_ctx_grad: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Canonical SM120 ``MG_OP_DRAFT_GATHER_GQA_BWD (116/118)`` backward pass."""
    q_c, o_c, do_c, lse_c = q.contiguous(), out.contiguous(), grad_out.to(q.dtype).contiguous(), lse.float().contiguous()
    kd_c, vd_c = k_draft.contiguous(), v_draft.contiguous()
    nb, h_kv, g, blk, d, q_st, kd_st, lse_st, _ = _draft_layout_strides(q_c, kd_c, ctx_idx)
    return _launch_gather_gqa_bwd_strided(
        q=q_c, q_strides=q_st, out=o_c, o_strides=q_st, grad_out=do_c, do_strides=q_st, lse=lse_c, lse_strides=lse_st,
        k_pool=k_pool, v_pool=v_pool, k_draft=kd_c, kd_strides=kd_st, v_draft=vd_c, vd_strides=kd_st,
        ctx_idx=ctx_idx, ctx_valid=ctx_valid, far_bias=far_bias,
        dq=torch.empty_like(q_c), dq_strides=q_st, dk_draft=torch.empty_like(kd_c), dkd_strides=kd_st,
        dv_draft=torch.empty_like(vd_c), dvd_strides=kd_st, nb=nb, h_kv=h_kv, g=g, blk=blk, d=d, k_base=k_base,
        scale=(d**-0.5) if scale is None else float(scale), mask_mode=parse_draft_mask_mode(mask_mode),
        sub_block_size=int(sub_block_size), need_ctx_grad=bool(need_ctx_grad), workspace=workspace,
    )


def kvshare_gather_gqa_sm120_fwd(
    qr: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None = None,
    k_base: int = 0, scale: float = 1.0, mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy ``kvshare_attn_ops`` layout ([nb, H_kv, G*B, D]) SM120 forward."""
    qr_c, kd_c, vd_c = qr.contiguous(), k_draft.contiguous(), v_draft.contiguous()
    nb, h_kv, g, blk, d, q_st, kd_st, vd_st, lse_st, lse_sh = _kvshare_layout_strides(qr_c, kd_c, vd_c)
    return _launch_gather_gqa_fwd_strided(
        q=qr_c, q_strides=q_st, k_pool=k_pool, v_pool=v_pool, k_draft=kd_c, kd_strides=kd_st, v_draft=vd_c, vd_strides=vd_st,
        ctx_idx=ctx_idx, ctx_valid=ctx_valid, far_bias=far_bias, out=torch.empty_like(qr_c), o_strides=q_st,
        lse=torch.empty(lse_sh, dtype=torch.float32, device=qr_c.device), lse_strides=lse_st,
        nb=nb, h_kv=h_kv, g=g, blk=blk, d=d, k_base=k_base, scale=float(scale),
        mask_mode=parse_draft_mask_mode(mask_mode), sub_block_size=int(sub_block_size), workspace=workspace,
    )


def kvshare_gather_gqa_sm120_bwd(
    qr: torch.Tensor, out: torch.Tensor, grad_out: torch.Tensor, lse: torch.Tensor,
    k_pool: torch.Tensor, v_pool: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None = None,
    k_base: int = 0, scale: float = 1.0, mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1, need_ctx_grad: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Zero-copy ``kvshare_attn_ops`` layout ([nb, H_kv, G*B, D]) SM120 backward."""
    qr_c, o_c, do_c, lse_c = qr.contiguous(), out.contiguous(), grad_out.to(qr.dtype).contiguous(), lse.float().contiguous()
    kd_c, vd_c = k_draft.contiguous(), v_draft.contiguous()
    nb, h_kv, g, blk, d, q_st, kd_st, vd_st, lse_st, _ = _kvshare_layout_strides(qr_c, kd_c, vd_c)
    return _launch_gather_gqa_bwd_strided(
        q=qr_c, q_strides=q_st, out=o_c, o_strides=q_st, grad_out=do_c, do_strides=q_st, lse=lse_c, lse_strides=lse_st,
        k_pool=k_pool, v_pool=v_pool, k_draft=kd_c, kd_strides=kd_st, v_draft=vd_c, vd_strides=vd_st,
        ctx_idx=ctx_idx, ctx_valid=ctx_valid, far_bias=far_bias,
        dq=torch.empty_like(qr_c), dq_strides=q_st, dk_draft=torch.empty_like(kd_c), dkd_strides=kd_st,
        dv_draft=torch.empty_like(vd_c), dvd_strides=vd_st, nb=nb, h_kv=h_kv, g=g, blk=blk, d=d, k_base=k_base,
        scale=float(scale), mask_mode=parse_draft_mask_mode(mask_mode), sub_block_size=int(sub_block_size),
        need_ctx_grad=bool(need_ctx_grad), workspace=workspace,
    )


sm120_gather_gqa_fwd = draft_gather_gqa_fwd
sm120_gather_gqa_bwd = draft_gather_gqa_bwd


# ============================================================================
# CONTRACT 3: ChunkedOnlineLSEContract (Zero-[N,V] HBM Streaming Top-K CE)
# ============================================================================


def lm_head_topk_ce_bwd(
    hidden: torch.Tensor, weight: torch.Tensor, tids: torch.Tensor, tprobs: torch.Tensor, row_w: torch.Tensor,
    *, softcap: float = 30.0, return_lse: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, ...]:
    """Zero-logits-HBM SM120 ``MG_OP_LM_HEAD_TOPK_CE_BWD (117)`` fused fwd+bwd."""
    orig_shape, d = hidden.shape, int(hidden.shape[-1])
    n, v, k = int(hidden.numel() // d), int(weight.shape[0]), int(tids.shape[-1])
    h_c = hidden.reshape(n, d)
    h_c = (h_c if h_c.dtype == torch.bfloat16 else h_c.to(torch.bfloat16)).contiguous()
    w_c = weight if (weight.dtype == torch.bfloat16 and weight.is_contiguous()) else weight.to(torch.bfloat16).contiguous()
    tids_c = (tids if tids.dtype in (torch.int32, torch.int64) else tids.to(torch.int32)).reshape(n, k).contiguous()
    tprobs_c, rw_c = tprobs.reshape(n, k).float().contiguous(), row_w.reshape(n).float().contiguous()

    tok_ce = torch.empty((n,), dtype=torch.float32, device=h_c.device)
    d_hidden = torch.empty((n, d), dtype=torch.bfloat16, device=h_c.device)
    lse_out = torch.empty((n,), dtype=torch.float32, device=h_c.device) if return_lse else None

    lib, ws, st = load_sm120_ops_lib(), workspace or _DEFAULT_WORKSPACE, _current_cuda_stream_ptr(h_c.device)
    sp, sb = ws.acquire_scratch_fast("lm_head", int(lib.sm120_lm_head_topk_ce_bwd_scratch_bytes(n, d, v)), device=h_c.device, stream_ptr=st)
    rc = lib.sm120_lm_head_topk_ce_bwd_bf16(
        h_c.data_ptr(), w_c.data_ptr(), tids_c.data_ptr(), tprobs_c.data_ptr(), rw_c.data_ptr(),
        tok_ce.data_ptr(), d_hidden.data_ptr(), lse_out.data_ptr() if lse_out is not None else 0,
        sp, sb, int(n), int(d), int(v), int(k), float(softcap), 1 if tids_c.dtype == torch.int64 else 0, st,
    )
    _check_cuda_rc(rc, "sm120_lm_head_topk_ce_bwd_bf16")
    return (tok_ce, d_hidden.view(orig_shape), lse_out) if (return_lse and lse_out is not None) else (tok_ce, d_hidden.view(orig_shape))


sm120_lm_head_topk_ce_bwd = lm_head_topk_ce_bwd


# ============================================================================
# CONTRACT 4: StateUpdateContract (Fused AdamW, Muon-NS, Grad-Norm, Polyak EMA)
# ============================================================================


def _build_elem_block_table(numels: Sequence[int]) -> tuple[list[int], list[int]]:
    b2t: list[int] = []
    boff: list[int] = []
    for idx, n in enumerate(numels):
        for b in range((int(n) + _ADAMW_BLOCK_ELEMS - 1) // _ADAMW_BLOCK_ELEMS):
            b2t.append(idx)
            boff.append(b * _ADAMW_BLOCK_ELEMS)
    return b2t, boff


def opt_adamw_step(
    param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor, exp_avg_sq: torch.Tensor,
    grad_norm_sq: torch.Tensor | None = None, *, max_grad_norm: float = 1.0, lr: float = 1e-4,
    beta1: float = 0.9, beta2: float = 0.95, eps: float = 1e-8, weight_decay: float = 0.01,
    bc1_inv: float = 1.0, bc2_inv: float = 1.0, zero_grad_after: bool = False,
) -> None:
    """Single-launch SM120 fused decoupled AdamW step (``MG_OP_OPT_ADAMW = 119``)."""
    if not (param.is_cuda and param.dtype == torch.bfloat16 and param.is_contiguous() and grad.is_contiguous()):
        raise ValueError("opt_adamw_step requires contiguous CUDA bf16 param and grad")
    if exp_avg.dtype != exp_avg_sq.dtype or exp_avg.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"exp_avg/exp_avg_sq must both be float32 or bfloat16, got {exp_avg.dtype}/{exp_avg_sq.dtype}")
    total_numel = int(param.numel())
    if total_numel <= 0:
        return
    gnsq_ptr = int(grad_norm_sq.data_ptr()) if (grad_norm_sq is not None and grad_norm_sq.numel() > 0) else 0
    rc = load_sm120_ops_lib().sm120_fused_adamw_flat_bf16(
        param.data_ptr(), grad.data_ptr(), exp_avg.data_ptr(), exp_avg_sq.data_ptr(), gnsq_ptr,
        float(max_grad_norm) if (gnsq_ptr != 0 and max_grad_norm > 0.0) else 0.0,
        float(lr), float(beta1), float(beta2), float(eps), float(weight_decay), float(bc1_inv), float(bc2_inv),
        1 if exp_avg.dtype == torch.bfloat16 else 0, 1 if zero_grad_after else 0, total_numel, _current_cuda_stream_ptr(param.device),
    )
    _check_cuda_rc(rc, "sm120_fused_adamw_flat_bf16")


sm120_fused_adamw = opt_adamw_step


def polyak_ema_multi_step(shadows: Sequence[torch.Tensor], sources: Sequence[torch.Tensor], *, decay: float = 0.999) -> None:
    """Single-launch multi-tensor Polyak EMA shadow update on SM120."""
    if len(shadows) != len(sources):
        raise ValueError("shadows and sources must have equal length")
    if not shadows:
        return
    dev = shadows[0].device
    sh_ptrs, sr_ptrs, numels, keep = [], [], [], []
    for sh, sr in zip(shadows, sources):
        if not (sh.is_cuda and sh.dtype == torch.bfloat16 and sh.is_contiguous()):
            raise ValueError("polyak_ema_multi_step requires contiguous CUDA bf16 shadow tensors")
        if sr.dtype != torch.bfloat16 or not sr.is_contiguous():
            sr = sr.to(torch.bfloat16).contiguous()
            keep.append(sr)
        sh_ptrs.append(int(sh.data_ptr()))
        sr_ptrs.append(int(sr.data_ptr()))
        numels.append(int(sh.numel()))
    b2t, boff = _build_elem_block_table(numels)
    if not b2t:
        return
    sh_d, sr_d, nm_d = (torch.tensor(a, dtype=torch.int64, device=dev) for a in (sh_ptrs, sr_ptrs, numels))
    b2t_d, boff_d = torch.tensor(b2t, dtype=torch.int32, device=dev), torch.tensor(boff, dtype=torch.int64, device=dev)
    rc = load_sm120_ops_lib().sm120_polyak_ema_multi_bf16(
        sh_d.data_ptr(), sr_d.data_ptr(), nm_d.data_ptr(), b2t_d.data_ptr(), boff_d.data_ptr(),
        float(decay), len(shadows), len(b2t), _current_cuda_stream_ptr(dev),
    )
    _ = keep
    _check_cuda_rc(rc, "sm120_polyak_ema_multi_bf16")


def _dedup_trainable_params(params: Any) -> list[torch.Tensor]:
    seen: set[int] = set()
    out: list[torch.Tensor] = []
    for item in params:
        for p in (item["params"] if isinstance(item, dict) else (item,)):
            if isinstance(p, torch.Tensor) and p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


class SM120FusedAdamW:
    """Drop-in single-launch SM120 fused decoupled AdamW + on-device grad-norm clip."""

    def __init__(
        self, params: Any, lr: float = 1e-4, betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
        weight_decay: float = 0.01, *, moments_dtype: torch.dtype = torch.float32,
        pack_flat_buffers: bool = True, zero_grad_after: bool = False,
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

        self.device, self.moments_dtype, self.moments_bf16 = device, moments_dtype, moments_dtype == torch.bfloat16
        self.pack_flat_buffers, self.zero_grad_after = bool(pack_flat_buffers), bool(zero_grad_after)
        self._step, self._params, self._lib = 0, unique_params, load_sm120_ops_lib()
        self.param_groups: list[dict[str, Any]] = [{
            "params": unique_params, "lr": float(lr), "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps), "weight_decay": float(weight_decay),
        }]
        self._grad_norm_sq = torch.zeros((1,), dtype=torch.float32, device=device)
        self._has_flat, self._num_blocks, self._last_grad_ptrs = False, 0, ()
        self._param_flat = self._grad_flat = self._m_flat = self._v_flat = None
        self._flat_grad_views: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        self._m_list: list[torch.Tensor] = []
        self._v_list: list[torch.Tensor] = []
        self._param_ptrs_dev = self._grad_ptrs_dev = self._m_ptrs_dev = self._v_ptrs_dev = None
        self._numel_dev = self._b2t_dev = self._boff_dev = self._is_fp32_dev = None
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
        p_ptrs = [int(p.data_ptr()) for p in self._params]
        m_ptrs = [int(m.data_ptr()) for m in self._m_list]
        v_ptrs = [int(v.data_ptr()) for v in self._v_list]
        numels = [int(p.numel()) for p in self._params]
        is_f32 = [1 if p.dtype == torch.float32 else 0 for p in self._params]
        b2t, boff = _build_elem_block_table(numels)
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
        return self._has_flat and all(p.grad is not None and int(p.grad.data_ptr()) == ptr for p, _gv, ptr in self._flat_grad_views)

    def step(self, *, max_grad_norm: float | None = 1.0) -> None:
        self._step += 1
        grp = self.param_groups[0]
        lr, (b1, b2), eps, wd = float(grp["lr"]), (float(grp["betas"][0]), float(grp["betas"][1])), float(grp["eps"]), float(grp["weight_decay"])
        bc1, bc2 = 1.0 / (1.0 - (b1**self._step)), 1.0 / (1.0 - (b2**self._step))
        do_clip = max_grad_norm is not None and float(max_grad_norm) > 0.0
        eff_gn, st = (float(max_grad_norm) if do_clip else 0.0), _current_cuda_stream_ptr(self.device)

        if self._can_use_flat_fastpath():
            assert self._param_flat is not None and self._grad_flat is not None and self._m_flat is not None and self._v_flat is not None
            tot = int(self._param_flat.numel())
            if do_clip:
                _check_cuda_rc(self._lib.sm120_grad_norm_sq_flat_bf16(self._grad_flat.data_ptr(), self._grad_norm_sq.data_ptr(), tot, st), "sm120_grad_norm_sq_flat_bf16")
            _check_cuda_rc(self._lib.sm120_fused_adamw_flat_bf16(
                self._param_flat.data_ptr(), self._grad_flat.data_ptr(), self._m_flat.data_ptr(), self._v_flat.data_ptr(),
                self._grad_norm_sq.data_ptr() if do_clip else 0, eff_gn, lr, b1, b2, eps, wd, bc1, bc2,
                1 if self.moments_bf16 else 0, 1 if self.zero_grad_after else 0, tot, st,
            ), "sm120_fused_adamw_flat_bf16")
            return

        if self._param_ptrs_dev is None:
            self._build_multi_tables()
        assert self._param_ptrs_dev is not None and self._grad_ptrs_dev is not None and self._m_ptrs_dev is not None and self._v_ptrs_dev is not None
        assert self._numel_dev is not None and self._b2t_dev is not None and self._boff_dev is not None and self._is_fp32_dev is not None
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
        if (gtup := tuple(g_ptrs)) != self._last_grad_ptrs:
            self._grad_ptrs_dev.copy_(torch.tensor(g_ptrs, dtype=torch.int64), non_blocking=True)
            self._last_grad_ptrs = gtup
        nt = len(self._params)
        if do_clip:
            _check_cuda_rc(self._lib.sm120_grad_norm_sq_multi_bf16(
                self._grad_ptrs_dev.data_ptr(), self._numel_dev.data_ptr(), self._b2t_dev.data_ptr(),
                self._boff_dev.data_ptr(), self._is_fp32_dev.data_ptr(), self._grad_norm_sq.data_ptr(), nt, self._num_blocks, st,
            ), "sm120_grad_norm_sq_multi_bf16")
        _check_cuda_rc(self._lib.sm120_fused_adamw_multi_bf16(
            self._param_ptrs_dev.data_ptr(), self._grad_ptrs_dev.data_ptr(), self._m_ptrs_dev.data_ptr(),
            self._v_ptrs_dev.data_ptr(), self._numel_dev.data_ptr(), self._b2t_dev.data_ptr(),
            self._boff_dev.data_ptr(), self._is_fp32_dev.data_ptr(), self._grad_norm_sq.data_ptr() if do_clip else 0,
            eff_gn, lr, b1, b2, eps, wd, bc1, bc2, 1 if self.moments_bf16 else 0, 1 if self.zero_grad_after else 0, nt, self._num_blocks, st,
        ), "sm120_fused_adamw_multi_bf16")
        _ = keep


class SM120FusedMuonNS:
    """Drop-in hybrid SM120 Muon (strictly library BF16/FP8_E4M3 Polar-Express) + Fused AdamW."""

    def __init__(
        self, params: Any, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.01,
        *, steps: int = 3, mode: str = "polar_express", coeffs: Any = None, nesterov: bool = True,
        rms_scale: float = 0.0, eps: float = 1e-7, min_2d_dim: int = 64,
        adamw_lr: float = 3e-4, adamw_betas: tuple[float, float] = (0.9, 0.95), adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.01, adamw_moments_dtype: torch.dtype = torch.bfloat16,
        zero_grad_after: bool = False, use_fp8: bool = False, workspace: SM120DraftWorkspaceManager | None = None,
    ) -> None:
        unique_params = _dedup_trainable_params(params)
        if not unique_params:
            raise ValueError("SM120FusedMuonNS got an empty parameter list")
        device = unique_params[0].device
        for p in unique_params:
            if not p.is_cuda or p.device != device:
                raise ValueError(f"All parameters must be on CUDA device {device}, got {p.device}")

        self.device, self.lr, self.adamw_lr = device, float(lr), float(adamw_lr)
        self.momentum, self.weight_decay, self.steps, self.mode = float(momentum), float(weight_decay), int(steps), str(mode)
        self.nesterov, self.rms_scale, self.eps = bool(nesterov), float(rms_scale), float(eps)
        self.zero_grad_after, self.use_fp8, self._step = bool(zero_grad_after), bool(use_fp8), 0
        self._lib = load_sm120_ops_lib()
        self._workspace = workspace or SM120DraftWorkspaceManager("sm120_muon_ns")
        self._coeffs_arr, self._coeffs_ptr = _resolve_ns_coeffs_ctypes(self.steps, coeffs=coeffs, mode=self.mode)

        self.muon_params, self.adamw_params = [], []
        for p in unique_params:
            if p.ndim == 2 and min(int(p.shape[0]), int(p.shape[1])) >= int(min_2d_dim) and p.dtype == torch.bfloat16:
                if not p.is_contiguous():
                    p.data = p.data.contiguous()
                self.muon_params.append(p)
            else:
                self.adamw_params.append(p)

        self._muon_bufs = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.muon_params]
        self._muon_max_scratch_bytes = max((int(self._lib.sm120_muon_ns_scratch_bytes(int(p.shape[0]), int(p.shape[1]))) for p in self.muon_params), default=0)
        nm = len(self.muon_params)
        self._p_host = (ctypes.c_uint64 * nm)(*(int(p.data_ptr()) for p in self.muon_params))
        self._g_host = (ctypes.c_uint64 * nm)(*([0] * nm))
        self._b_host = (ctypes.c_uint64 * nm)(*(int(b.data_ptr()) for b in self._muon_bufs))
        self._rows_host = (ctypes.c_int32 * nm)(*(int(p.shape[0]) for p in self.muon_params))
        self._cols_host = (ctypes.c_int32 * nm)(*(int(p.shape[1]) for p in self.muon_params))
        if self._muon_max_scratch_bytes > 0:
            self._workspace.acquire_scratch("muon_ns", self._muon_max_scratch_bytes, device=self.device)
        self._adamw: SM120FusedAdamW | None = (
            SM120FusedAdamW(self.adamw_params, lr=self.adamw_lr, betas=adamw_betas, eps=adamw_eps, weight_decay=adamw_weight_decay, moments_dtype=adamw_moments_dtype, pack_flat_buffers=True, zero_grad_after=self.zero_grad_after)
            if self.adamw_params else None
        )
        self.param_groups: list[dict[str, Any]] = [
            {"name": "muon_2d", "params": self.muon_params, "lr": self.lr, "momentum": self.momentum, "weight_decay": self.weight_decay, "steps": self.steps},
            {"name": "adamw_aux", "params": self.adamw_params, "lr": self.adamw_lr, "betas": (float(adamw_betas[0]), float(adamw_betas[1])), "eps": float(adamw_eps), "weight_decay": float(adamw_weight_decay)},
        ]

    @property
    def muon_scratch_bytes(self) -> int:
        return self._muon_max_scratch_bytes

    def preallocate_workspace(self) -> ScopedWorkspacePlan | None:
        return self._workspace.acquire_scratch("muon_ns", self._muon_max_scratch_bytes, device=self.device)[1] if self._muon_max_scratch_bytes > 0 else None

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
        eff_mom, eff_wd, st = float(self.param_groups[0]["momentum"]), float(self.param_groups[0]["weight_decay"]), _current_cuda_stream_ptr(self.device)
        if self.muon_params and self._muon_max_scratch_bytes > 0:
            sp, sb = self._workspace.acquire_scratch_fast("muon_ns", self._muon_max_scratch_bytes, device=self.device, stream_ptr=st)
            keep, any_g = [], False
            for idx, p in enumerate(self.muon_params):
                self._p_host[idx], g = int(p.data_ptr()), p.grad
                if g is None:
                    self._g_host[idx] = 0
                else:
                    any_g = True
                    if g.dtype != torch.bfloat16 or not g.is_contiguous():
                        g = g.to(torch.bfloat16).contiguous()
                        keep.append(g)
                    self._g_host[idx] = int(g.data_ptr())
            if any_g:
                _check_cuda_rc(self._lib.sm120_fused_muon_ns_batched_bf16(
                    ctypes.addressof(self._p_host), ctypes.addressof(self._g_host), ctypes.addressof(self._b_host),
                    ctypes.addressof(self._rows_host), ctypes.addressof(self._cols_host), len(self.muon_params),
                    0, sp, sb, self.steps, self._coeffs_ptr, eff_lr, eff_mom, eff_wd, self.rms_scale, 0.0, self.eps,
                    1 if self.nesterov else 0, 1 if self.zero_grad_after else 0, 1 if self.use_fp8 else 0, st,
                ), "sm120_fused_muon_ns_batched_bf16")
            _ = keep
        if self._adamw is not None:
            self._adamw.param_groups[0]["lr"] = float(self.param_groups[1]["lr"]) * float(lr_scale)
            self._adamw.param_groups[0]["weight_decay"] = float(self.param_groups[1]["weight_decay"])
            self._adamw.step(max_grad_norm=max_grad_norm)

    def release_workspace(self) -> None:
        self._workspace.release_all()


SM120PolarMuonOptimizer = SM120FusedMuonNS


# ============================================================================
# Autograd Wrappers & Custom Op Registrations (vllm_sasser::* & mesh::*)
# ============================================================================


class DraftGatherGQAAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor, far_bias: torch.Tensor | None,
                k_pool: torch.Tensor, v_pool: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
                k_base: int, scale: float, mask_mode: int, sub_block_size: int) -> torch.Tensor:
        out, lse = draft_gather_gqa_fwd(q, k_pool, v_pool, k_draft, v_draft, ctx_idx, ctx_valid, far_bias=far_bias, k_base=k_base, scale=scale, mask_mode=mask_mode, sub_block_size=sub_block_size)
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
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
    ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None = None,
    *, k_base: int = 0, scale: float | None = None, mask_mode: int | str = DRAFT_MASK_PARALLEL, sub_block_size: int = 1,
) -> torch.Tensor:
    d = int(q.shape[-1])
    return DraftGatherGQAAutograd.apply(q, k_draft, v_draft, far_bias, k_pool, v_pool, ctx_idx, ctx_valid, int(k_base), (d**-0.5) if scale is None else float(scale), parse_draft_mask_mode(mask_mode), int(sub_block_size))


class LMHeadTopKCEAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden: torch.Tensor, weight: torch.Tensor, tids: torch.Tensor, tprobs: torch.Tensor, row_w: torch.Tensor, softcap: float) -> torch.Tensor:
        tok_ce, d_hidden = lm_head_topk_ce_bwd(hidden, weight, tids, tprobs, row_w, softcap=float(softcap))
        ctx.save_for_backward(d_hidden)
        return tok_ce.sum()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        (d_hidden,) = ctx.saved_tensors
        return d_hidden * grad_output.to(d_hidden.dtype), None, None, None, None, None


def lm_head_topk_ce(hidden: torch.Tensor, weight: torch.Tensor, tids: torch.Tensor, tprobs: torch.Tensor, row_w: torch.Tensor, *, softcap: float = 30.0) -> torch.Tensor:
    return LMHeadTopKCEAutograd.apply(hidden, weight, tids, tprobs, row_w, float(softcap))


def _register_sm120_custom_ops() -> None:
    """Register ``vllm_sasser::*`` ops and mirror into ``mesh::*`` if absent."""
    has_mesh = hasattr(torch.ops, "mesh")

    def _reg(op_name: str, mutates: tuple[str, ...], impl_fn: Callable[..., Any], fake_fn: Callable[..., Any]) -> None:
        op_vs = torch.library.custom_op(f"vllm_sasser::{op_name}", mutates_args=mutates)(impl_fn)
        op_vs.register_fake(fake_fn)
        if not (has_mesh and hasattr(torch.ops.mesh, op_name)):
            op_m = torch.library.custom_op(f"mesh::{op_name}", mutates_args=mutates)(impl_fn)
            op_m.register_fake(fake_fn)

    def _gqa_fwd(q: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
                 ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
                 scale: float, block_size: int, mask_mode: int, sub_block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        _ = block_size
        return draft_gather_gqa_fwd(q, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias=far_bias, k_base=0, scale=scale, mask_mode=mask_mode, sub_block_size=sub_block_size)

    def _gqa_fwd_fake(q: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
                      ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None,
                      scale: float, block_size: int, mask_mode: int, sub_block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(q), torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)

    def _gqa_bwd(d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor,
                 k_draft: torch.Tensor, v_draft: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
                 far_bias: torch.Tensor | None, scale: float, block_size: int, mask_mode: int, sub_block_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = block_size
        dq, dkd, dvd, dfb, _, _ = draft_gather_gqa_bwd(q, out, d_out, lse, ctx_k, ctx_v, k_draft, v_draft, ctx_idx, ctx_valid, far_bias=far_bias, k_base=0, scale=scale, mask_mode=mask_mode, sub_block_size=sub_block_size, need_ctx_grad=False)
        return dq, dkd, dvd, dfb if dfb is not None else torch.empty((1,), dtype=q.dtype, device=q.device)

    def _gqa_bwd_fake(d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor,
                      k_draft: torch.Tensor, v_draft: torch.Tensor, ctx_idx: torch.Tensor, ctx_valid: torch.Tensor,
                      far_bias: torch.Tensor | None, scale: float, block_size: int, mask_mode: int, sub_block_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.empty_like(q), torch.empty_like(k_draft), torch.empty_like(v_draft), (torch.empty_like(far_bias) if far_bias is not None else torch.empty((1,), dtype=q.dtype, device=q.device))

    def _gqa_bwd_ctx(d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor,
                     ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None, scale: float,
                     block_size: int, mask_mode: int, sub_block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        _ = block_size
        dummy_kv = torch.zeros((int(q.shape[0]), int(ctx_k.shape[1]), int(q.shape[2])), dtype=q.dtype, device=q.device)
        _, _, _, _, dck, dcv = draft_gather_gqa_bwd(q, out, d_out, lse, ctx_k, ctx_v, dummy_kv, dummy_kv, ctx_idx, ctx_valid, far_bias=far_bias, k_base=0, scale=scale, mask_mode=mask_mode, sub_block_size=sub_block_size, need_ctx_grad=True)
        assert dck is not None and dcv is not None
        return dck.to(ctx_k.dtype), dcv.to(ctx_v.dtype)

    def _gqa_bwd_ctx_fake(d_out: torch.Tensor, q: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, ctx_k: torch.Tensor, ctx_v: torch.Tensor,
                          ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None, scale: float,
                          block_size: int, mask_mode: int, sub_block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(ctx_k), torch.empty_like(ctx_v)

    def _ce_bwd(hidden: torch.Tensor, weight: torch.Tensor, topk_ids: torch.Tensor, topk_probs: torch.Tensor, row_weights: torch.Tensor, softcap: float) -> tuple[torch.Tensor, torch.Tensor]:
        tok_ce, d_h = lm_head_topk_ce_bwd(hidden, weight, topk_ids, topk_probs, row_weights, softcap=float(softcap))
        return tok_ce, d_h

    def _ce_bwd_fake(hidden: torch.Tensor, weight: torch.Tensor, topk_ids: torch.Tensor, topk_probs: torch.Tensor, row_weights: torch.Tensor, softcap: float) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty((hidden.numel() // hidden.shape[-1],), dtype=torch.float32, device=hidden.device), torch.empty_like(hidden)

    def _adamw(param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor, exp_avg_sq: torch.Tensor, grad_norm_sq: torch.Tensor | None,
               max_grad_norm: float, lr: float, beta1: float, beta2: float, eps: float, weight_decay: float, bc1_inv: float, bc2_inv: float) -> None:
        opt_adamw_step(param, grad, exp_avg, exp_avg_sq, grad_norm_sq, max_grad_norm=float(max_grad_norm), lr=float(lr), beta1=float(beta1), beta2=float(beta2), eps=float(eps), weight_decay=float(weight_decay), bc1_inv=float(bc1_inv), bc2_inv=float(bc2_inv))

    def _adamw_fake(param: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor, exp_avg_sq: torch.Tensor, grad_norm_sq: torch.Tensor | None,
                    max_grad_norm: float, lr: float, beta1: float, beta2: float, eps: float, weight_decay: float, bc1_inv: float, bc2_inv: float) -> None:
        return None

    def _muon(param: torch.Tensor, grad: torch.Tensor, momentum_buf: torch.Tensor, grad_norm_sq: torch.Tensor | None,
              lr: float, momentum: float, weight_decay: float, steps: int, rms_scale: float, max_grad_norm: float,
              eps: float, nesterov: bool, use_polar_express: bool) -> None:
        opt_muon_ns_step(param, grad, momentum_buf, grad_norm_sq, lr=float(lr), momentum=float(momentum), weight_decay=float(weight_decay), steps=int(steps), rms_scale=float(rms_scale), max_grad_norm=float(max_grad_norm), eps=float(eps), nesterov=bool(nesterov), mode="polar_express" if use_polar_express else "muon_quintic")

    def _muon_fake(param: torch.Tensor, grad: torch.Tensor, momentum_buf: torch.Tensor, grad_norm_sq: torch.Tensor | None,
                   lr: float, momentum: float, weight_decay: float, steps: int, rms_scale: float, max_grad_norm: float,
                   eps: float, nesterov: bool, use_polar_express: bool) -> None:
        return None

    _reg("draft_gather_gqa_fwd", (), _gqa_fwd, _gqa_fwd_fake)
    _reg("draft_gather_gqa_bwd", (), _gqa_bwd, _gqa_bwd_fake)
    _reg("draft_gather_gqa_bwd_ctx", (), _gqa_bwd_ctx, _gqa_bwd_ctx_fake)
    _reg("lm_head_topk_ce_bwd", (), _ce_bwd, _ce_bwd_fake)
    _reg("opt_adamw_step", ("param", "exp_avg", "exp_avg_sq"), _adamw, _adamw_fake)
    _reg("opt_muon_ns_step", ("param", "momentum_buf"), _muon, _muon_fake)


_register_sm120_custom_ops()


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
    raise UnsupportedMeshIROpError(f"Non-library or unsupported MeshIR dtype id={mg_dtype} in CompiledSM120MeshGraph")


def _mg_dtype_itemsize(mg_dtype: int) -> int:
    if mg_dtype == MG_DTYPE_BF16:
        return 2
    if mg_dtype in (MG_DTYPE_F32, MG_DTYPE_I32, MG_DTYPE_U32):
        return 4
    raise UnsupportedMeshIROpError(f"Non-library or unsupported MeshIR dtype id={mg_dtype} in CompiledSM120MeshGraph")


def _make_op_desc(
    op_kind: int, *, flags: int = 0, in_slots: Sequence[int] = (), out_slots: Sequence[int] = (),
    u: Sequence[int] = (), f: Sequence[float] = (),
) -> Sm120OpDesc:
    desc = Sm120OpDesc()
    desc.op_kind, desc.flags = int(op_kind), int(flags)
    for i in range(8):
        desc.in_slots[i] = int(in_slots[i]) if i < len(in_slots) else -1
        desc.u[i] = int(u[i]) if i < len(u) else 0
    for i in range(4):
        desc.out_slots[i] = int(out_slots[i]) if i < len(out_slots) else -1
        desc.f[i] = float(f[i]) if i < len(f) else 0.0
    return desc


def _append_fa4_aux_strides(aux_i64: list[int], sc: StreamingSoftmaxContract, *, packed_qk: bool = False) -> int:
    ndim = len(sc.batch_dims)
    if ndim > 4:
        raise UnsupportedMeshIROpError(f"FA4 supports <= 4 batch dims, got {ndim}")
    aoff = len(aux_i64)
    aux_i64.append(ndim)
    aux_i64.extend(list(sc.batch_dims) + [1] * (4 - ndim))
    if packed_qk:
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
        sq_m, sk_l = int(sc.D_k), int(sc.D_k)
    else:
        aux_i64.extend(list(sc.batch_strides_q) + [0] * (4 - ndim))
        aux_i64.extend(list(sc.batch_strides_k) + [0] * (4 - ndim))
        sq_m, sk_l = int(sc.stride_q_m), int(sc.stride_k_l)
    aux_i64.extend(list(sc.batch_strides_v) + [0] * (4 - ndim))
    aux_i64.extend(list(sc.batch_strides_o) + [0] * (4 - ndim))
    aux_i64.extend([sq_m, sk_l, int(sc.stride_v_l), int(sc.stride_o_m)])
    return aoff


class _GraphModuleExportAdapter:
    """Minimal adapter exposing a plain ATen ``torch.fx.GraphModule`` as an ``ExportedProgram``."""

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

        self.graph_module, self.graph = gm, gm.graph
        self.state_dict: dict[str, torch.Tensor] = {**dict(gm.named_parameters()), **dict(gm.named_buffers())}
        self.constants: dict[str, torch.Tensor] = {}
        specs = []
        for nd in gm.graph.nodes:
            if nd.op == "placeholder":
                if nd.meta.get("val") is None:
                    raise ValueError(f"Plain GraphModule placeholder {nd.name!r} lacks meta['val']; pass sample_inputs=(...).")
                is_param = nd.name in self.state_dict
                specs.append(_Spec(kind=InputKind.PARAMETER if is_param else InputKind.USER_INPUT, arg=_Arg(nd.name), target=nd.name if is_param else None))
        self.graph_signature = _Sig(input_specs=specs)


@dataclass(frozen=True)
class SM120CollectiveBinding:
    """Verified Level-2 async network collective binding lowered from TileMonoidIR.

    Carries a statically verified linear CollectiveStageToken schedule (publish_tile ->
    await_collective) over typed wire codecs (HAD6_PK / HAD8_GATHER) mapped directly to
    unified ``sm120_tile_publish`` / ``sm120_tile_await_fold`` primitives in
    ``csrc/sm120_ep_ipc.cu``.
    """

    op_index: int
    kind: str  # "linear_publish" | "allreduce" | "crossing_sum_norm" | "cp_softmax"
    alg_class: int
    red_op: int
    wire_codec: str
    native_push_symbol: str
    native_wait_symbol: str
    slot_in: int
    slot_out: int
    rows: int
    cols: int
    pipeline_tiles: int
    est_exposed_comm_us: float
    collective_schedule: tuple[Any, ...]
    fabric_schedule: Any = None
    wire_codec_id: int = 3
    monoid_op_id: int = 1
    transfer_edge: Any = None


def _sm120_tile_codec_id(codec_name: str) -> int:
    return int(resolve_tile_wire_codec(codec_name))


def _sm120_tile_monoid_id(monoid_kind: str) -> int:
    return int(resolve_tile_monoid_op(monoid_kind))


def _resolve_sm120_collective_descriptor_ids(
    alg_class: int, wire_codec_name: str
) -> tuple[int, int]:
    """Map (ALG_C0/C1/C2, wire_codec) -> unified (wire_codec_id, monoid_op_id) enums."""
    from .algebra import ALG_C1_LIFTED, ALG_C2_INTERVAL

    codec_id = _sm120_tile_codec_id(wire_codec_name)
    if alg_class == ALG_C1_LIFTED:
        monoid_id = _sm120_tile_monoid_id("c1_online_softmax")
    elif alg_class == ALG_C2_INTERVAL:
        monoid_id = _sm120_tile_monoid_id("c2_affine_scan")
    else:
        monoid_id = _sm120_tile_monoid_id("c0_add")
    return (codec_id, monoid_id)


def _resolve_sm120_collective_symbols(alg_class: int, wire_codec_name: str) -> tuple[str, str]:
    """Map (ALG_C0/C1/C2, wire_codec) -> unified csrc/sm120_ep_ipc.cu tile-transport symbols."""
    _resolve_sm120_collective_descriptor_ids(alg_class, wire_codec_name)
    return ("sm120_tile_publish", "sm120_tile_await_fold")


_SM120_COLLECTIVE_KINDS: dict[str, str] = {
    "allreduce": "allreduce", "all_reduce": "allreduce", "ar": "allreduce",
    "allgather": "allgather", "all_gather": "allgather", "ag": "allgather",
    "reducescatter": "reducescatter", "reduce_scatter": "reducescatter", "rs": "reducescatter",
    "ep_combine": "reducescatter", "all_to_all": "all_to_all", "alltoall": "all_to_all",
    "a2a": "all_to_all", "ep_dispatch": "all_to_all", "p2p": "p2p", "send": "p2p",
    "recv": "p2p", "send_recv": "p2p", "ring_fetch": "p2p", "weight_ring_fetch": "p2p",
    "linear_publish": "linear_publish", "crossing_sum_norm": "crossing_sum_norm", "cp_softmax": "cp_softmax",
}


_CUBIN_PARAM_KIND_TO_CTYPE: dict[str, str] = {"u64": "ptr", "u32": "u32", "f32": "f32"}


@dataclass
class _Sm120CuFuncEntry:
    """Persistent host-side owner for one ``SM120_GRAPH_OP_CU_FUNCTION`` graph node."""

    kernel_name: str
    launch_desc: Sm120CuFuncLaunchDesc
    arg_storage: tuple[Any, ...]
    param_ptrs: Any
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem_bytes: int
    launch_contract: Any = None
    kernel_source: Any = None
    compiled_kernel: Any = None
    owned_cubin_module: int = 0
    driver: Any = None


def _pack_cu_func_slot_map(param_indices: Sequence[int], count: int) -> int:
    """Pack up to ``count`` kernel param indices (0..63, 0xFF=unbound) into int64."""
    val = 0
    for k in range(count):
        pidx = int(param_indices[k]) if k < len(param_indices) else 0xFF
        if pidx < 0:
            pidx = 0xFF
        elif pidx != 0xFF and pidx >= SM120_CU_FUNC_MAX_PARAMS:
            raise ValueError(
                f"SM120_GRAPH_OP_CU_FUNCTION param index {pidx} exceeds max {SM120_CU_FUNC_MAX_PARAMS - 1}"
            )
        val |= (pidx & 0xFF) << (k * 8)
    return val - (1 << 64) if val >= (1 << 63) else val


def _pack_cu_func_args(
    args: Any,
    param_ctypes: Sequence[str] | None,
    param_names: Sequence[str] | None,
    *,
    label: str,
) -> tuple[tuple[Any, ...], dict[str, int]]:
    """Pack kernel arguments into persistent ctypes storage and extract fixed ptr addresses."""
    from .sm120_nvrtc_runtime import pack_kernel_args

    if isinstance(args, dict):
        if param_names is None:
            raise ValueError(f"{label}: dict args require known param_names")
        arg_seq: list[Any] = [args[nm] for nm in param_names]
    else:
        arg_seq = list(args)

    ptr_addrs: dict[str, int] = {}
    if param_ctypes is not None:
        packed = pack_kernel_args(param_ctypes, arg_seq, label=label)
        for i, (kind, cval) in enumerate(zip(param_ctypes, packed)):
            if kind == "ptr":
                nm = param_names[i] if (param_names is not None and i < len(param_names)) else f"arg{i}"
                ptr_addrs[nm] = int(cval.value)
        return tuple(packed), ptr_addrs

    packed_raw: list[Any] = []
    for i, v in enumerate(arg_seq):
        if isinstance(v, ctypes._SimpleCData):
            packed_raw.append(v)
        elif hasattr(v, "data_ptr"):
            addr = int(v.data_ptr())
            packed_raw.append(ctypes.c_uint64(addr))
            nm = param_names[i] if (param_names is not None and i < len(param_names)) else f"arg{i}"
            ptr_addrs[nm] = addr
        elif isinstance(v, bool):
            packed_raw.append(ctypes.c_int32(1 if v else 0))
        elif isinstance(v, int):
            packed_raw.append(ctypes.c_int32(v) if -2147483648 <= v <= 2147483647 else ctypes.c_uint64(v))
        elif isinstance(v, float):
            packed_raw.append(ctypes.c_float(v))
        else:
            raise TypeError(f"{label}: unsupported kernel argument type {type(v).__name__} at index {i}")
    return tuple(packed_raw), ptr_addrs


class CompiledSM120MeshGraph:
    """Canonical whole-graph native C++ / CUDA-Graph ``MeshIRGraph`` executor for Blackwell SM120.

    Lowers ANY general ``torch.fx.GraphModule``, ``torch.export.ExportedProgram``, or
    ``MeshIRGraph`` ONCE into a flat C++ ``Sm120OpDesc[]`` schedule + static GPU arena
    inside ``csrc/sm120_graph_exec.cu`` (linked in ``libsm120_contract_ops.so``).
    All emitted buffers/outputs are packed non-naive byte slabs / ``MultiDtypePackedBuffer``
    objects verified unconditionally by ``verify_no_naive_pytorch_dtype_emissions``.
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
        rank: int = 0,
        wire_codec: str = "had6_pk",
        collective_transport: Any = None,
        fabric: Any = None,
        participants: Sequence[Any] | None = None,
        workspace: Optional[SM120DraftWorkspaceManager] = None,
        page_table_plan: Any = None,
        program_id: str | None = None,
        shared_page_table_buf: Optional[torch.Tensor] = None,
        state_pairs: Sequence[tuple[str, str]] = (),
        persistent_ports: Sequence[Any] = (),
    ) -> None:
        from .codec_algebra import CodecExpr
        from .fx_metal import lower_fx_to_mesh_ir
        from .numerics_ir import (
            MeshIRGraph,
            PassFuseContractionChains,
            PassSynthesizeBlockSplitDomains,
            PassVerifyTypedDomains,
        )

        self.min_snr_db, self.use_cuda_graph, self.world_size = float(min_snr_db), bool(use_cuda_graph), int(world_size)
        self.solved_tile_graph: Any = None
        self.rank = int(rank)
        self.wire_codec_name = str(wire_codec)
        self.collective_transport = collective_transport
        self.fabric = fabric
        self.participants = tuple(participants) if participants is not None else None
        self.collective_bindings: tuple[SM120CollectiveBinding, ...] = ()
        self.solver_artifacts: tuple[Any, ...] = ()
        self.total_exposed_comm_us: float = 0.0
        self.workspace = workspace or SM120DraftWorkspaceManager("compiled_sm120_mesh_graph")
        self._lib: Optional[ctypes.CDLL] = None
        self._handle: int = 0
        self._device: Optional[torch.device] = None
        self._device_params: list[tuple[int, torch.Tensor, int]] = []
        self._out_bufs: list[torch.Tensor] = []
        self._io_ptrs_buf: Any = None
        self._cu_func_entries: list[_Sm120CuFuncEntry] = []
        self.param_tensors: dict[str, torch.Tensor] = dict(param_tensors or {})
        self._fx_val_dtypes: dict[str, torch.dtype] = {}
        self.ph_names: list[str] = []
        self.user_ph_names: list[str] = []
        self.out_names: list[str] = []

        if isinstance(graph_or_program, MeshIRGraph):
            self.ir_graph = graph_or_program
            # Preserve explicitly pre-quantized FP8_E4M3 contractions ([A_fp8, B_fp8, sa, sb, ...])
            # and solver-dispatched / CodecExpr linear nodes across PassSynthesizeBlockSplitDomains.
            prepacked_fp8: dict[int, tuple[list[Any], Any]] = {}
            for ni, nd in enumerate(self.ir_graph.nodes):
                ec_raw = nd.attrs.get("contract")
                if ec_raw is not None and ec_raw.compute_atom == TensorAtom.FP8_E4M3 and len(nd.inputs) >= 4:
                    dom_fp8 = MixedTensorDomain.uniform(int(ec_raw.K), TensorAtom.FP8_E4M3)
                    prepacked_fp8[ni] = (list(nd.inputs), _dc_replace(ec_raw, a_domain=dom_fp8, b_domain=dom_fp8))
            if not any("PassFuseContractionChains" in p for p in self.ir_graph.pass_log):
                PassFuseContractionChains().run(self.ir_graph)
            preserved_solver_ids: set[int] = set()
            for nd in self.ir_graph.nodes:
                ec_cur = nd.attrs.get("contract")
                is_codec_lin = isinstance(nd.attrs.get("weight_codec"), CodecExpr)
                is_solver_lin = (
                    int(nd.kind) in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR)
                    or (
                        ec_cur is not None
                        and ec_cur.compute_atom == TensorAtom.BF16
                        and (ec_cur.a_domain is None or ec_cur.a_domain.primary_atom == TensorAtom.BF16)
                    )
                )
                if is_codec_lin or is_solver_lin:
                    preserved_solver_ids.add(id(nd))
                    if int(nd.kind) in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH):
                        k_dim = max(1, int(nd.u[2]) if len(nd.u) > 2 else 1)
                        dom_bf = MixedTensorDomain.uniform(k_dim, TensorAtom.BF16)
                        nd.attrs["linear_domain"] = (dom_bf, dom_bf)
                    elif ec_cur is not None and (ec_cur.a_domain is None or ec_cur.b_domain is None):
                        dom_bf = MixedTensorDomain.uniform(max(1, int(ec_cur.K)), TensorAtom.BF16)
                        nd.attrs["contract"] = _dc_replace(ec_cur, a_domain=dom_bf, b_domain=dom_bf)
            if not any("PassSynthesizeBlockSplitDomains" in p for p in self.ir_graph.pass_log):
                if preserved_solver_ids:
                    orig_nodes = list(self.ir_graph.nodes)
                    temp_pass_nodes = [nd for nd in orig_nodes if id(nd) not in preserved_solver_ids]
                    if temp_pass_nodes:
                        self.ir_graph.nodes = temp_pass_nodes
                        PassSynthesizeBlockSplitDomains(min_snr_db=self.min_snr_db, node_arch="rtx5090").run(self.ir_graph)
                        if len(self.ir_graph.nodes) == len(temp_pass_nodes):
                            synth_iter = iter(self.ir_graph.nodes)
                            self.ir_graph.nodes = [
                                nd if id(nd) in preserved_solver_ids else next(synth_iter)
                                for nd in orig_nodes
                            ]
                        else:
                            # Domain synthesis expanded non-solver nodes; keep original order with BF16 domains on remaining linear nodes
                            self.ir_graph.nodes = orig_nodes
                            for nd in self.ir_graph.nodes:
                                if int(nd.kind) in (MG_OP_LINEAR, MG_OP_LINEAR_PUBLISH) and "linear_domain" not in nd.attrs:
                                    dom_bf = MixedTensorDomain.uniform(max(1, int(nd.u[2])), TensorAtom.BF16)
                                    nd.attrs["linear_domain"] = (dom_bf, dom_bf)
                    else:
                        self.ir_graph.pass_log.append("PassSynthesizeBlockSplitDomains(solver_preserved)")
                else:
                    PassSynthesizeBlockSplitDomains(min_snr_db=self.min_snr_db, node_arch="rtx5090").run(self.ir_graph)
            for ni, (orig_ins, typed_ec) in prepacked_fp8.items():
                if ni < len(self.ir_graph.nodes) and "contract" in self.ir_graph.nodes[ni].attrs:
                    self.ir_graph.nodes[ni].inputs = orig_ins
                    self.ir_graph.nodes[ni].attrs["contract"] = typed_ec
            PassVerifyTypedDomains().run(self.ir_graph)

            produced = {o for nd in self.ir_graph.nodes for o in nd.outputs if o is not None}
            consumed_order: list[str] = []
            for nd in self.ir_graph.nodes:
                for inp in nd.inputs:
                    if inp is not None and inp not in produced and inp not in consumed_order:
                        consumed_order.append(inp)
            self.ph_names = list(input_names) if input_names is not None else consumed_order
            self.user_ph_names = [nm for nm in self.ph_names if nm not in self.param_tensors]
            self.out_names = (
                list(output_names) if output_names is not None
                else [o for o in (self.ir_graph.nodes[-1].outputs if self.ir_graph.nodes else ()) if o is not None]
            )
        else:
            ep = self._normalize_to_exported_program(graph_or_program, sample_inputs)
            try:
                self.ir_graph = lower_fx_to_mesh_ir(ep, hardware="rtx5090", min_snr_db=self.min_snr_db, world_size=self.world_size)
            except NotImplementedError as exc:
                raise UnsupportedMeshIROpError(f"Cannot lower FX graph to MeshIRGraph on SM120 (zero fallbacks allowed): {exc}") from exc
            for fx_nd in ep.graph_module.graph.nodes:
                if isinstance(v_meta := fx_nd.meta.get("val"), torch.Tensor):
                    self._fx_val_dtypes[fx_nd.name] = v_meta.dtype
            self.ph_names = [n.name for n in ep.graph_module.graph.nodes if n.op == "placeholder"]
            sig = getattr(ep, "graph_signature", None)
            if sig is not None and hasattr(sig, "input_specs"):
                sd, consts = getattr(ep, "state_dict", {}) or {}, getattr(ep, "constants", {}) or {}
                for spec in sig.input_specs:
                    nm, tgt = spec.arg.name, getattr(spec, "target", None)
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
                [x.name for x in flat_out if hasattr(x, "name")] if isinstance(flat_out, (tuple, list))
                else ([flat_out.name] if hasattr(flat_out, "name") else [])
            )

        self.ir_passes = tuple(self.ir_graph.pass_log)
        self.op_descs: tuple[Sm120OpDesc, ...] = ()
        self.slot_names: tuple[str, ...] = ()
        self.slot_bytes: tuple[int, ...] = ()
        self.slot_alias_base: tuple[int, ...] = ()
        self.slot_alias_offset: tuple[int, ...] = ()
        self.aux_i64: tuple[int, ...] = ()
        self.aux_f32: tuple[float, ...] = ()
        self.num_io = self.num_slots = self.arena_bytes = self.scratch_bytes = 0
        self._needs_fa4 = False
        self._io_param_slots, self._io_output_specs = [], []
        self.page_table_plan, self.program_id, self.shared_page_table_buf = page_table_plan, program_id, shared_page_table_buf
        self._shared_pt_slot, self._persistent_port_slots = -1, {}
        self._persistent_own_bufs, self._persistent_dev_bufs, self._step_stage_bufs, self._cu_memcpy_dtod_async = [], {}, [], None

        from .fx_lower import lift_mesh_ir_to_tile_graph
        from .graph_lowering_dp import compile_to_solved_tile_graph
        from .hardware_model import RTX_5090_NODE

        self._fold_static_weight_packs()
        lift_mesh_ir_to_tile_graph(self.ir_graph)
        solved = compile_to_solved_tile_graph(
            self.ir_graph,
            RTX_5090_NODE,
            input_names=self.user_ph_names,
            output_names=self.out_names,
            state_pairs=state_pairs,
            persistent_ports=persistent_ports,
        )
        self._compile_ir_to_native_schedule(solved)
        self.fused_ops = self.num_ops = len(self.op_descs)

    @classmethod
    def from_solved_tile_graph(
        cls, solved: Any, *, use_cuda_graph: bool = True, param_tensors: dict[str, torch.Tensor] | None = None,
        ir_graph: Any = None, workspace: Optional[SM120DraftWorkspaceManager] = None,
        page_table_plan: Any = None, program_id: str | None = None,
        shared_page_table_buf: Optional[torch.Tensor] = None,
        world_size: int = 1, rank: int = 0, wire_codec: str = "had6_pk",
        collective_transport: Any = None, fabric: Any = None, participants: Sequence[int] | None = None,
    ) -> "CompiledSM120MeshGraph":
        """Build a native SM120 CUDA-Graph executor directly from a ``SolvedTileGraph``."""
        from .numerics_ir import MeshIRGraph
        obj = cls.__new__(cls)
        obj.min_snr_db, obj.use_cuda_graph, obj.world_size = 28.0, bool(use_cuda_graph), max(1, int(world_size))
        obj.solved_tile_graph, obj.rank, obj.wire_codec_name = solved, int(rank), str(wire_codec)
        obj.collective_transport, obj.fabric = collective_transport, fabric
        obj.participants = tuple(participants) if participants is not None else None
        obj.collective_bindings, obj.solver_artifacts, obj.total_exposed_comm_us = (), (), 0.0
        obj.workspace = workspace or SM120DraftWorkspaceManager("compiled_sm120_mesh_graph")
        obj._lib, obj._handle, obj._device = None, 0, None
        obj._device_params, obj._out_bufs, obj._io_ptrs_buf, obj._cu_func_entries = [], [], None, []
        obj.param_tensors, obj._fx_val_dtypes = dict(param_tensors or {}), {}
        obj.ph_names, obj.out_names = list(solved.input_edges), list(solved.output_edges)
        obj.user_ph_names = [nm for nm in solved.input_edges if nm not in obj.param_tensors]
        obj.ir_graph = ir_graph if ir_graph is not None else MeshIRGraph(nodes=[], values={})
        obj.ir_passes = tuple(getattr(obj.ir_graph, "pass_log", ()))
        obj.op_descs = obj.slot_names = obj.slot_bytes = obj.slot_alias_base = obj.slot_alias_offset = ()  # type: ignore[assignment]
        obj.aux_i64, obj.aux_f32, obj._needs_fa4 = (), (), False
        obj.num_io = obj.num_slots = obj.arena_bytes = obj.scratch_bytes = 0
        obj._io_param_slots, obj._io_output_specs = [], []
        obj.page_table_plan, obj.program_id, obj.shared_page_table_buf = page_table_plan, program_id, shared_page_table_buf
        obj._shared_pt_slot, obj._persistent_port_slots = -1, {}
        obj._persistent_own_bufs, obj._persistent_dev_bufs, obj._step_stage_bufs, obj._cu_memcpy_dtod_async = [], {}, [], None
        obj._compile_ir_to_native_schedule(solved)
        obj.fused_ops = obj.num_ops = len(obj.op_descs)
        return obj

    @staticmethod
    def _normalize_to_exported_program(graph_or_program: Any, sample_inputs: Sequence[torch.Tensor] | None) -> Any:
        if hasattr(graph_or_program, "graph_signature") and hasattr(graph_or_program, "graph_module"):
            return graph_or_program
        if isinstance(graph_or_program, (torch.fx.GraphModule, torch.nn.Module)):
            if sample_inputs is not None:
                return torch.export.export(graph_or_program, tuple(sample_inputs))
            if isinstance(graph_or_program, torch.fx.GraphModule):
                return _GraphModuleExportAdapter(graph_or_program)
            raise ValueError("Compiling an nn.Module with CompiledSM120MeshGraph requires sample_inputs=(...).")
        raise TypeError(f"CompiledSM120MeshGraph expects MeshIRGraph, ExportedProgram, GraphModule, or nn.Module; got {type(graph_or_program).__name__}")

    def _val_is_i64(self, name: Optional[str]) -> bool:
        if name is None:
            return False
        if (dt := self._fx_val_dtypes.get(name)) is not None:
            return dt == torch.int64
        pt = self.param_tensors.get(name)
        return pt is not None and pt.dtype == torch.int64

    def _val_is_f32(self, name: Optional[str]) -> bool:
        if name is None:
            return False
        if (dt := self._fx_val_dtypes.get(name)) is not None:
            return dt == torch.float32
        v = self.ir_graph.values.get(name)
        return v is not None and int(v.mg_dtype) == MG_DTYPE_F32

    def _resolve_alias_chain(self, name: str) -> tuple[str, int]:
        vals, cur, off, seen = self.ir_graph.values, name, 0, set()
        while cur not in seen:
            seen.add(cur)
            v = vals.get(cur)
            if v is None or v.alias_of is None:
                return cur, off
            off += int(v.alias_byte_off)
            cur = v.alias_of
        return name, 0

    def _elaborate_collective_binding(
        self,
        *,
        op_index: int,
        kind: str,
        rows: int,
        cols: int,
        k_dim: int,
        slot_in: int,
        slot_out: int,
        attrs: dict[str, Any],
    ) -> SM120CollectiveBinding:
        """Compile & linearly verify a Level-2 async collective binding via TileMonoidIR."""
        from .algebra import (
            ALG_C0_COMM,
            ALG_C1_LIFTED,
            ALG_C2_INTERVAL,
            RED_AFFINE_SCAN_F32,
            RED_ONLINE_SOFTMAX_F32,
            RED_SUM_F32,
            REGISTRY as ALG_REG,
        )
        from .basis_gauge_types import check_tile_transfer_edge
        from .codec_algebra import CodecExpr
        from .fabric_flow_ir import (
            WIRE_CODEC_BF16, WIRE_CODEC_HAD6_PK, WIRE_CODEC_HAD8, WIRE_CODEC_HAD8_GATHER,
            MemorySpace, Placement, TileTransferEdge, WireCodecSpec,
        )
        from .hardware_model import RTX_5090_NODE
        from .tile_monoid_ir import (
            ClusterCollectiveSpec,
            build_ws1_ws2_fabric,
            compile_tile_monoid_program,
            lift_contract_to_tile_ir,
        )

        ck_key = str(kind).strip().lower()
        if ck_key not in _SM120_COLLECTIVE_KINDS:
            raise ValueError(f"Unknown SM120 collective kind {kind!r} at op_index={op_index}")
        norm_kind = _SM120_COLLECTIVE_KINDS[ck_key]

        req_alg = int(attrs.get("alg_class", ALG_C1_LIFTED if norm_kind == "cp_softmax" else ALG_C0_COMM))
        if req_alg == ALG_C1_LIFTED:
            alg_op = ALG_REG[RED_ONLINE_SOFTMAX_F32]
        elif req_alg == ALG_C2_INTERVAL:
            alg_op = ALG_REG[RED_AFFINE_SCAN_F32]
        else:
            alg_op = ALG_REG[RED_SUM_F32]

        wc_expr = attrs.get("wire_codec_expr") or attrs.get("codec_expr") or (attrs.get("wire_codec") if isinstance(attrs.get("wire_codec"), CodecExpr) else None)
        if isinstance(wc_expr, CodecExpr):
            wire_codec = WireCodecSpec.from_codec_expr(wc_expr)
        elif isinstance(attrs.get("wire_codec"), WireCodecSpec):
            wire_codec = attrs["wire_codec"]
        else:
            wc_name = str(attrs.get("wire_codec", self.wire_codec_name)).strip().lower()
            wire_codec = {"had8_gather": WIRE_CODEC_HAD8_GATHER, "had8": WIRE_CODEC_HAD8, "bf16": WIRE_CODEC_BF16, "had6_pk": WIRE_CODEC_HAD6_PK}.get(wc_name, WireCodecSpec(name=wc_name))

        eff_fabric = self.fabric
        if eff_fabric is None and self.world_size > 2:
            eff_fabric = build_ws1_ws2_fabric()
        spec = ClusterCollectiveSpec(
            world_size=self.world_size,
            rank=self.rank,
            group_name=str(attrs.get("group_name", f"sm120_{norm_kind}_ws{self.world_size}")),
            transport=str(attrs.get("transport", "pcie_p2p" if eff_fabric is None else "ws1_ws2_2d_dual_rail")),
            alg_op=alg_op,
            wire_codec=wire_codec,
            link_bw_gbs=float(attrs.get("link_bw_gbs", 56.0)),
            link_latency_us=float(attrs.get("link_latency_us", 2.5)),
            pipeline_tiles=int(attrs.get("pipeline_tiles", 0)),
        )
        m_e, n_e, k_e = max(1, int(rows)), max(1, int(cols)), max(1, int(k_dim))
        raw_te = attrs.get("transfer_edge")
        if isinstance(raw_te, TileTransferEdge):
            t_edge = raw_te
        else:
            mk_def = "c1_online_softmax" if req_alg == ALG_C1_LIFTED else ("c2_affine_scan" if req_alg == ALG_C2_INTERVAL else ("overwrite" if norm_kind in ("allgather", "all_to_all", "p2p") else "c0_sum"))
            mk = str(attrs.get("monoid_kind", attrs.get("monoid", mk_def))).strip().lower()
            src_b, dst_b = ("had64" if bool(attrs.get("src_fwht64", False)) else "identity"), ("had64" if bool(attrs.get("dst_fwht64", False)) else "identity")
            peer_id = (self.rank + 1) % max(1, self.world_size)
            t_edge = TileTransferEdge(
                edge_id=f"sm120_{norm_kind}_op{op_index}_r{self.rank}_w{self.world_size}",
                src=Placement(node_id=self.rank, device_id=self.rank, space=MemorySpace.HBM),
                dst=Placement(node_id=peer_id, device_id=peer_id, space=MemorySpace.HBM),
                num_rows=m_e, row_elems=n_e, wire_codec=wire_codec, monoid_kind=mk, alg_class=int(alg_op.alg_class),
                src_basis=src_b, dst_basis=dst_b,
                skip_encode_fwht=(src_b == "had64" and wire_codec.is_orthogonal),
                skip_decode_fwht=(dst_b == "had64" and wire_codec.is_orthogonal),
            )
        check_tile_transfer_edge(t_edge)
        ec = TensorContract.from_matmul((m_e, k_e), (n_e, k_e), trans_b=True)
        prog = compile_tile_monoid_program(
            lift_contract_to_tile_ir(ec),
            RTX_5090_NODE,
            collective=spec,
            fabric=eff_fabric,
            participants=self.participants,
        )
        push_sym, wait_sym = _resolve_sm120_collective_symbols(alg_op.alg_class, wire_codec.name)
        codec_id, monoid_id = _resolve_sm120_collective_descriptor_ids(alg_op.alg_class, wire_codec.name)
        return SM120CollectiveBinding(
            op_index=int(op_index),
            kind=norm_kind,
            alg_class=int(alg_op.alg_class),
            red_op=int(alg_op.op),
            wire_codec=wire_codec.name,
            native_push_symbol=push_sym,
            native_wait_symbol=wait_sym,
            slot_in=int(slot_in),
            slot_out=int(slot_out),
            rows=m_e,
            cols=n_e,
            pipeline_tiles=int(prog.collective_spec.pipeline_tiles if prog.collective_spec else 1),
            est_exposed_comm_us=float(prog.est_exposed_comm_us),
            collective_schedule=prog.collective_schedule,
            fabric_schedule=prog.fabric_schedule,
            wire_codec_id=codec_id,
            monoid_op_id=monoid_id,
            transfer_edge=t_edge,
        )

    def _fold_static_weight_packs(self) -> None:
        """Compile-time constant-folding of static ``MG_OP_TRANSPOSE`` + ``pack_domain`` ops (zero runtime weight packing)."""
        try:
            from .eager_guard import allow_compiler_frontend as _allow_fe
        except ImportError:
            import contextlib as _ctxlib
            _allow_fe = _ctxlib.nullcontext  # type: ignore[assignment]
        kept = []
        with _allow_fe("sm120_fold_static_weight_packs"):
            # 1. Fold static 2D MG_OP_TRANSPOSE on parameter tensors (e.g. trans_b=False -> [N, K])
            pre_nodes = []
            for nd in self.ir_graph.nodes:
                if (
                    int(nd.kind) == MG_OP_TRANSPOSE
                    and nd.inputs
                    and nd.inputs[0] in self.param_tensors
                    and int(nd.u[2]) == 1
                    and int(nd.u[4]) in (0, 1)
                    and nd.outputs
                    and nd.outputs[0] is not None
                ):
                    src_t = self.param_tensors[nd.inputs[0]].detach()
                    a_d, b_d = int(nd.u[0]), int(nd.u[1])
                    self.param_tensors[nd.outputs[0]] = src_t.reshape(a_d, b_d).t().contiguous()
                    continue
                pre_nodes.append(nd)

            # 2. Materialize static int32 permutation buffers for any dynamic pack / fused pack node
            for nd in pre_nodes:
                for _ak in ("pack_domain", "rmsnorm_pack_domain", "act_mul_pack_domain"):
                    ps = nd.attrs.get(_ak)
                    if ps is not None and ps.get("perm_buf") and ps.get("perm_indices") and ps["perm_buf"] not in self.param_tensors:
                        self.param_tensors[ps["perm_buf"]] = torch.tensor(list(ps["perm_indices"]), dtype=torch.int32)

            # 3. Constant-fold pack_domain on static parameter tensors (applying perm_indices & K_raw -> K_pad!)
            for nd in pre_nodes:
                if "pack_domain" not in nd.attrs or not nd.inputs or nd.inputs[0] not in self.param_tensors:
                    kept.append(nd)
                    continue
                ps = nd.attrs["pack_domain"]
                pk, src = ps["kind"], self.param_tensors[nd.inputs[0]].detach()
                rows, K, k_bf16 = int(ps["rows"]), int(ps["K"]), int(ps.get("k_bf16", 0))
                K_raw = int(ps.get("K_raw", K))
                perm_idx = ps.get("perm_indices") or ()
                mat = src.reshape(rows, K_raw)
                if perm_idx and len(perm_idx) == K_raw:
                    mat = mat[:, torch.tensor(list(perm_idx), dtype=torch.long, device=mat.device)].contiguous()
                if K_raw < K:
                    pad_m = torch.zeros((rows, K), dtype=mat.dtype, device=mat.device)
                    pad_m[:, :K_raw] = mat
                    mat = pad_m
                if pk == "pack_mixed_bf16_nvfp4":
                    if k_bf16 > 0 and nd.outputs[0] is not None:
                        self.param_tensors[nd.outputs[0]] = mat[:, :k_bf16].to(torch.bfloat16).contiguous()
                    fp4_p, sf_p, _ = quantize_nvfp4_blk16(mat[:, k_bf16:].contiguous())
                    self.param_tensors[nd.outputs[1]], self.param_tensors[nd.outputs[2]] = fp4_p, sf_p
                elif pk == "quant_tensor_fp8":
                    mat_f = mat.float()
                    sc = (mat_f.abs().amax().clamp(min=1e-8) / 448.0).reshape(1).contiguous()
                    q = (mat_f / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
                    self.param_tensors[nd.outputs[0]], self.param_tensors[nd.outputs[1]] = q, sc
                elif pk == "quant_row_fp8":
                    self.param_tensors[nd.outputs[0]], self.param_tensors[nd.outputs[1]] = quantize_per_row_fp8(mat)
                elif pk == "quant_row_i8":
                    self.param_tensors[nd.outputs[0]], self.param_tensors[nd.outputs[1]] = quantize_per_row_i8(mat)
                else:
                    kept.append(nd)
        self.ir_graph.nodes = kept

    def _compile_ir_to_native_schedule(self, solved: Any) -> None:
        self.solved_tile_graph = solved
        vals = self.ir_graph.values
        slot_of: dict[str, int] = {}
        slot_names: list[str] = []
        slot_bytes: list[int] = []
        slot_alias_base: list[int] = []
        slot_alias_offset: list[int] = []

        def _val_nbytes(nm: str) -> int:
            if (se := solved.edges.get(nm)) is not None and int(se.nbytes) > 0:
                return int(se.nbytes)
            v = vals.get(nm)
            if v is not None and int(v.nbytes) > 0:
                return int(v.nbytes)
            pt = self.param_tensors.get(nm)
            return int(pt.numel() * pt.element_size()) if pt is not None else _ARENA_ALIGN_BYTES

        def _add_slot(nm: str, nbytes: int, alias_base: int = -1, alias_off: int = 0) -> int:
            sid = len(slot_names)
            slot_of[nm] = sid
            slot_names.append(nm)
            slot_bytes.append(max(0, int(nbytes)))
            slot_alias_base.append(int(alias_base))
            slot_alias_offset.append(int(alias_off))
            return sid

        use_shared_pt = self.page_table_plan is not None
        prog_offsets, pers_offsets, pt_total_bytes = {}, {}, 0
        if use_shared_pt:
            if self.program_id is None:
                if len(self.page_table_plan.program_ids) != 1:
                    raise ValueError("program_id is required for multi-program CooperativePageTablePlan")
                self.program_id = self.page_table_plan.program_ids[0]
            if self.program_id not in self.page_table_plan.program_buffer_offsets:
                raise KeyError(f"Unknown program_id {self.program_id!r} in CooperativePageTablePlan")
            prog_offsets = dict(self.page_table_plan.program_buffer_offsets[self.program_id])
            pers_offsets = dict(self.page_table_plan.persistent_offsets)
            pt_total_bytes = int(self.page_table_plan.total_page_table_bytes)
            if self.shared_page_table_buf is not None and int(self.shared_page_table_buf.numel() * self.shared_page_table_buf.element_size()) < pt_total_bytes:
                raise ValueError(f"shared_page_table_buf too small (< {pt_total_bytes}B)")

        ports = tuple(getattr(solved, "persistent_state_ports", ()) or ())
        self.user_ph_names = [nm for nm in self.user_ph_names if nm not in {p.in_edge for p in ports}]
        direct_pers_alias: dict[str, tuple[str, int]] = {}
        writeback_pairs: list[tuple[str, str]] = []
        for p in ports:
            in_ok, out_ok = p.in_edge in solved.edges, p.out_edge in solved.edges
            psz = max(int(p.size_bytes), _val_nbytes(p.in_edge) if in_ok else 0, _val_nbytes(p.out_edge) if out_ok else 0)
            if in_ok and out_ok and p.in_edge != p.out_edge:
                direct_pers_alias[p.in_edge] = (p.port_id, psz)
                writeback_pairs.append((p.out_edge, p.in_edge))
            elif in_ok:
                direct_pers_alias[p.in_edge] = (p.port_id, psz)
            elif out_ok:
                direct_pers_alias[p.out_edge] = (p.port_id, psz)

        _cod_dt = {"f32": torch.float32, "fp32": torch.float32, "i32": torch.int32, "u32": torch.int32, "i8": torch.int8, "int8": torch.int8, "fp8": torch.uint8, "fp8_e4m3": torch.uint8, "mxfp8": torch.uint8}
        for nm in self.user_ph_names:
            _add_slot(nm, _val_nbytes(nm))
        self._io_param_slots = [(_add_slot(nm, _val_nbytes(nm)), nm) for nm in (*solved.weight_edges, *self.param_tensors.keys()) if nm in self.param_tensors and nm in solved.edges and nm not in slot_of]
        self._shared_pt_slot = _add_slot("__shared_page_table__", max(1, pt_total_bytes)) if use_shared_pt else -1
        self._persistent_port_slots, self._persistent_own_bufs = {}, []
        for p in ports:
            if p.port_id in self._persistent_port_slots:
                continue
            psz = max(int(p.size_bytes), _val_nbytes(p.in_edge) if p.in_edge in solved.edges else 0, _val_nbytes(p.out_edge) if p.out_edge in solved.edges else 0, _ARENA_ALIGN_BYTES)
            if use_shared_pt:
                self._persistent_port_slots[p.port_id] = (self._shared_pt_slot, int(pers_offsets[p.port_id]), psz)
            else:
                psid = _add_slot(f"__persistent_port_{p.port_id}", psz)
                self._persistent_own_bufs.append((psid, p.port_id, psz))
                self._persistent_port_slots[p.port_id] = (psid, 0, psz)
        for out_nm in self.out_names:
            if out_nm not in slot_of and out_nm not in direct_pers_alias:
                _add_slot(out_nm, _val_nbytes(out_nm))
        for src_nm, _ in writeback_pairs:
            if use_shared_pt and src_nm not in slot_of and src_nm not in prog_offsets:
                sz_s = max(_ARENA_ALIGN_BYTES, _val_nbytes(src_nm))
                self._persistent_own_bufs.append((_add_slot(src_nm, sz_s), f"__wb_src_{src_nm}", sz_s))
        self.num_io = len(slot_names)
        for edge_nm, (port_id, psz) in direct_pers_alias.items():
            if edge_nm not in slot_of:
                b_sid, b_off, _ = self._persistent_port_slots[port_id]
                _add_slot(edge_nm, psz, alias_base=b_sid, alias_off=b_off)
        self._io_output_specs = []
        for out_nm in self.out_names:
            se, ov = solved.edges.get(out_nm), vals.get(out_nm)
            out_sh = tuple(int(x) for x in se.shape) if (se is not None and se.shape) else (tuple(int(x) for x in ov.shape) if ov is not None else ())
            out_dt = self._fx_val_dtypes.get(out_nm) or (_cod_dt.get(str(se.state.exec_codomain).lower(), torch.bfloat16) if se is not None else (_mg_dtype_to_torch(int(ov.mg_dtype)) if ov is not None else torch.bfloat16))
            self._io_output_specs.append((slot_of[out_nm], out_nm, out_sh, out_dt))
        total_arena_bytes = pt_total_bytes if use_shared_pt else int(getattr(solved, "total_arena_bytes", 0))
        arena_root = self._shared_pt_slot if use_shared_pt else (_add_slot("__wave_arena_slab", max(1, total_arena_bytes)) if total_arena_bytes > 0 else -1)
        for nm, se in solved.edges.items():
            if nm not in slot_of:
                off_e = int(prog_offsets[nm]) if (use_shared_pt and nm in prog_offsets) else (int(se.arena_offset_bytes) if (not use_shared_pt and arena_root >= 0) else -1)
                _add_slot(nm, int(se.nbytes), alias_base=arena_root if off_e >= 0 else -1, alias_off=max(0, off_e))

        def _ensure_slot(nm: Optional[str]) -> int:
            if nm is None:
                return -1
            if nm in slot_of:
                return slot_of[nm]
            rn, roff = self._resolve_alias_chain(nm)
            if rn != nm:
                return _add_slot(nm, _val_nbytes(nm), alias_base=_ensure_slot(rn), alias_off=roff)
            return _add_slot(nm, _val_nbytes(nm))

        scratch_offsets: dict[str, int] = dict(prog_offsets) if use_shared_pt else dict(getattr(solved, "scratch_offsets", {}) or {})
        scratch_spec_by_id: dict[str, Any] = {sp.scratch_id: sp for sp in getattr(solved, "scratch_specs", ())}

        _SOLVED_REQUIRED_SCRATCH = frozenset({"splitk_partial", "c2_chunk_a", "c2_chunk_b"})

        def _bind_solved_scratch_slot(sop: Any, purpose: str, fallback_tag: str, nbytes: int, live_slots: tuple[int, ...] = ()) -> int:
            req = max(1, int(nbytes))
            if sop is not None and arena_root >= 0:
                alt_sfx = "_gate_up" if purpose == "gate_up_scratch" else None
                for sid_name in getattr(sop, "scratch_ids", ()):
                    spec = scratch_spec_by_id.get(sid_name)
                    if not ((spec is not None and str(spec.purpose) == purpose) or sid_name.endswith(f"_{purpose}") or (alt_sfx is not None and sid_name.endswith(alt_sfx))):
                        continue
                    off = scratch_offsets.get(sid_name)
                    if off is None and not use_shared_pt and purpose in _SOLVED_REQUIRED_SCRATCH:
                        raise KeyError(f"SolvedTileOp {getattr(sop, 'op_id', '?')!r} scratch {sid_name!r} ({purpose}) missing from solved.scratch_offsets")
                    if off is not None and off >= 0 and (spec is None or int(spec.size_bytes) >= req) and off + req <= total_arena_bytes:
                        if any(s >= 0 and slot_alias_base[s] == arena_root and not (off + req <= slot_alias_offset[s] or slot_alias_offset[s] + slot_bytes[s] <= off) for s in live_slots):
                            continue
                        return slot_of[sid_name] if sid_name in slot_of else _add_slot(sid_name, req, alias_base=arena_root, alias_off=off)
            if sop is not None and not use_shared_pt and purpose in _SOLVED_REQUIRED_SCRATCH:
                raise KeyError(f"SolvedTileOp {getattr(sop, 'op_id', '?')!r} missing required WaveArenaIR scratch slot for purpose={purpose!r} ({req}B)")
            return _add_slot(fallback_tag, max(_ARENA_ALIGN_BYTES, req))

        # 3. Lower EVERY IRNode -> Sm120OpDesc (FAIL CLOSED on any unsupported node!)
        descs: list[Sm120OpDesc] = []
        collective_bindings: list[SM120CollectiveBinding] = []
        solver_artifacts: list[Any] = []
        aux_i64: list[int] = []
        aux_f32: list[float] = []
        max_scratch = 0
        self._needs_fa4 = False

        def _emit_named_cu_func(
            src: Any,
            *,
            grid: tuple[int, int, int],
            in_slot_by_name: dict[str, int],
            out_slot_by_name: dict[str, int],
            scalar_by_name: dict[str, Any],
            shape_dims: dict[str, int] | None = None,
        ) -> None:
            args_list: list[Any] = []
            in_sp: list[tuple[int, int]] = []
            out_sp: list[tuple[int, int]] = []
            for pidx, (pname, pctype) in enumerate(zip(src.param_names, src.param_ctypes)):
                if pname in in_slot_by_name:
                    in_sp.append((in_slot_by_name[pname], pidx))
                    args_list.append(0)
                elif pname in out_slot_by_name:
                    out_sp.append((out_slot_by_name[pname], pidx))
                    args_list.append(0)
                elif pname in scalar_by_name:
                    args_list.append(scalar_by_name[pname])
                elif pctype == "ptr":
                    args_list.append(0)
                else:
                    raise UnsupportedMeshIROpError(
                        f"Missing binding for solver kernel {src.kernel_name!r} param {pname!r} ({pctype})"
                    )
            descs.append(
                self._build_cu_func_op_desc(
                    src,
                    grid=grid,
                    args=args_list,
                    in_slot_params=in_sp,
                    out_slot_params=out_sp,
                    shape_dims=shape_dims,
                )
            )

        from .codec_algebra import CodecExpr
        from .contract_ir import EpilogueSpec
        from .hardware_model import RTX_5090_NODE
        from .solver_dispatch import EMITTERS, solve_and_lower
        from .tile_monoid_ir import LoweringISA, TileMonoidProgram, lift_affine_scan_to_tile_ir, lift_contract_to_tile_ir, type_check_program

        def _contract_is_std_contig(ec: Any) -> bool:
            m_i, n_i, k_i = int(ec.M), int(ec.N), int(ec.K)
            a_ok = (m_i <= 1 or int(ec.stride_a_m) == (1 if ec.trans_a else k_i)) and (k_i <= 1 or int(ec.stride_a_k) == (m_i if ec.trans_a else 1))
            b_ok = (n_i <= 1 or int(ec.stride_b_n) == (k_i if ec.trans_b else 1)) and (k_i <= 1 or int(ec.stride_b_k) == (1 if ec.trans_b else n_i))
            o_ok = (m_i <= 1 or int(ec.stride_o_m) == n_i) and (n_i <= 1 or int(ec.stride_o_n) == 1)
            bat_ok = int(ec.total_batch) <= 1 or ((not ec.batch_strides_a or int(ec.batch_strides_a[-1]) == m_i * k_i) and (not ec.batch_strides_b or int(ec.batch_strides_b[-1]) == n_i * k_i))
            return a_ok and b_ok and o_ok and bat_ok

        def _emit_solver_c0_linear(
            idx: int, nd: Any, *, batch: int, M: int, N: int, K: int, a_nm: str, b_nm: str | None, out_nm: str,
            c_nm: str | None = None, alpha: float = 1.0, beta: float = 0.0, softcap: float = 0.0, act_str: str = "",
            weight_codec: Any = None, out_bf16: bool = True, act_codomain: str = "bf16",
            trans_a: bool = False, trans_b: bool = True, sop: Any = None,
        ) -> None:
            act_cod = str(act_codomain).strip().lower()
            a_atom = TensorAtom.FP8_E4M3 if act_cod in ("fp8", "fp8_e4m3") else (TensorAtom.INT8_SYM if act_cod in ("i8", "int8") else (TensorAtom.FP32 if act_cod in ("f32", "fp32") else TensorAtom.BF16))
            b_atom = TensorAtom.FP32 if (weight_codec is None and b_nm is not None and self._val_is_f32(b_nm)) else TensorAtom.BF16
            out_atom = TensorAtom.BF16 if out_bf16 else TensorAtom.FP32
            eff_beta, eff_act = (float(beta) if (c_nm is not None and beta != 0.0) else 0.0), str(act_str).strip().lower()
            sop_tp = sop.tile_program if sop is not None else None
            pc = sop_tp if sop_tp is not None else nd.attrs.get("tile_program")
            prog, reused_sop_tp = None, False
            if (
                pc is not None and getattr(pc, "kind", "") in ("gemm", "contract")
                and (int(pc.batch), int(pc.m), int(pc.n), int(pc.k)) == (batch, M, N, K)
                and bool(dict(pc.metadata).get("trans_a", False)) == bool(trans_a)
                and bool(dict(pc.metadata).get("trans_b", True)) == bool(trans_b)
                and len(pc.inputs) >= 2 and pc.inputs[0].primary_atom == a_atom
                and (weight_codec is not None or pc.inputs[1].primary_atom == b_atom)
                and pc.epilogue.out_type is not None and pc.epilogue.out_type.primary_atom == out_atom
                and (pc.weight_codec == weight_codec or (weight_codec is not None and pc.weight_codec is None))
            ):
                ep_p = dict(pc.epilogue.params)
                if (float(ep_p.get("alpha", 1.0)), float(ep_p.get("beta", 0.0)), float(ep_p.get("softcap", 0.0)), str(ep_p.get("act", "")).strip().lower()) == (float(alpha), eff_beta, float(softcap), eff_act):
                    prog = _dc_replace(pc, weight_codec=weight_codec) if (weight_codec is not None and pc.weight_codec is None) else pc
                    reused_sop_tp = pc is sop_tp
            if prog is None:
                a_sh = ((batch, K, M) if trans_a else (batch, M, K)) if batch > 1 else ((K, M) if trans_a else (M, K))
                b_sh = ((batch, N, K) if trans_b else (batch, K, N)) if batch > 1 else ((N, K) if trans_b else (K, N))
                ec_lin = _dc_replace(
                    TensorContract.from_matmul(
                        a_sh, b_sh, trans_a=trans_a, trans_b=trans_b,
                        epilogue=EpilogueSpec(act=act_str, softcap=float(softcap), scale=float(alpha), scale_b=eff_beta),
                        a_domain=MixedTensorDomain.uniform(K, a_atom), b_domain=MixedTensorDomain.uniform(K, b_atom),
                    ),
                    trans_a=trans_a, trans_b=trans_b,
                )
                prog = lift_contract_to_tile_ir(ec_lin, out_domain=MixedTensorDomain.uniform(N, out_atom))
                if weight_codec is not None and prog.weight_codec is None:
                    prog = _dc_replace(prog, weight_codec=weight_codec)

            slot_a = _ensure_slot(a_nm)
            slot_o = _ensure_slot(out_nm)
            ep_in_map: dict[str, int] = {}
            if c_nm is not None:
                c_val = vals.get(c_nm)
                is_1d_bias = c_val is not None and len(c_val.shape) == 1 and int(c_val.shape[0]) == N
                if is_1d_bias:
                    ep_in_map["bias"] = _ensure_slot(c_nm)
                else:
                    ep_in_map["residual"] = _ensure_slot(c_nm)

            slot_b: int | None = None
            if weight_codec is None:
                if b_nm is None:
                    raise UnsupportedMeshIROpError(f"Node #{idx} C0 linear missing B weight input")
                slot_b = _ensure_slot(b_nm)

            def _bind_stage1_weights(src: Any) -> tuple[dict[str, int], dict[str, Any]]:
                in_map: dict[str, int] = {"A": slot_a}
                scalar_map: dict[str, Any] = {"batch": batch, "M": M, "N": N, "K": K}
                if weight_codec is not None:
                    codec_scalars = dict(nd.attrs.get("codec_scalars") or {})
                    w_buf_idx = 1
                    for pname, pctype in zip(src.param_names, src.param_ctypes):
                        if pname.startswith("W_"):
                            if pctype == "ptr":
                                if w_buf_idx >= len(nd.inputs) or nd.inputs[w_buf_idx] is None:
                                    raise UnsupportedMeshIROpError(
                                        f"Node #{idx} CodecExpr linear missing input buffer for {pname!r}"
                                    )
                                in_map[pname] = _ensure_slot(nd.inputs[w_buf_idx])
                                w_buf_idx += 1
                            else:
                                scalar_map[pname] = int(
                                    codec_scalars.get(pname, codec_scalars.get(pname[2:], 0))
                                )
                else:
                    assert slot_b is not None
                    in_map["B"] = slot_b
                return in_map, scalar_map

            if reused_sop_tp and sop is not None and sop.plan is not None and sop.lowering_isa in (LoweringISA.SM120_TC_JIT_SPLITK, LoweringISA.SM120_TC_JIT_UNSPLIT, LoweringISA.SM120_SIMT_JIT):
                type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
                art = EMITTERS[sop.lowering_isa](prog, sop.plan, RTX_5090_NODE)
            else:
                art = solve_and_lower(prog, RTX_5090_NODE)
            solver_artifacts.append(art)
            if art.isa is LoweringISA.SM120_TC_JIT_SPLITK:
                s1, s2 = art.cuda_sources
                tc1 = dict(s1.tile_config)
                bm, bn, sk = int(tc1["bm"]), int(tc1["bn"]), int(tc1["split_k"])
                sop_sk = int(sop.plan.split_factor) if (sop is not None and sop.plan is not None) else 0
                use_sop = sop if (sop_sk == sk and int(art.plan.split_factor) == sk) else None
                partial_slot = _bind_solved_scratch_slot(use_sop, "splitk_partial", f"__solver_splitk_partial_{idx}", batch * sk * M * N * 4)
                s1_in_map, s1_scalar_map = _bind_stage1_weights(s1)
                _emit_named_cu_func(
                    s1,
                    grid=((N + bn - 1) // bn, (M + bm - 1) // bm, batch * sk),
                    in_slot_by_name=s1_in_map,
                    out_slot_by_name={"Partial": partial_slot},
                    scalar_by_name=s1_scalar_map,
                    shape_dims={"batch": batch, "M": M, "N": N, "K": K},
                )
                _emit_named_cu_func(
                    s2,
                    grid=((M * N + 255) // 256, batch, 1),
                    in_slot_by_name={"Partial": partial_slot, **ep_in_map},
                    out_slot_by_name={"O": slot_o},
                    scalar_by_name={"batch": batch, "M": M, "N": N},
                    shape_dims={"batch": batch, "M": M, "N": N},
                )
            elif art.isa is LoweringISA.SM120_TC_JIT_UNSPLIT:
                s1 = art.cuda_sources[0]
                tc1 = dict(s1.tile_config)
                bm, bn = int(tc1["bm"]), int(tc1["bn"])
                s1_in_map, s1_scalar_map = _bind_stage1_weights(s1)
                _emit_named_cu_func(
                    s1,
                    grid=((N + bn - 1) // bn, (M + bm - 1) // bm, batch),
                    in_slot_by_name={**s1_in_map, **ep_in_map},
                    out_slot_by_name={"O": slot_o},
                    scalar_by_name=s1_scalar_map,
                    shape_dims={"batch": batch, "M": M, "N": N, "K": K},
                )
            elif art.isa is LoweringISA.SM120_SIMT_JIT:
                s1 = art.cuda_sources[0]
                bd = s1.launch_contract.required_block_dim if s1.launch_contract is not None else (16, 16, 1)
                tx, ty = max(1, int(bd[0])), max(1, int(bd[1]))
                s1_in_map, s1_scalar_map = _bind_stage1_weights(s1)
                _emit_named_cu_func(
                    s1,
                    grid=((N + tx - 1) // tx, (M + ty - 1) // ty, batch),
                    in_slot_by_name={**s1_in_map, **ep_in_map},
                    out_slot_by_name={"O": slot_o},
                    scalar_by_name=s1_scalar_map,
                    shape_dims={"batch": batch, "M": M, "N": N, "K": K},
                )
            else:
                raise UnsupportedMeshIROpError(
                    f"Node #{idx} solve_and_lower selected unsupported SM120 C0 ISA {art.isa!r}"
                )

        def _emit_solver_c2_affine_scan(idx: int, nd: Any, sop: Any = None) -> None:
            attrs_nd = nd.attrs
            sop_tp = sop.tile_program if sop is not None else None
            tp = sop_tp if sop_tp is not None else attrs_nd.get("tile_program")
            af = attrs_nd.get("affine_scan")
            reused_sop_tp = False
            if isinstance(af, dict):
                b_in = nd.inputs[1] if len(nd.inputs) > 1 else None
                b_val = vals.get(b_in or "")
                b_def = int(b_val.shape[0]) if (b_val is not None and len(b_val.shape) >= 3) else 1
                l_def = int(b_val.shape[1]) if (b_val is not None and len(b_val.shape) >= 3) else 1
                d_def = int(b_val.shape[2]) if (b_val is not None and len(b_val.shape) >= 3) else 1
                B_s = int(af.get("batch", nd.u[0] if (len(nd.u) > 0 and nd.u[0] > 0) else b_def))
                L_s = int(af.get("seq_len", af.get("L", nd.u[1] if (len(nd.u) > 1 and nd.u[1] > 0) else l_def)))
                D_s = int(af.get("d_state", af.get("D", nd.u[2] if (len(nd.u) > 2 and nd.u[2] > 0) else d_def)))
                is_sc = bool(af.get("is_block_scalar_gain", str(af.get("gain_mode", "diag")).strip().lower() == "scalar"))
                direction = str(af.get("direction", "forward")).strip().lower()
                b_atom = TensorAtom.FP32 if self._val_is_f32(b_in) else TensorAtom.BF16
                if (
                    isinstance(tp, TileMonoidProgram)
                    and str(tp.fold.monoid.combine_kind) == "affine_scan"
                    and int(tp.batch) == B_s and int(tp.m) == L_s and int(tp.n) == D_s
                    and bool(tp.fold.monoid.is_block_scalar_gain) == is_sc
                    and str(dict(tp.metadata).get("scan_direction", "forward")).strip().lower() == direction
                    and len(tp.inputs) >= 2 and tp.inputs[1].primary_atom == b_atom
                ):
                    prog = tp
                    reused_sop_tp = tp is sop_tp
                else:
                    prog = lift_affine_scan_to_tile_ir(B_s, L_s, D_s, is_block_scalar_gain=is_sc, direction=direction, atom=b_atom)
            elif isinstance(tp, TileMonoidProgram) and str(tp.fold.monoid.combine_kind) == "affine_scan":
                prog = tp
                reused_sop_tp = tp is sop_tp
            elif isinstance(af, TileMonoidProgram):
                prog = af
            else:
                raise UnsupportedMeshIROpError(f"Node #{idx} invalid affine_scan descriptor")

            B_s, L_s, D_s = int(prog.batch), int(prog.m), int(prog.n)
            if reused_sop_tp and sop is not None and sop.plan is not None and sop.lowering_isa in (LoweringISA.SM120_C2_CHUNKED, LoweringISA.SM120_SIMT_JIT):
                type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
                art = EMITTERS[sop.lowering_isa](prog, sop.plan, RTX_5090_NODE)
            else:
                art = solve_and_lower(prog, RTX_5090_NODE)
            solver_artifacts.append(art)
            slot_a, slot_b, slot_y = _ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1]), _ensure_slot(nd.outputs[0])
            if art.isa is LoweringISA.SM120_C2_CHUNKED:
                s1, s2 = art.cuda_sources
                splits = int(art.plan.split_factor)
                if splits < 2:
                    raise ValueError(f"{art.isa.value} requires plan.split_factor >= 2, got {splits}")
                chunk_bytes = B_s * splits * D_s * 4
                sop_sk = int(sop.plan.split_factor) if (sop is not None and sop.plan is not None) else 0
                use_sop = sop if sop_sk == splits else None
                ca_slot = _bind_solved_scratch_slot(use_sop, "c2_chunk_a", f"__c2_chunk_a_{idx}", chunk_bytes, live_slots=(slot_a, slot_b, slot_y))
                cb_slot = _bind_solved_scratch_slot(use_sop, "c2_chunk_b", f"__c2_chunk_b_{idx}", chunk_bytes, live_slots=(slot_a, slot_b, slot_y, ca_slot))
                grid, scalars = ((D_s + 127) // 128, splits, B_s), {"batch": B_s, "L": L_s, "D": D_s}
                _emit_named_cu_func(s1, grid=grid, in_slot_by_name={"A_decay": slot_a, "B_input": slot_b}, out_slot_by_name={"chunk_a": ca_slot, "chunk_b": cb_slot, "Y_out": slot_y}, scalar_by_name=scalars, shape_dims=scalars)
                _emit_named_cu_func(s2, grid=grid, in_slot_by_name={"A_decay": slot_a, "B_input": slot_b, "chunk_a": ca_slot, "chunk_b": cb_slot}, out_slot_by_name={"Y_out": slot_y}, scalar_by_name=scalars, shape_dims=scalars)
            elif art.isa is LoweringISA.SM120_SIMT_JIT:
                s1 = art.cuda_sources[0]
                _emit_named_cu_func(
                    s1,
                    grid=((D_s + 127) // 128, B_s, 1),
                    in_slot_by_name={"A_decay": slot_a, "B_input": slot_b},
                    out_slot_by_name={"Y_out": slot_y},
                    scalar_by_name={"batch": B_s, "L": L_s, "D": D_s},
                    shape_dims={"batch": B_s, "L": L_s, "D": D_s},
                )
            else:
                raise UnsupportedMeshIROpError(
                    f"Node #{idx} solve_and_lower selected unsupported SM120 C2 ISA {art.isa!r}"
                )

        def _emit_gather_gqa(idx: int, nd: Any, nb: int, blk: int, h_q: int, h_kv: int, d: int, k_ctx: int, k_base: int, u7: int, scale: float, sop: Any = None) -> None:
            nonlocal max_scratch
            if d not in _SUPPORTED_HEAD_DIMS:
                raise UnsupportedMeshIROpError(f"Node #{idx} unsupported gather-GQA head_dim={d}")
            fb_nm = nd.inputs[7] if len(nd.inputs) > 7 else None
            fb_3d = fb_nm is not None and fb_nm in vals and len(vals[fb_nm].shape) == 3
            flags = (1 if self._val_is_i64(nd.inputs[5]) else 0) | (2 if fb_3d else 0)
            lse_slot = _ensure_slot(nd.outputs[1]) if (len(nd.outputs) > 1 and nd.outputs[1] is not None) else _bind_solved_scratch_slot(sop, "fa4_lse", f"__gqa_lse_{idx}", nb * blk * h_q * 4)
            max_scratch = max(max_scratch, estimate_draft_gqa_fwd_scratch_bytes(nb, h_kv, h_q // max(1, h_kv), blk, k_ctx, d))
            descs.append(_make_op_desc(
                SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD, flags=flags,
                in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(8)],
                out_slots=[_ensure_slot(nd.outputs[0]), lse_slot],
                u=[nb, blk, h_q, h_kv, d, k_ctx, k_base, u7], f=[scale],
            ))

        _ACT_ID_TO_STR: dict[int, str] = {0: "", 1: "silu", 2: "gelu", 3: "relu"}
        _SOLVED_PW_KINDS = frozenset({"elementwise", "pointwise", "add", "sub", "mul", "add_scale", "res_scale", "silu", "gelu", "swiglu", "geglu", "relu", "sigmoid", "tanh", "softcap", "scale", "cast", "copy"})

        def _aot_bias_add(_idx: int, nd: Any, _sop: Any = None) -> bool:
            ba = nd.attrs["bias_add"]
            r_b, c_b = int(ba["rows"]), int(ba["cols"])
            descs.append(_make_op_desc(SM120_GRAPH_OP_ELEMENTWISE, flags=0, in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1])], out_slots=[_ensure_slot(nd.outputs[0])], u=[r_b * c_b, SM120_EW_ADD, c_b, 0]))
            return True

        def _aot_pack_domain(idx: int, nd: Any, _sop: Any = None) -> bool:
            attrs = nd.attrs
            if "pack_domain" in attrs:
                ps, in0, in1, in_perm, p_flags, p_eps = attrs["pack_domain"], nd.inputs[0], None, (nd.inputs[1] if len(nd.inputs) > 1 else None), 0, 0.0
            elif "rmsnorm_pack_domain" in attrs:
                ps = attrs["rmsnorm_pack_domain"]
                in0, in1, in_perm = nd.inputs[0], (nd.inputs[1] if len(nd.inputs) > 1 else None), (nd.inputs[2] if len(nd.inputs) > 2 else None)
                p_flags, p_eps = 1 | (4 if int(ps.get("add_one", 0)) else 0) | (8 if bool(ps.get("w_is_f32", False)) else 0), float(ps.get("eps", 1e-6))
            elif "act_mul_pack_domain" in attrs:
                ps = attrs["act_mul_pack_domain"]
                in0, in1, in_perm = nd.inputs[0], (nd.inputs[1] if len(nd.inputs) > 1 else None), (nd.inputs[2] if len(nd.inputs) > 2 else None)
                p_flags, p_eps = 2 | (4 if int(ps.get("act_kind", 1)) == 1 else 0), 0.0
            else:
                return False
            if (pk := ps["kind"]) not in _PACK_DOMAIN_CODE:
                raise UnsupportedMeshIROpError(f"Node #{idx} unsupported SM120 pack_domain kind={pk!r}")
            descs.append(_make_op_desc(SM120_GRAPH_OP_PACK_DOMAIN, flags=p_flags, in_slots=[_ensure_slot(in0), _ensure_slot(in1), _ensure_slot(in_perm)], out_slots=[_ensure_slot(o) for o in nd.outputs], u=[_PACK_DOMAIN_CODE[pk], int(ps["rows"]), int(ps["K"]), int(ps.get("k_bf16", 0)), int(ps.get("batch", 1)), int(ps.get("seq_len", 0)), int(ps.get("K_raw", ps["K"]))], f=[p_eps]))
            return True

        def _aot_attention(idx: int, nd: Any, sop: Any = None) -> bool:
            if "streaming_softmax" not in nd.attrs:
                return False
            sc: StreamingSoftmaxContract = nd.attrs["streaming_softmax"]
            if sc.index_gather is not None:
                ig = sc.index_gather
                if len(nd.inputs) < 7 or any(nd.inputs[k] is None for k in range(7)):
                    raise UnsupportedMeshIROpError(f"Node #{idx} streaming_softmax index_gather requires 7 inputs, got {len(nd.inputs)}")
                q_v, kd_v, ci_v = vals.get(nd.inputs[0] or ""), vals.get(nd.inputs[3] or ""), vals.get(nd.inputs[5] or "")
                if q_v is None or kd_v is None or ci_v is None:
                    raise UnsupportedMeshIROpError(f"Node #{idx} missing shapes for gather-GQA")
                nb, k_ctx = int(ci_v.shape[0]), int(ci_v.shape[1]) if len(ci_v.shape) >= 2 else 0
                tot_tok, h_q, d, h_kv = int(q_v.shape[0]), int(q_v.shape[1]), int(q_v.shape[2]), int(kd_v.shape[1])
                has_fb = len(nd.inputs) > 7 and nd.inputs[7] is not None
                u7 = (int(ig.topology_id) & 3) | (4 if has_fb else 0) | ((max(1, int(ig.sub_block_size)) & 0xFF) << 8)
                _emit_gather_gqa(idx, nd, nb, tot_tok // max(1, nb), h_q, h_kv, d, k_ctx, int(ig.k_base), u7, float(sc.scale), sop=sop)
                return True
            if int(sc.D_k) not in (64, 128, 256) or int(sc.D_v) != int(sc.D_k):
                raise UnsupportedMeshIROpError(f"Node #{idx} FA4 requires D_k==D_v in {{64,128,256}}, got ({sc.D_k}, {sc.D_v})")
            qd, kd, vd = sc.q_domain, sc.k_domain, sc.v_domain
            if qd is None or kd is None or vd is None:
                raise TypeError(f"Node #{idx} untyped streaming_softmax reached SM120 lowering")
            flav = qd.mma_flavor(kd)
            if flav == "8@8_fp8" and vd.is_uniform and vd.primary_atom == TensorAtom.FP8_E4M3:
                flav = "8@8_fp8_full"
            self._needs_fa4 = True
            causal = 1 if sc.causal else 0
            if flav == "8@8_fp8_full":
                descs.append(_make_op_desc(SM120_GRAPH_OP_FA4_TYPED, flags=causal | (1 << 4), in_slots=[_ensure_slot(nd.inputs[k]) for k in range(6)], out_slots=[_ensure_slot(nd.outputs[0])], u=[int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.total_batch), 0, int(sc.causal_diag), 0, 0], f=[float(sc.scale), 0.0]))
            elif flav in ("8@8_fp8", "8@8_i8"):
                aoff = _append_fa4_aux_strides(aux_i64, sc, packed_qk=True)
                descs.append(_make_op_desc(SM120_GRAPH_OP_FA4_TYPED, flags=causal | ((2 if flav == "8@8_fp8" else 3) << 4), in_slots=[_ensure_slot(nd.inputs[k]) for k in range(5)], out_slots=[_ensure_slot(nd.outputs[0])], u=[int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.total_batch), 0, int(sc.causal_diag), 0, aoff], f=[float(sc.scale), 0.0]))
            elif flav in ("4@4_nvfp4", "mixed_strata"):
                d_bf16 = sum(int(s.col_extent) for s in qd.strata if s.atom == TensorAtom.BF16)
                descs.append(_make_op_desc(SM120_GRAPH_OP_FA4_TYPED, flags=causal | (4 << 4), in_slots=[_ensure_slot(nd.inputs[k]) for k in range(7)], out_slots=[_ensure_slot(nd.outputs[0])], u=[int(sc.Q_len), int(sc.KV_len), int(sc.D_v), int(sc.total_batch), d_bf16, int(sc.causal_diag), int(sc.D_k) - d_bf16, 0], f=[float(sc.scale), 0.0]))
            else:
                aoff = _append_fa4_aux_strides(aux_i64, sc, packed_qk=False)
                descs.append(_make_op_desc(SM120_GRAPH_OP_FA4_BF16, flags=causal, in_slots=[_ensure_slot(nd.inputs[k]) for k in range(3)], out_slots=[_ensure_slot(nd.outputs[0]), _ensure_slot(nd.outputs[1]) if len(nd.outputs) > 1 else -1], u=[int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.total_batch), int(sc.window_size), int(sc.causal_diag), 0, aoff], f=[float(sc.scale), float(sc.softcap)]))
            return True

        def _aot_gate_up_act(idx: int, nd: Any, sop: Any = None) -> bool:
            if "dual_contract_act" in nd.attrs:
                du: DualContractionActSpec = nd.attrs["dual_contract_act"]
                M, N, K, act_gemm = int(du.M), int(du.N), int(du.K), (1 if int(du.act_kind) == 1 else 2)
                tbg, tbu = (1 if du.trans_b_g else 0), (1 if du.trans_b_u else 0)
                ldx, ldg, ldu, flags = int(du.stride_x_m), int(du.stride_wg_n if tbg else du.stride_wg_k), int(du.stride_wu_n if tbu else du.stride_wu_k), tbg | (tbu << 1)
            elif int(nd.kind) == MG_OP_GATE_UP_ACT:
                M, N, K, act_gemm, ldx, ldg, ldu, flags = int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), (1 if int(nd.u[3]) == 1 else 2), int(nd.u[2]), int(nd.u[2]), int(nd.u[2]), 3
            else:
                return False
            up_scr_slot = _ensure_slot(nd.outputs[1]) if (len(nd.outputs) > 1 and nd.outputs[1] is not None) else _bind_solved_scratch_slot(sop, "gate_up_scratch", f"__gate_up_scr_{idx}", M * N * 2)
            descs.append(_make_op_desc(SM120_GRAPH_OP_GATE_UP_ACT, flags=flags, in_slots=[_ensure_slot(nd.inputs[k]) for k in range(3)], out_slots=[_ensure_slot(nd.outputs[0]), up_scr_slot], u=[M, N, K, act_gemm, ldx, ldg, ldu, 0]))
            return True

        def _aot_head_norm_rope(_idx: int, nd: Any, _sop: Any = None) -> bool:
            if bool(nd.attrs.get("standalone_rope", False)):
                cs_f32 = 1 if self._val_is_f32(nd.inputs[1] if len(nd.inputs) > 1 else None) else 0
                descs.append(_make_op_desc(SM120_GRAPH_OP_HEAD_NORM_ROPE, flags=1 | (cs_f32 << 1), in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(4)], out_slots=[_ensure_slot(nd.outputs[0])], u=list(nd.u[:8]), f=list(nd.f[:4])))
            else:
                pos_i64 = 1 if self._val_is_i64(nd.inputs[3] if len(nd.inputs) > 3 else None) else 0
                descs.append(_make_op_desc(SM120_GRAPH_OP_HEAD_NORM_ROPE, flags=(pos_i64 << 2), in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(5)], out_slots=[_ensure_slot(nd.outputs[k] if k < len(nd.outputs) else None) for k in range(3)], u=list(nd.u[:8]), f=list(nd.f[:4])))
            return True

        def _aot_embedding(_idx: int, nd: Any, _sop: Any = None) -> bool:
            idx_nm, w_nm = nd.inputs[0], nd.inputs[1]
            B, D = int(nd.u[0]), int(nd.u[1])
            V = int(nd.u[2]) if int(nd.u[2]) > 0 else (int(vals[w_nm].shape[0]) if (w_nm and w_nm in vals) else 0)
            scale = float(nd.f[0]) if nd.f and float(nd.f[0]) != 0.0 else 1.0
            descs.append(_make_op_desc(SM120_GRAPH_OP_EMBEDDING, flags=(1 if self._val_is_i64(idx_nm) else 0) | (2 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0), in_slots=[_ensure_slot(idx_nm), _ensure_slot(w_nm)], out_slots=[_ensure_slot(nd.outputs[0])], u=[B, D, V], f=[scale]))
            return True

        def _aot_gather_rows(_idx: int, nd: Any, _sop: Any = None) -> bool:
            tbl_nm, idx_nm = nd.inputs[0], nd.inputs[1]
            descs.append(_make_op_desc(SM120_GRAPH_OP_GATHER_ROWS, flags=(1 if self._val_is_i64(idx_nm) else 0) | (2 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0), in_slots=[_ensure_slot(tbl_nm), _ensure_slot(idx_nm)], out_slots=[_ensure_slot(nd.outputs[0])], u=list(nd.u[:4])))
            return True

        def _aot_concat(_idx: int, nd: Any, _sop: Any = None) -> bool:
            descs.append(_make_op_desc(SM120_GRAPH_OP_CONCAT, in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1])], out_slots=[_ensure_slot(nd.outputs[0])], u=[int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), _mg_dtype_itemsize(int(nd.mg_dtype))]))
            return True

        def _aot_transpose(_idx: int, nd: Any, _sop: Any = None) -> bool:
            eb = int(nd.u[3]) if int(nd.u[3]) > 0 else _mg_dtype_itemsize(int(nd.mg_dtype))
            descs.append(_make_op_desc(SM120_GRAPH_OP_TRANSPOSE, in_slots=[_ensure_slot(nd.inputs[0])], out_slots=[_ensure_slot(nd.outputs[0])], u=[int(nd.u[0]), int(nd.u[1]), max(1, int(nd.u[2])), eb, int(nd.u[4]) if int(nd.u[4]) > 0 else 1]))
            return True

        def _aot_zero_f32(_idx: int, nd: Any, _sop: Any = None) -> bool:
            descs.append(_make_op_desc(SM120_GRAPH_OP_ZERO_F32, out_slots=[_ensure_slot(nd.outputs[0])], u=[int(nd.u[0]), _mg_dtype_itemsize(int(nd.mg_dtype))]))
            return True

        def _aot_draft_gather_gqa(idx: int, nd: Any, sop: Any = None) -> bool:
            nb, blk, h_q, h_kv, d, k_ctx = (int(nd.u[k]) for k in range(6))
            _emit_gather_gqa(idx, nd, nb, blk, h_q, h_kv, d, k_ctx, int(nd.attrs.get("k_base", 0)), int(nd.u[7]), float(nd.f[0]) if nd.f and float(nd.f[0]) > 0.0 else (d**-0.5), sop=sop)
            return True

        def _aot_lm_head_topk_ce_bwd(_idx: int, nd: Any, _sop: Any = None) -> bool:
            nonlocal max_scratch
            if "chunked_online_lse" in nd.attrs:
                lc: ChunkedOnlineLSEContract = nd.attrs["chunked_online_lse"]
                validate_library_compute_atom(lc.compute_atom)
                N, D, V, K_top, softcap = int(lc.N), int(lc.D), int(lc.V), int(lc.K_top), float(lc.softcap)
            else:
                N, D, V, K_top, softcap = int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), int(nd.u[3]), float(nd.attrs.get("softcap", nd.f[0] if nd.f else 30.0))
            max_scratch = max(max_scratch, estimate_lm_head_topk_ce_scratch_bytes(N, D, V))
            descs.append(_make_op_desc(SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD, flags=1 if self._val_is_i64(nd.inputs[2] if len(nd.inputs) > 2 else None) else 0, in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(5)], out_slots=[_ensure_slot(nd.outputs[k] if k < len(nd.outputs) else None) for k in range(3)], u=[N, D, V, K_top], f=[softcap]))
            return True

        def _aot_opt_adamw(_idx: int, nd: Any, _sop: Any = None) -> bool:
            attrs = nd.attrs
            if "state_update" in attrs:
                su: StateUpdateContract = attrs["state_update"]
                validate_library_compute_atom(su.compute_atom)
                validate_library_compute_atom(su.moments_atom)
                numel, mom_bf16, zero_g = int(su.numel), (1 if su.moments_atom == TensorAtom.BF16 else 0), (1 if su.zero_grad_after else 0)
                fp_vals = [float(su.max_grad_norm), float(su.lr), float(su.beta1), float(su.beta2), float(su.eps), float(su.weight_decay), 1.0, 1.0]
            else:
                numel, mom_bf16, zero_g = int(nd.u[0]), (0 if self._val_is_f32(nd.inputs[2] if len(nd.inputs) > 2 else None) else 1), (1 if attrs.get("zero_grad_after", False) else 0)
                fp_vals = [float(attrs.get("max_grad_norm", 0.0)), float(attrs.get("lr", 1e-4)), float(nd.f[0]) if len(nd.f) > 0 and nd.f[0] != 0.0 else float(attrs.get("beta1", 0.9)), float(nd.f[1]) if len(nd.f) > 1 and nd.f[1] != 0.0 else float(attrs.get("beta2", 0.95)), float(nd.f[2]) if len(nd.f) > 2 and nd.f[2] != 0.0 else float(attrs.get("eps", 1e-8)), float(nd.f[3]) if len(nd.f) > 3 else float(attrs.get("weight_decay", 0.01)), float(attrs.get("bc1_inv", 1.0)), float(attrs.get("bc2_inv", 1.0))]
            foff = len(aux_f32)
            aux_f32.extend(fp_vals)
            descs.append(_make_op_desc(SM120_GRAPH_OP_OPT_ADAMW, in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(5)], out_slots=[_ensure_slot(nd.outputs[k] if k < len(nd.outputs) else None) for k in range(3)], u=[numel, mom_bf16, zero_g, 0, foff]))
            return True

        def _aot_opt_muon_ns(_idx: int, nd: Any, _sop: Any = None) -> bool:
            nonlocal max_scratch
            attrs = nd.attrs
            if "state_update" in attrs:
                su_m: StateUpdateContract = attrs["state_update"]
                validate_library_compute_atom(su_m.compute_atom)
                rows, cols, steps = int(su_m.rows), int(su_m.cols), int(su_m.ns_steps)
                nest, zero_g, use_fp8 = (1 if su_m.nesterov else 0), (1 if su_m.zero_grad_after else 0), (1 if su_m.compute_atom == TensorAtom.FP8_E4M3 else 0)
                fp_vals = [float(su_m.lr), float(su_m.momentum), float(su_m.weight_decay), float(su_m.rms_scale), float(su_m.max_grad_norm), float(su_m.eps)]
            else:
                p_v = vals.get(nd.inputs[0] or "")
                rows = int(p_v.shape[0]) if (p_v is not None and len(p_v.shape) >= 2) else int(nd.u[0])
                cols = int(p_v.shape[1]) if (p_v is not None and len(p_v.shape) >= 2) else int(nd.u[1])
                steps, nest, zero_g = int(attrs.get("steps", 3)), (1 if attrs.get("nesterov", True) else 0), (1 if attrs.get("zero_grad_after", False) else 0)
                use_fp8 = 1 if (attrs.get("compute_dtype") == "FP8_E4M3" or attrs.get("use_fp8", False)) else 0
                fp_vals = [float(attrs.get("lr", 0.02)), float(attrs.get("momentum", 0.95)), float(attrs.get("weight_decay", 0.01)), float(attrs.get("rms_scale", 0.0)), float(attrs.get("max_grad_norm", 0.0)), float(attrs.get("eps", 1e-7))]
            is_polar_only = len(nd.inputs) < 3 or nd.inputs[2] is None
            max_scratch = max(max_scratch, estimate_muon_ns_scratch_bytes(rows, cols))
            foff = len(aux_f32)
            aux_f32.extend(fp_vals)
            descs.append(_make_op_desc(SM120_GRAPH_OP_OPT_MUON_NS, flags=1 if is_polar_only else 0, in_slots=[_ensure_slot(nd.inputs[k] if k < len(nd.inputs) else None) for k in range(4)], out_slots=[_ensure_slot(nd.outputs[0]) if nd.outputs else -1], u=[rows, cols, steps, nest, zero_g, use_fp8, foff], f=[fp_vals[5]]))
            return True

        def _aot_transfer(_idx: int, nd: Any, sop: Any = None) -> bool:
            attrs: dict[str, Any] = {}
            if sop is not None and sop.tile_program is not None:
                attrs.update(dict(sop.tile_program.metadata))
            if nd is not None and isinstance(getattr(nd, "attrs", None), dict):
                attrs.update(nd.attrs)
            if sop is not None:
                attrs.update(dict(sop.attrs))
            in_nm = sop.in_edges[0] if (sop is not None and sop.in_edges) else (nd.inputs[0] if (nd is not None and nd.inputs) else None)
            out_nm = sop.out_edges[0] if (sop is not None and sop.out_edges) else (nd.outputs[0] if (nd is not None and nd.outputs) else None)
            if in_nm is None or out_nm is None:
                return False
            se_ref = solved.edges.get(in_nm) or solved.edges.get(out_nm)
            if nd is not None and len(getattr(nd, "u", ())) >= 3 and int(nd.u[1]) > 0 and int(nd.u[2]) > 0:
                ar_rows, ar_cols = int(nd.u[1]), int(nd.u[2])
            elif se_ref is not None and len(se_ref.shape) >= 2:
                ar_rows, ar_cols = max(1, math.prod(int(d) for d in se_ref.shape[:-1])), max(1, int(se_ref.shape[-1]))
            else:
                ar_rows, ar_cols = 1, max(1, int(se_ref.num_elems) if se_ref is not None else 1)
            raw_ck = attrs.get("collective_kind") or (attrs.get("collective") if isinstance(attrs.get("collective"), str) else None) or (attrs.get("transfer_edge") if isinstance(attrs.get("transfer_edge"), str) else None)
            if raw_ck is not None and str(raw_ck).strip():
                ck_key = str(raw_ck).strip().lower()
                if ck_key not in _SM120_COLLECTIVE_KINDS:
                    raise ValueError(f"Unknown SM120 collective kind {raw_ck!r} in transfer op #{_idx}")
                coll_kind = _SM120_COLLECTIVE_KINDS[ck_key]
            else:
                coll_kind = "allreduce"
            if coll_kind == "allreduce" and int(attrs.get("alg_class", 0)) == 2:
                coll_kind = "cp_softmax"
            if sop is not None:
                attrs.setdefault("src_fwht64", bool(sop.in_state.is_fwht64))
                attrs.setdefault("dst_fwht64", bool(sop.out_state.is_fwht64))
            in_sid, out_sid = _ensure_slot(in_nm), _ensure_slot(out_nm)
            is_f32 = (str(sop.out_state.exec_codomain).lower() in ("f32", "fp32", "i32", "u32")) if sop is not None else (int(nd.mg_dtype) == MG_DTYPE_F32 if nd is not None else self._val_is_f32(out_nm))
            in_root = (slot_alias_base[in_sid], slot_alias_offset[in_sid]) if slot_alias_base[in_sid] >= 0 else (in_sid, 0)
            out_root = (slot_alias_base[out_sid], slot_alias_offset[out_sid]) if slot_alias_base[out_sid] >= 0 else (out_sid, 0)
            aliased_same = in_root == out_root
            if self.world_size > 1:
                binding = self._elaborate_collective_binding(op_index=len(descs), kind=coll_kind, rows=ar_rows, cols=ar_cols, k_dim=ar_cols, slot_in=in_sid, slot_out=out_sid, attrs=attrs)
                collective_bindings.append(binding)
                fsched = binding.fabric_schedule
                if fsched is not None and (self.collective_transport is not None or bool(attrs.get("emit_tile_transfer_ops", False))):
                    peer_slot = _ensure_slot(attrs.get("peer_slot_name")) if attrs.get("peer_slot_name") else out_sid
                    flag_slot = _ensure_slot(attrs.get("flag_slot_name")) if attrs.get("flag_slot_name") else -1
                    seq_slot = _ensure_slot(attrs.get("seq_slot_name")) if attrs.get("seq_slot_name") else -1
                    done_slot = _ensure_slot(attrs.get("done_slot_name")) if attrs.get("done_slot_name") else -1
                    for fop in fsched.ops:
                        tok, edge = fop.token, fop.edge
                        wc_id, vc_id, chunk_rows = _sm120_tile_codec_id(edge.wire_codec.name), int(tok.vc.vc_id) & 0xFF, max(1, int(tok.row_hi - tok.row_lo))
                        if fop.kind == "tile_publish":
                            flags = pack_sm120_tile_publish_op_flags(wire_codec=wc_id, index_mode=SM120_TILE_IDX_CONTIG, vc_id=vc_id)
                            descs.append(_make_op_desc(SM120_GRAPH_OP_TILE_PUBLISH, flags=flags, in_slots=[in_sid, -1, -1, seq_slot, done_slot, -1, -1, -1], out_slots=[out_sid, peer_slot, flag_slot, -1], u=[chunk_rows, ar_cols, ar_rows, int(edge.aux_bytes_per_row), int(tok.row_lo), int(tok.slot_id)]))
                        else:
                            flags = pack_sm120_tile_fold_op_flags(wire_codec=wc_id, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=_sm120_tile_monoid_id(edge.monoid_kind), vc_id=vc_id)
                            descs.append(_make_op_desc(SM120_GRAPH_OP_TILE_AWAIT_FOLD, flags=flags, in_slots=[in_sid, peer_slot, -1, -1, -1, flag_slot, seq_slot, -1], out_slots=[out_sid, -1, -1, -1], u=[chunk_rows, ar_cols, int(tok.row_lo), int(tok.slot_id)]))
                elif not aliased_same:
                    descs.append(_make_op_desc(SM120_GRAPH_OP_ELEMENTWISE, flags=1 if is_f32 else 0, in_slots=[in_sid], out_slots=[out_sid], u=[ar_rows * ar_cols, SM120_EW_COPY, 0, 0]))
            elif not aliased_same:
                descs.append(_make_op_desc(SM120_GRAPH_OP_ELEMENTWISE, flags=1 if is_f32 else 0, in_slots=[in_sid], out_slots=[out_sid], u=[ar_rows * ar_cols, SM120_EW_COPY, 0, 0]))
            return True

        def _aot_contract(idx: int, nd: Any, sop: Any = None) -> bool:
            nonlocal max_scratch
            attrs = nd.attrs
            if "contract" not in attrs:
                return False
            ec: TensorContract = attrs["contract"]
            atom = validate_library_compute_atom(ec.compute_atom)
            ad, bd = ec.a_domain, ec.b_domain
            flav = ad.mma_flavor(bd) if (ad is not None and bd is not None) else "16@16_bf16"
            alpha, act_k = float(ec.scale_a) * float(ec.epilogue.scale), _ACT_KIND_MAP.get(str(ec.epilogue.act).strip().lower(), 0)
            plan = sop.plan if sop is not None else None
            if flav in ("mixed_strata", "4@4_nvfp4"):
                if len(nd.inputs) != 6:
                    raise TypeError(f"Node #{idx} contract({flav}) requires 6 typed inputs, got {len(nd.inputs)}")
                k_bf16 = sum(int(s.col_extent) for s in ad.strata if s.atom == TensorAtom.BF16)
                k_fp4 = int(ec.K) - k_bf16
                bm, bn, _bk, stages, sk, exec_mode = _extract_tile_plan_fields(attrs.get("tile_program") or getattr(ec, "tile_program", None), plan)
                is_gemv = exec_mode == "gemv"
                mix_flags = (act_k & 0xF) | (0x80 if is_gemv else 0)
                max_scratch = max(max_scratch, _estimate_mixed_nvfp4_splitk_scratch(int(ec.M), int(ec.N), k_bf16, k_fp4, bm, bn, sk, is_gemv, node_arch=RTX_5090_NODE))
                self._needs_fa4 = True
                descs.append(_make_op_desc(SM120_GRAPH_OP_CONTRACT_MIXED_NVFP4, flags=mix_flags, in_slots=[_ensure_slot(nd.inputs[k]) for k in range(6)], out_slots=[_ensure_slot(nd.outputs[0])], u=[int(ec.M), int(ec.N), k_bf16, k_fp4, bm, bn, sk, stages], f=[alpha, float(ec.epilogue.softcap)]))
            elif flav == "8@8_fp8" or (atom == TensorAtom.FP8_E4M3 and len(nd.inputs) >= 4):
                lda, ldb, ldo = int(ec.stride_a_k if ec.trans_a else ec.stride_a_m), int(ec.stride_b_n if ec.trans_b else ec.stride_b_k), int(ec.stride_o_m)
                sym = 1 if (ec.sym_upper_mirror or ec.epilogue.sym_upper_mirror) else 0
                c_fp8 = nd.inputs[4] if len(nd.inputs) > 4 else None
                beta = float(ec.scale_b) if c_fp8 is not None else 0.0
                bm, bn, bk, _st, sk_hint, exec_mode = _extract_tile_plan_fields(attrs.get("tile_program") or getattr(ec, "tile_program", None), plan)
                is_gemv = (sym == 0) and (exec_mode == "gemv")
                way_hint = 6 if is_gemv else _FP8_TMA_WAY_MAP.get((bm, bn, bk), 0 if (exec_mode == "mma" and bm > 0 and bn > 0) else 7)
                has_hint = is_gemv or (0 <= way_hint <= 5)
                fp8_flags = (sym << 2) | ((act_k & 0xF) << 4) | ((1 << 8) if has_hint else 0) | ((way_hint & 0xF) << 9) | ((1 << 13) if is_gemv else 0)
                max_scratch = max(max_scratch, _estimate_fp8_splitk_scratch(int(ec.M), int(ec.N), int(ec.K), sym, bm, bn, bk, sk_hint, is_gemv, node_arch=RTX_5090_NODE))
                descs.append(_make_op_desc(SM120_GRAPH_OP_CONTRACT_FP8, flags=fp8_flags, in_slots=[_ensure_slot(nd.inputs[k]) for k in range(4)] + [_ensure_slot(c_fp8)], out_slots=[_ensure_slot(nd.outputs[0])], u=[1, int(ec.M), int(ec.N), int(ec.K), lda, ldb, sk_hint if (has_hint or is_gemv) else ldo, ldo], f=[alpha, beta, float(ec.epilogue.softcap), 0.0]))
            else:
                lda, ldb, ldo = int(ec.stride_a_k if ec.trans_a else ec.stride_a_m), int(ec.stride_b_n if ec.trans_b else ec.stride_b_k), int(ec.stride_o_m)
                c_nm = ec.accum_src if ec.accum_src else (nd.inputs[2] if len(nd.inputs) > 2 else None)
                sym = 1 if (ec.sym_upper_mirror or ec.epilogue.sym_upper_mirror) else 0
                beta = float(ec.scale_b) if c_nm is not None else 0.0
                if beta == 0.0 and ec.epilogue.accum_out and c_nm is not None:
                    beta = 1.0
                wc_expr = attrs.get("weight_codec")
                has_codec_expr = isinstance(wc_expr, CodecExpr)
                can_solver_tc = sym == 0 and _contract_is_std_contig(ec) and (not has_codec_expr or (not ec.trans_a and ec.trans_b))
                if can_solver_tc:
                    _emit_solver_c0_linear(idx, nd, batch=max(1, int(ec.total_batch)), M=int(ec.M), N=int(ec.N), K=int(ec.K), a_nm=nd.inputs[0], b_nm=None if has_codec_expr else nd.inputs[1], out_nm=nd.outputs[0], c_nm=c_nm if not has_codec_expr else None, alpha=alpha, beta=beta, softcap=float(ec.epilogue.softcap), act_str=str(ec.epilogue.act).strip().lower(), weight_codec=wc_expr if has_codec_expr else None, out_bf16=not self._val_is_f32(nd.outputs[0]), act_codomain=str(sop.in_state.exec_codomain).lower() if sop is not None else ("f32" if self._val_is_f32(nd.inputs[0]) else "bf16"), trans_a=bool(ec.trans_a), trans_b=bool(ec.trans_b), sop=sop)
                else:
                    flags = (1 if ec.trans_a else 0) | ((1 if ec.trans_b else 0) << 1) | (sym << 2) | (act_k << 4)
                    if int(ec.total_batch) > 1:
                        aoff = len(aux_i64)
                        bo = int(ec.batch_strides_o[-1]) if ec.batch_strides_o else 0
                        aux_i64.extend([int(ec.batch_strides_a[-1]) if ec.batch_strides_a else 0, int(ec.batch_strides_b[-1]) if ec.batch_strides_b else 0, bo, bo])
                        flags |= (1 << 9) | (aoff << 12)
                    descs.append(_make_op_desc(SM120_GRAPH_OP_CONTRACT, flags=flags, in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(nd.inputs[1]), _ensure_slot(c_nm)], out_slots=[_ensure_slot(nd.outputs[0])], u=[int(ec.total_batch), int(ec.M), int(ec.N), int(ec.K), lda, ldb, ldo, ldo], f=[alpha, beta, float(ec.epilogue.softcap), 0.0]))
            return True

        def _aot_rms_norm(_idx: int, nd: Any, _sop: Any = None) -> bool:
            kind, attrs = int(nd.kind), nd.attrs
            if kind not in (MG_OP_RMS_NORM, MG_OP_CROSSING_SUM_NORM):
                return False
            if kind == MG_OP_CROSSING_SUM_NORM:
                rows, dim = int(nd.u[1]), int(nd.u[2])
                x_nm, res_nm, w1_nm = (nd.inputs[k] if k < len(nd.inputs) else None for k in (0, 1, 2))
                scal_nm, w2_nm = None, (nd.inputs[3] if len(nd.inputs) > 3 else None)
            else:
                rows, dim = int(nd.u[0]), int(nd.u[1])
                x_nm, res_nm, w1_nm, scal_nm, w2_nm = (nd.inputs[k] if k < len(nd.inputs) else None for k in range(5))
            eps = float(nd.f[0]) if nd.f and float(nd.f[0]) > 0.0 else 1e-6
            flags = (1 if attrs.get("gemma_offset", False) else 0) | (2 if attrs.get("pre_add_residual", False) else 0) | (4 if self._val_is_f32(w1_nm) else 0) | (8 if self._val_is_f32(w2_nm) else 0) | (16 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0) | (32 if self._val_is_f32(scal_nm) else 0)
            in_s0, out_s0 = _ensure_slot(x_nm), _ensure_slot(nd.outputs[0])
            descs.append(_make_op_desc(SM120_GRAPH_OP_CROSSING_SUM_NORM if kind == MG_OP_CROSSING_SUM_NORM else SM120_GRAPH_OP_RMS_NORM, flags=flags, in_slots=[in_s0, _ensure_slot(res_nm), _ensure_slot(w1_nm), _ensure_slot(scal_nm), _ensure_slot(w2_nm)], out_slots=[out_s0, _ensure_slot(nd.outputs[1]) if len(nd.outputs) > 1 else -1], u=[rows, dim], f=[eps]))
            if kind == MG_OP_CROSSING_SUM_NORM and self.world_size > 1:
                collective_bindings.append(self._elaborate_collective_binding(op_index=len(descs) - 1, kind="crossing_sum_norm", rows=rows, cols=dim, k_dim=dim, slot_in=in_s0, slot_out=out_s0, attrs=attrs))
            return True

        def _aot_elementwise(idx: int, nd: Any, _sop: Any = None) -> bool:
            if int(nd.kind) != MG_OP_ELEMENTWISE:
                return False
            attrs = nd.attrs
            numel, sub, u2, u3 = int(nd.u[0]), int(nd.u[1]), int(nd.u[2]), int(nd.u[3])
            if sub < 0 or sub > SM120_EW_CAST_F32_BF16:
                raise UnsupportedMeshIROpError(f"Node #{idx} unsupported elementwise sub_op={sub}")
            b_nm = nd.inputs[1] if len(nd.inputs) > 1 else None
            tile_slice, tile_pad = bool(attrs.get("tile_slice_op", False)), bool(attrs.get("tile_pad_op", False))
            if not tile_slice and not tile_pad and b_nm is not None and b_nm in vals and u2 == 0:
                if (b_numel := math.prod(int(d) for d in vals[b_nm].shape)) != numel:
                    u2 = b_numel
            flags = (1 if int(nd.mg_dtype) == MG_DTYPE_F32 else 0) | (2 if self._val_is_f32(b_nm) else 0) | (4 if tile_slice else 0) | (8 if tile_pad else 0)
            descs.append(_make_op_desc(SM120_GRAPH_OP_ELEMENTWISE, flags=flags, in_slots=[_ensure_slot(nd.inputs[0]), _ensure_slot(b_nm)], out_slots=[_ensure_slot(nd.outputs[0])], u=[numel, sub, u2, u3], f=list(nd.f[:4])))
            return True

        _AOT_OP_HANDLERS: dict[str, Callable[[int, Any, Any], bool]] = {
            "bias_add": _aot_bias_add, "pack_domain": _aot_pack_domain, "attention": _aot_attention,
            "gate_up_act": _aot_gate_up_act, "head_norm_rope": _aot_head_norm_rope, "embedding": _aot_embedding,
            "gather_rows": _aot_gather_rows, "concat": _aot_concat, "transpose": _aot_transpose,
            "zero_f32": _aot_zero_f32, "draft_gather_gqa_fwd": _aot_draft_gather_gqa,
            "lm_head_topk_ce_bwd": _aot_lm_head_topk_ce_bwd, "opt_adamw": _aot_opt_adamw,
            "opt_muon_ns": _aot_opt_muon_ns, "transfer": _aot_transfer, "allreduce": _aot_transfer,
            "contract_aot": _aot_contract, "contract": _aot_contract,
            "crossing_sum_norm": _aot_rms_norm, "elementwise_nonlin": _aot_elementwise,
        }

        def _emit_solved_op(idx: int, sop: Any) -> None:
            okind, orig_nd, tp, op_attrs = str(sop.op_kind), sop.orig_ir_node, sop.tile_program, dict(sop.attrs)

            def _emit_tp(prog: Any) -> Any:
                if sop.plan is not None:
                    type_check_program(prog, weight_codec=prog.weight_codec, kv_codec=prog.kv_codec)
                    return EMITTERS[sop.lowering_isa](prog, sop.plan, RTX_5090_NODE)
                return solve_and_lower(prog, RTX_5090_NODE)

            if sop.is_inserted_seam or okind == "repr_convert":
                if tp is None or tp.kind != "repr_convert" or sop.plan is None:
                    raise ValueError(f"SolvedTileOp #{idx} ({sop.op_id}) repr_convert requires pre-lifted tile_program(kind='repr_convert') and plan")
                se = solved.edges[sop.in_edges[0]]
                rows, cols = (math.prod(se.shape[:-1]), se.shape[-1]) if len(se.shape) >= 2 else (1, max(1, int(se.num_elems)))
                art = _emit_tp(tp)
                solver_artifacts.append(art)
                _emit_named_cu_func(art.cuda_sources[0], grid=(rows, max(1, ((cols + 63) // 64 + 3) // 4), 1), in_slot_by_name={"X": _ensure_slot(sop.in_edges[0])}, out_slot_by_name={"O": _ensure_slot(sop.out_edges[0])}, scalar_by_name={"rows": rows, "cols": cols}, shape_dims={"rows": rows, "cols": cols})
                return
            if okind == "rms_norm":
                can_solver_rms = (
                    not (orig_nd is not None and len(orig_nd.inputs) >= 2 and orig_nd.inputs[1] is not None and not solved.edges[orig_nd.inputs[1]].is_weight)
                    and not (len(sop.in_edges) > 1 and self._val_is_f32(sop.in_edges[1]) and not self._val_is_f32(sop.in_edges[0]))
                )
                if can_solver_rms:
                    if tp is None:
                        raise ValueError(f"SolvedTileOp #{idx} ({sop.op_id}) rms_norm requires pre-lifted tile_program")
                    if tp.kind == "rms_norm":
                        rows, dim, art = int(tp.m), int(tp.n), _emit_tp(tp)
                        solver_artifacts.append(art)
                        in_m = {"X": _ensure_slot(sop.in_edges[0]), **({"W": _ensure_slot(sop.in_edges[1])} if len(sop.in_edges) > 1 else {})}
                        _emit_named_cu_func(art.cuda_sources[0], grid=(rows, 1, 1), in_slot_by_name=in_m, out_slot_by_name={"O": _ensure_slot(sop.out_edges[0])}, scalar_by_name={"rows": rows, "dim": dim}, shape_dims={"rows": rows, "dim": dim})
                        return
                if orig_nd is not None and _aot_rms_norm(idx, orig_nd, sop):
                    return
            if okind in _SOLVED_PW_KINDS or (okind == "gate_up_act" and tp is not None and tp.kind == "pointwise"):
                can_solver_pw = (
                    not sop.fused_epilogue_ops and tp is not None and tp.kind == "pointwise"
                    and str(dict(tp.metadata).get("op_kind", "")).strip().lower() in _SOLVED_PW_KINDS
                    and not (orig_nd is not None and (any(k in orig_nd.attrs for k in ("bias_add", "tile_slice_op", "tile_pad_op")) or (len(sop.in_edges) > 1 and solved.edges[sop.in_edges[1]].num_elems != solved.edges[sop.out_edges[0]].num_elems) or (len(sop.in_edges) > 1 and self._val_is_f32(sop.in_edges[0]) != self._val_is_f32(sop.in_edges[1]))))
                )
                if can_solver_pw:
                    numel, art = max(1, int(solved.edges[sop.out_edges[0]].num_elems)), _emit_tp(tp)
                    solver_artifacts.append(art)
                    s1 = art.cuda_sources[0]
                    bx = max(1, int(s1.default_block[0]))
                    in_m = {"A": _ensure_slot(sop.in_edges[0]), **({"B": _ensure_slot(sop.in_edges[1])} if "B" in s1.param_names and len(sop.in_edges) > 1 else {})}
                    _emit_named_cu_func(s1, grid=((numel + bx - 1) // bx, 1, 1), in_slot_by_name=in_m, out_slot_by_name={"O": _ensure_slot(sop.out_edges[0])}, scalar_by_name={"numel": numel}, shape_dims={"numel": numel})
                    return
                if okind != "gate_up_act" and orig_nd is not None and (("bias_add" in orig_nd.attrs and _aot_bias_add(idx, orig_nd, sop)) or _aot_elementwise(idx, orig_nd, sop)):
                    return
            if okind == "rope":
                if not sop.fused_epilogue_ops and len(sop.in_edges) >= 3 and tp is not None and tp.kind == "rope":
                    r_tot, hd, art = int(tp.m), int(tp.n), _emit_tp(tp)
                    solver_artifacts.append(art)
                    _emit_named_cu_func(art.cuda_sources[0], grid=(r_tot, 1, 1), in_slot_by_name={"X": _ensure_slot(sop.in_edges[0]), "cos": _ensure_slot(sop.in_edges[1]), "sin": _ensure_slot(sop.in_edges[2])}, out_slot_by_name={"O": _ensure_slot(sop.out_edges[0])}, scalar_by_name={"rows": r_tot, "head_dim": hd}, shape_dims={"rows": r_tot, "head_dim": hd})
                    return
                if orig_nd is not None and int(orig_nd.kind) == MG_OP_HEAD_NORM_ROPE and _aot_head_norm_rope(idx, orig_nd, sop):
                    return
            if okind in ("linear", "wcodec_linear", "gemm", "linear_dx", "linear_dw"):
                wc, ec_s = op_attrs.get("weight_codec"), op_attrs.get("contract")
                if ec_s is not None:
                    ad_s, bd_s = ec_s.a_domain, ec_s.b_domain
                    flav_s = ad_s.mma_flavor(bd_s) if (ad_s is not None and bd_s is not None) else "16@16_bf16"
                    if flav_s in ("mixed_strata", "4@4_nvfp4", "8@8_fp8") or (ec_s.compute_atom == TensorAtom.FP8_E4M3 and len(sop.in_edges) >= 4) or ec_s.sym_upper_mirror or ec_s.epilogue.sym_upper_mirror or not _contract_is_std_contig(ec_s):
                        if orig_nd is not None and _aot_contract(idx, orig_nd, sop):
                            return
                        raise UnsupportedMeshIROpError(f"SolvedTileOp #{idx} ({sop.op_id}, {okind}) AOT contract has no IRNode")
                has_wc = isinstance(wc, CodecExpr)
                if orig_nd is not None and int(orig_nd.kind) == MG_OP_WCODEC_LINEAR and not has_wc:
                    raise UnsupportedMeshIROpError(f"Node #{idx} MG_OP_WCODEC_LINEAR requires a CodecExpr in attrs['weight_codec']")
                ta_l, tb_l = (False, False) if okind == "linear_dx" else ((True, False) if okind == "linear_dw" else ((bool(ec_s.trans_a), bool(ec_s.trans_b)) if ec_s is not None else (False, True)))
                ae, oe = solved.edges[sop.in_edges[0]], solved.edges[sop.out_edges[0]]
                B_l = max(1, int(ec_s.total_batch) if ec_s is not None else (int(tp.batch) if tp is not None else 1))
                if ec_s is not None:
                    M_l, N_l, K_l = int(ec_s.M), int(ec_s.N), int(ec_s.K)
                elif tp is not None:
                    M_l, N_l, K_l = int(tp.m), int(tp.n), int(tp.k)
                elif okind in ("linear_dx", "linear_dw") and orig_nd is not None and len(orig_nd.u) >= 3 and int(orig_nd.u[0]) > 0:
                    M_l, N_l, K_l = int(orig_nd.u[0]), int(orig_nd.u[1]), int(orig_nd.u[2])
                else:
                    M_l = math.prod(ae.shape[:-1]) if len(ae.shape) >= 2 else 1
                    N_l = oe.shape[-1] if oe.shape else 1
                    K_l = ae.shape[-1] if ae.shape else 1
                c_nm = (ec_s.accum_src if (ec_s is not None and ec_s.accum_src) else (sop.in_edges[2] if len(sop.in_edges) > 2 else None)) if not has_wc else None
                c_val = vals.get(c_nm) if c_nm is not None else None
                has_1d_bias = c_val is not None and len(c_val.shape) == 1 and int(c_val.shape[0]) == N_l
                beta_l = float(ec_s.scale_b) if (ec_s is not None and c_nm is not None) else (0.0 if (c_nm is None or has_1d_bias) else 1.0)
                if ec_s is not None and beta_l == 0.0 and ec_s.epilogue.accum_out and c_nm is not None:
                    beta_l = 1.0
                if okind == "linear_dw" and c_nm is None and orig_nd is not None and len(orig_nd.u) > 3 and int(orig_nd.u[3]) != 0:
                    c_nm, beta_l = sop.out_edges[0], 1.0
                act_s = str(ec_s.epilogue.act).strip().lower() if ec_s is not None else _ACT_ID_TO_STR.get(int(op_attrs.get("act_kind", 0)), "")
                cap_l = float(ec_s.epilogue.softcap) if ec_s is not None else float(op_attrs.get("softcap", orig_nd.f[0] if (orig_nd is not None and orig_nd.f) else 0.0))
                nd_p = orig_nd if orig_nd is not None else type("_ND", (), {"attrs": op_attrs, "inputs": list(sop.in_edges), "outputs": list(sop.out_edges)})()
                _emit_solver_c0_linear(idx, nd_p, batch=B_l, M=M_l, N=N_l, K=K_l, a_nm=sop.in_edges[0], b_nm=None if has_wc else sop.in_edges[1], out_nm=sop.out_edges[0], c_nm=c_nm, alpha=float(ec_s.scale_a * ec_s.epilogue.scale) if ec_s is not None else 1.0, beta=beta_l, softcap=cap_l, act_str=act_s, weight_codec=wc if has_wc else None, out_bf16=(str(sop.out_state.exec_codomain).lower() not in ("f32", "fp32")), act_codomain=str(sop.in_state.exec_codomain).lower(), trans_a=ta_l, trans_b=tb_l, sop=sop)
                if orig_nd is not None and int(orig_nd.kind) == MG_OP_LINEAR_PUBLISH and self.world_size > 1:
                    out_sid = _ensure_slot(sop.out_edges[0])
                    collective_bindings.append(self._elaborate_collective_binding(op_index=len(descs) - 1, kind="linear_publish", rows=M_l, cols=N_l, k_dim=K_l, slot_in=out_sid, slot_out=out_sid, attrs=orig_nd.attrs))
                return
            if okind in ("affine_scan", "c2_affine_scan", "c2_scalar", "c2_diag") or "affine_scan" in op_attrs or getattr(getattr(getattr(tp, "fold", None), "monoid", None), "combine_kind", None) == "affine_scan":
                nd_p = orig_nd if orig_nd is not None else type("_ND", (), {"attrs": {**op_attrs, **({"tile_program": tp} if tp is not None else {})}, "inputs": list(sop.in_edges), "outputs": list(sop.out_edges), "u": []})()
                _emit_solver_c2_affine_scan(idx, nd_p, sop=sop)
                return
            if okind in ("transfer", "allreduce") and _aot_transfer(idx, orig_nd, sop):
                return
            if orig_nd is not None and (aot_fn := _AOT_OP_HANDLERS.get(okind)) is not None and aot_fn(idx, orig_nd, sop):
                return
            if orig_nd is None:
                raise UnsupportedMeshIROpError(f"SolvedTileOp #{idx} ({sop.op_id}, {okind}) has no handler or IRNode")
            raise UnsupportedMeshIROpError(f"Cannot lower SolvedTileOp #{idx} ({sop.op_id}, op_kind={okind!r}, kind={orig_nd.kind}, attrs={sorted(orig_nd.attrs.keys())}) to native SM120 Sm120OpDesc: zero fallbacks allowed.")

        for idx, item in enumerate(solved.ops):
            _emit_solved_op(idx, item)

        for src_nm, dst_nm in writeback_pairs:
            se_wb = solved.edges.get(src_nm) or solved.edges.get(dst_nm)
            wb_f32 = (str(se_wb.state.exec_codomain).lower() in ("f32", "fp32", "i32", "u32")) if se_wb is not None else self._val_is_f32(src_nm)
            wb_nel = int(se_wb.num_elems) if (se_wb is not None and int(se_wb.num_elems) > 0) else (_val_nbytes(src_nm) // (4 if wb_f32 else 2))
            descs.append(_make_op_desc(SM120_GRAPH_OP_ELEMENTWISE, flags=(1 if wb_f32 else 0), in_slots=[_ensure_slot(src_nm), -1], out_slots=[_ensure_slot(dst_nm)], u=[wb_nel, SM120_EW_COPY, 0, 0]))

        self.op_descs = tuple(descs)
        self.collective_bindings = tuple(collective_bindings)
        self.solver_artifacts = tuple(solver_artifacts)
        self.total_exposed_comm_us = round(sum(cb.est_exposed_comm_us for cb in collective_bindings), 3)
        self.slot_names = tuple(slot_names)
        self.slot_bytes = tuple(slot_bytes)
        self.slot_alias_base = tuple(slot_alias_base)
        self.slot_alias_offset = tuple(slot_alias_offset)
        self.aux_i64 = tuple(aux_i64)
        self.aux_f32 = tuple(aux_f32)
        self.num_slots = len(slot_names)
        self.scratch_bytes = _align_up(max_scratch) if max_scratch > 0 else 0
        self.arena_bytes = sum(max(_ARENA_ALIGN_BYTES, _align_up(self.slot_bytes[s])) for s in range(self.num_io, self.num_slots) if self.slot_alias_base[s] < 0)

    def slot_index(self, name: str) -> int:
        """Return the graph slot ID for tensor value ``name``."""
        try:
            return self.slot_names.index(name)
        except ValueError as exc:
            raise KeyError(f"Unknown CompiledSM120MeshGraph slot name {name!r}") from exc

    def _build_cu_func_op_desc(
        self,
        kernel: Any,
        *,
        grid: tuple[int, int, int],
        args: Any = (),
        block: tuple[int, int, int] | None = None,
        smem_bytes: int | None = None,
        param_ctypes: Sequence[str] | None = None,
        in_slot_params: Sequence[tuple[int, int]] = (),
        out_slot_params: Sequence[tuple[int, int]] = (),
        shape_dims: dict[str, int] | None = None,
        launch_contract: Any = None,
        device: torch.device | int | None = None,
    ) -> Sm120OpDesc:
        cu_func = 0
        kernel_source: Any = None
        compiled_kernel: Any = None
        eff_block = block
        eff_smem = smem_bytes
        eff_ctypes = tuple(param_ctypes) if param_ctypes is not None else None
        eff_pnames: tuple[str, ...] | None = None
        eff_contract = launch_contract

        if isinstance(kernel, int) and not isinstance(kernel, bool):
            cu_func = int(kernel)
            if cu_func <= 0:
                raise ValueError(f"CUfunction handle must be non-zero, got {cu_func}")
            kname = f"cu_func_0x{cu_func:x}"
        elif hasattr(kernel, "function_handle") and hasattr(kernel, "source"):
            cu_func = int(kernel.function_handle)
            if cu_func <= 0:
                raise ValueError(f"Compiled kernel {kernel.source.kernel_name!r} has null function_handle")
            compiled_kernel = kernel
            src = kernel.source
            kname = str(src.kernel_name)
            if eff_block is None:
                eff_block = tuple(int(x) for x in src.default_block)
            if eff_smem is None:
                eff_smem = int(src.smem_bytes)
            if eff_ctypes is None:
                eff_ctypes = tuple(src.param_ctypes)
            eff_pnames = tuple(src.param_names)
            if eff_contract is None:
                eff_contract = getattr(src, "launch_contract", None)
        elif hasattr(kernel, "cuda_source") and hasattr(kernel, "kernel_name"):
            kernel_source = kernel
            kname = str(kernel.kernel_name)
            if eff_block is None:
                eff_block = tuple(int(x) for x in kernel.default_block)
            if eff_smem is None:
                eff_smem = int(kernel.smem_bytes)
            if eff_ctypes is None:
                eff_ctypes = tuple(kernel.param_ctypes)
            eff_pnames = tuple(kernel.param_names)
            if eff_contract is None:
                eff_contract = getattr(kernel, "launch_contract", None)
        elif hasattr(kernel, "cubin") and hasattr(kernel, "param_layout"):
            kernel_source = kernel
            kname = str(kernel.name)
            if eff_block is None and getattr(kernel, "required_block_dim", None) is not None:
                eff_block = tuple(int(x) for x in kernel.required_block_dim)
            if eff_smem is None:
                eff_smem = int(getattr(kernel, "smem_bytes", 0))
            if eff_ctypes is None:
                eff_ctypes = tuple(_CUBIN_PARAM_KIND_TO_CTYPE[p.kind] for p in kernel.param_layout.params)
            eff_pnames = tuple(p.name for p in kernel.param_layout.params)
            if eff_contract is None:
                eff_contract = getattr(kernel, "launch_contract", None)
        else:
            raise TypeError(
                "SM120_GRAPH_OP_CU_FUNCTION expects Sm120TcCompiledKernel, Sm120CompiledKernel, "
                "Sm120TcKernelSource, Sm120JitKernelSource, AssembledCubin, or CUfunction int; "
                f"got {type(kernel).__name__}"
            )

        if len(grid) != 3 or any(int(g) <= 0 for g in grid):
            raise ValueError(f"Kernel {kname!r} grid must be 3 positive ints, got {grid!r}")
        if eff_block is None or len(eff_block) != 3 or any(int(b) <= 0 for b in eff_block):
            raise ValueError(f"Kernel {kname!r} block must be 3 positive ints, got {eff_block!r}")
        gx, gy, gz = int(grid[0]), int(grid[1]), int(grid[2])
        bx, by, bz = int(eff_block[0]), int(eff_block[1]), int(eff_block[2])
        smem = 0 if eff_smem is None else int(eff_smem)
        if smem < 0:
            raise ValueError(f"Kernel {kname!r} smem_bytes must be >= 0, got {smem}")

        packed_args, ptr_addrs = _pack_cu_func_args(args, eff_ctypes, eff_pnames, label=kname)
        if eff_contract is not None:
            eff_contract.validate_launch(
                block_dim=(bx, by, bz),
                smem_bytes=smem,
                ptr_addrs=ptr_addrs if ptr_addrs else None,
                shape_dims=shape_dims,
            )

        n_params = len(packed_args)
        if n_params > SM120_CU_FUNC_MAX_PARAMS:
            raise ValueError(
                f"Kernel {kname!r} has {n_params} params exceeding SM120_CU_FUNC_MAX_PARAMS={SM120_CU_FUNC_MAX_PARAMS}"
            )
        param_ptrs = (
            (ctypes.c_void_p * n_params)(
                *(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in packed_args)
            )
            if n_params > 0
            else None
        )
        launch_desc = Sm120CuFuncLaunchDesc(
            cu_func=cu_func,
            kernel_params=ctypes.addressof(param_ptrs) if param_ptrs is not None else 0,
            grid_x=gx,
            grid_y=gy,
            grid_z=gz,
            block_x=bx,
            block_y=by,
            block_z=bz,
            smem_bytes=smem,
            _pad=0,
        )
        entry = _Sm120CuFuncEntry(
            kernel_name=kname,
            launch_desc=launch_desc,
            arg_storage=packed_args,
            param_ptrs=param_ptrs,
            grid=(gx, gy, gz),
            block=(bx, by, bz),
            smem_bytes=smem,
            launch_contract=eff_contract,
            kernel_source=kernel_source,
            compiled_kernel=compiled_kernel,
        )
        self._cu_func_entries.append(entry)
        if device is not None and entry.launch_desc.cu_func == 0:
            dev_obj = torch.device(f"cuda:{device}") if isinstance(device, int) else torch.device(device)
            self._resolve_cu_func_entry(entry, dev_obj)

        bind_slots = bool(in_slot_params or out_slot_params)
        if bind_slots:
            if len(in_slot_params) > 8:
                raise ValueError(f"Kernel {kname!r} binds {len(in_slot_params)} input slots (max 8)")
            if len(out_slot_params) > 4:
                raise ValueError(f"Kernel {kname!r} binds {len(out_slot_params)} output slots (max 4)")
            if n_params <= 0:
                raise ValueError(f"Kernel {kname!r} cannot bind slots with 0 kernel params")
            for _s, pidx in (*in_slot_params, *out_slot_params):
                if not (0 <= int(pidx) < n_params):
                    raise ValueError(
                        f"Kernel {kname!r} slot-bound param index {pidx} out of range [0, {n_params})"
                    )
            return _make_op_desc(
                SM120_GRAPH_OP_CU_FUNCTION,
                flags=SM120_CU_FUNC_FLAG_BIND_SLOTS,
                in_slots=[int(s) for s, _ in in_slot_params],
                out_slots=[int(s) for s, _ in out_slot_params],
                u=[
                    ctypes.addressof(launch_desc),
                    _pack_cu_func_slot_map([p for _, p in in_slot_params], 8),
                    _pack_cu_func_slot_map([p for _, p in out_slot_params], 4),
                    n_params,
                ],
            )
        return _make_op_desc(
            SM120_GRAPH_OP_CU_FUNCTION,
            flags=0,
            u=[ctypes.addressof(launch_desc), 0, 0, n_params],
        )

    def append_cu_function_op(
        self,
        kernel: Any,
        *,
        grid: tuple[int, int, int],
        args: Any = (),
        block: tuple[int, int, int] | None = None,
        smem_bytes: int | None = None,
        param_ctypes: Sequence[str] | None = None,
        in_slot_params: Sequence[tuple[int, int]] = (),
        out_slot_params: Sequence[tuple[int, int]] = (),
        shape_dims: dict[str, int] | None = None,
        launch_contract: Any = None,
        device: torch.device | int | None = None,
    ) -> int:
        """Append a validated ``SM120_GRAPH_OP_CU_FUNCTION`` node into the native CUDA-Graph schedule.

        Accepts any ``Sm120TcCompiledKernel``, ``Sm120CompiledKernel``, ``Sm120TcKernelSource``,
        ``Sm120JitKernelSource``, ``AssembledCubin``, or raw ``CUfunction`` handle, validates
        through ``KernelLaunchContract.validate_launch(...)`` at compile time, pins persistent
        host argument buffers and ``Sm120CuFuncLaunchDesc``, and embeds the node so it executes
        inside the single native ``sm120_graph_run`` / ``cudaGraphLaunch`` call.
        """
        for s, _ in (*in_slot_params, *out_slot_params):
            if not (0 <= int(s) < self.num_slots):
                raise ValueError(f"Slot id {s} out of bounds [0, {self.num_slots})")
        desc = self._build_cu_func_op_desc(
            kernel,
            grid=grid,
            args=args,
            block=block,
            smem_bytes=smem_bytes,
            param_ctypes=param_ctypes,
            in_slot_params=in_slot_params,
            out_slot_params=out_slot_params,
            shape_dims=shape_dims,
            launch_contract=launch_contract,
            device=device,
        )
        self.op_descs = (*self.op_descs, desc)
        self.fused_ops = self.num_ops = len(self.op_descs)
        if self._handle != 0:
            self.close()
        return len(self.op_descs) - 1

    def _resolve_cu_func_entry(self, entry: _Sm120CuFuncEntry, device: torch.device) -> None:
        if entry.launch_desc.cu_func != 0:
            return
        src = entry.kernel_source
        if src is None:
            raise RuntimeError(
                f"SM120_GRAPH_OP_CU_FUNCTION {entry.kernel_name!r} has null CUfunction and no source"
            )
        dev_idx = 0 if device.index is None else int(device.index)
        with torch.cuda.device(device):
            if hasattr(src, "cubin") and hasattr(src, "param_layout"):
                from .sm120_nvrtc_runtime import CudaDriverBinding

                drv = CudaDriverBinding()
                drv.ensure_context(device=dev_idx)
                mod_h, fn_h = drv.load_module_data(
                    src.cubin,
                    src.name,
                    smem_bytes=entry.smem_bytes,
                    use_ex=False,
                )
                entry.owned_cubin_module = int(mod_h)
                entry.driver = drv
                entry.launch_desc.cu_func = int(fn_h)
            elif hasattr(src, "tile_config"):
                from .sm120_tc_jit import get_default_sm120_tc_jit_cache

                ck = get_default_sm120_tc_jit_cache().get_or_compile(src, device=dev_idx)
                entry.compiled_kernel = ck
                entry.launch_desc.cu_func = int(ck.function_handle)
            else:
                from .sm120_jit_codegen import get_default_sm120_jit_cache

                ck = get_default_sm120_jit_cache().get_or_compile(src, device=dev_idx)
                entry.compiled_kernel = ck
                entry.launch_desc.cu_func = int(ck.function_handle)
        if entry.launch_desc.cu_func == 0:
            raise RuntimeError(
                f"Failed to load CUfunction for SM120_GRAPH_OP_CU_FUNCTION {entry.kernel_name!r}"
            )

    def _resolve_cu_func_entries(self, device: torch.device) -> None:
        for entry in self._cu_func_entries:
            self._resolve_cu_func_entry(entry, device)

    def _ensure_native_handle(self, device: torch.device) -> None:
        if self._handle != 0 and self._device == device:
            return
        if self._handle != 0:
            self.close()
        self._resolve_cu_func_entries(device)
        lib = load_sm120_ops_lib()
        fa4_tbl = None
        if self._needs_fa4 or any(
            d.op_kind in (SM120_GRAPH_OP_TILE_PUBLISH, SM120_GRAPH_OP_TILE_AWAIT_FOLD)
            for d in self.op_descs
        ):
            fa4_bf16_p = fa4_fp8_p = fa4_fp8_full_p = fa4_i8_p = fa4_mixed_p = contract_mixed_p = 0
            if self._needs_fa4:
                fa4_lib = load_sm120_fa4_lib()
                _sym_ptr = lambda sym: int(ctypes.cast(getattr(fa4_lib, sym), ctypes.c_void_p).value or 0)
                fa4_bf16_p = _sym_ptr("sm120_launch_fa4_bf16")
                fa4_fp8_p = _sym_ptr("sm120_launch_fa4_fp8")
                fa4_fp8_full_p = _sym_ptr("sm120_launch_fa4_fp8_full")
                fa4_i8_p = _sym_ptr("sm120_launch_fa4_i8")
                fa4_mixed_p = _sym_ptr("sm120_launch_fa4_mixed_bf16_nvfp4")
                contract_mixed_p = _sym_ptr("sm120_launch_contract_mixed_bf16_nvfp4")
            tile_pub_p = tile_await_p = 0
            if any(
                d.op_kind in (SM120_GRAPH_OP_TILE_PUBLISH, SM120_GRAPH_OP_TILE_AWAIT_FOLD)
                for d in self.op_descs
            ):
                from .sm120_ep_ipc import load_sm120_ep_ipc_lib
                ep_lib = load_sm120_ep_ipc_lib()
                tile_pub_p = int(ctypes.cast(ep_lib.sm120_tile_publish, ctypes.c_void_p).value or 0)
                tile_await_p = int(ctypes.cast(ep_lib.sm120_tile_await_fold, ctypes.c_void_p).value or 0)
            fa4_tbl = Sm120Fa4FnTable(
                fa4_bf16=fa4_bf16_p, fa4_fp8=fa4_fp8_p, fa4_fp8_full=fa4_fp8_full_p,
                fa4_i8=fa4_i8_p, fa4_mixed_nvfp4=fa4_mixed_p, contract_mixed_nvfp4=contract_mixed_p,
                tile_publish=tile_pub_p, tile_await_fold=tile_await_p,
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
                ctypes.byref(ops_arr) if ops_arr is not None else None, n_ops,
                ctypes.byref(sb_arr) if sb_arr is not None else None, self.num_slots, self.num_io,
                ctypes.byref(ab_arr) if ab_arr is not None else None, ctypes.byref(ao_arr) if ao_arr is not None else None,
                int(self.scratch_bytes), 1 if self.use_cuda_graph else 0, ctypes.byref(fa4_tbl) if fa4_tbl is not None else None,
                ctypes.byref(ai_arr) if ai_arr is not None else None, len(self.aux_i64),
                ctypes.byref(af_arr) if af_arr is not None else None, len(self.aux_f32),
            )
        if not handle:
            raise RuntimeError(f"sm120_graph_create failed closed (num_ops={n_ops}, num_slots={self.num_slots}, arena_bytes={self.arena_bytes}, scratch_bytes={self.scratch_bytes})")
        self._lib, self._handle, self._device = lib, int(handle), device
        self._io_ptrs_buf = (ctypes.c_void_p * max(1, self.num_io))()
        self._device_params, self._out_bufs, self._out_views = [], [], []
        with self._fe_ctx("sm120_graph_static_io_bind"):
            for sid, nm in self._io_param_slots:
                pt = self.param_tensors[nm]
                t_dev = pt if (pt.device == device and pt.is_contiguous()) else pt.detach().to(device=device).contiguous()
                self._device_params.append((sid, t_dev, int(t_dev.data_ptr())))
                self._io_ptrs_buf[sid] = int(t_dev.data_ptr())
            if self._shared_pt_slot >= 0:
                if self.shared_page_table_buf is None:
                    self.shared_page_table_buf = torch.zeros((int(self.slot_bytes[self._shared_pt_slot]),), dtype=torch.uint8, device=device)
                elif self.shared_page_table_buf.device != device or not self.shared_page_table_buf.is_contiguous():
                    raise RuntimeError(f"shared_page_table_buf must be contiguous on {device}, got {self.shared_page_table_buf.device}")
                self._io_ptrs_buf[self._shared_pt_slot] = int(self.shared_page_table_buf.data_ptr())
            for psid, pid, psz in self._persistent_own_bufs:
                pbuf = self._persistent_dev_bufs.get(pid)
                if pbuf is None or pbuf.device != device or pbuf.numel() < psz:
                    pbuf = self._persistent_dev_bufs[pid] = torch.zeros((psz,), dtype=torch.uint8, device=device)
                self._io_ptrs_buf[psid] = int(pbuf.data_ptr())
            for sid, _nm, sh, dt in self._io_output_specs:
                if sid < len(self.user_ph_names) or any(psid == sid for psid, _ in self._io_param_slots):
                    self._out_bufs.append(torch.empty((0,), dtype=torch.uint8, device=device))
                    self._out_views.append(None)
                elif self.slot_alias_base[sid] >= 0:
                    b_sid, b_off = self.slot_alias_base[sid], self.slot_alias_offset[sid]
                    numel, eb = (math.prod(sh) if sh else 1), torch.empty((), dtype=dt).element_size()
                    raw_b = self.shared_page_table_buf.view(torch.uint8).reshape(-1) if b_sid == self._shared_pt_slot else self._persistent_dev_bufs[next(pid for ps, pid, _ in self._persistent_own_bufs if ps == b_sid)]  # type: ignore[union-attr]
                    self._out_bufs.append(torch.empty((0,), dtype=torch.uint8, device=device))
                    self._out_views.append(raw_b[b_off : b_off + numel * eb].view(dt).view(sh) if sh else raw_b[b_off : b_off + eb].view(dt).reshape(()))
                else:
                    numel, eb = (math.prod(sh) if sh else 1), torch.empty((), dtype=dt).element_size()
                    buf = torch.empty((max(self.slot_bytes[sid], numel * eb),), dtype=torch.uint8, device=device)
                    self._out_bufs.append(buf)
                    self._out_views.append(buf[: numel * eb].view(dt).view(sh) if sh else buf[:eb].view(dt).reshape(()))
                    self._io_ptrs_buf[sid] = int(buf.data_ptr())

    @staticmethod
    def _fe_ctx(reason: str) -> Any:
        try:
            from .eager_guard import allow_compiler_frontend
            return allow_compiler_frontend(reason)
        except ImportError:
            import contextlib
            return contextlib.nullcontext()

    def persistent_state_view(self, port_id: str, shape: Sequence[int] | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return a zero-copy GPU tensor view directly into persistent port ``port_id``."""
        b_sid, b_off, p_sz = self._persistent_port_slots[port_id]
        def_dev = next((t.device for t in self.param_tensors.values() if t.is_cuda), torch.device("cuda"))
        if self._shared_pt_slot >= 0 and b_sid == self._shared_pt_slot:
            if self.shared_page_table_buf is None:
                self._ensure_native_handle(def_dev)
            raw_b = self.shared_page_table_buf
            assert raw_b is not None
        else:
            if port_id not in self._persistent_dev_bufs:
                self._ensure_native_handle(def_dev)
            raw_b = self._persistent_dev_bufs[port_id]
        if shape is None or dtype is None:
            mp = next((p for p in (getattr(self.solved_tile_graph, "persistent_state_ports", ()) or ()) if p.port_id == port_id), None)
            se = (self.solved_tile_graph.edges.get(mp.in_edge) or self.solved_tile_graph.edges.get(mp.out_edge)) if mp is not None else None
            shape = shape if shape is not None else (tuple(int(x) for x in se.shape) if (se is not None and se.shape) else (p_sz,))
            dtype = dtype if dtype is not None else (torch.float32 if (se is not None and str(se.state.exec_codomain).lower() in ("f32", "fp32")) else torch.bfloat16)
        sh = tuple(int(x) for x in shape)
        with self._fe_ctx("sm120_persistent_state_view"):
            eb = torch.empty((), dtype=dtype).element_size()
            flat = raw_b.view(torch.uint8).reshape(-1)
            return flat[b_off : b_off + (math.prod(sh) if sh else 1) * eb].view(dtype).view(sh) if sh else flat[b_off : b_off + eb].view(dtype).reshape(())

    @property
    def is_cuda_graph_captured(self) -> bool:
        return bool(self._lib is not None and self._handle != 0 and self._lib.sm120_graph_is_captured(ctypes.c_void_p(self._handle)))

    def capture(self, *sample_inputs: torch.Tensor) -> None:
        if (sample_inputs and not sample_inputs[0].is_cuda) or (not sample_inputs and self.user_ph_names):
            raise RuntimeError("CUDA Graph capture requires CUDA input tensors")
        if not self.use_cuda_graph:
            self.use_cuda_graph = True
            self.close()
        _ = self(*sample_inputs)

    def __call__(self, *inputs: torch.Tensor) -> Any:
        if len(inputs) != len(self.user_ph_names):
            raise ValueError(f"CompiledSM120MeshGraph expected {len(self.user_ph_names)} user inputs ({self.user_ph_names}), got {len(inputs)}")
        dev = inputs[0].device if inputs else (self.shared_page_table_buf.device if self.shared_page_table_buf is not None else next((t.device for t in self.param_tensors.values() if t.is_cuda), torch.device("cuda")))
        if dev.type != "cuda":
            raise RuntimeError(f"CompiledSM120MeshGraph requires CUDA tensors (zero CPU/PyTorch fallbacks allowed); got {dev}")
        self._ensure_native_handle(dev)
        assert self._lib is not None and self._handle != 0
        keep_contig: list[torch.Tensor] = []
        for i, t in enumerate(inputs):
            if not t.is_contiguous():
                t = t.contiguous()
                keep_contig.append(t)
            self._io_ptrs_buf[i] = int(t.data_ptr())
        if self._shared_pt_slot >= 0 and self.shared_page_table_buf is not None:
            self._io_ptrs_buf[self._shared_pt_slot] = int(self.shared_page_table_buf.data_ptr())
        rc = self._lib.sm120_graph_run(ctypes.c_void_p(self._handle), ctypes.byref(self._io_ptrs_buf), self.num_io, ctypes.c_void_p(_current_cuda_stream_ptr(dev)))
        _ = keep_contig
        _check_cuda_rc(rc, "sm120_graph_run")
        outs = [
            (inputs[sid].view(sh) if sh else inputs[sid]) if sid < len(self.user_ph_names)
            else ((p_h.view(sh) if sh else p_h) if (p_h := next((pt for psid, pt, _ in self._device_params if psid == sid), None)) is not None else self._out_views[idx])
            for idx, (sid, _nm, sh, dt) in enumerate(self._io_output_specs)
        ]
        return outs[0] if len(outs) == 1 else tuple(outs)

    def run_steps(self, step_inputs: Sequence[Sequence[torch.Tensor]]) -> Any:
        """Execute N recurrent steps with zero host syncs and zero per-step allocations."""
        if not step_inputs:
            return None
        steps = [((s,) if isinstance(s, torch.Tensor) else tuple(s)) for s in step_inputs]
        first = steps[0]
        if not self.use_cuda_graph or len(steps) <= 1 or not self.user_ph_names or all(all(a.data_ptr() == b.data_ptr() for a, b in zip(s, first)) for s in steps[1:]):
            out: Any = None
            for args in steps:
                out = self(*args)
            return out
        dev = first[0].device
        if dev.type != "cuda":
            raise RuntimeError(f"CompiledSM120MeshGraph requires CUDA tensors; got {dev}")
        self._ensure_native_handle(dev)
        assert self._lib is not None and self._handle != 0
        if len(self._step_stage_bufs) != len(self.user_ph_names) or any(b.device != dev or b.numel() < t.numel() * t.element_size() for b, t in zip(self._step_stage_bufs, first)):
            with self._fe_ctx("sm120_graph_static_io_bind"):
                self._step_stage_bufs = [torch.empty((max(1, int(self.slot_bytes[i]), t.numel() * t.element_size()),), dtype=torch.uint8, device=dev) for i, t in enumerate(first)]
        if self._cu_memcpy_dtod_async is None:
            from .sm120_nvrtc_runtime import CudaDriverBinding
            fn = CudaDriverBinding().lib.cuMemcpyDtoDAsync_v2
            fn.argtypes, fn.restype = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p], ctypes.c_int
            self._cu_memcpy_dtod_async = fn
        st_ptr, stage_ptrs = _current_cuda_stream_ptr(dev), [int(b.data_ptr()) for b in self._step_stage_bufs]
        for i, ptr in enumerate(stage_ptrs):
            self._io_ptrs_buf[i] = ptr
        if self._shared_pt_slot >= 0 and self.shared_page_table_buf is not None:
            self._io_ptrs_buf[self._shared_pt_slot] = int(self.shared_page_table_buf.data_ptr())
        for args in steps:
            if len(args) != len(self.user_ph_names):
                raise ValueError(f"CompiledSM120MeshGraph expected {len(self.user_ph_names)} user inputs, got {len(args)}")
            for i, t in enumerate(args):
                if not t.is_contiguous():
                    raise RuntimeError("run_steps requires contiguous CUDA input tensors")
                if (rc_cp := self._cu_memcpy_dtod_async(stage_ptrs[i], int(t.data_ptr()), int(t.numel() * t.element_size()), ctypes.c_void_p(st_ptr))) != 0:
                    raise RuntimeError(f"cuMemcpyDtoDAsync_v2 failed with CUresult={rc_cp}")
            _check_cuda_rc(self._lib.sm120_graph_run(ctypes.c_void_p(self._handle), ctypes.byref(self._io_ptrs_buf), self.num_io, ctypes.c_void_p(st_ptr)), "sm120_graph_run")
        outs = [self._out_views[idx] for idx in range(len(self._io_output_specs))]
        return outs[0] if len(outs) == 1 else tuple(outs)

    def close(self) -> None:
        lib, handle = getattr(self, "_lib", None), getattr(self, "_handle", 0)
        if lib is not None and handle != 0:
            try:
                lib.sm120_graph_destroy(ctypes.c_void_p(handle))
            except Exception:
                pass
        self._handle, self._device, self._io_ptrs_buf = 0, None, None
        for entry in getattr(self, "_cu_func_entries", ()):
            if entry.owned_cubin_module and entry.driver is not None:
                try:
                    entry.driver.unload_module(entry.owned_cubin_module)
                except Exception:
                    pass
                entry.owned_cubin_module = 0
                if entry.kernel_source is not None:
                    entry.launch_desc.cu_func = 0
        if hasattr(self, "_device_params"):
            self._device_params.clear()
        if hasattr(self, "_out_bufs"):
            self._out_bufs.clear()
        if hasattr(self, "_step_stage_bufs"):
            self._step_stage_bufs.clear()

    def __del__(self) -> None:
        self.close()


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
            self._effective_weight = self.lm_head_weight.index_select(0, self.d2t.to(device=self.lm_head_weight.device, dtype=torch.long)).contiguous()
        else:
            self._effective_weight = self.lm_head_weight.to(torch.bfloat16).contiguous()

    @property
    def effective_vocab_size(self) -> int:
        return int(self._effective_weight.shape[0])

    def preallocate_workspaces(
        self, *, nb: int, blk: int, h_q: int, h_kv: int, head_dim: int, k_ctx: int, hidden_dim: int, device: torch.device | None = None,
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
        from .sm120_runtime import _run_sm120_solved_gemm
        orig_sh, w = tuple(hidden.shape), self._effective_weight
        n, k = int(w.shape[0]), int(w.shape[1])
        h2 = hidden if (hidden.ndim == 2 and hidden.dtype == torch.bfloat16 and hidden.is_contiguous()) else hidden.to(torch.bfloat16).reshape(-1, k).contiguous()
        out = _run_sm120_solved_gemm(h2, w, n=n, k=k, softcap=float(self.softcap))
        return out if len(orig_sh) == 2 else out.reshape(*orig_sh[:-1], n)

    def gather_gqa(
        self, q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, k_draft: torch.Tensor, v_draft: torch.Tensor,
        ctx_idx: torch.Tensor, ctx_valid: torch.Tensor, far_bias: torch.Tensor | None = None, *, k_base: int = 0, scale: float | None = None,
    ) -> torch.Tensor:
        return draft_gather_gqa(q, k_pool, v_pool, k_draft, v_draft, ctx_idx, ctx_valid, far_bias=far_bias, k_base=k_base, scale=scale, mask_mode=self.mask_mode, sub_block_size=self.sub_block_size)

    def train_loss_and_d_hidden(self, hidden: torch.Tensor, tids: torch.Tensor, tprobs: torch.Tensor, row_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tok_ce, d_h = lm_head_topk_ce_bwd(hidden, self._effective_weight, tids, tprobs, row_w, softcap=float(self.softcap), workspace=self.workspace)
        return tok_ce, d_h

    def train_step(self, *backbone_args: Any, tids: torch.Tensor, tprobs: torch.Tensor, row_w: torch.Tensor, **backbone_kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.train_loss_and_d_hidden(self.backbone(*backbone_args, **backbone_kwargs), tids, tprobs, row_w)


@dataclass
class CompiledFactorizedDraftCUDA:
    """SM120 compiled factorized draft step lowered via ``fx_cuda_sass`` + ``libsm120_contract_ops.so``."""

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
    cfg: Any, ep: Any, *, compile_bwd: bool = True, weight_loader: Callable[[str], torch.Tensor] | None = None,
    config: Any = None, use_cuda_graph: bool = False, **kwargs: Any,
) -> CompiledFactorizedDraftCUDA:
    """Compile an exported factorized draft ``ExportedProgram`` to SM120 SASS + ``libsm120_contract_ops.so``."""
    _ = kwargs
    from .fx_cuda_sass import compile_fx_cuda_sass
    gm, report = compile_fx_cuda_sass(ep.graph_module, config=config)
    return CompiledFactorizedDraftCUDA(
        cfg=cfg, graph_module=gm, report=report, workspace=SM120DraftWorkspaceManager("factorized_draft_cuda"),
        compile_bwd=bool(compile_bwd), weight_loader=weight_loader, use_cuda_graph=bool(use_cuda_graph),
    )


def prepare_absorbed_fwht64_weights(
    weights: dict[str, torch.Tensor],
    layer_specs: Sequence[Any],
    *,
    embed_weight_key: str | None = None,
    lm_head_weight_key: str | None = None,
    final_norm_weight_key: str | None = None,
) -> tuple[dict[str, torch.Tensor], Any]:
    """Offline-absorb block-64 FWHT and RMSNorm scales for SM120 zero-transform residual execution."""
    from .ortho_weight_absorb import pass_absorb_residual_fwht64

    return pass_absorb_residual_fwht64(
        weights,
        layer_specs,
        embed_weight_key=embed_weight_key,
        lm_head_weight_key=lm_head_weight_key,
        final_norm_weight_key=final_norm_weight_key,
    )


@dataclass(frozen=True)
class SM120TileFoldDescriptor:
    """Thin descriptor bundle pairing lifted ``TileMonoidProgram`` metadata with ``Sm120OpDesc``s."""

    kind: str  # "welford" | "online_lse" | "c2_affine_scan"
    alg_class: int
    red_op: int
    monoid_id: int
    wire_codec: str
    op_descs: tuple[Sm120OpDesc, ...]
    tile_program: Any
    transfer_graph: Any = None
    aux_bytes_per_row: int = 0


def build_welford_tile_fold_desc(
    batch: int,
    rows: int,
    cols: int,
    *,
    in_slot: int = 0,
    peer_slot: int = 1,
    out_slot: int = 2,
    flag_slot: int = -1,
    seq_slot: int = -1,
    eps: float = 1e-5,
    wire_codec: str = "bf16",
    vc_id: int = 0,
    slot_id: int = 0,
) -> SM120TileFoldDescriptor:
    """Emit a ``Welford`` (``ALG_C1_LIFTED`` / ``RED_WELFORD_F32``) SM120 tile-fold descriptor."""
    from .algebra import ALG_C1_LIFTED, RED_WELFORD_F32
    from .tile_monoid_ir import lift_welford_to_tile_ir

    prog = lift_welford_to_tile_ir(int(batch), int(rows), int(cols), eps=float(eps))
    wc_id = _sm120_tile_codec_id(wire_codec)
    mon_id = _sm120_tile_monoid_id("welford")
    flags = pack_sm120_tile_fold_op_flags(
        wire_codec=wc_id,
        index_mode=SM120_TILE_IDX_CONTIG,
        monoid_op=mon_id,
        vc_id=int(vc_id) & 0xFF,
    )
    desc = _make_op_desc(
        SM120_GRAPH_OP_TILE_AWAIT_FOLD,
        flags=flags,
        in_slots=[in_slot, peer_slot, -1, -1, -1, flag_slot, seq_slot, -1],
        out_slots=[out_slot, -1, -1, -1],
        u=[max(1, int(batch) * int(rows)), max(1, int(cols)), 0, int(slot_id)],
        f=[float(eps)],
    )
    return SM120TileFoldDescriptor(
        kind="welford",
        alg_class=ALG_C1_LIFTED,
        red_op=RED_WELFORD_F32,
        monoid_id=mon_id,
        wire_codec=wire_codec,
        op_descs=(desc,),
        tile_program=prog,
        aux_bytes_per_row=12,  # (count, mean, m2) FP32 triple
    )


def build_online_lse_tile_fold_desc(
    ce_contract: ChunkedOnlineLSEContract,
    *,
    in_slot: int = 0,
    peer_slot: int = 1,
    out_slot: int = 2,
    flag_slot: int = -1,
    seq_slot: int = -1,
    wire_codec: str = "had6_pk",
    vc_id: int = 0,
    slot_id: int = 0,
) -> SM120TileFoldDescriptor:
    """Emit an ``OnlineLSE`` (``ALG_C1_LIFTED`` / ``RED_ONLINE_LSE_F32``) SM120 tile-fold descriptor."""
    from .algebra import ALG_C1_LIFTED, RED_ONLINE_LSE_F32
    from .tile_monoid_ir import lift_chunked_lse_to_tile_ir

    prog = lift_chunked_lse_to_tile_ir(ce_contract)
    wc_id = _sm120_tile_codec_id(wire_codec)
    mon_id = _sm120_tile_monoid_id("online_lse")
    flags = pack_sm120_tile_fold_op_flags(
        wire_codec=wc_id,
        index_mode=SM120_TILE_IDX_CONTIG,
        monoid_op=mon_id,
        vc_id=int(vc_id) & 0xFF,
    )
    desc = _make_op_desc(
        SM120_GRAPH_OP_TILE_AWAIT_FOLD,
        flags=flags,
        in_slots=[in_slot, peer_slot, -1, -1, -1, flag_slot, seq_slot, -1],
        out_slots=[out_slot, -1, -1, -1],
        u=[max(1, int(ce_contract.N)), max(1, int(ce_contract.D)), 0, int(slot_id)],
        f=[float(ce_contract.softcap)],
    )
    return SM120TileFoldDescriptor(
        kind="online_lse",
        alg_class=ALG_C1_LIFTED,
        red_op=RED_ONLINE_LSE_F32,
        monoid_id=mon_id,
        wire_codec=wire_codec,
        op_descs=(desc,),
        tile_program=prog,
        aux_bytes_per_row=8,  # (row_max, row_lse) FP32 pair
    )


def build_c2_prefix_scan_tile_fold_descs(
    ranks: int,
    *,
    batch: int = 1,
    seq_len: int = 64,
    d_state: int = 64,
    direction: str = "forward",
    gain_mode: str = "scalar",
    in_slot: int = 0,
    peer_slot: int = 1,
    out_slot: int = 2,
    flag_slot: int = -1,
    seq_slot: int = -1,
    done_slot: int = -1,
    wire_codec: str = "bf16",
    fabric: Any = None,
) -> SM120TileFoldDescriptor:
    """Emit ``C2`` associative affine prefix/suffix scan SM120 tile publish+fold descriptors."""
    from .algebra import ALG_C2_INTERVAL, RED_AFFINE_SCAN_F32
    from .tile_monoid_ir import (
        WIRE_CODEC_BF16,
        WIRE_CODEC_HAD6_PK,
        WIRE_CODEC_HAD8_GATHER,
        lift_affine_scan_to_tile_ir,
        pass_schedule_prefix_scan_c2,
    )

    is_scalar = str(gain_mode).strip().lower() == "scalar"
    wc_key = str(wire_codec).strip().lower()
    wc_spec = (
        WIRE_CODEC_HAD6_PK
        if wc_key == "had6_pk"
        else (WIRE_CODEC_HAD8_GATHER if wc_key in ("had8", "had8_gather") else WIRE_CODEC_BF16)
    )
    prog = lift_affine_scan_to_tile_ir(
        int(batch),
        int(seq_len),
        int(d_state),
        is_block_scalar_gain=is_scalar,
        direction=direction,
    )
    tgraph = pass_schedule_prefix_scan_c2(
        int(ranks),
        num_rows=max(1, int(batch)),
        row_elems=max(1, int(d_state)),
        direction=direction,
        gain_mode="scalar" if is_scalar else "diag",
        fabric=fabric,
        wire_codec=wc_spec,
    )
    wc_id = _sm120_tile_codec_id(wire_codec)
    mon_id = _sm120_tile_monoid_id("c2_affine_scan")
    descs: list[Sm120OpDesc] = []
    for idx, edge in enumerate(tgraph.edges):
        vc_id = int(edge.tier) & 0xFF
        tile_flags = pack_sm120_tile_flags(
            c2_local_left=(edge.operand_order == "local_left"),
            c2_diag_gain=(not is_scalar),
            monoid_op=mon_id,
        )
        pub_flags = pack_sm120_tile_publish_op_flags(
            wire_codec=wc_id,
            index_mode=SM120_TILE_IDX_CONTIG,
            vc_id=vc_id,
            tile_flags=tile_flags,
        )
        fold_flags = pack_sm120_tile_fold_op_flags(
            wire_codec=wc_id,
            index_mode=SM120_TILE_IDX_CONTIG,
            monoid_op=mon_id,
            vc_id=vc_id,
            tile_flags=tile_flags,
        )
        descs.append(
            _make_op_desc(
                SM120_GRAPH_OP_TILE_PUBLISH,
                flags=pub_flags,
                in_slots=[in_slot, -1, -1, seq_slot, done_slot, -1, -1, -1],
                out_slots=[out_slot, peer_slot, flag_slot, -1],
                u=[int(edge.num_rows), int(edge.row_elems), int(edge.num_rows), int(edge.aux_bytes_per_row), 0, idx],
            )
        )
        descs.append(
            _make_op_desc(
                SM120_GRAPH_OP_TILE_AWAIT_FOLD,
                flags=fold_flags,
                in_slots=[in_slot, peer_slot, -1, -1, -1, flag_slot, seq_slot, -1],
                out_slots=[out_slot, -1, -1, -1],
                u=[int(edge.num_rows), int(edge.row_elems), 0, idx],
            )
        )
    aux_bpr = 4 if is_scalar else int(d_state) * 4
    return SM120TileFoldDescriptor(
        kind="c2_affine_scan",
        alg_class=ALG_C2_INTERVAL,
        red_op=RED_AFFINE_SCAN_F32,
        monoid_id=mon_id,
        wire_codec=wire_codec,
        op_descs=tuple(descs),
        tile_program=prog,
        transfer_graph=tgraph,
        aux_bytes_per_row=aux_bpr,
    )


__all__ = [
    "DRAFT_MASK_BLOCK_RECURRENT", "DRAFT_MASK_CAUSAL", "DRAFT_MASK_PARALLEL",
    "MG_OP_DRAFT_GATHER_GQA_BWD", "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", "MG_OP_DRAFT_GATHER_GQA_FWD",
    "MG_OP_LINEAR_DW", "MG_OP_LM_HEAD_TOPK_CE_BWD", "MG_OP_OPT_ADAMW", "MG_OP_OPT_MUON_NS", "MG_OP_ZERO_F32",
    "MUON_QUINTIC_COEFFS_5", "POLAR_EXPRESS_COEFFS_3", "POLAR_EXPRESS_COEFFS_5",
    "SM120_CU_FUNC_FLAG_BIND_SLOTS",
    "SM120_EW_ADD", "SM120_EW_ADD_CONST", "SM120_EW_ADD_SCALE", "SM120_EW_CAST_BF16_F32", "SM120_EW_CAST_F32_BF16",
    "SM120_EW_CLAMP", "SM120_EW_COPY", "SM120_EW_DIV", "SM120_EW_EXP", "SM120_EW_GELU", "SM120_EW_GELU_MUL",
    "SM120_EW_MUL", "SM120_EW_MUL_SLICE", "SM120_EW_NEG", "SM120_EW_RELU", "SM120_EW_RES_SCALE", "SM120_EW_RSQRT",
    "SM120_EW_RSUB_CONST", "SM120_EW_SCALE", "SM120_EW_SIGMOID", "SM120_EW_SILU", "SM120_EW_SILU_MUL",
    "SM120_EW_SOFTCAP", "SM120_EW_SUB", "SM120_EW_TANH",
    "SM120_GRAPH_OP_CONCAT", "SM120_GRAPH_OP_CROSSING_SUM_NORM", "SM120_GRAPH_OP_CU_FUNCTION", "SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD",
    "SM120_GRAPH_OP_CONTRACT", "SM120_GRAPH_OP_CONTRACT_FP8", "SM120_GRAPH_OP_CONTRACT_MIXED_NVFP4",
    "SM120_GRAPH_OP_ELEMENTWISE", "SM120_GRAPH_OP_EMBEDDING", "SM120_GRAPH_OP_FA4_BF16",
    "SM120_GRAPH_OP_FA4_TYPED", "SM120_GRAPH_OP_GATE_UP_ACT", "SM120_GRAPH_OP_GATHER_ROWS",
    "SM120_GRAPH_OP_HEAD_NORM_ROPE", "SM120_GRAPH_OP_LINEAR", "SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD",
    "SM120_GRAPH_OP_NIC_AWAIT_FOLD", "SM120_GRAPH_OP_NIC_PUBLISH",
    "SM120_GRAPH_OP_OPT_ADAMW", "SM120_GRAPH_OP_OPT_MUON_NS", "SM120_GRAPH_OP_PACK_DOMAIN",
    "SM120_GRAPH_OP_RMS_NORM", "SM120_GRAPH_OP_STREAM_JOIN", "SM120_GRAPH_OP_TILE_AWAIT_FOLD", "SM120_GRAPH_OP_TILE_PUBLISH",
    "SM120_GRAPH_OP_TRANSPOSE", "SM120_GRAPH_OP_ZERO_F32",
    "CompiledFactorizedDraftCUDA", "CompiledSM120DraftStep", "CompiledSM120MeshGraph",
    "DraftGatherGQAAutograd", "LMHeadTopKCEAutograd",
    "SM120DraftWorkspaceManager", "SM120FusedAdamW", "SM120FusedMuonNS",
    "SM120PolarMuonOptimizer", "SM120TileFoldDescriptor", "SM120WorkspaceManager",
    "Sm120CuFuncLaunchDesc", "Sm120Fa4FnTable", "Sm120OpDesc", "UnsupportedMeshIROpError",
    "build_c2_prefix_scan_tile_fold_descs", "build_online_lse_tile_fold_desc", "build_welford_tile_fold_desc",
    "compile_factorized_draft_cuda", "compile_sm120_draft_kernels_lib",
    "compile_sm120_fa4_lib", "compile_sm120_ops_lib",
    "draft_gather_gqa", "draft_gather_gqa_bwd", "draft_gather_gqa_fwd",
    "estimate_draft_gqa_bwd_scratch_bytes", "estimate_draft_gqa_fwd_scratch_bytes",
    "estimate_lm_head_topk_ce_scratch_bytes", "estimate_muon_ns_scratch_bytes",
    "get_default_draft_workspace", "is_sm120_draft_backend_available", "is_sm120_ops_backend_available",
    "kvshare_gather_gqa_sm120_bwd", "kvshare_gather_gqa_sm120_fwd",
    "lm_head_topk_ce", "lm_head_topk_ce_bwd",
    "load_sm120_draft_kernels_lib", "load_sm120_fa4_lib", "load_sm120_ops_lib",
    "opt_adamw_step", "opt_muon_ns_step", "parse_draft_mask_mode", "polyak_ema_multi_step",
    "prepare_absorbed_fwht64_weights",
    "quantize_nvfp4_blk16", "quantize_per_channel_vt_fp8", "quantize_per_row_fp8", "quantize_per_row_i8",
    "sm120_fused_adamw", "sm120_gather_gqa_bwd", "sm120_gather_gqa_fwd",
    "sm120_lm_head_topk_ce_bwd", "sm120_polar_express_bf16", "sm120_polar_express_ns",
]
