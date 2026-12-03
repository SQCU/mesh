# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native SM120 (sm_120a) CUDA/MMA + literal-SASS backend for factorized draft ops.

Provides:
  - Source-hash-cached compilation & ctypes loading of ``csrc/libsm120_draft_kernels.so``
    (zero Triton, zero PyTorch C++ ABI dependency, pure C ABI with ``cudaStream_t``).
  - Static ``ScopedWorkspacePlan`` scratch management (zero per-step allocations,
    CUDA-graph-safe).
  - Direct wrappers, ``torch.autograd.Function``s, and ``torch.ops.vllm_sasser.*`` /
    ``torch.ops.mesh.*`` registrations for:
      * ``MG_OP_DRAFT_GATHER_GQA_FWD = 115``
      * ``MG_OP_DRAFT_GATHER_GQA_BWD = 116``
      * ``MG_OP_LM_HEAD_TOPK_CE_BWD  = 117``
      * ``MG_OP_DRAFT_GATHER_GQA_BWD_CTX = 118``
  - ``CompiledSM120DraftStep`` combining factorized draft backbone + ``d2t`` /
    literal-SASS ``sm120_lm_head_sass`` head + ``libsm120_draft_kernels.so`` with
    zero Triton.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from . import numerics_ir as _numerics_ir
from .codec_registry import MemScope
from .compiled_plan import (
    ScopedWorkspaceOwner,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
)

# Canonical IR opcodes (fallback to contract ints so there is zero merge race)
MG_OP_LINEAR_DW: int = int(getattr(_numerics_ir, "MG_OP_LINEAR_DW", 30))
MG_OP_ZERO_F32: int = int(getattr(_numerics_ir, "MG_OP_ZERO_F32", 42))
MG_OP_DRAFT_GATHER_GQA_FWD: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_FWD", 115)
)
MG_OP_DRAFT_GATHER_GQA_BWD: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD", 116)
)
MG_OP_LM_HEAD_TOPK_CE_BWD: int = int(
    getattr(_numerics_ir, "MG_OP_LM_HEAD_TOPK_CE_BWD", 117)
)
MG_OP_DRAFT_GATHER_GQA_BWD_CTX: int = int(
    getattr(_numerics_ir, "MG_OP_DRAFT_GATHER_GQA_BWD_CTX", 118)
)
MG_OP_OPT_ADAMW: int = int(getattr(_numerics_ir, "MG_OP_OPT_ADAMW", 119))
MG_OP_OPT_MUON_NS: int = int(getattr(_numerics_ir, "MG_OP_OPT_MUON_NS", 120))

# Draft intra-block attention mask enum ints
DRAFT_MASK_PARALLEL: int = 0
DRAFT_MASK_CAUSAL: int = 1
DRAFT_MASK_BLOCK_RECURRENT: int = 2

_MASK_MODE_MAP: dict[str, int] = {
    "parallel": DRAFT_MASK_PARALLEL,
    "causal": DRAFT_MASK_CAUSAL,
    "block_recurrent": DRAFT_MASK_BLOCK_RECURRENT,
}

_FAR_BIAS_NONE: int = 0
_FAR_BIAS_PER_HEAD_FULL: int = 1
_FAR_BIAS_SHARED_TAIL: int = 2

_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 256, 512})
_ARENA_ALIGN_BYTES = 256

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_DEFAULT_LIB: ctypes.CDLL | None = None


def parse_draft_mask_mode(
    mask_mode: int | str | None = None,
    *,
    causal_draft: bool = False,
) -> int:
    """Normalize string/int ``mask_mode`` + legacy ``causal_draft`` to enum int."""
    if mask_mode is None:
        return DRAFT_MASK_CAUSAL if causal_draft else DRAFT_MASK_PARALLEL
    if isinstance(mask_mode, int) and not isinstance(mask_mode, bool):
        if mask_mode not in (
            DRAFT_MASK_PARALLEL,
            DRAFT_MASK_CAUSAL,
            DRAFT_MASK_BLOCK_RECURRENT,
        ):
            raise ValueError(f"Unsupported draft mask_mode int: {mask_mode}")
        if mask_mode == DRAFT_MASK_PARALLEL and causal_draft:
            return DRAFT_MASK_CAUSAL
        return mask_mode
    key = str(mask_mode).strip().lower()
    if key not in _MASK_MODE_MAP:
        raise ValueError(
            f"Unsupported draft mask_mode={mask_mode!r}; expected one of "
            f"{sorted(_MASK_MODE_MAP)}"
        )
    mode = _MASK_MODE_MAP[key]
    if mode == DRAFT_MASK_PARALLEL and causal_draft:
        return DRAFT_MASK_CAUSAL
    return mode


def _align_up(value: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    if value <= 0:
        return 0
    return ((value + align - 1) // align) * align


def _c_source_path() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "sm120_draft_kernels.cu"


def _default_so_path() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "libsm120_draft_kernels.so"


def _source_sha256(cu_path: Path, arch: str) -> str:
    h = hashlib.sha256()
    h.update(arch.encode("utf-8"))
    h.update(b"\0")
    h.update(cu_path.read_bytes())
    for hdr in sorted(cu_path.parent.glob("*.cuh")):
        h.update(b"\0")
        h.update(hdr.name.encode("utf-8"))
        h.update(b"\0")
        h.update(hdr.read_bytes())
    return h.hexdigest()


def _find_nvcc(nvcc: str = "nvcc") -> str | None:
    found = shutil.which(nvcc)
    if found:
        return found
    for candidate in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.3/bin/nvcc",
        "/usr/local/cuda-13/bin/nvcc",
        "/usr/local/cuda-12/bin/nvcc",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _candidate_lib_paths(lib_path: str | Path | None = None) -> tuple[Path, ...]:
    candidates: list[Path] = []
    if lib_path is not None:
        candidates.append(Path(lib_path))
    env_path = os.environ.get("SM120_DRAFT_KERNELS_LIB")
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve().parent
    candidates.extend(
        (
            here / "csrc" / "libsm120_draft_kernels.so",
            here / "libsm120_draft_kernels.so",
            Path("/usr/local/lib/libsm120_draft_kernels.so"),
        )
    )
    return tuple(candidates)


def compile_sm120_draft_kernels_lib(
    output_path: str | Path | None = None,
    *,
    nvcc: str = "nvcc",
    arch: str = "sm_120a",
    force: bool = False,
) -> Path:
    """Compile ``csrc/sm120_draft_kernels.cu`` into ``libsm120_draft_kernels.so``.

    Cached by SHA-256 of the CUDA source and target arch so repeated calls are O(1).
    """
    cu_path = _c_source_path()
    if not cu_path.is_file():
        raise FileNotFoundError(f"CUDA source not found: {cu_path}")

    out = (
        Path(output_path).resolve()
        if output_path is not None
        else _default_so_path().resolve()
    )
    hash_file = out.parent / f".{out.name}.sha256"
    digest = _source_sha256(cu_path, arch)

    if not force and out.is_file() and hash_file.is_file():
        try:
            if hash_file.read_text(encoding="utf-8").strip() == digest:
                return out
        except OSError:
            pass

    nvcc_bin = _find_nvcc(nvcc)
    if nvcc_bin is None:
        raise RuntimeError(
            f"nvcc compiler {nvcc!r} not found in PATH or /usr/local/cuda/bin; "
            f"cannot compile {cu_path}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    # Build to a sibling temp path inside out.parent (NEVER /tmp/) then atomic rename.
    staging = out.parent / f".{out.name}.{os.getpid()}.staging.so"
    cmd = [
        nvcc_bin,
        "-O3",
        "--use_fast_math",
        f"-arch={arch}",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        str(cu_path),
        "-o",
        str(staging),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        if staging.exists():
            staging.unlink(missing_ok=True)
        raise RuntimeError(
            f"nvcc failed (exit={res.returncode}) compiling {cu_path}:\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    os.replace(staging, out)
    try:
        hash_file.write_text(digest + "\n", encoding="utf-8")
    except OSError:
        pass
    with _LIB_LOCK:
        _LIB_CACHE.pop(out, None)
    return out


def _bind_lib_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float
    c_rc = ctypes.c_int

    lib.sm120_draft_gather_gqa_fwd_scratch_bytes.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
    ]
    lib.sm120_draft_gather_gqa_fwd_scratch_bytes.restype = c_i64

    lib.sm120_draft_gather_gqa_bwd_scratch_bytes.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
    ]
    lib.sm120_draft_gather_gqa_bwd_scratch_bytes.restype = c_i64

    lib.sm120_lm_head_topk_ce_bwd_scratch_bytes.argtypes = [c_i32, c_i32, c_i32]
    lib.sm120_lm_head_topk_ce_bwd_scratch_bytes.restype = c_i64

    lib.sm120_draft_gather_gqa_fwd_bf16.argtypes = [
        c_vp,  # q
        c_vp,  # k_pool
        c_vp,  # v_pool
        c_vp,  # k_draft
        c_vp,  # v_draft
        c_vp,  # ctx_idx
        c_vp,  # ctx_valid
        c_vp,  # far_bias
        c_vp,  # out
        c_vp,  # lse
        c_vp,  # scratch
        c_i64,  # scratch_bytes
        c_i64,
        c_i64,
        c_i64,
        c_i64,  # q strides (b, hkv, g, s)
        c_i64,
        c_i64,  # kp strides (c, h)
        c_i64,
        c_i64,  # vp strides (c, h)
        c_i64,
        c_i64,
        c_i64,  # kd strides (b, h, s)
        c_i64,
        c_i64,
        c_i64,  # vd strides (b, h, s)
        c_i64,
        c_i64,
        c_i64,
        c_i64,  # o strides (b, hkv, g, s)
        c_i64,
        c_i64,
        c_i64,
        c_i64,  # lse strides (b, hkv, g, s)
        c_i64,  # ci_sb
        c_i64,
        c_i64,  # fb_sb, fb_sh
        c_f32,  # scale
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,  # nb, H_kv, G, B_draft, D
        c_i32,
        c_i32,
        c_i32,  # K_ctx, k_base, k_far
        c_i32,
        c_i32,  # mask_mode, sub_block_size
        c_i32,
        c_i32,  # far_bias_mode, ctx_idx_is_i64
        c_vp,  # stream
    ]
    lib.sm120_draft_gather_gqa_fwd_bf16.restype = c_rc

    lib.sm120_draft_gather_gqa_bwd_bf16.argtypes = [
        c_vp,  # q
        c_vp,  # out
        c_vp,  # do
        c_vp,  # lse
        c_vp,  # k_pool
        c_vp,  # v_pool
        c_vp,  # k_draft
        c_vp,  # v_draft
        c_vp,  # ctx_idx
        c_vp,  # ctx_valid
        c_vp,  # far_bias
        c_vp,  # dq
        c_vp,  # dk_draft
        c_vp,  # dv_draft
        c_vp,  # d_far_bias
        c_vp,  # d_ctx_k
        c_vp,  # d_ctx_v
        c_vp,  # scratch
        c_i64,  # scratch_bytes
        c_i64,
        c_i64,
        c_i64,
        c_i64,  # q strides
        c_i64,
        c_i64,
        c_i64,
        c_i64,  # o strides
        c_i64,
        c_i64,
        c_i64,
        c_i64,  # do strides
        c_i64,
        c_i64,
        c_i64,
        c_i64,  # dq strides
        c_i64,
        c_i64,
        c_i64,
        c_i64,  # lse strides
        c_i64,
        c_i64,  # kp strides
        c_i64,
        c_i64,  # vp strides
        c_i64,
        c_i64,
        c_i64,  # kd strides
        c_i64,
        c_i64,
        c_i64,  # vd strides
        c_i64,
        c_i64,
        c_i64,  # dkd strides
        c_i64,
        c_i64,
        c_i64,  # dvd strides
        c_i64,
        c_i64,  # dck strides
        c_i64,
        c_i64,  # dcv strides
        c_i64,  # ci_sb
        c_i64,
        c_i64,  # fb_sb, fb_sh
        c_f32,  # scale
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,  # nb, H_kv, G, B_draft, D
        c_i32,
        c_i32,
        c_i32,  # K_ctx, k_base, k_far
        c_i32,
        c_i32,  # mask_mode, sub_block_size
        c_i32,
        c_i32,  # far_bias_mode, ctx_idx_is_i64
        c_i32,  # need_ctx_grad
        c_vp,  # stream
    ]
    lib.sm120_draft_gather_gqa_bwd_bf16.restype = c_rc

    lib.sm120_lm_head_topk_ce_bwd_bf16.argtypes = [
        c_vp,  # hidden
        c_vp,  # weight
        c_vp,  # tids
        c_vp,  # tprobs
        c_vp,  # row_w
        c_vp,  # tok_ce
        c_vp,  # d_hidden
        c_vp,  # scratch
        c_i64,  # scratch_bytes
        c_i32,  # N
        c_i32,  # D
        c_i32,  # V
        c_i32,  # K
        c_f32,  # softcap
        c_i32,  # tids_is_i64
        c_vp,  # stream
    ]
    lib.sm120_lm_head_topk_ce_bwd_bf16.restype = c_rc

    if hasattr(lib, "sm120_grad_norm_sq_flat_bf16"):
        lib.sm120_grad_norm_sq_flat_bf16.argtypes = [
            c_vp,  # grad_flat_ptr
            c_vp,  # grad_norm_sq_ptr
            c_i64,  # total_numel
            c_vp,  # stream
        ]
        lib.sm120_grad_norm_sq_flat_bf16.restype = c_rc

    if hasattr(lib, "sm120_grad_norm_sq_multi_bf16"):
        lib.sm120_grad_norm_sq_multi_bf16.argtypes = [
            c_vp,  # grad_ptrs_dev
            c_vp,  # numel_per_tensor
            c_vp,  # block_to_tensor
            c_vp,  # block_offsets
            c_vp,  # param_is_fp32
            c_vp,  # grad_norm_sq_ptr
            c_i32,  # num_tensors
            c_i32,  # num_blocks
            c_vp,  # stream
        ]
        lib.sm120_grad_norm_sq_multi_bf16.restype = c_rc

    if hasattr(lib, "sm120_fused_adamw_flat_bf16"):
        lib.sm120_fused_adamw_flat_bf16.argtypes = [
            c_vp,  # param_flat_ptr
            c_vp,  # grad_flat_ptr
            c_vp,  # m_flat_ptr
            c_vp,  # v_flat_ptr
            c_vp,  # grad_norm_sq_ptr
            c_f32,  # max_grad_norm
            c_f32,  # lr
            c_f32,  # beta1
            c_f32,  # beta2
            c_f32,  # eps
            c_f32,  # weight_decay
            c_f32,  # bc1_inv
            c_f32,  # bc2_inv
            c_i32,  # moments_bf16
            c_i32,  # zero_grad_after
            c_i64,  # total_numel
            c_vp,  # stream
        ]
        lib.sm120_fused_adamw_flat_bf16.restype = c_rc

    if hasattr(lib, "sm120_fused_adamw_multi_bf16"):
        lib.sm120_fused_adamw_multi_bf16.argtypes = [
            c_vp,  # param_ptrs_dev
            c_vp,  # grad_ptrs_dev
            c_vp,  # m_ptrs_dev
            c_vp,  # v_ptrs_dev
            c_vp,  # numel_per_tensor
            c_vp,  # block_to_tensor
            c_vp,  # block_offsets
            c_vp,  # param_is_fp32
            c_vp,  # grad_norm_sq_ptr
            c_f32,  # max_grad_norm
            c_f32,  # lr
            c_f32,  # beta1
            c_f32,  # beta2
            c_f32,  # eps
            c_f32,  # weight_decay
            c_f32,  # bc1_inv
            c_f32,  # bc2_inv
            c_i32,  # moments_bf16
            c_i32,  # zero_grad_after
            c_i32,  # num_tensors
            c_i32,  # num_blocks
            c_vp,  # stream
        ]
        lib.sm120_fused_adamw_multi_bf16.restype = c_rc

    if hasattr(lib, "sm120_muon_ns_scratch_bytes"):
        lib.sm120_muon_ns_scratch_bytes.argtypes = [c_i32, c_i32]
        lib.sm120_muon_ns_scratch_bytes.restype = c_i64

    if hasattr(lib, "sm120_polar_express_bf16"):
        lib.sm120_polar_express_bf16.argtypes = [
            c_vp,  # g_ptr
            c_vp,  # out_ptr
            c_vp,  # scratch_ptr
            c_i64,  # scratch_bytes
            c_i32,  # rows
            c_i32,  # cols
            c_i32,  # steps
            c_vp,  # coeffs_abc (const float* host ptr or NULL)
            c_f32,  # eps
            c_vp,  # stream
        ]
        lib.sm120_polar_express_bf16.restype = c_rc

    if hasattr(lib, "sm120_fused_muon_ns_step_bf16"):
        lib.sm120_fused_muon_ns_step_bf16.argtypes = [
            c_vp,  # param_ptr
            c_vp,  # grad_ptr
            c_vp,  # buf_ptr
            c_vp,  # grad_norm_sq_ptr
            c_vp,  # scratch_ptr
            c_i64,  # scratch_bytes
            c_i32,  # rows
            c_i32,  # cols
            c_i32,  # steps
            c_vp,  # coeffs_abc (const float* host ptr or NULL)
            c_f32,  # lr
            c_f32,  # momentum
            c_f32,  # weight_decay
            c_f32,  # rms_scale
            c_f32,  # max_grad_norm
            c_f32,  # eps
            c_i32,  # nesterov
            c_i32,  # zero_grad_after
            c_vp,  # stream
        ]
        lib.sm120_fused_muon_ns_step_bf16.restype = c_rc
    return lib


def load_sm120_draft_kernels_lib(
    lib_path: str | Path | None = None,
    *,
    auto_compile: bool = True,
) -> ctypes.CDLL:
    """Locate (or JIT-compile once) and load ``libsm120_draft_kernels.so``."""
    global _DEFAULT_LIB
    if lib_path is None and _DEFAULT_LIB is not None:
        return _DEFAULT_LIB
    with _LIB_LOCK:
        for cand in _candidate_lib_paths(lib_path):
            resolved = cand.resolve()
            if resolved in _LIB_CACHE:
                lib = _LIB_CACHE[resolved]
                if lib_path is None:
                    _DEFAULT_LIB = lib
                return lib
            if resolved.is_file():
                lib = _bind_lib_symbols(ctypes.CDLL(str(resolved)))
                _LIB_CACHE[resolved] = lib
                if lib_path is None:
                    _DEFAULT_LIB = lib
                return lib

    if auto_compile and _c_source_path().is_file() and _find_nvcc() is not None:
        built = compile_sm120_draft_kernels_lib(lib_path)
        with _LIB_LOCK:
            lib = _bind_lib_symbols(ctypes.CDLL(str(built)))
            _LIB_CACHE[built] = lib
            if lib_path is None:
                _DEFAULT_LIB = lib
            return lib

    raise FileNotFoundError(
        "Missing compiled SM120 draft kernels library libsm120_draft_kernels.so; "
        "build with `compile_sm120_draft_kernels_lib()` on an SM120 host."
    )


def is_sm120_draft_backend_available(device: Any = None) -> bool:
    """Return True iff CUDA is active and ``libsm120_draft_kernels.so`` is loadable."""
    if not torch.cuda.is_available():
        return False
    try:
        dev = torch.device(device) if device is not None else torch.device("cuda")
        if dev.type != "cuda":
            return False
        cap = torch.cuda.get_device_capability(dev)
        if cap[0] < 8:
            return False
        load_sm120_draft_kernels_lib(auto_compile=True)
        return True
    except Exception:
        return False


def _current_cuda_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _check_cuda_rc(rc: int, op_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op_name} failed with CUDA error code {rc}")


# ============================================================================
# Static ScopedWorkspacePlan Scratch Manager (Zero per-step allocations!)
# ============================================================================


def estimate_draft_gqa_fwd_scratch_bytes(
    nb: int, h_kv: int, g: int, blk: int, k_ctx: int, d: int
) -> int:
    """Mirror C kernel split-K scratch calculation for static arena planning."""
    m_q = g * blk
    n_m_tiles = (m_q + 15) // 16
    base_ctas = nb * h_kv * n_m_tiles
    if k_ctx <= 256 or base_ctas >= 170:
        return _ARENA_ALIGN_BYTES
    min_k = 256 if d >= 512 else 128
    hard_cap = 4 if d >= 512 else 8
    max_splits = max(1, min(hard_cap, k_ctx // min_k))
    desired = max(1, min(max_splits, (256 + base_ctas - 1) // base_ctas))
    if desired <= 1:
        return _ARENA_ALIGN_BYTES
    total_rows = nb * h_kv * m_q
    po_b = _align_up(total_rows * desired * d * 4)
    plse_b = _align_up(total_rows * desired * 4)
    return po_b + plse_b


def estimate_draft_gqa_bwd_scratch_bytes(
    nb: int, h_kv: int, g: int, blk: int, k_ctx: int, d: int
) -> int:
    """Mirror C kernel bwd scratch calculation for static arena planning."""
    m_q = g * blk
    total_rows = nb * h_kv * m_q
    delta_b = _align_up(total_rows * 4)
    n_m_tiles = (m_q + 15) // 16
    base_ctas = nb * h_kv * n_m_tiles
    if k_ctx <= 256 or base_ctas >= 170:
        return max(_ARENA_ALIGN_BYTES, delta_b)
    min_k = 256 if d >= 512 else 128
    hard_cap = 4 if d >= 512 else 8
    max_splits = max(1, min(hard_cap, k_ctx // min_k))
    desired = max(1, min(max_splits, (256 + base_ctas - 1) // base_ctas))
    if desired <= 1:
        return max(_ARENA_ALIGN_BYTES, delta_b)
    pdq_b = _align_up(total_rows * desired * d * 4)
    return delta_b + pdq_b


def estimate_lm_head_topk_ce_scratch_bytes(n: int, d: int, v: int) -> int:
    """Mirror C kernel L2-resident 1-pass chunked scratch (< 8 MiB for N<=256, D=2816)."""
    v_chunk = 10880
    if n > 128:
        v_chunk = 9984
        if n > 256:
            v_chunk = 4096
        if n > 512:
            v_chunk = 2048
        if n > 1024:
            v_chunk = 1024
    if d > 0:
        max_l2_v = ((64 * 1024 * 1024) // (2 * d) // 64) * 64
        max_l2_v = max(64, max_l2_v)
        if v_chunk > max_l2_v:
            v_chunk = max_l2_v
    if v_chunk > v:
        v_chunk = ((v + 63) // 64) * 64
    v_chunk = max(64, v_chunk)
    num_bn = (v_chunk + 63) // 64
    w_chunk_b = _align_up(n * v_chunk * 2)
    dh_acc_b = _align_up(n * d * 4)
    tile_m_b = _align_up(n * num_bn * 4)
    tile_l_b = _align_up(n * num_bn * 4)
    row_stats_b = _align_up(n * 3 * 4)
    return w_chunk_b + dh_acc_b + tile_m_b + tile_l_b + row_stats_b


def estimate_muon_ns_scratch_bytes(rows: int, cols: int) -> int:
    """Exact static scratch bytes for ``MG_OP_OPT_MUON_NS (120)``."""
    if rows <= 0 or cols <= 0:
        return _ARENA_ALIGN_BYTES
    m = min(int(rows), int(cols))
    n = max(int(rows), int(cols))
    m_pad = ((m + 63) // 64) * 64
    n_pad = ((n + 63) // 64) * 64
    x_b = _align_up(m_pad * n_pad * 2)
    a_b = _align_up(m_pad * m_pad * 2)
    return 2 * x_b + 2 * a_b + _ARENA_ALIGN_BYTES


class SM120DraftWorkspaceManager:
    """Per-scope static ``ScopedWorkspacePlan`` scratch owner (CUDA-graph-safe).

    Allocates a single lazily-grown uint8 buffer per ``(device, stream_key, scope_id)``
    with an O(1) fast-path pointer cache so steady-state steps incur < 0.3 us overhead
    and ZERO dynamic HBM allocations.
    """

    def __init__(self, scope_prefix: str = "sm120_draft") -> None:
        self._scope_prefix = scope_prefix
        self._owner = ScopedWorkspaceOwner()
        self._lock = threading.Lock()
        self._high_water: dict[str, int] = {}
        self._plans: dict[tuple[str, str], ScopedWorkspacePlan] = {}
        # Fast-path cache: (dev_idx, stream_ptr, scope_tag) -> (buf_tensor, data_ptr, nbytes)
        self._fast_cache: dict[tuple[int, int, str], tuple[torch.Tensor, int, int]] = {}

    def plan_for(
        self,
        scope_tag: str,
        required_bytes: int,
        *,
        device: torch.device,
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
                        slot_id=0,
                        byte_offset=0,
                        nbytes=hw,
                        align=_ARENA_ALIGN_BYTES,
                        value_names=(scope_id,),
                        mem_scope=MemScope.TRANSIENT_ARENA,
                    ),
                ),
            )
            plan.validate()
            self._plans[key] = plan
            return plan

    def acquire_scratch(
        self,
        scope_tag: str,
        required_bytes: int,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, ScopedWorkspacePlan]:
        plan = self.plan_for(scope_tag, required_bytes, device=device)
        buf = self._owner.acquire_buffer(plan, device=device, stream_key=plan.stream_key)
        return buf, plan

    def acquire_scratch_fast(
        self,
        scope_tag: str,
        required_bytes: int,
        *,
        device: torch.device,
        stream_ptr: int,
    ) -> tuple[int, int]:
        """O(1) fast-path returning ``(data_ptr, nbytes)`` without per-call validation."""
        dev_idx = 0 if device.index is None else int(device.index)
        fkey = (dev_idx, stream_ptr, scope_tag)
        hit = self._fast_cache.get(fkey)
        if hit is not None and hit[2] >= required_bytes:
            return hit[1], hit[2]
        buf, _ = self.acquire_scratch(scope_tag, required_bytes, device=device)
        ptr = int(buf.data_ptr())
        nb = int(buf.numel())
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
        """Pre-allocate all static scratch workspaces before CUDA graph capture."""
        plans: dict[str, ScopedWorkspacePlan] = {}
        if gqa_fwd_bytes > 0:
            _, plans["gqa_fwd"] = self.acquire_scratch(
                "gqa_fwd", gqa_fwd_bytes, device=device
            )
        if gqa_bwd_bytes > 0:
            _, plans["gqa_bwd"] = self.acquire_scratch(
                "gqa_bwd", gqa_bwd_bytes, device=device
            )
        if lm_head_bytes > 0:
            _, plans["lm_head"] = self.acquire_scratch(
                "lm_head", lm_head_bytes, device=device
            )
        if muon_ns_bytes > 0:
            _, plans["muon_ns"] = self.acquire_scratch(
                "muon_ns", muon_ns_bytes, device=device
            )
        return plans

    def release_all(self) -> None:
        self._owner.release()
        with self._lock:
            self._plans.clear()
            self._high_water.clear()
            self._fast_cache.clear()


_DEFAULT_WORKSPACE = SM120DraftWorkspaceManager("sm120_draft_default")


def get_default_draft_workspace() -> SM120DraftWorkspaceManager:
    return _DEFAULT_WORKSPACE


# ============================================================================
# Low-level Strided Launchers (shared by canonical [nb*blk, H_q, D] AND
# zero-copy kvshare [nb, H_kv, G*B, D] layouts!)
# ============================================================================


def _prepare_far_bias(
    far_bias: torch.Tensor | None,
    nb: int,
    h_q: int,
    k_ctx: int,
    k_base: int,
) -> tuple[torch.Tensor | None, int, int, int, int, int]:
    """Return (fb_contig, mode, k_base, k_far, fb_sb, fb_sh)."""
    if far_bias is None or far_bias.numel() == 0:
        return None, _FAR_BIAS_NONE, int(k_base), 0, 0, 0
    fb = far_bias.float().contiguous()
    if fb.ndim == 3:
        # [nb, H_q, K_ctx]
        if fb.shape != (nb, h_q, k_ctx):
            raise ValueError(
                f"3D far_bias expected shape {(nb, h_q, k_ctx)}, got {tuple(fb.shape)}"
            )
        return fb, _FAR_BIAS_PER_HEAD_FULL, 0, k_ctx, int(fb.stride(0)), int(fb.stride(1))
    if fb.ndim == 2:
        # [nb, K_far] shared across heads starting at k_base
        if fb.shape[0] != nb:
            raise ValueError(
                f"2D far_bias expected batch dim {nb}, got {tuple(fb.shape)}"
            )
        return fb, _FAR_BIAS_SHARED_TAIL, int(k_base), int(fb.shape[1]), int(fb.stride(0)), 0
    raise ValueError(f"Unsupported far_bias rank {fb.ndim}, expected 2 or 3")


def _launch_gather_gqa_fwd_strided(
    *,
    q: torch.Tensor,
    q_strides: tuple[int, int, int, int],
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    k_draft: torch.Tensor,
    kd_strides: tuple[int, int, int],
    v_draft: torch.Tensor,
    vd_strides: tuple[int, int, int],
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None,
    out: torch.Tensor,
    o_strides: tuple[int, int, int, int],
    lse: torch.Tensor,
    lse_strides: tuple[int, int, int, int],
    nb: int,
    h_kv: int,
    g: int,
    blk: int,
    d: int,
    k_base: int,
    scale: float,
    mask_mode: int,
    sub_block_size: int,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if d not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"SM120 draft gather-GQA supports head_dim in {sorted(_SUPPORTED_HEAD_DIMS)}, got {d}"
        )
    if q.dtype != torch.bfloat16 or not q.is_cuda:
        raise ValueError(f"Expected CUDA bf16 q, got {q.dtype} on {q.device}")
    if k_pool.stride(-1) != 1 or v_pool.stride(-1) != 1:
        k_pool = k_pool.contiguous()
        v_pool = v_pool.contiguous()
    if k_pool.dtype != torch.bfloat16:
        k_pool = k_pool.to(torch.bfloat16)
    if v_pool.dtype != torch.bfloat16:
        v_pool = v_pool.to(torch.bfloat16)
    if k_draft.dtype != torch.bfloat16:
        k_draft = k_draft.to(torch.bfloat16)
    if v_draft.dtype != torch.bfloat16:
        v_draft = v_draft.to(torch.bfloat16)

    if ctx_idx.dtype not in (torch.int32, torch.int64):
        ctx_idx = ctx_idx.to(torch.int64)
    if not ctx_idx.is_contiguous():
        ctx_idx = ctx_idx.contiguous()
    if ctx_valid.dtype != torch.uint8:
        ctx_valid = ctx_valid.to(torch.uint8)
    if not ctx_valid.is_contiguous():
        ctx_valid = ctx_valid.contiguous()
    k_ctx = int(ctx_idx.shape[1])

    fb, fb_mode, eff_k_base, k_far, fb_sb, fb_sh = _prepare_far_bias(
        far_bias, nb, h_kv * g, k_ctx, k_base
    )
    lib = load_sm120_draft_kernels_lib()
    need_bytes = estimate_draft_gqa_fwd_scratch_bytes(nb, h_kv, g, blk, k_ctx, d)
    ws = workspace or _DEFAULT_WORKSPACE
    stream_ptr = _current_cuda_stream_ptr(q.device)
    scratch_ptr, scratch_nbytes = ws.acquire_scratch_fast(
        "gqa_fwd", need_bytes, device=q.device, stream_ptr=stream_ptr
    )

    rc = lib.sm120_draft_gather_gqa_fwd_bf16(
        q.data_ptr(),
        k_pool.data_ptr(),
        v_pool.data_ptr(),
        k_draft.data_ptr(),
        v_draft.data_ptr(),
        ctx_idx.data_ptr(),
        ctx_valid.data_ptr(),
        fb.data_ptr() if fb is not None else 0,
        out.data_ptr(),
        lse.data_ptr(),
        scratch_ptr,
        scratch_nbytes,
        q_strides[0],
        q_strides[1],
        q_strides[2],
        q_strides[3],
        int(k_pool.stride(0)),
        int(k_pool.stride(1)),
        int(v_pool.stride(0)),
        int(v_pool.stride(1)),
        kd_strides[0],
        kd_strides[1],
        kd_strides[2],
        vd_strides[0],
        vd_strides[1],
        vd_strides[2],
        o_strides[0],
        o_strides[1],
        o_strides[2],
        o_strides[3],
        lse_strides[0],
        lse_strides[1],
        lse_strides[2],
        lse_strides[3],
        int(ctx_idx.stride(0)),
        fb_sb,
        fb_sh,
        float(scale),
        int(nb),
        int(h_kv),
        int(g),
        int(blk),
        int(d),
        int(k_ctx),
        int(eff_k_base),
        int(k_far),
        int(mask_mode),
        int(sub_block_size),
        int(fb_mode),
        1 if ctx_idx.dtype == torch.int64 else 0,
        stream_ptr,
    )
    _check_cuda_rc(rc, "sm120_draft_gather_gqa_fwd_bf16")
    return out, lse


def _launch_gather_gqa_bwd_strided(
    *,
    q: torch.Tensor,
    q_strides: tuple[int, int, int, int],
    out: torch.Tensor,
    o_strides: tuple[int, int, int, int],
    grad_out: torch.Tensor,
    do_strides: tuple[int, int, int, int],
    lse: torch.Tensor,
    lse_strides: tuple[int, int, int, int],
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    k_draft: torch.Tensor,
    kd_strides: tuple[int, int, int],
    v_draft: torch.Tensor,
    vd_strides: tuple[int, int, int],
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None,
    dq: torch.Tensor,
    dq_strides: tuple[int, int, int, int],
    dk_draft: torch.Tensor,
    dkd_strides: tuple[int, int, int],
    dv_draft: torch.Tensor,
    dvd_strides: tuple[int, int, int],
    nb: int,
    h_kv: int,
    g: int,
    blk: int,
    d: int,
    k_base: int,
    scale: float,
    mask_mode: int,
    sub_block_size: int,
    need_ctx_grad: bool = False,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if d not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"SM120 draft gather-GQA bwd supports head_dim in {sorted(_SUPPORTED_HEAD_DIMS)}, got {d}"
        )
    if k_pool.stride(-1) != 1 or v_pool.stride(-1) != 1:
        k_pool = k_pool.contiguous()
        v_pool = v_pool.contiguous()
    if k_pool.dtype != torch.bfloat16:
        k_pool = k_pool.to(torch.bfloat16)
    if v_pool.dtype != torch.bfloat16:
        v_pool = v_pool.to(torch.bfloat16)
    if ctx_idx.dtype not in (torch.int32, torch.int64):
        ctx_idx = ctx_idx.to(torch.int64)
    if not ctx_idx.is_contiguous():
        ctx_idx = ctx_idx.contiguous()
    if ctx_valid.dtype != torch.uint8:
        ctx_valid = ctx_valid.to(torch.uint8)
    if not ctx_valid.is_contiguous():
        ctx_valid = ctx_valid.contiguous()
    k_ctx = int(ctx_idx.shape[1])

    fb, fb_mode, eff_k_base, k_far, fb_sb, fb_sh = _prepare_far_bias(
        far_bias, nb, h_kv * g, k_ctx, k_base
    )
    d_far_bias: torch.Tensor | None = None
    if fb is not None:
        d_far_bias = torch.zeros_like(fb, dtype=torch.float32)

    d_ctx_k: torch.Tensor | None = None
    d_ctx_v: torch.Tensor | None = None
    if need_ctx_grad:
        d_ctx_k = torch.zeros(k_pool.shape, dtype=torch.float32, device=q.device)
        d_ctx_v = torch.zeros(v_pool.shape, dtype=torch.float32, device=q.device)

    lib = load_sm120_draft_kernels_lib()
    need_bytes = estimate_draft_gqa_bwd_scratch_bytes(nb, h_kv, g, blk, k_ctx, d)
    ws = workspace or _DEFAULT_WORKSPACE
    stream_ptr = _current_cuda_stream_ptr(q.device)
    scratch_ptr, scratch_nbytes = ws.acquire_scratch_fast(
        "gqa_bwd", need_bytes, device=q.device, stream_ptr=stream_ptr
    )

    rc = lib.sm120_draft_gather_gqa_bwd_bf16(
        q.data_ptr(),
        out.data_ptr(),
        grad_out.data_ptr(),
        lse.data_ptr(),
        k_pool.data_ptr(),
        v_pool.data_ptr(),
        k_draft.data_ptr(),
        v_draft.data_ptr(),
        ctx_idx.data_ptr(),
        ctx_valid.data_ptr(),
        fb.data_ptr() if fb is not None else 0,
        dq.data_ptr(),
        dk_draft.data_ptr(),
        dv_draft.data_ptr(),
        d_far_bias.data_ptr() if d_far_bias is not None else 0,
        d_ctx_k.data_ptr() if d_ctx_k is not None else 0,
        d_ctx_v.data_ptr() if d_ctx_v is not None else 0,
        scratch_ptr,
        scratch_nbytes,
        q_strides[0],
        q_strides[1],
        q_strides[2],
        q_strides[3],
        o_strides[0],
        o_strides[1],
        o_strides[2],
        o_strides[3],
        do_strides[0],
        do_strides[1],
        do_strides[2],
        do_strides[3],
        dq_strides[0],
        dq_strides[1],
        dq_strides[2],
        dq_strides[3],
        lse_strides[0],
        lse_strides[1],
        lse_strides[2],
        lse_strides[3],
        int(k_pool.stride(0)),
        int(k_pool.stride(1)),
        int(v_pool.stride(0)),
        int(v_pool.stride(1)),
        kd_strides[0],
        kd_strides[1],
        kd_strides[2],
        vd_strides[0],
        vd_strides[1],
        vd_strides[2],
        dkd_strides[0],
        dkd_strides[1],
        dkd_strides[2],
        dvd_strides[0],
        dvd_strides[1],
        dvd_strides[2],
        int(d_ctx_k.stride(0)) if d_ctx_k is not None else 0,
        int(d_ctx_k.stride(1)) if d_ctx_k is not None else 0,
        int(d_ctx_v.stride(0)) if d_ctx_v is not None else 0,
        int(d_ctx_v.stride(1)) if d_ctx_v is not None else 0,
        int(ctx_idx.stride(0)),
        fb_sb,
        fb_sh,
        float(scale),
        int(nb),
        int(h_kv),
        int(g),
        int(blk),
        int(d),
        int(k_ctx),
        int(eff_k_base),
        int(k_far),
        int(mask_mode),
        int(sub_block_size),
        int(fb_mode),
        1 if ctx_idx.dtype == torch.int64 else 0,
        1 if need_ctx_grad else 0,
        stream_ptr,
    )
    _check_cuda_rc(rc, "sm120_draft_gather_gqa_bwd_bf16")
    return dq, dk_draft, dv_draft, d_far_bias, d_ctx_k, d_ctx_v


# ============================================================================
# Public Python API: Canonical [nb*blk, H_q, D] AND Zero-Copy kvshare Layout
# ============================================================================


def draft_gather_gqa_fwd(
    q: torch.Tensor,  # [nb*blk, H_q, D] bf16
    k_pool: torch.Tensor,  # [C, H_kv, D] bf16
    v_pool: torch.Tensor,  # [C, H_kv, D] bf16
    k_draft: torch.Tensor,  # [nb*blk, H_kv, D] bf16
    v_draft: torch.Tensor,  # [nb*blk, H_kv, D] bf16
    ctx_idx: torch.Tensor,  # [nb, K_ctx] i32/i64
    ctx_valid: torch.Tensor,  # [nb, K_ctx] bool/u8
    far_bias: torch.Tensor | None = None,  # [nb, H_q, K_ctx] or [nb, K_far] f32
    *,
    k_base: int = 0,
    scale: float | None = None,
    mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical SM120 ``MG_OP_DRAFT_GATHER_GQA_FWD (115)`` forward pass."""
    q_c = q.contiguous()
    kd_c = k_draft.contiguous()
    vd_c = v_draft.contiguous()
    nb = int(ctx_idx.shape[0])
    total_tok, h_q, d = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
    h_kv = int(kd_c.shape[1])
    if total_tok % nb != 0:
        raise ValueError(f"q rows {total_tok} not divisible by nb={nb}")
    blk = total_tok // nb
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} not divisible by H_kv={h_kv}")
    g = h_q // h_kv
    eff_scale = (d**-0.5) if scale is None else float(scale)
    mm = parse_draft_mask_mode(mask_mode)

    out = torch.empty_like(q_c)
    lse = torch.empty((total_tok, h_q), dtype=torch.float32, device=q_c.device)

    q_st = (blk * h_q * d, g * d, d, h_q * d)
    kd_st = (blk * h_kv * d, d, h_kv * d)
    lse_st = (blk * h_q, g, 1, h_q)
    return _launch_gather_gqa_fwd_strided(
        q=q_c,
        q_strides=q_st,
        k_pool=k_pool,
        v_pool=v_pool,
        k_draft=kd_c,
        kd_strides=kd_st,
        v_draft=vd_c,
        vd_strides=kd_st,
        ctx_idx=ctx_idx,
        ctx_valid=ctx_valid,
        far_bias=far_bias,
        out=out,
        o_strides=q_st,
        lse=lse,
        lse_strides=lse_st,
        nb=nb,
        h_kv=h_kv,
        g=g,
        blk=blk,
        d=d,
        k_base=k_base,
        scale=eff_scale,
        mask_mode=mm,
        sub_block_size=int(sub_block_size),
        workspace=workspace,
    )


def draft_gather_gqa_bwd(
    q: torch.Tensor,  # [nb*blk, H_q, D]
    out: torch.Tensor,  # [nb*blk, H_q, D]
    grad_out: torch.Tensor,  # [nb*blk, H_q, D]
    lse: torch.Tensor,  # [nb*blk, H_q]
    k_pool: torch.Tensor,  # [C, H_kv, D]
    v_pool: torch.Tensor,  # [C, H_kv, D]
    k_draft: torch.Tensor,  # [nb*blk, H_kv, D]
    v_draft: torch.Tensor,  # [nb*blk, H_kv, D]
    ctx_idx: torch.Tensor,  # [nb, K_ctx]
    ctx_valid: torch.Tensor,  # [nb, K_ctx]
    far_bias: torch.Tensor | None = None,
    *,
    k_base: int = 0,
    scale: float | None = None,
    mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1,
    need_ctx_grad: bool = False,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Canonical SM120 ``MG_OP_DRAFT_GATHER_GQA_BWD (116/118)`` backward pass."""
    q_c = q.contiguous()
    o_c = out.contiguous()
    do_c = grad_out.to(q_c.dtype).contiguous()
    lse_c = lse.float().contiguous()
    kd_c = k_draft.contiguous()
    vd_c = v_draft.contiguous()

    nb = int(ctx_idx.shape[0])
    total_tok, h_q, d = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
    h_kv = int(kd_c.shape[1])
    blk = total_tok // nb
    g = h_q // h_kv
    eff_scale = (d**-0.5) if scale is None else float(scale)
    mm = parse_draft_mask_mode(mask_mode)

    dq = torch.empty_like(q_c)
    dk_draft = torch.empty_like(kd_c)
    dv_draft = torch.empty_like(vd_c)

    q_st = (blk * h_q * d, g * d, d, h_q * d)
    kd_st = (blk * h_kv * d, d, h_kv * d)
    lse_st = (blk * h_q, g, 1, h_q)
    return _launch_gather_gqa_bwd_strided(
        q=q_c,
        q_strides=q_st,
        out=o_c,
        o_strides=q_st,
        grad_out=do_c,
        do_strides=q_st,
        lse=lse_c,
        lse_strides=lse_st,
        k_pool=k_pool,
        v_pool=v_pool,
        k_draft=kd_c,
        kd_strides=kd_st,
        v_draft=vd_c,
        vd_strides=kd_st,
        ctx_idx=ctx_idx,
        ctx_valid=ctx_valid,
        far_bias=far_bias,
        dq=dq,
        dq_strides=q_st,
        dk_draft=dk_draft,
        dkd_strides=kd_st,
        dv_draft=dv_draft,
        dvd_strides=kd_st,
        nb=nb,
        h_kv=h_kv,
        g=g,
        blk=blk,
        d=d,
        k_base=k_base,
        scale=eff_scale,
        mask_mode=mm,
        sub_block_size=int(sub_block_size),
        need_ctx_grad=bool(need_ctx_grad),
        workspace=workspace,
    )


def kvshare_gather_gqa_sm120_fwd(
    qr: torch.Tensor,  # [nb, H_kv, G*B, D] bf16 contiguous
    k_pool: torch.Tensor,  # [C, H_kv, D] bf16
    v_pool: torch.Tensor,  # [C, H_kv, D] bf16
    k_draft: torch.Tensor,  # [nb, H_kv, B, D] bf16 contiguous
    v_draft: torch.Tensor,  # [nb, H_kv, B, D] bf16 contiguous
    ctx_idx: torch.Tensor,  # [nb, K_ctx] i32/i64
    ctx_valid: torch.Tensor,  # [nb, K_ctx] u8/bool
    far_bias: torch.Tensor | None = None,  # [nb, K_far] or [nb, H_q, K_ctx] f32
    k_base: int = 0,
    scale: float = 1.0,
    mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy ``kvshare_attn_ops`` layout ([nb, H_kv, G*B, D]) SM120 forward."""
    qr_c = qr.contiguous()
    kd_c = k_draft.contiguous()
    vd_c = v_draft.contiguous()
    nb, h_kv, m_q, d = (int(x) for x in qr_c.shape)
    blk = int(kd_c.shape[2])
    if m_q % blk != 0:
        raise ValueError(f"M_Q={m_q} not divisible by B_draft={blk}")
    g = m_q // blk
    mm = parse_draft_mask_mode(mask_mode)

    out = torch.empty_like(qr_c)
    lse = torch.empty((nb, h_kv, m_q), dtype=torch.float32, device=qr_c.device)

    q_st = (int(qr_c.stride(0)), int(qr_c.stride(1)), blk * d, d)
    kd_st = (int(kd_c.stride(0)), int(kd_c.stride(1)), int(kd_c.stride(2)))
    vd_st = (int(vd_c.stride(0)), int(vd_c.stride(1)), int(vd_c.stride(2)))
    lse_st = (h_kv * m_q, m_q, blk, 1)
    return _launch_gather_gqa_fwd_strided(
        q=qr_c,
        q_strides=q_st,
        k_pool=k_pool,
        v_pool=v_pool,
        k_draft=kd_c,
        kd_strides=kd_st,
        v_draft=vd_c,
        vd_strides=vd_st,
        ctx_idx=ctx_idx,
        ctx_valid=ctx_valid,
        far_bias=far_bias,
        out=out,
        o_strides=q_st,
        lse=lse,
        lse_strides=lse_st,
        nb=nb,
        h_kv=h_kv,
        g=g,
        blk=blk,
        d=d,
        k_base=k_base,
        scale=float(scale),
        mask_mode=mm,
        sub_block_size=int(sub_block_size),
        workspace=workspace,
    )


def kvshare_gather_gqa_sm120_bwd(
    qr: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None = None,
    k_base: int = 0,
    scale: float = 1.0,
    mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1,
    need_ctx_grad: bool = False,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Zero-copy ``kvshare_attn_ops`` layout ([nb, H_kv, G*B, D]) SM120 backward."""
    qr_c = qr.contiguous()
    o_c = out.contiguous()
    do_c = grad_out.to(qr_c.dtype).contiguous()
    lse_c = lse.float().contiguous()
    kd_c = k_draft.contiguous()
    vd_c = v_draft.contiguous()

    nb, h_kv, m_q, d = (int(x) for x in qr_c.shape)
    blk = int(kd_c.shape[2])
    g = m_q // blk
    mm = parse_draft_mask_mode(mask_mode)

    dq = torch.empty_like(qr_c)
    dk_draft = torch.empty_like(kd_c)
    dv_draft = torch.empty_like(vd_c)

    q_st = (int(qr_c.stride(0)), int(qr_c.stride(1)), blk * d, d)
    kd_st = (int(kd_c.stride(0)), int(kd_c.stride(1)), int(kd_c.stride(2)))
    vd_st = (int(vd_c.stride(0)), int(vd_c.stride(1)), int(vd_c.stride(2)))
    lse_st = (h_kv * m_q, m_q, blk, 1)
    return _launch_gather_gqa_bwd_strided(
        q=qr_c,
        q_strides=q_st,
        out=o_c,
        o_strides=q_st,
        grad_out=do_c,
        do_strides=q_st,
        lse=lse_c,
        lse_strides=lse_st,
        k_pool=k_pool,
        v_pool=v_pool,
        k_draft=kd_c,
        kd_strides=kd_st,
        v_draft=vd_c,
        vd_strides=vd_st,
        ctx_idx=ctx_idx,
        ctx_valid=ctx_valid,
        far_bias=far_bias,
        dq=dq,
        dq_strides=q_st,
        dk_draft=dk_draft,
        dkd_strides=kd_st,
        dv_draft=dv_draft,
        dvd_strides=vd_st,
        nb=nb,
        h_kv=h_kv,
        g=g,
        blk=blk,
        d=d,
        k_base=k_base,
        scale=float(scale),
        mask_mode=mm,
        sub_block_size=int(sub_block_size),
        need_ctx_grad=bool(need_ctx_grad),
        workspace=workspace,
    )


def lm_head_topk_ce_bwd(
    hidden: torch.Tensor,  # [..., D] bf16
    weight: torch.Tensor,  # [V, D] bf16
    tids: torch.Tensor,  # [..., K] i32/i64
    tprobs: torch.Tensor,  # [..., K] f32
    row_w: torch.Tensor,  # [...] f32
    *,
    softcap: float = 30.0,
    workspace: SM120DraftWorkspaceManager | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-logits-HBM SM120 ``MG_OP_LM_HEAD_TOPK_CE_BWD (117)`` fused fwd+bwd."""
    orig_shape = hidden.shape
    d = int(orig_shape[-1])
    n = int(hidden.numel() // d)
    v = int(weight.shape[0])
    k = int(tids.shape[-1])

    h_c = hidden.reshape(n, d)
    if h_c.dtype != torch.bfloat16:
        h_c = h_c.to(torch.bfloat16)
    if not h_c.is_contiguous():
        h_c = h_c.contiguous()
    w_c = weight if (weight.dtype == torch.bfloat16 and weight.is_contiguous()) else weight.to(torch.bfloat16).contiguous()
    if tids.dtype not in (torch.int32, torch.int64):
        tids = tids.to(torch.int32)
    tids_c = tids.reshape(n, k)
    if not tids_c.is_contiguous():
        tids_c = tids_c.contiguous()
    tprobs_c = tprobs.reshape(n, k)
    if tprobs_c.dtype != torch.float32:
        tprobs_c = tprobs_c.float()
    if not tprobs_c.is_contiguous():
        tprobs_c = tprobs_c.contiguous()
    rw_c = row_w.reshape(n)
    if rw_c.dtype != torch.float32:
        rw_c = rw_c.float()
    if not rw_c.is_contiguous():
        rw_c = rw_c.contiguous()

    tok_ce = torch.empty((n,), dtype=torch.float32, device=h_c.device)
    d_hidden = torch.empty((n, d), dtype=torch.bfloat16, device=h_c.device)

    lib = load_sm120_draft_kernels_lib()
    need_bytes = estimate_lm_head_topk_ce_scratch_bytes(n, d, v)
    ws = workspace or _DEFAULT_WORKSPACE
    stream_ptr = _current_cuda_stream_ptr(h_c.device)
    scratch_ptr, scratch_nbytes = ws.acquire_scratch_fast(
        "lm_head", need_bytes, device=h_c.device, stream_ptr=stream_ptr
    )
    rc = lib.sm120_lm_head_topk_ce_bwd_bf16(
        h_c.data_ptr(),
        w_c.data_ptr(),
        tids_c.data_ptr(),
        tprobs_c.data_ptr(),
        rw_c.data_ptr(),
        tok_ce.data_ptr(),
        d_hidden.data_ptr(),
        scratch_ptr,
        scratch_nbytes,
        int(n),
        int(d),
        int(v),
        int(k),
        float(softcap),
        1 if tids_c.dtype == torch.int64 else 0,
        stream_ptr,
    )
    _check_cuda_rc(rc, "sm120_lm_head_topk_ce_bwd_bf16")
    return tok_ce, d_hidden.view(orig_shape)


# ============================================================================
# Single-Launch Fused SM120 AdamW + On-Device Global Grad-Norm Clip
# (MG_OP_OPT_ADAMW = 119)
# ============================================================================

_ADAMW_BLOCK_ELEMS: int = 4096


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
    """Single-launch SM120 fused decoupled AdamW step (``MG_OP_OPT_ADAMW = 119``).

    Operates on contiguous flat BF16 ``param``/``grad`` with FP32 or BF16 moments
    and optional on-device global grad-norm clipping (zero CPU-GPU sync).
    """
    if not param.is_cuda or param.dtype != torch.bfloat16:
        raise ValueError(f"Expected CUDA bf16 param, got {param.dtype} on {param.device}")
    if not param.is_contiguous() or not grad.is_contiguous():
        raise ValueError("opt_adamw_step requires contiguous param and grad buffers")
    if exp_avg.dtype != exp_avg_sq.dtype or exp_avg.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise ValueError(
            f"exp_avg/exp_avg_sq must both be float32 or bfloat16, got "
            f"{exp_avg.dtype}/{exp_avg_sq.dtype}"
        )
    total_numel = int(param.numel())
    if total_numel <= 0:
        return
    lib = load_sm120_draft_kernels_lib()
    stream_ptr = _current_cuda_stream_ptr(param.device)
    gnsq_ptr = (
        int(grad_norm_sq.data_ptr())
        if (grad_norm_sq is not None and grad_norm_sq.numel() > 0)
        else 0
    )
    eff_max_norm = float(max_grad_norm) if (gnsq_ptr != 0 and max_grad_norm > 0.0) else 0.0
    rc = lib.sm120_fused_adamw_flat_bf16(
        param.data_ptr(),
        grad.data_ptr(),
        exp_avg.data_ptr(),
        exp_avg_sq.data_ptr(),
        gnsq_ptr,
        eff_max_norm,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(weight_decay),
        float(bc1_inv),
        float(bc2_inv),
        1 if exp_avg.dtype == torch.bfloat16 else 0,
        1 if zero_grad_after else 0,
        total_numel,
        stream_ptr,
    )
    _check_cuda_rc(rc, "sm120_fused_adamw_flat_bf16")


class SM120FusedAdamW:
    """Drop-in single-launch SM120 fused decoupled AdamW + on-device grad-norm clip.

    Supports two modes:
      - ``pack_flat_buffers=True`` (default): packs all BF16 parameters into a single
        256B-aligned contiguous flat buffer (plus contiguous flat ``grad``, ``m``, ``v``
        buffers) for peak 128-bit coalesced HBM streaming with zero pointer indirection.
      - ``pack_flat_buffers=False``: keeps original parameter storage untouched and
        dispatches a single-launch multi-tensor pointer-table kernel (precomputed once
        at init, zero per-step host work, zero CPU-GPU sync).

    Also supports ``moments_dtype=torch.float32`` (exact FP32 moments) or
    ``moments_dtype=torch.bfloat16`` (1.5x lower HBM traffic).
    """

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
            raise ValueError(
                f"moments_dtype must be torch.float32 or torch.bfloat16, got {moments_dtype}"
            )
        raw_params: list[torch.Tensor] = []
        for item in params:
            if isinstance(item, dict):
                raw_params.extend(list(item["params"]))
            else:
                raw_params.append(item)

        # Deduplicate tied parameters while preserving order
        seen: set[int] = set()
        unique_params: list[torch.Tensor] = []
        for p in raw_params:
            if not isinstance(p, torch.Tensor):
                continue
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                unique_params.append(p)
        if not unique_params:
            raise ValueError("SM120FusedAdamW got an empty parameter list")

        device = unique_params[0].device
        for p in unique_params:
            if not p.is_cuda or p.device != device:
                raise ValueError(
                    f"All parameters must be on the same CUDA device {device}, "
                    f"got {p.device}"
                )
            if p.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(
                    f"SM120FusedAdamW supports bfloat16/float32 params, got {p.dtype}"
                )

        self.device = device
        self.moments_dtype = moments_dtype
        self.moments_bf16 = moments_dtype == torch.bfloat16
        self.pack_flat_buffers = bool(pack_flat_buffers)
        self.zero_grad_after = bool(zero_grad_after)
        self._step = 0
        self._params = unique_params
        self.param_groups: list[dict[str, Any]] = [
            {
                "params": unique_params,
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            }
        ]
        self._grad_norm_sq = torch.zeros((1,), dtype=torch.float32, device=device)
        self._lib = load_sm120_draft_kernels_lib()

        # Flat buffer state (used when pack_flat_buffers=True and all params are BF16)
        self._has_flat = False
        self._param_flat: torch.Tensor | None = None
        self._grad_flat: torch.Tensor | None = None
        self._m_flat: torch.Tensor | None = None
        self._v_flat: torch.Tensor | None = None
        self._flat_grad_views: list[tuple[torch.Tensor, torch.Tensor, int]] = []

        # Multi-tensor pointer-table state (precomputed once for fallback / non-packed mode)
        self._m_list: list[torch.Tensor] = []
        self._v_list: list[torch.Tensor] = []
        self._param_ptrs_dev: torch.Tensor | None = None
        self._grad_ptrs_dev: torch.Tensor | None = None
        self._m_ptrs_dev: torch.Tensor | None = None
        self._v_ptrs_dev: torch.Tensor | None = None
        self._numel_dev: torch.Tensor | None = None
        self._b2t_dev: torch.Tensor | None = None
        self._boff_dev: torch.Tensor | None = None
        self._is_fp32_dev: torch.Tensor | None = None
        self._num_blocks: int = 0
        self._last_grad_ptrs: tuple[int, ...] = ()

        all_bf16 = all(p.dtype == torch.bfloat16 for p in unique_params)
        if self.pack_flat_buffers and all_bf16:
            self._init_flat_buffers()
        else:
            self._init_multi_buffers()

    def _init_flat_buffers(self) -> None:
        # 256B alignment = 128 BF16 elements (and 64 FP32 elements)
        align_elems = 128
        offsets: list[int] = []
        cur = 0
        for p in self._params:
            offsets.append(cur)
            n = int(p.numel())
            cur += ((n + align_elems - 1) // align_elems) * align_elems
        total_elems = cur

        param_flat = torch.zeros((total_elems,), dtype=torch.bfloat16, device=self.device)
        grad_flat = torch.zeros((total_elems,), dtype=torch.bfloat16, device=self.device)
        m_flat = torch.zeros((total_elems,), dtype=self.moments_dtype, device=self.device)
        v_flat = torch.zeros((total_elems,), dtype=self.moments_dtype, device=self.device)

        views: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        m_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        with torch.no_grad():
            for p, off in zip(self._params, offsets):
                n = int(p.numel())
                p_view = param_flat[off : off + n].view(p.shape)
                p_view.copy_(p.data)
                p.data = p_view
                g_view = grad_flat[off : off + n].view(p.shape)
                p.grad = g_view
                views.append((p, g_view, int(g_view.data_ptr())))
                m_list.append(m_flat[off : off + n].view(p.shape))
                v_list.append(v_flat[off : off + n].view(p.shape))

        self._has_flat = True
        self._param_flat = param_flat
        self._grad_flat = grad_flat
        self._m_flat = m_flat
        self._v_flat = v_flat
        self._flat_grad_views = views
        self._m_list = m_list
        self._v_list = v_list

    def _init_multi_buffers(self) -> None:
        if not self._m_list:
            for p in self._params:
                m_dt = torch.float32 if p.dtype == torch.float32 else self.moments_dtype
                self._m_list.append(torch.zeros_like(p, dtype=m_dt))
                self._v_list.append(torch.zeros_like(p, dtype=m_dt))

        self._build_multi_tables()

    def _build_multi_tables(self) -> None:
        param_ptrs: list[int] = []
        m_ptrs: list[int] = []
        v_ptrs: list[int] = []
        numels: list[int] = []
        is_fp32: list[int] = []
        b2t: list[int] = []
        boff: list[int] = []

        for t_idx, (p, m, v) in enumerate(zip(self._params, self._m_list, self._v_list)):
            n = int(p.numel())
            param_ptrs.append(int(p.data_ptr()))
            m_ptrs.append(int(m.data_ptr()))
            v_ptrs.append(int(v.data_ptr()))
            numels.append(n)
            is_fp32.append(1 if p.dtype == torch.float32 else 0)
            n_blk = (n + _ADAMW_BLOCK_ELEMS - 1) // _ADAMW_BLOCK_ELEMS
            for b in range(n_blk):
                b2t.append(t_idx)
                boff.append(b * _ADAMW_BLOCK_ELEMS)

        self._num_blocks = len(b2t)
        self._param_ptrs_dev = torch.tensor(param_ptrs, dtype=torch.int64, device=self.device)
        self._grad_ptrs_dev = torch.zeros((len(param_ptrs),), dtype=torch.int64, device=self.device)
        self._m_ptrs_dev = torch.tensor(m_ptrs, dtype=torch.int64, device=self.device)
        self._v_ptrs_dev = torch.tensor(v_ptrs, dtype=torch.int64, device=self.device)
        self._numel_dev = torch.tensor(numels, dtype=torch.int64, device=self.device)
        self._b2t_dev = torch.tensor(b2t, dtype=torch.int32, device=self.device)
        self._boff_dev = torch.tensor(boff, dtype=torch.int64, device=self.device)
        self._is_fp32_dev = torch.tensor(is_fp32, dtype=torch.uint8, device=self.device)
        self._last_grad_ptrs = ()

    @property
    def grad_norm_sq(self) -> torch.Tensor:
        """Device FP32 scalar holding ``sum_i ||grad_i||^2`` from the last clipped step."""
        return self._grad_norm_sq

    def zero_grad(self, set_to_none: bool = False) -> None:
        if set_to_none:
            for p in self._params:
                p.grad = None
            return
        if self._has_flat and self._grad_flat is not None:
            self._grad_flat.zero_()
            for p, g_view, expected_ptr in self._flat_grad_views:
                if p.grad is None or int(p.grad.data_ptr()) != expected_ptr:
                    p.grad = g_view
            return
        for p in self._params:
            if p.grad is not None:
                p.grad.zero_()

    def _can_use_flat_fastpath(self) -> bool:
        if not self._has_flat:
            return False
        for p, _g_view, expected_ptr in self._flat_grad_views:
            g = p.grad
            if g is None or int(g.data_ptr()) != expected_ptr:
                return False
        return True

    def step(self, *, max_grad_norm: float | None = 1.0) -> None:
        """Execute 1 fused AdamW (+ optional global grad-norm clip) step with zero host sync."""
        self._step += 1
        grp = self.param_groups[0]
        lr = float(grp["lr"])
        beta1, beta2 = float(grp["betas"][0]), float(grp["betas"][1])
        eps = float(grp["eps"])
        weight_decay = float(grp["weight_decay"])
        bc1_inv = 1.0 / (1.0 - (beta1**self._step))
        bc2_inv = 1.0 / (1.0 - (beta2**self._step))
        do_clip = max_grad_norm is not None and float(max_grad_norm) > 0.0
        eff_max_norm = float(max_grad_norm) if do_clip else 0.0
        stream_ptr = _current_cuda_stream_ptr(self.device)

        if self._can_use_flat_fastpath():
            assert self._param_flat is not None
            assert self._grad_flat is not None
            assert self._m_flat is not None
            assert self._v_flat is not None
            total_numel = int(self._param_flat.numel())
            if do_clip:
                rc_n = self._lib.sm120_grad_norm_sq_flat_bf16(
                    self._grad_flat.data_ptr(),
                    self._grad_norm_sq.data_ptr(),
                    total_numel,
                    stream_ptr,
                )
                _check_cuda_rc(rc_n, "sm120_grad_norm_sq_flat_bf16")
            rc = self._lib.sm120_fused_adamw_flat_bf16(
                self._param_flat.data_ptr(),
                self._grad_flat.data_ptr(),
                self._m_flat.data_ptr(),
                self._v_flat.data_ptr(),
                self._grad_norm_sq.data_ptr() if do_clip else 0,
                eff_max_norm,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                bc1_inv,
                bc2_inv,
                1 if self.moments_bf16 else 0,
                1 if self.zero_grad_after else 0,
                total_numel,
                stream_ptr,
            )
            _check_cuda_rc(rc, "sm120_fused_adamw_flat_bf16")
            return

        # Multi-tensor pointer-table path (zero per-step rebuild!)
        if self._param_ptrs_dev is None:
            self._build_multi_tables()
        assert self._param_ptrs_dev is not None
        assert self._grad_ptrs_dev is not None
        assert self._m_ptrs_dev is not None
        assert self._v_ptrs_dev is not None
        assert self._numel_dev is not None
        assert self._b2t_dev is not None
        assert self._boff_dev is not None
        assert self._is_fp32_dev is not None

        grad_ptrs_list: list[int] = []
        keep_alive: list[torch.Tensor] = []
        any_grad = False
        for p in self._params:
            g = p.grad
            if g is None:
                grad_ptrs_list.append(0)
            else:
                any_grad = True
                if g.dtype != p.dtype or not g.is_contiguous():
                    g = g.to(p.dtype).contiguous()
                    keep_alive.append(g)
                grad_ptrs_list.append(int(g.data_ptr()))
        if not any_grad:
            return

        grad_ptrs_tup = tuple(grad_ptrs_list)
        if grad_ptrs_tup != self._last_grad_ptrs:
            self._grad_ptrs_dev.copy_(
                torch.tensor(grad_ptrs_list, dtype=torch.int64), non_blocking=True
            )
            self._last_grad_ptrs = grad_ptrs_tup

        num_tensors = len(self._params)
        if do_clip:
            rc_n = self._lib.sm120_grad_norm_sq_multi_bf16(
                self._grad_ptrs_dev.data_ptr(),
                self._numel_dev.data_ptr(),
                self._b2t_dev.data_ptr(),
                self._boff_dev.data_ptr(),
                self._is_fp32_dev.data_ptr(),
                self._grad_norm_sq.data_ptr(),
                num_tensors,
                self._num_blocks,
                stream_ptr,
            )
            _check_cuda_rc(rc_n, "sm120_grad_norm_sq_multi_bf16")

        rc = self._lib.sm120_fused_adamw_multi_bf16(
            self._param_ptrs_dev.data_ptr(),
            self._grad_ptrs_dev.data_ptr(),
            self._m_ptrs_dev.data_ptr(),
            self._v_ptrs_dev.data_ptr(),
            self._numel_dev.data_ptr(),
            self._b2t_dev.data_ptr(),
            self._boff_dev.data_ptr(),
            self._is_fp32_dev.data_ptr(),
            self._grad_norm_sq.data_ptr() if do_clip else 0,
            eff_max_norm,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bc1_inv,
            bc2_inv,
            1 if self.moments_bf16 else 0,
            1 if self.zero_grad_after else 0,
            num_tensors,
            self._num_blocks,
            stream_ptr,
        )
        _check_cuda_rc(rc, "sm120_fused_adamw_multi_bf16")
        _ = keep_alive


# ============================================================================
# Compiled SM120 502-TF FP16-MMA Newton-Schulz / Polar Express Muon
# (MG_OP_OPT_MUON_NS = 120)
# ============================================================================

# Optimal Polar Express minimax quintic schedules (Amsel et al. 2025)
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
MUON_QUINTIC_COEFFS_5: tuple[tuple[float, float, float], ...] = (
    (3.4445, -4.7750, 2.0315),
) * 5


def _resolve_ns_coeffs_ctypes(
    steps: int,
    coeffs: Any = None,
    mode: str = "polar_express",
) -> tuple[Any, int]:
    """Resolve per-step ``(a_k, b_k, c_k)`` to a host ctypes float array & pointer."""
    if steps <= 0 or steps > 16:
        raise ValueError(f"steps must be in [1, 16], got {steps}")
    if coeffs is not None:
        flat: list[float] = []
        for triple in coeffs:
            a, b, c = triple
            flat.extend((float(a), float(b), float(c)))
        if len(flat) != 3 * steps:
            raise ValueError(
                f"Expected {steps} (a, b, c) triples, got {len(flat) // 3}"
            )
        arr = (ctypes.c_float * len(flat))(*flat)
        return arr, ctypes.addressof(arr)
    mode_l = str(mode).strip().lower()
    if mode_l in ("polar_express", "pe", "default"):
        if steps in (3, 5):
            # Use built-in C++ Polar Express constants directly (zero host array overhead)
            return None, 0
        seq = ((3.4445, -4.7750, 2.0315),) * steps
    elif mode_l in ("muon", "muon_quintic", "quintic"):
        seq = ((3.4445, -4.7750, 2.0315),) * steps
    else:
        raise ValueError(
            f"Unsupported Newton-Schulz mode={mode!r}; expected 'polar_express' or 'muon_quintic'"
        )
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
    workspace: SM120DraftWorkspaceManager | None = None,
) -> torch.Tensor:
    """Compiled SM120 502-TF FP16-MMA Newton-Schulz / Polar Express orthogonalization.

    Computes the approximate polar factor ``U @ V^T`` of a 2D BF16 CUDA matrix ``g``
    using compiled symmetric upper-triangle SYRK + fused Gram polynomial + wide-tile
    FP16-MMA Update-X kernels with zero Triton and zero per-call scratch allocations.
    """
    if g.ndim != 2:
        raise ValueError(f"sm120_polar_express_bf16 expects 2D tensor, got {tuple(g.shape)}")
    if not g.is_cuda:
        raise ValueError(f"Expected CUDA tensor, got device={g.device}")
    g_bf16 = g if (g.dtype == torch.bfloat16 and g.is_contiguous()) else g.to(torch.bfloat16).contiguous()
    rows, cols = int(g_bf16.shape[0]), int(g_bf16.shape[1])
    out = torch.empty_like(g_bf16)
    if rows <= 0 or cols <= 0:
        return out

    ws = workspace or _DEFAULT_WORKSPACE
    lib = load_sm120_draft_kernels_lib()
    stream_ptr = _current_cuda_stream_ptr(g_bf16.device)
    need_bytes = int(lib.sm120_muon_ns_scratch_bytes(rows, cols))
    scratch_ptr, scratch_bytes = ws.acquire_scratch_fast(
        "muon_ns", need_bytes, device=g_bf16.device, stream_ptr=stream_ptr
    )
    coeffs_arr, coeffs_ptr = _resolve_ns_coeffs_ctypes(int(steps), coeffs=coeffs, mode=mode)
    rc = lib.sm120_polar_express_bf16(
        g_bf16.data_ptr(),
        out.data_ptr(),
        scratch_ptr,
        scratch_bytes,
        rows,
        cols,
        int(steps),
        coeffs_ptr,
        float(eps),
        stream_ptr,
    )
    _ = coeffs_arr
    _check_cuda_rc(rc, "sm120_polar_express_bf16")
    return out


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
    workspace: SM120DraftWorkspaceManager | None = None,
) -> None:
    """Canonical SM120 ``MG_OP_OPT_MUON_NS (120)`` 2D Muon / Polar Express step.

    Performs fused Nesterov momentum update, Frobenius normalization, K-step
    502-TF FP16-MMA orthogonalization, and decoupled weight decay + aspect-ratio
    RMS-scaled parameter update in-place with zero host synchronization.
    """
    if param.ndim != 2 or grad.ndim != 2 or momentum_buf.ndim != 2:
        raise ValueError(
            f"opt_muon_ns_step expects 2D tensors, got {tuple(param.shape)}, "
            f"{tuple(grad.shape)}, {tuple(momentum_buf.shape)}"
        )
    if not param.is_cuda or param.dtype != torch.bfloat16:
        raise ValueError(f"Expected CUDA bf16 param, got {param.dtype} on {param.device}")
    if not (param.is_contiguous() and grad.is_contiguous() and momentum_buf.is_contiguous()):
        raise ValueError("opt_muon_ns_step requires contiguous param, grad, and momentum_buf")
    if grad.dtype != torch.bfloat16 or momentum_buf.dtype != torch.bfloat16:
        raise ValueError("opt_muon_ns_step requires bfloat16 grad and momentum_buf")
    rows, cols = int(param.shape[0]), int(param.shape[1])
    if rows <= 0 or cols <= 0:
        return

    ws = workspace or _DEFAULT_WORKSPACE
    lib = load_sm120_draft_kernels_lib()
    stream_ptr = _current_cuda_stream_ptr(param.device)
    need_bytes = int(lib.sm120_muon_ns_scratch_bytes(rows, cols))
    scratch_ptr, scratch_bytes = ws.acquire_scratch_fast(
        "muon_ns", need_bytes, device=param.device, stream_ptr=stream_ptr
    )
    gnsq_ptr = (
        int(grad_norm_sq.data_ptr())
        if (grad_norm_sq is not None and grad_norm_sq.numel() > 0)
        else 0
    )
    eff_max_norm = float(max_grad_norm) if (gnsq_ptr != 0 and max_grad_norm > 0.0) else 0.0
    coeffs_arr, coeffs_ptr = _resolve_ns_coeffs_ctypes(int(steps), coeffs=coeffs, mode=mode)
    rc = lib.sm120_fused_muon_ns_step_bf16(
        param.data_ptr(),
        grad.data_ptr(),
        momentum_buf.data_ptr(),
        gnsq_ptr,
        scratch_ptr,
        scratch_bytes,
        rows,
        cols,
        int(steps),
        coeffs_ptr,
        float(lr),
        float(momentum),
        float(weight_decay),
        float(rms_scale),
        eff_max_norm,
        float(eps),
        1 if nesterov else 0,
        1 if zero_grad_after else 0,
        stream_ptr,
    )
    _ = coeffs_arr
    _check_cuda_rc(rc, "sm120_fused_muon_ns_step_bf16")


class SM120FusedMuonNS:
    """Drop-in hybrid SM120 Muon (Polar Express FP16-MMA) + Fused AdamW optimizer.

    Partitions trainable parameters automatically:
      - 2D BF16 weight matrices (``ndim == 2 and min(shape) >= min_2d_dim``):
        updated via compiled ``MG_OP_OPT_MUON_NS (120)`` 502-TF FP16-MMA kernels
        (3-step Polar Express default, or 5-step Polar Express / Muon quintic),
        sharing ONE static ``ScopedWorkspacePlan`` scratch buffer across all matrices
        with zero per-step allocations and full CUDA-graph safety.
      - 1D / norm / small / FP32 parameters:
        updated via single-launch ``SM120FusedAdamW`` (``MG_OP_OPT_ADAMW = 119``).
    """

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
        workspace: SM120DraftWorkspaceManager | None = None,
    ) -> None:
        raw_params: list[torch.Tensor] = []
        for item in params:
            if isinstance(item, dict):
                raw_params.extend(list(item["params"]))
            else:
                raw_params.append(item)

        seen: set[int] = set()
        unique_params: list[torch.Tensor] = []
        for p in raw_params:
            if not isinstance(p, torch.Tensor) or not p.requires_grad:
                continue
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                unique_params.append(p)
        if not unique_params:
            raise ValueError("SM120FusedMuonNS got an empty parameter list")

        device = unique_params[0].device
        for p in unique_params:
            if not p.is_cuda or p.device != device:
                raise ValueError(
                    f"All parameters must be on the same CUDA device {device}, got {p.device}"
                )

        self.device = device
        self.lr = float(lr)
        self.adamw_lr = float(adamw_lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.steps = int(steps)
        self.mode = str(mode)
        self.nesterov = bool(nesterov)
        self.rms_scale = float(rms_scale)
        self.eps = float(eps)
        self.zero_grad_after = bool(zero_grad_after)
        self._step = 0
        self._lib = load_sm120_draft_kernels_lib()
        self._workspace = workspace or SM120DraftWorkspaceManager("sm120_muon_ns")
        self._coeffs_arr, self._coeffs_ptr = _resolve_ns_coeffs_ctypes(
            self.steps, coeffs=coeffs, mode=self.mode
        )

        self.muon_params: list[torch.Tensor] = []
        self.adamw_params: list[torch.Tensor] = []
        for p in unique_params:
            if (
                p.ndim == 2
                and min(int(p.shape[0]), int(p.shape[1])) >= int(min_2d_dim)
                and p.dtype == torch.bfloat16
            ):
                if not p.is_contiguous():
                    p.data = p.data.contiguous()
                self.muon_params.append(p)
            else:
                self.adamw_params.append(p)

        self._muon_bufs: list[torch.Tensor] = [
            torch.zeros_like(p, dtype=torch.bfloat16) for p in self.muon_params
        ]
        self._muon_max_scratch_bytes = 0
        for p in self.muon_params:
            sb = int(
                self._lib.sm120_muon_ns_scratch_bytes(int(p.shape[0]), int(p.shape[1]))
            )
            if sb > self._muon_max_scratch_bytes:
                self._muon_max_scratch_bytes = sb

        # Pre-allocate ONE reusable static scratch buffer for all 2D matrices (CUDA-graph-safe!)
        if self._muon_max_scratch_bytes > 0:
            self._workspace.acquire_scratch(
                "muon_ns", self._muon_max_scratch_bytes, device=self.device
            )

        self._adamw: SM120FusedAdamW | None = (
            SM120FusedAdamW(
                self.adamw_params,
                lr=self.adamw_lr,
                betas=adamw_betas,
                eps=adamw_eps,
                weight_decay=adamw_weight_decay,
                moments_dtype=adamw_moments_dtype,
                pack_flat_buffers=True,
                zero_grad_after=self.zero_grad_after,
            )
            if self.adamw_params
            else None
        )

        self.param_groups: list[dict[str, Any]] = [
            {
                "name": "muon_2d",
                "params": self.muon_params,
                "lr": self.lr,
                "momentum": self.momentum,
                "weight_decay": self.weight_decay,
                "steps": self.steps,
            },
            {
                "name": "adamw_aux",
                "params": self.adamw_params,
                "lr": self.adamw_lr,
                "betas": (float(adamw_betas[0]), float(adamw_betas[1])),
                "eps": float(adamw_eps),
                "weight_decay": float(adamw_weight_decay),
            },
        ]

    @property
    def muon_scratch_bytes(self) -> int:
        return self._muon_max_scratch_bytes

    def preallocate_workspace(self) -> ScopedWorkspacePlan | None:
        if self._muon_max_scratch_bytes <= 0:
            return None
        _, plan = self._workspace.acquire_scratch(
            "muon_ns", self._muon_max_scratch_bytes, device=self.device
        )
        return plan

    def zero_grad(self, set_to_none: bool = False) -> None:
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        if self._adamw is not None:
            self._adamw.zero_grad(set_to_none=set_to_none)

    def step(
        self,
        *,
        lr_scale: float = 1.0,
        max_grad_norm: float | None = 1.0,
    ) -> None:
        """Execute one compiled SM120 Muon-NS (2D) + Fused AdamW (1D/aux) step."""
        self._step += 1
        eff_muon_lr = float(self.param_groups[0]["lr"]) * float(lr_scale)
        eff_momentum = float(self.param_groups[0]["momentum"])
        eff_wd = float(self.param_groups[0]["weight_decay"])
        stream_ptr = _current_cuda_stream_ptr(self.device)

        if self.muon_params and self._muon_max_scratch_bytes > 0:
            scratch_ptr, scratch_bytes = self._workspace.acquire_scratch_fast(
                "muon_ns",
                self._muon_max_scratch_bytes,
                device=self.device,
                stream_ptr=stream_ptr,
            )
            lib_fn = self._lib.sm120_fused_muon_ns_step_bf16
            nesterov_i = 1 if self.nesterov else 0
            zero_g_i = 1 if self.zero_grad_after else 0
            steps_i = self.steps
            coeffs_ptr = self._coeffs_ptr
            rms_f = self.rms_scale
            eps_f = self.eps

            keep_alive: list[torch.Tensor] = []
            for p, buf in zip(self.muon_params, self._muon_bufs):
                g = p.grad
                if g is None:
                    continue
                if g.dtype != torch.bfloat16 or not g.is_contiguous():
                    g = g.to(torch.bfloat16).contiguous()
                    keep_alive.append(g)
                rc = lib_fn(
                    p.data_ptr(),
                    g.data_ptr(),
                    buf.data_ptr(),
                    0,
                    scratch_ptr,
                    scratch_bytes,
                    int(p.shape[0]),
                    int(p.shape[1]),
                    steps_i,
                    coeffs_ptr,
                    eff_muon_lr,
                    eff_momentum,
                    eff_wd,
                    rms_f,
                    0.0,
                    eps_f,
                    nesterov_i,
                    zero_g_i,
                    stream_ptr,
                )
                _check_cuda_rc(rc, "sm120_fused_muon_ns_step_bf16")
            _ = keep_alive

        if self._adamw is not None:
            self._adamw.param_groups[0]["lr"] = (
                float(self.param_groups[1]["lr"]) * float(lr_scale)
            )
            self._adamw.param_groups[0]["weight_decay"] = float(
                self.param_groups[1]["weight_decay"]
            )
            self._adamw.step(max_grad_norm=max_grad_norm)

    def release_workspace(self) -> None:
        self._workspace.release_all()


# ============================================================================
# Autograd Functions
# ============================================================================


class DraftGatherGQAAutograd(torch.autograd.Function):
    """Exact reverse-mode autograd for canonical ``[nb*blk, H_q, D]`` SM120 gather-GQA."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k_draft: torch.Tensor,
        v_draft: torch.Tensor,
        far_bias: torch.Tensor | None,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        ctx_idx: torch.Tensor,
        ctx_valid: torch.Tensor,
        k_base: int,
        scale: float,
        mask_mode: int,
        sub_block_size: int,
    ) -> torch.Tensor:
        out, lse = draft_gather_gqa_fwd(
            q,
            k_pool,
            v_pool,
            k_draft,
            v_draft,
            ctx_idx,
            ctx_valid,
            far_bias=far_bias,
            k_base=k_base,
            scale=scale,
            mask_mode=mask_mode,
            sub_block_size=sub_block_size,
        )
        ctx.k_base = int(k_base)
        ctx.scale = float(scale)
        ctx.mask_mode = int(mask_mode)
        ctx.sub_block_size = int(sub_block_size)
        ctx.has_far_bias = far_bias is not None and far_bias.numel() > 0
        fb_save = (
            far_bias.float().contiguous()
            if ctx.has_far_bias and far_bias is not None
            else torch.empty((0,), dtype=torch.float32, device=q.device)
        )
        ctx.save_for_backward(
            q, out, lse, k_pool, v_pool, k_draft, v_draft, ctx_idx, ctx_valid, fb_save
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        (
            q,
            out,
            lse,
            k_pool,
            v_pool,
            k_draft,
            v_draft,
            ctx_idx,
            ctx_valid,
            fb_save,
        ) = ctx.saved_tensors
        need_ctx = bool(ctx.needs_input_grad[4] or ctx.needs_input_grad[5])
        dq, dkd, dvd, dfb, dck, dcv = draft_gather_gqa_bwd(
            q,
            out,
            grad_out,
            lse,
            k_pool,
            v_pool,
            k_draft,
            v_draft,
            ctx_idx,
            ctx_valid,
            far_bias=fb_save if ctx.has_far_bias else None,
            k_base=ctx.k_base,
            scale=ctx.scale,
            mask_mode=ctx.mask_mode,
            sub_block_size=ctx.sub_block_size,
            need_ctx_grad=need_ctx,
        )
        return (
            dq,
            dkd,
            dvd,
            dfb if ctx.has_far_bias else None,
            dck.to(k_pool.dtype) if (dck is not None and ctx.needs_input_grad[4]) else None,
            dcv.to(v_pool.dtype) if (dcv is not None and ctx.needs_input_grad[5]) else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def draft_gather_gqa(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None = None,
    *,
    k_base: int = 0,
    scale: float | None = None,
    mask_mode: int | str = DRAFT_MASK_PARALLEL,
    sub_block_size: int = 1,
) -> torch.Tensor:
    """Autograd-enabled canonical SM120 gather-GQA."""
    d = int(q.shape[-1])
    eff_scale = (d**-0.5) if scale is None else float(scale)
    mm = parse_draft_mask_mode(mask_mode)
    return DraftGatherGQAAutograd.apply(
        q,
        k_draft,
        v_draft,
        far_bias,
        k_pool,
        v_pool,
        ctx_idx,
        ctx_valid,
        int(k_base),
        eff_scale,
        mm,
        int(sub_block_size),
    )


class LMHeadTopKCEAutograd(torch.autograd.Function):
    """Zero-logits-HBM autograd wrapper for ``lm_head_topk_ce_bwd``."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        tids: torch.Tensor,
        tprobs: torch.Tensor,
        row_w: torch.Tensor,
        softcap: float,
    ) -> torch.Tensor:
        tok_ce, d_hidden = lm_head_topk_ce_bwd(
            hidden, weight, tids, tprobs, row_w, softcap=float(softcap)
        )
        ctx.save_for_backward(d_hidden)
        return tok_ce.sum()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        (d_hidden,) = ctx.saved_tensors
        return (
            d_hidden * grad_output.to(d_hidden.dtype),
            None,
            None,
            None,
            None,
            None,
        )


def lm_head_topk_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    tids: torch.Tensor,
    tprobs: torch.Tensor,
    row_w: torch.Tensor,
    *,
    softcap: float = 30.0,
) -> torch.Tensor:
    """Differentiable scalar top-K softcap distillation CE with zero ``[N, V]`` HBM."""
    return LMHeadTopKCEAutograd.apply(
        hidden, weight, tids, tprobs, row_w, float(softcap)
    )


# ============================================================================
# Custom Op Registrations: torch.ops.vllm_sasser.* + guarded torch.ops.mesh.*
# Signatures match canonical mesh::* schemas in fx_metal.py 1-to-1!
# ============================================================================


@torch.library.custom_op("vllm_sasser::draft_gather_gqa_fwd", mutates_args=())
def _vllm_sasser_draft_gather_gqa_fwd(
    q: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None,
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ = block_size
    return draft_gather_gqa_fwd(
        q,
        ctx_k,
        ctx_v,
        k_draft,
        v_draft,
        ctx_idx,
        ctx_valid,
        far_bias=far_bias,
        k_base=0,
        scale=scale,
        mask_mode=mask_mode,
        sub_block_size=sub_block_size,
    )


@_vllm_sasser_draft_gather_gqa_fwd.register_fake
def _(
    q: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None,
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(q),
        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device),
    )


@torch.library.custom_op("vllm_sasser::draft_gather_gqa_bwd", mutates_args=())
def _vllm_sasser_draft_gather_gqa_bwd(
    d_out: torch.Tensor,
    q: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None,
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = block_size
    dq, dkd, dvd, dfb, _dck, _dcv = draft_gather_gqa_bwd(
        q,
        out,
        d_out,
        lse,
        ctx_k,
        ctx_v,
        k_draft,
        v_draft,
        ctx_idx,
        ctx_valid,
        far_bias=far_bias,
        k_base=0,
        scale=scale,
        mask_mode=mask_mode,
        sub_block_size=sub_block_size,
        need_ctx_grad=False,
    )
    if dfb is None:
        dfb = torch.empty((1,), dtype=q.dtype, device=q.device)
    return dq, dkd, dvd, dfb


@_vllm_sasser_draft_gather_gqa_bwd.register_fake
def _(
    d_out: torch.Tensor,
    q: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None,
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d_fb = (
        torch.empty_like(far_bias)
        if far_bias is not None
        else torch.empty((1,), dtype=q.dtype, device=q.device)
    )
    return (
        torch.empty_like(q),
        torch.empty_like(k_draft),
        torch.empty_like(v_draft),
        d_fb,
    )


@torch.library.custom_op("vllm_sasser::draft_gather_gqa_bwd_ctx", mutates_args=())
def _vllm_sasser_draft_gather_gqa_bwd_ctx(
    d_out: torch.Tensor,
    q: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None,
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ = block_size
    n_tok = int(q.shape[0])
    h_kv = int(ctx_k.shape[1])
    d = int(q.shape[2])
    # Dummy zero draft KV only for bwd_ctx kernel signature (draft grads ignored)
    dummy_kv = torch.zeros((n_tok, h_kv, d), dtype=q.dtype, device=q.device)
    _dq, _dkd, _dvd, _dfb, dck, dcv = draft_gather_gqa_bwd(
        q,
        out,
        d_out,
        lse,
        ctx_k,
        ctx_v,
        dummy_kv,
        dummy_kv,
        ctx_idx,
        ctx_valid,
        far_bias=far_bias,
        k_base=0,
        scale=scale,
        mask_mode=mask_mode,
        sub_block_size=sub_block_size,
        need_ctx_grad=True,
    )
    assert dck is not None and dcv is not None
    return dck.to(ctx_k.dtype), dcv.to(ctx_v.dtype)


@_vllm_sasser_draft_gather_gqa_bwd_ctx.register_fake
def _(
    d_out: torch.Tensor,
    q: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    ctx_k: torch.Tensor,
    ctx_v: torch.Tensor,
    ctx_idx: torch.Tensor,
    ctx_valid: torch.Tensor,
    far_bias: torch.Tensor | None,
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.empty_like(ctx_k), torch.empty_like(ctx_v))


@torch.library.custom_op("vllm_sasser::lm_head_topk_ce_bwd", mutates_args=())
def _vllm_sasser_lm_head_topk_ce_bwd(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    row_weights: torch.Tensor,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return lm_head_topk_ce_bwd(
        hidden, weight, topk_ids, topk_probs, row_weights, softcap=float(softcap)
    )


@_vllm_sasser_lm_head_topk_ce_bwd.register_fake
def _(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    row_weights: torch.Tensor,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = hidden.numel() // hidden.shape[-1]
    return (
        torch.empty((n,), dtype=torch.float32, device=hidden.device),
        torch.empty_like(hidden),
    )


@torch.library.custom_op(
    "vllm_sasser::opt_adamw_step",
    mutates_args=("param", "exp_avg", "exp_avg_sq"),
)
def _vllm_sasser_opt_adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    grad_norm_sq: torch.Tensor | None,
    max_grad_norm: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    bc1_inv: float,
    bc2_inv: float,
) -> None:
    opt_adamw_step(
        param,
        grad,
        exp_avg,
        exp_avg_sq,
        grad_norm_sq,
        max_grad_norm=float(max_grad_norm),
        lr=float(lr),
        beta1=float(beta1),
        beta2=float(beta2),
        eps=float(eps),
        weight_decay=float(weight_decay),
        bc1_inv=float(bc1_inv),
        bc2_inv=float(bc2_inv),
    )


@_vllm_sasser_opt_adamw_step.register_fake
def _(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    grad_norm_sq: torch.Tensor | None,
    max_grad_norm: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    bc1_inv: float,
    bc2_inv: float,
) -> None:
    return None


@torch.library.custom_op(
    "vllm_sasser::opt_muon_ns_step",
    mutates_args=("param", "momentum_buf"),
)
def _vllm_sasser_opt_muon_ns_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    momentum_buf: torch.Tensor,
    grad_norm_sq: torch.Tensor | None,
    lr: float,
    momentum: float,
    weight_decay: float,
    steps: int,
    rms_scale: float,
    max_grad_norm: float,
    eps: float,
    nesterov: bool,
    use_polar_express: bool,
) -> None:
    opt_muon_ns_step(
        param,
        grad,
        momentum_buf,
        grad_norm_sq,
        lr=float(lr),
        momentum=float(momentum),
        weight_decay=float(weight_decay),
        steps=int(steps),
        rms_scale=float(rms_scale),
        max_grad_norm=float(max_grad_norm),
        eps=float(eps),
        nesterov=bool(nesterov),
        mode="polar_express" if use_polar_express else "muon_quintic",
    )


@_vllm_sasser_opt_muon_ns_step.register_fake
def _(
    param: torch.Tensor,
    grad: torch.Tensor,
    momentum_buf: torch.Tensor,
    grad_norm_sq: torch.Tensor | None,
    lr: float,
    momentum: float,
    weight_decay: float,
    steps: int,
    rms_scale: float,
    max_grad_norm: float,
    eps: float,
    nesterov: bool,
    use_polar_express: bool,
) -> None:
    return None


def _register_mesh_draft_ops_if_absent() -> None:
    """Register ``torch.ops.mesh.*`` draft ops iff not already registered by ``fx_metal``."""
    has_mesh = hasattr(torch.ops, "mesh")
    if not (has_mesh and hasattr(torch.ops.mesh, "draft_gather_gqa_fwd")):

        @torch.library.custom_op("mesh::draft_gather_gqa_fwd", mutates_args=())
        def _mesh_draft_gather_gqa_fwd(
            q: torch.Tensor,
            ctx_k: torch.Tensor,
            ctx_v: torch.Tensor,
            k_draft: torch.Tensor,
            v_draft: torch.Tensor,
            ctx_idx: torch.Tensor,
            ctx_valid: torch.Tensor,
            far_bias: torch.Tensor | None,
            scale: float,
            block_size: int,
            mask_mode: int,
            sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _vllm_sasser_draft_gather_gqa_fwd(
                q,
                ctx_k,
                ctx_v,
                k_draft,
                v_draft,
                ctx_idx,
                ctx_valid,
                far_bias,
                scale,
                block_size,
                mask_mode,
                sub_block_size,
            )

        @_mesh_draft_gather_gqa_fwd.register_fake
        def _(
            q: torch.Tensor,
            ctx_k: torch.Tensor,
            ctx_v: torch.Tensor,
            k_draft: torch.Tensor,
            v_draft: torch.Tensor,
            ctx_idx: torch.Tensor,
            ctx_valid: torch.Tensor,
            far_bias: torch.Tensor | None,
            scale: float,
            block_size: int,
            mask_mode: int,
            sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty_like(q),
                torch.empty(
                    (q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device
                ),
            )

    if not (has_mesh and hasattr(torch.ops.mesh, "draft_gather_gqa_bwd")):

        @torch.library.custom_op("mesh::draft_gather_gqa_bwd", mutates_args=())
        def _mesh_draft_gather_gqa_bwd(
            d_out: torch.Tensor,
            q: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            ctx_k: torch.Tensor,
            ctx_v: torch.Tensor,
            k_draft: torch.Tensor,
            v_draft: torch.Tensor,
            ctx_idx: torch.Tensor,
            ctx_valid: torch.Tensor,
            far_bias: torch.Tensor | None,
            scale: float,
            block_size: int,
            mask_mode: int,
            sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _vllm_sasser_draft_gather_gqa_bwd(
                d_out,
                q,
                out,
                lse,
                ctx_k,
                ctx_v,
                k_draft,
                v_draft,
                ctx_idx,
                ctx_valid,
                far_bias,
                scale,
                block_size,
                mask_mode,
                sub_block_size,
            )

        @_mesh_draft_gather_gqa_bwd.register_fake
        def _(
            d_out: torch.Tensor,
            q: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            ctx_k: torch.Tensor,
            ctx_v: torch.Tensor,
            k_draft: torch.Tensor,
            v_draft: torch.Tensor,
            ctx_idx: torch.Tensor,
            ctx_valid: torch.Tensor,
            far_bias: torch.Tensor | None,
            scale: float,
            block_size: int,
            mask_mode: int,
            sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            d_fb = (
                torch.empty_like(far_bias)
                if far_bias is not None
                else torch.empty((1,), dtype=q.dtype, device=q.device)
            )
            return (
                torch.empty_like(q),
                torch.empty_like(k_draft),
                torch.empty_like(v_draft),
                d_fb,
            )

    if not (has_mesh and hasattr(torch.ops.mesh, "draft_gather_gqa_bwd_ctx")):

        @torch.library.custom_op("mesh::draft_gather_gqa_bwd_ctx", mutates_args=())
        def _mesh_draft_gather_gqa_bwd_ctx(
            d_out: torch.Tensor,
            q: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            ctx_k: torch.Tensor,
            ctx_v: torch.Tensor,
            ctx_idx: torch.Tensor,
            ctx_valid: torch.Tensor,
            far_bias: torch.Tensor | None,
            scale: float,
            block_size: int,
            mask_mode: int,
            sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _vllm_sasser_draft_gather_gqa_bwd_ctx(
                d_out,
                q,
                out,
                lse,
                ctx_k,
                ctx_v,
                ctx_idx,
                ctx_valid,
                far_bias,
                scale,
                block_size,
                mask_mode,
                sub_block_size,
            )

        @_mesh_draft_gather_gqa_bwd_ctx.register_fake
        def _(
            d_out: torch.Tensor,
            q: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            ctx_k: torch.Tensor,
            ctx_v: torch.Tensor,
            ctx_idx: torch.Tensor,
            ctx_valid: torch.Tensor,
            far_bias: torch.Tensor | None,
            scale: float,
            block_size: int,
            mask_mode: int,
            sub_block_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (torch.empty_like(ctx_k), torch.empty_like(ctx_v))

    if not (has_mesh and hasattr(torch.ops.mesh, "lm_head_topk_ce_bwd")):

        @torch.library.custom_op("mesh::lm_head_topk_ce_bwd", mutates_args=())
        def _mesh_lm_head_topk_ce_bwd(
            hidden: torch.Tensor,
            weight: torch.Tensor,
            topk_ids: torch.Tensor,
            topk_probs: torch.Tensor,
            row_weights: torch.Tensor,
            softcap: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return lm_head_topk_ce_bwd(
                hidden,
                weight,
                topk_ids,
                topk_probs,
                row_weights,
                softcap=float(softcap),
            )

        @_mesh_lm_head_topk_ce_bwd.register_fake
        def _(
            hidden: torch.Tensor,
            weight: torch.Tensor,
            topk_ids: torch.Tensor,
            topk_probs: torch.Tensor,
            row_weights: torch.Tensor,
            softcap: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            n = hidden.numel() // hidden.shape[-1]
            return (
                torch.empty((n,), dtype=torch.float32, device=hidden.device),
                torch.empty_like(hidden),
            )

    if not (has_mesh and hasattr(torch.ops.mesh, "opt_adamw_step")):

        @torch.library.custom_op(
            "mesh::opt_adamw_step",
            mutates_args=("param", "exp_avg", "exp_avg_sq"),
        )
        def _mesh_opt_adamw_step(
            param: torch.Tensor,
            grad: torch.Tensor,
            exp_avg: torch.Tensor,
            exp_avg_sq: torch.Tensor,
            grad_norm_sq: torch.Tensor | None,
            max_grad_norm: float,
            lr: float,
            beta1: float,
            beta2: float,
            eps: float,
            weight_decay: float,
            bc1_inv: float,
            bc2_inv: float,
        ) -> None:
            _vllm_sasser_opt_adamw_step(
                param,
                grad,
                exp_avg,
                exp_avg_sq,
                grad_norm_sq,
                max_grad_norm,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                bc1_inv,
                bc2_inv,
            )

        @_mesh_opt_adamw_step.register_fake
        def _(
            param: torch.Tensor,
            grad: torch.Tensor,
            exp_avg: torch.Tensor,
            exp_avg_sq: torch.Tensor,
            grad_norm_sq: torch.Tensor | None,
            max_grad_norm: float,
            lr: float,
            beta1: float,
            beta2: float,
            eps: float,
            weight_decay: float,
            bc1_inv: float,
            bc2_inv: float,
        ) -> None:
            return None

    if not (has_mesh and hasattr(torch.ops.mesh, "opt_muon_ns_step")):

        @torch.library.custom_op(
            "mesh::opt_muon_ns_step",
            mutates_args=("param", "momentum_buf"),
        )
        def _mesh_opt_muon_ns_step(
            param: torch.Tensor,
            grad: torch.Tensor,
            momentum_buf: torch.Tensor,
            grad_norm_sq: torch.Tensor | None,
            lr: float,
            momentum: float,
            weight_decay: float,
            steps: int,
            rms_scale: float,
            max_grad_norm: float,
            eps: float,
            nesterov: bool,
            use_polar_express: bool,
        ) -> None:
            _vllm_sasser_opt_muon_ns_step(
                param,
                grad,
                momentum_buf,
                grad_norm_sq,
                lr,
                momentum,
                weight_decay,
                steps,
                rms_scale,
                max_grad_norm,
                eps,
                nesterov,
                use_polar_express,
            )

        @_mesh_opt_muon_ns_step.register_fake
        def _(
            param: torch.Tensor,
            grad: torch.Tensor,
            momentum_buf: torch.Tensor,
            grad_norm_sq: torch.Tensor | None,
            lr: float,
            momentum: float,
            weight_decay: float,
            steps: int,
            rms_scale: float,
            max_grad_norm: float,
            eps: float,
            nesterov: bool,
            use_polar_express: bool,
        ) -> None:
            return None


_register_mesh_draft_ops_if_absent()


# ============================================================================
# CompiledSM120DraftStep: Factorized Backbone + Literal-SASS / d2t Head +
# Zero-Triton SM120 Draft Kernels
# ============================================================================


@dataclass
class CompiledSM120DraftStep:
    """Zero-Triton SM120 compiled step for factorized draft serving & training.

    Combines:
      - Factorized draft backbone (lowered via ``fx_cuda_sass`` when an FX
        ``GraphModule`` is supplied, or direct callable module)
      - Optional ``d2t`` reduced-vocab mapping and/or literal-SASS
        ``sm120_lm_head_sass`` serving head
      - Native ``libsm120_draft_kernels.so`` gather-GQA + zero-logits-HBM
        top-K softcap CE backward
      - Static ``ScopedWorkspacePlan`` scratch manager (zero per-step HBM allocs)
    """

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
        self,
        *,
        nb: int,
        blk: int,
        h_q: int,
        h_kv: int,
        head_dim: int,
        k_ctx: int,
        hidden_dim: int,
        device: torch.device | None = None,
    ) -> dict[str, ScopedWorkspacePlan]:
        """Pre-size static ``ScopedWorkspacePlan`` buffers for CUDA graph safety."""
        dev = device or self._effective_weight.device
        g = h_q // h_kv
        n_tok = nb * blk
        assert self.workspace is not None
        return self.workspace.preallocate(
            device=dev,
            gqa_fwd_bytes=estimate_draft_gqa_fwd_scratch_bytes(
                nb, h_kv, g, blk, k_ctx, head_dim
            ),
            gqa_bwd_bytes=estimate_draft_gqa_bwd_scratch_bytes(
                nb, h_kv, g, blk, k_ctx, head_dim
            ),
            lm_head_bytes=estimate_lm_head_topk_ce_scratch_bytes(
                n_tok, hidden_dim, self.effective_vocab_size
            ),
        )

    def serve_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Compute serving logits via literal-SASS ``sm120_lm_head_sass`` when packed."""
        if self.packed_sass_lm_head is not None:
            from .sm120_lm_head_sass import run_lm_head_block_split

            return run_lm_head_block_split(
                hidden, self.packed_sass_lm_head, softcap=float(self.softcap)
            )
        logits = torch.matmul(
            hidden.to(torch.bfloat16), self._effective_weight.t()
        )
        if self.softcap > 0.0:
            logits = float(self.softcap) * torch.tanh(logits.float() / float(self.softcap))
        return logits

    def gather_gqa(
        self,
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        k_draft: torch.Tensor,
        v_draft: torch.Tensor,
        ctx_idx: torch.Tensor,
        ctx_valid: torch.Tensor,
        far_bias: torch.Tensor | None = None,
        *,
        k_base: int = 0,
        scale: float | None = None,
    ) -> torch.Tensor:
        return draft_gather_gqa(
            q,
            k_pool,
            v_pool,
            k_draft,
            v_draft,
            ctx_idx,
            ctx_valid,
            far_bias=far_bias,
            k_base=k_base,
            scale=scale,
            mask_mode=self.mask_mode,
            sub_block_size=self.sub_block_size,
        )

    def train_loss_and_d_hidden(
        self,
        hidden: torch.Tensor,
        tids: torch.Tensor,
        tprobs: torch.Tensor,
        row_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(tok_ce, d_hidden)`` with zero ``[N, V]`` HBM allocation."""
        return lm_head_topk_ce_bwd(
            hidden,
            self._effective_weight,
            tids,
            tprobs,
            row_w,
            softcap=float(self.softcap),
            workspace=self.workspace,
        )

    def train_step(
        self,
        *backbone_args: Any,
        tids: torch.Tensor,
        tprobs: torch.Tensor,
        row_w: torch.Tensor,
        **backbone_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run factorized draft backbone + zero-logits-HBM SM120 top-K CE loss."""
        hidden = self.backbone(*backbone_args, **backbone_kwargs)
        tok_ce, d_hidden = self.train_loss_and_d_hidden(hidden, tids, tprobs, row_w)
        return tok_ce, d_hidden


__all__ = [
    "DRAFT_MASK_BLOCK_RECURRENT",
    "DRAFT_MASK_CAUSAL",
    "DRAFT_MASK_PARALLEL",
    "MG_OP_DRAFT_GATHER_GQA_BWD",
    "MG_OP_DRAFT_GATHER_GQA_BWD_CTX",
    "MG_OP_DRAFT_GATHER_GQA_FWD",
    "MG_OP_LINEAR_DW",
    "MG_OP_LM_HEAD_TOPK_CE_BWD",
    "MG_OP_OPT_ADAMW",
    "MG_OP_OPT_MUON_NS",
    "MG_OP_ZERO_F32",
    "MUON_QUINTIC_COEFFS_5",
    "POLAR_EXPRESS_COEFFS_3",
    "POLAR_EXPRESS_COEFFS_5",
    "CompiledSM120DraftStep",
    "DraftGatherGQAAutograd",
    "LMHeadTopKCEAutograd",
    "SM120DraftWorkspaceManager",
    "SM120FusedAdamW",
    "SM120FusedMuonNS",
    "compile_sm120_draft_kernels_lib",
    "draft_gather_gqa",
    "draft_gather_gqa_bwd",
    "draft_gather_gqa_fwd",
    "estimate_draft_gqa_bwd_scratch_bytes",
    "estimate_draft_gqa_fwd_scratch_bytes",
    "estimate_lm_head_topk_ce_scratch_bytes",
    "estimate_muon_ns_scratch_bytes",
    "get_default_draft_workspace",
    "is_sm120_draft_backend_available",
    "kvshare_gather_gqa_sm120_bwd",
    "kvshare_gather_gqa_sm120_fwd",
    "lm_head_topk_ce",
    "lm_head_topk_ce_bwd",
    "load_sm120_draft_kernels_lib",
    "opt_adamw_step",
    "opt_muon_ns_step",
    "parse_draft_mask_mode",
    "sm120_polar_express_bf16",
]
