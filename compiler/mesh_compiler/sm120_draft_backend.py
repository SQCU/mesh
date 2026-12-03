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
    """Mirror C kernel L2-resident 1-pass chunked scratch (< 3 MiB for N=64, D=2816)."""
    v_chunk = 16384
    if n > 64:
        v_chunk = 8192
        if n > 128:
            v_chunk = 4096
        if n > 256:
            v_chunk = 2048
        if n > 512:
            v_chunk = 1024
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
    "MG_OP_ZERO_F32",
    "CompiledSM120DraftStep",
    "DraftGatherGQAAutograd",
    "LMHeadTopKCEAutograd",
    "SM120DraftWorkspaceManager",
    "compile_sm120_draft_kernels_lib",
    "draft_gather_gqa",
    "draft_gather_gqa_bwd",
    "draft_gather_gqa_fwd",
    "estimate_draft_gqa_bwd_scratch_bytes",
    "estimate_draft_gqa_fwd_scratch_bytes",
    "estimate_lm_head_topk_ce_scratch_bytes",
    "get_default_draft_workspace",
    "is_sm120_draft_backend_available",
    "kvshare_gather_gqa_sm120_bwd",
    "kvshare_gather_gqa_sm120_fwd",
    "lm_head_topk_ce",
    "lm_head_topk_ce_bwd",
    "load_sm120_draft_kernels_lib",
    "parse_draft_mask_mode",
]
