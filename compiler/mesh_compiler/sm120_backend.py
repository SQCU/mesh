# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Branchless SM120 CUDA Graph Executor for SolvedTileGraph.

Single lowering & execution path::

    MeshIRGraph / FX -> fx_lower -> solve_tile_graph -> solver_dispatch
                     -> CompiledSM120MeshGraph (CUDA Graph replay)

Executes compiled ``SolvedTileOp`` kernel handles (``CUfunction``), static
page-table offsets, ``IndirectGridSpec`` device buffers, ``SyncEdge`` CUDA
events, and ``TransferEdge`` CUDA-IPC descriptors (``SM120CollectiveBinding``).
Zero ``_AOT_OP_HANDLERS``, zero eager PyTorch compute fallbacks, zero vertical silos.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

import torch

from .abi_schema import (
    SM120_CU_FUNC_FLAG_BIND_SLOTS,
    SM120_CU_FUNC_MAX_PARAMS,
    SM120_GRAPH_MAX_AUX_STREAMS,
    Sm120CuFuncLaunchDesc,
    Sm120Fa4FnTable,
    Sm120GraphOpKind,
    Sm120OpDesc,
    TileIndexMode,
    pack_sm120_tile_fold_op_flags,
    pack_sm120_tile_publish_op_flags,
    resolve_tile_monoid_op,
    resolve_tile_wire_codec,
)

SM120_GRAPH_OP_CU_FUNCTION = int(Sm120GraphOpKind.CU_FUNCTION)
SM120_GRAPH_OP_STREAM_JOIN = int(Sm120GraphOpKind.STREAM_JOIN)
SM120_GRAPH_OP_TILE_AWAIT_FOLD = int(Sm120GraphOpKind.TILE_AWAIT_FOLD)
SM120_GRAPH_OP_TILE_PUBLISH = int(Sm120GraphOpKind.TILE_PUBLISH)
SM120_TILE_IDX_CONTIG = int(TileIndexMode.CONTIG)
SM120_CU_FUNC_FLAG_INDIRECT_GRID: int = 1 << 1
from .hardware_model import NodeArch, get_node_arch
from .sm120_ep_ipc import load_sm120_ep_ipc_lib
from .sm120_nvrtc_runtime import (
    CUDA_SUCCESS,
    CudaDriverBinding,
    check_cuda_rc,
    get_libcudart,
    pack_kernel_args,
)
from .solver_dispatch import (
    IndirectGridSpec,
    LoweredSolvedGraph,
    extract_indirect_grid_spec,
    lower_solved_tile_graph,
)

assert ctypes.sizeof(Sm120OpDesc) == 136, f"Sm120OpDesc ABI mismatch: {ctypes.sizeof(Sm120OpDesc)}"
assert ctypes.sizeof(Sm120CuFuncLaunchDesc) == 48, f"Sm120CuFuncLaunchDesc ABI mismatch: {ctypes.sizeof(Sm120CuFuncLaunchDesc)}"

_ARENA_ALIGN_BYTES = 256
_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704
_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1
_CUDA_IPC_HANDLE_BYTES = 64
_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_OPS_CU_PATH = _CSRC_DIR / "sm120_contract_ops.cu"
_GRAPH_EXEC_CU_PATH = _CSRC_DIR / "sm120_graph_exec.cu"
_FA4_CU_PATH = _CSRC_DIR / "sm120_fa4_ops.cu"
_TILE_ABI_H_PATH = _CSRC_DIR / "sm120_tile_abi.h"
_CACHE_DIR = Path.home() / ".cache" / "mesh" / "sm120"

_LIB_LOCK = threading.Lock()
_OPS_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_FA4_LIB_CACHE: ctypes.CDLL | None = None
_CUBIN_PARAM_CTYPE = {"u64": "ptr", "u32": "u32", "f32": "f32"}


class UnsupportedMeshIROpError(RuntimeError):
    """Fail-closed compile-time error when an op cannot be lowered to SM120."""


def _align_up(val: int, align: int = _ARENA_ALIGN_BYTES) -> int:
    return (int(val) + align - 1) & ~(align - 1)


def _current_cuda_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _find_nvcc(nvcc: str = "nvcc") -> str | None:
    found = shutil.which(nvcc)
    if found is not None:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.3/bin/nvcc", "/usr/local/cuda-12.8/bin/nvcc"):
        if Path(cand).is_file():
            return cand
    return None


def _build_cached_cuda_so(
    sources: Sequence[Path], name_prefix: str, *, extra_flags: Sequence[str] = (),
    output_path: str | Path | None = None, arch: str = "sm_120a", nvcc: str = "nvcc", force_rebuild: bool = False,
) -> Path:
    for p in sources:
        if not p.is_file():
            raise FileNotFoundError(f"SM120 CUDA source not found: {p}")
    h = hashlib.sha256(f"{name_prefix}:{arch}:{extra_flags}".encode())
    for p in sources:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    out = Path(output_path).resolve() if output_path is not None else (_CACHE_DIR / f"{name_prefix}_{arch}_{h.hexdigest()[:16]}.so")
    if out.is_file() and not force_rebuild:
        return out
    nvcc_bin = _find_nvcc(nvcc)
    if nvcc_bin is None:
        raise RuntimeError(f"nvcc not found; cannot build {out.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    num = arch.removeprefix("sm_").removeprefix("compute_")
    gencode = f"-gencode=arch=compute_{num},code=sm_{num}"
    tmp = out.with_suffix(f".{os.getpid()}.tmp.so")
    cmd = [nvcc_bin, "-O3", "--use_fast_math", gencode, "--shared", "-Xcompiler", "-fPIC", *extra_flags, *(str(p) for p in sources), "-o", str(tmp)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"nvcc build failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    os.replace(tmp, out)
    return out


def _bind_ops_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, i32, c_rc = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int
    specs = {
        "sm120_graph_create": ([vp, i32, vp, i32, i32, vp, vp, ctypes.c_int64, i32, vp, vp, i32, vp, i32], vp),
        "sm120_graph_run": ([vp, vp, i32, vp], c_rc),
        "sm120_graph_is_captured": ([vp], i32),
        "sm120_graph_destroy": ([vp], None),
    }
    for sym, (at, rt) in specs.items():
        if hasattr(lib, sym):
            fn = getattr(lib, sym)
            fn.argtypes, fn.restype = at, rt
    return lib


def load_sm120_ops_lib(lib_path: str | Path | None = None, *, arch: str = "sm_120a", force_rebuild: bool = False) -> ctypes.CDLL:
    """Load (or compile and cache) ``libsm120_contract_ops.so``."""
    with _LIB_LOCK:
        if lib_path is not None:
            p = Path(lib_path).resolve()
        else:
            env_p = os.environ.get("SM120_OPS_LIB")
            if env_p and Path(env_p).is_file():
                p = Path(env_p).resolve()
            else:
                srcs = [s for s in (_OPS_CU_PATH, _GRAPH_EXEC_CU_PATH) if s.is_file()]
                if _TILE_ABI_H_PATH.is_file():
                    srcs_hash = [*srcs, _TILE_ABI_H_PATH]
                else:
                    srcs_hash = srcs
                p = _build_cached_cuda_so(srcs_hash[: len(srcs)], "libsm120_contract_ops", arch=arch, force_rebuild=force_rebuild)
        cached = _OPS_LIB_CACHE.get(p)
        if cached is None:
            for _cuda_soname in ("libcuda.so.1", "libcuda.so"):
                try:
                    ctypes.CDLL(_cuda_soname, mode=ctypes.RTLD_GLOBAL)
                    break
                except OSError:
                    continue
            cached = _bind_ops_symbols(ctypes.CDLL(str(p)))
            _OPS_LIB_CACHE[p] = cached
        return cached


def load_sm120_fa4_lib(*, force_rebuild: bool = False, maxrregcount: int = 168) -> ctypes.CDLL:
    global _FA4_LIB_CACHE
    with _LIB_LOCK:
        if _FA4_LIB_CACHE is not None and not force_rebuild:
            return _FA4_LIB_CACHE
        p = _build_cached_cuda_so((_FA4_CU_PATH,), f"libsm120_fa4_ops_r{maxrregcount}", extra_flags=(f"--maxrregcount={maxrregcount}",), force_rebuild=force_rebuild)
        _FA4_LIB_CACHE = ctypes.CDLL(str(p))
        return _FA4_LIB_CACHE


def is_sm120_ops_backend_available(device: Any = None) -> bool:
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda")
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 12


# ---- Typed Bindings for TransferEdge, SyncEdge, IndirectGridSpec, & CUfunction ----


@dataclass(frozen=True)
class SM120CollectiveBinding:
    """Verified TransferEdge CUDA-IPC / NVLink collective binding."""

    op_index: int
    kind: str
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
    collective_schedule: tuple[Any, ...] = ()
    fabric_schedule: Any = None
    wire_codec_id: int = 3
    monoid_op_id: int = 1
    transfer_edge: Any = None


@dataclass(frozen=True)
class SM120SyncEventBinding:
    """CUDA event record/wait binding lowered from a SolvedTileGraph SyncEdge."""

    edge_id: str
    producer_op: str
    consumer_op: str
    stream_src: int
    stream_dst: int
    event_handle: int = 0


@dataclass
class _Sm120CuFuncEntry:
    """Persistent host owner for one SM120_GRAPH_OP_CU_FUNCTION node."""

    kernel_name: str
    launch_desc: Any
    arg_storage: tuple[Any, ...]
    param_ptrs: Any
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem_bytes: int
    indirect_grid: IndirectGridSpec | None = None
    launch_contract: Any = None
    kernel_source: Any = None
    compiled_kernel: Any = None
    owned_cubin_module: int = 0
    driver: Any = None


def _make_op_desc(
    op_kind: int, *, flags: int = 0, in_slots: Sequence[int] = (), out_slots: Sequence[int] = (),
    u: Sequence[int] = (), f: Sequence[float] = (),
) -> Any:
    desc = Sm120OpDesc()
    desc.op_kind, desc.flags = int(op_kind), int(flags)
    desc.num_in, desc.num_out = len(in_slots), len(out_slots)
    for k in range(8):
        desc.in_slots[k] = -1
    for k in range(4):
        desc.out_slots[k] = -1
    for k, s in enumerate(in_slots[:8]):
        desc.in_slots[k] = int(s)
    for k, s in enumerate(out_slots[:4]):
        desc.out_slots[k] = int(s)
    for k, u_val in enumerate(u[:8]):
        desc.u[k] = int(u_val)
    for k, f_val in enumerate(f[:4]):
        desc.f[k] = float(f_val)
    return desc


def _pack_cu_func_slot_map(param_indices: Sequence[int], count: int) -> int:
    val = 0
    for k in range(count):
        pidx = int(param_indices[k]) if k < len(param_indices) else 0xFF
        if pidx < 0:
            pidx = 0xFF
        elif pidx != 0xFF and pidx >= SM120_CU_FUNC_MAX_PARAMS:
            raise ValueError(f"Param index {pidx} exceeds SM120_CU_FUNC_MAX_PARAMS={SM120_CU_FUNC_MAX_PARAMS}")
        val |= (pidx & 0xFF) << (k * 8)
    return val - (1 << 64) if val >= (1 << 63) else val


def _codomain_to_torch_dtype(codomain: str) -> torch.dtype:
    c = str(codomain).strip().lower()
    return {
        "f32": torch.float32, "fp32": torch.float32, "f16": torch.float16, "fp16": torch.float16,
        "bf16": torch.bfloat16, "i32": torch.int32, "u32": torch.int32, "i64": torch.int64,
        "i8": torch.int8, "u8": torch.uint8, "fp8": torch.uint8, "nvfp4": torch.uint8,
    }.get(c, torch.bfloat16)


def _infer_grid_for_kernel(src: Any, sop: Any, solved: Any) -> tuple[int, int, int]:
    ind = extract_indirect_grid_spec(getattr(sop, "attrs", None), getattr(sop, "tile_program", None))
    if ind is not None:
        return ind.max_grid
    tp = getattr(sop, "tile_program", None)
    plan = getattr(sop, "plan", None)
    tcfg = dict(getattr(src, "tile_config", ()) or ())
    kind = str(getattr(src, "kernel_kind", getattr(src, "program_kind", ""))).lower()
    mon = str(getattr(src, "monoid_kind", "")).lower()
    m = max(1, int(getattr(tp, "m", 1)))
    n = max(1, int(getattr(tp, "n", 1)))
    b = max(1, int(getattr(tp, "batch", 1)))
    if "splitk_s2" in kind or ("reduce" in kind and "splitk" in kind):
        bx = max(1, int(getattr(src, "default_block", (256, 1, 1))[0]))
        return ((b * m * n + bx - 1) // bx, 1, 1)
    if kind.startswith("tc_") and "gemm" in kind:
        bm = max(1, int(tcfg.get("bm", getattr(plan, "bm", 64))))
        bn = max(1, int(tcfg.get("bn", getattr(plan, "bn", 64))))
        sk = max(1, int(tcfg.get("split_k", getattr(plan, "split_factor", 1))))
        return ((n + bn - 1) // bn, (m + bm - 1) // bm, b * sk)
    if kind in ("contract", "gemm", "linear"):
        n_per_cta = int(tcfg.get("n_per_cta", 0))
        if n_per_cta > 0:
            m_tile = max(1, int(tcfg.get("m_tile", min(m, 16))))
            return ((n + n_per_cta - 1) // n_per_cta, (m + m_tile - 1) // m_tile, b)
        if bool(tcfg.get("has_fwht64", False)):
            return ((n + 63) // 64, (m + 3) // 4, b)
        return ((n + 15) // 16, (m + 15) // 16, b)
    if kind == "repr_convert":
        return (b * m, max(1, ((n + 63) // 64 + 3) // 4), 1)
    if kind in ("recurrent_carry", "repr_convert_fwht64"):
        return ((n + 63) // 64, b * m, 1)
    if kind == "tc_splitkv_fa_s1":
        bq = max(1, int(tcfg.get("bq", tcfg.get("bm", getattr(plan, "bm", 64)))))
        skv = max(1, int(tcfg.get("split_kv", getattr(plan, "split_factor", 1))))
        return ((m + bq - 1) // bq, skv, b)
    if kind == "tc_splitkv_fa_s2":
        return (m, b, 1)
    if kind.startswith("tc_fa") or kind in ("tc_paged_fa", "tc_dual_view_fa"):
        bq = max(1, int(tcfg.get("bq", tcfg.get("bm", getattr(plan, "bm", 64)))))
        return ((m + bq - 1) // bq, b, 1)
    if kind == "online_softmax":
        return (m, b, 1)
    if mon == "online_lse" and "split_s1" in kind:
        sk = max(1, int(tcfg.get("splits", getattr(plan, "split_factor", 1))))
        return (m, sk, b)
    if mon == "online_lse" and "split_s2" in kind:
        bx = max(1, int(getattr(src, "default_block", (128, 1, 1))[0]))
        return ((m + bx - 1) // bx, b, 1)
    if kind in ("rms_norm", "rope", "welford", "online_lse") or kind.startswith("reduce_") or mon in ("welford", "online_lse"):
        return (m, b, 1)
    if kind.startswith(("c2_affine_scan", "affine_scan")) or mon == "affine_scan":
        bx = max(1, int(getattr(src, "default_block", (128, 1, 1))[0]))
        if "chunked" in kind or "split" in kind:
            sk = max(2, int(tcfg.get("splits", getattr(plan, "split_factor", 2))))
            return ((n + bx - 1) // bx, sk, b)
        return ((n + bx - 1) // bx, b, 1)
    if kind.startswith(("c2_matrix_scan", "matrix_scan")) or mon == "matrix_scan":
        return (b, 1, 1)
    out_e = solved.edges.get(sop.out_edges[0]) if getattr(sop, "out_edges", ()) else None
    nel = max(1, int(getattr(out_e, "num_elems", m * n)))
    bx = max(1, int(getattr(src, "default_block", (256, 1, 1))[0]))
    return ((nel + bx - 1) // bx, 1, 1)


def _infer_kernel_args(src: Any, sop: Any, solved: Any) -> list[Any]:
    pnames = tuple(getattr(src, "param_names", ()) or ())
    pctypes = tuple(getattr(src, "param_ctypes", ()) or ())
    if not pctypes and hasattr(src, "param_layout"):
        pctypes = tuple(_CUBIN_PARAM_CTYPE[p.kind] for p in src.param_layout.params)
        pnames = tuple(p.name for p in src.param_layout.params)
    tp = getattr(sop, "tile_program", None)
    plan = getattr(sop, "plan", None)
    tcfg = dict(getattr(src, "tile_config", ()) or ())
    ep_p = dict(getattr(getattr(tp, "epilogue", None), "params", ()) or ())
    meta = dict(getattr(tp, "metadata", ()) or ())
    attrs = dict(getattr(sop, "attrs", ()) or ())
    kind = str(getattr(src, "kernel_kind", getattr(src, "program_kind", ""))).lower()
    b = max(1, int(getattr(tp, "batch", 1)))
    m = max(1, int(getattr(tp, "m", 1)))
    n = max(1, int(getattr(tp, "n", 1)))
    k = max(1, int(getattr(tp, "k", 1)))
    sk = max(1, int(tcfg.get("split_k", tcfg.get("splits", getattr(plan, "split_factor", 1)))))
    out_e = solved.edges.get(sop.out_edges[0]) if getattr(sop, "out_edges", ()) else None
    nel = max(1, int(getattr(out_e, "num_elems", b * m * n)))
    pnames_lower = {p.lower() for p in pnames}
    is_flat_numel = ("m" not in pnames_lower) and ("rows" not in pnames_lower)
    is_fused_lse = "v" in pnames_lower and "d" in pnames_lower
    raw_rc_flags = attrs.get("flags")
    if raw_rc_flags is None:
        raw_rc_flags = meta.get("flags", (1 if meta.get("decay_aware", True) else 0) | (4 if meta.get("one_minus_decay", False) else 0))
    rc_flags = int(raw_rc_flags or 0)
    def _fscalar(key: str, default: float) -> float:
        v = ep_p.get(key)
        if v is None:
            v = attrs.get(key)
        return float(default if v is None else v)

    scalars: dict[str, Any] = {
        "b": b, "batch": b, "bh": b, "m": (b * m) if kind == "recurrent_carry" else m,
        "rows": (b * m) if kind in ("repr_convert", "rms_norm", "rope") else m,
        "q_len": m, "sq": m, "kv_len": k, "skv": k, "l": k,
        "n": nel if is_flat_numel else n, "n_out": n, "v": n,
        "cols": n, "dim": n, "h": n, "d": k if is_fused_lse else n, "head_dim": n,
        "dk": int(meta.get("D_k", n)), "dv": int(meta.get("D_v", n)), "k": k,
        "in_dim": k, "out_dim": n,
        "split_k": sk, "split_kv": int(tcfg.get("split_kv", sk)), "splits": sk, "numel": nel, "total": nel, "flags": rc_flags,
        "eps": _fscalar("eps", 1e-6),
        "alpha": _fscalar("alpha", 1.0),
        "beta": _fscalar("beta", 0.0),
        "softcap": _fscalar("softcap", 0.0),
        "scale": _fscalar("scale", 1.0),
        "scale_a": 1.0, "scale_b": 1.0,
    }
    ind_dom = getattr(tp, "indirect_domain", None)
    if ind_dom is not None:
        if getattr(ind_dom, "mode", "") == "grouped_moe":
            scalars["num_experts"] = int(getattr(ind_dom, "group_count", 1))
        elif getattr(ind_dom, "mode", "") == "ragged_ep":
            scalars["num_ranks"] = int(getattr(ind_dom, "group_count", 1))
            tr_val = attrs.get("total_routed", meta.get("total_routed", m))
            scalars["total_routed"] = int(m if tr_val is None else tr_val)
        elif getattr(ind_dom, "mode", "") == "paged_kv":
            bs_val = attrs.get("batch_seqs", meta.get("batch_seqs", b))
            scalars["batch_seqs"] = int(b if bs_val is None else bs_val)
            mp_val = attrs.get("max_pages", meta.get("max_pages"))
            if mp_val is not None:
                scalars["max_pages"] = int(mp_val)
    for opt_k in ("num_experts", "num_ranks", "total_routed", "batch_seqs", "max_pages", "vc_id", "sf_expert_stride", "slot_div_magic"):
        if opt_k in attrs:
            scalars[opt_k] = attrs[opt_k]
        elif opt_k in meta and opt_k not in scalars:
            scalars[opt_k] = meta[opt_k]
    tx_edge = getattr(sop, "transfer_edge", None) or (getattr(tp, "transfer", None) if tp is not None else None)
    if tx_edge is not None and "vc_id" not in scalars:
        scalars["vc_id"] = int(getattr(tx_edge, "vc_id", 0))
    if tp is not None and len(getattr(tp, "inputs", ())) >= 2 and getattr(tp.inputs[1], "domain", None) is not None:
        for s_idx, spec in enumerate(getattr(tp.inputs[1].domain, "strata", ()) or ()):
            scalars[f"k_s{s_idx}"] = int(getattr(spec, "col_extent", 0))
    args: list[Any] = []
    for idx, ct in enumerate(pctypes):
        if ct == "ptr":
            args.append(0)
        else:
            raw_nm = pnames[idx] if idx < len(pnames) else ""
            nm = raw_nm.lower()
            if nm in scalars:
                val = scalars[nm]
            elif raw_nm in attrs:
                val = attrs[raw_nm]
            elif raw_nm in meta:
                val = meta[raw_nm]
            else:
                raise UnsupportedMeshIROpError(
                    f"Unknown SM120 scalar kernel parameter {raw_nm!r} (ctype={ct!r}) "
                    f"for op {getattr(sop, 'op_id', '?')!r} ({kind!r})"
                )
            args.append(float(val) if ct == "f32" else int(val))
    return args


# ---- Pure Branchless CUDA Graph Executor ----


class CompiledSM120MeshGraph:
    """Single canonical branchless SM120 CUDA Graph executor for ``SolvedTileGraph``."""

    def __init__(
        self,
        graph_or_program: Any,
        *,
        min_snr_db: float = 28.0,
        use_cuda_graph: bool = True,
        sample_inputs: Sequence[torch.Tensor] | None = None,
        input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None,
        param_tensors: Mapping[str, torch.Tensor] | None = None,
        packed_weights: Any = None,
        world_size: int = 1,
        rank: int = 0,
        wire_codec: str = "had6_pk",
        page_table_plan: Any = None,
        shared_page_table_buf: torch.Tensor | None = None,
        peer_ipc_handles: Sequence[Any] | Mapping[int, Any] | None = None,
        peer_device_ids: Sequence[int] | None = None,
        peer_ptrs: Sequence[int] | Mapping[str, int] | None = None,
        node: NodeArch | None = None,
        **_unused: Any,
    ) -> None:
        self.min_snr_db = float(min_snr_db)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.wire_codec_name = str(wire_codec)
        self.packed_weights = packed_weights
        merged_params: dict[str, torch.Tensor] = {}
        if packed_weights is not None and hasattr(packed_weights, "packed_tensors"):
            merged_params.update(packed_weights.packed_tensors)
        if param_tensors:
            merged_params.update(param_tensors)
        self.param_tensors: dict[str, torch.Tensor] = merged_params
        self.shared_page_table_buf = shared_page_table_buf
        self.peer_ipc_handles = peer_ipc_handles
        self.peer_device_ids: tuple[int, ...] = tuple(int(d) for d in peer_device_ids) if peer_device_ids is not None else ()
        self.peer_ptrs = peer_ptrs
        solved_sku = getattr(graph_or_program, "node_sku", None)
        if node is not None:
            self.node_arch: NodeArch = node
        elif isinstance(solved_sku, str) and solved_sku.strip():
            self.node_arch = get_node_arch(solved_sku.strip())
        else:
            self.node_arch = get_node_arch("sm120_rtx5090")
        self._explicit_node = node is not None

        self._lib: ctypes.CDLL | None = None
        self._handle: int = 0
        self._device: torch.device | None = None
        self._io_ptrs_buf: Any = None
        self._device_params: list[tuple[int, torch.Tensor, int]] = []
        self._out_bufs: list[torch.Tensor] = []
        self._out_views: list[torch.Tensor | None] = []
        self._step_stage_bufs: list[torch.Tensor] = []
        self._persistent_dev_bufs: dict[str, torch.Tensor] = {}
        self._persistent_port_slots: dict[str, tuple[int, int, int]] = {}
        self._persistent_own_bufs: list[tuple[int, str, int]] = []
        self._shared_pt_slot: int = -1
        self._cu_func_entries: list[_Sm120CuFuncEntry] = []
        self._cu_memcpy_dtod_async: Any = None
        self._sync_events: list[SM120SyncEventBinding] = []
        self._opened_ipc_ptrs: list[int] = []
        self._peer_dev_ptrs: list[int] = []
        self._peer_access_enabled: set[tuple[int, int]] = set()

        self.solved_tile_graph: Any = None
        self.lowered_graph: LoweredSolvedGraph | None = None
        self.collective_bindings: tuple[SM120CollectiveBinding, ...] = ()
        self.indirect_bindings: dict[str, IndirectGridSpec] = {}
        self.op_descs: tuple[Any, ...] = ()
        self.slot_names: tuple[str, ...] = ()
        self.slot_bytes: tuple[int, ...] = ()
        self.slot_alias_base: tuple[int, ...] = ()
        self.slot_alias_offset: tuple[int, ...] = ()
        self.aux_i64: tuple[int, ...] = ()
        self.aux_f32: tuple[float, ...] = ()
        self.user_ph_names: list[str] = []
        self.out_names: list[str] = []
        self._io_param_slots: list[tuple[int, str]] = []
        self._io_output_specs: list[tuple[int, str, tuple[int, ...], torch.dtype]] = []
        self.num_io = self.num_slots = self.num_ops = self.fused_ops = 0
        self.arena_bytes = self.scratch_bytes = 0

        solved = self._resolve_to_solved_tile_graph(
            graph_or_program, sample_inputs=sample_inputs, input_names=input_names, output_names=output_names,
        )
        self._compile_solved_tile_graph(solved, page_table_plan=page_table_plan)

    @classmethod
    def from_solved_tile_graph(
        cls,
        solved: Any,
        *,
        node: NodeArch | None = None,
        param_tensors: Mapping[str, torch.Tensor] | None = None,
        packed_weights: Any = None,
        use_cuda_graph: bool = True,
        page_table_plan: Any = None,
        shared_page_table_buf: torch.Tensor | None = None,
        world_size: int = 1,
        rank: int = 0,
        wire_codec: str = "had6_pk",
        peer_ipc_handles: Sequence[Any] | Mapping[int, Any] | None = None,
        peer_device_ids: Sequence[int] | None = None,
        peer_ptrs: Sequence[int] | Mapping[str, int] | None = None,
    ) -> CompiledSM120MeshGraph:
        """Build a branchless SM120 CUDA Graph executor directly from a ``SolvedTileGraph``."""
        return cls(
            solved, node=node, param_tensors=param_tensors, packed_weights=packed_weights, use_cuda_graph=use_cuda_graph,
            page_table_plan=page_table_plan, shared_page_table_buf=shared_page_table_buf,
            world_size=world_size, rank=rank, wire_codec=wire_codec,
            peer_ipc_handles=peer_ipc_handles, peer_device_ids=peer_device_ids, peer_ptrs=peer_ptrs,
        )

    @classmethod
    def from_whole_model_bundle(cls, bundle: Any, **kwargs: Any) -> CompiledSM120MeshGraph:
        """Build a branchless SM120 CUDA Graph executor from a ``WholeModelSolvedBundle``."""
        from .codec_algebra import resolve_target_node

        kw = dict(kwargs)
        kw.setdefault("packed_weights", getattr(bundle, "packed_weights", None))
        if "node" not in kw and getattr(bundle, "node_sku", None):
            kw["node"] = resolve_target_node(bundle.node_sku)
        return cls(bundle.solved_graph, **kw)

    def _resolve_to_solved_tile_graph(
        self, graph_or_program: Any, *, sample_inputs: Sequence[torch.Tensor] | None,
        input_names: Sequence[str] | None, output_names: Sequence[str] | None,
    ) -> Any:
        if hasattr(graph_or_program, "ops") and hasattr(graph_or_program, "edges") and hasattr(graph_or_program, "dp_plan"):
            return graph_or_program
        from .fx_lower import lift_fx_to_mesh_ir, lift_mesh_ir_to_tile_graph
        from .graph_lowering_dp import solve_tile_graph
        from .numerics_ir import MeshIRGraph

        if isinstance(graph_or_program, MeshIRGraph):
            ir_graph = graph_or_program
        else:
            ir_graph, _fx_map = lift_fx_to_mesh_ir(graph_or_program)
        _ = sample_inputs
        return solve_tile_graph(ir_graph, self.node_arch, input_names=input_names, output_names=output_names)

    def _compile_solved_tile_graph(self, solved: Any, *, page_table_plan: Any = None) -> None:
        self.solved_tile_graph = solved
        if not self._explicit_node:
            solved_sku = getattr(solved, "node_sku", None)
            if isinstance(solved_sku, str) and solved_sku.strip() and solved_sku.strip() != self.node_arch.sku_id:
                self.node_arch = get_node_arch(solved_sku.strip())
        lowered = lower_solved_tile_graph(solved, self.node_arch)
        self.lowered_graph = lowered

        slot_names: list[str] = []
        slot_bytes: list[int] = []
        slot_alias_base: list[int] = []
        slot_alias_offset: list[int] = []
        slot_of: dict[str, int] = {}

        def _edge_bytes(name: str) -> int:
            if name in self.param_tensors:
                t = self.param_tensors[name]
                return max(4, int(t.numel() * t.element_size()))
            e = solved.edges.get(name)
            if e is None:
                return _ARENA_ALIGN_BYTES
            return max(4, int(getattr(e, "nbytes", getattr(e, "num_elems", 1) * 2)))

        def _ensure_slot(name: str, *, alias_base: int = -1, alias_off: int = 0) -> int:
            if name in slot_of:
                return slot_of[name]
            sid = len(slot_names)
            slot_of[name] = sid
            slot_names.append(name)
            slot_bytes.append(_edge_bytes(name))
            slot_alias_base.append(alias_base)
            slot_alias_offset.append(alias_off)
            return sid

        # 1. Bind static I/O slots: user inputs, parameters, shared page-table arena, outputs
        graph_inputs = tuple(getattr(solved, "input_edges", ()) or ())
        graph_outputs = tuple(getattr(solved, "output_edges", ()) or ())
        self.user_ph_names = [nm for nm in graph_inputs if nm not in self.param_tensors]
        for nm in self.user_ph_names:
            _ensure_slot(nm)
        for nm in graph_inputs:
            if nm in self.param_tensors:
                sid = _ensure_slot(nm)
                self._io_param_slots.append((sid, nm))
        for nm in self.param_tensors:
            if nm not in slot_of:
                sid = _ensure_slot(nm)
                self._io_param_slots.append((sid, nm))

        pt_offsets: dict[str, int] = dict(getattr(page_table_plan, "edge_offsets", None) or getattr(solved, "arena_offsets", None) or {})
        pt_total = int(getattr(page_table_plan, "total_bytes", 0) or getattr(solved, "total_arena_bytes", 0))
        if pt_total > 0:
            self._shared_pt_slot = len(slot_names)
            slot_names.append("__sm120_page_table__")
            slot_bytes.append(_align_up(pt_total))
            slot_alias_base.append(-1)
            slot_alias_offset.append(0)
            for port in getattr(solved, "persistent_state_ports", ()) or ():
                pid = str(port.port_id)
                off = int(pt_offsets.get(port.in_edge, pt_offsets.get(port.out_edge, 0)))
                sz = max(_edge_bytes(port.in_edge), _edge_bytes(port.out_edge))
                self._persistent_port_slots[pid] = (self._shared_pt_slot, off, sz)

        self.out_names = list(graph_outputs)
        for nm in self.out_names:
            e = solved.edges.get(nm)
            ab, ao = (self._shared_pt_slot, int(pt_offsets[nm])) if (self._shared_pt_slot >= 0 and nm in pt_offsets) else (-1, 0)
            sid = _ensure_slot(nm, alias_base=ab, alias_off=ao)
            sh = tuple(int(x) for x in getattr(e, "shape", ())) if e is not None else ()
            dt = _codomain_to_torch_dtype(getattr(getattr(e, "state", None), "exec_codomain", "bf16"))
            self._io_output_specs.append((sid, nm, sh, dt))
        self.num_io = len(slot_names)

        # 2. Bind transient edges and solved scratch specs to page-table aliases or arena slots
        for ename in solved.edges:
            if ename not in slot_of:
                ab, ao = (self._shared_pt_slot, int(pt_offsets[ename])) if (self._shared_pt_slot >= 0 and ename in pt_offsets) else (-1, 0)
                _ensure_slot(ename, alias_base=ab, alias_off=ao)

        scratch_slot_by_id: dict[str, int] = {}
        scratch_spec_by_id: dict[str, Any] = {}
        scratch_slots_by_step: dict[int, dict[str, int]] = {}
        for sp in getattr(solved, "scratch_specs", ()) or ():
            sc_id = str(sp.scratch_id)
            scratch_spec_by_id[sc_id] = sp
            if sc_id in slot_of:
                sc_sid = slot_of[sc_id]
            else:
                ab, ao = (
                    (self._shared_pt_slot, int(pt_offsets[sc_id]))
                    if (self._shared_pt_slot >= 0 and sc_id in pt_offsets)
                    else (-1, 0)
                )
                sc_sid = len(slot_names)
                slot_of[sc_id] = sc_sid
                slot_names.append(sc_id)
                slot_bytes.append(max(16, int(getattr(sp, "aligned_size_bytes", getattr(sp, "size_bytes", 16)))))
                slot_alias_base.append(ab)
                slot_alias_offset.append(ao)
            scratch_slot_by_id[sc_id] = sc_sid
            scratch_slots_by_step.setdefault(int(sp.op_step), {})[str(sp.purpose)] = sc_sid

        def _resolve_op_scratch_slot(sop_obj: Any, step_idx: int, purpose: str, fallback_name: str, fallback_bytes: int) -> int:
            for sc_id in getattr(sop_obj, "scratch_ids", ()) or ():
                sp_obj = scratch_spec_by_id.get(sc_id)
                if ((sp_obj is not None and str(sp_obj.purpose) == purpose) or str(sc_id).endswith(f"_{purpose}")) and sc_id in scratch_slot_by_id:
                    return scratch_slot_by_id[sc_id]
            by_step = scratch_slots_by_step.get(step_idx, {})
            if purpose in by_step:
                return by_step[purpose]
            canonical = f"__scratch_{sop_obj.op_id}_{purpose}"
            if canonical in scratch_slot_by_id:
                return scratch_slot_by_id[canonical]
            sid_new = len(slot_names)
            slot_of[fallback_name] = sid_new
            slot_names.append(fallback_name)
            slot_bytes.append(max(16, int(fallback_bytes)))
            slot_alias_base.append(-1)
            slot_alias_offset.append(0)
            return sid_new

        # 3. Emit branchless OpDescs from LoweredSolvedGraph artifacts + TransferEdges + SyncEdges
        from .solver_ledger import SCOPE_EXECUTION_BACKEND

        descs: list[Any] = []
        coll_bindings: list[SM120CollectiveBinding] = []
        art_by_id = dict(lowered.artifacts)
        sync_before: dict[str, list[Any]] = {}
        for se in getattr(solved, "sync_edges", ()) or ():
            sync_before.setdefault(str(getattr(se, "consumer_op", "")), []).append(se)
        active_async_lanes: dict[int, int] = {}
        ledger = getattr(solved, "solver_ledger", None)
        receipt = ledger.open_receipt(scope=SCOPE_EXECUTION_BACKEND, consumer_name="CompiledSM120MeshGraph") if ledger is not None else None
        if receipt is not None:
            receipt.consume_optional("fabric_topology", "graph")
            receipt.consume_optional("dma_caps", "graph")

        def _emit_selective_join(lane_mask: int) -> None:
            if lane_mask == 0:
                return
            descs.append(_make_op_desc(SM120_GRAPH_OP_STREAM_JOIN, u=[lane_mask]))
            for s_key in [s for s, ln in active_async_lanes.items() if lane_mask & (1 << (ln - 1))]:
                del active_async_lanes[s_key]

        for op_idx, sop in enumerate(solved.ops):
            # SyncEdge stream join: ONLY emit when an active async aux lane is referenced
            sync_join_mask = 0
            for se in sync_before.get(str(sop.op_id), ()):
                bind = SM120SyncEventBinding(
                    edge_id=str(getattr(se, "edge_id", f"sync_{op_idx}")),
                    producer_op=str(getattr(se, "producer_op", "")),
                    consumer_op=str(sop.op_id),
                    stream_src=int(getattr(se, "src_stream", 0)),
                    stream_dst=int(getattr(se, "dst_stream", 0)),
                )
                self._sync_events.append(bind)
                if 1 <= bind.stream_src <= SM120_GRAPH_MAX_AUX_STREAMS:
                    bit = 1 << (bind.stream_src - 1)
                    if any((1 << (ln - 1)) == bit for ln in active_async_lanes.values()):
                        sync_join_mask |= bit

            # IndirectGridSpec metadata capture & slot resolution
            ind = extract_indirect_grid_spec(getattr(sop, "attrs", None), getattr(sop, "tile_program", None))
            ind_slot = -1
            pred_slot = -1
            rag_slot = -1
            if ind is not None:
                self.indirect_bindings[str(sop.op_id)] = ind
                ind_slot = _ensure_slot(ind.indirect_edge)
                if ind.predicate_edge:
                    pred_slot = _ensure_slot(ind.predicate_edge)
                if ind.ragged_offsets_edge:
                    rag_slot = _ensure_slot(ind.ragged_offsets_edge)

            # TransferEdge -> asynchronous aux_streams[] CUDA-IPC tile publish / await-fold
            tx = getattr(sop, "transfer_edge", None) or (getattr(sop.tile_program, "transfer", None) if sop.tile_program is not None else None)
            if tx is not None:
                if receipt is not None:
                    cex = receipt.consume_optional("collective_execution", sop.op_id)
                    solved_wc = receipt.consume_optional("wire_codec", sop.op_id)
                    receipt.consume_optional("crossing_transport", sop.op_id)
                else:
                    cex = None
                    solved_wc = None
                in_s = _ensure_slot(sop.in_edges[0]) if sop.in_edges else 0
                out_s = _ensure_slot(sop.out_edges[0]) if sop.out_edges else in_s
                if in_s in active_async_lanes:
                    sync_join_mask |= 1 << (active_async_lanes[in_s] - 1)
                _emit_selective_join(sync_join_mask)
                wc = str(getattr(tx, "wire_codec", self.wire_codec_name))
                mon = str(getattr(tx, "monoid_op", "c0_add"))
                cid, mid = int(resolve_tile_wire_codec(wc)), int(resolve_tile_monoid_op(mon))
                vc = int(getattr(tx, "vc_id", op_idx))
                tile_lane = (vc % SM120_GRAPH_MAX_AUX_STREAMS) + 1
                rows = max(1, int(getattr(tx, "rows", 1)))
                cols = max(1, int(getattr(tx, "cols", 1)))
                pub_flags = pack_sm120_tile_publish_op_flags(
                    wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG,
                    vc_id=vc & 0xFF, stream_lane=tile_lane, explicit_join=False,
                )
                fold_flags = pack_sm120_tile_fold_op_flags(
                    wire_codec=cid, index_mode=SM120_TILE_IDX_CONTIG, monoid_op=mid,
                    vc_id=vc & 0xFF, stream_lane=tile_lane, explicit_join=False,
                )
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_TILE_PUBLISH, flags=pub_flags,
                    in_slots=[in_s], out_slots=[out_s], u=[rows, cols, rows, 0, vc, cid, tile_lane],
                ))
                descs.append(_make_op_desc(
                    SM120_GRAPH_OP_TILE_AWAIT_FOLD, flags=fold_flags,
                    in_slots=[in_s], out_slots=[out_s], u=[rows, cols, vc, mid, tile_lane],
                ))
                active_async_lanes[out_s] = tile_lane
                coll_bindings.append(SM120CollectiveBinding(
                    op_index=len(descs) - 2, kind=str(getattr(tx, "kind", "allreduce")),
                    alg_class=int(getattr(tx, "alg_class", 0)), red_op=int(getattr(tx, "red_op", 0)),
                    wire_codec=wc, native_push_symbol="sm120_tile_publish", native_wait_symbol="sm120_tile_await_fold",
                    slot_in=in_s, slot_out=out_s, rows=rows, cols=cols,
                    pipeline_tiles=max(1, int(getattr(cex, "strip_count", getattr(tx, "pipeline_tiles", 1)))),
                    est_exposed_comm_us=float(getattr(cex, "est_us", getattr(tx, "est_comm_us", 0.0))),
                    wire_codec_id=cid, monoid_op_id=mid, transfer_edge=tx,
                ))
                continue

            # Selective join ONLY on active async collective lanes producing an input read by this op
            in_slots = [_ensure_slot(e) for e in sop.in_edges]
            out_slots = [_ensure_slot(e) for e in sop.out_edges]
            for s in in_slots:
                if s in active_async_lanes:
                    sync_join_mask |= 1 << (active_async_lanes[s] - 1)
            _emit_selective_join(sync_join_mask)

            # Lowered kernel handle(s) from solver_dispatch -> SM120_GRAPH_OP_CU_FUNCTION
            art = art_by_id.get(sop.op_id)
            raw_srcs = tuple(getattr(art, "cuda_sources", ()) or ()) if art is not None else ()
            if art is None or not raw_srcs:
                isa_lbl = getattr(getattr(art, "lowering_isa", getattr(sop, "lowering_isa", None)), "value", getattr(sop, "lowering_isa", "?"))
                aot_sym = getattr(art, "aot_symbol", None) if art is not None else None
                raise UnsupportedMeshIROpError(
                    f"SolvedTileOp {sop.op_id!r} ({sop.op_kind!r}, isa={isa_lbl!r}, aot_symbol={aot_sym!r}) "
                    "produced empty cuda_sources; fail-closed (no cubin/source available)"
                )
            for k_idx, k_cand in enumerate(raw_srcs):
                has_fn = hasattr(k_cand, "function_handle") and int(getattr(k_cand, "function_handle", 0)) != 0
                has_src = hasattr(k_cand, "cuda_source") and bool(str(getattr(k_cand, "cuda_source", "")).strip())
                has_cubin = hasattr(k_cand, "cubin") and bool(getattr(k_cand, "cubin", b""))
                if not (has_fn or has_src or has_cubin):
                    raise UnsupportedMeshIROpError(
                        f"SolvedTileOp {sop.op_id!r} stage {k_idx} has empty CUDA source/cubin payload"
                    )
            srcs = raw_srcs
            s1_kind = str(getattr(srcs[1], "kernel_kind", getattr(srcs[1], "program_kind", ""))).lower() if len(srcs) == 2 else ""
            isa_val = str(getattr(getattr(sop, "lowering_isa", None), "value", getattr(sop, "lowering_isa", ""))).lower()
            stage_bindings: tuple[tuple[Any, list[int], list[int], list[int]], ...]
            if len(srcs) == 2 and ("chunked_s2" in s1_kind or isa_val == "sm120_c2_chunked"):
                tp = getattr(sop, "tile_program", None)
                tcfg = dict(getattr(srcs[0], "tile_config", ()) or ())
                sk = max(2, int(tcfg.get("splits", getattr(getattr(sop, "plan", None), "split_factor", 2))))
                b_d = max(1, int(getattr(tp, "batch", 1)))
                d_d = max(1, int(getattr(tp, "n", 1)))
                ca_sid = _resolve_op_scratch_slot(sop, op_idx, "c2_chunk_a", f"__c2_chunk_a_{sop.op_id}", b_d * sk * d_d * 4)
                cb_sid = _resolve_op_scratch_slot(sop, op_idx, "c2_chunk_b", f"__c2_chunk_b_{sop.op_id}", b_d * sk * d_d * 4)
                base_in = in_slots[:2]
                ep_in = in_slots[2:]
                stage_bindings = (
                    (srcs[0], base_in, [ca_sid, cb_sid, *out_slots], ep_in),
                    (srcs[1], [*base_in, ca_sid, cb_sid], out_slots, ep_in),
                )
            elif len(srcs) == 2 and ("splitkv_fa_s2" in s1_kind):
                tp = getattr(sop, "tile_program", None)
                tcfg = dict(getattr(srcs[0], "tile_config", ()) or ())
                skv = max(1, int(tcfg.get("split_kv", getattr(getattr(sop, "plan", None), "split_factor", 1))))
                hd = max(1, int(tcfg.get("head_dim", getattr(tp, "n", 128))))
                b_d = max(1, int(getattr(tp, "batch", 1)))
                q_d = max(1, int(getattr(tp, "m", 1)))
                op_sid = _resolve_op_scratch_slot(sop, op_idx, "splitkv_partial", f"__splitkv_o_{sop.op_id}", skv * b_d * q_d * hd * 4)
                lp_sid = _resolve_op_scratch_slot(sop, op_idx, "splitkv_lse", f"__splitkv_lse_{sop.op_id}", skv * b_d * q_d * 4)
                stage_bindings = (
                    (srcs[0], in_slots, [op_sid, lp_sid], []),
                    (srcs[1], [op_sid, lp_sid], out_slots, []),
                )
            elif len(srcs) == 2 and ("splitk_s2" in s1_kind or "reduce" in s1_kind):
                tp = getattr(sop, "tile_program", None)
                tcfg = dict(getattr(srcs[0], "tile_config", ()) or ())
                sk = max(1, int(tcfg.get("split_k", getattr(getattr(sop, "plan", None), "split_factor", 1))))
                p_bytes = max(16, int(getattr(tp, "batch", 1)) * sk * int(getattr(tp, "m", 1)) * int(getattr(tp, "n", 1)) * 4)
                p_sid = _resolve_op_scratch_slot(sop, op_idx, "splitk_partial", f"__splitk_partial_{sop.op_id}", p_bytes)
                stage_bindings = (
                    (srcs[0], in_slots, [p_sid], []),
                    (srcs[1], [p_sid], out_slots, []),
                )
            else:
                stage_bindings = tuple((k_src, in_slots, out_slots, []) for k_src in srcs)
            for k_src, s_in, s_out, s_ep_in in stage_bindings:
                grid = _infer_grid_for_kernel(k_src, sop, solved)
                k_args = _infer_kernel_args(k_src, sop, solved)
                pnames = tuple(getattr(k_src, "param_names", ()) or ())
                ptr_indices = [i for i, ct in enumerate(getattr(k_src, "param_ctypes", ())) if ct == "ptr"]
                if not ptr_indices:
                    ptr_indices = list(range(len(s_in) + len(s_out) + len(s_ep_in)))
                has_w_streams = self.packed_weights is not None and len(sop.in_edges) >= 2 and any(
                    pnames[pi].startswith("w_") for pi in ptr_indices if pi < len(pnames)
                )
                if has_w_streams:
                    w_edge = sop.in_edges[1]
                    pw_ent = getattr(self.packed_weights, "entries", {}).get(w_edge)
                    smap = {nm: (int(off), int(sz)) for nm, off, sz in getattr(pw_ent, "stream_offsets", ())} if pw_ent is not None else {}
                    w_sid = s_in[1]
                    in_sp_l: list[tuple[int, int]] = []
                    out_sp_l: list[tuple[int, int]] = []
                    in_cursor = 0
                    out_cursor = 0
                    for pi in ptr_indices:
                        pnm = pnames[pi] if pi < len(pnames) else ""
                        if pnm.startswith("w_") and pnm[2:] in smap:
                            soff, slen = smap[pnm[2:]]
                            st_slot = _ensure_slot(f"{w_edge}__stream__{pnm[2:]}", alias_base=w_sid, alias_off=soff)
                            slot_bytes[st_slot] = max(4, slen)
                            in_sp_l.append((st_slot, pi))
                            if in_cursor < 2:
                                in_cursor = 2
                        elif pnm in ("O", "Y", "partial", "out", "out_base", "out_carry_q", "out_carry_sc") and out_cursor < len(s_out):
                            out_sp_l.append((s_out[out_cursor], pi))
                            out_cursor += 1
                        elif in_cursor < len(s_in):
                            in_sp_l.append((s_in[in_cursor], pi))
                            in_cursor += 1
                        elif out_cursor < len(s_out):
                            out_sp_l.append((s_out[out_cursor], pi))
                            out_cursor += 1
                    in_sp = in_sp_l[:8]
                    out_sp = out_sp_l[:4]
                else:
                    in_sp = [(s, ptr_indices[i]) for i, s in enumerate(s_in[: min(8, len(ptr_indices))])]
                    rem_ptrs = ptr_indices[len(in_sp):]
                    out_sp = [(s, rem_ptrs[i]) for i, s in enumerate(s_out[: min(4, len(rem_ptrs))])]
                    if s_ep_in:
                        ep_ptrs = rem_ptrs[len(out_sp):]
                        for s, pi in zip(s_ep_in, ep_ptrs):
                            if len(in_sp) < 8:
                                in_sp.append((s, pi))
                descs.append(self._build_cu_func_op_desc(
                    k_src, grid=grid, args=k_args, in_slot_params=in_sp, out_slot_params=out_sp,
                    indirect_grid=ind, indirect_slot=ind_slot, predicate_slot=pred_slot, ragged_offsets_slot=rag_slot,
                ))

        if receipt is not None:
            receipt.verify_all_discharged()
        self.op_descs = tuple(descs)
        self.collective_bindings = tuple(coll_bindings)
        self.slot_names = tuple(slot_names)
        self.slot_bytes = tuple(slot_bytes)
        self.slot_alias_base = tuple(slot_alias_base)
        self.slot_alias_offset = tuple(slot_alias_offset)
        self.num_slots = len(slot_names)
        self.num_ops = self.fused_ops = len(descs)
        self.arena_bytes = sum(max(_ARENA_ALIGN_BYTES, _align_up(slot_bytes[s])) for s in range(self.num_io, self.num_slots) if slot_alias_base[s] < 0)

    def slot_index(self, name: str) -> int:
        try:
            return self.slot_names.index(name)
        except ValueError as exc:
            raise KeyError(f"Unknown CompiledSM120MeshGraph slot {name!r}") from exc

    def _build_cu_func_op_desc(
        self, kernel: Any, *, grid: tuple[int, int, int], args: Sequence[Any] = (),
        block: tuple[int, int, int] | None = None, smem_bytes: int | None = None,
        param_ctypes: Sequence[str] | None = None, in_slot_params: Sequence[tuple[int, int]] = (),
        out_slot_params: Sequence[tuple[int, int]] = (), shape_dims: Mapping[str, int] | None = None,
        launch_contract: Any = None, indirect_grid: IndirectGridSpec | None = None,
        indirect_slot: int = -1, predicate_slot: int = -1, ragged_offsets_slot: int = -1,
    ) -> Any:
        cu_func, ksrc, ckern = 0, None, None
        eff_block, eff_smem, eff_ctypes, eff_contract = block, smem_bytes, tuple(param_ctypes) if param_ctypes else None, launch_contract
        if isinstance(kernel, int) and not isinstance(kernel, bool):
            cu_func, kname = int(kernel), f"cu_func_0x{int(kernel):x}"
        elif hasattr(kernel, "function_handle") and hasattr(kernel, "source"):
            cu_func, ckern, s = int(kernel.function_handle), kernel, kernel.source
            kname, eff_block, eff_smem, eff_ctypes = str(s.kernel_name), eff_block or tuple(s.default_block), (int(s.smem_bytes) if eff_smem is None else eff_smem), eff_ctypes or tuple(s.param_ctypes)
            eff_contract = eff_contract or getattr(s, "launch_contract", None)
        elif hasattr(kernel, "cuda_source") and hasattr(kernel, "kernel_name"):
            ksrc, kname = kernel, str(kernel.kernel_name)
            eff_block = eff_block or tuple(kernel.default_block)
            eff_smem = int(kernel.smem_bytes) if eff_smem is None else eff_smem
            eff_ctypes = eff_ctypes or tuple(kernel.param_ctypes)
            eff_contract = eff_contract or getattr(kernel, "launch_contract", None)
        elif hasattr(kernel, "cubin") and hasattr(kernel, "param_layout"):
            ksrc, kname = kernel, str(kernel.name)
            eff_block = eff_block or tuple(kernel.required_block_dim or (128, 1, 1))
            eff_smem = int(getattr(kernel, "smem_bytes", 0)) if eff_smem is None else eff_smem
            eff_ctypes = eff_ctypes or tuple(_CUBIN_PARAM_CTYPE[p.kind] for p in kernel.param_layout.params)
            eff_contract = eff_contract or getattr(kernel, "launch_contract", None)
        else:
            raise TypeError(f"Unsupported kernel object for CUfunction op: {type(kernel).__name__}")

        if eff_block is None:
            raise ValueError(f"Kernel {kname!r} requires explicit block_dim")
        gx, gy, gz = int(grid[0]), int(grid[1]), int(grid[2])
        bx, by, bz = int(eff_block[0]), int(eff_block[1]), int(eff_block[2])
        smem = max(0, int(eff_smem or 0))
        packed = tuple(pack_kernel_args(eff_ctypes or ("u32",) * len(args), args, label=kname))
        if eff_contract is not None:
            eff_contract.validate_launch(block_dim=(bx, by, bz), smem_bytes=smem, shape_dims=shape_dims)

        n_p = len(packed)
        if n_p > SM120_CU_FUNC_MAX_PARAMS:
            raise ValueError(f"Kernel {kname!r} has {n_p} params > {SM120_CU_FUNC_MAX_PARAMS}")
        pptrs = (ctypes.c_void_p * n_p)(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in packed)) if n_p > 0 else None
        ld = Sm120CuFuncLaunchDesc(cu_func=cu_func, kernel_params=ctypes.addressof(pptrs) if pptrs else 0, grid_x=gx, grid_y=gy, grid_z=gz, block_x=bx, block_y=by, block_z=bz, smem_bytes=smem, _pad=0)
        self._cu_func_entries.append(_Sm120CuFuncEntry(kname, ld, packed, pptrs, (gx, gy, gz), (bx, by, bz), smem, indirect_grid, eff_contract, ksrc, ckern))
        flags = SM120_CU_FUNC_FLAG_BIND_SLOTS if (in_slot_params or out_slot_params) else 0
        u_fields = [
            ctypes.addressof(ld),
            _pack_cu_func_slot_map([p for _, p in in_slot_params], 8) if (in_slot_params or out_slot_params) else 0,
            _pack_cu_func_slot_map([p for _, p in out_slot_params], 4) if (in_slot_params or out_slot_params) else 0,
            n_p,
        ]
        if indirect_grid is not None:
            eff_ind_slot = indirect_slot if indirect_slot >= 0 else self.slot_index(indirect_grid.indirect_edge)
            eff_pred_slot = predicate_slot if predicate_slot >= 0 else (
                self.slot_index(indirect_grid.predicate_edge) if indirect_grid.predicate_edge else -1
            )
            eff_rag_slot = ragged_offsets_slot if ragged_offsets_slot >= 0 else (
                self.slot_index(indirect_grid.ragged_offsets_edge) if indirect_grid.ragged_offsets_edge else -1
            )
            flags |= SM120_CU_FUNC_FLAG_INDIRECT_GRID
            u_fields.extend([eff_ind_slot, int(indirect_grid.offset_bytes), eff_pred_slot, eff_rag_slot])
        return _make_op_desc(
            SM120_GRAPH_OP_CU_FUNCTION, flags=flags,
            in_slots=[int(s) for s, _ in in_slot_params], out_slots=[int(s) for s, _ in out_slot_params],
            u=u_fields,
        )

    def append_cu_function_op(
        self, kernel: Any, *, grid: tuple[int, int, int], args: Sequence[Any] = (),
        block: tuple[int, int, int] | None = None, smem_bytes: int | None = None,
        param_ctypes: Sequence[str] | None = None, in_slot_params: Sequence[tuple[int, int]] = (),
        out_slot_params: Sequence[tuple[int, int]] = (), shape_dims: Mapping[str, int] | None = None,
        launch_contract: Any = None, indirect_grid: IndirectGridSpec | None = None,
    ) -> int:
        desc = self._build_cu_func_op_desc(
            kernel, grid=grid, args=args, block=block, smem_bytes=smem_bytes, param_ctypes=param_ctypes,
            in_slot_params=in_slot_params, out_slot_params=out_slot_params, shape_dims=shape_dims,
            launch_contract=launch_contract, indirect_grid=indirect_grid,
        )
        self.op_descs = (*self.op_descs, desc)
        self.fused_ops = self.num_ops = len(self.op_descs)
        if self._handle != 0:
            self.close()
        return len(self.op_descs) - 1

    def _resolve_cu_func_entries(self, device: torch.device) -> None:
        dev_idx = 0 if device.index is None else int(device.index)
        for entry in self._cu_func_entries:
            if entry.launch_desc.cu_func != 0:
                continue
            src = entry.kernel_source
            if src is None:
                raise RuntimeError(f"CUfunction entry {entry.kernel_name!r} has null handle and no source")
            with torch.cuda.device(device):
                if hasattr(src, "cubin") and hasattr(src, "param_layout"):
                    drv = CudaDriverBinding()
                    drv.ensure_context(device=dev_idx)
                    mod_h, fn_h = drv.load_module_data(src.cubin, src.name, smem_bytes=entry.smem_bytes, use_ex=False)
                    entry.owned_cubin_module, entry.driver, entry.launch_desc.cu_func = int(mod_h), drv, int(fn_h)
                elif hasattr(src, "kernel_kind"):
                    from .sm120_tc_jit import get_default_sm120_tc_jit_cache
                    ck_tc = get_default_sm120_tc_jit_cache().get_or_compile(src, device=dev_idx)
                    entry.compiled_kernel, entry.launch_desc.cu_func = ck_tc, int(ck_tc.function_handle)
                else:
                    from .sm120_jit_codegen import get_default_sm120_jit_cache
                    ck_simt = get_default_sm120_jit_cache().get_or_compile(src, device=dev_idx)
                    entry.compiled_kernel, entry.launch_desc.cu_func = ck_simt, int(ck_simt.function_handle)

    def _prepare_peer_ipc_table(self, device: torch.device) -> tuple[tuple[int, ...], tuple[float, ...]]:
        """Enable P2P peer access and resolve peer IPC handles for world_size > 1."""
        if self.world_size <= 1:
            return self.aux_i64, self.aux_f32
        dev_idx = 0 if device.index is None else int(device.index)
        cudart = get_libcudart()
        peers = self.peer_device_ids or tuple(d for d in range(torch.cuda.device_count()) if d != dev_idx)
        for pdev in peers:
            if pdev == dev_idx or (dev_idx, pdev) in self._peer_access_enabled:
                continue
            can = ctypes.c_int(0)
            if cudart.cudaDeviceCanAccessPeer(ctypes.byref(can), int(dev_idx), int(pdev)) == CUDA_SUCCESS and can.value:
                rc = cudart.cudaDeviceEnablePeerAccess(int(pdev), 0)
                if rc == _CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
                    cudart.cudaGetLastError()
                elif rc != CUDA_SUCCESS:
                    check_cuda_rc(rc, f"cudaDeviceEnablePeerAccess({dev_idx}->{pdev})", lib=cudart)
                self._peer_access_enabled.add((dev_idx, pdev))

        resolved_ptrs: list[int] = []
        raw_handles: Sequence[Any] = (
            tuple(self.peer_ipc_handles.values())
            if isinstance(self.peer_ipc_handles, Mapping)
            else tuple(self.peer_ipc_handles or ())
        )
        if raw_handles and hasattr(cudart, "cudaIpcOpenMemHandle"):
            open_fn = cudart.cudaIpcOpenMemHandle
            open_fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char * _CUDA_IPC_HANDLE_BYTES, ctypes.c_uint]
            open_fn.restype = ctypes.c_int
            for h in raw_handles:
                if isinstance(h, (bytes, bytearray, memoryview)) and len(h) == _CUDA_IPC_HANDLE_BYTES:
                    dev_p = ctypes.c_void_p(0)
                    h_buf = (ctypes.c_char * _CUDA_IPC_HANDLE_BYTES).from_buffer_copy(bytes(h))
                    check_cuda_rc(open_fn(ctypes.byref(dev_p), h_buf, _CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS), "cudaIpcOpenMemHandle", lib=cudart)
                    ptr_i = int(dev_p.value or 0)
                    self._opened_ipc_ptrs.append(ptr_i)
                    resolved_ptrs.append(ptr_i)
                elif hasattr(h, "data_ptr"):
                    resolved_ptrs.append(int(h.data_ptr()))
                elif isinstance(h, int):
                    resolved_ptrs.append(int(h))
        elif raw_handles:
            for h in raw_handles:
                resolved_ptrs.append(int(h.data_ptr()) if hasattr(h, "data_ptr") else int(h))

        if isinstance(self.peer_ptrs, Mapping):
            resolved_ptrs.extend(int(v) for v in self.peer_ptrs.values())
        elif self.peer_ptrs is not None:
            resolved_ptrs.extend(int(v) for v in self.peer_ptrs)

        self._peer_dev_ptrs = resolved_ptrs
        if resolved_ptrs or peers:
            aux_i64 = (*self.aux_i64, self.world_size, self.rank, len(resolved_ptrs), *resolved_ptrs)
            return aux_i64, self.aux_f32
        return self.aux_i64, self.aux_f32

    def _ensure_native_handle(self, device: torch.device) -> None:
        if self._handle != 0 and self._device == device:
            return
        if self._handle != 0:
            self.close()
        self._resolve_cu_func_entries(device)
        lib = load_sm120_ops_lib()
        fa4_tbl = None
        if any(d.op_kind in (SM120_GRAPH_OP_TILE_PUBLISH, SM120_GRAPH_OP_TILE_AWAIT_FOLD) for d in self.op_descs):
            ep_lib = load_sm120_ep_ipc_lib()
            fa4_tbl = Sm120Fa4FnTable(
                tile_publish=int(ctypes.cast(ep_lib.sm120_tile_publish, ctypes.c_void_p).value or 0),
                tile_await_fold=int(ctypes.cast(ep_lib.sm120_tile_await_fold, ctypes.c_void_p).value or 0),
            )
        n_ops = len(self.op_descs)
        ops_arr = (Sm120OpDesc * max(1, n_ops))(*self.op_descs) if n_ops > 0 else None
        sb_arr = (ctypes.c_int64 * max(1, self.num_slots))(*self.slot_bytes) if self.num_slots > 0 else None
        ab_arr = (ctypes.c_int32 * max(1, self.num_slots))(*self.slot_alias_base) if self.num_slots > 0 else None
        ao_arr = (ctypes.c_int64 * max(1, self.num_slots))(*self.slot_alias_offset) if self.num_slots > 0 else None
        with torch.cuda.device(device):
            eff_aux_i64, eff_aux_f32 = self._prepare_peer_ipc_table(device)
            aux_i64_arr = (ctypes.c_int64 * len(eff_aux_i64))(*eff_aux_i64) if eff_aux_i64 else None
            aux_f32_arr = (ctypes.c_float * len(eff_aux_f32))(*eff_aux_f32) if eff_aux_f32 else None
            h = lib.sm120_graph_create(
                ctypes.byref(ops_arr) if ops_arr else None, n_ops,
                ctypes.byref(sb_arr) if sb_arr else None, self.num_slots, self.num_io,
                ctypes.byref(ab_arr) if ab_arr else None, ctypes.byref(ao_arr) if ao_arr else None,
                int(self.scratch_bytes), 1 if self.use_cuda_graph else 0,
                ctypes.byref(fa4_tbl) if fa4_tbl else None,
                ctypes.byref(aux_i64_arr) if aux_i64_arr else None, len(eff_aux_i64),
                ctypes.byref(aux_f32_arr) if aux_f32_arr else None, len(eff_aux_f32),
            )
        if not h:
            raise RuntimeError(f"sm120_graph_create failed (ops={n_ops}, slots={self.num_slots})")
        self._lib, self._handle, self._device = lib, int(h), device
        self._io_ptrs_buf = (ctypes.c_void_p * max(1, self.num_io))()
        self._device_params, self._out_bufs, self._out_views = [], [], []
        from .eager_guard import allow_compiler_frontend

        with allow_compiler_frontend("sm120_backend_buffer_alloc"):
            for sid, nm in self._io_param_slots:
                pt = self.param_tensors[nm]
                td = pt if (pt.device == device and pt.is_contiguous()) else pt.detach().to(device=device).contiguous()
                self._device_params.append((sid, td, int(td.data_ptr())))
                self._io_ptrs_buf[sid] = int(td.data_ptr())
            if self._shared_pt_slot >= 0:
                if self.shared_page_table_buf is None:
                    self.shared_page_table_buf = torch.zeros((int(self.slot_bytes[self._shared_pt_slot]),), dtype=torch.uint8, device=device)
                self._io_ptrs_buf[self._shared_pt_slot] = int(self.shared_page_table_buf.data_ptr())
            for sid, _nm, sh, dt in self._io_output_specs:
                if sid < len(self.user_ph_names) or any(psid == sid for psid, _ in self._io_param_slots):
                    self._out_bufs.append(torch.empty((0,), dtype=torch.uint8, device=device))
                    self._out_views.append(None)
                elif self.slot_alias_base[sid] >= 0 and self.shared_page_table_buf is not None:
                    off = self.slot_alias_offset[sid]
                    numel, eb = (math.prod(sh) if sh else 1), torch.empty((), dtype=dt).element_size()
                    raw = self.shared_page_table_buf.view(torch.uint8).reshape(-1)
                    self._out_bufs.append(torch.empty((0,), dtype=torch.uint8, device=device))
                    self._out_views.append(raw[off : off + numel * eb].view(dt).view(sh) if sh else raw[off : off + eb].view(dt).reshape(()))
                else:
                    numel, eb = (math.prod(sh) if sh else 1), torch.empty((), dtype=dt).element_size()
                    buf = torch.empty((max(self.slot_bytes[sid], numel * eb),), dtype=torch.uint8, device=device)
                    self._out_bufs.append(buf)
                    self._out_views.append(buf[: numel * eb].view(dt).view(sh) if sh else buf[:eb].view(dt).reshape(()))
                    self._io_ptrs_buf[sid] = int(buf.data_ptr())

    @property
    def is_cuda_graph_captured(self) -> bool:
        return bool(self._lib is not None and self._handle != 0 and self._lib.sm120_graph_is_captured(ctypes.c_void_p(self._handle)))

    def persistent_state_view(self, port_id: str, shape: Sequence[int] | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        _, off, sz = self._persistent_port_slots[port_id]
        dev = next((t.device for t in self.param_tensors.values() if t.is_cuda), torch.device("cuda"))
        if self.shared_page_table_buf is None:
            self._ensure_native_handle(dev)
        assert self.shared_page_table_buf is not None
        sh = tuple(int(x) for x in shape) if shape is not None else (sz,)
        dt = dtype or torch.bfloat16
        eb = torch.empty((), dtype=dt).element_size()
        flat = self.shared_page_table_buf.view(torch.uint8).reshape(-1)
        return flat[off : off + (math.prod(sh) if sh else 1) * eb].view(dt).view(sh)

    def capture(self, *sample_inputs: torch.Tensor) -> None:
        if not self.use_cuda_graph:
            self.use_cuda_graph = True
            self.close()
        _ = self(*sample_inputs)

    def __call__(self, *inputs: torch.Tensor) -> Any:
        if len(inputs) != len(self.user_ph_names):
            raise ValueError(f"Expected {len(self.user_ph_names)} inputs ({self.user_ph_names}), got {len(inputs)}")
        dev = inputs[0].device if inputs else (self.shared_page_table_buf.device if self.shared_page_table_buf is not None else torch.device("cuda"))
        if dev.type != "cuda":
            raise RuntimeError(f"CompiledSM120MeshGraph requires CUDA tensors; got {dev}")
        self._ensure_native_handle(dev)
        assert self._lib is not None and self._handle != 0
        keep: list[torch.Tensor] = []
        for i, t in enumerate(inputs):
            if not t.is_contiguous():
                t = t.contiguous()
                keep.append(t)
            self._io_ptrs_buf[i] = int(t.data_ptr())
        if self._shared_pt_slot >= 0 and self.shared_page_table_buf is not None:
            self._io_ptrs_buf[self._shared_pt_slot] = int(self.shared_page_table_buf.data_ptr())
        rc = self._lib.sm120_graph_run(ctypes.c_void_p(self._handle), ctypes.byref(self._io_ptrs_buf), self.num_io, ctypes.c_void_p(_current_cuda_stream_ptr(dev)))
        _ = keep
        check_cuda_rc(rc, "sm120_graph_run")
        outs = [
            inputs[sid].view(sh) if (sid < len(self.user_ph_names) and sh) else (inputs[sid] if sid < len(self.user_ph_names) else self._out_views[idx])
            for idx, (sid, _nm, sh, _dt) in enumerate(self._io_output_specs)
        ]
        return outs[0] if len(outs) == 1 else tuple(outs)

    def run_steps(self, step_inputs: Sequence[torch.Tensor | Sequence[torch.Tensor]]) -> Any:
        if not step_inputs:
            return None
        steps = [((s,) if isinstance(s, torch.Tensor) else tuple(s)) for s in step_inputs]
        first = steps[0]
        if not self.use_cuda_graph or len(steps) <= 1 or not self.user_ph_names:
            out: Any = None
            for args in steps:
                out = self(*args)
            return out
        dev = first[0].device
        self._ensure_native_handle(dev)
        assert self._lib is not None and self._handle != 0
        if len(self._step_stage_bufs) != len(self.user_ph_names):
            self._step_stage_bufs = [torch.empty((max(1, int(self.slot_bytes[i]), t.numel() * t.element_size()),), dtype=torch.uint8, device=dev) for i, t in enumerate(first)]
        if self._cu_memcpy_dtod_async is None:
            fn = CudaDriverBinding().lib.cuMemcpyDtoDAsync_v2
            fn.argtypes, fn.restype = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p], ctypes.c_int
            self._cu_memcpy_dtod_async = fn
        st_ptr = _current_cuda_stream_ptr(dev)
        stage_ptrs = [int(b.data_ptr()) for b in self._step_stage_bufs]
        for i, ptr in enumerate(stage_ptrs):
            self._io_ptrs_buf[i] = ptr
        for args in steps:
            for i, t in enumerate(args):
                if not t.is_contiguous():
                    raise RuntimeError("run_steps requires contiguous CUDA tensors")
                rc_cp = self._cu_memcpy_dtod_async(stage_ptrs[i], int(t.data_ptr()), int(t.numel() * t.element_size()), ctypes.c_void_p(st_ptr))
                if rc_cp != CUDA_SUCCESS:
                    raise RuntimeError(f"cuMemcpyDtoDAsync_v2 failed (CUresult={rc_cp})")
            check_cuda_rc(self._lib.sm120_graph_run(ctypes.c_void_p(self._handle), ctypes.byref(self._io_ptrs_buf), self.num_io, ctypes.c_void_p(st_ptr)), "sm120_graph_run")
        outs = [self._out_views[idx] for idx in range(len(self._io_output_specs))]
        return outs[0] if len(outs) == 1 else tuple(outs)

    def close(self) -> None:
        lib, handle = getattr(self, "_lib", None), getattr(self, "_handle", 0)
        if lib is not None and handle != 0:
            with contextlib.suppress(OSError, ctypes.ArgumentError):
                lib.sm120_graph_destroy(ctypes.c_void_p(handle))
        self._handle, self._device, self._io_ptrs_buf = 0, None, None
        for entry in getattr(self, "_cu_func_entries", ()):
            if entry.owned_cubin_module and entry.driver is not None:
                with contextlib.suppress(RuntimeError, OSError):
                    entry.driver.unload_module(entry.owned_cubin_module)
                entry.owned_cubin_module = 0
                if entry.kernel_source is not None:
                    entry.launch_desc.cu_func = 0
        opened_ipc = getattr(self, "_opened_ipc_ptrs", None)
        if opened_ipc:
            with contextlib.suppress(RuntimeError, OSError):
                cudart = get_libcudart()
                if hasattr(cudart, "cudaIpcCloseMemHandle"):
                    close_fn = cudart.cudaIpcCloseMemHandle
                    close_fn.argtypes, close_fn.restype = [ctypes.c_void_p], ctypes.c_int
                    for ptr_i in opened_ipc:
                        if ptr_i:
                            close_fn(ctypes.c_void_p(ptr_i))
            opened_ipc.clear()
        for attr in ("_device_params", "_out_bufs", "_step_stage_bufs", "_peer_dev_ptrs"):
            if hasattr(self, attr):
                getattr(self, attr).clear()

    def __del__(self) -> None:
        self.close()


__all__ = [
    "CompiledSM120MeshGraph",
    "SM120CollectiveBinding",
    "SM120SyncEventBinding",
    "UnsupportedMeshIROpError",
    "is_sm120_ops_backend_available",
    "load_sm120_fa4_lib",
    "load_sm120_ops_lib",
]
