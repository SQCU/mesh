# SPDX-License-Identifier: Apache-2.0
"""Pure SM120 CUDA-IPC / NVLink TransferEdge transport client.

Delegates all ABI POD structs and constants strictly to ``abi_schema.py`` and
all CUDA runtime FFI strictly to ``sm120_nvrtc_runtime.py``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

from .abi_schema import (
    SM120_TILE_CODEC_BF16,
    SM120_TILE_CODEC_HAD6_PK,
    SM120_TILE_CODEC_HAD8,
    SM120_TILE_CODEC_RAW_U8,
    SM120_TILE_FLAG_C2_DIAG_GAIN,
    SM120_TILE_FLAG_C2_LOCAL_LEFT,
    SM120_TILE_FLAG_LSE_BASE_E,
    SM120_TILE_FLAG_SKIP_FWHT,
    SM120_TILE_IDX_CONTIG,
    SM120_TILE_IDX_GATHER,
    SM120_TILE_IDX_SCATTER,
    SM120_TILE_MONOID_C0_ADD,
    SM120_TILE_MONOID_C0_MAX,
    SM120_TILE_MONOID_C0_MIN,
    SM120_TILE_MONOID_C1_ONLINE_LSE,
    SM120_TILE_MONOID_C1_ONLINE_SOFTMAX,
    SM120_TILE_MONOID_C1_WELFORD,
    SM120_TILE_MONOID_C2_AFFINE_SCAN,
    SM120_TILE_MONOID_OVERWRITE,
    Sm120NicRailVcPtrs,
    Sm120TileAwaitFoldDesc,
    Sm120TilePublishDesc,
    align_up_bytes,
    pack_sm120_tile_fold_op_flags,
    pack_sm120_tile_publish_op_flags,
    resolve_tile_wire_codec,
    wire_row_bytes,
)
from .algebra import ALG_C0_COMM
from .codec_algebra import (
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
from .compiled_plan import CompiledOpPlan, ScopedWorkspacePlan, WorkspaceSlotSpec, build_compiled_op_plan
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
from .sm120_nvrtc_runtime import CUDA_SUCCESS, check_cuda_rc, get_libcudart

_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704
_ARENA_ALIGN_BYTES = 256
_FLAG_STRIDE_BYTES = 128
_FLAGS_REGION_BYTES = 384
DEFAULT_MIN_COMPRESS_BYTES = 512 * 1024

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_P2P_LOCK = threading.Lock()
_P2P_ENABLED_DEVICES: set[tuple[int, int]] = set()


class EpIpcPlanError(NoFeasiblePlanError, ValueError):
    """Raised when an EP CUDA-IPC TransferEdge plan violates invariants."""


def _data_ptr(obj: Any) -> int:
    if obj is None:
        return 0
    return int(obj.data_ptr()) if hasattr(obj, "data_ptr") else int(obj)


def _stream_ptr(stream: Any) -> int:
    if stream is None:
        return 0
    return int(stream.cuda_stream) if hasattr(stream, "cuda_stream") else int(stream)


def _c_source_path() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "sm120_ep_ipc.cu"


def _candidate_lib_paths(lib_path: str | Path | None = None) -> tuple[Path, ...]:
    here = Path(__file__).resolve().parent
    cands: list[Path] = []
    if lib_path is not None:
        cands.append(Path(lib_path))
    if os.environ.get("SM120_EP_IPC_LIB"):
        cands.append(Path(os.environ["SM120_EP_IPC_LIB"]))
    cands.extend((here / "libsm120_ep_ipc.so", here / "csrc" / "libsm120_ep_ipc.so", Path("/usr/local/lib/libsm120_ep_ipc.so")))
    return tuple(cands)


def compile_sm120_ep_ipc_lib(output_path: str | Path | None = None, *, nvcc: str = "nvcc", arch: str = "sm_120a") -> Path:
    cu_path = _c_source_path()
    if not cu_path.is_file():
        raise FileNotFoundError(f"CUDA source not found: {cu_path}")
    nvcc_bin = shutil.which(nvcc)
    if nvcc_bin is None:
        raise RuntimeError(f"nvcc compiler {nvcc!r} not found in PATH")
    out = Path(output_path).resolve() if output_path is not None else Path(__file__).resolve().parent / "libsm120_ep_ipc.so"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run([nvcc_bin, "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(out)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    return out


def _bind_lib_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, i32, i64, u32, u64, rc = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int
    sigs = {
        "sm120_tile_publish": [vp, vp],
        "sm120_tile_await_fold": [vp, vp],
        "sm120_ep_ipc_compact_peer_mask": [vp, vp, vp, vp, i64, i32, i32, i32, vp],
        "sm120_nic_rail_create": [ctypes.c_int, u64, ctypes.c_int, vp, vp, vp, vp, u32, vp],
        "sm120_nic_rail_get_vc_ptrs": [vp, ctypes.c_int, vp],
        "sm120_nic_rail_set_vc_bytes": [vp, ctypes.c_int, u64],
        "sm120_nic_rail_bind_vc_rail": [vp, ctypes.c_int, ctypes.c_int],
        "sm120_nic_rail_publish_graph_op": [vp, vp],
        "sm120_nic_rail_await_fold_graph_op": [vp, vp],
        "sm120_nic_rail_destroy": [vp],
    }
    for sym, at in sigs.items():
        if hasattr(lib, sym):
            fn = getattr(lib, sym)
            fn.argtypes, fn.restype = at, rc
    return lib


def load_sm120_ep_ipc_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    cands = _candidate_lib_paths(lib_path)
    chosen = next((p.resolve() for p in cands if p.is_file()), None)
    if chosen is None:
        raise RuntimeError(f"Missing libsm120_ep_ipc.so; searched [{', '.join(str(p) for p in cands)}]")
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(chosen)
        if cached is None:
            cached = _bind_lib_symbols(ctypes.CDLL(str(chosen)))
            _LIB_CACHE[chosen] = cached
        return cached


def _enable_p2p_peer(src_dev: int, dst_dev: int) -> None:
    if src_dev == dst_dev:
        return
    key = (int(src_dev), int(dst_dev))
    with _P2P_LOCK:
        if key in _P2P_ENABLED_DEVICES:
            return
        try:
            lib = get_libcudart()
        except RuntimeError:
            return
        can = ctypes.c_int(0)
        if lib.cudaDeviceCanAccessPeer(ctypes.byref(can), int(src_dev), int(dst_dev)) != CUDA_SUCCESS or not can.value:
            return
        rc = lib.cudaDeviceEnablePeerAccess(int(dst_dev), 0)
        if rc == _CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
            lib.cudaGetLastError()
        elif rc != CUDA_SUCCESS:
            return
        _P2P_ENABLED_DEVICES.add(key)


@dataclass(frozen=True)
class Sm120TransferDescriptor:
    """Immutable TransferEdge CUDA-IPC / NVLink descriptor bound into a CUDA Graph."""

    edge_id: str
    src_rank: int
    dst_rank: int
    vc_id: int
    wire_codec: str = "bf16"
    monoid_op: int = SM120_TILE_MONOID_C0_ADD
    index_mode: int = SM120_TILE_IDX_CONTIG
    flags: int = 0

    def publish_op_flags(self, *, skip_fwht: bool = False, c2_diag_gain: bool = False) -> int:
        return pack_sm120_tile_publish_op_flags(
            wire_codec=self.wire_codec, index_mode=self.index_mode,
            skip_fwht=skip_fwht, c2_diag_gain=c2_diag_gain, base_flags=self.flags,
        )

    def fold_op_flags(
        self, *, lse_base_e: bool = False, skip_fwht: bool = False,
        c2_local_left: bool = False, c2_diag_gain: bool = False,
    ) -> int:
        return pack_sm120_tile_fold_op_flags(
            wire_codec=self.wire_codec, index_mode=self.index_mode, monoid_op=self.monoid_op,
            lse_base_e=lse_base_e, skip_fwht=skip_fwht, c2_local_left=c2_local_left,
            c2_diag_gain=c2_diag_gain, base_flags=self.flags,
        )


def launch_sm120_tile_publish(
    src: Any,
    peer_dst: Any,
    *,
    num_rows: int | None = None,
    row_elems: int | None = None,
    local_dst: Any = None,
    wire_codec: str | int = "bf16",
    index_mode: int = SM120_TILE_IDX_CONTIG,
    row_indices: Any = None,
    dev_row_count: Any = None,
    peer_count_dst: Any = None,
    src_row_limit: int | None = None,
    aux_src: Any = None,
    aux_local_dst: Any = None,
    aux_peer_dst: Any = None,
    aux_row_bytes: int = 0,
    vc_id: int = 0,
    skip_fwht: bool = False,
    c2_diag_gain: bool = False,
    flags: int = 0,
    dev_seq: Any = None,
    dev_done: Any = None,
    peer_flag: Any = None,
    stream: Any = None,
    lib_path: str | Path | None = None,
) -> None:
    """Launch ``sm120_tile_publish`` using ``abi_schema.Sm120TilePublishDesc``."""
    lib = load_sm120_ep_ipc_lib(lib_path)
    erows = int(src.shape[0]) if (num_rows is None and hasattr(src, "shape")) else int(num_rows or 1)
    ecols = (
        int(src.shape[-1]) if (row_elems is None and hasattr(src, "shape") and len(src.shape) >= 2)
        else int(row_elems or 1)
    )
    eff_flags = int(flags) | (SM120_TILE_FLAG_C2_DIAG_GAIN if c2_diag_gain else 0)
    if skip_fwht and not (eff_flags & SM120_TILE_FLAG_C2_DIAG_GAIN):
        eff_flags |= SM120_TILE_FLAG_SKIP_FWHT
    elif eff_flags & SM120_TILE_FLAG_C2_DIAG_GAIN:
        eff_flags &= ~SM120_TILE_FLAG_SKIP_FWHT

    pub = Sm120TilePublishDesc()
    pub.src = ctypes.c_void_p(_data_ptr(src))
    pub.local_dst = ctypes.c_void_p(_data_ptr(local_dst))
    pub.peer_dst = ctypes.c_void_p(_data_ptr(peer_dst))
    pub.num_rows = erows
    pub.row_elems = ecols
    pub.wire_codec = int(resolve_tile_wire_codec(wire_codec))
    pub.index_mode = int(index_mode)
    pub.row_indices = ctypes.c_void_p(_data_ptr(row_indices))
    pub.dev_row_count = ctypes.c_void_p(_data_ptr(dev_row_count))
    pub.peer_count_dst = ctypes.c_void_p(_data_ptr(peer_count_dst))
    pub.src_row_limit = erows if src_row_limit is None else int(src_row_limit)
    if aux_src is not None:
        pub.num_aux = 1
        pub.aux_src[0] = ctypes.c_void_p(_data_ptr(aux_src))
        pub.aux_local_dst[0] = ctypes.c_void_p(_data_ptr(aux_local_dst))
        pub.aux_peer_dst[0] = ctypes.c_void_p(_data_ptr(aux_peer_dst))
        if aux_row_bytes > 0:
            pub.aux_row_bytes[0] = int(aux_row_bytes)
        elif hasattr(aux_src, "numel") and hasattr(aux_src, "element_size"):
            n = int(aux_src.numel())
            pub.aux_row_bytes[0] = (n // max(1, erows) if int(index_mode) == SM120_TILE_IDX_GATHER else n) * int(aux_src.element_size())
    pub.vc_id = int(vc_id)
    pub.flags = eff_flags
    pub.dev_seq = ctypes.c_void_p(_data_ptr(dev_seq))
    pub.dev_done = ctypes.c_void_p(_data_ptr(dev_done))
    pub.peer_flag = ctypes.c_void_p(_data_ptr(peer_flag))
    check_cuda_rc(lib.sm120_tile_publish(ctypes.byref(pub), ctypes.c_void_p(_stream_ptr(stream))), "sm120_tile_publish")


def launch_sm120_tile_await_fold(
    out: Any,
    peer_src: Any,
    *,
    local_src: Any = None,
    local_aux: Any = None,
    peer_aux: Any = None,
    out_aux: Any = None,
    row_indices: Any = None,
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
    local_flag: Any = None,
    dev_seq: Any = None,
    stream: Any = None,
    lib_path: str | Path | None = None,
) -> None:
    """Launch ``sm120_tile_await_fold`` using ``abi_schema.Sm120TileAwaitFoldDesc``."""
    lib = load_sm120_ep_ipc_lib(lib_path)
    ref = local_src if local_src is not None else out
    erows = int(ref.shape[0]) if (num_rows is None and hasattr(ref, "shape")) else int(num_rows or 1)
    ecols = (
        int(ref.shape[-1]) if (row_elems is None and hasattr(ref, "shape") and len(ref.shape) >= 2)
        else int(row_elems or 1)
    )
    eff_flags = (
        int(flags)
        | (SM120_TILE_FLAG_LSE_BASE_E if lse_base_e else 0)
        | (SM120_TILE_FLAG_SKIP_FWHT if skip_fwht else 0)
        | (SM120_TILE_FLAG_C2_LOCAL_LEFT if c2_local_left else 0)
        | (SM120_TILE_FLAG_C2_DIAG_GAIN if c2_diag_gain else 0)
    )
    if (eff_flags & SM120_TILE_FLAG_C2_DIAG_GAIN) or int(monoid_op) in (SM120_TILE_MONOID_C0_MAX, SM120_TILE_MONOID_C0_MIN):
        eff_flags &= ~SM120_TILE_FLAG_SKIP_FWHT

    fold = Sm120TileAwaitFoldDesc()
    fold.out = ctypes.c_void_p(_data_ptr(out))
    fold.local_src = ctypes.c_void_p(_data_ptr(local_src))
    fold.peer_src = ctypes.c_void_p(_data_ptr(peer_src))
    fold.local_aux = ctypes.c_void_p(_data_ptr(local_aux))
    fold.peer_aux = ctypes.c_void_p(_data_ptr(peer_aux))
    fold.out_aux = ctypes.c_void_p(_data_ptr(out_aux))
    fold.row_indices = ctypes.c_void_p(_data_ptr(row_indices))
    fold.num_rows = erows
    fold.row_elems = ecols
    fold.wire_codec = int(resolve_tile_wire_codec(wire_codec))
    fold.index_mode = int(index_mode)
    fold.monoid_op = int(monoid_op)
    fold.flags = eff_flags
    fold.vc_id = int(vc_id)
    fold.local_flag = ctypes.c_void_p(_data_ptr(local_flag))
    fold.dev_seq = ctypes.c_void_p(_data_ptr(dev_seq))
    check_cuda_rc(lib.sm120_tile_await_fold(ctypes.byref(fold), ctypes.c_void_p(_stream_ptr(stream))), "sm120_tile_await_fold")


class Sm120NicRailTransport:
    """Thin ctypes facade for multi-rail NIC TransferEdge publish/await-fold ops."""

    def __init__(self, handle: ctypes.c_void_p, lib: ctypes.CDLL) -> None:
        self._handle = handle
        self._lib = lib

    @classmethod
    def create(
        cls, *, num_vcs: int, vc_bytes: int, num_rails: int,
        local_tx: Any, local_rx: Any, peer_rx: Any, peer_flags: Any, flags: int = 0, lib_path: str | Path | None = None,
    ) -> Sm120NicRailTransport:
        lib = load_sm120_ep_ipc_lib(lib_path)
        h = ctypes.c_void_p(0)
        rc = lib.sm120_nic_rail_create(
            int(num_vcs), int(vc_bytes), int(num_rails),
            ctypes.c_void_p(_data_ptr(local_tx)), ctypes.c_void_p(_data_ptr(local_rx)),
            ctypes.c_void_p(_data_ptr(peer_rx)), ctypes.c_void_p(_data_ptr(peer_flags)),
            int(flags), ctypes.byref(h),
        )
        check_cuda_rc(rc, "sm120_nic_rail_create")
        return cls(h, lib)

    def get_vc_ptrs(self, vc_id: int) -> Sm120NicRailVcPtrs:
        out = Sm120NicRailVcPtrs()
        check_cuda_rc(self._lib.sm120_nic_rail_get_vc_ptrs(self._handle, int(vc_id), ctypes.byref(out)), "sm120_nic_rail_get_vc_ptrs")
        return out

    def bind_vc_rail(self, vc_id: int, rail_idx: int) -> None:
        check_cuda_rc(self._lib.sm120_nic_rail_bind_vc_rail(self._handle, int(vc_id), int(rail_idx)), "sm120_nic_rail_bind_vc_rail")

    def set_vc_bytes(self, vc_id: int, nbytes: int) -> None:
        check_cuda_rc(self._lib.sm120_nic_rail_set_vc_bytes(self._handle, int(vc_id), int(nbytes)), "sm120_nic_rail_set_vc_bytes")

    def close(self) -> None:
        if self._handle.value:
            check_cuda_rc(self._lib.sm120_nic_rail_destroy(self._handle), "sm120_nic_rail_destroy")
            self._handle = ctypes.c_void_p(0)


def build_ep_ipc_compiled_plan(
    *, max_tokens: int = 8192, hidden_dim: int = 2816, topk: int = 8, ep_size: int = 2,
    wire_codec: str = "bf16", quant_dtype: str | None = "nvfp4", min_compress_bytes: int = DEFAULT_MIN_COMPRESS_BYTES,
    scope_id: str = "ep_ipc_p2p", stream_key: str = "moe", target: str = "sm120_rtx5090",
    profile_id: str = "sm120_act_wire_comm_v1", digest: str = "",
) -> CompiledOpPlan:
    """Build and verify an Entry-B CompiledOpPlan for EP=2 CUDA-IPC TransferEdge."""
    if ep_size != 2 or max_tokens <= 0 or hidden_dim <= 0 or topk <= 0 or min_compress_bytes < 0:
        raise EpIpcPlanError(f"Invalid EP-IPC geometry: ep={ep_size}, M={max_tokens}, H={hidden_dim}, topk={topk}")
    if quant_dtype not in ("nvfp4", "bf16", None) or (quant_dtype == "nvfp4" and (hidden_dim % 16) != 0):
        raise EpIpcPlanError(f"Unsupported quant_dtype={quant_dtype!r} for H={hidden_dim}")
    codec_enum = resolve_tile_wire_codec(wire_codec)
    has_scale = quant_dtype == "nvfp4"
    act_rb = hidden_dim // 2 if has_scale else hidden_dim * 2
    dispatch_bytes = (
        align_up_bytes(max_tokens * act_rb, _ARENA_ALIGN_BYTES)
        + align_up_bytes(max_tokens * topk * 4, _ARENA_ALIGN_BYTES)
        + align_up_bytes(max_tokens * topk * 8, _ARENA_ALIGN_BYTES)
        + (align_up_bytes(max_tokens * (hidden_dim // 16), _ARENA_ALIGN_BYTES) if has_scale else 0)
    )
    combine_bytes = align_up_bytes(max(max_tokens * hidden_dim * 2, max_tokens * wire_row_bytes(hidden_dim, codec_enum)), _ARENA_ALIGN_BYTES)
    off_d = 0
    off_c = align_up_bytes(dispatch_bytes, _ARENA_ALIGN_BYTES)
    off_f = align_up_bytes(off_c + combine_bytes, _ARENA_ALIGN_BYTES)
    total = align_up_bytes(off_f + _FLAGS_REGION_BYTES, _ARENA_ALIGN_BYTES)

    slots = (
        WorkspaceSlotSpec(0, off_d, dispatch_bytes, align=_ARENA_ALIGN_BYTES, value_names=("dispatch_buf",), mem_scope=MemScope.P2P_VISIBLE),
        WorkspaceSlotSpec(1, off_c, combine_bytes, align=_ARENA_ALIGN_BYTES, value_names=("combine_buf",), mem_scope=MemScope.P2P_VISIBLE),
        WorkspaceSlotSpec(2, off_f, _FLAGS_REGION_BYTES, align=_ARENA_ALIGN_BYTES, value_names=("flags_buf",), mem_scope=MemScope.P2P_VISIBLE),
    )
    escaped = ("a1q", "topk_weights", "topk_ids", "dispatched_a1q", "dispatched_topk_weights", "dispatched_topk_ids", "partial_out", "combined_out") + (("a1q_scale", "dispatched_scale") if has_scale else ())
    ws_plan = ScopedWorkspacePlan(scope_id=scope_id, stream_key=stream_key, capture_safe=True, total_bytes=total, slots=slots, escaped_values=escaped)

    act_shape = (max_tokens, hidden_dim // 2) if has_scale else (max_tokens, hidden_dim)
    act_codec = StorageCodec.NVFP4 if has_scale else StorageCodec.BF16
    values: dict[str, IRValue] = {
        "a1q": IRValue("a1q", act_shape, MG_DTYPE_BF16, max_tokens * act_rb, is_persistent=True, domain=DataDomain.WIRE_COMM, storage_codec=act_codec, mem_scope=MemScope.LOCAL_HBM),
        "topk_weights": IRValue("topk_weights", (max_tokens, topk), MG_DTYPE_F32, max_tokens * topk * 4, is_persistent=True, domain=DataDomain.ROUTER_ACT, mem_scope=MemScope.LOCAL_HBM),
        "topk_ids": IRValue("topk_ids", (max_tokens, topk), MG_DTYPE_I32, max_tokens * topk * 8, is_persistent=True, domain=DataDomain.ROUTER_ACT, mem_scope=MemScope.LOCAL_HBM),
        "dispatch_buf": IRValue("dispatch_buf", (dispatch_bytes,), MG_DTYPE_BF16, dispatch_bytes, buf_kind=MG_BUF_TRANSIENT, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.P2P_VISIBLE),
        "combine_buf": IRValue("combine_buf", (combine_bytes,), MG_DTYPE_BF16, combine_bytes, buf_kind=MG_BUF_TRANSIENT, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.P2P_VISIBLE),
        "flags_buf": IRValue("flags_buf", (_FLAGS_REGION_BYTES // 4,), MG_DTYPE_I32, _FLAGS_REGION_BYTES, buf_kind=MG_BUF_TRANSIENT, domain=DataDomain.ROUTER_ACT, mem_scope=MemScope.P2P_VISIBLE),
        "dispatched_a1q": IRValue("dispatched_a1q", act_shape, MG_DTYPE_BF16, max_tokens * act_rb, is_persistent=True, domain=DataDomain.WIRE_COMM, storage_codec=act_codec, mem_scope=MemScope.LOCAL_HBM),
        "dispatched_topk_weights": IRValue("dispatched_topk_weights", (max_tokens, topk), MG_DTYPE_F32, max_tokens * topk * 4, is_persistent=True, domain=DataDomain.ROUTER_ACT, mem_scope=MemScope.LOCAL_HBM),
        "dispatched_topk_ids": IRValue("dispatched_topk_ids", (max_tokens, topk), MG_DTYPE_I32, max_tokens * topk * 8, is_persistent=True, domain=DataDomain.ROUTER_ACT, mem_scope=MemScope.LOCAL_HBM),
        "partial_out": IRValue("partial_out", (max_tokens, hidden_dim), MG_DTYPE_BF16, max_tokens * hidden_dim * 2, is_persistent=True, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.LOCAL_HBM),
        "combined_out": IRValue("combined_out", (max_tokens, hidden_dim), MG_DTYPE_BF16, max_tokens * hidden_dim * 2, is_persistent=True, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.LOCAL_HBM),
    }
    d_in, d_out = ["a1q", "topk_weights", "topk_ids"], ["dispatched_a1q", "dispatched_topk_weights", "dispatched_topk_ids"]
    if has_scale:
        values["a1q_scale"] = IRValue("a1q_scale", (max_tokens, hidden_dim // 16), MG_DTYPE_BF16, max_tokens * (hidden_dim // 16), is_persistent=True, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.LOCAL_HBM)
        values["dispatched_scale"] = IRValue("dispatched_scale", (max_tokens, hidden_dim // 16), MG_DTYPE_BF16, max_tokens * (hidden_dim // 16), is_persistent=True, domain=DataDomain.WIRE_COMM, mem_scope=MemScope.LOCAL_HBM)
        d_in.append("a1q_scale")
        d_out.append("dispatched_scale")

    is_bf16 = int(codec_enum) == SM120_TILE_CODEC_BF16
    numerics = NumericsContract.BIT_EXACT if is_bf16 else NumericsContract.APPROX_VARIANT
    sync_cert = {"uniform_barrier_ok": True, "rank_pairing_ok": True, "sync_mode": "device_monotonic_epoch", "retire_verified": True, "comm_group": "ep_ipc_p2p", "scope": "system_ptx_release_acquire"}
    w_disp = EquivalenceWitness("ep_ipc_dispatch_identity", "identity", NumericsContract.BIT_EXACT, "ep_ipc_dispatch")
    w_comb = EquivalenceWitness("ep_ipc_combine_codec", "identity" if is_bf16 else "had_wire_quant", numerics, "ep_ipc_combine")

    n_disp = IRNode(
        kind=MG_OP_ACT_WIRE_CODEC, mg_dtype=MG_DTYPE_BF16, inputs=d_in, outputs=d_out, u=[max_tokens, hidden_dim, topk, ep_size, 0, 0, 0, 0],
        effects=EffectSpec(reads=tuple(d_in), writes=tuple(d_out), mutates=("dispatch_buf", "flags_buf"), collective=CollectiveEffect("ep_ipc_dispatch", ALG_C0_COMM, 0, (0, 1), "ep_ipc_p2p", len(d_in), "device_monotonic_epoch")),
        numerics=NumericsContract.BIT_EXACT, attrs={"codec_id": "bf16", "exec_codomain": int(ExecCodomain.MPP_F16), "comm_group": "ep_ipc_p2p", "ep_size": ep_size},
    )
    n_comb = IRNode(
        kind=MG_OP_ALLREDUCE, mg_dtype=MG_DTYPE_BF16, inputs=["partial_out"], outputs=["combined_out"], u=[max_tokens, hidden_dim, ep_size, 0, 0, 0, 0, 0],
        effects=EffectSpec(reads=("partial_out",), writes=("combined_out",), mutates=("combine_buf", "flags_buf"), collective=CollectiveEffect("ep_ipc_combine", ALG_C0_COMM, 0, (0, 1), "ep_ipc_p2p", 1, "device_monotonic_epoch")),
        numerics=numerics, attrs={"codec_id": str(wire_codec), "exec_codomain": int(ExecCodomain.MPP_F16), "comm_group": "ep_ipc_p2p", "ep_size": ep_size},
    )
    certs = (
        LoweringCertificate(node_idx=0, witnesses=(w_disp,), uniform_barrier_ok=True, p2p_sync_cert=dict(sync_cert), alignment_ok=True, workspace_scope_id=scope_id),
        LoweringCertificate(node_idx=1, witnesses=(w_comb,), uniform_barrier_ok=True, p2p_sync_cert=dict(sync_cert), alignment_ok=True, workspace_scope_id=scope_id),
    )
    return build_compiled_op_plan(
        op_kind="ep_ipc_p2p_all2all", target=target, contract=WorkloadContract(numerics=numerics, mandatory_features=("cudagraph",)),
        profile_id=profile_id, ir_graph=MeshIRGraph(nodes=[n_disp, n_comb], values=values), workspace_plan=ws_plan,
        witnesses=(w_disp, w_comb), digest=digest or f"ep{ep_size}_ipc_{wire_codec}_m{max_tokens}_h{hidden_dim}", certificates=certs,
    )


__all__ = [
    "DEFAULT_MIN_COMPRESS_BYTES",
    "EpIpcPlanError",
    "SM120_TILE_CODEC_BF16",
    "SM120_TILE_CODEC_HAD6_PK",
    "SM120_TILE_CODEC_HAD8",
    "SM120_TILE_CODEC_RAW_U8",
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
    "Sm120NicRailTransport",
    "Sm120TransferDescriptor",
    "build_ep_ipc_compiled_plan",
    "compile_sm120_ep_ipc_lib",
    "launch_sm120_tile_await_fold",
    "launch_sm120_tile_publish",
    "load_sm120_ep_ipc_lib",
]
