# SPDX-License-Identifier: Apache-2.0
"""Pure Branchless Flat Metal 4 Executor over ``SolvedTileGraph``.

Executes pre-solved graphs through ONE ``MTLCommandBuffer`` per step with
``MTLSharedEvent``, ``dispatch_indirect`` (``IndirectGridSpec``), ``TransferEdge``,
``ArtifactCache``, and ``metal_ffi``. Zero planning, zero heuristics, zero re-solving.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import struct
import threading
from typing import Any, Iterator

import torch

from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL
from .artifact_cache import ArtifactCache, ArtifactKey, sha256_hex
from .basis_gauge_types import (
    SyncDomainKind,
    SyncEdge,
    SyncTypestateError,
    check_tile_transfer_edge,
    verify_solved_sync_edges,
)
from .codec_algebra import CodecExpr
from .fabric_flow_ir import (
    WIRE_CODEC_BF16,
    WIRE_CODEC_HAD6_PK,
    WIRE_CODEC_HAD8,
    WIRE_CODEC_HAD8_GATHER,
    WIRE_CODEC_RAW_U8,
    MemorySpace,
    Placement,
    TileTransferEdge,
    WireCodecSpec,
)
from .graph_lowering_dp import (
    EdgeReprState,
    SolvedTileEdge,
    SolvedTileGraph,
    SolvedTileOp,
    compile_to_solved_tile_graph,
)
from .solver_ledger import SCOPE_EXECUTION_BACKEND
from .hardware_model import M5_MAX_NODE, NodeArch
from .solver_dispatch import (
    IndirectGridSpec,
    LoweredDispatchArtifact,
    LoweredSolvedGraph,
    extract_indirect_grid_spec,
    lower_solved_tile_graph,
)
from .tile_monoid_ir import ContractNode, LoweringISA, ParetoTilePlan, TileMonoidProgram
from .wave_arena_ir import CooperativePageTablePlan, PersistentStatePort

_FFI_LOCK = threading.Lock()
_DYLIB_CACHE: dict[Path, ctypes.CDLL] = {}
_FRAMEWORK_CACHE: dict[str, ctypes.CDLL] = {}
_APPLE_FW = {
    "libobjc.A.dylib": "/usr/lib/libobjc.A.dylib", "objc": "/usr/lib/libobjc.A.dylib",
    "libSystem.B.dylib": "/usr/lib/libSystem.B.dylib", "System": "/usr/lib/libSystem.B.dylib",
}


def load_apple_framework(name: str) -> ctypes.CDLL:
    n = name.strip()
    path = _APPLE_FW.get(n) or (n if n.startswith("/") else (f"/usr/lib/{n}" if n.endswith(".dylib") else f"/System/Library/Frameworks/{n.removesuffix('.framework')}.framework/{n.removesuffix('.framework')}"))
    with _FFI_LOCK:
        if path not in _FRAMEWORK_CACHE:
            _FRAMEWORK_CACHE[path] = ctypes.CDLL(path)
        return _FRAMEWORK_CACHE[path]


def load_metal_dylib(env_var: str, filenames: Sequence[str], *, extra_dirs: Sequence[Path] = ()) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[2]
    dirs = [*map(Path, extra_dirs), root / "rdma" / ".build", root / "rdma", root / "compiler" / "mesh_compiler" / "csrc", Path("/usr/local/mesh/lib")]
    cands: list[Path] = []
    if env_var and (raw := os.environ.get(env_var, "").strip()):
        ep = Path(raw).expanduser()
        if ep.is_file():
            cands.append(ep)
        elif ep.is_dir():
            cands.extend(ep / fn for fn in filenames)
    cands.extend(Path(fn).expanduser() for fn in filenames if Path(fn).expanduser().is_absolute())
    cands.extend(d.expanduser() / fn for d in dirs for fn in filenames if not Path(fn).is_absolute())
    chosen = next((c.resolve() for c in cands if c.is_file()), None)
    if chosen is None:
        raise FileNotFoundError(f"Could not locate Metal dylib [{', '.join(filenames)}] (env={env_var!r})")
    with _FFI_LOCK:
        if chosen not in _DYLIB_CACHE:
            _DYLIB_CACHE[chosen] = ctypes.CDLL(str(chosen))
        return _DYLIB_CACHE[chosen]

_MTL_RESOURCE_STORAGE_MODE_SHARED = 0
_MTL_CMD_BUF_STATUS_COMPLETED = 4
_MTL_CMD_BUF_STATUS_ERROR = 5
_ARENA_ALIGN_BYTES = 256


# ============================================================================
# 1. Native Metal 4 ctypes + libobjc.A.dylib Runtime (via metal_ffi)
# ============================================================================


class MTLSize(ctypes.Structure):
    _fields_ = (("width", ctypes.c_uint64), ("height", ctypes.c_uint64), ("depth", ctypes.c_uint64))


class MTLDispatchThreadgroupsIndirectArguments(ctypes.Structure):
    _fields_ = (
        ("threadgroups_per_grid_x", ctypes.c_uint32),
        ("threadgroups_per_grid_y", ctypes.c_uint32),
        ("threadgroups_per_grid_z", ctypes.c_uint32),
    )


_MTL_INDIRECT_ARGS_BYTES = ctypes.sizeof(MTLDispatchThreadgroupsIndirectArguments)


class _ObjCRuntime:
    """Typed ARM64-safe ``objc_msgSend`` bindings via ``metal_ffi``."""

    _instance: _ObjCRuntime | None = None

    def __init__(self) -> None:
        objc = load_apple_framework("libobjc.A.dylib")
        sys_lib = load_apple_framework("libSystem.B.dylib")
        metal = load_apple_framework("Metal")
        load_apple_framework("Foundation")

        self._objc_getClass = objc.objc_getClass
        self._objc_getClass.argtypes, self._objc_getClass.restype = [ctypes.c_char_p], ctypes.c_void_p
        self._sel_registerName = objc.sel_registerName
        self._sel_registerName.argtypes, self._sel_registerName.restype = [ctypes.c_char_p], ctypes.c_void_p
        self._pool_push = objc.objc_autoreleasePoolPush
        self._pool_push.argtypes, self._pool_push.restype = [], ctypes.c_void_p
        self._pool_pop = objc.objc_autoreleasePoolPop
        self._pool_pop.argtypes, self._pool_pop.restype = [ctypes.c_void_p], None
        self._dd_create = sys_lib.dispatch_data_create
        self._dd_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        self._dd_create.restype = ctypes.c_void_p
        self._dd_release = sys_lib.dispatch_release
        self._dd_release.argtypes, self._dd_release.restype = [ctypes.c_void_p], None
        self._mtl_default_dev = metal.MTLCreateSystemDefaultDevice
        self._mtl_default_dev.argtypes, self._mtl_default_dev.restype = [], ctypes.c_void_p

        addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        if not addr:
            raise RuntimeError("Failed to resolve objc_msgSend")
        vp, u64, cstr = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p
        self.msg_void = ctypes.CFUNCTYPE(None, vp, vp)(addr)
        self.msg_ptr = ctypes.CFUNCTYPE(vp, vp, vp)(addr)
        self.msg_u64 = ctypes.CFUNCTYPE(u64, vp, vp)(addr)
        self.msg_cstr = ctypes.CFUNCTYPE(cstr, vp, vp)(addr)
        self.msg_ptr_cstr = ctypes.CFUNCTYPE(vp, vp, vp, cstr)(addr)
        self.msg_ptr_u64_u64 = ctypes.CFUNCTYPE(vp, vp, vp, u64, u64)(addr)
        self.msg_ptr_ptr_u64_u64_ptr = ctypes.CFUNCTYPE(vp, vp, vp, vp, u64, u64, vp)(addr)
        self.msg_ptr_ptr = ctypes.CFUNCTYPE(vp, vp, vp, vp)(addr)
        self.msg_ptr_ptr_outptr = ctypes.CFUNCTYPE(vp, vp, vp, vp, ctypes.POINTER(vp))(addr)
        self.msg_void_ptr = ctypes.CFUNCTYPE(None, vp, vp, vp)(addr)
        self.msg_void_ptr_u64 = ctypes.CFUNCTYPE(None, vp, vp, vp, u64)(addr)
        self.msg_void_ptr_u64_u64 = ctypes.CFUNCTYPE(None, vp, vp, vp, u64, u64)(addr)
        self.msg_void_size_size = ctypes.CFUNCTYPE(None, vp, vp, MTLSize, MTLSize)(addr)
        self.msg_void_ptr_u64_size = ctypes.CFUNCTYPE(None, vp, vp, vp, u64, MTLSize)(addr)
        self.msg_void_blit = ctypes.CFUNCTYPE(None, vp, vp, vp, u64, vp, u64, u64)(addr)

        self._sels: dict[bytes, int] = {}
        self.cls_nsstring = int(self._objc_getClass(b"NSString") or 0)

    @classmethod
    def get(cls) -> _ObjCRuntime:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def sel(self, name: bytes) -> int:
        s = self._sels.get(name)
        if s is None:
            s = int(self._sel_registerName(name) or 0)
            self._sels[name] = s
        return s

    def release(self, h: int) -> None:
        if h:
            self.msg_void(h, self.sel(b"release"))

    def make_nsstring(self, text: str) -> int:
        obj = int(self.msg_ptr(self.cls_nsstring, self.sel(b"alloc")) or 0)
        return int(self.msg_ptr_cstr(obj, self.sel(b"initWithUTF8String:"), text.encode("utf-8")) or 0)

    def nsstring_to_str(self, ptr: int) -> str:
        raw = self.msg_cstr(ptr, self.sel(b"UTF8String")) if ptr else None
        return raw.decode("utf-8", errors="replace") if raw else ""

    def nserror_to_str(self, err: int) -> str:
        if not err:
            return "unknown Metal error"
        return self.nsstring_to_str(int(self.msg_ptr(err, self.sel(b"localizedDescription")) or 0)) or "unknown Metal error"

    @contextmanager
    def autorelease_pool(self) -> Iterator[None]:
        pool = int(self._pool_push() or 0)
        try:
            yield
        finally:
            if pool:
                self._pool_pop(pool)

    def create_dispatch_data(self, data: bytes) -> int:
        buf = ctypes.create_string_buffer(data, len(data))
        return int(self._dd_create(ctypes.cast(buf, ctypes.c_void_p), len(data), None, None) or 0)

    def release_dispatch_data(self, h: int) -> None:
        if h:
            self._dd_release(h)

    def create_default_device(self) -> int:
        return int(self._mtl_default_dev() or 0)


@contextmanager
def _fe_ctx(reason: str) -> Iterator[None]:
    from .eager_guard import allow_compiler_frontend

    with allow_compiler_frontend(reason):
        yield


_MESH_PAGE_BYTES = 4096
_MTL_PAGE_ALIGN_BYTES = 16384
_MESH0_EXTENT_SHIFT = 18
_MESH0_EXTENT_PAGES = 1 << _MESH0_EXTENT_SHIFT
_MESH0_EXTENT_MASK = _MESH0_EXTENT_PAGES - 1


class _MeshCtx(ctypes.Structure):
    _fields_ = (("M", ctypes.c_void_p), ("len", ctypes.c_size_t), ("fd", ctypes.c_int))


class _Mesh0Allocator:
    """Zero-escape `/mesh0` physical page-table allocator backed by ``libmesh.dylib``."""

    def __init__(self, lib: ctypes.CDLL, ctx: _MeshCtx) -> None:
        self._lib = lib
        self._ctx = ctx
        self._attached = True

    @classmethod
    def try_attach(cls) -> _Mesh0Allocator | None:
        try:
            lib = load_metal_dylib("MESH_LIB", ("libmesh.dylib",))
        except (FileNotFoundError, OSError):
            return None
        vp, u32 = ctypes.c_void_p, ctypes.c_uint32
        lib.mesh_attach.argtypes, lib.mesh_attach.restype = [ctypes.POINTER(_MeshCtx)], ctypes.c_int
        lib.mesh_detach.argtypes, lib.mesh_detach.restype = [ctypes.POINTER(_MeshCtx)], ctypes.c_int
        lib.mesh_alloc_contiguous_defrag.argtypes = [ctypes.POINTER(_MeshCtx), u32, u32, ctypes.POINTER(u32), ctypes.POINTER(vp)]
        lib.mesh_alloc_contiguous_defrag.restype = ctypes.c_int
        lib.mesh_defrag_gather.argtypes = [ctypes.POINTER(_MeshCtx), ctypes.POINTER(u32), u32, ctypes.POINTER(u32), ctypes.POINTER(vp)]
        lib.mesh_defrag_gather.restype = ctypes.c_int
        lib.mesh_release_run.argtypes, lib.mesh_release_run.restype = [ctypes.POINTER(_MeshCtx), u32, u32], None
        ctx = _MeshCtx()
        if int(lib.mesh_attach(ctypes.byref(ctx))) != 0 or not ctx.M:
            return None
        return cls(lib, ctx)

    def alloc_aligned(self, nbytes: int) -> tuple[int, int, int, int]:
        if not self._attached:
            raise RuntimeError("/mesh0 allocator has been detached")
        alloc_bytes = ((max(_MTL_PAGE_ALIGN_BYTES, int(nbytes)) + _MTL_PAGE_ALIGN_BYTES - 1) // _MTL_PAGE_ALIGN_BYTES) * _MTL_PAGE_ALIGN_BYTES
        npages = alloc_bytes // _MESH_PAGE_BYTES
        base_page = ctypes.c_uint32(0)
        base_ptr = ctypes.c_void_p(0)
        rc = int(self._lib.mesh_alloc_contiguous_defrag(ctypes.byref(self._ctx), npages, 4, ctypes.byref(base_page), ctypes.byref(base_ptr)))
        if rc != 0 or not base_ptr.value:
            raise MemoryError(f"/mesh0 contiguous defrag allocation failed ({npages} pages, rc={rc}); refusing outside-/mesh0 escape")
        return int(base_ptr.value), alloc_bytes, int(base_page.value), npages

    def defrag_gather(self, src_pages: Sequence[int]) -> tuple[int, int, int, int]:
        if not self._attached:
            raise RuntimeError("/mesh0 allocator has been detached")
        cnt = len(src_pages)
        if cnt == 0:
            raise ValueError("defrag_gather requires at least one source page")
        arr = (ctypes.c_uint32 * cnt)(*(int(p) for p in src_pages))
        base_page = ctypes.c_uint32(0)
        base_ptr = ctypes.c_void_p(0)
        rc = int(self._lib.mesh_defrag_gather(ctypes.byref(self._ctx), arr, cnt, ctypes.byref(base_page), ctypes.byref(base_ptr)))
        if rc != 0 or not base_ptr.value:
            raise MemoryError(f"/mesh0 defrag_gather failed ({cnt} pages, rc={rc})")
        return int(base_ptr.value), cnt * _MESH_PAGE_BYTES, int(base_page.value), cnt

    def release_run(self, base_page: int, npages: int) -> None:
        if self._attached and npages > 0:
            self._lib.mesh_release_run(ctypes.byref(self._ctx), int(base_page), int(npages))

    def close(self) -> None:
        if self._attached:
            self._lib.mesh_detach(ctypes.byref(self._ctx))
            self._attached = False


class MetalBuffer:
    """Unified-memory ``MTLResourceStorageModeShared`` wrapper over ``id<MTLBuffer>`` (``/mesh0`` zero-copy when attached)."""

    def __init__(
        self,
        handle: int,
        nbytes: int,
        ptr: int,
        *,
        base_offset: int = 0,
        owns_handle: bool = True,
        mesh0_owner: tuple[_Mesh0Allocator, int, int] | None = None,
    ) -> None:
        self._rt = _ObjCRuntime.get()
        self._handle, self.nbytes, self.ptr = int(handle), int(nbytes), int(ptr)
        self.base_offset = int(base_offset)
        self._owns_handle = bool(owns_handle)
        self._mesh0_owner = mesh0_owner

    @property
    def gpu_address(self) -> int:
        return int(self._rt.msg_u64(self.handle, self._rt.sel(b"gpuAddress"))) + self.base_offset

    @property
    def is_mesh0_backed(self) -> bool:
        return self._mesh0_owner is not None

    @property
    def mesh0_base_page(self) -> int | None:
        return self._mesh0_owner[1] if self._mesh0_owner is not None else None

    @property
    def handle(self) -> int:
        if not self._handle:
            raise RuntimeError("MetalBuffer has been closed")
        return self._handle

    def copy_from_bytes(self, data: bytes | bytearray | memoryview, offset: int = 0) -> None:
        raw = bytes(data) if not isinstance(data, bytes) else data
        if offset < 0 or offset + len(raw) > self.nbytes:
            raise ValueError(f"copy_from_bytes [{offset}, {offset + len(raw)}) exceeds {self.nbytes}")
        if raw:
            ctypes.memmove(self.ptr + int(offset), raw, len(raw))

    def copy_from_tensor(self, tensor: torch.Tensor, offset: int = 0) -> None:
        if tensor.device.type != "cpu":
            raise RuntimeError(f"MetalBuffer expects CPU unified-memory tensors; got {tensor.device}")
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        nbytes = int(src.numel() * src.element_size())
        if offset < 0 or offset + nbytes > self.nbytes:
            raise ValueError(f"copy_from_tensor [{offset}, {offset + nbytes}) exceeds {self.nbytes}")
        if nbytes > 0:
            ctypes.memmove(self.ptr + int(offset), int(src.data_ptr()), nbytes)

    def to_bytes(self, offset: int = 0, nbytes: int | None = None) -> bytes:
        count = (self.nbytes - int(offset)) if nbytes is None else int(nbytes)
        if offset < 0 or count < 0 or offset + count > self.nbytes:
            raise ValueError(f"to_bytes [{offset}, {offset + count}) exceeds {self.nbytes}")
        return ctypes.string_at(self.ptr + int(offset), count) if count > 0 else b""

    def as_tensor(self, shape: Sequence[int], dtype: torch.dtype, offset: int = 0) -> torch.Tensor:
        sh = tuple(int(d) for d in shape)
        byte_len = (math.prod(sh) if sh else 1) * _torch_dtype_nbytes(dtype)
        if offset < 0 or offset + byte_len > self.nbytes:
            raise ValueError(f"as_tensor [{offset}, {offset + byte_len}) exceeds {self.nbytes}")
        mem = memoryview((ctypes.c_ubyte * max(1, byte_len)).from_address(self.ptr + int(offset)))
        with _fe_ctx("metal_buffer_as_tensor"):
            v = torch.frombuffer(mem, dtype=torch.uint8)[:byte_len].view(dtype)
            return v.view(sh) if sh else v.reshape(())

    def close(self) -> None:
        if self._handle:
            if self._owns_handle:
                self._rt.release(self._handle)
            self._handle = self.ptr = 0
        if self._mesh0_owner is not None:
            alloc, base_page, npages = self._mesh0_owner
            self._mesh0_owner = None
            alloc.release_run(base_page, npages)

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


class MetalSharedEvent:
    """Thin ``id<MTLSharedEvent>`` wrapper for zero-stall cross-queue / RDMA sync."""

    def __init__(self, handle: int) -> None:
        self._rt = _ObjCRuntime.get()
        self._handle = int(handle)

    @property
    def handle(self) -> int:
        if not self._handle:
            raise RuntimeError("MetalSharedEvent has been closed")
        return self._handle

    @property
    def signaled_value(self) -> int:
        return int(self._rt.msg_u64(self.handle, self._rt.sel(b"signaledValue")))

    def close(self) -> None:
        if self._handle:
            self._rt.release(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


class MetalPipeline:
    """Compiled ``id<MTLComputePipelineState>`` wrapper."""

    def __init__(self, handle: int, kernel_name: str, max_threads_per_tg: int, simd_width: int) -> None:
        self._rt = _ObjCRuntime.get()
        self._handle, self.kernel_name = int(handle), kernel_name
        self.max_threads_per_tg, self.simd_width = int(max_threads_per_tg), int(simd_width)

    @property
    def handle(self) -> int:
        if not self._handle:
            raise RuntimeError(f"MetalPipeline {self.kernel_name!r} has been closed")
        return self._handle

    def close(self) -> None:
        if self._handle:
            self._rt.release(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


class MetalPendingCommandBuffer:
    """In-flight asynchronously committed ``id<MTLCommandBuffer>`` handle."""

    def __init__(self, cmd_buf: int, signal_value: int = 0) -> None:
        self._rt = _ObjCRuntime.get()
        self._cmd_buf = int(cmd_buf)
        self.signal_value = int(signal_value)
        self._done = False

    def wait(self) -> None:
        if self._done:
            return
        try:
            self._rt.msg_void(self._cmd_buf, self._rt.sel(b"waitUntilCompleted"))
            status = int(self._rt.msg_u64(self._cmd_buf, self._rt.sel(b"status")))
            if status == _MTL_CMD_BUF_STATUS_ERROR or status != _MTL_CMD_BUF_STATUS_COMPLETED:
                err = int(self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"error")) or 0)
                raise RuntimeError(f"Metal command buffer failed (status={status}): {self._rt.nserror_to_str(err)}")
        finally:
            self._done = True
            if self._cmd_buf:
                self._rt.release(self._cmd_buf)
                self._cmd_buf = 0

    def __del__(self) -> None:
        if self._cmd_buf:
            try:
                self._rt.release(self._cmd_buf)
                self._cmd_buf = 0
            except (OSError, RuntimeError, AttributeError):
                pass


class MetalCommandEncoder:
    """Single-``MTLCommandBuffer`` compute + blit + ``MTLSharedEvent`` encoder."""

    def __init__(self, device: MetalDevice, *, resident_resources: tuple[Any, int] | None = None) -> None:
        self._rt = _ObjCRuntime.get()
        self._pool = int(self._rt._pool_push() or 0)
        self._cmd_buf = int(self._rt.msg_ptr(device.queue_handle, self._rt.sel(b"commandBuffer")) or 0)
        if not self._cmd_buf:
            self._pop_pool()
            raise RuntimeError("Failed to allocate MTLCommandBuffer")
        self._compute_enc = int(self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"computeCommandEncoder")) or 0)
        if not self._compute_enc:
            self._pop_pool()
            raise RuntimeError("Failed to allocate MTLComputeCommandEncoder")
        self._blit_enc = 0
        self._committed = False
        self._resident_resources = resident_resources
        self._compute_res_bound = False

    def _pop_pool(self) -> None:
        if self._pool:
            self._rt._pool_pop(self._pool)
            self._pool = 0

    def _end_encoders(self) -> None:
        for attr in ("_compute_enc", "_blit_enc"):
            h = getattr(self, attr)
            if h:
                self._rt.msg_void(h, self._rt.sel(b"endEncoding"))
                setattr(self, attr, 0)
        self._compute_res_bound = False

    def _ensure_compute(self) -> int:
        if self._committed:
            raise RuntimeError("MetalCommandEncoder already committed")
        if self._blit_enc:
            self._rt.msg_void(self._blit_enc, self._rt.sel(b"endEncoding"))
            self._blit_enc = 0
        if not self._compute_enc:
            self._compute_enc = int(self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"computeCommandEncoder")) or 0)
            if not self._compute_enc:
                raise RuntimeError("Failed to re-open MTLComputeCommandEncoder")
            self._compute_res_bound = False
        if not self._compute_res_bound and self._resident_resources is not None:
            res_arr, count = self._resident_resources
            if count > 0:
                self._rt.msg_void_ptr_u64_u64(
                    self._compute_enc,
                    self._rt.sel(b"useResources:count:usage:"),
                    ctypes.cast(res_arr, ctypes.c_void_p),
                    int(count),
                    1,
                )
            self._compute_res_bound = True
        return self._compute_enc

    def _ensure_blit(self) -> int:
        if self._committed:
            raise RuntimeError("MetalCommandEncoder already committed")
        if self._compute_enc:
            self._rt.msg_void(self._compute_enc, self._rt.sel(b"endEncoding"))
            self._compute_enc = 0
            self._compute_res_bound = False
        if not self._blit_enc:
            self._blit_enc = int(self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"blitCommandEncoder")) or 0)
            if not self._blit_enc:
                raise RuntimeError("Failed to open MTLBlitCommandEncoder")
        return self._blit_enc

    def set_pipeline(self, pipeline: MetalPipeline) -> None:
        self._rt.msg_void_ptr(self._ensure_compute(), self._rt.sel(b"setComputePipelineState:"), pipeline.handle)

    def set_buffer(self, buf: MetalBuffer, offset: int, index: int) -> None:
        self._rt.msg_void_ptr_u64_u64(self._ensure_compute(), self._rt.sel(b"setBuffer:offset:atIndex:"), buf.handle, buf.base_offset + int(offset), int(index))

    def set_bytes(self, data: bytes, index: int) -> None:
        raw = ctypes.create_string_buffer(data, len(data))
        self._rt.msg_void_ptr_u64_u64(self._ensure_compute(), self._rt.sel(b"setBytes:length:atIndex:"), ctypes.cast(raw, ctypes.c_void_p), len(data), int(index))

    def dispatch(self, grid: tuple[int, int, int], threadgroup: tuple[int, int, int]) -> None:
        g = MTLSize(max(1, int(grid[0])), max(1, int(grid[1])), max(1, int(grid[2])))
        t = MTLSize(max(1, int(threadgroup[0])), max(1, int(threadgroup[1])), max(1, int(threadgroup[2])))
        self._rt.msg_void_size_size(self._ensure_compute(), self._rt.sel(b"dispatchThreadgroups:threadsPerThreadgroup:"), g, t)

    def dispatch_indirect(
        self,
        pipeline: MetalPipeline,
        buffers: Sequence[tuple[int, MetalBuffer, int] | tuple[MetalBuffer, int] | MetalBuffer],
        indirect_buf: MetalBuffer,
        indirect_offset_bytes: int,
        threads_per_tg: tuple[int, int, int],
        *,
        const_bindings: Sequence[tuple[int, bytes]] = (),
    ) -> None:
        off = int(indirect_offset_bytes)
        if off < 0 or (off % 4) != 0 or off + _MTL_INDIRECT_ARGS_BYTES > indirect_buf.nbytes:
            raise ValueError(f"Invalid indirect offset {off} for buffer nbytes={indirect_buf.nbytes}")
        self.set_pipeline(pipeline)
        for pos, entry in enumerate(buffers):
            if isinstance(entry, MetalBuffer):
                self.set_buffer(entry, 0, pos)
            elif len(entry) == 2:
                self.set_buffer(entry[0], entry[1], pos)
            else:
                self.set_buffer(entry[1], entry[2], entry[0])
        for idx, raw in const_bindings:
            self.set_bytes(raw, idx)
        t = MTLSize(max(1, int(threads_per_tg[0])), max(1, int(threads_per_tg[1])), max(1, int(threads_per_tg[2])))
        self._rt.msg_void_ptr_u64_size(
            self._ensure_compute(),
            self._rt.sel(b"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:"),
            indirect_buf.handle, indirect_buf.base_offset + off, t,
        )

    def blit_copy(self, src: MetalBuffer, src_offset: int, dst: MetalBuffer, dst_offset: int, size: int) -> None:
        if size > 0:
            self._rt.msg_void_blit(
                self._ensure_blit(),
                self._rt.sel(b"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
                src.handle, src.base_offset + int(src_offset), dst.handle, dst.base_offset + int(dst_offset), int(size),
            )

    def encode_signal_event(self, event: MetalSharedEvent, value: int) -> None:
        self._end_encoders()
        self._rt.msg_void_ptr_u64(self._cmd_buf, self._rt.sel(b"encodeSignalEvent:value:"), event.handle, int(value))

    def encode_wait_event(self, event: MetalSharedEvent, value: int) -> None:
        self._end_encoders()
        self._rt.msg_void_ptr_u64(self._cmd_buf, self._rt.sel(b"encodeWaitForEvent:value:"), event.handle, int(value))

    def commit_async(self, event: MetalSharedEvent | None = None, signal_value: int = 0) -> MetalPendingCommandBuffer:
        if self._committed:
            raise RuntimeError("MetalCommandEncoder already committed")
        try:
            if event is not None:
                self.encode_signal_event(event, signal_value)
            else:
                self._end_encoders()
            self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"retain"))
            self._rt.msg_void(self._cmd_buf, self._rt.sel(b"commit"))
            pending = MetalPendingCommandBuffer(self._cmd_buf, signal_value)
            return pending
        finally:
            self._committed = True
            self._pop_pool()

    def commit_and_wait(self) -> None:
        if self._committed:
            return
        self.commit_async().wait()


class MetalDevice:
    """Apple Silicon Metal device + serial ``MTLCommandQueue`` + ``ArtifactCache``."""

    _default: MetalDevice | None = None

    def __init__(self, *, cache_dir: str | Path | None = None, enable_disk_cache: bool = True) -> None:
        self._rt = _ObjCRuntime.get()
        self._device_handle = self._rt.create_default_device()
        if not self._device_handle:
            raise RuntimeError("MTLCreateSystemDefaultDevice() returned NULL")
        self._queue_handle = int(self._rt.msg_ptr(self._device_handle, self._rt.sel(b"newCommandQueue")) or 0)
        if not self._queue_handle:
            self._rt.release(self._device_handle)
            self._device_handle = 0
            raise RuntimeError("Failed to create MTLCommandQueue")
        with self._rt.autorelease_pool():
            self.name = self._rt.nsstring_to_str(int(self._rt.msg_ptr(self._device_handle, self._rt.sel(b"name")) or 0))
        self._artifact_cache = ArtifactCache(namespace="metal_metallib", cache_dir=cache_dir, enable_disk=enable_disk_cache)
        self._mesh0: _Mesh0Allocator | None = _Mesh0Allocator.try_attach()
        self._mesh0_extents: tuple[MetalBuffer, ...] = ()
        self._mesh0_extent_vas: tuple[int, ...] = ()
        self._mesh0_extent_res: tuple[Any, int] | None = None
        self._mesh0_extent_va_buf: MetalBuffer | None = None

    @property
    def is_mesh0_backed(self) -> bool:
        return self._mesh0 is not None

    @property
    def artifact_cache(self) -> ArtifactCache:
        return self._artifact_cache

    @classmethod
    def system_default(cls) -> MetalDevice:
        if cls._default is None or not cls._default._device_handle:
            cls._default = cls()
        return cls._default

    @property
    def device_handle(self) -> int:
        if not self._device_handle:
            raise RuntimeError("MetalDevice has been closed")
        return self._device_handle

    @property
    def queue_handle(self) -> int:
        if not self._queue_handle:
            raise RuntimeError("MetalDevice queue has been closed")
        return self._queue_handle

    def wrap_nocopy_view(self, aligned_ptr: int, map_bytes: int) -> MetalBuffer:
        h = int(
            self._rt.msg_ptr_ptr_u64_u64_ptr(
                self.device_handle,
                self._rt.sel(b"newBufferWithBytesNoCopy:length:options:deallocator:"),
                int(aligned_ptr),
                int(map_bytes),
                _MTL_RESOURCE_STORAGE_MODE_SHARED,
                None,
            )
            or 0
        )
        if not h:
            raise MemoryError(f"newBufferWithBytesNoCopy:{map_bytes} failed for /mesh0 view")
        return MetalBuffer(h, int(map_bytes), int(aligned_ptr), mesh0_owner=None)

    def ensure_mesh0_extents(self) -> tuple[tuple[MetalBuffer, ...], MetalBuffer, tuple[Any, int]]:
        """Map 100% of `/mesh0` once as 1 GiB page-table extents matching DART geometry (zero maxBufferLength ceiling, zero double-wiring)."""
        if self._mesh0 is None:
            raise RuntimeError("ensure_mesh0_extents requires an attached /mesh0 arena")
        if not self._mesh0_extents:
            m_base = int(self._mesh0._ctx.M)
            hdr_vals = struct.unpack_from("<IIIIIIIIQQQQQQQQQQQQQQQQQ", (ctypes.c_ubyte * 200).from_address(m_base))
            data_base = m_base + int(hdr_vals[15])
            flat_pages = int(hdr_vals[24])
            n_ext = max(1, (flat_pages + _MESH0_EXTENT_PAGES - 1) // _MESH0_EXTENT_PAGES)
            ext_bufs: list[MetalBuffer] = []
            ext_vas: list[int] = []
            for e in range(n_ext):
                p0 = e * _MESH0_EXTENT_PAGES
                np = min(_MESH0_EXTENT_PAGES, flat_pages - p0)
                nb = ((np * _MESH_PAGE_BYTES + _MTL_PAGE_ALIGN_BYTES - 1) // _MTL_PAGE_ALIGN_BYTES) * _MTL_PAGE_ALIGN_BYTES
                eb = self.wrap_nocopy_view(data_base + p0 * _MESH_PAGE_BYTES, nb)
                ext_bufs.append(eb)
                ext_vas.append(eb.gpu_address)
            self._mesh0_extents = tuple(ext_bufs)
            self._mesh0_extent_vas = tuple(ext_vas)
            res_arr = (ctypes.c_void_p * len(ext_bufs))(*(eb.handle for eb in ext_bufs))
            self._mesh0_extent_res = (res_arr, len(ext_bufs))
        if self._mesh0_extent_va_buf is None:
            va_bytes = struct.pack(f"<{len(self._mesh0_extent_vas)}Q", *self._mesh0_extent_vas)
            vb = self.alloc_buffer(max(64, len(va_bytes)))
            vb.copy_from_bytes(va_bytes, 0)
            self._mesh0_extent_va_buf = vb
        assert self._mesh0_extent_res is not None
        return self._mesh0_extents, self._mesh0_extent_va_buf, self._mesh0_extent_res

    @property
    def mesh0_extent_resources(self) -> tuple[Any, int] | None:
        return self._mesh0_extent_res

    def _wrap_mesh0_run(self, ptr: int, alloc_bytes: int, base_page: int, npages: int) -> MetalBuffer:
        assert self._mesh0 is not None
        ext0 = base_page >> _MESH0_EXTENT_SHIFT
        ext1 = (base_page + max(1, npages) - 1) >> _MESH0_EXTENT_SHIFT
        if ext0 == ext1 and ext0 < len(self._mesh0_extents):
            eb = self._mesh0_extents[ext0]
            off = (base_page & _MESH0_EXTENT_MASK) * _MESH_PAGE_BYTES
            return MetalBuffer(eb.handle, alloc_bytes, ptr, base_offset=off, owns_handle=False, mesh0_owner=(self._mesh0, base_page, npages))
        map_bytes = ((alloc_bytes + _MTL_PAGE_ALIGN_BYTES - 1) // _MTL_PAGE_ALIGN_BYTES) * _MTL_PAGE_ALIGN_BYTES
        h = int(
            self._rt.msg_ptr_ptr_u64_u64_ptr(
                self.device_handle,
                self._rt.sel(b"newBufferWithBytesNoCopy:length:options:deallocator:"),
                ptr,
                map_bytes,
                _MTL_RESOURCE_STORAGE_MODE_SHARED,
                None,
            )
            or 0
        )
        if not h:
            self._mesh0.release_run(base_page, npages)
            raise MemoryError(f"newBufferWithBytesNoCopy:{map_bytes} failed for /mesh0 pages [{base_page}, {base_page + npages})")
        return MetalBuffer(h, alloc_bytes, ptr, owns_handle=True, mesh0_owner=(self._mesh0, base_page, npages))

    def alloc_buffer(self, nbytes: int) -> MetalBuffer:
        req = max(16, int(nbytes))
        if self._mesh0 is not None:
            if not self._mesh0_extents:
                self.ensure_mesh0_extents()
            ptr, alloc_bytes, base_page, npages = self._mesh0.alloc_aligned(req)
            ctypes.memset(ptr, 0, alloc_bytes)
            return self._wrap_mesh0_run(ptr, alloc_bytes, base_page, npages)
        h = int(self._rt.msg_ptr_u64_u64(self.device_handle, self._rt.sel(b"newBufferWithLength:options:"), req, _MTL_RESOURCE_STORAGE_MODE_SHARED) or 0)
        if not h:
            raise RuntimeError(f"newBufferWithLength:{req} failed")
        ptr = int(self._rt.msg_ptr(h, self._rt.sel(b"contents")) or 0)
        if not ptr:
            self._rt.release(h)
            raise RuntimeError("MTLBuffer contents returned NULL")
        ctypes.memset(ptr, 0, req)
        return MetalBuffer(h, req, ptr)

    def defrag_gather_pages(self, src_pages: Sequence[int]) -> MetalBuffer:
        if self._mesh0 is None:
            raise RuntimeError("defrag_gather_pages requires an attached /mesh0 arena")
        if not self._mesh0_extents:
            self.ensure_mesh0_extents()
        ptr, alloc_bytes, base_page, npages = self._mesh0.defrag_gather(src_pages)
        return self._wrap_mesh0_run(ptr, alloc_bytes, base_page, npages)

    def new_shared_event(self) -> MetalSharedEvent:
        h = int(self._rt.msg_ptr(self.device_handle, self._rt.sel(b"newSharedEvent")) or 0)
        if not h:
            raise RuntimeError("newSharedEvent failed")
        return MetalSharedEvent(h)

    def compile_metallib_pipelines(
        self,
        metallib_bytes: bytes,
        kernel_names: Sequence[str],
        *,
        target_arch: str | None = None,
        ir_hash: str | None = None,
        toolchain_hash: str = "metal_air_v4",
    ) -> dict[str, MetalPipeline]:
        if not metallib_bytes:
            raise ValueError("Empty metallib_bytes")
        key = ArtifactKey(target_arch or self.name or "apple_metal", ir_hash or sha256_hex(metallib_bytes), toolchain_hash, "metallib", ".metallib")
        blob = self._artifact_cache.get_or_build(key, lambda: bytes(metallib_bytes))
        with self._rt.autorelease_pool():
            ddata = self._rt.create_dispatch_data(blob)
            if not ddata:
                raise RuntimeError("dispatch_data_create failed")
            err = ctypes.c_void_p(0)
            try:
                lib = int(self._rt.msg_ptr_ptr_outptr(self.device_handle, self._rt.sel(b"newLibraryWithData:error:"), ddata, ctypes.byref(err)) or 0)
            finally:
                self._rt.release_dispatch_data(ddata)
            if not lib:
                raise RuntimeError(f"newLibraryWithData:error: failed: {self._rt.nserror_to_str(int(err.value or 0))}")
            pipes: dict[str, MetalPipeline] = {}
            ok = False
            try:
                for kname in kernel_names:
                    ns = self._rt.make_nsstring(kname)
                    try:
                        fn = int(self._rt.msg_ptr_ptr(lib, self._rt.sel(b"newFunctionWithName:"), ns) or 0)
                    finally:
                        self._rt.release(ns)
                    if not fn:
                        raise RuntimeError(f"Kernel {kname!r} not found in metallib")
                    perr = ctypes.c_void_p(0)
                    try:
                        pso = int(self._rt.msg_ptr_ptr_outptr(self.device_handle, self._rt.sel(b"newComputePipelineStateWithFunction:error:"), fn, ctypes.byref(perr)) or 0)
                    finally:
                        self._rt.release(fn)
                    if not pso:
                        raise RuntimeError(f"PSO creation failed for {kname!r}: {self._rt.nserror_to_str(int(perr.value or 0))}")
                    pipes[kname] = MetalPipeline(
                        pso, kname,
                        int(self._rt.msg_u64(pso, self._rt.sel(b"maxTotalThreadsPerThreadgroup"))),
                        int(self._rt.msg_u64(pso, self._rt.sel(b"threadExecutionWidth"))),
                    )
                ok = True
            finally:
                if not ok:
                    for p in pipes.values():
                        p.close()
                self._rt.release(lib)
            return pipes

    def new_command_encoder(self, *, resident_resources: tuple[Any, int] | None = None) -> MetalCommandEncoder:
        return MetalCommandEncoder(self, resident_resources=resident_resources)

    def close(self) -> None:
        if self._mesh0_extent_va_buf is not None:
            self._mesh0_extent_va_buf.close()
            self._mesh0_extent_va_buf = None
        for eb in self._mesh0_extents:
            eb.close()
        self._mesh0_extents = ()
        self._mesh0_extent_vas = ()
        self._mesh0_extent_res = None
        if self._mesh0 is not None:
            self._mesh0.close()
            self._mesh0 = None
        for attr in ("_queue_handle", "_device_handle"):
            h = getattr(self, attr)
            if h:
                self._rt.release(h)
                setattr(self, attr, 0)

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


# ============================================================================
# 2. Dtype, Binding, Dispatch & Transfer Descriptors
# ============================================================================

_CODOMAIN_TO_TORCH: dict[str, torch.dtype] = {
    "f32": torch.float32, "fp32": torch.float32, "i32": torch.int32, "u32": torch.int32,
    "i64": torch.int64, "bf16": torch.bfloat16, "f16": torch.float16, "fp16": torch.float16,
    "mpp_f16": torch.float16, "i16": torch.int16, "int16": torch.int16, "bool": torch.bool,
    "i8": torch.int8, "int8": torch.int8, "mpp_i8": torch.int8, "had_int8": torch.int8,
    "u8": torch.uint8, "uint8": torch.uint8, "raw_u8": torch.uint8, "zero": torch.uint8,
    "i6": torch.uint8, "int6": torch.uint8, "had_int6": torch.uint8, "had6_pk": torch.uint8,
    "fp8": torch.uint8, "fp8_e4m3": torch.uint8, "mxfp8": torch.uint8, "had_fp8": torch.uint8,
    "i4": torch.uint8, "int4": torch.uint8, "had_int4": torch.uint8,
    "fp4": torch.uint8, "nvfp4": torch.uint8, "nvfp4_e2m1": torch.uint8,
}
_TORCH_DTYPE_BYTES: dict[torch.dtype, int] = {
    torch.float32: 4, torch.float16: 2, torch.bfloat16: 2, torch.int64: 8,
    torch.int32: 4, torch.int16: 2, torch.int8: 1, torch.uint8: 1, torch.bool: 1,
}
_TRANSFER_OP_KINDS = frozenset({"transfer", "allreduce"})
_COLLECTIVE_ALIASES = {
    "allreduce": "allreduce", "all_reduce": "allreduce", "ar": "allreduce",
    "allgather": "allgather", "all_gather": "allgather", "ag": "allgather",
    "reducescatter": "reducescatter", "reduce_scatter": "reducescatter", "rs": "reducescatter", "ep_combine": "reducescatter",
    "all_to_all": "all_to_all", "alltoall": "all_to_all", "a2a": "all_to_all", "ep_dispatch": "all_to_all",
    "broadcast": "broadcast", "bcast": "broadcast",
    "p2p": "p2p", "send": "p2p", "recv": "p2p", "send_recv": "p2p", "ring_fetch": "p2p", "weight_ring_fetch": "p2p",
}
_MONOID_TO_SPEC = {
    "c0_sum": ("c0_sum", ALG_C0_COMM), "c0_add": ("c0_sum", ALG_C0_COMM), "sum": ("c0_sum", ALG_C0_COMM), "add": ("c0_sum", ALG_C0_COMM),
    "c0_max": ("c0_max", ALG_C0_COMM), "max": ("c0_max", ALG_C0_COMM),
    "c0_min": ("c0_min", ALG_C0_COMM), "min": ("c0_min", ALG_C0_COMM),
    "c1_online_softmax": ("c1_online_softmax", ALG_C1_LIFTED), "online_softmax": ("c1_online_softmax", ALG_C1_LIFTED), "lse": ("c1_online_softmax", ALG_C1_LIFTED),
    "c2_affine_scan": ("c2_affine_scan", ALG_C2_INTERVAL), "affine_scan": ("c2_affine_scan", ALG_C2_INTERVAL),
    "overwrite": ("overwrite", ALG_C0_COMM), "none": ("overwrite", ALG_C0_COMM),
}
_NAMED_WIRE_CODECS = {
    "bf16": WIRE_CODEC_BF16, "had6_pk": WIRE_CODEC_HAD6_PK, "had_int6_pk": WIRE_CODEC_HAD6_PK,
    "had8": WIRE_CODEC_HAD8, "had_int8": WIRE_CODEC_HAD8, "had8_gather": WIRE_CODEC_HAD8_GATHER, "raw_u8": WIRE_CODEC_RAW_U8,
}


def _torch_dtype_nbytes(dt: torch.dtype) -> int:
    sz = _TORCH_DTYPE_BYTES.get(dt)
    if sz is not None:
        return sz
    with _fe_ctx("metal_dtype_size"):
        return int(torch.empty((), dtype=dt).element_size())


def _edge_torch_dtype(state: EdgeReprState) -> torch.dtype:
    cd = str(state.exec_codomain).strip().lower()
    dt = _CODOMAIN_TO_TORCH.get(cd)
    if dt is not None:
        return dt
    cl = str(state.codec_label).strip().lower()
    dt = _CODOMAIN_TO_TORCH.get(cl)
    if dt is not None:
        return dt
    raise ValueError(
        f"Unknown EdgeReprState codomain={state.exec_codomain!r} / codec_label={state.codec_label!r}; "
        "refusing silent torch.bfloat16 fallback"
    )


def _ceil_div(a: int, b: int) -> int:
    return max(1, (int(a) + max(1, int(b)) - 1) // max(1, int(b)))


def _contract_tg(art: LoweredDispatchArtifact, idx: int = 0, default: tuple[int, int, int] = (128, 1, 1)) -> tuple[int, int, int]:
    if idx < len(art.launch_contracts):
        bd = art.launch_contracts[idx].required_block_dim
        if bd is not None:
            return (int(bd[0]), int(bd[1]), int(bd[2]))
    return default


@dataclass(frozen=True)
class _BufBinding:
    buf: MetalBuffer
    offset: int
    nbytes: int


@dataclass(frozen=True)
class _MetalBlitStep:
    src_buf: MetalBuffer
    src_offset: int
    dst_buf: MetalBuffer
    dst_offset: int
    size: int


@dataclass(frozen=True)
class _MetalKernelDispatch:
    op_id: str
    isa: LoweringISA
    pipeline: MetalPipeline | None
    grid: tuple[int, int, int]
    threadgroup: tuple[int, int, int]
    buffer_bindings: tuple[tuple[int, MetalBuffer, int], ...]
    const_bindings: tuple[tuple[int, bytes], ...] = ()
    indirect_buffer: MetalBuffer | None = None
    indirect_offset_bytes: int = 0
    host_fn: Callable[[], None] | None = None
    blit_step: _MetalBlitStep | None = None
    label: str = ""
    gen_buffer_bindings: tuple[tuple[tuple[int, MetalBuffer, int], ...], ...] = ()
    arg_schema: tuple[tuple[str, str, str], ...] = ()


@dataclass
class MetalPendingStep:
    """In-flight pipelined execution handle returned by ``submit_step``."""

    step_gen: int
    g_slot: int
    cmd: MetalPendingCommandBuffer


@dataclass(frozen=True)
class _OutputSpec:
    name: str
    binding: _BufBinding
    shape: tuple[int, ...]
    dtype: torch.dtype


class _DispatchContext:
    def __init__(
        self,
        solved: SolvedTileGraph,
        device: MetalDevice,
        edge_bindings: dict[str, _BufBinding],
        scratch_bindings: dict[str, _BufBinding],
        owned_extra_bufs: list[MetalBuffer],
        cleanup_fns: list[Callable[[], None]],
        packed_weights: Any = None,
    ) -> None:
        self.solved, self.device = solved, device
        self.edge_bindings, self.scratch_bindings = edge_bindings, scratch_bindings
        self.owned_extra_bufs, self.cleanup_fns = owned_extra_bufs, cleanup_fns
        self.packed_weights = packed_weights
        self.seam_src = {op.out_edges[0]: op.in_edges[0] for op in solved.ops if op.is_inserted_seam and op.in_edges and op.out_edges}

    def edge_binding(self, name: str) -> _BufBinding:
        if name not in self.edge_bindings:
            raise KeyError(f"Unbound SolvedTileGraph edge {name!r}")
        return self.edge_bindings[name]

    def edge_binding_for_air_ty(self, name: str, air_ty: str) -> _BufBinding:
        edge = self.solved.edges.get(name)
        if air_ty == "float" and edge is not None and str(edge.state.exec_codomain).lower() not in ("f32", "fp32") and name in self.seam_src:
            se = self.solved.edges.get(self.seam_src[name])
            if se is not None and str(se.state.exec_codomain).lower() in ("f32", "fp32"):
                return self.edge_binding(self.seam_src[name])
        return self.edge_binding(name)

    def scratch_binding(self, op: SolvedTileOp, purpose: str, nbytes: int) -> _BufBinding:
        req = max(_ARENA_ALIGN_BYTES, int(nbytes))
        by_id = {sp.scratch_id: sp for sp in self.solved.scratch_specs}
        for sid in op.scratch_ids:
            sp = by_id.get(sid)
            if (sp is not None and sp.purpose == purpose) or sid.endswith(f"_{purpose}"):
                b = self.scratch_bindings.get(sid)
                if b is not None and b.nbytes >= nbytes:
                    return b
        return self.alloc_extra(req)

    def alloc_extra(self, nbytes: int) -> _BufBinding:
        req = max(_ARENA_ALIGN_BYTES, int(nbytes))
        buf = self.device.alloc_buffer(req)
        self.owned_extra_bufs.append(buf)
        return _BufBinding(buf, 0, req)

    def bind_from_arg_schema(
        self,
        op: SolvedTileOp,
        arg_schema: Sequence[tuple[str, str, str]],
        *,
        named_overrides: Mapping[str, _BufBinding] | None = None,
    ) -> tuple[tuple[int, MetalBuffer, int], ...]:
        ov = named_overrides or {}
        in_c = out_c = buf_idx = 0
        bound: list[tuple[int, MetalBuffer, int]] = []
        op_ad = dict(op.attrs)
        w_stream_map: dict[str, tuple[int, int]] | None = None
        w_edge_b: _BufBinding | None = None
        if self.packed_weights is not None and len(op.in_edges) >= 2:
            w_edge = op.in_edges[1]
            pw_ent = getattr(self.packed_weights, "entries", {}).get(w_edge)
            if pw_ent is not None and bool(getattr(pw_ent, "stream_offsets", None)):
                w_stream_map = {nm: (int(off), int(sz)) for nm, off, sz in pw_ent.stream_offsets}
                w_edge_b = self.edge_binding(w_edge)

        def _w_stream(*cands: str) -> _BufBinding | None:
            if w_stream_map is None or w_edge_b is None:
                return None
            for k in cands:
                if k in w_stream_map:
                    soff, slen = w_stream_map[k]
                    return _BufBinding(w_edge_b.buf, w_edge_b.offset + soff, max(16, slen))
            return None

        has_k_hi = w_stream_map is not None and ("s1_data" in w_stream_map)
        _i8_w_lookup: dict[str, tuple[str, ...]] = {
            "W_hi": ("s0_data",),
            "W_data": ("s1_data", "data") if has_k_hi else ("data", "s0_data"),
            "W_scale": ("s1_scale", "scale") if has_k_hi else ("scale", "s0_scale"),
            "W_gscale": ("s1_gscale", "gscale") if has_k_hi else ("gscale", "s0_gscale"),
            "W_lut": ("s1_lut", "lut") if has_k_hi else ("lut", "s0_lut"),
            "sW": ("s1_rscale", "rscale") if has_k_hi else ("rscale", "s0_rscale"),
        }

        for ak, aty, anm in arg_schema:
            if ak not in ("buf_r", "buf_w", "buf_rw", "const_f32"):
                continue
            idx = buf_idx
            buf_idx += 1
            if ak == "const_f32":
                continue
            if anm in ov:
                b = ov[anm]
            elif anm in ("pub_ring", "pub_done", "pub_cfg"):
                continue
            elif ak == "buf_r" and anm == "A_hi":
                hi_e = op_ad.get("act_hi_edge") or (op.in_edges[0] if op.in_edges else None)
                if not isinstance(hi_e, str):
                    raise ValueError(f"Op {op.op_id!r} arg 'A_hi' missing BF16 activation edge")
                b = self.edge_binding(hi_e)
            elif ak == "buf_r" and anm == "A_lo":
                if not op.in_edges:
                    raise ValueError(f"Op {op.op_id!r} arg 'A_lo' missing activation edge")
                b = self.edge_binding(op.in_edges[0])
                in_c = max(in_c, 1)
            elif ak == "buf_r" and anm in ("sA", "SX_IN"):
                sa_e = op_ad.get("act_scale_edge")
                if not isinstance(sa_e, str):
                    raise ValueError(f"Op {op.op_id!r} arg {anm!r} missing per-row activation scale edge (in_edges={op.in_edges!r})")
                b = self.edge_binding(sa_e)
            elif ak == "buf_r" and anm in _i8_w_lookup and (wb := _w_stream(*_i8_w_lookup[anm])) is not None:
                b = wb
                if in_c < 2:
                    in_c = 2
            elif ak == "buf_r" and anm.startswith("w_") and w_stream_map is not None and w_edge_b is not None and anm[2:] in w_stream_map:
                soff, slen = w_stream_map[anm[2:]]
                b = _BufBinding(w_edge_b.buf, w_edge_b.offset + soff, max(16, slen))
                if in_c < 2:
                    in_c = 2
            elif ak == "buf_r":
                if in_c >= len(op.in_edges):
                    raise ValueError(f"Op {op.op_id!r} arg {anm!r} needs input #{in_c}, only {len(op.in_edges)} present")
                b = self.edge_binding_for_air_ty(op.in_edges[in_c], aty)
                in_c += 1
            else:
                if out_c < len(op.out_edges):
                    b = self.edge_binding(op.out_edges[out_c])
                    out_c += 1
                else:
                    elems = self.solved.edges[op.out_edges[0]].num_elems if (op.out_edges and op.out_edges[0] in self.solved.edges) else 256
                    b = self.alloc_extra(max(_ARENA_ALIGN_BYTES, elems * 4))
            bound.append((idx, b.buf, b.offset))
        return tuple(bound)


# ============================================================================
# 3. Table-Driven Apple ISA Dispatch Builders (All 11 Apple LoweringISAs)
# ============================================================================

DispatchBuilderFn = Callable[[SolvedTileOp, LoweredDispatchArtifact, TileMonoidProgram, dict[str, MetalPipeline], _DispatchContext], list[_MetalKernelDispatch]]


def _flat_io_bindings(op: SolvedTileOp, ctx: _DispatchContext) -> tuple[tuple[int, MetalBuffer, int], ...]:
    edges = (*op.in_edges, op.out_edges[0])
    return tuple((i, ctx.edge_binding(e).buf, ctx.edge_binding(e).offset) for i, e in enumerate(edges))


def _build_nax_gemm(op: SolvedTileOp, art: LoweredDispatchArtifact, prog: TileMonoidProgram, pipes: dict[str, MetalPipeline], ctx: _DispatchContext) -> list[_MetalKernelDispatch]:
    bm, bn = (32, 32) if art.isa is LoweringISA.APPLE_AIR_NAX_KS4 else (int(art.plan.bm), int(art.plan.bn))
    allowed = (16, 32, 64) if art.isa is LoweringISA.APPLE_AIR_NAX_FULLK else (32, 64)
    if bm not in allowed or bn not in allowed:
        raise ValueError(f"{art.isa.value} requires bm, bn in {allowed}, got ({bm}, {bn})")
    return [_MetalKernelDispatch(op.op_id, art.isa, pipes[art.kernel_names[0]], (_ceil_div(int(prog.m), bm), _ceil_div(int(prog.n), bn), max(1, int(prog.batch))), _contract_tg(art, 0), _flat_io_bindings(op, ctx))]


def _build_nax_attn(op: SolvedTileOp, art: LoweredDispatchArtifact, prog: TileMonoidProgram, pipes: dict[str, MetalPipeline], ctx: _DispatchContext) -> list[_MetalKernelDispatch]:
    b, q, d_v, bq = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(dict(prog.metadata).get("D_v", int(prog.n)))), int(art.plan.bm)
    if bq not in (32, 64):
        raise ValueError(f"{art.isa.value} requires bm in {{32, 64}}, got {bq}")
    bv = int(art.plan.bn)
    if bv not in (32, 64, 128):
        raise ValueError(f"{art.isa.value} requires plan.bn/bv in {{32, 64, 128}}, got {bv}")
    grid_q, grid_v = _ceil_div(q, bq), _ceil_div(d_v, bv)
    if art.stage_count == 1:
        bufs = tuple((i, ctx.edge_binding(e).buf, ctx.edge_binding(e).offset) for i, e in enumerate((*op.in_edges, *op.out_edges)))
        return [_MetalKernelDispatch(op.op_id, art.isa, pipes[art.kernel_names[0]], (grid_q, grid_v, b), _contract_tg(art, 0), bufs)]
    splits = int(art.plan.split_factor)
    po = ctx.scratch_binding(op, "splitkv_partial", b * splits * q * d_v * 4)
    plse = ctx.scratch_binding(op, "splitkv_lse", b * splits * q * 4)
    in_b = [(i, ctx.edge_binding(e).buf, ctx.edge_binding(e).offset) for i, e in enumerate(op.in_edges)]
    out_b = ctx.edge_binding(op.out_edges[0])
    return [
        _MetalKernelDispatch(f"{op.op_id}__stage1", art.isa, pipes[art.kernel_names[0]], (grid_q, grid_v, b * splits), _contract_tg(art, 0), tuple(in_b + [(len(in_b), po.buf, po.offset), (len(in_b) + 1, plse.buf, plse.offset)])),
        _MetalKernelDispatch(f"{op.op_id}__stage2", art.isa, pipes[art.kernel_names[1]], (q, b, 1), _contract_tg(art, 1), ((0, po.buf, po.offset), (1, plse.buf, plse.offset), (2, out_b.buf, out_b.offset))),
    ]


def _build_tile_air(op: SolvedTileOp, art: LoweredDispatchArtifact, prog: TileMonoidProgram, pipes: dict[str, MetalPipeline], ctx: _DispatchContext) -> list[_MetalKernelDispatch]:
    b, m, n = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.n))
    if art.isa is LoweringISA.APPLE_AIR_NAX_CODEC and not art.air_reports:
        dyn_args = dict(art.metadata).get("dyn_args")
        if dyn_args:
            bm, bn = int(art.plan.bm), int(art.plan.bn)
            pub_ov_nc: dict[str, _BufBinding] | None = None
            if any(anm == "pub_ring" for _, _, anm in dyn_args):
                out_b = ctx.edge_binding(op.out_edges[0])
                pub_ov_nc = {"pub_ring": out_b, "pub_done": out_b, "pub_cfg": out_b}
            return [
                _MetalKernelDispatch(
                    op.op_id,
                    art.isa,
                    pipes[art.kernel_names[0]],
                    (_ceil_div(m, bm), _ceil_div(n, bn), b),
                    _contract_tg(art, 0),
                    ctx.bind_from_arg_schema(op, dyn_args, named_overrides=pub_ov_nc),
                    arg_schema=tuple(dyn_args),
                )
            ]
    if art.isa is LoweringISA.APPLE_AIR_C2_CHUNKED:
        splits = int(art.plan.split_factor)
        ca, cb = ctx.scratch_binding(op, "c2_chunk_a", b * splits * n * 4), ctx.scratch_binding(op, "c2_chunk_b", b * splits * n * 4)
        a_b, b_b, y_b = ctx.edge_binding_for_air_ty(op.in_edges[0], "float"), ctx.edge_binding(op.in_edges[1]), ctx.edge_binding(op.out_edges[0])
        bufs = ((0, a_b.buf, a_b.offset), (1, b_b.buf, b_b.offset), (2, ca.buf, ca.offset), (3, cb.buf, cb.offset), (4, y_b.buf, y_b.offset))
        return [_MetalKernelDispatch(f"{op.op_id}__stage{i}", art.isa, pipes[kn], (_ceil_div(n, 32), splits, b), (32, 1, 1), bufs) for i, kn in enumerate(art.kernel_names, start=1)]

    if len(art.air_reports) >= 2:
        r1, r2 = art.air_reports[0], art.air_reports[1]
        splits = int(art.plan.split_factor)
        if r1.monoid_kind == "online_softmax":
            d_v = max(1, int(dict(prog.metadata).get("D_v", n)))
            po = ctx.scratch_binding(op, "splitkv_partial", b * splits * m * d_v * 4)
            plse = ctx.scratch_binding(op, "splitkv_lse", b * splits * m * 4)
            g1, g2 = (m, splits, b), (m, b, 1)
            s1_ov: dict[str, _BufBinding] = {"PARTIAL_O": po, "PARTIAL_LSE": plse}
            s2_ov: dict[str, _BufBinding] = {"PARTIAL_O": po, "PARTIAL_LSE": plse}
        elif r1.monoid_kind == "online_lse":
            plse = ctx.scratch_binding(op, "splitkv_lse", b * splits * m * 4)
            g1, g2 = (m, splits, b), (m, b, 1)
            s1_ov = {"PARTIAL_LSE": plse}
            s2_ov = {"PARTIAL_LSE": plse}
        else:
            pb = ctx.scratch_binding(op, "splitk_partial", b * splits * m * n * 4)
            g1 = (m, n, b * splits) if r1.weight_codec_bpe is not None else (m, _ceil_div(n, 32), b * splits)
            s2_cols = 64 if (r2.has_fwht64 and not r2.skip_fwht) else 32
            g2 = (m, _ceil_div(n, s2_cols), b)
            s1_ov = {"PARTIAL": pb}
            s2_ov = {"PARTIAL": pb}
        if any(anm == "pub_ring" for _, _, anm in r2.arg_schema):
            out_b = ctx.edge_binding(op.out_edges[0])
            s2_ov.update({"pub_ring": out_b, "pub_done": out_b, "pub_cfg": out_b})
        return [
            _MetalKernelDispatch(f"{op.op_id}__stage1", art.isa, pipes[r1.kernel_name], g1, (max(32, int(r1.max_wg_size)), 1, 1), ctx.bind_from_arg_schema(op, r1.arg_schema, named_overrides=s1_ov)),
            _MetalKernelDispatch(f"{op.op_id}__stage2", art.isa, pipes[r2.kernel_name], g2, (max(32, int(r2.max_wg_size)), 1, 1), ctx.bind_from_arg_schema(op, r2.arg_schema, named_overrides=s2_ov), arg_schema=tuple(r2.arg_schema)),
        ]

    rep = art.air_reports[0]
    wg = max(1, int(rep.max_wg_size))
    if rep.uses_simdgroup_matrix:
        tm, tn = max(8, int(rep.tile_m)), max(8, int(rep.tile_n))
        grid = (_ceil_div(m, tm), _ceil_div(n, tn), b) if rep.monoid_kind == "sum" else (_ceil_div(m, tm), b, 1)
    elif prog.kind == "rms_norm":
        grid = (m, b, 1)
    elif prog.kind == "rope":
        grid = (_ceil_div(max(1, n // 2), wg), b * m, 1)
    elif prog.kind == "repr_convert":
        if str(dict(prog.metadata).get("scale_mode", "")).strip().lower() == "per_row":
            grid = (b * m, 1, 1)
        else:
            if op.plan is not None:
                is_vec_4sg = bool(op.plan.use_vec_4sg)
            elif rep.launch_contract is not None and rep.launch_contract.required_block_dim is not None:
                is_vec_4sg = int(rep.launch_contract.required_block_dim[0]) == 128
            else:
                is_vec_4sg = False
            grid = (_ceil_div(_ceil_div(n, 64), 4), b * m, 1) if is_vec_4sg else (_ceil_div(n, 64), b * m, 1)
    elif prog.kind == "pointwise" and any(ak == "gid_u1" for ak, _, _ in rep.arg_schema):
        grid = (_ceil_div(b * m * n, wg), 1, 1)
    elif prog.kind in ("pointwise", "vector", "recurrent_carry"):
        grid = (_ceil_div(n, 64), b * m, 1)
    elif rep.indirect_mode == "grouped_moe":
        grid = (n, max(1, int(prog.indirect_domain.group_count)) if prog.indirect_domain is not None else 1, 1)
    elif rep.monoid_kind == "affine_scan":
        grid = (_ceil_div(n, 32), b, 1)
    elif rep.monoid_kind == "matrix_scan":
        grid = (n, b, 1)
    elif rep.monoid_kind in ("online_lse", "welford"):
        grid = (m, b, 1)
    elif rep.monoid_kind == "online_softmax":
        grid = (m, b, 1)
    elif rep.monoid_kind == "sum":
        if rep.weight_codec_bpe is not None:
            grid = (m, n, b)
        else:
            cols_per_tg = 64 if (rep.has_fwht64 and not rep.skip_fwht) else 32
            grid = (m, _ceil_div(n, cols_per_tg), b)
    else:
        raise ValueError(f"Unsupported {art.isa.value} kind={prog.kind!r}, monoid={rep.monoid_kind!r}")
    pub_ov: dict[str, _BufBinding] | None = None
    if any(anm == "pub_ring" for _, _, anm in rep.arg_schema):
        out_b = ctx.edge_binding(op.out_edges[0])
        pub_ov = {"pub_ring": out_b, "pub_done": out_b, "pub_cfg": out_b}
    return [_MetalKernelDispatch(op.op_id, art.isa, pipes[rep.kernel_name], grid, (wg, 1, 1), ctx.bind_from_arg_schema(op, rep.arg_schema, named_overrides=pub_ov), arg_schema=tuple(rep.arg_schema))]


def _load_native_lib(lib_name: str, avail_sym: str, req_syms: Sequence[str], isa: LoweringISA) -> ctypes.CDLL:
    try:
        lib = load_metal_dylib("", (lib_name,))
    except (FileNotFoundError, OSError) as exc:
        raise RuntimeError(f"Native {isa.value} library {lib_name!r} unavailable ({exc})") from exc
    avail = getattr(lib, avail_sym, None)
    if avail is None:
        raise RuntimeError(f"{lib_name!r} missing {avail_sym!r}")
    avail.argtypes, avail.restype = [], ctypes.c_int
    if int(avail()) == 0:
        raise RuntimeError(f"Native {isa.value} engine unavailable ({avail_sym}() == 0)")
    for sym in req_syms:
        if getattr(lib, sym, None) is None:
            raise RuntimeError(f"{lib_name!r} missing required symbol {sym!r}")
    return lib


def _build_coprocessor(op: SolvedTileOp, art: LoweredDispatchArtifact, prog: TileMonoidProgram, pipes: dict[str, MetalPipeline], ctx: _DispatchContext) -> list[_MetalKernelDispatch]:
    del pipes
    meta = dict(art.metadata)
    m, n, k = int(prog.m), int(prog.n), int(prog.k)
    x_b, w_b, y_b = ctx.edge_binding(op.in_edges[0]), ctx.edge_binding(op.in_edges[1]), ctx.edge_binding(op.out_edges[0])
    dtype_tag = str(meta.get("dtype_tag", "fp16" if art.isa is LoweringISA.APPLE_ANE else "bf16"))
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float

    if art.isa is LoweringISA.APPLE_ANE:
        csym, esym = str(meta.get("create_symbol", "mesh_as4_ane_create_fp16")), str(art.aot_symbol or meta.get("exec_symbol", "mesh_as4_ane_exec_fp16"))
        lib = _load_native_lib(art.aot_library or "libmesh-as4-ane.dylib", "mesh_as4_ane_available", (csym, esym, "mesh_as4_ane_destroy"), art.isa)
        destroy_fn = getattr(lib, "mesh_as4_ane_destroy")
        destroy_fn.argtypes, destroy_fn.restype = [vp], None
        create_fn, exec_fn = getattr(lib, csym), getattr(lib, esym)
        if dtype_tag == "fp16":
            create_fn.argtypes, create_fn.restype = [vp, ci, ci, ci, ci], vp
            plan_ptr = int(create_fn(vp(w_b.buf.ptr + w_b.offset), m, k, 0, n) or 0)
            exec_fn.argtypes, exec_fn.restype = [vp, vp, vp, ci, ci, cf], ci
            run_args: tuple[Any, ...] = (vp(plan_ptr), vp(x_b.buf.ptr + x_b.offset), vp(y_b.buf.ptr + y_b.offset), n, 0, 0.0)
        else:
            sx_b, sw_b = ctx.edge_binding(op.in_edges[2]), ctx.edge_binding(op.in_edges[3])
            create_fn.argtypes, create_fn.restype = [vp, vp, ci, ci, ci, ci], vp
            plan_ptr = int(create_fn(vp(w_b.buf.ptr + w_b.offset), vp(sw_b.buf.ptr + sw_b.offset), m, k, 0, n) or 0)
            exec_fn.argtypes, exec_fn.restype = [vp, vp, vp, vp, ci, ci, cf], ci
            run_args = (vp(plan_ptr), vp(x_b.buf.ptr + x_b.offset), vp(sx_b.buf.ptr + sx_b.offset), vp(y_b.buf.ptr + y_b.offset), n, 0, 0.0)
        if not plan_ptr:
            raise RuntimeError(f"APPLE_ANE {csym} returned NULL for {op.op_id!r}")
        def _destroy_ane() -> None:
            destroy_fn(vp(plan_ptr))

        ctx.cleanup_fns.append(_destroy_ane)

        def _run_ane() -> None:
            rc = int(exec_fn(*run_args))
            if rc != 0:
                raise RuntimeError(f"APPLE_ANE {esym} failed rc={rc} for {op.op_id!r}")

        return [_MetalKernelDispatch(op.op_id, art.isa, None, (1, 1, 1), (1, 1, 1), ((0, x_b.buf, x_b.offset), (1, w_b.buf, w_b.offset), (2, y_b.buf, y_b.offset)), host_fn=_run_ane, label=art.kernel_names[0])]

    psym, esym = str(meta.get("pack_symbol", "mesh_sme2_pack_w_bf16")), str(art.aot_symbol or meta.get("exec_symbol", "mesh_sme2_gemm_bf16"))
    pbsym = "mesh_sme2_packed_bf16_bytes" if dtype_tag == "bf16" else "mesh_sme2_packed_i8_bytes"
    lib = _load_native_lib(art.aot_library or "libmesh-sme2.dylib", "mesh_sme2_available", (pbsym, psym, esym), art.isa)
    pb_fn, pack_fn, gemm_fn = getattr(lib, pbsym), getattr(lib, psym), getattr(lib, esym)
    pb_fn.argtypes, pb_fn.restype = [ci, ci], ctypes.c_size_t
    wp_b = ctx.alloc_extra(max(_ARENA_ALIGN_BYTES, int(pb_fn(n, k))))
    pack_fn.argtypes, pack_fn.restype = [vp, vp, ci, ci, ci], None
    pack_fn(vp(w_b.buf.ptr + w_b.offset), vp(wp_b.buf.ptr + wp_b.offset), 0, n, k)
    if dtype_tag == "bf16":
        gemm_fn.argtypes, gemm_fn.restype = [vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, ci], None
        s_args: tuple[Any, ...] = (vp(x_b.buf.ptr + x_b.offset), vp(wp_b.buf.ptr + wp_b.offset), vp(y_b.buf.ptr + y_b.offset), m, n, 0, n, k, 0, 0.0, 0)
    else:
        sx_b, sw_b = ctx.edge_binding(op.in_edges[2]), ctx.edge_binding(op.in_edges[3])
        gemm_fn.argtypes, gemm_fn.restype = [vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, cf, ci], None
        s_args = (vp(x_b.buf.ptr + x_b.offset), vp(wp_b.buf.ptr + wp_b.offset), vp(sx_b.buf.ptr + sx_b.offset), vp(sw_b.buf.ptr + sw_b.offset), vp(y_b.buf.ptr + y_b.offset), m, n, 0, n, k, 0, 0.0, 0)
    return [_MetalKernelDispatch(op.op_id, art.isa, None, (1, 1, 1), (1, 1, 1), ((0, x_b.buf, x_b.offset), (1, wp_b.buf, wp_b.offset), (2, y_b.buf, y_b.offset)), host_fn=lambda: gemm_fn(*s_args), label=art.kernel_names[0])]


_APPLE_DISPATCH_BUILDERS: dict[LoweringISA, DispatchBuilderFn] = {
    LoweringISA.APPLE_AIR_NAX_FULLK: _build_nax_gemm,
    LoweringISA.APPLE_AIR_NAX_KS4: _build_nax_gemm,
    LoweringISA.APPLE_AIR_NAX_ATTN: _build_nax_attn,
    LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM: _build_nax_gemm,
    LoweringISA.APPLE_AIR_NAX_CODEC: _build_tile_air,
    LoweringISA.APPLE_AIR_SG8X8: _build_tile_air,
    LoweringISA.APPLE_AIR_SPLIT_REDUCE: _build_tile_air,
    LoweringISA.APPLE_AIR_C2_CHUNKED: _build_tile_air,
    LoweringISA.APPLE_AIR_SIMT: _build_tile_air,
    LoweringISA.APPLE_ANE: _build_coprocessor,
    LoweringISA.APPLE_SME2: _build_coprocessor,
}


# ============================================================================
# 4. TransferEdge Extraction & CompiledMetalSolvedGraph Executor
# ============================================================================


def _extract_transfer_spec(op: SolvedTileOp, solved: SolvedTileGraph, *, rank: int, world_size: int) -> tuple[str, str, WireCodecSpec, TileTransferEdge]:
    ir_attrs = dict(op.orig_ir_node.attrs) if (op.orig_ir_node is not None and isinstance(getattr(op.orig_ir_node, "attrs", None), Mapping)) else {}
    merged = {**(dict(op.tile_program.metadata) if op.tile_program else {}), **ir_attrs, **dict(op.attrs)}
    raw_te, raw_ck = merged.get("transfer_edge"), merged.get("collective_kind") or (merged.get("collective") if isinstance(merged.get("collective"), str) else None) or (merged.get("transfer_edge") if isinstance(merged.get("transfer_edge"), str) else None)
    if raw_ck and str(raw_ck).strip():
        ck_key = str(raw_ck).strip().lower()
        if ck_key not in _COLLECTIVE_ALIASES:
            raise ValueError(f"Unknown collective kind {raw_ck!r} for {op.op_id!r}")
        ckind = _COLLECTIVE_ALIASES[ck_key]
    else:
        ckind = "allreduce"

    raw_m = merged.get("monoid_kind", merged.get("monoid")) or (getattr(op.tile_program.fold.monoid, "combine_kind", None) if op.tile_program else None)
    if raw_m is not None:
        raw_m = getattr(raw_m, "value", raw_m)
    if raw_m and str(raw_m).strip():
        mk_key = str(raw_m).strip().lower()
        if mk_key not in _MONOID_TO_SPEC:
            raise ValueError(f"Unknown transfer monoid {raw_m!r} for {op.op_id!r}")
        mkind, alg_cls = _MONOID_TO_SPEC[mk_key]
    else:
        mkind, alg_cls = ("c0_sum", ALG_C0_COMM) if ckind in ("allreduce", "reducescatter") else ("overwrite", ALG_C0_COMM)
    if isinstance(merged.get("alg_class"), int) and not isinstance(merged.get("alg_class"), bool):
        alg_cls = int(merged["alg_class"])

    solved_wc = solved.solver_ledger.get("wire_codec", op.op_id) if getattr(solved, "solver_ledger", None) is not None else None
    wc_expr, raw_wc = merged.get("wire_codec_expr", merged.get("codec_expr")), (solved_wc if solved_wc is not None else merged.get("wire_codec"))
    if isinstance(raw_wc, str) and raw_wc.strip():
        wspec = _NAMED_WIRE_CODECS.get(raw_wc.strip().lower(), WireCodecSpec(name=raw_wc.strip().lower()))
    elif isinstance(wc_expr, CodecExpr):
        wspec = WireCodecSpec.from_codec_expr(wc_expr)
    elif isinstance(raw_wc, CodecExpr):
        wspec = WireCodecSpec.from_codec_expr(raw_wc)
    elif isinstance(raw_wc, WireCodecSpec):
        wspec = raw_wc
    else:
        wspec = WIRE_CODEC_BF16

    src_fw = bool(op.in_state.is_fwht64 or merged.get("src_fwht64", False))
    dst_fw = bool(op.out_state.is_fwht64 or merged.get("dst_fwht64", False))
    hom = bool(wspec.is_orthogonal) and mkind in ("overwrite", "c0_sum", "c1_online_softmax", "c2_affine_scan")
    se = solved.edges.get(op.in_edges[0]) if op.in_edges else (solved.edges.get(op.out_edges[0]) if op.out_edges else None)
    if se is not None and len(se.shape) >= 2:
        n_rows, row_e = max(1, math.prod(int(d) for d in se.shape[:-1])), max(1, int(se.shape[-1]))
    else:
        n_rows, row_e = 1, max(1, int(se.shape[0]) if (se is not None and se.shape) else (int(se.num_elems) if se is not None else 1))

    edge = raw_te if isinstance(raw_te, TileTransferEdge) else TileTransferEdge(
        edge_id=f"{op.op_id}_{ckind}_r{rank}_w{world_size}",
        src=Placement(node_id=rank, device_id=0, space=MemorySpace.UNIFIED),
        dst=Placement(node_id=(rank + 1) % world_size if world_size > 1 else rank, device_id=0, space=MemorySpace.UNIFIED),
        num_rows=n_rows, row_elems=row_e, wire_codec=wspec, monoid_kind=mkind, alg_class=alg_cls,
        src_basis="had64" if src_fw else "identity", dst_basis="had64" if dst_fw else "identity",
        skip_encode_fwht=src_fw and hom, skip_decode_fwht=dst_fw and hom,
    )
    check_tile_transfer_edge(edge)
    return ckind, mkind, wspec, edge


def _resolve_op_prog(op: SolvedTileOp) -> TileMonoidProgram:
    if op.tile_program is None:
        raise ValueError(f"SolvedTileOp {op.op_id!r} missing pre-lifted TileMonoidProgram")
    prog = op.tile_program
    if op.fused_epilogue_ops:
        raw_existing = dict(prog.metadata).get("epilogue_op_kinds")
        existing_seq: Sequence[Any] = raw_existing if isinstance(raw_existing, (tuple, list)) else ((raw_existing,) if raw_existing else ())
        merged: list[Any] = []
        seen: set[str] = set()
        for item in (*existing_seq, *op.fused_epilogue_ops):
            norm = str(getattr(item, "expr_kind", item) or "").strip().lower()
            if norm and norm not in seen:
                seen.add(norm)
                merged.append(item)
        prog = replace(
            prog,
            metadata=tuple((k, v) for k, v in prog.metadata if k != "epilogue_op_kinds") + (("epilogue_op_kinds", tuple(merged)),),
        )
    return prog


_DEFAULT_GEN_SLOTS = 4


class CompiledMetalSolvedGraph:
    """Pure branchless flat Metal 4 command-buffer executor over ``SolvedTileGraph``."""

    def __init__(
        self,
        graph_or_solved: Any,
        *,
        node_arch: NodeArch | None = None,
        param_tensors: Mapping[str, torch.Tensor] | None = None,
        packed_weights: Any = None,
        input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None,
        state_pairs: Sequence[tuple[str, str]] = (),
        persistent_ports: Sequence[PersistentStatePort] = (),
        page_table_plan: CooperativePageTablePlan | None = None,
        program_id: str | None = None,
        shared_page_table_buf: MetalBuffer | None = None,
        device: MetalDevice | None = None,
        world_size: int = 1,
        rank: int = 0,
        comm_id: str | None = None,
        forced_strip_count: int | None = None,
        gen_slots: int = _DEFAULT_GEN_SLOTS,
        weight_codecs: Mapping[str, Any] | None = None,
    ) -> None:
        eff_ws, eff_rank = int(world_size), int(rank)
        if eff_ws < 1 or not (0 <= eff_rank < eff_ws):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        eff_node = node_arch if node_arch is not None else M5_MAX_NODE
        self.node_arch = eff_node
        self.world_size, self.rank = eff_ws, eff_rank
        self._comm_id = comm_id
        self._gen_slots = max(2, int(gen_slots))
        self.device = device if device is not None else MetalDevice.system_default()
        self._direct_ring: Any = None
        if isinstance(graph_or_solved, SolvedTileGraph):
            solved = graph_or_solved
            if input_names is not None:
                in_tuple = tuple(str(nm) for nm in input_names)
                missing_in = [nm for nm in in_tuple if nm not in solved.edges]
                if missing_in:
                    raise KeyError(f"Explicit input_names not in SolvedTileGraph.edges: {missing_in!r}")
                solved = replace(solved, input_edges=in_tuple)
            if output_names is not None:
                out_tuple = tuple(str(nm) for nm in output_names)
                missing_out = [nm for nm in out_tuple if nm not in solved.edges]
                if missing_out:
                    raise KeyError(f"Explicit output_names not in SolvedTileGraph.edges: {missing_out!r}")
                solved = replace(solved, output_edges=out_tuple)
            if forced_strip_count is not None:
                fsc = int(forced_strip_count)
                if fsc < 1:
                    raise ValueError(f"forced_strip_count must be >= 1, got {fsc}")
                for op in solved.ops:
                    cex = solved.solver_ledger.get("collective_execution", op.op_id)
                    if cex is None:
                        continue
                    solved_sc = int(getattr(cex, "strip_count", 0) or 0)
                    stage_scs = [int(getattr(st, "strip_count", 0) or 0) for st in getattr(cex, "stages", ())]
                    if (solved_sc > 0 and solved_sc != fsc) or any(sc > 0 and sc != fsc for sc in stage_scs):
                        raise ValueError(
                            f"forced_strip_count={fsc} conflicts with already-solved strip_count="
                            f"{solved_sc} (stages={stage_scs}) on op {op.op_id!r}"
                        )
        else:
            from .fx_lower import lift_mesh_ir_to_tile_graph
            from .numerics_ir import (
                MG_OP_ALLREDUCE,
                MG_OP_CROSSING_SUM_NORM,
                MG_OP_CROSSING_SUM_SCONV,
                MG_OP_EP_RDMA_COMBINE,
                MG_OP_EP_RDMA_DISPATCH,
                MG_OP_HIER_SOFTMAX_REDUCE,
                MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
                MG_OP_WEIGHT_RING_FETCH,
                MeshIRGraph,
            )

            if not isinstance(graph_or_solved, MeshIRGraph):
                raise TypeError(f"Expected SolvedTileGraph or MeshIRGraph, got {type(graph_or_solved).__name__}")
            copied_nodes = [
                replace(nd, inputs=list(nd.inputs), outputs=list(nd.outputs), u=list(nd.u), f=list(nd.f), attrs=dict(nd.attrs))
                for nd in graph_or_solved.nodes
            ]
            copied_values = {
                k: (replace(v, metadata=dict(v.metadata)) if hasattr(v, "metadata") else replace(v))
                for k, v in graph_or_solved.values.items()
            }
            work_graph = graph_or_solved.derive(
                nodes=copied_nodes, values=copied_values, pass_name="CompiledMetalSolvedGraph.copy",
            )
            lift_mesh_ir_to_tile_graph(work_graph)
            _tx_kinds = (
                MG_OP_ALLREDUCE, MG_OP_ROUTER_SUBSPACE_ALLREDUCE, MG_OP_EP_RDMA_DISPATCH,
                MG_OP_EP_RDMA_COMBINE, MG_OP_HIER_SOFTMAX_REDUCE, MG_OP_WEIGHT_RING_FETCH,
                MG_OP_CROSSING_SUM_NORM, MG_OP_CROSSING_SUM_SCONV,
            )
            live_fab, live_caps, live_parts = None, None, None
            if eff_ws > 1 and any(
                getattr(nd, "attrs", {}).get("collective")
                or getattr(nd, "attrs", {}).get("transfer_edge")
                or getattr(nd, "attrs", {}).get("op_kind") == "transfer"
                or getattr(nd, "kind", -1) in _tx_kinds
                for nd in work_graph.nodes
            ):
                from .metal_direct_ring import Mesh0AotSession

                raw_sig = "|".join(f"{i}:{nd.kind}:{nd.inputs}:{nd.outputs}" for i, nd in enumerate(work_graph.nodes))
                gpu_cores = max(8, int(eff_node.total_cus))
                self._direct_ring = Mesh0AotSession(
                    self.device, rank=eff_rank, world_size=eff_ws,
                    comm_id=self._comm_id, graph_sig=raw_sig, gpu_cores=gpu_cores,
                    gen_slots=self._gen_slots, total_crossings=max(1, len(work_graph.nodes)),
                )
                live_fab, live_caps, live_parts = self._direct_ring.build_live_fabric(eff_node)
            solved = compile_to_solved_tile_graph(
                work_graph, eff_node, input_names=input_names, output_names=output_names,
                state_pairs=state_pairs, persistent_ports=persistent_ports,
                fabric=live_fab, dma_caps=live_caps, participants=live_parts,
                world_size=eff_ws, rank=eff_rank, forced_strip_count=forced_strip_count,
                weight_codecs=weight_codecs,
            )

        if packed_weights is None and param_tensors:
            from .codec_algebra import CodecExpr
            from .codec_optimizer import pack_weights_for_solved_graph

            if any(
                isinstance(getattr(op.tile_program, "weight_codec", None), CodecExpr)
                or isinstance(dict(op.attrs).get("weight_codec"), CodecExpr)
                for op in solved.ops
            ):
                packed_weights = pack_weights_for_solved_graph(solved, param_tensors)

        self.solved_tile_graph = solved
        self.packed_weights = packed_weights
        merged_params: dict[str, torch.Tensor] = {}
        if param_tensors:
            merged_params.update(param_tensors)
        if packed_weights is not None and hasattr(packed_weights, "packed_tensors"):
            merged_params.update(packed_weights.packed_tensors)
        self.param_tensors = merged_params
        self.page_table_plan, self.program_id, self.shared_page_table_buf = page_table_plan, program_id, shared_page_table_buf
        self._owned_bufs: list[MetalBuffer] = []
        self._pipelines: list[MetalPipeline] = []
        self._cleanup_fns: list[Callable[[], None]] = []
        self._step_event: MetalSharedEvent = self.device.new_shared_event()
        self._step_gen = 0
        self._inflight: list[MetalPendingStep] = []
        self._arena_buf: MetalBuffer | None = None
        self.arena_bytes = 0
        self.user_input_names: tuple[str, ...] = ()
        self.output_names: tuple[str, ...] = ()
        self._input_bindings: list[tuple[str, _BufBinding]] = []
        self._gen_input_bufs: tuple[tuple[MetalBuffer, ...], ...] = ()
        self._output_specs: list[_OutputSpec] = []
        self._gen_output_bufs: tuple[tuple[MetalBuffer, ...], ...] = ()
        self._persistent_port_bindings: dict[str, _BufBinding] = {}
        self._writebacks: tuple[_MetalBlitStep, ...] = ()
        self._dispatches: tuple[_MetalKernelDispatch, ...] = ()
        self.transfer_edges: tuple[TileTransferEdge, ...] = ()
        self._fused_producer_map: dict[str, str] = {}
        if eff_ws > 1:
            _out_set_fp = set(solved.output_edges)
            _ops_by_id = {op.op_id: op for op in solved.ops}
            for _op in solved.ops:
                if _op.op_kind not in _TRANSFER_OP_KINDS:
                    continue
                _pid = solved.solver_ledger.get("direct_ring_publish", _op.op_id)
                if isinstance(_pid, str) and _pid in _ops_by_id:
                    _pop = _ops_by_id[_pid]
                    if _pop.out_edges and _pop.out_edges[0] not in _out_set_fp and _pop.tile_program is not None and int(_pop.tile_program.batch) == 1:
                        self._fused_producer_map[_op.op_id] = _pid
        self._chained_transfer_map: dict[str, str] = {}
        if eff_ws > 1:
            out_set = set(solved.output_edges)
            cc: dict[str, int] = {}
            for _op in solved.ops:
                for _e in _op.in_edges:
                    cc[_e] = cc.get(_e, 0) + 1
            for _i in range(1, len(solved.ops)):
                _p, _c = solved.ops[_i - 1], solved.ops[_i]
                if (_p.op_kind in _TRANSFER_OP_KINDS and _c.op_kind in _TRANSFER_OP_KINDS
                        and _p.out_edges and _c.in_edges and _p.out_edges[0] == _c.in_edges[0]
                        and _p.out_edges[0] not in out_set and cc.get(_p.out_edges[0], 0) == 1):
                    _p_ex = solved.solver_ledger.get("collective_execution", _p.op_id)
                    _c_ex = solved.solver_ledger.get("collective_execution", _c.op_id)
                    _pwc = str(solved.solver_ledger.get("wire_codec", _p.op_id) or "bf16").lower()
                    _cwc = str(solved.solver_ledger.get("wire_codec", _c.op_id) or "bf16").lower()
                    if ((_p_ex is None or len(_p_ex.stages) == 1) and (_c_ex is None or len(_c_ex.stages) == 1) and _pwc == _cwc):
                        _pck, _, _, _ = _extract_transfer_spec(_p, solved, rank=self.rank, world_size=self.world_size)
                        _cck, _, _, _ = _extract_transfer_spec(_c, solved, rank=self.rank, world_size=self.world_size)
                        if _pwc in ("had8", "had6_pk"):
                            if _pck == "allreduce" and _cck == "allreduce":
                                self._chained_transfer_map[_c.op_id] = _p.op_id
                        elif _pck in ("allreduce", "reducescatter", "allgather", "all_to_all") and _cck in ("allreduce", "allgather"):
                            self._chained_transfer_map[_c.op_id] = _p.op_id
        self._chain_pub_ops: frozenset[str] = frozenset(self._chained_transfer_map.values())
        self.lowered_graph = self._lower_graph_with_transfers(solved, eff_node)
        self.solved_tile_graph = self.lowered_graph.solved_graph
        self.solver_artifacts = self.lowered_graph.artifacts
        self.num_ops = len(self.solved_tile_graph.ops)
        self._verified_sync_edges: tuple[SyncEdge, ...] = ()
        self._compile_runtime()

    @classmethod
    def from_solved_tile_graph(cls, solved: SolvedTileGraph, **kwargs: Any) -> CompiledMetalSolvedGraph:
        return cls(solved, **kwargs)

    @classmethod
    def from_whole_model_bundle(cls, bundle: Any, **kwargs: Any) -> CompiledMetalSolvedGraph:
        from .codec_algebra import resolve_target_node

        kw = dict(kwargs)
        kw.setdefault("packed_weights", getattr(bundle, "packed_weights", None))
        if "node_arch" not in kw and getattr(bundle, "node_sku", None):
            kw["node_arch"] = resolve_target_node(bundle.node_sku)
        return cls(bundle.solved_graph, **kw)

    def _lower_graph_with_transfers(self, solved: SolvedTileGraph, node: NodeArch) -> LoweredSolvedGraph:
        if self.world_size == 1:
            solved = replace(
                solved,
                ops=tuple(
                    replace(
                        op,
                        tile_program=replace(
                            op.tile_program,
                            metadata=tuple((k, v) for k, v in op.tile_program.metadata if k != "direct_ring_publish"),
                        ),
                    )
                    if (op.tile_program is not None and dict(op.tile_program.metadata).get("direct_ring_publish"))
                    else op
                    for op in solved.ops
                ),
            )
        if not any(op.op_kind in _TRANSFER_OP_KINDS for op in solved.ops):
            return lower_solved_tile_graph(solved, node)
        fused_prod_ids = set(self._fused_producer_map.values())
        comp_ops: list[SolvedTileOp] = []
        updated_ops_by_id: dict[str, SolvedTileOp] = {}
        for op in solved.ops:
            if op.op_kind in _TRANSFER_OP_KINDS:
                continue
            if op.op_id in fused_prod_ids and op.tile_program is not None:
                p = op.tile_program
                md = tuple((k, v) for k, v in p.metadata if k != "direct_ring_publish") + (("direct_ring_publish", True),)
                op = replace(op, tile_program=replace(p, metadata=md))
            comp_ops.append(op)
            updated_ops_by_id[op.op_id] = op
        comp = lower_solved_tile_graph(replace(solved, ops=tuple(comp_ops)), node)
        by_id = dict(comp.artifacts)
        comp_ops_final = {op.op_id: op for op in comp.solved_graph.ops}
        merged: list[tuple[str, LoweredDispatchArtifact]] = []
        final_ops: list[SolvedTileOp] = []
        for op in solved.ops:
            if op.op_kind in _TRANSFER_OP_KINDS:
                ck, mk, ws, edge = _extract_transfer_spec(op, solved, rank=self.rank, world_size=self.world_size)
                solved_wc_name = str(solved.solver_ledger.get("wire_codec", op.op_id) or ws.name)
                base_plan = op.plan or (op.tile_program.selected_plan if op.tile_program is not None else None)
                plan = base_plan if base_plan is not None else ParetoTilePlan(
                    "metal_transfer", 1, 1, 1, 1, 1, 1, False, 0, 0, 0, 0, 0, 1, 1, 0.0, float(op.est_us), False,
                    bank_conflict_degree=1, exec_mode="vector", lowering_isa=op.lowering_isa,
                    exec_codomain=str(op.out_state.exec_codomain), lut_sram_bytes=0,
                )
                frontier = (
                    op.tile_program.pareto_frontier
                    if (op.tile_program is not None and op.tile_program.pareto_frontier)
                    else (plan,)
                )
                merged.append((
                    op.op_id,
                    LoweredDispatchArtifact(
                        op.lowering_isa, plan, node.sku_id, float(op.est_us), 1, (f"metal_transfer_{ck}",), (),
                        frontier=frontier,
                        metadata=(
                            ("op_kind", op.op_kind), ("collective_kind", ck), ("monoid_kind", mk),
                            ("wire_codec", solved_wc_name), ("world_size", self.world_size), ("edge_id", edge.edge_id),
                        ),
                    ),
                ))
                final_ops.append(op if op.plan is not None else replace(op, plan=plan))
            else:
                merged.append((op.op_id, by_id[op.op_id]))
                final_ops.append(comp_ops_final.get(op.op_id, updated_ops_by_id[op.op_id]))
        updated_solved = replace(solved, ops=tuple(final_ops))
        return replace(comp, solved_graph=updated_solved, artifacts=tuple(merged))

    def _alloc_owned(self, nbytes: int) -> MetalBuffer:
        buf = self.device.alloc_buffer(max(_ARENA_ALIGN_BYTES, int(nbytes)))
        self._owned_bufs.append(buf)
        return buf

    def _compile_runtime(self) -> None:
        solved, edges, ports = self.solved_tile_graph, self.solved_tile_graph.edges, tuple(self.solved_tile_graph.persistent_state_ports)
        use_pt = self.page_table_plan is not None
        prog_off: dict[str, int] = {}
        pers_off: dict[str, int] = {}
        if use_pt:
            pt = self.page_table_plan
            assert pt is not None
            if self.program_id is None:
                if len(pt.program_ids) != 1:
                    raise ValueError("program_id required for multi-program CooperativePageTablePlan")
                self.program_id = pt.program_ids[0]
            prog_off, pers_off = dict(pt.program_buffer_offsets[self.program_id]), dict(pt.persistent_offsets)
            if self.shared_page_table_buf is None:
                self.shared_page_table_buf = self._alloc_owned(int(pt.total_page_table_bytes))
            elif self.shared_page_table_buf.nbytes < int(pt.total_page_table_bytes):
                raise ValueError("shared_page_table_buf smaller than total_page_table_bytes")
            self.arena_bytes, self._arena_buf = 0, None
        else:
            self.arena_bytes = int(solved.total_arena_bytes)
            self._arena_buf = self._alloc_owned(self.arena_bytes) if self.arena_bytes > 0 else None

        edge_b: dict[str, _BufBinding] = {}
        scratch_b: dict[str, _BufBinding] = {}
        wb_pairs: list[tuple[str, str, int]] = []

        for p in ports:
            in_e, out_e = edges.get(p.in_edge), edges.get(p.out_edge)
            psz = max(int(p.size_bytes), int(in_e.nbytes) if in_e else 0, int(out_e.nbytes) if out_e else 0, _ARENA_ALIGN_BYTES)
            if p.port_id not in self._persistent_port_bindings:
                if use_pt:
                    assert self.shared_page_table_buf is not None
                    self._persistent_port_bindings[p.port_id] = _BufBinding(self.shared_page_table_buf, int(pers_off[p.port_id]), psz)
                else:
                    self._persistent_port_bindings[p.port_id] = _BufBinding(self._alloc_owned(psz), 0, psz)
            pb = self._persistent_port_bindings[p.port_id]
            if p.in_edge in edges and p.out_edge in edges and p.in_edge != p.out_edge:
                edge_b[p.in_edge] = pb
                wb_pairs.append((p.out_edge, p.in_edge, min(int(edges[p.in_edge].nbytes), int(edges[p.out_edge].nbytes))))
            elif p.in_edge in edges:
                edge_b[p.in_edge] = pb
            elif p.out_edge in edges:
                edge_b[p.out_edge] = pb

        for nm in (*solved.weight_edges, *self.param_tensors.keys()):
            if nm not in edge_b and nm in self.param_tensors and nm in edges:
                t = self.param_tensors[nm]
                t_bytes = int(t.numel() * t.element_size())
                is_packed_stream = self.packed_weights is not None and nm in getattr(self.packed_weights, "entries", {}) and bool(getattr(self.packed_weights.entries[nm], "stream_offsets", ()))
                sz = max(16, t_bytes) if is_packed_stream else max(int(edges[nm].nbytes), t_bytes)
                wb = self._alloc_owned(sz)
                wb.copy_from_tensor(t)
                edge_b[nm] = _BufBinding(wb, 0, sz)

        port_ins = {p.in_edge for p in ports}
        self.user_input_names = tuple(nm for nm in solved.input_edges if nm not in self.param_tensors and nm not in port_ins)
        self._input_bindings = []
        for nm in self.user_input_names:
            if nm not in edge_b:
                sz = max(16, int(edges[nm].nbytes))
                edge_b[nm] = _BufBinding(self._alloc_owned(sz), 0, sz)
            self._input_bindings.append((nm, edge_b[nm]))

        for nm, se in edges.items():
            if nm in edge_b:
                continue
            if use_pt and nm in prog_off:
                assert self.shared_page_table_buf is not None
                edge_b[nm] = _BufBinding(self.shared_page_table_buf, int(prog_off[nm]), int(se.nbytes))
            elif not use_pt and self._arena_buf is not None and int(se.arena_offset_bytes) >= 0:
                edge_b[nm] = _BufBinding(self._arena_buf, int(se.arena_offset_bytes), int(se.nbytes))
            else:
                sz = max(16, int(se.nbytes))
                edge_b[nm] = _BufBinding(self._alloc_owned(sz), 0, sz)

        for sp in solved.scratch_specs:
            sid = sp.scratch_id
            if use_pt and sid in prog_off:
                assert self.shared_page_table_buf is not None
                scratch_b[sid] = _BufBinding(self.shared_page_table_buf, int(prog_off[sid]), int(sp.size_bytes))
            elif not use_pt and self._arena_buf is not None and sid in solved.scratch_offsets:
                scratch_b[sid] = _BufBinding(self._arena_buf, int(solved.scratch_offsets[sid]), int(sp.size_bytes))

        self.output_names = tuple(solved.output_edges)
        self._output_specs = [_OutputSpec(nm, edge_b[nm], tuple(int(d) for d in edges[nm].shape), _edge_torch_dtype(edges[nm].state)) for nm in self.output_names]
        self._gen_input_bufs = tuple(tuple(self._alloc_owned(max(16, b.nbytes)) for _nm, b in self._input_bindings) for _ in range(self._gen_slots))
        self._gen_output_bufs = tuple(tuple(self._alloc_owned(max(16, sp.binding.nbytes)) for sp in self._output_specs) for _ in range(self._gen_slots))
        self._writebacks = tuple(
            _MetalBlitStep(edge_b[s].buf, edge_b[s].offset, edge_b[d].buf, edge_b[d].offset, sz)
            for s, d, sz in wb_pairs
            if sz > 0 and (edge_b[s].buf is not edge_b[d].buf or edge_b[s].offset != edge_b[d].offset)
        )

        verify_solved_sync_edges(solved.sync_edges, [op.op_id for op in solved.ops])
        ctx = _DispatchContext(solved, self.device, edge_b, scratch_b, self._owned_bufs, self._cleanup_fns, packed_weights=self.packed_weights)
        dispatches: list[_MetalKernelDispatch] = []
        op_dispatch_pos: dict[str, tuple[int, SolvedTileOp]] = {}
        op_dispatch_span: dict[str, tuple[int, int]] = {}
        op_is_transfer: dict[str, bool] = {}
        xfers: list[TileTransferEdge] = []
        with solved.solver_ledger.discharge_scope(
            scope=SCOPE_EXECUTION_BACKEND, consumer_name="CompiledMetalSolvedGraph",
        ) as receipt:
            if self.world_size == 1:
                if receipt.has("fabric_topology", "graph"):
                    receipt.acknowledge("fabric_topology", "graph", reason="world_size==1 single-rank execution")
                if receipt.has("dma_caps", "graph"):
                    receipt.acknowledge("dma_caps", "graph", reason="world_size==1 single-rank execution")
            else:
                receipt.consume_optional("fabric_topology", "graph")
                receipt.consume_optional("dma_caps", "graph")
            for op, (art_id, art) in zip(solved.ops, self.solver_artifacts):
                if art_id != op.op_id:
                    raise RuntimeError(f"Artifact order mismatch: {op.op_id!r} != {art_id!r}")
                if op.op_kind in _TRANSFER_OP_KINDS:
                    op_is_transfer[op.op_id] = True
                    xd, xe = self._compile_transfer_op(op, ctx, dispatches, op_dispatch_pos, receipt)
                    xfers.append(xe)
                    if xd:
                        start_idx = len(dispatches)
                        end_idx = start_idx + len(xd) - 1
                        op_dispatch_pos[op.op_id] = (end_idx, op)
                        op_dispatch_span[op.op_id] = (start_idx, end_idx)
                    dispatches.extend(xd)
                    continue
                builder = _APPLE_DISPATCH_BUILDERS.get(art.isa)
                if builder is None:
                    raise RuntimeError(f"Op {op.op_id!r} lowered to non-Apple ISA {art.isa.value!r}")
                if art.isa in (LoweringISA.APPLE_ANE, LoweringISA.APPLE_SME2):
                    pmap: dict[str, MetalPipeline] = {}
                else:
                    if art.metallib_bytes is None:
                        raise RuntimeError(f"Op {op.op_id!r} ({art.isa.value}) missing metallib_bytes")
                    pmap = self.device.compile_metallib_pipelines(art.metallib_bytes, art.kernel_names, target_arch=self.node_arch.sku_id, toolchain_hash=art.isa.value)
                    self._pipelines.extend(pmap.values())
                prog = _resolve_op_prog(op)
                op_d = builder(op, art, prog, pmap, ctx)
                ind: IndirectGridSpec | None = extract_indirect_grid_spec(op.attrs, prog)
                if ind is not None and op_d:
                    ib = ctx.edge_bindings.get(ind.indirect_edge) or ctx.scratch_bindings.get(ind.indirect_edge)
                    if ib is not None:
                        ioff = int(ib.offset) + int(ind.offset_bytes)
                        if ioff < 0 or (ioff % 4) != 0 or ioff + _MTL_INDIRECT_ARGS_BYTES > ib.buf.nbytes:
                            raise ValueError(f"Invalid indirect dispatch range for {op.op_id!r}")
                        op_d[0] = replace(op_d[0], indirect_buffer=ib.buf, indirect_offset_bytes=ioff)
                    elif ({str(k) for k, _ in op.attrs} | {str(k) for k, _ in prog.metadata}) & {"indirect_grid_spec", "indirect_grid_edge", "indirect_edge"}:
                        raise KeyError(f"Unbound indirect grid edge {ind.indirect_edge!r} for {op.op_id!r}")
                if op_d:
                    start_idx = len(dispatches)
                    end_idx = start_idx + len(op_d) - 1
                    op_dispatch_pos[op.op_id] = (end_idx, op)
                    op_dispatch_span[op.op_id] = (start_idx, end_idx)
                dispatches.extend(op_d)
        fence_insertions: list[tuple[int, _MetalKernelDispatch]] = []
        for sync_edge in solved.sync_edges:
            if sync_edge.sync_domain is SyncDomainKind.CUDA_IPC_EVENT:
                raise SyncTypestateError(
                    f"CUDA-only SyncEdge domain {sync_edge.sync_domain.value!r} cannot execute on Metal runtime ({sync_edge.src_op_id!r} -> {sync_edge.dst_op_id!r})"
                )
            if (sync_edge.is_cross_rank or sync_edge.sync_domain is SyncDomainKind.RDMA_DMA_COMPLETION) and self.world_size > 1:
                if not (op_is_transfer.get(sync_edge.src_op_id, False) or op_is_transfer.get(sync_edge.dst_op_id, False)):
                    raise SyncTypestateError(
                        f"Cross-rank SyncEdge ({sync_edge.src_op_id!r} -> {sync_edge.dst_op_id!r}, domain={sync_edge.sync_domain.value!r}) "
                        f"has no transfer/RDMA endpoint for world_size={self.world_size}"
                    )
            src_span = op_dispatch_span.get(sync_edge.src_op_id)
            dst_span = op_dispatch_span.get(sync_edge.dst_op_id)
            if src_span is not None and dst_span is not None:
                if src_span[1] >= dst_span[0]:
                    raise SyncTypestateError(
                        f"SyncEdge ({sync_edge.src_op_id!r} -> {sync_edge.dst_op_id!r}) violates Metal serial dispatch order "
                        f"({src_span[1]} >= {dst_span[0]})"
                    )
                if sync_edge.is_cross_engine or sync_edge.sync_domain is SyncDomainKind.HOST_ENGINE_FENCE:
                    has_fence = any(dispatches[i].host_fn is not None for i in range(src_span[0], dst_span[1] + 1))
                    if not has_fence:
                        fence_insertions.append((
                            dst_span[0],
                            _MetalKernelDispatch(
                                f"__sync_fence_{sync_edge.src_op_id}_to_{sync_edge.dst_op_id}",
                                LoweringISA.APPLE_AIR_SIMT,
                                None,
                                (1, 1, 1),
                                (1, 1, 1),
                                (),
                                host_fn=lambda: None,
                                label=f"host_engine_fence:{sync_edge.edge_name}",
                            ),
                        ))
        if fence_insertions:
            for ins_idx, fence_d in sorted(fence_insertions, key=lambda item: item[0], reverse=True):
                dispatches.insert(ins_idx, fence_d)
        self._verified_sync_edges = tuple(solved.sync_edges)
        self._dispatches, self.transfer_edges = tuple(dispatches), tuple(xfers)
        if self._direct_ring is not None:
            self._direct_ring.finalize()

    def _ensure_direct_ring_session(self) -> Any:
        if self._direct_ring is None:
            from .metal_direct_ring import Mesh0DirectRingSession

            sig = "|".join(f"{op.op_id}:{op.op_kind}:{op.in_edges}:{op.out_edges}" for op in self.solved_tile_graph.ops)
            gpu_cores = max(8, int(self.node_arch.total_cus))
            n_crossings = sum(1 for op in self.solved_tile_graph.ops if op.op_kind in _TRANSFER_OP_KINDS)
            self._direct_ring = Mesh0DirectRingSession(
                self.device, rank=self.rank, world_size=self.world_size,
                comm_id=self._comm_id, graph_sig=sig, gpu_cores=gpu_cores,
                gen_slots=self._gen_slots, total_crossings=max(1, n_crossings),
            )
        return self._direct_ring

    def _compile_transfer_op(
        self,
        op: SolvedTileOp,
        ctx: _DispatchContext,
        dispatches: list[_MetalKernelDispatch],
        op_dispatch_pos: dict[str, tuple[int, SolvedTileOp]],
        receipt: Any,
    ) -> tuple[list[_MetalKernelDispatch], TileTransferEdge]:
        if not op.in_edges or not op.out_edges:
            raise ValueError(f"Transfer op {op.op_id!r} requires input and output edges")
        in_b, out_b = ctx.edge_binding(op.in_edges[0]), ctx.edge_binding(op.out_edges[0])
        ck, mk, _wspec, edge = _extract_transfer_spec(op, ctx.solved, rank=self.rank, world_size=self.world_size)
        if self.world_size == 1:
            receipt.acknowledge("crossing_transport", op.op_id, reason="world_size==1 local blit")
            receipt.acknowledge("collective_execution", op.op_id, reason="world_size==1 local blit")
            if receipt.has("wire_codec", op.op_id):
                receipt.acknowledge("wire_codec", op.op_id, reason="world_size==1 local blit")
            if in_b.buf is out_b.buf and in_b.offset == out_b.offset:
                return ([], edge)
            return ([_MetalKernelDispatch(op.op_id, op.lowering_isa, None, (1, 1, 1), (1, 1, 1), ((0, in_b.buf, in_b.offset), (1, out_b.buf, out_b.offset)), blit_step=_MetalBlitStep(in_b.buf, in_b.offset, out_b.buf, out_b.offset, min(in_b.nbytes, out_b.nbytes)), label=f"transfer_{ck}_blit")], edge)

        if mk not in ("c0_sum", "c0_max", "c0_min", "overwrite"):
            raise RuntimeError(f"Unsupported multi-rank AOT collective monoid={mk!r} for {op.op_id!r}")

        from .metal_direct_ring import build_transfer_bindings, compile_mesh0_aot_collective_metallib

        cexec = receipt.consume("collective_execution", op.op_id)
        wire_codec = str(receipt.consume("wire_codec", op.op_id) or "bf16").strip().lower()
        receipt.consume_optional("crossing_transport", op.op_id)
        receipt.consume_optional("direct_ring_publish", op.op_id)
        if not getattr(cexec, "stages", ()):
            raise RuntimeError(f"CollectiveExecutionPlan for {op.op_id!r} has 0 stages")

        session = self._ensure_direct_ring_session()
        in_dt = _edge_torch_dtype(op.in_state)
        dtype_str = "fp32" if in_dt == torch.float32 else "bf16"
        elem_b = 4 if dtype_str == "fp32" else 2

        if len(cexec.stages) > 1:
            row_bytes = max(elem_b, int(cexec.row_bytes))
            out_dispatches = []
            for st in cexec.stages:
                st_id = f"{op.op_id}__s{st.stage_idx}_{st.role}"
                sh_bytes = max(elem_b, int(st.shard_bytes))
                sh_elems = max(1, sh_bytes // elem_b)
                rx_off_b = int(st.row_offset) * row_bytes
                tx_off_b = int(st.tx_row_offset) * row_bytes
                crossing = session.register_crossing(
                    op_id=st_id, stage_plan=st, fused_producer_op_id=None,
                    total_elems=sh_elems, dtype_str=dtype_str, monoid_kind=mk,
                    grid_x=int(st.shard_pages), grid_y=1,
                    in_bytes=sh_bytes, out_bytes=sh_bytes, participants=cexec.participants,
                )
                if crossing.await_mode == "noop" and not crossing.has_tx:
                    continue
                if st.role == "all_gather" or int(st.skip_own_add) == 2:
                    tx_buf_s, tx_off_s = out_b.buf, out_b.offset + tx_off_b
                    loc_buf_s, loc_off_s = out_b.buf, out_b.offset + rx_off_b
                else:
                    if int(st.src_stage_idx) < 0:
                        tx_buf_s, tx_off_s = in_b.buf, in_b.offset + tx_off_b
                    else:
                        tx_buf_s, tx_off_s = out_b.buf, out_b.offset + tx_off_b
                    if int(st.own_stage_idx) < 0:
                        loc_buf_s, loc_off_s = in_b.buf, in_b.offset + rx_off_b
                    else:
                        loc_buf_s, loc_off_s = out_b.buf, out_b.offset + rx_off_b
                dst_buf_s, dst_off_s = out_b.buf, out_b.offset + rx_off_b
                if crossing.await_mode == "copy_local" and not crossing.has_tx:
                    if loc_buf_s is not dst_buf_s or loc_off_s != dst_off_s:
                        out_dispatches.append(
                            _MetalKernelDispatch(
                                f"{st_id}__bye_copy", op.lowering_isa, None, (1, 1, 1), (1, 1, 1),
                                ((0, loc_buf_s, loc_off_s), (1, dst_buf_s, dst_off_s)),
                                blit_step=_MetalBlitStep(loc_buf_s, loc_off_s, dst_buf_s, dst_off_s, sh_bytes),
                                label=f"aot_bye_copy_{st.role}",
                            )
                        )
                    continue
                st_wc = str(getattr(st, "wire_codec", wire_codec) or "bf16").strip().lower()
                loc_cached = (loc_off_s % (2 if st_wc in ("had8", "had6_pk") else 8)) == 0
                blob, (kick_nm, fold_nm) = compile_mesh0_aot_collective_metallib(
                    dtype=dtype_str, monoid_kind=mk, await_mode=crossing.await_mode,
                    n_peers=crossing.n_peers, local_cached=loc_cached,
                    sharded_tx=False, chain_pub=False, wire_codec=st_wc, validate=True,
                )
                pmap = self.device.compile_metallib_pipelines(blob, (kick_nm, fold_nm), target_arch=self.node_arch.sku_id, toolchain_hash="mesh0_aot_v2")
                self._pipelines.extend(pmap.values())
                kick_gen, fold_gen = build_transfer_bindings(
                    session, crossing, in_buf=tx_buf_s, in_off=tx_off_s,
                    out_buf=dst_buf_s, out_off=dst_off_s, local_cached=loc_cached, chain_pub=False,
                    local_in_buf=loc_buf_s, local_in_off=loc_off_s,
                )
                st_tg_x = 256 if st_wc in ("had8", "had6_pk") else 32
                if crossing.has_tx:
                    out_dispatches.append(
                        _MetalKernelDispatch(
                            f"{st_id}__stage_kick", op.lowering_isa, pmap[kick_nm],
                            (crossing.tx_pages, 1, 1), (st_tg_x, 1, 1), kick_gen[0],
                            label=f"aot_stage_kick_{st.role}", gen_buffer_bindings=kick_gen,
                        )
                    )
                if crossing.await_mode != "noop":
                    out_dispatches.append(
                        _MetalKernelDispatch(
                            f"{st_id}__await_fold", op.lowering_isa, pmap[fold_nm],
                            (crossing.pages_per_frame, 1, 1), (st_tg_x, 1, 1), fold_gen[0],
                            label=f"aot_await_{st.role}", gen_buffer_bindings=fold_gen,
                        )
                    )
            return out_dispatches, edge

        st0 = cexec.stages[0]
        xfer_bytes = min(in_b.nbytes, out_b.nbytes)
        total_elems = max(1, xfer_bytes // elem_b)
        ppf = max(1, int(st0.shard_pages))

        fused_prod_id = self._fused_producer_map.get(op.op_id)
        if fused_prod_id is not None and ck not in ("allreduce", "allgather", "broadcast", "p2p"):
            fused_prod_id = None
        chained_prev_id = self._chained_transfer_map.get(op.op_id)
        if chained_prev_id is not None and ck not in ("allreduce", "allgather", "broadcast", "p2p"):
            chained_prev_id = None
        if fused_prod_id is not None and fused_prod_id in op_dispatch_pos:
            p_idx, p_op = op_dispatch_pos[fused_prod_id]
            p_disp = dispatches[p_idx]
            if p_disp.isa in (LoweringISA.APPLE_AIR_NAX_FULLK, LoweringISA.APPLE_AIR_NAX_KS4, LoweringISA.APPLE_AIR_NAX_CODEC, LoweringISA.APPLE_AIR_SPLIT_REDUCE, LoweringISA.APPLE_AIR_SG8X8, LoweringISA.APPLE_AIR_SIMT):
                row_grid, col_grid = int(p_disp.grid[0]), int(p_disp.grid[1])
            else:
                row_grid, col_grid = int(p_disp.grid[1]), int(p_disp.grid[0])
            crossing = session.register_crossing(
                op_id=op.op_id, stage_plan=st0, fused_producer_op_id=fused_prod_id,
                total_elems=total_elems, dtype_str=dtype_str, monoid_kind=mk,
                grid_x=row_grid, grid_y=col_grid,
                in_bytes=in_b.nbytes, out_bytes=out_b.nbytes, participants=cexec.participants,
            )
            gen_p_binds: list[tuple[tuple[int, MetalBuffer, int], ...]] = []
            for g in range(self._gen_slots):
                if p_disp.arg_schema:
                    overrides: dict[str, _BufBinding] = {
                        "Y": _BufBinding(crossing.tx_bufs[g], 0, crossing.tx_bufs[g].nbytes),
                        "O": _BufBinding(crossing.tx_bufs[g], 0, crossing.tx_bufs[g].nbytes),
                        "pub_ring": _BufBinding(session.gpu_ring_buf, session.gpu_ring_bias, session.gpu_ring_buf.nbytes),
                        "pub_done": _BufBinding(crossing.pub_done_bufs[g], 0, crossing.pub_done_bufs[g].nbytes),
                        "pub_cfg": _BufBinding(crossing.pub_cfg_bufs[g], 0, crossing.pub_cfg_bufs[g].nbytes),
                    }
                    b_by_idx = {idx: (buf, off) for idx, buf, off in p_disp.buffer_bindings}
                    buf_slot = 0
                    for ak, _aty, anm in p_disp.arg_schema:
                        if ak not in ("buf_r", "buf_w", "buf_rw", "const_f32"):
                            continue
                        if anm == "PARTIAL" and buf_slot in b_by_idx:
                            pb_buf, pb_off = b_by_idx[buf_slot]
                            overrides["PARTIAL"] = _BufBinding(pb_buf, pb_off, pb_buf.nbytes - pb_off)
                        buf_slot += 1
                    gb = ctx.bind_from_arg_schema(p_op, p_disp.arg_schema, named_overrides=overrides)
                else:
                    y_slot = len(p_op.in_edges)
                    base_b = [(idx, b, off) for idx, b, off in p_disp.buffer_bindings if idx != y_slot]
                    base_b.extend((
                        (y_slot, crossing.tx_bufs[g], 0),
                        (y_slot + 1, session.gpu_ring_buf, session.gpu_ring_bias),
                        (y_slot + 2, crossing.pub_done_bufs[g], 0),
                        (y_slot + 3, crossing.pub_cfg_bufs[g], 0),
                    ))
                    base_b.sort(key=lambda t: t[0])
                    gb = tuple(base_b)
                gen_p_binds.append(gb)
            dispatches[p_idx] = replace(p_disp, buffer_bindings=gen_p_binds[0], gen_buffer_bindings=tuple(gen_p_binds))
        elif chained_prev_id is not None and chained_prev_id in op_dispatch_pos:
            fused_prod_id = chained_prev_id
            p_idx, _p_op = op_dispatch_pos[chained_prev_id]
            p_disp = dispatches[p_idx]
            crossing = session.register_crossing(
                op_id=op.op_id, stage_plan=st0, fused_producer_op_id=chained_prev_id,
                total_elems=total_elems, dtype_str=dtype_str, monoid_kind=mk,
                grid_x=int(p_disp.grid[0]), grid_y=1,
                in_bytes=in_b.nbytes, out_bytes=out_b.nbytes, participants=cexec.participants,
            )
            pub_base = 6
            prev_gens = p_disp.gen_buffer_bindings or (p_disp.buffer_bindings,) * self._gen_slots
            new_prev_gens: list[tuple[tuple[int, MetalBuffer, int], ...]] = []
            for g in range(self._gen_slots):
                nb = [(idx, b, off) for idx, b, off in prev_gens[g] if idx not in (2, pub_base, pub_base + 1, pub_base + 2)]
                nb.extend((
                    (2, crossing.tx_bufs[g], 0),
                    (pub_base, session.gpu_ring_buf, session.gpu_ring_bias),
                    (pub_base + 1, crossing.pub_done_bufs[g], 0),
                    (pub_base + 2, crossing.pub_cfg_bufs[g], 0),
                ))
                nb.sort(key=lambda t: t[0])
                new_prev_gens.append(tuple(nb))
            dispatches[p_idx] = replace(p_disp, buffer_bindings=new_prev_gens[0], gen_buffer_bindings=tuple(new_prev_gens))
        else:
            fused_prod_id = None
            crossing = session.register_crossing(
                op_id=op.op_id, stage_plan=st0, fused_producer_op_id=None,
                total_elems=total_elems, dtype_str=dtype_str, monoid_kind=mk,
                grid_x=ppf, grid_y=1,
                in_bytes=in_b.nbytes, out_bytes=out_b.nbytes, participants=cexec.participants,
            )

        is_sharded_in = ck in ("reducescatter", "all_to_all")
        local_in_off = (self.rank * crossing.shard_bytes) if is_sharded_in else 0
        st0_wc = str(getattr(st0, "wire_codec", wire_codec) or "bf16").strip().lower()
        if st0_wc in ("had8", "had6_pk"):
            local_cached = False
        else:
            local_cached = (fused_prod_id is None) and (((in_b.offset + local_in_off) % 8) == 0)
        chain_pub = op.op_id in self._chain_pub_ops
        blob, (kick_nm, fold_nm) = compile_mesh0_aot_collective_metallib(
            dtype=dtype_str, monoid_kind=mk, await_mode=crossing.await_mode,
            n_peers=crossing.n_peers, local_cached=local_cached,
            sharded_tx=crossing.sharded_tx, chain_pub=chain_pub, wire_codec=st0_wc, validate=True,
        )
        pmap = self.device.compile_metallib_pipelines(blob, (kick_nm, fold_nm), target_arch=self.node_arch.sku_id, toolchain_hash="mesh0_aot_v2")
        self._pipelines.extend(pmap.values())

        kick_gen, fold_gen = build_transfer_bindings(
            session, crossing, in_buf=in_b.buf, in_off=in_b.offset,
            out_buf=out_b.buf, out_off=out_b.offset, local_cached=local_cached, chain_pub=chain_pub,
        )
        out_dispatches = []
        tg_x = 256 if st0_wc in ("had8", "had6_pk") else 32
        if crossing.has_tx and fused_prod_id is None:
            out_dispatches.append(
                _MetalKernelDispatch(
                    f"{op.op_id}__stage_kick", op.lowering_isa, pmap[kick_nm],
                    (crossing.tx_pages, 1, 1), (tg_x, 1, 1), kick_gen[0],
                    label=f"aot_stage_kick_{ck}", gen_buffer_bindings=kick_gen,
                )
            )
        await_grid_x = (self.world_size * crossing.pages_per_frame) if crossing.await_mode == "gather" else crossing.pages_per_frame
        skip_copy_local = (
            crossing.await_mode == "copy_local"
            and not chain_pub
            and fused_prod_id is None
            and in_b.buf is out_b.buf
            and in_b.offset == out_b.offset
        )
        if not skip_copy_local:
            out_dispatches.append(
                _MetalKernelDispatch(
                    f"{op.op_id}__await_fold", op.lowering_isa, pmap[fold_nm],
                    (await_grid_x, 1, 1), (tg_x, 1, 1), fold_gen[0],
                    label=f"aot_await_{ck}", gen_buffer_bindings=fold_gen,
                )
            )
        return out_dispatches, edge

    @property
    def direct_ring_summary(self) -> dict[str, Any]:
        dr = self._direct_ring
        if dr is None:
            return {"active": False, "gen_slots": self._gen_slots, "mid_graph_waits": sum(1 for d in self._dispatches if d.host_fn is not None), "crossings": []}
        return {
            "active": True,
            "is_direct_nhi": dr.caps.is_direct_nhi,
            "is_aot_nhi": dr.caps.is_aot_nhi,
            "hop_alpha_us": dr.caps.hop_alpha_us,
            "doorbell_alpha_us": dr.caps.doorbell_alpha_us,
            "lane_wr_depth": dr.caps.lane_wr_depth,
            "gen_slots": dr.gen_slots,
            "mid_graph_waits": sum(1 for d in self._dispatches if d.host_fn is not None),
            "crossings": [
                {
                    "op_id": c.op_id,
                    "fused_producer": c.fused_producer_op_id,
                    "strip_count": c.strip_count,
                    "pages_per_frame": c.pages_per_frame,
                    "xfer_bytes": c.xfer_bytes,
                    "wire_codec": c.wire_codec,
                }
                for c in dr.crossings
            ],
        }

    @property
    def dispatch_count(self) -> int:
        return len(self._dispatches)

    @property
    def kernel_names(self) -> tuple[str, ...]:
        return tuple(d.pipeline.kernel_name if d.pipeline is not None else (d.label or d.op_id) for d in self._dispatches)

    def persistent_state_view(self, port_id: str, shape: Sequence[int] | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        if port_id not in self._persistent_port_bindings:
            raise KeyError(f"Unknown persistent state port {port_id!r}")
        b = self._persistent_port_bindings[port_id]
        eff_sh = tuple(int(d) for d in shape) if shape is not None else None
        eff_dt = dtype
        if eff_sh is None or eff_dt is None:
            mp = next((p for p in self.solved_tile_graph.persistent_state_ports if p.port_id == port_id), None)
            se = (self.solved_tile_graph.edges.get(mp.in_edge) or self.solved_tile_graph.edges.get(mp.out_edge)) if mp else None
            eff_sh = eff_sh or (tuple(int(d) for d in se.shape) if (se and se.shape) else (b.nbytes,))
            eff_dt = eff_dt or (_edge_torch_dtype(se.state) if se else torch.bfloat16)
        return b.buf.as_tensor(eff_sh, eff_dt, b.offset)

    def submit_step(self, *inputs: torch.Tensor) -> MetalPendingStep:
        """Waitlessly encode & asynchronously commit one full multi-rank graph step."""
        if len(inputs) != len(self._input_bindings):
            raise ValueError(f"Expected {len(self._input_bindings)} inputs ({self.user_input_names}), got {len(inputs)}")
        while len(self._inflight) >= self._gen_slots - 1:
            self.wait_step(self._inflight[0])
        step_gen = self._step_gen
        self._step_gen += 1
        g_slot = step_gen % self._gen_slots
        in_ring = self._gen_input_bufs[g_slot]
        for t, ib in zip(inputs, in_ring):
            ib.copy_from_tensor(t, 0)
        if self._direct_ring is not None:
            self._direct_ring.prepare_step(step_gen)

        res_ext = self._direct_ring.rx_resident_resources if self._direct_ring is not None else None
        enc = self.device.new_command_encoder(resident_resources=res_ext)
        if step_gen > 0:
            enc.encode_wait_event(self._step_event, step_gen)
        has_gpu = False
        for (_nm, dst_b), src_ib in zip(self._input_bindings, in_ring):
            enc.blit_copy(src_ib, 0, dst_b.buf, dst_b.offset, dst_b.nbytes)
            has_gpu = True
        for d in self._dispatches:
            if d.blit_step is not None:
                bs = d.blit_step
                if bs.size > 0 and (bs.src_buf is not bs.dst_buf or bs.src_offset != bs.dst_offset):
                    enc.blit_copy(bs.src_buf, bs.src_offset, bs.dst_buf, bs.dst_offset, bs.size)
                    has_gpu = True
            elif d.host_fn is not None:
                if has_gpu:
                    enc.commit_async().wait()
                    enc = self.device.new_command_encoder(resident_resources=res_ext)
                    has_gpu = False
                d.host_fn()
            else:
                if d.pipeline is None:
                    raise RuntimeError(f"Dispatch {d.op_id!r} missing pipeline and host_fn")
                binds = d.gen_buffer_bindings[g_slot] if d.gen_buffer_bindings else d.buffer_bindings
                if d.indirect_buffer is not None:
                    enc.dispatch_indirect(d.pipeline, binds, d.indirect_buffer, d.indirect_offset_bytes, d.threadgroup, const_bindings=d.const_bindings)
                else:
                    enc.set_pipeline(d.pipeline)
                    for idx, buf, off in binds:
                        enc.set_buffer(buf, off, idx)
                    for idx, raw in d.const_bindings:
                        enc.set_bytes(raw, idx)
                    enc.dispatch(d.grid, d.threadgroup)
                has_gpu = True
        for wb in self._writebacks:
            enc.blit_copy(wb.src_buf, wb.src_offset, wb.dst_buf, wb.dst_offset, wb.size)
        for sp, out_ob in zip(self._output_specs, self._gen_output_bufs[g_slot]):
            enc.blit_copy(sp.binding.buf, sp.binding.offset, out_ob, 0, sp.binding.nbytes)
        pending = MetalPendingStep(step_gen, g_slot, enc.commit_async(self._step_event, step_gen + 1))
        self._inflight.append(pending)
        return pending

    def wait_step(self, pending: MetalPendingStep) -> Any:
        """Await one pipelined step handle and return zero-copy `/mesh0` output views."""
        pending.cmd.wait()
        if pending in self._inflight:
            self._inflight.remove(pending)
        out_ring = self._gen_output_bufs[pending.g_slot]
        outs = [ob.as_tensor(sp.shape, sp.dtype, 0) for sp, ob in zip(self._output_specs, out_ring)]
        return None if not outs else (outs[0] if len(outs) == 1 else tuple(outs))

    def wait_all(self) -> None:
        while self._inflight:
            p = self._inflight.pop(0)
            p.cmd.wait()

    def run(self, *inputs: torch.Tensor) -> Any:
        return self.wait_step(self.submit_step(*inputs))

    def __call__(self, *inputs: torch.Tensor) -> Any:
        return self.run(*inputs)

    def run_steps(self, step_inputs: Sequence[torch.Tensor | Sequence[torch.Tensor]], *, max_in_flight: int | None = None) -> Any:
        depth = max(1, min(int(max_in_flight) if max_in_flight is not None else (self._gen_slots - 1), self._gen_slots - 1))
        queue: list[MetalPendingStep] = []
        out: Any = None
        for step in step_inputs:
            args = (step,) if isinstance(step, torch.Tensor) else tuple(step)
            queue.append(self.submit_step(*args))
            if len(queue) >= depth:
                out = self.wait_step(queue.pop(0))
        while queue:
            out = self.wait_step(queue.pop(0))
        return out

    def close(self) -> None:
        self.wait_all()
        if self._direct_ring is not None:
            self._direct_ring.close()
            self._direct_ring = None
        for fn in self._cleanup_fns:
            fn()
        self._cleanup_fns.clear()
        for p in self._pipelines:
            p.close()
        self._pipelines.clear()
        for b in self._owned_bufs:
            b.close()
        self._owned_bufs.clear()
        if self._step_event is not None:
            self._step_event.close()
            self._step_event = None  # type: ignore[assignment]
        self._arena_buf = None
        self._dispatches = self._writebacks = ()
        self._gen_input_bufs = self._gen_output_bufs = ()

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


__all__ = [
    "CompiledMetalSolvedGraph",
    "MTLDispatchThreadgroupsIndirectArguments",
    "MTLSize",
    "MetalBuffer",
    "MetalCommandEncoder",
    "MetalDevice",
    "MetalPendingCommandBuffer",
    "MetalPendingStep",
    "MetalPipeline",
    "MetalSharedEvent",
]
