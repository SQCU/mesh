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
from pathlib import Path
from typing import Any, Iterator

import torch

from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL
from .artifact_cache import ArtifactCache, ArtifactKey, sha256_hex
from .basis_gauge_types import check_tile_transfer_edge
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
from .hardware_model import M5_MAX_NODE, NodeArch
from .metal_ffi import load_apple_framework, load_metal_dylib
from .solver_dispatch import (
    IndirectGridSpec,
    LoweredDispatchArtifact,
    LoweredSolvedGraph,
    extract_indirect_grid_spec,
    lower_solved_tile_graph,
)
from .tile_monoid_ir import LoweringISA, ParetoTilePlan, TileMonoidProgram
from .wave_arena_ir import CooperativePageTablePlan, PersistentStatePort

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
        mesh0_owner: tuple[_Mesh0Allocator, int, int] | None = None,
    ) -> None:
        self._rt = _ObjCRuntime.get()
        self._handle, self.nbytes, self.ptr = int(handle), int(nbytes), int(ptr)
        self._mesh0_owner = mesh0_owner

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


class MetalCommandEncoder:
    """Single-``MTLCommandBuffer`` compute + blit + ``MTLSharedEvent`` encoder."""

    def __init__(self, device: MetalDevice) -> None:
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
        return self._compute_enc

    def _ensure_blit(self) -> int:
        if self._committed:
            raise RuntimeError("MetalCommandEncoder already committed")
        if self._compute_enc:
            self._rt.msg_void(self._compute_enc, self._rt.sel(b"endEncoding"))
            self._compute_enc = 0
        if not self._blit_enc:
            self._blit_enc = int(self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"blitCommandEncoder")) or 0)
            if not self._blit_enc:
                raise RuntimeError("Failed to open MTLBlitCommandEncoder")
        return self._blit_enc

    def set_pipeline(self, pipeline: MetalPipeline) -> None:
        self._rt.msg_void_ptr(self._ensure_compute(), self._rt.sel(b"setComputePipelineState:"), pipeline.handle)

    def set_buffer(self, buf: MetalBuffer, offset: int, index: int) -> None:
        self._rt.msg_void_ptr_u64_u64(self._ensure_compute(), self._rt.sel(b"setBuffer:offset:atIndex:"), buf.handle, int(offset), int(index))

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
            indirect_buf.handle, off, t,
        )

    def blit_copy(self, src: MetalBuffer, src_offset: int, dst: MetalBuffer, dst_offset: int, size: int) -> None:
        if size > 0:
            self._rt.msg_void_blit(
                self._ensure_blit(),
                self._rt.sel(b"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
                src.handle, int(src_offset), dst.handle, int(dst_offset), int(size),
            )

    def encode_signal_event(self, event: MetalSharedEvent, value: int) -> None:
        self._end_encoders()
        self._rt.msg_void_ptr_u64(self._cmd_buf, self._rt.sel(b"encodeSignalEvent:value:"), event.handle, int(value))

    def encode_wait_event(self, event: MetalSharedEvent, value: int) -> None:
        self._end_encoders()
        self._rt.msg_void_ptr_u64(self._cmd_buf, self._rt.sel(b"encodeWaitForEvent:value:"), event.handle, int(value))

    def commit_and_wait(self) -> None:
        if self._committed:
            return
        try:
            self._end_encoders()
            self._rt.msg_void(self._cmd_buf, self._rt.sel(b"commit"))
            self._rt.msg_void(self._cmd_buf, self._rt.sel(b"waitUntilCompleted"))
            status = int(self._rt.msg_u64(self._cmd_buf, self._rt.sel(b"status")))
            if status == _MTL_CMD_BUF_STATUS_ERROR or status != _MTL_CMD_BUF_STATUS_COMPLETED:
                err = int(self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"error")) or 0)
                raise RuntimeError(f"Metal command buffer failed (status={status}): {self._rt.nserror_to_str(err)}")
        finally:
            self._committed = True
            self._pop_pool()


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

    def alloc_buffer(self, nbytes: int) -> MetalBuffer:
        req = max(16, int(nbytes))
        if self._mesh0 is not None:
            ptr, alloc_bytes, base_page, npages = self._mesh0.alloc_aligned(req)
            h = int(
                self._rt.msg_ptr_ptr_u64_u64_ptr(
                    self.device_handle,
                    self._rt.sel(b"newBufferWithBytesNoCopy:length:options:deallocator:"),
                    ptr,
                    alloc_bytes,
                    _MTL_RESOURCE_STORAGE_MODE_SHARED,
                    None,
                )
                or 0
            )
            if not h:
                self._mesh0.release_run(base_page, npages)
                raise MemoryError(f"newBufferWithBytesNoCopy:{alloc_bytes} failed for /mesh0 pages [{base_page}, {base_page + npages})")
            ctypes.memset(ptr, 0, alloc_bytes)
            return MetalBuffer(h, alloc_bytes, ptr, mesh0_owner=(self._mesh0, base_page, npages))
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
        ptr, alloc_bytes, base_page, npages = self._mesh0.defrag_gather(src_pages)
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
            raise MemoryError(f"newBufferWithBytesNoCopy:{map_bytes} failed after /mesh0 defrag_gather")
        return MetalBuffer(h, alloc_bytes, ptr, mesh0_owner=(self._mesh0, base_page, npages))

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

    def new_command_encoder(self) -> MetalCommandEncoder:
        return MetalCommandEncoder(self)

    def close(self) -> None:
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
    "mpp_f16": torch.float16, "i8": torch.int8, "int8": torch.int8, "mpp_i8": torch.int8,
    "had_int8": torch.int8, "fp8": torch.uint8, "fp8_e4m3": torch.uint8, "mxfp8": torch.uint8,
    "had_fp8": torch.uint8, "i4": torch.uint8, "int4": torch.uint8, "had_int4": torch.uint8,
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
    "p2p": "p2p", "send": "p2p", "recv": "p2p", "send_recv": "p2p", "ring_fetch": "p2p", "weight_ring_fetch": "p2p",
}
_MONOID_TO_SPEC = {
    "c0_sum": ("c0_sum", ALG_C0_COMM), "c0_add": ("c0_sum", ALG_C0_COMM), "sum": ("c0_sum", ALG_C0_COMM), "add": ("c0_sum", ALG_C0_COMM),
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
    return _CODOMAIN_TO_TORCH.get(str(state.exec_codomain).strip().lower()) or _CODOMAIN_TO_TORCH.get(str(state.codec_label).strip().lower(), torch.bfloat16)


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
    ) -> None:
        self.solved, self.device = solved, device
        self.edge_bindings, self.scratch_bindings = edge_bindings, scratch_bindings
        self.owned_extra_bufs, self.cleanup_fns = owned_extra_bufs, cleanup_fns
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
        for ak, aty, anm in arg_schema:
            if ak not in ("buf_r", "buf_w", "buf_rw", "const_f32"):
                continue
            idx = buf_idx
            buf_idx += 1
            if ak == "const_f32":
                continue
            if anm in ov:
                b = ov[anm]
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
    if bm not in (32, 64) or bn not in (32, 64):
        raise ValueError(f"{art.isa.value} requires bm, bn in {{32, 64}}, got ({bm}, {bn})")
    return [_MetalKernelDispatch(op.op_id, art.isa, pipes[art.kernel_names[0]], (_ceil_div(int(prog.m), bm), _ceil_div(int(prog.n), bn), 1), _contract_tg(art, 0), _flat_io_bindings(op, ctx))]


def _build_nax_attn(op: SolvedTileOp, art: LoweredDispatchArtifact, prog: TileMonoidProgram, pipes: dict[str, MetalPipeline], ctx: _DispatchContext) -> list[_MetalKernelDispatch]:
    b, q, d_v, bq = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(dict(prog.metadata).get("D_v", int(prog.n)))), int(art.plan.bm)
    if bq not in (32, 64):
        raise ValueError(f"{art.isa.value} requires bm in {{32, 64}}, got {bq}")
    if art.stage_count == 1:
        bufs = tuple((i, ctx.edge_binding(e).buf, ctx.edge_binding(e).offset) for i, e in enumerate((*op.in_edges, *op.out_edges)))
        return [_MetalKernelDispatch(op.op_id, art.isa, pipes[art.kernel_names[0]], (_ceil_div(q, bq), b, 1), _contract_tg(art, 0), bufs)]
    splits = int(art.plan.split_factor)
    po = ctx.scratch_binding(op, "splitkv_partial", b * splits * q * d_v * 4)
    plse = ctx.scratch_binding(op, "splitkv_lse", b * splits * q * 4)
    in_b = [(i, ctx.edge_binding(e).buf, ctx.edge_binding(e).offset) for i, e in enumerate(op.in_edges)]
    out_b = ctx.edge_binding(op.out_edges[0])
    return [
        _MetalKernelDispatch(f"{op.op_id}__stage1", art.isa, pipes[art.kernel_names[0]], (_ceil_div(q, bq), splits, b), _contract_tg(art, 0), tuple(in_b + [(len(in_b), po.buf, po.offset), (len(in_b) + 1, plse.buf, plse.offset)])),
        _MetalKernelDispatch(f"{op.op_id}__stage2", art.isa, pipes[art.kernel_names[1]], (q, b, 1), _contract_tg(art, 1), ((0, po.buf, po.offset), (1, plse.buf, plse.offset), (2, out_b.buf, out_b.offset))),
    ]


def _build_tile_air(op: SolvedTileOp, art: LoweredDispatchArtifact, prog: TileMonoidProgram, pipes: dict[str, MetalPipeline], ctx: _DispatchContext) -> list[_MetalKernelDispatch]:
    b, m, n = max(1, int(prog.batch)), max(1, int(prog.m)), max(1, int(prog.n))
    if art.isa is LoweringISA.APPLE_AIR_C2_CHUNKED:
        splits = int(art.plan.split_factor)
        ca, cb = ctx.scratch_binding(op, "c2_chunk_a", b * splits * n * 4), ctx.scratch_binding(op, "c2_chunk_b", b * splits * n * 4)
        a_b, b_b, y_b = ctx.edge_binding_for_air_ty(op.in_edges[0], "float"), ctx.edge_binding(op.in_edges[1]), ctx.edge_binding(op.out_edges[0])
        bufs = ((0, a_b.buf, a_b.offset), (1, b_b.buf, b_b.offset), (2, ca.buf, ca.offset), (3, cb.buf, cb.offset), (4, y_b.buf, y_b.offset))
        return [_MetalKernelDispatch(f"{op.op_id}__stage{i}", art.isa, pipes[kn], (_ceil_div(n, 32), splits, b), (32, 1, 1), bufs) for i, kn in enumerate(art.kernel_names, start=1)]

    if len(art.air_reports) >= 2:
        r1, r2 = art.air_reports[0], art.air_reports[1]
        splits = int(art.plan.split_factor)
        pb = ctx.scratch_binding(op, "splitk_partial", b * splits * m * n * 4)
        g1 = (n, m, splits) if r1.monoid_kind == "sum" else (m, splits, b)
        g2 = (_ceil_div(n, 64), m, b) if r2.monoid_kind == "sum" else (_ceil_div(n, 32), m, b)
        return [
            _MetalKernelDispatch(f"{op.op_id}__stage1", art.isa, pipes[r1.kernel_name], g1, (max(32, int(r1.max_wg_size)), 1, 1), ctx.bind_from_arg_schema(op, r1.arg_schema, named_overrides={"PARTIAL": pb})),
            _MetalKernelDispatch(f"{op.op_id}__stage2", art.isa, pipes[r2.kernel_name], g2, (max(32, int(r2.max_wg_size)), 1, 1), ctx.bind_from_arg_schema(op, r2.arg_schema, named_overrides={"PARTIAL": pb})),
        ]

    rep = art.air_reports[0]
    wg = max(1, int(rep.max_wg_size))
    if rep.uses_simdgroup_matrix:
        tm, tn = max(8, int(rep.tile_m)), max(8, int(rep.tile_n))
        grid = (_ceil_div(n, tn), _ceil_div(m, tm), b) if rep.monoid_kind == "sum" else (_ceil_div(m, tm), b, 1)
    elif prog.kind == "rms_norm":
        grid = (b * m, 1, 1)
    elif prog.kind in ("pointwise", "vector", "rope", "repr_convert"):
        grid = (_ceil_div(n, 64), b * m, 1)
    elif rep.monoid_kind in ("affine_scan", "matrix_scan"):
        grid = (_ceil_div(n, 32), b, 1)
    elif rep.monoid_kind in ("online_lse", "welford"):
        grid = (b * m, 1, 1)
    elif rep.monoid_kind == "online_softmax":
        grid = (m, 1, b)
    elif rep.monoid_kind == "sum":
        grid = (n, m, b)
    else:
        raise ValueError(f"Unsupported {art.isa.value} kind={prog.kind!r}, monoid={rep.monoid_kind!r}")
    return [_MetalKernelDispatch(op.op_id, art.isa, pipes[rep.kernel_name], grid, (wg, 1, 1), ctx.bind_from_arg_schema(op, rep.arg_schema))]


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
    if raw_m and str(raw_m).strip():
        mk_key = str(raw_m).strip().lower()
        if mk_key not in _MONOID_TO_SPEC:
            raise ValueError(f"Unknown transfer monoid {raw_m!r} for {op.op_id!r}")
        mkind, alg_cls = _MONOID_TO_SPEC[mk_key]
    else:
        mkind, alg_cls = ("c0_sum", ALG_C0_COMM) if ckind in ("allreduce", "reducescatter") else ("overwrite", ALG_C0_COMM)
    if isinstance(merged.get("alg_class"), int) and not isinstance(merged.get("alg_class"), bool):
        alg_cls = int(merged["alg_class"])

    wc_expr, raw_wc = merged.get("wire_codec_expr", merged.get("codec_expr")), merged.get("wire_codec")
    if isinstance(wc_expr, CodecExpr):
        wspec = WireCodecSpec.from_codec_expr(wc_expr)
    elif isinstance(raw_wc, CodecExpr):
        wspec = WireCodecSpec.from_codec_expr(raw_wc)
    elif isinstance(raw_wc, WireCodecSpec):
        wspec = raw_wc
    elif isinstance(raw_wc, str) and raw_wc.strip():
        wspec = _NAMED_WIRE_CODECS.get(raw_wc.strip().lower(), WireCodecSpec(name=raw_wc.strip().lower()))
    else:
        wspec = WIRE_CODEC_HAD6_PK if (bool(merged.get("egraph_wire_hadamard_legal", False)) or op.in_state.is_fwht64) else WIRE_CODEC_BF16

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
    if op.fused_epilogue_ops and not dict(prog.metadata).get("epilogue_op_kinds"):
        prog = replace(prog, metadata=tuple((k, v) for k, v in prog.metadata if k != "epilogue_op_kinds") + (("epilogue_op_kinds", op.fused_epilogue_ops),))
    return prog


class CompiledMetalSolvedGraph:
    """Pure branchless flat Metal 4 command-buffer executor over ``SolvedTileGraph``."""

    def __init__(
        self,
        graph_or_solved: Any,
        *,
        node_arch: NodeArch | None = None,
        param_tensors: Mapping[str, torch.Tensor] | None = None,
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
    ) -> None:
        eff_ws, eff_rank = int(world_size), int(rank)
        if eff_ws < 1 or not (0 <= eff_rank < eff_ws):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        eff_node = node_arch if node_arch is not None else M5_MAX_NODE
        if isinstance(graph_or_solved, SolvedTileGraph):
            solved = graph_or_solved
        else:
            from .fx_lower import lift_mesh_ir_to_tile_graph
            from .numerics_ir import MeshIRGraph

            if not isinstance(graph_or_solved, MeshIRGraph):
                raise TypeError(f"Expected SolvedTileGraph or MeshIRGraph, got {type(graph_or_solved).__name__}")
            lift_mesh_ir_to_tile_graph(graph_or_solved)
            solved = compile_to_solved_tile_graph(graph_or_solved, eff_node, input_names=input_names, output_names=output_names, state_pairs=state_pairs, persistent_ports=persistent_ports)

        self.node_arch, self.solved_tile_graph = eff_node, solved
        self.world_size, self.rank = eff_ws, eff_rank
        self.device = device if device is not None else MetalDevice.system_default()
        self.param_tensors = dict(param_tensors or {})
        self.page_table_plan, self.program_id, self.shared_page_table_buf = page_table_plan, program_id, shared_page_table_buf
        self._owned_bufs: list[MetalBuffer] = []
        self._pipelines: list[MetalPipeline] = []
        self._cleanup_fns: list[Callable[[], None]] = []
        self._arena_buf: MetalBuffer | None = None
        self.arena_bytes = 0
        self.user_input_names: tuple[str, ...] = ()
        self.output_names: tuple[str, ...] = ()
        self._input_bindings: list[tuple[str, _BufBinding]] = []
        self._output_specs: list[_OutputSpec] = []
        self._persistent_port_bindings: dict[str, _BufBinding] = {}
        self._writebacks: tuple[_MetalBlitStep, ...] = ()
        self._dispatches: tuple[_MetalKernelDispatch, ...] = ()
        self.transfer_edges: tuple[TileTransferEdge, ...] = ()
        self.lowered_graph = self._lower_graph_with_transfers(solved, eff_node)
        self.solver_artifacts = self.lowered_graph.artifacts
        self.num_ops = len(solved.ops)
        self._compile_runtime()

    @classmethod
    def from_solved_tile_graph(cls, solved: SolvedTileGraph, **kwargs: Any) -> CompiledMetalSolvedGraph:
        return cls(solved, **kwargs)

    def _lower_graph_with_transfers(self, solved: SolvedTileGraph, node: NodeArch) -> LoweredSolvedGraph:
        if not any(op.op_kind in _TRANSFER_OP_KINDS for op in solved.ops):
            return lower_solved_tile_graph(solved, node)
        comp = lower_solved_tile_graph(replace(solved, ops=tuple(op for op in solved.ops if op.op_kind not in _TRANSFER_OP_KINDS)), node)
        by_id = dict(comp.artifacts)
        merged: list[tuple[str, LoweredDispatchArtifact]] = []
        for op in solved.ops:
            if op.op_kind in _TRANSFER_OP_KINDS:
                ck, mk, ws, edge = _extract_transfer_spec(op, solved, rank=self.rank, world_size=self.world_size)
                plan = op.plan or ParetoTilePlan("metal_transfer", 1, 1, 1, 1, 1, 1, False, 0, 0, 0, 0, 0, 1, 1, 0.0, float(op.est_us), False, exec_mode="vector", lowering_isa=op.lowering_isa, exec_codomain=str(op.out_state.exec_codomain))
                merged.append((op.op_id, LoweredDispatchArtifact(op.lowering_isa, plan, node.sku_id, float(op.est_us), 1, (f"metal_transfer_{ck}",), (), metadata=(("op_kind", op.op_kind), ("collective_kind", ck), ("monoid_kind", mk), ("wire_codec", ws.name), ("world_size", self.world_size), ("edge_id", edge.edge_id)))))
            else:
                merged.append((op.op_id, by_id[op.op_id]))
        return replace(comp, solved_graph=solved, artifacts=tuple(merged))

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
                sz = max(int(edges[nm].nbytes), int(t.numel() * t.element_size()))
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
        self._writebacks = tuple(
            _MetalBlitStep(edge_b[s].buf, edge_b[s].offset, edge_b[d].buf, edge_b[d].offset, sz)
            for s, d, sz in wb_pairs
            if sz > 0 and (edge_b[s].buf is not edge_b[d].buf or edge_b[s].offset != edge_b[d].offset)
        )

        ctx = _DispatchContext(solved, self.device, edge_b, scratch_b, self._owned_bufs, self._cleanup_fns)
        dispatches: list[_MetalKernelDispatch] = []
        xfers: list[TileTransferEdge] = []
        for op, (art_id, art) in zip(solved.ops, self.solver_artifacts):
            if art_id != op.op_id:
                raise RuntimeError(f"Artifact order mismatch: {op.op_id!r} != {art_id!r}")
            if op.op_kind in _TRANSFER_OP_KINDS:
                xd, xe = self._compile_transfer_op(op, ctx)
                xfers.append(xe)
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
            dispatches.extend(op_d)
        self._dispatches, self.transfer_edges = tuple(dispatches), tuple(xfers)

    def _compile_transfer_op(self, op: SolvedTileOp, ctx: _DispatchContext) -> tuple[list[_MetalKernelDispatch], TileTransferEdge]:
        if not op.in_edges or not op.out_edges:
            raise ValueError(f"Transfer op {op.op_id!r} requires input and output edges")
        in_b, out_b = ctx.edge_binding(op.in_edges[0]), ctx.edge_binding(op.out_edges[0])
        ck, mk, wspec, edge = _extract_transfer_spec(op, ctx.solved, rank=self.rank, world_size=self.world_size)
        if self.world_size == 1:
            if in_b.buf is out_b.buf and in_b.offset == out_b.offset:
                return ([], edge)
            return ([_MetalKernelDispatch(op.op_id, op.lowering_isa, None, (1, 1, 1), (1, 1, 1), ((0, in_b.buf, in_b.offset), (1, out_b.buf, out_b.offset)), blit_step=_MetalBlitStep(in_b.buf, in_b.offset, out_b.buf, out_b.offset, min(in_b.nbytes, out_b.nbytes)), label=f"transfer_{ck}_blit")], edge)

        from .bridge import MeshTransportClient

        client = MeshTransportClient()
        if not client.is_mesh0_up():
            raise RuntimeError(f"Multi-rank transfer {op.op_id!r} requires initialized /mesh0 transport")
        try:
            fb = client.flat_page_bridge()
        except (OSError, FileNotFoundError) as exc:
            raise RuntimeError(f"Failed to attach /mesh0 FlatBridge for {op.op_id!r}: {exc}") from exc
        peers = sorted({fb.node, *(nid for nid, _ in fb.reached())})
        if len(peers) < self.world_size:
            fb.close()
            raise RuntimeError(f"Transfer {op.op_id!r} requires world_size={self.world_size} reachable nodes")
        self._cleanup_fns.append(fb.close)
        xfer_bytes = min(in_b.nbytes, out_b.nbytes)
        if ck == "allreduce" and mk == "c0_sum":
            from .algebra import RED_SUM_BF16, RED_SUM_F32, complete_tag, leaf_tag

            in_dt = _edge_torch_dtype(op.in_state)
            red_op = RED_SUM_F32 if in_dt == torch.float32 else RED_SUM_BF16
            npages = max(1, (xfer_bytes + _MESH_PAGE_BYTES - 1) // _MESH_PAGE_BYTES)
            land_idx = fb.alloc_indices(npages)
            src_p0, src_np, src_view = fb.alloc_contiguous_view(xfer_bytes, torch.uint8, metal_align=True)
            def _cleanup_xfer() -> None:
                fb.free_indices(land_idx)
                fb.release_run(src_p0, src_np)

            self._cleanup_fns.append(_cleanup_xfer)
            ltag, dtag = leaf_tag(red_op, self.rank), complete_tag(red_op, self.world_size)
            dst_nodes = peers[: self.world_size]

            def _run_xfer() -> None:
                ctypes.memmove(int(src_view.data_ptr()), in_b.buf.ptr + in_b.offset, xfer_bytes)
                for dn in dst_nodes:
                    xfs = fb.build_reduce_xfers(src_p0, xfer_bytes, dn, land_idx, red_op, ltag)
                    fb.reduce_write(xfs)
                views = fb.wait_reduced_views(land_idx, dtag, torch.uint8)
                off = 0
                for v in views:
                    take = min(xfer_bytes - off, int(v.numel()))
                    if take > 0:
                        ctypes.memmove(out_b.buf.ptr + out_b.offset + off, int(v.data_ptr()), take)
                        off += take
                fb.clear_indices(land_idx)
        else:
            def _run_xfer() -> None:
                raise RuntimeError(f"Unsupported multi-rank FlatBridge collective kind={ck!r} monoid={mk!r} for {op.op_id!r}")

        return ([_MetalKernelDispatch(op.op_id, op.lowering_isa, None, (1, 1, 1), (1, 1, 1), ((0, in_b.buf, in_b.offset), (1, out_b.buf, out_b.offset)), host_fn=_run_xfer, label=f"transfer_{ck}_mesh0")], edge)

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

    def run(self, *inputs: torch.Tensor) -> Any:
        if len(inputs) != len(self._input_bindings):
            raise ValueError(f"Expected {len(self._input_bindings)} inputs ({self.user_input_names}), got {len(inputs)}")
        for t, (_nm, b) in zip(inputs, self._input_bindings):
            b.buf.copy_from_tensor(t, b.offset)
        enc = self.device.new_command_encoder()
        has_gpu = False
        for d in self._dispatches:
            if d.blit_step is not None:
                bs = d.blit_step
                if bs.size > 0 and (bs.src_buf is not bs.dst_buf or bs.src_offset != bs.dst_offset):
                    enc.blit_copy(bs.src_buf, bs.src_offset, bs.dst_buf, bs.dst_offset, bs.size)
                    has_gpu = True
            elif d.host_fn is not None:
                if has_gpu:
                    enc.commit_and_wait()
                    enc = self.device.new_command_encoder()
                    has_gpu = False
                d.host_fn()
            else:
                if d.pipeline is None:
                    raise RuntimeError(f"Dispatch {d.op_id!r} missing pipeline and host_fn")
                if d.indirect_buffer is not None:
                    enc.dispatch_indirect(d.pipeline, d.buffer_bindings, d.indirect_buffer, d.indirect_offset_bytes, d.threadgroup, const_bindings=d.const_bindings)
                else:
                    enc.set_pipeline(d.pipeline)
                    for idx, buf, off in d.buffer_bindings:
                        enc.set_buffer(buf, off, idx)
                    for idx, raw in d.const_bindings:
                        enc.set_bytes(raw, idx)
                    enc.dispatch(d.grid, d.threadgroup)
                has_gpu = True
        for wb in self._writebacks:
            enc.blit_copy(wb.src_buf, wb.src_offset, wb.dst_buf, wb.dst_offset, wb.size)
        enc.commit_and_wait()
        outs = [sp.binding.buf.as_tensor(sp.shape, sp.dtype, sp.binding.offset) for sp in self._output_specs]
        return None if not outs else (outs[0] if len(outs) == 1 else tuple(outs))

    def __call__(self, *inputs: torch.Tensor) -> Any:
        return self.run(*inputs)

    def run_steps(self, step_inputs: Sequence[torch.Tensor | Sequence[torch.Tensor]]) -> Any:
        out: Any = None
        for step in step_inputs:
            out = self.run(*((step,) if isinstance(step, torch.Tensor) else tuple(step)))
        return out

    def close(self) -> None:
        for fn in self._cleanup_fns:
            fn()
        self._cleanup_fns.clear()
        for p in self._pipelines:
            p.close()
        self._pipelines.clear()
        for b in self._owned_bufs:
            b.close()
        self._owned_bufs.clear()
        self._arena_buf = None
        self._dispatches = self._writebacks = ()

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
    "MetalPipeline",
    "MetalSharedEvent",
]
