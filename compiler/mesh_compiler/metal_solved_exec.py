# SPDX-License-Identifier: Apache-2.0
"""Native Apple Silicon Metal 4 Thin ``SolvedTileGraph`` Executor.

Zero-heuristic Apple Silicon mirror of ``CompiledSM120MeshGraph``:
  1. Accepts a ``SolvedTileGraph`` (or compiles a ``MeshIRGraph`` via
     ``lift_mesh_ir_to_tile_graph`` + ``compile_to_solved_tile_graph``).
  2. Lowers every op strictly through ``solver_dispatch.lower_solved_tile_graph``
     (zero direct emitter bypasses, zero imperative ``MG_OP_*`` heuristics).
  3. Loads every emitted ``MTLB`` metallib directly from memory via ``ctypes`` +
     ``libobjc.A.dylib`` + ``Metal.framework`` + ``dispatch_data_create``.
  4. Binds ONE shared arena ``MetalBuffer`` (``self.arena_bytes == solved.total_arena_bytes``)
     or ZERO private arena (``self.arena_bytes == 0``) when bound to a cooperative
     ``CooperativePageTablePlan`` + ``shared_page_table_buf``.
  5. Encodes ALL compute ops (and any non-in-place persistent-state writeback blits)
     into ONE ``MTLCommandBuffer`` per step.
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
    _resolve_op_tile_program,
    extract_indirect_grid_spec,
    lower_solved_tile_graph,
)
from .tile_monoid_ir import LoweringISA, ParetoTilePlan, TileMonoidProgram
from .wave_arena_ir import CooperativePageTablePlan, PersistentStatePort

# ============================================================================
# 1. Minimal Native Metal 4 ctypes + libobjc.A.dylib Runtime
# ============================================================================

_MTL_RESOURCE_STORAGE_MODE_SHARED = 0
_MTL_CMD_BUF_STATUS_COMPLETED = 4
_MTL_CMD_BUF_STATUS_ERROR = 5
_ARENA_ALIGN_BYTES = 256


class MTLSize(ctypes.Structure):
    """Metal ``MTLSize`` 3D grid / threadgroup extent passed by value on arm64."""

    _fields_ = (
        ("width", ctypes.c_uint64),
        ("height", ctypes.c_uint64),
        ("depth", ctypes.c_uint64),
    )


class MTLDispatchThreadgroupsIndirectArguments(ctypes.Structure):
    """Metal ``MTLDispatchThreadgroupsIndirectArguments`` (3 x ``uint32`` = 12 bytes)."""

    _fields_ = (
        ("threadgroups_per_grid_x", ctypes.c_uint32),
        ("threadgroups_per_grid_y", ctypes.c_uint32),
        ("threadgroups_per_grid_z", ctypes.c_uint32),
    )


_MTL_INDIRECT_DISPATCH_ARGS_BYTES = ctypes.sizeof(
    MTLDispatchThreadgroupsIndirectArguments
)


class _ObjCRuntime:
    """Typed ``ctypes`` bindings to macOS ``libobjc``, ``libSystem``, and ``Metal``."""

    _instance: _ObjCRuntime | None = None

    def __init__(self) -> None:
        self._objc = load_apple_framework("libobjc.A.dylib")
        self._sys = load_apple_framework("libSystem.B.dylib")
        self._metal = load_apple_framework("Metal")
        self._foundation = load_apple_framework("Foundation")

        self._objc_getClass = self._objc.objc_getClass
        self._objc_getClass.argtypes = [ctypes.c_char_p]
        self._objc_getClass.restype = ctypes.c_void_p

        self._sel_registerName = self._objc.sel_registerName
        self._sel_registerName.argtypes = [ctypes.c_char_p]
        self._sel_registerName.restype = ctypes.c_void_p

        self._pool_push = self._objc.objc_autoreleasePoolPush
        self._pool_push.argtypes = []
        self._pool_push.restype = ctypes.c_void_p

        self._pool_pop = self._objc.objc_autoreleasePoolPop
        self._pool_pop.argtypes = [ctypes.c_void_p]
        self._pool_pop.restype = None

        self._dispatch_data_create = self._sys.dispatch_data_create
        self._dispatch_data_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._dispatch_data_create.restype = ctypes.c_void_p

        self._dispatch_release = self._sys.dispatch_release
        self._dispatch_release.argtypes = [ctypes.c_void_p]
        self._dispatch_release.restype = None

        self._mtl_create_default_device = self._metal.MTLCreateSystemDefaultDevice
        self._mtl_create_default_device.argtypes = []
        self._mtl_create_default_device.restype = ctypes.c_void_p

        msg_addr = ctypes.cast(self._objc.objc_msgSend, ctypes.c_void_p).value
        if not msg_addr:
            raise RuntimeError("Failed to resolve objc_msgSend symbol")
        self._msg_addr: int = int(msg_addr)

        # Typed objc_msgSend entry points (strict ARM64 ABI safety).
        self.msg_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(
            self._msg_addr
        )
        self.msg_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(self._msg_addr)
        self.msg_u64 = ctypes.CFUNCTYPE(
            ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p
        )(self._msg_addr)
        self.msg_cstr = ctypes.CFUNCTYPE(
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p
        )(self._msg_addr)
        self.msg_ptr_cstr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
        )(self._msg_addr)
        self.msg_ptr_u64_u64 = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
        )(self._msg_addr)
        self.msg_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(self._msg_addr)
        self.msg_ptr_ptr_outptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(self._msg_addr)
        self.msg_void_ptr = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(self._msg_addr)
        self.msg_void_ptr_u64_u64 = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
        )(self._msg_addr)
        self.msg_void_size_size = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_void_p, MTLSize, MTLSize
        )(self._msg_addr)
        self.msg_void_ptr_u64_size = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            MTLSize,
        )(self._msg_addr)
        self.msg_void_blit_copy = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
        )(self._msg_addr)

        self._sels: dict[bytes, int] = {}
        self.cls_nsstring: int = int(self._objc_getClass(b"NSString") or 0)

    @classmethod
    def get(cls) -> _ObjCRuntime:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def sel(self, name: bytes) -> int:
        cached = self._sels.get(name)
        if cached is not None:
            return cached
        raw = int(self._sel_registerName(name) or 0)
        self._sels[name] = raw
        return raw

    def release(self, handle: int) -> None:
        if handle:
            self.msg_void(handle, self.sel(b"release"))

    def make_nsstring(self, text: str) -> int:
        alloc_obj = int(self.msg_ptr(self.cls_nsstring, self.sel(b"alloc")) or 0)
        return int(
            self.msg_ptr_cstr(
                alloc_obj, self.sel(b"initWithUTF8String:"), text.encode("utf-8")
            )
            or 0
        )

    def nsstring_to_str(self, ns_ptr: int) -> str:
        if not ns_ptr:
            return ""
        raw = self.msg_cstr(ns_ptr, self.sel(b"UTF8String"))
        return raw.decode("utf-8", errors="replace") if raw else ""

    def nserror_to_str(self, err_ptr: int) -> str:
        if not err_ptr:
            return "unknown Metal error"
        desc = int(self.msg_ptr(err_ptr, self.sel(b"localizedDescription")) or 0)
        return self.nsstring_to_str(desc) or "unknown Metal error"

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
        return int(
            self._dispatch_data_create(
                ctypes.cast(buf, ctypes.c_void_p), len(data), None, None
            )
            or 0
        )

    def release_dispatch_data(self, handle: int) -> None:
        if handle:
            self._dispatch_release(handle)

    def create_default_device(self) -> int:
        return int(self._mtl_create_default_device() or 0)


@contextmanager
def _fe_ctx(reason: str) -> Iterator[None]:
    from .eager_guard import allow_compiler_frontend

    with allow_compiler_frontend(reason):
        yield


class MetalBuffer:
    """Unified-memory ``MTLResourceStorageModeShared`` wrapper over ``id<MTLBuffer>``."""

    def __init__(self, handle: int, nbytes: int, ptr: int) -> None:
        self._rt = _ObjCRuntime.get()
        self._handle: int = int(handle)
        self.nbytes: int = int(nbytes)
        self.ptr: int = int(ptr)

    @property
    def handle(self) -> int:
        if not self._handle:
            raise RuntimeError("MetalBuffer has been closed")
        return self._handle

    def copy_from_bytes(self, data: bytes | bytearray | memoryview, offset: int = 0) -> None:
        raw = bytes(data) if not isinstance(data, bytes) else data
        end = int(offset) + len(raw)
        if offset < 0 or end > self.nbytes:
            raise ValueError(
                f"copy_from_bytes range [{offset}, {end}) exceeds buffer nbytes={self.nbytes}"
            )
        if raw:
            ctypes.memmove(self.ptr + int(offset), raw, len(raw))

    def copy_from_tensor(self, tensor: torch.Tensor, offset: int = 0) -> None:
        if tensor.device.type != "cpu":
            raise RuntimeError(
                f"MetalBuffer expects CPU unified-memory tensors; got {tensor.device}"
            )
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        nbytes = int(src.numel() * src.element_size())
        end = int(offset) + nbytes
        if offset < 0 or end > self.nbytes:
            raise ValueError(
                f"copy_from_tensor range [{offset}, {end}) exceeds buffer nbytes={self.nbytes}"
            )
        if nbytes > 0:
            ctypes.memmove(self.ptr + int(offset), int(src.data_ptr()), nbytes)

    def to_bytes(self, offset: int = 0, nbytes: int | None = None) -> bytes:
        count = (self.nbytes - int(offset)) if nbytes is None else int(nbytes)
        if offset < 0 or count < 0 or int(offset) + count > self.nbytes:
            raise ValueError(
                f"to_bytes range [{offset}, {int(offset) + count}) exceeds nbytes={self.nbytes}"
            )
        return ctypes.string_at(self.ptr + int(offset), count) if count > 0 else b""

    def as_tensor(
        self,
        shape: Sequence[int],
        dtype: torch.dtype,
        offset: int = 0,
    ) -> torch.Tensor:
        """Zero-copy ``torch.Tensor`` view directly over this unified-memory ``MTLBuffer``."""
        sh = tuple(int(d) for d in shape)
        elem_bytes = _torch_dtype_nbytes(dtype)
        numel = math.prod(sh) if sh else 1
        byte_len = numel * elem_bytes
        if offset < 0 or int(offset) + byte_len > self.nbytes:
            raise ValueError(
                f"as_tensor range [{offset}, {int(offset) + byte_len}) exceeds nbytes={self.nbytes}"
            )
        arr_ty = ctypes.c_ubyte * max(1, byte_len)
        mem = memoryview(arr_ty.from_address(self.ptr + int(offset)))
        with _fe_ctx("metal_buffer_as_tensor"):
            raw = torch.frombuffer(mem, dtype=torch.uint8)[:byte_len]
            viewed = raw.view(dtype)
            return viewed.view(sh) if sh else viewed.reshape(())

    def close(self) -> None:
        if self._handle:
            self._rt.release(self._handle)
            self._handle = 0
            self.ptr = 0

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


class MetalPipeline:
    """Compiled Metal compute pipeline wrapper over ``id<MTLComputePipelineState>``."""

    def __init__(
        self,
        handle: int,
        kernel_name: str,
        max_threads_per_tg: int,
        simd_width: int,
    ) -> None:
        self._rt = _ObjCRuntime.get()
        self._handle: int = int(handle)
        self.kernel_name: str = kernel_name
        self.max_threads_per_tg: int = int(max_threads_per_tg)
        self.simd_width: int = int(simd_width)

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
    """Single-``MTLCommandBuffer`` compute + optional blit encoder."""

    def __init__(self, device: MetalDevice) -> None:
        self._rt = _ObjCRuntime.get()
        self._device = device
        self._pool = int(self._rt._pool_push() or 0)
        self._cmd_buf = int(
            self._rt.msg_ptr(device.queue_handle, self._rt.sel(b"commandBuffer")) or 0
        )
        if not self._cmd_buf:
            self._pop_pool()
            raise RuntimeError("Failed to allocate MTLCommandBuffer")
        self._compute_enc = int(
            self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"computeCommandEncoder")) or 0
        )
        if not self._compute_enc:
            self._pop_pool()
            raise RuntimeError("Failed to allocate MTLComputeCommandEncoder")
        self._blit_enc: int = 0
        self._committed: bool = False

    def _pop_pool(self) -> None:
        if self._pool:
            self._rt._pool_pop(self._pool)
            self._pool = 0

    def _ensure_compute(self) -> int:
        if self._committed:
            raise RuntimeError("MetalCommandEncoder already committed")
        if self._blit_enc:
            self._rt.msg_void(self._blit_enc, self._rt.sel(b"endEncoding"))
            self._blit_enc = 0
        if not self._compute_enc:
            self._compute_enc = int(
                self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"computeCommandEncoder"))
                or 0
            )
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
            self._blit_enc = int(
                self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"blitCommandEncoder"))
                or 0
            )
            if not self._blit_enc:
                raise RuntimeError("Failed to open MTLBlitCommandEncoder")
        return self._blit_enc

    def set_pipeline(self, pipeline: MetalPipeline) -> None:
        enc = self._ensure_compute()
        self._rt.msg_void_ptr(
            enc, self._rt.sel(b"setComputePipelineState:"), pipeline.handle
        )

    def set_buffer(self, buf: MetalBuffer, offset: int, index: int) -> None:
        enc = self._ensure_compute()
        self._rt.msg_void_ptr_u64_u64(
            enc,
            self._rt.sel(b"setBuffer:offset:atIndex:"),
            buf.handle,
            int(offset),
            int(index),
        )

    def set_bytes(self, data: bytes, index: int) -> None:
        enc = self._ensure_compute()
        raw = ctypes.create_string_buffer(data, len(data))
        self._rt.msg_void_ptr_u64_u64(
            enc,
            self._rt.sel(b"setBytes:length:atIndex:"),
            ctypes.cast(raw, ctypes.c_void_p),
            len(data),
            int(index),
        )

    def dispatch(
        self,
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
    ) -> None:
        enc = self._ensure_compute()
        g_sz = MTLSize(max(1, int(grid[0])), max(1, int(grid[1])), max(1, int(grid[2])))
        t_sz = MTLSize(
            max(1, int(threadgroup[0])),
            max(1, int(threadgroup[1])),
            max(1, int(threadgroup[2])),
        )
        self._rt.msg_void_size_size(
            enc,
            self._rt.sel(b"dispatchThreadgroups:threadsPerThreadgroup:"),
            g_sz,
            t_sz,
        )

    def dispatch_indirect(
        self,
        pipeline: MetalPipeline,
        buffers: Sequence[
            tuple[int, MetalBuffer, int] | tuple[MetalBuffer, int] | MetalBuffer
        ],
        indirect_buf: MetalBuffer,
        indirect_offset_bytes: int,
        threads_per_tg: tuple[int, int, int],
        *,
        const_bindings: Sequence[tuple[int, bytes]] = (),
    ) -> None:
        """Bind pipeline/buffers and dispatch GPU-driven indirect threadgroups (zero host readback).

        Reads ``MTLDispatchThreadgroupsIndirectArguments`` (3 x ``uint32``: ``{gx, gy, gz}``)
        at ``indirect_buf + indirect_offset_bytes`` directly on the GPU.
        """
        off = int(indirect_offset_bytes)
        if off < 0 or (off % 4) != 0:
            raise ValueError(
                f"indirect_offset_bytes must be a non-negative multiple of 4, got {off}"
            )
        if off + _MTL_INDIRECT_DISPATCH_ARGS_BYTES > indirect_buf.nbytes:
            raise ValueError(
                f"indirect_offset_bytes range [{off}, {off + _MTL_INDIRECT_DISPATCH_ARGS_BYTES}) "
                f"exceeds indirect_buf.nbytes={indirect_buf.nbytes}"
            )
        self.set_pipeline(pipeline)
        for pos, entry in enumerate(buffers):
            if isinstance(entry, MetalBuffer):
                self.set_buffer(entry, 0, pos)
            elif len(entry) == 2:
                buf_2, buf_off_2 = entry
                self.set_buffer(buf_2, buf_off_2, pos)
            else:
                idx_3, buf_3, buf_off_3 = entry
                self.set_buffer(buf_3, buf_off_3, idx_3)
        for idx, raw in const_bindings:
            self.set_bytes(raw, idx)
        enc = self._ensure_compute()
        t_sz = MTLSize(
            max(1, int(threads_per_tg[0])),
            max(1, int(threads_per_tg[1])),
            max(1, int(threads_per_tg[2])),
        )
        self._rt.msg_void_ptr_u64_size(
            enc,
            self._rt.sel(
                b"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:"
            ),
            indirect_buf.handle,
            off,
            t_sz,
        )

    def blit_copy(
        self,
        src: MetalBuffer,
        src_offset: int,
        dst: MetalBuffer,
        dst_offset: int,
        size: int,
    ) -> None:
        if size <= 0:
            return
        enc = self._ensure_blit()
        self._rt.msg_void_blit_copy(
            enc,
            self._rt.sel(b"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
            src.handle,
            int(src_offset),
            dst.handle,
            int(dst_offset),
            int(size),
        )

    def commit_and_wait(self) -> None:
        if self._committed:
            return
        try:
            if self._compute_enc:
                self._rt.msg_void(self._compute_enc, self._rt.sel(b"endEncoding"))
                self._compute_enc = 0
            if self._blit_enc:
                self._rt.msg_void(self._blit_enc, self._rt.sel(b"endEncoding"))
                self._blit_enc = 0
            self._rt.msg_void(self._cmd_buf, self._rt.sel(b"commit"))
            self._rt.msg_void(self._cmd_buf, self._rt.sel(b"waitUntilCompleted"))
            status = int(self._rt.msg_u64(self._cmd_buf, self._rt.sel(b"status")))
            if status == _MTL_CMD_BUF_STATUS_ERROR or status != _MTL_CMD_BUF_STATUS_COMPLETED:
                err_ptr = int(
                    self._rt.msg_ptr(self._cmd_buf, self._rt.sel(b"error")) or 0
                )
                msg = self._rt.nserror_to_str(err_ptr)
                raise RuntimeError(
                    f"Metal command buffer failed (status={status}): {msg}"
                )
        finally:
            self._committed = True
            self._pop_pool()


class MetalDevice:
    """Apple Silicon Metal device + serial ``MTLCommandQueue`` wrapper."""

    _default: MetalDevice | None = None

    def __init__(
        self,
        *,
        cache_dir: str | Path | None = None,
        enable_disk_cache: bool = True,
    ) -> None:
        self._rt = _ObjCRuntime.get()
        self._device_handle: int = self._rt.create_default_device()
        if not self._device_handle:
            raise RuntimeError("MTLCreateSystemDefaultDevice() returned NULL")
        self._queue_handle: int = int(
            self._rt.msg_ptr(self._device_handle, self._rt.sel(b"newCommandQueue")) or 0
        )
        if not self._queue_handle:
            self._rt.release(self._device_handle)
            self._device_handle = 0
            raise RuntimeError("Failed to create MTLCommandQueue")
        with self._rt.autorelease_pool():
            name_ns = int(
                self._rt.msg_ptr(self._device_handle, self._rt.sel(b"name")) or 0
            )
            self.name: str = self._rt.nsstring_to_str(name_ns)
        self._artifact_cache: ArtifactCache = ArtifactCache(
            namespace="metal_metallib",
            cache_dir=cache_dir,
            enable_disk=enable_disk_cache,
        )

    @property
    def artifact_cache(self) -> ArtifactCache:
        """L1/L2 content-addressed metallib ``ArtifactCache`` bound to this device."""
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
        handle = int(
            self._rt.msg_ptr_u64_u64(
                self.device_handle,
                self._rt.sel(b"newBufferWithLength:options:"),
                req,
                _MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
            or 0
        )
        if not handle:
            raise RuntimeError(f"newBufferWithLength:{req} failed")
        ptr = int(self._rt.msg_ptr(handle, self._rt.sel(b"contents")) or 0)
        if not ptr:
            self._rt.release(handle)
            raise RuntimeError("MTLBuffer contents returned NULL")
        ctypes.memset(ptr, 0, req)
        return MetalBuffer(handle, req, ptr)

    def compile_metallib_pipelines(
        self,
        metallib_bytes: bytes,
        kernel_names: Sequence[str],
        *,
        target_arch: str | None = None,
        ir_hash: str | None = None,
        toolchain_hash: str = "metal_air_v4",
    ) -> dict[str, MetalPipeline]:
        """Cache and load in-memory ``MTLB`` bytes into ``MTLComputePipelineState``s."""
        if not metallib_bytes:
            raise ValueError("Empty metallib_bytes")
        art_key = ArtifactKey(
            target_arch=target_arch or self.name or "apple_metal",
            ir_hash=ir_hash or sha256_hex(metallib_bytes),
            toolchain_hash=toolchain_hash,
            artifact_kind="metallib",
            ext=".metallib",
        )
        cached_metallib = self._artifact_cache.get_or_build(
            art_key, lambda: bytes(metallib_bytes)
        )
        with self._rt.autorelease_pool():
            ddata = self._rt.create_dispatch_data(cached_metallib)
            if not ddata:
                raise RuntimeError("dispatch_data_create failed for metallib")
            err_ptr = ctypes.c_void_p(0)
            try:
                lib_handle = int(
                    self._rt.msg_ptr_ptr_outptr(
                        self.device_handle,
                        self._rt.sel(b"newLibraryWithData:error:"),
                        ddata,
                        ctypes.byref(err_ptr),
                    )
                    or 0
                )
            finally:
                self._rt.release_dispatch_data(ddata)
            if not lib_handle:
                msg = self._rt.nserror_to_str(int(err_ptr.value or 0))
                raise RuntimeError(f"newLibraryWithData:error: failed: {msg}")

            pipelines: dict[str, MetalPipeline] = {}
            ok = False
            try:
                for kname in kernel_names:
                    ns_name = self._rt.make_nsstring(kname)
                    try:
                        fn_handle = int(
                            self._rt.msg_ptr_ptr(
                                lib_handle,
                                self._rt.sel(b"newFunctionWithName:"),
                                ns_name,
                            )
                            or 0
                        )
                    finally:
                        self._rt.release(ns_name)
                    if not fn_handle:
                        raise RuntimeError(
                            f"Kernel {kname!r} not found in loaded metallib"
                        )
                    p_err = ctypes.c_void_p(0)
                    try:
                        pso = int(
                            self._rt.msg_ptr_ptr_outptr(
                                self.device_handle,
                                self._rt.sel(
                                    b"newComputePipelineStateWithFunction:error:"
                                ),
                                fn_handle,
                                ctypes.byref(p_err),
                            )
                            or 0
                        )
                    finally:
                        self._rt.release(fn_handle)
                    if not pso:
                        msg = self._rt.nserror_to_str(int(p_err.value or 0))
                        raise RuntimeError(
                            f"newComputePipelineStateWithFunction failed for {kname!r}: {msg}"
                        )
                    max_tg = int(
                        self._rt.msg_u64(
                            pso, self._rt.sel(b"maxTotalThreadsPerThreadgroup")
                        )
                    )
                    simd_w = int(
                        self._rt.msg_u64(pso, self._rt.sel(b"threadExecutionWidth"))
                    )
                    pipelines[kname] = MetalPipeline(pso, kname, max_tg, simd_w)
                ok = True
            finally:
                if not ok:
                    for p in pipelines.values():
                        p.close()
                self._rt.release(lib_handle)
            return pipelines

    def new_command_encoder(self) -> MetalCommandEncoder:
        return MetalCommandEncoder(self)

    def close(self) -> None:
        if self._queue_handle:
            self._rt.release(self._queue_handle)
            self._queue_handle = 0
        if self._device_handle:
            self._rt.release(self._device_handle)
            self._device_handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


# ============================================================================
# 2. Dtype & Buffer-Binding Helpers
# ============================================================================

_CODOMAIN_TO_TORCH: dict[str, torch.dtype] = {
    "f32": torch.float32,
    "fp32": torch.float32,
    "i32": torch.int32,
    "u32": torch.int32,
    "i64": torch.int64,
    "bf16": torch.bfloat16,
    "f16": torch.float16,
    "fp16": torch.float16,
    "mpp_f16": torch.float16,
    "i8": torch.int8,
    "int8": torch.int8,
    "mpp_i8": torch.int8,
    "had_int8": torch.int8,
    "fp8": torch.uint8,
    "fp8_e4m3": torch.uint8,
    "mxfp8": torch.uint8,
    "had_fp8": torch.uint8,
    "i4": torch.uint8,
    "int4": torch.uint8,
    "had_int4": torch.uint8,
    "fp4": torch.uint8,
    "nvfp4": torch.uint8,
    "nvfp4_e2m1": torch.uint8,
}

_TORCH_DTYPE_BYTES: dict[torch.dtype, int] = {
    torch.float32: 4,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int64: 8,
    torch.int32: 4,
    torch.int16: 2,
    torch.int8: 1,
    torch.uint8: 1,
    torch.bool: 1,
}


def _torch_dtype_nbytes(dtype: torch.dtype) -> int:
    sz = _TORCH_DTYPE_BYTES.get(dtype)
    if sz is not None:
        return sz
    with _fe_ctx("metal_dtype_size"):
        return int(torch.empty((), dtype=dtype).element_size())


def _edge_torch_dtype(state: EdgeReprState) -> torch.dtype:
    key = str(state.exec_codomain).strip().lower()
    if key in _CODOMAIN_TO_TORCH:
        return _CODOMAIN_TO_TORCH[key]
    ckey = str(state.codec_label).strip().lower()
    return _CODOMAIN_TO_TORCH.get(ckey, torch.bfloat16)


def _ceil_div(a: int, b: int) -> int:
    return max(1, (int(a) + max(1, int(b)) - 1) // max(1, int(b)))


def _contract_tg(
    art: LoweredDispatchArtifact,
    idx: int = 0,
    default: tuple[int, int, int] = (128, 1, 1),
) -> tuple[int, int, int]:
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
class _BlitWriteback:
    src_buf: MetalBuffer
    src_offset: int
    dst_buf: MetalBuffer
    dst_offset: int
    size: int


@dataclass(frozen=True)
class _OutputSpec:
    name: str
    binding: _BufBinding
    shape: tuple[int, ...]
    dtype: torch.dtype


# ============================================================================
# 3. Thin Per-ISA Metal Dispatch Builders (Total Table over Apple LoweringISAs)
# ============================================================================


def _schema_buf_entries(
    arg_schema: Sequence[tuple[str, str, str]],
) -> list[tuple[int, str, str, str]]:
    """Return ``[(metal_buffer_index, kind, air_ty, arg_name), ...]``."""
    out: list[tuple[int, str, str, str]] = []
    buf_idx = 0
    for ak, aty, anm in arg_schema:
        if ak in ("buf_r", "buf_w", "buf_rw", "const_f32"):
            out.append((buf_idx, ak, aty, anm))
            buf_idx += 1
    return out


class _DispatchContext:
    """State handed to per-ISA dispatch builders during graph compilation."""

    def __init__(
        self,
        solved: SolvedTileGraph,
        device: MetalDevice,
        edge_bindings: dict[str, _BufBinding],
        scratch_bindings: dict[str, _BufBinding],
        owned_extra_bufs: list[MetalBuffer],
        cleanup_fns: list[Callable[[], None]] | None = None,
    ) -> None:
        self.solved = solved
        self.device = device
        self.edge_bindings = edge_bindings
        self.scratch_bindings = scratch_bindings
        self.owned_extra_bufs = owned_extra_bufs
        self.cleanup_fns: list[Callable[[], None]] = (
            cleanup_fns if cleanup_fns is not None else []
        )
        self.seam_source_by_edge: dict[str, str] = {}
        for op in solved.ops:
            if op.is_inserted_seam and op.in_edges and op.out_edges:
                self.seam_source_by_edge[op.out_edges[0]] = op.in_edges[0]

    def edge_binding(self, name: str) -> _BufBinding:
        if name not in self.edge_bindings:
            raise KeyError(f"Unbound SolvedTileGraph edge {name!r}")
        return self.edge_bindings[name]

    def edge_binding_for_air_ty(self, name: str, air_ty: str) -> _BufBinding:
        """Resolve edge binding, unwinding a seam if kernel ABI requires the source dtype."""
        edge = self.solved.edges.get(name)
        if (
            air_ty == "float"
            and edge is not None
            and str(edge.state.exec_codomain).lower() not in ("f32", "fp32")
            and name in self.seam_source_by_edge
        ):
            src_name = self.seam_source_by_edge[name]
            src_edge = self.solved.edges.get(src_name)
            if src_edge is not None and str(src_edge.state.exec_codomain).lower() in (
                "f32",
                "fp32",
            ):
                return self.edge_binding(src_name)
        return self.edge_binding(name)

    def scratch_binding(self, op: SolvedTileOp, purpose: str, nbytes: int) -> _BufBinding:
        req = max(_ARENA_ALIGN_BYTES, int(nbytes))
        spec_by_id = {sp.scratch_id: sp for sp in self.solved.scratch_specs}
        for sid in op.scratch_ids:
            spec = spec_by_id.get(sid)
            if (spec is not None and spec.purpose == purpose) or sid.endswith(
                f"_{purpose}"
            ):
                bound = self.scratch_bindings.get(sid)
                if bound is not None and bound.nbytes >= nbytes:
                    return bound
        extra = self.device.alloc_buffer(req)
        self.owned_extra_bufs.append(extra)
        return _BufBinding(extra, 0, req)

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
        overrides = named_overrides or {}
        in_cursor = 0
        out_cursor = 0
        bound: list[tuple[int, MetalBuffer, int]] = []
        for idx, ak, aty, anm in _schema_buf_entries(arg_schema):
            if ak == "const_f32":
                continue
            if anm in overrides:
                b = overrides[anm]
            elif ak == "buf_r":
                if in_cursor >= len(op.in_edges):
                    raise ValueError(
                        f"Op {op.op_id!r} arg {anm!r} needs input #{in_cursor}, "
                        f"but only {len(op.in_edges)} in_edges exist"
                    )
                b = self.edge_binding_for_air_ty(op.in_edges[in_cursor], aty)
                in_cursor += 1
            else:
                if out_cursor < len(op.out_edges):
                    b = self.edge_binding(op.out_edges[out_cursor])
                    out_cursor += 1
                else:
                    # Auxiliary output (e.g., scale/mean/var) not materialized as graph output.
                    out_elems = (
                        self.solved.edges[op.out_edges[0]].num_elems
                        if op.out_edges and op.out_edges[0] in self.solved.edges
                        else 256
                    )
                    b = self.alloc_extra(max(_ARENA_ALIGN_BYTES, out_elems * 4))
            bound.append((idx, b.buf, b.offset))
        return tuple(bound)


DispatchBuilderFn = Callable[
    [SolvedTileOp, LoweredDispatchArtifact, TileMonoidProgram, dict[str, MetalPipeline], _DispatchContext],
    list[_MetalKernelDispatch],
]


def _build_nax_fullk_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    bm, bn = int(art.plan.bm), int(art.plan.bn)
    if bm not in (32, 64) or bn not in (32, 64):
        raise ValueError(
            f"{art.isa.value} requires (plan.bm, plan.bn) in {{32, 64}}, got ({bm}, {bn})"
        )
    grid = (_ceil_div(int(prog.m), bm), _ceil_div(int(prog.n), bn), 1)
    tg = _contract_tg(art, 0, (128, 1, 1))
    kname = art.kernel_names[0]
    bufs: list[tuple[int, MetalBuffer, int]] = []
    for idx, ename in enumerate(op.in_edges):
        b = ctx.edge_binding(ename)
        bufs.append((idx, b.buf, b.offset))
    out_b = ctx.edge_binding(op.out_edges[0])
    bufs.append((len(op.in_edges), out_b.buf, out_b.offset))
    return [
        _MetalKernelDispatch(
            op_id=op.op_id,
            isa=art.isa,
            pipeline=pipelines[kname],
            grid=grid,
            threadgroup=tg,
            buffer_bindings=tuple(bufs),
        )
    ]


def _build_nax_ks4_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    grid = (_ceil_div(int(prog.m), 32), _ceil_div(int(prog.n), 32), 1)
    tg = _contract_tg(art, 0, (128, 1, 1))
    kname = art.kernel_names[0]
    bufs: list[tuple[int, MetalBuffer, int]] = []
    for idx, ename in enumerate(op.in_edges):
        b = ctx.edge_binding(ename)
        bufs.append((idx, b.buf, b.offset))
    out_b = ctx.edge_binding(op.out_edges[0])
    bufs.append((len(op.in_edges), out_b.buf, out_b.offset))
    return [
        _MetalKernelDispatch(
            op_id=op.op_id,
            isa=art.isa,
            pipeline=pipelines[kname],
            grid=grid,
            threadgroup=tg,
            buffer_bindings=tuple(bufs),
        )
    ]


def _build_c2_chunked_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    b_dim = max(1, int(prog.batch))
    d_dim = max(1, int(prog.n))
    splits = int(art.plan.split_factor)
    if splits < 2:
        raise ValueError(f"{art.isa.value} requires plan.split_factor >= 2, got {splits}")
    chunk_bytes = b_dim * splits * d_dim * 4
    ca_b = ctx.scratch_binding(op, "c2_chunk_a", chunk_bytes)
    cb_b = ctx.scratch_binding(op, "c2_chunk_b", chunk_bytes)
    a_b = ctx.edge_binding_for_air_ty(op.in_edges[0], "float")
    b_b = ctx.edge_binding(op.in_edges[1])
    y_b = ctx.edge_binding(op.out_edges[0])
    common_bufs = (
        (0, a_b.buf, a_b.offset),
        (1, b_b.buf, b_b.offset),
        (2, ca_b.buf, ca_b.offset),
        (3, cb_b.buf, cb_b.offset),
        (4, y_b.buf, y_b.offset),
    )
    grid = (_ceil_div(d_dim, 32), splits, b_dim)
    tg = (32, 1, 1)
    return [
        _MetalKernelDispatch(
            op_id=f"{op.op_id}__stage{s_idx}",
            isa=art.isa,
            pipeline=pipelines[kname],
            grid=grid,
            threadgroup=tg,
            buffer_bindings=common_bufs,
        )
        for s_idx, kname in enumerate(art.kernel_names, start=1)
    ]


def _build_simt_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    rep = art.air_reports[0]
    meta = dict(prog.metadata)
    wg = max(1, int(rep.max_wg_size))
    kind = prog.kind
    b_dim = max(1, int(prog.batch))
    m_dim = max(1, int(prog.m))
    n_dim = max(1, int(prog.n))

    if kind == "rms_norm":
        grid = (m_dim, b_dim, 1)
        tg = (wg, 1, 1)
    elif kind in ("pointwise", "vector"):
        numel = max(1, int(meta.get("numel", b_dim * m_dim * n_dim)))
        grid = (_ceil_div(numel, wg), 1, 1)
        tg = (wg, 1, 1)
    elif kind == "rope":
        head_dim = max(2, int(meta.get("head_dim", n_dim)))
        half_d = max(1, head_dim // 2)
        tg_x = min(wg, half_d)
        grid = (_ceil_div(half_d, tg_x), m_dim, 1)
        tg = (tg_x, 1, 1)
    elif kind == "repr_convert":
        n_blks = _ceil_div(n_dim, 64)
        grid = (n_blks, m_dim, 1)
        tg = (wg, 1, 1)
    elif rep.monoid_kind == "affine_scan":
        d_step = 64 if (rep.has_fwht64 and not rep.skip_fwht) else 32
        grid = (_ceil_div(n_dim, d_step), b_dim, 1)
        tg = (wg, 1, 1)
    elif rep.monoid_kind in ("online_lse", "welford"):
        grid = (m_dim, b_dim, 1)
        tg = (wg, 1, 1)
    elif rep.monoid_kind == "online_softmax":
        grid = (m_dim, b_dim, 1)
        tg = (wg, 1, 1)
    elif rep.monoid_kind == "sum":
        n_step = 64 if (rep.has_fwht64 and not rep.skip_fwht) else 32
        grid = (m_dim, _ceil_div(n_dim, n_step), b_dim)
        tg = (wg, 1, 1)
    else:
        raise ValueError(
            f"Unsupported APPLE_AIR_SIMT program kind={kind!r}, monoid={rep.monoid_kind!r}"
        )

    bufs = ctx.bind_from_arg_schema(op, rep.arg_schema)
    return [
        _MetalKernelDispatch(
            op_id=op.op_id,
            isa=art.isa,
            pipeline=pipelines[rep.kernel_name],
            grid=grid,
            threadgroup=tg,
            buffer_bindings=bufs,
        )
    ]


def _build_sg8x8_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    rep = art.air_reports[0]
    b_dim = max(1, int(prog.batch))
    m_dim = max(1, int(prog.m))
    n_dim = max(1, int(prog.n))
    tm = max(8, int(rep.tile_m))
    tn = max(8, int(rep.tile_n))
    tg = (max(32, int(rep.max_wg_size)), 1, 1)
    grid = (
        (_ceil_div(m_dim, tm), _ceil_div(n_dim, tn), b_dim)
        if rep.monoid_kind == "sum"
        else (_ceil_div(m_dim, tm), b_dim, 1)
    )
    bufs = ctx.bind_from_arg_schema(op, rep.arg_schema)
    return [
        _MetalKernelDispatch(
            op_id=op.op_id,
            isa=art.isa,
            pipeline=pipelines[rep.kernel_name],
            grid=grid,
            threadgroup=tg,
            buffer_bindings=bufs,
        )
    ]


def _build_split_reduce_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    rep1, rep2 = art.air_reports[0], art.air_reports[1]
    b_dim = max(1, int(prog.batch))
    m_dim = max(1, int(prog.m))
    n_dim = max(1, int(prog.n))
    splits = int(art.plan.split_factor)
    if splits < 2:
        raise ValueError(f"{art.isa.value} requires plan.split_factor >= 2, got {splits}")
    partial_b = ctx.scratch_binding(op, "splitk_partial", b_dim * splits * m_dim * n_dim * 4)
    bufs1 = ctx.bind_from_arg_schema(
        op, rep1.arg_schema, named_overrides={"PARTIAL": partial_b}
    )
    bufs2 = ctx.bind_from_arg_schema(
        op, rep2.arg_schema, named_overrides={"PARTIAL": partial_b}
    )
    n_step2 = 64 if (rep2.has_fwht64 and not rep2.skip_fwht) else 32
    grid1 = (
        (m_dim, n_dim, b_dim * splits)
        if rep1.weight_codec_bpe is not None
        else (m_dim, _ceil_div(n_dim, 32), b_dim * splits)
    )
    grid2 = (m_dim, _ceil_div(n_dim, n_step2), b_dim)
    return [
        _MetalKernelDispatch(
            op_id=f"{op.op_id}__stage1",
            isa=art.isa,
            pipeline=pipelines[rep1.kernel_name],
            grid=grid1,
            threadgroup=(max(32, int(rep1.max_wg_size)), 1, 1),
            buffer_bindings=bufs1,
        ),
        _MetalKernelDispatch(
            op_id=f"{op.op_id}__stage2",
            isa=art.isa,
            pipeline=pipelines[rep2.kernel_name],
            grid=grid2,
            threadgroup=(max(32, int(rep2.max_wg_size)), 1, 1),
            buffer_bindings=bufs2,
        ),
    ]


def _build_nax_codec_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    if len(art.air_reports) >= 2:
        return _build_split_reduce_dispatches(op, art, prog, pipelines, ctx)
    rep = art.air_reports[0]
    if rep.uses_simdgroup_matrix:
        return _build_sg8x8_dispatches(op, art, prog, pipelines, ctx)
    return _build_simt_dispatches(op, art, prog, pipelines, ctx)


def _build_nax_mixed_stratum_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    bm, bn = int(art.plan.bm), int(art.plan.bn)
    if bm not in (32, 64) or bn not in (32, 64):
        raise ValueError(
            f"{art.isa.value} requires (plan.bm, plan.bn) in {{32, 64}}, got ({bm}, {bn})"
        )
    grid = (_ceil_div(int(prog.m), bm), _ceil_div(int(prog.n), bn), 1)
    tg = _contract_tg(art, 0, (128, 1, 1))
    kname = art.kernel_names[0]
    bufs: list[tuple[int, MetalBuffer, int]] = []
    for idx, ename in enumerate(op.in_edges):
        b = ctx.edge_binding(ename)
        bufs.append((idx, b.buf, b.offset))
    out_b = ctx.edge_binding(op.out_edges[0])
    bufs.append((len(op.in_edges), out_b.buf, out_b.offset))
    return [
        _MetalKernelDispatch(
            op_id=op.op_id,
            isa=art.isa,
            pipeline=pipelines[kname],
            grid=grid,
            threadgroup=tg,
            buffer_bindings=tuple(bufs),
        )
    ]


def _build_nax_attn_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    meta = dict(prog.metadata)
    b_dim = max(1, int(prog.batch))
    q_len = max(1, int(prog.m))
    d_v = max(1, int(meta.get("D_v", int(prog.n))))
    bq = int(art.plan.bm)
    if bq not in (32, 64):
        raise ValueError(f"{art.isa.value} requires plan.bm in {{32, 64}}, got {bq}")
    kname1 = art.kernel_names[0]
    tg1 = _contract_tg(art, 0, (128, 1, 1))
    if art.stage_count == 1:
        bufs = tuple(
            (idx, ctx.edge_binding(e).buf, ctx.edge_binding(e).offset)
            for idx, e in enumerate((*op.in_edges, *op.out_edges))
        )
        return [
            _MetalKernelDispatch(
                op_id=op.op_id,
                isa=art.isa,
                pipeline=pipelines[kname1],
                grid=(_ceil_div(q_len, bq), b_dim, 1),
                threadgroup=tg1,
                buffer_bindings=bufs,
            )
        ]
    splits = int(art.plan.split_factor)
    if splits < 2:
        raise ValueError(f"{art.isa.value} requires plan.split_factor >= 2, got {splits}")
    po_b = ctx.scratch_binding(op, "splitkv_partial", b_dim * splits * q_len * d_v * 4)
    plse_b = ctx.scratch_binding(op, "splitkv_lse", b_dim * splits * q_len * 4)
    in_bufs = [
        (idx, ctx.edge_binding(e).buf, ctx.edge_binding(e).offset)
        for idx, e in enumerate(op.in_edges)
    ]
    n_in = len(in_bufs)
    bufs1 = tuple(
        in_bufs
        + [(n_in, po_b.buf, po_b.offset), (n_in + 1, plse_b.buf, plse_b.offset)]
    )
    out_b = ctx.edge_binding(op.out_edges[0])
    bufs2 = (
        (0, po_b.buf, po_b.offset),
        (1, plse_b.buf, plse_b.offset),
        (2, out_b.buf, out_b.offset),
    )
    kname2 = art.kernel_names[1]
    tg2 = _contract_tg(art, 1, (128, 1, 1))
    return [
        _MetalKernelDispatch(
            op_id=f"{op.op_id}__stage1",
            isa=art.isa,
            pipeline=pipelines[kname1],
            grid=(_ceil_div(q_len, bq), splits, b_dim),
            threadgroup=tg1,
            buffer_bindings=bufs1,
        ),
        _MetalKernelDispatch(
            op_id=f"{op.op_id}__stage2",
            isa=art.isa,
            pipeline=pipelines[kname2],
            grid=(q_len, b_dim, 1),
            threadgroup=tg2,
            buffer_bindings=bufs2,
        ),
    ]


def _load_native_apple_engine_lib(
    lib_name: str,
    avail_symbol: str,
    required_symbols: Sequence[str],
    isa: LoweringISA,
) -> ctypes.CDLL:
    """Load an Apple Silicon ANE or SME2 native dylib fail-closed (zero silent fallback)."""
    try:
        loaded = load_metal_dylib("", (lib_name,))
    except (FileNotFoundError, OSError) as exc:
        raise RuntimeError(
            f"Native {isa.value} runtime library {lib_name!r} is not built or cannot be loaded "
            f"({exc}); silent fallback is forbidden."
        ) from exc
    avail_fn = getattr(loaded, avail_symbol, None)
    if avail_fn is None:
        raise RuntimeError(
            f"Native {isa.value} library {lib_name!r} missing availability symbol {avail_symbol!r}"
        )
    avail_fn.argtypes = []
    avail_fn.restype = ctypes.c_int
    if int(avail_fn()) == 0:
        raise RuntimeError(
            f"Native {isa.value} engine reported unavailable on this host ({avail_symbol}() == 0)"
        )
    for sym in required_symbols:
        if getattr(loaded, sym, None) is None:
            raise RuntimeError(
                f"Native {isa.value} library {lib_name!r} missing required symbol {sym!r}"
            )
    return loaded


def _build_ane_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    del pipelines
    if art.isa is not LoweringISA.APPLE_ANE:
        raise ValueError(f"Expected APPLE_ANE artifact, got {art.isa.value!r}")
    meta = dict(art.metadata)
    lib_name = art.aot_library or "libmesh-as4-ane.dylib"
    create_sym = str(meta.get("create_symbol", "mesh_as4_ane_create_fp16"))
    exec_sym = str(art.aot_symbol or meta.get("exec_symbol", "mesh_as4_ane_exec_fp16"))
    dtype_tag = str(meta.get("dtype_tag", "fp16"))
    lib = _load_native_apple_engine_lib(
        lib_name,
        "mesh_as4_ane_available",
        (create_sym, exec_sym, "mesh_as4_ane_destroy"),
        LoweringISA.APPLE_ANE,
    )
    if len(op.in_edges) < 2 or not op.out_edges:
        raise ValueError(
            f"APPLE_ANE op {op.op_id!r} requires >=2 input edges and >=1 output edge"
        )
    x_b = ctx.edge_binding(op.in_edges[0])
    w_b = ctx.edge_binding(op.in_edges[1])
    y_b = ctx.edge_binding(op.out_edges[0])
    m_dim, n_dim, k_dim = int(prog.m), int(prog.n), int(prog.k)

    destroy_fn = getattr(lib, "mesh_as4_ane_destroy")
    destroy_fn.argtypes = [ctypes.c_void_p]
    destroy_fn.restype = None

    if dtype_tag == "fp16":
        create_fn = getattr(lib, create_sym)
        create_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        create_fn.restype = ctypes.c_void_p
        plan_ptr = int(
            create_fn(ctypes.c_void_p(w_b.buf.ptr + w_b.offset), m_dim, k_dim, 0, n_dim)
            or 0
        )
        if not plan_ptr:
            raise RuntimeError(
                f"APPLE_ANE {create_sym} returned NULL for op {op.op_id!r} (M={m_dim}, N={n_dim}, K={k_dim})"
            )
        exec_fn = getattr(lib, exec_sym)
        exec_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
        ]
        exec_fn.restype = ctypes.c_int

        def _run_ane_fp16() -> None:
            rc = int(
                exec_fn(
                    ctypes.c_void_p(plan_ptr),
                    ctypes.c_void_p(x_b.buf.ptr + x_b.offset),
                    ctypes.c_void_p(y_b.buf.ptr + y_b.offset),
                    n_dim,
                    0,
                    0.0,
                )
            )
            if rc != 0:
                raise RuntimeError(
                    f"APPLE_ANE {exec_sym} failed with rc={rc} for op {op.op_id!r}"
                )

        host_fn: Callable[[], None] = _run_ane_fp16
    else:
        if len(op.in_edges) < 4:
            raise ValueError(
                f"APPLE_ANE {dtype_tag} op {op.op_id!r} requires 4 input edges (X, W, SX, SW)"
            )
        sx_b = ctx.edge_binding(op.in_edges[2])
        sw_b = ctx.edge_binding(op.in_edges[3])
        create_fn = getattr(lib, create_sym)
        create_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        create_fn.restype = ctypes.c_void_p
        plan_ptr = int(
            create_fn(
                ctypes.c_void_p(w_b.buf.ptr + w_b.offset),
                ctypes.c_void_p(sw_b.buf.ptr + sw_b.offset),
                m_dim,
                k_dim,
                0,
                n_dim,
            )
            or 0
        )
        if not plan_ptr:
            raise RuntimeError(
                f"APPLE_ANE {create_sym} returned NULL for op {op.op_id!r} (M={m_dim}, N={n_dim}, K={k_dim})"
            )
        exec_fn = getattr(lib, exec_sym)
        exec_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
        ]
        exec_fn.restype = ctypes.c_int

        def _run_ane_q() -> None:
            rc = int(
                exec_fn(
                    ctypes.c_void_p(plan_ptr),
                    ctypes.c_void_p(x_b.buf.ptr + x_b.offset),
                    ctypes.c_void_p(sx_b.buf.ptr + sx_b.offset),
                    ctypes.c_void_p(y_b.buf.ptr + y_b.offset),
                    n_dim,
                    0,
                    0.0,
                )
            )
            if rc != 0:
                raise RuntimeError(
                    f"APPLE_ANE {exec_sym} failed with rc={rc} for op {op.op_id!r}"
                )

        host_fn = _run_ane_q

    def _cleanup_ane() -> None:
        destroy_fn(ctypes.c_void_p(plan_ptr))

    ctx.cleanup_fns.append(_cleanup_ane)
    label = art.kernel_names[0] if art.kernel_names else op.op_id
    return [
        _MetalKernelDispatch(
            op_id=op.op_id,
            isa=LoweringISA.APPLE_ANE,
            pipeline=None,
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            buffer_bindings=(
                (0, x_b.buf, x_b.offset),
                (1, w_b.buf, w_b.offset),
                (2, y_b.buf, y_b.offset),
            ),
            host_fn=host_fn,
            label=label,
        )
    ]


def _build_sme2_dispatches(
    op: SolvedTileOp,
    art: LoweredDispatchArtifact,
    prog: TileMonoidProgram,
    pipelines: dict[str, MetalPipeline],
    ctx: _DispatchContext,
) -> list[_MetalKernelDispatch]:
    del pipelines
    if art.isa is not LoweringISA.APPLE_SME2:
        raise ValueError(f"Expected APPLE_SME2 artifact, got {art.isa.value!r}")
    meta = dict(art.metadata)
    lib_name = art.aot_library or "libmesh-sme2.dylib"
    pack_sym = str(meta.get("pack_symbol", "mesh_sme2_pack_w_bf16"))
    exec_sym = str(art.aot_symbol or meta.get("exec_symbol", "mesh_sme2_gemm_bf16"))
    dtype_tag = str(meta.get("dtype_tag", "bf16"))
    packed_bytes_sym = (
        "mesh_sme2_packed_bf16_bytes"
        if dtype_tag == "bf16"
        else "mesh_sme2_packed_i8_bytes"
    )
    lib = _load_native_apple_engine_lib(
        lib_name,
        "mesh_sme2_available",
        (packed_bytes_sym, pack_sym, exec_sym),
        LoweringISA.APPLE_SME2,
    )
    if len(op.in_edges) < 2 or not op.out_edges:
        raise ValueError(
            f"APPLE_SME2 op {op.op_id!r} requires >=2 input edges and >=1 output edge"
        )
    x_b = ctx.edge_binding(op.in_edges[0])
    w_b = ctx.edge_binding(op.in_edges[1])
    y_b = ctx.edge_binding(op.out_edges[0])
    m_dim, n_dim, k_dim = int(prog.m), int(prog.n), int(prog.k)

    packed_bytes_fn = getattr(lib, packed_bytes_sym)
    packed_bytes_fn.argtypes = [ctypes.c_int, ctypes.c_int]
    packed_bytes_fn.restype = ctypes.c_size_t
    wp_nbytes = int(packed_bytes_fn(n_dim, k_dim))
    wp_b = ctx.alloc_extra(max(_ARENA_ALIGN_BYTES, wp_nbytes))

    pack_fn = getattr(lib, pack_sym)
    pack_fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    pack_fn.restype = None
    pack_fn(
        ctypes.c_void_p(w_b.buf.ptr + w_b.offset),
        ctypes.c_void_p(wp_b.buf.ptr + wp_b.offset),
        0,
        n_dim,
        k_dim,
    )

    if dtype_tag == "bf16":
        gemm_fn = getattr(lib, exec_sym)
        gemm_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
        ]
        gemm_fn.restype = None

        def _run_sme2_bf16() -> None:
            gemm_fn(
                ctypes.c_void_p(x_b.buf.ptr + x_b.offset),
                ctypes.c_void_p(wp_b.buf.ptr + wp_b.offset),
                ctypes.c_void_p(y_b.buf.ptr + y_b.offset),
                m_dim,
                n_dim,
                0,
                n_dim,
                k_dim,
                0,
                0.0,
                0,
            )

        host_fn: Callable[[], None] = _run_sme2_bf16
    else:
        if len(op.in_edges) < 4:
            raise ValueError(
                f"APPLE_SME2 {dtype_tag} op {op.op_id!r} requires 4 input edges (X, W, SX, SW)"
            )
        sx_b = ctx.edge_binding(op.in_edges[2])
        sw_b = ctx.edge_binding(op.in_edges[3])
        gemm_q_fn = getattr(lib, exec_sym)
        gemm_q_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
        ]
        gemm_q_fn.restype = None

        def _run_sme2_q() -> None:
            gemm_q_fn(
                ctypes.c_void_p(x_b.buf.ptr + x_b.offset),
                ctypes.c_void_p(wp_b.buf.ptr + wp_b.offset),
                ctypes.c_void_p(sx_b.buf.ptr + sx_b.offset),
                ctypes.c_void_p(sw_b.buf.ptr + sw_b.offset),
                ctypes.c_void_p(y_b.buf.ptr + y_b.offset),
                m_dim,
                n_dim,
                0,
                n_dim,
                k_dim,
                0,
                0.0,
                0,
            )

        host_fn = _run_sme2_q

    label = art.kernel_names[0] if art.kernel_names else op.op_id
    return [
        _MetalKernelDispatch(
            op_id=op.op_id,
            isa=LoweringISA.APPLE_SME2,
            pipeline=None,
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            buffer_bindings=(
                (0, x_b.buf, x_b.offset),
                (1, wp_b.buf, wp_b.offset),
                (2, y_b.buf, y_b.offset),
            ),
            host_fn=host_fn,
            label=label,
        )
    ]


_APPLE_DISPATCH_BUILDERS: dict[LoweringISA, DispatchBuilderFn] = {
    LoweringISA.APPLE_AIR_NAX_FULLK: _build_nax_fullk_dispatches,
    LoweringISA.APPLE_AIR_NAX_KS4: _build_nax_ks4_dispatches,
    LoweringISA.APPLE_AIR_NAX_ATTN: _build_nax_attn_dispatches,
    LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM: _build_nax_mixed_stratum_dispatches,
    LoweringISA.APPLE_AIR_NAX_CODEC: _build_nax_codec_dispatches,
    LoweringISA.APPLE_AIR_SG8X8: _build_sg8x8_dispatches,
    LoweringISA.APPLE_AIR_SPLIT_REDUCE: _build_split_reduce_dispatches,
    LoweringISA.APPLE_AIR_C2_CHUNKED: _build_c2_chunked_dispatches,
    LoweringISA.APPLE_AIR_SIMT: _build_simt_dispatches,
    LoweringISA.APPLE_ANE: _build_ane_dispatches,
    LoweringISA.APPLE_SME2: _build_sme2_dispatches,
}
_ISA_DISPATCH_BUILDERS: dict[LoweringISA, DispatchBuilderFn] = _APPLE_DISPATCH_BUILDERS


# ============================================================================
# 4. CompiledMetalSolvedGraph (Thin Native Metal 4 Executor)
# ============================================================================


_TRANSFER_OP_KINDS: frozenset[str] = frozenset({"transfer", "allreduce"})

_COLLECTIVE_KIND_ALIASES: dict[str, str] = {
    "allreduce": "allreduce",
    "all_reduce": "allreduce",
    "ar": "allreduce",
    "allgather": "allgather",
    "all_gather": "allgather",
    "ag": "allgather",
    "reducescatter": "reducescatter",
    "reduce_scatter": "reducescatter",
    "rs": "reducescatter",
    "ep_combine": "reducescatter",
    "all_to_all": "all_to_all",
    "alltoall": "all_to_all",
    "a2a": "all_to_all",
    "ep_dispatch": "all_to_all",
    "p2p": "p2p",
    "send": "p2p",
    "recv": "p2p",
    "send_recv": "p2p",
    "ring_fetch": "p2p",
    "weight_ring_fetch": "p2p",
}

_MONOID_TO_SPEC: dict[str, tuple[str, int]] = {
    "c0_sum": ("c0_sum", ALG_C0_COMM),
    "c0_add": ("c0_sum", ALG_C0_COMM),
    "sum": ("c0_sum", ALG_C0_COMM),
    "add": ("c0_sum", ALG_C0_COMM),
    "c1_online_softmax": ("c1_online_softmax", ALG_C1_LIFTED),
    "online_softmax": ("c1_online_softmax", ALG_C1_LIFTED),
    "lse": ("c1_online_softmax", ALG_C1_LIFTED),
    "c2_affine_scan": ("c2_affine_scan", ALG_C2_INTERVAL),
    "affine_scan": ("c2_affine_scan", ALG_C2_INTERVAL),
    "overwrite": ("overwrite", ALG_C0_COMM),
    "none": ("overwrite", ALG_C0_COMM),
}

_NAMED_WIRE_CODECS: dict[str, WireCodecSpec] = {
    "bf16": WIRE_CODEC_BF16,
    "had6_pk": WIRE_CODEC_HAD6_PK,
    "had_int6_pk": WIRE_CODEC_HAD6_PK,
    "had8": WIRE_CODEC_HAD8,
    "had_int8": WIRE_CODEC_HAD8,
    "had8_gather": WIRE_CODEC_HAD8_GATHER,
    "raw_u8": WIRE_CODEC_RAW_U8,
}


def _extract_transfer_spec(
    op: SolvedTileOp,
    solved: SolvedTileGraph,
    *,
    rank: int,
    world_size: int,
) -> tuple[str, str, WireCodecSpec, TileTransferEdge]:
    """Extract collective kind, monoid, wire codec, and verified ``TileTransferEdge``."""
    op_attrs: dict[str, Any] = dict(op.attrs)
    ir_attrs: dict[str, Any] = (
        dict(op.orig_ir_node.attrs)
        if (
            op.orig_ir_node is not None
            and isinstance(getattr(op.orig_ir_node, "attrs", None), Mapping)
        )
        else {}
    )
    prog_meta: dict[str, Any] = (
        dict(op.tile_program.metadata) if op.tile_program is not None else {}
    )

    def _lookup(key: str, default: Any = None) -> Any:
        if key in op_attrs:
            return op_attrs[key]
        if key in ir_attrs:
            return ir_attrs[key]
        if key in prog_meta:
            return prog_meta[key]
        return default

    raw_te = _lookup("transfer_edge")
    raw_ck: Any = _lookup("collective_kind")
    if raw_ck is None:
        coll = _lookup("collective")
        if isinstance(coll, str):
            raw_ck = coll
    if raw_ck is None and isinstance(raw_te, str):
        raw_ck = raw_te
    if raw_ck is not None and str(raw_ck).strip():
        ck_key = str(raw_ck).strip().lower()
        if ck_key not in _COLLECTIVE_KIND_ALIASES:
            raise ValueError(
                f"Unknown collective kind {raw_ck!r} for transfer op {op.op_id!r}"
            )
        collective_kind = _COLLECTIVE_KIND_ALIASES[ck_key]
    else:
        collective_kind = "allreduce"

    raw_monoid = _lookup("monoid_kind", _lookup("monoid"))
    if raw_monoid is None and op.tile_program is not None:
        raw_monoid = getattr(op.tile_program.fold.monoid, "combine_kind", None)
    if raw_monoid is not None and str(raw_monoid).strip():
        mk_key = str(raw_monoid).strip().lower()
        if mk_key not in _MONOID_TO_SPEC:
            raise ValueError(
                f"Unknown transfer monoid {raw_monoid!r} for op {op.op_id!r}"
            )
        monoid_kind, alg_class = _MONOID_TO_SPEC[mk_key]
    elif collective_kind in ("allreduce", "reducescatter"):
        monoid_kind, alg_class = ("c0_sum", ALG_C0_COMM)
    else:
        monoid_kind, alg_class = ("overwrite", ALG_C0_COMM)

    raw_alg = _lookup("alg_class")
    if isinstance(raw_alg, int) and not isinstance(raw_alg, bool):
        alg_class = int(raw_alg)

    wc_expr = _lookup("wire_codec_expr", _lookup("codec_expr"))
    raw_wc = _lookup("wire_codec")
    if isinstance(wc_expr, CodecExpr):
        wire_codec = WireCodecSpec.from_codec_expr(wc_expr)
    elif isinstance(raw_wc, CodecExpr):
        wire_codec = WireCodecSpec.from_codec_expr(raw_wc)
    elif isinstance(raw_wc, WireCodecSpec):
        wire_codec = raw_wc
    elif isinstance(raw_wc, str) and raw_wc.strip():
        wc_key = raw_wc.strip().lower()
        wire_codec = _NAMED_WIRE_CODECS.get(wc_key, WireCodecSpec(name=wc_key))
    elif bool(_lookup("egraph_wire_hadamard_legal", False)) or op.in_state.is_fwht64:
        wire_codec = WIRE_CODEC_HAD6_PK
    else:
        wire_codec = WIRE_CODEC_BF16

    src_is_fwht64 = bool(op.in_state.is_fwht64) or bool(_lookup("src_fwht64", False))
    dst_is_fwht64 = bool(op.out_state.is_fwht64) or bool(_lookup("dst_fwht64", False))
    wire_homomorphic = bool(wire_codec.is_orthogonal) and monoid_kind in (
        "overwrite",
        "c0_sum",
        "c1_online_softmax",
        "c2_affine_scan",
    )
    skip_encode_fwht = src_is_fwht64 and wire_homomorphic
    skip_decode_fwht = dst_is_fwht64 and wire_homomorphic

    edge_name = op.in_edges[0] if op.in_edges else (op.out_edges[0] if op.out_edges else "")
    se = solved.edges.get(edge_name) if edge_name else None
    if se is not None and len(se.shape) >= 2:
        num_rows = max(1, math.prod(int(d) for d in se.shape[:-1]))
        row_elems = max(1, int(se.shape[-1]))
    elif se is not None and len(se.shape) == 1:
        num_rows = 1
        row_elems = max(1, int(se.shape[0]))
    else:
        num_rows = 1
        row_elems = max(1, int(se.num_elems) if se is not None else 1)

    if isinstance(raw_te, TileTransferEdge):
        transfer_edge = raw_te
    else:
        dst_node = (rank + 1) % world_size if world_size > 1 else rank
        transfer_edge = TileTransferEdge(
            edge_id=f"{op.op_id}_{collective_kind}_r{rank}_w{world_size}",
            src=Placement(node_id=rank, device_id=0, space=MemorySpace.UNIFIED),
            dst=Placement(node_id=dst_node, device_id=0, space=MemorySpace.UNIFIED),
            num_rows=num_rows,
            row_elems=row_elems,
            wire_codec=wire_codec,
            monoid_kind=monoid_kind,
            alg_class=alg_class,
            src_basis="had64" if src_is_fwht64 else "identity",
            dst_basis="had64" if dst_is_fwht64 else "identity",
            skip_encode_fwht=skip_encode_fwht,
            skip_decode_fwht=skip_decode_fwht,
        )
    check_tile_transfer_edge(transfer_edge)
    return (collective_kind, monoid_kind, wire_codec, transfer_edge)


def _fallback_transfer_plan(op: SolvedTileOp) -> ParetoTilePlan:
    if op.plan is not None:
        return op.plan
    return ParetoTilePlan(
        way_tag="metal_transfer",
        bm=1,
        bn=1,
        bk=1,
        stages=1,
        num_subgroups=1,
        split_factor=1,
        q_in_regs=False,
        swizzle_bits=0,
        swizzle_base=0,
        swizzle_shift=0,
        sram_bytes=0,
        est_regs_per_thread=0,
        active_tgs_per_cu=1,
        total_tgs=1,
        arithmetic_intensity=0.0,
        est_us=float(op.est_us),
        uses_hw_oob_zero=False,
        exec_mode="vector",
        lowering_isa=op.lowering_isa,
        exec_codomain=str(op.out_state.exec_codomain),
    )


class CompiledMetalSolvedGraph:
    """Thin, zero-heuristic Apple Silicon Metal 4 executor over ``SolvedTileGraph``.

    Symmetric mirror of ``CompiledSM120MeshGraph``:
      - Lowers every op strictly via ``solver_dispatch.lower_solved_tile_graph``.
      - Loads all ``MTLB`` pipelines once at compile time.
      - Allocates ONE shared arena ``MetalBuffer`` (or ZERO private arena when
        bound to a cooperative ``CooperativePageTablePlan`` + ``shared_page_table_buf``).
      - Encodes all compute ops and any non-in-place persistent-state writebacks
        into ONE ``MTLCommandBuffer`` per execution step.
    """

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
        if eff_ws < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= eff_rank < eff_ws):
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size ({eff_ws}), got {rank}"
            )
        eff_node = node_arch if node_arch is not None else M5_MAX_NODE
        if isinstance(graph_or_solved, SolvedTileGraph):
            solved = graph_or_solved
        else:
            from .fx_lower import lift_mesh_ir_to_tile_graph
            from .numerics_ir import MeshIRGraph

            if not isinstance(graph_or_solved, MeshIRGraph):
                raise TypeError(
                    "CompiledMetalSolvedGraph expects SolvedTileGraph or MeshIRGraph; "
                    f"got {type(graph_or_solved).__name__}"
                )
            lift_mesh_ir_to_tile_graph(graph_or_solved)
            solved = compile_to_solved_tile_graph(
                graph_or_solved,
                eff_node,
                input_names=input_names,
                output_names=output_names,
                state_pairs=state_pairs,
                persistent_ports=persistent_ports,
            )

        self.node_arch: NodeArch = eff_node
        self.solved_tile_graph: SolvedTileGraph = solved
        self.world_size: int = eff_ws
        self.rank: int = eff_rank
        self.device: MetalDevice = (
            device if device is not None else MetalDevice.system_default()
        )
        self.param_tensors: dict[str, torch.Tensor] = dict(param_tensors or {})
        self.page_table_plan: CooperativePageTablePlan | None = page_table_plan
        self.program_id: str | None = program_id
        self.shared_page_table_buf: MetalBuffer | None = shared_page_table_buf

        self._owned_bufs: list[MetalBuffer] = []
        self._pipelines: list[MetalPipeline] = []
        self._cleanup_fns: list[Callable[[], None]] = []
        self._arena_buf: MetalBuffer | None = None
        self.arena_bytes: int = 0
        self.user_input_names: tuple[str, ...] = ()
        self.output_names: tuple[str, ...] = ()
        self._input_bindings: list[tuple[str, _BufBinding]] = []
        self._output_specs: list[_OutputSpec] = []
        self._persistent_port_bindings: dict[str, _BufBinding] = {}
        self._writebacks: tuple[_BlitWriteback, ...] = ()
        self._dispatches: tuple[_MetalKernelDispatch, ...] = ()
        self.transfer_edges: tuple[TileTransferEdge, ...] = ()
        self.lowered_graph: LoweredSolvedGraph = self._lower_graph_with_transfers(
            solved, eff_node
        )
        self.solver_artifacts: tuple[tuple[str, LoweredDispatchArtifact], ...] = (
            self.lowered_graph.artifacts
        )
        self.num_ops: int = len(solved.ops)
        self._compile_runtime()

    def _lower_graph_with_transfers(
        self, solved: SolvedTileGraph, eff_node: NodeArch
    ) -> LoweredSolvedGraph:
        has_transfer = any(op.op_kind in _TRANSFER_OP_KINDS for op in solved.ops)
        if not has_transfer:
            return lower_solved_tile_graph(solved, eff_node)
        compute_ops = tuple(
            op for op in solved.ops if op.op_kind not in _TRANSFER_OP_KINDS
        )
        compute_lowered = lower_solved_tile_graph(
            replace(solved, ops=compute_ops), eff_node
        )
        comp_by_id: dict[str, LoweredDispatchArtifact] = dict(compute_lowered.artifacts)
        merged: list[tuple[str, LoweredDispatchArtifact]] = []
        for op in solved.ops:
            if op.op_kind in _TRANSFER_OP_KINDS:
                ckind, mkind, wspec, edge = _extract_transfer_spec(
                    op, solved, rank=self.rank, world_size=self.world_size
                )
                merged.append(
                    (
                        op.op_id,
                        LoweredDispatchArtifact(
                            isa=op.lowering_isa,
                            plan=_fallback_transfer_plan(op),
                            node_name=eff_node.sku_id,
                            est_us=float(op.est_us),
                            stage_count=1,
                            kernel_names=(f"metal_transfer_{ckind}",),
                            launch_contracts=(),
                            metallib_bytes=None,
                            metadata=(
                                ("op_kind", op.op_kind),
                                ("collective_kind", ckind),
                                ("monoid_kind", mkind),
                                ("wire_codec", wspec.name),
                                ("world_size", self.world_size),
                                ("edge_id", edge.edge_id),
                            ),
                        ),
                    )
                )
            else:
                merged.append((op.op_id, comp_by_id[op.op_id]))
        return replace(
            compute_lowered, solved_graph=solved, artifacts=tuple(merged)
        )

    @classmethod
    def from_solved_tile_graph(
        cls,
        solved: SolvedTileGraph,
        *,
        node_arch: NodeArch | None = None,
        param_tensors: Mapping[str, torch.Tensor] | None = None,
        page_table_plan: CooperativePageTablePlan | None = None,
        program_id: str | None = None,
        shared_page_table_buf: MetalBuffer | None = None,
        device: MetalDevice | None = None,
        world_size: int = 1,
        rank: int = 0,
    ) -> CompiledMetalSolvedGraph:
        """Build a native Metal 4 executor directly from a ``SolvedTileGraph``."""
        return cls(
            solved,
            node_arch=node_arch,
            param_tensors=param_tensors,
            page_table_plan=page_table_plan,
            program_id=program_id,
            shared_page_table_buf=shared_page_table_buf,
            device=device,
            world_size=world_size,
            rank=rank,
        )

    def _alloc_owned(self, nbytes: int) -> MetalBuffer:
        buf = self.device.alloc_buffer(max(_ARENA_ALIGN_BYTES, int(nbytes)))
        self._owned_bufs.append(buf)
        return buf

    def _compile_runtime(self) -> None:
        solved = self.solved_tile_graph
        edges = solved.edges
        ports = tuple(solved.persistent_state_ports)

        use_shared_pt = self.page_table_plan is not None
        prog_offsets: dict[str, int] = {}
        pers_offsets: dict[str, int] = {}
        if use_shared_pt:
            assert self.page_table_plan is not None
            if self.program_id is None:
                if len(self.page_table_plan.program_ids) != 1:
                    raise ValueError(
                        "program_id is required for multi-program CooperativePageTablePlan"
                    )
                self.program_id = self.page_table_plan.program_ids[0]
            if self.program_id not in self.page_table_plan.program_buffer_offsets:
                raise KeyError(
                    f"Unknown program_id {self.program_id!r} in CooperativePageTablePlan"
                )
            prog_offsets = dict(
                self.page_table_plan.program_buffer_offsets[self.program_id]
            )
            pers_offsets = dict(self.page_table_plan.persistent_offsets)
            pt_total = int(self.page_table_plan.total_page_table_bytes)
            if self.shared_page_table_buf is None:
                self.shared_page_table_buf = self._alloc_owned(pt_total)
            elif self.shared_page_table_buf.nbytes < pt_total:
                raise ValueError(
                    f"shared_page_table_buf too small ({self.shared_page_table_buf.nbytes} < {pt_total})"
                )
            self.arena_bytes = 0
            self._arena_buf = None
        else:
            self.arena_bytes = int(solved.total_arena_bytes)
            self._arena_buf = (
                self._alloc_owned(self.arena_bytes) if self.arena_bytes > 0 else None
            )

        edge_bindings: dict[str, _BufBinding] = {}
        scratch_bindings: dict[str, _BufBinding] = {}

        # 1. Bind persistent state ports & identify non-in-place writebacks.
        port_in_edges = {p.in_edge for p in ports}
        writeback_pairs: list[tuple[str, str, int]] = []
        for p in ports:
            in_e = edges.get(p.in_edge)
            out_e = edges.get(p.out_edge)
            psz = max(
                int(p.size_bytes),
                int(in_e.nbytes) if in_e is not None else 0,
                int(out_e.nbytes) if out_e is not None else 0,
                _ARENA_ALIGN_BYTES,
            )
            if p.port_id not in self._persistent_port_bindings:
                if use_shared_pt:
                    assert self.shared_page_table_buf is not None
                    if p.port_id not in pers_offsets:
                        raise KeyError(
                            f"Persistent port {p.port_id!r} missing from CooperativePageTablePlan"
                        )
                    self._persistent_port_bindings[p.port_id] = _BufBinding(
                        self.shared_page_table_buf, int(pers_offsets[p.port_id]), psz
                    )
                else:
                    pbuf = self._alloc_owned(psz)
                    self._persistent_port_bindings[p.port_id] = _BufBinding(
                        pbuf, 0, psz
                    )
            pb = self._persistent_port_bindings[p.port_id]
            in_ok = p.in_edge in edges
            out_ok = p.out_edge in edges
            if in_ok and out_ok and p.in_edge != p.out_edge:
                edge_bindings[p.in_edge] = pb
                copy_sz = min(
                    int(edges[p.in_edge].nbytes), int(edges[p.out_edge].nbytes)
                )
                writeback_pairs.append((p.out_edge, p.in_edge, copy_sz))
            elif in_ok:
                edge_bindings[p.in_edge] = pb
            elif out_ok:
                edge_bindings[p.out_edge] = pb

        # 2. Upload weights / parameter tensors once into MetalBuffers.
        for nm in (*solved.weight_edges, *self.param_tensors.keys()):
            if nm in edge_bindings or nm not in self.param_tensors or nm not in edges:
                continue
            pt = self.param_tensors[nm]
            nbytes = max(int(edges[nm].nbytes), int(pt.numel() * pt.element_size()))
            wbuf = self._alloc_owned(nbytes)
            wbuf.copy_from_tensor(pt)
            edge_bindings[nm] = _BufBinding(wbuf, 0, nbytes)

        # 3. Allocate reusable MetalBuffers for external user inputs.
        user_inputs = [
            nm
            for nm in solved.input_edges
            if nm not in self.param_tensors and nm not in port_in_edges
        ]
        self.user_input_names = tuple(user_inputs)
        self._input_bindings = []
        for nm in user_inputs:
            if nm not in edge_bindings:
                nbytes = max(16, int(edges[nm].nbytes))
                ibuf = self._alloc_owned(nbytes)
                edge_bindings[nm] = _BufBinding(ibuf, 0, nbytes)
            self._input_bindings.append((nm, edge_bindings[nm]))

        # 4. Bind intermediate edges to shared page table or private WaveArenaIR slab.
        for nm, se in edges.items():
            if nm in edge_bindings:
                continue
            if use_shared_pt and nm in prog_offsets:
                assert self.shared_page_table_buf is not None
                edge_bindings[nm] = _BufBinding(
                    self.shared_page_table_buf, int(prog_offsets[nm]), int(se.nbytes)
                )
            elif (
                not use_shared_pt
                and self._arena_buf is not None
                and int(se.arena_offset_bytes) >= 0
            ):
                edge_bindings[nm] = _BufBinding(
                    self._arena_buf, int(se.arena_offset_bytes), int(se.nbytes)
                )
            else:
                obuf = self._alloc_owned(max(16, int(se.nbytes)))
                edge_bindings[nm] = _BufBinding(obuf, 0, max(16, int(se.nbytes)))

        # 5. Bind WaveArenaIR / page-table intra-op scratch buffers.
        for spec in solved.scratch_specs:
            sid = spec.scratch_id
            if use_shared_pt and sid in prog_offsets:
                assert self.shared_page_table_buf is not None
                scratch_bindings[sid] = _BufBinding(
                    self.shared_page_table_buf,
                    int(prog_offsets[sid]),
                    int(spec.size_bytes),
                )
            elif (
                not use_shared_pt
                and self._arena_buf is not None
                and sid in solved.scratch_offsets
            ):
                scratch_bindings[sid] = _BufBinding(
                    self._arena_buf,
                    int(solved.scratch_offsets[sid]),
                    int(spec.size_bytes),
                )

        # 6. Prepare output specs and on-device persistent-state writebacks.
        self.output_names = tuple(solved.output_edges)
        self._output_specs = []
        for out_nm in self.output_names:
            se = edges[out_nm]
            shape = tuple(int(d) for d in se.shape)
            dtype = _edge_torch_dtype(se.state)
            self._output_specs.append(
                _OutputSpec(out_nm, edge_bindings[out_nm], shape, dtype)
            )

        wbs: list[_BlitWriteback] = []
        for src_nm, dst_nm, copy_sz in writeback_pairs:
            sb = edge_bindings[src_nm]
            db = edge_bindings[dst_nm]
            if copy_sz > 0 and (sb.buf is not db.buf or sb.offset != db.offset):
                wbs.append(_BlitWriteback(sb.buf, sb.offset, db.buf, db.offset, copy_sz))
        self._writebacks = tuple(wbs)

        # 7. Load all lowered MTLB metallibs once and build flat dispatch table.
        ctx = _DispatchContext(
            solved=solved,
            device=self.device,
            edge_bindings=edge_bindings,
            scratch_bindings=scratch_bindings,
            owned_extra_bufs=self._owned_bufs,
            cleanup_fns=self._cleanup_fns,
        )
        dispatches: list[_MetalKernelDispatch] = []
        transfer_edges: list[TileTransferEdge] = []
        for op, (art_op_id, art) in zip(solved.ops, self.solver_artifacts):
            if art_op_id != op.op_id:
                raise RuntimeError(
                    f"Artifact order mismatch: op {op.op_id!r} vs artifact {art_op_id!r}"
                )
            if op.op_kind in _TRANSFER_OP_KINDS:
                xfer_dispatches, xfer_edge = self._compile_transfer_op(op, ctx)
                transfer_edges.append(xfer_edge)
                dispatches.extend(xfer_dispatches)
                continue
            builder = _ISA_DISPATCH_BUILDERS.get(art.isa)
            if builder is None:
                raise RuntimeError(
                    f"Op {op.op_id!r} lowered to non-Apple ISA {art.isa.value!r}"
                )
            if art.isa in (LoweringISA.APPLE_ANE, LoweringISA.APPLE_SME2):
                pso_map: dict[str, MetalPipeline] = {}
            else:
                if art.metallib_bytes is None:
                    raise RuntimeError(
                        f"Op {op.op_id!r} ({art.isa.value}) has no compiled metallib_bytes"
                    )
                pso_map = self.device.compile_metallib_pipelines(
                    art.metallib_bytes,
                    art.kernel_names,
                    target_arch=self.node_arch.sku_id,
                    toolchain_hash=art.isa.value,
                )
                self._pipelines.extend(pso_map.values())
            prog = _resolve_op_tile_program(op, solved)
            op_dispatches = builder(op, art, prog, pso_map, ctx)
            ind_spec: IndirectGridSpec | None = extract_indirect_grid_spec(op.attrs, prog)
            if ind_spec is not None and op_dispatches:
                ind_binding = ctx.edge_bindings.get(
                    ind_spec.indirect_edge
                ) or ctx.scratch_bindings.get(ind_spec.indirect_edge)
                if ind_binding is not None:
                    ind_off = int(ind_binding.offset) + int(ind_spec.offset_bytes)
                    if (
                        ind_off < 0
                        or (ind_off % 4) != 0
                        or ind_off + _MTL_INDIRECT_DISPATCH_ARGS_BYTES > ind_binding.buf.nbytes
                    ):
                        raise ValueError(
                            f"Op {op.op_id!r} indirect dispatch range "
                            f"[{ind_off}, {ind_off + _MTL_INDIRECT_DISPATCH_ARGS_BYTES}) "
                            f"invalid for edge {ind_spec.indirect_edge!r} (nbytes={ind_binding.buf.nbytes})"
                        )
                    op_dispatches[0] = replace(
                        op_dispatches[0],
                        indirect_buffer=ind_binding.buf,
                        indirect_offset_bytes=ind_off,
                    )
                else:
                    op_attr_keys = {str(k) for k, _ in op.attrs}
                    meta_keys = {str(k) for k, _ in prog.metadata}
                    explicit_keys = {
                        "indirect_grid_spec",
                        "indirect_grid_edge",
                        "indirect_edge",
                    }
                    if op_attr_keys & explicit_keys or meta_keys & explicit_keys:
                        raise KeyError(
                            f"Unbound indirect grid edge {ind_spec.indirect_edge!r} "
                            f"for op {op.op_id!r}"
                        )
            dispatches.extend(op_dispatches)
        self._dispatches = tuple(dispatches)
        self.transfer_edges = tuple(transfer_edges)

    def _compile_transfer_op(
        self,
        op: SolvedTileOp,
        ctx: _DispatchContext,
    ) -> tuple[list[_MetalKernelDispatch], TileTransferEdge]:
        if not op.in_edges or not op.out_edges:
            raise ValueError(
                f"Transfer op {op.op_id!r} requires at least one input and one output edge"
            )
        in_b = ctx.edge_binding(op.in_edges[0])
        out_b = ctx.edge_binding(op.out_edges[0])
        collective_kind, monoid_kind, wire_codec, edge = _extract_transfer_spec(
            op, ctx.solved, rank=self.rank, world_size=self.world_size
        )

        if self.world_size == 1:
            if in_b.buf is out_b.buf and in_b.offset == out_b.offset:
                return ([], edge)
            copy_bytes = min(int(in_b.nbytes), int(out_b.nbytes))
            return (
                [
                    _MetalKernelDispatch(
                        op_id=op.op_id,
                        isa=op.lowering_isa,
                        pipeline=None,
                        grid=(1, 1, 1),
                        threadgroup=(1, 1, 1),
                        buffer_bindings=(
                            (0, in_b.buf, in_b.offset),
                            (1, out_b.buf, out_b.offset),
                        ),
                        blit_step=_MetalBlitStep(
                            src_buf=in_b.buf,
                            src_offset=in_b.offset,
                            dst_buf=out_b.buf,
                            dst_offset=out_b.offset,
                            size=copy_bytes,
                        ),
                        label=f"transfer_{collective_kind}_blit",
                    )
                ],
                edge,
            )

        from .abi_schema import resolve_tile_monoid_op, resolve_tile_wire_codec
        from .bridge import MeshTransportClient
        from .metal_ep_rdma import MetalEpRdmaPlanError, MetalTileTransferRuntime

        client = MeshTransportClient()
        if not client.is_mesh0_up():
            raise RuntimeError(
                f"Multi-rank transfer op {op.op_id!r} ({collective_kind}, "
                f"monoid={monoid_kind}, wire_codec={wire_codec.name}, "
                f"rank={self.rank}/{self.world_size}, edge={edge.edge_id!r}) "
                "requires initialized /mesh0 multi-rank transport (mesh-stat reports /mesh0 down)."
            )
        try:
            fb = client.flat_page_bridge()
        except (OSError, FileNotFoundError) as exc:
            raise RuntimeError(
                f"Failed to attach /mesh0 FlatBridge for transfer op {op.op_id!r} "
                f"(rank={self.rank}/{self.world_size}): {exc}"
            ) from exc

        reached = fb.reached()
        live_nodes = len({fb.node, *(nid for nid, _ in reached)})
        if live_nodes < self.world_size:
            fb.close()
            raise RuntimeError(
                f"Multi-rank transfer op {op.op_id!r} requires world_size={self.world_size}, "
                f"but /mesh0 reports only {live_nodes} reachable node(s)."
            )
        self._cleanup_fns.append(fb.close)

        try:
            xfer_rt = MetalTileTransferRuntime(max_vcs=4, ring_slots=2)
        except (OSError, FileNotFoundError, MetalEpRdmaPlanError) as exc:
            raise RuntimeError(
                f"Failed to initialize MetalTileTransferRuntime for transfer op {op.op_id!r} "
                f"(rank={self.rank}/{self.world_size}): {exc}"
            ) from exc
        self._cleanup_fns.append(xfer_rt.destroy)

        wire_codec_id = int(resolve_tile_wire_codec(wire_codec.name, allow_raw_u8=False))
        monoid_op_id = int(resolve_tile_monoid_op(monoid_kind))
        in_shape = (edge.num_rows, edge.row_elems)
        in_dt = _edge_torch_dtype(op.in_state)
        out_dt = _edge_torch_dtype(op.out_state)
        skip_fwht = bool(edge.skip_encode_fwht and edge.skip_decode_fwht)

        def _run_multi_rank_transfer() -> None:
            src_t = in_b.buf.as_tensor(in_shape, in_dt, in_b.offset)
            dst_t = out_b.buf.as_tensor(in_shape, out_dt, out_b.offset)
            xfer_rt.publish_and_fold(
                src_t,
                dst_t,
                local_src=src_t,
                wire_codec=wire_codec_id,
                monoid_op=monoid_op_id,
                skip_fwht=skip_fwht,
            )

        return (
            [
                _MetalKernelDispatch(
                    op_id=op.op_id,
                    isa=op.lowering_isa,
                    pipeline=None,
                    grid=(1, 1, 1),
                    threadgroup=(1, 1, 1),
                    buffer_bindings=(
                        (0, in_b.buf, in_b.offset),
                        (1, out_b.buf, out_b.offset),
                    ),
                    host_fn=_run_multi_rank_transfer,
                    label=f"transfer_{collective_kind}_mesh0",
                )
            ],
            edge,
        )

    @property
    def dispatch_count(self) -> int:
        return len(self._dispatches)

    @property
    def kernel_names(self) -> tuple[str, ...]:
        return tuple(
            d.pipeline.kernel_name if d.pipeline is not None else (d.label or d.op_id)
            for d in self._dispatches
        )

    def persistent_state_view(
        self,
        port_id: str,
        shape: Sequence[int] | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return a zero-copy unified-memory tensor view into persistent port ``port_id``."""
        if port_id not in self._persistent_port_bindings:
            raise KeyError(f"Unknown persistent state port {port_id!r}")
        binding = self._persistent_port_bindings[port_id]
        eff_shape: tuple[int, ...] | None = (
            tuple(int(d) for d in shape) if shape is not None else None
        )
        eff_dtype = dtype
        if eff_shape is None or eff_dtype is None:
            mp = next(
                (
                    p
                    for p in self.solved_tile_graph.persistent_state_ports
                    if p.port_id == port_id
                ),
                None,
            )
            se: SolvedTileEdge | None = None
            if mp is not None:
                se = self.solved_tile_graph.edges.get(
                    mp.in_edge
                ) or self.solved_tile_graph.edges.get(mp.out_edge)
            if eff_shape is None:
                eff_shape = (
                    tuple(int(d) for d in se.shape)
                    if (se is not None and se.shape)
                    else (binding.nbytes,)
                )
            if eff_dtype is None:
                eff_dtype = (
                    _edge_torch_dtype(se.state) if se is not None else torch.bfloat16
                )
        return binding.buf.as_tensor(eff_shape, eff_dtype, binding.offset)

    def run(self, *inputs: torch.Tensor) -> Any:
        """Execute ALL graph ops and persistent writebacks in ONE ``MTLCommandBuffer``."""
        if len(inputs) != len(self._input_bindings):
            raise ValueError(
                f"CompiledMetalSolvedGraph expected {len(self._input_bindings)} user inputs "
                f"({self.user_input_names}), got {len(inputs)}"
            )
        for t, (_nm, binding) in zip(inputs, self._input_bindings):
            binding.buf.copy_from_tensor(t, binding.offset)

        enc = self.device.new_command_encoder()
        has_gpu_work = False
        for d in self._dispatches:
            if d.blit_step is not None:
                bs = d.blit_step
                if bs.size > 0 and (
                    bs.src_buf is not bs.dst_buf or bs.src_offset != bs.dst_offset
                ):
                    enc.blit_copy(
                        bs.src_buf, bs.src_offset, bs.dst_buf, bs.dst_offset, bs.size
                    )
                    has_gpu_work = True
                continue
            if d.host_fn is not None:
                if has_gpu_work:
                    enc.commit_and_wait()
                    enc = self.device.new_command_encoder()
                    has_gpu_work = False
                d.host_fn()
                continue
            if d.pipeline is None:
                raise RuntimeError(
                    f"Dispatch {d.op_id!r} ({d.isa.value}) has neither pipeline nor host_fn"
                )
            if d.indirect_buffer is not None:
                enc.dispatch_indirect(
                    d.pipeline,
                    d.buffer_bindings,
                    d.indirect_buffer,
                    d.indirect_offset_bytes,
                    d.threadgroup,
                    const_bindings=d.const_bindings,
                )
            else:
                enc.set_pipeline(d.pipeline)
                for idx, buf, off in d.buffer_bindings:
                    enc.set_buffer(buf, off, idx)
                for idx, raw in d.const_bindings:
                    enc.set_bytes(raw, idx)
                enc.dispatch(d.grid, d.threadgroup)
            has_gpu_work = True
        for wb in self._writebacks:
            enc.blit_copy(
                wb.src_buf, wb.src_offset, wb.dst_buf, wb.dst_offset, wb.size
            )
            has_gpu_work = True
        enc.commit_and_wait()

        outs = [
            spec.binding.buf.as_tensor(spec.shape, spec.dtype, spec.binding.offset)
            for spec in self._output_specs
        ]
        if not outs:
            return None
        return outs[0] if len(outs) == 1 else tuple(outs)

    def __call__(self, *inputs: torch.Tensor) -> Any:
        return self.run(*inputs)

    def run_steps(
        self,
        step_inputs: Sequence[torch.Tensor | Sequence[torch.Tensor]],
    ) -> Any:
        """Execute N recurrent steps (ONE ``MTLCommandBuffer`` per step, zero per-step allocs)."""
        if not step_inputs:
            return None
        out: Any = None
        for step in step_inputs:
            args = (step,) if isinstance(step, torch.Tensor) else tuple(step)
            out = self.run(*args)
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
        self._dispatches = ()
        self._writebacks = ()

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
]
