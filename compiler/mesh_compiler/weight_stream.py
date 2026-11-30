"""Pinned-page /mesh0 RDMA streaming weight client for Thunderbolt 5 clusters.

Client A (`source_rank`) pins a chunk of /mesh0 RDMA-registered pages (either a
persistent hot pinned region or a pipelined multi-slot ring) and streams weights
directly into destination RAM or Metal unified-memory buffers on Clients [B, C, D, ...]
over Thunderbolt 5 RDMA, avoiding local NVMe reads and checkpoint duplication.
"""

from __future__ import annotations

import ctypes as C
from pathlib import Path
from typing import Sequence

import torch


_LIB: C.CDLL | None = None


def load_libmesh_weight_stream() -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "rdma" / "libmesh-weight-stream.dylib",
        root / "rdma" / ".build" / "libmesh-weight-stream.dylib",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "libmesh-weight-stream.dylib not found; build with `make -C rdma .build/libmesh-weight-stream.dylib`"
        )
    lib = C.CDLL(str(path))
    lib.mesh_wstream_open.argtypes = [
        C.c_int, C.c_int, C.c_int, C.c_char_p,
        C.c_uint32, C.c_uint32, C.c_uint32, C.c_uint32,
    ]
    lib.mesh_wstream_open.restype = C.c_void_p
    lib.mesh_wstream_close.argtypes = [C.c_void_p]
    lib.mesh_wstream_close.restype = None
    lib.mesh_wstream_flush.argtypes = [C.c_void_p]
    lib.mesh_wstream_flush.restype = C.c_int
    lib.mesh_wstream_pin_alloc.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p)]
    lib.mesh_wstream_pin_alloc.restype = C.c_int
    lib.mesh_wstream_pin_free.argtypes = [C.c_void_p, C.c_uint32, C.c_size_t]
    lib.mesh_wstream_pin_free.restype = None
    lib.mesh_wstream_bcast.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t]
    lib.mesh_wstream_bcast.restype = C.c_int
    lib.mesh_wstream_bcast_pinned.argtypes = [C.c_void_p, C.c_uint32, C.c_size_t, C.c_void_p]
    lib.mesh_wstream_bcast_pinned.restype = C.c_int
    lib.mesh_wstream_scatter.argtypes = [
        C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t,
    ]
    lib.mesh_wstream_scatter.restype = C.c_int
    lib.mesh_wstream_stats.argtypes = [
        C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64), C.POINTER(C.c_uint64),
    ]
    lib.mesh_wstream_stats.restype = None
    lib.mesh_wstream_node_id.argtypes = [C.c_void_p]
    lib.mesh_wstream_node_id.restype = C.c_uint32
    _LIB = lib
    return lib


class PinnedMeshChunk:
    """A contiguous chunk of /mesh0 RDMA-registered pages pinned on Client A."""

    def __init__(self, ws: MeshWeightStream, nbytes: int) -> None:
        self._ws = ws
        self.nbytes = int(nbytes)
        bp = C.c_uint32(0)
        ptr = C.c_void_p(0)
        rc = ws._lib.mesh_wstream_pin_alloc(ws._h, self.nbytes, C.byref(bp), C.byref(ptr))
        if rc != 0:
            raise RuntimeError(f"mesh_wstream_pin_alloc({self.nbytes}) failed with rc={rc}")
        self.base_page = int(bp.value)
        self.ptr = int(ptr.value)
        self._closed = False

    def as_u8_tensor(self) -> torch.Tensor:
        buf = (C.c_uint8 * self.nbytes).from_address(self.ptr)
        return torch.frombuffer(buf, dtype=torch.uint8)

    def copy_from_tensor(self, src: torch.Tensor) -> None:
        raw = src.contiguous().view(torch.uint8).reshape(-1)
        assert raw.numel() <= self.nbytes
        self.as_u8_tensor()[: raw.numel()].copy_(raw)

    def close(self) -> None:
        if not self._closed:
            self._ws._lib.mesh_wstream_pin_free(self._ws._h, self.base_page, self.nbytes)
            self._closed = True

    def __enter__(self) -> PinnedMeshChunk:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class MeshWeightStream:
    """High-throughput /mesh0 RDMA weight streaming client (broadcast, pinned zero-copy, scatter)."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        source_rank: int = 0,
        session_id: str = "wstream",
        *,
        slot_pages: int = 2048,
        n_slots: int = 4,
        n_threads: int = 4,
        timeout_ms: int = 60000,
    ) -> None:
        self._lib = load_libmesh_weight_stream()
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.source_rank = int(source_rank)
        self.is_source = (self.rank == self.source_rank)
        h = self._lib.mesh_wstream_open(
            self.world_size,
            self.rank,
            self.source_rank,
            session_id.encode("utf-8"),
            int(slot_pages),
            int(n_slots),
            int(n_threads),
            int(timeout_ms),
        )
        if not h:
            raise RuntimeError(
                f"mesh_wstream_open(world={world_size}, rank={rank}, src={source_rank}, sid={session_id}) failed"
            )
        self._h = h
        self._closed = False

    @property
    def node_id(self) -> int:
        return int(self._lib.mesh_wstream_node_id(self._h))

    def pin(self, nbytes: int) -> PinnedMeshChunk:
        return PinnedMeshChunk(self, nbytes)

    def bcast_tensor(self, src: torch.Tensor | None, dst: torch.Tensor) -> None:
        dst_c = dst if dst.is_contiguous() else dst.contiguous()
        nbytes = dst_c.numel() * dst_c.element_size()
        if nbytes == 0:
            return
        src_ptr = 0
        if self.is_source:
            assert src is not None, "source_rank must provide src tensor for bcast_tensor"
            src_c = src.contiguous()
            assert src_c.numel() * src_c.element_size() == nbytes
            src_ptr = src_c.data_ptr()
        rc = self._lib.mesh_wstream_bcast(self._h, C.c_void_p(src_ptr), C.c_void_p(dst_c.data_ptr()), nbytes)
        if rc != 0:
            raise RuntimeError(f"mesh_wstream_bcast failed rc={rc}")
        if dst_c is not dst:
            dst.copy_(dst_c)

    def bcast_pinned(self, pinned: PinnedMeshChunk | None, dst: torch.Tensor) -> None:
        dst_c = dst if dst.is_contiguous() else dst.contiguous()
        nbytes = dst_c.numel() * dst_c.element_size()
        if nbytes == 0:
            return
        bp = pinned.base_page if (self.is_source and pinned is not None) else 0
        rc = self._lib.mesh_wstream_bcast_pinned(self._h, bp, nbytes, C.c_void_p(dst_c.data_ptr()))
        if rc != 0:
            raise RuntimeError(f"mesh_wstream_bcast_pinned failed rc={rc}")
        if dst_c is not dst:
            dst.copy_(dst_c)

    def scatter_tensors(self, rank_tensors: Sequence[torch.Tensor] | None, dst: torch.Tensor) -> None:
        dst_c = dst if dst.is_contiguous() else dst.contiguous()
        my_bytes = dst_c.numel() * dst_c.element_size()
        ptrs = (C.c_void_p * self.world_size)()
        sizes = (C.c_size_t * self.world_size)()
        keep: list[torch.Tensor] = []
        if self.is_source:
            assert rank_tensors is not None and len(rank_tensors) == self.world_size
            for r, t in enumerate(rank_tensors):
                tc = t.contiguous()
                keep.append(tc)
                ptrs[r] = C.c_void_p(tc.data_ptr())
                sizes[r] = tc.numel() * tc.element_size()
        rc = self._lib.mesh_wstream_scatter(
            self._h, ptrs, sizes, C.c_void_p(dst_c.data_ptr()), my_bytes
        )
        if rc != 0:
            raise RuntimeError(f"mesh_wstream_scatter failed rc={rc}")
        if dst_c is not dst:
            dst.copy_(dst_c)

    def flush(self) -> None:
        if not self._closed:
            self._lib.mesh_wstream_flush(self._h)

    def stats(self) -> dict[str, float]:
        sent = C.c_uint64(0)
        recv = C.c_uint64(0)
        ns = C.c_uint64(0)
        self._lib.mesh_wstream_stats(self._h, C.byref(sent), C.byref(recv), C.byref(ns))
        sec = max(ns.value * 1e-9, 1e-9)
        total_b = sent.value if self.is_source else recv.value
        return {
            "bytes_sent": int(sent.value),
            "bytes_recv": int(recv.value),
            "elapsed_ms": ns.value * 1e-6,
            "gb_s": (total_b / 1e9) / sec,
        }

    def close(self) -> None:
        if not self._closed:
            self._lib.mesh_wstream_close(self._h)
            self._closed = True

    def __enter__(self) -> MeshWeightStream:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
