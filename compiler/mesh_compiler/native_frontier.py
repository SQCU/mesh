from __future__ import annotations

from array import array
import ctypes as ct
from contextlib import contextmanager
import struct
from functools import cache, lru_cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from threading import local

from .page_table_ir import BufferLifetime, ProgramPageTableEntry, pack_cooperative_page_table


@cache
def _kernel():
    src = Path(__file__).with_name("csrc") / "pareto.cpp"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    root = Path.home() / ".cache" / "mesh" / platform.system() / platform.machine()
    root.mkdir(parents=True, exist_ok=True)
    lib = root / f"pareto-{digest}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / lib.name
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared",
                            "-fPIC", str(src), "-o", str(out)], check=True)
            out.replace(lib)
    lib = ct.CDLL(str(lib))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.mesh_index.argtypes = [ptr, size, size, ptr, ptr]
    lib.mesh_index.restype = size
    lib.mesh_query.argtypes = [ptr, size, size, ct.c_double, ptr, ptr, size, size, ptr, size]
    lib.mesh_query.restype = None
    lib.mesh_select.argtypes = [ptr, size, ptr]
    lib.mesh_select.restype = size
    return lib


@lru_cache(maxsize=128)
def _layout(capacity, dims, ranks):
    cost_bytes = capacity * dims * ct.sizeof(ct.c_double)
    indices = capacity * ct.sizeof(ct.c_size_t)
    span = (capacity + 8 * ranks - 1) // (8 * ranks)
    entry = ProgramPageTableEntry("pareto", 0, (
        BufferLifetime("cost", cost_bytes, 0, 4),
        BufferLifetime("order", indices, 1, 4),
        BufferLifetime("lower", cost_bytes, 1, 4),
        BufferLifetime("part", span, 2, 3),
        BufferLifetime("mask", span * ranks, 3, 4),
        BufferLifetime("result", indices, 4, 4),
    ))
    return pack_cooperative_page_table((entry,))


class FrontierProgram:
    """Build a witness index once, query contiguous rows, concatenate packed masks."""

    def __init__(self, capacity, dims, ranks=1, device=None):
        if min(capacity, dims, ranks) < 1:
            raise ValueError("Expected positive capacity, dimension and rank count")
        self.capacity, self.dims, self.ranks = capacity, dims, ranks
        self.plan = _layout(capacity, dims, ranks)
        self.lib = _kernel()
        size = self.plan.total_page_table_bytes
        self.storage = device.alloc_buffer(size) if device else ct.create_string_buffer(size)
        base = self.storage.ptr if device else ct.addressof(self.storage)
        self.ptr = {k: base + v for k, v in self.plan.program_buffer_offsets["pareto"].items()}
        self.n = 0
        self.device = device
        self.generation = 0

    def bind(self, values):
        n, rem = divmod(len(values), self.dims)
        if rem or not 0 < n <= self.capacity or values.typecode != "d":
            raise ValueError("Expected a complete matrix of host costs within the planned capacity")
        self.generation += 1
        self.n = n
        self.span = (n + 8 * self.ranks - 1) // (8 * self.ranks)
        p = self.ptr
        ct.memmove(p["cost"], values.buffer_info()[0], len(values) * values.itemsize)
        self.count = self.lib.mesh_index(p["cost"], n, self.dims, p["order"], p["lower"])

    @contextmanager
    def distributed(self, rank, comm_id, eps, timeout_ms=15000):
        """Bind identical cost pages across the group once, then exchange only mask spans."""
        from .metal_direct_ring import _bind_mesh0_aot_symbols

        alloc = self.device._mesh0
        ctx, lib = alloc._ctx, alloc._lib
        _bind_mesh0_aot_symbols(lib, ct.POINTER(type(ctx)))
        coord = lib.mesh_coord_open(ct.byref(ctx), rank, self.ranks, comm_id.encode(), timeout_ms)
        if not coord:
            raise RuntimeError(f"Could not join Pareto group {comm_id} on rank {rank}")

        def exchange(src, dst, size):
            rc = lib.mesh_coord_allgather(coord, src, dst, size, timeout_ms)
            if rc:
                raise RuntimeError(f"Frontier mask exchange failed on rank {rank} (rc={rc})")

        generation = self.generation

        def run():
            if not coord or self.generation != generation:
                raise RuntimeError("Costs changed during a distributed frontier generation")
            return self.replay(eps, rank, exchange)

        try:
            digest = hashlib.sha256(struct.pack("<QQd", self.n, self.dims, eps))
            digest.update((ct.c_double * (self.n * self.dims)).from_address(self.ptr["cost"]))
            signature = digest.digest()
            signatures = ct.create_string_buffer(len(signature) * self.ranks)
            exchange(signature, signatures, len(signature))
            if signatures.raw != signature * self.ranks:
                raise ValueError("Ranks bound different cost matrices or tolerances")
            yield run
        finally:
            lib.mesh_coord_close(coord)
            coord = None

    def replay(self, eps, rank=0, allgather=None):
        if not self.n or not 0 <= rank < self.ranks:
            raise ValueError("Bind costs and select a rank in the planned range")
        p = self.ptr
        first = rank * self.span * 8
        self.lib.mesh_query(p["cost"], self.count, self.dims, eps, p["order"], p["lower"],
                            first, min(first + self.span * 8, self.n), p["part"], self.span)
        if self.ranks == 1:
            return ct.string_at(p["part"], self.span)
        allgather(p["part"], p["mask"], self.span)
        return ct.string_at(p["mask"], (self.n + 7) // 8)

    def select(self, mask):
        if len(mask) != (self.n + 7) // 8:
            raise ValueError("Mask does not match the bound rows")
        buf = self.ptr["result"]
        count = self.lib.mesh_select(mask, self.n, buf)
        return (ct.c_size_t * count).from_address(buf)[:]


_workspace = local()


def survivor_indices(rows, eps):
    n = dims = 0
    values = array("d")
    for n, row in enumerate(rows, 1):
        start = len(values)
        values.extend(map(float, row))
        if n == 1:
            dims = len(values)
        if len(values) - start != dims:
            raise ValueError("Inconsistent Pareto cost dimensions")
    if not dims:
        return range(n)
    program = getattr(_workspace, "program", None)
    if program is None or program.capacity < n or program.dims != dims:
        program = _workspace.program = FrontierProgram(1 << (n - 1).bit_length(), dims)
    program.bind(values)
    return program.select(program.replay(eps))
