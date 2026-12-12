from __future__ import annotations

from array import array
import ctypes as ct
from functools import cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from threading import local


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
    fn = ct.CDLL(str(lib)).mesh_pareto
    fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_double,
                   ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = None
    return fn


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
    size = n * (ct.sizeof(ct.c_size_t) + dims * ct.sizeof(ct.c_double) + 1)
    if getattr(_workspace, "capacity", 0) < size:
        _workspace.storage = ct.create_string_buffer(size)
        _workspace.capacity = size
    order = ct.addressof(_workspace.storage)
    lower = order + n * ct.sizeof(ct.c_size_t)
    keep = lower + len(values) * ct.sizeof(ct.c_double)
    _kernel()(values.buffer_info()[0], n, dims, eps, order, lower, keep)
    return [i for i, flag in enumerate((ct.c_ubyte * n).from_address(keep)) if flag]
