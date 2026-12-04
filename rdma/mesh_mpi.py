"""Host buffers (buffer-protocol, DLPack, or CPU torch.Tensor) on libnccl-mesh, spelled as mpi4py spells a
communicator's buffer methods, so an mpi4py program ports by its import:

    from mesh_mpi import Comm, SUM, MAX
    comm = Comm()
    comm.Allreduce(local, total, op=SUM)

Comm() is the world: this process is rank RANK of WORLD_SIZE (the variables torchrun and the launchers set), its
communicator made by NCCL's bootstrap at NCCL_COMM_ID, else MASTER_ADDR:MASTER_PORT (ncclCommInitRank).  Every call is
libnccl-mesh's: contiguous arrays at host pointers, a NULL stream, the call complete when it returns.  Methods:
Get_rank, Get_size, Allreduce, Reduce, Bcast, Allgather, Allgatherv, Reduce_scatter_block, Reduce_scatter, Alltoall,
Gather, Scatter, Barrier, allreduce (a Python number), Free; IN_PLACE as a send buffer, None for a buffer a rank does
not use (Reduce's receive and Gather's off the root, Scatter's send off it); a buffer of a dtype the library has no
type of moves as its bytes, and a reduction takes the library's types alone.  Allgatherv and Reduce_scatter take a
count a rank, as mpi4py spells them (a receive buffer [array, counts], recvcounts), every rank passing the same counts:
equal counts are ncclAllGather and ncclReduceScatter, other counts one NCCL group of a broadcast or a reduce a rank, in
rank order.  COMM_WORLD is Comm(), made at first use.  Subcommunicators: Split(color, key) (ncclCommSplit; UNDEFINED
for none), Shrink(exclude) (ncclCommShrink), Grow(size) and Comm.joining (ncclCommGrow), Revoke() (ncclCommRevoke), and
a Cartesian process grid, Create_cart(dims) with Get_coords, Get_cart_rank, Shift and Sub(remain_dims), each sub-grid a
Split of it (a 2-D mesh's rows and columns), whose members the cables need not join.  Not here: nonblocking calls,
Alltoallv, Gatherv and Scatterv, object (pickled) collectives, or paired Send/Recv.  Memory: empty(shape, dtype) is a
typed memoryview (or torch.Tensor for a torch.dtype) of the library's allocation (ncclMemAlloc, the role mpi4py's
MPI.Alloc_mem plays); any C-contiguous buffer-protocol object (memoryview, bytearray, array.array, ctypes array), DLPack
host tensor, or CPU torch.Tensor is a buffer."""
import ctypes
import math
import os
import struct

import mesh

ffi, lib, check = mesh.ffi, mesh.lib, mesh.check
SUM, PROD, MAX, MIN, AVG = lib.ncclSum, lib.ncclProd, lib.ncclMax, lib.ncclMin, lib.ncclAvg
IN_PLACE, UNDEFINED = object(), -32766
TYPES = {
    'int8': lib.ncclInt8, 'uint8': lib.ncclUint8,
    'int32': lib.ncclInt32, 'uint32': lib.ncclUint32,
    'int64': lib.ncclInt64, 'uint64': lib.ncclUint64,
    'float16': lib.ncclFloat16, 'float32': lib.ncclFloat32, 'float64': lib.ncclFloat64,
    'bfloat16': lib.ncclBfloat16, 'float8_e4m3': lib.ncclFloat8e4m3, 'float8_e5m2': lib.ncclFloat8e5m2,
}

_CANONICAL = {
    'int8': (1, 'b'), 'uint8': (1, 'B'),
    'int16': (2, 'h'), 'uint16': (2, 'H'),
    'int32': (4, 'i'), 'uint32': (4, 'I'),
    'int64': (8, 'q'), 'uint64': (8, 'Q'),
    'float16': (2, 'e'), 'float32': (4, 'f'), 'float64': (8, 'd'),
    'bfloat16': (2, None), 'float8_e4m3': (1, None), 'float8_e5m2': (1, None),
    'bool': (1, '?'),
}
_LONG_BITS = struct.calcsize('l') * 8
_FORMAT_TO_NAME = {
    'b': 'int8', 'B': 'uint8',
    'h': 'int16', 'H': 'uint16',
    'i': 'int32', 'I': 'uint32',
    'l': f'int{_LONG_BITS}', 'L': f'uint{_LONG_BITS}',
    'q': 'int64', 'Q': 'uint64',
    'e': 'float16', 'f': 'float32', 'd': 'float64',
    '?': 'bool',
}
_NAME_ALIASES = {
    'half': 'float16', 'fp16': 'float16',
    'float': 'float32', 'fp32': 'float32',
    'double': 'float64', 'fp64': 'float64',
    'bf16': 'bfloat16', 'float8_e4m3fn': 'float8_e4m3',
    'int': 'int64', 'long': 'int64', 'short': 'int16',
    'byte': 'uint8', 'char': 'int8',
    'i1': 'int8', 'u1': 'uint8', 'i2': 'int16', 'u2': 'uint16',
    'i4': 'int32', 'u4': 'uint32', 'i8': 'int64', 'u8': 'uint64',
    'f2': 'float16', 'f4': 'float32', 'f8': 'float64',
}
_CTYPES_TO_NAME = {
    ctypes.c_int8: 'int8', ctypes.c_uint8: 'uint8',
    ctypes.c_int16: 'int16', ctypes.c_uint16: 'uint16',
    ctypes.c_int32: 'int32', ctypes.c_uint32: 'uint32',
    ctypes.c_int64: 'int64', ctypes.c_uint64: 'uint64',
    ctypes.c_byte: 'int8', ctypes.c_ubyte: 'uint8',
    ctypes.c_short: 'int16', ctypes.c_ushort: 'uint16',
    ctypes.c_int: 'int32', ctypes.c_uint: 'uint32',
    ctypes.c_long: f'int{ctypes.sizeof(ctypes.c_long) * 8}',
    ctypes.c_ulong: f'uint{ctypes.sizeof(ctypes.c_ulong) * 8}',
    ctypes.c_longlong: 'int64', ctypes.c_ulonglong: 'uint64',
    ctypes.c_float: 'float32', ctypes.c_double: 'float64',
    ctypes.c_bool: 'bool',
}
_DLPACK_TO_NAME = {
    (0, 8, 1): 'int8', (0, 16, 1): 'int16', (0, 32, 1): 'int32', (0, 64, 1): 'int64',
    (1, 8, 1): 'uint8', (1, 16, 1): 'uint16', (1, 32, 1): 'uint32', (1, 64, 1): 'uint64',
    (2, 16, 1): 'float16', (2, 32, 1): 'float32', (2, 64, 1): 'float64',
    (4, 16, 1): 'bfloat16', (6, 8, 1): 'bool',
    (8, 8, 1): 'float8_e4m3', (10, 8, 1): 'float8_e5m2',
}


class _DLDevice(ctypes.Structure):
    _fields_ = [('device_type', ctypes.c_int), ('device_id', ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [('code', ctypes.c_uint8), ('bits', ctypes.c_uint8), ('lanes', ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [('data', ctypes.c_void_p), ('device', _DLDevice), ('ndim', ctypes.c_int32),
                ('dtype', _DLDataType), ('shape', ctypes.POINTER(ctypes.c_int64)),
                ('strides', ctypes.POINTER(ctypes.c_int64)), ('byte_offset', ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [('dl_tensor', _DLTensor), ('manager_ctx', ctypes.c_void_p), ('deleter', ctypes.c_void_p)]


_pycapsule_get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_pycapsule_get_pointer.restype = ctypes.c_void_p
_pycapsule_get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def _is_torch_dtype(dtype):
    return getattr(type(dtype), '__module__', '').startswith('torch')


def _dtype_info(dtype):
    """Canonical (name, itemsize, struct_format_or_None) for a dtype name, struct format, ctypes type, torch.dtype, or DLPack tuple."""
    if dtype is float:
        return 'float64', 8, 'd'
    if dtype is int:
        return 'int64', 8, 'q'
    if dtype is bool:
        return 'bool', 1, '?'
    if dtype in _CTYPES_TO_NAME:
        name = _CTYPES_TO_NAME[dtype]
        return (name, *_CANONICAL[name])
    if _is_torch_dtype(dtype):
        raw = str(dtype).removeprefix('torch.')
        name = _NAME_ALIASES.get(raw, raw)
        if name in _CANONICAL:
            return (name, *_CANONICAL[name])
        return raw, int(dtype.itemsize), None
    if isinstance(dtype, tuple) and len(dtype) == 3:
        name = _DLPACK_TO_NAME.get(dtype)
        if name:
            return (name, *_CANONICAL[name])
        return f'dlpack:{dtype}', (int(dtype[1]) * int(dtype[2]) + 7) // 8, None
    if isinstance(dtype, str):
        if dtype in _CANONICAL:
            return (dtype, *_CANONICAL[dtype])
        if dtype in _NAME_ALIASES:
            name = _NAME_ALIASES[dtype]
            return (name, *_CANONICAL[name])
        stripped = dtype.lstrip('@=<>!|')
        if stripped in _FORMAT_TO_NAME:
            name = _FORMAT_TO_NAME[stripped]
            return (name, *_CANONICAL[name])
        if stripped in _NAME_ALIASES:
            name = _NAME_ALIASES[stripped]
            return (name, *_CANONICAL[name])
        return dtype, struct.calcsize(dtype), dtype
    raise TypeError(f'unsupported dtype: {dtype!r}')


def _reduce_type(dtype):
    name, _, _ = _dtype_info(dtype)
    if name not in TYPES:
        raise KeyError(dtype)
    return TYPES[name]


def _dlpack_describe(obj):
    cap = obj.__dlpack__()
    raw = _pycapsule_get_pointer(cap, b'dltensor')
    dl = _DLManagedTensor.from_address(raw).dl_tensor
    if dl.device.device_type not in (1, 3):
        raise ValueError(f'a buffer must reside in host memory (DLPack device_type={dl.device.device_type})')
    shape = tuple(int(dl.shape[i]) for i in range(dl.ndim))
    size = math.prod(shape) if shape else 1
    if bool(dl.strides) and size > 1:
        expected = 1
        for dim, stride in zip(reversed(shape), reversed([int(dl.strides[i]) for i in range(dl.ndim)])):
            if dim > 1 and stride != expected:
                raise ValueError('a buffer must be C-contiguous')
            expected *= dim
    name, itemsize, _ = _dtype_info((int(dl.dtype.code), int(dl.dtype.bits), int(dl.dtype.lanes)))
    addr = (dl.data or 0) + int(dl.byte_offset)
    return ffi.cast('void *', addr) if addr else ffi.NULL, size, itemsize, name, shape, cap


def _describe(array):
    """(void* ptr, element_count, itemsize, canonical_dtype, shape, owner) for any C-contiguous host buffer."""
    if hasattr(array, 'data_ptr') and hasattr(array, 'numel') and hasattr(array, 'is_contiguous'):
        if getattr(getattr(array, 'device', None), 'type', 'cpu') != 'cpu' or not array.is_contiguous():
            raise ValueError('a tensor buffer must be a C-contiguous CPU tensor')
        name, _, _ = _dtype_info(array.dtype)
        return ffi.cast('void *', array.data_ptr()), int(array.numel()), int(array.element_size()), name, tuple(array.shape), array
    try:
        mv = array if isinstance(array, memoryview) else memoryview(array)
    except TypeError:
        mv = None
    if mv is not None:
        if not mv.c_contiguous:
            raise ValueError('a buffer must be C-contiguous')
        name, itemsize, _ = _dtype_info(mv.format)
        size = mv.nbytes // itemsize if itemsize else 0
        ptr = ffi.from_buffer('void *', mv.cast('B')) if mv.nbytes else ffi.NULL
        return ptr, size, itemsize, name, mv.shape, mv
    if hasattr(array, '__dlpack__'):
        return _dlpack_describe(array)
    raise ValueError('a buffer is a C-contiguous buffer-protocol object, DLPack host tensor, or CPU torch.Tensor')


def empty(shape, dtype='float64'):
    """An uninitialized C-contiguous buffer of `shape` and `dtype` in the library's allocation (mesh.lease), freed when
    it and every view of it are gone. Returns a torch.Tensor when `dtype` is a torch.dtype, else a typed memoryview."""
    dims = tuple(int(s) for s in shape) if isinstance(shape, (tuple, list)) else (int(shape),)
    count = math.prod(dims)
    if _is_torch_dtype(dtype):
        import torch
        if count == 0:
            return torch.empty(dims, dtype=dtype)
        return torch.frombuffer(mesh.lease(count * dtype.itemsize), dtype=dtype, count=count).view(dims)
    _, itemsize, fmt = _dtype_info(dtype)
    mv = memoryview(mesh.lease(count * itemsize))[:count * itemsize]
    if fmt is None:
        return mv.cast('B', (*dims, itemsize)) if count else mv
    return mv.cast(fmt, dims) if count else mv.cast(fmt)


def contiguous(array):
    """`array` where it is C-contiguous, else its copy (empty)."""
    if hasattr(array, 'is_contiguous') and hasattr(array, 'contiguous'):
        return array if array.is_contiguous() else array.contiguous()
    try:
        mv = array if isinstance(array, memoryview) else memoryview(array)
    except TypeError:
        mv = None
    if mv is not None:
        if mv.c_contiguous:
            return array
        made = empty(mv.shape, mv.format)
        made.cast('B')[:] = mv.tobytes()
        return made
    if hasattr(array, '__dlpack__'):
        _dlpack_describe(array)
        return array
    raise ValueError('a buffer is a C-contiguous buffer-protocol object, DLPack host tensor, or CPU torch.Tensor')


def at(array):
    """A buffer's address: a C-contiguous host buffer's own."""
    if array is None:
        return ffi.NULL
    return _describe(array)[0]


def offset(array, elements):
    """The address `elements` of `array`'s elements past its first."""
    ptr, _, itemsize, _, _, _ = _describe(array)
    return ffi.cast('char *', ptr) + elements * itemsize


def kind(dtype):
    """The library's type a call that moves `dtype` takes and the count of it in one element: (its type, 1), or, a dtype
    the library has no type of, (ncclUint8, its itemsize), moved as its bytes.  A reduction takes TYPES alone."""
    name, itemsize, _ = _dtype_info(dtype)
    return (TYPES[name], 1) if name in TYPES else (lib.ncclUint8, itemsize)


def segments(spec, size):
    """A v-collective's receive buffer as mpi4py gives it, [array, counts] or [array, (counts, displacements)]: the
    array and a count a rank, summing to its size, the displacements (where given) the counts' running sums."""
    if not isinstance(spec, (list, tuple)) or len(spec) != 2:
        raise ValueError('a v-collective\'s buffer is [array, counts]')
    array, layout = spec
    counts, displacements = (layout if isinstance(layout, tuple) and len(layout) == 2 and not isinstance(layout[0], (int, float, bool)) else (layout, None))
    counts = [int(c) for c in counts]
    packed = [sum(counts[:r]) for r in range(len(counts))]
    array_size = _describe(array)[1]
    if len(counts) != size or sum(counts) != array_size or (displacements is not None and [int(d) for d in displacements] != packed):
        raise ValueError(f'counts {counts}: one a rank of {size}, summing to the array\'s {array_size}, packed in rank order')
    return array, counts


def grouped(calls):
    """`calls` (each a function of no arguments returning an ncclResult_t) as one NCCL group, run in order."""
    result = lib.ncclGroupStart()
    for call in calls:
        if result:
            break
        result = call()
    ended = lib.ncclGroupEnd()
    check(result or ended)


class Comm:
    """The world (the module's docstring)."""

    def __init__(self):
        rank, size = int(os.environ.get('RANK', '0')), int(os.environ.get('WORLD_SIZE', '1'))
        address = os.environ.get('NCCL_COMM_ID') or f"{os.environ.get('MASTER_ADDR', '127.0.0.1')}:{os.environ.get('MASTER_PORT', '29500')}"
        unique, made = ffi.new('ncclUniqueId *'), ffi.new('ncclComm_t *')
        ffi.memmove(unique.internal, address.encode(), len(address.encode()))
        check(lib.ncclCommInitRank(made, size, unique[0], rank))
        self.rank, self.size, self.comm = rank, size, made[0]

    @classmethod
    def _of(cls, handle):
        made = cls.__new__(cls)
        count, rank = ffi.new('int *'), ffi.new('int *')
        check(lib.ncclCommCount(handle, count))
        check(lib.ncclCommUserRank(handle, rank))
        made.rank, made.size, made.comm = rank[0], count[0], handle
        return made

    def Split(self, color=0, key=0):
        """The ranks of `color`, ordered by `key` then rank; None for UNDEFINED (ncclCommSplit)."""
        made = ffi.new('ncclComm_t *')
        check(lib.ncclCommSplit(self.comm, -1 if color == UNDEFINED else color, key, made, ffi.NULL))
        return Comm._of(made[0]) if made[0] != ffi.NULL else None

    def Shrink(self, exclude, abort=False):
        """This communicator without the ranks `exclude`, each kept rank's order kept (ncclCommShrink; `abort` revokes
        this one first, NCCL_SHRINK_ABORT); None on a rank among those excluded."""
        made, ranks = ffi.new('ncclComm_t *'), ffi.new('int[]', list(exclude) or [0])
        check(lib.ncclCommShrink(self.comm, ranks, len(exclude), made, ffi.NULL, 1 if abort else 0))
        return Comm._of(made[0]) if made[0] != ffi.NULL else None

    def Grow(self, size):
        """This communicator's ranks and `size` - its size more, which join with Comm.joining at the id its root
        gives (ncclCommGetUniqueId), returned on the root to hand to them (ncclCommGrow)."""
        made, unique = ffi.new('ncclComm_t *'), ffi.new('ncclUniqueId *')
        if self.rank == 0:
            check(lib.ncclCommGetUniqueId(self.comm, unique))
        check(lib.ncclCommGrow(self.comm, size, unique, -1, made, ffi.NULL))
        return Comm._of(made[0]), unique[0] if self.rank == 0 else None

    @classmethod
    def joining(cls, size, unique, rank):
        """A process joining a grown communicator of `size` ranks as `rank`, at the root's id `unique` (ncclCommGrow)."""
        made = ffi.new('ncclComm_t *')
        check(lib.ncclCommGrow(ffi.NULL, size, ffi.new('ncclUniqueId *', unique), rank, made, ffi.NULL))
        return cls._of(made[0])

    def Revoke(self):
        """This communicator's calls under way end with an error and none is made after it (ncclCommRevoke)."""
        check(lib.ncclCommRevoke(self.comm, 0))

    def Create_cart(self, dims, periods=None, reorder=False):
        """This communicator's ranks as a process grid of shape `dims` (row-major: the last dimension varies
        fastest); `periods` (default every dimension) where Shift wraps.  A grid of fewer ranks than the communicator
        holds its first ones (a Split of them), the others None, as MPI_Cart_create gives them MPI_COMM_NULL; one of
        more has no rank for a coordinate."""
        cells = math.prod(dims)
        if cells > self.size:
            raise ValueError(f'a grid {list(dims)} of {cells} ranks over {self.size}')
        base = self if cells == self.size else self.Split(0 if self.rank < cells else UNDEFINED, self.rank)
        return Cartcomm(base, list(dims), list(periods) if periods is not None else [True] * len(dims)) if base is not None else None

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def Allreduce(self, sendbuf, recvbuf, op=SUM):
        send = recvbuf if sendbuf is IN_PLACE else sendbuf
        sptr, _, _, _, _, _sk = _describe(send)
        rptr, rsize, _, rdtype, _, _rk = _describe(recvbuf)
        check(lib.ncclAllReduce(sptr, rptr, rsize, _reduce_type(rdtype), op, self.comm, ffi.NULL))

    def Reduce(self, sendbuf, recvbuf, op=SUM, root=0):
        """sendbuf reduced into the root's recvbuf; a rank but the root may pass None (its send buffer is then the
        call's receive, which NCCL leaves unread off the root)."""
        send = recvbuf if sendbuf is IN_PLACE else sendbuf
        target = recvbuf if recvbuf is not None else send
        sptr, ssize, _, sdtype, _, _sk = _describe(send)
        tptr, _, _, _, _, _tk = _describe(target)
        check(lib.ncclReduce(sptr, tptr, ssize, _reduce_type(sdtype), op, root, self.comm, ffi.NULL))

    def Bcast(self, buf, root=0):
        ptr, size, _, dtype, _, _k = _describe(buf)
        t, k = kind(dtype)
        check(lib.ncclBroadcast(ptr, ptr, size * k, t, root, self.comm, ffi.NULL))

    def Allgather(self, sendbuf, recvbuf):
        _, rsize, _, _, _, _ = _describe(recvbuf)
        self.Allgatherv(sendbuf, [recvbuf, [rsize // self.size] * self.size])

    def Allgatherv(self, sendbuf, recvbuf):
        """Every rank's segment into recvbuf, given as [array, counts] (or [array, (counts, displacements)], the
        displacements the counts' running sums: segments packed in rank order), rank r's counts[r] elements; IN_PLACE
        takes this rank's segment from the array.  Equal counts are one ncclAllGather; other counts one group of a
        broadcast a rank, rank r's segment from rank r into its place."""
        array, counts = segments(recvbuf, self.size)
        before = [sum(counts[:r]) for r in range(self.size)]
        aptr, _, aitemsize, adtype, _, _ak = _describe(array)
        if sendbuf is IN_PLACE:
            sptr, ssize, _sk = ffi.cast('char *', aptr) + before[self.rank] * aitemsize, counts[self.rank], _ak
        else:
            send = contiguous(sendbuf)
            sptr, ssize, _, _, _, _sk = _describe(send)
        if ssize != counts[self.rank]:
            raise ValueError(f'a send buffer of {ssize} elements: counts[{self.rank}] is {counts[self.rank]}')
        t, k = kind(adtype)
        if len(set(counts)) == 1:
            check(lib.ncclAllGather(sptr, aptr, counts[0] * k, t, self.comm, ffi.NULL))
            return
        grouped(lambda r=r: lib.ncclBroadcast(sptr if r == self.rank else ffi.cast('char *', aptr) + before[r] * aitemsize,
                                              ffi.cast('char *', aptr) + before[r] * aitemsize,
                                              counts[r] * k, t, r, self.comm, ffi.NULL)
                for r in range(self.size) if counts[r])

    def Reduce_scatter_block(self, sendbuf, recvbuf, op=SUM):
        self.Reduce_scatter(sendbuf, recvbuf, None, op)

    def Reduce_scatter(self, sendbuf, recvbuf, recvcounts=None, op=SUM):
        """sendbuf's segments reduced by op, rank r's recvcounts[r] elements left in its recvbuf (packed in rank order in
        sendbuf); recvcounts None: recvbuf's size each (Reduce_scatter_block).  Equal counts are one ncclReduceScatter;
        other counts one group of a reduce a rank, segment r reduced at rank r."""
        sptr, ssize, sitemsize, _, _, _sk = _describe(sendbuf)
        rptr, rsize, _, rdtype, _, _rk = _describe(recvbuf)
        counts = [int(c) for c in recvcounts] if recvcounts is not None else [rsize] * self.size
        if len(counts) != self.size or sum(counts) != ssize or rsize != counts[self.rank]:
            raise ValueError(f'recvcounts {counts}: one a rank of {self.size}, summing to the send buffer\'s {ssize}, '
                             f'this rank\'s its receive buffer\'s {rsize}')
        t = _reduce_type(rdtype)
        if len(set(counts)) == 1:
            check(lib.ncclReduceScatter(sptr, rptr, counts[0], t, op, self.comm, ffi.NULL))
            return
        before = [sum(counts[:r]) for r in range(self.size)]
        grouped(lambda r=r: lib.ncclReduce(ffi.cast('char *', sptr) + before[r] * sitemsize,
                                           rptr if r == self.rank else ffi.cast('char *', sptr) + before[r] * sitemsize,
                                           counts[r], t, op, r, self.comm, ffi.NULL)
                for r in range(self.size) if counts[r])

    def Alltoall(self, sendbuf, recvbuf):
        sptr, ssize, _, sdtype, _, _sk = _describe(sendbuf)
        rptr, rsize, _, rdtype, _, _rk = _describe(recvbuf)
        if ssize % self.size or rsize != ssize or rdtype != sdtype:
            raise ValueError('Alltoall requires equal typed send/receive extents, divisible by the communicator size')
        t, k = kind(sdtype)
        check(lib.ncclAlltoAll(sptr, rptr, ssize // self.size * k, t, self.comm, ffi.NULL))

    def Gather(self, sendbuf, recvbuf, root=0):
        if sendbuf is IN_PLACE:
            rptr, rsize, ritemsize, dtype, _, _rk = _describe(recvbuf)
            count = rsize // self.size
            sptr, _sk = ffi.cast('char *', rptr) + self.rank * count * ritemsize, _rk
        else:
            sptr, count, _, dtype, _, _sk = _describe(sendbuf)
            if self.rank == root:
                rptr, _, _, _, _, _rk = _describe(recvbuf)
            else:
                rptr, _rk = ffi.NULL, None
        t, k = kind(dtype)
        check(lib.ncclGather(sptr, rptr if self.rank == root else ffi.NULL, count * k, t, root, self.comm, ffi.NULL))

    def Scatter(self, sendbuf, recvbuf, root=0):
        if recvbuf is IN_PLACE:
            sptr, ssize, sitemsize, dtype, _, _sk = _describe(sendbuf)
            count = ssize // self.size
            tptr, _tk = ffi.cast('char *', sptr) + self.rank * count * sitemsize, _sk
        else:
            tptr, count, _, dtype, _, _tk = _describe(recvbuf)
            if self.rank == root:
                sptr, _, _, _, _, _sk = _describe(sendbuf)
            else:
                sptr, _sk = ffi.NULL, None
        t, k = kind(dtype)
        check(lib.ncclScatter(sptr if self.rank == root else ffi.NULL, tptr, count * k, t, root, self.comm, ffi.NULL))

    def _box(self, dtype):
        """The one-element buffer of `dtype` this communicator keeps for allreduce and Barrier."""
        boxes = self.__dict__.setdefault('_boxes', {})
        name, _, _ = _dtype_info(dtype)
        if name not in boxes:
            boxes[name] = empty(1, name)
        return boxes[name]

    def Barrier(self):
        """Every rank met: a one-element all-reduce, complete on every rank only once every rank has called it."""
        self.allreduce(0)

    def allreduce(self, value, op=SUM):
        if hasattr(value, 'dtype') and not isinstance(value, (int, float, bool)):
            dtype = _dtype_info(value.dtype)[0]
            value = value.item() if hasattr(value, 'item') else value
        else:
            dtype = 'float64' if isinstance(value, float) else 'int64'
        box = self._box(dtype)
        box[0] = value
        self.Allreduce(IN_PLACE, box, op)
        out = box[0]
        return out.item() if hasattr(out, 'item') else out

    def Free(self):
        check(lib.ncclCommDestroy(self.comm))


class Cartcomm(Comm):
    """A process grid over a communicator's ranks (Comm.Create_cart)."""

    def __init__(self, base, dims, periods):
        self.rank, self.size, self.comm = base.rank, base.size, base.comm
        self.dims, self.periods = dims, periods

    def Get_coords(self, rank):
        coords = []
        for d in reversed(self.dims):
            coords.append(rank % d)
            rank //= d
        return coords[::-1]

    def Get_cart_rank(self, coords):
        rank = 0
        for c, d in zip(coords, self.dims):
            rank = rank * d + c
        return rank

    def Shift(self, direction, disp):
        """(source, dest): the ranks `disp` back and on along `direction`, None past a non-periodic edge."""
        coords, d = self.Get_coords(self.rank), self.dims[direction]

        def at(offset):
            c = coords[direction] + offset
            if not self.periods[direction] and not 0 <= c < d:
                return None
            moved = list(coords)
            moved[direction] = c % d
            return self.Get_cart_rank(moved)
        return at(-disp), at(disp)

    def Sub(self, remain_dims):
        """The sub-grid through this rank that keeps the dimensions where `remain_dims` is true (a row of a 2-D
        grid: [False, True]); a Split of this grid by the coordinates it drops."""
        coords = self.Get_coords(self.rank)
        color = self.Get_cart_rank([0 if keep else c for keep, c in zip(remain_dims, coords)])
        sub = self.Split(color, self.rank)
        return Cartcomm(sub, [d for keep, d in zip(remain_dims, self.dims) if keep],
                        [p for keep, p in zip(remain_dims, self.periods) if keep])


_world = None


def __getattr__(name):
    global _world
    if name == 'COMM_WORLD':
        _world = _world or Comm()
        return _world
    raise AttributeError(name)
