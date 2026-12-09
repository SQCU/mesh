import ast
import math
import mmap
import os
import struct

import torch
import torch.distributed as dist
import torch_mesh
from torch.distributed.tensor import Replicate, Shard
from torch_mesh import partition

CHUNK = 1 << 24
_NPY_MAGIC = b'\x93NUMPY'
_NPY_TO_TORCH = {
    '<f2': torch.float16, 'f2': torch.float16,
    '<f4': torch.float32, 'f4': torch.float32,
    '<f8': torch.float64, 'f8': torch.float64,
    '|i1': torch.int8, '<i1': torch.int8, 'i1': torch.int8,
    '|u1': torch.uint8, '<u1': torch.uint8, 'u1': torch.uint8,
    '<i2': torch.int16, 'i2': torch.int16,
    '<i4': torch.int32, 'i4': torch.int32,
    '<i8': torch.int64, 'i8': torch.int64,
    '|b1': torch.bool, 'b1': torch.bool,
}
_TORCH_TO_NPY = {
    torch.float16: '<f2',
    torch.float32: '<f4',
    torch.float64: '<f8',
    torch.int8: '|i1',
    torch.uint8: '|u1',
    torch.int16: '<i2',
    torch.int32: '<i4',
    torch.int64: '<i8',
    torch.bool: '|b1',
}


def _npy_header(dtype, shape):
    body = repr({'descr': _TORCH_TO_NPY[dtype], 'fortran_order': False, 'shape': tuple(int(d) for d in shape)}).encode('ascii')
    for ver, fmt, pre in (((1, 0), '<H', 10), ((2, 0), '<I', 12)):
        pad = -(pre + len(body) + 1) % 64
        hlen = len(body) + pad + 1
        if fmt == '<I' or hlen < 65536:
            return _NPY_MAGIC + bytes(ver) + struct.pack(fmt, hlen) + body + b' ' * pad + b'\n'


def load_npy(path):
    with open(path, 'rb') as f:
        if f.read(6) != _NPY_MAGIC:
            raise ValueError(f'{path}: not an NPY file')
        major, _ = struct.unpack('BB', f.read(2))
        hlen = struct.unpack('<H' if major == 1 else '<I', f.read(2 if major == 1 else 4))[0]
        meta = ast.literal_eval(f.read(hlen).decode('latin1' if major < 3 else 'utf-8'))
        offset = f.tell()
        if meta.get('fortran_order'):
            raise ValueError(f'{path}: Fortran-ordered NPY array is not C-contiguous')
        dtype = _NPY_TO_TORCH.get(meta['descr'])
        if dtype is None:
            raise ValueError(f'{path}: unsupported NPY dtype {meta["descr"]!r}')
        shape = tuple(int(d) for d in meta['shape'])
        count = math.prod(shape) if shape else 1
        if count == 0:
            return torch.empty(shape, dtype=dtype)
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    return torch.frombuffer(mm, dtype=dtype, count=count, offset=offset).view(shape)


def save_npy(path, tensor):
    hdr = _npy_header(tensor.dtype, tensor.shape)
    count = tensor.numel()
    nbytes = count * tensor.element_size()
    with open(path, 'w+b') as f:
        f.write(hdr)
        if nbytes == 0:
            return
        total = len(hdr) + nbytes
        f.truncate(total)
        f.flush()
        mm = mmap.mmap(f.fileno(), total, access=mmap.ACCESS_WRITE)
        dst = torch.frombuffer(mm, dtype=tensor.dtype, count=count, offset=len(hdr)).view(tensor.shape)
        try:
            dst.copy_(tensor)
            mm.flush()
        finally:
            del dst
            mm.close()


# docs/writing-a-service.md#the-step
def weights(mesh, folds, width):
    if folds is None:
        folds = [torch_mesh.empty(1, width, dtype=torch.half).expand(width, width)] * 2
    else:
        folds = [torch_mesh.empty(width, width, dtype=torch.half).copy_(w) for w in folds]
    a, b = (partition.distribute_tensor(w, mesh, [Shard(0)], src_data_rank=0) for w in folds)
    rows = b.to_local().shape[0]
    bt = torch_mesh.empty(width, -(-rows // 4) * 4, dtype=torch.half).zero_()
    bt[:, :rows].copy_(b.to_local().T)
    return a.T, partition.from_local(bt[:, :rows].T, mesh, [Shard(0)], shape=(width, width), stride=(1, width))


# docs/writing-a-service.md#the-step
def step(x, at, b, out):
    y = torch.tanh(partition.from_local(x, at.device_mesh, [Replicate()]) @ at)
    return torch.tanh((y @ b).redistribute(placements=[Replicate()]).to_local(), out=out)


# docs/writing-a-service.md#the-step
def stepper(E, O, o, t, at, b):
    def one():
        step(E.index_select(0, t)[0] + o, at, b, o)
        O.index_copy_(0, t, o[None])
        t.add_(1)
    return one


# docs/writing-a-service.md#how-the-example-moves-its-data
def operand(path, rank, width):
    shape, inputs = torch_mesh.empty(2, dtype=torch.int64, device='cpu'), None
    if rank == 0:
        inputs = load_npy(path)
        if (inputs.ndim != 3 or 0 in inputs.shape or inputs.shape[2] != width or inputs.dtype != torch.float16
                or not inputs.is_contiguous()):
            raise ValueError('The input is C-ordered float16 [steps, rows, width], none of them 0')
        shape[0], shape[1] = inputs.shape[:2]
    dist.broadcast(shape, src=0)
    steps, rows = shape.tolist()
    return steps, rows, inputs


# docs/writing-a-service.md#the-configuration
def host(shape, dtype):
    return torch_mesh.empty(shape, dtype=dtype, device='cpu')


# docs/writing-a-service.md#the-configuration
def _drawn(out, draw, scratch):
    flat = out.reshape(len(out), -1)
    n = max(1, len(scratch) // flat.shape[1])
    for i in range(0, len(flat), n):
        part = flat[i:i + n]
        part.copy_(draw(scratch[:part.numel()]).reshape(part.shape))
    return out


# docs/writing-a-service.md#the-configuration
def inputs(config, steps, rows):
    g, w, scratch = torch.Generator().manual_seed(0), config['width'], host(CHUNK, torch.float64)
    unit_u = lambda b: torch.rand(b.shape, dtype=b.dtype, generator=g, out=b).mul_(2.0 * math.sqrt(3.0)).add_(-math.sqrt(3.0))
    save_npy(config['input'], _drawn(host((steps, rows, w), torch.half), unit_u, scratch))
    part, scaled = config['weights'] + '.part', lambda b: unit_u(b).div_(math.sqrt(w))
    os.makedirs(part, exist_ok=True)
    for k in 'ab':
        save_npy(f'{part}/{k}.npy', _drawn(host((w, w), torch.half), scaled, scratch))
    os.replace(part, config['weights'])
