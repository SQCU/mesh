"""Finite dyadic operands with a bounded exponent lookup per lane."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import torch


@dataclass(frozen=True, eq=False)
class ScaledTiles:
    """FP32 significands times powers of two. The exponent is independent of precision.

    Each tile has a shared base. A negative index means no spill, otherwise
    index points to the absolute exponents of the tile's normalized lanes.
    """
    data: torch.Tensor
    base: torch.Tensor
    index: torch.Tensor
    spill: torch.Tensor
    width: int

    @classmethod
    def pack(cls, values: torch.Tensor, exponent: torch.Tensor | int = 0, *, width: int = 64):
        if width < 1 or not values.is_floating_point():
            raise ValueError("Expected real floating significands and a positive tile width")
        # Normalize before narrowing, including FP64 inputs outside the FP32 range.
        m, e = torch.frexp(values.detach())
        m, carry = torch.frexp(m.float())
        e = e.long() + carry + torch.as_tensor(exponent, device=e.device, dtype=torch.int64)
        m, e = torch.broadcast_tensors(m, e)
        shape, count = m.shape, m.numel()
        pad = -m.numel() % width
        m = torch.nn.functional.pad(m.reshape(-1), (0, pad)).view(-1, width)
        e = torch.nn.functional.pad(e.reshape(-1), (0, pad)).view(-1, width)
        e = torch.where(m == 0, 0, e)
        if not bool((torch.isfinite(m) & ((e > -(2**30)) & (e < 2**30))).all()):
            raise ValueError("ScaledTiles requires finite values and signed 31-bit normalized exponents")
        lo = torch.where(m != 0, e, 2**30).amin(1)
        hi = torch.where(m != 0, e, -2**30).amax(1)
        wide = hi - lo > 252
        base = torch.where(wide | (hi < lo), 0, torch.minimum(lo + 125, (hi + lo) // 2))
        # For odd spans bias toward the low end. All nonzero stored floats
        # are normal, even on machines that flush subnormals to zero.
        shift = torch.where(wide[:, None] | (m == 0), 0, e - base[:, None])
        data = torch.ldexp(m, shift.int()).flatten()[:count].reshape(shape)
        index = torch.where(wide, wide.cumsum(0) - 1, -1)
        return cls(data.contiguous(), base.int(), index.int(), e[wide].int().contiguous(), width)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.data, self.base, self.index, self.spill))

    def to(self, device):
        return ScaledTiles(*(t.to(device) for t in (self.data, self.base, self.index, self.spill)), self.width)

    def parts(self) -> tuple[torch.Tensor, torch.Tensor]:
        scales = self.base[:, None].expand(-1, self.width)
        if self.spill.numel():
            scales = torch.where(self.index[:, None] >= 0, self.spill[self.index.clamp_min(0).long()], scales)
        m, e = torch.frexp(self.data)
        return m, torch.where(m != 0, e + scales.reshape(-1)[:m.numel()].reshape(m.shape), 0)

    def __mul__(self, other: ScaledTiles) -> ScaledTiles:
        a, ae = self.parts()
        b, be = other.parts()
        return ScaledTiles.pack(a * b, ae + be, width=self.width)

    def compare(self, other: ScaledTiles) -> torch.Tensor:
        """Signed three-way comparison in constant work per element."""
        if self.data.device.type == "mps" and self.data.shape == other.data.shape and self.data.numel():
            out = torch.empty_like(self.data, dtype=torch.int32)
            _metal_compare().compare_tiles(
                out, self.data, self.base, self.index, self.spill if self.spill.numel() else self.base,
                other.data, other.base, other.index, other.spill if other.spill.numel() else other.base,
                self.width, other.width, threads=self.data.numel(),
            )
            return out
        a, ae = self.parts()
        b, be = other.parts()
        order = torch.where(ae == be, (a.abs() > b.abs()).int() - (a.abs() < b.abs()).int(),
                            (ae > be).int() - (ae < be).int())
        sa, sb = a.sign().int(), b.sign().int()
        return torch.where(sa == sb, sa * order, (sa > sb).int() - (sa < sb).int())


@cache
def _metal_compare():
    return torch.mps.compile_shader(r"""
#include <metal_stdlib>
using namespace metal;
inline int scale(uint i, uint w, device const int *base, device const int *idx, device const int *spill) {
    int slot = idx[i/w];
    return slot < 0 ? base[i/w] : spill[uint(slot)*w + i%w];
}
kernel void compare_tiles(device int *out, device const float *a, device const int *ab,
                          device const int *ai, device const int *ax, device const float *b,
                          device const int *bb, device const int *bi, device const int *bx,
                          constant uint &aw, constant uint &bw, uint i [[thread_position_in_grid]]) {
    int sa = int(a[i]>0) - int(a[i]<0), sb = int(b[i]>0) - int(b[i]<0);
    int ea, eb;
    float ma = frexp(abs(a[i]), ea), mb = frexp(abs(b[i]), eb);
    ea += scale(i, aw, ab, ai, ax);
    eb += scale(i, bw, bb, bi, bx);
    int mag = ea == eb ? int(ma>mb)-int(ma<mb) : int(ea>eb)-int(ea<eb);
    out[i] = sa == sb ? sa*mag : int(sa>sb)-int(sa<sb);
}
""")
