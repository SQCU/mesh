# SPDX-License-Identifier: Apache-2.0
"""Canonical Reverse-Mode Adjoint Tape & VJP Pullback Registry for Mesh Compiler.

Provides:
  - ``AdjointTape`` (and alias ``_AdjointTape``) for identity-keyed reverse-mode
    gradient accumulation (``.add``, ``.has``, ``.pop``, ``.peek``, ``.clear``)
    plus optional tape recording (``.record_op``) and automatic VJP playback
    (``.backward``).
  - ``@register_vjp(op_name)`` decorator and ``VJP_REGISTRY`` with canonical
    pullback rules for ``linear``, ``rms_norm``, ``swiglu``, ``fwht64``
    (self-adjoint involution ``H^T = H``), ``all_gather`` (dual
    ``reduce_scatter``), ``reduce_scatter`` (dual ``all_gather``),
    ``all_reduce`` (self-dual), and ``broadcast`` (dual ``all_reduce``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import torch

VjpRule = Callable[[Any, tuple[Any, ...]], tuple[Any, ...] | Any]

VJP_REGISTRY: dict[str, VjpRule] = {}

ADJOINT_DUAL_OPS: dict[str, str] = {
    "fwht64": "fwht64",
    "all_gather": "reduce_scatter",
    "reduce_scatter": "all_gather",
    "all_reduce": "all_reduce",
    "broadcast": "all_reduce",
}


def register_vjp(op_name: str) -> Callable[[VjpRule], VjpRule]:
    """Register a reverse-mode VJP pullback rule for ``op_name``."""

    def _decorator(fn: VjpRule) -> VjpRule:
        VJP_REGISTRY[op_name] = fn
        return fn

    return _decorator


def get_vjp(op_name: str) -> VjpRule:
    """Return the registered VJP rule for ``op_name``."""
    if op_name not in VJP_REGISTRY:
        raise KeyError(
            f"No VJP rule registered for op {op_name!r}; "
            f"available={sorted(VJP_REGISTRY)}"
        )
    return VJP_REGISTRY[op_name]


def registered_vjps() -> tuple[str, ...]:
    """Return the sorted names of all registered VJP pullback rules."""
    return tuple(sorted(VJP_REGISTRY))


def _as_tuple(items: Any) -> tuple[Any, ...]:
    if isinstance(items, tuple):
        return items
    if isinstance(items, list):
        return tuple(items)
    return (items,)


def _unwrap_single(grad_outputs: Any) -> Any:
    if isinstance(grad_outputs, tuple):
        if len(grad_outputs) != 1:
            raise ValueError(f"Expected 1 grad output, got {len(grad_outputs)}")
        return grad_outputs[0]
    return grad_outputs


def _sum_parts(parts: list[Any]) -> Any:
    acc = parts[0]
    for g in parts[1:]:
        acc = acc + g
    return acc


@dataclass(frozen=True)
class TapeEntry:
    """Single forward op record stored on an ``AdjointTape``."""

    op_name: str
    ctx: Any
    inputs: tuple[Any, ...]
    outputs: tuple[Any, ...]


class AdjointTape:
    """Reverse-mode adjoint accumulator and VJP playback tape keyed by tensor identity."""

    def __init__(self) -> None:
        self._grads: dict[int, list[Any]] = {}
        self._ops: list[TapeEntry] = []

    def add(self, tensor: Any, grad: Any) -> None:
        if grad is None:
            return
        key = id(tensor)
        if key not in self._grads:
            self._grads[key] = [grad]
        else:
            self._grads[key].append(grad)

    def has(self, tensor: Any) -> bool:
        return id(tensor) in self._grads

    def pop(self, tensor: Any) -> Any:
        parts = self._grads.pop(id(tensor))
        return _sum_parts(parts)

    def peek(self, tensor: Any, default: Any = None) -> Any:
        parts = self._grads.get(id(tensor))
        if parts is None:
            return default
        return _sum_parts(parts)

    def clear(self) -> None:
        self._grads.clear()
        self._ops.clear()

    def record_op(
        self,
        op_name: str,
        ctx: Any,
        inputs: Any,
        outputs: Any,
    ) -> TapeEntry:
        entry = TapeEntry(
            op_name=op_name,
            ctx=ctx,
            inputs=_as_tuple(inputs),
            outputs=_as_tuple(outputs),
        )
        self._ops.append(entry)
        return entry

    def backward(
        self,
        seed_grads: Mapping[Any, Any] | Iterable[tuple[Any, Any]] | None = None,
    ) -> dict[int, Any]:
        """Run reverse-mode VJP playback over recorded ops and return remaining grads."""
        if seed_grads is not None:
            pairs = (
                seed_grads.items()
                if isinstance(seed_grads, Mapping)
                else seed_grads
            )
            for tensor, grad in pairs:
                self.add(tensor, grad)

        for entry in reversed(self._ops):
            grad_outputs = tuple(
                self.pop(out) if self.has(out) else None
                for out in entry.outputs
            )
            if all(g is None for g in grad_outputs):
                continue
            vjp_fn = get_vjp(entry.op_name)
            raw_in_grads = vjp_fn(entry.ctx, grad_outputs)
            in_grads = (
                raw_in_grads
                if isinstance(raw_in_grads, tuple)
                else (raw_in_grads,)
            )
            if len(in_grads) != len(entry.inputs):
                raise ValueError(
                    f"VJP for {entry.op_name!r} returned {len(in_grads)} grads "
                    f"for {len(entry.inputs)} inputs"
                )
            for inp, g_inp in zip(entry.inputs, in_grads):
                if g_inp is not None:
                    self.add(inp, g_inp)

        return {k: _sum_parts(v) for k, v in self._grads.items()}


_AdjointTape = AdjointTape


# ---------------------------------------------------------------------------
# Reference Mathematical Primitives (FWHT-64 & Multi-Rank Collective Duals)
# ---------------------------------------------------------------------------

def fwht64(x: torch.Tensor) -> torch.Tensor:
    """Normalized 64-point Walsh-Hadamard transform along the last dimension.

    Orthogonal symmetric involution: ``H_64^T = H_64`` and ``H_64 @ H_64 = I``.
    """
    if x.shape[-1] % 64 != 0:
        raise ValueError(f"fwht64 requires last dim divisible by 64, got {x.shape[-1]}")
    orig_shape = x.shape
    y = x.reshape(*orig_shape[:-1], orig_shape[-1] // 64, 64)
    h = y.float()
    step = 1
    while step < 64:
        h = h.reshape(*h.shape[:-1], 64 // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*y.shape)
        step *= 2
    return (h * 0.125).reshape(orig_shape).to(x.dtype)


def collective_all_gather(x: torch.Tensor, gather_dim: int = 1) -> torch.Tensor:
    """Multi-rank reference ``all_gather`` on rank-0-stacked tensor ``[W, ...]``."""
    w = x.shape[0]
    dim = gather_dim if gather_dim >= 0 else x.ndim + gather_dim
    if dim == 0:
        raise ValueError("gather_dim must refer to a non-rank dimension (dim != 0)")
    gathered = torch.cat([x[r] for r in range(w)], dim=dim - 1)
    return gathered.unsqueeze(0).expand(w, *gathered.shape).clone()


def collective_reduce_scatter(x: torch.Tensor, scatter_dim: int = 1) -> torch.Tensor:
    """Multi-rank reference ``reduce_scatter`` on rank-0-stacked tensor ``[W, ...]``."""
    w = x.shape[0]
    dim = scatter_dim if scatter_dim >= 0 else x.ndim + scatter_dim
    if dim == 0:
        raise ValueError("scatter_dim must refer to a non-rank dimension (dim != 0)")
    summed = x.sum(dim=0)
    chunks = torch.chunk(summed, w, dim=dim - 1)
    return torch.stack(chunks, dim=0)


def collective_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Multi-rank reference ``all_reduce`` (sum) on rank-0-stacked tensor ``[W, ...]``."""
    w = x.shape[0]
    summed = x.sum(dim=0, keepdim=True)
    return summed.expand(w, *x.shape[1:]).clone()


def collective_broadcast(
    x: torch.Tensor, world_size: int | None = None, src: int = 0
) -> torch.Tensor:
    """Multi-rank reference ``broadcast`` from ``src`` rank."""
    if world_size is not None:
        return x.unsqueeze(0).expand(world_size, *x.shape).clone()
    w = x.shape[0]
    return x[src].unsqueeze(0).expand(w, *x.shape[1:]).clone()


# ---------------------------------------------------------------------------
# Canonical VJP Pullback Rules
# ---------------------------------------------------------------------------

@register_vjp("linear")
def _vjp_linear(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = x @ w.T (+ b)``."""
    dy = _unwrap_single(grad_outputs)
    x = ctx["x"]
    w = ctx["w"]
    has_bias = bool(ctx.get("has_bias", "b" in ctx and ctx["b"] is not None))
    compute_dw = bool(ctx.get("compute_weight_grad", True))

    if not isinstance(dy, torch.Tensor):
        dx = (dy @ w).astype(x.dtype, copy=False)
        if compute_dw:
            dy2 = dy.reshape(-1, w.shape[0])
            x2 = x.reshape(-1, w.shape[1])
            dw = (dy2.T @ x2).astype(w.dtype, copy=False)
        else:
            dw = None
        if has_bias:
            axes = tuple(range(dy.ndim - 1))
            db = dy.sum(axis=axes).astype(dy.dtype, copy=False) if axes else dy.copy()
            return (dx, dw, db)
        return (dx, dw)

    dx = torch.matmul(dy, w).to(x.dtype)
    if compute_dw:
        dy2 = dy.reshape(-1, w.shape[0]).float()
        x2 = x.reshape(-1, w.shape[1]).float()
        dw = torch.matmul(dy2.transpose(0, 1), x2).to(w.dtype)
    else:
        dw = None

    if has_bias:
        reduce_dims = tuple(range(dy.ndim - 1))
        db = dy.float().sum(dim=reduce_dims).to(dy.dtype) if reduce_dims else dy.clone()
        return (dx, dw, db)
    return (dx, dw)


@register_vjp("rms_norm")
def _vjp_rms_norm(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = rms_norm(x, w, eps)``."""
    dy = _unwrap_single(grad_outputs)
    x: torch.Tensor = ctx["x"]
    w: torch.Tensor | None = ctx.get("w")
    eps = float(ctx.get("eps", 1e-6))

    x_f = x.float()
    dy_f = dy.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    g = dy_f * w.float() if w is not None else dy_f
    dot_gx = (g * x_f).mean(dim=-1, keepdim=True)
    dx = (g * inv_rms - x_f * (dot_gx * inv_rms.pow(3))).to(x.dtype)

    if w is not None:
        reduce_dims = tuple(range(x.ndim - 1))
        dw_f = dy_f * (x_f * inv_rms)
        dw = (dw_f.sum(dim=reduce_dims) if reduce_dims else dw_f).to(w.dtype)
        return (dx, dw)
    return (dx,)


@register_vjp("swiglu")
def _vjp_swiglu(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = (silu(gate) * inv_silu_scale) * up``."""
    dy = _unwrap_single(grad_outputs)
    inv_sc = float(ctx.get("inv_silu_scale", 1.0))
    packed = "gu" in ctx and "gate" not in ctx
    if packed:
        gu: torch.Tensor = ctx["gu"]
        gate, up = torch.chunk(gu, 2, dim=-1)
    else:
        gate = ctx["gate"]
        up = ctx["up"]

    g = gate.float()
    u = up.float()
    dy_f = dy.float()
    sig = torch.sigmoid(g)
    silu_g = g * sig * inv_sc
    d_gate = (dy_f * u * inv_sc * sig * (1.0 + g * (1.0 - sig))).to(gate.dtype)
    d_up = (dy_f * silu_g).to(up.dtype)
    if packed:
        return (torch.cat([d_gate, d_up], dim=-1),)
    return (d_gate, d_up)


@register_vjp("fwht64")
def _vjp_fwht64(ctx: Mapping[str, Any] | None, grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for normalized FWHT-64: self-adjoint involution ``H^T = H``."""
    dy = _unwrap_single(grad_outputs)
    cfg = ctx or {}
    op = cfg.get("op")
    dx = op(dy) if op is not None else fwht64(dy)
    signs = cfg.get("signs")
    if signs is not None:
        dx = dx * signs
    return (dx,)


@register_vjp("all_gather")
def _vjp_all_gather(ctx: Mapping[str, Any] | None, grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``all_gather`` is ``reduce_scatter``."""
    dy = _unwrap_single(grad_outputs)
    cfg = ctx or {}
    fn = cfg.get("reduce_scatter_fn")
    if fn is not None:
        return (fn(dy),)
    return (collective_reduce_scatter(dy, scatter_dim=int(cfg.get("gather_dim", 1))),)


@register_vjp("reduce_scatter")
def _vjp_reduce_scatter(ctx: Mapping[str, Any] | None, grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``reduce_scatter`` is ``all_gather``."""
    dy = _unwrap_single(grad_outputs)
    cfg = ctx or {}
    fn = cfg.get("all_gather_fn")
    if fn is not None:
        return (fn(dy),)
    return (collective_all_gather(dy, gather_dim=int(cfg.get("scatter_dim", 1))),)


@register_vjp("all_reduce")
def _vjp_all_reduce(ctx: Mapping[str, Any] | None, grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``all_reduce`` is ``all_reduce`` (self-dual)."""
    dy = _unwrap_single(grad_outputs)
    cfg = ctx or {}
    fn = cfg.get("all_reduce_fn")
    if fn is not None:
        return (fn(dy),)
    return (collective_all_reduce(dy),)


@register_vjp("broadcast")
def _vjp_broadcast(ctx: Mapping[str, Any] | None, grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``broadcast`` is ``all_reduce`` (summing across receiving ranks)."""
    dy = _unwrap_single(grad_outputs)
    cfg = ctx or {}
    fn = cfg.get("all_reduce_fn")
    if fn is not None:
        return (fn(dy),)
    if cfg.get("rank_stacked_input", False):
        src = int(cfg.get("src", 0))
        out = torch.zeros_like(dy)
        out[src] = dy.sum(dim=0)
        return (out,)
    return (dy.sum(dim=0),)


__all__ = [
    "ADJOINT_DUAL_OPS",
    "AdjointTape",
    "TapeEntry",
    "VJP_REGISTRY",
    "_AdjointTape",
    "collective_all_gather",
    "collective_all_reduce",
    "collective_broadcast",
    "collective_reduce_scatter",
    "fwht64",
    "get_vjp",
    "register_vjp",
    "registered_vjps",
]
