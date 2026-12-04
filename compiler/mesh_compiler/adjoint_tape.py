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

import operator
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import torch
import torch.fx as fx
import torch.nn.functional as F

VjpRule = Callable[[Any, tuple[Any, ...]], tuple[Any, ...] | Any]

VJP_REGISTRY: dict[str, VjpRule] = {}

ADJOINT_DUAL_OPS: dict[str, str] = {
    "fwht64": "fwht64",
    "rope": "rope_inv",
    "rope_inv": "rope",
    "diag_gauge": "diag_gauge",
    "all_gather": "reduce_scatter",
    "reduce_scatter": "all_gather",
    "all_reduce": "all_reduce",
    "broadcast": "all_reduce",
    "affine_scan_fwd": "affine_scan_rev",
    "affine_scan_rev": "affine_scan_fwd",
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

@fx.wrap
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


@fx.wrap
def rope_apply(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact pairwise 2D rotary position embedding ``R(theta) in SO(2)^{D/2}``.

    For each consecutive pair ``(x_{2i}, x_{2i+1})`` along the last dimension:
      - ``inverse=False``: ``(x_{2i} cos - x_{2i+1} sin, x_{2i} sin + x_{2i+1} cos)``
      - ``inverse=True``:  ``(x_{2i} cos + x_{2i+1} sin, -x_{2i} sin + x_{2i+1} cos) = R(-theta) x``

    Accepts ``cos`` / ``sin`` of trailing width ``D // 2`` (or duplicated width ``D``).
    """
    if isinstance(x, fx.Proxy):
        return x.tracer.create_proxy(
            "call_function", rope_apply, (x, cos, sin), {"inverse": inverse}
        )
    if x.ndim == 0 or (x.shape[-1] % 2) != 0:
        raise ValueError(
            f"rope_apply requires last dim to be even, got shape={tuple(x.shape)}"
        )
    half_d = x.shape[-1] // 2
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]

    c = cos.to(device=x.device, dtype=torch.float32)
    s = sin.to(device=x.device, dtype=torch.float32)
    if c.shape[-1] == x.shape[-1]:
        c = c[..., 0::2]
    elif c.shape[-1] != half_d:
        raise ValueError(
            f"rope_apply cos last dim must be {half_d} or {x.shape[-1]}, got {c.shape[-1]}"
        )
    if s.shape[-1] == x.shape[-1]:
        s = s[..., 0::2]
    elif s.shape[-1] != half_d:
        raise ValueError(
            f"rope_apply sin last dim must be {half_d} or {x.shape[-1]}, got {s.shape[-1]}"
        )

    if inverse:
        y0 = x0 * c + x1 * s
        y1 = -x0 * s + x1 * c
    else:
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
    return torch.stack((y0, y1), dim=-1).reshape(x.shape).to(x.dtype)


@fx.wrap
def dual_view_kv_project(
    u: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dual-view shared-KV projection: ``V = u``, ``K = R(theta)(RMSNorm(u, k_norm_w, eps))``."""
    if isinstance(u, fx.Proxy):
        res = u.tracer.create_proxy(
            "call_function", dual_view_kv_project, (u, k_norm_w, cos, sin, eps), {}
        )
        return (res[0], res[1])
    k_normed = rms_norm(u, k_norm_w, eps)
    k = rope_apply(k_normed, cos, sin, inverse=False)
    v = u
    return (k, v)


@fx.wrap
def collective_all_gather(x: torch.Tensor, gather_dim: int = 1) -> torch.Tensor:
    """Multi-rank reference ``all_gather`` on rank-0-stacked tensor ``[W, ...]``."""
    w = x.shape[0]
    dim = gather_dim if gather_dim >= 0 else x.ndim + gather_dim
    if dim == 0:
        raise ValueError("gather_dim must refer to a non-rank dimension (dim != 0)")
    gathered = torch.cat([x[r] for r in range(w)], dim=dim - 1)
    return gathered.unsqueeze(0).expand(w, *gathered.shape).clone()


@fx.wrap
def collective_reduce_scatter(x: torch.Tensor, scatter_dim: int = 1) -> torch.Tensor:
    """Multi-rank reference ``reduce_scatter`` on rank-0-stacked tensor ``[W, ...]``."""
    w = x.shape[0]
    dim = scatter_dim if scatter_dim >= 0 else x.ndim + scatter_dim
    if dim == 0:
        raise ValueError("scatter_dim must refer to a non-rank dimension (dim != 0)")
    summed = x.sum(dim=0)
    chunks = torch.chunk(summed, w, dim=dim - 1)
    return torch.stack(chunks, dim=0)


@fx.wrap
def collective_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Multi-rank reference ``all_reduce`` (sum) on rank-0-stacked tensor ``[W, ...]``."""
    w = x.shape[0]
    summed = x.sum(dim=0, keepdim=True)
    return summed.expand(w, *x.shape[1:]).clone()


@fx.wrap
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


@register_vjp("rope")
@register_vjp("rope_apply")
def _vjp_rope(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Exact zero-transpose pullback for RoPE ``R(theta)^T = R(-theta)``."""
    dy = _unwrap_single(grad_outputs)
    cos = ctx["cos"]
    sin = ctx["sin"]
    inverse = bool(ctx.get("inverse", False))
    dx = rope_apply(dy, cos, sin, inverse=not inverse)
    return (dx,)


@register_vjp("rope_inv")
def _vjp_rope_inv(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Exact zero-transpose pullback for inverse RoPE ``R(-theta)^T = R(theta)``."""
    dy = _unwrap_single(grad_outputs)
    cos = ctx["cos"]
    sin = ctx["sin"]
    inverse = bool(ctx.get("inverse", True))
    dx = rope_apply(dy, cos, sin, inverse=not inverse)
    return (dx,)


@register_vjp("dual_view_kv")
@register_vjp("dual_view_kv_project")
def _vjp_dual_view_kv(
    ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]
) -> tuple[Any, ...]:
    """Exact pullback for ``dual_view_kv_project(u, k_norm_w, cos, sin, eps)``.

    Combines ``dV`` directly into ``dU`` and ``RMSNorm^*(R(-theta)(dK))`` into ``dU``
    (plus ``d(k_norm_w)`` when ``k_norm_w`` is present).
    """
    if not isinstance(grad_outputs, tuple) or len(grad_outputs) != 2:
        raise ValueError(
            f"dual_view_kv VJP expects a 2-tuple (dk, dv), got {type(grad_outputs).__name__}"
        )
    dk, dv = grad_outputs
    u: torch.Tensor = ctx["u"]
    k_norm_w: torch.Tensor | None = ctx.get("k_norm_w")
    cos: torch.Tensor = ctx["cos"]
    sin: torch.Tensor = ctx["sin"]
    eps = float(ctx.get("eps", 1e-6))

    du_k: torch.Tensor | None = None
    dk_norm_w: torch.Tensor | None = None
    if dk is not None:
        dk_unrot = rope_apply(dk, cos, sin, inverse=True)
        norm_grads = _as_tuple(
            get_vjp("rms_norm")({"x": u, "w": k_norm_w, "eps": eps}, (dk_unrot,))
        )
        du_k = norm_grads[0]
        if k_norm_w is not None:
            dk_norm_w = norm_grads[1]

    if du_k is not None and dv is not None:
        du: torch.Tensor | None = (du_k.float() + dv.float()).to(u.dtype)
    elif du_k is not None:
        du = du_k
    elif dv is not None:
        du = dv.to(u.dtype)
    else:
        du = None

    if k_norm_w is not None:
        return (du, dk_norm_w)
    return (du,)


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


# ---------------------------------------------------------------------------
# Additional Reference Primitives & Canonical VJP Rules (FX Joint Graph)
# ---------------------------------------------------------------------------

def _reduce_to_shape(grad: torch.Tensor, target_shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
    """Sum broadcast dimensions of ``grad`` so it matches ``target_shape``."""
    target = tuple(int(d) for d in target_shape)
    if tuple(grad.shape) == target:
        return grad
    g = grad.float()
    while g.ndim > len(target):
        g = g.sum(dim=0)
    reduce_dims = tuple(
        i for i, (gd, td) in enumerate(zip(g.shape, target)) if td == 1 and gd != 1
    )
    if reduce_dims:
        g = g.sum(dim=reduce_dims, keepdim=True)
    return g.reshape(target).to(grad.dtype)


@fx.wrap
def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference RMSNorm along the last dimension."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = xf * inv_rms
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


@fx.wrap
def swiglu(
    gate: torch.Tensor,
    up: torch.Tensor | None = None,
    *,
    inv_silu_scale: float = 1.0,
) -> torch.Tensor:
    """Reference SwiGLU: ``(silu(gate) * inv_silu_scale) * up`` (or packed ``gu``)."""
    if up is None:
        gate, up = torch.chunk(gate, 2, dim=-1)
    gf = gate.float()
    uf = up.float()
    return (F.silu(gf) * float(inv_silu_scale) * uf).to(gate.dtype)


@fx.wrap
def affine_scan_fwd(
    a: torch.Tensor,
    b: torch.Tensor,
    dim: int = -2,
) -> torch.Tensor:
    """Forward associative affine recurrence ``h_t = a_t * h_{t-1} + b_t`` along ``dim``."""
    norm_dim = dim if dim >= 0 else b.ndim + dim
    af = a.float().movedim(norm_dim, -2)
    bf = b.float().movedim(norm_dim, -2)
    seq_len = bf.shape[-2]
    ys: list[torch.Tensor] = []
    state = torch.zeros_like(bf[..., 0, :])
    for t in range(seq_len):
        state = af[..., t, :] * state + bf[..., t, :]
        ys.append(state)
    out = torch.stack(ys, dim=-2)
    return out.movedim(-2, norm_dim).to(b.dtype)


@fx.wrap
def affine_scan_rev(
    a: torch.Tensor,
    b: torch.Tensor,
    dim: int = -2,
) -> torch.Tensor:
    """Reverse-time associative affine recurrence ``y_t = a_t * y_{t+1} + b_t`` along ``dim``."""
    norm_dim = dim if dim >= 0 else b.ndim + dim
    af = a.float().movedim(norm_dim, -2)
    bf = b.float().movedim(norm_dim, -2)
    seq_len = bf.shape[-2]
    ys: list[torch.Tensor] = [torch.empty(0)] * seq_len
    state = torch.zeros_like(bf[..., 0, :])
    for t in range(seq_len - 1, -1, -1):
        state = af[..., t, :] * state + bf[..., t, :]
        ys[t] = state
    out = torch.stack(ys, dim=-2)
    return out.movedim(-2, norm_dim).to(b.dtype)


@register_vjp("matmul")
def _vjp_matmul(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = a @ b`` (supports 2D ``mm``, 3D ``bmm``, and general ``matmul``)."""
    dy = _unwrap_single(grad_outputs)
    a: torch.Tensor = ctx["a"]
    b: torch.Tensor = ctx["b"]
    dy_f = dy.float()
    a_f = a.float()
    b_f = b.float()
    if a_f.ndim == 1 and b_f.ndim == 1:
        da = (dy_f * b_f).to(a.dtype)
        db = (dy_f * a_f).to(b.dtype)
        return (da, db)
    if a_f.ndim == 1:
        da = torch.matmul(b_f, dy_f.unsqueeze(-1)).squeeze(-1)
        db = torch.matmul(a_f.unsqueeze(-1), dy_f.unsqueeze(-2))
    elif b_f.ndim == 1:
        da = torch.matmul(dy_f.unsqueeze(-1), b_f.unsqueeze(-2))
        db = torch.matmul(a_f.transpose(-2, -1), dy_f.unsqueeze(-1)).squeeze(-1)
    else:
        da = torch.matmul(dy_f, b_f.transpose(-2, -1))
        db = torch.matmul(a_f.transpose(-2, -1), dy_f)
    return (
        _reduce_to_shape(da, a.shape).to(a.dtype),
        _reduce_to_shape(db, b.shape).to(b.dtype),
    )


@register_vjp("add")
def _vjp_add(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = a + alpha * b``."""
    dy = _unwrap_single(grad_outputs)
    a = ctx.get("a")
    b = ctx.get("b")
    alpha = float(ctx.get("alpha", 1.0))
    da = _reduce_to_shape(dy, a.shape).to(a.dtype) if isinstance(a, torch.Tensor) else None
    if isinstance(b, torch.Tensor):
        gb = dy * alpha if alpha != 1.0 else dy
        db = _reduce_to_shape(gb, b.shape).to(b.dtype)
    else:
        db = None
    return (da, db)


@register_vjp("sub")
def _vjp_sub(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = a - alpha * b``."""
    dy = _unwrap_single(grad_outputs)
    a = ctx.get("a")
    b = ctx.get("b")
    alpha = float(ctx.get("alpha", 1.0))
    da = _reduce_to_shape(dy, a.shape).to(a.dtype) if isinstance(a, torch.Tensor) else None
    if isinstance(b, torch.Tensor):
        gb = -dy * alpha if alpha != 1.0 else -dy
        db = _reduce_to_shape(gb, b.shape).to(b.dtype)
    else:
        db = None
    return (da, db)


@register_vjp("neg")
def _vjp_neg(ctx: Mapping[str, Any] | None, grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = -x``."""
    dy = _unwrap_single(grad_outputs)
    return (-dy,)


@register_vjp("mul")
def _vjp_mul(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = a * b`` (tensor-tensor or tensor-scalar)."""
    dy = _unwrap_single(grad_outputs)
    a = ctx.get("a")
    b = ctx.get("b")
    dy_f = dy.float()
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        da = _reduce_to_shape(dy_f * b.float(), a.shape).to(a.dtype)
        db = _reduce_to_shape(dy_f * a.float(), b.shape).to(b.dtype)
        return (da, db)
    if isinstance(a, torch.Tensor):
        return ((dy_f * float(b)).to(a.dtype), None)
    if isinstance(b, torch.Tensor):
        return (None, (dy_f * float(a)).to(b.dtype))
    return (None, None)


@register_vjp("silu")
def _vjp_silu(ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pullback for ``y = x * sigmoid(x)``."""
    dy = _unwrap_single(grad_outputs)
    x: torch.Tensor = ctx["x"]
    xf = x.float()
    sig = torch.sigmoid(xf)
    dx = (dy.float() * sig * (1.0 + xf * (1.0 - sig))).to(x.dtype)
    return (dx,)


@register_vjp("affine_scan_fwd")
def _vjp_affine_scan_fwd(
    ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]
) -> tuple[Any, ...]:
    """Pullback for forward affine scan via reverse-time affine scan ``affine_scan_rev``."""
    dy = _unwrap_single(grad_outputs)
    a: torch.Tensor = ctx["a"]
    b: torch.Tensor = ctx["b"]
    h: torch.Tensor = ctx["h"]
    dim = int(ctx.get("dim", -2))
    norm_dim = dim if dim >= 0 else b.ndim + dim

    af = a.float().movedim(norm_dim, -2)
    hf = h.float().movedim(norm_dim, -2)
    dyf = dy.float().movedim(norm_dim, -2)

    a_next = torch.zeros_like(af)
    if af.shape[-2] > 1:
        a_next[..., :-1, :] = af[..., 1:, :]
    lam = affine_scan_rev(a_next, dyf, dim=-2)

    h_prev = torch.zeros_like(hf)
    if hf.shape[-2] > 1:
        h_prev[..., 1:, :] = hf[..., :-1, :]
    da_moved = _reduce_to_shape(lam * h_prev, af.shape)
    da = da_moved.movedim(-2, norm_dim).to(a.dtype)
    db = lam.movedim(-2, norm_dim).to(b.dtype)
    return (da, db)


@register_vjp("affine_scan_rev")
def _vjp_affine_scan_rev(
    ctx: Mapping[str, Any], grad_outputs: tuple[Any, ...]
) -> tuple[Any, ...]:
    """Pullback for reverse-time affine scan via forward affine scan ``affine_scan_fwd``."""
    dy = _unwrap_single(grad_outputs)
    a: torch.Tensor = ctx["a"]
    b: torch.Tensor = ctx["b"]
    y: torch.Tensor = ctx["h"]
    dim = int(ctx.get("dim", -2))
    norm_dim = dim if dim >= 0 else b.ndim + dim

    af = a.float().movedim(norm_dim, -2)
    yf = y.float().movedim(norm_dim, -2)
    dyf = dy.float().movedim(norm_dim, -2)

    a_prev = torch.zeros_like(af)
    if af.shape[-2] > 1:
        a_prev[..., 1:, :] = af[..., :-1, :]
    lam = affine_scan_fwd(a_prev, dyf, dim=-2)

    y_next = torch.zeros_like(yf)
    if yf.shape[-2] > 1:
        y_next[..., :-1, :] = yf[..., 1:, :]
    da_moved = _reduce_to_shape(lam * y_next, af.shape)
    da = da_moved.movedim(-2, norm_dim).to(a.dtype)
    db = lam.movedim(-2, norm_dim).to(b.dtype)
    return (da, db)


# ---------------------------------------------------------------------------
# Automatic Joint Fwd+Bwd FX Graph Builder (`build_adjoint_fx_graph`)
# ---------------------------------------------------------------------------

def _ensure_cotangent(grad: torch.Tensor | None, out: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(out) if grad is None else grad


def _fx_vjp_linear(
    dy: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    has_bias: bool = False,
) -> tuple[Any, ...]:
    return _as_tuple(get_vjp("linear")({"x": x, "w": w, "has_bias": has_bias}, (dy,)))


def _fx_vjp_matmul(dy: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> tuple[Any, ...]:
    return _as_tuple(get_vjp("matmul")({"a": a, "b": b}, (dy,)))


def _fx_vjp_add(dy: torch.Tensor, a: Any, b: Any, alpha: float = 1.0) -> tuple[Any, ...]:
    return _as_tuple(get_vjp("add")({"a": a, "b": b, "alpha": alpha}, (dy,)))


def _fx_vjp_sub(dy: torch.Tensor, a: Any, b: Any, alpha: float = 1.0) -> tuple[Any, ...]:
    return _as_tuple(get_vjp("sub")({"a": a, "b": b, "alpha": alpha}, (dy,)))


def _fx_vjp_neg(dy: torch.Tensor) -> torch.Tensor:
    return _as_tuple(get_vjp("neg")({}, (dy,)))[0]


def _fx_vjp_mul(dy: torch.Tensor, a: Any, b: Any) -> tuple[Any, ...]:
    return _as_tuple(get_vjp("mul")({"a": a, "b": b}, (dy,)))


def _fx_vjp_silu(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return _as_tuple(get_vjp("silu")({"x": x}, (dy,)))[0]


def _fx_vjp_swiglu(
    dy: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor | None = None,
    inv_silu_scale: float = 1.0,
) -> tuple[Any, ...]:
    ctx: dict[str, Any] = {"inv_silu_scale": inv_silu_scale}
    if up is None:
        ctx["gu"] = gate
    else:
        ctx["gate"] = gate
        ctx["up"] = up
    return _as_tuple(get_vjp("swiglu")(ctx, (dy,)))


def _fx_vjp_rms_norm(
    dy: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Any, ...]:
    return _as_tuple(get_vjp("rms_norm")({"x": x, "w": w, "eps": eps}, (dy,)))


def _fx_adjoint_fwht64(dy: torch.Tensor) -> torch.Tensor:
    return _as_tuple(get_vjp("fwht64")({}, (dy,)))[0]


def _fx_adjoint_rope(
    dy: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    return _as_tuple(
        get_vjp("rope")({"cos": cos, "sin": sin, "inverse": inverse}, (dy,))
    )[0]


def _fx_vjp_dual_view_kv(
    dk: torch.Tensor | None,
    dv: torch.Tensor | None,
    u: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[Any, ...]:
    return _as_tuple(
        get_vjp("dual_view_kv")(
            {"u": u, "k_norm_w": k_norm_w, "cos": cos, "sin": sin, "eps": eps},
            (dk, dv),
        )
    )


def _fx_adjoint_reduce_scatter(dy: torch.Tensor, gather_dim: int = 1) -> torch.Tensor:
    return _as_tuple(get_vjp("all_gather")({"gather_dim": gather_dim}, (dy,)))[0]


def _fx_adjoint_all_gather(dy: torch.Tensor, scatter_dim: int = 1) -> torch.Tensor:
    return _as_tuple(get_vjp("reduce_scatter")({"scatter_dim": scatter_dim}, (dy,)))[0]


def _fx_adjoint_all_reduce(dy: torch.Tensor) -> torch.Tensor:
    return _as_tuple(get_vjp("all_reduce")({}, (dy,)))[0]


def _fx_adjoint_broadcast_to_all_reduce(
    dy: torch.Tensor, src: int = 0, rank_stacked_input: bool = True
) -> torch.Tensor:
    return _as_tuple(
        get_vjp("broadcast")({"src": src, "rank_stacked_input": rank_stacked_input}, (dy,))
    )[0]


def _fx_adjoint_affine_scan_rev(
    dy: torch.Tensor, a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, dim: int = -2
) -> tuple[Any, ...]:
    return _as_tuple(get_vjp("affine_scan_fwd")({"a": a, "b": b, "h": h, "dim": dim}, (dy,)))


def _fx_adjoint_affine_scan_fwd(
    dy: torch.Tensor, a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, dim: int = -2
) -> tuple[Any, ...]:
    return _as_tuple(get_vjp("affine_scan_rev")({"a": a, "b": b, "h": h, "dim": dim}, (dy,)))


def _fx_grad_reshape(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return dy.reshape(x.shape)


def _fx_grad_transpose(dy: torch.Tensor, dim0: int, dim1: int) -> torch.Tensor:
    return dy.transpose(dim0, dim1)


def _fx_grad_t(dy: torch.Tensor) -> torch.Tensor:
    return dy.t()


def _fx_grad_chunk_merge(grads: tuple[torch.Tensor | None, ...], x: torch.Tensor, dim: int) -> torch.Tensor:
    chunks = torch.chunk(x, len(grads), dim=dim)
    filled = [
        g if g is not None else torch.zeros_like(c)
        for g, c in zip(grads, chunks)
    ]
    return torch.cat(filled, dim=dim)


def _make_custom_vjp_fx_caller(op_name: str, vjp_fn: VjpRule) -> Callable[..., tuple[Any, ...]]:
    """Wrap a user-supplied custom VJP rule into an FX-traceable call_function target."""

    def _caller(dy: Any, ctx_keys: tuple[str, ...], *ctx_vals: Any) -> tuple[Any, ...]:
        ctx = dict(zip(ctx_keys, ctx_vals))
        return _as_tuple(vjp_fn(ctx, (dy,)))

    _caller.__name__ = f"custom_vjp_{op_name}"
    return _caller


def _canonical_fx_op_name(node: fx.Node, root_module: torch.nn.Module) -> str | None:
    """Resolve an FX node's target to a canonical VJP op name."""
    if node.op == "call_module":
        sub = root_module.get_submodule(str(node.target))
        if isinstance(sub, torch.nn.Linear):
            return "nn_linear"
        if hasattr(torch.nn, "RMSNorm") and isinstance(sub, torch.nn.RMSNorm):
            return "nn_rms_norm"
        if isinstance(sub, torch.nn.SiLU):
            return "silu"
        return type(sub).__name__.lower()

    if node.op == "call_method":
        mname = str(node.target)
        if mname in ("matmul", "mm", "bmm"):
            return "matmul"
        if mname == "add":
            return "add"
        if mname == "sub":
            return "sub"
        if mname == "mul":
            return "mul"
        if mname == "neg":
            return "neg"
        if mname in ("reshape", "view"):
            return "reshape"
        if mname == "transpose":
            return "transpose"
        if mname == "t":
            return "t"
        if mname == "contiguous":
            return "identity"
        if mname == "chunk":
            return "chunk"
        return mname

    if node.op != "call_function":
        return None

    tgt = node.target
    if tgt in (F.linear, getattr(torch.ops.aten, "linear", None)):
        return "linear"
    if tgt in (
        torch.matmul,
        torch.mm,
        torch.bmm,
        operator.matmul,
        getattr(torch.ops.aten, "mm", None),
        getattr(torch.ops.aten, "bmm", None),
        getattr(torch.ops.aten, "matmul", None),
    ):
        return "matmul"
    if tgt in (operator.add, torch.add, getattr(torch.ops.aten, "add", None)):
        return "add"
    if tgt in (operator.sub, torch.sub, getattr(torch.ops.aten, "sub", None)):
        return "sub"
    if tgt in (operator.neg, torch.neg, getattr(torch.ops.aten, "neg", None)):
        return "neg"
    if tgt in (operator.mul, torch.mul, getattr(torch.ops.aten, "mul", None)):
        return "mul"
    if tgt in (F.silu, getattr(torch.ops.aten, "silu", None)):
        return "silu"
    if tgt is swiglu:
        return "swiglu"
    if tgt in (rms_norm, getattr(F, "rms_norm", None)):
        return "rms_norm"
    if tgt is fwht64:
        return "fwht64"
    if tgt is rope_apply:
        return "rope"
    if tgt is dual_view_kv_project:
        return "dual_view_kv"
    if tgt is collective_all_gather:
        return "all_gather"
    if tgt is collective_reduce_scatter:
        return "reduce_scatter"
    if tgt is collective_all_reduce:
        return "all_reduce"
    if tgt is collective_broadcast:
        return "broadcast"
    if tgt is affine_scan_fwd:
        return "affine_scan_fwd"
    if tgt is affine_scan_rev:
        return "affine_scan_rev"
    if tgt is operator.getitem:
        return "getitem"
    if tgt is torch.chunk:
        return "chunk"
    if tgt in (torch.reshape,):
        return "reshape"
    if tgt is torch.transpose:
        return "transpose"
    if tgt is torch.t:
        return "t"

    # Name-based fallback for ATen overloads and custom traced functions.
    raw_name = getattr(tgt, "__name__", str(tgt)).lower()
    if raw_name.startswith("aten."):
        raw_name = raw_name[5:]
    base_name = raw_name.split(".")[0]
    if "linear" in base_name:
        return "linear"
    if base_name in ("mm", "bmm", "matmul"):
        return "matmul"
    if base_name == "add":
        return "add"
    if base_name == "sub":
        return "sub"
    if base_name == "neg":
        return "neg"
    if base_name == "mul":
        return "mul"
    if base_name == "silu":
        return "silu"
    if "swiglu" in base_name:
        return "swiglu"
    if "rms_norm" in base_name or "rmsnorm" in base_name:
        return "rms_norm"
    if "fwht64" in base_name:
        return "fwht64"
    if "dual_view_kv" in base_name:
        return "dual_view_kv"
    if "rope_inv" in base_name:
        return "rope_inv"
    if "rope" in base_name:
        return "rope"
    if "all_gather" in base_name:
        return "all_gather"
    if "reduce_scatter" in base_name:
        return "reduce_scatter"
    if "all_reduce" in base_name:
        return "all_reduce"
    if "broadcast" in base_name:
        return "broadcast"
    if "affine_scan_fwd" in base_name:
        return "affine_scan_fwd"
    if "affine_scan_rev" in base_name:
        return "affine_scan_rev"
    return base_name


def _derive_adjoint_placement(raw_placement: Any) -> Any:
    if raw_placement is None:
        return None
    from .placement_ir import (
        CollectivePlan,
        ReshardMorphism,
        adjoint_collective_op,
        adjoint_collective_plan,
    )

    if isinstance(raw_placement, ReshardMorphism):
        return adjoint_collective_op(raw_placement)
    if isinstance(raw_placement, CollectivePlan):
        return adjoint_collective_plan(raw_placement)
    return raw_placement


def _derive_adjoint_codec(raw_codec: Any) -> Any:
    if raw_codec is None:
        return None
    from .codec_algebra import CodecExpr, adjoint_codec_expr

    if isinstance(raw_codec, CodecExpr):
        return adjoint_codec_expr(raw_codec)
    return raw_codec


def build_adjoint_fx_graph(
    fwd_gm: fx.GraphModule,
    *,
    placement_map: Mapping[str, Any] | None = None,
    codec_map: Mapping[str, Any] | None = None,
    custom_vjps: Mapping[str, VjpRule] | None = None,
) -> fx.GraphModule:
    """Build an executable joint forward+backward ``torch.fx.GraphModule``.

    Walks ``fwd_gm.graph.nodes`` in reverse topological order and lowers each
    op's pullback through ``@register_vjp`` (or ``custom_vjps``). Propagates
    ``placement_map`` via ``placement_ir.adjoint_collective_op`` and
    ``codec_map`` via ``codec_algebra.adjoint_codec_expr`` onto every emitted
    backward FX node's ``meta`` dictionary:

      - ``node.meta["adjoint_of"]``: forward node name
      - ``node.meta["adjoint_op"]``: canonical dual op name (e.g. ``reduce_scatter``,
        ``all_gather``, ``all_reduce``, ``fwht64``, ``affine_scan_rev``)
      - ``node.meta["placement"]``: adjoint placement/collective morphism if provided
      - ``node.meta["codec_expr"]``: adjoint ``CodecExpr`` if provided

    Calling convention of the returned joint ``GraphModule``:
      - Positional inputs: ``(*fwd_inputs, *grad_outputs)`` where ``grad_outputs``
        default to ``None`` (materialized as ``torch.ones_like(fwd_out)``).
      - Return value: ``(fwd_outputs, grads_tuple)`` where ``grads_tuple`` aligns
        with all forward placeholders followed by any ``get_attr`` parameters
        (names recorded on ``joint_gm.grad_input_names``).
    """
    pmap = dict(placement_map or {})
    cmap = dict(codec_map or {})
    cvjps = dict(custom_vjps or {})

    joint_graph = fx.Graph()
    fwd_env: dict[fx.Node, fx.Node] = {}
    fwd_placeholders: list[fx.Node] = []
    fwd_param_nodes: list[fx.Node] = []
    fwd_nodes_ordered: list[fx.Node] = []
    output_node: fx.Node | None = None
    # Track module linear/rmsnorm param get_attr nodes created during forward copy.
    mod_param_nodes: dict[fx.Node, tuple[fx.Node | None, fx.Node | None]] = {}

    def _remap(arg: Any) -> Any:
        return fx.node.map_arg(arg, lambda n: fwd_env[n])

    # 1. Clone forward graph into joint_graph (preserving placeholders & get_attr).
    for node in fwd_gm.graph.nodes:
        if node.op == "placeholder":
            new_n = joint_graph.node_copy(node, lambda n: fwd_env[n])
            fwd_env[node] = new_n
            fwd_placeholders.append(node)
        elif node.op == "get_attr":
            new_n = joint_graph.node_copy(node, lambda n: fwd_env[n])
            fwd_env[node] = new_n
            fwd_param_nodes.append(node)
        elif node.op == "output":
            output_node = node
        else:
            new_n = joint_graph.node_copy(node, lambda n: fwd_env[n])
            fwd_env[node] = new_n
            fwd_nodes_ordered.append(node)
            if node.op == "call_module":
                sub = fwd_gm.get_submodule(str(node.target))
                if isinstance(sub, torch.nn.Linear):
                    w_n = joint_graph.get_attr(f"{node.target}.weight")
                    b_n = (
                        joint_graph.get_attr(f"{node.target}.bias")
                        if sub.bias is not None
                        else None
                    )
                    mod_param_nodes[node] = (w_n, b_n)
                    fwd_param_nodes.append(w_n)
                    fwd_env[w_n] = w_n
                    if b_n is not None:
                        fwd_param_nodes.append(b_n)
                        fwd_env[b_n] = b_n
                elif hasattr(torch.nn, "RMSNorm") and isinstance(sub, torch.nn.RMSNorm):
                    w_n = (
                        joint_graph.get_attr(f"{node.target}.weight")
                        if sub.weight is not None
                        else None
                    )
                    mod_param_nodes[node] = (w_n, None)
                    if w_n is not None:
                        fwd_param_nodes.append(w_n)
                        fwd_env[w_n] = w_n

    if output_node is None:
        raise ValueError("Forward GraphModule has no output node")

    raw_out = output_node.args[0]
    multi_output = isinstance(raw_out, (tuple, list))
    fwd_out_nodes: tuple[fx.Node, ...] = (
        tuple(raw_out) if multi_output else (raw_out,)
    )
    mapped_fwd_outs: Any = (
        tuple(fwd_env[n] for n in fwd_out_nodes)
        if multi_output
        else fwd_env[fwd_out_nodes[0]]
    )

    # 2. Add cotangent placeholder(s) at the top (after forward placeholders).
    last_ph: fx.Node | None = fwd_env[fwd_placeholders[-1]] if fwd_placeholders else None
    cotangent_phs: list[fx.Node] = []
    for idx, out_n in enumerate(fwd_out_nodes):
        cname = f"grad_out_{idx}" if multi_output else "grad_out"
        if last_ph is not None:
            with joint_graph.inserting_after(last_ph):
                cph = joint_graph.placeholder(cname, default_value=None)
        else:
            with joint_graph.inserting_before(next(iter(joint_graph.nodes))):
                cph = joint_graph.placeholder(cname, default_value=None)
        last_ph = cph
        cotangent_phs.append(cph)

    # 3. Seed reverse-mode gradient environment from cotangent placeholders.
    grad_env: dict[fx.Node, fx.Node] = {}
    # For tuple-producing ops like torch.chunk, map (chunk_node, idx) -> grad node.
    tuple_item_grads: dict[fx.Node, dict[int, fx.Node]] = {}

    def _tag_bwd_meta(
        bwd_node: fx.Node,
        fwd_node: fx.Node,
        adjoint_op: str,
        *,
        adj_placement: Any,
        adj_codec: Any,
    ) -> fx.Node:
        bwd_node.meta["adjoint_of"] = fwd_node.name
        bwd_node.meta["adjoint_op"] = adjoint_op
        if adj_placement is not None:
            bwd_node.meta["placement"] = adj_placement
        if adj_codec is not None:
            bwd_node.meta["codec_expr"] = adj_codec
        return bwd_node

    def _acc_grad(fwd_target: fx.Node | None, g_node: fx.Node | None) -> None:
        if fwd_target is None or g_node is None or not isinstance(fwd_target, fx.Node):
            return
        if fwd_target not in grad_env:
            grad_env[fwd_target] = g_node
        else:
            acc = joint_graph.call_function(operator.add, (grad_env[fwd_target], g_node))
            acc.meta["grad_accum_of"] = fwd_target.name
            acc.meta["adjoint_op"] = "grad_accumulate"
            grad_env[fwd_target] = acc

    for out_n, cph in zip(fwd_out_nodes, cotangent_phs):
        if isinstance(out_n, fx.Node):
            seed = joint_graph.call_function(_ensure_cotangent, (cph, fwd_env[out_n]))
            seed.meta["cotangent_of"] = out_n.name
            seed.meta["adjoint_op"] = "seed_cotangent"
            _acc_grad(out_n, seed)

    # 4. Walk forward nodes in reverse topological order and emit VJP pullbacks.
    for node in reversed(fwd_nodes_ordered):
        op_name = _canonical_fx_op_name(node, fwd_gm)

        if op_name == "getitem":
            dy = grad_env.get(node)
            if dy is not None and isinstance(node.args[0], fx.Node):
                src = node.args[0]
                item_idx = int(node.args[1])
                slot = tuple_item_grads.setdefault(src, {})
                if item_idx not in slot:
                    slot[item_idx] = dy
                else:
                    acc = joint_graph.call_function(operator.add, (slot[item_idx], dy))
                    acc.meta["grad_accum_of"] = f"{src.name}[{item_idx}]"
                    acc.meta["adjoint_op"] = "grad_accumulate"
                    slot[item_idx] = acc
            continue

        if op_name == "dual_view_kv":
            item_map = tuple_item_grads.get(node)
            if not item_map:
                continue
            dk_n = item_map.get(0, None)
            dv_n = item_map.get(1, None)
            if dk_n is None and dv_n is None:
                continue
            u_n = node.args[0]
            w_n = node.args[1] if len(node.args) > 1 else node.kwargs.get("k_norm_w")
            cos_n = node.args[2] if len(node.args) > 2 else node.kwargs["cos"]
            sin_n = node.args[3] if len(node.args) > 3 else node.kwargs["sin"]
            raw_eps = node.args[4] if len(node.args) > 4 else node.kwargs.get("eps", 1e-6)
            eps_val = float(1e-6 if raw_eps is None else raw_eps)
            w_arg = fwd_env[w_n] if isinstance(w_n, fx.Node) else None

            raw_p = pmap.get(node.name, node.meta.get("placement"))
            raw_c = cmap.get(node.name, node.meta.get("codec_expr"))
            adj_p = _derive_adjoint_placement(raw_p)
            adj_c = _derive_adjoint_codec(raw_c)

            res = joint_graph.call_function(
                _fx_vjp_dual_view_kv,
                (dk_n, dv_n, fwd_env[u_n], w_arg, fwd_env[cos_n], fwd_env[sin_n], eps_val),
            )
            _tag_bwd_meta(res, node, "vjp_dual_view_kv", adj_placement=adj_p, adj_codec=adj_c)
            du = joint_graph.call_function(operator.getitem, (res, 0))
            _tag_bwd_meta(du, node, "vjp_dual_view_kv", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(u_n, du)
            if isinstance(w_n, fx.Node) and dk_n is not None:
                dw = joint_graph.call_function(operator.getitem, (res, 1))
                _tag_bwd_meta(dw, node, "vjp_dual_view_kv", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(w_n, dw)
            continue

        if op_name == "chunk":
            item_map = tuple_item_grads.get(node)
            if not item_map:
                continue
            src_x = node.args[0]
            chunks_n = int(node.args[1])
            dim_val = int(node.kwargs.get("dim", node.args[2] if len(node.args) > 2 else 0))
            grad_tuple = tuple(item_map.get(i, None) for i in range(chunks_n))
            dx = joint_graph.call_function(
                _fx_grad_chunk_merge, (grad_tuple, fwd_env[src_x], dim_val)
            )
            _tag_bwd_meta(
                dx,
                node,
                "cat",
                adj_placement=_derive_adjoint_placement(
                    pmap.get(node.name, node.meta.get("placement"))
                ),
                adj_codec=_derive_adjoint_codec(
                    cmap.get(node.name, node.meta.get("codec_expr"))
                ),
            )
            _acc_grad(src_x, dx)
            continue

        dy = grad_env.get(node)
        if dy is None:
            continue

        raw_p = pmap.get(node.name, node.meta.get("placement"))
        raw_c = cmap.get(node.name, node.meta.get("codec_expr"))
        adj_p = _derive_adjoint_placement(raw_p)
        adj_c = _derive_adjoint_codec(raw_c)

        # Handle user-provided custom VJP override first if applicable.
        if op_name in cvjps:
            caller = _make_custom_vjp_fx_caller(op_name, cvjps[op_name])
            dual_name = ADJOINT_DUAL_OPS.get(op_name, f"vjp_{op_name}")
            node_inputs = [a for a in node.args if isinstance(a, fx.Node)]
            ctx_keys = tuple(f"arg{i}" for i in range(len(node_inputs)))
            ctx_vals = tuple(fwd_env[a] for a in node_inputs)
            res = joint_graph.call_function(caller, (dy, ctx_keys, *ctx_vals))
            _tag_bwd_meta(res, node, dual_name, adj_placement=adj_p, adj_codec=adj_c)
            for idx, inp in enumerate(node_inputs):
                gi = joint_graph.call_function(operator.getitem, (res, idx))
                _tag_bwd_meta(gi, node, dual_name, adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(inp, gi)
            continue

        if op_name in ("linear", "nn_linear"):
            x_n = node.args[0]
            if op_name == "nn_linear":
                w_n, b_n = mod_param_nodes[node]
                assert w_n is not None
            else:
                w_n = node.args[1] if len(node.args) > 1 else node.kwargs["weight"]
                b_n = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
            has_bias = b_n is not None
            res = joint_graph.call_function(
                _fx_vjp_linear, (dy, fwd_env[x_n], fwd_env[w_n], has_bias)
            )
            _tag_bwd_meta(res, node, "vjp_linear", adj_placement=adj_p, adj_codec=adj_c)
            dx = joint_graph.call_function(operator.getitem, (res, 0))
            dw = joint_graph.call_function(operator.getitem, (res, 1))
            _tag_bwd_meta(dx, node, "vjp_linear", adj_placement=adj_p, adj_codec=adj_c)
            _tag_bwd_meta(dw, node, "vjp_linear", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)
            _acc_grad(w_n, dw)
            if has_bias and isinstance(b_n, fx.Node):
                db = joint_graph.call_function(operator.getitem, (res, 2))
                _tag_bwd_meta(db, node, "vjp_linear", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(b_n, db)

        elif op_name == "matmul":
            a_n, b_n = node.args[0], node.args[1]
            res = joint_graph.call_function(
                _fx_vjp_matmul, (dy, fwd_env[a_n], fwd_env[b_n])
            )
            _tag_bwd_meta(res, node, "vjp_matmul", adj_placement=adj_p, adj_codec=adj_c)
            da = joint_graph.call_function(operator.getitem, (res, 0))
            db = joint_graph.call_function(operator.getitem, (res, 1))
            _tag_bwd_meta(da, node, "vjp_matmul", adj_placement=adj_p, adj_codec=adj_c)
            _tag_bwd_meta(db, node, "vjp_matmul", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(a_n, da)
            _acc_grad(b_n, db)

        elif op_name == "add":
            a_n = node.args[0]
            b_n = node.args[1]
            alpha = float(node.kwargs.get("alpha", 1.0))
            res = joint_graph.call_function(
                _fx_vjp_add, (dy, _remap(a_n), _remap(b_n), alpha)
            )
            _tag_bwd_meta(res, node, "vjp_add", adj_placement=adj_p, adj_codec=adj_c)
            if isinstance(a_n, fx.Node):
                da = joint_graph.call_function(operator.getitem, (res, 0))
                _tag_bwd_meta(da, node, "vjp_add", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(a_n, da)
            if isinstance(b_n, fx.Node):
                db = joint_graph.call_function(operator.getitem, (res, 1))
                _tag_bwd_meta(db, node, "vjp_add", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(b_n, db)

        elif op_name == "sub":
            a_n = node.args[0]
            b_n = node.args[1]
            alpha = float(node.kwargs.get("alpha", 1.0))
            res = joint_graph.call_function(
                _fx_vjp_sub, (dy, _remap(a_n), _remap(b_n), alpha)
            )
            _tag_bwd_meta(res, node, "vjp_sub", adj_placement=adj_p, adj_codec=adj_c)
            if isinstance(a_n, fx.Node):
                da = joint_graph.call_function(operator.getitem, (res, 0))
                _tag_bwd_meta(da, node, "vjp_sub", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(a_n, da)
            if isinstance(b_n, fx.Node):
                db = joint_graph.call_function(operator.getitem, (res, 1))
                _tag_bwd_meta(db, node, "vjp_sub", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(b_n, db)

        elif op_name == "neg":
            x_n = node.args[0]
            dx = joint_graph.call_function(_fx_vjp_neg, (dy,))
            _tag_bwd_meta(dx, node, "vjp_neg", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "mul":
            a_n = node.args[0]
            b_n = node.args[1]
            res = joint_graph.call_function(_fx_vjp_mul, (dy, _remap(a_n), _remap(b_n)))
            _tag_bwd_meta(res, node, "vjp_mul", adj_placement=adj_p, adj_codec=adj_c)
            if isinstance(a_n, fx.Node):
                da = joint_graph.call_function(operator.getitem, (res, 0))
                _tag_bwd_meta(da, node, "vjp_mul", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(a_n, da)
            if isinstance(b_n, fx.Node):
                db = joint_graph.call_function(operator.getitem, (res, 1))
                _tag_bwd_meta(db, node, "vjp_mul", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(b_n, db)

        elif op_name == "silu":
            x_n = node.args[0]
            dx = joint_graph.call_function(_fx_vjp_silu, (dy, fwd_env[x_n]))
            _tag_bwd_meta(dx, node, "vjp_silu", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "swiglu":
            gate_n = node.args[0]
            up_n = node.args[1] if len(node.args) > 1 else node.kwargs.get("up")
            inv_sc = float(node.kwargs.get("inv_silu_scale", 1.0))
            res = joint_graph.call_function(
                _fx_vjp_swiglu,
                (dy, fwd_env[gate_n], fwd_env[up_n] if isinstance(up_n, fx.Node) else None, inv_sc),
            )
            _tag_bwd_meta(res, node, "vjp_swiglu", adj_placement=adj_p, adj_codec=adj_c)
            if up_n is None:
                dgu = joint_graph.call_function(operator.getitem, (res, 0))
                _tag_bwd_meta(dgu, node, "vjp_swiglu", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(gate_n, dgu)
            else:
                dg = joint_graph.call_function(operator.getitem, (res, 0))
                du = joint_graph.call_function(operator.getitem, (res, 1))
                _tag_bwd_meta(dg, node, "vjp_swiglu", adj_placement=adj_p, adj_codec=adj_c)
                _tag_bwd_meta(du, node, "vjp_swiglu", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(gate_n, dg)
                _acc_grad(up_n, du)

        elif op_name in ("rms_norm", "nn_rms_norm"):
            x_n = node.args[0]
            if op_name == "nn_rms_norm":
                sub = fwd_gm.get_submodule(str(node.target))
                w_n, _ = mod_param_nodes[node]
                eps_val = float(sub.eps if sub.eps is not None else 1e-6)
            elif len(node.args) > 1 and not isinstance(node.args[1], fx.Node) and node.args[1] is not None:
                # F.rms_norm(input, normalized_shape, weight=None, eps=None)
                w_n = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight")
                raw_eps = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps")
                eps_val = float(1e-6 if raw_eps is None else raw_eps)
            else:
                # rms_norm(x, weight=None, eps=1e-6)
                w_n = node.args[1] if len(node.args) > 1 else node.kwargs.get("weight")
                raw_eps = node.args[2] if len(node.args) > 2 else node.kwargs.get("eps")
                eps_val = float(1e-6 if raw_eps is None else raw_eps)
            w_arg = fwd_env[w_n] if isinstance(w_n, fx.Node) else None
            res = joint_graph.call_function(
                _fx_vjp_rms_norm, (dy, fwd_env[x_n], w_arg, eps_val)
            )
            _tag_bwd_meta(res, node, "vjp_rms_norm", adj_placement=adj_p, adj_codec=adj_c)
            dx = joint_graph.call_function(operator.getitem, (res, 0))
            _tag_bwd_meta(dx, node, "vjp_rms_norm", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)
            if isinstance(w_n, fx.Node):
                dw = joint_graph.call_function(operator.getitem, (res, 1))
                _tag_bwd_meta(dw, node, "vjp_rms_norm", adj_placement=adj_p, adj_codec=adj_c)
                _acc_grad(w_n, dw)

        elif op_name == "fwht64":
            x_n = node.args[0]
            dx = joint_graph.call_function(_fx_adjoint_fwht64, (dy,))
            _tag_bwd_meta(dx, node, "fwht64", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name in ("rope", "rope_inv"):
            x_n = node.args[0]
            cos_n = node.args[1] if len(node.args) > 1 else node.kwargs["cos"]
            sin_n = node.args[2] if len(node.args) > 2 else node.kwargs["sin"]
            default_inv = op_name == "rope_inv"
            inv_flag = bool(
                node.kwargs.get(
                    "inverse", node.args[3] if len(node.args) > 3 else default_inv
                )
            )
            dx = joint_graph.call_function(
                _fx_adjoint_rope, (dy, fwd_env[cos_n], fwd_env[sin_n], inv_flag)
            )
            dual_op = ADJOINT_DUAL_OPS["rope_inv" if inv_flag else "rope"]
            _tag_bwd_meta(dx, node, dual_op, adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "all_gather":
            x_n = node.args[0]
            gdim = int(node.kwargs.get("gather_dim", node.args[1] if len(node.args) > 1 else 1))
            dx = joint_graph.call_function(_fx_adjoint_reduce_scatter, (dy, gdim))
            _tag_bwd_meta(dx, node, "reduce_scatter", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "reduce_scatter":
            x_n = node.args[0]
            sdim = int(node.kwargs.get("scatter_dim", node.args[1] if len(node.args) > 1 else 1))
            dx = joint_graph.call_function(_fx_adjoint_all_gather, (dy, sdim))
            _tag_bwd_meta(dx, node, "all_gather", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "all_reduce":
            x_n = node.args[0]
            dx = joint_graph.call_function(_fx_adjoint_all_reduce, (dy,))
            _tag_bwd_meta(dx, node, "all_reduce", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "broadcast":
            x_n = node.args[0]
            src_rank = int(node.kwargs.get("src", node.args[2] if len(node.args) > 2 else 0))
            has_ws = (len(node.args) > 1 and node.args[1] is not None) or (
                node.kwargs.get("world_size") is not None
            )
            dx = joint_graph.call_function(
                _fx_adjoint_broadcast_to_all_reduce, (dy, src_rank, not has_ws)
            )
            _tag_bwd_meta(dx, node, "all_reduce", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "affine_scan_fwd":
            a_n, b_n = node.args[0], node.args[1]
            dim_val = int(node.kwargs.get("dim", node.args[2] if len(node.args) > 2 else -2))
            res = joint_graph.call_function(
                _fx_adjoint_affine_scan_rev,
                (dy, fwd_env[a_n], fwd_env[b_n], fwd_env[node], dim_val),
            )
            _tag_bwd_meta(res, node, "affine_scan_rev", adj_placement=adj_p, adj_codec=adj_c)
            da = joint_graph.call_function(operator.getitem, (res, 0))
            db = joint_graph.call_function(operator.getitem, (res, 1))
            _tag_bwd_meta(da, node, "affine_scan_rev", adj_placement=adj_p, adj_codec=adj_c)
            _tag_bwd_meta(db, node, "affine_scan_rev", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(a_n, da)
            _acc_grad(b_n, db)

        elif op_name == "affine_scan_rev":
            a_n, b_n = node.args[0], node.args[1]
            dim_val = int(node.kwargs.get("dim", node.args[2] if len(node.args) > 2 else -2))
            res = joint_graph.call_function(
                _fx_adjoint_affine_scan_fwd,
                (dy, fwd_env[a_n], fwd_env[b_n], fwd_env[node], dim_val),
            )
            _tag_bwd_meta(res, node, "affine_scan_fwd", adj_placement=adj_p, adj_codec=adj_c)
            da = joint_graph.call_function(operator.getitem, (res, 0))
            db = joint_graph.call_function(operator.getitem, (res, 1))
            _tag_bwd_meta(da, node, "affine_scan_fwd", adj_placement=adj_p, adj_codec=adj_c)
            _tag_bwd_meta(db, node, "affine_scan_fwd", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(a_n, da)
            _acc_grad(b_n, db)

        elif op_name == "reshape":
            x_n = node.args[0]
            dx = joint_graph.call_function(_fx_grad_reshape, (dy, fwd_env[x_n]))
            _tag_bwd_meta(dx, node, "reshape", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "transpose":
            x_n = node.args[0]
            d0, d1 = int(node.args[1]), int(node.args[2])
            dx = joint_graph.call_function(_fx_grad_transpose, (dy, d0, d1))
            _tag_bwd_meta(dx, node, "transpose", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "t":
            x_n = node.args[0]
            dx = joint_graph.call_function(_fx_grad_t, (dy,))
            _tag_bwd_meta(dx, node, "t", adj_placement=adj_p, adj_codec=adj_c)
            _acc_grad(x_n, dx)

        elif op_name == "identity":
            x_n = node.args[0]
            _acc_grad(x_n, dy)

        else:
            raise NotImplementedError(
                f"build_adjoint_fx_graph: unsupported FX op {op_name!r} on node "
                f"{node.name!r} (target={node.target!r})"
            )

    # 5. Collect output grads in deterministic order: forward placeholders + get_attr params.
    grad_targets = [*fwd_placeholders, *fwd_param_nodes]
    grads_tuple = tuple(grad_env.get(t, None) for t in grad_targets)
    joint_graph.output((mapped_fwd_outs, grads_tuple))
    joint_graph.lint()

    joint_gm = fx.GraphModule(fwd_gm, joint_graph)
    joint_gm.grad_input_names = tuple(
        str(t.target) if t.op == "get_attr" else t.name for t in grad_targets
    )
    joint_gm.recompile()
    return joint_gm


__all__ = [
    "ADJOINT_DUAL_OPS",
    "AdjointTape",
    "TapeEntry",
    "VJP_REGISTRY",
    "_AdjointTape",
    "affine_scan_fwd",
    "affine_scan_rev",
    "build_adjoint_fx_graph",
    "collective_all_gather",
    "collective_all_reduce",
    "collective_broadcast",
    "collective_reduce_scatter",
    "dual_view_kv_project",
    "fwht64",
    "get_vjp",
    "register_vjp",
    "registered_vjps",
    "rms_norm",
    "rope_apply",
    "swiglu",
]
