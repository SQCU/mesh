# SPDX-License-Identifier: Apache-2.0
"""Offline Orthogonal (FWHT-64) & Diagonal-Gauge Linear Operator Absorber."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from .bisim_rewrites import OrthoAbsorptionPlan, plan_ortho_weight_absorption

_allow_frontend: Callable[[str], AbstractContextManager[None]]
try:
    from .eager_guard import allow_compiler_frontend as _allow_frontend_impl

    _allow_frontend = _allow_frontend_impl
except ImportError:  # pragma: no cover

    def _allow_frontend_fallback(_reason: str = "ortho_weight_absorb") -> AbstractContextManager[None]:
        return nullcontext()

    _allow_frontend = _allow_frontend_fallback

_FWHT_BLOCK = 64
_FWHT_INV_SQRT = 0.125
_DIAG_EPS = 1e-8


def fwht64_blocks(x: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
    """Exact normalized block-64 Walsh-Hadamard transform (H_64 = H_64^T = H_64^{-1})."""
    if x.ndim == 0:
        raise ValueError("fwht64_blocks requires ndim >= 1")
    nd = dim if dim >= 0 else x.ndim + dim
    if not (0 <= nd < x.ndim):
        raise ValueError(f"dim={dim} out of range for ndim={x.ndim}")
    ext = int(x.shape[nd])
    if ext == 0 or (ext % _FWHT_BLOCK) != 0:
        raise ValueError(f"fwht64_blocks requires dim {dim} (size {ext}) divisible by 64")
    with _allow_frontend("ortho_weight_absorb.fwht64_blocks"):
        m = x if nd == x.ndim - 1 else x.movedim(nd, -1)
        sh = m.shape
        h = m.reshape(*sh[:-1], ext // _FWHT_BLOCK, _FWHT_BLOCK).float()
        step = 1
        while step < _FWHT_BLOCK:
            h = h.reshape(*h.shape[:-1], _FWHT_BLOCK // (2 * step), 2, step)
            a, b = h[..., 0, :], h[..., 1, :]
            h = torch.stack((a + b, a - b), dim=-2).reshape(*sh[:-1], ext // _FWHT_BLOCK, _FWHT_BLOCK)
            step *= 2
        out = (h * _FWHT_INV_SQRT).reshape(sh).to(x.dtype)
        return (out if nd == x.ndim - 1 else out.movedim(-1, nd)).contiguous()


def rotate_bias_fwht64(bias: torch.Tensor) -> torch.Tensor:
    return fwht64_blocks(bias, dim=-1)


def absorb_fwht64_into_linear_weight(
    weight: torch.Tensor, *, side: str = "in", norm_weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Absorb block-64 FWHT and optional RMSNorm gamma into ``W`` (..., out, in)."""
    if weight.ndim < 2 or side not in ("in", "out", "both"):
        raise ValueError(f"Invalid weight.ndim={weight.ndim} or side={side!r}")
    if norm_weight is not None and side == "out":
        raise ValueError("norm_weight requires side in ('in', 'both')")
    with _allow_frontend("ortho_weight_absorb.absorb_linear"):
        w = weight.float()
        if norm_weight is not None:
            if norm_weight.ndim != 1 or norm_weight.shape[0] != w.shape[-1]:
                raise ValueError(f"norm_weight shape {tuple(norm_weight.shape)} != ({w.shape[-1]},)")
            w = w * norm_weight.to(device=w.device, dtype=torch.float32).reshape((1,) * (w.ndim - 1) + (w.shape[-1],))
        if side in ("in", "both"):
            w = fwht64_blocks(w, dim=-1)
        if side in ("out", "both"):
            w = fwht64_blocks(w, dim=-2)
        return w.to(weight.dtype).contiguous()


@dataclass(frozen=True)
class ResidualLayerOrthoSpec:
    layer_name: str
    in_weight_keys: tuple[str, ...] = ()
    out_weight_keys: tuple[str, ...] = ()
    out_bias_keys: tuple[str, ...] = ()
    norm_weight_key: str | None = None
    both_weight_keys: tuple[str, ...] = ()
    both_bias_keys: tuple[str, ...] = ()
    embed_weight_key: str | None = None
    lm_head_weight_key: str | None = None
    final_norm_weight_key: str | None = None
    has_tp_allreduce: bool = True


@dataclass(frozen=True)
class OrthoAbsorptionReport:
    layers_processed: int
    transformed_weight_keys: tuple[str, ...]
    transformed_bias_keys: tuple[str, ...]
    absorbed_norm_keys: tuple[str, ...]
    runtime_fwht_ops_before: int
    runtime_fwht_ops_after: int
    eliminated_runtime_fwhts: int
    residual_basis: str = "fwht64"


def _req(weights: Mapping[str, torch.Tensor], key: str, role: str) -> torch.Tensor:
    if key not in weights:
        raise KeyError(f"Missing {role} tensor key {key!r}")
    return weights[key]


def materialize_ortho_absorption_plan(
    weights: Mapping[str, torch.Tensor], plan: OrthoAbsorptionPlan
) -> tuple[dict[str, torch.Tensor], OrthoAbsorptionReport]:
    out: dict[str, torch.Tensor] = dict(weights)
    tw, tb, an, seen_w = [], [], [], set()
    orig_norms = {nk: _req(out, nk, "norm_weight") for nk in plan.absorbed_norm_keys}
    if plan.embed_weight_key is not None:
        out[plan.embed_weight_key] = fwht64_blocks(_req(out, plan.embed_weight_key, "embed_weight"), dim=-1)
        tw.append(plan.embed_weight_key)
        seen_w.add(plan.embed_weight_key)
    for sp in plan.absorbed_linears:
        gamma = None
        if sp.norm_weight_key is not None and sp.side in ("in", "both"):
            gamma = orig_norms.setdefault(sp.norm_weight_key, _req(out, sp.norm_weight_key, f"{sp.node_id}.norm_weight"))
        out[sp.weight_key] = absorb_fwht64_into_linear_weight(_req(out, sp.weight_key, f"{sp.node_id}.weight"), side=sp.side, norm_weight=gamma)
        if sp.weight_key not in seen_w:
            tw.append(sp.weight_key)
            seen_w.add(sp.weight_key)
    for bk in plan.rotated_bias_keys:
        out[bk] = rotate_bias_fwht64(_req(out, bk, "out_bias"))
        tb.append(bk)
    for nk in plan.absorbed_norm_keys:
        if plan.lm_head_weight_key is not None and nk == plan.final_norm_weight_key:
            continue
        out[nk] = torch.ones_like(orig_norms[nk])
        an.append(nk)
    if (lm := plan.lm_head_weight_key) is not None:
        fn = plan.final_norm_weight_key
        gf = orig_norms.get(fn) if fn is not None else None
        if fn is not None and gf is None:
            gf = _req(out, fn, "final_norm_weight")
        if lm == plan.embed_weight_key:
            if gf is not None and fn is not None:
                out[lm] = absorb_fwht64_into_linear_weight(weights[lm], side="in", norm_weight=gf)
                out[fn] = torch.ones_like(gf)
                an.append(fn)
        else:
            out[lm] = absorb_fwht64_into_linear_weight(_req(out, lm, "lm_head_weight"), side="in", norm_weight=gf)
            if lm not in seen_w:
                tw.append(lm)
            if fn is not None and gf is not None:
                out[fn] = torch.ones_like(gf)
                an.append(fn)
    return out, OrthoAbsorptionReport(
        plan.layers_processed, tuple(tw), tuple(tb), tuple(an),
        plan.eliminated_runtime_fwhts, 0, plan.eliminated_runtime_fwhts, plan.basis,
    )


def pass_absorb_graph_fwht64(
    weights: Mapping[str, torch.Tensor], ir_graph: Any, *, basis: str = "hadamard64",
    embed_weight_key: str | None = None, lm_head_weight_key: str | None = None, final_norm_weight_key: str | None = None,
) -> tuple[dict[str, torch.Tensor], OrthoAbsorptionReport]:
    plan = plan_ortho_weight_absorption(ir_graph, basis=basis, embed_weight_key=embed_weight_key, lm_head_weight_key=lm_head_weight_key, final_norm_weight_key=final_norm_weight_key)
    return materialize_ortho_absorption_plan(weights, plan)


def pass_absorb_residual_fwht64(
    weights: Mapping[str, torch.Tensor], layer_specs: Sequence[ResidualLayerOrthoSpec], *,
    embed_weight_key: str | None = None, lm_head_weight_key: str | None = None, final_norm_weight_key: str | None = None,
) -> tuple[dict[str, torch.Tensor], OrthoAbsorptionReport]:
    plan = plan_ortho_weight_absorption(layer_specs, basis="hadamard64", embed_weight_key=embed_weight_key, lm_head_weight_key=lm_head_weight_key, final_norm_weight_key=final_norm_weight_key)
    return materialize_ortho_absorption_plan(weights, plan)


def _safe_diag_inv(scale: torch.Tensor, device: torch.device, eps: float = _DIAG_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    s = scale.to(device=device, dtype=torch.float32)
    fb = torch.where(s < 0, torch.full_like(s, -float(eps)), torch.full_like(s, float(eps)))
    d = torch.where(s.abs() < float(eps), fb, s)
    return d, torch.reciprocal(d)


def apply_diagonal_gauge(x: torch.Tensor, scale: torch.Tensor, *, inverse: bool = False, dim: int = -1, eps: float = _DIAG_EPS) -> torch.Tensor:
    nd = dim if dim >= 0 else x.ndim + dim
    if x.ndim == 0 or not (0 <= nd < x.ndim) or scale.ndim not in (0, 1) or (scale.ndim == 1 and int(scale.shape[0]) != int(x.shape[nd])):
        raise ValueError("Invalid tensor/scale shape for apply_diagonal_gauge")
    with _allow_frontend("ortho_weight_absorb.apply_diagonal_gauge"):
        _, dinv = _safe_diag_inv(scale, x.device, eps)
        fac = dinv if inverse else scale.to(device=x.device, dtype=torch.float32)
        if fac.ndim == 1:
            sh = [1] * x.ndim
            sh[nd] = int(x.shape[nd])
            fac = fac.reshape(sh)
        return (x.float() * fac).to(x.dtype).contiguous()


def absorb_diagonal_gauge_into_linear_weight(
    weight: torch.Tensor, scale: torch.Tensor, *, side: str = "in", bias: torch.Tensor | None = None, eps: float = _DIAG_EPS
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim < 2 or side not in ("in", "out", "both") or scale.ndim != 1:
        raise ValueError("Invalid arguments to absorb_diagonal_gauge_into_linear_weight")
    out_f, in_f, slen = int(weight.shape[-2]), int(weight.shape[-1]), int(scale.shape[0])
    if (side in ("in", "both") and slen != in_f) or (side in ("out", "both") and slen != out_f):
        raise ValueError("Scale length mismatch")
    with _allow_frontend("ortho_weight_absorb.absorb_diagonal_linear"):
        w = weight.float()
        ds, di = _safe_diag_inv(scale, w.device, eps)
        if side in ("in", "both"):
            w = w * ds.reshape((1,) * (w.ndim - 1) + (in_f,))
        if side in ("out", "both"):
            w = w * di.reshape((1,) * (w.ndim - 2) + (out_f, 1))
        w_out = w.to(weight.dtype).contiguous()
        if bias is None:
            return w_out
        if int(bias.shape[-1]) != out_f:
            raise ValueError("Bias dimension mismatch")
        if side in ("out", "both"):
            b_out = (bias.float() * di.to(device=bias.device).reshape((1,) * (bias.ndim - 1) + (out_f,))).to(bias.dtype).contiguous()
        else:
            b_out = bias.clone().contiguous()
        return w_out, b_out


def absorb_diagonal_gauge_into_norm_and_linear(
    norm_weight: torch.Tensor, linear_weight: torch.Tensor, scale: torch.Tensor, *, eps: float = _DIAG_EPS
) -> tuple[torch.Tensor, torch.Tensor]:
    in_f = int(linear_weight.shape[-1])
    if norm_weight.ndim != 1 or linear_weight.ndim < 2 or scale.ndim != 1 or int(norm_weight.shape[0]) != in_f or int(scale.shape[0]) != in_f:
        raise ValueError("Dimension mismatch in absorb_diagonal_gauge_into_norm_and_linear")
    with _allow_frontend("ortho_weight_absorb.absorb_diagonal_norm_linear"):
        ds, di = _safe_diag_inv(scale, linear_weight.device, eps)
        g_out = (norm_weight.float() * di.to(device=norm_weight.device)).to(norm_weight.dtype).contiguous()
        w_out = (linear_weight.float() * ds.reshape((1,) * (linear_weight.ndim - 1) + (in_f,))).to(linear_weight.dtype).contiguous()
        return g_out, w_out


def absorb_diagonal_gauge_into_qk(w_q: torch.Tensor, w_k: torch.Tensor, scale: torch.Tensor, *, eps: float = _DIAG_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    qo, ko, sl = int(w_q.shape[-2]), int(w_k.shape[-2]), int(scale.shape[0])
    if w_q.ndim < 2 or w_k.ndim < 2 or scale.ndim != 1 or sl == 0 or (qo % sl) or (ko % sl):
        raise ValueError("Invalid shapes in absorb_diagonal_gauge_into_qk")
    with _allow_frontend("ortho_weight_absorb.absorb_diagonal_qk"):
        dq, _ = _safe_diag_inv(scale, w_q.device, eps)
        _, dki = _safe_diag_inv(scale, w_k.device, eps)
        if qo != sl:
            dq = dq.repeat(qo // sl)
        if ko != sl:
            dki = dki.repeat(ko // sl)
        return (
            (w_q.float() * dq.reshape((1,) * (w_q.ndim - 2) + (qo, 1))).to(w_q.dtype).contiguous(),
            (w_k.float() * dki.reshape((1,) * (w_k.ndim - 2) + (ko, 1))).to(w_k.dtype).contiguous(),
        )


def compute_smoothquant_gauge(
    act_absmax: torch.Tensor, weight_absmax: torch.Tensor, *, alpha: float = 0.5, po2: bool = False,
    eps: float = 1e-5, min_scale: float = 1e-5, max_scale: float = 1e5,
) -> torch.Tensor:
    if act_absmax.shape != weight_absmax.shape or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError("Invalid arguments to compute_smoothquant_gauge")
    with _allow_frontend("ortho_weight_absorb.compute_smoothquant_gauge"):
        a = act_absmax.float().abs().clamp(min=float(eps))
        w = weight_absmax.to(device=a.device, dtype=torch.float32).abs().clamp(min=float(eps))
        s = (a.pow(float(alpha)) / w.pow(1.0 - float(alpha))).clamp(min=float(min_scale), max=float(max_scale))
        return (torch.pow(2.0, torch.round(torch.log2(s))) if po2 else s).contiguous()


__all__ = [
    "OrthoAbsorptionReport", "ResidualLayerOrthoSpec",
    "absorb_diagonal_gauge_into_linear_weight", "absorb_diagonal_gauge_into_norm_and_linear",
    "absorb_diagonal_gauge_into_qk", "absorb_fwht64_into_linear_weight", "apply_diagonal_gauge",
    "compute_smoothquant_gauge", "fwht64_blocks", "materialize_ortho_absorption_plan",
    "pass_absorb_graph_fwht64", "pass_absorb_residual_fwht64", "rotate_bias_fwht64",
]
