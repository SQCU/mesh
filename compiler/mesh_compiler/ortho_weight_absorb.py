# SPDX-License-Identifier: Apache-2.0
"""Offline Orthogonal (FWHT-64) Weight & RMSNorm Absorption Pass.

Transforms residual-stream weights offline so the residual stream remains in the
block-64 Walsh-Hadamard basis across Transformer/MLP layers and inter-rank TP
AllReduces without any runtime FWHT / inverse-FWHT inside the residual loop:

  - ``embed' = embed @ H^T`` (each embedding vector ``e_i`` becomes ``H e_i``)
  - Scale-free RMSNorm commutes with orthogonal ``H`` (``||H x||_2 = ||x||_2``),
    so ``gamma`` is absorbed into input projections:
      ``W_in' = (W_in * diag(gamma)) @ H^T``  =>  ``W_in' (H x_hat) = W_in (gamma * x_hat)``
  - Output projections emit directly into Hadamard basis:
      ``W_out' = H @ W_out``, ``b_out' = H @ b_out``  =>  ``W_out' z + b_out' = H (W_out z + b_out)``
  - Inter-rank TP AllReduce sums linear outputs directly in Hadamard basis:
      ``sum_r (H y_r) = H (sum_r y_r)`` (zero runtime transforms!)
  - Final RMSNorm ``gamma_final`` + ``lm_head`` absorb the inverse rotation:
      ``W_lm' = (W_lm * diag(gamma_final)) @ H^T``  =>  exact unrotated logits!

Pure PyTorch tensor operations only (zero ``numpy`` imports).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

try:
    from .eager_guard import allow_compiler_frontend as _allow_frontend
except ImportError:  # pragma: no cover - standalone usage
    def _allow_frontend(_reason: str = "ortho_weight_absorb"):
        return nullcontext()


_FWHT_BLOCK = 64
_FWHT_INV_SQRT = 0.125  # 1 / sqrt(64)


def fwht64_blocks(x: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
    """Exact normalized block-64 Walsh-Hadamard transform along ``dim``.

    Satisfies ``H_64^T = H_64 = H_64^{-1}`` with normalization ``1 / sqrt(64) = 1/8``.
    Computes the 6-stage butterfly in FP32 and returns a tensor of ``x.dtype``.
    """
    if x.ndim == 0:
        raise ValueError("fwht64_blocks requires a tensor with at least 1 dimension")
    norm_dim = dim if dim >= 0 else x.ndim + dim
    if norm_dim < 0 or norm_dim >= x.ndim:
        raise ValueError(f"dim={dim} out of range for tensor with ndim={x.ndim}")
    extent = int(x.shape[norm_dim])
    if extent == 0 or (extent % _FWHT_BLOCK) != 0:
        raise ValueError(
            f"fwht64_blocks requires dimension {dim} (size {extent}) "
            f"to be a positive multiple of {_FWHT_BLOCK}"
        )

    with _allow_frontend("ortho_weight_absorb.fwht64_blocks"):
        moved = x if norm_dim == x.ndim - 1 else x.movedim(norm_dim, -1)
        orig_moved_shape = moved.shape
        h = moved.reshape(*orig_moved_shape[:-1], extent // _FWHT_BLOCK, _FWHT_BLOCK).float()
        step = 1
        while step < _FWHT_BLOCK:
            h = h.reshape(*h.shape[:-1], _FWHT_BLOCK // (2 * step), 2, step)
            a = h[..., 0, :]
            b = h[..., 1, :]
            h = torch.stack((a + b, a - b), dim=-2).reshape(
                *orig_moved_shape[:-1], extent // _FWHT_BLOCK, _FWHT_BLOCK
            )
            step *= 2
        out = (h * _FWHT_INV_SQRT).reshape(orig_moved_shape).to(x.dtype)
        if norm_dim != x.ndim - 1:
            out = out.movedim(-1, norm_dim)
        return out.contiguous()


def rotate_bias_fwht64(bias: torch.Tensor) -> torch.Tensor:
    """Rotate a 1D (or trailing-dim) output bias into Hadamard basis: ``b' = H @ b``."""
    return fwht64_blocks(bias, dim=-1)


def absorb_fwht64_into_linear_weight(
    weight: torch.Tensor,
    *,
    side: str = "in",
    norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Offline-absorb block-64 FWHT and optional RMSNorm scale into a linear weight.

    Assumes PyTorch linear convention ``y = x @ W^T`` where ``W`` has shape
    ``(..., out_features, in_features)``.

    Args:
        weight: Linear weight tensor with ``ndim >= 2``.
        side: Which side(s) of ``W`` are in the Hadamard basis:
            - ``"in"``:   ``W' = (W @ diag(gamma)) @ H^T`` so ``W' (H x) = W (gamma * x)``.
            - ``"out"``:  ``W' = H @ W`` so ``W' x = H (W x)``.
            - ``"both"``: ``W' = H @ (W @ diag(gamma)) @ H^T`` so
              ``W' (H x) = H (W (gamma * x))``.
        norm_weight: Optional 1D RMSNorm scale ``gamma`` of length ``in_features``
            to absorb into columns of ``W`` (valid for ``side`` in ``("in", "both")``).

    Returns:
        Offline-transformed weight tensor with the same shape, dtype, and device
        as ``weight``.
    """
    if weight.ndim < 2:
        raise ValueError(
            f"absorb_fwht64_into_linear_weight requires ndim >= 2, got shape={tuple(weight.shape)}"
        )
    if side not in ("in", "out", "both"):
        raise ValueError(f"side must be 'in', 'out', or 'both', got {side!r}")
    if norm_weight is not None and side == "out":
        raise ValueError("norm_weight can only be absorbed when side is 'in' or 'both'")

    with _allow_frontend("ortho_weight_absorb.absorb_linear"):
        w = weight.float()
        if norm_weight is not None:
            if norm_weight.ndim != 1 or norm_weight.shape[0] != w.shape[-1]:
                raise ValueError(
                    f"norm_weight must be 1D of length {w.shape[-1]}, "
                    f"got shape={tuple(norm_weight.shape)}"
                )
            scale_shape = (1,) * (w.ndim - 1) + (w.shape[-1],)
            w = w * norm_weight.to(device=w.device, dtype=torch.float32).reshape(scale_shape)

        # Since H_64 is symmetric orthogonal (H^T = H), right-multiplying by H^T acts
        # along dim=-1 (in_features), and left-multiplying by H acts along dim=-2 (out_features).
        if side in ("in", "both"):
            w = fwht64_blocks(w, dim=-1)
        if side in ("out", "both"):
            w = fwht64_blocks(w, dim=-2)

        return w.to(weight.dtype).contiguous()


@dataclass(frozen=True)
class ResidualLayerOrthoSpec:
    """Offline FWHT-64 absorption specification for one residual sub-block or layer.

    All keys reference entries in the ``weights`` mapping passed to
    ``pass_absorb_residual_fwht64``.
    """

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
    """Summary of offline FWHT-64 weight & norm absorption."""

    layers_processed: int
    transformed_weight_keys: tuple[str, ...]
    transformed_bias_keys: tuple[str, ...]
    absorbed_norm_keys: tuple[str, ...]
    runtime_fwht_ops_before: int
    runtime_fwht_ops_after: int
    eliminated_runtime_fwhts: int
    residual_basis: str = "fwht64"


def _require_key(weights: Mapping[str, torch.Tensor], key: str, role: str) -> torch.Tensor:
    if key not in weights:
        raise KeyError(f"Missing {role} tensor key {key!r} in weights dict")
    return weights[key]


def pass_absorb_residual_fwht64(
    weights: Mapping[str, torch.Tensor],
    layer_specs: Sequence[ResidualLayerOrthoSpec],
    *,
    embed_weight_key: str | None = None,
    lm_head_weight_key: str | None = None,
    final_norm_weight_key: str | None = None,
) -> tuple[dict[str, torch.Tensor], OrthoAbsorptionReport]:
    """Offline-absorb block-64 FWHT and RMSNorm scales across a residual stack.

    Keeps the residual stream permanently in the Hadamard basis across every
    layer and inter-rank TP AllReduce, eliminating all runtime FWHT / inverse-FWHT
    calls inside the residual loop while preserving exact mathematical equivalence.

    Embedding and LM-head keys may be supplied either via top-level keyword
    arguments or on any ``ResidualLayerOrthoSpec`` entry.

    Args:
        weights: Mapping from parameter names to PyTorch tensors (not mutated).
        layer_specs: Ordered residual layer specifications.
        embed_weight_key: Optional input embedding table ``[V, D]`` rotated along
            ``dim=-1`` so ``embed_out = H @ embed_row``.
        lm_head_weight_key: Optional final projection ``[V, D]`` transformed via
            ``W_lm' = (W_lm * diag(gamma_final)) @ H^T``.
        final_norm_weight_key: Optional final RMSNorm weight ``gamma_final``
            absorbed into ``lm_head_weight_key`` and replaced by ones.

    Returns:
        ``(absorbed_weights, report)`` where ``absorbed_weights`` is a new dict
        containing transformed copies of all affected tensors.
    """
    out: dict[str, torch.Tensor] = dict(weights)
    transformed_weights: list[str] = []
    transformed_biases: list[str] = []
    absorbed_norms: list[str] = []
    transformed_weight_set: set[str] = set()

    # Resolve optional embed / lm_head / final_norm from either kwargs or specs.
    eff_embed = embed_weight_key
    eff_lm_head = lm_head_weight_key
    eff_final_norm = final_norm_weight_key
    for spec in layer_specs:
        if eff_embed is None and spec.embed_weight_key is not None:
            eff_embed = spec.embed_weight_key
        if eff_lm_head is None and spec.lm_head_weight_key is not None:
            eff_lm_head = spec.lm_head_weight_key
        if eff_final_norm is None and spec.final_norm_weight_key is not None:
            eff_final_norm = spec.final_norm_weight_key

    # 1. Input embedding table: rotate each token embedding into Hadamard basis.
    if eff_embed is not None:
        emb = _require_key(out, eff_embed, "embed_weight")
        out[eff_embed] = fwht64_blocks(emb, dim=-1)
        transformed_weights.append(eff_embed)
        transformed_weight_set.add(eff_embed)

    # 2. Per-layer residual stream absorption:
    #    W_in'  = (W_in * diag(gamma)) @ H^T
    #    W_out' = H @ W_out,   b_out' = H @ b_out
    #    W_both' = H @ (W_both * diag(gamma)) @ H^T,  b_both' = H @ b_both
    #    gamma' = 1
    runtime_before = 0
    for spec in layer_specs:
        gamma: torch.Tensor | None = None
        if spec.norm_weight_key is not None:
            gamma = _require_key(out, spec.norm_weight_key, f"{spec.layer_name}.norm_weight")

        for wk in spec.in_weight_keys:
            w = _require_key(out, wk, f"{spec.layer_name}.in_weight")
            out[wk] = absorb_fwht64_into_linear_weight(w, side="in", norm_weight=gamma)
            if wk not in transformed_weight_set:
                transformed_weights.append(wk)
                transformed_weight_set.add(wk)

        for wk in spec.both_weight_keys:
            w = _require_key(out, wk, f"{spec.layer_name}.both_weight")
            out[wk] = absorb_fwht64_into_linear_weight(w, side="both", norm_weight=gamma)
            if wk not in transformed_weight_set:
                transformed_weights.append(wk)
                transformed_weight_set.add(wk)

        for wk in spec.out_weight_keys:
            w = _require_key(out, wk, f"{spec.layer_name}.out_weight")
            out[wk] = absorb_fwht64_into_linear_weight(w, side="out")
            if wk not in transformed_weight_set:
                transformed_weights.append(wk)
                transformed_weight_set.add(wk)

        for bk in (*spec.out_bias_keys, *spec.both_bias_keys):
            b = _require_key(out, bk, f"{spec.layer_name}.out_bias")
            out[bk] = rotate_bias_fwht64(b)
            transformed_biases.append(bk)

        if spec.norm_weight_key is not None and gamma is not None:
            out[spec.norm_weight_key] = torch.ones_like(gamma)
            absorbed_norms.append(spec.norm_weight_key)

        if spec.has_tp_allreduce:
            # Unabsorbed Hadamard-wire AllReduce requires 1 encode FWHT + 1 decode iFWHT.
            runtime_before += 2

    # 3. Final RMSNorm + LM head: absorb gamma_final and inverse Hadamard rotation.
    if eff_lm_head is not None:
        gamma_final: torch.Tensor | None = None
        if eff_final_norm is not None:
            gamma_final = _require_key(out, eff_final_norm, "final_norm_weight")
        if eff_lm_head == eff_embed:
            # Tied embedding/head: embedding is already E @ H^T. If gamma_final is
            # present, untying is required to absorb non-unit gamma_final cleanly.
            if gamma_final is not None:
                raw_embed = weights[eff_embed]
                out[eff_lm_head] = absorb_fwht64_into_linear_weight(
                    raw_embed, side="in", norm_weight=gamma_final
                )
                out[eff_final_norm] = torch.ones_like(gamma_final)
                absorbed_norms.append(eff_final_norm)
        else:
            w_lm = _require_key(out, eff_lm_head, "lm_head_weight")
            out[eff_lm_head] = absorb_fwht64_into_linear_weight(
                w_lm, side="in", norm_weight=gamma_final
            )
            if eff_lm_head not in transformed_weight_set:
                transformed_weights.append(eff_lm_head)
                transformed_weight_set.add(eff_lm_head)
            if eff_final_norm is not None and gamma_final is not None:
                out[eff_final_norm] = torch.ones_like(gamma_final)
                absorbed_norms.append(eff_final_norm)

    report = OrthoAbsorptionReport(
        layers_processed=len(layer_specs),
        transformed_weight_keys=tuple(transformed_weights),
        transformed_bias_keys=tuple(transformed_biases),
        absorbed_norm_keys=tuple(absorbed_norms),
        runtime_fwht_ops_before=runtime_before,
        runtime_fwht_ops_after=0,
        eliminated_runtime_fwhts=runtime_before,
        residual_basis="fwht64",
    )
    return out, report


__all__ = [
    "OrthoAbsorptionReport",
    "ResidualLayerOrthoSpec",
    "absorb_fwht64_into_linear_weight",
    "fwht64_blocks",
    "pass_absorb_residual_fwht64",
    "rotate_bias_fwht64",
]
