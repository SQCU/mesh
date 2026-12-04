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
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import torch

from .basis_gauge_types import check_tile_transfer_edge
from .bisim_rewrites import (
    HadamardLayerDecision,
    HadamardResidualIsland,
    discover_hadamard_absorbable_layers,
)
from .codec_algebra import (
    ATOM_WIRE_BF16,
    CodecExpr,
    DiagonalGauge,
    OrthoWrap,
    is_homomorphic_for_monoid,
)
from .codec_registry import EquivalenceWitness, RAD_FWHT64_BASIS
from .tile_monoid_ir import TileTransferEdge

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


@dataclass(frozen=True)
class HadamardIslandReport:
    """End-to-end report from ``pass_optimize_hadamard_islands``."""

    islands: tuple[HadamardResidualIsland, ...]
    layer_decisions: tuple[HadamardLayerDecision, ...]
    absorption_reports: tuple[OrthoAbsorptionReport, ...]
    selected_layer_indices: tuple[int, ...]
    selected_codec: str
    baseline_cost_us: float
    optimized_cost_us: float
    estimated_latency_gain_us: float
    rewritten_edge_ids: tuple[str, ...]
    refused_edge_ids: tuple[str, ...]
    refusal_reasons: tuple[tuple[str, str], ...]
    witnesses: tuple[EquivalenceWitness, ...]


def _match_edge_layer_index(
    edge: TileTransferEdge,
    layer_specs: Sequence[ResidualLayerOrthoSpec],
) -> int | None:
    candidates = sorted(
        (
            (idx, spec.layer_name)
            for idx, spec in enumerate(layer_specs)
            if spec.layer_name
        ),
        key=lambda kv: len(kv[1]),
        reverse=True,
    )
    haystacks = (edge.edge_id, edge.hop_parent_id)
    for idx, lname in candidates:
        for h in haystacks:
            if h and lname in h:
                return idx
    return None


def pass_optimize_hadamard_islands(
    weights: Mapping[str, torch.Tensor],
    layer_specs: Sequence[ResidualLayerOrthoSpec],
    tile_transfer_edges: Sequence[TileTransferEdge],
    fabric_or_mesh: Any,
    *,
    codec_exprs: Mapping[str, CodecExpr] | None = None,
    logical_bytes: float | None = None,
    max_kl_budget: float | None = None,
    embed_weight_key: str | None = None,
    lm_head_weight_key: str | None = None,
    final_norm_weight_key: str | None = None,
) -> tuple[dict[str, torch.Tensor], tuple[TileTransferEdge, ...], HadamardIslandReport]:
    """End-to-end Hadamard residual island discovery, weight absorption, and edge rewriting.

    1. Calls ``bisim_rewrites.discover_hadamard_absorbable_layers(...)`` to discover
       maximal contiguous Hadamard-invariant residual islands with strict fabric
       latency wins under ``FabricCodecCostModel`` and ``max_kl_budget``.
    2. Calls ``pass_absorb_residual_fwht64(...)`` to physically pre-rotate static
       weights ``W_in' = (W_in * diag(gamma)) @ H^T`` and ``W_out' = H @ W_out``
       for every selected island.
    3. Rewrites every enclosed homomorphic ``TileTransferEdge`` (``c0_add``,
       ``c1_online_softmax``, scalar-gain ``c2_affine_scan``) to set
       ``skip_encode_fwht=True, skip_decode_fwht=True``, while **strictly refusing**
       non-homomorphic edges (diagonal-gain ``c2_affine_scan``, ``c2_matrix_scan``,
       ``c0_max``, ``c0_min``) via ``codec_algebra.is_homomorphic_for_monoid``.
    """
    if logical_bytes is None:
        if tile_transfer_edges:
            eff_logical_bytes = float(
                max(max(1, int(e.num_rows) * int(e.row_elems) * 2) for e in tile_transfer_edges)
            )
        else:
            eff_logical_bytes = 1024.0 * 1024.0
    else:
        eff_logical_bytes = float(logical_bytes)

    discovery = discover_hadamard_absorbable_layers(
        layer_specs,
        fabric_or_mesh,
        codec_exprs=codec_exprs,
        logical_bytes=eff_logical_bytes,
        max_kl_budget=max_kl_budget,
    )

    cur_weights: dict[str, torch.Tensor] = dict(weights)
    absorption_reports: list[OrthoAbsorptionReport] = []
    n_layers = len(layer_specs)

    for island in discovery.islands:
        island_specs = [layer_specs[i] for i in island.layer_indices]
        isl_embed = embed_weight_key if (0 in island.layer_indices) else None
        isl_lm = lm_head_weight_key if ((n_layers - 1) in island.layer_indices) else None
        isl_final_norm = (
            final_norm_weight_key if ((n_layers - 1) in island.layer_indices) else None
        )
        cur_weights, abs_report = pass_absorb_residual_fwht64(
            cur_weights,
            island_specs,
            embed_weight_key=isl_embed,
            lm_head_weight_key=isl_lm,
            final_norm_weight_key=isl_final_norm,
        )
        absorption_reports.append(abs_report)

    selected_layer_set = set(discovery.absorbable_layer_indices)
    has_any_island = len(discovery.islands) > 0
    ortho_probe = OrthoWrap(RAD_FWHT64_BASIS, ATOM_WIRE_BF16)

    rewritten_edges: list[TileTransferEdge] = []
    rewritten_ids: list[str] = []
    refused_ids: list[str] = []
    refusal_reasons: list[tuple[str, str]] = []

    for edge in tile_transfer_edges:
        matched_idx = _match_edge_layer_index(edge, layer_specs)
        enclosed = (
            (matched_idx in selected_layer_set)
            if matched_idx is not None
            else has_any_island
        )
        if not enclosed:
            rewritten_edges.append(edge)
            continue

        mk = str(edge.monoid_kind).strip().lower()
        gain_mode = str(edge.scan_gain_mode).strip().lower()
        block_scalar_gain = bool(edge.is_block_scalar_gain) and gain_mode not in (
            "diag",
            "diagonal",
            "per_channel",
            "vector",
            "matrix_wy",
            "matrix",
        )
        homomorphic = is_homomorphic_for_monoid(
            ortho_probe, mk, block_scalar_gain=block_scalar_gain
        )
        if homomorphic:
            new_edge = replace(
                edge,
                src_basis="had64",
                dst_basis="had64",
                skip_encode_fwht=True,
                skip_decode_fwht=True,
            )
            check_tile_transfer_edge(new_edge)
            rewritten_edges.append(new_edge)
            rewritten_ids.append(edge.edge_id)
        else:
            new_edge = replace(
                edge,
                dst_basis="identity",
                skip_encode_fwht=False,
                skip_decode_fwht=False,
            )
            check_tile_transfer_edge(new_edge)
            rewritten_edges.append(new_edge)
            refused_ids.append(edge.edge_id)
            refusal_reasons.append(
                (
                    edge.edge_id,
                    f"non_homomorphic:{mk}:block_scalar_gain={block_scalar_gain}:scan_gain_mode={gain_mode}",
                )
            )

    report = HadamardIslandReport(
        islands=discovery.islands,
        layer_decisions=discovery.layer_decisions,
        absorption_reports=tuple(absorption_reports),
        selected_layer_indices=discovery.absorbable_layer_indices,
        selected_codec=discovery.selected_codec,
        baseline_cost_us=discovery.total_baseline_cost_us,
        optimized_cost_us=discovery.total_optimized_cost_us,
        estimated_latency_gain_us=discovery.total_latency_gain_us,
        rewritten_edge_ids=tuple(rewritten_ids),
        refused_edge_ids=tuple(refused_ids),
        refusal_reasons=tuple(refusal_reasons),
        witnesses=discovery.witnesses,
    )
    return cur_weights, tuple(rewritten_edges), report


# ============================================================================
# First-Class DiagonalGauge (SmoothQuant / AWQ / Po2-FP8) Equivalence & Absorption
# ============================================================================

_DIAG_GAUGE_DEFAULT_EPS = 1e-12
_DIAG_GAUGE_NONLINEAR_ORDER_MONOIDS: frozenset[str] = frozenset(
    {"c0_max", "max", "c0_min", "min"}
)
_DIAG_GAUGE_MATRIX_SCAN_MONOIDS: frozenset[str] = frozenset(
    {"c2_matrix_scan", "matrix_scan"}
)


def _safe_diagonal_scale_and_inv(
    scale: torch.Tensor,
    *,
    device: torch.device,
    eps: float = _DIAG_GAUGE_DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 ``(d_safe, d_inv)`` guarding zero/near-zero entries safely."""
    s = scale.to(device=device, dtype=torch.float32)
    eps_val = float(eps)
    abs_s = s.abs()
    fallback = torch.where(s < 0, torch.full_like(s, -eps_val), torch.full_like(s, eps_val))
    d_safe = torch.where(abs_s < eps_val, fallback, s)
    d_inv = torch.reciprocal(d_safe)
    return d_safe, d_inv


def apply_diagonal_gauge(
    x: torch.Tensor,
    scale: torch.Tensor,
    *,
    inverse: bool = False,
    dim: int = -1,
    eps: float = _DIAG_GAUGE_DEFAULT_EPS,
) -> torch.Tensor:
    """Apply diagonal gauge ``D x`` (``inverse=False``) or ``D^{-1} x`` (``inverse=True``).

    Safely guards zero / near-zero entries in ``scale`` when inverting so
    ``D^{-1} x`` never produces ``inf`` or ``nan``.
    """
    if x.ndim == 0:
        raise ValueError("apply_diagonal_gauge requires a tensor with at least 1 dimension")
    norm_dim = dim if dim >= 0 else x.ndim + dim
    if norm_dim < 0 or norm_dim >= x.ndim:
        raise ValueError(f"dim={dim} out of range for tensor with ndim={x.ndim}")
    extent = int(x.shape[norm_dim])
    if scale.ndim not in (0, 1):
        raise ValueError(
            f"apply_diagonal_gauge requires 1D (or scalar) scale, got shape={tuple(scale.shape)}"
        )
    if scale.ndim == 1 and int(scale.shape[0]) != extent:
        raise ValueError(
            f"scale length {int(scale.shape[0])} does not match x.shape[{dim}]={extent}"
        )

    with _allow_frontend("ortho_weight_absorb.apply_diagonal_gauge"):
        d_safe, d_inv = _safe_diagonal_scale_and_inv(scale, device=x.device, eps=eps)
        factor = d_inv if inverse else scale.to(device=x.device, dtype=torch.float32)
        if factor.ndim == 1:
            view_shape = [1] * x.ndim
            view_shape[norm_dim] = extent
            factor = factor.reshape(view_shape)
        out = (x.float() * factor).to(x.dtype)
        return out.contiguous()


def absorb_diagonal_gauge_into_linear_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    side: str = "in",
    bias: torch.Tensor | None = None,
    eps: float = _DIAG_GAUGE_DEFAULT_EPS,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Offline-absorb a diagonal gauge ``D = diag(d)`` into a linear weight (and optional bias).

    Assumes PyTorch linear convention ``y = x @ W^T (+ b)`` where ``W`` has shape
    ``(..., out_features, in_features)``:
      - ``side="in"``:   ``W' = W diag(d)`` so ``W' (D^{-1} x) = W x``.
      - ``side="out"``:  ``W' = diag(d^{-1}) W`` (and ``b' = d^{-1} * b``) so
        ``D (W' x + b') = W x + b``.
      - ``side="both"``: ``W' = diag(d^{-1}) W diag(d)`` (and ``b' = d^{-1} * b``)
        so ``D (W' (D^{-1} x) + b') = W x + b``.

    Returns ``w_prime`` when ``bias is None``, or ``(w_prime, b_prime)`` otherwise.
    """
    if weight.ndim < 2:
        raise ValueError(
            f"absorb_diagonal_gauge_into_linear_weight requires ndim >= 2, "
            f"got shape={tuple(weight.shape)}"
        )
    if side not in ("in", "out", "both"):
        raise ValueError(f"side must be 'in', 'out', or 'both', got {side!r}")
    if scale.ndim != 1:
        raise ValueError(
            f"scale must be 1D, got shape={tuple(scale.shape)}"
        )

    out_features = int(weight.shape[-2])
    in_features = int(weight.shape[-1])
    s_len = int(scale.shape[0])
    if side in ("in", "both") and s_len != in_features:
        raise ValueError(
            f"scale length {s_len} does not match in_features={in_features} for side={side!r}"
        )
    if side in ("out", "both") and s_len != out_features:
        raise ValueError(
            f"scale length {s_len} does not match out_features={out_features} for side={side!r}"
        )

    with _allow_frontend("ortho_weight_absorb.absorb_diagonal_linear"):
        w = weight.float()
        d_safe, d_inv = _safe_diagonal_scale_and_inv(scale, device=w.device, eps=eps)

        if side in ("in", "both"):
            in_shape = (1,) * (w.ndim - 1) + (in_features,)
            w = w * d_safe.reshape(in_shape)
        if side in ("out", "both"):
            out_shape = (1,) * (w.ndim - 2) + (out_features, 1)
            w = w * d_inv.reshape(out_shape)

        w_out = w.to(weight.dtype).contiguous()
        if bias is None:
            return w_out

        if int(bias.shape[-1]) != out_features:
            raise ValueError(
                f"bias last dim {int(bias.shape[-1])} does not match out_features={out_features}"
            )
        if side in ("out", "both"):
            b_inv = d_inv.to(device=bias.device)
            b_shape = (1,) * (bias.ndim - 1) + (out_features,)
            b_out = (bias.float() * b_inv.reshape(b_shape)).to(bias.dtype).contiguous()
        else:
            b_out = bias.clone().contiguous()
        return w_out, b_out


def absorb_diagonal_gauge_into_norm_and_linear(
    norm_weight: torch.Tensor,
    linear_weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    eps: float = _DIAG_GAUGE_DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absorb SmoothQuant/Po2 gauge into RMSNorm ``gamma`` and downstream linear ``W``.

    Computes ``gamma' = gamma * d^{-1}`` and ``W' = W diag(d)`` so that
    ``W' (RMSNorm(x) * gamma') == W (RMSNorm(x) * gamma)`` with zero runtime cost.
    """
    if norm_weight.ndim != 1:
        raise ValueError(f"norm_weight must be 1D, got shape={tuple(norm_weight.shape)}")
    if linear_weight.ndim < 2:
        raise ValueError(
            f"linear_weight must have ndim >= 2, got shape={tuple(linear_weight.shape)}"
        )
    if scale.ndim != 1:
        raise ValueError(f"scale must be 1D, got shape={tuple(scale.shape)}")

    in_features = int(linear_weight.shape[-1])
    if int(norm_weight.shape[0]) != in_features or int(scale.shape[0]) != in_features:
        raise ValueError(
            f"Dimension mismatch: norm_weight={int(norm_weight.shape[0])}, "
            f"linear_weight.in_features={in_features}, scale={int(scale.shape[0])}"
        )

    with _allow_frontend("ortho_weight_absorb.absorb_diagonal_norm_linear"):
        d_safe, d_inv = _safe_diagonal_scale_and_inv(
            scale, device=linear_weight.device, eps=eps
        )
        gamma_prime = (
            norm_weight.float() * d_inv.to(device=norm_weight.device)
        ).to(norm_weight.dtype).contiguous()
        in_shape = (1,) * (linear_weight.ndim - 1) + (in_features,)
        w_prime = (
            linear_weight.float() * d_safe.reshape(in_shape)
        ).to(linear_weight.dtype).contiguous()
        return gamma_prime, w_prime


def absorb_diagonal_gauge_into_qk(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    scale: torch.Tensor,
    *,
    eps: float = _DIAG_GAUGE_DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absorb diagonal gauge into Q/K projections preserving ``(Q D)(D^{-1} K)^T = Q K^T``.

    Computes ``W_q' = diag(d) W_q`` and ``W_k' = diag(d^{-1}) W_k``. Supports both
    full-output ``scale`` (length ``out_features``) and per-head ``scale`` (length
    ``head_dim`` dividing both ``w_q.shape[-2]`` and ``w_k.shape[-2]``, e.g. GQA).
    """
    if w_q.ndim < 2 or w_k.ndim < 2:
        raise ValueError(
            f"w_q and w_k must have ndim >= 2, got {tuple(w_q.shape)} and {tuple(w_k.shape)}"
        )
    if scale.ndim != 1:
        raise ValueError(f"scale must be 1D, got shape={tuple(scale.shape)}")

    q_out = int(w_q.shape[-2])
    k_out = int(w_k.shape[-2])
    s_len = int(scale.shape[0])
    if s_len == 0 or (q_out % s_len) != 0 or (k_out % s_len) != 0:
        raise ValueError(
            f"scale length {s_len} must divide w_q.shape[-2]={q_out} and w_k.shape[-2]={k_out}"
        )

    with _allow_frontend("ortho_weight_absorb.absorb_diagonal_qk"):
        d_q, _ = _safe_diagonal_scale_and_inv(scale, device=w_q.device, eps=eps)
        _, d_k_inv = _safe_diagonal_scale_and_inv(scale, device=w_k.device, eps=eps)
        if q_out != s_len:
            d_q = d_q.repeat(q_out // s_len)
        if k_out != s_len:
            d_k_inv = d_k_inv.repeat(k_out // s_len)

        q_shape = (1,) * (w_q.ndim - 2) + (q_out, 1)
        k_shape = (1,) * (w_k.ndim - 2) + (k_out, 1)
        w_q_prime = (w_q.float() * d_q.reshape(q_shape)).to(w_q.dtype).contiguous()
        w_k_prime = (w_k.float() * d_k_inv.reshape(k_shape)).to(w_k.dtype).contiguous()
        return w_q_prime, w_k_prime


def compute_smoothquant_gauge(
    act_absmax: torch.Tensor,
    weight_absmax: torch.Tensor,
    *,
    alpha: float = 0.5,
    po2: bool = False,
    eps: float = 1e-5,
    min_scale: float = 1e-5,
    max_scale: float = 1e5,
) -> torch.Tensor:
    """Compute SmoothQuant / power-of-2 FP8 diagonal gauge ``d_j = max(|X_j|)^a / max(|W_j|)^{1-a}``."""
    if act_absmax.shape != weight_absmax.shape:
        raise ValueError(
            f"act_absmax shape {tuple(act_absmax.shape)} != "
            f"weight_absmax shape {tuple(weight_absmax.shape)}"
        )
    a_val = float(alpha)
    if not (0.0 <= a_val <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    with _allow_frontend("ortho_weight_absorb.compute_smoothquant_gauge"):
        a = act_absmax.float().abs().clamp(min=float(eps))
        w = weight_absmax.to(device=a.device, dtype=torch.float32).abs().clamp(min=float(eps))
        scale = a.pow(a_val) / w.pow(1.0 - a_val)
        scale = scale.clamp(min=float(min_scale), max=float(max_scale))
        if po2:
            scale = torch.pow(2.0, torch.round(torch.log2(scale)))
        return scale.contiguous()


@dataclass(frozen=True)
class DiagonalGaugeLayerSpec:
    """Offline DiagonalGauge absorption spec for one layer (norm + linear + QK)."""

    layer_name: str
    norm_weight_key: str | None = None
    in_weight_keys: tuple[str, ...] = ()
    out_weight_keys: tuple[str, ...] = ()
    out_bias_keys: tuple[str, ...] = ()
    both_weight_keys: tuple[str, ...] = ()
    both_bias_keys: tuple[str, ...] = ()
    qk_pairs: tuple[tuple[str, str], ...] = ()
    gauge_key: str | None = None
    qk_gauge_key: str | None = None
    out_gauge_key: str | None = None


@dataclass(frozen=True)
class DiagonalGaugeReport:
    """Summary of offline DiagonalGauge weight/norm/QK absorption & edge annotation."""

    layers_processed: int
    transformed_weight_keys: tuple[str, ...]
    transformed_bias_keys: tuple[str, ...]
    absorbed_norm_keys: tuple[str, ...]
    absorbed_qk_pairs: tuple[tuple[str, str], ...]
    commuting_edge_ids: tuple[str, ...]
    refused_edge_ids: tuple[str, ...]
    refusal_reasons: tuple[tuple[str, str], ...]
    witnesses: tuple[EquivalenceWitness, ...]
    basis: str = "diag_gauge"


def _spec_field(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, Mapping):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _match_edge_spec_index(
    edge: TileTransferEdge,
    layer_specs: Sequence[Any],
) -> int | None:
    candidates = sorted(
        (
            (idx, str(_spec_field(spec, "layer_name", "")))
            for idx, spec in enumerate(layer_specs)
            if _spec_field(spec, "layer_name", "")
        ),
        key=lambda kv: len(kv[1]),
        reverse=True,
    )
    haystacks = (edge.edge_id, edge.hop_parent_id)
    for idx, lname in candidates:
        for h in haystacks:
            if h and lname in h:
                return idx
    return None


def _is_diagonal_gauge_homomorphic_for_edge(
    edge: TileTransferEdge,
    *,
    strictly_positive: bool,
) -> tuple[bool, str]:
    """Decide whether positive/general diagonal gauge commutes with ``edge``'s monoid."""
    mk = str(edge.monoid_kind).strip().lower()
    gain_mode = str(edge.scan_gain_mode).strip().lower()

    if mk in _DIAG_GAUGE_MATRIX_SCAN_MONOIDS or gain_mode in ("matrix_wy", "matrix"):
        return False, f"non_commuting_matrix_scan:{mk}:scan_gain_mode={gain_mode}"

    if mk in _DIAG_GAUGE_NONLINEAR_ORDER_MONOIDS and not strictly_positive:
        return False, f"non_positive_gauge_for_order_monoid:{mk}"

    probe = DiagonalGauge(ATOM_WIRE_BF16, alpha=0.5, folded_into_norm=True)
    ok = is_homomorphic_for_monoid(probe, mk, block_scalar_gain=False)
    if not ok:
        return False, f"non_homomorphic_diag_gauge:{mk}:scan_gain_mode={gain_mode}"
    return True, f"diag_gauge_commutes:{mk}:scan_gain_mode={gain_mode}"


def _lookup_gauge(
    gauges: Mapping[str, torch.Tensor], *keys: str | None
) -> torch.Tensor | None:
    for k in keys:
        if k is not None and k in gauges:
            val = gauges[k]
            if val is not None:
                return val
    return None


def pass_absorb_diagonal_gauge(
    weights: Mapping[str, torch.Tensor],
    layer_specs: Sequence[Any],
    gauges: Mapping[str, torch.Tensor],
    tile_transfer_edges: Sequence[TileTransferEdge] = (),
) -> tuple[dict[str, torch.Tensor], list[Any], DiagonalGaugeReport]:
    """Offline-absorb SmoothQuant/Po2 diagonal gauges and annotate commuting transfer edges.

    Absorbs diagonal scales into RMSNorm + linear weights, standalone linear weights/biases,
    and Q/K projection pairs without mutating ``weights``. Annotates enclosed
    ``TileTransferEdge``s where the diagonal gauge commutes (``c0_add``, ``c2_affine_scan``
    even with diagonal per-channel gain, and ``c0_max``/``c0_min`` when ``d > 0`` —
    the exact algebraic dual of Hadamard ``H``) and strictly refuses non-commuting edges.
    """
    out: dict[str, torch.Tensor] = dict(weights)
    transformed_weights: list[str] = []
    transformed_weight_set: set[str] = set()
    transformed_biases: list[str] = []
    absorbed_norms: list[str] = []
    absorbed_norm_set: set[str] = set()
    absorbed_qk_pairs: list[tuple[str, str]] = []
    witnesses: list[EquivalenceWitness] = []

    layer_gauge_positive: dict[int, bool] = {}
    gauged_layer_indices: set[int] = set()
    all_gauges_positive = True

    def _record_weight(k: str) -> None:
        if k not in transformed_weight_set:
            transformed_weights.append(k)
            transformed_weight_set.add(k)

    def _check_positive(t: torch.Tensor) -> bool:
        with _allow_frontend("ortho_weight_absorb.diag_gauge_positive_check"):
            return bool(torch.all(t.float() > 0).item())

    for idx, spec in enumerate(layer_specs):
        layer_name = str(_spec_field(spec, "layer_name", f"layer_{idx}"))
        gauge_key = _spec_field(spec, "gauge_key", None) or layer_name
        qk_gauge_key = _spec_field(spec, "qk_gauge_key", None)
        out_gauge_key = _spec_field(spec, "out_gauge_key", None)

        layer_gauge = _lookup_gauge(gauges, gauge_key, layer_name)
        norm_key = _spec_field(spec, "norm_weight_key", None)
        in_keys = tuple(_spec_field(spec, "in_weight_keys", ()) or ())
        out_keys = tuple(_spec_field(spec, "out_weight_keys", ()) or ())
        out_bias_keys = tuple(_spec_field(spec, "out_bias_keys", ()) or ())
        both_keys = tuple(_spec_field(spec, "both_weight_keys", ()) or ())
        both_bias_keys = tuple(_spec_field(spec, "both_bias_keys", ()) or ())
        qk_pairs = tuple(_spec_field(spec, "qk_pairs", ()) or ())

        layer_touched = False
        layer_pos = True

        # 1. RMSNorm + input linear weights sharing the same input-channel gauge.
        if layer_gauge is not None and (norm_key is not None or in_keys):
            layer_touched = True
            layer_pos = layer_pos and _check_positive(layer_gauge)
            if norm_key is not None and in_keys:
                gamma = _require_key(out, norm_key, f"{layer_name}.norm_weight")
                first_wk = in_keys[0]
                first_w = _require_key(out, first_wk, f"{layer_name}.in_weight")
                gamma_p, first_wp = absorb_diagonal_gauge_into_norm_and_linear(
                    gamma, first_w, layer_gauge
                )
                if norm_key not in absorbed_norm_set:
                    out[norm_key] = gamma_p
                    absorbed_norms.append(norm_key)
                    absorbed_norm_set.add(norm_key)
                out[first_wk] = first_wp
                _record_weight(first_wk)
                for wk in in_keys[1:]:
                    w = _require_key(out, wk, f"{layer_name}.in_weight")
                    wp = absorb_diagonal_gauge_into_linear_weight(w, layer_gauge, side="in")
                    assert isinstance(wp, torch.Tensor)
                    out[wk] = wp
                    _record_weight(wk)
                witnesses.append(
                    EquivalenceWitness(
                        kind="weak_bisim",
                        rule=f"absorb_diag_gauge_norm_linear:{layer_name}:{norm_key}",
                        achieved_snr_db=100.0,
                        eps_kl=0.0,
                    )
                )
            elif norm_key is not None:
                gamma = _require_key(out, norm_key, f"{layer_name}.norm_weight")
                if norm_key not in absorbed_norm_set:
                    out[norm_key] = apply_diagonal_gauge(gamma, layer_gauge, inverse=True, dim=-1)
                    absorbed_norms.append(norm_key)
                    absorbed_norm_set.add(norm_key)
            else:
                for wk in in_keys:
                    w = _require_key(out, wk, f"{layer_name}.in_weight")
                    wp = absorb_diagonal_gauge_into_linear_weight(w, layer_gauge, side="in")
                    assert isinstance(wp, torch.Tensor)
                    out[wk] = wp
                    _record_weight(wk)
                witnesses.append(
                    EquivalenceWitness(
                        kind="weak_bisim",
                        rule=f"absorb_diag_gauge_in:{layer_name}",
                        achieved_snr_db=100.0,
                        eps_kl=0.0,
                    )
                )

        # 2. Output-side linear weights (+ optional matching biases).
        for o_idx, wk in enumerate(out_keys):
            g_out = _lookup_gauge(gauges, out_gauge_key, wk)
            if g_out is None:
                g_out = layer_gauge
            if g_out is None:
                continue
            layer_touched = True
            layer_pos = layer_pos and _check_positive(g_out)
            w = _require_key(out, wk, f"{layer_name}.out_weight")
            bk = out_bias_keys[o_idx] if o_idx < len(out_bias_keys) else None
            if bk is not None:
                b = _require_key(out, bk, f"{layer_name}.out_bias")
                wp, bp = absorb_diagonal_gauge_into_linear_weight(w, g_out, side="out", bias=b)
                out[wk] = wp
                out[bk] = bp
                transformed_biases.append(bk)
            else:
                wp = absorb_diagonal_gauge_into_linear_weight(w, g_out, side="out")
                assert isinstance(wp, torch.Tensor)
                out[wk] = wp
            _record_weight(wk)
            witnesses.append(
                EquivalenceWitness(
                    kind="weak_bisim",
                    rule=f"absorb_diag_gauge_out:{layer_name}:{wk}",
                    achieved_snr_db=100.0,
                    eps_kl=0.0,
                )
            )

        # 3. Both-side linear weights (+ optional matching biases).
        for b_idx, wk in enumerate(both_keys):
            g_both = _lookup_gauge(gauges, wk)
            if g_both is None:
                g_both = layer_gauge
            if g_both is None:
                continue
            layer_touched = True
            layer_pos = layer_pos and _check_positive(g_both)
            w = _require_key(out, wk, f"{layer_name}.both_weight")
            bk = both_bias_keys[b_idx] if b_idx < len(both_bias_keys) else None
            if bk is not None:
                b = _require_key(out, bk, f"{layer_name}.both_bias")
                wp, bp = absorb_diagonal_gauge_into_linear_weight(w, g_both, side="both", bias=b)
                out[wk] = wp
                out[bk] = bp
                transformed_biases.append(bk)
            else:
                wp = absorb_diagonal_gauge_into_linear_weight(w, g_both, side="both")
                assert isinstance(wp, torch.Tensor)
                out[wk] = wp
            _record_weight(wk)

        # 4. Q/K projection pairs: (Q D)(D^{-1} K)^T = Q K^T.
        for q_key, k_key in qk_pairs:
            g_qk = _lookup_gauge(gauges, qk_gauge_key, f"{layer_name}.qk", q_key)
            if g_qk is None:
                g_qk = layer_gauge
            if g_qk is None:
                continue
            layer_touched = True
            layer_pos = layer_pos and _check_positive(g_qk)
            wq = _require_key(out, q_key, f"{layer_name}.w_q")
            wk_t = _require_key(out, k_key, f"{layer_name}.w_k")
            wq_p, wk_p = absorb_diagonal_gauge_into_qk(wq, wk_t, g_qk)
            out[q_key] = wq_p
            out[k_key] = wk_p
            _record_weight(q_key)
            _record_weight(k_key)
            absorbed_qk_pairs.append((q_key, k_key))
            witnesses.append(
                EquivalenceWitness(
                    kind="weak_bisim",
                    rule=f"absorb_diag_gauge_qk:{layer_name}:{q_key}:{k_key}",
                    achieved_snr_db=100.0,
                    eps_kl=0.0,
                )
            )

        if layer_touched:
            gauged_layer_indices.add(idx)
            layer_gauge_positive[idx] = layer_pos
            all_gauges_positive = all_gauges_positive and layer_pos

    # 5. Annotate enclosed TileTransferEdges where positive diagonal gauge commutes.
    annotated_edges: list[Any] = []
    commuting_ids: list[str] = []
    refused_ids: list[str] = []
    refusal_reasons: list[tuple[str, str]] = []
    has_any_gauged = len(gauged_layer_indices) > 0

    for edge in tile_transfer_edges:
        matched_idx = _match_edge_spec_index(edge, layer_specs)
        enclosed = (
            (matched_idx in gauged_layer_indices)
            if matched_idx is not None
            else has_any_gauged
        )
        if not enclosed:
            annotated_edges.append(edge)
            continue

        strictly_positive = (
            layer_gauge_positive[matched_idx]
            if matched_idx is not None
            else all_gauges_positive
        )
        commutes, reason = _is_diagonal_gauge_homomorphic_for_edge(
            edge, strictly_positive=strictly_positive
        )
        if commutes:
            new_edge = replace(
                edge,
                src_basis="diag_gauge",
                dst_basis="diag_gauge",
            )
            check_tile_transfer_edge(new_edge, gauge_positive=strictly_positive)
            annotated_edges.append(new_edge)
            commuting_ids.append(edge.edge_id)
            witnesses.append(
                EquivalenceWitness(
                    kind="weak_bisim",
                    rule=f"diag_gauge_edge_homomorphic:{edge.edge_id}:{reason}",
                    achieved_snr_db=100.0,
                    eps_kl=0.0,
                )
            )
        else:
            new_edge = replace(
                edge,
                dst_basis="identity",
            )
            check_tile_transfer_edge(new_edge, gauge_positive=strictly_positive)
            annotated_edges.append(new_edge)
            refused_ids.append(edge.edge_id)
            refusal_reasons.append((edge.edge_id, reason))

    report = DiagonalGaugeReport(
        layers_processed=len(gauged_layer_indices),
        transformed_weight_keys=tuple(transformed_weights),
        transformed_bias_keys=tuple(transformed_biases),
        absorbed_norm_keys=tuple(absorbed_norms),
        absorbed_qk_pairs=tuple(absorbed_qk_pairs),
        commuting_edge_ids=tuple(commuting_ids),
        refused_edge_ids=tuple(refused_ids),
        refusal_reasons=tuple(refusal_reasons),
        witnesses=tuple(witnesses),
        basis="diag_gauge",
    )
    return out, annotated_edges, report


__all__ = [
    "DiagonalGaugeLayerSpec",
    "DiagonalGaugeReport",
    "HadamardIslandReport",
    "OrthoAbsorptionReport",
    "ResidualLayerOrthoSpec",
    "absorb_diagonal_gauge_into_linear_weight",
    "absorb_diagonal_gauge_into_norm_and_linear",
    "absorb_diagonal_gauge_into_qk",
    "absorb_fwht64_into_linear_weight",
    "apply_diagonal_gauge",
    "compute_smoothquant_gauge",
    "fwht64_blocks",
    "pass_absorb_diagonal_gauge",
    "pass_absorb_residual_fwht64",
    "pass_optimize_hadamard_islands",
    "rotate_bias_fwht64",
]
