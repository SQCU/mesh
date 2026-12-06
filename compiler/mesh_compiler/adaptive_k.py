# SPDX-License-Identifier: Apache-2.0
"""Adaptive-K speculative budget model and ``IndirectGridSpec`` / ``SolvedTileGraph`` step builder."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .basis_gauge_types import IndirectMode
    from .graph_lowering_dp import SolvedTileGraph
    from .hardware_model import NodeArch
    from .solver_dispatch import IndirectGridSpec
    from .tile_monoid_ir import IndirectTileDomain


@dataclass(frozen=True)
class BatchedBudgetDecision:
    total_draft_budget: int
    per_req_budgets: tuple[int, ...]
    expected_accepted: float
    predicted_cost_ms: float
    predicted_toks_per_ms: float
    used_fallback: bool = False


def choose_batched_verify_budget(
    confidences_per_req: Sequence[Sequence[float]], *, non_draft_tokens: int, max_draft_budget: int,
    draft_cost_ms: float, verify_cost_fn: Callable[[int], float], min_draft_budget: int = 0,
    alpha_fallback: float | None = None, conf_blend: float = 1.0,
) -> BatchedBudgetDecision:
    """Solve throughput-optimal ragged verification budget via greedy concave survival prefixing."""
    num_reqs, base_non_draft, d_cost = len(confidences_per_req), max(0, int(non_draft_tokens)), max(0.0, float(draft_cost_ms))
    if num_reqs == 0:
        return BatchedBudgetDecision(0, (), 0.0, max(d_cost + max(0.0, float(verify_cost_fn(base_non_draft))), 1e-6), 0.0, False)

    w = min(max(float(conf_blend), 0.0), 1.0)
    has_alpha = alpha_fallback is not None and math.isfinite(float(alpha_fallback))
    alpha_val = min(max(float(alpha_fallback), 0.0), 1.0) if has_alpha else 0.5
    used_fallback = bool(has_alpha and w <= 0.0)

    survivals: list[tuple[float, int]] = []
    for req_idx, confs in enumerate(confidences_per_req):
        surv = 1.0
        for raw_c in confs:
            c_val = float(raw_c)
            if not math.isfinite(c_val):
                p_j, used_fallback = alpha_val, True
            else:
                cc = min(max(c_val, 0.0), 1.0)
                p_j = (1.0 - w) * alpha_val + w * cc if (has_alpha and w < 1.0) else cc
            surv *= p_j
            survivals.append((surv, req_idx))

    survivals.sort(key=lambda item: (-item[0], item[1]))
    hi = max(0, min(int(max_draft_budget), len(survivals)))
    lo = max(0, min(int(min_draft_budget), hi))
    prefix = [0.0] * (hi + 1)
    for i in range(hi):
        prefix[i + 1] = prefix[i] + survivals[i][0]

    best = max(
        ((float(num_reqs) + prefix[b]) / max(d_cost + max(0.0, float(verify_cost_fn(base_non_draft + b))), 1e-6), -b, b)
        for b in range(lo, hi + 1)
    )
    best_b = best[2]
    best_cost = max(d_cost + max(0.0, float(verify_cost_fn(base_non_draft + best_b))), 1e-6)
    per_req = [0] * num_reqs
    for i in range(best_b):
        per_req[survivals[i][1]] += 1
    return BatchedBudgetDecision(best_b, tuple(per_req), prefix[best_b], best_cost, best[0], used_fallback)


@dataclass(frozen=True)
class MoEBandwidthModel:
    """Analytical per-rank DRAM byte model for MoE verify + speculative drafting."""

    num_layer_visits: int
    hidden_size: int
    n_routed_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    vocab_size: int
    tp_size: int = 1
    expert_bytes_per_param: float = 0.5625
    dense_bytes_per_param: float = 2.0
    markov_rank: int = 256
    draft_num_layers: int = 2
    draft_intermediate_size: int = 0
    draft_bytes_per_param: float = 0.5625
    routing_correlation: float = 0.35

    @classmethod
    def from_inkling2_config(cls, cfg: Any, *, tp_size: int = 1, draft_cfg: Any | None = None, draft_weight_codec: str = "nvfp4") -> MoEBandwidthModel:
        h = int(cfg.hidden_size)
        return cls(
            num_layer_visits=int(getattr(cfg, "num_layer_visits", getattr(cfg, "num_hidden_layers", 48))),
            hidden_size=h, n_routed_experts=int(getattr(cfg, "n_routed_experts", 1)),
            num_experts_per_tok=int(getattr(cfg, "num_experts_per_tok", 1)),
            intermediate_size=int(getattr(cfg, "intermediate_size", h * 4)),
            vocab_size=int(getattr(cfg, "padded_vocab_size", getattr(cfg, "vocab_size", 201024))),
            tp_size=max(1, int(tp_size)),
            markov_rank=int(getattr(draft_cfg, "markov_rank", 256)) if draft_cfg is not None else 256,
            draft_num_layers=int(getattr(draft_cfg, "num_hidden_layers", 2)) if draft_cfg is not None else 2,
            draft_intermediate_size=int(getattr(draft_cfg, "intermediate_size", h * 4)) if draft_cfg is not None else h * 4,
            draft_bytes_per_param=2.0 if str(draft_weight_codec).lower() == "bf16" else 0.5625,
        )

    def expected_unique_experts(self, batch_m: int) -> float:
        m, e = max(1, int(batch_m)), max(1, int(self.n_routed_experts))
        tk = min(e, max(1, int(self.num_experts_per_tok)))
        if e <= 1 or tk >= e:
            return float(e)
        m_eff = 1.0 + (1.0 - min(max(self.routing_correlation, 0.0), 0.9)) * float(m - 1)
        return float(e) * (1.0 - (1.0 - float(tk) / float(e)) ** m_eff)

    def target_step_bytes_per_rank(self, batch_m: int) -> float:
        h, lv, inter = float(self.hidden_size), float(self.num_layer_visits), float(self.intermediate_size)
        attn = (lv * 3.5 * h * h * self.dense_bytes_per_param) / float(self.tp_size)
        moe = (lv * self.expected_unique_experts(batch_m) * 3.0 * h * inter * self.expert_bytes_per_param) / float(self.tp_size)
        return attn + moe + float(self.vocab_size) * h * 2.0

    def draft_step_bytes(self, k: int) -> float:
        kk = max(0, int(k))
        if kk == 0:
            return 0.0
        h, inter = float(self.hidden_size), float(self.draft_intermediate_size or (4 * self.hidden_size))
        return float(self.draft_num_layers) * (4.0 * h * h + 3.0 * h * inter) * self.draft_bytes_per_param + float(self.vocab_size) * (h + float(kk) * float(self.markov_rank)) * 2.0

    def total_step_bytes_per_rank(self, k: int) -> float:
        kk = max(0, int(k))
        return self.target_step_bytes_per_rank(kk + 1) + self.draft_step_bytes(kk)

    def verify_cost_ratio(self, batch_m: int) -> float:
        return self.target_step_bytes_per_rank(batch_m) / max(self.target_step_bytes_per_rank(1), 1.0)


@dataclass
class AdaptiveKState:
    alpha_ema: float = 0.68
    total_steps: int = 0
    total_tokens_emitted: int = 0
    total_accepted: int = 0
    total_proposed: int = 0
    k_histogram: dict[int, int] = field(default_factory=dict)


class AdaptiveKController:
    """Closed-form throughput-optimal Adaptive-K controller over ``MoEBandwidthModel``."""

    def __init__(self, bw_model: MoEBandwidthModel, verify_lens: Sequence[int] = (3, 5, 8), *, k_max: int | None = None, alpha_init: float = 0.68, ema_decay: float = 0.85) -> None:
        self.bw_model = bw_model
        self.verify_lens = tuple(sorted({max(2, int(v)) for v in verify_lens}))
        self.k_max = max(1, (self.verify_lens[-1] - 1) if k_max is None else int(k_max))
        self.ema_decay = float(ema_decay)
        self.state = AdaptiveKState(alpha_ema=float(alpha_init))

    def reset_sequence(self) -> None:
        self.state = AdaptiveKState(alpha_ema=self.state.alpha_ema)

    @staticmethod
    def expected_tokens_geometric(alpha: float, k: int) -> float:
        kk, a = max(0, int(k)), min(max(float(alpha), 0.0), 0.999999)
        return 1.0 if kk == 0 else (1.0 - a ** (kk + 1)) / max(1.0 - a, 1e-6)

    def choose_draft_k(self) -> int:
        cands = (0, *(v - 1 for v in self.verify_lens if (v - 1) <= self.k_max))
        return max(cands, key=lambda k: self.expected_tokens_geometric(self.state.alpha_ema, k) / max(self.bw_model.total_step_bytes_per_rank(k), 1.0))

    def observe(self, *, proposed: int, accepted: int) -> None:
        p, a = max(0, int(proposed)), max(0, int(accepted))
        self.state.total_steps += 1
        self.state.total_proposed += p
        self.state.total_accepted += a
        self.state.total_tokens_emitted += a + 1
        self.state.k_histogram[p] = self.state.k_histogram.get(p, 0) + 1
        if p > 0:
            self.state.alpha_ema = self.ema_decay * self.state.alpha_ema + (1.0 - self.ema_decay) * (a / p)

    def choose_batched_budget(self, confidences_per_req: Sequence[Sequence[float]], *, non_draft_tokens: int, max_draft_budget: int, draft_cost_ms: float = 1.0) -> BatchedBudgetDecision:
        return choose_batched_verify_budget(confidences_per_req, non_draft_tokens=non_draft_tokens, max_draft_budget=max_draft_budget, draft_cost_ms=draft_cost_ms, verify_cost_fn=self.bw_model.verify_cost_ratio, alpha_fallback=self.state.alpha_ema)


def _resolve_adaptive_k_extent(max_k_or_decision: int | BatchedBudgetDecision | AdaptiveKController, num_reqs: int) -> tuple[int, int, int]:
    if isinstance(max_k_or_decision, BatchedBudgetDecision):
        n_grp = max(1, len(max_k_or_decision.per_req_budgets))
        return n_grp, max(1, max((int(b) + 1 for b in max_k_or_decision.per_req_budgets), default=1)), max(1, int(max_k_or_decision.total_draft_budget) + n_grp)
    n_grp = max(1, int(num_reqs))
    k_val = int(max_k_or_decision.k_max) if isinstance(max_k_or_decision, AdaptiveKController) else int(max_k_or_decision)
    return n_grp, max(1, k_val + 1), n_grp * max(1, k_val + 1)


def build_adaptive_k_indirect_domain(max_k_or_decision: int | BatchedBudgetDecision | AdaptiveKController, *, num_reqs: int = 1, indirect_edge: str = "adaptive_k_dispatch_args", ragged_offsets_edge: str = "adaptive_k_ragged_offsets", mode: IndirectMode | str = "ragged_ep", page_size: int = 16) -> IndirectTileDomain:
    from .basis_gauge_types import IndirectMode as _IndirectMode, parse_indirect_mode
    from .tile_monoid_ir import IndirectTileDomain as _IndirectTileDomain, RaggedExtent
    resolved_mode = parse_indirect_mode(mode)
    n_grp, max_ext, total_ext = _resolve_adaptive_k_extent(max_k_or_decision, num_reqs)
    return _IndirectTileDomain(mode=resolved_mode, group_count=n_grp, ragged_extent=RaggedExtent(offsets_buf=str(ragged_offsets_edge), counts_buf=str(indirect_edge), max_extent=max_ext, total_extent=total_ext), page_size=max(1, int(page_size)) if resolved_mode == _IndirectMode.PAGED_KV else 0)


def build_adaptive_k_indirect_grid_spec(max_k_or_decision: int | BatchedBudgetDecision | AdaptiveKController, *, num_reqs: int = 1, indirect_edge: str = "adaptive_k_dispatch_args", predicate_edge: str | None = "adaptive_k_active_pred", ragged_offsets_edge: str | None = "adaptive_k_ragged_offsets", offset_bytes: int = 0, grid_y: int = 1, grid_z: int = 1, mode: IndirectMode | str = "ragged_ep") -> IndirectGridSpec:
    from .basis_gauge_types import parse_indirect_mode
    from .solver_dispatch import IndirectGridSpec as _IndirectGridSpec
    parse_indirect_mode(mode)
    _, _, total_ext = _resolve_adaptive_k_extent(max_k_or_decision, num_reqs)
    return _IndirectGridSpec(indirect_edge=indirect_edge, offset_bytes=int(offset_bytes), max_grid=(max(1, total_ext), max(1, int(grid_y)), max(1, int(grid_z))), predicate_edge=predicate_edge, ragged_offsets_edge=ragged_offsets_edge)


def compile_adaptive_k_step_solved_graph(
    controller_or_bw: AdaptiveKController | MoEBandwidthModel, *, k_max: int | None = None, num_reqs: int = 1,
    node_arch: NodeArch | None = None, mode: IndirectMode | str = "ragged_ep", indirect_edge: str = "adaptive_k_dispatch_args",
    predicate_edge: str | None = "adaptive_k_active_pred", ragged_offsets_edge: str | None = "adaptive_k_ragged_offsets",
    memory_budget_bytes: int | None = None,
) -> SolvedTileGraph:
    from .basis_gauge_types import parse_indirect_mode
    from .codec_algebra import ATOM_WIRE_BF16
    from .graph_lowering_dp import compile_to_solved_tile_graph
    from .hardware_model import M5_MAX_NODE
    from .numerics_ir import IRNode, IRValue, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_DTYPE_I32, MG_OP_LINEAR, MG_OP_RMS_NORM, MeshIRGraph

    bw = controller_or_bw.bw_model if isinstance(controller_or_bw, AdaptiveKController) else controller_or_bw
    eff_k = int(controller_or_bw.k_max) if (k_max is None and isinstance(controller_or_bw, AdaptiveKController)) else (7 if k_max is None else int(k_max))
    resolved_mode = parse_indirect_mode(mode)
    ind_spec = build_adaptive_k_indirect_grid_spec(eff_k, num_reqs=num_reqs, indirect_edge=indirect_edge, predicate_edge=predicate_edge, ragged_offsets_edge=ragged_offsets_edge, mode=resolved_mode)
    ind_domain = build_adaptive_k_indirect_domain(eff_k, num_reqs=num_reqs, indirect_edge=indirect_edge, ragged_offsets_edge=ragged_offsets_edge or "adaptive_k_ragged_offsets", mode=resolved_mode)
    m_max, d, eps = ind_spec.max_grid[0], max(64, int(bw.hidden_size)), 1e-6

    def _v(name: str, shape: tuple[int, ...], wgt: bool = False) -> IRValue:
        return IRValue(name, shape, MG_DTYPE_BF16, math.prod(shape) * 2, buf_kind=MG_BUF_WEIGHT if wgt else MG_BUF_ARENA, is_persistent=wgt, codec_expr=ATOM_WIRE_BF16)

    values = {"x": _v("x", (m_max, d)), "norm_w": _v("norm_w", (d,), True), "x_norm": _v("x_norm", (m_max, d)), "w_step": _v("w_step", (d, d), True), "y": _v("y", (m_max, d)), indirect_edge: IRValue(indirect_edge, (3,), MG_DTYPE_I32, 12, buf_kind=MG_BUF_ARENA, is_persistent=True)}
    common = {"indirect_grid_spec": ind_spec, "indirect_domain": ind_domain, "indirect_mode": resolved_mode.value}
    nodes = [
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["x", None, "norm_w"], ["x_norm"], u=[m_max, d, 0, 0, 0, 0, 0, 0], f=[eps, 0.0, 0.0, 0.0], attrs={"node_id": "adaptive_k_norm", "eps": eps, **common}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x_norm", "w_step"], ["y"], u=[m_max, d, d, 0, 0, 0, 0, 0], attrs={"node_id": "adaptive_k_proj", "k_max": eff_k, **common}),
    ]
    ir = MeshIRGraph(nodes=nodes, values=values, pass_log=["adaptive_k:build_indirect_step_mesh_ir"], metadata={"indirect_mode": resolved_mode.value, "k_max": eff_k, "max_grid": ind_spec.max_grid})
    return compile_to_solved_tile_graph(ir, M5_MAX_NODE if node_arch is None else node_arch, output_names=["y"], memory_budget_bytes=memory_budget_bytes)


__all__ = [
    "AdaptiveKController", "AdaptiveKState", "BatchedBudgetDecision", "MoEBandwidthModel",
    "build_adaptive_k_indirect_domain", "build_adaptive_k_indirect_grid_spec",
    "choose_batched_verify_budget", "compile_adaptive_k_step_solved_graph",
]
