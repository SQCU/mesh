from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .basis_gauge_types import IndirectMode
    from .graph_lowering_dp import SolvedTileGraph
    from .hardware_model import NodeArch
    from .solver_dispatch import IndirectGridSpec
    from .tile_monoid_ir import IndirectTileDomain

__all__ = [
    "AdaptiveKController",
    "AdaptiveKState",
    "BatchedBudgetDecision",
    "MoEBandwidthModel",
    "build_adaptive_k_indirect_domain",
    "build_adaptive_k_indirect_grid_spec",
    "choose_batched_verify_budget",
    "compile_adaptive_k_step_solved_graph",
]


@dataclass(frozen=True)
class BatchedBudgetDecision:
    """Optimal ragged draft verification budget across `B >= 1` active requests."""

    total_draft_budget: int
    per_req_budgets: tuple[int, ...]
    expected_accepted: float
    predicted_cost_ms: float
    predicted_toks_per_ms: float
    used_fallback: bool = False


def choose_batched_verify_budget(
    confidences_per_req: Sequence[Sequence[float]],
    *,
    non_draft_tokens: int,
    max_draft_budget: int,
    draft_cost_ms: float,
    verify_cost_fn: Callable[[int], float],
    min_draft_budget: int = 0,
    alpha_fallback: float | None = None,
    conf_blend: float = 1.0,
) -> BatchedBudgetDecision:
    """Solve throughput-optimal ragged verification budget for `B >= 1` requests.

    Uses greedy exact allocation over concave per-request survival curves
    ``s_{i,j} = prod_{m <= j} p_{i,m}``. Sorting all ``(s_{i,j}, req_idx)``
    descending guarantees every prefix of length ``b`` selects an optimal
    contiguous prefix per request maximizing:

        ``(num_reqs + sum(top_b_survivals)) / (draft_cost_ms + verify_cost_fn(non_draft_tokens + b))``

    Args:
        confidences_per_req: Per-request sequence of per-position draft
            acceptance probabilities/confidences.
        non_draft_tokens: Number of non-draft tokens verified in the batch
            (e.g. ``B`` anchor tokens plus any chunked prefill tokens).
        max_draft_budget: Upper bound on total draft tokens verified.
        draft_cost_ms: Estimated draft step latency in milliseconds.
        verify_cost_fn: Callable mapping total verified token count
            ``non_draft_tokens + b`` to predicted verify latency in ms.
        min_draft_budget: Lower bound on total draft tokens verified.
        alpha_fallback: Optional scalar acceptance prior used when
            ``conf_blend < 1.0`` or a confidence value is non-finite.
        conf_blend: Blend weight in ``[0.0, 1.0]`` on observed confidences vs
            ``alpha_fallback``.

    Returns:
        A ``BatchedBudgetDecision`` with exact ``total_draft_budget`` and
        per-request draft counts ``per_req_budgets``.
    """
    num_reqs = len(confidences_per_req)
    base_non_draft = max(0, int(non_draft_tokens))
    d_cost = max(0.0, float(draft_cost_ms))
    if num_reqs == 0:
        v_cost = max(0.0, float(verify_cost_fn(base_non_draft)))
        cost_ms = max(d_cost + v_cost, 1e-6)
        return BatchedBudgetDecision(
            total_draft_budget=0,
            per_req_budgets=(),
            expected_accepted=0.0,
            predicted_cost_ms=cost_ms,
            predicted_toks_per_ms=0.0,
            used_fallback=False,
        )

    w = min(max(float(conf_blend), 0.0), 1.0)
    has_alpha = alpha_fallback is not None and math.isfinite(float(alpha_fallback))
    alpha_val = min(max(float(alpha_fallback), 0.0), 1.0) if has_alpha else 0.5
    used_fallback = bool(has_alpha and w <= 0.0)

    all_survivals: list[tuple[float, int]] = []
    for req_idx, confs in enumerate(confidences_per_req):
        surv = 1.0
        for raw_c in confs:
            c_val = float(raw_c)
            if not math.isfinite(c_val):
                p_j = alpha_val
                used_fallback = True
            else:
                c_clamped = min(max(c_val, 0.0), 1.0)
                if has_alpha and w < 1.0:
                    p_j = (1.0 - w) * alpha_val + w * c_clamped
                else:
                    p_j = c_clamped
            surv *= p_j
            all_survivals.append((surv, req_idx))

    # Descending by survival (tie-break deterministically by req_idx).
    # Because s_{i,0} >= s_{i,1} >= ... for every i, any top-b slice selects
    # an optimal contiguous prefix for every request.
    all_survivals.sort(key=lambda item: (-item[0], item[1]))

    total_avail = len(all_survivals)
    hi = max(0, min(int(max_draft_budget), total_avail))
    lo = max(0, min(int(min_draft_budget), hi))

    prefix_surv = [0.0] * (hi + 1)
    running = 0.0
    for idx in range(hi):
        running += all_survivals[idx][0]
        prefix_surv[idx + 1] = running

    best_b = lo
    best_exp_acc = prefix_surv[lo]
    best_cost_ms = max(d_cost + max(0.0, float(verify_cost_fn(base_non_draft + lo))), 1e-6)
    best_tps = (float(num_reqs) + best_exp_acc) / best_cost_ms

    for b in range(lo + 1, hi + 1):
        exp_acc = prefix_surv[b]
        v_cost = max(0.0, float(verify_cost_fn(base_non_draft + b)))
        cost_ms = max(d_cost + v_cost, 1e-6)
        tps = (float(num_reqs) + exp_acc) / cost_ms
        if tps > best_tps:
            best_b = b
            best_exp_acc = exp_acc
            best_cost_ms = cost_ms
            best_tps = tps

    per_req = [0] * num_reqs
    for idx in range(best_b):
        per_req[all_survivals[idx][1]] += 1

    return BatchedBudgetDecision(
        total_draft_budget=best_b,
        per_req_budgets=tuple(per_req),
        expected_accepted=best_exp_acc,
        predicted_cost_ms=best_cost_ms,
        predicted_toks_per_ms=best_tps,
        used_fallback=used_fallback,
    )


@dataclass(frozen=True)
class MoEBandwidthModel:
    """Analytical per-rank DRAM byte model for MoE verify + DSpark Markov drafting."""

    num_layer_visits: int
    hidden_size: int
    n_routed_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    vocab_size: int
    tp_size: int = 1
    expert_bytes_per_param: float = 0.5625  # NVFP4 (4.5 bpe incl. block scales)
    dense_bytes_per_param: float = 2.0  # BF16 attention + norms
    markov_rank: int = 256
    draft_num_layers: int = 2
    draft_intermediate_size: int = 0
    draft_bytes_per_param: float = 0.5625
    routing_correlation: float = 0.35  # adjacent tokens share hot experts in real language

    @classmethod
    def from_inkling2_config(
        cls,
        cfg: Any,
        *,
        tp_size: int = 1,
        draft_cfg: Any | None = None,
        draft_weight_codec: str = "nvfp4",
    ) -> "MoEBandwidthModel":
        d_layers = int(getattr(draft_cfg, "num_hidden_layers", 2)) if draft_cfg is not None else 2
        d_inter = (
            int(getattr(draft_cfg, "intermediate_size", int(cfg.hidden_size) * 4))
            if draft_cfg is not None
            else int(cfg.hidden_size) * 4
        )
        m_rank = int(getattr(draft_cfg, "markov_rank", 256)) if draft_cfg is not None else 256
        d_bpp = 2.0 if str(draft_weight_codec).lower() == "bf16" else 0.5625
        return cls(
            num_layer_visits=int(getattr(cfg, "num_layer_visits", getattr(cfg, "num_hidden_layers", 48))),
            hidden_size=int(cfg.hidden_size),
            n_routed_experts=int(getattr(cfg, "n_routed_experts", 1)),
            num_experts_per_tok=int(getattr(cfg, "num_experts_per_tok", 1)),
            intermediate_size=int(getattr(cfg, "intermediate_size", int(cfg.hidden_size) * 4)),
            vocab_size=int(getattr(cfg, "padded_vocab_size", getattr(cfg, "vocab_size", 201024))),
            tp_size=max(1, int(tp_size)),
            markov_rank=m_rank,
            draft_num_layers=d_layers,
            draft_intermediate_size=d_inter,
            draft_bytes_per_param=d_bpp,
        )

    def expected_unique_experts(self, batch_m: int) -> float:
        m = max(1, int(batch_m))
        e = max(1, int(self.n_routed_experts))
        tk = min(e, max(1, int(self.num_experts_per_tok)))
        if e <= 1 or tk >= e:
            return float(e)
        m_eff = 1.0 + (1.0 - min(max(self.routing_correlation, 0.0), 0.9)) * float(m - 1)
        return float(e) * (1.0 - (1.0 - float(tk) / float(e)) ** m_eff)

    def target_step_bytes_per_rank(self, batch_m: int) -> float:
        m = max(1, int(batch_m))
        h = float(self.hidden_size)
        l_vis = float(self.num_layer_visits)
        inter = float(self.intermediate_size)
        # Attention QKV + O projections per visit (~3.5 * H^2) sharded by TP
        attn_bytes = (l_vis * 3.5 * h * h * self.dense_bytes_per_param) / float(self.tp_size)
        # Active routed MoE experts (gate+up+down = 3 * H * inter) sharded by TP
        uniq_e = self.expected_unique_experts(m)
        moe_bytes = (l_vis * uniq_e * 3.0 * h * inter * self.expert_bytes_per_param) / float(self.tp_size)
        # Unembed head (replicated BF16 on rank 0)
        unembed_bytes = float(self.vocab_size) * h * 2.0
        return attn_bytes + moe_bytes + unembed_bytes

    def draft_step_bytes(self, k: int) -> float:
        kk = max(0, int(k))
        if kk <= 0:
            return 0.0
        h = float(self.hidden_size)
        inter = float(self.draft_intermediate_size or (4 * self.hidden_size))
        bb_bytes = float(self.draft_num_layers) * (4.0 * h * h + 3.0 * h * inter) * self.draft_bytes_per_param
        unembed_bytes = float(self.vocab_size) * h * 2.0
        markov_step_bytes = float(self.vocab_size) * float(self.markov_rank) * 2.0
        return bb_bytes + unembed_bytes + float(kk) * markov_step_bytes

    def total_step_bytes_per_rank(self, k: int) -> float:
        kk = max(0, int(k))
        return self.target_step_bytes_per_rank(kk + 1) + self.draft_step_bytes(kk)

    def verify_cost_ratio(self, batch_m: int) -> float:
        b1 = max(self.target_step_bytes_per_rank(1), 1.0)
        return self.target_step_bytes_per_rank(batch_m) / b1


@dataclass
class AdaptiveKState:
    alpha_ema: float = 0.68
    obs_accepted: float = 2.04
    obs_proposed: float = 3.0
    ar_streak: int = 0
    total_steps: int = 0
    total_tokens_emitted: int = 0
    total_accepted: int = 0
    total_proposed: int = 0
    total_dram_bytes: float = 0.0
    fixed_kmax_dram_bytes: float = 0.0
    ar_dram_bytes: float = 0.0
    k_histogram: dict[int, int] = field(default_factory=dict)
    k_draft_histogram: dict[int, int] = field(default_factory=dict)


class AdaptiveKController:
    """Closed-form bandwidth/throughput-optimal Adaptive-K controller for Metal 4 speculative decode.

    Always-on runtime controller choosing:
      1. Pre-draft `k_draft` in `{0} U {v - 1 for v in verify_lens}` maximizing expected
         tokens/sec (equivalently tokens per DRAM GB) under live EMA acceptance and per-bucket
         verify/draft latencies. `k_draft == 0` bypasses drafting and runs the `M=1` AR bucket
         directly with periodic probing so recovery on phase transitions is immediate.
      2. Post-draft `k_verify <= k_draft` using per-position top-8 conditional softmax confidences
         emitted in-register by `MG_OP_MARKOV_CHAIN`, immediately downshifting to a smaller MoE
         verify bucket (`M=3` or `M=5`) on uncertain tokens.
    """

    def __init__(
        self,
        verify_lens: tuple[int, ...] | list[int],
        bw_model: MoEBandwidthModel,
        *,
        allow_ar_bypass: bool = True,
        probe_interval: int = 6,
        ema_decay: float = 0.72,
        latency_ema: float = 0.30,
        conf_blend: float = 0.45,
        init_ar_ms: float = 12.5,
        init_draft_bb_ms: float = 1.6,
        init_markov_step_ms: float = 0.28,
    ) -> None:
        ks = sorted({int(v) - 1 for v in verify_lens if int(v) > 1})
        if not ks:
            raise ValueError("AdaptiveKController requires at least one verify_len > 1")
        self.draft_ks: tuple[int, ...] = tuple(ks)
        self.k_min: int = self.draft_ks[0]
        self.k_max: int = self.draft_ks[-1]
        self.available_ks: tuple[int, ...] = ((0,) + self.draft_ks) if allow_ar_bypass else self.draft_ks
        self.bw_model = bw_model
        self.allow_ar_bypass = bool(allow_ar_bypass)
        self.probe_interval = max(2, int(probe_interval))
        self.ema_decay = float(ema_decay)
        self.latency_ema = float(latency_ema)
        self.conf_blend = float(conf_blend)

        # Live latency estimators (rolling median of last 5 samples = immune to cold Metal spikes!)
        self._ar_ms: float = float(init_ar_ms)
        self._ar_win: list[float] = []
        self._ver_ms: dict[int, float] = {
            k: float(init_ar_ms) * self.bw_model.verify_cost_ratio(k + 1) for k in self.draft_ks
        }
        self._ver_win: dict[int, list[float]] = {k: [] for k in self.draft_ks}
        self._draft_bb_ms: float = float(init_draft_bb_ms)
        self._markov_step_ms: float = float(init_markov_step_ms)
        self._draft_ms: dict[int, float] = {
            k: float(init_draft_bb_ms) + float(k) * float(init_markov_step_ms) for k in self.draft_ks
        }
        self._draft_win: dict[int, list[float]] = {k: [] for k in self.draft_ks}

        self.state = AdaptiveKState()
        for k in self.available_ks:
            self.state.k_histogram[k] = 0
            self.state.k_draft_histogram[k] = 0

    def reset_sequence(self, *, keep_latency_calibration: bool = True) -> None:
        """Reset per-sequence acceptance state while preserving hardware latency calibration."""
        self.state = AdaptiveKState()
        for k in self.available_ks:
            self.state.k_histogram[k] = 0
            self.state.k_draft_histogram[k] = 0
        if not keep_latency_calibration:
            self._ar_win.clear()
            self._ver_win = {k: [] for k in self.draft_ks}
            self._draft_win = {k: [] for k in self.draft_ks}

    @staticmethod
    def _robust_stat(win: list[float]) -> float:
        s = sorted(win)
        if len(s) == 2:
            # First two observations often contain 1 cold Metal compile/page-in spike -> take min!
            return s[0]
        return s[len(s) // 2]

    def _enforce_monotone_latencies(self) -> None:
        # Physically smaller batch M (smaller K) never costs more DRAM than larger K; clamp cold outliers.
        # Pass 1 (backward): cap smaller K at larger K if larger K is measured and faster
        for i in range(len(self.draft_ks) - 2, -1, -1):
            k_lo, k_hi = self.draft_ks[i], self.draft_ks[i + 1]
            if self._ver_win[k_hi] and self._ver_ms[k_lo] > self._ver_ms[k_hi]:
                ratio = self.bw_model.verify_cost_ratio(k_lo + 1) / max(self.bw_model.verify_cost_ratio(k_hi + 1), 1e-6)
                self._ver_ms[k_lo] = self._ver_ms[k_hi] * min(1.0, ratio)
            if self._draft_win[k_hi] and self._draft_ms[k_lo] > self._draft_ms[k_hi]:
                self._draft_ms[k_lo] = self._draft_ms[k_hi] * (
                    self.bw_model.draft_step_bytes(k_lo) / max(self.bw_model.draft_step_bytes(k_hi), 1.0)
                )
        # Pass 2 (forward): ensure verify(K) >= ar_ms
        if self._ar_win:
            for k in self.draft_ks:
                if self._ver_ms[k] < self._ar_ms:
                    self._ver_ms[k] = self._ar_ms * self.bw_model.verify_cost_ratio(k + 1)

    @staticmethod
    def expected_tokens_geometric(alpha: float, k: int) -> float:
        if k <= 0:
            return 1.0
        a = min(max(float(alpha), 1e-4), 0.999)
        if abs(1.0 - a) < 1e-6:
            return float(k + 1)
        return (1.0 - a ** (k + 1)) / (1.0 - a)

    def _est_verify_ms(self, k: int) -> float:
        if k <= 0:
            return self._ar_ms
        return self._ver_ms.get(k, self._ar_ms * self.bw_model.verify_cost_ratio(k + 1))

    def _est_draft_ms(self, k: int) -> float:
        if k <= 0:
            return 0.0
        return self._draft_ms.get(k, self._draft_bb_ms + float(k) * self._markov_step_ms)

    def choose_draft_k(self, remaining_tokens: int) -> int:
        """Stage 1: choose pre-draft K (0 => direct M=1 AR decode; >0 => Metal-4 active_k)."""
        rem = max(1, int(remaining_tokens))
        if rem <= 1:
            return 0 if self.allow_ar_bypass else self.k_min

        # Periodic probe when bypassed to AR so we immediately recover when text becomes predictable
        if self.allow_ar_bypass and self.state.ar_streak >= self.probe_interval:
            self.state.ar_streak = 0
            return min(self.k_min, rem - 1) if (min(self.k_min, rem - 1) in self.draft_ks) else self.k_min

        # First step of a fresh sequence: probe k_max (or mid bucket) to seed acceptance & latency
        if self.state.total_steps == 0:
            cands0 = [k for k in self.draft_ks if k <= rem - 1]
            if cands0:
                return cands0[-1]
            return self.k_min

        alpha = self.state.alpha_ema
        best_k = 0 if self.allow_ar_bypass else self.k_min
        best_tps = -1.0

        for k in self.available_ks:
            if k > 0 and rem <= 2 and k > self.k_min:
                continue
            e_tok = min(float(rem), self.expected_tokens_geometric(alpha, k))
            step_ms = self._est_draft_ms(k) + self._est_verify_ms(k)
            tps = e_tok / max(step_ms, 1e-3)
            if tps > best_tps:
                best_tps = tps
                best_k = k
        return best_k

    def choose_verify_k(
        self,
        k_draft: int,
        step_confidences: list[float] | tuple[float, ...] | None,
        remaining_tokens: int,
    ) -> int:
        """Stage 2: confidence-gated verify bucket selection (`k_verify <= k_draft`)."""
        if k_draft <= 0:
            return 0
        cands = [k for k in self.draft_ks if k <= k_draft]
        if not cands:
            return self.k_min
        if len(cands) == 1 or not step_confidences:
            return cands[-1]

        alpha = self.state.alpha_ema
        rem = max(1, int(remaining_tokens))
        w = self.conf_blend

        # Calibrated per-position acceptance probability p_j from top-8 softmax confidence & EMA alpha
        ps: list[float] = []
        for j in range(k_draft):
            cj = float(step_confidences[j]) if j < len(step_confidences) else alpha
            cj = min(max(cj, 0.02), 0.995)
            pj = min(max((1.0 - w) * alpha + w * cj, 0.04), 0.995)
            ps.append(pj)

        best_k = cands[-1]
        best_tps = -1.0
        for k in cands:
            surv = 1.0
            e_tok = 1.0
            for j in range(k):
                surv *= ps[j]
                e_tok += surv
            e_tok = min(float(rem), e_tok)
            tps = e_tok / max(self._est_verify_ms(k), 1e-3)
            if tps > best_tps:
                best_tps = tps
                best_k = k
        return best_k

    def _est_verify_ms_for_tokens(self, total_tokens: int) -> float:
        """Predict verify latency in ms for an arbitrary total batch size `M >= 1`."""
        m = max(1, int(total_tokens))
        if m == 1:
            return self._ar_ms
        k_equiv = m - 1
        if k_equiv in self._ver_ms:
            return self._ver_ms[k_equiv]
        return self._ar_ms * self.bw_model.verify_cost_ratio(m)

    def choose_batched_budget(
        self,
        confidences_per_req: Sequence[Sequence[float]],
        *,
        non_draft_tokens: int | None = None,
        max_draft_budget: int | None = None,
        min_draft_budget: int = 0,
        draft_cost_ms: float | None = None,
        verify_cost_fn: Callable[[int], float] | None = None,
        conf_blend: float | None = None,
    ) -> BatchedBudgetDecision:
        """Choose optimal ragged verification budgets across `B >= 1` requests.

        Delegates to ``choose_batched_verify_budget`` using this controller's
        live online rolling-median latency estimates (``_draft_ms``,
        ``_ver_ms``, ``_ar_ms``) and ``state.alpha_ema`` as fallback/prior.

        Args:
            confidences_per_req: Per-request per-position draft confidences.
            non_draft_tokens: Non-draft tokens in the verify batch; defaults
                to ``len(confidences_per_req)``.
            max_draft_budget: Maximum total draft tokens across the batch;
                defaults to total drafted tokens across all requests.
            min_draft_budget: Minimum total draft tokens to verify.
            draft_cost_ms: Override draft latency in ms; defaults to live
                controller estimate for the batch's max per-request draft depth.
            verify_cost_fn: Override verify cost model ``M -> ms``; defaults
                to live calibrated ``_est_verify_ms_for_tokens``.
            conf_blend: Override confidence blend weight; defaults to
                ``self.conf_blend``.

        Returns:
            A ``BatchedBudgetDecision`` with exact ``total_draft_budget`` and
            ``per_req_budgets``.
        """
        num_reqs = len(confidences_per_req)
        eff_non_draft = num_reqs if non_draft_tokens is None else max(0, int(non_draft_tokens))
        total_avail = sum(len(c) for c in confidences_per_req)
        eff_max = total_avail if max_draft_budget is None else max(0, int(max_draft_budget))
        if draft_cost_ms is None:
            max_k_req = max((len(c) for c in confidences_per_req), default=0)
            eff_draft_ms = self._est_draft_ms(max_k_req) if max_k_req > 0 else 0.0
        else:
            eff_draft_ms = max(0.0, float(draft_cost_ms))
        eff_verify_fn = (
            verify_cost_fn if verify_cost_fn is not None else self._est_verify_ms_for_tokens
        )
        eff_blend = self.conf_blend if conf_blend is None else float(conf_blend)
        return choose_batched_verify_budget(
            confidences_per_req,
            non_draft_tokens=eff_non_draft,
            max_draft_budget=eff_max,
            draft_cost_ms=eff_draft_ms,
            verify_cost_fn=eff_verify_fn,
            min_draft_budget=min_draft_budget,
            alpha_fallback=self.state.alpha_ema,
            conf_blend=eff_blend,
        )

    def observe(
        self,
        *,
        k_draft: int,
        k_verify: int,
        accepted: int,
        draft_ms: float,
        verify_ms: float,
    ) -> None:
        """Update live latency EMAs, acceptance EMA, and exact DRAM bandwidth counters."""
        st = self.state
        st.total_steps += 1
        emitted = 1 + max(0, int(accepted)) if k_verify > 0 else 1
        st.total_tokens_emitted += emitted
        st.k_histogram[k_verify] = st.k_histogram.get(k_verify, 0) + 1
        st.k_draft_histogram[k_draft] = st.k_draft_histogram.get(k_draft, 0) + 1

        # Exact DRAM bytes accounting for this step vs fixed K_max vs AR
        step_bytes = self.bw_model.target_step_bytes_per_rank(k_verify + 1) + self.bw_model.draft_step_bytes(k_draft)
        st.total_dram_bytes += step_bytes
        # Counterfactual fixed-K_max step bytes scaled by same emitted tokens if k_verify < k_max
        kmax_e = self.expected_tokens_geometric(st.alpha_ema, self.k_max)
        cur_e = self.expected_tokens_geometric(st.alpha_ema, k_verify)
        st.fixed_kmax_dram_bytes += (
            self.bw_model.total_step_bytes_per_rank(self.k_max) * (float(emitted) / max(kmax_e, 1.0))
            if k_verify != self.k_max
            else self.bw_model.total_step_bytes_per_rank(self.k_max)
        )
        st.ar_dram_bytes += float(emitted) * self.bw_model.target_step_bytes_per_rank(1)

        if k_verify == 0:
            st.ar_streak += 1
            if verify_ms > 0.0:
                self._ar_win.append(float(verify_ms))
                if len(self._ar_win) > 7:
                    self._ar_win.pop(0)
                self._ar_ms = self._robust_stat(self._ar_win)
                for kb in self.draft_ks:
                    if not self._ver_win[kb]:
                        self._ver_ms[kb] = self._ar_ms * self.bw_model.verify_cost_ratio(kb + 1)
                self._enforce_monotone_latencies()
            return

        st.ar_streak = 0
        st.total_accepted += max(0, int(accepted))
        st.total_proposed += max(1, int(k_verify))

        obs_succ = float(max(0, int(accepted)))
        obs_trials = float(k_verify) if accepted >= k_verify else float(accepted + 1)
        d = self.ema_decay
        st.obs_accepted = d * st.obs_accepted + obs_succ
        st.obs_proposed = d * st.obs_proposed + obs_trials
        st.alpha_ema = min(max((st.obs_accepted + 0.35) / (st.obs_proposed + 0.70), 0.05), 0.96)

        if verify_ms > 0.0:
            w_v = self._ver_win[k_verify]
            w_v.append(float(verify_ms))
            if len(w_v) > 7:
                w_v.pop(0)
            self._ver_ms[k_verify] = self._robust_stat(w_v)
            if not self._ar_win:
                self._ar_ms = self._ver_ms[k_verify] / max(self.bw_model.verify_cost_ratio(k_verify + 1), 1.0)
                for kb in self.draft_ks:
                    if not self._ver_win[kb]:
                        self._ver_ms[kb] = self._ar_ms * self.bw_model.verify_cost_ratio(kb + 1)

        if k_draft > 0 and draft_ms > 0.0:
            w_d = self._draft_win[k_draft]
            w_d.append(float(draft_ms))
            if len(w_d) > 7:
                w_d.pop(0)
            self._draft_ms[k_draft] = self._robust_stat(w_d)
            measured_ks = sorted(kb for kb, win in self._draft_win.items() if win)
            if len(measured_ks) >= 2:
                k0, k1 = measured_ks[0], measured_ks[-1]
                slope = max(0.05, (self._draft_ms[k1] - self._draft_ms[k0]) / float(k1 - k0))
                bb = max(0.2, self._draft_ms[k0] - slope * float(k0))
                self._markov_step_ms = slope
                self._draft_bb_ms = bb
                for kb in self.draft_ks:
                    if not self._draft_win[kb]:
                        self._draft_ms[kb] = bb + slope * float(kb)
        self._enforce_monotone_latencies()

    def snapshot(self) -> dict[str, Any]:
        st = self.state
        n_steps = max(1, st.total_steps)
        n_toks = max(1, st.total_tokens_emitted)
        mean_k = sum(k * cnt for k, cnt in st.k_histogram.items()) / float(n_steps)
        dram_gb = st.total_dram_bytes / 1e9
        dram_gb_per_tok = dram_gb / float(n_toks)
        fixed_gb_per_tok = (st.fixed_kmax_dram_bytes / 1e9) / float(n_toks)
        ar_gb_per_tok = (st.ar_dram_bytes / 1e9) / float(n_toks)
        bw_saved_vs_fixed = (
            100.0 * (1.0 - st.total_dram_bytes / st.fixed_kmax_dram_bytes)
            if st.fixed_kmax_dram_bytes > 0.0
            else 0.0
        )
        bw_saved_vs_ar = (
            100.0 * (1.0 - st.total_dram_bytes / st.ar_dram_bytes)
            if st.ar_dram_bytes > 0.0
            else 0.0
        )
        bucket_ms: dict[int, float] = {0: round(self._ar_ms, 3)}
        for k in self.draft_ks:
            bucket_ms[k] = round(self._ver_ms[k], 3)
        return {
            "enabled": True,
            "available_ks": list(self.available_ks),
            "k_histogram": {int(k): int(v) for k, v in sorted(st.k_histogram.items())},
            "k_draft_histogram": {int(k): int(v) for k, v in sorted(st.k_draft_histogram.items())},
            "mean_k": round(mean_k, 3),
            "alpha_ema": round(st.alpha_ema, 4),
            "bucket_verify_ms": bucket_ms,
            "bucket_draft_ms": {int(k): round(self._draft_ms[k], 3) for k in self.draft_ks},
            "dram_gb_total": round(dram_gb, 3),
            "dram_gb_per_tok": round(dram_gb_per_tok, 4),
            "fixed_kmax_dram_gb_per_tok": round(fixed_gb_per_tok, 4),
            "ar_dram_gb_per_tok": round(ar_gb_per_tok, 4),
            "dram_bw_saved_vs_fixed_pct": round(bw_saved_vs_fixed, 2),
            "dram_bw_saved_vs_ar_pct": round(bw_saved_vs_ar, 2),
        }

    def build_indirect_grid_spec(
        self,
        *,
        num_reqs: int = 1,
        indirect_edge: str = "adaptive_k_dispatch_args",
        predicate_edge: str | None = "adaptive_k_active_pred",
        ragged_offsets_edge: str | None = "adaptive_k_ragged_offsets",
        offset_bytes: int = 0,
        grid_y: int = 1,
        grid_z: int = 1,
        mode: IndirectMode | str = "ragged_ep",
    ) -> IndirectGridSpec:
        """Build GPU-driven ``IndirectGridSpec`` for adaptive-K early-exit step dispatch."""
        return build_adaptive_k_indirect_grid_spec(
            self,
            num_reqs=num_reqs,
            indirect_edge=indirect_edge,
            predicate_edge=predicate_edge,
            ragged_offsets_edge=ragged_offsets_edge,
            offset_bytes=offset_bytes,
            grid_y=grid_y,
            grid_z=grid_z,
            mode=mode,
        )

    def compile_step_solved_graph(
        self,
        *,
        num_reqs: int = 1,
        node_arch: NodeArch | None = None,
        mode: IndirectMode | str = "ragged_ep",
        indirect_edge: str = "adaptive_k_dispatch_args",
        predicate_edge: str | None = "adaptive_k_active_pred",
        ragged_offsets_edge: str | None = "adaptive_k_ragged_offsets",
        memory_budget_bytes: int | None = None,
    ) -> SolvedTileGraph:
        """Compile an indirect-dispatch adaptive-K verify/draft step onto ``SolvedTileGraph``."""
        return compile_adaptive_k_step_solved_graph(
            self,
            num_reqs=num_reqs,
            node_arch=node_arch,
            mode=mode,
            indirect_edge=indirect_edge,
            predicate_edge=predicate_edge,
            ragged_offsets_edge=ragged_offsets_edge,
            memory_budget_bytes=memory_budget_bytes,
        )


def _resolve_adaptive_k_extent(
    max_k_or_decision: int | BatchedBudgetDecision | AdaptiveKController,
    num_reqs: int,
) -> tuple[int, int, int]:
    """Return ``(group_count, max_extent_per_group, total_extent)`` for adaptive-K dispatch."""
    if isinstance(max_k_or_decision, BatchedBudgetDecision):
        n_grp = max(1, len(max_k_or_decision.per_req_budgets))
        max_ext = max((int(b) + 1 for b in max_k_or_decision.per_req_budgets), default=1)
        total_ext = max(1, int(max_k_or_decision.total_draft_budget) + n_grp)
        return n_grp, max_ext, total_ext
    n_grp = max(1, int(num_reqs))
    k_val = int(max_k_or_decision.k_max) if isinstance(max_k_or_decision, AdaptiveKController) else int(max_k_or_decision)
    max_ext = max(1, k_val + 1)
    return n_grp, max_ext, n_grp * max_ext


def build_adaptive_k_indirect_domain(
    max_k_or_decision: int | BatchedBudgetDecision | AdaptiveKController,
    *,
    num_reqs: int = 1,
    indirect_edge: str = "adaptive_k_dispatch_args",
    ragged_offsets_edge: str = "adaptive_k_ragged_offsets",
    mode: IndirectMode | str = "ragged_ep",
    page_size: int = 16,
) -> IndirectTileDomain:
    """Build a canonical ``IndirectTileDomain`` describing adaptive-K ragged token extent."""
    from .basis_gauge_types import IndirectMode as _IndirectMode, parse_indirect_mode
    from .tile_monoid_ir import IndirectTileDomain as _IndirectTileDomain, RaggedExtent

    resolved_mode = parse_indirect_mode(mode)
    n_grp, max_ext, total_ext = _resolve_adaptive_k_extent(max_k_or_decision, num_reqs)
    return _IndirectTileDomain(
        mode=resolved_mode,
        group_count=n_grp,
        ragged_extent=RaggedExtent(
            offsets_buf=str(ragged_offsets_edge),
            counts_buf=str(indirect_edge),
            max_extent=max_ext,
            total_extent=total_ext,
        ),
        page_size=max(1, int(page_size)) if resolved_mode == _IndirectMode.PAGED_KV else 0,
    )


def build_adaptive_k_indirect_grid_spec(
    max_k_or_decision: int | BatchedBudgetDecision | AdaptiveKController,
    *,
    num_reqs: int = 1,
    indirect_edge: str = "adaptive_k_dispatch_args",
    predicate_edge: str | None = "adaptive_k_active_pred",
    ragged_offsets_edge: str | None = "adaptive_k_ragged_offsets",
    offset_bytes: int = 0,
    grid_y: int = 1,
    grid_z: int = 1,
    mode: IndirectMode | str = "ragged_ep",
) -> IndirectGridSpec:
    """Connect adaptive-K early-exit step dispatch directly onto ``IndirectGridSpec``."""
    from .basis_gauge_types import parse_indirect_mode
    from .solver_dispatch import IndirectGridSpec as _IndirectGridSpec

    parse_indirect_mode(mode)
    _, _, total_ext = _resolve_adaptive_k_extent(max_k_or_decision, num_reqs)
    return _IndirectGridSpec(
        indirect_edge=indirect_edge,
        offset_bytes=int(offset_bytes),
        max_grid=(max(1, total_ext), max(1, int(grid_y)), max(1, int(grid_z))),
        predicate_edge=predicate_edge,
        ragged_offsets_edge=ragged_offsets_edge,
    )


def compile_adaptive_k_step_solved_graph(
    controller_or_bw: AdaptiveKController | MoEBandwidthModel,
    *,
    k_max: int | None = None,
    num_reqs: int = 1,
    node_arch: NodeArch | None = None,
    mode: IndirectMode | str = "ragged_ep",
    indirect_edge: str = "adaptive_k_dispatch_args",
    predicate_edge: str | None = "adaptive_k_active_pred",
    ragged_offsets_edge: str | None = "adaptive_k_ragged_offsets",
    memory_budget_bytes: int | None = None,
) -> SolvedTileGraph:
    """Compile an adaptive-K indirect-dispatch step into a canonical ``SolvedTileGraph``."""
    from .basis_gauge_types import parse_indirect_mode
    from .codec_registry import DataDomain, StorageCodec
    from .graph_lowering_dp import compile_to_solved_tile_graph
    from .hardware_model import M5_MAX_NODE
    from .numerics_ir import (
        IRNode,
        IRValue,
        MG_BUF_ARENA,
        MG_BUF_WEIGHT,
        MG_DTYPE_BF16,
        MG_DTYPE_I32,
        MG_OP_LINEAR,
        MG_OP_RMS_NORM,
        MeshIRGraph,
    )

    if isinstance(controller_or_bw, AdaptiveKController):
        bw = controller_or_bw.bw_model
        eff_k = int(controller_or_bw.k_max) if k_max is None else int(k_max)
    else:
        bw = controller_or_bw
        eff_k = 7 if k_max is None else int(k_max)

    resolved_mode = parse_indirect_mode(mode)
    ind_spec = build_adaptive_k_indirect_grid_spec(
        eff_k,
        num_reqs=num_reqs,
        indirect_edge=indirect_edge,
        predicate_edge=predicate_edge,
        ragged_offsets_edge=ragged_offsets_edge,
        mode=resolved_mode,
    )
    ind_domain = build_adaptive_k_indirect_domain(
        eff_k,
        num_reqs=num_reqs,
        indirect_edge=indirect_edge,
        ragged_offsets_edge=ragged_offsets_edge or "adaptive_k_ragged_offsets",
        mode=resolved_mode,
    )

    m_max = ind_spec.max_grid[0]
    d = max(64, int(bw.hidden_size))
    eps = 1e-6

    values: dict[str, IRValue] = {
        "x": IRValue(
            name="x",
            shape=(m_max, d),
            mg_dtype=MG_DTYPE_BF16,
            nbytes=m_max * d * 2,
            buf_kind=MG_BUF_ARENA,
            is_persistent=False,
            domain=DataDomain.RESIDUAL_ACT,
            storage_codec=StorageCodec.BF16,
        ),
        "norm_w": IRValue(
            name="norm_w",
            shape=(d,),
            mg_dtype=MG_DTYPE_BF16,
            nbytes=d * 2,
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            domain=DataDomain.WEIGHT,
            storage_codec=StorageCodec.BF16,
        ),
        "x_norm": IRValue(
            name="x_norm",
            shape=(m_max, d),
            mg_dtype=MG_DTYPE_BF16,
            nbytes=m_max * d * 2,
            buf_kind=MG_BUF_ARENA,
            is_persistent=False,
            domain=DataDomain.RESIDUAL_ACT,
            storage_codec=StorageCodec.BF16,
        ),
        "w_step": IRValue(
            name="w_step",
            shape=(d, d),
            mg_dtype=MG_DTYPE_BF16,
            nbytes=d * d * 2,
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            domain=DataDomain.WEIGHT,
            storage_codec=StorageCodec.BF16,
        ),
        "y": IRValue(
            name="y",
            shape=(m_max, d),
            mg_dtype=MG_DTYPE_BF16,
            nbytes=m_max * d * 2,
            buf_kind=MG_BUF_ARENA,
            is_persistent=False,
            domain=DataDomain.RESIDUAL_ACT,
            storage_codec=StorageCodec.BF16,
        ),
        indirect_edge: IRValue(
            name=indirect_edge,
            shape=(3,),
            mg_dtype=MG_DTYPE_I32,
            nbytes=12,
            buf_kind=MG_BUF_ARENA,
            is_persistent=True,
        ),
    }

    nodes = [
        IRNode(
            kind=MG_OP_RMS_NORM,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["x", None, "norm_w"],
            outputs=["x_norm"],
            u=[m_max, d, 0, 0, 0, 0, 0, 0],
            f=[eps, 0.0, 0.0, 0.0],
            attrs={
                "node_id": "adaptive_k_norm",
                "eps": eps,
                "indirect_grid_spec": ind_spec,
                "indirect_domain": ind_domain,
                "indirect_mode": resolved_mode.value,
            },
        ),
        IRNode(
            kind=MG_OP_LINEAR,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["x_norm", "w_step"],
            outputs=["y"],
            u=[m_max, d, d, 0, 0, 0, 0, 0],
            attrs={
                "node_id": "adaptive_k_proj",
                "indirect_grid_spec": ind_spec,
                "indirect_domain": ind_domain,
                "indirect_mode": resolved_mode.value,
                "k_max": eff_k,
            },
        ),
    ]
    ir_graph = MeshIRGraph(
        nodes=nodes,
        values=values,
        pass_log=["adaptive_k:build_indirect_step_mesh_ir"],
        metadata={
            "indirect_mode": resolved_mode.value,
            "k_max": eff_k,
            "max_grid": ind_spec.max_grid,
        },
    )
    eff_arch = node_arch if node_arch is not None else M5_MAX_NODE
    return compile_to_solved_tile_graph(
        ir_graph,
        eff_arch,
        output_names=["y"],
        memory_budget_bytes=memory_budget_bytes,
    )
