# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified Adaptive-K batched solver, compiled Metal 4 drafters, and continuous scheduler."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from mesh_compiler.adaptive_k import (
    AdaptiveKController,
    BatchedBudgetDecision,
    MoEBandwidthModel,
    choose_batched_verify_budget,
)
from mesh_compiler.inkling2_draft import (
    CompiledDFly2Drafter,
    DFly2DraftConfig,
    FoldedMarkovHead,
    Inkling2DFly2Draft,
    Inkling2MTPConfig,
    Inkling2MTPDrafter,
    _CompiledDSparkBlockStep,
    compile_inkling2_dfly2_drafter,
)
from mesh_compiler.numerics_ir import MixedKVPolicy, StorageCodec


def _load_continuous_module() -> Any:
    candidates = [
        Path(__file__).resolve().parents[4] / "metal-microbench" / "server" / "inkling2_continuous.py",
        Path.home() / "metal-microbench" / "server" / "inkling2_continuous.py",
    ]
    mod_path = next((p for p in candidates if p.exists()), None)
    if mod_path is None:
        pytest.skip("metal-microbench checkout not present on this host")
    spec = importlib.util.spec_from_file_location("inkling2_continuous_test_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Unified B >= 1 + B = 1 Adaptive-K Engine
# ---------------------------------------------------------------------------


def test_choose_batched_verify_budget_matches_bruteforce_optimal() -> None:
    """Greedy concave survival allocation matches exact brute-force knapsack across all tuples."""
    confs = [
        [0.95, 0.90, 0.85, 0.20],
        [0.40, 0.30, 0.20],
        [0.88, 0.80, 0.50, 0.45],
    ]
    non_draft = len(confs)
    draft_ms = 1.5

    def verify_cost(m: int) -> float:
        return 8.0 + 0.9 * float(m) + 0.04 * float(m * m)

    decision = choose_batched_verify_budget(
        confs,
        non_draft_tokens=non_draft,
        max_draft_budget=8,
        draft_cost_ms=draft_ms,
        verify_cost_fn=verify_cost,
        min_draft_budget=1,
    )
    assert isinstance(decision, BatchedBudgetDecision)
    assert not decision.used_fallback
    assert sum(decision.per_req_budgets) == decision.total_draft_budget
    assert 1 <= decision.total_draft_budget <= 8

    # Brute-force over all valid (k0, k1, k2) allocations with 1 <= sum <= 8
    best_tps = -1.0
    best_alloc: tuple[int, ...] = ()
    best_exp = 0.0
    for k0, k1, k2 in itertools.product(range(5), range(4), range(5)):
        tot = k0 + k1 + k2
        if tot < 1 or tot > 8:
            continue
        exp_acc = 0.0
        for ci, ki in zip(confs, (k0, k1, k2)):
            s = 1.0
            for j in range(ki):
                s *= ci[j]
                exp_acc += s
        cost = draft_ms + verify_cost(non_draft + tot)
        tps = (float(len(confs)) + exp_acc) / cost
        if tps > best_tps + 1e-12:
            best_tps = tps
            best_alloc = (k0, k1, k2)
            best_exp = exp_acc

    assert decision.per_req_budgets == best_alloc
    assert decision.expected_accepted == pytest.approx(best_exp, rel=1e-9, abs=1e-9)
    assert decision.predicted_toks_per_ms == pytest.approx(best_tps, rel=1e-9, abs=1e-9)
    # High-confidence req 0 & req 2 must receive strictly more budget than low-confidence req 1
    assert decision.per_req_budgets[0] > decision.per_req_budgets[1]
    assert decision.per_req_budgets[2] >= decision.per_req_budgets[1]


def test_choose_batched_verify_budget_bonus_clamping_and_fallback() -> None:
    """Verifies bonus-token accounting, min/max clamping, empty batch, and NaN fallback."""
    # Empty batch
    empty = choose_batched_verify_budget(
        [],
        non_draft_tokens=0,
        max_draft_budget=4,
        draft_cost_ms=1.0,
        verify_cost_fn=lambda m: 10.0 + m,
    )
    assert empty.total_draft_budget == 0
    assert empty.per_req_budgets == ()
    assert empty.expected_accepted == 0.0
    assert empty.predicted_toks_per_ms == 0.0

    # Zero max budget clamps to 0 while accounting for num_reqs bonus tokens
    d0 = choose_batched_verify_budget(
        [[0.9, 0.9], [0.8, 0.8]],
        non_draft_tokens=2,
        max_draft_budget=0,
        draft_cost_ms=0.5,
        verify_cost_fn=lambda m: 9.5,
    )
    assert d0.total_draft_budget == 0
    assert d0.per_req_budgets == (0, 0)
    assert d0.predicted_cost_ms == pytest.approx(10.0)
    assert d0.predicted_toks_per_ms == pytest.approx(2.0 / 10.0)

    # Non-finite confidence triggers alpha_fallback cleanly
    d_nan = choose_batched_verify_budget(
        [[float("nan"), 0.9], [0.8, float("inf")]],
        non_draft_tokens=2,
        max_draft_budget=4,
        min_draft_budget=2,
        draft_cost_ms=0.0,
        verify_cost_fn=lambda m: 10.0,
        alpha_fallback=0.6,
        conf_blend=0.5,
    )
    assert d_nan.used_fallback is True
    assert d_nan.total_draft_budget == 4
    # Expected survival for req 0: p0=0.6, p1=0.5*0.6+0.5*0.9=0.75 -> s0=0.6, s1=0.45
    # Expected survival for req 1: p0=0.5*0.6+0.5*0.8=0.7, p1=0.6 -> s0=0.7, s1=0.42
    assert d_nan.expected_accepted == pytest.approx(0.6 + 0.45 + 0.7 + 0.42, rel=1e-6)


def test_adaptive_k_controller_choose_batched_budget_online_calibration() -> None:
    """AdaptiveKController.choose_batched_budget tracks live latency and alpha_ema calibration."""
    bw = MoEBandwidthModel(
        num_layer_visits=48,
        hidden_size=2304,
        n_routed_experts=64,
        num_experts_per_tok=6,
        intermediate_size=1536,
        vocab_size=201024,
        tp_size=1,
    )
    ctrl = AdaptiveKController(
        verify_lens=(3, 5, 8),
        bw_model=bw,
        conf_blend=0.5,
        init_ar_ms=10.0,
    )

    # Calibrate with high acceptance and cheap verify scaling -> should allocate large budget
    for _ in range(6):
        ctrl.observe(k_draft=7, k_verify=7, accepted=7, draft_ms=1.0, verify_ms=11.0)
    ctrl.observe(k_draft=0, k_verify=0, accepted=0, draft_ms=0.0, verify_ms=10.0)
    high_dec = ctrl.choose_batched_budget([[0.92, 0.90, 0.88], [0.85, 0.80, 0.75]])
    assert high_dec.total_draft_budget >= 4
    assert sum(high_dec.per_req_budgets) == high_dec.total_draft_budget

    # Calibrate with very low acceptance and steep verify cost -> should drastically cut budget
    for _ in range(12):
        ctrl.observe(k_draft=7, k_verify=7, accepted=0, draft_ms=2.0, verify_ms=35.0)
    low_dec = ctrl.choose_batched_budget(
        [[0.15, 0.10, 0.05], [0.12, 0.08, 0.05]],
        verify_cost_fn=lambda m: 10.0 + 6.0 * float(m),
    )
    assert low_dec.total_draft_budget < high_dec.total_draft_budget


# ---------------------------------------------------------------------------
# 2. Lossless Leviathan Stochastic Verification + Lazy Single-Row q_r
# ---------------------------------------------------------------------------


def test_leviathan_lazy_q_row_call_count_and_exact_distribution() -> None:
    """Lazy q_r calls callback 0x on full accept, 1x on reject, and matches exact p distribution."""
    cont = _load_continuous_module()
    leviathan_verify = cont.leviathan_verify_stochastic

    torch.manual_seed(42)
    vocab = 12
    k_len = 4
    temp = 0.8

    # Construct target logits
    p_logits = torch.randn((k_len + 1, vocab), dtype=torch.float32)

    # Case A: Full acceptance (p == q everywhere, all draft tokens accepted -> 0 lazy calls!)
    calls_full: list[int] = []
    exact_q_rows = torch.softmax(p_logits[:k_len] / temp, dim=-1)
    draft_toks_full = [int(exact_q_rows[j].argmax().item()) for j in range(k_len)]
    draft_qs_full = [float(exact_q_rows[j, draft_toks_full[j]].item()) for j in range(k_len)]
    acc_f, _bonus_f = leviathan_verify(
        p_logits,
        draft_toks_full,
        draft_qs_full,
        temp,
        lazy_q_row_fn=lambda r: (calls_full.append(r), exact_q_rows[r])[1],
        gen=torch.Generator().manual_seed(7),
        gen_cpu=torch.Generator().manual_seed(8),
    )
    assert acc_f == k_len
    assert calls_full == [], "Full acceptance must materialize 0 full-vocab q rows"

    # Case B: Guaranteed rejection at position r=1 -> lazy callback called ONCE with r=1
    # Bit-for-bit match against full precomputed q_rows!
    p_rej = torch.full((k_len + 1, vocab), -10.0)
    p_rej[0, 3] = 10.0  # pos 0 accepts token 3
    p_rej[1, 5] = 10.0  # pos 1 strongly prefers token 5, rejects token 2
    q_rej = torch.full((k_len, vocab), 1e-4)
    q_rej[0, 3] = 0.99
    q_rej[0] = q_rej[0] / q_rej[0].sum()
    q_rej[1, 2] = 0.99
    q_rej[1] = q_rej[1] / q_rej[1].sum()
    q_rej[2] = torch.full((vocab,), 1.0 / vocab)
    q_rej[3] = torch.full((vocab,), 1.0 / vocab)

    calls_rej: list[int] = []
    d_toks_rej = [3, 2, 0, 1]
    d_qs_rej = [float(q_rej[j, d_toks_rej[j]].item()) for j in range(k_len)]
    acc_lazy, bonus_lazy = leviathan_verify(
        p_rej,
        d_toks_rej,
        d_qs_rej,
        1.0,
        lazy_q_row_fn=lambda r: (calls_rej.append(r), q_rej[r])[1],
        gen=torch.Generator().manual_seed(101),
        gen_cpu=torch.Generator().manual_seed(202),
    )
    acc_full_q, bonus_full_q = leviathan_verify(
        p_rej,
        d_toks_rej,
        d_qs_rej,
        1.0,
        draft_pr_rows=[q_rej[j] for j in range(k_len)],
        gen=torch.Generator().manual_seed(101),
        gen_cpu=torch.Generator().manual_seed(202),
    )
    assert acc_lazy == 1
    assert calls_rej == [1], f"Expected exactly 1 lazy q_r call at r=1, got {calls_rej}"
    assert (acc_lazy, bonus_lazy) == (acc_full_q, bonus_full_q)

    # Case C: Statistical exactness (1-token Leviathan sampling == exact p over 15,000 draws)
    p_lg_1 = torch.tensor([[1.8, 0.5, -0.3, 1.1, -1.2, 0.2], [0.0] * 6], dtype=torch.float32)
    q_lg_1 = torch.tensor([[-0.4, 1.6, 0.9, -0.2, 0.7, -0.5]], dtype=torch.float32)
    p_true = torch.softmax(p_lg_1[0], dim=-1)
    q_true = torch.softmax(q_lg_1[0], dim=-1)

    n_trials = 12000
    counts = torch.zeros(6, dtype=torch.float64)
    gen_d = torch.Generator().manual_seed(1234)
    gen_v = torch.Generator().manual_seed(5678)
    gen_u = torch.Generator().manual_seed(9012)
    lazy_calls = 0

    def _lazy_one(r: int) -> torch.Tensor:
        nonlocal lazy_calls
        assert r == 0
        lazy_calls += 1
        return q_true

    for _ in range(n_trials):
        x_d = int(torch.multinomial(q_true, 1, generator=gen_d).item())
        acc, bonus = leviathan_verify(
            p_lg_1,
            [x_d],
            [float(q_true[x_d].item())],
            1.0,
            lazy_q_row_fn=_lazy_one,
            gen=gen_v,
            gen_cpu=gen_u,
        )
        emitted = x_d if acc == 1 else bonus
        counts[emitted] += 1.0

    emp = (counts / n_trials).float()
    max_err = float((emp - p_true).abs().max().item())
    assert max_err < 0.02, f"Leviathan empirical distribution diverged from p: max_err={max_err}"
    assert 0 < lazy_calls < n_trials


def test_mtp_compute_markov_q_row_and_vocab_parallel_markov() -> None:
    """compute_markov_q_row matches full step_folded_bias and vocab_parallel_markov stays on Metal."""
    torch.manual_seed(11)
    cfg = Inkling2MTPConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        local_layer_ids=(0,),
        block_size=5,
        markov_rank=8,
        target_layer_ids=(0,),
        vocab_size=40,
        padded_vocab_size=48,
        final_logit_softcapping=30.0,
    )
    mh = FoldedMarkovHead(cfg.hidden_size, cfg.padded_vocab_size, cfg.markov_rank).eval()
    lm_w = torch.randn((cfg.padded_vocab_size, cfg.hidden_size), dtype=torch.bfloat16) * 0.2
    mh.fold(lm_w[: cfg.vocab_size], valid_vocab_size=cfg.vocab_size)

    # Build a lightweight drafter instance (no Metal compilation required for pure method test)
    drafter = Inkling2MTPDrafter(
        cfg,
        ctx_step=None,  # type: ignore[arg-type]
        ctx_chunk_step=None,
        block_step=None,  # type: ignore[arg-type]
        markov_head=mh,
        max_seq=32,
        eff_block_size=cfg.block_size,
        ctx_chunk=1,
        weight_codec=StorageCodec.BF16,
        kv_policy=MixedKVPolicy(hot_codec=StorageCodec.HAD_INT8, cold_codec=StorageCodec.HAD_INT4),
        vocab_parallel=True,
        vocab_parallel_markov=True,
    )
    assert drafter.kv_policy is not None
    assert drafter.kv_policy.cold_codec == StorageCodec.HAD_INT4
    assert drafter.vocab_parallel_markov is True

    h_slots = torch.randn((4, cfg.hidden_size), dtype=torch.bfloat16) * 0.3
    base_logits = torch.nn.functional.linear(h_slots, lm_w[: cfg.vocab_size])
    drafter.last_f_rnn = torch.randn((1, cfg.hidden_size), dtype=torch.bfloat16) * 0.2
    anchor = 5
    drafts = [11, 22, 7, 3]
    temp = 0.7

    # Reference full K-step computation
    state = torch.zeros((1, mh.markov_rank), dtype=h_slots.dtype)
    prev = torch.tensor([anchor], dtype=torch.long)
    ref_qs: list[torch.Tensor] = []
    for pos in range(4):
        state, bias = mh.step_folded_bias(state, prev, h_slots[pos : pos + 1], drafter.last_f_rnn)
        raw = base_logits[pos].float() + bias[0, : cfg.vocab_size].float()
        lg = cfg.final_logit_softcapping * torch.tanh(raw / cfg.final_logit_softcapping)
        ref_qs.append(torch.softmax(lg / temp, dim=-1))
        prev = torch.tensor([drafts[pos]], dtype=torch.long)

    # Lazy single-row computation at pos=2 (both with and without precomputed base_logits)
    q2_with_base = drafter.compute_markov_q_row(
        h_slots, base_logits, drafts, 2, temp, anchor_token_id=anchor
    )
    q2_no_base = drafter.compute_markov_q_row(
        h_slots, None, drafts, 2, temp, anchor_token_id=anchor, lm_head_weight=lm_w
    )
    assert torch.allclose(q2_with_base, ref_qs[2], atol=1e-5, rtol=1e-4)
    assert torch.allclose(q2_no_base, ref_qs[2], atol=1e-5, rtol=1e-4)

    # Verify _CompiledDSparkBlockStep honors vocab_parallel_markov=True
    blk_vp = _CompiledDSparkBlockStep(
        cfg,
        max_seq=32,
        eff_block_size=cfg.block_size,
        world_size=2,
        rank=1,
        vocab_parallel=True,
        vocab_parallel_markov=True,
        include_unembed=True,
        enable_markov_metal=True,
    )
    assert blk_vp.vocab_parallel is True
    assert blk_vp.vocab_parallel_markov is True
    assert blk_vp.enable_markov_metal is True
    assert blk_vp.fold_weight is not None
    assert blk_vp.fold_weight.shape == (blk_vp.vocab_end - blk_vp.vocab_start, cfg.markov_rank)

    # Verify shard reduction merges global token IDs accurately
    s0_ids = torch.tensor([[1, 2], [0, 3]], dtype=torch.int32)
    s0_sc = torch.tensor([[2.0, 1.0], [4.0, 0.5]], dtype=torch.float32)
    s1_ids = torch.tensor([[4, 0], [1, 2]], dtype=torch.int32)
    s1_sc = torch.tensor([[3.5, 0.2], [1.0, 0.1]], dtype=torch.float32)
    g_toks, g_probs = Inkling2MTPDrafter.reduce_vocab_parallel_markov_shards(
        [s0_ids, s1_ids], [s0_sc, s1_sc], [0, 20], temperature=0.0
    )
    assert g_toks.tolist() == [24, 0]
    assert all(0.0 < float(p) <= 1.0 for p in g_probs.tolist())


# ---------------------------------------------------------------------------
# 3. Inkling2DFly2Draft Compiled Wrapper + MixedKVPolicy + Batched Proposal
# ---------------------------------------------------------------------------


def test_dfly2_compiled_wrapper_kv_policy_and_mtp_batched_proposal() -> None:
    """Tests Inkling2DFly2Draft compiled wrapper, MixedKVPolicy propagation, and MTP B>=2 drafting."""
    torch.manual_seed(17)
    kv_pol = MixedKVPolicy(
        bos_codec=StorageCodec.BF16,
        hot_codec=StorageCodec.HAD_INT8,
        cold_codec=StorageCodec.HAD_INT4,
        hot_window_pages=4,
    )
    d_cfg = DFly2DraftConfig(
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        d_rel=4,
        rel_extent=32,
        vocab_size=64,
        padded_vocab_size=64,
        block_size=4,
        target_tap_visits=(0, 1),
        indexer_heads=2,
        indexer_dim=8,
        local_window=8,
        bos_sink=2,
        sparse_far_k=4,
        markov_rank=16,
        enable_markov_head=True,
        kv_policy=kv_pol,
    )
    dfly = Inkling2DFly2Draft(d_cfg).eval()
    assert dfly.kv_policy == kv_pol

    lm_w = torch.randn((d_cfg.padded_vocab_size, d_cfg.hidden_size), dtype=torch.bfloat16) * 0.2
    emb_w = torch.randn((d_cfg.padded_vocab_size, d_cfg.hidden_size), dtype=torch.bfloat16) * 0.2
    emb_norm = torch.ones((d_cfg.hidden_size,), dtype=torch.bfloat16)

    # Eager wrapper preserves MixedKVPolicy and supports B=1 & B=2 drafting
    wrapped_eager = compile_inkling2_dfly2_drafter(
        dfly, max_batch=4, kv_policy=kv_pol, compile_metal=False
    )
    assert isinstance(wrapped_eager, CompiledDFly2Drafter)
    assert wrapped_eager.kv_policy == kv_pol
    assert wrapped_eager.compiled_metal is False

    ctx_k = torch.randn((6, d_cfg.num_kv_heads, d_cfg.head_dim), dtype=torch.bfloat16)
    ctx_v = torch.randn((6, d_cfg.num_kv_heads, d_cfg.head_dim), dtype=torch.bfloat16)
    ctx_pos = torch.arange(6, dtype=torch.long)
    taps_1 = torch.randn((1, len(d_cfg.target_tap_visits), d_cfg.hidden_size), dtype=torch.bfloat16)

    toks_1, probs_1 = wrapped_eager.propose_block(
        3, 6, taps_1, ctx_k, ctx_v, ctx_pos, emb_w, emb_norm, lm_w, temperature=0.0
    )
    assert len(toks_1) == d_cfg.block_size - 1
    assert probs_1.shape == (d_cfg.block_size - 1,)

    taps_b = torch.randn((3, len(d_cfg.target_tap_visits), d_cfg.hidden_size), dtype=torch.bfloat16)
    toks_b, probs_b = wrapped_eager.propose_batched_blocks(
        [3, 7, 11],
        [6, 6, 6],
        taps_b,
        ctx_k,
        ctx_v,
        ctx_pos,
        emb_w,
        emb_norm,
        lm_w,
        temperatures=[0.0, 0.7, 0.0],
    )
    assert toks_b.shape == (3, d_cfg.block_size - 1)
    assert probs_b.shape == (3, d_cfg.block_size - 1)
    assert torch.all((probs_b > 0.0) & (probs_b <= 1.0))
    wrapped_eager.close()

    # Compiled Metal 4 path attempt (compiles CompiledShapeFamily if Metal host, else falls back cleanly)
    wrapped_metal = compile_inkling2_dfly2_drafter(
        dfly,
        max_batch=3,
        kv_policy=kv_pol,
        compile_metal=True,
        lm_head_weight=lm_w,
    )
    try:
        assert wrapped_metal.kv_policy == kv_pol
        toks_m, probs_m = wrapped_metal.propose_batched_blocks(
            [3, 7],
            [6, 6],
            taps_b[:2],
            ctx_k,
            ctx_v,
            ctx_pos,
            emb_w,
            emb_norm,
            lm_w,
            temperatures=0.0,
        )
        assert toks_m.shape == (2, d_cfg.block_size - 1)
        assert probs_m.shape == (2, d_cfg.block_size - 1)
        if wrapped_metal.compiled_metal:
            assert wrapped_metal.batch_family is not None
            assert 2 in wrapped_metal.batch_family.compiled_sizes
            assert wrapped_metal.batch_family._kv_policy == kv_pol
    finally:
        wrapped_metal.close()

    # Inkling2MTPDrafter.propose_batched_blocks with B >= 2
    mtp_cfg = Inkling2MTPConfig(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        local_layer_ids=(0,),
        block_size=5,
        markov_rank=16,
        target_layer_ids=(0,),
        vocab_size=64,
        padded_vocab_size=64,
        kv_policy=kv_pol,
    )
    mh = FoldedMarkovHead(mtp_cfg.hidden_size, mtp_cfg.padded_vocab_size, mtp_cfg.markov_rank).eval()
    mh.fold(lm_w[: mtp_cfg.vocab_size], valid_vocab_size=mtp_cfg.vocab_size)
    mtp = Inkling2MTPDrafter(
        mtp_cfg,
        ctx_step=None,  # type: ignore[arg-type]
        ctx_chunk_step=None,
        block_step=None,  # type: ignore[arg-type]
        markov_head=mh,
        max_seq=32,
        eff_block_size=mtp_cfg.block_size,
        ctx_chunk=1,
        weight_codec=StorageCodec.BF16,
        kv_policy=kv_pol,
    )
    h_batch = torch.randn((3, mtp_cfg.block_size - 1, mtp_cfg.hidden_size), dtype=torch.bfloat16) * 0.25
    b_toks, b_confs, b_logits = mtp.propose_batched_blocks(
        h_batch,
        [2, 9, 15],
        active_k=3,
        temperatures=[0.0, 0.8, 0.5],
        return_logits_on_reject=True,
        lm_head_weight=lm_w,
    )
    assert b_toks.shape == (3, 3)
    assert b_confs.shape == (3, 3)
    assert b_logits is not None and b_logits.shape == (3, 3, mtp_cfg.vocab_size)
    assert torch.all((b_confs > 0.0) & (b_confs <= 1.0))


# ---------------------------------------------------------------------------
# 4. Continuous Scheduler: Stochastic Lazy-q, AdaptiveKController, Batched DSpark, Resync
# ---------------------------------------------------------------------------


class _FakeGraph:
    def __init__(
        self,
        state_tensors: dict[str, torch.Tensor],
        out_fn: Any,
        ms: float = 4.0,
    ) -> None:
        self._states = state_tensors
        self._state_meta = {
            k: (i, tuple(t.shape), t.dtype) for i, (k, t) in enumerate(state_tensors.items())
        }
        self._out_fn = out_fn
        self._ms = ms
        self._last_outs: list[torch.Tensor] = []

    def state_view(self, name: str) -> torch.Tensor:
        return self._states[name]

    def run(self, n_steps: int = 1, warm_steps: int = 0) -> tuple[float, float, float]:
        del n_steps, warm_steps
        self._last_outs = self._out_fn(self._states)
        return self._ms, self._ms, self._ms

    def output_views(self) -> list[torch.Tensor]:
        return self._last_outs


class _FakeTokenizer:
    eos_token_id = 99
    bos_token_id = 1

    def convert_tokens_to_ids(self, tok: str) -> int:
        del tok
        return -1

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(str(x) for x in ids)


def _make_fake_scheduler(cont: Any, draft: Any, verify_logits_fn: Any, *, vocab: int = 16, hidden: int = 8) -> Any:
    n_visits = 2
    n_taps = 1
    v_len = 4
    max_pages = 16
    cfg = SimpleNamespace(
        hidden_size=hidden,
        num_layer_visits=n_visits,
        num_hidden_layers=n_visits,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        vocab_size=vocab,
        padded_vocab_size=vocab,
        log_scaling_n_floor=None,
        log_scaling_alpha=0.1,
    )

    def _conv_states(b: int | None = None) -> dict[str, torch.Tensor]:
        if b is None:
            return {nm: torch.zeros((n_visits, hidden, 3), dtype=torch.bfloat16) for nm in cont.CONV_STATE_NAMES}
        return {nm: torch.zeros((n_visits, b, hidden, 3), dtype=torch.bfloat16) for nm in cont.CONV_STATE_NAMES}

    dec_states = {
        "tok": torch.zeros((1,), dtype=torch.int32),
        "slot_mapping": torch.zeros((1,), dtype=torch.int64),
        "seq_lens": torch.ones((1,), dtype=torch.int32),
        "block_table": torch.zeros((1, max_pages), dtype=torch.int32),
        **_conv_states(None),
    }
    cg_dec = _FakeGraph(
        dec_states,
        lambda st: [
            verify_logits_fn(1, st),
            torch.zeros((n_taps, 1, hidden), dtype=torch.bfloat16),
        ],
        ms=5.0,
    )

    ver_states = {
        "tok": torch.zeros((v_len,), dtype=torch.int32),
        "slot_mapping": torch.zeros((v_len,), dtype=torch.int64),
        "seq_lens": torch.ones((1,), dtype=torch.int32),
    }
    cg_ver = _FakeGraph(
        ver_states,
        lambda st: [
            verify_logits_fn(v_len, st),
            torch.zeros((n_taps, v_len, hidden), dtype=torch.bfloat16),
        ],
        ms=7.0,
    )

    batch_owner = _FakeGraph(
        {
            "tok": torch.zeros((2,), dtype=torch.int32),
            "slot_mapping": torch.zeros((2,), dtype=torch.int64),
            "seq_lens": torch.ones((2,), dtype=torch.int32),
            "tau": torch.ones((2,), dtype=torch.float32),
            "block_table": torch.zeros((2, max_pages), dtype=torch.int32),
            **_conv_states(2),
        },
        lambda st: [
            verify_logits_fn(2, st),
            torch.zeros((n_taps, 2, hidden), dtype=torch.bfloat16),
        ],
        ms=6.0,
    )

    class _FakeFamily:
        min_size = 1
        max_size = 2

        def for_size(self, s: int) -> _FakeGraph:
            del s
            return batch_owner

    bundle = {
        "config": cfg,
        "decode": cg_dec,
        "verify": cg_ver,
        "verify_buckets": {v_len: cg_ver},
        "batch_decode_family": _FakeFamily(),
        "max_batch_size": 2,
        "page_size": 16,
        "max_seq_len": 256,
        "verify_len": v_len,
        "gpu_tau": True,
        "tap_visits": (48,),
    }
    sched = cont.Inkling2ContinuousScheduler(bundle, _FakeTokenizer(), draft=draft)
    sched.close()  # stop background thread so unit test drives locked methods deterministically
    return sched


def test_continuous_scheduler_stochastic_lazy_q_adaptive_k_batched_and_resync() -> None:
    """Verifies stochastic Metal 4 lazy-q path, AdaptiveKController, batched DSpark, and resync."""
    cont = _load_continuous_module()
    vocab = 16
    hidden = 8

    class _FakeMetalStochDraft:
        markov_on_metal = True
        write_markov_logits = False
        eff_block_size = 4
        cfg = SimpleNamespace(
            hidden_size=hidden,
            num_hidden_layers=1,
            intermediate_size=16,
            markov_rank=8,
            final_logit_softcapping=30.0,
        )
        block_step = SimpleNamespace(_state_meta={"temp_buf": (0, (1,), torch.float32)})
        markov_head = None

        def __init__(self) -> None:
            self.lazy_q_calls: list[int] = []
            self.run_block_once_calls = 0
            self.propose_stoch_calls = 0
            self.batched_calls = 0
            self.reset_calls = 0
            self.append_calls = 0
            self.q_rows = torch.full((3, vocab), 1e-4)
            # Pos 0 matches token 4 with high prob; pos 1 proposes token 2 (which verifier rejects!)
            self.q_rows[0, 4] = 0.99
            self.q_rows[0] /= self.q_rows[0].sum()
            self.q_rows[1, 2] = 0.99
            self.q_rows[1] /= self.q_rows[1].sum()
            self.q_rows[2, 6] = 0.99
            self.q_rows[2] /= self.q_rows[2].sum()

        def reset_cache(self) -> None:
            self.reset_calls += 1

        def append_context(self, taps: torch.Tensor, start_pos: int = 0) -> float:
            del taps, start_pos
            self.append_calls += 1
            return 0.1

        def _run_block_once(self, *args: Any, **kwargs: Any) -> Any:
            self.run_block_once_calls += 1
            raise AssertionError("Should not fall back to _run_block_once when markov_on_metal + lazy_q!")

        def propose_block_stochastic_lazy_q(
            self, anchor_tok: int, pos: int, *, active_k: int = 3, temperature: float = 1.0
        ) -> tuple[list[int], list[float], None]:
            del anchor_tok, pos, temperature
            self.propose_stoch_calls += 1
            toks = [4, 2, 6][:active_k]
            qs = [float(self.q_rows[j, toks[j]].item()) for j in range(len(toks))]
            return toks, qs, None

        def compute_single_q_row(
            self, pos_idx: int, *, temperature: float = 1.0, device: Any = None
        ) -> torch.Tensor:
            del temperature
            self.lazy_q_calls.append(int(pos_idx))
            return self.q_rows[int(pos_idx)].to(device=device)

        def propose_batched_blocks(
            self,
            h_batch: torch.Tensor,
            anchor_toks: list[int],
            *,
            active_k: int | None = None,
            temperatures: list[float] | None = None,
            return_logits_on_reject: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, None]:
            del h_batch, temperatures, return_logits_on_reject
            self.batched_calls += 1
            b = len(anchor_toks)
            k = active_k or 3
            toks = torch.tensor([[4, 5, 6][:k]] * b, dtype=torch.int32)
            confs = torch.tensor([[0.95, 0.90, 0.85][:k]] * b, dtype=torch.float32)
            return toks, confs, None

    # Target verifier strongly accepts pos 0 (tok 4), strongly rejects pos 1 (prefers tok 7 over tok 2)
    def _verify_logits(n_toks: int, _st: dict[str, torch.Tensor]) -> torch.Tensor:
        lg = torch.full((n_toks, vocab), -10.0, dtype=torch.float32)
        if n_toks >= 1:
            lg[0, 4] = 10.0
        if n_toks >= 2:
            lg[1, 7] = 10.0
        if n_toks >= 3:
            lg[2, 6] = 10.0
        if n_toks >= 4:
            lg[3, 8] = 10.0
        return lg

    draft = _FakeMetalStochDraft()
    sched = _make_fake_scheduler(cont, draft, _verify_logits, vocab=vocab, hidden=hidden)
    assert sched.adaptive_k is not None

    req = cont._BatchReq(
        req_id="r1",
        prompt_ids=[1, 2, 3],
        max_gen=16,
        temperature=0.8,
        seed=42,
        use_speculative=True,
        pos=3,
        phys_pages=[1],
        next_input_tok=3,
        draft_synced=True,
        gen=torch.Generator(device=sched.sample_device).manual_seed(42),
        gen_cpu=torch.Generator(device="cpu").manual_seed(99),
        all_taps=[torch.zeros((3, 1, hidden), dtype=torch.bfloat16)],
    )
    done = sched._step_single_dspark_locked(req)
    assert not done
    assert draft.propose_stoch_calls == 1
    assert draft.run_block_once_calls == 0
    assert draft.lazy_q_calls == [1], f"Expected single lazy q_r call at r=1, got {draft.lazy_q_calls}"
    assert req.spec_accepted == 1
    assert req.emitted == [4, 7]
    assert sched.adaptive_k.state.total_steps == 1

    # Verify _resync_draft_locked restores draft_synced=True after returning from batched pause
    req.draft_synced = False
    req.slot_idx = 0
    resynced = sched._resync_draft_locked(req)
    assert resynced is True
    assert req.draft_synced is True
    assert req.slot_idx == -1
    assert sched.stats["draft_resyncs"] == 1
    assert draft.reset_calls == 1

    # Verify _step_batched_dspark_locked runs B=2 batched speculation with AdaptiveKController
    req_a = cont._BatchReq(
        req_id="ba",
        prompt_ids=[1, 2],
        max_gen=16,
        temperature=0.0,
        seed=None,
        use_speculative=True,
        pos=2,
        phys_pages=[2],
        next_input_tok=2,
        last_h_slots=torch.zeros((3, hidden), dtype=torch.bfloat16),
    )
    req_b = cont._BatchReq(
        req_id="bb",
        prompt_ids=[1, 3],
        max_gen=16,
        temperature=0.0,
        seed=None,
        use_speculative=True,
        pos=2,
        phys_pages=[3],
        next_input_tok=3,
        last_h_slots=torch.zeros((3, hidden), dtype=torch.bfloat16),
    )
    assert sched._can_step_batched_dspark([req_a, req_b]) is True
    finished = sched._step_batched_dspark_locked([req_a, req_b])
    assert finished == []
    assert draft.batched_calls == 1
    assert sched.stats["batched_spec_steps"] == 1
    assert req_a.spec_verify_steps == 1
    assert req_b.spec_verify_steps == 1
    assert req_a.emitted == [4, 7]
    assert req_b.emitted == [4, 7]


def test_continuous_scheduler_write_markov_logits_does_not_double_apply_markov() -> None:
    """When write_markov_logits=True, fallback path must NOT re-run markov_head.step_folded_bias."""
    cont = _load_continuous_module()
    vocab = 16
    hidden = 8

    class _BoomMarkovHead:
        dflare_norm = torch.ones((hidden,), dtype=torch.bfloat16)
        fold_weight = None
        fold_bias = None
        markov_rank = 8

        def to(self, _dev: Any) -> _BoomMarkovHead:
            return self

        def step_folded_bias(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("step_folded_bias must NOT run when write_markov_logits=True")

    class _WriteLogitsDraft:
        markov_on_metal = True
        write_markov_logits = True
        eff_block_size = 4
        cfg = SimpleNamespace(
            hidden_size=hidden,
            num_hidden_layers=1,
            intermediate_size=16,
            markov_rank=8,
            final_logit_softcapping=30.0,
        )
        # Deliberately omit temp_buf / propose_block_stochastic_lazy_q to hit fallback branch
        block_step = SimpleNamespace(_state_meta={})
        markov_head = _BoomMarkovHead()
        last_f_rnn = torch.zeros((1, hidden), dtype=torch.bfloat16)

        def append_context(self, taps: torch.Tensor, start_pos: int = 0) -> float:
            del taps, start_pos
            return 0.0

        def _run_block_once(self, anchor_tok: int, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
            del anchor_tok, pos
            h_empty = torch.empty((3, hidden), dtype=torch.bfloat16)
            post_markov_lg = torch.full((3, vocab), -5.0, dtype=torch.float32)
            post_markov_lg[0, 4] = 8.0
            post_markov_lg[1, 7] = 8.0
            post_markov_lg[2, 6] = 8.0
            return h_empty, post_markov_lg

    def _verify_logits(n_toks: int, _st: dict[str, torch.Tensor]) -> torch.Tensor:
        lg = torch.full((n_toks, vocab), -5.0, dtype=torch.float32)
        if n_toks >= 1:
            lg[0, 4] = 8.0
        if n_toks >= 2:
            lg[1, 7] = 8.0
        if n_toks >= 3:
            lg[2, 6] = 8.0
        if n_toks >= 4:
            lg[3, 9] = 8.0
        return lg

    sched = _make_fake_scheduler(cont, _WriteLogitsDraft(), _verify_logits, vocab=vocab, hidden=hidden)
    req = cont._BatchReq(
        req_id="wml",
        prompt_ids=[1, 2],
        max_gen=16,
        temperature=0.7,
        seed=7,
        use_speculative=True,
        pos=2,
        phys_pages=[1],
        next_input_tok=2,
        draft_synced=True,
        gen=torch.Generator(device=sched.sample_device).manual_seed(7),
        gen_cpu=torch.Generator(device="cpu").manual_seed(13),
    )
    done = sched._step_single_dspark_locked(req)
    assert not done
    assert req.spec_verify_steps == 1
    assert len(req.emitted) >= 1

