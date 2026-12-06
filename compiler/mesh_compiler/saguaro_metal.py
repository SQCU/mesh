"""Saguaro / SSD (Speculative Speculative Decoding) Async Runner for Compiled Metal 4 Graphs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import platform
import threading
import time
from typing import Any

import torch
import torch.nn.functional as F

from .basis_gauge_types import IndirectMode
from .codec_registry import DataDomain, StorageCodec
from .fx_metal import CompiledFXMetal
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import M5_MAX_NODE, NodeArch
from .inkling2_compiled import compute_tau, reset_inkling2_state
from .inkling2_draft import Inkling2MTPDrafter, Inkling2SpeculativeRunner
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
from .solver_dispatch import IndirectGridSpec
from .tile_monoid_ir import IndirectTileDomain, RaggedExtent


@dataclass
class SaguaroConfig:
    K: int = 7
    budget: int = 8
    a_p_prior: float = 0.7
    r_prior: float = 0.5
    sigma_c: float = 1.0
    sigma_f: int = 0
    temperature: float = 0.0
    draft_temperature: float = 1.0
    seed: int = 7
    overlap: bool = True
    calibrate: bool = False
    cache_dtype: torch.dtype = torch.float32


def saguaro_fanout_allocation(budget: int, k: int, a_p: float = 0.7, r: float = 0.5) -> list[int]:
    """Saguaro Theorem 12 geometric fan-out allocation F_0..F_K summing to `budget`."""
    b = max(0, int(budget))
    n = int(k) + 1
    if b == 0:
        return [0] * n
    a = min(max(float(a_p), 1e-6), 1.0 - 1e-6)
    rr = max(float(r), 0.0)
    w = [a ** (j / (1.0 + rr)) for j in range(k)]
    w.append((a ** (k / (1.0 + rr))) * ((1.0 - a) ** (-1.0 / (1.0 + rr))))
    if b < n:
        alloc = [0] * n
        for idx in sorted(range(n), key=lambda j: w[j], reverse=True)[:b]:
            alloc[idx] = 1
        return alloc
    tot_w = sum(w)
    exact = [float(b) * wi / tot_w for wi in w]
    alloc = [max(1, int(math.floor(x))) for x in exact]
    while sum(alloc) > b:
        cand = [j for j in range(n) if alloc[j] > 1]
        if not cand:
            break
        drop = min(cand, key=lambda j: exact[j] - alloc[j])
        alloc[drop] -= 1
    while sum(alloc) < b:
        add = max(range(n), key=lambda j: exact[j] - alloc[j])
        alloc[add] += 1
    return alloc


def _mix_seed(a: int, b: int, c: int) -> int:
    z = (a + 0x9E3779B97F4A7C15 * (b + 1) + 0xBF58476D1CE4E5B9 * (c + 1)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF


def apply_sigma_temp(
    raw_logits: torch.Tensor,
    *,
    sigma_f: int = 0,
    sigma_c: float = 1.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Saguaro Def. 14 sigma_{F,C} proposal rescaling + temperature scaling."""
    row = raw_logits.float().clone()
    if temperature > 0.0 and temperature != 1.0:
        row.mul_(1.0 / float(temperature))
    if sigma_f > 0 and sigma_c < 1.0:
        if sigma_c <= 0.0:
            raise ValueError(f"Saguaro sigma_c must be in (0, 1], got {sigma_c}")
        k_top = min(int(sigma_f), int(row.shape[-1]))
        top_idx = torch.topk(row, k=k_top, dim=-1).indices
        row.scatter_add_(-1, top_idx, torch.full_like(top_idx, math.log(float(sigma_c)), dtype=torch.float32))
    return row


def _sample_proposal_row(
    raw_row: torch.Tensor,
    *,
    cfg: SaguaroConfig,
    rng: torch.Generator,
) -> tuple[int, float]:
    """Sample a draft token and its exact proposal log-probability log q'(d)."""
    if cfg.temperature <= 0.0:
        adj = apply_sigma_temp(raw_row, sigma_f=cfg.sigma_f, sigma_c=cfg.sigma_c, temperature=1.0)
        tok = int(adj.argmax(dim=-1).item())
        return tok, 0.0
    adj = apply_sigma_temp(
        raw_row, sigma_f=cfg.sigma_f, sigma_c=cfg.sigma_c, temperature=cfg.draft_temperature
    )
    log_q = F.log_softmax(adj, dim=-1)
    probs = torch.exp(log_q)
    tok = int(torch.multinomial(probs, 1, generator=rng).item())
    return tok, float(log_q[tok].item())


def _top_indices_excluding(row: torch.Tensor, count: int, exclude: int = -1) -> list[int]:
    """Top-`count` indices of 1D logits row, excluding `exclude` (Sec. 4.1.1 sent-token exclusion)."""
    v = int(row.shape[-1])
    want = min(count, v - (1 if 0 <= exclude < v else 0))
    if want <= 0:
        return []
    if 0 <= exclude < v:
        k_fetch = min(want + 1, v)
        idx = torch.topk(row.float(), k=k_fetch, dim=-1).indices.tolist()
        return [int(i) for i in idx if int(i) != exclude][:want]
    return [int(i) for i in torch.topk(row.float(), k=want, dim=-1).indices.tolist()]


@dataclass
class SaguaroChain:
    tok: list[int]
    q_tok_log: list[float]
    raw_logits: torch.Tensor  # [K + 1, V] (or empty when top_ids is populated in greedy Metal 4 mode)
    top_ids: torch.Tensor | None = None  # [K + 1, 8] int32 fast GPU top-8 candidates


@dataclass
class SaguaroRoundStats:
    n_acc: int = 0
    hit: bool = False
    verify_ms: float = 0.0
    fanout_ms: float = 0.0
    exposed_wait_ms: float = 0.0
    backup_ms: float = 0.0
    round_ms: float = 0.0
    accept_pred: list[float] = field(default_factory=list)
    accept_got: list[bool] = field(default_factory=list)


class SaguaroSpecCache:
    """Flat fixed-size outcome-keyed speculation cache (Def. 4, zero dicts)."""

    def __init__(self, cfg: SaguaroConfig, vocab_size: int) -> None:
        self.K = int(cfg.K)
        self.vocab_size = int(vocab_size)
        self.F = saguaro_fanout_allocation(cfg.budget, self.K, a_p=cfg.a_p_prior, r=cfg.r_prior)
        slot_k: list[int] = []
        slot_f: list[int] = []
        for k, fk in enumerate(self.F):
            for f in range(fk):
                slot_k.append(k)
                slot_f.append(f)
        self.slot_k = slot_k
        self.slot_f = slot_f
        self.N = len(slot_k)

        self.cand = torch.zeros((self.N,), dtype=torch.int32)
        self.tok = torch.zeros((self.N, self.K), dtype=torch.int32)
        self.q_tok = torch.zeros((self.N, self.K), dtype=torch.float32)
        self.top_ids = torch.zeros((self.N, self.K + 1, 8), dtype=torch.int32)
        self.has_top_ids = False
        self.raw_logits = (
            torch.empty((0,), dtype=cfg.cache_dtype)
            if cfg.temperature <= 0.0
            else torch.zeros((self.N, self.K + 1, self.vocab_size), dtype=cfg.cache_dtype)
        )
        self.valid = False

    def _ensure_raw_logits(self, dtype: torch.dtype) -> torch.Tensor:
        if self.raw_logits.numel() == 0:
            self.raw_logits = torch.zeros((self.N, self.K + 1, self.vocab_size), dtype=dtype)
        return self.raw_logits

    def select_candidates(self, chain: SaguaroChain) -> None:
        """Populate cand[0..N-1] from chain.top_ids or chain.raw_logits with Sec. 4.1.1 sent-token exclusion."""
        offset = 0
        for k, fk in enumerate(self.F):
            excl = int(chain.tok[k]) if k < self.K else -1
            if chain.top_ids is not None and k < int(chain.top_ids.shape[0]):
                row_ids = [int(x) for x in chain.top_ids[k].tolist() if int(x) >= 0 and int(x) != excl]
                cands = row_ids[:fk]
            else:
                cands = _top_indices_excluding(chain.raw_logits[k], fk, exclude=excl)
            for f in range(fk):
                self.cand[offset + f] = int(cands[f]) if f < len(cands) else 0
            offset += fk

    def probe(self, n_acc: int, t_star: int) -> int | None:
        if not self.valid:
            return None
        cand_list = self.cand.tolist()
        for i in range(self.N):
            if self.slot_k[i] == n_acc and cand_list[i] == t_star:
                return i
        return None

    def extract_chain(self, slot: int) -> SaguaroChain:
        if self.has_top_ids and self.raw_logits.numel() == 0:
            return SaguaroChain(
                tok=[int(x) for x in self.tok[slot].tolist()],
                q_tok_log=[float(x) for x in self.q_tok[slot].tolist()],
                raw_logits=torch.empty((0,), dtype=torch.float32),
                top_ids=self.top_ids[slot].clone(),
            )
        return SaguaroChain(
            tok=[int(x) for x in self.tok[slot].tolist()],
            q_tok_log=[float(x) for x in self.q_tok[slot].tolist()],
            raw_logits=self.raw_logits[slot].float().clone(),
            top_ids=self.top_ids[slot].clone() if self.has_top_ids else None,
        )


class SaguaroDrafter:
    """Drafter protocol for Saguaro/SSD speculator."""

    name: str = "base"

    def draft_logits_batch(
        self, histories: list[list[int]], context_hint: Any = None
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def draft_chain(
        self,
        prefix: list[int],
        k: int,
        *,
        cfg: SaguaroConfig,
        rng: torch.Generator,
        context_hint: Any = None,
    ) -> SaguaroChain:
        toks: list[int] = []
        q_logs: list[float] = []
        raw_rows: list[torch.Tensor] = []
        hist = list(prefix)
        for t in range(k + 1):
            row = self.draft_logits_batch([hist], context_hint=context_hint)[0]
            raw_rows.append(row.float())
            if t == k:
                break
            tok_t, lq_t = _sample_proposal_row(row, cfg=cfg, rng=rng)
            toks.append(tok_t)
            q_logs.append(lq_t)
            hist.append(tok_t)
        return SaguaroChain(tok=toks, q_tok_log=q_logs, raw_logits=torch.stack(raw_rows, dim=0))

    @torch.no_grad()
    def draft_fanout_into_cache(
        self,
        histories: list[list[int]],
        cache: SaguaroSpecCache,
        *,
        cfg: SaguaroConfig,
        rng: torch.Generator,
        context_hint: Any = None,
    ) -> None:
        k = cache.K
        n = cache.N
        work_hists = [list(h) for h in histories]
        for t in range(k + 1):
            rows = self.draft_logits_batch(work_hists, context_hint=context_hint)
            rl = cache._ensure_raw_logits(cfg.cache_dtype)
            rl[:, t, :].copy_(rows.to(rl.dtype))
            if t == k:
                break
            for i in range(n):
                tok_t, lq_t = _sample_proposal_row(rows[i], cfg=cfg, rng=rng)
                cache.tok[i, t] = tok_t
                cache.q_tok[i, t] = lq_t
                work_hists[i].append(tok_t)


class UniformDrafter(SaguaroDrafter):
    """Calibration oracle producing uniform logits (predicted accept = sum min(p, 1/V))."""

    name = "uniform"

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = int(vocab_size)

    def draft_logits_batch(
        self, histories: list[list[int]], context_hint: Any = None
    ) -> torch.Tensor:
        del context_hint
        return torch.zeros((len(histories), self.vocab_size), dtype=torch.float32)


class MatrixHeadDrafter(SaguaroDrafter):
    """Fast CPU/AMX token-only matrix drafter (zero GPU contention during verify CB overlap)."""

    name = "matrix_head"

    def __init__(self, vocab_size: int, dim: int = 64, seed: int = 7) -> None:
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.randn((self.vocab_size, self.dim), generator=g, dtype=torch.float32) * (self.dim**-0.5)
        self.proj = torch.randn((self.vocab_size, self.dim), generator=g, dtype=torch.float32) * (self.dim**-0.5)

    @torch.no_grad()
    def draft_logits_batch(
        self, histories: list[list[int]], context_hint: Any = None
    ) -> torch.Tensor:
        del context_hint
        last_ids = torch.tensor([h[-1] if h else 0 for h in histories], dtype=torch.long)
        x = F.embedding(last_ids.clamp(0, self.vocab_size - 1), self.emb)
        return F.linear(x, self.proj)


class CompiledMetalMTPDrafterAdapter(SaguaroDrafter):
    """Wraps compiled Metal 4 `Inkling2MTPDrafter` for Saguaro/SSD block-parallel drafting."""

    name = "compiled_metal_mtp"

    def __init__(self, drafter: Inkling2MTPDrafter) -> None:
        self.drafter = drafter
        self._lock = threading.Lock()

    def _draft_one_chain(
        self,
        prefix: list[int],
        k: int,
        *,
        cfg: SaguaroConfig,
        rng: torch.Generator,
        anchor_pos: int,
    ) -> SaguaroChain:
        anchor_tok = int(prefix[-1])
        # Fast single-CB Metal 4 path for greedy Saguaro (zero CPU Markov, zero 200K vocab copy!)
        if self.drafter.markov_on_metal and cfg.temperature <= 0.0 and (cfg.sigma_f == 0 or cfg.sigma_c >= 1.0):
            with self._lock:
                toks, top8 = self.drafter.propose_block_with_top8(anchor_tok, anchor_pos)
            n_spec = int(top8.shape[0])
            top_pad = torch.zeros((k + 1, 8), dtype=torch.int32)
            take = min(k + 1, n_spec)
            top_pad[:take].copy_(top8[:take])
            if take < k + 1:
                top_pad[take:].copy_(top8[n_spec - 1 : n_spec].expand(k + 1 - take, -1))
            tok_out = toks[:k]
            while len(tok_out) < k:
                tok_out.append(int(top8[-1, 0].item()))
            return SaguaroChain(
                tok=tok_out,
                q_tok_log=[0.0] * k,
                raw_logits=torch.empty((0,), dtype=torch.float32),
                top_ids=top_pad,
            )

        # Request k+1 raw rows: 0..k-1 for chain tokens, row k for all-accept bonus prediction
        with self._lock:
            h_slots, base_logits = self.drafter._run_block_once(anchor_tok, anchor_pos)
            per_pass = self.drafter.eff_block_size - 1
            raw_rows: list[torch.Tensor] = []
            toks_l: list[int] = []
            q_logs: list[float] = []

            if self.drafter.markov_head is not None:
                self.drafter._ensure_markov_folded()
                f_rnn = self.drafter.last_f_rnn
                state = torch.zeros((1, self.drafter.markov_head.markov_rank), dtype=h_slots.dtype)
                prev = torch.tensor([anchor_tok], dtype=torch.long)
                take = min(k + 1, per_pass)
                for j in range(take):
                    state, bias = self.drafter.markov_head.step_folded_bias(state, prev, h_slots[j : j + 1], f_rnn)
                    raw_lg = base_logits[j].float() + bias[0].float()
                    raw_rows.append(raw_lg)
                    if j < k:
                        tok_j, lq_j = _sample_proposal_row(raw_lg, cfg=cfg, rng=rng)
                        toks_l.append(tok_j)
                        q_logs.append(lq_j)
                        prev = torch.tensor([tok_j], dtype=torch.long)
                if len(raw_rows) < k + 1:
                    last_anc = toks_l[-1] if toks_l else anchor_tok
                    h2, bl2 = self.drafter._run_block_once(last_anc, anchor_pos + len(toks_l))
                    state2 = torch.zeros((1, self.drafter.markov_head.markov_rank), dtype=h2.dtype)
                    _, bias2 = self.drafter.markov_head.step_folded_bias(
                        state2, torch.tensor([last_anc], dtype=torch.long), h2[0:1], f_rnn
                    )
                    raw_rows.append(bl2[0].float() + bias2[0].float())
            else:
                take = min(k + 1, per_pass)
                for j in range(take):
                    raw_lg = base_logits[j].float()
                    raw_rows.append(raw_lg)
                    if j < k:
                        tok_j, lq_j = _sample_proposal_row(raw_lg, cfg=cfg, rng=rng)
                        toks_l.append(tok_j)
                        q_logs.append(lq_j)
                if len(raw_rows) < k + 1:
                    last_anc = toks_l[-1] if toks_l else anchor_tok
                    _, bl2 = self.drafter._run_block_once(last_anc, anchor_pos + len(toks_l))
                    raw_rows.append(bl2[0].float())

        return SaguaroChain(tok=toks_l[:k], q_tok_log=q_logs[:k], raw_logits=torch.stack(raw_rows[: k + 1], dim=0))

    @torch.no_grad()
    def draft_chain(
        self,
        prefix: list[int],
        k: int,
        *,
        cfg: SaguaroConfig,
        rng: torch.Generator,
        context_hint: Any = None,
    ) -> SaguaroChain:
        anchor_pos = int(context_hint) if isinstance(context_hint, int) else max(0, len(prefix) - 1)
        return self._draft_one_chain(prefix, k, cfg=cfg, rng=rng, anchor_pos=anchor_pos)

    @torch.no_grad()
    def draft_fanout_into_cache(
        self,
        histories: list[list[int]],
        cache: SaguaroSpecCache,
        *,
        cfg: SaguaroConfig,
        rng: torch.Generator,
        context_hint: Any = None,
    ) -> None:
        base_pos = int(context_hint) if isinstance(context_hint, int) else 0
        # Batched Metal 4 fan-out path: 1x NAX unembed + 1x fused Markov chain across ALL N anchors!
        if self.drafter.markov_on_metal and cfg.temperature <= 0.0 and (cfg.sigma_f == 0 or cfg.sigma_c >= 1.0):
            anchors = [int(h[-1]) for h in histories]
            positions = [max(base_pos, len(h) - 1) for h in histories]
            with self._lock:
                toks_b, top8_b, _ = self.drafter.propose_fanout_batch(anchors, positions)
            n_spec = int(toks_b.shape[1])
            k_take = min(cache.K, n_spec)
            cache.tok[:, :k_take].copy_(toks_b[:, :k_take])
            if k_take < cache.K:
                cache.tok[:, k_take:].copy_(toks_b[:, n_spec - 1 : n_spec].expand(-1, cache.K - k_take))
            cache.q_tok.zero_()
            t_take = min(cache.K + 1, n_spec)
            cache.top_ids[:, :t_take, :].copy_(top8_b[:, :t_take, :])
            if t_take < cache.K + 1:
                cache.top_ids[:, t_take:, :].copy_(top8_b[:, n_spec - 1 : n_spec, :].expand(-1, cache.K + 1 - t_take, -1))
            cache.has_top_ids = True
            return

        rl = cache._ensure_raw_logits(cfg.cache_dtype)
        for i, hist in enumerate(histories):
            anc_pos = max(base_pos, len(hist) - 1)
            ch = self._draft_one_chain(hist, cache.K, cfg=cfg, rng=rng, anchor_pos=anc_pos)
            cache.tok[i].copy_(torch.tensor(ch.tok, dtype=torch.int32))
            cache.q_tok[i].copy_(torch.tensor(ch.q_tok_log, dtype=torch.float32))
            rl[i].copy_(ch.raw_logits.to(rl.dtype))


class CompiledMetalARDrafterAdapter(SaguaroDrafter):
    """Wraps a compiled Metal 4 single-CB autoregressive drafter (`CompiledFXMetal`) for Saguaro/SSD."""

    name = "compiled_metal_ar"

    def __init__(
        self,
        decode_cg: CompiledFXMetal,
        vocab_size: int,
        *,
        tok_name: str = "tok",
        pos_name: str = "pos",
        kv_names: tuple[str, ...] = ("k_caches", "v_caches"),
    ) -> None:
        self.decode_cg = decode_cg
        self.vocab_size = int(vocab_size)
        self.tok_name = tok_name
        self.pos_name = pos_name
        self.kv_names = tuple(k for k in kv_names if k in decode_cg._state_meta)
        self._lock = threading.Lock()
        self._cached_prefix: list[int] = []

    def reset_cache(self) -> None:
        with self._lock:
            for k in self.kv_names:
                self.decode_cg.state_view(k).zero_()
            self._cached_prefix = []

    def _run_tok(self, tok_id: int, pos: int) -> torch.Tensor:
        self.decode_cg.state_view(self.tok_name).fill_(int(tok_id))
        self.decode_cg.state_view(self.pos_name).fill_(int(pos))
        cb = self.decode_cg.submit_step(0)
        self.decode_cg.wait_step(cb)
        return self.decode_cg.output_views()[0][0, : self.vocab_size].float().clone()

    def _sync_prefix_locked(self, prefix: list[int]) -> torch.Tensor:
        lcp = 0
        lim = min(len(self._cached_prefix), len(prefix))
        while lcp < lim and self._cached_prefix[lcp] == prefix[lcp]:
            lcp += 1
        # Replay from lcp (or last token if exact match) so we always return logits for prefix[-1]
        start = max(0, lcp - 1) if (lcp == len(prefix) and lcp > 0) else lcp
        last_lg: torch.Tensor | None = None
        for p in range(start, len(prefix)):
            last_lg = self._run_tok(prefix[p], p)
        assert last_lg is not None
        self._cached_prefix = list(prefix)
        return last_lg

    @torch.no_grad()
    def draft_logits_batch(
        self, histories: list[list[int]], context_hint: Any = None
    ) -> torch.Tensor:
        del context_hint
        rows = []
        with self._lock:
            for hist in histories:
                rows.append(self._sync_prefix_locked(hist))
        return torch.stack(rows, dim=0)

    @torch.no_grad()
    def draft_chain(
        self,
        prefix: list[int],
        k: int,
        *,
        cfg: SaguaroConfig,
        rng: torch.Generator,
        context_hint: Any = None,
    ) -> SaguaroChain:
        del context_hint
        toks: list[int] = []
        q_logs: list[float] = []
        raw_rows: list[torch.Tensor] = []
        with self._lock:
            row = self._sync_prefix_locked(prefix)
            pos = len(prefix)
            for t in range(k + 1):
                raw_rows.append(row)
                if t == k:
                    break
                tok_t, lq_t = _sample_proposal_row(row, cfg=cfg, rng=rng)
                toks.append(tok_t)
                q_logs.append(lq_t)
                row = self._run_tok(tok_t, pos)
                self._cached_prefix.append(tok_t)
                pos += 1
        return SaguaroChain(tok=toks, q_tok_log=q_logs, raw_logits=torch.stack(raw_rows, dim=0))

    @torch.no_grad()
    def draft_fanout_into_cache(
        self,
        histories: list[list[int]],
        cache: SaguaroSpecCache,
        *,
        cfg: SaguaroConfig,
        rng: torch.Generator,
        context_hint: Any = None,
    ) -> None:
        del context_hint
        for i, hist in enumerate(histories):
            ch = self.draft_chain(hist, cache.K, cfg=cfg, rng=rng)
            cache.tok[i].copy_(torch.tensor(ch.tok, dtype=torch.int32))
            cache.q_tok[i].copy_(torch.tensor(ch.q_tok_log, dtype=torch.float32))
            cache.raw_logits[i].copy_(ch.raw_logits.to(cache.raw_logits.dtype))


class SaguaroMetalSpeculator:
    """Async background Saguaro/SSD speculator overlapping the Metal 4 GPU verify CB."""

    def __init__(self, cfg: SaguaroConfig, drafter: SaguaroDrafter, vocab_size: int) -> None:
        self.cfg = cfg
        self.drafter = drafter
        self.vocab_size = int(vocab_size)
        self.cache = SaguaroSpecCache(cfg, self.vocab_size)

        self._work_ready = threading.Event()
        self._work_done = threading.Event()
        self._stop = threading.Event()
        self._pending_job: tuple[int, list[int], SaguaroChain, Any] | None = None
        self._last_fanout_ms = 0.0
        self._last_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        if self.cfg.overlap:
            self._thread = threading.Thread(target=self._worker_loop, name="saguaro-speculator", daemon=True)
            self._thread.start()

    def _run_fanout(self, round_idx: int, prefix: list[int], chain: SaguaroChain, context_hint: Any) -> float:
        t0 = time.perf_counter()
        rng = torch.Generator().manual_seed(_mix_seed(self.cfg.seed, round_idx, 0xFA0))
        self.cache.select_candidates(chain)
        cand_list = self.cache.cand.tolist()
        histories = [
            list(prefix) + list(chain.tok[: self.cache.slot_k[i]]) + [int(cand_list[i])]
            for i in range(self.cache.N)
        ]
        self.drafter.draft_fanout_into_cache(
            histories, self.cache, cfg=self.cfg, rng=rng, context_hint=context_hint
        )
        self.cache.valid = True
        return (time.perf_counter() - t0) * 1000.0

    def _worker_loop(self) -> None:
        while True:
            self._work_ready.wait()
            if self._stop.is_set():
                break
            self._work_ready.clear()
            job = self._pending_job
            self._last_error = None
            if job is not None:
                try:
                    self._last_fanout_ms = self._run_fanout(*job)
                except BaseException as exc:  # pragma: no cover
                    self._last_error = exc
                    self.cache.valid = False
            self._work_done.set()

    def start_fanout(
        self, round_idx: int, prefix: list[int], chain: SaguaroChain, context_hint: Any = None
    ) -> None:
        """Kick off background fan-out pre-drafting concurrently with the GPU verify CB."""
        self.cache.valid = False
        self._pending_job = (int(round_idx), list(prefix), chain, context_hint)
        if self.cfg.overlap:
            self._work_done.clear()
            self._work_ready.set()

    def wait_fanout(self) -> tuple[float, float]:
        """Join background fan-out; returns (fanout_ms, exposed_wait_ms)."""
        if self.cfg.overlap:
            t_wait = time.perf_counter()
            self._work_done.wait()
            exposed_ms = (time.perf_counter() - t_wait) * 1000.0
            if self._last_error is not None:
                raise self._last_error
            return self._last_fanout_ms, exposed_ms
        assert self._pending_job is not None
        fan_ms = self._run_fanout(*self._pending_job)
        return fan_ms, fan_ms

    def draft_bootstrap(self, prefix: list[int], context_hint: Any = None) -> SaguaroChain:
        rng = torch.Generator().manual_seed(_mix_seed(self.cfg.seed, 0, 0xB0))
        return self.drafter.draft_chain(prefix, self.cfg.K, cfg=self.cfg, rng=rng, context_hint=context_hint)

    def probe_or_backup(
        self,
        n_acc: int,
        t_star: int,
        committed: list[int],
        round_idx: int,
        context_hint: Any = None,
    ) -> tuple[SaguaroChain, bool, float]:
        """Outcome-keyed cache probe: HIT -> 0 ms backup; MISS -> sync backup draft (Cor. 8)."""
        slot = self.cache.probe(n_acc, t_star)
        if slot is not None:
            return self.cache.extract_chain(slot), True, 0.0
        t0 = time.perf_counter()
        rng = torch.Generator().manual_seed(_mix_seed(self.cfg.seed, round_idx, 0xBAC))
        chain = self.drafter.draft_chain(committed, self.cfg.K, cfg=self.cfg, rng=rng, context_hint=context_hint)
        return chain, False, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._stop.set()
            self._work_ready.set()
            self._thread.join(timeout=2.0)
            self._thread = None


class MetalVerifierAdapter:
    """Async single-CB Metal 4 verifier seam wrapping `CompiledFXMetal.submit_step/wait_step`."""

    vocab_size: int
    verify_len: int

    def reset(self) -> None:
        raise NotImplementedError

    def prefill(self, prompt_ids: list[int]) -> tuple[torch.Tensor, Any, float]:
        raise NotImplementedError

    def step_decode(self, tok_id: int, pos: int) -> tuple[torch.Tensor, float]:
        raise NotImplementedError

    def submit_verify(self, block_toks: list[int], start_pos: int, step_idx: int = 0) -> int:
        raise NotImplementedError

    def wait_verify(self, cb_handle: int) -> tuple[torch.Tensor, Any, float]:
        raise NotImplementedError

    def commit_verify(self, n_acc: int, aux: Any, start_pos: int) -> Any:
        del n_acc, aux, start_pos
        return None


class CompiledCausalLMVerifier(MetalVerifierAdapter):
    """Generic compiled Metal 4 verifier (`decode_cg` with q_len=1, `verify_cg` with q_len=K+1)."""

    def __init__(
        self,
        decode_cg: CompiledFXMetal,
        verify_cg: CompiledFXMetal,
        vocab_size: int,
        verify_len: int,
        *,
        tok_name: str = "tok",
        pos_name: str = "pos",
        kv_names: tuple[str, ...] = ("k_caches", "v_caches"),
    ) -> None:
        self.decode_cg = decode_cg
        self.verify_cg = verify_cg
        self.vocab_size = int(vocab_size)
        self.verify_len = int(verify_len)
        self.tok_name = tok_name
        self.pos_name = pos_name
        self.kv_names = tuple(k for k in kv_names if k in decode_cg._state_meta)
        self._verify_t0 = 0.0

    def reset(self) -> None:
        for k in self.kv_names:
            self.decode_cg.state_view(k).zero_()

    def prefill(self, prompt_ids: list[int]) -> tuple[torch.Tensor, Any, float]:
        t0 = time.perf_counter()
        last_lg: torch.Tensor | None = None
        for p, tid in enumerate(prompt_ids):
            last_lg, _ = self.step_decode(int(tid), p)
        assert last_lg is not None
        return last_lg, len(prompt_ids), (time.perf_counter() - t0) * 1000.0

    def step_decode(self, tok_id: int, pos: int) -> tuple[torch.Tensor, float]:
        t0 = time.perf_counter()
        self.decode_cg.state_view(self.tok_name).fill_(int(tok_id))
        self.decode_cg.state_view(self.pos_name).fill_(int(pos))
        cb = self.decode_cg.submit_step(0)
        self.decode_cg.wait_step(cb)
        lg = self.decode_cg.output_views()[0][0, : self.vocab_size].float().clone()
        return lg, (time.perf_counter() - t0) * 1000.0

    def submit_verify(self, block_toks: list[int], start_pos: int, step_idx: int = 0) -> int:
        self.verify_cg.state_view(self.tok_name).copy_(torch.tensor(block_toks, dtype=torch.int32))
        self.verify_cg.state_view(self.pos_name).fill_(int(start_pos))
        self._verify_t0 = time.perf_counter()
        return self.verify_cg.submit_step(step_idx=step_idx)

    def wait_verify(self, cb_handle: int) -> tuple[torch.Tensor, Any, float]:
        self.verify_cg.wait_step(cb_handle)
        ver_ms = (time.perf_counter() - self._verify_t0) * 1000.0
        lg = self.verify_cg.output_views()[0][:, : self.vocab_size].float().clone()
        return lg, None, ver_ms


class Inkling2MetalVerifier(MetalVerifierAdapter):
    """Compiled Metal 4 Inkling-2 verifier using `submit_step()`/`wait_step()` + exact SConv rollback."""

    def __init__(
        self,
        bundle: dict[str, Any],
        mtp_drafter: Inkling2MTPDrafter | None = None,
    ) -> None:
        assert bundle.get("verify") is not None, "Inkling-2 bundle must include compiled verify bucket"
        self.bundle = bundle
        self.cfg = bundle["config"]
        self.decode_cg: CompiledFXMetal = bundle["decode"]
        self.verify_cg: CompiledFXMetal = bundle["verify"]
        self.prefill_cg: CompiledFXMetal | None = bundle.get("prefill")
        self.prefill_chunk = int(bundle.get("prefill_chunk", 1))
        self.vocab_size = int(self.cfg.vocab_size)
        self.verify_len = int(bundle["verify_len"])
        self.n_taps = len(bundle.get("tap_visits", ()))
        self.has_draft_outputs = bool(bundle.get("enable_draft_outputs", False))
        self.mtp_drafter = mtp_drafter
        self._verify_t0 = 0.0
        self._pre_sconv: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def reset(self) -> None:
        reset_inkling2_state(self.bundle)
        if self.mtp_drafter is not None:
            self.mtp_drafter.reset_cache()

    def prefill(self, prompt_ids: list[int]) -> tuple[torch.Tensor, Any, float]:
        t0 = time.perf_counter()
        pos = 0
        idx = 0
        last_lg: torch.Tensor | None = None
        while idx < len(prompt_ids):
            rem = len(prompt_ids) - idx
            if self.prefill_cg is not None and self.prefill_chunk > 1 and rem >= self.prefill_chunk:
                chunk = prompt_ids[idx : idx + self.prefill_chunk]
                positions = list(range(pos, pos + self.prefill_chunk))
                self.prefill_cg.state_view("tok").copy_(torch.tensor(chunk, dtype=torch.int32))
                self.prefill_cg.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
                self.prefill_cg.state_view("seq_lens").fill_(pos + self.prefill_chunk)
                self.prefill_cg.state_view("tau").copy_(compute_tau(self.cfg, positions))
                cb = self.prefill_cg.submit_step(0)
                self.prefill_cg.wait_step(cb)
                outs = self.prefill_cg.output_views()
                last_lg = outs[0][0, : self.vocab_size].float().clone()
                if self.mtp_drafter is not None and self.has_draft_outputs and self.n_taps > 0:
                    self.mtp_drafter.append_context(outs[1], start_pos=pos)
                pos += self.prefill_chunk
                idx += self.prefill_chunk
            else:
                last_lg, _ = self.step_decode(int(prompt_ids[idx]), pos)
                if self.mtp_drafter is not None and self.has_draft_outputs and self.n_taps > 0:
                    self.mtp_drafter.append_context(self.decode_cg.output_views()[1], start_pos=pos)
                pos += 1
                idx += 1
        assert last_lg is not None
        return last_lg, pos, (time.perf_counter() - t0) * 1000.0

    def step_decode(self, tok_id: int, pos: int) -> tuple[torch.Tensor, float]:
        t0 = time.perf_counter()
        self.decode_cg.state_view("tok").fill_(int(tok_id))
        self.decode_cg.state_view("slot_mapping").fill_(int(pos))
        self.decode_cg.state_view("seq_lens").fill_(int(pos) + 1)
        self.decode_cg.state_view("tau").copy_(compute_tau(self.cfg, [int(pos)]))
        cb = self.decode_cg.submit_step(0)
        self.decode_cg.wait_step(cb)
        lg = self.decode_cg.output_views()[0][0, : self.vocab_size].float().clone()
        return lg, (time.perf_counter() - t0) * 1000.0

    def submit_verify(self, block_toks: list[int], start_pos: int, step_idx: int = 0) -> int:
        self._pre_sconv = (
            self.decode_cg.state_view("k_conv_states").clone(),
            self.decode_cg.state_view("v_conv_states").clone(),
            self.decode_cg.state_view("attn_conv_states").clone(),
            self.decode_cg.state_view("mlp_conv_states").clone(),
        )
        positions = list(range(start_pos, start_pos + self.verify_len))
        self.verify_cg.state_view("tok").copy_(torch.tensor(block_toks, dtype=torch.int32))
        self.verify_cg.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
        self.verify_cg.state_view("seq_lens").fill_(start_pos + self.verify_len)
        self.verify_cg.state_view("tau").copy_(compute_tau(self.cfg, positions))
        self._verify_t0 = time.perf_counter()
        return self.verify_cg.submit_step(step_idx=step_idx)

    def wait_verify(self, cb_handle: int) -> tuple[torch.Tensor, Any, float]:
        self.verify_cg.wait_step(cb_handle)
        ver_ms = (time.perf_counter() - self._verify_t0) * 1000.0
        outs = self.verify_cg.output_views()
        lg = outs[0][:, : self.vocab_size].float().clone()
        taps = outs[1].view(self.n_taps, self.verify_len, self.cfg.hidden_size).clone() if (self.has_draft_outputs and self.n_taps > 0) else None
        sconv_ins = [outs[4].clone(), outs[5].clone(), outs[6].clone(), outs[7].clone()] if (self.has_draft_outputs and len(outs) >= 8) else None
        return lg, (taps, sconv_ins), ver_ms

    def commit_verify(self, n_acc: int, aux: Any, start_pos: int) -> Any:
        taps, sconv_ins = aux
        if sconv_ins is not None and self._pre_sconv is not None and n_acc < self.verify_len - 1:
            Inkling2SpeculativeRunner._rollback_sconv(
                self.decode_cg,
                self._pre_sconv,
                sconv_ins,
                n_acc,
                self.verify_len,
                self.cfg.num_layer_visits,
            )
        n_commit = 1 + n_acc
        if self.mtp_drafter is not None and taps is not None:
            self.mtp_drafter.append_context(taps[:, :n_commit, :], start_pos=start_pos, layout="nth")
        return start_pos + n_commit


class SolvedGraphMetalVerifier(MetalVerifierAdapter):
    """Canonical ``SolvedTileGraph`` verifier wrapping ``CompiledMetalSolvedGraph`` / ``CompiledSM120MeshGraph``."""

    def __init__(
        self,
        decode_graph: Any,
        verify_graph: Any,
        vocab_size: int,
        verify_len: int,
        *,
        input_name: str = "x",
    ) -> None:
        self.decode_graph = decode_graph
        self.verify_graph = verify_graph
        self.vocab_size = int(vocab_size)
        self.verify_len = int(verify_len)
        self.input_name = str(input_name)
        self._pending_logits: torch.Tensor | None = None
        self._pending_ms: float = 0.0

    def reset(self) -> None:
        self._pending_logits = None
        self._pending_ms = 0.0

    def _run_graph(self, graph: Any, tok_ids: list[int]) -> tuple[torch.Tensor, float]:
        t0 = time.perf_counter()
        if hasattr(graph, "execute"):
            out = graph.execute({self.input_name: torch.tensor(tok_ids, dtype=torch.int32)})
            lg = out[0] if isinstance(out, (tuple, list)) else next(iter(out.values()))
        else:
            out = graph.run(torch.tensor(tok_ids, dtype=torch.int32))
            lg = out[0] if isinstance(out, (tuple, list)) else out
        return lg[..., : self.vocab_size].float().clone(), (time.perf_counter() - t0) * 1000.0

    def prefill(self, prompt_ids: list[int]) -> tuple[torch.Tensor, Any, float]:
        t0 = time.perf_counter()
        last_lg: torch.Tensor | None = None
        for p, tid in enumerate(prompt_ids):
            last_lg, _ = self.step_decode(int(tid), p)
        assert last_lg is not None
        return last_lg, len(prompt_ids), (time.perf_counter() - t0) * 1000.0

    def step_decode(self, tok_id: int, pos: int) -> tuple[torch.Tensor, float]:
        del pos
        lg, ms = self._run_graph(self.decode_graph, [int(tok_id)])
        return (lg[0] if lg.ndim >= 2 else lg), ms

    def submit_verify(self, block_toks: list[int], start_pos: int, step_idx: int = 0) -> int:
        del start_pos
        self._pending_logits, self._pending_ms = self._run_graph(self.verify_graph, [int(t) for t in block_toks])
        return int(step_idx)

    def wait_verify(self, cb_handle: int) -> tuple[torch.Tensor, Any, float]:
        del cb_handle
        assert self._pending_logits is not None
        return self._pending_logits, None, self._pending_ms


def build_saguaro_verify_indirect_grid_spec(
    cfg: SaguaroConfig,
    *,
    indirect_edge: str = "saguaro_verify_dispatch_args",
    predicate_edge: str | None = "saguaro_hit_pred",
    ragged_offsets_edge: str | None = "saguaro_fanout_offsets",
    offset_bytes: int = 0,
) -> IndirectGridSpec:
    """Build GPU-driven ``IndirectGridSpec`` for Saguaro K+1 verify & fan-out dispatch."""
    n_verify = max(1, int(cfg.K) + 1)
    n_fanout = max(1, int(cfg.budget))
    return IndirectGridSpec(
        indirect_edge=indirect_edge,
        offset_bytes=int(offset_bytes),
        max_grid=(n_verify, n_fanout, 1),
        predicate_edge=predicate_edge,
        ragged_offsets_edge=ragged_offsets_edge,
    )


def compile_saguaro_verify_solved_graph(
    cfg: SaguaroConfig,
    *,
    hidden_size: int = 2304,
    vocab_size: int = 200058,
    node_arch: NodeArch | None = None,
    memory_budget_bytes: int | None = None,
    indirect_edge: str = "saguaro_verify_dispatch_args",
    predicate_edge: str | None = "saguaro_hit_pred",
    ragged_offsets_edge: str | None = "saguaro_fanout_offsets",
) -> SolvedTileGraph:
    """Compile the Saguaro K+1 indirect verify projection step into ``SolvedTileGraph``."""
    m_ver = max(1, int(cfg.K) + 1)
    d = max(64, int(hidden_size))
    v = max(64, int(vocab_size))
    eps = 1e-6
    ind_spec = build_saguaro_verify_indirect_grid_spec(
        cfg,
        indirect_edge=indirect_edge,
        predicate_edge=predicate_edge,
        ragged_offsets_edge=ragged_offsets_edge,
    )
    ind_domain = IndirectTileDomain(
        mode=IndirectMode.RAGGED_EP,
        group_count=max(1, int(cfg.budget)),
        ragged_extent=RaggedExtent(
            offsets_buf=ragged_offsets_edge or "saguaro_fanout_offsets",
            counts_buf=indirect_edge,
            max_extent=m_ver,
            total_extent=m_ver * max(1, int(cfg.budget)),
        ),
    )

    def _ir_val(name: str, shape: tuple[int, ...], is_wgt: bool = False) -> IRValue:
        return IRValue(
            name=name,
            shape=shape,
            mg_dtype=MG_DTYPE_BF16,
            nbytes=math.prod(shape) * 2,
            buf_kind=MG_BUF_WEIGHT if is_wgt else MG_BUF_ARENA,
            is_persistent=is_wgt,
            domain=DataDomain.WEIGHT if is_wgt else DataDomain.RESIDUAL_ACT,
            storage_codec=StorageCodec.BF16,
        )

    values: dict[str, IRValue] = {
        "x": _ir_val("x", (m_ver, d)),
        "final_norm_w": _ir_val("final_norm_w", (d,), is_wgt=True),
        "h_norm": _ir_val("h_norm", (m_ver, d)),
        "lm_head_w": _ir_val("lm_head_w", (v, d), is_wgt=True),
        "logits": _ir_val("logits", (m_ver, v)),
        indirect_edge: IRValue(
            name=indirect_edge,
            shape=(3,),
            mg_dtype=MG_DTYPE_I32,
            nbytes=12,
            buf_kind=MG_BUF_ARENA,
            is_persistent=True,
        ),
    }
    common_ind = {
        "indirect_grid_spec": ind_spec,
        "indirect_domain": ind_domain,
        "indirect_mode": IndirectMode.RAGGED_EP.value,
    }
    nodes = [
        IRNode(
            kind=MG_OP_RMS_NORM,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["x", None, "final_norm_w"],
            outputs=["h_norm"],
            u=[m_ver, d, 0, 0, 0, 0, 0, 0],
            f=[eps, 0.0, 0.0, 0.0],
            attrs={"node_id": "saguaro_verify_norm", "eps": eps, **common_ind},
        ),
        IRNode(
            kind=MG_OP_LINEAR,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["h_norm", "lm_head_w"],
            outputs=["logits"],
            u=[m_ver, v, d, 0, 0, 0, 0, 0],
            attrs={"node_id": "saguaro_verify_lm_head", "K": int(cfg.K), "budget": int(cfg.budget), **common_ind},
        ),
    ]
    ir_graph = MeshIRGraph(
        nodes=nodes,
        values=values,
        pass_log=["saguaro_metal:build_verify_mesh_ir"],
        metadata={"K": int(cfg.K), "budget": int(cfg.budget), "max_grid": ind_spec.max_grid},
    )
    eff_arch = node_arch if node_arch is not None else M5_MAX_NODE
    return compile_to_solved_tile_graph(
        ir_graph, eff_arch, output_names=["logits"], memory_budget_bytes=memory_budget_bytes
    )


def compile_saguaro_verify_executor(
    cfg: SaguaroConfig,
    *,
    backend: str = "auto",
    hidden_size: int = 2304,
    vocab_size: int = 200058,
    node_arch: NodeArch | None = None,
    world_size: int = 1,
    rank: int = 0,
    memory_budget_bytes: int | None = None,
    param_tensors: Mapping[str, torch.Tensor] | None = None,
    materialize_executor: bool = False,
) -> SolvedTileGraph | Any:
    """Compile Saguaro verify step onto ``SolvedTileGraph`` (and optional Metal/SM120 executor)."""
    req = str(backend).strip().lower()
    if req == "auto":
        req = "metal" if platform.system() == "Darwin" else ("cuda" if torch.cuda.is_available() else "metal")
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    solved = compile_saguaro_verify_solved_graph(
        cfg,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        node_arch=eff_arch,
        memory_budget_bytes=memory_budget_bytes,
    )
    if not materialize_executor:
        return solved
    if req in ("metal", "mps", "air"):
        from .metal_solved_exec import CompiledMetalSolvedGraph

        return CompiledMetalSolvedGraph(
            solved, node_arch=eff_arch, param_tensors=param_tensors, world_size=world_size, rank=rank
        )
    if req in ("cuda", "sm120", "sass"):
        from .sm120_backend import CompiledSM120MeshGraph

        return CompiledSM120MeshGraph(
            solved, param_tensors=dict(param_tensors or {}), world_size=world_size, rank=rank
        )
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")


class SaguaroMetalSession:
    """Lossless Saguaro/SSD decoding session over a compiled Metal 4 verifier + async speculator."""

    def __init__(
        self,
        verifier: MetalVerifierAdapter,
        speculator: SaguaroMetalSpeculator,
    ) -> None:
        self.verifier = verifier
        self.speculator = speculator
        self.cfg = speculator.cfg
        if self.verifier.verify_len != self.cfg.K + 1:
            raise ValueError(
                f"Verifier verify_len={self.verifier.verify_len} must equal K+1={self.cfg.K + 1}"
            )

    def compile_verify_solved_graph(
        self,
        *,
        hidden_size: int = 2304,
        node_arch: NodeArch | None = None,
        memory_budget_bytes: int | None = None,
    ) -> SolvedTileGraph:
        """Compile this session's K+1 verify step onto ``SolvedTileGraph`` + ``IndirectGridSpec``."""
        return compile_saguaro_verify_solved_graph(
            self.cfg,
            hidden_size=hidden_size,
            vocab_size=self.verifier.vocab_size,
            node_arch=node_arch,
            memory_budget_bytes=memory_budget_bytes,
        )

    @torch.no_grad()
    def verify_outcome(
        self,
        p_logits: torch.Tensor,
        chain: SaguaroChain,
        round_idx: int,
        stats: SaguaroRoundStats,
    ) -> tuple[int, int]:
        """Exact greedy (temp=0) or Leviathan stochastic (temp>0) verification."""
        k = self.cfg.K
        temp = float(self.cfg.temperature)

        if temp <= 0.0:
            tgt_ids = p_logits.argmax(dim=-1).tolist()
            n_acc = 0
            for j in range(k):
                if int(tgt_ids[j]) == int(chain.tok[j]):
                    n_acc += 1
                else:
                    return n_acc, int(tgt_ids[j])
            return k, int(tgt_ids[k])

        rng = torch.Generator().manual_seed(_mix_seed(self.cfg.seed, round_idx, 0x7E1))
        n_acc = k
        for j in range(k):
            p_row = p_logits[j].float() / temp
            log_p = F.log_softmax(p_row, dim=-1)
            d = int(chain.tok[j])
            if self.cfg.calibrate:
                p_prob = torch.exp(log_p)
                q_adj = apply_sigma_temp(
                    chain.raw_logits[j],
                    sigma_f=self.cfg.sigma_f,
                    sigma_c=self.cfg.sigma_c,
                    temperature=self.cfg.draft_temperature,
                )
                q_prob = F.softmax(q_adj, dim=-1)
                stats.accept_pred.append(float(torch.minimum(p_prob, q_prob).sum().item()))
            u = float(torch.rand((), generator=rng).clamp_min(1e-12).item())
            accept = math.log(u) < (float(log_p[d].item()) - float(chain.q_tok_log[j]))
            if self.cfg.calibrate:
                stats.accept_got.append(accept)
            if not accept:
                n_acc = j
                break

        if n_acc == k:
            p_last = F.softmax(p_logits[k].float() / temp, dim=-1)
            t_star = int(torch.multinomial(p_last, 1, generator=rng).item())
            return k, t_star

        p_rej = F.softmax(p_logits[n_acc].float() / temp, dim=-1)
        q_adj = apply_sigma_temp(
            chain.raw_logits[n_acc],
            sigma_f=self.cfg.sigma_f,
            sigma_c=self.cfg.sigma_c,
            temperature=self.cfg.draft_temperature,
        )
        q_rej = F.softmax(q_adj, dim=-1)
        resid = (p_rej - q_rej).clamp_min(0.0)
        r_sum = float(resid.sum().item())
        dist = (resid / r_sum) if r_sum > 1e-12 else p_rej
        t_star = int(torch.multinomial(dist, 1, generator=rng).item())
        return n_acc, t_star

    @torch.no_grad()
    def generate_baseline(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Spec-off autoregressive baseline through the same Metal 4 verifier kernels."""
        assert len(prompt_ids) >= 1
        self.verifier.reset()
        lg0, _, prefill_ms = self.verifier.prefill(prompt_ids)
        temp = float(self.cfg.temperature)

        def _sample(lg: torch.Tensor, step: int) -> int:
            if temp <= 0.0:
                return int(lg.argmax(dim=-1).item())
            rng = torch.Generator().manual_seed(_mix_seed(self.cfg.seed, step, 0xBA5E))
            return int(torch.multinomial(F.softmax(lg.float() / temp, dim=-1), 1, generator=rng).item())

        t0 = time.perf_counter()
        first_tok = _sample(lg0, 0)
        generated = [first_tok]
        step_ms: list[float] = []
        pos = len(prompt_ids)
        while len(generated) < max_new_tokens:
            if eos_token_id is not None and generated[-1] == eos_token_id:
                break
            lg, ms = self.verifier.step_decode(generated[-1], pos)
            step_ms.append(ms)
            generated.append(_sample(lg, len(generated)))
            pos += 1
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tokens": generated[:max_new_tokens],
            "prefill_ms": prefill_ms,
            "decode_wall_ms": wall_ms,
            "mean_step_ms": sum(step_ms) / max(1, len(step_ms)),
            "tok_per_s": len(generated[:max_new_tokens]) / max(wall_ms / 1000.0, 1e-6),
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Run Saguaro/SSD speculative-speculative decoding with async GPU verify CB overlap."""
        assert len(prompt_ids) >= 1
        self.verifier.reset()
        self.speculator.cache.valid = False
        lg0, ctx_hint, prefill_ms = self.verifier.prefill(prompt_ids)

        temp = float(self.cfg.temperature)
        if temp <= 0.0:
            first_tok = int(lg0.argmax(dim=-1).item())
        else:
            rng0 = torch.Generator().manual_seed(_mix_seed(self.cfg.seed, 0, 0xBA5E))
            first_tok = int(torch.multinomial(F.softmax(lg0.float() / temp, dim=-1), 1, generator=rng0).item())

        committed = list(prompt_ids) + [first_tok]
        generated = [first_tok]
        pos = len(prompt_ids)

        t_gen0 = time.perf_counter()
        chain = self.speculator.draft_bootstrap(committed, context_hint=ctx_hint)
        rounds: list[SaguaroRoundStats] = []
        round_idx = 0

        while len(generated) < max_new_tokens:
            if eos_token_id is not None and generated[-1] == eos_token_id:
                break
            st = SaguaroRoundStats()
            t_round = time.perf_counter()

            # 1. Non-blocking GPU verify CB submit (K+1 verify tile on Metal 4!)
            verify_toks = [committed[-1]] + list(chain.tok[: self.cfg.K])
            cb_handle = self.verifier.submit_verify(verify_toks, start_pos=pos, step_idx=round_idx)

            # 2. Launch async Saguaro fan-out concurrently while Metal 4 GPU executes the verify CB!
            self.speculator.start_fanout(round_idx, committed, chain, context_hint=ctx_hint)

            # 3. Wait for GPU verify CB to complete
            p_logits, aux, st.verify_ms = self.verifier.wait_verify(cb_handle)

            # 4. Lossless greedy or Leviathan stochastic verification
            n_acc, t_star = self.verify_outcome(p_logits, chain, round_idx, st)
            st.n_acc = n_acc

            # 5. Commit verified state (e.g. Inkling-2 SConv rollback + MTP context append)
            ctx_hint = self.verifier.commit_verify(n_acc, aux, start_pos=pos)

            round_toks = list(chain.tok[:n_acc]) + [t_star]
            committed.extend(round_toks)
            generated.extend(round_toks)
            pos += 1 + n_acc

            # 6. Join background Saguaro fan-out (exposed_wait_ms ~ 0 when fanout_ms <= verify_ms!)
            st.fanout_ms, st.exposed_wait_ms = self.speculator.wait_fanout()

            if eos_token_id is not None and eos_token_id in round_toks:
                eos_i = round_toks.index(eos_token_id)
                overshoot = len(round_toks) - (eos_i + 1)
                if overshoot > 0:
                    del committed[-overshoot:]
                    del generated[-overshoot:]
                st.round_ms = (time.perf_counter() - t_round) * 1000.0
                rounds.append(st)
                break

            if len(generated) >= max_new_tokens:
                st.round_ms = (time.perf_counter() - t_round) * 1000.0
                rounds.append(st)
                break

            # 7. Outcome-keyed speculation cache probe: HIT -> 0 ms exposed draft; MISS -> sync backup (Cor. 8)
            chain, st.hit, st.backup_ms = self.speculator.probe_or_backup(
                n_acc, t_star, committed, round_idx, context_hint=ctx_hint
            )
            st.round_ms = (time.perf_counter() - t_round) * 1000.0
            rounds.append(st)
            round_idx += 1

        wall_ms = (time.perf_counter() - t_gen0) * 1000.0
        gen_toks = generated[:max_new_tokens]
        n_r = max(1, len(rounds))
        hits = sum(1 for r in rounds if r.hit)
        mean_tau = sum(r.n_acc for r in rounds) / n_r
        return {
            "tokens": gen_toks,
            "rounds": rounds,
            "prefill_ms": prefill_ms,
            "decode_wall_ms": wall_ms,
            "mean_verify_ms": sum(r.verify_ms for r in rounds) / n_r,
            "mean_fanout_ms": sum(r.fanout_ms for r in rounds) / n_r,
            "mean_exposed_wait_ms": sum(r.exposed_wait_ms for r in rounds) / n_r,
            "mean_backup_ms": sum(r.backup_ms for r in rounds) / n_r,
            "mean_round_ms": sum(r.round_ms for r in rounds) / n_r,
            "mean_accept_tau": mean_tau,
            "tokens_per_step": 1.0 + mean_tau,
            "cache_hits": hits,
            "cache_hit_rate": hits / n_r,
            "tok_per_s": len(gen_toks) / max(wall_ms / 1000.0, 1e-6),
        }
