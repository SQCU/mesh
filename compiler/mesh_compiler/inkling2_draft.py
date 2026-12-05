"""Speculative Draft Heads (Official DSpark `mtp.safetensors` + DFly2/KVShare) and Async Online On-Policy Trainer for Compiled Metal 4 Inkling-2."""

from __future__ import annotations

import ctypes as _C
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_k import AdaptiveKController, MoEBandwidthModel
from .air_target import query_host_wired_headroom_bytes
from .dtype_lint import MeshCompilerDtypeWarning
from .eager_guard import EagerPyTorchForbiddenError, ensure_thread_eager_guard
from .fx_metal import CompiledFXMetal, compile_fx_to_metal, load_libmesh_graph, quantize_nvfp4_2d
from .inkling2_compiled import (
    Inkling2CompiledConfig,
    compute_tau,
    reset_inkling2_state,
)
from .numerics_ir import (
    AS5CodecSelection,
    DataDomain,
    ExecCodomain,
    MixedKVPolicy,
    StorageCodec,
    select_as5_codec,
)
from .shape_family import CompiledShapeFamily, compile_symbolic_shape_family


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor,
    threshold: float,
    eps: float = 1e-6,
    tau: torch.Tensor | None = None,
) -> torch.Tensor:
    xf = x.float() * scale.float().unsqueeze(0)
    norm = (xf.pow(2).sum(dim=-1, keepdim=True) + eps * eps).sqrt()
    y = xf * torch.clamp(threshold / (norm + eps), max=1.0)
    if tau is not None:
        y = y.to(x.dtype).float() * tau.view(-1, 1, 1)
    return y.to(x.dtype)


def _readout_int_list(t: torch.Tensor) -> list[int]:
    """Single boundary tensor-to-Python int readout (never called inside hot step loops)."""
    return [int(x) for x in t.reshape(-1).tolist()]


def _readout_float_list(t: torch.Tensor) -> list[float]:
    """Single boundary tensor-to-Python float readout (never called inside hot step loops)."""
    return [float(x) for x in t.reshape(-1).tolist()]


def _normalize_batch_temperatures(
    temperatures: float | Sequence[float] | None, b_size: int
) -> list[float]:
    if temperatures is None:
        return [0.0] * b_size
    if isinstance(temperatures, (int, float)):
        return [float(temperatures)] * b_size
    temps = [float(t) for t in temperatures]
    if len(temps) != b_size:
        raise ValueError(f"temperatures length ({len(temps)}) != batch size ({b_size})")
    return temps


def _readout_top8_selected_probs(
    toks: torch.Tensor,
    top8_ids: torch.Tensor,
    c_raw: torch.Tensor,
    *,
    stochastic: bool,
) -> torch.Tensor:
    """Vectorized boundary readout of selected-token probs from compiled top-8 buffers.

    Zero `.tolist()` calls and zero blocked `aten.argmax` ops (100% safe under
    `EagerPyTorchGuardMode`). Preserves exact first-match semantics on `(B, K)`.
    """
    squeeze_batch = toks.ndim == 1
    toks_2d = toks.unsqueeze(0) if squeeze_batch else toks
    b_dim, k_dim = int(toks_2d.shape[0]), int(toks_2d.shape[1])
    if c_raw.ndim != 3:
        out = c_raw[:b_dim, :k_dim].clone().to(dtype=torch.float32)
        return out[0] if squeeze_batch else out
    c_slice = c_raw[:b_dim, :k_dim].to(dtype=torch.float32)
    if not stochastic:
        out = c_slice[..., 0].clone()
        return out[0] if squeeze_batch else out
    ids_slice = (top8_ids.unsqueeze(0) if top8_ids.ndim == 2 else top8_ids)[:b_dim, :k_dim]
    matches = ids_slice.to(dtype=toks_2d.dtype) == toks_2d.unsqueeze(-1)
    first_match = matches & (matches.to(dtype=torch.int32).cumsum(dim=-1) == 1)
    has_match = first_match.any(dim=-1)
    matched_p = (c_slice * first_match.to(dtype=c_slice.dtype)).sum(dim=-1)
    out = torch.where(has_match, matched_p, c_slice[..., 0]).clone()
    return out[0] if squeeze_batch else out


def _sample_logits_rows_eager(
    lg: torch.Tensor,
    temps: Sequence[float],
    v_sz: int,
    *,
    generators: Sequence[torch.Generator | None] | None = None,
) -> tuple[list[int], list[float]]:
    """Eager reference token sampling helper (only reachable when `allow_eager_reference=True`)."""
    toks: list[int] = []
    probs: list[float] = []
    k_top = min(8, int(v_sz))
    for bi, t_i in enumerate(temps):
        row_lg = lg[bi]
        if t_i <= 0.0:
            top_vals, top_ids = torch.topk(row_lg, k=k_top)
            tk = int(top_ids[0].item())
            p_val = float(torch.softmax(top_vals - top_vals[0], dim=-1)[0].item())
        else:
            pr = torch.softmax(row_lg / t_i, dim=-1)
            gen_i = generators[bi] if (generators is not None and bi < len(generators)) else None
            tk = int(torch.multinomial(pr, 1, generator=gen_i).item())
            p_val = float(pr[tk].item())
        toks.append(tk)
        probs.append(p_val)
    return toks, probs


def _run_compiled_batch_head_family(
    batch_family: CompiledShapeFamily,
    h_slots: torch.Tensor,
    f_rnn: torch.Tensor,
    anchor_toks: Sequence[int] | torch.Tensor,
    *,
    b_size: int,
    n_spec: int,
    hidden_size: int,
    k_run: int,
    temp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one compiled Metal 4 batched head family step with vectorized boundary readout."""
    cg_b = batch_family.for_size(b_size)
    cg_b.state_view("h_slots").copy_(
        h_slots.reshape(b_size * n_spec, hidden_size).to(device="cpu", dtype=torch.bfloat16)
    )
    f_rep = (
        f_rnn.reshape(b_size, 1, hidden_size)
        .expand(b_size, n_spec, hidden_size)
        .reshape(b_size * n_spec, hidden_size)
    )
    cg_b.state_view("f_rnn_rep").copy_(f_rep.to(device="cpu", dtype=torch.bfloat16))
    anc_i32 = (
        anchor_toks.to(device="cpu", dtype=torch.int32)
        if isinstance(anchor_toks, torch.Tensor)
        else torch.tensor([int(x) for x in anchor_toks], dtype=torch.int32)
    )
    cg_b.state_view("anchor_toks").copy_(anc_i32)
    if "bias_idx" in cg_b._state_meta:
        cg_b.state_view("bias_idx").zero_()
    if "active_k" in cg_b._state_meta:
        cg_b.state_view("active_k").fill_(int(k_run))
    if "temp_buf" in cg_b._state_meta:
        cg_b.state_view("temp_buf").fill_(float(max(0.0, temp)))
    cg_b.run(n_steps=1, warm_steps=0)
    outs = cg_b.output_views()
    toks_out = outs[0][:b_size, :k_run].clone().to(dtype=torch.int32)
    probs_out = _readout_top8_selected_probs(
        toks_out, outs[1][:b_size, :k_run], outs[-1], stochastic=temp > 0.0
    )
    return toks_out, probs_out


def _run_eager_batched_head_reference(
    h_3d: torch.Tensor,
    anc_t: torch.Tensor,
    f_b: torch.Tensor | None,
    lm_w: torch.Tensor,
    markov_head: Any,
    *,
    v_sz: int,
    k_run: int,
    cap: float,
    temps: Sequence[float],
    generators: Sequence[torch.Generator | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eager reference batched unembed + optional Markov chain (unit tests only)."""
    b_size = int(anc_t.shape[0])
    dev = lm_w.device
    h_dev = h_3d[:, :k_run, :].to(device=dev, dtype=lm_w.dtype)
    base_logits = F.linear(h_dev, lm_w)
    toks_out = torch.empty((b_size, k_run), dtype=torch.int32)
    probs_out = torch.empty((b_size, k_run), dtype=torch.float32)

    if markov_head is not None:
        if markov_head.fold_weight is None:
            markov_head.fold(lm_w)
        mh_dev = markov_head.rnn_proj.weight.device
        h_mh = h_dev.to(device=mh_dev, dtype=markov_head.rnn_proj.weight.dtype)
        assert f_b is not None
        f_mh = f_b.to(device=mh_dev, dtype=markov_head.rnn_proj.weight.dtype)
        state = torch.zeros((b_size, markov_head.markov_rank), device=mh_dev, dtype=h_mh.dtype)
        prev = anc_t.to(device=mh_dev, dtype=torch.long)
        for s in range(k_run):
            state, bias = markov_head.step_folded_bias(state, prev, h_mh[:, s, :], f_mh)
            raw_lg = base_logits[:, s, :].float() + bias[:, :v_sz].to(device=dev, dtype=torch.float32)
            lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
            step_toks, step_probs = _sample_logits_rows_eager(lg, temps, v_sz, generators=generators)
            toks_out[:, s] = torch.tensor(step_toks, dtype=torch.int32)
            probs_out[:, s] = torch.tensor(step_probs, dtype=torch.float32)
            prev = torch.tensor(step_toks, device=mh_dev, dtype=torch.long)
    else:
        for s in range(k_run):
            raw_lg = base_logits[:, s, :].float()
            lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
            step_toks, step_probs = _sample_logits_rows_eager(lg, temps, v_sz, generators=generators)
            toks_out[:, s] = torch.tensor(step_toks, dtype=torch.int32)
            probs_out[:, s] = torch.tensor(step_probs, dtype=torch.float32)
    return toks_out, probs_out, base_logits


class _DraftSwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x).float()
        u = self.up_proj(x).float()
        return self.down_proj((F.silu(g) * u).to(x.dtype))


class FoldedMarkovHead(nn.Module):
    """Recurrent (`rnn_hidden`) rank-r Markov refinement head with LM-head folding."""

    def __init__(
        self,
        hidden_size: int,
        padded_vocab_size: int,
        markov_rank: int = 256,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.markov_rank = markov_rank
        self.eps = eps
        self.markov_w1 = nn.Embedding(padded_vocab_size, markov_rank, dtype=torch.bfloat16)
        self.rnn_proj = nn.Linear(
            2 * markov_rank + 2 * hidden_size, 3 * markov_rank, bias=True, dtype=torch.bfloat16
        )
        self.hidden_out = nn.Linear(markov_rank, hidden_size, bias=True, dtype=torch.bfloat16)
        self.dflare_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.fold_weight: torch.Tensor | None = None
        self.fold_bias: torch.Tensor | None = None

    @torch.no_grad()
    def fold(self, lm_head_weight: torch.Tensor, *, valid_vocab_size: int | None = None) -> None:
        from .eager_guard import allow_compiler_frontend

        with allow_compiler_frontend("aot_fold_markov_head"):
            acc_dt = torch.float64
            proj = self.hidden_out.weight.to(acc_dt)
            bias = self.hidden_out.bias.to(acc_dt)
            v_rows = lm_head_weight.shape[0]
            v_valid = v_rows if valid_vocab_size is None else min(v_rows, int(valid_vocab_size))
            fw = lm_head_weight.new_zeros((v_rows, self.markov_rank))
            fb = lm_head_weight.new_full((v_rows,), -1e4)
            for start in range(0, v_valid, 4096):
                end = min(start + 4096, v_valid)
                sl = slice(start, end)
                hw = lm_head_weight[sl].to(acc_dt)
                fw[sl] = (hw @ proj).to(lm_head_weight.dtype)
                fb[sl] = (hw @ bias).to(lm_head_weight.dtype)
            self.fold_weight = fw
            self.fold_bias = fb

    def invalidate_fold(self) -> None:
        self.fold_weight = None
        self.fold_bias = None

    def step_hidden_delta(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        h_slot: torch.Tensor,
        f_rnn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([state, self.markov_w1(prev_tokens), h_slot, f_rnn], dim=-1)
        raw = F.linear(inp.float(), self.rnn_proj.weight.float(), self.rnn_proj.bias.float())
        r = self.markov_rank
        gate = torch.sigmoid(raw[:, :r])
        cand = torch.tanh(raw[:, r : 2 * r])
        out_lat = torch.tanh(raw[:, 2 * r :])
        new_state = (gate * state.float() + (1.0 - gate) * cand).to(state.dtype)
        delta_h = F.linear(
            out_lat.to(self.hidden_out.weight.dtype), self.hidden_out.weight, self.hidden_out.bias
        )
        return new_state, delta_h

    @torch.no_grad()
    def step_folded_bias(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        h_slot: torch.Tensor,
        f_rnn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.fold_weight is not None and self.fold_bias is not None
        inp = torch.cat([state, self.markov_w1(prev_tokens), h_slot, f_rnn], dim=-1)
        raw = F.linear(inp.float(), self.rnn_proj.weight.float(), self.rnn_proj.bias.float())
        r = self.markov_rank
        gate = torch.sigmoid(raw[:, :r])
        cand = torch.tanh(raw[:, r : 2 * r])
        out_lat = torch.tanh(raw[:, 2 * r :]).to(self.fold_weight.dtype)
        new_state = (gate * state.float() + (1.0 - gate) * cand).to(state.dtype)
        bias = F.linear(out_lat, self.fold_weight, self.fold_bias)
        return new_state, bias


class _NativeDSparkLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
        is_local: bool,
        sliding_window: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.is_local = is_local
        self.sliding_window = sliding_window
        self.eps = eps
        self.scaling = head_dim**-0.5

        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        self.input_layernorm = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.dflare_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.q_proj = nn.Linear(hidden_size, q_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden_size, kv_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden_size, kv_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj_ctx = nn.Linear(hidden_size, kv_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj_ctx = nn.Linear(hidden_size, kv_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(q_dim, hidden_size, bias=False, dtype=torch.bfloat16)
        self.q_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.bfloat16))
        self.k_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.bfloat16))
        self.k_norm_ctx = nn.Parameter(torch.ones(head_dim, dtype=torch.bfloat16))
        self.mlp = _DraftSwiGLU(hidden_size, intermediate_size)

    @staticmethod
    def _apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
        half = x.shape[-1] // 2
        inv_f = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
        ang = positions.float().unsqueeze(-1) * inv_f.unsqueeze(0)
        c = torch.cos(ang).unsqueeze(1)
        s = torch.sin(ang).unsqueeze(1)
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)

    def project_context_kv(
        self, context: torch.Tensor, positions: torch.Tensor, rope_theta: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_len = context.shape[0]
        k = _rms_norm(
            self.k_proj_ctx(context).view(t_len, self.num_kv_heads, self.head_dim),
            self.k_norm_ctx,
            self.eps,
        )
        k = self._apply_neox_rope(k, positions, rope_theta)
        v = self.v_proj_ctx(context).view(t_len, self.num_kv_heads, self.head_dim)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        ctx_k: torch.Tensor | None,
        ctx_v: torch.Tensor | None,
        rope_theta: float,
    ) -> torch.Tensor:
        b_size = x.shape[0]
        h = _rms_norm(x, self.input_layernorm, self.eps)
        q = _rms_norm(self.q_proj(h).view(b_size, self.num_heads, self.head_dim), self.q_norm, self.eps)
        k = _rms_norm(self.k_proj(h).view(b_size, self.num_kv_heads, self.head_dim), self.k_norm, self.eps)
        v = self.v_proj(h).view(b_size, self.num_kv_heads, self.head_dim)
        q = self._apply_neox_rope(q, positions, rope_theta)
        k = self._apply_neox_rope(k, positions, rope_theta)

        if ctx_k is not None and ctx_v is not None and ctx_k.shape[0] > 0:
            if self.is_local and ctx_k.shape[0] > self.sliding_window:
                ctx_k = ctx_k[-self.sliding_window :]
                ctx_v = ctx_v[-self.sliding_window :]
            k_all = torch.cat([ctx_k, k], dim=0)
            v_all = torch.cat([ctx_v, v], dim=0)
        else:
            k_all, v_all = k, v

        gqa = self.num_heads // self.num_kv_heads
        k_exp = k_all.repeat_interleave(gqa, dim=1)
        v_exp = v_all.repeat_interleave(gqa, dim=1)
        scores = torch.einsum("bhd,shd->hbs", q.float(), k_exp.float()) * self.scaling
        attn_w = torch.softmax(scores, dim=-1)
        out = torch.einsum("hbs,shd->bhd", attn_w, v_exp.float()).to(x.dtype)
        x = (x.float() + self.o_proj(out.reshape(b_size, -1)).float()).to(x.dtype)
        h2 = _rms_norm(x, self.post_attention_layernorm, self.eps)
        return (x.float() + self.mlp(h2).float()).to(x.dtype)


class Inkling2NativeDSparkDraft(nn.Module):
    """Official Thinking Machines `mtp.safetensors` DSpark block-parallel draft runner."""

    def __init__(
        self,
        mtp_config: dict[str, Any],
        vocab_size: int = 200058,
        padded_vocab_size: int = 201024,
        final_logit_softcapping: float = 30.0,
    ) -> None:
        super().__init__()
        self.mtp_config = dict(mtp_config)
        self.hidden_size = int(mtp_config["hidden_size"])
        self.num_layers = int(mtp_config["num_hidden_layers"])
        self.block_size = int(mtp_config.get("block_size", 8))
        self.rope_theta = float(mtp_config.get("rope_theta", 1_000_000.0))
        self.eps = float(mtp_config.get("rms_norm_eps", 1e-6))
        self.vocab_size = vocab_size
        self.padded_vocab_size = padded_vocab_size
        self.final_logit_softcapping = final_logit_softcapping
        self.target_layer_ids = tuple(int(v) for v in mtp_config["target_layer_ids"])
        local_set = set(mtp_config.get("local_layer_ids", []))
        sw = int(mtp_config.get("sliding_window_size", 1024))

        self.fuse_weight = nn.Parameter(
            torch.zeros(self.num_layers + 1, len(self.target_layer_ids), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.mask_embed = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.layers = nn.ModuleList(
            _NativeDSparkLayer(
                self.hidden_size,
                int(mtp_config["num_attention_heads"]),
                int(mtp_config["num_key_value_heads"]),
                int(mtp_config["head_dim"]),
                int(mtp_config["intermediate_size"]),
                i in local_set,
                sw,
                self.eps,
            )
            for i in range(self.num_layers)
        )
        self.norm = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.markov_head = FoldedMarkovHead(
            self.hidden_size, padded_vocab_size, int(mtp_config.get("markov_rank", 256)), self.eps
        )
        self.ctx_k_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.ctx_v_cache: list[torch.Tensor | None] = [None] * self.num_layers

    @classmethod
    def from_model_dir(
        cls, model_dir: str | Path, device: str | torch.device = "mps"
    ) -> Inkling2NativeDSparkDraft:
        mdir = Path(model_dir)
        raw_cfg = json.loads((mdir / "config.json").read_text())
        mtp_cfg = raw_cfg["mtp_config"]
        tc = raw_cfg.get("text_config", raw_cfg.get("llm_config", raw_cfg))
        v_unpad = int(tc.get("unpadded_vocab_size") or tc.get("vocab_size", 200058))
        v_pad = int(tc.get("padded_vocab_size") or tc.get("vocab_size", 201024))
        if v_pad < v_unpad:
            v_pad = v_unpad
        draft = cls(
            mtp_cfg,
            vocab_size=v_unpad,
            padded_vocab_size=v_pad,
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
        ).to(device).eval()
        draft.load_mtp_safetensors(mdir / "mtp.safetensors", device=device)
        return draft

    def reset_cache(self) -> None:
        self.ctx_k_cache = [None] * self.num_layers
        self.ctx_v_cache = [None] * self.num_layers

    def truncate_cache(self, new_len: int) -> None:
        for i in range(self.num_layers):
            ck = self.ctx_k_cache[i]
            cv = self.ctx_v_cache[i]
            if ck is not None and ck.shape[0] > new_len:
                self.ctx_k_cache[i] = ck[:new_len]
                assert cv is not None
                self.ctx_v_cache[i] = cv[:new_len]

    @torch.no_grad()
    def load_mtp_safetensors(self, mtp_path: str | Path, device: str | torch.device = "cpu") -> int:
        from safetensors import safe_open

        dev = torch.device(device)
        loaded = 0
        with safe_open(str(mtp_path), framework="pt", device="cpu") as f:
            for k in list(f.keys()):
                t = f.get_tensor(k).to(dev)
                if k == "fuse_weight":
                    self.fuse_weight.data.copy_(t)
                elif k == "mask_embed":
                    self.mask_embed.data.copy_(t)
                elif k == "norm.weight":
                    self.norm.data.copy_(t)
                elif k.startswith("markov_head."):
                    sub = k[len("markov_head.") :]
                    mh = self.markov_head
                    if sub == "dflare_norm.weight":
                        mh.dflare_norm.data.copy_(t)
                    elif sub == "hidden_out.weight":
                        mh.hidden_out.weight.data.copy_(t)
                    elif sub == "hidden_out.bias":
                        mh.hidden_out.bias.data.copy_(t)
                    elif sub == "markov_w1.weight":
                        mh.markov_w1.weight.data.copy_(t)
                    elif sub == "rnn_proj.weight":
                        mh.rnn_proj.weight.data.copy_(t)
                    elif sub == "rnn_proj.bias":
                        mh.rnn_proj.bias.data.copy_(t)
                elif k.startswith("layers."):
                    parts = k.split(".")
                    li = int(parts[1])
                    rest = ".".join(parts[2:])
                    layer = self.layers[li]
                    if rest == "dflare_norm.weight":
                        layer.dflare_norm.data.copy_(t)
                    elif rest == "input_layernorm.weight":
                        layer.input_layernorm.data.copy_(t)
                    elif rest == "post_attention_layernorm.weight":
                        layer.post_attention_layernorm.data.copy_(t)
                    elif rest.startswith("self_attn."):
                        sub = rest[len("self_attn.") :]
                        if sub.endswith(".weight"):
                            attr = sub[:-7]
                            obj = getattr(layer, attr)
                            if isinstance(obj, nn.Linear):
                                obj.weight.data.copy_(t)
                            else:
                                obj.data.copy_(t)
                    elif rest.startswith("mlp."):
                        sub = rest[len("mlp.") :]
                        attr = sub[:-7]
                        getattr(layer.mlp, attr).weight.data.copy_(t)
                loaded += 1
        return loaded

    def _mix(self, tap_states: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        alpha = torch.softmax(self.fuse_weight[row].float(), dim=-1)
        mixed = torch.einsum("ntd,t->nd", tap_states.float(), alpha)
        return _rms_norm(mixed, norm_w, self.eps).to(tap_states.dtype)

    @torch.no_grad()
    def append_context(self, tap_states: torch.Tensor, positions: torch.Tensor) -> None:
        for i, layer in enumerate(self.layers):
            ctx = self._mix(tap_states, i, layer.dflare_norm)
            k, v = layer.project_context_kv(ctx, positions, self.rope_theta)
            if self.ctx_k_cache[i] is None:
                self.ctx_k_cache[i] = k
                self.ctx_v_cache[i] = v
            else:
                self.ctx_k_cache[i] = torch.cat([self.ctx_k_cache[i], k], dim=0)
                assert self.ctx_v_cache[i] is not None
                self.ctx_v_cache[i] = torch.cat([self.ctx_v_cache[i], v], dim=0)

    @torch.no_grad()
    def propose_block(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        last_tap_state: torch.Tensor,
        embed_weight: torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        temperature: float = 0.0,
    ) -> tuple[list[int], torch.Tensor]:
        device = lm_head_weight.device
        anchor_t = torch.tensor([anchor_token_id], device=device, dtype=torch.long)
        x = self.mask_embed.unsqueeze(0).expand(self.block_size, -1).clone()
        emb_row = F.embedding(torch.tensor([anchor_token_id], device=embed_weight.device, dtype=torch.long), embed_weight).to(device)
        x[0] = _rms_norm(emb_row, embed_norm_weight, self.eps)[0]
        pos = torch.arange(anchor_pos, anchor_pos + self.block_size, device=device, dtype=torch.long)
        for i, layer in enumerate(self.layers):
            x = layer(x, pos, self.ctx_k_cache[i], self.ctx_v_cache[i], self.rope_theta)
        h_out = _rms_norm(x, self.norm, self.eps)[1:]
        lm_w = lm_head_weight[: self.vocab_size]
        base_logits = F.linear(h_out, lm_w)
        if self.markov_head.fold_weight is None:
            self.markov_head.fold(lm_w)
        f_rnn = self._mix(last_tap_state, self.num_layers, self.markov_head.dflare_norm)
        state = torch.zeros((1, self.markov_head.markov_rank), device=device, dtype=h_out.dtype)
        prev = anchor_t
        cap = self.final_logit_softcapping
        if temperature <= 0.0:
            tok_ts: list[torch.Tensor] = []
            for k in range(self.block_size - 1):
                state, bias = self.markov_head.step_folded_bias(state, prev, h_out[k : k + 1], f_rnn)
                # tanh(x/cap)*cap is strictly monotonic, so argmax(raw) == argmax(softcapped)
                prev = (base_logits[k] + bias[0]).argmax(dim=-1, keepdim=True)
                tok_ts.append(prev)
            draft_ids = _readout_int_list(torch.cat(tok_ts, dim=0))
            draft_probs = torch.ones((self.block_size - 1,), device=device, dtype=torch.float32)
            return draft_ids, draft_probs

        draft_ids: list[int] = []
        draft_probs = torch.empty((self.block_size - 1,), device=device, dtype=torch.float32)
        for k in range(self.block_size - 1):
            state, bias = self.markov_head.step_folded_bias(state, prev, h_out[k : k + 1], f_rnn)
            raw_lg = base_logits[k].float() + bias[0].float()
            lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
            pr = torch.softmax(lg / temperature, dim=-1)
            tok_k = int(torch.multinomial(pr, 1).item())
            draft_ids.append(tok_k)
            draft_probs[k] = pr[tok_k]
            prev = torch.tensor([tok_k], device=device, dtype=torch.long)
        return draft_ids, draft_probs


@dataclass
class Inkling2MTPConfig:
    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    local_layer_ids: tuple[int, ...] = (0, 2)
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: tuple[int, ...] = (5, 23, 41, 48)
    vocab_size: int = 200058
    padded_vocab_size: int = 201024
    final_logit_softcapping: float = 30.0
    kv_share_visit: int = 41
    model_max_length: int | None = None
    kv_policy: MixedKVPolicy | None = None

    @classmethod
    def mini(cls) -> Inkling2MTPConfig:
        return cls()

    @classmethod
    def small(cls) -> Inkling2MTPConfig:
        return cls(
            hidden_size=4608,
            num_hidden_layers=5,
            num_attention_heads=48,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=18432,
            local_layer_ids=(0, 1, 3, 4),
            sliding_window_size=1024,
            block_size=8,
            markov_rank=256,
            markov_head_type="rnn_hidden",
            target_layer_ids=(5, 11, 17, 23, 29, 35, 41, 48),
            vocab_size=200058,
            padded_vocab_size=201024,
            final_logit_softcapping=30.0,
            kv_share_visit=41,
        )

    @classmethod
    def from_dicts(
        cls, mtp_cfg: dict[str, Any], text_cfg: dict[str, Any] | None = None
    ) -> Inkling2MTPConfig:
        tc = text_cfg or {}
        v_unpad = int(tc.get("unpadded_vocab_size") or tc.get("vocab_size", 200058))
        v_pad = int(tc.get("padded_vocab_size") or tc.get("vocab_size", 201024))
        if v_pad < v_unpad:
            v_pad = v_unpad
        raw_max_len = tc.get("max_position_embeddings") or tc.get("model_max_length")
        return cls(
            hidden_size=int(mtp_cfg["hidden_size"]),
            num_hidden_layers=int(mtp_cfg["num_hidden_layers"]),
            num_attention_heads=int(mtp_cfg["num_attention_heads"]),
            num_key_value_heads=int(mtp_cfg["num_key_value_heads"]),
            head_dim=int(mtp_cfg["head_dim"]),
            intermediate_size=int(mtp_cfg["intermediate_size"]),
            rms_norm_eps=float(mtp_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(mtp_cfg.get("rope_theta", 1_000_000.0)),
            local_layer_ids=tuple(int(x) for x in mtp_cfg.get("local_layer_ids", [])),
            sliding_window_size=int(mtp_cfg.get("sliding_window_size", 1024)),
            block_size=int(mtp_cfg.get("block_size", 8)),
            markov_rank=int(mtp_cfg.get("markov_rank", 256)),
            markov_head_type=str(mtp_cfg.get("markov_head_type", "rnn_hidden")),
            target_layer_ids=tuple(int(x) for x in mtp_cfg["target_layer_ids"]),
            vocab_size=v_unpad,
            padded_vocab_size=v_pad,
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            kv_share_visit=int(mtp_cfg.get("kv_share_visit", 41)),
            model_max_length=int(raw_max_len) if raw_max_len is not None else None,
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Inkling2MTPConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        tc = raw.get("text_config", raw.get("llm_config", raw))
        return cls.from_dicts(raw["mtp_config"], tc)

    def to_mtp_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "local_layer_ids": list(self.local_layer_ids),
            "sliding_window_size": self.sliding_window_size,
            "block_size": self.block_size,
            "markov_rank": self.markov_rank,
            "markov_head_type": self.markov_head_type,
            "target_layer_ids": list(self.target_layer_ids),
        }


_MTP_SOLVER_CODECS: frozenset[StorageCodec] = frozenset(
    {
        StorageCodec.BF16,
        StorageCodec.HAD_INT8,
        StorageCodec.HAD_INT6,
        StorageCodec.HAD_INT4,
        StorageCodec.LUT4_16,
        StorageCodec.SEL2_HAD_INT6,
        StorageCodec.SEL2_HAD_INT4,
        StorageCodec.MXFP8,
        StorageCodec.NVFP4,
    }
)

_MTP_CODEC_NAME_MAP: dict[str, StorageCodec] = {
    "bf16": StorageCodec.BF16,
    "had_int8": StorageCodec.HAD_INT8,
    "had8": StorageCodec.HAD_INT8,
    "int8": StorageCodec.HAD_INT8,
    "had_int6": StorageCodec.HAD_INT6,
    "had6": StorageCodec.HAD_INT6,
    "int6": StorageCodec.HAD_INT6,
    "had_int4": StorageCodec.HAD_INT4,
    "had4": StorageCodec.HAD_INT4,
    "int4": StorageCodec.HAD_INT4,
    "lut4_16": StorageCodec.LUT4_16,
    "lut4": StorageCodec.LUT4_16,
    "sel2_had_int6": StorageCodec.SEL2_HAD_INT6,
    "sel2_had_int4": StorageCodec.SEL2_HAD_INT4,
    "mxfp8": StorageCodec.MXFP8,
    "nvfp4": StorageCodec.NVFP4,
    "fp4": StorageCodec.NVFP4,
}


def _estimate_mtp_weight_elems(cfg: Inkling2MTPConfig) -> int:
    h = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    q_dim = int(cfg.num_attention_heads) * int(cfg.head_dim)
    kv_dim = int(cfg.num_key_value_heads) * int(cfg.head_dim)
    per_layer = (q_dim + 2 * kv_dim) * h + q_dim * h + (2 * kv_dim) * h + 3 * inter * h
    return int(cfg.num_hidden_layers) * per_layer


def _solve_mtp_weight_codec(
    cfg: Inkling2MTPConfig,
    *,
    weight_codec: str | StorageCodec | None,
    target_bundle: dict[str, Any] | None,
    eff_block_size: int,
    min_snr_db: float = 31.0,
    max_kl: float = 0.0015,
    max_latency_us: float | None = None,
) -> tuple[StorageCodec, AS5CodecSelection | None]:
    """Select the Pareto-optimal MTP drafter weight storage codec via `select_as5_codec`.

    When `weight_codec` is `None` or `'auto'`, queries live host wired-memory headroom
    (`iogpu.wired_lwm_mb` minus resident target weights & `/mesh0` arena) and solves
    for the lowest-latency codec satisfying `(min_snr_db, max_kl, max_bpe)` over
    M5 Ultra's calibrated `AS5_M5_ULTRA_REGISTRY` (zero manual guessing!).
    """
    import warnings

    raw_env = os.environ.get("WEIGHT_CODEC", "").strip().lower()
    if isinstance(weight_codec, StorageCodec):
        return weight_codec, None
    raw = (raw_env if weight_codec is None else str(weight_codec).strip().lower())
    if raw and raw != "auto":
        if raw in _MTP_CODEC_NAME_MAP:
            warnings.warn(
                f"[mesh_compiler] Manual MTP `weight_codec={raw!r}` override requested; "
                "prefer `weight_codec='auto'` with distortion bounds (`min_snr_db`, `max_kl`) "
                "so the closed-form solver (`select_as5_codec`) picks the optimal storage & "
                "native hardware execution codomain for the host's wired-memory & roofline budget.",
                MeshCompilerDtypeWarning,
                stacklevel=3,
            )
            return _MTP_CODEC_NAME_MAP[raw], None
        raise ValueError(
            f"Unsupported MTP weight_codec: {weight_codec!r} "
            f"(use 'auto' or one of {sorted(_MTP_CODEC_NAME_MAP)})"
        )

    max_bpe: float | None = None
    if target_bundle is not None and isinstance(target_bundle, dict) and "decode" in target_bundle:
        res_bytes = int(target_bundle["decode"].stats.weight_bytes)
        mesh0_bytes = (2 * 1024 * 1024 * 1024) if int(target_bundle.get("world_size", 1)) > 1 else 0
        headroom = query_host_wired_headroom_bytes(res_bytes, mesh0_arena_bytes=mesh0_bytes)
        if headroom is not None:
            n_elems = max(1, _estimate_mtp_weight_elems(cfg))
            # Reserve 256 MiB for Markov head + KV caches + page table
            avail_w_bytes = max(256 * 1024 * 1024, headroom - 256 * 1024 * 1024)
            max_bpe = (avail_w_bytes * 8.0) / float(n_elems)

    sel = select_as5_codec(
        DataDomain.WEIGHT,
        (int(eff_block_size), int(cfg.intermediate_size), int(cfg.hidden_size)),
        max_kl=float(max_kl),
        min_snr_db=float(min_snr_db),
        max_bpe=max_bpe,
        max_latency_us=max_latency_us,
        allowed_codecs=_MTP_SOLVER_CODECS,
        allow_aot=False,
    )
    return sel.codec, sel


def _resolve_legacy_storage_codec(
    codec_obj: Any,
    default: StorageCodec = StorageCodec.LUT4_16,
) -> StorageCodec:
    """Resolve a ``CodecDescriptor`` or ``CodecExpr`` to a legacy ``StorageCodec``.

    Explicitly checks ``resolved is not None`` so ``StorageCodec.BF16`` (``0``)
    is never falsy-coerced into ``default``.
    """
    from .codec_algebra import CodecDescriptor, lower_atom_to_storage_codec

    if codec_obj is None:
        return default
    resolved = (
        codec_obj.to_legacy_storage_codec()
        if isinstance(codec_obj, CodecDescriptor)
        else lower_atom_to_storage_codec(codec_obj)
    )
    return resolved if resolved is not None else default


def _wcodec_block64_data_bytes(codec: StorageCodec) -> int:
    if codec == StorageCodec.BF16:
        return 128
    if codec in (StorageCodec.HAD_INT4, StorageCodec.SEL2_HAD_INT4, StorageCodec.NVFP4, StorageCodec.LUT4_16):
        return 32
    if codec in (StorageCodec.HAD_INT6, StorageCodec.SEL2_HAD_INT6):
        return 48
    return 64  # HAD_INT8, MXFP8


_GPU_PACK_LIB_CACHE: list[Any] = []


def _pack_wcodec_2d_gpu(
    w_bf16: torch.Tensor,
    codec: StorageCodec,
    *,
    depth_idx: int = 0,
    hessian_64: torch.Tensor | None = None,
    use_ldlq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack weight [N, K] into ANY Metal 4 `StorageCodec`.

    Uses `codec_optimizer.pack_wcodec_2d` for `LUT4_16`, Walsh-antithetic `depth_idx > 0`,
    and Hessian-weighted LDLQ (`hessian_64 is not None`), and uses fast on-GPU
    `mesh_graph_wcodec_pack` for standard depth-0 RTN codecs.
    """
    codec = StorageCodec(codec)
    if (
        codec in (StorageCodec.NVFP4, StorageCodec.LUT4_16)
        or (int(depth_idx) & 63) != 0
        or (hessian_64 is not None and use_ldlq)
    ):
        from .codec_optimizer import pack_wcodec_2d

        return pack_wcodec_2d(
            w_bf16,
            codec,
            depth_idx=int(depth_idx) & 63,
            hessian_64=hessian_64,
            use_ldlq=use_ldlq,
        )
    w_c = w_bf16.to(torch.bfloat16).contiguous()
    n_out, k_in = int(w_c.shape[0]), int(w_c.shape[1])
    assert (k_in % 64) == 0, f"codec {codec.name} requires K % 64 == 0, got K={k_in}"
    if not _GPU_PACK_LIB_CACHE:
        lib = load_libmesh_graph()
        lib.mesh_graph_wcodec_pack.argtypes = [
            _C.c_void_p, _C.c_uint32, _C.c_uint32, _C.c_uint32,
            _C.c_void_p, _C.c_void_p, _C.c_void_p, _C.c_void_p, _C.c_uint32,
        ]
        lib.mesh_graph_wcodec_pack.restype = _C.c_int
        _GPU_PACK_LIB_CACHE.append(lib)
    lib = _GPU_PACK_LIB_CACHE[0]
    n_blks_k = k_in // 64
    b64 = _wcodec_block64_data_bytes(codec)
    w_data = torch.empty((n_out, n_blks_k * b64), dtype=torch.uint8)
    if codec == StorageCodec.MXFP8:
        w_scale = torch.empty((n_out, k_in // 32), dtype=torch.uint8)
    else:
        w_scale = torch.empty((n_out, n_blks_k), dtype=torch.float16)
    if codec in (StorageCodec.SEL2_HAD_INT4, StorageCodec.SEL2_HAD_INT6):
        w_meta = torch.zeros((n_out, n_blks_k * 6), dtype=torch.uint8)
    else:
        w_meta = torch.ones((16,), dtype=torch.float32)
    rc = int(
        lib.mesh_graph_wcodec_pack(
            None,
            int(codec),
            n_out,
            k_in,
            w_c.data_ptr(),
            w_data.data_ptr(),
            w_scale.data_ptr(),
            w_meta.data_ptr(),
            0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"mesh_graph_wcodec_pack(codec={codec.name}, N={n_out}, K={k_in}) failed rc={rc}")
    return w_data, w_scale, w_meta


class _MTPCompiledLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        codec: StorageCodec = StorageCodec.BF16,
        *,
        depth_idx: int = 0,
        use_ldlq: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.depth_idx = int(depth_idx) & 63
        self.use_ldlq = bool(use_ldlq)
        req_align = 16 if codec == StorageCodec.NVFP4 else 64
        if codec != StorageCodec.BF16 and (self.in_features % req_align) == 0:
            self.codec = codec
            self.weight = None
            if codec == StorageCodec.NVFP4:
                self.w_data = nn.Parameter(
                    torch.zeros(self.out_features, self.in_features // 2, dtype=torch.uint8), requires_grad=False
                )
                self.w_scale = nn.Parameter(
                    torch.zeros(self.out_features, self.in_features // 16, dtype=torch.uint8), requires_grad=False
                )
                self.w_meta = nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
            else:
                n_blks_k = self.in_features // 64
                b64 = _wcodec_block64_data_bytes(codec)
                self.w_data = nn.Parameter(
                    torch.zeros(self.out_features, n_blks_k * b64, dtype=torch.uint8), requires_grad=False
                )
                if codec == StorageCodec.MXFP8:
                    self.w_scale = nn.Parameter(
                        torch.zeros(self.out_features, self.in_features // 32, dtype=torch.uint8), requires_grad=False
                    )
                else:
                    self.w_scale = nn.Parameter(
                        torch.zeros(self.out_features, n_blks_k, dtype=torch.float16),  # mesh-dtype-allow: ScaleFmt.BLK64_FP16 scale trailer
                        requires_grad=False,
                    )
                if codec in (StorageCodec.SEL2_HAD_INT4, StorageCodec.SEL2_HAD_INT6):
                    self.w_meta = nn.Parameter(
                        torch.zeros(self.out_features, n_blks_k * 6, dtype=torch.uint8), requires_grad=False
                    )
                else:
                    self.w_meta = nn.Parameter(torch.ones(16, dtype=torch.float32), requires_grad=False)
        else:
            self.codec = StorageCodec.BF16
            self.weight = nn.Parameter(
                torch.zeros(self.out_features, self.in_features, dtype=torch.bfloat16), requires_grad=False
            )
            self.w_data = None
            self.w_scale = None
            self.w_meta = None

    @torch.no_grad()
    def load_bf16(self, w: torch.Tensor, *, hessian_64: torch.Tensor | None = None) -> None:
        if self.codec != StorageCodec.BF16:
            assert self.w_data is not None and self.w_scale is not None and self.w_meta is not None
            wd, ws, wm = _pack_wcodec_2d_gpu(
                w, self.codec, depth_idx=self.depth_idx, hessian_64=hessian_64, use_ldlq=self.use_ldlq
            )
            self.w_data.data.copy_(wd)
            self.w_scale.data.copy_(ws)
            self.w_meta.data.copy_(wm)
        else:
            assert self.weight is not None
            self.weight.data.copy_(w.to(torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.codec != StorageCodec.BF16:
            assert self.w_data is not None and self.w_scale is not None and self.w_meta is not None
            return torch.ops.mesh.wcodec_linear(
                x,
                self.w_data,
                self.w_scale,
                self.w_meta,
                int(self.codec),
                int(ExecCodomain.AUTO),
                self.out_features,
                self.in_features,
                None,
                0.0,
                self.depth_idx,
            )
        assert self.weight is not None
        return F.linear(x, self.weight)


class BlockSplitCompiledLinear(nn.Module):
    """Composable multi-stratum BlockSplit linear lowering any recursive `BlockSplitSum`.

    Supports arbitrary nested codecs inside `bulk` and `mid` (including `LUT4_16`,
    `SparseOutlierSplit` over `FWHT64(INT4|INT6)`, and Walsh-antithetic `depth_idx`)
    paired with an optional `FP32` outlier stratum `hp` — zero dense `BF16`/`FP16` weights.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        expr: Any,
        *,
        depth_idx: int = 0,
        use_ldlq: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        from .codec_algebra import BlockSplitSum, lower_atom_to_storage_codec

        assert isinstance(expr, BlockSplitSum)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.expr = expr
        self.depth_idx = int(depth_idx) & 63
        self.use_ldlq = bool(use_ldlq)

        by_name = {s.name: s for s in expr.strata if s.width > 0}
        s_bulk = by_name.get("bulk")
        s_mid = by_name.get("mid")
        s_hp = by_name.get("hp")

        self.k_bulk = int(s_bulk.width) if s_bulk is not None else 0
        self.k_mid = int(s_mid.width) if s_mid is not None else 0
        self.k_hp = int(s_hp.width) if s_hp is not None else 0
        assert self.k_bulk + self.k_mid + self.k_hp == self.in_features

        self.bulk_codec = _resolve_legacy_storage_codec(
            s_bulk.codec if s_bulk is not None else None,
            StorageCodec.HAD_INT4,
        )
        self.mid_codec = _resolve_legacy_storage_codec(
            s_mid.codec if s_mid is not None else None,
            StorageCodec.HAD_INT6,
        )

        perm_init = (
            torch.tensor(expr.perm_indices, dtype=torch.int32)
            if (expr.perm_indices and len(expr.perm_indices) == self.in_features)
            else torch.arange(self.in_features, dtype=torch.int32)
        )
        self.register_buffer("perm", perm_init)

        def _alloc_tier(k_t: int, sc: StorageCodec):
            if k_t <= 0:
                return None, None, None
            if sc == StorageCodec.NVFP4:
                wd = nn.Parameter(torch.zeros(self.out_features, k_t // 2, dtype=torch.uint8), requires_grad=False)
                ws = nn.Parameter(torch.zeros(self.out_features, k_t // 16, dtype=torch.uint8), requires_grad=False)
                wm = nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
                return wd, ws, wm
            nb = k_t // 64
            wd = nn.Parameter(torch.zeros(self.out_features, nb * _wcodec_block64_data_bytes(sc), dtype=torch.uint8), requires_grad=False)
            ws = (
                nn.Parameter(torch.zeros(self.out_features, k_t // 32, dtype=torch.uint8), requires_grad=False)
                if sc == StorageCodec.MXFP8
                else nn.Parameter(
                    torch.zeros(self.out_features, nb, dtype=torch.float16),  # mesh-dtype-allow: ScaleFmt.BLK64_FP16 scale trailer
                    requires_grad=False,
                )
            )
            wm = (
                nn.Parameter(torch.zeros(self.out_features, nb * 6, dtype=torch.uint8), requires_grad=False)
                if sc in (StorageCodec.SEL2_HAD_INT4, StorageCodec.SEL2_HAD_INT6)
                else nn.Parameter(torch.ones(16, dtype=torch.float32), requires_grad=False)
            )
            return wd, ws, wm

        self.w_bulk, self.s_bulk, self.m_bulk = _alloc_tier(self.k_bulk, self.bulk_codec)
        self.w_mid, self.s_mid, self.m_mid = _alloc_tier(self.k_mid, self.mid_codec)
        self.w_hp = (
            nn.Parameter(torch.zeros(self.out_features, self.k_hp, dtype=torch.float32), requires_grad=False)
            if self.k_hp > 0
            else None
        )
        self.bias = (
            nn.Parameter(torch.zeros(self.out_features, dtype=torch.bfloat16), requires_grad=False)
            if bias
            else None
        )

    @torch.no_grad()
    def load_weights(
        self,
        w: torch.Tensor,
        *,
        recompute_perm: bool = True,
        bias: torch.Tensor | None = None,
        hessian_64: torch.Tensor | None = None,
    ) -> None:
        w_f = w.float()
        if recompute_perm:
            col_e = w_f.pow(2).sum(dim=0)
            perm = torch.argsort(col_e, descending=False).to(torch.int32)
            self.perm.copy_(perm)
        w_p = w_f.index_select(1, self.perm.long()).contiguous()
        off = 0
        if self.k_bulk > 0:
            assert self.w_bulk is not None and self.s_bulk is not None and self.m_bulk is not None
            hb = hessian_64[: self.k_bulk // 64] if (hessian_64 is not None and hessian_64.ndim == 3) else hessian_64
            wd, ws, wm = _pack_wcodec_2d_gpu(
                w_p[:, off : off + self.k_bulk],
                self.bulk_codec,
                depth_idx=self.depth_idx,
                hessian_64=hb,
                use_ldlq=self.use_ldlq,
            )
            self.w_bulk.data.copy_(wd)
            self.s_bulk.data.copy_(ws)
            self.m_bulk.data.copy_(wm)
            off += self.k_bulk
        if self.k_mid > 0:
            assert self.w_mid is not None and self.s_mid is not None and self.m_mid is not None
            hm = (
                hessian_64[off // 64 : (off + self.k_mid) // 64]
                if (hessian_64 is not None and hessian_64.ndim == 3)
                else hessian_64
            )
            wd, ws, wm = _pack_wcodec_2d_gpu(
                w_p[:, off : off + self.k_mid],
                self.mid_codec,
                depth_idx=self.depth_idx,
                hessian_64=hm,
                use_ldlq=self.use_ldlq,
            )
            self.w_mid.data.copy_(wd)
            self.s_mid.data.copy_(ws)
            self.m_mid.data.copy_(wm)
            off += self.k_mid
        if self.k_hp > 0:
            assert self.w_hp is not None
            self.w_hp.data.copy_(w_p[:, off : off + self.k_hp])
        if bias is not None and self.bias is not None:
            self.bias.data.copy_(bias.to(torch.bfloat16))

    @torch.no_grad()
    def load_bf16(self, w: torch.Tensor) -> None:
        self.load_weights(w, recompute_perm=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.ops.mesh.block_split_linear(
            x,
            self.perm,
            self.w_bulk,
            self.s_bulk,
            self.w_mid,
            self.s_mid,
            self.w_hp,
            self.k_bulk,
            self.k_mid,
            self.k_hp,
            int(self.bulk_codec),
            int(self.mid_codec),
            0.0,
            self.m_bulk,
            self.m_mid,
            self.depth_idx,
        )
        if self.bias is not None:
            y = y + self.bias
        return y


def _fit_codec_expr_to_k(expr: Any, k: int) -> Any:
    from .codec_algebra import BlockSplitSum, BlockStratum

    if not isinstance(expr, BlockSplitSum) or expr.k_total == k:
        return expr
    scale = float(k) / max(1.0, float(expr.k_total))
    by_name = {s.name: s for s in expr.strata if s.width > 0}
    s_bulk = by_name.get("bulk")
    s_mid = by_name.get("mid")
    s_hp = by_name.get("hp")
    k_hp_raw = max(0, int(round((s_hp.width if s_hp else 0) * scale))) if s_hp else 0
    k_mid = (int(round((s_mid.width if s_mid else 0) * scale)) // 64) * 64 if s_mid else 0
    rem = max(0, k - k_mid - k_hp_raw)
    k_bulk = (rem // 64) * 64 if s_bulk else 0
    k_hp = k - k_bulk - k_mid
    if k_bulk <= 0 and s_bulk is not None and k >= 64:
        k_bulk = max(64, ((k - k_mid) // 64) * 64)
        k_hp = k - k_bulk - k_mid
    strata: list[BlockStratum] = []
    if s_bulk is not None and k_bulk > 0:
        strata.append(BlockStratum("bulk", k_bulk, s_bulk.codec))
    if s_mid is not None and k_mid > 0:
        strata.append(BlockStratum("mid", k_mid, s_mid.codec))
    if s_hp is not None and k_hp > 0:
        strata.append(BlockStratum("hp", k_hp, s_hp.codec))
    elif k_hp > 0 and s_bulk is not None:
        from .codec_algebra import ATOM_FP32
        strata.append(BlockStratum("hp", k_hp, ATOM_FP32))
    return BlockSplitSum(strata=tuple(strata), perm_indices=tuple(range(k)), k_total=k)


def _make_mtp_linear(in_features: int, out_features: int, codec_spec: Any) -> nn.Module:
    from .codec_algebra import CodecDescriptor, CodecExpr, lower_expr_to_descriptor
    from .codec_optimizer import extract_codec_pack_spec
    from .fx_metal import CompiledCodecLinear, WCodecCompiledLinear

    if isinstance(codec_spec, CodecDescriptor):
        return WCodecCompiledLinear(in_features, out_features, codec=codec_spec, use_ldlq=True)
    if isinstance(codec_spec, CodecExpr):
        direct_desc = lower_expr_to_descriptor(codec_spec)
        if direct_desc is not None:
            spec = extract_codec_pack_spec(codec_spec)
            return WCodecCompiledLinear(
                in_features, out_features, codec=direct_desc, use_ldlq=bool(spec["use_ldlq"])
            )
        spec = extract_codec_pack_spec(codec_spec)
        kind = spec["kind"]
        use_ldlq = bool(spec["use_ldlq"])
        if kind == "block_split":
            fitted = _fit_codec_expr_to_k(spec["expr"], in_features)
            return CompiledCodecLinear(in_features, out_features, fitted, use_ldlq=use_ldlq)
        if kind == "residual" and min(in_features, out_features) >= 64:
            return CompiledCodecLinear(in_features, out_features, codec_spec, use_ldlq=use_ldlq)
        return WCodecCompiledLinear(
            in_features,
            out_features,
            codec=spec.get("codec_desc") or spec["base_codec"],
            depth_idx=int(spec["depth_idx"]),
            use_ldlq=use_ldlq,
        )
    return _MTPCompiledLinear(in_features, out_features, codec=codec_spec)


class _CompiledDSparkCtxLayer(nn.Module):
    def __init__(
        self,
        cfg: Inkling2MTPConfig,
        is_local: bool,
        codec: StorageCodec,
        layer_idx: int = 0,
        layer_codecs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.is_local = is_local
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.rope_theta = cfg.rope_theta
        self.sliding_window = cfg.sliding_window_size
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        self.dflare_norm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        kv_c = (layer_codecs or {}).get(f"layers.{layer_idx}.kv_proj_ctx", codec)
        self.kv_proj_ctx = _make_mtp_linear(cfg.hidden_size, 2 * kv_dim, kv_c)
        self.k_norm_ctx = nn.Parameter(torch.ones(cfg.head_dim, dtype=torch.bfloat16), requires_grad=False)


_DEFAULT_MTP_INITIAL_GLOBAL_SEQ = 2048
_MAX_MTP_AUTO_INITIAL_GLOBAL_SEQ = 8192


def _resolve_mtp_kv_capacities(
    cfg: Inkling2MTPConfig,
    *,
    eff_block_size: int,
    max_seq_len: int | None = None,
    target_bundle: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Derive bounded local ring capacity and initial global KV capacity.

    Local sliding-window layers (``cfg.local_layer_ids``) are bounded by
    ``sliding_window_size + eff_block_size`` regardless of sequence length.
    Global layers derive initial capacity from ``max_seq_len``,
    ``target_bundle["max_seq_len"]``, or ``cfg.model_max_length`` (clamped to
    avoid OOM on synthetic configs) and grow dynamically on demand.
    """
    local_ring_cap = max(
        int(cfg.sliding_window_size) + int(eff_block_size),
        int(eff_block_size) + 16,
    )
    if max_seq_len is not None:
        base_global = int(max_seq_len)
    elif target_bundle is not None and target_bundle.get("max_seq_len") is not None:
        base_global = int(target_bundle["max_seq_len"])
    elif cfg.model_max_length is not None and cfg.model_max_length > 0:
        base_global = min(int(cfg.model_max_length), _MAX_MTP_AUTO_INITIAL_GLOBAL_SEQ)
    else:
        base_global = _DEFAULT_MTP_INITIAL_GLOBAL_SEQ
    global_max_seq = max(base_global + int(eff_block_size), int(eff_block_size) + 16)
    return local_ring_cap, global_max_seq


class _CompiledDSparkCtxStep(nn.Module):
    """Exportable Metal 4 context-KV projection step for official DSpark `mtp.safetensors`."""

    def __init__(
        self,
        cfg: Inkling2MTPConfig,
        *,
        max_seq: int,
        eff_block_size: int,
        local_ring_cap: int | None = None,
        codec: StorageCodec = StorageCodec.BF16,
        fuse_alpha: list[list[float]] | None = None,
        layer_codecs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.max_seq = int(max_seq)
        self.eff_block_size = int(eff_block_size)
        self.local_ring_cap = (
            int(local_ring_cap)
            if local_ring_cap is not None
            else max(
                int(cfg.sliding_window_size) + self.eff_block_size,
                self.eff_block_size + 16,
            )
        )
        self.n_taps = len(cfg.target_layer_ids)
        local_set = set(cfg.local_layer_ids)
        self.local_layer_map: dict[int, int] = {}
        self.global_layer_map: dict[int, int] = {}
        for i in range(cfg.num_hidden_layers):
            if i in local_set:
                self.local_layer_map[i] = len(self.local_layer_map)
            else:
                self.global_layer_map[i] = len(self.global_layer_map)
        self.layers = nn.ModuleList(
            _CompiledDSparkCtxLayer(cfg, i in local_set, codec=codec, layer_idx=i, layer_codecs=layer_codecs)
            for i in range(cfg.num_hidden_layers)
        )
        self.markov_dflare_norm = nn.Parameter(
            torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.register_buffer(
            "dummy_freqs", torch.ones(cfg.head_dim // 2, dtype=torch.float32)
        )
        if fuse_alpha is None:
            uni = 1.0 / max(1, self.n_taps)
            self.fuse_alpha = [
                [uni] * self.n_taps for _ in range(cfg.num_hidden_layers + 1)
            ]
        else:
            self.fuse_alpha = [[float(v) for v in row] for row in fuse_alpha]

    def _mix_taps(self, tap_states: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        w = self.fuse_alpha[row]
        acc = tap_states[0] * w[0]
        for t in range(1, self.n_taps):
            acc = acc + (tap_states[t] * w[t])
        return torch.ops.mesh.rms_norm(acc, norm_w, self.cfg.rms_norm_eps)

    def _mix_last_tap(self, tap_states: torch.Tensor, row: int, norm_w: torch.Tensor, t_ctx: int) -> torch.Tensor:
        w = self.fuse_alpha[row]
        if t_ctx == 1:
            return self._mix_taps(tap_states, row, norm_w)
        acc = tap_states[0][t_ctx - 1 : t_ctx] * w[0]
        for t in range(1, self.n_taps):
            acc = acc + (tap_states[t][t_ctx - 1 : t_ctx] * w[t])
        return torch.ops.mesh.rms_norm(acc, norm_w, self.cfg.rms_norm_eps)

    def forward(
        self,
        tap_states: torch.Tensor,
        ctx_pos: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        k_local_caches: torch.Tensor | None = None,
        v_local_caches: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_ctx = int(tap_states.shape[1])
        use_hybrid = k_local_caches is not None and v_local_caches is not None
        for i, layer in enumerate(self.layers):
            ctx_h = self._mix_taps(tap_states, i, layer.dflare_norm)
            kv_ctx = layer.kv_proj_ctx(ctx_h)
            eff_win = (
                (layer.sliding_window + self.eff_block_size) if layer.is_local else 0
            )
            if use_hybrid and layer.is_local:
                assert k_local_caches is not None and v_local_caches is not None
                li = self.local_layer_map[i]
                k_c, v_c = k_local_caches[li], v_local_caches[li]
                cap = self.local_ring_cap
            elif use_hybrid:
                gi = self.global_layer_map[i]
                k_c, v_c = k_caches[gi], v_caches[gi]
                cap = self.max_seq
            else:
                k_c, v_c = k_caches[i], v_caches[i]
                cap = self.max_seq
            torch.ops.mesh.head_norm_rope_kv(
                kv_ctx,
                layer.k_norm_ctx,
                layer.k_norm_ctx,
                ctx_pos,
                self.dummy_freqs,
                0,
                layer.num_kv_heads,
                layer.head_dim,
                1 | 0x80,
                layer.rope_theta,
                cap,
                eff_win,
                layer.eps,
                k_c,
                v_c,
                t_ctx,
            )
        return self._mix_last_tap(
            tap_states, self.cfg.num_hidden_layers, self.markov_dflare_norm, t_ctx
        )


class _CompiledDSparkBlockLayer(nn.Module):
    def __init__(
        self,
        cfg: Inkling2MTPConfig,
        is_local: bool,
        codec: StorageCodec,
        layer_idx: int = 0,
        layer_codecs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.is_local = is_local
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.rope_theta = cfg.rope_theta
        self.sliding_window = cfg.sliding_window_size
        self.scaling = cfg.head_dim**-0.5

        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        lc = layer_codecs or {}
        pfx = f"layers.{layer_idx}."
        self.input_layernorm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.post_attention_layernorm = nn.Parameter(
            torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.qkv_proj = _make_mtp_linear(cfg.hidden_size, q_dim + 2 * kv_dim, lc.get(pfx + "qkv_proj", codec))
        self.q_norm = nn.Parameter(torch.ones(cfg.head_dim, dtype=torch.bfloat16), requires_grad=False)
        self.k_norm = nn.Parameter(torch.ones(cfg.head_dim, dtype=torch.bfloat16), requires_grad=False)
        self.o_proj = _make_mtp_linear(q_dim, cfg.hidden_size, lc.get(pfx + "o_proj", codec))
        self.gate_proj = _make_mtp_linear(cfg.hidden_size, cfg.intermediate_size, lc.get(pfx + "gate_proj", codec))
        self.up_proj = _make_mtp_linear(cfg.hidden_size, cfg.intermediate_size, lc.get(pfx + "up_proj", codec))
        self.down_proj = _make_mtp_linear(cfg.intermediate_size, cfg.hidden_size, lc.get(pfx + "down_proj", codec))


class _CompiledDSparkBlockStep(nn.Module):
    """Exportable single-CB Metal 4 DSpark block-parallel draft graph (B=block_size)."""

    def __init__(
        self,
        cfg: Inkling2MTPConfig,
        *,
        max_seq: int,
        eff_block_size: int,
        local_ring_cap: int | None = None,
        codec: StorageCodec = StorageCodec.BF16,
        world_size: int = 1,
        rank: int = 0,
        vocab_parallel: bool = False,
        vocab_parallel_markov: bool = False,
        include_unembed: bool = True,
        enable_markov_metal: bool = False,
        write_markov_logits: bool = False,
        fold_int8: bool = True,
        tree_lanes: int = 3,
        return_top8_probs: bool = True,
        shared_embed: torch.Tensor | None = None,
        shared_unembed: torch.Tensor | None = None,
        layer_codecs: dict[str, Any] | None = None,
        lm_head_bs_dims: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.lm_head_bs_dims = tuple(int(x) for x in lm_head_bs_dims) if lm_head_bs_dims is not None else None
        self.max_seq = int(max_seq)
        self.eff_block_size = int(eff_block_size)
        self.local_ring_cap = (
            int(local_ring_cap)
            if local_ring_cap is not None
            else max(
                int(cfg.sliding_window_size) + self.eff_block_size,
                self.eff_block_size + 16,
            )
        )
        self.n_spec = self.eff_block_size - 1
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.vocab_parallel = bool(vocab_parallel) and (self.world_size > 1)
        self.vocab_parallel_markov = bool(vocab_parallel_markov) and self.vocab_parallel
        self.include_unembed = bool(include_unembed)
        self.enable_markov_metal = (
            bool(enable_markov_metal)
            and self.include_unembed
            and (not self.vocab_parallel or self.vocab_parallel_markov)
        )
        self.write_markov_logits = bool(write_markov_logits)
        self.fold_int8 = bool(fold_int8) and self.enable_markov_metal
        self.tree_lanes = max(1, min(8, int(tree_lanes))) if (self.enable_markov_metal and not self.write_markov_logits) else 1
        self.return_top8_probs = bool(return_top8_probs) and self.enable_markov_metal
        if self.vocab_parallel:
            v_total = cfg.vocab_size
            v_base = v_total // self.world_size
            self.vocab_start = self.rank * v_base
            self.vocab_end = (
                v_total if self.rank == self.world_size - 1 else (self.rank + 1) * v_base
            )
        else:
            self.vocab_start = 0
            self.vocab_end = cfg.padded_vocab_size

        if shared_embed is not None and tuple(shared_embed.shape) == (cfg.padded_vocab_size, cfg.hidden_size):
            self.embed_tokens = nn.Parameter(shared_embed, requires_grad=False)
        else:
            self.embed_tokens = nn.Parameter(
                torch.zeros(cfg.padded_vocab_size, cfg.hidden_size, dtype=torch.bfloat16),
                requires_grad=False,
            )
        self.embed_norm_weight = nn.Parameter(
            torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.mask_embed_block = nn.Parameter(
            torch.zeros(self.eff_block_size - 1, cfg.hidden_size, dtype=torch.bfloat16),
            requires_grad=False,
        )
        local_set = set(cfg.local_layer_ids)
        self.local_layer_map: dict[int, int] = {}
        self.global_layer_map: dict[int, int] = {}
        for i in range(cfg.num_hidden_layers):
            if i in local_set:
                self.local_layer_map[i] = len(self.local_layer_map)
            else:
                self.global_layer_map[i] = len(self.global_layer_map)
        self.layers = nn.ModuleList(
            _CompiledDSparkBlockLayer(cfg, i in local_set, codec=codec, layer_idx=i, layer_codecs=layer_codecs)
            for i in range(cfg.num_hidden_layers)
        )
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        if self.include_unembed and self.lm_head_bs_dims is not None:
            k_bulk, k_mid, k_hp = self.lm_head_bs_dims
            v_rows = self.vocab_end - self.vocab_start
            self.unembed_weight = None
            self.register_buffer("lm_head_perm", torch.arange(cfg.hidden_size, dtype=torch.int32))
            self.register_buffer("lm_head_w_bulk", torch.zeros(v_rows, k_bulk // 2, dtype=torch.uint8))
            self.register_buffer("lm_head_s_bulk", torch.zeros(v_rows, k_bulk // 16, dtype=torch.uint8))
            self.register_buffer("lm_head_w_bulk_meta", torch.ones(1, dtype=torch.float32))
            self.register_buffer("lm_head_w_mid", torch.zeros(v_rows, k_mid, dtype=torch.uint8))
            self.register_buffer("lm_head_s_mid", torch.zeros(v_rows, k_mid // 32, dtype=torch.uint8))
            self.register_buffer("lm_head_w_hp", torch.zeros(v_rows, k_hp, dtype=torch.bfloat16))
        elif self.include_unembed:
            want_u_shape = (self.vocab_end - self.vocab_start, cfg.hidden_size)
            if shared_unembed is not None and tuple(shared_unembed.shape) == want_u_shape:
                self.unembed_weight = nn.Parameter(shared_unembed, requires_grad=False)
            else:
                self.unembed_weight = nn.Parameter(
                    torch.zeros(*want_u_shape, dtype=torch.bfloat16),
                    requires_grad=False,
                )
        else:
            self.unembed_weight = None
        if self.enable_markov_metal:
            rk = int(cfg.markov_rank)
            v_rows = self.vocab_end - self.vocab_start
            self.markov_w1 = nn.Parameter(
                torch.zeros(cfg.padded_vocab_size, rk, dtype=torch.bfloat16), requires_grad=False
            )
            self.rnn_w_ctx = nn.Parameter(
                torch.zeros(3 * rk, 2 * cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
            )
            self.rnn_b_rows = nn.Parameter(
                torch.zeros(self.n_spec, 3 * rk, dtype=torch.bfloat16), requires_grad=False
            )
            self.rnn_w_step = nn.Parameter(
                torch.zeros(3 * rk, 2 * rk, dtype=torch.bfloat16), requires_grad=False
            )
            if self.fold_int8:
                self.fold_weight = nn.Parameter(
                    torch.zeros(v_rows, rk, dtype=torch.int8), requires_grad=False
                )
                self.fold_scale = nn.Parameter(
                    torch.ones(v_rows, dtype=torch.float32), requires_grad=False
                )
            else:
                self.fold_weight = nn.Parameter(
                    torch.zeros(v_rows, rk, dtype=torch.bfloat16), requires_grad=False
                )
                self.fold_scale = None
            self.fold_bias = nn.Parameter(
                torch.full((v_rows,), -1e4, dtype=torch.bfloat16), requires_grad=False
            )
        else:
            self.markov_w1 = None
            self.rnn_w_ctx = None
            self.rnn_b_rows = None
            self.rnn_w_step = None
            self.fold_weight = None
            self.fold_scale = None
            self.fold_bias = None
        self.register_buffer("dummy_freqs", torch.ones(cfg.head_dim // 2, dtype=torch.float32))
        if self.tree_lanes > 1:
            tp = torch.zeros((self.n_spec, self.tree_lanes, 2), dtype=torch.int32)
            for s in range(1, self.n_spec):
                for b in range(self.tree_lanes):
                    if s == 1:
                        tp[s, b, 0] = 0
                        tp[s, b, 1] = b
                    else:
                        tp[s, b, 0] = b
                        tp[s, b, 1] = 0
            self.register_buffer("default_tree_plan", tp)
        else:
            self.default_tree_plan = None

    def forward(
        self,
        anchor_tok: torch.Tensor,
        pos: torch.Tensor,
        kv_end_pos: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        k_local_caches: torch.Tensor | None = None,
        v_local_caches: torch.Tensor | None = None,
        f_rnn: torch.Tensor | None = None,
        active_k: torch.Tensor | None = None,
        temp_buf: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        eps = self.cfg.rms_norm_eps
        emb0 = torch.ops.mesh.rms_norm(
            F.embedding(anchor_tok, self.embed_tokens), self.embed_norm_weight, eps
        )
        x = torch.cat([emb0, self.mask_embed_block], dim=0)
        use_hybrid = k_local_caches is not None and v_local_caches is not None
        for i, layer in enumerate(self.layers):
            h = torch.ops.mesh.rms_norm(x, layer.input_layernorm, eps)
            qkv = layer.qkv_proj(h)
            eff_win = (
                (layer.sliding_window + self.eff_block_size) if layer.is_local else 0
            )
            if use_hybrid and layer.is_local:
                assert k_local_caches is not None and v_local_caches is not None
                li = self.local_layer_map[i]
                k_c, v_c = k_local_caches[li], v_local_caches[li]
                cap = self.local_ring_cap
            elif use_hybrid:
                gi = self.global_layer_map[i]
                k_c, v_c = k_caches[gi], v_caches[gi]
                cap = self.max_seq
            else:
                k_c, v_c = k_caches[i], v_caches[i]
                cap = self.max_seq
            q = torch.ops.mesh.head_norm_rope_kv(
                qkv,
                layer.q_norm,
                layer.k_norm,
                pos,
                self.dummy_freqs,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
                1 | 0x80,
                layer.rope_theta,
                cap,
                eff_win,
                eps,
                k_c,
                v_c,
                self.eff_block_size,
            )
            attn = torch.ops.mesh.kv_sdpa_decode(
                q,
                k_c,
                v_c,
                kv_end_pos,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
                cap,
                eff_win,
                layer.scaling,
                self.eff_block_size,
                True,
            )
            x = x + layer.o_proj(attn)
            h2 = torch.ops.mesh.rms_norm(x, layer.post_attention_layernorm, eps)
            mlp_mid = F.silu(layer.gate_proj(h2)) * layer.up_proj(h2)
            x = x + layer.down_proj(mlp_mid)
        h_out = torch.ops.mesh.rms_norm(x, self.norm, eps)
        h_slots = h_out[1:]

        def _unembed(h_in: torch.Tensor) -> torch.Tensor:
            if self.lm_head_bs_dims is not None:
                kb, km, kh = self.lm_head_bs_dims
                return torch.ops.mesh.block_split_linear(
                    h_in,
                    self.lm_head_perm,
                    self.lm_head_w_bulk,
                    self.lm_head_s_bulk,
                    self.lm_head_w_mid,
                    self.lm_head_s_mid,
                    self.lm_head_w_hp,
                    kb,
                    km,
                    kh,
                    int(StorageCodec.NVFP4),
                    int(StorageCodec.MXFP8),
                    0.0,
                    self.lm_head_w_bulk_meta,
                )
            assert self.unembed_weight is not None
            return F.linear(h_in, self.unembed_weight)

        if self.enable_markov_metal:
            assert (
                (self.unembed_weight is not None or self.lm_head_bs_dims is not None)
                and self.markov_w1 is not None
                and self.rnn_w_ctx is not None
                and self.rnn_b_rows is not None
                and self.rnn_w_step is not None
                and self.fold_weight is not None
                and self.fold_bias is not None
                and f_rnn is not None
            )
            base_logits = _unembed(h_slots)
            f_rep = torch.cat([f_rnn] * self.n_spec, dim=0)
            ctx_in = torch.cat([h_slots, f_rep], dim=-1)
            ctx_proj = F.linear(ctx_in, self.rnn_w_ctx) + self.rnn_b_rows
            out_toks, out_top8, out_lg, out_conf = torch.ops.mesh.dspark_markov_chain(
                base_logits,
                ctx_proj,
                anchor_tok,
                self.markov_w1,
                self.rnn_w_step,
                self.fold_weight,
                self.fold_bias,
                self.tree_lanes,
                self.n_spec,
                self.write_markov_logits,
                float(self.cfg.final_logit_softcapping),
                active_k,
                temp_buf,
                0.0,
                1337,
                self.default_tree_plan,
                self.fold_scale,
                self.return_top8_probs,
            )
            if self.write_markov_logits:
                return out_toks, out_top8, out_lg, out_conf
            return out_toks, out_top8, h_slots, out_conf
        if self.include_unembed:
            base_logits = _unembed(h_slots)
            return h_slots, base_logits
        return h_slots


class _CompiledDSparkBatchHeadStep(nn.Module):
    """Batched Metal 4 unembed + fused Markov chain for Saguaro/SSD fan-out (`B_fan` anchors at once)."""

    def __init__(
        self,
        cfg: Inkling2MTPConfig,
        *,
        b_fan: int,
        n_spec: int,
        write_logits: bool = False,
        fold_int8: bool = True,
        lm_head_bs_dims: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.b_fan = int(b_fan)
        self.n_spec = int(n_spec)
        self.write_logits = bool(write_logits)
        self.fold_int8 = bool(fold_int8)
        self.lm_head_bs_dims = tuple(int(x) for x in lm_head_bs_dims) if lm_head_bs_dims is not None else None
        rk = int(cfg.markov_rank)
        v_rows = cfg.padded_vocab_size

        if self.lm_head_bs_dims is not None:
            kb, km, kh = self.lm_head_bs_dims
            self.unembed_weight: nn.Parameter | None = None
            self.register_buffer("lm_head_perm", torch.arange(cfg.hidden_size, dtype=torch.int32))
            self.register_buffer("lm_head_w_bulk", torch.zeros(v_rows, kb // 2, dtype=torch.uint8))
            self.register_buffer("lm_head_s_bulk", torch.zeros(v_rows, kb // 16, dtype=torch.uint8))
            self.register_buffer("lm_head_w_bulk_meta", torch.ones(1, dtype=torch.float32))
            self.register_buffer("lm_head_w_mid", torch.zeros(v_rows, km, dtype=torch.uint8))
            self.register_buffer("lm_head_s_mid", torch.zeros(v_rows, km // 32, dtype=torch.uint8))
            self.register_buffer("lm_head_w_hp", torch.zeros(v_rows, kh, dtype=torch.bfloat16))
        else:
            self.unembed_weight = nn.Parameter(
                torch.zeros(v_rows, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
            )
        self.markov_w1 = nn.Parameter(
            torch.zeros(v_rows, rk, dtype=torch.bfloat16), requires_grad=False
        )
        self.rnn_w_ctx = nn.Parameter(
            torch.zeros(3 * rk, 2 * cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.rnn_b_rows = nn.Parameter(
            torch.zeros(self.b_fan * self.n_spec, 3 * rk, dtype=torch.bfloat16), requires_grad=False
        )
        self.rnn_w_step = nn.Parameter(
            torch.zeros(3 * rk, 2 * rk, dtype=torch.bfloat16), requires_grad=False
        )
        if self.fold_int8:
            self.fold_weight = nn.Parameter(
                torch.zeros(v_rows, rk, dtype=torch.int8), requires_grad=False
            )
            self.fold_scale = nn.Parameter(
                torch.ones(v_rows, dtype=torch.float32), requires_grad=False
            )
        else:
            self.fold_weight = nn.Parameter(
                torch.zeros(v_rows, rk, dtype=torch.bfloat16), requires_grad=False
            )
            self.fold_scale = None
        self.fold_bias = nn.Parameter(
            torch.full((v_rows,), -1e4, dtype=torch.bfloat16), requires_grad=False
        )

    def forward(
        self,
        h_slots: torch.Tensor,
        anchor_toks: torch.Tensor,
        f_rnn: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        m_tot = self.b_fan * self.n_spec
        if self.lm_head_bs_dims is not None:
            kb, km, kh = self.lm_head_bs_dims
            base_logits = torch.ops.mesh.block_split_linear(
                h_slots,
                self.lm_head_perm,
                self.lm_head_w_bulk,
                self.lm_head_s_bulk,
                self.lm_head_w_mid,
                self.lm_head_s_mid,
                self.lm_head_w_hp,
                kb,
                km,
                kh,
                int(StorageCodec.NVFP4),
                int(StorageCodec.MXFP8),
                0.0,
                self.lm_head_w_bulk_meta,
            )
        else:
            assert self.unembed_weight is not None
            base_logits = F.linear(h_slots, self.unembed_weight)
        f_rep = torch.cat([f_rnn] * m_tot, dim=0)
        ctx_in = torch.cat([h_slots, f_rep], dim=-1)
        ctx_proj = F.linear(ctx_in, self.rnn_w_ctx) + self.rnn_b_rows
        out_toks, out_top8, out_lg, _out_conf = torch.ops.mesh.dspark_markov_chain(
            base_logits,
            ctx_proj,
            anchor_toks,
            self.markov_w1,
            self.rnn_w_step,
            self.fold_weight,
            self.fold_bias,
            self.b_fan,
            self.n_spec,
            self.write_logits,
            float(self.cfg.final_logit_softcapping),
            None,
            None,
            0.0,
            1337,
            None,
            self.fold_scale,
            False,
        )
        if self.write_logits:
            return out_toks, out_top8, out_lg
        return out_toks, out_top8


class _CompiledDSparkBatchedFanoutStep(nn.Module):
    """Single-CB batched Metal 4 Saguaro fan-out: unrolls B_fan backbones + ONE 1x-weight Markov head!"""

    def __init__(
        self,
        backbone: _CompiledDSparkBlockStep,
        head: _CompiledDSparkBatchHeadStep,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.b_fan = int(head.b_fan)
        self.n_spec = int(head.n_spec)

    def forward(
        self,
        anchor_toks: torch.Tensor,
        positions: torch.Tensor,
        kv_end_positions: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        k_local_caches: torch.Tensor,
        v_local_caches: torch.Tensor,
        f_rnn: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        h_list: list[torch.Tensor] = []
        for j in range(self.b_fan):
            h_j = self.backbone(
                anchor_toks[j : j + 1],
                positions[j : j + 1],
                kv_end_positions[j : j + 1],
                k_caches,
                v_caches,
                k_local_caches,
                v_local_caches,
            )
            h_list.append(h_j)
        h_all = torch.cat(h_list, dim=0)
        return self.head(h_all, anchor_toks, f_rnn)


class _CompiledDSparkSymbolicBatchHeadStep(nn.Module):
    """Symbolic `B >= 1` Metal 4 unembed + fused Markov chain for `CompiledShapeFamily`."""

    def __init__(
        self,
        cfg: Inkling2MTPConfig,
        *,
        n_spec: int,
        write_logits: bool = False,
        fold_int8: bool = True,
        return_top8_probs: bool = True,
        v_rows: int | None = None,
        lm_head_bs_dims: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_spec = int(n_spec)
        self.write_logits = bool(write_logits)
        self.fold_int8 = bool(fold_int8)
        self.return_top8_probs = bool(return_top8_probs)
        self.lm_head_bs_dims = tuple(int(x) for x in lm_head_bs_dims) if lm_head_bs_dims is not None else None
        rk = int(cfg.markov_rank)
        v_sz = int(v_rows) if v_rows is not None else int(cfg.padded_vocab_size)

        if self.lm_head_bs_dims is not None:
            kb, km, kh = self.lm_head_bs_dims
            self.unembed_weight: nn.Parameter | None = None
            self.register_buffer("lm_head_perm", torch.arange(cfg.hidden_size, dtype=torch.int32))
            self.register_buffer("lm_head_w_bulk", torch.zeros(v_sz, kb // 2, dtype=torch.uint8))
            self.register_buffer("lm_head_s_bulk", torch.zeros(v_sz, kb // 16, dtype=torch.uint8))
            self.register_buffer("lm_head_w_bulk_meta", torch.ones(1, dtype=torch.float32))
            self.register_buffer("lm_head_w_mid", torch.zeros(v_sz, km, dtype=torch.uint8))
            self.register_buffer("lm_head_s_mid", torch.zeros(v_sz, km // 32, dtype=torch.uint8))
            self.register_buffer("lm_head_w_hp", torch.zeros(v_sz, kh, dtype=torch.bfloat16))
        else:
            self.unembed_weight = nn.Parameter(
                torch.zeros(v_sz, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
            )
        self.markov_w1 = nn.Parameter(
            torch.zeros(cfg.padded_vocab_size, rk, dtype=torch.bfloat16), requires_grad=False
        )
        self.rnn_w_ctx = nn.Parameter(
            torch.zeros(3 * rk, 2 * cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.rnn_b_rows = nn.Parameter(
            torch.zeros(self.n_spec, 3 * rk, dtype=torch.bfloat16), requires_grad=False
        )
        self.rnn_w_step = nn.Parameter(
            torch.zeros(3 * rk, 2 * rk, dtype=torch.bfloat16), requires_grad=False
        )
        if self.fold_int8:
            self.fold_weight = nn.Parameter(
                torch.zeros(v_sz, rk, dtype=torch.int8), requires_grad=False
            )
            self.fold_scale = nn.Parameter(
                torch.ones(v_sz, dtype=torch.float32), requires_grad=False
            )
        else:
            self.fold_weight = nn.Parameter(
                torch.zeros(v_sz, rk, dtype=torch.bfloat16), requires_grad=False
            )
            self.fold_scale = None
        self.fold_bias = nn.Parameter(
            torch.full((v_sz,), -1e4, dtype=torch.bfloat16), requires_grad=False
        )

    def forward(
        self,
        h_slots: torch.Tensor,
        f_rnn_rep: torch.Tensor,
        anchor_toks: torch.Tensor,
        bias_idx: torch.Tensor,
        active_k: torch.Tensor,
        temp_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        b_cur = int(anchor_toks.shape[0])
        if self.lm_head_bs_dims is not None:
            kb, km, kh = self.lm_head_bs_dims
            base_logits = torch.ops.mesh.block_split_linear(
                h_slots,
                self.lm_head_perm,
                self.lm_head_w_bulk,
                self.lm_head_s_bulk,
                self.lm_head_w_mid,
                self.lm_head_s_mid,
                self.lm_head_w_hp,
                kb,
                km,
                kh,
                int(StorageCodec.NVFP4),
                int(StorageCodec.MXFP8),
                0.0,
                self.lm_head_w_bulk_meta,
            )
        else:
            assert self.unembed_weight is not None
            base_logits = F.linear(h_slots, self.unembed_weight)
        ctx_in = torch.cat([h_slots, f_rnn_rep], dim=-1)
        b_rows = F.embedding(bias_idx, self.rnn_b_rows)
        ctx_proj = F.linear(ctx_in, self.rnn_w_ctx) + b_rows
        out_toks, out_top8, out_lg, out_conf = torch.ops.mesh.dspark_markov_chain(
            base_logits,
            ctx_proj,
            anchor_toks,
            self.markov_w1,
            self.rnn_w_step,
            self.fold_weight,
            self.fold_bias,
            b_cur,
            self.n_spec,
            self.write_logits,
            float(self.cfg.final_logit_softcapping),
            active_k,
            temp_buf,
            0.0,
            1337,
            None,
            self.fold_scale,
            self.return_top8_probs,
        )
        if self.write_logits:
            return out_toks, out_top8, out_lg, out_conf
        return out_toks, out_top8, out_conf


def compile_batched_mtp_shape_family(
    cfg: Inkling2MTPConfig,
    *,
    owner_graph: CompiledFXMetal,
    max_batch: int = 8,
    n_spec: int | None = None,
    write_logits: bool = False,
    fold_int8: bool | None = None,
    return_top8_probs: bool = True,
    kv_policy: MixedKVPolicy | None = None,
    page_table_owner: CompiledFXMetal | None = None,
    comm_id: str = "ink2_mtp_batch_head",
    wire_mode: str = "gather",
    lib_path: str | Path | None = None,
    lm_head_bs_dims: tuple[int, int, int] | None = None,
) -> CompiledShapeFamily:
    """Compile a zero-copy `CompiledShapeFamily` for batched `B >= 1` Metal 4 MTP drafting.

    Shares all unembed and folded Markov weights zero-copy from ``owner_graph``
    and optionally shares ``page_table_owner``'s unified scratch pool.

    Args:
        cfg: MTP drafter configuration.
        owner_graph: Compiled graph owning the Markov and unembed weights
            (typically ``Inkling2MTPDrafter.block_step``).
        max_batch: Maximum batch size ``B`` supported by the family.
        n_spec: Draft depth per block; defaults to ``cfg.block_size - 1``.
        write_logits: Whether ``dspark_markov_chain`` materializes full logits.
        fold_int8: Use INT8 folded Markov weights; inferred from
            ``owner_graph`` if omitted.
        return_top8_probs: Emit per-position top-8 probabilities.
        kv_policy: Optional ``MixedKVPolicy`` propagated to IR compilation.
        page_table_owner: Optional graph owning the shared unified page table.
        comm_id: Graph communication identifier prefix.
        wire_mode: Mesh wire mode string.
        lib_path: Optional path to ``libmesh-graph``.

    Returns:
        A ``CompiledShapeFamily`` specialized over ``B in [1 .. max_batch]``.
    """
    eff_n_spec = int(n_spec) if n_spec is not None else max(1, int(cfg.block_size) - 1)
    eff_max_b = max(2, int(max_batch))
    eff_fold_i8 = (
        bool(fold_int8)
        if fold_int8 is not None
        else ("fold_scale" in owner_graph._state_meta)
    )
    v_rows = (
        int(owner_graph._state_meta["unembed_weight"][1][0])
        if "unembed_weight" in owner_graph._state_meta
        else (
            int(owner_graph._state_meta["lm_head_w_hp"][1][0])
            if "lm_head_w_hp" in owner_graph._state_meta
            else int(cfg.padded_vocab_size)
        )
    )
    mod = _CompiledDSparkSymbolicBatchHeadStep(
        cfg,
        n_spec=eff_n_spec,
        write_logits=write_logits,
        fold_int8=eff_fold_i8,
        return_top8_probs=return_top8_probs,
        v_rows=v_rows,
        lm_head_bs_dims=lm_head_bs_dims,
    ).eval()
    shared_buffers: dict[str, tuple[CompiledFXMetal, str]] = {}
    for nm in (
        "unembed_weight",
        "lm_head_perm",
        "lm_head_w_bulk",
        "lm_head_s_bulk",
        "lm_head_w_bulk_meta",
        "lm_head_w_mid",
        "lm_head_s_mid",
        "lm_head_w_hp",
        "markov_w1",
        "rnn_w_ctx",
        "rnn_b_rows",
        "rnn_w_step",
        "fold_weight",
        "fold_scale",
        "fold_bias",
    ):
        if nm in owner_graph._state_meta:
            shared_buffers[nm] = (owner_graph, nm)

    def _make_inputs(b: int) -> tuple[torch.Tensor, ...]:
        m_tot = int(b) * eff_n_spec
        return (
            torch.zeros((m_tot, cfg.hidden_size), dtype=torch.bfloat16),
            torch.zeros((m_tot, cfg.hidden_size), dtype=torch.bfloat16),
            torch.zeros((int(b),), dtype=torch.int32),
            torch.zeros((m_tot,), dtype=torch.int32),
            torch.tensor([eff_n_spec], dtype=torch.int32),
            torch.zeros((1,), dtype=torch.float32),
        )

    probe = (1, 2) if eff_max_b < 3 else None
    pt_owner = page_table_owner if page_table_owner is not None else owner_graph
    eff_kv = kv_policy if kv_policy is not None else cfg.kv_policy
    return compile_symbolic_shape_family(
        mod,
        _make_inputs,
        max_size=eff_max_b,
        min_size=1,
        probe_sizes=probe,
        shared_buffers=shared_buffers,
        world_size=1,
        rank=0,
        comm_id=comm_id,
        wire_mode=wire_mode,
        lib_path=lib_path,
        kv_policy=eff_kv,
        shared_page_table_from=pt_owner,
    )


def _load_mtp_tensors(
    mtp_path: str | Path | None = None,
    mtp_state_dict: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    if mtp_state_dict is not None:
        return {k: v.detach().cpu() for k, v in mtp_state_dict.items()}
    assert mtp_path is not None, "Either mtp_path or mtp_state_dict must be provided"
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(mtp_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors


class Inkling2MTPDrafter:
    """Compiled Metal 4 DSpark `mtp.safetensors` drafter (single pre-encoded CB per draft block)."""

    def __init__(
        self,
        cfg: Inkling2MTPConfig,
        *,
        ctx_step: CompiledFXMetal,
        ctx_chunk_step: CompiledFXMetal | None,
        block_step: CompiledFXMetal,
        markov_head: FoldedMarkovHead | None,
        max_seq: int,
        eff_block_size: int,
        ctx_chunk: int,
        weight_codec: StorageCodec,
        local_ring_cap: int | None = None,
        grow_kv_fn: (
            Callable[
                [int, Inkling2MTPDrafter],
                tuple[
                    CompiledFXMetal,
                    CompiledFXMetal | None,
                    CompiledFXMetal,
                    CompiledFXMetal | None,
                    CompiledFXMetal | None,
                ],
            ]
            | None
        ) = None,
        vocab_parallel: bool = False,
        vocab_parallel_markov: bool = False,
        vocab_start: int = 0,
        vocab_end: int = 0,
        include_unembed: bool = True,
        kv_share_view: torch.Tensor | None = None,
        kv_policy: MixedKVPolicy | None = None,
        batch_draft_family: CompiledShapeFamily | None = None,
        markov_on_metal: bool = False,
        write_markov_logits: bool = False,
        backbone_step: CompiledFXMetal | None = None,
        fanout_head_step: CompiledFXMetal | None = None,
        fanout_batch: int = 0,
        fanout_write_logits: bool = False,
        batched_fanout_step: CompiledFXMetal | None = None,
        tree_lanes: int = 1,
        fold_int8: bool = False,
        return_top8_probs: bool = False,
        codec_selection: AS5CodecSelection | None = None,
        codec_exprs: dict[str, Any] | None = None,
        lm_head_row_step: CompiledFXMetal | None = None,
    ) -> None:
        self.cfg = cfg
        self.codec_selection = codec_selection
        self.codec_exprs = dict(codec_exprs) if codec_exprs else {}
        self.lm_head_row_step = lm_head_row_step
        self.kv_policy = kv_policy if kv_policy is not None else cfg.kv_policy
        self.batch_draft_family = batch_draft_family
        self.ctx_step = ctx_step
        self.ctx_chunk_step = ctx_chunk_step
        self.block_step = block_step
        self.markov_head = markov_head
        self.max_seq = int(max_seq)
        self.eff_block_size = int(eff_block_size)
        self.local_ring_cap = (
            int(local_ring_cap)
            if local_ring_cap is not None
            else max(
                int(cfg.sliding_window_size) + self.eff_block_size,
                self.eff_block_size + 16,
            )
        )
        local_set = set(cfg.local_layer_ids)
        self.n_local_layers = sum(
            1 for i in range(cfg.num_hidden_layers) if i in local_set
        )
        self.n_global_layers = cfg.num_hidden_layers - self.n_local_layers
        self._grow_kv_fn = grow_kv_fn
        self.ctx_chunk = int(ctx_chunk)
        self.weight_codec = weight_codec
        self.vocab_parallel = bool(vocab_parallel)
        self.vocab_parallel_markov = bool(vocab_parallel_markov)
        self.vocab_start = int(vocab_start)
        self.vocab_end = int(vocab_end) if vocab_end > 0 else cfg.vocab_size
        self.include_unembed = bool(include_unembed)
        self.kv_share_view = kv_share_view
        self.markov_on_metal = bool(markov_on_metal)
        self.write_markov_logits = bool(write_markov_logits)
        self.backbone_step = backbone_step
        self.fanout_head_step = fanout_head_step
        self.batched_fanout_step = batched_fanout_step
        self.fanout_batch = int(fanout_batch)
        self.fanout_write_logits = bool(fanout_write_logits)
        self.tree_lanes = max(1, int(tree_lanes))
        self.fold_int8 = bool(fold_int8)
        self.return_top8_probs = bool(return_top8_probs)
        self.tap_visits = cfg.target_layer_ids
        self.kv_share_visit = cfg.kv_share_visit
        self.ctx_len = 0
        self.last_f_rnn = torch.zeros((1, cfg.hidden_size), dtype=torch.uint16).view(torch.bfloat16)
        self._last_stochastic_ctx: dict[str, Any] | None = None

    def ensure_kv_capacity(self, required_seq_len: int) -> None:
        """Dynamically grow global-layer KV storage on demand (no static 2048 cap).

        Local sliding-window layers use a fixed O(sliding_window) ring buffer
        and never require growth.
        """
        req = int(required_seq_len)
        if self.n_global_layers == 0 or req <= self.max_seq:
            return
        if self._grow_kv_fn is None:
            raise RuntimeError(
                f"Requested sequence length {req} exceeds global KV capacity "
                f"{self.max_seq} and dynamic growth is disabled"
            )
        new_max_seq = max(req + self.eff_block_size, self.max_seq * 2)
        new_ctx, new_ctx_chunk, new_blk, new_bb, new_fhead = self._grow_kv_fn(
            new_max_seq, self
        )
        old_ctx = self.ctx_step
        old_ctx_chunk = self.ctx_chunk_step
        old_blk = self.block_step
        old_bb = self.backbone_step
        old_fhead = self.fanout_head_step

        self.ctx_step = new_ctx
        self.ctx_chunk_step = new_ctx_chunk
        self.block_step = new_blk
        self.backbone_step = new_bb
        self.fanout_head_step = new_fhead
        self.max_seq = new_max_seq

        if old_fhead is not None:
            old_fhead.close()
        if old_bb is not None:
            old_bb.close()
        if old_ctx_chunk is not None:
            old_ctx_chunk.close()
        old_blk.close()
        old_ctx.close()

    def reset_cache(self) -> None:
        self.ctx_step.state_view("k_caches").zero_()
        self.ctx_step.state_view("v_caches").zero_()
        if "k_local_caches" in self.ctx_step._state_meta:
            self.ctx_step.state_view("k_local_caches").zero_()
        if "v_local_caches" in self.ctx_step._state_meta:
            self.ctx_step.state_view("v_local_caches").zero_()
        self.ctx_len = 0
        self.last_f_rnn.zero_()

    def truncate_cache(self, new_len: int) -> None:
        self.ctx_len = max(0, min(int(new_len), self.ctx_len))

    def _normalize_taps(self, tap_states: torch.Tensor, layout: str = "auto") -> torch.Tensor:
        n_taps = len(self.cfg.target_layer_ids)
        if tap_states.ndim == 2:
            t_len = tap_states.shape[0] // n_taps
            return tap_states.view(n_taps, t_len, self.cfg.hidden_size)
        if tap_states.ndim == 3:
            if layout == "nth":
                return tap_states
            if layout == "tnh":
                t = tap_states.transpose(0, 1)
                return t.view(torch.uint16).contiguous().view(torch.bfloat16) if t.dtype == torch.bfloat16 else t.contiguous()
            if tap_states.shape[0] == n_taps and tap_states.shape[1] != n_taps:
                return tap_states
            if tap_states.shape[1] == n_taps:
                t = tap_states.transpose(0, 1)
                return t.view(torch.uint16).contiguous().view(torch.bfloat16) if t.dtype == torch.bfloat16 else t.contiguous()
            return tap_states
        raise ValueError(f"Unexpected tap_states shape: {tuple(tap_states.shape)}")

    @torch.no_grad()
    def append_context(
        self, tap_states: torch.Tensor, start_pos: int | None = None, *, layout: str = "auto"
    ) -> float:
        taps_nth = self._normalize_taps(tap_states, layout=layout)
        t_len = int(taps_nth.shape[1])
        if t_len == 0:
            return 0.0
        pos = self.ctx_len if start_pos is None else int(start_pos)
        self.ensure_kv_capacity(pos + t_len + self.eff_block_size)
        idx = 0
        total_ms = 0.0
        f_rnn_dst = (
            self.block_step.state_view("f_rnn")
            if (self.markov_on_metal and "f_rnn" in self.block_step._state_meta)
            else self.last_f_rnn
        )
        while idx < t_len:
            rem = t_len - idx
            if self.ctx_chunk_step is not None and self.ctx_chunk > 1 and rem >= self.ctx_chunk:
                sl = taps_nth[:, idx : idx + self.ctx_chunk, :]
                dst_ts = self.ctx_chunk_step.state_view("tap_states")
                if dst_ts.dtype == torch.bfloat16 and sl.dtype == torch.bfloat16:
                    dst_ts.view(torch.uint16).copy_(sl.view(torch.uint16))
                else:
                    dst_ts.copy_(sl)
                self.ctx_chunk_step.state_view("ctx_pos").fill_(pos)
                ms, _, _ = self.ctx_chunk_step.run(n_steps=1, warm_steps=0)
                f_rnn_dst.copy_(self.ctx_chunk_step.output_views()[0])
                total_ms += ms
                pos += self.ctx_chunk
                idx += self.ctx_chunk
            else:
                sl = taps_nth[:, idx : idx + 1, :]
                dst_ts = self.ctx_step.state_view("tap_states")
                if dst_ts.dtype == torch.bfloat16 and sl.dtype == torch.bfloat16:
                    dst_ts.view(torch.uint16).copy_(sl.view(torch.uint16))
                else:
                    dst_ts.copy_(sl)
                self.ctx_step.state_view("ctx_pos").fill_(pos)
                ms, _, _ = self.ctx_step.run(n_steps=1, warm_steps=0)
                f_rnn_dst.copy_(self.ctx_step.output_views()[0])
                total_ms += ms
                pos += 1
                idx += 1
        if f_rnn_dst is not self.last_f_rnn and self.fanout_head_step is not None:
            self.last_f_rnn.copy_(f_rnn_dst)
        self.ctx_len = pos
        return total_ms

    def submit_block(self, anchor_token_id: int, anchor_pos: int, step_idx: int = 0) -> int:
        self.ensure_kv_capacity(int(anchor_pos) + self.eff_block_size)
        self.block_step.state_view("anchor_tok").fill_(int(anchor_token_id))
        self.block_step.state_view("pos").fill_(int(anchor_pos))
        self.block_step.state_view("kv_end_pos").fill_(int(anchor_pos) + self.eff_block_size - 1)
        return self.block_step.submit_step(step_idx=step_idx)

    def wait_block(self, cb_handle: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.block_step.wait_step(cb_handle)
        outs = self.block_step.output_views()
        if self.include_unembed:
            return outs[0], outs[1]
        return outs[0], None

    def _run_block_metal_markov(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        active_k: int | None = None,
        *,
        temperature: float = 0.0,
        need_top8: bool = True,
        need_third: bool = True,
    ) -> tuple[list[int], torch.Tensor | None, torch.Tensor | None, list[float]]:
        max_k = self.eff_block_size - 1
        self.ensure_kv_capacity(int(anchor_pos) + self.eff_block_size)
        k_run = max(1, min(int(active_k), max_k)) if active_k is not None else max_k
        self.block_step.state_view("anchor_tok").fill_(int(anchor_token_id))
        self.block_step.state_view("pos").fill_(int(anchor_pos))
        self.block_step.state_view("kv_end_pos").fill_(int(anchor_pos) + max_k)
        if "active_k" in self.block_step._state_meta:
            self.block_step.state_view("active_k").fill_(int(k_run))
        if "temp_buf" in self.block_step._state_meta:
            self.block_step.state_view("temp_buf").fill_(float(max(0.0, temperature)))
        self.block_step.run(n_steps=1, warm_steps=0)
        outs = self.block_step.output_views()
        toks_t = outs[0][0, :k_run]
        toks = _readout_int_list(toks_t)
        top8 = outs[1][0, :k_run].clone() if need_top8 else None
        third = outs[2].clone() if need_third else None
        if len(outs) > 3:
            confs_t = _readout_top8_selected_probs(
                toks_t, outs[1][0, :k_run], outs[3], stochastic=temperature > 0.0
            )
            confs = _readout_float_list(confs_t)
        else:
            confs = [0.7] * k_run
        return toks, top8, third, confs

    @torch.no_grad()
    def propose_block_tree(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        active_k: int,
        *,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-CB Metal 4 multi-branch draft returning (toks[B_tree, K], top8[B_tree, K, 8], top_probs[B_tree, K, 8])."""
        assert self.markov_on_metal, "propose_block_tree requires markov_on_metal=True"
        max_k = self.eff_block_size - 1
        self.ensure_kv_capacity(int(anchor_pos) + self.eff_block_size)
        k_run = max(1, min(int(active_k), max_k))
        self.block_step.state_view("anchor_tok").fill_(int(anchor_token_id))
        self.block_step.state_view("pos").fill_(int(anchor_pos))
        self.block_step.state_view("kv_end_pos").fill_(int(anchor_pos) + max_k)
        if "active_k" in self.block_step._state_meta:
            self.block_step.state_view("active_k").fill_(int(k_run))
        if "temp_buf" in self.block_step._state_meta:
            self.block_step.state_view("temp_buf").fill_(float(max(0.0, temperature)))
        self.block_step.run(n_steps=1, warm_steps=0)
        outs = self.block_step.output_views()
        toks = outs[0][:, :k_run]
        top8 = outs[1][:, :k_run]
        if len(outs) > 3 and outs[3].ndim == 3:
            top_probs = outs[3][:, :k_run]
        else:
            top_probs = torch.zeros((toks.shape[0], k_run, 8), dtype=torch.float32)
            if len(outs) > 3:
                top_probs[:, :, 0].copy_(outs[3][:, :k_run])
            else:
                top_probs[:, :, 0].fill_(0.7)
        return toks, top8, top_probs

    def _run_block_once(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        lm_head_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.ensure_kv_capacity(int(anchor_pos) + self.eff_block_size)
        self.block_step.state_view("anchor_tok").fill_(int(anchor_token_id))
        self.block_step.state_view("pos").fill_(int(anchor_pos))
        self.block_step.state_view("kv_end_pos").fill_(int(anchor_pos) + self.eff_block_size - 1)
        if self.markov_on_metal:
            self.block_step.state_view("f_rnn").copy_(self.last_f_rnn)
            if "active_k" in self.block_step._state_meta:
                self.block_step.state_view("active_k").fill_(int(self.eff_block_size - 1))
        self.block_step.run(n_steps=1, warm_steps=0)
        outs = self.block_step.output_views()
        if self.markov_on_metal:
            if self.write_markov_logits:
                # outs = (out_toks, out_top8, out_lg)
                out_lg = outs[2][0, :, : self.cfg.vocab_size].clone()
                return torch.empty((self.eff_block_size - 1, self.cfg.hidden_size), dtype=torch.bfloat16), out_lg
            h_slots = outs[2].clone()
            if lm_head_weight is not None:
                lm_w = lm_head_weight[: self.cfg.vocab_size].to(dtype=h_slots.dtype, device=h_slots.device)
            else:
                lm_w = self.block_step.state_view("unembed_weight")[: self.cfg.vocab_size]
            base_logits = F.linear(h_slots, lm_w)
            return h_slots, base_logits
        h_slots = outs[0].clone()
        if self.include_unembed:
            base_logits = outs[1][:, : self.cfg.vocab_size].clone() if not self.vocab_parallel else outs[1].clone()
        else:
            assert lm_head_weight is not None, "lm_head_weight required when include_unembed=False"
            lm_w = lm_head_weight[: self.cfg.vocab_size].to(dtype=h_slots.dtype, device=h_slots.device)
            base_logits = F.linear(h_slots, lm_w)
        return h_slots, base_logits

    def _ensure_markov_folded(self, lm_head_weight: torch.Tensor | None = None) -> None:
        if self.markov_head is None or self.markov_head.fold_weight is not None:
            return
        if lm_head_weight is not None:
            lm_w = lm_head_weight[: self.cfg.vocab_size]
        elif self.include_unembed and "unembed_weight" in self.block_step._state_meta:
            uw = self.block_step.state_view("unembed_weight")
            lm_w = uw[: self.cfg.vocab_size] if not self.vocab_parallel else uw
        else:
            raise ValueError("Cannot fold Markov head without unembed_weight")
        self.markov_head.fold(lm_w.cpu(), valid_vocab_size=self.cfg.vocab_size)

    @torch.no_grad()
    def propose_block_with_top8(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        *,
        active_k: int | None = None,
    ) -> tuple[list[int], torch.Tensor]:
        """Single-CB Metal 4 greedy DSpark+Markov draft returning (tokens[K], top8[K, 8]) with zero vocab readback."""
        assert self.markov_on_metal, "propose_block_with_top8 requires markov_on_metal=True"
        toks, top8, _, _ = self._run_block_metal_markov(anchor_token_id, anchor_pos, active_k=active_k)
        return toks, top8

    @torch.no_grad()
    def propose_block_adaptive(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        active_k: int,
        *,
        temperature: float = 0.0,
    ) -> tuple[list[int], list[float]]:
        """Single-CB Metal 4 Adaptive-K draft: runs only `active_k` Markov steps (greedy or Philox stochastic) with zero clones."""
        assert self.markov_on_metal, "propose_block_adaptive requires markov_on_metal=True"
        toks, _, _, confs = self._run_block_metal_markov(
            anchor_token_id,
            anchor_pos,
            active_k=active_k,
            temperature=temperature,
            need_top8=False,
            need_third=False,
        )
        return toks, confs

    @torch.no_grad()
    def propose_block_stochastic_lazy_q(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        *,
        active_k: int | None = None,
        temperature: float = 1.0,
        seed: int | None = None,
        lm_head_weight: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], list[float], torch.Tensor | None]:
        """Single-CB Metal 4 Philox stochastic Markov proposal with lazy single-row `q_r`.

        Avoids materializing `[K, V]` draft probability distributions upfront.
        On full acceptance, zero full-vocab rows are computed; on rejection at
        position ``r``, call ``compute_single_q_row(r)`` to materialize only
        the single row ``q_r`` required for exact lossless Leviathan residual
        resampling ``clamp(p_r - q_r, 0)``.

        Args:
            anchor_token_id: Anchor token ID starting the draft block.
            anchor_pos: Sequence position of the anchor token.
            active_k: Number of draft tokens to propose; defaults to
                ``eff_block_size - 1``.
            temperature: Sampling temperature (> 0.0 for stochastic sampling).
            seed: Optional RNG seed (used by eager fallback or Metal seed buffer).
            lm_head_weight: Optional LM head weight when not embedded in
                ``block_step``.
            generator: Optional PyTorch generator for fallback sampling.

        Returns:
            Tuple ``(draft_toks, q_tok_probs, top8)`` where ``q_tok_probs``
            holds the per-position scalar probability ``q_j(x_j)`` for each
            proposed token.
        """
        max_k = self.eff_block_size - 1
        k_run = max(1, min(int(active_k), max_k)) if active_k is not None else max_k
        temp = float(temperature)
        can_metal_stoch = (
            self.markov_on_metal
            and self.block_step is not None
            and (temp <= 0.0 or "temp_buf" in self.block_step._state_meta)
        )
        if can_metal_stoch:
            if seed is not None and "seed_buf" in self.block_step._state_meta:
                self.block_step.state_view("seed_buf").fill_(int(seed) & 0x7FFFFFFF)
            toks, top8, third, q_probs = self._run_block_metal_markov(
                anchor_token_id,
                anchor_pos,
                active_k=k_run,
                temperature=temp,
                need_top8=True,
                need_third=True,
            )
            f_rnn_snap = (
                self.block_step.state_view("f_rnn").clone()
                if "f_rnn" in self.block_step._state_meta
                else self.last_f_rnn.clone()
            )
            self._last_stochastic_ctx = {
                "anchor_token_id": int(anchor_token_id),
                "h_slots": None if self.write_markov_logits else third,
                "markov_logits": third if self.write_markov_logits else None,
                "base_logits": None,
                "draft_toks": list(toks),
                "top8": top8,
                "q_tok_probs": list(q_probs),
                "temperature": temp,
                "f_rnn": f_rnn_snap,
                "lm_head_weight": lm_head_weight,
            }
            return toks, q_probs, top8

        h_slots, base_logits = self._run_block_once(
            anchor_token_id, anchor_pos, lm_head_weight=lm_head_weight
        )
        cap = float(self.cfg.final_logit_softcapping)
        gen = generator
        if gen is None and seed is not None:
            gen = torch.Generator(device=base_logits.device)
            gen.manual_seed(int(seed) & 0x7FFFFFFF)
        draft_toks: list[int] = []
        q_tok_probs: list[float] = []
        top8_rows: list[torch.Tensor] = []
        already_markov = bool(self.markov_on_metal and self.write_markov_logits)
        mh = self.markov_head if not already_markov else None
        if mh is not None:
            self._ensure_markov_folded(lm_head_weight=lm_head_weight)
            f_rnn = self.last_f_rnn.to(device=h_slots.device, dtype=h_slots.dtype)
            state = torch.zeros((1, mh.markov_rank), device=h_slots.device, dtype=h_slots.dtype)
            prev = torch.tensor([int(anchor_token_id)], device=h_slots.device, dtype=torch.long)
            for j in range(k_run):
                state, bias = mh.step_folded_bias(state, prev, h_slots[j : j + 1], f_rnn)
                raw_lg = base_logits[j].float() + bias[0, : base_logits.shape[-1]].float()
                lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
                top8_rows.append(torch.topk(lg, k=min(8, lg.shape[0])).indices.to(torch.int32))
                if temp <= 0.0:
                    pr = torch.softmax(lg, dim=-1)
                    tok_j = int(lg.argmax(dim=-1).item())
                else:
                    pr = torch.softmax(lg / temp, dim=-1)
                    tok_j = int(torch.multinomial(pr, 1, generator=gen).item())
                draft_toks.append(tok_j)
                q_tok_probs.append(float(pr[tok_j].item()))
                prev = torch.tensor([tok_j], device=h_slots.device, dtype=torch.long)
        else:
            for j in range(k_run):
                raw_lg = base_logits[j].float()
                lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
                top8_rows.append(torch.topk(lg, k=min(8, lg.shape[0])).indices.to(torch.int32))
                if temp <= 0.0:
                    pr = torch.softmax(lg, dim=-1)
                    tok_j = int(lg.argmax(dim=-1).item())
                else:
                    pr = torch.softmax(lg / temp, dim=-1)
                    tok_j = int(torch.multinomial(pr, 1, generator=gen).item())
                draft_toks.append(tok_j)
                q_tok_probs.append(float(pr[tok_j].item()))
        top8 = torch.stack(top8_rows, dim=0) if top8_rows else None
        self._last_stochastic_ctx = {
            "anchor_token_id": int(anchor_token_id),
            "h_slots": h_slots,
            "markov_logits": None,
            "base_logits": base_logits,
            "draft_toks": list(draft_toks),
            "top8": top8,
            "q_tok_probs": list(q_tok_probs),
            "temperature": temp,
            "f_rnn": self.last_f_rnn.clone(),
            "lm_head_weight": lm_head_weight,
        }
        return draft_toks, q_tok_probs, top8

    @torch.no_grad()
    def compute_markov_q_row(
        self,
        h_slots: torch.Tensor | None,
        base_logits: torch.Tensor | None,
        prefix_tokens: Sequence[int],
        pos_idx: int,
        temperature: float,
        *,
        anchor_token_id: int | None = None,
        f_rnn: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Compute the full-vocab draft distribution `q_r` for ONE single position `pos_idx`.

        Steps ``0 .. pos_idx - 1`` advance only the rank-r RNN hidden state with
        zero `[V, r]` vocabulary matmuls; only step ``pos_idx`` projects to vocab.

        Args:
            h_slots: Block hidden slots `[K, H]` (optional if `base_logits` is
                provided and `markov_head` is None).
            base_logits: Optional precomputed base logits `[K, V]`; if omitted,
                only the single row `h_slots[pos_idx]` is projected through the
                unembed weight.
            prefix_tokens: Either ``[anchor, draft_0, ..., draft_{pos_idx-1}]``
                when ``anchor_token_id`` is None, or ``[draft_0, ...]`` when
                ``anchor_token_id`` is explicitly supplied.
            pos_idx: Zero-based draft slot index ``r`` to materialize.
            temperature: Sampling temperature (> 0.0).
            anchor_token_id: Optional explicit anchor token ID.
            f_rnn: Optional context vector `[1, H]`; defaults to `self.last_f_rnn`.
            lm_head_weight: Optional unembed weight `[V, H]`.
            device: Optional target device for returned distribution.

        Returns:
            Float32 probability tensor `q_r` of shape `[vocab_size]`.
        """
        r_idx = int(pos_idx)
        temp = max(float(temperature), 1e-6)
        v_sz = int(self.cfg.vocab_size)
        cap = float(self.cfg.final_logit_softcapping)

        if anchor_token_id is not None:
            step_inputs = [int(anchor_token_id)] + [int(t) for t in prefix_tokens[:r_idx]]
        else:
            step_inputs = [int(t) for t in prefix_tokens[: r_idx + 1]]
        if len(step_inputs) < r_idx + 1:
            raise ValueError(
                f"compute_markov_q_row requires at least {r_idx + 1} prefix tokens, got {len(step_inputs)}"
            )

        target_dev = torch.device(device) if device is not None else (
            base_logits.device if base_logits is not None else (
                h_slots.device if h_slots is not None else torch.device("cpu")
            )
        )

        if base_logits is not None:
            base_r = base_logits[r_idx, :v_sz].to(device=target_dev, dtype=torch.float32)
        else:
            if h_slots is None:
                raise ValueError("compute_markov_q_row requires either base_logits or h_slots")
            if lm_head_weight is not None:
                lm_w = lm_head_weight[:v_sz]
                h_row = h_slots[r_idx : r_idx + 1].to(device=lm_w.device, dtype=lm_w.dtype)
                base_r = F.linear(h_row, lm_w)[0].to(device=target_dev, dtype=torch.float32)
            elif self.lm_head_row_step is not None:
                cg_row = self.lm_head_row_step
                cg_row.state_view("x").copy_(h_slots[r_idx : r_idx + 1].to(device="cpu", dtype=torch.bfloat16))
                cg_row.run(n_steps=1, warm_steps=0)
                base_r = cg_row.output_views()[0][0, :v_sz].to(device=target_dev, dtype=torch.float32)
            elif (
                self.block_step is not None
                and self.include_unembed
                and "unembed_weight" in self.block_step._state_meta
            ):
                lm_w = self.block_step.state_view("unembed_weight")[:v_sz]
                h_row = h_slots[r_idx : r_idx + 1].to(device=lm_w.device, dtype=lm_w.dtype)
                base_r = F.linear(h_row, lm_w)[0].to(device=target_dev, dtype=torch.float32)
            else:
                raise ValueError("Cannot compute base_logits row without lm_head_weight")

        mh = self.markov_head
        if mh is not None and h_slots is not None:
            self._ensure_markov_folded(lm_head_weight=lm_head_weight)
            assert mh.fold_weight is not None and mh.fold_bias is not None
            mh_dev = mh.rnn_proj.weight.device
            h_dev = h_slots.to(device=mh_dev, dtype=mh.rnn_proj.weight.dtype)
            f_src = f_rnn if f_rnn is not None else self.last_f_rnn
            f_dev = f_src.to(device=mh_dev, dtype=mh.rnn_proj.weight.dtype)
            if f_dev.ndim == 1:
                f_dev = f_dev.unsqueeze(0)
            rk = mh.markov_rank
            state = torch.zeros((1, rk), device=mh_dev, dtype=h_dev.dtype)
            rnn_w_f = mh.rnn_proj.weight.float()
            rnn_b_f = mh.rnn_proj.bias.float()
            out_lat: torch.Tensor | None = None
            for step in range(r_idx + 1):
                prev_t = torch.tensor([step_inputs[step]], device=mh_dev, dtype=torch.long)
                inp = torch.cat([state, mh.markov_w1(prev_t), h_dev[step : step + 1], f_dev], dim=-1)
                raw = F.linear(inp.float(), rnn_w_f, rnn_b_f)
                gate = torch.sigmoid(raw[:, :rk])
                cand = torch.tanh(raw[:, rk : 2 * rk])
                state = (gate * state.float() + (1.0 - gate) * cand).to(state.dtype)
                if step == r_idx:
                    out_lat = torch.tanh(raw[:, 2 * rk :]).to(mh.fold_weight.dtype)
            assert out_lat is not None
            fw = mh.fold_weight[:v_sz]
            fb = mh.fold_bias[:v_sz]
            bias_r = F.linear(out_lat.to(device=fw.device), fw, fb)[0].to(
                device=target_dev, dtype=torch.float32
            )
            raw_lg = base_r + bias_r
        else:
            raw_lg = base_r

        lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
        return torch.softmax(lg / temp, dim=-1)

    @torch.no_grad()
    def compute_single_q_row(
        self,
        pos_idx: int,
        *,
        h_slots: torch.Tensor | None = None,
        base_logits: torch.Tensor | None = None,
        anchor_token_id: int | None = None,
        draft_tokens: Sequence[int] | None = None,
        temperature: float | None = None,
        lm_head_weight: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Materialize ONLY the single rejected position's draft distribution `q_r`.

        Uses cached lightweight state from ``propose_block_stochastic_lazy_q``
        when arguments are omitted.

        Args:
            pos_idx: Zero-based rejected draft position ``r``.
            h_slots: Optional override block hidden slots `[K, H]`.
            base_logits: Optional override base logits `[K, V]`.
            anchor_token_id: Optional override anchor token ID.
            draft_tokens: Optional override proposed draft token sequence.
            temperature: Optional override sampling temperature.
            lm_head_weight: Optional override LM head weight.
            device: Optional target device for returned `[vocab_size]` tensor.

        Returns:
            Float32 probability vector `q_r` of shape `[vocab_size]`.
        """
        ctx = self._last_stochastic_ctx or {}
        eff_temp = float(temperature if temperature is not None else ctx.get("temperature", 1.0))
        v_sz = int(self.cfg.vocab_size)
        if base_logits is None and h_slots is None and ctx.get("markov_logits") is not None:
            mlg = ctx["markov_logits"][0, int(pos_idx), :v_sz].float()
            if device is not None:
                mlg = mlg.to(device)
            return torch.softmax(mlg / max(eff_temp, 1e-6), dim=-1)
        eff_h = h_slots if h_slots is not None else ctx.get("h_slots")
        eff_base = base_logits if base_logits is not None else ctx.get("base_logits")
        eff_anc = (
            int(anchor_token_id)
            if anchor_token_id is not None
            else int(ctx.get("anchor_token_id", 0))
        )
        eff_drafts = draft_tokens if draft_tokens is not None else ctx.get("draft_toks", ())
        eff_f_rnn = ctx.get("f_rnn", self.last_f_rnn)
        eff_lm = lm_head_weight if lm_head_weight is not None else ctx.get("lm_head_weight")
        return self.compute_markov_q_row(
            eff_h,
            eff_base,
            eff_drafts,
            int(pos_idx),
            eff_temp,
            anchor_token_id=eff_anc,
            f_rnn=eff_f_rnn,
            lm_head_weight=eff_lm,
            device=device,
        )

    @torch.no_grad()
    def propose_batched_blocks(
        self,
        h_batch: torch.Tensor,
        anchor_toks: Sequence[int] | torch.Tensor,
        *,
        active_k: int | None = None,
        temperatures: float | Sequence[float] | None = None,
        return_logits_on_reject: bool = False,
        f_rnn_batch: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
        generators: Sequence[torch.Generator | None] | None = None,
        allow_eager_reference: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Draft speculative blocks for `B >= 1` active requests in one batched step.

        Dispatches strictly through ``self.batch_draft_family.for_size(B)`` on
        compiled Metal 4. Refuses silent eager PyTorch fallback unless
        ``allow_eager_reference=True`` (unit tests only).
        """
        if isinstance(anchor_toks, torch.Tensor):
            anc_t = anchor_toks.reshape(-1).to(dtype=torch.long)
        else:
            anc_t = torch.tensor([int(x) for x in anchor_toks], dtype=torch.long)
        b_size = int(anc_t.shape[0])
        if b_size == 0:
            return (
                torch.empty((0, 0), dtype=torch.int32),
                torch.empty((0, 0), dtype=torch.float32),
                None,
            )

        if h_batch.ndim == 3:
            h_3d = h_batch
            n_spec = int(h_3d.shape[1])
        elif h_batch.ndim == 2:
            if h_batch.shape[0] % b_size != 0:
                raise ValueError(
                    f"h_batch rows ({h_batch.shape[0]}) not divisible by batch size ({b_size})"
                )
            n_spec = h_batch.shape[0] // b_size
            h_3d = h_batch.view(b_size, n_spec, h_batch.shape[-1])
        else:
            raise ValueError(f"Expected 2D or 3D h_batch, got shape {tuple(h_batch.shape)}")

        k_run = n_spec if active_k is None else max(1, min(int(active_k), n_spec))
        temps = _normalize_batch_temperatures(temperatures, b_size)

        if f_rnn_batch is None:
            f_b = self.last_f_rnn.expand(b_size, -1).contiguous()
        elif f_rnn_batch.ndim == 1:
            f_b = f_rnn_batch.unsqueeze(0).expand(b_size, -1).contiguous()
        else:
            f_b = f_rnn_batch.contiguous()

        uniform_temp = all(abs(t - temps[0]) < 1e-7 for t in temps)
        if (
            self.batch_draft_family is not None
            and uniform_temp
            and not return_logits_on_reject
            and self.batch_draft_family.min_size <= b_size <= self.batch_draft_family.max_size
            and n_spec == (self.eff_block_size - 1)
        ):
            toks_out, confs_out = _run_compiled_batch_head_family(
                self.batch_draft_family,
                h_3d,
                f_b,
                anc_t,
                b_size=b_size,
                n_spec=n_spec,
                hidden_size=self.cfg.hidden_size,
                k_run=k_run,
                temp=temps[0],
            )
            return toks_out, confs_out, None

        if not allow_eager_reference:
            reasons: list[str] = []
            if self.batch_draft_family is None:
                reasons.append("batch_draft_family is not compiled")
            else:
                if not uniform_temp:
                    reasons.append("non-uniform per-request temperatures")
                if return_logits_on_reject:
                    reasons.append("return_logits_on_reject=True")
                if not (self.batch_draft_family.min_size <= b_size <= self.batch_draft_family.max_size):
                    reasons.append(
                        f"batch_size={b_size} outside compiled family "
                        f"[{self.batch_draft_family.min_size}, {self.batch_draft_family.max_size}]"
                    )
                if n_spec != (self.eff_block_size - 1):
                    reasons.append(f"n_spec={n_spec} != compiled {self.eff_block_size - 1}")
            raise EagerPyTorchForbiddenError(
                "Inkling2MTPDrafter.propose_batched_blocks refused silent eager PyTorch fallback "
                f"({'; '.join(reasons)}). Pass allow_eager_reference=True for unit tests only."
            )

        # Explicit unit-test eager reference path
        v_sz = int(self.cfg.vocab_size)
        if lm_head_weight is not None:
            lm_w = lm_head_weight[:v_sz]
        elif (
            self.block_step is not None
            and self.include_unembed
            and "unembed_weight" in self.block_step._state_meta
        ):
            lm_w = self.block_step.state_view("unembed_weight")[:v_sz]
        else:
            raise ValueError("propose_batched_blocks requires lm_head_weight when unembed_weight is unavailable")
        if self.markov_head is not None:
            self._ensure_markov_folded(lm_head_weight=lm_w)
        toks_out, confs_out, base_logits = _run_eager_batched_head_reference(
            h_3d,
            anc_t,
            f_b,
            lm_w,
            self.markov_head,
            v_sz=v_sz,
            k_run=k_run,
            cap=float(self.cfg.final_logit_softcapping),
            temps=temps,
            generators=generators,
        )
        return toks_out, confs_out, (base_logits if return_logits_on_reject else None)

    @staticmethod
    @torch.no_grad()
    def reduce_vocab_parallel_markov_shards(
        shard_top_ids: Sequence[torch.Tensor],
        shard_top_scores: Sequence[torch.Tensor],
        shard_vocab_starts: Sequence[int],
        *,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce local vocab-parallel Metal 4 Markov top-k shards into global tokens & probs.

        Args:
            shard_top_ids: Per-rank local top-k token ID tensors `[K, top_k]`.
            shard_top_scores: Per-rank local top-k score/logit tensors `[K, top_k]`.
            shard_vocab_starts: Per-rank global vocabulary start offset.
            temperature: Sampling temperature (``<= 0.0`` for greedy).
            generator: Optional PyTorch generator for stochastic selection.

        Returns:
            Tuple ``(global_toks[K], global_probs[K])``.
        """
        if not shard_top_ids or len(shard_top_ids) != len(shard_top_scores) or len(shard_top_ids) != len(shard_vocab_starts):
            raise ValueError("shard_top_ids, shard_top_scores, and shard_vocab_starts must have equal non-empty length")
        shifted_ids = [
            ids.to(dtype=torch.int64) + int(v_start)
            for ids, v_start in zip(shard_top_ids, shard_vocab_starts)
        ]
        all_ids = torch.cat(shifted_ids, dim=-1)  # [K, W * top_k]
        all_scores = torch.cat([s.float() for s in shard_top_scores], dim=-1)
        k_len = int(all_ids.shape[0])
        temp = float(temperature)
        out_toks = torch.empty((k_len,), dtype=torch.int32)
        out_probs = torch.empty((k_len,), dtype=torch.float32)
        for s in range(k_len):
            sc = all_scores[s]
            ids_s = all_ids[s]
            if temp <= 0.0:
                best_idx = int(sc.argmax(dim=-1).item())
                pr = torch.softmax(sc - sc.max(), dim=-1)
                out_toks[s] = int(ids_s[best_idx].item())
                out_probs[s] = float(pr[best_idx].item())
            else:
                pr = torch.softmax((sc - sc.max()) / temp, dim=-1)
                pick = int(torch.multinomial(pr, 1, generator=generator).item())
                out_toks[s] = int(ids_s[pick].item())
                out_probs[s] = float(pr[pick].item())
        return out_toks, out_probs

    @torch.no_grad()
    def propose_fanout_batch(
        self,
        anchors: list[int],
        positions: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Batched Metal 4 Saguaro fan-out: per-anchor backbone + ONE shared NAX unembed & Markov chain!"""
        n_req = len(anchors)
        n_spec = self.eff_block_size - 1
        assert n_req == len(positions)
        if positions:
            self.ensure_kv_capacity(max(int(p) for p in positions) + self.eff_block_size)
        if self.backbone_step is None or self.fanout_head_step is None or self.fanout_batch <= 0:
            # Fallback to fast single-CB Metal Markov per anchor
            toks_all = torch.zeros((n_req, n_spec), dtype=torch.int32)
            top8_all = torch.zeros((n_req, n_spec, 8), dtype=torch.int32)
            lg_list: list[torch.Tensor] = []
            for i in range(n_req):
                ti, tp8, third, _ = self._run_block_metal_markov(anchors[i], positions[i])
                toks_all[i].copy_(torch.tensor(ti, dtype=torch.int32))
                top8_all[i].copy_(tp8)
                if self.write_markov_logits:
                    lg_list.append(third[0, :, : self.cfg.vocab_size].clone())
            return toks_all, top8_all, (torch.stack(lg_list, dim=0) if lg_list else None)

        bf = self.fanout_batch
        toks_out = torch.zeros((n_req, n_spec), dtype=torch.int32)
        top8_out = torch.zeros((n_req, n_spec, 8), dtype=torch.int32)
        lg_chunks: list[torch.Tensor] = []

        if self.batched_fanout_step is not None:
            bfan = self.batched_fanout_step
            a_buf = bfan.state_view("anchor_toks")
            p_buf = bfan.state_view("positions")
            e_buf = bfan.state_view("kv_end_positions")
            bfan.state_view("f_rnn").copy_(self.last_f_rnn)
            for start in range(0, n_req, bf):
                cnt = min(bf, n_req - start)
                for j in range(cnt):
                    anc = int(anchors[start + j])
                    apos = int(positions[start + j])
                    a_buf[j] = anc
                    p_buf[j] = apos
                    e_buf[j] = apos + self.eff_block_size - 1
                for j in range(cnt, bf):
                    a_buf[j] = a_buf[cnt - 1]
                    p_buf[j] = p_buf[cnt - 1]
                    e_buf[j] = e_buf[cnt - 1]
                bfan.run(n_steps=1, warm_steps=0)
                fouts = bfan.output_views()
                toks_out[start : start + cnt].copy_(fouts[0][:cnt])
                top8_out[start : start + cnt].copy_(fouts[1][:cnt])
                if self.fanout_write_logits and len(fouts) > 2:
                    lg_chunks.append(fouts[2][:cnt, :, : self.cfg.vocab_size].clone())
            return toks_out, top8_out, (torch.cat(lg_chunks, dim=0) if lg_chunks else None)

        bb = self.backbone_step
        fh = self.fanout_head_step
        h_buf = fh.state_view("h_slots").view(bf, n_spec, self.cfg.hidden_size)
        a_buf = fh.state_view("anchor_toks")
        fh.state_view("f_rnn").copy_(self.last_f_rnn)

        for start in range(0, n_req, bf):
            cnt = min(bf, n_req - start)
            for j in range(cnt):
                anc = int(anchors[start + j])
                apos = int(positions[start + j])
                bb.state_view("anchor_tok").fill_(anc)
                bb.state_view("pos").fill_(apos)
                bb.state_view("kv_end_pos").fill_(apos + self.eff_block_size - 1)
                bb.run(n_steps=1, warm_steps=0)
                h_buf[j].copy_(bb.output_views()[0])
                a_buf[j] = anc
            for j in range(cnt, bf):
                a_buf[j] = int(anchors[start + cnt - 1])
            fh.run(n_steps=1, warm_steps=0)
            fouts = fh.output_views()
            toks_out[start : start + cnt].copy_(fouts[0][:cnt])
            top8_out[start : start + cnt].copy_(fouts[1][:cnt])
            if self.fanout_write_logits and len(fouts) > 2:
                lg_chunks.append(fouts[2][:cnt, :, : self.cfg.vocab_size].clone())

        return toks_out, top8_out, (torch.cat(lg_chunks, dim=0) if lg_chunks else None)

    @torch.no_grad()
    def propose_block(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        last_tap_state: torch.Tensor | None = None,
        embed_weight: torch.Tensor | None = None,
        embed_norm_weight: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
        *,
        num_tokens: int | None = None,
        temperature: float = 0.0,
        return_raw_logits: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], torch.Tensor] | tuple[list[int], torch.Tensor, torch.Tensor]:
        del last_tap_state, embed_weight, embed_norm_weight
        k_req = (self.eff_block_size - 1) if num_tokens is None else max(1, int(num_tokens))
        per_pass = self.eff_block_size - 1
        cap = self.cfg.final_logit_softcapping

        # Ultra-fast single-CB Metal 4 path (greedy AND Philox stochastic): zero CPU Markov matmul, zero vocab readback!
        if self.markov_on_metal and not return_raw_logits and (temperature <= 0.0 or "temp_buf" in self.block_step._state_meta):
            draft_ids: list[int] = []
            draft_ps: list[float] = []
            cur_anchor = int(anchor_token_id)
            cur_pos = int(anchor_pos)
            while len(draft_ids) < k_req:
                need = min(per_pass, k_req - len(draft_ids))
                toks, _, _, confs = self._run_block_metal_markov(
                    cur_anchor,
                    cur_pos,
                    active_k=need,
                    temperature=temperature,
                    need_top8=False,
                    need_third=False,
                )
                draft_ids.extend(toks[:need])
                draft_ps.extend(confs[:need] if temperature > 0.0 else [1.0] * need)
                cur_anchor = draft_ids[-1]
                cur_pos += need
            return draft_ids, torch.tensor(draft_ps, dtype=torch.float32)

        draft_ids = []
        draft_probs_list: list[float] = []
        raw_rows: list[torch.Tensor] = []

        cur_anchor = int(anchor_token_id)
        cur_pos = int(anchor_pos)
        while len(draft_ids) < k_req:
            need = min(per_pass, k_req - len(draft_ids))
            h_slots, base_logits = self._run_block_once(cur_anchor, cur_pos, lm_head_weight=lm_head_weight)
            if self.markov_head is not None and not (self.markov_on_metal and self.write_markov_logits):
                self._ensure_markov_folded(lm_head_weight=lm_head_weight)
                f_rnn = self.last_f_rnn
                state = torch.zeros((1, self.markov_head.markov_rank), dtype=h_slots.dtype)
                prev = torch.tensor([cur_anchor], dtype=torch.long)
                for k in range(need):
                    state, bias = self.markov_head.step_folded_bias(state, prev, h_slots[k : k + 1], f_rnn)
                    raw_lg = base_logits[k].float() + bias[0].float()
                    if return_raw_logits:
                        raw_rows.append(raw_lg)
                    if temperature <= 0.0:
                        tok_k = int(raw_lg.argmax(dim=-1).item())
                        draft_ids.append(tok_k)
                        draft_probs_list.append(1.0)
                    else:
                        lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
                        pr = torch.softmax(lg / temperature, dim=-1)
                        tok_k = int(torch.multinomial(pr, 1, generator=generator).item())
                        draft_ids.append(tok_k)
                        draft_probs_list.append(float(pr[tok_k].item()))
                    prev = torch.tensor([tok_k], dtype=torch.long)
            else:
                for k in range(need):
                    raw_lg = base_logits[k].float()
                    if return_raw_logits:
                        raw_rows.append(raw_lg)
                    if temperature <= 0.0:
                        tok_k = int(raw_lg.argmax(dim=-1).item())
                        draft_ids.append(tok_k)
                        draft_probs_list.append(1.0)
                    else:
                        lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
                        pr = torch.softmax(lg / temperature, dim=-1)
                        tok_k = int(torch.multinomial(pr, 1, generator=generator).item())
                        draft_ids.append(tok_k)
                        draft_probs_list.append(float(pr[tok_k].item()))
            cur_anchor = draft_ids[-1]
            cur_pos += need

        draft_probs = torch.tensor(draft_probs_list, dtype=torch.float32)
        if return_raw_logits:
            return draft_ids, draft_probs, torch.stack(raw_rows, dim=0)
        return draft_ids, draft_probs

    def close(self) -> None:
        if self.batch_draft_family is not None:
            self.batch_draft_family.close()
        if self.batched_fanout_step is not None:
            self.batched_fanout_step.close()
        if self.fanout_head_step is not None:
            self.fanout_head_step.close()
        if self.backbone_step is not None:
            self.backbone_step.close()
        if self.ctx_chunk_step is not None:
            self.ctx_chunk_step.close()
        self.block_step.close()
        self.ctx_step.close()


def calibrate_mtp_drafter(
    model_dir: str | Path,
    *,
    embed_weight: torch.Tensor,
    embed_norm_weight: torch.Tensor,
    tap_states: torch.Tensor,
    anchor_tokens: Sequence[int],
    anchor_positions: Sequence[int] | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Collect exact FP32 per-projection activation RMS and block-64 Hessians for all MTP layers.

    Runs the exact reference ``Inkling2NativeDSparkDraft`` over real context taps and anchor
    tokens (zero unembed/Markov overhead, ~0.5s on CPU) and returns ``dict[str, CalibrationStats]``
    keyed by ``layers.{i}.{kv_proj_ctx, qkv_proj, o_proj, gate_proj, up_proj, down_proj}``.
    """
    from .codec_optimizer import accumulate_block64_hessian, finalize_calibration_stats

    draft = Inkling2NativeDSparkDraft.from_model_dir(model_dir, device=device)
    draft.eval()

    n_taps = len(draft.target_layer_ids)
    taps = tap_states.detach().to(device=device, dtype=torch.bfloat16)
    if taps.ndim == 3 and taps.shape[0] == n_taps and taps.shape[1] != n_taps:
        taps_tnh = taps.transpose(0, 1).contiguous()
    else:
        taps_tnh = taps.contiguous()
    t_len = int(taps_tnh.shape[0])

    accum: dict[str, list[Any]] = {}

    def _hook(key: str):
        def fn(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0]
            if key not in accum:
                hb, s2, mx, cnt = accumulate_block64_hessian(x)
                accum[key] = [hb, s2, mx, cnt]
            else:
                hb, s2, mx, cnt = accumulate_block64_hessian(x, accum[key][0], accum[key][1], accum[key][2])
                accum[key] = [hb, s2, mx, accum[key][3] + cnt]
        return fn

    handles = []
    for i, layer in enumerate(draft.layers):
        pfx = f"layers.{i}."
        handles.append(layer.k_proj_ctx.register_forward_pre_hook(_hook(pfx + "kv_proj_ctx")))
        handles.append(layer.q_proj.register_forward_pre_hook(_hook(pfx + "qkv_proj")))
        handles.append(layer.o_proj.register_forward_pre_hook(_hook(pfx + "o_proj")))
        handles.append(layer.mlp.gate_proj.register_forward_pre_hook(_hook(pfx + "gate_proj")))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(_hook(pfx + "down_proj")))

    try:
        with torch.no_grad():
            draft.reset_cache()
            pos_ctx = torch.arange(t_len, device=device, dtype=torch.long)
            draft.append_context(taps_tnh, pos_ctx)
            emb_w = embed_weight.detach().to(device=device, dtype=torch.bfloat16)
            emb_nw = embed_norm_weight.detach().to(device=device, dtype=torch.bfloat16)
            for idx, tok in enumerate(anchor_tokens):
                apos = int(anchor_positions[idx]) if anchor_positions is not None else (t_len + idx)
                x = draft.mask_embed.unsqueeze(0).expand(draft.block_size, -1).clone()
                emb_row = F.embedding(torch.tensor([int(tok)], device=device, dtype=torch.long), emb_w)
                x[0] = _rms_norm(emb_row, emb_nw, draft.eps)[0]
                pos = torch.arange(apos, apos + draft.block_size, device=device, dtype=torch.long)
                for i, layer in enumerate(draft.layers):
                    x = layer(x, pos, draft.ctx_k_cache[i], draft.ctx_v_cache[i], draft.rope_theta)
    finally:
        for h in handles:
            h.remove()

    out: dict[str, Any] = {}
    for k, (hb, s2, mx, cnt) in accum.items():
        st = finalize_calibration_stats(hb, s2, mx, cnt)
        out[k] = st
        if k.endswith(".gate_proj"):
            out[k[: -len("gate_proj")] + "up_proj"] = st
    return out


def compile_inkling2_mtp_drafter(
    model_dir: str | Path | None = None,
    *,
    cfg: Inkling2MTPConfig | None = None,
    mtp_state_dict: dict[str, torch.Tensor] | None = None,
    target_bundle: dict[str, Any] | None = None,
    embed_weight: torch.Tensor | None = None,
    embed_norm_weight: torch.Tensor | None = None,
    unembed_weight: torch.Tensor | None = None,
    max_seq_len: int | None = None,
    block_size: int | None = None,
    num_draft_tokens: int | None = None,
    ctx_chunk: int = 8,
    weight_codec: str | StorageCodec | Any | None = None,
    calib_stats: dict[str, Any] | None = None,
    enable_gauge_folding: bool = True,
    min_snr_db: float = 31.0,
    max_kl: float = 0.0015,
    max_bpe: float | None = None,
    max_latency_us: float | None = None,
    world_size: int = 1,
    rank: int = 0,
    vocab_parallel: bool = False,
    vocab_parallel_markov: bool = False,
    include_unembed: bool = True,
    enable_markov: bool = True,
    fold_markov: bool = True,
    enable_markov_metal: bool = True,
    write_markov_logits: bool = False,
    fold_int8: bool = True,
    tree_lanes: int = 3,
    return_top8_probs: bool = True,
    fanout_batch: int = 0,
    fanout_write_logits: bool = False,
    max_draft_batch: int = 0,
    kv_policy: MixedKVPolicy | None = None,
    comm_id: str = "ink2_mtp",
    wire_mode: str = "gather",
    node_arch: str | Any = "m5_ultra",
    lib_path: str | Path | None = None,
) -> Inkling2MTPDrafter:
    """Export & compile the official DSpark `mtp.safetensors` drafter into single-CB Metal 4 graphs."""
    if cfg is None:
        assert model_dir is not None, "Either model_dir or cfg must be provided"
        cfg = Inkling2MTPConfig.from_model_dir(model_dir)

    eff_kv_policy: MixedKVPolicy | None = (
        kv_policy
        if kv_policy is not None
        else (
            cfg.kv_policy
            if cfg.kv_policy is not None
            else (target_bundle.get("kv_policy") if isinstance(target_bundle, dict) else None)
        )
    )

    base_block = cfg.block_size if block_size is None else int(block_size)
    if num_draft_tokens is not None:
        eff_block_size = max(base_block, int(num_draft_tokens) + 1)
    else:
        eff_block_size = max(2, base_block)

    from .codec_algebra import CodecExpr, lower_atom_to_storage_codec, synthesize_codec_expr

    mtp_path = (
        (Path(model_dir) / "mtp.safetensors")
        if (model_dir is not None and mtp_state_dict is None)
        else None
    )
    tensors = _load_mtp_tensors(mtp_path=mtp_path, mtp_state_dict=mtp_state_dict)

    from .codec_algebra import CodecDescriptor

    raw_wc = (
        os.environ.get("WEIGHT_CODEC", "").strip().lower()
        if weight_codec is None
        else ("" if isinstance(weight_codec, (StorageCodec, CodecExpr, CodecDescriptor)) else str(weight_codec).strip().lower())
    )
    use_algebra = isinstance(weight_codec, (CodecExpr, CodecDescriptor)) or (
        not isinstance(weight_codec, StorageCodec)
        and raw_wc in ("", "auto", "algebra", "blocksplit")
    )
    layer_codecs: dict[str, Any] = {}
    codec_exprs: dict[str, Any] = {}
    codec_sel: AS5CodecSelection | None = None

    eff_norms: dict[str, torch.Tensor] = {}
    eff_weights: dict[str, torch.Tensor] = {}
    eff_hessians: dict[str, torch.Tensor | None] = {}
    eff_act_rms: dict[str, torch.Tensor | None] = {}
    fold_summary: dict[str, float] = {}

    is_bf16_ref = isinstance(weight_codec, StorageCodec) and weight_codec == StorageCodec.BF16
    do_fold = bool(calib_stats) and bool(enable_gauge_folding) and (not is_bf16_ref)

    def _transform_h64(h64: torch.Tensor | None, d_vec: torch.Tensor) -> torch.Tensor | None:
        if h64 is None or h64.ndim != 3:
            return h64
        inv_d = (1.0 / d_vec.to(device=h64.device, dtype=torch.float32)).reshape(-1, 64)
        return h64 * inv_d.unsqueeze(2) * inv_d.unsqueeze(1)

    from .codec_algebra import AtomId, BasisKind, ScaleFmt

    eval_desc_fold = (
        weight_codec
        if isinstance(weight_codec, CodecDescriptor)
        else (
            lower_expr_to_descriptor(weight_codec)
            if isinstance(weight_codec, CodecExpr)
            else (
                CodecDescriptor(AtomId.LUT4_16, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, 0, 1)
                if (max_bpe is not None and float(max_bpe) < 6.0)
                else CodecDescriptor(AtomId.INT6_SYM, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, 0, 0)
            )
        )
    )
    from .codec_optimizer import solve_optimal_diagonal_gauge

    for i in range(cfg.num_hidden_layers):
        pfx = f"layers.{i}."
        dflare_n = tensors[pfx + "dflare_norm.weight"].float().clone()
        in_ln = tensors[pfx + "input_layernorm.weight"].float().clone()
        post_ln = tensors[pfx + "post_attention_layernorm.weight"].float().clone()
        kv_ctx_w = torch.cat(
            [tensors[pfx + "self_attn.k_proj_ctx.weight"], tensors[pfx + "self_attn.v_proj_ctx.weight"]], dim=0
        ).float().contiguous()
        qkv_w = torch.cat(
            [
                tensors[pfx + "self_attn.q_proj.weight"],
                tensors[pfx + "self_attn.k_proj.weight"],
                tensors[pfx + "self_attn.v_proj.weight"],
            ],
            dim=0,
        ).float().contiguous()
        o_w = tensors[pfx + "self_attn.o_proj.weight"].float().clone()
        gate_w = tensors[pfx + "mlp.gate_proj.weight"].float().clone()
        up_w = tensors[pfx + "mlp.up_proj.weight"].float().clone()
        down_w = tensors[pfx + "mlp.down_proj.weight"].float().clone()

        st_ctx = calib_stats.get(pfx + "kv_proj_ctx") if calib_stats else None
        st_qkv = calib_stats.get(pfx + "qkv_proj") if calib_stats else None
        st_o = calib_stats.get(pfx + "o_proj") if calib_stats else None
        st_gate = calib_stats.get(pfx + "gate_proj") if calib_stats else None
        st_down = calib_stats.get(pfx + "down_proj") if calib_stats else None

        h_ctx = st_ctx.hessian_64 if st_ctx is not None else None
        h_qkv = st_qkv.hessian_64 if st_qkv is not None else None
        h_o = st_o.hessian_64 if st_o is not None else None
        h_gate = st_gate.hessian_64 if st_gate is not None else None
        h_up = h_gate
        h_down = st_down.hessian_64 if st_down is not None else None

        a_ctx = st_ctx.act_rms if st_ctx is not None else None
        a_qkv = st_qkv.act_rms if st_qkv is not None else None
        a_o = st_o.act_rms if st_o is not None else None
        a_gate = st_gate.act_rms if st_gate is not None else None
        a_up = a_gate
        a_down = st_down.act_rms if st_down is not None else None

        if do_fold:
            if st_ctx is not None:
                d_ctx, al_ctx = solve_optimal_diagonal_gauge(kv_ctx_w, st_ctx.act_rms, hessian_64=h_ctx, desc=eval_desc_fold)
                dflare_n = dflare_n / d_ctx
                kv_ctx_w = kv_ctx_w * d_ctx.unsqueeze(0)
                h_ctx = _transform_h64(h_ctx, d_ctx)
                a_ctx = st_ctx.act_rms / d_ctx
                fold_summary[pfx + "kv_proj_ctx"] = al_ctx
            if st_qkv is not None:
                d_qkv, al_qkv = solve_optimal_diagonal_gauge(qkv_w, st_qkv.act_rms, hessian_64=h_qkv, desc=eval_desc_fold)
                in_ln = in_ln / d_qkv
                qkv_w = qkv_w * d_qkv.unsqueeze(0)
                h_qkv = _transform_h64(h_qkv, d_qkv)
                a_qkv = st_qkv.act_rms / d_qkv
                fold_summary[pfx + "qkv_proj"] = al_qkv
            if st_gate is not None:
                d_mlp, al_mlp = solve_optimal_diagonal_gauge(
                    torch.cat([gate_w, up_w], dim=0), st_gate.act_rms, hessian_64=h_gate, desc=eval_desc_fold
                )
                post_ln = post_ln / d_mlp
                gate_w = gate_w * d_mlp.unsqueeze(0)
                up_w = up_w * d_mlp.unsqueeze(0)
                h_gate = _transform_h64(h_gate, d_mlp)
                h_up = h_gate
                a_gate = st_gate.act_rms / d_mlp
                a_up = a_gate
                fold_summary[pfx + "gate_up"] = al_mlp
            if st_down is not None:
                d_dn, al_dn = solve_optimal_diagonal_gauge(down_w, st_down.act_rms, hessian_64=h_down, desc=eval_desc_fold)
                if eval_desc_fold is not None and int(eval_desc_fold.lut_kind) == 2:
                    d_dn = d_dn.clamp(min=0.5, max=4.0)
                up_w = up_w / d_dn.unsqueeze(1)
                down_w = down_w * d_dn.unsqueeze(0)
                h_down = _transform_h64(h_down, d_dn)
                a_down = st_down.act_rms / d_dn
                fold_summary[pfx + "down_proj"] = al_dn

        eff_norms[pfx + "dflare_norm"] = dflare_n
        eff_norms[pfx + "input_layernorm"] = in_ln
        eff_norms[pfx + "post_attention_layernorm"] = post_ln
        eff_weights[pfx + "kv_proj_ctx"] = kv_ctx_w
        eff_weights[pfx + "qkv_proj"] = qkv_w
        eff_weights[pfx + "o_proj"] = o_w
        eff_weights[pfx + "gate_proj"] = gate_w
        eff_weights[pfx + "up_proj"] = up_w
        eff_weights[pfx + "down_proj"] = down_w
        eff_hessians[pfx + "kv_proj_ctx"] = h_ctx
        eff_hessians[pfx + "qkv_proj"] = h_qkv
        eff_hessians[pfx + "o_proj"] = h_o
        eff_hessians[pfx + "gate_proj"] = h_gate
        eff_hessians[pfx + "up_proj"] = h_up
        eff_hessians[pfx + "down_proj"] = h_down
        eff_act_rms[pfx + "kv_proj_ctx"] = a_ctx
        eff_act_rms[pfx + "qkv_proj"] = a_qkv
        eff_act_rms[pfx + "o_proj"] = a_o
        eff_act_rms[pfx + "gate_proj"] = a_gate
        eff_act_rms[pfx + "up_proj"] = a_up
        eff_act_rms[pfx + "down_proj"] = a_down

    if use_algebra:
        eff_max_bpe = float(max_bpe) if max_bpe is not None else None
        if target_bundle is not None and isinstance(target_bundle, dict) and "decode" in target_bundle:
            res_bytes = int(target_bundle["decode"].stats.weight_bytes)
            mesh0_bytes = (2 * 1024 * 1024 * 1024) if int(target_bundle.get("world_size", 1)) > 1 else 0
            headroom = query_host_wired_headroom_bytes(res_bytes, mesh0_arena_bytes=mesh0_bytes)
            if headroom is not None:
                n_elems = max(1, _estimate_mtp_weight_elems(cfg))
                avail_w_bytes = max(256 * 1024 * 1024, headroom - 256 * 1024 * 1024)
                hbpe = (avail_w_bytes * 8.0) / float(n_elems)
                eff_max_bpe = hbpe if eff_max_bpe is None else min(eff_max_bpe, hbpe)
        if isinstance(weight_codec, (CodecExpr, CodecDescriptor)):
            for i in range(cfg.num_hidden_layers):
                pfx = f"layers.{i}."
                for name in ("kv_proj_ctx", "qkv_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                    layer_codecs[pfx + name] = weight_codec
                    codec_exprs[pfx + name] = weight_codec
            codec = _resolve_legacy_storage_codec(weight_codec, StorageCodec.LUT4_16)
        else:
            from .codec_optimizer import (
                LayerCodecSpec,
                measure_tensor_moments,
                optimize_network_codecs,
            )

            layer_specs: list[LayerCodecSpec] = []
            for i in range(cfg.num_hidden_layers):
                pfx = f"layers.{i}."
                named_w = (
                    ("kv_proj_ctx", eff_weights[pfx + "kv_proj_ctx"], 1.5),
                    ("qkv_proj", eff_weights[pfx + "qkv_proj"], 1.4 if i == 0 else 1.1),
                    ("o_proj", eff_weights[pfx + "o_proj"], 1.3),
                    ("gate_proj", eff_weights[pfx + "gate_proj"], 1.0),
                    ("up_proj", eff_weights[pfx + "up_proj"], 1.0),
                    ("down_proj", eff_weights[pfx + "down_proj"], 1.2),
                )
                for name, w_t, fisher_w in named_w:
                    n_out, k_in = int(w_t.shape[0]), int(w_t.shape[1])
                    col_n = w_t.float().norm(dim=0)
                    a_r = eff_act_rms.get(pfx + name)
                    if a_r is not None and a_r.numel() == k_in:
                        col_n = col_n * a_r.to(device=col_n.device, dtype=torch.float32).clamp_min(1e-4).sqrt()
                    col_norms = tuple(col_n.tolist())
                    t_mom = measure_tensor_moments(w_t)
                    layer_specs.append(
                        LayerCodecSpec(
                            name=pfx + name,
                            layer_idx=i,
                            m=int(eff_block_size),
                            n=n_out,
                            k=k_in,
                            fisher_sensitivity=fisher_w,
                            channel_norms=col_norms,
                            tensor_moments=t_mom,
                            is_recurrent=False,
                            allow_diagonal_gauge=True,
                            allow_subspace_split=False,
                            has_hessian=(eff_hessians.get(pfx + name) is not None),
                        )
                    )
            net_plan = optimize_network_codecs(
                layer_specs,
                target=node_arch,
                max_avg_bpe=eff_max_bpe,
                max_total_kl=float(max_kl) * max(1, len(layer_specs)) if max_kl is not None else None,
                temperature=0.7,
                allow_ldlq=True,
                allow_lut_atoms=True,
                cost_objective="byte_time",
            )
            for asgn in net_plan.assignments:
                layer_codecs[asgn.name] = asgn.expr
                codec_exprs[asgn.name] = asgn.expr
            first_expr = next(iter(codec_exprs.values())) if codec_exprs else None
            codec = _resolve_legacy_storage_codec(first_expr, StorageCodec.HAD_INT8)
    else:
        codec, codec_sel = _solve_mtp_weight_codec(
            cfg,
            weight_codec=weight_codec,
            target_bundle=target_bundle,
            eff_block_size=eff_block_size,
            min_snr_db=min_snr_db,
            max_kl=max_kl,
            max_latency_us=max_latency_us,
        )

    local_ring_cap, max_seq = _resolve_mtp_kv_capacities(
        cfg,
        eff_block_size=eff_block_size,
        max_seq_len=max_seq_len,
        target_bundle=target_bundle,
    )

    fuse_rows = tensors["fuse_weight"].tolist()
    fuse_alpha: list[list[float]] = []
    for _row in fuse_rows:
        _vals = [float(x) for x in _row]
        _m = max(_vals)
        _exps = [math.exp(x - _m) for x in _vals]
        _s = sum(_exps) or 1.0
        fuse_alpha.append([e / _s for e in _exps])

    is_vp = bool(vocab_parallel) and (int(world_size) > 1)
    use_vp_markov = bool(vocab_parallel_markov) and is_vp
    use_markov_metal = bool(
        enable_markov
        and enable_markov_metal
        and include_unembed
        and (not is_vp or use_vp_markov)
    )

    # Build & fold Markov head upfront in fp64 so Metal buffers receive exact folded weights at compile time!
    markov_head: FoldedMarkovHead | None = None
    if enable_markov:
        markov_head = FoldedMarkovHead(cfg.hidden_size, cfg.padded_vocab_size, cfg.markov_rank, cfg.rms_norm_eps).eval()
        with torch.no_grad():
            markov_head.dflare_norm.data.copy_(tensors["markov_head.dflare_norm.weight"].to(torch.bfloat16))
            markov_head.hidden_out.weight.data.copy_(tensors["markov_head.hidden_out.weight"].to(torch.bfloat16))
            markov_head.hidden_out.bias.data.copy_(tensors["markov_head.hidden_out.bias"].to(torch.bfloat16))
            markov_head.markov_w1.weight.data.copy_(tensors["markov_head.markov_w1.weight"].to(torch.bfloat16))
            markov_head.rnn_proj.weight.data.copy_(tensors["markov_head.rnn_proj.weight"].to(torch.bfloat16))
            markov_head.rnn_proj.bias.data.copy_(tensors["markov_head.rnn_proj.bias"].to(torch.bfloat16))
        if fold_markov or use_markov_metal:
            lm_src = None
            if target_bundle is not None and "unembed_weight" in target_bundle["decode"]._state_meta:
                lm_src = target_bundle["decode"].state_view("unembed_weight")
            elif unembed_weight is not None:
                lm_src = unembed_weight
            if lm_src is not None:
                if use_vp_markov:
                    v_base = cfg.vocab_size // int(world_size)
                    v_s = int(rank) * v_base
                    v_e = cfg.vocab_size if int(rank) == int(world_size) - 1 else (int(rank) + 1) * v_base
                    lm_shard = lm_src[v_s:v_e] if lm_src.shape[0] >= v_e else lm_src
                    markov_head.fold(lm_shard, valid_vocab_size=lm_shard.shape[0])
                elif use_markov_metal:
                    # Pad to padded_vocab_size with -1e4 bias on padding rows so block_step zero-copy shares unembed_weight!
                    markov_head.fold(lm_src, valid_vocab_size=cfg.vocab_size)
                else:
                    markov_head.fold(lm_src[: cfg.vocab_size], valid_vocab_size=cfg.vocab_size)
            elif use_markov_metal:
                use_markov_metal = False

    mod_ctx = _CompiledDSparkCtxStep(
        cfg,
        max_seq=max_seq,
        eff_block_size=eff_block_size,
        local_ring_cap=local_ring_cap,
        codec=codec,
        fuse_alpha=fuse_alpha,
        layer_codecs=layer_codecs or None,
    ).eval()
    _shared_emb_view: torch.Tensor | None = None
    _shared_unemb_view: torch.Tensor | None = None
    _lm_head_bs_dims: tuple[int, int, int] | None = None
    _LM_HEAD_BS_NAMES = (
        "lm_head_perm",
        "lm_head_w_bulk",
        "lm_head_s_bulk",
        "lm_head_w_bulk_meta",
        "lm_head_w_mid",
        "lm_head_s_mid",
        "lm_head_w_hp",
    )
    if target_bundle is not None:
        _cg_tgt0 = target_bundle["decode"]
        if "embed_tokens" in _cg_tgt0._state_meta:
            _shared_emb_view = _cg_tgt0.state_view("embed_tokens")
        if include_unembed and "unembed_weight" in _cg_tgt0._state_meta:
            _shared_unemb_view = _cg_tgt0.state_view("unembed_weight")
        elif (
            include_unembed
            and target_bundle.get("lm_head_bs_dims") is not None
            and all(nm in _cg_tgt0._state_meta for nm in _LM_HEAD_BS_NAMES)
        ):
            _lm_head_bs_dims = tuple(int(x) for x in target_bundle["lm_head_bs_dims"])
    mod_blk = _CompiledDSparkBlockStep(
        cfg,
        max_seq=max_seq,
        eff_block_size=eff_block_size,
        local_ring_cap=local_ring_cap,
        codec=codec,
        world_size=world_size,
        rank=rank,
        vocab_parallel=vocab_parallel,
        vocab_parallel_markov=use_vp_markov,
        include_unembed=include_unembed,
        enable_markov_metal=use_markov_metal,
        write_markov_logits=write_markov_logits,
        fold_int8=fold_int8,
        tree_lanes=tree_lanes,
        return_top8_probs=return_top8_probs,
        shared_embed=_shared_emb_view,
        shared_unembed=_shared_unemb_view,
        layer_codecs=layer_codecs or None,
        lm_head_bs_dims=_lm_head_bs_dims,
    ).eval()

    with torch.no_grad():
        mod_blk.mask_embed_block.data.copy_(
            tensors["mask_embed"].to(torch.bfloat16).unsqueeze(0).expand(eff_block_size - 1, -1).contiguous()
        )
        mod_blk.norm.data.copy_(tensors["norm.weight"].to(torch.bfloat16))
        mod_ctx.markov_dflare_norm.data.copy_(tensors["markov_head.dflare_norm.weight"].to(torch.bfloat16))

        for i in range(cfg.num_hidden_layers):
            pfx = f"layers.{i}."
            cl = mod_ctx.layers[i]
            bl = mod_blk.layers[i]
            cl.dflare_norm.data.copy_(eff_norms[pfx + "dflare_norm"].to(torch.bfloat16))
            cl.k_norm_ctx.data.copy_(tensors[pfx + "self_attn.k_norm_ctx.weight"].to(torch.bfloat16))
            cl.kv_proj_ctx.load_bf16(eff_weights[pfx + "kv_proj_ctx"], hessian_64=eff_hessians[pfx + "kv_proj_ctx"])

            bl.input_layernorm.data.copy_(eff_norms[pfx + "input_layernorm"].to(torch.bfloat16))
            bl.post_attention_layernorm.data.copy_(eff_norms[pfx + "post_attention_layernorm"].to(torch.bfloat16))
            bl.q_norm.data.copy_(tensors[pfx + "self_attn.q_norm.weight"].to(torch.bfloat16))
            bl.k_norm.data.copy_(tensors[pfx + "self_attn.k_norm.weight"].to(torch.bfloat16))
            bl.qkv_proj.load_bf16(eff_weights[pfx + "qkv_proj"], hessian_64=eff_hessians[pfx + "qkv_proj"])
            bl.o_proj.load_bf16(eff_weights[pfx + "o_proj"], hessian_64=eff_hessians[pfx + "o_proj"])
            bl.gate_proj.load_bf16(eff_weights[pfx + "gate_proj"], hessian_64=eff_hessians[pfx + "gate_proj"])
            bl.up_proj.load_bf16(eff_weights[pfx + "up_proj"], hessian_64=eff_hessians[pfx + "up_proj"])
            bl.down_proj.load_bf16(eff_weights[pfx + "down_proj"], hessian_64=eff_hessians[pfx + "down_proj"])

        if use_markov_metal:
            assert (
                markov_head is not None
                and markov_head.fold_weight is not None
                and markov_head.fold_bias is not None
                and mod_blk.markov_w1 is not None
                and mod_blk.rnn_w_ctx is not None
                and mod_blk.rnn_b_rows is not None
                and mod_blk.rnn_w_step is not None
                and mod_blk.fold_weight is not None
                and mod_blk.fold_bias is not None
            )
            rk = int(cfg.markov_rank)
            rnn_w = tensors["markov_head.rnn_proj.weight"].to(torch.bfloat16)
            rnn_b = tensors["markov_head.rnn_proj.bias"].to(torch.bfloat16)
            mod_blk.markov_w1.data.copy_(tensors["markov_head.markov_w1.weight"].to(torch.bfloat16))
            mod_blk.rnn_w_step.data.copy_(rnn_w[:, : 2 * rk].contiguous())
            mod_blk.rnn_w_ctx.data.copy_(rnn_w[:, 2 * rk :].contiguous())
            mod_blk.rnn_b_rows.data.copy_(rnn_b.unsqueeze(0).expand(eff_block_size - 1, -1).contiguous())
            fw = markov_head.fold_weight
            fb = markov_head.fold_bias
            if mod_blk.fold_int8 and mod_blk.fold_scale is not None:
                fw_f = fw.float()
                sc = (fw_f.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
                fw_i8 = torch.round(fw_f / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
                mod_blk.fold_weight.data[: fw.shape[0]].copy_(fw_i8)
                mod_blk.fold_scale.data[: fw.shape[0]].copy_(sc)
            else:
                mod_blk.fold_weight.data[: fw.shape[0]].copy_(fw)
            mod_blk.fold_bias.data[: fb.shape[0]].copy_(fb)

        if target_bundle is None:
            if embed_weight is not None:
                mod_blk.embed_tokens.data[: embed_weight.shape[0]].copy_(embed_weight.to(torch.bfloat16))
            if embed_norm_weight is not None:
                mod_blk.embed_norm_weight.data.copy_(embed_norm_weight.to(torch.bfloat16))
        if _shared_unemb_view is None and _lm_head_bs_dims is None and include_unembed and unembed_weight is not None:
            assert mod_blk.unembed_weight is not None
            uw = unembed_weight[mod_blk.vocab_start : mod_blk.vocab_end] if mod_blk.vocab_parallel else unembed_weight
            mod_blk.unembed_weight.data[: uw.shape[0]].copy_(uw.to(torch.bfloat16))

    n_taps = len(cfg.target_layer_ids)
    local_set = set(cfg.local_layer_ids)
    n_local = sum(1 for i in range(cfg.num_hidden_layers) if i in local_set)
    n_global = cfg.num_hidden_layers - n_local
    eff_fanout_batch = (
        int(fanout_batch) if (use_markov_metal and int(fanout_batch) > 0) else 0
    )

    def _compile_for_global_seq(
        g_seq: int,
        ctx_mod: _CompiledDSparkCtxStep,
        blk_mod: _CompiledDSparkBlockStep,
        *,
        rnn_b_tensor: torch.Tensor | None,
        comm_suffix: str = "",
    ) -> tuple[
        CompiledFXMetal,
        CompiledFXMetal | None,
        CompiledFXMetal,
        CompiledFXMetal | None,
        CompiledFXMetal | None,
        torch.Tensor | None,
        set[str],
    ]:
        global_kv_shape = (
            max(1, n_global),
            1,
            cfg.num_key_value_heads,
            g_seq if n_global > 0 else 1,
            cfg.head_dim,
        )
        local_kv_shape = (
            max(1, n_local),
            1,
            cfg.num_key_value_heads,
            local_ring_cap if n_local > 0 else 1,
            cfg.head_dim,
        )
        cid = f"{comm_id}{comm_suffix}"

        def _ctx_inputs(t_ctx: int) -> tuple[torch.Tensor, ...]:
            return (
                torch.zeros((n_taps, t_ctx, cfg.hidden_size), dtype=torch.bfloat16),
                torch.zeros((1,), dtype=torch.int32),
                torch.zeros(global_kv_shape, dtype=torch.bfloat16),
                torch.zeros(global_kv_shape, dtype=torch.bfloat16),
                torch.zeros(local_kv_shape, dtype=torch.bfloat16),
                torch.zeros(local_kv_shape, dtype=torch.bfloat16),
            )

        pt_owner: CompiledFXMetal | None = (
            target_bundle.get("page_table_owner")
            if (target_bundle is not None and isinstance(target_bundle, dict))
            else None
        )
        ver_concurrent: tuple[CompiledFXMetal, ...] = ()
        if target_bundle is not None and isinstance(target_bundle, dict):
            vbs = list((target_bundle.get("verify_buckets") or {}).values())
            if not vbs and target_bundle.get("verify") is not None:
                vbs = [target_bundle["verify"]]
            ver_concurrent = tuple(vbs)

        ep_ctx = torch.export.export(ctx_mod, _ctx_inputs(1))
        cg_ctx_out = compile_fx_to_metal(
            ep_ctx,
            world_size=1,
            rank=0,
            comm_id=f"{cid}_ctx1",
            wire_mode=wire_mode,
            lib_path=lib_path,
            kv_policy=eff_kv_policy,
            shared_page_table_from=pt_owner,
            concurrent_with=ver_concurrent,
        )
        if pt_owner is None or cg_ctx_out.stats.page_table_bytes > pt_owner.stats.page_table_bytes:
            pt_owner = cg_ctx_out

        cg_ctx_chunk_out: CompiledFXMetal | None = None
        if ctx_chunk > 1:
            ep_ctx_c = torch.export.export(ctx_mod, _ctx_inputs(int(ctx_chunk)))
            ctx_share = {
                k: (cg_ctx_out, k)
                for k in cg_ctx_out._state_meta
                if k not in ("tap_states", "ctx_pos")
            }
            cg_ctx_chunk_out = compile_fx_to_metal(
                ep_ctx_c,
                world_size=1,
                rank=0,
                comm_id=f"{cid}_ctxc",
                wire_mode=wire_mode,
                shared_buffers=ctx_share,
                lib_path=lib_path,
                kv_policy=eff_kv_policy,
                shared_page_table_from=pt_owner,
                concurrent_with=ver_concurrent,
            )
            if cg_ctx_chunk_out.stats.page_table_bytes > pt_owner.stats.page_table_bytes:
                pt_owner = cg_ctx_chunk_out

        blk_share: dict[str, tuple[CompiledFXMetal, str]] = {
            "k_caches": (cg_ctx_out, "k_caches"),
            "v_caches": (cg_ctx_out, "v_caches"),
            "k_local_caches": (cg_ctx_out, "k_local_caches"),
            "v_local_caches": (cg_ctx_out, "v_local_caches"),
        }
        tgt_shared_names: set[str] = set()
        kv_share_v: torch.Tensor | None = None
        if target_bundle is not None:
            cg_tgt = target_bundle["decode"]
            for nm in ("embed_tokens", "embed_norm_weight"):
                if nm in cg_tgt._state_meta:
                    tgt_shape = cg_tgt._state_meta[nm][1]
                    cur_shape = tuple(getattr(blk_mod, nm).shape)
                    if tgt_shape == cur_shape:
                        blk_share[nm] = (cg_tgt, nm)
                        tgt_shared_names.add(nm)
            if include_unembed and _lm_head_bs_dims is not None:
                for nm in _LM_HEAD_BS_NAMES:
                    if nm in cg_tgt._state_meta:
                        blk_share[nm] = (cg_tgt, nm)
                        tgt_shared_names.add(nm)
            elif include_unembed and "unembed_weight" in cg_tgt._state_meta:
                assert blk_mod.unembed_weight is not None
                if cg_tgt._state_meta["unembed_weight"][1] == tuple(
                    blk_mod.unembed_weight.shape
                ):
                    blk_share["unembed_weight"] = (cg_tgt, "unembed_weight")
                    tgt_shared_names.add("unembed_weight")
            if "kv_pools" in cg_tgt._state_meta:
                kv_all = cg_tgt.state_view("kv_pools")
                if 0 <= cfg.kv_share_visit < kv_all.shape[0]:
                    kv_share_v = kv_all[cfg.kv_share_visit]

        blk_inputs: tuple[torch.Tensor, ...] = (
            torch.zeros((1,), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            torch.tensor([eff_block_size - 1], dtype=torch.int32),
            torch.zeros(global_kv_shape, dtype=torch.bfloat16),
            torch.zeros(global_kv_shape, dtype=torch.bfloat16),
            torch.zeros(local_kv_shape, dtype=torch.bfloat16),
            torch.zeros(local_kv_shape, dtype=torch.bfloat16),
        )
        if use_markov_metal:
            blk_inputs = blk_inputs + (
                torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16),
                torch.tensor([eff_block_size - 1], dtype=torch.int32),
                torch.zeros((1,), dtype=torch.float32),
            )
        ep_blk = torch.export.export(blk_mod, blk_inputs)
        cg_blk_out = compile_fx_to_metal(
            ep_blk,
            world_size=1,
            rank=0,
            comm_id=f"{cid}_blk",
            wire_mode=wire_mode,
            shared_buffers=blk_share,
            lib_path=lib_path,
            kv_policy=eff_kv_policy,
            shared_page_table_from=pt_owner,
            concurrent_with=ver_concurrent,
        )
        if pt_owner is None or cg_blk_out.stats.page_table_bytes > pt_owner.stats.page_table_bytes:
            pt_owner = cg_blk_out

        cg_bb_out: CompiledFXMetal | None = None
        cg_fhead_out: CompiledFXMetal | None = None
        cg_bfan_out: CompiledFXMetal | None = None
        if eff_fanout_batch > 0:
            mod_bb = _CompiledDSparkBlockStep(
                cfg,
                max_seq=g_seq,
                eff_block_size=eff_block_size,
                local_ring_cap=local_ring_cap,
                codec=codec,
                world_size=1,
                rank=0,
                vocab_parallel=False,
                include_unembed=False,
                enable_markov_metal=False,
            ).eval()
            bb_inputs = blk_inputs[:7]
            ep_bb = torch.export.export(mod_bb, bb_inputs)
            bb_share: dict[str, tuple[CompiledFXMetal, str]] = {
                k: (cg_blk_out, k)
                for k in cg_blk_out._state_meta
                if k
                not in (
                    "anchor_tok",
                    "pos",
                    "kv_end_pos",
                    "f_rnn",
                    "active_k",
                    "temp_buf",
                )
            }
            cg_bb_out = compile_fx_to_metal(
                ep_bb,
                world_size=1,
                rank=0,
                comm_id=f"{cid}_bb",
                wire_mode=wire_mode,
                shared_buffers=bb_share,
                lib_path=lib_path,
                kv_policy=eff_kv_policy,
                shared_page_table_from=pt_owner,
                concurrent_with=ver_concurrent,
            )

            n_spec = eff_block_size - 1
            mod_fh = _CompiledDSparkBatchHeadStep(
                cfg,
                b_fan=eff_fanout_batch,
                n_spec=n_spec,
                write_logits=fanout_write_logits,
                fold_int8=blk_mod.fold_int8,
                lm_head_bs_dims=_lm_head_bs_dims,
            ).eval()
            if rnn_b_tensor is not None:
                with torch.no_grad():
                    mod_fh.rnn_b_rows.data.copy_(
                        rnn_b_tensor.unsqueeze(0)
                        .expand(eff_fanout_batch * n_spec, -1)
                        .contiguous()
                    )
            fh_inputs = (
                torch.zeros(
                    (eff_fanout_batch * n_spec, cfg.hidden_size), dtype=torch.bfloat16
                ),
                torch.zeros((eff_fanout_batch,), dtype=torch.int32),
                torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16),
            )
            ep_fh = torch.export.export(mod_fh, fh_inputs)
            fh_share: dict[str, tuple[CompiledFXMetal, str]] = {}
            for nm in (
                "unembed_weight",
                *_LM_HEAD_BS_NAMES,
                "markov_w1",
                "rnn_w_ctx",
                "rnn_w_step",
                "fold_weight",
                "fold_scale",
                "fold_bias",
            ):
                if nm in cg_blk_out._state_meta:
                    fh_share[nm] = (cg_blk_out, nm)
            cg_fhead_out = compile_fx_to_metal(
                ep_fh,
                world_size=1,
                rank=0,
                comm_id=f"{cid}_fhead{eff_fanout_batch}",
                wire_mode=wire_mode,
                shared_buffers=fh_share,
                lib_path=lib_path,
                kv_policy=eff_kv_policy,
                shared_page_table_from=pt_owner,
                concurrent_with=ver_concurrent,
            )
            # Single-CB batched B_fan backbone + head (zero Python loop, zero .copy_()!)
            mod_bfan = _CompiledDSparkBatchedFanoutStep(mod_bb, mod_fh).eval()
            bfan_inputs = (
                torch.zeros((eff_fanout_batch,), dtype=torch.int32),
                torch.zeros((eff_fanout_batch,), dtype=torch.int32),
                torch.full((eff_fanout_batch,), eff_block_size - 1, dtype=torch.int32),
                torch.zeros(global_kv_shape, dtype=torch.bfloat16),
                torch.zeros(global_kv_shape, dtype=torch.bfloat16),
                torch.zeros(local_kv_shape, dtype=torch.bfloat16),
                torch.zeros(local_kv_shape, dtype=torch.bfloat16),
                torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16),
            )
            ep_bfan = torch.export.export(mod_bfan, bfan_inputs)
            bfan_share: dict[str, tuple[CompiledFXMetal, str]] = {
                "k_caches": (cg_ctx_out, "k_caches"),
                "v_caches": (cg_ctx_out, "v_caches"),
                "k_local_caches": (cg_ctx_out, "k_local_caches"),
                "v_local_caches": (cg_ctx_out, "v_local_caches"),
            }
            for k in cg_blk_out._state_meta:
                if k not in ("anchor_tok", "pos", "kv_end_pos", "f_rnn", "active_k", "temp_buf", "k_caches", "v_caches", "k_local_caches", "v_local_caches"):
                    bfan_share[f"backbone.{k}"] = (cg_blk_out, k)
            for nm in ("unembed_weight", *_LM_HEAD_BS_NAMES, "markov_w1", "rnn_w_ctx", "rnn_w_step", "fold_weight", "fold_scale", "fold_bias"):
                if nm in cg_blk_out._state_meta:
                    bfan_share[f"head.{nm}"] = (cg_blk_out, nm)
            if "rnn_b_rows" in cg_fhead_out._state_meta:
                bfan_share["head.rnn_b_rows"] = (cg_fhead_out, "rnn_b_rows")
            cg_bfan_out = compile_fx_to_metal(
                ep_bfan,
                world_size=1,
                rank=0,
                comm_id=f"{cid}_bfan{eff_fanout_batch}",
                wire_mode=wire_mode,
                shared_buffers=bfan_share,
                lib_path=lib_path,
                kv_policy=eff_kv_policy,
                shared_page_table_from=pt_owner,
                concurrent_with=ver_concurrent,
            )
        return (
            cg_ctx_out,
            cg_ctx_chunk_out,
            cg_blk_out,
            cg_bb_out,
            cg_fhead_out,
            cg_bfan_out,
            kv_share_v,
            tgt_shared_names,
        )

    rnn_b_init = (
        tensors["markov_head.rnn_proj.bias"].to(torch.bfloat16).clone()
        if eff_fanout_batch > 0
        else None
    )
    del tensors
    gc.collect()
    (
        cg_ctx,
        cg_ctx_chunk,
        cg_blk,
        cg_bb,
        cg_fhead,
        cg_bfan,
        kv_share_view,
        _tgt_shared,
    ) = _compile_for_global_seq(max_seq, mod_ctx, mod_blk, rnn_b_tensor=rnn_b_init)
    blk_vocab_parallel = mod_blk.vocab_parallel
    blk_vocab_parallel_markov = mod_blk.vocab_parallel_markov
    blk_vocab_start = mod_blk.vocab_start
    blk_vocab_end = mod_blk.vocab_end
    blk_tree_lanes = mod_blk.tree_lanes
    blk_fold_int8 = mod_blk.fold_int8
    blk_return_top8_probs = mod_blk.return_top8_probs
    del mod_ctx, mod_blk, rnn_b_init
    gc.collect()

    batch_draft_family: CompiledShapeFamily | None = None
    if int(max_draft_batch) >= 2 and use_markov_metal:
        pt_owner_fam = (
            target_bundle.get("page_table_owner")
            if (target_bundle is not None and isinstance(target_bundle, dict))
            else None
        ) or cg_blk
        batch_draft_family = compile_batched_mtp_shape_family(
            cfg,
            owner_graph=cg_blk,
            max_batch=int(max_draft_batch),
            n_spec=eff_block_size - 1,
            write_logits=write_markov_logits,
            fold_int8=blk_fold_int8,
            return_top8_probs=blk_return_top8_probs,
            kv_policy=eff_kv_policy,
            page_table_owner=pt_owner_fam,
            comm_id=f"{comm_id}_bhead",
            wire_mode=wire_mode,
            lib_path=lib_path,
            lm_head_bs_dims=_lm_head_bs_dims,
        )

    cg_lm_row: CompiledFXMetal | None = None
    if _lm_head_bs_dims is not None and target_bundle is not None:
        class _BlockSplitRowStep(nn.Module):
            def __init__(self, v_rows: int, h_dim: int, dims: tuple[int, int, int]) -> None:
                super().__init__()
                self.kb, self.km, self.kh = dims
                self.register_buffer("lm_head_perm", torch.arange(h_dim, dtype=torch.int32))
                self.register_buffer("lm_head_w_bulk", torch.zeros(v_rows, self.kb // 2, dtype=torch.uint8))
                self.register_buffer("lm_head_s_bulk", torch.zeros(v_rows, self.kb // 16, dtype=torch.uint8))
                self.register_buffer("lm_head_w_bulk_meta", torch.ones(1, dtype=torch.float32))
                self.register_buffer("lm_head_w_mid", torch.zeros(v_rows, self.km, dtype=torch.uint8))
                self.register_buffer("lm_head_s_mid", torch.zeros(v_rows, self.km // 32, dtype=torch.uint8))
                self.register_buffer("lm_head_w_hp", torch.zeros(v_rows, self.kh, dtype=torch.bfloat16))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.ops.mesh.block_split_linear(
                    x,
                    self.lm_head_perm,
                    self.lm_head_w_bulk,
                    self.lm_head_s_bulk,
                    self.lm_head_w_mid,
                    self.lm_head_s_mid,
                    self.lm_head_w_hp,
                    self.kb,
                    self.km,
                    self.kh,
                    int(StorageCodec.NVFP4),
                    int(StorageCodec.MXFP8),
                    0.0,
                    self.lm_head_w_bulk_meta,
                )

        cg_tgt_row = target_bundle["decode"]
        v_r = int(cg_tgt_row._state_meta["lm_head_w_hp"][1][0])
        with torch.device("meta"):
            mod_row = _BlockSplitRowStep(v_r, cfg.hidden_size, _lm_head_bs_dims).eval()
        ep_row = torch.export.export(mod_row, (torch.zeros((1, cfg.hidden_size), dtype=torch.bfloat16, device="meta"),))
        row_share = {nm: (cg_tgt_row, nm) for nm in _LM_HEAD_BS_NAMES if nm in cg_tgt_row._state_meta}
        pt_row = target_bundle.get("page_table_owner") or cg_blk
        cg_lm_row = compile_fx_to_metal(
            ep_row,
            world_size=1,
            rank=0,
            comm_id=f"{comm_id}_lmrow",
            wire_mode=wire_mode,
            shared_buffers=row_share,
            lib_path=lib_path,
            kv_policy=eff_kv_policy,
            shared_page_table_from=pt_row,
        )

    grow_gen = [0]

    def _grow_kv_fn(
        new_max_seq: int, old_drafter: Inkling2MTPDrafter
    ) -> tuple[
        CompiledFXMetal,
        CompiledFXMetal | None,
        CompiledFXMetal,
        CompiledFXMetal | None,
        CompiledFXMetal | None,
    ]:
        grow_gen[0] += 1
        shell_ctx = _CompiledDSparkCtxStep(
            cfg,
            max_seq=new_max_seq,
            eff_block_size=eff_block_size,
            local_ring_cap=local_ring_cap,
            codec=codec,
            fuse_alpha=fuse_alpha,
            layer_codecs=layer_codecs or None,
        ).eval()
        shell_blk = _CompiledDSparkBlockStep(
            cfg,
            max_seq=new_max_seq,
            eff_block_size=eff_block_size,
            local_ring_cap=local_ring_cap,
            codec=codec,
            world_size=world_size,
            rank=rank,
            vocab_parallel=vocab_parallel,
            vocab_parallel_markov=use_vp_markov,
            include_unembed=include_unembed,
            enable_markov_metal=use_markov_metal,
            write_markov_logits=write_markov_logits,
            fold_int8=fold_int8,
            tree_lanes=tree_lanes,
            return_top8_probs=return_top8_probs,
            layer_codecs=layer_codecs or None,
            lm_head_bs_dims=_lm_head_bs_dims,
        ).eval()
        (
            new_ctx,
            new_ctx_chunk,
            new_blk,
            new_bb,
            new_fhead,
            _new_bfan,
            _,
            tgt_shared_names,
        ) = _compile_for_global_seq(
            new_max_seq,
            shell_ctx,
            shell_blk,
            rnn_b_tensor=None,
            comm_suffix=f"_g{grow_gen[0]}",
        )
        old_ctx = old_drafter.ctx_step
        old_blk = old_drafter.block_step
        with torch.no_grad():
            for nm, meta in new_ctx._state_meta.items():
                if nm not in old_ctx._state_meta:
                    continue
                if nm in ("k_caches", "v_caches"):
                    old_v = old_ctx.state_view(nm)
                    new_v = new_ctx.state_view(nm)
                    copy_len = min(int(old_v.shape[3]), int(new_v.shape[3]))
                    new_v[:, :, :, :copy_len, :].copy_(old_v[:, :, :, :copy_len, :])
                elif old_ctx._state_meta[nm][1] == meta[1]:
                    new_ctx.state_view(nm).copy_(old_ctx.state_view(nm))
            skip_blk = (
                {"k_caches", "v_caches", "k_local_caches", "v_local_caches"}
                | tgt_shared_names
            )
            for nm, meta in new_blk._state_meta.items():
                if nm in skip_blk or nm not in old_blk._state_meta:
                    continue
                if old_blk._state_meta[nm][1] == meta[1]:
                    new_blk.state_view(nm).copy_(old_blk.state_view(nm))
            if (
                new_fhead is not None
                and old_drafter.fanout_head_step is not None
                and "rnn_b_rows" in new_fhead._state_meta
                and "rnn_b_rows" in old_drafter.fanout_head_step._state_meta
            ):
                new_fhead.state_view("rnn_b_rows").copy_(
                    old_drafter.fanout_head_step.state_view("rnn_b_rows")
                )
        return new_ctx, new_ctx_chunk, new_blk, new_bb, new_fhead

    out_drafter = Inkling2MTPDrafter(
        cfg,
        ctx_step=cg_ctx,
        ctx_chunk_step=cg_ctx_chunk,
        block_step=cg_blk,
        markov_head=markov_head,
        max_seq=max_seq,
        eff_block_size=eff_block_size,
        ctx_chunk=ctx_chunk,
        weight_codec=codec,
        local_ring_cap=local_ring_cap,
        grow_kv_fn=_grow_kv_fn,
        vocab_parallel=blk_vocab_parallel,
        vocab_parallel_markov=blk_vocab_parallel_markov,
        vocab_start=blk_vocab_start,
        vocab_end=blk_vocab_end,
        include_unembed=include_unembed,
        kv_share_view=kv_share_view,
        kv_policy=eff_kv_policy,
        batch_draft_family=batch_draft_family,
        markov_on_metal=use_markov_metal,
        write_markov_logits=write_markov_logits,
        backbone_step=cg_bb,
        fanout_head_step=cg_fhead,
        fanout_batch=eff_fanout_batch,
        fanout_write_logits=fanout_write_logits,
        batched_fanout_step=cg_bfan,
        tree_lanes=blk_tree_lanes,
        fold_int8=blk_fold_int8,
        return_top8_probs=blk_return_top8_probs,
        codec_selection=codec_sel,
        codec_exprs=codec_exprs or None,
        lm_head_row_step=cg_lm_row,
    )
    out_drafter.fold_summary = dict(fold_summary)
    return out_drafter


@dataclass
class DFly2DraftConfig:
    hidden_size: int = 2304
    intermediate_size: int = 5632
    num_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    vocab_size: int = 200058
    padded_vocab_size: int = 201024
    rms_norm_eps: float = 1e-6
    block_size: int = 8
    final_logit_softcapping: float = 30.0
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    log_scaling_n_floor: int | None = 8192
    log_scaling_alpha: float = 0.1
    target_tap_visits: tuple[int, ...] = (5, 23, 41, 48)
    kv_share_visit: int = 41
    indexer_heads: int = 4
    indexer_dim: int = 64
    local_window: int = 128
    bos_sink: int = 16
    sparse_far_k: int = 112
    markov_rank: int = 256
    enable_markov_head: bool = True
    kv_policy: MixedKVPolicy | None = None

    @classmethod
    def from_target_config(
        cls,
        cfg: Inkling2CompiledConfig,
        *,
        n_kv_local: int | None = None,
        kv_policy: MixedKVPolicy | None = None,
    ) -> DFly2DraftConfig:
        kv_h = cfg.num_key_value_heads if n_kv_local is None else int(n_kv_local)
        if cfg.is_looped:
            return cls(
                hidden_size=cfg.hidden_size,
                intermediate_size=5632,
                num_heads=cfg.num_attention_heads if n_kv_local is None else max(kv_h, cfg.num_attention_heads // max(1, cfg.num_key_value_heads // kv_h)),
                num_kv_heads=kv_h,
                head_dim=cfg.head_dim,
                d_rel=cfg.d_rel,
                rel_extent=cfg.rel_extent,
                vocab_size=cfg.vocab_size,
                padded_vocab_size=cfg.padded_vocab_size,
                rms_norm_eps=cfg.rms_norm_eps,
                final_logit_softcapping=cfg.final_logit_softcapping,
                qk_l2_clip_threshold=cfg.qk_l2_clip_threshold,
                rel_l2_clip_threshold=cfg.rel_l2_clip_threshold,
                log_scaling_n_floor=cfg.log_scaling_n_floor,
                log_scaling_alpha=cfg.log_scaling_alpha,
                target_tap_visits=(5, 23, 41, 48),
                kv_share_visit=41,
                kv_policy=kv_policy,
            )
        return cls(
            hidden_size=cfg.hidden_size,
            intermediate_size=11264,
            num_heads=cfg.num_attention_heads if n_kv_local is None else max(kv_h, cfg.num_attention_heads // max(1, cfg.num_key_value_heads // kv_h)),
            num_kv_heads=kv_h,
            head_dim=cfg.head_dim,
            d_rel=cfg.d_rel,
            rel_extent=cfg.rel_extent,
            vocab_size=cfg.vocab_size,
            padded_vocab_size=cfg.padded_vocab_size,
            rms_norm_eps=cfg.rms_norm_eps,
            final_logit_softcapping=cfg.final_logit_softcapping,
            qk_l2_clip_threshold=cfg.qk_l2_clip_threshold,
            rel_l2_clip_threshold=cfg.rel_l2_clip_threshold,
            log_scaling_n_floor=cfg.log_scaling_n_floor,
            log_scaling_alpha=cfg.log_scaling_alpha,
            target_tap_visits=(5, 11, 17, 23, 29, 35, 41, 48),
            kv_share_visit=41,
            kv_policy=kv_policy,
        )


class _DSAIndexer(nn.Module):
    def __init__(self, hidden_size: int, kv_dim: int, heads: int = 4, dim: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.eps = eps
        self.wq_idx = nn.Linear(hidden_size, heads * dim, bias=False, dtype=torch.bfloat16)
        self.wk_idx = nn.Linear(kv_dim, dim, bias=False, dtype=torch.bfloat16)
        self.w_head = nn.Linear(hidden_size, heads, bias=False, dtype=torch.bfloat16)
        self.k_norm = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.score_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def project_keys(self, k_ctx: torch.Tensor) -> torch.Tensor:
        return _rms_norm(self.wk_idx(k_ctx.reshape(k_ctx.shape[0], -1)), self.k_norm, self.eps)

    def score_far_keys(self, h_anchor: torch.Tensor, k_idx: torch.Tensor) -> torch.Tensor:
        q = self.wq_idx(h_anchor).view(h_anchor.shape[0], self.heads, self.dim)
        w = F.softplus(self.w_head(h_anchor).float())
        dots = torch.einsum("bhd,sd->bhs", q.float(), k_idx.float()) * (self.dim**-0.5)
        return (F.relu(dots) * w.unsqueeze(-1)).sum(dim=1) * self.score_scale.float()

    def select_indices(
        self, h_anchor: torch.Tensor, k_ctx: torch.Tensor, local_window: int, bos_sink: int, sparse_far_k: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        s_len = k_ctx.shape[0]
        if s_len <= bos_sink + local_window + sparse_far_k:
            return torch.arange(s_len, device=k_ctx.device, dtype=torch.long), None
        bos_idx = torch.arange(bos_sink, device=k_ctx.device, dtype=torch.long)
        loc_start = s_len - local_window
        loc_idx = torch.arange(loc_start, s_len, device=k_ctx.device, dtype=torch.long)
        scores = self.score_far_keys(h_anchor, self.project_keys(k_ctx[bos_sink:loc_start]))[0]
        topk = torch.topk(scores, k=min(sparse_far_k, scores.shape[0])).indices
        far_idx = (topk + bos_sink).sort().values
        return torch.cat([bos_idx, far_idx, loc_idx], dim=0), scores


class Inkling2DFly2Draft(nn.Module):
    """DFly2 / KVShare 1-Layer Block-Parallel Draft sharing Target Visit-41 Global KV (zero extra KV cache)."""

    def __init__(self, cfg: DFly2DraftConfig, *, kv_policy: MixedKVPolicy | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.kv_policy: MixedKVPolicy | None = kv_policy if kv_policy is not None else cfg.kv_policy
        h = cfg.hidden_size
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        r_dim = cfg.num_heads * cfg.d_rel
        self.scaling = cfg.head_dim**-0.5

        self.mask_embed = nn.Parameter(torch.zeros(h, dtype=torch.bfloat16))
        self.fuse_weight = nn.Parameter(torch.zeros(2, len(cfg.target_tap_visits), dtype=torch.float32))
        self.dflare_norm = nn.Parameter(torch.ones(h, dtype=torch.bfloat16))
        self.slot0_gate = nn.Parameter(torch.zeros(h, dtype=torch.bfloat16))

        self.input_layernorm = nn.Parameter(torch.ones(h, dtype=torch.bfloat16))
        self.post_attention_layernorm = nn.Parameter(torch.ones(h, dtype=torch.bfloat16))
        self.wq_du = nn.Linear(h, q_dim, bias=False, dtype=torch.bfloat16)
        self.wk_blk = nn.Linear(h, kv_dim, bias=False, dtype=torch.bfloat16)
        self.wv_blk = nn.Linear(h, kv_dim, bias=False, dtype=torch.bfloat16)
        self.wr_du = nn.Linear(h, r_dim, bias=False, dtype=torch.bfloat16)
        self.gate_attn = nn.Linear(h, q_dim, bias=False, dtype=torch.bfloat16)
        self.attn_sink_proj = nn.Linear(h, cfg.num_heads, bias=False, dtype=torch.bfloat16)
        self.wo_ud = nn.Linear(q_dim, h, bias=False, dtype=torch.bfloat16)
        self.q_scale = nn.Parameter(torch.ones(cfg.num_heads, cfg.head_dim, dtype=torch.bfloat16))
        self.r_scale = nn.Parameter(torch.ones(cfg.num_heads, cfg.d_rel, dtype=torch.bfloat16))
        self.rel_logits_proj = nn.Parameter(torch.zeros(cfg.d_rel, cfg.rel_extent, dtype=torch.bfloat16))
        self.indexer = _DSAIndexer(h, kv_dim, cfg.indexer_heads, cfg.indexer_dim, cfg.rms_norm_eps)
        self.mlp = _DraftSwiGLU(h, cfg.intermediate_size)
        self.norm = nn.Parameter(torch.ones(h, dtype=torch.bfloat16))
        self.markov_head = (
            FoldedMarkovHead(h, cfg.padded_vocab_size, cfg.markov_rank, cfg.rms_norm_eps)
            if cfg.enable_markov_head
            else None
        )
        self.conf_head = nn.Linear(h, 1, bias=True, dtype=torch.bfloat16)

    @torch.no_grad()
    def warm_start_from_compiled_target(self, bundle: dict[str, Any]) -> None:
        """Warm-start DFly2 attention geometry directly from the target's visit-41 global layer."""
        t_cfg: Inkling2CompiledConfig = bundle["config"]
        lid = t_cfg.visits[self.cfg.kv_share_visit][0]
        cg = bundle["decode"]
        dev = self.wq_du.weight.device
        pfx = f"layers.{lid}.attn."
        mapping = [
            ("wq_du", self.wq_du.weight),
            ("wk_dv", self.wk_blk.weight),
            ("wv_dv", self.wv_blk.weight),
            ("wr_du", self.wr_du.weight),
            ("gate_attn", self.gate_attn.weight),
            ("attn_sink_proj", self.attn_sink_proj.weight),
            ("wo_ud", self.wo_ud.weight),
            ("q_scale", self.q_scale),
            ("r_scale", self.r_scale),
            ("rel_logits_proj", self.rel_logits_proj),
        ]
        for name, dst in mapping:
            key = pfx + name
            if key in cg._state_meta:
                src = cg.state_view(key)
                if tuple(src.shape) == tuple(dst.shape):
                    dst.data.copy_(src.to(dev, dtype=dst.dtype))

    def mix_taps(self, tap_states: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        alpha = torch.softmax(self.fuse_weight[row].float(), dim=-1)
        mixed = (tap_states.float() * alpha.view(1, -1, 1)).sum(dim=1)
        return _rms_norm(mixed, norm_w, self.cfg.rms_norm_eps).to(tap_states.dtype)

    def _tau(self, positions: torch.Tensor) -> torch.Tensor | None:
        if self.cfg.log_scaling_n_floor is None:
            return None
        ratio = (positions.float() + 1.0) / float(self.cfg.log_scaling_n_floor)
        return 1.0 + self.cfg.log_scaling_alpha * torch.log(ratio.clamp_min(1.0))

    def forward_block_parallel(
        self,
        anchor_embeds: torch.Tensor,  # [N_blk, H]
        tap_states: torch.Tensor,  # [N_blk, n_taps, H]
        blk_positions: torch.Tensor,  # [N_blk, B]
        ctx_k: torch.Tensor,  # [S, H_kv, D]
        ctx_v: torch.Tensor,  # [S, H_kv, D]
        ctx_positions: torch.Tensor,  # [S]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        n_blk, b_size = blk_positions.shape
        h = self.cfg.hidden_size
        eps = self.cfg.rms_norm_eps

        f_slot0 = self.mix_taps(tap_states, 0, self.dflare_norm)
        slot0 = (anchor_embeds.float() + self.slot0_gate.float() * f_slot0.float()).to(anchor_embeds.dtype)
        masks = self.mask_embed.view(1, 1, h).expand(n_blk, b_size - 1, h)
        x = torch.cat([slot0.unsqueeze(1), masks], dim=1)

        h_in = _rms_norm(x, self.input_layernorm, eps)
        x_flat = h_in.reshape(n_blk * b_size, h)
        tau = self._tau(blk_positions.reshape(n_blk * b_size))

        q = _l2_clip(
            self.wq_du(x_flat).view(n_blk * b_size, self.cfg.num_heads, self.cfg.head_dim),
            self.q_scale,
            self.cfg.qk_l2_clip_threshold,
            eps,
            tau=tau,
        ).view(n_blk, b_size, self.cfg.num_heads, self.cfg.head_dim)
        r = _l2_clip(
            self.wr_du(x_flat).view(n_blk * b_size, self.cfg.num_heads, self.cfg.d_rel),
            self.r_scale,
            self.cfg.rel_l2_clip_threshold,
            eps,
            tau=tau,
        ).view(n_blk, b_size, self.cfg.num_heads, self.cfg.d_rel)
        gate = self.gate_attn(x_flat).view(n_blk, b_size, self.cfg.num_heads, self.cfg.head_dim)
        sinks = self.attn_sink_proj(x_flat).float().view(n_blk, b_size, self.cfg.num_heads)

        k_blk = self.wk_blk(x_flat).view(n_blk, b_size, self.cfg.num_kv_heads, self.cfg.head_dim)
        kf = k_blk.float()
        kn = (kf.pow(2).sum(dim=-1, keepdim=True) + eps * eps).sqrt()
        k_blk = (kf * torch.clamp(self.cfg.qk_l2_clip_threshold / (kn + eps), max=1.0)).to(x.dtype)
        v_blk = _rms_norm(
            self.wv_blk(x_flat).view(n_blk, b_size, self.cfg.num_kv_heads, self.cfg.head_dim), None, eps
        )

        idx_scores: torch.Tensor | None = None
        if n_blk == 1:
            sel, idx_scores = self.indexer.select_indices(
                h_in[:, 0, :], ctx_k, self.cfg.local_window, self.cfg.bos_sink, self.cfg.sparse_far_k
            )
            k_c = ctx_k[sel].unsqueeze(0)
            v_c = ctx_v[sel].unsqueeze(0)
            p_c = ctx_positions[sel].unsqueeze(0)
        else:
            idx_scores = self.indexer.score_far_keys(h_in[:, 0, :], self.indexer.project_keys(ctx_k))
            k_c = ctx_k.unsqueeze(0).expand(n_blk, -1, -1, -1)
            v_c = ctx_v.unsqueeze(0).expand(n_blk, -1, -1, -1)
            p_c = ctx_positions.unsqueeze(0).expand(n_blk, -1)

        m_ctx = k_c.shape[1]
        k_all = torch.cat([k_c, k_blk], dim=1)
        v_all = torch.cat([v_c, v_blk], dim=1)
        p_all = torch.cat([p_c, blk_positions], dim=1)

        gqa = self.cfg.num_heads // self.cfg.num_kv_heads
        k_exp = k_all.repeat_interleave(gqa, dim=2)
        v_exp = v_all.repeat_interleave(gqa, dim=2)

        dist = blk_positions.long().unsqueeze(2) - p_all.long().unsqueeze(1)
        anchor_pos = blk_positions[:, :1]
        ctx_valid = p_c.unsqueeze(1) < anchor_pos.unsqueeze(2)
        blk_valid = torch.ones((n_blk, b_size, b_size), dtype=torch.bool, device=x.device)
        valid = torch.cat([ctx_valid.expand(n_blk, b_size, m_ctx), blk_valid], dim=2)

        in_rel = (dist >= 0) & (dist < self.cfg.rel_extent)
        rel_idx = dist.clamp(0, self.cfg.rel_extent - 1)
        # MPS-safe relative bias lookup: avoid 4D expanded gather_backward assertion on MPSGraph
        # rel_proj_sel: [N_blk, B, M+B, d_rel] via embedding lookup on rel_logits_proj^T [rel_extent, d_rel]
        rel_emb = F.embedding(rel_idx, self.rel_logits_proj.t().float())  # [N_blk, B, M+B, d_rel]
        rel_bias = torch.einsum("nbhd,nbsd->nbhs", r.float(), rel_emb)
        rel_bias = torch.where(in_rel.unsqueeze(2), rel_bias, torch.zeros_like(rel_bias))

        scores = torch.einsum("nbhd,nshd->nhbs", q.float(), k_exp.float()) * self.scaling + rel_bias.permute(0, 2, 1, 3)
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        attn_w = torch.softmax(scores, dim=-1)
        out = torch.einsum("nhbs,nshd->nbhd", attn_w, v_exp.float())
        sink_gate = torch.sigmoid(lse.permute(0, 2, 1) - sinks).unsqueeze(-1)
        gated = (out * torch.sigmoid(gate.float()) * sink_gate).to(x.dtype)
        attn_out = self.wo_ud(gated.reshape(n_blk, b_size, -1))

        x = (x.float() + attn_out.float()).to(x.dtype)
        h_mlp = _rms_norm(x, self.post_attention_layernorm, eps)
        x = (x.float() + self.mlp(h_mlp).float()).to(x.dtype)
        h_out = _rms_norm(x, self.norm, eps)
        conf = self.conf_head(h_out).squeeze(-1)
        return h_out, conf, idx_scores

    @torch.no_grad()
    def propose_block(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        last_tap_state: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        ctx_positions: torch.Tensor,
        embed_weight: torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        temperature: float = 0.0,
    ) -> tuple[list[int], torch.Tensor]:
        device = lm_head_weight.device
        anchor_t = torch.tensor([anchor_token_id], device=device, dtype=torch.long)
        emb_row = F.embedding(torch.tensor([anchor_token_id], device=embed_weight.device, dtype=torch.long), embed_weight).to(device)
        anchor_emb = _rms_norm(emb_row, embed_norm_weight, self.cfg.rms_norm_eps)
        blk_pos = torch.arange(anchor_pos, anchor_pos + self.cfg.block_size, device=device, dtype=torch.long).unsqueeze(0)
        h_out, _, _ = self.forward_block_parallel(
            anchor_emb, last_tap_state, blk_pos, ctx_k, ctx_v, ctx_positions
        )
        h_slots = h_out[0, 1:, :]
        lm_w = lm_head_weight[: self.cfg.vocab_size]
        base_logits = F.linear(h_slots, lm_w)
        cap = self.cfg.final_logit_softcapping

        draft_ids: list[int] = []
        draft_probs = torch.empty((self.cfg.block_size - 1,), device=device, dtype=torch.float32)

        if self.markov_head is not None:
            if self.markov_head.fold_weight is None:
                self.markov_head.fold(lm_w)
            f_rnn = self.mix_taps(last_tap_state, 1, self.markov_head.dflare_norm)
            state = torch.zeros((1, self.markov_head.markov_rank), device=device, dtype=h_slots.dtype)
            prev = anchor_t
            if temperature <= 0.0:
                tok_ts: list[torch.Tensor] = []
                for k in range(self.cfg.block_size - 1):
                    state, bias = self.markov_head.step_folded_bias(state, prev, h_slots[k : k + 1], f_rnn)
                    prev = (base_logits[k] + bias[0]).argmax(dim=-1, keepdim=True)
                    tok_ts.append(prev)
                draft_ids = _readout_int_list(torch.cat(tok_ts, dim=0))
                draft_probs = torch.ones((self.cfg.block_size - 1,), device=device, dtype=torch.float32)
                return draft_ids, draft_probs
            for k in range(self.cfg.block_size - 1):
                state, bias = self.markov_head.step_folded_bias(state, prev, h_slots[k : k + 1], f_rnn)
                raw_lg = base_logits[k].float() + bias[0].float()
                lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
                pr = torch.softmax(lg / temperature, dim=-1)
                tok_k = int(torch.multinomial(pr, 1).item())
                draft_ids.append(tok_k)
                draft_probs[k] = pr[tok_k]
                prev = torch.tensor([tok_k], device=device, dtype=torch.long)
        else:
            if temperature <= 0.0:
                draft_ids = _readout_int_list(base_logits.argmax(dim=-1))
                draft_probs = torch.ones((self.cfg.block_size - 1,), device=device, dtype=torch.float32)
                return draft_ids, draft_probs
            for k in range(self.cfg.block_size - 1):
                raw_lg = base_logits[k].float()
                lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
                pr = torch.softmax(lg / temperature, dim=-1)
                tok_k = int(torch.multinomial(pr, 1).item())
                draft_ids.append(tok_k)
                draft_probs[k] = pr[tok_k]
        return draft_ids, draft_probs


class CompiledDFly2Drafter:
    """Compiled Metal 4 / SM120 batched drafter wrapper for `Inkling2DFly2Draft`.

    Routes batched drafting strictly through the compiled native Metal 4
    ``CompiledShapeFamily`` or SM120 compiled draft backend. Never silently falls
    back to eager PyTorch backbone/head execution; raises
    ``EagerPyTorchForbiddenError`` unless ``allow_eager_reference=True`` is
    explicitly enabled for unit tests.
    """

    def __init__(
        self,
        draft_module: Inkling2DFly2Draft,
        *,
        max_batch: int = 8,
        kv_policy: MixedKVPolicy | None = None,
        owner_graph: CompiledFXMetal | None = None,
        batch_family: CompiledShapeFamily | None = None,
        compiled_backbone: Any = None,
        compiled_sm120: Any = None,
        allow_eager_reference: bool = False,
    ) -> None:
        self.draft_module = draft_module
        self.cfg = draft_module.cfg
        self.max_batch = max(1, int(max_batch))
        self.kv_policy = kv_policy if kv_policy is not None else draft_module.kv_policy
        self.owner_graph = owner_graph
        self.batch_family = batch_family
        self.compiled_backbone = compiled_backbone
        self.compiled_sm120 = compiled_sm120
        self.allow_eager_reference = bool(allow_eager_reference)
        self.compiled_metal = batch_family is not None
        self.has_compiled_sm120 = compiled_sm120 is not None
        self.markov_on_metal = bool(self.compiled_metal and draft_module.markov_head is not None)

    @torch.no_grad()
    def propose_block(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        last_tap_state: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        ctx_positions: torch.Tensor,
        embed_weight: torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        temperature: float = 0.0,
        *,
        active_k: int | None = None,
        h_slots: torch.Tensor | None = None,
        f_rnn: torch.Tensor | None = None,
        allow_eager_reference: bool | None = None,
    ) -> tuple[list[int], torch.Tensor]:
        """Propose a single draft block via the compiled native Metal 4 / SM120 schedule."""
        toks_2d, probs_2d = self.propose_batched_blocks(
            [int(anchor_token_id)],
            [int(anchor_pos)],
            last_tap_state,
            ctx_k,
            ctx_v,
            ctx_positions,
            embed_weight,
            embed_norm_weight,
            lm_head_weight,
            active_k=active_k,
            temperatures=float(temperature),
            h_slots=h_slots,
            f_rnn=f_rnn,
            allow_eager_reference=allow_eager_reference,
        )
        return _readout_int_list(toks_2d[0]), probs_2d[0]

    def _run_compiled_backbone(
        self,
        anchor_token_ids: Sequence[int],
        anchor_positions: Sequence[int],
        tap_states_batch: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        ctx_positions: torch.Tensor,
        b_size: int,
        n_spec: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute a bound native compiled Metal/SM120 backbone for `(h_slots, f_rnn)`."""
        bb = self.compiled_backbone
        assert bb is not None
        if isinstance(bb, CompiledShapeFamily):
            if not (bb.min_size <= b_size <= bb.max_size):
                raise RuntimeError(
                    f"CompiledDFly2Drafter compiled_backbone batch_size={b_size} outside "
                    f"[{bb.min_size}, {bb.max_size}]; refusing silent eager fallback."
                )
            cg = bb.for_size(b_size)
        elif hasattr(bb, "state_view") and hasattr(bb, "run"):
            cg = bb
        elif callable(bb):
            res = bb(
                anchor_token_ids=anchor_token_ids,
                anchor_positions=anchor_positions,
                tap_states_batch=tap_states_batch,
                ctx_k=ctx_k,
                ctx_v=ctx_v,
                ctx_positions=ctx_positions,
            )
            if not (isinstance(res, tuple) and len(res) == 2):
                raise RuntimeError(
                    "CompiledDFly2Drafter.compiled_backbone callable must return (h_slots, f_rnn)"
                )
            return res[0], res[1]
        else:
            raise TypeError(
                f"Unsupported compiled_backbone type: {type(bb).__name__}"
            )

        meta = getattr(cg, "_state_meta", {})
        if "anchor_toks" in meta:
            cg.state_view("anchor_toks").copy_(
                torch.tensor([int(x) for x in anchor_token_ids], dtype=torch.int32)
            )
        if "anchor_positions" in meta:
            cg.state_view("anchor_positions").copy_(
                torch.tensor([int(p) for p in anchor_positions], dtype=torch.int32)
            )
        if "tap_states" in meta:
            cg.state_view("tap_states").copy_(
                tap_states_batch.to(device="cpu", dtype=cg.state_view("tap_states").dtype)
            )
        if "ctx_k" in meta:
            cg.state_view("ctx_k").copy_(
                ctx_k.to(device="cpu", dtype=cg.state_view("ctx_k").dtype)
            )
        if "ctx_v" in meta:
            cg.state_view("ctx_v").copy_(
                ctx_v.to(device="cpu", dtype=cg.state_view("ctx_v").dtype)
            )
        if "ctx_positions" in meta:
            cg.state_view("ctx_positions").copy_(
                ctx_positions.to(device="cpu", dtype=cg.state_view("ctx_positions").dtype)
            )
        cg.run(n_steps=1, warm_steps=0)
        outs = cg.output_views()
        if len(outs) < 2:
            raise RuntimeError(
                f"CompiledDFly2Drafter compiled_backbone must return at least 2 outputs "
                f"(h_slots, f_rnn), got {len(outs)}"
            )
        return (
            outs[0][: b_size * n_spec].reshape(b_size, n_spec, self.cfg.hidden_size),
            outs[1][:b_size].reshape(b_size, self.cfg.hidden_size),
        )

    @torch.no_grad()
    def propose_batched_blocks(
        self,
        anchor_token_ids: Sequence[int],
        anchor_positions: Sequence[int],
        tap_states_batch: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        ctx_positions: torch.Tensor,
        embed_weight: torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        active_k: int | None = None,
        temperatures: float | Sequence[float] | None = None,
        h_slots: torch.Tensor | None = None,
        f_rnn: torch.Tensor | None = None,
        allow_eager_reference: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propose draft blocks for `B >= 1` anchors via compiled Metal 4 / SM120 schedule.

        Fails closed with ``EagerPyTorchForbiddenError`` / ``RuntimeError`` instead
        of silently executing eager PyTorch backbone or unembed ops when compiled.
        """
        b_size = len(anchor_token_ids)
        n_spec = int(self.cfg.block_size) - 1
        k_run = n_spec if active_k is None else max(1, min(int(active_k), n_spec))
        if b_size == 0:
            return torch.empty((0, k_run), dtype=torch.int32), torch.empty((0, k_run), dtype=torch.float32)

        temps = _normalize_batch_temperatures(temperatures, b_size)
        uniform_temp = all(abs(t - temps[0]) < 1e-7 for t in temps)
        eff_allow_eager = (
            self.allow_eager_reference
            if allow_eager_reference is None
            else bool(allow_eager_reference)
        )

        # 1. Compiled SM120 batched draft backend (strict, zero silent eager fallback)
        if self.compiled_sm120 is not None:
            sm120 = self.compiled_sm120
            if hasattr(sm120, "propose_batched_blocks"):
                return sm120.propose_batched_blocks(
                    anchor_token_ids=anchor_token_ids,
                    anchor_positions=anchor_positions,
                    tap_states_batch=tap_states_batch,
                    ctx_k=ctx_k,
                    ctx_v=ctx_v,
                    ctx_positions=ctx_positions,
                    active_k=k_run,
                    temperatures=temps,
                )
            if callable(sm120):
                res = sm120(
                    torch.tensor([int(x) for x in anchor_token_ids], dtype=torch.int32),
                    torch.tensor([int(p) for p in anchor_positions], dtype=torch.int32),
                    tap_states_batch,
                    ctx_k,
                    ctx_v,
                    ctx_positions,
                )
                if isinstance(res, tuple) and len(res) >= 2:
                    return res[0][:b_size, :k_run].to(dtype=torch.int32), res[1][:b_size, :k_run].to(dtype=torch.float32)
            raise RuntimeError(
                "CompiledDFly2Drafter.compiled_sm120 does not expose a compatible "
                "batched proposal entrypoint; refusing silent eager fallback."
            )

        mod = self.draft_module

        # 2. Compiled Metal 4 batched shape-family schedule (strict, fail closed)
        if self.batch_family is not None:
            if mod.markov_head is None:
                raise RuntimeError(
                    "CompiledDFly2Drafter has compiled batch_family but draft_module.markov_head "
                    "is None; refusing silent eager PyTorch fallback."
                )
            if not uniform_temp:
                raise RuntimeError(
                    "CompiledDFly2Drafter.propose_batched_blocks requires uniform temperatures "
                    "when compiled_metal=True; refusing silent eager PyTorch fallback."
                )
            if not (self.batch_family.min_size <= b_size <= self.batch_family.max_size):
                raise RuntimeError(
                    f"CompiledDFly2Drafter batch_size={b_size} outside compiled Metal shape family "
                    f"[{self.batch_family.min_size}, {self.batch_family.max_size}]; "
                    "refusing silent eager PyTorch fallback."
                )

            if h_slots is not None and f_rnn is not None:
                h_slots_eff = h_slots
                f_rnn_eff = f_rnn
            elif self.compiled_backbone is not None:
                h_slots_eff, f_rnn_eff = self._run_compiled_backbone(
                    anchor_token_ids,
                    anchor_positions,
                    tap_states_batch,
                    ctx_k,
                    ctx_v,
                    ctx_positions,
                    b_size,
                    n_spec,
                )
            else:
                raise EagerPyTorchForbiddenError(
                    "CompiledDFly2Drafter.propose_batched_blocks has no compiled_backbone bound "
                    "and caller did not supply precomputed (h_slots, f_rnn). Refusing to run "
                    "eager PyTorch Inkling2DFly2Draft.forward_block_parallel under compiled_metal=True."
                )

            return _run_compiled_batch_head_family(
                self.batch_family,
                h_slots_eff,
                f_rnn_eff,
                anchor_token_ids,
                b_size=b_size,
                n_spec=n_spec,
                hidden_size=self.cfg.hidden_size,
                k_run=k_run,
                temp=temps[0],
            )

        # 3. No compiled backend active: fail closed unless explicitly opted in for unit tests
        if not eff_allow_eager:
            raise EagerPyTorchForbiddenError(
                "CompiledDFly2Drafter.propose_batched_blocks has no compiled Metal/SM120 "
                "backend active; refusing silent eager PyTorch execution. Compile with "
                "compile_inkling2_dfly2_drafter(...) or pass allow_eager_reference=True "
                "for unit tests only."
            )

        # Explicit unit-test eager reference path
        dev = lm_head_weight.device
        anc_t = torch.tensor([int(x) for x in anchor_token_ids], device=embed_weight.device, dtype=torch.long)
        emb_rows = F.embedding(anc_t, embed_weight).to(dev)
        anchor_embeds = _rms_norm(emb_rows, embed_norm_weight.to(dev), self.cfg.rms_norm_eps)
        taps_b = tap_states_batch.to(dev)
        if taps_b.ndim == 2:
            taps_b = taps_b.unsqueeze(0)
        blk_pos = torch.stack(
            [
                torch.arange(int(p), int(p) + self.cfg.block_size, device=dev, dtype=torch.long)
                for p in anchor_positions
            ],
            dim=0,
        )
        h_out, _, _ = mod.forward_block_parallel(
            anchor_embeds, taps_b, blk_pos, ctx_k.to(dev), ctx_v.to(dev), ctx_positions.to(dev)
        )
        v_sz = int(self.cfg.vocab_size)
        f_ref = (
            mod.mix_taps(taps_b, 1, mod.markov_head.dflare_norm)
            if mod.markov_head is not None
            else None
        )
        toks_out, probs_out, _ = _run_eager_batched_head_reference(
            h_out[:, 1:, :],
            anc_t,
            f_ref,
            lm_head_weight[:v_sz],
            mod.markov_head,
            v_sz=v_sz,
            k_run=k_run,
            cap=float(self.cfg.final_logit_softcapping),
            temps=temps,
        )
        return toks_out, probs_out

    def close(self) -> None:
        if self.batch_family is not None:
            self.batch_family.close()
        if self.owner_graph is not None:
            self.owner_graph.close()
        if self.compiled_backbone is not None and hasattr(self.compiled_backbone, "close"):
            self.compiled_backbone.close()


def compile_inkling2_dfly2_drafter(
    draft_module: Inkling2DFly2Draft,
    *,
    max_batch: int = 8,
    kv_policy: MixedKVPolicy | None = None,
    page_table_owner: Any = None,
    compile_metal: bool = True,
    lm_head_weight: torch.Tensor | None = None,
    target_bundle: dict[str, Any] | None = None,
    fold_int8: bool = True,
    node_arch: str | Any = "m5_ultra",
    max_avg_bpe: float | None = None,
    comm_id: str = "ink2_dfly2",
    wire_mode: str = "gather",
    lib_path: str | Path | None = None,
    compiled_backbone: Any = None,
    compiled_sm120: Any = None,
    allow_eager_reference: bool = False,
) -> CompiledDFly2Drafter:
    """Wrap `Inkling2DFly2Draft` with compiled Metal 4 `CompiledShapeFamily` or SM120 backend.

    Fails closed if native compilation fails unless ``allow_eager_reference=True``
    is explicitly passed for unit tests.
    """
    _ = max_avg_bpe
    eff_kv = (
        kv_policy
        if kv_policy is not None
        else (
            draft_module.kv_policy
            if draft_module.kv_policy is not None
            else (target_bundle.get("kv_policy") if isinstance(target_bundle, dict) else None)
        )
    )
    draft_module.kv_policy = eff_kv
    eff_pt_owner = (
        page_table_owner
        if page_table_owner is not None
        else (target_bundle.get("page_table_owner") if isinstance(target_bundle, dict) else None)
    )

    owner_graph: CompiledFXMetal | None = None
    batch_family: CompiledShapeFamily | None = None
    cfg = draft_module.cfg
    mh = draft_module.markov_head

    lm_src = lm_head_weight
    if lm_src is None and isinstance(target_bundle, dict) and target_bundle.get("decode") is not None:
        cg_dec = target_bundle["decode"]
        if "unembed_weight" in cg_dec._state_meta:
            lm_src = cg_dec.state_view("unembed_weight")

    if compile_metal and compiled_sm120 is None:
        if mh is None or lm_src is None:
            if not allow_eager_reference:
                raise RuntimeError(
                    "compile_inkling2_dfly2_drafter(compile_metal=True) requires both "
                    "draft_module.markov_head and lm_head_weight/target_bundle; refusing "
                    "silent uncompiled fallback (pass allow_eager_reference=True for unit tests)."
                )
        else:
            try:
                load_libmesh_graph(lib_path)
                n_spec = max(1, int(cfg.block_size) - 1)
                v_rows = int(lm_src.shape[0])
                mh.fold(lm_src.detach().cpu(), valid_vocab_size=min(cfg.vocab_size, v_rows))
                assert mh.fold_weight is not None and mh.fold_bias is not None

                owner_mod = _CompiledDSparkSymbolicBatchHeadStep(
                    cfg,  # type: ignore[arg-type]
                    n_spec=n_spec,
                    write_logits=False,
                    fold_int8=fold_int8,
                    return_top8_probs=True,
                    v_rows=v_rows,
                ).eval()
                with torch.no_grad():
                    rk = int(cfg.markov_rank)
                    owner_mod.unembed_weight.data.copy_(lm_src.detach().cpu().to(torch.bfloat16))
                    owner_mod.markov_w1.data.copy_(mh.markov_w1.weight.detach().cpu().to(torch.bfloat16))
                    rnn_w = mh.rnn_proj.weight.detach().cpu().to(torch.bfloat16)
                    rnn_b = mh.rnn_proj.bias.detach().cpu().to(torch.bfloat16)
                    owner_mod.rnn_w_step.data.copy_(rnn_w[:, : 2 * rk].contiguous())
                    owner_mod.rnn_w_ctx.data.copy_(rnn_w[:, 2 * rk :].contiguous())
                    owner_mod.rnn_b_rows.data.copy_(rnn_b.unsqueeze(0).expand(n_spec, -1).contiguous())
                    fw = mh.fold_weight.detach().cpu()
                    fb = mh.fold_bias.detach().cpu()
                    if owner_mod.fold_int8 and owner_mod.fold_scale is not None:
                        fw_f = fw.float()
                        sc = (fw_f.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
                        owner_mod.fold_weight.data.copy_(
                            torch.round(fw_f / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
                        )
                        owner_mod.fold_scale.data.copy_(sc)
                    else:
                        owner_mod.fold_weight.data.copy_(fw.to(torch.bfloat16))
                    owner_mod.fold_bias.data.copy_(fb.to(torch.bfloat16))

                owner_inputs = (
                    torch.zeros((n_spec, cfg.hidden_size), dtype=torch.bfloat16),
                    torch.zeros((n_spec, cfg.hidden_size), dtype=torch.bfloat16),
                    torch.zeros((1,), dtype=torch.int32),
                    torch.zeros((n_spec,), dtype=torch.int32),
                    torch.tensor([n_spec], dtype=torch.int32),
                    torch.zeros((1,), dtype=torch.float32),
                )
                ep_owner = torch.export.export(owner_mod, owner_inputs)
                owner_graph = compile_fx_to_metal(
                    ep_owner,
                    world_size=1,
                    rank=0,
                    comm_id=f"{comm_id}_owner",
                    wire_mode=wire_mode,
                    node_arch=node_arch,
                    lib_path=lib_path,
                    kv_policy=eff_kv,
                    shared_page_table_from=eff_pt_owner,
                )
                pt_for_fam = eff_pt_owner if eff_pt_owner is not None else owner_graph
                batch_family = compile_batched_mtp_shape_family(
                    cfg,  # type: ignore[arg-type]
                    owner_graph=owner_graph,
                    max_batch=max(2, int(max_batch)),
                    n_spec=n_spec,
                    write_logits=False,
                    fold_int8=fold_int8,
                    return_top8_probs=True,
                    kv_policy=eff_kv,
                    page_table_owner=pt_for_fam,
                    comm_id=f"{comm_id}_fam",
                    wire_mode=wire_mode,
                    lib_path=lib_path,
                )
            except (OSError, RuntimeError, ValueError, TypeError):
                if batch_family is not None:
                    batch_family.close()
                    batch_family = None
                if owner_graph is not None:
                    owner_graph.close()
                    owner_graph = None
                if not allow_eager_reference:
                    raise

    return CompiledDFly2Drafter(
        draft_module,
        max_batch=max_batch,
        kv_policy=eff_kv,
        owner_graph=owner_graph,
        batch_family=batch_family,
        compiled_backbone=compiled_backbone,
        compiled_sm120=compiled_sm120,
        allow_eager_reference=allow_eager_reference,
    )


@dataclass
class OnlineTrajectory:
    tokens: torch.Tensor  # [S] int64 CPU
    taps: torch.Tensor  # [S, n_taps, H] bf16 CPU
    ctx_k: torch.Tensor  # [S, H_kv, D] bf16 CPU
    ctx_v: torch.Tensor  # [S, H_kv, D] bf16 CPU
    topk_ids: torch.Tensor | None = None  # [S, K] int32 CPU
    topk_probs: torch.Tensor | None = None  # [S, K] bf16 CPU


class AsyncOnlineDFly2Trainer:
    """Asynchronous on-policy DFly2/KVShare online trainer with RAM trajectory ring & hot weight publish.

    Routes forward + backward + optimizer updates strictly through a compiled
    native draft training schedule (``CompiledFactorizedDraft`` single-CB Metal 4
    / AIR trainer or ``CompiledSM120DraftStep`` + ``SM120FusedMuonNS`` /
    ``SM120FusedAdamW`` on SM120). Fails closed with ``EagerPyTorchForbiddenError``
    if ``step_once()`` is invoked without a compiled trainer unless
    ``allow_eager_reference=True`` is explicitly enabled for unit tests.
    """

    def __init__(
        self,
        serving_draft: Inkling2DFly2Draft,
        embed_weight: torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        lr: float = 3e-3,
        anchors_per_seq: int = 8,
        max_ring_seqs: int = 64,
        publish_every: int = 4,
        markov_loss_weight: float = 0.5,
        conf_loss_weight: float = 0.02,
        idx_reg_weight: float = 1e-4,
        grad_clip: float = 1.0,
        device: str | torch.device | None = None,
        compiled_trainer: Any = None,
        backend: str = "auto",
        optimizer_kind: str = "adamw",
        allow_eager_reference: bool = False,
    ) -> None:
        self.serving_draft = serving_draft
        self.device = torch.device(device) if device is not None else lm_head_weight.device
        self._lr = float(lr)
        self.anchors_per_seq = anchors_per_seq
        self.publish_every = max(1, int(publish_every))
        self.markov_loss_weight = markov_loss_weight
        self.conf_loss_weight = conf_loss_weight
        self.idx_reg_weight = idx_reg_weight
        self.grad_clip = grad_clip
        self.compiled_trainer = compiled_trainer
        self.backend = str(backend).strip().lower()
        self.optimizer_kind = str(optimizer_kind).strip().lower()
        self.allow_eager_reference = bool(allow_eager_reference)
        self._native_optimizer: Any = None

        self.embed_w = embed_weight  # zero-copy CPU lookup
        if self.allow_eager_reference:
            self.embed_norm_w = embed_norm_weight.to(self.device)
            self.lm_w = lm_head_weight[: serving_draft.cfg.vocab_size].to(self.device)
            self.train_draft = Inkling2DFly2Draft(serving_draft.cfg).to(self.device).train()
            self.train_draft.load_state_dict(serving_draft.state_dict(), strict=True)
            for p in self.train_draft.parameters():
                p.requires_grad_(True)
            self.optimizer: Any = torch.optim.AdamW(
                self.train_draft.parameters(), lr=self._lr, weight_decay=0.01
            )
        else:
            # Never eagerly move weights onto MPS/CUDA or build eager torch.optim.AdamW
            # when running under EagerPyTorchGuardMode; native compiled trainers own state.
            self.embed_norm_w = embed_norm_weight
            self.lm_w = lm_head_weight[: serving_draft.cfg.vocab_size]
            self.train_draft = serving_draft
            self.optimizer = None

        self._ring: deque[OnlineTrajectory] = deque(maxlen=max_ring_seqs)
        self._ring_lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._mps_lock = threading.Lock()
        self._serving_want_mps = threading.Event()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self.steps_done = 0
        self.publishes_done = 0
        self.last_metrics: dict[str, float] = {}

    def push_trajectory(self, traj: OnlineTrajectory) -> None:
        if traj.tokens.shape[0] <= self.serving_draft.cfg.block_size + 1:
            return
        with self._ring_lock:
            self._ring.append(traj)

    def _step_compiled_native(
        self,
        traj: OnlineTrajectory,
        anchors: torch.Tensor,
        blk_pos: torch.Tensor,
    ) -> dict[str, float]:
        """Dispatch one forward+backward+optimizer step through a compiled native trainer."""
        tr = self.compiled_trainer
        assert tr is not None
        step_next = self.steps_done + 1
        seq_len = int(traj.tokens.shape[0])
        n_blk, b_size = int(blk_pos.shape[0]), int(blk_pos.shape[1])

        # 1. Single-CB Metal 4 / AIR CompiledFactorizedDraft (or custom .train_step backend)
        if hasattr(tr, "train_step") and hasattr(tr, "cfg"):
            tcfg = tr.cfg
            dcfg = self.serving_draft.cfg
            default_k_ctx = int(dcfg.local_window) + int(dcfg.bos_sink) + int(dcfg.sparse_far_k)
            k_ctx = int(getattr(tcfg, "k_ctx", min(seq_len, default_k_ctx)))
            ctx_end = min(seq_len, k_ctx)
            ctx_idx = torch.arange(ctx_end, dtype=torch.int32).unsqueeze(0).expand(n_blk, -1)
            if ctx_end < k_ctx:
                pad_i = torch.zeros((n_blk, k_ctx - ctx_end), dtype=torch.int32)
                ctx_idx = torch.cat([ctx_idx, pad_i], dim=-1)
            ctx_valid = (ctx_idx < anchors.unsqueeze(1).to(dtype=torch.int32)).to(dtype=torch.int32)
            draft_tok_ids = traj.tokens[blk_pos].to(dtype=torch.int32)
            cond_hidden = traj.taps[anchors, -1, :].to(dtype=torch.bfloat16)
            topk_ids = (
                traj.topk_ids[blk_pos[:, 1:] - 1].to(dtype=torch.int32)
                if traj.topk_ids is not None
                else traj.tokens[blk_pos[:, 1:]].unsqueeze(-1).to(dtype=torch.int32)
            )
            topk_probs = (
                traj.topk_probs[blk_pos[:, 1:]].to(dtype=torch.bfloat16)
                if traj.topk_probs is not None
                else torch.ones_like(topk_ids, dtype=torch.bfloat16)
            )
            row_weights = torch.full(
                (n_blk * max(1, b_size - 1),),
                1.0 / float(max(1, n_blk * max(1, b_size - 1))),
                dtype=torch.float32,
            )
            ce_val = tr.train_step(
                draft_tok_ids=draft_tok_ids,
                cond_hidden=cond_hidden,
                ctx_k=traj.ctx_k[:ctx_end],
                ctx_v=traj.ctx_v[:ctx_end],
                ctx_idx=ctx_idx,
                ctx_valid=ctx_valid,
                topk_ids=topk_ids,
                topk_probs=topk_probs,
                row_weights=row_weights,
                step_idx=step_next,
                lr=self._lr,
            )
            loss_val = float(ce_val)
            return {"base_ce_all": loss_val, "total_loss": loss_val}

        # 2. SM120 CompiledSM120DraftStep (chunked-CE + SM120FusedMuonNS / SM120FusedAdamW)
        if hasattr(tr, "train_loss_and_d_hidden"):
            from .sm120_backend import SM120FusedAdamW, SM120FusedMuonNS

            if self._native_optimizer is None and hasattr(tr, "backbone") and hasattr(tr.backbone, "parameters"):
                params = [p for p in tr.backbone.parameters() if p.requires_grad]
                if params:
                    if self.optimizer_kind == "muon":
                        self._native_optimizer = SM120FusedMuonNS(params, lr=self._lr)
                    else:
                        self._native_optimizer = SM120FusedAdamW(params, lr=self._lr)
            t_ids = (
                traj.topk_ids[blk_pos[:, 1:] - 1]
                if traj.topk_ids is not None
                else traj.tokens[blk_pos[:, 1:]].unsqueeze(-1)
            )
            t_pr = (
                traj.topk_probs[blk_pos[:, 1:] - 1]
                if traj.topk_probs is not None
                else torch.ones_like(t_ids, dtype=torch.bfloat16)
            )
            row_w = torch.full(
                (n_blk * max(1, b_size - 1),),
                1.0 / float(max(1, n_blk * max(1, b_size - 1))),
                dtype=torch.float32,
                device=t_ids.device,
            )
            tok_ce, _d_h = tr.train_step(
                traj.tokens[blk_pos],
                traj.taps[anchors],
                traj.ctx_k,
                traj.ctx_v,
                tids=t_ids,
                tprobs=t_pr,
                row_w=row_w,
            )
            if self._native_optimizer is not None:
                self._native_optimizer.step()
            loss_val = float(tok_ce.mean().detach().item())
            return {"base_ce_all": loss_val, "total_loss": loss_val}

        # 3. Generic native compiled trainer callable / .train_step(traj=..., ...)
        if hasattr(tr, "train_step"):
            res = tr.train_step(
                traj=traj, anchors=anchors, blk_pos=blk_pos, step_idx=step_next, lr=self._lr
            )
        elif callable(tr):
            res = tr(traj=traj, anchors=anchors, blk_pos=blk_pos, step_idx=step_next, lr=self._lr)
        else:
            raise TypeError(
                f"AsyncOnlineDFly2Trainer.compiled_trainer ({type(tr).__name__}) must implement "
                "train_step(...) or be callable."
            )
        if isinstance(res, dict):
            return {str(k): float(v) for k, v in res.items()}
        loss_val = float(res)
        return {"base_ce_all": loss_val, "total_loss": loss_val}

    def step_once(self) -> dict[str, float] | None:
        with self._ring_lock:
            if not self._ring:
                return None
            idx = int(torch.randint(0, len(self._ring), (1,)).item())
            traj = self._ring[idx]

        cfg = self.serving_draft.cfg
        b_size = cfg.block_size
        seq_len = int(traj.tokens.shape[0])
        max_anchor = seq_len - b_size
        if max_anchor <= 1:
            return None

        n_blk = min(self.anchors_per_seq, max_anchor)
        anchors = torch.randint(1, max_anchor + 1, (n_blk,), dtype=torch.long)
        offs = torch.arange(b_size, dtype=torch.long).unsqueeze(0)
        blk_pos = anchors.unsqueeze(1) + offs  # [N_blk, B]

        if self.compiled_trainer is not None:
            with self._mps_lock:
                metrics = self._step_compiled_native(traj, anchors, blk_pos)
            self.steps_done += 1
            metrics.setdefault("total_loss", metrics.get("base_ce_all", 0.0))
            metrics["step"] = float(self.steps_done)
            self.last_metrics = metrics
            if (self.steps_done % self.publish_every) == 0:
                self.publish_weights()
            return metrics

        if not self.allow_eager_reference:
            raise EagerPyTorchForbiddenError(
                "AsyncOnlineDFly2Trainer.step_once() refused uncompiled eager PyTorch training "
                "(F.linear / loss.backward() / torch.optim.AdamW). Supply a compiled native "
                "Metal/SM120 trainer via `compiled_trainer=...` (e.g. `CompiledFactorizedDraft` "
                "or `CompiledSM120DraftStep`), or pass `allow_eager_reference=True` for unit tests only."
            )

        with self._mps_lock:
            toks = traj.tokens.to(self.device)
            taps_all = traj.taps.to(self.device)
            ctx_k = traj.ctx_k.to(self.device)
            ctx_v = traj.ctx_v.to(self.device)
            ctx_pos = torch.arange(seq_len, device=self.device, dtype=torch.long)

            blk_pos_d = blk_pos.to(self.device)
            target_toks = toks[blk_pos_d]  # [N_blk, B]
            anc_ids_emb = traj.tokens[blk_pos[:, 0]].to(self.embed_w.device)
            anchor_emb = _rms_norm(
                F.embedding(anc_ids_emb, self.embed_w).to(self.device),
                self.embed_norm_w,
                cfg.rms_norm_eps,
            )
            tap_states = taps_all[anchors.to(self.device)]  # [N_blk, n_taps, H]

            t_ids = traj.topk_ids[blk_pos[:, 1:] - 1].to(self.device) if traj.topk_ids is not None else None
            t_pr = traj.topk_probs[blk_pos[:, 1:] - 1].to(self.device) if traj.topk_probs is not None else None

            self.optimizer.zero_grad(set_to_none=True)
            h_out, conf, idx_scores = self.train_draft.forward_block_parallel(
                anchor_emb, tap_states, blk_pos_d, ctx_k, ctx_v, ctx_pos
            )
            h_sup = h_out[:, 1:, :].reshape(n_blk * (b_size - 1), cfg.hidden_size)
            raw_lg = F.linear(h_sup.to(self.lm_w.dtype), self.lm_w).float()
            cap = cfg.final_logit_softcapping
            lg = cap * torch.tanh(raw_lg / cap) if cap > 0.0 else raw_lg
            log_p = F.log_softmax(lg, dim=-1)

            if t_ids is not None and t_pr is not None:
                ti = t_ids.reshape(-1, t_ids.shape[-1]).long()
                tp = t_pr.reshape(-1, t_pr.shape[-1]).float()
                tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                ce_per_tok = -(tp * torch.gather(log_p, 1, ti)).sum(dim=-1).view(n_blk, b_size - 1)
            else:
                ce_per_tok = F.nll_loss(log_p, target_toks[:, 1:].reshape(-1).long(), reduction="none").view(
                    n_blk, b_size - 1
                )

            loss = ce_per_tok.mean()
            metrics = {
                "base_ce0": float(ce_per_tok[:, 0].mean().detach().item()),
                "base_ce_all": float(loss.detach().item()),
            }

            if idx_scores is not None and self.idx_reg_weight > 0.0:
                loss = loss + self.idx_reg_weight * idx_scores.float().pow(2).mean()

            if self.train_draft.markov_head is not None and self.markov_loss_weight > 0.0:
                mh = self.train_draft.markov_head
                f_rnn = self.train_draft.mix_taps(tap_states, 1, mh.dflare_norm)
                state = torch.zeros((n_blk, mh.markov_rank), device=self.device, dtype=h_out.dtype)
                prev = target_toks[:, 0].long()
                m_losses = []
                for k in range(b_size - 1):
                    state, delta_h = mh.step_hidden_delta(state, prev, h_out[:, k + 1, :], f_rnn)
                    h_corr = (h_out[:, k + 1, :].float() + delta_h.float()).to(self.lm_w.dtype)
                    m_raw = F.linear(h_corr, self.lm_w).float()
                    m_lg = cap * torch.tanh(m_raw / cap) if cap > 0.0 else m_raw
                    m_lp = F.log_softmax(m_lg, dim=-1)
                    if t_ids is not None and t_pr is not None:
                        ti_k = t_ids[:, k, :].long()
                        tp_k = t_pr[:, k, :].float()
                        tp_k = tp_k / tp_k.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        m_ce = -(tp_k * torch.gather(m_lp, 1, ti_k)).sum(dim=-1).mean()
                    else:
                        m_ce = F.nll_loss(m_lp, target_toks[:, k + 1].long())
                    m_losses.append(m_ce)
                    prev = target_toks[:, k + 1].long()
                m_loss = torch.stack(m_losses).mean()
                loss = loss + self.markov_loss_weight * m_loss
                metrics["markov_ce"] = float(m_loss.detach().item())

            if self.conf_loss_weight > 0.0:
                with torch.no_grad():
                    pred = lg.argmax(dim=-1).view(n_blk, b_size - 1)
                    acc_tgt = (pred == target_toks[:, 1:]).float()
                bce = F.binary_cross_entropy_with_logits(conf[:, 1:].float(), acc_tgt)
                loss = loss + self.conf_loss_weight * bce

            loss.backward()
            if self.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self.train_draft.parameters(), self.grad_clip)
            self.optimizer.step()
            if self.device.type == "mps":
                torch.mps.synchronize()

        self.steps_done += 1
        metrics["total_loss"] = float(loss.detach().item())
        metrics["step"] = float(self.steps_done)
        self.last_metrics = metrics

        if (self.steps_done % self.publish_every) == 0:
            self.publish_weights()
        return metrics

    @torch.no_grad()
    def publish_weights(self) -> None:
        with self._mps_lock:
            if self.compiled_trainer is not None:
                with self._publish_lock:
                    if hasattr(self.compiled_trainer, "publish_weights"):
                        self.compiled_trainer.publish_weights(self.serving_draft)
                    elif hasattr(self.compiled_trainer, "state_view"):
                        sd = self.serving_draft.state_dict()
                        for name, dst in sd.items():
                            try:
                                src = self.compiled_trainer.state_view(name)
                            except (KeyError, AttributeError):
                                continue
                            if tuple(src.shape) == tuple(dst.shape):
                                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                    if self.serving_draft.markov_head is not None:
                        self.serving_draft.markov_head.invalidate_fold()
                    self.publishes_done += 1
                return
            snap = {k: v.detach().clone() for k, v in self.train_draft.state_dict().items()}
            with self._publish_lock:
                self.serving_draft.load_state_dict(snap, strict=True)
                if self.serving_draft.markov_head is not None:
                    self.serving_draft.markov_head.invalidate_fold()
                self.publishes_done += 1

    def _worker_loop(self) -> None:
        ensure_thread_eager_guard()
        while not self._stop_evt.is_set():
            if self._serving_want_mps.is_set():
                time.sleep(0.002)
                continue
            m = self.step_once()
            if m is None:
                time.sleep(0.01)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="dfly2-online-trainer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


class DistributedSpecCoord:
    """Zero-TCP /mesh0 one-sided paged-write broadcast for TP>1 speculative verify coordination."""

    _lib_cache: _C.CDLL | None = None

    @classmethod
    def _load_libmesh(cls) -> _C.CDLL:
        if cls._lib_cache is not None:
            return cls._lib_cache
        repo_root = Path(__file__).resolve().parents[2]
        candidates = (
            repo_root / "rdma" / "libmesh.dylib",
            repo_root / "rdma" / ".build" / "libmesh.dylib",
            Path("/usr/local/mesh/lib/libmesh.dylib"),
        )
        for p in candidates:
            if p.exists():
                lib = _C.CDLL(str(p))
                lib.mesh_coord_open.argtypes = [_C.c_void_p, _C.c_int, _C.c_int, _C.c_char_p, _C.c_uint32]
                lib.mesh_coord_open.restype = _C.c_void_p
                lib.mesh_coord_bcast_i32.argtypes = [_C.c_void_p, _C.POINTER(_C.c_int32), _C.c_int, _C.c_uint32]
                lib.mesh_coord_bcast_i32.restype = _C.c_int
                lib.mesh_coord_close.argtypes = [_C.c_void_p]
                lib.mesh_coord_close.restype = None
                cls._lib_cache = lib
                return lib
        raise FileNotFoundError("libmesh.dylib not found for /mesh0 DistributedSpecCoord")

    def __init__(self, rank: int, world_size: int, host: str, port: int) -> None:
        self.rank = rank
        self.world_size = world_size
        self._lib: _C.CDLL | None = None
        self._handle: int = 0
        if world_size <= 1:
            return
        self._lib = self._load_libmesh()
        comm_id = f"spec:{host}:{port}".encode("utf-8")
        h = self._lib.mesh_coord_open(None, int(rank), int(world_size), comm_id, 180000)
        if not h:
            raise OSError(f"mesh_coord_open(rank={rank}, world={world_size}, {comm_id!r}) failed over /mesh0")
        self._handle = int(h)

    def bcast_ints(self, vals: list[int] | None, count: int) -> list[int]:
        if self.world_size <= 1:
            assert vals is not None
            return vals
        if count <= 0:
            return []
        assert self._lib is not None and self._handle
        arr = (_C.c_int32 * count)()
        if self.rank == 0:
            assert vals is not None and len(vals) == count
            for i in range(count):
                arr[i] = int(vals[i])
        rc = int(self._lib.mesh_coord_bcast_i32(self._handle, arr, int(count), 60000))
        if rc != 0:
            raise OSError(f"mesh_coord_bcast_i32(rank={self.rank}, count={count}) failed: rc={rc}")
        return [int(arr[i]) for i in range(count)]

    def close(self) -> None:
        if self._lib is not None and self._handle:
            self._lib.mesh_coord_close(self._handle)
            self._handle = 0


class _MeshSpecBucketDesc(_C.Structure):
    _fields_ = [
        ("ver_len", _C.c_uint32),
        ("cg_ver", _C.c_void_p),
        ("buf_tok", _C.c_int32),
        ("buf_slot_mapping", _C.c_int32),
        ("buf_seq_lens", _C.c_int32),
        ("buf_q_positions", _C.c_int32),
        ("buf_tree_parent", _C.c_int32),
        ("buf_pos", _C.c_int32),
        ("buf_anchor_pos", _C.c_int32),
        ("buf_stats", _C.c_int32),
        ("buf_draft_probs", _C.c_int32),
        ("buf_temp", _C.c_int32),
        ("buf_out_acc_slots", _C.c_int32),
        ("buf_out_taps", _C.c_int32),
    ]


class _MeshSpecSessionCfg(_C.Structure):
    _fields_ = [
        ("cg_dec", _C.c_void_p),
        ("dec_buf_tok", _C.c_int32),
        ("dec_buf_slot_mapping", _C.c_int32),
        ("dec_buf_seq_lens", _C.c_int32),
        ("dec_buf_out_logits", _C.c_int32),
        ("dec_buf_out_taps", _C.c_int32),
        ("dec_buf_kv_pools", _C.c_int32),
        ("dec_buf_k_conv", _C.c_int32),
        ("dec_buf_v_conv", _C.c_int32),
        ("dec_buf_attn_conv", _C.c_int32),
        ("dec_buf_mlp_conv", _C.c_int32),
        ("num_buckets", _C.c_uint32),
        ("buckets", _MeshSpecBucketDesc * 4),
        ("cg_draft_ctx1", _C.c_void_p),
        ("ctx1_buf_taps", _C.c_int32),
        ("ctx1_buf_pos", _C.c_int32),
        ("ctx1_buf_f_rnn", _C.c_int32),
        ("cg_draft_ctxc", _C.c_void_p),
        ("ctxc_buf_taps", _C.c_int32),
        ("ctxc_buf_pos", _C.c_int32),
        ("ctxc_buf_f_rnn", _C.c_int32),
        ("draft_ctx_chunk", _C.c_uint32),
        ("draft_ctx_k_global", _C.c_int32),
        ("draft_ctx_v_global", _C.c_int32),
        ("draft_ctx_k_local", _C.c_int32),
        ("draft_ctx_v_local", _C.c_int32),
        ("cg_draft_blk", _C.c_void_p),
        ("blk_buf_anchor_tok", _C.c_int32),
        ("blk_buf_pos", _C.c_int32),
        ("blk_buf_kv_end_pos", _C.c_int32),
        ("blk_buf_f_rnn", _C.c_int32),
        ("blk_buf_active_k", _C.c_int32),
        ("blk_buf_temp", _C.c_int32),
        ("blk_buf_out_toks", _C.c_int32),
        ("blk_buf_out_top8", _C.c_int32),
        ("blk_buf_out_probs", _C.c_int32),
        ("draft_tree_lanes", _C.c_uint32),
        ("draft_k_max", _C.c_uint32),
        ("vocab_size", _C.c_uint32),
        ("hidden_size", _C.c_uint32),
        ("n_taps", _C.c_uint32),
        ("num_visits", _C.c_uint32),
        ("page_size", _C.c_uint32),
        ("n_kv_local", _C.c_uint32),
        ("head_dim", _C.c_uint32),
        ("max_seq_len", _C.c_uint32),
        ("ak_verify_ratio", _C.c_float * 4),
        ("ak_draft_base_ms", _C.c_float),
        ("ak_draft_step_ms", _C.c_float),
    ]


class _MeshSpecGenStats(_C.Structure):
    _fields_ = [
        ("num_generated", _C.c_uint32),
        ("verify_steps", _C.c_uint32),
        ("total_accepted", _C.c_uint32),
        ("tree_steps", _C.c_uint32),
        ("tree_branch_wins", _C.c_uint32),
        ("finish_reason", _C.c_uint32),
        ("prefill_ms", _C.c_double),
        ("decode_wall_ms", _C.c_double),
        ("draft_ms", _C.c_double),
        ("verify_ms", _C.c_double),
    ]


class Inkling2SpeculativeRunner:
    """Speculative decode runner pairing compiled Metal 4 Inkling-2 target + DSpark/DFly2 draft + mandatory Adaptive-K."""

    def __init__(
        self,
        bundle: dict[str, Any],
        draft: (
            Inkling2NativeDSparkDraft
            | Inkling2MTPDrafter
            | Inkling2DFly2Draft
            | CompiledDFly2Drafter
            | None
        ),
        *,
        draft_device: str | torch.device = "mps",
        online_trainer: AsyncOnlineDFly2Trainer | None = None,
        harvest_topk: int = 16,
        coord: DistributedSpecCoord | None = None,
    ) -> None:
        assert bundle.get("enable_draft_outputs"), "compile_inkling2_buckets must be called with enable_draft_outputs=True"
        assert bundle.get("verify") is not None or bundle.get("verify_buckets"), "bundle must include compiled verify bucket(s)"
        self.bundle = bundle
        self.cfg: Inkling2CompiledConfig = bundle["config"]
        self.coord = coord
        self.rank = coord.rank if coord is not None else int(bundle.get("rank", 0))
        self.world_size = coord.world_size if coord is not None else int(bundle.get("world_size", 1))
        self.draft = draft
        self.is_dfly2 = isinstance(draft, (Inkling2DFly2Draft, CompiledDFly2Drafter))
        self.is_compiled_mtp = isinstance(draft, Inkling2MTPDrafter)
        self.draft_device = (
            torch.device("cpu")
            if (self.is_compiled_mtp or isinstance(draft, CompiledDFly2Drafter))
            else torch.device(draft_device)
        )
        self.online_trainer = online_trainer if self.rank == 0 else None
        self.harvest_topk = harvest_topk
        self.n_taps = len(bundle["tap_visits"])
        self.n_kv_local = int(bundle["decode"]._state_meta["k_conv_states"][1][1]) // self.cfg.head_dim

        vb = dict(bundle.get("verify_buckets") or {})
        if not vb and bundle.get("verify") is not None:
            vb[int(bundle["verify_len"])] = bundle["verify"]
        self.verify_buckets: dict[int, CompiledFXMetal] = {int(k): v for k, v in sorted(vb.items())}
        self.sconv_commit_buckets: dict[int, CompiledFXMetal] = {
            int(k): v for k, v in (bundle.get("sconv_commit_buckets") or {}).items()
        }
        self.gpu_tau: bool = bool(bundle.get("gpu_tau", False))
        self.verify_in_cb: bool = bool(bundle.get("verify_in_cb", False))
        self.page_size: int = int(bundle.get("page_size", 16))
        self.verify_lens: tuple[int, ...] = tuple(sorted(self.verify_buckets.keys()))
        self.max_verify_len: int = max(self.verify_lens)
        init_tap_cap = max(
            int(bundle.get("max_seq_len") or getattr(draft, "max_seq", 2048)),
            64,
        )
        self._tap_ring: torch.Tensor | None = (
            self._empty_raw_bf16((self.n_taps, init_tap_cap, self.cfg.hidden_size))
            if (self.rank == 0 and self.is_compiled_mtp and self.online_trainer is None)
            else None
        )

        bw_model = MoEBandwidthModel.from_inkling2_config(
            self.cfg,
            tp_size=self.world_size,
            draft_cfg=(getattr(draft, "cfg", None) if draft is not None else None),
            draft_weight_codec=(str(getattr(draft, "weight_codec", "nvfp4")) if draft is not None else "nvfp4"),
        )
        self.adaptive_k = AdaptiveKController(
            self.verify_lens,
            bw_model,
            allow_ar_bypass=True,
        )

        self.embed_w: torch.Tensor | None = None
        self.embed_norm_w: torch.Tensor | None = None
        self.unembed_w: torch.Tensor | None = None
        if self.rank == 0:
            assert self.draft is not None, "rank 0 requires a draft module"
            cg_dec = bundle["decode"]
            self.embed_w = cg_dec.state_view("embed_tokens")  # zero-copy CPU lookup saves 1.85 GiB on Small
            self.embed_norm_w = (
                cg_dec.state_view("embed_norm_weight")
                if self.draft_device.type == "cpu"
                else cg_dec.state_view("embed_norm_weight").to(self.draft_device)
            )
            self.unembed_w = (
                cg_dec.state_view("unembed_weight")
                if self.draft_device.type == "cpu"
                else cg_dec.state_view("unembed_weight").to(self.draft_device)
            )
            if self.draft.markov_head is not None and self.draft.markov_head.fold_weight is None:
                self.draft.markov_head.fold(self.unembed_w[: self.cfg.vocab_size])

        # Create GIL-free native C++20/Metal/mesh0 speculative decode session (zero Python, zero TCP!)
        self._native_session: int | None = None
        self._native_lib: Any = None
        self._native_max_seq: int = int(bundle.get("max_seq_len", 512))
        if (
            self.verify_in_cb
            and self.online_trainer is None
            and self.gpu_tau
            and len(self.verify_buckets) <= 4
            and (
                self.rank > 0
                or (
                    self.is_compiled_mtp
                    and isinstance(self.draft, Inkling2MTPDrafter)
                    and self.draft.markov_on_metal
                    and self.draft.return_top8_probs
                    and len(self.draft.block_step._output_meta) > 3
                )
            )
        ):
            self._init_native_session(bw_model)

    @staticmethod
    def _load_inkling2_spec_lib() -> Any | None:
        env_p = os.environ.get("INKLING2_SPEC_LIB", "").strip()
        repo_root = Path(__file__).resolve().parents[2]
        cands = [
            Path(env_p) if env_p else None,
            repo_root.parent / "metal-microbench" / "server" / "libinkling2-spec.dylib",
            Path.home() / "metal-microbench" / "server" / "libinkling2-spec.dylib",
        ]
        for p in cands:
            if p is None or not p.is_file():
                continue
            try:
                lib = _C.CDLL(str(p))
            except OSError:
                continue
            if not hasattr(lib, "inkling2_spec_session_create"):
                continue
            lib.inkling2_spec_session_create.argtypes = [_C.c_void_p]
            lib.inkling2_spec_session_create.restype = _C.c_void_p
            lib.inkling2_spec_session_generate.argtypes = [
                _C.c_void_p,
                _C.POINTER(_C.c_int32),
                _C.c_uint32,
                _C.c_uint32,
                _C.c_float,
                _C.c_int32,
                _C.c_uint32,
                _C.POINTER(_C.c_int32),
                _C.c_uint32,
                _C.POINTER(_C.c_int32),
                _C.c_void_p,
            ]
            lib.inkling2_spec_session_generate.restype = _C.c_int
            lib.inkling2_spec_session_destroy.argtypes = [_C.c_void_p]
            lib.inkling2_spec_session_destroy.restype = None
            return lib
        return None

    def _init_native_session(self, bw_model: MoEBandwidthModel) -> None:
        cg_dec = self.bundle["decode"]
        if "local_slot_mapping" in cg_dec._state_meta:
            return
        lib = self._load_inkling2_spec_lib()
        if lib is None:
            return

        def _sbid(cg: CompiledFXMetal, nm: str) -> int:
            return int(cg._state_meta[nm][0]) if nm in cg._state_meta else -1

        def _obid(cg: CompiledFXMetal, idx: int) -> int:
            return int(cg._output_meta[idx][1]) if idx < len(cg._output_meta) else -1

        cfg_s = _MeshSpecSessionCfg()
        cfg_s.cg_dec = cg_dec._handle
        cfg_s.dec_buf_tok = _sbid(cg_dec, "tok")
        cfg_s.dec_buf_slot_mapping = _sbid(cg_dec, "slot_mapping")
        cfg_s.dec_buf_seq_lens = _sbid(cg_dec, "seq_lens")
        cfg_s.dec_buf_out_logits = _obid(cg_dec, 0)
        cfg_s.dec_buf_out_taps = _obid(cg_dec, 1)
        cfg_s.dec_buf_kv_pools = _sbid(cg_dec, "kv_pools")
        cfg_s.dec_buf_k_conv = _sbid(cg_dec, "k_conv_states")
        cfg_s.dec_buf_v_conv = _sbid(cg_dec, "v_conv_states")
        cfg_s.dec_buf_attn_conv = _sbid(cg_dec, "attn_conv_states")
        cfg_s.dec_buf_mlp_conv = _sbid(cg_dec, "mlp_conv_states")

        cfg_s.num_buckets = len(self.verify_lens)
        for bi, vl in enumerate(self.verify_lens[:4]):
            cg_v = self.verify_buckets[vl]
            bk = cfg_s.buckets[bi]
            bk.ver_len = int(vl)
            bk.cg_ver = cg_v._handle
            bk.buf_tok = _sbid(cg_v, "tok")
            bk.buf_slot_mapping = _sbid(cg_v, "slot_mapping")
            bk.buf_seq_lens = _sbid(cg_v, "seq_lens")
            bk.buf_q_positions = _sbid(cg_v, "q_positions")
            bk.buf_tree_parent = _sbid(cg_v, "tree_parent")
            bk.buf_pos = _sbid(cg_v, "pos_buf")
            bk.buf_anchor_pos = _sbid(cg_v, "anchor_pos_buf")
            bk.buf_stats = _sbid(cg_v, "stats_buf")
            bk.buf_draft_probs = _sbid(cg_v, "draft_probs")
            bk.buf_temp = _sbid(cg_v, "temp_buf")
            bk.buf_out_acc_slots = _obid(cg_v, 1)
            bk.buf_out_taps = _obid(cg_v, 2)
            cfg_s.ak_verify_ratio[bi] = float(bw_model.verify_cost_ratio(int(vl)))

        if self.rank == 0 and isinstance(self.draft, Inkling2MTPDrafter):
            c1 = self.draft.ctx_step
            cc = self.draft.ctx_chunk_step
            bl = self.draft.block_step
            cfg_s.cg_draft_ctx1 = c1._handle
            cfg_s.ctx1_buf_taps = _sbid(c1, "tap_states")
            cfg_s.ctx1_buf_pos = _sbid(c1, "ctx_pos")
            cfg_s.ctx1_buf_f_rnn = _obid(c1, 0)
            cfg_s.draft_ctx_k_global = _sbid(c1, "k_caches")
            cfg_s.draft_ctx_v_global = _sbid(c1, "v_caches")
            cfg_s.draft_ctx_k_local = _sbid(c1, "k_local_caches")
            cfg_s.draft_ctx_v_local = _sbid(c1, "v_local_caches")
            if cc is not None:
                cfg_s.cg_draft_ctxc = cc._handle
                cfg_s.ctxc_buf_taps = _sbid(cc, "tap_states")
                cfg_s.ctxc_buf_pos = _sbid(cc, "ctx_pos")
                cfg_s.ctxc_buf_f_rnn = _obid(cc, 0)
                cfg_s.draft_ctx_chunk = int(self.draft.ctx_chunk)
            cfg_s.cg_draft_blk = bl._handle
            cfg_s.blk_buf_anchor_tok = _sbid(bl, "anchor_tok")
            cfg_s.blk_buf_pos = _sbid(bl, "pos")
            cfg_s.blk_buf_kv_end_pos = _sbid(bl, "kv_end_pos")
            cfg_s.blk_buf_f_rnn = _sbid(bl, "f_rnn")
            cfg_s.blk_buf_active_k = _sbid(bl, "active_k")
            cfg_s.blk_buf_temp = _sbid(bl, "temp_buf")
            cfg_s.blk_buf_out_toks = _obid(bl, 0)
            cfg_s.blk_buf_out_top8 = _obid(bl, 1)
            cfg_s.blk_buf_out_probs = _obid(bl, 3)
            cfg_s.draft_tree_lanes = int(self.draft.tree_lanes)
            cfg_s.draft_k_max = int(self.draft.eff_block_size - 1)
            self._native_max_seq = min(self._native_max_seq, int(self.draft.max_seq))

        cfg_s.vocab_size = int(self.cfg.vocab_size)
        cfg_s.hidden_size = int(self.cfg.hidden_size)
        cfg_s.n_taps = int(self.n_taps)
        cfg_s.num_visits = int(self.cfg.num_layer_visits)
        cfg_s.page_size = int(self.page_size)
        cfg_s.n_kv_local = int(self.n_kv_local)
        cfg_s.head_dim = int(self.cfg.head_dim)
        cfg_s.max_seq_len = int(self._native_max_seq)
        cfg_s.ak_draft_base_ms = 2.0
        cfg_s.ak_draft_step_ms = 0.22

        sess = lib.inkling2_spec_session_create(_C.byref(cfg_s))
        if sess:
            self._native_session = int(sess)
            self._native_lib = lib

    def _local_slots(self, positions: list[int]) -> list[int]:
        ps = int(self.bundle.get("page_size", 16))
        mlp = int(self.bundle.get("max_local_pages", 0))
        if mlp > 0:
            cap = mlp * ps
            return [int(p) % cap for p in positions]
        return [int(p) for p in positions]

    def _max_safe_local_step(self) -> int | None:
        from .inkling2_compiled import _max_safe_local_step

        return _max_safe_local_step(self.bundle)

    @staticmethod
    def _clone_raw_no_bf16(t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).contiguous().clone().view(torch.bfloat16)
        return t.clone()

    @staticmethod
    def _cat_raw_no_bf16(ts: list[torch.Tensor], dim: int = 0) -> torch.Tensor:
        if ts and ts[0].dtype == torch.bfloat16:
            return torch.cat([x.view(torch.uint16).contiguous() for x in ts], dim=dim).contiguous().view(torch.bfloat16)
        return torch.cat(ts, dim=dim).contiguous()

    @staticmethod
    def _index_raw_no_bf16(t: torch.Tensor, indices: list[int]) -> torch.Tensor:
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16)[indices].view(torch.bfloat16)
        return t[indices]

    @staticmethod
    def _empty_raw_bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.uint16).view(torch.bfloat16)

    def _get_logits_sampler(self) -> Any:
        sampler = getattr(self, "_logits_sampler", None)
        if sampler is None:
            from .agcache_compiled import CompiledLogitsStatsSampler

            sampler = CompiledLogitsStatsSampler(
                vocab_size=int(self.cfg.vocab_size),
                comm_prefix="inkling2_spec_sampler",
            )
            self._logits_sampler = sampler
        return sampler

    def _harvest_topk_compiled(
        self,
        logits: torch.Tensor,
        *,
        row_indices: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Collect top-k token IDs and normalized top-k probabilities via compiled Metal 4 sampler.

        Accepts optional `row_indices` so callers never slice/gather CPU BF16 logits before dispatch.
        """
        lg2 = logits.unsqueeze(0) if logits.ndim == 1 else logits
        b = int(lg2.shape[0])
        k_req = max(1, min(64, int(self.harvest_topk), int(self.cfg.vocab_size)))
        _, _, t_ids, t_lps = self._get_logits_sampler().run_batch(
            lg2,
            temperatures=[0.0] * b,
            top_k=k_req,
        )
        assert t_ids is not None and t_lps is not None
        sel = list(range(b)) if row_indices is None else [int(i) for i in row_indices]
        sel_ids = [t_ids[i] for i in sel]
        probs_rows: list[list[float]] = []
        for i in sel:
            lps = t_lps[i]
            m_lp = max(lps) if lps else 0.0
            exps = [math.exp(x - m_lp) for x in lps]
            s_e = sum(exps) or 1.0
            probs_rows.append([v / s_e for v in exps])
        return (
            torch.tensor(sel_ids, dtype=torch.int32),
            torch.tensor(probs_rows, dtype=torch.float32),
        )

    def close(self) -> None:
        sampler = getattr(self, "_logits_sampler", None)
        if sampler is not None:
            try:
                sampler.close()
            except Exception:
                pass
            self._logits_sampler = None
        if self._native_session is not None and self._native_lib is not None:
            self._native_lib.inkling2_spec_session_destroy(_C.c_void_p(self._native_session))
            self._native_session = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_tap_ring_capacity(self, required_len: int) -> None:
        if self._tap_ring is None:
            return
        cur_cap = int(self._tap_ring.shape[1])
        if required_len <= cur_cap:
            return
        new_cap = max(int(required_len), cur_cap * 2)
        if self._tap_ring.dtype == torch.bfloat16:
            grown = self._empty_raw_bf16((self.n_taps, new_cap, self.cfg.hidden_size))
            grown.view(torch.uint16)[:, :cur_cap, :].copy_(self._tap_ring.view(torch.uint16))
        else:
            grown = torch.empty(
                (self.n_taps, new_cap, self.cfg.hidden_size),
                dtype=self._tap_ring.dtype,
            )
            grown[:, :cur_cap, :].copy_(self._tap_ring)
        self._tap_ring = grown

    def _unpack_outputs(
        self, outs: list[torch.Tensor], t_len: int, has_sconv: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        # Zero-copy view for logits (consumed before next bucket run; avoids CPU BF16 allocation!)
        logits = outs[0][:, : self.cfg.vocab_size]
        # taps_cat: [n_taps * t_len, D] -> [t_len, n_taps, D] via raw uint16 view (zero CPU BF16 alloc!)
        taps = self._clone_raw_no_bf16(outs[1].view(self.n_taps, t_len, self.cfg.hidden_size).transpose(0, 1))
        kv_k = self._clone_raw_no_bf16(outs[2].view(t_len, self.n_kv_local, self.cfg.head_dim))
        kv_v = self._clone_raw_no_bf16(outs[3].view(t_len, self.n_kv_local, self.cfg.head_dim))
        sconv_ins = (
            [self._clone_raw_no_bf16(outs[4]), self._clone_raw_no_bf16(outs[5]), self._clone_raw_no_bf16(outs[6]), self._clone_raw_no_bf16(outs[7])]
            if has_sconv
            else None
        )
        return logits, taps, kv_k, kv_v, sconv_ins

    def _run_prefill_with_taps(
        self, prompt_ids: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        cg_pre = self.bundle.get("prefill")
        cg_dec = self.bundle["decode"]
        p_chunk = int(self.bundle.get("prefill_chunk", 1))
        pos = 0
        idx = 0
        total_ms = 0.0
        taps_list: list[torch.Tensor] = []
        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        last_logits: torch.Tensor | None = None

        prefill_family = self.bundle.get("prefill_family")
        max_safe = self._max_safe_local_step()
        use_ring = self._tap_ring is not None
        while idx < len(prompt_ids):
            rem = len(prompt_ids) - idx
            fam_cap = (
                min(prefill_family.max_size, max_safe)
                if (prefill_family is not None and max_safe is not None)
                else (prefill_family.max_size if prefill_family is not None else 1)
            )
            if prefill_family is not None and rem > 1 and fam_cap > 1:
                step_len = min(rem, fam_cap)
                cg_p = prefill_family.for_size(step_len)
                chunk = prompt_ids[idx : idx + step_len]
                positions = list(range(pos, pos + step_len))
                cg_p.state_view("tok").copy_(torch.tensor(chunk, dtype=torch.int32))
                cg_p.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
                if "local_slot_mapping" in cg_p._state_meta:
                    cg_p.state_view("local_slot_mapping").copy_(
                        torch.tensor(self._local_slots(positions), dtype=torch.int64)
                    )
                cg_p.state_view("seq_lens").fill_(pos + step_len)
                if not self.gpu_tau and "tau" in cg_p._state_meta:
                    cg_p.state_view("tau").copy_(compute_tau(self.cfg, positions))
                ms, _, _ = cg_p.run(n_steps=1, warm_steps=0)
                if use_ring:
                    self._ensure_tap_ring_capacity(pos + step_len)
                    assert self._tap_ring is not None
                    pouts = cg_p.output_views()
                    last_logits = pouts[0][0, : self.cfg.vocab_size]
                    self._tap_ring[:, pos : pos + step_len, :].copy_(
                        pouts[1].view(self.n_taps, step_len, self.cfg.hidden_size)
                    )
                else:
                    lg, tp, kk, vv, _ = self._unpack_outputs(cg_p.output_views(), step_len, has_sconv=False)
                    last_logits = lg[0]
                    taps_list.append(tp)
                    k_list.append(kk)
                    v_list.append(vv)
                total_ms += ms
                pos += step_len
                idx += step_len
            elif cg_pre is not None and p_chunk > 1 and rem >= p_chunk and (max_safe is None or p_chunk <= max_safe):
                chunk = prompt_ids[idx : idx + p_chunk]
                positions = list(range(pos, pos + p_chunk))
                cg_pre.state_view("tok").copy_(torch.tensor(chunk, dtype=torch.int32))
                cg_pre.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
                if "local_slot_mapping" in cg_pre._state_meta:
                    cg_pre.state_view("local_slot_mapping").copy_(
                        torch.tensor(self._local_slots(positions), dtype=torch.int64)
                    )
                cg_pre.state_view("seq_lens").fill_(pos + p_chunk)
                if not self.gpu_tau:
                    cg_pre.state_view("tau").copy_(compute_tau(self.cfg, positions))
                ms, _, _ = cg_pre.run(n_steps=1, warm_steps=0)
                if use_ring:
                    self._ensure_tap_ring_capacity(pos + p_chunk)
                    assert self._tap_ring is not None
                    pouts = cg_pre.output_views()
                    last_logits = pouts[0][0, : self.cfg.vocab_size]
                    self._tap_ring[:, pos : pos + p_chunk, :].copy_(
                        pouts[1].view(self.n_taps, p_chunk, self.cfg.hidden_size)
                    )
                else:
                    lg, tp, kk, vv, _ = self._unpack_outputs(cg_pre.output_views(), p_chunk, has_sconv=False)
                    last_logits = lg[0]
                    taps_list.append(tp)
                    k_list.append(kk)
                    v_list.append(vv)
                total_ms += ms
                pos += p_chunk
                idx += p_chunk
            else:
                tok_i = int(prompt_ids[idx])
                cg_dec.state_view("tok").fill_(tok_i)
                cg_dec.state_view("slot_mapping").fill_(pos)
                if "local_slot_mapping" in cg_dec._state_meta:
                    cg_dec.state_view("local_slot_mapping").fill_(self._local_slots([pos])[0])
                cg_dec.state_view("seq_lens").fill_(pos + 1)
                if not self.gpu_tau:
                    cg_dec.state_view("tau").copy_(compute_tau(self.cfg, [pos]))
                ms, _, _ = cg_dec.run(n_steps=1, warm_steps=0)
                if use_ring:
                    self._ensure_tap_ring_capacity(pos + 1)
                    assert self._tap_ring is not None
                    douts = cg_dec.output_views()
                    last_logits = douts[0][0, : self.cfg.vocab_size]
                    self._tap_ring[:, pos : pos + 1, :].copy_(
                        douts[1].view(self.n_taps, 1, self.cfg.hidden_size)
                    )
                else:
                    lg, tp, kk, vv, _ = self._unpack_outputs(cg_dec.output_views(), 1, has_sconv=False)
                    last_logits = lg[0]
                    taps_list.append(tp)
                    k_list.append(kk)
                    v_list.append(vv)
                total_ms += ms
                pos += 1
                idx += 1

        assert last_logits is not None
        if use_ring:
            assert self._tap_ring is not None
            return (
                last_logits,
                self._tap_ring[:, :pos, :],
                self._empty_raw_bf16((0,)),
                self._empty_raw_bf16((0,)),
                total_ms,
            )
        return (
            last_logits,
            self._cat_raw_no_bf16(taps_list, dim=0),
            self._cat_raw_no_bf16(k_list, dim=0),
            self._cat_raw_no_bf16(v_list, dim=0),
            total_ms,
        )

    @staticmethod
    def _build_concentration_tree(
        anchor_tok: int,
        tree_toks: torch.Tensor,
        tree_top8: torch.Tensor,
        tree_probs: torch.Tensor,
        target_len: int,
        *,
        branch_p1_thresh: float = 0.85,
        branch_p2_min: float = 0.08,
    ) -> tuple[list[int], list[int], list[int], int, int, list[float]] | None:
        """Select optimal concentration-guided k-branch tree fitting inside `verify_{target_len}`."""
        b_lanes, k_steps = int(tree_toks.shape[0]), int(tree_toks.shape[1])
        if target_len < 4 or b_lanes < 2 or k_steps < 2:
            return None
        p0 = tree_probs[0, 0]
        p1_0 = float(p0[0].item())
        p2_0 = float(p0[1].item())
        if p1_0 >= branch_p1_thresh or p2_0 < branch_p2_min:
            return None

        import heapq

        toks = [int(anchor_tok)]
        parents = [-1]
        depths = [0]
        probs = [1.0]
        # Candidate heap: (-cum_prob, depth, tie_id, tok_id, parent_slot, lane, step_idx)
        heap: list[tuple[float, int, int, int, int, int, int]] = []
        tie = 0
        seen_children: dict[int, set[int]] = {0: set()}

        def _push_cand(cum_p: float, depth: int, tok_id: int, p_slot: int, lane: int, step_idx: int) -> None:
            nonlocal tie
            if tok_id < 0 or cum_p <= 1e-4:
                return
            sc = seen_children.setdefault(p_slot, set())
            if tok_id in sc:
                return
            sc.add(tok_id)
            tie += 1
            heapq.heappush(heap, (-cum_p, depth, tie, tok_id, p_slot, lane, step_idx))

        # Seed depth-1 candidates from step 0 across top-3 ranks (matching lanes 0, 1, 2!)
        for r in range(min(3, b_lanes)):
            tk = int(tree_top8[0, 0, r].item())
            pr = float(tree_probs[0, 0, r].item())
            _push_cand(pr, 1, tk, 0, r, 0)
        # Also allow rank-3 leaf if bimodal/flat
        if float(tree_probs[0, 0, 3].item()) >= 0.08:
            _push_cand(float(tree_probs[0, 0, 3].item()), 1, int(tree_top8[0, 0, 3].item()), 0, -1, 0)

        while len(toks) < target_len and heap:
            neg_cp, dp, _, tk, p_slot, lane, st_i = heapq.heappop(heap)
            cur_slot = len(toks)
            cum_p = -neg_cp
            toks.append(tk)
            parents.append(p_slot)
            depths.append(dp)
            probs.append(cum_p)
            nxt_s = st_i + 1
            if lane >= 0 and nxt_s < k_steps:
                # Primary continuation along `lane`
                nxt_tk0 = int(tree_top8[lane, nxt_s, 0].item())
                nxt_p0 = float(tree_probs[lane, nxt_s, 0].item())
                _push_cand(cum_p * nxt_p0, dp + 1, nxt_tk0, cur_slot, lane, nxt_s)
                # Secondary leaf fork at next depth when uncertain
                nxt_p1 = float(tree_probs[lane, nxt_s, 1].item())
                if nxt_p1 >= 0.15:
                    nxt_tk1 = int(tree_top8[lane, nxt_s, 1].item())
                    _push_cand(cum_p * nxt_p1, dp + 1, nxt_tk1, cur_slot, -1, nxt_s)

        if len(toks) < target_len:
            return None
        # Check if tree actually branched (otherwise linear causal mask is faster!)
        if all(parents[i] == i - 1 for i in range(1, target_len)):
            return None

        mask_u64 = 0
        for q in range(target_len):
            cur = q
            while cur >= 0:
                mask_u64 |= 1 << (q * 8 + cur)
                cur = parents[cur]
        mask_lo = mask_u64 & 0xFFFFFFFF
        mask_hi = (mask_u64 >> 32) & 0xFFFFFFFF
        return toks, parents, depths, mask_lo, mask_hi, probs[1:]

    def _compact_kv_tree_slots(self, pos: int, acc_slots: list[int]) -> None:
        """Compact non-contiguous accepted tree KV slots `[pos + s_k]` down to contiguous `[pos + k]`."""
        if all(s == k for k, s in enumerate(acc_slots)):
            return
        cg_dec = self.bundle["decode"]
        if bool(self.bundle.get("swa_split_kv", False)) or "local_kv_pools" in getattr(cg_dec, "_state_meta", {}):
            raise RuntimeError("Tree-verify KV compaction is disabled for swa_split_kv bundles")
        kv_pools = cg_dec.state_view("kv_pools")  # [num_visits, 2 * max_pages * page_bytes_per_side]
        ps = self.page_size
        n_kv = self.n_kv_local
        stride_slot = self.cfg.head_dim * 2
        page_bytes = ps * n_kv * stride_slot
        side_bytes = kv_pools.shape[1] // 2
        for k in range(1, len(acc_slots)):
            s = acc_slots[k]
            if s == k:
                continue
            src_t = pos + s
            dst_t = pos + k
            sp, ss = src_t // ps, src_t % ps
            dp, ds = dst_t // ps, dst_t % ps
            for side_off in (0, side_bytes):
                for h in range(n_kv):
                    src_off = side_off + sp * page_bytes + (h * ps + ss) * stride_slot
                    dst_off = side_off + dp * page_bytes + (h * ps + ds) * stride_slot
                    kv_pools[:, dst_off : dst_off + stride_slot].copy_(
                        kv_pools[:, src_off : src_off + stride_slot]
                    )

    @staticmethod
    def _rollback_sconv(
        cg_dec,
        pre_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        sconv_ins: list[torch.Tensor],
        accepted_draft: int,
        verify_len: int,
        n_visits: int,
    ) -> None:
        names = ("k_conv_states", "v_conv_states", "attn_conv_states", "mlp_conv_states")
        a0 = accepted_draft + 1
        a1 = accepted_draft + 4
        for nm, pre, xin in zip(names, pre_states, sconv_ins):
            dim = pre.shape[1]
            # xin: [n_visits * verify_len, dim] -> [n_visits, dim, verify_len]
            x_seq = xin.view(n_visits, verify_len, dim).transpose(1, 2)
            hist = Inkling2SpeculativeRunner._cat_raw_no_bf16([pre, x_seq], dim=2)  # [n_visits, dim, 3 + verify_len]
            dst_sv = cg_dec.state_view(nm)
            if dst_sv.dtype == torch.bfloat16:
                dst_sv.view(torch.uint16).copy_(hist[:, :, a0:a1].view(torch.uint16).contiguous())
            else:
                dst_sv.copy_(hist[:, :, a0:a1].contiguous())

    @torch.no_grad()
    def stream_generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        eos_token_ids: set[int] | tuple[int, ...] | None = None,
        fixed_k: int | None = None,
        enable_tree_spec: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream compiled Metal 4 Inkling-2 speculative decoding with mandatory Adaptive-K."""
        reset_inkling2_state(self.bundle)
        cg_dec = self.bundle["decode"]
        max_ver_len = self.max_verify_len
        n_visits = self.cfg.num_layer_visits
        eos_set = set(int(x) for x in eos_token_ids) if eos_token_ids else set()

        # All ranks run prefill in lockstep over /mesh0
        lg0, pre_taps, pre_k, pre_v, prefill_ms = self._run_prefill_with_taps(prompt_ids)

        if self.rank > 0:
            assert self.coord is not None
            total_verify_ms = 0.0
            verify_steps = 0
            t_gen0 = time.perf_counter()
            hdr_len = 7 + 4 * max_ver_len
            while True:
                hdr = self.coord.bcast_ints(None, hdr_len)
                done, pos, step_ver_len, step_flags, mask_lo_i32, mask_hi_i32, temp_i32 = hdr[:7]
                if done:
                    break
                use_in_cb_r = bool(step_flags & 1)
                is_tree_r = bool(step_flags & 2)
                off_h = 7
                block_toks = hdr[off_h : off_h + step_ver_len]
                off_h += max_ver_len
                tree_parent_r = hdr[off_h : off_h + step_ver_len]
                off_h += max_ver_len
                tree_depths_r = hdr[off_h : off_h + step_ver_len]
                off_h += max_ver_len
                dprob_bits_r = hdr[off_h : off_h + step_ver_len]
                if step_ver_len <= 1:
                    cg_dec.state_view("tok").fill_(int(block_toks[0]))
                    cg_dec.state_view("slot_mapping").fill_(pos)
                    if "local_slot_mapping" in cg_dec._state_meta:
                        cg_dec.state_view("local_slot_mapping").fill_(self._local_slots([pos])[0])
                    cg_dec.state_view("seq_lens").fill_(pos + 1)
                    if not self.gpu_tau:
                        cg_dec.state_view("tau").copy_(compute_tau(self.cfg, [pos]))
                    ms_v, _, _ = cg_dec.run(n_steps=1, warm_steps=0)
                    total_verify_ms += ms_v
                    verify_steps += 1
                    continue
                cg_ver = self.verify_buckets[step_ver_len]
                cg_cm = self.sconv_commit_buckets.get(step_ver_len)
                pre_sconv = (
                    None
                    if (use_in_cb_r or cg_cm is not None)
                    else (
                        self._clone_raw_no_bf16(cg_dec.state_view("k_conv_states")),
                        self._clone_raw_no_bf16(cg_dec.state_view("v_conv_states")),
                        self._clone_raw_no_bf16(cg_dec.state_view("attn_conv_states")),
                        self._clone_raw_no_bf16(cg_dec.state_view("mlp_conv_states")),
                    )
                )
                positions = list(range(pos, pos + step_ver_len))
                cg_ver.state_view("tok").copy_(torch.tensor(block_toks, dtype=torch.int32))
                cg_ver.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
                if "local_slot_mapping" in cg_ver._state_meta:
                    cg_ver.state_view("local_slot_mapping").copy_(
                        torch.tensor(self._local_slots(positions), dtype=torch.int64)
                    )
                cg_ver.state_view("seq_lens").fill_(pos + step_ver_len)
                if "q_positions" in cg_ver._state_meta:
                    qp_r = cg_ver.state_view("q_positions")
                    if is_tree_r:
                        qp_r[:step_ver_len].copy_(torch.tensor([pos + d for d in tree_depths_r], dtype=torch.int32))
                        qp_r[step_ver_len] = int(mask_lo_i32)
                        qp_r[step_ver_len + 1] = int(mask_hi_i32)
                    else:
                        qp_r[:step_ver_len].copy_(torch.tensor(positions, dtype=torch.int32))
                        qp_r[step_ver_len] = 0
                        qp_r[step_ver_len + 1] = 0
                if "tree_parent" in cg_ver._state_meta:
                    tp_r = cg_ver.state_view("tree_parent")
                    if is_tree_r:
                        tp_r.copy_(torch.tensor(tree_parent_r, dtype=torch.int32))
                    else:
                        tp_r.copy_(torch.arange(-1, step_ver_len - 1, dtype=torch.int32))
                if not self.gpu_tau:
                    tau_pos_r = [pos + d for d in tree_depths_r] if is_tree_r else positions
                    cg_ver.state_view("tau").copy_(compute_tau(self.cfg, tau_pos_r))
                if use_in_cb_r:
                    cg_ver.state_view("pos_buf").fill_(int(pos))
                    cg_ver.state_view("anchor_pos_buf").fill_(int(pos))
                    if "temp_buf" in cg_ver._state_meta:
                        temp_r = struct.unpack("!f", struct.pack("!i", int(temp_i32)))[0]
                        cg_ver.state_view("temp_buf").fill_(float(max(0.0, temp_r)))
                    if "draft_probs" in cg_ver._state_meta:
                        dp_r = cg_ver.state_view("draft_probs")
                        dp_vals = [struct.unpack("!f", struct.pack("!i", int(b)))[0] for b in dprob_bits_r]
                        dp_r.fill_(1.0)
                        n_dp = min(int(dp_r.numel()), len(dp_vals))
                        if n_dp > 0:
                            dp_r[:n_dp].copy_(torch.tensor(dp_vals[:n_dp], dtype=torch.float32))
                    ms_v, _, _ = cg_ver.run(n_steps=1, warm_steps=0)
                    total_verify_ms += ms_v
                    verify_steps += 1
                    if is_tree_r:
                        st_row_r = cg_ver.state_view("stats_buf")[0]
                        acc_r = int(st_row_r[0].item())
                        ver_outs_r = cg_ver.output_views()
                        acc_slots_r = [int(ver_outs_r[1][j].item()) for j in range(acc_r + 1)]
                        if any(s != j for j, s in enumerate(acc_slots_r)):
                            self._compact_kv_tree_slots(pos, acc_slots_r)
                else:
                    ms_v, _, _ = cg_ver.run(n_steps=1, warm_steps=0)
                    total_verify_ms += ms_v
                    verify_steps += 1
                    acc_msg = self.coord.bcast_ints(None, 1 + max_ver_len)
                    accepted = acc_msg[0]
                    acc_slots_r = acc_msg[1 : 1 + accepted + 1]
                    if is_tree_r and any(s != j for j, s in enumerate(acc_slots_r)):
                        self._compact_kv_tree_slots(pos, acc_slots_r)
                    if is_tree_r or accepted < step_ver_len - 1:
                        if cg_cm is not None:
                            ctrl_t = torch.tensor(
                                [
                                    acc_slots_r[accepted - 2] if accepted >= 2 else (accepted - 2),
                                    acc_slots_r[accepted - 1] if accepted >= 1 else (accepted - 1),
                                    acc_slots_r[accepted],
                                ],
                                dtype=torch.int32,
                            )
                            if "ctrl_buf" in cg_cm._state_meta:
                                cg_cm.state_view("ctrl_buf").copy_(ctrl_t)
                            else:
                                cg_cm.state_view("accept_buf").fill_(int(accepted))
                            cg_cm.run(n_steps=1, warm_steps=0)
                        else:
                            assert pre_sconv is not None
                            _, _, _, _, sconv_ins = self._unpack_outputs(cg_ver.output_views(), step_ver_len, has_sconv=True)
                            assert sconv_ins is not None
                            self._rollback_sconv(cg_dec, pre_sconv, sconv_ins, accepted, step_ver_len, n_visits)
            wall_ms = (time.perf_counter() - t_gen0) * 1000.0
            yield {
                "new_tokens": [],
                "tokens": [],
                "prefill_ms": prefill_ms,
                "decode_wall_ms": wall_ms,
                "draft_ms": 0.0,
                "verify_ms": total_verify_ms,
                "verify_steps": verify_steps,
                "mean_accept_tau": 0.0,
                "tokens_per_step": 0.0,
                "tok_per_s": 0.0,
                "finished": True,
                "finish_reason": "stop",
                "adaptive_k": None,
            }
            return

        assert self.draft is not None
        assert self.embed_w is not None and self.embed_norm_w is not None and self.unembed_w is not None
        lock_ctx = self.online_trainer._mps_lock if self.online_trainer is not None else None
        self.adaptive_k.reset_sequence(keep_latency_calibration=True)

        first_tok = int(self._get_logits_sampler().sample_one(lg0, float(temperature))[0])

        # Track context KV / harvest trajectories only when online_trainer is active
        all_toks = list(prompt_ids) if self.online_trainer is not None else []
        all_taps = [pre_taps] if self.online_trainer is not None else []
        all_k = [pre_k] if self.online_trainer is not None else []
        all_v = [pre_v] if self.online_trainer is not None else []
        all_topk_ids: list[torch.Tensor] = []
        all_topk_probs: list[torch.Tensor] = []
        if self.online_trainer is not None:
            k_h = max(1, min(64, int(self.harvest_topk), int(self.cfg.vocab_size)))
            all_topk_ids = [torch.zeros((len(prompt_ids), k_h), dtype=torch.int32)]
            all_topk_probs = [torch.zeros((len(prompt_ids), k_h), dtype=torch.float32)]
            ti0, tp0 = self._harvest_topk_compiled(lg0)
            all_topk_ids[0][-1] = ti0[0]
            all_topk_probs[0][-1] = tp0[0]

        if lock_ctx is not None:
            assert self.online_trainer is not None
            self.online_trainer._serving_want_mps.set()
            lock_ctx.acquire()
        try:
            if self.is_compiled_mtp:
                assert isinstance(self.draft, Inkling2MTPDrafter)
                self.draft.reset_cache()
                self.draft.append_context(
                    pre_taps,
                    start_pos=0,
                    layout=("nth" if self._tap_ring is not None else "tnh"),
                )
                ctx_k_dev = None
                ctx_v_dev = None
            elif not self.is_dfly2:
                assert isinstance(self.draft, Inkling2NativeDSparkDraft)
                self.draft.reset_cache()
                self.draft.append_context(
                    pre_taps.to(self.draft_device),
                    torch.arange(len(prompt_ids), device=self.draft_device, dtype=torch.long),
                )
                ctx_k_dev = None
                ctx_v_dev = None
            else:
                ctx_k_dev = pre_k.to(self.draft_device)
                ctx_v_dev = pre_v.to(self.draft_device)
            last_tap = (
                self._empty_raw_bf16((0,))
                if self._tap_ring is not None
                else pre_taps[-1:].to(self.draft_device)
            )
            if self.draft_device.type == "mps":
                torch.mps.synchronize()
        finally:
            if lock_ctx is not None:
                lock_ctx.release()
                assert self.online_trainer is not None
                self.online_trainer._serving_want_mps.clear()

        generated = [first_tok]
        anchor_tok = first_tok
        pos = len(prompt_ids)
        hdr_len = 7 + 4 * max_ver_len

        total_draft_ms = 0.0
        total_verify_ms = 0.0
        total_accepted = 0
        verify_steps = 0
        tree_steps = 0
        tree_branch_wins = 0
        t_gen0 = time.perf_counter()

        hit_eos = first_tok in eos_set
        if hit_eos or len(generated) >= max_new_tokens:
            if self.coord is not None and self.world_size > 1:
                self.coord.bcast_ints([1] + [0] * (hdr_len - 1), hdr_len)
            wall_ms = (time.perf_counter() - t_gen0) * 1000.0
            yield {
                "new_tokens": [first_tok],
                "tokens": generated[:max_new_tokens],
                "prefill_ms": prefill_ms,
                "decode_wall_ms": wall_ms,
                "draft_ms": 0.0,
                "verify_ms": 0.0,
                "verify_steps": 0,
                "mean_accept_tau": 0.0,
                "tokens_per_step": 1.0,
                "tok_per_s": len(generated) / max(wall_ms / 1000.0, 1e-6),
                "step_k_draft": 0,
                "step_k_verify": 0,
                "step_accepted": 0,
                "finished": True,
                "finish_reason": "stop" if hit_eos else "length",
                "adaptive_k": self.adaptive_k.snapshot(),
            }
            return

        yield {
            "new_tokens": [first_tok],
            "tokens": list(generated),
            "prefill_ms": prefill_ms,
            "decode_wall_ms": 0.0,
            "draft_ms": 0.0,
            "verify_ms": 0.0,
            "verify_steps": 0,
            "mean_accept_tau": 0.0,
            "tokens_per_step": 1.0,
            "tok_per_s": 0.0,
            "step_k_draft": 0,
            "step_k_verify": 0,
            "step_accepted": 0,
            "finished": False,
            "finish_reason": None,
            "adaptive_k": self.adaptive_k.snapshot(),
        }

        pending_taps: list[torch.Tensor] = []
        pending_start_pos: int | None = None
        pending_end_pos: int = 0
        use_tap_ring = self._tap_ring is not None

        while len(generated) < max_new_tokens and not hit_eos:
            rem = max_new_tokens - len(generated)
            if fixed_k is not None:
                fk = int(fixed_k)
                if fk <= 0:
                    k_draft = 0
                else:
                    k_draft = fk if (fk + 1) in self.verify_buckets else (max_ver_len - 1)
            else:
                k_draft = self.adaptive_k.choose_draft_k(rem)
            # Positive-temperature decoding uses the exact compiled M=1 AR bucket + CompiledLogitsStatsSampler
            # so the sampled distribution matches target softmax(logits / T) without single-token residual bias.
            if temperature > 0.0:
                k_draft = 0
            max_safe_v = self._max_safe_local_step()
            if max_safe_v is not None and (k_draft + 1) > max_safe_v:
                valid_ks = [vl - 1 for vl in self.verify_lens if vl <= max_safe_v]
                k_draft = max(valid_ks) if valid_ks else 0

            # 1. Stage 1: flush any deferred AR taps in one batched ctx_chunk pass & draft `k_draft` tokens
            step_draft_ms = 0.0
            draft_ids: list[int] = []
            draft_probs = torch.empty((0,), dtype=torch.float32)
            draft_confs: list[float] | None = None

            if k_draft > 0:
                td0 = time.perf_counter()
                if lock_ctx is not None:
                    assert self.online_trainer is not None
                    self.online_trainer._serving_want_mps.set()
                    lock_ctx.acquire()
                try:
                    if use_tap_ring and pending_start_pos is not None and pending_end_pos > pending_start_pos:
                        assert self._tap_ring is not None and isinstance(self.draft, Inkling2MTPDrafter)
                        self.draft.append_context(
                            self._tap_ring[:, pending_start_pos:pending_end_pos, :],
                            start_pos=pending_start_pos,
                            layout="nth",
                        )
                        pending_start_pos = None
                        pending_end_pos = 0
                    elif pending_taps:
                        flush_taps = self._cat_raw_no_bf16(pending_taps, dim=0)
                        assert pending_start_pos is not None
                        if self.is_compiled_mtp:
                            assert isinstance(self.draft, Inkling2MTPDrafter)
                            self.draft.append_context(flush_taps, start_pos=pending_start_pos, layout="tnh")
                        elif not self.is_dfly2:
                            assert isinstance(self.draft, Inkling2NativeDSparkDraft)
                            self.draft.append_context(
                                flush_taps.to(self.draft_device),
                                torch.arange(
                                    pending_start_pos,
                                    pending_start_pos + flush_taps.shape[0],
                                    device=self.draft_device,
                                    dtype=torch.long,
                                ),
                            )
                        last_tap = flush_taps[-1:].to(self.draft_device)
                        pending_taps.clear()
                        pending_start_pos = None

                    td_prop = time.perf_counter()
                    tree_toks_t: torch.Tensor | None = None
                    tree_top8_t: torch.Tensor | None = None
                    tree_probs_t: torch.Tensor | None = None
                    if self.is_compiled_mtp:
                        assert isinstance(self.draft, Inkling2MTPDrafter)
                        if self.draft.markov_on_metal and (
                            temperature <= 0.0 or "temp_buf" in self.draft.block_step._state_meta
                        ):
                            if enable_tree_spec and temperature <= 0.0 and self.draft.tree_lanes >= 2:
                                tree_toks_t, tree_top8_t, tree_probs_t = self.draft.propose_block_tree(
                                    anchor_tok, pos, active_k=k_draft, temperature=temperature
                                )
                                draft_ids = _readout_int_list(tree_toks_t[0, :k_draft])
                                draft_confs = _readout_float_list(tree_probs_t[0, :k_draft, 0])
                                draft_probs = torch.ones((len(draft_ids),), dtype=torch.float32)
                            else:
                                draft_ids, draft_confs = self.draft.propose_block_adaptive(
                                    anchor_tok, pos, active_k=k_draft, temperature=temperature
                                )
                                draft_probs = (
                                    torch.tensor(draft_confs, dtype=torch.float32)
                                    if temperature > 0.0
                                    else torch.ones((len(draft_ids),), dtype=torch.float32)
                                )
                        else:
                            draft_ids, draft_probs = self.draft.propose_block(
                                anchor_tok, pos, num_tokens=k_draft, temperature=temperature
                            )
                            draft_confs = _readout_float_list(draft_probs)
                    elif self.is_dfly2:
                        assert isinstance(self.draft, (Inkling2DFly2Draft, CompiledDFly2Drafter))
                        assert ctx_k_dev is not None and ctx_v_dev is not None
                        ctx_pos = torch.arange(ctx_k_dev.shape[0], device=self.draft_device, dtype=torch.long)
                        draft_ids, draft_probs = self.draft.propose_block(
                            anchor_tok,
                            pos,
                            last_tap,
                            ctx_k_dev,
                            ctx_v_dev,
                            ctx_pos,
                            self.embed_w,
                            self.embed_norm_w,
                            self.unembed_w,
                            temperature=temperature,
                        )
                        draft_ids = draft_ids[:k_draft]
                        draft_probs = draft_probs[:k_draft]
                        draft_confs = _readout_float_list(draft_probs)
                    else:
                        assert isinstance(self.draft, Inkling2NativeDSparkDraft)
                        draft_ids, draft_probs = self.draft.propose_block(
                            anchor_tok,
                            pos,
                            last_tap,
                            self.embed_w,
                            self.embed_norm_w,
                            self.unembed_w,
                            temperature=temperature,
                        )
                        draft_ids = draft_ids[:k_draft]
                        draft_probs = draft_probs[:k_draft]
                        draft_confs = _readout_float_list(draft_probs)
                finally:
                    if self.draft_device.type == "mps":
                        torch.mps.synchronize()
                    if lock_ctx is not None:
                        lock_ctx.release()
                        assert self.online_trainer is not None
                        self.online_trainer._serving_want_mps.clear()
                step_draft_ms = (time.perf_counter() - td_prop) * 1000.0
                total_draft_ms += (time.perf_counter() - td0) * 1000.0

            # 2. Stage 2: concentration-selected k-branch tree OR linear confidence-gated verify bucket
            is_tree_step = False
            tree_parent_list: list[int] | None = None
            tree_depths_list: list[int] | None = None
            tree_mask_lo = 0
            tree_mask_hi = 0
            if (
                enable_tree_spec
                and not bool(self.bundle.get("swa_split_kv", False) or "local_kv_pools" in cg_dec._state_meta)
                and temperature <= 0.0
                and k_draft >= 2
                and tree_toks_t is not None
                and tree_top8_t is not None
                and tree_probs_t is not None
                and rem >= 2
            ):
                p1_0 = float(tree_probs_t[0, 0, 0].item())
                p2_0 = float(tree_probs_t[0, 0, 1].item())
                if p1_0 < 0.85 and p2_0 >= 0.08:
                    # Pick largest affordable tree bucket (prefer 5 for moderate uncertainty, 8 for flat/bimodal)
                    if (p1_0 + p2_0) < 0.88 and 8 in self.verify_buckets and k_draft >= 3:
                        cand_vl = 8
                    elif 5 in self.verify_buckets:
                        cand_vl = 5
                    else:
                        cand_vl = max_ver_len
                    tree_spec = self._build_concentration_tree(
                        anchor_tok, tree_toks_t, tree_top8_t, tree_probs_t, target_len=cand_vl
                    )
                    if tree_spec is not None:
                        block_toks, tree_parent_list, tree_depths_list, tree_mask_lo, tree_mask_hi, _ = tree_spec
                        step_ver_len = len(block_toks)
                        k_verify = step_ver_len - 1
                        is_tree_step = True
                        tree_steps += 1

            if not is_tree_step:
                if fixed_k is not None:
                    k_verify = k_draft
                else:
                    k_verify = self.adaptive_k.choose_verify_k(k_draft, draft_confs, rem)
                step_ver_len = 1 if k_verify <= 0 else (k_verify + 1)
                block_toks = [anchor_tok] + (draft_ids[:k_verify] if k_verify > 0 else [])

            step_use_in_cb = (
                step_ver_len > 1
                and ("stats_buf" in self.verify_buckets[step_ver_len]._state_meta)
                and (self.online_trainer is None)
            )
            if self.coord is not None and self.world_size > 1:
                step_flags = (1 if step_use_in_cb else 0) | (2 if is_tree_step else 0)
                mask_lo_i32 = int(tree_mask_lo if tree_mask_lo < 0x80000000 else tree_mask_lo - 0x100000000)
                mask_hi_i32 = int(tree_mask_hi if tree_mask_hi < 0x80000000 else tree_mask_hi - 0x100000000)
                temp_i32 = struct.unpack("!i", struct.pack("!f", float(max(0.0, temperature))))[0]
                tok_pad = block_toks + [0] * (max_ver_len - step_ver_len)
                if is_tree_step and tree_parent_list is not None and tree_depths_list is not None:
                    tp_pad = tree_parent_list + [0] * (max_ver_len - step_ver_len)
                    td_pad = tree_depths_list + [0] * (max_ver_len - step_ver_len)
                else:
                    tp_pad = list(range(-1, step_ver_len - 1)) + [0] * (max_ver_len - step_ver_len)
                    td_pad = list(range(step_ver_len)) + [0] * (max_ver_len - step_ver_len)
                dp_vals_0 = [1.0] * max_ver_len
                if draft_probs.numel() > 0:
                    for j_dp in range(min(max_ver_len, int(draft_probs.numel()))):
                        dp_vals_0[j_dp] = float(draft_probs[j_dp].item())
                dp_bits_0 = [struct.unpack("!i", struct.pack("!f", v))[0] for v in dp_vals_0]
                self.coord.bcast_ints(
                    [0, pos, step_ver_len, step_flags, mask_lo_i32, mask_hi_i32, temp_i32]
                    + tok_pad
                    + tp_pad
                    + td_pad
                    + dp_bits_0,
                    hdr_len,
                )

            ver_taps_nth: torch.Tensor | None = None
            ver_taps: torch.Tensor | None = None
            acc_slots: list[int] = [0]
            acc_toks_step: list[int] = []
            if step_ver_len <= 1:
                # Direct M=1 AR decode bucket (zero extra MoE experts, zero sconv rollback, zero draft ctx call!)
                cg_dec.state_view("tok").fill_(int(anchor_tok))
                cg_dec.state_view("slot_mapping").fill_(pos)
                if "local_slot_mapping" in cg_dec._state_meta:
                    cg_dec.state_view("local_slot_mapping").fill_(self._local_slots([pos])[0])
                cg_dec.state_view("seq_lens").fill_(pos + 1)
                if not self.gpu_tau:
                    cg_dec.state_view("tau").copy_(compute_tau(self.cfg, [pos]))
                ms_v, _, _ = cg_dec.run(n_steps=1, warm_steps=0)
                total_verify_ms += ms_v
                verify_steps += 1
                dec_outs = cg_dec.output_views()
                lg_view = dec_outs[0][0, : self.cfg.vocab_size]
                accepted = 0
                bonus_tok = int(self._get_logits_sampler().sample_one(lg_view, float(temperature))[0])
                ver_logits = lg_view.unsqueeze(0)
                if use_tap_ring:
                    ver_taps_nth = dec_outs[1].view(self.n_taps, 1, self.cfg.hidden_size)
                else:
                    ver_taps = self._clone_raw_no_bf16(
                        dec_outs[1].view(self.n_taps, 1, self.cfg.hidden_size).transpose(0, 1)
                    )
                if self.online_trainer is not None or self.is_dfly2:
                    ver_k = self._clone_raw_no_bf16(dec_outs[2].view(1, self.n_kv_local, self.cfg.head_dim))
                    ver_v = self._clone_raw_no_bf16(dec_outs[3].view(1, self.n_kv_local, self.cfg.head_dim))
                else:
                    ver_k = self._empty_raw_bf16((0,))
                    ver_v = self._empty_raw_bf16((0,))
            else:
                cg_ver = self.verify_buckets[step_ver_len]
                cg_cm = self.sconv_commit_buckets.get(step_ver_len)
                use_in_cb = ("stats_buf" in cg_ver._state_meta) and (self.online_trainer is None)
                pre_sconv = (
                    None
                    if (use_in_cb or cg_cm is not None)
                    else (
                        self._clone_raw_no_bf16(cg_dec.state_view("k_conv_states")),
                        self._clone_raw_no_bf16(cg_dec.state_view("v_conv_states")),
                        self._clone_raw_no_bf16(cg_dec.state_view("attn_conv_states")),
                        self._clone_raw_no_bf16(cg_dec.state_view("mlp_conv_states")),
                    )
                )
                positions = list(range(pos, pos + step_ver_len))
                cg_ver.state_view("tok").copy_(torch.tensor(block_toks, dtype=torch.int32))
                cg_ver.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
                if "local_slot_mapping" in cg_ver._state_meta:
                    cg_ver.state_view("local_slot_mapping").copy_(
                        torch.tensor(self._local_slots(positions), dtype=torch.int64)
                    )
                cg_ver.state_view("seq_lens").fill_(pos + step_ver_len)
                if not self.gpu_tau:
                    tau_pos = [pos + d for d in tree_depths_list] if is_tree_step and tree_depths_list is not None else positions
                    cg_ver.state_view("tau").copy_(compute_tau(self.cfg, tau_pos))
                if "q_positions" in cg_ver._state_meta:
                    qp_v = cg_ver.state_view("q_positions")
                    if is_tree_step and tree_depths_list is not None:
                        qp_v[:step_ver_len].copy_(torch.tensor([pos + d for d in tree_depths_list], dtype=torch.int32))
                        qp_v[step_ver_len] = int(tree_mask_lo if tree_mask_lo < 0x80000000 else tree_mask_lo - 0x100000000)
                        qp_v[step_ver_len + 1] = int(tree_mask_hi if tree_mask_hi < 0x80000000 else tree_mask_hi - 0x100000000)
                    else:
                        qp_v[:step_ver_len].copy_(torch.tensor(positions, dtype=torch.int32))
                        qp_v[step_ver_len] = 0
                        qp_v[step_ver_len + 1] = 0
                if "tree_parent" in cg_ver._state_meta:
                    tp_v = cg_ver.state_view("tree_parent")
                    if is_tree_step and tree_parent_list is not None:
                        tp_v.copy_(torch.tensor(tree_parent_list, dtype=torch.int32))
                    else:
                        tp_v.copy_(torch.arange(-1, step_ver_len - 1, dtype=torch.int32))

                if use_in_cb:
                    cg_ver.state_view("pos_buf").fill_(int(pos))
                    cg_ver.state_view("anchor_pos_buf").fill_(int(pos))
                    if "temp_buf" in cg_ver._state_meta:
                        cg_ver.state_view("temp_buf").fill_(float(max(0.0, temperature)))
                    if "draft_probs" in cg_ver._state_meta:
                        dp_v = cg_ver.state_view("draft_probs")
                        dp_v.fill_(1.0)
                        if draft_probs.numel() > 0:
                            n_dp = min(int(dp_v.numel()), int(draft_probs.numel()))
                            dp_v[:n_dp].copy_(draft_probs[:n_dp])
                    ms_v, _, _ = cg_ver.run(n_steps=1, warm_steps=0)
                    total_verify_ms += ms_v
                    verify_steps += 1
                    st_row = cg_ver.state_view("stats_buf")[0]
                    accepted = int(st_row[0].item())
                    bonus_tok = int(st_row[1].item())
                    ver_outs = cg_ver.output_views()
                    acc_slots = [int(ver_outs[1][j].item()) for j in range(accepted + 1)]
                    acc_toks_step = [block_toks[s] for s in acc_slots[1:]]
                    if is_tree_step and any(s != j for j, s in enumerate(acc_slots)):
                        tree_branch_wins += 1
                        self._compact_kv_tree_slots(pos, acc_slots)
                    if use_tap_ring:
                        ver_taps_nth = ver_outs[2].view(self.n_taps, step_ver_len, self.cfg.hidden_size)
                    else:
                        ver_taps = self._clone_raw_no_bf16(
                            ver_outs[2].view(self.n_taps, step_ver_len, self.cfg.hidden_size).transpose(0, 1)
                        )
                    ver_logits = self._empty_raw_bf16((0,))
                    ver_k = self._empty_raw_bf16((0,))
                    ver_v = self._empty_raw_bf16((0,))
                else:
                    ms_v, _, _ = cg_ver.run(n_steps=1, warm_steps=0)
                    total_verify_ms += ms_v
                    verify_steps += 1

                    ver_outs = cg_ver.output_views()
                    if use_tap_ring and cg_cm is not None:
                        ver_logits = ver_outs[0][:, : self.cfg.vocab_size]
                        ver_taps_nth = ver_outs[1].view(self.n_taps, step_ver_len, self.cfg.hidden_size)
                        ver_k = self._empty_raw_bf16((0,))
                        ver_v = self._empty_raw_bf16((0,))
                        sconv_ins = None
                    else:
                        ver_logits, ver_taps, ver_k, ver_v, sconv_ins = self._unpack_outputs(
                            ver_outs, step_ver_len, has_sconv=(cg_cm is None)
                        )

                    accepted = 0
                    bonus_tok = 0
                    if temperature <= 0.0:
                        tgt_all, _, _, _ = self._get_logits_sampler().run_batch(
                            ver_logits,
                            temperatures=[0.0] * int(ver_logits.shape[0]),
                            top_k=0,
                        )
                        if is_tree_step and tree_parent_list is not None:
                            cur_s = 0
                            acc_slots = [0]
                            while accepted < k_verify:
                                want = int(tgt_all[cur_s])
                                matched = -1
                                for ch in range(cur_s + 1, step_ver_len):
                                    if tree_parent_list[ch] == cur_s and block_toks[ch] == want:
                                        matched = ch
                                        break
                                if matched < 0:
                                    break
                                acc_toks_step.append(want)
                                accepted += 1
                                cur_s = matched
                                acc_slots.append(cur_s)
                            bonus_tok = int(tgt_all[cur_s])
                            if any(s != j for j, s in enumerate(acc_slots)):
                                tree_branch_wins += 1
                                self._compact_kv_tree_slots(pos, acc_slots)
                        else:
                            for k_i in range(k_verify):
                                if tgt_all[k_i] == draft_ids[k_i]:
                                    accepted += 1
                                    acc_toks_step.append(draft_ids[k_i])
                                    acc_slots.append(k_i + 1)
                                else:
                                    bonus_tok = int(tgt_all[k_i])
                                    break
                            else:
                                bonus_tok = int(tgt_all[k_verify])
                    else:
                        bonus_tok = int(
                            self._get_logits_sampler().sample_one(ver_logits[0], float(temperature))[0]
                        )

                    if self.coord is not None and self.world_size > 1:
                        slots_pad = acc_slots + [0] * (max_ver_len - len(acc_slots))
                        self.coord.bcast_ints([accepted] + slots_pad, 1 + max_ver_len)

                    if is_tree_step or accepted < k_verify:
                        if cg_cm is not None:
                            if "ctrl_buf" in cg_cm._state_meta:
                                ctrl_t = torch.tensor(
                                    [
                                        acc_slots[accepted - 2] if accepted >= 2 else (accepted - 2),
                                        acc_slots[accepted - 1] if accepted >= 1 else (accepted - 1),
                                        acc_slots[accepted],
                                    ],
                                    dtype=torch.int32,
                                )
                                cg_cm.state_view("ctrl_buf").copy_(ctrl_t)
                            else:
                                cg_cm.state_view("accept_buf").fill_(int(accepted))
                            cg_cm.run(n_steps=1, warm_steps=0)
                        else:
                            assert pre_sconv is not None and sconv_ins is not None
                            self._rollback_sconv(cg_dec, pre_sconv, sconv_ins, accepted, step_ver_len, n_visits)

            self.adaptive_k.observe(
                k_draft=k_draft,
                k_verify=k_verify,
                accepted=accepted,
                draft_ms=step_draft_ms,
                verify_ms=ms_v,
            )

            n_commit = 1 + accepted
            commit_toks = [block_toks[s] for s in acc_slots]

            if self.online_trainer is not None:
                assert ver_taps is not None
                commit_taps = self._index_raw_no_bf16(ver_taps, acc_slots)
                commit_k = self._index_raw_no_bf16(ver_k, acc_slots)
                commit_v = self._index_raw_no_bf16(ver_v, acc_slots)
                ti_c, tp_c = self._harvest_topk_compiled(ver_logits, row_indices=acc_slots)
                all_topk_ids.append(ti_c)
                all_topk_probs.append(tp_c)
                all_toks.extend(commit_toks)
                all_taps.append(commit_taps)
                all_k.append(commit_k)
                all_v.append(commit_v)

            if self.is_dfly2:
                assert ver_taps is not None
                commit_taps = self._index_raw_no_bf16(ver_taps, acc_slots)
                commit_k = self._index_raw_no_bf16(ver_k, acc_slots)
                commit_v = self._index_raw_no_bf16(ver_v, acc_slots)
                if lock_ctx is not None:
                    assert self.online_trainer is not None
                    self.online_trainer._serving_want_mps.set()
                    lock_ctx.acquire()
                try:
                    assert ctx_k_dev is not None and ctx_v_dev is not None
                    ctx_k_dev = torch.cat([ctx_k_dev, commit_k.to(self.draft_device)], dim=0)
                    ctx_v_dev = torch.cat([ctx_v_dev, commit_v.to(self.draft_device)], dim=0)
                    last_tap = commit_taps[-1:].to(self.draft_device)
                    if self.draft_device.type == "mps":
                        torch.mps.synchronize()
                finally:
                    if lock_ctx is not None:
                        lock_ctx.release()
                        assert self.online_trainer is not None
                        self.online_trainer._serving_want_mps.clear()
            elif use_tap_ring:
                # Zero-transpose, zero-list, zero-cat direct ring write in native [n_taps, t, D] layout!
                self._ensure_tap_ring_capacity(pos + n_commit)
                assert self._tap_ring is not None and ver_taps_nth is not None
                if pending_start_pos is None:
                    pending_start_pos = pos
                if self._tap_ring.dtype == torch.bfloat16 and ver_taps_nth.dtype == torch.bfloat16:
                    dst_r = self._tap_ring.view(torch.uint16)
                    src_r = ver_taps_nth.view(torch.uint16)
                    if all(s == j for j, s in enumerate(acc_slots)):
                        dst_r[:, pos : pos + n_commit, :].copy_(src_r[:, :n_commit, :])
                    else:
                        for j, s in enumerate(acc_slots):
                            dst_r[:, pos + j, :].copy_(src_r[:, s, :])
                else:
                    if all(s == j for j, s in enumerate(acc_slots)):
                        self._tap_ring[:, pos : pos + n_commit, :].copy_(ver_taps_nth[:, :n_commit, :])
                    else:
                        for j, s in enumerate(acc_slots):
                            self._tap_ring[:, pos + j, :].copy_(ver_taps_nth[:, s, :])
                pending_end_pos = pos + n_commit
            else:
                # Defer tap ingestion so AR streaks cost 0 ms of drafter compute & flush in one batched ctx_chunk pass!
                assert ver_taps is not None
                commit_taps = self._index_raw_no_bf16(ver_taps, acc_slots)
                if pending_start_pos is None:
                    pending_start_pos = pos
                pending_taps.append(commit_taps)

            step_new: list[int] = []
            for tid in (acc_toks_step + [bonus_tok]):
                if len(generated) >= max_new_tokens:
                    break
                generated.append(int(tid))
                step_new.append(int(tid))
                if int(tid) in eos_set:
                    hit_eos = True
                    break

            total_accepted += accepted
            pos += n_commit
            anchor_tok = bonus_tok

            done_now = hit_eos or len(generated) >= max_new_tokens
            if done_now:
                if self.coord is not None and self.world_size > 1:
                    self.coord.bcast_ints([1] + [0] * (hdr_len - 1), hdr_len)
                if self.online_trainer is not None and len(all_toks) > self.draft.cfg.block_size + 2:
                    traj = OnlineTrajectory(
                        tokens=torch.tensor(all_toks, dtype=torch.long),
                        taps=self._cat_raw_no_bf16(all_taps, dim=0),
                        ctx_k=self._cat_raw_no_bf16(all_k, dim=0),
                        ctx_v=self._cat_raw_no_bf16(all_v, dim=0),
                        topk_ids=torch.cat(all_topk_ids, dim=0),
                        topk_probs=torch.cat(all_topk_probs, dim=0),
                    )
                    self.online_trainer.push_trajectory(traj)

            wall_ms = (time.perf_counter() - t_gen0) * 1000.0
            mean_tau = total_accepted / max(verify_steps, 1)
            yield {
                "new_tokens": step_new,
                "tokens": generated[:max_new_tokens],
                "prefill_ms": prefill_ms,
                "decode_wall_ms": wall_ms,
                "draft_ms": total_draft_ms,
                "verify_ms": total_verify_ms,
                "verify_steps": verify_steps,
                "mean_accept_tau": mean_tau,
                "tokens_per_step": 1.0 + mean_tau,
                "tok_per_s": len(generated[:max_new_tokens]) / max(wall_ms / 1000.0, 1e-6),
                "step_k_draft": k_draft,
                "step_k_verify": k_verify,
                "step_accepted": accepted,
                "tree_steps": tree_steps,
                "tree_branch_wins": tree_branch_wins,
                "finished": done_now,
                "finish_reason": ("stop" if hit_eos else "length") if done_now else None,
                "adaptive_k": self.adaptive_k.snapshot(),
            }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        eos_token_ids: set[int] | tuple[int, ...] | None = None,
        fixed_k: int | None = None,
        enable_tree_spec: bool = True,
        use_native: bool = True,
    ) -> dict[str, Any]:
        if (
            use_native
            and float(temperature) <= 0.0
            and self._native_session is not None
            and self._native_lib is not None
            and (len(prompt_ids) + int(max_new_tokens) + self.max_verify_len) <= self._native_max_seq
        ):
            n_p = len(prompt_ids)
            p_arr = (_C.c_int32 * n_p)(*[int(x) for x in prompt_ids])
            eos_list = [int(x) for x in eos_token_ids] if eos_token_ids else []
            n_e = len(eos_list)
            e_arr = (_C.c_int32 * max(1, n_e))(*eos_list) if n_e > 0 else None
            out_arr = (_C.c_int32 * int(max_new_tokens))()
            st = _MeshSpecGenStats()
            rc = int(
                self._native_lib.inkling2_spec_session_generate(
                    _C.c_void_p(self._native_session),
                    p_arr,
                    int(n_p),
                    int(max_new_tokens),
                    float(max(0.0, temperature)),
                    -1 if fixed_k is None else int(fixed_k),
                    1 if enable_tree_spec else 0,
                    e_arr,
                    int(n_e),
                    out_arr,
                    _C.byref(st),
                )
            )
            if rc != 0:
                raise RuntimeError(f"inkling2_spec_session_generate failed with rc={rc}")
            toks = [int(out_arr[i]) for i in range(int(st.num_generated))]
            mean_tau = float(st.total_accepted) / max(int(st.verify_steps), 1)
            return {
                "new_tokens": toks,
                "tokens": toks,
                "prefill_ms": float(st.prefill_ms),
                "decode_wall_ms": float(st.decode_wall_ms),
                "draft_ms": float(st.draft_ms),
                "verify_ms": float(st.verify_ms),
                "verify_steps": int(st.verify_steps),
                "mean_accept_tau": mean_tau,
                "tokens_per_step": 1.0 + mean_tau,
                "tok_per_s": len(toks) / max(float(st.decode_wall_ms) / 1000.0, 1e-6),
                "tree_steps": int(st.tree_steps),
                "tree_branch_wins": int(st.tree_branch_wins),
                "finished": True,
                "finish_reason": "stop" if int(st.finish_reason) == 1 else "length",
                "native_gil_free": True,
            }
        last: dict[str, Any] | None = None
        for chunk in self.stream_generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            eos_token_ids=eos_token_ids,
            fixed_k=fixed_k,
            enable_tree_spec=enable_tree_spec,
        ):
            last = chunk
        assert last is not None
        return last


def _main() -> None:
    import argparse
    from transformers import AutoTokenizer
    from .numerics_ir import StorageCodec
    from .inkling2_compiled import compile_inkling2_buckets, run_inkling2_step

    ap = argparse.ArgumentParser(description="Compiled Metal 4 Inkling-2 Speculative Runner (DSpark / DFly2 + Async Online Training)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", choices=["dspark", "dspark-metal", "dfly2"], default="dspark-metal")
    ap.add_argument("--mtp-codec", choices=["bf16", "nvfp4"], default=None)
    ap.add_argument("--draft-device", choices=["mps", "cpu"], default="mps")
    ap.add_argument("--online-train", action="store_true")
    ap.add_argument("--warm-start", action="store_true")
    ap.add_argument("--tail-nvfp4", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--publish-every", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--prefill-chunk", type=int, default=1)
    ap.add_argument("--verify-len", type=int, default=8)
    ap.add_argument("--tp-rank", type=int, default=0)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--comm-id", default="ink2_spec_tp")
    ap.add_argument("--coord-host", default="127.0.0.1")
    ap.add_argument("--coord-port", type=int, default=19481)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--train-wait-s", type=float, default=0.0)
    ap.add_argument("--check-ar", action="store_true")
    args = ap.parse_args()

    bundle = compile_inkling2_buckets(
        args.model,
        max_seq_len=args.max_seq_len,
        prefill_chunk=args.prefill_chunk,
        verify_len=args.verify_len,
        rank=args.tp_rank,
        world_size=args.tp_size,
        comm_id=args.comm_id,
        tail_mxfp8_repack=StorageCodec.NVFP4 if args.tail_nvfp4 else None,
        enable_draft_outputs=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids = tok.encode(args.prompt, add_special_tokens=True)

    coord = (
        DistributedSpecCoord(args.tp_rank, args.tp_size, args.coord_host, args.coord_port)
        if args.tp_size > 1
        else None
    )

    draft: Inkling2NativeDSparkDraft | Inkling2MTPDrafter | Inkling2DFly2Draft | None = None
    trainer: AsyncOnlineDFly2Trainer | None = None
    if args.tp_rank == 0:
        if args.draft == "dspark-metal":
            draft = compile_inkling2_mtp_drafter(
                args.model,
                target_bundle=bundle,
                max_seq_len=args.max_seq_len,
                num_draft_tokens=args.verify_len - 1,
                weight_codec=args.mtp_codec,
            )
        elif args.draft == "dspark":
            draft = Inkling2NativeDSparkDraft.from_model_dir(args.model, device=args.draft_device)
        else:
            n_kv_loc = int(bundle["decode"]._state_meta["k_conv_states"][1][1]) // bundle["config"].head_dim
            dcfg = DFly2DraftConfig.from_target_config(bundle["config"], n_kv_local=n_kv_loc)
            draft = Inkling2DFly2Draft(dcfg).to(args.draft_device).eval()
            if args.warm_start:
                draft.warm_start_from_compiled_target(bundle)

    runner = Inkling2SpeculativeRunner(bundle, draft, draft_device=args.draft_device, coord=coord)
    if args.tp_rank == 0 and args.draft == "dfly2" and args.online_train:
        assert isinstance(draft, Inkling2DFly2Draft)
        assert runner.embed_w is not None and runner.embed_norm_w is not None and runner.unembed_w is not None
        trainer = AsyncOnlineDFly2Trainer(
            draft,
            runner.embed_w,
            runner.embed_norm_w,
            runner.unembed_w,
            lr=args.lr,
            publish_every=args.publish_every,
            device=args.draft_device,
        )
        runner.online_trainer = trainer
        trainer.start()

    ar_toks: list[int] | None = None
    if args.check_ar:
        reset_inkling2_state(bundle)
        lg, pre_ms = run_inkling2_step(bundle, prompt_ids, 0)
        tok_id = int(runner._get_logits_sampler().sample_one(lg, 0.0)[0])
        ar_toks = [tok_id]
        dec_ms: list[float] = []
        pos_ar = len(prompt_ids)
        for _ in range(args.max_new_tokens - 1):
            lg, dms = run_inkling2_step(bundle, [tok_id], pos_ar)
            dec_ms.append(dms)
            tok_id = int(runner._get_logits_sampler().sample_one(lg, 0.0)[0])
            ar_toks.append(tok_id)
            pos_ar += 1
        med_ms = sorted(dec_ms)[len(dec_ms) // 2] if dec_ms else 0.0
        if args.tp_rank == 0:
            print(
                f"[AR] prefill={pre_ms:.2f}ms decode_med={med_ms:.2f}ms "
                f"({1000.0 / max(med_ms, 1e-6):.2f} tok/s) text={tok.decode(ar_toks)!r}",
                flush=True,
            )

    try:
        for r_idx in range(args.rounds):
            res = runner.generate(prompt_ids, max_new_tokens=args.max_new_tokens)
            if args.tp_rank == 0:
                exact = (res["tokens"] == ar_toks) if ar_toks is not None else None
                t_info = (
                    f" train_steps={trainer.steps_done} pub={trainer.publishes_done} "
                    f"loss={trainer.last_metrics.get('total_loss', float('nan')):.3f}"
                    if trainer is not None
                    else ""
                )
                print(
                    f"[round {r_idx + 1}/{args.rounds}] tok/s={res['tok_per_s']:.2f} "
                    f"tau={res['mean_accept_tau']:.2f} ({res['tokens_per_step']:.2f} tok/step) "
                    f"draft={res['draft_ms']:.1f}ms verify={res['verify_ms']:.1f}ms "
                    f"steps={res['verify_steps']} exact={exact}{t_info} "
                    f"text={tok.decode(res['tokens'])!r}",
                    flush=True,
                )
            if trainer is not None and args.train_wait_s > 0.0 and r_idx + 1 < args.rounds:
                time.sleep(args.train_wait_s)
    finally:
        if trainer is not None:
            trainer.stop()
        if coord is not None:
            coord.close()


if __name__ == "__main__":
    _main()
