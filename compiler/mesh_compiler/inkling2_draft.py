"""Speculative Draft Heads (Official DSpark `mtp.safetensors` + DFly2/KVShare) and Async Online On-Policy Trainer for Compiled Metal 4 Inkling-2."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import socket
import struct
import threading
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .inkling2_compiled import (
    Inkling2CompiledConfig,
    compute_tau,
    reset_inkling2_state,
)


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
    def fold(self, lm_head_weight: torch.Tensor) -> None:
        acc_dt = torch.float32
        proj = self.hidden_out.weight.to(acc_dt)
        bias = self.hidden_out.bias.to(acc_dt)
        v_rows = lm_head_weight.shape[0]
        fw = lm_head_weight.new_empty((v_rows, self.markov_rank))
        fb = lm_head_weight.new_empty((v_rows,))
        for start in range(0, v_rows, 4096):
            sl = slice(start, start + 4096)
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
        llm = raw_cfg.get("llm_config", raw_cfg)
        draft = cls(
            mtp_cfg,
            vocab_size=int(llm.get("vocab_size", 200058)),
            padded_vocab_size=int(llm.get("padded_vocab_size", 201024)),
            final_logit_softcapping=float(llm.get("final_logit_softcapping", 30.0)),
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
            draft_ids = [int(t) for t in torch.cat(tok_ts, dim=0).tolist()]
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

    @classmethod
    def from_target_config(
        cls, cfg: Inkling2CompiledConfig, *, n_kv_local: int | None = None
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

    def __init__(self, cfg: DFly2DraftConfig) -> None:
        super().__init__()
        self.cfg = cfg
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
                draft_ids = [int(t) for t in torch.cat(tok_ts, dim=0).tolist()]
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
                draft_ids = [int(t) for t in base_logits.argmax(dim=-1).tolist()]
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

    Follows 2ndgenMTP Run 0022:
      - Zero extra verifier forwards (harvests live target taps, visit-41 KV, and top-k teacher probs).
      - Pure in-memory bounded RAM ring (zero disk writes).
      - Shared-context multi-anchor marginal batching (`[N_blk, B=8]` per sequence).
      - Background worker thread updates a training shadow copy with AdamW + grad clipping and
        atomically hot-publishes weights into the live serving `Inkling2DFly2Draft` every `publish_every` steps.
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
    ) -> None:
        self.serving_draft = serving_draft
        self.device = torch.device(device) if device is not None else lm_head_weight.device
        self.embed_w = embed_weight  # keep zero-copy on CPU to save 1.85 GiB wired RAM on Small
        self.embed_norm_w = embed_norm_weight.to(self.device)
        self.lm_w = lm_head_weight[: serving_draft.cfg.vocab_size].to(self.device)
        self.anchors_per_seq = anchors_per_seq
        self.publish_every = max(1, int(publish_every))
        self.markov_loss_weight = markov_loss_weight
        self.conf_loss_weight = conf_loss_weight
        self.idx_reg_weight = idx_reg_weight
        self.grad_clip = grad_clip

        self.train_draft = Inkling2DFly2Draft(serving_draft.cfg).to(self.device).train()
        self.train_draft.load_state_dict(serving_draft.state_dict(), strict=True)
        for p in self.train_draft.parameters():
            p.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(self.train_draft.parameters(), lr=lr, weight_decay=0.01)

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

    def step_once(self) -> dict[str, float] | None:
        with self._ring_lock:
            if not self._ring:
                return None
            idx = int(torch.randint(0, len(self._ring), (1,)).item())
            traj = self._ring[idx]

        cfg = self.train_draft.cfg
        b_size = cfg.block_size
        seq_len = int(traj.tokens.shape[0])
        max_anchor = seq_len - b_size
        if max_anchor <= 1:
            return None

        n_blk = min(self.anchors_per_seq, max_anchor)
        anchors = torch.randint(1, max_anchor + 1, (n_blk,), dtype=torch.long)
        offs = torch.arange(b_size, dtype=torch.long).unsqueeze(0)
        blk_pos = anchors.unsqueeze(1) + offs  # [N_blk, B]

        with self._mps_lock:
            toks = traj.tokens.to(self.device)
            taps_all = traj.taps.to(self.device)
            ctx_k = traj.ctx_k.to(self.device)
            ctx_v = traj.ctx_v.to(self.device)
            ctx_pos = torch.arange(seq_len, device=self.device, dtype=torch.long)

            blk_pos_d = blk_pos.to(self.device)
            target_toks = toks[blk_pos_d]  # [N_blk, B]
            anc_ids_emb = traj.tokens[blk_pos[:, 0]].to(self.embed_w.device)
            anchor_emb = _rms_norm(F.embedding(anc_ids_emb, self.embed_w).to(self.device), self.embed_norm_w, cfg.rms_norm_eps)
            tap_states = taps_all[anchors.to(self.device)]  # [N_blk, n_taps, H]

            t_ids = traj.topk_ids[blk_pos[:, 1:] - 1].to(self.device) if traj.topk_ids is not None else None
            t_pr = traj.topk_probs[blk_pos[:, 1:] - 1].to(self.device) if traj.topk_probs is not None else None

            self.optimizer.zero_grad(set_to_none=True)
            h_out, conf, idx_scores = self.train_draft.forward_block_parallel(
                anchor_emb, tap_states, blk_pos_d, ctx_k, ctx_v, ctx_pos
            )
            # Keep frozen lm_w in BF16 (avoids 1.8-3.7 GiB FP32 copy & MPS 32-bit scratch overflow!)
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
                ce_per_tok = F.nll_loss(log_p, target_toks[:, 1:].reshape(-1).long(), reduction="none").view(n_blk, b_size - 1)

            loss = ce_per_tok.mean()
            metrics: dict[str, float] = {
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
            snap = {k: v.detach().clone() for k, v in self.train_draft.state_dict().items()}
            with self._publish_lock:
                self.serving_draft.load_state_dict(snap, strict=True)
                if self.serving_draft.markov_head is not None:
                    self.serving_draft.markov_head.invalidate_fold()
                self.publishes_done += 1

    def _worker_loop(self) -> None:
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
    """Minimal low-latency TCP broadcast (IPv4/IPv6) for TP>1 speculative verify coordination."""

    def __init__(self, rank: int, world_size: int, host: str, port: int) -> None:
        self.rank = rank
        self.world_size = world_size
        self._peers: list[socket.socket] = []
        self._sock: socket.socket | None = None
        if world_size <= 1:
            return
        af = socket.AF_INET6 if ":" in host else socket.AF_INET
        if rank == 0:
            srv = socket.socket(af, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, port))
            srv.listen(world_size)
            try:
                for _ in range(world_size - 1):
                    conn, _ = srv.accept()
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._peers.append(conn)
            finally:
                srv.close()
        else:
            deadline = time.monotonic() + 180.0
            while True:
                s = socket.socket(af, socket.SOCK_STREAM)
                try:
                    s.connect((host, port))
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._sock = s
                    break
                except OSError:
                    s.close()
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)

    def _recv_exact(self, s: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                raise EOFError("DistributedSpecCoord peer closed")
            buf.extend(chunk)
        return bytes(buf)

    def bcast_ints(self, vals: list[int] | None, count: int) -> list[int]:
        if self.world_size <= 1:
            assert vals is not None
            return vals
        fmt = f"!{count}i"
        sz = struct.calcsize(fmt)
        if self.rank == 0:
            assert vals is not None and len(vals) == count
            pkt = struct.pack(fmt, *vals)
            for p in self._peers:
                p.sendall(pkt)
            return vals
        assert self._sock is not None
        return list(struct.unpack(fmt, self._recv_exact(self._sock, sz)))

    def close(self) -> None:
        for p in self._peers:
            p.close()
        self._peers.clear()
        if self._sock is not None:
            self._sock.close()
            self._sock = None


class Inkling2SpeculativeRunner:
    """Speculative decode runner pairing compiled Metal 4 Inkling-2 target + DSpark or DFly2 draft + optional online training."""

    def __init__(
        self,
        bundle: dict[str, Any],
        draft: Inkling2NativeDSparkDraft | Inkling2DFly2Draft | None,
        *,
        draft_device: str | torch.device = "mps",
        online_trainer: AsyncOnlineDFly2Trainer | None = None,
        harvest_topk: int = 16,
        coord: DistributedSpecCoord | None = None,
    ) -> None:
        assert bundle.get("enable_draft_outputs"), "compile_inkling2_buckets must be called with enable_draft_outputs=True"
        assert bundle.get("verify") is not None, "bundle must include compiled verify bucket"
        self.bundle = bundle
        self.cfg: Inkling2CompiledConfig = bundle["config"]
        self.coord = coord
        self.rank = coord.rank if coord is not None else 0
        self.world_size = coord.world_size if coord is not None else 1
        self.draft = draft
        self.is_dfly2 = isinstance(draft, Inkling2DFly2Draft)
        self.draft_device = torch.device(draft_device)
        self.online_trainer = online_trainer if self.rank == 0 else None
        self.harvest_topk = harvest_topk
        self.n_taps = len(bundle["tap_visits"])
        self.n_kv_local = int(bundle["decode"]._state_meta["k_conv_states"][1][1]) // self.cfg.head_dim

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
            if self.draft.markov_head is not None:
                self.draft.markov_head.fold(self.unembed_w[: self.cfg.vocab_size])

    def _unpack_outputs(
        self, outs: list[torch.Tensor], t_len: int, has_sconv: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        logits = outs[0][:, : self.cfg.vocab_size].clone()
        # taps_cat: [n_taps * t_len, D] -> [t_len, n_taps, D]
        taps = outs[1].view(self.n_taps, t_len, self.cfg.hidden_size).transpose(0, 1).contiguous().clone()
        kv_k = outs[2].view(t_len, self.n_kv_local, self.cfg.head_dim).clone()
        kv_v = outs[3].view(t_len, self.n_kv_local, self.cfg.head_dim).clone()
        sconv_ins = [outs[4].clone(), outs[5].clone(), outs[6].clone(), outs[7].clone()] if has_sconv else None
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

        while idx < len(prompt_ids):
            rem = len(prompt_ids) - idx
            if cg_pre is not None and p_chunk > 1 and rem >= p_chunk:
                chunk = prompt_ids[idx : idx + p_chunk]
                positions = list(range(pos, pos + p_chunk))
                cg_pre.state_view("tok").copy_(torch.tensor(chunk, dtype=torch.int32))
                cg_pre.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
                cg_pre.state_view("seq_lens").fill_(pos + p_chunk)
                cg_pre.state_view("tau").copy_(compute_tau(self.cfg, positions))
                ms, _, _ = cg_pre.run(n_steps=1, warm_steps=0)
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
                cg_dec.state_view("seq_lens").fill_(pos + 1)
                cg_dec.state_view("tau").copy_(compute_tau(self.cfg, [pos]))
                ms, _, _ = cg_dec.run(n_steps=1, warm_steps=0)
                lg, tp, kk, vv, _ = self._unpack_outputs(cg_dec.output_views(), 1, has_sconv=False)
                last_logits = lg[0]
                taps_list.append(tp)
                k_list.append(kk)
                v_list.append(vv)
                total_ms += ms
                pos += 1
                idx += 1

        assert last_logits is not None
        return (
            last_logits,
            torch.cat(taps_list, dim=0),
            torch.cat(k_list, dim=0),
            torch.cat(v_list, dim=0),
            total_ms,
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
            hist = torch.cat([pre, x_seq], dim=2)  # [n_visits, dim, 3 + verify_len]
            cg_dec.state_view(nm).copy_(hist[:, :, a0:a1].contiguous())

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        reset_inkling2_state(self.bundle)
        cg_dec = self.bundle["decode"]
        cg_ver = self.bundle["verify"]
        ver_len = int(self.bundle["verify_len"])
        n_visits = self.cfg.num_layer_visits

        # All ranks run prefill in lockstep over /mesh0
        lg0, pre_taps, pre_k, pre_v, prefill_ms = self._run_prefill_with_taps(prompt_ids)

        if self.rank > 0:
            assert self.coord is not None
            total_verify_ms = 0.0
            verify_steps = 0
            t_gen0 = time.perf_counter()
            while True:
                hdr = self.coord.bcast_ints(None, 2 + ver_len)
                done, pos = hdr[0], hdr[1]
                if done:
                    break
                block_toks = hdr[2:]
                pre_sconv = (
                    cg_dec.state_view("k_conv_states").clone(),
                    cg_dec.state_view("v_conv_states").clone(),
                    cg_dec.state_view("attn_conv_states").clone(),
                    cg_dec.state_view("mlp_conv_states").clone(),
                )
                positions = list(range(pos, pos + ver_len))
                cg_ver.state_view("tok").copy_(torch.tensor(block_toks, dtype=torch.int32))
                cg_ver.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
                cg_ver.state_view("seq_lens").fill_(pos + ver_len)
                cg_ver.state_view("tau").copy_(compute_tau(self.cfg, positions))
                ms_v, _, _ = cg_ver.run(n_steps=1, warm_steps=0)
                total_verify_ms += ms_v
                verify_steps += 1
                _, _, _, _, sconv_ins = self._unpack_outputs(cg_ver.output_views(), ver_len, has_sconv=True)
                assert sconv_ins is not None
                accepted = self.coord.bcast_ints(None, 1)[0]
                if accepted < ver_len - 1:
                    self._rollback_sconv(cg_dec, pre_sconv, sconv_ins, accepted, ver_len, n_visits)
            wall_ms = (time.perf_counter() - t_gen0) * 1000.0
            return {
                "tokens": [],
                "prefill_ms": prefill_ms,
                "decode_wall_ms": wall_ms,
                "draft_ms": 0.0,
                "verify_ms": total_verify_ms,
                "verify_steps": verify_steps,
                "mean_accept_tau": 0.0,
                "tokens_per_step": 0.0,
                "tok_per_s": 0.0,
            }

        assert self.draft is not None
        assert self.embed_w is not None and self.embed_norm_w is not None and self.unembed_w is not None
        lock_ctx = self.online_trainer._mps_lock if self.online_trainer is not None else None

        first_tok = (
            int(lg0.argmax().item())
            if temperature <= 0.0
            else int(torch.multinomial(torch.softmax(lg0.float() / temperature, dim=-1), 1).item())
        )

        # Track context KV (for DFly2) or DSpark KV cache
        all_toks = list(prompt_ids)
        all_taps = [pre_taps]
        all_k = [pre_k]
        all_v = [pre_v]
        all_topk_ids: list[torch.Tensor] = [torch.zeros((len(prompt_ids), self.harvest_topk), dtype=torch.int32)]
        all_topk_probs: list[torch.Tensor] = [torch.zeros((len(prompt_ids), self.harvest_topk), dtype=torch.bfloat16)]
        # Populate last prompt position's real teacher top-k from lg0
        tv0, ti0 = torch.topk(lg0, k=self.harvest_topk)
        tp0 = torch.softmax(tv0.float(), dim=-1)
        all_topk_ids[0][-1] = ti0.to(torch.int32).cpu()
        all_topk_probs[0][-1] = tp0.to(torch.bfloat16).cpu()

        if lock_ctx is not None:
            assert self.online_trainer is not None
            self.online_trainer._serving_want_mps.set()
            lock_ctx.acquire()
        try:
            if not self.is_dfly2:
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
            last_tap = pre_taps[-1:].to(self.draft_device)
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

        total_draft_ms = 0.0
        total_verify_ms = 0.0
        total_accepted = 0
        verify_steps = 0
        t_gen0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            # 1. Draft B-1 tokens on MPS (serialize PyTorch MPSStream access; overlaps freely with libmesh-graph Metal 4!)
            td0 = time.perf_counter()
            if lock_ctx is not None:
                assert self.online_trainer is not None
                self.online_trainer._serving_want_mps.set()
                lock_ctx.acquire()
            try:
                if self.is_dfly2:
                    assert isinstance(self.draft, Inkling2DFly2Draft)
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
            finally:
                if self.draft_device.type == "mps":
                    torch.mps.synchronize()
                if lock_ctx is not None:
                    lock_ctx.release()
                    assert self.online_trainer is not None
                    self.online_trainer._serving_want_mps.clear()
            total_draft_ms += (time.perf_counter() - td0) * 1000.0

            # 2. Broadcast verify block to TP peers & snapshot 4 tiny sconv states before compiled verify(B=8)
            block_toks = [anchor_tok] + draft_ids[: ver_len - 1]
            if self.coord is not None and self.world_size > 1:
                self.coord.bcast_ints([0, pos] + block_toks, 2 + ver_len)

            pre_sconv = (
                cg_dec.state_view("k_conv_states").clone(),
                cg_dec.state_view("v_conv_states").clone(),
                cg_dec.state_view("attn_conv_states").clone(),
                cg_dec.state_view("mlp_conv_states").clone(),
            )

            positions = list(range(pos, pos + ver_len))
            cg_ver.state_view("tok").copy_(torch.tensor(block_toks, dtype=torch.int32))
            cg_ver.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
            cg_ver.state_view("seq_lens").fill_(pos + ver_len)
            cg_ver.state_view("tau").copy_(compute_tau(self.cfg, positions))
            ms_v, _, _ = cg_ver.run(n_steps=1, warm_steps=0)
            total_verify_ms += ms_v
            verify_steps += 1

            ver_logits, ver_taps, ver_k, ver_v, sconv_ins = self._unpack_outputs(
                cg_ver.output_views(), ver_len, has_sconv=True
            )
            assert sconv_ins is not None

            # 3. Exact greedy or lossless stochastic rejection sampling across slots 0..B-2
            accepted = 0
            bonus_tok = 0
            if temperature <= 0.0:
                tgt_all = ver_logits.argmax(dim=-1).tolist()
                for k in range(ver_len - 1):
                    if tgt_all[k] == draft_ids[k]:
                        accepted += 1
                    else:
                        bonus_tok = int(tgt_all[k])
                        break
                else:
                    bonus_tok = int(tgt_all[ver_len - 1])
            else:
                for k in range(ver_len - 1):
                    lg_k = ver_logits[k].float()
                    p_tgt = torch.softmax(lg_k / temperature, dim=-1)
                    q_k = float(draft_probs[k].item())
                    p_k = float(p_tgt[draft_ids[k]].item())
                    if float(torch.rand(1).item()) < min(1.0, p_k / max(q_k, 1e-8)):
                        accepted += 1
                    else:
                        p_res = p_tgt.clone()
                        p_res[draft_ids[k]] = max(0.0, p_k - q_k)
                        s = float(p_res.sum().item())
                        bonus_tok = int(torch.multinomial(p_res / s if s > 1e-8 else p_tgt, 1).item())
                        break
                else:
                    lg_last = ver_logits[ver_len - 1].float()
                    bonus_tok = int(torch.multinomial(torch.softmax(lg_last / temperature, dim=-1), 1).item())

            if self.coord is not None and self.world_size > 1:
                self.coord.bcast_ints([accepted], 1)

            # 4. Exact 0.05 ms sconv rollback (if accepted < ver_len - 1)
            if accepted < ver_len - 1:
                self._rollback_sconv(cg_dec, pre_sconv, sconv_ins, accepted, ver_len, n_visits)

            n_commit = 1 + accepted
            commit_toks = block_toks[:n_commit]
            commit_taps = ver_taps[:n_commit]
            commit_k = ver_k[:n_commit]
            commit_v = ver_v[:n_commit]

            # Harvest on-policy top-k target probabilities for online DFly2 training (fast topk before softmax!)
            if self.online_trainer is not None:
                tv, ti_c = torch.topk(ver_logits[:n_commit], k=self.harvest_topk, dim=-1)
                tp_c = torch.softmax(tv.float(), dim=-1)
                all_topk_ids.append(ti_c.to(torch.int32).cpu())
                all_topk_probs.append(tp_c.to(torch.bfloat16).cpu())

            all_toks.extend(commit_toks)
            all_taps.append(commit_taps)
            all_k.append(commit_k)
            all_v.append(commit_v)

            if lock_ctx is not None:
                assert self.online_trainer is not None
                self.online_trainer._serving_want_mps.set()
                lock_ctx.acquire()
            try:
                if not self.is_dfly2:
                    assert isinstance(self.draft, Inkling2NativeDSparkDraft)
                    self.draft.append_context(
                        commit_taps.to(self.draft_device),
                        torch.arange(pos, pos + n_commit, device=self.draft_device, dtype=torch.long),
                    )
                else:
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

            generated.extend(draft_ids[:accepted])
            if len(generated) < max_new_tokens:
                generated.append(bonus_tok)
            total_accepted += accepted
            pos += n_commit
            anchor_tok = bonus_tok

        if self.coord is not None and self.world_size > 1:
            self.coord.bcast_ints([1, 0] + [0] * ver_len, 2 + ver_len)

        wall_ms = (time.perf_counter() - t_gen0) * 1000.0
        if self.online_trainer is not None and len(all_toks) > self.draft.cfg.block_size + 2:
            traj = OnlineTrajectory(
                tokens=torch.tensor(all_toks, dtype=torch.long),
                taps=torch.cat(all_taps, dim=0),
                ctx_k=torch.cat(all_k, dim=0),
                ctx_v=torch.cat(all_v, dim=0),
                topk_ids=torch.cat(all_topk_ids, dim=0),
                topk_probs=torch.cat(all_topk_probs, dim=0),
            )
            self.online_trainer.push_trajectory(traj)

        gen_toks = generated[:max_new_tokens]
        mean_tau = total_accepted / max(verify_steps, 1)
        return {
            "tokens": gen_toks,
            "prefill_ms": prefill_ms,
            "decode_wall_ms": wall_ms,
            "draft_ms": total_draft_ms,
            "verify_ms": total_verify_ms,
            "verify_steps": verify_steps,
            "mean_accept_tau": mean_tau,
            "tokens_per_step": 1.0 + mean_tau,
            "tok_per_s": len(gen_toks) / max(wall_ms / 1000.0, 1e-6),
        }


def _main() -> None:
    import argparse
    from transformers import AutoTokenizer
    from .numerics_ir import StorageCodec
    from .inkling2_compiled import compile_inkling2_buckets, run_inkling2_step

    ap = argparse.ArgumentParser(description="Compiled Metal 4 Inkling-2 Speculative Runner (DSpark / DFly2 + Async Online Training)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", choices=["dspark", "dfly2"], default="dspark")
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

    draft: Inkling2NativeDSparkDraft | Inkling2DFly2Draft | None = None
    trainer: AsyncOnlineDFly2Trainer | None = None
    if args.tp_rank == 0:
        if args.draft == "dspark":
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
        tok_id = int(lg.argmax().item())
        ar_toks = [tok_id]
        dec_ms: list[float] = []
        pos_ar = len(prompt_ids)
        for _ in range(args.max_new_tokens - 1):
            lg, dms = run_inkling2_step(bundle, [tok_id], pos_ar)
            dec_ms.append(dms)
            tok_id = int(lg.argmax().item())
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
