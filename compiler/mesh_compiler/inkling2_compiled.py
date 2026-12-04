from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fx_metal import CompiledFXMetal, compile_fx_to_metal
from .numerics_ir import MixedKVPolicy, StorageCodec
from .shape_family import CompiledShapeFamily, compile_symbolic_shape_family


@dataclass
class Inkling2CompiledConfig:
    model_type: str = "inkling2_loop"
    vocab_size: int = 200058
    padded_vocab_size: int = 201024
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    local_layer_ids: tuple[int, ...] = tuple(i for i in range(24) if (i % 6) != 5)
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    rms_norm_eps: float = 1e-6
    log_scaling_n_floor: int | None = 8192
    log_scaling_alpha: float = 0.1
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    n_layers_per_attn_res_block: int = 6
    attn_res_normalize_values: bool = True
    final_logit_softcapping: float = 30.0
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    loop_core_start: int = 6
    loop_core_end: int = 18
    loop_num_passes: int = 3
    loop_gate_rank: int = 64
    mxfp8_layers: tuple[int, ...] = (20, 21, 22, 23)

    @property
    def is_looped(self) -> bool:
        return self.loop_num_passes > 1 and self.loop_core_end > self.loop_core_start

    @property
    def visits(self) -> list[tuple[int, int]]:
        if not self.is_looped:
            return [(i, 0) for i in range(self.num_hidden_layers)]
        core = range(self.loop_core_start, self.loop_core_end)
        v = [(i, 0) for i in range(core.start)]
        v += [(i, p) for p in range(self.loop_num_passes) for i in core]
        v += [(i, 0) for i in range(core.stop, self.num_hidden_layers)]
        return v

    @property
    def num_layer_visits(self) -> int:
        return len(self.visits)

    @classmethod
    def mini(cls) -> Inkling2CompiledConfig:
        return cls()

    @classmethod
    def small(cls) -> Inkling2CompiledConfig:
        return cls(
            model_type="inkling2",
            hidden_size=4608,
            num_hidden_layers=48,
            num_attention_heads=48,
            num_key_value_heads=8,
            head_dim=128,
            local_layer_ids=tuple(i for i in range(48) if (i % 6) != 5),
            log_scaling_n_floor=128000,
            n_routed_experts=384,
            intermediate_size=2304,
            loop_core_start=0,
            loop_core_end=0,
            loop_num_passes=1,
            loop_gate_rank=0,
            mxfp8_layers=tuple(range(40, 48)),
        )

    @classmethod
    def from_checkpoint_dir(cls, model_dir: str | Path) -> Inkling2CompiledConfig:
        model_dir = Path(model_dir)
        raw = json.loads((model_dir / "config.json").read_text())
        tc = raw.get("text_config", raw)
        n_l = int(tc["num_hidden_layers"])
        mxfp8_layers: tuple[int, ...] = ()
        qpath = model_dir / "hf_quant_config.json"
        if qpath.exists():
            qtext = qpath.read_text()
            if "MXFP8" in qtext or "mxfp8" in qtext:
                mxfp8_layers = tuple(range(n_l - (4 if n_l == 24 else 8), n_l))
        lc = tc.get("loop_config") or {}
        return cls(
            model_type=raw.get("model_type", "inkling2_loop" if lc else "inkling2"),
            vocab_size=int(tc.get("unpadded_vocab_size") or tc["vocab_size"]),
            padded_vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=n_l,
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            d_rel=int(tc.get("d_rel", 16)),
            rel_extent=int(tc.get("rel_extent", 1024)),
            local_layer_ids=tuple(int(x) for x in tc.get("local_layer_ids", [])),
            sliding_window_size=int(tc.get("sliding_window_size", 1024)),
            sconv_kernel_size=int(tc.get("sconv_kernel_size", 4)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            log_scaling_n_floor=tc.get("log_scaling_n_floor"),
            log_scaling_alpha=float(tc.get("log_scaling_alpha", 0.1)),
            qk_l2_clip_threshold=float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(tc.get("rel_l2_clip_threshold", 8.0)),
            n_layers_per_attn_res_block=int(tc.get("n_layers_per_attn_res_block", 6)),
            attn_res_normalize_values=bool(tc.get("attn_res_normalize_values", True)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            n_routed_experts=int(tc["n_routed_experts"]),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            intermediate_size=int(tc["intermediate_size"]),
            mlp_gate_softcap=float(tc.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(tc.get("mlp_up_softcap", 25.0)),
            route_scale=float(tc.get("route_scale", 8.0)),
            loop_core_start=int(lc.get("core_start", 0)),
            loop_core_end=int(lc.get("core_end", 0)),
            loop_num_passes=int(lc.get("num_passes", 1)),
            loop_gate_rank=int(lc.get("gate_rank", 0)),
            mxfp8_layers=mxfp8_layers,
        )


class _CompiledController(nn.Module):
    def __init__(self, hidden_size: int, gate_rank: int) -> None:
        super().__init__()
        self.down_weight = nn.Parameter(
            torch.zeros(gate_rank, 2 * hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.gain_weight = nn.Parameter(
            torch.zeros(hidden_size, gate_rank, dtype=torch.bfloat16), requires_grad=False
        )
        self.forget_weight = nn.Parameter(
            torch.zeros(hidden_size, gate_rank, dtype=torch.bfloat16), requires_grad=False
        )

    def forward(self, dest: torch.Tensor, msg: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
        d_n = torch.ops.mesh.mp_norm(dest, eps)
        m_n = torch.ops.mesh.mp_norm(msg, eps)
        pair = torch.cat([d_n, m_n], dim=-1)
        h = F.linear(pair, self.down_weight)
        gain = F.linear(h, self.gain_weight)
        forget = F.linear(h, self.forget_weight)
        return torch.ops.mesh.loop_gate_norm(dest, msg, gain, forget, norm_w, eps)


class _CompiledAttention(nn.Module):
    def __init__(
        self,
        cfg: Inkling2CompiledConfig,
        is_local: bool,
        world_size: int = 1,
        attn_replicated: bool = False,
        use_gpu_tau: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_local = is_local
        self.world_size = world_size
        self.use_gpu_tau = bool(use_gpu_tau)
        self.attn_replicated = bool(attn_replicated) or (world_size == 1)
        attn_ws = 1 if self.attn_replicated else world_size
        self.n_q_local = cfg.num_attention_heads // attn_ws
        self.n_kv_local = cfg.num_key_value_heads // attn_ws
        self.head_dim = cfg.head_dim
        self.d_rel = cfg.d_rel
        self.rel_extent = cfg.sliding_window_size if is_local else cfg.rel_extent
        self.window = cfg.sliding_window_size if is_local else 0
        self.scale = cfg.head_dim ** -0.5

        q_dim = self.n_q_local * self.head_dim
        kv_dim = self.n_kv_local * self.head_dim
        r_dim = self.n_q_local * self.d_rel
        w_k = cfg.sconv_kernel_size

        self.wq_du = nn.Parameter(torch.zeros(q_dim, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.wk_dv = nn.Parameter(torch.zeros(kv_dim, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.wv_dv = nn.Parameter(torch.zeros(kv_dim, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.wr_du = nn.Parameter(torch.zeros(r_dim, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.gate_attn = nn.Parameter(torch.zeros(q_dim, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.attn_sink_proj = nn.Parameter(
            torch.zeros(self.n_q_local, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.wo_ud = nn.Parameter(torch.zeros(cfg.hidden_size, q_dim, dtype=torch.bfloat16), requires_grad=False)
        self.q_scale = nn.Parameter(
            torch.ones(self.n_q_local, self.head_dim, dtype=torch.bfloat16), requires_grad=False
        )
        self.r_scale = nn.Parameter(
            torch.ones(self.n_q_local, self.d_rel, dtype=torch.bfloat16), requires_grad=False
        )
        self.rel_logits_proj = nn.Parameter(
            torch.zeros(self.d_rel, self.rel_extent, dtype=torch.bfloat16), requires_grad=False
        )

        if is_local:
            self.k_sconv_weight = nn.Parameter(
                torch.zeros(kv_dim, w_k, dtype=torch.bfloat16), requires_grad=False
            )
            self.v_sconv_weight = nn.Parameter(
                torch.zeros(kv_dim, w_k, dtype=torch.bfloat16), requires_grad=False
            )
            self.k_sconv_static_w = None
            self.k_sconv_weight_proj = None
            self.v_sconv_static_w = None
            self.v_sconv_weight_proj = None
        else:
            self.k_sconv_weight = None
            self.v_sconv_weight = None
            self.k_sconv_static_w = nn.Parameter(
                torch.zeros(w_k, kv_dim, dtype=torch.bfloat16), requires_grad=False
            )
            self.k_sconv_weight_proj = nn.Parameter(
                torch.zeros(self.n_kv_local * w_k, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
            )
            self.v_sconv_static_w = nn.Parameter(
                torch.zeros(w_k, kv_dim, dtype=torch.bfloat16), requires_grad=False
            )
            self.v_sconv_weight_proj = nn.Parameter(
                torch.zeros(self.n_kv_local * w_k, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
            )

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        tau: torch.Tensor,
        kv_pool_v: torch.Tensor,
        k_conv_v: torch.Tensor,
        v_conv_v: torch.Tensor,
        page_codecs: torch.Tensor,
        page_offsets: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        q_len: int,
        return_aux: bool = False,
        return_agcache: bool = False,
        q_positions: torch.Tensor | None = None,
        tree_parent: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        q_raw = F.linear(x_q, self.wq_du)
        k_raw = F.linear(x_k, self.wk_dv)
        v_raw = F.linear(x_v, self.wv_dv)
        r_raw = F.linear(x_q, self.wr_du)
        gate = F.linear(x_q, self.gate_attn)
        sinks = F.linear(x_q, self.attn_sink_proj)

        kv_dim_local = self.n_kv_local * self.head_dim
        kc_in = k_conv_v[:kv_dim_local] if int(k_conv_v.shape[0]) != kv_dim_local else k_conv_v
        vc_in = v_conv_v[:kv_dim_local] if int(v_conv_v.shape[0]) != kv_dim_local else v_conv_v
        if self.is_local:
            assert self.k_sconv_weight is not None and self.v_sconv_weight is not None
            k_c = torch.ops.mesh.sconv_update(
                k_raw, self.k_sconv_weight, kc_in, self.cfg.sconv_kernel_size, False, tree_parent
            )
            v_c = torch.ops.mesh.sconv_update(
                v_raw, self.v_sconv_weight, vc_in, self.cfg.sconv_kernel_size, False, tree_parent
            )
            tau_eff = None
        else:
            assert (
                self.k_sconv_static_w is not None
                and self.k_sconv_weight_proj is not None
                and self.v_sconv_static_w is not None
                and self.v_sconv_weight_proj is not None
            )
            k_dyn = F.linear(x_k, self.k_sconv_weight_proj)
            v_dyn = F.linear(x_v, self.v_sconv_weight_proj)
            inv_n = (2 * self.cfg.sconv_kernel_size + 1) ** -0.5
            k_c = torch.ops.mesh.sconv_dynamic_update(
                k_raw, self.k_sconv_static_w, k_dyn, kc_in, self.n_kv_local, inv_n, tree_parent
            )
            v_c = torch.ops.mesh.sconv_dynamic_update(
                v_raw, self.v_sconv_static_w, v_dyn, vc_in, self.n_kv_local, inv_n, tree_parent
            )
            tau_eff = tau

        tau_n_floor = 0.0
        tau_alpha = 0.0
        if not self.is_local and self.use_gpu_tau and self.cfg.log_scaling_n_floor is not None:
            tau_eff = slot_mapping
            tau_n_floor = float(self.cfg.log_scaling_n_floor)
            tau_alpha = float(self.cfg.log_scaling_alpha)
        q_out, k_out, v_out, r_out = torch.ops.mesh.inkling2_qkvr_prep(
            q_raw,
            k_c,
            v_c,
            r_raw,
            self.q_scale,
            self.r_scale,
            tau_eff,
            self.n_q_local,
            self.n_kv_local,
            self.head_dim,
            self.d_rel,
            self.cfg.qk_l2_clip_threshold,
            self.cfg.rel_l2_clip_threshold,
            self.cfg.rms_norm_eps,
            tau_n_floor,
            tau_alpha,
        )
        torch.ops.mesh.kv_compressed_store(
            k_out,
            v_out,
            kv_pool_v,
            page_codecs,
            page_offsets,
            slot_mapping,
            None,
            self.head_dim,
            False,
        )
        attn_g = torch.ops.mesh.paged_mixed_attention(
            q_out,
            r_out,
            kv_pool_v,
            page_codecs,
            page_offsets,
            block_table,
            seq_lens,
            self.rel_logits_proj,
            sinks,
            gate,
            None,
            self.n_q_local,
            self.n_kv_local,
            self.head_dim,
            self.d_rel,
            self.rel_extent,
            self.window,
            self.scale,
            q_len,
            False,
            q_positions,
        )
        out = F.linear(attn_g, self.wo_ud)
        if self.world_size > 1 and not self.attn_replicated:
            out = torch.ops.mesh.all_reduce_sum(out)
        if return_agcache:
            if return_aux:
                return out, k_out, v_out, k_raw, v_raw, q_out, r_out, sinks, gate, attn_g
            return out, q_out, r_out, sinks, gate, attn_g
        if return_aux:
            return out, k_out, v_out, k_raw, v_raw
        return out


class _CompiledMoE(nn.Module):
    def __init__(
        self,
        cfg: Inkling2CompiledConfig,
        codec: StorageCodec,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.codec = codec
        self.world_size = world_size
        self.n_experts = cfg.n_routed_experts
        self.inter_local = cfg.intermediate_size // world_size
        d = cfg.hidden_size

        self.gate_weight = nn.Parameter(torch.zeros(self.n_experts, d, dtype=torch.bfloat16), requires_grad=False)
        self.gate_bias = nn.Parameter(torch.zeros(self.n_experts, dtype=torch.float32), requires_grad=False)

        if codec == StorageCodec.NVFP4:
            self.w13_data = nn.Parameter(
                torch.zeros(self.n_experts, 2 * self.inter_local, d // 2, dtype=torch.uint8), requires_grad=False
            )
            self.w13_scale = nn.Parameter(
                torch.zeros(self.n_experts, 2 * self.inter_local, d // 16, dtype=torch.uint8), requires_grad=False
            )
            self.w13_meta = nn.Parameter(torch.ones(self.n_experts, dtype=torch.float32), requires_grad=False)
            self.w2_data = nn.Parameter(
                torch.zeros(self.n_experts, d, self.inter_local // 2, dtype=torch.uint8), requires_grad=False
            )
            self.w2_scale = nn.Parameter(
                torch.zeros(self.n_experts, d, self.inter_local // 16, dtype=torch.uint8), requires_grad=False
            )
            self.w2_meta = nn.Parameter(torch.ones(self.n_experts, dtype=torch.float32), requires_grad=False)
        elif codec == StorageCodec.MXFP8:
            self.w13_data = nn.Parameter(
                torch.zeros(self.n_experts, 2 * self.inter_local, d, dtype=torch.uint8), requires_grad=False
            )
            self.w13_scale = nn.Parameter(
                torch.zeros(self.n_experts, 2 * self.inter_local, d // 32, dtype=torch.uint8), requires_grad=False
            )
            self.w13_meta = None
            self.w2_data = nn.Parameter(
                torch.zeros(self.n_experts, d, self.inter_local, dtype=torch.uint8), requires_grad=False
            )
            self.w2_scale = nn.Parameter(
                torch.zeros(self.n_experts, d, self.inter_local // 32, dtype=torch.uint8), requires_grad=False
            )
            self.w2_meta = None
        elif codec in (
            StorageCodec.LUT4_16,
            StorageCodec.HAD_INT4,
            StorageCodec.SEL2_HAD_INT4,
            StorageCodec.HAD_INT6,
            StorageCodec.SEL2_HAD_INT6,
            StorageCodec.HAD_INT8,
        ):
            b64 = {
                StorageCodec.LUT4_16: 32,
                StorageCodec.HAD_INT4: 32,
                StorageCodec.SEL2_HAD_INT4: 32,
                StorageCodec.HAD_INT6: 48,
                StorageCodec.SEL2_HAD_INT6: 48,
                StorageCodec.HAD_INT8: 64,
            }[codec]
            self.w13_data = nn.Parameter(
                torch.zeros(self.n_experts, 2 * self.inter_local, (d // 64) * b64, dtype=torch.uint8), requires_grad=False
            )
            self.w13_scale = nn.Parameter(
                torch.zeros(self.n_experts, 2 * self.inter_local, (d // 64) * 2, dtype=torch.uint8), requires_grad=False
            )
            self.w2_data = nn.Parameter(
                torch.zeros(self.n_experts, d, (self.inter_local // 64) * b64, dtype=torch.uint8), requires_grad=False
            )
            self.w2_scale = nn.Parameter(
                torch.zeros(self.n_experts, d, (self.inter_local // 64) * 2, dtype=torch.uint8), requires_grad=False
            )
            if codec == StorageCodec.LUT4_16:
                from .codec_optimizer import LLOYD_MAX_G16
                cb = torch.tensor(list(LLOYD_MAX_G16), dtype=torch.float32)
                self.w13_meta = nn.Parameter(cb.clone(), requires_grad=False)
                self.w2_meta = nn.Parameter(cb.clone(), requires_grad=False)
            elif codec in (StorageCodec.SEL2_HAD_INT4, StorageCodec.SEL2_HAD_INT6):
                self.w13_meta = nn.Parameter(
                    torch.zeros(self.n_experts, 2 * self.inter_local, (d // 64) * 6, dtype=torch.uint8), requires_grad=False
                )
                self.w2_meta = nn.Parameter(
                    torch.zeros(self.n_experts, d, (self.inter_local // 64) * 6, dtype=torch.uint8), requires_grad=False
                )
            else:
                self.w13_meta = None
                self.w2_meta = None
        else:
            raise ValueError(f"Unsupported Inkling-2 MoE codec: {codec}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.ops.mesh.inkling2_moe_wcodec(
            x,
            self.gate_weight,
            self.gate_bias,
            self.w13_data,
            self.w13_scale,
            self.w13_meta,
            self.w2_data,
            self.w2_scale,
            self.w2_meta,
            self.cfg.num_experts_per_tok,
            self.cfg.route_scale,
            int(self.codec),
            1,
            self.cfg.mlp_gate_softcap,
            self.cfg.mlp_up_softcap,
        )
        if self.world_size > 1:
            y = torch.ops.mesh.all_reduce_sum(y)
        return y


class _CompiledDecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: Inkling2CompiledConfig,
        layer_id: int,
        is_loop_core: bool,
        world_size: int = 1,
        tail_mxfp8_repack: StorageCodec | None = None,
        attn_replicated: bool = False,
        use_gpu_tau: bool = True,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.is_local = layer_id in set(cfg.local_layer_ids)
        self.is_loop_core = is_loop_core
        self.attn = _CompiledAttention(
            cfg, self.is_local, world_size=world_size, attn_replicated=attn_replicated, use_gpu_tau=use_gpu_tau
        )
        num_in = 1 if self.is_local else 3
        self.attn_norm_weight = nn.Parameter(
            torch.ones(num_in, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.mlp_norm_weight = nn.Parameter(
            torch.ones(1, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        if layer_id in set(cfg.mxfp8_layers):
            codec = tail_mxfp8_repack if tail_mxfp8_repack is not None else StorageCodec.MXFP8
        else:
            codec = StorageCodec.NVFP4
        self.mlp = _CompiledMoE(cfg, codec=codec, world_size=world_size)
        self.attn_sconv_weight = nn.Parameter(
            torch.zeros(cfg.hidden_size, cfg.sconv_kernel_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.mlp_sconv_weight = nn.Parameter(
            torch.zeros(cfg.hidden_size, cfg.sconv_kernel_size, dtype=torch.bfloat16), requires_grad=False
        )
        if is_loop_core:
            self.controllers = nn.ModuleDict(
                {s: _CompiledController(cfg.hidden_size, cfg.loop_gate_rank) for s in ("attn", "k", "v", "mlp")}
            )
        else:
            self.controllers = None


class Inkling2CompiledStep(nn.Module):
    """Exportable fixed-T Inkling-2-Mini (looped) / Inkling-2-Small (unlooped) graph."""

    def __init__(
        self,
        cfg: Inkling2CompiledConfig,
        *,
        world_size: int = 1,
        rank: int = 0,
        last_token_only: bool = True,
        tail_mxfp8_repack: StorageCodec | None = None,
        tap_visits: tuple[int, ...] = (),
        tap_source: str = "partial",
        kv_share_visit: int = -1,
        return_sconv_inputs: bool = False,
        return_agcache_qrs: bool = False,
        return_attn_g: bool = False,
        steer_visit: int | None = None,
        vocab_parallel: bool = False,
        attn_replicated: bool | list[bool] | tuple[bool, ...] = False,
        verify_in_cb: bool = False,
        lm_head_bs_dims: tuple[int, int, int] | None = None,
        swa_split_kv: bool = False,
        use_gpu_tau: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.world_size = world_size
        self.rank = rank
        self.use_gpu_tau = bool(use_gpu_tau)
        self.last_token_only = last_token_only
        self.tail_mxfp8_repack = tail_mxfp8_repack
        self.tap_visits = tuple(int(v) for v in tap_visits)
        if tap_source not in ("partial", "attn_in"):
            raise ValueError(f"Unsupported tap_source={tap_source!r}; expected 'partial' or 'attn_in'")
        self.tap_source = str(tap_source)
        self.kv_share_visit = int(kv_share_visit)
        self.return_sconv_inputs = bool(return_sconv_inputs)
        self.return_agcache_qrs = bool(return_agcache_qrs)
        self.return_attn_g = bool(return_attn_g)
        self.steer_visit = int(steer_visit) if steer_visit is not None else None
        self.vocab_parallel = bool(vocab_parallel) and (world_size > 1)
        self.verify_in_cb = bool(verify_in_cb) and (not self.vocab_parallel)
        self.lm_head_bs_dims = tuple(int(x) for x in lm_head_bs_dims) if lm_head_bs_dims is not None else None
        self.swa_split_kv = bool(swa_split_kv)
        if isinstance(attn_replicated, (list, tuple)):
            self.layer_1push = tuple((bool(x) and world_size > 1) for x in attn_replicated)
            assert len(self.layer_1push) == cfg.num_hidden_layers
            self.attn_replicated = any(self.layer_1push)
        else:
            flag = bool(attn_replicated) and (world_size > 1)
            self.layer_1push = tuple(flag for _ in range(cfg.num_hidden_layers))
            self.attn_replicated = flag
        if self.vocab_parallel:
            v_total = cfg.vocab_size
            v_base = v_total // world_size
            self.vocab_start = rank * v_base
            self.vocab_end = v_total if rank == world_size - 1 else (rank + 1) * v_base
        else:
            self.vocab_start = 0
            self.vocab_end = cfg.padded_vocab_size
        self.block_size = cfg.n_layers_per_attn_res_block

        self.embed_tokens = nn.Parameter(
            torch.zeros(cfg.padded_vocab_size, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.embed_norm_weight = nn.Parameter(
            torch.ones(cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        core = range(cfg.loop_core_start, cfg.loop_core_end) if cfg.is_looped else range(0)
        self.layers = nn.ModuleList(
            _CompiledDecoderLayer(
                cfg, i, i in core, world_size=world_size, tail_mxfp8_repack=tail_mxfp8_repack,
                attn_replicated=self.layer_1push[i], use_gpu_tau=self.use_gpu_tau,
            )
            for i in range(cfg.num_hidden_layers)
        )
        local_set = set(cfg.local_layer_ids)
        self.attn_queries = nn.ParameterList(
            nn.Parameter(
                torch.zeros((1, cfg.hidden_size) if i in local_set else (3, cfg.hidden_size), dtype=torch.float32),
                requires_grad=False,
            )
            for i in range(1, cfg.num_hidden_layers)
        )
        self.mlp_queries = nn.ParameterList(
            nn.Parameter(torch.zeros(1, cfg.hidden_size, dtype=torch.float32), requires_grad=False)
            for _ in range(cfg.num_hidden_layers)
        )
        self.output_query = nn.Parameter(torch.zeros(1, cfg.hidden_size, dtype=torch.float32), requires_grad=False)
        if cfg.is_looped:
            self.message_queries = nn.ParameterList(
                nn.Parameter(torch.zeros(4, cfg.hidden_size, dtype=torch.float32), requires_grad=False)
                for _ in range(len(core))
            )
        else:
            self.message_queries = None
        self.norm_weight = nn.Parameter(torch.ones(1, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False)
        v_rows = self.vocab_end - self.vocab_start
        if self.lm_head_bs_dims is not None:
            k_bulk, k_mid, k_hp = self.lm_head_bs_dims
            self.lm_head_k_bulk = int(k_bulk)
            self.lm_head_k_mid = int(k_mid)
            self.lm_head_k_hp = int(k_hp)
            self.unembed_weight: nn.Parameter | None = None
            self.register_buffer("lm_head_perm", torch.arange(cfg.hidden_size, dtype=torch.int32))
            self.register_buffer("lm_head_w_bulk", torch.zeros(v_rows, k_bulk // 2, dtype=torch.uint8))
            self.register_buffer("lm_head_s_bulk", torch.zeros(v_rows, k_bulk // 16, dtype=torch.uint8))
            self.register_buffer("lm_head_w_bulk_meta", torch.ones(1, dtype=torch.float32))
            self.register_buffer("lm_head_w_mid", torch.zeros(v_rows, k_mid, dtype=torch.uint8))
            self.register_buffer("lm_head_s_mid", torch.zeros(v_rows, k_mid // 32, dtype=torch.uint8))
            self.register_buffer("lm_head_w_hp", torch.zeros(v_rows, k_hp, dtype=torch.bfloat16))
        else:
            self.lm_head_k_bulk = 0
            self.lm_head_k_mid = 0
            self.lm_head_k_hp = 0
            self.unembed_weight = nn.Parameter(
                torch.zeros(v_rows, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
            )

        self._visit_is_local: tuple[bool, ...] = tuple(self.layers[lid].is_local for lid, _ in cfg.visits)
        g_idx, l_idx = 0, 0
        v_pool_idx: list[int] = []
        for is_loc in self._visit_is_local:
            if is_loc:
                v_pool_idx.append(l_idx)
                l_idx += 1
            else:
                v_pool_idx.append(g_idx)
                g_idx += 1
        self._visit_pool_idx: tuple[int, ...] = tuple(v_pool_idx)
        self.n_global_visits: int = g_idx
        self.n_local_visits: int = l_idx

    def _project_logits(self, final_hidden: torch.Tensor, *, softcap: float = 0.0) -> torch.Tensor:
        if self.lm_head_bs_dims is not None:
            return torch.ops.mesh.block_split_linear(
                final_hidden,
                self.lm_head_perm,
                self.lm_head_w_bulk,
                self.lm_head_s_bulk,
                self.lm_head_w_mid,
                self.lm_head_s_mid,
                self.lm_head_w_hp,
                self.lm_head_k_bulk,
                self.lm_head_k_mid,
                self.lm_head_k_hp,
                int(StorageCodec.NVFP4),
                int(StorageCodec.MXFP8),
                float(softcap),
                self.lm_head_w_bulk_meta,
            )
        assert self.unembed_weight is not None
        logits = F.linear(final_hidden, self.unembed_weight)
        if softcap > 0.0:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    def forward(
        self,
        tok: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        tau: torch.Tensor,
        page_codecs: torch.Tensor,
        page_offsets: torch.Tensor,
        kv_pools: torch.Tensor,
        k_conv_states: torch.Tensor,
        v_conv_states: torch.Tensor,
        attn_conv_states: torch.Tensor,
        mlp_conv_states: torch.Tensor,
        pre_k_conv: torch.Tensor | None = None,
        pre_v_conv: torch.Tensor | None = None,
        pre_attn_conv: torch.Tensor | None = None,
        pre_mlp_conv: torch.Tensor | None = None,
        q_positions: torch.Tensor | None = None,
        tree_parent: torch.Tensor | None = None,
        pos_buf: torch.Tensor | None = None,
        anchor_pos_buf: torch.Tensor | None = None,
        stats_buf: torch.Tensor | None = None,
        draft_probs: torch.Tensor | None = None,
        temp_buf: torch.Tensor | None = None,
        local_kv_pools: torch.Tensor | None = None,
        local_slot_mapping: torch.Tensor | None = None,
        local_block_table: torch.Tensor | None = None,
        local_page_codecs: torch.Tensor | None = None,
        local_page_offsets: torch.Tensor | None = None,
        steer_vec: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        t_len = int(tok.shape[0])
        if pre_k_conv is not None and pre_v_conv is not None and pre_attn_conv is not None and pre_mlp_conv is not None:
            n_vis = int(self.cfg.num_layer_visits)
            kv_c = int(k_conv_states.shape[1])
            h_c = int(attn_conv_states.shape[1])
            torch.ops.mesh.sconv_commit(pre_k_conv, None, None, k_conv_states, n_vis, kv_c, t_len, 0)
            torch.ops.mesh.sconv_commit(pre_v_conv, None, None, v_conv_states, n_vis, kv_c, t_len, 0)
            torch.ops.mesh.sconv_commit(pre_attn_conv, None, None, attn_conv_states, n_vis, h_c, t_len, 0)
            torch.ops.mesh.sconv_commit(pre_mlp_conv, None, None, mlp_conv_states, n_vis, h_c, t_len, 0)
        eps = self.cfg.rms_norm_eps
        norm_v = self.cfg.attn_res_normalize_values
        h0 = torch.ops.mesh.rms_norm(F.embedding(tok, self.embed_tokens), self.embed_norm_weight, eps)

        stack_t: torch.Tensor | None = None
        partial = h0
        prelude_stack_len = 0
        prelude_stack_t: torch.Tensor | None = None
        prelude_partial: torch.Tensor | None = None
        bank_blocks: torch.Tensor | None = None
        bank_last: torch.Tensor | None = None

        core_start = self.cfg.loop_core_start
        tap_set = set(self.tap_visits)
        taps_by_visit: dict[int, torch.Tensor] = {}
        kv_share_k: torch.Tensor | None = None
        kv_share_v: torch.Tensor | None = None
        k_sconv_ins: list[torch.Tensor] = []
        v_sconv_ins: list[torch.Tensor] = []
        attn_sconv_ins: list[torch.Tensor] = []
        mlp_sconv_ins: list[torch.Tensor] = []
        ag_qs: list[torch.Tensor] = []
        ag_rs: list[torch.Tensor] = []
        ag_sinks: list[torch.Tensor] = []
        ag_gates: list[torch.Tensor] = []
        ag_attn_gs: list[torch.Tensor] = []

        for visit_idx, (lid, pass_idx) in enumerate(self.cfg.visits):
            layer = self.layers[lid]
            looped = pass_idx > 0
            if self.cfg.is_looped and lid == core_start:
                if not looped:
                    prelude_stack_len = 0 if stack_t is None else int(stack_t.shape[0])
                    prelude_stack_t = stack_t
                    prelude_partial = partial
                else:
                    assert stack_t is not None and prelude_partial is not None
                    n_s = int(stack_t.shape[0])
                    if n_s > prelude_stack_len + 1:
                        bank_blocks = stack_t[prelude_stack_len + 1 : n_s]
                    else:
                        bank_blocks = None
                    bank_last = partial
                    stack_t = prelude_stack_t
                    partial = prelude_partial

            if self.tap_source == "partial" and visit_idx in tap_set:
                taps_by_visit[visit_idx] = partial

            messages: torch.Tensor | None = None
            if stack_t is None and lid == 0:
                if layer.is_local:
                    a0 = torch.ops.mesh.rms_norm(partial, layer.attn_norm_weight[0], eps)
                    x_q, x_k, x_v = a0, a0, a0
                else:
                    x_q = torch.ops.mesh.rms_norm(partial, layer.attn_norm_weight[0], eps)
                    x_k = torch.ops.mesh.rms_norm(partial, layer.attn_norm_weight[1], eps)
                    x_v = torch.ops.mesh.rms_norm(partial, layer.attn_norm_weight[2], eps)
            else:
                q_attn = self.attn_queries[lid - 1]
                if looped:
                    assert bank_last is not None and layer.controllers is not None and self.message_queries is not None
                    dest_mix = torch.ops.mesh.attn_res_mix_q(stack_t, partial, None, q_attn, None, eps, norm_v)
                    mq = self.message_queries[lid - core_start]
                    messages = torch.ops.mesh.attn_res_mix_q(bank_blocks, bank_last, None, mq, None, eps, True)
                    d0 = dest_mix[0]
                    d1 = d0 if layer.is_local else dest_mix[1]
                    d2 = d0 if layer.is_local else dest_mix[2]
                    w0 = layer.attn_norm_weight[0]
                    w1 = w0 if layer.is_local else layer.attn_norm_weight[1]
                    w2 = w0 if layer.is_local else layer.attn_norm_weight[2]
                    x_q = layer.controllers["attn"](d0, messages[0], w0, eps)
                    x_k = layer.controllers["k"](d1, messages[1], w1, eps)
                    x_v = layer.controllers["v"](d2, messages[2], w2, eps)
                else:
                    mixed = torch.ops.mesh.attn_res_mix_q(
                        stack_t, partial, None, q_attn, layer.attn_norm_weight, eps, norm_v
                    )
                    if layer.is_local:
                        x_q = mixed[0]
                        x_k, x_v = x_q, x_q
                    else:
                        x_q, x_k, x_v = mixed[0], mixed[1], mixed[2]

            if self.tap_source == "attn_in" and visit_idx in tap_set:
                taps_by_visit[visit_idx] = x_q

            need_attn_aux = (visit_idx == self.kv_share_visit) or self.return_sconv_inputs
            need_agcache = self.return_agcache_qrs or self.return_attn_g
            if self.swa_split_kv and local_kv_pools is not None:
                pool_i = self._visit_pool_idx[visit_idx]
                if layer.is_local:
                    assert local_page_codecs is not None and local_page_offsets is not None
                    assert local_slot_mapping is not None and local_block_table is not None
                    p_kv = local_kv_pools[pool_i]
                    p_pc, p_po = local_page_codecs, local_page_offsets
                    p_sm, p_bt = local_slot_mapping, local_block_table
                else:
                    p_kv = kv_pools[pool_i]
                    p_pc, p_po = page_codecs, page_offsets
                    p_sm, p_bt = slot_mapping, block_table
            else:
                p_kv = kv_pools[visit_idx]
                p_pc, p_po = page_codecs, page_offsets
                p_sm, p_bt = slot_mapping, block_table
            attn_res_v = layer.attn(
                x_q,
                x_k,
                x_v,
                tau,
                p_kv,
                k_conv_states[visit_idx],
                v_conv_states[visit_idx],
                p_pc,
                p_po,
                p_sm,
                p_bt,
                seq_lens,
                t_len,
                return_aux=need_attn_aux,
                return_agcache=need_agcache,
                q_positions=q_positions,
                tree_parent=tree_parent,
            )
            if need_agcache:
                if need_attn_aux:
                    attn_raw, k_out_v, v_out_v, k_raw_v, v_raw_v, q_out_v, r_out_v, sinks_v, gate_v, attn_g_v = attn_res_v
                    if visit_idx == self.kv_share_visit:
                        kv_share_k = k_out_v
                        kv_share_v = v_out_v
                    if self.return_sconv_inputs:
                        k_sconv_ins.append(k_raw_v)
                        v_sconv_ins.append(v_raw_v)
                        attn_sconv_ins.append(attn_raw)
                else:
                    attn_raw, q_out_v, r_out_v, sinks_v, gate_v, attn_g_v = attn_res_v
                if self.return_agcache_qrs:
                    ag_qs.append(q_out_v)
                    ag_rs.append(r_out_v)
                    ag_sinks.append(sinks_v)
                    ag_gates.append(gate_v)
                if self.return_attn_g:
                    ag_attn_gs.append(attn_g_v)
            elif need_attn_aux:
                attn_raw, k_out_v, v_out_v, k_raw_v, v_raw_v = attn_res_v
                if visit_idx == self.kv_share_visit:
                    kv_share_k = k_out_v
                    kv_share_v = v_out_v
                if self.return_sconv_inputs:
                    k_sconv_ins.append(k_raw_v)
                    v_sconv_ins.append(v_raw_v)
                    attn_sconv_ins.append(attn_raw)
            else:
                attn_raw = attn_res_v
            attn_out = torch.ops.mesh.sconv_update(
                attn_raw, layer.attn_sconv_weight, attn_conv_states[visit_idx], self.cfg.sconv_kernel_size, False, tree_parent
            )

            first_in_block = (lid % self.block_size) == 0
            q_mlp = self.mlp_queries[lid]
            if first_in_block:
                next_stack = partial.unsqueeze(0) if stack_t is None else torch.cat([stack_t, partial.unsqueeze(0)], dim=0)
                mlp_stack_t = next_stack
                mlp_last = attn_out
                mlp_add = None
            else:
                next_stack = stack_t
                mlp_stack_t = stack_t
                mlp_last = partial
                mlp_add = attn_out

            if looped and messages is not None:
                assert layer.controllers is not None
                mlp_dest = torch.ops.mesh.attn_res_mix_q(mlp_stack_t, mlp_last, mlp_add, q_mlp, None, eps, norm_v)[0]
                mlp_in = layer.controllers["mlp"](mlp_dest, messages[3], layer.mlp_norm_weight[0], eps)
            else:
                mlp_in = torch.ops.mesh.attn_res_mix_q(
                    mlp_stack_t, mlp_last, mlp_add, q_mlp, layer.mlp_norm_weight, eps, norm_v
                )[0]

            mlp_raw = layer.mlp(mlp_in)
            if self.return_sconv_inputs:
                mlp_sconv_ins.append(mlp_raw)
            mlp_out = torch.ops.mesh.sconv_update(
                mlp_raw, layer.mlp_sconv_weight, mlp_conv_states[visit_idx], self.cfg.sconv_kernel_size, False, tree_parent
            )

            if first_in_block:
                stack_t = next_stack
                partial = attn_out + mlp_out
            else:
                partial = partial + attn_out + mlp_out
            if self.steer_visit is not None and steer_vec is not None and visit_idx == self.steer_visit:
                partial = partial + steer_vec

        final_hidden_all = torch.ops.mesh.attn_res_mix_q(
            stack_t, partial, None, self.output_query, self.norm_weight, eps, norm_v
        )[0]
        if self.cfg.num_layer_visits in tap_set:
            taps_by_visit[self.cfg.num_layer_visits] = final_hidden_all
        final_hidden = final_hidden_all[t_len - 1 : t_len] if (self.last_token_only and t_len > 1) else final_hidden_all
        if self.verify_in_cb and stats_buf is not None and pos_buf is not None and anchor_pos_buf is not None:
            logits = self._project_logits(final_hidden, softcap=float(self.cfg.final_logit_softcapping))
            out_tok, _out_hid, out_acc_slots, out_sconv_ctrl = torch.ops.mesh.stochastic_sample_verify(
                logits,
                tok,
                final_hidden,
                pos_buf,
                anchor_pos_buf,
                stats_buf,
                0,
                0.0,
                0,
                1.0,
                t_len - 1,
                tree_parent,
                draft_probs,
                temp_buf,
            )
            if self.return_sconv_inputs and pre_k_conv is not None and pre_v_conv is not None and pre_attn_conv is not None and pre_mlp_conv is not None:
                n_vis = int(self.cfg.num_layer_visits)
                kv_c = int(k_conv_states.shape[1])
                h_c = int(attn_conv_states.shape[1])
                torch.ops.mesh.sconv_commit(pre_k_conv, torch.cat(k_sconv_ins, dim=0), out_sconv_ctrl, k_conv_states, n_vis, kv_c, t_len, 2)
                torch.ops.mesh.sconv_commit(pre_v_conv, torch.cat(v_sconv_ins, dim=0), out_sconv_ctrl, v_conv_states, n_vis, kv_c, t_len, 2)
                torch.ops.mesh.sconv_commit(pre_attn_conv, torch.cat(attn_sconv_ins, dim=0), out_sconv_ctrl, attn_conv_states, n_vis, h_c, t_len, 2)
                torch.ops.mesh.sconv_commit(pre_mlp_conv, torch.cat(mlp_sconv_ins, dim=0), out_sconv_ctrl, mlp_conv_states, n_vis, h_c, t_len, 2)
            outs_v: list[torch.Tensor] = [out_tok, out_acc_slots]
            if self.tap_visits:
                outs_v.append(torch.cat([taps_by_visit[v] for v in self.tap_visits], dim=0))
            if self.kv_share_visit >= 0:
                assert kv_share_k is not None and kv_share_v is not None
                outs_v.append(kv_share_k)
                outs_v.append(kv_share_v)
            return tuple(outs_v)
        if self.vocab_parallel:
            logits = self._project_logits(final_hidden, softcap=0.0)
            primary_out = torch.ops.mesh.vocab_argmax(logits, tok, seq_lens, self.vocab_start, False)
        else:
            primary_out = self._project_logits(final_hidden, softcap=float(self.cfg.final_logit_softcapping))
        if (
            not self.tap_visits
            and self.kv_share_visit < 0
            and not self.return_sconv_inputs
            and not self.return_agcache_qrs
            and not self.return_attn_g
        ):
            return primary_out
        outs: list[torch.Tensor] = [primary_out]
        if self.tap_visits:
            outs.append(torch.cat([taps_by_visit[v] for v in self.tap_visits], dim=0))
        if self.kv_share_visit >= 0:
            assert kv_share_k is not None and kv_share_v is not None
            outs.append(kv_share_k)
            outs.append(kv_share_v)
        if self.return_sconv_inputs:
            outs.append(torch.cat(k_sconv_ins, dim=0))
            outs.append(torch.cat(v_sconv_ins, dim=0))
            outs.append(torch.cat(attn_sconv_ins, dim=0))
            outs.append(torch.cat(mlp_sconv_ins, dim=0))
        if self.return_agcache_qrs:
            outs.append(torch.cat(ag_qs, dim=0))
            outs.append(torch.cat(ag_rs, dim=0))
            outs.append(torch.cat(ag_sinks, dim=0))
            outs.append(torch.cat(ag_gates, dim=0))
        if self.return_attn_g:
            outs.append(torch.cat(ag_attn_gs, dim=0))
        return tuple(outs)


class Inkling2BatchedDecodeStep(Inkling2CompiledStep):
    """Zero-copy-shared batched decode step (`B > 1, q_len = 1`) for continuous batching.

    Shares 100% of model weights and paged `kv_pools` / `page_codecs` / `page_offsets`
    zero-copy with the `decode` bucket while giving each batch slot its own row in
    `block_table[B, max_pages]`, `seq_lens[B]`, and per-slot causal SConv ring states
    `[num_layer_visits, B, D, 3]`.
    """

    def __init__(self, cfg: Inkling2CompiledConfig, batch_size: int, **kw: Any) -> None:
        super().__init__(cfg, last_token_only=False, **kw)
        self.batch_size = int(batch_size)

    def forward(
        self,
        tok: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        tau: torch.Tensor,
        page_codecs: torch.Tensor,
        page_offsets: torch.Tensor,
        kv_pools: torch.Tensor,
        k_conv_states: torch.Tensor,
        v_conv_states: torch.Tensor,
        attn_conv_states: torch.Tensor,
        mlp_conv_states: torch.Tensor,
        local_kv_pools: torch.Tensor | None = None,
        local_slot_mapping: torch.Tensor | None = None,
        local_block_table: torch.Tensor | None = None,
        local_page_codecs: torch.Tensor | None = None,
        local_page_offsets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eps = self.cfg.rms_norm_eps
        norm_v = self.cfg.attn_res_normalize_values
        bsz = int(tok.shape[0])
        bt_active = block_table[:bsz] if int(block_table.shape[0]) != bsz else block_table
        local_bt_active = (
            local_block_table[:bsz]
            if (local_block_table is not None and int(local_block_table.shape[0]) != bsz)
            else local_block_table
        )
        h0 = torch.ops.mesh.rms_norm(F.embedding(tok, self.embed_tokens), self.embed_norm_weight, eps)

        stack_t: torch.Tensor | None = None
        partial = h0
        prelude_stack_len = 0
        prelude_stack_t: torch.Tensor | None = None
        prelude_partial: torch.Tensor | None = None
        bank_blocks: torch.Tensor | None = None
        bank_last: torch.Tensor | None = None
        core_start = self.cfg.loop_core_start

        for visit_idx, (lid, pass_idx) in enumerate(self.cfg.visits):
            layer = self.layers[lid]
            looped = pass_idx > 0
            if self.cfg.is_looped and lid == core_start:
                if not looped:
                    prelude_stack_len = 0 if stack_t is None else int(stack_t.shape[0])
                    prelude_stack_t = stack_t
                    prelude_partial = partial
                else:
                    assert stack_t is not None and prelude_partial is not None
                    n_s = int(stack_t.shape[0])
                    bank_blocks = stack_t[prelude_stack_len + 1 : n_s] if n_s > prelude_stack_len + 1 else None
                    bank_last = partial
                    stack_t = prelude_stack_t
                    partial = prelude_partial

            messages: torch.Tensor | None = None
            if stack_t is None and lid == 0:
                if layer.is_local:
                    a0 = torch.ops.mesh.rms_norm(partial, layer.attn_norm_weight[0], eps)
                    x_q, x_k, x_v = a0, a0, a0
                else:
                    x_q = torch.ops.mesh.rms_norm(partial, layer.attn_norm_weight[0], eps)
                    x_k = torch.ops.mesh.rms_norm(partial, layer.attn_norm_weight[1], eps)
                    x_v = torch.ops.mesh.rms_norm(partial, layer.attn_norm_weight[2], eps)
            else:
                q_attn = self.attn_queries[lid - 1]
                if looped:
                    assert bank_last is not None and layer.controllers is not None and self.message_queries is not None
                    dest_mix = torch.ops.mesh.attn_res_mix_q(stack_t, partial, None, q_attn, None, eps, norm_v)
                    mq = self.message_queries[lid - core_start]
                    messages = torch.ops.mesh.attn_res_mix_q(bank_blocks, bank_last, None, mq, None, eps, True)
                    d0 = dest_mix[0]
                    d1 = d0 if layer.is_local else dest_mix[1]
                    d2 = d0 if layer.is_local else dest_mix[2]
                    w0 = layer.attn_norm_weight[0]
                    w1 = w0 if layer.is_local else layer.attn_norm_weight[1]
                    w2 = w0 if layer.is_local else layer.attn_norm_weight[2]
                    x_q = layer.controllers["attn"](d0, messages[0], w0, eps)
                    x_k = layer.controllers["k"](d1, messages[1], w1, eps)
                    x_v = layer.controllers["v"](d2, messages[2], w2, eps)
                else:
                    mixed = torch.ops.mesh.attn_res_mix_q(
                        stack_t, partial, None, q_attn, layer.attn_norm_weight, eps, norm_v
                    )
                    if layer.is_local:
                        x_q = mixed[0]
                        x_k, x_v = x_q, x_q
                    else:
                        x_q, x_k, x_v = mixed[0], mixed[1], mixed[2]

            a = layer.attn
            q_raw = F.linear(x_q, a.wq_du)
            k_raw = F.linear(x_k, a.wk_dv)
            v_raw = F.linear(x_v, a.wv_dv)
            r_raw = F.linear(x_q, a.wr_du)
            gate = F.linear(x_q, a.gate_attn)
            sinks = F.linear(x_q, a.attn_sink_proj)

            kv_dim_local = a.n_kv_local * a.head_dim
            kc_v = k_conv_states[visit_idx]
            vc_v = v_conv_states[visit_idx]
            if int(kc_v.shape[0]) != bsz:
                kc_v = kc_v[:bsz]
                vc_v = vc_v[:bsz]
            kc_in = kc_v[:, :kv_dim_local] if int(kc_v.shape[1]) != kv_dim_local else kc_v
            vc_in = vc_v[:, :kv_dim_local] if int(vc_v.shape[1]) != kv_dim_local else vc_v
            if a.is_local:
                assert a.k_sconv_weight is not None and a.v_sconv_weight is not None
                k_c = torch.ops.mesh.sconv_update(
                    k_raw.unsqueeze(1), a.k_sconv_weight, kc_in, self.cfg.sconv_kernel_size, False
                ).squeeze(1)
                v_c = torch.ops.mesh.sconv_update(
                    v_raw.unsqueeze(1), a.v_sconv_weight, vc_in, self.cfg.sconv_kernel_size, False
                ).squeeze(1)
                tau_eff = None
            else:
                assert (
                    a.k_sconv_static_w is not None
                    and a.k_sconv_weight_proj is not None
                    and a.v_sconv_static_w is not None
                    and a.v_sconv_weight_proj is not None
                )
                k_dyn = F.linear(x_k, a.k_sconv_weight_proj)
                v_dyn = F.linear(x_v, a.v_sconv_weight_proj)
                inv_n = (2 * self.cfg.sconv_kernel_size + 1) ** -0.5
                k_c = torch.ops.mesh.sconv_dynamic_update(
                    k_raw.unsqueeze(1), a.k_sconv_static_w, k_dyn, kc_in, a.n_kv_local, inv_n
                ).squeeze(1)
                v_c = torch.ops.mesh.sconv_dynamic_update(
                    v_raw.unsqueeze(1), a.v_sconv_static_w, v_dyn, vc_in, a.n_kv_local, inv_n
                ).squeeze(1)
                tau_eff = tau

            q_out, k_out, v_out, r_out = torch.ops.mesh.inkling2_qkvr_prep(
                q_raw, k_c, v_c, r_raw, a.q_scale, a.r_scale, tau_eff,
                a.n_q_local, a.n_kv_local, a.head_dim, a.d_rel,
                self.cfg.qk_l2_clip_threshold, self.cfg.rel_l2_clip_threshold, self.cfg.rms_norm_eps,
            )
            if self.swa_split_kv and local_kv_pools is not None:
                pool_i = self._visit_pool_idx[visit_idx]
                if a.is_local:
                    assert local_page_codecs is not None and local_page_offsets is not None
                    assert local_slot_mapping is not None and local_bt_active is not None
                    p_kv = local_kv_pools[pool_i]
                    p_pc, p_po = local_page_codecs, local_page_offsets
                    p_sm, p_bt = local_slot_mapping, local_bt_active
                else:
                    p_kv = kv_pools[pool_i]
                    p_pc, p_po = page_codecs, page_offsets
                    p_sm, p_bt = slot_mapping, bt_active
            else:
                p_kv = kv_pools[visit_idx]
                p_pc, p_po = page_codecs, page_offsets
                p_sm, p_bt = slot_mapping, bt_active
            torch.ops.mesh.kv_compressed_store(
                k_out, v_out, p_kv, p_pc, p_po, p_sm, None, a.head_dim, False
            )
            attn_g = torch.ops.mesh.paged_mixed_attention(
                q_out, r_out, p_kv, p_pc, p_po,
                p_bt, seq_lens, a.rel_logits_proj, sinks, gate, None,
                a.n_q_local, a.n_kv_local, a.head_dim, a.d_rel, a.rel_extent, a.window, a.scale,
                1, False,
            )
            attn_raw = F.linear(attn_g, a.wo_ud)
            if self.world_size > 1 and not a.attn_replicated:
                attn_raw = torch.ops.mesh.all_reduce_sum(attn_raw)
            ac_v = attn_conv_states[visit_idx]
            if int(ac_v.shape[0]) != bsz:
                ac_v = ac_v[:bsz]
            attn_out = torch.ops.mesh.sconv_update(
                attn_raw.unsqueeze(1), layer.attn_sconv_weight, ac_v, self.cfg.sconv_kernel_size, False
            ).squeeze(1)

            first_in_block = (lid % self.block_size) == 0
            q_mlp = self.mlp_queries[lid]
            if first_in_block:
                next_stack = partial.unsqueeze(0) if stack_t is None else torch.cat([stack_t, partial.unsqueeze(0)], dim=0)
                mlp_stack_t, mlp_last, mlp_add = next_stack, attn_out, None
            else:
                next_stack, mlp_stack_t, mlp_last, mlp_add = stack_t, stack_t, partial, attn_out

            if looped and messages is not None:
                assert layer.controllers is not None
                mlp_dest = torch.ops.mesh.attn_res_mix_q(mlp_stack_t, mlp_last, mlp_add, q_mlp, None, eps, norm_v)[0]
                mlp_in = layer.controllers["mlp"](mlp_dest, messages[3], layer.mlp_norm_weight[0], eps)
            else:
                mlp_in = torch.ops.mesh.attn_res_mix_q(
                    mlp_stack_t, mlp_last, mlp_add, q_mlp, layer.mlp_norm_weight, eps, norm_v
                )[0]

            mlp_raw = layer.mlp(mlp_in)
            mc_v = mlp_conv_states[visit_idx]
            if int(mc_v.shape[0]) != bsz:
                mc_v = mc_v[:bsz]
            mlp_out = torch.ops.mesh.sconv_update(
                mlp_raw.unsqueeze(1), layer.mlp_sconv_weight, mc_v, self.cfg.sconv_kernel_size, False
            ).squeeze(1)

            if first_in_block:
                stack_t = next_stack
                partial = attn_out + mlp_out
            else:
                partial = partial + attn_out + mlp_out

        final_hidden = torch.ops.mesh.attn_res_mix_q(
            stack_t, partial, None, self.output_query, self.norm_weight, eps, norm_v
        )[0]
        if self.vocab_parallel:
            logits = self._project_logits(final_hidden, softcap=0.0)
            return torch.ops.mesh.vocab_argmax(logits, tok, seq_lens, self.vocab_start, False)
        return self._project_logits(final_hidden, softcap=float(self.cfg.final_logit_softcapping))


@torch.no_grad()
def load_inkling2_into_compiled(
    model: Inkling2CompiledStep,
    model_dir: str | Path,
) -> int:
    """Zero-blowup streaming HF safetensors loader with TP sharding & native NVFP4/MXFP8.

    If `<model_dir>/rank_{rank}_of_{world_size}.safetensors` exists, loads the pre-sharded
    rank checkpoint directly (zero extra I/O or repacking).
    """
    from safetensors import safe_open

    model_dir = Path(model_dir)
    preshard = model_dir / f"rank_{model.rank}_of_{model.world_size}.safetensors"
    if preshard.exists() and not model.attn_replicated:
        sd = model.state_dict()
        loaded = 0
        with safe_open(str(preshard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in sd:
                    t = f.get_tensor(k)
                    if k == "unembed_weight" and model.vocab_parallel and t.shape[0] != sd[k].shape[0]:
                        t = t[model.vocab_start : model.vocab_end]
                    sd[k].copy_(t)
                    loaded += 1
        return loaded

    cfg = model.cfg
    W = model.world_size
    r = model.rank
    attn_ws = 1 if model.attn_replicated else W
    attn_r = 0 if model.attn_replicated else r
    scale = cfg.hidden_size ** -0.5

    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wm = json.loads(idx_path.read_text())["weight_map"]
        shard_files = sorted(set(wm.values()))
    else:
        shard_files = sorted(
            p.name for p in model_dir.glob("model*.safetensors") if p.name != "mtp.safetensors"
        )

    hq_loc = cfg.num_attention_heads // attn_ws
    hkv_loc = cfg.num_key_value_heads // attn_ws
    q0, q1 = attn_r * hq_loc * cfg.head_dim, (attn_r + 1) * hq_loc * cfg.head_dim
    kv0, kv1 = attn_r * hkv_loc * cfg.head_dim, (attn_r + 1) * hkv_loc * cfg.head_dim
    r0, r1 = attn_r * hq_loc * cfg.d_rel, (attn_r + 1) * hq_loc * cfg.d_rel
    hq0, hq1 = attn_r * hq_loc, (attn_r + 1) * hq_loc
    wk = cfg.sconv_kernel_size
    wp0, wp1 = attn_r * hkv_loc * wk, (attn_r + 1) * hkv_loc * wk
    inter_loc = cfg.intermediate_size // W
    i0, i1 = r * inter_loc, (r + 1) * inter_loc

    # Stash NVFP4 amax + outer_denom per layer until both arrive
    nvfp4_amax: dict[tuple[int, str], torch.Tensor] = {}
    nvfp4_denom: dict[tuple[int, str], torch.Tensor] = {}
    mxfp8_repack_w: dict[tuple[int, str], torch.Tensor] = {}
    mxfp8_repack_s: dict[tuple[int, str], torch.Tensor] = {}
    mxfp8_set = set(cfg.mxfp8_layers)
    cross_q: torch.Tensor | None = None
    cross_kv: torch.Tensor | None = None

    loaded = 0
    for sf in shard_files:
        with safe_open(str(model_dir / sf), framework="pt", device="cpu") as f:
            for k in list(f.keys()):
                if k.startswith("model.visual."):
                    continue
                t = f.get_tensor(k)
                if k == "model.llm.embed.weight":
                    model.embed_tokens.data.copy_(t)
                elif k == "model.llm.embed_norm.weight":
                    model.embed_norm_weight.data.copy_(t)
                elif k == "model.llm.norm.weight":
                    model.norm_weight.data[0].copy_(t)
                elif k == "model.llm.unembed.weight":
                    model.unembed_weight.data.copy_(t[model.vocab_start : model.vocab_end])
                elif k == "model.llm.attn_res.output_query":
                    model.output_query.data.copy_(t.float().view(1, -1) * scale)
                elif k == "model.llm.middle_cycle_cross_pass_queries":
                    cross_q = t.float()
                elif k == "model.llm.middle_cycle_cross_pass_kv_queries":
                    cross_kv = t.float()
                elif k.startswith("model.llm.attn_res.attn_queries."):
                    qi = int(k.split(".")[-1])
                    model.attn_queries[qi].data.copy_(t.float().view(model.attn_queries[qi].shape) * scale)
                elif k.startswith("model.llm.attn_res.mlp_queries."):
                    qi = int(k.split(".")[-1])
                    model.mlp_queries[qi].data.copy_(t.float().view(model.mlp_queries[qi].shape) * scale)
                elif k.startswith("model.llm.layers."):
                    parts = k.split(".")
                    lid = int(parts[3])
                    rest = ".".join(parts[4:])
                    layer = model.layers[lid]
                    if rest in ("attn_norm.weight", "q_input_norm.weight"):
                        layer.attn_norm_weight.data[0].copy_(t)
                    elif rest == "k_input_norm.weight":
                        layer.attn_norm_weight.data[1].copy_(t)
                    elif rest == "v_input_norm.weight":
                        layer.attn_norm_weight.data[2].copy_(t)
                    elif rest == "mlp_norm.weight":
                        layer.mlp_norm_weight.data[0].copy_(t)
                    elif rest == "attn_sconv.weight":
                        layer.attn_sconv_weight.data.copy_(t.squeeze(1))
                    elif rest == "mlp_sconv.weight":
                        layer.mlp_sconv_weight.data.copy_(t.squeeze(1))
                    elif rest.startswith("attn."):
                        sub = rest[5:]
                        a = layer.attn
                        a_ws = 1 if a.attn_replicated else W
                        a_r = 0 if a.attn_replicated else r
                        ahq = cfg.num_attention_heads // a_ws
                        ahkv = cfg.num_key_value_heads // a_ws
                        aq0, aq1 = a_r * ahq * cfg.head_dim, (a_r + 1) * ahq * cfg.head_dim
                        akv0, akv1 = a_r * ahkv * cfg.head_dim, (a_r + 1) * ahkv * cfg.head_dim
                        ar0, ar1 = a_r * ahq * cfg.d_rel, (a_r + 1) * ahq * cfg.d_rel
                        ahq0, ahq1 = a_r * ahq, (a_r + 1) * ahq
                        awp0, awp1 = a_r * ahkv * wk, (a_r + 1) * ahkv * wk
                        if sub == "wq_du.weight":
                            a.wq_du.data.copy_(t[aq0:aq1])
                        elif sub == "wk_dv.weight":
                            a.wk_dv.data.copy_(t[akv0:akv1])
                        elif sub == "wv_dv.weight":
                            a.wv_dv.data.copy_(t[akv0:akv1])
                        elif sub == "wr_du.weight":
                            a.wr_du.data.copy_(t[ar0:ar1])
                        elif sub == "gate_attn.weight":
                            a.gate_attn.data.copy_(t[aq0:aq1])
                        elif sub == "attn_sink_proj.weight":
                            a.attn_sink_proj.data.copy_(t[ahq0:ahq1])
                        elif sub == "wo_ud.weight":
                            a.wo_ud.data.copy_(t[:, aq0:aq1])
                        elif sub == "q_l2_clip.scale":
                            a.q_scale.data.copy_(t[ahq0:ahq1])
                        elif sub == "rel_l2_clip.scale":
                            a.r_scale.data.copy_(t[ahq0:ahq1])
                        elif sub == "rel_logits_proj.proj":
                            a.rel_logits_proj.data.copy_(t)
                        elif sub == "k_sconv.weight" and a.k_sconv_weight is not None:
                            a.k_sconv_weight.data.copy_(t.squeeze(1)[akv0:akv1])
                        elif sub == "v_sconv.weight" and a.v_sconv_weight is not None:
                            a.v_sconv_weight.data.copy_(t.squeeze(1)[akv0:akv1])
                        elif sub == "k_sconv.static_w" and a.k_sconv_static_w is not None:
                            a.k_sconv_static_w.data.copy_(t[:, akv0:akv1])
                        elif sub == "k_sconv.weight_proj" and a.k_sconv_weight_proj is not None:
                            a.k_sconv_weight_proj.data.copy_(t[awp0:awp1])
                        elif sub == "v_sconv.static_w" and a.v_sconv_static_w is not None:
                            a.v_sconv_static_w.data.copy_(t[:, akv0:akv1])
                        elif sub == "v_sconv.weight_proj" and a.v_sconv_weight_proj is not None:
                            a.v_sconv_weight_proj.data.copy_(t[awp0:awp1])
                    elif rest.startswith("controllers.") and layer.controllers is not None:
                        _, sname, pname = rest.split(".")
                        getattr(layer.controllers[sname], pname).data.copy_(t)
                    elif rest.startswith("mlp."):
                        sub = rest[4:]
                        m = layer.mlp
                        if sub == "gate.weight":
                            m.gate_weight.data.copy_(t)
                        elif sub == "gate.bias":
                            m.gate_bias.data.copy_(t.float())
                        elif sub == "experts.w13_weight":
                            raw = t.view(torch.uint8)
                            gw = raw[:, 0::2, :][:, i0:i1, :]
                            uw = raw[:, 1::2, :][:, i0:i1, :]
                            cat_w = torch.cat([gw, uw], dim=1)
                            if lid in mxfp8_set and m.codec != StorageCodec.MXFP8:
                                mxfp8_repack_w[(lid, "w13")] = cat_w.contiguous()
                            else:
                                m.w13_data.data.copy_(cat_w)
                        elif sub == "experts.w13_weight_scale":
                            raw = t.view(torch.uint8)
                            gs = raw[:, 0::2, :][:, i0:i1, :]
                            us = raw[:, 1::2, :][:, i0:i1, :]
                            cat_s = torch.cat([gs, us], dim=1)
                            if lid in mxfp8_set and m.codec != StorageCodec.MXFP8:
                                mxfp8_repack_s[(lid, "w13")] = cat_s.contiguous()
                            else:
                                m.w13_scale.data.copy_(cat_s)
                        elif sub == "experts.w13_weight_amax":
                            nvfp4_amax[(lid, "w13")] = t.float()
                        elif sub == "experts.w13_weight_outer_scale_denominator":
                            nvfp4_denom[(lid, "w13")] = t.float()
                        elif sub == "experts.w2_weight":
                            raw = t.view(torch.uint8)
                            if lid in mxfp8_set and m.codec != StorageCodec.MXFP8:
                                mxfp8_repack_w[(lid, "w2")] = raw[:, :, i0:i1].contiguous()
                            elif m.codec == StorageCodec.NVFP4:
                                m.w2_data.data.copy_(raw[:, :, i0 // 2 : i1 // 2])
                            else:
                                m.w2_data.data.copy_(raw[:, :, i0:i1])
                        elif sub == "experts.w2_weight_scale":
                            raw = t.view(torch.uint8)
                            if lid in mxfp8_set and m.codec != StorageCodec.MXFP8:
                                mxfp8_repack_s[(lid, "w2")] = raw[:, :, i0 // 32 : i1 // 32].contiguous()
                            else:
                                div = 16 if m.codec == StorageCodec.NVFP4 else 32
                                m.w2_scale.data.copy_(raw[:, :, i0 // div : i1 // div])
                        elif sub == "experts.w2_weight_amax":
                            nvfp4_amax[(lid, "w2")] = t.float()
                        elif sub == "experts.w2_weight_outer_scale_denominator":
                            nvfp4_denom[(lid, "w2")] = t.float()
                else:
                    continue
                loaded += 1

    if cfg.is_looped and model.message_queries is not None and cross_q is not None and cross_kv is not None:
        q = cross_q.view(-1, 2, cfg.hidden_size)
        kv = cross_kv.view(-1, 2, cfg.hidden_size)
        for ci in range(len(model.message_queries)):
            stacked = torch.stack((q[ci, 0], kv[ci, 0], kv[ci, 1], q[ci, 1]), dim=0) * scale
            model.message_queries[ci].data.copy_(stacked)

    for (lid, which), amax_t in nvfp4_amax.items():
        denom_t = nvfp4_denom.get((lid, which))
        if denom_t is None:
            continue
        outer = (amax_t / denom_t.clamp_min(1e-12)).reshape(-1)
        m = model.layers[lid].mlp
        if which == "w13" and m.w13_meta is not None:
            m.w13_meta.data.copy_(outer)
        elif which == "w2" and m.w2_meta is not None:
            m.w2_meta.data.copy_(outer)

    if mxfp8_repack_w:
        import ctypes as C
        from .fx_metal import load_libmesh_graph

        lib = load_libmesh_graph()
        lib.mesh_graph_wcodec_pack.argtypes = [
            C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint32,
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint32,
        ]
        lib.mesh_graph_wcodec_pack.restype = C.c_int
        fp8_lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().nan_to_num(0.0)
        for (lid, which), w_u8 in mxfp8_repack_w.items():
            s_u8 = mxfp8_repack_s[(lid, which)]
            m = model.layers[lid].mlp
            dst_d = m.w13_data.data if which == "w13" else m.w2_data.data
            dst_s = m.w13_scale.data if which == "w13" else m.w2_scale.data
            dst_m = m.w13_meta.data if which == "w13" else m.w2_meta.data
            E_n, n_out, k_in = w_u8.shape
            meta_tmp = torch.zeros(max(16, n_out), dtype=torch.float32)
            for eid in range(E_n):
                sc_f = torch.pow(2.0, (s_u8[eid].to(torch.int32) - 127).float())
                w_bf16 = (fp8_lut[w_u8[eid].long()].view(n_out, -1, 32) * sc_f.unsqueeze(-1)).reshape(n_out, k_in).to(torch.bfloat16).contiguous()
                rc = lib.mesh_graph_wcodec_pack(
                    None, int(m.codec), n_out, k_in,
                    w_bf16.data_ptr(), dst_d[eid].data_ptr(), dst_s[eid].data_ptr(), meta_tmp.data_ptr(), 0,
                )
                if rc != 0:
                    raise RuntimeError(f"mesh_graph_wcodec_pack failed rc={rc} on layer {lid} {which} expert {eid}")
                if dst_m is not None:
                    dst_m[eid] = meta_tmp[0]

    return loaded


def stream_inkling2_into_compiled(
    model: Inkling2CompiledStep,
    model_dir: str | Path | None,
    ws: Any,
) -> tuple[int, dict[str, float]]:
    """Stream all Inkling-2 weights from Client A (`ws.source_rank`) to peers over /mesh0 TB5 RDMA.

    Only Client A opens `model_dir` on NVMe; peers [B, C, D, ...] need zero local checkpoint files.
    Uses broadcast for replicated parameters and parallel multi-link scatter for TP-sharded weights.
    """
    from safetensors import safe_open

    cfg = model.cfg
    W = model.world_size
    loaded = 0

    if ws.is_source:
        assert model_dir is not None
        mdir = Path(model_dir)
        idx_path = mdir / "model.safetensors.index.json"
        if idx_path.exists():
            wm = json.loads(idx_path.read_text())["weight_map"]
            shard_files = sorted(set(wm.values()))
        else:
            shard_files = sorted(p.name for p in mdir.glob("model*.safetensors") if p.name != "mtp.safetensors")

        # Load full source tensors into CPU dict once on Client A (or per-rank models for clean slicing).
        # Build all W rank shards cleanly using load_inkling2_into_compiled logic without extra copies:
        # For Inkling-2-Mini (~18 GB total), slicing directly from safetensors -> streaming per param keeps RAM low!
        raw_map: dict[str, tuple[Path, str]] = {}
        for sf in shard_files:
            sp = mdir / sf
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if not k.startswith("model.visual."):
                        raw_map[k] = (sp, k)

        # Open handles lazily (cache open safe_open handles for fast streaming)
        open_handles: dict[Path, Any] = {}
        def _get_raw(k: str) -> torch.Tensor:
            sp, rk = raw_map[k]
            h = open_handles.get(sp)
            if h is None:
                h = safe_open(str(sp), framework="pt", device="cpu")
                open_handles[sp] = h
            return h.get_tensor(rk)

        scale = cfg.hidden_size ** -0.5
        wk = cfg.sconv_kernel_size
        inter_loc = cfg.intermediate_size // W
        v_base = cfg.vocab_size // W

        cross_q = _get_raw("model.llm.middle_cycle_cross_pass_queries").float() if (cfg.is_looped and "model.llm.middle_cycle_cross_pass_queries" in raw_map) else None
        cross_kv = _get_raw("model.llm.middle_cycle_cross_pass_kv_queries").float() if (cfg.is_looped and "model.llm.middle_cycle_cross_pass_kv_queries" in raw_map) else None

        try:
            for name, p in model.named_parameters():
                loaded += 1
                if name == "embed_tokens":
                    ws.bcast_tensor(_get_raw("model.llm.embed.weight"), p.data)
                elif name == "embed_norm_weight":
                    ws.bcast_tensor(_get_raw("model.llm.embed_norm.weight"), p.data)
                elif name == "norm_weight":
                    ws.bcast_tensor(_get_raw("model.llm.norm.weight").view(1, -1), p.data)
                elif name == "output_query":
                    ws.bcast_tensor(_get_raw("model.llm.attn_res.output_query").float().view(1, -1) * scale, p.data)
                elif name == "unembed_weight":
                    t = _get_raw("model.llm.unembed.weight")
                    if model.vocab_parallel:
                        shards = [
                            t[r * v_base : (cfg.vocab_size if r == W - 1 else (r + 1) * v_base)].contiguous()
                            for r in range(W)
                        ]
                        ws.scatter_tensors(shards, p.data)
                    else:
                        ws.bcast_tensor(t, p.data)
                elif name.startswith("attn_queries."):
                    qi = int(name.split(".")[1])
                    t = _get_raw(f"model.llm.attn_res.attn_queries.{qi}").float().view(p.shape) * scale
                    ws.bcast_tensor(t, p.data)
                elif name.startswith("mlp_queries."):
                    qi = int(name.split(".")[1])
                    t = _get_raw(f"model.llm.attn_res.mlp_queries.{qi}").float().view(p.shape) * scale
                    ws.bcast_tensor(t, p.data)
                elif name.startswith("message_queries."):
                    ci = int(name.split(".")[1])
                    assert cross_q is not None and cross_kv is not None
                    q = cross_q.view(-1, 2, cfg.hidden_size)
                    kv = cross_kv.view(-1, 2, cfg.hidden_size)
                    t = torch.stack((q[ci, 0], kv[ci, 0], kv[ci, 1], q[ci, 1]), dim=0) * scale
                    ws.bcast_tensor(t, p.data)
                elif name.startswith("layers."):
                    parts = name.split(".")
                    lid = int(parts[1])
                    rest = ".".join(parts[2:])
                    pfx = f"model.llm.layers.{lid}."
                    layer = model.layers[lid]
                    if rest == "attn_norm_weight":
                        if layer.is_local:
                            t = _get_raw(pfx + "attn_norm.weight").view(1, -1)
                        else:
                            t = torch.stack([
                                _get_raw(pfx + "q_input_norm.weight"),
                                _get_raw(pfx + "k_input_norm.weight"),
                                _get_raw(pfx + "v_input_norm.weight"),
                            ], dim=0)
                        ws.bcast_tensor(t, p.data)
                    elif rest == "mlp_norm_weight":
                        ws.bcast_tensor(_get_raw(pfx + "mlp_norm.weight").view(1, -1), p.data)
                    elif rest == "attn_sconv_weight":
                        ws.bcast_tensor(_get_raw(pfx + "attn_sconv.weight").squeeze(1), p.data)
                    elif rest == "mlp_sconv_weight":
                        ws.bcast_tensor(_get_raw(pfx + "mlp_sconv.weight").squeeze(1), p.data)
                    elif rest.startswith("controllers."):
                        _, sname, pname = rest.split(".")
                        ws.bcast_tensor(_get_raw(f"{pfx}controllers.{sname}.{pname}"), p.data)
                    elif rest.startswith("attn."):
                        sub = rest[5:]
                        is_1p = layer.attn.attn_replicated
                        a_ws = 1 if is_1p else W
                        hq_l = cfg.num_attention_heads // a_ws
                        hkv_l = cfg.num_key_value_heads // a_ws
                        if sub == "rel_logits_proj":
                            ws.bcast_tensor(_get_raw(pfx + "attn.rel_logits_proj.proj"), p.data)
                        elif sub in ("wq_du", "gate_attn"):
                            t = _get_raw(f"{pfx}attn.{sub}.weight")
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[r * hq_l * cfg.head_dim : (r + 1) * hq_l * cfg.head_dim] for r in range(W)], p.data)
                        elif sub in ("wk_dv", "wv_dv"):
                            t = _get_raw(f"{pfx}attn.{sub}.weight")
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[r * hkv_l * cfg.head_dim : (r + 1) * hkv_l * cfg.head_dim] for r in range(W)], p.data)
                        elif sub == "wr_du":
                            t = _get_raw(pfx + "attn.wr_du.weight")
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[r * hq_l * cfg.d_rel : (r + 1) * hq_l * cfg.d_rel] for r in range(W)], p.data)
                        elif sub == "attn_sink_proj":
                            t = _get_raw(pfx + "attn.attn_sink_proj.weight")
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[r * hq_l : (r + 1) * hq_l] for r in range(W)], p.data)
                        elif sub == "wo_ud":
                            t = _get_raw(pfx + "attn.wo_ud.weight")
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[:, r * hq_l * cfg.head_dim : (r + 1) * hq_l * cfg.head_dim].contiguous() for r in range(W)], p.data)
                        elif sub == "q_scale":
                            t = _get_raw(pfx + "attn.q_l2_clip.scale")
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[r * hq_l : (r + 1) * hq_l] for r in range(W)], p.data)
                        elif sub == "r_scale":
                            t = _get_raw(pfx + "attn.rel_l2_clip.scale")
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[r * hq_l : (r + 1) * hq_l] for r in range(W)], p.data)
                        elif sub in ("k_sconv_weight", "v_sconv_weight"):
                            rk = "k_sconv.weight" if sub.startswith("k") else "v_sconv.weight"
                            t = _get_raw(pfx + "attn." + rk).squeeze(1)
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[r * hkv_l * cfg.head_dim : (r + 1) * hkv_l * cfg.head_dim] for r in range(W)], p.data)
                        elif sub in ("k_sconv_static_w", "v_sconv_static_w"):
                            rk = "k_sconv.static_w" if sub.startswith("k") else "v_sconv.static_w"
                            t = _get_raw(pfx + "attn." + rk)
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[:, r * hkv_l * cfg.head_dim : (r + 1) * hkv_l * cfg.head_dim].contiguous() for r in range(W)], p.data)
                        elif sub in ("k_sconv_weight_proj", "v_sconv_weight_proj"):
                            rk = "k_sconv.weight_proj" if sub.startswith("k") else "v_sconv.weight_proj"
                            t = _get_raw(pfx + "attn." + rk)
                            if is_1p:
                                ws.bcast_tensor(t, p.data)
                            else:
                                ws.scatter_tensors([t[r * hkv_l * wk : (r + 1) * hkv_l * wk] for r in range(W)], p.data)
                    elif rest.startswith("mlp."):
                        sub = rest[4:]
                        m = layer.mlp
                        if sub == "gate_weight":
                            ws.bcast_tensor(_get_raw(pfx + "mlp.gate.weight"), p.data)
                        elif sub == "gate_bias":
                            ws.bcast_tensor(_get_raw(pfx + "mlp.gate.bias").float(), p.data)
                        elif sub == "w13_data":
                            raw = _get_raw(pfx + "mlp.experts.w13_weight").view(torch.uint8)
                            shards = [
                                torch.cat([raw[:, 0::2, :][:, r * inter_loc : (r + 1) * inter_loc, :],
                                           raw[:, 1::2, :][:, r * inter_loc : (r + 1) * inter_loc, :]], dim=1).contiguous()
                                for r in range(W)
                            ]
                            ws.scatter_tensors(shards, p.data)
                        elif sub == "w13_scale":
                            raw = _get_raw(pfx + "mlp.experts.w13_weight_scale").view(torch.uint8)
                            shards = [
                                torch.cat([raw[:, 0::2, :][:, r * inter_loc : (r + 1) * inter_loc, :],
                                           raw[:, 1::2, :][:, r * inter_loc : (r + 1) * inter_loc, :]], dim=1).contiguous()
                                for r in range(W)
                            ]
                            ws.scatter_tensors(shards, p.data)
                        elif sub == "w13_meta":
                            amax = _get_raw(pfx + "mlp.experts.w13_weight_amax").float()
                            den = _get_raw(pfx + "mlp.experts.w13_weight_outer_scale_denominator").float()
                            ws.bcast_tensor((amax / den.clamp_min(1e-12)).reshape(-1), p.data)
                        elif sub == "w2_data":
                            raw = _get_raw(pfx + "mlp.experts.w2_weight").view(torch.uint8)
                            div = 2 if m.codec == StorageCodec.NVFP4 else 1
                            shards = [raw[:, :, (r * inter_loc) // div : ((r + 1) * inter_loc) // div].contiguous() for r in range(W)]
                            ws.scatter_tensors(shards, p.data)
                        elif sub == "w2_scale":
                            raw = _get_raw(pfx + "mlp.experts.w2_weight_scale").view(torch.uint8)
                            div = 16 if m.codec == StorageCodec.NVFP4 else 32
                            shards = [raw[:, :, (r * inter_loc) // div : ((r + 1) * inter_loc) // div].contiguous() for r in range(W)]
                            ws.scatter_tensors(shards, p.data)
                        elif sub == "w2_meta":
                            amax = _get_raw(pfx + "mlp.experts.w2_weight_amax").float()
                            den = _get_raw(pfx + "mlp.experts.w2_weight_outer_scale_denominator").float()
                            ws.bcast_tensor((amax / den.clamp_min(1e-12)).reshape(-1), p.data)
        finally:
            open_handles.clear()
    else:
        # Receivers [B, C, D]: ZERO local NVMe reads — receive every parameter in deterministic order via /mesh0 RDMA!
        for name, p in model.named_parameters():
            loaded += 1
            is_sharded = False
            if name == "unembed_weight" and model.vocab_parallel:
                is_sharded = True
            elif name.startswith("layers."):
                parts = name.split(".")
                lid = int(parts[1])
                rest = ".".join(parts[2:])
                if rest.startswith("attn.") and not rest.endswith("rel_logits_proj") and not model.layers[lid].attn.attn_replicated:
                    is_sharded = True
                elif rest in ("mlp.w13_data", "mlp.w13_scale", "mlp.w2_data", "mlp.w2_scale"):
                    is_sharded = True
            if is_sharded:
                ws.scatter_tensors(None, p.data)
            else:
                ws.bcast_tensor(None, p.data)

    ws.flush()
    return loaded, ws.stats()


def default_verify_ladder(max_verify_len: int) -> tuple[int, ...]:
    """Default zero-copy-shared Adaptive-K verify bucket ladder for MoE & dense targets."""
    mv = int(max_verify_len)
    if mv < 2:
        return ()
    if mv >= 8:
        return tuple(sorted({3, 5, mv}))
    if mv >= 5:
        return tuple(sorted({3, mv}))
    return (mv,)


def plan_inkling2_codecs(
    cfg: Inkling2CompiledConfig,
    *,
    node_arch: Any = "m5_ultra",
    cluster: Any = None,
    m: int = 1,
    max_seq_len: int = 4096,
    max_avg_bpe: float = 5.2,
    temperature: float = 0.7,
) -> Any:
    """Solve a globally optimal multi-domain ``NetworkCodecPlan`` for Inkling-2 Mini/Small.

    Models every unique decoder layer's MoE weights alongside its true per-layer KV geometry
    (sliding-window separate K/V for local layers vs full-context global layers) and optional
    cross-node TP wire cuts on ``cluster``.
    """
    from .codec_optimizer import LayerCodecSpec, optimize_network_codecs
    from .codec_registry import DataDomain

    local_set = set(cfg.local_layer_ids)
    mxfp8_set = set(cfg.mxfp8_layers)
    specs: list[LayerCodecSpec] = []
    n_layers = int(cfg.num_hidden_layers)
    for lid in range(n_layers):
        is_local = lid in local_set
        fisher = 1.6 if (lid == 0 or lid == n_layers - 1 or lid in mxfp8_set) else 1.0
        specs.append(
            LayerCodecSpec(
                name=f"layers.{lid}.mlp",
                layer_idx=lid,
                m=max(1, int(m)),
                n=int(cfg.intermediate_size),
                k=int(cfg.hidden_size),
                fisher_sensitivity=fisher,
                domain=DataDomain.WEIGHT,
            )
        )
        specs.append(
            LayerCodecSpec(
                name=f"layers.{lid}.kv",
                layer_idx=lid,
                m=max(1, int(m)),
                n=int(cfg.num_key_value_heads),
                k=int(cfg.head_dim),
                fisher_sensitivity=1.3 if not is_local else 1.0,
                domain=DataDomain.KV_COLD,
                seq_len=max(1, int(max_seq_len)),
                hot_window=min(128, max(16, int(max_seq_len) // 16)),
                kv_mode="sliding" if is_local else "standard",
                kv_storage_factor=1.0,
                window_len=int(cfg.sliding_window_size) if is_local else 0,
            )
        )
    if cluster is not None and cluster.world_size > 1:
        ids = cluster.node_ids
        mid = max(1, len(ids) // 2)
        specs.append(
            LayerCodecSpec(
                name="tp.allreduce",
                layer_idx=0,
                m=max(1, int(m)),
                n=int(cfg.hidden_size),
                k=int(cfg.hidden_size),
                fisher_sensitivity=0.9,
                domain=DataDomain.WIRE_COMM,
                comm_cut_left=ids[:mid],
                comm_cut_right=ids[mid:],
            )
        )
    return optimize_network_codecs(
        specs,
        target=node_arch,
        cluster=cluster,
        max_avg_bpe=max_avg_bpe,
        temperature=temperature,
    )


@torch.no_grad()
def _load_or_pack_block_split_lm_head(
    model_dir: str | Path,
    cfg: Inkling2CompiledConfig,
    *,
    rank: int,
    world_size: int,
    vocab_start: int,
    vocab_end: int,
    target_bpe: float = 7.5,
) -> tuple[dict[str, Any], Path]:
    """Load or pack `<8 bpe` 3-tier BlockSplit LM head into a rank-local safetensors sidecar."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    from .metal_lm_head import pack_metal_block_split_lm_head

    mdir = Path(model_dir)
    bpe_tag = int(round(float(target_bpe) * 10.0))
    st_path = mdir / f"rank_{rank}_of_{world_size}.lm_head_bs_{bpe_tag}.safetensors"
    meta_path = mdir / f"rank_{rank}_of_{world_size}.lm_head_bs_{bpe_tag}.json"
    v_rows = int(vocab_end - vocab_start)

    if st_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if (
                int(meta.get("vocab_start", -1)) == int(vocab_start)
                and int(meta.get("vocab_end", -1)) == int(vocab_end)
                and int(meta.get("hidden_size", -1)) == int(cfg.hidden_size)
                and abs(float(meta.get("target_bpe", -1.0)) - float(target_bpe)) < 1e-6
            ):
                return meta, st_path
        except Exception:
            pass

    preshard = mdir / f"rank_{rank}_of_{world_size}.safetensors"
    unemb: torch.Tensor | None = None
    if preshard.exists():
        with safe_open(str(preshard), framework="pt", device="cpu") as sf:
            if "unembed_weight" in sf.keys():
                t = sf.get_tensor("unembed_weight")
                unemb = t[vocab_start:vocab_end].contiguous() if int(t.shape[0]) != v_rows else t.contiguous()
    if unemb is None:
        idx_path = mdir / "model.safetensors.index.json"
        if idx_path.exists():
            wm = json.loads(idx_path.read_text())["weight_map"]
            shard_files = sorted(set(wm.values()))
        else:
            shard_files = sorted(
                p.name for p in mdir.glob("model*.safetensors") if p.name != "mtp.safetensors"
            )
        for sname in shard_files:
            with safe_open(str(mdir / sname), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    if k in ("lm_head.weight", "unembed_weight", "model.embed_tokens.weight") and unemb is None:
                        raw = sf.get_tensor(k).to(torch.bfloat16)
                        if int(raw.shape[0]) < cfg.padded_vocab_size:
                            padded = torch.zeros((cfg.padded_vocab_size, cfg.hidden_size), dtype=torch.bfloat16)
                            padded[: raw.shape[0]].copy_(raw)
                            raw = padded
                        unemb = raw[vocab_start:vocab_end].contiguous()
                        if k != "model.embed_tokens.weight":
                            break
            if unemb is not None:
                break
    if unemb is None:
        raise FileNotFoundError(f"Could not locate unembed_weight in {mdir} for BlockSplit LM head packing")

    packed = pack_metal_block_split_lm_head(unemb, target_avg_bpe=float(target_bpe))
    del unemb
    tensors = {
        "lm_head_perm": packed.perm.contiguous(),
        "lm_head_w_bulk": packed.w_bulk.contiguous(),
        "lm_head_s_bulk": packed.s_bulk.contiguous(),
        "lm_head_w_bulk_meta": packed.w_bulk_meta.contiguous(),
        "lm_head_w_mid": packed.w_mid.contiguous(),
        "lm_head_s_mid": packed.s_mid.contiguous(),
        "lm_head_w_hp": packed.w_hp.contiguous(),
    }
    save_file(tensors, str(st_path))
    meta = {
        "k_bulk": int(packed.k_bulk),
        "k_mid": int(packed.k_mid),
        "k_hp": int(packed.k_hp),
        "avg_bpe": round(float(packed.avg_bpe), 4),
        "weight_snr_db": round(float(packed.weight_snr_db), 3),
        "vocab_start": int(vocab_start),
        "vocab_end": int(vocab_end),
        "vocab_rows": int(v_rows),
        "hidden_size": int(cfg.hidden_size),
        "target_bpe": float(target_bpe),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta, st_path


def compile_inkling2_buckets(
    model_dir: str | Path | None = None,
    *,
    cfg: Inkling2CompiledConfig | None = None,
    world_size: int = 1,
    rank: int = 0,
    max_seq_len: int = 2048,
    swa_local_max_seq_len: int | None = None,
    page_size: int = 16,
    prefill_chunk: int = 16,
    verify_len: int = 0,
    verify_lens: tuple[int, ...] | list[int] | None = None,
    batch_sizes: tuple[int, ...] | list[int] | None = None,
    comm_id: str = "inkling2",
    wire_mode: str = "gather",
    kv_policy: MixedKVPolicy | None = None,
    uniform_kv_codec: StorageCodec | None = None,
    bos_reserved_pages: int = 64,
    tail_mxfp8_repack: StorageCodec | None = None,
    lm_head_block_split: bool = False,
    lm_head_target_bpe: float = 7.5,
    enable_draft_outputs: bool = False,
    tap_visits: tuple[int, ...] | None = None,
    kv_share_visit: int = -1,
    vocab_parallel: bool = False,
    attn_replicated: bool | str | list[bool] | tuple[bool, ...] = False,
    weight_stream_source: int | None = None,
    verify_in_cb: bool = True,
    use_gpu_tau: bool = True,
) -> dict[str, Any]:
    """Build & compile zero-copy-shared Metal 4 buckets (`decode`, `prefill`, optional `verify`)."""
    from .push_mode_solver import HardwareProfile, inkling2_attn_specs, solve_bucket_push_plan
    from .weight_stream import MeshWeightStream

    ws_client: MeshWeightStream | None = None
    stream_stats: dict[str, float] | None = None
    if weight_stream_source is not None and world_size > 1:
        ws_client = MeshWeightStream(
            world_size, rank, source_rank=int(weight_stream_source), session_id=f"ink_{comm_id}"
        )

    if cfg is None:
        if ws_client is not None:
            from dataclasses import asdict
            cfg_buf = torch.zeros((16384,), dtype=torch.uint8)
            if ws_client.is_source:
                if model_dir is not None and (Path(model_dir) / "config.json").exists():
                    cfg = Inkling2CompiledConfig.from_checkpoint_dir(model_dir)
                else:
                    cfg = Inkling2CompiledConfig.mini()
                raw_cfg = json.dumps(asdict(cfg)).encode("utf-8")
                cfg_buf[:4].view(torch.int32)[0] = len(raw_cfg)
                cfg_buf[4 : 4 + len(raw_cfg)].copy_(torch.frombuffer(bytearray(raw_cfg), dtype=torch.uint8))
            ws_client.bcast_tensor(cfg_buf if ws_client.is_source else None, cfg_buf)
            ws_client.flush()
            if not ws_client.is_source:
                clen = int(cfg_buf[:4].view(torch.int32)[0].item())
                d = json.loads(bytes(cfg_buf[4 : 4 + clen].tolist()).decode("utf-8"))
                d["local_layer_ids"] = tuple(d["local_layer_ids"])
                d["mxfp8_layers"] = tuple(d["mxfp8_layers"])
                cfg = Inkling2CompiledConfig(**d)
        elif model_dir is not None and (Path(model_dir) / "config.json").exists():
            cfg = Inkling2CompiledConfig.from_checkpoint_dir(model_dir)
        else:
            cfg = Inkling2CompiledConfig.mini()
    assert cfg is not None

    if enable_draft_outputs:
        if tap_visits is None:
            tap_visits = (5, 23, 41, 48) if cfg.is_looped else (5, 11, 17, 23, 29, 35, 41, 48)
        if kv_share_visit < 0:
            kv_share_visit = 41
        if verify_lens is None and verify_len <= 1:
            verify_len = 8
    else:
        tap_visits = tuple(tap_visits) if tap_visits is not None else ()

    if verify_lens is not None:
        eff_verify_lens = tuple(sorted({int(v) for v in verify_lens if int(v) > 1}))
    elif verify_len > 1:
        eff_verify_lens = default_verify_ladder(verify_len)
    else:
        eff_verify_lens = ()
    max_verify_len = max(eff_verify_lens) if eff_verify_lens else int(verify_len)

    if isinstance(attn_replicated, str) and attn_replicated.lower() == "auto":
        ispecs = inkling2_attn_specs(cfg)
        pl = solve_bucket_push_plan(
            "decode", ispecs, world_size=world_size, M=max(1, max_verify_len), seq_len=max_seq_len, hw=HardwareProfile.m5_ultra()
        )
        layer_1push = list(pl.layer_1push)
        push_mode_summary = pl.summary_mode
    elif isinstance(attn_replicated, (list, tuple)):
        layer_1push = [bool(x) and (world_size > 1) for x in attn_replicated]
        n1 = sum(1 for x in layer_1push if x)
        push_mode_summary = "1-push" if n1 == len(layer_1push) else ("2-push" if n1 == 0 else f"piecewise({n1}x1p+{len(layer_1push)-n1}x2p)")
    else:
        flag = bool(attn_replicated) and (world_size > 1)
        layer_1push = [flag] * cfg.num_hidden_layers
        push_mode_summary = "1-push" if flag else "2-push"

    any_1push = any(layer_1push)
    attn_ws_max = 1 if any_1push else world_size
    max_pages = max(2, (max_seq_len + page_size - 1) // page_size)
    n_kv_local = cfg.num_key_value_heads // attn_ws_max
    page_bytes_per_side = page_size * n_kv_local * cfg.head_dim * 2

    def _kv_slot_bytes_for_codec(codec: StorageCodec, head_dim: int) -> int:
        n_blks = head_dim // 64
        if codec == StorageCodec.HAD_INT4:
            return n_blks * 34
        if codec == StorageCodec.SEL2_HAD_INT4:
            return n_blks * 42
        if codec == StorageCodec.HAD_INT6:
            return n_blks * 50
        if codec == StorageCodec.SEL2_HAD_INT6:
            return n_blks * 58
        if codec == StorageCodec.HAD_INT8:
            return n_blks * 66
        if codec == StorageCodec.RVQ_27B:
            return n_blks * 34  # RVQ_27B maps to HAD_INT4 unless AOT codebooks attached
        return head_dim * 2

    local_set_cfg = set(cfg.local_layer_ids)
    n_local_visits = sum(1 for lid, _ in cfg.visits if lid in local_set_cfg)
    n_global_visits = len(cfg.visits) - n_local_visits
    swa_split_kv = bool(
        swa_local_max_seq_len is not None
        and int(swa_local_max_seq_len) > 0
        and n_local_visits > 0
        and n_global_visits > 0
    )
    max_local_seq_len = int(swa_local_max_seq_len) if swa_split_kv else int(max_seq_len)
    max_local_pages = max(2, (max_local_seq_len + page_size - 1) // page_size) if swa_split_kv else max_pages

    compact_kv_slots = bool(kv_policy is not None and getattr(kv_policy, "compact_slots", False))
    n_bos_reserved = 0
    local_n_bos_reserved = 0
    eff_bos = StorageCodec.BF16
    eff_body = StorageCodec.BF16

    def _build_offsets(n_pg: int) -> tuple[torch.Tensor, int, int]:
        if compact_kv_slots:
            n_br = min(n_pg, max(1, int(bos_reserved_pages))) if eff_bos != eff_body else 0
            offs: list[int] = []
            cur = 0
            for p_idx in range(n_pg):
                offs.append(cur)
                c_p = eff_bos if p_idx < n_br else eff_body
                sb = _kv_slot_bytes_for_codec(c_p, cfg.head_dim)
                cur += ((page_size * n_kv_local * sb + 255) // 256) * 256
            return torch.tensor(offs, dtype=torch.int64), 2 * cur, n_br
        return torch.arange(n_pg, dtype=torch.int64) * page_bytes_per_side, 2 * n_pg * page_bytes_per_side, 0

    if compact_kv_slots:
        assert kv_policy is not None
        eff_bos = uniform_kv_codec if uniform_kv_codec is not None else kv_policy.bos_codec
        eff_body = uniform_kv_codec if uniform_kv_codec is not None else kv_policy.cold_codec
        if eff_bos == StorageCodec.RVQ_27B:
            eff_bos = StorageCodec.HAD_INT4
        if eff_body == StorageCodec.RVQ_27B:
            eff_body = StorageCodec.HAD_INT4

    page_offsets_init, pool_bytes_per_visit, n_bos_reserved = _build_offsets(max_pages)
    if swa_split_kv:
        local_page_offsets_init, local_pool_bytes_per_visit, local_n_bos_reserved = _build_offsets(max_local_pages)
    else:
        local_page_offsets_init = None
        local_pool_bytes_per_visit = 0
        local_n_bos_reserved = 0

    lm_head_bs_dims: tuple[int, int, int] | None = None
    lm_head_bs_meta: dict[str, Any] | None = None
    lm_head_bs_path: Path | None = None
    if lm_head_block_split and model_dir is not None and (Path(model_dir) / "config.json").exists():
        is_vp_eff = bool(vocab_parallel) and (world_size > 1)
        if is_vp_eff:
            v_base = cfg.vocab_size // world_size
            v_s = rank * v_base
            v_e = cfg.vocab_size if rank == world_size - 1 else (rank + 1) * v_base
        else:
            v_s, v_e = 0, cfg.padded_vocab_size
        lm_head_bs_meta, lm_head_bs_path = _load_or_pack_block_split_lm_head(
            model_dir,
            cfg,
            rank=rank,
            world_size=world_size,
            vocab_start=v_s,
            vocab_end=v_e,
            target_bpe=float(lm_head_target_bpe),
        )
        lm_head_bs_dims = (
            int(lm_head_bs_meta["k_bulk"]),
            int(lm_head_bs_meta["k_mid"]),
            int(lm_head_bs_meta["k_hp"]),
        )

    preshard = (
        Path(model_dir) / f"rank_{rank}_of_{world_size}.safetensors"
        if model_dir is not None
        else None
    )
    use_streaming_meta = (
        ws_client is None and preshard is not None and preshard.exists() and not any_1push
    )

    if use_streaming_meta:
        with torch.device("meta"):
            mod_dec = Inkling2CompiledStep(
                cfg,
                world_size=world_size,
                rank=rank,
                last_token_only=True,
                tail_mxfp8_repack=tail_mxfp8_repack,
                tap_visits=tap_visits,
                kv_share_visit=kv_share_visit,
                vocab_parallel=vocab_parallel,
                attn_replicated=layer_1push,
                lm_head_bs_dims=lm_head_bs_dims,
                swa_split_kv=swa_split_kv,
                use_gpu_tau=use_gpu_tau,
            ).eval()
        loaded = 0
    else:
        mod_dec = Inkling2CompiledStep(
            cfg,
            world_size=world_size,
            rank=rank,
            last_token_only=True,
            tail_mxfp8_repack=tail_mxfp8_repack,
            tap_visits=tap_visits,
            kv_share_visit=kv_share_visit,
            vocab_parallel=vocab_parallel,
            attn_replicated=layer_1push,
            lm_head_bs_dims=lm_head_bs_dims,
            swa_split_kv=swa_split_kv,
            use_gpu_tau=use_gpu_tau,
        ).eval()
        loaded = 0
        if ws_client is not None:
            loaded, stream_stats = stream_inkling2_into_compiled(mod_dec, model_dir, ws_client)
            ws_client.close()
        elif model_dir is not None and (Path(model_dir) / "config.json").exists():
            loaded = load_inkling2_into_compiled(mod_dec, model_dir)
        if lm_head_bs_path is not None:
            from safetensors import safe_open
            sd = mod_dec.state_dict()
            with safe_open(str(lm_head_bs_path), framework="pt", device="cpu") as lsf:
                for k in lsf.keys():
                    if k in sd:
                        sd[k].copy_(lsf.get_tensor(k))
                        loaded += 1

    if kv_policy is None:
        kv_policy = MixedKVPolicy.from_pareto(
            kv_len=max_seq_len,
            n_q=cfg.num_attention_heads // attn_ws_max,
            n_kv=n_kv_local,
            head_dim=cfg.head_dim,
        )

    inp_dev = "meta" if use_streaming_meta else "cpu"
    kv_pool_visits = n_global_visits if swa_split_kv else cfg.num_layer_visits

    def _base_sample_inputs(t_len: int, dev: str) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros((t_len,), dtype=torch.int32, device=dev),
            torch.arange(t_len, dtype=torch.int64, device=dev),
            torch.arange(max_pages, dtype=torch.int32, device=dev).unsqueeze(0),
            torch.tensor([t_len], dtype=torch.int32, device=dev),
            torch.ones((t_len,), dtype=torch.float32, device=dev),
            torch.zeros((max_pages,), dtype=torch.uint8, device=dev),
            torch.arange(max_pages, dtype=torch.int64, device=dev) * page_bytes_per_side,
            torch.zeros((kv_pool_visits, pool_bytes_per_visit), dtype=torch.uint8, device=dev),
            torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16, device=dev),
            torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16, device=dev),
            torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16, device=dev),
            torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16, device=dev),
        )

    def _local_sample_inputs(t_len: int, dev: str) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros((n_local_visits, local_pool_bytes_per_visit), dtype=torch.uint8, device=dev),
            torch.arange(t_len, dtype=torch.int64, device=dev),
            torch.zeros((1, max_pages), dtype=torch.int32, device=dev),
            torch.zeros((max_local_pages,), dtype=torch.uint8, device=dev),
            torch.arange(max_local_pages, dtype=torch.int64, device=dev) * page_bytes_per_side,
        )

    def _sample_inputs(t_len: int) -> tuple[Any, ...]:
        base = _base_sample_inputs(t_len, inp_dev)
        if swa_split_kv:
            return base + (None,) * 11 + _local_sample_inputs(t_len, inp_dev)
        return base

    ep_dec = torch.export.export(mod_dec, _sample_inputs(1))
    if use_streaming_meta:
        from safetensors import safe_open
        with safe_open(str(preshard), framework="pt", device="cpu") as sf:
            loaded = len(list(sf.keys()))
            lm_sf = safe_open(str(lm_head_bs_path), framework="pt", device="cpu") if lm_head_bs_path is not None else None
            lm_keys = set(lm_sf.keys()) if lm_sf is not None else set()
            loaded += len(lm_keys)
            try:
                def _stream_load(k: str) -> torch.Tensor:
                    if lm_sf is not None and k in lm_keys:
                        return lm_sf.get_tensor(k)
                    t = sf.get_tensor(k)
                    if (
                        k == "unembed_weight"
                        and mod_dec.vocab_parallel
                        and mod_dec.unembed_weight is not None
                        and t.shape[0] != mod_dec.unembed_weight.shape[0]
                    ):
                        return t[mod_dec.vocab_start : mod_dec.vocab_end].contiguous()
                    return t
                cg_dec = compile_fx_to_metal(
                    ep_dec,
                    world_size=world_size,
                    rank=rank,
                    comm_id=f"{comm_id}_dec",
                    wire_mode=wire_mode,
                    weight_loader=_stream_load,
                    kv_policy=kv_policy,
                )
            finally:
                if lm_sf is not None:
                    del lm_sf
    else:
        cg_dec = compile_fx_to_metal(
            ep_dec,
            world_size=world_size,
            rank=rank,
            comm_id=f"{comm_id}_dec",
            wire_mode=wire_mode,
            kv_policy=kv_policy,
        )

    # Initialize shared page tables and mixed KV codecs in decode graph's Metal state buffers
    bt_view = cg_dec.state_view("block_table")
    bt_view.copy_(torch.arange(max_pages, dtype=torch.int32).unsqueeze(0))
    po_view = cg_dec.state_view("page_offsets")
    po_view.copy_(page_offsets_init)
    pc_view = cg_dec.state_view("page_codecs")
    if uniform_kv_codec is not None:
        pc_view.fill_(int(uniform_kv_codec))
    elif compact_kv_slots:
        for p in range(max_pages):
            c = eff_bos if p < n_bos_reserved else eff_body
            pc_view[p] = int(c)
    else:
        for p in range(max_pages):
            c = kv_policy.codec_for_page(p, max_pages, has_bos=(p == 0))
            # Map RVQ_27B to HAD_INT4 unless AOT codebooks are attached
            if c == StorageCodec.RVQ_27B:
                c = StorageCodec.HAD_INT4
            pc_view[p] = int(c)

    if swa_split_kv and local_page_offsets_init is not None:
        lbt_view = cg_dec.state_view("local_block_table")
        lbt_view.copy_((torch.arange(max_pages, dtype=torch.int32) % max_local_pages).unsqueeze(0))
        lpo_view = cg_dec.state_view("local_page_offsets")
        lpo_view.copy_(local_page_offsets_init)
        lpc_view = cg_dec.state_view("local_page_codecs")
        if uniform_kv_codec is not None:
            lpc_view.fill_(int(uniform_kv_codec))
        elif compact_kv_slots:
            for p in range(max_local_pages):
                c = eff_bos if p < local_n_bos_reserved else eff_body
                lpc_view[p] = int(c)
        else:
            for p in range(max_local_pages):
                c = kv_policy.codec_for_page(p, max_local_pages, has_bos=(p == 0))
                if c == StorageCodec.RVQ_27B:
                    c = StorageCodec.HAD_INT4
                lpc_view[p] = int(c)

    # Zero-copy share ALL weights + persistent KV/sconv/page-table state buffers into prefill & verify buckets!
    per_step_inputs = {"tok", "slot_mapping", "local_slot_mapping", "seq_lens", "tau"}
    share_map = {k: (cg_dec, k) for k in cg_dec._state_meta if k not in per_step_inputs}

    cg_prefill: CompiledFXMetal | None = None
    prefill_family: CompiledShapeFamily | None = None
    page_table_owner: CompiledFXMetal = cg_dec
    if prefill_chunk >= 3:
        prefill_family = compile_symbolic_shape_family(
            mod_dec,
            _sample_inputs,
            max_size=prefill_chunk,
            min_size=1,
            shared_buffers=share_map,
            world_size=world_size,
            rank=rank,
            comm_id=f"{comm_id}_pre",
            wire_mode=wire_mode,
            kv_policy=kv_policy,
            shared_page_table_from=page_table_owner,
        )
        prefill_family._cache[1] = cg_dec
        cg_prefill = prefill_family.for_size(prefill_chunk)
        if cg_prefill.stats.page_table_bytes > page_table_owner.stats.page_table_bytes:
            page_table_owner = cg_prefill
    elif prefill_chunk > 1:
        ep_pre = torch.export.export(mod_dec, _sample_inputs(prefill_chunk))
        cg_prefill = compile_fx_to_metal(
            ep_pre,
            world_size=world_size,
            rank=rank,
            comm_id=f"{comm_id}_pre",
            wire_mode=wire_mode,
            shared_buffers=share_map,
            kv_policy=kv_policy,
            shared_page_table_from=page_table_owner,
        )
        if cg_prefill.stats.page_table_bytes > page_table_owner.stats.page_table_bytes:
            page_table_owner = cg_prefill

    verify_buckets: dict[int, CompiledFXMetal] = {}
    sconv_commit_buckets: dict[int, CompiledFXMetal] = {}
    use_verify_in_cb = bool(verify_in_cb and enable_draft_outputs and not vocab_parallel)
    if eff_verify_lens:
        class _SconvCommitStep(nn.Module):
            def __init__(self, n_vis: int, kv_c: int, h_c: int, t_len_sc: int) -> None:
                super().__init__()
                self.n_vis = int(n_vis)
                self.kv_c = int(kv_c)
                self.h_c = int(h_c)
                self.t_len_sc = int(t_len_sc)

            def forward(
                self,
                ctrl_buf: torch.Tensor,
                pre_k_conv: torch.Tensor,
                pre_v_conv: torch.Tensor,
                pre_attn_conv: torch.Tensor,
                pre_mlp_conv: torch.Tensor,
                k_sconv_ins: torch.Tensor,
                v_sconv_ins: torch.Tensor,
                attn_sconv_ins: torch.Tensor,
                mlp_sconv_ins: torch.Tensor,
                k_conv_states: torch.Tensor,
                v_conv_states: torch.Tensor,
                attn_conv_states: torch.Tensor,
                mlp_conv_states: torch.Tensor,
            ) -> torch.Tensor:
                torch.ops.mesh.sconv_commit(pre_k_conv, k_sconv_ins, ctrl_buf, k_conv_states, self.n_vis, self.kv_c, self.t_len_sc, 2)
                torch.ops.mesh.sconv_commit(pre_v_conv, v_sconv_ins, ctrl_buf, v_conv_states, self.n_vis, self.kv_c, self.t_len_sc, 2)
                torch.ops.mesh.sconv_commit(pre_attn_conv, attn_sconv_ins, ctrl_buf, attn_conv_states, self.n_vis, self.h_c, self.t_len_sc, 2)
                torch.ops.mesh.sconv_commit(pre_mlp_conv, mlp_sconv_ins, ctrl_buf, mlp_conv_states, self.n_vis, self.h_c, self.t_len_sc, 2)
                return ctrl_buf

        with torch.device("meta"):
            mod_ver = Inkling2CompiledStep(
                cfg,
                world_size=world_size,
                rank=rank,
                last_token_only=False,
                tail_mxfp8_repack=tail_mxfp8_repack,
                tap_visits=tap_visits,
                kv_share_visit=kv_share_visit,
                return_sconv_inputs=enable_draft_outputs,
                vocab_parallel=vocab_parallel,
                attn_replicated=layer_1push,
                verify_in_cb=use_verify_in_cb,
                lm_head_bs_dims=lm_head_bs_dims,
                swa_split_kv=swa_split_kv,
                use_gpu_tau=use_gpu_tau,
            ).eval()
        first_ver_cg: CompiledFXMetal | None = None
        # Compile largest verify bucket FIRST so all smaller verify buckets share ONE MG_BUF_PAGETABLE!
        for vl in sorted(eff_verify_lens, reverse=True):
            base_meta_in = _base_sample_inputs(vl, "meta")
            ver_share = dict(share_map)
            qpos_meta = torch.zeros((vl + 2,), dtype=torch.int32, device="meta")
            tp_meta = torch.zeros((vl,), dtype=torch.int32, device="meta")
            local_meta_tail = _local_sample_inputs(vl, "meta") if swa_split_kv else ()
            if enable_draft_outputs:
                pre_meta = (
                    torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16, device="meta"),
                    torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16, device="meta"),
                    torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16, device="meta"),
                    torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16, device="meta"),
                )
                if use_verify_in_cb:
                    cb_meta = (
                        qpos_meta,
                        tp_meta,
                        torch.zeros((1,), dtype=torch.int32, device="meta"),
                        torch.zeros((1,), dtype=torch.int32, device="meta"),
                        torch.zeros((1, max(16, vl + 4)), dtype=torch.int32, device="meta"),
                        torch.ones((vl,), dtype=torch.float32, device="meta"),
                        torch.zeros((1,), dtype=torch.float32, device="meta"),
                    )
                    meta_ver_inputs = base_meta_in + pre_meta + cb_meta + local_meta_tail
                else:
                    meta_ver_inputs = base_meta_in + pre_meta + (qpos_meta, tp_meta) + ((None,) * 5 + local_meta_tail if swa_split_kv else ())
                if first_ver_cg is not None:
                    for pnm in ("pre_k_conv", "pre_v_conv", "pre_attn_conv", "pre_mlp_conv"):
                        ver_share[pnm] = (first_ver_cg, pnm)
            else:
                meta_ver_inputs = base_meta_in + (None, None, None, None, qpos_meta, tp_meta) + ((None,) * 5 + local_meta_tail if swa_split_kv else ())
            ep_ver = torch.export.export(mod_ver, meta_ver_inputs)
            cg_v = compile_fx_to_metal(
                ep_ver,
                world_size=world_size,
                rank=rank,
                comm_id=f"{comm_id}_ver{vl}",
                wire_mode=wire_mode,
                shared_buffers=ver_share,
                kv_policy=kv_policy,
                shared_page_table_from=page_table_owner,
                page_table_reserve_bytes=(4 * 1024 * 1024) if (enable_draft_outputs and first_ver_cg is None) else 0,
            )
            if cg_v.stats.page_table_bytes > page_table_owner.stats.page_table_bytes:
                page_table_owner = cg_v
            # Initialize linear defaults for q_positions (tree_mask=0) and tree_parent ([-1, 0, 1, ...])
            qp_v = cg_v.state_view("q_positions")
            qp_v.zero_()
            qp_v[:vl].copy_(torch.arange(vl, dtype=torch.int32))
            tp_v = cg_v.state_view("tree_parent")
            tp_v.copy_(torch.arange(-1, vl - 1, dtype=torch.int32))
            verify_buckets[vl] = cg_v
            if first_ver_cg is None:
                first_ver_cg = cg_v
            if enable_draft_outputs and not use_verify_in_cb:
                n_out = len(cg_v._output_meta)
                cg_v.expose_output_as_state(n_out - 4, "k_sconv_ins")
                cg_v.expose_output_as_state(n_out - 3, "v_sconv_ins")
                cg_v.expose_output_as_state(n_out - 2, "attn_sconv_ins")
                cg_v.expose_output_as_state(n_out - 1, "mlp_sconv_ins")
                mod_cm = _SconvCommitStep(cfg.num_layer_visits, n_kv_local * cfg.head_dim, cfg.hidden_size, vl).eval()
                cm_in = (
                    torch.zeros((3,), dtype=torch.int32),
                    torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits * vl, n_kv_local * cfg.head_dim), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits * vl, n_kv_local * cfg.head_dim), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits * vl, cfg.hidden_size), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits * vl, cfg.hidden_size), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16),
                    torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16),
                )
                cm_share = {
                    "pre_k_conv": (cg_v, "pre_k_conv"),
                    "pre_v_conv": (cg_v, "pre_v_conv"),
                    "pre_attn_conv": (cg_v, "pre_attn_conv"),
                    "pre_mlp_conv": (cg_v, "pre_mlp_conv"),
                    "k_sconv_ins": (cg_v, "k_sconv_ins"),
                    "v_sconv_ins": (cg_v, "v_sconv_ins"),
                    "attn_sconv_ins": (cg_v, "attn_sconv_ins"),
                    "mlp_sconv_ins": (cg_v, "mlp_sconv_ins"),
                    "k_conv_states": (cg_dec, "k_conv_states"),
                    "v_conv_states": (cg_dec, "v_conv_states"),
                    "attn_conv_states": (cg_dec, "attn_conv_states"),
                    "mlp_conv_states": (cg_dec, "mlp_conv_states"),
                }
                ep_cm = torch.export.export(mod_cm, cm_in)
                sconv_commit_buckets[vl] = compile_fx_to_metal(
                    ep_cm,
                    world_size=1,
                    rank=0,
                    comm_id=f"{comm_id}_scommit{vl}",
                    wire_mode=wire_mode,
                    shared_buffers=cm_share,
                    shared_page_table_from=page_table_owner,
                )
        verify_buckets = dict(sorted(verify_buckets.items()))
        sconv_commit_buckets = dict(sorted(sconv_commit_buckets.items()))
    cg_verify: CompiledFXMetal | None = verify_buckets[max_verify_len] if max_verify_len in verify_buckets else None

    eff_batch_sizes = tuple(sorted({int(b) for b in (batch_sizes or ()) if int(b) >= 2}))
    batch_decode_buckets: dict[int, CompiledFXMetal] = {}
    batch_decode_family: CompiledShapeFamily | None = None
    if eff_batch_sizes:
        max_bsz = max(eff_batch_sizes)
        per_step_batch = {
            "tok", "slot_mapping", "block_table", "local_slot_mapping", "local_block_table", "seq_lens", "tau",
            "k_conv_states", "v_conv_states", "attn_conv_states", "mlp_conv_states",
        }
        share_map_batch = {k: (cg_dec, k) for k in cg_dec._state_meta if k not in per_step_batch}
        kv_dim_local_max = n_kv_local * cfg.head_dim
        with torch.device("meta"):
            mod_b = Inkling2BatchedDecodeStep(
                cfg,
                batch_size=max_bsz,
                world_size=world_size,
                rank=rank,
                tail_mxfp8_repack=tail_mxfp8_repack,
                vocab_parallel=vocab_parallel,
                attn_replicated=layer_1push,
                lm_head_bs_dims=lm_head_bs_dims,
                swa_split_kv=swa_split_kv,
            ).eval()

        def _batch_meta_inputs(b_active: int, b_backing: int = max_bsz) -> tuple[torch.Tensor, ...]:
            base_b = (
                torch.zeros((b_active,), dtype=torch.int32, device="meta"),
                torch.zeros((b_active,), dtype=torch.int64, device="meta"),
                torch.zeros((b_backing, max_pages), dtype=torch.int32, device="meta"),
                torch.ones((b_active,), dtype=torch.int32, device="meta"),
                torch.ones((b_active,), dtype=torch.float32, device="meta"),
                torch.zeros((max_pages,), dtype=torch.uint8, device="meta"),
                torch.arange(max_pages, dtype=torch.int64, device="meta") * page_bytes_per_side,
                torch.zeros((kv_pool_visits, pool_bytes_per_visit), dtype=torch.uint8, device="meta"),
                torch.zeros((cfg.num_layer_visits, b_backing, kv_dim_local_max, 3), dtype=torch.bfloat16, device="meta"),
                torch.zeros((cfg.num_layer_visits, b_backing, kv_dim_local_max, 3), dtype=torch.bfloat16, device="meta"),
                torch.zeros((cfg.num_layer_visits, b_backing, cfg.hidden_size, 3), dtype=torch.bfloat16, device="meta"),
                torch.zeros((cfg.num_layer_visits, b_backing, cfg.hidden_size, 3), dtype=torch.bfloat16, device="meta"),
            )
            if swa_split_kv:
                return base_b + (
                    torch.zeros((n_local_visits, local_pool_bytes_per_visit), dtype=torch.uint8, device="meta"),
                    torch.zeros((b_active,), dtype=torch.int64, device="meta"),
                    torch.zeros((b_backing, max_pages), dtype=torch.int32, device="meta"),
                    torch.zeros((max_local_pages,), dtype=torch.uint8, device="meta"),
                    torch.arange(max_local_pages, dtype=torch.int64, device="meta") * page_bytes_per_side,
                )
            return base_b

        # Compile max_bsz owner graph allocating ONE shared `[max_bsz, ...]` block_table + sconv bank
        ep_bmax = torch.export.export(mod_b, _batch_meta_inputs(max_bsz, max_bsz))
        cg_bmax = compile_fx_to_metal(
            ep_bmax,
            world_size=world_size,
            rank=rank,
            comm_id=f"{comm_id}_b{max_bsz}",
            wire_mode=wire_mode,
            shared_buffers=share_map_batch,
            kv_policy=kv_policy,
            shared_page_table_from=page_table_owner,
        )
        if cg_bmax.stats.page_table_bytes > page_table_owner.stats.page_table_bytes:
            page_table_owner = cg_bmax
        batch_decode_buckets[max_bsz] = cg_bmax

        # Lift a zero-copy SymbolicShapeFamily for exact `B in [1 .. max_bsz]` sharing the SAME
        # `block_table[max_bsz]` & `*_conv_states[visits, max_bsz]` buffers (zero copies on B transitions!)
        batch_shared_names = ("block_table", "k_conv_states", "v_conv_states", "attn_conv_states", "mlp_conv_states")
        if swa_split_kv:
            batch_shared_names = batch_shared_names + ("local_block_table",)
        if max_bsz >= 4:
            shared_batch_state = dict(share_map_batch)
            for snm in batch_shared_names:
                shared_batch_state[snm] = (cg_bmax, snm)
            probes_b = (3, 5) if max_bsz >= 6 else (2, 3)
            batch_decode_family = compile_symbolic_shape_family(
                mod_b,
                lambda b_act: _batch_meta_inputs(b_act, max_bsz),
                max_size=max_bsz,
                min_size=1,
                probe_sizes=probes_b,
                shared_buffers=shared_batch_state,
                world_size=world_size,
                rank=rank,
                comm_id=f"{comm_id}_b",
                wire_mode=wire_mode,
                kv_policy=kv_policy,
                shared_page_table_from=page_table_owner,
            )
            batch_decode_family._cache[max_bsz] = cg_bmax
            for bsz in eff_batch_sizes:
                batch_decode_buckets[bsz] = batch_decode_family.for_size(bsz)
        else:
            for bsz in eff_batch_sizes:
                if bsz == max_bsz:
                    continue
                ep_b = torch.export.export(mod_b, _batch_meta_inputs(bsz, max_bsz))
                shared_batch_state = dict(share_map_batch)
                for snm in batch_shared_names:
                    shared_batch_state[snm] = (cg_bmax, snm)
                batch_decode_buckets[bsz] = compile_fx_to_metal(
                    ep_b,
                    world_size=world_size,
                    rank=rank,
                    comm_id=f"{comm_id}_b{bsz}",
                    wire_mode=wire_mode,
                    shared_buffers=shared_batch_state,
                    kv_policy=kv_policy,
                    shared_page_table_from=page_table_owner,
                )
        batch_decode_buckets = dict(sorted(batch_decode_buckets.items()))

    return {
        "config": cfg,
        "loaded_tensors": loaded,
        "decode": cg_dec,
        "prefill": cg_prefill,
        "prefill_family": prefill_family,
        "verify": cg_verify,
        "verify_buckets": verify_buckets,
        "sconv_commit_buckets": sconv_commit_buckets,
        "page_table_owner": page_table_owner,
        "verify_in_cb": use_verify_in_cb,
        "gpu_tau": bool(use_gpu_tau),
        "batch_decode_buckets": batch_decode_buckets,
        "batch_decode_family": batch_decode_family,
        "batch_sizes": eff_batch_sizes,
        "max_batch_size": max(eff_batch_sizes) if eff_batch_sizes else 1,
        "prefill_chunk": prefill_chunk,
        "verify_len": max_verify_len,
        "verify_lens": eff_verify_lens,
        "max_seq_len": max_seq_len,
        "swa_split_kv": swa_split_kv,
        "n_global_visits": n_global_visits,
        "n_local_visits": n_local_visits,
        "max_local_seq_len": max_local_seq_len,
        "max_local_pages": max_local_pages,
        "local_pool_bytes_per_visit": local_pool_bytes_per_visit,
        "local_bos_reserved_pages": local_n_bos_reserved,
        "lm_head_block_split": lm_head_bs_dims is not None,
        "lm_head_bs_dims": lm_head_bs_dims,
        "lm_head_avg_bpe": (lm_head_bs_meta.get("avg_bpe") if lm_head_bs_meta is not None else 16.0),
        "lm_head_snr_db": (lm_head_bs_meta.get("weight_snr_db") if lm_head_bs_meta is not None else None),
        "page_size": page_size,
        "page_bytes_per_side": page_bytes_per_side,
        "pool_bytes_per_visit": pool_bytes_per_visit,
        "compact_kv_slots": compact_kv_slots,
        "bos_reserved_pages": n_bos_reserved,
        "kv_policy": kv_policy,
        "tap_visits": tuple(tap_visits),
        "kv_share_visit": kv_share_visit,
        "enable_draft_outputs": enable_draft_outputs,
        "vocab_parallel": bool(vocab_parallel and world_size > 1),
        "rank": int(rank),
        "world_size": int(world_size),
        "attn_replicated": any_1push,
        "layer_1push": tuple(layer_1push),
        "push_mode": push_mode_summary,
        "stream_stats": stream_stats,
        "tail_mxfp8_repack": tail_mxfp8_repack,
        "comm_id": comm_id,
        "wire_mode": wire_mode,
    }


def compile_inkling2_probe_step(
    bundle: dict[str, Any],
    *,
    t_len: int = 1,
    tap_visits: tuple[int, ...] | None = None,
    tap_source: str = "attn_in",
    return_agcache_qrs: bool = True,
    return_attn_g: bool = False,
    steer_visit: int | None = None,
    last_token_only: bool = False,
    comm_id: str | None = None,
) -> CompiledFXMetal:
    """Lazily compile a zero-copy-shared R-Cache + AG-Cache probe graph on top of `bundle["decode"]`.

    Shares 100% of model weights, paged `kv_pools`/`local_kv_pools`, `page_codecs`/`page_offsets`,
    `block_table`/`local_block_table`, and `*_conv_states` zero-copy with `bundle["decode"]`, so
    baseline serving graphs remain completely untouched and zero weight/KV memory is duplicated.
    """
    cfg: Inkling2CompiledConfig = bundle["config"]
    cg_dec: CompiledFXMetal = bundle["decode"]
    page_table_owner: CompiledFXMetal = bundle.get("page_table_owner", cg_dec)
    world_size = int(bundle.get("world_size", 1))
    rank = int(bundle.get("rank", 0))
    layer_1push = tuple(bundle.get("layer_1push") or ([False] * cfg.num_hidden_layers))
    any_1push = bool(bundle.get("attn_replicated", False))
    attn_ws_max = 1 if any_1push else world_size
    n_kv_local = cfg.num_key_value_heads // attn_ws_max
    max_seq_len = int(bundle["max_seq_len"])
    page_size = int(bundle["page_size"])
    max_pages = max(2, (max_seq_len + page_size - 1) // page_size)
    page_bytes_per_side = int(bundle["page_bytes_per_side"])
    pool_bytes_per_visit = int(bundle["pool_bytes_per_visit"])
    swa_split_kv = bool(bundle.get("swa_split_kv", False))
    n_global_visits = int(bundle.get("n_global_visits", cfg.num_layer_visits))
    n_local_visits = int(bundle.get("n_local_visits", 0))
    max_local_pages = int(bundle.get("max_local_pages", max_pages))
    local_pool_bytes_per_visit = int(bundle.get("local_pool_bytes_per_visit", 0))
    kv_pool_visits = n_global_visits if swa_split_kv else cfg.num_layer_visits
    kv_policy = bundle.get("kv_policy")
    tail_mxfp8_repack = bundle.get("tail_mxfp8_repack")
    lm_head_bs_dims = bundle.get("lm_head_bs_dims")
    vocab_parallel = bool(bundle.get("vocab_parallel", False))
    wire_mode = str(bundle.get("wire_mode", "gather"))
    base_comm_id = str(bundle.get("comm_id", "inkling2"))

    eff_taps = tuple(range(cfg.num_layer_visits + 1)) if tap_visits is None else tuple(int(v) for v in tap_visits)
    t_len_i = max(1, int(t_len))

    with torch.device("meta"):
        mod_probe = Inkling2CompiledStep(
            cfg,
            world_size=world_size,
            rank=rank,
            last_token_only=bool(last_token_only),
            tail_mxfp8_repack=tail_mxfp8_repack,
            tap_visits=eff_taps,
            tap_source=tap_source,
            kv_share_visit=-1,
            return_sconv_inputs=False,
            return_agcache_qrs=bool(return_agcache_qrs),
            return_attn_g=bool(return_attn_g),
            steer_visit=steer_visit,
            vocab_parallel=vocab_parallel,
            attn_replicated=layer_1push,
            lm_head_bs_dims=lm_head_bs_dims,
            swa_split_kv=swa_split_kv,
            use_gpu_tau=False,
        ).eval()

    base_meta = (
        torch.zeros((t_len_i,), dtype=torch.int32, device="meta"),
        torch.arange(t_len_i, dtype=torch.int64, device="meta"),
        torch.arange(max_pages, dtype=torch.int32, device="meta").unsqueeze(0),
        torch.tensor([t_len_i], dtype=torch.int32, device="meta"),
        torch.ones((t_len_i,), dtype=torch.float32, device="meta"),
        torch.zeros((max_pages,), dtype=torch.uint8, device="meta"),
        torch.arange(max_pages, dtype=torch.int64, device="meta") * page_bytes_per_side,
        torch.zeros((kv_pool_visits, pool_bytes_per_visit), dtype=torch.uint8, device="meta"),
        torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16, device="meta"),
        torch.zeros((cfg.num_layer_visits, n_kv_local * cfg.head_dim, 3), dtype=torch.bfloat16, device="meta"),
        torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16, device="meta"),
        torch.zeros((cfg.num_layer_visits, cfg.hidden_size, 3), dtype=torch.bfloat16, device="meta"),
    )
    local_meta = (
        (
            torch.zeros((n_local_visits, local_pool_bytes_per_visit), dtype=torch.uint8, device="meta"),
            torch.arange(t_len_i, dtype=torch.int64, device="meta"),
            torch.zeros((1, max_pages), dtype=torch.int32, device="meta"),
            torch.zeros((max_local_pages,), dtype=torch.uint8, device="meta"),
            torch.arange(max_local_pages, dtype=torch.int64, device="meta") * page_bytes_per_side,
        )
        if swa_split_kv
        else (None,) * 5
    )
    steer_meta = (
        (torch.zeros((t_len_i, cfg.hidden_size), dtype=torch.bfloat16, device="meta"),)
        if steer_visit is not None
        else ()
    )
    if swa_split_kv or steer_visit is not None:
        meta_inputs: tuple[Any, ...] = base_meta + (None,) * 11 + local_meta + steer_meta
    else:
        meta_inputs = base_meta

    per_step_inputs = {"tok", "slot_mapping", "local_slot_mapping", "seq_lens", "tau", "steer_vec"}
    share_map = {k: (cg_dec, k) for k in cg_dec._state_meta if k not in per_step_inputs}
    ep_probe = torch.export.export(mod_probe, meta_inputs)
    tag = comm_id or f"{base_comm_id}_probe_t{t_len_i}_ag{int(return_agcache_qrs)}_g{int(return_attn_g)}_sv{steer_visit}"
    cg_probe = compile_fx_to_metal(
        ep_probe,
        world_size=world_size,
        rank=rank,
        comm_id=tag,
        wire_mode=wire_mode,
        shared_buffers=share_map,
        kv_policy=kv_policy,
        shared_page_table_from=page_table_owner,
    )
    if steer_visit is not None and "steer_vec" in cg_probe._state_meta:
        cg_probe.state_view("steer_vec").zero_()
    return cg_probe


def reset_inkling2_state(bundle: dict[str, Any]) -> None:
    cg_dec: CompiledFXMetal = bundle["decode"]
    for nm in ("k_conv_states", "v_conv_states", "attn_conv_states", "mlp_conv_states"):
        cg_dec.state_view(nm).zero_()


def compute_tau(cfg: Inkling2CompiledConfig, positions: list[int]) -> torch.Tensor:
    if cfg.log_scaling_n_floor is None:
        return torch.ones((len(positions),), dtype=torch.float32)
    n_floor = float(cfg.log_scaling_n_floor)
    vals = [1.0 + cfg.log_scaling_alpha * math.log(max(1.0, (p + 1.0) / n_floor)) for p in positions]
    return torch.tensor(vals, dtype=torch.float32)


def _local_slots_for_positions(bundle: dict[str, Any], positions: list[int]) -> list[int]:
    ps = int(bundle.get("page_size", 16))
    mlp = int(bundle.get("max_local_pages", 0))
    if mlp > 0:
        cap = mlp * ps
        return [int(p) % cap for p in positions]
    return [int(p) for p in positions]


def _max_safe_local_step(bundle: dict[str, Any]) -> int | None:
    cg_dec = bundle.get("decode")
    has_local = bool(bundle.get("swa_split_kv", False)) or (
        cg_dec is not None and "local_slot_mapping" in getattr(cg_dec, "_state_meta", {})
    )
    if not has_local:
        return None
    ps = int(bundle.get("page_size", 16))
    mlp = int(bundle.get("max_local_pages", 0))
    cfg = bundle["config"]
    win = int(getattr(cfg, "sliding_window_size", None) or getattr(cfg, "sliding_window", 0) or 0)
    if mlp > 0 and win > 0:
        local_cap = mlp * ps
        if local_cap < win:
            raise ValueError(
                f"Split-KV local ring capacity ({local_cap} = {mlp}*{ps}) "
                f"is smaller than sliding_window_size ({win})"
            )
        return max(1, local_cap - win)
    return None


def run_inkling2_step(
    bundle: dict[str, Any],
    token_ids: list[int],
    start_pos: int,
) -> tuple[torch.Tensor, float]:
    """Run one compiled prefill or decode step; returns `(logits[vocab_size], steady_ms)`."""
    cfg: Inkling2CompiledConfig = bundle["config"]
    cg_pre: CompiledFXMetal | None = bundle.get("prefill")
    prefill_family: CompiledShapeFamily | None = bundle.get("prefill_family")
    cg_dec: CompiledFXMetal = bundle["decode"]
    p_chunk = int(bundle.get("prefill_chunk", 1))
    max_safe = _max_safe_local_step(bundle)
    pos = int(start_pos)
    idx = 0
    total_ms = 0.0
    last_logits: torch.Tensor | None = None

    gpu_tau = bool(bundle.get("gpu_tau", False))
    while idx < len(token_ids):
        rem = len(token_ids) - idx
        fam_cap = min(prefill_family.max_size, max_safe) if (prefill_family is not None and max_safe is not None) else (prefill_family.max_size if prefill_family is not None else 1)
        if prefill_family is not None and rem > 1 and fam_cap > 1:
            step_len = min(rem, fam_cap)
            cg_p = prefill_family.for_size(step_len)
            chunk = token_ids[idx : idx + step_len]
            positions = list(range(pos, pos + step_len))
            cg_p.state_view("tok").copy_(torch.tensor(chunk, dtype=torch.int32))
            cg_p.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
            if "local_slot_mapping" in cg_p._state_meta:
                cg_p.state_view("local_slot_mapping").copy_(
                    torch.tensor(_local_slots_for_positions(bundle, positions), dtype=torch.int64)
                )
            cg_p.state_view("seq_lens").fill_(pos + step_len)
            if not gpu_tau and "tau" in cg_p._state_meta:
                cg_p.state_view("tau").copy_(compute_tau(cfg, positions))
            ms, _, _ = cg_p.run(n_steps=1, warm_steps=0)
            total_ms += ms
            ov0 = cg_p.output_views()[0]
            last_logits = ov0 if ov0.dtype == torch.int32 else ov0[0, : cfg.vocab_size]
            pos += step_len
            idx += step_len
        elif cg_pre is not None and p_chunk > 1 and rem >= p_chunk and (max_safe is None or p_chunk <= max_safe):
            chunk = token_ids[idx : idx + p_chunk]
            positions = list(range(pos, pos + p_chunk))
            cg_pre.state_view("tok").copy_(torch.tensor(chunk, dtype=torch.int32))
            cg_pre.state_view("slot_mapping").copy_(torch.tensor(positions, dtype=torch.int64))
            if "local_slot_mapping" in cg_pre._state_meta:
                cg_pre.state_view("local_slot_mapping").copy_(
                    torch.tensor(_local_slots_for_positions(bundle, positions), dtype=torch.int64)
                )
            cg_pre.state_view("seq_lens").fill_(pos + p_chunk)
            if not gpu_tau and "tau" in cg_pre._state_meta:
                cg_pre.state_view("tau").copy_(compute_tau(cfg, positions))
            ms, _, _ = cg_pre.run(n_steps=1, warm_steps=0)
            total_ms += ms
            ov0 = cg_pre.output_views()[0]
            last_logits = ov0 if ov0.dtype == torch.int32 else ov0[0, : cfg.vocab_size]
            pos += p_chunk
            idx += p_chunk
        else:
            tok_i = int(token_ids[idx])
            cg_dec.state_view("tok").fill_(tok_i)
            cg_dec.state_view("slot_mapping").fill_(pos)
            if "local_slot_mapping" in cg_dec._state_meta:
                cg_dec.state_view("local_slot_mapping").fill_(_local_slots_for_positions(bundle, [pos])[0])
            cg_dec.state_view("seq_lens").fill_(pos + 1)
            if not gpu_tau and "tau" in cg_dec._state_meta:
                cg_dec.state_view("tau").copy_(compute_tau(cfg, [pos]))
            ms, _, _ = cg_dec.run(n_steps=1, warm_steps=0)
            total_ms += ms
            ov0 = cg_dec.output_views()[0]
            last_logits = ov0 if ov0.dtype == torch.int32 else ov0[0, : cfg.vocab_size]
            pos += 1
            idx += 1

    assert last_logits is not None
    return last_logits, total_ms


_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}


class _StreamingSafetensorsWriter:
    """Constant-RAM streaming safetensors writer driven by a `meta` module's state_dict schema."""

    def __init__(self, path: Path, schema: dict[str, tuple[tuple[int, ...], torch.dtype]]):
        import struct

        self.path = path
        self.schema = schema
        header: dict[str, Any] = {}
        self.offsets: dict[str, tuple[int, int]] = {}
        cur = 0
        for name in sorted(schema.keys()):
            shape, dtype = schema[name]
            nbytes = math.prod(shape) * dtype.itemsize
            header[name] = {
                "dtype": _TORCH_TO_ST_DTYPE[dtype],
                "shape": list(shape),
                "data_offsets": [cur, cur + nbytes],
            }
            self.offsets[name] = (cur, nbytes)
            cur += nbytes
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b" " * pad
        self.data_base = 8 + len(hdr_bytes)
        self.total_bytes = self.data_base + cur
        self.fh = open(path, "w+b")
        self.fh.write(struct.pack("<Q", len(hdr_bytes)))
        self.fh.write(hdr_bytes)
        self.fh.truncate(self.total_bytes)
        self.written: set[str] = set()

    def write(self, name: str, tensor: torch.Tensor) -> None:
        import ctypes as C

        if name not in self.schema:
            return
        exp_shape, exp_dt = self.schema[name]
        t = tensor.detach().cpu()
        if t.dtype != exp_dt:
            t = t.to(exp_dt)
        t = t.contiguous()
        if tuple(t.shape) != exp_shape:
            raise ValueError(f"streaming safetensors shape mismatch for {name}: got {tuple(t.shape)} expected {exp_shape}")
        off, nbytes = self.offsets[name]
        self.fh.seek(self.data_base + off)
        if nbytes:
            buf = (C.c_char * nbytes).from_address(t.data_ptr())
            self.fh.write(buf)
        self.written.add(name)

    def write_slice(self, name: str, row_idx: int, tensor: torch.Tensor) -> None:
        import ctypes as C

        if name not in self.schema:
            return
        exp_shape, exp_dt = self.schema[name]
        t = tensor.detach().cpu()
        if t.dtype != exp_dt:
            t = t.to(exp_dt)
        t = t.contiguous()
        sub_shape = exp_shape[1:]
        if tuple(t.shape) != sub_shape:
            raise ValueError(f"streaming safetensors slice mismatch for {name}[{row_idx}]: got {tuple(t.shape)} expected {sub_shape}")
        row_bytes = math.prod(sub_shape) * exp_dt.itemsize
        off, _ = self.offsets[name]
        self.fh.seek(self.data_base + off + row_idx * row_bytes)
        if row_bytes:
            buf = (C.c_char * row_bytes).from_address(t.data_ptr())
            self.fh.write(buf)
        self.written.add(name)

    def close(self) -> None:
        self.fh.flush()
        self.fh.close()


def save_inkling2_rank_shard(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    world_size: int = 4,
    rank: int = 0,
    tail_mxfp8_repack: StorageCodec | None = StorageCodec.NVFP4,
) -> Path:
    """Stream one TP rank shard from a full HF checkpoint directly to a rank safetensors (< 4 GiB RAM)."""
    paths = save_inkling2_rank_shards(
        model_dir, out_dir, world_size=world_size, ranks=[rank], tail_mxfp8_repack=tail_mxfp8_repack
    )
    return paths[rank]


def save_inkling2_rank_shards(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    world_size: int = 4,
    ranks: list[int] | None = None,
    tail_mxfp8_repack: StorageCodec | None = StorageCodec.NVFP4,
) -> dict[int, Path]:
    """Stream one or more TP rank shards in a single pass over the HF checkpoint with < 6 GiB peak RAM."""
    import ctypes as C
    from safetensors import safe_open

    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Inkling2CompiledConfig.from_checkpoint_dir(model_dir)
    target_ranks = list(range(world_size)) if ranks is None else [int(r) for r in ranks]

    writers: dict[int, _StreamingSafetensorsWriter] = {}
    out_paths: dict[int, Path] = {}
    layer_codecs: dict[int, StorageCodec] = {}
    for r in target_ranks:
        with torch.device("meta"):
            mod = Inkling2CompiledStep(
                cfg, world_size=world_size, rank=r, last_token_only=True, tail_mxfp8_repack=tail_mxfp8_repack
            ).eval()
        schema = {k: (tuple(v.shape), v.dtype) for k, v in mod.state_dict().items()}
        if not layer_codecs:
            for lid, layer in enumerate(mod.layers):
                layer_codecs[lid] = layer.mlp.codec
        out_p = out_dir / f"rank_{r}_of_{world_size}.safetensors"
        out_paths[r] = out_p
        writers[r] = _StreamingSafetensorsWriter(out_p, schema)

    W = world_size
    scale = cfg.hidden_size ** -0.5
    hq_loc = cfg.num_attention_heads // W
    hkv_loc = cfg.num_key_value_heads // W
    wk = cfg.sconv_kernel_size
    inter_loc = cfg.intermediate_size // W
    mxfp8_set = set(cfg.mxfp8_layers)

    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wm = json.loads(idx_path.read_text())["weight_map"]
        shard_files = sorted(set(wm.values()))
    else:
        shard_files = sorted(
            p.name for p in model_dir.glob("model*.safetensors") if p.name != "mtp.safetensors"
        )

    nvfp4_amax: dict[tuple[int, str], torch.Tensor] = {}
    nvfp4_denom: dict[tuple[int, str], torch.Tensor] = {}
    mxfp8_w: dict[tuple[int, int, str], torch.Tensor] = {}
    mxfp8_s: dict[tuple[int, int, str], torch.Tensor] = {}
    cross_q: torch.Tensor | None = None
    cross_kv: torch.Tensor | None = None
    repack_lib = None
    fp8_lut: torch.Tensor | None = None

    def _maybe_flush_repack(r: int, lid: int, which: str) -> None:
        nonlocal repack_lib, fp8_lut
        key = (r, lid, which)
        if key not in mxfp8_w or key not in mxfp8_s:
            return
        w_u8 = mxfp8_w.pop(key)
        s_u8 = mxfp8_s.pop(key)
        codec = layer_codecs[lid]
        if repack_lib is None:
            from .fx_metal import load_libmesh_graph
            repack_lib = load_libmesh_graph()
            repack_lib.mesh_graph_wcodec_pack.argtypes = [
                C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint32,
                C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint32,
            ]
            repack_lib.mesh_graph_wcodec_pack.restype = C.c_int
            fp8_lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().nan_to_num(0.0)
        wr = writers[r]
        d_name = f"layers.{lid}.mlp.{which}_data"
        s_name = f"layers.{lid}.mlp.{which}_scale"
        m_name = f"layers.{lid}.mlp.{which}_meta"
        E_n, n_out, k_in = w_u8.shape
        dst_d = torch.empty(wr.schema[d_name][0], dtype=wr.schema[d_name][1])
        dst_s = torch.empty(wr.schema[s_name][0], dtype=wr.schema[s_name][1])
        dst_m = torch.empty(wr.schema[m_name][0], dtype=wr.schema[m_name][1]) if m_name in wr.schema else None
        meta_tmp = torch.zeros(max(16, n_out), dtype=torch.float32)
        assert fp8_lut is not None
        for eid in range(E_n):
            sc_f = torch.pow(2.0, (s_u8[eid].to(torch.int32) - 127).float())
            w_bf16 = (fp8_lut[w_u8[eid].long()].view(n_out, -1, 32) * sc_f.unsqueeze(-1)).reshape(n_out, k_in).to(torch.bfloat16).contiguous()
            rc = repack_lib.mesh_graph_wcodec_pack(
                None, int(codec), n_out, k_in,
                w_bf16.data_ptr(), dst_d[eid].data_ptr(), dst_s[eid].data_ptr(), meta_tmp.data_ptr(), 0,
            )
            if rc != 0:
                raise RuntimeError(f"mesh_graph_wcodec_pack failed rc={rc} on rank {r} layer {lid} {which} expert {eid}")
            if dst_m is not None:
                dst_m[eid] = meta_tmp[0]
        wr.write(d_name, dst_d)
        wr.write(s_name, dst_s)
        if dst_m is not None:
            wr.write(m_name, dst_m)
        del w_u8, s_u8, dst_d, dst_s, dst_m

    try:
        for sf in shard_files:
            with safe_open(str(model_dir / sf), framework="pt", device="cpu") as f:
                for k in list(f.keys()):
                    if k.startswith("model.visual."):
                        continue
                    t = f.get_tensor(k)
                    if k == "model.llm.embed.weight":
                        for wr in writers.values():
                            wr.write("embed_tokens", t)
                    elif k == "model.llm.embed_norm.weight":
                        for wr in writers.values():
                            wr.write("embed_norm_weight", t)
                    elif k == "model.llm.norm.weight":
                        for wr in writers.values():
                            wr.write_slice("norm_weight", 0, t)
                    elif k == "model.llm.unembed.weight":
                        for wr in writers.values():
                            wr.write("unembed_weight", t)
                    elif k == "model.llm.attn_res.output_query":
                        v = t.float().view(1, -1) * scale
                        for wr in writers.values():
                            wr.write("output_query", v)
                    elif k == "model.llm.middle_cycle_cross_pass_queries":
                        cross_q = t.float()
                    elif k == "model.llm.middle_cycle_cross_pass_kv_queries":
                        cross_kv = t.float()
                    elif k.startswith("model.llm.attn_res.attn_queries."):
                        qi = int(k.split(".")[-1])
                        name = f"attn_queries.{qi}"
                        for wr in writers.values():
                            wr.write(name, t.float().view(wr.schema[name][0]) * scale)
                    elif k.startswith("model.llm.attn_res.mlp_queries."):
                        qi = int(k.split(".")[-1])
                        name = f"mlp_queries.{qi}"
                        for wr in writers.values():
                            wr.write(name, t.float().view(wr.schema[name][0]) * scale)
                    elif k.startswith("model.llm.layers."):
                        parts = k.split(".")
                        lid = int(parts[3])
                        rest = ".".join(parts[4:])
                        if rest in ("attn_norm.weight", "q_input_norm.weight"):
                            for wr in writers.values():
                                wr.write_slice(f"layers.{lid}.attn_norm_weight", 0, t)
                        elif rest == "k_input_norm.weight":
                            for wr in writers.values():
                                wr.write_slice(f"layers.{lid}.attn_norm_weight", 1, t)
                        elif rest == "v_input_norm.weight":
                            for wr in writers.values():
                                wr.write_slice(f"layers.{lid}.attn_norm_weight", 2, t)
                        elif rest == "mlp_norm.weight":
                            for wr in writers.values():
                                wr.write_slice(f"layers.{lid}.mlp_norm_weight", 0, t)
                        elif rest == "attn_sconv.weight":
                            sq = t.squeeze(1)
                            for wr in writers.values():
                                wr.write(f"layers.{lid}.attn_sconv_weight", sq)
                        elif rest == "mlp_sconv.weight":
                            sq = t.squeeze(1)
                            for wr in writers.values():
                                wr.write(f"layers.{lid}.mlp_sconv_weight", sq)
                        elif rest.startswith("attn."):
                            sub = rest[5:]
                            for r, wr in writers.items():
                                q0, q1 = r * hq_loc * cfg.head_dim, (r + 1) * hq_loc * cfg.head_dim
                                kv0, kv1 = r * hkv_loc * cfg.head_dim, (r + 1) * hkv_loc * cfg.head_dim
                                r0, r1 = r * hq_loc * cfg.d_rel, (r + 1) * hq_loc * cfg.d_rel
                                hq0, hq1 = r * hq_loc, (r + 1) * hq_loc
                                wp0, wp1 = r * hkv_loc * wk, (r + 1) * hkv_loc * wk
                                pfx = f"layers.{lid}.attn."
                                if sub == "wq_du.weight":
                                    wr.write(pfx + "wq_du", t[q0:q1])
                                elif sub == "wk_dv.weight":
                                    wr.write(pfx + "wk_dv", t[kv0:kv1])
                                elif sub == "wv_dv.weight":
                                    wr.write(pfx + "wv_dv", t[kv0:kv1])
                                elif sub == "wr_du.weight":
                                    wr.write(pfx + "wr_du", t[r0:r1])
                                elif sub == "gate_attn.weight":
                                    wr.write(pfx + "gate_attn", t[q0:q1])
                                elif sub == "attn_sink_proj.weight":
                                    wr.write(pfx + "attn_sink_proj", t[hq0:hq1])
                                elif sub == "wo_ud.weight":
                                    wr.write(pfx + "wo_ud", t[:, q0:q1])
                                elif sub == "q_l2_clip.scale":
                                    wr.write(pfx + "q_scale", t[hq0:hq1])
                                elif sub == "rel_l2_clip.scale":
                                    wr.write(pfx + "r_scale", t[hq0:hq1])
                                elif sub == "rel_logits_proj.proj":
                                    wr.write(pfx + "rel_logits_proj", t)
                                elif sub == "k_sconv.weight":
                                    wr.write(pfx + "k_sconv_weight", t.squeeze(1)[kv0:kv1])
                                elif sub == "v_sconv.weight":
                                    wr.write(pfx + "v_sconv_weight", t.squeeze(1)[kv0:kv1])
                                elif sub == "k_sconv.static_w":
                                    wr.write(pfx + "k_sconv_static_w", t[:, kv0:kv1])
                                elif sub == "k_sconv.weight_proj":
                                    wr.write(pfx + "k_sconv_weight_proj", t[wp0:wp1])
                                elif sub == "v_sconv.static_w":
                                    wr.write(pfx + "v_sconv_static_w", t[:, kv0:kv1])
                                elif sub == "v_sconv.weight_proj":
                                    wr.write(pfx + "v_sconv_weight_proj", t[wp0:wp1])
                        elif rest.startswith("controllers."):
                            _, sname, pname = rest.split(".")
                            name = f"layers.{lid}.controllers.{sname}.{pname}"
                            for wr in writers.values():
                                wr.write(name, t)
                        elif rest.startswith("mlp."):
                            sub = rest[4:]
                            codec = layer_codecs[lid]
                            pfx = f"layers.{lid}.mlp."
                            if sub == "gate.weight":
                                for wr in writers.values():
                                    wr.write(pfx + "gate_weight", t)
                            elif sub == "gate.bias":
                                bf = t.float()
                                for wr in writers.values():
                                    wr.write(pfx + "gate_bias", bf)
                            elif sub == "experts.w13_weight":
                                raw = t.view(torch.uint8)
                                for r, wr in writers.items():
                                    i0, i1 = r * inter_loc, (r + 1) * inter_loc
                                    cat_w = torch.cat([raw[:, 0::2, :][:, i0:i1, :], raw[:, 1::2, :][:, i0:i1, :]], dim=1)
                                    if lid in mxfp8_set and codec != StorageCodec.MXFP8:
                                        mxfp8_w[(r, lid, "w13")] = cat_w.contiguous()
                                        _maybe_flush_repack(r, lid, "w13")
                                    else:
                                        wr.write(pfx + "w13_data", cat_w)
                            elif sub == "experts.w13_weight_scale":
                                raw = t.view(torch.uint8)
                                for r, wr in writers.items():
                                    i0, i1 = r * inter_loc, (r + 1) * inter_loc
                                    cat_s = torch.cat([raw[:, 0::2, :][:, i0:i1, :], raw[:, 1::2, :][:, i0:i1, :]], dim=1)
                                    if lid in mxfp8_set and codec != StorageCodec.MXFP8:
                                        mxfp8_s[(r, lid, "w13")] = cat_s.contiguous()
                                        _maybe_flush_repack(r, lid, "w13")
                                    else:
                                        wr.write(pfx + "w13_scale", cat_s)
                            elif sub == "experts.w13_weight_amax":
                                nvfp4_amax[(lid, "w13")] = t.float()
                            elif sub == "experts.w13_weight_outer_scale_denominator":
                                nvfp4_denom[(lid, "w13")] = t.float()
                            elif sub == "experts.w2_weight":
                                raw = t.view(torch.uint8)
                                for r, wr in writers.items():
                                    i0, i1 = r * inter_loc, (r + 1) * inter_loc
                                    if lid in mxfp8_set and codec != StorageCodec.MXFP8:
                                        mxfp8_w[(r, lid, "w2")] = raw[:, :, i0:i1].contiguous()
                                        _maybe_flush_repack(r, lid, "w2")
                                    elif codec == StorageCodec.NVFP4:
                                        wr.write(pfx + "w2_data", raw[:, :, i0 // 2 : i1 // 2])
                                    else:
                                        wr.write(pfx + "w2_data", raw[:, :, i0:i1])
                            elif sub == "experts.w2_weight_scale":
                                raw = t.view(torch.uint8)
                                for r, wr in writers.items():
                                    i0, i1 = r * inter_loc, (r + 1) * inter_loc
                                    if lid in mxfp8_set and codec != StorageCodec.MXFP8:
                                        mxfp8_s[(r, lid, "w2")] = raw[:, :, i0 // 32 : i1 // 32].contiguous()
                                        _maybe_flush_repack(r, lid, "w2")
                                    else:
                                        div = 16 if codec == StorageCodec.NVFP4 else 32
                                        wr.write(pfx + "w2_scale", raw[:, :, i0 // div : i1 // div])
                            elif sub == "experts.w2_weight_amax":
                                nvfp4_amax[(lid, "w2")] = t.float()
                            elif sub == "experts.w2_weight_outer_scale_denominator":
                                nvfp4_denom[(lid, "w2")] = t.float()
                    del t

        if cfg.is_looped and cross_q is not None and cross_kv is not None:
            q = cross_q.view(-1, 2, cfg.hidden_size)
            kv = cross_kv.view(-1, 2, cfg.hidden_size)
            for ci in range(q.shape[0]):
                stacked = torch.stack((q[ci, 0], kv[ci, 0], kv[ci, 1], q[ci, 1]), dim=0) * scale
                for wr in writers.values():
                    wr.write(f"message_queries.{ci}", stacked)

        for (lid, which), amax_t in nvfp4_amax.items():
            denom_t = nvfp4_denom.get((lid, which))
            if denom_t is None:
                continue
            outer = (amax_t / denom_t.clamp_min(1e-12)).reshape(-1)
            for wr in writers.values():
                wr.write(f"layers.{lid}.mlp.{which}_meta", outer)

        for r, lid, which in list(mxfp8_w.keys()):
            _maybe_flush_repack(r, lid, which)

        # Ensure any unwritten scale/norm defaults (if any) are initialized identically to Inkling2CompiledStep
        for wr in writers.values():
            for name in wr.schema:
                if name not in wr.written and name.endswith(("_meta", "_scale", "norm_weight")):
                    sh, dt = wr.schema[name]
                    wr.write(name, torch.ones(sh, dtype=dt))
    finally:
        for wr in writers.values():
            wr.close()

    for meta_name in ("config.json", "hf_quant_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        src_m = model_dir / meta_name
        dst_m = out_dir / meta_name
        if src_m.exists() and not dst_m.exists():
            dst_m.write_bytes(src_m.read_bytes())
    return out_paths


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Compile and run Inkling-2 over Metal 4 + /mesh0 RDMA")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--comm-id", default="inkling2_live")
    ap.add_argument("--wire-mode", default="gather")
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--prefill-chunk", type=int, default=8)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--uniform-bf16-kv", action="store_true")
    ap.add_argument("--tail-repack", choices=["none", "nvfp4", "had_int6", "lut4_16", "had_int4", "sel2_had_int6"], default="none")
    ap.add_argument("--save-shard-dir", default="")
    ap.add_argument("--save-ranks", default="")
    args = ap.parse_args()

    repack_map = {
        "none": None,
        "nvfp4": StorageCodec.NVFP4,
        "had_int6": StorageCodec.HAD_INT6,
        "lut4_16": StorageCodec.LUT4_16,
        "had_int4": StorageCodec.HAD_INT4,
        "sel2_had_int6": StorageCodec.SEL2_HAD_INT6,
    }
    repack = repack_map[args.tail_repack]

    if args.save_shard_dir:
        t0 = time.perf_counter()
        ranks = [int(x) for x in args.save_ranks.split(",") if x.strip()] if args.save_ranks else [args.rank]
        out_map = save_inkling2_rank_shards(
            args.model_dir, args.save_shard_dir,
            world_size=args.world_size, ranks=ranks, tail_mxfp8_repack=repack,
        )
        for r_i, out_p in sorted(out_map.items()):
            print(f"[rank {r_i}/{args.world_size}] saved {out_p} ({out_p.stat().st_size / (1024**3):.2f} GiB) in {time.perf_counter() - t0:.1f}s", flush=True)
        raise SystemExit(0)

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    bundle = compile_inkling2_buckets(
        args.model_dir,
        world_size=args.world_size,
        rank=args.rank,
        max_seq_len=args.max_seq_len,
        page_size=16,
        prefill_chunk=args.prefill_chunk,
        comm_id=args.comm_id,
        wire_mode=args.wire_mode,
        uniform_kv_codec=StorageCodec.BF16 if args.uniform_bf16_kv else None,
        tail_mxfp8_repack=repack,
    )
    t_compile = time.perf_counter() - t0
    print(f"[rank {args.rank}/{args.world_size}] compiled in {t_compile:.2f}s (stats={bundle['decode'].stats})", flush=True)

    from .agcache_compiled import CompiledLogitsStatsSampler

    cli_sampler = CompiledLogitsStatsSampler(
        vocab_size=int(bundle["config"].vocab_size),
        comm_prefix="inkling2_cli_sampler",
    )
    try:
        prompt_ids = tok.encode(args.prompt)
        reset_inkling2_state(bundle)
        lg0, ms_pre = run_inkling2_step(bundle, prompt_ids, start_pos=0)
        gen_ids = [int(cli_sampler.sample_one(lg0, 0.0)[0])]
        pos = len(prompt_ids)
        times = []
        for _ in range(max(0, args.max_tokens - 1)):
            lg, ms = run_inkling2_step(bundle, [gen_ids[-1]], start_pos=pos)
            times.append(ms)
            gen_ids.append(int(cli_sampler.sample_one(lg, 0.0)[0]))
            pos += 1
        med_ms = sorted(times)[len(times) // 2] if times else 0.0
        if args.rank == 0:
            print(f"[rank 0] prefill({len(prompt_ids)} toks)={ms_pre:.2f} ms, decode_median={med_ms:.2f} ms/tok ({1000.0 / max(med_ms, 1e-6):.2f} tok/s)", flush=True)
            print(f"[rank 0] text={tok.decode(gen_ids)!r}", flush=True)
    finally:
        cli_sampler.close()
        if bundle.get("prefill") is not None:
            bundle["prefill"].close()
        bundle["decode"].close()

