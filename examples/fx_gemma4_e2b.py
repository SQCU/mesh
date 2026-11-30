# End-to-end torch.export FX -> Single Pre-Encoded Native Metal Command Buffer Gemma-4-E2B Runner.
# Supports BF16 & NVFP4 weight codecs, 1-push (35-crossing) & 2-push (70-crossing) TP,
# heterogeneous per-rank TP splits (e.g. TP_SPLITS=7,1), and zero-copy shared MPP NAX prefill + decode!
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "compiler"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from mesh_compiler.fx_metal import compile_fx_to_metal, quantize_nvfp4_2d
from mesh_compiler.numerics_ir import ExecCodomain, StorageCodec
from mesh_compiler.push_mode_solver import HardwareProfile, gemma4_attn_specs, solve_bucket_push_plan
from mesh_compiler.weight_stream import MeshWeightStream


def find_gemma4_snapshot() -> pathlib.Path:
    env_dir = os.environ.get("GEMMA4_DIR")
    if env_dir:
        return pathlib.Path(env_dir)
    hub = pathlib.Path.home() / ".cache" / "huggingface" / "hub" / "models--google--gemma-4-E2B-it" / "snapshots"
    for snap in sorted(hub.iterdir()):
        if (snap / "model.safetensors").exists():
            return snap
    raise FileNotFoundError(f"Could not find google/gemma-4-E2B-it model.safetensors under {hub}")


def _partition_range(total: int, splits: list[float], rank: int, align: int = 1) -> tuple[int, int]:
    """Partition `total` across `len(splits)` ranks proportional to `splits`, aligned to `align`."""
    w_sum = sum(splits)
    starts = [0]
    acc = 0.0
    for r in range(len(splits) - 1):
        acc += splits[r]
        raw = int(round(total * (acc / w_sum)))
        if align > 1:
            raw = max(align, min(total - align * (len(splits) - 1 - r), (raw // align) * align))
        else:
            raw = max(starts[-1] + 1, min(total - (len(splits) - 1 - r), raw))
        starts.append(raw)
    starts.append(total)
    return starts[rank], starts[rank + 1]


def _proportional_freqs(head_dim: int, base: float, factor: float) -> torch.Tensor:
    rope_angles = int(factor * head_dim / 2)
    inv_freq_rotated = 1.0 / (base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
    pad = head_dim // 2 - rope_angles
    if pad > 0:
        inv_freq = torch.cat([inv_freq_rotated, torch.zeros(pad, dtype=torch.float32)])
    else:
        inv_freq = inv_freq_rotated
    freqs = torch.where(inv_freq > 0, 1.0 / inv_freq, torch.full_like(inv_freq, 1e30))
    return freqs.contiguous()


class _CodecLinear(nn.Module):
    """Exportable BF16 or NVFP4 linear layer lowered directly to MG_OP_LINEAR or MG_OP_WCODEC_LINEAR."""

    def __init__(self, w: torch.Tensor, codec: str, meta_only: bool = False) -> None:
        super().__init__()
        self.n_out, self.k_in = int(w.shape[0]), int(w.shape[1])
        use_nvfp4 = (codec == "nvfp4") and (self.k_in % 16 == 0)
        self.codec = "nvfp4" if use_nvfp4 else "bf16"
        if use_nvfp4:
            if meta_only:
                self.w_data = nn.Parameter(torch.empty((self.n_out, self.k_in // 2), dtype=torch.uint8, device="meta"), requires_grad=False)
                self.w_scale = nn.Parameter(torch.empty((self.n_out, self.k_in // 16), dtype=torch.uint8, device="meta"), requires_grad=False)
                self.w_meta = nn.Parameter(torch.empty((1,), dtype=torch.float32, device="meta"), requires_grad=False)
            else:
                wd, ws, wm = quantize_nvfp4_2d(w)
                self.w_data = nn.Parameter(wd, requires_grad=False)
                self.w_scale = nn.Parameter(ws, requires_grad=False)
                self.w_meta = nn.Parameter(wm, requires_grad=False)
        else:
            if meta_only:
                self.weight = nn.Parameter(torch.empty((self.n_out, self.k_in), dtype=w.dtype, device="meta"), requires_grad=False)
            else:
                self.weight = nn.Parameter(w.contiguous(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.codec == "nvfp4":
            return torch.ops.mesh.wcodec_linear(
                x, self.w_data, self.w_scale, self.w_meta,
                int(StorageCodec.NVFP4), int(ExecCodomain.AUTO),
                self.n_out, self.k_in, None, 0.0,
            )
        return F.linear(x, self.weight)


class Gemma4LayerFX(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        cfg: dict,
        tp_rank: int,
        tp_size: int,
        tp_splits: list[float],
        weights: dict[str, torch.Tensor],
        kv_source_idx: int,
        max_seq_sliding: int,
        max_seq_full: int,
        weight_codec: str = "bf16",
        attn_replicated: bool = False,
        q_len: int = 1,
        meta_only: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = cfg["layer_types"][layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.has_kv = layer_idx < cfg["num_hidden_layers"] - cfg["num_kv_shared_layers"]
        self.kv_source_idx = kv_source_idx
        self.head_dim = cfg["head_dim"] if self.is_sliding else cfg["global_head_dim"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.eps = float(cfg["rms_norm_eps"])
        self.window = int(cfg["sliding_window"]) if self.is_sliding else 0
        self.max_seq = max_seq_sliding if self.is_sliding else max_seq_full
        self.tp_size = tp_size
        self.attn_replicated = attn_replicated or (tp_size == 1)
        self.q_len = q_len

        rp = cfg["rope_parameters"][self.layer_type]
        self.rope_base = float(rp["rope_theta"])
        if rp.get("rope_type") == "proportional":
            self.rope_mode = 2
            self.register_buffer("rope_freqs", _proportional_freqs(self.head_dim, self.rope_base, float(rp["partial_rotary_factor"])))
        else:
            self.rope_mode = 1
            self.register_buffer("rope_freqs", torch.ones(self.head_dim // 2, dtype=torch.float32))

        p = f"model.language_model.layers.{layer_idx}."
        total_q_heads = int(cfg["num_attention_heads"])
        wq_full = weights[p + "self_attn.q_proj.weight"]
        wo_full = weights[p + "self_attn.o_proj.weight"]
        if self.attn_replicated:
            self.n_heads = total_q_heads
            wq = wq_full.contiguous()
            wo = wo_full.contiguous()
        else:
            h0, h1 = _partition_range(total_q_heads, tp_splits, tp_rank, align=1)
            self.n_heads = h1 - h0
            wq = wq_full[h0 * self.head_dim : h1 * self.head_dim].contiguous()
            wo = wo_full[:, h0 * self.head_dim : h1 * self.head_dim].contiguous()

        if self.has_kv:
            wk = weights[p + "self_attn.k_proj.weight"]
            wv = weights[p + "self_attn.v_proj.weight"]
            qkv_w = torch.empty((wq.shape[0] + wk.shape[0] + wv.shape[0], wq.shape[1]), dtype=wq.dtype, device="meta") if meta_only else torch.cat([wq, wk, wv], dim=0).contiguous()
            self.k_norm_w = nn.Parameter(weights[p + "self_attn.k_norm.weight"].to("meta") if meta_only else weights[p + "self_attn.k_norm.weight"].contiguous(), requires_grad=False)
        else:
            qkv_w = wq
            self.k_norm_w = nn.Parameter(weights[p + "self_attn.q_norm.weight"].to("meta") if meta_only else weights[p + "self_attn.q_norm.weight"].contiguous(), requires_grad=False)

        self.qkv_proj = _CodecLinear(qkv_w, weight_codec, meta_only=meta_only)
        self.q_norm_w = nn.Parameter(weights[p + "self_attn.q_norm.weight"].to("meta") if meta_only else weights[p + "self_attn.q_norm.weight"].contiguous(), requires_grad=False)
        self.o_proj = _CodecLinear(wo, weight_codec, meta_only=meta_only)
        self.post_attn_ln_w = nn.Parameter(weights[p + "post_attention_layernorm.weight"].to("meta") if meta_only else weights[p + "post_attention_layernorm.weight"].contiguous(), requires_grad=False)
        self.pre_ff_ln_w = nn.Parameter(weights[p + "pre_feedforward_layernorm.weight"].to("meta") if meta_only else weights[p + "pre_feedforward_layernorm.weight"].contiguous(), requires_grad=False)

        wg_full = weights[p + "mlp.gate_proj.weight"]
        wu_full = weights[p + "mlp.up_proj.weight"]
        wd_full = weights[p + "mlp.down_proj.weight"]
        im_tot = int(wg_full.shape[0])
        if tp_size > 1:
            im0, im1 = _partition_range(im_tot, tp_splits, tp_rank, align=64)
        else:
            im0, im1 = 0, im_tot
        self.gate_proj = _CodecLinear(wg_full[im0:im1], weight_codec, meta_only=meta_only)
        self.up_proj = _CodecLinear(wu_full[im0:im1], weight_codec, meta_only=meta_only)
        self.down_proj = _CodecLinear(wd_full[:, im0:im1], weight_codec, meta_only=meta_only)
        self.post_ff_ln_w = nn.Parameter(weights[p + "post_feedforward_layernorm.weight"].to("meta") if meta_only else weights[p + "post_feedforward_layernorm.weight"].contiguous(), requires_grad=False)

        self.ple_gate_w = nn.Parameter(weights[p + "per_layer_input_gate.weight"].to("meta") if meta_only else weights[p + "per_layer_input_gate.weight"].contiguous(), requires_grad=False)
        self.ple_proj = _CodecLinear(weights[p + "per_layer_projection.weight"], weight_codec, meta_only=meta_only)
        self.post_ple_ln_w = nn.Parameter(weights[p + "post_per_layer_input_norm.weight"].to("meta") if meta_only else weights[p + "post_per_layer_input_norm.weight"].contiguous(), requires_grad=False)
        self.layer_scalar = nn.Parameter(weights[p + "layer_scalar"].to("meta") if meta_only else weights[p + "layer_scalar"].contiguous(), requires_grad=False)

    def forward(
        self,
        h: torch.Tensor,
        xn: torch.Tensor,
        pli: torch.Tensor,
        pos: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        next_ln_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qkv = self.qkv_proj(xn)
        h_kv = self.n_kv_heads if self.has_kv else 0
        q = torch.ops.mesh.head_norm_rope_kv(
            qkv, self.q_norm_w, self.k_norm_w, pos, self.rope_freqs,
            self.n_heads, h_kv, self.head_dim, self.rope_mode, self.rope_base,
            self.max_seq, self.window, self.eps, k_cache, v_cache, self.q_len,
        )
        attn_out = torch.ops.mesh.kv_sdpa_decode(
            q, k_cache, v_cache, pos, self.n_heads, self.n_kv_heads,
            self.head_dim, self.max_seq, self.window, 1.0, self.q_len,
        )
        y = self.o_proj(attn_out)
        if not self.attn_replicated:
            y = torch.ops.mesh.all_reduce_sum(y)
        h = h + torch.ops.mesh.rms_norm(y, self.post_attn_ln_w, self.eps)
        hf = torch.ops.mesh.rms_norm(h, self.pre_ff_ln_w, self.eps)

        # GeGLU (automatically fused into MG_OP_GATE_UP_ACT for BF16 or mg_wcodec_nvfp4_gate_up_act_bf16 for NVFP4!)
        act = F.gelu(self.gate_proj(hf), approximate="tanh") * self.up_proj(hf)
        yd = self.down_proj(act)
        if self.tp_size > 1:
            yd = torch.ops.mesh.all_reduce_sum(yd)
        h = h + torch.ops.mesh.rms_norm(yd, self.post_ff_ln_w, self.eps)

        pg = torch.ops.mesh.ple_gate(h, self.ple_gate_w, pli, self.layer_idx)
        pp = self.ple_proj(pg)
        h = (h + torch.ops.mesh.rms_norm(pp, self.post_ple_ln_w, self.eps)) * self.layer_scalar
        xn_next = torch.ops.mesh.rms_norm(h, next_ln_w, self.eps)
        return h, xn_next


class Gemma4DecodeFX(nn.Module):
    """Complete 35-layer Gemma-4-E2B decode or causal prefill step exported via torch.export.export()."""

    def __init__(
        self,
        cfg: dict,
        tp_rank: int,
        tp_size: int,
        weights: dict[str, torch.Tensor],
        batch_size: int,
        ctx_len: int,
        *,
        update_inplace: bool = True,
        weight_codec: str = "bf16",
        lm_head_codec: str | None = None,
        attn_replicated: bool | list[bool] = False,
        tp_splits: list[float] | None = None,
        q_len: int = 1,
        last_token_only: bool = False,
        meta_only: bool = False,
        only_layers_real_attn: set[int] | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_splits = list(tp_splits) if tp_splits is not None else [1.0] * tp_size
        self.q_len = int(q_len)
        self.B = int(batch_size) * self.q_len
        self.n_streams = int(batch_size)
        self.last_token_only = bool(last_token_only)
        self.D = int(cfg["hidden_size"])
        self.L = int(cfg["num_hidden_layers"])
        self.D_pli = int(cfg["hidden_size_per_layer_input"])
        self.eps = float(cfg["rms_norm_eps"])
        self.embed_scale = math.sqrt(float(self.D))
        self.ple_embed_scale = math.sqrt(float(self.D_pli))
        self.ple_proj_scale = 1.0 / math.sqrt(float(self.D))
        self.ple_in_scale = 1.0 / math.sqrt(2.0)
        self.update_inplace = update_inplace

        max_seq_full = max(ctx_len + 256, 2048)
        max_seq_sliding = max_seq_full
        self.max_seq_sliding = max_seq_sliding
        self.max_seq_full = max_seq_full

        def _p(t: torch.Tensor) -> nn.Parameter:
            return nn.Parameter(t.to("meta") if meta_only else t.contiguous(), requires_grad=False)

        self.embed_w = _p(weights["model.language_model.embed_tokens.weight"])
        self.embed_pli_w = _p(weights["model.language_model.embed_tokens_per_layer.weight"])
        self.pli_model_proj = _CodecLinear(weights["model.language_model.per_layer_model_projection.weight"], weight_codec, meta_only=meta_only)
        self.pli_proj_norm_w = _p(weights["model.language_model.per_layer_projection_norm.weight"])
        self.layer0_ln_w = _p(weights["model.language_model.layers.0.input_layernorm.weight"])
        self.final_ln_w = _p(weights["model.language_model.norm.weight"])

        # Vocabulary-parallel unembed shard (supports heterogeneous splits, 64-aligned)
        V = int(weights["model.language_model.embed_tokens.weight"].shape[0])
        if tp_size > 1:
            v0, v1 = _partition_range(V, self.tp_splits, tp_rank, align=64)
        else:
            v0, v1 = 0, V
        self.vocab_offset = v0
        lm_c = lm_head_codec if lm_head_codec is not None else weight_codec
        self.unembed_proj = _CodecLinear(weights["model.language_model.embed_tokens.weight"][v0:v1], lm_c, meta_only=meta_only)

        n_own = self.L - int(cfg["num_kv_shared_layers"])
        last_by_type: dict[str, int] = {}
        kv_source: list[int] = []
        for i in range(self.L):
            lt = cfg["layer_types"][i]
            if i < n_own:
                last_by_type[lt] = i
                kv_source.append(i)
            else:
                kv_source.append(last_by_type[lt])
        self.kv_source = kv_source

        n_kv = int(cfg["num_key_value_heads"])
        dev = "meta" if meta_only else "cpu"
        for i in range(n_own):
            is_sl = cfg["layer_types"][i] == "sliding_attention"
            hd = int(cfg["head_dim"]) if is_sl else int(cfg["global_head_dim"])
            ms = max_seq_sliding if is_sl else max_seq_full
            self.register_buffer(f"k_cache_{i}", torch.zeros((self.n_streams, n_kv, ms, hd), dtype=torch.bfloat16, device=dev))
            self.register_buffer(f"v_cache_{i}", torch.zeros((self.n_streams, n_kv, ms, hd), dtype=torch.bfloat16, device=dev))

        if isinstance(attn_replicated, (list, tuple)):
            self.layer_1push = [bool(x) or (tp_size == 1) for x in attn_replicated]
        else:
            self.layer_1push = [bool(attn_replicated) or (tp_size == 1)] * self.L
        real_attn = only_layers_real_attn or set()
        self.layers = nn.ModuleList([
            Gemma4LayerFX(
                i, cfg, tp_rank, tp_size, self.tp_splits, weights, kv_source[i],
                max_seq_sliding, max_seq_full,
                weight_codec=weight_codec, attn_replicated=self.layer_1push[i], q_len=self.q_len,
                meta_only=(meta_only and (i not in real_attn)),
            )
            for i in range(self.L)
        ])
        self.next_ln_weights = nn.ParameterList([
            _p(
                weights[f"model.language_model.layers.{i + 1}.input_layernorm.weight"]
                if i + 1 < self.L
                else weights["model.language_model.norm.weight"]
            )
            for i in range(self.L)
        ])

    def forward(self, tok: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = F.embedding(tok, self.embed_w) * self.embed_scale
        pli_emb = F.embedding(tok, self.embed_pli_w) * self.ple_embed_scale
        pli_proj = self.pli_model_proj(h) * self.ple_proj_scale
        pli_proj = torch.ops.mesh.rms_norm(
            pli_proj.reshape(self.B * self.L, self.D_pli), self.pli_proj_norm_w, self.eps
        ).reshape(self.B, self.L, self.D_pli)
        pli = (pli_proj + pli_emb.reshape(self.B, self.L, self.D_pli)) * self.ple_in_scale

        xn = torch.ops.mesh.rms_norm(h, self.layer0_ln_w, self.eps)
        for i, layer in enumerate(self.layers):
            src = self.kv_source[i]
            kc = getattr(self, f"k_cache_{src}")
            vc = getattr(self, f"v_cache_{src}")
            h, xn = layer(h, xn, pli, pos, kc, vc, self.next_ln_weights[i])

        xn_out = xn[self.B - 1 : self.B] if (self.last_token_only and self.B > 1) else xn
        logits = self.unembed_proj(xn_out)
        tok_upd = tok[self.B - 1 : self.B] if (self.last_token_only and self.B > 1) else tok
        next_tok = torch.ops.mesh.vocab_argmax(logits, tok_upd, pos, self.vocab_offset, self.update_inplace)
        return next_tok


def load_text_weights(snap: pathlib.Path) -> tuple[dict, dict[str, torch.Tensor]]:
    cfg = json.loads((snap / "config.json").read_text())["text_config"]
    weights: dict[str, torch.Tensor] = {}
    with safe_open(str(snap / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.language_model."):
                weights[k] = f.get_tensor(k)
    return cfg, weights


def _stream_gemma4_mod_weights(
    mod: Gemma4DecodeFX,
    cfg: dict,
    weights: dict[str, torch.Tensor] | None,
    ws: MeshWeightStream,
    tp_splits: list[float],
    weight_codec: str,
    lm_head_codec: str,
    layer_1push: list[bool],
) -> dict[str, float]:
    """Stream every Gemma-4-E2B parameter from Client A (source_rank) to peers over /mesh0 TB5 RDMA."""
    world = ws.world_size
    if world <= 1:
        return {"bytes_sent": 0, "bytes_recv": 0, "elapsed_ms": 0.0, "gb_s": 0.0}

    # Client A builds all ranks' quantized/sliced parameter dicts once; peers hold empty CPU tensors!
    rank_sds: list[dict[str, torch.Tensor]] | None = None
    if ws.is_source:
        assert weights is not None
        rank_sds = []
        for r in range(world):
            if r == ws.rank:
                rank_sds.append({k: p.data for k, p in mod.named_parameters()})
            else:
                mr = Gemma4DecodeFX(
                    cfg, r, world, weights, batch_size=1, ctx_len=16,
                    update_inplace=False, weight_codec=weight_codec, lm_head_codec=lm_head_codec,
                    attn_replicated=layer_1push, tp_splits=tp_splits,
                )
                rank_sds.append({k: p.data for k, p in mr.named_parameters()})

    for name, p in mod.named_parameters():
        # Sharded across TP ranks: gate_proj, up_proj, down_proj, unembed_proj, and non-1push qkv/o
        is_sharded = (
            ".gate_proj." in name
            or ".up_proj." in name
            or ".down_proj." in name
            or name.startswith("unembed_proj.")
            or (
                (".qkv_proj." in name or ".o_proj." in name)
                and name.startswith("layers.")
                and not layer_1push[int(name.split(".")[1])]
            )
        )
        if is_sharded:
            rts = [rank_sds[r][name] for r in range(world)] if rank_sds is not None else None
            ws.scatter_tensors(rts, p.data)
        else:
            st = rank_sds[ws.source_rank][name] if rank_sds is not None else None
            ws.bcast_tensor(st, p.data)
    ws.flush()
    return ws.stats()


def main():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    comm_id = os.environ.get("NCCL_COMM_ID", "127.0.0.1:29700")
    wire = os.environ.get("MESH_FX_WIRE", "auto")
    weight_codec = os.environ.get("WEIGHT_CODEC", "bf16").lower()
    lm_head_codec = os.environ.get("LM_HEAD_CODEC", weight_codec).lower()
    attn_repl_env = os.environ.get("ATTN_REPL", "auto").strip().lower()
    tp_splits_env = os.environ.get("TP_SPLITS", "").strip()
    tp_splits = [float(x) for x in tp_splits_env.split(",")] if tp_splits_env else [1.0] * world
    assert len(tp_splits) == world, f"TP_SPLITS len {len(tp_splits)} != WORLD_SIZE {world}"
    stream_src_env = os.environ.get("WEIGHT_STREAM_SRC", "").strip()
    stream_src = int(stream_src_env) if (stream_src_env and world > 1) else None

    bs_list = [int(x) for x in os.environ.get("BS", "1,2,4,8,16,32,64,128").split(",") if x.strip()]
    ctx_len = int(os.environ.get("CTX", "128"))
    prefill_len = int(os.environ.get("PREFILL_LEN", "0"))
    prefill_chunk = int(os.environ.get("PREFILL_CHUNK", "256"))
    n_steps = int(os.environ.get("STEPS", "24"))
    warm_steps = int(os.environ.get("WARM", "3"))
    check_eager = os.environ.get("CHECK_EAGER", "0") == "1"

    t_load0 = time.perf_counter()
    if stream_src is None or rank == stream_src:
        snap = find_gemma4_snapshot()
        cfg, weights = load_text_weights(snap)
    else:
        cfg, weights = None, None

    ws_client: MeshWeightStream | None = None
    if stream_src is not None:
        ws_client = MeshWeightStream(world, rank, source_rank=stream_src, session_id=f"g4_{comm_id}")
        cfg_buf = torch.zeros((16384,), dtype=torch.uint8)
        if rank == stream_src:
            raw_cfg = json.dumps(cfg).encode("utf-8")
            cfg_buf[:4].view(torch.int32)[0] = len(raw_cfg)
            cfg_buf[4 : 4 + len(raw_cfg)].copy_(torch.frombuffer(bytearray(raw_cfg), dtype=torch.uint8))
        ws_client.bcast_tensor(cfg_buf if rank == stream_src else None, cfg_buf)
        ws_client.flush()
        if rank != stream_src:
            clen = int(cfg_buf[:4].view(torch.int32)[0].item())
            cfg = json.loads(bytes(cfg_buf[4 : 4 + clen].tolist()).decode("utf-8"))
    assert cfg is not None
    t_load = (time.perf_counter() - t_load0) * 1e3

    specs = gemma4_attn_specs(cfg, weight_codec)
    hw = HardwareProfile.m5_ultra()

    def _resolve_plan(bname: str, M: int, L: int):
        if attn_repl_env in ("1", "true"):
            return [True] * len(specs), "1-push"
        if attn_repl_env in ("0", "false"):
            return [False or (world == 1)] * len(specs), "2-push"
        pl = solve_bucket_push_plan(
            bname, specs, world_size=world, M=M, seq_len=L, tp_splits=tp_splits, hw=hw,
            uniform_bucket=(attn_repl_env == "auto_uniform"),
        )
        return list(pl.layer_1push), pl.summary_mode

    if rank == 0:
        print(
            f"Loaded Gemma-4-E2B config/weights in {t_load:.0f} ms "
            f"(world={world}, splits={tp_splits}, codec={weight_codec}/{lm_head_codec}, "
            f"attn_repl={attn_repl_env}, stream_src={stream_src}, wire={wire}, ctx={ctx_len}, prefill={prefill_len}/{prefill_chunk})",
            flush=True,
        )

    for B in bs_list:
        eff_ctx = max(ctx_len, prefill_len)
        dec_1push, dec_mode = _resolve_plan(f"dec_b{B}", B, max(1, eff_ctx))
        t_pack0 = time.perf_counter()
        stream_stats = None
        if ws_client is not None and rank != stream_src:
            # Build empty CPU-allocated Gemma4DecodeFX structure (ZERO local NVMe reads!) and receive via /mesh0 RDMA!
            dummy_w: dict[str, torch.Tensor] = {}
            V = int(cfg["vocab_size"])
            D = int(cfg["hidden_size"])
            D_pli = int(cfg["hidden_size_per_layer_input"])
            n_layers = int(cfg["num_hidden_layers"])
            n_own = n_layers - int(cfg["num_kv_shared_layers"])
            dummy_w["model.language_model.embed_tokens.weight"] = torch.empty((V, D), dtype=torch.bfloat16, device="meta")
            dummy_w["model.language_model.embed_tokens_per_layer.weight"] = torch.empty((V, n_layers * D_pli), dtype=torch.bfloat16, device="meta")
            dummy_w["model.language_model.per_layer_model_projection.weight"] = torch.empty((n_layers * D_pli, D), dtype=torch.bfloat16, device="meta")
            dummy_w["model.language_model.per_layer_projection_norm.weight"] = torch.empty((D_pli,), dtype=torch.bfloat16, device="meta")
            dummy_w["model.language_model.norm.weight"] = torch.empty((D,), dtype=torch.bfloat16, device="meta")
            for li in range(n_layers):
                p = f"model.language_model.layers.{li}."
                is_sl = cfg["layer_types"][li] == "sliding_attention"
                hd = int(cfg["head_dim"]) if is_sl else int(cfg["global_head_dim"])
                nq = int(cfg["num_attention_heads"])
                nkv = int(cfg["num_key_value_heads"])
                im = int(cfg["intermediate_size"]) * (2 if (cfg.get("use_double_wide_mlp") and li >= n_own) else 1)
                dummy_w[p + "input_layernorm.weight"] = torch.empty((D,), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "self_attn.q_proj.weight"] = torch.empty((nq * hd, D), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "self_attn.o_proj.weight"] = torch.empty((D, nq * hd), dtype=torch.bfloat16, device="meta")
                if li < n_own:
                    dummy_w[p + "self_attn.k_proj.weight"] = torch.empty((nkv * hd, D), dtype=torch.bfloat16, device="meta")
                    dummy_w[p + "self_attn.v_proj.weight"] = torch.empty((nkv * hd, D), dtype=torch.bfloat16, device="meta")
                    dummy_w[p + "self_attn.k_norm.weight"] = torch.empty((hd,), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "self_attn.q_norm.weight"] = torch.empty((hd,), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "post_attention_layernorm.weight"] = torch.empty((D,), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "pre_feedforward_layernorm.weight"] = torch.empty((D,), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "mlp.gate_proj.weight"] = torch.empty((im, D), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "mlp.up_proj.weight"] = torch.empty((im, D), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "mlp.down_proj.weight"] = torch.empty((D, im), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "post_feedforward_layernorm.weight"] = torch.empty((D,), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "per_layer_input_gate.weight"] = torch.empty((D_pli, D), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "per_layer_projection.weight"] = torch.empty((D, D_pli), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "post_per_layer_input_norm.weight"] = torch.empty((D,), dtype=torch.bfloat16, device="meta")
                dummy_w[p + "layer_scalar"] = torch.empty((1,), dtype=torch.bfloat16, device="meta")
            mod = Gemma4DecodeFX(
                cfg, rank, world, dummy_w, batch_size=B, ctx_len=eff_ctx,
                update_inplace=True, weight_codec=weight_codec, lm_head_codec=lm_head_codec,
                attn_replicated=dec_1push, tp_splits=tp_splits, meta_only=True,
            ).eval()
            mod = mod.to_empty(device="cpu")
            for bi in range(n_own):
                getattr(mod, f"k_cache_{bi}").zero_()
                getattr(mod, f"v_cache_{bi}").zero_()
            for li in range(n_layers):
                l = mod.layers[li]
                rp = cfg["rope_parameters"][l.layer_type]
                if rp.get("rope_type") == "proportional":
                    l.rope_freqs.copy_(_proportional_freqs(l.head_dim, l.rope_base, float(rp["partial_rotary_factor"])))
                else:
                    l.rope_freqs.fill_(1.0)
            stream_stats = _stream_gemma4_mod_weights(
                mod, cfg, None, ws_client, tp_splits, weight_codec, lm_head_codec, dec_1push
            )
        else:
            assert weights is not None
            mod = Gemma4DecodeFX(
                cfg, rank, world, weights, batch_size=B, ctx_len=eff_ctx,
                update_inplace=True, weight_codec=weight_codec, lm_head_codec=lm_head_codec,
                attn_replicated=dec_1push, tp_splits=tp_splits,
            ).eval()
            if ws_client is not None:
                stream_stats = _stream_gemma4_mod_weights(
                    mod, cfg, weights, ws_client, tp_splits, weight_codec, lm_head_codec, dec_1push
                )
        t_pack = (time.perf_counter() - t_pack0) * 1e3

        n_own = cfg["num_hidden_layers"] - cfg["num_kv_shared_layers"]
        if ctx_len > 0 and prefill_len == 0:
            gen = torch.Generator().manual_seed(1234)
            for i in range(n_own):
                kc = getattr(mod, f"k_cache_{i}")
                vc = getattr(mod, f"v_cache_{i}")
                fill_n = min(ctx_len, kc.shape[2])
                hd_scale = 1.0 / math.sqrt(float(kc.shape[3]))
                v = (torch.randn((B, kc.shape[1], fill_n, kc.shape[3]), generator=gen) * hd_scale).to(torch.bfloat16)
                kc[:, :, :fill_n, :].copy_(v)
                vc[:, :, :fill_n, :].copy_(v)

        ex_tok = torch.tensor([2 if b == 0 else (5 + b) for b in range(B)], dtype=torch.int32)
        ex_pos = torch.tensor([ctx_len], dtype=torch.int32)

        eager_toks = None
        check_steps = int(os.environ.get("CHECK_STEPS", "8"))
        if check_eager and world == 1 and prefill_len == 0:
            t_in = ex_tok.clone()
            p_in = ex_pos.clone()
            saved_kv = []
            for i in range(n_own):
                kc = getattr(mod, f"k_cache_{i}")
                vc = getattr(mod, f"v_cache_{i}")
                saved_kv.append((kc.clone(), vc.clone()))
            eager_toks = []
            with torch.no_grad():
                for _ in range(check_steps):
                    nxt = mod(t_in, p_in)
                    eager_toks.extend(nxt.tolist())
            for i in range(n_own):
                getattr(mod, f"k_cache_{i}").copy_(saved_kv[i][0])
                getattr(mod, f"v_cache_{i}").copy_(saved_kv[i][1])

        t_exp0 = time.perf_counter()
        exported = torch.export.export(mod, (ex_tok, ex_pos))
        t_exp = (time.perf_counter() - t_exp0) * 1e3

        t_comp0 = time.perf_counter()
        compiled = compile_fx_to_metal(
            exported,
            world_size=world,
            rank=rank,
            comm_id=f"{comm_id}_b{B}",
            wire_mode=wire,
            max_decode_steps=max(n_steps, check_steps, 4),
        )
        t_comp = (time.perf_counter() - t_comp0) * 1e3

        # Optional zero-copy shared prefill bucket (B == 1) -> AOT solver can pick 2-push/piecewise prefill + 1-push decode!
        prefill_ms = None
        prefill_tok_s = None
        prefill_last_tok = None
        pre_mode = None
        if prefill_len > 0 and B == 1:
            assert prefill_len % prefill_chunk == 0, f"PREFILL_LEN {prefill_len} must be multiple of PREFILL_CHUNK {prefill_chunk}"
            pre_1push, pre_mode = _resolve_plan(f"pre_{prefill_chunk}", prefill_chunk, max(prefill_chunk, eff_ctx))
            flipped_layers = {i for i in range(len(specs)) if pre_1push[i] != dec_1push[i]}
            src_w_for_pre = weights if weights is not None else dummy_w
            with torch.device("meta"):
                mod_pre = Gemma4DecodeFX(
                    cfg, rank, world, src_w_for_pre, batch_size=1, ctx_len=eff_ctx,
                    update_inplace=False, weight_codec=weight_codec, lm_head_codec=lm_head_codec,
                    attn_replicated=pre_1push, tp_splits=tp_splits,
                    q_len=prefill_chunk, last_token_only=True, meta_only=True,
                ).eval()
            ex_ptok = torch.zeros((prefill_chunk,), dtype=torch.int32, device="meta")
            ex_ppos = torch.zeros((1,), dtype=torch.int32, device="meta")
            exp_pre = torch.export.export(mod_pre, (ex_ptok, ex_ppos))
            # Zero-copy share EVERY buffer whose shape matches (100% of FFN, embed, ple, lm_head, KV caches,
            # and all non-flipped attention layers); only materialize tiny flipped qkv/o tensors!
            pre_sig_shapes = {}
            for ispec in exp_pre.graph_signature.input_specs:
                if ispec.target is not None:
                    nd = next((n for n in exp_pre.graph.nodes if n.name == ispec.arg.name), None)
                    if nd is not None and "val" in nd.meta:
                        pre_sig_shapes[ispec.target] = tuple(nd.meta["val"].shape)
            share_map = {}
            for k, (_bid, sh, _dt) in compiled._state_meta.items():
                if k in ("tok", "pos"):
                    continue
                if k in pre_sig_shapes and tuple(sh) == pre_sig_shapes[k]:
                    share_map[k] = (compiled, k)
            pre_loader = None
            if flipped_layers:
                flipped_sd: dict[str, torch.Tensor] = {}
                for li in sorted(flipped_layers):
                    if weights is not None:
                        l_real = Gemma4LayerFX(
                            li, cfg, rank, world, tp_splits, weights, mod.kv_source[li],
                            mod.max_seq_sliding, mod.max_seq_full,
                            weight_codec=weight_codec, attn_replicated=pre_1push[li], q_len=prefill_chunk, meta_only=False,
                        )
                        for sub_k, sub_p in l_real.named_parameters():
                            if sub_k.startswith(("qkv_proj.", "o_proj.")):
                                flipped_sd[f"layers.{li}.{sub_k}"] = sub_p.data
                    elif ws_client is not None:
                        l_meta = mod_pre.layers[li]
                        for sub_k, sub_p in l_meta.named_parameters():
                            if sub_k.startswith(("qkv_proj.", "o_proj.")):
                                flipped_sd[f"layers.{li}.{sub_k}"] = torch.empty(sub_p.shape, dtype=sub_p.dtype)
                if ws_client is not None:
                    # Stream flipped qkv/o shards from Client A over /mesh0 RDMA!
                    for li in sorted(flipped_layers):
                        rank_l = None
                        if ws_client.is_source:
                            assert weights is not None
                            rank_l = [
                                dict(Gemma4LayerFX(
                                    li, cfg, r, world, tp_splits, weights, mod.kv_source[li],
                                    mod.max_seq_sliding, mod.max_seq_full,
                                    weight_codec=weight_codec, attn_replicated=pre_1push[li], q_len=prefill_chunk, meta_only=False,
                                ).named_parameters())
                                for r in range(world)
                            ]
                        for sub_k in sorted(k for k in flipped_sd if k.startswith(f"layers.{li}.")):
                            sk = sub_k[len(f"layers.{li}."):]
                            if pre_1push[li]:
                                ws_client.bcast_tensor(rank_l[ws_client.source_rank][sk].data if rank_l else None, flipped_sd[sub_k])
                            else:
                                ws_client.scatter_tensors([rank_l[r][sk].data for r in range(world)] if rank_l else None, flipped_sd[sub_k])
                    ws_client.flush()
                pre_loader = lambda name: flipped_sd[name]

            pre_wire = os.environ.get("MESH_FX_PREFILL_WIRE", "auto" if (wire == "gather" and prefill_chunk >= 128) else wire)
            compiled_pre = compile_fx_to_metal(
                exp_pre,
                world_size=world,
                rank=rank,
                comm_id=f"{comm_id}_pre{prefill_chunk}",
                wire_mode=pre_wire,
                shared_buffers=share_map,
                weight_loader=pre_loader,
                max_decode_steps=1,
            )
            prompt_toks = torch.tensor([2] + [(100 + i * 7) % 10000 for i in range(prefill_len - 1)], dtype=torch.int32)
            # Warmup 1 full prefill pass (also validates multi-chunk zero-copy KV write)
            n_chunks = prefill_len // prefill_chunk
            for ci in range(n_chunks):
                compiled_pre.state_view("tok").copy_(prompt_toks[ci * prefill_chunk : (ci + 1) * prefill_chunk])
                compiled_pre.state_view("pos").fill_(ci * prefill_chunk)
                compiled_pre.run(n_steps=1, warm_steps=0)
            # Timed steady prefill (median of 3 full 1024-token prefills)
            pre_runs = []
            for _ in range(3):
                t_p0 = time.perf_counter()
                for ci in range(n_chunks):
                    compiled_pre.state_view("tok").copy_(prompt_toks[ci * prefill_chunk : (ci + 1) * prefill_chunk])
                    compiled_pre.state_view("pos").fill_(ci * prefill_chunk)
                    compiled_pre.run(n_steps=1, warm_steps=0)
                pre_runs.append((time.perf_counter() - t_p0) * 1e3)
            pre_runs.sort()
            prefill_ms = pre_runs[1]
            prefill_tok_s = prefill_len * 1e3 / prefill_ms
            prefill_last_tok = int(compiled_pre.output_views()[0][0].item())
            compiled_pre.close()
            # Start decode directly from prefill's output token & KV position!
            ex_tok = torch.tensor([prefill_last_tok], dtype=torch.int32)
            ex_pos = torch.tensor([prefill_len], dtype=torch.int32)

        tok_view = compiled.state_view("tok")
        pos_view = compiled.state_view("pos")
        tok_view.copy_(ex_tok)
        pos_view.copy_(ex_pos)

        metal_check_toks = None
        if check_eager and world == 1 and prefill_len == 0:
            _, _, metal_check_toks = compiled.run(n_steps=check_steps, warm_steps=0, out_tok_stride=B)
            tok_view.copy_(ex_tok)
            pos_view.copy_(ex_pos)
            for i in range(n_own):
                compiled.state_view(f"k_cache_{i}").copy_(getattr(mod, f"k_cache_{i}"))
                compiled.state_view(f"v_cache_{i}").copy_(getattr(mod, f"v_cache_{i}"))

        steady_ms, wall_ms, gen_toks = compiled.run(n_steps=n_steps, warm_steps=warm_steps, out_tok_stride=B)
        ms_step = wall_ms / n_steps
        a_tok_s = B * 1e3 / steady_ms
        b_tok_s = 1e3 / steady_ms

        rec = {
            "engine": "torch.export->libmesh-graph",
            "TP": world,
            "splits": tp_splits,
            "codec": f"{weight_codec}/{lm_head_codec}",
            "dec_mode": dec_mode,
            "B": B,
            "L": eff_ctx,
            "wire": wire,
            "fx_nodes": compiled.stats.fx_nodes,
            "fused_ops": compiled.stats.fused_ops,
            "crossings": compiled.stats.crossings,
            "weight_mb": round(compiled.stats.weight_bytes / 1e6, 1),
            "arena_mb": round(compiled.stats.arena_bytes / 1e6, 2),
            "pack_ms": round(t_pack, 0),
            "export_ms": round(t_exp, 1),
            "compile_ms": round(t_comp, 1),
            "steady_ms": round(steady_ms, 3),
            "wall_ms_step": round(ms_step, 3),
            "b_tok_s": round(b_tok_s, 1),
            "a_tok_s": round(a_tok_s, 1),
            "toks_b0": [gen_toks[s * B] for s in range(min(n_steps, 8))],
        }
        if stream_stats is not None:
            rec["stream_gb_s"] = round(stream_stats["gb_s"], 2)
            rec["stream_ms"] = round(stream_stats["elapsed_ms"], 1)
        if prefill_ms is not None:
            rec["pre_mode"] = pre_mode
            rec["prefill_len"] = prefill_len
            rec["prefill_chunk"] = prefill_chunk
            rec["prefill_ms"] = round(prefill_ms, 2)
            rec["prefill_tok_s"] = round(prefill_tok_s, 1)
        if eager_toks is not None and metal_check_toks is not None:
            rec["eager_b0"] = [eager_toks[s * B] for s in range(check_steps)]
            rec["metal_b0"] = [metal_check_toks[s * B] for s in range(check_steps)]
            rec["exact_match_b0"] = (rec["eager_b0"] == rec["metal_b0"])
            rec["exact_match_all"] = (eager_toks == metal_check_toks)
            rec["match_count"] = sum(int(a == b) for a, b in zip(eager_toks, metal_check_toks))
            rec["total_checked"] = len(eager_toks)
        if rank == 0:
            print(json.dumps(rec), flush=True)

        compiled.close()

    if ws_client is not None:
        ws_client.close()


if __name__ == "__main__":
    main()
