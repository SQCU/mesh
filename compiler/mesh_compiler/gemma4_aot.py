# SPDX-License-Identifier: Apache-2.0
"""Offline AOT .meshpack encoder & single-CB 35-layer Gemma-4-E2B decode engine.

Pre-encodes the entire Gemma-4-E2B checkpoint offline into mixed-dtype / mixed-codec
lane-coalesced Metal AIR buffers (pre-folded RMSNorm scales, strip-major W_down,
4096-byte aligned mmap-ready .meshpack binary) so runtime decode performs ZERO
weight encoding and runs all 35 layers + 262k fused lm_head top-k in one Metal CB.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Mapping, Sequence

import torch

from .air_emitter import AirModuleBuilder, compile_air_metallib
from .decode_air_kernels import (
    emit_decode_gemv_codec,
    emit_fused_geglu_gate_up_decode,
    emit_fused_gemma4_mqa_had_kv_decode,
    emit_fused_gemma4_mqa_shared_kv_decode,
    emit_fused_lm_head_softcap_topk,
    emit_mqa_split_combine,
    emit_ple_gate_act_decode,
    emit_reduce_postnorm_decode,
)
from .hardware_model import NodeArch, air_capability_for_node

_MESHPACK_MAGIC = b"MSHPK01\x00"
_ALIGN = 4096


@dataclass(frozen=True)
class Gemma4E2BProfile:
    name: str
    ffn_base_codec: str      # layers 0..14 (FF=6144)
    ffn_wide_codec: str      # layers 15..34 (FF=12288, KV-shared)
    attn_codec: str          # Q/K/V/O
    ple_codec: str           # PLE gate/proj
    lm_head_codec: str       # tied 262144 x 1536
    kv_codec: str = "bf16"   # "bf16" or "had_int4"


PROFILES: dict[str, Gemma4E2BProfile] = {
    "ultra_2b":   Gemma4E2BProfile("ultra_2b",   "slut2b", "slut2b", "slut2b", "slut4b", "slut2b", "bf16"),
    "mixed_2b4b": Gemma4E2BProfile("mixed_2b4b", "slut4b", "slut2b", "slut4b", "slut4b", "slut2b", "bf16"),
    "hq_4b":      Gemma4E2BProfile("hq_4b",      "slut4b", "slut4b", "slut4b", "slut4b", "slut4b", "bf16"),
    "bf16":       Gemma4E2BProfile("bf16",       "bf16",   "bf16",   "bf16",   "bf16",   "bf16",   "bf16"),
}


def pack_uniform_sym(w_2d: torch.Tensor, bits: int, *, lane_coalesce: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D weight tensor (N, K) into lane-coalesced symmetric uniform 2-bit or 4-bit u32 + half block-64 scales."""
    N, K = int(w_2d.shape[0]), int(w_2d.shape[1])
    w_work = w_2d
    if lane_coalesce:
        ng = (32 // bits) // 4
        chunk = ng * 32 * 4
        if (K % chunk) != 0:
            raise ValueError(f"pack_uniform_sym(bits={bits}, lane_coalesce=True) requires K % {chunk} == 0, got K={K}")
        w_work = w_2d.view(N, K // chunk, ng, 32, 4).permute(0, 1, 3, 2, 4).contiguous().view(N, K)
    wf = w_work.float().view(N, K // 64, 64)
    bias = 1.5 if bits == 2 else 7.5
    sc = ((wf.pow(2).mean(dim=-1).sqrt() * 0.9957) if bits == 2 else (wf.abs().amax(dim=-1) / bias)).clamp(min=1e-6)
    q = (wf / sc.unsqueeze(-1) + bias).round().clamp(0, (1 << bits) - 1).to(torch.int32)
    per_u32 = 32 // bits
    qv = q.view(N, K // per_u32, per_u32)
    pk = torch.zeros(N, K // per_u32, dtype=torch.int32)
    for j in range(per_u32):
        pk = pk | (qv[:, :, j] << (j * bits))
    return pk.contiguous(), sc.to(torch.float16).contiguous()


def pack_matrix_for_codec(w_2d: torch.Tensor, codec: str, *, lane_coalesce: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
    if codec == "bf16":
        return w_2d.to(torch.bfloat16).contiguous(), None
    if codec == "slut2b":
        return pack_uniform_sym(w_2d, 2, lane_coalesce=lane_coalesce)
    if codec == "slut4b":
        return pack_uniform_sym(w_2d, 4, lane_coalesce=lane_coalesce)
    raise ValueError(f"Unsupported Gemma-4 AOT codec: {codec!r}")


def pack_strip_wdown(w_down_2d: torch.Tensor, tile_ff: int, codec: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Transpose W_down[D, FF] into strip-major [n_strips * D, tile_ff] for emit_sram_chained_geglu_ffn_decode."""
    D, FF = int(w_down_2d.shape[0]), int(w_down_2d.shape[1])
    if (FF % tile_ff) != 0:
        raise ValueError(f"W_down FF={FF} must be divisible by tile_ff={tile_ff}")
    n_s = FF // tile_ff
    w_s = w_down_2d.view(D, n_s, tile_ff).permute(1, 0, 2).contiguous().view(n_s * D, tile_ff)
    return pack_matrix_for_codec(w_s, codec, lane_coalesce=False)


def _read_safetensor(f, base_off: int, hdr: Mapping[str, Any], key: str) -> torch.Tensor:
    meta = hdr[key]
    s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    f.seek(base_off + s)
    raw = bytearray(f.read(e - s))
    dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[meta["dtype"]]
    return torch.frombuffer(raw, dtype=dt).view(*meta["shape"]).clone()


def pack_gemma4_e2b_aot(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    profile: str | Gemma4E2BProfile = "mixed_2b4b",
    ff_slice: tuple[int, int] | None = None,
    vocab_slice: tuple[int, int] | None = None,
    tile_ff: int = 128,
    max_layers: int | None = None,
) -> dict[str, Any]:
    """Stream Gemma-4-E2B safetensors offline into a 4096-byte aligned .meshpack AOT artifact.

    Performs AOT pre-folding of input_layernorm and pre_feedforward_layernorm weights directly
    into Q/K/V and W_gate/W_up before quantization, and packs W_down into strip-major layout.
    """
    prof = PROFILES[profile] if isinstance(profile, str) else profile
    mdir = Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text())["text_config"]
    n_layers = min(int(cfg["num_hidden_layers"]), int(max_layers)) if max_layers else int(cfg["num_hidden_layers"])
    D = int(cfg["hidden_size"])
    PLE = int(cfg["hidden_size_per_layer_input"])
    V = int(cfg["vocab_size"])
    layer_types: list[str] = list(cfg["layer_types"])[:n_layers]
    n_kv_shared = int(cfg.get("num_kv_shared_layers", 20))
    first_shared = int(cfg["num_hidden_layers"]) - n_kv_shared

    sf_path = mdir / "model.safetensors"
    entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    cur_off = 0

    def _add(name: str, t: torch.Tensor) -> None:
        nonlocal cur_off
        tc = t.contiguous()
        nbytes = int(tc.numel()) * int(tc.element_size())
        raw = ctypes.string_at(tc.data_ptr(), nbytes) if nbytes > 0 else b""
        pad = (-len(raw)) % _ALIGN
        entries.append({
            "name": name, "dtype": str(tc.dtype).replace("torch.", ""),
            "shape": list(tc.shape), "offset": cur_off, "nbytes": len(raw),
        })
        blobs.append(raw + (b"\x00" * pad))
        cur_off += len(raw) + pad

    from .eager_guard import allow_compiler_frontend
    t0 = time.perf_counter()
    with allow_compiler_frontend("gemma4_aot_pack"), open(sf_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

        for l in range(n_layers):
            pfx = f"model.language_model.layers.{l}"
            is_global = layer_types[l] == "full_attention"
            is_shared = l >= first_shared
            ff_codec = prof.ffn_wide_codec if is_shared else prof.ffn_base_codec

            # Pre-fold input_layernorm into fused W_qkv (Q+K+V stacked on layers 0..14; Q-only on shared layers 15..34)
            in_nw = _read_safetensor(f, base, hdr, f"{pfx}.input_layernorm.weight").float()
            wq = _read_safetensor(f, base, hdr, f"{pfx}.self_attn.q_proj.weight").float() * in_nw.unsqueeze(0)
            if not is_shared:
                wk = _read_safetensor(f, base, hdr, f"{pfx}.self_attn.k_proj.weight").float() * in_nw.unsqueeze(0)
                wv = _read_safetensor(f, base, hdr, f"{pfx}.self_attn.v_proj.weight").float() * in_nw.unsqueeze(0)
                wqkv = torch.cat([wq, wk, wv], dim=0)
            else:
                wqkv = wq
            wo = _read_safetensor(f, base, hdr, f"{pfx}.self_attn.o_proj.weight")
            pqkv, sqkv = pack_matrix_for_codec(wqkv, prof.attn_codec, lane_coalesce=True)
            po, so = pack_matrix_for_codec(wo, prof.attn_codec, lane_coalesce=True)
            _add(f"l{l}.wqkv", pqkv)
            if sqkv is not None: _add(f"l{l}.swqkv", sqkv)
            _add(f"l{l}.wo", po)
            if so is not None: _add(f"l{l}.swo", so)
            _add(f"l{l}.post_attn_nw", _read_safetensor(f, base, hdr, f"{pfx}.post_attention_layernorm.weight"))

            # Pre-fold pre_feedforward_layernorm into W_gate & W_up, slice FF for TP if requested
            ffn_nw = _read_safetensor(f, base, hdr, f"{pfx}.pre_feedforward_layernorm.weight").float()
            wg_full = _read_safetensor(f, base, hdr, f"{pfx}.mlp.gate_proj.weight")
            wu_full = _read_safetensor(f, base, hdr, f"{pfx}.mlp.up_proj.weight")
            wd_full = _read_safetensor(f, base, hdr, f"{pfx}.mlp.down_proj.weight")
            ff_full = int(wg_full.shape[0])
            c0, c1 = (0, ff_full) if ff_slice is None else (int(ff_slice[0]), min(ff_full, int(ff_slice[1])))
            if c1 > c0:
                wg = wg_full[c0:c1].float() * ffn_nw.unsqueeze(0)
                wu = wu_full[c0:c1].float() * ffn_nw.unsqueeze(0)
                wd = wd_full[:, c0:c1]
                pwg, swg = pack_matrix_for_codec(wg, ff_codec, lane_coalesce=True)
                pwu, swu = pack_matrix_for_codec(wu, ff_codec, lane_coalesce=True)
                pwd, swd = pack_matrix_for_codec(wd, ff_codec, lane_coalesce=True)
                _add(f"l{l}.wg", pwg); _add(f"l{l}.wu", pwu); _add(f"l{l}.wd", pwd)
                if swg is not None:
                    _add(f"l{l}.swg", swg); _add(f"l{l}.swu", swu); _add(f"l{l}.swd", swd)
            _add(f"l{l}.post_ffn_nw", _read_safetensor(f, base, hdr, f"{pfx}.post_feedforward_layernorm.weight"))

            # PLE gate & proj
            wpg = _read_safetensor(f, base, hdr, f"{pfx}.per_layer_input_gate.weight")
            wpp = _read_safetensor(f, base, hdr, f"{pfx}.per_layer_projection.weight")
            ppg, spg = pack_matrix_for_codec(wpg, prof.ple_codec, lane_coalesce=True)
            ppp, spp = pack_matrix_for_codec(wpp, prof.ple_codec, lane_coalesce=True)
            _add(f"l{l}.wpg", ppg); _add(f"l{l}.wpp", ppp)
            if spg is not None: _add(f"l{l}.swpg", spg); _add(f"l{l}.swpp", spp)
            _add(f"l{l}.post_ple_nw", _read_safetensor(f, base, hdr, f"{pfx}.post_per_layer_input_norm.weight"))
            _add(f"l{l}.layer_scalar", _read_safetensor(f, base, hdr, f"{pfx}.layer_scalar"))

        # Tied lm_head with final RMSNorm pre-folded!
        final_nw = _read_safetensor(f, base, hdr, "model.language_model.norm.weight").float()
        emb_full = _read_safetensor(f, base, hdr, "model.language_model.embed_tokens.weight")
        v0, v1 = (0, V) if vocab_slice is None else (int(vocab_slice[0]), min(V, int(vocab_slice[1])))
        w_lm = emb_full[v0:v1].float() * final_nw.unsqueeze(0)
        plm, slm = pack_matrix_for_codec(w_lm, prof.lm_head_codec, lane_coalesce=True)
        _add("lm_head.w", plm)
        if slm is not None: _add("lm_head.sw", slm)
        _add("final_nw", torch.ones(D, dtype=torch.bfloat16))  # already folded!

    meta_obj = {
        "model": "gemma-4-E2B-it",
        "profile": prof.name,
        "ffn_base_codec": prof.ffn_base_codec,
        "ffn_wide_codec": prof.ffn_wide_codec,
        "attn_codec": prof.attn_codec,
        "ple_codec": prof.ple_codec,
        "lm_head_codec": prof.lm_head_codec,
        "kv_codec": prof.kv_codec,
        "n_layers": n_layers,
        "first_shared": first_shared,
        "D": D,
        "PLE": PLE,
        "V_shard": v1 - v0,
        "V_offset": v0,
        "layer_types": layer_types,
        "tile_ff": tile_ff,
        "total_blob_bytes": cur_off,
        "entries": entries,
    }
    hdr_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
    hdr_pad = (-(16 + len(hdr_bytes))) % _ALIGN
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as out_f:
        out_f.write(_MESHPACK_MAGIC)
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        out_f.write(b"\x00" * hdr_pad)
        for bl in blobs:
            out_f.write(bl)
    meta_obj["pack_seconds"] = round(time.perf_counter() - t0, 2)
    meta_obj["file_bytes"] = out_p.stat().st_size
    return meta_obj


class CompiledGemma4E2BDecode:
    """Single-CB 35-layer compiled Metal AIR decode engine backed by an offline .meshpack."""

    def __init__(
        self,
        meshpack_path: str | Path,
        *,
        node_arch: NodeArch,
        batch_m: int = 1,
        kv_len_sliding: int = 512,
        kv_len_global: int = 512,
    ) -> None:
        from .metal_solved_exec import MetalDevice

        self.node_arch = node_arch
        self.B = int(batch_m)
        self.kv_len_sliding = int(kv_len_sliding)
        self.kv_len_global = int(kv_len_global)
        p = Path(meshpack_path)
        with open(p, "rb") as f:
            magic = f.read(8)
            if magic != _MESHPACK_MAGIC:
                raise ValueError(f"Invalid .meshpack magic in {p}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            self.meta = json.loads(f.read(hlen))
            hdr_pad = (-(16 + hlen)) % _ALIGN
            data_base = 16 + hlen + hdr_pad
            f.seek(data_base)
            blob = f.read()

        self.dev = MetalDevice()
        self.weight_blob = self.dev.alloc_buffer(max(_ALIGN, len(blob)))
        raw_t = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
        self.weight_blob.copy_from_tensor(raw_t, 0)
        self.entry_map: dict[str, dict[str, Any]] = {e["name"]: e for e in self.meta["entries"]}

        self._compile_kernels()
        self._alloc_activations()

    def _compile_kernels(self) -> None:
        m = self.meta
        D, PLE, B = int(m["D"]), int(m["PLE"]), self.B
        tile_ff = int(m["tile_ff"])
        cap = air_capability_for_node(self.node_arch)
        b = AirModuleBuilder(cap, module_name=f"gemma4_e2b_b{B}_{m['profile']}")

        # Collect distinct layer shapes present in this shard
        ff_shapes: set[tuple[int, str]] = set()
        for l in range(int(m["n_layers"])):
            is_sh = l >= int(m["first_shared"])
            c = m["ffn_wide_codec"] if is_sh else m["ffn_base_codec"]
            e_wg = self.entry_map.get(f"l{l}.wg")
            if e_wg is not None:
                ff_shapes.add((int(e_wg["shape"][0]), c))

        knames: list[str] = []
        # Fused W_qkv (nsg=8) + O_proj (nsg=8, direct L1 X for large B*K!)
        ac = m["attn_codec"]
        for nm, N_o, K_i, rsg, frn in [
            ("qkv_slid_full", 2560, D, 4, True), ("qkv_glob_full", 5120, D, 8, True),
            ("qkv_slid_sh",   2048, D, 4, True), ("qkv_glob_sh",   4096, D, 8, True),
            ("o_slid", D, 2048, 2, False),       ("o_glob", D, 4096, 2, False),
        ]:
            emit_decode_gemv_codec(b, nm, B=B, N=N_o, K=K_i, codec=ac, nsg=8, rows_per_sg=rsg, fuse_rms_norm=frn, direct_x_l1=(not frn))
            knames.append(nm)

        # Shared-KV 16-way split-K MQA Attention (8 Q heads share 1 coalesced KV load!) + combine
        self.mqa_splits = 16
        emit_fused_gemma4_mqa_shared_kv_decode(b, "mqa_slid_sk", num_q_heads=8, head_dim=256, kv_len=self.kv_len_sliding, num_splits=self.mqa_splits)
        emit_fused_gemma4_mqa_shared_kv_decode(b, "mqa_glob_sk", num_q_heads=8, head_dim=512, kv_len=self.kv_len_global, num_splits=self.mqa_splits)
        emit_mqa_split_combine(b, "mqa_slid_cb", num_q_heads=8, head_dim=256, num_splits=self.mqa_splits)
        emit_mqa_split_combine(b, "mqa_glob_cb", num_q_heads=8, head_dim=512, num_splits=self.mqa_splits)
        emit_reduce_postnorm_decode(b, "post_attn", B=B, D=D, n_strips=1, nsg=8)
        knames += ["mqa_slid_sk", "mqa_glob_sk", "mqa_slid_cb", "mqa_glob_cb", "post_attn"]

        # Fused Gate+Up+GeGLU (writes tiny 12-24 KiB h_act in L2!) -> W_down (direct L1 X, nsg=8!) -> post_ffn_norm
        for ff_l, fc in sorted(ff_shapes):
            gnm, dnm = f"gu_{fc}_{ff_l}", f"dn_{fc}_{ff_l}"
            emit_fused_geglu_gate_up_decode(b, gnm, B=B, D=D, FF=ff_l, codec=fc, nsg=8, rows_per_sg=2, fuse_rms_norm=True)
            emit_decode_gemv_codec(b, dnm, B=B, N=D, K=ff_l, codec=fc, nsg=8, rows_per_sg=2, fuse_rms_norm=False, direct_x_l1=True)
            knames += [gnm, dnm]
        emit_reduce_postnorm_decode(b, "post_ffn", B=B, D=D, n_strips=1, nsg=8)
        knames.append("post_ffn")

        # Parallel multi-TG PLE + final layer_scalar
        pc = m["ple_codec"]
        emit_ple_gate_act_decode(b, "ple_gate", B=B, D=D, ple_dim=PLE, codec=pc, nsg=4, rows_per_sg=2)
        emit_decode_gemv_codec(b, "ple_proj", B=B, N=D, K=PLE, codec=pc, nsg=4, rows_per_sg=8)
        emit_reduce_postnorm_decode(b, "post_ple", B=B, D=D, n_strips=1, nsg=8, apply_layer_scalar=True)
        knames += ["ple_gate", "ple_proj", "post_ple"]

        # Fused lm_head + softcap(30) + per-TG top-k
        V_sh = int(m["V_shard"])
        if V_sh > 0:
            lmc = m["lm_head_codec"]
            lm_nsg = 8 if lmc == "slut2b" else 4
            emit_fused_lm_head_softcap_topk(
                b, "lm_topk", vocab_shard=V_sh, D=D, codec=lmc, rows_per_tg=256,
                nsg=lm_nsg, softcap=30.0, fuse_rms_norm=True, apply_norm_weight=False,
            )
            knames.append("lm_topk")

        self.metallib = compile_air_metallib(b.build_ir(), cap, validate=True)
        self.ps = self.dev.compile_metallib_pipelines(self.metallib, knames)

    def _alloc_activations(self) -> None:
        m = self.meta
        D, PLE, B, tile_ff = int(m["D"]), int(m["PLE"]), self.B, int(m["tile_ff"])
        max_ff = max((int(e["shape"][0]) for k, e in self.entry_map.items() if k.endswith(".wg")), default=6144)
        self.b_x = self.dev.alloc_buffer(max(64, B * D * 2))
        self.b_res = self.dev.alloc_buffer(max(64, B * D * 2))
        self.b_tmp = self.dev.alloc_buffer(max(64, B * D * 2))
        self.b_q = self.dev.alloc_buffer(max(64, B * 5120 * 2))
        self.b_ao = self.dev.alloc_buffer(max(64, B * 4096 * 2))
        self.b_opart = self.dev.alloc_buffer(max(64, self.mqa_splits * 8 * 512 * 4))
        self.b_mpart = self.dev.alloc_buffer(max(64, self.mqa_splits * 8 * 4))
        self.b_lpart = self.dev.alloc_buffer(max(64, self.mqa_splits * 8 * 4))
        self.b_hact = self.dev.alloc_buffer(max(64, B * max_ff * 2))
        self.b_yp = self.dev.alloc_buffer(max(64, B * D * 2))
        self.b_pa = self.dev.alloc_buffer(max(64, B * PLE * 2))
        self.b_ep = self.dev.alloc_buffer(max(64, B * PLE * 2))
        # KV caches: 12 sliding + 3 global (shared by layers 15..34!)
        self.b_k_slid = self.dev.alloc_buffer(max(64, self.kv_len_sliding * 256 * 2))
        self.b_v_slid = self.dev.alloc_buffer(max(64, self.kv_len_sliding * 256 * 2))
        self.b_k_glob = self.dev.alloc_buffer(max(64, self.kv_len_global * 512 * 2))
        self.b_v_glob = self.dev.alloc_buffer(max(64, self.kv_len_global * 512 * 2))
        self.b_kv_tmp = self.dev.alloc_buffer(max(64, B * 512 * 2))
        n_tg_lm = max(1, (int(m["V_shard"]) + 255) // 256)
        self.b_lm_val = self.dev.alloc_buffer(max(64, n_tg_lm * 4))
        self.b_lm_id = self.dev.alloc_buffer(max(64, n_tg_lm * 4))

    def _w(self, name: str) -> tuple[Any, int]:
        return (self.weight_blob, int(self.entry_map[name]["offset"]))

    def run_decode_step(self, x_in: torch.Tensor | None = None, *, include_lm_head: bool = True) -> float:
        """Execute all 35 Gemma-4-E2B layers (+ fused 262k lm_head top-k) in ONE Metal CB. Returns GPU step ms."""
        if x_in is not None:
            self.b_x.copy_from_tensor(x_in.to(torch.bfloat16).contiguous(), 0)
        m = self.meta
        D, PLE, B, tile_ff = int(m["D"]), int(m["PLE"]), self.B, int(m["tile_ff"])
        n_layers, first_sh = int(m["n_layers"]), int(m["first_shared"])
        ltypes = m["layer_types"]
        ac, pc, lmc = m["attn_codec"], m["ple_codec"], m["lm_head_codec"]
        wb = self.weight_blob

        enc = self.dev.new_command_encoder()
        for l in range(n_layers):
            is_g = ltypes[l] == "full_attention"
            is_sh = l >= first_sh
            fc = m["ffn_wide_codec"] if is_sh else m["ffn_base_codec"]

            # 1. Fused W_qkv (1 dispatch, nsg=8!)
            qkv_nm = ("qkv_glob_sh" if is_sh else "qkv_glob_full") if is_g else ("qkv_slid_sh" if is_sh else "qkv_slid_full")
            qkv_n = (4096 if is_sh else 5120) if is_g else (2048 if is_sh else 2560)
            qkv_rtg = 64 if is_g else 32
            enc.set_pipeline(self.ps[qkv_nm])
            enc.set_buffer(self.b_x, 0, 0)
            enc.set_buffer(*self._w(f"l{l}.wqkv"), 1)
            idx = 2
            if ac != "bf16":
                enc.set_buffer(*self._w(f"l{l}.swqkv"), idx); idx += 1
            enc.set_buffer(self.b_q, 0, idx)
            enc.dispatch(((qkv_n + qkv_rtg - 1) // qkv_rtg, 1, 1), (256, 1, 1))

            # 2. Shared-KV 16-way Split-K MQA Attention + C1 combine
            enc.set_pipeline(self.ps["mqa_glob_sk" if is_g else "mqa_slid_sk"])
            enc.set_buffer(self.b_q, 0, 0)
            enc.set_buffer(self.b_k_glob if is_g else self.b_k_slid, 0, 1)
            enc.set_buffer(self.b_v_glob if is_g else self.b_v_slid, 0, 2)
            enc.set_buffer(self.b_opart, 0, 3)
            enc.set_buffer(self.b_mpart, 0, 4)
            enc.set_buffer(self.b_lpart, 0, 5)
            enc.dispatch((self.mqa_splits, 1, 1), (256, 1, 1))

            enc.set_pipeline(self.ps["mqa_glob_cb" if is_g else "mqa_slid_cb"])
            enc.set_buffer(self.b_opart, 0, 0)
            enc.set_buffer(self.b_mpart, 0, 1)
            enc.set_buffer(self.b_lpart, 0, 2)
            enc.set_buffer(self.b_ao, 0, 3)
            enc.dispatch((8, 1, 1), (32, 1, 1))

            # 3. O_proj (nsg=8) + post_attn_norm + residual -> b_res
            enc.set_pipeline(self.ps["o_glob" if is_g else "o_slid"])
            enc.set_buffer(self.b_ao, 0, 0)
            enc.set_buffer(*self._w(f"l{l}.wo"), 1)
            idx = 2
            if ac != "bf16":
                enc.set_buffer(*self._w(f"l{l}.swo"), idx); idx += 1
            enc.set_buffer(self.b_tmp, 0, idx)
            enc.dispatch((D // 16, 1, 1), (256, 1, 1))

            enc.set_pipeline(self.ps["post_attn"])
            enc.set_buffer(self.b_tmp, 0, 0)
            enc.set_buffer(self.b_x, 0, 1)
            enc.set_buffer(*self._w(f"l{l}.post_attn_nw"), 2)
            enc.set_buffer(self.b_res, 0, 3)
            enc.dispatch((B, 1, 1), (256, 1, 1))

            # 4. Fused pre_ffn_rms_norm + Gate+Up+GeGLU -> h_act[B, FF] (12-24 KiB in L2) -> W_down -> post_ffn_norm
            e_wg = self.entry_map.get(f"l{l}.wg")
            if e_wg is not None:
                ff_l = int(e_wg["shape"][0])
                enc.set_pipeline(self.ps[f"gu_{fc}_{ff_l}"])
                enc.set_buffer(self.b_res, 0, 0)
                enc.set_buffer(*self._w(f"l{l}.wg"), 1)
                enc.set_buffer(*self._w(f"l{l}.wu"), 2)
                idx = 3
                if fc != "bf16":
                    enc.set_buffer(*self._w(f"l{l}.swg"), idx)
                    enc.set_buffer(*self._w(f"l{l}.swu"), idx + 1)
                    idx += 2
                enc.set_buffer(self.b_hact, 0, idx)
                enc.dispatch(((ff_l + 15) // 16, 1, 1), (256, 1, 1))

                enc.set_pipeline(self.ps[f"dn_{fc}_{ff_l}"])
                enc.set_buffer(self.b_hact, 0, 0)
                enc.set_buffer(*self._w(f"l{l}.wd"), 1)
                idx = 2
                if fc != "bf16":
                    enc.set_buffer(*self._w(f"l{l}.swd"), idx); idx += 1
                enc.set_buffer(self.b_yp, 0, idx)
                enc.dispatch((D // 16, 1, 1), (256, 1, 1))

                enc.set_pipeline(self.ps["post_ffn"])
                enc.set_buffer(self.b_yp, 0, 0)
                enc.set_buffer(self.b_res, 0, 1)
                enc.set_buffer(*self._w(f"l{l}.post_ffn_nw"), 2)
                enc.set_buffer(self.b_tmp, 0, 3)
                enc.dispatch((B, 1, 1), (256, 1, 1))

            # 5. Parallel multi-TG PLE (gate + GeLU*e_l -> proj -> post_ple_norm + res * layer_scalar -> b_x)
            enc.set_pipeline(self.ps["ple_gate"])
            enc.set_buffer(self.b_tmp, 0, 0)
            enc.set_buffer(*self._w(f"l{l}.wpg"), 1)
            idx = 2
            if pc != "bf16":
                enc.set_buffer(*self._w(f"l{l}.swpg"), idx); idx += 1
            enc.set_buffer(self.b_ep, 0, idx)
            enc.set_buffer(self.b_pa, 0, idx + 1)
            enc.dispatch((PLE // 8, 1, 1), (128, 1, 1))

            enc.set_pipeline(self.ps["ple_proj"])
            enc.set_buffer(self.b_pa, 0, 0)
            enc.set_buffer(*self._w(f"l{l}.wpp"), 1)
            idx = 2
            if pc != "bf16":
                enc.set_buffer(*self._w(f"l{l}.swpp"), idx); idx += 1
            enc.set_buffer(self.b_res, 0, idx)
            enc.dispatch((D // 32, 1, 1), (128, 1, 1))

            enc.set_pipeline(self.ps["post_ple"])
            enc.set_buffer(self.b_res, 0, 0)
            enc.set_buffer(self.b_tmp, 0, 1)
            enc.set_buffer(*self._w(f"l{l}.post_ple_nw"), 2)
            enc.set_buffer(*self._w(f"l{l}.layer_scalar"), 3)
            enc.set_buffer(self.b_x, 0, 4)
            enc.dispatch((B, 1, 1), (256, 1, 1))

        # 6. Fused 262k lm_head + softcap(30) + per-TG top-k
        if include_lm_head and int(m["V_shard"]) > 0:
            enc.set_pipeline(self.ps["lm_topk"])
            enc.set_buffer(self.b_x, 0, 0)
            enc.set_buffer(*self._w("lm_head.w"), 1)
            idx = 2
            if lmc != "bf16":
                enc.set_buffer(*self._w("lm_head.sw"), idx); idx += 1
            enc.set_buffer(self.b_lm_val, 0, idx)
            enc.set_buffer(self.b_lm_id, 0, idx + 1)
            lm_wg = 256 if lmc == "slut2b" else 128
            enc.dispatch(((int(m["V_shard"]) + 255) // 256, 1, 1), (lm_wg, 1, 1))

        t0 = time.perf_counter()
        enc.commit_async().wait()
        return (time.perf_counter() - t0) * 1e3
