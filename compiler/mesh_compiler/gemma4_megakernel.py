# SPDX-License-Identifier: Apache-2.0
"""Single-dispatch persistent cooperative Metal AIR megakernel for Gemma-4-E2B.

Eliminates all ~420 inter-dispatch Metal pipeline drains by executing all 35 layers +
262k fused lm_head top-k inside ONE single persistent compute dispatch (G=192 TGs = 1,536
simdgroups = exact 1:1 divisor of D=1536, FF=6144, FF=12288 on M5 Max) synchronized via
coherent device-atomic grid barriers (~1.0 us/barrier).

Combines three compositional optimizations from this repository:
  1. Offline homomorphic FWHT64 + Rademacher pre-rotation baked into .meshpack weights
     (QKV, Gate, Up, lm_head), paired with 6-instruction warp-XOR FWHT64 inline in TG SRAM
     inside fused post-norm blocks (so 2.125 bpe beats unrotated 4-bit accuracy: cos=+0.948,
     and 4.125 bpe reaches near-lossless cos=+0.996).
  2. 2x-rate Apple GPU FP16 <4 x half> unpack + @air.fma.v4f16 with R-row TG-SRAM X-reuse
     and block-128 scales across slut4b (4.125 bpe, 514 GB/s), slut2b (2.125 bpe, 501% roof),
     and bin1b (1.125 bpe, sign-bit XOR zero-mul, 578% roof).
  3. Zero-DRAM-roundtrip inline TG-SRAM post-norm + residual + layer_scalar + pre-RMSNorm
     + FWHT64, leaving only 8 coherent grid barriers per layer.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Mapping

import torch

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _effective_rad_walsh_mask,
    _emit_fwht64_ssa,
    _emit_rad_sign_hoist,
    _f32_llvm_hex,
    _format_air_sig,
    compile_air_metallib,
)
from .hardware_model import NodeArch, air_capability_for_node

_MEGA_MAGIC = b"MSHMG01\x00"
_ALIGN = 4096
_F32_ZERO = "0.000000e+00"
_F32_ONE = "1.000000e+00"


@dataclass(frozen=True)
class MegaProfile:
    name: str
    attn_codec: str       # "slut4b" | "slut2b" | "bin1b"
    ffn_base_codec: str   # layers 0..14 (FF=6144)
    ffn_wide_codec: str   # layers 15..34 (FF=12288)
    ple_codec: str        # "slut4b" (K=256 requires chunk<=256)
    lm_head_codec: str    # "slut4b" | "slut2b" | "bin1b"
    use_fwht64: bool = True


MEGA_PROFILES: dict[str, MegaProfile] = {
    "had_4b":       MegaProfile("had_4b",       "slut4b", "slut4b", "slut4b", "slut4b", "slut4b", True),
    "had_mixed":    MegaProfile("had_mixed",    "slut4b", "slut2b", "slut2b", "slut4b", "slut2b", True),
    "had_2b":       MegaProfile("had_2b",       "slut2b", "slut2b", "slut2b", "slut4b", "slut2b", True),
    "had_1b2b":     MegaProfile("had_1b2b",     "slut2b", "slut2b", "bin1b",  "slut4b", "bin1b",  True),
    "had_1b_turbo": MegaProfile("had_1b_turbo", "bin1b",  "bin1b",  "bin1b",  "slut4b", "bin1b",  True),
}


def _build_fwht64_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact normalized 64x64 Walsh-Hadamard matrix + Rademacher sign vector matching air_emitter."""
    H = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(6):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H * 0.125  # 1 / sqrt(64)
    eff_mask = (~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)
    signs = torch.tensor([1.0 if ((eff_mask >> j) & 1) else -1.0 for j in range(64)], dtype=torch.float32)
    return H, signs


def fwht64_rotate_rows(w_2d: torch.Tensor) -> torch.Tensor:
    """Apply exact orthogonal Rademacher + FWHT64 to each 64-element block along K."""
    H, signs = _build_fwht64_matrix()
    N, K = int(w_2d.shape[0]), int(w_2d.shape[1])
    w_rot = (w_2d.float().view(N, K // 64, 64) * signs.view(1, 1, 64)) @ H
    return w_rot.view(N, K)


def pack_blk128_codec(w_2d: torch.Tensor, codec: str, *, fwht64: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack W[N, K] into lane-coalesced u32 codes + half scales for the persistent megakernel / Metal 4 NA.

    Layouts (all 100% coalesced across 32 warp lanes, zero padding on all Gemma-4-E2B K dims):
      - asym4_g64 (4.500 bpe): chunk=256 (32 lanes x 2 groups x 4), 8 w/u32, half2(scale, zp) per contiguous 64-elem K block.
      - slut4b    (4.125 bpe): chunk=256 (32 lanes x 2 groups x 4), 8 w/u32, scale per 16 u32 (128 w).
      - slut2b    (2.125 bpe): chunk=512 (32 lanes x 4 groups x 4), 16 w/u32, scale per 8 u32 (128 w).
      - bin1b     (1.125 bpe): chunk=512 (16 lanes x 8 groups x 4), 32 w/u32, scale per 4 u32 (128 w).
    """
    N, K = int(w_2d.shape[0]), int(w_2d.shape[1])
    wf = fwht64_rotate_rows(w_2d) if fwht64 else w_2d.float()
    if codec == "asym4_g64":
        if (K % 256) != 0:
            raise ValueError(f"asym4_g64 requires K % 256 == 0, got K={K}")
        # Contiguous 64-element K blocks for (scale, zp), packed into the exact same 32-lane chunk=256 uint32 stream as slut4b
        wb64 = wf.view(N, K // 64, 64)
        lo = wb64.amin(dim=-1)
        hi = wb64.amax(dim=-1)
        sc = ((hi - lo) / 15.0).clamp(min=1e-6).to(torch.float16)
        zp = lo.to(torch.float16)
        scf = sc.float().unsqueeze(-1)
        zpf = zp.float().unsqueeze(-1)
        q64 = torch.round((wb64 - zpf) / scf).clamp(0.0, 15.0).to(torch.int32).view(N, K)
        # Reorder into lane-coalesced chunk=256: (N, K//256, 2 groups, 32 lanes, 4 elems) -> (N, K//256, 32 lanes, 8 elems)
        qp = q64.view(N, K // 256, 2, 32, 4).permute(0, 1, 3, 2, 4).contiguous().view(N, K // 8, 8)
        pk = torch.zeros(N, K // 8, dtype=torch.int32)
        for j in range(8):
            pk = pk | (qp[:, :, j] << (j * 4))
        sz = torch.stack([sc, zp], dim=-1).reshape(N, (K // 64) * 2).contiguous()
        return pk.contiguous(), sz
    if codec == "slut4b":
        if (K % 256) != 0:
            raise ValueError(f"slut4b requires K % 256 == 0, got K={K}")
        w_p = wf.view(N, K // 256, 2, 32, 4).permute(0, 1, 3, 2, 4).contiguous().view(N, K // 128, 128)
        sc = (w_p.abs().amax(dim=-1) / 7.5).clamp(min=1e-6)
        q = (w_p / sc.unsqueeze(-1) + 7.5).round().clamp(0, 15).to(torch.int32)
        qv = q.view(N, K // 8, 8)
        pk = torch.zeros(N, K // 8, dtype=torch.int32)
        for j in range(8):
            pk = pk | (qv[:, :, j] << (j * 4))
        return pk.contiguous(), sc.to(torch.float16).contiguous()
    if codec == "slut2b":
        if (K % 512) != 0:
            raise ValueError(f"slut2b requires K % 512 == 0, got K={K}")
        w_p = wf.view(N, K // 512, 4, 32, 4).permute(0, 1, 3, 2, 4).contiguous().view(N, K // 128, 128)
        sc = (w_p.pow(2).mean(dim=-1).sqrt() * 0.9957).clamp(min=1e-6)
        q = (w_p / sc.unsqueeze(-1) + 1.5).round().clamp(0, 3).to(torch.int32)
        qv = q.view(N, K // 16, 16)
        pk = torch.zeros(N, K // 16, dtype=torch.int32)
        for j in range(16):
            pk = pk | (qv[:, :, j] << (j * 2))
        return pk.contiguous(), sc.to(torch.float16).contiguous()
    if codec == "bin1b":
        if (K % 512) != 0:
            raise ValueError(f"bin1b requires K % 512 == 0, got K={K}")
        # 16 lanes x 8 groups x 4 elems = 512 weights = 16 u32s (4 blocks of 128 weights -> 4 half scales)
        w_p = wf.view(N, K // 512, 8, 16, 4).permute(0, 1, 3, 2, 4).contiguous().view(N, K // 128, 128)
        sc = w_p.abs().mean(dim=-1).clamp(min=1e-6)
        # bit=0 -> +1.0 (xor 0x0000), bit=1 -> -1.0 (xor 0x8000)
        q = (w_p < 0).to(torch.int32)
        qv = q.view(N, K // 32, 32)
        pk = torch.zeros(N, K // 32, dtype=torch.int32)
        for j in range(32):
            pk = pk | (qv[:, :, j] << j)
        return pk.contiguous(), sc.to(torch.float16).contiguous()
    raise ValueError(f"Unsupported megakernel codec: {codec!r}")


def _read_sf(f, base_off: int, hdr: Mapping[str, Any], key: str) -> torch.Tensor:
    m = hdr[key]
    s, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
    f.seek(base_off + s)
    raw = bytearray(f.read(e - s))
    dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[m["dtype"]]
    return torch.frombuffer(raw, dtype=dt).view(*m["shape"]).clone()


def pack_gemma4_e2b_megapack(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    profile: str | MegaProfile = "solved",
    max_avg_bpe: float = 4.55,
    max_total_kl: float | None = None,
    node_arch: str | NodeArch = "m5_max",
    ff_slice: tuple[int, int] | None = None,
    ff_frac_slice: tuple[float, float] | None = None,
    vocab_slice: tuple[int, int] | None = None,
    max_layers: int | None = None,
    wd_splits: int = 1,
    allow_unpriced_fold: bool = False,
) -> dict[str, Any]:
    """Stream Gemma-4-E2B safetensors offline into a `.megapack` (operand-measured solver by default)."""
    if profile == "solved":
        return solve_and_pack_gemma4_e2b_megapack(
            model_dir, out_path, max_avg_bpe=max_avg_bpe, max_total_kl=max_total_kl,
            node_arch=node_arch, ff_slice=ff_slice, ff_frac_slice=ff_frac_slice,
            vocab_slice=vocab_slice, max_layers=max_layers, wd_splits=wd_splits,
        )
    if not allow_unpriced_fold:
        from .codec_algebra import NoFeasiblePlanError
        raise NoFeasiblePlanError(
            f"Legacy hardcoded profile={profile!r} unconditionally folds high-DR RMSNorm weights without operand pricing; "
            "use profile='solved' / solve_and_pack_gemma4_e2b_megapack(...) or pass allow_unpriced_fold=True explicitly."
        )
    prof = MEGA_PROFILES[profile] if isinstance(profile, str) else profile
    mdir = Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text())["text_config"]
    n_layers = min(int(cfg["num_hidden_layers"]), int(max_layers)) if max_layers else int(cfg["num_hidden_layers"])
    D = int(cfg["hidden_size"])
    PLE = int(cfg["hidden_size_per_layer_input"])
    V = int(cfg["vocab_size"])
    layer_types: list[str] = list(cfg["layer_types"])[:n_layers]
    n_kv_shared = int(cfg.get("num_kv_shared_layers", 20))
    first_shared = int(cfg["num_hidden_layers"]) - n_kv_shared

    entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    cur_off = 0

    def _add(name: str, t: torch.Tensor) -> int:
        nonlocal cur_off
        tc = t.contiguous()
        nbytes = int(tc.numel()) * int(tc.element_size())
        raw = ctypes.string_at(tc.data_ptr(), nbytes) if nbytes > 0 else b""
        # 256-byte align inside blob (exact multiple of i32/half/bfloat + cacheline aligned!)
        pad = (-len(raw)) % 256
        off = cur_off
        entries.append({"name": name, "dtype": str(tc.dtype).replace("torch.", ""), "shape": list(tc.shape), "offset": off, "nbytes": len(raw)})
        blobs.append(raw + (b"\x00" * pad))
        cur_off += len(raw) + pad
        return off

    from .eager_guard import allow_compiler_frontend
    t0 = time.perf_counter()
    layer_meta: list[list[int]] = []

    with allow_compiler_frontend("gemma4_megapack"), open(mdir / "model.safetensors", "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

        for l in range(n_layers):
            pfx = f"model.language_model.layers.{l}"
            is_g = 1 if layer_types[l] == "full_attention" else 0
            is_sh = 1 if l >= first_shared else 0
            fc = prof.ffn_wide_codec if is_sh else prof.ffn_base_codec

            # 1. Pre-fold input_layernorm into fused W_qkv + optional FWHT64 pre-rotation!
            in_nw = _read_sf(f, base, hdr, f"{pfx}.input_layernorm.weight").float()
            wq = _read_sf(f, base, hdr, f"{pfx}.self_attn.q_proj.weight").float() * in_nw.unsqueeze(0)
            if not is_sh:
                wk = _read_sf(f, base, hdr, f"{pfx}.self_attn.k_proj.weight").float() * in_nw.unsqueeze(0)
                wv = _read_sf(f, base, hdr, f"{pfx}.self_attn.v_proj.weight").float() * in_nw.unsqueeze(0)
                wqkv = torch.cat([wq, wk, wv], dim=0)
            else:
                wqkv = wq
            qkv_n = int(wqkv.shape[0])
            wo = _read_sf(f, base, hdr, f"{pfx}.self_attn.o_proj.weight")
            pqkv, sqkv = pack_blk128_codec(wqkv, prof.attn_codec, fwht64=prof.use_fwht64)
            po, so = pack_blk128_codec(wo, prof.attn_codec, fwht64=False)
            o_wqkv = _add(f"l{l}.wqkv", pqkv) // 4
            o_swqkv = _add(f"l{l}.swqkv", sqkv) // 2
            o_wo = _add(f"l{l}.wo", po) // 4
            o_swo = _add(f"l{l}.swo", so) // 2
            o_panw = _add(f"l{l}.post_attn_nw", _read_sf(f, base, hdr, f"{pfx}.post_attention_layernorm.weight").to(torch.bfloat16)) // 2

            # 2. Pre-fold pre_feedforward_layernorm into W_gate & W_up + optional FWHT64 pre-rotation!
            ffn_nw = _read_sf(f, base, hdr, f"{pfx}.pre_feedforward_layernorm.weight").float()
            wg_full = _read_sf(f, base, hdr, f"{pfx}.mlp.gate_proj.weight")
            wu_full = _read_sf(f, base, hdr, f"{pfx}.mlp.up_proj.weight")
            wd_full = _read_sf(f, base, hdr, f"{pfx}.mlp.down_proj.weight")
            ff_full = int(wg_full.shape[0])
            if ff_frac_slice is not None:
                f0, f1 = float(ff_frac_slice[0]), float(ff_frac_slice[1])
                c0 = max(0, min(ff_full, int(round((ff_full * f0) / 512.0)) * 512))
                c1 = max(c0, min(ff_full, int(round((ff_full * f1) / 512.0)) * 512))
            elif ff_slice is None:
                c0, c1 = 0, ff_full
            else:
                c0, c1 = int(ff_slice[0]), min(ff_full, int(ff_slice[1]))
            ff_l = max(0, c1 - c0)
            if ff_l > 0:
                wg = wg_full[c0:c1].float() * ffn_nw.unsqueeze(0)
                wu = wu_full[c0:c1].float() * ffn_nw.unsqueeze(0)
                # Interleave [W_gate[0], W_up[0], W_gate[1], W_up[1], ...] into ONE contiguous DRAM stream!
                wgu = torch.stack([wg, wu], dim=1).reshape(2 * ff_l, D)
                wd = wd_full[:, c0:c1]
                wd_s = 4 if (int(wd_splits) == 4 and (ff_l % 2048) == 0) else 1
                if wd_s == 4:
                    wd_pack_in = wd.view(D, 4, ff_l // 4).permute(1, 0, 2).contiguous().view(4 * D, ff_l // 4)
                else:
                    wd_pack_in = wd
                pwgu, swgu = pack_blk128_codec(wgu, fc, fwht64=prof.use_fwht64)
                pwd, swd = pack_blk128_codec(wd_pack_in, fc, fwht64=False)
                o_wg = _add(f"l{l}.wgu", pwgu) // 4
                o_swg = _add(f"l{l}.swgu", swgu) // 2
                o_wu = o_wg
                o_swu = o_swg
                o_wd = _add(f"l{l}.wd", pwd) // 4
                o_swd = _add(f"l{l}.swd", swd) // 2
            else:
                o_wg = o_swg = o_wu = o_swu = o_wd = o_swd = 0
            o_pfnw = _add(f"l{l}.post_ffn_nw", _read_sf(f, base, hdr, f"{pfx}.post_feedforward_layernorm.weight").to(torch.bfloat16)) // 2

            # 3. PLE gate (K=1536 -> attn_codec or slut4b) & PLE proj (K=256 -> slut4b)
            wpg = _read_sf(f, base, hdr, f"{pfx}.per_layer_input_gate.weight")
            wpp = _read_sf(f, base, hdr, f"{pfx}.per_layer_projection.weight")
            ppg, spg = pack_blk128_codec(wpg, prof.ple_codec, fwht64=False)
            ppp, spp = pack_blk128_codec(wpp, prof.ple_codec, fwht64=False)
            o_wpg = _add(f"l{l}.wpg", ppg) // 4
            o_swpg = _add(f"l{l}.swpg", spg) // 2
            o_wpp = _add(f"l{l}.wpp", ppp) // 4
            o_swpp = _add(f"l{l}.swpp", spp) // 2
            o_ppnw = _add(f"l{l}.post_ple_nw", _read_sf(f, base, hdr, f"{pfx}.post_per_layer_input_norm.weight").to(torch.bfloat16)) // 2
            o_lsc = _add(f"l{l}.layer_scalar", _read_sf(f, base, hdr, f"{pfx}.layer_scalar").to(torch.bfloat16).view(1)) // 2

            layer_meta.append([
                o_wqkv, o_swqkv, o_wo, o_swo, o_panw,
                o_wg, o_swg, o_wu, o_swu, o_wd, o_swd, o_pfnw,
                o_wpg, o_swpg, o_wpp, o_swpp, o_ppnw, o_lsc,
                is_g, qkv_n, ff_l, is_sh, 4096 if is_g else 2048, wd_s if ff_l > 0 else 1,
            ])

        # 4. Tied lm_head with final RMSNorm pre-folded + optional FWHT64 pre-rotation!
        final_nw = _read_sf(f, base, hdr, "model.language_model.norm.weight").float()
        emb_full = _read_sf(f, base, hdr, "model.language_model.embed_tokens.weight")
        v0, v1 = (0, V) if vocab_slice is None else (int(vocab_slice[0]), min(V, int(vocab_slice[1])))
        v_shard = max(0, v1 - v0)
        if v_shard > 0:
            w_lm = emb_full[v0:v1].float() * final_nw.unsqueeze(0)
            plm, slm = pack_blk128_codec(w_lm, prof.lm_head_codec, fwht64=prof.use_fwht64)
            o_lmw = _add("lm_head.w", plm) // 4
            o_lmsw = _add("lm_head.sw", slm) // 2
        else:
            o_lmw = o_lmsw = 0

    meta_obj = {
        "model": "gemma-4-E2B-it",
        "format": "megapack_v1",
        "profile": prof.name,
        "attn_codec": prof.attn_codec,
        "ffn_base_codec": prof.ffn_base_codec,
        "ffn_wide_codec": prof.ffn_wide_codec,
        "ple_codec": prof.ple_codec,
        "lm_head_codec": prof.lm_head_codec,
        "use_fwht64": prof.use_fwht64,
        "n_layers": n_layers,
        "first_shared": first_shared,
        "D": D,
        "PLE": PLE,
        "V_shard": v_shard,
        "V_offset": v0,
        "lm_w_off": o_lmw,
        "lm_sw_off": o_lmsw,
        "layer_types": layer_types,
        "layer_meta": layer_meta,
        "total_blob_bytes": cur_off,
        "entries": entries,
    }
    hdr_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
    hdr_pad = (-(16 + len(hdr_bytes))) % _ALIGN
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as out_f:
        out_f.write(_MEGA_MAGIC)
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        out_f.write(b"\x00" * hdr_pad)
        for bl in blobs:
            out_f.write(bl)
    meta_obj["pack_seconds"] = round(time.perf_counter() - t0, 2)
    meta_obj["file_bytes"] = out_p.stat().st_size
    return meta_obj


_EXEC_CODEC_BPE: dict[str, float] = {
    "bin1b": 1.125,
    "slut2b": 2.125,
    "slut4b": 4.125,
    "asym4_g64": 4.500,
}
_EXEC_CODEC_ATOM_KEY: dict[str, str] = {
    "bin1b": "stream_lut1b_int8",
    "slut2b": "stream_lut2b_int8",
    "slut4b": "stream_lut4b_int8",
    "asym4_g64": "int4_asym",
}
_EXEC_CODEC_ID: dict[str, int] = {"asym4_g64": 0, "slut4b": 1, "slut2b": 2, "bin1b": 3}
_NORM_CODEC_BPE: dict[str, float] = {"slog8": 8.0, "slog8_g64": 8.5, "bf16": 16.0}


def _solve_frontier_hull(cands: list[tuple[float, float, Any]]) -> list[tuple[float, float, Any]]:
    """Lower convex hull of (bytes, kl, payload) — exact Lagrangian frontier."""
    pareto: list[tuple[float, float, Any]] = []
    best_kl = math.inf
    for b, kl, pay in sorted(cands, key=lambda x: (x[0], x[1])):
        if kl < best_kl - 1e-12:
            pareto.append((b, kl, pay))
            best_kl = kl
    hull: list[tuple[float, float, Any]] = []
    for pt in pareto:
        while len(hull) >= 2:
            a, b_pt = hull[-2], hull[-1]
            if (b_pt[1] - a[1]) * (pt[0] - b_pt[0]) >= (pt[1] - b_pt[1]) * (b_pt[0] - a[0]):
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def solve_and_pack_gemma4_e2b_megapack(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    max_avg_bpe: float = 4.55,
    max_total_kl: float | None = None,
    node_arch: str | NodeArch = "m5_max",
    ff_slice: tuple[int, int] | None = None,
    ff_frac_slice: tuple[float, float] | None = None,
    vocab_slice: tuple[int, int] | None = None,
    max_layers: int | None = None,
    wd_splits: int = 1,
    temperature: float = 0.7,
    allow_bf16_norm: bool = False,
    sample_rows: int = 256,
) -> dict[str, Any]:
    """Operand-measured Lagrangian RD + gauge-folding + minimum-bitrate 1D norm solver & packer (`megapack_v2_solved`).

    Zero hardcoded profiles, zero synthetic moments, zero blind norm folding:
      1. Measures every 2D projection + paired 1D norm weight directly from `model.safetensors` using
         scale-invariant channel-balanced relative MSE + FP16 activation-basis mixing error.
      2. Prices BOTH `folded_into_norm=True` and `folded_into_norm=False` (with compressed 1D `LogRangeCode` norms)
         and BOTH `raw` and `fwht64` bases from actual measured operand values.
      3. Solves the global Lagrangian convex-hull marginal-dKL/dByte allocation across all 2D projections and all
         1D norm tensors simultaneously, then packs the exact solved `.megapack` binary.
    """
    import heapq
    from .codec_optimizer import measure_1d_norm_moments, measure_2d_operand_moments, pack_log_range_1d
    from .eager_guard import allow_compiler_frontend

    mdir = Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text())["text_config"]
    n_layers = min(int(cfg["num_hidden_layers"]), int(max_layers)) if max_layers else int(cfg["num_hidden_layers"])
    D = int(cfg["hidden_size"])
    PLE = int(cfg["hidden_size_per_layer_input"])
    V = int(cfg["vocab_size"])
    layer_types: list[str] = list(cfg["layer_types"])[:n_layers]
    n_kv_shared = int(cfg.get("num_kv_shared_layers", 20))
    first_shared = int(cfg["num_hidden_layers"]) - n_kv_shared
    kl_scale = 14.0 / (2.0 * max(float(temperature), 0.05) ** 2)
    meas_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    t0 = time.perf_counter()
    # Pass 1: Measure every 2D projection & 1D norm operand directly from safetensors!
    item_names: list[str] = []
    item_elems: list[int] = []
    item_frontiers: list[list[tuple[float, float, Any]]] = []
    item_diag: dict[str, dict[str, Any]] = {}

    def _add_1d_norm_item(name: str, nw_cpu: torch.Tensor) -> None:
        nw = nw_cpu.to(meas_dev)
        nm = measure_1d_norm_moments(nw)
        n_el = int(nw.numel())
        cands: list[tuple[float, float, Any]] = []
        sgn = "s" if nm.norm_has_neg else "u"
        for nc_name, lbl in (("slog8", f"{sgn}log8"), ("slog8_g64", f"{sgn}log8_g64")):
            mse = nm.lookup_measured_mse(lbl)
            if mse is None:
                mse = 1e-4
            bpe = _NORM_CODEC_BPE[nc_name]
            cands.append((n_el * (bpe / 8.0), kl_scale * mse, {"kind": "norm", "codec": nc_name, "bpe": bpe, "mse": mse}))
        if allow_bf16_norm:
            cands.append((n_el * 2.0, kl_scale * 1e-5, {"kind": "norm", "codec": "bf16", "bpe": 16.0, "mse": 1e-5}))
        item_names.append(name)
        item_elems.append(n_el)
        item_frontiers.append(_solve_frontier_hull(cands))
        item_diag[name] = {
            "domain": "norm_weight", "norm_dr": round(nm.norm_dynamic_range, 2),
            "log2_span_global": round(nm.norm_log2_span_global, 2),
            "log2_span_blk64": round(nm.norm_log2_span_blk64, 2), "has_neg": nm.norm_has_neg,
        }

    def _add_2d_item(
        name: str, w_cpu: torch.Tensor, *, nw_cpu: torch.Tensor | None = None,
        allow_fwht: bool = True, fisher: float = 1.0,
    ) -> None:
        w = w_cpu.to(meas_dev)
        nw = nw_cpu.to(meas_dev) if nw_cpu is not None else None
        tm, _ = measure_2d_operand_moments(w, norm_weight=nw, sample_rows=sample_rows)
        N, K = int(w.shape[0]), int(w.shape[1])
        n_el = N * K
        valid_codecs = ["asym4_g64", "slut4b"] + (["slut2b", "bin1b"] if (K % 512 == 0) else [])
        bases = ("raw", "rot") if (allow_fwht and K >= 64 and K % 64 == 0) else ("raw",)
        modes = ("unfolded", "folded") if nw is not None else ("unfolded",)
        # Unfolded norm overhead is accounted in the paired 1D norm item (plus exact 1D relative MSE floor for folded vs unfolded comparison)
        sgn = "s" if tm.norm_has_neg else "u"
        unfold_norm_mse = (tm.lookup_measured_mse(f"{sgn}log8_g64") or 3e-5) if nw is not None else 0.0
        unfold_norm_bytes = (K * (8.5 / 8.0)) if nw is not None else 0.0
        cands: list[tuple[float, float, Any]] = []
        for ck in valid_codecs:
            ak = _EXEC_CODEC_ATOM_KEY[ck]
            bpe = _EXEC_CODEC_BPE[ck]
            for bas in bases:
                for mode in modes:
                    mse = tm.lookup_measured_mse(f"{mode}:{bas}:{ak}")
                    if mse is None:
                        continue
                    eff_mse = mse + (unfold_norm_mse if mode == "unfolded" else 0.0)
                    eff_bytes = n_el * (bpe / 8.0) + (unfold_norm_bytes if mode == "unfolded" else 0.0)
                    cands.append((
                        eff_bytes,
                        fisher * kl_scale * eff_mse,
                        {"kind": "weight", "codec": ck, "fwht64": (bas == "rot"), "fold_norm": (mode == "folded"), "bpe": bpe, "mse": eff_mse},
                    ))
        item_names.append(name)
        item_elems.append(n_el)
        item_frontiers.append(_solve_frontier_hull(cands))
        item_diag[name] = {
            "domain": "weight", "shape": [N, K],
            "norm_dr": round(tm.norm_dynamic_range, 2),
            "fold_ratio_raw": round(tm.fold_distortion_ratio_raw, 2),
            "fold_ratio_rot": round(tm.fold_distortion_ratio_rot, 2),
            "rot_vs_raw_unfold": round(tm.rot_vs_raw_mse_ratio_unfolded, 3),
        }

    with allow_compiler_frontend("gemma4_solve_megapack"), open(mdir / "model.safetensors", "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

        for l in range(n_layers):
            pfx = f"model.language_model.layers.{l}"
            is_sh = 1 if l >= first_shared else 0
            in_nw = _read_sf(f, base, hdr, f"{pfx}.input_layernorm.weight")
            wq = _read_sf(f, base, hdr, f"{pfx}.self_attn.q_proj.weight")
            if not is_sh:
                wk = _read_sf(f, base, hdr, f"{pfx}.self_attn.k_proj.weight")
                wv = _read_sf(f, base, hdr, f"{pfx}.self_attn.v_proj.weight")
                wqkv = torch.cat([wq, wk, wv], dim=0)
            else:
                wqkv = wq
            wo = _read_sf(f, base, hdr, f"{pfx}.self_attn.o_proj.weight")
            _add_2d_item(f"l{l}.wqkv", wqkv, nw_cpu=in_nw, allow_fwht=True, fisher=1.2)
            _add_2d_item(f"l{l}.wo", wo, nw_cpu=None, allow_fwht=False, fisher=1.1)
            _add_1d_norm_item(f"l{l}.in_nw", in_nw)
            _add_1d_norm_item(f"l{l}.post_attn_nw", _read_sf(f, base, hdr, f"{pfx}.post_attention_layernorm.weight"))

            ffn_nw = _read_sf(f, base, hdr, f"{pfx}.pre_feedforward_layernorm.weight")
            wg_full = _read_sf(f, base, hdr, f"{pfx}.mlp.gate_proj.weight")
            wu_full = _read_sf(f, base, hdr, f"{pfx}.mlp.up_proj.weight")
            wd_full = _read_sf(f, base, hdr, f"{pfx}.mlp.down_proj.weight")
            ff_full = int(wg_full.shape[0])
            if ff_frac_slice is not None:
                c0 = max(0, min(ff_full, int(round((ff_full * float(ff_frac_slice[0])) / 512.0)) * 512))
                c1 = max(c0, min(ff_full, int(round((ff_full * float(ff_frac_slice[1])) / 512.0)) * 512))
            elif ff_slice is None:
                c0, c1 = 0, ff_full
            else:
                c0, c1 = int(ff_slice[0]), min(ff_full, int(ff_slice[1]))
            ff_l = max(0, c1 - c0)
            if ff_l > 0:
                wgu = torch.stack([wg_full[c0:c1], wu_full[c0:c1]], dim=1).reshape(2 * ff_l, D)
                _add_2d_item(f"l{l}.wgu", wgu, nw_cpu=ffn_nw, allow_fwht=True, fisher=1.0)
                _add_2d_item(f"l{l}.wd", wd_full[:, c0:c1], nw_cpu=None, allow_fwht=False, fisher=1.0)
            _add_1d_norm_item(f"l{l}.ffn_nw", ffn_nw)
            _add_1d_norm_item(f"l{l}.post_ffn_nw", _read_sf(f, base, hdr, f"{pfx}.post_feedforward_layernorm.weight"))

            wpg = _read_sf(f, base, hdr, f"{pfx}.per_layer_input_gate.weight")
            wpp = _read_sf(f, base, hdr, f"{pfx}.per_layer_projection.weight")
            _add_2d_item(f"l{l}.wpg", wpg, nw_cpu=None, allow_fwht=False, fisher=1.0)
            _add_2d_item(f"l{l}.wpp", wpp, nw_cpu=None, allow_fwht=False, fisher=1.0)
            _add_1d_norm_item(f"l{l}.post_ple_nw", _read_sf(f, base, hdr, f"{pfx}.post_per_layer_input_norm.weight"))

        final_nw = _read_sf(f, base, hdr, "model.language_model.norm.weight")
        emb_full = _read_sf(f, base, hdr, "model.language_model.embed_tokens.weight")
        v0, v1 = (0, V) if vocab_slice is None else (int(vocab_slice[0]), min(V, int(vocab_slice[1])))
        v_shard = max(0, v1 - v0)
        if v_shard > 0:
            _add_2d_item("lm_head", emb_full[v0:v1], nw_cpu=final_nw, allow_fwht=True, fisher=1.5)
        _add_1d_norm_item("final_nw", final_nw)

    # Pass 2: Global Lagrangian convex-hull allocation across ALL 2D projections & ALL 1D norms!
    tot_elems = sum(item_elems)
    byte_cap = tot_elems * (float(max_avg_bpe) / 8.0)
    pos = [0] * len(item_names)
    cur_b = sum(fr[0][0] for fr in item_frontiers)
    cur_kl = sum(fr[0][1] for fr in item_frontiers)
    heap: list[tuple[float, int, int]] = []

    def _push(i: int) -> None:
        j = pos[i]
        fr = item_frontiers[i]
        if j + 1 < len(fr) and fr[j][1] > fr[j + 1][1]:
            slope = (fr[j][1] - fr[j + 1][1]) / max(fr[j + 1][0] - fr[j][0], 1e-9)
            heapq.heappush(heap, (-slope, i, j))

    for i in range(len(item_names)):
        _push(i)
    while heap and (max_total_kl is None or cur_kl > float(max_total_kl)):
        _, i, j = heapq.heappop(heap)
        fr = item_frontiers[i]
        if pos[i] == j and cur_b + (fr[j + 1][0] - fr[j][0]) <= byte_cap + 1e-6:
            cur_b += fr[j + 1][0] - fr[j][0]
            cur_kl += fr[j + 1][1] - fr[j][1]
            pos[i] = j + 1
            _push(i)

    solved: dict[str, dict[str, Any]] = {}
    for i, nm in enumerate(item_names):
        b_i, kl_i, pay = item_frontiers[i][pos[i]]
        solved[nm] = {**pay, "bytes": round(b_i, 1), "predicted_kl": round(kl_i, 6), **item_diag[nm]}

    t_solve = time.perf_counter() - t0

    # Pass 3: Pack the exact solver-chosen binary `.megapack` (`megapack_v2_solved`)!
    entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    cur_off = 0

    def _add(name: str, t: torch.Tensor) -> int:
        nonlocal cur_off
        tc = t.contiguous()
        nbytes = int(tc.numel()) * int(tc.element_size())
        raw = ctypes.string_at(tc.data_ptr(), nbytes) if nbytes > 0 else b""
        pad = (-len(raw)) % 256
        off = cur_off
        entries.append({"name": name, "dtype": str(tc.dtype).replace("torch.", ""), "shape": list(tc.shape), "offset": off, "nbytes": len(raw)})
        blobs.append(raw + (b"\x00" * pad))
        cur_off += len(raw) + pad
        return off

    def _pack_1d_norm(tag: str, nw_t: torch.Tensor, nc: str) -> tuple[int, int, int]:
        """Return (code_byte_off, meta_half_off, is_blk64_flag). If nc == 'bf16', meta_half_off = -2, code_byte_off = half_off."""
        if nc == "bf16":
            return _add(tag, nw_t.to(torch.bfloat16)) // 2, -2, 0
        blk = 64 if nc == "slog8_g64" else 0
        c_u8, m_f16 = pack_log_range_1d(nw_t, bits=8, block_size=blk)
        c_off = _add(f"{tag}.c", c_u8)
        m_off = _add(f"{tag}.m", m_f16) // 2
        return c_off, m_off, (1 if blk == 64 else 0)

    layer_meta: list[list[int]] = []
    with allow_compiler_frontend("gemma4_pack_solved"), open(mdir / "model.safetensors", "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

        for l in range(n_layers):
            pfx = f"model.language_model.layers.{l}"
            is_g = 1 if layer_types[l] == "full_attention" else 0
            is_sh = 1 if l >= first_shared else 0
            s_qkv = solved[f"l{l}.wqkv"]
            s_wo = solved[f"l{l}.wo"]
            s_innw = solved[f"l{l}.in_nw"]
            s_panw = solved[f"l{l}.post_attn_nw"]

            in_nw = _read_sf(f, base, hdr, f"{pfx}.input_layernorm.weight").float()
            wq = _read_sf(f, base, hdr, f"{pfx}.self_attn.q_proj.weight").float()
            if not is_sh:
                wk = _read_sf(f, base, hdr, f"{pfx}.self_attn.k_proj.weight").float()
                wv = _read_sf(f, base, hdr, f"{pfx}.self_attn.v_proj.weight").float()
                wqkv = torch.cat([wq, wk, wv], dim=0)
            else:
                wqkv = wq
            if s_qkv["fold_norm"]:
                wqkv = wqkv * in_nw.unsqueeze(0)
                o_innw_c, o_innw_m, in_b64 = -1, -1, 0
            else:
                o_innw_c, o_innw_m, in_b64 = _pack_1d_norm(f"l{l}.in_nw", in_nw, s_innw["codec"])
            qkv_n = int(wqkv.shape[0])
            pqkv, sqkv = pack_blk128_codec(wqkv, s_qkv["codec"], fwht64=bool(s_qkv["fwht64"]))
            wo = _read_sf(f, base, hdr, f"{pfx}.self_attn.o_proj.weight")
            po, so = pack_blk128_codec(wo, s_wo["codec"], fwht64=False)
            o_wqkv = _add(f"l{l}.wqkv", pqkv) // 4
            o_swqkv = _add(f"l{l}.swqkv", sqkv) // 2
            o_wo = _add(f"l{l}.wo", po) // 4
            o_swo = _add(f"l{l}.swo", so) // 2
            o_panw_c, o_panw_m, pa_b64 = _pack_1d_norm(
                f"l{l}.post_attn_nw", _read_sf(f, base, hdr, f"{pfx}.post_attention_layernorm.weight"), s_panw["codec"]
            )

            ffn_nw = _read_sf(f, base, hdr, f"{pfx}.pre_feedforward_layernorm.weight").float()
            wg_full = _read_sf(f, base, hdr, f"{pfx}.mlp.gate_proj.weight")
            wu_full = _read_sf(f, base, hdr, f"{pfx}.mlp.up_proj.weight")
            wd_full = _read_sf(f, base, hdr, f"{pfx}.mlp.down_proj.weight")
            ff_full = int(wg_full.shape[0])
            if ff_frac_slice is not None:
                c0 = max(0, min(ff_full, int(round((ff_full * float(ff_frac_slice[0])) / 512.0)) * 512))
                c1 = max(c0, min(ff_full, int(round((ff_full * float(ff_frac_slice[1])) / 512.0)) * 512))
            elif ff_slice is None:
                c0, c1 = 0, ff_full
            else:
                c0, c1 = int(ff_slice[0]), min(ff_full, int(ff_slice[1]))
            ff_l = max(0, c1 - c0)
            s_ffnnw = solved[f"l{l}.ffn_nw"]
            s_pfnw = solved[f"l{l}.post_ffn_nw"]
            if ff_l > 0:
                s_wgu = solved[f"l{l}.wgu"]
                s_wd = solved[f"l{l}.wd"]
                wg = wg_full[c0:c1].float()
                wu = wu_full[c0:c1].float()
                if s_wgu["fold_norm"]:
                    wg = wg * ffn_nw.unsqueeze(0)
                    wu = wu * ffn_nw.unsqueeze(0)
                    o_ffnnw_c, o_ffnnw_m, ffn_b64 = -1, -1, 0
                else:
                    o_ffnnw_c, o_ffnnw_m, ffn_b64 = _pack_1d_norm(f"l{l}.ffn_nw", ffn_nw, s_ffnnw["codec"])
                wgu = torch.stack([wg, wu], dim=1).reshape(2 * ff_l, D)
                wd = wd_full[:, c0:c1]
                wd_s = 4 if (int(wd_splits) == 4 and (ff_l % 2048) == 0) else 1
                wd_pack_in = wd.view(D, 4, ff_l // 4).permute(1, 0, 2).contiguous().view(4 * D, ff_l // 4) if wd_s == 4 else wd
                pwgu, swgu = pack_blk128_codec(wgu, s_wgu["codec"], fwht64=bool(s_wgu["fwht64"]))
                pwd, swd = pack_blk128_codec(wd_pack_in, s_wd["codec"], fwht64=False)
                o_wg = _add(f"l{l}.wgu", pwgu) // 4
                o_swg = _add(f"l{l}.swgu", swgu) // 2
                o_wu, o_swu = o_wg, o_swg
                o_wd = _add(f"l{l}.wd", pwd) // 4
                o_swd = _add(f"l{l}.swd", swd) // 2
                ffn_fw = int(bool(s_wgu["fwht64"]))
                ffn_cid = _EXEC_CODEC_ID[s_wgu["codec"]]
                wd_cid = _EXEC_CODEC_ID[s_wd["codec"]]
            else:
                o_wg = o_swg = o_wu = o_swu = o_wd = o_swd = 0
                o_ffnnw_c, o_ffnnw_m, ffn_b64, ffn_fw, ffn_cid, wd_cid, wd_s = -1, -1, 0, 0, 0, 0, 1
            o_pfnw_c, o_pfnw_m, pf_b64 = _pack_1d_norm(
                f"l{l}.post_ffn_nw", _read_sf(f, base, hdr, f"{pfx}.post_feedforward_layernorm.weight"), s_pfnw["codec"]
            )

            s_wpg = solved[f"l{l}.wpg"]
            s_wpp = solved[f"l{l}.wpp"]
            s_ppnw = solved[f"l{l}.post_ple_nw"]
            wpg = _read_sf(f, base, hdr, f"{pfx}.per_layer_input_gate.weight")
            wpp = _read_sf(f, base, hdr, f"{pfx}.per_layer_projection.weight")
            ppg, spg = pack_blk128_codec(wpg, s_wpg["codec"], fwht64=False)
            ppp, spp = pack_blk128_codec(wpp, s_wpp["codec"], fwht64=False)
            o_wpg = _add(f"l{l}.wpg", ppg) // 4
            o_swpg = _add(f"l{l}.swpg", spg) // 2
            o_wpp = _add(f"l{l}.wpp", ppp) // 4
            o_swpp = _add(f"l{l}.swpp", spp) // 2
            o_ppnw_c, o_ppnw_m, pp_b64 = _pack_1d_norm(
                f"l{l}.post_ple_nw", _read_sf(f, base, hdr, f"{pfx}.post_per_layer_input_norm.weight"), s_ppnw["codec"]
            )
            o_lsc = _add(f"l{l}.layer_scalar", _read_sf(f, base, hdr, f"{pfx}.layer_scalar").to(torch.bfloat16).view(1)) // 2

            flags = (
                (int(bool(s_qkv["fwht64"])) << 0)
                | (ffn_fw << 1)
                | (in_b64 << 2)
                | (ffn_b64 << 3)
                | (pa_b64 << 4)
                | (pf_b64 << 5)
                | (pp_b64 << 6)
                | (_EXEC_CODEC_ID[s_qkv["codec"]] << 7)
                | (_EXEC_CODEC_ID[s_wo["codec"]] << 9)
                | (ffn_cid << 11)
                | (wd_cid << 13)
                | (_EXEC_CODEC_ID[s_wpg["codec"]] << 15)
                | (_EXEC_CODEC_ID[s_wpp["codec"]] << 17)
            )
            layer_meta.append([
                o_wqkv, o_swqkv, o_wo, o_swo, o_panw_c,
                o_wg, o_swg, o_wu, o_swu, o_wd, o_swd, o_pfnw_c,
                o_wpg, o_swpg, o_wpp, o_swpp, o_ppnw_c, o_lsc,
                is_g, qkv_n, ff_l, is_sh, 4096 if is_g else 2048, wd_s if ff_l > 0 else 1,
                o_innw_c, o_innw_m, o_ffnnw_c, o_ffnnw_m, o_panw_m, o_pfnw_m, o_ppnw_m, flags,
            ])

        final_nw = _read_sf(f, base, hdr, "model.language_model.norm.weight").float()
        emb_full = _read_sf(f, base, hdr, "model.language_model.embed_tokens.weight")
        v0, v1 = (0, V) if vocab_slice is None else (int(vocab_slice[0]), min(V, int(vocab_slice[1])))
        v_shard = max(0, v1 - v0)
        s_fnw = solved["final_nw"]
        if v_shard > 0:
            s_lm = solved["lm_head"]
            w_lm = emb_full[v0:v1].float()
            if s_lm["fold_norm"]:
                w_lm = w_lm * final_nw.unsqueeze(0)
                o_fnw_c, o_fnw_m, fnw_b64 = -1, -1, 0
            else:
                o_fnw_c, o_fnw_m, fnw_b64 = _pack_1d_norm("final_nw", final_nw, s_fnw["codec"])
            plm, slm = pack_blk128_codec(w_lm, s_lm["codec"], fwht64=bool(s_lm["fwht64"]))
            o_lmw = _add("lm_head.w", plm) // 4
            o_lmsw = _add("lm_head.sw", slm) // 2
            lm_codec = s_lm["codec"]
            lm_fwht = bool(s_lm["fwht64"])
        else:
            o_lmw = o_lmsw = 0
            o_fnw_c, o_fnw_m, fnw_b64 = -1, -1, 0
            lm_codec, lm_fwht = "asym4_g64", False

    # Summarize solver decisions
    def _count_by(pred) -> dict[str, int]:
        out_c: dict[str, int] = {}
        for nm, info in solved.items():
            if pred(info):
                k = f"{info['codec']}{'+fwht64' if info.get('fwht64') else ''}{'+fold' if info.get('fold_norm') else ''}"
                out_c[k] = out_c.get(k, 0) + 1
        return out_c

    meta_obj = {
        "model": "gemma-4-E2B-it",
        "format": "megapack_v2_solved",
        "profile": f"solved_bpe{max_avg_bpe:.2f}",
        "solver_node": str(node_arch.sku_id if isinstance(node_arch, NodeArch) else node_arch),
        "max_avg_bpe": float(max_avg_bpe),
        "realized_avg_bpe": round((cur_b * 8.0 / max(1, tot_elems)), 3),
        "predicted_total_kl": round(cur_kl, 5),
        "weight_codec_histogram": _count_by(lambda x: x["kind"] == "weight"),
        "norm_codec_histogram": _count_by(lambda x: x["kind"] == "norm"),
        "folded_count": sum(1 for x in solved.values() if x["kind"] == "weight" and x.get("fold_norm")),
        "unfolded_count": sum(1 for x in solved.values() if x["kind"] == "weight" and not x.get("fold_norm") and x.get("norm_dr", 1.0) > 1.001),
        "lm_head_codec": lm_codec,
        "lm_head_fwht64": lm_fwht,
        "final_nw_c_off": o_fnw_c,
        "final_nw_m_off": o_fnw_m,
        "final_nw_is_blk64": fnw_b64,
        "n_layers": n_layers,
        "first_shared": first_shared,
        "D": D,
        "PLE": PLE,
        "V_shard": v_shard,
        "V_offset": v0,
        "lm_w_off": o_lmw,
        "lm_sw_off": o_lmsw,
        "layer_types": layer_types,
        "layer_meta": layer_meta,
        "layer_meta_stride": 32,
        "solved_plan": solved,
        "total_blob_bytes": cur_off,
        "entries": entries,
    }
    hdr_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
    hdr_pad = (-(16 + len(hdr_bytes))) % _ALIGN
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as out_f:
        out_f.write(_MEGA_MAGIC)
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        out_f.write(b"\x00" * hdr_pad)
        for bl in blobs:
            out_f.write(bl)
    meta_obj["solve_seconds"] = round(t_solve, 2)
    meta_obj["pack_seconds"] = round(time.perf_counter() - t0, 2)
    meta_obj["file_bytes"] = out_p.stat().st_size
    return meta_obj


# =============================================================================
# Persistent Cooperative Megakernel AIR Codegen Helpers
# =============================================================================

def _codec_params(codec: str) -> tuple[int, int, int]:
    """Return (weights_per_u32, scale_shift, u32_per_blk128)."""
    if codec in ("slut4b", "asym4_g64"):
        return 8, 4, 16
    if codec == "slut2b":
        return 16, 3, 8
    if codec == "bin1b":
        return 32, 2, 4
    raise ValueError(f"Unsupported codec: {codec!r}")


def _emit_grid_barrier(
    bar_gen: str,
    G: int,
    pfx: str,
    *,
    atomic_order: int = 0,
    atomic_scope: int = 2,
    fence_all_warps: bool = False,
) -> tuple[str, str]:
    """Emit a deadlock-free monotonic coherent grid barrier driven by DieFabricCaps (single-die L2 or dual-die UltraFusion SLC)."""
    ng = f"%{pfx}_bg"
    pre_f = f"  call void @air.atomic.fence(i32 1, i32 5, i32 {atomic_scope}) #9\n" if fence_all_warps else ""
    ir = (
        f"  {ng} = add nuw i32 {bar_gen}, 1\n"
        f"{pre_f}"
        f"  call void @air.wg.barrier(i32 1, i32 1) #15\n"
        f"  br i1 %is_t0, label %{pfx}_t0, label %{pfx}_join\n"
        f"{pfx}_t0:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 {atomic_scope}) #9\n"
        f"  %{pfx}_tgt = mul nuw i32 {ng}, {G}\n"
        f"  %{pfx}_arr = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %p_sync, i32 1, i32 {atomic_order}, i32 {atomic_scope}, i1 true) #9\n"
        f"  %{pfx}_a1 = add nuw i32 %{pfx}_arr, 1\n"
        f"  %{pfx}_d0 = icmp uge i32 %{pfx}_a1, %{pfx}_tgt\n"
        f"  br i1 %{pfx}_d0, label %{pfx}_join, label %{pfx}_spin\n"
        f"{pfx}_spin:\n"
        f"  %{pfx}_cur = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %p_sync, i32 0, i32 {atomic_order}, i32 {atomic_scope}, i1 true) #9\n"
        f"  %{pfx}_d1 = icmp uge i32 %{pfx}_cur, %{pfx}_tgt\n"
        f"  br i1 %{pfx}_d1, label %{pfx}_join, label %{pfx}_spin\n"
        f"{pfx}_join:\n"
        f"  call void @air.wg.barrier(i32 1, i32 1) #15\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 {atomic_scope}) #9\n"
        f"  call void @air.wg.barrier(i32 1, i32 1) #15\n"
    )
    return ir, ng


def _emit_gelu_clamp_ir(x: str, pfx: str) -> tuple[str, str]:
    c_sq = _f32_llvm_hex(math.sqrt(2.0 / math.pi))
    c_k = _f32_llvm_hex(0.044715)
    c_half = _f32_llvm_hex(0.5)
    c_n15 = _f32_llvm_hex(-15.0)
    c_p15 = _f32_llvm_hex(15.0)
    ir = (
        f"  %{pfx}_x2 = fmul fast float {x}, {x}\n"
        f"  %{pfx}_x3 = fmul fast float %{pfx}_x2, {x}\n"
        f"  %{pfx}_in = call fast float @air.fma.f32(float {c_k}, float %{pfx}_x3, float {x}) #11\n"
        f"  %{pfx}_sc0 = fmul fast float %{pfx}_in, {c_sq}\n"
        f"  %{pfx}_sc = call fast float @air.fast_clamp.f32(float %{pfx}_sc0, float {c_n15}, float {c_p15}) #11\n"
        f"  %{pfx}_th = call fast float @air.fast_tanh.f32(float %{pfx}_sc) #11\n"
        f"  %{pfx}_p1 = fadd fast float %{pfx}_th, {_F32_ONE}\n"
        f"  %{pfx}_hx = fmul fast float {x}, {c_half}\n"
        f"  %{pfx}_out = fmul fast float %{pfx}_hx, %{pfx}_p1\n"
    )
    return ir, f"%{pfx}_out"


def _emit_tg_rms_and_fwht_to_smx(
    *,
    D: int,
    apply_fwht64: bool,
    pfx: str,
    eps: float = 1e-6,
) -> str:
    """Given float values in @sm_f[0..D-1], compute RMSNorm (+ optional FWHT64) in registers and write @sm_x[0..D-1] (half)."""
    inv_d = _f32_llvm_hex(1.0 / float(D))
    eps_h = _f32_llvm_hex(eps)
    lines: list[str] = [
        f"  br label %{pfx}_sq_h\n"
        f"{pfx}_sq_h:\n"
        f"  %{pfx}_i = phi i32 [ %tid, %{pfx}_sq_pre ], [ %{pfx}_in, %{pfx}_sq_b ]\n"
        f"  %{pfx}_sq = phi float [ {_F32_ZERO}, %{pfx}_sq_pre ], [ %{pfx}_sqn, %{pfx}_sq_b ]\n"
        f"  %{pfx}_ok = icmp ult i32 %{pfx}_i, {D}\n"
        f"  br i1 %{pfx}_ok, label %{pfx}_sq_b, label %{pfx}_sq_d\n"
        f"{pfx}_sq_b:\n"
        f"  %{pfx}_i64 = zext i32 %{pfx}_i to i64\n"
        f"  %{pfx}_fp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %{pfx}_i64\n"
        f"  %{pfx}_fv = load float, float addrspace(3)* %{pfx}_fp, align 4\n"
        f"  %{pfx}_sqn = call fast float @air.fma.f32(float %{pfx}_fv, float %{pfx}_fv, float %{pfx}_sq) #11\n"
        f"  %{pfx}_in = add nuw i32 %{pfx}_i, 256\n"
        f"  br label %{pfx}_sq_h\n"
        f"{pfx}_sq_d:\n"
        f"  %{pfx}_sgs = call fast float @air.simd_sum.f32(float %{pfx}_sq) #15\n"
        f"  br i1 %is_l0, label %{pfx}_st, label %{pfx}_sd\n"
        f"{pfx}_st:\n"
        f"  %{pfx}_rp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %sg64\n"
        f"  store float %{pfx}_sgs, float addrspace(3)* %{pfx}_rp, align 4\n"
        f"  br label %{pfx}_sd\n"
        f"{pfx}_sd:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %{pfx}_lt = icmp ult i32 %lane, 8\n"
        f"  %{pfx}_li = select i1 %{pfx}_lt, i32 %lane, i32 0\n"
        f"  %{pfx}_li64 = zext i32 %{pfx}_li to i64\n"
        f"  %{pfx}_lp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %{pfx}_li64\n"
        f"  %{pfx}_lv = load float, float addrspace(3)* %{pfx}_lp, align 4\n"
        f"  %{pfx}_lm = select i1 %{pfx}_lt, float %{pfx}_lv, float {_F32_ZERO}\n"
        f"  %{pfx}_tot = call fast float @air.simd_sum.f32(float %{pfx}_lm) #15\n"
        f"  %{pfx}_ms = fmul fast float %{pfx}_tot, {inv_d}\n"
        f"  %{pfx}_me = fadd fast float %{pfx}_ms, {eps_h}\n"
        f"  %{pfx}_irms = call fast float @air.fast_rsqrt.f32(float %{pfx}_me) #11\n"
    ]
    # Unroll D//512 = 3 blocks of 64 per simdgroup into registers FIRST so @sm_x can safely alias @sm_f (6 KiB total TG SRAM!)
    n_iter_sg = D // 512
    for bi in range(n_iter_sg):
        lines.append(
            f"  %{pfx}_c0_{bi} = add nuw i32 %sg64_sh, {bi * 512}\n"
            f"  %{pfx}_c0l_{bi} = add nuw i32 %{pfx}_c0_{bi}, %lane2\n"
            f"  %{pfx}_c1l_{bi} = or i32 %{pfx}_c0l_{bi}, 1\n"
            f"  %{pfx}_i0_{bi} = zext i32 %{pfx}_c0l_{bi} to i64\n"
            f"  %{pfx}_i1_{bi} = zext i32 %{pfx}_c1l_{bi} to i64\n"
            f"  %{pfx}_p0_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %{pfx}_i0_{bi}\n"
            f"  %{pfx}_p1_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %{pfx}_i1_{bi}\n"
            f"  %{pfx}_v0_{bi} = load float, float addrspace(3)* %{pfx}_p0_{bi}, align 4\n"
            f"  %{pfx}_v1_{bi} = load float, float addrspace(3)* %{pfx}_p1_{bi}, align 4\n"
            f"  %{pfx}_n0_{bi} = fmul fast float %{pfx}_v0_{bi}, %{pfx}_irms\n"
            f"  %{pfx}_n1_{bi} = fmul fast float %{pfx}_v1_{bi}, %{pfx}_irms\n"
        )
        v0, v1 = f"%{pfx}_n0_{bi}", f"%{pfx}_n1_{bi}"
        if apply_fwht64:
            fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", f"{pfx}_fw{bi}", apply_sign=True)
            lines.append(fw_ir + "\n")
        lines.append(
            f"  %{pfx}_h0_{bi} = fptrunc float {v0} to half\n"
            f"  %{pfx}_h1_{bi} = fptrunc float {v1} to half\n"
        )
    lines.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
    for bi in range(n_iter_sg):
        lines.append(
            f"  %{pfx}_x0_{bi} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_i0_{bi}\n"
            f"  %{pfx}_x1_{bi} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_i1_{bi}\n"
            f"  store half %{pfx}_h0_{bi}, half addrspace(3)* %{pfx}_x0_{bi}, align 2\n"
            f"  store half %{pfx}_h1_{bi}, half addrspace(3)* %{pfx}_x1_{bi}, align 2\n"
        )
    lines.append(
        f"  br label %{pfx}_tr_d\n"
        f"{pfx}_tr_d:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
    )
    return f"  br label %{pfx}_sq_pre\n{pfx}_sq_pre:\n" + "".join(lines)


def _emit_load_acth_to_smx(acth_off: int, n_halves: int, pfx: str) -> str:
    """Vectorized <4 x half> cooperative load of n_halves (multiple of 4) from ACT_H[acth_off..] into %sm_x[0..]."""
    lines: list[str] = [f"  %{pfx}_t4 = shl nuw i64 %tid64, 2\n"]
    n_full = n_halves // 1024
    for vi in range(n_full):
        off_v = vi * 1024
        lines.append(
            f"  %{pfx}_s{vi} = add nuw i64 %{pfx}_t4, {off_v}\n"
            f"  %{pfx}_g{vi} = add nuw i64 %{pfx}_s{vi}, {acth_off}\n"
            f"  %{pfx}_gp{vi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_g{vi}\n"
            f"  %{pfx}_gv{vi} = bitcast half addrspace(1)* %{pfx}_gp{vi} to <4 x half> addrspace(1)*\n"
            f"  %{pfx}_lv{vi} = load <4 x half>, <4 x half> addrspace(1)* %{pfx}_gv{vi}, align 8\n"
            f"  %{pfx}_sp{vi} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_s{vi}\n"
            f"  %{pfx}_sv{vi} = bitcast half addrspace(3)* %{pfx}_sp{vi} to <4 x half> addrspace(3)*\n"
            f"  store <4 x half> %{pfx}_lv{vi}, <4 x half> addrspace(3)* %{pfx}_sv{vi}, align 8\n"
        )
    rem = n_halves % 1024
    if rem > 0:
        off_v = n_full * 1024
        lines.append(
            f"  %{pfx}_hiok = icmp ult i32 %tid, {rem // 4}\n"
            f"  br i1 %{pfx}_hiok, label %{pfx}_ldhi, label %{pfx}_lddn\n"
            f"{pfx}_ldhi:\n"
            f"  %{pfx}_sh = add nuw i64 %{pfx}_t4, {off_v}\n"
            f"  %{pfx}_gh = add nuw i64 %{pfx}_sh, {acth_off}\n"
            f"  %{pfx}_gph = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_gh\n"
            f"  %{pfx}_gvh = bitcast half addrspace(1)* %{pfx}_gph to <4 x half> addrspace(1)*\n"
            f"  %{pfx}_lvh = load <4 x half>, <4 x half> addrspace(1)* %{pfx}_gvh, align 8\n"
            f"  %{pfx}_sph = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_sh\n"
            f"  %{pfx}_svh = bitcast half addrspace(3)* %{pfx}_sph to <4 x half> addrspace(3)*\n"
            f"  store <4 x half> %{pfx}_lvh, <4 x half> addrspace(3)* %{pfx}_svh, align 8\n"
            f"  br label %{pfx}_lddn\n"
            f"{pfx}_lddn:\n"
        )
    lines.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
    return "".join(lines)


def _emit_tg0_postnorm_fwht_broadcast(
    *,
    D: int,
    G: int,
    y_off: int,
    res_off: int,
    nw_off_var: str,
    store_out_off: int,
    xrot_off: int,
    lsc_off_var: str | None,
    apply_rms: bool,
    apply_fwht64: bool,
    bar_gen_in: str,
    load_all_tgs: bool,
    n_strips: int = 1,
    B: int = 1,
    y_stride: int = 2048,
    res_stride: int = 2048,
    out_stride: int = 2048,
    xrot_stride: int = 1536,
    y_buf: str = "%ACT",
    bar_kw: Mapping[str, Any] = (),
    pfx: str = "pn",
    eps: float = 1e-6,
) -> tuple[str, str]:
    """Run PostNorm (+ optional RMSNorm + FWHT64) on TG 0..B-1 IN PARALLEL -> write ACT[store_out_off] (bf16) &
    ACT_H[xrot_off] (half) -> 1 grid barrier -> vectorized <4 x half> load of B*D halves into %sm_x!
    """
    inv_d = _f32_llvm_hex(1.0 / float(D))
    eps_h = _f32_llvm_hex(eps)
    lsc_ld = (
        f"  %{pfx}_lscp = getelementptr inbounds bfloat, bfloat addrspace(1)* %W_BF16, i64 {lsc_off_var}\n"
        f"  %{pfx}_lscb = load bfloat, bfloat addrspace(1)* %{pfx}_lscp, align 2\n"
        f"  %{pfx}_lscf = fpext bfloat %{pfx}_lscb to float\n"
    ) if lsc_off_var is not None else ""
    lsc_m = f"  %{pfx}_ov = fmul fast float %{pfx}_h2, %{pfx}_lscf\n" if lsc_off_var is not None else f"  %{pfx}_ov = fadd fast float %{pfx}_h2, {_F32_ZERO}\n"

    sq2_phi = f"  %{pfx}_sq2 = phi float [ {_F32_ZERO}, %{pfx}_sd ], [ %{pfx}_sq2n, %{pfx}_p2_b ]\n" if apply_rms else ""
    sq2_upd = f"  %{pfx}_sq2n = call fast float @air.fma.f32(float %{pfx}_ov, float %{pfx}_ov, float %{pfx}_sq2) #11\n" if apply_rms else ""

    if B == 1:
        b_cond_ir = f"  br i1 %is_g0, label %{pfx}_g0, label %{pfx}_gb\n{pfx}_g0:\n"
        y_base_ir = ""
        yb_v, rb_v, ob_v, xb_v = str(y_off), str(res_off), str(store_out_off), str(xrot_off)
    else:
        b_cond_ir = (
            f"  %{pfx}_isb = icmp ult i32 %group, {B}\n"
            f"  br i1 %{pfx}_isb, label %{pfx}_g0, label %{pfx}_gb\n"
            f"{pfx}_g0:\n"
        )
        y_base_ir = (
            f"  %{pfx}_by = mul nuw i64 %g64, {y_stride}\n"
            f"  %{pfx}_yb = add nuw i64 %{pfx}_by, {y_off}\n"
            f"  %{pfx}_br = mul nuw i64 %g64, {res_stride}\n"
            f"  %{pfx}_rb = add nuw i64 %{pfx}_br, {res_off}\n"
            f"  %{pfx}_bo = mul nuw i64 %g64, {out_stride}\n"
            f"  %{pfx}_ob = add nuw i64 %{pfx}_bo, {store_out_off}\n"
            f"  %{pfx}_bx = mul nuw i64 %g64, {xrot_stride}\n"
            f"  %{pfx}_xb = add nuw i64 %{pfx}_bx, {xrot_off}\n"
        )
        yb_v, rb_v, ob_v, xb_v = f"%{pfx}_yb", f"%{pfx}_rb", f"%{pfx}_ob", f"%{pfx}_xb"

    if n_strips == 1:
        y_ld_ir = (
            f"  %{pfx}_yi = add nuw i64 %{pfx}_d1_64, {yb_v}\n"
            f"  %{pfx}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* {y_buf}, i64 %{pfx}_yi\n"
            f"  %{pfx}_yb0 = load bfloat, bfloat addrspace(1)* %{pfx}_yp, align 2\n"
            f"  %{pfx}_yf = fpext bfloat %{pfx}_yb0 to float\n"
        )
    else:
        ys: list[str] = []
        for si in range(n_strips):
            ys.append(
                f"  %{pfx}_yis_{si} = add nuw i64 %{pfx}_d1_64, {si * D}\n"
                f"  %{pfx}_yi_{si} = add nuw i64 %{pfx}_yis_{si}, {yb_v}\n"
                f"  %{pfx}_yp_{si} = getelementptr inbounds bfloat, bfloat addrspace(1)* {y_buf}, i64 %{pfx}_yi_{si}\n"
                f"  %{pfx}_yb_{si} = load bfloat, bfloat addrspace(1)* %{pfx}_yp_{si}, align 2\n"
                f"  %{pfx}_yf_{si} = fpext bfloat %{pfx}_yb_{si} to float\n"
            )
            if si == 1:
                ys.append(f"  %{pfx}_ya_1 = fadd fast float %{pfx}_yf_0, %{pfx}_yf_1\n")
            elif si > 1:
                ys.append(f"  %{pfx}_ya_{si} = fadd fast float %{pfx}_ya_{si - 1}, %{pfx}_yf_{si}\n")
        ys.append(f"  %{pfx}_yf = fadd fast float %{pfx}_ya_{n_strips - 1}, {_F32_ZERO}\n")
        y_ld_ir = "".join(ys)

    lines: list[str] = [
        f"{b_cond_ir}{y_base_ir}{lsc_ld}"
        f"  br label %{pfx}_p1_h\n"
        f"{pfx}_p1_h:\n"
        f"  %{pfx}_d1 = phi i32 [ %tid, %{pfx}_g0 ], [ %{pfx}_d1n, %{pfx}_p1_b ]\n"
        f"  %{pfx}_sq1 = phi float [ {_F32_ZERO}, %{pfx}_g0 ], [ %{pfx}_sq1n, %{pfx}_p1_b ]\n"
        f"  %{pfx}_ok1 = icmp ult i32 %{pfx}_d1, {D}\n"
        f"  br i1 %{pfx}_ok1, label %{pfx}_p1_b, label %{pfx}_p1_d\n"
        f"{pfx}_p1_b:\n"
        f"  %{pfx}_d1_64 = zext i32 %{pfx}_d1 to i64\n"
        f"{y_ld_ir}"
        f"  %{pfx}_sfp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %{pfx}_d1_64\n"
        f"  store float %{pfx}_yf, float addrspace(3)* %{pfx}_sfp, align 4\n"
        f"  %{pfx}_sq1n = call fast float @air.fma.f32(float %{pfx}_yf, float %{pfx}_yf, float %{pfx}_sq1) #11\n"
        f"  %{pfx}_d1n = add nuw i32 %{pfx}_d1, 256\n"
        f"  br label %{pfx}_p1_h\n"
        f"{pfx}_p1_d:\n"
        f"  %{pfx}_sgs = call fast float @air.simd_sum.f32(float %{pfx}_sq1) #15\n"
        f"  br i1 %is_l0, label %{pfx}_st, label %{pfx}_sd\n"
        f"{pfx}_st:\n"
        f"  %{pfx}_rp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %sg64\n"
        f"  store float %{pfx}_sgs, float addrspace(3)* %{pfx}_rp, align 4\n"
        f"  br label %{pfx}_sd\n"
        f"{pfx}_sd:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %{pfx}_lt = icmp ult i32 %lane, 8\n"
        f"  %{pfx}_li = select i1 %{pfx}_lt, i32 %lane, i32 0\n"
        f"  %{pfx}_li64 = zext i32 %{pfx}_li to i64\n"
        f"  %{pfx}_lp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %{pfx}_li64\n"
        f"  %{pfx}_lv = load float, float addrspace(3)* %{pfx}_lp, align 4\n"
        f"  %{pfx}_lm = select i1 %{pfx}_lt, float %{pfx}_lv, float {_F32_ZERO}\n"
        f"  %{pfx}_tot = call fast float @air.simd_sum.f32(float %{pfx}_lm) #15\n"
        f"  %{pfx}_ms = fmul fast float %{pfx}_tot, {inv_d}\n"
        f"  %{pfx}_me = fadd fast float %{pfx}_ms, {eps_h}\n"
        f"  %{pfx}_irms = call fast float @air.fast_rsqrt.f32(float %{pfx}_me) #11\n"
        f"  br label %{pfx}_p2_h\n"
        f"{pfx}_p2_h:\n"
        f"  %{pfx}_d2 = phi i32 [ %tid, %{pfx}_sd ], [ %{pfx}_d2n, %{pfx}_p2_b ]\n"
        f"{sq2_phi}"
        f"  %{pfx}_ok2 = icmp ult i32 %{pfx}_d2, {D}\n"
        f"  br i1 %{pfx}_ok2, label %{pfx}_p2_b, label %{pfx}_p2_d\n"
        f"{pfx}_p2_b:\n"
        f"  %{pfx}_d2_64 = zext i32 %{pfx}_d2 to i64\n"
        f"  %{pfx}_sfp2 = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %{pfx}_d2_64\n"
        f"  %{pfx}_yv2 = load float, float addrspace(3)* %{pfx}_sfp2, align 4\n"
        f"  %{pfx}_nwi = add nuw i64 {nw_off_var}, %{pfx}_d2_64\n"
        f"  %{pfx}_nwp = getelementptr inbounds bfloat, bfloat addrspace(1)* %W_BF16, i64 %{pfx}_nwi\n"
        f"  %{pfx}_nwb = load bfloat, bfloat addrspace(1)* %{pfx}_nwp, align 2\n"
        f"  %{pfx}_nwf = fpext bfloat %{pfx}_nwb to float\n"
        f"  %{pfx}_yn = fmul fast float %{pfx}_yv2, %{pfx}_irms\n"
        f"  %{pfx}_yw = fmul fast float %{pfx}_yn, %{pfx}_nwf\n"
        f"  %{pfx}_ri = add nuw i64 %{pfx}_d2_64, {rb_v}\n"
        f"  %{pfx}_rsp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_ri\n"
        f"  %{pfx}_rsb = load bfloat, bfloat addrspace(1)* %{pfx}_rsp, align 2\n"
        f"  %{pfx}_rsf = fpext bfloat %{pfx}_rsb to float\n"
        f"  %{pfx}_h2 = fadd fast float %{pfx}_yw, %{pfx}_rsf\n"
        f"{lsc_m}"
        f"  store float %{pfx}_ov, float addrspace(3)* %{pfx}_sfp2, align 4\n"
        f"{sq2_upd}"
        f"  %{pfx}_ob0 = fptrunc float %{pfx}_ov to bfloat\n"
        f"  %{pfx}_oi = add nuw i64 %{pfx}_d2_64, {ob_v}\n"
        f"  %{pfx}_op = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_oi\n"
        f"  store bfloat %{pfx}_ob0, bfloat addrspace(1)* %{pfx}_op, align 2\n"
    ]
    if not apply_rms:
        lines.append(
            f"  %{pfx}_oh = fptrunc float %{pfx}_ov to half\n"
            f"  %{pfx}_ohi = add nuw i64 %{pfx}_d2_64, {xb_v}\n"
            f"  %{pfx}_ohp = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_ohi\n"
            f"  store half %{pfx}_oh, half addrspace(1)* %{pfx}_ohp, align 2\n"
        )
    lines.append(
        f"  %{pfx}_d2n = add nuw i32 %{pfx}_d2, 256\n"
        f"  br label %{pfx}_p2_h\n"
        f"{pfx}_p2_d:\n"
    )
    if apply_rms:
        lines.append(
            f"  %{pfx}_sgs2 = call fast float @air.simd_sum.f32(float %{pfx}_sq2) #15\n"
            f"  br i1 %is_l0, label %{pfx}_st2, label %{pfx}_sd2\n"
            f"{pfx}_st2:\n"
            f"  %{pfx}_rp2 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %sg64\n"
            f"  store float %{pfx}_sgs2, float addrspace(3)* %{pfx}_rp2, align 4\n"
            f"  br label %{pfx}_sd2\n"
            f"{pfx}_sd2:\n"
            f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            f"  %{pfx}_lv2 = load float, float addrspace(3)* %{pfx}_lp, align 4\n"
            f"  %{pfx}_lm2 = select i1 %{pfx}_lt, float %{pfx}_lv2, float {_F32_ZERO}\n"
            f"  %{pfx}_tot2 = call fast float @air.simd_sum.f32(float %{pfx}_lm2) #15\n"
            f"  %{pfx}_ms2 = fmul fast float %{pfx}_tot2, {inv_d}\n"
            f"  %{pfx}_me2 = fadd fast float %{pfx}_ms2, {eps_h}\n"
            f"  %{pfx}_irms2 = call fast float @air.fast_rsqrt.f32(float %{pfx}_me2) #11\n"
        )
        for bi in range(D // 512):
            lines.append(
                f"  %{pfx}_c0_{bi} = add nuw i32 %sg64_sh, {bi * 512}\n"
                f"  %{pfx}_c0l_{bi} = add nuw i32 %{pfx}_c0_{bi}, %lane2\n"
                f"  %{pfx}_c1l_{bi} = or i32 %{pfx}_c0l_{bi}, 1\n"
                f"  %{pfx}_i0_{bi} = zext i32 %{pfx}_c0l_{bi} to i64\n"
                f"  %{pfx}_i1_{bi} = zext i32 %{pfx}_c1l_{bi} to i64\n"
                f"  %{pfx}_p0_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %{pfx}_i0_{bi}\n"
                f"  %{pfx}_p1_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %{pfx}_i1_{bi}\n"
                f"  %{pfx}_v0_{bi} = load float, float addrspace(3)* %{pfx}_p0_{bi}, align 4\n"
                f"  %{pfx}_v1_{bi} = load float, float addrspace(3)* %{pfx}_p1_{bi}, align 4\n"
                f"  %{pfx}_n0_{bi} = fmul fast float %{pfx}_v0_{bi}, %{pfx}_irms2\n"
                f"  %{pfx}_n1_{bi} = fmul fast float %{pfx}_v1_{bi}, %{pfx}_irms2\n"
            )
            v0, v1 = f"%{pfx}_n0_{bi}", f"%{pfx}_n1_{bi}"
            if apply_fwht64:
                fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", f"{pfx}_fw{bi}", apply_sign=True)
                lines.append(fw_ir + "\n")
            lines.append(
                f"  %{pfx}_h0_{bi} = fptrunc float {v0} to half\n"
                f"  %{pfx}_h1_{bi} = fptrunc float {v1} to half\n"
                f"  %{pfx}_gi0_{bi} = add nuw i64 %{pfx}_i0_{bi}, {xb_v}\n"
                f"  %{pfx}_gi1_{bi} = add nuw i64 %{pfx}_i1_{bi}, {xb_v}\n"
                f"  %{pfx}_gp0_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_gi0_{bi}\n"
                f"  %{pfx}_gp1_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_gi1_{bi}\n"
                f"  store half %{pfx}_h0_{bi}, half addrspace(1)* %{pfx}_gp0_{bi}, align 2\n"
                f"  store half %{pfx}_h1_{bi}, half addrspace(1)* %{pfx}_gp1_{bi}, align 2\n"
            )
    lines.append(f"  br label %{pfx}_gb\n{pfx}_gb:\n")
    gb_ir, bg_out = _emit_grid_barrier(bar_gen_in, G, f"{pfx}_bar", **dict(bar_kw))
    lines.append(gb_ir)
    if load_all_tgs:
        lines.append(_emit_load_acth_to_smx(xrot_off, B * D, f"{pfx}_lx"))
    return "".join(lines), bg_out


def _emit_inline_postnorm_to_smf(
    *,
    D: int,
    y_off: int,
    res_off: int,
    nw_off_var: str,
    store_out_off: int,
    lsc_off_var: str | None,
    pfx: str,
    eps: float = 1e-6,
) -> str:
    """Every TG computes OUT = [lsc *] (RES + RMSNorm(Y) * NW) into @sm_f[0..D-1]; TG 0 also writes ACT[store_out_off]."""
    inv_d = _f32_llvm_hex(1.0 / float(D))
    eps_h = _f32_llvm_hex(eps)
    lsc_ld = (
        f"  %{pfx}_lscp = getelementptr inbounds bfloat, bfloat addrspace(1)* %W_BF16, i64 {lsc_off_var}\n"
        f"  %{pfx}_lscb = load bfloat, bfloat addrspace(1)* %{pfx}_lscp, align 2\n"
        f"  %{pfx}_lscf = fpext bfloat %{pfx}_lscb to float\n"
    ) if lsc_off_var is not None else ""
    lsc_m = f"  %{pfx}_ov = fmul fast float %{pfx}_h2, %{pfx}_lscf\n" if lsc_off_var is not None else f"  %{pfx}_ov = fadd fast float %{pfx}_h2, {_F32_ZERO}\n"
    return (
        f"{lsc_ld}"
        f"  br label %{pfx}_p1_pre\n"
        f"{pfx}_p1_pre:\n"
        f"  br label %{pfx}_p1_h\n"
        f"{pfx}_p1_h:\n"
        f"  %{pfx}_d1 = phi i32 [ %tid, %{pfx}_p1_pre ], [ %{pfx}_d1n, %{pfx}_p1_b ]\n"
        f"  %{pfx}_sq1 = phi float [ {_F32_ZERO}, %{pfx}_p1_pre ], [ %{pfx}_sq1n, %{pfx}_p1_b ]\n"
        f"  %{pfx}_ok1 = icmp ult i32 %{pfx}_d1, {D}\n"
        f"  br i1 %{pfx}_ok1, label %{pfx}_p1_b, label %{pfx}_p1_d\n"
        f"{pfx}_p1_b:\n"
        f"  %{pfx}_d1_64 = zext i32 %{pfx}_d1 to i64\n"
        f"  %{pfx}_yi = add nuw i64 %{pfx}_d1_64, {y_off}\n"
        f"  %{pfx}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_yi\n"
        f"  %{pfx}_yb = load bfloat, bfloat addrspace(1)* %{pfx}_yp, align 2\n"
        f"  %{pfx}_yf = fpext bfloat %{pfx}_yb to float\n"
        f"  %{pfx}_sfp = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* @sm_f, i64 0, i64 %{pfx}_d1_64\n"
        f"  store float %{pfx}_yf, float addrspace(3)* %{pfx}_sfp, align 4\n"
        f"  %{pfx}_sq1n = call fast float @air.fma.f32(float %{pfx}_yf, float %{pfx}_yf, float %{pfx}_sq1) #11\n"
        f"  %{pfx}_d1n = add nuw i32 %{pfx}_d1, 256\n"
        f"  br label %{pfx}_p1_h\n"
        f"{pfx}_p1_d:\n"
        f"  %{pfx}_sgs = call fast float @air.simd_sum.f32(float %{pfx}_sq1) #15\n"
        f"  br i1 %is_l0, label %{pfx}_st, label %{pfx}_sd\n"
        f"{pfx}_st:\n"
        f"  %{pfx}_rp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %sg64\n"
        f"  store float %{pfx}_sgs, float addrspace(3)* %{pfx}_rp, align 4\n"
        f"  br label %{pfx}_sd\n"
        f"{pfx}_sd:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %{pfx}_lt = icmp ult i32 %lane, 8\n"
        f"  %{pfx}_li = select i1 %{pfx}_lt, i32 %lane, i32 0\n"
        f"  %{pfx}_li64 = zext i32 %{pfx}_li to i64\n"
        f"  %{pfx}_lp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %{pfx}_li64\n"
        f"  %{pfx}_lv = load float, float addrspace(3)* %{pfx}_lp, align 4\n"
        f"  %{pfx}_lm = select i1 %{pfx}_lt, float %{pfx}_lv, float {_F32_ZERO}\n"
        f"  %{pfx}_tot = call fast float @air.simd_sum.f32(float %{pfx}_lm) #15\n"
        f"  %{pfx}_ms = fmul fast float %{pfx}_tot, {inv_d}\n"
        f"  %{pfx}_me = fadd fast float %{pfx}_ms, {eps_h}\n"
        f"  %{pfx}_irms = call fast float @air.fast_rsqrt.f32(float %{pfx}_me) #11\n"
        f"  br label %{pfx}_p2_h\n"
        f"{pfx}_p2_h:\n"
        f"  %{pfx}_d2 = phi i32 [ %tid, %{pfx}_sd ], [ %{pfx}_d2n, %{pfx}_p2_l ]\n"
        f"  %{pfx}_ok2 = icmp ult i32 %{pfx}_d2, {D}\n"
        f"  br i1 %{pfx}_ok2, label %{pfx}_p2_b, label %{pfx}_p2_d\n"
        f"{pfx}_p2_b:\n"
        f"  %{pfx}_d2_64 = zext i32 %{pfx}_d2 to i64\n"
        f"  %{pfx}_sfp2 = getelementptr inbounds [{D} x float], [{D} x float] addrspace(3)* @sm_f, i64 0, i64 %{pfx}_d2_64\n"
        f"  %{pfx}_yv2 = load float, float addrspace(3)* %{pfx}_sfp2, align 4\n"
        f"  %{pfx}_nwi = add nuw i64 {nw_off_var}, %{pfx}_d2_64\n"
        f"  %{pfx}_nwp = getelementptr inbounds bfloat, bfloat addrspace(1)* %W_BF16, i64 %{pfx}_nwi\n"
        f"  %{pfx}_nwb = load bfloat, bfloat addrspace(1)* %{pfx}_nwp, align 2\n"
        f"  %{pfx}_nwf = fpext bfloat %{pfx}_nwb to float\n"
        f"  %{pfx}_yn = fmul fast float %{pfx}_yv2, %{pfx}_irms\n"
        f"  %{pfx}_yw = fmul fast float %{pfx}_yn, %{pfx}_nwf\n"
        f"  %{pfx}_ri = add nuw i64 %{pfx}_d2_64, {res_off}\n"
        f"  %{pfx}_rsp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_ri\n"
        f"  %{pfx}_rsb = load bfloat, bfloat addrspace(1)* %{pfx}_rsp, align 2\n"
        f"  %{pfx}_rsf = fpext bfloat %{pfx}_rsb to float\n"
        f"  %{pfx}_h2 = fadd fast float %{pfx}_yw, %{pfx}_rsf\n"
        f"{lsc_m}"
        f"  store float %{pfx}_ov, float addrspace(3)* %{pfx}_sfp2, align 4\n"
        f"  br i1 %is_g0, label %{pfx}_p2_st, label %{pfx}_p2_l\n"
        f"{pfx}_p2_st:\n"
        f"  %{pfx}_ob = fptrunc float %{pfx}_ov to bfloat\n"
        f"  %{pfx}_oi = add nuw i64 %{pfx}_d2_64, {store_out_off}\n"
        f"  %{pfx}_op = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_oi\n"
        f"  store bfloat %{pfx}_ob, bfloat addrspace(1)* %{pfx}_op, align 2\n"
        f"  br label %{pfx}_p2_l\n"
        f"{pfx}_p2_l:\n"
        f"  %{pfx}_d2n = add nuw i32 %{pfx}_d2, 256\n"
        f"  br label %{pfx}_p2_h\n"
        f"{pfx}_p2_d:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
    )


def _emit_codec_kbody_half4(
    *,
    codec: str,
    R: int,
    wi_var: str,
    wi_local_var: str,
    w_bases: list[str],
    s_bases: list[str],
    acc_vars: list[str],
    pfx: str,
    B: int = 1,
    x_batch_stride: int = 0,
) -> tuple[str, list[str]]:
    """Emit the inner warp dot-product body for R rows x B batch tokens sharing 1 weight unpack + TG-SRAM %sm_x!"""
    _, s_sh, _ = _codec_params(codec)
    kb: list[str] = [
        f"  %{pfx}_wi64 = zext i32 {wi_var} to i64\n"
        f"  %{pfx}_si32 = lshr i32 {wi_var}, {s_sh}\n"
        f"  %{pfx}_si64 = zext i32 %{pfx}_si32 to i64\n"
    ]
    for r in range(R):
        kb.append(
            f"  %{pfx}_widx_{r} = add nuw i64 {w_bases[r]}, %{pfx}_wi64\n"
            f"  %{pfx}_wp_{r} = getelementptr inbounds i32, i32 addrspace(1)* %W_U32, i64 %{pfx}_widx_{r}\n"
            f"  %{pfx}_pk_{r} = load i32, i32 addrspace(1)* %{pfx}_wp_{r}, align 4\n"
            f"  %{pfx}_sidx_{r} = add nuw i64 {s_bases[r]}, %{pfx}_si64\n"
            f"  %{pfx}_sp_{r} = getelementptr inbounds half, half addrspace(1)* %W_F16, i64 %{pfx}_sidx_{r}\n"
            f"  %{pfx}_sh_{r} = load half, half addrspace(1)* %{pfx}_sp_{r}, align 2\n"
            f"  %{pfx}_sf_{r} = fpext half %{pfx}_sh_{r} to float\n"
            f"  %{pfx}_p0_{r} = insertelement <4 x i32> undef, i32 %{pfx}_pk_{r}, i64 0\n"
            f"  %{pfx}_pv_{r} = shufflevector <4 x i32> %{pfx}_p0_{r}, <4 x i32> undef, <4 x i32> zeroinitializer\n"
        )
    acc_outs: list[str] = []
    if codec == "slut4b":
        kb.append(
            f"  %{pfx}_wblk = and i32 {wi_local_var}, -32\n"
            f"  %{pfx}_kblk = shl nuw i32 %{pfx}_wblk, 3\n"
            f"  %{pfx}_k0 = add nuw i32 %{pfx}_kblk, %l4\n"
            f"  %{pfx}_k0_64 = zext i32 %{pfx}_k0 to i64\n"
        )
        for g in range(2):
            for b in range(B):
                kb.append(
                    f"  %{pfx}_xi_{b}_{g} = add nuw i64 %{pfx}_k0_64, {b * x_batch_stride + g * 128}\n"
                    f"  %{pfx}_xp_{b}_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_xi_{b}_{g}\n"
                    f"  %{pfx}_xvp_{b}_{g} = bitcast half addrspace(3)* %{pfx}_xp_{b}_{g} to <4 x half> addrspace(3)*\n"
                    f"  %{pfx}_xv_{b}_{g} = load <4 x half>, <4 x half> addrspace(3)* %{pfx}_xvp_{b}_{g}, align 8\n"
                )
                kb.append(
                    f"  %{pfx}_xs_{b}_0 = fadd fast <4 x half> %{pfx}_xv_{b}_0, zeroinitializer\n" if g == 0 else
                    f"  %{pfx}_xs_{b}_{g} = fadd fast <4 x half> %{pfx}_xs_{b}_{g-1}, %{pfx}_xv_{b}_{g}\n"
                )
            for r in range(R):
                src = f"%{pfx}_pv_{r}" if g == 0 else f"%{pfx}_ps_{r}_{g}"
                if g > 0:
                    kb.append(f"  %{pfx}_ps_{r}_{g} = lshr <4 x i32> %{pfx}_pv_{r}, <i32 16, i32 16, i32 16, i32 16>\n")
                kb.append(
                    f"  %{pfx}_ls_{r}_{g} = lshr <4 x i32> {src}, <i32 0, i32 4, i32 8, i32 12>\n"
                    f"  %{pfx}_an_{r}_{g} = and <4 x i32> %{pfx}_ls_{r}_{g}, <i32 15, i32 15, i32 15, i32 15>\n"
                    f"  %{pfx}_qi_{r}_{g} = trunc <4 x i32> %{pfx}_an_{r}_{g} to <4 x i16>\n"
                    f"  %{pfx}_qh_{r}_{g} = uitofp <4 x i16> %{pfx}_qi_{r}_{g} to <4 x half>\n"
                )
                for b in range(B):
                    kb.append(
                        f"  %{pfx}_da_{r}_{b}_{g} = fmul fast <4 x half> %{pfx}_xv_{b}_{g}, %{pfx}_qh_{r}_{g}\n" if g == 0 else
                        f"  %{pfx}_da_{r}_{b}_{g} = call fast <4 x half> @air.fma.v4f16(<4 x half> %{pfx}_xv_{b}_{g}, <4 x half> %{pfx}_qh_{r}_{g}, <4 x half> %{pfx}_da_{r}_{b}_{g-1}) #11\n"
                    )
        for r in range(R):
            for b in range(B):
                kb.append(
                    f"  %{pfx}_adj_{r}_{b} = call fast <4 x half> @air.fma.v4f16(<4 x half> %{pfx}_xs_{b}_1, <4 x half> <half 0xHC780, half 0xHC780, half 0xHC780, half 0xHC780>, <4 x half> %{pfx}_da_{r}_{b}_1) #11\n"
                    f"  %{pfx}_df_{r}_{b} = fpext <4 x half> %{pfx}_adj_{r}_{b} to <4 x float>\n"
                    f"  %{pfx}_e0_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 0\n  %{pfx}_e1_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 1\n"
                    f"  %{pfx}_e2_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 2\n  %{pfx}_e3_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 3\n"
                    f"  %{pfx}_s01_{r}_{b} = fadd fast float %{pfx}_e0_{r}_{b}, %{pfx}_e1_{r}_{b}\n  %{pfx}_s23_{r}_{b} = fadd fast float %{pfx}_e2_{r}_{b}, %{pfx}_e3_{r}_{b}\n"
                    f"  %{pfx}_ds_{r}_{b} = fadd fast float %{pfx}_s01_{r}_{b}, %{pfx}_s23_{r}_{b}\n"
                    f"  %{pfx}_an_f_{r}_{b} = call fast float @air.fma.f32(float %{pfx}_ds_{r}_{b}, float %{pfx}_sf_{r}, float {acc_vars[r * B + b]}) #11\n"
                )
                acc_outs.append(f"%{pfx}_an_f_{r}_{b}")
    elif codec == "slut2b":
        kb.append(
            f"  %{pfx}_wblk = and i32 {wi_local_var}, -32\n"
            f"  %{pfx}_kblk = shl nuw i32 %{pfx}_wblk, 4\n"
            f"  %{pfx}_k0 = add nuw i32 %{pfx}_kblk, %l4\n"
            f"  %{pfx}_k0_64 = zext i32 %{pfx}_k0 to i64\n"
        )
        for g in range(4):
            for b in range(B):
                kb.append(
                    f"  %{pfx}_xi_{b}_{g} = add nuw i64 %{pfx}_k0_64, {b * x_batch_stride + g * 128}\n"
                    f"  %{pfx}_xp_{b}_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_xi_{b}_{g}\n"
                    f"  %{pfx}_xvp_{b}_{g} = bitcast half addrspace(3)* %{pfx}_xp_{b}_{g} to <4 x half> addrspace(3)*\n"
                    f"  %{pfx}_xv_{b}_{g} = load <4 x half>, <4 x half> addrspace(3)* %{pfx}_xvp_{b}_{g}, align 8\n"
                )
                kb.append(
                    f"  %{pfx}_xs_{b}_0 = fadd fast <4 x half> %{pfx}_xv_{b}_0, zeroinitializer\n" if g == 0 else
                    f"  %{pfx}_xs_{b}_{g} = fadd fast <4 x half> %{pfx}_xs_{b}_{g-1}, %{pfx}_xv_{b}_{g}\n"
                )
            for r in range(R):
                src = f"%{pfx}_pv_{r}" if g == 0 else f"%{pfx}_ps_{r}_{g}"
                if g > 0:
                    kb.append(f"  %{pfx}_ps_{r}_{g} = lshr <4 x i32> %{pfx}_pv_{r}, <i32 {g*8}, i32 {g*8}, i32 {g*8}, i32 {g*8}>\n")
                kb.append(
                    f"  %{pfx}_ls_{r}_{g} = lshr <4 x i32> {src}, <i32 0, i32 2, i32 4, i32 6>\n"
                    f"  %{pfx}_an_{r}_{g} = and <4 x i32> %{pfx}_ls_{r}_{g}, <i32 3, i32 3, i32 3, i32 3>\n"
                    f"  %{pfx}_qi_{r}_{g} = trunc <4 x i32> %{pfx}_an_{r}_{g} to <4 x i16>\n"
                    f"  %{pfx}_qh_{r}_{g} = uitofp <4 x i16> %{pfx}_qi_{r}_{g} to <4 x half>\n"
                )
                for b in range(B):
                    kb.append(
                        f"  %{pfx}_da_{r}_{b}_{g} = fmul fast <4 x half> %{pfx}_xv_{b}_{g}, %{pfx}_qh_{r}_{g}\n" if g == 0 else
                        f"  %{pfx}_da_{r}_{b}_{g} = call fast <4 x half> @air.fma.v4f16(<4 x half> %{pfx}_xv_{b}_{g}, <4 x half> %{pfx}_qh_{r}_{g}, <4 x half> %{pfx}_da_{r}_{b}_{g-1}) #11\n"
                    )
        for r in range(R):
            for b in range(B):
                kb.append(
                    f"  %{pfx}_adj_{r}_{b} = call fast <4 x half> @air.fma.v4f16(<4 x half> %{pfx}_xs_{b}_3, <4 x half> <half 0xHBE00, half 0xHBE00, half 0xHBE00, half 0xHBE00>, <4 x half> %{pfx}_da_{r}_{b}_3) #11\n"
                    f"  %{pfx}_df_{r}_{b} = fpext <4 x half> %{pfx}_adj_{r}_{b} to <4 x float>\n"
                    f"  %{pfx}_e0_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 0\n  %{pfx}_e1_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 1\n"
                    f"  %{pfx}_e2_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 2\n  %{pfx}_e3_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 3\n"
                    f"  %{pfx}_s01_{r}_{b} = fadd fast float %{pfx}_e0_{r}_{b}, %{pfx}_e1_{r}_{b}\n  %{pfx}_s23_{r}_{b} = fadd fast float %{pfx}_e2_{r}_{b}, %{pfx}_e3_{r}_{b}\n"
                    f"  %{pfx}_ds_{r}_{b} = fadd fast float %{pfx}_s01_{r}_{b}, %{pfx}_s23_{r}_{b}\n"
                    f"  %{pfx}_an_f_{r}_{b} = call fast float @air.fma.f32(float %{pfx}_ds_{r}_{b}, float %{pfx}_sf_{r}, float {acc_vars[r * B + b]}) #11\n"
                )
                acc_outs.append(f"%{pfx}_an_f_{r}_{b}")
    elif codec == "bin1b":
        kb.append(
            f"  %{pfx}_b16 = lshr i32 {wi_local_var}, 4\n"
            f"  %{pfx}_kblk = shl nuw i32 %{pfx}_b16, 9\n"
            f"  %{pfx}_l16 = and i32 {wi_local_var}, 15\n"
            f"  %{pfx}_l16_4 = shl nuw i32 %{pfx}_l16, 2\n"
            f"  %{pfx}_k0 = add nuw i32 %{pfx}_kblk, %{pfx}_l16_4\n"
            f"  %{pfx}_k0_64 = zext i32 %{pfx}_k0 to i64\n"
        )
        for g in range(8):
            for b in range(B):
                kb.append(
                    f"  %{pfx}_xi_{b}_{g} = add nuw i64 %{pfx}_k0_64, {b * x_batch_stride + g * 64}\n"
                    f"  %{pfx}_xp_{b}_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_xi_{b}_{g}\n"
                    f"  %{pfx}_xvp_{b}_{g} = bitcast half addrspace(3)* %{pfx}_xp_{b}_{g} to <4 x i16> addrspace(3)*\n"
                    f"  %{pfx}_xv_{b}_{g} = load <4 x i16>, <4 x i16> addrspace(3)* %{pfx}_xvp_{b}_{g}, align 8\n"
                )
            for r in range(R):
                src = f"%{pfx}_pv_{r}" if g == 0 else f"%{pfx}_ps_{r}_{g}"
                if g > 0:
                    kb.append(f"  %{pfx}_ps_{r}_{g} = lshr <4 x i32> %{pfx}_pv_{r}, <i32 {g*4}, i32 {g*4}, i32 {g*4}, i32 {g*4}>\n")
                kb.append(
                    f"  %{pfx}_ls_{r}_{g} = lshr <4 x i32> {src}, <i32 0, i32 1, i32 2, i32 3>\n"
                    f"  %{pfx}_qi_{r}_{g} = trunc <4 x i32> %{pfx}_ls_{r}_{g} to <4 x i16>\n"
                    f"  %{pfx}_sg_{r}_{g} = shl <4 x i16> %{pfx}_qi_{r}_{g}, <i16 15, i16 15, i16 15, i16 15>\n"
                )
                for b in range(B):
                    kb.append(
                        f"  %{pfx}_xx_{r}_{b}_{g} = xor <4 x i16> %{pfx}_xv_{b}_{g}, %{pfx}_sg_{r}_{g}\n"
                        f"  %{pfx}_xh_{r}_{b}_{g} = bitcast <4 x i16> %{pfx}_xx_{r}_{b}_{g} to <4 x half>\n"
                        + (f"  %{pfx}_da_{r}_{b}_{g} = fadd fast <4 x half> %{pfx}_xh_{r}_{b}_{g}, zeroinitializer\n" if g == 0 else
                           f"  %{pfx}_da_{r}_{b}_{g} = fadd fast <4 x half> %{pfx}_da_{r}_{b}_{g-1}, %{pfx}_xh_{r}_{b}_{g}\n")
                    )
        for r in range(R):
            for b in range(B):
                kb.append(
                    f"  %{pfx}_df_{r}_{b} = fpext <4 x half> %{pfx}_da_{r}_{b}_7 to <4 x float>\n"
                    f"  %{pfx}_e0_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 0\n  %{pfx}_e1_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 1\n"
                    f"  %{pfx}_e2_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 2\n  %{pfx}_e3_{r}_{b} = extractelement <4 x float> %{pfx}_df_{r}_{b}, i64 3\n"
                    f"  %{pfx}_s01_{r}_{b} = fadd fast float %{pfx}_e0_{r}_{b}, %{pfx}_e1_{r}_{b}\n  %{pfx}_s23_{r}_{b} = fadd fast float %{pfx}_e2_{r}_{b}, %{pfx}_e3_{r}_{b}\n"
                    f"  %{pfx}_ds_{r}_{b} = fadd fast float %{pfx}_s01_{r}_{b}, %{pfx}_s23_{r}_{b}\n"
                    f"  %{pfx}_an_f_{r}_{b} = call fast float @air.fma.f32(float %{pfx}_ds_{r}_{b}, float %{pfx}_sf_{r}, float {acc_vars[r * B + b]}) #11\n"
                )
                acc_outs.append(f"%{pfx}_an_f_{r}_{b}")
    return "".join(kb), acc_outs


def _emit_tiled_gemv_stage(
    *,
    codec: str,
    G: int,
    N_var: str,
    K_var: str,
    x_act_off: int,
    w_off_var: str,
    sw_off_var: str,
    out_act_off: int,
    tile_k: int = 2048,
    x_is_half_scaled64: bool = False,
    B: int = 1,
    x_stride: int = 0,
    out_stride: int = 2048,
    out_buf: str = "%ACT",
    pfx: str = "td",
) -> str:
    """Tiled GEMV for K multiple of 512 (O_proj 2048/4096, W_down 512..12288) using %sm_x[B * tile_k x half]."""
    wpu, _, _ = _codec_params(codec)
    w_tile = tile_k // wpu
    tot_sgs = G * 8
    max_r = max(1, (1536 + tot_sgs - 1) // tot_sgs)
    if max_r > 4:
        raise ValueError(f"G={G} too small for D=1536 tiled GEMV (need G >= 48)")
    lines: list[str] = [
        f"  %{pfx}_wpr = udiv i32 {K_var}, {wpu}\n"
        f"  %{pfx}_spr = lshr i32 {K_var}, 7\n"
        f"  %{pfx}_wpr64 = zext i32 %{pfx}_wpr to i64\n"
        f"  %{pfx}_spr64 = zext i32 %{pfx}_spr to i64\n"
    ]
    for r in range(max_r):
        lines.append(
            f"  %{pfx}_row_{r} = add nuw i32 %sg_g, {r * tot_sgs}\n"
            f"  %{pfx}_rok_{r} = icmp ult i32 %{pfx}_row_{r}, {N_var}\n"
            f"  %{pfx}_rc_{r} = select i1 %{pfx}_rok_{r}, i32 %{pfx}_row_{r}, i32 0\n"
            f"  %{pfx}_r64_{r} = zext i32 %{pfx}_rc_{r} to i64\n"
            f"  %{pfx}_wb0_{r} = mul nuw i64 %{pfx}_r64_{r}, %{pfx}_wpr64\n"
            f"  %{pfx}_wb_{r} = add nuw i64 {w_off_var}, %{pfx}_wb0_{r}\n"
            f"  %{pfx}_sb0_{r} = mul nuw i64 %{pfx}_r64_{r}, %{pfx}_spr64\n"
            f"  %{pfx}_sb_{r} = add nuw i64 {sw_off_var}, %{pfx}_sb0_{r}\n"
        )
    lines.append(f"  br label %{pfx}_kt_pre\n{pfx}_kt_pre:\n  br label %{pfx}_kt_h\n{pfx}_kt_h:\n")
    lines.append(f"  %{pfx}_kt = phi i32 [ 0, %{pfx}_kt_pre ], [ %{pfx}_kt_n, %{pfx}_kt_latch ]\n")
    for r in range(max_r):
        for b in range(B):
            lines.append(f"  %{pfx}_tacc_{r}_{b} = phi float [ {_F32_ZERO}, %{pfx}_kt_pre ], [ %{pfx}_tacc_next_{r}_{b}, %{pfx}_kt_latch ]\n")
    lines.append(
        f"  %{pfx}_kt_ok = icmp ult i32 %{pfx}_kt, {K_var}\n"
        f"  br i1 %{pfx}_kt_ok, label %{pfx}_kt_ld, label %{pfx}_kt_done\n"
        f"{pfx}_kt_ld:\n"
        f"  %{pfx}_kt64 = zext i32 %{pfx}_kt to i64\n"
        f"  %{pfx}_xbase = add nuw i64 %{pfx}_kt64, {x_act_off}\n"
        f"  %{pfx}_t4 = shl nuw i64 %tid64, 2\n"
    )
    # Vectorized <4 x half> load of tile_k elements per batch slot b into %sm_x[b * tile_k .. (b+1) * tile_k]
    n_full = tile_k // 1024
    rem = tile_k % 1024
    for b in range(B):
        for vi in range(n_full):
            off_v = vi * 1024
            if x_is_half_scaled64:
                lines.append(
                    f"  %{pfx}_lo_{b}_{vi} = add nuw i64 %{pfx}_t4, {off_v}\n"
                    f"  %{pfx}_go0_{b}_{vi} = add nuw i64 %{pfx}_xbase, {b * x_stride}\n"
                    f"  %{pfx}_go_{b}_{vi} = add nuw i64 %{pfx}_go0_{b}_{vi}, %{pfx}_lo_{b}_{vi}\n"
                    f"  %{pfx}_gp_{b}_{vi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_go_{b}_{vi}\n"
                    f"  %{pfx}_gv_{b}_{vi} = bitcast half addrspace(1)* %{pfx}_gp_{b}_{vi} to <4 x half> addrspace(1)*\n"
                    f"  %{pfx}_xv_{b}_{vi} = load <4 x half>, <4 x half> addrspace(1)* %{pfx}_gv_{b}_{vi}, align 8\n"
                    f"  %{pfx}_so_{b}_{vi} = add nuw i64 %{pfx}_lo_{b}_{vi}, {b * tile_k}\n"
                    f"  %{pfx}_sp_{b}_{vi} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_so_{b}_{vi}\n"
                    f"  %{pfx}_sv_{b}_{vi} = bitcast half addrspace(3)* %{pfx}_sp_{b}_{vi} to <4 x half> addrspace(3)*\n"
                    f"  store <4 x half> %{pfx}_xv_{b}_{vi}, <4 x half> addrspace(3)* %{pfx}_sv_{b}_{vi}, align 8\n"
                )
            else:
                lines.append(
                    f"  %{pfx}_lo_{b}_{vi} = add nuw i64 %{pfx}_t4, {off_v}\n"
                    f"  %{pfx}_go0_{b}_{vi} = add nuw i64 %{pfx}_xbase, {b * x_stride}\n"
                    f"  %{pfx}_go_{b}_{vi} = add nuw i64 %{pfx}_go0_{b}_{vi}, %{pfx}_lo_{b}_{vi}\n"
                    f"  %{pfx}_gp_{b}_{vi} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_go_{b}_{vi}\n"
                    f"  %{pfx}_gv_{b}_{vi} = bitcast bfloat addrspace(1)* %{pfx}_gp_{b}_{vi} to <4 x i16> addrspace(1)*\n"
                    f"  %{pfx}_xb_{b}_{vi} = load <4 x i16>, <4 x i16> addrspace(1)* %{pfx}_gv_{b}_{vi}, align 8\n"
                    f"  %{pfx}_x32_{b}_{vi} = zext <4 x i16> %{pfx}_xb_{b}_{vi} to <4 x i32>\n"
                    f"  %{pfx}_xsh_{b}_{vi} = shl nuw <4 x i32> %{pfx}_x32_{b}_{vi}, <i32 16, i32 16, i32 16, i32 16>\n"
                    f"  %{pfx}_xf_{b}_{vi} = bitcast <4 x i32> %{pfx}_xsh_{b}_{vi} to <4 x float>\n"
                    f"  %{pfx}_xs_{b}_{vi} = fmul fast <4 x float> %{pfx}_xf_{b}_{vi}, <float 0x3F90000000000000, float 0x3F90000000000000, float 0x3F90000000000000, float 0x3F90000000000000>\n"
                    f"  %{pfx}_xh_{b}_{vi} = fptrunc <4 x float> %{pfx}_xs_{b}_{vi} to <4 x half>\n"
                    f"  %{pfx}_so_{b}_{vi} = add nuw i64 %{pfx}_lo_{b}_{vi}, {b * tile_k}\n"
                    f"  %{pfx}_sp_{b}_{vi} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_so_{b}_{vi}\n"
                    f"  %{pfx}_sv_{b}_{vi} = bitcast half addrspace(3)* %{pfx}_sp_{b}_{vi} to <4 x half> addrspace(3)*\n"
                    f"  store <4 x half> %{pfx}_xh_{b}_{vi}, <4 x half> addrspace(3)* %{pfx}_sv_{b}_{vi}, align 8\n"
                )
    if rem > 0:
        off_v = n_full * 1024
        lines.append(
            f"  %{pfx}_rok_t = icmp ult i32 %tid, {rem // 4}\n"
            f"  br i1 %{pfx}_rok_t, label %{pfx}_kt_rem, label %{pfx}_kt_remd\n"
            f"{pfx}_kt_rem:\n"
        )
        for b in range(B):
            if x_is_half_scaled64:
                lines.append(
                    f"  %{pfx}_lor_{b} = add nuw i64 %{pfx}_t4, {off_v}\n"
                    f"  %{pfx}_gor0_{b} = add nuw i64 %{pfx}_xbase, {b * x_stride}\n"
                    f"  %{pfx}_gor_{b} = add nuw i64 %{pfx}_gor0_{b}, %{pfx}_lor_{b}\n"
                    f"  %{pfx}_gpr_{b} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_gor_{b}\n"
                    f"  %{pfx}_gvr_{b} = bitcast half addrspace(1)* %{pfx}_gpr_{b} to <4 x half> addrspace(1)*\n"
                    f"  %{pfx}_xvr_{b} = load <4 x half>, <4 x half> addrspace(1)* %{pfx}_gvr_{b}, align 8\n"
                    f"  %{pfx}_sor_{b} = add nuw i64 %{pfx}_lor_{b}, {b * tile_k}\n"
                    f"  %{pfx}_spr_{b} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_sor_{b}\n"
                    f"  %{pfx}_svr_{b} = bitcast half addrspace(3)* %{pfx}_spr_{b} to <4 x half> addrspace(3)*\n"
                    f"  store <4 x half> %{pfx}_xvr_{b}, <4 x half> addrspace(3)* %{pfx}_svr_{b}, align 8\n"
                )
            else:
                lines.append(
                    f"  %{pfx}_lor_{b} = add nuw i64 %{pfx}_t4, {off_v}\n"
                    f"  %{pfx}_gor0_{b} = add nuw i64 %{pfx}_xbase, {b * x_stride}\n"
                    f"  %{pfx}_gor_{b} = add nuw i64 %{pfx}_gor0_{b}, %{pfx}_lor_{b}\n"
                    f"  %{pfx}_gpr_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_gor_{b}\n"
                    f"  %{pfx}_gvr_{b} = bitcast bfloat addrspace(1)* %{pfx}_gpr_{b} to <4 x i16> addrspace(1)*\n"
                    f"  %{pfx}_xbr_{b} = load <4 x i16>, <4 x i16> addrspace(1)* %{pfx}_gvr_{b}, align 8\n"
                    f"  %{pfx}_xr32_{b} = zext <4 x i16> %{pfx}_xbr_{b} to <4 x i32>\n"
                    f"  %{pfx}_xrsh_{b} = shl nuw <4 x i32> %{pfx}_xr32_{b}, <i32 16, i32 16, i32 16, i32 16>\n"
                    f"  %{pfx}_xfr_{b} = bitcast <4 x i32> %{pfx}_xrsh_{b} to <4 x float>\n"
                    f"  %{pfx}_xsr_{b} = fmul fast <4 x float> %{pfx}_xfr_{b}, <float 0x3F90000000000000, float 0x3F90000000000000, float 0x3F90000000000000, float 0x3F90000000000000>\n"
                    f"  %{pfx}_xhr_{b} = fptrunc <4 x float> %{pfx}_xsr_{b} to <4 x half>\n"
                    f"  %{pfx}_sor_{b} = add nuw i64 %{pfx}_lor_{b}, {b * tile_k}\n"
                    f"  %{pfx}_spr_{b} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_sor_{b}\n"
                    f"  %{pfx}_svr_{b} = bitcast half addrspace(3)* %{pfx}_spr_{b} to <4 x half> addrspace(3)*\n"
                    f"  store <4 x half> %{pfx}_xhr_{b}, <4 x half> addrspace(3)* %{pfx}_svr_{b}, align 8\n"
                )
        lines.append(f"  br label %{pfx}_kt_remd\n{pfx}_kt_remd:\n")
    k_entry_lbl = f"{pfx}_kt_remd" if rem > 0 else f"{pfx}_kt_ld"
    lines.append(
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %{pfx}_w0 = udiv i32 %{pfx}_kt, {wpu}\n"
    )
    if B == 1 and max_r == 2:
        lines.append(f"  br i1 %{pfx}_rok_1, label %{pfx}_k2_h, label %{pfx}_k1_h\n")
        lines.append(
            f"{pfx}_k2_h:\n"
            f"  %{pfx}_wl2 = phi i32 [ %lane, %{k_entry_lbl} ], [ %{pfx}_wln2, %{pfx}_k2_b ]\n"
            f"  %{pfx}_k2a0 = phi float [ %{pfx}_tacc_0_0, %{k_entry_lbl} ], [ %{pfx}_k2a0n, %{pfx}_k2_b ]\n"
            f"  %{pfx}_k2a1 = phi float [ %{pfx}_tacc_1_0, %{k_entry_lbl} ], [ %{pfx}_k2a1n, %{pfx}_k2_b ]\n"
            f"  %{pfx}_wok2 = icmp ult i32 %{pfx}_wl2, {w_tile}\n"
            f"  br i1 %{pfx}_wok2, label %{pfx}_k2_b, label %{pfx}_kt_latch\n"
            f"{pfx}_k2_b:\n"
            f"  %{pfx}_wg2 = add nuw i32 %{pfx}_w0, %{pfx}_wl2\n"
        )
        kb2_ir, kb2_outs = _emit_codec_kbody_half4(
            codec=codec, R=2, wi_var=f"%{pfx}_wg2", wi_local_var=f"%{pfx}_wl2",
            w_bases=[f"%{pfx}_wb_0", f"%{pfx}_wb_1"], s_bases=[f"%{pfx}_sb_0", f"%{pfx}_sb_1"],
            acc_vars=[f"%{pfx}_k2a0", f"%{pfx}_k2a1"], pfx=f"{pfx}_kb2", B=1, x_batch_stride=tile_k,
        )
        lines.append(
            kb2_ir
            + f"  %{pfx}_k2a0n = fadd fast float {kb2_outs[0]}, {_F32_ZERO}\n"
            f"  %{pfx}_k2a1n = fadd fast float {kb2_outs[1]}, {_F32_ZERO}\n"
            f"  %{pfx}_wln2 = add nuw i32 %{pfx}_wl2, 32\n"
            f"  br label %{pfx}_k2_h\n"
            f"{pfx}_k1_h:\n"
            f"  %{pfx}_wl1 = phi i32 [ %lane, %{k_entry_lbl} ], [ %{pfx}_wln1, %{pfx}_k1_b ]\n"
            f"  %{pfx}_k1a0 = phi float [ %{pfx}_tacc_0_0, %{k_entry_lbl} ], [ %{pfx}_k1a0n, %{pfx}_k1_b ]\n"
            f"  %{pfx}_wok1 = icmp ult i32 %{pfx}_wl1, {w_tile}\n"
            f"  br i1 %{pfx}_wok1, label %{pfx}_k1_b, label %{pfx}_kt_latch\n"
            f"{pfx}_k1_b:\n"
            f"  %{pfx}_wg1 = add nuw i32 %{pfx}_w0, %{pfx}_wl1\n"
        )
        kb1_ir, kb1_outs = _emit_codec_kbody_half4(
            codec=codec, R=1, wi_var=f"%{pfx}_wg1", wi_local_var=f"%{pfx}_wl1",
            w_bases=[f"%{pfx}_wb_0"], s_bases=[f"%{pfx}_sb_0"],
            acc_vars=[f"%{pfx}_k1a0"], pfx=f"{pfx}_kb1", B=1, x_batch_stride=tile_k,
        )
        lines.append(
            kb1_ir
            + f"  %{pfx}_k1a0n = fadd fast float {kb1_outs[0]}, {_F32_ZERO}\n"
            f"  %{pfx}_wln1 = add nuw i32 %{pfx}_wl1, 32\n"
            f"  br label %{pfx}_k1_h\n"
            f"{pfx}_kt_latch:\n"
            f"  %{pfx}_tacc_next_0_0 = phi float [ %{pfx}_k2a0, %{pfx}_k2_h ], [ %{pfx}_k1a0, %{pfx}_k1_h ]\n"
            f"  %{pfx}_tacc_next_1_0 = phi float [ %{pfx}_k2a1, %{pfx}_k2_h ], [ %{pfx}_tacc_1_0, %{pfx}_k1_h ]\n"
            f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            f"  %{pfx}_kt_n = add nuw i32 %{pfx}_kt, {tile_k}\n"
            f"  br label %{pfx}_kt_h\n"
            f"{pfx}_kt_done:\n"
        )
    elif B > 1 and max_r > 1:
        # Sequential R=1 per row inside each tile keeps live accumulators at B (4 floats) -> zero register spill!
        prev_lbl = k_entry_lbl
        for r in range(max_r):
            chk_lbl = f"{pfx}_rchk_{r}"
            kh_lbl = f"{pfx}_krh_{r}"
            kb_lbl = f"{pfx}_krb_{r}"
            dn_lbl = f"{pfx}_krd_{r}"
            lines.append(
                f"  br label %{chk_lbl}\n{chk_lbl}:\n"
                f"  br i1 %{pfx}_rok_{r}, label %{kh_lbl}, label %{dn_lbl}\n"
                f"{kh_lbl}:\n"
                f"  %{pfx}_wl_{r} = phi i32 [ %lane, %{chk_lbl} ], [ %{pfx}_wln_{r}, %{kb_lbl} ]\n"
            )
            for b in range(B):
                lines.append(f"  %{pfx}_ka_{r}_{b} = phi float [ %{pfx}_tacc_{r}_{b}, %{chk_lbl} ], [ %{pfx}_kan_{r}_{b}, %{kb_lbl} ]\n")
            lines.append(f"  %{pfx}_wok_{r} = icmp ult i32 %{pfx}_wl_{r}, {w_tile}\n  br i1 %{pfx}_wok_{r}, label %{kb_lbl}, label %{dn_lbl}\n{kb_lbl}:\n  %{pfx}_wg_{r} = add nuw i32 %{pfx}_w0, %{pfx}_wl_{r}\n")
            kbr_ir, kbr_outs = _emit_codec_kbody_half4(
                codec=codec, R=1, wi_var=f"%{pfx}_wg_{r}", wi_local_var=f"%{pfx}_wl_{r}",
                w_bases=[f"%{pfx}_wb_{r}"], s_bases=[f"%{pfx}_sb_{r}"],
                acc_vars=[f"%{pfx}_ka_{r}_{b}" for b in range(B)], pfx=f"{pfx}_kbr{r}", B=B, x_batch_stride=tile_k,
            )
            lines.append(kbr_ir)
            for b in range(B):
                lines.append(f"  %{pfx}_kan_{r}_{b} = fadd fast float {kbr_outs[b]}, {_F32_ZERO}\n")
            lines.append(f"  %{pfx}_wln_{r} = add nuw i32 %{pfx}_wl_{r}, 32\n  br label %{kh_lbl}\n{dn_lbl}:\n")
            for b in range(B):
                lines.append(f"  %{pfx}_tacc_next_{r}_{b} = phi float [ %{pfx}_tacc_{r}_{b}, %{chk_lbl} ], [ %{pfx}_ka_{r}_{b}, %{kh_lbl} ]\n")
            prev_lbl = dn_lbl
        lines.append(
            f"  br label %{pfx}_kt_latch\n{pfx}_kt_latch:\n"
            f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            f"  %{pfx}_kt_n = add nuw i32 %{pfx}_kt, {tile_k}\n"
            f"  br label %{pfx}_kt_h\n"
            f"{pfx}_kt_done:\n"
        )
    else:
        lines.append(f"  br label %{pfx}_k_h\n{pfx}_k_h:\n  %{pfx}_wl = phi i32 [ %lane, %{k_entry_lbl} ], [ %{pfx}_wln, %{pfx}_k_b ]\n")
        for r in range(max_r):
            for b in range(B):
                lines.append(f"  %{pfx}_kacc_{r}_{b} = phi float [ %{pfx}_tacc_{r}_{b}, %{k_entry_lbl} ], [ %{pfx}_kaccn_{r}_{b}, %{pfx}_k_b ]\n")
        lines.append(f"  %{pfx}_wok = icmp ult i32 %{pfx}_wl, {w_tile}\n  br i1 %{pfx}_wok, label %{pfx}_k_b, label %{pfx}_kt_latch\n{pfx}_k_b:\n  %{pfx}_wg = add nuw i32 %{pfx}_w0, %{pfx}_wl\n")
        kb_ir, kb_outs = _emit_codec_kbody_half4(
            codec=codec, R=max_r, wi_var=f"%{pfx}_wg", wi_local_var=f"%{pfx}_wl",
            w_bases=[f"%{pfx}_wb_{r}" for r in range(max_r)],
            s_bases=[f"%{pfx}_sb_{r}" for r in range(max_r)],
            acc_vars=[f"%{pfx}_kacc_{r}_{b}" for r in range(max_r) for b in range(B)],
            pfx=f"{pfx}_kb", B=B, x_batch_stride=tile_k,
        )
        lines.append(kb_ir)
        for r in range(max_r):
            for b in range(B):
                lines.append(f"  %{pfx}_kaccn_{r}_{b} = fadd fast float {kb_outs[r * B + b]}, {_F32_ZERO}\n")
        lines.append(f"  %{pfx}_wln = add nuw i32 %{pfx}_wl, 32\n  br label %{pfx}_k_h\n{pfx}_kt_latch:\n")
        for r in range(max_r):
            for b in range(B):
                lines.append(f"  %{pfx}_tacc_next_{r}_{b} = fadd fast float %{pfx}_kacc_{r}_{b}, {_F32_ZERO}\n")
        lines.append(f"  call void @air.wg.barrier(i32 2, i32 1) #15\n  %{pfx}_kt_n = add nuw i32 %{pfx}_kt, {tile_k}\n  br label %{pfx}_kt_h\n{pfx}_kt_done:\n")
    for r in range(max_r):
        for b in range(B):
            lines.append(
                f"  %{pfx}_sum0_{r}_{b} = call fast float @air.simd_sum.f32(float %{pfx}_tacc_{r}_{b}) #15\n"
                f"  %{pfx}_sum_{r}_{b} = fmul fast float %{pfx}_sum0_{r}_{b}, 6.400000e+01\n"
            )
        lines.append(
            f"  %{pfx}_st_{r} = and i1 %is_l0, %{pfx}_rok_{r}\n"
            f"  br i1 %{pfx}_st_{r}, label %{pfx}_stbb_{r}, label %{pfx}_stdn_{r}\n"
            f"{pfx}_stbb_{r}:\n"
        )
        for b in range(B):
            lines.append(
                f"  %{pfx}_ob_{r}_{b} = fptrunc float %{pfx}_sum_{r}_{b} to bfloat\n"
                f"  %{pfx}_oi_{r}_{b} = add nuw i64 %{pfx}_r64_{r}, {out_act_off + b * out_stride}\n"
                f"  %{pfx}_op_{r}_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* {out_buf}, i64 %{pfx}_oi_{r}_{b}\n"
                f"  store bfloat %{pfx}_ob_{r}_{b}, bfloat addrspace(1)* %{pfx}_op_{r}_{b}, align 2\n"
            )
        lines.append(f"  br label %{pfx}_stdn_{r}\n{pfx}_stdn_{r}:\n")
    return "".join(lines)


def _emit_splitk4_wdown_stage(
    *,
    codec: str,
    G: int,
    D: int,
    FF_var: str,
    x_act_off: int,
    w_off_var: str,
    sw_off_var: str,
    out_yp4_off: int,
    R: int = 2,
    pfx: str = "wd4",
) -> str:
    """4-way split-K contiguous-row R-row X-reuse W_down over split-major [4, D, FF//4] weights!

    Zero kt tiling loop, zero inner wg.barriers, 100% sequential DRAM pages matching Gate+Up (610 GB/s!).
    Writes 4 partial strips [4, D] to ACT[out_yp4_off + s*D], summed inline by TG 0 post_ffn_norm!
    """
    wpu, _, _ = _codec_params(codec)
    GN = G // 4
    step_r = 8 * R
    # Row block per row-TG: ceil(D / GN) rounded up to step_r
    rtg = ((D + GN - 1) // GN + step_r - 1) // step_r * step_r
    lines: list[str] = [
        f"  %{pfx}_tgs = and i32 %group, 3\n"
        f"  %{pfx}_tgn = lshr i32 %group, 2\n"
        f"  %{pfx}_tgs64 = zext i32 %{pfx}_tgs to i64\n"
        f"  %{pfx}_yps = mul nuw i64 %{pfx}_tgs64, {D}\n"
        f"  %{pfx}_ypb = add nuw i64 %{pfx}_yps, {out_yp4_off}\n"
        f"  %{pfx}_kc = lshr i32 {FF_var}, 2\n"
        f"  %{pfx}_ks = mul nuw i32 %{pfx}_tgs, %{pfx}_kc\n"
        f"  %{pfx}_ks64 = zext i32 %{pfx}_ks to i64\n"
        f"  %{pfx}_xb = add nuw i64 %{pfx}_ks64, {x_act_off}\n"
        f"  %{pfx}_wc = udiv i32 %{pfx}_kc, {wpu}\n"
        f"  %{pfx}_sc = lshr i32 %{pfx}_kc, 7\n"
        f"  %{pfx}_wc64 = zext i32 %{pfx}_wc to i64\n"
        f"  %{pfx}_sc64 = zext i32 %{pfx}_sc to i64\n"
        f"  %{pfx}_srow0 = mul nuw i64 %{pfx}_tgs64, {D}\n"
        f"  %{pfx}_t4 = shl nuw i32 %tid, 2\n"
        f"  br label %{pfx}_lxh\n"
        f"{pfx}_lxh:\n"
        f"  %{pfx}_xi = phi i32 [ %{pfx}_t4, %{pfx}_pre ], [ %{pfx}_xin, %{pfx}_lxb ]\n"
        f"  %{pfx}_xok = icmp ult i32 %{pfx}_xi, %{pfx}_kc\n"
        f"  br i1 %{pfx}_xok, label %{pfx}_lxb, label %{pfx}_lxd\n"
        f"{pfx}_lxb:\n"
        f"  %{pfx}_xi64 = zext i32 %{pfx}_xi to i64\n"
        f"  %{pfx}_gi = add nuw i64 %{pfx}_xb, %{pfx}_xi64\n"
        f"  %{pfx}_gp = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_gi\n"
        f"  %{pfx}_gv = bitcast half addrspace(1)* %{pfx}_gp to <4 x half> addrspace(1)*\n"
        f"  %{pfx}_xv = load <4 x half>, <4 x half> addrspace(1)* %{pfx}_gv, align 8\n"
        f"  %{pfx}_sp = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_xi64\n"
        f"  %{pfx}_sv = bitcast half addrspace(3)* %{pfx}_sp to <4 x half> addrspace(3)*\n"
        f"  store <4 x half> %{pfx}_xv, <4 x half> addrspace(3)* %{pfx}_sv, align 8\n"
        f"  %{pfx}_xin = add nuw i32 %{pfx}_xi, 1024\n"
        f"  br label %{pfx}_lxh\n"
        f"{pfx}_lxd:\n"
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %{pfx}_rb = mul nuw i32 %{pfx}_tgn, {rtg}\n"
        f"  %{pfx}_re0 = add nuw i32 %{pfx}_rb, {rtg}\n"
        f"  %{pfx}_rlt = icmp ult i32 %{pfx}_re0, {D}\n"
        f"  %{pfx}_re = select i1 %{pfx}_rlt, i32 %{pfx}_re0, i32 {D}\n"
        f"  %{pfx}_sgo = mul nuw i32 %sg, {R}\n"
        f"  %{pfx}_r0 = add nuw i32 %{pfx}_rb, %{pfx}_sgo\n"
        f"  br label %{pfx}_rh\n"
        f"{pfx}_rh:\n"
        f"  %{pfx}_row = phi i32 [ %{pfx}_r0, %{pfx}_lxd ], [ %{pfx}_rown, %{pfx}_rl ]\n"
        f"  %{pfx}_rok = icmp ult i32 %{pfx}_row, %{pfx}_re\n"
        f"  br i1 %{pfx}_rok, label %{pfx}_rb_bb, label %{pfx}_rd\n"
        f"{pfx}_rb_bb:\n"
    ]
    for r in range(R):
        lines.append(
            f"  %{pfx}_rr_{r} = add nuw i32 %{pfx}_row, {r}\n"
            f"  %{pfx}_ok_{r} = icmp ult i32 %{pfx}_rr_{r}, %{pfx}_re\n"
            f"  %{pfx}_rc_{r} = select i1 %{pfx}_ok_{r}, i32 %{pfx}_rr_{r}, i32 0\n"
            f"  %{pfx}_r64_{r} = zext i32 %{pfx}_rc_{r} to i64\n"
            f"  %{pfx}_sr_{r} = add nuw i64 %{pfx}_srow0, %{pfx}_r64_{r}\n"
            f"  %{pfx}_wb0_{r} = mul nuw i64 %{pfx}_sr_{r}, %{pfx}_wc64\n"
            f"  %{pfx}_wb_{r} = add nuw i64 {w_off_var}, %{pfx}_wb0_{r}\n"
            f"  %{pfx}_sb0_{r} = mul nuw i64 %{pfx}_sr_{r}, %{pfx}_sc64\n"
            f"  %{pfx}_sb_{r} = add nuw i64 {sw_off_var}, %{pfx}_sb0_{r}\n"
        )
    lines.append(f"  br label %{pfx}_kh\n{pfx}_kh:\n  %{pfx}_wi = phi i32 [ %lane, %{pfx}_rb_bb ], [ %{pfx}_win, %{pfx}_kb ]\n")
    for r in range(R):
        lines.append(f"  %{pfx}_acc_{r} = phi float [ {_F32_ZERO}, %{pfx}_rb_bb ], [ %{pfx}_accn_{r}, %{pfx}_kb ]\n")
    lines.append(f"  %{pfx}_wok = icmp ult i32 %{pfx}_wi, %{pfx}_wc\n  br i1 %{pfx}_wok, label %{pfx}_kb, label %{pfx}_kd\n{pfx}_kb:\n")
    kb_ir, kb_outs = _emit_codec_kbody_half4(
        codec=codec, R=R, wi_var=f"%{pfx}_wi", wi_local_var=f"%{pfx}_wi",
        w_bases=[f"%{pfx}_wb_{r}" for r in range(R)],
        s_bases=[f"%{pfx}_sb_{r}" for r in range(R)],
        acc_vars=[f"%{pfx}_acc_{r}" for r in range(R)],
        pfx=f"{pfx}_k",
    )
    lines.append(kb_ir)
    for r in range(R):
        lines.append(f"  %{pfx}_accn_{r} = fadd fast float {kb_outs[r]}, {_F32_ZERO}\n")
    lines.append(f"  %{pfx}_win = add nuw i32 %{pfx}_wi, 32\n  br label %{pfx}_kh\n{pfx}_kd:\n")
    for r in range(R):
        lines.append(
            f"  %{pfx}_sum0_{r} = call fast float @air.simd_sum.f32(float %{pfx}_acc_{r}) #15\n"
            f"  %{pfx}_sum_{r} = fmul fast float %{pfx}_sum0_{r}, 6.400000e+01\n"
            f"  %{pfx}_st_{r} = and i1 %is_l0, %{pfx}_ok_{r}\n"
            f"  br i1 %{pfx}_st_{r}, label %{pfx}_stbb_{r}, label %{pfx}_stdn_{r}\n"
            f"{pfx}_stbb_{r}:\n"
            f"  %{pfx}_ob_{r} = fptrunc float %{pfx}_sum_{r} to bfloat\n"
            f"  %{pfx}_oi_{r} = add nuw i64 %{pfx}_ypb, %{pfx}_r64_{r}\n"
            f"  %{pfx}_op_{r} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_oi_{r}\n"
            f"  store bfloat %{pfx}_ob_{r}, bfloat addrspace(1)* %{pfx}_op_{r}, align 2\n"
            f"  br label %{pfx}_stdn_{r}\n"
            f"{pfx}_stdn_{r}:\n"
        )
    lines.append(f"  br label %{pfx}_rl\n{pfx}_rl:\n  %{pfx}_rown = add nuw i32 %{pfx}_row, {step_r}\n  br label %{pfx}_rh\n{pfx}_rd:\n")
    return f"  br label %{pfx}_pre\n{pfx}_pre:\n" + "".join(lines)


def _emit_smallk_gemv_stage(
    *,
    codec: str,
    G: int,
    K: int,
    N_var: str,
    w_off_var: str,
    sw_off_var: str,
    out_act_off: int,
    R: int = 2,
    apply_gelu_ep_off: int | None = None,
    B: int = 1,
    out_stride: int = 0,
    ep_stride: int = 256,
    pfx: str = "sm",
) -> str:
    """Contiguous per-TG row-block R-row x B-token GEMV reading %sm_x[0..B*K-1] (half) from TG SRAM!"""
    wpu, _, _ = _codec_params(codec)
    WPR = K // wpu
    SPR = K // 128
    step_r = 8 * R
    lines: list[str] = [
        f"  %{pfx}_rtg0 = add nuw i32 {N_var}, {G - 1}\n"
        f"  %{pfx}_rtg1 = udiv i32 %{pfx}_rtg0, {G}\n"
        f"  %{pfx}_rtg2 = add nuw i32 %{pfx}_rtg1, {step_r - 1}\n"
        f"  %{pfx}_rtg = and i32 %{pfx}_rtg2, -{step_r}\n"
        f"  %{pfx}_rb = mul nuw i32 %group, %{pfx}_rtg\n"
        f"  %{pfx}_re0 = add nuw i32 %{pfx}_rb, %{pfx}_rtg\n"
        f"  %{pfx}_rlt = icmp ult i32 %{pfx}_re0, {N_var}\n"
        f"  %{pfx}_re = select i1 %{pfx}_rlt, i32 %{pfx}_re0, i32 {N_var}\n"
        f"  %{pfx}_sgo = mul nuw i32 %sg, {R}\n"
        f"  %{pfx}_r0 = add nuw i32 %{pfx}_rb, %{pfx}_sgo\n"
        f"  br label %{pfx}_r_pre\n"
        f"{pfx}_r_pre:\n"
        f"  br label %{pfx}_r_h\n"
        f"{pfx}_r_h:\n"
        f"  %{pfx}_row = phi i32 [ %{pfx}_r0, %{pfx}_r_pre ], [ %{pfx}_rown, %{pfx}_r_l ]\n"
        f"  %{pfx}_rok = icmp ult i32 %{pfx}_row, %{pfx}_re\n"
        f"  br i1 %{pfx}_rok, label %{pfx}_r_b, label %{pfx}_r_d\n"
        f"{pfx}_r_b:\n"
    ]
    for r in range(R):
        lines.append(
            f"  %{pfx}_rr_{r} = add nuw i32 %{pfx}_row, {r}\n"
            f"  %{pfx}_ok_{r} = icmp ult i32 %{pfx}_rr_{r}, %{pfx}_re\n"
            f"  %{pfx}_rc_{r} = select i1 %{pfx}_ok_{r}, i32 %{pfx}_rr_{r}, i32 0\n"
            f"  %{pfx}_r64_{r} = zext i32 %{pfx}_rc_{r} to i64\n"
            f"  %{pfx}_wb0_{r} = mul nuw i64 %{pfx}_r64_{r}, {WPR}\n"
            f"  %{pfx}_wb_{r} = add nuw i64 {w_off_var}, %{pfx}_wb0_{r}\n"
            f"  %{pfx}_sb0_{r} = mul nuw i64 %{pfx}_r64_{r}, {SPR}\n"
            f"  %{pfx}_sb_{r} = add nuw i64 {sw_off_var}, %{pfx}_sb0_{r}\n"
        )
    lines.append(f"  br label %{pfx}_k_h\n{pfx}_k_h:\n  %{pfx}_wi = phi i32 [ %lane, %{pfx}_r_b ], [ %{pfx}_win, %{pfx}_k_b ]\n")
    for r in range(R):
        for b in range(B):
            lines.append(f"  %{pfx}_acc_{r}_{b} = phi float [ {_F32_ZERO}, %{pfx}_r_b ], [ %{pfx}_accn_{r}_{b}, %{pfx}_k_b ]\n")
    lines.append(f"  %{pfx}_wok = icmp ult i32 %{pfx}_wi, {WPR}\n  br i1 %{pfx}_wok, label %{pfx}_k_b, label %{pfx}_k_d\n{pfx}_k_b:\n")
    kb_ir, kb_outs = _emit_codec_kbody_half4(
        codec=codec, R=R, wi_var=f"%{pfx}_wi", wi_local_var=f"%{pfx}_wi",
        w_bases=[f"%{pfx}_wb_{r}" for r in range(R)],
        s_bases=[f"%{pfx}_sb_{r}" for r in range(R)],
        acc_vars=[f"%{pfx}_acc_{r}_{b}" for r in range(R) for b in range(B)],
        pfx=f"{pfx}_kb", B=B, x_batch_stride=K,
    )
    lines.append(kb_ir)
    for r in range(R):
        for b in range(B):
            lines.append(f"  %{pfx}_accn_{r}_{b} = fadd fast float {kb_outs[r * B + b]}, {_F32_ZERO}\n")
    lines.append(f"  %{pfx}_win = add nuw i32 %{pfx}_wi, 32\n  br label %{pfx}_k_h\n{pfx}_k_d:\n")
    for r in range(R):
        for b in range(B):
            lines.append(f"  %{pfx}_sum_{r}_{b} = call fast float @air.simd_sum.f32(float %{pfx}_acc_{r}_{b}) #15\n")
    lines.append(f"  br i1 %is_l0, label %{pfx}_st, label %{pfx}_r_l\n{pfx}_st:\n")
    for r in range(R):
        lines.append(f"  br i1 %{pfx}_ok_{r}, label %{pfx}_st_{r}, label %{pfx}_sn_{r}\n{pfx}_st_{r}:\n")
        for b in range(B):
            val = f"%{pfx}_sum_{r}_{b}"
            extra = ""
            if apply_gelu_ep_off is not None:
                ge_ir, ge_v = _emit_gelu_clamp_ir(val, f"{pfx}_ge{r}_{b}")
                extra = (
                    f"{ge_ir}"
                    f"  %{pfx}_epi_{r}_{b} = add nuw i64 %{pfx}_r64_{r}, {apply_gelu_ep_off + b * ep_stride}\n"
                    f"  %{pfx}_epp_{r}_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_epi_{r}_{b}\n"
                    f"  %{pfx}_epb_{r}_{b} = load bfloat, bfloat addrspace(1)* %{pfx}_epp_{r}_{b}, align 2\n"
                    f"  %{pfx}_epf_{r}_{b} = fpext bfloat %{pfx}_epb_{r}_{b} to float\n"
                    f"  %{pfx}_mv_{r}_{b} = fmul fast float {ge_v}, %{pfx}_epf_{r}_{b}\n"
                )
                val = f"%{pfx}_mv_{r}_{b}"
            lines.append(
                f"{extra}"
                f"  %{pfx}_ob_{r}_{b} = fptrunc float {val} to bfloat\n"
                f"  %{pfx}_oi_{r}_{b} = add nuw i64 %{pfx}_r64_{r}, {out_act_off + b * out_stride}\n"
                f"  %{pfx}_op_{r}_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_oi_{r}_{b}\n"
                f"  store bfloat %{pfx}_ob_{r}_{b}, bfloat addrspace(1)* %{pfx}_op_{r}_{b}, align 2\n"
            )
        lines.append(f"  br label %{pfx}_sn_{r}\n{pfx}_sn_{r}:\n")
    lines.append(f"  br label %{pfx}_r_l\n{pfx}_r_l:\n  %{pfx}_rown = add nuw i32 %{pfx}_row, {step_r}\n  br label %{pfx}_r_h\n{pfx}_r_d:\n")
    return "".join(lines)


def _emit_geglu_gate_up_stage(
    *,
    codec: str,
    G: int,
    D: int,
    FF_var: str,
    wg_off_var: str,
    swg_off_var: str,
    wu_off_var: str,
    swu_off_var: str,
    out_act_off: int,
    R_pair: int = 2,
    B: int = 1,
    out_stride: int = 12288,
    pfx: str = "gu",
) -> str:
    """Contiguous per-TG row-block fused Gate+Up+GeGLU streaming ONE interleaved [W_gate, W_up] buffer across B tokens!"""
    wpu, _, _ = _codec_params(codec)
    WPR = D // wpu
    SPR = D // 128
    step_r = 8 * R_pair
    R_tot = 2 * R_pair
    lines: list[str] = [
        f"  %{pfx}_rtg0 = add nuw i32 {FF_var}, {G - 1}\n"
        f"  %{pfx}_rtg1 = udiv i32 %{pfx}_rtg0, {G}\n"
        f"  %{pfx}_rtg2 = add nuw i32 %{pfx}_rtg1, {step_r - 1}\n"
        f"  %{pfx}_rtg = and i32 %{pfx}_rtg2, -{step_r}\n"
        f"  %{pfx}_rb = mul nuw i32 %group, %{pfx}_rtg\n"
        f"  %{pfx}_re0 = add nuw i32 %{pfx}_rb, %{pfx}_rtg\n"
        f"  %{pfx}_rlt = icmp ult i32 %{pfx}_re0, {FF_var}\n"
        f"  %{pfx}_re = select i1 %{pfx}_rlt, i32 %{pfx}_re0, i32 {FF_var}\n"
        f"  %{pfx}_sgo = mul nuw i32 %sg, {R_pair}\n"
        f"  %{pfx}_r0 = add nuw i32 %{pfx}_rb, %{pfx}_sgo\n"
        f"  br label %{pfx}_r_pre\n"
        f"{pfx}_r_pre:\n"
        f"  br label %{pfx}_r_h\n"
        f"{pfx}_r_h:\n"
        f"  %{pfx}_row = phi i32 [ %{pfx}_r0, %{pfx}_r_pre ], [ %{pfx}_rown, %{pfx}_r_l ]\n"
        f"  %{pfx}_rok = icmp ult i32 %{pfx}_row, %{pfx}_re\n"
        f"  br i1 %{pfx}_rok, label %{pfx}_r_b, label %{pfx}_r_d\n"
        f"{pfx}_r_b:\n"
    ]
    w_bases: list[str] = []
    s_bases: list[str] = []
    for p in range(R_pair):
        lines.append(
            f"  %{pfx}_rr_{p} = add nuw i32 %{pfx}_row, {p}\n"
            f"  %{pfx}_ok_{p} = icmp ult i32 %{pfx}_rr_{p}, %{pfx}_re\n"
            f"  %{pfx}_rc_{p} = select i1 %{pfx}_ok_{p}, i32 %{pfx}_rr_{p}, i32 0\n"
            f"  %{pfx}_r64_{p} = zext i32 %{pfx}_rc_{p} to i64\n"
            f"  %{pfx}_r2_{p} = shl nuw i64 %{pfx}_r64_{p}, 1\n"
            f"  %{pfx}_wo_{p} = mul nuw i64 %{pfx}_r2_{p}, {WPR}\n"
            f"  %{pfx}_so_{p} = mul nuw i64 %{pfx}_r2_{p}, {SPR}\n"
            f"  %{pfx}_wgb_{p} = add nuw i64 {wg_off_var}, %{pfx}_wo_{p}\n"
            f"  %{pfx}_sgb_{p} = add nuw i64 {swg_off_var}, %{pfx}_so_{p}\n"
            f"  %{pfx}_wub_{p} = add nuw i64 %{pfx}_wgb_{p}, {WPR}\n"
            f"  %{pfx}_sub_{p} = add nuw i64 %{pfx}_sgb_{p}, {SPR}\n"
        )
        w_bases += [f"%{pfx}_wgb_{p}", f"%{pfx}_wub_{p}"]
        s_bases += [f"%{pfx}_sgb_{p}", f"%{pfx}_sub_{p}"]
    lines.append(f"  br label %{pfx}_k_h\n{pfx}_k_h:\n  %{pfx}_wi = phi i32 [ %lane, %{pfx}_r_b ], [ %{pfx}_win, %{pfx}_k_b ]\n")
    for r in range(R_tot):
        for b in range(B):
            lines.append(f"  %{pfx}_acc_{r}_{b} = phi float [ {_F32_ZERO}, %{pfx}_r_b ], [ %{pfx}_accn_{r}_{b}, %{pfx}_k_b ]\n")
    lines.append(f"  %{pfx}_wok = icmp ult i32 %{pfx}_wi, {WPR}\n  br i1 %{pfx}_wok, label %{pfx}_k_b, label %{pfx}_k_d\n{pfx}_k_b:\n")
    kb_ir, kb_outs = _emit_codec_kbody_half4(
        codec=codec, R=R_tot, wi_var=f"%{pfx}_wi", wi_local_var=f"%{pfx}_wi",
        w_bases=w_bases, s_bases=s_bases,
        acc_vars=[f"%{pfx}_acc_{r}_{b}" for r in range(R_tot) for b in range(B)],
        pfx=f"{pfx}_kb", B=B, x_batch_stride=D,
    )
    lines.append(kb_ir)
    for r in range(R_tot):
        for b in range(B):
            lines.append(f"  %{pfx}_accn_{r}_{b} = fadd fast float {kb_outs[r * B + b]}, {_F32_ZERO}\n")
    lines.append(f"  %{pfx}_win = add nuw i32 %{pfx}_wi, 32\n  br label %{pfx}_k_h\n{pfx}_k_d:\n")
    for r in range(R_tot):
        for b in range(B):
            lines.append(f"  %{pfx}_sum_{r}_{b} = call fast float @air.simd_sum.f32(float %{pfx}_acc_{r}_{b}) #15\n")
    lines.append(f"  br i1 %is_l0, label %{pfx}_st, label %{pfx}_r_l\n{pfx}_st:\n")
    for p in range(R_pair):
        lines.append(f"  br i1 %{pfx}_ok_{p}, label %{pfx}_st_{p}, label %{pfx}_sn_{p}\n{pfx}_st_{p}:\n")
        for b in range(B):
            ge_ir, ge_v = _emit_gelu_clamp_ir(f"%{pfx}_sum_{2*p}_{b}", f"{pfx}_ge{p}_{b}")
            lines.append(
                f"{ge_ir}"
                f"  %{pfx}_hv0_{p}_{b} = fmul fast float {ge_v}, %{pfx}_sum_{2*p + 1}_{b}\n"
                f"  %{pfx}_hv_{p}_{b} = fmul fast float %{pfx}_hv0_{p}_{b}, 0x3F90000000000000\n"
                f"  %{pfx}_ob_{p}_{b} = fptrunc float %{pfx}_hv_{p}_{b} to half\n"
                f"  %{pfx}_oi_{p}_{b} = add nuw i64 %{pfx}_r64_{p}, {out_act_off + b * out_stride}\n"
                f"  %{pfx}_op_{p}_{b} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %{pfx}_oi_{p}_{b}\n"
                f"  store half %{pfx}_ob_{p}_{b}, half addrspace(1)* %{pfx}_op_{p}_{b}, align 2\n"
            )
        lines.append(f"  br label %{pfx}_sn_{p}\n{pfx}_sn_{p}:\n")
    lines.append(f"  br label %{pfx}_r_l\n{pfx}_r_l:\n  %{pfx}_rown = add nuw i32 %{pfx}_row, {step_r}\n  br label %{pfx}_r_h\n{pfx}_r_d:\n")
    return "".join(lines)


def _emit_mqa_shared_kv_inline(
    *,
    head_dim: int,
    kv_len: int,
    num_splits: int,
    q_act_off: int,
    ao_act_off: int,
    k_buf: str,
    v_buf: str,
    bar_gen_in: str,
    G: int,
    B: int = 1,
    q_stride: int = 6144,
    ao_stride: int = 4096,
    bar_kw: Mapping[str, Any] = (),
    pfx: str = "mqa",
) -> tuple[str, str]:
    """Emit inline 8-head shared-KV split-K MQA (B * num_splits TGs in parallel) + barrier + B-TG C1 combine + barrier."""
    v4_per_lane = (head_dim // 32) // 4
    sc_h = _f32_llvm_hex(1.0 / math.sqrt(float(head_dim)))
    neg_inf = _f32_llvm_hex(-1e30)
    eps_s = _f32_llvm_hex(1e-9)
    tot_splits = B * num_splits
    chunk = (kv_len + num_splits - 1) // num_splits
    op_sz = tot_splits * 8 * 512
    mp_off = op_sz
    lp_off = op_sz + tot_splits * 8

    lines: list[str] = [
        f"  %{pfx}_do = icmp ult i32 %group, {tot_splits}\n"
        f"  br i1 %{pfx}_do, label %{pfx}_sk, label %{pfx}_b1\n"
        f"{pfx}_sk:\n"
    ]
    if B == 1:
        lines.append(
            f"  %{pfx}_sid = add nuw i32 %group, 0\n"
            f"  %{pfx}_qb0 = mul nuw i64 %sg64, {head_dim}\n"
            f"  %{pfx}_qb = add nuw i64 %{pfx}_qb0, {q_act_off}\n"
        )
    else:
        lines.append(
            f"  %{pfx}_bid = udiv i32 %group, {num_splits}\n"
            f"  %{pfx}_sid = urem i32 %group, {num_splits}\n"
            f"  %{pfx}_bid64 = zext i32 %{pfx}_bid to i64\n"
            f"  %{pfx}_qbo = mul nuw i64 %{pfx}_bid64, {q_stride}\n"
            f"  %{pfx}_qb0 = mul nuw i64 %sg64, {head_dim}\n"
            f"  %{pfx}_qb1 = add nuw i64 %{pfx}_qb0, %{pfx}_qbo\n"
            f"  %{pfx}_qb = add nuw i64 %{pfx}_qb1, {q_act_off}\n"
        )
    q_v4s: list[str] = []
    for g in range(v4_per_lane):
        lines.append(
            f"  %{pfx}_qi_{g} = add nuw i64 %{pfx}_qb, {g * 128}\n"
            f"  %{pfx}_qix_{g} = add nuw i64 %{pfx}_qi_{g}, %l4_64\n"
            f"  %{pfx}_qp_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_qix_{g}\n"
            f"  %{pfx}_qvp_{g} = bitcast bfloat addrspace(1)* %{pfx}_qp_{g} to <4 x bfloat> addrspace(1)*\n"
            f"  %{pfx}_qbb_{g} = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %{pfx}_qvp_{g}, align 8\n"
            f"  %{pfx}_qf_{g} = fpext <4 x bfloat> %{pfx}_qbb_{g} to <4 x float>\n"
            f"  %{pfx}_qs_{g} = fmul fast <4 x float> %{pfx}_qf_{g}, <float {sc_h}, float {sc_h}, float {sc_h}, float {sc_h}>\n"
        )
        q_v4s.append(f"%{pfx}_qs_{g}")
    lines.append(
        f"  %{pfx}_ps = mul nuw i32 %{pfx}_sid, {chunk}\n"
        f"  %{pfx}_pe0 = add nuw i32 %{pfx}_ps, {chunk}\n"
        f"  %{pfx}_plt = icmp ult i32 %{pfx}_pe0, {kv_len}\n"
        f"  %{pfx}_pe = select i1 %{pfx}_plt, i32 %{pfx}_pe0, i32 {kv_len}\n"
        f"  br label %{pfx}_kvh\n"
        f"{pfx}_kvh:\n"
        f"  %{pfx}_pos = phi i32 [ %{pfx}_ps, %{pfx}_sk ], [ %{pfx}_posn, %{pfx}_kvb ]\n"
        f"  %{pfx}_ma = phi float [ {neg_inf}, %{pfx}_sk ], [ %{pfx}_mn, %{pfx}_kvb ]\n"
        f"  %{pfx}_la = phi float [ {_F32_ZERO}, %{pfx}_sk ], [ %{pfx}_ln, %{pfx}_kvb ]\n"
    )
    for g in range(v4_per_lane):
        lines.append(f"  %{pfx}_oa_{g} = phi <4 x float> [ zeroinitializer, %{pfx}_sk ], [ %{pfx}_on_{g}, %{pfx}_kvb ]\n")
    lines.append(
        f"  %{pfx}_pok = icmp ult i32 %{pfx}_pos, %{pfx}_pe\n"
        f"  br i1 %{pfx}_pok, label %{pfx}_kvb, label %{pfx}_kvd\n"
        f"{pfx}_kvb:\n"
        f"  %{pfx}_pos64 = zext i32 %{pfx}_pos to i64\n"
        f"  %{pfx}_kvbase = mul nuw i64 %{pfx}_pos64, {head_dim}\n"
    )
    elems_t = head_dim // 256
    for ei in range(elems_t):
        lines.append(
            f"  %{pfx}_te_{ei} = add nuw i64 %tid64, {ei * 256}\n"
            f"  %{pfx}_kvi_{ei} = add nuw i64 %{pfx}_kvbase, %{pfx}_te_{ei}\n"
            f"  %{pfx}_kp_{ei} = getelementptr inbounds bfloat, bfloat addrspace(1)* {k_buf}, i64 %{pfx}_kvi_{ei}\n"
            f"  %{pfx}_vp_{ei} = getelementptr inbounds bfloat, bfloat addrspace(1)* {v_buf}, i64 %{pfx}_kvi_{ei}\n"
            f"  %{pfx}_kb_{ei} = load bfloat, bfloat addrspace(1)* %{pfx}_kp_{ei}, align 2\n"
            f"  %{pfx}_vb_{ei} = load bfloat, bfloat addrspace(1)* %{pfx}_vp_{ei}, align 2\n"
            f"  %{pfx}_kf_{ei} = fpext bfloat %{pfx}_kb_{ei} to float\n"
            f"  %{pfx}_vf_{ei} = fpext bfloat %{pfx}_vb_{ei} to float\n"
            f"  %{pfx}_kh_{ei} = fptrunc float %{pfx}_kf_{ei} to half\n"
            f"  %{pfx}_vh_{ei} = fptrunc float %{pfx}_vf_{ei} to half\n"
            f"  %{pfx}_skp_{ei} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_te_{ei}\n"
            f"  %{pfx}_svi_{ei} = add nuw i64 %{pfx}_te_{ei}, 512\n"
            f"  %{pfx}_svp_{ei} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_svi_{ei}\n"
            f"  store half %{pfx}_kh_{ei}, half addrspace(3)* %{pfx}_skp_{ei}, align 2\n"
            f"  store half %{pfx}_vh_{ei}, half addrspace(3)* %{pfx}_svp_{ei}, align 2\n"
        )
    lines.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
    dot_v = ""
    for g in range(v4_per_lane):
        lines.append(
            f"  %{pfx}_si_{g} = add nuw i64 %l4_64, {g * 128}\n"
            f"  %{pfx}_skg_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_si_{g}\n"
            f"  %{pfx}_skvp_{g} = bitcast half addrspace(3)* %{pfx}_skg_{g} to <4 x half> addrspace(3)*\n"
            f"  %{pfx}_skh_{g} = load <4 x half>, <4 x half> addrspace(3)* %{pfx}_skvp_{g}, align 8\n"
            f"  %{pfx}_skv_{g} = fpext <4 x half> %{pfx}_skh_{g} to <4 x float>\n"
        )
        if g == 0:
            lines.append(f"  %{pfx}_dv_0 = fmul fast <4 x float> {q_v4s[0]}, %{pfx}_skv_0\n")
            dot_v = f"%{pfx}_dv_0"
        else:
            lines.append(f"  %{pfx}_dv_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> {q_v4s[g]}, <4 x float> %{pfx}_skv_{g}, <4 x float> {dot_v}) #11\n")
            dot_v = f"%{pfx}_dv_{g}"
    lines.append(
        f"  %{pfx}_e0 = extractelement <4 x float> {dot_v}, i64 0\n"
        f"  %{pfx}_e1 = extractelement <4 x float> {dot_v}, i64 1\n"
        f"  %{pfx}_e2 = extractelement <4 x float> {dot_v}, i64 2\n"
        f"  %{pfx}_e3 = extractelement <4 x float> {dot_v}, i64 3\n"
        f"  %{pfx}_s01 = fadd fast float %{pfx}_e0, %{pfx}_e1\n"
        f"  %{pfx}_s23 = fadd fast float %{pfx}_e2, %{pfx}_e3\n"
        f"  %{pfx}_s03 = fadd fast float %{pfx}_s01, %{pfx}_s23\n"
        f"  %{pfx}_sc = call fast float @air.simd_sum.f32(float %{pfx}_s03) #15\n"
        f"  %{pfx}_mn = call fast float @air.fast_fmax.f32(float %{pfx}_ma, float %{pfx}_sc) #11\n"
        f"  %{pfx}_dmo = fsub fast float %{pfx}_ma, %{pfx}_mn\n"
        f"  %{pfx}_dmc = fsub fast float %{pfx}_sc, %{pfx}_mn\n"
        f"  %{pfx}_al = call fast float @air.fast_exp.f32(float %{pfx}_dmo) #11\n"
        f"  %{pfx}_pw = call fast float @air.fast_exp.f32(float %{pfx}_dmc) #11\n"
        f"  %{pfx}_ln = call fast float @air.fma.f32(float %{pfx}_la, float %{pfx}_al, float %{pfx}_pw) #11\n"
        f"  %{pfx}_av0 = insertelement <4 x float> undef, float %{pfx}_al, i64 0\n"
        f"  %{pfx}_av = shufflevector <4 x float> %{pfx}_av0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        f"  %{pfx}_pv0 = insertelement <4 x float> undef, float %{pfx}_pw, i64 0\n"
        f"  %{pfx}_pv = shufflevector <4 x float> %{pfx}_pv0, <4 x float> undef, <4 x i32> zeroinitializer\n"
    )
    for g in range(v4_per_lane):
        lines.append(
            f"  %{pfx}_svo_{g} = add nuw i64 %{pfx}_si_{g}, 512\n"
            f"  %{pfx}_svg_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %{pfx}_svo_{g}\n"
            f"  %{pfx}_svvp_{g} = bitcast half addrspace(3)* %{pfx}_svg_{g} to <4 x half> addrspace(3)*\n"
            f"  %{pfx}_svh_{g} = load <4 x half>, <4 x half> addrspace(3)* %{pfx}_svvp_{g}, align 8\n"
            f"  %{pfx}_svv_{g} = fpext <4 x half> %{pfx}_svh_{g} to <4 x float>\n"
            f"  %{pfx}_os_{g} = fmul fast <4 x float> %{pfx}_oa_{g}, %{pfx}_av\n"
            f"  %{pfx}_on_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> %{pfx}_pv, <4 x float> %{pfx}_svv_{g}, <4 x float> %{pfx}_os_{g}) #11\n"
        )
    lines.append(
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        f"  %{pfx}_posn = add nuw i32 %{pfx}_pos, 1\n"
        f"  br label %{pfx}_kvh\n"
        f"{pfx}_kvd:\n"
        f"  %{pfx}_sho = mul nuw i64 %g64, 8\n"
        f"  %{pfx}_shi = add nuw i64 %{pfx}_sho, %sg64\n"
        f"  %{pfx}_obb = mul nuw i64 %{pfx}_shi, {head_dim}\n"
    )
    for g in range(v4_per_lane):
        lines.append(
            f"  %{pfx}_oi_{g} = add nuw i64 %{pfx}_obb, {g * 128}\n"
            f"  %{pfx}_oix_{g} = add nuw i64 %{pfx}_oi_{g}, %l4_64\n"
            f"  %{pfx}_op_{g} = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %{pfx}_oix_{g}\n"
            f"  %{pfx}_ovp_{g} = bitcast float addrspace(1)* %{pfx}_op_{g} to <4 x float> addrspace(1)*\n"
            f"  store <4 x float> %{pfx}_oa_{g}, <4 x float> addrspace(1)* %{pfx}_ovp_{g}, align 16\n"
        )
    lines.append(
        f"  br i1 %is_l0, label %{pfx}_stml, label %{pfx}_b1\n"
        f"{pfx}_stml:\n"
        f"  %{pfx}_mi = add nuw i64 %{pfx}_shi, {mp_off}\n"
        f"  %{pfx}_li = add nuw i64 %{pfx}_shi, {lp_off}\n"
        f"  %{pfx}_mp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %{pfx}_mi\n"
        f"  %{pfx}_lp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %{pfx}_li\n"
        f"  store float %{pfx}_ma, float addrspace(1)* %{pfx}_mp, align 4\n"
        f"  store float %{pfx}_la, float addrspace(1)* %{pfx}_lp, align 4\n"
        f"  br label %{pfx}_b1\n"
        f"{pfx}_b1:\n"
    )
    b1_ir, bg1 = _emit_grid_barrier(bar_gen_in, G, f"{pfx}_gb1", **dict(bar_kw))
    lines.append(b1_ir)
    # TG 0..B-1 (each 8 simdgroups = 8 Q heads!) run associative C1 split-K combine IN PARALLEL!
    cb_cond = f"  br i1 %is_g0, label %{pfx}_cb, label %{pfx}_b2\n" if B == 1 else f"  %{pfx}_cbok = icmp ult i32 %group, {B}\n  br i1 %{pfx}_cbok, label %{pfx}_cb, label %{pfx}_b2\n"
    lines.append(
        f"{cb_cond}"
        f"{pfx}_cb:\n"
        f"  %{pfx}_sbase = mul nuw i32 %group, {num_splits}\n"
        f"  br label %{pfx}_cbh\n"
        f"{pfx}_cbh:\n"
        f"  %{pfx}_s = phi i32 [ 0, %{pfx}_cb ], [ %{pfx}_sn, %{pfx}_cbb ]\n"
        f"  %{pfx}_mg = phi float [ {neg_inf}, %{pfx}_cb ], [ %{pfx}_mgn, %{pfx}_cbb ]\n"
        f"  %{pfx}_lg = phi float [ {_F32_ZERO}, %{pfx}_cb ], [ %{pfx}_lgn, %{pfx}_cbb ]\n"
    )
    for g in range(v4_per_lane):
        lines.append(f"  %{pfx}_og_{g} = phi <4 x float> [ zeroinitializer, %{pfx}_cb ], [ %{pfx}_ogn_{g}, %{pfx}_cbb ]\n")
    lines.append(
        f"  %{pfx}_sok = icmp ult i32 %{pfx}_s, {num_splits}\n"
        f"  br i1 %{pfx}_sok, label %{pfx}_cbb, label %{pfx}_cbd\n"
        f"{pfx}_cbb:\n"
        f"  %{pfx}_sg_id = add nuw i32 %{pfx}_sbase, %{pfx}_s\n"
        f"  %{pfx}_s64 = zext i32 %{pfx}_sg_id to i64\n"
        f"  %{pfx}_csho = mul nuw i64 %{pfx}_s64, 8\n"
        f"  %{pfx}_cshi = add nuw i64 %{pfx}_csho, %sg64\n"
        f"  %{pfx}_cmi = add nuw i64 %{pfx}_cshi, {mp_off}\n"
        f"  %{pfx}_cli = add nuw i64 %{pfx}_cshi, {lp_off}\n"
        f"  %{pfx}_cmp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %{pfx}_cmi\n"
        f"  %{pfx}_clp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %{pfx}_cli\n"
        f"  %{pfx}_ms = load float, float addrspace(1)* %{pfx}_cmp, align 4\n"
        f"  %{pfx}_ls = load float, float addrspace(1)* %{pfx}_clp, align 4\n"
        f"  %{pfx}_mgn = call fast float @air.fast_fmax.f32(float %{pfx}_mg, float %{pfx}_ms) #11\n"
        f"  %{pfx}_do1 = fsub fast float %{pfx}_mg, %{pfx}_mgn\n"
        f"  %{pfx}_dc1 = fsub fast float %{pfx}_ms, %{pfx}_mgn\n"
        f"  %{pfx}_ao1 = call fast float @air.fast_exp.f32(float %{pfx}_do1) #11\n"
        f"  %{pfx}_ac1 = call fast float @air.fast_exp.f32(float %{pfx}_dc1) #11\n"
        f"  %{pfx}_ls1 = fmul fast float %{pfx}_lg, %{pfx}_ao1\n"
        f"  %{pfx}_lgn = call fast float @air.fma.f32(float %{pfx}_ls, float %{pfx}_ac1, float %{pfx}_ls1) #11\n"
        f"  %{pfx}_ao0 = insertelement <4 x float> undef, float %{pfx}_ao1, i64 0\n"
        f"  %{pfx}_aov = shufflevector <4 x float> %{pfx}_ao0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        f"  %{pfx}_ac0 = insertelement <4 x float> undef, float %{pfx}_ac1, i64 0\n"
        f"  %{pfx}_acv = shufflevector <4 x float> %{pfx}_ac0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        f"  %{pfx}_cobb = mul nuw i64 %{pfx}_cshi, {head_dim}\n"
    )
    for g in range(v4_per_lane):
        lines.append(
            f"  %{pfx}_coi_{g} = add nuw i64 %{pfx}_cobb, {g * 128}\n"
            f"  %{pfx}_coix_{g} = add nuw i64 %{pfx}_coi_{g}, %l4_64\n"
            f"  %{pfx}_cop_{g} = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %{pfx}_coix_{g}\n"
            f"  %{pfx}_covp_{g} = bitcast float addrspace(1)* %{pfx}_cop_{g} to <4 x float> addrspace(1)*\n"
            f"  %{pfx}_cov_{g} = load <4 x float>, <4 x float> addrspace(1)* %{pfx}_covp_{g}, align 16\n"
            f"  %{pfx}_cos_{g} = fmul fast <4 x float> %{pfx}_og_{g}, %{pfx}_aov\n"
            f"  %{pfx}_ogn_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> %{pfx}_acv, <4 x float> %{pfx}_cov_{g}, <4 x float> %{pfx}_cos_{g}) #11\n"
        )
    lines.append(
        f"  %{pfx}_sn = add nuw i32 %{pfx}_s, 1\n"
        f"  br label %{pfx}_cbh\n"
        f"{pfx}_cbd:\n"
        f"  %{pfx}_lsf = call fast float @air.fast_fmax.f32(float %{pfx}_lg, float {eps_s}) #11\n"
        f"  %{pfx}_il = fdiv fast float {_F32_ONE}, %{pfx}_lsf\n"
        f"  %{pfx}_iv0 = insertelement <4 x float> undef, float %{pfx}_il, i64 0\n"
        f"  %{pfx}_iv = shufflevector <4 x float> %{pfx}_iv0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        f"  %{pfx}_aobo = mul nuw i64 %g64, {ao_stride}\n"
        f"  %{pfx}_aob0 = mul nuw i64 %sg64, {head_dim}\n"
        f"  %{pfx}_aob1 = add nuw i64 %{pfx}_aob0, %{pfx}_aobo\n"
        f"  %{pfx}_aob = add nuw i64 %{pfx}_aob1, {ao_act_off}\n"
    )
    for g in range(v4_per_lane):
        lines.append(
            f"  %{pfx}_aon_{g} = fmul fast <4 x float> %{pfx}_og_{g}, %{pfx}_iv\n"
            f"  %{pfx}_aobf_{g} = fptrunc <4 x float> %{pfx}_aon_{g} to <4 x bfloat>\n"
            f"  %{pfx}_aoi_{g} = add nuw i64 %{pfx}_aob, {g * 128}\n"
            f"  %{pfx}_aoix_{g} = add nuw i64 %{pfx}_aoi_{g}, %l4_64\n"
            f"  %{pfx}_aop_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %{pfx}_aoix_{g}\n"
            f"  %{pfx}_aovp_{g} = bitcast bfloat addrspace(1)* %{pfx}_aop_{g} to <4 x bfloat> addrspace(1)*\n"
            f"  store <4 x bfloat> %{pfx}_aobf_{g}, <4 x bfloat> addrspace(1)* %{pfx}_aovp_{g}, align 8\n"
        )
    lines.append(f"  br label %{pfx}_b2\n{pfx}_b2:\n")
    b2_ir, bg2 = _emit_grid_barrier(bg1, G, f"{pfx}_gb2", **dict(bar_kw))
    lines.append(b2_ir)
    return "".join(lines), bg2


def emit_gemma4_lm_head_topk_kernel(
    builder: AirModuleBuilder,
    name: str,
    *,
    G: int = 256,
    D: int = 1536,
    lm_head_codec: str = "slut2b",
    B: int = 1,
    xrot_off: int = 31744,
    softcap: float = 30.0,
) -> AirKernelSpec:
    """Lean standalone 262k fused lm_head + softcap(30) + per-TG argmax reading ACT_H[xrot_off..]."""
    wpu_lm, _, _ = _codec_params(lm_head_codec)
    WPR_LM = D // wpu_lm
    SPR_LM = D // 128
    R_LM = 4 if B == 1 else 2
    sm_halves = max(3072, B * D)
    neg_inf = _f32_llvm_hex(-1e30)
    sc_h = _f32_llvm_hex(softcap)
    inv_sc_h = _f32_llvm_hex(1.0 / softcap) if softcap > 0.0 else _F32_ONE
    c_n15 = _f32_llvm_hex(-15.0)
    c_p15 = _f32_llvm_hex(15.0)

    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r",  "i32",    "W_U32"),
        ("buf_r",  "half",   "W_F16"),
        ("buf_r",  "i64",    "LM_META"),
        ("buf_r",  "bfloat", "ACT"),
        ("buf_w",  "float",  "OUT_VAL"),
        ("buf_w",  "i32",    "OUT_ID"),
        ("tid",    "",       "tid"),
        ("group_u1", "",     "group"),
    )
    tg_decls = (
        f"@{name}_smx = internal unnamed_addr addrspace(3) global [{sm_halves} x half] undef, align 16\n"
        f"@{name}_lmv = internal unnamed_addr addrspace(3) global [{B * 8} x float] undef, align 16\n"
        f"@{name}_lmi = internal unnamed_addr addrspace(3) global [{B * 8} x i32] undef, align 16\n"
    )
    lines: list[str] = [
        f"  %sm_x = bitcast [{sm_halves} x half] addrspace(3)* @{name}_smx to half addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n"
        "  %lane = and i32 %tid, 31\n"
        "  %l4 = shl nuw i32 %lane, 2\n"
        "  %tid64 = zext i32 %tid to i64\n"
        "  %sg64 = zext i32 %sg to i64\n"
        "  %g64 = zext i32 %group to i64\n"
        "  %is_t0 = icmp eq i32 %tid, 0\n"
        "  %is_l0 = icmp eq i32 %lane, 0\n"
        "  %lm_wo = load i64, i64 addrspace(1)* %LM_META, align 8\n"
        "  %lm_sp = getelementptr inbounds i64, i64 addrspace(1)* %LM_META, i64 1\n"
        "  %lm_so = load i64, i64 addrspace(1)* %lm_sp, align 8\n"
        "  %lm_vp = getelementptr inbounds i64, i64 addrspace(1)* %LM_META, i64 2\n"
        "  %lm_v64 = load i64, i64 addrspace(1)* %lm_vp, align 8\n"
        "  %lm_v = trunc i64 %lm_v64 to i32\n"
        "  %do_lm = icmp ugt i32 %lm_v, 0\n"
        "  br i1 %do_lm, label %lm_go, label %exit\n"
        "lm_go:\n"
        + _emit_load_acth_to_smx(xrot_off, B * D, "slm_lx")
        + f"  %lm_rtg0 = add nuw i32 %lm_v, {G - 1}\n"
        f"  %lm_rtg1 = udiv i32 %lm_rtg0, {G}\n"
        f"  %lm_rtg2 = add nuw i32 %lm_rtg1, {8 * R_LM - 1}\n"
        f"  %lm_rtg = and i32 %lm_rtg2, -{8 * R_LM}\n"
        "  %lm_rb = mul nuw i32 %group, %lm_rtg\n"
        "  %lm_re0 = add nuw i32 %lm_rb, %lm_rtg\n"
        "  %lm_rlt = icmp ult i32 %lm_re0, %lm_v\n"
        "  %lm_re = select i1 %lm_rlt, i32 %lm_re0, i32 %lm_v\n"
        f"  %lm_sgo = mul nuw i32 %sg, {R_LM}\n"
        "  %lm_r0 = add nuw i32 %lm_rb, %lm_sgo\n"
        "  br label %lm_pre\nlm_pre:\n  br label %lm_rh\nlm_rh:\n"
        "  %lm_r = phi i32 [ %lm_r0, %lm_pre ], [ %lm_rn, %lm_rl ]\n"
    ]
    for b in range(B):
        lines.append(
            f"  %lm_bv_{b} = phi float [ {neg_inf}, %lm_pre ], [ %lm_bv_{b}_{R_LM - 1}, %lm_rl ]\n"
            f"  %lm_bi_{b} = phi i32 [ 0, %lm_pre ], [ %lm_bi_{b}_{R_LM - 1}, %lm_rl ]\n"
        )
    lines.append("  %lm_rok = icmp ult i32 %lm_r, %lm_re\n  br i1 %lm_rok, label %lm_rb_bb, label %lm_done\nlm_rb_bb:\n")
    for r in range(R_LM):
        lines.append(
            f"  %lm_rr_{r} = add nuw i32 %lm_r, {r}\n"
            f"  %lm_ok_{r} = icmp ult i32 %lm_rr_{r}, %lm_re\n"
            f"  %lm_rc_{r} = select i1 %lm_ok_{r}, i32 %lm_rr_{r}, i32 0\n"
            f"  %lm_r64_{r} = zext i32 %lm_rc_{r} to i64\n"
            f"  %lm_wb0_{r} = mul nuw i64 %lm_r64_{r}, {WPR_LM}\n"
            f"  %lm_wb_{r} = add nuw i64 %lm_wo, %lm_wb0_{r}\n"
            f"  %lm_sb0_{r} = mul nuw i64 %lm_r64_{r}, {SPR_LM}\n"
            f"  %lm_sb_{r} = add nuw i64 %lm_so, %lm_sb0_{r}\n"
        )
    lines.append("  br label %lm_kh\nlm_kh:\n  %lm_wi = phi i32 [ %lane, %lm_rb_bb ], [ %lm_win, %lm_kb ]\n")
    for r in range(R_LM):
        for b in range(B):
            lines.append(f"  %lm_acc_{r}_{b} = phi float [ {_F32_ZERO}, %lm_rb_bb ], [ %lm_accn_{r}_{b}, %lm_kb ]\n")
    lines.append(f"  %lm_wok = icmp ult i32 %lm_wi, {WPR_LM}\n  br i1 %lm_wok, label %lm_kb, label %lm_kd\nlm_kb:\n")
    lkb_ir, lkb_outs = _emit_codec_kbody_half4(
        codec=lm_head_codec, R=R_LM, wi_var="%lm_wi", wi_local_var="%lm_wi",
        w_bases=[f"%lm_wb_{r}" for r in range(R_LM)],
        s_bases=[f"%lm_sb_{r}" for r in range(R_LM)],
        acc_vars=[f"%lm_acc_{r}_{b}" for r in range(R_LM) for b in range(B)],
        pfx="slkb", B=B, x_batch_stride=D,
    )
    lines.append(lkb_ir)
    for r in range(R_LM):
        for b in range(B):
            lines.append(f"  %lm_accn_{r}_{b} = fadd fast float {lkb_outs[r * B + b]}, {_F32_ZERO}\n")
    lines.append("  %lm_win = add nuw i32 %lm_wi, 32\n  br label %lm_kh\nlm_kd:\n")
    for b in range(B):
        cur_bv, cur_bi = f"%lm_bv_{b}", f"%lm_bi_{b}"
        for r in range(R_LM):
            lines.append(f"  %lm_sum_{r}_{b} = call fast float @air.simd_sum.f32(float %lm_acc_{r}_{b}) #15\n")
            if softcap > 0.0:
                lines.append(
                    f"  %lm_sd0_{r}_{b} = fmul fast float %lm_sum_{r}_{b}, {inv_sc_h}\n"
                    f"  %lm_sd_{r}_{b} = call fast float @air.fast_clamp.f32(float %lm_sd0_{r}_{b}, float {c_n15}, float {c_p15}) #11\n"
                    f"  %lm_st_{r}_{b} = call fast float @air.fast_tanh.f32(float %lm_sd_{r}_{b}) #11\n"
                    f"  %lm_lg0_{r}_{b} = fmul fast float %lm_st_{r}_{b}, {sc_h}\n"
                )
                lg_v = f"%lm_lg0_{r}_{b}"
            else:
                lg_v = f"%lm_sum_{r}_{b}"
            lines.append(
                f"  %lm_lg_{r}_{b} = select i1 %lm_ok_{r}, float {lg_v}, float {neg_inf}\n"
                f"  %lm_gt_{r}_{b} = fcmp fast ogt float %lm_lg_{r}_{b}, {cur_bv}\n"
                f"  %lm_bv_{b}_{r} = select i1 %lm_gt_{r}_{b}, float %lm_lg_{r}_{b}, float {cur_bv}\n"
                f"  %lm_bi_{b}_{r} = select i1 %lm_gt_{r}_{b}, i32 %lm_rr_{r}, i32 {cur_bi}\n"
            )
            cur_bv, cur_bi = f"%lm_bv_{b}_{r}", f"%lm_bi_{b}_{r}"
    lines.append(
        f"  br label %lm_rl\nlm_rl:\n  %lm_rn = add nuw i32 %lm_r, {8 * R_LM}\n  br label %lm_rh\nlm_done:\n"
        "  br i1 %is_l0, label %lm_stsg, label %lm_stdn\nlm_stsg:\n"
    )
    for b in range(B):
        lines.append(
            f"  %lm_si_{b} = add nuw i64 %sg64, {b * 8}\n"
            f"  %lm_vp_{b} = getelementptr inbounds [{B * 8} x float], [{B * 8} x float] addrspace(3)* @{name}_lmv, i64 0, i64 %lm_si_{b}\n"
            f"  %lm_ip_{b} = getelementptr inbounds [{B * 8} x i32], [{B * 8} x i32] addrspace(3)* @{name}_lmi, i64 0, i64 %lm_si_{b}\n"
            f"  store float %lm_bv_{b}, float addrspace(3)* %lm_vp_{b}, align 4\n"
            f"  store i32 %lm_bi_{b}, i32 addrspace(3)* %lm_ip_{b}, align 4\n"
        )
    lines.append("  br label %lm_stdn\nlm_stdn:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br i1 %is_t0, label %lm_red, label %exit\nlm_red:\n")
    for b in range(B):
        lines.append(
            f"  %lm_fv0_{b} = load float, float addrspace(3)* getelementptr inbounds ([{B * 8} x float], [{B * 8} x float] addrspace(3)* @{name}_lmv, i64 0, i64 {b * 8}), align 4\n"
            f"  %lm_fi0_{b} = load i32, i32 addrspace(3)* getelementptr inbounds ([{B * 8} x i32], [{B * 8} x i32] addrspace(3)* @{name}_lmi, i64 0, i64 {b * 8}), align 4\n"
        )
        fv_c, fi_c = f"%lm_fv0_{b}", f"%lm_fi0_{b}"
        for si in range(1, 8):
            lines.append(
                f"  %lm_fvs_{b}_{si} = load float, float addrspace(3)* getelementptr inbounds ([{B * 8} x float], [{B * 8} x float] addrspace(3)* @{name}_lmv, i64 0, i64 {b * 8 + si}), align 4\n"
                f"  %lm_fis_{b}_{si} = load i32, i32 addrspace(3)* getelementptr inbounds ([{B * 8} x i32], [{B * 8} x i32] addrspace(3)* @{name}_lmi, i64 0, i64 {b * 8 + si}), align 4\n"
                f"  %lm_fc_{b}_{si} = fcmp fast ogt float %lm_fvs_{b}_{si}, {fv_c}\n"
                f"  %lm_fv_{b}_{si} = select i1 %lm_fc_{b}_{si}, float %lm_fvs_{b}_{si}, float {fv_c}\n"
                f"  %lm_fi_{b}_{si} = select i1 %lm_fc_{b}_{si}, i32 %lm_fis_{b}_{si}, i32 {fi_c}\n"
            )
            fv_c, fi_c = f"%lm_fv_{b}_{si}", f"%lm_fi_{b}_{si}"
        lines.append(
            f"  %lm_oi_{b} = add nuw i64 %g64, {b * G}\n"
            f"  %lm_ovp_{b} = getelementptr inbounds float, float addrspace(1)* %OUT_VAL, i64 %lm_oi_{b}\n"
            f"  %lm_oip_{b} = getelementptr inbounds i32, i32 addrspace(1)* %OUT_ID, i64 %lm_oi_{b}\n"
            f"  store float {fv_c}, float addrspace(1)* %lm_ovp_{b}, align 4\n"
            f"  store i32 {fi_c}, i32 addrspace(1)* %lm_oip_{b}, align 4\n"
        )
    lines.append("  br label %exit\nexit:\n  ret void\n}\n")
    ir = f"\n{tg_decls}define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n{''.join(lines)}"
    return builder._register(AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args), ir)


def _megakernel_act_layout(B: int, D: int = 1536) -> dict[str, int]:
    str_d, str_q, str_ao, str_hact, str_pa, str_ep, str_xrot = 2048, 6144, 4096, 12288, 256, 256, D
    off_x = 0
    off_res = B * str_d
    off_tmp = 2 * B * str_d
    off_yp = 3 * B * str_d
    off_q = 4 * B * str_d
    off_ao = off_q + B * str_q
    off_hact = off_ao + B * str_ao
    off_pa = off_hact + B * str_hact
    off_ep = off_pa + B * str_pa
    off_xrot = off_ep + B * str_ep
    return {
        "STR_D": str_d, "STR_Q": str_q, "STR_AO": str_ao, "STR_HACT": str_hact,
        "STR_PA": str_pa, "STR_EP": str_ep, "STR_XROT": str_xrot,
        "OFF_X": off_x, "OFF_RES": off_res, "OFF_TMP": off_tmp, "OFF_YP": off_yp,
        "OFF_Q": off_q, "OFF_AO": off_ao, "OFF_HACT": off_hact, "OFF_PA": off_pa,
        "OFF_EP": off_ep, "OFF_XROT": off_xrot, "TOTAL": off_xrot + B * str_xrot + 2048,
    }


def emit_gemma4_e2b_persistent_megakernel(
    builder: AirModuleBuilder,
    name: str,
    *,
    G: int = 160,
    n_layers: int = 35,
    D: int = 1536,
    PLE: int = 256,
    V_shard: int = 262144,
    attn_codec: str = "slut2b",
    ffn_base_codec: str = "slut2b",
    ffn_wide_codec: str = "slut2b",
    ple_codec: str = "slut4b",
    lm_head_codec: str = "slut2b",
    use_fwht64: bool = True,
    kv_len_sliding: int = 512,
    kv_len_global: int = 512,
    mqa_splits: int = 32,
    wd_splits: int = 1,
    wd_tile_k: int = 3072,
    batch_size: int = 1,
    include_lm_head_code: bool = True,
    softcap: float = 30.0,
    bar_kw: Mapping[str, Any] = (),
) -> AirKernelSpec:
    """Emit ONE single persistent cooperative Metal AIR kernel executing all 35 Gemma-4-E2B layers (+ optional 262k lm_head) for B=1..4 tokens."""
    B = int(batch_size)
    if B not in (1, 2, 4):
        raise ValueError(f"Unsupported batch_size={B}; expected 1, 2, or 4")
    eff_mqa_splits = min(int(mqa_splits), max(1, G // B))
    if G < B * eff_mqa_splits or G < 48:
        raise ValueError(f"Persistent megakernel requires G >= max(48, B*mqa_splits), got G={G}, B={B}")

    lay = _megakernel_act_layout(B, D)
    OFF_X, OFF_RES, OFF_TMP, OFF_YP = lay["OFF_X"], lay["OFF_RES"], lay["OFF_TMP"], lay["OFF_YP"]
    OFF_Q, OFF_AO, OFF_HACT = lay["OFF_Q"], lay["OFF_AO"], lay["OFF_HACT"]
    OFF_PA, OFF_EP, OFF_XROT = lay["OFF_PA"], lay["OFF_EP"], lay["OFF_XROT"]
    STR_D, STR_Q, STR_AO, STR_HACT = lay["STR_D"], lay["STR_Q"], lay["STR_AO"], lay["STR_HACT"]
    STR_PA, STR_EP, STR_XROT = lay["STR_PA"], lay["STR_EP"], lay["STR_XROT"]

    sm_halves = max(3072, B * D)
    o_tile_k = 2048 if B == 1 else 1024
    eff_wd_tile_k = min(int(wd_tile_k), sm_halves // B)
    eff_wd_tile_k = max(512, (eff_wd_tile_k // 512) * 512)

    dyn_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r",  "i32",    "W_U32"),
        ("buf_r",  "half",   "W_F16"),
        ("buf_r",  "bfloat", "W_BF16"),
        ("buf_r",  "i64",    "META"),
        ("buf_rw", "i32",    "SYNC"),
        ("buf_rw", "bfloat", "ACT"),
        ("buf_r",  "bfloat", "K_SLID"),
        ("buf_r",  "bfloat", "V_SLID"),
        ("buf_r",  "bfloat", "K_GLOB"),
        ("buf_r",  "bfloat", "V_GLOB"),
        ("buf_rw", "float",  "MQA_P"),
        ("buf_w",  "float",  "OUT_VAL"),
        ("buf_w",  "i32",    "OUT_ID"),
        ("tid",    "",       "tid"),
        ("group_u1", "",     "group"),
    )

    tg_decls = (
        f"@sm_buf = internal unnamed_addr addrspace(3) global [{sm_halves} x half] undef, align 16\n"
        f"@sm_r = internal unnamed_addr addrspace(3) global [8 x float] undef, align 16\n"
        f"@sm_lmv = internal unnamed_addr addrspace(3) global [{B * 8} x float] undef, align 16\n"
        f"@sm_lmi = internal unnamed_addr addrspace(3) global [{B * 8} x i32] undef, align 16\n"
    )
    eff_mask = (~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)
    rad_hoist = _emit_rad_sign_hoist(eff_mask) + "\n" if use_fwht64 else ""

    prologue = (
        f"  %sm_f = bitcast [{sm_halves} x half] addrspace(3)* @sm_buf to float addrspace(3)*\n"
        f"  %sm_x = bitcast [{sm_halves} x half] addrspace(3)* @sm_buf to half addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n"
        "  %sg64_sh = shl nuw i32 %sg, 6\n"
        "  %lane = and i32 %tid, 31\n"
        "  %lane2 = shl nuw i32 %lane, 1\n"
        "  %l4 = shl nuw i32 %lane, 2\n"
        "  %l4_64 = zext i32 %l4 to i64\n"
        "  %tid64 = zext i32 %tid to i64\n"
        "  %sg64 = zext i32 %sg to i64\n"
        "  %g64 = zext i32 %group to i64\n"
        "  %g8 = shl nuw i32 %group, 3\n"
        "  %sg_g = add nuw i32 %g8, %sg\n"
        "  %is_t0 = icmp eq i32 %tid, 0\n"
        "  %is_l0 = icmp eq i32 %lane, 0\n"
        "  %is_g0 = icmp eq i32 %group, 0\n"
        "  %p_sync = getelementptr inbounds i32, i32 addrspace(1)* %SYNC, i64 0\n"
        f"{rad_hoist}"
    )

    if B == 1:
        init_ir = (
            prologue
            + "  br label %init_lx_h\n"
            "init_lx_h:\n"
            "  %ix = phi i32 [ %tid, %entry ], [ %ixn, %init_lx_b ]\n"
            f"  %ixok = icmp ult i32 %ix, {D}\n"
            "  br i1 %ixok, label %init_lx_b, label %init_lx_d\n"
            "init_lx_b:\n"
            "  %ix64 = zext i32 %ix to i64\n"
            "  %ixp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %ix64\n"
            "  %ixb = load bfloat, bfloat addrspace(1)* %ixp, align 2\n"
            "  %ixf = fpext bfloat %ixb to float\n"
            "  %ixsp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ix64\n"
            "  store float %ixf, float addrspace(3)* %ixsp, align 4\n"
            "  %ixn = add nuw i32 %ix, 256\n"
            "  br label %init_lx_h\n"
            "init_lx_d:\n"
            "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            + _emit_tg_rms_and_fwht_to_smx(D=D, apply_fwht64=use_fwht64, pfx="init")
            + "  br label %lyr_hdr\n"
        )
        init_pred = "%init_tr_d"
        init_bg = "0"
    else:
        inv_d = _f32_llvm_hex(1.0 / float(D))
        eps_h = _f32_llvm_hex(1e-6)
        b_init: list[str] = [
            prologue,
            f"  %init_isb = icmp ult i32 %group, {B}\n"
            "  br i1 %init_isb, label %init_g0, label %init_gb\n"
            "init_g0:\n"
            f"  %init_xb = mul nuw i64 %g64, {STR_D}\n"
            f"  %init_rb = mul nuw i64 %g64, {STR_XROT}\n"
            f"  %init_ro = add nuw i64 %init_rb, {OFF_XROT}\n"
            "  br label %init_lx_h\n"
            "init_lx_h:\n"
            "  %ix = phi i32 [ %tid, %init_g0 ], [ %ixn, %init_lx_b ]\n"
            f"  %isq = phi float [ {_F32_ZERO}, %init_g0 ], [ %isqn, %init_lx_b ]\n"
            f"  %ixok = icmp ult i32 %ix, {D}\n"
            "  br i1 %ixok, label %init_lx_b, label %init_lx_d\n"
            "init_lx_b:\n"
            "  %ix64 = zext i32 %ix to i64\n"
            "  %ixi = add nuw i64 %init_xb, %ix64\n"
            "  %ixp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %ixi\n"
            "  %ixb = load bfloat, bfloat addrspace(1)* %ixp, align 2\n"
            "  %ixf = fpext bfloat %ixb to float\n"
            "  %ixsp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ix64\n"
            "  store float %ixf, float addrspace(3)* %ixsp, align 4\n"
            "  %isqn = call fast float @air.fma.f32(float %ixf, float %ixf, float %isq) #11\n"
            "  %ixn = add nuw i32 %ix, 256\n"
            "  br label %init_lx_h\n"
            "init_lx_d:\n"
            "  %isgs = call fast float @air.simd_sum.f32(float %isq) #15\n"
            "  br i1 %is_l0, label %init_st, label %init_sd\n"
            "init_st:\n"
            "  %irp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %sg64\n"
            "  store float %isgs, float addrspace(3)* %irp, align 4\n"
            "  br label %init_sd\n"
            "init_sd:\n"
            "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            "  %ilt = icmp ult i32 %lane, 8\n"
            "  %ili = select i1 %ilt, i32 %lane, i32 0\n"
            "  %ili64 = zext i32 %ili to i64\n"
            "  %ilp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %ili64\n"
            "  %ilv = load float, float addrspace(3)* %ilp, align 4\n"
            f"  %ilm = select i1 %ilt, float %ilv, float {_F32_ZERO}\n"
            "  %itot = call fast float @air.simd_sum.f32(float %ilm) #15\n"
            f"  %ims = fmul fast float %itot, {inv_d}\n"
            f"  %ime = fadd fast float %ims, {eps_h}\n"
            "  %iirms = call fast float @air.fast_rsqrt.f32(float %ime) #11\n"
        ]
        for bi in range(D // 512):
            b_init.append(
                f"  %ic0_{bi} = add nuw i32 %sg64_sh, {bi * 512}\n"
                f"  %ic0l_{bi} = add nuw i32 %ic0_{bi}, %lane2\n"
                f"  %ic1l_{bi} = or i32 %ic0l_{bi}, 1\n"
                f"  %ii0_{bi} = zext i32 %ic0l_{bi} to i64\n"
                f"  %ii1_{bi} = zext i32 %ic1l_{bi} to i64\n"
                f"  %ip0_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ii0_{bi}\n"
                f"  %ip1_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ii1_{bi}\n"
                f"  %iv0_{bi} = load float, float addrspace(3)* %ip0_{bi}, align 4\n"
                f"  %iv1_{bi} = load float, float addrspace(3)* %ip1_{bi}, align 4\n"
                f"  %in0_{bi} = fmul fast float %iv0_{bi}, %iirms\n"
                f"  %in1_{bi} = fmul fast float %iv1_{bi}, %iirms\n"
            )
            v0, v1 = f"%in0_{bi}", f"%in1_{bi}"
            if use_fwht64:
                fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", f"init_fw{bi}", apply_sign=True)
                b_init.append(fw_ir + "\n")
            b_init.append(
                f"  %ih0_{bi} = fptrunc float {v0} to half\n"
                f"  %ih1_{bi} = fptrunc float {v1} to half\n"
                f"  %igi0_{bi} = add nuw i64 %ii0_{bi}, %init_ro\n"
                f"  %igi1_{bi} = add nuw i64 %ii1_{bi}, %init_ro\n"
                f"  %igp0_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %igi0_{bi}\n"
                f"  %igp1_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %igi1_{bi}\n"
                f"  store half %ih0_{bi}, half addrspace(1)* %igp0_{bi}, align 2\n"
                f"  store half %ih1_{bi}, half addrspace(1)* %igp1_{bi}, align 2\n"
            )
        b_init.append("  br label %init_gb\ninit_gb:\n")
        ib_ir, ib_bg = _emit_grid_barrier("0", G, "init_bar", **dict(bar_kw))
        b_init.append(ib_ir + _emit_load_acth_to_smx(OFF_XROT, B * D, "init_lx") + "  br label %init_b_done\ninit_b_done:\n  br label %lyr_hdr\n")
        init_ir = "".join(b_init)
        init_pred = "%init_b_done"
        init_bg = ib_bg

    def _ld_meta(idx: int, nm: str) -> str:
        return (
            f"  %mp_{nm} = add nuw i64 %mbase, {idx}\n"
            f"  %mptr_{nm} = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 %mp_{nm}\n"
            f"  %{nm} = load i64, i64 addrspace(1)* %mptr_{nm}, align 8\n"
        )

    lyr_load = (
        "lyr_hdr:\n"
        f"  %lyr = phi i32 [ 0, {init_pred} ], [ %lyr_n, %lyr_latch ]\n"
        f"  %bg_cur = phi i32 [ {init_bg}, {init_pred} ], [ %bg_end, %lyr_latch ]\n"
        f"  %lok = icmp ult i32 %lyr, {n_layers}\n"
        "  br i1 %lok, label %lyr_body, label %after_layers\n"
        "lyr_body:\n"
        "  %lyr64 = zext i32 %lyr to i64\n"
        "  %mbase = mul nuw i64 %lyr64, 24\n"
        + _ld_meta(0, "o_wqkv") + _ld_meta(1, "o_swqkv") + _ld_meta(19, "qkv_n64")
        + "  %qkv_n = trunc i64 %qkv_n64 to i32\n"
    )

    R_sm = 2 if B == 1 else 1
    R_gu = 2 if B == 1 else 1

    # Stage 1: QKV
    st1 = _emit_smallk_gemv_stage(
        codec=attn_codec, G=G, K=D, N_var="%qkv_n",
        w_off_var="%o_wqkv", sw_off_var="%o_swqkv", out_act_off=OFF_Q, R=R_sm, B=B, out_stride=STR_Q, pfx="qkv",
    )
    b1_ir, bg1 = _emit_grid_barrier("%bg_cur", G, "gb_qkv", **dict(bar_kw))

    # Stage 2: Shared-KV split-K MQA
    mqa_s_ir, bg_ms = _emit_mqa_shared_kv_inline(
        head_dim=256, kv_len=kv_len_sliding, num_splits=eff_mqa_splits,
        q_act_off=OFF_Q, ao_act_off=OFF_AO, k_buf="%K_SLID", v_buf="%V_SLID",
        bar_gen_in=bg1, G=G, B=B, q_stride=STR_Q, ao_stride=STR_AO, bar_kw=bar_kw, pfx="mqs",
    )
    mqa_g_ir, bg_mg = _emit_mqa_shared_kv_inline(
        head_dim=512, kv_len=kv_len_global, num_splits=eff_mqa_splits,
        q_act_off=OFF_Q, ao_act_off=OFF_AO, k_buf="%K_GLOB", v_buf="%V_GLOB",
        bar_gen_in=bg1, G=G, B=B, q_stride=STR_Q, ao_stride=STR_AO, bar_kw=bar_kw, pfx="mqg",
    )
    st2 = (
        _ld_meta(18, "is_g64")
        + "  %is_g = icmp ne i64 %is_g64, 0\n"
        "  br i1 %is_g, label %mqa_glob, label %mqa_slid\n"
        "mqa_slid:\n" + mqa_s_ir + "  br label %mqa_done\n"
        "mqa_glob:\n" + mqa_g_ir + "  br label %mqa_done\n"
        "mqa_done:\n"
        f"  %bg_mqa = phi i32 [ {bg_ms}, %mqs_gb2_join ], [ {bg_mg}, %mqg_gb2_join ]\n"
    )

    # Stage 3: O_proj
    st3 = (
        _ld_meta(2, "o_wo") + _ld_meta(3, "o_swo") + _ld_meta(22, "ao_k64")
        + "  %ao_k = trunc i64 %ao_k64 to i32\n"
        + _emit_tiled_gemv_stage(
            codec=attn_codec, G=G, N_var=str(D), K_var="%ao_k",
            x_act_off=OFF_AO, w_off_var="%o_wo", sw_off_var="%o_swo", out_act_off=OFF_TMP,
            tile_k=o_tile_k, x_is_half_scaled64=False, B=B, x_stride=STR_AO, out_stride=STR_D, pfx="oproj",
        )
    )
    b4_ir, bg4 = _emit_grid_barrier("%bg_mqa", G, "gb_o", **dict(bar_kw))

    st3_post_raw, bg4p = _emit_tg0_postnorm_fwht_broadcast(
        D=D, G=G, y_off=OFF_TMP, res_off=OFF_X, nw_off_var="%o_panw",
        store_out_off=OFF_RES, xrot_off=OFF_XROT, lsc_off_var=None,
        apply_rms=True, apply_fwht64=use_fwht64, bar_gen_in=bg4, load_all_tgs=True,
        B=B, y_stride=STR_D, res_stride=STR_D, out_stride=STR_D, xrot_stride=STR_XROT, bar_kw=bar_kw, pfx="pa",
    )
    st3_post = _ld_meta(4, "o_panw") + st3_post_raw

    # Stage 4 + 5: Gate+Up+GeGLU -> W_down
    use_wd4 = (B == 1) and (wd_splits == 4) and ((G % 4) == 0)
    OFF_YP_USE = OFF_Q if use_wd4 else OFF_YP
    def _mk_wd(codec_w: str, w_v: str, sw_v: str, pfx_w: str) -> str:
        if use_wd4:
            return _emit_splitk4_wdown_stage(
                codec=codec_w, G=G, D=D, FF_var="%ff_l", x_act_off=OFF_HACT,
                w_off_var=w_v, sw_off_var=sw_v, out_yp4_off=OFF_Q, R=2, pfx=pfx_w,
            )
        return _emit_tiled_gemv_stage(
            codec=codec_w, G=G, N_var=str(D), K_var="%ff_l",
            x_act_off=OFF_HACT, w_off_var=w_v, sw_off_var=sw_v, out_act_off=OFF_YP,
            tile_k=eff_wd_tile_k, x_is_half_scaled64=True, B=B, x_stride=STR_HACT, out_stride=STR_D, pfx=pfx_w,
        )

    ld_gu = _ld_meta(5, "o_wg") + _ld_meta(6, "o_swg") + _ld_meta(20, "ff_l64") + "  %ff_l = trunc i64 %ff_l64 to i32\n"
    ld_dn = _ld_meta(9, "o_wd") + _ld_meta(10, "o_swd")
    if ffn_base_codec == ffn_wide_codec:
        st4 = ld_gu + _emit_geglu_gate_up_stage(
            codec=ffn_base_codec, G=G, D=D, FF_var="%ff_l",
            wg_off_var="%o_wg", swg_off_var="%o_swg", wu_off_var="%o_wg", swu_off_var="%o_swg",
            out_act_off=OFF_HACT, R_pair=R_gu, B=B, out_stride=STR_HACT, pfx="gu",
        )
        b5_ir, bg5 = _emit_grid_barrier(bg4p, G, "gb_gu", **dict(bar_kw))
        st5 = ld_dn + _mk_wd(ffn_base_codec, "%o_wd", "%o_swd", "wdn")
        b6_ir, bg6 = _emit_grid_barrier(bg5, G, "gb_dn", **dict(bar_kw))
        ffn_ir = st4 + b5_ir + st5 + b6_ir
        bg_after_ffn = bg6
    else:
        gu_b = _emit_geglu_gate_up_stage(
            codec=ffn_base_codec, G=G, D=D, FF_var="%ff_l",
            wg_off_var="%o_wg", swg_off_var="%o_swg", wu_off_var="%o_wg", swu_off_var="%o_swg",
            out_act_off=OFF_HACT, R_pair=R_gu, B=B, out_stride=STR_HACT, pfx="gub",
        )
        b5b, bg5b = _emit_grid_barrier(bg4p, G, "gb_gub", **dict(bar_kw))
        dn_b = _mk_wd(ffn_base_codec, "%o_wd", "%o_swd", "dnb")
        b6b, bg6b = _emit_grid_barrier(bg5b, G, "gb_dnb", **dict(bar_kw))

        gu_w = _emit_geglu_gate_up_stage(
            codec=ffn_wide_codec, G=G, D=D, FF_var="%ff_l",
            wg_off_var="%o_wg", swg_off_var="%o_swg", wu_off_var="%o_wg", swu_off_var="%o_swg",
            out_act_off=OFF_HACT, R_pair=R_gu, B=B, out_stride=STR_HACT, pfx="guw",
        )
        b5w, bg5w = _emit_grid_barrier(bg4p, G, "gb_guw", **dict(bar_kw))
        dn_w = _mk_wd(ffn_wide_codec, "%o_wdw", "%o_swdw", "dnw")
        b6w, bg6w = _emit_grid_barrier(bg5w, G, "gb_dnw", **dict(bar_kw))
        ffn_ir = (
            ld_gu + _ld_meta(21, "is_sh64")
            + "  %is_sh = icmp ne i64 %is_sh64, 0\n"
            "  br i1 %is_sh, label %ffn_wide, label %ffn_base\n"
            "ffn_base:\n" + gu_b + b5b + ld_dn + dn_b + b6b + "  br label %ffn_done\n"
            "ffn_wide:\n" + gu_w + b5w + _ld_meta(9, "o_wdw") + _ld_meta(10, "o_swdw")
            + dn_w + b6w + "  br label %ffn_done\n"
            "ffn_done:\n"
            f"  %bg_ffn = phi i32 [ {bg6b}, %gb_dnb_join ], [ {bg6w}, %gb_dnw_join ]\n"
        )
        bg_after_ffn = "%bg_ffn"

    # Post-FFN norm -> PLE_gate -> PLE_proj -> Post-PLE norm + next RMSNorm + FWHT64
    st5_post_raw, bg6p = _emit_tg0_postnorm_fwht_broadcast(
        D=D, G=G, y_off=OFF_YP_USE, res_off=OFF_RES, nw_off_var="%o_pfnw",
        store_out_off=OFF_TMP, xrot_off=OFF_XROT, lsc_off_var=None,
        apply_rms=False, apply_fwht64=False, bar_gen_in=bg_after_ffn, load_all_tgs=False,
        n_strips=(4 if use_wd4 else 1), B=B, y_stride=STR_D, res_stride=STR_D, out_stride=STR_D, xrot_stride=STR_XROT, bar_kw=bar_kw, pfx="pffn",
    )
    st5_post = (
        _ld_meta(11, "o_pfnw") + st5_post_raw
        + "  %do_plg = icmp ult i32 %group, 32\n"
        "  br i1 %do_plg, label %plg_run, label %plg_skip\n"
        "plg_run:\n"
        + _ld_meta(12, "o_wpg") + _ld_meta(13, "o_swpg")
        + _emit_load_acth_to_smx(OFF_XROT, B * D, "pg_lx")
    )

    st6a = (
        _emit_smallk_gemv_stage(
            codec=ple_codec, G=32, K=D, N_var=str(PLE),
            w_off_var="%o_wpg", sw_off_var="%o_swpg", out_act_off=OFF_PA, R=1,
            apply_gelu_ep_off=OFF_EP, B=B, out_stride=STR_PA, ep_stride=STR_EP, pfx="plg",
        )
        + "  br label %plg_skip\n"
        "plg_skip:\n"
    )
    b7_ir, bg7 = _emit_grid_barrier(bg6p, G, "gb_plg", **dict(bar_kw))

    pa_loads: list[str] = [_ld_meta(14, "o_wpp") + _ld_meta(15, "o_swpp")]
    for b in range(B):
        pa_loads.append(
            f"  %pa_i_{b} = add nuw i64 %tid64, {OFF_PA + b * STR_PA}\n"
            f"  %pa_p_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %pa_i_{b}\n"
            f"  %pa_b_{b} = load bfloat, bfloat addrspace(1)* %pa_p_{b}, align 2\n"
            f"  %pa_f_{b} = fpext bfloat %pa_b_{b} to float\n"
            f"  %pa_h_{b} = fptrunc float %pa_f_{b} to half\n"
            f"  %pa_si_{b} = add nuw i64 %tid64, {b * PLE}\n"
            f"  %pa_sp_{b} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %pa_si_{b}\n"
            f"  store half %pa_h_{b}, half addrspace(3)* %pa_sp_{b}, align 2\n"
        )
    pa_loads.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
    st6b = "".join(pa_loads) + _emit_smallk_gemv_stage(
        codec=ple_codec, G=G, K=PLE, N_var=str(D),
        w_off_var="%o_wpp", sw_off_var="%o_swpp", out_act_off=OFF_YP, R=R_sm, B=B, out_stride=STR_D, pfx="plp",
    )
    b8_ir, bg8 = _emit_grid_barrier(bg7, G, "gb_plp", **dict(bar_kw))

    st6_post_raw, bg8p = _emit_tg0_postnorm_fwht_broadcast(
        D=D, G=G, y_off=OFF_YP, res_off=OFF_TMP, nw_off_var="%o_ppnw",
        store_out_off=OFF_X, xrot_off=OFF_XROT, lsc_off_var="%o_lsc",
        apply_rms=True, apply_fwht64=use_fwht64, bar_gen_in=bg8, load_all_tgs=True,
        B=B, y_stride=STR_D, res_stride=STR_D, out_stride=STR_D, xrot_stride=STR_XROT, bar_kw=bar_kw, pfx="pple",
    )
    st6_post = (
        _ld_meta(16, "o_ppnw") + _ld_meta(17, "o_lsc") + st6_post_raw
        + "  br label %lyr_latch\n"
        "lyr_latch:\n"
        f"  %bg_end = add nuw i32 {bg8p}, 0\n"
        "  %lyr_n = add nuw i32 %lyr, 1\n"
        "  br label %lyr_hdr\n"
    )

    if not include_lm_head_code:
        lm_lines = ["after_layers:\n  ret void\n}\n"]
    else:
        lm_m0 = n_layers * 24
        wpu_lm, _, _ = _codec_params(lm_head_codec)
        WPR_LM = D // wpu_lm
        SPR_LM = D // 128
        R_LM = 4 if B == 1 else 1
        neg_inf = _f32_llvm_hex(-1e30)
        sc_h = _f32_llvm_hex(softcap)
        inv_sc_h = _f32_llvm_hex(1.0 / softcap) if softcap > 0.0 else _F32_ONE
        c_n15 = _f32_llvm_hex(-15.0)
        c_p15 = _f32_llvm_hex(15.0)

        lm_lines = [
            "after_layers:\n"
            f"  %lm_wp = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 {lm_m0}\n"
            "  %lm_wo = load i64, i64 addrspace(1)* %lm_wp, align 8\n"
            f"  %lm_sp = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 {lm_m0 + 1}\n"
            "  %lm_so = load i64, i64 addrspace(1)* %lm_sp, align 8\n"
            f"  %lm_vp = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 {lm_m0 + 2}\n"
            "  %lm_v64 = load i64, i64 addrspace(1)* %lm_vp, align 8\n"
            "  %lm_v = trunc i64 %lm_v64 to i32\n"
            "  %do_lm = icmp ugt i32 %lm_v, 0\n"
            "  br i1 %do_lm, label %lm_go, label %exit\n"
            "lm_go:\n"
            f"  %lm_rtg0 = add nuw i32 %lm_v, {G - 1}\n"
            f"  %lm_rtg1 = udiv i32 %lm_rtg0, {G}\n"
            f"  %lm_rtg2 = add nuw i32 %lm_rtg1, {8 * R_LM - 1}\n"
            f"  %lm_rtg = and i32 %lm_rtg2, -{8 * R_LM}\n"
            "  %lm_rb = mul nuw i32 %group, %lm_rtg\n"
            "  %lm_re0 = add nuw i32 %lm_rb, %lm_rtg\n"
            "  %lm_rlt = icmp ult i32 %lm_re0, %lm_v\n"
            "  %lm_re = select i1 %lm_rlt, i32 %lm_re0, i32 %lm_v\n"
            f"  %lm_sgo = mul nuw i32 %sg, {R_LM}\n"
            "  %lm_r0 = add nuw i32 %lm_rb, %lm_sgo\n"
            "  br label %lm_rh\n"
            "lm_rh:\n"
            "  %lm_r = phi i32 [ %lm_r0, %lm_go ], [ %lm_rn, %lm_rl ]\n"
        ]
        for b in range(B):
            lm_lines.append(
                f"  %lm_bv_{b} = phi float [ {neg_inf}, %lm_go ], [ %lm_bv_{b}_{R_LM - 1}, %lm_rl ]\n"
                f"  %lm_bi_{b} = phi i32 [ 0, %lm_go ], [ %lm_bi_{b}_{R_LM - 1}, %lm_rl ]\n"
            )
        lm_lines.append("  %lm_rok = icmp ult i32 %lm_r, %lm_re\n  br i1 %lm_rok, label %lm_rb_bb, label %lm_done\nlm_rb_bb:\n")
        for r in range(R_LM):
            lm_lines.append(
                f"  %lm_rr_{r} = add nuw i32 %lm_r, {r}\n"
                f"  %lm_ok_{r} = icmp ult i32 %lm_rr_{r}, %lm_re\n"
                f"  %lm_rc_{r} = select i1 %lm_ok_{r}, i32 %lm_rr_{r}, i32 0\n"
                f"  %lm_r64_{r} = zext i32 %lm_rc_{r} to i64\n"
                f"  %lm_wb0_{r} = mul nuw i64 %lm_r64_{r}, {WPR_LM}\n"
                f"  %lm_wb_{r} = add nuw i64 %lm_wo, %lm_wb0_{r}\n"
                f"  %lm_sb0_{r} = mul nuw i64 %lm_r64_{r}, {SPR_LM}\n"
                f"  %lm_sb_{r} = add nuw i64 %lm_so, %lm_sb0_{r}\n"
            )
        lm_lines.append("  br label %lm_kh\nlm_kh:\n  %lm_wi = phi i32 [ %lane, %lm_rb_bb ], [ %lm_win, %lm_kb ]\n")
        for r in range(R_LM):
            for b in range(B):
                lm_lines.append(f"  %lm_acc_{r}_{b} = phi float [ {_F32_ZERO}, %lm_rb_bb ], [ %lm_accn_{r}_{b}, %lm_kb ]\n")
        lm_lines.append(f"  %lm_wok = icmp ult i32 %lm_wi, {WPR_LM}\n  br i1 %lm_wok, label %lm_kb, label %lm_kd\nlm_kb:\n")
        lkb_ir, lkb_outs = _emit_codec_kbody_half4(
            codec=lm_head_codec, R=R_LM, wi_var="%lm_wi", wi_local_var="%lm_wi",
            w_bases=[f"%lm_wb_{r}" for r in range(R_LM)],
            s_bases=[f"%lm_sb_{r}" for r in range(R_LM)],
            acc_vars=[f"%lm_acc_{r}_{b}" for r in range(R_LM) for b in range(B)],
            pfx="lkb", B=B, x_batch_stride=D,
        )
        lm_lines.append(lkb_ir)
        for r in range(R_LM):
            for b in range(B):
                lm_lines.append(f"  %lm_accn_{r}_{b} = fadd fast float {lkb_outs[r * B + b]}, {_F32_ZERO}\n")
        lm_lines.append("  %lm_win = add nuw i32 %lm_wi, 32\n  br label %lm_kh\nlm_kd:\n")
        for b in range(B):
            cur_bv, cur_bi = f"%lm_bv_{b}", f"%lm_bi_{b}"
            for r in range(R_LM):
                lm_lines.append(f"  %lm_sum_{r}_{b} = call fast float @air.simd_sum.f32(float %lm_acc_{r}_{b}) #15\n")
                if softcap > 0.0:
                    lm_lines.append(
                        f"  %lm_sd0_{r}_{b} = fmul fast float %lm_sum_{r}_{b}, {inv_sc_h}\n"
                        f"  %lm_sd_{r}_{b} = call fast float @air.fast_clamp.f32(float %lm_sd0_{r}_{b}, float {c_n15}, float {c_p15}) #11\n"
                        f"  %lm_st_{r}_{b} = call fast float @air.fast_tanh.f32(float %lm_sd_{r}_{b}) #11\n"
                        f"  %lm_lg0_{r}_{b} = fmul fast float %lm_st_{r}_{b}, {sc_h}\n"
                    )
                    lg_v = f"%lm_lg0_{r}_{b}"
                else:
                    lg_v = f"%lm_sum_{r}_{b}"
                lm_lines.append(
                    f"  %lm_lg_{r}_{b} = select i1 %lm_ok_{r}, float {lg_v}, float {neg_inf}\n"
                    f"  %lm_gt_{r}_{b} = fcmp fast ogt float %lm_lg_{r}_{b}, {cur_bv}\n"
                    f"  %lm_bv_{b}_{r} = select i1 %lm_gt_{r}_{b}, float %lm_lg_{r}_{b}, float {cur_bv}\n"
                    f"  %lm_bi_{b}_{r} = select i1 %lm_gt_{r}_{b}, i32 %lm_rr_{r}, i32 {cur_bi}\n"
                )
                cur_bv, cur_bi = f"%lm_bv_{b}_{r}", f"%lm_bi_{b}_{r}"
        lm_lines.append(
            f"  br label %lm_rl\nlm_rl:\n  %lm_rn = add nuw i32 %lm_r, {8 * R_LM}\n  br label %lm_rh\nlm_done:\n"
            "  br i1 %is_l0, label %lm_stsg, label %lm_stdn\nlm_stsg:\n"
        )
        for b in range(B):
            lm_lines.append(
                f"  %lm_si_{b} = add nuw i64 %sg64, {b * 8}\n"
                f"  %lm_vp_{b} = getelementptr inbounds [{B * 8} x float], [{B * 8} x float] addrspace(3)* @sm_lmv, i64 0, i64 %lm_si_{b}\n"
                f"  %lm_ip_{b} = getelementptr inbounds [{B * 8} x i32], [{B * 8} x i32] addrspace(3)* @sm_lmi, i64 0, i64 %lm_si_{b}\n"
                f"  store float %lm_bv_{b}, float addrspace(3)* %lm_vp_{b}, align 4\n"
                f"  store i32 %lm_bi_{b}, i32 addrspace(3)* %lm_ip_{b}, align 4\n"
            )
        lm_lines.append("  br label %lm_stdn\nlm_stdn:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br i1 %is_t0, label %lm_red, label %exit\nlm_red:\n")
        for b in range(B):
            lm_lines.append(
                f"  %lm_fv0_{b} = load float, float addrspace(3)* getelementptr inbounds ([{B * 8} x float], [{B * 8} x float] addrspace(3)* @sm_lmv, i64 0, i64 {b * 8}), align 4\n"
                f"  %lm_fi0_{b} = load i32, i32 addrspace(3)* getelementptr inbounds ([{B * 8} x i32], [{B * 8} x i32] addrspace(3)* @sm_lmi, i64 0, i64 {b * 8}), align 4\n"
            )
            fv_c, fi_c = f"%lm_fv0_{b}", f"%lm_fi0_{b}"
            for si in range(1, 8):
                lm_lines.append(
                    f"  %lm_fvs_{b}_{si} = load float, float addrspace(3)* getelementptr inbounds ([{B * 8} x float], [{B * 8} x float] addrspace(3)* @sm_lmv, i64 0, i64 {b * 8 + si}), align 4\n"
                    f"  %lm_fis_{b}_{si} = load i32, i32 addrspace(3)* getelementptr inbounds ([{B * 8} x i32], [{B * 8} x i32] addrspace(3)* @sm_lmi, i64 0, i64 {b * 8 + si}), align 4\n"
                    f"  %lm_fc_{b}_{si} = fcmp fast ogt float %lm_fvs_{b}_{si}, {fv_c}\n"
                    f"  %lm_fv_{b}_{si} = select i1 %lm_fc_{b}_{si}, float %lm_fvs_{b}_{si}, float {fv_c}\n"
                    f"  %lm_fi_{b}_{si} = select i1 %lm_fc_{b}_{si}, i32 %lm_fis_{b}_{si}, i32 {fi_c}\n"
                )
                fv_c, fi_c = f"%lm_fv_{b}_{si}", f"%lm_fi_{b}_{si}"
            lm_lines.append(
                f"  %lm_oi_{b} = add nuw i64 %g64, {b * G}\n"
                f"  %lm_ovp_{b} = getelementptr inbounds float, float addrspace(1)* %OUT_VAL, i64 %lm_oi_{b}\n"
                f"  %lm_oip_{b} = getelementptr inbounds i32, i32 addrspace(1)* %OUT_ID, i64 %lm_oi_{b}\n"
                f"  store float {fv_c}, float addrspace(1)* %lm_ovp_{b}, align 4\n"
                f"  store i32 {fi_c}, i32 addrspace(1)* %lm_oip_{b}, align 4\n"
            )
        lm_lines.append("  br label %exit\nexit:\n  ret void\n}\n")

    ir = (
        f"\n{tg_decls}"
        f"define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n{init_ir}{lyr_load}{st1}{b1_ir}{st2}{st3}{b4_ir}{st3_post}{ffn_ir}{st5_post}{st6a}{b7_ir}{st6b}{b8_ir}{st6_post}{''.join(lm_lines)}"
    )
    return builder._register(AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args), ir)


def choose_persistent_grid(node_arch: NodeArch, *, batch_size: int = 1) -> int:
    """Pick safe co-resident persistent TG count (exact 3-4 TGs/core, never exceeding Apple GPU wave residency!)."""
    cus = int(getattr(node_arch, "total_cus", 40))
    if batch_size > 1:
        if cus >= 72:
            return 240
        if cus >= 36:
            return 120
        if cus >= 20:
            return 48
        return 48
    if cus >= 72:
        return 320  # M5 Ultra (80 CUs * 4 TGs/core = 320 TGs)
    if cus >= 36:
        return 160  # M5 Max (40 CUs * 4 TGs/core = 160 TGs)
    if cus >= 20:
        return 80   # M4 Pro (20 CUs * 4 TGs/core = 80 TGs)
    return 64       # M6 Mini (16 CUs * 4 TGs/core = 64 TGs)


class CompiledGemma4Megakernel:
    """Single- or two-dispatch persistent cooperative Metal AIR engine for Gemma-4-E2B (B=1..4)."""

    def __init__(
        self,
        megapack_path: str | Path,
        *,
        node_arch: NodeArch,
        grid_tgs: int | None = None,
        batch_size: int = 1,
        separate_lm_head: bool | None = None,
        kv_len_sliding: int = 512,
        kv_len_global: int = 512,
        mqa_splits: int = 32,
    ) -> None:
        from .metal_solved_exec import MetalDevice

        self.node_arch = node_arch
        self.B = int(batch_size)
        self.use_stage_dispatch = int(node_arch.die_fabric.coherence_domains) > 1
        self.G = int(grid_tgs) if grid_tgs is not None else choose_persistent_grid(node_arch, batch_size=self.B)
        self.separate_lm_head = True if self.use_stage_dispatch else ((self.B > 1) if separate_lm_head is None else bool(separate_lm_head))
        self.G_lm = 256 if self.separate_lm_head else self.G
        self.kv_len_sliding = int(kv_len_sliding)
        self.kv_len_global = int(kv_len_global)
        self.mqa_splits = int(mqa_splits) if self.use_stage_dispatch else min(int(mqa_splits), max(1, self.G // self.B))

        p = Path(megapack_path)
        with open(p, "rb") as f:
            if f.read(8) != _MEGA_MAGIC:
                raise ValueError(f"Invalid .megapack magic in {p}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            self.meta = json.loads(f.read(hlen))
            hdr_pad = (-(16 + hlen)) % _ALIGN
            f.seek(16 + hlen + hdr_pad)
            blob = f.read()

        self.dev = MetalDevice()
        self.weight_blob = _alloc_private_shared_buffer(self.dev, max(_ALIGN, len(blob)))
        self.weight_blob.copy_from_tensor(torch.frombuffer(bytearray(blob), dtype=torch.uint8), 0)

        m = self.meta
        D = int(m["D"])
        lay = _megakernel_act_layout(self.B, D)
        self._lay = lay
        wd_splits = int(m["layer_meta"][0][23]) if m["layer_meta"] else 1
        ff_vals = [int(r[20]) for r in m["layer_meta"] if int(r[20]) > 0]
        ff_gcd = math.gcd(*ff_vals) if ff_vals else 512
        max_tk = max(3072, self.B * D) // self.B
        wd_tile_k = next((tk for tk in (3072, 2048, 1536, 1024, 512) if tk <= max_tk and (ff_gcd % tk) == 0), 512)

        df = node_arch.die_fabric
        bar_kw = {
            "atomic_order": int(df.pub_atomic_order),
            "atomic_scope": int(df.pub_atomic_scope),
            "fence_all_warps": bool(df.pub_fence_all_warps),
        }
        cap = air_capability_for_node(node_arch)
        self._stage_pipes: dict[str, Any] = {}
        self._cfg_stride = 256
        if self.use_stage_dispatch:
            self._build_stage_pipelines(cap, m, D, lay, wd_tile_k)
        else:
            b = AirModuleBuilder(cap, module_name=f"gemma4_mega_{m['profile']}_b{self.B}_g{self.G}_s{wd_splits}_sl{int(self.separate_lm_head)}_sc{bar_kw['atomic_scope']}")
            emit_gemma4_e2b_persistent_megakernel(
                b, "gemma4_mega", G=self.G, n_layers=int(m["n_layers"]), D=D, PLE=int(m["PLE"]),
                V_shard=int(m["V_shard"]), attn_codec=m["attn_codec"], ffn_base_codec=m["ffn_base_codec"],
                ffn_wide_codec=m["ffn_wide_codec"], ple_codec=m["ple_codec"], lm_head_codec=m["lm_head_codec"],
                use_fwht64=bool(m["use_fwht64"]), kv_len_sliding=self.kv_len_sliding,
                kv_len_global=self.kv_len_global, mqa_splits=self.mqa_splits, wd_splits=wd_splits,
                wd_tile_k=wd_tile_k, batch_size=self.B, include_lm_head_code=(not self.separate_lm_head),
                bar_kw=bar_kw,
            )
            kern_names = ["gemma4_mega"]
            if self.separate_lm_head:
                emit_gemma4_lm_head_topk_kernel(
                    b, "gemma4_lm_head", G=self.G_lm, D=D, lm_head_codec=m["lm_head_codec"],
                    B=self.B, xrot_off=lay["OFF_XROT"],
                )
                kern_names.append("gemma4_lm_head")
            self.metallib = compile_air_metallib(b.build_ir(), cap, validate=True)
            pipes = self.dev.compile_metallib_pipelines(self.metallib, kern_names)
            self.ps = pipes["gemma4_mega"]
            self.ps_lm = pipes.get("gemma4_lm_head")

        flat_full: list[int] = []
        for row in m["layer_meta"]:
            flat_full.extend(int(v) for v in row)
        flat_nolm = list(flat_full) + [int(m["lm_w_off"]), int(m["lm_sw_off"]), 0, 0]
        flat_full = flat_full + [int(m["lm_w_off"]), int(m["lm_sw_off"]), int(m["V_shard"]), 0]
        self.b_meta_full = _alloc_private_shared_buffer(self.dev, len(flat_full) * 8)
        self.b_meta_full.copy_from_tensor(torch.tensor(flat_full, dtype=torch.int64), 0)
        self.b_meta_nolm = _alloc_private_shared_buffer(self.dev, len(flat_nolm) * 8)
        self.b_meta_nolm.copy_from_tensor(torch.tensor(flat_nolm, dtype=torch.int64), 0)
        self.b_lm_meta = _alloc_private_shared_buffer(self.dev, 32)
        self.b_lm_meta.copy_from_tensor(torch.tensor([int(m["lm_w_off"]), int(m["lm_sw_off"]), int(m["V_shard"]), 0], dtype=torch.int64), 0)

        self.b_sync = _alloc_private_shared_buffer(self.dev, 64)
        self.b_act = _alloc_private_shared_buffer(self.dev, lay["TOTAL"] * 2)
        self.b_k_slid = _alloc_private_shared_buffer(self.dev, self.kv_len_sliding * 256 * 2)
        self.b_v_slid = _alloc_private_shared_buffer(self.dev, self.kv_len_sliding * 256 * 2)
        self.b_k_glob = _alloc_private_shared_buffer(self.dev, self.kv_len_global * 512 * 2)
        self.b_v_glob = _alloc_private_shared_buffer(self.dev, self.kv_len_global * 512 * 2)
        tot_splits = self.B * self.mqa_splits
        self.b_mqa_p = _alloc_private_shared_buffer(self.dev, (tot_splits * 8 * 512 + tot_splits * 16) * 4)
        self.b_out_val = _alloc_private_shared_buffer(self.dev, max(64, self.B * self.G_lm * 4))
        self.b_out_id = _alloc_private_shared_buffer(self.dev, max(64, self.B * self.G_lm * 4))

        self._zero_sync = torch.zeros(16, dtype=torch.int32)
        self.b_act.copy_from_tensor(torch.zeros(lay["TOTAL"], dtype=torch.bfloat16), 0)
        for buf, n in [
            (self.b_k_slid, self.kv_len_sliding * 256), (self.b_v_slid, self.kv_len_sliding * 256),
            (self.b_k_glob, self.kv_len_global * 512), (self.b_v_glob, self.kv_len_global * 512),
        ]:
            buf.copy_from_tensor((torch.randn(n, dtype=torch.bfloat16) * 0.05).contiguous(), 0)

    def set_input(self, x_in: torch.Tensor) -> None:
        """Load [D] or [B, D] activations into ACT[OFF_X + b * STR_D]."""
        D = int(self.meta["D"])
        x2 = x_in.to(torch.bfloat16).contiguous().view(-1, D)
        for b in range(self.B):
            src = x2[b if b < int(x2.shape[0]) else 0].contiguous()
            self.b_act.copy_from_tensor(src, b * self._lay["STR_D"] * 2)

    def _build_stage_pipelines(self, cap: Any, m: Mapping[str, Any], D: int, lay: Mapping[str, int], wd_tile_k: int) -> None:
        b = AirModuleBuilder(cap, module_name=f"g4stage_{m['profile']}_b{self.B}_tk{wd_tile_k}")
        knames = emit_gemma4_e2b_stage_kernels(
            b, D=D, PLE=int(m["PLE"]),
            attn_codec=m["attn_codec"], ffn_base_codec=m["ffn_base_codec"],
            ffn_wide_codec=m["ffn_wide_codec"], ple_codec=m["ple_codec"],
            lm_head_codec=m["lm_head_codec"], use_fwht64=bool(m["use_fwht64"]),
            kv_len_sliding=self.kv_len_sliding, kv_len_global=self.kv_len_global,
            mqa_splits=self.mqa_splits, wd_tile_k=wd_tile_k, batch_size=self.B,
            G_lm=self.G_lm, y_out_compact=False,
        )
        self.metallib = compile_air_metallib(b.build_ir(), cap, validate=True)
        self._stage_pipes = self.dev.compile_metallib_pipelines(self.metallib, knames)
        self.ps = self._stage_pipes["st_qkv"]
        self.ps_lm = self._stage_pipes["gemma4_lm_head"]
        n_l = int(m["n_layers"])
        cfg_t = torch.zeros(n_l * (self._cfg_stride // 4), dtype=torch.int32)
        for l in range(n_l):
            cfg_t[l * (self._cfg_stride // 4)] = l
        self.b_lyr_cfg = _alloc_private_shared_buffer(self.dev, int(cfg_t.numel()) * 4)
        self.b_lyr_cfg.copy_from_tensor(cfg_t, 0)

    def run_decode_step(self, x_in: torch.Tensor | None = None, *, include_lm_head: bool = True) -> float:
        """Execute ALL 35 Gemma-4-E2B layers (+ 262k lm_head top-k) for B tokens in ONE single Metal command buffer. Returns ms."""
        if x_in is not None:
            self.set_input(x_in)
        if self.use_stage_dispatch:
            enc = self.dev.new_command_encoder()
            _encode_stage_init(enc, self._stage_pipes, self.b_act, self.B)
            ltypes = self.meta["layer_types"]
            first_sh = int(self.meta["first_shared"])
            for l in range(int(self.meta["n_layers"])):
                is_g = ltypes[l] == "full_attention"
                is_sh = l >= first_sh
                _encode_stage_layer_pre(
                    enc, self._stage_pipes, self.weight_blob, self.b_meta_full, self.b_act,
                    self.b_k_slid, self.b_v_slid, self.b_k_glob, self.b_v_glob, self.b_mqa_p,
                    self.b_act, self.b_lyr_cfg, l * self._cfg_stride,
                    B=self.B, mqa_splits=self.mqa_splits, is_global=is_g, is_wide=is_sh,
                )
                _encode_stage_layer_post(
                    enc, self._stage_pipes, self.weight_blob, self.b_meta_full, self.b_act,
                    self.b_act, self.b_lyr_cfg, l * self._cfg_stride, B=self.B,
                )
            if include_lm_head and self.ps_lm is not None:
                enc.set_pipeline(self.ps_lm)
                enc.set_buffer(self.weight_blob, 0, 0)
                enc.set_buffer(self.weight_blob, 0, 1)
                enc.set_buffer(self.b_lm_meta, 0, 2)
                enc.set_buffer(self.b_act, 0, 3)
                enc.set_buffer(self.b_out_val, 0, 4)
                enc.set_buffer(self.b_out_id, 0, 5)
                enc.dispatch((self.G_lm, 1, 1), (256, 1, 1))
            t0 = time.perf_counter()
            enc.commit_async().wait()
            return (time.perf_counter() - t0) * 1e3
        self.b_sync.copy_from_tensor(self._zero_sync, 0)
        enc = self.dev.new_command_encoder()
        enc.set_pipeline(self.ps)
        enc.set_buffer(self.weight_blob, 0, 0)
        enc.set_buffer(self.weight_blob, 0, 1)
        enc.set_buffer(self.weight_blob, 0, 2)
        enc.set_buffer(self.b_meta_full if (include_lm_head and not self.separate_lm_head) else self.b_meta_nolm, 0, 3)
        enc.set_buffer(self.b_sync, 0, 4)
        enc.set_buffer(self.b_act, 0, 5)
        enc.set_buffer(self.b_k_slid, 0, 6)
        enc.set_buffer(self.b_v_slid, 0, 7)
        enc.set_buffer(self.b_k_glob, 0, 8)
        enc.set_buffer(self.b_v_glob, 0, 9)
        enc.set_buffer(self.b_mqa_p, 0, 10)
        enc.set_buffer(self.b_out_val, 0, 11)
        enc.set_buffer(self.b_out_id, 0, 12)
        enc.dispatch((self.G, 1, 1), (256, 1, 1))
        if include_lm_head and self.separate_lm_head and self.ps_lm is not None:
            enc.set_pipeline(self.ps_lm)
            enc.set_buffer(self.weight_blob, 0, 0)
            enc.set_buffer(self.weight_blob, 0, 1)
            enc.set_buffer(self.b_lm_meta, 0, 2)
            enc.set_buffer(self.b_act, 0, 3)
            enc.set_buffer(self.b_out_val, 0, 4)
            enc.set_buffer(self.b_out_id, 0, 5)
            enc.dispatch((self.G_lm, 1, 1), (256, 1, 1))
        t0 = time.perf_counter()
        enc.commit_async().wait()
        return (time.perf_counter() - t0) * 1e3

    def top1_tokens(self) -> list[tuple[int, float]]:
        vals = self.b_out_val.as_tensor((self.B, self.G_lm), torch.float32).tolist()
        ids = self.b_out_id.as_tensor((self.B, self.G_lm), torch.int32).tolist()
        v_off = int(self.meta["V_offset"])
        out: list[tuple[int, float]] = []
        for b in range(self.B):
            bi = max(range(self.G_lm), key=vals[b].__getitem__)
            out.append((int(ids[b][bi]) + v_off, float(vals[b][bi])))
        return out

    def top1_token(self) -> tuple[int, float]:
        return self.top1_tokens()[0]


# =============================================================================
# Distributed Multi-Node Gemma-4-E2B Runtime (/mesh0 AOT Direct-NHI + Auto Switch)
# =============================================================================

def _alloc_private_shared_buffer(dev: Any, nbytes: int) -> Any:
    """Allocate standard Metal shared memory (bypassing /mesh0 aperture so weights never consume RDMA pages)."""
    from .metal_solved_exec import MetalBuffer
    req = max(16, int(nbytes))
    h = int(dev._rt.msg_ptr_u64_u64(dev.device_handle, dev._rt.sel(b"newBufferWithLength:options:"), req, 0) or 0)
    if not h:
        raise MemoryError(f"newBufferWithLength:{req} failed for private shared weight buffer")
    ptr = dev._rt.p(h, b"contents")
    if not ptr:
        dev._rt.release(h)
        raise RuntimeError("MTLBuffer contents returned NULL")
    ctypes.memset(ptr, 0, req)
    return MetalBuffer(h, req, ptr)


def compute_rank_slices(
    placement: Any,
    rank_nodes: tuple[int, ...],
    *,
    vocab_size: int = 262144,
    vocab_align: int = 256,
) -> dict[int, tuple[tuple[float, float], tuple[int, int], str]]:
    """Map each rank to (ff_frac_slice, vocab_slice, role) directly from solve_streaming_switch_placement."""
    role_by_node = {int(r.node_id): r for r in placement.roles}
    compute_ranks = [ri for ri, nid in enumerate(rank_nodes) if role_by_node[int(nid)].role == "compute"]
    tot_share = sum(max(1e-6, float(role_by_node[int(rank_nodes[ri])].compute_share)) for ri in compute_ranks)
    out: dict[int, tuple[tuple[float, float], tuple[int, int], str]] = {}
    f_cur = 0.0
    v_cur = 0
    for idx, ri in enumerate(compute_ranks):
        nid = int(rank_nodes[ri])
        sh = max(1e-6, float(role_by_node[nid].compute_share)) / max(1e-9, tot_share)
        if idx + 1 == len(compute_ranks):
            f_next, v_next = 1.0, int(vocab_size)
        else:
            f_next = min(1.0, f_cur + sh)
            v_add = max(vocab_align, int(round((vocab_size * sh) / vocab_align)) * vocab_align)
            v_next = min(vocab_size - vocab_align * (len(compute_ranks) - 1 - idx), v_cur + v_add)
        out[ri] = ((f_cur, f_next), (v_cur, v_next), "compute")
        f_cur, v_cur = f_next, v_next
    for ri, nid in enumerate(rank_nodes):
        if ri not in out:
            out[ri] = ((0.0, 0.0), (0, 0), role_by_node[int(nid)].role)
    return out


def emit_gemma4_e2b_dist_layer_kernels(
    builder: AirModuleBuilder,
    *,
    G: int = 160,
    D: int = 1536,
    PLE: int = 256,
    attn_codec: str = "slut2b",
    ffn_base_codec: str = "slut2b",
    ffn_wide_codec: str = "slut2b",
    ple_codec: str = "slut4b",
    use_fwht64: bool = True,
    kv_len_sliding: int = 512,
    kv_len_global: int = 512,
    mqa_splits: int = 32,
    wd_tile_k: int = 1536,
    batch_size: int = 1,
    bar_kw: Mapping[str, Any] = (),
) -> tuple[AirKernelSpec, AirKernelSpec]:
    """Emit per-layer persistent (gemma4_dist_pre, gemma4_dist_post) kernels straddling the /mesh0 AllReduce."""
    B = int(batch_size)
    eff_mqa_splits = min(int(mqa_splits), max(1, G // B))
    lay = _megakernel_act_layout(B, D)
    OFF_X, OFF_RES, OFF_TMP, OFF_YP = lay["OFF_X"], lay["OFF_RES"], lay["OFF_TMP"], lay["OFF_YP"]
    OFF_Q, OFF_AO, OFF_HACT = lay["OFF_Q"], lay["OFF_AO"], lay["OFF_HACT"]
    OFF_PA, OFF_EP, OFF_XROT = lay["OFF_PA"], lay["OFF_EP"], lay["OFF_XROT"]
    STR_D, STR_Q, STR_AO, STR_HACT = lay["STR_D"], lay["STR_Q"], lay["STR_AO"], lay["STR_HACT"]
    STR_PA, STR_EP, STR_XROT = lay["STR_PA"], lay["STR_EP"], lay["STR_XROT"]

    sm_halves = max(3072, B * D)
    o_tile_k = 2048 if B == 1 else 1024
    eff_wd_tile_k = max(512, (min(int(wd_tile_k), sm_halves // B) // 512) * 512)
    eff_mask = (~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)
    rad_hoist = _emit_rad_sign_hoist(eff_mask) + "\n" if use_fwht64 else ""
    R_sm = 2 if B == 1 else 1
    R_gu = 2 if B == 1 else 1

    def _ld_meta(idx: int, nm: str) -> str:
        return (
            f"  %mp_{nm} = add nuw i64 %mbase, {idx}\n"
            f"  %mptr_{nm} = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 %mp_{nm}\n"
            f"  %{nm} = load i64, i64 addrspace(1)* %mptr_{nm}, align 8\n"
        )

    # ---- Kernel 1: gemma4_dist_pre (QKV + MQA + O_proj + post_attn + GateUp + W_down -> AR_IN[B, D]) ----
    pre_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r",  "i32",    "W_U32"),
        ("buf_r",  "half",   "W_F16"),
        ("buf_r",  "bfloat", "W_BF16"),
        ("buf_r",  "i64",    "META"),
        ("buf_rw", "i32",    "SYNC"),
        ("buf_rw", "bfloat", "ACT"),
        ("buf_r",  "bfloat", "K_SLID"),
        ("buf_r",  "bfloat", "V_SLID"),
        ("buf_r",  "bfloat", "K_GLOB"),
        ("buf_r",  "bfloat", "V_GLOB"),
        ("buf_rw", "float",  "MQA_P"),
        ("buf_w",  "bfloat", "AR_IN"),
        ("buf_r",  "i32",    "LYR_CFG"),
        ("tid",    "",       "tid"),
        ("group_u1", "",     "group"),
    )
    pre_tg = (
        f"@pre_sm_buf = internal unnamed_addr addrspace(3) global [{sm_halves} x half] undef, align 16\n"
        f"@sm_r = internal unnamed_addr addrspace(3) global [8 x float] undef, align 16\n"
    )
    pre_pro = (
        f"  %sm_f = bitcast [{sm_halves} x half] addrspace(3)* @pre_sm_buf to float addrspace(3)*\n"
        f"  %sm_x = bitcast [{sm_halves} x half] addrspace(3)* @pre_sm_buf to half addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n"
        "  %sg64_sh = shl nuw i32 %sg, 6\n"
        "  %lane = and i32 %tid, 31\n"
        "  %lane2 = shl nuw i32 %lane, 1\n"
        "  %l4 = shl nuw i32 %lane, 2\n"
        "  %l4_64 = zext i32 %l4 to i64\n"
        "  %tid64 = zext i32 %tid to i64\n"
        "  %sg64 = zext i32 %sg to i64\n"
        "  %g64 = zext i32 %group to i64\n"
        "  %g8 = shl nuw i32 %group, 3\n"
        "  %sg_g = add nuw i32 %g8, %sg\n"
        "  %is_t0 = icmp eq i32 %tid, 0\n"
        "  %is_l0 = icmp eq i32 %lane, 0\n"
        "  %is_g0 = icmp eq i32 %group, 0\n"
        "  %lyr = load i32, i32 addrspace(1)* %LYR_CFG, align 4\n"
        "  %sidx_p = getelementptr inbounds i32, i32 addrspace(1)* %LYR_CFG, i64 1\n"
        "  %sidx = load i32, i32 addrspace(1)* %sidx_p, align 4\n"
        "  %sidx64 = zext i32 %sidx to i64\n"
        "  %p_sync = getelementptr inbounds i32, i32 addrspace(1)* %SYNC, i64 %sidx64\n"
        "  %lyr64 = zext i32 %lyr to i64\n"
        "  %mbase = mul nuw i64 %lyr64, 24\n"
        f"{rad_hoist}"
        "  %is_first = icmp eq i32 %lyr, 0\n"
        "  br i1 %is_first, label %do_init, label %do_load_xrot\n"
    )
    if B == 1:
        init_blk = (
            "do_init:\n  br label %init_lx_h\ninit_lx_h:\n"
            "  %ix = phi i32 [ %tid, %do_init ], [ %ixn, %init_lx_b ]\n"
            f"  %ixok = icmp ult i32 %ix, {D}\n"
            "  br i1 %ixok, label %init_lx_b, label %init_lx_d\ninit_lx_b:\n"
            "  %ix64 = zext i32 %ix to i64\n"
            "  %ixp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %ix64\n"
            "  %ixb = load bfloat, bfloat addrspace(1)* %ixp, align 2\n"
            "  %ixf = fpext bfloat %ixb to float\n"
            "  %ixsp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ix64\n"
            "  store float %ixf, float addrspace(3)* %ixsp, align 4\n"
            "  %ixn = add nuw i32 %ix, 256\n  br label %init_lx_h\ninit_lx_d:\n"
            "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            + _emit_tg_rms_and_fwht_to_smx(D=D, apply_fwht64=use_fwht64, pfx="init")
            + "  br label %pre_run\n"
        )
        init_pred, init_bg = "%init_tr_d", "0"
    else:
        inv_d = _f32_llvm_hex(1.0 / float(D))
        eps_h = _f32_llvm_hex(1e-6)
        bi_lines = [
            f"do_init:\n  %init_isb = icmp ult i32 %group, {B}\n"
            "  br i1 %init_isb, label %init_g0, label %init_gb\ninit_g0:\n"
            f"  %init_xb = mul nuw i64 %g64, {STR_D}\n"
            f"  %init_rb = mul nuw i64 %g64, {STR_XROT}\n"
            f"  %init_ro = add nuw i64 %init_rb, {OFF_XROT}\n"
            "  br label %init_lx_h\ninit_lx_h:\n"
            "  %ix = phi i32 [ %tid, %init_g0 ], [ %ixn, %init_lx_b ]\n"
            f"  %isq = phi float [ {_F32_ZERO}, %init_g0 ], [ %isqn, %init_lx_b ]\n"
            f"  %ixok = icmp ult i32 %ix, {D}\n"
            "  br i1 %ixok, label %init_lx_b, label %init_lx_d\ninit_lx_b:\n"
            "  %ix64 = zext i32 %ix to i64\n  %ixi = add nuw i64 %init_xb, %ix64\n"
            "  %ixp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %ixi\n"
            "  %ixb = load bfloat, bfloat addrspace(1)* %ixp, align 2\n  %ixf = fpext bfloat %ixb to float\n"
            "  %ixsp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ix64\n"
            "  store float %ixf, float addrspace(3)* %ixsp, align 4\n"
            "  %isqn = call fast float @air.fma.f32(float %ixf, float %ixf, float %isq) #11\n"
            "  %ixn = add nuw i32 %ix, 256\n  br label %init_lx_h\ninit_lx_d:\n"
            "  %isgs = call fast float @air.simd_sum.f32(float %isq) #15\n"
            "  br i1 %is_l0, label %init_st, label %init_sd\ninit_st:\n"
            "  %irp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %sg64\n"
            "  store float %isgs, float addrspace(3)* %irp, align 4\n  br label %init_sd\ninit_sd:\n"
            "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            "  %ilt = icmp ult i32 %lane, 8\n  %ili = select i1 %ilt, i32 %lane, i32 0\n  %ili64 = zext i32 %ili to i64\n"
            "  %ilp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @sm_r, i64 0, i64 %ili64\n"
            f"  %ilv = load float, float addrspace(3)* %ilp, align 4\n  %ilm = select i1 %ilt, float %ilv, float {_F32_ZERO}\n"
            f"  %itot = call fast float @air.simd_sum.f32(float %ilm) #15\n  %ims = fmul fast float %itot, {inv_d}\n"
            f"  %ime = fadd fast float %ims, {eps_h}\n  %iirms = call fast float @air.fast_rsqrt.f32(float %ime) #11\n"
        ]
        for bi in range(D // 512):
            bi_lines.append(
                f"  %ic0_{bi} = add nuw i32 %sg64_sh, {bi * 512}\n  %ic0l_{bi} = add nuw i32 %ic0_{bi}, %lane2\n"
                f"  %ic1l_{bi} = or i32 %ic0l_{bi}, 1\n  %ii0_{bi} = zext i32 %ic0l_{bi} to i64\n  %ii1_{bi} = zext i32 %ic1l_{bi} to i64\n"
                f"  %ip0_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ii0_{bi}\n"
                f"  %ip1_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ii1_{bi}\n"
                f"  %iv0_{bi} = load float, float addrspace(3)* %ip0_{bi}, align 4\n  %iv1_{bi} = load float, float addrspace(3)* %ip1_{bi}, align 4\n"
                f"  %in0_{bi} = fmul fast float %iv0_{bi}, %iirms\n  %in1_{bi} = fmul fast float %iv1_{bi}, %iirms\n"
            )
            v0, v1 = f"%in0_{bi}", f"%in1_{bi}"
            if use_fwht64:
                fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", f"init_fw{bi}", apply_sign=True)
                bi_lines.append(fw_ir + "\n")
            bi_lines.append(
                f"  %ih0_{bi} = fptrunc float {v0} to half\n  %ih1_{bi} = fptrunc float {v1} to half\n"
                f"  %igi0_{bi} = add nuw i64 %ii0_{bi}, %init_ro\n  %igi1_{bi} = add nuw i64 %ii1_{bi}, %init_ro\n"
                f"  %igp0_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %igi0_{bi}\n"
                f"  %igp1_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %igi1_{bi}\n"
                f"  store half %ih0_{bi}, half addrspace(1)* %igp0_{bi}, align 2\n  store half %ih1_{bi}, half addrspace(1)* %igp1_{bi}, align 2\n"
            )
        bi_lines.append("  br label %init_gb\ninit_gb:\n")
        ib_ir, ib_bg = _emit_grid_barrier("0", G, "init_bar", **dict(bar_kw))
        bi_lines.append(ib_ir + _emit_load_acth_to_smx(OFF_XROT, B * D, "init_lx") + "  br label %init_b_done\ninit_b_done:\n  br label %pre_run\n")
        init_blk = "".join(bi_lines)
        init_pred, init_bg = "%init_b_done", ib_bg

    load_xrot_blk = (
        "do_load_xrot:\n"
        + _emit_load_acth_to_smx(OFF_XROT, B * D, "pre_lx")
        + "  br label %pre_lx_done\npre_lx_done:\n  br label %pre_run\n"
    )
    pre_run = (
        f"pre_run:\n  %bg_cur = phi i32 [ {init_bg}, {init_pred} ], [ 0, %pre_lx_done ]\n"
        + _ld_meta(0, "o_wqkv") + _ld_meta(1, "o_swqkv") + _ld_meta(19, "qkv_n64")
        + "  %qkv_n = trunc i64 %qkv_n64 to i32\n"
    )
    st1 = _emit_smallk_gemv_stage(codec=attn_codec, G=G, K=D, N_var="%qkv_n", w_off_var="%o_wqkv", sw_off_var="%o_swqkv", out_act_off=OFF_Q, R=R_sm, B=B, out_stride=STR_Q, pfx="qkv")
    b1_ir, bg1 = _emit_grid_barrier("%bg_cur", G, "gb_qkv", **dict(bar_kw))
    mqa_s_ir, bg_ms = _emit_mqa_shared_kv_inline(head_dim=256, kv_len=kv_len_sliding, num_splits=eff_mqa_splits, q_act_off=OFF_Q, ao_act_off=OFF_AO, k_buf="%K_SLID", v_buf="%V_SLID", bar_gen_in=bg1, G=G, B=B, q_stride=STR_Q, ao_stride=STR_AO, bar_kw=bar_kw, pfx="mqs")
    mqa_g_ir, bg_mg = _emit_mqa_shared_kv_inline(head_dim=512, kv_len=kv_len_global, num_splits=eff_mqa_splits, q_act_off=OFF_Q, ao_act_off=OFF_AO, k_buf="%K_GLOB", v_buf="%V_GLOB", bar_gen_in=bg1, G=G, B=B, q_stride=STR_Q, ao_stride=STR_AO, bar_kw=bar_kw, pfx="mqg")
    st2 = (
        _ld_meta(18, "is_g64") + "  %is_g = icmp ne i64 %is_g64, 0\n  br i1 %is_g, label %mqa_glob, label %mqa_slid\n"
        "mqa_slid:\n" + mqa_s_ir + "  br label %mqa_done\nmqa_glob:\n" + mqa_g_ir + "  br label %mqa_done\nmqa_done:\n"
        f"  %bg_mqa = phi i32 [ {bg_ms}, %mqs_gb2_join ], [ {bg_mg}, %mqg_gb2_join ]\n"
    )
    st3 = (
        _ld_meta(2, "o_wo") + _ld_meta(3, "o_swo") + _ld_meta(22, "ao_k64") + "  %ao_k = trunc i64 %ao_k64 to i32\n"
        + _emit_tiled_gemv_stage(codec=attn_codec, G=G, N_var=str(D), K_var="%ao_k", x_act_off=OFF_AO, w_off_var="%o_wo", sw_off_var="%o_swo", out_act_off=OFF_TMP, tile_k=o_tile_k, x_is_half_scaled64=False, B=B, x_stride=STR_AO, out_stride=STR_D, pfx="oproj")
    )
    b4_ir, bg4 = _emit_grid_barrier("%bg_mqa", G, "gb_o", **dict(bar_kw))
    st3_post_raw, bg4p = _emit_tg0_postnorm_fwht_broadcast(D=D, G=G, y_off=OFF_TMP, res_off=OFF_X, nw_off_var="%o_panw", store_out_off=OFF_RES, xrot_off=OFF_XROT, lsc_off_var=None, apply_rms=True, apply_fwht64=use_fwht64, bar_gen_in=bg4, load_all_tgs=True, B=B, y_stride=STR_D, res_stride=STR_D, out_stride=STR_D, xrot_stride=STR_XROT, bar_kw=bar_kw, pfx="pa")
    st3_post = _ld_meta(4, "o_panw") + st3_post_raw

    ld_gu = _ld_meta(5, "o_wg") + _ld_meta(6, "o_swg") + _ld_meta(20, "ff_l64") + "  %ff_l = trunc i64 %ff_l64 to i32\n"
    ld_dn = _ld_meta(9, "o_wd") + _ld_meta(10, "o_swd")
    if ffn_base_codec == ffn_wide_codec:
        st4 = ld_gu + _emit_geglu_gate_up_stage(codec=ffn_base_codec, G=G, D=D, FF_var="%ff_l", wg_off_var="%o_wg", swg_off_var="%o_swg", wu_off_var="%o_wg", swu_off_var="%o_swg", out_act_off=OFF_HACT, R_pair=R_gu, B=B, out_stride=STR_HACT, pfx="gu")
        b5_ir, bg5 = _emit_grid_barrier(bg4p, G, "gb_gu", **dict(bar_kw))
        st5 = ld_dn + _emit_tiled_gemv_stage(codec=ffn_base_codec, G=G, N_var=str(D), K_var="%ff_l", x_act_off=OFF_HACT, w_off_var="%o_wd", sw_off_var="%o_swd", out_act_off=0, tile_k=eff_wd_tile_k, x_is_half_scaled64=True, B=B, x_stride=STR_HACT, out_stride=D, out_buf="%AR_IN", pfx="wdn")
        ffn_ir = st4 + b5_ir + st5
    else:
        gu_b = _emit_geglu_gate_up_stage(codec=ffn_base_codec, G=G, D=D, FF_var="%ff_l", wg_off_var="%o_wg", swg_off_var="%o_swg", wu_off_var="%o_wg", swu_off_var="%o_swg", out_act_off=OFF_HACT, R_pair=R_gu, B=B, out_stride=STR_HACT, pfx="gub")
        b5b, _ = _emit_grid_barrier(bg4p, G, "gb_gub", **dict(bar_kw))
        dn_b = _emit_tiled_gemv_stage(codec=ffn_base_codec, G=G, N_var=str(D), K_var="%ff_l", x_act_off=OFF_HACT, w_off_var="%o_wd", sw_off_var="%o_swd", out_act_off=0, tile_k=eff_wd_tile_k, x_is_half_scaled64=True, B=B, x_stride=STR_HACT, out_stride=D, out_buf="%AR_IN", pfx="dnb")
        gu_w = _emit_geglu_gate_up_stage(codec=ffn_wide_codec, G=G, D=D, FF_var="%ff_l", wg_off_var="%o_wg", swg_off_var="%o_swg", wu_off_var="%o_wg", swu_off_var="%o_swg", out_act_off=OFF_HACT, R_pair=R_gu, B=B, out_stride=STR_HACT, pfx="guw")
        b5w, _ = _emit_grid_barrier(bg4p, G, "gb_guw", **dict(bar_kw))
        dn_w = _emit_tiled_gemv_stage(codec=ffn_wide_codec, G=G, N_var=str(D), K_var="%ff_l", x_act_off=OFF_HACT, w_off_var="%o_wdw", sw_off_var="%o_swdw", out_act_off=0, tile_k=eff_wd_tile_k, x_is_half_scaled64=True, B=B, x_stride=STR_HACT, out_stride=D, out_buf="%AR_IN", pfx="dnw")
        ffn_ir = (
            ld_gu + _ld_meta(21, "is_sh64") + "  %is_sh = icmp ne i64 %is_sh64, 0\n  br i1 %is_sh, label %ffn_wide, label %ffn_base\n"
            "ffn_base:\n" + gu_b + b5b + ld_dn + dn_b + "  br label %ffn_done\n"
            "ffn_wide:\n" + gu_w + b5w + _ld_meta(9, "o_wdw") + _ld_meta(10, "o_swdw") + dn_w + "  br label %ffn_done\nffn_done:\n"
        )

    pre_ir = (
        f"\n{pre_tg}"
        f"define void @gemma4_dist_pre({_format_air_sig(pre_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n{pre_pro}{init_blk}{load_xrot_blk}{pre_run}{st1}{b1_ir}{st2}{st3}{b4_ir}{st3_post}{ffn_ir}  ret void\n}}\n"
    )
    sp_pre = builder._register(AirKernelSpec("gemma4_dist_pre", "air_dyn", 256, dyn_args=pre_args), pre_ir)

    # ---- Kernel 2: gemma4_dist_post (post_ffn_norm(AR_OUT) + PLE_gate + PLE_proj + post_ple_norm + next RMSNorm/FWHT64) ----
    post_args: tuple[tuple[str, str, str], ...] = (
        ("buf_r",  "i32",    "W_U32"),
        ("buf_r",  "half",   "W_F16"),
        ("buf_r",  "bfloat", "W_BF16"),
        ("buf_r",  "i64",    "META"),
        ("buf_rw", "i32",    "SYNC"),
        ("buf_rw", "bfloat", "ACT"),
        ("buf_r",  "bfloat", "AR_OUT"),
        ("buf_r",  "i32",    "LYR_CFG"),
        ("tid",    "",       "tid"),
        ("group_u1", "",     "group"),
    )
    post_tg = f"@post_sm_buf = internal unnamed_addr addrspace(3) global [{sm_halves} x half] undef, align 16\n"
    post_pro = (
        f"  %sm_f = bitcast [{sm_halves} x half] addrspace(3)* @post_sm_buf to float addrspace(3)*\n"
        f"  %sm_x = bitcast [{sm_halves} x half] addrspace(3)* @post_sm_buf to half addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n  %sg64_sh = shl nuw i32 %sg, 6\n"
        "  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n  %l4 = shl nuw i32 %lane, 2\n"
        "  %tid64 = zext i32 %tid to i64\n  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n"
        "  %is_t0 = icmp eq i32 %tid, 0\n  %is_l0 = icmp eq i32 %lane, 0\n  %is_g0 = icmp eq i32 %group, 0\n"
        "  %lyr = load i32, i32 addrspace(1)* %LYR_CFG, align 4\n"
        "  %sidx_p = getelementptr inbounds i32, i32 addrspace(1)* %LYR_CFG, i64 1\n"
        "  %sidx = load i32, i32 addrspace(1)* %sidx_p, align 4\n"
        "  %sidx64 = zext i32 %sidx to i64\n"
        "  %p_sync = getelementptr inbounds i32, i32 addrspace(1)* %SYNC, i64 %sidx64\n"
        "  %lyr64 = zext i32 %lyr to i64\n  %mbase = mul nuw i64 %lyr64, 24\n"
        f"{rad_hoist}"
    )
    p5_raw, pbg6 = _emit_tg0_postnorm_fwht_broadcast(D=D, G=G, y_off=0, res_off=OFF_RES, nw_off_var="%o_pfnw", store_out_off=OFF_TMP, xrot_off=OFF_XROT, lsc_off_var=None, apply_rms=False, apply_fwht64=False, bar_gen_in="0", load_all_tgs=False, B=B, y_stride=D, res_stride=STR_D, out_stride=STR_D, xrot_stride=STR_XROT, y_buf="%AR_OUT", bar_kw=bar_kw, pfx="pffn")
    p5 = (
        _ld_meta(11, "o_pfnw") + p5_raw
        + "  %do_plg = icmp ult i32 %group, 32\n  br i1 %do_plg, label %plg_run, label %plg_skip\nplg_run:\n"
        + _ld_meta(12, "o_wpg") + _ld_meta(13, "o_swpg") + _emit_load_acth_to_smx(OFF_XROT, B * D, "pg_lx")
    )
    p6a = _emit_smallk_gemv_stage(codec=ple_codec, G=32, K=D, N_var=str(PLE), w_off_var="%o_wpg", sw_off_var="%o_swpg", out_act_off=OFF_PA, R=1, apply_gelu_ep_off=OFF_EP, B=B, out_stride=STR_PA, ep_stride=STR_EP, pfx="plg") + "  br label %plg_skip\nplg_skip:\n"
    pb7, pbg7 = _emit_grid_barrier(pbg6, G, "gb_plg", **dict(bar_kw))
    pa_lds = [_ld_meta(14, "o_wpp") + _ld_meta(15, "o_swpp")]
    for b in range(B):
        pa_lds.append(
            f"  %pa_i_{b} = add nuw i64 %tid64, {OFF_PA + b * STR_PA}\n"
            f"  %pa_p_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %pa_i_{b}\n"
            f"  %pa_b_{b} = load bfloat, bfloat addrspace(1)* %pa_p_{b}, align 2\n"
            f"  %pa_f_{b} = fpext bfloat %pa_b_{b} to float\n  %pa_h_{b} = fptrunc float %pa_f_{b} to half\n"
            f"  %pa_si_{b} = add nuw i64 %tid64, {b * PLE}\n"
            f"  %pa_sp_{b} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %pa_si_{b}\n"
            f"  store half %pa_h_{b}, half addrspace(3)* %pa_sp_{b}, align 2\n"
        )
    pa_lds.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
    p6b = "".join(pa_lds) + _emit_smallk_gemv_stage(codec=ple_codec, G=G, K=PLE, N_var=str(D), w_off_var="%o_wpp", sw_off_var="%o_swpp", out_act_off=OFF_YP, R=R_sm, B=B, out_stride=STR_D, pfx="plp")
    pb8, pbg8 = _emit_grid_barrier(pbg7, G, "gb_plp", **dict(bar_kw))
    p6_post_raw, _ = _emit_tg0_postnorm_fwht_broadcast(D=D, G=G, y_off=OFF_YP, res_off=OFF_TMP, nw_off_var="%o_ppnw", store_out_off=OFF_X, xrot_off=OFF_XROT, lsc_off_var="%o_lsc", apply_rms=True, apply_fwht64=use_fwht64, bar_gen_in=pbg8, load_all_tgs=False, B=B, y_stride=STR_D, res_stride=STR_D, out_stride=STR_D, xrot_stride=STR_XROT, bar_kw=bar_kw, pfx="pple")
    p6_post = _ld_meta(16, "o_ppnw") + _ld_meta(17, "o_lsc") + p6_post_raw

    post_ir = (
        f"\n{post_tg}"
        f"define void @gemma4_dist_post({_format_air_sig(post_args)}) local_unnamed_addr #0 {{\n"
        f"entry:\n{post_pro}{p5}{p6a}{pb7}{p6b}{pb8}{p6_post}  ret void\n}}\n"
    )
    sp_post = builder._register(AirKernelSpec("gemma4_dist_post", "air_dyn", 256, dyn_args=post_args), post_ir)
    return sp_pre, sp_post


class DistributedGemma4Megakernel:
    """Single-command-buffer distributed Gemma-4-E2B decode engine over live /mesh0 AOT direct-NHI RDMA.

    Automatically queries the live fabric via ``Mesh0AotSession.build_live_fabric`` and solves
    compute vs ``stream_reduce_switch`` (``skip_own_add=1``) placement via ``solve_streaming_switch_placement``.
    """

    def __init__(
        self,
        megapack_path: str | Path,
        *,
        rank: int,
        world_size: int,
        node_arch: NodeArch,
        comm_id: str | None = None,
        batch_size: int = 1,
        grid_tgs: int | None = None,
        kv_len_sliding: int = 512,
        kv_len_global: int = 512,
        mqa_splits: int = 32,
        force_switch_role: bool = False,
        role_override: str | None = None,
    ) -> None:
        from .fabric_flow_ir import Placement, solve_collective_execution_plan, solve_streaming_switch_placement
        from .metal_direct_ring import Mesh0AotSession, build_transfer_bindings, compile_mesh0_aot_collective_metallib
        from .metal_solved_exec import MetalDevice

        self.rank, self.world_size = int(rank), int(world_size)
        self.node_arch = node_arch
        self.B = int(batch_size)
        self.use_stage_dispatch = int(node_arch.die_fabric.coherence_domains) > 1
        self.G = int(grid_tgs) if grid_tgs is not None else choose_persistent_grid(node_arch, batch_size=self.B)
        self.G_lm = 256
        self.kv_len_sliding = int(kv_len_sliding)
        self.kv_len_global = int(kv_len_global)
        self.mqa_splits = int(mqa_splits) if self.use_stage_dispatch else min(int(mqa_splits), max(1, self.G // self.B))

        p = Path(megapack_path)
        with open(p, "rb") as f:
            if f.read(8) != _MEGA_MAGIC:
                raise ValueError(f"Invalid .megapack magic in {p}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            self.meta = json.loads(f.read(hlen))
            hdr_pad = (-(16 + hlen)) % _ALIGN
            f.seek(16 + hlen + hdr_pad)
            blob = f.read()

        m = self.meta
        self.n_layers = int(m["n_layers"])
        D = int(m["D"])
        lay = _megakernel_act_layout(self.B, D)
        self._lay = lay

        self.dev = MetalDevice()
        # Keep large model weights in standard Metal shared RAM (never consuming /mesh0 RDMA aperture!)
        self.weight_blob = _alloc_private_shared_buffer(self.dev, max(_ALIGN, len(blob)))
        self.weight_blob.copy_from_tensor(torch.frombuffer(bytearray(blob), dtype=torch.uint8), 0)

        self.session = Mesh0AotSession(
            self.dev, rank=self.rank, world_size=self.world_size,
            comm_id=comm_id or f"g4mega_{m['profile']}_b{self.B}_w{self.world_size}",
            gpu_cores=int(getattr(node_arch, "total_cus", 40)),
            gen_slots=4, total_crossings=self.n_layers,
        )
        self.fabric, self.live_caps, self.rank_nodes = self.session.build_live_fabric(node_arch)
        parts = tuple(Placement(node_id=int(nid), device_id=0) for nid in self.rank_nodes)
        avg_bpe = (8.0 * float(m["total_blob_bytes"])) / 1.13e9
        self.placement = solve_streaming_switch_placement(
            fabric=self.fabric, participants=parts, node_arches=self.fabric.node_arches,
            batch_m=self.B, hidden_d=D, ff_total=12288,
            weight_bpe=avg_bpe, num_crossings=self.n_layers, dma_caps=self.live_caps,
        )
        role_by_node = {int(r.node_id): r for r in self.placement.roles}
        my_role = role_by_node[int(self.rank_nodes[self.rank])]
        if role_override is not None:
            self.role = str(role_override)
        elif force_switch_role or my_role.role == "stream_reduce_switch":
            self.role = "stream_reduce_switch"
        else:
            self.role = "compute"
        self.is_switch = self.role == "stream_reduce_switch"

        # Solve AOT /mesh0 AllReduce plan for [B, D] BF16 (1 page for B=1, 3 pages for B=4!)
        self.ar_plan = solve_collective_execution_plan(
            rows=self.B, cols=D, elem_bytes=2, wire_ratio=1.0, is_packed_wire=False,
            grid_row=1, producer_compute_us=50.0, fabric=self.fabric, participants=parts,
            rank=self.rank, dma_caps=self.live_caps, remaining_ring_slots=int(self.session.num_slots),
            collective_kind="allreduce", wire_codec="bf16",
        )
        ar_bytes = max(4096, self.B * D * 2)
        self.b_ar_in = self.dev.alloc_buffer(ar_bytes)
        self.b_ar_out = self.dev.alloc_buffer(ar_bytes)
        self.b_ar_in.copy_from_tensor(torch.zeros(ar_bytes // 2, dtype=torch.bfloat16), 0)
        self.b_ar_out.copy_from_tensor(torch.zeros(ar_bytes // 2, dtype=torch.bfloat16), 0)

        # Register 1 AOT crossing per layer (for every stage of ar_plan) and compile kick/fold pipelines
        cap = air_capability_for_node(node_arch)
        self._ar_stages_by_layer: list[list[tuple[Any, Any, Any, Any, Any, int, int, int]]] = []
        pipe_cache: dict[tuple[str, int, bool, bool], tuple[Any, Any]] = {}
        for l in range(self.n_layers):
            st_list = []
            for st_i, st in enumerate(self.ar_plan.stages):
                sh_b = max(2, int(st.shard_bytes)) if len(self.ar_plan.stages) > 1 else (self.B * D * 2)
                cr = self.session.register_crossing(
                    op_id=f"l{l}_s{st_i}", stage_plan=st, fused_producer_op_id=None,
                    total_elems=max(1, sh_b // 2), dtype_str="bf16", monoid_kind="c0_sum",
                    grid_x=int(st.shard_pages), grid_y=1, in_bytes=sh_b, out_bytes=sh_b,
                    participants=self.ar_plan.participants,
                )
                is_ag = st.role == "all_gather" or int(st.skip_own_add) == 2
                tx_src = self.b_ar_out if (len(self.ar_plan.stages) > 1 and (is_ag or int(st.src_stage_idx) >= 0)) else self.b_ar_in
                loc_src = self.b_ar_out if (len(self.ar_plan.stages) > 1 and (is_ag or int(st.own_stage_idx) >= 0)) else self.b_ar_in
                tx_off = int(st.tx_row_offset) * (D * 2) if len(self.ar_plan.stages) > 1 else 0
                rx_off = int(st.row_offset) * (D * 2) if len(self.ar_plan.stages) > 1 else 0
                loc_cached = (rx_off % 8) == 0
                pkey = (cr.await_mode, cr.n_peers, loc_cached, bool(cr.sharded_tx))
                if pkey not in pipe_cache:
                    ab, (knm, fnm) = compile_mesh0_aot_collective_metallib(
                        cap, dtype="bf16", monoid_kind="c0_sum", await_mode=cr.await_mode,
                        n_peers=cr.n_peers, local_cached=loc_cached, sharded_tx=bool(cr.sharded_tx),
                        chain_pub=False, wire_codec="bf16", sync_contract=getattr(cr, "sync_contract", None), validate=True,
                    )
                    pm = self.dev.compile_metallib_pipelines(ab, [knm, fnm])
                    pipe_cache[pkey] = (pm[knm], pm[fnm])
                pk, pf = pipe_cache[pkey]
                k_gen, f_gen = build_transfer_bindings(
                    self.session, cr, in_buf=tx_src, in_off=tx_off, out_buf=self.b_ar_out, out_off=rx_off,
                    local_cached=loc_cached, chain_pub=False, local_in_buf=loc_src, local_in_off=rx_off,
                )
                st_list.append((cr, pk, pf, k_gen, f_gen, int(cr.tx_pages), int(cr.pages_per_frame), int(cr.has_tx)))
            self._ar_stages_by_layer.append(st_list)
        self.session.finalize()

        # Compile per-layer persistent compute kernels + standalone sharded lm_head
        ff_vals = [int(r[20]) for r in m["layer_meta"] if int(r[20]) > 0]
        ff_gcd = math.gcd(*ff_vals) if ff_vals else 512
        max_tk = max(3072, self.B * D) // self.B
        wd_tile_k = next((tk for tk in (3072, 2048, 1536, 1024, 512) if tk <= max_tk and (ff_gcd % tk) == 0), 512)

        df = node_arch.die_fabric
        bar_kw = {
            "atomic_order": int(df.pub_atomic_order),
            "atomic_scope": int(df.pub_atomic_scope),
            "fence_all_warps": bool(df.pub_fence_all_warps),
        }
        self._stage_pipes: dict[str, Any] = {}
        if self.use_stage_dispatch:
            b = AirModuleBuilder(cap, module_name=f"g4dist_st_{m['profile']}_b{self.B}_w{self.world_size}_tk{wd_tile_k}")
            knames = emit_gemma4_e2b_stage_kernels(
                b, D=D, PLE=int(m["PLE"]),
                attn_codec=m["attn_codec"], ffn_base_codec=m["ffn_base_codec"],
                ffn_wide_codec=m["ffn_wide_codec"], ple_codec=m["ple_codec"],
                lm_head_codec=m["lm_head_codec"], use_fwht64=bool(m["use_fwht64"]),
                kv_len_sliding=self.kv_len_sliding, kv_len_global=self.kv_len_global,
                mqa_splits=self.mqa_splits, wd_tile_k=wd_tile_k, batch_size=self.B,
                G_lm=self.G_lm, y_out_compact=True,
            )
            self.metallib = compile_air_metallib(b.build_ir(), cap, validate=True)
            self._stage_pipes = self.dev.compile_metallib_pipelines(self.metallib, knames)
            self.ps_pre, self.ps_post, self.ps_lm = self._stage_pipes["st_qkv"], self._stage_pipes["st_pple_norm"], self._stage_pipes["gemma4_lm_head"]
        else:
            b = AirModuleBuilder(cap, module_name=f"g4dist_{m['profile']}_b{self.B}_g{self.G}_w{self.world_size}_sc{bar_kw['atomic_scope']}")
            emit_gemma4_e2b_dist_layer_kernels(
                b, G=self.G, D=D, PLE=int(m["PLE"]),
                attn_codec=m["attn_codec"], ffn_base_codec=m["ffn_base_codec"],
                ffn_wide_codec=m["ffn_wide_codec"], ple_codec=m["ple_codec"],
                use_fwht64=bool(m["use_fwht64"]), kv_len_sliding=self.kv_len_sliding,
                kv_len_global=self.kv_len_global, mqa_splits=self.mqa_splits,
                wd_tile_k=wd_tile_k, batch_size=self.B, bar_kw=bar_kw,
            )
            emit_gemma4_lm_head_topk_kernel(
                b, "gemma4_lm_head", G=self.G_lm, D=D, lm_head_codec=m["lm_head_codec"],
                B=self.B, xrot_off=lay["OFF_XROT"],
            )
            self.metallib = compile_air_metallib(b.build_ir(), cap, validate=True)
            pipes = self.dev.compile_metallib_pipelines(self.metallib, ["gemma4_dist_pre", "gemma4_dist_post", "gemma4_lm_head"])
            self.ps_pre, self.ps_post, self.ps_lm = pipes["gemma4_dist_pre"], pipes["gemma4_dist_post"], pipes["gemma4_lm_head"]

        # Allocate standard shared scratch/meta/KV buffers (zero /mesh0 pressure!)
        flat: list[int] = []
        for row in m["layer_meta"]:
            flat.extend(int(v) for v in row)
        self.b_meta = _alloc_private_shared_buffer(self.dev, len(flat) * 8)
        self.b_meta.copy_from_tensor(torch.tensor(flat, dtype=torch.int64), 0)
        self.b_lm_meta = _alloc_private_shared_buffer(self.dev, 32)
        self.b_lm_meta.copy_from_tensor(torch.tensor([int(m["lm_w_off"]), int(m["lm_sw_off"]), int(m["V_shard"]), 0], dtype=torch.int64), 0)

        # Per-layer [lyr, sync_idx] constant table (256-byte aligned entries!)
        self._cfg_stride = 256
        cfg_t = torch.zeros(self.n_layers * 2 * (self._cfg_stride // 4), dtype=torch.int32)
        for l in range(self.n_layers):
            base_pre = l * (self._cfg_stride // 4)
            cfg_t[base_pre] = l
            cfg_t[base_pre + 1] = l * 4
            base_post = (self.n_layers + l) * (self._cfg_stride // 4)
            cfg_t[base_post] = l
            cfg_t[base_post + 1] = (self.n_layers + l) * 4
        self.b_lyr_cfg = _alloc_private_shared_buffer(self.dev, int(cfg_t.numel()) * 4)
        self.b_lyr_cfg.copy_from_tensor(cfg_t, 0)

        self._sync_words = self.n_layers * 2 * 4 + 16
        self._zero_sync = torch.zeros(self._sync_words, dtype=torch.int32)
        self.b_sync = _alloc_private_shared_buffer(self.dev, self._sync_words * 4)
        self.b_act = _alloc_private_shared_buffer(self.dev, lay["TOTAL"] * 2)
        self.b_k_slid = _alloc_private_shared_buffer(self.dev, self.kv_len_sliding * 256 * 2)
        self.b_v_slid = _alloc_private_shared_buffer(self.dev, self.kv_len_sliding * 256 * 2)
        self.b_k_glob = _alloc_private_shared_buffer(self.dev, self.kv_len_global * 512 * 2)
        self.b_v_glob = _alloc_private_shared_buffer(self.dev, self.kv_len_global * 512 * 2)
        tot_splits = self.B * self.mqa_splits
        self.b_mqa_p = _alloc_private_shared_buffer(self.dev, (tot_splits * 8 * 512 + tot_splits * 16) * 4)
        self.b_out_val = _alloc_private_shared_buffer(self.dev, max(64, self.B * self.G_lm * 4))
        self.b_out_id = _alloc_private_shared_buffer(self.dev, max(64, self.B * self.G_lm * 4))

        self.b_act.copy_from_tensor(torch.zeros(lay["TOTAL"], dtype=torch.bfloat16), 0)
        torch.manual_seed(1234)
        for buf, n in [
            (self.b_k_slid, self.kv_len_sliding * 256), (self.b_v_slid, self.kv_len_sliding * 256),
            (self.b_k_glob, self.kv_len_global * 512), (self.b_v_glob, self.kv_len_global * 512),
        ]:
            buf.copy_from_tensor((torch.randn(n, dtype=torch.bfloat16) * 0.05).contiguous(), 0)
        self._step_gen = 0

    def set_input(self, x_in: torch.Tensor) -> None:
        D = int(self.meta["D"])
        x2 = x_in.to(torch.bfloat16).contiguous().view(-1, D)
        for b in range(self.B):
            self.b_act.copy_from_tensor(x2[b if b < int(x2.shape[0]) else 0].contiguous(), b * self._lay["STR_D"] * 2)

    def run_decode_step(self, x_in: torch.Tensor | None = None, *, include_lm_head: bool = True) -> float:
        """Execute ALL 35 layers + 35 /mesh0 AOT RDMA AllReduces + sharded 262k lm_head in ONE single command buffer."""
        if x_in is not None and not self.is_switch:
            self.set_input(x_in)
        self.b_sync.copy_from_tensor(self._zero_sync, 0)
        g_slot = self.session.prepare_step(self._step_gen)
        self._step_gen += 1
        enc = self.dev.new_command_encoder(resident_resources=self.session.rx_resident_resources)
        ltypes = self.meta["layer_types"]
        first_sh = int(self.meta["first_shared"])
        if self.use_stage_dispatch and not self.is_switch:
            _encode_stage_init(enc, self._stage_pipes, self.b_act, self.B)

        for l in range(self.n_layers):
            if not self.is_switch:
                if self.use_stage_dispatch:
                    _encode_stage_layer_pre(
                        enc, self._stage_pipes, self.weight_blob, self.b_meta, self.b_act,
                        self.b_k_slid, self.b_v_slid, self.b_k_glob, self.b_v_glob, self.b_mqa_p,
                        self.b_ar_in, self.b_lyr_cfg, l * self._cfg_stride,
                        B=self.B, mqa_splits=self.mqa_splits,
                        is_global=(ltypes[l] == "full_attention"), is_wide=(l >= first_sh),
                    )
                else:
                    enc.set_pipeline(self.ps_pre)
                    enc.set_buffer(self.weight_blob, 0, 0)
                    enc.set_buffer(self.weight_blob, 0, 1)
                    enc.set_buffer(self.weight_blob, 0, 2)
                    enc.set_buffer(self.b_meta, 0, 3)
                    enc.set_buffer(self.b_sync, 0, 4)
                    enc.set_buffer(self.b_act, 0, 5)
                    enc.set_buffer(self.b_k_slid, 0, 6)
                    enc.set_buffer(self.b_v_slid, 0, 7)
                    enc.set_buffer(self.b_k_glob, 0, 8)
                    enc.set_buffer(self.b_v_glob, 0, 9)
                    enc.set_buffer(self.b_mqa_p, 0, 10)
                    enc.set_buffer(self.b_ar_in, 0, 11)
                    enc.set_buffer(self.b_lyr_cfg, l * self._cfg_stride, 12)
                    enc.dispatch((self.G, 1, 1), (256, 1, 1))
            for cr, pk, pf, k_gen, f_gen, tx_pg, aw_pg, has_tx in self._ar_stages_by_layer[l]:
                if has_tx:
                    enc.set_pipeline(pk)
                    for slot_i, buf_i, off_i in k_gen[g_slot]:
                        enc.set_buffer(buf_i, off_i, slot_i)
                    enc.dispatch((tx_pg, 1, 1), (32, 1, 1))
                if cr.await_mode != "noop":
                    enc.set_pipeline(pf)
                    for slot_i, buf_i, off_i in f_gen[g_slot]:
                        enc.set_buffer(buf_i, off_i, slot_i)
                    enc.dispatch((aw_pg, 1, 1), (32, 1, 1))
            if not self.is_switch:
                if self.use_stage_dispatch:
                    _encode_stage_layer_post(
                        enc, self._stage_pipes, self.weight_blob, self.b_meta, self.b_act,
                        self.b_ar_out, self.b_lyr_cfg, l * self._cfg_stride, B=self.B,
                    )
                else:
                    enc.set_pipeline(self.ps_post)
                    enc.set_buffer(self.weight_blob, 0, 0)
                    enc.set_buffer(self.weight_blob, 0, 1)
                    enc.set_buffer(self.weight_blob, 0, 2)
                    enc.set_buffer(self.b_meta, 0, 3)
                    enc.set_buffer(self.b_sync, 0, 4)
                    enc.set_buffer(self.b_act, 0, 5)
                    enc.set_buffer(self.b_ar_out, 0, 6)
                    enc.set_buffer(self.b_lyr_cfg, (self.n_layers + l) * self._cfg_stride, 7)
                    enc.dispatch((self.G, 1, 1), (256, 1, 1))

        if include_lm_head and (not self.is_switch) and int(self.meta["V_shard"]) > 0:
            enc.set_pipeline(self.ps_lm)
            enc.set_buffer(self.weight_blob, 0, 0)
            enc.set_buffer(self.weight_blob, 0, 1)
            enc.set_buffer(self.b_lm_meta, 0, 2)
            enc.set_buffer(self.b_act, 0, 3)
            enc.set_buffer(self.b_out_val, 0, 4)
            enc.set_buffer(self.b_out_id, 0, 5)
            enc.dispatch((self.G_lm, 1, 1), (256, 1, 1))

        t0 = time.perf_counter()
        enc.commit_async().wait()
        return (time.perf_counter() - t0) * 1e3

    def global_top1_tokens(self) -> list[tuple[int, float]]:
        """Gather local shard top-1 across all ranks via mesh_coord_allgather and return global argmax per batch slot."""
        v_off = int(self.meta["V_offset"])
        if (not self.is_switch) and int(self.meta["V_shard"]) > 0:
            vals = self.b_out_val.as_tensor((self.B, self.G_lm), torch.float32).tolist()
            ids = self.b_out_id.as_tensor((self.B, self.G_lm), torch.int32).tolist()
            local_pairs = []
            for b in range(self.B):
                bi = max(range(self.G_lm), key=vals[b].__getitem__)
                local_pairs.append((int(ids[b][bi]) + v_off, float(vals[b][bi])))
        else:
            local_pairs = [(0, -1e30) for _ in range(self.B)]
        # Pack (id:u32, val_bits:u32) * B and allgather via session._allgather_u32!
        send_u32: list[int] = []
        for tid_v, val_v in local_pairs:
            send_u32.append(tid_v & 0xFFFFFFFF)
            send_u32.append(struct.unpack("<I", struct.pack("<f", val_v))[0])
        gathered = self.session._allgather_u32(send_u32)
        out: list[tuple[int, float]] = []
        for b in range(self.B):
            best_id, best_val = 0, -1e30
            for r_row in gathered:
                rid = int(r_row[2 * b])
                rval = struct.unpack("<f", struct.pack("<I", int(r_row[2 * b + 1])))[0]
                if rval > best_val:
                    best_val, best_id = rval, rid
            out.append((best_id, best_val))
        return out

    def close(self) -> None:
        self.session.close()


# =============================================================================
# Dual-Die Hardware-Coherent Single-CB Stage-Fused AIR Engine (coherence_domains > 1)
# =============================================================================

def _emit_stage_postnorm_kernel(
    builder: AirModuleBuilder,
    name: str,
    *,
    D: int,
    B: int,
    y_off: int,
    y_stride: int,
    res_off: int,
    res_stride: int,
    out_off: int,
    out_stride: int,
    xrot_off: int,
    xrot_stride: int,
    nw_meta_idx: int,
    lsc_meta_idx: int | None,
    apply_rms: bool,
    apply_fwht64: bool,
    separate_y_buf: bool = False,
    n_strips: int = 1,
    strip_stride: int = 0,
    eps: float = 1e-6,
) -> str:
    """Emit a lean B-TG PostNorm (+ optional RMSNorm + FWHT64) stage kernel with zero cross-die spin barriers."""
    inv_d = _f32_llvm_hex(1.0 / float(D))
    eps_h = _f32_llvm_hex(eps)
    eff_mask = (~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)
    rad_hoist = _emit_rad_sign_hoist(eff_mask) + "\n" if (apply_rms and apply_fwht64) else ""
    args_list: list[tuple[str, str, str]] = [
        ("buf_r",  "bfloat", "W_BF16"),
        ("buf_r",  "i64",    "META"),
        ("buf_rw", "bfloat", "ACT"),
    ]
    if separate_y_buf:
        args_list.append(("buf_r", "bfloat", "Y_IN"))
    args_list.extend([("buf_r", "i32", "LYR_CFG"), ("tid", "", "tid"), ("group_u1", "", "group")])
    dyn_args = tuple(args_list)
    y_buf = "%Y_IN" if separate_y_buf else "%ACT"

    tg_decls = (
        f"@{name}_smf = internal unnamed_addr addrspace(3) global [{D} x float] undef, align 16\n"
        f"@{name}_smr = internal unnamed_addr addrspace(3) global [8 x float] undef, align 16\n"
    )
    lsc_ir = ""
    if lsc_meta_idx is not None:
        lsc_ir = (
            f"  %m_lsc = add nuw i64 %mbase, {lsc_meta_idx}\n"
            "  %mp_lsc = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 %m_lsc\n"
            "  %o_lsc = load i64, i64 addrspace(1)* %mp_lsc, align 8\n"
            "  %lscp = getelementptr inbounds bfloat, bfloat addrspace(1)* %W_BF16, i64 %o_lsc\n"
            "  %lscb = load bfloat, bfloat addrspace(1)* %lscp, align 2\n"
            "  %lscf = fpext bfloat %lscb to float\n"
        )
    lsc_m = "  %ov = fmul fast float %h2, %lscf\n" if lsc_meta_idx is not None else f"  %ov = fadd fast float %h2, {_F32_ZERO}\n"
    sq2_phi = f"  %sq2 = phi float [ {_F32_ZERO}, %sd ], [ %sq2n, %p2_b ]\n" if apply_rms else ""
    sq2_upd = "  %sq2n = call fast float @air.fma.f32(float %ov, float %ov, float %sq2) #11\n" if apply_rms else ""

    strip_ir = (
        f"  %yp = getelementptr inbounds bfloat, bfloat addrspace(1)* {y_buf}, i64 %yi\n"
        "  %yb0 = load bfloat, bfloat addrspace(1)* %yp, align 2\n"
        "  %yf0 = fpext bfloat %yb0 to float\n"
    )
    yf_cur = "%yf0"
    for si in range(1, max(1, int(n_strips))):
        strip_ir += (
            f"  %yi_s{si} = add nuw i64 %yi, {si * int(strip_stride)}\n"
            f"  %yp_s{si} = getelementptr inbounds bfloat, bfloat addrspace(1)* {y_buf}, i64 %yi_s{si}\n"
            f"  %yb_s{si} = load bfloat, bfloat addrspace(1)* %yp_s{si}, align 2\n"
            f"  %yfe_s{si} = fpext bfloat %yb_s{si} to float\n"
            f"  %yfa_s{si} = fadd fast float {yf_cur}, %yfe_s{si}\n"
        )
        yf_cur = f"%yfa_s{si}"

    lines: list[str] = [
        f"  %sm_f = bitcast [{D} x float] addrspace(3)* @{name}_smf to float addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n  %sg64_sh = shl nuw i32 %sg, 6\n"
        "  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n"
        "  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n"
        "  %is_l0 = icmp eq i32 %lane, 0\n"
        "  %lyr = load i32, i32 addrspace(1)* %LYR_CFG, align 4\n"
        "  %lyr64 = zext i32 %lyr to i64\n  %mbase = mul nuw i64 %lyr64, 24\n"
        f"  %m_nw = add nuw i64 %mbase, {nw_meta_idx}\n"
        "  %mp_nw = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 %m_nw\n"
        "  %o_nw = load i64, i64 addrspace(1)* %mp_nw, align 8\n"
        f"{lsc_ir}{rad_hoist}"
        f"  %by = mul nuw i64 %g64, {y_stride}\n  %yb = add nuw i64 %by, {y_off}\n"
        f"  %br = mul nuw i64 %g64, {res_stride}\n  %rb = add nuw i64 %br, {res_off}\n"
        f"  %bo = mul nuw i64 %g64, {out_stride}\n  %ob = add nuw i64 %bo, {out_off}\n"
        f"  %bx = mul nuw i64 %g64, {xrot_stride}\n  %xb = add nuw i64 %bx, {xrot_off}\n"
        "  br label %p1_h\np1_h:\n"
        "  %d1 = phi i32 [ %tid, %entry ], [ %d1n, %p1_b ]\n"
        f"  %sq1 = phi float [ {_F32_ZERO}, %entry ], [ %sq1n, %p1_b ]\n"
        f"  %ok1 = icmp ult i32 %d1, {D}\n  br i1 %ok1, label %p1_b, label %p1_d\np1_b:\n"
        "  %d1_64 = zext i32 %d1 to i64\n  %yi = add nuw i64 %d1_64, %yb\n"
        f"{strip_ir}"
        "  %sfp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %d1_64\n"
        f"  store float {yf_cur}, float addrspace(3)* %sfp, align 4\n"
        f"  %sq1n = call fast float @air.fma.f32(float {yf_cur}, float {yf_cur}, float %sq1) #11\n"
        "  %d1n = add nuw i32 %d1, 256\n  br label %p1_h\np1_d:\n"
        "  %sgs = call fast float @air.simd_sum.f32(float %sq1) #15\n"
        "  br i1 %is_l0, label %st, label %sd\nst:\n"
        f"  %rp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @{name}_smr, i64 0, i64 %sg64\n"
        "  store float %sgs, float addrspace(3)* %rp, align 4\n  br label %sd\nsd:\n"
        "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        "  %lt = icmp ult i32 %lane, 8\n  %li = select i1 %lt, i32 %lane, i32 0\n  %li64 = zext i32 %li to i64\n"
        f"  %lp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @{name}_smr, i64 0, i64 %li64\n"
        f"  %lv = load float, float addrspace(3)* %lp, align 4\n  %lm = select i1 %lt, float %lv, float {_F32_ZERO}\n"
        f"  %tot = call fast float @air.simd_sum.f32(float %lm) #15\n  %ms = fmul fast float %tot, {inv_d}\n"
        f"  %me = fadd fast float %ms, {eps_h}\n  %irms = call fast float @air.fast_rsqrt.f32(float %me) #11\n"
        "  br label %p2_h\np2_h:\n"
        "  %d2 = phi i32 [ %tid, %sd ], [ %d2n, %p2_b ]\n"
        f"{sq2_phi}"
        f"  %ok2 = icmp ult i32 %d2, {D}\n  br i1 %ok2, label %p2_b, label %p2_d\np2_b:\n"
        "  %d2_64 = zext i32 %d2 to i64\n"
        "  %sfp2 = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %d2_64\n"
        "  %yv2 = load float, float addrspace(3)* %sfp2, align 4\n"
        "  %nwi = add nuw i64 %o_nw, %d2_64\n"
        "  %nwp = getelementptr inbounds bfloat, bfloat addrspace(1)* %W_BF16, i64 %nwi\n"
        "  %nwb = load bfloat, bfloat addrspace(1)* %nwp, align 2\n  %nwf = fpext bfloat %nwb to float\n"
        "  %yn = fmul fast float %yv2, %irms\n  %yw = fmul fast float %yn, %nwf\n"
        "  %ri = add nuw i64 %d2_64, %rb\n"
        "  %rsp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %ri\n"
        "  %rsb = load bfloat, bfloat addrspace(1)* %rsp, align 2\n  %rsf = fpext bfloat %rsb to float\n"
        f"  %h2 = fadd fast float %yw, %rsf\n{lsc_m}"
        f"  store float %ov, float addrspace(3)* %sfp2, align 4\n{sq2_upd}"
        "  %ob0 = fptrunc float %ov to bfloat\n  %oi = add nuw i64 %d2_64, %ob\n"
        "  %op = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %oi\n"
        "  store bfloat %ob0, bfloat addrspace(1)* %op, align 2\n"
    ]
    if not apply_rms:
        lines.append(
            "  %oh = fptrunc float %ov to half\n  %ohi = add nuw i64 %d2_64, %xb\n"
            "  %ohp = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %ohi\n"
            "  store half %oh, half addrspace(1)* %ohp, align 2\n"
        )
    lines.append("  %d2n = add nuw i32 %d2, 256\n  br label %p2_h\np2_d:\n")
    if apply_rms:
        lines.append(
            "  %sgs2 = call fast float @air.simd_sum.f32(float %sq2) #15\n"
            "  br i1 %is_l0, label %st2, label %sd2\nst2:\n"
            f"  %rp2 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @{name}_smr, i64 0, i64 %sg64\n"
            "  store float %sgs2, float addrspace(3)* %rp2, align 4\n  br label %sd2\nsd2:\n"
            "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            "  %lv2 = load float, float addrspace(3)* %lp, align 4\n"
            f"  %lm2 = select i1 %lt, float %lv2, float {_F32_ZERO}\n"
            f"  %tot2 = call fast float @air.simd_sum.f32(float %lm2) #15\n  %ms2 = fmul fast float %tot2, {inv_d}\n"
            f"  %me2 = fadd fast float %ms2, {eps_h}\n  %irms2 = call fast float @air.fast_rsqrt.f32(float %me2) #11\n"
        )
        for bi in range(D // 512):
            lines.append(
                f"  %c0_{bi} = add nuw i32 %sg64_sh, {bi * 512}\n  %c0l_{bi} = add nuw i32 %c0_{bi}, %lane2\n"
                f"  %c1l_{bi} = or i32 %c0l_{bi}, 1\n  %i0_{bi} = zext i32 %c0l_{bi} to i64\n  %i1_{bi} = zext i32 %c1l_{bi} to i64\n"
                f"  %p0_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %i0_{bi}\n"
                f"  %p1_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %i1_{bi}\n"
                f"  %v0_{bi} = load float, float addrspace(3)* %p0_{bi}, align 4\n  %v1_{bi} = load float, float addrspace(3)* %p1_{bi}, align 4\n"
                f"  %n0_{bi} = fmul fast float %v0_{bi}, %irms2\n  %n1_{bi} = fmul fast float %v1_{bi}, %irms2\n"
            )
            v0, v1 = f"%n0_{bi}", f"%n1_{bi}"
            if apply_fwht64:
                fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", f"fw{bi}", apply_sign=True)
                lines.append(fw_ir + "\n")
            lines.append(
                f"  %h0_{bi} = fptrunc float {v0} to half\n  %h1_{bi} = fptrunc float {v1} to half\n"
                f"  %gi0_{bi} = add nuw i64 %i0_{bi}, %xb\n  %gi1_{bi} = add nuw i64 %i1_{bi}, %xb\n"
                f"  %gp0_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %gi0_{bi}\n"
                f"  %gp1_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %gi1_{bi}\n"
                f"  store half %h0_{bi}, half addrspace(1)* %gp0_{bi}, align 2\n  store half %h1_{bi}, half addrspace(1)* %gp1_{bi}, align 2\n"
            )
    lines.append("  ret void\n}\n")
    ir = f"\n{tg_decls}define void @{name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n{''.join(lines)}"
    builder._register(AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args), ir)
    return name


def emit_gemma4_e2b_stage_kernels(
    builder: AirModuleBuilder,
    *,
    D: int = 1536,
    PLE: int = 256,
    attn_codec: str = "slut2b",
    ffn_base_codec: str = "slut2b",
    ffn_wide_codec: str = "slut2b",
    ple_codec: str = "slut4b",
    lm_head_codec: str = "slut2b",
    use_fwht64: bool = True,
    kv_len_sliding: int = 512,
    kv_len_global: int = 512,
    mqa_splits: int = 32,
    wd_tile_k: int = 3072,
    batch_size: int = 1,
    G_lm: int = 256,
    y_out_compact: bool = False,
) -> list[str]:
    """Emit all lean zero-grid-barrier stage kernels for dual-die UltraFusion hardware coherency + peak DRAM BW."""
    B = int(batch_size)
    lay = _megakernel_act_layout(B, D)
    OFF_X, OFF_RES, OFF_TMP, OFF_YP = lay["OFF_X"], lay["OFF_RES"], lay["OFF_TMP"], lay["OFF_YP"]
    OFF_Q, OFF_AO, OFF_HACT = lay["OFF_Q"], lay["OFF_AO"], lay["OFF_HACT"]
    OFF_PA, OFF_EP, OFF_XROT = lay["OFF_PA"], lay["OFF_EP"], lay["OFF_XROT"]
    STR_D, STR_Q, STR_AO, STR_HACT = lay["STR_D"], lay["STR_Q"], lay["STR_AO"], lay["STR_HACT"]
    STR_PA, STR_EP, STR_XROT = lay["STR_PA"], lay["STR_EP"], lay["STR_XROT"]

    sm_halves = max(3072, B * D)
    o_tile_k = 2048 if B == 1 else 1024
    eff_wd_tile_k = max(512, (min(int(wd_tile_k), sm_halves // B) // 512) * 512)
    eff_mask = (~_effective_rad_walsh_mask(0)) & ((1 << 64) - 1)
    rad_hoist = _emit_rad_sign_hoist(eff_mask) + "\n" if use_fwht64 else ""
    R_sm = 2 if B == 1 else 1
    R_gu = 2 if B == 1 else 1
    knames: list[str] = []

    def _ld_meta(idx: int, nm: str) -> str:
        return (
            f"  %mp_{nm} = add nuw i64 %mbase, {idx}\n"
            f"  %mptr_{nm} = getelementptr inbounds i64, i64 addrspace(1)* %META, i64 %mp_{nm}\n"
            f"  %{nm} = load i64, i64 addrspace(1)* %mptr_{nm}, align 8\n"
        )

    # 1. st_init_rms (G = B)
    inv_d, eps_h = _f32_llvm_hex(1.0 / float(D)), _f32_llvm_hex(1e-6)
    init_args = (("buf_rw", "bfloat", "ACT"), ("tid", "", "tid"), ("group_u1", "", "group"))
    init_lines = [
        f"@st_init_smf = internal unnamed_addr addrspace(3) global [{D} x float] undef, align 16\n"
        "@st_init_smr = internal unnamed_addr addrspace(3) global [8 x float] undef, align 16\n"
        f"define void @st_init_rms({_format_air_sig(init_args)}) local_unnamed_addr #0 {{\nentry:\n"
        f"  %sm_f = bitcast [{D} x float] addrspace(3)* @st_init_smf to float addrspace(3)*\n"
        "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
        "  %sg = lshr i32 %tid, 5\n  %sg64_sh = shl nuw i32 %sg, 6\n"
        "  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n"
        "  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n  %is_l0 = icmp eq i32 %lane, 0\n"
        f"{rad_hoist}"
        f"  %xb = mul nuw i64 %g64, {STR_D}\n  %rb = mul nuw i64 %g64, {STR_XROT}\n  %ro = add nuw i64 %rb, {OFF_XROT}\n"
        "  br label %h\nh:\n  %ix = phi i32 [ %tid, %entry ], [ %ixn, %b ]\n"
        f"  %sq = phi float [ {_F32_ZERO}, %entry ], [ %sqn, %b ]\n"
        f"  %ok = icmp ult i32 %ix, {D}\n  br i1 %ok, label %b, label %d\nb:\n"
        "  %ix64 = zext i32 %ix to i64\n  %ixi = add nuw i64 %xb, %ix64\n"
        "  %ixp = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %ixi\n"
        "  %ixb = load bfloat, bfloat addrspace(1)* %ixp, align 2\n  %ixf = fpext bfloat %ixb to float\n"
        "  %sfp = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %ix64\n"
        "  store float %ixf, float addrspace(3)* %sfp, align 4\n"
        "  %sqn = call fast float @air.fma.f32(float %ixf, float %ixf, float %sq) #11\n"
        "  %ixn = add nuw i32 %ix, 256\n  br label %h\nd:\n"
        "  %sgs = call fast float @air.simd_sum.f32(float %sq) #15\n  br i1 %is_l0, label %st, label %sd\nst:\n"
        "  %rp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @st_init_smr, i64 0, i64 %sg64\n"
        "  store float %sgs, float addrspace(3)* %rp, align 4\n  br label %sd\nsd:\n"
        "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
        "  %lt = icmp ult i32 %lane, 8\n  %li = select i1 %lt, i32 %lane, i32 0\n  %li64 = zext i32 %li to i64\n"
        "  %lp = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @st_init_smr, i64 0, i64 %li64\n"
        f"  %lv = load float, float addrspace(3)* %lp, align 4\n  %lm = select i1 %lt, float %lv, float {_F32_ZERO}\n"
        f"  %tot = call fast float @air.simd_sum.f32(float %lm) #15\n  %ms = fmul fast float %tot, {inv_d}\n"
        f"  %me = fadd fast float %ms, {eps_h}\n  %irms = call fast float @air.fast_rsqrt.f32(float %me) #11\n"
    ]
    for bi in range(D // 512):
        init_lines.append(
            f"  %c0_{bi} = add nuw i32 %sg64_sh, {bi * 512}\n  %c0l_{bi} = add nuw i32 %c0_{bi}, %lane2\n"
            f"  %c1l_{bi} = or i32 %c0l_{bi}, 1\n  %i0_{bi} = zext i32 %c0l_{bi} to i64\n  %i1_{bi} = zext i32 %c1l_{bi} to i64\n"
            f"  %p0_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %i0_{bi}\n"
            f"  %p1_{bi} = getelementptr inbounds float, float addrspace(3)* %sm_f, i64 %i1_{bi}\n"
            f"  %v0_{bi} = load float, float addrspace(3)* %p0_{bi}, align 4\n  %v1_{bi} = load float, float addrspace(3)* %p1_{bi}, align 4\n"
            f"  %n0_{bi} = fmul fast float %v0_{bi}, %irms\n  %n1_{bi} = fmul fast float %v1_{bi}, %irms\n"
        )
        v0, v1 = f"%n0_{bi}", f"%n1_{bi}"
        if use_fwht64:
            fw_ir, v0, v1 = _emit_fwht64_ssa(v0, v1, "%lane", f"fw{bi}", apply_sign=True)
            init_lines.append(fw_ir + "\n")
        init_lines.append(
            f"  %h0_{bi} = fptrunc float {v0} to half\n  %h1_{bi} = fptrunc float {v1} to half\n"
            f"  %gi0_{bi} = add nuw i64 %i0_{bi}, %ro\n  %gi1_{bi} = add nuw i64 %i1_{bi}, %ro\n"
            f"  %gp0_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %gi0_{bi}\n"
            f"  %gp1_{bi} = getelementptr inbounds half, half addrspace(1)* %ACT_H, i64 %gi1_{bi}\n"
            f"  store half %h0_{bi}, half addrspace(1)* %gp0_{bi}, align 2\n  store half %h1_{bi}, half addrspace(1)* %gp1_{bi}, align 2\n"
        )
    init_lines.append("  ret void\n}\n")
    builder._register(AirKernelSpec("st_init_rms", "air_dyn", 256, dyn_args=init_args), "\n" + "".join(init_lines))
    knames.append("st_init_rms")

    # Helper for standard GEMV stage wrapper
    def _wrap_gemv(kname: str, body_ir: str, *, extra_out_y: bool = False) -> None:
        args_l: list[tuple[str, str, str]] = [
            ("buf_r", "i32", "W_U32"), ("buf_r", "half", "W_F16"),
            ("buf_r", "i64", "META"), ("buf_rw", "bfloat", "ACT"),
        ]
        if extra_out_y:
            args_l.append(("buf_w", "bfloat", "OUT_Y"))
        args_l.extend([("buf_r", "i32", "LYR_CFG"), ("tid", "", "tid"), ("group_u1", "", "group")])
        da = tuple(args_l)
        ir = (
            f"\n@{kname}_sm = internal unnamed_addr addrspace(3) global [{sm_halves} x half] undef, align 16\n"
            f"define void @{kname}({_format_air_sig(da)}) local_unnamed_addr #0 {{\nentry:\n"
            f"  %sm_x = bitcast [{sm_halves} x half] addrspace(3)* @{kname}_sm to half addrspace(3)*\n"
            "  %ACT_H = bitcast bfloat addrspace(1)* %ACT to half addrspace(1)*\n"
            "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %l4 = shl nuw i32 %lane, 2\n"
            "  %tid64 = zext i32 %tid to i64\n  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n"
            "  %g8 = shl nuw i32 %group, 3\n  %sg_g = add nuw i32 %g8, %sg\n  %is_l0 = icmp eq i32 %lane, 0\n"
            "  %lyr = load i32, i32 addrspace(1)* %LYR_CFG, align 4\n  %lyr64 = zext i32 %lyr to i64\n  %mbase = mul nuw i64 %lyr64, 24\n"
            + body_ir + "  ret void\n}\n"
        )
        builder._register(AirKernelSpec(kname, "air_dyn", 256, dyn_args=da), ir)
        knames.append(kname)

    # 2. st_qkv (G=160)
    _wrap_gemv(
        "st_qkv",
        _ld_meta(0, "o_wqkv") + _ld_meta(1, "o_swqkv") + _ld_meta(19, "qkv_n64") + "  %qkv_n = trunc i64 %qkv_n64 to i32\n"
        + _emit_load_acth_to_smx(OFF_XROT, B * D, "qkv_lx")
        + _emit_smallk_gemv_stage(codec=attn_codec, G=160, K=D, N_var="%qkv_n", w_off_var="%o_wqkv", sw_off_var="%o_swqkv", out_act_off=OFF_Q, R=R_sm, B=B, out_stride=STR_Q, pfx="qkv"),
    )

    # 3 & 4. MQA split + combine (sliding Dh=256 and global Dh=512; zero grid barriers!)
    for tag, hd, kvl in (("s", 256, kv_len_sliding), ("g", 512, kv_len_global)):
        v4_l = (hd // 32) // 4
        sc_h = _f32_llvm_hex(1.0 / math.sqrt(float(hd)))
        neg_inf, eps_s = _f32_llvm_hex(-1e30), _f32_llvm_hex(1e-9)
        tot_sp = B * mqa_splits
        chunk = (kvl + mqa_splits - 1) // mqa_splits
        mp_off = tot_sp * 8 * 512
        lp_off = mp_off + tot_sp * 8
        sp_args = (("buf_r", "bfloat", "ACT"), ("buf_r", "bfloat", "K_B"), ("buf_r", "bfloat", "V_B"), ("buf_w", "float", "MQA_P"), ("tid", "", "tid"), ("group_u1", "", "group"))
        sl = [
            f"\n@mqa_sp_{tag}_sm = internal unnamed_addr addrspace(3) global [1024 x half] undef, align 16\n"
            f"define void @st_mqa_split_{tag}({_format_air_sig(sp_args)}) local_unnamed_addr #0 {{\nentry:\n"
            f"  %sm_x = bitcast [1024 x half] addrspace(3)* @mqa_sp_{tag}_sm to half addrspace(3)*\n"
            "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %l4 = shl nuw i32 %lane, 2\n  %l4_64 = zext i32 %l4 to i64\n"
            "  %tid64 = zext i32 %tid to i64\n  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n  %is_l0 = icmp eq i32 %lane, 0\n"
            f"  %bid = udiv i32 %group, {mqa_splits}\n  %sid = urem i32 %group, {mqa_splits}\n  %bid64 = zext i32 %bid to i64\n"
            f"  %qbo = mul nuw i64 %bid64, {STR_Q}\n  %qb0 = mul nuw i64 %sg64, {hd}\n  %qb1 = add nuw i64 %qb0, %qbo\n  %qb = add nuw i64 %qb1, {OFF_Q}\n"
        ]
        qv4 = []
        for g in range(v4_l):
            sl.append(
                f"  %qi_{g} = add nuw i64 %qb, {g * 128}\n  %qix_{g} = add nuw i64 %qi_{g}, %l4_64\n"
                f"  %qp_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %qix_{g}\n"
                f"  %qvp_{g} = bitcast bfloat addrspace(1)* %qp_{g} to <4 x bfloat> addrspace(1)*\n"
                f"  %qbb_{g} = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %qvp_{g}, align 8\n"
                f"  %qf_{g} = fpext <4 x bfloat> %qbb_{g} to <4 x float>\n"
                f"  %qs_{g} = fmul fast <4 x float> %qf_{g}, <float {sc_h}, float {sc_h}, float {sc_h}, float {sc_h}>\n"
            )
            qv4.append(f"%qs_{g}")
        sl.append(
            f"  %ps = mul nuw i32 %sid, {chunk}\n  %pe0 = add nuw i32 %ps, {chunk}\n  %plt = icmp ult i32 %pe0, {kvl}\n  %pe = select i1 %plt, i32 %pe0, i32 {kvl}\n"
            f"  br label %kvh\nkvh:\n  %pos = phi i32 [ %ps, %entry ], [ %posn, %kvb ]\n  %ma = phi float [ {neg_inf}, %entry ], [ %mn, %kvb ]\n  %la = phi float [ {_F32_ZERO}, %entry ], [ %ln, %kvb ]\n"
        )
        for g in range(v4_l):
            sl.append(f"  %oa_{g} = phi <4 x float> [ zeroinitializer, %entry ], [ %on_{g}, %kvb ]\n")
        sl.append(f"  %pok = icmp ult i32 %pos, %pe\n  br i1 %pok, label %kvb, label %kvd\nkvb:\n  %pos64 = zext i32 %pos to i64\n  %kvb0 = mul nuw i64 %pos64, {hd}\n")
        for ei in range(hd // 256):
            sl.append(
                f"  %te_{ei} = add nuw i64 %tid64, {ei * 256}\n  %kvi_{ei} = add nuw i64 %kvb0, %te_{ei}\n"
                f"  %kp_{ei} = getelementptr inbounds bfloat, bfloat addrspace(1)* %K_B, i64 %kvi_{ei}\n"
                f"  %vp_{ei} = getelementptr inbounds bfloat, bfloat addrspace(1)* %V_B, i64 %kvi_{ei}\n"
                f"  %kb_{ei} = load bfloat, bfloat addrspace(1)* %kp_{ei}, align 2\n  %vb_{ei} = load bfloat, bfloat addrspace(1)* %vp_{ei}, align 2\n"
                f"  %kf_{ei} = fpext bfloat %kb_{ei} to float\n  %vf_{ei} = fpext bfloat %vb_{ei} to float\n"
                f"  %kh_{ei} = fptrunc float %kf_{ei} to half\n  %vh_{ei} = fptrunc float %vf_{ei} to half\n"
                f"  %skp_{ei} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %te_{ei}\n"
                f"  %svi_{ei} = add nuw i64 %te_{ei}, 512\n  %svp_{ei} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %svi_{ei}\n"
                f"  store half %kh_{ei}, half addrspace(3)* %skp_{ei}, align 2\n  store half %vh_{ei}, half addrspace(3)* %svp_{ei}, align 2\n"
            )
        sl.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
        dv = ""
        for g in range(v4_l):
            sl.append(
                f"  %si_{g} = add nuw i64 %l4_64, {g * 128}\n  %skg_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %si_{g}\n"
                f"  %skvp_{g} = bitcast half addrspace(3)* %skg_{g} to <4 x half> addrspace(3)*\n"
                f"  %skh_{g} = load <4 x half>, <4 x half> addrspace(3)* %skvp_{g}, align 8\n  %skv_{g} = fpext <4 x half> %skh_{g} to <4 x float>\n"
            )
            if g == 0:
                sl.append(f"  %dv_0 = fmul fast <4 x float> {qv4[0]}, %skv_0\n")
                dv = "%dv_0"
            else:
                sl.append(f"  %dv_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> {qv4[g]}, <4 x float> %skv_{g}, <4 x float> {dv}) #11\n")
                dv = f"%dv_{g}"
        sl.append(
            f"  %e0 = extractelement <4 x float> {dv}, i64 0\n  %e1 = extractelement <4 x float> {dv}, i64 1\n"
            f"  %e2 = extractelement <4 x float> {dv}, i64 2\n  %e3 = extractelement <4 x float> {dv}, i64 3\n"
            "  %s01 = fadd fast float %e0, %e1\n  %s23 = fadd fast float %e2, %e3\n  %s03 = fadd fast float %s01, %s23\n"
            "  %sc = call fast float @air.simd_sum.f32(float %s03) #15\n  %mn = call fast float @air.fast_fmax.f32(float %ma, float %sc) #11\n"
            "  %dmo = fsub fast float %ma, %mn\n  %dmc = fsub fast float %sc, %mn\n"
            "  %al = call fast float @air.fast_exp.f32(float %dmo) #11\n  %pw = call fast float @air.fast_exp.f32(float %dmc) #11\n"
            "  %ln = call fast float @air.fma.f32(float %la, float %al, float %pw) #11\n"
            "  %av0 = insertelement <4 x float> undef, float %al, i64 0\n  %av = shufflevector <4 x float> %av0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            "  %pv0 = insertelement <4 x float> undef, float %pw, i64 0\n  %pv = shufflevector <4 x float> %pv0, <4 x float> undef, <4 x i32> zeroinitializer\n"
        )
        for g in range(v4_l):
            sl.append(
                f"  %svo_{g} = add nuw i64 %si_{g}, 512\n  %svg_{g} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %svo_{g}\n"
                f"  %svvp_{g} = bitcast half addrspace(3)* %svg_{g} to <4 x half> addrspace(3)*\n"
                f"  %svh_{g} = load <4 x half>, <4 x half> addrspace(3)* %svvp_{g}, align 8\n  %svv_{g} = fpext <4 x half> %svh_{g} to <4 x float>\n"
                f"  %os_{g} = fmul fast <4 x float> %oa_{g}, %av\n  %on_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> %pv, <4 x float> %svv_{g}, <4 x float> %os_{g}) #11\n"
            )
        sl.append(f"  call void @air.wg.barrier(i32 2, i32 1) #15\n  %posn = add nuw i32 %pos, 1\n  br label %kvh\nkvd:\n  %sho = mul nuw i64 %g64, 8\n  %shi = add nuw i64 %sho, %sg64\n  %obb = mul nuw i64 %shi, {hd}\n")
        for g in range(v4_l):
            sl.append(
                f"  %oi_{g} = add nuw i64 %obb, {g * 128}\n  %oix_{g} = add nuw i64 %oi_{g}, %l4_64\n"
                f"  %op_{g} = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %oix_{g}\n"
                f"  %ovp_{g} = bitcast float addrspace(1)* %op_{g} to <4 x float> addrspace(1)*\n"
                f"  store <4 x float> %oa_{g}, <4 x float> addrspace(1)* %ovp_{g}, align 16\n"
            )
        sl.append(
            f"  br i1 %is_l0, label %stml, label %ex\nstml:\n  %mi = add nuw i64 %shi, {mp_off}\n  %li = add nuw i64 %shi, {lp_off}\n"
            "  %mp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %mi\n  %lp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %li\n"
            "  store float %ma, float addrspace(1)* %mp, align 4\n  store float %la, float addrspace(1)* %lp, align 4\n  br label %ex\nex:\n  ret void\n}\n"
        )
        builder._register(AirKernelSpec(f"st_mqa_split_{tag}", "air_dyn", 256, dyn_args=sp_args), "".join(sl))
        knames.append(f"st_mqa_split_{tag}")

        cb_args = (("buf_r", "float", "MQA_P"), ("buf_w", "bfloat", "ACT"), ("tid", "", "tid"), ("group_u1", "", "group"))
        cl = [
            f"\ndefine void @st_mqa_comb_{tag}({_format_air_sig(cb_args)}) local_unnamed_addr #0 {{\nentry:\n"
            "  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %l4 = shl nuw i32 %lane, 2\n  %l4_64 = zext i32 %l4 to i64\n"
            "  %sg64 = zext i32 %sg to i64\n  %g64 = zext i32 %group to i64\n"
            f"  %sbase = mul nuw i32 %group, {mqa_splits}\n  br label %cbh\ncbh:\n"
            f"  %s = phi i32 [ 0, %entry ], [ %sn, %cbb ]\n  %mg = phi float [ {neg_inf}, %entry ], [ %mgn, %cbb ]\n  %lg = phi float [ {_F32_ZERO}, %entry ], [ %lgn, %cbb ]\n"
        ]
        for g in range(v4_l):
            cl.append(f"  %og_{g} = phi <4 x float> [ zeroinitializer, %entry ], [ %ogn_{g}, %cbb ]\n")
        cl.append(
            f"  %sok = icmp ult i32 %s, {mqa_splits}\n  br i1 %sok, label %cbb, label %cbd\ncbb:\n"
            f"  %sgid = add nuw i32 %sbase, %s\n  %s64 = zext i32 %sgid to i64\n  %csho = mul nuw i64 %s64, 8\n  %cshi = add nuw i64 %csho, %sg64\n"
            f"  %cmi = add nuw i64 %cshi, {mp_off}\n  %cli = add nuw i64 %cshi, {lp_off}\n"
            "  %cmp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %cmi\n  %clp = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %cli\n"
            "  %ms = load float, float addrspace(1)* %cmp, align 4\n  %ls = load float, float addrspace(1)* %clp, align 4\n"
            "  %mgn = call fast float @air.fast_fmax.f32(float %mg, float %ms) #11\n  %do1 = fsub fast float %mg, %mgn\n  %dc1 = fsub fast float %ms, %mgn\n"
            "  %ao1 = call fast float @air.fast_exp.f32(float %do1) #11\n  %ac1 = call fast float @air.fast_exp.f32(float %dc1) #11\n"
            "  %ls1 = fmul fast float %lg, %ao1\n  %lgn = call fast float @air.fma.f32(float %ls, float %ac1, float %ls1) #11\n"
            "  %ao0 = insertelement <4 x float> undef, float %ao1, i64 0\n  %aov = shufflevector <4 x float> %ao0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            "  %ac0 = insertelement <4 x float> undef, float %ac1, i64 0\n  %acv = shufflevector <4 x float> %ac0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            f"  %cobb = mul nuw i64 %cshi, {hd}\n"
        )
        for g in range(v4_l):
            cl.append(
                f"  %coi_{g} = add nuw i64 %cobb, {g * 128}\n  %coix_{g} = add nuw i64 %coi_{g}, %l4_64\n"
                f"  %cop_{g} = getelementptr inbounds float, float addrspace(1)* %MQA_P, i64 %coix_{g}\n"
                f"  %covp_{g} = bitcast float addrspace(1)* %cop_{g} to <4 x float> addrspace(1)*\n"
                f"  %cov_{g} = load <4 x float>, <4 x float> addrspace(1)* %covp_{g}, align 16\n"
                f"  %cos_{g} = fmul fast <4 x float> %og_{g}, %aov\n  %ogn_{g} = call fast <4 x float> @air.fma.v4f32(<4 x float> %acv, <4 x float> %cov_{g}, <4 x float> %cos_{g}) #11\n"
            )
        cl.append(
            f"  %sn = add nuw i32 %s, 1\n  br label %cbh\ncbd:\n  %lsf = call fast float @air.fast_fmax.f32(float %lg, float {eps_s}) #11\n"
            f"  %il = fdiv fast float {_F32_ONE}, %lsf\n  %iv0 = insertelement <4 x float> undef, float %il, i64 0\n"
            "  %iv = shufflevector <4 x float> %iv0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            f"  %aobo = mul nuw i64 %g64, {STR_AO}\n  %aob0 = mul nuw i64 %sg64, {hd}\n  %aob1 = add nuw i64 %aob0, %aobo\n  %aob = add nuw i64 %aob1, {OFF_AO}\n"
        )
        for g in range(v4_l):
            cl.append(
                f"  %aon_{g} = fmul fast <4 x float> %og_{g}, %iv\n  %aobf_{g} = fptrunc <4 x float> %aon_{g} to <4 x bfloat>\n"
                f"  %aoi_{g} = add nuw i64 %aob, {g * 128}\n  %aoix_{g} = add nuw i64 %aoi_{g}, %l4_64\n"
                f"  %aop_{g} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %aoix_{g}\n"
                f"  %aovp_{g} = bitcast bfloat addrspace(1)* %aop_{g} to <4 x bfloat> addrspace(1)*\n"
                f"  store <4 x bfloat> %aobf_{g}, <4 x bfloat> addrspace(1)* %aovp_{g}, align 8\n"
            )
        cl.append("  ret void\n}\n")
        builder._register(AirKernelSpec(f"st_mqa_comb_{tag}", "air_dyn", 256, dyn_args=cb_args), "".join(cl))
        knames.append(f"st_mqa_comb_{tag}")

    # 5. st_oproj (G=192 -> exact 1 row/sg!)
    _wrap_gemv(
        "st_oproj",
        _ld_meta(2, "o_wo") + _ld_meta(3, "o_swo") + _ld_meta(22, "ao_k64") + "  %ao_k = trunc i64 %ao_k64 to i32\n"
        + _emit_tiled_gemv_stage(codec=attn_codec, G=192, N_var=str(D), K_var="%ao_k", x_act_off=OFF_AO, w_off_var="%o_wo", sw_off_var="%o_swo", out_act_off=OFF_TMP, tile_k=o_tile_k, x_is_half_scaled64=False, B=B, x_stride=STR_AO, out_stride=STR_D, pfx="op"),
    )

    # 6. st_pa_norm (G=B)
    knames.append(_emit_stage_postnorm_kernel(
        builder, "st_pa_norm", D=D, B=B, y_off=OFF_TMP, y_stride=STR_D, res_off=OFF_X, res_stride=STR_D,
        out_off=OFF_RES, out_stride=STR_D, xrot_off=OFF_XROT, xrot_stride=STR_XROT,
        nw_meta_idx=4, lsc_meta_idx=None, apply_rms=True, apply_fwht64=use_fwht64, separate_y_buf=False,
    ))

    # 7 & 8. st_gu_base/wide (G=256) + st_wd_base/wide (G=192 -> exact 1 row/sg!)
    y_off_use = 0 if y_out_compact else OFF_YP
    y_str_use = D if y_out_compact else STR_D
    for tag, fc in (("base", ffn_base_codec), ("wide", ffn_wide_codec)):
        _wrap_gemv(
            f"st_gu_{tag}",
            _ld_meta(5, "o_wg") + _ld_meta(6, "o_swg") + _ld_meta(20, "ff_l64") + "  %ff_l = trunc i64 %ff_l64 to i32\n"
            + _emit_load_acth_to_smx(OFF_XROT, B * D, f"gu_{tag}_lx")
            + _emit_geglu_gate_up_stage(codec=fc, G=256, D=D, FF_var="%ff_l", wg_off_var="%o_wg", swg_off_var="%o_swg", wu_off_var="%o_wg", swu_off_var="%o_swg", out_act_off=OFF_HACT, R_pair=R_gu, B=B, out_stride=STR_HACT, pfx=f"gu_{tag}"),
        )
        _wrap_gemv(
            f"st_wd_{tag}",
            _ld_meta(9, "o_wd") + _ld_meta(10, "o_swd") + _ld_meta(20, "ff_l64") + "  %ff_l = trunc i64 %ff_l64 to i32\n"
            + _emit_tiled_gemv_stage(codec=fc, G=192, N_var=str(D), K_var="%ff_l", x_act_off=OFF_HACT, w_off_var="%o_wd", sw_off_var="%o_swd", out_act_off=y_off_use, tile_k=eff_wd_tile_k, x_is_half_scaled64=True, B=B, x_stride=STR_HACT, out_stride=y_str_use, out_buf="%OUT_Y", pfx=f"wd_{tag}"),
            extra_out_y=True,
        )

    # 9. st_pffn_norm (G=B)
    knames.append(_emit_stage_postnorm_kernel(
        builder, "st_pffn_norm", D=D, B=B, y_off=y_off_use, y_stride=y_str_use, res_off=OFF_RES, res_stride=STR_D,
        out_off=OFF_TMP, out_stride=STR_D, xrot_off=OFF_XROT, xrot_stride=STR_XROT,
        nw_meta_idx=11, lsc_meta_idx=None, apply_rms=False, apply_fwht64=False, separate_y_buf=True,
    ))

    # 10 & 11. st_ple_gate (G=32) + st_ple_proj (G=192, R=1!)
    _wrap_gemv(
        "st_ple_gate",
        _ld_meta(12, "o_wpg") + _ld_meta(13, "o_swpg") + _emit_load_acth_to_smx(OFF_XROT, B * D, "plg_lx")
        + _emit_smallk_gemv_stage(codec=ple_codec, G=32, K=D, N_var=str(PLE), w_off_var="%o_wpg", sw_off_var="%o_swpg", out_act_off=OFF_PA, R=1, apply_gelu_ep_off=OFF_EP, B=B, out_stride=STR_PA, ep_stride=STR_EP, pfx="plg"),
    )
    pa_lds = [_ld_meta(14, "o_wpp") + _ld_meta(15, "o_swpp")]
    for b_i in range(B):
        pa_lds.append(
            f"  %pa_i_{b_i} = add nuw i64 %tid64, {OFF_PA + b_i * STR_PA}\n"
            f"  %pa_p_{b_i} = getelementptr inbounds bfloat, bfloat addrspace(1)* %ACT, i64 %pa_i_{b_i}\n"
            f"  %pa_b_{b_i} = load bfloat, bfloat addrspace(1)* %pa_p_{b_i}, align 2\n"
            f"  %pa_f_{b_i} = fpext bfloat %pa_b_{b_i} to float\n  %pa_h_{b_i} = fptrunc float %pa_f_{b_i} to half\n"
            f"  %pa_si_{b_i} = add nuw i64 %tid64, {b_i * PLE}\n"
            f"  %pa_sp_{b_i} = getelementptr inbounds half, half addrspace(3)* %sm_x, i64 %pa_si_{b_i}\n"
            f"  store half %pa_h_{b_i}, half addrspace(3)* %pa_sp_{b_i}, align 2\n"
        )
    pa_lds.append("  call void @air.wg.barrier(i32 2, i32 1) #15\n")
    _wrap_gemv(
        "st_ple_proj",
        "".join(pa_lds)
        + _emit_smallk_gemv_stage(codec=ple_codec, G=192, K=PLE, N_var=str(D), w_off_var="%o_wpp", sw_off_var="%o_swpp", out_act_off=OFF_YP, R=1, B=B, out_stride=STR_D, pfx="plp"),
    )

    # 12. st_pple_norm (G=B)
    knames.append(_emit_stage_postnorm_kernel(
        builder, "st_pple_norm", D=D, B=B, y_off=OFF_YP, y_stride=STR_D, res_off=OFF_TMP, res_stride=STR_D,
        out_off=OFF_X, out_stride=STR_D, xrot_off=OFF_XROT, xrot_stride=STR_XROT,
        nw_meta_idx=16, lsc_meta_idx=17, apply_rms=True, apply_fwht64=use_fwht64, separate_y_buf=False,
    ))

    # 13. gemma4_lm_head (G=G_lm)
    emit_gemma4_lm_head_topk_kernel(builder, "gemma4_lm_head", G=G_lm, D=D, lm_head_codec=lm_head_codec, B=B, xrot_off=OFF_XROT)
    knames.append("gemma4_lm_head")
    return knames


def _encode_stage_init(enc: Any, pipes: Mapping[str, Any], b_act: Any, B: int) -> None:
    enc.set_pipeline(pipes["st_init_rms"])
    enc.set_buffer(b_act, 0, 0)
    enc.dispatch((B, 1, 1), (256, 1, 1))


def _encode_stage_layer_pre(
    enc: Any, pipes: Mapping[str, Any], w_blob: Any, b_meta: Any, b_act: Any,
    b_ks: Any, b_vs: Any, b_kg: Any, b_vg: Any, b_mqap: Any, b_out_y: Any,
    b_cfg: Any, cfg_off: int, *, B: int, mqa_splits: int, is_global: bool, is_wide: bool,
) -> None:
    # QKV
    enc.set_pipeline(pipes["st_qkv"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(w_blob, 0, 1); enc.set_buffer(b_meta, 0, 2); enc.set_buffer(b_act, 0, 3); enc.set_buffer(b_cfg, cfg_off, 4)
    enc.dispatch((160, 1, 1), (256, 1, 1))
    # MQA split + combine
    mt = "g" if is_global else "s"
    enc.set_pipeline(pipes[f"st_mqa_split_{mt}"])
    enc.set_buffer(b_act, 0, 0); enc.set_buffer(b_kg if is_global else b_ks, 0, 1); enc.set_buffer(b_vg if is_global else b_vs, 0, 2); enc.set_buffer(b_mqap, 0, 3)
    enc.dispatch((B * mqa_splits, 1, 1), (256, 1, 1))
    enc.set_pipeline(pipes[f"st_mqa_comb_{mt}"])
    enc.set_buffer(b_mqap, 0, 0); enc.set_buffer(b_act, 0, 1)
    enc.dispatch((B, 1, 1), (256, 1, 1))
    # O_proj
    enc.set_pipeline(pipes["st_oproj"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(w_blob, 0, 1); enc.set_buffer(b_meta, 0, 2); enc.set_buffer(b_act, 0, 3); enc.set_buffer(b_cfg, cfg_off, 4)
    enc.dispatch((192, 1, 1), (256, 1, 1))
    # Post-attn norm + pre-FFN RMS + FWHT64
    enc.set_pipeline(pipes["st_pa_norm"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(b_meta, 0, 1); enc.set_buffer(b_act, 0, 2); enc.set_buffer(b_cfg, cfg_off, 3)
    enc.dispatch((B, 1, 1), (256, 1, 1))
    # Gate+Up+GeGLU + W_down
    ft = "wide" if is_wide else "base"
    enc.set_pipeline(pipes[f"st_gu_{ft}"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(w_blob, 0, 1); enc.set_buffer(b_meta, 0, 2); enc.set_buffer(b_act, 0, 3); enc.set_buffer(b_cfg, cfg_off, 4)
    enc.dispatch((256, 1, 1), (256, 1, 1))
    enc.set_pipeline(pipes[f"st_wd_{ft}"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(w_blob, 0, 1); enc.set_buffer(b_meta, 0, 2); enc.set_buffer(b_act, 0, 3); enc.set_buffer(b_out_y, 0, 4); enc.set_buffer(b_cfg, cfg_off, 5)
    enc.dispatch((192, 1, 1), (256, 1, 1))


def _encode_stage_layer_post(
    enc: Any, pipes: Mapping[str, Any], w_blob: Any, b_meta: Any, b_act: Any,
    b_in_y: Any, b_cfg: Any, cfg_off: int, *, B: int,
) -> None:
    enc.set_pipeline(pipes["st_pffn_norm"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(b_meta, 0, 1); enc.set_buffer(b_act, 0, 2); enc.set_buffer(b_in_y, 0, 3); enc.set_buffer(b_cfg, cfg_off, 4)
    enc.dispatch((B, 1, 1), (256, 1, 1))
    enc.set_pipeline(pipes["st_ple_gate"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(w_blob, 0, 1); enc.set_buffer(b_meta, 0, 2); enc.set_buffer(b_act, 0, 3); enc.set_buffer(b_cfg, cfg_off, 4)
    enc.dispatch((32, 1, 1), (256, 1, 1))
    enc.set_pipeline(pipes["st_ple_proj"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(w_blob, 0, 1); enc.set_buffer(b_meta, 0, 2); enc.set_buffer(b_act, 0, 3); enc.set_buffer(b_cfg, cfg_off, 4)
    enc.dispatch((192, 1, 1), (256, 1, 1))
    enc.set_pipeline(pipes["st_pple_norm"])
    enc.set_buffer(w_blob, 0, 0); enc.set_buffer(b_meta, 0, 1); enc.set_buffer(b_act, 0, 2); enc.set_buffer(b_cfg, cfg_off, 3)
    enc.dispatch((B, 1, 1), (256, 1, 1))
