# SPDX-License-Identifier: Apache-2.0
"""Compiled Metal 4 graphs for logits stats/sampling, literal top-p AG-cache, and resident WWL/Sinkhorn compare.

Every compute operation lowers AOT through `torch.export` + `compile_fx_to_metal` onto
`libmesh-graph.dylib` (Metal 4). Zero eager PyTorch compute ops, zero `.to("mps")`,
zero NumPy, zero CPU bfloat16 allocations or KV decoding.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import struct
import threading
from typing import Any

import torch

from .fx_metal import CompiledFXMetal, compile_fx_to_metal


def _next_pow2(n: int, *, min_val: int = 1) -> int:
    v = max(int(min_val), int(n))
    p = 1
    while p < v:
        p <<= 1
    return p


def _float_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _snap_f32(val: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _u32_to_i32(val: int) -> int:
    v = int(val) & 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


def _lru_put(cache: OrderedDict[Any, CompiledFXMetal], key: Any, cg: CompiledFXMetal, max_size: int) -> None:
    cache[key] = cg
    cache.move_to_end(key)
    while len(cache) > max_size:
        _old_k, old_cg = cache.popitem(last=False)
        try:
            old_cg.close()
        except Exception:
            pass


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.bfloat16:
        return 2
    raise TypeError(f"Unsupported Metal feature dtype: {dt}")


def validate_csr_invariants(
    row_ptr: torch.Tensor,
    key_idx: torch.Tensor,
    edge_mass: torch.Tensor,
    *,
    expected_c: int | None = None,
    expected_nq: int | None = None,
) -> int:
    """Strictly validate canonical monotone CSR invariants before GPU dispatch."""
    if row_ptr.ndim != 2 or row_ptr.dtype != torch.int32:
        raise ValueError(f"ag_row_ptr must be int32 [C, N_q+1], got shape={tuple(row_ptr.shape)} dtype={row_ptr.dtype}")
    if key_idx.ndim != 1 or key_idx.dtype != torch.int32:
        raise ValueError(f"ag_key_idx must be int32 [E], got shape={tuple(key_idx.shape)} dtype={key_idx.dtype}")
    if edge_mass.ndim != 1 or edge_mass.dtype != torch.float32:
        raise ValueError(f"ag_mass must be float32 [E], got shape={tuple(edge_mass.shape)} dtype={edge_mass.dtype}")
    e_len = int(key_idx.shape[0])
    if int(edge_mass.shape[0]) != e_len:
        raise ValueError(f"ag_key_idx length ({e_len}) != ag_mass length ({int(edge_mass.shape[0])})")
    c_ch, np1 = int(row_ptr.shape[0]), int(row_ptr.shape[1])
    if np1 < 1:
        raise ValueError(f"ag_row_ptr must have N_q+1 >= 1 columns, got {np1}")
    if expected_c is not None and c_ch != int(expected_c):
        raise ValueError(f"ag_row_ptr channel dim {c_ch} != expected {expected_c}")
    if expected_nq is not None and (np1 - 1) != int(expected_nq):
        raise ValueError(f"ag_row_ptr query dim {np1 - 1} != expected {expected_nq}")

    rows = row_ptr.tolist()
    prev = 0
    for c_idx, r in enumerate(rows):
        if int(r[0]) != prev:
            raise ValueError(
                f"ag_row_ptr[{c_idx}, 0] must equal previous terminal offset {prev} (no orphan edges), got {r[0]}"
            )
        for v in r:
            iv = int(v)
            if iv < prev or iv < 0 or iv > e_len:
                raise ValueError(
                    f"ag_row_ptr is non-monotone or out of bounds at channel {c_idx}: "
                    f"prev={prev}, cur={iv}, E={e_len}"
                )
            prev = iv
    if prev != e_len:
        raise ValueError(f"ag_row_ptr final offset ({prev}) != edge array length ({e_len})")
    return e_len


# ============================================================================
# 1. Compiled Metal 4 Logits Stats + Philox Sampler (MG_OP_LOGITS_STATS_SAMPLE)
# ============================================================================

class _LogitsStatsSampleModule(torch.nn.Module):
    def __init__(self, vocab_size: int, top_k: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.top_k = int(top_k)

    def forward(
        self,
        logits: torch.Tensor,
        temps: torch.Tensor,
        target_ids: torch.Tensor,
        seeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.ops.mesh.logits_stats_sample(
            logits, temps, target_ids, seeds, self.vocab_size, self.top_k
        )


class CompiledLogitsStatsSampler:
    """Cached compiled Metal 4 logits stats + Philox Gumbel-max sampler (zero eager PyTorch)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        comm_prefix: str = "lg_stats",
        max_cached_graphs: int = 32,
    ) -> None:
        if int(vocab_size) <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        self.vocab_size = int(vocab_size)
        self.comm_prefix = str(comm_prefix)
        self.max_cached_graphs = max(4, int(max_cached_graphs))
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[int, int, int, int], CompiledFXMetal] = OrderedDict()
        self._rng_counter: int = 1

    def _next_seed_pair(self, seed: int | None = None) -> tuple[int, int]:
        with self._lock:
            ctr = self._rng_counter
            self._rng_counter += 1
        if seed is None:
            return (0x9E3779B9 ^ (ctr * 0x85EBCA6B)) & 0xFFFFFFFF, (ctr * 0xC2B2AE35) & 0xFFFFFFFF
        s = int(seed) & 0xFFFFFFFFFFFFFFFF
        return (s & 0xFFFFFFFF), ((s >> 32) ^ (ctr * 0x9E3779B9)) & 0xFFFFFFFF

    def _get_graph(self, b_cap: int, v_stride: int, top_k: int, is_f32: bool) -> CompiledFXMetal:
        key = (int(b_cap), int(v_stride), int(top_k), 1 if is_f32 else 0)
        with self._lock:
            cg = self._cache.get(key)
            if cg is not None:
                self._cache.move_to_end(key)
                return cg
        dt = torch.float32 if is_f32 else torch.bfloat16
        with torch.device("meta"):
            mod = _LogitsStatsSampleModule(self.vocab_size, top_k).eval()
            meta_in = (
                torch.empty((b_cap, v_stride), dtype=dt, device="meta"),
                torch.empty((b_cap,), dtype=torch.float32, device="meta"),
                torch.empty((b_cap,), dtype=torch.int32, device="meta"),
                torch.empty((b_cap, 2), dtype=torch.int32, device="meta"),
            )
        ep = torch.export.export(mod, meta_in)
        tag = f"{self.comm_prefix}_b{b_cap}_vs{v_stride}_k{top_k}_f{int(is_f32)}"
        cg = compile_fx_to_metal(ep, world_size=1, rank=0, comm_id=tag)
        with self._lock:
            existing = self._cache.get(key)
            if existing is not None:
                cg.close()
                self._cache.move_to_end(key)
                return existing
            _lru_put(self._cache, key, cg, self.max_cached_graphs)
            return cg

    def run_batch(
        self,
        logits_2d: torch.Tensor,
        *,
        temperatures: list[float] | None = None,
        target_ids: list[int] | None = None,
        seed_pairs: list[tuple[int, int]] | None = None,
        top_k: int = 0,
    ) -> tuple[list[int], list[tuple[float, float, float, float]], list[list[int]] | None, list[list[float]] | None]:
        """Run exact Metal 4 softmax stats + sampling + optional top-k on `[B, V_stride]` logits."""
        if logits_2d.ndim == 1:
            lg = logits_2d.unsqueeze(0)
        elif logits_2d.ndim == 2:
            lg = logits_2d
        else:
            raise ValueError(f"CompiledLogitsStatsSampler expects 1D or 2D logits, got {tuple(logits_2d.shape)}")
        b_act = int(lg.shape[0])
        v_stride = int(lg.shape[1])
        if b_act <= 0:
            raise ValueError("CompiledLogitsStatsSampler requires B >= 1")
        if v_stride < self.vocab_size:
            raise ValueError(f"logits V_stride ({v_stride}) < vocab_size ({self.vocab_size})")
        is_f32 = lg.dtype == torch.float32
        if not is_f32 and lg.dtype != torch.bfloat16:
            raise TypeError(f"CompiledLogitsStatsSampler expects bf16 or f32 logits, got {lg.dtype}")

        b_cap = _next_pow2(b_act, min_val=1)
        k_req = max(0, min(64, int(top_k), self.vocab_size))

        if temperatures is not None:
            t_list: list[float] = []
            for ti, raw_t in enumerate(temperatures):
                if isinstance(raw_t, bool):
                    raise ValueError(f"temperatures[{ti}] must be a float >= 0.0, not bool")
                tv = float(raw_t)
                if not math.isfinite(tv) or tv < 0.0 or tv > 3.4028234663852886e38:
                    raise ValueError(
                        f"temperatures[{ti}] must be a finite FP32-representable float >= 0.0, got {raw_t!r}"
                    )
                if tv > 0.0 and tv < 1.401298464324817e-45:
                    raise ValueError(
                        f"temperatures[{ti}] is positive but underflows FP32 to 0.0, got {raw_t!r}"
                    )
                t_list.append(tv)
        else:
            t_list = [0.0] * b_act
        tg_list = [int(x) for x in target_ids] if target_ids is not None else [-1] * b_act
        if len(t_list) != b_act or len(tg_list) != b_act:
            raise ValueError(f"temperatures ({len(t_list)}) / target_ids ({len(tg_list)}) must match B={b_act}")
        if seed_pairs is not None:
            if len(seed_pairs) != b_act:
                raise ValueError(f"seed_pairs ({len(seed_pairs)}) must match B={b_act}")
            sd_list = list(seed_pairs)
        else:
            sd_list = [self._next_seed_pair(None) for _ in range(b_act)]

        key = (int(b_cap), int(v_stride), int(k_req), 1 if is_f32 else 0)
        compiled_new: CompiledFXMetal | None = None
        while True:
            with self._lock:
                cg = self._cache.get(key)
                if cg is not None:
                    if compiled_new is not None:
                        compiled_new.close()
                        compiled_new = None
                    self._cache.move_to_end(key)
                elif compiled_new is not None:
                    cg = compiled_new
                    compiled_new = None
                    _lru_put(self._cache, key, cg, self.max_cached_graphs)
                else:
                    cg = None

                if cg is not None:
                    lg_buf = cg.state_view("logits")
                    lg_buf[:b_act].copy_(lg)
                    if b_act < b_cap:
                        lg_buf[b_act:].zero_()

                    tp_buf = cg.state_view("temps")
                    tg_buf = cg.state_view("target_ids")
                    sd_buf = cg.state_view("seeds")
                    tp_buf[:b_act].copy_(torch.tensor(t_list, dtype=torch.float32))
                    tg_buf[:b_act].copy_(torch.tensor(tg_list, dtype=torch.int32))
                    sd_i32 = [[_u32_to_i32(a), _u32_to_i32(b)] for a, b in sd_list]
                    sd_buf[:b_act].copy_(torch.tensor(sd_i32, dtype=torch.int32))
                    if b_act < b_cap:
                        tp_buf[b_act:].zero_()
                        tg_buf[b_act:].fill_(-1)
                        sd_buf[b_act:].zero_()

                    cg.run(n_steps=1, warm_steps=0)
                    outs = cg.output_views()
                    tok_ids = [int(x) for x in outs[0][:b_act].tolist()]
                    raw_stats = outs[1][:b_act].tolist()
                    stats = [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in raw_stats]
                    if k_req > 0:
                        t_ids = [[int(x) for x in row] for row in outs[2][:b_act, :k_req].tolist()]
                        t_lps = [[float(x) for x in row] for row in outs[3][:b_act, :k_req].tolist()]
                    else:
                        t_ids = None
                        t_lps = None
                    return tok_ids, stats, t_ids, t_lps

            dt = torch.float32 if is_f32 else torch.bfloat16
            with torch.device("meta"):
                mod = _LogitsStatsSampleModule(self.vocab_size, k_req).eval()
                meta_in = (
                    torch.empty((b_cap, v_stride), dtype=dt, device="meta"),
                    torch.empty((b_cap,), dtype=torch.float32, device="meta"),
                    torch.empty((b_cap,), dtype=torch.int32, device="meta"),
                    torch.empty((b_cap, 2), dtype=torch.int32, device="meta"),
                )
            ep = torch.export.export(mod, meta_in)
            tag = f"{self.comm_prefix}_b{b_cap}_vs{v_stride}_k{k_req}_f{int(is_f32)}"
            compiled_new = compile_fx_to_metal(ep, world_size=1, rank=0, comm_id=tag)

    def sample_one(
        self,
        logits_1d: torch.Tensor,
        temperature: float,
        *,
        seed_pair: tuple[int, int] | None = None,
        target_id: int = -1,
    ) -> tuple[int, float, float, float, float]:
        sp = seed_pair if seed_pair is not None else self._next_seed_pair(None)
        toks, stats, _, _ = self.run_batch(
            logits_1d,
            temperatures=[temperature],
            target_ids=[int(target_id)],
            seed_pairs=[sp],
            top_k=0,
        )
        lse, ent, tgt_lp, samp_lp = stats[0]
        return toks[0], lse, ent, tgt_lp, samp_lp

    def surprisal_and_entropy(self, logits_1d: torch.Tensor, target_id: int) -> tuple[float, float]:
        _, stats, _, _ = self.run_batch(
            logits_1d,
            temperatures=[0.0],
            target_ids=[int(target_id)],
            top_k=0,
        )
        _lse, ent, tgt_lp, _samp_lp = stats[0]
        return float(-tgt_lp), float(ent)

    def logprobs_and_entropy_batch(
        self,
        logits_2d: torch.Tensor,
        target_ids: list[int],
    ) -> tuple[list[float], list[float]]:
        _, stats, _, _ = self.run_batch(
            logits_2d,
            temperatures=[0.0] * len(target_ids),
            target_ids=[int(t) for t in target_ids],
            top_k=0,
        )
        return [float(r[2]) for r in stats], [float(r[1]) for r in stats]

    def top_logprobs(
        self,
        logits_1d: torch.Tensor,
        chosen_id: int,
        top_k: int,
    ) -> tuple[float, list[int], list[float]]:
        k_req = max(1, min(64, int(top_k), self.vocab_size))
        _, stats, t_ids, t_lps = self.run_batch(
            logits_1d,
            temperatures=[0.0],
            target_ids=[int(chosen_id)],
            top_k=k_req,
        )
        assert t_ids is not None and t_lps is not None
        return float(stats[0][2]), t_ids[0], t_lps[0]

    def close(self) -> None:
        with self._lock:
            for cg in self._cache.values():
                try:
                    cg.close()
                except Exception:
                    pass
            self._cache.clear()


# ============================================================================
# 1b. Compiled Metal 4 Tensor Parity Reduction (zero eager CPU PyTorch!)
# ============================================================================

class _TensorParityModule(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.ops.mesh.tensor_parity_check(a, b)


class CompiledTensorParity:
    """Compiled Metal 4 exact FP32 [dot, norm_a_sq, norm_b_sq, max_abs] reduction."""

    def __init__(self, *, max_cached_graphs: int = 16) -> None:
        self.max_cached_graphs = max(4, int(max_cached_graphs))
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[int, int, int], CompiledFXMetal] = OrderedDict()

    def compare(self, a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
        """Return `(cosine_sim, max_abs_diff)` computed natively on Metal 4."""
        af = a.reshape(-1).contiguous()
        bf = b.reshape(-1).contiguous()
        n = int(af.numel())
        if int(bf.numel()) != n:
            raise ValueError(f"Parity tensors must have equal element count: {n} vs {int(bf.numel())}")
        if n == 0:
            return 1.0, 0.0
        adt = af.dtype
        bdt = bf.dtype
        key = (n, _dtype_code(adt), _dtype_code(bdt))
        compiled_new: CompiledFXMetal | None = None
        while True:
            with self._lock:
                cg = self._cache.get(key)
                if cg is not None:
                    if compiled_new is not None:
                        compiled_new.close()
                        compiled_new = None
                    self._cache.move_to_end(key)
                elif compiled_new is not None:
                    cg = compiled_new
                    compiled_new = None
                    _lru_put(self._cache, key, cg, self.max_cached_graphs)
                else:
                    cg = None

                if cg is not None:
                    cg.state_view("a").copy_(af)
                    cg.state_view("b").copy_(bf)
                    cg.run(n_steps=1, warm_steps=0)
                    vals = [float(x) for x in cg.output_views()[0].tolist()]
                    break

            with torch.device("meta"):
                mod = _TensorParityModule().eval()
                meta_in = (
                    torch.empty((n,), dtype=adt, device="meta"),
                    torch.empty((n,), dtype=bdt, device="meta"),
                )
            ep = torch.export.export(mod, meta_in)
            compiled_new = compile_fx_to_metal(ep, world_size=1, rank=0, comm_id=f"ag_par_{n}_{key[1]}_{key[2]}")
        dot, na_sq, nb_sq, max_abs = vals[0], vals[1], vals[2], vals[3]
        denom = math.sqrt(max(na_sq, 1e-24)) * math.sqrt(max(nb_sq, 1e-24))
        return float(dot / denom), float(max_abs)

    def close(self) -> None:
        with self._lock:
            for cg in self._cache.values():
                try:
                    cg.close()
                except Exception:
                    pass
            self._cache.clear()


# ============================================================================
# 2. Compiled Metal 4 Literal Top-p AG-Cache Extractor (MG_OP_PAGED_TOPP_AGCACHE)
# ============================================================================

class _PagedToppPass1Module(torch.nn.Module):
    def __init__(
        self,
        *,
        n_kv_heads: int,
        page_size: int,
        n_vis_cap: int,
        scale: float,
    ) -> None:
        super().__init__()
        self.n_kv_heads = int(n_kv_heads)
        self.page_size = int(page_size)
        self.n_vis_cap = int(n_vis_cap)
        self.scale = float(scale)

    def forward(
        self,
        q_in: torch.Tensor,
        r_in: torch.Tensor,
        s_in: torch.Tensor,
        kv_pools: torch.Tensor,
        page_codecs: torch.Tensor,
        page_offsets: torch.Tensor,
        block_table: torch.Tensor,
        rel_proj: torch.Tensor,
        q_positions: torch.Tensor,
        rt_cfg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.ops.mesh.paged_topp_agcache_pass1(
            q_in, r_in, s_in, kv_pools, page_codecs, page_offsets, block_table, rel_proj, q_positions, rt_cfg,
            self.n_kv_heads, self.page_size, 0, self.n_vis_cap, 0, 0, 0, self.scale, 1.0,
        )


class _PagedToppPass2Module(torch.nn.Module):
    def __init__(
        self,
        *,
        n_kv_heads: int,
        page_size: int,
        e_cap: int,
    ) -> None:
        super().__init__()
        self.n_kv_heads = int(n_kv_heads)
        self.page_size = int(page_size)
        self.e_cap = int(e_cap)

    def forward(
        self,
        ag_probs: torch.Tensor,
        ag_tau: torch.Tensor,
        ag_row_ptr: torch.Tensor,
        gate_in: torch.Tensor,
        kv_pools: torch.Tensor,
        page_codecs: torch.Tensor,
        page_offsets: torch.Tensor,
        block_table: torch.Tensor,
        rt_cfg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.ops.mesh.paged_topp_agcache_pass2(
            ag_probs, ag_tau, ag_row_ptr, gate_in, kv_pools, page_codecs, page_offsets, block_table, rt_cfg,
            self.n_kv_heads, self.page_size, 0, 0, 0, self.e_cap,
        )


def validate_agcache_top_p(raw: Any) -> float:
    """Strictly validate literal top-p threshold `0 < top_p <= 1.0` and return exact FP32 threshold."""
    if isinstance(raw, bool):
        raise ValueError("agcache_top_p must be a float in (0, 1], not bool")
    try:
        val = float(raw)
    except Exception as exc:
        raise ValueError(f"agcache_top_p must be a finite float in (0, 1], got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"agcache_top_p must satisfy 0 < top_p <= 1.0, got {val!r}")
    f32 = _snap_f32(val)
    if val < 1.0 and f32 >= 1.0:
        raise ValueError(
            f"agcache_top_p={val!r} is strictly < 1.0 but rounds to 1.0 in FP32; "
            "pass 1.0 explicitly or a value <= 0.99999994"
        )
    if f32 <= 0.0 or not math.isfinite(f32):
        raise ValueError(f"agcache_top_p={val!r} underflows to 0.0 in FP32")
    return f32


class CompiledPagedToppAgcache:
    """Zero-copy compiled Metal 4 literal-top-p AG-cache extractor bound to a compiled Inkling-2 bundle.

    Shares live `kv_pools`/`local_kv_pools`/`page_codecs`/`page_offsets` zero-copy with
    `bundle["decode"]`, streams queries in bounded chunks (`q_chunk`), emits native Apple Silicon
    FP16 (`half`) cut readouts (ZERO CPU BF16!), and caches bounded power-of-2 buckets.
    """

    def __init__(self, bundle: dict[str, Any], *, q_chunk: int = 32, max_cached_graphs: int = 32) -> None:
        self.bundle = bundle
        self.cfg = bundle["config"]
        self.cg_dec: CompiledFXMetal = bundle["decode"]
        self.q_chunk = max(1, int(q_chunk))
        self.max_cached_graphs = max(4, int(max_cached_graphs))
        self.page_size = int(bundle.get("page_size", 16))
        self.swa_split_kv = bool(bundle.get("swa_split_kv", False))
        self.compact_slots = bool(bundle.get("compact_kv_slots", False))
        self.local_set = set(self.cfg.local_layer_ids)
        self.window_cfg = int(self.cfg.sliding_window_size)
        self.rel_ext_cfg = int(self.cfg.rel_extent)
        self.n_visits = int(self.cfg.num_layer_visits)
        self.n_q = int(self.cfg.num_attention_heads)
        self.n_kv = int(self.cfg.num_key_value_heads)
        self.head_dim = int(self.cfg.head_dim)
        self.d_rel = int(self.cfg.d_rel)
        self.scale = self.head_dim ** -0.5

        # Enforce exact Metal kernel tile invariants up front!
        if self.head_dim <= 0 or self.head_dim > 128 or (self.head_dim % 64) != 0:
            raise ValueError(f"CompiledPagedToppAgcache requires head_dim in {{64, 128}}, got {self.head_dim}")
        if self.d_rel < 0 or self.d_rel > 32:
            raise ValueError(f"CompiledPagedToppAgcache requires 0 <= d_rel <= 32, got {self.d_rel}")
        if self.n_kv <= 0 or self.n_q <= 0 or (self.n_q % self.n_kv) != 0:
            raise ValueError(f"CompiledPagedToppAgcache requires H_q % H_kv == 0, got H_q={self.n_q}, H_kv={self.n_kv}")

        self._lock = threading.RLock()
        self._pass1_cache: OrderedDict[tuple[bool, int, int, int], CompiledFXMetal] = OrderedDict()
        self._pass2_cache: OrderedDict[tuple[bool, int, int, int], CompiledFXMetal] = OrderedDict()
        self._parity = CompiledTensorParity()

    def _pool_keys(self, is_local: bool) -> tuple[str, str, str, int]:
        if self.swa_split_kv and is_local and "local_kv_pools" in self.cg_dec._state_meta:
            pool_t = self.cg_dec.state_view("local_kv_pools")
            return "local_kv_pools", "local_page_codecs", "local_page_offsets", int(pool_t.shape[0])
        pool_t = self.cg_dec.state_view("kv_pools")
        return "kv_pools", "page_codecs", "page_offsets", int(pool_t.shape[0])

    def _get_pass1(self, *, is_local: bool, q_cap: int, n_vis_cap: int, rel_ext: int) -> CompiledFXMetal:
        key = (bool(is_local), int(q_cap), int(n_vis_cap), int(rel_ext))
        with self._lock:
            cg = self._pass1_cache.get(key)
            if cg is not None:
                self._pass1_cache.move_to_end(key)
                return cg
        pool_k, pc_k, po_k, _ = self._pool_keys(is_local)
        pool_v = self.cg_dec.state_view(pool_k)
        pc_v = self.cg_dec.state_view(pc_k)
        po_v = self.cg_dec.state_view(po_k)
        max_pages = int(self.cg_dec.state_view("block_table").shape[-1])
        with torch.device("meta"):
            mod = _PagedToppPass1Module(
                n_kv_heads=self.n_kv,
                page_size=self.page_size,
                n_vis_cap=n_vis_cap,
                scale=self.scale,
            ).eval()
            meta_in = (
                torch.empty((q_cap, self.n_q, self.head_dim), dtype=torch.bfloat16, device="meta"),
                torch.empty((q_cap, self.n_q, self.d_rel), dtype=torch.bfloat16, device="meta"),
                torch.empty((q_cap, self.n_q), dtype=torch.bfloat16, device="meta"),
                torch.empty(tuple(pool_v.shape), dtype=torch.uint8, device="meta"),
                torch.empty(tuple(pc_v.shape), dtype=torch.uint8, device="meta"),
                torch.empty(tuple(po_v.shape), dtype=torch.int64, device="meta"),
                torch.empty((max_pages,), dtype=torch.int32, device="meta"),
                torch.empty((self.d_rel, rel_ext), dtype=torch.bfloat16, device="meta"),
                torch.empty((q_cap,), dtype=torch.int32, device="meta"),
                torch.empty((12,), dtype=torch.int32, device="meta"),
            )
        ep = torch.export.export(mod, meta_in)
        share_map = {
            "kv_pools": (self.cg_dec, pool_k),
            "page_codecs": (self.cg_dec, pc_k),
            "page_offsets": (self.cg_dec, po_k),
        }
        tag = f"ag_topp_p1_l{int(is_local)}_q{q_cap}_nv{n_vis_cap}_re{rel_ext}"
        cg = compile_fx_to_metal(ep, world_size=1, rank=0, comm_id=tag, shared_buffers=share_map)
        with self._lock:
            _lru_put(self._pass1_cache, key, cg, self.max_cached_graphs)
        return cg

    def _get_pass2(self, *, is_local: bool, q_cap: int, n_vis_cap: int, e_cap: int) -> CompiledFXMetal:
        key = (bool(is_local), int(q_cap), int(n_vis_cap), int(e_cap))
        with self._lock:
            cg = self._pass2_cache.get(key)
            if cg is not None:
                self._pass2_cache.move_to_end(key)
                return cg
        pool_k, pc_k, po_k, _ = self._pool_keys(is_local)
        pool_v = self.cg_dec.state_view(pool_k)
        pc_v = self.cg_dec.state_view(pc_k)
        po_v = self.cg_dec.state_view(po_k)
        max_pages = int(self.cg_dec.state_view("block_table").shape[-1])
        with torch.device("meta"):
            mod = _PagedToppPass2Module(
                n_kv_heads=self.n_kv,
                page_size=self.page_size,
                e_cap=e_cap,
            ).eval()
            meta_in = (
                torch.empty((q_cap, self.n_q, n_vis_cap), dtype=torch.float32, device="meta"),
                torch.empty((q_cap, self.n_q), dtype=torch.float32, device="meta"),
                torch.empty((q_cap, self.n_q), dtype=torch.int32, device="meta"),
                torch.empty((q_cap, self.n_q, self.head_dim), dtype=torch.bfloat16, device="meta"),
                torch.empty(tuple(pool_v.shape), dtype=torch.uint8, device="meta"),
                torch.empty(tuple(pc_v.shape), dtype=torch.uint8, device="meta"),
                torch.empty(tuple(po_v.shape), dtype=torch.int64, device="meta"),
                torch.empty((max_pages,), dtype=torch.int32, device="meta"),
                torch.empty((12,), dtype=torch.int32, device="meta"),
            )
        ep = torch.export.export(mod, meta_in)
        share_map = {
            "kv_pools": (self.cg_dec, pool_k),
            "page_codecs": (self.cg_dec, pc_k),
            "page_offsets": (self.cg_dec, po_k),
        }
        tag = f"ag_topp_p2_l{int(is_local)}_q{q_cap}_nv{n_vis_cap}_ec{e_cap}"
        cg = compile_fx_to_metal(ep, world_size=1, rank=0, comm_id=tag, shared_buffers=share_map)
        with self._lock:
            _lru_put(self._pass2_cache, key, cg, self.max_cached_graphs)
        return cg

    def extract_literal_top_p(
        self,
        *,
        q_steps: torch.Tensor,
        r_steps: torch.Tensor,
        s_steps: torch.Tensor,
        gate_steps: torch.Tensor,
        query_positions: list[int],
        prefix_len: int,
        total_seq_len: int,
        phys_pages: list[int],
        local_phys_pages: list[int] | None = None,
        local_pad_page: int | None = None,
        top_p: float = 0.9,
        include_ov_prefix: bool = True,
        store_cut_readouts: bool = True,
        verify_attn_g: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Extract exact literal-top-p CSR AG-cache & FP16 per-cut readouts on Metal 4 (zero eager PyTorch)."""
        p_val = validate_agcache_top_p(top_p)
        k_q = len(query_positions)
        n_v = self.n_visits
        n_q = self.n_q
        d_dim = self.head_dim

        has_suffix_queries = bool(k_q > 0 and max(query_positions) >= int(prefix_len))
        ag_stats = torch.zeros((n_v, n_q, k_q, 4), dtype=torch.float32)
        ag_cut_mass = torch.zeros((n_v, n_q, k_q, 2), dtype=torch.float32)
        ag_ov_prefix_norm = torch.zeros((n_v, n_q, k_q), dtype=torch.float32) if include_ov_prefix else None
        ag_ov_prefix_signed = torch.zeros((n_v, n_q, k_q), dtype=torch.float32) if include_ov_prefix else None
        # Native Apple Silicon FP16 (half) cut readouts: ZERO CPU BF16 allocation!
        ag_cut_readouts_p = (
            torch.zeros((n_v, n_q, k_q, 2, d_dim), dtype=torch.float16) if store_cut_readouts else None
        )
        ag_cut_readouts_s = (
            torch.zeros((n_v, n_q, k_q, 2, d_dim), dtype=torch.float16)
            if (store_cut_readouts and has_suffix_queries)
            else None
        )
        ag_row_ptr = torch.zeros((n_v, n_q, k_q + 1), dtype=torch.int32)

        if k_q == 0:
            out_empty: dict[str, Any] = {
                "agcache_schema": "agcache_csr_v2",
                "agcache_top_p": float(p_val),
                "ag_row_ptr": ag_row_ptr,
                "ag_key_idx": torch.zeros((0,), dtype=torch.int32),
                "ag_mass": torch.zeros((0,), dtype=torch.float32),
                "ag_stats": ag_stats,
                "ag_cut_mass": ag_cut_mass,
            }
            if include_ov_prefix:
                out_empty["ag_ov_prefix_norm"] = ag_ov_prefix_norm
                out_empty["ag_ov_prefix_signed"] = ag_ov_prefix_signed
            if store_cut_readouts:
                out_empty["ag_cut_readouts_p"] = ag_cut_readouts_p
                out_empty["ag_cut_readouts_s"] = torch.zeros((n_v, n_q, 0, 2, d_dim), dtype=torch.float16)
            return out_empty

        eff_total_len = max(int(total_seq_len), max(query_positions) + 1)
        g_bt_t = torch.tensor(phys_pages, dtype=torch.int32)
        l_bt_t = (
            torch.tensor(local_phys_pages, dtype=torch.int32)
            if (self.swa_split_kv and local_phys_pages is not None)
            else g_bt_t
        )

        # Accumulate per-(v, h, q) CSR chunks cleanly without dynamic GPU reallocs
        csr_key_chunks: list[list[list[torch.Tensor]]] = [[[] for _ in range(n_q)] for _ in range(n_v)]
        csr_mass_chunks: list[list[list[torch.Tensor]]] = [[[] for _ in range(n_q)] for _ in range(n_v)]
        csr_counts = torch.zeros((n_v, n_q, k_q), dtype=torch.int32)

        verify_max_abs = 0.0
        verify_cos_min = 1.0
        verify_sum_err_max = 0.0
        verify_global_cos: list[float] = []
        verify_local_cos: list[float] = []

        g_pool_idx = 0
        l_pool_idx = 0
        p_bits_i32 = _u32_to_i32(_float_to_u32_bits(p_val))

        with self._lock:
            for v_idx, (lid, _pass_idx) in enumerate(self.cfg.visits):
                is_local = lid in self.local_set
                if self.swa_split_kv:
                    if is_local:
                        v_pool_idx = l_pool_idx
                        l_pool_idx += 1
                    else:
                        v_pool_idx = g_pool_idx
                        g_pool_idx += 1
                else:
                    v_pool_idx = v_idx

                _, _, _, n_pool_visits = self._pool_keys(is_local)
                win = self.window_cfg if is_local else 0
                rel_ext = self.window_cfg if is_local else self.rel_ext_cfg
                rel_clamp = 1 if is_local else 0
                base_flags = (rel_clamp & 1) | (2 if self.compact_slots else 0)
                bt_t = l_bt_t if (self.swa_split_kv and is_local) else g_bt_t
                pp_list_full = local_phys_pages if (self.swa_split_kv and is_local and local_phys_pages is not None) else phys_pages
                rel_proj_v = self.cg_dec.state_view(f"layers.{lid}.attn.rel_logits_proj")

                # Stream queries in bounded chunks so peak scratch stays tiny even for 4k-8k prefixes!
                for c0 in range(0, k_q, self.q_chunk):
                    c1 = min(k_q, c0 + self.q_chunk)
                    q_act = c1 - c0
                    q_pos_slice = query_positions[c0:c1]
                    q_min_c = min(q_pos_slice)
                    q_max_c = max(q_pos_slice)
                    k_start_c = max(0, q_min_c - win + 1) if win > 0 else 0
                    k_end_c = min(eff_total_len, q_max_c + 1)
                    n_vis_c = max(1, k_end_c - k_start_c)

                    # SWA local page integrity check: NEVER silently read a recycled pad page!
                    if is_local and self.swa_split_kv and local_pad_page is not None:
                        sp_c = k_start_c // self.page_size
                        ep_c = (k_end_c + self.page_size - 1) // self.page_size
                        for lp_i in range(sp_c, min(ep_c, len(pp_list_full))):
                            if int(pp_list_full[lp_i]) == int(local_pad_page):
                                raise RuntimeError(
                                    f"SWA local KV page {lp_i} was recycled before AG-cache extraction "
                                    f"(visit={v_idx}, k_range=[{k_start_c}, {k_end_c})). "
                                    "Pin local pages or increase swa_local_max_seq_len."
                                )

                    q_cap = _next_pow2(q_act, min_val=1)
                    n_vis_cap = _next_pow2(n_vis_c, min_val=64)
                    cg1 = self._get_pass1(is_local=is_local, q_cap=q_cap, n_vis_cap=n_vis_cap, rel_ext=rel_ext)

                    cg1.state_view("q_in")[:q_act].copy_(q_steps[c0:c1, v_idx])
                    cg1.state_view("r_in")[:q_act].copy_(r_steps[c0:c1, v_idx])
                    cg1.state_view("s_in")[:q_act].copy_(s_steps[c0:c1, v_idx])
                    cg1.state_view("block_table")[: len(bt_t)].copy_(bt_t)
                    cg1.state_view("rel_proj").copy_(rel_proj_v)
                    cg1.state_view("q_positions")[:q_act].copy_(torch.tensor(q_pos_slice, dtype=torch.int32))
                    rt1 = torch.tensor(
                        [
                            v_pool_idx,
                            n_pool_visits,
                            q_act,
                            k_start_c,
                            n_vis_c,
                            int(prefix_len),
                            win,
                            base_flags,
                            p_bits_i32,
                            0,
                            0,
                            0,
                        ],
                        dtype=torch.int32,
                    )
                    cg1.state_view("rt_cfg").copy_(rt1)
                    cg1.run(n_steps=1, warm_steps=0)
                    o1 = cg1.output_views()
                    stats_c = o1[0][:q_act]  # [q_act, 24, 4]
                    tau_c = o1[1][:q_act]    # [q_act, 24]
                    cnt_c = o1[2][:q_act]    # [q_act, 24] int32
                    probs_c = o1[3][:q_act]  # [q_act, 24, n_vis_cap]

                    # Store stats transposed to [24, q_act, 4]
                    ag_stats[v_idx, :, c0:c1, :].copy_(stats_c.permute(1, 0, 2))
                    csr_counts[v_idx, :, c0:c1].copy_(cnt_c.permute(1, 0))

                    # Prefix-sum exact counts for Pass 2 CSR compaction
                    cnt_flat = cnt_c.reshape(-1).tolist()
                    row_offs_flat: list[int] = []
                    tot_edges_c = 0
                    for cnt_v in cnt_flat:
                        row_offs_flat.append(tot_edges_c)
                        tot_edges_c += int(cnt_v)
                    if tot_edges_c > 0x7FFFFFFF:
                        raise OverflowError(
                            f"Chunk CSR edge count {tot_edges_c} exceeds signed int32 capacity; "
                            "reduce agcache_top_p or q_chunk."
                        )

                    e_cap = _next_pow2(max(1, tot_edges_c), min_val=64)
                    cg2 = self._get_pass2(is_local=is_local, q_cap=q_cap, n_vis_cap=n_vis_cap, e_cap=e_cap)
                    cg2.state_view("ag_probs")[:q_act].copy_(probs_c)
                    cg2.state_view("ag_tau")[:q_act].copy_(tau_c)
                    cg2.state_view("ag_row_ptr")[:q_act].copy_(
                        torch.tensor(row_offs_flat, dtype=torch.int32).view(q_act, n_q)
                    )
                    cg2.state_view("gate_in")[:q_act].copy_(gate_steps[c0:c1, v_idx])
                    cg2.state_view("block_table")[: len(bt_t)].copy_(bt_t)
                    rt2 = torch.tensor(
                        [
                            v_pool_idx,
                            n_pool_visits,
                            q_act,
                            k_start_c,
                            n_vis_c,
                            int(prefix_len),
                            win,
                            base_flags | (8 if tot_edges_c > 0 else 0),
                            p_bits_i32,
                            0,
                            0,
                            0,
                        ],
                        dtype=torch.int32,
                    )
                    cg2.state_view("rt_cfg").copy_(rt2)
                    cg2.run(n_steps=1, warm_steps=0)
                    o2 = cg2.output_views()
                    ki_c = o2[0][:tot_edges_c].clone() if tot_edges_c > 0 else torch.zeros((0,), dtype=torch.int32)
                    ms_c = o2[1][:tot_edges_c].clone() if tot_edges_c > 0 else torch.zeros((0,), dtype=torch.float32)
                    cr_c = o2[2][:q_act]  # [q_act, 24, 5, 128] fp16
                    ax_c = o2[3][:q_act]  # [q_act, 24, 4] f32: [ov_pref_norm, ov_pref_signed, cut_m_P, cut_m_S]

                    if include_ov_prefix and ag_ov_prefix_norm is not None and ag_ov_prefix_signed is not None:
                        ag_ov_prefix_norm[v_idx, :, c0:c1].copy_(ax_c[:, :, 0].permute(1, 0))
                        ag_ov_prefix_signed[v_idx, :, c0:c1].copy_(ax_c[:, :, 1].permute(1, 0))
                    ag_cut_mass[v_idx, :, c0:c1, :].copy_(ax_c[:, :, 2:4].permute(1, 0, 2))
                    if store_cut_readouts and ag_cut_readouts_p is not None:
                        ag_cut_readouts_p[v_idx, :, c0:c1, :, :].copy_(cr_c[:, :, 0:2, :].permute(1, 0, 2, 3))
                        if ag_cut_readouts_s is not None:
                            ag_cut_readouts_s[v_idx, :, c0:c1, :, :].copy_(cr_c[:, :, 2:4, :].permute(1, 0, 2, 3))

                    # Partition chunk CSR rows into canonical [visit, head, query] ordering
                    for qi_l in range(q_act):
                        for h_i in range(n_q):
                            flat_i = qi_l * n_q + h_i
                            e0 = row_offs_flat[flat_i]
                            ec = int(cnt_flat[flat_i])
                            if ec > 0:
                                csr_key_chunks[v_idx][h_i].append(ki_c[e0 : e0 + ec])
                                csr_mass_chunks[v_idx][h_i].append(ms_c[e0 : e0 + ec])

                    if verify_attn_g is not None:
                        # Compiled Metal 4 FP32 parity reduction (ZERO eager CPU PyTorch!)
                        cos, diff = self._parity.compare(cr_c[:, :, 4, :], verify_attn_g[c0:c1, v_idx])
                        # Check sum(probs) + sink_mass == 1.0 in pure Python over scalar lists (zero eager PyTorch!)
                        probs_rows = probs_c[:, :, :n_vis_c].tolist()
                        sink_rows = stats_c[:, :, 2].tolist()
                        s_err = 0.0
                        for qi_l in range(q_act):
                            for h_i in range(n_q):
                                err_row = abs(sum(probs_rows[qi_l][h_i]) + float(sink_rows[qi_l][h_i]) - 1.0)
                                if err_row > s_err:
                                    s_err = err_row
                        verify_max_abs = max(verify_max_abs, diff)
                        verify_cos_min = min(verify_cos_min, cos)
                        verify_sum_err_max = max(verify_sum_err_max, s_err)
                        if is_local:
                            verify_local_cos.append(cos)
                        else:
                            verify_global_cos.append(cos)

        # Assemble canonical flat CSR ordered by (visit, head, query) with checked int32 offsets!
        all_keys: list[torch.Tensor] = []
        all_masses: list[torch.Tensor] = []
        cur_e = 0
        for v_idx in range(n_v):
            for h_i in range(n_q):
                ag_row_ptr[v_idx, h_i, 0] = cur_e
                row_cnts = csr_counts[v_idx, h_i].tolist()
                for qi, ec in enumerate(row_cnts):
                    cur_e += int(ec)
                    if cur_e > 0x7FFFFFFF:
                        raise OverflowError(
                            f"Aggregate CSR edge count {cur_e} exceeds int32 row_ptr limit "
                            f"(visit={v_idx}, head={h_i}, query={qi}); use a lower agcache_top_p "
                            "or extract in shorter query segments."
                        )
                    ag_row_ptr[v_idx, h_i, qi + 1] = cur_e
                if csr_key_chunks[v_idx][h_i]:
                    all_keys.extend(csr_key_chunks[v_idx][h_i])
                    all_masses.extend(csr_mass_chunks[v_idx][h_i])

        ag_key_idx = torch.cat(all_keys, dim=0).contiguous() if all_keys else torch.zeros((0,), dtype=torch.int32)
        ag_mass = torch.cat(all_masses, dim=0).contiguous() if all_masses else torch.zeros((0,), dtype=torch.float32)

        result: dict[str, Any] = {
            "agcache_schema": "agcache_csr_v2",
            "agcache_top_p": float(p_val),
            "ag_row_ptr": ag_row_ptr,
            "ag_key_idx": ag_key_idx,
            "ag_mass": ag_mass,
            "ag_stats": ag_stats,
            "ag_cut_mass": ag_cut_mass,
        }
        if include_ov_prefix:
            result["ag_ov_prefix_norm"] = ag_ov_prefix_norm
            result["ag_ov_prefix_signed"] = ag_ov_prefix_signed
        if store_cut_readouts:
            result["ag_cut_readouts_p"] = ag_cut_readouts_p
            if ag_cut_readouts_s is not None:
                result["ag_cut_readouts_s"] = ag_cut_readouts_s
        if verify_attn_g is not None:
            result["verify_metrics"] = {
                "max_abs_diff": verify_max_abs,
                "min_cosine_sim": verify_cos_min,
                "mean_global_cosine_sim": (sum(verify_global_cos) / len(verify_global_cos)) if verify_global_cos else 1.0,
                "mean_local_cosine_sim": (sum(verify_local_cos) / len(verify_local_cos)) if verify_local_cos else 1.0,
                "max_prob_sum_err": verify_sum_err_max,
                "n_global_visits": len(verify_global_cos),
                "n_local_visits": len(verify_local_cos),
            }
        return result

    def close(self) -> None:
        with self._lock:
            for cg in list(self._pass1_cache.values()) + list(self._pass2_cache.values()):
                try:
                    cg.close()
                except Exception:
                    pass
            self._pass1_cache.clear()
            self._pass2_cache.clear()
            self._parity.close()


# ============================================================================
# 3. Compiled Metal 4 WWL Propagation + Sinkhorn Divergence on X U {0}
# ============================================================================

class _GraphWlPropModule(torch.nn.Module):
    def __init__(self, k_lo: int, k_hi: int, alpha: float) -> None:
        super().__init__()
        self.k_lo = int(k_lo)
        self.k_hi = int(k_hi)
        self.alpha = float(alpha)

    def forward(
        self,
        cur_q: torch.Tensor,
        cur_k: torch.Tensor,
        row_ptr: torch.Tensor,
        key_idx: torch.Tensor,
        edge_mass: torch.Tensor,
    ) -> torch.Tensor:
        return torch.ops.mesh.graph_wl_prop(
            cur_q, cur_k, row_ptr, key_idx, edge_mass, self.k_lo, self.k_hi, self.alpha
        )


class _GraphSinkhornModule(torch.nn.Module):
    def __init__(self, n_iters: int, eps_scale: float, min_eps: float) -> None:
        super().__init__()
        self.n_iters = int(n_iters)
        self.eps_scale = float(eps_scale)
        self.min_eps = float(min_eps)

    def forward(
        self,
        feat_a: torch.Tensor,
        mass_a: torch.Tensor,
        feat_b: torch.Tensor,
        mass_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.ops.mesh.graph_sinkhorn_compare(
            feat_a, mass_a, feat_b, mass_b, self.n_iters, self.eps_scale, self.min_eps
        )


class CompiledGraphComparator:
    """Compiled Metal 4 resident WWL propagation + Sinkhorn divergence comparator (zero NumPy / zero eager PyTorch)."""

    MAX_SCRATCH_BYTES = 256 * 1024 * 1024  # 256 MiB per-dispatch hard cap

    def __init__(self, *, comm_prefix: str = "ag_cmp", max_cached_graphs: int = 32) -> None:
        self.comm_prefix = str(comm_prefix)
        self.max_cached_graphs = max(4, int(max_cached_graphs))
        self._lock = threading.RLock()
        self._wl_cache: OrderedDict[tuple[int, ...], CompiledFXMetal] = OrderedDict()
        self._sk_cache: OrderedDict[tuple[int, ...], CompiledFXMetal] = OrderedDict()

    def wl_propagate(
        self,
        cur_q: torch.Tensor,
        cur_k: torch.Tensor,
        row_ptr: torch.Tensor,
        key_idx: torch.Tensor,
        edge_mass: torch.Tensor,
        *,
        k_lo: int,
        k_hi: int,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        """Run 1 compiled Metal 4 CSR literal-top-p WL propagation hop (accepts independent F16/F32 inputs natively)."""
        if cur_q.ndim != 3 or cur_k.ndim != 3:
            raise ValueError(f"WL features must be 3D [C, N, D], got {tuple(cur_q.shape)} and {tuple(cur_k.shape)}")
        dt_q = _dtype_code(cur_q.dtype)
        dt_k = _dtype_code(cur_k.dtype)
        c_ch, n_q, d_dim = int(cur_q.shape[0]), int(cur_q.shape[1]), int(cur_q.shape[2])
        n_k = int(cur_k.shape[1])
        if int(cur_k.shape[0]) != c_ch or int(cur_k.shape[2]) != d_dim:
            raise ValueError(f"WL cur_k shape {tuple(cur_k.shape)} incompatible with cur_q {tuple(cur_q.shape)}")
        e_len = validate_csr_invariants(row_ptr, key_idx, edge_mass, expected_c=c_ch, expected_nq=n_q)
        if n_q == 0:
            return torch.zeros((c_ch, 0, d_dim), dtype=torch.float32)
        if n_k == 0:
            # No keys available; pad cur_k to 1 zero slot for Metal buffer binding (k_hi <= k_lo prevents access)
            cur_k_eff = torch.zeros((c_ch, 1, d_dim), dtype=cur_k.dtype)
            n_k_eff = 1
            k_lo_eff = int(k_lo)
            k_hi_eff = int(k_lo)
        else:
            cur_k_eff = cur_k
            n_k_eff = n_k
            k_lo_eff = int(k_lo)
            k_hi_eff = int(k_hi)

        alpha_f32 = _snap_f32(float(alpha))
        a_bits = _float_to_u32_bits(alpha_f32)
        e_cap = _next_pow2(max(1, e_len), min_val=64)
        key = (c_ch, n_q, n_k_eff, d_dim, k_lo_eff, k_hi_eff, e_cap, a_bits, dt_q, dt_k)
        compiled_new: CompiledFXMetal | None = None
        while True:
            with self._lock:
                cg = self._wl_cache.get(key)
                if cg is not None:
                    if compiled_new is not None:
                        compiled_new.close()
                        compiled_new = None
                    self._wl_cache.move_to_end(key)
                elif compiled_new is not None:
                    cg = compiled_new
                    compiled_new = None
                    _lru_put(self._wl_cache, key, cg, self.max_cached_graphs)
                else:
                    cg = None

                if cg is not None:
                    cg.state_view("cur_q").copy_(cur_q.contiguous())
                    cg.state_view("cur_k").copy_(cur_k_eff.contiguous())
                    cg.state_view("row_ptr").copy_(row_ptr.contiguous())
                    if e_len > 0:
                        cg.state_view("key_idx")[:e_len].copy_(key_idx.contiguous())
                        cg.state_view("edge_mass")[:e_len].copy_(edge_mass.contiguous())
                    if e_len < e_cap:
                        cg.state_view("key_idx")[e_len:].zero_()
                        cg.state_view("edge_mass")[e_len:].zero_()
                    cg.run(n_steps=1, warm_steps=0)
                    return cg.output_views()[0].clone()

            with torch.device("meta"):
                mod = _GraphWlPropModule(k_lo_eff, k_hi_eff, alpha_f32).eval()
                meta_in = (
                    torch.empty((c_ch, n_q, d_dim), dtype=cur_q.dtype, device="meta"),
                    torch.empty((c_ch, n_k_eff, d_dim), dtype=cur_k.dtype, device="meta"),
                    torch.empty((c_ch, n_q + 1), dtype=torch.int32, device="meta"),
                    torch.empty((e_cap,), dtype=torch.int32, device="meta"),
                    torch.empty((e_cap,), dtype=torch.float32, device="meta"),
                )
            ep = torch.export.export(mod, meta_in)
            tag = f"{self.comm_prefix}_wl_c{c_ch}_q{n_q}_k{n_k_eff}_d{d_dim}_e{e_cap}_a{a_bits:08x}_dt{dt_q}_{dt_k}"
            compiled_new = compile_fx_to_metal(ep, world_size=1, rank=0, comm_id=tag)

    def sinkhorn_compare(
        self,
        feat_a: torch.Tensor,
        mass_a: torch.Tensor,
        feat_b: torch.Tensor,
        mass_b: torch.Tensor,
        *,
        n_iters: int = 200,
        eps_scale: float = 0.05,
        min_eps: float = 1e-4,
        channel_chunk: int = 192,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact compiled Metal 4 Sinkhorn divergence on X U {0} across all C channels.

        Accepts independent F16/F32 dtypes on sides A and B natively, and handles empty (`N=0`)
        event sequences bit-exactly on `X U {0}` (100% null-atom measure).

        Returns:
          - `div_out[C, 8]`: `[s_div_raw, ot_ab, mean_a, mean_b, eff_err, null_wit_a, null_wit_b, eps]`
          - `wit_a[C, N_a]`: gauge-invariant debiased event witness on side A
          - `wit_b[C, N_b]`: gauge-invariant debiased event witness on side B
        """
        if feat_a.ndim != 3 or feat_b.ndim != 3:
            raise ValueError(f"Sinkhorn features must be 3D [C, N, D], got {tuple(feat_a.shape)} and {tuple(feat_b.shape)}")
        dt_a = feat_a.dtype
        dt_b = feat_b.dtype
        dt_a_code = _dtype_code(dt_a)
        dt_b_code = _dtype_code(dt_b)
        c_tot, n_a, d_dim = int(feat_a.shape[0]), int(feat_a.shape[1]), int(feat_a.shape[2])
        n_b = int(feat_b.shape[1])
        if int(feat_b.shape[0]) != c_tot or int(feat_b.shape[2]) != d_dim:
            raise ValueError(f"Sinkhorn feat_b shape {tuple(feat_b.shape)} incompatible with feat_a {tuple(feat_a.shape)}")
        if tuple(mass_a.shape) != (c_tot, n_a) or tuple(mass_b.shape) != (c_tot, n_b):
            raise ValueError(
                f"Sinkhorn mass shapes {tuple(mass_a.shape)}/{tuple(mass_b.shape)} "
                f"must match ({c_tot}, {n_a})/({c_tot}, {n_b})"
            )
        n_iters_i = int(n_iters)
        if n_iters_i < 1 or n_iters_i > 2000:
            raise ValueError(f"n_iters must be in [1, 2000], got {n_iters_i}")
        eps_f32 = _snap_f32(float(eps_scale))
        min_eps_f32 = _snap_f32(float(min_eps))
        if not math.isfinite(eps_f32) or eps_f32 < 1.17549435e-38:
            raise ValueError(f"eps_scale must be finite and >= 1.17549435e-38 (normal FP32), got {eps_scale}")
        if not math.isfinite(min_eps_f32) or min_eps_f32 < 1.17549435e-38:
            raise ValueError(f"min_eps must be finite and >= 1.17549435e-38 (normal FP32), got {min_eps}")

        # Bit-exact padding for N=0 empty-EOS sides: 1 zero-mass atom puts 100% mass on the null atom {0}!
        fa_eff = feat_a if n_a > 0 else torch.zeros((c_tot, 1, d_dim), dtype=dt_a)
        ma_eff = mass_a if n_a > 0 else torch.zeros((c_tot, 1), dtype=torch.float32)
        fb_eff = feat_b if n_b > 0 else torch.zeros((c_tot, 1, d_dim), dtype=dt_b)
        mb_eff = mass_b if n_b > 0 else torch.zeros((c_tot, 1), dtype=torch.float32)
        na_eff = max(1, n_a)
        nb_eff = max(1, n_b)

        eps_bits = _float_to_u32_bits(eps_f32)
        min_eps_bits = _float_to_u32_bits(min_eps_f32)

        # Exact scratch accounting matching mesh-graph.mm (Ma*Mb + Ma*Ma + Mb*Mb + 10*max(Ma,Mb)) * 4 bytes
        ma = na_eff + 1
        mb = nb_eff + 1
        mv = max(ma, mb)
        per_ch_bytes = (ma * mb + ma * ma + mb * mb + 10 * mv) * 4
        if per_ch_bytes > self.MAX_SCRATCH_BYTES:
            raise ValueError(
                f"Single-channel Sinkhorn workspace ({per_ch_bytes / (1024 * 1024):.1f} MiB for N_a={n_a}, N_b={n_b}) "
                f"exceeds MAX_SCRATCH_BYTES ({self.MAX_SCRATCH_BYTES // (1024 * 1024)} MiB)."
            )
        target_budget = 128 * 1024 * 1024
        max_chunk = max(1, min(int(channel_chunk), max(1, target_budget // max(1, per_ch_bytes))))

        div_out = torch.zeros((c_tot, 8), dtype=torch.float32)
        wit_a_out = torch.zeros((c_tot, n_a), dtype=torch.float32)
        wit_b_out = torch.zeros((c_tot, n_b), dtype=torch.float32)

        for c0 in range(0, c_tot, max_chunk):
            c1 = min(c_tot, c0 + max_chunk)
            c_act = c1 - c0
            c_cap = max_chunk if c_act == max_chunk else c_act
            key = (c_cap, na_eff, nb_eff, d_dim, n_iters_i, eps_bits, min_eps_bits, dt_a_code, dt_b_code)
            compiled_new: CompiledFXMetal | None = None
            while True:
                with self._lock:
                    cg = self._sk_cache.get(key)
                    if cg is not None:
                        if compiled_new is not None:
                            compiled_new.close()
                            compiled_new = None
                        self._sk_cache.move_to_end(key)
                    elif compiled_new is not None:
                        cg = compiled_new
                        compiled_new = None
                        _lru_put(self._sk_cache, key, cg, self.max_cached_graphs)
                    else:
                        cg = None

                    if cg is not None:
                        cg.state_view("feat_a")[:c_act].copy_(fa_eff[c0:c1].contiguous())
                        cg.state_view("mass_a")[:c_act].copy_(ma_eff[c0:c1].contiguous())
                        cg.state_view("feat_b")[:c_act].copy_(fb_eff[c0:c1].contiguous())
                        cg.state_view("mass_b")[:c_act].copy_(mb_eff[c0:c1].contiguous())
                        cg.run(n_steps=1, warm_steps=0)
                        outs = cg.output_views()
                        div_out[c0:c1].copy_(outs[0][:c_act])
                        if n_a > 0:
                            wit_a_out[c0:c1].copy_(outs[1][:c_act, :n_a])
                        if n_b > 0:
                            wit_b_out[c0:c1].copy_(outs[2][:c_act, :n_b])
                        break

                with torch.device("meta"):
                    mod = _GraphSinkhornModule(n_iters_i, eps_f32, min_eps_f32).eval()
                    meta_in = (
                        torch.empty((c_cap, na_eff, d_dim), dtype=dt_a, device="meta"),
                        torch.empty((c_cap, na_eff), dtype=torch.float32, device="meta"),
                        torch.empty((c_cap, nb_eff, d_dim), dtype=dt_b, device="meta"),
                        torch.empty((c_cap, nb_eff), dtype=torch.float32, device="meta"),
                    )
                ep = torch.export.export(mod, meta_in)
                tag = (
                    f"{self.comm_prefix}_sk_c{c_cap}_na{na_eff}_nb{nb_eff}_d{d_dim}"
                    f"_it{n_iters_i}_e{eps_bits:08x}_m{min_eps_bits:08x}_dt{dt_a_code}_{dt_b_code}"
                )
                compiled_new = compile_fx_to_metal(ep, world_size=1, rank=0, comm_id=tag)

        return div_out, wit_a_out, wit_b_out

    def close(self) -> None:
        with self._lock:
            for cg in list(self._wl_cache.values()) + list(self._sk_cache.values()):
                try:
                    cg.close()
                except Exception:
                    pass
            self._wl_cache.clear()
            self._sk_cache.clear()


__all__ = [
    "CompiledGraphComparator",
    "CompiledLogitsStatsSampler",
    "CompiledPagedToppAgcache",
    "CompiledTensorParity",
    "validate_agcache_top_p",
    "validate_csr_invariants",
]
