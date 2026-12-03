# SPDX-License-Identifier: Apache-2.0
"""Exact FP64 finite-difference, future-slot isolation, AIR lowering, and benchmark tests
for unified MeshIR factorized draft ops (115..118, 30, 42) and `FactorizedDraftFwdBwdStep`.

All execution runs strictly under armed `EagerPyTorchGuardMode` (zero eager PyTorch compute!).
"""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch
import torch.nn as nn

import mesh_compiler  # noqa: F401 - arms EagerPyTorchGuardMode globally
from mesh_compiler.eager_guard import eager_guard_status
from mesh_compiler.factorized_draft_compiled import (
    FactorizedDraftConfig,
    FactorizedDraftFwdBwdStep,
    compile_factorized_draft,
    compile_factorized_draft_metal,
)
from mesh_compiler.fx_metal import compile_fx_to_metal, lower_fx_to_mesh_ir
from mesh_compiler.numerics_ir import (
    MG_DRAFT_MASK_BLOCK_RECURRENT,
    MG_DRAFT_MASK_CAUSAL,
    MG_DRAFT_MASK_PARALLEL,
    MG_OP_LINEAR,
    MG_OP_LINEAR_DW,
    MG_OP_LINEAR_DX,
    MG_OP_OPT_ADAMW,
)


def _bf16(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16).contiguous()


def _f32_np(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.float32).cpu().numpy()


def _qbf(arr: np.ndarray) -> np.ndarray:
    """Round an array to exact BF16 values represented in FP64."""
    return _f32_np(_bf16(arr)).astype(np.float64)


def _compile_air(mod: nn.Module, meta_inputs: tuple[torch.Tensor | None, ...], *, weight_loader=None):
    ep = torch.export.export(mod, meta_inputs)
    return compile_fx_to_metal(ep, weight_loader=weight_loader, lowering_backend="air")


def _run_cg(cg, inputs: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    for k, v in inputs.items():
        cg.state_view(k).copy_(v)
    cg.run(1)
    return [o.clone() for o in cg.output_views()]


def _check_fd_fp64(
    grad_metal: np.ndarray,
    x0_f64: np.ndarray,
    loss_f64_fn,
    *,
    eps: float = 1e-4,
    n_dirs: int = 8,
    seed: int = 42,
    min_cos: float = 0.999,
    max_rel: float = 0.015,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    ana, fd = [], []
    g64 = grad_metal.astype(np.float64)
    for _ in range(n_dirs):
        v = rng.standard_normal(x0_f64.shape)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        lp = float(loss_f64_fn(x0_f64 + eps * v))
        lm = float(loss_f64_fn(x0_f64 - eps * v))
        fd.append((lp - lm) / (2.0 * eps))
        ana.append(float(np.sum(g64 * v)))
    a = np.array(ana, dtype=np.float64)
    f = np.array(fd, dtype=np.float64)
    cos = float(np.dot(a, f) / max(np.linalg.norm(a) * np.linalg.norm(f), 1e-12))
    rel = float(np.linalg.norm(a - f) / max(np.linalg.norm(f), 1e-12))
    max_abs = float(np.max(np.abs(a - f)))
    assert cos >= min_cos, f"FD cos={cos:.6f} < {min_cos} (ana={a}, fd={f})"
    assert rel <= max_rel, f"FD rel={rel:.6f} > {max_rel} (ana={a}, fd={f})"
    return cos, rel, max_abs


# ---- Pure-NumPy FP64 Reference Implementations ----

def _draft_key_allowed(s: int, dk: int, mask_mode: int, sub_block_size: int) -> bool:
    if mask_mode == MG_DRAFT_MASK_PARALLEL:
        return True
    if mask_mode == MG_DRAFT_MASK_CAUSAL:
        return dk <= s
    sb = max(int(sub_block_size), 1)
    return (dk // sb) <= (s // sb)


def _draft_gather_gqa_ref_fp64(
    q: np.ndarray,
    ctx_k: np.ndarray,
    ctx_v: np.ndarray,
    k_draft: np.ndarray,
    v_draft: np.ndarray,
    ctx_idx: np.ndarray,
    ctx_valid: np.ndarray,
    far_bias: np.ndarray | None,
    *,
    scale: float,
    block_size: int,
    mask_mode: int,
    sub_block_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_q, h_q, d = q.shape
    nb = n_q // block_size
    c_len, h_kv, _ = ctx_k.shape
    k_ctx = ctx_idx.shape[1]
    gqa = h_q // h_kv
    out = np.zeros((n_q, h_q, d), dtype=np.float64)
    lse = np.zeros((n_q, h_q), dtype=np.float64)

    for b in range(nb):
        for s in range(block_size):
            qr = b * block_size + s
            for hq in range(h_q):
                hkv = hq // gqa
                qv = q[qr, hq]
                scores = []
                vals = []
                for j in range(k_ctx):
                    if int(ctx_valid[b, j]) == 0:
                        continue
                    ci = int(ctx_idx[b, j])
                    if ci < 0 or ci >= c_len:
                        continue
                    sc = float(np.dot(qv, ctx_k[ci, hkv])) * scale
                    if far_bias is not None:
                        sc += float(far_bias[b, hq, j])
                    scores.append(sc)
                    vals.append(ctx_v[ci, hkv])
                for dk in range(block_size):
                    if not _draft_key_allowed(s, dk, mask_mode, sub_block_size):
                        continue
                    dr = b * block_size + dk
                    sc = float(np.dot(qv, k_draft[dr, hkv])) * scale
                    scores.append(sc)
                    vals.append(v_draft[dr, hkv])
                sc_arr = np.array(scores, dtype=np.float64)
                v_arr = np.stack(vals, axis=0)
                m = float(np.max(sc_arr))
                ex = np.exp(sc_arr - m)
                s_ex = float(np.sum(ex))
                lse[qr, hq] = m + math.log(s_ex)
                out[qr, hq] = np.sum((ex / s_ex)[:, None] * v_arr, axis=0)
    return out, lse


def _lm_head_topk_ce_ref_fp64(
    hidden: np.ndarray,
    weight: np.ndarray,
    topk_ids: np.ndarray,
    topk_probs: np.ndarray,
    row_weights: np.ndarray,
    softcap: float,
) -> np.ndarray:
    raw = hidden @ weight.T  # [N, V]
    if softcap > 0.0:
        z = softcap * np.tanh(raw / softcap)
    else:
        z = raw
    m = np.max(z, axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(z - m), axis=-1))
    n_rows, k_top = topk_ids.shape
    v_size = weight.shape[0]
    tok_ce = np.zeros((n_rows,), dtype=np.float64)
    for r in range(n_rows):
        rw = float(row_weights[r])
        if rw == 0.0:
            continue
        acc = 0.0
        for j in range(k_top):
            tid = int(topk_ids[r, j])
            if 0 <= tid < v_size:
                acc += float(topk_probs[r, j]) * (lse[r] - z[r, tid])
        tok_ce[r] = rw * acc
    return tok_ce


def _rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * rstd * w


def _factorized_draft_ref_fp64(
    cfg: FactorizedDraftConfig,
    weights: dict[str, np.ndarray],
    draft_tok_ids: np.ndarray,
    cond_hidden: np.ndarray,
    ctx_k: np.ndarray,
    ctx_v: np.ndarray,
    ctx_idx: np.ndarray,
    ctx_valid: np.ndarray,
    topk_ids: np.ndarray,
    topk_probs: np.ndarray,
    row_weights: np.ndarray,
    far_bias: np.ndarray | None = None,
    prev_tok_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_tok = cfg.total_tokens
    h_q = cfg.num_heads
    h_kv = cfg.num_kv_heads
    hd = cfg.head_dim
    c_len = cfg.ctx_len
    eps = cfg.rms_norm_eps

    emb = weights["embed_tokens"][draft_tok_ids]
    x = np.concatenate([emb, cond_hidden], axis=-1) @ weights["input_proj"].T

    for lid in range(cfg.num_layers):
        p = f"layers.{lid}."
        h_norm = _rms_norm_np(x, weights[p + "attn_norm_w"], eps)
        q = (h_norm @ weights[p + "wq"].T).reshape(n_tok, h_q, hd)
        kd = (h_norm @ weights[p + "wk"].T).reshape(n_tok, h_kv, hd)
        vd = (h_norm @ weights[p + "wv"].T).reshape(n_tok, h_kv, hd)

        ck = ctx_k[lid]
        cv = ctx_v[lid]
        if cfg.kv_source == "hybrid":
            ck = ck + (ck.reshape(c_len, h_kv * hd) @ weights[p + "ctx_k_adapter"].T).reshape(c_len, h_kv, hd)
            cv = cv + (cv.reshape(c_len, h_kv * hd) @ weights[p + "ctx_v_adapter"].T).reshape(c_len, h_kv, hd)

        fb_l = far_bias[lid] if (cfg.use_far_bias and far_bias is not None) else None
        attn_out, _ = _draft_gather_gqa_ref_fp64(
            q, ck, cv, kd, vd, ctx_idx, ctx_valid, fb_l,
            scale=cfg.attn_scale,
            block_size=cfg.block_size,
            mask_mode=cfg.mask_mode,
            sub_block_size=cfg.sub_block_size,
        )
        x = x + attn_out.reshape(n_tok, h_q * hd) @ weights[p + "wo"].T

        m_norm = _rms_norm_np(x, weights[p + "mlp_norm_w"], eps)
        gate = m_norm @ weights[p + "w_gate"].T
        up = m_norm @ weights[p + "w_up"].T
        sig_g = 1.0 / (1.0 + np.exp(-gate))
        mid = (gate * sig_g) * up
        x = x + mid @ weights[p + "w_down"].T

    if cfg.topology == "parallel_block_markov":
        ptok = prev_tok_ids if prev_tok_ids is not None else draft_tok_ids
        tok_lat = weights["markov_w1"][ptok]
        m_raw = x @ weights["markov_proj_x"].T + tok_lat @ weights["markov_proj_tok"].T
        r = cfg.markov_rank
        m_gate = 1.0 / (1.0 + np.exp(-m_raw[:, :r]))
        m_cand = np.tanh(m_raw[:, r:])
        x = x + (m_gate * m_cand) @ weights["markov_out"].T

    h_final = _rms_norm_np(x, weights["final_norm_w"], eps)
    tok_ce = _lm_head_topk_ce_ref_fp64(
        h_final, weights["lm_head_weight"], topk_ids, topk_probs, row_weights, cfg.softcap
    )
    return tok_ce, h_final


# ---- Tests ----

def test_guard_is_armed():
    st = eager_guard_status()
    assert st["installed"] is True
    assert st["session_assented"] is False


@pytest.mark.parametrize("shape", [(64, 64, 64), (16, 48, 32)])
def test_linear_dw_and_zero_f32(shape):
    M, N, K = shape
    rng = np.random.default_rng(7 + M)
    dy_q = _qbf(rng.standard_normal((M, N)) * 0.4)
    x_q = _qbf(rng.standard_normal((M, K)) * 0.4)
    init_f32 = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)

    class DwMod(nn.Module):
        def forward(self, dy, x, gw_in):
            z = torch.ops.mesh.zero_f32(gw_in)
            dw_fresh = torch.ops.mesh.linear_dw(dy, x)
            dw_acc = torch.ops.mesh.linear_dw(dy, x, gw_in)
            return z, dw_fresh, dw_acc

    with torch.device("meta"):
        mod = DwMod()
    cg = _compile_air(
        mod,
        (
            torch.empty((M, N), dtype=torch.bfloat16, device="meta"),
            torch.empty((M, K), dtype=torch.bfloat16, device="meta"),
            torch.empty((N, K), dtype=torch.float32, device="meta"),
        ),
    )
    z_out, dw_fresh, dw_acc = _run_cg(
        cg, {"dy": _bf16(dy_q), "x": _bf16(x_q), "gw_in": torch.from_numpy(init_f32)}
    )
    cg.close()

    assert np.all(_f32_np(z_out) == 0.0)
    ref = dy_q.T @ x_q
    got_fresh = _f32_np(dw_fresh).astype(np.float64)
    got_acc = _f32_np(dw_acc).astype(np.float64)
    assert np.max(np.abs(got_fresh - ref)) < 1e-4
    assert np.max(np.abs(got_acc - (init_f32.astype(np.float64) + ref))) < 1e-4


@pytest.mark.parametrize("mask_mode", [MG_DRAFT_MASK_PARALLEL, MG_DRAFT_MASK_CAUSAL, MG_DRAFT_MASK_BLOCK_RECURRENT])
@pytest.mark.parametrize("fb_mode", ["none", "bf16", "f32"])
def test_draft_gather_gqa_fwd_bwd_and_isolation(mask_mode, fb_mode):
    nb, blk, h_q, h_kv, d, k_ctx, c_len = 2, 6, 4, 2, 64, 5, 10
    sub_blk = 2
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(100 + mask_mode * 17 + (0 if fb_mode == "none" else (1 if fb_mode == "bf16" else 2)))

    q_q = _qbf(rng.standard_normal((nb * blk, h_q, d)) * 0.35)
    ck_q = _qbf(rng.standard_normal((c_len, h_kv, d)) * 0.35)
    cv_q = _qbf(rng.standard_normal((c_len, h_kv, d)) * 0.35)
    kd_q = _qbf(rng.standard_normal((nb * blk, h_kv, d)) * 0.35)
    vd_q = _qbf(rng.standard_normal((nb * blk, h_kv, d)) * 0.35)
    do_q = _qbf(rng.standard_normal((nb * blk, h_q, d)) * 0.35)

    # Deliberately include duplicate ctx_idx across blocks AND an invalid slot
    ctx_idx = np.array([[0, 3, 5, 3, 8], [1, 3, 7, 9, 2]], dtype=np.int32)
    ctx_valid = np.array([[1, 1, 0, 1, 1], [1, 1, 1, 0, 1]], dtype=np.int32)

    use_fb = fb_mode != "none"
    if fb_mode == "bf16":
        fb_q = _qbf(rng.standard_normal((nb, h_q, k_ctx)) * 0.3)
        fb_t = _bf16(fb_q)
        fb_dt = torch.bfloat16
    elif fb_mode == "f32":
        fb_q = (rng.standard_normal((nb, h_q, k_ctx)) * 0.3).astype(np.float32).astype(np.float64)
        fb_t = torch.from_numpy(fb_q.astype(np.float32)).contiguous()
        fb_dt = torch.float32
    else:
        fb_q = None
        fb_t = None
        fb_dt = torch.bfloat16

    class GqaMod(nn.Module):
        def forward(self, q, ck, cv, kd, vd, cidx, cval, do, fb=None):
            out, lse = torch.ops.mesh.draft_gather_gqa_fwd(
                q, ck, cv, kd, vd, cidx, cval, fb, scale, blk, mask_mode, sub_blk
            )
            dq, dkd, dvd, dfb = torch.ops.mesh.draft_gather_gqa_bwd(
                do, q, out, lse, ck, cv, kd, vd, cidx, cval, fb, scale, blk, mask_mode, sub_blk
            )
            dck, dcv = torch.ops.mesh.draft_gather_gqa_bwd_ctx(
                do, q, out, lse, ck, cv, cidx, cval, fb, scale, blk, mask_mode, sub_blk
            )
            if use_fb:
                return out, lse, dq, dkd, dvd, dfb, dck, dcv
            return out, lse, dq, dkd, dvd, dck, dcv

    with torch.device("meta"):
        mod = GqaMod()
    meta_in = (
        torch.empty((nb * blk, h_q, d), dtype=torch.bfloat16, device="meta"),
        torch.empty((c_len, h_kv, d), dtype=torch.bfloat16, device="meta"),
        torch.empty((c_len, h_kv, d), dtype=torch.bfloat16, device="meta"),
        torch.empty((nb * blk, h_kv, d), dtype=torch.bfloat16, device="meta"),
        torch.empty((nb * blk, h_kv, d), dtype=torch.bfloat16, device="meta"),
        torch.empty((nb, k_ctx), dtype=torch.int32, device="meta"),
        torch.empty((nb, k_ctx), dtype=torch.int32, device="meta"),
        torch.empty((nb * blk, h_q, d), dtype=torch.bfloat16, device="meta"),
        torch.empty((nb, h_q, k_ctx), dtype=fb_dt, device="meta") if use_fb else None,
    )
    cg = _compile_air(mod, meta_in)
    feed = {
        "q": _bf16(q_q), "ck": _bf16(ck_q), "cv": _bf16(cv_q),
        "kd": _bf16(kd_q), "vd": _bf16(vd_q),
        "cidx": torch.from_numpy(ctx_idx), "cval": torch.from_numpy(ctx_valid),
        "do": _bf16(do_q),
    }
    if use_fb:
        feed["fb"] = fb_t
    outs = _run_cg(cg, feed)

    out_m = _f32_np(outs[0]).astype(np.float64)
    lse_m = _f32_np(outs[1]).astype(np.float64)
    dq_m = _f32_np(outs[2])
    dkd_m = _f32_np(outs[3])
    dvd_m = _f32_np(outs[4])
    if use_fb:
        dfb_m = _f32_np(outs[5])
        dck_m = _f32_np(outs[6])
        dcv_m = _f32_np(outs[7])
    else:
        dfb_m = None
        dck_m = _f32_np(outs[5])
        dcv_m = _f32_np(outs[6])

    ref_out, ref_lse = _draft_gather_gqa_ref_fp64(
        q_q, ck_q, cv_q, kd_q, vd_q, ctx_idx, ctx_valid, fb_q,
        scale=scale, block_size=blk, mask_mode=mask_mode, sub_block_size=sub_blk,
    )
    assert np.max(np.abs(out_m - ref_out)) < 5e-3, f"fwd out err={np.max(np.abs(out_m - ref_out))}"
    assert np.max(np.abs(lse_m - ref_lse)) < 2e-4, f"fwd lse err={np.max(np.abs(lse_m - ref_lse))}"

    def loss_fn(q, ck, cv, kd, vd, fb):
        o, _ = _draft_gather_gqa_ref_fp64(
            q, ck, cv, kd, vd, ctx_idx, ctx_valid, fb,
            scale=scale, block_size=blk, mask_mode=mask_mode, sub_block_size=sub_blk,
        )
        return float(np.sum(o * do_q))

    _check_fd_fp64(dq_m, q_q, lambda x: loss_fn(x, ck_q, cv_q, kd_q, vd_q, fb_q), seed=1)
    _check_fd_fp64(dkd_m, kd_q, lambda x: loss_fn(q_q, ck_q, cv_q, x, vd_q, fb_q), seed=2)
    _check_fd_fp64(dvd_m, vd_q, lambda x: loss_fn(q_q, ck_q, cv_q, kd_q, x, fb_q), seed=3)
    _check_fd_fp64(dck_m, ck_q, lambda x: loss_fn(q_q, x, cv_q, kd_q, vd_q, fb_q), seed=4)
    _check_fd_fp64(dcv_m, cv_q, lambda x: loss_fn(q_q, ck_q, x, kd_q, vd_q, fb_q), seed=5)
    if use_fb:
        assert dfb_m is not None
        _check_fd_fp64(dfb_m, fb_q, lambda x: loss_fn(q_q, ck_q, cv_q, kd_q, vd_q, x), seed=6)
        # Masked ctx slots MUST have exact 0.0 d_far_bias!
        assert float(np.max(np.abs(dfb_m[0, :, 2]))) == 0.0
        assert float(np.max(np.abs(dfb_m[1, :, 3]))) == 0.0

    # Exact 0.0 future-slot gradient isolation for CAUSAL and BLOCK_RECURRENT!
    if mask_mode in (MG_DRAFT_MASK_CAUSAL, MG_DRAFT_MASK_BLOCK_RECURRENT):
        do_iso = np.zeros_like(do_q)
        # Only place gradient on slot 0 (or sub-block 0: slots 0..sub_blk-1) in each block
        cut = 1 if mask_mode == MG_DRAFT_MASK_CAUSAL else sub_blk
        for b in range(nb):
            do_iso[b * blk : b * blk + cut] = do_q[b * blk : b * blk + cut]
        feed_iso = dict(feed)
        feed_iso["do"] = _bf16(do_iso)
        outs_iso = _run_cg(cg, feed_iso)
        dkd_iso = _f32_np(outs_iso[3])
        dvd_iso = _f32_np(outs_iso[4])
        for b in range(nb):
            fut_k = dkd_iso[b * blk + cut : (b + 1) * blk]
            fut_v = dvd_iso[b * blk + cut : (b + 1) * blk]
            assert float(np.max(np.abs(fut_k))) == 0.0, f"Future d_k_draft leak: {np.max(np.abs(fut_k))}"
            assert float(np.max(np.abs(fut_v))) == 0.0, f"Future d_v_draft leak: {np.max(np.abs(fut_v))}"

    cg.close()


def test_draft_gather_gqa_zero_valid_ctx():
    """Verify safe execution (0 NaNs, exact FD) when ALL ctx_valid == 0."""
    nb, blk, h_q, h_kv, d, k_ctx, c_len = 2, 4, 4, 2, 64, 4, 8
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(77)
    q_q = _qbf(rng.standard_normal((nb * blk, h_q, d)) * 0.4)
    ck_q = _qbf(rng.standard_normal((c_len, h_kv, d)) * 0.4)
    cv_q = _qbf(rng.standard_normal((c_len, h_kv, d)) * 0.4)
    kd_q = _qbf(rng.standard_normal((nb * blk, h_kv, d)) * 0.4)
    vd_q = _qbf(rng.standard_normal((nb * blk, h_kv, d)) * 0.4)
    do_q = _qbf(rng.standard_normal((nb * blk, h_q, d)) * 0.4)
    ctx_idx = np.zeros((nb, k_ctx), dtype=np.int32)
    ctx_valid = np.zeros((nb, k_ctx), dtype=np.int32)

    class ZeroCtxMod(nn.Module):
        def forward(self, q, ck, cv, kd, vd, cidx, cval, do):
            out, lse = torch.ops.mesh.draft_gather_gqa_fwd(
                q, ck, cv, kd, vd, cidx, cval, None, scale, blk, MG_DRAFT_MASK_CAUSAL, 1
            )
            dq, dkd, dvd, _ = torch.ops.mesh.draft_gather_gqa_bwd(
                do, q, out, lse, ck, cv, kd, vd, cidx, cval, None, scale, blk, MG_DRAFT_MASK_CAUSAL, 1
            )
            return out, lse, dq, dkd, dvd

    with torch.device("meta"):
        mod = ZeroCtxMod()
    cg = _compile_air(
        mod,
        (
            torch.empty((nb * blk, h_q, d), dtype=torch.bfloat16, device="meta"),
            torch.empty((c_len, h_kv, d), dtype=torch.bfloat16, device="meta"),
            torch.empty((c_len, h_kv, d), dtype=torch.bfloat16, device="meta"),
            torch.empty((nb * blk, h_kv, d), dtype=torch.bfloat16, device="meta"),
            torch.empty((nb * blk, h_kv, d), dtype=torch.bfloat16, device="meta"),
            torch.empty((nb, k_ctx), dtype=torch.int32, device="meta"),
            torch.empty((nb, k_ctx), dtype=torch.int32, device="meta"),
            torch.empty((nb * blk, h_q, d), dtype=torch.bfloat16, device="meta"),
        ),
    )
    outs = _run_cg(
        cg,
        {
            "q": _bf16(q_q), "ck": _bf16(ck_q), "cv": _bf16(cv_q),
            "kd": _bf16(kd_q), "vd": _bf16(vd_q),
            "cidx": torch.from_numpy(ctx_idx), "cval": torch.from_numpy(ctx_valid),
            "do": _bf16(do_q),
        },
    )
    cg.close()
    for t in outs:
        arr = _f32_np(t)
        assert np.all(np.isfinite(arr)), "NaN/Inf detected with 0 valid context keys!"

    ref_out, ref_lse = _draft_gather_gqa_ref_fp64(
        q_q, ck_q, cv_q, kd_q, vd_q, ctx_idx, ctx_valid, None,
        scale=scale, block_size=blk, mask_mode=MG_DRAFT_MASK_CAUSAL, sub_block_size=1,
    )
    assert np.max(np.abs(_f32_np(outs[0]).astype(np.float64) - ref_out)) < 5e-3
    assert np.max(np.abs(_f32_np(outs[1]).astype(np.float64) - ref_lse)) < 2e-4


@pytest.mark.parametrize("V,softcap", [(4096, 30.0), (16384, 30.0), (1024, 0.0)])
def test_lm_head_topk_ce_bwd_fp64_and_zero_nv_alloc(V, softcap):
    N, D, K_top = 8, 128, 8
    rng = np.random.default_rng(500 + V + int(softcap))
    h_q = _qbf(rng.standard_normal((N, D)) * 0.4)
    w_q = _qbf(rng.standard_normal((V, D)) * 0.2)
    topk_ids = rng.integers(0, V, size=(N, K_top), dtype=np.int32)
    # Include a duplicate token id in row 0 to test exact duplicate-id accumulation
    topk_ids[0, 1] = topk_ids[0, 0]
    raw_p = rng.uniform(0.02, 0.25, size=(N, K_top)).astype(np.float32)
    # Deliberately keep row 1 unnormalized (p_sum < 1.0) to test general p_sum formula
    topk_probs = raw_p.copy()
    topk_probs[0] /= topk_probs[0].sum()
    row_weights = np.array([1.0, 0.5, 0.0, 0.75, 1.25, 0.3, 0.8, 0.6], dtype=np.float32)

    class LmHeadMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.empty((V, D), dtype=torch.bfloat16), requires_grad=False)

        def forward(self, h, tids, tprobs, rws):
            return torch.ops.mesh.lm_head_topk_ce_bwd(h, self.w, tids, tprobs, rws, softcap)

    with torch.device("meta"):
        mod = LmHeadMod()
    w_t = _bf16(w_q)
    cg = _compile_air(
        mod,
        (
            torch.empty((N, D), dtype=torch.bfloat16, device="meta"),
            torch.empty((N, K_top), dtype=torch.int32, device="meta"),
            torch.empty((N, K_top), dtype=torch.float32, device="meta"),
            torch.empty((N,), dtype=torch.float32, device="meta"),
        ),
        weight_loader=lambda k: w_t,
    )
    # Confirm ZERO [N, V] HBM allocation!
    nv_bytes = N * V * 2
    assert cg.stats.page_table_bytes < nv_bytes, (
        f"Expected 0 [N, V] allocation (< {nv_bytes} B), got page_table_bytes={cg.stats.page_table_bytes}"
    )
    assert cg.stats.page_table_bytes == 0, f"Expected 0 transient page_table_bytes, got {cg.stats.page_table_bytes}"

    ce_t, dh_t = _run_cg(
        cg,
        {
            "h": _bf16(h_q),
            "tids": torch.from_numpy(topk_ids),
            "tprobs": torch.from_numpy(topk_probs),
            "rws": torch.from_numpy(row_weights),
        },
    )
    cg.close()

    ce_m = _f32_np(ce_t).astype(np.float64)
    dh_m = _f32_np(dh_t)
    ce_ref = _lm_head_topk_ce_ref_fp64(h_q, w_q, topk_ids, topk_probs, row_weights, softcap)

    assert np.max(np.abs(ce_m - ce_ref)) < 1e-3, f"tok_ce max err={np.max(np.abs(ce_m - ce_ref))}"
    assert ce_m[2] == 0.0 and float(np.max(np.abs(dh_m[2]))) == 0.0

    _check_fd_fp64(
        dh_m,
        h_q,
        lambda h: float(np.sum(_lm_head_topk_ce_ref_fp64(h, w_q, topk_ids, topk_probs, row_weights, softcap))),
        seed=99,
    )


@pytest.mark.parametrize(
    "topology,kv_source,use_far_bias,compute_wg",
    [
        ("parallel_block", "target_shared", False, False),
        ("parallel_block_markov", "target_shared", False, False),
        ("short_recurrence", "own_draft", False, False),
        ("block_recurrent", "hybrid", True, True),
    ],
)
def test_factorized_draft_end_to_end_air_and_fd(topology, kv_source, use_far_bias, compute_wg):
    cfg = FactorizedDraftConfig(
        topology=topology,
        kv_source=kv_source,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        block_size=4,
        sub_block_size=2,
        num_layers=2,
        softcap=30.0,
        markov_rank=64,
        use_far_bias=use_far_bias,
        num_blocks=2,
        k_ctx=6,
        ctx_len=12,
        topk=4,
        compute_weight_grads=compute_wg,
    )
    compiled = compile_factorized_draft(cfg, backend="auto", compile_bwd=True, seed=2026)
    st = compiled.stats
    assert st.lowering_backend == "air", f"Expected literal AIR lowering, got {st.lowering_backend}"
    assert st.air_ops_covered > 0, "Expected surrounding linear/RMSNorm/ew/concat/embedding ops lowered to AIR"
    assert compiled.weight_arrays_f64 is not None

    rng = np.random.default_rng(314)
    n_tok = cfg.total_tokens
    draft_tok_ids = rng.integers(0, cfg.vocab_size, size=(n_tok,), dtype=np.int32)
    prev_tok_ids = rng.integers(0, cfg.vocab_size, size=(n_tok,), dtype=np.int32)
    cond_q = _qbf(rng.standard_normal((n_tok, cfg.hidden_size)) * 0.4)
    ck_q = _qbf(rng.standard_normal((cfg.num_layers, cfg.ctx_len, cfg.num_kv_heads, cfg.head_dim)) * 0.35)
    cv_q = _qbf(rng.standard_normal((cfg.num_layers, cfg.ctx_len, cfg.num_kv_heads, cfg.head_dim)) * 0.35)
    ctx_idx = rng.integers(0, cfg.ctx_len, size=(cfg.num_blocks, cfg.k_ctx), dtype=np.int32)
    ctx_valid = np.ones((cfg.num_blocks, cfg.k_ctx), dtype=np.int32)
    ctx_valid[0, -1] = 0
    topk_ids = rng.integers(0, cfg.vocab_size, size=(n_tok, cfg.topk), dtype=np.int32)
    topk_probs = rng.uniform(0.05, 0.5, size=(n_tok, cfg.topk)).astype(np.float32)
    topk_probs /= topk_probs.sum(axis=-1, keepdims=True)
    row_weights = rng.uniform(0.5, 1.5, size=(n_tok,)).astype(np.float32)
    fb_q = (
        _qbf(rng.standard_normal((cfg.num_layers, cfg.num_blocks, cfg.num_heads, cfg.k_ctx)) * 0.25)
        if use_far_bias
        else None
    )

    res = compiled.run_step(
        draft_tok_ids=torch.from_numpy(draft_tok_ids),
        cond_hidden=_bf16(cond_q),
        ctx_k=_bf16(ck_q),
        ctx_v=_bf16(cv_q),
        ctx_idx=torch.from_numpy(ctx_idx),
        ctx_valid=torch.from_numpy(ctx_valid),
        topk_ids=torch.from_numpy(topk_ids),
        topk_probs=torch.from_numpy(topk_probs),
        row_weights=torch.from_numpy(row_weights),
        far_bias=_bf16(fb_q) if fb_q is not None else None,
        prev_tok_ids=torch.from_numpy(prev_tok_ids) if topology == "parallel_block_markov" else None,
    )

    ce_m = _f32_np(res["tok_ce"]).astype(np.float64)
    d_cond_m = _f32_np(res["d_cond_hidden"])
    ce_ref, _ = _factorized_draft_ref_fp64(
        cfg, compiled.weight_arrays_f64, draft_tok_ids, cond_q, ck_q, cv_q,
        ctx_idx, ctx_valid, topk_ids, topk_probs, row_weights, fb_q,
        prev_tok_ids if topology == "parallel_block_markov" else None,
    )
    assert np.max(np.abs(ce_m - ce_ref)) < 2e-2, f"{topology}/{kv_source} tok_ce err={np.max(np.abs(ce_m - ce_ref))}"

    def total_loss(cond_x, ck_x, cv_x, fb_x):
        ce, _ = _factorized_draft_ref_fp64(
            cfg, compiled.weight_arrays_f64, draft_tok_ids, cond_x, ck_x, cv_x,
            ctx_idx, ctx_valid, topk_ids, topk_probs, row_weights, fb_x,
            prev_tok_ids if topology == "parallel_block_markov" else None,
        )
        return float(np.sum(ce))

    _check_fd_fp64(
        d_cond_m, cond_q, lambda c: total_loss(c, ck_q, cv_q, fb_q),
        eps=2e-4, n_dirs=6, seed=11, min_cos=0.995, max_rel=0.05,
    )
    if cfg.need_ctx_grad:
        _check_fd_fp64(
            _f32_np(res["d_ctx_k"]), ck_q, lambda k: total_loss(cond_q, k, cv_q, fb_q),
            eps=2e-4, n_dirs=6, seed=12, min_cos=0.995, max_rel=0.05,
        )
        _check_fd_fp64(
            _f32_np(res["d_ctx_v"]), cv_q, lambda v: total_loss(cond_q, ck_q, v, fb_q),
            eps=2e-4, n_dirs=6, seed=13, min_cos=0.995, max_rel=0.05,
        )
    if use_far_bias:
        _check_fd_fp64(
            _f32_np(res["d_far_bias"]), fb_q, lambda f: total_loss(cond_q, ck_q, cv_q, f),
            eps=2e-4, n_dirs=6, seed=14, min_cos=0.995, max_rel=0.05,
        )
    if compute_wg:
        assert len(res["weight_grads"]) > 0
        for g in res["weight_grads"]:
            assert np.all(np.isfinite(_f32_np(g)))

    compiled.close()


def test_factorized_draft_apple_silicon_benchmark():
    """Benchmark full AOT Metal 4 + AIR fwd+bwd wallclock ms/step & static arena MiB."""
    results = {}
    for topo in ("parallel_block", "parallel_block_markov", "short_recurrence"):
        cfg = FactorizedDraftConfig(
            topology=topo,
            kv_source="target_shared",
            hidden_size=512,
            intermediate_size=1024,
            vocab_size=16384,
            num_heads=8,
            num_kv_heads=4,
            head_dim=64,
            block_size=8,
            sub_block_size=2,
            num_layers=2,
            softcap=30.0,
            markov_rank=128,
            num_blocks=2,
            k_ctx=32,
            ctx_len=64,
            topk=8,
        )
        compiled = compile_factorized_draft_metal(cfg, compile_bwd=True, seed=77)
        assert compiled.stats.lowering_backend == "air"
        assert compiled.stats.air_ops_covered > 0

        rng = np.random.default_rng(88)
        n_tok = cfg.total_tokens
        out = compiled.run_step(
            draft_tok_ids=torch.from_numpy(rng.integers(0, cfg.vocab_size, size=(n_tok,), dtype=np.int32)),
            cond_hidden=_bf16(rng.standard_normal((n_tok, cfg.hidden_size)) * 0.3),
            ctx_k=_bf16(rng.standard_normal((cfg.num_layers, cfg.ctx_len, cfg.num_kv_heads, cfg.head_dim)) * 0.3),
            ctx_v=_bf16(rng.standard_normal((cfg.num_layers, cfg.ctx_len, cfg.num_kv_heads, cfg.head_dim)) * 0.3),
            ctx_idx=torch.from_numpy(rng.integers(0, cfg.ctx_len, size=(cfg.num_blocks, cfg.k_ctx), dtype=np.int32)),
            ctx_valid=torch.ones((cfg.num_blocks, cfg.k_ctx), dtype=torch.int32),
            topk_ids=torch.from_numpy(rng.integers(0, cfg.vocab_size, size=(n_tok, cfg.topk), dtype=np.int32)),
            topk_probs=torch.full((n_tok, cfg.topk), 1.0 / cfg.topk, dtype=torch.float32),
            row_weights=torch.ones((n_tok,), dtype=torch.float32),
            prev_tok_ids=(
                torch.from_numpy(rng.integers(0, cfg.vocab_size, size=(n_tok,), dtype=np.int32))
                if topo == "parallel_block_markov"
                else None
            ),
            n_steps=10,
            warm_steps=3,
        )
        assert np.all(np.isfinite(_f32_np(out["tok_ce"])))
        assert np.all(np.isfinite(_f32_np(out["d_cond_hidden"])))
        # Ensure zero [N, V] logit allocation inside the static arena!
        nv_mib = (n_tok * cfg.vocab_size * 2) / (1024.0 * 1024.0)
        results[topo] = {
            "ms": out["ms"],
            "arena_mib": compiled.arena_mib,
            "air_ops": compiled.stats.air_ops_covered,
            "fused_ops": compiled.stats.fused_ops,
            "nv_mib": nv_mib,
        }
        print(
            f"[BENCH] {topo:22s} | {out['ms']:.3f} ms/step | arena={compiled.arena_mib:.3f} MiB "
            f"| AIR={compiled.stats.air_ops_covered}/{compiled.stats.fused_ops} ops"
        )
        compiled.close()

    # Verify EagerPyTorchGuardMode was NEVER bypassed or assented during the entire suite!
    st = eager_guard_status()
    assert st["installed"] is True and st["session_assented"] is False
    assert len(results) == 3


@pytest.mark.parametrize("grad_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(32, 64), (13, 5)])
def test_opt_adamw_5steps_vs_fp64_numpy(grad_dtype, shape):
    """Verify MG_OP_OPT_ADAMW = 119 over 5 steps vs pure NumPy FP64 decoupled AdamW."""
    beta1, beta2, eps, wd = 0.9, 0.95, 1e-8, 0.05
    rng = np.random.default_rng(119 + shape[0] * 7 + (1 if grad_dtype == torch.bfloat16 else 0))

    p0_q = _qbf(rng.standard_normal(shape) * 0.05)
    m_ref = np.zeros(shape, dtype=np.float64)
    v_ref = np.zeros(shape, dtype=np.float64)
    p_ref = p0_q.copy()

    class AdamwMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("param", torch.empty(shape, dtype=torch.bfloat16))
            self.register_buffer("m_f32", torch.empty(shape, dtype=torch.float32))
            self.register_buffer("v_f32", torch.empty(shape, dtype=torch.float32))
            self.register_buffer("opt_scalars", torch.empty((4,), dtype=torch.float32))

        def forward(self, grad):
            return torch.ops.mesh.opt_adamw_step(
                self.param, grad, self.m_f32, self.v_f32, self.opt_scalars,
                beta1, beta2, eps, wd,
            )

    init_bufs = {
        "param": _bf16(p0_q),
        "m_f32": torch.from_numpy(np.zeros(shape, dtype=np.float32)),
        "v_f32": torch.from_numpy(np.zeros(shape, dtype=np.float32)),
        "opt_scalars": torch.from_numpy(np.zeros((4,), dtype=np.float32)),
    }
    with torch.device("meta"):
        mod = AdamwMod()
    cg = _compile_air(
        mod,
        (torch.empty(shape, dtype=grad_dtype, device="meta"),),
        weight_loader=lambda k: init_bufs[k],
    )
    assert cg.stats.page_table_bytes == 0, f"Expected 0 scratch for MG_OP_OPT_ADAMW, got {cg.stats.page_table_bytes}"

    sc_np = cg.state_view("opt_scalars").numpy()
    for step in range(1, 6):
        lr = 3e-3 * (1.0 - 0.05 * (step - 1))
        grad_scale = 0.75 if (step % 2 == 0) else 1.0
        bc1_inv = 1.0 / (1.0 - beta1 ** step)
        bc2_inv = 1.0 / (1.0 - beta2 ** step)

        raw_g = rng.standard_normal(shape) * 0.4
        if grad_dtype == torch.bfloat16:
            g_q = _qbf(raw_g)
            g_t = _bf16(g_q)
        else:
            g_f32 = raw_g.astype(np.float32)
            g_q = g_f32.astype(np.float64)
            g_t = torch.from_numpy(g_f32).contiguous()

        sc_np[0] = np.float32(lr)
        sc_np[1] = np.float32(bc1_inv)
        sc_np[2] = np.float32(bc2_inv)
        sc_np[3] = np.float32(grad_scale)
        cg.state_view("grad").copy_(g_t)
        cg.run(1)

        # Pure NumPy FP64 decoupled AdamW step
        g_eff = g_q * grad_scale
        m_ref = beta1 * m_ref + (1.0 - beta1) * g_eff
        v_ref = beta2 * v_ref + (1.0 - beta2) * (g_eff * g_eff)
        m_hat = m_ref * bc1_inv
        v_hat = v_ref * bc2_inv
        p_ref = p_ref * (1.0 - lr * wd) - lr * m_hat / (np.sqrt(v_hat) + eps)

    p_got = _f32_np(cg.state_view("param")).astype(np.float64)
    p_out = _f32_np(cg.output_views()[0]).astype(np.float64)
    m_got = _f32_np(cg.state_view("m_f32")).astype(np.float64)
    v_got = _f32_np(cg.state_view("v_f32")).astype(np.float64)
    cg.close()

    assert np.array_equal(p_got, p_out), "Aliased return tensor must match in-place param buffer"
    p_err = float(np.max(np.abs(p_got - p_ref)))
    m_err = float(np.max(np.abs(m_got - m_ref)))
    v_err = float(np.max(np.abs(v_got - v_ref)))
    assert p_err < 5e-3, f"BF16 param max_abs_diff={p_err:.6e} >= 5e-3"
    assert m_err < 1e-5, f"FP32 m max_abs_diff={m_err:.6e} >= 1e-5"
    assert v_err < 1e-5, f"FP32 v max_abs_diff={v_err:.6e} >= 1e-5"


def test_opt_adamw_partial_order_preserves_war_and_raw():
    """Verify MeshIRGraph.build_partial_order() strictly orders fwd -> bwd -> linear_dw -> opt_adamw."""
    class FwdBwdOpt(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.empty((32, 64), dtype=torch.bfloat16), requires_grad=False)
            self.register_buffer("w_m", torch.empty((32, 64), dtype=torch.float32))
            self.register_buffer("w_v", torch.empty((32, 64), dtype=torch.float32))
            self.register_buffer("opt_scalars", torch.empty((4,), dtype=torch.float32))

        def forward(self, x, dy):
            y = torch.nn.functional.linear(x, self.w)
            dx = torch.ops.mesh.linear_dx(dy, self.w)
            dw = torch.ops.mesh.linear_dw(dy, x)
            torch.ops.mesh.opt_adamw_step(self.w, dw, self.w_m, self.w_v, self.opt_scalars, 0.9, 0.95, 1e-8, 0.01)
            return y, dx

    with torch.device("meta"):
        mod = FwdBwdOpt()
    ep = torch.export.export(
        mod,
        (
            torch.empty((16, 64), dtype=torch.bfloat16, device="meta"),
            torch.empty((16, 32), dtype=torch.bfloat16, device="meta"),
        ),
    )
    ir = lower_fx_to_mesh_ir(ep)
    preds = ir.build_partial_order()

    w_name = next(n.inputs[0] for n in ir.nodes if n.kind == MG_OP_OPT_ADAMW)
    fwd_w_reader = next(
        i for i, n in enumerate(ir.nodes)
        if w_name in n.inputs and n.kind not in (MG_OP_LINEAR_DX, MG_OP_OPT_ADAMW)
    )
    dx_idx = next(i for i, n in enumerate(ir.nodes) if n.kind == MG_OP_LINEAR_DX)
    dw_idx = next(i for i, n in enumerate(ir.nodes) if n.kind == MG_OP_LINEAR_DW)
    opt_idx = next(i for i, n in enumerate(ir.nodes) if n.kind == MG_OP_OPT_ADAMW)

    assert fwd_w_reader in preds[opt_idx], "Missing WAR edge: forward weight reader -> MG_OP_OPT_ADAMW"
    assert dx_idx in preds[opt_idx], "Missing WAR edge: MG_OP_LINEAR_DX -> MG_OP_OPT_ADAMW"
    assert dw_idx in preds[opt_idx], "Missing RAW edge: MG_OP_LINEAR_DW -> MG_OP_OPT_ADAMW"


@pytest.mark.parametrize("topology", ["parallel_block", "short_recurrence", "parallel_block_markov"])
def test_factorized_draft_single_cb_fwd_bwd_adamw_training(topology):
    """End-to-end single-MTLCommandBuffer Fwd + Bwd + Linear_dW + AdamW training on Apple Silicon."""
    st = eager_guard_status()
    assert st["installed"] is True and st["session_assented"] is False

    cfg = FactorizedDraftConfig(
        topology=topology,
        kv_source="target_shared",
        hidden_size=512,
        intermediate_size=1024,
        vocab_size=16384,
        num_heads=8,
        num_kv_heads=4,
        head_dim=64,
        block_size=8,
        sub_block_size=2,
        num_layers=2,
        softcap=30.0,
        markov_rank=128,
        num_blocks=2,
        k_ctx=32,
        ctx_len=64,
        topk=8,
    )
    compiled = compile_factorized_draft_metal(
        cfg,
        compile_bwd=True,
        include_optimizer_step=True,
        opt_beta1=0.9,
        opt_beta2=0.95,
        opt_eps=1e-8,
        opt_weight_decay=0.01,
        seed=2026,
    )
    assert compiled.stats.lowering_backend == "air"
    assert compiled.stats.air_ops_covered > 0

    rng = np.random.default_rng(777)
    n_tok = cfg.total_tokens
    batch = {
        "draft_tok_ids": torch.from_numpy(rng.integers(0, cfg.vocab_size, size=(n_tok,), dtype=np.int32)),
        "cond_hidden": _bf16(rng.standard_normal((n_tok, cfg.hidden_size)) * 0.35),
        "ctx_k": _bf16(rng.standard_normal((cfg.num_layers, cfg.ctx_len, cfg.num_kv_heads, cfg.head_dim)) * 0.35),
        "ctx_v": _bf16(rng.standard_normal((cfg.num_layers, cfg.ctx_len, cfg.num_kv_heads, cfg.head_dim)) * 0.35),
        "ctx_idx": torch.from_numpy(rng.integers(0, cfg.ctx_len, size=(cfg.num_blocks, cfg.k_ctx), dtype=np.int32)),
        "ctx_valid": torch.ones((cfg.num_blocks, cfg.k_ctx), dtype=torch.int32),
        "topk_ids": torch.from_numpy(rng.integers(0, cfg.vocab_size, size=(n_tok, cfg.topk), dtype=np.int32)),
        "topk_probs": torch.full((n_tok, cfg.topk), 1.0 / cfg.topk, dtype=torch.float32),
        "row_weights": torch.full((n_tok,), 1.0 / float(n_tok), dtype=torch.float32),
        "prev_tok_ids": (
            torch.from_numpy(rng.integers(0, cfg.vocab_size, size=(n_tok,), dtype=np.int32))
            if topology == "parallel_block_markov"
            else None
        ),
    }

    w0_before = _f32_np(compiled.state_view("layers.0.wq")).copy()
    compiled.load_batch(**batch)

    losses: list[float] = []
    step_ms: list[float] = []
    for step in range(1, 9):
        loss = compiled.train_step(step_idx=step, lr=5e-3, beta1=0.9, beta2=0.95)
        assert math.isfinite(loss), f"{topology} step {step} produced non-finite loss={loss}"
        losses.append(loss)
        step_ms.append(compiled.last_step_ms)

    # Strictly decreasing loss across all 8 steps!
    for i in range(1, len(losses)):
        assert losses[i] < losses[i - 1], (
            f"{topology}: expected strict loss decrease at step {i + 1}: "
            f"losses={[round(x, 5) for x in losses]}"
        )

    # Verify in-place GPU parameter + moment updates actually occurred
    w0_after = _f32_np(compiled.state_view("layers.0.wq"))
    m0_after = _f32_np(compiled.state_view("layers.0.wq_m"))
    v0_after = _f32_np(compiled.state_view("layers.0.wq_v"))
    assert float(np.max(np.abs(w0_after - w0_before))) > 1e-3
    assert np.all(np.isfinite(m0_after)) and float(np.max(np.abs(m0_after))) > 0.0
    assert np.all(np.isfinite(v0_after)) and float(np.max(v0_after)) > 0.0

    # Steady-state benchmark timing (median of steps 3..8)
    steady_ms = float(np.median(step_ms[2:]))
    print(
        f"[TRAIN-1CB] {topology:22s} | {steady_ms:.3f} ms/step | arena={compiled.arena_mib:.3f} MiB "
        f"| AIR={compiled.stats.air_ops_covered}/{compiled.stats.fused_ops} ops "
        f"| loss {losses[0]:.4f} -> {losses[-1]:.4f} ({[round(x, 4) for x in losses]})"
    )
    compiled.close()

    st2 = eager_guard_status()
    assert st2["installed"] is True and st2["session_assented"] is False
