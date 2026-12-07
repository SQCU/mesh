# SPDX-License-Identifier: Apache-2.0
"""Lagrangian Dual RD-Codec Optimizer & Factored Offline Weight Packers."""

from __future__ import annotations

import heapq, math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from . import codec_algebra as ca
from .abi_schema import EDGE_BUFFER_ALIGN_BYTES, align_up_bytes, tail_scale_offset_bytes
from .codec_algebra import (
    RAD_FWHT64_BASIS, AtomId, AtomKind, BasisKind, BlockSplitSum, BlockStratum, CodecAtom,
    CodecDescriptor, CodecExpr, DataDomain, DiagonalGauge, KVCacheCodec, LogRangeCode, LutKind,
    NoFeasiblePlanError, OrthoBasis, OrthoKind, OrthoWrap, RecurrentCarryCodec, ResidualCode,
    RoundingMode, ScaleFmt, SparseDtype, SparseOutlierSplit, StreamLutCode, SubspaceSplitSum,
    TensorMoments, WireCodecExpr,
)
from .codec_micro_ir import lower_codec_expr
from .hardware_model import ClusterGraph, HwOperand, M5_ULTRA_NODE, NodeArch, derive_cut_comm_cost

if TYPE_CHECKING:
    from .graph_lowering_dp import SolvedTileGraph

LLOYD_MAX_G16: tuple[float, ...] = (-2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284, 0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326)
_FP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_MASK64 = (1 << 64) - 1

# 1. Global Multi-Layer Lagrangian / Convex-Hull Network Optimizer
@dataclass(frozen=True)
class LayerCodecSpec:
    name: str; layer_idx: int; m: int; n: int; k: int
    fisher_sensitivity: float = 1.0; channel_norms: tuple[float, ...] | None = None; tensor_moments: TensorMoments | None = None
    is_recurrent: bool = False
    domain: DataDomain = DataDomain.WEIGHT; seq_len: int = 4096; hot_window: int = 128; key_value_tied: bool = False
    kv_mode: str = "standard"; kv_storage_factor: float | None = None; window_len: int = 0; basis_hoisted_qk: bool = True
    comm_cut_left: tuple[Any, ...] = (); comm_cut_right: tuple[Any, ...] = (); link_gbs: float = 10.0; link_latency_us: float = 1.5
    pipelined: bool = True; in_switch_reduce: bool = False; error_feedback: bool = False; has_hessian: bool = False; hessian_64: Any = None

@dataclass(frozen=True)
class LayerCodecCandidate:
    expr: CodecExpr; bpe: float; total_bytes: float; snr_db: float; weighted_kl: float; time_us: float
    lyapunov_shift: float; byte_time: float = 0.0; realized_rounding: str = "rtn"

@dataclass(frozen=True)
class LayerCodecAssignment:
    name: str; layer_idx: int; depth_idx: int; expr: CodecExpr; carry_codec: RecurrentCarryCodec | None
    bpe: float; total_bytes: float; snr_db: float; weighted_kl: float; time_us: float
    domain: DataDomain = DataDomain.WEIGHT; realized_rounding: str = "rtn"

@dataclass(frozen=True)
class NetworkCodecPlan:
    node_sku: str; assignments: tuple[LayerCodecAssignment, ...]; avg_bpe: float; total_weight_bytes: float
    total_weighted_kl: float; total_time_us: float; all_lyapunov_stable: bool
    domain_bytes: tuple[tuple[str, float], ...] = (); domain_time_us: tuple[tuple[str, float], ...] = ()
    feasible: bool = True; violations: tuple[str, ...] = ()

def _lower_convex_hull(pts: list[LayerCodecCandidate], cost_key: str = "total_bytes") -> list[LayerCodecCandidate]:
    pareto, best_kl = [], math.inf
    for p in sorted(pts, key=lambda x: (getattr(x, cost_key), x.weighted_kl, x.time_us)):
        if p.weighted_kl < best_kl - 1e-12: pareto.append(p); best_kl = p.weighted_kl
    hull: list[LayerCodecCandidate] = []
    for p in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (b.weighted_kl - a.weighted_kl) * (getattr(p, cost_key) - getattr(b, cost_key)) >= (p.weighted_kl - b.weighted_kl) * (getattr(b, cost_key) - getattr(a, cost_key)): hull.pop()
            else: break
        hull.append(p)
    return hull

def _spec_elems(s: LayerCodecSpec) -> float:
    if s.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
        es = min(max(1, int(s.seq_len)), int(s.window_len)) if int(s.window_len) > 0 else max(1, int(s.seq_len))
        return 2.0 * es * max(1, s.n) * max(1, s.k)
    return float(max(1, s.m) * max(1, s.n)) if s.domain == DataDomain.WIRE_COMM else float(s.n * s.k)

def _build_layer_frontier(
    spec: LayerCodecSpec, node: NodeArch, *, cluster: ClusterGraph | None, depth_L: int, depth_idx: int,
    temperature: float, max_lyapunov_shift: float,
    cost_objective: str, partner_bases: Sequence[OrthoBasis] | None, fail_closed: bool, violations: list[str],
    require_measured: bool = False,
) -> list[LayerCodecCandidate]:
    eff_bw, n_el, energies, rr, use_cut = max(node.total_dram_bw_gbs * node.mem_bw_efficiency * 1e9, 1.0), _spec_elems(spec), None, "rtn", False
    cands: list[CodecExpr]
    if spec.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
        hp_kv: CodecExpr = ca.ATOM_FP8_E4M3 if node.supports_mma(HwOperand.FP8) else OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT8)
        hots: tuple[CodecExpr, ...] = (hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT8), SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT6)))
        colds: list[CodecExpr] = [OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT8), SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT6)), OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT6), SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4)), OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4), ca.ATOM_RVQ_27B, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_LUT4_16)]
        cands = [KVCacheCodec(hc, cc, int(spec.hot_window), max(1, int(spec.seq_len)), bool(spec.key_value_tied), 4, str(spec.kv_mode), spec.kv_storage_factor, int(spec.window_len), bool(spec.basis_hoisted_qk)) for hc in hots for cc in colds if ca.effective_bpe(cc) <= ca.effective_bpe(hc) + 1e-6]
    elif spec.domain == DataDomain.WIRE_COMM:
        use_cut = bool(cluster is not None and spec.comm_cut_left and spec.comm_cut_right)
        if use_cut:
            assert cluster is not None
            if (lgbs := cluster.cut_capacity_gbs(spec.comm_cut_left, spec.comm_cut_right)) <= 0.0:
                raise NoFeasiblePlanError(f"Disconnected cut for wire spec {spec.name!r}: {spec.comm_cut_left} -> {spec.comm_cut_right}")
            llat = cluster.subgroup_diameter_us(tuple(dict.fromkeys((*spec.comm_cut_left, *spec.comm_cut_right))))
        else: lgbs, llat = float(spec.link_gbs), float(spec.link_latency_us)
        wire_link = ca.DirectedLink(0, 1, 1, max(0.1, float(lgbs)), max(0.0, float(llat)))
        wire_pts = ca.solve_compositional_codec_dp(
            wire_link, tensor_moments=spec.tensor_moments, partner_bases=partner_bases,
            depth_L=1, depth_idx=depth_idx, temperature=temperature, m=max(1, int(spec.m)), n=max(64, int(spec.n)), k=64,
            max_lyapunov_shift=max_lyapunov_shift, node=node,
        )
        wire_leaves = [pt.expr.payload if isinstance(pt.expr, WireCodecExpr) else pt.expr for pt in wire_pts]
        cands = [WireCodecExpr(lv, lgbs, llat, bool(spec.pipelined), bool(spec.in_switch_reduce), RecurrentCarryCodec(lv, ca.ATOM_INT8, True, 64) if spec.error_feedback else None) for lv in wire_leaves]
    else:
        nt, kt = int(spec.n), int(spec.k)
        if spec.channel_norms and len(spec.channel_norms) == kt:
            energies = [float(v) ** 2 for v in spec.channel_norms]
        elif require_measured:
            raise NoFeasiblePlanError(f"Layer {spec.name!r} requires measured channel_norms of length {kt} when require_measured=True")
        else:
            energies = None
        rr = "ldlq" if (spec.has_hessian or spec.hessian_64 is not None) else "rtn"
        cands = [pt.expr for pt in ca.solve_compositional_codec_dp(
            node, channel_energies=energies, tensor_moments=spec.tensor_moments, partner_bases=partner_bases,
            depth_L=depth_L, depth_idx=depth_idx, temperature=temperature, m=int(spec.m), n=nt, k=kt,
            max_lyapunov_shift=max_lyapunov_shift, require_measured=require_measured,
        )]
    pts, stable = [], []
    for ex in cands:
        mom = ca.evaluate_operator_moments(ex, channel_energies=energies, tensor_moments=spec.tensor_moments, partner_bases=partner_bases)
        bpe, snr, kl, tus = ca.evaluate_codec_expr(ex, channel_energies=energies, tensor_moments=spec.tensor_moments, partner_bases=partner_bases, m=int(spec.m), n=int(spec.n), k=int(spec.k), node_arch=node, basis_hoisted=True, depth_L=depth_L, temperature=temperature)
        tb = n_el * (bpe / 8.0)
        if spec.domain == DataDomain.WIRE_COMM and isinstance(ex, WireCodecExpr):
            if use_cut and cluster is not None:
                cc_cost = derive_cut_comm_cost(cluster, tuple(dict.fromkeys((*spec.comm_cut_left, *spec.comm_cut_right))), int(n_el), ca._codec_expr_structure(ex.payload), pipelined=bool(spec.pipelined))
                tus, tb = round(cc_cost.time_us, 3), cc_cost.wire_bytes
            else: tus = ex.latency_us + (tb / max(ex.link_gbs * 1e9, 1.0)) * 1e6
        c = LayerCodecCandidate(ex, bpe, tb, snr, spec.fisher_sensitivity * kl, tus, mom.lyapunov_shift, tb + (tus * 1e-6) * eff_bw, rr)
        pts.append(c)
        if mom.lyapunov_stable(max_lyapunov_shift): stable.append(c)
    if not stable:
        msg = f"lyapunov_unstable({spec.name}): min_shift={min((p.lyapunov_shift for p in pts), default=math.inf):.6g} > {max_lyapunov_shift:.6g}"
        if fail_closed: raise NoFeasiblePlanError(msg)
        violations.append(msg)
    return _lower_convex_hull(stable or pts, cost_key=cost_objective)

def optimize_network_codecs(
    layers: Sequence[LayerCodecSpec], target: str | NodeArch = M5_ULTRA_NODE, *, cluster: ClusterGraph | None = None,
    max_avg_bpe: float | None = 5.5, max_total_bytes: float | None = None, max_total_kl: float | None = None,
    temperature: float = 0.7, max_lyapunov_shift: float = 0.015,
    cost_objective: str = "total_bytes", vram_headroom_frac: float = 0.80, fail_closed: bool = True,
    require_measured: bool = False,
) -> NetworkCodecPlan:
    if cluster is not None and not cluster.is_connected(): raise NoFeasiblePlanError(f"Disconnected ClusterGraph nodes={cluster.node_ids}")
    node = ca.resolve_target_node(target)
    if not layers: return NetworkCodecPlan(node.sku_id, (), 0.0, 0.0, 0.0, 0.0, True)
    depth_L, total_p = max(1, len(layers)), sum(_spec_elems(l) for l in layers)
    byte_cap = min(node.total_dram_bytes * vram_headroom_frac, float(max_total_bytes) if max_total_bytes is not None else math.inf, total_p * (float(max_avg_bpe) / 8.0) if (max_avg_bpe is not None and total_p > 0.0) else math.inf)
    w_depths = {int(s.layer_idx) & 63 for s in layers if s.domain == DataDomain.WEIGHT}
    viols: list[str] = []
    frontiers = [_build_layer_frontier(s, node, cluster=cluster, depth_L=depth_L, depth_idx=int(s.layer_idx) & 63, temperature=temperature, max_lyapunov_shift=max_lyapunov_shift, cost_objective=cost_objective, partner_bases=(ca.antithetic_fwht64_basis((int(s.layer_idx) & 63) ^ 1),) if (s.domain == DataDomain.WEIGHT and ((int(s.layer_idx) & 63) ^ 1) in w_depths) else None, fail_closed=fail_closed, violations=viols, require_measured=require_measured) for s in layers]
    pos = [0] * len(layers)
    cur_b = sum(f[0].total_bytes for f in frontiers)
    if cur_b > byte_cap + 1e-6 and cost_objective != "total_bytes":
        pos = [min(range(len(f)), key=lambda k: f[k].total_bytes) for f in frontiers]
        cur_b = sum(frontiers[i][pos[i]].total_bytes for i in range(len(layers)))
    cur_kl = sum(frontiers[i][pos[i]].weighted_kl for i in range(len(layers)))
    if cur_b > byte_cap + 1e-6: viols.append(f"byte_budget_exceeded: min_bytes={cur_b:.1f} > byte_cap={byte_cap:.1f}")
    else:
        heap: list[tuple[float, int, int]] = []
        push = lambda i: heapq.heappush(heap, (-((frontiers[i][pos[i]].weighted_kl - frontiers[i][pos[i] + 1].weighted_kl) / max(getattr(frontiers[i][pos[i] + 1], cost_objective) - getattr(frontiers[i][pos[i]], cost_objective), 1e-9)), i, pos[i])) if pos[i] + 1 < len(frontiers[i]) and frontiers[i][pos[i]].weighted_kl > frontiers[i][pos[i] + 1].weighted_kl else None
        for i in range(len(layers)): push(i)
        while heap and (max_total_kl is None or cur_kl > float(max_total_kl)):
            _, i, j = heapq.heappop(heap)
            if pos[i] == j and cur_b + (frontiers[i][j + 1].total_bytes - frontiers[i][j].total_bytes) <= byte_cap + 1e-6:
                cur_b += frontiers[i][j + 1].total_bytes - frontiers[i][j].total_bytes
                cur_kl += frontiers[i][j + 1].weighted_kl - frontiers[i][j].weighted_kl
                pos[i] = j + 1; push(i)
    assigns: list[LayerCodecAssignment] = []; tot_t, all_st, max_sh = 0.0, True, 0.0; db: dict[str, float] = {}; dt: dict[str, float] = {}
    for i, s in enumerate(layers):
        ch = frontiers[i][pos[i]]
        carry = RecurrentCarryCodec(ca.ATOM_INT8, ca.ATOM_INT8, True, 64) if s.is_recurrent else None
        max_sh, all_st, tot_t = max(max_sh, ch.lyapunov_shift), all_st and (ch.lyapunov_shift <= max_lyapunov_shift), tot_t + ch.time_us
        db[s.domain.value], dt[s.domain.value] = db.get(s.domain.value, 0.0) + ch.total_bytes, dt.get(s.domain.value, 0.0) + ch.time_us
        assigns.append(LayerCodecAssignment(s.name, s.layer_idx, i, ch.expr, carry, ch.bpe, ch.total_bytes, ch.snr_db, ch.weighted_kl, ch.time_us, s.domain, ch.realized_rounding))
    if max_total_kl is not None and cur_kl > float(max_total_kl) + 1e-12: viols.append(f"kl_budget_exceeded: {cur_kl:.6g} > {float(max_total_kl):.6g}")
    if not all_st and not any(v.startswith("lyapunov_unstable") for v in viols): viols.append(f"lyapunov_unstable: max_shift={max_sh:.6g} > {max_lyapunov_shift:.6g}")
    if viols and fail_closed: raise NoFeasiblePlanError("No feasible network codec plan: " + "; ".join(viols))
    return NetworkCodecPlan(node.sku_id, tuple(assigns), round((cur_b * 8.0 / total_p) if total_p > 0.0 else 0.0, 3), cur_b, cur_kl, round(tot_t, 3), all_st, tuple(sorted((k, round(v, 1)) for k, v in db.items())), tuple(sorted((k, round(v, 3)) for k, v in dt.items())), not viols, tuple(viols))


# 2. Offline Compression, Quantizers & Descriptor Packers
def _fwht64_core(x: torch.Tensor, *, mask: int = 0, inverse: bool = False) -> torch.Tensor:
    sh, k = x.shape, int(x.shape[-1])
    if k == 0 or (k % 64) != 0: raise ValueError(f"Last dimension must be divisible by 64, got {k}")
    signs = torch.tensor([-1.0 if ((mask >> j) & 1) else 1.0 for j in range(64)], dtype=torch.float32, device=x.device) if mask else None
    y = x.to(torch.float32).reshape(-1, k // 64, 64)
    if signs is not None and not inverse: y = y * signs
    for shift in range(6):
        step = 1 << shift
        y = y.reshape(-1, k // 64, 32 // step, 2, step)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2).reshape(-1, k // 64, 64)
    y = y * 0.125
    if signs is not None and inverse: y = y * signs
    return y.reshape(sh)

def fwht64_antithetic_torch(x: torch.Tensor, *, depth_idx: int = 0, inverse: bool = False) -> torch.Tensor:
    return _fwht64_core(x, mask=(RAD_FWHT64_BASIS.rad_sign_mask ^ ca.walsh_row_mask64(depth_idx)) & _MASK64, inverse=inverse)

def rotate_hessian_64(hessian_64: torch.Tensor, depth_idx: int = 0) -> torch.Tensor:
    hr = fwht64_antithetic_torch(fwht64_antithetic_torch(hessian_64.detach().to(torch.float32), depth_idx=depth_idx).transpose(-2, -1).contiguous(), depth_idx=depth_idx)
    return 0.5 * (hr + hr.transpose(-2, -1))

def fit_weighted_lloyd_max_16(w_work: torch.Tensor, *, h_diag: torch.Tensor | None = None, init_codebook: Sequence[float] = LLOYD_MAX_G16, iters: int = 10, max_samples: int = 262144) -> tuple[float, ...]:
    w = w_work.detach().to(torch.float32)
    n, k = int(w.shape[0]), int(w.shape[1])
    wb = w.reshape(n, k // 64, 64)
    z = (wb / wb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)).abs().reshape(-1)
    if h_diag is not None:
        hd = h_diag.detach().to(torch.float32).clamp_min(1e-8)
        wt = (hd + 0.15 * max(float(hd.mean().item()), 1e-6)).sqrt().reshape(1, k // 64, 64).expand(n, k // 64, 64).reshape(-1)
    else: wt = torch.ones_like(z)
    if bool((nz := z > 1e-6).any()): z, wt = z[nz], wt[nz]
    if z.numel() > max_samples: st = max(1, z.numel() // max_samples); z, wt = z[::st], wt[::st]
    pos = torch.tensor(sorted(float(c) for c in init_codebook)[8:16], dtype=torch.float32, device=w.device)
    for _ in range(max(1, int(iters))):
        idx, np_ = (z.unsqueeze(-1) - pos.unsqueeze(0)).abs().argmin(dim=-1), pos.clone()
        for ci in range(8):
            if bool((m := idx == ci).any()) and (wsum := float(wt[m].sum().item())) > 1e-12: np_[ci] = (z[m] * wt[m]).sum() / wsum
        pos = torch.sort(np_)[0]
    pl = [float(x) for x in pos.tolist()]
    return tuple([-x for x in reversed(pl)] + pl)

def solve_diagonal_gauge(weight: torch.Tensor, act_channel_max: torch.Tensor, *, alpha: float = 0.5, eps: float = 1e-5, max_ratio: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.detach().to(torch.float32)
    w_rms = w.pow(2).mean(dim=0).sqrt()
    d = act_channel_max.detach().to(torch.float32).abs().clamp_min(eps).pow(alpha) / w_rms.clamp_min(max(eps, 0.1 * float(w_rms.median().item()))).pow(1.0 - alpha)
    d = d / torch.exp(d.clamp_min(1e-6).log().mean())
    if max_ratio is not None and float(max_ratio) > 1.0:
        d = d.clamp(1.0 / float(max_ratio), float(max_ratio))
    return d, w * d.unsqueeze(0)

def solve_optimal_diagonal_gauge(w_stack: torch.Tensor, act_rms: torch.Tensor, *, hessian_64: torch.Tensor | None = None, desc: CodecDescriptor | None = None, alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75)) -> tuple[torch.Tensor, float]:
    from .eager_guard import allow_compiler_frontend
    with allow_compiler_frontend("solve_optimal_diagonal_gauge"):
        w, k = w_stack.detach().to(torch.float32), int(w_stack.shape[1])
        if hessian_64 is None or (k % 64) != 0: return solve_diagonal_gauge(w, act_rms, alpha=0.5)[0], 0.5
        ws = w[:: max(1, int(w.shape[0]) // min(int(w.shape[0]), 256))].contiguous()
        h64 = hessian_64.detach().to(torch.float32)
        h64 = h64.unsqueeze(0).expand(k // 64, 64, 64) if h64.ndim == 2 else h64
        ev, best = desc or CodecDescriptor(AtomId.LUT4_16, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, 0, 0), (float("inf"), torch.ones((k,), dtype=torch.float32, device=w.device), 0.0)
        for a in alphas:
            dc = torch.ones((k,), dtype=torch.float32, device=w.device) if a <= 0.0 else solve_diagonal_gauge(w, act_rms, alpha=float(a))[0]
            wt, id_ = ws * dc.unsqueeze(0), (1.0 / dc).reshape(k // 64, 64)
            diff = (wt - dequant_codec_descriptor(*pack_codec_descriptor(wt, ev, hessian_64=None, use_ldlq=False), ev, int(wt.shape[0]), k)).reshape(int(wt.shape[0]), k // 64, 64)
            if (loss := float((torch.einsum("nbi,bij->nbj", diff, h64 * id_.unsqueeze(2) * id_.unsqueeze(1)) * diff).sum().item())) < best[0]: best = (loss, dc, float(a))
        return best[1], best[2]

def _ldlq_fb(hessian_64: torch.Tensor, n_blks: int, damp_frac: float, device: torch.device) -> torch.Tensor:
    h = hessian_64.detach().to(dtype=torch.float32, device=device)
    h = h.unsqueeze(0).expand(n_blks, 64, 64) if h.ndim == 2 else h
    if h.ndim != 3 or h.shape != (n_blks, 64, 64): raise ValueError(f"Expected hessian_64 [64,64] or [{n_blks},64,64], got {tuple(h.shape)}")
    dm = h.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    u = torch.linalg.cholesky(torch.linalg.inv(h + (damp_frac * dm) * torch.eye(64, dtype=torch.float32, device=device).unsqueeze(0))).transpose(-2, -1)
    return u / u.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8).unsqueeze(-1)

def quantize_block64_ldlq(weight_rot: torch.Tensor, hessian_64: torch.Tensor | None = None, *, bits: int = 4, codebook: Sequence[float] | None = None, damp_frac: float = 0.15, per_row_scale: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = weight_rot.detach().to(torch.float32)
    n, k = w.shape
    if k % 64 != 0: raise ValueError(f"K={k} must be divisible by 64")
    nb, wb = k // 64, w.reshape(n, k // 64, 64)
    fb = _ldlq_fb(hessian_64, nb, damp_frac, w.device) if hessian_64 is not None else None
    cb, qmax = (torch.tensor(list(codebook), dtype=torch.float32, device=w.device) if codebook is not None else None), float((1 << (bits - 1)) - 1)
    scales = wb.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-8) if cb is not None else ((w.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8).expand(n, nb).contiguous() if per_row_scale else (wb.abs().amax(dim=-1) / qmax).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-8))
    inv_s = 1.0 / scales
    if fb is None:
        z = wb * inv_s.unsqueeze(-1)
        if cb is not None:
            idx = (z.unsqueeze(-1) - cb).abs().argmin(dim=-1)
            return (cb[idx] * scales.unsqueeze(-1)).reshape(n, k), idx.to(torch.int32).reshape(n, k), scales
        qi = torch.round(z).clamp(-qmax, qmax)
        return (qi * scales.unsqueeze(-1)).reshape(n, k), (qi + qmax).to(torch.int32).reshape(n, k), scales
    work, q_out, codes = wb.clone(), torch.empty_like(wb), torch.empty((n, nb, 64), dtype=torch.int32, device=w.device)
    for j in range(64):
        col, z = work[:, :, j], work[:, :, j] * inv_s
        if cb is not None: idx = (z.unsqueeze(-1) - cb).abs().argmin(dim=-1); qv, codes[:, :, j] = cb[idx] * scales, idx.to(torch.int32)
        else: qi = torch.round(z).clamp(-qmax, qmax); qv, codes[:, :, j] = qi * scales, (qi + qmax).to(torch.int32)
        q_out[:, :, j] = qv
        if j + 1 < 64: work[:, :, j + 1 :] -= (col - qv).unsqueeze(-1) * fb[:, j, j + 1 :].unsqueeze(0)
    return q_out.reshape(n, k), codes.reshape(n, k), scales

def pack_residual_svd_mmse(weight: torch.Tensor, weight_hat_base: torch.Tensor, rank_r: int, *, residual_bits: int = 8, mmse_gauge: bool = True) -> dict[str, torch.Tensor | float]:
    w, wb = weight.detach().to(torch.float32), weight_hat_base.detach().to(torch.float32)
    r = max(1, min(int(rank_r), min(w.shape) - 1))
    u, s, vh = torch.linalg.svd(w - wb, full_matrices=False)
    ss, qmax = s[:r].clamp_min(0.0).sqrt(), float((1 << (residual_bits - 1)) - 1)
    ur, vr = u[:, :r] * ss.unsqueeze(0), vh[:r, :] * ss.unsqueeze(1)
    su, sv = (ur.abs().amax(dim=0, keepdim=True) / qmax).clamp_min(1e-8), (vr.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-8)
    uq, vq = torch.round(ur / su).clamp(-qmax, qmax), torch.round(vr / sv).clamp(-qmax, qmax)
    w_hat = wb + (uq * su) @ (vq * sv)
    gain = float((w * w_hat).sum().item()) / den if (mmse_gauge and (den := float((w_hat * w_hat).sum().item())) > 1e-12) else 1.0
    return {"w_hat": w_hat * gain, "u_int": uq.to(torch.int8), "u_scale": su.squeeze(0), "v_int": vq.to(torch.int8), "v_scale": sv.squeeze(1), "mmse_gain": gain}

def _pack_nib4(codes: torch.Tensor, n: int, k_half: int) -> torch.Tensor:
    cp = codes.reshape(n, k_half, 2)
    return ((cp[..., 0] & 0xF) | ((cp[..., 1] & 0xF) << 4)).to(torch.uint8).contiguous()

def _unpack_nib4(w_data: torch.Tensor, n: int, *tail: int) -> torch.Tensor:
    b = w_data.reshape(n, -1).to(torch.int64)
    return torch.stack((b & 0xF, (b >> 4) & 0xF), dim=-1).reshape(n, *tail)

def _pack_int6_words(codes: torch.Tensor, n: int, nb: int) -> torch.Tensor:
    c = codes.clamp(0, 62).reshape(n, nb, 4, 8, 2).to(torch.int64)
    p = (c[..., 0] & 63) | ((c[..., 1] & 63) << 6)
    return torch.stack((p[..., 0] | (p[..., 1] << 12) | ((p[..., 2] & 0xFF) << 24), (p[..., 2] >> 8) | (p[..., 3] << 4) | (p[..., 4] << 16) | ((p[..., 5] & 0xF) << 28), (p[..., 5] >> 4) | (p[..., 6] << 8) | (p[..., 7] << 20)), dim=-1)

def _fp4_nibble(q_in: torch.Tensor) -> torch.Tensor:
    av = q_in.abs()
    return ((q_in < 0).to(torch.uint8) << 3) | ((av > 0.25).to(torch.uint8) + (av >= 0.75).to(torch.uint8) + (av > 1.25).to(torch.uint8) + (av >= 1.75).to(torch.uint8) + (av > 2.5).to(torch.uint8) + (av >= 3.5).to(torch.uint8) + (av > 5.0).to(torch.uint8))

def quantize_nvfp4_2d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wf = w.detach().float().contiguous()
    n, k = wf.shape
    if k % 16 != 0: raise ValueError(f"NVFP4 requires K % 16 == 0, got {k}")
    rsc = max(float(wf.abs().amax().item()) / (6.0 * 448.0), 1e-12)
    blks = wf.reshape(n, k // 16, 16)
    sf_e4 = (blks.abs().amax(dim=-1) / (6.0 * rsc)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sf_v = sf_e4.float() * rsc
    return _pack_nib4(_fp4_nibble(blks * torch.where(sf_v > 0.0, 1.0 / sf_v, torch.zeros_like(sf_v)).unsqueeze(-1)), n, k // 2), sf_e4.view(torch.uint8).contiguous(), torch.tensor([rsc], dtype=torch.float32, device=w.device)

def quantize_nvfp4_ldlq_2d(weight: torch.Tensor, hessian_64: torch.Tensor, *, damp_frac: float = 0.15) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wf = weight.detach().to(torch.float32).contiguous()
    n, k = int(wf.shape[0]), int(wf.shape[1])
    if (k % 64) != 0: return quantize_nvfp4_2d(wf.to(torch.bfloat16))
    nb, rsc = k // 64, max(float(wf.abs().amax().item()) / (6.0 * 448.0), 1e-12)
    sf_e4 = (wf.reshape(n, k // 16, 16).abs().amax(dim=-1) / (6.0 * rsc)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sf_v = (sf_e4.float() * rsc).reshape(n, nb, 4)
    inv_sf, fb, lut = torch.where(sf_v > 0.0, 1.0 / sf_v, torch.zeros_like(sf_v)), _ldlq_fb(hessian_64, nb, damp_frac, wf.device), torch.tensor(_FP4_LUT, dtype=torch.float32, device=wf.device)
    work, nibs = wf.reshape(n, nb, 64).clone(), torch.empty((n, nb, 64), dtype=torch.uint8, device=wf.device)
    for j in range(64):
        sub, col = j >> 4, work[:, :, j]
        nibs[:, :, j] = nib = _fp4_nibble(col * inv_sf[:, :, sub])
        if j + 1 < 64: work[:, :, j + 1 :] -= (col - lut[nib.to(torch.int64)] * sf_v[:, :, sub]).unsqueeze(-1) * fb[:, j, j + 1 :].unsqueeze(0)
    return _pack_nib4(nibs, n, k // 2), sf_e4.view(torch.uint8).contiguous(), torch.tensor([rsc], dtype=torch.float32, device=wf.device)

def _pack_sparse_blk64(wb: torch.Tensor, sk: int, sdt: SparseDtype, h_diag: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    n, nb, _ = wb.shape
    res = wb.clone()
    sc = res.abs() * h_diag.detach().to(dtype=torch.float32, device=wb.device).clamp_min(1e-8).sqrt().unsqueeze(0) if h_diag is not None else res.abs()
    idx = torch.topk(sc, k=sk, dim=-1, largest=True, sorted=True).indices
    val = torch.gather(res, dim=-1, index=idx)
    res.scatter_(dim=-1, index=idx, value=0.0)
    dt, sz = (torch.float32, 4) if sdt == SparseDtype.FP32 else ((torch.int8, 1) if sdt == SparseDtype.INT8 else ((torch.float16, 2) if sdt == SparseDtype.FP16 else (torch.bfloat16, 2)))
    val_q = torch.round(val).clamp(-127, 127).to(torch.int8) if sdt == SparseDtype.INT8 else val.to(dt)
    return res, torch.cat([idx.to(torch.uint8), val_q.contiguous().view(torch.uint8).reshape(n, nb, sk * sz)], dim=-1).contiguous()

def _unpack_sparse_blk64(wm: torch.Tensor, desc: CodecDescriptor, n: int, nb: int, dev: torch.device) -> torch.Tensor:
    out = torch.zeros((n, nb, 64), dtype=torch.float32, device=dev)
    if desc.sparse_k <= 0: return out
    k, hdr, rb = desc.sparse_k, desc.meta_header_bytes(), desc.block64_sparse_bytes()
    sp = wm.contiguous().view(torch.uint8).reshape(-1)[hdr : hdr + n * nb * rb].reshape(n, nb, rb)
    dt = torch.float32 if desc.sparse_dt == SparseDtype.FP32 else (torch.int8 if desc.sparse_dt == SparseDtype.INT8 else (torch.float16 if desc.sparse_dt == SparseDtype.FP16 else torch.bfloat16))
    return out.scatter_add_(dim=-1, index=sp[..., :k].to(torch.int64).clamp(0, 63), src=sp[..., k:].contiguous().view(dt).reshape(n, nb, k).to(torch.float32))

def pack_codec_descriptor(weight: torch.Tensor, desc: CodecDescriptor, *, hessian_64: torch.Tensor | None = None, use_ldlq: bool = True, codebook: Sequence[float] = LLOYD_MAX_G16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wf = weight.detach().to(torch.float32).contiguous()
    n, k = int(wf.shape[0]), int(wf.shape[1])
    if desc.atom in (AtomId.BF16, AtomId.FP16, AtomId.FP32) and desc.basis == BasisKind.IDENTITY and desc.sparse_k == 0:
        return (wf if desc.atom == AtomId.FP32 else wf.to(torch.bfloat16)).contiguous(), torch.ones((1,), dtype=torch.float16, device=wf.device), torch.zeros((64,), dtype=torch.uint8, device=wf.device)
    if (k % 64) != 0 and not (desc.basis == BasisKind.IDENTITY and desc.sparse_k == 0 and desc.atom in (AtomId.FP4_E2M1, AtomId.FP8_E4M3)):
        raise ValueError(f"{desc.label()} requires K % 64 == 0, got {k}")
    hr = hessian_64.to(device=wf.device, dtype=torch.float32) if (hessian_64 is not None and use_ldlq) else None
    ww, eh = (fwht64_antithetic_torch(wf, depth_idx=int(desc.walsh_row) & 63), rotate_hessian_64(hr, int(desc.walsh_row) & 63) if hr is not None else None) if desc.basis in (BasisKind.FWHT64, BasisKind.RHT64) else (wf, hr)
    nb = k // 64
    h_diag = (eh.diagonal(dim1=-2, dim2=-1).unsqueeze(0).expand(nb, 64) if eh.ndim == 2 else eh.diagonal(dim1=-2, dim2=-1)) if (eh is not None and nb > 0) else None
    sp_u8, hdr_u8, is_row = None, None, desc.scale_fmt == ScaleFmt.PER_ROW_FP32
    if desc.sparse_k > 0:
        wr_b, sp = _pack_sparse_blk64(ww.reshape(n, nb, 64), desc.sparse_k, desc.sparse_dt, h_diag)
        ww, sp_u8 = wr_b.reshape(n, k), sp.reshape(-1)
    if desc.atom == AtomId.FP4_E2M1:
        wd, wsc, wg = quantize_nvfp4_ldlq_2d(ww, eh) if (eh is not None and (k % 64) == 0) else quantize_nvfp4_2d(ww.to(torch.bfloat16))
        if desc.lut_kind == LutKind.NVFP4_GSCALE:
            hdr_u8 = torch.zeros((16,), dtype=torch.uint8, device=wf.device); hdr_u8[:4].copy_(wg.to(torch.float32).reshape(1).view(torch.uint8))
        if sp_u8 is None: return wd, wsc, wg
    elif desc.atom == AtomId.FP8_E4M3:
        blks = ww.reshape(n, k // 32, 32)
        exp_i = torch.ceil(torch.log2(blks.abs().amax(dim=-1).clamp_min(1e-12) / 448.0)).to(torch.int32).clamp(-126, 127)
        wd, wsc = (blks / torch.pow(2.0, exp_i.float()).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).reshape(n, k).contiguous(), (exp_i + 127).to(torch.uint8).contiguous()
    elif desc.atom == AtomId.LUT4_16:
        cb = fit_weighted_lloyd_max_16(ww, h_diag=h_diag, init_codebook=codebook) if (use_ldlq and (eh is not None or desc.sparse_k > 0)) else tuple(codebook)[:16]
        _, codes, sc = quantize_block64_ldlq(ww, eh, bits=4, codebook=cb)
        wd, wsc, hdr_u8 = _pack_nib4(codes, n, nb * 32), sc.to(torch.float16).contiguous(), torch.tensor(list(cb)[:16], dtype=torch.float32, device=wf.device).view(torch.uint8).contiguous()
    elif desc.atom == AtomId.INT4_SYM:
        _, codes, sc = quantize_block64_ldlq(ww, eh, bits=4, per_row_scale=is_row)
        wd, wsc = _pack_nib4((codes + 1).clamp(0, 15), n, nb * 32), (sc[:, 0].to(torch.float32) if is_row else sc.to(torch.float16)).contiguous()
    elif desc.atom == AtomId.INT4_ASYM_ZP:
        wb = ww.reshape(n, nb, 64); mn, mx = wb.amin(dim=-1), wb.amax(dim=-1); sc = ((mx - mn) / 15.0).clamp_min(1e-7)
        wd, wsc = _pack_nib4(torch.round((wb - mn.unsqueeze(-1)) / sc.unsqueeze(-1)).clamp(0, 15).to(torch.int64), n, nb * 32), torch.stack((sc.to(torch.float16), mn.to(torch.float16)), dim=-1).contiguous()
    elif desc.atom == AtomId.INT6_SYM:
        _, codes, sc = quantize_block64_ldlq(ww, eh, bits=6, per_row_scale=is_row)
        words = _pack_int6_words(codes, n, nb)
        wd, wsc = torch.stack((words & 0xFF, (words >> 8) & 0xFF, (words >> 16) & 0xFF, (words >> 24) & 0xFF), dim=-1).to(torch.uint8).reshape(n, nb * 48).contiguous(), (sc[:, 0].to(torch.float32) if is_row else sc.to(torch.float16)).contiguous()
    elif desc.atom == AtomId.INT8_SYM:
        _, codes, sc = quantize_block64_ldlq(ww, eh, bits=8, per_row_scale=is_row)
        wd, wsc = (codes - 127).clamp(-127, 127).to(torch.int8).view(torch.uint8).reshape(n, k).contiguous(), (sc[:, 0].to(torch.float32) if is_row else sc.to(torch.float16)).contiguous()
    elif desc.atom == AtomId.STREAM_LUT_I8:
        lut = torch.tensor([-127, -38, 38, 127], dtype=torch.int8, device=wf.device)
        rsc = (ww.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * (1.5104 / 127.0)).clamp_min(1e-8).to(torch.float32)
        i4 = (ww / rsc.unsqueeze(-1)).unsqueeze(-1).sub(lut.float()).abs().argmin(dim=-1).to(torch.uint8).reshape(n, nb, 16, 4)
        wd, wsc, hdr_u8 = ((i4[..., 0] & 3) | ((i4[..., 1] & 3) << 2) | ((i4[..., 2] & 3) << 4) | ((i4[..., 3] & 3) << 6)).reshape(n, nb * 16).contiguous(), rsc.contiguous(), torch.zeros((64,), dtype=torch.uint8, device=wf.device)
        hdr_u8[:4].copy_(lut.view(torch.uint8))
    elif desc.atom == AtomId.BF16:
        wd, wsc = ww.to(torch.bfloat16).contiguous(), torch.ones((n, max(1, nb)), dtype=torch.float16, device=wf.device)
    else: raise ValueError(f"Unsupported atom: {desc.atom.name}")
    parts = [p.reshape(-1) for p in (hdr_u8, sp_u8) if p is not None]
    wm = torch.ones((16,), dtype=torch.float32, device=wf.device) if not parts else (hdr_u8.view(torch.float32).contiguous() if (hdr_u8 is not None and sp_u8 is None and desc.lut_kind == LutKind.LUT16_F32) else torch.cat(parts, dim=0).contiguous())
    return wd, wsc, wm

def dequant_codec_descriptor(w_data: torch.Tensor, w_scale: torch.Tensor, w_meta: torch.Tensor, desc: CodecDescriptor, n_out: int, k_in: int) -> torch.Tensor:
    dev, nb, sc_sh = w_data.device, k_in // 64, (n_out, 1, 1) if desc.scale_fmt == ScaleFmt.PER_ROW_FP32 else (n_out, k_in // 64, 1)
    if desc.atom in (AtomId.BF16, AtomId.FP16, AtomId.FP32): wb = w_data.view(torch.float32 if desc.atom == AtomId.FP32 else torch.bfloat16).to(torch.float32).reshape(n_out, k_in)
    elif desc.atom == AtomId.FP4_E2M1:
        gs = float(w_meta.contiguous().view(torch.uint8).reshape(-1)[:4].view(torch.float32).item()) if desc.lut_kind == LutKind.NVFP4_GSCALE else 1.0
        wb = (torch.tensor(_FP4_LUT, dtype=torch.float32, device=dev)[_unpack_nib4(w_data, n_out, k_in // 16, 16)] * w_scale.contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(n_out, k_in // 16, 1) * gs).reshape(n_out, k_in)
    elif desc.atom == AtomId.FP8_E4M3: wb = (w_data.contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(n_out, k_in // 32, 32) * torch.pow(2.0, (w_scale.to(torch.int32) - 127).float()).unsqueeze(-1)).reshape(n_out, k_in)
    elif desc.atom == AtomId.LUT4_16: wb = (w_meta.contiguous().view(torch.uint8).reshape(-1)[:64].view(torch.float32)[_unpack_nib4(w_data, n_out, nb, 64)] * w_scale.to(torch.float32).reshape(n_out, nb, 1)).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT4_SYM: wb = ((_unpack_nib4(w_data, n_out, nb, 64) - 8).float() * w_scale.to(torch.float32).reshape(sc_sh)).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT4_ASYM_ZP: s2 = w_scale.to(torch.float32).reshape(n_out, nb, 2); wb = (_unpack_nib4(w_data, n_out, nb, 64).float() * s2[..., 0:1] + s2[..., 1:2]).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT6_SYM:
        r = w_data.reshape(n_out, nb, 4, 3, 4).to(torch.int64); w = r[..., 0] | (r[..., 1] << 8) | (r[..., 2] << 16) | (r[..., 3] << 24); w0, w1, w2 = w[..., 0], w[..., 1], w[..., 2]
        vs = (w0 & 63, (w0 >> 6) & 63, (w0 >> 12) & 63, (w0 >> 18) & 63, (w0 >> 24) & 63, ((w0 >> 30) & 3) | ((w1 & 15) << 2), (w1 >> 4) & 63, (w1 >> 10) & 63, (w1 >> 16) & 63, (w1 >> 22) & 63, ((w1 >> 28) & 15) | ((w2 & 3) << 4), (w2 >> 2) & 63, (w2 >> 8) & 63, (w2 >> 14) & 63, (w2 >> 20) & 63, (w2 >> 26) & 63)
        wb = ((torch.stack(vs, dim=-1).reshape(n_out, nb, 64) - 31).float() * w_scale.to(torch.float32).reshape(sc_sh)).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT8_SYM: wb = (w_data.contiguous().view(torch.int8).float().reshape(n_out, nb, 64) * w_scale.to(torch.float32).reshape(sc_sh)).reshape(n_out, k_in)
    elif desc.atom == AtomId.STREAM_LUT_I8:
        lut, b = w_meta.contiguous().view(torch.uint8).reshape(-1)[:4].view(torch.int8).float(), w_data.reshape(n_out, nb, 16).to(torch.int64)
        wb = (lut[torch.stack((b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3), dim=-1).reshape(n_out, nb, 64)] * w_scale.to(torch.float32).reshape(n_out, 1, 1)).reshape(n_out, k_in)
    else: raise ValueError(f"Unsupported atom: {desc.atom.name}")
    if desc.sparse_k > 0: wb = (wb.reshape(n_out, nb, 64) + _unpack_sparse_blk64(w_meta, desc, n_out, nb, dev)).reshape(n_out, k_in)
    return fwht64_antithetic_torch(wb, depth_idx=int(desc.walsh_row) & 63, inverse=True) if desc.basis in (BasisKind.FWHT64, BasisKind.RHT64) else wb

def pack_wcodec_2d(weight: torch.Tensor, codec: CodecExpr | CodecDescriptor | int, *, depth_idx: int = 0, hessian_64: torch.Tensor | None = None, use_ldlq: bool = True, codebook: Sequence[float] = LLOYD_MAX_G16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(codec, CodecDescriptor): desc = codec
    elif isinstance(codec, int):
        if codec & ca.CODEC_DESC_MAGIC: desc = CodecDescriptor.unpack_u32(codec)
        else: raise ValueError(f"pack_wcodec_2d requires a CodecExpr or packed CodecDescriptor, got raw int {codec}")
    else:
        if (desc_opt := ca.lower_expr_to_descriptor(codec)) is None: raise ValueError(f"CodecExpr {codec.label()!r} is composite; use pack_codec_streams_for_micro_ir()")
        desc = replace(desc_opt, walsh_row=int(depth_idx) & 0x3F) if (depth_idx and desc_opt.basis == BasisKind.FWHT64) else desc_opt
    return pack_codec_descriptor(weight, desc, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)

def extract_codec_pack_spec(expr: CodecExpr, *, has_hessian: bool | None = None) -> dict[str, Any]:
    use_diag, alpha, depth_idx, use_ldlq = False, 0.5, 0, False
    def _scan(nd: Any) -> None:
        nonlocal use_diag, alpha, depth_idx, use_ldlq
        if isinstance(nd, DiagonalGauge): use_diag, alpha = True, float(nd.alpha); _scan(nd.inner)
        elif isinstance(nd, OrthoWrap):
            if (dr := ca.recover_walsh_row64(int(nd.basis.rad_sign_mask) ^ int(RAD_FWHT64_BASIS.rad_sign_mask))) is not None: depth_idx = dr
            _scan(nd.inner)
        elif isinstance(nd, CodecAtom) and nd.rounding == RoundingMode.LDLQ_HESSIAN: use_ldlq = True
        elif isinstance(nd, BlockSplitSum):
            for st in nd.strata: _scan(st.codec)
        else:
            for cls, fa, fb in ((SparseOutlierSplit, "bulk", "outlier"), (ResidualCode, "base", "residual"), (RecurrentCarryCodec, "base", "carry"), (SubspaceSplitSum, "subspace", "complement")):
                if isinstance(nd, cls): _scan(getattr(nd, fa)); _scan(getattr(nd, fb)); break
    _scan(expr)
    eff_l = use_ldlq if has_hessian is None else (use_ldlq and bool(has_hessian))
    base_kw = {"use_ldlq": eff_l, "realized_rounding": "ldlq" if eff_l else "rtn", "use_diagonal_gauge": use_diag, "gauge_alpha": alpha, "rank_r": 0, "mmse_gauge": False}
    if (d := ca.lower_expr_to_descriptor(expr)) is not None:
        return {"kind": "wcodec", "expr": expr, "codec_desc": d, "base_expr": expr, "codec_label": expr.label(), "depth_idx": d.walsh_row, **base_kw}
    cur = expr.unwrap_transforms().core
    if isinstance(cur, BlockSplitSum):
        strata_descs = tuple((s.name, int(s.width), ca.lower_expr_to_descriptor(s.codec), s.codec) for s in cur.strata if int(s.width) > 0)
        return {"kind": "block_split", "expr": cur, "codec_desc": strata_descs[0][2] if strata_descs else None, "base_expr": strata_descs[0][3] if strata_descs else cur, "strata_specs": strata_descs, "codec_label": cur.label(), "depth_idx": depth_idx, **base_kw}
    if isinstance(cur, RecurrentCarryCodec):
        bd, cd = ca.lower_expr_to_descriptor(cur.base), ca.lower_expr_to_descriptor(cur.carry)
        return {"kind": "recurrent_carry", "expr": cur, "codec_desc": bd, "carry_desc": cd, "base_expr": cur.base, "carry_expr": cur.carry, "codec_label": cur.label(), "depth_idx": bd.walsh_row if bd else depth_idx, **base_kw}
    if isinstance(cur, (ResidualCode, SubspaceSplitSum)):
        base_sub, res_sub = (cur.base, cur.residual) if isinstance(cur, ResidualCode) else (cur.complement, cur.subspace)
        bd, rd = ca.lower_expr_to_descriptor(base_sub), ca.lower_expr_to_descriptor(res_sub)
        return {"kind": "residual", "expr": cur, "codec_desc": bd, "residual_desc": rd, "base_expr": base_sub, "residual_expr": res_sub, "codec_label": cur.label(), "depth_idx": bd.walsh_row if bd else depth_idx, **{**base_kw, "rank_r": int(cur.rank_r) or 16, "mmse_gauge": bool(getattr(cur, "mmse_gauge", True))}}
    return {"kind": "wcodec", "expr": cur, "codec_desc": ca.lower_expr_to_descriptor(cur), "base_expr": cur, "codec_label": cur.label(), "depth_idx": depth_idx, **base_kw}


# 3. Factored Offline Weight Packer for SolvedTileGraph
@dataclass(frozen=True)
class PackedWeightEntry:
    edge_name: str; state_dict_key: str; shape: tuple[int, ...]; num_elems: int; codec_label: str; exec_codomain: str
    basis: str; fwht64_absorbed: bool; raw_bytes: int; packed_bytes: int; aligned_bytes: int; byte_offset: int
    tail_scale_offset_bytes: int | None; align_bytes: int = EDGE_BUFFER_ALIGN_BYTES; storage_dtype: str = "bf16"
    scale_count: int = 0; stream_offsets: tuple[tuple[str, int, int], ...] = (); codec_expr: CodecExpr | None = None

@dataclass(frozen=True)
class PackedWeightBundle:
    node_sku: str; packed_tensors: dict[str, Any]; entries: dict[str, PackedWeightEntry]; packed_bytes: int; raw_bytes: int
    aligned_packed_bytes: int = 0; fwht64_absorbed_edges: tuple[str, ...] = (); align_bytes: int = EDGE_BUFFER_ALIGN_BYTES
    @property
    def compression_ratio(self) -> float: return 1.0 if self.packed_bytes <= 0 else float(self.raw_bytes) / float(self.packed_bytes)
    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "node_sku": self.node_sku, "num_weights": len(self.entries), "raw_bytes": int(self.raw_bytes),
            "packed_bytes": int(self.packed_bytes), "aligned_packed_bytes": int(self.aligned_packed_bytes),
            "compression_ratio": round(self.compression_ratio, 4), "align_bytes": int(self.align_bytes),
            "fwht64_absorbed_edges": list(self.fwht64_absorbed_edges),
            "entries": {k: {f: list(e.shape) if f == "shape" else getattr(e, f) for f in ("state_dict_key", "shape", "num_elems", "codec_label", "exec_codomain", "basis", "fwht64_absorbed", "raw_bytes", "packed_bytes", "aligned_bytes", "byte_offset", "tail_scale_offset_bytes", "align_bytes", "storage_dtype", "scale_count")} for k, e in self.entries.items()},
        }

def _resolve_sd_key(edge_name: str, state_dict: Mapping[str, Any], key_map: Mapping[str, str] | None) -> str:
    if edge_name in state_dict: return edge_name
    if key_map and (m := key_map.get(edge_name)) in state_dict: return str(m)
    norm: dict[str, list[str]] = {}
    for k in state_dict: norm.setdefault(str(k).replace(".", "_"), []).append(str(k))
    for c in [edge_name, edge_name.replace(".", "_")] + [s for p in ("p_", "b_", "c_", "l__self___") if edge_name.startswith(p) for s in (edge_name[len(p):], edge_name[len(p):].replace(".", "_"))]:
        if (ms := norm.get(c)) and len(ms) == 1: return ms[0]
    raise KeyError(f"Weight edge {edge_name!r} not found in state_dict")

def _pack_tail_scaled(w: torch.Tensor, shape: tuple[int, ...], num_elems: int, *, fp8: bool) -> tuple[torch.Tensor, int, int, int, str]:
    rows, cols = (int(math.prod(shape[:-1])) if len(shape) >= 2 else (1 if num_elems > 0 else 0)), (int(shape[-1]) if shape else num_elems)
    qmax, floor, qdt, tag = (448.0, 1e-12, torch.float8_e4m3fn, "fp8_e4m3_tail_f32") if fp8 else (127.0, 1e-8, torch.int8, "int8_tail_f32")
    wf = w.to(torch.float32).reshape(rows, cols) if num_elems > 0 else torch.empty((0, 0), dtype=torch.float32, device=w.device)
    sc = (wf.abs().amax(dim=-1).clamp_min(floor) / qmax).to(torch.float32).contiguous() if rows > 0 else torch.empty((0,), dtype=torch.float32, device=w.device)
    q = ((wf / sc.unsqueeze(-1)).clamp(-qmax, qmax) if fp8 else torch.round(wf / sc.unsqueeze(-1)).clamp(-qmax, qmax)).to(qdt).contiguous() if num_elems > 0 else torch.empty((0,), dtype=qdt, device=w.device)
    soff = tail_scale_offset_bytes(num_elems, elem_bytes=1)
    buf = torch.zeros((soff + rows * 4,), dtype=torch.uint8, device=w.device)
    if num_elems > 0: buf[:num_elems].copy_(q.reshape(-1).view(torch.uint8))
    if rows > 0: buf[soff : soff + rows * 4].copy_(sc.view(torch.uint8))
    return buf, soff + rows * 4, soff, rows, tag

def _apply_ortho_torch(wf: torch.Tensor, basis: Any, *, inverse: bool = False) -> torch.Tensor:
    if basis.kind == OrthoKind.PLAIN_FWHT: return _fwht64_core(wf)
    if basis.kind == OrthoKind.RADEMACHER_FWHT: return _fwht64_core(wf, mask=int(basis.rad_sign_mask) & _MASK64, inverse=inverse)
    return wf

def _pack_streams_recursive(wf: torch.Tensor, expr: CodecExpr, pfx: str, out: dict[str, torch.Tensor], *, fixed_rscale: torch.Tensor | None = None, absorb_fwht64: bool = True, per_row_i8: bool = False) -> torch.Tensor:
    n, k = int(wf.shape[0]), int(wf.shape[1]); nb = k // 64
    if isinstance(expr, ca.WireCodecExpr): return _pack_streams_recursive(wf, expr.payload, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
    if isinstance(expr, ca.DiagonalGauge):
        if not expr.folded_into_norm: out[f"{pfx}diag"] = torch.ones((64,), dtype=torch.float32, device=wf.device)
        return _pack_streams_recursive(wf, expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
    if isinstance(expr, ca.OrthoWrap):
        if not absorb_fwht64: return _pack_streams_recursive(wf, expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=False, per_row_i8=per_row_i8)
        wt_hat = _pack_streams_recursive(_apply_ortho_torch(wf, expr.basis), expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=True, per_row_i8=per_row_i8)
        return _apply_ortho_torch(wt_hat, expr.basis, inverse=True)
    if isinstance(expr, ca.StreamLutCode):
        b, is_i8, lut_max = int(expr.bits_per_index), expr.codebook_codomain == "int8", 1.5104
        if b == 4 and is_i8:
            lut_max = float(max(abs(v) for v in LLOYD_MAX_G16))
            lut = torch.round(torch.tensor(list(LLOYD_MAX_G16)[:16], dtype=torch.float32, device=wf.device) / lut_max * 127.0).clamp(-127, 127).to(torch.int8)
        elif b in (1, 2) and is_i8: lut = torch.tensor([-127, 127] if b == 1 else [-127, -38, 38, 127], dtype=torch.int8, device=wf.device)
        else: lut, is_i8 = torch.tensor(list(LLOYD_MAX_G16)[: max(2, min(16, 1 << b))], dtype=torch.float32, device=wf.device), False
        mult = lut_max / 127.0 if is_i8 else 1.0
        if expr.scale_fmt == ScaleFmt.PER_ROW_FP32:
            rsc = fixed_rscale if fixed_rscale is not None else (wf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * mult).clamp_min(1e-8).to(torch.float32)
            out[f"{pfx}rscale"], sc_exp = rsc.contiguous(), rsc.reshape(n, 1, 1)
        elif expr.scale_fmt == ScaleFmt.BLK64_FP16:
            bsc = (wf.reshape(n, nb, 64).pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * mult).clamp_min(1e-8).to(torch.float16)
            out[f"{pfx}scale"], sc_exp = bsc.contiguous(), bsc.to(torch.float32).reshape(n, nb, 1)
        else: sc_exp = torch.ones((n, 1, 1), dtype=torch.float32, device=wf.device)
        rem, acc = wf.reshape(n, nb, 64) / sc_exp, torch.zeros((n, nb, 64), dtype=torch.float32, device=wf.device)
        for st in range(expr.stages):
            spfx = f"{pfx}s{st}_" if expr.stages > 1 else pfx
            idxs = (rem.unsqueeze(-1) - lut.float()).abs().argmin(dim=-1)
            q_val = lut.float()[idxs]; acc = acc + q_val; rem = rem - q_val
            if b == 2:
                i4 = idxs.to(torch.uint8).reshape(n, nb, 16, 4)
                pk = (i4[..., 0] & 3) | ((i4[..., 1] & 3) << 2) | ((i4[..., 2] & 3) << 4) | ((i4[..., 3] & 3) << 6)
            elif b == 1:
                i8 = idxs.to(torch.uint8).reshape(n, nb, 8, 8)
                pk = sum(((i8[..., bi] & 1) << bi) for bi in range(8))  # type: ignore[assignment]
            else: pk = _pack_nib4(idxs, n, nb * 32)
            out[f"{spfx}data"], out[f"{spfx}lut"] = pk.reshape(n, nb, -1).contiguous(), lut.contiguous()
        return (acc * sc_exp).reshape(n, k)
    if isinstance(expr, ca.SparseOutlierSplit):
        if (k_out := int(expr.k_outliers)) > 0:
            wb = wf.reshape(n, nb, 64)
            idx = torch.topk(wb.abs(), k=k_out, dim=-1, largest=True, sorted=True).indices
            val = torch.gather(wb, dim=-1, index=idx)
            out_atom = expr.outlier.kind if isinstance(expr.outlier, ca.CodecAtom) else AtomKind.BF16
            rsc_fix: torch.Tensor | None = None
            if out_atom == AtomKind.INT8 and isinstance(expr.bulk, ca.StreamLutCode):
                rsc_fix = (wf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * (1.5104 / 127.0)).clamp_min(1e-8).to(torch.float32)
                vq = torch.round(val / rsc_fix.reshape(n, 1, 1)).clamp(-127, 127).to(torch.int8).contiguous()
                sp_hat = vq.float() * rsc_fix.reshape(n, 1, 1)
            elif out_atom == AtomKind.FP32: vq = sp_hat = val.to(torch.float32).contiguous()
            elif out_atom == AtomKind.FP8_E4M3: vq_f8 = val.clamp(-448.0, 448.0).to(torch.float8_e4m3fn); vq, sp_hat = vq_f8.view(torch.uint8).contiguous(), vq_f8.to(torch.float32)
            elif out_atom == AtomKind.INT8: vq = torch.round(val).clamp(-127, 127).to(torch.int8).contiguous(); sp_hat = vq.to(torch.float32)
            else: vq_bf = val.to(torch.bfloat16); vq, sp_hat = vq_bf.view(torch.uint16).contiguous(), vq_bf.to(torch.float32)
            bulk_hat = _pack_streams_recursive(wb.clone().scatter_add_(dim=-1, index=idx, src=-sp_hat).reshape(n, k), expr.bulk, f"{pfx}bulk_", out, fixed_rscale=rsc_fix, absorb_fwht64=absorb_fwht64)
            out[f"{pfx}sp_idx"], out[f"{pfx}sp_val"] = idx.to(torch.uint8).contiguous(), vq
            return bulk_hat.reshape(n, nb, 64).scatter_add_(dim=-1, index=idx, src=sp_hat).reshape(n, k)
        b_hat = _pack_streams_recursive(wf, expr.bulk, f"{pfx}bulk_", out, absorb_fwht64=absorb_fwht64)
        return b_hat + _pack_streams_recursive(wf - b_hat, expr.outlier, f"{pfx}out_", out, absorb_fwht64=absorb_fwht64)
    if isinstance(expr, ca.ResidualCode):
        b_hat = _pack_streams_recursive(wf, expr.base, f"{pfx}base_", out, absorb_fwht64=absorb_fwht64)
        tot = b_hat + _pack_streams_recursive(wf - b_hat, expr.residual, f"{pfx}res_", out, absorb_fwht64=absorb_fwht64)
        if expr.rank_r > 0: out[f"{pfx}res_scale"] = torch.ones((1,), dtype=torch.float32, device=wf.device)
        if expr.mmse_gauge:
            g = ((wf * tot).sum() / tot.pow(2).sum().clamp_min(1e-12)).clamp(0.5, 2.0).to(torch.float32).reshape(1)
            out[f"{pfx}mmse_gain"], tot = g.contiguous(), tot * g
        return tot
    if (k_strata := ca.resolve_k_axis_block_split_strata(expr, k)) is not None:
        hat = torch.zeros_like(wf)
        for i, (k0, kl, s_codec) in enumerate(k_strata):
            hat[:, k0 : k0 + kl] = _pack_streams_recursive(wf[:, k0 : k0 + kl].contiguous(), s_codec, f"{pfx}s{i}_", out, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
        return hat
    if isinstance(expr, ca.BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if len(active) == 1: return _pack_streams_recursive(wf, active[0].codec, pfx, out, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
        wb, hat, pos = wf.reshape(n, nb, 64), torch.zeros((n, nb, 64), dtype=wf.dtype, device=wf.device), 0
        for i, bstr in enumerate(active):
            w_s = int(bstr.width); sub = torch.zeros_like(wb); sub[..., pos : pos + w_s] = wb[..., pos : pos + w_s]
            hat[..., pos : pos + w_s] = _pack_streams_recursive(sub.reshape(n, k), bstr.codec, f"{pfx}s{i}_", out, absorb_fwht64=absorb_fwht64).reshape(n, nb, 64)[..., pos : pos + w_s]; pos += w_s
        return hat.reshape(n, k)
    if isinstance(expr, ca.SubspaceSplitSum):
        r = max(1, min(int(expr.rank_r), n, k)); us, ss, vhs = torch.linalg.svd(wf, full_matrices=False)
        s_hat = _pack_streams_recursive((us[:, :r] * ss[:r].unsqueeze(0)) @ vhs[:r, :], expr.subspace, f"{pfx}sub_", out, absorb_fwht64=absorb_fwht64)
        return s_hat + _pack_streams_recursive(wf - s_hat, expr.complement, f"{pfx}comp_", out, absorb_fwht64=absorb_fwht64)
    if isinstance(expr, ca.RecurrentCarryCodec):
        b_hat = _pack_streams_recursive(wf, expr.base, f"{pfx}base_", out, absorb_fwht64=absorb_fwht64)
        return b_hat + _pack_streams_recursive(wf - b_hat, expr.carry, f"{pfx}carry_", out, absorb_fwht64=absorb_fwht64)
    if isinstance(expr, ca.MixedRadixPack):
        cp, bw, qmax = max(1, int(expr.col_pack)), int(expr.base_w), max(1, int(expr.q_w_max))
        if (n % cp) != 0:
            raise ValueError(f"MixedRadixPack col_pack={cp} must divide N={n}")
        if qmax == 1:
            thr = wf.abs().mean(dim=-1).clamp_min(1e-7)
            q = torch.round(wf / thr.unsqueeze(-1)).clamp(-1, 1).to(torch.int32)
            qf = q.float()
            sc = ((wf * qf).sum(dim=-1) / qf.abs().sum(dim=-1).clamp_min(1.0)).clamp_min(1e-7)
        else:
            sc = (wf.abs().amax(dim=-1) / float(qmax)).clamp_min(1e-7)
            q = torch.round(wf / sc.unsqueeze(-1)).clamp(-qmax, qmax).to(torch.int32)
        pk = torch.zeros((n // cp, k), dtype=torch.int32, device=wf.device)
        for v in range(cp):
            pk = pk + q[v::cp, :] * (bw ** v)
        out[f"{pfx}data"], out[f"{pfx}rscale"] = pk.clamp(-128, 127).to(torch.int8).contiguous(), sc.to(torch.float32).contiguous()
        return q.float() * sc.unsqueeze(-1)
    if isinstance(expr, ca.CodecAtom):
        ak = expr.kind
        if ak == AtomKind.ZERO: return torch.zeros_like(wf)
        if ak == AtomKind.BF16: bf = wf.to(torch.bfloat16); out[f"{pfx}data"] = bf.view(torch.uint16).contiguous(); return bf.to(torch.float32)
        if ak == AtomKind.FP32: out[f"{pfx}data"] = wf.contiguous(); return wf
        if ak == AtomKind.FP4_E2M1:
            wd, wsc, wg = quantize_nvfp4_2d(wf.to(torch.bfloat16))
            out[f"{pfx}data"], out[f"{pfx}scale"], out[f"{pfx}gscale"] = wd.contiguous(), wsc.contiguous(), wg.to(torch.float32).reshape(1).contiguous()
            deq = (torch.tensor(_FP4_LUT, dtype=torch.float32, device=wf.device)[_unpack_nib4(wd, n, k // 16, 16)] * wsc.view(torch.float8_e4m3fn).to(torch.float32).reshape(n, k // 16, 1) * float(wg.item())).reshape(n, k)
            out[f"{pfx}rscale"] = (deq.abs().amax(dim=-1) / 126.0).clamp_min(1e-7).to(torch.float32).contiguous()
            return deq
        if ak == AtomKind.FP8_E4M3:
            blks = wf.reshape(n, k // 32, 32)
            exp_i = torch.ceil(torch.log2(blks.abs().amax(dim=-1).clamp_min(1e-12) / 448.0)).to(torch.int32).clamp(-126, 127)
            sc_f = torch.pow(2.0, exp_i.float()); q8 = (blks / sc_f.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            out[f"{pfx}data"], out[f"{pfx}scale"] = q8.view(torch.uint8).reshape(n, k).contiguous(), (exp_i + 127).to(torch.uint8).contiguous()
            return (q8.to(torch.float32) * sc_f.unsqueeze(-1)).reshape(n, k)
        if ak == AtomKind.LUT4_16:
            cb = tuple(LLOYD_MAX_G16)[:16]
            if per_row_i8:
                lut_max = float(max(abs(v) for v in cb))
                lut_i8 = torch.round(torch.tensor(list(cb), dtype=torch.float32, device=wf.device) / lut_max * 127.0).clamp(-127, 127).to(torch.int8)
                rsc = (wf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * (lut_max / 127.0)).clamp_min(1e-8).to(torch.float32)
                idxs = ((wf / rsc.unsqueeze(-1)).unsqueeze(-1) - lut_i8.float()).abs().argmin(dim=-1)
                out[f"{pfx}data"], out[f"{pfx}lut"], out[f"{pfx}rscale"] = _pack_nib4(idxs, n, nb * 32), lut_i8.contiguous(), rsc.contiguous()
                return (lut_i8.float()[idxs] * rsc.unsqueeze(-1)).reshape(n, k)
            _, codes, sc = quantize_block64_ldlq(wf, None, bits=4, codebook=cb); lut_t, sc16 = torch.tensor(list(cb), dtype=torch.float32, device=wf.device), sc.to(torch.float16)
            out[f"{pfx}data"], out[f"{pfx}lut"], out[f"{pfx}scale"] = _pack_nib4(codes, n, nb * 32), lut_t.contiguous(), sc16.contiguous()
            return (lut_t[codes.reshape(n, nb, 64)] * sc16.to(torch.float32).unsqueeze(-1)).reshape(n, k)
        if ak in (AtomKind.INT4, AtomKind.INT6, AtomKind.INT8):
            qmax = 7 if ak == AtomKind.INT4 else (31 if ak == AtomKind.INT6 else 127)
            src_t = wf if per_row_i8 else wf.reshape(n, nb, 64)
            sc_raw = (src_t.abs().amax(dim=-1) / float(qmax)).clamp_min(1e-7)
            sc_out = sc_raw.to(torch.float32) if per_row_i8 else sc_raw.to(torch.float16)
            scf = sc_out.to(torch.float32)
            q = torch.round(src_t / scf.unsqueeze(-1)).clamp(-qmax, qmax)
            out[f"{pfx}{'rscale' if per_row_i8 else 'scale'}"] = sc_out.contiguous()
            if ak == AtomKind.INT4: out[f"{pfx}data"] = _pack_nib4((q.to(torch.int32) & 0xF).to(torch.int64), n, nb * 32)
            elif ak == AtomKind.INT6: out[f"{pfx}data"] = _pack_int6_words(q.to(torch.int64) + 31, n, nb).to(torch.int32).reshape(n, nb, 12).contiguous()
            else: out[f"{pfx}data"] = q.to(torch.int8).reshape(n, k).contiguous()
            return (q.float() * scf.unsqueeze(-1)).reshape(n, k)
    raise ValueError(f"pack_codec_streams_for_micro_ir: unsupported CodecExpr {expr!r}")

def pack_codec_streams_for_micro_ir(weight: torch.Tensor, expr: CodecExpr, *, align_bytes: int = EDGE_BUFFER_ALIGN_BYTES, absorb_fwht64: bool = True, per_row_i8: bool = False) -> tuple[torch.Tensor, tuple[tuple[str, int, int], ...]]:
    wf = weight.detach().to(torch.float32).contiguous()
    streams: dict[str, torch.Tensor] = {}
    _pack_streams_recursive(wf, expr, "", streams, absorb_fwht64=absorb_fwht64, per_row_i8=per_row_i8)
    if (k_strata := ca.resolve_k_axis_block_split_strata(expr, int(wf.shape[-1]))) is not None:
        ordered = [f"s{i}_{sp.name}" for i, (_k0, _kl, sc) in enumerate(k_strata) for sp in lower_codec_expr(sc, direction="decode", skip_fwht=False).inputs if not sp.is_scalar and f"s{i}_{sp.name}" in streams]
    else:
        ordered = [sp.name for sp in lower_codec_expr(expr, direction="decode", skip_fwht=False).inputs if not sp.is_scalar and sp.name in streams]
    ordered.extend(k_nm for k_nm in streams if k_nm not in ordered)
    cursor, offsets, chunks = 0, [], []
    for nm in ordered:
        raw_u8 = streams[nm].contiguous().view(torch.uint8).reshape(-1)
        off, sz = align_up_bytes(cursor, align_bytes), int(raw_u8.numel())
        offsets.append((nm, off, sz)); chunks.append((off, raw_u8)); cursor = off + max(align_bytes, align_up_bytes(sz, align_bytes))
    buf = torch.zeros((max(align_bytes, cursor),), dtype=torch.uint8, device=wf.device)
    for off, raw_u8 in chunks:
        if raw_u8.numel() > 0: buf[off : off + int(raw_u8.numel())].copy_(raw_u8)
    return buf, tuple(offsets)

def _needs_micro_ir_stream_pack(cexpr: CodecExpr) -> bool:
    unw = (cexpr.payload if isinstance(cexpr, ca.WireCodecExpr) else cexpr).unwrap_transforms()
    if any(not g.folded_into_norm for g in unw.gauges) or isinstance(unw.core, (ca.BlockSplitSum, ca.SparseOutlierSplit, ca.StreamLutCode, ca.ResidualCode, ca.SubspaceSplitSum, ca.RecurrentCarryCodec, ca.MixedRadixPack)):
        return True
    if isinstance(unw.core, ca.CodecAtom) and unw.core.kind in (AtomKind.ZERO, AtomKind.INT8): return unw.core.kind == AtomKind.INT8
    return ca.effective_bpe(cexpr) < 8.0

def fwht64_blocks(x: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
    from .eager_guard import allow_compiler_frontend
    if x.ndim == 0: raise ValueError("fwht64_blocks requires ndim >= 1")
    nd = dim if dim >= 0 else x.ndim + dim
    if not (0 <= nd < x.ndim): raise ValueError(f"dim={dim} out of range for ndim={x.ndim}")
    with allow_compiler_frontend("codec_optimizer.fwht64_blocks"):
        m = x if nd == x.ndim - 1 else x.movedim(nd, -1)
        out = _fwht64_core(m).to(x.dtype)
        return (out if nd == x.ndim - 1 else out.movedim(-1, nd)).contiguous()

def pack_log_range_1d(w_1d: torch.Tensor, *, bits: int = 8, block_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 1D multiplicative operand (norm/gauge/scalar) into minimum-bitrate adaptive log2 codes + fp16 (lmin, signed_step)."""
    wf = w_1d.detach().to(torch.float32).reshape(-1)
    n = int(wf.numel())
    g = int(block_size) if int(block_size) > 0 else max(1, n)
    pad = (g - (n % g)) % g
    xp = torch.nn.functional.pad(wf, (0, pad)).reshape(-1, g)
    nb = int(xp.shape[0])
    has_neg = (xp < 0.0).any(dim=-1, keepdim=True)
    ax = xp.abs()
    nz = ax > 0.0
    lv = torch.log2(ax.clamp_min(1e-30))
    lv_hi = torch.where(nz, lv, torch.full_like(lv, -1e9)).amax(dim=-1, keepdim=True)
    lv_lo = torch.where(nz, lv, torch.full_like(lv, 1e9)).amin(dim=-1, keepdim=True)
    lv_lo = torch.where(lv_lo > 1e8, torch.zeros_like(lv_lo), lv_lo)
    lv_hi = torch.where(lv_hi < -1e8, torch.zeros_like(lv_hi), lv_hi)
    mag_bits = torch.where(has_neg, int(bits) - 1, int(bits))
    levels = (torch.pow(2.0, mag_bits.float()) - 2.0).clamp_min(1.0)
    step = ((lv_hi - lv_lo) / levels).clamp_min(1e-5)
    lmin_h = lv_lo.to(torch.float16).float()
    step_h = step.to(torch.float16).float().clamp_min(1e-4)
    idx = torch.round((lv - lmin_h) / step_h).clamp(min=0.0)
    idx = torch.minimum(idx, levels).to(torch.int32)
    mag_code = torch.where(nz, idx + 1, torch.zeros_like(idx))
    sign_bit = torch.where(has_neg & (xp < 0.0) & nz, 1 << (int(bits) - 1), 0)
    raw_codes = (mag_code | sign_bit).to(torch.uint8 if int(bits) <= 8 else torch.int16)
    signed_step = torch.where(has_neg, -step_h, step_h).to(torch.float16)
    meta = torch.cat([lmin_h.to(torch.float16), signed_step], dim=-1).reshape(nb, 2).contiguous()
    return raw_codes.reshape(-1)[:n].contiguous(), meta


def unpack_log_range_1d(codes: torch.Tensor, meta: torch.Tensor, n: int | None = None, *, bits: int = 8, block_size: int = 64) -> torch.Tensor:
    """Bit-exact inverse of ``pack_log_range_1d`` (matches the Metal inline decoder)."""
    c = codes.reshape(-1)
    n_out = int(c.numel()) if n is None else int(n)
    g = int(block_size) if int(block_size) > 0 else max(1, n_out)
    pad = (g - (n_out % g)) % g
    cp = torch.nn.functional.pad(c.to(torch.int32), (0, pad)).reshape(-1, g)
    mf = meta.to(torch.float32).reshape(-1, 2)
    lmin = mf[:, 0:1]
    sstep = mf[:, 1:2]
    is_signed = sstep < 0.0
    step = sstep.abs()
    sign_mask = 1 << (int(bits) - 1)
    mag_mask = sign_mask - 1
    mag = torch.where(is_signed, cp & mag_mask, cp)
    sgn = torch.where(is_signed & ((cp & sign_mask) != 0), -1.0, 1.0)
    nz = mag > 0
    val = sgn * torch.pow(2.0, lmin + (mag - 1).clamp_min(0).float() * step)
    return torch.where(nz, val, torch.zeros_like(val)).reshape(-1)[:n_out]


def _rel_mse_1d(orig: torch.Tensor, rec: torch.Tensor) -> float:
    of, rf = orig.float().reshape(-1), rec.float().reshape(-1)
    nz = of.abs() > 0.0
    if not bool(nz.any()): return 0.0
    return float(((of[nz] - rf[nz]) / of[nz]).pow(2).mean().item())


def measure_1d_norm_moments(nw: torch.Tensor) -> TensorMoments:
    """Measure exact dynamic range, log2 span, sign presence, and codec relative MSEs directly from a 1D norm/gauge operand."""
    wf = nw.detach().to(torch.float32).reshape(-1)
    n = int(wf.numel())
    has_neg = bool((wf < 0.0).any().item())
    ax = wf.abs()
    nz = ax > 0.0
    if not bool(nz.any()):
        return TensorMoments(is_measured=True, norm_dynamic_range=1.0, norm_log2_span_global=0.0, norm_log2_span_blk64=0.0, norm_has_neg=False)
    ax_nz = ax[nz]
    dr = float((ax_nz.max() / ax_nz.median().clamp_min(1e-12)).item())
    lv = torch.log2(ax_nz.clamp_min(1e-30))
    span_g = float((lv.max() - lv.min()).item())
    g = 64
    pad = (g - (n % g)) % g
    xp = torch.nn.functional.pad(wf, (0, pad)).reshape(-1, g)
    ap = xp.abs(); nzp = ap > 0.0
    lvp = torch.log2(ap.clamp_min(1e-30))
    bhi = torch.where(nzp, lvp, torch.full_like(lvp, -1e9)).amax(dim=-1)
    blo = torch.where(nzp, lvp, torch.full_like(lvp, 1e9)).amin(dim=-1)
    valid = (bhi > -1e8) & (blo < 1e8)
    span_64 = float(((bhi[valid] - blo[valid]).pow(2).mean().sqrt()).item()) if bool(valid.any()) else span_g
    measured: list[tuple[str, float]] = []
    for bits, blk in ((4, 64), (6, 64), (8, 0), (8, 64), (10, 0), (10, 64), (12, 0)):
        lc = LogRangeCode(bits, blk, has_neg, 32.0 if blk > 0 else 0.0)
        codes, meta = pack_log_range_1d(wf, bits=bits, block_size=blk)
        rec = unpack_log_range_1d(codes, meta, n, bits=bits, block_size=blk)
        measured.append((lc.label(), _rel_mse_1d(wf, rec)))
    e4_rec = wf.cpu().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    measured.append(("raw:fp8_e4m3", _rel_mse_1d(wf.cpu(), e4_rec)))
    return TensorMoments(
        is_measured=True, norm_dynamic_range=dr, norm_log2_span_global=span_g, norm_log2_span_blk64=span_64,
        norm_has_neg=has_neg, measured_codec_mse=tuple(measured),
    )


def _block64_order_moments(w_2d: torch.Tensor) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    n, k = int(w_2d.shape[0]), int(w_2d.shape[1])
    wb = w_2d.reshape(n, k // 64, 64).float()
    e2 = wb.pow(2)
    tot_e = e2.sum(dim=-1).clamp_min(1e-18)
    s2 = torch.sort(e2, dim=-1, descending=True).values
    peaks, fracs = [], []
    for ko in (0, 1, 2, 4):
        top_e = s2[..., :ko].sum(dim=-1) if ko > 0 else torch.zeros_like(tot_e)
        rem_e = (tot_e - top_e).clamp_min(1e-18)
        rem_rms2 = rem_e / float(64 - ko)
        pk = s2[..., ko] / rem_rms2
        peaks.append(float(pk.mean().item()))
        fracs.append(float((top_e / tot_e).mean().item()))
    return (peaks[0], peaks[1], peaks[2], peaks[3]), (fracs[0], fracs[1], fracs[2], fracs[3])


def _quant_sim_2d(wf: torch.Tensor, codec: str) -> torch.Tensor:
    n, k = int(wf.shape[0]), int(wf.shape[1])
    if codec == "asym4_g64":
        wb = wf.reshape(n, k // 64, 64)
        lo = wb.amin(dim=-1, keepdim=True)
        hi = wb.amax(dim=-1, keepdim=True)
        sc = ((hi - lo) / 15.0).clamp_min(1e-7).to(torch.float16).float()
        zp = lo.to(torch.float16).float()
        q = torch.round((wb - zp) / sc).clamp(0.0, 15.0)
        return (q * sc + zp).reshape(n, k)
    if codec == "int4_g64":
        wb = wf.reshape(n, k // 64, 64)
        sc = (wb.abs().amax(dim=-1, keepdim=True) / 7.5).clamp_min(1e-7).to(torch.float16).float()
        q = torch.round(wb / sc + 7.5).clamp(0.0, 15.0)
        return ((q - 7.5) * sc).reshape(n, k)
    if codec == "slut4b":
        wb = wf.reshape(n, k // 128, 128)
        sc = (wb.abs().amax(dim=-1, keepdim=True) / 7.5).clamp_min(1e-7).to(torch.float16).float()
        q = torch.round(wb / sc + 7.5).clamp(0.0, 15.0)
        return ((q - 7.5) * sc).reshape(n, k)
    if codec == "slut2b":
        wb = wf.reshape(n, k // 128, 128)
        sc = (wb.pow(2).mean(dim=-1, keepdim=True).sqrt() * 0.9957).clamp_min(1e-7).to(torch.float16).float()
        q = torch.round(wb / sc + 1.5).clamp(0.0, 3.0)
        return ((q - 1.5) * sc).reshape(n, k)
    if codec == "bin1b":
        wb = wf.reshape(n, k // 128, 128)
        sc = wb.abs().mean(dim=-1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
        return torch.where(wb < 0.0, -sc, sc).reshape(n, k)
    raise ValueError(f"Unsupported simulation codec: {codec!r}")


def _channel_balanced_rel_mse(ref_eff: torch.Tensor, err_eff: torch.Tensor, *, act_rms: torch.Tensor | None = None) -> float:
    """Scale-invariant per-channel relative MSE (or exact act_rms-weighted MSE when calibration activations are provided).

    For y = W diag(nw) x, trained RMSNorm learns nw_j inversely proportional to channel activation scale so that
    nw_j * x_j is balanced across channels. Plain Frobenius ||err_eff||^2 / ||ref_eff||^2 is blind to destroying
    63 normal channels whenever 1 outlier channel has 1,500x larger nw_j. Taking max(energy_mse, channel_rel_mse)
    protects BOTH high-energy channels and normal channels identically.
    """
    if act_rms is not None:
        a = act_rms.to(device=ref_eff.device, dtype=torch.float32).reshape(1, -1)
        num = float((err_eff * a).pow(2).sum().item())
        den = max(float((ref_eff * a).pow(2).sum().item()), 1e-24)
        return num / den
    col_ref = ref_eff.pow(2).sum(dim=0)
    col_err = err_eff.pow(2).sum(dim=0)
    valid = col_ref > 1e-18
    energy_mse = float(col_err.sum().item()) / max(float(col_ref.sum().item()), 1e-24)
    if not bool(valid.any()):
        return energy_mse
    ch_rel = col_err[valid] / col_ref[valid]
    # Trimmed mean (clamp extreme 1e-7 dead columns) captures true channel-wide relative distortion
    ch_mse = float(ch_rel.clamp_max(100.0).mean().item())
    return max(energy_mse, ch_mse)


def measure_2d_operand_moments(
    w_2d: torch.Tensor, *, norm_weight: torch.Tensor | None = None, act_rms: torch.Tensor | None = None, sample_rows: int = 512,
) -> tuple[TensorMoments, tuple[float, ...]]:
    """Measure exact operand statistics, fold-vs-unfold distortion ratios, and raw-vs-FWHT64 MSE directly from (W, nw)."""
    w_full = w_2d.detach().to(torch.float32)
    n_tot, k = int(w_full.shape[0]), int(w_full.shape[1])
    stride = max(1, n_tot // max(1, int(sample_rows)))
    ws = w_full[::stride].contiguous()
    nw = norm_weight.detach().to(device=ws.device, dtype=torch.float32).reshape(k) if norm_weight is not None else None
    w_eff = ws * nw.unsqueeze(0) if nw is not None else ws
    ch_norms = tuple(float(v) for v in ws.pow(2).mean(dim=0).sqrt().tolist())
    raw_pk, raw_ef = _block64_order_moments(ws) if (k >= 64 and k % 64 == 0) else ((7.3, 5.1, 4.0, 3.0), (0.0, 0.11, 0.19, 0.30))
    if k >= 64 and k % 64 == 0:
        ws_rot = fwht64_antithetic_torch(ws, depth_idx=0, inverse=False)
        rot_pk, rot_ef = _block64_order_moments(ws_rot)
    else:
        ws_rot, rot_pk, rot_ef = ws, raw_pk, raw_ef
    measured: list[tuple[str, float]] = []
    nm_m = measure_1d_norm_moments(nw) if nw is not None else None
    if nm_m is not None:
        measured.extend(nm_m.measured_codec_mse)
    codecs_check = ["asym4_g64", "int4_g64"] + (["slut4b", "slut2b", "bin1b"] if (k % 128 == 0) else [])
    atom_key_map = {"asym4_g64": "int4_asym", "int4_g64": "int4", "slut4b": "stream_lut4b_int8", "slut2b": "stream_lut2b_int8", "bin1b": "stream_lut1b_int8"}
    mse_table: dict[tuple[str, str, str], float] = {}
    for ck in codecs_check:
        wq = _quant_sim_2d(ws, ck)
        diff = (ws - wq) * nw.unsqueeze(0) if nw is not None else (ws - wq)
        m_ur = _channel_balanced_rel_mse(w_eff, diff, act_rms=act_rms)
        mse_table[("unfolded", "raw", ck)] = m_ur
        measured.append((f"unfolded:raw:{atom_key_map[ck]}", m_ur))
        measured.append((f"raw:{atom_key_map[ck]}", m_ur))
        if k >= 64 and k % 64 == 0:
            wq_r = fwht64_antithetic_torch(_quant_sim_2d(ws_rot, ck), depth_idx=0, inverse=True)
            diff_r = (ws - wq_r) * nw.unsqueeze(0) if nw is not None else (ws - wq_r)
            m_uh = _channel_balanced_rel_mse(w_eff, diff_r, act_rms=act_rms)
            # Price FP16 activation-side mixing error when FWHT64 is applied to (rms_norm(x) * nw) in FP16 MMA!
            if nw is not None:
                nw_blk = nw.reshape(k // 64, 64)
                nw_r = fwht64_antithetic_torch(nw_blk, depth_idx=0, inverse=False)
                nw_r_fp16 = fwht64_antithetic_torch(nw_r.to(torch.float16).float(), depth_idx=0, inverse=True)
                nz_nw = nw_blk.abs() > 1e-6
                if bool(nz_nw.any()):
                    act_fp16_err = float((((nw_blk[nz_nw] - nw_r_fp16[nz_nw]) / nw_blk[nz_nw]).pow(2).clamp_max(10.0)).mean().item())
                    m_uh = m_uh + act_fp16_err
            mse_table[("unfolded", "rot", ck)] = m_uh
            measured.append((f"unfolded:rot:{atom_key_map[ck]}", m_uh))
            measured.append((f"rot:{atom_key_map[ck]}", m_uh))
        if nw is not None:
            wf_q = _quant_sim_2d(w_eff, ck)
            m_fr = _channel_balanced_rel_mse(w_eff, w_eff - wf_q, act_rms=act_rms)
            mse_table[("folded", "raw", ck)] = m_fr
            measured.append((f"folded:raw:{atom_key_map[ck]}", m_fr))
            if k >= 64 and k % 64 == 0:
                wf_rot = fwht64_antithetic_torch(w_eff, depth_idx=0, inverse=False)
                wf_rq = fwht64_antithetic_torch(_quant_sim_2d(wf_rot, ck), depth_idx=0, inverse=True)
                m_fh = _channel_balanced_rel_mse(w_eff, w_eff - wf_rq, act_rms=act_rms)
                mse_table[("folded", "rot", ck)] = m_fh
                measured.append((f"folded:rot:{atom_key_map[ck]}", m_fh))
    ref_c = "int4_g64"
    fdr_raw = mse_table.get(("folded", "raw", ref_c), mse_table[("unfolded", "raw", ref_c)]) / max(mse_table[("unfolded", "raw", ref_c)], 1e-18)
    fdr_rot = mse_table.get(("folded", "rot", ref_c), mse_table.get(("unfolded", "rot", ref_c), 1.0)) / max(mse_table.get(("unfolded", "rot", ref_c), 1.0), 1e-18)
    rvr_u = mse_table.get(("unfolded", "rot", ref_c), mse_table[("unfolded", "raw", ref_c)]) / max(mse_table[("unfolded", "raw", ref_c)], 1e-18)
    rvr_f = mse_table.get(("folded", "rot", ref_c), mse_table.get(("folded", "raw", ref_c), 1.0)) / max(mse_table.get(("folded", "raw", ref_c), 1.0), 1e-18)
    tm = TensorMoments(
        raw_bulk_peak_to_rms2=raw_pk, raw_topk_energy_frac=raw_ef,
        rot_bulk_peak_to_rms2=rot_pk, rot_topk_energy_frac=rot_ef,
        is_measured=True,
        fold_distortion_ratio_raw=fdr_raw, fold_distortion_ratio_rot=fdr_rot,
        rot_vs_raw_mse_ratio_unfolded=rvr_u, rot_vs_raw_mse_ratio_folded=rvr_f,
        norm_dynamic_range=nm_m.norm_dynamic_range if nm_m is not None else 1.0,
        norm_log2_span_global=nm_m.norm_log2_span_global if nm_m is not None else 0.0,
        norm_log2_span_blk64=nm_m.norm_log2_span_blk64 if nm_m is not None else 0.0,
        norm_has_neg=nm_m.norm_has_neg if nm_m is not None else False,
        measured_codec_mse=tuple(measured),
    )
    return tm, ch_norms


def measure_operand_moments(
    tensor: torch.Tensor, *, norm_weight: torch.Tensor | None = None, act_rms: torch.Tensor | None = None, sample_rows: int = 512,
) -> tuple[TensorMoments, tuple[float, ...]]:
    """Unified operand-measured moment extractor for ANY 1D/2D/ND tensor (weights, diagonal scales, activations, projections)."""
    t = tensor.detach().to(torch.float32)
    if t.ndim == 1:
        tm = measure_1d_norm_moments(t)
        return tm, tuple(float(v) for v in t.abs().tolist())
    t2 = t.reshape(-1, int(t.shape[-1]))
    return measure_2d_operand_moments(t2, norm_weight=norm_weight, act_rms=act_rms, sample_rows=sample_rows)


def absorb_fwht64_into_linear_weight(weight: torch.Tensor, *, side: str = "in", norm_weight: torch.Tensor | None = None, allow_high_dr_fold: bool = False, max_norm_dynamic_range: float = 16.0) -> torch.Tensor:
    from .eager_guard import allow_compiler_frontend
    if weight.ndim < 2 or side not in ("in", "out", "both"): raise ValueError(f"Invalid weight.ndim={weight.ndim} or side={side!r}")
    if norm_weight is not None and side == "out": raise ValueError("norm_weight requires side in ('in', 'both')")
    with allow_compiler_frontend("codec_optimizer.absorb_linear"):
        w = weight.float()
        if norm_weight is not None:
            if norm_weight.ndim != 1 or norm_weight.shape[0] != w.shape[-1]: raise ValueError(f"norm_weight shape {tuple(norm_weight.shape)} != ({w.shape[-1]},)")
            nw_f = norm_weight.to(device=w.device, dtype=torch.float32)
            ax = nw_f.abs(); nz = ax > 0.0
            if not allow_high_dr_fold and bool(nz.any()):
                dr = float((ax[nz].max() / ax[nz].median().clamp_min(1e-12)).item())
                if dr > float(max_norm_dynamic_range):
                    raise NoFeasiblePlanError(
                        f"Refusing unpriced norm fold with dynamic range {dr:.1f}x > {max_norm_dynamic_range:.1f}x; "
                        "price via measure_2d_operand_moments / solve_compositional_codec_dp or keep norm unfolded in LogRangeCode"
                    )
            w = w * nw_f.reshape((1,) * (w.ndim - 1) + (w.shape[-1],))
        if side in ("in", "both"): w = fwht64_blocks(w, dim=-1)
        if side in ("out", "both"): w = fwht64_blocks(w, dim=-2)
        return w.to(weight.dtype).contiguous()

def pack_weights_for_solved_graph(solved: SolvedTileGraph, state_dict: Mapping[str, Any], *, absorb_fwht64: bool = True, weight_key_map: Mapping[str, str] | None = None, codec_exprs: Mapping[str, CodecExpr] | None = None) -> PackedWeightBundle:
    from .eager_guard import allow_compiler_frontend
    w_edges = list(dict.fromkeys([e for e in solved.weight_edges if e in solved.edges] + [e for e in sorted(solved.edges) if solved.edges[e].is_weight]))
    packed, entries, fwht_edges, cursor, tot_p, tot_r = {}, {}, [], 0, 0, 0
    dt_map = {"f32": (torch.float32, "fp32"), "fp32": (torch.float32, "fp32"), "float32": (torch.float32, "fp32"), "f16": (torch.float16, "fp16"), "fp16": (torch.float16, "fp16"), "float16": (torch.float16, "fp16"), "mpp_f16": (torch.float16, "fp16")}
    with allow_compiler_frontend("pack_weights_for_solved_graph"):
        for ename in w_edges:
            st, sd_key = solved.edges[ename].state, _resolve_sd_key(ename, state_dict, weight_key_map)
            if not isinstance(raw := state_dict[sd_key], torch.Tensor): raise TypeError(f"Weight edge {ename!r} must be a torch.Tensor")
            w_raw = raw.detach()
            sh, nel, rbytes = tuple(int(d) for d in w_raw.shape), int(w_raw.numel()), int(w_raw.numel() * w_raw.element_size())
            cexpr = (
                ((codec_exprs.get(ename) or codec_exprs.get(sd_key)) if codec_exprs else None)
                or next((ce for op in solved.ops if ename in op.in_edges for ce in (getattr(op.tile_program, "weight_codec", None), dict(op.attrs).get("weight_codec"), dict(op.attrs).get("codec_expr"), getattr(op.orig_ir_node, "attrs", {}).get("weight_codec") if op.orig_ir_node else None, getattr(op.orig_ir_node, "attrs", {}).get("codec_expr") if op.orig_ir_node else None) if isinstance(ce, CodecExpr)), None)
                or (st.codec if (isinstance(st.codec, CodecExpr) and _needs_micro_ir_stream_pack(st.codec)) else None)
            )
            ck, lk = st.exec_codomain.strip().lower(), st.codec_label.strip().lower()
            is_had = bool(st.is_fwht64) or lk.startswith("had") or ck.startswith("had") or (cexpr is not None and any(b.kind in (OrthoKind.PLAIN_FWHT, OrthoKind.RADEMACHER_FWHT) and int(b.block_size) == 64 for b in cexpr.unwrap_transforms().ortho_bases))
            tsoff, sc_cnt, eff_label = None, 0, st.codec_label
            s_offsets: tuple[tuple[str, int, int], ...] = ()
            if cexpr is not None and _needs_micro_ir_stream_pack(cexpr) and w_raw.ndim == 2 and sh[1] >= 64 and (sh[1] % 64) == 0:
                use_per_row_i8 = any(ename in op.in_edges and op.plan is not None and str(op.plan.exec_codomain).strip().lower() in ("i8", "int8", "mpp_i8") for op in solved.ops)
                pt, s_offsets = pack_codec_streams_for_micro_ir(w_raw, cexpr, align_bytes=EDGE_BUFFER_ALIGN_BYTES, absorb_fwht64=absorb_fwht64, per_row_i8=use_per_row_i8)
                pb, sdt, did_fwht, eff_label = int(pt.numel()), cexpr.label(), bool(is_had and absorb_fwht64), cexpr.label()
                if did_fwht: fwht_edges.append(ename)
            else:
                ww, did_fwht = (absorb_fwht64_into_linear_weight(w_raw, side="in") if w_raw.ndim >= 2 else fwht64_blocks(w_raw, dim=-1), True) if (is_had and absorb_fwht64 and nel > 0) else (w_raw, False)
                if did_fwht: fwht_edges.append(ename)
                if ck in ("zero", "null", "null_support", "atom_zero"): pt, pb, sdt = torch.empty((0,), dtype=torch.uint8, device=w_raw.device), 0, "zero"
                elif ck in ("i8", "int8", "mpp_i8", "had_int8", "had64_i8", "int8_sym") or lk in ("i8", "int8", "had_int8", "had64_i8", "int8_sym"): pt, pb, tsoff, sc_cnt, sdt = _pack_tail_scaled(ww, sh, nel, fp8=False)
                elif ck in ("fp8", "fp8_e4m3", "mxfp8", "had_fp8", "had64_fp8") or lk in ("fp8", "fp8_e4m3", "mxfp8", "had_fp8", "had64_fp8"): pt, pb, tsoff, sc_cnt, sdt = _pack_tail_scaled(ww, sh, nel, fp8=True)
                else:
                    pt, sdt = (ww.contiguous(), ck) if ck in ("i32", "u32", "i64") else (ww.to(dt_map.get(ck, (torch.bfloat16, "bf16"))[0]).contiguous(), dt_map.get(ck, (torch.bfloat16, "bf16"))[1])
                    pb = int(pt.numel() * pt.element_size())
            boff, abytes = align_up_bytes(cursor, EDGE_BUFFER_ALIGN_BYTES), align_up_bytes(pb, EDGE_BUFFER_ALIGN_BYTES)
            cursor, tot_p, tot_r = boff + abytes, tot_p + pb, tot_r + rbytes
            packed[ename] = pt
            entries[ename] = PackedWeightEntry(ename, sd_key, sh, nel, eff_label, st.exec_codomain, "fwht64" if is_had else ("rope" if st.is_rope else "identity"), did_fwht, rbytes, pb, abytes, boff, tsoff, EDGE_BUFFER_ALIGN_BYTES, sdt, sc_cnt, s_offsets, cexpr)
    return PackedWeightBundle(str(solved.node_sku), packed, entries, tot_p, tot_r, cursor, tuple(fwht_edges), EDGE_BUFFER_ALIGN_BYTES)

__all__ = [
    "LLOYD_MAX_G16", "LayerCodecAssignment", "LayerCodecCandidate", "LayerCodecSpec",
    "NetworkCodecPlan", "NoFeasiblePlanError", "PackedWeightBundle", "PackedWeightEntry",
    "absorb_fwht64_into_linear_weight", "dequant_codec_descriptor", "extract_codec_pack_spec",
    "fit_weighted_lloyd_max_16", "fwht64_antithetic_torch", "fwht64_blocks",
    "measure_1d_norm_moments", "measure_2d_operand_moments", "measure_operand_moments",
    "optimize_network_codecs", "pack_codec_descriptor", "pack_codec_streams_for_micro_ir",
    "pack_log_range_1d", "pack_residual_svd_mmse", "pack_wcodec_2d", "pack_weights_for_solved_graph",
    "quantize_block64_ldlq", "quantize_nvfp4_2d", "quantize_nvfp4_ldlq_2d",
    "rotate_hessian_64", "solve_diagonal_gauge", "solve_optimal_diagonal_gauge",
    "unpack_log_range_1d",
]
