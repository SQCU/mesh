# SPDX-License-Identifier: Apache-2.0
"""Lagrangian Dual RD-Codec Optimizer & Factored Offline Weight Packers."""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from . import codec_algebra as ca
from .abi_schema import EDGE_BUFFER_ALIGN_BYTES, align_up_bytes, tail_scale_offset_bytes
from .codec_algebra import (
    AtomId, AtomKind, BasisKind, BlockSplitSum, BlockStratum, CodecAtom, CodecDescriptor, CodecExpr,
    DiagonalGauge, KVCacheCodec, LutKind, OrthoWrap, RecurrentCarryCodec, ResidualCode,
    RoundingMode, ScaleFmt, SparseDtype, SparseOutlierSplit, StreamLutCode, SubspaceSplitSum,
    TensorMoments, WireCodecExpr,
)
from .codec_micro_ir import lower_codec_expr
from .codec_algebra import RAD_FWHT64_BASIS, DataDomain, NoFeasiblePlanError, OrthoBasis, OrthoKind
from .hardware_model import (
    ClusterGraph, DmaDriverCaps, HwOperand, M5_ULTRA_NODE, NodeArch, TransportProfile,
    derive_cut_comm_cost,
)
from .magnitude_ir import AlgContractNode, AlgCrossingNode, AlgOnlineMonoidNode, EdgeTimingDual

if TYPE_CHECKING:
    from .graph_lowering_dp import SolvedTileGraph

LLOYD_MAX_G16: tuple[float, ...] = (
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
    0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
)
_FP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_LDLQ_ATOMS = frozenset({AtomId.INT4_SYM, AtomId.INT6_SYM, AtomId.INT8_SYM, AtomId.LUT4_16, AtomId.FP4_E2M1})


# ============================================================================
# 1. Global Multi-Layer Lagrangian / Convex-Hull Network Optimizer
# ============================================================================


@dataclass(frozen=True)
class LayerCodecSpec:
    name: str
    layer_idx: int
    m: int
    n: int
    k: int
    fisher_sensitivity: float = 1.0
    channel_norms: tuple[float, ...] | None = None
    tensor_moments: TensorMoments | None = None
    is_recurrent: bool = False
    allow_diagonal_gauge: bool = True
    allow_subspace_split: bool = False
    domain: DataDomain = DataDomain.WEIGHT
    seq_len: int = 4096
    hot_window: int = 128
    key_value_tied: bool = False
    kv_mode: str = "standard"
    kv_storage_factor: float | None = None
    window_len: int = 0
    basis_hoisted_qk: bool = True
    comm_cut_left: tuple[Any, ...] = ()
    comm_cut_right: tuple[Any, ...] = ()
    link_gbs: float = 10.0
    link_latency_us: float = 1.5
    pipelined: bool = True
    in_switch_reduce: bool = False
    error_feedback: bool = False
    has_hessian: bool = False
    hessian_64: Any = None


@dataclass(frozen=True)
class LayerCodecCandidate:
    expr: CodecExpr
    bpe: float
    total_bytes: float
    snr_db: float
    weighted_kl: float
    time_us: float
    lyapunov_shift: float
    byte_time: float = 0.0
    realized_rounding: str = "rtn"


@dataclass(frozen=True)
class LayerCodecAssignment:
    name: str
    layer_idx: int
    depth_idx: int
    expr: CodecExpr
    carry_codec: RecurrentCarryCodec | None
    bpe: float
    total_bytes: float
    snr_db: float
    weighted_kl: float
    time_us: float
    domain: DataDomain = DataDomain.WEIGHT
    realized_rounding: str = "rtn"


@dataclass(frozen=True)
class NetworkCodecPlan:
    node_sku: str
    assignments: tuple[LayerCodecAssignment, ...]
    avg_bpe: float
    total_weight_bytes: float
    total_weighted_kl: float
    total_time_us: float
    all_lyapunov_stable: bool
    domain_bytes: tuple[tuple[str, float], ...] = ()
    domain_time_us: tuple[tuple[str, float], ...] = ()
    feasible: bool = True
    violations: tuple[str, ...] = ()


def _lower_convex_hull(pts: list[LayerCodecCandidate], cost_key: str = "total_bytes") -> list[LayerCodecCandidate]:
    pareto, best_kl = [], math.inf
    for p in sorted(pts, key=lambda x: (getattr(x, cost_key), x.weighted_kl, x.time_us)):
        if p.weighted_kl < best_kl - 1e-12:
            pareto.append(p)
            best_kl = p.weighted_kl
    hull: list[LayerCodecCandidate] = []
    for p in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (b.weighted_kl - a.weighted_kl) * (getattr(p, cost_key) - getattr(b, cost_key)) >= (p.weighted_kl - b.weighted_kl) * (getattr(b, cost_key) - getattr(a, cost_key)):
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def _spec_elems(s: LayerCodecSpec) -> float:
    if s.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
        es = min(max(1, int(s.seq_len)), int(s.window_len)) if int(s.window_len) > 0 else max(1, int(s.seq_len))
        return 2.0 * es * max(1, s.n) * max(1, s.k)
    return float(max(1, s.m) * max(1, s.n)) if s.domain == DataDomain.WIRE_COMM else float(s.n * s.k)


def _build_layer_frontier(
    spec: LayerCodecSpec, node: NodeArch, *, cluster: ClusterGraph | None, depth_L: int, depth_idx: int,
    temperature: float, max_lyapunov_shift: float, allow_ldlq: bool, allow_lut_atoms: bool,
    cost_objective: str, partner_bases: Sequence[OrthoBasis] | None, fail_closed: bool, violations: list[str],
) -> list[LayerCodecCandidate]:
    eff_bw, n_el, energies, rr, use_cut = max(node.total_dram_bw_gbs * node.mem_bw_efficiency * 1e9, 1.0), _spec_elems(spec), None, "rtn", False
    if spec.domain in (DataDomain.KV_HOT, DataDomain.KV_COLD):
        hp_kv: CodecExpr = ca.ATOM_FP8_E4M3 if node.supports_mma(HwOperand.FP8) else OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT8)
        hots: tuple[CodecExpr, ...] = (hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT8), SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT6)))
        colds: list[CodecExpr] = [
            OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT8), SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT6)),
            OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT6), SparseOutlierSplit(2, 64, hp_kv, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4)),
            OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4), ca.ATOM_RVQ_27B,
        ]
        if allow_lut_atoms:
            colds.append(OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_LUT4_16))
        cands: list[CodecExpr] = [
            KVCacheCodec(
                hot=hc, cold=cc, hot_window=int(spec.hot_window), max_seq_len=max(1, int(spec.seq_len)),
                key_value_tied=bool(spec.key_value_tied), kv_mode=str(spec.kv_mode),
                kv_storage_factor=spec.kv_storage_factor, window_len=int(spec.window_len),
                basis_hoisted_qk=bool(spec.basis_hoisted_qk),
            )
            for hc in hots for cc in colds if ca.effective_bpe(cc) <= ca.effective_bpe(hc) + 1e-6
        ]
    elif spec.domain == DataDomain.WIRE_COMM:
        use_cut = bool(cluster is not None and spec.comm_cut_left and spec.comm_cut_right)
        if use_cut:
            assert cluster is not None
            lgbs = cluster.cut_capacity_gbs(spec.comm_cut_left, spec.comm_cut_right)
            if lgbs <= 0.0:
                raise NoFeasiblePlanError(f"Disconnected cut for wire spec {spec.name!r}: {spec.comm_cut_left} -> {spec.comm_cut_right}")
            llat = cluster.subgroup_diameter_us(tuple(dict.fromkeys((*spec.comm_cut_left, *spec.comm_cut_right))))
        else:
            lgbs, llat = float(spec.link_gbs), float(spec.link_latency_us)
        wire_leaves: list[CodecExpr] = [ca.ATOM_WIRE_BF16, ca.ATOM_FP8_E4M3, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT8), OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT6), SparseOutlierSplit(2, 64, ca.ATOM_INT8, OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4)), OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_INT4), ca.ATOM_FP4_E2M1]
        if allow_lut_atoms:
            wire_leaves.append(OrthoWrap(RAD_FWHT64_BASIS, ca.ATOM_LUT4_16))
        cands = [
            WireCodecExpr(
                lv, link_gbs=lgbs, latency_us=llat, pipelined=bool(spec.pipelined),
                in_switch_reduce=bool(spec.in_switch_reduce),
                carry_codec=(RecurrentCarryCodec(base=lv, carry=ca.ATOM_INT8, decay_aware=True, block_size=64) if spec.error_feedback else None),
            )
            for lv in wire_leaves
        ]
    else:
        nt, kt = int(spec.n), int(spec.k)
        energies = [float(v) ** 2 for v in spec.channel_norms] if (spec.channel_norms and len(spec.channel_norms) == kt) else [10.0 / ((i + 1) ** 1.15) for i in range(kt)]
        ranked = tuple(sorted(range(kt), key=lambda i: energies[i]))
        basis = ca.antithetic_fwht64_basis(depth_idx) if depth_idx > 0 else RAD_FWHT64_BASIS
        rm, rr = (RoundingMode.LDLQ_HESSIAN, "ldlq") if (allow_ldlq and (spec.has_hessian or spec.hessian_64 is not None)) else (RoundingMode.RTN, "rtn")
        def _g(ex: CodecExpr) -> CodecExpr:
            return DiagonalGauge(ex, alpha=0.5, folded_into_norm=True) if spec.allow_diagonal_gauge else ex
        i4, i6, i8, l4 = (_g(OrthoWrap(basis, a.with_rounding(rm))) for a in (ca.ATOM_INT4, ca.ATOM_INT6, ca.ATOM_INT8, ca.ATOM_LUT4_16))
        fp4, fp8 = _g(ca.ATOM_FP4_E2M1.with_rounding(rm)), _g(ca.ATOM_FP8_E4M3.with_rounding(rm))
        hp_w: CodecExpr = fp8 if node.supports_mma(HwOperand.FP8) else i8
        leaves: list[CodecExpr] = [i4, *([l4] if allow_lut_atoms else []), fp4, _g(OrthoWrap(basis, ca.ATOM_FP4_E2M1.with_rounding(rm))), i6, fp8, _g(OrthoWrap(basis, ca.ATOM_FP8_E4M3.with_rounding(rm))), i8]
        if allow_lut_atoms and int(spec.m) >= 16:
            leaves.append(_g(OrthoWrap(basis, StreamLutCode(bits_per_index=2, codebook_codomain="int8", dyadic_default=True, scale_fmt=ScaleFmt.PER_ROW_FP32))))
        cands = ([i4, fp4, _g(OrthoWrap(basis, ca.ATOM_FP4_E2M1.with_rounding(rm)))] + ([l4] if allow_lut_atoms else [])) if kt >= 64 else list(leaves)
        cands.extend(SparseOutlierSplit(ko, 64, hp_w, lv) for ko in (1, 2, 4) for lv in leaves)
        s_i4, s_l4, s_i6 = SparseOutlierSplit(2, 64, hp_w, i4), SparseOutlierSplit(2, 64, hp_w, l4), SparseOutlierSplit(2, 64, hp_w, i6)
        if min(nt, kt) >= 128:
            cands.extend(ResidualCode(bc, ca.ATOM_INT8, rank_r=r, n_total=nt, k_total=kt, mmse_gauge=True) for bc in ([fp4, i4, s_i4, i6, s_i6] + ([l4, s_l4] if allow_lut_atoms else [])) for r in (16, 32) if r * 4 < min(nt, kt))
            cands.append(ResidualCode(fp4, fp8, rank_r=0, n_total=nt, k_total=kt, mmse_gauge=True))
        if spec.allow_subspace_split and kt >= 256:
            cands.extend(SubspaceSplitSum(r, kt, hp_w, comp) for r in (16, 32, 64) if r * 8 <= kt for comp in (i4, s_i4, l4, s_l4, i6, s_i6, fp4))
        if kt >= 128 and (kt % 64) == 0:
            bulks = [i4, s_i4, fp4] + ([l4, s_l4] if allow_lut_atoms else [])
            for khp in (0, 64):
                for mf in (0.125, 0.25):
                    kmid = (int((kt - khp) * mf) // 64) * 64 if khp < kt else 0
                    kblk = ((kt - khp - kmid) // 64) * 64 if khp < kt else 0
                    khpe = kt - kblk - kmid
                    if kblk > 0 and (kmid > 0 or khpe > 0):
                        for bc in bulks:
                            if kmid <= 0:
                                cands.append(BlockSplitSum((BlockStratum("bulk", kblk, bc), BlockStratum("hp", khpe, hp_w)), ranked, kt))
                            else:
                                cands.extend(BlockSplitSum((BlockStratum("bulk", kblk, bc), BlockStratum("mid", kmid, mc), *((BlockStratum("hp", khpe, hp_w),) if khpe > 0 else ())), ranked, kt) for mc in (i6, s_i6, fp8, i8) if ca.effective_bpe(mc) > ca.effective_bpe(bc))
    pts, stable = [], []
    for ex in cands:
        mom = ca.evaluate_operator_moments(ex, channel_energies=energies, tensor_moments=spec.tensor_moments, partner_bases=partner_bases)
        bpe, snr, kl, tus = ca.evaluate_codec_expr(ex, channel_energies=energies, tensor_moments=spec.tensor_moments, partner_bases=partner_bases, m=int(spec.m), n=int(spec.n), k=int(spec.k), node_arch=node, basis_hoisted=True, depth_L=depth_L, temperature=temperature)
        tb = n_el * (bpe / 8.0)
        if spec.domain == DataDomain.WIRE_COMM and isinstance(ex, WireCodecExpr):
            if use_cut and cluster is not None:
                sub = tuple(dict.fromkeys((*spec.comm_cut_left, *spec.comm_cut_right)))
                cc_cost = derive_cut_comm_cost(cluster, sub, int(n_el), ca._codec_expr_structure(ex.payload), pipelined=bool(spec.pipelined))
                tus, tb = round(cc_cost.time_us, 3), cc_cost.wire_bytes
            else:
                tus = ex.latency_us + (tb / max(ex.link_gbs * 1e9, 1.0)) * 1e6
        c = LayerCodecCandidate(ex, bpe, tb, snr, spec.fisher_sensitivity * kl, tus, mom.lyapunov_shift, tb + (tus * 1e-6) * eff_bw, rr)
        pts.append(c)
        if mom.lyapunov_stable(max_lyapunov_shift):
            stable.append(c)
    if not stable:
        msg = f"lyapunov_unstable({spec.name}): min_shift={min((p.lyapunov_shift for p in pts), default=math.inf):.6g} > {max_lyapunov_shift:.6g}"
        if fail_closed:
            raise NoFeasiblePlanError(msg)
        violations.append(msg)
    return _lower_convex_hull(stable or pts, cost_key=cost_objective)


def optimize_network_codecs(
    layers: Sequence[LayerCodecSpec], target: str | NodeArch = M5_ULTRA_NODE, *, cluster: ClusterGraph | None = None,
    max_avg_bpe: float | None = 5.5, max_total_bytes: float | None = None, max_total_kl: float | None = None,
    temperature: float = 0.7, max_lyapunov_shift: float = 0.015, allow_ldlq: bool = True, allow_lut_atoms: bool = True,
    cost_objective: str = "total_bytes", vram_headroom_frac: float = 0.80, fail_closed: bool = True,
) -> NetworkCodecPlan:
    if cluster is not None and not cluster.is_connected():
        raise NoFeasiblePlanError(f"Disconnected ClusterGraph nodes={cluster.node_ids}")
    node = ca.resolve_target_node(target)
    if not layers:
        return NetworkCodecPlan(node.sku_id, (), 0.0, 0.0, 0.0, 0.0, True)
    depth_L, total_p = max(1, len(layers)), sum(_spec_elems(l) for l in layers)
    byte_cap = min(
        node.total_dram_bytes * vram_headroom_frac,
        float(max_total_bytes) if max_total_bytes is not None else math.inf,
        total_p * (float(max_avg_bpe) / 8.0) if (max_avg_bpe is not None and total_p > 0.0) else math.inf,
    )
    w_depths = {int(s.layer_idx) & 63 for s in layers if s.domain == DataDomain.WEIGHT}
    viols: list[str] = []
    frontiers = [
        _build_layer_frontier(
            s, node, cluster=cluster, depth_L=depth_L, depth_idx=int(s.layer_idx) & 63, temperature=temperature,
            max_lyapunov_shift=max_lyapunov_shift, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms,
            cost_objective=cost_objective, partner_bases=(ca.antithetic_fwht64_basis((int(s.layer_idx) & 63) ^ 1),) if (s.domain == DataDomain.WEIGHT and ((int(s.layer_idx) & 63) ^ 1) in w_depths) else None,
            fail_closed=fail_closed, violations=viols,
        )
        for s in layers
    ]
    pos = [0] * len(layers)
    cur_b = sum(f[0].total_bytes for f in frontiers)
    if cur_b > byte_cap + 1e-6 and cost_objective != "total_bytes":
        pos = [min(range(len(f)), key=lambda k: f[k].total_bytes) for f in frontiers]
        cur_b = sum(frontiers[i][pos[i]].total_bytes for i in range(len(layers)))
    cur_kl = sum(frontiers[i][pos[i]].weighted_kl for i in range(len(layers)))
    if cur_b > byte_cap + 1e-6:
        viols.append(f"byte_budget_exceeded: min_bytes={cur_b:.1f} > byte_cap={byte_cap:.1f}")
    else:
        heap: list[tuple[float, int, int]] = []
        push = lambda i: (
            heapq.heappush(heap, (-((frontiers[i][pos[i]].weighted_kl - frontiers[i][pos[i] + 1].weighted_kl) / max(getattr(frontiers[i][pos[i] + 1], cost_objective) - getattr(frontiers[i][pos[i]], cost_objective), 1e-9)), i, pos[i]))
            if pos[i] + 1 < len(frontiers[i]) and frontiers[i][pos[i]].weighted_kl > frontiers[i][pos[i] + 1].weighted_kl else None
        )
        for i in range(len(layers)):
            push(i)
        while heap and (max_total_kl is None or cur_kl > float(max_total_kl)):
            _, i, j = heapq.heappop(heap)
            if pos[i] == j and cur_b + (frontiers[i][j + 1].total_bytes - frontiers[i][j].total_bytes) <= byte_cap + 1e-6:
                cur_b += frontiers[i][j + 1].total_bytes - frontiers[i][j].total_bytes
                cur_kl += frontiers[i][j + 1].weighted_kl - frontiers[i][j].weighted_kl
                pos[i] = j + 1
                push(i)
    assigns: list[LayerCodecAssignment] = []
    tot_t, all_st, max_sh = 0.0, True, 0.0
    db: dict[str, float] = {}
    dt: dict[str, float] = {}
    for i, s in enumerate(layers):
        ch = frontiers[i][pos[i]]
        carry = RecurrentCarryCodec(base=ca.ATOM_INT8, carry=ca.ATOM_INT8, decay_aware=True, block_size=64) if s.is_recurrent else None
        max_sh, all_st, tot_t = max(max_sh, ch.lyapunov_shift), all_st and (ch.lyapunov_shift <= max_lyapunov_shift), tot_t + ch.time_us
        db[s.domain.value], dt[s.domain.value] = db.get(s.domain.value, 0.0) + ch.total_bytes, dt.get(s.domain.value, 0.0) + ch.time_us
        assigns.append(LayerCodecAssignment(s.name, s.layer_idx, i, ch.expr, carry, ch.bpe, ch.total_bytes, ch.snr_db, ch.weighted_kl, ch.time_us, s.domain, ch.realized_rounding))
    if max_total_kl is not None and cur_kl > float(max_total_kl) + 1e-12:
        viols.append(f"kl_budget_exceeded: {cur_kl:.6g} > {float(max_total_kl):.6g}")
    if not all_st and not any(v.startswith("lyapunov_unstable") for v in viols):
        viols.append(f"lyapunov_unstable: max_shift={max_sh:.6g} > {max_lyapunov_shift:.6g}")
    if viols and fail_closed:
        raise NoFeasiblePlanError("No feasible network codec plan: " + "; ".join(viols))
    return NetworkCodecPlan(
        node.sku_id, tuple(assigns), round((cur_b * 8.0 / total_p) if total_p > 0.0 else 0.0, 3), cur_b, cur_kl, round(tot_t, 3),
        all_st, tuple(sorted((k, round(v, 1)) for k, v in db.items())), tuple(sorted((k, round(v, 3)) for k, v in dt.items())), not viols, tuple(viols),
    )


# ============================================================================
# 2. Offline Compression, Quantizers & CodecExpr / Descriptor Packers
# ============================================================================


@dataclass
class CalibrationStats:
    act_rms: torch.Tensor
    act_max: torch.Tensor
    hessian_64: torch.Tensor
    n_tokens: int


def accumulate_block64_hessian(x: torch.Tensor, h_acc: torch.Tensor | None = None, sum_x2: torch.Tensor | None = None, max_x: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    xf2 = x.detach().to(torch.float32).reshape(-1, int(x.shape[-1]))
    t_cnt, k = int(xf2.shape[0]), int(xf2.shape[1])
    if t_cnt == 0:
        assert h_acc is not None and sum_x2 is not None and max_x is not None
        return h_acc, sum_x2, max_x, 0
    s2, mx = xf2.pow(2).sum(dim=0), xf2.abs().amax(dim=0)
    hb = torch.einsum("tbi,tbj->bij", xf2.reshape(t_cnt, k // 64, 64), xf2.reshape(t_cnt, k // 64, 64)) if (k % 64) == 0 else torch.zeros((0, 64, 64), dtype=torch.float32, device=xf2.device)
    return (hb, s2, mx, t_cnt) if h_acc is None else (h_acc + hb, sum_x2 + s2, torch.maximum(max_x, mx), t_cnt)  # type: ignore[operator,arg-type]


def finalize_calibration_stats(h_acc: torch.Tensor, sum_x2: torch.Tensor, max_x: torch.Tensor, n_tokens: int) -> CalibrationStats:
    d = float(max(1, n_tokens))
    return CalibrationStats((sum_x2 / d).clamp_min(1e-12).sqrt().cpu().contiguous(), max_x.clamp_min(1e-6).cpu().contiguous(), (h_acc / d).cpu().contiguous(), int(n_tokens))


def fwht64_antithetic_torch(x: torch.Tensor, *, depth_idx: int = 0, inverse: bool = False) -> torch.Tensor:
    sh, k = x.shape, x.shape[-1]
    if k % 64 != 0:
        raise ValueError(f"Last dimension must be divisible by 64, got {k}")
    mask = RAD_FWHT64_BASIS.rad_sign_mask ^ ca.walsh_row_mask64(depth_idx)
    signs = torch.tensor([1.0 if ((mask >> j) & 1) else -1.0 for j in range(64)], dtype=torch.float32, device=x.device)
    y = x.to(torch.float32).reshape(-1, k // 64, 64) * (1.0 if inverse else signs)
    for shift in range(6):
        step = 1 << shift
        y = y.reshape(-1, k // 64, 32 // step, 2, step)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2).reshape(-1, k // 64, 64)
    return (y * 0.125 * (signs if inverse else 1.0)).reshape(sh)


def rotate_hessian_64(hessian_64: torch.Tensor, depth_idx: int = 0) -> torch.Tensor:
    hr = fwht64_antithetic_torch(fwht64_antithetic_torch(hessian_64.detach().to(torch.float32), depth_idx=depth_idx).transpose(-2, -1).contiguous(), depth_idx=depth_idx)
    return 0.5 * (hr + hr.transpose(-2, -1))


def measure_tensor_moments(weight: Any, *, max_rows: int = 512) -> TensorMoments:
    w = weight.detach().to(torch.float32)
    w = w if w.ndim == 2 else w.reshape(-1, w.shape[-1])
    if int(w.shape[1]) < 64 or (int(w.shape[1]) % 64) != 0:
        return TensorMoments()
    if int(w.shape[0]) > max_rows:
        w = w[:: max(1, int(w.shape[0]) // max_rows)][:max_rows]

    def _s(t: torch.Tensor) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
        b2 = t.contiguous().reshape(-1, 64).pow(2)
        rms2, tot, top5 = float(b2.mean().clamp_min(1e-18)), b2.sum(dim=-1).clamp_min(1e-18), torch.topk(b2, k=5, dim=-1, largest=True, sorted=True).values
        peaks = (
            max(float(top5[:, 0].mean()) / rms2, 1.0),
            max(float(top5[:, 1].mean()) / rms2, 1.0),
            max(float(top5[:, 2].mean()) / rms2, 1.0),
            max(float(top5[:, 4].mean()) / rms2, 1.0),
        )
        efracs = (
            0.0,
            min(max(float((top5[:, :1].sum(dim=-1) / tot).mean()), 0.0), 0.95),
            min(max(float((top5[:, :2].sum(dim=-1) / tot).mean()), 0.0), 0.98),
            min(max(float((top5[:, :4].sum(dim=-1) / tot).mean()), 0.0), 0.99),
        )
        return peaks, efracs

    return TensorMoments(*_s(w), *_s(fwht64_antithetic_torch(w, depth_idx=0)))


def fit_weighted_lloyd_max_16(w_work: torch.Tensor, *, h_diag: torch.Tensor | None = None, init_codebook: Sequence[float] = LLOYD_MAX_G16, iters: int = 10, max_samples: int = 262144) -> tuple[float, ...]:
    w = w_work.detach().to(torch.float32)
    n, k = int(w.shape[0]), int(w.shape[1])
    wb = w.reshape(n, k // 64, 64)
    z = (wb / wb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)).abs().reshape(-1)
    if h_diag is not None:
        hd = h_diag.detach().to(torch.float32).clamp_min(1e-8)
        wt = (hd + 0.15 * max(float(hd.mean().item()), 1e-6)).sqrt().reshape(1, k // 64, 64).expand(n, k // 64, 64).reshape(-1)
    else:
        wt = torch.ones_like(z)
    if bool((nz := z > 1e-6).any()):
        z, wt = z[nz], wt[nz]
    if z.numel() > max_samples:
        st = max(1, z.numel() // max_samples)
        z, wt = z[::st], wt[::st]
    pos = torch.tensor(sorted(float(c) for c in init_codebook)[8:16], dtype=torch.float32, device=w.device)
    for _ in range(max(1, int(iters))):
        idx, np_ = (z.unsqueeze(-1) - pos.unsqueeze(0)).abs().argmin(dim=-1), pos.clone()
        for ci in range(8):
            if bool((m := idx == ci).any()) and (wsum := float(wt[m].sum().item())) > 1e-12:
                np_[ci] = (z[m] * wt[m]).sum() / wsum
        pos = torch.sort(np_)[0]
    pl = [float(x) for x in pos.tolist()]
    return tuple([-x for x in reversed(pl)] + pl)


def solve_diagonal_gauge(weight: torch.Tensor, act_channel_max: torch.Tensor, *, alpha: float = 0.5, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.detach().to(torch.float32)
    w_rms = w.pow(2).mean(dim=0).sqrt()
    d = act_channel_max.detach().to(torch.float32).abs().clamp_min(eps).pow(alpha) / w_rms.clamp_min(max(eps, 0.1 * float(w_rms.median().item()))).pow(1.0 - alpha)
    d = (d / torch.exp(d.clamp_min(1e-6).log().mean())).clamp(0.125, 8.0)
    return d, w * d.unsqueeze(0)


def solve_optimal_diagonal_gauge(w_stack: torch.Tensor, act_rms: torch.Tensor, *, hessian_64: torch.Tensor | None = None, desc: CodecDescriptor | None = None, alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75)) -> tuple[torch.Tensor, float]:
    from .eager_guard import allow_compiler_frontend

    with allow_compiler_frontend("solve_optimal_diagonal_gauge"):
        w = w_stack.detach().to(torch.float32)
        k = int(w.shape[1])
        if hessian_64 is None or (k % 64) != 0:
            return solve_diagonal_gauge(w, act_rms, alpha=0.5)[0], 0.5
        ws = w[:: max(1, int(w.shape[0]) // min(int(w.shape[0]), 256))].contiguous()
        h64 = hessian_64.detach().to(torch.float32)
        h64 = h64.unsqueeze(0).expand(k // 64, 64, 64) if h64.ndim == 2 else h64
        ev, best = desc or CodecDescriptor(AtomId.LUT4_16, ScaleFmt.BLK64_FP16, BasisKind.FWHT64, 0, 0), (float("inf"), torch.ones((k,), dtype=torch.float32, device=w.device), 0.0)
        for a in alphas:
            dc = torch.ones((k,), dtype=torch.float32, device=w.device) if a <= 0.0 else solve_diagonal_gauge(w, act_rms, alpha=float(a))[0]
            wt, id_ = ws * dc.unsqueeze(0), (1.0 / dc).reshape(k // 64, 64)
            diff = (wt - dequant_codec_descriptor(*pack_codec_descriptor(wt, ev, hessian_64=None, use_ldlq=False), ev, int(wt.shape[0]), k)).reshape(int(wt.shape[0]), k // 64, 64)
            loss = float((torch.einsum("nbi,bij->nbj", diff, h64 * id_.unsqueeze(2) * id_.unsqueeze(1)) * diff).sum().item())
            if loss < best[0]:
                best = (loss, dc, float(a))
        return best[1], best[2]


def _ldlq_fb(hessian_64: torch.Tensor, n_blks: int, damp_frac: float, device: torch.device) -> torch.Tensor:
    h = hessian_64.detach().to(dtype=torch.float32, device=device)
    h = h.unsqueeze(0).expand(n_blks, 64, 64) if h.ndim == 2 else h
    if h.ndim != 3 or h.shape != (n_blks, 64, 64):
        raise ValueError(f"Expected hessian_64 [64,64] or [{n_blks},64,64], got {tuple(h.shape)}")
    dm = h.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    u = torch.linalg.cholesky(torch.linalg.inv(h + (damp_frac * dm) * torch.eye(64, dtype=torch.float32, device=device).unsqueeze(0))).transpose(-2, -1)
    return u / u.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8).unsqueeze(-1)


def quantize_block64_ldlq(weight_rot: torch.Tensor, hessian_64: torch.Tensor | None = None, *, bits: int = 4, codebook: Sequence[float] | None = None, damp_frac: float = 0.15, per_row_scale: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = weight_rot.detach().to(torch.float32)
    n, k = w.shape
    if k % 64 != 0:
        raise ValueError(f"K={k} must be divisible by 64")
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
        if cb is not None:
            idx = (z.unsqueeze(-1) - cb).abs().argmin(dim=-1)
            qv, codes[:, :, j] = cb[idx] * scales, idx.to(torch.int32)
        else:
            qi = torch.round(z).clamp(-qmax, qmax)
            qv, codes[:, :, j] = qi * scales, (qi + qmax).to(torch.int32)
        q_out[:, :, j] = qv
        if j + 1 < 64:
            work[:, :, j + 1 :] -= (col - qv).unsqueeze(-1) * fb[:, j, j + 1 :].unsqueeze(0)
    return q_out.reshape(n, k), codes.reshape(n, k), scales


def pack_residual_svd_mmse(weight: torch.Tensor, weight_hat_base: torch.Tensor, rank_r: int, *, residual_bits: int = 8, mmse_gauge: bool = True) -> dict[str, torch.Tensor | float]:
    w, wb = weight.detach().to(torch.float32), weight_hat_base.detach().to(torch.float32)
    r = max(1, min(int(rank_r), min(w.shape) - 1))
    u, s, vh = torch.linalg.svd(w - wb, full_matrices=False)
    ss = s[:r].clamp_min(0.0).sqrt()
    ur, vr, qmax = u[:, :r] * ss.unsqueeze(0), vh[:r, :] * ss.unsqueeze(1), float((1 << (residual_bits - 1)) - 1)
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


def _fp4_nibble(q_in: torch.Tensor) -> torch.Tensor:
    av = q_in.abs()
    return ((q_in < 0).to(torch.uint8) << 3) | ((av > 0.25).to(torch.uint8) + (av >= 0.75).to(torch.uint8) + (av > 1.25).to(torch.uint8) + (av >= 1.75).to(torch.uint8) + (av > 2.5).to(torch.uint8) + (av >= 3.5).to(torch.uint8) + (av > 5.0).to(torch.uint8))


def quantize_nvfp4_2d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] (K % 16 == 0) weight -> (w_data[N, K//2] u8, w_scale[N, K//16] u8 E4M3, w_meta[1] f32)."""
    wf = w.detach().float().contiguous()
    n, k = wf.shape
    if k % 16 != 0:
        raise ValueError(f"NVFP4 requires K % 16 == 0, got {k}")
    rsc = max(float(wf.abs().amax().item()) / (6.0 * 448.0), 1e-12)
    blks = wf.reshape(n, k // 16, 16)
    sf_e4 = (blks.abs().amax(dim=-1) / (6.0 * rsc)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sf_v = sf_e4.float() * rsc
    return _pack_nib4(_fp4_nibble(blks * torch.where(sf_v > 0.0, 1.0 / sf_v, torch.zeros_like(sf_v)).unsqueeze(-1)), n, k // 2), sf_e4.view(torch.uint8).contiguous(), torch.tensor([rsc], dtype=torch.float32, device=w.device)


def quantize_nvfp4_ldlq_2d(weight: torch.Tensor, hessian_64: torch.Tensor, *, damp_frac: float = 0.15) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wf = weight.detach().to(torch.float32).contiguous()
    n, k = int(wf.shape[0]), int(wf.shape[1])
    if (k % 64) != 0:
        return quantize_nvfp4_2d(wf.to(torch.bfloat16))
    nb, rsc = k // 64, max(float(wf.abs().amax().item()) / (6.0 * 448.0), 1e-12)
    sf_e4 = (wf.reshape(n, k // 16, 16).abs().amax(dim=-1) / (6.0 * rsc)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sf_v = (sf_e4.float() * rsc).reshape(n, nb, 4)
    inv_sf, fb, lut = torch.where(sf_v > 0.0, 1.0 / sf_v, torch.zeros_like(sf_v)), _ldlq_fb(hessian_64, nb, damp_frac, wf.device), torch.tensor(_FP4_LUT, dtype=torch.float32, device=wf.device)
    work, nibs = wf.reshape(n, nb, 64).clone(), torch.empty((n, nb, 64), dtype=torch.uint8, device=wf.device)
    for j in range(64):
        sub, col = j >> 4, work[:, :, j]
        nibs[:, :, j] = nib = _fp4_nibble(col * inv_sf[:, :, sub])
        if j + 1 < 64:
            work[:, :, j + 1 :] -= (col - lut[nib.to(torch.int64)] * sf_v[:, :, sub]).unsqueeze(-1) * fb[:, j, j + 1 :].unsqueeze(0)
    return _pack_nib4(nibs, n, k // 2), sf_e4.view(torch.uint8).contiguous(), torch.tensor([rsc], dtype=torch.float32, device=wf.device)


def _fit_codec_expr_to_k(expr: CodecExpr, k: int) -> CodecExpr:
    k_i = int(k)
    if isinstance(expr, (DiagonalGauge, OrthoWrap)):
        return replace(expr, inner=_fit_codec_expr_to_k(expr.inner, k_i))
    if isinstance(expr, ResidualCode):
        return replace(expr, base=_fit_codec_expr_to_k(expr.base, k_i), k_total=k_i)
    if isinstance(expr, SubspaceSplitSum):
        return replace(expr, k_total=k_i, rank_r=min(int(expr.rank_r), max(1, k_i // 4)))
    if isinstance(expr, BlockSplitSum) and expr.strata and (tot := sum(s.width for s in expr.strata)) != k_i:
        rem, out = k_i, []
        for idx, st in enumerate(expr.strata):
            w = rem if idx == len(expr.strata) - 1 else min(rem, max(0, (int(round(st.width * k_i / max(1, tot))) // 64) * 64))
            rem -= w
            if w > 0:
                out.append(BlockStratum(st.name, w, st.codec))
        return BlockSplitSum(tuple(out), tuple(range(k_i)), k_i)
    return expr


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
    if desc.sparse_k <= 0:
        return out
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
            hdr_u8 = torch.zeros((16,), dtype=torch.uint8, device=wf.device)
            hdr_u8[:4].copy_(wg.to(torch.float32).reshape(1).view(torch.uint8))
        if sp_u8 is None:
            return wd, wsc, wg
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
        wb = ww.reshape(n, nb, 64)
        mn, mx = wb.amin(dim=-1), wb.amax(dim=-1)
        sc = ((mx - mn) / 15.0).clamp_min(1e-7)
        wd, wsc = _pack_nib4(torch.round((wb - mn.unsqueeze(-1)) / sc.unsqueeze(-1)).clamp(0, 15).to(torch.int64), n, nb * 32), torch.stack((sc.to(torch.float16), mn.to(torch.float16)), dim=-1).contiguous()
    elif desc.atom == AtomId.INT6_SYM:
        _, codes, sc = quantize_block64_ldlq(ww, eh, bits=6, per_row_scale=is_row)
        c = codes.clamp(0, 62).reshape(n, nb, 4, 8, 2).to(torch.int64)
        p = (c[..., 0] & 63) | ((c[..., 1] & 63) << 6)
        words = torch.stack((p[..., 0] | (p[..., 1] << 12) | ((p[..., 2] & 0xFF) << 24), (p[..., 2] >> 8) | (p[..., 3] << 4) | (p[..., 4] << 16) | ((p[..., 5] & 0xF) << 28), (p[..., 5] >> 4) | (p[..., 6] << 8) | (p[..., 7] << 20)), dim=-1)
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
    else:
        raise ValueError(f"Unsupported atom: {desc.atom.name}")
    parts = [p.reshape(-1) for p in (hdr_u8, sp_u8) if p is not None]
    wm = torch.ones((16,), dtype=torch.float32, device=wf.device) if not parts else (hdr_u8.view(torch.float32).contiguous() if (hdr_u8 is not None and sp_u8 is None and desc.lut_kind == LutKind.LUT16_F32) else torch.cat(parts, dim=0).contiguous())
    return wd, wsc, wm


def dequant_codec_descriptor(w_data: torch.Tensor, w_scale: torch.Tensor, w_meta: torch.Tensor, desc: CodecDescriptor, n_out: int, k_in: int) -> torch.Tensor:
    dev, nb, sc_sh = w_data.device, k_in // 64, (n_out, 1, 1) if desc.scale_fmt == ScaleFmt.PER_ROW_FP32 else (n_out, k_in // 64, 1)
    if desc.atom in (AtomId.BF16, AtomId.FP16, AtomId.FP32):
        wb = w_data.view(torch.float32 if desc.atom == AtomId.FP32 else torch.bfloat16).to(torch.float32).reshape(n_out, k_in)
    elif desc.atom == AtomId.FP4_E2M1:
        gs = float(w_meta.contiguous().view(torch.uint8).reshape(-1)[:4].view(torch.float32).item()) if desc.lut_kind == LutKind.NVFP4_GSCALE else 1.0
        wb = (torch.tensor(_FP4_LUT, dtype=torch.float32, device=dev)[_unpack_nib4(w_data, n_out, k_in // 16, 16)] * w_scale.contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(n_out, k_in // 16, 1) * gs).reshape(n_out, k_in)
    elif desc.atom == AtomId.FP8_E4M3:
        wb = (w_data.contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(n_out, k_in // 32, 32) * torch.pow(2.0, (w_scale.to(torch.int32) - 127).float()).unsqueeze(-1)).reshape(n_out, k_in)
    elif desc.atom == AtomId.LUT4_16:
        wb = (w_meta.contiguous().view(torch.uint8).reshape(-1)[:64].view(torch.float32)[_unpack_nib4(w_data, n_out, nb, 64)] * w_scale.to(torch.float32).reshape(n_out, nb, 1)).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT4_SYM:
        wb = ((_unpack_nib4(w_data, n_out, nb, 64) - 8).float() * w_scale.to(torch.float32).reshape(sc_sh)).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT4_ASYM_ZP:
        s2 = w_scale.to(torch.float32).reshape(n_out, nb, 2)
        wb = (_unpack_nib4(w_data, n_out, nb, 64).float() * s2[..., 0:1] + s2[..., 1:2]).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT6_SYM:
        r = w_data.reshape(n_out, nb, 4, 3, 4).to(torch.int64)
        w = r[..., 0] | (r[..., 1] << 8) | (r[..., 2] << 16) | (r[..., 3] << 24)
        w0, w1, w2 = w[..., 0], w[..., 1], w[..., 2]
        vs = (w0 & 63, (w0 >> 6) & 63, (w0 >> 12) & 63, (w0 >> 18) & 63, (w0 >> 24) & 63, ((w0 >> 30) & 3) | ((w1 & 15) << 2), (w1 >> 4) & 63, (w1 >> 10) & 63, (w1 >> 16) & 63, (w1 >> 22) & 63, ((w1 >> 28) & 15) | ((w2 & 3) << 4), (w2 >> 2) & 63, (w2 >> 8) & 63, (w2 >> 14) & 63, (w2 >> 20) & 63, (w2 >> 26) & 63)
        wb = ((torch.stack(vs, dim=-1).reshape(n_out, nb, 64) - 31).float() * w_scale.to(torch.float32).reshape(sc_sh)).reshape(n_out, k_in)
    elif desc.atom == AtomId.INT8_SYM:
        wb = (w_data.contiguous().view(torch.int8).float().reshape(n_out, nb, 64) * w_scale.to(torch.float32).reshape(sc_sh)).reshape(n_out, k_in)
    elif desc.atom == AtomId.STREAM_LUT_I8:
        lut, b = w_meta.contiguous().view(torch.uint8).reshape(-1)[:4].view(torch.int8).float(), w_data.reshape(n_out, nb, 16).to(torch.int64)
        wb = (lut[torch.stack((b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3), dim=-1).reshape(n_out, nb, 64)] * w_scale.to(torch.float32).reshape(n_out, 1, 1)).reshape(n_out, k_in)
    else:
        raise ValueError(f"Unsupported atom: {desc.atom.name}")
    if desc.sparse_k > 0:
        wb = (wb.reshape(n_out, nb, 64) + _unpack_sparse_blk64(w_meta, desc, n_out, nb, dev)).reshape(n_out, k_in)
    return fwht64_antithetic_torch(wb, depth_idx=int(desc.walsh_row) & 63, inverse=True) if desc.basis in (BasisKind.FWHT64, BasisKind.RHT64) else wb


def pack_wcodec_2d(
    weight: torch.Tensor, codec: CodecExpr | CodecDescriptor | int, *, depth_idx: int = 0,
    hessian_64: torch.Tensor | None = None, use_ldlq: bool = True, codebook: Sequence[float] = LLOYD_MAX_G16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(codec, CodecDescriptor):
        desc = codec
    elif isinstance(codec, int):
        if codec & ca.CODEC_DESC_MAGIC:
            desc = CodecDescriptor.unpack_u32(codec)
        else:
            raise ValueError(f"pack_wcodec_2d requires a CodecExpr or packed CodecDescriptor, got raw int {codec}")
    else:
        desc_opt = ca.lower_expr_to_descriptor(codec)
        if desc_opt is None:
            raise ValueError(f"CodecExpr {codec.label()!r} is composite; use pack_codec_expr()")
        desc = replace(desc_opt, walsh_row=int(depth_idx) & 0x3F) if (depth_idx and desc_opt.basis == BasisKind.FWHT64) else desc_opt
    return pack_codec_descriptor(weight, desc, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)


@dataclass
class PackedCodecTree:
    kind: str
    expr: CodecExpr
    n_out: int
    k_in: int
    desc: CodecDescriptor | None = None
    w_data: torch.Tensor | None = None
    w_scale: torch.Tensor | None = None
    w_meta: torch.Tensor | None = None
    base_tree: PackedCodecTree | None = None
    res_tree: PackedCodecTree | None = None
    u_res: torch.Tensor | None = None
    v_res: torch.Tensor | None = None
    mmse_gain: float = 1.0
    perm: torch.Tensor | None = None
    strata: tuple[tuple[str, int, PackedCodecTree], ...] = ()
    realized_rounding: str = "rtn"


def pack_codec_expr(weight: torch.Tensor, expr: CodecExpr, *, hessian_64: torch.Tensor | None = None, use_ldlq: bool = True, codebook: Sequence[float] = LLOYD_MAX_G16) -> PackedCodecTree:
    wf = weight.detach().to(torch.float32).contiguous()
    n, k = int(wf.shape[0]), int(wf.shape[1])
    if (desc := ca.lower_expr_to_descriptor(expr)) is not None:
        wd, ws, wm = pack_codec_descriptor(wf, desc, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)
        return PackedCodecTree("descriptor", expr, n, k, desc, wd, ws, wm, realized_rounding="ldlq" if (use_ldlq and hessian_64 is not None and desc.atom in _LDLQ_ATOMS and (k % 64) == 0) else "rtn")
    cur = expr.unwrap_transforms().core
    if isinstance(cur, BlockSplitSum):
        perm = torch.tensor(list(cur.perm_indices), dtype=torch.int64, device=wf.device) if (cur.perm_indices and len(cur.perm_indices) == k) else torch.arange(k, dtype=torch.int64, device=wf.device)
        wp, cur_k, sts = wf[:, perm].contiguous(), 0, []
        for st in cur.strata:
            if st.width > 0:
                sts.append((st.name, st.width, pack_codec_expr(wp[:, cur_k : cur_k + st.width].contiguous(), st.codec, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)))
                cur_k += st.width
        return PackedCodecTree("block_split", expr, n, k, perm=perm, strata=tuple(sts))
    if isinstance(cur, ResidualCode):
        bt = pack_codec_expr(wf, cur.base, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook)
        wb = dequant_codec_tree(bt)
        if cur.rank_r > 0:
            ri = pack_residual_svd_mmse(wf, wb, int(cur.rank_r), mmse_gauge=bool(cur.mmse_gauge))
            return PackedCodecTree("residual", expr, n, k, base_tree=bt, u_res=(ri["u_int"].float() * ri["u_scale"].unsqueeze(0)).to(torch.bfloat16).contiguous(), v_res=(ri["v_int"].float() * ri["v_scale"].unsqueeze(1)).to(torch.bfloat16).contiguous(), mmse_gain=float(ri["mmse_gain"]))  # type: ignore[union-attr]
        return PackedCodecTree("residual", expr, n, k, base_tree=bt, res_tree=pack_codec_expr(wf - wb, cur.residual, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook))
    if isinstance(cur, SubspaceSplitSum):
        r = max(1, min(int(cur.rank_r), n, k))
        us, ss, vhs = torch.linalg.svd(wf, full_matrices=False)
        ur, vr = (us[:, :r] * ss[:r].unsqueeze(0)).to(torch.bfloat16).contiguous(), vhs[:r, :].to(torch.bfloat16).contiguous()
        return PackedCodecTree("subspace", expr, n, k, base_tree=pack_codec_expr(wf - ur.float() @ vr.float(), cur.complement, hessian_64=hessian_64, use_ldlq=use_ldlq, codebook=codebook), u_res=ur, v_res=vr)
    raise ValueError(f"Unsupported CodecExpr: {type(expr).__name__}")


def dequant_codec_tree(tree: PackedCodecTree) -> torch.Tensor:
    if tree.kind == "descriptor":
        assert tree.desc and tree.w_data is not None and tree.w_scale is not None and tree.w_meta is not None
        return dequant_codec_descriptor(tree.w_data, tree.w_scale, tree.w_meta, tree.desc, tree.n_out, tree.k_in)
    if tree.kind == "block_split":
        assert tree.perm is not None
        wp = torch.cat([dequant_codec_tree(st) for _, _, st in tree.strata], dim=1)
        out = torch.empty_like(wp)
        out[:, tree.perm] = wp
        return out
    if tree.kind in ("residual", "subspace"):
        assert tree.base_tree is not None
        wb = dequant_codec_tree(tree.base_tree)
        return (wb + tree.u_res.float() @ tree.v_res.float()) * float(tree.mmse_gain) if (tree.u_res is not None and tree.v_res is not None) else wb + dequant_codec_tree(tree.res_tree)  # type: ignore[arg-type]
    raise ValueError(f"Unknown PackedCodecTree kind: {tree.kind}")


def extract_codec_pack_spec(expr: CodecExpr, *, has_hessian: bool | None = None) -> dict[str, Any]:
    use_diag, alpha, depth_idx, use_ldlq = False, 0.5, 0, False

    def _scan(nd: Any) -> None:
        nonlocal use_diag, alpha, depth_idx, use_ldlq
        if isinstance(nd, DiagonalGauge):
            use_diag, alpha = True, float(nd.alpha)
            _scan(nd.inner)
        elif isinstance(nd, OrthoWrap):
            if (dr := ca.recover_walsh_row64(int(nd.basis.rad_sign_mask) ^ int(RAD_FWHT64_BASIS.rad_sign_mask))) is not None:
                depth_idx = dr
            _scan(nd.inner)
        elif isinstance(nd, SparseOutlierSplit):
            _scan(nd.bulk)
            _scan(nd.outlier)
        elif isinstance(nd, ResidualCode):
            _scan(nd.base)
            _scan(nd.residual)
        elif isinstance(nd, RecurrentCarryCodec):
            _scan(nd.base)
            _scan(nd.carry)
        elif isinstance(nd, SubspaceSplitSum):
            _scan(nd.subspace)
            _scan(nd.complement)
        elif isinstance(nd, CodecAtom) and nd.rounding == RoundingMode.LDLQ_HESSIAN:
            use_ldlq = True
        elif isinstance(nd, BlockSplitSum):
            for st in nd.strata:
                _scan(st.codec)

    _scan(expr)
    eff_l = use_ldlq if has_hessian is None else (use_ldlq and bool(has_hessian))
    base_kw = {"use_ldlq": eff_l, "realized_rounding": "ldlq" if eff_l else "rtn", "use_diagonal_gauge": use_diag, "gauge_alpha": alpha, "rank_r": 0, "mmse_gauge": False}
    if (d := ca.lower_expr_to_descriptor(expr)) is not None:
        return {"kind": "wcodec", "expr": expr, "codec_desc": d, "base_expr": expr, "codec_label": expr.label(), "depth_idx": d.walsh_row, **base_kw}
    cur = expr.unwrap_transforms().core
    if isinstance(cur, BlockSplitSum):
        s0 = ca.lower_expr_to_descriptor(cur.strata[0].codec) if cur.strata else None
        return {"kind": "block_split", "expr": cur, "codec_desc": s0, "base_expr": cur.strata[0].codec if cur.strata else cur, "codec_label": cur.label(), "depth_idx": depth_idx, **base_kw}
    if isinstance(cur, RecurrentCarryCodec):
        bd = ca.lower_expr_to_descriptor(cur.base)
        cd = ca.lower_expr_to_descriptor(cur.carry)
        return {"kind": "recurrent_carry", "expr": cur, "codec_desc": bd, "carry_desc": cd, "base_expr": cur.base, "carry_expr": cur.carry, "codec_label": cur.label(), "depth_idx": bd.walsh_row if bd else depth_idx, **base_kw}
    if isinstance(cur, (ResidualCode, SubspaceSplitSum)):
        base_sub = cur.base if isinstance(cur, ResidualCode) else cur.complement
        res_sub = cur.residual if isinstance(cur, ResidualCode) else cur.subspace
        bd = ca.lower_expr_to_descriptor(base_sub)
        rd = ca.lower_expr_to_descriptor(res_sub)
        return {"kind": "residual", "expr": cur, "codec_desc": bd, "residual_desc": rd, "base_expr": base_sub, "residual_expr": res_sub, "codec_label": cur.label(), "depth_idx": bd.walsh_row if bd else depth_idx, **{**base_kw, "rank_r": int(cur.rank_r) or 16, "mmse_gauge": bool(getattr(cur, "mmse_gauge", True))}}
    return {"kind": "wcodec", "expr": cur, "codec_desc": ca.lower_expr_to_descriptor(cur), "base_expr": cur, "codec_label": cur.label(), "depth_idx": depth_idx, **base_kw}


# ============================================================================
# 3. Dual-Price Fixed-Point RD Solver (AlgIR -> CodedIR)
# ============================================================================


def _codec_expr_allowed(expr: CodecExpr, *, allow_ldlq: bool, allow_lut_atoms: bool) -> bool:
    if isinstance(expr, CodecAtom):
        if not allow_ldlq and expr.rounding == RoundingMode.LDLQ_HESSIAN:
            return False
        if not allow_lut_atoms and expr.kind in (AtomKind.LUT4_16, AtomKind.STREAM_LUT_I8, AtomKind.RVQ_27B):
            return False
        return True
    if isinstance(expr, StreamLutCode):
        return bool(allow_lut_atoms)
    if isinstance(expr, WireCodecExpr):
        return _codec_expr_allowed(expr.payload, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
    if isinstance(expr, (OrthoWrap, DiagonalGauge)):
        return _codec_expr_allowed(expr.inner, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
    if isinstance(expr, SparseOutlierSplit):
        return (
            _codec_expr_allowed(expr.outlier, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
            and _codec_expr_allowed(expr.bulk, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
        )
    if isinstance(expr, ResidualCode):
        return (
            _codec_expr_allowed(expr.base, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
            and _codec_expr_allowed(expr.residual, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
        )
    if isinstance(expr, BlockSplitSum):
        return all(_codec_expr_allowed(st.codec, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms) for st in expr.strata)
    if isinstance(expr, SubspaceSplitSum):
        return (
            _codec_expr_allowed(expr.subspace, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
            and _codec_expr_allowed(expr.complement, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
        )
    if isinstance(expr, RecurrentCarryCodec):
        return (
            _codec_expr_allowed(expr.base, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
            and _codec_expr_allowed(expr.carry, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
        )
    if isinstance(expr, KVCacheCodec):
        return (
            _codec_expr_allowed(expr.hot, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
            and _codec_expr_allowed(expr.cold, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)
        )


def _resolve_link_capability(
    *, link_gbs: float | None = None, link_latency_us: float | None = None,
    cluster: ClusterGraph | None = None, fabric: Any = None, transport_profile: TransportProfile | None = None,
    node_arch: NodeArch | None = None, dma_caps: DmaDriverCaps | None = None,
    require_bw: bool = True, caller: str = "codec_optimizer",
) -> tuple[float, float]:
    caps = dma_caps or (
        DmaDriverCaps.from_transport_profile(transport_profile) if transport_profile is not None
        else (getattr(fabric, "dma_caps", None) if fabric is not None else None) or DmaDriverCaps.from_live_mesh0()
    )
    bw: float | None = float(link_gbs) if (link_gbs is not None and float(link_gbs) > 0.0) else None
    lat: float | None = float(link_latency_us) if link_latency_us is not None else None
    if transport_profile is not None:
        bw = bw if bw is not None else (float(transport_profile.rate_gbs) if float(transport_profile.rate_gbs) > 0.0 else None)
        lat = lat if lat is not None else float(transport_profile.eff_hop_alpha_us)
    if cluster is not None and cluster.world_size > 1:
        bw = bw if bw is not None else (float(cluster.topology.bottleneck_rate_gbs(cluster.node_ids)) if cluster.topology.links else None)
        lat = lat if lat is not None else max(float(cluster.subgroup_diameter_us(cluster.node_ids)), float(caps.hop_alpha_us))
    if fabric is not None and (bw is None or lat is None) and (links := getattr(fabric, "links", None)):
        active = [lk for lk in links if not getattr(lk, "is_intra_node", False)] or list(links)
        bws = [float(lk.effective_bw_gbs()) if callable(getattr(lk, "effective_bw_gbs", None)) else float(getattr(lk, "rate_gbs", getattr(lk, "bandwidth_gbs", 0.0))) for lk in active]
        lats = [float(getattr(lk, "latency_us", 0.0)) for lk in active if float(getattr(lk, "latency_us", 0.0)) > 0.0]
        bw = bw if bw is not None else min((b for b in bws if b > 0.0), default=None)
        lat = lat if lat is not None else (max(max(lats), float(caps.hop_alpha_us)) if lats else None)
    if bw is None and node_arch is not None and node_arch.inter_die_links and math.isfinite(node_arch.inter_die_bw_gbs) and node_arch.inter_die_bw_gbs > 0.0:
        bw = float(node_arch.inter_die_bw_gbs)
        lat = lat if lat is not None else max(float(lk.latency_us) for lk in node_arch.inter_die_links)
    if bw is None or lat is None:
        from .bisim_rewrites import _probe_live_mesh0_fabric_stats
        lbw, llat, _ = _probe_live_mesh0_fabric_stats()
        bw = bw if bw is not None else lbw
        lat = lat if lat is not None else (max(llat, float(caps.hop_alpha_us)) if llat is not None else None)
    eff_lat = float(caps.hop_alpha_us) if lat is None else lat
    if bw is None:
        if require_bw:
            raise ValueError(f"{caller} requires cluster, fabric, transport_profile, link_gbs, or live /mesh0")
        bw = 0.0
    return bw, eff_lat


def _asap_alap(n: int, preds: dict[int, set[int]], succs: dict[int, set[int]], dur: dict[int, float]) -> tuple[float, dict[int, float], dict[int, float]]:
    ef: dict[int, float] = {}
    lf: dict[int, float] = {}
    ls: dict[int, float] = {}
    for i in range(n):
        ef[i] = max((ef[p] for p in preds[i]), default=0.0) + dur[i]
    makespan = max(ef.values(), default=0.0)
    for i in range(n - 1, -1, -1):
        lf[i] = min((ls[s] for s in succs[i]), default=makespan)
        ls[i] = lf[i] - dur[i]
    return makespan, ef, lf


def extract_edge_timing_duals(
    alg_ir: Any, edge_durations_us: Mapping[str, float], edge_bytes: Mapping[str, float], *,
    dram_bw_gbs: float | None = None, link_gbs: float | None = None, link_latency_us: float | None = None,
    cluster: ClusterGraph | None = None, node_arch: NodeArch | None = None, fabric: Any = None,
    transport_profile: TransportProfile | None = None, dma_caps: DmaDriverCaps | None = None,
) -> tuple[float, dict[str, EdgeTimingDual]]:
    """Exact ASAP/ALAP critical-path makespan and per-edge shadow-price duals for ``AlgIR``."""
    nodes = list(alg_ir.nodes)
    if not nodes:
        return 0.0, {}
    eff_dram = float(dram_bw_gbs) if dram_bw_gbs is not None else (
        float(node_arch.total_dram_bw_gbs) * float(node_arch.mem_bw_efficiency) if node_arch is not None else (
            min(float(a.total_dram_bw_gbs) * float(a.mem_bw_efficiency) for _, a in cluster.nodes) if (cluster is not None and cluster.nodes) else (
                min((float(a.total_dram_bw_gbs) * float(a.mem_bw_efficiency) for a in getattr(fabric, "node_arches", {}).values()), default=0.0) if fabric is not None else 0.0
            )
        )
    )
    if eff_dram <= 0.0:
        raise ValueError("extract_edge_timing_duals requires dram_bw_gbs, node_arch, cluster, or fabric with node_arches")
    eff_link, eff_lat = _resolve_link_capability(
        link_gbs=link_gbs, link_latency_us=link_latency_us, cluster=cluster, fabric=fabric,
        transport_profile=transport_profile, node_arch=node_arch, dma_caps=dma_caps,
        require_bw=any(isinstance(nd, AlgCrossingNode) for nd in nodes), caller="extract_edge_timing_duals",
    )
    prod_of: dict[str, int] = {}
    preds: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    succs: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    node_edges: dict[int, list[str]] = {}
    is_comm: dict[int, bool] = {}
    for i, nd in enumerate(nodes):
        if isinstance(nd, AlgContractNode):
            ins: Sequence[str] = (nd.lhs, nd.rhs)
            out, node_edges[i], is_comm[i] = nd.out, [nd.rhs, nd.lhs, nd.out], False
        elif isinstance(nd, AlgOnlineMonoidNode):
            ins, out, node_edges[i], is_comm[i] = nd.inputs, nd.out, [*nd.inputs, nd.out], False
        elif isinstance(nd, AlgCrossingNode):
            ins, out, node_edges[i], is_comm[i] = (nd.src,), nd.dst, [nd.node_id, nd.src, nd.dst], True
        else:
            ins, out, node_edges[i], is_comm[i] = (), "", [], False
        for nm in ins:
            if nm in prod_of:
                preds[i].add(prod_of[nm])
                succs[prod_of[nm]].add(i)
        if out:
            prod_of[out] = i
    dur = {i: max(0.0, max((float(edge_durations_us.get(eid, 0.0)) for eid in (nd.node_id, *node_edges[i])), default=0.0)) for i, nd in enumerate(nodes)}
    makespan, ef, lf = _asap_alap(len(nodes), preds, succs, dur)
    duals: dict[str, EdgeTimingDual] = {}
    dram_sp, wire_sp = 1e6 / max(eff_dram * 1e9, 1.0), 1e6 / max(eff_link * 1e9, 1.0)
    for i, nd in enumerate(nodes):
        nslack, comm = max(0.0, lf[i] - ef[i]), is_comm[i]
        unit: tuple[str, ...] = ("tb5_dma",) if comm else ("dram", "nax_i8")
        base_sp = wire_sp if comm else dram_sp
        for eid in (nd.node_id, *node_edges[i]):
            if not eid:
                continue
            ed, eb = float(edge_durations_us.get(eid, 0.0)), float(edge_bytes.get(eid, 0.0))
            tslack = nslack + max(0.0, dur[i] - ed)
            crit = tslack <= 1e-6 and dur[i] > 0.0
            sp = (max(ed / eb, base_sp) if eb > 0.0 else base_sp) if crit else 0.0
            prev = duals.get(eid)
            if prev is None or (crit and not prev.is_critical) or sp > prev.shadow_price_us_per_byte:
                duals[eid] = EdgeTimingDual(eid, sp, tslack, unit, eff_link if comm else 0.0, eff_lat if comm else 0.0, crit)
    return makespan, duals


def solve_representations(
    alg_ir: Any, target: str | NodeArch = M5_ULTRA_NODE, *, max_total_kl: float | None = None,
    timing_duals: Mapping[str, Any] | None = None, temperature: float = 0.7, max_fixed_point_iters: int = 3,
    link_gbs: float = 10.0, link_latency_us: float = 1.5, allow_ldlq: bool = True, allow_lut_atoms: bool = True,
    cluster: ClusterGraph | None = None, dma_caps: DmaDriverCaps | None = None, src_rank: Any = 0,
) -> Any:
    from .magnitude_ir import CodedIR, EdgeRepresentation, _mint_coded_ir

    node, depth_L, sup_duals = ca.resolve_target_node(target), max(1, len(alg_ir.nodes)), {**alg_ir.timing_duals, **(timing_duals or {})}
    eff_bw = max(node.total_dram_bw_gbs * node.mem_bw_efficiency * 1e9, 1.0)
    emeta: dict[str, dict[str, Any]] = {
        vid: {"domain": mv.domain, "m": int(mv.shape[0]) if len(mv.shape) >= 2 else 1, "n": int(mv.shape[-2]) if len(mv.shape) >= 2 else max(1, mv.numel // max(1, int(mv.shape[-1]) if mv.shape else 64)), "k": int(mv.shape[-1]) if mv.shape else 64, "numel": mv.numel, "layer_idx": 0, "is_zero": mv.is_measure_zero, "moments": mv.moments, "contract": mv.distortion_contract, "sensitivity": mv.sensitivity}
        for vid, mv in alg_ir.values.items()
    }
    produced_eids: set[str] = set()
    for nd in alg_ir.nodes:
        if isinstance(nd, (AlgContractNode, AlgOnlineMonoidNode)):
            produced_eids.add(nd.out)
        elif isinstance(nd, AlgCrossingNode):
            produced_eids.add(nd.dst)
    for nd in alg_ir.nodes:
        if isinstance(nd, AlgContractNode):
            for role, eid, dom in (("weight", nd.rhs, DataDomain.WEIGHT), ("act", nd.lhs, DataDomain.RESIDUAL_ACT)):
                m = emeta.setdefault(eid, {"domain": dom, "numel": (nd.n * nd.k) if role == "weight" else (nd.m * nd.k), "is_zero": False, "moments": TensorMoments(), "contract": nd.distortion_contract, "sensitivity": nd.sensitivity})
                m.update(m=nd.m, n=nd.n, k=nd.k, layer_idx=nd.layer_idx, contract=m["contract"] or nd.distortion_contract)
                if role == "weight" and eid not in produced_eids and (
                    eid not in alg_ir.values or alg_ir.values[eid].domain == DataDomain.WEIGHT
                ):
                    m["domain"] = DataDomain.WEIGHT
            emeta.setdefault(nd.out, {"domain": DataDomain.RESIDUAL_ACT, "m": nd.m, "n": nd.n, "k": nd.n, "numel": nd.m * nd.n, "layer_idx": nd.layer_idx, "is_zero": False, "moments": TensorMoments(), "contract": nd.distortion_contract, "sensitivity": nd.sensitivity})
        elif isinstance(nd, AlgCrossingNode):
            sm = emeta.get(nd.src, {})
            emeta[nd.node_id] = {"domain": DataDomain.WIRE_COMM, "m": 1, "n": nd.num_elems, "k": 64, "numel": nd.num_elems, "layer_idx": nd.layer_idx, "is_zero": bool(sm.get("is_zero", False)), "moments": sm.get("moments", TensorMoments()), "contract": nd.distortion_contract or sm.get("contract"), "sensitivity": float(sm.get("sensitivity", 1.0))}

    def _pool(meta: dict[str, Any], dual: Any) -> list[tuple[CodecExpr, float, float, float, float, HwOperand]]:
        dom, di = meta["domain"], int(meta["layer_idx"]) & 63
        bas, mv, nv, kv = ca.antithetic_fwht64_basis(di) if di > 0 else RAD_FWHT64_BASIS, max(1, int(meta["m"])), max(1, int(meta["n"])), max(64, int(meta["k"]))
        lg, ll = (dual.link_gbs if (dual and dual.link_gbs > 0.0) else link_gbs), (dual.link_latency_us if (dual and dual.link_latency_us > 0.0) else link_latency_us)
        exs: list[CodecExpr]
        if dom == DataDomain.WIRE_COMM:
            w_sel = ca.select_wire_codec_expr(max(128, int(meta["numel"]) * 2), lg, ll, node=node, tensor_moments=meta["moments"])
            exs = [w_sel, *(
                WireCodecExpr(lv, link_gbs=lg, latency_us=ll)
                for lv in (
                    OrthoWrap(bas, SparseOutlierSplit(2, 64, ca.ATOM_WIRE_BF16, ca.ATOM_INT4)),
                    ca.ATOM_FP4_E2M1, OrthoWrap(bas, ca.ATOM_INT4), OrthoWrap(bas, ca.ATOM_INT6),
                    OrthoWrap(bas, ca.ATOM_INT8), ca.ATOM_WIRE_BF16,
                )
            )]
        elif dom == DataDomain.WEIGHT:
            fr = ca.synthesize_codec_frontier(node, tensor_moments=meta["moments"], max_bulk_bpe=4.5, allow_high_prec_fallback=True, depth_L=depth_L, temperature=temperature, m=mv, n=nv, k=kv)
            exs = [ca.make_default_minimal_weight_codec(kv, depth_idx=di)] + [pt.expr for pt in fr]
            if allow_ldlq:
                exs.extend([
                    OrthoWrap(bas, ca.ATOM_INT4.with_rounding(RoundingMode.LDLQ_HESSIAN)),
                    ca.ATOM_FP4_E2M1.with_rounding(RoundingMode.LDLQ_HESSIAN),
                    OrthoWrap(bas, ca.ATOM_INT6.with_rounding(RoundingMode.LDLQ_HESSIAN)),
                    OrthoWrap(bas, ca.ATOM_INT8.with_rounding(RoundingMode.LDLQ_HESSIAN)),
                ])
                if allow_lut_atoms:
                    exs.append(OrthoWrap(bas, ca.ATOM_LUT4_16.with_rounding(RoundingMode.LDLQ_HESSIAN)))
        else:
            fr = ca.synthesize_codec_frontier(node, tensor_moments=meta["moments"], max_bulk_bpe=4.5, allow_high_prec_fallback=True, depth_L=depth_L, temperature=temperature, m=mv, n=nv, k=kv)
            exs = [ca.make_default_minimal_act_codec(kv, depth_idx=di)] + [pt.expr for pt in fr] + [ca.ATOM_WIRE_BF16]
        exs = [ex for ex in exs if _codec_expr_allowed(ex, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms)]
        if not exs:
            exs = [WireCodecExpr(ca.ATOM_WIRE_BF16, link_gbs=lg, latency_us=ll)] if dom == DataDomain.WIRE_COMM else [OrthoWrap(bas, ca.ATOM_INT4), OrthoWrap(bas, ca.ATOM_INT8), ca.ATOM_WIRE_BF16]
        out: list[tuple[CodecExpr, float, float, float, float, HwOperand]] = []
        seen_lbls: set[str] = set()
        for ex in exs:
            lbl = ex.label()
            if lbl in seen_lbls:
                continue
            seen_lbls.add(lbl)
            bpe, snr, kl, tus = ca.evaluate_codec_expr(ex, tensor_moments=meta["moments"], m=mv, n=nv, k=kv, node_arch=node, depth_L=depth_L, temperature=temperature)
            eb = float(meta["numel"]) * (bpe / 8.0)
            tus = (ll + (eb / max(lg * 1e9, 1.0)) * 1e6) if dom == DataDomain.WIRE_COMM else ((eb / eff_bw) * 1e6 if dom != DataDomain.WEIGHT else tus)
            ec = ca.best_hw_operand_for_codec(ex, node)
            out.append((ex, bpe, snr, kl * float(meta["sensitivity"]), tus, ec))
        return sorted(out, key=lambda r: (r[1], r[4], r[3]))

    reps: dict[str, EdgeRepresentation] = {}
    edge_us, edge_bytes = {}, {}
    default_op = HwOperand.I8 if node.supports_mma(HwOperand.I8) else HwOperand.BF16
    for eid, meta in emeta.items():
        if meta["is_zero"]:
            reps[eid] = EdgeRepresentation(eid, ca.ATOM_ZERO, default_op, 0.0, 0.0, 0.0, 140.0, used_honest_default=False, is_measure_zero=True)
        elif meta["contract"] is None and max_total_kl is None:
            di, kv = int(meta["layer_idx"]) & 63, max(64, int(meta["k"]))
            bas = ca.antithetic_fwht64_basis(di) if di > 0 else RAD_FWHT64_BASIS
            ex = ca.make_default_minimal_weight_codec(kv, depth_idx=di) if meta["domain"] == DataDomain.WEIGHT else (WireCodecExpr(ca.make_default_minimal_act_codec(kv, depth_idx=di), link_gbs=link_gbs, latency_us=link_latency_us) if meta["domain"] == DataDomain.WIRE_COMM else ca.make_default_minimal_act_codec(kv, depth_idx=di))
            if not _codec_expr_allowed(ex, allow_ldlq=allow_ldlq, allow_lut_atoms=allow_lut_atoms):
                if meta["domain"] == DataDomain.WEIGHT:
                    ex = OrthoWrap(bas, SparseOutlierSplit(2, 64, ca.ATOM_INT8, ca.ATOM_INT4))
                elif meta["domain"] == DataDomain.WIRE_COMM:
                    ex = WireCodecExpr(OrthoWrap(bas, ca.ATOM_INT6), link_gbs=link_gbs, latency_us=link_latency_us)
                else:
                    ex = OrthoWrap(bas, ca.ATOM_INT8)
            bpe, snr, kl, tus = ca.evaluate_codec_expr(ex, tensor_moments=meta["moments"], m=max(1, int(meta["m"])), n=max(1, int(meta["n"])), k=kv, node_arch=node, depth_L=depth_L, temperature=temperature)
            eb = float(meta["numel"]) * (bpe / 8.0)
            tus = (link_latency_us + (eb / max(link_gbs * 1e9, 1.0)) * 1e6) if meta["domain"] == DataDomain.WIRE_COMM else ((eb / eff_bw) * 1e6 if meta["domain"] != DataDomain.WEIGHT else tus)
            reps[eid] = EdgeRepresentation(eid, ex, ca.best_hw_operand_for_codec(ex, node), bpe, tus, kl * float(meta["sensitivity"]), snr, used_honest_default=True, is_measure_zero=False)
        else:
            pool, c = _pool(meta, sup_duals.get(eid)), meta["contract"]
            ex, bpe, snr, kl, tus, ec = next((r for r in pool if c is None or (r[3] <= c.max_kl and r[2] >= c.min_snr_db)), pool[-1])
            reps[eid] = EdgeRepresentation(eid, ex, ec, bpe, tus, kl, snr, used_honest_default=False, is_measure_zero=False)
        edge_us[eid], edge_bytes[eid] = reps[eid].predicted_us, float(meta["numel"]) * (reps[eid].effective_bpe / 8.0)

    eff_dma = dma_caps or DmaDriverCaps.default_mesh0()
    iters = 0
    for it in range(max(1, int(max_fixed_point_iters))):
        iters = it + 1
        _, duals = extract_edge_timing_duals(
            alg_ir, edge_us, edge_bytes,
            dram_bw_gbs=node.total_dram_bw_gbs * node.mem_bw_efficiency,
            link_gbs=link_gbs, link_latency_us=link_latency_us,
            cluster=cluster, node_arch=node, dma_caps=eff_dma,
        )
        duals = dict(sup_duals) if (not duals and sup_duals) else ({**duals, **(timing_duals or {})} if it == 0 else duals)
        changed, slack_kl, crits = False, 0.0, []
        for eid, meta in emeta.items():
            rep = reps[eid]
            if rep.is_measure_zero or rep.used_honest_default:
                continue
            d = duals.get(eid)
            if d and not d.is_critical and d.slack_us > 1e-6:
                pool = _pool(meta, d)
                ex, bpe, snr, kl, tus, ec = min([r for r in pool if r[4] <= rep.predicted_us + d.slack_us + 1e-6] or [pool[0]], key=lambda r: (r[3], -r[2], r[4]))
                changed, reps[eid] = changed or (ex != rep.codec), EdgeRepresentation(eid, ex, ec, bpe, tus, kl, snr, 0.0, d.slack_us, False, False)
                edge_us[eid], edge_bytes[eid], slack_kl = tus, float(meta["numel"]) * (bpe / 8.0), slack_kl + kl
            else:
                crits.append(eid)
        if crits:
            cpools = {}
            for eid in crits:
                pool, c = _pool(emeta[eid], duals.get(eid)), emeta[eid]["contract"]
                cpools[eid] = sorted([r for r in pool if c is None or (r[3] <= c.max_kl and r[2] >= c.min_snr_db)] or [min(pool, key=lambda r: (r[3], r[4]))], key=lambda r: (r[4], r[3]))
            cidx = {e: 0 for e in crits}
            if max_total_kl is not None:
                rem, ckl = float(max_total_kl) - slack_kl, sum(cpools[e][0][3] for e in crits)
                while ckl > rem + 1e-12 and (best := max((((cpools[e][cidx[e]][3] - cpools[e][ni][3]) / max(cpools[e][ni][4] - cpools[e][cidx[e]][4], 1e-4), e, ni) for e in crits for ni in range(cidx[e] + 1, len(cpools[e])) if cpools[e][cidx[e]][3] - cpools[e][ni][3] > 1e-12), default=None)):
                    ckl -= cpools[best[1]][cidx[best[1]]][3] - cpools[best[1]][best[2]][3]
                    cidx[best[1]] = best[2]
            for eid in crits:
                ex, bpe, snr, kl, tus, ec = cpools[eid][cidx[eid]]
                d = duals.get(eid)
                changed, reps[eid] = changed or (ex != reps[eid].codec), EdgeRepresentation(eid, ex, ec, bpe, tus, kl, snr, d.shadow_price_us_per_byte if d else 0.0, 0.0, False, False)
                edge_us[eid], edge_bytes[eid] = tus, float(emeta[eid]["numel"]) * (bpe / 8.0)
        if not changed and it >= 1:
            break
    f_ms, f_duals = extract_edge_timing_duals(
        alg_ir, edge_us, edge_bytes,
        dram_bw_gbs=node.total_dram_bw_gbs * node.mem_bw_efficiency,
        link_gbs=link_gbs, link_latency_us=link_latency_us,
        cluster=cluster, node_arch=node, dma_caps=eff_dma,
    )
    if not f_duals and sup_duals:
        f_ms, f_duals = max(edge_us.values(), default=0.0), dict(sup_duals)
    for eid, rep in list(reps.items()):
        if (fd := f_duals.get(eid)) is not None:
            reps[eid] = replace(rep, shadow_price_us_per_byte=fd.shadow_price_us_per_byte, slack_us=fd.slack_us)
    from .solver_ledger import SCOPE_EXECUTION_BACKEND, SCOPE_LOWERING, SolverLedger, SolverProperty

    props: list[SolverProperty] = [
        SolverProperty("edge_representation", eid, rep, "codec_optimizer.solve_representations", SCOPE_LOWERING)
        for eid, rep in reps.items()
    ]
    if f_duals:
        props.append(SolverProperty("timing_duals", "graph", dict(f_duals), "codec_optimizer.solve_representations", SCOPE_LOWERING))
    props.append(SolverProperty("dma_caps", "graph", eff_dma, "codec_optimizer.solve_representations", SCOPE_EXECUTION_BACKEND))
    if cluster is not None:
        props.append(SolverProperty("cluster_placement", "graph", cluster, "codec_optimizer.solve_representations", SCOPE_LOWERING))
    ledger = SolverLedger.from_properties(props, origin="codec_optimizer.solve_representations")
    return _mint_coded_ir(
        alg_ir=alg_ir.with_timing_duals(f_duals) if f_duals else alg_ir,
        representations=reps, target_name=node.sku_id,
        total_kl=sum(r.analytical_kl for r in reps.values()),
        predicted_makespan_us=f_ms, fixed_point_iters=iters,
        solver_ledger=ledger,
    )


# ============================================================================
# 4. Factored Offline Weight Packer for SolvedTileGraph
# ============================================================================


@dataclass(frozen=True)
class PackedWeightEntry:
    edge_name: str
    state_dict_key: str
    shape: tuple[int, ...]
    num_elems: int
    codec_label: str
    exec_codomain: str
    basis: str
    fwht64_absorbed: bool
    raw_bytes: int
    packed_bytes: int
    aligned_bytes: int
    byte_offset: int
    tail_scale_offset_bytes: int | None
    align_bytes: int = EDGE_BUFFER_ALIGN_BYTES
    storage_dtype: str = "bf16"
    scale_count: int = 0
    stream_offsets: tuple[tuple[str, int, int], ...] = ()
    codec_expr: CodecExpr | None = None


@dataclass(frozen=True)
class PackedWeightBundle:
    node_sku: str
    packed_tensors: dict[str, Any]
    entries: dict[str, PackedWeightEntry]
    packed_bytes: int
    raw_bytes: int
    aligned_packed_bytes: int = 0
    fwht64_absorbed_edges: tuple[str, ...] = ()
    align_bytes: int = EDGE_BUFFER_ALIGN_BYTES

    @property
    def compression_ratio(self) -> float:
        return 1.0 if self.packed_bytes <= 0 else float(self.raw_bytes) / float(self.packed_bytes)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "node_sku": self.node_sku, "num_weights": len(self.entries), "raw_bytes": int(self.raw_bytes),
            "packed_bytes": int(self.packed_bytes), "aligned_packed_bytes": int(self.aligned_packed_bytes),
            "compression_ratio": round(self.compression_ratio, 4), "align_bytes": int(self.align_bytes),
            "fwht64_absorbed_edges": list(self.fwht64_absorbed_edges),
            "entries": {k: {f: list(e.shape) if f == "shape" else getattr(e, f) for f in ("state_dict_key", "shape", "num_elems", "codec_label", "exec_codomain", "basis", "fwht64_absorbed", "raw_bytes", "packed_bytes", "aligned_bytes", "byte_offset", "tail_scale_offset_bytes", "align_bytes", "storage_dtype", "scale_count")} for k, e in self.entries.items()},
        }


def _resolve_sd_key(edge_name: str, state_dict: Mapping[str, Any], key_map: Mapping[str, str] | None) -> str:
    if edge_name in state_dict:
        return edge_name
    if key_map and (m := key_map.get(edge_name)) in state_dict:
        return str(m)
    norm: dict[str, list[str]] = {}
    for k in state_dict:
        norm.setdefault(str(k).replace(".", "_"), []).append(str(k))
    for c in [edge_name, edge_name.replace(".", "_")] + [s for p in ("p_", "b_", "c_", "l__self___") if edge_name.startswith(p) for s in (edge_name[len(p):], edge_name[len(p):].replace(".", "_"))]:
        if (ms := norm.get(c)) and len(ms) == 1:
            return ms[0]
    raise KeyError(f"Weight edge {edge_name!r} not found in state_dict")


def _pack_tail_scaled(w: torch.Tensor, shape: tuple[int, ...], num_elems: int, *, fp8: bool) -> tuple[torch.Tensor, int, int, int, str]:
    rows, cols = (int(math.prod(shape[:-1])) if len(shape) >= 2 else (1 if num_elems > 0 else 0)), (int(shape[-1]) if shape else num_elems)
    qmax, floor, qdt, tag = (448.0, 1e-12, torch.float8_e4m3fn, "fp8_e4m3_tail_f32") if fp8 else (127.0, 1e-8, torch.int8, "int8_tail_f32")
    wf = w.to(torch.float32).reshape(rows, cols) if num_elems > 0 else torch.empty((0, 0), dtype=torch.float32, device=w.device)
    sc = (wf.abs().amax(dim=-1).clamp_min(floor) / qmax).to(torch.float32).contiguous() if rows > 0 else torch.empty((0,), dtype=torch.float32, device=w.device)
    q = ((wf / sc.unsqueeze(-1)).clamp(-qmax, qmax) if fp8 else torch.round(wf / sc.unsqueeze(-1)).clamp(-qmax, qmax)).to(qdt).contiguous() if num_elems > 0 else torch.empty((0,), dtype=qdt, device=w.device)
    soff = tail_scale_offset_bytes(num_elems, elem_bytes=1)
    buf = torch.zeros((soff + rows * 4,), dtype=torch.uint8, device=w.device)
    if num_elems > 0:
        buf[:num_elems].copy_(q.reshape(-1).view(torch.uint8))
    if rows > 0:
        buf[soff : soff + rows * 4].copy_(sc.view(torch.uint8))
    return buf, soff + rows * 4, soff, rows, tag


def _fwht64_plain_torch(x: torch.Tensor) -> torch.Tensor:
    y = x.reshape(*x.shape[:-1], -1, 64).clone()
    h = 1
    while h < 64:
        y = y.reshape(*y.shape[:-1], 64 // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], -1, 64)
        h *= 2
    return (y * 0.125).reshape_as(x)


def _apply_ortho_encode_torch(wf: torch.Tensor, basis: Any) -> torch.Tensor:
    if basis.kind == OrthoKind.PLAIN_FWHT:
        return _fwht64_plain_torch(wf)
    if basis.kind == OrthoKind.RADEMACHER_FWHT:
        m = int(basis.rad_sign_mask) & ((1 << 64) - 1)
        signs = torch.tensor([-1.0 if ((m >> i) & 1) else 1.0 for i in range(64)], dtype=torch.float32, device=wf.device)
        return _fwht64_plain_torch((wf.reshape(*wf.shape[:-1], -1, 64) * signs).reshape_as(wf))
    return wf


def _pack_streams_recursive(
    wf: torch.Tensor, expr: CodecExpr, pfx: str, out: dict[str, torch.Tensor], *,
    fixed_rscale: torch.Tensor | None = None,
    absorb_fwht64: bool = True,
) -> torch.Tensor:
    """Pack ``wf`` into exact named tensors matching ``lower_codec_expr(expr, 'decode').inputs`` and return dequantized ``wf_hat``."""
    n, k = int(wf.shape[0]), int(wf.shape[1])
    nb = k // 64
    if isinstance(expr, ca.WireCodecExpr):
        return _pack_streams_recursive(wf, expr.payload, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=absorb_fwht64)
    if isinstance(expr, ca.DiagonalGauge):
        if not expr.folded_into_norm:
            out[f"{pfx}diag"] = torch.ones((64,), dtype=torch.float32, device=wf.device)
        return _pack_streams_recursive(wf, expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=absorb_fwht64)
    if isinstance(expr, ca.OrthoWrap):
        if not absorb_fwht64:
            return _pack_streams_recursive(wf, expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=False)
        wt = _apply_ortho_encode_torch(wf, expr.basis)
        wt_hat = _pack_streams_recursive(wt, expr.inner, pfx, out, fixed_rscale=fixed_rscale, absorb_fwht64=True)
        if expr.basis.kind == OrthoKind.PLAIN_FWHT:
            return _fwht64_plain_torch(wt_hat)
        if expr.basis.kind == OrthoKind.RADEMACHER_FWHT:
            m = int(expr.basis.rad_sign_mask) & ((1 << 64) - 1)
            signs = torch.tensor([-1.0 if ((m >> i) & 1) else 1.0 for i in range(64)], dtype=torch.float32, device=wf.device)
            return (_fwht64_plain_torch(wt_hat).reshape(n, nb, 64) * signs).reshape(n, k)
        return wt_hat
    if isinstance(expr, ca.StreamLutCode):
        b = int(expr.bits_per_index)
        is_i8 = expr.codebook_codomain == "int8"
        if b == 2 and is_i8:
            lut = torch.tensor([-127, -38, 38, 127], dtype=torch.int8, device=wf.device)
        elif b == 1 and is_i8:
            lut = torch.tensor([-127, 127], dtype=torch.int8, device=wf.device)
        else:
            lut = torch.tensor(list(LLOYD_MAX_G16)[: max(2, min(16, 1 << b))], dtype=torch.float32, device=wf.device)
            is_i8 = False
        if expr.scale_fmt == ScaleFmt.PER_ROW_FP32:
            rsc = fixed_rscale if fixed_rscale is not None else (wf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * (1.5104 / 127.0 if is_i8 else 1.0)).clamp_min(1e-8).to(torch.float32)
            out[f"{pfx}rscale"] = rsc.contiguous()
            sc_exp = rsc.reshape(n, 1, 1)
        elif expr.scale_fmt == ScaleFmt.BLK64_FP16:
            bsc = (wf.reshape(n, nb, 64).pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * (1.5104 / 127.0 if is_i8 else 1.0)).clamp_min(1e-8).to(torch.float16)
            out[f"{pfx}scale"] = bsc.contiguous()
            sc_exp = bsc.to(torch.float32).reshape(n, nb, 1)
        else:
            sc_exp = torch.ones((n, 1, 1), dtype=torch.float32, device=wf.device)
        rem = wf.reshape(n, nb, 64) / sc_exp
        acc = torch.zeros_like(rem)
        for st in range(expr.stages):
            spfx = f"{pfx}s{st}_" if expr.stages > 1 else pfx
            idxs = (rem.unsqueeze(-1) - lut.float()).abs().argmin(dim=-1)
            q_val = lut.float()[idxs]
            acc = acc + q_val
            rem = rem - q_val
            if b == 2:
                i4 = idxs.to(torch.uint8).reshape(n, nb, 16, 4)
                pk = (i4[..., 0] & 3) | ((i4[..., 1] & 3) << 2) | ((i4[..., 2] & 3) << 4) | ((i4[..., 3] & 3) << 6)
            elif b == 1:
                i8 = idxs.to(torch.uint8).reshape(n, nb, 8, 8)
                pk = torch.zeros((n, nb, 8), dtype=torch.uint8, device=wf.device)
                for bi in range(8):
                    pk = pk | ((i8[..., bi] & 1) << bi)
            else:
                pk = _pack_nib4(idxs, n, nb * 32)
            out[f"{spfx}data"] = pk.reshape(n, nb, -1).contiguous()
            out[f"{spfx}lut"] = lut.contiguous()
        return (acc * sc_exp).reshape(n, k)
    if isinstance(expr, ca.SparseOutlierSplit):
        k_out = int(expr.k_outliers)
        if k_out > 0:
            wb = wf.reshape(n, nb, 64)
            idx = torch.topk(wb.abs(), k=k_out, dim=-1, largest=True, sorted=True).indices
            val = torch.gather(wb, dim=-1, index=idx)
            out_atom = expr.outlier.kind if isinstance(expr.outlier, ca.CodecAtom) else AtomKind.BF16
            if out_atom == AtomKind.INT8 and isinstance(expr.bulk, ca.StreamLutCode):
                rsc = (wf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * (1.5104 / 127.0)).clamp_min(1e-8).to(torch.float32)
                vq = torch.round(val / rsc.reshape(n, 1, 1)).clamp(-127, 127).to(torch.int8)
                sp_hat = vq.float() * rsc.reshape(n, 1, 1)
                res_w = wb.clone().scatter_add_(dim=-1, index=idx, src=-sp_hat).reshape(n, k)
                bulk_hat = _pack_streams_recursive(res_w, expr.bulk, f"{pfx}bulk_", out, fixed_rscale=rsc, absorb_fwht64=absorb_fwht64)
                out[f"{pfx}sp_idx"] = idx.to(torch.uint8).contiguous()
                out[f"{pfx}sp_val"] = vq.contiguous()
                return (bulk_hat.reshape(n, nb, 64).scatter_add_(dim=-1, index=idx, src=sp_hat)).reshape(n, k)
            if out_atom == AtomKind.FP32:
                vq = val.to(torch.float32).contiguous()
                sp_hat = vq
            elif out_atom == AtomKind.FP8_E4M3:
                vq_f8 = val.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                vq = vq_f8.view(torch.uint8).contiguous()
                sp_hat = vq_f8.to(torch.float32)
            elif out_atom == AtomKind.INT8:
                vq = torch.round(val).clamp(-127, 127).to(torch.int8).contiguous()
                sp_hat = vq.to(torch.float32)
            else:
                vq_bf = val.to(torch.bfloat16)
                vq = vq_bf.view(torch.uint16).contiguous()
                sp_hat = vq_bf.to(torch.float32)
            res_w = wb.clone().scatter_add_(dim=-1, index=idx, src=-sp_hat).reshape(n, k)
            bulk_hat = _pack_streams_recursive(res_w, expr.bulk, f"{pfx}bulk_", out, absorb_fwht64=absorb_fwht64)
            out[f"{pfx}sp_idx"] = idx.to(torch.uint8).contiguous()
            out[f"{pfx}sp_val"] = vq
            return (bulk_hat.reshape(n, nb, 64).scatter_add_(dim=-1, index=idx, src=sp_hat)).reshape(n, k)
        b_hat = _pack_streams_recursive(wf, expr.bulk, f"{pfx}bulk_", out, absorb_fwht64=absorb_fwht64)
        o_hat = _pack_streams_recursive(wf - b_hat, expr.outlier, f"{pfx}out_", out, absorb_fwht64=absorb_fwht64)
        return b_hat + o_hat
    if isinstance(expr, ca.ResidualCode):
        b_hat = _pack_streams_recursive(wf, expr.base, f"{pfx}base_", out, absorb_fwht64=absorb_fwht64)
        r_hat = _pack_streams_recursive(wf - b_hat, expr.residual, f"{pfx}res_", out, absorb_fwht64=absorb_fwht64)
        tot = b_hat + r_hat
        if expr.rank_r > 0:
            out[f"{pfx}res_scale"] = torch.ones((1,), dtype=torch.float32, device=wf.device)
        if expr.mmse_gauge:
            denom = tot.pow(2).sum().clamp_min(1e-12)
            g = ((wf * tot).sum() / denom).clamp(0.5, 2.0).to(torch.float32).reshape(1)
            out[f"{pfx}mmse_gain"] = g.contiguous()
            tot = tot * g
        return tot
    if (k_strata := ca.resolve_k_axis_block_split_strata(expr, k)) is not None:
        hat = torch.zeros_like(wf)
        for i, (k0, kl, s_codec) in enumerate(k_strata):
            hat[:, k0 : k0 + kl] = _pack_streams_recursive(wf[:, k0 : k0 + kl].contiguous(), s_codec, f"{pfx}s{i}_", out, absorb_fwht64=absorb_fwht64)
        return hat
    if isinstance(expr, ca.BlockSplitSum):
        active = [s for s in expr.strata if s.width > 0]
        if len(active) == 1:
            return _pack_streams_recursive(wf, active[0].codec, pfx, out, absorb_fwht64=absorb_fwht64)
        wb = wf.reshape(n, nb, 64)
        hat = torch.zeros_like(wb)
        pos = 0
        for i, bstr in enumerate(active):
            w_s = int(bstr.width)
            sub = torch.zeros_like(wb)
            sub[..., pos : pos + w_s] = wb[..., pos : pos + w_s]
            sh = _pack_streams_recursive(sub.reshape(n, k), bstr.codec, f"{pfx}s{i}_", out, absorb_fwht64=absorb_fwht64).reshape(n, nb, 64)
            hat[..., pos : pos + w_s] = sh[..., pos : pos + w_s]
            pos += w_s
        return hat.reshape(n, k)
    if isinstance(expr, ca.SubspaceSplitSum):
        r = max(1, min(int(expr.rank_r), n, k))
        us, ss, vhs = torch.linalg.svd(wf, full_matrices=False)
        low_rank = (us[:, :r] * ss[:r].unsqueeze(0)) @ vhs[:r, :]
        s_hat = _pack_streams_recursive(low_rank, expr.subspace, f"{pfx}sub_", out, absorb_fwht64=absorb_fwht64)
        c_hat = _pack_streams_recursive(wf - s_hat, expr.complement, f"{pfx}comp_", out, absorb_fwht64=absorb_fwht64)
        return s_hat + c_hat
    if isinstance(expr, ca.RecurrentCarryCodec):
        b_hat = _pack_streams_recursive(wf, expr.base, f"{pfx}base_", out, absorb_fwht64=absorb_fwht64)
        c_hat = _pack_streams_recursive(wf - b_hat, expr.carry, f"{pfx}carry_", out, absorb_fwht64=absorb_fwht64)
        return b_hat + c_hat
    if isinstance(expr, ca.CodecAtom):
        ak = expr.kind
        if ak == AtomKind.ZERO:
            return torch.zeros_like(wf)
        if ak == AtomKind.BF16:
            bf = wf.to(torch.bfloat16)
            out[f"{pfx}data"] = bf.view(torch.uint16).contiguous()
            return bf.to(torch.float32)
        if ak == AtomKind.FP32:
            out[f"{pfx}data"] = wf.contiguous()
            return wf
        if ak == AtomKind.INT4:
            wb = wf.reshape(n, nb, 64)
            sc = (wb.abs().amax(dim=-1) / 7.0).clamp_min(1e-7).to(torch.float16)
            scf = sc.to(torch.float32)
            q = torch.round(wb / scf.unsqueeze(-1)).clamp(-7, 7).to(torch.int32)
            out[f"{pfx}data"] = _pack_nib4((q & 0xF).to(torch.int64), n, nb * 32)
            out[f"{pfx}scale"] = sc.contiguous()
            return (q.float() * scf.unsqueeze(-1)).reshape(n, k)
        if ak == AtomKind.FP4_E2M1:
            wd, wsc, wg = quantize_nvfp4_2d(wf.to(torch.bfloat16))
            out[f"{pfx}data"] = wd.contiguous()
            out[f"{pfx}scale"] = wsc.contiguous()
            out[f"{pfx}gscale"] = wg.to(torch.float32).reshape(1).contiguous()
            return (torch.tensor(_FP4_LUT, dtype=torch.float32, device=wf.device)[_unpack_nib4(wd, n, k // 16, 16)] * wsc.view(torch.float8_e4m3fn).to(torch.float32).reshape(n, k // 16, 1) * float(wg.item())).reshape(n, k)
        if ak == AtomKind.LUT4_16:
            cb = tuple(LLOYD_MAX_G16)[:16]
            _, codes, sc = quantize_block64_ldlq(wf, None, bits=4, codebook=cb)
            lut_t = torch.tensor(list(cb), dtype=torch.float32, device=wf.device)
            sc16 = sc.to(torch.float16)
            out[f"{pfx}data"] = _pack_nib4(codes, n, nb * 32)
            out[f"{pfx}lut"] = lut_t.contiguous()
            out[f"{pfx}scale"] = sc16.contiguous()
            return (lut_t[codes.reshape(n, nb, 64)] * sc16.to(torch.float32).unsqueeze(-1)).reshape(n, k)
        if ak == AtomKind.INT6:
            _, codes, sc = quantize_block64_ldlq(wf, None, bits=6)
            c = codes.clamp(0, 62).reshape(n, nb, 4, 8, 2).to(torch.int64)
            p = (c[..., 0] & 63) | ((c[..., 1] & 63) << 6)
            words = torch.stack((p[..., 0] | (p[..., 1] << 12) | ((p[..., 2] & 0xFF) << 24), (p[..., 2] >> 8) | (p[..., 3] << 4) | (p[..., 4] << 16) | ((p[..., 5] & 0xF) << 28), (p[..., 5] >> 4) | (p[..., 6] << 8) | (p[..., 7] << 20)), dim=-1).to(torch.int32)
            sc16 = sc.to(torch.float16)
            out[f"{pfx}data"] = words.reshape(n, nb, 12).contiguous()
            out[f"{pfx}scale"] = sc16.contiguous()
            return ((codes.reshape(n, nb, 64) - 31).float() * sc16.to(torch.float32).unsqueeze(-1)).reshape(n, k)
        if ak == AtomKind.INT8:
            wb = wf.reshape(n, nb, 64)
            sc = (wb.abs().amax(dim=-1) / 127.0).clamp_min(1e-7).to(torch.float16)
            scf = sc.to(torch.float32)
            q = torch.round(wb / scf.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            out[f"{pfx}data"] = q.reshape(n, k).contiguous()
            out[f"{pfx}scale"] = sc.contiguous()
            return (q.float() * scf.unsqueeze(-1)).reshape(n, k)
        if ak == AtomKind.FP8_E4M3:
            blks = wf.reshape(n, k // 32, 32)
            exp_i = torch.ceil(torch.log2(blks.abs().amax(dim=-1).clamp_min(1e-12) / 448.0)).to(torch.int32).clamp(-126, 127)
            sc_f = torch.pow(2.0, exp_i.float())
            q8 = (blks / sc_f.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            out[f"{pfx}data"] = q8.view(torch.uint8).reshape(n, k).contiguous()
            out[f"{pfx}scale"] = (exp_i + 127).to(torch.uint8).contiguous()
            return (q8.to(torch.float32) * sc_f.unsqueeze(-1)).reshape(n, k)
    raise ValueError(f"pack_codec_streams_for_micro_ir: unsupported CodecExpr {expr!r}")


def pack_codec_streams_for_micro_ir(
    weight: torch.Tensor, expr: CodecExpr, *, align_bytes: int = EDGE_BUFFER_ALIGN_BYTES,
    absorb_fwht64: bool = True,
) -> tuple[torch.Tensor, tuple[tuple[str, int, int], ...]]:
    """Pack ``weight`` into ONE 256B-aligned byte buffer with exact ``CodecMicroProgram`` stream offsets."""
    wf = weight.detach().to(torch.float32).contiguous()
    streams: dict[str, torch.Tensor] = {}
    _pack_streams_recursive(wf, expr, "", streams, absorb_fwht64=absorb_fwht64)
    k_strata = ca.resolve_k_axis_block_split_strata(expr, int(wf.shape[-1]))
    if k_strata is not None:
        ordered_names = [
            f"s{i}_{sp.name}"
            for i, (_k0, _kl, sc) in enumerate(k_strata)
            for sp in lower_codec_expr(sc, direction="decode", skip_fwht=False).inputs
            if not sp.is_scalar and f"s{i}_{sp.name}" in streams
        ]
    else:
        micro = lower_codec_expr(expr, direction="decode", skip_fwht=False)
        ordered_names = [sp.name for sp in micro.inputs if not sp.is_scalar and sp.name in streams]
    for k_nm in streams:
        if k_nm not in ordered_names:
            ordered_names.append(k_nm)
    cursor = 0
    offsets: list[tuple[str, int, int]] = []
    chunks: list[tuple[int, torch.Tensor]] = []
    for nm in ordered_names:
        raw_u8 = streams[nm].contiguous().view(torch.uint8).reshape(-1)
        off = align_up_bytes(cursor, align_bytes)
        sz = int(raw_u8.numel())
        offsets.append((nm, off, sz))
        chunks.append((off, raw_u8))
        cursor = off + max(align_bytes, align_up_bytes(sz, align_bytes))
    buf = torch.zeros((max(align_bytes, cursor),), dtype=torch.uint8, device=wf.device)
    for off, raw_u8 in chunks:
        if raw_u8.numel() > 0:
            buf[off : off + int(raw_u8.numel())].copy_(raw_u8)
    return buf, tuple(offsets)


def _needs_micro_ir_stream_pack(cexpr: CodecExpr) -> bool:
    inner: CodecExpr = cexpr.payload if isinstance(cexpr, ca.WireCodecExpr) else cexpr
    unw = inner.unwrap_transforms()
    if any(not g.folded_into_norm for g in unw.gauges):
        return True
    core = unw.core
    if isinstance(
        core,
        (
            ca.BlockSplitSum,
            ca.SparseOutlierSplit,
            ca.StreamLutCode,
            ca.ResidualCode,
            ca.SubspaceSplitSum,
            ca.RecurrentCarryCodec,
        ),
    ):
        return True
    if isinstance(core, ca.CodecAtom) and core.kind == AtomKind.ZERO:
        return False
    return ca.effective_bpe(cexpr) < 8.0


def fwht64_blocks(x: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
    """Exact normalized block-64 Walsh-Hadamard transform (H_64 = H_64^T = H_64^{-1})."""
    from .eager_guard import allow_compiler_frontend

    if x.ndim == 0:
        raise ValueError("fwht64_blocks requires ndim >= 1")
    nd = dim if dim >= 0 else x.ndim + dim
    if not (0 <= nd < x.ndim):
        raise ValueError(f"dim={dim} out of range for ndim={x.ndim}")
    ext = int(x.shape[nd])
    if ext == 0 or (ext % 64) != 0:
        raise ValueError(f"fwht64_blocks requires dim {dim} (size {ext}) divisible by 64")
    with allow_compiler_frontend("codec_optimizer.fwht64_blocks"):
        m = x if nd == x.ndim - 1 else x.movedim(nd, -1)
        sh = m.shape
        h = m.reshape(*sh[:-1], ext // 64, 64).float()
        step = 1
        while step < 64:
            h = h.reshape(*h.shape[:-1], 64 // (2 * step), 2, step)
            a, b = h[..., 0, :], h[..., 1, :]
            h = torch.stack((a + b, a - b), dim=-2).reshape(*sh[:-1], ext // 64, 64)
            step *= 2
        out = (h * 0.125).reshape(sh).to(x.dtype)
        return (out if nd == x.ndim - 1 else out.movedim(-1, nd)).contiguous()


def absorb_fwht64_into_linear_weight(
    weight: torch.Tensor, *, side: str = "in", norm_weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Absorb block-64 FWHT and optional RMSNorm gamma into ``W`` (..., out, in)."""
    from .eager_guard import allow_compiler_frontend

    if weight.ndim < 2 or side not in ("in", "out", "both"):
        raise ValueError(f"Invalid weight.ndim={weight.ndim} or side={side!r}")
    if norm_weight is not None and side == "out":
        raise ValueError("norm_weight requires side in ('in', 'both')")
    with allow_compiler_frontend("codec_optimizer.absorb_linear"):
        w = weight.float()
        if norm_weight is not None:
            if norm_weight.ndim != 1 or norm_weight.shape[0] != w.shape[-1]:
                raise ValueError(f"norm_weight shape {tuple(norm_weight.shape)} != ({w.shape[-1]},)")
            w = w * norm_weight.to(device=w.device, dtype=torch.float32).reshape((1,) * (w.ndim - 1) + (w.shape[-1],))
        if side in ("in", "both"):
            w = fwht64_blocks(w, dim=-1)
        if side in ("out", "both"):
            w = fwht64_blocks(w, dim=-2)
        return w.to(weight.dtype).contiguous()


def pack_weights_for_solved_graph(solved: SolvedTileGraph, state_dict: Mapping[str, Any], *, absorb_fwht64: bool = True, weight_key_map: Mapping[str, str] | None = None, codec_exprs: Mapping[str, CodecExpr] | None = None) -> PackedWeightBundle:
    from .eager_guard import allow_compiler_frontend

    w_edges = list(dict.fromkeys([e for e in solved.weight_edges if e in solved.edges] + [e for e in sorted(solved.edges) if solved.edges[e].is_weight]))
    packed, entries, fwht_edges, cursor, tot_p, tot_r = {}, {}, [], 0, 0, 0
    dt_map = {"f32": (torch.float32, "fp32"), "fp32": (torch.float32, "fp32"), "float32": (torch.float32, "fp32"), "f16": (torch.float16, "fp16"), "fp16": (torch.float16, "fp16"), "float16": (torch.float16, "fp16"), "mpp_f16": (torch.float16, "fp16")}
    with allow_compiler_frontend("pack_weights_for_solved_graph"):
        for ename in w_edges:
            st, sd_key = solved.edges[ename].state, _resolve_sd_key(ename, state_dict, weight_key_map)
            raw = state_dict[sd_key]
            if not isinstance(raw, torch.Tensor):
                raise TypeError(f"Weight edge {ename!r} must be a torch.Tensor")
            w_raw = raw.detach()
            sh, nel, rbytes = tuple(int(d) for d in w_raw.shape), int(w_raw.numel()), int(w_raw.numel() * w_raw.element_size())
            cexpr = (
                ((codec_exprs.get(ename) or codec_exprs.get(sd_key)) if codec_exprs else None)
                or next(
                    (
                        ce
                        for op in solved.ops
                        if ename in op.in_edges
                        for ce in (
                            getattr(op.tile_program, "weight_codec", None),
                            dict(op.attrs).get("weight_codec"),
                            dict(op.attrs).get("codec_expr"),
                            getattr(op.orig_ir_node, "attrs", {}).get("weight_codec") if op.orig_ir_node else None,
                            getattr(op.orig_ir_node, "attrs", {}).get("codec_expr") if op.orig_ir_node else None,
                        )
                        if isinstance(ce, CodecExpr)
                    ),
                    None,
                )
                or (st.codec if (isinstance(st.codec, CodecExpr) and _needs_micro_ir_stream_pack(st.codec)) else None)
            )
            ck, lk = st.exec_codomain.strip().lower(), st.codec_label.strip().lower()
            is_had = bool(st.is_fwht64) or lk.startswith("had") or ck.startswith("had") or (cexpr is not None and any(b.kind in (OrthoKind.PLAIN_FWHT, OrthoKind.RADEMACHER_FWHT) and int(b.block_size) == 64 for b in cexpr.unwrap_transforms().ortho_bases))
            tsoff, sc_cnt = None, 0
            eff_label = st.codec_label
            s_offsets: tuple[tuple[str, int, int], ...] = ()
            if cexpr is not None and _needs_micro_ir_stream_pack(cexpr) and w_raw.ndim == 2 and sh[1] >= 64 and (sh[1] % 64) == 0:
                pt, s_offsets = pack_codec_streams_for_micro_ir(
                    w_raw, cexpr, align_bytes=EDGE_BUFFER_ALIGN_BYTES, absorb_fwht64=absorb_fwht64,
                )
                pb, sdt, did_fwht = int(pt.numel()), cexpr.label(), bool(is_had and absorb_fwht64)
                eff_label = cexpr.label()
                if did_fwht:
                    fwht_edges.append(ename)
            else:
                ww, did_fwht = (absorb_fwht64_into_linear_weight(w_raw, side="in") if w_raw.ndim >= 2 else fwht64_blocks(w_raw, dim=-1), True) if (is_had and absorb_fwht64 and nel > 0) else (w_raw, False)
                if did_fwht:
                    fwht_edges.append(ename)
                if ck in ("zero", "null", "null_support", "atom_zero"):
                    pt, pb, sdt = torch.empty((0,), dtype=torch.uint8, device=w_raw.device), 0, "zero"
                elif ck in ("i8", "int8", "mpp_i8", "had_int8", "had64_i8", "int8_sym") or lk in ("i8", "int8", "had_int8", "had64_i8", "int8_sym"):
                    pt, pb, tsoff, sc_cnt, sdt = _pack_tail_scaled(ww, sh, nel, fp8=False)
                elif ck in ("fp8", "fp8_e4m3", "mxfp8", "had_fp8", "had64_fp8") or lk in ("fp8", "fp8_e4m3", "mxfp8", "had_fp8", "had64_fp8"):
                    pt, pb, tsoff, sc_cnt, sdt = _pack_tail_scaled(ww, sh, nel, fp8=True)
                else:
                    pt, sdt = (ww.contiguous(), ck) if ck in ("i32", "u32", "i64") else (ww.to(dt_map.get(ck, (torch.bfloat16, "bf16"))[0]).contiguous(), dt_map.get(ck, (torch.bfloat16, "bf16"))[1])
                    pb = int(pt.numel() * pt.element_size())
            boff, abytes = align_up_bytes(cursor, EDGE_BUFFER_ALIGN_BYTES), align_up_bytes(pb, EDGE_BUFFER_ALIGN_BYTES)
            cursor, tot_p, tot_r = boff + abytes, tot_p + pb, tot_r + rbytes
            packed[ename] = pt
            entries[ename] = PackedWeightEntry(ename, sd_key, sh, nel, eff_label, st.exec_codomain, "fwht64" if is_had else ("rope" if st.is_rope else "identity"), did_fwht, rbytes, pb, abytes, boff, tsoff, EDGE_BUFFER_ALIGN_BYTES, sdt, sc_cnt, s_offsets, cexpr)
    return PackedWeightBundle(str(solved.node_sku), packed, entries, tot_p, tot_r, cursor, tuple(fwht_edges), EDGE_BUFFER_ALIGN_BYTES)


__all__ = [
    "CalibrationStats", "LLOYD_MAX_G16", "LayerCodecAssignment", "LayerCodecCandidate", "LayerCodecSpec",
    "NetworkCodecPlan", "NoFeasiblePlanError", "PackedCodecTree", "PackedWeightBundle", "PackedWeightEntry",
    "_fit_codec_expr_to_k", "absorb_fwht64_into_linear_weight", "accumulate_block64_hessian",
    "dequant_codec_descriptor", "dequant_codec_tree", "extract_codec_pack_spec", "extract_edge_timing_duals",
    "finalize_calibration_stats", "fit_weighted_lloyd_max_16", "fwht64_antithetic_torch", "fwht64_blocks",
    "measure_tensor_moments", "optimize_network_codecs", "pack_codec_descriptor", "pack_codec_expr",
    "pack_codec_streams_for_micro_ir", "pack_residual_svd_mmse", "pack_wcodec_2d",
    "pack_weights_for_solved_graph", "quantize_block64_ldlq", "quantize_nvfp4_2d", "quantize_nvfp4_ldlq_2d",
    "rotate_hessian_64", "solve_diagonal_gauge",
    "solve_optimal_diagonal_gauge", "solve_representations",
]
