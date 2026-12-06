# SPDX-License-Identifier: Apache-2.0
"""Self-contained heterogeneous share solvers and topology communication cost models."""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Callable, Sequence
import math
from typing import Any

Cost = namedtuple("Cost", "key stage resource ranks fixed coefficients provenance")
Ragged = namedtuple("Ragged", "values offsets")


def min_max(
    total: int,
    grain: int,
    low: Sequence[int],
    high: Sequence[int | float],
    times: Sequence[Callable[[int], float]],
) -> tuple[list[int], float]:
    """Allocate ``total`` units in ``grain`` steps within ``[low_i, high_i]`` minimizing max_i times[i](c_i)."""
    n = len(low)
    want = max(0, (total - sum(low)) // grain)
    top = [max(0, want if h == math.inf else min(want, (int(h) - lo) // grain)) for lo, h in zip(low, high)]
    seen: dict[tuple[int, int], float] = {}

    def at(i: int, k: int) -> float:
        key = (i, k)
        if key not in seen:
            seen[key] = float(times[i](low[i] + k * grain))
        return seen[key]

    def cut(i: int, v: float, a: int, b: int, strict: bool) -> int:
        while a < b:
            m = (a + b + 1) // 2
            val = at(i, m)
            a, b = (m, b) if (val < v or (not strict and val == v)) else (a, m - 1)
        return a

    floor = max((float(times[i](low[i])) for i in range(n)), default=0.0)
    if sum(top) <= want:
        return [low[i] + top[i] * grain for i in range(n)], max([floor] + [at(i, top[i]) for i in range(n) if top[i]])
    if not want:
        return list(low), floor

    a, b, need = [0] * n, list(top), want
    while True:
        middles = sorted((at(i, (a[i] + b[i] + 1) // 2), i) for i in range(n) if b[i] > a[i])
        half, reach, pivot = sum(b[i] - a[i] for i in range(n)) / 2.0, 0, middles[0][0]
        for pivot, i in middles:
            reach += b[i] - a[i]
            if reach >= half:
                break
        below = [cut(i, pivot, a[i], b[i], True) for i in range(n)]
        through = [cut(i, pivot, a[i], b[i], False) for i in range(n)]
        if need <= sum(x - y for x, y in zip(below, a)):
            b = below
        elif need > sum(x - y for x, y in zip(through, a)):
            need -= sum(x - y for x, y in zip(through, a))
            a = through
        else:
            need -= sum(x - y for x, y in zip(below, a))
            shares: list[int] = []
            for i in range(n):
                tied = min(need, through[i] - below[i])
                need -= tied
                shares.append(low[i] + (below[i] + tied) * grain)
            return shares, max(floor, pivot)


def separators(offsets: Sequence[int], speeds: Sequence[float]) -> list[int]:
    """Partition monotone ragged ``offsets`` into ``len(speeds)`` contiguous cuts by relative speed."""
    n_ranks, n_rows = len(speeds), max(0, len(offsets) - 1)
    if n_ranks <= 0:
        return []
    total_work = float(offsets[-1] - offsets[0]) if offsets else 0.0
    total_speed = sum(max(0.0, float(s)) for s in speeds)
    if total_work <= 0.0 or total_speed <= 0.0 or n_rows == 0:
        return [0] + [n_rows] * n_ranks
    cuts, cum_speed, cursor, base = [0], 0.0, 0, float(offsets[0])
    for s in speeds[:-1]:
        cum_speed += max(0.0, float(s))
        target = base + total_work * (cum_speed / total_speed)
        while cursor < n_rows and float(offsets[cursor + 1]) <= target:
            cursor += 1
        cuts.append(cursor)
    cuts.append(n_rows)
    return cuts


def rows(ragged: Any, speeds: Sequence[float]) -> tuple[Any, ...]:
    cuts, held = separators(ragged.offsets.tolist(), speeds), []
    while isinstance(ragged, Ragged):
        held.append((ragged.offsets.diff(), tuple(cuts)))
        cuts, ragged = ragged.offsets[cuts].tolist(), ragged.values
    return (*held, (ragged, tuple(cuts)))


def summed(costs: Sequence[Cost]) -> dict[tuple[Any, Any, Any], list[Any]]:
    out: dict[tuple[Any, Any, Any], list[Any]] = {}
    for cost in costs:
        row = out.setdefault((cost.key, cost.stage, cost.resource), [0.0, {}, set()])
        row[0] += cost.fixed
        for var, coeff in cost.coefficients.items():
            row[1][var] = row[1].get(var, 0.0) + coeff
        row[2].update(cost.ranks)
    return out


def shifted(units: Sequence[int], upper: Sequence[float], load: Callable[[int, list[int]], float]) -> tuple[int, ...]:
    cur = list(units)
    while True:
        total = max(1, sum(cur))
        use = [u / total / most for u, most in zip(cur, upper)]
        peak = max(range(len(cur)), key=use.__getitem__)
        if use[peak] <= 1.0:
            return tuple(cur)
        free = [j for j, most in enumerate(upper) if (cur[j] + 1) / total <= most]
        cur[min(free, key=lambda j: load(j, cur))] += 1
        cur[peak] -= 1


def topology_comm_cost(
    topo: Any, kind: str, bytes_per_rank: float, ranks: Sequence[Any], *, in_switch: bool = True, alpha_us: float | None = None,
) -> float:
    """Predict collective time (seconds) over ``TopologyGraph`` via bisection-cut & Steiner bounds."""
    n = len(ranks)
    if n <= 1 or bytes_per_rank <= 0.0:
        return 0.0
    if alpha_us is None:
        rset = set(ranks)
        lats = [float(getattr(lk, "latency_us", 0.0)) for lk in (getattr(topo, "links", ()) or ()) if getattr(lk, "src", None) in rset and getattr(lk, "dst", None) in rset and float(getattr(lk, "latency_us", 0.0)) > 0.0]
        if lats:
            alpha_us = sum(lats) / len(lats)
        else:
            from .hardware_model import DmaDriverCaps
            alpha_us = float(DmaDriverCaps.from_live_mesh0().hop_alpha_us)

    bisect_gbs, _, _ = topo.bisection_capacity(ranks)
    min_egress_gbs = min(topo.egress_capacity(r) for r in ranks)
    d_avg, half, s_gb, alpha = topo.avg_distance(ranks), n // 2, bytes_per_rank / 1e9, float(alpha_us) * 1e-6

    if kind == "allgather":
        return alpha + max(half * s_gb * 1.25 / bisect_gbs, (n - 1) * s_gb * 1.05 / min_egress_gbs)
    if kind == "reducescatter":
        cut_bytes = (half * 1.25 if in_switch else half * half * 1.15) * s_gb
        return alpha + max(cut_bytes / bisect_gbs, (n - 1) * s_gb * (1.05 if in_switch else max(1.0, d_avg / 1.33)) / min_egress_gbs)
    if kind == "allreduce":
        shard = bytes_per_rank / n
        return topology_comm_cost(topo, "reducescatter", shard, ranks, in_switch=in_switch, alpha_us=alpha_us / 2.0) + topology_comm_cost(topo, "allgather", shard, ranks, in_switch=True, alpha_us=alpha_us / 2.0)
    return alpha + max((half * half if kind == "alltoall" else half) * s_gb * 1.1 / bisect_gbs, (n - 1) * s_gb / min_egress_gbs)


def solve_heterogeneous_shares(
    total_grains: int, grain: int, node_compute_cost_per_grain: Sequence[float], topo: Any,
    ranks: Sequence[Any], comm_kind: str, bytes_per_grain: float, *, in_switch: bool = True, high: Sequence[int] | None = None,
) -> tuple[list[int], float]:
    n = len(ranks)
    low, hi = [grain] * n, ([total_grains] * n if high is None else list(high))
    cost_fns = [lambda c, i=i: c * node_compute_cost_per_grain[i] + topology_comm_cost(topo, comm_kind, c * bytes_per_grain, ranks, in_switch=in_switch) for i in range(n)]
    return min_max(total_grains, grain, low, hi, cost_fns)


__all__ = ["Cost", "Ragged", "min_max", "rows", "separators", "shifted", "solve_heterogeneous_shares", "summed", "topology_comm_cost"]
