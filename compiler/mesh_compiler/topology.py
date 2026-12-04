# Ticket T3: Graph-aware topology engine for AOT placement (C2 locality), switch-aligned emission order,
# and exact min-cut / Steiner capacity bounds for heterogeneous compute-share derivation (shares.py).
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Any


@dataclass(frozen=True)
class DirectedLink:
    src: object
    dst: object
    cables: int
    rate_gbs: float    # aggregate directional bandwidth (GB/s) across all cables on (src -> dst)
    latency_us: float  # one-way base latency (us)


class TopologyGraph:
    """Explicit physical fabric graph (nodes + heterogeneous multi-cable directed links)."""

    def __init__(self, nodes, links: list[DirectedLink]):
        self.nodes = tuple(nodes)
        self.links = tuple(links)
        self.adj: dict[object, dict[object, DirectedLink]] = {u: {} for u in self.nodes}
        for lk in self.links:
            self.adj.setdefault(lk.src, {})[lk.dst] = lk
            self.adj.setdefault(lk.dst, {})

    @classmethod
    def cluster_5node(cls) -> "TopologyGraph":
        """Measured 5-node Apple Silicon TB5 RDMA cluster (A=m5ult2, B=m5ult1, C=studio2, D=studio3, M=mini)."""
        # Per-cable measured rates (~9.5-10.5 GB/s/cable on TB5 Studios, ~7.3-12 GB/s on M):
        specs = [
            ("A", "B", 3, 29.5, 1.5), ("B", "A", 3, 29.5, 1.5),
            ("C", "D", 4, 38.0, 1.5), ("D", "C", 4, 38.0, 1.5),
            ("B", "D", 2, 19.0, 1.5), ("D", "B", 2, 19.0, 1.5),
            ("A", "C", 1, 9.5, 1.5),  ("C", "A", 1, 9.5, 1.5),
            ("A", "M", 1, 8.8, 1.5),  ("M", "A", 1, 8.8, 1.5),
            ("B", "M", 1, 8.8, 1.5),  ("M", "B", 1, 8.8, 1.5),
            ("C", "M", 1, 9.2, 1.5),  ("M", "C", 1, 9.2, 1.5),
        ]
        return cls(("A", "B", "C", "D", "M"), [DirectedLink(*s) for s in specs])

    @classmethod
    def torus(cls, rows: int, cols: int, *, twisted: bool = True, cable_gbs: float = 10.0, latency_us: float = 1.5):
        """Parametric H x W Studio column topology (2D torus or twisted torus with +1 column shift)."""
        nodes = tuple((r, c) for r in range(rows) for c in range(cols))
        edges = set()
        for r, c in nodes:
            if cols > 1:
                edges.add(((r, c), (r, (c + 1) % cols)))
            if rows > 1:
                nc = (c + 1) % cols if (twisted and r == rows - 1) else c
                edges.add(((r, c), ((r + 1) % rows, nc)))
        links = []
        for u, v in sorted(edges):
            if u == v:
                continue
            links.append(DirectedLink(u, v, 1, cable_gbs, latency_us))
            links.append(DirectedLink(v, u, 1, cable_gbs, latency_us))
        return cls(nodes, links)

    @classmethod
    def rtx5090_cluster(
        cls,
        nodes: int = 2,
        gpus_per_node: int = 2,
        *,
        pcie_gbs: float = 50.0,
        pcie_latency_us: float = 3.5,
        fabric_gbs: float = 3.04,
        fabric_latency_us: float = 12.0,
    ) -> "TopologyGraph":
        """Measured N-node x G-GPU RTX 5090 cluster (PCIe Gen5 intra-node + SM120-Fabric inter-node)."""
        ranks = tuple(range(nodes * gpus_per_node))
        links: list[DirectedLink] = []
        for n in range(nodes):
            base = n * gpus_per_node
            for i in range(gpus_per_node):
                for j in range(gpus_per_node):
                    if i != j:
                        links.append(
                            DirectedLink(base + i, base + j, 1, pcie_gbs, pcie_latency_us)
                        )
        # Full-mesh inter-node multipath SM120-Fabric (copper0 MTU 9000 + usb4_dma0 -> 24.35 Gbps = 3.04 GB/s)
        for n1 in range(nodes):
            for n2 in range(nodes):
                if n1 == n2:
                    continue
                per_gpu_bw = fabric_gbs / max(1, gpus_per_node)
                for g in range(gpus_per_node):
                    links.append(
                        DirectedLink(
                            n1 * gpus_per_node + g,
                            n2 * gpus_per_node + g,
                            2,
                            per_gpu_bw,
                            fabric_latency_us,
                        )
                    )
        return cls(ranks, links)

    def hop_distances(self) -> dict[tuple, int]:
        dist = {}
        for s in self.nodes:
            d = {s: 0}
            q = deque([s])
            while q:
                u = q.popleft()
                for v in self.adj[u]:
                    if v not in d:
                        d[v] = d[u] + 1
                        q.append(v)
            for t, val in d.items():
                dist[(s, t)] = val
        return dist

    def avg_distance(self, ranks=None) -> float:
        ranks = tuple(self.nodes if ranks is None else ranks)
        dist = self.hop_distances()
        vals = [dist[(u, v)] for u in ranks for v in ranks if u != v]
        return sum(vals) / len(vals) if vals else 0.0

    def egress_capacity(self, u) -> float:
        return sum(lk.rate_gbs for lk in self.adj.get(u, {}).values())

    def ingress_capacity(self, u) -> float:
        return sum(lk.rate_gbs for lk in self.links if lk.dst == u)

    def bottleneck_rate_gbs(self, ranks=None) -> float:
        """Minimum directional per-rank bottleneck bandwidth (GB/s) across `ranks` (exact min-bisection for <=10 ranks)."""
        from itertools import combinations
        nodes = tuple(self.nodes if ranks is None else ranks)
        p = len(nodes)
        if p <= 1:
            return 10.0
        rates = []
        for u in nodes:
            cap = min(self.egress_capacity(u), self.ingress_capacity(u))
            if cap > 0.0:
                rates.append(cap)
        mid = p // 2
        if p <= 10 and mid > 0:
            # Exact min-bisection over all balanced partitions fixing nodes[0] on left side
            rest = nodes[1:]
            for pick in combinations(rest, mid - 1):
                left = (nodes[0],) + pick
                left_set = set(left)
                right = tuple(x for x in nodes if x not in left_set)
                bis = self.max_flow(left, right)
                if math.isfinite(bis) and bis > 0.0:
                    rates.append(bis / mid)
        elif mid > 0:
            bis = self.max_flow(nodes[:mid], nodes[mid:])
            if math.isfinite(bis) and bis > 0.0:
                rates.append(bis / mid)
        return min(rates) if rates else 10.0

    def max_flow(self, sources, sinks) -> float:
        """Exact Edmonds-Karp max-flow (GB/s) from super-source(sources) to super-sink(sinks)."""
        src_set, dst_set = set(sources), set(sinks)
        if not src_set or not dst_set or (src_set & dst_set):
            return math.inf
        S, T = ("__S__",), ("__T__",)
        cap: dict[object, dict[object, float]] = {S: {}, T: {}}
        for u in self.nodes:
            cap[u] = {}
        inf = sum(lk.rate_gbs for lk in self.links) + 1.0
        for u in src_set:
            cap[S][u] = inf
            cap[u].setdefault(S, 0.0)
        for v in dst_set:
            cap[v][T] = inf
            cap[T].setdefault(v, 0.0)
        for lk in self.links:
            cap[lk.src][lk.dst] = cap[lk.src].get(lk.dst, 0.0) + lk.rate_gbs
            cap[lk.dst].setdefault(lk.src, 0.0)
        flow = 0.0
        while True:
            parent = {S: None}
            q = deque([S])
            while q and T not in parent:
                u = q.popleft()
                for v, c in cap[u].items():
                    if v not in parent and c > 1e-9:
                        parent[v] = u
                        q.append(v)
            if T not in parent:
                break
            aug = math.inf
            v = T
            while v != S:
                u = parent[v]
                aug = min(aug, cap[u][v])
                v = u
            v = T
            while v != S:
                u = parent[v]
                cap[u][v] -= aug
                cap[v][u] = cap[v].get(u, 0.0) + aug
                v = u
            flow += aug
        return flow

    def bisection_capacity(self, ranks=None) -> tuple[float, tuple, tuple]:
        """Find minimum balanced bisection cut (GB/s) over `ranks` (exact for |ranks| <= 12, spectral/BFS cut above)."""
        ranks = tuple(self.nodes if ranks is None else ranks)
        n = len(ranks)
        half = n // 2
        if n <= 1:
            return math.inf, ranks, ()
        if n <= 12:
            import itertools
            best_cap, best_s, best_t = math.inf, (), ()
            fixed = ranks[0]
            rest = ranks[1:]
            for comb in itertools.combinations(rest, half - 1):
                s = (fixed, *comb)
                t = tuple(r for r in ranks if r not in s)
                c = self.max_flow(s, t)
                if c < best_cap:
                    best_cap, best_s, best_t = c, s, t
            return best_cap, best_s, best_t
        # For larger meshes (e.g. 6x3 = 18 nodes), take minimum over BFS-ordered prefix cuts from every node.
        best_cap, best_s, best_t = math.inf, (), ()
        dist = self.hop_distances()
        for root in ranks:
            ordered = sorted(ranks, key=lambda u: (dist.get((root, u), 999), str(u)))
            s, t = tuple(ordered[:half]), tuple(ordered[half:])
            c = self.max_flow(s, t)
            if c < best_cap:
                best_cap, best_s, best_t = c, s, t
        return best_cap, best_s, best_t


def graph_locality_order(topo: TopologyGraph, ranks) -> list:
    """Order `ranks` so consecutive logical indices r, r+1 minimize physical hop distance (for C2 interval coalescing).
    Uses multi-start nearest-neighbor + 2-opt refinement over the exact hop metric."""
    ranks = list(ranks)
    n = len(ranks)
    if n <= 2:
        return ranks
    dist = topo.hop_distances()

    def path_cost(seq):
        return sum(dist.get((seq[i], seq[i + 1]), 99) for i in range(len(seq) - 1))

    best = None
    best_cost = math.inf
    for start in ranks:
        seq = [start]
        rem = [r for r in ranks if r != start]
        while rem:
            last = seq[-1]
            nxt = min(rem, key=lambda u: (dist.get((last, u), 99), -topo.egress_capacity(u), str(u)))
            seq.append(nxt)
            rem.remove(nxt)
        # 2-opt path refinement
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 2, n):
                    cand = seq[:i + 1] + seq[i + 1:j + 1][::-1] + seq[j + 1:]
                    if path_cost(cand) < path_cost(seq):
                        seq = cand
                        improved = True
        c = path_cost(seq)
        if c < best_cost:
            best_cost, best = c, seq
    return best


@dataclass(frozen=True)
class PhaseStrategy:
    """Explicit parametric schedule & backend strategy (no symbolic dispatch trees).
    coalesce_group (g in divisors of P): dst(r, p) = (p + r // g) % P.
      - g = P : destination-aligned temporal coalescing (max in-switch reduction)
      - g = 1 : ingress-rotated (max concurrent per-node ingress, zero incast)
      - 1 < g < P : g topologically adjacent ranks coalesce while P // g destinations receive concurrently."""
    coalesce_group: int
    tiles: int
    op: int


def phase_destination(rank: int, phase: int, world_size: int, coalesce_group: int) -> int:
    return (phase + rank // max(1, coalesce_group)) % max(1, world_size)


def select_phase_strategy(
    topo: TopologyGraph,
    ranks,
    bytes_per_shard: int,
    phase_time_s: float,
    op: int,
    *,
    tiles: int = 1,
) -> PhaseStrategy:
    """Closed-form parametric coalescing group g from fabric cut/ingress vs per-phase injection rate."""
    ranks = tuple(ranks)
    p = max(1, len(ranks))
    t = max(1, int(tiles))
    b_phase = bytes_per_shard / t
    if phase_time_s <= 0.0 or b_phase <= 0.0:
        return PhaseStrategy(p, t, op)
    c_in = min(topo.ingress_capacity(r) for r in ranks) if ranks else math.inf
    c_cut = topo.bisection_capacity(ranks)[0] if len(ranks) > 1 else c_in
    c_eff = min(c_in, c_cut) * 1e9
    raw_g = max(1, min(p, int((c_eff * phase_time_s) // b_phase)))
    g = max((d for d in range(1, p + 1) if p % d == 0 and d <= raw_g), default=1)
    return PhaseStrategy(g, t, op)


def switch_aligned_order(
    send_records: list[dict],
    topo: TopologyGraph,
    *,
    ranks=None,
    strategy: PhaseStrategy | None = None,
) -> list[dict]:
    """Order REDUCE_SEND emissions under explicit parametric PhaseStrategy (with multi-hop source lead)."""
    dist = topo.hop_distances()
    order_ranks = tuple(ranks) if ranks is not None else tuple(dict.fromkeys(r["dst"] for r in send_records))
    p = max(1, len(order_ranks))
    pos = {u: i for i, u in enumerate(order_ranks)}
    g = p if strategy is None else max(1, min(p, strategy.coalesce_group))

    def phase_of(rec):
        si = pos.get(rec["src"], 0)
        di = pos.get(rec["dst"], 0)
        return (di - si // g) % p

    return sorted(
        send_records,
        key=lambda rec: (
            rec.get("block", 0) if strategy is None else phase_of(rec),
            str(rec["dst"]),
            -dist.get((rec["src"], rec["dst"]), 0),
            rec.get("group", 0),
        ),
    )


@dataclass(frozen=True)
class DirectPhaseEdge:
    src: object
    dst: object
    cables: int
    rate_gbs: float
    latency_us: float


@dataclass(frozen=True)
class AcyclicDirectPhase:
    phase_idx: int
    peer_masks: dict[int, int]
    edges: tuple[DirectPhaseEdge, ...]
    bottleneck_bw_gbs: float
    max_hop: int


@dataclass(frozen=True)
class AcyclicDirectSchedule:
    phases: tuple[AcyclicDirectPhase, ...]
    covers_all_pairs: bool
    total_phases: int
    est_reduce_us: float
    flat_db_gather_us: float
    speedup_vs_flat: float


def _is_laminar_masks(masks: Sequence[int]) -> bool:
    distinct = tuple(set(masks))
    k = len(distinct)
    for i in range(k):
        a = distinct[i]
        for j in range(i + 1, k):
            b = distinct[j]
            inter = a & b
            if inter != 0 and inter != a and inter != b:
                return False
    return True


def _solve_phase_matching(
    known: list[int],
    direct_links: dict[tuple[int, int], DirectedLink],
    n: int,
) -> list[tuple[int, int, str, float, float]]:
    candidates: list[tuple[int, int, str, int, float, float]] = []
    for u in range(n):
        ku = known[u]
        for v in range(u + 1, n):
            kv = known[v]
            if ku == kv:
                continue
            inter = ku & kv
            if inter == 0:
                lk_uv = direct_links.get((u, v))
                lk_vu = direct_links.get((v, u))
                if lk_uv is not None and lk_vu is not None:
                    gain = ku.bit_count() + kv.bit_count()
                    bw = min(float(lk_uv.rate_gbs), float(lk_vu.rate_gbs))
                    lat = max(float(lk_uv.latency_us), float(lk_vu.latency_us))
                    candidates.append((u, v, "sym", gain, bw, lat))
            elif inter == ku:
                lk_vu = direct_links.get((v, u))
                if lk_vu is not None:
                    gain = kv.bit_count() - ku.bit_count()
                    candidates.append((u, v, "v2u", gain, float(lk_vu.rate_gbs), float(lk_vu.latency_us)))
            elif inter == kv:
                lk_uv = direct_links.get((u, v))
                if lk_uv is not None:
                    gain = ku.bit_count() - kv.bit_count()
                    candidates.append((u, v, "u2v", gain, float(lk_uv.rate_gbs), float(lk_uv.latency_us)))

    if not candidates:
        return []

    if n <= 8:
        adj_cands: list[list[int]] = [[] for _ in range(n)]
        for idx, (u, v, _mode, _gain, _bw, _lat) in enumerate(candidates):
            adj_cands[u].append(idx)

        best_key: tuple[int, int, float, float, float] | None = None
        best_pick: list[int] = []
        chosen: list[int] = []

        def _dfs(u_idx: int, used_mask: int, cur_known: list[int], tot_gain: int, n_sym: int, min_bw: float, sum_bw: float, max_lat: float) -> None:
            nonlocal best_key, best_pick
            while u_idx < n and (used_mask & (1 << u_idx)):
                u_idx += 1
            if u_idx >= n:
                if chosen and _is_laminar_masks(cur_known):
                    key = (tot_gain, n_sym, min_bw, sum_bw, -max_lat)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_pick = list(chosen)
                return

            # Option 1: match u_idx with an unused neighbor v > u_idx
            for cidx in adj_cands[u_idx]:
                u, v, mode, gain, bw, lat = candidates[cidx]
                if used_mask & (1 << v):
                    continue
                old_u, old_v = cur_known[u], cur_known[v]
                if mode == "sym":
                    merged = old_u | old_v
                    cur_known[u] = merged
                    cur_known[v] = merged
                elif mode == "v2u":
                    cur_known[u] = old_v
                else:
                    cur_known[v] = old_u
                chosen.append(cidx)
                _dfs(
                    u_idx + 1,
                    used_mask | (1 << u) | (1 << v),
                    cur_known,
                    tot_gain + gain,
                    n_sym + (1 if mode == "sym" else 0),
                    min(min_bw, bw),
                    sum_bw + bw,
                    max(max_lat, lat),
                )
                chosen.pop()
                cur_known[u], cur_known[v] = old_u, old_v

            # Option 2: leave u_idx unmatched in this phase
            _dfs(u_idx + 1, used_mask, cur_known, tot_gain, n_sym, min_bw, sum_bw, max_lat)

        _dfs(0, 0, list(known), 0, 0, math.inf, 0.0, 0.0)
        return [
            (candidates[i][0], candidates[i][1], candidates[i][2], candidates[i][4], candidates[i][5])
            for i in best_pick
        ]

    # Greedy laminar maximum-weight matching for |ranks| > 8
    ordered = sorted(
        candidates,
        key=lambda c: (-c[3], 0 if c[2] == "sym" else 1, -c[4], c[5], c[0], c[1]),
    )
    used_mask = 0
    cur_known = list(known)
    picked: list[tuple[int, int, str, float, float]] = []
    for u, v, mode, _gain, bw, lat in ordered:
        if used_mask & ((1 << u) | (1 << v)):
            continue
        old_u, old_v = cur_known[u], cur_known[v]
        if mode == "sym":
            merged = old_u | old_v
            cur_known[u] = merged
            cur_known[v] = merged
        elif mode == "v2u":
            cur_known[u] = old_v
        else:
            cur_known[v] = old_u
        if _is_laminar_masks(cur_known):
            used_mask |= (1 << u) | (1 << v)
            picked.append((u, v, mode, bw, lat))
        else:
            cur_known[u], cur_known[v] = old_u, old_v
    return picked


def _flat_db_gather_makespan_us(
    topology: TopologyGraph,
    rank_list: tuple[object, ...],
    msg_bytes: int,
    hop_alpha_us: float,
    db_gather_alpha_us: float,
) -> float:
    n = len(rank_list)
    if n <= 1 or msg_bytes <= 0:
        return 0.0
    dist = topology.hop_distances()
    max_hop = 0
    for u in rank_list:
        for v in rank_list:
            if u == v:
                continue
            d = dist.get((u, v))
            if d is None:
                return math.inf
            if d > max_hop:
                max_hop = d

    # Exact physical lower bound for flat all-to-all DB_GATHER:
    # 1. Per-rank egress/ingress carrying (n - 1) peer frames,
    # 2. Balanced bisection cut carrying |S| * |T| cross-cut frames.
    wire_us = 0.0
    for u in rank_list:
        cap = min(float(topology.egress_capacity(u)), float(topology.ingress_capacity(u)))
        if cap <= 0.0:
            return math.inf
        wire_us = max(wire_us, (float(n - 1) * float(msg_bytes)) / (cap * 1e3))

    mid = n // 2
    if mid > 0:
        if n <= 10:
            rest = rank_list[1:]
            for pick in combinations(rest, mid - 1):
                left = (rank_list[0],) + pick
                left_set = set(left)
                right = tuple(x for x in rank_list if x not in left_set)
                cut_bw = float(topology.max_flow(left, right))
                if not math.isfinite(cut_bw) or cut_bw <= 0.0:
                    return math.inf
                cut_bytes = float(len(left) * len(right)) * float(msg_bytes)
                wire_us = max(wire_us, cut_bytes / (cut_bw * 1e3))
        else:
            cut_bw = float(topology.max_flow(rank_list[:mid], rank_list[mid:]))
            if not math.isfinite(cut_bw) or cut_bw <= 0.0:
                return math.inf
            cut_bytes = float(mid * (n - mid)) * float(msg_bytes)
            wire_us = max(wire_us, cut_bytes / (cut_bw * 1e3))

    return float(max_hop) * float(hop_alpha_us) + float(db_gather_alpha_us) + wire_us


def solve_acyclic_direct_phases(
    topology: TopologyGraph,
    ranks: Sequence[int],
    msg_bytes: int = 8 * 1024 * 1024,
    dma_caps: Any = None,
    *,
    compute_us: float | None = None,
) -> AcyclicDirectSchedule:
    """Exact AOT k-phase 1-hop acyclic matching decomposition for non-clique topologies.

    Partitions an all-reduce / all-gather over ``ranks`` into disjoint 1-hop matching phases
    (``max_hop == 1`` on every phase), satisfying the direct-clique send-lane credit
    certificate and unlocking 4-strip fused ``DIRECT_RING`` overlap on non-clique fabrics.
    """
    rank_list = tuple(ranks)
    n = len(rank_list)
    if n <= 1:
        return AcyclicDirectSchedule(
            phases=(),
            covers_all_pairs=True,
            total_phases=0,
            est_reduce_us=0.0,
            flat_db_gather_us=0.0,
            speedup_vs_flat=1.0,
        )

    use_int_bits = all(
        isinstance(r, int) and not isinstance(r, bool) and 0 <= r < 31
        for r in rank_list
    )
    bit_of = [int(r) if use_int_bits else i for i, r in enumerate(rank_list)]

    direct_links: dict[tuple[int, int], DirectedLink] = {}
    for i, u in enumerate(rank_list):
        adj_u = topology.adj.get(u, {})
        for j, v in enumerate(rank_list):
            if i == j:
                continue
            lk = adj_u.get(v)
            if lk is not None and float(lk.rate_gbs) > 0.0:
                direct_links[(i, j)] = lk

    known = [1 << i for i in range(n)]
    full_mask = (1 << n) - 1
    phases: list[AcyclicDirectPhase] = []

    while any(k != full_mask for k in known):
        matching = _solve_phase_matching(known, direct_links, n)
        if not matching:
            break

        peer_masks: dict[int, int] = {bit_of[i]: (1 << bit_of[i]) for i in range(n)}
        phase_edges: list[DirectPhaseEdge] = []
        next_known = list(known)

        for u, v, mode, _bw, _lat in matching:
            bu, bv = bit_of[u], bit_of[v]
            peer_masks[bu] |= (1 << bv)
            peer_masks[bv] |= (1 << bu)
            if mode == "sym":
                lk_uv = direct_links[(u, v)]
                lk_vu = direct_links[(v, u)]
                phase_edges.append(
                    DirectPhaseEdge(
                        src=lk_uv.src,
                        dst=lk_uv.dst,
                        cables=int(lk_uv.cables),
                        rate_gbs=float(lk_uv.rate_gbs),
                        latency_us=float(lk_uv.latency_us),
                    )
                )
                phase_edges.append(
                    DirectPhaseEdge(
                        src=lk_vu.src,
                        dst=lk_vu.dst,
                        cables=int(lk_vu.cables),
                        rate_gbs=float(lk_vu.rate_gbs),
                        latency_us=float(lk_vu.latency_us),
                    )
                )
                merged = known[u] | known[v]
                next_known[u] = merged
                next_known[v] = merged
            elif mode == "v2u":
                lk_vu = direct_links[(v, u)]
                phase_edges.append(
                    DirectPhaseEdge(
                        src=lk_vu.src,
                        dst=lk_vu.dst,
                        cables=int(lk_vu.cables),
                        rate_gbs=float(lk_vu.rate_gbs),
                        latency_us=float(lk_vu.latency_us),
                    )
                )
                next_known[u] = known[v]
            else:
                lk_uv = direct_links[(u, v)]
                phase_edges.append(
                    DirectPhaseEdge(
                        src=lk_uv.src,
                        dst=lk_uv.dst,
                        cables=int(lk_uv.cables),
                        rate_gbs=float(lk_uv.rate_gbs),
                        latency_us=float(lk_uv.latency_us),
                    )
                )
                next_known[v] = known[u]

        known = next_known
        bn_bw = min(e.rate_gbs for e in phase_edges)
        phases.append(
            AcyclicDirectPhase(
                phase_idx=len(phases),
                peer_masks=peer_masks,
                edges=tuple(phase_edges),
                bottleneck_bw_gbs=round(bn_bw, 4),
                max_hop=1,
            )
        )

    covers_all = all(k == full_mask for k in known)
    k_phases = len(phases)

    page_bytes = int(getattr(dma_caps, "page_bytes", 4096)) if dma_caps is not None else 4096
    bulk_stride = int(getattr(dma_caps, "bulk_stride_pages", 8)) if dma_caps is not None else 8
    direct_ring_slots = int(getattr(dma_caps, "direct_ring_slots", 256)) if dma_caps is not None else 256
    gen_slots = int(getattr(dma_caps, "gen_slots", 4)) if dma_caps is not None else 4
    max_row_strips = int(getattr(dma_caps, "max_row_strips", 16)) if dma_caps is not None else 16
    hop_alpha_us = float(getattr(dma_caps, "hop_alpha_us", 3.5)) if dma_caps is not None else 3.5
    doorbell_alpha_us = float(getattr(dma_caps, "doorbell_alpha_us", 1.2)) if dma_caps is not None else 1.2
    db_gather_alpha_us = float(getattr(dma_caps, "db_gather_alpha_us", 8.0)) if dma_caps is not None else 8.0

    flat_us = _flat_db_gather_makespan_us(
        topology,
        rank_list,
        max(0, int(msg_bytes)),
        hop_alpha_us,
        db_gather_alpha_us,
    )

    if not covers_all or k_phases == 0:
        return AcyclicDirectSchedule(
            phases=tuple(phases),
            covers_all_pairs=False,
            total_phases=k_phases,
            est_reduce_us=math.inf,
            flat_db_gather_us=round(flat_us, 4) if math.isfinite(flat_us) else math.inf,
            speedup_vs_flat=0.0,
        )

    if msg_bytes <= 0:
        return AcyclicDirectSchedule(
            phases=tuple(phases),
            covers_all_pairs=True,
            total_phases=k_phases,
            est_reduce_us=0.0,
            flat_db_gather_us=0.0,
            speedup_vs_flat=1.0,
        )

    # Certificate-verified strip count S_c in {4, 2, 1} respecting ring-slot conservation
    # and Bulk8 divisibility (SPEC-parametric-aot-solver-closure.md §3.2).
    ppf = max(1, (int(msg_bytes) + max(1, page_bytes) - 1) // max(1, page_bytes))
    r_budget = max(1, (direct_ring_slots - 1) // max(1, gen_slots))
    strip_count = 1
    for cand_s in (4, 2, 1):
        if cand_s > max_row_strips or (k_phases * cand_s) > r_budget:
            continue
        if cand_s == 1 or ((ppf % cand_s) == 0 and ((ppf // cand_s) % max(1, bulk_stride)) == 0):
            strip_count = cand_s
            break

    # Closed-form S-strip cut-through pipeline across k 1-hop DIRECT_RING phases
    # overlapped against compute (exact shared-edge bottleneck serialization if any edge repeats).
    t_strip_list: list[float] = []
    edge_strip_load: dict[tuple[object, object], float] = {}
    for ph in phases:
        hop_lat = max(hop_alpha_us, max((e.latency_us for e in ph.edges), default=hop_alpha_us))
        t_wire_p = hop_lat + float(msg_bytes) / (max(1e-6, ph.bottleneck_bw_gbs) * 1e3)
        t_strip_p = (t_wire_p / float(strip_count)) + doorbell_alpha_us
        t_strip_list.append(t_strip_p)
        for e in ph.edges:
            key = (e.src, e.dst)
            edge_strip_load[key] = edge_strip_load.get(key, 0.0) + t_strip_p

    bottleneck_strip = max(max(t_strip_list), max(edge_strip_load.values(), default=0.0))
    t_comp_strip = (
        max(0.0, float(compute_us)) / float(strip_count)
        if compute_us is not None
        else t_strip_list[0]
    )
    est_reduce_us = sum(t_strip_list) + float(strip_count - 1) * max(0.0, bottleneck_strip - t_comp_strip)
    speedup = (
        (flat_us / est_reduce_us)
        if (math.isfinite(flat_us) and est_reduce_us > 0.0)
        else 0.0
    )

    return AcyclicDirectSchedule(
        phases=tuple(phases),
        covers_all_pairs=True,
        total_phases=k_phases,
        est_reduce_us=round(est_reduce_us, 4),
        flat_db_gather_us=round(flat_us, 4) if math.isfinite(flat_us) else math.inf,
        speedup_vs_flat=round(speedup, 4),
    )
