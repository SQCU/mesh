# SPDX-License-Identifier: Apache-2.0
"""Unified Single Page-Table Packing Solver & Asymmetric-Topology Ring Weight Ping-Pong.

Replaces fragmented nested sub-allocators (MG_BUF_ARENA + MG_BUF_TRANSIENT + private
wcodec_scratch/sdpa_scratch + static per-crossing DMA pages) with ONE single unified
page-table interval-packing solver over the full scope of DNN allocations:
  - Unrolled activation intermediates & destination-passed concat buffers
  - Per-op scratch (MoE grouped wcodec, paged mixed attention, Markov chain, sample/verify)
  - /mesh0 RDMA crossing frames
  - Ephemeral ring-offloaded / ping-ponged weight slices freed immediately on last_use
    and transmitted back from asymmetric-bandwidth peer nodes via MG_OP_WEIGHT_RING_FETCH.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .numerics_ir import (
    MG_BUF_PAGETABLE,
    MG_BUF_VIEW,
    MG_DTYPE_U32,
    MG_OP_ALLREDUCE,
    MG_OP_CROSSING_SUM_NORM,
    MG_OP_CROSSING_SUM_SCONV,
    MG_OP_CTRL_UP_GATE_NORM,
    MG_OP_DRAFT_GATHER_GQA_BWD,
    MG_OP_DRAFT_GATHER_GQA_BWD_CTX,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_EP_RDMA_COMBINE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_OP_HIER_SOFTMAX_REDUCE,
    MG_OP_KV_SDPA_DECODE,
    MG_OP_LINEAR_PUBLISH,
    MG_OP_LM_HEAD_TOPK_CE_BWD,
    MG_OP_MARKOV_CHAIN,
    MG_OP_MOE_GROUPED_WCODEC,
    MG_OP_MOE_GROUPED_WCODEC_PUBLISH,
    MG_OP_OPT_ADAMW,
    MG_OP_PAGED_MIXED_ATTENTION,
    MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
    MG_OP_STOCHASTIC_SAMPLE_VERIFY,
    MG_OP_VOCAB_ARGMAX,
    MG_OP_WCODEC_LINEAR,
    MG_OP_WCODEC_LINEAR_PUBLISH,
    MG_OP_WEIGHT_RING_FETCH,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from .hardware_model import DmaDriverCaps, TransportProfile, resolve_transport_profile
from .topology import TopologyGraph
from .wave_arena_ir import (
    BufferLifetime,
    CooperativePageTablePlan,
    CrossStepPageWindow,
    NodePageTablePlan,
    RingPingPongPlan,
    RingPingPongTransfer,
    pack_cooperative_page_table,
    pack_node_page_table,
    plan_cross_step_page_windows,
    solve_ring_pingpong_plan,
)


class AllocClass(str, Enum):
    ACTIVATION = "activation"
    OP_SCRATCH = "op_scratch"
    CROSSING_DMA = "crossing_dma"
    KV_CACHE = "kv_cache"
    WEIGHT_RESIDENT = "weight_resident"
    WEIGHT_RING_PINGPONG = "weight_ring_pingpong"


@dataclass(frozen=True)
class PageTableEntry:
    """One logical allocation packed into a contiguous physical page span of the single page table."""

    name: str
    alloc_class: AllocClass
    nbytes: int
    page_start: int
    page_count: int
    byte_offset: int
    first_wave: int
    last_wave: int
    donor_rank: int = -1
    prefetch_op_idx: int = -1
    first_op: int = -1
    last_op: int = -1


@dataclass(frozen=True)
class RingWeightTransfer:
    """Scheduled ring weight offload/ping-pong transfer for one weight tensor on one rank."""

    weight_name: str
    dst_rank: int
    donor_rank: int
    nbytes: int
    first_use_op: int
    last_use_op: int
    prefetch_op: int
    link_rate_gbs: float
    transfer_us: float
    hidden_compute_us: float
    exposed_us: float


@dataclass
class UnifiedPageTablePlan:
    """Complete single-page-table packing solution for one compiled graph on one rank."""

    page_bytes: int
    total_pages: int
    total_bytes: int
    raw_bytes: int
    entries: dict[str, PageTableEntry] = field(default_factory=dict)
    ring_transfers: tuple[RingWeightTransfer, ...] = ()
    scratch_bindings: dict[int, str] = field(default_factory=dict)  # op_idx -> scratch value name
    num_waves: int = 0
    crossing_dma_entries: int = 0
    crossing_peak_concurrent: int = 0

    @property
    def reuse_ratio(self) -> float:
        return (self.raw_bytes / self.total_bytes) if self.total_bytes > 0 else 1.0

    def validate(self) -> None:
        """Fail-closed verification that no two co-live allocations overlap in physical pages."""
        items = list(self.entries.values())
        for i in range(len(items)):
            a = items[i]
            if a.page_start < 0 or a.page_count <= 0 or (a.page_start + a.page_count) > self.total_pages:
                raise RuntimeError(
                    f"PageTableEntry {a.name!r} out of bounds: [{a.page_start}, +{a.page_count}) > {self.total_pages}"
                )
            if a.byte_offset != a.page_start * self.page_bytes:
                raise RuntimeError(f"PageTableEntry {a.name!r} misaligned offset {a.byte_offset}")
            for j in range(i + 1, len(items)):
                b = items[j]
                if a.first_op >= 0 and b.first_op >= 0:
                    disjoint = (
                        (a.last_wave < b.first_wave and a.last_op < b.first_op)
                        or (b.last_wave < a.first_wave and b.last_op < a.first_op)
                    )
                    overlaps = not disjoint
                else:
                    overlaps = a.first_wave <= b.last_wave and b.first_wave <= a.last_wave
                if overlaps:
                    a_end = a.page_start + a.page_count
                    b_end = b.page_start + b.page_count
                    if a.page_start < b_end and b.page_start < a_end:
                        raise RuntimeError(
                            f"PageTable collision between {a.name!r} (waves {a.first_wave}..{a.last_wave}, ops {a.first_op}..{a.last_op}, "
                            f"pages {a.page_start}..{a_end}) and {b.name!r} (waves {b.first_wave}..{b.last_wave}, ops {b.first_op}..{b.last_op}, "
                            f"pages {b.page_start}..{b_end})"
                        )


def _aln256(v: int) -> int:
    return (v + 255) & ~255


def _dma_xfer_us(nbytes: int, bw_gbs: float, caps: DmaDriverCaps) -> float:
    page_b = max(1, int(caps.page_bytes))
    bulk_p = max(1, int(caps.bulk_stride_pages))
    n_pages = max(1, (int(nbytes) + page_b - 1) // page_b)
    bulk_pushes = max(1, (n_pages + bulk_p - 1) // bulk_p)
    return (
        float(caps.hop_alpha_us)
        + float(1 + bulk_pushes) * float(caps.doorbell_alpha_us)
        + (float(nbytes) / (float(bw_gbs) * 1e9)) * 1e6
    )


def _topology_pair_bw_gbs(topology: TopologyGraph, u: Any, v: Any) -> float:
    flow = topology.max_flow([u], [v])
    if math.isfinite(flow) and flow > 0.0:
        return float(flow)
    lk = topology.adj.get(u, {}).get(v)
    return float(lk.rate_gbs) if lk is not None else 0.0


def op_scratch_nbytes(op: IRNode) -> int:
    """Exact byte size of internal op scratch (matching rdma/mesh-graph.mm) for unified page-table packing."""
    if op.kind in (MG_OP_MOE_GROUPED_WCODEC, MG_OP_MOE_GROUPED_WCODEC_PUBLISH):
        M, D, E, top_k, inter = int(op.u[0]), int(op.u[1]), int(op.u[2]), int(op.u[3]), int(op.u[7])
        total_slots = M * top_k
        max_tiles = E * ((M + 63) // 64 + 1)
        off = 0
        for sz in (
            M * E * 4,
            E * 4,
            (E + 1) * 4,
            total_slots * 4,
            total_slots * 4,
            total_slots * 4,
            total_slots * 4,
            total_slots * 4,
            max_tiles * 16,      # sizeof(mg_moe_work_tile) == 16
            2 * 16,              # 2 * sizeof(mg_indirect_dispatch_args)
            total_slots * inter * 2,
            total_slots * D * 2,
        ):
            off = _aln256(off + sz)
        return off
    if op.kind in (MG_OP_WCODEC_LINEAR, MG_OP_WCODEC_LINEAR_PUBLISH):
        # BF16/FP32 (0), NVFP4 (6), MXFP8 (7), or pre-rotated BlockSplit tiers (u[6]&1) use 0 scratch
        if int(op.u[3]) in (0, 6, 7) or (int(op.u[6]) & 1) != 0:
            return 0
        return _aln256(int(op.u[0]) * int(op.u[2]) * 2)
    if op.kind == MG_OP_PAGED_MIXED_ATTENTION:
        max_sp = 32 if int(op.u[2]) <= 2 else 16
        n_part = int(op.u[0]) * int(op.u[1]) * max_sp
        return _aln256(n_part * int(op.u[3]) * 4) + _aln256(n_part * 4) * 2
    if op.kind == MG_OP_ROUTER_SUBSPACE_ALLREDUCE:
        rows, dim, r_sub = int(op.u[1]), int(op.u[2]), int(op.u[3])
        return _aln256(rows * r_sub * 2) + _aln256(rows * 8) + _aln256(rows * (dim // 64) * 68)
    if op.kind == MG_OP_CTRL_UP_GATE_NORM:
        return 16 * 32768
    if op.kind == MG_OP_KV_SDPA_DECODE:
        bh, D, max_seq = int(op.u[0]) * int(op.u[1]), int(op.u[3]), int(op.u[4])
        if max_seq >= 1024 and bh <= 32:
            splits = min(32, max(1, 64 // max(bh, 1)))
        elif max_seq >= 512 and bh <= 8:
            splits = min(16, max(1, 32 // max(bh, 1)))
        else:
            splits = 1
        return _aln256(bh * splits * (D + 2) * 4) if splits > 1 else 0
    if op.kind == MG_OP_STOCHASTIC_SAMPLE_VERIFY:
        return 4096
    if op.kind == MG_OP_MARKOV_CHAIN:
        B_chk, V, R = min(int(op.u[0]), 8), int(op.u[2]), int(op.u[3])
        P_v = (V + 255) // 256
        off = 0
        for sz in (
            B_chk * R * 2,
            B_chk * R * 2,
            B_chk * R * 2,
            B_chk * 4,
            B_chk * 8 * 4,
            B_chk * P_v * 8 * 4,
            B_chk * P_v * 8 * 4,
        ):
            off = _aln256(off + sz)
        return off
    if op.kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX:
        n_ctx = int(op.u[6]) * int(op.u[3]) * int(op.u[4])
        return 2 * _aln256(n_ctx * 4) if n_ctx > 0 else 0
    return 0


def _compute_op_waves(graph: MeshIRGraph) -> tuple[list[int], int]:
    """Compute exact RAW/WAW/WAR concurrent wave index per IRNode (mirroring mesh-graph.mm)."""
    vals = graph.values

    def _root_range(nm: str) -> tuple[str, int, int]:
        cur = nm
        off = 0
        nb = max(1, vals[nm].nbytes) if nm in vals else 1
        while cur in vals and vals[cur].alias_of is not None:
            off += vals[cur].alias_byte_off
            cur = vals[cur].alias_of  # type: ignore[assignment]
        return cur, off, off + nb

    last_w: dict[str, list[tuple[int, int, int]]] = {}
    last_r: dict[str, list[tuple[int, int, int]]] = {}
    op_waves: list[int] = []
    max_w = 0

    def _qmax(lst: list[tuple[int, int, int]] | None, lo: int, hi: int) -> int:
        if not lst:
            return -1
        best = -1
        for a, b, w in lst:
            if a < hi and lo < b and w > best:
                best = w
        return best

    def _rec(tbl: dict[str, list[tuple[int, int, int]]], root: str, lo: int, hi: int, w: int) -> None:
        lst = tbl.setdefault(root, [])
        # Exact byte-range hazard tracking (zero 64-slice full-root collapse); prune subsumed intervals
        out_lst: list[tuple[int, int, int]] = []
        updated = False
        for a, b, old_w in lst:
            if a == lo and b == hi:
                out_lst.append((a, b, max(old_w, w)))
                updated = True
            elif a >= lo and b <= hi and old_w <= w:
                continue
            else:
                out_lst.append((a, b, old_w))
        if not updated:
            out_lst.append((lo, hi, w))
        lst[:] = out_lst

    for nd in graph.nodes:
        w = 0
        if nd.kind == MG_OP_WEIGHT_RING_FETCH:
            # Anchor ring weight prefetch to its scheduled position in the unrolled op stream
            # so physical pages from earlier layers are recycled rather than hoisted to wave 0!
            w = max_w + 1 if op_waves else 0
        r_rngs = [_root_range(nm) for nm in nd.inputs if nm is not None]
        w_rngs = [_root_range(nm) for nm in nd.outputs if nm is not None]
        for root, lo, hi in r_rngs:
            lw = _qmax(last_w.get(root), lo, hi)
            if lw >= 0:
                w = max(w, lw + 1)
        for root, lo, hi in w_rngs:
            lw = _qmax(last_w.get(root), lo, hi)
            lr = _qmax(last_r.get(root), lo, hi)
            if lw >= 0:
                w = max(w, lw + 1)
            if lr >= 0:
                w = max(w, lr + 1)
        op_waves.append(w)
        if w > max_w:
            max_w = w
        for root, lo, hi in r_rngs:
            _rec(last_r, root, lo, hi, w)
        for root, lo, hi in w_rngs:
            _rec(last_w, root, lo, hi, w)

    return op_waves, (max_w + 1 if op_waves else 0)


def solve_ring_weight_pingpong(
    topology: TopologyGraph,
    rank_to_node: dict[int, Any],
    weight_schedule: list[tuple[str, int, int, int, float]],
    *,
    ram_budget_bytes: dict[int, int],
    fixed_overhead_bytes: dict[int, int] | None = None,
    prefetch_lead_ops: int = 2,
    dma_caps: DmaDriverCaps | None = None,
) -> dict[int, list[RingWeightTransfer]]:
    """Asymmetric-bandwidth ring weight offload & complementary ping-pong solver.

    Delegates multi-round alternating eviction & donor selection to the canonical
    ``wave_arena_ir.solve_ring_pingpong_plan`` solver and decorates each transfer
    with ``DmaDriverCaps``-aware wire latency and op prefetch indices.
    """
    eff_caps = dma_caps if dma_caps is not None else DmaDriverCaps.from_live_mesh0()
    ranks = sorted(rank_to_node.keys())
    fixed = fixed_overhead_bytes or {r: 0 for r in ranks}
    transfers_by_rank: dict[int, list[RingWeightTransfer]] = {r: [] for r in ranks}
    total_w_bytes = sum(nb for _, nb, _, _, _ in weight_schedule)
    budgets = {r: ram_budget_bytes.get(r, 1 << 62) for r in ranks}
    if not weight_schedule or not any(fixed.get(r, 0) + total_w_bytes > budgets[r] for r in ranks):
        return transfers_by_rank

    pair_bw = {
        (src_r, dst_r): _topology_pair_bw_gbs(topology, rank_to_node[src_r], rank_to_node[dst_r])
        for src_r in ranks
        for dst_r in ranks
        if src_r != dst_r
    }
    weight_lifetimes = [
        BufferLifetime(
            buf_id=wn,
            size_bytes=max(0, int(nb)),
            def_step=max(0, int(f_op)),
            last_use_step=max(max(0, int(f_op)), int(l_op)),
            remat_cost_us=float(comp_us),
        )
        for wn, nb, f_op, l_op, comp_us in weight_schedule
    ]
    weight_meta = {
        wn: (idx, int(nb), int(f_op), int(l_op), float(comp_us))
        for idx, (wn, nb, f_op, l_op, comp_us) in enumerate(weight_schedule)
    }
    comp_map = {wn: float(comp_us) for wn, _, _, _, comp_us in weight_schedule}

    for dst_r in ranks:
        plan = solve_ring_pingpong_plan(
            weight_lifetimes,
            pair_bandwidth_gbs=pair_bw,
            rank_budget_bytes=budgets,
            fixed_overhead_bytes=fixed,
            target_rank=dst_r,
            compute_us_by_weight=comp_map,
            prefetch_lead_steps=prefetch_lead_ops,
        )
        ordered_trs = sorted(plan.transfers, key=lambda t: weight_meta[t.weight_id][0])
        for tr in ordered_trs:
            _idx, nb, f_op, l_op, comp_us = weight_meta[tr.weight_id]
            xfer_us = _dma_xfer_us(nb, tr.link_rate_gbs, eff_caps)
            transfers_by_rank[dst_r].append(
                RingWeightTransfer(
                    weight_name=tr.weight_id,
                    dst_rank=tr.dst_rank,
                    donor_rank=tr.donor_rank,
                    nbytes=nb,
                    first_use_op=f_op,
                    last_use_op=l_op,
                    prefetch_op=max(0, f_op - prefetch_lead_ops),
                    link_rate_gbs=tr.link_rate_gbs,
                    transfer_us=xfer_us,
                    hidden_compute_us=min(xfer_us, comp_us),
                    exposed_us=max(0.0, xfer_us - comp_us),
                )
            )
    return transfers_by_rank


def solve_unified_page_table(
    graph: MeshIRGraph,
    *,
    page_bytes: int | None = None,
    pack_op_scratch: bool = True,
    ring_transfers: tuple[RingWeightTransfer, ...] = (),
    absorb_kv_buffers: tuple[str, ...] = (),
    dma_caps: DmaDriverCaps | None = None,
) -> UnifiedPageTablePlan:
    """Pack ALL non-persistent activations, per-op scratch, and ring-offloaded weights into
    ONE single unified page table using Best-Fit Decreasing wave-interval coloring.

    Mutates ``graph`` cleanly:
      - Attaches explicit per-op scratch ``IRValue``s at ``op.inputs[11]`` (eliminating the
        separate private ``g->wcodec_scratch`` arena & artificial wave serialization lock).
      - Rewrites ring-offloaded weight references into ``MG_OP_WEIGHT_RING_FETCH`` + dynamic
        page-table slots whose physical pages are freed right after ``last_use_op``.
      - Records exact ``(page_start, page_count, byte_offset)`` in the returned plan and
        validates zero overlap across all co-live waves (fail-closed).
    """
    eff_caps = dma_caps if dma_caps is not None else DmaDriverCaps.from_live_mesh0()
    page_bytes = int(page_bytes) if (page_bytes is not None and int(page_bytes) > 0) else max(1, int(eff_caps.page_bytes))
    eff_gen_slots = max(1, int(eff_caps.gen_slots))
    vals = graph.values

    # 1. Inject MG_OP_WEIGHT_RING_FETCH ops for any ring-pingponged weights BEFORE wave analysis
    ring_slot_names: dict[str, RingWeightTransfer] = {}
    if ring_transfers:
        # Insert fetches in descending prefetch_op order so indices remain valid
        fetch_by_weight = {rt.weight_name: rt for rt in ring_transfers}
        # Map original placeholder weight name -> fetched ephemeral page-table slot name
        new_nodes: list[IRNode] = []
        inserts_before: dict[int, list[IRNode]] = {}
        for rt in ring_transfers:
            if rt.weight_name not in vals:
                continue
            wv = vals[rt.weight_name]
            slot_nm = f"{rt.weight_name}__ring_pt_slot"
            vals[slot_nm] = IRValue(
                slot_nm,
                wv.shape,
                wv.mg_dtype,
                wv.nbytes,
                buf_kind=MG_BUF_VIEW,
                is_persistent=False,
            )
            ring_slot_names[slot_nm] = rt
            fetch_op = IRNode(
                MG_OP_WEIGHT_RING_FETCH,
                wv.mg_dtype,
                inputs=[rt.weight_name],
                outputs=[slot_nm],
                u=[
                    max(0, int(rt.donor_rank)),
                    (wv.nbytes + page_bytes - 1) // page_bytes,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                attrs={"ring_transfer": rt},
            )
            inserts_before.setdefault(max(0, min(rt.prefetch_op, len(graph.nodes))), []).append(fetch_op)

        for i, nd in enumerate(graph.nodes):
            if i in inserts_before:
                new_nodes.extend(inserts_before[i])
            for k, inp in enumerate(nd.inputs):
                if inp is not None and inp in fetch_by_weight:
                    slot_nm = f"{inp}__ring_pt_slot"
                    if slot_nm in vals:
                        nd.inputs[k] = slot_nm
            new_nodes.append(nd)
        if len(graph.nodes) in inserts_before:
            new_nodes.extend(inserts_before[len(graph.nodes)])
        graph.nodes = new_nodes

    # 2. Attach explicit unified page-table scratch slices to EVERY op (zero secondary scratch buffers!)
    scratch_bindings: dict[int, str] = {}
    if pack_op_scratch:
        for oi, nd in enumerate(graph.nodes):
            sb = op_scratch_nbytes(nd)
            if sb <= 0:
                continue
            use_out1 = (nd.kind == MG_OP_PAGED_MIXED_ATTENTION) and ((int(nd.u[7]) & 128) != 0)
            if use_out1:
                if len(nd.outputs) >= 2 and nd.outputs[1] is not None:
                    continue
            else:
                if len(nd.inputs) >= 12 and nd.inputs[11] is not None:
                    continue
            snm = f"__pt_scratch_op_{oi}"
            vals[snm] = IRValue(
                snm,
                ((sb + 3) // 4,),
                MG_DTYPE_U32,
                sb,
                buf_kind=MG_BUF_VIEW,
                is_persistent=False,
            )
            if use_out1:
                while len(nd.outputs) < 2:
                    nd.outputs.append(None)
                nd.outputs[1] = snm
            else:
                while len(nd.inputs) < 12:
                    nd.inputs.append(None)
                nd.inputs[11] = snm
            scratch_bindings[oi] = snm

    # 3. Compute exact concurrent op waves & root-buffer wave liveness intervals
    op_waves, num_waves = _compute_op_waves(graph)

    def _root_alias(nm: str) -> str:
        cur = nm
        while cur in vals and vals[cur].alias_of is not None:
            cur = vals[cur].alias_of  # type: ignore[assignment]
        return cur

    first_w: dict[str, int] = {}
    last_w: dict[str, int] = {}
    first_op: dict[str, int] = {}
    last_op: dict[str, int] = {}
    for oi, nd in enumerate(graph.nodes):
        w = op_waves[oi]
        for nm in (*nd.outputs, *nd.inputs):
            if nm is None:
                continue
            r = _root_alias(nm)
            if r not in first_w or w < first_w[r]:
                first_w[r] = w
            if r not in last_w or w > last_w[r]:
                last_w[r] = w
            if r not in first_op or oi < first_op[r]:
                first_op[r] = oi
            if r not in last_op or oi > last_op[r]:
                last_op[r] = oi

    # 3b. Identify CROSSING_DMA buffers (zero-copy /mesh0 TX sources & EP rings) and extend their
    #     liveness through the next round-trip crossing wave so RDMA sends never race with page reuse.
    _CROSSING_OPS = {
        MG_OP_LINEAR_PUBLISH,
        MG_OP_WCODEC_LINEAR_PUBLISH,
        MG_OP_MOE_GROUPED_WCODEC_PUBLISH,
        MG_OP_ALLREDUCE,
        MG_OP_CROSSING_SUM_NORM,
        MG_OP_CROSSING_SUM_SCONV,
        MG_OP_ROUTER_SUBSPACE_ALLREDUCE,
        MG_OP_EP_RDMA_DISPATCH,
        MG_OP_EP_RDMA_COMBINE,
        MG_OP_HIER_SOFTMAX_REDUCE,
        MG_OP_VOCAB_ARGMAX,
    }
    crossing_dma_roots: set[str] = set()
    extended_horizon_roots: set[str] = set()
    crossing_op_waves: list[tuple[int, int]] = []  # (op_idx, wave)
    for oi, nd in enumerate(graph.nodes):
        if nd.kind not in _CROSSING_OPS and nd.crossing_spec is None:
            continue
        is_pub_only = (nd.kind == MG_OP_ALLREDUCE and len(nd.u) > 4 and int(nd.u[4]) == 1)
        is_pairwise = int(nd.attrs.get("crossing_peer_mask", 0)) != 0
        if not is_pub_only:
            crossing_op_waves.append((oi, op_waves[oi]))
        if nd.kind in (MG_OP_LINEAR_PUBLISH, MG_OP_WCODEC_LINEAR_PUBLISH, MG_OP_MOE_GROUPED_WCODEC_PUBLISH):
            if nd.outputs and nd.outputs[0] is not None:
                rt = _root_alias(nd.outputs[0])
                crossing_dma_roots.add(rt)
                if is_pairwise:
                    extended_horizon_roots.add(rt)
        elif nd.kind in (MG_OP_ALLREDUCE, MG_OP_CROSSING_SUM_NORM, MG_OP_CROSSING_SUM_SCONV, MG_OP_ROUTER_SUBSPACE_ALLREDUCE):
            if nd.inputs and nd.inputs[0] is not None:
                rt = _root_alias(nd.inputs[0])
                crossing_dma_roots.add(rt)
                if is_pairwise or is_pub_only:
                    extended_horizon_roots.add(rt)
        elif nd.kind in (MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE):
            if len(nd.inputs) > 3 and nd.inputs[3] is not None:
                crossing_dma_roots.add(_root_alias(nd.inputs[3]))
        elif nd.kind == MG_OP_HIER_SOFTMAX_REDUCE:
            for k in (0, 2, 4):
                if k < len(nd.inputs) and nd.inputs[k] is not None:
                    crossing_dma_roots.add(_root_alias(nd.inputs[k]))
        elif nd.kind == MG_OP_VOCAB_ARGMAX:
            if len(nd.outputs) > 2 and nd.outputs[2] is not None:
                crossing_dma_roots.add(_root_alias(nd.outputs[2]))
            elif nd.inputs and nd.inputs[0] is not None:
                crossing_dma_roots.add(_root_alias(nd.inputs[0]))

    # Extend each CROSSING_DMA root's liveness to the causal sync wave (1 crossing wave for global
    # all-to-all; gen_slots distinct crossing waves for pairwise peer_mask or split async PUB/WAIT phases).
    # The final crossing wraps cyclically into Wave 0..first_crossing_wave of the next step so
    # zero-copy /mesh0 page-table DMA is provably race-free across pipelined multi-step runs!
    first_crossing_wave = min((cw for _coi, cw in crossing_op_waves), default=0)
    cyclic_wrap_roots: set[str] = set()
    for r in crossing_dma_roots:
        if r not in last_w:
            continue
        cur_lw = last_w[r]
        cur_lo = last_op[r]
        need_h = eff_gen_slots if r in extended_horizon_roots else 1
        seen_w: list[tuple[int, int]] = []
        for coi, cw in crossing_op_waves:
            if cw > cur_lw and (not seen_w or cw > seen_w[-1][1]):
                seen_w.append((coi, cw))
                if len(seen_w) >= need_h:
                    break
        if len(seen_w) >= need_h:
            next_c = seen_w[-1]
            last_w[r] = max(cur_lw, next_c[1])
            last_op[r] = max(cur_lo, next_c[0])
        else:
            last_w[r] = max(cur_lw, max(0, num_waves - 1))
            last_op[r] = max(cur_lo, max(0, len(graph.nodes) - 1))
            cyclic_wrap_roots.add(r)

    # Peak concurrent crossings in any single wave (replaces blind kCrossingRing=8 heuristic)
    wave_cross_counts: dict[int, int] = {}
    for _coi, cw in crossing_op_waves:
        wave_cross_counts[cw] = wave_cross_counts.get(cw, 0) + 1
    crossing_peak_concurrent = max(wave_cross_counts.values(), default=0)

    # 4. Collect all packable root allocations (activations, op scratch, crossing DMA, ring-pingpong weights)
    pack_items: list[tuple[str, AllocClass, int, int, int, int, int, int]] = []
    raw_bytes = 0
    crossing_dma_count = 0
    for nm, tv in vals.items():
        if tv.is_persistent or tv.alias_of is not None or tv.buf_id >= 0 or nm not in first_w:
            continue
        nb = max(64, int(tv.nbytes))
        pg_cnt = (nb + page_bytes - 1) // page_bytes
        raw_bytes += pg_cnt * page_bytes
        if nm in ring_slot_names:
            acls = AllocClass.WEIGHT_RING_PINGPONG
        elif nm in crossing_dma_roots:
            acls = AllocClass.CROSSING_DMA
            crossing_dma_count += 1
        elif nm.startswith("__pt_scratch_op_"):
            acls = AllocClass.OP_SCRATCH
        else:
            acls = AllocClass.ACTIVATION
        pack_items.append((nm, acls, nb, pg_cnt, first_w[nm], last_w[nm], first_op[nm], last_op[nm]))

    # Best-Fit Decreasing by page count (ties broken by earliest wave) — single unified page table!
    pack_items.sort(key=lambda it: (-it[3], it[4], it[6], it[0]))

    placed: list[PageTableEntry] = []
    entries: dict[str, PageTableEntry] = {}
    total_pages = 0

    for nm, acls, nb, pg_cnt, fw, lw, fo, lo in pack_items:
        busy: list[tuple[int, int]] = []
        nm_wraps = nm in cyclic_wrap_roots
        for p in placed:
            # Physical pages may only be reused when BOTH wave order AND sequential op-index order
            # are strictly disjoint in the same direction (sound in both sequential & concurrent wave modes,
            # and prevents mesh-graph.mm's sequential hazard builder from introducing false RAW clobbers).
            disjoint = (p.last_wave < fw and p.last_op < fo) or (lw < p.first_wave and lo < p.first_op)
            if disjoint and nm_wraps and p.first_wave <= first_crossing_wave:
                disjoint = False
            if disjoint and (p.name in cyclic_wrap_roots) and fw <= first_crossing_wave:
                disjoint = False
            if not disjoint:
                busy.append((p.page_start, p.page_start + p.page_count))
        busy.sort()
        # Find tightest gap >= pg_cnt (Best-Fit)
        best_start = -1
        best_gap = 1 << 62
        cur_pg = 0
        for b_lo, b_hi in busy:
            if b_lo > cur_pg:
                gap = b_lo - cur_pg
                if gap >= pg_cnt and gap < best_gap:
                    best_start = cur_pg
                    best_gap = gap
            if b_hi > cur_pg:
                cur_pg = b_hi
        if best_start < 0:
            best_start = cur_pg
        rt = ring_slot_names.get(nm)
        ent = PageTableEntry(
            name=nm,
            alloc_class=acls,
            nbytes=nb,
            page_start=best_start,
            page_count=pg_cnt,
            byte_offset=best_start * page_bytes,
            first_wave=fw,
            last_wave=lw,
            donor_rank=rt.donor_rank if rt is not None else -1,
            prefetch_op_idx=rt.prefetch_op if rt is not None else -1,
            first_op=fo,
            last_op=lo,
        )
        placed.append(ent)
        entries[nm] = ent
        if best_start + pg_cnt > total_pages:
            total_pages = best_start + pg_cnt

    # 4. Optionally absorb persistent KV cache pools into the SAME single page table (AllocClass.KV_CACHE)
    for kv_nm in absorb_kv_buffers:
        if kv_nm not in vals or kv_nm in entries:
            continue
        kv_v = vals[kv_nm]
        kv_nb = max(1, kv_v.nbytes)
        kv_pgs = (kv_nb + page_bytes - 1) // page_bytes
        ent = PageTableEntry(
            name=kv_nm,
            alloc_class=AllocClass.KV_CACHE,
            nbytes=kv_nb,
            page_start=total_pages,
            page_count=kv_pgs,
            byte_offset=total_pages * page_bytes,
            first_wave=0,
            last_wave=max(0, num_waves - 1),
            first_op=0,
            last_op=max(0, len(graph.nodes) - 1),
        )
        entries[kv_nm] = ent
        total_pages += kv_pgs
        raw_bytes += kv_pgs * page_bytes

    plan = UnifiedPageTablePlan(
        page_bytes=page_bytes,
        total_pages=total_pages,
        total_bytes=total_pages * page_bytes,
        raw_bytes=raw_bytes,
        entries=entries,
        ring_transfers=tuple(ring_transfers),
        scratch_bindings=scratch_bindings,
        num_waves=num_waves,
        crossing_dma_entries=crossing_dma_count,
        crossing_peak_concurrent=crossing_peak_concurrent,
    )
    plan.validate()
    graph.pass_log.append(
        f"UnifiedPageTableSolver(entries={len(entries)}, pages={total_pages}, "
        f"peak_mb={plan.total_bytes / 1e6:.2f}, raw_mb={raw_bytes / 1e6:.2f}, "
        f"reuse={plan.reuse_ratio:.2f}x, scratch_ops={len(scratch_bindings)}, "
        f"crossing_dma={crossing_dma_count}, ring_weights={len(ring_transfers)}, kv_absorbed={len(absorb_kv_buffers)})"
    )
    return plan


@dataclass(frozen=True)
class PolyhedralCrossStepSchedule:
    """Affine cross-step schedule (Feautrier / Pluto) coupling verify(t), draft(t), and ring prefetches."""

    verify_page_range: tuple[int, int]
    draft_page_range: tuple[int, int]
    draft_overlaps_verify: bool
    ring_prefetch_lead_ops: dict[str, int]
    total_shared_pages: int


def _probe_live_mesh0_bottleneck_bw_gbs() -> float | None:
    try:
        from .bridge import probe_live_mesh0_stat
        stat = probe_live_mesh0_stat()
    except Exception:
        return None
    if not isinstance(stat, dict) or not stat.get("up"):
        return None
    m = stat.get("map")
    pair_bw: dict[tuple[int, int], float] = {}
    if isinstance(m, dict):
        for e in (m.get("links") or ()):
            if not isinstance(e, (list, tuple)) or len(e) < 3:
                continue
            bps = float(e[2]) if e[2] is not None else 0.0
            if bps <= 0.0:
                continue
            tr = str(e[3]) if (len(e) >= 4 and e[3] is not None) else "ibv"
            pair = (min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1])))
            pair_bw[pair] = pair_bw.get(pair, 0.0) + float(resolve_transport_profile(bps, tr).rate_gbs)
    if pair_bw:
        return min(pair_bw.values())
    peers = stat.get("peers") or ()
    peer_rates: list[float] = []
    for pr in peers:
        if not isinstance(pr, dict):
            continue
        bw = pr.get("bandwidth")
        if bw is not None and float(bw) > 0.0:
            tr = str(pr.get("transport") or "ibv")
            peer_rates.append(float(resolve_transport_profile(float(bw), tr).rate_gbs))
    return min(peer_rates) if peer_rates else None


def plan_polyhedral_cross_step_schedule(
    verify_plan: UnifiedPageTablePlan,
    draft_plan: UnifiedPageTablePlan,
    *,
    topology: TopologyGraph | None = None,
    fabric: Any = None,
    layer_compute_ms: float | None = None,
    ring_transfers: tuple[RingWeightTransfer, ...] = (),
    dma_caps: DmaDriverCaps | None = None,
    transport_profile: TransportProfile | None = None,
) -> PolyhedralCrossStepSchedule:
    """Compute exact disjoint page-table partitions for concurrent verify(t) || draft_ctx(t-1)/draft_blk(t)
    and exact max-flow bandwidth-derived affine prefetch lead distances for ring-pingponged weights."""
    eff_caps = (
        dma_caps
        if dma_caps is not None
        else (
            DmaDriverCaps.from_transport_profile(transport_profile)
            if transport_profile is not None
            else (getattr(fabric, "dma_caps", None) if fabric is not None else None)
            or DmaDriverCaps.from_live_mesh0()
        )
    )
    v_pages, d_pages = int(verify_plan.total_pages), int(draft_plan.total_pages)
    lead_map: dict[str, int] = {}
    fallback_bw: float | None = None
    if fabric is not None and getattr(fabric, "links", None):
        link_bws = [float(lk.effective_bw_gbs()) for lk in fabric.links if float(lk.effective_bw_gbs()) > 0.0]
        if link_bws:
            fallback_bw = min(link_bws)
    elif topology is not None and getattr(topology, "links", None):
        link_bws = [float(lk.rate_gbs) for lk in topology.links if float(lk.rate_gbs) > 0.0]
        if link_bws:
            fallback_bw = min(link_bws)
    elif transport_profile is not None and float(transport_profile.rate_gbs) > 0.0:
        fallback_bw = float(transport_profile.rate_gbs)
    live_bw_probed = False
    pos_comp_us = [float(rt.hidden_compute_us) for rt in ring_transfers if float(rt.hidden_compute_us) > 0.0]
    default_layer_ms = (
        (sum(pos_comp_us) / float(len(pos_comp_us))) / 1000.0
        if pos_comp_us
        else max(0.05, float(eff_caps.hop_alpha_us) * 0.02)
    )
    for rt in ring_transfers:
        bw_gbs: float | None = max(0.1, float(rt.link_rate_gbs)) if float(rt.link_rate_gbs) > 0.0 else None
        if fabric is not None:
            paths = fabric.max_flow_paths((int(rt.donor_rank),), (int(rt.dst_rank),))
            if paths:
                bw_gbs = max(0.1, sum(bw for _, bw in paths))
        elif topology is not None:
            topo_bw = _topology_pair_bw_gbs(topology, rt.donor_rank, rt.dst_rank)
            if topo_bw > 0.0:
                bw_gbs = max(0.1, topo_bw)
        if bw_gbs is None:
            if fallback_bw is None and not live_bw_probed:
                fallback_bw = _probe_live_mesh0_bottleneck_bw_gbs()
                live_bw_probed = True
            if fallback_bw is not None and fallback_bw > 0.0:
                bw_gbs = max(0.1, fallback_bw)
            else:
                raise ValueError(
                    f"Cannot resolve link bandwidth for ring transfer {rt.weight_name!r}; "
                    "pass fabric, topology, transport_profile, positive RingWeightTransfer.link_rate_gbs, "
                    "or run on a live /mesh0 fabric"
                )
        xfer_ms = _dma_xfer_us(int(rt.nbytes), bw_gbs, eff_caps) / 1000.0
        eff_layer_ms = (
            float(layer_compute_ms)
            if (layer_compute_ms is not None and float(layer_compute_ms) > 0.0)
            else (
                float(rt.hidden_compute_us) / 1000.0
                if float(rt.hidden_compute_us) > 0.0
                else default_layer_ms
            )
        )
        lead_map[rt.weight_name] = max(1, int(math.ceil(xfer_ms / max(eff_layer_ms, 0.01))))
    return PolyhedralCrossStepSchedule(
        verify_page_range=(0, v_pages),
        draft_page_range=(v_pages, v_pages + d_pages),
        draft_overlaps_verify=True,
        ring_prefetch_lead_ops=lead_map,
        total_shared_pages=v_pages + d_pages,
    )


__all__ = [
    "AllocClass",
    "CooperativePageTablePlan",
    "CrossStepPageWindow",
    "NodePageTablePlan",
    "PageTableEntry",
    "PolyhedralCrossStepSchedule",
    "RingPingPongPlan",
    "RingPingPongTransfer",
    "RingWeightTransfer",
    "UnifiedPageTablePlan",
    "op_scratch_nbytes",
    "pack_cooperative_page_table",
    "pack_node_page_table",
    "plan_cross_step_page_windows",
    "plan_polyhedral_cross_step_schedule",
    "solve_ring_pingpong_plan",
    "solve_ring_weight_pingpong",
    "solve_unified_page_table",
]
