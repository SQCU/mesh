# SPDX-License-Identifier: Apache-2.0
"""Verification suite for Checklist 01: Unified Distributed TileSet->TileSet Morphism,
Joint Schedule Solvers, Persistent Backend Lowering, Linear-Logic Discharge & Page Table Slabs.
"""

from __future__ import annotations

from dataclasses import replace
import random
import sys
from typing import Any

import pytest
import torch

from mesh_compiler import numerics_ir as nir
from mesh_compiler.abi_schema import Sm120GraphOpKind
from mesh_compiler.air_emitter import AirModuleBuilder, _emit_air_pub_epilogue_ir
from mesh_compiler.algebra import (
    AFFINE_SCAN_COMBINE_IR,
    ContractOp,
    PointwiseOp,
    SUM_COMBINE_IR,
    TransferOp,
    scalar_expr_from_op,
)
from mesh_compiler.basis_gauge_types import SyncDomainKind
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.fabric_flow_ir import (
    ExecutionTransport,
    InterconnectFabric,
    InterconnectLink,
    OuterAxisFissionPlan,
    Placement as FabricPlacement,
    StageParticipantSubsetPlan,
    StratumPlacementPlan,
    StratumRankAssignment,
    solve_collective_execution_plan,
)
from mesh_compiler.graph_lowering_dp import compile_to_solved_tile_graph
from mesh_compiler.hardware_model import air_capability_for_node, get_node_arch
from mesh_compiler.numerics_ir import IRNode, IRValue, MeshIRGraph
from mesh_compiler.sm120_backend import CompiledSM120MeshGraph
from mesh_compiler.sm120_tc_jit import _emit_tc_gemm_group_publish_epilogue
from mesh_compiler.solved_graph_executor import (
    apply_discharged_transfer_plans,
    discharge_transfer_receipt,
    inject_outer_fission_metadata,
    resolve_compiled_schedule,
)
from mesh_compiler.solver_ledger import SCOPE_EXECUTION_BACKEND, SolverLedger
from mesh_compiler.tile_monoid_ir import LayoutMorphism
from mesh_compiler.tile_morphism_ir import (
    DistributedTileSet,
    Fiber,
    Hop,
    Key,
    Locus,
    MonoidSpecLaw,
    Occ,
    PhysicalRegion,
    Placement,
    RegionEffects,
    RoutingHypergraph,
    ScheduledTileMorphism,
    SyncGroup,
    Synchronization,
    Term,
    TileFiberState,
    TileIndexSpace,
    TileMorphism,
    TileMorphismError,
    Traversal,
    VisibilityScope,
    compose_tile_morphisms,
    price_quotient_epoch_makespan,
    solve_cta_swizzle_traversal,
    solve_fission_traversal_epochs,
    solve_steiner_placement_and_routing,
    solve_sync_group_quotient,
    verify_scheduled_tile_morphism,
)


def _make_chain_morphism(
    name: str,
    in_ver: int,
    in_port: str,
    out_ver: int,
    out_port: str,
    n_in: int,
    n_out: int,
    edges: list[tuple[int, list[int]]],
    *,
    region_reads: frozenset[Key] = frozenset(),
    region_writes: frozenset[Key] = frozenset(),
) -> TileMorphism:
    fstate = TileFiberState()
    loc0 = Locus(0, 0, "COMPUTE_CU", "HBM_UNIFIED")
    in_sp = TileIndexSpace(axes=("m",), strata_extents=((n_in,),), tile_shape=(16,))
    out_sp = TileIndexSpace(axes=("m",), strata_extents=((n_out,),), tile_shape=(16,))
    dom_keys = [(in_ver, in_port, (0, i)) for i in range(n_in)]
    cod_keys = [(out_ver, out_port, (0, j)) for j in range(n_out)]
    dom = DistributedTileSet(
        spaces={(in_ver, in_port): in_sp},
        states={k: fstate for k in dom_keys},
        owners={k: frozenset({loc0}) for k in dom_keys},
    )
    cod = DistributedTileSet(
        spaces={(out_ver, out_port): out_sp},
        states={k: fstate for k in cod_keys},
        owners={k: frozenset({loc0}) for k in cod_keys},
    )
    mon = MonoidSpecLaw.from_combine_ir(SUM_COMBINE_IR)
    fibers: dict[Key, Fiber[Any]] = {}
    for o_idx, src_list in edges:
        okey: Key = (out_ver, out_port, (0, o_idx))
        terms: tuple[Term[Any], ...] = tuple(
            Term(
                occurrence=f"{name}_o{o_idx}_t{ti}",
                reads=((in_ver, in_port, (0, s_idx)),),
                lift_op=f"op_{name}",
            )
            for ti, s_idx in enumerate(src_list)
        )
        fibers[okey] = Fiber(terms=terms, monoid=mon)
    return TileMorphism(
        name=name,
        dom=dom,
        cod=cod,
        fibers=fibers,
        effects=RegionEffects(reads=region_reads, writes=region_writes),
    )


# ---------------------------------------------------------------------------
# Checklist 01 L21: Algebraic PBT for compose_tile_morphisms & deadlock check
# ---------------------------------------------------------------------------

def test_compose_tile_morphisms_associativity_pbt() -> None:
    """PBT: (f3 o f2) o f1 == f3 o (f2 o f1) on boundary causality, ports, and read multiplicity."""
    for seed in range(20):
        rng = random.Random(1000 + seed)
        n0, n1, n2, n3 = (rng.randint(2, 4) for _ in range(4))
        e1 = [(j, [rng.randrange(n0) for _ in range(rng.randint(1, 2))]) for j in range(n1)]
        e2 = [(k, [rng.randrange(n1) for _ in range(rng.randint(1, 2))]) for k in range(n2)]
        e3 = [(m, [rng.randrange(n2) for _ in range(rng.randint(1, 2))]) for m in range(n3)]
        f1 = _make_chain_morphism(f"f1_{seed}", 0, "p0", 1, "p1", n0, n1, e1)
        f2 = _make_chain_morphism(f"f2_{seed}", 1, "p1", 2, "p2", n1, n2, e2)
        f3 = _make_chain_morphism(f"f3_{seed}", 2, "p2", 3, "p3", n2, n3, e3)

        lhs = compose_tile_morphisms(compose_tile_morphisms(f1, f2), f3)
        rhs = compose_tile_morphisms(f1, compose_tile_morphisms(f2, f3))

        assert set(lhs.dom.spaces.keys()) == set(rhs.dom.spaces.keys()) == {(0, "p0")}
        assert set(lhs.cod.spaces.keys()) == set(rhs.cod.spaces.keys()) == {(3, "p3")}
        assert lhs.boundary_causality() == rhs.boundary_causality()

        # Verify exact path multiplicity from every output key to every domain key agrees!
        def _path_mult(tm: TileMorphism, okey: Key) -> dict[Key, int]:
            counts: dict[Key, int] = {}
            def _walk(k: Key) -> None:
                fib = tm.fibers.get(k)
                if fib is None:
                    counts[k] = counts.get(k, 0) + 1
                    return
                for t in fib.terms:
                    for rk in t.reads:
                        _walk(rk)
            _walk(okey)
            return counts

        for ok in lhs.cod.all_keys():
            assert _path_mult(lhs, ok) == _path_mult(rhs, ok)


def test_compose_tile_morphisms_double_read_multiplicity_preservation() -> None:
    """Double-read fibers reading the same tile occurrence twice retain 2 distinct TermIds."""
    f1 = _make_chain_morphism("prod", 0, "x", 1, "mid", 2, 1, [(0, [0, 1])])
    # Consumer reads mid[0] TWICE in two distinct terms (e.g. mid[0] + mid[0])
    f2 = _make_chain_morphism("double_read", 1, "mid", 2, "y", 1, 1, [(0, [0, 0])])
    comp = compose_tile_morphisms(f1, f2)
    y_key: Key = (2, "y", (0, 0))
    y_fib = comp.fibers[y_key]
    assert len(y_fib.terms) == 2
    assert len({t.occurrence for t in y_fib.terms}) == 2
    # Both reads point to the same upstream mid fiber (which reads x[0] and x[1])
    mid_reads = y_fib.read_keys()
    assert len(mid_reads) == 2 and mid_reads[0] == mid_reads[1]
    assert len(comp.fibers[mid_reads[0]].terms) == 2


def test_coarsening_quotient_cycle_with_retire_after_rejected() -> None:
    """Coarsening q passes without retire_after and fails ONLY when retire_after closes the cycle."""
    f = _make_chain_morphism("cyc", 0, "x", 1, "y", 3, 3, [(0, [0]), (1, [1]), (2, [2])])
    k0: Key = (1, "y", (0, 0))
    k1: Key = (1, "y", (0, 1))
    k2: Key = (1, "y", (0, 2))
    o0: Occ = (k0, 0, "compute")
    o1: Occ = (k1, 0, "compute")
    o2: Occ = (k2, 0, "compute")
    loc0 = Locus(0, 0, "COMPUTE_CU", "HBM_UNIFIED")
    loc1 = Locus(0, 1, "COMPUTE_CU", "HBM_UNIFIED")
    loc2 = Locus(0, 2, "COMPUTE_CU", "HBM_UNIFIED")
    lay = LayoutMorphism((1,), (1,), 2)
    reg0 = PhysicalRegion("arena_slot0", 0, 256, version=0)
    reg_b = PhysicalRegion("arena_slot1", 256, 256, version=0)
    reg1 = PhysicalRegion("arena_slot0", 0, 256, version=1)
    place = Placement(
        at={o0: loc0, o1: loc1, o2: loc2},
        routes={},
        layout={o0: lay, o1: lay, o2: lay},
        allocation={o0: reg0, o1: reg_b, o2: reg1},
    )
    trav = Traversal(rank={o0: 0, o1: 1, o2: 2})
    g0: SyncGroup = (SyncDomainKind.COMPUTE_BARRIER, 0, 0, 0)
    g1: SyncGroup = (SyncDomainKind.COMPUTE_BARRIER, 0, 0, 1)
    g2: SyncGroup = (SyncDomainKind.COMPUTE_BARRIER, 0, 0, 2)

    # Fine-grained (g0 -> g1 -> g2): arena_slot0 v0 retires after g1, reused by o2 in g2 -> ACYCLIC!
    sync_fine = Synchronization(
        group={o0: g0, o1: g1, o2: g2},
        quotient_dag=((g0, g1), (g1, g2)),
        waits=((o1, g0),),
        scope={g0: VisibilityScope.DEVICE, g1: VisibilityScope.DEVICE, g2: VisibilityScope.DEVICE},
        retire_after=((("arena_slot0", 0), g1),),
    )
    verify_scheduled_tile_morphism(ScheduledTileMorphism(f, place, trav, sync_fine))

    # Coarsen q by merging g1 and g2 into g12 (quotient_dag=(g0, g12), NO self-loop, NO opposing waits):
    # (a) WITHOUT retire_after -> MUST PASS!
    g12: SyncGroup = (SyncDomainKind.COMPUTE_BARRIER, 0, 0, 12)
    sync_coarsened_no_retire = Synchronization(
        group={o0: g0, o1: g12, o2: g12},
        quotient_dag=((g0, g12),),
        waits=((o1, g0),),
        scope={g0: VisibilityScope.DEVICE, g12: VisibilityScope.DEVICE},
        retire_after=(),
    )
    verify_scheduled_tile_morphism(ScheduledTileMorphism(f, place, trav, sync_coarsened_no_retire))

    # (b) WITH retire_after=(("arena_slot0", 0), g12) -> adds g12 -> o2 while o2 -> g12, closing the ONLY cycle!
    sync_coarsened_with_retire = Synchronization(
        group={o0: g0, o1: g12, o2: g12},
        quotient_dag=((g0, g12),),
        waits=((o1, g0),),
        scope={g0: VisibilityScope.DEVICE, g12: VisibilityScope.DEVICE},
        retire_after=((("arena_slot0", 0), g12),),
    )
    with pytest.raises(TileMorphismError, match="cycle"):
        verify_scheduled_tile_morphism(ScheduledTileMorphism(f, place, trav, sync_coarsened_with_retire))


# ---------------------------------------------------------------------------
# Checklist 01 L25: Steiner placement & routing over arbitrary link graphs
# ---------------------------------------------------------------------------

def test_steiner_routing_non_pow2_c2_interval_scans() -> None:
    """Non-power-of-two C2 interval scans (W=3,5,6,7,12) produce contiguous adjacent intervals."""
    mon_c2 = MonoidSpecLaw.from_combine_ir(AFFINE_SCAN_COMBINE_IR)
    for ws in (3, 5, 6, 7, 12):
        loci = tuple(Locus(r, 0, "COMPUTE_CU", "HBM_UNIFIED") for r in range(ws))
        links = tuple(
            (loci[u], loci[v], 40.0, 2.0, f"l_{u}_{v}")
            for u in range(ws) for v in range(ws) if u != v
        )
        for direction in ("forward", "reverse"):
            sol = solve_steiner_placement_and_routing(
                loci, links, demand_mode="affine_scan", payload_bytes=65536, monoid=mon_c2, scan_direction=direction,
            )
            assert sol.strategy == "c2_interval_tree"
            assert sol.hypergraph.hops
            assert sol.hypergraph.fold_vertices
            for fv in sol.hypergraph.fold_vertices:
                assert len(fv.input_intervals) == 2
                (a0, a1), (b0, b1) = fv.input_intervals
                assert a0 < a1 and b0 < b1
                assert a1 == b0, f"Non-adjacent C2 interval fold ({a0},{a1}) + ({b0},{b1}) for W={ws} dir={direction}"


def test_steiner_routing_arbitrary_topologies_relay_and_subgroups() -> None:
    """Arbitrary link graphs: relay switch bridge and heterogeneous 2-island subgroup tree."""
    mon_sum = MonoidSpecLaw.from_combine_ir(SUM_COMBINE_IR)

    # 1) Relay switch topology: nodes 0 and 1 can ONLY communicate through relay hub 99
    l0 = Locus(0, 0, "COMPUTE_CU", "HBM_UNIFIED")
    l1 = Locus(1, 0, "COMPUTE_CU", "HBM_UNIFIED")
    hub = Locus(99, 0, "COPY_DMA", "HBM_UNIFIED")
    relay_links = (
        (l0, hub, 100.0, 1.0, "l_0_hub"),
        (hub, l0, 100.0, 1.0, "l_hub_0"),
        (l1, hub, 100.0, 1.0, "l_1_hub"),
        (hub, l1, 100.0, 1.0, "l_hub_1"),
    )
    sol_rel = solve_steiner_placement_and_routing(
        (l0, l1), relay_links, demand_mode="all_reduce", payload_bytes=131072, monoid=mon_sum, relay_candidates=(hub,),
    )
    assert hub in sol_rel.relay_loci
    assert any(h.dst == hub for h in sol_rel.hypergraph.hops)
    assert any(h.src == hub for h in sol_rel.hypergraph.hops)

    # 2) Heterogeneous 2-island cluster (4 nodes): fast 200 GB/s intra-island, slow 5 GB/s inter-island
    loci4 = tuple(Locus(r, 0, "COMPUTE_CU", "HBM_UNIFIED") for r in range(4))
    het_links: list[tuple[Locus, Locus, float, float, str]] = []
    for u in range(4):
        for v in range(4):
            if u == v:
                continue
            same_island = (u // 2) == (v // 2)
            bw = 200.0 if same_island else 5.0
            lat = 1.0 if same_island else 15.0
            het_links.append((loci4[u], loci4[v], bw, lat, f"l_{u}_{v}"))
    sol_het = solve_steiner_placement_and_routing(
        loci4, tuple(het_links), demand_mode="all_reduce", payload_bytes=4 * 1024 * 1024, monoid=mon_sum,
    )
    assert sol_het.strategy in ("subgroup_tree", "ring")
    assert sol_het.hypergraph.hops

    # 3) Disconnected fabric must fail-closed (never synthesize a fake 10 GB/s fallback link!)
    with pytest.raises(TileMorphismError, match="Unreachable"):
        solve_steiner_placement_and_routing(
            (l0, l1), (), demand_mode="all_reduce", payload_bytes=4096, monoid=mon_sum,
        )

    # 4) Verify solve_collective_execution_plan builds C2 scan stages directly from solved RoutingHypergraph
    #    hops AND populates C2 fold_vertices with adjacent intervals (no omitted monoid!).
    m5 = get_node_arch("m5_max")
    fab = InterconnectFabric(
        fabric_id="tb5_3n",
        links=tuple(
            InterconnectLink(f"tb5_{u}_{v}", "direct-nhi", 10.0, 2.5, src_node=u, dst_node=v)
            for u in range(3) for v in range(3) if u != v
        ),
        node_arches={0: m5, 1: m5, 2: m5},
    )
    cex = solve_collective_execution_plan(
        collective_kind="allreduce", fabric=fab,
        participants=tuple(FabricPlacement(node_id=r) for r in range(3)),
        rows=1, cols=4096, elem_bytes=2,
        wire_ratio=1.0, is_packed_wire=False, grid_row=4, producer_compute_us=20.0, wire_codec="bf16",
        monoid_kind="c0_sum",
    )
    assert cex.routing_hypergraph is not None
    assert cex.routing_hypergraph.fold_vertices
    assert cex.quotient_plan is not None
    assert cex.stages and cex.stages[0].quotient_plan is not None

    cex_c2 = solve_collective_execution_plan(
        collective_kind="affine_scan", fabric=fab,
        participants=tuple(FabricPlacement(node_id=r) for r in range(3)),
        rows=4, cols=64, elem_bytes=4,
        wire_ratio=1.0, is_packed_wire=False, grid_row=1, producer_compute_us=10.0, wire_codec="fp32",
        monoid_kind="c2_affine_scan",
    )
    assert cex_c2.routing_hypergraph is not None
    assert cex_c2.routing_hypergraph.fold_vertices, "Production C2 solve must populate fold_vertices"
    assert len(cex_c2.stages) == 2  # ceil(log2(3)) = 2 rounds derived from RoutingHypergraph vc_id groups
    for st_c2 in cex_c2.stages:
        assert st_c2.routing_hypergraph is not None and st_c2.routing_hypergraph.hops
        for fv in st_c2.routing_hypergraph.fold_vertices:
            assert len(fv.input_intervals) == 2 and fv.input_intervals[0][1] == fv.input_intervals[1][0]


# ---------------------------------------------------------------------------
# Checklist 01 L26: General SyncGroup quotient solver
# ---------------------------------------------------------------------------

def test_sync_group_quotient_2d_col_and_ragged() -> None:
    """SyncGroup quotient handles 2D blocks, col strips when eff_rows==1, non-divisible grids, and ragged MoE fibers."""
    q_col = solve_sync_group_quotient(1, 16, target_groups=4, prefer_axis="auto")
    assert q_col.axis_mode == "col"
    assert q_col.gm == 1 and q_col.gn == 4
    assert sum(q_col.group_tile_counts) == 16

    # Non-divisible 1x5 with target_groups=4 MUST partition into 4 NONEMPTY fibers (2,1,1,1), never (2,2,1,0)!
    q_nondiv = solve_sync_group_quotient(1, 5, target_groups=4, prefer_axis="col")
    assert q_nondiv.axis_mode == "col"
    assert q_nondiv.total_groups == 4
    assert q_nondiv.group_tile_counts == (2, 1, 1, 1)
    assert all(c > 0 for c in q_nondiv.group_tile_counts)
    assert len(q_nondiv.blocks) == 4

    q_2d = solve_sync_group_quotient(8, 8, target_groups=4, prefer_axis="2d")
    assert q_2d.axis_mode == "2d"
    assert q_2d.gm == 2 and q_2d.gn == 2 and q_2d.total_groups == 4
    assert sum(q_2d.group_tile_counts) == 64

    q_rag = solve_sync_group_quotient(10, 4, target_groups=3, ragged_group_extents=(3, 0, 5, 2))
    assert q_rag.axis_mode == "ragged"
    assert q_rag.total_groups == 3  # zero-extent fiber excluded
    assert q_rag.group_tile_counts == (12, 20, 8)
    assert sum(q_rag.group_tile_counts) == 40


# ---------------------------------------------------------------------------
# Checklist 01 L27, L28, L29, L33, L34: Fission epochs, invert_sigma, makespan & doorbell
# ---------------------------------------------------------------------------

def test_fission_traversal_epochs_and_metadata_injection() -> None:
    """Outer fission delegates to solve_fission_traversal_epochs and injects epoch_bounds into metadata."""
    sched = solve_fission_traversal_epochs(
        64,
        ((4 * 1024 * 1024, 40.0, 35.0), (4 * 1024 * 1024, 40.0, 35.0)),
        cache_cap_bytes=32 * 1024 * 1024,
        cache_bw_gbs=2000.0,
        dram_bw_gbs=400.0,
        launch_alpha_us=1.0,
    )
    assert sched.enabled and sched.num_epochs >= 2
    assert sched.pipelined_us < sched.baseline_us
    assert sched.epoch_bounds[0][0] == 0 and sched.epoch_bounds[-1][1] == 64
    for a, b in zip(sched.epoch_bounds, sched.epoch_bounds[1:]):
        assert a[1] == b[0]

    # Verify stage_transfer_ids scoping: annotates ONLY fissioned stage producer/consumer (NOT unrelated ops!)
    # AND translates row bounds to tile-space fission_m_bounds AND propagates transfer quotient_plan!
    node = get_node_arch("m5_max")
    fab2 = InterconnectFabric(
        fabric_id="tb5_2n",
        links=(
            InterconnectLink("l01", "direct-nhi", 10.0, 2.5, src_node=0, dst_node=1),
            InterconnectLink("l10", "direct-nhi", 10.0, 2.5, src_node=1, dst_node=0),
        ),
        node_arches={0: node, 1: node},
    )
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "x_other": IRValue("x_other", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "w0": IRValue("w0", (256, 256), nir.MG_DTYPE_BF16, 256 * 256 * 2, buf_kind=0),
            "w_other": IRValue("w_other", (256, 256), nir.MG_DTYPE_BF16, 256 * 256 * 2, buf_kind=0),
            "h": IRValue("h", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "h_ar": IRValue("h_ar", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "y_other": IRValue("y_other", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w0"], ["h"], [128, 256, 256, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "mm0"}),
            IRNode(nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_BF16, ["h"], ["h_ar"], [128 * 256, 128, 256, 0, 0, 0, 0, 0], op=TransferOp(collective_kind="allreduce"), attrs={"node_id": "ar0", "collective_kind": "allreduce", "wire_codec": "bf16"}),
            IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x_other", "w_other"], ["y_other"], [128, 256, 256, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "mm_unrelated"}),
        ],
    )
    solved = compile_to_solved_tile_graph(g, node, input_names=["x", "x_other"], output_names=["h_ar", "y_other"], world_size=2, rank=0, fabric=fab2)
    assert solved.execution_schedule is not None
    fp = OuterAxisFissionPlan(
        enabled=True, fission_factor=2, outer_extent=128,
        slice_extents=(64, 64),
        working_set_bytes=1024 * 1024, cache_cap_bytes=16 * 1024 * 1024, cache_bw_gbs=2000.0,
        baseline_us=100.0, pipelined_us=60.0, speedup=1.66, reason="test",
        stage_transfer_ids=("ar0",),
        epoch_bounds=((0, 64), (64, 128)),
    )
    solved_fp = replace(solved, execution_schedule=replace(solved.execution_schedule, fission_plan=fp))
    injected = inject_outer_fission_metadata(solved_fp)
    by_id = {op.op_id: op for op in injected.ops}
    tp_mm0 = by_id["mm0"].tile_program
    tp_unrel = by_id["mm_unrelated"].tile_program
    assert tp_mm0 is not None and tp_unrel is not None
    md0 = dict(tp_mm0.metadata)
    md_unrel = dict(tp_unrel.metadata)
    assert md0["fission_epochs"] == 2
    assert md0["fission_row_bounds"] == ((0, 64), (64, 128))
    bm0 = max(1, int(getattr(by_id["mm0"].plan, "bm", 64) or 64))
    mt0 = max(1, (128 + bm0 - 1) // bm0)
    exp_tb = ((0, max(1, (64 + bm0 - 1) // bm0)), (max(1, (64 + bm0 - 1) // bm0), mt0))
    assert md0["fission_m_bounds"] == exp_tb
    assert "quotient_gm" in md0 and "quotient_gn" in md0
    assert "fission_epochs" not in md_unrel, "Unrelated op must NOT be annotated by stage_transfer_ids fission!"

    # L27: tile-quantized fission pricing refuses phantom 2-epoch speedup when outer_extent fits in 1 bm tile
    f_1tile = solve_fission_traversal_epochs(
        64, [(4 * 1024 * 1024, 20.0, 120.0)],
        cache_cap_bytes=32 * 1024 * 1024, cache_bw_gbs=3000.0, dram_bw_gbs=400.0,
        launch_alpha_us=1.0, max_epochs=4, tile_m=64,
    )
    assert not f_1tile.enabled and f_1tile.num_epochs == 1 and f_1tile.speedup == 1.0
    f_2tile = solve_fission_traversal_epochs(
        128, [(4 * 1024 * 1024, 20.0, 120.0)],
        cache_cap_bytes=32 * 1024 * 1024, cache_bw_gbs=3000.0, dram_bw_gbs=400.0,
        launch_alpha_us=1.0, max_epochs=4, tile_m=64,
    )
    assert f_2tile.enabled and f_2tile.num_epochs == 2 and f_2tile.epoch_bounds == ((0, 64), (64, 128))

    # L28: consumer ragged quotient extents (3, 5, 2) propagate verbatim to 10-tile producer traversal fibers
    qp_rag = solve_sync_group_quotient(10, 4, target_groups=3, prefer_axis="ragged", ragged_group_extents=(3, 5, 2))
    assert qp_rag.axis_mode == "ragged" and qp_rag.ragged_group_extents == (3, 5, 2)
    trav_rag = solve_cta_swizzle_traversal(
        10, 4, bm=32, bn=64, k_dim=256, quotient_m_extents=qp_rag.ragged_group_extents,
    )
    rag_fms = tuple(f[4] for f in trav_rag._fibers())
    assert rag_fms == (3, 5, 2), f"Expected ragged fiber row extents (3, 5, 2), got {rag_fms}"
    assert tuple(trav_rag.group_tile_count(g) for g in range(3)) == (12, 20, 8)
    # Propagate through inject_outer_fission_metadata on a 10-tile producer op
    ar_cex = solved.solver_ledger.get("collective_execution", "ar0")
    assert ar_cex is not None
    cex_rag = replace(ar_cex, quotient_plan=qp_rag)
    ld_rag = solved.solver_ledger.with_property(
        "collective_execution", "ar0", cex_rag, producer="test_rag", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True,
    )
    mm0_tp = by_id["mm0"].tile_program
    assert mm0_tp is not None
    mm0_10t = replace(
        by_id["mm0"],
        tile_program=replace(mm0_tp, m=10 * bm0),
    )
    solved_rag = replace(solved, ops=(mm0_10t, by_id["ar0"], by_id["mm_unrelated"]), solver_ledger=ld_rag)
    inj_rag = inject_outer_fission_metadata(solved_rag)
    inj_mm0_tp = {op.op_id: op for op in inj_rag.ops}["mm0"].tile_program
    assert inj_mm0_tp is not None
    md_rag = dict(inj_mm0_tp.metadata)
    assert md_rag.get("quotient_m_extents") == (3, 5, 2)
    assert md_rag.get("quotient_gm") == 3

    # L41: conflicting outer_fission_plan in receipt vs schedule must fail-closed (ValueError)
    fp_conflict = replace(fp, fission_factor=4)
    conf_ledger = solved_fp.solver_ledger.with_property(
        "outer_fission_plan", "graph", fp_conflict, producer="test_conflict", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True,
    )
    with pytest.raises(ValueError, match="Conflicting discharged outer_fission_plan"):
        with conf_ledger.discharge_scope(scope=SCOPE_EXECUTION_BACKEND, consumer_name="test_conf") as rec_c:
            resolve_compiled_schedule(solved_fp, rec_c)


def test_cta_swizzle_traversal_bijection_and_group0_drain() -> None:
    """invert_sigma is a strict bijection over m_tiles*n_tiles, matches CUDA/AIR on uneven bounds, and drains g=0 in 1/|G|."""
    for mt, nt, qm, qn, fe in (
        (8, 8, 2, 2, 1),
        (5, 4, 2, 1, 2),
        (12, 9, 3, 1, 2),
        (7, 13, 1, 4, 1),
        (16, 16, 2, 4, 2),
    ):
        spec = solve_cta_swizzle_traversal(
            mt, nt, bm=64, bn=64, k_dim=2048, l2_bytes=32 * 1024 * 1024,
            quotient_gm=qm, quotient_gn=qn, fission_epochs=fe,
        )
        total = mt * nt
        seen: set[tuple[int, int]] = set()
        g0_steps: list[int] = []
        for s in range(total):
            _ep, qg, tm, tn = spec.invert_sigma(s)
            assert 0 <= tm < mt and 0 <= tn < nt
            assert 0 <= qg < spec.total_groups
            seen.add((tm, tn))
            if qg == 0:
                g0_steps.append(s)
        assert len(seen) == total, f"invert_sigma not bijective for {(mt, nt, qm, qn, fe)}"
        g0_cnt = spec.group_tile_count(0)
        assert g0_cnt > 0 and max(g0_steps) < g0_cnt, f"Group 0 did not drain in first {g0_cnt} steps: max={max(g0_steps)}"

        cuda_src = "\n".join(spec.emit_cuda_invert_sigma(bm=64, bn=64, step_expr="_pstep"))
        air_src = spec.emit_air_invert_sigma("%step", tm_out="%tm", tn_out="%tn", qgrp_out="%qg", pfx="tst")
        assert "bm0 =" in cuda_src and "bn0 =" in cuda_src and "sigma_q_grp" in cuda_src
        assert "%tm =" in air_src and "%tn =" in air_src and "%qg =" in air_src

    # Verify uneven (mt=5, fe=2, qm=2) emits exact fiber lengths (2,1,1,1) in BOTH Python & CUDA!
    spec_uneven = solve_cta_swizzle_traversal(5, 4, bm=64, bn=64, k_dim=1024, quotient_gm=2, quotient_gn=1, fission_epochs=2)
    assert spec_uneven.total_groups == 4
    assert [spec_uneven.group_tile_count(g) for g in range(4)] == [8, 4, 4, 4]
    cuda_uneven = "\n".join(spec_uneven.emit_cuda_invert_sigma(bm=64, bn=64, step_expr="_pstep"))
    assert "_sf_fm[4] = {2, 1, 1, 1};" in cuda_uneven


def test_quotient_epoch_makespan_dominates_additive_sum() -> None:
    """Resource-constrained quotient-epoch makespan strictly beats additive stage summation and honors shared-engine capacity."""
    res = price_quotient_epoch_makespan(
        op_specs=(
            ("mm0", "compute", 100.0, 4, ()),
            ("ar0", "transport", 80.0, 4, ("mm0",)),
            ("mm1", "compute", 90.0, 4, ("ar0",)),
        ),
        quotient_overlap_pairs={"ar0": ("mm0", 4), "mm1": ("ar0", 4)},
    )
    assert res.additive_sum_us == pytest.approx(270.0)
    assert res.makespan_us < res.additive_sum_us - 40.0
    assert res.overlapped_us > 40.0

    # Shared physical engine: two 100%-util ops serialize (makespan=200), two 40%-util ops overlap (makespan=100)
    res_full = price_quotient_epoch_makespan(
        op_specs=(("a", "apple_nax", 100.0, 1, ()), ("b", "apple_nax", 100.0, 1, ())),
        op_utilizations={"a": 1.0, "b": 1.0},
    )
    res_half = price_quotient_epoch_makespan(
        op_specs=(("a", "apple_nax", 100.0, 1, ()), ("b", "apple_nax", 100.0, 1, ())),
        op_utilizations={"a": 0.4, "b": 0.4},
    )
    assert res_full.makespan_us == pytest.approx(200.0)
    assert res_half.makespan_us == pytest.approx(100.0)


def test_per_group_atomic_completion_counter_cuda_and_air() -> None:
    """L34: Both CUDA and production AIR emit per-group atomic completion counter sized for epochs*gm*gn + fence + doorbell."""
    trav = solve_cta_swizzle_traversal(8, 8, bm=64, bn=64, k_dim=1024, quotient_gm=2, quotient_gn=2, fission_epochs=2)
    assert trav.total_groups == 8
    cuda_epi = "\n".join(_emit_tc_gemm_group_publish_epilogue(trav, has_pub_doorbell=True))
    assert "_grp_exp[8]" in cuda_epi
    assert "atomicAdd(&pub_group_done[sigma_q_grp], 1U)" in cuda_epi
    assert "__threadfence_system();" in cuda_epi
    assert "atomicExch(&pub_doorbell[sigma_q_grp], pub_epoch);" in cuda_epi

    air_epi = _emit_air_pub_epilogue_ir("%gx", pfx="pub", qgrp_var="%qgrp")
    assert "%pub_s = add nuw i32 0, %qgrp" in air_epi
    assert "@air.atomic.global.add.u.i32" in air_epi

    # Production AIR NAX emitter with pub_mode=True & quotient_gm=2 wires %sigma_qgrp into publish epilogue
    m5_n = get_node_arch("m5_max")
    mb = AirModuleBuilder(air_capability_for_node(m5_n))
    spec_air = mb.emit_nax_composed_gemm(
        "test_pub_q2", K=256, N=256, BM=64, BN=64, M_exact=256,
        pub_mode=True, quotient_gm=2, quotient_gn=2,
        sram_budget_bytes=int(m5_n.primary_cu.usable_sram_bytes),
    )
    assert "%sigma_qgrp =" in spec_air.air_ir
    assert "%ncpub_s = add nuw i32 0, %sigma_qgrp" in spec_air.air_ir


# ---------------------------------------------------------------------------
# Checklist 01 L35, L36, L41, L42, L45: Backend lowering, discharge & slabs
# ---------------------------------------------------------------------------

def test_discharged_transfer_plans_and_slab_offset_binding() -> None:
    """L41/L42/L45: typed discharge preserves all 5 fields; reordered participants (1,0) + subgroup collective + inactive rank."""
    sm_n = get_node_arch("sm120_rtx5090")
    fab = InterconnectFabric(
        fabric_id="pcie_3g",
        links=tuple(
            InterconnectLink(f"p{u}{v}", "pcie_p2p", 50.0, 2.0, src_node=u, dst_node=v)
            for u in range(3) for v in range(3) if u != v
        ),
        node_arches={0: sm_n, 1: sm_n, 2: sm_n},
    )
    # Reordered participants: node 1 is rank 0, node 0 is rank 1, node 2 is rank 2!
    cex0 = solve_collective_execution_plan(
        collective_kind="allreduce", fabric=fab,
        participants=(FabricPlacement(node_id=1), FabricPlacement(node_id=0), FabricPlacement(node_id=2)),
        rows=20, cols=256, elem_bytes=2,
        wire_ratio=1.0, is_packed_wire=False, grid_row=4, producer_compute_us=20.0, wire_codec="bf16",
    )
    sub_cex_hi = solve_collective_execution_plan(
        collective_kind="allreduce", fabric=fab,
        participants=(FabricPlacement(node_id=1), FabricPlacement(node_id=0)),
        rows=20, cols=256, elem_bytes=2,
        wire_ratio=1.0, is_packed_wire=False, grid_row=4, producer_compute_us=10.0, wire_codec="had8",
    )
    sp_plan = StratumPlacementPlan(
        assignments=(
            StratumRankAssignment("hi", 800, "had64_i8", True, (1, 0), "had8", 10.0, 2.0, 12.0, collective_plan=sub_cex_hi),
            StratumRankAssignment("lo", 200, "bf16", True, (2,), "bf16", 8.0, 0.0, 8.0, collective_plan=None),
        ),
        merge_comm_us=2.0, partitioned_est_us=14.0, uniform_est_us=22.0,
        use_partitioned=True, speedup=1.57, total_ranks=3,
    )
    # Rank 2 (node 2) is inactive via contributors_mask = 0b011 (ranks 0 and 1 active)
    sub_plan = StageParticipantSubsetPlan(
        active_participants=(1, 0), dropped_participants=(2,), contributors_mask=0b011,
        rank_shard_counts=(10, 10, 0), active_compute_us=10.0, active_comm_us=2.0,
        active_makespan_us=12.0, full_cluster_makespan_us=18.0, speedup_vs_full=1.5,
    )
    ledger = SolverLedger.empty()
    ledger = ledger.with_property("collective_execution", "ar0", cex0, producer="test", consumer_scope=SCOPE_EXECUTION_BACKEND)
    ledger = ledger.with_property("wire_codec", "ar0", "bf16", producer="test", consumer_scope=SCOPE_EXECUTION_BACKEND)
    ledger = ledger.with_property("crossing_transport", "ar0", "pcie_p2p", producer="test", consumer_scope=SCOPE_EXECUTION_BACKEND)
    ledger = ledger.with_property("direct_ring_publish", "ar0", "mm0", producer="test", consumer_scope=SCOPE_EXECUTION_BACKEND)
    ledger = ledger.with_property("chained_transfer", "ar0", "ar_prev", producer="test", consumer_scope=SCOPE_EXECUTION_BACKEND)
    ledger = ledger.with_property("mixed_stratum_tp_plan", "ar0", sp_plan, producer="test", consumer_scope=SCOPE_EXECUTION_BACKEND)
    ledger = ledger.with_property("stage_participant_subset", "ar0", sub_plan, producer="test", consumer_scope=SCOPE_EXECUTION_BACKEND)
    with ledger.discharge_scope(scope=SCOPE_EXECUTION_BACKEND, consumer_name="test_exec") as rec:
        cex_d, wc_d = discharge_transfer_receipt(rec, "ar0", world_size=3)
    assert wc_d == "bf16"
    assert cex_d.discharged_crossing_transport == "pcie_p2p"
    assert cex_d.discharged_direct_ring_publish == "mm0"
    assert cex_d.discharged_chained_transfer == "ar_prev"
    assert cex_d.discharged_mixed_stratum_tp_plan is sp_plan
    assert cex_d.discharged_stage_participant_subset is sub_plan

    # On rank 0 (which is node 1!): belongs to stratum "hi" (participants (1,0), wire_codec="had8")
    # with subgroup collective_plan preserved & remapped to global ranks (0, 1), NOT rank 1->node 1!
    cex_r0, active_r0 = apply_discharged_transfer_plans(cex_d, rank=0, world_size=3, total_rows=20, row_bytes=512)
    assert active_r0 is not None and active_r0 == frozenset({0, 1})
    assert 2 not in active_r0
    assert cex_r0.stages[0].wire_codec == "had8"
    assert cex_r0.stages[0].peer_mask == 0b011
    # Weights: nodes (1,0) share 800 -> rank 0 = 400, rank 1 = 400; node 2 -> rank 2 = 200 => rows (8, 8, 4)
    assert cex_r0.stages[0].rank_row_counts == (8, 8, 4)
    assert any(st.role == "stratum_leader_merge" for st in cex_r0.stages)

    # L42: singleton stratum (collective_plan=None) leader MUST ALSO emit matching stratum_leader_merge!
    cex_all_act = replace(cex_d, discharged_stage_participant_subset=None)
    cex_l0, _ = apply_discharged_transfer_plans(cex_all_act, rank=0, world_size=3, total_rows=20, row_bytes=512)
    cex_l2, _ = apply_discharged_transfer_plans(cex_all_act, rank=2, world_size=3, total_rows=20, row_bytes=512)
    lm0 = [st for st in cex_l0.stages if st.role == "stratum_leader_merge"]
    lm2 = [st for st in cex_l2.stages if st.role == "stratum_leader_merge"]
    assert len(lm0) == 1 and len(lm2) == 1, f"Singleton stratum leader missed merge: lm0={len(lm0)}, lm2={len(lm2)}"
    assert lm0[0].peer_mask == lm2[0].peer_mask == ((1 << 0) | (1 << 2))
    assert lm0[0].flow_slices == lm2[0].flow_slices

    # Also verify active_participants resolution when contributors_mask == 0 with reordered participants (1, 0)
    sub_plan_nomask = StageParticipantSubsetPlan(
        active_participants=(1,), dropped_participants=(0, 2), contributors_mask=0,
        rank_shard_counts=(20, 0, 0), active_compute_us=10.0, active_comm_us=0.0,
        active_makespan_us=10.0, full_cluster_makespan_us=18.0, speedup_vs_full=1.8,
    )
    cex_nomask = replace(cex_d, discharged_stage_participant_subset=sub_plan_nomask)
    _, active_nm = apply_discharged_transfer_plans(cex_nomask, rank=0, world_size=3, total_rows=20, row_bytes=512)
    assert active_nm == frozenset({0}), f"Node 1 is rank 0 in participants (1,0,2), got {active_nm}"


def test_sm120_transfer_quotient_col_2d_and_routing_hypergraph() -> None:
    """L36 & L45: SM120 2D quotient blocks publish to DISJOINT peer byte spans, honor device-level hops, and fit inside colored slab."""
    node = get_node_arch("sm120_rtx5090")
    fab = InterconnectFabric(
        fabric_id="pcie_2g",
        links=(
            InterconnectLink("p01", "pcie_p2p", 50.0, 2.0, src_node=0, dst_node=1),
            InterconnectLink("p10", "pcie_p2p", 50.0, 2.0, src_node=1, dst_node=0),
        ),
    )
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (8, 256), nir.MG_DTYPE_BF16, 8 * 256 * 2, buf_kind=1),
            "y": IRValue("y", (8, 256), nir.MG_DTYPE_BF16, 8 * 256 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_BF16, ["x"], ["y"], [8 * 256, 8, 256, 0, 0, 0, 0, 0], op=TransferOp(collective_kind="allreduce"), attrs={"node_id": "ar0", "collective_kind": "allreduce", "wire_codec": "bf16"}),
        ],
    )
    solved = compile_to_solved_tile_graph(g, node, input_names=["x"], output_names=["y"], world_size=2, rank=0, fabric=fab)
    assert len(solved.slab_lifetimes) >= 1
    slab_key = next((k for k in solved.page_table_plan.slab_offsets if k.endswith("__slab_ar0")), None)
    assert slab_key is not None

    # Inject a 2D quotient plan (2x2) + empty flow_slices with explicit RoutingHypergraph.hops onto stage 0
    orig_cex = solved.solver_ledger.get("collective_execution", "ar0")
    assert orig_cex is not None
    l0 = Locus(0, 0, "COMPUTE_CU", "HBM_UNIFIED")
    l1 = Locus(1, 0, "COMPUTE_CU", "HBM_UNIFIED")
    occ0: Occ = ((0, "ar0", (0,)), 0, "hop_tx")
    occ1: Occ = ((0, "ar0", (1,)), 0, "hop_tx")
    rhg = RoutingHypergraph(
        sources=((occ0, l0), (occ1, l1)),
        sinks=((occ0, l0), (occ1, l1)),
        hops=(
            Hop(l0, l1, "pcie_p2p", vc_id=0),
            Hop(l1, l0, "pcie_p2p", vc_id=1),
        ),
        fold_vertices=(),
    )
    q2d = solve_sync_group_quotient(8, 256, target_groups=4, prefer_axis="2d")
    assert q2d.axis_mode == "2d" and q2d.gm == 2 and q2d.gn == 2
    st_2d = replace(
        orig_cex.stages[0],
        strip_axis="2d",
        strip_count=4,
        flow_slices=(),
        routing_hypergraph=rhg,
        quotient_plan=q2d,
    )
    cex_2d = replace(orig_cex, stages=(st_2d,), strip_count=4, quotient_plan=q2d, routing_hypergraph=rhg)
    new_ledger = solved.solver_ledger.with_property(
        "collective_execution", "ar0", cex_2d, producer="test_2d", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True,
    )
    solved_2d = replace(solved, solver_ledger=new_ledger)
    cmg = CompiledSM120MeshGraph(solved_2d, world_size=2, rank=0, node=node)

    # Verify L45 slab binding: carved strictly inside colored slab with ZERO post-slab arena extension!
    from mesh_compiler.solved_graph_executor import align_up
    assert cmg._bound_ipc_slab_offsets.get("ar0") == solved_2d.page_table_plan.slab_offsets[slab_key]
    expected_pt_bytes = align_up(max(64, int(solved_2d.page_table_plan.total_page_table_bytes)))
    assert cmg.slot_bytes[cmg._shared_pt_slot] == expected_pt_bytes, (
        f"SM120 2D transfer escaped colored slab: arena={cmg.slot_bytes[cmg._shared_pt_slot]}B > planned={expected_pt_bytes}B"
    )
    slab_base = int(solved_2d.page_table_plan.slab_offsets[slab_key])
    slab_sz = int(next(s.size_bytes for s in solved_2d.slab_lifetimes if s.slab_id == "__slab_ar0"))
    for s_idx, s_nm in enumerate(cmg.slot_names):
        if "__2d_tx_pack" in s_nm or "__2d_rx_out" in s_nm:
            a_off = int(cmg.slot_alias_offset[s_idx])
            assert slab_base <= a_off and a_off + int(cmg.slot_bytes[s_idx]) <= slab_base + slab_sz, (
                f"2D staging slot {s_nm} [{a_off}, {a_off + cmg.slot_bytes[s_idx]}) outside slab [{slab_base}, {slab_base + slab_sz})"
            )
    pub_descs = [d for d in cmg.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_PUBLISH)]
    fold_descs = [d for d in cmg.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)]
    assert len(pub_descs) == 4 and len(fold_descs) == 4
    assert all(int(d.in_slots[4]) >= 0 for d in pub_descs), "TILE_PUBLISH dev_done slot must be bound (not -1)"
    # Verify L36: ALL 4 2D quotient blocks write to STRICTLY DISJOINT peer byte offsets (zero aliasing!)
    tx_peer_offs = [int(d.u[5]) for d in pub_descs]
    rx_peer_offs = [int(d.u[4]) for d in fold_descs]
    assert len(set(tx_peer_offs)) == 4, f"2D quotient blocks aliased peer TX offsets: {tx_peer_offs}"
    assert tx_peer_offs == rx_peer_offs, f"TX/RX peer offsets mismatch: {tx_peer_offs} vs {rx_peer_offs}"
    knames = [e.kernel_name for e in cmg._cu_func_entries]
    assert knames.count("sm120_strided_2d_pack") == 4
    assert knames.count("sm120_strided_2d_unpack") == 4

    # L41: changing crossing_transport in solver_ledger directly mutates emitted SM120 transport op descriptors!
    dummy_nic = 0x12345678
    ld_p2p = solved.solver_ledger.with_property("crossing_transport", "ar0", "pcie_p2p", producer="test_xport", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    ld_nic = solved.solver_ledger.with_property("crossing_transport", "ar0", "nic_rail", producer="test_xport", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    cmg_p2p = CompiledSM120MeshGraph(replace(solved, solver_ledger=ld_p2p), world_size=2, rank=0, node=node, nic_rail_handle=dummy_nic)
    cmg_nic = CompiledSM120MeshGraph(replace(solved, solver_ledger=ld_nic), world_size=2, rank=0, node=node, nic_rail_handle=dummy_nic)
    assert cmg_p2p.collective_bindings[0].native_push_symbol == "sm120_tile_publish"
    assert cmg_nic.collective_bindings[0].native_push_symbol == "sm120_nic_rail_publish"
    assert any(int(d.op_kind) == int(Sm120GraphOpKind.TILE_PUBLISH) for d in cmg_p2p.op_descs)
    assert any(int(d.op_kind) == int(Sm120GraphOpKind.NIC_PUBLISH) for d in cmg_nic.op_descs)

    # L36: physical RoutingHypergraph relay hops (0->1->2) take precedence over logical flow_slices (0->2)!
    from mesh_compiler.fabric_flow_ir import StageFlowSlice
    l2 = Locus(2, 0, "COMPUTE_CU", "HBM_UNIFIED")
    occ2: Occ = ((0, "ar0", (2,)), 0, "hop_tx")
    rhg_relay = RoutingHypergraph(
        sources=((occ0, l0),),
        sinks=((occ2, l2),),
        hops=(
            Hop(l0, l1, "pcie_p2p", vc_id=0),
            Hop(l1, l2, "pcie_p2p", vc_id=0),
        ),
        fold_vertices=(),
    )
    logical_bypass_slice = StageFlowSlice(src_rank=0, dst_rank=2, strip_idx=0, page_start=0, page_count=1, slot_id=0, path_ranks=(0, 2), cable_indices=(0,), src_page_base=0, bw_gbs=50.0)
    st_rel = replace(orig_cex.stages[0], flow_slices=(logical_bypass_slice,), routing_hypergraph=rhg_relay, peer_mask=0b111)
    cex_rel = replace(orig_cex, stages=(st_rel,), participants=(0, 1, 2), world_size=3, routing_hypergraph=rhg_relay)
    ld_rel = solved.solver_ledger.with_property("collective_execution", "ar0", cex_rel, producer="test_rel", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    solved_rel = replace(solved, solver_ledger=ld_rel)
    cmg_r0 = CompiledSM120MeshGraph(solved_rel, world_size=3, rank=0, node=node)
    cmg_r1 = CompiledSM120MeshGraph(solved_rel, world_size=3, rank=1, node=node)
    # Rank 0 publishes to peer rank 1 (relay), NOT peer rank 2!
    r0_pub_slots = [cmg_r0.slot_names[int(d.out_slots[1])] for d in cmg_r0.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_PUBLISH)]
    assert any("_r1_" in nm or "r1" in nm for nm in r0_pub_slots) and not any("r2" in nm for nm in r0_pub_slots), f"Rank 0 bypassed relay: {r0_pub_slots}"
    # Relay rank 1 must receive (from 0) BEFORE transmitting (to 2), and forward from the awaited output slot!
    r1_await_idx = next((i for i, d in enumerate(cmg_r1.op_descs) if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)), -1)
    r1_pub_idx = next((i for i, d in enumerate(cmg_r1.op_descs) if int(d.op_kind) == int(Sm120GraphOpKind.TILE_PUBLISH)), -1)
    assert r1_await_idx >= 0 and r1_pub_idx >= 0, f"Relay rank 1 missing await/publish: await={r1_await_idx}, pub={r1_pub_idx}"
    assert r1_await_idx < r1_pub_idx, f"Relay rank 1 published before awaiting upstream payload: await={r1_await_idx}, pub={r1_pub_idx}"
    assert int(cmg_r1.op_descs[r1_pub_idx].in_slots[0]) == int(cmg_r1.op_descs[r1_await_idx].out_slots[0]), (
        f"Relay rank 1 publish in_slot {cmg_r1.op_descs[r1_pub_idx].in_slots[0]} != await out_slot {cmg_r1.op_descs[r1_await_idx].out_slots[0]}"
    )


def test_lowering_plan_allows_multi_stream_persistent_transport() -> None:
    """L35: solve_execution_lowering_plan selects PERSISTENT_ICB / PERSISTENT_MEGAKERNEL even on multi-stream graphs."""
    node = get_node_arch("m5_max")
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (32, 256), nir.MG_DTYPE_BF16, 32 * 256 * 2, buf_kind=1),
            "w1": IRValue("w1", (256, 256), nir.MG_DTYPE_BF16, 256 * 256 * 2, buf_kind=0),
            "w2": IRValue("w2", (256, 256), nir.MG_DTYPE_BF16, 256 * 256 * 2, buf_kind=0),
            "h1": IRValue("h1", (32, 256), nir.MG_DTYPE_BF16, 32 * 256 * 2, buf_kind=1),
            "h2": IRValue("h2", (32, 256), nir.MG_DTYPE_BF16, 32 * 256 * 2, buf_kind=1),
            "y": IRValue("y", (32, 256), nir.MG_DTYPE_BF16, 32 * 256 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w1"], ["h1"], [32, 256, 256, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "mm1"}),
            IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w2"], ["h2"], [32, 256, 256, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "mm2"}),
            IRNode(nir.MG_OP_ELEMENTWISE, nir.MG_DTYPE_BF16, ["h1", "h2"], ["y"], [32 * 256, nir.MG_EW_ADD, 0, 0, 0, 0, 0, 0], op=PointwiseOp(scalar_expr_from_op("add")), attrs={"node_id": "add0"}),
        ],
    )
    solved = compile_to_solved_tile_graph(g, node, input_names=["x"], output_names=["y"])
    assert solved.execution_schedule is not None
    lp = solved.execution_schedule.lowering_plan
    assert lp is not None
    assert lp.transport in (ExecutionTransport.PERSISTENT_MEGAKERNEL, ExecutionTransport.PERSISTENT_ICB), (
        f"Expected persistent transport for multi-stream Apple graph, got {lp.transport}"
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="Live Apple Silicon Metal GPU test")
def test_live_apple_silicon_invert_sigma_and_multi_stream_no_cb_split() -> None:
    """Live M5 Max silicon test: (1) invert_sigma GEMM with fission_epochs=2; (2) multi-stream DAG runs persistent + 0 CB splits."""
    from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

    node = get_node_arch("m5_max")
    torch.manual_seed(42)
    x = torch.randn(128, 256, dtype=torch.bfloat16)
    w1 = torch.randn(256, 256, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(256, 256, dtype=torch.bfloat16) * 0.05

    g = MeshIRGraph(
        values={
            "x": IRValue("x", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "w1": IRValue("w1", (256, 256), nir.MG_DTYPE_BF16, 256 * 256 * 2, buf_kind=0),
            "w2": IRValue("w2", (256, 256), nir.MG_DTYPE_BF16, 256 * 256 * 2, buf_kind=0),
            "h1": IRValue("h1", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "h2": IRValue("h2", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "y": IRValue("y", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w1"], ["h1"], [128, 256, 256, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "mm1"}),
            IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w2"], ["h2"], [128, 256, 256, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "mm2"}),
            IRNode(nir.MG_OP_ELEMENTWISE, nir.MG_DTYPE_BF16, ["h1", "h2"], ["y"], [128 * 256, nir.MG_EW_ADD, 0, 0, 0, 0, 0, 0], op=PointwiseOp(scalar_expr_from_op("add")), attrs={"node_id": "add0"}),
        ],
    )
    solved = compile_to_solved_tile_graph(g, node, input_names=["x"], output_names=["y"])
    assert solved.execution_schedule is not None
    fp = OuterAxisFissionPlan(
        enabled=True, fission_factor=2, outer_extent=128,
        slice_extents=(64, 64),
        working_set_bytes=512 * 1024, cache_cap_bytes=16 * 1024 * 1024, cache_bw_gbs=2000.0,
        baseline_us=50.0, pipelined_us=35.0, speedup=1.4, reason="live_test",
        epoch_bounds=((0, 64), (64, 128)),
    )
    # Assign mm2 to stream 1 through SolverLedger so we exercise a genuine multi-stream graph on PERSISTENT_ICB + 0 CB splits!
    ms_plans = dict(solved.execution_schedule.op_plans)
    ms_plans["mm2"] = replace(ms_plans["mm2"], stream_id=1)
    assert solved.execution_schedule.lowering_plan is not None
    ms_lp = replace(solved.execution_schedule.lowering_plan, transport=ExecutionTransport.PERSISTENT_ICB, num_streams=2, persistent_kernel_plan=None)
    ms_sched = replace(solved.execution_schedule, op_plans=ms_plans, fission_plan=fp, lowering_plan=ms_lp)
    ms_ledger = (
        solved.solver_ledger
        .with_property("dag_execution_schedule", "graph", ms_sched, producer="test_ms", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
        .with_property("outer_fission_plan", "graph", fp, producer="test_ms", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
        .with_property("execution_lowering_plan", "graph", ms_lp, producer="test_ms", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    )
    solved_fp = replace(solved, execution_schedule=ms_sched, solver_ledger=ms_ledger)
    cmg = CompiledMetalSolvedGraph(solved_fp, param_tensors={"w1": w1, "w2": w2}, node_arch=node)
    try:
        assert cmg._active_transport is ExecutionTransport.PERSISTENT_ICB, f"Expected PERSISTENT_ICB on multi-stream Metal 4, got {cmg._active_transport}"
        with allow_compiler_frontend():
            ref = (x.float() @ w1.float().T) + (x.float() @ w2.float().T)
        out = cmg.run(x).float()
        with allow_compiler_frontend():
            mse = float(((out - ref) ** 2).mean().item())
            sig = float((ref ** 2).mean().item())
            snr_db = 10.0 * torch.log10(torch.tensor(sig / max(mse, 1e-12))).item()
        assert snr_db > 35.0, f"Live M5 Max PERSISTENT_ICB multi-stream invert_sigma SNR too low: {snr_db:.2f} dB"

        # Unconditionally verify _submit_step_multi_stream executes with ZERO per-signal CB splits
        # (use step_gen=0 so it does not wait on a step_event that PERSISTENT_ICB doesn't signal)
        assert cmg._has_multi_stream, "2-stream DAG must schedule across multiple streams"
        cmg._gen_input_views[0][0].copy_(x)
        pending = cmg._submit_step_multi_stream(0, 0, cmg._gen_input_bufs[0], None)
        assert len(pending.extra_cmds) == len(cmg._secondary_streams)
        out_ms = cmg.wait_step(pending).float()
        with allow_compiler_frontend():
            mse_ms = float(((out_ms - ref) ** 2).mean().item())
            snr_ms = 10.0 * torch.log10(torch.tensor(sig / max(mse_ms, 1e-12))).item()
        assert snr_ms > 35.0, f"Live M5 Max _submit_step_multi_stream SNR too low: {snr_ms:.2f} dB"
    finally:
        cmg.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Live SM120 CUDA GPU test")
def test_live_sm120_invert_sigma_gemm_and_group_doorbell() -> None:
    """Live RTX 5090 SM120 silicon test: exact persistent invert_sigma coordinate check on uneven bounds + group doorbell wakeup."""
    node = get_node_arch("sm120_rtx5090")
    torch.manual_seed(7)
    x = torch.randn(320, 256, dtype=torch.bfloat16)  # 5 M-tiles of BM=64 -> uneven (2,1,1,1) with epochs=2, gm=2!
    w = torch.randn(256, 256, dtype=torch.bfloat16) * 0.05
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (320, 256), nir.MG_DTYPE_BF16, 320 * 256 * 2, buf_kind=1),
            "w": IRValue("w", (256, 256), nir.MG_DTYPE_BF16, 256 * 256 * 2, buf_kind=0),
            "y": IRValue("y", (320, 256), nir.MG_DTYPE_BF16, 320 * 256 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w"], ["y"], [320, 256, 256, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "mm0"}),
        ],
    )
    solved = compile_to_solved_tile_graph(g, node, input_names=["x"], output_names=["y"])
    assert solved.execution_schedule is not None
    fp = OuterAxisFissionPlan(
        enabled=True, fission_factor=2, outer_extent=320,
        slice_extents=(192, 128),
        working_set_bytes=512 * 1024, cache_cap_bytes=32 * 1024 * 1024, cache_bw_gbs=3000.0,
        baseline_us=50.0, pipelined_us=35.0, speedup=1.4, reason="live_sm120_test",
        epoch_bounds=((0, 192), (192, 320)),
    )
    # Also enable quotient_gm=2 and emit_group_publish_doorbell=True on mm0 to test live silicon group doorbells!
    op0 = solved.ops[0]
    assert op0.tile_program is not None
    md0 = dict(op0.tile_program.metadata)
    md0["quotient_gm"] = 2
    md0["emit_group_publish_doorbell"] = True
    md0["pub_epoch"] = 7
    op0_db = replace(op0, tile_program=replace(op0.tile_program, metadata=tuple(md0.items())))
    solved_fp = replace(
        solved,
        ops=(op0_db,),
        execution_schedule=replace(solved.execution_schedule, fission_plan=fp),
    )
    cmg = CompiledSM120MeshGraph(solved_fp, param_tensors={"w": w}, node=node)
    try:
        with allow_compiler_frontend():
            x_gpu = x.cuda()
            ref = x.float() @ w.float().T
        out_gpu = cmg(x_gpu)
        with allow_compiler_frontend():
            out = out_gpu.float().cpu()
            mse = float(((out - ref) ** 2).mean().item())
            sig = float((ref ** 2).mean().item())
            snr_db = 10.0 * torch.log10(torch.tensor(sig / max(mse, 1e-12))).item()
        assert snr_db > 35.0, f"Live SM120 invert_sigma GEMM SNR too low: {snr_db:.2f} dB"

        # Verify live RTX 5090 fused epilogue wakes an actual concurrent waiting fold kernel on a 2nd CUDA stream!
        import hashlib as _hl
        from mesh_compiler.sm120_jit_codegen import Sm120JitKernelSource
        from mesh_compiler.sm120_nvrtc_runtime import CudaDriverBinding, NvrtcBinding, pack_kernel_args
        db_sid = cmg.slot_index("mm0__pub_doorbell")
        db_off = int(cmg.slot_alias_offset[db_sid])
        assert cmg.shared_page_table_buf is not None
        out_sid = cmg.slot_index("y")
        out_off = int(cmg.slot_alias_offset[out_sid])
        out_nb = int(cmg.slot_bytes[out_sid])
        with allow_compiler_frontend():
            # Poison BOTH doorbell and y_out buffer AND switch to a brand-new input x_gpu_2 so stale run-1 data can never pass!
            cmg.shared_page_table_buf[db_off : db_off + 16].zero_()
            cmg.shared_page_table_buf[out_off : out_off + out_nb].zero_()
            x_2 = (-1.75 * x + 0.35).to(torch.bfloat16)
            x_gpu_2 = x_2.cuda()
            ref_2 = x_2.float() @ w.float().T
            torch.cuda.synchronize()
            fold_stream = torch.cuda.Stream()
            woke_gpu = torch.zeros(4, dtype=torch.int32, device="cuda")
            grp_sum_gpu = torch.zeros(4, dtype=torch.float32, device="cuda")
        fold_wait_src = "\n".join([
            "typedef int int32_t; typedef unsigned int uint32_t; typedef unsigned short uint16_t;",
            'extern "C" __global__ void await_group_doorbell_fold(volatile uint32_t* db, const uint16_t* y_out, int32_t* woke, float* grp_sums, uint32_t target_ep, int32_t cols) {',
            '    const int32_t g = (int32_t)blockIdx.x;',
            '    if (g >= 4 || threadIdx.x != 0) return;',
            '    unsigned long long spins = 0ULL;',
            '    while (db[g] < target_ep && spins < 500000000ULL) { ++spins; }',
            '    if (db[g] >= target_ep) {',
            '        __threadfence_system();',
            '        woke[g] = 1;',
            '        const int32_t r0 = (g < 2) ? (g == 0 ? 0 : 128) : (g == 2 ? 192 : 256);',
            '        const int32_t r1 = (g < 2) ? (g == 0 ? 128 : 192) : (g == 2 ? 256 : 320);',
            '        float acc = 0.0f;',
            '        for (int32_t r = r0; r < r1; ++r) acc += __uint_as_float(((uint32_t)y_out[r * cols]) << 16);',
            '        grp_sums[g] = acc;',
            '    }',
            '}',
        ])
        drv = CudaDriverBinding()
        drv.ensure_context(0)
        fw_ptx = NvrtcBinding().compile_to_ptx(fold_wait_src)
        fw_mod, fw_fn = drv.load_ptx_module(fw_ptx, "await_group_doorbell_fold")
        try:
            db_ptr = int(cmg.shared_page_table_buf.data_ptr()) + db_off
            y_ptr = int(cmg.shared_page_table_buf.data_ptr()) + out_off
            fw_args = pack_kernel_args(("ptr", "ptr", "ptr", "ptr", "u32", "i32"), [db_ptr, y_ptr, woke_gpu.data_ptr(), grp_sum_gpu.data_ptr(), 7, 256])
            drv.launch_kernel(fw_fn, (4, 1, 1), (32, 1, 1), fw_args, stream=int(fold_stream.cuda_stream))
            _ = cmg(x_gpu_2)
            with allow_compiler_frontend():
                fold_stream.synchronize()
                torch.cuda.synchronize()
                db_vals = cmg.shared_page_table_buf[db_off : db_off + 16].view(torch.int32).cpu().tolist()
                woke_vals = woke_gpu.cpu().tolist()
                got_sums = grp_sum_gpu.cpu().tolist()
                exp_sums = [
                    float(ref_2[0:128, 0].sum().item()),
                    float(ref_2[128:192, 0].sum().item()),
                    float(ref_2[192:256, 0].sum().item()),
                    float(ref_2[256:320, 0].sum().item()),
                ]
                old_sums = [
                    float(ref[0:128, 0].sum().item()),
                    float(ref[128:192, 0].sum().item()),
                    float(ref[192:256, 0].sum().item()),
                    float(ref[256:320, 0].sum().item()),
                ]
            assert max(abs(a - b) for a, b in zip(exp_sums, old_sums)) > 2.0, "Fresh input did not diverge from run 1"
            assert db_vals == [7, 7, 7, 7], f"Live SM120 fused group doorbells did not wake all 4 groups with pub_epoch=7: {db_vals}"
            assert woke_vals == [1, 1, 1, 1], f"Concurrent waiting fold kernel failed to wake on all 4 groups: {woke_vals}"
            for gi, (gs, es) in enumerate(zip(got_sums, exp_sums)):
                assert abs(gs - es) <= max(1.0, 0.05 * abs(es)), f"Group {gi} fold read stale data upon wakeup: got={gs:.3f} vs exp={es:.3f}"
        finally:
            drv.unload_module(fw_mod)

        # Verify persistent invert_sigma emitted exact (epoch, group, tm, tn) tuples on live RTX 5090 silicon!
        uneven_spec = solve_cta_swizzle_traversal(5, 4, bm=64, bn=64, k_dim=256, quotient_gm=2, quotient_gn=1, fission_epochs=2)
        probe_lines = [
            "typedef int int32_t;",
            'extern "C" __global__ void probe_invert_sigma_uneven(int32_t* out_coords, int32_t g_m, int32_t g_n) {',
            '    const int32_t tot = g_m * g_n, stride = max(1, (int32_t)(gridDim.y * gridDim.x));',
            '    for (int32_t _pstep = blockIdx.y * (int32_t)gridDim.x + blockIdx.x; _pstep < tot; _pstep += stride) {',
            *uneven_spec.emit_cuda_invert_sigma(bm=1, bn=1, step_expr="_pstep"),
            '        if (threadIdx.x == 0) {',
            '            out_coords[_pstep * 4 + 0] = sigma_ep;',
            '            out_coords[_pstep * 4 + 1] = sigma_q_grp;',
            '            out_coords[_pstep * 4 + 2] = bm0;',
            '            out_coords[_pstep * 4 + 3] = bn0;',
            '        }',
            '    }',
            '}',
        ]
        probe_src = "\n".join(probe_lines)
        ksrc = Sm120JitKernelSource(
            kernel_name="probe_invert_sigma_uneven",
            cuda_source=probe_src,
            source_sha256=_hl.sha256(probe_src.encode()).hexdigest(),
            program_kind="probe",
            monoid_kind="c0_add",
            epilogue_ops=(),
            param_names=("out_coords", "g_m", "g_n"),
            param_ctypes=("ptr", "i32", "i32"),
            default_block=(32, 1, 1),
            smem_bytes=0,
            features=(),
        )
        ptx = NvrtcBinding().compile_to_ptx(ksrc.cuda_source)
        mod, fn = drv.load_ptx_module(ptx, ksrc.kernel_name)
        try:
            with allow_compiler_frontend():
                coords_gpu = torch.full((20, 4), -1, dtype=torch.int32, device="cuda")
            packed = pack_kernel_args(ksrc.param_ctypes, [coords_gpu.data_ptr(), 5, 4])
            drv.launch_kernel(fn, (4, 1, 1), (32, 1, 1), packed)
            torch.cuda.synchronize()
            with allow_compiler_frontend():
                got_coords = [tuple(int(v) for v in row) for row in coords_gpu.cpu().tolist()]
            exp_coords = [uneven_spec.invert_sigma(s) for s in range(20)]
            assert got_coords == exp_coords, f"Live RTX 5090 invert_sigma mismatch:\ngot={got_coords}\nexp={exp_coords}"
        finally:
            drv.unload_module(mod)
    finally:
        cmg.close()


def test_codex_round2_counterexamples_closed() -> None:
    """Exact regressions for Round-2 counterexamples: L25 directed bcast, L26/L34 Metal per-group pub_cfg + coded qgrp, L29 capacity, L33 sparse NAX, L49 fail-closed roster."""
    from pathlib import Path
    from mesh_compiler.air_emitter import AirModuleBuilder
    from mesh_compiler.hardware_model import air_capability_for_node
    from mesh_compiler.metal_direct_ring import compute_metal_group_expected_counts, pack_pub_cfg_words

    # L25: directed broadcast with ONLY 0->1 and 0->2 (no 1->2 edge!) succeeds cleanly
    l0 = Locus(0, 0, "COMPUTE_CU", "HBM_UNIFIED")
    l1 = Locus(1, 0, "COMPUTE_CU", "HBM_UNIFIED")
    l2 = Locus(2, 0, "COMPUTE_CU", "HBM_UNIFIED")
    bcast_sol = solve_steiner_placement_and_routing(
        (l0, l1, l2),
        (
            (l0, l1, 40.0, 2.0, "e01"),
            (l0, l2, 40.0, 3.0, "e02"),
        ),
        demand_mode="broadcast", payload_bytes=65536, root_rank=0,
    )
    hop_pairs = {(h.src.node_id, h.dst.node_id) for h in bcast_sol.hypergraph.hops}
    assert hop_pairs == {(0, 1), (0, 2)}, f"Directed broadcast failed to select 0->1, 0->2: {hop_pairs}"

    # L26 & L34: uneven 1x5 G=4 col quotient & ragged (3,5,2) serialize exact per-group thresholds in pub_cfg
    q_1x5 = solve_sync_group_quotient(1, 5, target_groups=4, prefer_axis="col")
    assert q_1x5.group_tile_counts == (2, 1, 1, 1)
    g_cnts, fallback_e, _rps = compute_metal_group_expected_counts(1, 5, strip_count=4, strip_axis="col", q_plan=q_1x5, fused_producer=True)
    assert g_cnts == (2, 1, 1, 1) and fallback_e == 2
    words, _km = pack_pub_cfg_words(
        strip_count=4, expected_tgs_per_strip=fallback_e, row_tiles_per_strip=_rps, total_qwords=128,
        group_expected_counts=g_cnts, strip_pushes=((), (), (), ()), port_u64_off={},
    )
    assert [words[4 + 4 * s + 2] for s in range(4)] == [2, 1, 1, 1]
    assert [words[4 + 4 * s + 3] for s in range(4)] == [2, 3, 4, 5]
    q_rag = solve_sync_group_quotient(10, 2, target_groups=3, prefer_axis="ragged", ragged_group_extents=(3, 5, 2))
    rag_cnts, _, _ = compute_metal_group_expected_counts(10, 2, strip_count=3, strip_axis="ragged", q_plan=q_rag, fused_producer=True)
    assert rag_cnts == (6, 10, 4)

    # L29: capacity invariant over [t, max(t+dur, min_end)) prevents [25, 100.5] overlapping [40, 50] on full-cap DMA
    mk = price_quotient_epoch_makespan(
        [
            ("prod", "apple_nax", 100.0, 4, ()),
            ("blk_wait", "aux_eng", 40.0, 1, ()),
            ("dma_block", "dma_nhi", 10.0, 1, ("blk_wait",)),
            ("dma_pipe", "dma_nhi", 2.0, 4, ("prod",)),
        ],
        quotient_overlap_pairs={"dma_pipe": ("prod", 4)},
    )
    se = {oid: (st, en) for oid, st, en in mk.op_start_end_us}
    assert se["dma_block"] == (40.0, 50.0)
    assert se["dma_pipe"][0] >= 50.0 - 1e-6, f"dma_pipe overlapped full-cap dma_block [40,50]: {se['dma_pipe']}"
    # Verify total utilization on dma_nhi never exceeds 1.0 at any event point
    dma_ivs = [se["dma_block"], se["dma_pipe"]]
    for p in sorted({t for iv in dma_ivs for t in iv}):
        used = sum(1.0 for st, en in dma_ivs if st <= p + 1e-9 and en > p + 1e-9)
        assert used <= 1.0 + 1e-9, f"DMA over-capacity ({used}) at t={p}: {dma_ivs}"

    # L33 & L34: sparse_tiles=True emits cleanly (zero UnboundLocalError) & coded NAX publish forwards qgrp_var!
    mb = AirModuleBuilder(air_capability_for_node(get_node_arch("m5_max")))
    sp_sparse = mb.emit_nax_composed_gemm("sparse_q", 256, 256, 32, 32, M_exact=128, sparse_tiles=True)
    assert "define void @sparse_q(" in sp_sparse.air_ir
    sp_coded = mb.emit_nax_composed_gemm(
        "coded_pub_q", 256, 256, 32, 64, M_exact=128,
        pub_mode=True, publish_wire_codec="had8",
        sram_budget_bytes=32768, quotient_gm=2,
    )
    assert "%nc_wc_pub_s = add nuw i32 0, %sigma_qgrp" in sp_coded.air_ir
    assert "%nc_wc_pub_gei = add nuw i64 %nc_wc_pub_s4, 6" in sp_coded.air_ir

    # L49: fail-closed M6 cluster discovery raises RuntimeError on missing roster (zero silent fallback)
    import sys as _sys
    bin_dir = str(Path(__file__).resolve().parents[2] / "bin")
    if bin_dir not in _sys.path:
        _sys.path.insert(0, bin_dir)
    import mesh_pareto_dist as mpd  # type: ignore[import-not-found]
    with pytest.raises(RuntimeError, match="M6 cluster roster missing"):
        mpd._discover_m6_cluster_tcp_nodes(Path("/nonexistent/mesh_root_check"))


def test_codex_round3_counterexamples_closed(tmp_path: Any) -> None:
    """Exact regressions for all Round-3 counterexamples: L26 unfused 5-page group scan, L27 downstream bm isolation, L28 oz3 no double-swizzle, L41 Metal discharged wire_codec override, L42 cross-stratum VC parity, L45 physical relay fan-in slab sizing, L49 blank ssh fail-loud."""
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from mesh_compiler.abi_schema import unpack_sm120_tile_fold_op_flags, unpack_sm120_tile_publish_op_flags
    from mesh_compiler.fabric_flow_ir import (
        CollectiveStagePlan,
        StageFlowSlice,
        StratumPlacementPlan,
        StratumRankAssignment,
    )
    from mesh_compiler.graph_lowering_dp import compute_transfer_slab_bytes, solve_cache_bounded_outer_fission
    from mesh_compiler.metal_direct_ring import compute_metal_group_partition, pack_pub_cfg_words
    from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph, _BufBinding
    from mesh_compiler.page_table_ir import ProgramPageTableEntry, WaveSlabLifetime, pack_cooperative_page_table
    from mesh_compiler.sm120_backend import CompiledSM120MeshGraph
    from mesh_compiler.solved_graph_executor import align_up, apply_discharged_transfer_plans

    # L26: unfused 5-page kick with G=4 serializes thresholds (2,1,1,1) AND row ends (2,3,4,5) scanned by AIR epilogue
    g_cnts, exp0, rps, g_ends = compute_metal_group_partition(5, 1, strip_count=4, strip_axis="row", fused_producer=False)
    assert g_cnts == (2, 1, 1, 1) and g_ends == (2, 3, 4, 5)
    words, _ = pack_pub_cfg_words(
        strip_count=4, expected_tgs_per_strip=exp0, row_tiles_per_strip=rps, total_qwords=128,
        group_expected_counts=g_cnts, group_row_ends=g_ends, strip_pushes=((), (), (), ()), port_u64_off={},
    )
    assigned = [next((s for s in range(4) if pg < words[7 + 4 * s]), 3) for pg in range(5)]
    assert assigned == [0, 0, 1, 2, 3]
    assert tuple(assigned.count(s) for s in range(4)) == g_cnts
    ep_ir = _emit_air_pub_epilogue_ir("%group", pfx="akpub")
    assert "akpub_gscan_h:" in ep_ir and "add nuw i64 %akpub_gi4, 7" in ep_ir

    # L27: appending an independent bm=128 op AFTER a transfer does not collapse a 128-row bm=32 producer to 1 epoch
    node = get_node_arch("m5_max")
    g_base = MeshIRGraph(
        values={
            "x": IRValue("x", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "w1": IRValue("w1", (256, 256), nir.MG_DTYPE_BF16, 256 * 256 * 2, buf_kind=0),
            "h1": IRValue("h1", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
            "y": IRValue("y", (128, 256), nir.MG_DTYPE_BF16, 128 * 256 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(nir.MG_OP_LINEAR, nir.MG_DTYPE_BF16, ["x", "w1"], ["h1"], [128, 256, 256, 0, 0, 0, 0, 0], op=ContractOp(trans_a=False, trans_b=True), attrs={"node_id": "mm_prod"}),
            IRNode(nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_BF16, ["h1"], ["y"], [128, 256, 0, 0, 0, 0, 0, 0], op=TransferOp(collective_kind="allreduce", combine=SUM_COMBINE_IR), attrs={"node_id": "ar0"}),
        ],
    )
    fab4 = InterconnectFabric(
        fabric_id="ring4_test",
        links=tuple(
            InterconnectLink(f"l{i}_{(i + 1) % 4}", "tb5_rdma", 10.0, 2.0, src_node=i, dst_node=(i + 1) % 4)
            for i in range(4)
        ) + tuple(
            InterconnectLink(f"l{(i + 1) % 4}_{i}", "tb5_rdma", 10.0, 2.0, src_node=(i + 1) % 4, dst_node=i)
            for i in range(4)
        ),
    )
    solved_b = compile_to_solved_tile_graph(g_base, node, input_names=["x"], output_names=["y"], world_size=4, fabric=fab4)
    prod_op = next(o for o in solved_b.ops if o.op_id == "mm_prod")
    xfer_op = next(o for o in solved_b.ops if o.op_id == "ar0")
    assert prod_op.plan is not None
    prod_bm32 = replace(prod_op, plan=replace(prod_op.plan, bm=32), est_us=50.0)
    xfer_slow = replace(xfer_op, est_us=40.0)
    post_bm128 = replace(prod_op, op_id="mm_post", in_edges=("y",), out_edges=("z",), plan=replace(prod_op.plan, bm=128))
    cex_b0 = solved_b.solver_ledger.get("collective_execution", "ar0")
    assert cex_b0 is not None
    ld_slow = solved_b.solver_ledger.with_property(
        "collective_execution", "ar0", replace(cex_b0, est_us=45.0),
        producer="test_l27", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True,
    )
    fp_without = solve_cache_bounded_outer_fission(
        [prod_bm32, xfer_slow], solved_b.edges, ld_slow, node, world_size=4,
    )
    fp_with_post = solve_cache_bounded_outer_fission(
        [prod_bm32, xfer_slow, post_bm128], solved_b.edges, ld_slow, node, world_size=4,
    )
    assert fp_without.fission_factor >= 2 and fp_without.speedup > 1.0, f"Expected fission enabled without post op: {fp_without}"
    assert fp_with_post.fission_factor == fp_without.fission_factor and abs(fp_with_post.speedup - fp_without.speedup) < 1e-9

    # L28: air_megakernel skips outer swizzle on _oz3_ kernels EVEN when op_traversals has a matching precomputed traversal
    src_mk = Path(__file__).resolve().parents[1] / "mesh_compiler" / "air_megakernel.py"
    mk_txt = src_mk.read_text(encoding="utf-8")
    idx_oz_skip = mk_txt.find('if "seam" in base_oid.lower() or "_oz3_" in k_nm_l')
    idx_pre_trav = mk_txt.find("pre_trav = (op_traversals.get(d_oid)")
    assert 0 < idx_oz_skip < idx_pre_trav, "air_megakernel must check _oz3_ skip BEFORE op_traversals lookup"

    # L41: Metal discharged wire_codec="had8" overrides stage wire_codec="bf16" on BOTH single-stage and multi-stage paths
    captured_wcs: list[tuple[str, str]] = []
    class _MockSession:
        gpu_ring_buf: Any = object()
        gpu_ring_bias = 0
        def register_crossing(self, *, op_id: str, stage_plan: Any, **kw: Any) -> Any:
            captured_wcs.append(("register", str(getattr(stage_plan, "wire_codec", ""))))
            return SimpleNamespace(
                await_mode="reduce", has_tx=True, sharded_tx=False, strip_count=1,
                pages_per_frame=1, total_gather_pages=1, shard_bytes=4096,
                rank_byte_offsets=(0, 0), tx_bufs=(object(), object()),
                pub_done_bufs=(object(), object()), pub_cfg_bufs=(object(), object()),
            )
    def _mock_emit_aot(sess: Any, cr: Any, **kw: Any) -> list[Any]:
        captured_wcs.append(("emit", str(kw.get("wire_codec", ""))))
        return []
    fake_self: Any = SimpleNamespace(
        rank=0, world_size=2, _gen_slots=2, _fused_producer_map={}, _chained_transfer_map={}, _chain_pub_ops=set(),
        _ensure_direct_ring_session=lambda: _MockSession(),
        _emit_aot_crossing=_mock_emit_aot,
    )
    fake_mbuf: Any = object()
    fake_buf = _BufBinding(fake_mbuf, 0, 4096)
    fake_ctx: Any = SimpleNamespace(
        solved=SimpleNamespace(edges={"h1": SimpleNamespace(num_elems=2048), "y": SimpleNamespace(num_elems=2048)}),
        edge_binding=lambda nm: fake_buf,
    )
    dx_had8 = SimpleNamespace(wire_codec="had8", transport_kind="direct_ring")
    cex_b = solved_b.solver_ledger.get("collective_execution", "ar0")
    assert cex_b is not None
    st_bf16_0 = replace(cex_b.stages[0], stage_idx=0, role="all_reduce", peer_mask=0b11, shard_bytes=4096, shard_pages=1, tx_pages=1, row_offset=0, tx_row_offset=0, row_count=16, strip_count=1, wire_codec="bf16")
    st_bf16_1 = replace(st_bf16_0, stage_idx=1, role="all_gather")
    cex_1st = replace(cex_b, stages=(st_bf16_0,), participants=(0, 1), world_size=2, discharged_crossing_transport=dx_had8)
    cex_2st = replace(cex_1st, stages=(st_bf16_0, st_bf16_1))
    for cex_t in (cex_1st, cex_2st):
        ld_m = SolverLedger.empty()
        ld_m = ld_m.with_property("collective_execution", "ar0", cex_t, producer="test_l41", consumer_scope=SCOPE_EXECUTION_BACKEND)
        ld_m = ld_m.with_property("wire_codec", "ar0", "bf16", producer="test_l41", consumer_scope=SCOPE_EXECUTION_BACKEND)
        ld_m = ld_m.with_property("crossing_transport", "ar0", dx_had8, producer="test_l41", consumer_scope=SCOPE_EXECUTION_BACKEND)
        with ld_m.discharge_scope(scope=SCOPE_EXECUTION_BACKEND, consumer_name="test_l41_metal") as rec_m:
            CompiledMetalSolvedGraph._compile_transfer_op(fake_self, xfer_op, fake_ctx, [], {}, rec_m)
    assert captured_wcs == [
        ("register", "had8"), ("emit", "had8"),
        ("register", "had8"), ("register", "had8"), ("emit", "had8"), ("emit", "had8"),
    ], f"Metal failed to override stage bf16 with discharged had8: {captured_wcs}"

    # L42: stratum_leader_merge emits IDENTICAL SM120 vc_eff on multi-rank leader rank 0 and singleton leader rank 2
    sm_node = get_node_arch("sm120_rtx5090")
    g_sm = MeshIRGraph(
        values={
            "x": IRValue("x", (32, 128), nir.MG_DTYPE_BF16, 32 * 128 * 2, buf_kind=1),
            "y": IRValue("y", (32, 128), nir.MG_DTYPE_BF16, 32 * 128 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_BF16, ["x"], ["y"], [32 * 128, 32, 128, 0, 0, 0, 0, 0], op=TransferOp(collective_kind="allreduce", combine=SUM_COMBINE_IR), attrs={"node_id": "ar0", "collective_kind": "allreduce", "wire_codec": "bf16"}),
        ],
    )
    fab3 = InterconnectFabric(
        fabric_id="sm3_test",
        links=tuple(
            InterconnectLink(f"p{u}_{v}", "pcie_p2p", 50.0, 2.0, src_node=u, dst_node=v)
            for u in range(3) for v in range(3) if u != v
        ),
    )
    solved_sm = compile_to_solved_tile_graph(g_sm, sm_node, input_names=["x"], output_names=["y"], world_size=3, fabric=fab3)
    cex_base = solved_sm.solver_ledger.get("collective_execution", "ar0")
    assert cex_base is not None
    sub_st = replace(
        cex_base.stages[0], stage_idx=0, role="reduce_scatter", peer_mask=0b11, shard_bytes=32 * 128 * 2,
        shard_pages=1, tx_pages=1, row_offset=0, tx_row_offset=0, row_count=32, strip_count=1, wire_codec="bf16",
        flow_slices=(
            StageFlowSlice(0, 1, 0, 0, (0, 1), (0,), 0, 1, 0, 50.0),
            StageFlowSlice(1, 0, 0, 0, (1, 0), (0,), 0, 1, 0, 50.0),
        ),
    )
    sub_cex = replace(cex_base, stages=(sub_st,), world_size=2, participants=(0, 1))
    lead_st = replace(
        cex_base.stages[0], stage_idx=0, role="all_reduce", peer_mask=0b101, shard_bytes=32 * 128 * 2,
        shard_pages=1, tx_pages=1, row_offset=0, tx_row_offset=0, row_count=32, strip_count=1, wire_codec="bf16",
        flow_slices=(
            StageFlowSlice(0, 2, 0, 0, (0, 2), (0,), 0, 1, 0, 50.0),
            StageFlowSlice(2, 0, 0, 0, (2, 0), (0,), 0, 1, 0, 50.0),
        ),
    )
    stratum_pl = StratumPlacementPlan(
        assignments=(
            StratumRankAssignment("hi", 800, "bf16", True, (0, 1), "bf16", 50.0, 2.0, 52.0, collective_plan=sub_cex),
            StratumRankAssignment("lo", 200, "bf16", True, (2,), "bf16", 20.0, 0.0, 20.0, collective_plan=None),
        ),
        merge_comm_us=5.0, partitioned_est_us=55.0, uniform_est_us=80.0,
        use_partitioned=True, speedup=1.45, total_ranks=3,
    )
    cex_het = replace(cex_base, stages=(lead_st,), world_size=3, participants=(0, 1, 2), discharged_mixed_stratum_tp_plan=stratum_pl)
    r0_cex, _ = apply_discharged_transfer_plans(cex_het, rank=0, world_size=3, total_rows=32, row_bytes=256)
    r2_cex, _ = apply_discharged_transfer_plans(cex_het, rank=2, world_size=3, total_rows=32, row_bytes=256)
    assert r0_cex.stages[-1].role == "stratum_leader_merge" and r2_cex.stages[-1].role == "stratum_leader_merge"
    assert r0_cex.stages[-1].stage_idx == r2_cex.stages[-1].stage_idx
    assert r0_cex.stages[-1].src_stage_idx == 0 and r2_cex.stages[-1].src_stage_idx == -1
    ld_het = solved_sm.solver_ledger.with_property("collective_execution", "ar0", cex_het, producer="test_het", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    solved_het = replace(solved_sm, solver_ledger=ld_het)
    cmg_l0 = CompiledSM120MeshGraph(solved_het, world_size=3, rank=0, node=sm_node)
    cmg_l2 = CompiledSM120MeshGraph(solved_het, world_size=3, rank=2, node=sm_node)
    r0_merge_pub_vcs = [unpack_sm120_tile_publish_op_flags(int(d.flags))["vc_id"] for d in cmg_l0.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_PUBLISH)]
    r2_merge_rx_vcs = [unpack_sm120_tile_fold_op_flags(int(d.flags))["vc_id"] for d in cmg_l2.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)]
    r2_merge_pub_vcs = [unpack_sm120_tile_publish_op_flags(int(d.flags))["vc_id"] for d in cmg_l2.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_PUBLISH)]
    r0_merge_rx_vcs = [unpack_sm120_tile_fold_op_flags(int(d.flags))["vc_id"] for d in cmg_l0.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)]
    assert r0_merge_pub_vcs[-1] == r2_merge_rx_vcs[0], f"Leader merge VC mismatch 0->2: {r0_merge_pub_vcs[-1]} vs {r2_merge_rx_vcs[0]}"
    assert r2_merge_pub_vcs[0] == r0_merge_rx_vcs[-1], f"Leader merge VC mismatch 2->0: {r2_merge_pub_vcs[0]} vs {r0_merge_rx_vcs[-1]}"

    # L45: 8 disjoint 1 MiB logical flows routed through 1 physical relay size slab >= 8 MiB + flags/seqs AND fit inside slab!
    one_mb = 1024 * 1024
    relay_loc = Locus(8, 0, "COMPUTE_CU", "HBM_UNIFIED")
    fanin_hops = tuple(
        Hop(Locus(r, 0, "COMPUTE_CU", "HBM_UNIFIED"), relay_loc, "pcie_p2p", vc_id=0)
        for r in range(8)
    ) + tuple(
        Hop(relay_loc, Locus(9 + r, 0, "COMPUTE_CU", "HBM_UNIFIED"), "pcie_p2p", vc_id=0)
        for r in range(8)
    )
    rhg_fanin = RoutingHypergraph(sources=(), sinks=(), hops=fanin_hops, fold_vertices=())
    disjoint_slices = tuple(
        StageFlowSlice(r, 9 + r, 0, 0, (r, 8, 9 + r), (0, 0), 0, 1, 0, 50.0)
        for r in range(8)
    )
    st_fanin = replace(
        cex_base.stages[0], stage_idx=0, role="all_to_all", peer_mask=(1 << 17) - 1, shard_bytes=one_mb,
        shard_pages=1, tx_pages=1, row_offset=0, tx_row_offset=0, row_count=512,
        strip_count=1, wire_codec="bf16", flow_slices=disjoint_slices, routing_hypergraph=rhg_fanin,
    )
    cex_fanin = replace(cex_base, stages=(st_fanin,), world_size=17, participants=tuple(range(17)), routing_hypergraph=rhg_fanin)
    g_1mb = MeshIRGraph(
        values={
            "x": IRValue("x", (512, 1024), nir.MG_DTYPE_BF16, one_mb, buf_kind=1),
            "y": IRValue("y", (512, 1024), nir.MG_DTYPE_BF16, one_mb, buf_kind=1),
        },
        nodes=[IRNode(nir.MG_OP_ALLREDUCE, nir.MG_DTYPE_BF16, ["x"], ["y"], [512 * 1024, 512, 1024, 0, 0, 0, 0, 0], op=TransferOp(collective_kind="allreduce", combine=SUM_COMBINE_IR), attrs={"node_id": "ar0", "collective_kind": "allreduce", "wire_codec": "bf16"})],
    )
    solved_1mb = compile_to_solved_tile_graph(g_1mb, sm_node, input_names=["x"], output_names=["y"], world_size=2)
    slab_b = compute_transfer_slab_bytes(
        solved_1mb.ops[0], cex_fanin, enbytes={"x": one_mb, "y": one_mb}, node=sm_node, world_size=17,
    )
    assert slab_b >= 16 * one_mb, f"Production compute_transfer_slab_bytes under-sized 8-fanin 1 MiB relay: {slab_b}"
    slab_lt = (WaveSlabLifetime("__slab_ar0", slab_b, 0, 1, vc_id=0),)
    pt_fan = pack_cooperative_page_table(
        (ProgramPageTableEntry("main", 0, (), slab_lt, ()),),
        page_bytes=4096,
    )
    ld_fan = solved_1mb.solver_ledger.with_property("collective_execution", "ar0", cex_fanin, producer="test_fan", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True).with_property("wire_codec", "ar0", "bf16", producer="test_fan", consumer_scope=SCOPE_EXECUTION_BACKEND, allow_refine=True)
    solved_fan = replace(solved_1mb, solver_ledger=ld_fan, page_table_plan=pt_fan, slab_lifetimes=slab_lt)
    cmg_fan = CompiledSM120MeshGraph(solved_fan, world_size=17, rank=8, node=sm_node)
    rx_slot_bytes = sum(int(cmg_fan.slot_bytes[i]) for i, nm in enumerate(cmg_fan.slot_names) if "ar0__st0" in nm and "rx" in nm)
    assert rx_slot_bytes >= 8 * one_mb, f"Expected >= 8 MiB RX slots on relay rank 8, got {rx_slot_bytes}"
    slab_key_fan = next(k for k in cmg_fan.page_table_slab_offsets if k.endswith("__slab_ar0"))
    slab_off_fan = int(cmg_fan.page_table_slab_offsets[slab_key_fan])
    expected_pt_fan = align_up(max(64, int(pt_fan.total_page_table_bytes)))
    assert int(cmg_fan.slot_bytes[cmg_fan._shared_pt_slot]) == expected_pt_fan, (
        f"SM120 relay rank 8 escaped colored slab: arena={cmg_fan.slot_bytes[cmg_fan._shared_pt_slot]}B > planned={expected_pt_fan}B"
    )
    pt_sid_fan = int(cmg_fan._shared_pt_slot)
    max_carved_end = max(
        align_up(int(cmg_fan.slot_alias_offset[i]) + int(cmg_fan.slot_bytes[i]), 256)
        for i, nm in enumerate(cmg_fan.slot_names)
        if nm.startswith("ar0__") and int(cmg_fan.slot_alias_base[i]) == pt_sid_fan
    )
    assert max_carved_end <= slab_off_fan + slab_b, (
        f"SM120 relay rank 8 overflowed sized slab: {max_carved_end} > {slab_off_fan + slab_b}"
    )

    # L49: named M6 host with blank ssh target must raise RuntimeError (never silently omitted)
    import sys as _sys
    bin_dir = str(Path(__file__).resolve().parents[2] / "bin")
    if bin_dir not in _sys.path:
        _sys.path.insert(0, bin_dir)
    import mesh_pareto_dist as mpd
    etc_dir = Path(tmp_path) / "etc"
    etc_dir.mkdir(parents=True, exist_ok=True)
    (etc_dir / "fleet-ops-roster.json").write_text(
        json.dumps({"nodes": [{"id": "m6v1", "ssh": "m6v1"}, {"id": "m6v2", "ssh": ""}]}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="missing required 'ssh' target"):
        mpd._discover_m6_cluster_tcp_nodes(Path(tmp_path))
