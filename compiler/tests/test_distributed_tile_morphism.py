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
    assert "fission_m_bounds" in md0 and md0["fission_m_bounds"][0][0] == 0
    assert "quotient_gm" in md0 and "quotient_gn" in md0
    assert "fission_epochs" not in md_unrel, "Unrelated op must NOT be annotated by stage_transfer_ids fission!"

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

    # Verify L45 slab binding: carved strictly inside colored slab without arena extension beyond page_table_plan
    assert cmg._bound_ipc_slab_offsets.get("ar0") == solved_2d.page_table_plan.slab_offsets[slab_key]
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

        # Verify live RTX 5090 fused epilogue published pub_epoch=7 to every group doorbell slot!
        db_sid = cmg.slot_index("mm0__pub_doorbell")
        db_off = int(cmg.slot_alias_offset[db_sid])
        assert cmg.shared_page_table_buf is not None
        with allow_compiler_frontend():
            torch.cuda.synchronize()
            db_vals = cmg.shared_page_table_buf[db_off : db_off + 16].view(torch.int32).cpu().tolist()
        assert db_vals == [7, 7, 7, 7], f"Live SM120 fused group doorbells did not wake all 4 groups with pub_epoch=7: {db_vals}"

        # Verify persistent invert_sigma emitted exact (epoch, group, tm, tn) tuples on live RTX 5090 silicon!
        import hashlib as _hl
        from mesh_compiler.sm120_jit_codegen import Sm120JitKernelSource
        from mesh_compiler.sm120_nvrtc_runtime import CudaDriverBinding, NvrtcBinding, pack_kernel_args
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
        drv = CudaDriverBinding()
        drv.ensure_context(0)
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
