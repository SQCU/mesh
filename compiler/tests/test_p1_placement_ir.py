# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P1: PlacementSpec, ReductionState, TensorType & Resharding Lattice."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mesh_compiler.algebra import ALG_C0_COMM, ALG_C1_LIFTED, RED_MAX_F32
from mesh_compiler.codec_registry import IDENTITY_BASIS, RAD_FWHT64_BASIS, MemScope
from mesh_compiler.placement_ir import (
    CollectiveKind,
    DeviceMesh,
    OpAlgebraicKind,
    PlacementSpec,
    PlacementTypeError,
    ReductionState,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
    derive_reshard_path,
    type_check_graph,
)


def test_rtx5090_cluster_mesh_and_type_validation() -> None:
    mesh = DeviceMesh.rtx5090_cluster(nodes=2, gpus_per_node=2)
    assert mesh.world_size == 4
    assert mesh.axis("node").size == 2
    assert mesh.axis("gpu").size == 2
    assert mesh.axis("gpu").bw_gBps > mesh.axis("node").bw_gBps

    # Reject same axis used as both shard and pending partial
    bad = TensorType(
        shape=("B", 2816),
        placement=PlacementSpec.shard(1, "gpu"),
        reduction=ReductionState.partial_sum("gpu"),
    )
    with pytest.raises(PlacementTypeError, match="both sharded and pending-partial"):
        bad.validate(mesh)

    # Reject unknown codec or mismatched ortho basis
    bad_basis = TensorType(
        shape=("B", 1, 512),
        storage_codec="keqv_bs46_v1",
        ortho_basis=IDENTITY_BASIS,
        mem_scope=MemScope.KV_POOL,
    )
    with pytest.raises(PlacementTypeError, match="ortho_basis"):
        bad_basis.validate(mesh)

    good_kv = TensorType(
        shape=("B", 1, 512),
        placement=PlacementSpec.shard("kv_seq", "gpu"),
        storage_codec="keqv_bs46_v1",
        ortho_basis=RAD_FWHT64_BASIS,
        mem_scope=MemScope.KV_POOL,
    )
    good_kv.validate(mesh)


def test_tp2_row_parallel_forces_allreduce_while_tp1_dense_emits_zero_collectives() -> (
    None
):
    mesh = DeviceMesh.rtx5090_cluster(nodes=2, gpus_per_node=2)

    # Case A: TP=2 RowParallel o_proj outputs Partial(C0, sum, gpu) -> RMSNorm requires
    # Concrete
    o_partial = TensorType(
        shape=("B", 2816),
        placement=PlacementSpec.replicated(),
        reduction=ReductionState.partial_sum("gpu"),
    )
    rms_in = TensorType(
        shape=("B", 2816),
        placement=PlacementSpec.replicated(),
        reduction=ReductionState.concrete(),
    )
    g_tp2 = TypedLayerGraph(
        name="tp2_o_to_rms",
        input_types={"o_out": o_partial},
        nodes=(
            TypedIRNode(
                name="rms",
                op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
                inputs=("o_out",),
                output="normed",
                in_types=(rms_in,),
                out_type=rms_in,
            ),
        ),
    )
    edges_tp2 = type_check_graph(g_tp2, mesh)
    morphs = edges_tp2[("o_out", "rms:in0")]
    assert len(morphs) == 1
    assert morphs[0].kind == CollectiveKind.ALL_REDUCE
    assert morphs[0].axes == ("gpu",)
    assert morphs[0].alg_class == ALG_C0_COMM
    assert morphs[0].estimate_comm_us(mesh, 48 * 2816 * 2) > 0.0

    # Case B: TP=1 Dense Replicated outputs Concrete -> ZERO collectives!
    o_rep = TensorType(
        shape=("B", 2816),
        placement=PlacementSpec.shard(0, "node", "gpu"),
        reduction=ReductionState.concrete(),
    )
    g_tp1 = TypedLayerGraph(
        name="tp1_o_to_rms",
        input_types={"o_out": o_rep},
        nodes=(
            TypedIRNode(
                name="rms",
                op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
                inputs=("o_out",),
                output="normed",
                in_types=(o_rep,),
                out_type=o_rep,
            ),
        ),
    )
    edges_tp1 = type_check_graph(g_tp1, mesh)
    assert edges_tp1[("o_out", "rms:in0")] == ()

    # Case C: Passing unreduced Partial directly into RMSNorm input type MUST fail
    # closed!
    g_illegal = TypedLayerGraph(
        name="illegal_partial_rms",
        input_types={"o_out": o_partial},
        nodes=(
            TypedIRNode(
                name="rms",
                op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
                inputs=("o_out",),
                output="normed",
                allow_partial_input=True,
                in_types=(o_partial,),
                out_type=rms_in,
            ),
        ),
    )
    with pytest.raises(PlacementTypeError, match="unreduced Partial"):
        type_check_graph(g_illegal, mesh)


def test_cp_attention_c1_lifted_and_ep_alltoall_wire_codec_scaling() -> None:
    mesh = DeviceMesh.rtx5090_cluster(nodes=2, gpus_per_node=2)

    # Hierarchical CP attention emits Partial(ALG_C1_LIFTED, online_softmax, (node,
    # gpu))
    cp_partial = TensorType(
        shape=("B", 16, 512),
        placement=PlacementSpec.replicated(),
        reduction=ReductionState.partial_online_softmax("node", "gpu"),
    )
    cp_concrete = TensorType(
        shape=("B", 16, 512),
        placement=PlacementSpec.replicated(),
        reduction=ReductionState.concrete(),
    )
    cp_morphs = derive_reshard_path(cp_partial, cp_concrete, mesh)
    assert len(cp_morphs) == 1
    assert cp_morphs[0].kind == CollectiveKind.HIER_SOFTMAX_REDUCE
    assert cp_morphs[0].alg_class == ALG_C1_LIFTED
    t_intra = derive_reshard_path(
        TensorType(
            ("B", 16, 512), reduction=ReductionState.partial_online_softmax("gpu")
        ),
        cp_concrete,
        mesh,
    )[0].estimate_comm_us(mesh, 48 * 16 * 512 * 2)
    t_hier = cp_morphs[0].estimate_comm_us(mesh, 48 * 16 * 512 * 2)
    assert t_hier > t_intra > 0.0

    # Resident EP=4 AllToAll with sel_top2_had_int4_wire_v1 is strictly faster than BF16
    tok_dp = TensorType(("B", 2816), placement=PlacementSpec.shard(0, "node", "gpu"))
    tok_ep = TensorType(
        ("B", 2816), placement=PlacementSpec.shard("expert", "node", "gpu")
    )
    m_bf16 = derive_reshard_path(tok_dp, tok_ep, mesh, wire_codec="bf16", top_k=8)
    m_had4 = derive_reshard_path(
        tok_dp, tok_ep, mesh, wire_codec="sel_top2_had_int4_wire_v1", top_k=8
    )
    assert m_bf16[0].kind == CollectiveKind.ALL_TO_ALL_DISPATCH
    assert m_had4[0].estimate_comm_us(mesh, 64 * 2816 * 2) < m_bf16[0].estimate_comm_us(
        mesh, 64 * 2816 * 2
    )

    # ReduceScatter selected automatically when Partial(C0) targets a sharded dim!
    rs = derive_reshard_path(
        TensorType(("B", 2816), reduction=ReductionState.partial_sum("gpu")),
        TensorType(("B", 2816), placement=PlacementSpec.shard(0, "gpu")),
        mesh,
    )
    assert len(rs) == 1 and rs[0].kind == CollectiveKind.REDUCE_SCATTER
    assert rs[0].alg_class == ALG_C0_COMM


def test_resharding_requires_compatible_product_types():
    mesh = DeviceMesh.rtx5090_cluster()
    src = TensorType((2,))
    for dst in (
        TensorType((300,)),
        replace(src, mem_scope=MemScope.KV_POOL),
        replace(src, storage_codec="kv_fp8_v1"),
        replace(src, storage_codec="keqv_bs46_v1", ortho_basis=RAD_FWHT64_BASIS),
        replace(src, ortho_basis=RAD_FWHT64_BASIS),
    ):
        with pytest.raises(PlacementTypeError):
            derive_reshard_path(src, dst, mesh)

    pending = replace(src, reduction=ReductionState.partial_sum("node", "gpu"))
    dst = replace(src, reduction=ReductionState(ALG_C0_COMM, RED_MAX_F32, ("gpu",)))
    with pytest.raises(PlacementTypeError, match="red_op"):
        derive_reshard_path(pending, dst, mesh)


def test_expert_routing_preserves_and_converts_independent_batch_axes():
    mesh = DeviceMesh.rtx5090_cluster()
    batch = TensorType(("B", 8), PlacementSpec.shard(0, "node", "gpu"))
    experts = replace(batch, placement=PlacementSpec.shard("expert", "gpu"))
    gather, dispatch = derive_reshard_path(batch, experts, mesh)
    assert (gather.kind, gather.dim, gather.axes) == (
        CollectiveKind.ALL_GATHER,
        0,
        ("node",),
    )
    assert (dispatch.kind, dispatch.token_axes) == (
        CollectiveKind.ALL_TO_ALL_DISPATCH,
        ("gpu",),
    )
    combine, shard = derive_reshard_path(experts, batch, mesh)
    assert (combine.kind, combine.token_axes) == (
        CollectiveKind.ALL_TO_ALL_COMBINE,
        ("gpu",),
    )
    assert (shard.kind, shard.dim, shard.axes) == (
        CollectiveKind.LOCAL_SLICE,
        0,
        ("node",),
    )

    grouped = replace(
        experts, placement=PlacementSpec(((0, ("node",)), ("expert", ("gpu",))))
    )
    assert derive_reshard_path(batch, grouped, mesh) == (dispatch,)
    assert derive_reshard_path(grouped, batch, mesh) == (combine,)
    for m in (dispatch, combine):
        cost = m.estimate_comm_us(mesh, 65536)
        assert cost == replace(m, top_k=1).estimate_comm_us(mesh, 65536)
        axis = mesh.axis("gpu")
        assert cost == pytest.approx(
            axis.latency_us * 1.2 + 65536 / (1000 * axis.bw_gBps)
        )


def test_tb5_cost_uses_physical_routes_and_heterogeneous_groups():
    from mesh_compiler.placement_ir import MeshAxis, ReshardMorphism
    from mesh_compiler.topology import TopologyGraph

    pair = DeviceMesh.m5_ultra_cluster()
    ar = ReshardMorphism(CollectiveKind.ALL_REDUCE, ("node",))
    assert ar.estimate_comm_us(pair, 29_500) == pytest.approx(17)
    assert pair.max_share_for_axes(("node",)) == 0.5
    assert pair.hardware_profile.mem_bw_gbs == 760

    topo = TopologyGraph.cluster_5node()
    mesh = DeviceMesh.from_topology(
        topo, shares={"A": 3, "B": 3, "C": 2, "D": 2, "M": 1}
    )
    assert mesh.max_share_for_axes(()) == 1
    assert mesh.max_share_for_axes(("node",)) == pytest.approx(3 / 11)
    # Two physical hops for the furthest endpoints, six tree rounds for five ranks.
    base = ar.estimate_comm_us(mesh, 0)
    assert base == pytest.approx(6 * (16 + 1.5))
    assert ar.estimate_comm_us(mesh, 1e6) - base == pytest.approx(
        1e6 * (2 * 4 / 5) / (1000 * topo.bottleneck_rate_gbs())
    )
    ring = DeviceMesh.m5_ultra_cluster(4)
    assert ring.world_size == 4
    assert ar.estimate_comm_us(ring, 0) == 4 * 32
    rectangular = replace(
        ring,
        axes=(
            MeshAxis("x", 2, "tb5_rdma", 20, 16),
            MeshAxis("y", 2, "tb5_rdma", 20, 16),
        ),
        rank_shares=(1, 3, 5, 7),
    )
    assert rectangular.max_share_for_axes(("x",)) == pytest.approx(5 / 6)
    assert rectangular.max_share_for_axes(("y",)) == pytest.approx(3 / 4)
    assert rectangular.max_share_for_axes(("x", "y")) == 7 / 16


def test_effect_conflicts_across_engines_groups_and_write_targets():
    from mesh_compiler.codec_registry import (
        CollectiveEffect,
        EffectSpec,
        effects_conflict,
    )

    compute = EffectSpec(engine="gpu_nax", mutates=("cache",))
    rdma = EffectSpec(engine="tb5_rdma", writes=("recv",))
    assert not effects_conflict(compute, rdma)
    assert effects_conflict(compute, replace(rdma, engine="gpu_nax"))
    assert effects_conflict(compute, replace(rdma, writes=("cache",)))
    assert not effects_conflict(EffectSpec(), EffectSpec())
    comm = CollectiveEffect("dispatch", group_name="experts")
    assert effects_conflict(
        replace(compute, collective=comm),
        replace(rdma, collective=replace(comm, kind="combine")),
    )
    unnamed = EffectSpec(collective=CollectiveEffect("reduce"))
    assert not effects_conflict(unnamed, unnamed)
