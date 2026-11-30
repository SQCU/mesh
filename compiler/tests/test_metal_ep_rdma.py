# SPDX-License-Identifier: Apache-2.0
"""Tests for Metal 4 /mesh0 RDMA EP lowering, FWHT-64 simulator, and attestation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
from mesh_compiler.codec_registry import (
    EffectSpec,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
)
from mesh_compiler.compiled_plan import EntrypointKind, ScopedWorkspaceOwner
from mesh_compiler.metal_ep_rdma import (
    METAL_CP_OP_KIND,
    METAL_EP_BACKEND,
    METAL_EP_GROUP_NAME,
    METAL_EP_OP_KIND,
    METAL_EP_TRANSPORT,
    METAL_RDMA_PAGE_BYTES,
    MG_OP_HIER_SOFTMAX_REDUCE,
    MG_WIRE_NVFP4_PK,
    MetalEpRdmaError,
    MetalEpRdmaPlanError,
    MetalRdmaEpSimulator,
    build_metal_ep_rdma_compiled_plan,
    build_metal_ep_rdma_descriptor,
    build_metal_hier_softmax_compiled_plan,
    compute_bundle_digest,
    compute_snr_db,
    decode_wire_packet,
    emit_metal_ep_rdma_ops,
    emit_metal_hier_softmax_descriptor,
    encode_wire_packet,
    fwht64,
    get_metal_wire_codec_spec,
    load_metal_graph_lib,
    verify_metal_bundle_attestation,
)
from mesh_compiler.numerics_ir import (
    MG_BUF_STATE,
    MG_DTYPE_BF16,
    MG_OP_LINEAR,
    MG_WIRE_GATHER,
    MG_WIRE_HAD8_GATHER,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from mesh_compiler.sm120_ep_ipc import build_ep_ipc_compiled_plan
from mesh_compiler.topology import TopologyGraph


def _make_signed_metal_bundle(
    *,
    world_size: int = 4,
    ep_size: int = 4,
    ep_backend: str = METAL_EP_BACKEND,
    wire_codec: str = "had_int6_pk",
    quality_passes: bool = True,
) -> dict:
    bundle = {
        "bundle_version": "mesh_cluster_plan_bundle_v1",
        "plan_digest": "0123456789abcdef",
        "model_id": "Gemma-4-26B-A4B-NVFP4",
        "label": f"TP1_Dense_EP{ep_size}|w={wire_codec}|ep={ep_backend}",
        "mesh": {
            "world_size": world_size,
            "axes": [
                {
                    "name": "studio",
                    "size": world_size,
                    "domain": "tb5_mesh0_rdma",
                    "bw_gBps": 29.5,
                    "latency_us": 1.5,
                }
            ],
            "vram_bytes_per_rank": 512 * (1024**3),
        },
        "parallelism": {
            "tp_dense": 1,
            "ep_size": ep_size,
            "ep_backend": ep_backend,
            "cp_size": 1,
            "dp_size": world_size,
            "enable_expert_parallel": ep_size > 1,
            "tp_axes": [],
            "ep_axes": ["studio"] if ep_size > 1 else [],
            "cp_axes": [],
            "dp_axes": ["studio"],
        },
        "codecs": {
            "sliding_kv_codec": "sw_had6_v1",
            "global_kv_codec": "keqv_had6_v1",
            "lm_head_codec": "lm_head_bs_lt8_v1",
            "lm_head_target_bpe": 5.89,
            "wire_codec": wire_codec,
            "vllm_kv_cache_dtype": "keqv_had6",
            "vllm_lm_head_block_split_mode": "block_split_lt8",
        },
        "quality": {
            "total_weighted_kl": 0.0035,
            "max_total_kl": 0.012,
            "min_snr_margin_db": 4.5,
            "passes": quality_passes,
        },
        "strata": [
            {
                "name": "sliding_layers",
                "layer_count": 25,
                "applied_bisim_rules": ["cancel_orthogonal_kv"],
                "workspace_bytes": 32 * 1024 * 1024,
                "entry_refs": [
                    {
                        "node": "moe_experts",
                        "entrypoint": "compiled_op_plan",
                        "op_kind": METAL_EP_OP_KIND,
                        "plan_digest": "fedcba9876543210",
                        "workspace_bytes": 32 * 1024 * 1024,
                    }
                ],
                "collectives": [],
            }
        ],
        "regimes": [
            {
                "name": "decode_m5ultra",
                "step_ms": 8.4,
                "tok_s_stream": 119.0,
                "tok_s_gpu": 29.8,
                "collectives_per_step": 60,
                "max_kv_tokens_per_replica": 1_000_000,
                "fits": True,
            }
        ],
        "total_workspace_bytes": 32 * 1024 * 1024,
    }
    bundle["bundle_digest"] = compute_bundle_digest(bundle)
    return bundle


@pytest.mark.parametrize("ep_size", (2, 4))
@pytest.mark.parametrize(
    ("wire_codec", "expected_ratio"),
    (
        ("bf16", 1.0),
        ("had_int8", 16.0 / 8.5),
        ("had_int6_pk", 16.0 / 6.5),
    ),
)
def test_build_metal_ep_rdma_compiled_plan_verifies_and_disjoint(
    ep_size: int,
    wire_codec: str,
    expected_ratio: float,
) -> None:
    plan = build_metal_ep_rdma_compiled_plan(
        max_tokens=256,
        hidden_dim=2816,
        topk=8,
        ep_size=ep_size,
        wire_codec=wire_codec,
    )
    plan.verify()

    assert plan.entrypoint is EntrypointKind.COMPILED_OP_PLAN
    assert plan.op_kind == METAL_EP_OP_KIND
    assert plan.target == "m5_ultra"
    expected_num = (
        NumericsContract.BIT_EXACT
        if wire_codec == "bf16"
        else NumericsContract.APPROX_VARIANT
    )
    assert plan.contract.numerics is expected_num

    ws = plan.workspace_plan
    assert ws.total_bytes % METAL_RDMA_PAGE_BYTES == 0
    assert [s.value_names[0] for s in ws.slots] == [
        "dispatch_buf",
        "combine_buf",
        "doorbell_buf",
    ]
    for slot in ws.slots:
        assert slot.align == METAL_RDMA_PAGE_BYTES
        assert slot.byte_offset % METAL_RDMA_PAGE_BYTES == 0
        assert slot.nbytes % METAL_RDMA_PAGE_BYTES == 0
        assert slot.mem_scope is MemScope.P2P_VISIBLE

    dispatch_node, combine_node = plan.ir_graph.nodes
    assert dispatch_node.effects.collective is not None
    assert combine_node.effects.collective is not None
    assert dispatch_node.effects.collective.group_name == METAL_EP_GROUP_NAME
    assert combine_node.effects.collective.group_name == METAL_EP_GROUP_NAME
    assert dispatch_node.effects.collective.group_ranks == tuple(range(ep_size))
    assert combine_node.effects.collective.group_ranks == tuple(range(ep_size))
    assert dispatch_node.attrs["wire_compression_ratio"] == pytest.approx(
        expected_ratio
    )
    assert combine_node.attrs["wire_compression_ratio"] == pytest.approx(
        expected_ratio
    )

    for cert in plan.certificates:
        assert cert.alignment_ok is True
        assert cert.uniform_barrier_ok is True
        assert cert.p2p_sync_cert is not None
        assert cert.p2p_sync_cert["sync_mode"] == "mtl_shared_event_mesh0_doorbell"
        assert cert.p2p_sync_cert["transport"] == METAL_EP_TRANSPORT
        assert cert.p2p_sync_cert["ping_pong_slots"] == 2
        assert cert.p2p_sync_cert["retire_verified"] is True
        assert "st.release.sys" not in cert.p2p_sync_cert["scope"]

    # Disjointness from local dense_mlp node
    vals = dict(plan.ir_graph.values)
    vals["dense_in"] = IRValue(
        "dense_in", (8, 2816), MG_DTYPE_BF16, 8 * 2816 * 2, is_persistent=True
    )
    vals["dense_out"] = IRValue(
        "dense_out", (8, 2816), MG_DTYPE_BF16, 8 * 2816 * 2, is_persistent=True
    )
    dense_node = IRNode(
        kind=MG_OP_LINEAR,
        mg_dtype=MG_DTYPE_BF16,
        inputs=["dense_in"],
        outputs=["dense_out"],
        effects=EffectSpec(reads=("dense_in",), writes=("dense_out",)),
    )
    combined_g = MeshIRGraph(
        nodes=[dispatch_node, dense_node, combine_node],
        values=vals,
    )
    combined_g.build_partial_order()
    assert combined_g.are_independent(1, 0) is True
    assert combined_g.are_independent(1, 2) is True
    assert combined_g.are_independent(0, 2) is False

    # Verify gpu_nax vs tb5_rdma EffectSpec engine disjointness too
    from mesh_compiler.codec_registry import effects_conflict

    dense_nax_eff = EffectSpec(
        reads=("dense_in",), writes=("dense_out",), engine="gpu_nax"
    )
    assert effects_conflict(dispatch_node.effects, dense_nax_eff) is False
    assert effects_conflict(combine_node.effects, dense_nax_eff) is False

    owner = ScopedWorkspaceOwner()
    b0 = owner.acquire_buffer(ws, stream_key="moe_0")
    b1 = owner.acquire_buffer(ws, stream_key="moe_1")
    assert b0.data_ptr() != b1.data_ptr()
    assert plan.plan_digest() == build_metal_ep_rdma_compiled_plan(
        max_tokens=256,
        hidden_dim=2816,
        topk=8,
        ep_size=ep_size,
        wire_codec=wire_codec,
    ).plan_digest()


def test_fail_closed_builder_and_simulator_validation() -> None:
    for bad_ep in (0, 1, 3, 5, 8, True):
        with pytest.raises(MetalEpRdmaError):
            build_metal_ep_rdma_compiled_plan(ep_size=bad_ep)
        with pytest.raises(NoFeasiblePlanError):
            build_metal_ep_rdma_compiled_plan(ep_size=bad_ep)
        with pytest.raises(ValueError):
            MetalRdmaEpSimulator(ep_size=bad_ep)

    for bad_codec in ("had_int4", "fp8", "bogus", ""):
        with pytest.raises(MetalEpRdmaError):
            build_metal_ep_rdma_compiled_plan(wire_codec=bad_codec)
        with pytest.raises(MetalEpRdmaError):
            MetalRdmaEpSimulator(ep_size=2, wire_codec=bad_codec)

    for bad_kwargs in (
        {"max_tokens": 0},
        {"max_tokens": -4},
        {"hidden_dim": 0},
        {"hidden_dim": -128},
        {"topk": 0},
        {"topk": True},
    ):
        with pytest.raises(MetalEpRdmaError):
            build_metal_ep_rdma_compiled_plan(**bad_kwargs)

    # M_total > max_tokens fails closed
    sim = MetalRdmaEpSimulator(
        ep_size=2, wire_codec="bf16", max_tokens=6, hidden_dim=128, topk=2
    )
    with pytest.raises(MetalEpRdmaError, match="max_tokens"):
        sim.run_layers(
            [
                torch.randn(3, 128, dtype=torch.bfloat16),
                torch.randn(4, 128, dtype=torch.bfloat16),
            ],
            [torch.ones(3, 2), torch.ones(4, 2)],
            [
                torch.zeros(3, 2, dtype=torch.int64),
                torch.zeros(4, 2, dtype=torch.int64),
            ],
        )

    # Unowned expert in expert_maps fails closed
    with pytest.raises(MetalEpRdmaError, match="no owner"):
        MetalRdmaEpSimulator(
            ep_size=2,
            expert_maps=[
                torch.tensor([0, -1, -1, -1], dtype=torch.int32),
                torch.tensor([-1, -1, 0, 1], dtype=torch.int32),
            ],
        )

    # Overlapping expert ownership in expert_maps fails closed
    with pytest.raises(MetalEpRdmaError, match="multiple ranks"):
        MetalRdmaEpSimulator(
            ep_size=2,
            expert_maps=[
                torch.tensor([0, 1, -1, -1], dtype=torch.int32),
                torch.tensor([-1, 0, 1, 2], dtype=torch.int32),
            ],
        )


def test_fwht64_involution_and_wire_codecs_roundtrip() -> None:
    gen = torch.Generator().manual_seed(77)
    x = torch.randn((7, 256), dtype=torch.bfloat16, generator=gen)
    inv = fwht64(fwht64(x))
    assert torch.allclose(inv, x.float(), atol=1e-5, rtol=1e-5)

    pkt_bf16 = encode_wire_packet(x, "bf16")
    dec_bf16 = decode_wire_packet(pkt_bf16, "bf16", 7, 256)
    assert torch.equal(dec_bf16, x)
    assert int(pkt_bf16.numel()) == 7 * 256 * 2

    pkt_8 = encode_wire_packet(x, "had_int8")
    dec_8 = decode_wire_packet(pkt_8, "had_int8", 7, 256)
    assert compute_snr_db(x, dec_8) > 38.0
    assert (7 * 256 * 2) / int(pkt_8.numel()) >= 1.85

    pkt_6 = encode_wire_packet(x, "had_int6_pk")
    dec_6 = decode_wire_packet(pkt_6, "had_int6_pk", 7, 256)
    assert compute_snr_db(x, dec_6) > 28.0
    assert (7 * 256 * 2) / int(pkt_6.numel()) >= 2.4

    empty = torch.empty((0, 256), dtype=torch.bfloat16)
    assert int(encode_wire_packet(empty, "had_int6_pk").numel()) == 0
    assert decode_wire_packet(
        torch.empty((0,), dtype=torch.uint8), "had_int6_pk", 0, 256
    ).shape == (0, 256)


@pytest.mark.parametrize(
    ("ep_size", "sizes"),
    (
        (2, [3, 5]),
        (4, [2, 4, 1, 3]),
        (2, [0, 6]),
    ),
)
def test_simulator_bf16_bit_exact_multilayer_ping_pong(
    ep_size: int, sizes: list[int]
) -> None:
    hidden = 256
    topk = 2
    num_experts = 8
    gen = torch.Generator().manual_seed(101 + ep_size + sum(sizes))

    # Cyclic expert_map to exercise non-contiguous local expert masking
    cyclic_maps = []
    for r in range(ep_size):
        m = torch.full((num_experts,), -1, dtype=torch.int32)
        local_idx = 0
        for eid in range(num_experts):
            if eid % ep_size == r:
                m[eid] = local_idx
                local_idx += 1
        cyclic_maps.append(m)

    sim = MetalRdmaEpSimulator(
        ep_size=ep_size,
        wire_codec="bf16",
        max_tokens=32,
        hidden_dim=hidden,
        topk=topk,
        num_experts=num_experts,
        expert_maps=cyclic_maps,
        seed=17,
    )

    xs = [torch.randn((s, hidden), dtype=torch.bfloat16, generator=gen) for s in sizes]
    ws = [torch.softmax(torch.rand((s, topk), generator=gen), dim=-1) for s in sizes]
    ids = [
        torch.randint(0, num_experts, (s, topk), dtype=torch.int64, generator=gen)
        for s in sizes
    ]
    # Deliberately skew rank timing to stress-test 2-slot ping-pong safety.
    delays = [0.002 if (r % 2 == 1) else 0.0 for r in range(ep_size)]

    results = sim.run_layers(
        xs,
        ws,
        ids,
        num_layers=4,
        residual=True,
        per_rank_delay_s=delays,
    )
    assert len(results) == 4
    expected_all_x = torch.cat(xs, dim=0)
    for l_idx, res in enumerate(results):
        assert res.layer_idx == l_idx
        assert res.slot == (l_idx & 1)
        assert res.accounting.compression_ratio == pytest.approx(1.0)
        if l_idx == 0:
            for disp in res.dispatched_per_rank:
                assert torch.equal(disp, expected_all_x)
        for got_r, ref_r in zip(res.outputs_per_rank, res.reference_per_rank):
            assert torch.equal(got_r, ref_r)

    # Verify ping-pong slot alternation and invariant ordering per rank.
    for r in range(ep_size):
        rank_ev = [
            (layer_i, s, ev)
            for layer_i, s, rk, ev in sim.ping_pong_trace
            if rk == r
        ]
        assert rank_ev == [
            item
            for layer_i in range(4)
            for item in (
                (layer_i, layer_i & 1, "dispatch_push"),
                (layer_i, layer_i & 1, "dispatch_wait"),
                (layer_i, layer_i & 1, "moe"),
                (layer_i, layer_i & 1, "combine_wait"),
            )
        ]

    # Second multi-layer call continues monotonic ping-pong epochs cleanly.
    res_next = sim.run_layers(xs, ws, ids, num_layers=3, residual=True)
    assert len(res_next) == 3
    for res in res_next:
        for got_r, ref_r in zip(res.outputs_per_rank, res.reference_per_rank):
            assert torch.equal(got_r, ref_r)


@pytest.mark.parametrize(
    ("ep_size", "sizes"),
    (
        (2, [3, 5]),
        (4, [2, 4, 1, 3]),
    ),
)
@pytest.mark.parametrize(
    ("wire_codec", "min_snr_db", "min_comp"),
    (
        ("had_int8", 38.0, 1.85),
        ("had_int6_pk", 28.0, 2.40),
    ),
)
def test_simulator_hadamard_wire_codecs_snr_and_compression(
    ep_size: int,
    sizes: list[int],
    wire_codec: str,
    min_snr_db: float,
    min_comp: float,
) -> None:
    hidden = 256
    topk = 2
    num_experts = 8
    gen = torch.Generator().manual_seed(2026 + ep_size + len(wire_codec))

    sim = MetalRdmaEpSimulator(
        ep_size=ep_size,
        wire_codec=wire_codec,
        max_tokens=32,
        hidden_dim=hidden,
        topk=topk,
        num_experts=num_experts,
        seed=55,
    )

    xs = [torch.randn((s, hidden), dtype=torch.bfloat16, generator=gen) for s in sizes]
    ws = [torch.softmax(torch.rand((s, topk), generator=gen), dim=-1) for s in sizes]
    ids = [
        torch.randint(0, num_experts, (s, topk), dtype=torch.int64, generator=gen)
        for s in sizes
    ]

    results = sim.run_layers(xs, ws, ids, num_layers=4, residual=True)
    assert len(results) == 4
    for res in results:
        assert res.snr_db > min_snr_db
        assert res.accounting.compression_ratio >= min_comp
        assert res.accounting.wire_bytes_sent < res.accounting.bf16_baseline_bytes


def test_emit_metal_ep_rdma_ops_descriptors_topology_and_events() -> None:
    topo = TopologyGraph.cluster_5node()
    plan = build_metal_ep_rdma_compiled_plan(
        max_tokens=128,
        hidden_dim=2816,
        topk=8,
        ep_size=4,
        wire_codec="had_int8",
    )
    lowering = emit_metal_ep_rdma_ops(
        plan,
        concurrent_groups=(("mlp_down", "moe"),),
        topology=topo,
    )

    assert lowering.ep_size == 4
    assert lowering.wire_codec == "had_int8"
    assert lowering.wire_compression_ratio == pytest.approx(16.0 / 8.5)
    assert lowering.transport == METAL_EP_TRANSPORT
    assert lowering.page_align_bytes == METAL_RDMA_PAGE_BYTES
    assert lowering.ping_pong_slots == 2
    assert lowering.plan_digest == plan.plan_digest()

    assert [b.name for b in lowering.buffers] == [
        "dispatch_buf",
        "combine_buf",
        "doorbell_buf",
    ]
    for buf in lowering.buffers:
        assert buf.align == METAL_RDMA_PAGE_BYTES
        assert buf.nbytes % METAL_RDMA_PAGE_BYTES == 0
        assert buf.byte_offset % METAL_RDMA_PAGE_BYTES == 0
        assert buf.storage_mode == "shared_rdma_pinned"
        assert buf.buf_kind == MG_BUF_STATE
        assert buf.as_mesh_graph_add_buffer_args()[0] == buf.nbytes

    assert lowering.dispatch_crossing.crossing_tuple == (
        128 * 2816,
        2,
        MG_WIRE_HAD8_GATHER,
        0,
    )
    assert lowering.combine_crossing.crossing_tuple == (
        128 * 2816,
        2,
        MG_WIRE_HAD8_GATHER,
        0,
    )
    assert lowering.dispatch_crossing.wire_codec_id == 1

    # Verify had_int6_pk and bf16 crossing descriptors too
    plan6 = build_metal_ep_rdma_compiled_plan(
        max_tokens=64, hidden_dim=256, topk=4, ep_size=2, wire_codec="had_int6_pk"
    )
    low6 = emit_metal_ep_rdma_ops(plan6, topology=topo)
    assert low6.dispatch_crossing.crossing_tuple == (
        64 * 4 * 52,
        1,
        MG_WIRE_GATHER,
        0,
    )
    assert low6.dispatch_crossing.wire_codec_id == 2
    assert low6.ring_schedule.order == ("A", "B")
    assert low6.ring_schedule.bottleneck_rate_gbs == pytest.approx(
        topo.bottleneck_rate_gbs(("A", "B"))
    )

    # 4-node Studio cluster ring schedule uses direct 1-hop ring A->B->D->C->A
    assert set(lowering.ring_schedule.order) == {"A", "B", "C", "D"}
    assert lowering.ring_schedule.direct_ring is True
    assert lowering.ring_schedule.total_hops == 4
    assert lowering.ring_schedule.bottleneck_rate_gbs == pytest.approx(
        topo.bottleneck_rate_gbs(lowering.ring_schedule.order)
    )

    # MTLSharedEvent edges include rdma_ready + concurrent fork/join
    by_name = {ev.name: ev for ev in lowering.shared_events}
    assert "dispatch_ready_event" in by_name
    assert "combine_ready_event" in by_name
    fork_evs = [ev for ev in lowering.shared_events if ev.kind == "concurrent_fork"]
    join_evs = [ev for ev in lowering.shared_events if ev.kind == "concurrent_join"]
    assert len(fork_evs) == 1 and len(join_evs) == 1
    assert fork_evs[0].mtl_event_type == "MTLSharedEvent"
    assert fork_evs[0].branches == ("mlp_down", "moe")
    assert fork_evs[0].consumer_engine == "gpu_nax || tb5_rdma"
    assert join_evs[0].producer_engine == "gpu_nax || tb5_rdma"

    # Non-Metal CompiledOpPlan must fail closed
    cuda_plan = build_ep_ipc_compiled_plan(max_tokens=64, hidden_dim=256, topk=4)
    with pytest.raises(MetalEpRdmaError):
        emit_metal_ep_rdma_ops(cuda_plan)


def test_verify_metal_bundle_attestation_passes_and_fails_closed(
    tmp_path: Path,
) -> None:
    bundle = _make_signed_metal_bundle(
        world_size=4, ep_size=4, wire_codec="had_int6_pk"
    )
    res = verify_metal_bundle_attestation(
        bundle,
        transport=METAL_EP_TRANSPORT,
        world_size=4,
        wire_mode="had_int6_pk",
    )
    assert res["quality_passes"] is True
    assert res["normalized_wire_codec"] == "had_int6_pk"
    assert res["transport"] == "/mesh0"

    # File-backed bundle + expected_file_sha256 (both 16-hex and 64-hex)
    bundle_path = tmp_path / "metal_bundle.json"
    raw_text = json.dumps(bundle, indent=2, sort_keys=True)
    bundle_path.write_text(raw_text)
    full_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    assert verify_metal_bundle_attestation(
        bundle_path,
        expected_file_sha256=full_sha[:16],
        transport="/mesh0",
        world_size=4,
        wire_mode="had_int6_wire_v1",
    )["bundle_digest"] == bundle["bundle_digest"]
    assert verify_metal_bundle_attestation(
        bundle_path,
        expected_file_sha256=full_sha,
        transport="/mesh0",
        world_size=4,
    )["ep_size"] == 4

    # 1. Tampered file SHA-256 -> fail closed
    with pytest.raises(MetalEpRdmaError, match="SHA-256"):
        verify_metal_bundle_attestation(
            bundle_path, expected_file_sha256="0" * 16, transport="/mesh0"
        )

    # 2. Tampered field without updating bundle_digest -> fail closed
    tampered = copy.deepcopy(bundle)
    tampered["mesh"]["world_size"] = 2
    with pytest.raises(MetalEpRdmaError, match="bundle_digest"):
        verify_metal_bundle_attestation(tampered, transport="/mesh0")

    # 3. TCP/Socket fallback MUST fail closed (never silently fall back!)
    for bad_transport in ("tcp", "socket", "gloo", "nccl", ""):
        with pytest.raises(MetalEpRdmaError, match="/mesh0"):
            verify_metal_bundle_attestation(bundle, transport=bad_transport)

    # 4. Failed quality.passes (even if bundle_digest is re-signed) -> fail closed
    bad_quality = _make_signed_metal_bundle(quality_passes=False)
    with pytest.raises(MetalEpRdmaError, match="quality"):
        verify_metal_bundle_attestation(bad_quality, transport="/mesh0")

    # 5. Unadmitted wire_codec -> fail closed
    bad_codec = _make_signed_metal_bundle(wire_codec="had_int4_wire_v1")
    with pytest.raises(MetalEpRdmaError, match="wire_codec"):
        verify_metal_bundle_attestation(bad_codec, transport="/mesh0")

    # 6. Runtime wire_mode mismatch -> fail closed
    with pytest.raises(MetalEpRdmaError, match="wire_mode"):
        verify_metal_bundle_attestation(
            bundle, transport="/mesh0", wire_mode=MG_WIRE_HAD8_GATHER
        )
    with pytest.raises(MetalEpRdmaError, match="wire_mode"):
        verify_metal_bundle_attestation(
            bundle, transport="/mesh0", wire_mode=MG_WIRE_GATHER
        )

    # 7. Runtime world_size mismatch -> fail closed
    with pytest.raises(MetalEpRdmaError, match="world_size"):
        verify_metal_bundle_attestation(bundle, transport="/mesh0", world_size=2)

    # 8. Non-metal ep_backend when metal_rdma_ep required -> fail closed
    wrong_backend = _make_signed_metal_bundle(
        ep_backend="ag_rs_bf16", wire_codec="bf16"
    )
    with pytest.raises(MetalEpRdmaError, match="ep_backend"):
        verify_metal_bundle_attestation(wrong_backend, transport="/mesh0")


def test_graph_solver_concurrent_metal_rdma_ep_lowering() -> None:
    from mesh_compiler.cluster_solver import (
        QualityBudgetContract,
        RuntimeCapabilityMatrix,
    )
    from mesh_compiler.graph_solver import solve_ir_graph
    from mesh_compiler.placement_ir import (
        DeviceMesh,
        PlacementSpec,
        TensorType,
        TypedIRNode,
        TypedLayerGraph,
    )
    from mesh_compiler.placement_ir import OpAlgebraicKind as Op
    from mesh_compiler.vram_capacity import WorkloadRegime

    topo = TopologyGraph.cluster_5node()
    mesh = DeviceMesh.m5_ultra_cluster(4)
    h_type = TensorType(("B", 2048), PlacementSpec.shard(0, "node"))
    graph = TypedLayerGraph(
        "m5_parallel_moe",
        {"x": h_type},
        (
            TypedIRNode(
                "mlp_down",
                Op.CONTRACTION,
                ("x",),
                "mlp_down",
                (h_type,),
                h_type,
                attrs={"weight_bytes": 64 << 20, "flops_per_token": 160e6},
            ),
            TypedIRNode(
                "moe",
                Op.MOE_BLOCK,
                ("x",),
                "moe",
                (h_type,),
                h_type,
                attrs={
                    "num_experts": 128,
                    "top_k": 2,
                    "weight_bytes": 1 << 30,
                    "flops_per_token": 160e6,
                },
            ),
            TypedIRNode(
                "sum",
                Op.RESIDUAL_ADD,
                ("mlp_down", "moe"),
                "sum",
                (h_type, h_type),
                h_type,
            ),
        ),
        ("sum",),
    )
    solved = solve_ir_graph(
        graph,
        mesh,
        WorkloadRegime("decode", 128, 32),
        RuntimeCapabilityMatrix(allow_metal_rdma_ep=True),
        QualityBudgetContract(),
        500 << 20,
    )
    moe_node = next(n for n in solved.lowered_graph.nodes if n.name == "moe")
    assert moe_node.attrs["ep_backend"] == METAL_EP_BACKEND
    assert ("mlp_down", "moe") in solved.concurrent_groups

    plan = build_metal_ep_rdma_compiled_plan(
        max_tokens=128,
        hidden_dim=2048,
        topk=2,
        ep_size=4,
        wire_codec=moe_node.wire_codec,
    )
    spec = emit_metal_ep_rdma_ops(
        plan,
        concurrent_groups=solved.concurrent_groups,
        topology=topo,
    )
    fork_evs = [ev for ev in spec.shared_events if ev.kind == "concurrent_fork"]
    join_evs = [ev for ev in spec.shared_events if ev.kind == "concurrent_join"]
    assert len(fork_evs) == 1 and len(join_evs) == 1
    assert fork_evs[0].branches == ("mlp_down", "moe")
    assert spec.ring_schedule.direct_ring is True
    assert spec.ring_schedule.total_hops == 4


def test_load_metal_graph_lib_and_fail_closed(tmp_path: Path) -> None:
    lib = load_metal_graph_lib()
    assert lib.mesh_graph_is_supported_op(MG_OP_HIER_SOFTMAX_REDUCE) == 1
    assert hasattr(lib, "mg_graph_add_hier_softmax_reduce")
    assert hasattr(lib, "mg_cp_softmax_merge_local")
    assert hasattr(lib, "mg_wire_codec_roundtrip_local")

    missing = tmp_path / "does_not_exist.dylib"
    with pytest.raises(MetalEpRdmaPlanError, match="Missing compiled Metal 4"):
        load_metal_graph_lib(missing)


def test_nvfp4_wire_v1_byte_budget_descriptor_and_attestation() -> None:
    spec = get_metal_wire_codec_spec("nvfp4_wire_v1")
    assert spec.wire_mode == MG_WIRE_NVFP4_PK
    assert spec.block_elems == 16
    assert spec.block_bytes == 9
    assert spec.bpe == pytest.approx(4.5)
    assert spec.bytes_per_elem == pytest.approx(0.5625)
    assert spec.compression_ratio == pytest.approx(16.0 / 4.5)

    gen = torch.Generator().manual_seed(99)
    rows, hidden = 16, 256
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=gen)
    pkt = encode_wire_packet(x, "nvfp4_wire_v1")
    expected_bytes = rows * hidden * 9 // 16
    assert int(pkt.numel()) == expected_bytes
    assert int(pkt.numel()) / (rows * hidden) == pytest.approx(0.5625)
    assert (rows * hidden * 2) / int(pkt.numel()) == pytest.approx(16.0 / 4.5)

    dec = decode_wire_packet(pkt, "nvfp4_wire_v1", rows, hidden)
    assert dec.shape == (rows, hidden)
    assert compute_snr_db(x, dec) > 16.0

    # CompiledOpPlan + unified MetalEpRdmaDescriptor + bundle attestation
    plan = build_metal_ep_rdma_compiled_plan(
        max_tokens=128,
        hidden_dim=2816,
        topk=8,
        ep_size=2,
        wire_codec="nvfp4_wire_v1",
    )
    plan.verify()
    desc = build_metal_ep_rdma_descriptor(
        plan, concurrent_groups=(("mlp_down", "moe"),)
    )
    assert desc.wire_codec == "nvfp4_wire_v1"
    assert desc.wire_mode == MG_WIRE_NVFP4_PK
    assert desc.bytes_per_elem == pytest.approx(0.5625)
    assert desc.wire_compression_ratio == pytest.approx(16.0 / 4.5)
    assert desc.ep_lowering is not None
    assert desc.ep_lowering.dispatch_crossing.n_elems == 128 * (2816 // 16) * 9

    bundle = _make_signed_metal_bundle(
        world_size=2, ep_size=2, wire_codec="nvfp4_wire_v1"
    )
    att = verify_metal_bundle_attestation(
        bundle,
        transport=METAL_EP_TRANSPORT,
        world_size=2,
        wire_mode=MG_WIRE_NVFP4_PK,
    )
    assert att["normalized_wire_codec"] == "nvfp4_wire_v1"

    # Simulator end-to-end wire ratio parity for NVFP4
    sim = MetalRdmaEpSimulator(
        ep_size=2,
        wire_codec="nvfp4_wire_v1",
        max_tokens=32,
        hidden_dim=256,
        topk=2,
        num_experts=8,
        seed=13,
    )
    xs = [
        torch.randn((4, 256), dtype=torch.bfloat16, generator=gen),
        torch.randn((4, 256), dtype=torch.bfloat16, generator=gen),
    ]
    ws = [torch.softmax(torch.rand((4, 2), generator=gen), dim=-1) for _ in range(2)]
    ids = [
        torch.randint(0, 8, (4, 2), dtype=torch.int64, generator=gen) for _ in range(2)
    ]
    sim_res = sim.run_layers(xs, ws, ids, num_layers=2, residual=True)
    for res in sim_res:
        assert res.accounting.compression_ratio == pytest.approx(16.0 / 4.5)


@pytest.mark.parametrize(
    ("wire_codec", "is_lse_base_on_e"),
    (
        ("bf16", True),
        ("had_int6_pk", False),
        ("nvfp4_wire_v1", True),
    ),
)
def test_metal_hier_softmax_compiled_plan_and_descriptor(
    wire_codec: str, is_lse_base_on_e: bool
) -> None:
    topo = TopologyGraph.cluster_5node()
    plan = build_metal_hier_softmax_compiled_plan(
        rows=128,
        head_dim=256,
        cp_size=2,
        wire_codec=wire_codec,
        is_lse_base_on_e=is_lse_base_on_e,
        concurrent=True,
    )
    plan.verify()
    assert plan.op_kind == METAL_CP_OP_KIND

    hs_desc = emit_metal_hier_softmax_descriptor(
        plan,
        concurrent_groups=(("attn_local", "hier_softmax_reduce"),),
        topology=topo,
    )
    assert hs_desc.opcode == MG_OP_HIER_SOFTMAX_REDUCE
    assert hs_desc.rows == 128
    assert hs_desc.head_dim == 256
    assert hs_desc.is_lse_base_on_e is is_lse_base_on_e
    assert hs_desc.concurrent is True
    assert hs_desc.ring_schedule.direct_ring is True
    assert any(ev.kind == "concurrent_fork" for ev in hs_desc.shared_events)

    unified = build_metal_ep_rdma_descriptor(plan, topology=topo)
    assert unified.op_kind == METAL_CP_OP_KIND
    assert unified.opcode == MG_OP_HIER_SOFTMAX_REDUCE
    assert unified.hier_softmax is not None
    assert unified.ep_lowering is None
