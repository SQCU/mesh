# SPDX-License-Identifier: Apache-2.0
"""Differential unit & live-Metal tests for SolvedTileGraph, CodedIR, ShapeFamily, and ArtifactCache."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

from mesh_compiler.artifact_cache import ArtifactCache, ArtifactKey
from mesh_compiler.basis_gauge_types import (
    SyncDomainKind,
    SyncEdge,
    SyncTypestateError,
    verify_solved_sync_edges,
)
from mesh_compiler.codec_optimizer import solve_representations
from mesh_compiler.codec_registry import DataDomain
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.graph_lowering_dp import (
    STD_BF16_STATE,
    compile_coded_ir_to_solved_tile_graph,
    compile_to_solved_tile_graph,
)
from mesh_compiler.hardware_model import M5_MAX_NODE, RTX_5090_NODE
from mesh_compiler.magnitude_ir import (
    AlgContractNode,
    AlgIR,
    Unencoded,
    lift_host_tensor,
)
from mesh_compiler.numerics_ir import (
    IRNode,
    IRValue,
    MG_BUF_ARENA,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_OP_ALLREDUCE,
    MG_OP_LINEAR,
    MeshIRGraph,
)
from mesh_compiler.shape_family import (
    ShapeBucketSpec,
    compile_shape_family_to_solved_tile_graphs,
)


def _rel_rmse(actual: torch.Tensor, expected: torch.Tensor) -> float:
    with allow_compiler_frontend("test_oracle"):
        a = actual.detach().to(torch.float32)
        b = expected.detach().to(torch.float32)
        num = torch.linalg.vector_norm(a - b).item()
        den = max(torch.linalg.vector_norm(b).item(), 1e-8)
        return float(num / den)


def _build_linear_allreduce_linear_graph(
    *,
    m: int = 32,
    k: int = 64,
    h: int = 64,
    n: int = 64,
) -> MeshIRGraph:
    values = {
        "x": IRValue(name="x", shape=(m, k), mg_dtype=MG_DTYPE_BF16, nbytes=m * k * 2, buf_kind=MG_BUF_ARENA),
        "w0": IRValue(name="w0", shape=(h, k), mg_dtype=MG_DTYPE_BF16, nbytes=h * k * 2, buf_kind=MG_BUF_WEIGHT),
        "h0": IRValue(name="h0", shape=(m, h), mg_dtype=MG_DTYPE_BF16, nbytes=m * h * 2, buf_kind=MG_BUF_ARENA),
        "h_ar": IRValue(name="h_ar", shape=(m, h), mg_dtype=MG_DTYPE_BF16, nbytes=m * h * 2, buf_kind=MG_BUF_ARENA),
        "w1": IRValue(name="w1", shape=(n, h), mg_dtype=MG_DTYPE_BF16, nbytes=n * h * 2, buf_kind=MG_BUF_WEIGHT),
        "y": IRValue(name="y", shape=(m, n), mg_dtype=MG_DTYPE_BF16, nbytes=m * n * 2, buf_kind=MG_BUF_ARENA),
    }
    nodes = [
        IRNode(
            kind=MG_OP_LINEAR,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["x", "w0"],
            outputs=["h0"],
            u=[m, h, k, 0, 0, 0, 0, 0],
            attrs={"node_id": "lin0"},
        ),
        IRNode(
            kind=MG_OP_ALLREDUCE,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["h0"],
            outputs=["h_ar"],
            u=[m * h, 0, 0, 0, 0, 0, 0, 0],
            attrs={
                "node_id": "ar0",
                "collective_kind": "allreduce",
                "monoid_kind": "sum",
            },
        ),
        IRNode(
            kind=MG_OP_LINEAR,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["h_ar", "w1"],
            outputs=["y"],
            u=[m, n, h, 0, 0, 0, 0, 0],
            attrs={"node_id": "lin1"},
        ),
    ]
    return MeshIRGraph(nodes=nodes, values=values)


def test_solved_tile_graph_sync_edges_and_typestate() -> None:
    """Linear -> AllReduce -> Linear emits valid SyncEdges and rejects cycles/duplicates."""
    ir = _build_linear_allreduce_linear_graph(m=32, k=64, h=64, n=64)

    for arch in (M5_MAX_NODE, RTX_5090_NODE):
        solved = compile_to_solved_tile_graph(
            ir,
            arch,
            input_names=["x"],
            output_names=["y"],
            run_egraph=False,
        )
        assert len(solved.sync_edges) >= 2
        op_ids = [op.op_id for op in solved.ops]
        verify_solved_sync_edges(solved.sync_edges, op_ids)
        assert any(edge.is_cross_rank for edge in solved.sync_edges)

        # Backward causal cycle must fail closed.
        first_edge = solved.sync_edges[0]
        backward_cycle = replace(
            first_edge,
            src_op_id=first_edge.dst_op_id,
            dst_op_id=first_edge.src_op_id,
        )
        with pytest.raises(SyncTypestateError, match="causal topological order"):
            verify_solved_sync_edges([backward_cycle], op_ids)

        # Duplicate SyncEdge double-consume hazard must fail closed.
        with pytest.raises(SyncTypestateError, match="Duplicate SyncEdge"):
            verify_solved_sync_edges([first_edge, first_edge], op_ids)

        # Unknown op_id must fail closed as well.
        bogus = SyncEdge(
            src_op_id="nonexistent_op",
            dst_op_id=op_ids[-1],
            sync_domain=SyncDomainKind.COMPUTE_BARRIER,
            edge_name="bad_edge",
        )
        with pytest.raises(SyncTypestateError, match="unknown src_op_id"):
            verify_solved_sync_edges([bogus], op_ids)


def test_solved_tile_graph_coded_ir_container_erasure() -> None:
    """Identical extensive magnitudes in fp16/bf16/fp32/fp64 produce identical digests."""
    m, k, n = 16, 64, 64
    with allow_compiler_frontend("test_oracle"):
        # Use exact dyadic fractions (multiples of 1/8) so every float container
        # encodes the exact same mathematical magnitudes without rounding drift.
        x_base = (torch.arange(m * k, dtype=torch.float64).reshape(m, k) % 9 - 4.0) * 0.125
        w_base = (torch.arange(n * k, dtype=torch.float64).reshape(n, k) % 7 - 3.0) * 0.125
        y_base = (x_base @ w_base.T)

        digests: dict[str, str] = {}
        for label, dt in (
            ("fp16", torch.float16),
            ("bf16", torch.bfloat16),
            ("fp32", torch.float32),
            ("fp64", torch.float64),
        ):
            v_x = lift_host_tensor("x", x_base.to(dt), domain=DataDomain.RESIDUAL_ACT)
            v_w = lift_host_tensor("w0", w_base.to(dt), domain=DataDomain.WEIGHT)
            v_y = lift_host_tensor("y", y_base.to(dt), domain=DataDomain.RESIDUAL_ACT)
            alg_ir: AlgIR[Unencoded] = AlgIR(
                name="container_erasure_linear",
                values={"x": v_x, "w0": v_w, "y": v_y},
                nodes=(
                    AlgContractNode(
                        node_id="mm0",
                        lhs="x",
                        rhs="w0",
                        out="y",
                        m=m,
                        n=n,
                        k=k,
                    ),
                ),
            )
            coded_ir = solve_representations(alg_ir, M5_MAX_NODE)
            solved = compile_coded_ir_to_solved_tile_graph(
                coded_ir,
                M5_MAX_NODE,
                input_names=["x"],
                output_names=["y"],
                run_egraph=False,
            )
            assert solved.extensive_digest is not None
            assert len(solved.extensive_digest) == 64
            digests[label] = solved.extensive_digest

    assert len(set(digests.values())) == 1, f"Container erasure violated: {digests}"


def test_shape_family_bucket_bundle_compiles_for_both_targets() -> None:
    """compile_shape_family_to_solved_tile_graphs specializes buckets on M5 Max & RTX 5090."""
    buckets = (
        ShapeBucketSpec(bucket_id="m1", max_m=1),
        ShapeBucketSpec(bucket_id="m16", max_m=16),
        ShapeBucketSpec(bucket_id="m64", max_m=64),
    )

    def _builder(spec: ShapeBucketSpec) -> MeshIRGraph:
        return _build_linear_allreduce_linear_graph(m=spec.max_m, k=64, h=64, n=64)

    for arch in (M5_MAX_NODE, RTX_5090_NODE):
        bundle = compile_shape_family_to_solved_tile_graphs(
            _builder,
            buckets,
            arch,
            input_names=["x"],
            output_names=["y"],
            run_egraph=False,
        )
        assert set(bundle.solved_graphs.keys()) == {"m1", "m16", "m64"}
        arena_sizes = [bundle.solved_graphs[b.bucket_id].total_arena_bytes for b in buckets]
        assert arena_sizes[0] < arena_sizes[-1]
        assert bundle.max_arena_bytes == max(arena_sizes)

        sel_spec, sel_graph = bundle.select_bucket(m=12)
        assert sel_spec.bucket_id == "m16"
        assert sel_graph is bundle.solved_graphs["m16"]

        with pytest.raises(ValueError, match="exceeds all compiled buckets"):
            bundle.select_bucket(m=128)


def test_artifact_cache_l1_l2_roundtrip_and_stats(tmp_path: Path) -> None:
    """ArtifactCache performs atomic L2 disk persistence, L1 promotion, and invalidation."""
    cache_dir = tmp_path / "artifact_l2"
    cache = ArtifactCache("unit_diff_suite", cache_dir=cache_dir, enable_disk=True)
    key = ArtifactKey(
        target_arch="apple_m5_max",
        ir_hash="abc123",
        toolchain_hash="air40",
        artifact_kind="metallib",
        ext=".metallib",
    )
    payload = b"METAL_ARTIFACT_PAYLOAD_V1" * 16

    assert cache.get(key) is None
    assert cache.stats().misses == 1

    written_path = cache.put(key, payload)
    assert written_path is not None
    assert written_path.is_file()
    assert written_path.read_bytes() == payload
    # Atomic sibling replacement must leave zero leftover .part staging files.
    assert list(cache_dir.glob("*.part")) == []
    assert cache.stats().writes == 1

    # L1 memory hit
    assert cache.get(key) == payload
    assert cache.stats().mem_hits == 1
    assert cache.stats().disk_hits == 0

    # Cold L1 instance hits L2 disk and promotes back to L1.
    cold = ArtifactCache("unit_diff_suite", cache_dir=cache_dir, enable_disk=True)
    assert cold.get(key) == payload
    assert cold.stats().disk_hits == 1
    assert cold.get(key) == payload
    assert cold.stats().mem_hits == 1

    # get_or_build executes builder only on cache miss.
    build_calls = 0

    def _builder() -> bytes:
        nonlocal build_calls
        build_calls += 1
        return b"BUILT_ONCE"

    key2 = ArtifactKey("sm120", "ir_hash_2", "nvrtc_12", "cubin", ".cubin")
    assert cache.get_or_build(key2, _builder) == b"BUILT_ONCE"
    assert cache.get_or_build(key2, _builder) == b"BUILT_ONCE"
    assert build_calls == 1

    # Full invalidation clears L1, L2 disk files, and counters.
    cache.clear(include_disk=True, reset_stats=True)
    assert not written_path.exists()
    assert cache.stats().to_dict() == {
        "mem_hits": 0,
        "disk_hits": 0,
        "misses": 0,
        "writes": 0,
    }
    assert cache.get(key) is None


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="Live Metal 4 execution requires Apple Silicon macOS",
)
def test_live_metal_solved_graph_linear_allreduce_linear() -> None:
    """Live Metal 4 execution of Linear -> AllReduce(ws=1) -> Linear matches reference."""
    from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

    m, k, h, n = 32, 64, 64, 64
    ir = _build_linear_allreduce_linear_graph(m=m, k=k, h=h, n=n)
    solved = compile_to_solved_tile_graph(
        ir,
        M5_MAX_NODE,
        candidate_states=(STD_BF16_STATE,),
        input_names=["x"],
        output_names=["y"],
        run_egraph=False,
    )

    with allow_compiler_frontend("test_oracle"):
        gen = torch.Generator().manual_seed(42)
        x = (torch.randn(m, k, generator=gen) * 0.25).to(torch.bfloat16)
        w0 = (torch.randn(h, k, generator=gen) * 0.25).to(torch.bfloat16)
        w1 = (torch.randn(n, h, generator=gen) * 0.25).to(torch.bfloat16)
        y_ref = (x.float() @ w0.float().T) @ w1.float().T

    compiled = CompiledMetalSolvedGraph.from_solved_tile_graph(
        solved,
        node_arch=M5_MAX_NODE,
        param_tensors={"w0": w0, "w1": w1},
        world_size=1,
        rank=0,
    )
    try:
        y_gpu = compiled.run(x)
        err = _rel_rmse(y_gpu, y_ref)
        assert err < 0.01, f"Live Metal Linear->AllReduce->Linear rel_rmse={err:.5f} >= 0.01"
    finally:
        compiled.close()
