"""Metal EP graph ABI, native execution, bundle binding, and bucket schedules."""

import ctypes as C
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mesh_compiler import fx_metal
from mesh_compiler.metal_ep_rdma import (
    MetalEpRdmaError,
    MetalRdmaEpLoweringSpec,
    build_metal_ep_rdma_compiled_plan,
    compute_bundle_digest,
    decode_wire_packet,
    emit_metal_ep_rdma_ops,
    encode_wire_packet,
)
from mesh_compiler.numerics_ir import (
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_OP_EP_RDMA_COMBINE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_WIRE_GATHER,
    MG_WIRE_HAD6_PK,
    MG_WIRE_HAD8_GATHER,
)
from mesh_compiler.placement_ir import DeviceMesh, OpAlgebraicKind, PlacementSpec
from mesh_compiler.push_mode_solver import LayerAttnSpec, attention_layer_graph
from mesh_compiler.vram_capacity import WorkloadRegime
from test_graph_solver import op
from test_metal_ep_rdma import _make_signed_metal_bundle

DYLIB = Path(__file__).resolve().parents[2] / "rdma/.build/libmesh-graph.dylib"
GROUPS = (("dense_mlp", "moe_rdma"),)
CODECS = (
    ("bf16", MG_WIRE_GATHER),
    ("had_int8", MG_WIRE_HAD8_GATHER),
    ("had_int6_pk", MG_WIRE_HAD6_PK),
)


@pytest.fixture(scope="module")
def lib():
    return fx_metal.load_libmesh_graph(DYLIB)


@pytest.mark.parametrize("opcode", [MG_OP_EP_RDMA_DISPATCH, MG_OP_EP_RDMA_COMBINE])
def test_native_ep_abi(lib, opcode):
    assert lib.mesh_graph_is_supported_op(opcode) == 1
    st = fx_metal.MeshGraphOpStruct()
    st.kind, st.dtype = opcode, MG_DTYPE_BF16
    st.u[:7] = (0, 2, 65, 2, MG_WIRE_HAD6_PK, 1, 2)
    assert lib.mesh_graph_validate_op(C.byref(st)) == 0
    for array, index, bad in (
        (st.in_buf, 0, -1),
        (st.out_buf, 0, -1),
        (st.in_buf, 3, -1),
        (st.u, 0, 0xFFFFFFFF),
        (st.u, 4, 17),
        (st.u, 5, 2),
    ):
        previous, array[index] = array[index], bad
        assert lib.mesh_graph_validate_op(C.byref(st)) < 0
        array[index] = previous


@pytest.mark.parametrize(("codec", "mode"), CODECS)
def test_emitted_spec_binds_native_descriptors(lib, codec, mode):
    rows, hidden, topk = 5, 67, 2
    plan = build_metal_ep_rdma_compiled_plan(
        max_tokens=rows, hidden_dim=hidden, topk=topk, ep_size=2, wire_codec=codec
    )
    spec = emit_metal_ep_rdma_ops(plan, concurrent_groups=GROUPS)
    crossings = []
    buffers = []

    class Tape:
        def mesh_graph_add_crossing(self, handle, *args):
            crossings.append(args)
            return len(crossings) - 1

        def mesh_graph_add_buffer(self, handle, *args):
            buffers.append(args)
            return len(buffers) - 1

        def mesh_graph_add_op(self, handle, ptr):
            return lib.mesh_graph_validate_op(ptr)

    native = fx_metal.lower_metal_ep_rdma_plan_to_graph(
        1, spec, operand_shape=(rows, hidden, topk), lib=Tape()
    )
    elements = rows * (hidden if codec == "bf16" else 128)
    assert crossings == [(elements, 2, mode, 0)] * 2
    for slot in spec.buffers:
        assert (
            buffers[native.buffers[slot.name]] == slot.as_mesh_graph_add_buffer_args()
        )
    for cid, st in enumerate(native.ops):
        assert tuple(st.u[:7]) == (cid, rows, hidden, topk, mode, 1, 2)
    with pytest.raises(MetalEpRdmaError, match="wire_codec"):
        fx_metal.lower_metal_ep_rdma_plan_to_graph(
            1, native.spec, wire_codec="f32", lib=Tape()
        )


@pytest.fixture
def graph(lib):
    metal = C.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = C.c_void_p
    if not metal.MTLCreateSystemDefaultDevice():
        pytest.skip("No Metal device visible to the test process")
    handle = lib.mesh_graph_create(1, 0, b"ep-smoke", MG_WIRE_GATHER)
    assert handle
    try:
        yield handle
    finally:
        lib.mesh_graph_destroy(handle)


@pytest.mark.parametrize(("codec", "mode"), CODECS)
def test_local_metal_ep_compile_and_execute(lib, graph, codec, mode):
    rows, hidden, topk = 5, 67, 2
    plan = build_metal_ep_rdma_compiled_plan(
        max_tokens=rows, hidden_dim=hidden, topk=topk, ep_size=2, wire_codec=codec
    )
    native = fx_metal.lower_metal_ep_rdma_plan_to_graph(
        graph,
        plan,
        concurrent_groups=GROUPS,
        wire_codec=codec,
        rank_tokens=(1, 4),
        lib=lib,
    )
    dispatch, combine = native.ops
    assert [dispatch.kind, combine.kind] == [
        MG_OP_EP_RDMA_DISPATCH,
        MG_OP_EP_RDMA_COMBINE,
    ]
    for st in native.ops:
        assert tuple(st.u[4:7]) == (mode, 1, 2)
        assert lib.mesh_graph_validate_op(C.byref(st)) == 0
    assert dispatch.u[0] != combine.u[0]
    invalid = fx_metal.MeshGraphOpStruct.from_buffer_copy(dispatch)
    invalid.u[0] = 12345
    assert lib.mesh_graph_add_op(graph, C.byref(invalid)) < 0
    cid = lib.mesh_graph_add_crossing(
        graph, *native.spec.dispatch_crossing.as_mesh_graph_add_crossing_args()
    )
    assert cid >= 0
    invalid.u[0] = cid
    ring_bytes = next(b.nbytes for b in native.spec.buffers if b.name == "dispatch_buf")
    invalid.in_buf[3] = lib.mesh_graph_add_buffer(
        graph, ring_bytes, MG_BUF_WEIGHT, None, -1, 0
    )
    assert invalid.in_buf[3] >= 0
    assert lib.mesh_graph_add_op(graph, C.byref(invalid)) < 0
    assert lib.mesh_graph_compile(graph) == 0

    def tensor(name, shape, dtype):
        ptr = lib.mesh_graph_buffer_ptr(graph, native.buffers[name])
        assert ptr
        size = torch.empty(shape, dtype=dtype).nbytes
        return torch.frombuffer((C.c_byte * size).from_address(ptr), dtype=dtype).view(
            shape
        )

    x = tensor("a1q", (rows, hidden), torch.bfloat16)
    x.copy_(torch.randn(x.shape, generator=torch.Generator().manual_seed(42)))
    partial = tensor("partial_out", x.shape, x.dtype)
    partial.copy_(-x)
    weights = tensor("topk_weights", (rows, topk), torch.float32)
    weights.copy_(torch.arange(rows * topk).view_as(weights))
    ids = tensor("topk_ids", weights.shape, torch.int64)
    ids.copy_(weights.long() + 2**33)
    expected = decode_wire_packet(encode_wire_packet(x, codec), codec, rows, hidden)
    for step in range(3):
        cb = lib.mesh_graph_submit_step(graph, step)
        assert cb
        lib.mesh_graph_wait_step(cb)
        actual = tensor("dispatched_a1q", x.shape, x.dtype)
        torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.01)
        assert torch.equal(tensor("combined_out", x.shape, x.dtype), partial)
        for name, ref in (
            ("dispatched_topk_ids", ids),
            ("dispatched_topk_weights", weights),
        ):
            assert torch.equal(tensor(name, ref.shape, ref.dtype), ref)


def test_compile_attests_before_opening_mesh(tmp_path, monkeypatch):
    bundle = _make_signed_metal_bundle(
        world_size=2, ep_size=2, wire_codec="had_int6_pk"
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(bundle))

    class OpenedGraph(Exception):
        pass

    class Runtime:
        @staticmethod
        def mesh_graph_create(world, rank, comm, wire):
            assert (world, rank, comm, wire) == (2, 0, b"", MG_WIRE_HAD6_PK)
            raise OpenedGraph

    monkeypatch.setattr(fx_metal, "load_libmesh_graph", lambda _: Runtime())
    args = {"world_size": 2, "cluster_plan_bundle_path": str(path), "wire_mode": "auto"}
    with pytest.raises(OpenedGraph):
        fx_metal.compile_fx_to_metal(None, **args)
    with pytest.raises(MetalEpRdmaError, match="/mesh0"):
        fx_metal.compile_fx_to_metal(None, **args, transport="tcp")
    with pytest.raises(MetalEpRdmaError, match="wire_mode"):
        fx_metal.compile_fx_to_metal(None, **(args | {"wire_mode": "had8g"}))
    bundle["mesh"]["transport"] = "tcp"
    bundle["bundle_digest"] = compute_bundle_digest(bundle)
    path.write_text(json.dumps(bundle))
    with pytest.raises(MetalEpRdmaError, match="/mesh0"):
        fx_metal.compile_fx_to_metal(None, **args)
    bundle["bundle_digest"] = "0" * 16
    path.write_text(json.dumps(bundle))
    with pytest.raises(MetalEpRdmaError, match="bundle_digest"):
        fx_metal.compile_fx_to_metal(None, **args)


def test_bucketed_attention_and_moe():
    mesh = DeviceMesh.m5_ultra_cluster(nodes=2)
    graph = attention_layer_graph(
        LayerAttnSpec(0, 1280, 10, 5, 128, weight_bytes_per_param=0.5625)
    )
    hidden = graph.input_types["hidden"]
    shard = replace(hidden, placement=PlacementSpec.shard(0, "node"))
    graph = replace(
        graph,
        nodes=(
            *graph.nodes,
            op(
                "dense_mlp",
                OpAlgebraicKind.CONTRACTION,
                ("projected",),
                shard,
                (hidden,),
                flops_per_token=80e6,
            ),
            op(
                "moe_rdma",
                OpAlgebraicKind.MOE_BLOCK,
                ("projected",),
                shard,
                (hidden,),
                weight_bytes=1 << 30,
                num_experts=100,
                top_k=4,
                flops_per_token=180e6,
            ),
            op("join", OpAlgebraicKind.RESIDUAL_ADD, ("dense_mlp", "moe_rdma"), shard),
        ),
        outputs=("join",),
    )
    compiled = fx_metal.compile_bucketed_metal_plan(
        graph,
        mesh,
        (WorkloadRegime("decode", 128, 1), WorkloadRegime("prefill", 8192, 1, 1024)),
        vram_budget_bytes=900 << 20,
    )
    for name, two_push in (("decode", False), ("prefill", True)):
        solved = compiled.buckets[name]
        attention = next(
            n for n in solved.lowered_graph.nodes if n.name == "attention.0"
        )
        assert bool(attention.attrs["tp_axes"]) == two_push
        ep = {
            n.name: n
            for n in solved.lowered_graph.nodes
            if n.attrs.get("ep_backend") == "metal_rdma_ep"
        }
        assert compiled.ep_lowerings[name].keys() == ep.keys()
        for node, desc in compiled.ep_lowerings[name].items():
            assert isinstance(desc, MetalRdmaEpLoweringSpec)
            assert desc.wire_codec == ep[node].wire_codec
    spec = compiled.ep_lowerings["prefill"]["moe_rdma"]
    assert (spec.max_tokens, spec.hidden_dim, spec.topk, spec.ep_size) == (
        1024,
        1280,
        4,
        2,
    )
    assert any(e.branches == GROUPS[0] for e in spec.shared_events)
