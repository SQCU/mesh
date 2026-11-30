"""Metal EP graph ABI, native execution, bundle binding, and bucket schedules."""

import ctypes as C
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mesh_compiler import fx_metal
from mesh_compiler.metal_ep_rdma import (
    MG_OP_HIER_SOFTMAX_REDUCE,
    MG_WIRE_NVFP4_PK,
    MetalEpRdmaError,
    MetalEpRdmaPlanError,
    MetalRdmaEpLoweringSpec,
    build_metal_ep_rdma_compiled_plan,
    build_metal_hier_softmax_compiled_plan,
    compute_bundle_digest,
    decode_wire_packet,
    emit_metal_ep_rdma_ops,
    encode_wire_packet,
    load_metal_graph_lib,
)
from mesh_compiler.numerics_ir import (
    MG_BUF_STATE,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_OP_EP_RDMA_COMBINE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_WIRE_BF16,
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
    ("nvfp4_wire_v1", MG_WIRE_NVFP4_PK),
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


def _ref_hier_softmax_merge_f32(
    local_o: torch.Tensor,
    local_lse: torch.Tensor,
    peer_o: torch.Tensor,
    peer_lse: torch.Tensor,
    *,
    is_lse_base_on_e: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for empty-partition-safe ALG_C1_LIFTED merge."""
    oa = local_o.float()
    ob = peer_o.float()
    la = local_lse.float()
    lb = peer_lse.float()
    va = torch.isfinite(la)
    vb = torch.isfinite(lb)

    rows, head_dim = oa.shape
    out_o = torch.zeros((rows, head_dim), dtype=torch.float32)
    out_lse = torch.full((rows,), -math.inf, dtype=torch.float32)

    for r in range(rows):
        a_ok = bool(va[r].item())
        b_ok = bool(vb[r].item())
        if a_ok and b_ok:
            la_v = float(la[r].item())
            lb_v = float(lb[r].item())
            m = max(la_v, lb_v)
            if is_lse_base_on_e:
                wa = math.exp(la_v - m)
                wb = math.exp(lb_v - m)
                z = wa + wb
                out_lse[r] = m + math.log(z)
            else:
                wa = math.pow(2.0, la_v - m)
                wb = math.pow(2.0, lb_v - m)
                z = wa + wb
                out_lse[r] = m + math.log2(z)
            out_o[r] = (wa / z) * oa[r] + (wb / z) * ob[r]
        elif a_ok:
            out_lse[r] = la[r]
            out_o[r] = oa[r]
        elif b_ok:
            out_lse[r] = lb[r]
            out_o[r] = ob[r]
    return out_o.to(torch.bfloat16), out_lse


def test_native_hier_softmax_abi(lib):
    assert lib.mesh_graph_is_supported_op(MG_OP_HIER_SOFTMAX_REDUCE) == 1
    st = fx_metal.MeshGraphOpStruct()
    st.kind = MG_OP_HIER_SOFTMAX_REDUCE
    st.dtype = MG_DTYPE_BF16
    st.in_buf[:] = [0, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1]
    st.out_buf[:] = [4, 5, -1, -1]
    st.u[:7] = (16, 128, MG_WIRE_HAD6_PK, 1, 1, 0xFFFFFFFF, 2)
    assert lib.mesh_graph_validate_op(C.byref(st)) == 0

    for array, index, bad in (
        (st.in_buf, 0, -1),
        (st.in_buf, 1, -1),
        (st.in_buf, 2, -1),
        (st.in_buf, 3, -1),
        (st.out_buf, 0, -1),
        (st.out_buf, 1, -1),
        (st.u, 0, 0),
        (st.u, 1, 0),
        (st.u, 2, 99),
        (st.u, 3, 2),
        (st.u, 4, 2),
    ):
        prev, array[index] = array[index], bad
        assert lib.mesh_graph_validate_op(C.byref(st)) < 0
        array[index] = prev


def _skip_if_no_metal():
    metal = C.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCreateSystemDefaultDevice.restype = C.c_void_p
    if not metal.MTLCreateSystemDefaultDevice():
        pytest.skip("No Metal device visible to the test process")


@pytest.mark.parametrize("is_lse_base_on_e", (True, False))
@pytest.mark.parametrize(
    ("wire_codec", "wire_mode"),
    (
        ("bf16", MG_WIRE_BF16),
        ("had_int8", MG_WIRE_HAD8_GATHER),
        ("had_int6_pk", MG_WIRE_HAD6_PK),
        ("nvfp4_wire_v1", MG_WIRE_NVFP4_PK),
    ),
)
def test_live_metal_hier_softmax_reduce_accuracy_and_empty_partitions(
    lib, is_lse_base_on_e: bool, wire_codec: str, wire_mode: int
):
    _skip_if_no_metal()
    rows, head_dim = 32, 128
    gen = torch.Generator().manual_seed(1337 + wire_mode + int(is_lse_base_on_e))
    local_o = torch.randn((rows, head_dim), dtype=torch.bfloat16, generator=gen)
    peer_o_raw = torch.randn((rows, head_dim), dtype=torch.bfloat16, generator=gen)
    local_lse = torch.randn((rows,), dtype=torch.float32, generator=gen) * 3.0
    peer_lse = torch.randn((rows,), dtype=torch.float32, generator=gen) * 3.0

    # Inject empty (-inf) and poisoned (NaN / +inf) partitions + extreme spread!
    local_lse[0] = -math.inf
    local_o[0] = float("nan")
    peer_lse[1] = -math.inf
    peer_o_raw[1] = float("nan")
    local_lse[2] = -math.inf
    peer_lse[2] = -math.inf
    local_o[2] = float("nan")
    peer_o_raw[2] = float("nan")
    local_lse[3] = float("nan")
    peer_lse[4] = math.inf
    local_lse[5] = 40.0
    peer_lse[5] = -400.0

    # For wire codecs, replace NaN in empty peer rows before encoding so packet is clean
    peer_enc_src = peer_o_raw.clone()
    peer_enc_src[1] = 0.0
    peer_enc_src[2] = 0.0
    if wire_codec == "bf16":
        peer_wire = peer_o_raw.contiguous()
        peer_ref = peer_o_raw
    else:
        peer_wire = encode_wire_packet(peer_enc_src, wire_codec).contiguous()
        peer_ref = decode_wire_packet(peer_wire, wire_codec, rows, head_dim)

    ref_o, ref_lse = _ref_hier_softmax_merge_f32(
        local_o, local_lse, peer_ref, peer_lse, is_lse_base_on_e=is_lse_base_on_e
    )

    # 1. Direct C-ABI mg_cp_softmax_merge_local on Metal 4 GPU
    out_o_direct = torch.empty((rows, head_dim), dtype=torch.bfloat16)
    out_lse_direct = torch.empty((rows,), dtype=torch.float32)
    gpu_ms = C.c_double(0.0)
    rc = lib.mg_cp_softmax_merge_local(
        None,
        rows,
        head_dim,
        wire_mode,
        1 if is_lse_base_on_e else 0,
        C.c_void_p(local_o.data_ptr()),
        C.cast(local_lse.data_ptr(), C.POINTER(C.c_float)),
        C.c_void_p(peer_wire.data_ptr()),
        C.cast(peer_lse.data_ptr(), C.POINTER(C.c_float)),
        C.c_void_p(out_o_direct.data_ptr()),
        C.cast(out_lse_direct.data_ptr(), C.POINTER(C.c_float)),
        C.byref(gpu_ms),
    )
    assert rc == 0
    assert not bool(torch.isnan(out_o_direct).any().item())
    assert not bool(torch.isnan(out_lse_direct).any().item())
    assert out_lse_direct[2].item() == -math.inf
    assert torch.equal(out_o_direct[2], torch.zeros(head_dim, dtype=torch.bfloat16))
    torch.testing.assert_close(
        out_lse_direct, ref_lse, atol=1e-4, rtol=1e-4, equal_nan=False
    )
    torch.testing.assert_close(out_o_direct, ref_o, atol=0.02, rtol=0.02)

    # 2. Lowered through MetalGraphProgram (single compiled mesh_graph_t!)
    hs_plan = build_metal_hier_softmax_compiled_plan(
        rows=rows,
        head_dim=head_dim,
        cp_size=2,
        wire_codec=wire_codec,
        is_lse_base_on_e=is_lse_base_on_e,
        concurrent=True,
    )
    lowering = fx_metal.build_metal_fx_lowering_result(
        hier_softmax_plans=(hs_plan,),
        concurrent_groups=(("attn_local", "hier_softmax_reduce"),),
    )
    with fx_metal.MetalGraphProgram(lowering, lib=lib) as prog:
        outs = prog.execute(
            {
                "local_o": local_o,
                "local_lse": local_lse,
                "peer_o": peer_wire,
                "peer_lse": peer_lse,
            }
        )
        got_o = outs["out_o"].clone()
        got_lse = outs["out_lse"].clone()
    assert not bool(torch.isnan(got_o).any().item())
    assert not bool(torch.isnan(got_lse).any().item())
    torch.testing.assert_close(got_lse, ref_lse, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_o, ref_o, atol=0.02, rtol=0.02)


def test_live_metal_hier_softmax_inplace_lse_alias_wide_head_dim(lib, graph):
    """Verify head_dim=256 (>64, multi-TG) in-place out_lse==local_lse has zero race."""
    rows, head_dim = 16, 256
    gen = torch.Generator().manual_seed(404)
    local_o = torch.randn((rows, head_dim), dtype=torch.bfloat16, generator=gen)
    peer_o = torch.randn((rows, head_dim), dtype=torch.bfloat16, generator=gen)
    local_lse = torch.randn((rows,), dtype=torch.float32, generator=gen)
    peer_lse = torch.randn((rows,), dtype=torch.float32, generator=gen)
    ref_o, ref_lse = _ref_hier_softmax_merge_f32(
        local_o, local_lse, peer_o, peer_lse, is_lse_base_on_e=True
    )

    o_bytes = rows * head_dim * 2
    l_bytes = rows * 4
    b_lo = lib.mesh_graph_add_buffer(graph, o_bytes, MG_BUF_STATE, None, -1, 0)
    b_ll = lib.mesh_graph_add_buffer(graph, l_bytes, MG_BUF_STATE, None, -1, 0)
    b_po = lib.mesh_graph_add_buffer(graph, o_bytes, MG_BUF_STATE, None, -1, 0)
    b_pl = lib.mesh_graph_add_buffer(graph, l_bytes, MG_BUF_STATE, None, -1, 0)
    # Alias out_o=b_lo and out_lse=b_ll (in-place accumulation!)
    rc = lib.mg_graph_add_hier_softmax_reduce(
        graph,
        rows,
        head_dim,
        MG_WIRE_BF16,
        1,
        0,
        0xFFFFFFFF,
        1,
        b_lo,
        b_ll,
        b_po,
        b_pl,
        -1,
        -1,
        b_lo,
        b_ll,
    )
    assert rc >= 0
    assert lib.mesh_graph_compile(graph) == 0

    def _view(bid, shape, dtype):
        ptr = lib.mesh_graph_buffer_ptr(graph, bid)
        nb = math.prod(shape) * dtype.itemsize
        return torch.frombuffer((C.c_byte * nb).from_address(ptr), dtype=dtype).view(
            shape
        )

    _view(b_lo, (rows, head_dim), torch.bfloat16).copy_(local_o)
    _view(b_ll, (rows,), torch.float32).copy_(local_lse)
    _view(b_po, (rows, head_dim), torch.bfloat16).copy_(peer_o)
    _view(b_pl, (rows,), torch.float32).copy_(peer_lse)
    wall = C.c_double(0.0)
    lib.mesh_graph_run(graph, 1, 0, None, 0, C.byref(wall))

    got_o = _view(b_lo, (rows, head_dim), torch.bfloat16)
    got_lse = _view(b_ll, (rows,), torch.float32)
    torch.testing.assert_close(got_lse, ref_lse, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_o, ref_o, atol=0.02, rtol=0.02)


def test_live_metal_nvfp4_wire_roundtrip_bit_parity(lib):
    _skip_if_no_metal()
    rows, hidden = 16, 256
    gen = torch.Generator().manual_seed(777)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=gen).contiguous()
    py_wire = encode_wire_packet(x, "nvfp4_wire_v1")
    py_dec = decode_wire_packet(py_wire, "nvfp4_wire_v1", rows, hidden)

    gpu_wire = torch.empty_like(py_wire)
    gpu_dec = torch.empty_like(x)
    wire_bytes = C.c_uint64(0)
    gpu_ms = C.c_double(0.0)
    rc = lib.mg_wire_codec_roundtrip_local(
        None,
        rows,
        hidden,
        MG_WIRE_NVFP4_PK,
        C.c_void_p(x.data_ptr()),
        C.c_void_p(gpu_wire.data_ptr()),
        int(gpu_wire.numel()),
        C.c_void_p(gpu_dec.data_ptr()),
        C.byref(wire_bytes),
        C.byref(gpu_ms),
    )
    assert rc == 0
    assert int(wire_bytes.value) == rows * hidden * 9 // 16
    assert int(wire_bytes.value) / (rows * hidden) == pytest.approx(0.5625)
    assert torch.equal(gpu_wire, py_wire)
    assert torch.equal(gpu_dec, py_dec)


def test_metal_graph_program_strict_attestation_and_e2e_m5_max(tmp_path):
    _skip_if_no_metal()
    lib = load_metal_graph_lib(DYLIB)

    # 1. Fail-closed attestation tests (rejects before opening Metal graph!)
    ep_plan = build_metal_ep_rdma_compiled_plan(
        max_tokens=64,
        hidden_dim=256,
        topk=4,
        ep_size=2,
        wire_codec="had_int6_pk",
    )
    hs_plan = build_metal_hier_softmax_compiled_plan(
        rows=64,
        head_dim=128,
        cp_size=2,
        wire_codec="had_int6_pk",
        is_lse_base_on_e=True,
        concurrent=True,
    )
    bundle = _make_signed_metal_bundle(
        world_size=2, ep_size=2, wire_codec="had_int6_pk"
    )
    bundle_path = tmp_path / "signed_metal_plan.json"
    bundle_path.write_text(json.dumps(bundle))

    bad_transport_lowering = fx_metal.build_metal_fx_lowering_result(
        ep_plans=(ep_plan,),
        hier_softmax_plans=(hs_plan,),
        transport="tcp",
    )
    with pytest.raises(MetalEpRdmaPlanError, match="/mesh0"):
        fx_metal.MetalGraphProgram(bad_transport_lowering, lib=lib)

    unattested_lowering = fx_metal.build_metal_fx_lowering_result(
        ep_plans=(ep_plan,),
        hier_softmax_plans=(hs_plan,),
        require_attestation=True,
    )
    with pytest.raises(MetalEpRdmaPlanError, match="require_attestation"):
        fx_metal.MetalGraphProgram(unattested_lowering, lib=lib)

    tampered = dict(bundle)
    tampered["bundle_digest"] = "0" * 16
    with pytest.raises(MetalEpRdmaPlanError, match="bundle_digest"):
        fx_metal.MetalGraphProgram(
            unattested_lowering, bundle_or_path=tampered, lib=lib
        )

    # 2. Live M5 Max Metal 4 E2E lowering & execution across M=64, 512, 2048
    for m_tok in (64, 512, 2048):
        ep_m = build_metal_ep_rdma_compiled_plan(
            max_tokens=m_tok,
            hidden_dim=256,
            topk=4,
            ep_size=2,
            wire_codec="had_int6_pk",
        )
        hs_m = build_metal_hier_softmax_compiled_plan(
            rows=m_tok,
            head_dim=128,
            cp_size=2,
            wire_codec="had_int6_pk",
            is_lse_base_on_e=True,
            concurrent=True,
        )
        lowering = fx_metal.build_metal_fx_lowering_result(
            ep_plans=(ep_m,),
            hier_softmax_plans=(hs_m,),
            concurrent_groups=GROUPS,
            bundle_or_path=bundle_path,
            require_attestation=True,
        )
        gen = torch.Generator().manual_seed(1000 + m_tok)
        a1q = torch.randn((m_tok, 256), dtype=torch.bfloat16, generator=gen)
        partial = -a1q
        tw = torch.softmax(torch.rand((m_tok, 4), generator=gen), dim=-1)
        ti = torch.randint(0, 8, (m_tok, 4), dtype=torch.int64, generator=gen)
        lo = torch.randn((m_tok, 128), dtype=torch.bfloat16, generator=gen)
        ll = torch.randn((m_tok,), dtype=torch.float32, generator=gen)
        po = torch.randn((m_tok, 128), dtype=torch.bfloat16, generator=gen)
        pl = torch.randn((m_tok,), dtype=torch.float32, generator=gen)
        ll[0] = -math.inf
        po_pkt = encode_wire_packet(po, "had_int6_pk")
        po_dec = decode_wire_packet(po_pkt, "had_int6_pk", m_tok, 128)
        ref_o, ref_lse = _ref_hier_softmax_merge_f32(
            lo, ll, po_dec, pl, is_lse_base_on_e=True
        )
        exp_a1q = decode_wire_packet(
            encode_wire_packet(a1q, "had_int6_pk"), "had_int6_pk", m_tok, 256
        )

        with fx_metal.MetalGraphProgram(lowering, lib=lib) as prog:
            assert prog.attestation is not None
            assert prog.attestation["bundle_digest"] == bundle["bundle_digest"]
            st = prog.stats()
            assert st["ops"] == 3  # EP_DISPATCH + EP_COMBINE + HIER_SOFTMAX_REDUCE
            outs = prog.execute(
                {
                    "a1q": a1q,
                    "partial_out": partial,
                    "topk_weights": tw,
                    "topk_ids": ti,
                    "local_o": lo,
                    "local_lse": ll,
                    "peer_o": po_pkt,
                    "peer_lse": pl,
                },
                n_steps=4,
                warm_steps=1,
            )
            torch.testing.assert_close(
                outs["dispatched_a1q"], exp_a1q, atol=0.016, rtol=0.01
            )
            assert torch.equal(outs["combined_out"], partial)
            torch.testing.assert_close(outs["out_lse"], ref_lse, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(outs["out_o"], ref_o, atol=0.02, rtol=0.02)
