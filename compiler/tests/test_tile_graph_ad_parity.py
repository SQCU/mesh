# SPDX-License-Identifier: Apache-2.0
"""Differential unit & live-Metal parity tests for compile-time symbolic reverse-mode AD."""

from __future__ import annotations

import sys

import pytest
import torch

from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.graph_lowering_dp import (
    STD_BF16_STATE,
    compile_to_solved_tile_graph,
)
from mesh_compiler.hardware_model import M5_MAX_NODE, RTX_5090_NODE
from mesh_compiler.numerics_ir import (
    IRNode,
    IRValue,
    MG_BUF_ARENA,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_OP_ALLREDUCE,
    MG_OP_CONCAT,
    MG_OP_ELEMENTWISE,
    MG_OP_GATE_UP_ACT,
    MG_OP_LINEAR,
    MG_OP_TRANSPOSE,
    MeshIRGraph,
)
from mesh_compiler.tile_graph_ad import differentiate_mesh_ir_graph


def _rel_rmse(actual: torch.Tensor, expected: torch.Tensor) -> float:
    with allow_compiler_frontend("test_oracle"):
        a = actual.detach().to(torch.float32)
        b = expected.detach().to(torch.float32)
        num = torch.linalg.vector_norm(a - b).item()
        den = max(torch.linalg.vector_norm(b).item(), 1e-8)
        return float(num / den)


def _val(
    name: str,
    shape: tuple[int, ...],
    *,
    is_weight: bool = False,
) -> IRValue:
    numel = 1
    for d in shape:
        numel *= d
    return IRValue(
        name=name,
        shape=shape,
        mg_dtype=MG_DTYPE_BF16,
        buf_kind=MG_BUF_WEIGHT if is_weight else MG_BUF_ARENA,
        nbytes=numel * 2,
    )


def test_tile_graph_ad_linear_chain_and_transfer_adjoint() -> None:
    """Linear -> AllReduce -> Linear differentiates with transfer adjoint and compiles."""
    m, k, h, n = 32, 64, 64, 64
    ir = MeshIRGraph(
        nodes=[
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
        ],
        values={
            "x": _val("x", (m, k)),
            "w0": _val("w0", (h, k), is_weight=True),
            "h0": _val("h0", (m, h)),
            "h_ar": _val("h_ar", (m, h)),
            "w1": _val("w1", (n, h), is_weight=True),
            "y": _val("y", (m, n)),
        },
    )

    res = differentiate_mesh_ir_graph(
        ir,
        wrt_inputs=["x", "w0", "w1"],
        output_names=["y"],
    )
    assert res.fwd_node_count == 3
    assert res.bwd_node_count >= 5
    assert set(res.input_grads.keys()) == {"x", "w0", "w1"}
    assert res.cotangent_inputs == ("d_y",)

    bwd_nodes = res.fwd_bwd_graph.nodes[res.fwd_node_count :]
    assert any(
        nd.kind == MG_OP_ALLREDUCE and nd.attrs.get("ad_phase") == "bwd"
        for nd in bwd_nodes
    ), "Expected explicit transfer adjoint node for MG_OP_ALLREDUCE"

    out_edges = ["y", res.input_grads["x"], res.input_grads["w0"], res.input_grads["w1"]]
    for arch in (M5_MAX_NODE, RTX_5090_NODE):
        solved = compile_to_solved_tile_graph(
            res.fwd_bwd_graph,
            arch,
            input_names=["x", "d_y"],
            output_names=out_edges,
            run_egraph=False,
        )
        assert len(solved.ops) >= len(res.fwd_bwd_graph.nodes)
        assert len(solved.sync_edges) >= 2


def test_tile_graph_ad_structural_and_activation_vjps() -> None:
    """Verify VJP lowering for bias_add, transpose, concat, gate_up_act, and 2nd-order AD."""
    # 1. bias_add VJP (d_x and reduced d_bias)
    ir_bias = MeshIRGraph(
        nodes=[
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["x", "b"],
                outputs=["y"],
                u=[16 * 32, 0, 16, 32, 0, 0, 0, 0],
                attrs={"node_id": "bias0", "op_kind": "bias_add", "bias_add": True},
            ),
        ],
        values={
            "x": _val("x", (16, 32)),
            "b": _val("b", (32,), is_weight=True),
            "y": _val("y", (16, 32)),
        },
    )
    res_bias = differentiate_mesh_ir_graph(ir_bias, wrt_inputs=["x", "b"], output_names=["y"])
    assert set(res_bias.input_grads.keys()) == {"x", "b"}
    assert res_bias.bwd_node_count >= 1

    # 2. transpose VJP (emits adjoint MG_OP_TRANSPOSE)
    ir_tr = MeshIRGraph(
        nodes=[
            IRNode(
                kind=MG_OP_TRANSPOSE,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["x"],
                outputs=["y"],
                u=[8, 16, 1, 2, 0, 0, 0, 0],
                attrs={"node_id": "tr0", "perm": (1, 0)},
            ),
        ],
        values={
            "x": _val("x", (8, 16)),
            "y": _val("y", (16, 8)),
        },
    )
    res_tr = differentiate_mesh_ir_graph(ir_tr, wrt_inputs=["x"], output_names=["y"])
    assert "x" in res_tr.input_grads
    assert any(
        nd.kind == MG_OP_TRANSPOSE and nd.attrs.get("ad_phase") == "bwd"
        for nd in res_tr.fwd_bwd_graph.nodes[res_tr.fwd_node_count :]
    )

    # 3. concat VJP (emits slice cotangent per input)
    ir_cat = MeshIRGraph(
        nodes=[
            IRNode(
                kind=MG_OP_CONCAT,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["a", "b"],
                outputs=["y"],
                u=[8, 16, 16, 2, 0, 0, 0, 0],
                attrs={"node_id": "cat0", "dim": 1},
            ),
        ],
        values={
            "a": _val("a", (8, 16)),
            "b": _val("b", (8, 16)),
            "y": _val("y", (8, 32)),
        },
    )
    res_cat = differentiate_mesh_ir_graph(ir_cat, wrt_inputs=["a", "b"], output_names=["y"])
    assert set(res_cat.input_grads.keys()) == {"a", "b"}
    bwd_cat = res_cat.fwd_bwd_graph.nodes[res_cat.fwd_node_count :]
    assert sum(1 for nd in bwd_cat if nd.attrs.get("bwd_of") == "concat") == 2

    # 4. fused gate_up_act (SwiGLU) VJP -> gradients for x, wg, wu
    m, n, k = 16, 32, 32
    ir_gua = MeshIRGraph(
        nodes=[
            IRNode(
                kind=MG_OP_GATE_UP_ACT,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["x", "wg", "wu"],
                outputs=["y"],
                u=[m, n, k, 1, 0, 0, 0, 0],
                attrs={"node_id": "gua0", "act_kind": "silu"},
            ),
        ],
        values={
            "x": _val("x", (m, k)),
            "wg": _val("wg", (n, k), is_weight=True),
            "wu": _val("wu", (n, k), is_weight=True),
            "y": _val("y", (m, n)),
        },
    )
    res_gua = differentiate_mesh_ir_graph(
        ir_gua,
        wrt_inputs=["x", "wg", "wu"],
        output_names=["y"],
    )
    assert set(res_gua.input_grads.keys()) == {"x", "wg", "wu"}
    assert res_gua.bwd_node_count >= 6

    # 5. 2nd-order VJP (differentiate a linear graph twice)
    ir_lin = MeshIRGraph(
        nodes=[
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["x", "w"],
                outputs=["y"],
                u=[16, 32, 32, 0, 0, 0, 0, 0],
                attrs={"node_id": "lin0"},
            ),
        ],
        values={
            "x": _val("x", (16, 32)),
            "w": _val("w", (32, 32), is_weight=True),
            "y": _val("y", (16, 32)),
        },
    )
    res1 = differentiate_mesh_ir_graph(ir_lin, wrt_inputs=["x", "w"], output_names=["y"])
    res2 = differentiate_mesh_ir_graph(
        res1.fwd_bwd_graph,
        wrt_inputs=["x", "w", "d_y"],
        output_names=[res1.input_grads["x"], res1.input_grads["w"]],
    )
    assert res2.bwd_node_count >= 4
    assert set(res2.input_grads.keys()) == {"x", "w", "d_y"}


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="Live Metal 4 execution requires Apple Silicon macOS",
)
def test_live_metal_compiled_ad_matches_autograd() -> None:
    """2-layer MLP forward + backward compiled via SolvedTileGraph matches torch.autograd."""
    from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

    m, k, h, n = 32, 64, 64, 64
    ir = MeshIRGraph(
        nodes=[
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["x", "w0"],
                outputs=["h0"],
                u=[m, h, k, 0, 0, 0, 0, 0],
                attrs={"node_id": "fc0"},
            ),
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["h0", "w1"],
                outputs=["y"],
                u=[m, n, h, 0, 0, 0, 0, 0],
                attrs={"node_id": "fc1"},
            ),
        ],
        values={
            "x": _val("x", (m, k)),
            "w0": _val("w0", (h, k), is_weight=True),
            "h0": _val("h0", (m, h)),
            "w1": _val("w1", (n, h), is_weight=True),
            "y": _val("y", (m, n)),
        },
    )

    ad = differentiate_mesh_ir_graph(
        ir,
        wrt_inputs=["x", "w0", "w1"],
        output_names=["y"],
    )
    dx_name = ad.input_grads["x"]
    dw0_name = ad.input_grads["w0"]
    dw1_name = ad.input_grads["w1"]

    solved = compile_to_solved_tile_graph(
        ad.fwd_bwd_graph,
        M5_MAX_NODE,
        candidate_states=(STD_BF16_STATE,),
        input_names=["x", "d_y"],
        output_names=["y", dx_name, dw0_name, dw1_name],
        run_egraph=False,
    )

    with allow_compiler_frontend("test_oracle"):
        gen = torch.Generator().manual_seed(7)
        x = (torch.randn(m, k, generator=gen) * 0.25).to(torch.bfloat16)
        w0 = (torch.randn(h, k, generator=gen) * 0.25).to(torch.bfloat16)
        w1 = (torch.randn(n, h, generator=gen) * 0.25).to(torch.bfloat16)
        dy = (torch.randn(m, n, generator=gen) * 0.25).to(torch.bfloat16)

        x_ref = x.float().requires_grad_(True)
        w0_ref = w0.float().requires_grad_(True)
        w1_ref = w1.float().requires_grad_(True)
        y_ref = (x_ref @ w0_ref.T) @ w1_ref.T
        y_ref.backward(dy.float())
        assert x_ref.grad is not None and w0_ref.grad is not None and w1_ref.grad is not None
        dx_ref, dw0_ref, dw1_ref = x_ref.grad, w0_ref.grad, w1_ref.grad

    compiled = CompiledMetalSolvedGraph.from_solved_tile_graph(
        solved,
        node_arch=M5_MAX_NODE,
        param_tensors={"w0": w0, "w1": w1},
    )
    try:
        y_gpu, dx_gpu, dw0_gpu, dw1_gpu = compiled.run(x, dy)
        for label, actual, expected in (
            ("y", y_gpu, y_ref),
            ("dX", dx_gpu, dx_ref),
            ("dW0", dw0_gpu, dw0_ref),
            ("dW1", dw1_gpu, dw1_ref),
        ):
            err = _rel_rmse(actual, expected)
            assert err < 0.01, f"Live Metal AD {label} rel_rmse={err:.5f} >= 0.01"
    finally:
        compiled.close()
