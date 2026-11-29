# SPDX-License-Identifier: Apache-2.0
"""T2 unit tests: Metal wire-bridge, fail-closed opcode gate & k_eq_v dual-view."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest
import torch
from mesh_compiler.codec_registry import (
    RAD_FWHT64_BASIS,
    KVViewMode,
    KVViewSpec,
    NoFeasiblePlanError,
    OrthoBasis,
    OrthoKind,
    StorageCodec,
)
from mesh_compiler.fx_metal import (
    _mesh_paged_mixed_attention,
    paged_mixed_attention_dual_view_ref,
)
from mesh_compiler.numerics_ir import (
    MG_BUF_TRANSIENT,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_OP_ACT_WIRE_CODEC,
    MG_OP_ATTN_SPLIT_MERGE,
    MG_OP_CROSSING_SUM_NORM,
    MG_OP_DUAL_CROSSING_NORM,
    MG_OP_MOE_ROUTE_BUCKET,
    MG_OP_PARALLEL_FORK,
    MG_OP_PARALLEL_JOIN,
    MG_OP_QUANT_MATERIALIZE,
    MG_OP_RMS_NORM,
    MG_OP_WCODEC_LINEAR,
    MG_OP_WIRE_TO_WCODEC_ACT,
    MG_WIRE_F32_SCALE,
    MG_WIRE_HAD8,
    MG_WIRE_TRAILER_SCALE,
    MG_WIRE_WRITE_F16,
    IRNode,
    IRValue,
    MeshIRGraph,
    PassCancelOrthogonalTransforms,
)


def _make_wire_to_linear_graph(
    *,
    src_codec: StorageCodec = StorageCodec.HAD_INT8,
    dst_codec: StorageCodec = StorageCodec.HAD_INT6,
    src_basis: OrthoBasis = RAD_FWHT64_BASIS,
    dst_basis: OrthoBasis = RAD_FWHT64_BASIS,
    with_scalar_norm: bool = False,
    trailer_scale: bool = False,
) -> MeshIRGraph:
    M, K, N = 4, 128, 64
    vals = {
        "pkt": IRValue(
            "pkt",
            (M, K),
            MG_DTYPE_BF16,
            M * K,
            storage_codec=src_codec,
            basis=src_basis,
        ),
        "unpacked": IRValue(
            "unpacked", (M, K), MG_DTYPE_BF16, M * K * 2, buf_kind=MG_BUF_TRANSIENT
        ),
        "w": IRValue(
            "w", (N, K), MG_DTYPE_BF16, N * K, storage_codec=dst_codec, basis=dst_basis
        ),
        "out": IRValue("out", (M, N), MG_DTYPE_BF16, M * N * 2, is_persistent=True),
    }
    nodes = [
        IRNode(
            kind=MG_OP_ACT_WIRE_CODEC,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["pkt"],
            outputs=["unpacked"],
            u=[1, M, K, int(src_codec), 1, 0, 0, 0],
            attrs={"trailer_scale": trailer_scale},
        )
    ]
    lin_in = "unpacked"
    if with_scalar_norm:
        vals["normed"] = IRValue(
            "normed", (M, K), MG_DTYPE_BF16, M * K * 2, buf_kind=MG_BUF_TRANSIENT
        )
        nodes.append(
            IRNode(
                kind=MG_OP_RMS_NORM,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["unpacked"],
                outputs=["normed"],
                u=[M, K, 0, 0, 0, 0, 0, 0],
                f=[1e-6, 0.0, 0.0, 0.0],
                attrs={"scalar_weight": True, "scalar_gain": 1.0},
            )
        )
        lin_in = "normed"
    nodes.append(
        IRNode(
            kind=MG_OP_WCODEC_LINEAR,
            mg_dtype=MG_DTYPE_BF16,
            inputs=[lin_in, "w", None, None],
            outputs=["out"],
            u=[M, N, K, int(dst_codec), 0, 0, 0, 0],
            attrs={"ortho_basis": dst_basis},
        )
    )
    return MeshIRGraph(nodes=nodes, values=vals)


def test_pass_cancel_orthogonal_emits_explicit_scale_and_flags() -> None:
    g = _make_wire_to_linear_graph(
        src_codec=StorageCodec.HAD_INT8, dst_codec=StorageCodec.HAD_INT6
    )
    rewrites = PassCancelOrthogonalTransforms().run(g)
    assert rewrites == 1
    bridge = g.nodes[0]
    consumer = g.nodes[1]
    assert bridge.kind == MG_OP_WIRE_TO_WCODEC_ACT
    assert len(bridge.outputs) == 2
    assert bridge.outputs[0] is not None and bridge.outputs[1] is not None
    assert bridge.outputs[0] != bridge.outputs[1]
    assert g.values[bridge.outputs[1]].mg_dtype == MG_DTYPE_F32
    assert bridge.u[4] == 0  # fold_norm=0
    assert (
        bridge.u[6] == 0
    )  # default HAD_INT8 dual-FP16 header scale, no MG_WIRE_WRITE_F16
    assert (consumer.u[6] & 1) == 1  # skip_fwd_fwht set
    assert (consumer.u[6] & 2) == 0  # x_is_f16 NOT set when emitting i8 only

    # Trailer-scale HAD_INT6 + explicit F16 output
    g6 = _make_wire_to_linear_graph(
        src_codec=StorageCodec.HAD_INT6, dst_codec=StorageCodec.HAD_INT6
    )
    assert PassCancelOrthogonalTransforms(emit_f16_output=True).run(g6) == 1
    bridge6 = g6.nodes[0]
    consumer6 = g6.nodes[1]
    assert len(bridge6.outputs) == 3
    assert bridge6.u[6] == (
        MG_WIRE_F32_SCALE | MG_WIRE_TRAILER_SCALE | MG_WIRE_WRITE_F16
    )
    assert (consumer6.u[6] & 3) == 3
    assert consumer6.inputs[0] == bridge6.outputs[2]


def test_pass_cancel_orthogonal_rejects_invalid_bridge_cases() -> None:
    # 1. Case 2: unpacked BF16 CROSSING_SUM_NORM MUST NOT be treated as a wire packet!
    M, K, N = 4, 128, 64
    vals = {
        "in_a": IRValue("in_a", (M, K), MG_DTYPE_BF16, M * K * 2),
        "crossed_bf16": IRValue(
            "crossed_bf16", (M, K), MG_DTYPE_BF16, M * K * 2, buf_kind=MG_BUF_TRANSIENT
        ),
        "w": IRValue(
            "w",
            (N, K),
            MG_DTYPE_BF16,
            N * K,
            storage_codec=StorageCodec.HAD_INT6,
            basis=RAD_FWHT64_BASIS,
        ),
        "out": IRValue("out", (M, N), MG_DTYPE_BF16, M * N * 2, is_persistent=True),
    }
    g_cross = MeshIRGraph(
        nodes=[
            IRNode(
                MG_OP_CROSSING_SUM_NORM,
                MG_DTYPE_BF16,
                ["in_a"],
                ["crossed_bf16"],
                u=[0, M, K, 0, MG_WIRE_HAD8, 0, 0, 0],
            ),
            IRNode(
                MG_OP_WCODEC_LINEAR,
                MG_DTYPE_BF16,
                ["crossed_bf16", "w", None, None],
                ["out"],
                u=[M, N, K, int(StorageCodec.HAD_INT6), 0, 0, 0, 0],
            ),
        ],
        values=vals,
    )
    assert PassCancelOrthogonalTransforms().run(g_cross) == 0

    # 2. Mismatched OrthoBasis (RoPE vs FWHT-64) MUST block cancellation!
    rope_basis = OrthoBasis(kind=OrthoKind.ROPE, block_size=64)
    g_rope = _make_wire_to_linear_graph(
        src_basis=RAD_FWHT64_BASIS, dst_basis=rope_basis
    )
    assert PassCancelOrthogonalTransforms().run(g_rope) == 0

    # 3. Default allow_folded_norm=False must NOT fold RMSNorm into wire bridge.
    g_norm = _make_wire_to_linear_graph(with_scalar_norm=True)
    assert PassCancelOrthogonalTransforms().run(g_norm) == 0


def test_metal_dylib_fail_closed_opcode_and_wire_bridge_admission() -> None:
    dylib_path = Path("/Users/mdot/dox/mesh/rdma/libmesh-graph.dylib")
    if not dylib_path.is_file():
        pytest.skip(f"{dylib_path} not built on this host")

    lib = ctypes.CDLL(str(dylib_path))
    lib.mesh_graph_is_supported_op.argtypes = [ctypes.c_uint32]
    lib.mesh_graph_is_supported_op.restype = ctypes.c_int

    assert lib.mesh_graph_is_supported_op(MG_OP_WIRE_TO_WCODEC_ACT) == 1
    assert lib.mesh_graph_is_supported_op(86) == 1
    for reserved in (
        MG_OP_PARALLEL_FORK,
        MG_OP_PARALLEL_JOIN,
        MG_OP_DUAL_CROSSING_NORM,
        MG_OP_ATTN_SPLIT_MERGE,
        MG_OP_MOE_ROUTE_BUCKET,
        MG_OP_QUANT_MATERIALIZE,
        999,
    ):
        assert lib.mesh_graph_is_supported_op(reserved) == 0

    class MeshGraphOp(ctypes.Structure):
        _fields_ = [
            ("kind", ctypes.c_uint32),
            ("dtype", ctypes.c_uint32),
            ("in_", ctypes.c_int32 * 12),
            ("out", ctypes.c_int32 * 4),
            ("u", ctypes.c_uint32 * 8),
            ("f", ctypes.c_float * 4),
        ]

    lib.mesh_graph_validate_op.argtypes = [ctypes.POINTER(MeshGraphOp)]
    lib.mesh_graph_validate_op.restype = ctypes.c_int

    def _in12(first: int) -> ctypes.Array:
        return (ctypes.c_int32 * 12)(first, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)

    # Reserved/unknown opcodes must fail closed (< 0)
    bad_op = MeshGraphOp(kind=MG_OP_PARALLEL_FORK)
    assert lib.mesh_graph_validate_op(ctypes.byref(bad_op)) < 0
    unk_op = MeshGraphOp(kind=999)
    assert lib.mesh_graph_validate_op(ctypes.byref(unk_op)) < 0

    # MG_OP_WIRE_TO_WCODEC_ACT missing out[1] scale buffer -> fail closed
    no_scale = MeshGraphOp(
        kind=MG_OP_WIRE_TO_WCODEC_ACT,
        in_=_in12(0),
        out=(ctypes.c_int32 * 4)(1, -1, -1, -1),
        u=(ctypes.c_uint32 * 8)(
            4, 128, int(StorageCodec.HAD_INT8), int(StorageCodec.HAD_INT6), 0, 0, 0, 0
        ),
    )
    assert lib.mesh_graph_validate_op(ctypes.byref(no_scale)) < 0

    # MG_OP_WIRE_TO_WCODEC_ACT with unsupported folded RMSNorm -> fail closed
    folded = MeshGraphOp(
        kind=MG_OP_WIRE_TO_WCODEC_ACT,
        in_=_in12(0),
        out=(ctypes.c_int32 * 4)(1, 2, -1, -1),
        u=(ctypes.c_uint32 * 8)(
            4, 128, int(StorageCodec.HAD_INT8), int(StorageCodec.HAD_INT6), 1, 0, 0, 0
        ),
    )
    assert lib.mesh_graph_validate_op(ctypes.byref(folded)) < 0

    # MG_OP_WIRE_TO_WCODEC_ACT with MG_WIRE_WRITE_F16 but missing out[2] -> fail closed
    bad_f16 = MeshGraphOp(
        kind=MG_OP_WIRE_TO_WCODEC_ACT,
        in_=_in12(0),
        out=(ctypes.c_int32 * 4)(1, 2, -1, -1),
        u=(ctypes.c_uint32 * 8)(
            4,
            128,
            int(StorageCodec.HAD_INT8),
            int(StorageCodec.HAD_INT6),
            0,
            0,
            MG_WIRE_WRITE_F16,
            0,
        ),
    )
    assert lib.mesh_graph_validate_op(ctypes.byref(bad_f16)) < 0

    # Valid MG_OP_WIRE_TO_WCODEC_ACT descriptor -> accepted (== 0)
    good_wire = MeshGraphOp(
        kind=MG_OP_WIRE_TO_WCODEC_ACT,
        in_=_in12(0),
        out=(ctypes.c_int32 * 4)(1, 2, -1, -1),
        u=(ctypes.c_uint32 * 8)(
            4, 128, int(StorageCodec.HAD_INT8), int(StorageCodec.HAD_INT6), 0, 0, 0, 0
        ),
    )
    assert lib.mesh_graph_validate_op(ctypes.byref(good_wire)) == 0


def test_keqv_shared_payload_dual_view_vs_identical_reference() -> None:
    torch.manual_seed(0)
    h_q, h_kv, head_dim, seq_len = 4, 2, 16, 6
    page_size = 4
    n_pages = 2
    # Store raw BF16 single-payload U = v_norm(K_raw) into kv_pool
    u_raw = torch.randn(seq_len, h_kv, head_dim, dtype=torch.bfloat16)
    u_bf16 = u_raw * torch.rsqrt(
        u_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6
    ).to(torch.bfloat16)

    vec_b = h_kv * head_dim * 2
    page_bytes = page_size * vec_b
    kv_pool = torch.zeros(n_pages * page_bytes, dtype=torch.uint8)
    for t in range(seq_len):
        pg = t // page_size
        sl = t % page_size
        off = pg * page_bytes + sl * vec_b
        kv_pool[off : off + vec_b] = (
            u_bf16[t].contiguous().view(torch.uint8).reshape(-1)
        )

    page_codecs = torch.full((n_pages,), int(StorageCodec.BF16), dtype=torch.int32)
    page_offsets = torch.tensor([0, page_bytes], dtype=torch.int64)
    block_table = torch.tensor([[0, 1]], dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    q = torch.randn(1, h_q * head_dim, dtype=torch.bfloat16)
    scale = head_dim**-0.5

    # 1. IDENTICAL mode matches legacy _mesh_paged_mixed_attention bit-for-bit
    out_id = paged_mixed_attention_dual_view_ref(
        q,
        kv_pool,
        page_codecs,
        page_offsets,
        block_table,
        seq_lens,
        h_q=h_q,
        h_kv=h_kv,
        head_dim=head_dim,
        scale=scale,
        kv_view_spec=KVViewSpec(mode=KVViewMode.IDENTICAL),
    )
    out_legacy = _mesh_paged_mixed_attention(
        q,
        None,
        kv_pool,
        page_codecs,
        page_offsets,
        block_table,
        seq_lens,
        None,
        None,
        None,
        None,
        h_q,
        h_kv,
        head_dim,
        0,
        0,
        0,
        scale,
        1,
        True,
    )
    assert torch.equal(out_id, out_legacy)

    # 2. Gemma-4 SHARED_PAYLOAD_DUAL_VIEW: V = U, K = RoPE(RMSNorm(U, k_norm_w))
    k_norm_w = torch.linspace(0.5, 2.0, head_dim, dtype=torch.float32)
    pos = torch.arange(seq_len, dtype=torch.float32)
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)

    dual_spec = KVViewSpec(
        mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW,
        k_norm_eps=1e-6,
        has_k_norm=True,
        has_k_rope=True,
    )
    out_dual = paged_mixed_attention_dual_view_ref(
        q,
        kv_pool,
        page_codecs,
        page_offsets,
        block_table,
        seq_lens,
        h_q=h_q,
        h_kv=h_kv,
        head_dim=head_dim,
        scale=scale,
        kv_view_spec=dual_spec,
        k_norm_weight=k_norm_w,
        rope_cos=cos,
        rope_sin=sin,
    )

    # Direct analytical PyTorch Gemma-4 reference
    u_f = u_bf16.float().permute(1, 0, 2)  # [h_kv, T, D]
    k_normed = (
        u_f
        * torch.rsqrt(u_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        * k_norm_w.view(1, 1, -1)
    )
    k1, k2 = k_normed[..., : head_dim // 2], k_normed[..., head_dim // 2 :]
    k_rot = torch.cat(
        (
            k1 * cos.unsqueeze(0) - k2 * sin.unsqueeze(0),
            k2 * cos.unsqueeze(0) + k1 * sin.unsqueeze(0),
        ),
        dim=-1,
    )
    k_rep = k_rot.repeat_interleave(h_q // h_kv, dim=0)
    v_rep = u_f.repeat_interleave(h_q // h_kv, dim=0)
    scores = torch.einsum("hd,htd->ht", q.reshape(h_q, head_dim).float(), k_rep) * scale
    expected = (
        torch.einsum("ht,htd->hd", torch.softmax(scores, dim=-1), v_rep)
        .reshape(1, h_q * head_dim)
        .to(torch.bfloat16)
    )

    assert torch.allclose(out_dual.float(), expected.float(), atol=1e-3, rtol=1e-3)
    # And dual-view MUST differ from identical K==V!
    assert (out_dual.float() - out_id.float()).abs().max().item() > 0.05

    # Invalid dual-view spec (no K-only transform) fails closed
    with pytest.raises(NoFeasiblePlanError):
        KVViewSpec(
            mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW, has_k_norm=False, has_k_rope=False
        ).validate()
