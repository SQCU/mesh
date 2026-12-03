# SPDX-License-Identifier: Apache-2.0
"""Unit tests for algebraic hardware tile geometry and SM120 Pareto registry."""

from __future__ import annotations

from pathlib import Path

import pytest
from mesh_compiler.codec_registry import KernelScope as CanonicalKernelScope
from mesh_compiler.sm120_pareto_registry import (
    MID_CODEC_TO_KERNEL_NAME,
    SM120_KERNEL_REGISTRY,
    BlockSplitPlan,
    DataDomain,
    FunctionContext,
    KernelScope,
    KernelSpec,
    compile_dispatch_table,
    prune_dominated,
    select_attn_backend,
    select_function_kernel,
    select_linear_backend,
    select_pareto_backend,
    solve_block_split_partition,
    validate_block_split_mid_alignment,
)
from mesh_compiler.tile_algebra import (
    AS5_METAL4_TILE_ALGEBRA,
    MESH_TILE_QUANTUM,
    ROPE_LAYOUT_CONTIGUOUS_NEOX,
    ROPE_LAYOUT_INTERLEAVED,
    ROPE_LAYOUT_PROPORTIONAL_NEOX,
    ROPE_LAYOUT_TO_CODE,
    SM120_TILE_ALGEBRA,
    FractionalRoPEGeometry,
    HardwareTileAlgebra,
    emit_tile_algebra_c_header,
    fractional_rope_geometry,
    is_tile_multiple,
    keqv_bs46_slot_bytes,
    keqv_had6_slot_bytes,
    kv_half_bytes,
    kv_half_data_bytes,
    kv_half_scale_bytes,
    kv_slot_bytes,
    normalize_rope_layout,
    require_tile_multiple,
    sw_had_slot_bytes,
)

TILE_SWEEP = (64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 1024)
INVALID_DIMS = (48, 96, 100, 0, -64)
HEADER_PATH = Path(__file__).resolve().parents[2] / "rdma" / "mesh_tile_algebra.h"


def test_hardware_tile_algebra_constants() -> None:
    assert MESH_TILE_QUANTUM == 64
    assert isinstance(SM120_TILE_ALGEBRA, HardwareTileAlgebra)
    assert isinstance(AS5_METAL4_TILE_ALGEBRA, HardwareTileAlgebra)
    assert SM120_TILE_ALGEBRA.warp_size == 32
    assert SM120_TILE_ALGEBRA.fwht_quantum == 64
    assert SM120_TILE_ALGEBRA.cacheline_bytes == 128
    assert SM120_TILE_ALGEBRA.max_grid_y == 65535
    assert (
        SM120_TILE_ALGEBRA.mma_k_bf16,
        SM120_TILE_ALGEBRA.mma_k_fp8,
        SM120_TILE_ALGEBRA.mma_k_nvfp4,
    ) == (16, 32, 64)
    assert AS5_METAL4_TILE_ALGEBRA.warp_size == 32
    assert AS5_METAL4_TILE_ALGEBRA.fwht_quantum == 64
    assert AS5_METAL4_TILE_ALGEBRA.cacheline_bytes == 128
    assert AS5_METAL4_TILE_ALGEBRA.max_grid_y == 0xFFFFFFFF
    assert (
        AS5_METAL4_TILE_ALGEBRA.mma_m,
        AS5_METAL4_TILE_ALGEBRA.mma_n,
        AS5_METAL4_TILE_ALGEBRA.mma_k_bf16,
    ) == (8, 8, 8)


@pytest.mark.parametrize("dim", TILE_SWEEP)
def test_tile_algebra_sweep(dim: int) -> None:
    n_blocks = dim // MESH_TILE_QUANTUM
    assert is_tile_multiple(dim)
    assert require_tile_multiple(dim) == n_blocks

    assert kv_half_data_bytes(dim, 4) == 32 * n_blocks
    assert kv_half_data_bytes(dim, 6) == 48 * n_blocks
    assert kv_half_data_bytes(dim, 8) == 64 * n_blocks
    assert kv_half_data_bytes(dim, 16) == 128 * n_blocks
    assert kv_half_scale_bytes(dim) == 2 * n_blocks

    assert kv_half_bytes(dim, 4) == 34 * n_blocks
    assert kv_half_bytes(dim, 6) == 50 * n_blocks
    assert kv_half_bytes(dim, 8) == 66 * n_blocks
    assert kv_half_bytes(dim, 16) == 130 * n_blocks

    assert sw_had_slot_bytes(dim, 4, 4) == 68 * n_blocks
    assert sw_had_slot_bytes(dim, 6, 4) == 84 * n_blocks
    assert sw_had_slot_bytes(dim, 6, 6) == 100 * n_blocks
    assert keqv_had6_slot_bytes(dim) == 50 * n_blocks
    assert keqv_bs46_slot_bytes(dim, 0) == 34 * n_blocks
    assert keqv_bs46_slot_bytes(dim, dim) == 50 * n_blocks
    assert keqv_bs46_slot_bytes(
        dim, MESH_TILE_QUANTUM, rope_layout=ROPE_LAYOUT_CONTIGUOUS_NEOX
    ) == 50 + 34 * (n_blocks - 1)
    expected_prop_64 = 50 if n_blocks == 1 else (100 + 34 * (n_blocks - 2))
    assert (
        keqv_bs46_slot_bytes(
            dim, MESH_TILE_QUANTUM, rope_layout=ROPE_LAYOUT_PROPORTIONAL_NEOX
        )
        == expected_prop_64
    )

    assert kv_slot_bytes("sw_had4", dim) == 68 * n_blocks
    assert kv_slot_bytes("sw_had4_v1", dim) == 68 * n_blocks
    assert kv_slot_bytes("sw_k6v4", dim) == 84 * n_blocks
    assert kv_slot_bytes("sw_k6v4_v1", dim) == 84 * n_blocks
    assert kv_slot_bytes("sw_had6", dim) == 100 * n_blocks
    assert kv_slot_bytes("sw_had6_v1", dim) == 100 * n_blocks
    assert kv_slot_bytes("keqv_had6", dim) == 50 * n_blocks
    assert kv_slot_bytes("keqv_had6_v1", dim) == 50 * n_blocks
    assert kv_slot_bytes("keqv_kalomaze", dim) == 33 * n_blocks
    assert kv_slot_bytes("keqv_kalomaze_v1", dim) == 33 * n_blocks
    assert kv_slot_bytes("keqv_fp8", dim) == dim
    assert kv_slot_bytes("keqv_bf16", dim) == 2 * dim
    assert kv_slot_bytes("fp8", dim) == 2 * dim
    assert kv_slot_bytes("bf16", dim) == 4 * dim

    expected_rot = (
        dim // 4 if (dim // 4) % MESH_TILE_QUANTUM == 0 else MESH_TILE_QUANTUM
    )
    assert kv_slot_bytes("keqv_bs46", dim) == keqv_bs46_slot_bytes(dim, expected_rot)
    assert kv_slot_bytes("keqv_bs46_v1", dim) == keqv_bs46_slot_bytes(dim, expected_rot)


def test_tile_algebra_bit_exact_gemma4_anchors() -> None:
    assert kv_half_bytes(256, 4) == 136
    assert kv_half_bytes(256, 6) == 200
    assert sw_had_slot_bytes(256, 4, 4) == 272
    assert sw_had_slot_bytes(256, 6, 4) == 336
    assert sw_had_slot_bytes(256, 6, 6) == 400
    assert keqv_had6_slot_bytes(512) == 400
    assert keqv_bs46_slot_bytes(512, 128) == 304
    assert kv_slot_bytes("keqv_bs46", 512) == 304
    assert kv_slot_bytes("keqv_kalomaze", 512) == 264


@pytest.mark.parametrize("bad_dim", INVALID_DIMS)
def test_tile_algebra_fail_closed_non_multiples(bad_dim: int) -> None:
    assert not is_tile_multiple(bad_dim)
    with pytest.raises(ValueError):
        require_tile_multiple(bad_dim)
    with pytest.raises(ValueError):
        kv_half_data_bytes(bad_dim, 6)
    with pytest.raises(ValueError):
        kv_half_scale_bytes(bad_dim)
    with pytest.raises(ValueError):
        kv_half_bytes(bad_dim, 4)
    with pytest.raises(ValueError):
        sw_had_slot_bytes(bad_dim, 4, 4)
    with pytest.raises(ValueError):
        keqv_had6_slot_bytes(bad_dim)
    with pytest.raises(ValueError):
        keqv_bs46_slot_bytes(bad_dim, 64)
    with pytest.raises(ValueError):
        kv_slot_bytes("keqv_had6", bad_dim)


def test_tile_algebra_fail_closed_invalid_args() -> None:
    with pytest.raises(ValueError):
        kv_half_data_bytes(256, 5)
    with pytest.raises(ValueError):
        keqv_bs46_slot_bytes(512, -64)
    with pytest.raises(ValueError):
        keqv_bs46_slot_bytes(512, 576)
    with pytest.raises(ValueError):
        keqv_bs46_slot_bytes(512, 95)
    with pytest.raises(ValueError):
        keqv_bs46_slot_bytes(512, 64, rope_layout="unknown_layout")
    with pytest.raises(ValueError):
        kv_slot_bytes("unknown_codec", 256)
    with pytest.raises(ValueError):
        require_tile_multiple(64, quantum=0)


def test_c_header_matches_generator_verbatim() -> None:
    generated = emit_tile_algebra_c_header()
    assert HEADER_PATH.exists()
    assert HEADER_PATH.read_text(encoding="utf-8") == generated
    for symbol in (
        "#pragma once",
        "MESH_TILE_QUANTUM 64",
        "MESH_ROPE_PROPORTIONAL_NEOX 0",
        "MESH_ROPE_CONTIGUOUS_NEOX 1",
        "MESH_ROPE_INTERLEAVED 2",
        "MESH_SM120_MMA_M",
        "MESH_SM120_MMA_N",
        "MESH_SM120_MMA_K_BF16",
        "MESH_SM120_MMA_K_FP8",
        "MESH_SM120_MMA_K_NVFP4",
        "MESH_AS5_MMA_M",
        "MESH_AS5_MMA_N",
        "MESH_AS5_MMA_K",
        "mesh_is_tile_multiple",
        "mesh_popcount64",
        "mesh_kv_half_data_bytes",
        "mesh_kv_half_scale_bytes",
        "mesh_kv_half_bytes",
        "mesh_sw_had_slot_bytes",
        "mesh_keqv_had6_slot_bytes",
        "mesh_rope_block_mask",
        "mesh_keqv_bs46_slot_bytes_ex",
        "mesh_keqv_bs46_slot_bytes",
        "mesh_is_rotary_dim",
    ):
        assert symbol in generated


def test_sm120_pareto_registry_core_api() -> None:
    assert KernelScope is CanonicalKernelScope
    scopes_present = {spec.scope for spec in SM120_KERNEL_REGISTRY}
    assert scopes_present == set(KernelScope)
    assert all(isinstance(spec, KernelSpec) for spec in SM120_KERNEL_REGISTRY)

    # Strict domination pruning drops legacy cutlass_80 BF16 in favor of cuBLAS BF16.
    linear_specs = [
        s for s in SM120_KERNEL_REGISTRY if s.scope == KernelScope.LINEAR_GEMM
    ]
    hull = prune_dominated(linear_specs, lambda s: s.linear_time_us(256, 4096, 2816))
    hull_names = {s.name for s in hull}
    assert "cutlass_80_bf16_legacy" not in hull_names
    assert "cublas_bf16" in hull_names

    # Linear dispatch table across M buckets.
    table = compile_dispatch_table(n=4096, k=2816, m_buckets=(1, 16, 256, 2048))
    assert set(table) == {1, 16, 256, 2048}
    for m, (name, latency_us) in table.items():
        spec, exact_us = select_linear_backend(m, 4096, 2816)
        assert name == spec.name
        assert latency_us == round(exact_us, 2)
        assert latency_us > 0.0


def test_sm120_pareto_attention_algebraic_head_dims() -> None:
    # Arbitrary tile-multiple head dims work algebraically without a whitelist.
    for head_dim in (64, 192, 384, 512, 768):
        spec, t_us = select_attn_backend(
            KernelScope.ATTN_GLOBAL,
            bs=4,
            q_len=1,
            kv_len=4096,
            n_q=16,
            n_kv=2,
            head_dim=head_dim,
        )
        assert spec.scope == KernelScope.ATTN_GLOBAL
        assert t_us > 0.0

    # b12x_fp8 applies at head_dim <= 256; wider tile multiples fall through to triton.
    sw_256, _ = select_attn_backend(
        KernelScope.ATTN_SLIDING, 4, 1, 1024, 16, 2, head_dim=256
    )
    assert sw_256.name == "b12x_fp8"
    sw_384, _ = select_attn_backend(
        KernelScope.ATTN_SLIDING, 4, 1, 1024, 16, 2, head_dim=384
    )
    assert sw_384.name == "triton_unified_fp8"

    # Non-tile-multiple head_dim fails closed.
    with pytest.raises(ValueError):
        select_attn_backend(KernelScope.ATTN_GLOBAL, 1, 1, 512, 16, 2, head_dim=96)


def test_sm120_pareto_block_split_and_function_selector() -> None:
    assert validate_block_split_mid_alignment("fp8") == 16
    assert validate_block_split_mid_alignment("fp8_a16") == 16
    for wcodec in (
        "had_int4_pk",
        "sel2_had_int4_pk",
        "had_int6_pk",
        "had_int8",
        "nvfp4_2term",
        "lut_27b",
    ):
        assert wcodec in MID_CODEC_TO_KERNEL_NAME
        assert validate_block_split_mid_alignment(wcodec) == 64
        with pytest.raises(ValueError):
            validate_block_split_mid_alignment(wcodec, 16)

    plan = solve_block_split_partition(m=64, n=4096, k_total=2816, min_snr_db=28.0)
    assert isinstance(plan, BlockSplitPlan)
    assert plan.k_fp4 + plan.k_fp8 + plan.k_hp == 2816
    assert plan.k_fp4 % 64 == 0
    assert plan.k_fp8 % 16 == 0
    assert plan.predicted_snr_db >= 28.0

    ctx = FunctionContext(
        scope=KernelScope.LINEAR_GEMM,
        m=128,
        n=4096,
        k=2816,
        async_slack_us=15.0,
        upstream_domain=DataDomain.HAD64_INT6_PK,
    )
    d1 = select_function_kernel(ctx)
    d2 = select_pareto_backend(ctx)
    assert d1 == d2
    assert d1.use_parallel_stream is True
    assert d1.skip_fwd_fwht is True


def test_pass_tile_algebraify_propagates_and_cancels_zero_pad_across_targets() -> None:
    """PassTileAlgebraify handles arbitrary unaligned matmuls on AS5 and SM120."""
    from mesh_compiler.numerics_ir import (
        MG_BUF_ARENA,
        MG_BUF_STATE,
        MG_BUF_WEIGHT,
        MG_DTYPE_BF16,
        MG_EW_SILU,
        MG_OP_ELEMENTWISE,
        MG_OP_LINEAR,
        MG_OP_RMS_NORM,
        IRNode,
        IRValue,
        MeshIRGraph,
        PassTileAlgebraify,
        run_numerics_ir_pipeline,
    )

    for algebra in (AS5_METAL4_TILE_ALGEBRA, SM120_TILE_ALGEBRA):
        # Unaligned MLP: Linear(96 -> 100) -> SiLU -> Linear(100 -> 96) -> RMSNorm
        # Both AS5 (tile_n=8) and SM120 (tile_n=8, tile_k=16) pad 100 -> 104 (pad_n=4).
        # k_down=100 aligns cleanly with AS5 tile_k=8 (104) & SM120 tile_k=16 (112).
        n_mid = 100
        vals = {
            "x": IRValue("x", (4, 96), MG_DTYPE_BF16, 4 * 96 * 2, MG_BUF_STATE, True),
            "w1": IRValue(
                "w1", (n_mid, 96), MG_DTYPE_BF16, n_mid * 96 * 2, MG_BUF_WEIGHT, True
            ),
            "h1": IRValue(
                "h1", (4, n_mid), MG_DTYPE_BF16, 4 * n_mid * 2, MG_BUF_ARENA, False
            ),
            "h_act": IRValue(
                "h_act", (4, n_mid), MG_DTYPE_BF16, 4 * n_mid * 2, MG_BUF_ARENA, False
            ),
            "w2": IRValue(
                "w2", (96, n_mid), MG_DTYPE_BF16, 96 * n_mid * 2, MG_BUF_WEIGHT, True
            ),
            "h2": IRValue(
                "h2", (4, 96), MG_DTYPE_BF16, 4 * 96 * 2, MG_BUF_ARENA, False
            ),
            "nw": IRValue("nw", (96,), MG_DTYPE_BF16, 96 * 2, MG_BUF_WEIGHT, True),
            "y": IRValue("y", (4, 96), MG_DTYPE_BF16, 4 * 96 * 2, MG_BUF_STATE, True),
        }
        nodes = [
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w1"], ["h1"]),
            IRNode(
                MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["h1"], ["h_act"], u=[0, MG_EW_SILU]
            ),
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["h_act", "w2"], ["h2"]),
            IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["h2", "nw"], ["y"]),
        ]
        g = MeshIRGraph(nodes=nodes, values=vals)
        n_fact = PassTileAlgebraify(algebra).run(g)
        assert n_fact == 2
        f1 = g.nodes[0].attrs["tile_factorization"]
        f2 = g.nodes[2].attrs["tile_factorization"]
        assert f1["target"] == algebra.target
        assert f1["pad_n"] == 4 and f1["n_aligned"] == 104
        assert f1["tile_k"] == algebra.mma_k_bf16
        assert f2["k_valid"] == 100 and f2["tile_k"] == algebra.mma_k_bf16
        assert g.nodes[1].attrs["tile_pad_propagated"] == {
            "valid_extent": 100,
            "aligned_extent": 104,
        }
        if algebra is AS5_METAL4_TILE_ALGEBRA:
            assert g.nodes[2].attrs.get("tile_pad_slice_cancelled") is True
            assert g.nodes[2].attrs["tile_pad_bisim_witness"]["eps_kl"] == 0.0
        assert any("PassTileAlgebraify" in entry for entry in g.pass_log)

    # Also verify non-zero-preserving RMSNorm boundary receives tile_valid_extent!
    vals2 = {
        "x": IRValue("x", (2, 64), MG_DTYPE_BF16, 2 * 64 * 2, MG_BUF_STATE, True),
        "w": IRValue("w", (70, 64), MG_DTYPE_BF16, 70 * 64 * 2, MG_BUF_WEIGHT, True),
        "h": IRValue("h", (2, 70), MG_DTYPE_BF16, 2 * 70 * 2, MG_BUF_ARENA, False),
        "nw": IRValue("nw", (70,), MG_DTYPE_BF16, 70 * 2, MG_BUF_WEIGHT, True),
        "y": IRValue("y", (2, 70), MG_DTYPE_BF16, 2 * 70 * 2, MG_BUF_STATE, True),
    }
    g2 = MeshIRGraph(
        nodes=[
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w"], ["h"]),
            IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["h", "nw"], ["y"]),
        ],
        values=vals2,
    )
    run_numerics_ir_pipeline(g2, enable_transient_heap=False)
    assert g2.nodes[0].attrs["tile_factorization"]["pad_n"] == 2
    assert g2.nodes[1].attrs["tile_valid_extent"] == 70
    assert g2.nodes[1].attrs["tile_aligned_extent"] == 72


def test_pytorch_fx_to_as5_metal_and_aot_lift_run_tile_algebraify() -> None:
    """PyTorch -> FX -> AS5 Metal 4 AND AOT ClusterPlan lift both run tile algebra."""
    import torch
    from mesh_compiler.fx_metal import lower_fx_to_mesh_ir
    from mesh_compiler.placement_ir import DeviceMesh
    from mesh_compiler.vram_capacity import ModelWeightSpec, WorkloadRegime
    from mesh_compiler.whole_model_lift import compile_and_lift_model
    from torch import nn

    class _UnalignedMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(64, 100, bias=False)
            self.fc2 = nn.Linear(100, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.nn.functional.silu(self.fc1(x)))

    mod = _UnalignedMLP().to(torch.bfloat16).eval()
    ep = torch.export.export(mod, (torch.randn(2, 64, dtype=torch.bfloat16),))
    ir_g = lower_fx_to_mesh_ir(ep, hardware="m5_ultra")
    assert any("PassTileAlgebraify(target=as5_metal4" in p for p in ir_g.pass_log)
    fact_nodes = [n for n in ir_g.nodes if "tile_factorization" in n.attrs]
    assert len(fact_nodes) >= 2
    assert any(n.attrs["tile_factorization"]["pad_n"] == 4 for n in fact_nodes)

    # Whole-model AOT lift emits tile_algebra on ClusterPlan bundles.
    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    spec = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    lifted = compile_and_lift_model(
        spec,
        mesh,
        (WorkloadRegime("decode", ctx_len=4096, batch_seqs=1),),
    )
    bundle = lifted.to_bundle_dict()
    assert bundle["tile_algebra"]["target"] == "sm120_rtx5090"
    assert bundle["tile_algebra"]["quantum"] == 64
    assert all(s["tile_algebra"]["factorized_nodes"] >= 1 for s in bundle["strata"])


def test_fractional_rope_geometry_all_layouts_subquantum_and_keqv_plan() -> None:
    """Fractional RoPE works across all 3 layouts, sub-quantum dims, and Entry-B."""
    from mesh_compiler.codec_registry import NoFeasiblePlanError
    from mesh_compiler.sm120_keqv_attn_sass import build_keqv_had6_compiled_plan

    assert ROPE_LAYOUT_TO_CODE == {
        ROPE_LAYOUT_PROPORTIONAL_NEOX: 0,
        ROPE_LAYOUT_CONTIGUOUS_NEOX: 1,
        ROPE_LAYOUT_INTERLEAVED: 2,
    }
    assert normalize_rope_layout(None) == ROPE_LAYOUT_PROPORTIONAL_NEOX
    assert normalize_rope_layout(0) == ROPE_LAYOUT_PROPORTIONAL_NEOX
    assert normalize_rope_layout(1) == ROPE_LAYOUT_CONTIGUOUS_NEOX
    assert normalize_rope_layout(2) == ROPE_LAYOUT_INTERLEAVED
    assert normalize_rope_layout("contiguous-neox") == ROPE_LAYOUT_CONTIGUOUS_NEOX
    assert normalize_rope_layout("interleaved") == ROPE_LAYOUT_INTERLEAVED
    for bad in ("bad_layout", 3, -1, True):
        with pytest.raises(ValueError):
            normalize_rope_layout(bad)

    # Gemma-4 anchor: (512, 128, proportional_neox) -> blocks {0, 4} -> 304 B
    g_gemma = fractional_rope_geometry(512, 128, ROPE_LAYOUT_PROPORTIONAL_NEOX)
    assert isinstance(g_gemma, FractionalRoPEGeometry)
    assert g_gemma.n_blocks == 8
    assert g_gemma.rotary_block_mask == 0x11
    assert g_gemma.rotary_block_indices == (0, 4)
    assert g_gemma.nope_block_indices == (1, 2, 3, 5, 6, 7)
    assert g_gemma.n_rotary_blocks == 2
    assert g_gemma.n_nope_blocks == 6
    assert g_gemma.keqv_bs46_bytes == 304
    assert g_gemma.keqv_had6_bytes == 400
    assert g_gemma.rope_layout_code == 0

    # Sub-quantum fractional RoPE: rotary_dim=32 on head_dim=128 across all 3 layouts.
    g_prop_32 = fractional_rope_geometry(128, 32, ROPE_LAYOUT_PROPORTIONAL_NEOX)
    assert g_prop_32.rotary_block_mask == 0b11
    assert g_prop_32.rotary_block_indices == (0, 1)
    assert g_prop_32.keqv_bs46_bytes == 100
    assert (
        kv_slot_bytes(
            "keqv_bs46_v1",
            128,
            rotary_dim=32,
            rope_layout=ROPE_LAYOUT_PROPORTIONAL_NEOX,
        )
        == 100
    )

    for cont_layout in (ROPE_LAYOUT_CONTIGUOUS_NEOX, ROPE_LAYOUT_INTERLEAVED):
        g_sub = fractional_rope_geometry(128, 32, cont_layout)
        assert g_sub.rotary_block_mask == 0b01
        assert g_sub.rotary_block_indices == (0,)
        assert g_sub.nope_block_indices == (1,)
        assert g_sub.keqv_bs46_bytes == 84
        assert (
            kv_slot_bytes("keqv_bs46_v1", 128, rotary_dim=32, rope_layout=cont_layout)
            == 84
        )

    # NoPE (rotary_dim=0) & full RoPE (rotary_dim=head_dim)
    g_nope = fractional_rope_geometry(512, 0, ROPE_LAYOUT_PROPORTIONAL_NEOX)
    assert g_nope.rotary_block_mask == 0
    assert g_nope.n_rotary_blocks == 0
    assert g_nope.keqv_bs46_bytes == 34 * 8

    g_full = fractional_rope_geometry(512, 512, ROPE_LAYOUT_PROPORTIONAL_NEOX)
    assert g_full.rotary_block_mask == 0xFF
    assert g_full.n_rotary_blocks == 8
    assert g_full.keqv_bs46_bytes == 50 * 8

    # Exact dim-interval consistency across all 3 layouts and sub-quantum dims.
    for head_dim in (64, 128, 256, 512):
        for rotary_dim in (0, 16, 32, 64, 96, 128, head_dim):
            if rotary_dim > head_dim:
                continue
            for layout in (
                ROPE_LAYOUT_PROPORTIONAL_NEOX,
                ROPE_LAYOUT_CONTIGUOUS_NEOX,
                ROPE_LAYOUT_INTERLEAVED,
            ):
                geom = fractional_rope_geometry(head_dim, rotary_dim, layout)
                expected_blocks = {
                    d // MESH_TILE_QUANTUM
                    for d in range(head_dim)
                    if geom.is_rotary_dim(d)
                }
                assert set(geom.rotary_block_indices) == expected_blocks
                expected_mask = sum(1 << b for b in expected_blocks)
                assert geom.rotary_block_mask == expected_mask

    # Entry-B CompiledOpPlan bindings for legacy 512 vs fractional/general head_dims.
    legacy_had6 = build_keqv_had6_compiled_plan(
        16, 2, head_dim=512, codec_id="keqv_had6_v1"
    )
    assert legacy_had6.ir_graph.nodes[0].attrs["kernel_symbol"] == (
        "sm120_keqv_had6_paged_attn_amortized"
    )
    assert legacy_had6.ir_graph.nodes[0].attrs["slot_bytes"] == 400
    assert legacy_had6.ir_graph.values["rope_cos_sin"].shape == (1, 128)

    legacy_bs46 = build_keqv_had6_compiled_plan(
        16, 2, head_dim=512, codec_id="keqv_bs46_v1"
    )
    assert legacy_bs46.ir_graph.nodes[0].attrs["kernel_symbol"] == (
        "sm120_keqv_bs46_paged_attn_split"
    )
    assert legacy_bs46.ir_graph.nodes[0].attrs["slot_bytes"] == 304

    frac_bs46 = build_keqv_had6_compiled_plan(
        16,
        2,
        head_dim=128,
        rotary_dim=32,
        rope_layout=ROPE_LAYOUT_CONTIGUOUS_NEOX,
        codec_id="keqv_bs46_v1",
    )
    frac_bs46.verify()
    assert frac_bs46.ir_graph.nodes[0].attrs["kernel_symbol"] == (
        "sm120_keqv_bs46_paged_attn_hd"
    )
    assert frac_bs46.ir_graph.nodes[0].attrs["slot_bytes"] == 84
    assert frac_bs46.ir_graph.nodes[0].attrs["rotary_dim"] == 32
    assert (
        frac_bs46.ir_graph.nodes[0].attrs["rope_layout"] == ROPE_LAYOUT_CONTIGUOUS_NEOX
    )
    assert frac_bs46.ir_graph.values["rope_cos_sin"].shape == (1, 32)
    assert frac_bs46.ir_graph.values["kv_cache"].shape == (1, 2, 1, 84)

    frac_had6 = build_keqv_had6_compiled_plan(
        16,
        2,
        head_dim=256,
        rotary_dim=0,
        rope_layout=ROPE_LAYOUT_INTERLEAVED,
        codec_id="keqv_had6_v1",
    )
    frac_had6.verify()
    assert frac_had6.ir_graph.nodes[0].attrs["kernel_symbol"] == (
        "sm120_keqv_had6_paged_attn_hd"
    )
    assert frac_had6.ir_graph.nodes[0].attrs["slot_bytes"] == 200
    assert frac_had6.ir_graph.values["rope_cos_sin"].shape == (1, 0)

    with pytest.raises(NoFeasiblePlanError):
        build_keqv_had6_compiled_plan(16, 2, head_dim=128, rotary_dim=31)


def test_fx_metal_tile_codegen_consumption_and_pad_elision() -> None:
    """Metal backend elides pads, reserves aligned bytes, and masks boundary norms."""
    import ctypes as C

    import torch
    from mesh_compiler.fx_metal import (
        MeshGraphOpStruct,
        _emit_compiled_metal_from_ir,
        lower_fx_to_mesh_ir,
    )
    from mesh_compiler.numerics_ir import MG_OP_RMS_NORM
    from torch import nn

    class _StubMetalLib:
        def __init__(self) -> None:
            self.next_bid = 1
            self.buffers: list[tuple[int, int, int, int]] = []
            self.ops: list[
                tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]
            ] = []
            self.pt_bytes = 0

        def mesh_graph_add_buffer(
            self, _h, nbytes: int, kind: int, _ptr, parent_bid: int, off: int
        ) -> int:
            bid = self.next_bid
            self.next_bid += 1
            self.buffers.append((bid, int(nbytes), int(kind), int(off)))
            return bid

        def mesh_graph_set_page_table_pool(
            self, _h, total_pages: int, page_bytes: int, _use_mesh0: int
        ) -> int:
            self.pt_bytes = int(total_pages) * int(page_bytes)
            return self.mesh_graph_add_buffer(_h, self.pt_bytes, 0, None, -1, 0)

        def mesh_graph_page_table_bytes(self, _h) -> int:
            return self.pt_bytes

        def mesh_graph_add_op(self, _h, st_ptr) -> int:
            st = C.cast(st_ptr, C.POINTER(MeshGraphOpStruct)).contents
            self.ops.append(
                (
                    int(st.kind),
                    tuple(int(st.in_buf[i]) for i in range(4)),
                    tuple(int(st.out_buf[i]) for i in range(2)),
                    tuple(int(st.u[i]) for i in range(4)),
                )
            )
            return 0

        def mesh_graph_compile(self, _h) -> int:
            return 0

        def mesh_graph_crossing_pages(self, _h, raw_ptr) -> int:
            return 0

        def mesh_graph_secondary_scratch_bytes(self, _h) -> int:
            return 0

        def mesh_graph_destroy(self, _h) -> None:
            return None

    class _PaddedMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(64, 100, bias=False)
            self.fc2 = nn.Linear(104, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x)
            h_pad = torch.nn.functional.pad(h, (0, 4))
            return self.fc2(h_pad)

    mod = _PaddedMLP().to(torch.bfloat16).eval()
    ep = torch.export.export(mod, (torch.randn(2, 64, dtype=torch.bfloat16),))
    ir_g = lower_fx_to_mesh_ir(ep, hardware="m5_ultra")

    assert "tile_value_extents" in ir_g.metadata
    stats = ir_g.metadata["tile_algebra_stats"]
    assert stats["annotated_matmuls"] == 2
    assert stats["cancelled_pad_slices"] >= 1
    assert stats["elidable_slice_pads"] >= 1
    elidable_nodes = [n for n in ir_g.nodes if n.attrs.get("tile_elidable_slice_pad")]
    assert len(elidable_nodes) == 1

    # Assign persistent input buf_ids as _lower_fx_to_ir_internal does when lib is live.
    stub = _StubMetalLib()
    for nm, tv in ir_g.values.items():
        if tv.is_persistent and tv.buf_id < 0:
            tv.buf_id = stub.mesh_graph_add_buffer(1, tv.nbytes, 0, None, -1, 0)
    out_nm = ir_g.nodes[-1].outputs[0]
    assert out_nm is not None

    ops_before = len(ir_g.nodes)
    compiled = _emit_compiled_metal_from_ir(
        stub,
        handle=1,
        ir_graph=ir_g,
        output_specs=[(out_nm, out_nm, torch.bfloat16)],
        alias_map={},
        state_meta={},
        kept_weights=[],
        weight_bytes=0,
        fx_node_count=5,
        horiz_packed_meta={},
    )
    report = ir_g.metadata["metal_tile_codegen_report"]
    assert len(report["elided_ops"]) == 1
    assert len(stub.ops) == ops_before - 1
    assert compiled.stats.fused_ops == ops_before - 1
    assert len(report["aligned_buffers"]) >= 1
    for ab in report["aligned_buffers"].values():
        assert ab["valid_extent"] == 100
        assert ab["aligned_extent"] == 104
        assert ab["aligned_nbytes"] == 2 * 104 * 2

    # Boundary test: Linear(64 -> 70) -> RMSNorm(70) emits valid_dim=70 in st.u[1].
    class _UnalignedNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(64, 70, bias=False)
            self.norm = nn.RMSNorm(70, eps=1e-6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.norm(self.fc(x))

    mod_n = _UnalignedNorm().to(torch.bfloat16).eval()
    ep_n = torch.export.export(mod_n, (torch.randn(2, 64, dtype=torch.bfloat16),))
    ir_n = lower_fx_to_mesh_ir(ep_n, hardware="m5_ultra")
    norm_ir = next(n for n in ir_n.nodes if n.kind == MG_OP_RMS_NORM)
    assert norm_ir.attrs["tile_valid_extent"] == 70
    assert norm_ir.attrs["tile_aligned_extent"] == 72
    # Simulate padded u[1]=72 to verify _emit_compiled_metal_from_ir clamps to 70.
    norm_ir.u[1] = 72
    stub_n = _StubMetalLib()
    for nm, tv in ir_n.values.items():
        if tv.is_persistent and tv.buf_id < 0:
            tv.buf_id = stub_n.mesh_graph_add_buffer(1, tv.nbytes, 0, None, -1, 0)
    out_n = ir_n.nodes[-1].outputs[0]
    assert out_n is not None
    _emit_compiled_metal_from_ir(
        stub_n,
        handle=2,
        ir_graph=ir_n,
        output_specs=[(out_n, out_n, torch.bfloat16)],
        alias_map={},
        state_meta={},
        kept_weights=[],
        weight_bytes=0,
        fx_node_count=4,
        horiz_packed_meta={},
    )
    norm_emitted = next(op for op in stub_n.ops if op[0] == MG_OP_RMS_NORM)
    assert norm_emitted[3][1] == 70
    assert (
        ir_n.metadata["metal_tile_codegen_report"]["boundary_masks"][0]["valid_extent"]
        == 70
    )
    assert (
        ir_n.metadata["metal_tile_codegen_report"]["boundary_masks"][0][
            "aligned_extent"
        ]
        == 72
    )


def test_sm120_fx_cuda_sass_tile_consumption_and_unified_page_table() -> None:
    """SM120 pipeline propagates tile algebra and backs arena with page-table solver."""
    import torch
    from mesh_compiler.fx_cuda_sass import (
        SM120_OP_FUSED_ADD_RMS_NORM,
        SM120_OP_SKINNY_GEMV_BF16,
        LoweringTarget,
        SasserCompileConfig,
        UnsupportedSm120OpError,
        compile_fx_cuda_sass,
        lift_fx_to_mesh_ir,
        run_sm120_ir_pipeline,
    )
    from mesh_compiler.page_table_solver import UnifiedPageTablePlan
    from torch import fx

    if not hasattr(torch.ops, "mesh") or not hasattr(torch.ops.mesh, "rms_norm"):

        @torch.library.custom_op("mesh::rms_norm", mutates_args=())
        def _test_rms_norm(
            x_t: torch.Tensor, w_t: torch.Tensor, eps: float = 1e-6
        ) -> torch.Tensor:
            v = x_t.float().pow(2).mean(dim=-1, keepdim=True)
            return (x_t.float() * torch.rsqrt(v + eps) * w_t.float()).to(x_t.dtype)

        @_test_rms_norm.register_fake
        def _(x_t: torch.Tensor, w_t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
            return torch.empty_like(x_t)

    # Graph 1: Linear(64 -> 70) + res -> RMSNorm(70) (unaligned H=70 -> rejected)
    g1 = fx.Graph()
    x = g1.placeholder("x")
    x.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)
    w1 = g1.placeholder("w1")
    w1.meta["val"] = torch.empty((70, 64), dtype=torch.bfloat16)
    res = g1.placeholder("res")
    res.meta["val"] = torch.empty((2, 70), dtype=torch.bfloat16)
    nw = g1.placeholder("nw")
    nw.meta["val"] = torch.empty((70,), dtype=torch.bfloat16)
    h1 = g1.call_function(torch.ops.aten.linear.default, args=(x, w1))
    h1.meta["val"] = torch.empty((2, 70), dtype=torch.bfloat16)
    s1 = g1.call_function(torch.ops.aten.add.Tensor, args=(h1, res))
    s1.meta["val"] = torch.empty((2, 70), dtype=torch.bfloat16)
    y1 = g1.call_function(torch.ops.mesh.rms_norm.default, args=(s1, nw, 1e-6))
    y1.meta["val"] = torch.empty((2, 70), dtype=torch.bfloat16)
    g1.output(y1)

    cfg = SasserCompileConfig(require_sm120_device=False)
    ir_g1, _ = lift_fx_to_mesh_ir(g1)
    ir_g1, arena1 = run_sm120_ir_pipeline(ir_g1, cfg)

    fused_norm = next(n for n in ir_g1.nodes if n.kind == SM120_OP_FUSED_ADD_RMS_NORM)
    assert fused_norm.attrs["tile_valid_extent"] == 70
    assert fused_norm.attrs["tile_aligned_extent"] == 72
    assert fused_norm.attrs["lowering_target"] == LoweringTarget.REJECTED
    assert "rejection_reason" in fused_norm.attrs
    assert isinstance(arena1.page_table_plan, UnifiedPageTablePlan)
    assert h1.name in arena1.page_table_plan.entries
    # (2, 70) BF16 = 280 B -> padded to (2, 72) BF16 = 288 B in UnifiedPageTablePlan!
    assert arena1.page_table_plan.entries[h1.name].nbytes == 2 * 72 * 2
    assert arena1.workspace_plan is not None
    arena1.workspace_plan.validate(ir_g1)

    # Strict fail-closed compilation MUST raise UnsupportedSm120OpError (never fallback!)
    with pytest.raises(UnsupportedSm120OpError, match="rejected"):
        compile_fx_cuda_sass(fx.GraphModule(torch.nn.Module(), g1), cfg)

    # Graph 2: Aligned skinny GEMV (2, 128) -> (2, 128) via compile_fx_cuda_sass
    g2 = fx.Graph()
    xa = g2.placeholder("x")
    xa.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    wa = g2.placeholder("w")
    wa.meta["val"] = torch.empty((128, 128), dtype=torch.bfloat16)
    lin = g2.call_function(torch.ops.aten.linear.default, args=(xa, wa))
    lin.meta["val"] = torch.empty((2, 128), dtype=torch.bfloat16)
    g2.output(lin)
    gm2 = fx.GraphModule(torch.nn.Module(), g2)
    ir_g2, _ = lift_fx_to_mesh_ir(gm2.graph)
    ir_g2, _ = run_sm120_ir_pipeline(ir_g2, cfg)
    gemv_node = next(n for n in ir_g2.nodes if n.kind == SM120_OP_SKINNY_GEMV_BF16)
    assert "tile_factorization" in gemv_node.attrs
    assert gemv_node.attrs["lowering_target"] == LoweringTarget.SM120_LITERAL_SASS

    _, report = compile_fx_cuda_sass(gm2, cfg)
    assert report.tile_algebra_summary["target"] == "sm120_rtx5090"
    assert report.tile_algebra_summary["annotated_matmuls"] >= 1
    assert "regions" in report.collective_stream_summary


def test_pass_coalesce_collectives_and_schedule_streams_generic_diamonds() -> None:
    """Discover arbitrary EffectSpec-disjoint parallel diamonds and stream schedules."""
    import torch
    from mesh_compiler.codec_registry import ALG_C0_COMM, CollectiveEffect, EffectSpec
    from mesh_compiler.fx_cuda_sass import plan_and_mark_parallel_collectives
    from mesh_compiler.numerics_ir import (
        MG_BUF_ARENA,
        MG_BUF_STATE,
        MG_BUF_WEIGHT,
        MG_DTYPE_BF16,
        MG_EW_ADD,
        MG_EW_SILU,
        MG_OP_ALLREDUCE,
        MG_OP_ELEMENTWISE,
        MG_OP_LINEAR,
        IRNode,
        IRValue,
        MeshIRGraph,
        PassCoalesceCollectivesAndScheduleStreams,
    )
    from torch import fx

    tp_eff = CollectiveEffect(
        kind="allreduce",
        alg_class=ALG_C0_COMM,
        red_op=0,
        group_ranks=(0, 1),
        group_name="tp",
    )
    nb = 2 * 64 * 2
    vals = {
        "x": IRValue("x", (2, 64), MG_DTYPE_BF16, nb, MG_BUF_STATE, True),
        "w_a": IRValue(
            "w_a", (64, 64), MG_DTYPE_BF16, 64 * 64 * 2, MG_BUF_WEIGHT, True
        ),
        "a0": IRValue("a0", (2, 64), MG_DTYPE_BF16, nb, MG_BUF_ARENA, False),
        "a1": IRValue("a1", (2, 64), MG_DTYPE_BF16, nb, MG_BUF_ARENA, False),
        "b0": IRValue("b0", (2, 64), MG_DTYPE_BF16, nb, MG_BUF_ARENA, False),
        "b1": IRValue("b1", (2, 64), MG_DTYPE_BF16, nb, MG_BUF_ARENA, False),
        "j": IRValue("j", (2, 64), MG_DTYPE_BF16, nb, MG_BUF_ARENA, False),
        "tail": IRValue("tail", (2, 64), MG_DTYPE_BF16, nb, MG_BUF_STATE, True),
    }
    # Generic diamond: [Linear -> AR] || [SiLU -> AR] -> Add -> standalone AR
    nodes = [
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w_a"], ["a0"]),
        IRNode(
            MG_OP_ALLREDUCE,
            MG_DTYPE_BF16,
            ["a0"],
            ["a1"],
            effects=EffectSpec(reads=("a0",), writes=("a1",), collective=tp_eff),
        ),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["x"], ["b0"], u=[128, MG_EW_SILU]),
        IRNode(
            MG_OP_ALLREDUCE,
            MG_DTYPE_BF16,
            ["b0"],
            ["b1"],
            effects=EffectSpec(reads=("b0",), writes=("b1",), collective=tp_eff),
        ),
        IRNode(
            MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["a1", "b1"], ["j"], u=[128, MG_EW_ADD]
        ),
        IRNode(
            MG_OP_ALLREDUCE,
            MG_DTYPE_BF16,
            ["j"],
            ["tail"],
            effects=EffectSpec(reads=("j",), writes=("tail",), collective=tp_eff),
        ),
    ]
    g = MeshIRGraph(nodes=nodes, values=vals)
    n_regions = PassCoalesceCollectivesAndScheduleStreams().run(g)
    assert n_regions == 1
    assert g.nodes[0].attrs["scheduled_stream"] == 0
    assert g.nodes[1].attrs["scheduled_stream"] == 0
    assert g.nodes[2].attrs["scheduled_stream"] == 1
    assert g.nodes[3].attrs["scheduled_stream"] == 1
    assert g.nodes[4].attrs["scheduled_stream"] == 0
    assert g.nodes[0].attrs["parallel_region_id"] == 1
    assert g.nodes[2].attrs["parallel_region_id"] == 1
    assert g.nodes[1].attrs["collective_owner"] == "dual_collective_coalesced"
    assert g.nodes[1].attrs["dual_collective_partner"] == 3
    assert g.nodes[3].attrs["collective_owner"] == "dual_collective_coalesced"
    assert g.nodes[3].attrs["dual_collective_partner"] == 1
    assert g.nodes[5].attrs["collective_owner"] == "single_collective"

    plan = g.metadata["collective_stream_plan"]
    assert len(plan["regions"]) == 1
    assert plan["dual_collective_pairs"] == [(1, 3)]
    assert plan["single_collectives"] == [5]

    # Non-independent diamond: AR1 mutates `shared` which Branch B reads before AR2
    # (forcing strict sequential order 0 -> 1 -> 2 -> 3), so NO parallel diamond exists.
    vals_dep = dict(vals)
    vals_dep["shared"] = IRValue(
        "shared", (2, 64), MG_DTYPE_BF16, nb, MG_BUF_STATE, True
    )
    nodes_dep = [
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w_a"], ["a0"]),
        IRNode(
            MG_OP_ALLREDUCE,
            MG_DTYPE_BF16,
            ["a0"],
            ["a1"],
            effects=EffectSpec(
                reads=("a0",), writes=("a1",), mutates=("shared",), collective=tp_eff
            ),
        ),
        IRNode(
            MG_OP_ELEMENTWISE,
            MG_DTYPE_BF16,
            ["x"],
            ["b0"],
            u=[128, MG_EW_SILU],
            effects=EffectSpec(reads=("x", "shared"), writes=("b0",)),
        ),
        IRNode(
            MG_OP_ALLREDUCE,
            MG_DTYPE_BF16,
            ["b0"],
            ["b1"],
            effects=EffectSpec(reads=("b0",), writes=("b1",), collective=tp_eff),
        ),
        IRNode(
            MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["a1", "b1"], ["j"], u=[128, MG_EW_ADD]
        ),
    ]
    g_dep = MeshIRGraph(nodes=nodes_dep, values=vals_dep)
    assert PassCoalesceCollectivesAndScheduleStreams().run(g_dep) == 0
    assert g_dep.nodes[1].attrs["collective_owner"] == "single_collective"
    assert g_dep.nodes[3].attrs["collective_owner"] == "single_collective"

    # FX-level PostGradPassManager hook: plan_and_mark_parallel_collectives
    fxg = fx.Graph()
    fx_x = fxg.placeholder("x")
    fx_x.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)
    fx_p1 = fxg.placeholder("p1")
    fx_p1.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)
    fx_p2 = fxg.placeholder("p2")
    fx_p2.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)
    fx_w1 = fxg.placeholder("w1")
    fx_w1.meta["val"] = torch.empty((64, 64), dtype=torch.bfloat16)
    fx_w2 = fxg.placeholder("w2")
    fx_w2.meta["val"] = torch.empty((64, 64), dtype=torch.bfloat16)

    l1 = fxg.call_function(torch.ops.aten.linear.default, args=(fx_x, fx_w1))
    l1.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)
    ar1 = fxg.call_function(
        torch.ops.vllm_sasser.p2p_peer_reduce.default, args=(l1, fx_p1)
    )
    ar1.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)

    l2 = fxg.call_function(torch.ops.aten.linear.default, args=(fx_x, fx_w2))
    l2.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)
    ar2 = fxg.call_function(
        torch.ops.vllm_sasser.p2p_peer_reduce.default, args=(l2, fx_p2)
    )
    ar2.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)

    join = fxg.call_function(torch.ops.aten.add.Tensor, args=(ar1, ar2))
    join.meta["val"] = torch.empty((2, 64), dtype=torch.bfloat16)
    fxg.output(join)

    fx_plan = plan_and_mark_parallel_collectives(fxg)
    assert len(fx_plan["regions"]) == 1
    assert set(fx_plan["dual_collective_fx_nodes"]) == {ar1.name, ar2.name}
    assert ar1.meta["mesh_collective_owner"] == "dual_collective_coalesced"
    assert ar2.meta["mesh_collective_owner"] == "dual_collective_coalesced"
    assert ar1.meta["mesh_skip_single_ar_fusion"] is True
    assert ar2.meta["mesh_skip_single_ar_fusion"] is True
    assert ar1.meta["mesh_dual_collective_partner"] == ar2.name
    assert ar2.meta["mesh_dual_collective_partner"] == ar1.name
    assert l1.meta["mesh_scheduled_stream"] != l2.meta["mesh_scheduled_stream"]
