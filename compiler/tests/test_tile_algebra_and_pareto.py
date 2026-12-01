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
    SM120_TILE_ALGEBRA,
    HardwareTileAlgebra,
    emit_tile_algebra_c_header,
    is_tile_multiple,
    keqv_bs46_slot_bytes,
    keqv_had6_slot_bytes,
    kv_half_bytes,
    kv_half_data_bytes,
    kv_half_scale_bytes,
    kv_slot_bytes,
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
    assert keqv_bs46_slot_bytes(dim, MESH_TILE_QUANTUM) == 50 + 34 * (n_blocks - 1)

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
        keqv_bs46_slot_bytes(512, 96)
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
        "MESH_SM120_MMA_M",
        "MESH_SM120_MMA_N",
        "MESH_SM120_MMA_K_BF16",
        "MESH_SM120_MMA_K_FP8",
        "MESH_SM120_MMA_K_NVFP4",
        "MESH_AS5_MMA_M",
        "MESH_AS5_MMA_N",
        "MESH_AS5_MMA_K",
        "mesh_is_tile_multiple",
        "mesh_kv_half_data_bytes",
        "mesh_kv_half_scale_bytes",
        "mesh_kv_half_bytes",
        "mesh_sw_had_slot_bytes",
        "mesh_keqv_had6_slot_bytes",
        "mesh_keqv_bs46_slot_bytes",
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
        # Wait: make k_down=100 align cleanly with AS5 tile_k=8 (104) & SM120 tile_k=16 (112);
        # also test an exact 16-multiple cancellation on SM120 via 100 -> 104 on AS5!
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
