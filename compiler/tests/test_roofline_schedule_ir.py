# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the unified Roofline, Occupancy, & Split-Reduction IR Transform
(``PassSolveRooflineSchedule``), AIR lowering cleanups, and mandatory
``PassVerifyNoNaivePyTorchDtypes`` multi-dtype enforcement.

All tests execute cleanly under armed ``EagerPyTorchGuardMode`` with zero eager
PyTorch ops and zero ``/tmp/`` usage.
"""
from __future__ import annotations

import pytest

import mesh_compiler  # noqa: F401 - arms EagerPyTorchGuardMode globally
from mesh_compiler.air_target import AirCapability
from mesh_compiler.codec_registry import StorageCodec
from mesh_compiler.einsum_ir import (
    DualContractionActSpec,
    MixedTensorDomain,
    StreamingSoftmaxContract,
    StreamingSoftmaxSchedule,
    StratumSpec,
    TensorAtom,
    parse_binary_einsum,
)
from mesh_compiler.hardware_model import (
    M4_PRO_NODE,
    M5_MAX_NODE,
    M5_ULTRA_NODE,
    RTX_5090_NODE,
)
from mesh_compiler.numerics_ir import (
    EmittedNaiveDtypeForbiddenError,
    HardwareRooflineSpec,
    IRNode,
    IRValue,
    MG_BUF_ARENA,
    MG_BUF_STATE,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_DTYPE_F16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_DTYPE_U32,
    MG_OP_AIR_KERNEL,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_GATE_UP_ACT,
    MG_OP_KV_SDPA_DECODE,
    MG_OP_LINEAR,
    MG_OP_LINEAR_DW,
    MG_OP_LINEAR_DX,
    MG_OP_WCODEC_LINEAR,
    MeshIRGraph,
    PassPlanAirLowering,
    PassSolveRooflineSchedule,
    PassVerifyNoNaivePyTorchDtypes,
    RooflineSchedule,
    SM120_RTX5090_REGISTRY,
    resolve_roofline_spec,
    run_numerics_ir_pipeline,
    solve_attention_roofline_schedule,
    solve_gemm_roofline_schedule,
)

try:
    from mesh_compiler.eager_guard import install_eager_pytorch_guard

    install_eager_pytorch_guard()
except ImportError:
    pass


def _make_m5_max_abi_v1_cap() -> AirCapability:
    """Synthetic macOS 26.x M5 Max capability (40 GPU cores, ABI v1)."""
    return AirCapability(
        key="26.5:25F50:apple_m5_max_40c",
        os_product_version="26.5",
        os_build_version="25F50",
        apple_silicon_capability="apple_m5_max",
        gpu_arch="g17x",
        gpu_cores=40,
        abi_version=1,
        air_version=(2, 8, 0),
        metal_language_version=(4, 0, 0),
        sdk_version=(26, 5),
        target_triple="air64-apple-macosx26.5.0",
        datalayout="e-p:64:64:64-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-n8:16:32",
        dtype_codes={"i32": 0, "f32": 1, "bf16": 2, "i8": 3},
        tensor_dtype_codes={"bf16": 12, "i8": 3},
        features={"allow_128x64_tile": True, "nax_i8_2x": True},
        tile_policy={},
    )


# ---------------------------------------------------------------------------
# 1. HardwareRooflineSpec derived from hardware_model.NodeArch & core scaling
# ---------------------------------------------------------------------------


def test_resolve_roofline_spec_derives_from_node_arch_and_scales_cores() -> None:
    s_5090 = resolve_roofline_spec("sm120")
    assert s_5090.num_cores == RTX_5090_NODE.total_cus == 170
    assert s_5090.bw_gbs == pytest.approx(RTX_5090_NODE.total_dram_bw_gbs)
    assert s_5090.smem_bytes_per_core == 102400
    assert s_5090.is_sm120 and not s_5090.is_apple

    s_m5_max = resolve_roofline_spec("apple_m5_max")
    assert s_m5_max.num_cores == M5_MAX_NODE.total_cus == 40
    assert s_m5_max.bw_gbs == pytest.approx(M5_MAX_NODE.total_dram_bw_gbs)
    assert s_m5_max.smem_bytes_per_core == 32768
    assert s_m5_max.is_apple

    s_m5_ultra = resolve_roofline_spec("apple_m5_ultra")
    assert s_m5_ultra.num_cores == M5_ULTRA_NODE.total_cus
    assert s_m5_ultra.bw_gbs == pytest.approx(M5_ULTRA_NODE.total_dram_bw_gbs)

    s_m4_pro = resolve_roofline_spec("apple_m4_pro")
    assert s_m4_pro.num_cores == M4_PRO_NODE.total_cus
    assert s_m4_pro.bw_gbs == pytest.approx(M4_PRO_NODE.total_dram_bw_gbs)

    # Smooth linear scaling when live gpu_cores is passed
    scaled = resolve_roofline_spec("apple_m5_max", gpu_cores=32)
    assert isinstance(scaled, HardwareRooflineSpec)
    assert scaled.num_cores == 32
    assert scaled.bw_gbs == pytest.approx(s_m5_max.bw_gbs * 0.8, rel=1e-3)
    assert scaled.peak_tflops_bf16 == pytest.approx(s_m5_max.peak_tflops_bf16 * 0.8, rel=1e-3)
    assert scaled.peak_tflops_fp8 == pytest.approx(s_m5_max.peak_tflops_fp8 * 0.8, rel=1e-3)


# ---------------------------------------------------------------------------
# 2. SM120 & Apple Silicon GEMM Roofline Sweep
# ---------------------------------------------------------------------------


def test_sm120_gemm_roofline_sweep_and_multi_dtype_bpp() -> None:
    spec = resolve_roofline_spec("sm120")

    # Skinny decode M=1..16 -> skinny_splitk saturating >= 170 SMs
    for m in (1, 4, 8, 16):
        s = solve_gemm_roofline_schedule(m, 4096, 4096, spec=spec)
        assert isinstance(s, RooflineSchedule)
        assert s.kernel_family == "skinny_splitk"
        assert s.bm == m
        assert s.bn == 64
        assert s.split_k > 1
        assert s.active_wgs >= 170
        assert 4.5 <= s.atom_bpp <= 8.5

    # Medium batch M=64..256 -> mma_splitk with split_k > 1
    for m in (64, 128, 256):
        s = solve_gemm_roofline_schedule(m, 4096, 4096, spec=spec)
        assert s.kernel_family == "mma_splitk"
        assert s.split_k > 1
        assert s.active_wgs >= 2 * spec.num_cores
        assert 4.5 <= s.atom_bpp <= 8.5

    # Large prefill/training M=1024..4096 -> mma_ridge 128x128
    for m in (1024, 2048, 4096):
        s = solve_gemm_roofline_schedule(m, 4096, 4096, spec=spec)
        assert s.kernel_family == "mma_ridge"
        assert (s.bm, s.bn) == (128, 128)
        assert s.stages == 3
        assert s.split_k == 1
        assert s.est_tflops > 100.0
        assert 4.5 <= s.atom_bpp <= 8.5

    # Strict library dtype check: non-library FP16 rejected
    with pytest.raises(ValueError, match="FP16"):
        solve_gemm_roofline_schedule(64, 4096, 4096, spec=spec, atom="fp16")


def test_apple_m5_max_gemm_roofline_sweep() -> None:
    spec = resolve_roofline_spec("apple_m5_max")

    s_skinny = solve_gemm_roofline_schedule(4, 2048, 4096, spec=spec)
    assert s_skinny.kernel_family == "skinny_splitk"
    assert s_skinny.split_k >= 2
    assert s_skinny.active_wgs >= 2 * spec.num_cores
    assert 4.5 <= s_skinny.atom_bpp <= 8.5

    s_med = solve_gemm_roofline_schedule(64, 2048, 2000, spec=spec)
    assert (s_med.bm, s_med.bn) in ((32, 32), (32, 64), (64, 64), (128, 64))
    assert s_med.k_padded == 2048
    assert 4.5 <= s_med.atom_bpp <= 8.5

    s_large = solve_gemm_roofline_schedule(1024, 4096, 4096, spec=spec)
    assert s_large.kernel_family == "mma_ridge"
    assert (s_large.bm, s_large.bn) == (128, 64)
    assert s_large.split_k == 1


# ---------------------------------------------------------------------------
# 3. SM120 & Apple M5 Max Attention Roofline Sweep
# ---------------------------------------------------------------------------


def test_attention_roofline_sweep_sm120_and_apple_m5_max() -> None:
    for target, min_split in (("sm120", 16), ("apple_m5_max", 4)):
        spec = resolve_roofline_spec(target)

        # Low-occupancy decode/spec-verify: B1H16 Q16 K2048 -> fa4_splitkv
        s_split = solve_attention_roofline_schedule(16, 16, 2048, 128, spec=spec, causal=True)
        assert s_split.kernel_family == "fa4_splitkv"
        assert s_split.split_kv >= min_split
        assert s_split.active_wgs == 16 * s_split.split_kv

        # High-occupancy prefill: B4H16 (total_batch=64) Q1024 K1024 -> fa4_streaming
        s_stream = solve_attention_roofline_schedule(64, 1024, 1024, 128, spec=spec, causal=True)
        assert s_stream.kernel_family == "fa4_streaming"
        assert s_stream.split_kv == 1

        # Short sliding window caps eff_kv < 512 -> no Split-KV overhead
        s_win = solve_attention_roofline_schedule(
            16, 16, 2048, 128, spec=spec, causal=True, window_size=256
        )
        assert s_win.kernel_family == "fa4_streaming"
        assert s_win.split_kv == 1


# ---------------------------------------------------------------------------
# 4. PassSolveRooflineSchedule Whole-Graph Coverage & Unaligned K=2000
# ---------------------------------------------------------------------------


def _make_streaming_softmax_contract(
    *,
    heads: int = 16,
    q_len: int = 16,
    kv_len: int = 2048,
    d: int = 128,
    causal: bool = True,
    q_domain: MixedTensorDomain | None = None,
    k_domain: MixedTensorDomain | None = None,
    v_domain: MixedTensorDomain | None = None,
    schedule: StreamingSoftmaxSchedule | None = None,
) -> StreamingSoftmaxContract:
    return StreamingSoftmaxContract(
        batch_dims=(1, heads),
        batch_strides_q=(heads * q_len * d, q_len * d),
        batch_strides_k=(heads * kv_len * d, kv_len * d),
        batch_strides_v=(heads * kv_len * d, kv_len * d),
        batch_strides_o=(heads * q_len * d, q_len * d),
        Q_len=q_len,
        KV_len=kv_len,
        D_k=d,
        D_v=d,
        stride_q_m=d,
        stride_q_d=1,
        stride_k_l=d,
        stride_k_d=1,
        stride_v_l=d,
        stride_v_d=1,
        stride_o_m=d,
        stride_o_d=1,
        causal=causal,
        q_domain=q_domain,
        k_domain=k_domain,
        v_domain=v_domain,
        schedule=schedule,
    )


def test_pass_solve_roofline_schedule_all_contractions_and_attentions() -> None:
    ec = parse_binary_einsum("mk,nk->mn", (64, 2000), (2048, 2000))
    du = DualContractionActSpec(
        M=128,
        N=2048,
        K=4096,
        stride_x_m=4096,
        stride_x_k=1,
        stride_wg_n=4096,
        stride_wg_k=1,
        stride_wu_n=4096,
        stride_wu_k=1,
        stride_o_m=2048,
        stride_o_n=1,
        act_kind=1,
    )
    sc = _make_streaming_softmax_contract(heads=16, q_len=16, kv_len=2048, d=128, causal=True)

    vals = {
        "x": IRValue("x", (64, 2000), MG_DTYPE_BF16, 64 * 2000 * 2, MG_BUF_STATE, True),
        "w": IRValue("w", (2048, 2000), MG_DTYPE_BF16, 2048 * 2000 * 2, MG_BUF_WEIGHT, True),
        "y": IRValue("y", (64, 2048), MG_DTYPE_BF16, 64 * 2048 * 2, MG_BUF_ARENA, False),
    }
    nodes = [
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w"], ["y"], u=[64, 2048, 2000, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_LINEAR_DX, MG_DTYPE_BF16, ["y", "w"], ["x"], u=[64, 2000, 2048, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_LINEAR_DW, MG_DTYPE_BF16, ["y", "x"], ["w"], u=[2048, 2000, 64, 0, 0, 0, 0, 0]),
        IRNode(MG_OP_WCODEC_LINEAR, MG_DTYPE_BF16, ["x", "w"], ["y"], u=[8, 4096, 4096, 1, 0, 0, 0, 0]),
        IRNode(MG_OP_GATE_UP_ACT, MG_DTYPE_BF16, ["x", "w"], ["y"], u=[128, 2048, 4096, 1, 0, 0, 0, 0]),
        IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, ["x", "w"], ["y"], attrs={"einsum_contract": ec}),
        IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, ["x", "w", "w"], ["y"], attrs={"dual_contract_act": du}),
        IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, ["x", "x", "x"], ["y"], attrs={"streaming_softmax": sc}),
        IRNode(MG_OP_KV_SDPA_DECODE, MG_DTYPE_BF16, ["x"], ["y"], u=[1, 16, 4, 128, 2048, 0, 0, 0]),
        IRNode(MG_OP_DRAFT_GATHER_GQA_FWD, MG_DTYPE_BF16, ["x"], ["y"], u=[1, 16, 16, 4, 128, 2048, 0, 0]),
    ]
    g = MeshIRGraph(nodes=nodes, values=vals)
    n_sched = PassSolveRooflineSchedule(target="sm120").run(g)
    assert n_sched == len(nodes)

    for idx, nd in enumerate(g.nodes):
        sched = nd.attrs.get("roofline_schedule")
        assert isinstance(sched, RooflineSchedule), f"Node #{idx} missing roofline_schedule"
        assert "split_k" in nd.attrs and "split_kv" in nd.attrs and "k_padded" in nd.attrs
        assert 4.5 <= sched.atom_bpp <= 8.5

    # Unaligned K=2000 gets explicit IR k_padded=2048
    assert g.nodes[0].attrs["k_padded"] == 2048
    assert g.nodes[0].attrs["roofline_schedule"].k_padded == 2048
    assert g.nodes[5].attrs["k_padded"] == 2048

    # Attention nodes with B1H16 Q16 K2048 get fa4_splitkv with split_kv == 16 on SM120
    for attn_idx in (7, 8, 9):
        assert g.nodes[attn_idx].attrs["roofline_schedule"].kernel_family == "fa4_splitkv"
        assert g.nodes[attn_idx].attrs["split_kv"] == 16

    # Also verify run_numerics_ir_pipeline runs PassSolveRooflineSchedule cleanly
    g_pipe = MeshIRGraph(
        nodes=[IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w"], ["y"], u=[64, 2048, 2000, 0, 0, 0, 0, 0])],
        values=dict(vals),
    )
    run_numerics_ir_pipeline(g_pipe, enable_transient_heap=False, registry=SM120_RTX5090_REGISTRY, node_arch="rtx5090")
    assert any("PassSolveRooflineSchedule(target=sm120_rtx5090" in p for p in g_pipe.pass_log)
    assert g_pipe.nodes[0].attrs["k_padded"] == 2048


# ---------------------------------------------------------------------------
# 5. PassPlanAirLowering Cleanups (ABI v1 ks4, unaligned K=2000, Split-KV)
# ---------------------------------------------------------------------------


def test_pass_plan_air_lowering_m5_max_abiv1_ks4_unaligned_k_and_splitkv() -> None:
    cap = _make_m5_max_abi_v1_cap()
    d_i8 = MixedTensorDomain.uniform(128, TensorAtom.INT8_SYM)
    d_bf = MixedTensorDomain.uniform(128, TensorAtom.BF16)
    sc = _make_streaming_softmax_contract(
        heads=16,
        q_len=16,
        kv_len=2048,
        d=128,
        causal=True,
        q_domain=d_i8,
        k_domain=d_i8,
        v_domain=d_bf,
        schedule=StreamingSoftmaxSchedule(bq=64, bkv=64, q_domain=d_i8, k_domain=d_i8, v_domain=d_bf),
    )

    g = MeshIRGraph(
        nodes=[
            # 0. Unaligned K=2000 dense linear -> MUST plan AIR with K_exact=2000, k_padded=2048 (not None!)
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x0", "w0"], ["y0"], u=[64, 2048, 2000, 0, 0, 0, 0, 0]),
            # 1. Small-M aligned K=4096 on ABI v1 -> MUST unlock gemm_bf16_ks4 (no bogus abi_version>=2 gate!)
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x1", "w1"], ["y1"], u=[32, 2048, 4096, 0, 0, 0, 0, 0]),
            # 2. Streaming softmax B1H16 Q16K2048 -> MUST attach split_kv >= 4 to emitter_spec
            IRNode(
                MG_OP_AIR_KERNEL,
                MG_DTYPE_BF16,
                ["q", "k", "v", "sq", "sk"],
                ["o"],
                attrs={"streaming_softmax": sc},
            ),
        ],
        values={},
    )

    PassSolveRooflineSchedule(target="apple_m5_max", gpu_cores=cap.gpu_cores).run(g)
    planned = PassPlanAirLowering(cap).run(g)
    assert planned == 3

    p_unaligned = g.nodes[0].attrs["air_plan"]
    assert p_unaligned is not None
    assert p_unaligned.emitter_spec["kind"] == "gemm_bf16_fullk"
    assert p_unaligned.emitter_spec["K_exact"] == 2000
    assert p_unaligned.emitter_spec["k_padded"] == 2048

    p_ks4 = g.nodes[1].attrs["air_plan"]
    assert p_ks4 is not None
    assert p_ks4.emitter_spec["kind"] == "gemm_bf16_ks4"

    p_attn = g.nodes[2].attrs["air_plan"]
    assert p_attn is not None
    assert p_attn.emitter_spec["kind"] == "streaming_softmax_i8"
    assert p_attn.emitter_spec["split_kv"] >= 4


# ---------------------------------------------------------------------------
# 6. Mandatory PassVerifyNoNaivePyTorchDtypes (backed by multi_dtype_guard)
# ---------------------------------------------------------------------------


def test_pass_verify_no_naive_pytorch_dtypes_enforces_multi_dtype_guard() -> None:
    # 1. Naive uniform BF16 dense tensor MUST hard crash
    g_naive = MeshIRGraph(
        nodes=[IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w"], ["y"], u=[64, 256, 256, 0, 0, 0, 0, 0])],
        values={
            "x": IRValue("x", (64, 256), MG_DTYPE_BF16, 64 * 256 * 2, MG_BUF_STATE, True),
            "w": IRValue("w", (256, 256), MG_DTYPE_BF16, 256 * 256 * 2, MG_BUF_WEIGHT, True),
            "y": IRValue("y", (64, 256), MG_DTYPE_BF16, 64 * 256 * 2, MG_BUF_ARENA, False),
        },
    )
    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        PassVerifyNoNaivePyTorchDtypes().run(g_naive)

    # 2. Forbidden MG_DTYPE_F16 MUST hard crash
    g_f16 = MeshIRGraph(
        nodes=[],
        values={"bad": IRValue("bad", (64, 64), MG_DTYPE_F16, 64 * 64 * 2)},
    )
    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        PassVerifyNoNaivePyTorchDtypes().run(g_f16)

    # 3. Certified multi-dtype packed strata + structural metadata passes cleanly
    multi_dom = MixedTensorDomain(
        (
            StratumSpec(0, 32, TensorAtom.FP8_E4M3, scale_group=-1, buf_slot=0),
            StratumSpec(32, 224, TensorAtom.NVFP4_E2M1, scale_group=16, buf_slot=1, scale_slot=2),
        )
    )
    g_ok = MeshIRGraph(
        nodes=[],
        values={
            "token_ids": IRValue("token_ids", (128,), MG_DTYPE_I32, 128 * 4),
            "packed_w": IRValue("packed_w", (256, 128), MG_DTYPE_U32, 256 * 128, storage_codec=StorageCodec.NVFP4),
            "row_scales": IRValue("row_scales", (256,), MG_DTYPE_F32, 256 * 4),
            "loss": IRValue("loss", (1,), MG_DTYPE_F32, 4),
            "act_multi": IRValue(
                "act_multi", (64, 256), MG_DTYPE_BF16, 64 * 256 * 2,
                storage_codec=StorageCodec.NVFP4, mixed_domain=multi_dom,
            ),
        },
    )
    assert PassVerifyNoNaivePyTorchDtypes().run(g_ok) == 5
    assert any("PassVerifyNoNaivePyTorchDtypes" in p for p in g_ok.pass_log)
