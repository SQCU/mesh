# SPDX-License-Identifier: Apache-2.0
"""Comprehensive tests for the Multi-Dtype-Per-Tensor Type Authority & Hard-Crash Emission Gate.

Tightly integrated with the canonical two-transform typed IR
(``PassSynthesizeBlockSplitDomains`` -> ``PassVerifyTypedDomains`` & ``IRValue.mixed_domain``).
All tests execute cleanly under armed ``EagerPyTorchGuardMode`` with zero eager
PyTorch compute ops and zero bypasses.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

import mesh_compiler  # noqa: F401 - arms EagerPyTorchGuardMode globally
from mesh_compiler.codec_algebra import (
    ATOM_INT4,
    ATOM_INT8,
    AtomId,
    BlockSplitSum,
    BlockStratum,
    OrthoWrap,
    RecurrentCarryCodec,
    ResidualCode,
    SparseOutlierSplit,
    antithetic_fwht64_basis,
    prove_bf16_suboptimality,
    synthesize_codec_expr,
)
from mesh_compiler.codec_optimizer import LayerCodecSpec, optimize_network_codecs
from mesh_compiler.codec_registry import StorageCodec
from mesh_compiler.dtype_lint import (
    DtypeLintError,
    _main as dtype_lint_main,
    forbid_compiler_bf16_declarations,
    lint_compiler_no_naive_dtypes,
)
from mesh_compiler.eager_guard import eager_guard_status, install_eager_pytorch_guard
from mesh_compiler.einsum_ir import MixedTensorDomain, StratumSpec, TensorAtom
from mesh_compiler.multi_dtype_guard import (
    EmittedNaiveDtypeForbiddenError,
    MultiDtypePackedBuffer,
    NAIVE_MG_FLOAT_DTYPES,
    NAIVE_PYTORCH_FLOAT_DTYPES,
    StratumBufferSpec,
    assert_no_bf16_declaration,
    is_certified_multi_dtype_value,
    verify_no_naive_pytorch_dtype_emissions,
)
from mesh_compiler.numerics_ir import (
    IRNode,
    IRValue,
    MG_BUF_PAGETABLE,
    MG_DTYPE_BF16,
    MG_DTYPE_F16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_DTYPE_U32,
    MG_OP_LINEAR,
    MeshIRGraph,
    PassSynthesizeBlockSplitDomains,
    PassVerifyTypedDomains,
    SM120_RTX5090_REGISTRY,
)

install_eager_pytorch_guard()


# ---------------------------------------------------------------------------
# 1. Hard-Crash Gate on Naive PyTorch Float Buffer / Output Emissions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_dtype",
    [torch.bfloat16, torch.float16, torch.float32, torch.float64],
)
def test_hard_crash_on_naive_pytorch_float_emissions(bad_dtype: torch.dtype) -> None:
    """Emitting ANY naive bf16/fp16/fp32/fp64 buffer or output tensor MUST hard-crash."""
    assert bad_dtype in NAIVE_PYTORCH_FLOAT_DTYPES
    bad_tensor = torch.empty((8, 64), dtype=bad_dtype)

    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        verify_no_naive_pytorch_dtype_emissions(emitted_buffers={"act_buf": bad_tensor}, context="buf_gate")

    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        verify_no_naive_pytorch_dtype_emissions(emitted_outputs={"y": bad_tensor}, context="out_gate")

    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        verify_no_naive_pytorch_dtype_emissions(emitted_outputs=[bad_tensor], context="list_out_gate")

    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        StratumBufferSpec(name="bad_stratum", atom="FP8_E4M3", col_start=0, col_extent=64, data=bad_tensor)

    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        MultiDtypePackedBuffer(name="bad_packed", logical_shape=(8, 64), strata=bad_tensor)  # type: ignore[arg-type]


def test_gate_has_zero_bypass_parameters_and_forbids_bf16_declarations() -> None:
    """Verify verify_no_naive_pytorch_dtype_emissions has NO bypass flag and assert_no_bf16_declaration crashes."""
    sig = inspect.signature(verify_no_naive_pytorch_dtype_emissions)
    for pname in sig.parameters:
        assert not any(w in pname.lower() for w in ("allow", "strict", "bypass", "fallback", "skip", "ignore"))

    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        verify_no_naive_pytorch_dtype_emissions(emitted_outputs={"s": torch.empty((), dtype=torch.bfloat16)})

    for bad in (
        torch.bfloat16,
        torch.float16,
        StorageCodec.BF16,
        AtomId.BF16,
        AtomId.FP16,
        TensorAtom.BF16,
        "bf16",
        "bfloat16",
        "torch.bfloat16",
        "fp16",
        MG_DTYPE_BF16,
        MG_DTYPE_F16,
    ):
        with pytest.raises(EmittedNaiveDtypeForbiddenError):
            assert_no_bf16_declaration(bad, site="unit_test")

    for ok in (torch.uint8, torch.int32, StorageCodec.HAD_INT4, AtomId.FP8_E4M3, TensorAtom.NVFP4_E2M1, "nvfp4"):
        assert_no_bf16_declaration(ok, site="unit_test")


# ---------------------------------------------------------------------------
# 2. Hard-Crash Gate on Un-Stratified Uniform BF16/F16/F32 IRValues
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mg_dt", [MG_DTYPE_BF16, MG_DTYPE_F16, MG_DTYPE_F32])
def test_hard_crash_on_unstratified_naive_ir_value(mg_dt: int) -> None:
    """An un-stratified uniform MG_DTYPE_BF16/F16/F32 IRValue in MeshIRGraph MUST hard-crash."""
    assert mg_dt in NAIVE_MG_FLOAT_DTYPES
    graph = MeshIRGraph(
        nodes=[],
        values={
            "x_naive": IRValue(
                name="x_naive",
                shape=(16, 256),
                mg_dtype=mg_dt,
                nbytes=16 * 256 * 2,
                storage_codec=StorageCodec.BF16,
            )
        },
    )
    assert is_certified_multi_dtype_value(graph.values["x_naive"]) is False
    with pytest.raises(EmittedNaiveDtypeForbiddenError):
        verify_no_naive_pytorch_dtype_emissions(ir_graph=graph, context="unstratified_ir")


def test_hard_crash_on_uniform_bf16_mixed_domain_ir_value() -> None:
    """Attaching a uniform BF16 MixedTensorDomain or BF16 stratum MUST STILL hard-crash."""
    dom_bf16 = MixedTensorDomain.uniform(256, TensorAtom.BF16)
    dom_sneaky = MixedTensorDomain(
        strata=(
            StratumSpec(0, 64, TensorAtom.BF16),
            StratumSpec(64, 192, TensorAtom.NVFP4_E2M1, scale_group=16),
        )
    )
    for tag, dom in (("uniform_bf16", dom_bf16), ("bf16_plus_nvfp4", dom_sneaky)):
        val = IRValue(
            name=tag,
            shape=(8, 256),
            mg_dtype=MG_DTYPE_BF16,
            nbytes=8 * 256 * 2,
            storage_codec=StorageCodec.BF16,
            mixed_domain=dom,
        )
        assert is_certified_multi_dtype_value(val) is False
        with pytest.raises(EmittedNaiveDtypeForbiddenError):
            verify_no_naive_pytorch_dtype_emissions(
                ir_graph=MeshIRGraph(nodes=[], values={tag: val}),
                context=tag,
            )


# ---------------------------------------------------------------------------
# 3. Certified Multi-Dtype-Per-Tensor BlockSplit / Typed IR Pipeline PASS
# ---------------------------------------------------------------------------


def test_certified_multi_dtype_packed_buffers_and_ir_graph_pass() -> None:
    """SM120 (FP8+NVFP4) and Apple Silicon (INT8+INT4) MultiDtypePackedBuffers & IRGraphs PASS cleanly."""
    sm120_buf = MultiDtypePackedBuffer(
        name="w_sm120",
        logical_shape=(512, 1024),
        strata=(
            StratumBufferSpec("outlier", "FP8_E4M3", 0, 128, torch.empty((512, 128), dtype=torch.uint8), torch.empty((512, 4), dtype=torch.uint8), 32, "id"),
            StratumBufferSpec("bulk", "NVFP4_E2M1", 128, 896, torch.empty((512, 448), dtype=torch.uint8), torch.empty((512, 56), dtype=torch.uint8), 16, "id"),
        ),
        scale_trailers=(torch.empty((1,), dtype=torch.float32),),
        perm_indices=torch.empty((1024,), dtype=torch.int32),
        codec_label="BlockSplit(outlier:128@fp8_e4m3 ⊕ bulk:896@nvfp4_e2m1)",
    )
    assert sm120_buf.is_multi_stratum is True
    assert is_certified_multi_dtype_value(sm120_buf) is True

    m5_buf = MultiDtypePackedBuffer(
        name="w_m5",
        logical_shape=(512, 1024),
        strata=(
            StratumBufferSpec("outlier", "INT8_SYM", 0, 128, torch.empty((512, 128), dtype=torch.uint8), torch.empty((512, 2), dtype=torch.float16), 64, "fwht64"),
            StratumBufferSpec("bulk", "INT4_SYM", 128, 896, torch.empty((512, 448), dtype=torch.uint8), torch.empty((512, 14), dtype=torch.float16), 64, "fwht64"),
        ),
        codec_label="BlockSplit(outlier:128@fwht64(int8) ⊕ bulk:896@fwht64(int4))",
    )
    assert m5_buf.is_multi_stratum is True
    assert is_certified_multi_dtype_value(m5_buf) is True

    sm120_dom = MixedTensorDomain(
        strata=(
            StratumSpec(0, 128, TensorAtom.FP8_E4M3, scale_group=32),
            StratumSpec(128, 896, TensorAtom.NVFP4_E2M1, scale_group=16),
        )
    )
    m5_expr = BlockSplitSum(
        strata=(
            BlockStratum("outlier", 128, OrthoWrap(antithetic_fwht64_basis(0), ATOM_INT8)),
            BlockStratum("bulk", 896, OrthoWrap(antithetic_fwht64_basis(0), ATOM_INT4)),
        ),
        k_total=1024,
    )
    graph = MeshIRGraph(
        nodes=[],
        values={
            "x_sm120": IRValue("x_sm120", (32, 1024), MG_DTYPE_U32, 32 * 576, storage_codec=StorageCodec.NVFP4, mixed_domain=sm120_dom),
            "x_m5": IRValue("x_m5", (32, 1024), MG_DTYPE_BF16, 32 * 576, storage_codec=StorageCodec.SEL2_HAD_INT4, codec_expr=m5_expr),
            "w_lut4": IRValue("w_lut4", (512, 1024), MG_DTYPE_U32, 512 * 512, storage_codec=StorageCodec.LUT4_16),
            "token_ids": IRValue("token_ids", (32,), MG_DTYPE_I32, 128),
            "page_table": IRValue("page_table", (32, 16), MG_DTYPE_I32, 2048, buf_kind=MG_BUF_PAGETABLE),
            "loss_scalar": IRValue("loss_scalar", (), MG_DTYPE_F32, 4),
        },
    )

    summary = verify_no_naive_pytorch_dtype_emissions(
        ir_graph=graph,
        emitted_buffers={
            "w_sm120": sm120_buf,
            "w_m5": m5_buf,
            "row_scale": torch.empty((32,), dtype=torch.float32),
            "tok_idx": torch.empty((32,), dtype=torch.int32),
        },
        emitted_outputs={
            "out_packed": m5_buf,
            "loss": torch.empty((), dtype=torch.float32),
            "lse": torch.empty((32,), dtype=torch.float32),
        },
        context="certified_multi_dtype_program",
    )
    assert summary["checked_values"] == 6
    assert summary["checked_buffers"] == 4
    assert summary["checked_outputs"] == 3
    assert summary["multi_dtype_certified"] >= 6


def test_two_transform_typed_ir_and_codec_solvers_never_emit_dense_bf16() -> None:
    """Two-transform typed IR (PassSynthesizeBlockSplitDomains -> PassVerifyTypedDomains) and codec solvers stratify without dense BF16."""
    # 1. Two-transform typed IR pipeline on SM120 synthesizes packed non-BF16 operands & verifies cleanly.
    g = MeshIRGraph(
        nodes=[IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x", "w"], ["y"], u=[64, 512, 512, 0, 0, 0, 0, 0])],
        values={
            "x": IRValue("x", (64, 512), MG_DTYPE_BF16, 64 * 512 * 2),
            "w": IRValue("w", (512, 512), MG_DTYPE_BF16, 512 * 512 * 2),
            "y": IRValue("y", (64, 512), MG_DTYPE_BF16, 64 * 512 * 2),
        },
    )
    rewrites = PassSynthesizeBlockSplitDomains(min_snr_db=28.0, registry=SM120_RTX5090_REGISTRY, node_arch="sm120").run(g)
    assert rewrites >= 1
    checked = PassVerifyTypedDomains().run(g)
    assert checked >= 1
    # Packed operands generated by Transform 1 are certified non-BF16 (MG_DTYPE_U32 + mixed_domain)!
    packed_vals = [v for k, v in g.values.items() if k.startswith("__td_") and v.mg_dtype == MG_DTYPE_U32]
    assert packed_vals, "PassSynthesizeBlockSplitDomains must materialize packed U32 typed strata"
    for pv in packed_vals:
        assert is_certified_multi_dtype_value(pv) is True

    # 2. synthesize_codec_expr and optimize_network_codecs emit strictly multi-dtype stratified plans (zero BF16/FP32 strata).
    for target in ("sm120_rtx5090", "m5_ultra"):
        res = synthesize_codec_expr(None, m=16, n=512, k=512, node_arch=target)
        assert isinstance(res.expr, (BlockSplitSum, SparseOutlierSplit, ResidualCode, RecurrentCarryCodec))
        assert is_certified_multi_dtype_value(res.expr) is True

    specs = [
        LayerCodecSpec(name="l0.qkv", layer_idx=0, m=16, n=512, k=512),
        LayerCodecSpec(name="l1.mlp", layer_idx=1, m=16, n=512, k=512),
    ]
    net_plan = optimize_network_codecs(specs, target="m5_ultra", max_avg_bpe=6.0)
    assert net_plan.feasible is True
    for a in net_plan.assignments:
        assert isinstance(a.expr, (BlockSplitSum, SparseOutlierSplit, ResidualCode, RecurrentCarryCodec))
        assert is_certified_multi_dtype_value(a.expr) is True


# ---------------------------------------------------------------------------
# 4. Closed-Form Proof of Dense Uniform BF16 Suboptimality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kappa", [1, 10, 100, 1000])
def test_prove_bf16_suboptimality_across_outlier_ratios(kappa: int) -> None:
    """Verify dead binades > 90%, entropy waste >= 3.7 bpp, and multi-dtype Pareto dominance."""
    proof = prove_bf16_suboptimality(dim=1024, outlier_kappa=float(kappa), outlier_frac=0.05, total_elems=10**7)
    assert proof["bf16_bpp"] == 16.0
    assert proof["dead_binade_fraction"] > 0.90
    assert proof["exponent_entropy_waste_bpp"] >= 3.7
    assert proof["multi_dtype_bpp"] < 8.5 < 16.0
    assert proof["multi_dtype_sqnr_db"] >= proof["bf16_sqnr_db"]
    assert proof["bf16_strictly_dominated"] is True
    if kappa == 100:
        assert proof["dead_binades"] >= 234
        assert proof["dead_binade_fraction"] >= 234.0 / 254.0
        assert 4.5 <= proof["multi_dtype_bpp"] <= 6.5


# ---------------------------------------------------------------------------
# 5. dtype_lint.lint_compiler_no_naive_dtypes Catches Inlined BF16/FP16/FP32
# ---------------------------------------------------------------------------


def test_dtype_lint_forbids_compiler_bf16_declarations(tmp_path: Path) -> None:
    """forbid_compiler_bf16_declarations flags inlined torch.bfloat16/float16/float32 allocations."""
    bad_emitter = tmp_path / "rogue_emitter.py"
    bad_emitter.write_text(
        "\n".join(
            [
                "import torch",
                "def emit_rogue(x):",
                "    a = torch.empty((8, 64), dtype=torch.bfloat16)",
                "    b = torch.zeros((8, 64), dtype=torch.float16)",
                "    c = torch.ones((8, 64), dtype=torch.float32)",
                "    d = x.to(torch.bfloat16)",
                "    e = x.bfloat16()",
                "    return a, b, c, d, e",
            ]
        ),
        encoding="utf-8",
    )

    clean_emitter = tmp_path / "clean_emitter.py"
    clean_emitter.write_text(
        "\n".join(
            [
                "import torch",
                "def emit_packed(n_rows: int, k_cols: int):",
                "    data_u8 = torch.empty((n_rows, k_cols // 2), dtype=torch.uint8)",
                "    idx_i32 = torch.zeros((k_cols,), dtype=torch.int32)",
                "    return data_u8, idx_i32",
            ]
        ),
        encoding="utf-8",
    )

    findings = lint_compiler_no_naive_dtypes([bad_emitter])
    assert len(findings) == 5
    assert all(f.kind == "forbid_compiler_bf16_declarations" for f in findings)
    assert lint_compiler_no_naive_dtypes([clean_emitter]) == []
    assert forbid_compiler_bf16_declarations("x = torch.empty((4,), dtype=torch.bfloat16)\n", "multi_dtype_guard.py") == []

    with pytest.raises(DtypeLintError) as exc_info:
        lint_compiler_no_naive_dtypes([bad_emitter], fail_on_findings=True)
    assert len(exc_info.value.findings) == 5

    assert dtype_lint_main(["--no-naive-dtypes", "--strict", str(bad_emitter)]) == 1
    assert dtype_lint_main(["--no-naive-dtypes", "--strict", str(clean_emitter)]) == 0


def test_eager_pytorch_guard_remained_armed() -> None:
    """Confirm EagerPyTorchGuardMode stayed armed with zero assent throughout the test suite."""
    st = eager_guard_status()
    assert st["installed"] is True
    assert st["session_assented"] is False
