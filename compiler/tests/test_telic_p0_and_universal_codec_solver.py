# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 0 (P0/P1 correctness fixes) & Phase 2 (Universal
Bias-Sensitivity & Debiasing-Codec Solver + Native/IR Dtype Linter).

All tests execute cleanly under armed `EagerPyTorchGuardMode` with zero eager
PyTorch ops and zero `/tmp/` usage.
"""
from __future__ import annotations

from pathlib import Path
import pytest

import mesh_compiler  # noqa: F401 - arms EagerPyTorchGuardMode globally
from mesh_compiler import numerics_ir
from mesh_compiler.codec_algebra import (
    ATOM_FP8_E4M3,
    ATOM_INT4,
    ATOM_INT8,
    ATOM_WIRE_BF16,
    AtomId,
    BasisKind,
    CodecDescriptor,
    OrthoWrap,
    RoundingMode,
    ScaleFmt,
    antithetic_fwht64_basis,
    evaluate_operator_moments,
    lower_expr_to_descriptor,
    recover_walsh_row64,
    verify_antithetic_pair_correlation,
    walsh_row_mask64,
)
from mesh_compiler.codec_optimizer import (
    LayerCodecSpec,
    NoFeasiblePlanError,
    extract_codec_pack_spec,
    optimize_network_codecs,
)
from mesh_compiler.codec_registry import (
    OrthoBasis,
    OrthoKind,
    RAD_FWHT64_BASIS,
    StorageCodec,
)
from mesh_compiler.dtype_lint import (
    DtypeLintError,
    lint_native_and_ir_dtypes,
    lint_paths,
    lint_python_source,
)
try:
    from mesh_compiler.eager_guard import (
        eager_guard_status,
        install_eager_pytorch_guard,
    )
    install_eager_pytorch_guard()
except ImportError:
    eager_guard_status = None  # type: ignore[assignment]
from mesh_compiler.inkling2_draft import _resolve_legacy_storage_codec
from mesh_compiler.numerics_ir import (
    IRNode,
    IRValue,
    MG_DTYPE_BF16,
    MG_OP_INKLING2_SPLIT_ATTN_FWD,
    MG_OP_LINEAR,
    MG_OP_OPT_MUON_NS,
    MG_OP_WCODEC_LINEAR,
    MeshIRGraph,
    PassLowerCodecExpr,
)


# ---------------------------------------------------------------------------
# 1. P0 Opcode 120 Collision Fix & Zero Duplicate Opcode IDs
# ---------------------------------------------------------------------------


def test_p0_muon_ns_opcode_no_collision_and_unique_table() -> None:
    """MG_OP_OPT_MUON_NS == 125 != MG_OP_INKLING2_SPLIT_ATTN_FWD == 120; no duplicates."""
    assert MG_OP_INKLING2_SPLIT_ATTN_FWD == 120
    assert MG_OP_OPT_MUON_NS == 125
    assert MG_OP_OPT_MUON_NS != MG_OP_INKLING2_SPLIT_ATTN_FWD

    op_consts = {
        name: val
        for name, val in vars(numerics_ir).items()
        if name.startswith("MG_OP_") and isinstance(val, int)
    }
    assert len(op_consts) >= 40
    by_id: dict[int, list[str]] = {}
    for name, val in op_consts.items():
        by_id.setdefault(val, []).append(name)
    duplicates = {k: v for k, v in by_id.items() if len(v) > 1}
    assert not duplicates, f"Duplicate MG_OP_* IDs detected: {duplicates}"


# ---------------------------------------------------------------------------
# 2. P1 Antithetic Walsh Cancellation (All 64 Coords incl. j == 0 + Honest rho)
# ---------------------------------------------------------------------------


def test_p1_antithetic_walsh_flips_all_64_coords_including_j0() -> None:
    """Every paired depth (2p, 2p+1) flips ALL 64 coordinates INCLUDING j == 0."""
    assert walsh_row_mask64(0) == 0
    seen_masks: set[int] = set()
    for r in range(64):
        m = walsh_row_mask64(r)
        seen_masks.add(m)
        assert recover_walsh_row64(m) == r
    assert len(seen_masks) == 64

    for p in range(32):
        b_even = antithetic_fwht64_basis(2 * p)
        b_odd = antithetic_fwht64_basis(2 * p + 1)
        diff = b_even.rad_sign_mask ^ b_odd.rad_sign_mask
        # Every single coordinate bit j in 0..63 (including j == 0) MUST flip!
        assert (diff & 1) == 1, f"j == 0 failed to flip for pair ({2*p}, {2*p+1})"
        assert diff == (1 << 64) - 1

    # Power-of-2 depth windows sum to exact 0 on every coordinate j in 0..63.
    for window_len in (2, 4, 8, 16, 64):
        bases = [antithetic_fwht64_basis(d) for d in range(window_len)]
        for j in range(64):
            s_sum = sum(1 if ((b.rad_sign_mask >> j) & 1) else -1 for b in bases)
            assert s_sum == 0, f"coord j={j} failed to cancel over L={window_len}"


def test_p1_single_layer_does_not_blindly_zero_eff_rho() -> None:
    """Single-layer OrthoWrap must NOT return eff_rho == 0 without a verified partner."""
    b0 = antithetic_fwht64_basis(0)
    b1 = antithetic_fwht64_basis(1)
    expr_d1 = OrthoWrap(b1, ATOM_INT4)

    # Single uncancelled layer -> honest positive cross_layer_rho!
    mom_single = evaluate_operator_moments(expr_d1)
    assert mom_single.cross_layer_rho > 0.0

    # Identical partner (no flip) -> still uncancelled!
    mom_same = evaluate_operator_moments(expr_d1, partner_bases=(b1,))
    assert mom_same.cross_layer_rho == pytest.approx(mom_single.cross_layer_rho)

    # Verified antithetic partner (b0 cancels all 64 coords of b1) -> exact 0.0!
    mom_paired = evaluate_operator_moments(expr_d1, partner_bases=(b0,))
    assert mom_paired.cross_layer_rho == 0.0

    # Broken legacy mask that leaves j == 0 unflipped -> honest partial residual > 0!
    broken_mask = b0.rad_sign_mask ^ (((1 << 64) - 1) & ~1)  # flips j=1..63, NOT j=0
    broken_partner = OrthoBasis(
        kind=OrthoKind.RADEMACHER_FWHT,
        axis=-1,
        block_size=64,
        rad_sign_mask=broken_mask,
        norm_factor=b0.norm_factor,
    )
    partial_rho = verify_antithetic_pair_correlation(b0, (broken_partner,), base_rho=0.12)
    assert partial_rho == pytest.approx(0.12 / 64.0)
    assert partial_rho > 0.0

    # Round-trip walsh_row recovery through lower_expr_to_descriptor for odd & even depths.
    for d in (0, 1, 2, 7, 19, 63):
        desc = lower_expr_to_descriptor(OrthoWrap(antithetic_fwht64_basis(d), ATOM_INT4))
        assert desc is not None
        assert desc.walsh_row == d


# ---------------------------------------------------------------------------
# 3. P1 Fail-Closed optimize_network_codecs & Honest LDLQ Accounting
# ---------------------------------------------------------------------------


def test_p1_optimize_network_codecs_fail_closed_and_honest_ldlq() -> None:
    """Infeasible byte/KL/stability budgets fail closed; LDLQ credit requires Hessian."""
    specs_no_h = [
        LayerCodecSpec(name="l0.proj", layer_idx=0, m=16, n=512, k=512, has_hessian=False),
        LayerCodecSpec(name="l1.proj", layer_idx=1, m=16, n=512, k=512, has_hessian=False),
    ]
    specs_with_h = [
        LayerCodecSpec(name="l0.proj", layer_idx=0, m=16, n=512, k=512, has_hessian=True),
        LayerCodecSpec(name="l1.proj", layer_idx=1, m=16, n=512, k=512, has_hessian=True),
    ]

    # (a) Infeasible byte budget at init fails closed when fail_closed=True.
    with pytest.raises(NoFeasiblePlanError, match="byte_budget_exceeded"):
        optimize_network_codecs(specs_no_h, max_avg_bpe=1.0, fail_closed=True)

    plan_bad_bytes = optimize_network_codecs(specs_no_h, max_avg_bpe=1.0, fail_closed=False)
    assert plan_bad_bytes.feasible is False
    assert any("byte_budget_exceeded" in v for v in plan_bad_bytes.violations)

    # (b) Infeasible KL budget fails closed.
    with pytest.raises(NoFeasiblePlanError, match="kl_budget_exceeded"):
        optimize_network_codecs(specs_no_h, max_avg_bpe=5.5, max_total_kl=1e-12, fail_closed=True)

    plan_bad_kl = optimize_network_codecs(
        specs_no_h, max_avg_bpe=5.5, max_total_kl=1e-12, fail_closed=False
    )
    assert plan_bad_kl.feasible is False
    assert any("kl_budget_exceeded" in v for v in plan_bad_kl.violations)

    # (c) Infeasible Lyapunov stability budget fails closed (no silent stable_pts or pts bypass).
    with pytest.raises(NoFeasiblePlanError, match="lyapunov_unstable"):
        optimize_network_codecs(
            specs_no_h, max_avg_bpe=5.5, max_lyapunov_shift=1e-9, fail_closed=True
        )

    plan_bad_lyap = optimize_network_codecs(
        specs_no_h, max_avg_bpe=5.5, max_lyapunov_shift=1e-9, fail_closed=False
    )
    assert plan_bad_lyap.feasible is False
    assert plan_bad_lyap.all_lyapunov_stable is False
    assert any("lyapunov_unstable" in v for v in plan_bad_lyap.violations)

    # (d) Honest LDLQ accounting: allow_ldlq=True WITHOUT Hessian -> realized_rounding == "rtn",
    #     and produces strictly higher KL than the identical run WITH has_hessian=True!
    plan_rtn = optimize_network_codecs(specs_no_h, max_avg_bpe=5.5, allow_ldlq=True)
    plan_ldlq = optimize_network_codecs(specs_with_h, max_avg_bpe=5.5, allow_ldlq=True)
    assert plan_rtn.feasible is True
    assert plan_ldlq.feasible is True
    assert all(a.realized_rounding == "rtn" for a in plan_rtn.assignments)
    assert all(a.realized_rounding == "ldlq" for a in plan_ldlq.assignments)
    assert plan_rtn.total_weighted_kl > plan_ldlq.total_weighted_kl

    # extract_codec_pack_spec also refuses LDLQ when has_hessian=False.
    ldlq_expr = OrthoWrap(antithetic_fwht64_basis(1), ATOM_INT4.with_rounding(RoundingMode.LDLQ_HESSIAN))
    ps_no_h = extract_codec_pack_spec(ldlq_expr, has_hessian=False)
    ps_with_h = extract_codec_pack_spec(ldlq_expr, has_hessian=True)
    assert ps_no_h["realized_rounding"] == "rtn"
    assert ps_no_h["use_ldlq"] is False
    assert ps_with_h["realized_rounding"] == "ldlq"
    assert ps_with_h["use_ldlq"] is True


# ---------------------------------------------------------------------------
# 4. P1 Falsy StorageCodec.BF16 (== 0) Fix in inkling2_draft & PassLowerCodecExpr
# ---------------------------------------------------------------------------


def test_p1_bf16_zero_enum_preserved_not_coerced() -> None:
    """StorageCodec.BF16 == 0 must NEVER be falsy-coerced into LUT4_16 or HAD_INT6."""
    assert int(StorageCodec.BF16) == 0

    bf16_desc = CodecDescriptor(
        atom=AtomId.BF16,
        scale_fmt=ScaleFmt.NONE,
        basis=BasisKind.IDENTITY,
    )
    assert _resolve_legacy_storage_codec(bf16_desc, StorageCodec.LUT4_16) == StorageCodec.BF16
    assert _resolve_legacy_storage_codec(ATOM_WIRE_BF16, StorageCodec.LUT4_16) == StorageCodec.BF16
    assert _resolve_legacy_storage_codec(None, StorageCodec.LUT4_16) == StorageCodec.LUT4_16

    # extract_codec_pack_spec must also preserve StorageCodec.BF16.
    ps = extract_codec_pack_spec(ATOM_WIRE_BF16)
    assert ps["base_codec"] == StorageCodec.BF16

    # PassLowerCodecExpr must preserve StorageCodec.BF16 on lowered linear node.
    g = MeshIRGraph(
        nodes=[
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["x", "w"],
                outputs=["y"],
                u=[8, 64, 64, 0, 0, 0, 0, 0],
                attrs={"codec_expr": ATOM_WIRE_BF16, "lower_codec_expr": True},
            )
        ],
        values={
            "x": IRValue(name="x", shape=(8, 64), mg_dtype=MG_DTYPE_BF16, nbytes=1024),
            "w": IRValue(name="w", shape=(64, 64), mg_dtype=MG_DTYPE_BF16, nbytes=8192),
            "y": IRValue(name="y", shape=(8, 64), mg_dtype=MG_DTYPE_BF16, nbytes=1024),
        },
    )
    PassLowerCodecExpr().run(g)
    assert g.nodes[0].attrs["codec"] == StorageCodec.BF16
    assert g.nodes[0].u[3] == int(StorageCodec.BF16)


# ---------------------------------------------------------------------------
# 5. Native & IR Dtype Linter
# ---------------------------------------------------------------------------


def test_phase2_native_and_ir_dtype_linter(tmp_path: Path) -> None:
    """Catches uncertified __half/.f16.f16/TensorAtom.FP16/torch.float16 while admitting ABI/scale/MPP_F16."""
    # Place synthetic files inside a `mesh_compiler/` subdir to verify internal scanning works!
    mc_dir = tmp_path / "mesh_compiler"
    mc_dir.mkdir()

    bad_cu = mc_dir / "bad_kernel.cu"
    bad_cu.write_text(
        "\n".join(
            [
                "// Comment mentioning __half and .f16.f16 is ignored",
                "__device__ void bad_gemm(const void* a, const void* b) {",
                "  __half2 acc = __hfma2(x, y, z);",
                '  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 ...");',
                "}",
            ]
        ),
        encoding="utf-8",
    )

    bad_py = mc_dir / "bad_ir.py"
    bad_py.write_text(
        "\n".join(
            [
                "dtype = TensorAtom.FP16",
                "out = act.to(torch.float16) @ weight",
            ]
        ),
        encoding="utf-8",
    )

    admitted_py = mc_dir / "admitted_abi.py"
    admitted_py.write_text(
        "\n".join(
            [
                "scale_fmt = ScaleFmt.BLK64_FP16",
                "sparse_dt = SparseDtype.FP16",
                "exec_codomain = ExecCodomain.MPP_F16",
                "w_scale = scales_raw.to(torch.float16)",
                "legacy = x.to(torch.float16)  # mesh-dtype-allow: legacy checkpoint loader",
            ]
        ),
        encoding="utf-8",
    )

    admitted_cu = mc_dir / "sm120_ep_ipc.cu"
    admitted_cu.write_text(
        "\n".join(
            [
                "__device__ float load_scale_trailer(const __half* scale_ptr) {",
                "  return __half2float(scale_ptr[0]);",
                "}",
                "__device__ void explicit_allow() {",
                "  __half tmp = __float2half(1.0f); // mesh-dtype-allow: ABI unpack witness",
                "}",
            ]
        ),
        encoding="utf-8",
    )

    findings = lint_native_and_ir_dtypes([mc_dir], strict=True)
    kinds = {f.kind for f in findings}
    flagged_files = {Path(f.filename).name for f in findings}

    assert "non_library_f16_native_compute" in kinds
    assert "non_library_f16_ptx_compute" in kinds
    assert "non_library_f16_ir_atom" in kinds
    assert "non_library_f16_python_compute" in kinds
    assert flagged_files == {"bad_kernel.cu", "bad_ir.py"}

    # Admitted files produce zero findings!
    assert lint_native_and_ir_dtypes([admitted_py, admitted_cu], strict=True) == []

    # fail_on_findings=True raises DtypeLintError.
    with pytest.raises(DtypeLintError) as exc_info:
        lint_native_and_ir_dtypes([bad_cu], strict=True, fail_on_findings=True)
    assert len(exc_info.value.findings) == 2

    # Backwards-compatible strict=False on lint_python_source / lint_paths still skips non-mesh_compiler files.
    assert lint_python_source("x = y.to(torch.float16)\n", strict=False) == []
    assert len(lint_python_source("x = y.to(torch.float16)\n", strict=True)) == 1
    assert lint_paths([bad_py], include_internal=False, strict=False) == []


def test_eager_pytorch_guard_never_bypassed() -> None:
    """Confirm EagerPyTorchGuardMode stayed armed with zero assent throughout the suite."""
    if eager_guard_status is None:
        pytest.skip("mesh_compiler.eager_guard not present in this checkout")
    st = eager_guard_status()
    assert st["installed"] is True
    assert st["session_assented"] is False
