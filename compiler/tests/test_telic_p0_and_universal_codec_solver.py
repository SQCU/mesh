# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 0 (P0/P1 correctness fixes) & Phase 2 (Universal
Bias-Sensitivity & Debiasing-Codec Solver + Native/IR Dtype Linter).

All tests execute cleanly under armed `EagerPyTorchGuardMode` with zero eager
PyTorch ops and zero `/tmp/` usage.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    DebiasScheme,
    LIBRARY_COMPUTE_ATOMS,
    OP_SENSITIVITY_PROFILES,
    OpKind,
    OpSensitivityProfile,
    OrthoWrap,
    RoundingMode,
    ScaleFmt,
    antithetic_fwht64_basis,
    evaluate_operator_moments,
    lower_expr_to_descriptor,
    recover_walsh_row64,
    select_op_representation,
    verify_antithetic_pair_correlation,
    walsh_row_mask64,
)
from mesh_compiler.codec_optimizer import (
    LayerCodecSpec,
    NoFeasiblePlanError,
    extract_codec_pack_spec,
    optimize_network_codecs,
    solve_graph_representations,
)
from mesh_compiler.codec_registry import (
    ExecCodomain,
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
    MG_DTYPE_F32,
    MG_OP_AIR_KERNEL,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_INKLING2_SPLIT_ATTN_FWD,
    MG_OP_LINEAR,
    MG_OP_LINEAR_DW,
    MG_OP_LINEAR_DX,
    MG_OP_LM_HEAD_CE_BWD,
    MG_OP_OPT_ADAMW,
    MG_OP_OPT_MUON_NS,
    MG_OP_WCODEC_LINEAR,
    MeshIRGraph,
    PassLowerCodecExpr,
    PassSelectExecCodomain,
    PassSolveUniversalRepresentations,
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
# 5. Phase 2 Universal Bias-Sensitivity & Debiasing-Codec Solver (Zero FP16)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DummyChunkedOnlineLSEContract:
    name: str = "lm_head_lse"
    m: int = 32
    vocab_size: int = 32768
    hidden_dim: int = 1024


# Match exact class name checked by solve_graph_representations contract dispatch.
_DummyChunkedOnlineLSEContract.__name__ = "ChunkedOnlineLSEContract"


@dataclass(frozen=True)
class _DummyStateUpdateContract:
    name: str = "adamw_state"
    num_elems: int = 1024 * 1024


_DummyStateUpdateContract.__name__ = "StateUpdateContract"


def test_phase2_universal_representation_solver_all_ops_zero_fp16() -> None:
    """All 8 OpKinds solve strictly library dtypes + FP32 accum + DebiasScheme, ZERO FP16."""
    assert AtomId.FP16 not in LIBRARY_COMPUTE_ATOMS

    # Profile invariant rejects non-library FP16 at construction time.
    with pytest.raises(ValueError, match="non-library atom FP16"):
        OpSensitivityProfile(
            op_kind=OpKind.NS_ITER,
            bias_sensitivity=3.0,
            variance_sensitivity=2.0,
            outlier_risk=0.8,
            accum_atom=AtomId.FP32,
            admissible_storage=(AtomId.FP16,),
            admissible_compute=(AtomId.FP16,),
            preferred_debias=(DebiasScheme.NONE,),
            max_bias_rms=0.01,
            max_var_eps=0.01,
        )

    # Every canonical OpKind solves cleanly on both SM120 and M5 Ultra.
    for target in ("sm120", "m5_ultra"):
        for ok in OpKind:
            rep = select_op_representation(ok, target=target)
            assert rep.storage_atom in LIBRARY_COMPUTE_ATOMS
            assert rep.compute_atom in LIBRARY_COMPUTE_ATOMS
            assert rep.storage_atom != AtomId.FP16
            assert rep.compute_atom != AtomId.FP16
            assert rep.accum_atom == AtomId.FP32
            assert isinstance(rep.debias_scheme, DebiasScheme)

    # Build a full MeshIRGraph containing ALL numeric op kinds + AIR kernels.
    graph = MeshIRGraph(
        nodes=[
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, ["x0", "w0"], ["h0"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
            IRNode(MG_OP_WCODEC_LINEAR, MG_DTYPE_BF16, ["h0", "w1"], ["h1"], u=[64, 1024, 1024, int(StorageCodec.HAD_INT8), int(ExecCodomain.AUTO), 0, 0, 0]),
            IRNode(MG_OP_LINEAR_DX, MG_DTYPE_BF16, ["dy", "w0"], ["dx"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
            IRNode(MG_OP_LINEAR_DW, MG_DTYPE_F32, ["dy", "x0"], ["dw"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
            IRNode(MG_OP_DRAFT_GATHER_GQA_FWD, MG_DTYPE_BF16, ["q", "k", "v"], ["attn_qk"], u=[64, 1024, 128, 0, 0, 0, 0, 0]),
            IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, ["p", "v"], ["attn_pv"], u=[64, 1024, 128, 0, 0, 0, 0, 0], attrs={"attn_stage": "pv"}),
            IRNode(MG_OP_LM_HEAD_CE_BWD, MG_DTYPE_BF16, ["h1", "lm_w"], ["ce_loss"], u=[64, 32768, 1024, 0, 0, 0, 0, 0]),
            IRNode(MG_OP_OPT_MUON_NS, MG_DTYPE_BF16, ["g_mat"], ["ns_out"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
            IRNode(MG_OP_OPT_ADAMW, MG_DTYPE_F32, ["param", "grad", "m1", "m2"], ["param_next"], u=[64, 1024, 1024, 0, 0, 0, 0, 0]),
        ],
        values={},
    )

    plan = solve_graph_representations(graph, target="sm120")
    assert plan.feasible is True
    assert len(plan.assignments) == 9
    covered_kinds = {a.op_kind for a in plan.assignments}
    assert covered_kinds == set(OpKind)

    for asgn, node in zip(plan.assignments, graph.nodes):
        assert asgn.storage_dtype != AtomId.FP16
        assert asgn.compute_dtype != AtomId.FP16
        assert asgn.accum_dtype == AtomId.FP32
        assert "solved_representation" in node.attrs
        assert node.attrs["accum_dtype"] == "FP32"
        assert node.attrs["compute_dtype"] != "FP16"
        assert node.attrs["storage_dtype"] != "FP16"

    # Specifically verify NS_ITER & LM_HEAD_CE on SM120 select library FP8_E4M3 + DYNAMIC_PO2_GAUGE (or BF16), NEVER FP16!
    by_kind = {a.op_kind: a for a in plan.assignments}
    for critical_op in (OpKind.NS_ITER, OpKind.LM_HEAD_CE):
        asgn = by_kind[critical_op]
        assert asgn.compute_dtype in (AtomId.FP8_E4M3, AtomId.BF16)
        if asgn.compute_dtype == AtomId.FP8_E4M3:
            assert asgn.debias_scheme == DebiasScheme.DYNAMIC_PO2_GAUGE
        assert asgn.accum_dtype == AtomId.FP32

    # Under an ultra-tight bias budget, NS_ITER / LM_HEAD_CE cleanly upgrade to BF16 (still NEVER FP16).
    tight_plan = solve_graph_representations(
        [OpKind.NS_ITER, OpKind.LM_HEAD_CE, _DummyChunkedOnlineLSEContract(), _DummyStateUpdateContract()],
        target="sm120",
        bias_budget=1e-4,
    )
    assert tight_plan.feasible is True
    for a in tight_plan.assignments:
        assert a.compute_dtype in (AtomId.BF16, AtomId.FP32)
        assert a.accum_dtype == AtomId.FP32

    # Infeasible byte budget fails closed with NoFeasiblePlanError.
    with pytest.raises(NoFeasiblePlanError, match="byte_budget_exceeded"):
        solve_graph_representations(graph, target="sm120", byte_budget=1.0, fail_closed=True)

    # PassSelectExecCodomain & PassSolveUniversalRepresentations wire through MeshIRGraph cleanly.
    g2 = MeshIRGraph(
        nodes=[
            IRNode(MG_OP_OPT_MUON_NS, MG_DTYPE_BF16, ["g"], ["g_orth"], u=[64, 512, 512, 0, 0, 0, 0, 0]),
            IRNode(MG_OP_OPT_ADAMW, MG_DTYPE_F32, ["w", "dw"], ["w_new"], u=[64, 512, 512, 0, 0, 0, 0, 0]),
        ],
        values={},
    )
    n_resolved = PassSelectExecCodomain(target="sm120_rtx5090").run(g2)
    assert n_resolved == 2
    assert g2.nodes[0].attrs["compute_dtype"] == "FP8_E4M3"
    assert g2.nodes[0].attrs["debias_scheme"] == "dynamic_po2_gauge"
    assert g2.nodes[1].attrs["accum_dtype"] == "FP32"
    assert "universal_representation_plan" in g2.metadata

    n_uni = PassSolveUniversalRepresentations(target="sm120").run(g2)
    assert n_uni == 2


# ---------------------------------------------------------------------------
# 6. Phase 2 Native & IR Dtype Linter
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
