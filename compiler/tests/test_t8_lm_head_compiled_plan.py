# SPDX-License-Identifier: Apache-2.0
"""Check the packed head's storage, numerical certificate, and score epilogues."""

from dataclasses import replace

import pytest
import torch
from mesh_compiler.codec_registry import (
    RAD_FWHT64_BASIS,
    DataDomain,
    NoFeasiblePlanError,
    NumericsContract,
    ShardSpec,
)
from mesh_compiler.compiled_plan import EntrypointKind
from mesh_compiler.sm120_lm_head_sass import (
    PackedLMHead,
    build_lm_head_compiled_plan,
    pack_lm_head_block_split,
    run_lm_head_compiled_plan,
)
from mesh_compiler.sm120_runtime import BLOCK_SPLIT_MAX_N


def _decode_weights(packed: PackedLMHead) -> torch.Tensor:
    n, k = packed.shape
    k_fp4, k_fp8, k_hp = packed.tier_widths
    scales = (
        packed.sf_fp4.permute(0, 3, 2, 1, 4)
        .reshape(-1, k_fp4 // 16)[:n]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .double()
    )
    nibbles = torch.stack((packed.w_fp4 & 15, packed.w_fp4 >> 4), dim=-1)
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float64,
    )
    bulk = (
        table[nibbles.flatten(1).long()]
        * scales.repeat_interleave(16, dim=1)
        * packed.inv_scale_fp4.double().prod()
    )
    indices = range(64)
    hadamard = (
        torch.tensor(
            [[(-1) ** ((i & j).bit_count()) for j in indices] for i in indices],
            dtype=torch.float64,
        )
        / 8
    )
    signs = torch.tensor(
        [2 * ((RAD_FWHT64_BASIS.rad_sign_mask >> i) & 1) - 1 for i in indices],
        dtype=torch.float64,
    )
    bulk = ((bulk.reshape(n, -1, 64) @ hadamard) * signs).reshape(n, k_fp4)
    weight = torch.empty((n, k), dtype=torch.float64)
    weight[:, packed.perm.long()] = torch.cat(
        (
            bulk,
            packed.w_fp8.double() * packed.s_fp8.double().reshape(n, 1),
            packed.w_hp.double(),
        ),
        dim=1,
    )
    assert weight.shape[1] == k_fp4 + k_fp8 + k_hp
    return weight


@pytest.mark.parametrize("source_dtype", ["bf16", "fp32"])
def test_weight_certificate_and_tied_storage(source_dtype: str) -> None:
    rng = torch.Generator().manual_seed(745)
    weight = torch.randn(137, 512, generator=rng)
    weight[:, -32:] *= 25
    weight[:, -128:-32] *= 5
    if source_dtype == "bf16":
        weight = weight.bfloat16()
    snapshot = weight.clone()
    ptr = weight.untyped_storage().data_ptr()

    packed = pack_lm_head_block_split(weight, source_dtype=source_dtype)
    assert packed.avg_bpe == 8 * sum(t.nbytes for t in packed.buffers) / weight.numel()
    assert packed.avg_bpe <= 6.5
    assert packed.provenance.source_dtype == source_dtype
    assert packed.provenance.is_fp32_true == (source_dtype == "fp32")
    assert len(packed.provenance.artifact_digest) == 64
    assert weight.untyped_storage().data_ptr() == ptr
    torch.testing.assert_close(weight, snapshot, atol=0, rtol=0)
    assert all(t.untyped_storage().data_ptr() != ptr for t in packed.buffers)
    assert all(not t.requires_grad for t in packed.buffers)
    assert packed.perm[-32:].sort().values.tolist() == list(range(480, 512))
    assert packed.perm[-128:-32].sort().values.tolist() == list(range(384, 480))
    torch.testing.assert_close(
        packed.w_hp, weight[:, packed.perm[-32:].long()].bfloat16(), atol=0, rtol=0
    )

    delta = _decode_weights(packed) - weight.double()
    row_norms = delta.norm(dim=1)
    assert packed.max_row_l2_err == pytest.approx(row_norms.max().item(), rel=1e-12)
    expected_snr_db = 10 * torch.log10(
        weight.double().square().sum() / delta.square().sum()
    )
    assert packed.weight_snr_db == pytest.approx(expected_snr_db.item(), rel=1e-12)
    x = delta[row_norms.argmax()]
    assert (delta @ x).abs().max().item() == pytest.approx(
        packed.max_row_l2_err * x.norm().item(), rel=1e-12
    )

    plan = build_lm_head_compiled_plan(
        packed, tied_param_id="model.embed_tokens.weight"
    )
    plan.verify()
    assert plan.entrypoint is EntrypointKind.COMPILED_OP_PLAN
    assert plan.witnesses[0].avg_bpe == packed.avg_bpe
    assert plan.witnesses[0].max_row_l2_err == packed.max_row_l2_err
    assert plan.ir_graph.values["packed_head"].domain is DataDomain.LM_HEAD_PROJ
    assert plan.ir_graph.values["embed_tokens"].domain is DataDomain.EMBED_LOOKUP
    assert all(v.alias_of is None for v in plan.ir_graph.values.values())
    assert plan.ir_graph.values["packed_head"].tied_param_id == (
        plan.ir_graph.values["embed_tokens"].tied_param_id
    )
    if source_dtype == "fp32":
        assert plan.contract.numerics is NumericsContract.TRUTH_RELATIVE_REFINEMENT
        build_lm_head_compiled_plan(packed, require_truth_relative_refinement=True)
    else:
        assert plan.contract.numerics is NumericsContract.APPROX_VARIANT
        with pytest.raises(NoFeasiblePlanError, match="FP32 provenance"):
            build_lm_head_compiled_plan(packed, require_truth_relative_refinement=True)
        with pytest.raises(NoFeasiblePlanError, match="declared dtype"):
            pack_lm_head_block_split(weight, source_dtype="fp32")


def test_plan_rejects_over_budget_or_non_row_shards() -> None:
    # A single row cannot amortize the physical scale padding and permutation.
    with pytest.raises(NoFeasiblePlanError, match="bits-per-weight budget"):
        pack_lm_head_block_split(torch.zeros(1, 256, dtype=torch.bfloat16))
    packed = pack_lm_head_block_split(torch.zeros(128, 256, dtype=torch.bfloat16))
    with pytest.raises(NoFeasiblePlanError, match="disjoint vocabulary-row shards"):
        build_lm_head_compiled_plan(packed, shard=ShardSpec(axis=1, local_count=128))
    with pytest.raises(NoFeasiblePlanError, match="shape limits"):
        build_lm_head_compiled_plan(
            packed, shard=ShardSpec(axis=0, local_count=BLOCK_SPLIT_MAX_N + 1)
        )
    with pytest.raises(NoFeasiblePlanError, match="numerical certificate"):
        build_lm_head_compiled_plan(replace(packed, avg_bpe=8.0))


@pytest.mark.parametrize("mode", ["fp32_fused_mufu", "exact_bf16_subnormal_guard"])
def test_cpu_softcap_rounding_and_saturation(mode) -> None:
    n, k = 128, 256
    cap = 1.0
    threshold = 0.0078125
    subnormal = 2.0**-133
    weight = torch.zeros(n, k, dtype=torch.bfloat16)
    weight[:9, 0] = torch.tensor(
        [
            subnormal,
            -subnormal,
            threshold - 2.0**-15,
            threshold,
            threshold + 2.0**-14,
            0.1079,
            0.7,
            11.0,
            -11.0,
        ],
        dtype=weight.dtype,
    )
    weight[5:7, 1] = 0.3
    packed = pack_lm_head_block_split(weight)
    plan = build_lm_head_compiled_plan(packed, softcap_mode=mode)
    x = weight.new_zeros((1, k))
    x[0, :2] = torch.tensor([1.0, 0.53515625])
    z = x.float() @ weight.float().T
    scaled = (z.bfloat16() / cap).bfloat16()
    expected_exact = (scaled.double().tanh().bfloat16() * cap).bfloat16()
    expected_fused = (z.double().tanh() * cap).bfloat16()
    assert not torch.equal(expected_exact, expected_fused)

    actual = run_lm_head_compiled_plan(plan, x, packed, softcap=cap)
    fused = mode == "fp32_fused_mufu"
    assert plan.witnesses[1].kind == ("bounded_rounding" if fused else "weak_bisim")
    torch.testing.assert_close(
        actual, expected_fused if fused else expected_exact, atol=0, rtol=0
    )
    torch.testing.assert_close(actual[0, :2], weight[:2, 0], atol=0, rtol=0)
    assert actual[0, 2:5].tolist() == weight[2:5, 0].tolist()
    assert actual[0, 7:9].tolist() == [cap, -cap]


@pytest.mark.parametrize("source_dtype", ["bf16", "fp32"])
def test_uncapped_softcap_mode_none_plan_and_fail_closed_runtime(
    source_dtype: str,
) -> None:
    n, k = 128, 256
    weight = torch.zeros(n, k, dtype=torch.float32)
    weight[:4, 0] = torch.tensor([0.25, -1.5, 42.0, -42.0])
    weight[:4, 1] = torch.tensor([0.5, 0.25, -0.5, 1.0])
    if source_dtype == "bf16":
        weight = weight.bfloat16()
    packed = pack_lm_head_block_split(weight, source_dtype=source_dtype)
    plan = build_lm_head_compiled_plan(
        packed,
        softcap_mode="none",
        tied_param_id="model.embed_tokens.weight",
    )
    plan.verify()

    assert plan.softcap_mode == "none"
    assert plan.contract.mandatory_features == ("cudagraph_safe",)
    assert len(plan.ir_graph.nodes) == 1
    assert plan.ir_graph.nodes[0].outputs == ["logits"]
    assert "projection" not in plan.ir_graph.values
    assert plan.witnesses[1].kind == "weak_bisim"
    assert plan.witnesses[1].eps_kl == 0.0

    x = torch.zeros((1, k), dtype=torch.bfloat16)
    x[0, :2] = torch.tensor([1.0, 0.5], dtype=torch.bfloat16)
    expected = (x.float() @ weight.float().T).bfloat16()
    actual = run_lm_head_compiled_plan(plan, x, packed, softcap=0.0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    with pytest.raises(NoFeasiblePlanError, match="outside the compiled plan"):
        run_lm_head_compiled_plan(plan, x, packed, softcap=30.0)
