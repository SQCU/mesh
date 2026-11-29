# SPDX-License-Identifier: Apache-2.0
"""Host coverage for the tiled BlockSplit ABI, numerics, and MeshIR admission."""

import struct
from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch
from mesh_compiler.codec_registry import (
    RAD_FWHT64_BASIS,
    OrthoKind,
    ShardSpec,
)
from mesh_compiler.fx_cuda_sass import (
    BlockSplitWireInput,
    lower_fx_graph_to_sm120_sass,
    verify_block_split_wire_basis,
)
from mesh_compiler.sm120_block_split_sass import build_block_split_tiled_sass_cubin
from mesh_compiler.sm120_runtime import block_split_tiled_bf16
from torch import fx


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_tiled_cubin_elf_and_barriers(rows: int, softcap: float) -> None:
    compiled = build_block_split_tiled_sass_cubin(rows, softcap)
    assert compiled.cubin[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", compiled.cubin, 18)[0] == 190
    assert compiled.required_block_dim == (128, 1, 1)
    assert compiled.smem_bytes == 1024 + 256 * 2 * rows
    assert compiled.bar_count == 1
    barriers = [i * 16 for i, line in enumerate(compiled.listing) if "BAR.SYNC" in line]
    assert len(barriers) == 6 and max(barriers) < min(compiled.exit_offsets)
    assert any("MUFU.TANH" in line for line in compiled.listing) == bool(softcap)
    assert ("softcap" in {p.name for p in compiled.param_layout.params}) == bool(
        softcap
    )


@pytest.mark.parametrize("m", [1, 4, 8, 16, 32, 48])
@pytest.mark.parametrize("k", [512, 2816, 5632])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_cpu_tiled_matches_dense_decoded_tiers(m: int, k: int, softcap: float) -> None:
    rng = torch.Generator().manual_seed(9123)
    # Exercise a partial FP8 tile, HP tail and the second 128-row scale tile.
    k_fp4, k_mid, k_hp, n = k - 256, 240, 16, 129
    x = (torch.randint(-8, 9, (m, k), generator=rng) / 16).bfloat16()
    perm = torch.randperm(k, generator=rng, dtype=torch.int32)
    nibbles = torch.randint(0, 16, (n, k_fp4), generator=rng, dtype=torch.uint8)
    packed = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
    sf = (torch.randint(1, 5, (n, k_fp4 // 16), generator=rng) / 2).to(
        torch.float8_e4m3fn
    )
    blocked_scales = torch.zeros((2, k_fp4 // 64, 32, 4, 4), dtype=torch.uint8)
    scale_bytes = sf.view(torch.uint8).unflatten(-1, (-1, 4))
    for row in range(n):
        blocked_scales[row // 128, :, row % 32, row % 128 // 32, :] = scale_bytes[row]
    inverse_global_scale = torch.tensor([2.0, 0.125])
    mid = torch.randint(-8, 9, (n, k_mid), generator=rng).to(torch.float8_e4m3fn)
    mid_scale = torch.full((1, n), 0.125)
    hp = (torch.randint(-8, 9, (n, k_hp), generator=rng) / 16).bfloat16()
    bias = (torch.randint(-4, 5, (n,), generator=rng) / 8).bfloat16()
    empty = torch.empty(0)

    i = range(64)
    hadamard = torch.tensor([[(-1.0) ** ((a & b).bit_count()) for b in i] for a in i])
    sign = torch.tensor(
        [2.0 * ((0x965A3C69A5C3695A >> j) & 1) - 1.0 for j in i]
    )
    acts = x[:, perm].float()
    bulk_act = (
        ((acts[:, :k_fp4].reshape(m, -1, 64) * sign) @ (hadamard / 8))
        .reshape(m, k_fp4)
        .bfloat16()
        .float()
    )
    fp4_table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    bulk = fp4_table[nibbles.long()] * sf.float().repeat_interleave(16, dim=1) / 4
    expected = (
        bulk_act @ bulk.T
        + acts[:, k_fp4 : k - k_hp] @ (mid.float() * mid_scale.T).T
        + acts[:, -k_hp:] @ hp.float().T
        + bias.float()
    )
    if softcap:
        expected = softcap * torch.tanh(expected / softcap)
    result = block_split_tiled_bf16(
        x,
        perm,
        packed,
        blocked_scales,
        inverse_global_scale,
        mid,
        mid_scale,
        empty,
        empty,
        hp,
        bias,
        k_fp4,
        k_mid,
        k_hp,
        -1,
        n,
        softcap,
    )
    torch.testing.assert_close(result, expected.bfloat16(), atol=0, rtol=0)


def test_wire_basis_requires_matching_coordinates_and_complete_blocks() -> None:
    basis = RAD_FWHT64_BASIS
    shard = ShardSpec(tp_size=2, tp_rank=1, local_start=256, local_count=256)
    identity = tuple(range(256))
    regrouped = list(identity)
    regrouped[63], regrouped[64] = regrouped[64], regrouped[63]

    def verify(
        source=basis, permutation=identity, source_shard=shard, tier_start=0
    ) -> bool:
        return verify_block_split_wire_basis(
            source,
            basis,
            permutation=permutation,
            upstream_shard=source_shard,
            block_split_shard=shard,
            tier_start=tier_start,
            tier_size=128,
        )

    assert verify()
    assert verify(tier_start=64)
    assert not verify(permutation=tuple(regrouped))
    assert not verify(tier_start=16)
    assert not verify(source_shard=replace(shard, tp_rank=0))
    assert not verify(source_shard=replace(shard, local_start=64))
    for changed in (
        replace(basis, kind=OrthoKind.ROPE),
        replace(basis, axis=0),
        replace(basis, block_size=32),
        replace(basis, block_origin=64),
        replace(basis, perm_id="reordered"),
        replace(basis, rad_sign_mask=0),
        replace(basis, norm_factor=1.0),
    ):
        assert not verify(source=changed)


def test_cpu_and_fake_admit_odd_k_and_large_output() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    n = 262144
    x = torch.tensor([[1, 2, 3]], dtype=torch.bfloat16)
    perm = torch.tensor([2, 0, 1], dtype=torch.int32)
    hp = torch.tensor([[1, 2, 4]], dtype=torch.bfloat16).repeat(n, 1)
    empty = torch.empty(0)
    inputs = (x, perm, empty, empty, empty, empty, empty, empty, empty, hp, empty)
    torch.testing.assert_close(
        block_split_tiled_bf16(*inputs, 0, 0, 3, -1, n), x.new_full((1, n), 13)
    )
    mode = FakeTensorMode()
    fake_inputs = tuple(mode.from_tensor(tensor) for tensor in inputs)
    with mode:
        output = block_split_tiled_bf16(*fake_inputs, 0, 0, 3, -1, n)
    assert output.shape == (1, n) and output.dtype == torch.bfloat16


@pytest.fixture(scope="module")
def native_op() -> Iterator[torch._ops.OpOverload]:
    # Mesh can exercise the ABI and fake dispatch even without vLLM installed.
    if hasattr(torch.ops.sm120, "block_split_linear"):
        yield torch.ops.sm120.block_split_linear.default
        return
    lib = torch.library.Library("sm120", "FRAGMENT")
    args = [f"Tensor t{i}" for i in range(11)] + [f"int i{i}" for i in range(5)]
    lib.define(f"block_split_linear({', '.join(args)}) -> Tensor")
    yield torch.ops.sm120.block_split_linear.default


def _block_split_graph(
    native_op: torch._ops.OpOverload, m: int, k: int, *, mid_codec: int = -1
) -> tuple[fx.Graph, fx.Node]:
    g = fx.Graph()
    inputs = [g.placeholder(f"arg{i}") for i in range(11)]
    inputs[0].meta["val"] = torch.empty((m, k), device="meta", dtype=torch.bfloat16)
    call = g.call_function(native_op, (*inputs, k - 320, 256, 64, mid_codec, 4096))
    call.meta["val"] = torch.empty((m, 4096), device="meta", dtype=torch.bfloat16)
    g.output(call)
    return g, call


@pytest.mark.parametrize("m", range(1, 49))
@pytest.mark.parametrize("k", [512, 5632])
def test_fx_lowers_and_certifies_each_regime(
    native_op: torch._ops.OpOverload, m: int, k: int
) -> None:
    g, _ = _block_split_graph(native_op, m, k)
    report = lower_fx_graph_to_sm120_sass(g)
    target = (
        torch.ops.vllm_sasser.block_split_gemv_bf16.default
        if m <= 4 and k <= 4096
        else torch.ops.vllm_sasser.block_split_tiled_bf16.default
    )
    call = next(n for n in g.nodes if n.target is target)
    certificate = call.meta["lowering_certificate"]
    assert certificate in report.certificates and certificate.uniform_barrier_ok
    assert "PassAutoBlockSplitLinear(rewrites=1)" in report.pass_log
    assert report.total_matches == 1
    if m > 16:
        profile = call.meta["implementation_profile"]
        assert profile.backend_kind == "sm120_certified_tc_cuda"
        assert certificate.workspace_scope_id == profile.recipe_id
    else:
        assert "implementation_profile" not in call.meta
    g.lint()


@pytest.mark.parametrize("regrouped", [False, True])
def test_fx_wire_bypass_uses_basis_proof(
    native_op: torch._ops.OpOverload, regrouped: bool
) -> None:
    m, k = 32, 512
    g, original = _block_split_graph(native_op, m, k, mid_codec=2)
    x, perm = original.args[:2]
    assert isinstance(x, fx.Node) and isinstance(perm, fx.Node)
    shard = ShardSpec(tp_size=2, tp_rank=1, local_start=k, local_count=k)
    x.meta["shard"] = shard
    indices = list(range(k))
    if regrouped:
        indices[255], indices[256] = indices[256], indices[255]
    perm.meta["block_split_perm_indices"] = tuple(indices)
    with g.inserting_before(original):
        packet = g.placeholder("wire_packet")
    packet.meta["val"] = torch.empty((m, 4 * 52), device="meta", dtype=torch.uint8)
    original.meta["block_split_wire"] = BlockSplitWireInput(
        packet, 2, RAD_FWHT64_BASIS, shard, 192, 256
    )
    report = lower_fx_graph_to_sm120_sass(g)
    assert report.matched_block_split_tiled == 1
    target = torch.ops.vllm_sasser.block_split_tiled_bf16.default
    call = next(n for n in g.nodes if n.target is target)
    if regrouped:
        assert len(call.args) == 17
    else:
        assert call.args[-2:] == (packet, 2)
    g.lint()


@pytest.mark.parametrize(("m", "codec"), [(16, 2), (32, 1), (48, -2), (49, -1)])
def test_fx_keeps_native_op_outside_admission(
    native_op: torch._ops.OpOverload, m: int, codec: int
) -> None:
    g, _ = _block_split_graph(native_op, m, 512, mid_codec=codec)
    assert lower_fx_graph_to_sm120_sass(g).total_matches == 0
    assert any(node.target is native_op for node in g.nodes)


def test_symbolic_m_keeps_runtime_regime_dispatch(
    native_op: torch._ops.OpOverload,
) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    g, call = _block_split_graph(native_op, 8, 5632)
    shape_env = ShapeEnv()
    m = shape_env.create_unbacked_symint()
    x = call.args[0]
    assert isinstance(x, fx.Node)
    with FakeTensorMode(shape_env=shape_env):
        x.meta["val"] = torch.empty((m, 5632), dtype=torch.bfloat16)
    assert lower_fx_graph_to_sm120_sass(g).matched_block_split_tiled == 1
    target = torch.ops.vllm_sasser.block_split_gemv_bf16.default
    lowered = next(n for n in g.nodes if n.target is target)
    assert lowered.kwargs["dynamic_max_tiled_m"] == 16
