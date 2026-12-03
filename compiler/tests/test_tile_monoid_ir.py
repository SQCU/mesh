# SPDX-License-Identifier: Apache-2.0
"""Parametric verification of Typed Tile-Monoid IR across SM120, Apple M5 Max, and synthetic hardware."""

from __future__ import annotations

import pytest

from mesh_compiler.algebra import (
    ALG_C0_COMM,
    ALG_C1_LIFTED,
    ALG_C2_INTERVAL,
    RED_AFFINE_SCAN_F32,
    RED_ONLINE_SOFTMAX_F32,
    RED_SUM_F32,
    REGISTRY as ALGEBRA_REGISTRY,
)
from mesh_compiler.einsum_ir import (
    ChunkedOnlineLSEContract,
    MixedTensorDomain,
    StratumSpec,
    StreamingSoftmaxContract,
    TensorAtom,
    parse_binary_einsum,
    select_streaming_softmax_schedule,
)
from mesh_compiler.hardware_model import (
    ComputeUnitArch,
    DieArch,
    HwOperand,
    M5_MAX_NODE,
    MmaUnitSpec,
    NodeArch,
    RTX_5090_NODE,
)
from mesh_compiler.tile_monoid_ir import (
    AffineGuard,
    AliasSlice,
    AppleAirTileBackend,
    AsyncOp,
    ClusterCollectiveSpec,
    CollectiveOp,
    CollectiveStageToken,
    LinearTypestateError,
    SM120TileBackend,
    TileRegion,
    TileStageToken,
    WIRE_CODEC_HAD6_PK,
    WIRE_CODEC_HAD8_GATHER,
    affine_scan_monoid,
    compile_tile_monoid_program,
    derive_row_reduce_xor_masks_from_morphism,
    lift_chunked_lse_to_tile_ir,
    lift_einsum_contract_to_tile_ir,
    lift_streaming_softmax_to_tile_ir,
    solve_zero_conflict_swizzle,
    verify_disjoint_aliases,
    verify_linear_collective_tokens,
    verify_linear_tokens,
)


# Synthetic 64-lane / 16-bank accelerator proving ZERO CUDA/Metal assumptions leak into IR passes!
_GENERIC_CU = ComputeUnitArch(
    reg_file_bytes=256 * 1024,
    max_regs_per_thread=255,
    reg_alloc_granularity=8,
    sram_bytes=64 * 1024,
    reserved_sram_bytes=0,
    sram_banks=16,
    sram_bank_width_bytes=4,
    sram_bw_bytes_per_cycle=64.0,
    l1_bytes=64 * 1024,
    cacheline_bytes=128,
    sector_bytes=32,
    warp_size=64,
    warp_schedulers=4,
    max_warps_per_cu=32,
    max_threads_per_tg=512,
    max_resident_tgs_per_cu=4,
    alu_f32_ops_per_cycle=128.0,
    alu_int_ops_per_cycle=64.0,
    sfu_ops_per_cycle=32.0,
    mma_units=(
        MmaUnitSpec(HwOperand.BF16, 16, 16, 16, 2048.0),
        MmaUnitSpec(HwOperand.I8, 16, 16, 32, 4096.0),
    ),
    uniform_reg_count=64,
)
GENERIC_TILE_NODE = NodeArch(
    sku_id="generic_64lane_tile_node",
    backend="generic_tile",
    dies=(
        DieArch(
            cu=_GENERIC_CU,
            cus_per_die=64,
            subdivisions=4,
            l2_partitions=8,
            l2_bytes=64 * 1024 * 1024,
            l2_bw_gbs=4096.0,
            coherence_line_bytes=128,
            dram_bytes=64 * 1024 * 1024 * 1024,
            dram_bw_gbs=2048.0,
            clock_ghz=2.0,
        ),
    ),
    mem_bw_efficiency=0.85,
    launch_alpha_us=3.0,
)


def _sample_attn(Q: int = 32, KV: int = 4096, D: int = 128, causal: bool = False) -> StreamingSoftmaxContract:
    return StreamingSoftmaxContract(
        batch_dims=(1, 8),
        batch_strides_q=(8 * Q * D, Q * D),
        batch_strides_k=(8 * KV * D, KV * D),
        batch_strides_v=(8 * KV * D, KV * D),
        batch_strides_o=(8 * Q * D, Q * D),
        Q_len=Q,
        KV_len=KV,
        D_k=D,
        D_v=D,
        stride_q_m=D,
        stride_q_d=1,
        stride_k_l=D,
        stride_k_d=1,
        stride_v_l=D,
        stride_v_d=1,
        stride_o_m=D,
        stride_o_d=1,
        scale=D ** -0.5,
        causal=causal,
        q_domain=MixedTensorDomain.uniform(D, TensorAtom.INT8_SYM, scale_group=-1),
        k_domain=MixedTensorDomain.uniform(D, TensorAtom.INT8_SYM, scale_group=-1),
        v_domain=MixedTensorDomain.uniform(D, TensorAtom.BF16),
    )


@pytest.mark.parametrize("node", [RTX_5090_NODE, M5_MAX_NODE, GENERIC_TILE_NODE])
def test_parametric_attention_monoid_and_splitkv(node: NodeArch) -> None:
    """Single StreamingSoftmaxContract compiles cleanly across SM120, M5 Max, and synthetic 64-lane HW."""
    sc = _sample_attn(Q=32, KV=4096, D=128, causal=False)
    prog = compile_tile_monoid_program(lift_streaming_softmax_to_tile_ir(sc), node)
    assert prog.fold.monoid.alg_class == ALG_C1_LIFTED
    assert prog.selected_plan is not None
    assert len(prog.pareto_frontier) >= 1
    # Small Q (8 TGs) + long KV (4096) triggers PassFactorMonoidFold Split-KV on every target!
    assert prog.fold.split_factor > 1
    assert prog.fold.requires_combine is True
    assert prog.sram_layouts
    assert prog.async_schedule
    verify_linear_tokens(prog.async_schedule)
    verify_disjoint_aliases(prog.alias_slices)


@pytest.mark.parametrize("node", [RTX_5090_NODE, M5_MAX_NODE, GENERIC_TILE_NODE])
def test_multi_stratum_gemm_and_chunked_lse(node: NodeArch) -> None:
    """Multi-stratum BlockSplit GEMM (C0) and Chunked LSE (C1) compile through the exact same 6 passes."""
    dom_a = MixedTensorDomain(
        strata=(
            StratumSpec(0, 64, TensorAtom.BF16, buf_slot=0),
            StratumSpec(64, 4032, TensorAtom.INT8_SYM, scale_group=-1, buf_slot=1, scale_slot=2),
        )
    )
    ec = parse_binary_einsum("mk,nk->mn", (256, 4096), (4096, 4096))
    assert ec is not None
    from dataclasses import replace as _dc_replace

    ec_mx = _dc_replace(ec, a_domain=dom_a, b_domain=dom_a)
    g_prog = compile_tile_monoid_program(lift_einsum_contract_to_tile_ir(ec_mx), node)
    assert g_prog.fold.monoid.alg_class == ALG_C0_COMM
    c0 = g_prog.fold.body[0]
    assert len(c0.stratum_ops) == 2
    assert c0.stratum_ops[0].hw_operand == HwOperand.BF16
    assert c0.stratum_ops[1].hw_operand == HwOperand.I8
    assert g_prog.selected_plan is not None

    ce = ChunkedOnlineLSEContract(N=128, D=2048, V=32768, compute_atom=TensorAtom.BF16)
    ce_prog = compile_tile_monoid_program(lift_chunked_lse_to_tile_ir(ce), node)
    assert ce_prog.fold.monoid.alg_class == ALG_C1_LIFTED
    assert ce_prog.selected_plan is not None


def test_affine_domain_splitting_causal_and_window() -> None:
    """PassSplitAffineDomains classifies causal tiles into INTERIOR / BOUNDARY / EMPTY."""
    g = AffineGuard.combine(AffineGuard.bounds(256), AffineGuard.causal(diag=1))
    assert g.evaluate_tile(128, 192, 0, 64) == TileRegion.INTERIOR
    assert g.evaluate_tile(128, 192, 128, 192) == TileRegion.BOUNDARY
    assert g.evaluate_tile(128, 192, 192, 256) == TileRegion.EMPTY


def test_closed_form_swizzle_eliminates_bank_conflicts() -> None:
    """GF(2)^k XOR swizzle solver yields provably 1-way (conflict-free) layouts on 32-bank SMEM."""
    bits, base, shift, deg = solve_zero_conflict_swizzle(row_bytes=128, sram_banks=32, bank_width_bytes=4)
    assert deg == 1
    assert bits >= 2


def test_linear_typestate_rejects_races_and_overlapping_aliases() -> None:
    """Leaked or double-awaited TileStageTokens and overlapping live aliases fail statically."""
    tok = TileStageToken("t0", stage_id=0, phase_bit=0, buf_name="s0", byte_offset=0, byte_len=4096)
    with pytest.raises(LinearTypestateError):
        verify_linear_tokens([AsyncOp("async_load", tok)])  # leaked token!
    with pytest.raises(LinearTypestateError):
        verify_linear_tokens([AsyncOp("async_load", tok), AsyncOp("await_token", tok), AsyncOp("await_token", tok)])
    with pytest.raises(LinearTypestateError):
        verify_disjoint_aliases([
            AliasSlice("reg", "a", 0, 128, 0, 3),
            AliasSlice("reg", "b", 64, 128, 2, 5),  # overlaps bytes [64,128) and time [2,3)!
        ])


def test_row_reduce_masks_derived_from_mma_morphism() -> None:
    """SM120 (4-lane rows) -> (1, 2) and Apple simdgroup (8-lane rows) -> (1, 2, 4) mechanically."""
    sm = SM120TileBackend()
    ap = AppleAirTileBackend()
    assert sm.derive_row_reduce_xor_masks(RTX_5090_NODE.primary_cu.mma_units[0]) == (1, 2)
    assert ap.derive_row_reduce_xor_masks(M5_MAX_NODE.primary_cu.mma_units[0]) == (1, 2, 4)
    # 64-lane synthetic GPU with 16-lane rows -> (1, 2, 4, 8)
    masks_64 = derive_row_reduce_xor_masks_from_morphism(64, lambda lane: ((lane // 16, lane % 16),))
    assert masks_64 == (1, 2, 4, 8)
    assert affine_scan_monoid(64).alg_class == ALG_C2_INTERVAL


def test_select_streaming_softmax_schedule_delegates_to_tile_monoid_ir() -> None:
    """select_streaming_softmax_schedule attaches elaborated TileMonoidProgram & Split-KV."""
    sc = _sample_attn(Q=32, KV=4096, D=128, causal=False)
    sched_air = select_streaming_softmax_schedule(sc, target="apple_air")
    sched_sm = select_streaming_softmax_schedule(sc, target="sm120_sass")
    assert sched_air.tile_program is not None
    assert sched_sm.tile_program is not None
    assert sched_air.split_kv > 1
    assert sched_sm.split_kv > 1


@pytest.mark.parametrize("node", [RTX_5090_NODE, M5_MAX_NODE, GENERIC_TILE_NODE])
def test_three_level_monoid_and_async_network_collectives(node: NodeArch) -> None:
    """Level-2 async network collectives (C0 TP Linear-Publish, C1 CP-Softmax, C2 Scan) verify linearly."""
    ec = parse_binary_einsum("mk,nk->mn", (256, 4096), (4096, 4096))
    assert ec is not None
    c0_spec = ClusterCollectiveSpec(
        world_size=4, rank=0, group_name="tp4", transport="pcie_p2p",
        alg_op=ALGEBRA_REGISTRY[RED_SUM_F32], wire_codec=WIRE_CODEC_HAD6_PK,
    )
    prog_c0 = compile_tile_monoid_program(lift_einsum_contract_to_tile_ir(ec), node, collective=c0_spec)
    assert prog_c0.collective_spec is not None
    assert prog_c0.collective_spec.pipeline_tiles >= 2
    assert len(prog_c0.collective_schedule) == 2 * prog_c0.collective_spec.pipeline_tiles
    verify_linear_collective_tokens(prog_c0.collective_schedule)
    assert prog_c0.est_exposed_comm_us > 0.0

    sc = _sample_attn(Q=64, KV=4096, D=128, causal=False)
    c1_spec = ClusterCollectiveSpec(
        world_size=4, rank=1, group_name="cp4", transport="tb5_rdma",
        alg_op=ALGEBRA_REGISTRY[RED_ONLINE_SOFTMAX_F32], wire_codec=WIRE_CODEC_HAD6_PK,
        link_bw_gbs=10.0,
    )
    prog_c1 = compile_tile_monoid_program(lift_streaming_softmax_to_tile_ir(sc), node, collective=c1_spec)
    verify_linear_collective_tokens(prog_c1.collective_schedule)
    assert prog_c1.collective_schedule[0].token.alg_class == ALG_C1_LIFTED


def test_linear_collective_typestate_rejects_leaks_and_c2_interval_gaps() -> None:
    """verify_linear_collective_tokens catches leaked RDMA pushes and non-contiguous C2 intervals."""
    t0 = CollectiveStageToken("g_t0", "g", 0, 0, WIRE_CODEC_HAD6_PK, ALG_C2_INTERVAL, RED_AFFINE_SCAN_F32, 1024, 0, 32)
    t1_bad = CollectiveStageToken("g_t1", "g", 1, 1, WIRE_CODEC_HAD6_PK, ALG_C2_INTERVAL, RED_AFFINE_SCAN_F32, 1024, 48, 64)
    with pytest.raises(LinearTypestateError):
        verify_linear_collective_tokens([CollectiveOp("publish_tile", t0)])  # leaked
    with pytest.raises(LinearTypestateError):
        verify_linear_collective_tokens([
            CollectiveOp("publish_tile", t0),
            CollectiveOp("publish_tile", t1_bad),
            CollectiveOp("await_collective", t0),
            CollectiveOp("await_collective", t1_bad),  # gap [32, 48) forbidden for ALG_C2_INTERVAL!
        ])


def test_sm120_mesh_graph_lowers_world_size_collectives_via_collective_tokens() -> None:
    """CompiledSM120MeshGraph lowers MG_OP_LINEAR_PUBLISH and MG_OP_ALLREDUCE (ws=4) with HAD6_PK bindings."""
    from mesh_compiler.numerics_ir import (
        IRNode,
        IRValue,
        MG_DTYPE_BF16,
        MG_OP_ALLREDUCE,
        MG_OP_LINEAR_PUBLISH,
        MeshIRGraph,
    )
    from mesh_compiler.sm120_einsum_backend import CompiledSM120MeshGraph

    g = MeshIRGraph(nodes=[], values={})
    g.values["x"] = IRValue("x", (128, 512), MG_DTYPE_BF16, 128 * 512 * 2)
    g.values["w"] = IRValue("w", (512, 512), MG_DTYPE_BF16, 512 * 512 * 2)
    g.values["y"] = IRValue("y", (128, 512), MG_DTYPE_BF16, 128 * 512 * 2)
    g.values["z"] = IRValue("z", (128, 512), MG_DTYPE_BF16, 128 * 512 * 2)
    g.nodes.append(IRNode(MG_OP_LINEAR_PUBLISH, MG_DTYPE_BF16, ["x", "w"], ["y"], u=[128, 512, 512, 0, 0, 0, 0, 0]))
    g.nodes.append(
        IRNode(
            MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["y"], ["z"],
            u=[0, 128, 512, 0, 0, 0, 0, 0],
            attrs={"alg_class": ALG_C1_LIFTED, "wire_codec": "had6_pk"},
        )
    )
    g.pass_log.extend(["PassFuseEinsumAndStreamingChains", "PassSynthesizeBlockSplitDomains"])

    compiled = CompiledSM120MeshGraph(g, world_size=4, rank=0, wire_codec="had6_pk")
    assert len(compiled.collective_bindings) == 2
    b0, b1 = compiled.collective_bindings
    assert b0.kind == "linear_publish"
    assert b0.alg_class == ALG_C0_COMM
    assert b0.native_push_symbol == "sm120_ep_ipc_combine_push_had6_pk"
    assert b0.native_wait_symbol == "sm120_ep_ipc_combine_wait_add_had6_pk"
    verify_linear_collective_tokens(b0.collective_schedule)
    assert b1.kind == "cp_softmax"
    assert b1.alg_class == ALG_C1_LIFTED
    assert b1.native_push_symbol == "sm120_cp_softmax_p2p_push_had6_pk"
    assert b1.native_wait_symbol == "sm120_cp_softmax_p2p_wait_merge_had6_pk"
    verify_linear_collective_tokens(b1.collective_schedule)
    assert compiled.total_exposed_comm_us > 0.0

