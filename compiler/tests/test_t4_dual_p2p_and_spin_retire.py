# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""T4 unit & structural tests: Product-monoid coalescing, Stage 4a/4b ELF64 & Retire."""

from __future__ import annotations

import copy
import struct

import torch
import torch.fx as fx

from mesh_compiler.codec_registry import EquivalenceWitness
from mesh_compiler.fx_cuda_sass import (
    MG_OP_DUAL_CROSSING_NORM,
    SM120_OP_DUAL_P2P_AR_NORM_POST_FFN,
    SM120_OP_POST_FFN_CHAIN,
    PassBuildPartialOrderAndEffects,
    PassCoalesceParallelCollectivesAndNorms,
    SasserCompileConfig,
    compile_fx_cuda_sass,
    lift_fx_to_mesh_ir,
    lower_fx_graph_to_sm120_sass,
    run_sm120_ir_pipeline,
)
from mesh_compiler.numerics_ir import (
    ALG_C0_COMM,
    CollectiveEffect,
    EffectSpec,
    IRNode,
    IRValue,
    MG_DTYPE_BF16,
    MG_EW_ADD,
    MG_EW_MUL,
    MG_OP_ALLREDUCE,
    MG_OP_ELEMENTWISE,
    MG_OP_PARALLEL_FORK,
    MG_OP_PARALLEL_JOIN,
    MG_OP_RMS_NORM,
    MeshIRGraph,
)
from mesh_compiler.sm120_glue_sass import (
    build_dual_p2p_ar_norm_post_ffn_bf16_cubin,
    build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin,
    build_stage_dual_p2p_slot_bf16_cubin,
    build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin,
    build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin,
    dual_p2p_smem_bytes,
)
from mesh_compiler.sm120_isa import CmpOp
from mesh_compiler.sm120_runtime import (
    dual_p2p_ar_norm_post_ffn_bf16,
    dual_p2p_ar_norm_post_ffn_spin_bf16,
    post_ffn_fused_chain_bf16,
    tp2_group_dual_p2p_ar_norm_post_ffn_bf16,
    tp2_p2p_ar_rmsnorm_monotonic_spin_bf16,
)

try:
    import vllm.distributed.parallel_state  # noqa: F401
    import vllm.model_executor.layers.parallel_branch  # noqa: F401
except Exception:
    pass

# Register mesh/vllm custom ops on torch.ops if running standalone without vLLM init.
if not hasattr(torch.ops, "mesh") or not hasattr(torch.ops.mesh, "rms_norm"):

    @torch.library.custom_op("mesh::rms_norm", mutates_args=())
    def _test_rms_norm(
        x: torch.Tensor, weight: torch.Tensor, epsilon: float
    ) -> torch.Tensor:
        xf = x.float()
        return (
            xf
            * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(epsilon))
            * weight.float()
        ).to(x.dtype)

    @_test_rms_norm.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
        return torch.empty_like(x)


if not hasattr(torch.ops, "mesh") or not hasattr(torch.ops.mesh, "parallel_fork"):

    @torch.library.custom_op("mesh::parallel_fork", mutates_args=())
    def _test_parallel_fork(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    @_test_parallel_fork.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)


if not hasattr(torch.ops, "mesh") or not hasattr(torch.ops.mesh, "parallel_join"):

    @torch.library.custom_op("mesh::parallel_join", mutates_args=())
    def _test_parallel_join(h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        return h1 + h2

    @_test_parallel_join.register_fake
    def _(h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(h1)


if not hasattr(torch.ops, "vllm") or not hasattr(torch.ops.vllm, "all_reduce"):

    @torch.library.custom_op("vllm::all_reduce", mutates_args=())
    def _test_vllm_all_reduce(x: torch.Tensor, group_name: str) -> torch.Tensor:
        return x.clone()

    @_test_vllm_all_reduce.register_fake
    def _(x: torch.Tensor, group_name: str) -> torch.Tensor:
        return torch.empty_like(x)


def _extract_text_section(cubin: bytes, fn_name: str) -> bytes:
    """Parse ELF64 section headers to locate exact `.text.<fn_name>` payload."""
    assert cubin[:4] == b"\x7fELF"
    e_shoff, _e_flags, _ehsz, _phent, _phnum, e_shent, e_shnum, e_shstrndx = (
        struct.unpack_from("<QIHHHHHH", cubin, 40)
    )
    shstr_hdr = struct.unpack_from("<IIQQQQIIQQ", cubin, e_shoff + e_shstrndx * e_shent)
    shstr = cubin[shstr_hdr[4] : shstr_hdr[4] + shstr_hdr[5]]
    target = f".text.{fn_name}".encode("ascii")
    for idx in range(e_shnum):
        hdr = struct.unpack_from("<IIQQQQIIQQ", cubin, e_shoff + idx * e_shent)
        nm_off = hdr[0]
        nm_end = shstr.index(0, nm_off)
        if shstr[nm_off:nm_end] == target:
            return cubin[hdr[4] : hdr[4] + hdr[5]]
    raise KeyError(f"Section {target!r} not found in ELF64 cubin")


def _decode_text_words(text_bytes: bytes) -> list[tuple[int, int]]:
    assert len(text_bytes) % 16 == 0
    return [
        struct.unpack_from("<QQ", text_bytes, off)
        for off in range(0, len(text_bytes), 16)
    ]


def _make_dual_ar_fx_graph(
    *,
    m: int = 2,
    h: int = 128,
    explicit_p2p: bool = False,
    use_fork_join: bool = True,
    with_scalar: bool = True,
    with_next_norm: bool = True,
    with_target_layer_tap: bool = True,
    group_a: str = "tp:0",
    group_b: str = "tp:0",
    ranks_a: tuple[int, ...] = (0, 1),
    ranks_b: tuple[int, ...] = (0, 1),
) -> fx.Graph:
    g = fx.Graph()
    dt = torch.bfloat16

    def _ph(name: str, shape: tuple[int, ...], p_dt: torch.dtype = dt) -> fx.Node:
        n = g.placeholder(name)
        n.meta["val"] = torch.empty(shape, dtype=p_dt)
        return n

    res = _ph("res", (m, h))
    w_mlp = _ph("w_mlp", (h, h))
    w_moe = _ph("w_moe", (h, h))
    w1 = _ph("w1", (h,))
    w2 = _ph("w2", (h,))
    w_post = _ph("w_post", (h,))
    scalar = _ph("scalar", (1,)) if with_scalar else None
    w_next = _ph("w_next", (h,)) if with_next_norm else None
    h1_peer = _ph("h1_peer", (m, h)) if explicit_p2p else None
    h2_peer = _ph("h2_peer", (m, h)) if explicit_p2p else None

    b_in = (
        g.call_function(torch.ops.mesh.parallel_fork.default, args=(res,))
        if use_fork_join
        else res
    )
    if use_fork_join:
        b_in.meta["val"] = torch.empty((m, h), dtype=dt)

    h1_part = g.call_function(torch.nn.functional.linear, args=(b_in, w_mlp))
    h1_part.meta["val"] = torch.empty((m, h), dtype=dt)
    if explicit_p2p:
        ar1 = g.call_function(
            torch.ops.vllm_sasser.p2p_peer_reduce.default, args=(h1_part, h1_peer)
        )
        ar1.meta["group_name"] = group_a
        ar1.meta["group_ranks"] = ranks_a
    else:
        ar1 = g.call_function(
            torch.ops.vllm.all_reduce.default, args=(h1_part, group_a)
        )
        ar1.meta["group_ranks"] = ranks_a
    ar1.meta["val"] = torch.empty((m, h), dtype=dt)
    n1 = g.call_function(torch.ops.mesh.rms_norm.default, args=(ar1, w1, 1e-6))
    n1.meta["val"] = torch.empty((m, h), dtype=dt)

    h2_part = g.call_function(torch.nn.functional.linear, args=(res, w_moe))
    h2_part.meta["val"] = torch.empty((m, h), dtype=dt)
    if explicit_p2p:
        ar2 = g.call_function(
            torch.ops.vllm_sasser.p2p_peer_reduce.default, args=(h2_part, h2_peer)
        )
        ar2.meta["group_name"] = group_b
        ar2.meta["group_ranks"] = ranks_b
    else:
        ar2 = g.call_function(
            torch.ops.vllm.all_reduce.default, args=(h2_part, group_b)
        )
        ar2.meta["group_ranks"] = ranks_b
    ar2.meta["val"] = torch.empty((m, h), dtype=dt)
    n2 = g.call_function(torch.ops.mesh.rms_norm.default, args=(ar2, w2, 1e-6))
    n2.meta["val"] = torch.empty((m, h), dtype=dt)

    if use_fork_join:
        joined = g.call_function(torch.ops.mesh.parallel_join.default, args=(n1, n2))
    else:
        joined = g.call_function(torch.ops.aten.add.Tensor, args=(n1, n2))
    joined.meta["val"] = torch.empty((m, h), dtype=dt)

    post_n = g.call_function(
        torch.ops.mesh.rms_norm.default, args=(joined, w_post, 1e-6)
    )
    post_n.meta["val"] = torch.empty((m, h), dtype=dt)
    res_add = g.call_function(torch.ops.aten.add.Tensor, args=(post_n, res))
    res_add.meta["val"] = torch.empty((m, h), dtype=dt)

    if scalar is not None:
        final_h = g.call_function(torch.ops.aten.mul.Tensor, args=(res_add, scalar))
        final_h.meta["val"] = torch.empty((m, h), dtype=dt)
    else:
        final_h = res_add

    if with_target_layer_tap:
        # Simulate _capture_layer_state / layer output reading raw hidden_states
        # BEFORE Layer L+1 input_layernorm (dual-user fanout).
        raw_tap = final_h
    else:
        raw_tap = None

    if w_next is not None:
        next_n = g.call_function(
            torch.ops.mesh.rms_norm.default, args=(final_h, w_next, 1e-6)
        )
        next_n.meta["val"] = torch.empty((m, h), dtype=dt)
        outs = (raw_tap, next_n) if raw_tap is not None else next_n
    else:
        outs = final_h

    g.output(outs)
    g.lint()
    return g


def test_pass_coalesce_explicit_and_group_dual_ar_with_target_layers_fanout() -> None:
    """Coalesce 2 ALG_C0_COMM ARs + dual norms + post-FFN + next norm preserving raw fanout."""
    cfg = SasserCompileConfig(require_sm120_device=False)

    # 1. Explicit TP2 P2P dual-payload path (Stage 4a op + exact parity on CPU ref)
    g_p2p = _make_dual_ar_fx_graph(
        m=2, h=128, explicit_p2p=True, use_fork_join=True, with_target_layer_tap=True
    )
    ir_graph, _ = lift_fx_to_mesh_ir(g_p2p)
    ir_graph, _arena = run_sm120_ir_pipeline(ir_graph, cfg)

    coalesced_nodes = [n for n in ir_graph.nodes if n.kind == MG_OP_DUAL_CROSSING_NORM]
    assert len(coalesced_nodes) == 1
    cn = coalesced_nodes[0]
    assert cn.attrs["sm120_op"] == SM120_OP_DUAL_P2P_AR_NORM_POST_FFN
    assert cn.cert is not None
    assert cn.cert.uniform_barrier_ok is True
    assert cn.cert.p2p_sync_cert is not None
    assert cn.cert.p2p_sync_cert["retire_verified"] is True
    assert cn.cert.p2p_sync_cert["n_slots"] == 2
    assert cn.cert.p2p_sync_cert["generation_cmp"] == "eq"
    assert any(
        isinstance(w, EquivalenceWitness)
        and w.kind == "weak_bisim"
        and w.rule == "product_monoid_ar_coalesce"
        for w in cn.cert.witnesses
    )
    assert any(
        isinstance(w, EquivalenceWitness)
        and w.kind == "bounded_rounding"
        and w.rule == "post_ffn_fp32_contract"
        and "next_input_norm_bf16" in w.cast_points
        for w in cn.cert.witnesses
    )

    compiled_gm, rep = compile_fx_cuda_sass(
        fx.GraphModule(torch.nn.Module(), g_p2p), cfg
    )
    assert rep.matched_dual_p2p_post_ffn == 1
    assert rep.matched_skinny_gemv == 2
    assert rep.rejected_ops == 0
    targets = [n.target for n in compiled_gm.graph.nodes if n.op == "call_function"]
    assert torch.ops.vllm_sasser.dual_p2p_ar_norm_post_ffn_bf16.default in targets
    assert torch.ops.vllm_sasser.skinny_gemv_bf16.default in targets
    assert torch.ops.mesh.parallel_fork.default not in targets
    assert torch.ops.mesh.parallel_join.default not in targets

    # Verify Stage 4a dual_p2p_ar_norm_post_ffn_bf16 parity under armed EagerPyTorchGuardMode
    torch.manual_seed(0)
    res_t = torch.randn(2, 128, dtype=torch.bfloat16)
    w_mlp_t = torch.randn(128, 128, dtype=torch.bfloat16)
    w_moe_t = torch.randn(128, 128, dtype=torch.bfloat16)
    w1_t = torch.randn(128, dtype=torch.bfloat16)
    w2_t = torch.randn(128, dtype=torch.bfloat16)
    w_post_t = torch.randn(128, dtype=torch.bfloat16)
    scalar_t = torch.tensor([0.85], dtype=torch.bfloat16)
    w_next_t = torch.randn(128, dtype=torch.bfloat16)
    h1_peer_t = torch.randn(2, 128, dtype=torch.bfloat16)
    h2_peer_t = torch.randn(2, 128, dtype=torch.bfloat16)

    h1_part_t = torch.from_numpy(res_t.float().numpy() @ w_mlp_t.float().numpy().T).to(torch.bfloat16)
    h2_part_t = torch.from_numpy(res_t.float().numpy() @ w_moe_t.float().numpy().T).to(torch.bfloat16)
    ar1_ref = torch.ops.vllm_sasser.p2p_peer_reduce.default(h1_part_t, h1_peer_t)
    ar2_ref = torch.ops.vllm_sasser.p2p_peer_reduce.default(h2_part_t, h2_peer_t)
    n1_ref = torch.ops.mesh.rms_norm.default(ar1_ref, w1_t, 1e-6)
    n2_ref = torch.ops.mesh.rms_norm.default(ar2_ref, w2_t, 1e-6)
    post_ref = torch.ops.mesh.rms_norm.default(n1_ref + n2_ref, w_post_t, 1e-6)
    ref_raw = (post_ref + res_t) * scalar_t
    ref_next = torch.ops.mesh.rms_norm.default(ref_raw, w_next_t, 1e-6)

    got_raw, got_next = dual_p2p_ar_norm_post_ffn_bf16(
        h1_part_t,
        h1_peer_t,
        h2_part_t,
        h2_peer_t,
        res_t,
        w1_t,
        w2_t,
        w_post_t,
        scalar_t,
        w_next_t,
        1e-6,
    )
    assert torch.allclose(got_raw.float(), ref_raw.float(), atol=5e-2, rtol=2e-2)
    assert torch.allclose(got_next.float(), ref_next.float(), atol=1e-1, rtol=2e-2)

    # 2. Traceable sibling mlp || moe WITHOUT parallel_fork/join using vllm::all_reduce
    g_seq = _make_dual_ar_fx_graph(
        m=2,
        h=128,
        explicit_p2p=False,
        use_fork_join=False,
        with_scalar=False,
        with_next_norm=True,
        with_target_layer_tap=True,
    )
    rep_seq = lower_fx_graph_to_sm120_sass(g_seq, cfg)
    assert rep_seq.matched_dual_p2p_post_ffn == 1
    seq_targets = [n.target for n in g_seq.nodes if n.op == "call_function"]
    assert torch.ops.vllm_sasser.tp2_group_dual_p2p_ar_norm_post_ffn_bf16.default in seq_targets
    assert torch.ops.vllm.all_reduce.default not in seq_targets


def test_pass_coalesce_rejects_mismatched_groups_dependent_branches_and_observers() -> None:
    """Fail closed on group mismatch, non-independent branches, and escaping observers."""
    cfg = SasserCompileConfig(require_sm120_device=False)

    # 1. Mismatched group_name or group_ranks -> MUST NOT coalesce
    g_bad_name = _make_dual_ar_fx_graph(
        explicit_p2p=False, group_a="tp:0", group_b="tp:1"
    )
    ir_bad_name, _ = run_sm120_ir_pipeline(lift_fx_to_mesh_ir(g_bad_name)[0], cfg)
    assert not any(n.kind == MG_OP_DUAL_CROSSING_NORM for n in ir_bad_name.nodes)

    g_bad_ranks = _make_dual_ar_fx_graph(
        explicit_p2p=False,
        group_a="tp:0",
        group_b="tp:0",
        ranks_a=(0, 1),
        ranks_b=(0, 2),
    )
    ir_bad_ranks, _ = run_sm120_ir_pipeline(lift_fx_to_mesh_ir(g_bad_ranks)[0], cfg)
    assert not any(n.kind == MG_OP_DUAL_CROSSING_NORM for n in ir_bad_ranks.nodes)

    # 2. Dependent branches (ar2 depends on branch 1 inside FORK..JOIN) -> MUST NOT coalesce
    def _tval(name: str, h: int = 128) -> IRValue:
        return IRValue(name=name, shape=(2, h), mg_dtype=MG_DTYPE_BF16, nbytes=2 * h * 2)

    vals = {
        "x": IRValue("x", (2, 128), MG_DTYPE_BF16, 512, is_persistent=True),
        "w1": IRValue("w1", (128,), MG_DTYPE_BF16, 256, is_persistent=True),
        "w2": IRValue("w2", (128,), MG_DTYPE_BF16, 256, is_persistent=True),
        "w_post": IRValue("w_post", (128,), MG_DTYPE_BF16, 256, is_persistent=True),
        "b1": _tval("b1"),
        "ar1": _tval("ar1"),
        "n1": _tval("n1"),
        "ar2": _tval("ar2"),
        "n2": _tval("n2"),
        "j": _tval("j"),
        "np": _tval("np"),
        "out": IRValue("out", (2, 128), MG_DTYPE_BF16, 512, is_persistent=True),
    }
    coll = CollectiveEffect("allreduce", ALG_C0_COMM, 0, (0, 1), "tp:0")
    dep_nodes = [
        IRNode(MG_OP_PARALLEL_FORK, MG_DTYPE_BF16, ["x"], [], region_id=1),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["x", "x"], ["b1"], u=[0, MG_EW_ADD, 0, 0, 0, 0, 0, 0], region_id=1, branch_id=1),
        IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["b1"], ["ar1"], region_id=1, branch_id=1, effects=EffectSpec(reads=("b1",), writes=("ar1",), collective=coll), attrs={"group_name": "tp:0", "group_ranks": (0, 1)}),
        # Branch 2 illegally reads `b1` written in Branch 1!
        IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["b1"], ["ar2"], region_id=1, branch_id=2, effects=EffectSpec(reads=("b1",), writes=("ar2",), collective=coll), attrs={"group_name": "tp:0", "group_ranks": (0, 1)}),
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["ar1", None, "w1"], ["n1"], u=[2, 128, 0, 0, 0, 0, 0, 0], f=[1e-6, 0, 0, 0], region_id=1, branch_id=1),
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["ar2", None, "w2"], ["n2"], u=[2, 128, 0, 0, 0, 0, 0, 0], f=[1e-6, 0, 0, 0], region_id=1, branch_id=2),
        IRNode(MG_OP_PARALLEL_JOIN, MG_DTYPE_BF16, ["n1", "n2"], ["j"], region_id=1),
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["j", None, "w_post"], ["np"], u=[2, 128, 0, 0, 0, 0, 0, 0], f=[1e-6, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["np", "x"], ["out"], u=[0, MG_EW_ADD, 0, 0, 0, 0, 0, 0]),
    ]
    g_dep = MeshIRGraph(nodes=dep_nodes, values=dict(vals))
    PassBuildPartialOrderAndEffects().run(g_dep)
    assert g_dep.are_independent(2, 3) is True
    # Wait: ar2 also reads b1 (written by node 1), so node 1 -> node 3 AND node 1 -> node 2.
    # Make node 3 causally depend on ar1 directly (`reads=("ar1",)`) OR write shared scratch!
    dep_nodes_2 = list(dep_nodes)
    dep_nodes_2[3] = IRNode(
        MG_OP_ALLREDUCE,
        MG_DTYPE_BF16,
        ["ar1"],
        ["ar2"],
        region_id=1,
        branch_id=2,
        effects=EffectSpec(reads=("ar1",), writes=("ar2",), collective=coll),
        attrs={"group_name": "tp:0", "group_ranks": (0, 1)},
    )
    g_dep2 = MeshIRGraph(nodes=dep_nodes_2, values=dict(vals))
    PassBuildPartialOrderAndEffects().run(g_dep2)
    assert g_dep2.are_independent(2, 3) is False
    assert PassCoalesceParallelCollectivesAndNorms(cfg).run(g_dep2) == 0

    # 3. Escaping intermediate observer between ar1 and ar2 -> MUST NOT coalesce
    vals_obs = dict(vals)
    vals_obs["mid"] = _tval("mid")
    vals_obs["obs_out"] = IRValue("obs_out", (2, 128), MG_DTYPE_BF16, 512, is_persistent=True)
    obs_nodes = [
        IRNode(MG_OP_PARALLEL_FORK, MG_DTYPE_BF16, ["x"], [], region_id=1),
        IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["x"], ["ar1"], region_id=1, branch_id=1, effects=EffectSpec(reads=("x",), writes=("ar1",), collective=coll), attrs={"group_name": "tp:0", "group_ranks": (0, 1)}),
        # Escaping op running strictly between ar1 (idx 1) and ar2 (idx 4)
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["x", "x"], ["mid"], u=[0, MG_EW_ADD, 0, 0, 0, 0, 0, 0], region_id=1, branch_id=2),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["mid", "x"], ["obs_out"], u=[0, MG_EW_MUL, 0, 0, 0, 0, 0, 0], region_id=1, branch_id=2),
        IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["mid"], ["ar2"], region_id=1, branch_id=2, effects=EffectSpec(reads=("mid",), writes=("ar2",), collective=coll), attrs={"group_name": "tp:0", "group_ranks": (0, 1)}),
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["ar1", None, "w1"], ["n1"], u=[2, 128, 0, 0, 0, 0, 0, 0], f=[1e-6, 0, 0, 0], region_id=1, branch_id=1),
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["ar2", None, "w2"], ["n2"], u=[2, 128, 0, 0, 0, 0, 0, 0], f=[1e-6, 0, 0, 0], region_id=1, branch_id=2),
        IRNode(MG_OP_PARALLEL_JOIN, MG_DTYPE_BF16, ["n1", "n2"], ["j"], region_id=1),
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, ["j", None, "w_post"], ["np"], u=[2, 128, 0, 0, 0, 0, 0, 0], f=[1e-6, 0, 0, 0]),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["np", "x"], ["out"], u=[0, MG_EW_ADD, 0, 0, 0, 0, 0, 0]),
    ]
    g_obs = MeshIRGraph(nodes=obs_nodes, values=vals_obs)
    PassBuildPartialOrderAndEffects().run(g_obs)
    assert PassCoalesceParallelCollectivesAndNorms(cfg).run(g_obs) == 0


def test_pass_match_standalone_post_ffn_chain_preserving_target_layers() -> None:
    """Single-GPU post_ffn_norm_1(h1)+post_ffn_norm_2(h2) -> post_ffn_norm -> + res -> * scalar -> next_norm."""
    g = fx.Graph()
    m, h = 2, 128
    dt = torch.bfloat16
    inps = []
    for nm, sh in (
        ("x1", (m, h)),
        ("x2", (m, h)),
        ("res", (m, h)),
        ("w1", (h,)),
        ("w2", (h,)),
        ("w_post", (h,)),
        ("scalar", (1,)),
        ("w_next", (h,)),
    ):
        p = g.placeholder(nm)
        p.meta["val"] = torch.empty(sh, dtype=dt)
        inps.append(p)
    x1, x2, res, w1, w2, w_post, scalar, w_next = inps
    n1 = g.call_function(torch.ops.mesh.rms_norm.default, args=(x1, w1, 1e-6))
    n1.meta["val"] = torch.empty((m, h), dtype=dt)
    n2 = g.call_function(torch.ops.mesh.rms_norm.default, args=(x2, w2, 1e-6))
    n2.meta["val"] = torch.empty((m, h), dtype=dt)
    s = g.call_function(torch.ops.aten.add.Tensor, args=(n1, n2))
    s.meta["val"] = torch.empty((m, h), dtype=dt)
    np_node = g.call_function(torch.ops.mesh.rms_norm.default, args=(s, w_post, 1e-6))
    np_node.meta["val"] = torch.empty((m, h), dtype=dt)
    r_node = g.call_function(torch.ops.aten.add.Tensor, args=(np_node, res))
    r_node.meta["val"] = torch.empty((m, h), dtype=dt)
    sc_node = g.call_function(torch.ops.aten.mul.Tensor, args=(r_node, scalar))
    sc_node.meta["val"] = torch.empty((m, h), dtype=dt)
    nn_node = g.call_function(torch.ops.mesh.rms_norm.default, args=(sc_node, w_next, 1e-6))
    nn_node.meta["val"] = torch.empty((m, h), dtype=dt)
    # Fanout preserving raw sc_node for TARGET_LAYERS capture alongside nn_node!
    g.output((sc_node, nn_node))
    g.lint()

    cfg = SasserCompileConfig(require_sm120_device=False)
    ir_graph, _ = run_sm120_ir_pipeline(lift_fx_to_mesh_ir(g)[0], cfg)
    chain_nodes = [n for n in ir_graph.nodes if n.kind == SM120_OP_POST_FFN_CHAIN]
    assert len(chain_nodes) == 1

    unfused = fx.GraphModule(torch.nn.Module(), g)
    compiled, rep = compile_fx_cuda_sass(copy.deepcopy(unfused), cfg)
    assert rep.matched_post_ffn_chain == 1
    assert any(
        n.op == "call_function"
        and n.target == torch.ops.vllm_sasser.post_ffn_fused_chain_bf16.default
        for n in compiled.graph.nodes
    )

    torch.manual_seed(11)
    vals = (
        torch.randn(m, h, dtype=dt),
        torch.randn(m, h, dtype=dt),
        torch.randn(m, h, dtype=dt),
        torch.randn(h, dtype=dt),
        torch.randn(h, dtype=dt),
        torch.randn(h, dtype=dt),
        torch.tensor([0.75], dtype=dt),
        torch.randn(h, dtype=dt),
    )
    u_raw, u_next = unfused(*vals)
    c_raw, c_next = compiled(*vals)
    assert torch.allclose(c_raw.float(), u_raw.float(), atol=5e-2, rtol=2e-2)
    assert torch.allclose(c_next.float(), u_next.float(), atol=1e-1, rtol=2e-2)


def test_stage4a_and_stage4b_cubin_elf64_barriers_and_retire_encodings() -> None:
    """Inspect assembled ELF64 `.text` machine words for Stage 4a and replay-safe Stage 4b."""
    c4a = build_dual_p2p_ar_norm_post_ffn_bf16_cubin()
    c4b = build_dual_p2p_ar_norm_post_ffn_spin_bf16_cubin()
    c_mono = build_tp2_p2p_ar_rmsnorm_spin_bf16_cubin()
    c_legacy = build_tp2_p2p_ar_rmsnorm_legacy_spin_bf16_cubin()
    c_stage = build_stage_dual_p2p_slot_bf16_cubin()

    assert dual_p2p_smem_bytes(2816) == 64 + 2 * 2816 * 2
    assert dual_p2p_smem_bytes(8192) <= 48 * 1024

    for cub in (c4a, c4b, c_mono, c_legacy, c_stage):
        assert cub.cubin[:4] == b"\x7fELF"
        assert cub.cubin[4] == 2
        assert cub.cubin[7] == 0x41
        assert cub.cubin[8] == 8
        assert len(cub.cubin_sha256) == 64

    # Stage 4b uses device-monotonic gen + 2-phase flags + phase_mask (NEVER static host epoch!)
    for spin_cub in (c4b, c_mono):
        pnames = [p.name for p in spin_cub.param_layout.params]
        assert "epoch" not in pnames
        for req in (
            "p_local_gen",
            "p_local_pub_flag",
            "p_peer_pub_flag",
            "p_local_retire_flag",
            "p_peer_retire_flag",
            "slot_stride_bytes",
            "phase_mask",
        ):
            assert req in pnames

        words = _decode_text_words(_extract_text_section(spin_cub.cubin, spin_cub.name))
        # Decode physical 128-bit SM120 SASS words directly from ELF .text
        membar_sys_cnt = sum(
            1 for lo, hi in words if (lo & 0xFFFF) == 0x7992 and (hi & 0xFFFF) == 0x3000
        )
        cctl_ivall_cnt = sum(1 for lo, _hi in words if (lo & 0xFFFFFFFF) == 0xFF00798F)
        nanosleep_cnt = sum(1 for lo, _hi in words if (lo & 0xFFFF) == 0x795D)
        bar_sync_cnt = sum(1 for lo, _hi in words if (lo & 0xFFFF) == 0x7B1D)
        stg_strong_sys_cnt = sum(
            1
            for lo, hi in words
            if (lo & 0xFFF) == 0x986 and (hi & 0x00014000) == 0x00014000
        )
        ldg_strong_sys_cnt = sum(
            1
            for lo, hi in words
            if (lo & 0xFFF) == 0x981 and (hi & 0x00014000) == 0x00014000
        )
        isetp_eq_poll_cnt = sum(
            1
            for lo, hi in words
            if (lo & 0xFFF) == 0x20C
            and ((hi >> 12) & 0x7) == int(CmpOp.EQ)
            and ((lo >> 24) & 0xFF) == 40
            and ((lo >> 32) & 0xFF) == 7
        )
        isetp_ge_poll_cnt = sum(
            1
            for lo, hi in words
            if (lo & 0xFFF) == 0x20C
            and ((hi >> 12) & 0x7) in (int(CmpOp.GE), int(CmpOp.GT), int(CmpOp.LE))
            and ((lo >> 24) & 0xFF) == 40
            and ((lo >> 32) & 0xFF) == 7
        )

        # Must have Publish+Acquire+Retire barriers & exact generation equality (NO >=!).
        assert membar_sys_cnt >= 4  # Entry pre/post + Retire pre/post
        assert cctl_ivall_cnt >= 2  # Entry Acquire loop + Exit Retire loop
        assert nanosleep_cnt >= 2   # Entry Acquire + Exit Retire backoff
        assert bar_sync_cnt >= 3    # Entry BAR + Retire entry/exit BAR + CTA reduce
        assert stg_strong_sys_cnt >= 3  # *local_gen + peer_pub[slot] + peer_retire[slot]
        assert ldg_strong_sys_cnt >= 2  # poll local_pub + poll local_retire (+ peer data)
        assert isetp_eq_poll_cnt == 2   # Exact R40 == R7 (Entry Acquire + Exit Retire)
        assert isetp_ge_poll_cnt == 0   # NEVER >= on generation rendezvous!

        # Verify custom op mutates_args metadata & fake tensor shapes
        op_spin = dual_p2p_ar_norm_post_ffn_spin_bf16
        schema_str = str(op_spin._schema)
        assert "(a!)" in schema_str or "!" in schema_str
        op_mono = tp2_p2p_ar_rmsnorm_monotonic_spin_bf16
        assert "!" in str(op_mono._schema)
        assert tp2_group_dual_p2p_ar_norm_post_ffn_bf16._schema is not None
        assert dual_p2p_ar_norm_post_ffn_bf16._schema is not None
        assert post_ffn_fused_chain_bf16._schema is not None
