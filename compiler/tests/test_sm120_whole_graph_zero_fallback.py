# SPDX-License-Identifier: Apache-2.0
"""Tests for the Canonical SM120 Whole-Graph Native C++ / CUDA-Graph MeshIRGraph Executor.

Verifies:
  1. General FX (ExportedProgram + torch.fx.GraphModule) -> canonical MeshIRGraph ->
     flat Sm120OpDesc[] schedule + unified static GPU arena with ZERO fallbacks.
  2. Complete coverage of general neural-net ops: Embedding, RMSNorm, CrossingSumNorm,
     HeadNorm+RoPE, Gate-Up-Act (SwiGLU/GeGLU), Linear, Einsum (BF16 & FP8), Elementwise,
     Concat, Transpose, GatherRows, ZeroF32, Dense FA4, Draft Gather-GQA Fwd,
     LM-Head Top-K CE Bwd, Fused AdamW, and Fused Muon-NS.
  3. Fail-closed compile-time rejection (UnsupportedMeshIROpError) on unsupported IR/FX ops
     and non-library FP16 dtypes, plus zero _execute_eager_ir method anywhere.
  4. Strict library-dtype audit via dtype_lint (0 violations on sm120_graph_exec.cu and
     sm120_einsum_backend.py) and <= 950 LoC budget for csrc/sm120_graph_exec.cu.
  5. Live CUDA single-call C++ & CUDA-Graph (cudaGraphExec_t) execution parity when SM120
     CUDA is available.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import mesh_compiler  # noqa: F401 - arms EagerPyTorchGuardMode globally
import mesh_compiler.fx_metal  # noqa: F401 - registers torch.ops.mesh.* custom ops
from mesh_compiler.dtype_lint import lint_native_and_ir_dtypes
from mesh_compiler.einsum_ir import EinsumContract, TensorAtom, parse_binary_einsum
from mesh_compiler.numerics_ir import (
    IRNode,
    IRValue,
    MG_DTYPE_BF16,
    MG_DTYPE_F16,
    MG_DTYPE_F32,
    MG_DTYPE_I32,
    MG_EW_ADD,
    MG_EW_SILU,
    MG_OP_AIR_KERNEL,
    MG_OP_ALLREDUCE,
    MG_OP_CONCAT,
    MG_OP_CROSSING_SUM_NORM,
    MG_OP_DRAFT_GATHER_GQA_FWD,
    MG_OP_ELEMENTWISE,
    MG_OP_EMBEDDING,
    MG_OP_EP_RDMA_DISPATCH,
    MG_OP_GATE_UP_ACT,
    MG_OP_GATHER_ROWS,
    MG_OP_HEAD_NORM_ROPE,
    MG_OP_LINEAR,
    MG_OP_LM_HEAD_TOPK_CE_BWD,
    MG_OP_OPT_ADAMW,
    MG_OP_OPT_MUON_NS,
    MG_OP_RMS_NORM,
    MG_OP_TRANSPOSE,
    MG_OP_ZERO_F32,
    MeshIRGraph,
)
from mesh_compiler.sm120_einsum_backend import (
    SM120_GRAPH_OP_CONCAT,
    SM120_GRAPH_OP_CROSSING_SUM_NORM,
    SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD,
    SM120_GRAPH_OP_EINSUM,
    SM120_GRAPH_OP_EINSUM_FP8,
    SM120_GRAPH_OP_ELEMENTWISE,
    SM120_GRAPH_OP_EMBEDDING,
    SM120_GRAPH_OP_FA4_BF16,
    SM120_GRAPH_OP_GATE_UP_ACT,
    SM120_GRAPH_OP_GATHER_ROWS,
    SM120_GRAPH_OP_HEAD_NORM_ROPE,
    SM120_GRAPH_OP_LINEAR,
    SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD,
    SM120_GRAPH_OP_OPT_ADAMW,
    SM120_GRAPH_OP_OPT_MUON_NS,
    SM120_GRAPH_OP_RMS_NORM,
    SM120_GRAPH_OP_TRANSPOSE,
    SM120_GRAPH_OP_ZERO_F32,
    CompiledSM120EinsumGraph,
    CompiledSM120MeshGraph,
    Sm120OpDesc,
    UnsupportedMeshIROpError,
    is_sm120_ops_backend_available,
)

try:
    from mesh_compiler.eager_guard import (
        allow_compiler_frontend,
        eager_guard_status,
        install_eager_pytorch_guard,
    )
    install_eager_pytorch_guard()
except ImportError:
    allow_compiler_frontend = None  # type: ignore[assignment]
    eager_guard_status = None  # type: ignore[assignment]


_COMPILER_ROOT = Path(__file__).resolve().parent.parent / "mesh_compiler"
_GRAPH_EXEC_CU = _COMPILER_ROOT / "csrc" / "sm120_graph_exec.cu"
_BACKEND_PY = _COMPILER_ROOT / "sm120_einsum_backend.py"


class _GeneralTransformerBlock(nn.Module):
    """General neural-net graph exercising Embedding, RMSNorm, SwiGLU, Linear, Residual,
    Concat, Transpose, and Einsum->Softmax->Einsum (FA4) through one canonical FX frontend."""

    def __init__(self, vocab: int = 128, dim: int = 64, inter: int = 128) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.w_norm = nn.Parameter(torch.ones(dim))
        self.wg = nn.Linear(dim, inter, bias=False)
        self.wu = nn.Linear(dim, inter, bias=False)
        self.wd = nn.Linear(inter, dim, bias=False)

    def forward(
        self, idx: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(idx)
        h = torch.ops.mesh.rms_norm(x, self.w_norm, 1e-6)
        ff = self.wd(F.silu(self.wg(h)) * self.wu(h))
        y = F.gelu(ff + x, approximate="tanh")
        cat_y = torch.cat([y, x], dim=-1)
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * (64.0**-0.5)
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("bhqk,bhkd->bhqd", probs, v)
        attn_t = attn.transpose(1, 2)
        return cat_y, attn_t


class _SimpleMLPBlock(nn.Module):
    def __init__(self, dim: int = 64, inter: int = 128) -> None:
        super().__init__()
        self.w_norm = nn.Parameter(torch.ones(dim))
        self.wg = nn.Linear(dim, inter, bias=False)
        self.wu = nn.Linear(dim, inter, bias=False)
        self.wd = nn.Linear(inter, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.ops.mesh.rms_norm(x, self.w_norm, 1e-6)
        return self.wd(F.silu(self.wg(h)) * self.wu(h)) + x


# ---------------------------------------------------------------------------
# 1. Zero-Fallback Structural & ABI Invariants
# ---------------------------------------------------------------------------


def test_no_eager_ir_loop_and_exact_abi_size() -> None:
    """_execute_eager_ir must be completely deleted; Sm120OpDesc ABI == 136 bytes."""
    assert not hasattr(CompiledSM120MeshGraph, "_execute_eager_ir")
    assert not hasattr(CompiledSM120EinsumGraph, "_execute_eager_ir")
    assert CompiledSM120EinsumGraph is CompiledSM120MeshGraph
    assert ctypes.sizeof(Sm120OpDesc) == 136


def test_strict_library_dtype_lint_and_loc_budget() -> None:
    """csrc/sm120_graph_exec.cu (<= 950 LoC) and sm120_einsum_backend.py have 0 f16 violations."""
    assert _GRAPH_EXEC_CU.is_file()
    cu_text = _GRAPH_EXEC_CU.read_text(encoding="utf-8")
    cu_lines = cu_text.splitlines()
    assert len(cu_lines) <= 950, f"sm120_graph_exec.cu exceeded 950 LoC: {len(cu_lines)}"
    for forbidden in ("__half", "half2", ".f16.f16", "cuda_fp16.h", "__hfma2"):  # mesh-dtype-allow: negative assertion tokens
        assert forbidden not in cu_text, f"Forbidden non-library token {forbidden!r} in sm120_graph_exec.cu"

    findings = lint_native_and_ir_dtypes([_GRAPH_EXEC_CU, _BACKEND_PY], strict=True)
    assert findings == [], f"Unexpected dtype_lint findings: {findings}"


# ---------------------------------------------------------------------------
# 2. General FX ExportedProgram & GraphModule -> Canonical MeshIRGraph -> Sm120OpDesc[]
# ---------------------------------------------------------------------------


def test_general_fx_exported_program_lowers_to_native_sm120_schedule() -> None:
    """End-to-end FX ExportedProgram with 8 distinct neural-net op families lowers to Sm120OpDesc[]."""
    with torch.device("meta"):
        mod = _GeneralTransformerBlock().to(torch.bfloat16)
        idx = torch.empty((2, 8), dtype=torch.int64)
        q = torch.empty((1, 4, 8, 64), dtype=torch.bfloat16)
        k = torch.empty((1, 4, 8, 64), dtype=torch.bfloat16)
        v = torch.empty((1, 4, 8, 64), dtype=torch.bfloat16)
    ep = torch.export.export(mod, (idx, q, k, v))

    cg = CompiledSM120MeshGraph(ep, use_cuda_graph=True)
    assert cg.num_ops == len(cg.op_descs) >= 8
    assert any("PassSynthesizeBlockSplitDomains" in p for p in cg.ir_passes)
    assert any("PassVerifyTypedDomains" in p for p in cg.ir_passes)
    assert cg._needs_fa4 is True

    kinds = [int(d.op_kind) for d in cg.op_descs]
    for expected in (
        SM120_GRAPH_OP_EMBEDDING,
        SM120_GRAPH_OP_RMS_NORM,
        SM120_GRAPH_OP_GATE_UP_ACT,
        SM120_GRAPH_OP_ELEMENTWISE,
        SM120_GRAPH_OP_CONCAT,
        SM120_GRAPH_OP_TRANSPOSE,
    ):
        assert expected in kinds, f"Expected native op_kind={expected} in schedule {kinds}"
    # Typed BlockSplit IR lowers contractions to FP8/mixed-NVFP4 (18/21) and FA4 to FA4_TYPED (20) or FA4_BF16 (13).
    assert any(k in kinds for k in (SM120_GRAPH_OP_EINSUM_FP8, SM120_GRAPH_OP_LINEAR, 21)), (
        f"Expected typed contraction op in schedule {kinds}"
    )
    assert any(k in kinds for k in (SM120_GRAPH_OP_FA4_BF16, 20)), (
        f"Expected FA4 op in schedule {kinds}"
    )

    # Verify embedding automatically detected int64 index width from FX placeholder metadata.
    emb_desc = next(d for d in cg.op_descs if d.op_kind == SM120_GRAPH_OP_EMBEDDING)
    assert (int(emb_desc.flags) & 1) == 1

    # Verify every slot index is in bounds and arena is 256B aligned.
    for desc in cg.op_descs:
        for s in desc.in_slots:
            assert -1 <= int(s) < cg.num_slots
        for s in desc.out_slots:
            assert -1 <= int(s) < cg.num_slots
    assert cg.arena_bytes > 0 and (cg.arena_bytes % 256) == 0


def test_plain_fx_graph_module_compiles_via_canonical_frontend() -> None:
    """Plain torch.fx.GraphModule (with sample_inputs OR pre-populated meta['val']) compiles cleanly."""
    with torch.device("meta"):
        mod = _SimpleMLPBlock().to(torch.bfloat16)
        x = torch.empty((2, 8, 64), dtype=torch.bfloat16)

    # Path A: GraphModule + sample_inputs
    gm_traced = torch.fx.symbolic_trace(mod)
    cg_a = CompiledSM120MeshGraph(gm_traced, sample_inputs=(x,))
    kinds_a = [int(d.op_kind) for d in cg_a.op_descs]
    assert SM120_GRAPH_OP_RMS_NORM in kinds_a
    assert SM120_GRAPH_OP_GATE_UP_ACT in kinds_a
    assert any(k in kinds_a for k in (SM120_GRAPH_OP_EINSUM_FP8, SM120_GRAPH_OP_LINEAR, 21))
    assert SM120_GRAPH_OP_ELEMENTWISE in kinds_a

    # Path B: ATen GraphModule with meta['val'] already populated (via _GraphModuleExportAdapter).
    # Path A folds static weight PACK_DOMAIN (19) at compile time; bare graph_module retains runtime pack.
    ep = torch.export.export(mod, (x,))
    cg_b = CompiledSM120MeshGraph(ep.graph_module)
    kinds_b = [int(d.op_kind) for d in cg_b.op_descs]
    assert [k for k in kinds_b if k != 19] == [k for k in kinds_a if k != 19]
    assert kinds_a.count(19) <= kinds_b.count(19)


# ---------------------------------------------------------------------------
# 3. Direct MeshIRGraph Coverage of All Remaining Native SM120 Ops
# ---------------------------------------------------------------------------


def test_direct_mesh_ir_graph_lowers_all_remaining_native_ops() -> None:
    """Covers CrossingSumNorm, HeadNorm+RoPE, GatherRows, ZeroF32, Einsum BF16/FP8,
    Gather-GQA Fwd, LM-Head Top-K CE Bwd, AdamW, and Muon-NS with zero fallbacks."""
    from dataclasses import replace as dc_replace

    ec_bf16 = parse_binary_einsum("bmk,bnk->bmn", (2, 16, 64), (2, 32, 64))
    assert ec_bf16 is not None
    ec_fp8_base = parse_binary_einsum("mk,nk->mn", (16, 64), (32, 64))
    assert ec_fp8_base is not None
    ec_fp8 = dc_replace(ec_fp8_base, compute_atom=TensorAtom.FP8_E4M3)

    vals = {
        "x": IRValue("x", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "res": IRValue("res", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "w1": IRValue("w1", (64,), MG_DTYPE_BF16, 64 * 2),
        "w2": IRValue("w2", (64,), MG_DTYPE_BF16, 64 * 2),
        "csn_h": IRValue("csn_h", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "csn_n": IRValue("csn_n", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "qkv": IRValue("qkv", (2, 384), MG_DTYPE_BF16, 2 * 384 * 2),
        "wq": IRValue("wq", (64,), MG_DTYPE_BF16, 64 * 2),
        "wk": IRValue("wk", (64,), MG_DTYPE_BF16, 64 * 2),
        "pos": IRValue("pos", (1,), MG_DTYPE_I32, 4),
        "freqs": IRValue("freqs", (32,), MG_DTYPE_F32, 32 * 4),
        "q_rope": IRValue("q_rope", (2, 4, 64), MG_DTYPE_BF16, 2 * 4 * 64 * 2),
        "k_cache": IRValue("k_cache", (2, 1, 16, 64), MG_DTYPE_BF16, 2 * 16 * 64 * 2),
        "v_cache": IRValue("v_cache", (2, 1, 16, 64), MG_DTYPE_BF16, 2 * 16 * 64 * 2),
        "idx": IRValue("idx", (8,), MG_DTYPE_I32, 8 * 4),
        "gathered": IRValue("gathered", (8, 64), MG_DTYPE_BF16, 8 * 64 * 2),
        "zeros": IRValue("zeros", (64,), MG_DTYPE_F32, 64 * 4),
        "ba": IRValue("ba", (2, 16, 64), MG_DTYPE_BF16, 2 * 16 * 64 * 2),
        "bb": IRValue("bb", (2, 32, 64), MG_DTYPE_BF16, 2 * 32 * 64 * 2),
        "bo": IRValue("bo", (2, 16, 32), MG_DTYPE_BF16, 2 * 16 * 32 * 2),
        "fa": IRValue("fa", (16, 64), MG_DTYPE_BF16, 16 * 64),
        "fb": IRValue("fb", (32, 64), MG_DTYPE_BF16, 32 * 64),
        "sa": IRValue("sa", (1,), MG_DTYPE_F32, 4),
        "sb": IRValue("sb", (1,), MG_DTYPE_F32, 4),
        "fo": IRValue("fo", (16, 32), MG_DTYPE_BF16, 16 * 32 * 2),
        "gq": IRValue("gq", (8, 4, 64), MG_DTYPE_BF16, 8 * 4 * 64 * 2),
        "gkp": IRValue("gkp", (32, 2, 64), MG_DTYPE_BF16, 32 * 2 * 64 * 2),
        "gvp": IRValue("gvp", (32, 2, 64), MG_DTYPE_BF16, 32 * 2 * 64 * 2),
        "gkd": IRValue("gkd", (8, 2, 64), MG_DTYPE_BF16, 8 * 2 * 64 * 2),
        "gvd": IRValue("gvd", (8, 2, 64), MG_DTYPE_BF16, 8 * 2 * 64 * 2),
        "gci": IRValue("gci", (1, 16), MG_DTYPE_I32, 16 * 4),
        "gcv": IRValue("gcv", (1, 16), MG_DTYPE_I32, 16),
        "gout": IRValue("gout", (8, 4, 64), MG_DTYPE_BF16, 8 * 4 * 64 * 2),
        "glse": IRValue("glse", (8, 4), MG_DTYPE_F32, 8 * 4 * 4),
        "lm_w": IRValue("lm_w", (256, 64), MG_DTYPE_BF16, 256 * 64 * 2),
        "tids": IRValue("tids", (16, 8), MG_DTYPE_I32, 16 * 8 * 4),
        "tprobs": IRValue("tprobs", (16, 8), MG_DTYPE_F32, 16 * 8 * 4),
        "row_w": IRValue("row_w", (16,), MG_DTYPE_F32, 16 * 4),
        "tok_ce": IRValue("tok_ce", (16,), MG_DTYPE_F32, 16 * 4),
        "d_hid": IRValue("d_hid", (16, 64), MG_DTYPE_BF16, 16 * 64 * 2),
        "p_mat": IRValue("p_mat", (64, 64), MG_DTYPE_BF16, 64 * 64 * 2),
        "g_mat": IRValue("g_mat", (64, 64), MG_DTYPE_BF16, 64 * 64 * 2),
        "m1": IRValue("m1", (64, 64), MG_DTYPE_F32, 64 * 64 * 4),
        "m2": IRValue("m2", (64, 64), MG_DTYPE_F32, 64 * 64 * 4),
        "muon_buf": IRValue("muon_buf", (64, 64), MG_DTYPE_BF16, 64 * 64 * 2),
    }

    graph = MeshIRGraph(
        nodes=[
            IRNode(MG_OP_CROSSING_SUM_NORM, MG_DTYPE_BF16, ["x", "res", "w1", "w2"], ["csn_h", "csn_n"], u=[0, 16, 64, 1, 0, 0, 0, 0], f=[1e-6, 0, 0, 0]),
            IRNode(MG_OP_HEAD_NORM_ROPE, MG_DTYPE_BF16, ["qkv", "wq", "wk", "pos", "freqs"], ["q_rope", "k_cache", "v_cache"], u=[2, 4, 1, 1, 64, 1 | (1 << 8), 16, 0], f=[1e-6, 13.2877, 0, 0]),
            IRNode(MG_OP_GATHER_ROWS, MG_DTYPE_BF16, ["csn_n", "idx"], ["gathered"], u=[8, 16, 64, 2, 0, 0, 0, 0]),
            IRNode(MG_OP_ZERO_F32, MG_DTYPE_F32, [], ["zeros"], u=[64, 0, 0, 0, 0, 0, 0, 0]),
            IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, ["ba", "bb"], ["bo"], attrs={"einsum_contract": ec_bf16}),
            IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, ["fa", "fb", "sa", "sb"], ["fo"], attrs={"einsum_contract": ec_fp8}),
            IRNode(MG_OP_DRAFT_GATHER_GQA_FWD, MG_DTYPE_BF16, ["gq", "gkp", "gvp", "gkd", "gvd", "gci", "gcv", None], ["gout", "glse"], u=[1, 8, 4, 2, 64, 16, 32, 0], f=[0.125, 0, 0, 0]),
            IRNode(MG_OP_LM_HEAD_TOPK_CE_BWD, MG_DTYPE_BF16, ["csn_h", "lm_w", "tids", "tprobs", "row_w"], ["tok_ce", "d_hid"], u=[16, 64, 256, 8, 0, 0, 0, 0], f=[30.0, 0, 0, 0]),
            IRNode(MG_OP_OPT_ADAMW, MG_DTYPE_BF16, ["p_mat", "g_mat", "m1", "m2", None], ["p_mat", "m1", "m2"], u=[4096, 0, 0, 0, 0, 0, 0, 0], f=[0.9, 0.95, 1e-8, 0.01]),
            IRNode(MG_OP_OPT_MUON_NS, MG_DTYPE_BF16, ["p_mat", "g_mat", "muon_buf", None], ["p_mat"], u=[64, 64, 0, 0, 0, 0, 0, 0], attrs={"steps": 3, "lr": 0.02}),
        ],
        values=vals,
    )

    cg = CompiledSM120MeshGraph(graph, output_names=["d_hid", "gout", "fo"])
    kinds = [int(d.op_kind) for d in cg.op_descs]
    assert kinds == [
        SM120_GRAPH_OP_CROSSING_SUM_NORM,
        SM120_GRAPH_OP_HEAD_NORM_ROPE,
        SM120_GRAPH_OP_GATHER_ROWS,
        SM120_GRAPH_OP_ZERO_F32,
        SM120_GRAPH_OP_EINSUM,
        SM120_GRAPH_OP_EINSUM_FP8,
        SM120_GRAPH_OP_DRAFT_GATHER_GQA_FWD,
        SM120_GRAPH_OP_LM_HEAD_TOPK_CE_BWD,
        SM120_GRAPH_OP_OPT_ADAMW,
        SM120_GRAPH_OP_OPT_MUON_NS,
    ]
    assert cg.scratch_bytes > 0 and (cg.scratch_bytes % 256) == 0
    # Universal representation solver annotated FP32 accum and strictly library dtypes.
    for nd in cg.ir_graph.nodes:
        if "solved_representation" in nd.attrs:
            assert nd.attrs["accum_dtype"] == "FP32"
            assert nd.attrs["compute_dtype"] != "FP16"
            assert nd.attrs["storage_dtype"] != "FP16"


# ---------------------------------------------------------------------------
# 4. Fail-Closed Error Tests (ZERO Fallbacks!)
# ---------------------------------------------------------------------------


def test_fail_closed_unsupported_mesh_ir_op_and_f16_dtype() -> None:
    """Unsupported IR opcodes, unfused AIR kernels, multi-rank collectives, and FP16 fail closed."""
    base_vals = {
        "x": IRValue("x", (8, 64), MG_DTYPE_BF16, 1024),
        "y": IRValue("y", (8, 64), MG_DTYPE_BF16, 1024),
    }

    # (a) Unknown / RDMA-only opcode fails closed at compile time.
    g_rdma = MeshIRGraph(
        nodes=[IRNode(MG_OP_EP_RDMA_DISPATCH, MG_DTYPE_BF16, ["x"], ["y"])],
        values=dict(base_vals),
    )
    with pytest.raises(UnsupportedMeshIROpError, match="zero fallbacks allowed"):
        CompiledSM120MeshGraph(g_rdma, output_names=["y"])

    # (b) Completely unknown opcode 9999 fails closed.
    g_unknown = MeshIRGraph(
        nodes=[IRNode(9999, MG_DTYPE_BF16, ["x"], ["y"])],
        values=dict(base_vals),
    )
    with pytest.raises(UnsupportedMeshIROpError, match="kind=9999"):
        CompiledSM120MeshGraph(g_unknown, output_names=["y"])

    # (c) Unfused softmax_dim AIR kernel (without surrounding QK/PV FA4 fusion) fails closed.
    g_unfused = MeshIRGraph(
        nodes=[IRNode(MG_OP_AIR_KERNEL, MG_DTYPE_BF16, ["x"], ["y"], attrs={"softmax_dim": -1})],
        values=dict(base_vals),
    )
    with pytest.raises(UnsupportedMeshIROpError):
        CompiledSM120MeshGraph(g_unfused, output_names=["y"])

    # (d) Multi-rank AllReduce (world_size > 1) fails closed.
    g_ar = MeshIRGraph(
        nodes=[IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, ["x"], ["y"], u=[0, 8, 64, 0, 0, 0, 0, 0])],
        values=dict(base_vals),
    )
    with pytest.raises(UnsupportedMeshIROpError, match="world_size=4"):
        CompiledSM120MeshGraph(g_ar, world_size=4, output_names=["y"])

    # (e) Non-library FP16 output dtype fails closed.
    g_f16 = MeshIRGraph(
        nodes=[IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_F16, ["x", None], ["y"], u=[512, MG_EW_SILU, 0, 0, 0, 0, 0, 0])],
        values={
            "x": IRValue("x", (8, 64), MG_DTYPE_F16, 1024),
            "y": IRValue("y", (8, 64), MG_DTYPE_F16, 1024),
        },
    )
    with pytest.raises(UnsupportedMeshIROpError, match="Non-library or unsupported MeshIR dtype"):
        CompiledSM120MeshGraph(g_f16, output_names=["y"])

    # (f) Unsupported FX op fails closed with UnsupportedMeshIROpError.
    class _UnsupportedFX(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cumsum(x, dim=-1)

    with torch.device("meta"):
        ep_bad = torch.export.export(_UnsupportedFX(), (torch.empty((4, 16), dtype=torch.bfloat16),))
    with pytest.raises(UnsupportedMeshIROpError):
        CompiledSM120MeshGraph(ep_bad)

    # (g) Calling CompiledSM120MeshGraph on CPU tensors fails closed (zero CPU/PyTorch fallback!).
    g_ok = MeshIRGraph(
        nodes=[IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, ["x", None], ["y"], u=[512, MG_EW_SILU, 0, 0, 0, 0, 0, 0])],
        values=dict(base_vals),
    )
    cg_ok = CompiledSM120MeshGraph(g_ok, input_names=["x"], output_names=["y"])
    with pytest.raises(RuntimeError, match="requires CUDA tensors"):
        cg_ok(torch.empty((8, 64), dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# 5. Live Blackwell SM120 CUDA Execution Parity (Single C++ Call & CUDA Graph)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not is_sm120_ops_backend_available(),
    reason="Live SM120 CUDA whole-graph execution test requires CUDA + nvcc SM120 host",
)
def test_live_sm120_whole_graph_single_call_and_cuda_graph_parity() -> None:
    """Runs Embedding + RMSNorm + SwiGLU + Linear + ResidualAdd in ONE native C++ call
    (both direct stream dispatch and native cudaGraphExec_t replay) and checks BF16 parity."""
    assert allow_compiler_frontend is not None
    dev = torch.device("cuda")
    torch.manual_seed(0)

    class _EndToEndBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 64)
            self.w_norm = nn.Parameter(torch.ones(64))
            self.wg = nn.Linear(64, 128, bias=False)
            self.wu = nn.Linear(64, 128, bias=False)
            self.wd = nn.Linear(128, 64, bias=False)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            x = self.emb(idx)
            h = torch.ops.mesh.rms_norm(x, self.w_norm, 1e-6)
            ff = self.wd(F.silu(self.wg(h)) * self.wu(h))
            y = F.gelu(ff + x, approximate="tanh")
            return torch.cat([y, x], dim=-1)

    with allow_compiler_frontend("sm120_live_reference_setup"):
        mod = _EndToEndBlock().to(device=dev, dtype=torch.bfloat16).eval()
        idx = torch.randint(0, 64, (2, 8), dtype=torch.int64, device=dev)
        with torch.no_grad():
            ref = mod(idx)
        ep = torch.export.export(mod, (idx,))

    # 1) Direct single-call native C++ execution (use_cuda_graph=False)
    cg_direct = CompiledSM120MeshGraph(ep, use_cuda_graph=False)
    out_direct = cg_direct(idx)
    torch.cuda.synchronize(dev)
    assert out_direct.shape == ref.shape and out_direct.dtype == torch.bfloat16
    with allow_compiler_frontend("sm120_live_parity_check"):
        max_diff_direct = (out_direct.float() - ref.float()).abs().max().item()
    assert max_diff_direct < 5e-2, f"Direct whole-graph max diff too high: {max_diff_direct}"
    cg_direct.close()

    # 2) Native C++ CUDA-Graph capture & replay (use_cuda_graph=True)
    cg_graph = CompiledSM120MeshGraph(ep, use_cuda_graph=True)
    out_first = cg_graph(idx)
    assert cg_graph.is_cuda_graph_captured is True
    out_replay = cg_graph(idx)
    torch.cuda.synchronize(dev)
    with allow_compiler_frontend("sm120_live_cg_parity_check"):
        max_diff_cg = (out_replay.float() - ref.float()).abs().max().item()
        max_diff_self = (out_replay.float() - out_first.float()).abs().max().item()
    assert max_diff_cg < 5e-2, f"CUDA-Graph whole-graph max diff too high: {max_diff_cg}"
    assert max_diff_self == 0.0, f"CUDA-Graph replay mismatch vs first run: {max_diff_self}"
    cg_graph.close()


def test_eager_pytorch_guard_stays_armed() -> None:
    """Confirm EagerPyTorchGuardMode stayed armed with zero assent throughout the suite."""
    if eager_guard_status is None:
        pytest.skip("mesh_compiler.eager_guard not present")
    st = eager_guard_status()
    assert st["installed"] is True
    assert st["session_assented"] is False
