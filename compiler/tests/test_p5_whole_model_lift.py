# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P5: Unified Entry-A (FX) + Entry-B (CompiledOpPlan) Lifter."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.fx as fx
from mesh_compiler.compiled_plan import EntrypointKind
from mesh_compiler.placement_ir import CollectiveKind, DeviceMesh, type_check_graph
from mesh_compiler.vram_capacity import ModelWeightSpec, WorkloadRegime
from mesh_compiler.whole_model_lift import (
    compile_and_lift_model,
    lift_fx_graph_module,
)


def test_p5_compile_and_lift_gemma4_emits_verified_bundle(tmp_path: Path) -> None:
    model = ModelWeightSpec.gemma4_26b_a4b_nvfp4()
    mesh = DeviceMesh.rtx5090_cluster(
        nodes=2, gpus_per_node=2, gpu_memory_utilization=0.88
    )
    regimes = (WorkloadRegime("decode_bs96_node", ctx_len=2813, batch_seqs=192),)

    lifted = compile_and_lift_model(model, mesh, regimes)
    assert lifted.model_id == "Gemma-4-26B-A4B-NVFP4"
    assert len(lifted.strata) == 3  # sliding_layers, global_keqv_layers, lm_head

    # Sliding stratum must have Tier-1 ortho_cancelled applied on sw_had*!
    sw_s = lifted.strata[0]
    assert sw_s.name == "sliding_layers" and sw_s.layer_count == 25
    assert any("cancel_orthogonal_kv" in r for r in sw_s.rewrite.applied_rules)
    # Global stratum must carry a verified Entry-B keqv CompiledOpPlan digest!
    gl_s = lifted.strata[1]
    assert gl_s.name == "global_keqv_layers" and gl_s.layer_count == 5
    attn_ref = next(r for r in gl_s.entry_refs if r.node_name == "paged_attn")
    assert attn_ref.entrypoint == EntrypointKind.COMPILED_OP_PLAN
    assert attn_ref.workspace_bytes > 0

    # Roundtrip JSON bundle serialization for P6 vLLM realization
    out_file = lifted.save_bundle(tmp_path / "cluster_plan.json")
    data = json.loads(out_file.read_text())
    assert data["bundle_version"] == "mesh_cluster_plan_bundle_v1"
    assert data["parallelism"]["tp_dense"] == 1
    assert data["parallelism"]["ep_size"] == 2
    assert data["parallelism"]["enable_expert_parallel"] is True
    assert data["codecs"]["vllm_kv_cache_dtype"] in ("keqv_bs46_sw4", "keqv_bs46_sw6")
    assert data["codecs"]["vllm_lm_head_block_split_mode"] == "block_split_lt8"
    assert data["quality"]["passes"] is True


@fx.wrap
def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x


@fx.wrap
def _unified_attention_with_output(x: torch.Tensor) -> torch.Tensor:
    return x


@fx.wrap
def _o_proj_linear(x: torch.Tensor) -> torch.Tensor:
    return x


@fx.wrap
def _fused_moe(x: torch.Tensor) -> torch.Tensor:
    return x


def test_p5_lift_fx_graph_module_with_opaque_attention_and_moe() -> None:
    class _MiniLayer(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = _rms_norm(x)
            a = _unified_attention_with_output(h)
            o_proj = _o_proj_linear(a)
            r1 = x + o_proj
            m = _fused_moe(_rms_norm(r1))
            return r1 + m

    gm = fx.symbolic_trace(_MiniLayer())
    mesh = DeviceMesh.rtx5090_cluster(nodes=1, gpus_per_node=2)
    lifted_g = lift_fx_graph_module(gm, mesh, name="mini_tp2", tp_axes=("gpu",))
    node_names = [n.name for n in lifted_g.nodes]
    assert any("unified_attention" in n for n in node_names)
    assert any("fused_moe" in n for n in node_names)
    edges = type_check_graph(lifted_g, mesh)
    # o_proj emits Partial(C0, sum, gpu) -> add discharges AllReduce!
    assert any(m.kind == CollectiveKind.ALL_REDUCE for ms in edges.values() for m in ms)
