# SPDX-License-Identifier: Apache-2.0
"""Thin Public Facade for Apple Silicon Metal 4 FX Compilation.

Delegates 100% through ONE canonical pipeline:
    fx_lower.lower_fx_to_mesh_ir
      -> graph_lowering_dp.compile_to_solved_tile_graph
      -> metal_solved_exec.CompiledMetalSolvedGraph

Zero inline FX lifting, zero inline op fusion, zero inline shader/codec switches.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import ctypes
from dataclasses import dataclass, replace as dc_replace
from pathlib import Path
import time
from typing import Any

import torch

from .air_target import resolve_air_capability
from .codec_algebra import DataDomain, MemScope
from .fx_lower import lift_mesh_ir_to_tile_graph, lower_fx_to_mesh_ir as _fx_lower_to_ir, resolve_node_arch_safe
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph, solve_graph_lowering_plan
from .hardware_model import NodeArch
from .magnitude_ir import CodedIR, coded_ir_to_mesh_ir_graph, require_coded_ir
from .metal_solved_exec import CompiledMetalSolvedGraph
from .numerics_ir import MeshIRGraph, run_numerics_ir_pipeline
from .solver_dispatch import LoweredDispatchArtifact, solve_and_lower

WIRE_MODE_MAP: dict[str, int] = {
    "auto": 0,
    "bf16": 1,
    "had8": 2,
    "had_int8": 2,
    "had6": 3,
    "had6_pk": 3,
    "gather": 4,
    "had8_gather": 4,
    "nvfp4": 5,
}


def quantize_nvfp4_2d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[N, K]`` (``K % 16 == 0``) weight -> ``(w_data u8, w_scale E4M3FN u8, w_meta f32)``."""
    wf = w.detach().float().contiguous()
    n_out, k_in = wf.shape
    if k_in % 16 != 0:
        raise ValueError(f"NVFP4 requires K % 16 == 0, got {k_in}")
    rsc = max(float(wf.abs().amax().item()) / (6.0 * 448.0), 1e-12)
    blocks = wf.reshape(n_out, k_in // 16, 16)
    sf_e4m3 = (blocks.abs().amax(dim=-1) * (1.0 / 6.0) / rsc).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sf_val = sf_e4m3.float() * rsc
    q_in = blocks * torch.where(sf_val > 0.0, 1.0 / sf_val, torch.zeros_like(sf_val)).unsqueeze(-1)
    av = q_in.abs()
    sign = (q_in < 0).to(torch.uint8) << 3
    mag = (
        (av > 0.25).to(torch.uint8)
        + (av >= 0.75).to(torch.uint8)
        + (av > 1.25).to(torch.uint8)
        + (av >= 1.75).to(torch.uint8)
        + (av > 2.5).to(torch.uint8)
        + (av >= 3.5).to(torch.uint8)
        + (av > 5.0).to(torch.uint8)
    )
    nib = (sign | mag).reshape(n_out, k_in // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous(), sf_e4m3.view(torch.uint8).contiguous(), torch.tensor([rsc], dtype=torch.float32, device=w.device)


@dataclass
class FXCompileStats:
    """Compilation statistics for a lowered ``CompiledFXMetal`` graph."""

    fx_nodes: int
    fused_ops: int
    crossings: int
    arena_bytes: int
    weight_bytes: int
    wire_mode: str
    transient_buffers: int = 0
    transient_raw_bytes: int = 0
    ir_passes: tuple[str, ...] = ()
    page_table_bytes: int = 0
    page_table_pages: int = 0
    page_table_reuse_ratio: float = 1.0
    lowering_backend: str = "air"
    air_capability_key: str = ""
    air_kernels_compiled: int = 0
    air_ops_covered: int = 0
    air_compile_ms: float = 0.0
    graph_lowering_plan_summary: dict[str, Any] | None = None


class CompiledFXMetal:
    """Thin public handle wrapping ``CompiledMetalSolvedGraph``."""

    def __init__(
        self,
        executor: CompiledMetalSolvedGraph,
        stats: FXCompileStats,
        *,
        state_aliases: Mapping[str, str] | None = None,
    ) -> None:
        self._executor: CompiledMetalSolvedGraph = executor
        self.stats: FXCompileStats = stats
        self.solved_tile_graph: SolvedTileGraph = executor.solved_tile_graph
        self.graph_lowering_plan: Any = executor.solved_tile_graph.dp_plan
        self._state_aliases: dict[str, str] = dict(state_aliases or {})
        self._exposed_outputs: dict[str, int] = {}
        self._last_outputs: list[torch.Tensor] = []

    @property
    def executor(self) -> CompiledMetalSolvedGraph:
        return self._executor

    def state_view(self, name: str) -> torch.Tensor:
        if name in self._exposed_outputs:
            views = self.output_views()
            return views[self._exposed_outputs[name]]
        port = self._state_aliases.get(name, name)
        return self._executor.persistent_state_view(port)

    def expose_output_as_state(self, out_idx: int, alias_name: str) -> None:
        self._exposed_outputs[alias_name] = int(out_idx)

    def output_views(self) -> list[torch.Tensor]:
        if self._last_outputs:
            return list(self._last_outputs)
        return [
            sp.binding.buf.as_tensor(sp.shape, sp.dtype, sp.binding.offset)
            for sp in self._executor._output_specs
        ]

    def __call__(self, *inputs: torch.Tensor) -> Any:
        out = self._executor.run(*inputs)
        if out is None:
            self._last_outputs = []
        elif isinstance(out, tuple):
            self._last_outputs = list(out)
        else:
            self._last_outputs = [out]
        return out

    def run(self, n_steps: int = 1, warm_steps: int = 0, out_tok_stride: int = 0) -> tuple[float, float, list[int]]:
        stride = int(out_tok_stride)
        if stride < 0:
            raise ValueError(f"out_tok_stride must be >= 0, got {out_tok_stride!r}")
        zeros = tuple(
            torch.zeros(
                tuple(int(d) for d in self._executor.solved_tile_graph.edges[nm].shape),
                dtype=torch.bfloat16,
            )
            for nm in self._executor.user_input_names
        )
        for _ in range(max(0, int(warm_steps))):
            self(*zeros)
        t0 = time.perf_counter()
        steps = max(1, int(n_steps))
        sampled_tokens: list[int] = []
        for step_idx in range(steps):
            self(*zeros)
            if stride > 0 and ((step_idx + 1) % stride == 0):
                views = self.output_views()
                if not views:
                    raise ValueError(f"out_tok_stride={stride} requested token capture, but compiled graph has no outputs")
                first_out = views[0]
                if first_out.numel() == 0:
                    raise ValueError(f"out_tok_stride={stride} requested token capture, but output tensor is empty")
                if first_out.dtype in (torch.int32, torch.int64, torch.uint8, torch.int16):
                    tok_val = int(first_out.reshape(-1)[0].item())
                else:
                    tok_val = int(first_out.reshape(-1).argmax().item())
                sampled_tokens.append(tok_val)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return wall_ms / float(steps), wall_ms, sampled_tokens

    def submit_step(self, *inputs: torch.Tensor) -> Any:
        return self._executor.submit_step(*inputs)

    def wait_step(self, pending: Any) -> Any:
        out = self._executor.wait_step(pending)
        if out is None:
            self._last_outputs = []
        elif isinstance(out, tuple):
            self._last_outputs = list(out)
        else:
            self._last_outputs = [out]
        return out

    def run_steps(self, step_inputs: Sequence[torch.Tensor | Sequence[torch.Tensor]], *, max_in_flight: int | None = None) -> Any:
        return self._executor.run_steps(step_inputs, max_in_flight=max_in_flight)

    @property
    def direct_ring_summary(self) -> dict[str, Any]:
        return self._executor.direct_ring_summary

    def barrier(self) -> None:
        if self._executor._direct_ring is not None:
            self._executor._direct_ring.barrier()

    def close(self) -> None:
        self._executor.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, AttributeError):
            pass


def _extract_param_tensors(exported_program: Any) -> dict[str, torch.Tensor]:
    params: dict[str, torch.Tensor] = {}
    state_dict = getattr(exported_program, "state_dict", None)
    sig = getattr(exported_program, "graph_signature", None)
    if isinstance(state_dict, Mapping) and sig is not None:
        for map_attr in ("inputs_to_parameters", "inputs_to_buffers"):
            mapping = getattr(sig, map_attr, None)
            if isinstance(mapping, Mapping):
                for placeholder_name, target_fqn in mapping.items():
                    t = state_dict.get(target_fqn)
                    if isinstance(t, torch.Tensor):
                        params[str(placeholder_name)] = t.detach().cpu().contiguous()
    return params


_FX_LOWER_OPTIONAL_KWARGS: frozenset[str] = frozenset({
    "enable_ir_passes",
    "enable_auto_residual_carry",
    "min_snr_db",
    "fuse_gated_ffn",
    "desugar_einsum",
    "opaque_op_kind",
})
_COMPILE_DP_OPTIONAL_KWARGS: frozenset[str] = frozenset({
    "candidate_states",
    "input_names",
    "output_names",
    "memory_budget_bytes",
    "enforce_weight_basis",
    "run_egraph",
    "pinned_edge_states",
    "extensive_digest",
    "timing_duals_summary",
    "cluster",
    "dma_caps",
    "fabric",
    "transport_profile",
    "error_budget",
    "weight_codecs",
    "participants",
    "forced_strip_count",
})


def _validate_wire_mode(wire_mode: str | None) -> str | None:
    if wire_mode is None:
        return None
    wm = str(wire_mode).strip().lower()
    if wm not in WIRE_MODE_MAP:
        raise ValueError(f"Unsupported wire_mode {wire_mode!r}; expected one of {sorted(WIRE_MODE_MAP)}")
    return wm


def lower_fx_to_mesh_ir(
    exported_program: Any,
    *,
    world_size: int = 1,
    rank: int = 0,
    wire_mode: str | None = None,
    hardware: str = "m5_ultra",
    node_arch: Any = None,
    coded_ir: CodedIR | None = None,
    **kwargs: Any,
) -> MeshIRGraph:
    """Lift a ``torch.export.ExportedProgram`` or ``fx.GraphModule`` to ``MeshIRGraph`` via ``fx_lower``."""
    unknown = sorted(k for k in kwargs if k not in _FX_LOWER_OPTIONAL_KWARGS)
    if unknown:
        raise TypeError(f"lower_fx_to_mesh_ir() got unexpected keyword argument(s): {', '.join(unknown)}")
    wm = _validate_wire_mode(wire_mode)
    cir = require_coded_ir(coded_ir) if coded_ir is not None else None
    if exported_program is None and cir is not None:
        ir_graph = coded_ir_to_mesh_ir_graph(cir)
        ctx_meta = {
            **dict(ir_graph.metadata),
            "node_arch": resolve_node_arch_safe(node_arch, hardware),
            "world_size": max(1, int(world_size)),
            "rank": int(rank),
        }
        ir_graph = ir_graph.derive(metadata=ctx_meta, pass_name="fx_metal.coded_ir_context")
        if bool(kwargs.get("enable_ir_passes", False)):
            ir_graph = run_numerics_ir_pipeline(
                ir_graph,
                tp_size=max(1, int(world_size)),
                tp_rank=int(rank),
                min_snr_db=kwargs.get("min_snr_db"),
                enable_auto_residual_carry=bool(kwargs.get("enable_auto_residual_carry", False)),
            )
    else:
        ir_graph = _fx_lower_to_ir(
            exported_program,
            world_size=world_size,
            rank=rank,
            hardware=hardware,
            node_arch=node_arch,
            **kwargs,
        )
        if cir is not None:
            cir_graph = coded_ir_to_mesh_ir_graph(cir)
            merged_meta = {
                **dict(ir_graph.metadata),
                **dict(cir_graph.metadata),
            }
            new_values = dict(ir_graph.values)
            for vid, val in ir_graph.values.items():
                if (cv := cir_graph.values.get(vid)) is not None:
                    new_values[vid] = dc_replace(
                        val,
                        codec_expr=cv.codec_expr if cv.codec_expr is not None else val.codec_expr,
                        codec_descriptor=cv.codec_descriptor if cv.codec_descriptor is not None else val.codec_descriptor,
                        basis=cv.basis,
                        in_hadamard_basis=cv.in_hadamard_basis,
                        domain=cv.domain,
                        is_persistent=bool(val.is_persistent or cv.is_persistent),
                        mem_scope=MemScope.KV_POOL if cv.mem_scope == MemScope.KV_POOL else val.mem_scope,
                        provenance=cv.provenance if cv.provenance is not None else val.provenance,
                        metadata={**val.metadata, **cv.metadata},
                    )
            unfolded_map: Mapping[str, Any] = cir_graph.metadata.get("unfolded_diag_edges", {})
            tile_plans_map = cir.tile_plans
            crossing_plans_map = cir.crossing_plans
            new_nodes = []
            for nd in ir_graph.nodes:
                ad = dict(nd.attrs) if isinstance(nd.attrs, Mapping) else {}
                nid = str(ad.get("node_id") or ad.get("fx_node") or ad.get("name") or "")
                if nid and nid in tile_plans_map:
                    ad["tile_plan"] = tile_plans_map[nid]
                if nid and nid in crossing_plans_map:
                    ad["crossing_plan"] = crossing_plans_map[nid]
                if nid and (rep_c := cir.representations.get(nid)) is not None:
                    ad.setdefault("wire_codec_expr", rep_c.codec)
                if nd.inputs and (in0 := nd.inputs[0]) is not None and (rep_x := cir.representations.get(in0)) is not None:
                    ad.setdefault("coded_in_rep", rep_x)
                if len(nd.inputs) > 1 and (in1 := nd.inputs[1]) is not None:
                    if (rep_w := cir.representations.get(in1)) is not None:
                        ad.setdefault("coded_weight_rep", rep_w)
                    if (cv_w := cir_graph.values.get(in1)) is not None and cv_w.domain == DataDomain.WEIGHT and cv_w.codec_expr is not None:
                        ad.setdefault("weight_codec", cv_w.codec_expr)
                if nd.outputs and (out0 := nd.outputs[0]) is not None and (rep_o := cir.representations.get(out0)) is not None:
                    ad.setdefault("coded_out_rep", rep_o)
                edge_keys = [e for e in (*(x for x in nd.inputs if x is not None), *(x for x in nd.outputs if x is not None), nid) if e]
                if any(unfolded_map.get(e, False) for e in edge_keys):
                    ad["unfolded_diag"] = True
                new_nodes.append(dc_replace(nd, attrs=ad) if ad != nd.attrs else nd)
            merged_ledger = ir_graph.solver_ledger.merge(cir.solver_ledger, allow_refine=True)
            ir_graph = ir_graph.derive(
                nodes=new_nodes,
                values=new_values,
                metadata=merged_meta,
                solver_ledger=merged_ledger,
                pass_name="fx_metal.attach_coded_ir",
            )
    if wm is not None:
        new_meta = {**dict(ir_graph.metadata), "wire_mode": wm}
        new_nodes = list(ir_graph.nodes)
        if wm != "auto":
            updated_nodes = []
            for nd in new_nodes:
                ad = nd.attrs if isinstance(nd.attrs, Mapping) else {}
                is_transfer = bool(
                    ad.get("collective")
                    or ad.get("transfer_edge")
                    or str(ad.get("op_kind", "")).strip().lower() == "transfer"
                )
                if is_transfer and "wire_codec_expr" not in ad and "wire_codec" not in ad and "wire_mode" not in ad:
                    updated_nodes.append(dc_replace(nd, attrs={**dict(ad), "wire_mode": wm}))
                else:
                    updated_nodes.append(nd)
            new_nodes = updated_nodes
        ir_graph = ir_graph.derive(
            nodes=new_nodes,
            metadata=new_meta,
            pass_name="fx_metal.apply_wire_mode",
        )
    return ir_graph


def solve_metal_graph_lowering_plan(
    ir_graph: MeshIRGraph,
    node_arch: str | NodeArch | None = None,
    *,
    candidate_states: Sequence[Any] | None = None,
) -> Any:
    """Solve optimal per-op ``EdgeReprState`` & ``ParetoTilePlan`` via ``graph_lowering_dp``."""
    node = resolve_node_arch_safe(node_arch, hardware=node_arch if isinstance(node_arch, str) else "m5_ultra")
    return solve_graph_lowering_plan(ir_graph, node, candidate_states=candidate_states)


def compile_solved_tile_graph_to_metal(
    ir_graph_or_solved: MeshIRGraph | SolvedTileGraph,
    node_arch: str | NodeArch | None = None,
    *,
    candidate_states: Sequence[Any] | None = None,
    param_tensors: Mapping[str, torch.Tensor] | None = None,
    world_size: int = 1,
    rank: int = 0,
) -> CompiledMetalSolvedGraph:
    """Compile a ``MeshIRGraph`` or ``SolvedTileGraph`` directly to ``CompiledMetalSolvedGraph``."""
    node = resolve_node_arch_safe(node_arch, hardware=node_arch if isinstance(node_arch, str) else "m5_ultra")
    if isinstance(ir_graph_or_solved, SolvedTileGraph):
        solved = ir_graph_or_solved
    else:
        lift_mesh_ir_to_tile_graph(ir_graph_or_solved)
        solved = compile_to_solved_tile_graph(
            ir_graph_or_solved,
            node,
            candidate_states=candidate_states,
            world_size=world_size,
            rank=rank,
        )
    return CompiledMetalSolvedGraph.from_solved_tile_graph(
        solved, node_arch=node, param_tensors=param_tensors, world_size=world_size, rank=rank
    )


def lower_tile_program_via_solver(
    prog: Any,
    node_arch: str | NodeArch | None = None,
    *,
    measure_fn: Callable[[Any], float] | None = None,
) -> LoweredDispatchArtifact:
    """Solve and lower one ``TileMonoidProgram`` strictly via ``solver_dispatch.solve_and_lower``."""
    node = resolve_node_arch_safe(node_arch, hardware=node_arch if isinstance(node_arch, str) else "m5_ultra")
    return solve_and_lower(prog, node, measure_fn=measure_fn)


def compile_fx_to_metal(
    exported_program: Any,
    *,
    world_size: int = 1,
    rank: int = 0,
    wire_mode: str | None = None,
    hardware: str | None = None,
    node_arch: Any = None,
    coded_ir: CodedIR | None = None,
    param_tensors: Mapping[str, torch.Tensor] | None = None,
    state_pairs: Sequence[tuple[str, str]] = (),
    persistent_ports: Sequence[Any] = (),
    page_table_plan: Any = None,
    program_id: str | None = None,
    shared_page_table_buf: Any = None,
    **kwargs: Any,
) -> CompiledFXMetal:
    """Compile a ``torch.export.ExportedProgram`` through ONE unified Apple Silicon pipeline:

    ``fx_lower.lower_fx_to_mesh_ir -> graph_lowering_dp.compile_to_solved_tile_graph -> CompiledMetalSolvedGraph``
    """
    allowed = _FX_LOWER_OPTIONAL_KWARGS | _COMPILE_DP_OPTIONAL_KWARGS
    unknown = sorted(k for k in kwargs if k not in allowed)
    if unknown:
        raise TypeError(f"compile_fx_to_metal() got unexpected keyword argument(s): {', '.join(unknown)}")
    lower_kw = {k: v for k, v in kwargs.items() if k in _FX_LOWER_OPTIONAL_KWARGS}
    dp_kw = {k: v for k, v in kwargs.items() if k in _COMPILE_DP_OPTIONAL_KWARGS}

    t0 = time.perf_counter()
    node = resolve_node_arch_safe(node_arch, hardware=hardware or "m5_ultra")
    wm = _validate_wire_mode(wire_mode) or "auto"
    cir = require_coded_ir(coded_ir) if coded_ir is not None else None

    ir_graph = lower_fx_to_mesh_ir(
        exported_program,
        world_size=world_size,
        rank=rank,
        wire_mode=wm,
        hardware=node.sku_id,
        node_arch=node,
        coded_ir=cir,
        **lower_kw,
    )
    out_names: list[str] = []
    kept_nodes = []
    for nd in ir_graph.nodes:
        if isinstance(nd.attrs, Mapping) and bool(nd.attrs.get("is_graph_output")) and not nd.outputs:
            out_names.extend(i for i in nd.inputs if i is not None and i not in out_names)
        else:
            kept_nodes.append(nd)
    if out_names:
        ir_graph = ir_graph.derive(nodes=kept_nodes, values=dict(ir_graph.values), metadata=dict(ir_graph.metadata), pass_name="fx_metal._strip_outputs")
    lift_mesh_ir_to_tile_graph(ir_graph)
    eff_output_names = dp_kw.pop("output_names", None)
    if eff_output_names is None and out_names:
        eff_output_names = tuple(out_names)
    solved = compile_to_solved_tile_graph(
        ir_graph,
        node,
        output_names=eff_output_names,
        state_pairs=state_pairs,
        persistent_ports=persistent_ports,
        coded_ir=cir,
        world_size=world_size,
        rank=rank,
        **dp_kw,
    )
    params = dict(_extract_param_tensors(exported_program))
    if param_tensors:
        params.update({k: v.detach().cpu().contiguous() for k, v in param_tensors.items()})

    executor = CompiledMetalSolvedGraph.from_solved_tile_graph(
        solved,
        node_arch=node,
        param_tensors=params,
        page_table_plan=page_table_plan,
        program_id=program_id,
        shared_page_table_buf=shared_page_table_buf,
        world_size=world_size,
        rank=rank,
    )
    cap = resolve_air_capability()
    weight_bytes = sum(int(t.numel() * t.element_size()) for t in params.values())
    crossings = len(executor.transfer_edges)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    stats = FXCompileStats(
        fx_nodes=len(ir_graph.nodes),
        fused_ops=len(solved.ops),
        crossings=crossings,
        arena_bytes=int(executor.arena_bytes),
        weight_bytes=weight_bytes,
        wire_mode=wm,
        ir_passes=("fx_lower", "graph_lowering_dp", "solver_dispatch", "metal_solved_exec"),
        page_table_bytes=int(solved.total_arena_bytes),
        lowering_backend="air",
        air_capability_key=cap.key if cap is not None else "",
        air_kernels_compiled=executor.dispatch_count,
        air_ops_covered=len(solved.ops),
        air_compile_ms=round(compile_ms, 3),
        graph_lowering_plan_summary=solved.to_summary_dict(),
    )
    return CompiledFXMetal(executor, stats)


__all__ = [
    "CompiledFXMetal",
    "FXCompileStats",
    "WIRE_MODE_MAP",
    "compile_fx_to_metal",
    "compile_solved_tile_graph_to_metal",
    "lower_fx_to_mesh_ir",
    "lower_tile_program_via_solver",
    "quantize_nvfp4_2d",
    "solve_metal_graph_lowering_plan",
]
