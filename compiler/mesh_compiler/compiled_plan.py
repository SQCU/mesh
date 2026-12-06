# SPDX-License-Identifier: Apache-2.0
"""Canonical Entry-B (``CompiledOpPlan``) & Scoped Workspace Ownership for MeshIR."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from .abi_schema import EDGE_BUFFER_ALIGN_BYTES
from .codec_algebra import (
    CodecExpr, EquivalenceWitness, LoweringCertificate, MemScope, NoFeasiblePlanError,
    NumericsContract, WorkloadContract, best_hw_operand_for_codec, resolve_target_node,
)
from .hardware_model import HwOperand

if TYPE_CHECKING:
    from .graph_lowering_dp import EdgeReprState, SolvedTileGraph
    from .hardware_model import NodeArch
    from .numerics_ir import MeshIRGraph
    from .wave_arena_ir import PersistentStatePort

_ALLOWED_WITNESSES = {
    NumericsContract.BIT_EXACT: frozenset({"weak_bisim"}),
    NumericsContract.BOUNDED_ROUNDING: frozenset({"weak_bisim", "bounded_rounding"}),
    NumericsContract.TRUTH_RELATIVE_REFINEMENT: frozenset({"weak_bisim", "bounded_rounding", "truth_relative_refinement"}),
    NumericsContract.APPROX_VARIANT: frozenset({"weak_bisim", "bounded_rounding", "truth_relative_refinement", "approx_variant"}),
}
_ALLOWED_NODE_NUMERICS = {
    NumericsContract.BIT_EXACT: frozenset({NumericsContract.BIT_EXACT}),
    NumericsContract.BOUNDED_ROUNDING: frozenset({NumericsContract.BIT_EXACT, NumericsContract.BOUNDED_ROUNDING}),
    NumericsContract.TRUTH_RELATIVE_REFINEMENT: frozenset({NumericsContract.BIT_EXACT, NumericsContract.BOUNDED_ROUNDING, NumericsContract.TRUTH_RELATIVE_REFINEMENT}),
    NumericsContract.APPROX_VARIANT: frozenset(NumericsContract),
}


class EntrypointKind(str, Enum):
    FX_SUBGRAPH = "fx_subgraph"
    COMPILED_OP_PLAN = "compiled_op_plan"


@dataclass(frozen=True)
class WorkspaceSlotSpec:
    slot_id: int
    byte_offset: int
    nbytes: int
    align: int = EDGE_BUFFER_ALIGN_BYTES
    value_names: tuple[str, ...] = ()
    mem_scope: MemScope = MemScope.TRANSIENT_ARENA


@dataclass(frozen=True)
class ScopedWorkspacePlan:
    scope_id: str
    stream_key: str
    capture_safe: bool
    total_bytes: int
    slots: tuple[WorkspaceSlotSpec, ...] = ()
    escaped_values: tuple[str, ...] = ()

    def validate(self, ir_graph: MeshIRGraph | None = None) -> None:
        if not self.scope_id or not self.stream_key or self.total_bytes < 0:
            raise NoFeasiblePlanError(f"Invalid ScopedWorkspacePlan({self.scope_id!r}, {self.stream_key!r}, {self.total_bytes})")
        esc, seen, intervals = set(self.escaped_values), set(), []
        for s in self.slots:
            if s.slot_id < 0 or s.slot_id in seen or s.align < 1 or s.byte_offset < 0 or s.nbytes <= 0 or (s.byte_offset % s.align) != 0 or s.byte_offset + s.nbytes > self.total_bytes:
                raise NoFeasiblePlanError(f"Invalid workspace slot {s.slot_id}")
            seen.add(s.slot_id)
            if any(vn in esc or (ir_graph is not None and (v := ir_graph.values.get(vn)) is not None and v.is_persistent) for vn in s.value_names):
                raise NoFeasiblePlanError(f"Escaped or persistent value in workspace slot {s.slot_id}")
            if ir_graph is not None and any(ir_graph.is_co_reachable(va, vb) for i, va in enumerate(s.value_names) for vb in s.value_names[i + 1 :]):
                raise NoFeasiblePlanError(f"Co-reachable values share slot {s.slot_id}")
            intervals.append((s.byte_offset, s.byte_offset + s.nbytes, s.slot_id))
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise NoFeasiblePlanError("Overlapping workspace slots")


class ScopedWorkspaceOwner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buffers: dict[tuple[tuple[str, int], str, str], Any] = {}

    @staticmethod
    def _normalize_device(device: Any) -> tuple[Any, tuple[str, int]]:
        import torch

        dev = torch.device("cpu") if device is None else torch.device(device)
        idx = (torch.cuda.current_device() if torch.cuda.is_available() else 0) if (dev.type == "cuda" and dev.index is None) else dev.index
        return (torch.device("cuda", idx) if dev.type == "cuda" and dev.index is None else dev), (dev.type, -1 if idx is None else int(idx))

    @staticmethod
    def default_stream_key(device: Any = None) -> str:
        import torch

        dev, (dt, di) = ScopedWorkspaceOwner._normalize_device(device)
        return f"cuda:{di}:{int(torch.cuda.current_stream(dev).cuda_stream)}" if (dt == "cuda" and torch.cuda.is_available()) else f"{dt}:{di}:default"

    def acquire_buffer(self, plan: ScopedWorkspacePlan, *, device: Any = None, stream_key: str | None = None) -> Any:
        import torch

        plan.validate()
        dev, dk = self._normalize_device(device)
        eff = plan.stream_key if stream_key is None else stream_key
        if not eff:
            raise NoFeasiblePlanError("stream_key must be non-empty")
        with self._lock:
            buf = self._buffers.get((dk, eff, plan.scope_id))
            if buf is None or int(buf.numel()) < plan.total_bytes:
                self._buffers[(dk, eff, plan.scope_id)] = buf = torch.empty((max(int(plan.total_bytes), 0),), dtype=torch.uint8, device=dev)
            return buf[: plan.total_bytes]

    def slot_view(self, plan: ScopedWorkspacePlan, slot_id: int, *, dtype: Any = None, shape: tuple[int, ...] | None = None, device: Any = None, stream_key: str | None = None) -> Any:
        slot = next((s for s in plan.slots if s.slot_id == slot_id), None)
        if slot is None:
            raise KeyError(f"Workspace slot_id={slot_id} not found in scope {plan.scope_id!r}")
        raw = self.acquire_buffer(plan, device=device, stream_key=stream_key)[slot.byte_offset : slot.byte_offset + slot.nbytes]
        raw = raw.view(dtype) if dtype is not None else raw
        return raw.reshape(shape) if shape is not None else raw

    def slot_views(self, plan: ScopedWorkspacePlan, *, device: Any = None, stream_key: str | None = None) -> dict[int, Any]:
        buf = self.acquire_buffer(plan, device=device, stream_key=stream_key)
        return {s.slot_id: buf[s.byte_offset : s.byte_offset + s.nbytes] for s in plan.slots}

    def release(self, scope_id: str | None = None, *, stream_key: str | None = None, device: Any = None) -> int:
        dk = self._normalize_device(device)[1] if device is not None else None
        with self._lock:
            dead = [k for k in self._buffers if (dk is None or k[0] == dk) and (stream_key is None or k[1] == stream_key) and (scope_id is None or k[2] == scope_id)]
            for k in dead:
                del self._buffers[k]
            return len(dead)

    def active_keys(self) -> tuple[tuple[tuple[str, int], str, str], ...]:
        with self._lock:
            return tuple(sorted(self._buffers))


def _canon(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        return _canon(asdict(obj))
    if isinstance(obj, dict):
        return [[_canon(k), _canon(v)] for k, v in sorted(obj.items(), key=lambda x: repr(x[0]))]
    if isinstance(obj, (list, tuple)):
        return [_canon(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_canon(x) for x in obj), key=lambda x: json.dumps(x, sort_keys=True))
    return repr(obj)


@dataclass(frozen=True)
class CompiledOpPlan:
    op_kind: str
    target: str
    contract: WorkloadContract
    profile_id: str
    ir_graph: MeshIRGraph
    workspace_plan: ScopedWorkspacePlan
    witnesses: tuple[EquivalenceWitness, ...] = ()
    digest: str = ""
    certificates: tuple[LoweringCertificate, ...] = ()
    entrypoint: EntrypointKind = EntrypointKind.COMPILED_OP_PLAN

    def _effective_certificates(self) -> tuple[LoweringCertificate, ...]:
        return self.certificates or tuple(n.cert for n in self.ir_graph.nodes if n.cert is not None)

    def plan_digest(self) -> str:
        payload = {"entrypoint": self.entrypoint.value, "op_kind": self.op_kind, "target": self.target, "profile_id": self.profile_id, "digest": self.digest, "contract": _canon(self.contract), "workspace_plan": _canon(self.workspace_plan), "witnesses": _canon(self.witnesses), "certificates": _canon(self._effective_certificates()), "ir_values": [(k, _canon(v)) for k, v in sorted(self.ir_graph.values.items())], "ir_nodes": [_canon(n) for n in self.ir_graph.nodes], "ir_preds": [[i, sorted(p)] for i, p in sorted(self.ir_graph.preds.items())]}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def _validate_witness(self, w: EquivalenceWitness, num: NumericsContract) -> None:
        if w.kind not in _ALLOWED_WITNESSES[num] or not w.rule or not math.isfinite(w.achieved_snr_db) or not math.isfinite(w.eps_kl) or w.eps_kl < 0.0 or (num == NumericsContract.BIT_EXACT and w.eps_kl != 0.0):
            raise NoFeasiblePlanError(f"Invalid witness {w} under {num.value}")

    def verify(self) -> None:
        if not self.op_kind or not self.ir_graph.nodes:
            raise NoFeasiblePlanError("CompiledOpPlan requires non-empty op_kind and >= 1 IR node")
        if not self.profile_id:
            raise NoFeasiblePlanError("CompiledOpPlan requires a non-empty profile_id")
        try:
            arch = resolve_target_node(self.target)
        except KeyError as exc:
            raise NoFeasiblePlanError(f"Unknown target {self.target!r} for profile {self.profile_id!r}") from exc
        is_cuda = arch.backend == "cuda_sm120"
        if self.workspace_plan.capture_safe and not is_cuda:
            raise NoFeasiblePlanError(f"Capture-safe CUDA graph plan is not supported on backend {arch.backend!r}")
        feats = {
            arch.backend, arch.sku_id,
            *(str(f) for n in self.ir_graph.nodes for f in n.attrs.get("features", ())),
            "fp32_native", "softcap",
            *({"cudagraph", "cudagraph_safe"} if (is_cuda and self.workspace_plan.capture_safe) else ()),
            *({"fp32_provenance"} if any(v.provenance is not None and v.provenance.is_fp32_true for v in self.ir_graph.values.values()) else ()),
        }
        if missing_f := [r for r in self.contract.mandatory_features if r not in feats]:
            raise NoFeasiblePlanError(f"Unsupported mandatory features {missing_f}")
        if len(self.ir_graph.preds) != len(self.ir_graph.nodes):
            self.ir_graph.build_partial_order()
        self.workspace_plan.validate(self.ir_graph)
        num, certs, covered, all_w = self.contract.numerics, self._effective_certificates(), set(), list(self.witnesses)
        for w in self.witnesses:
            self._validate_witness(w, num)
        if not certs:
            raise NoFeasiblePlanError("CompiledOpPlan requires LoweringCertificate entries")
        for c in certs:
            if not (0 <= c.node_idx < len(self.ir_graph.nodes)) or not c.uniform_barrier_ok or not c.alignment_ok or not c.witnesses or (c.workspace_scope_id is not None and c.workspace_scope_id != self.workspace_plan.scope_id):
                raise NoFeasiblePlanError(f"Invalid certificate for node {c.node_idx}")
            if (p2p := c.p2p_sync_cert) is not None and (p2p.get("uniform_barrier_ok") is False or p2p.get("rank_pairing_ok") is False or (p2p.get("sync_mode") == "device_monotonic_epoch" and not p2p.get("retire_verified", False))):
                raise NoFeasiblePlanError(f"Invalid p2p_sync_cert on node {c.node_idx}")
            for w in c.witnesses:
                self._validate_witness(w, num)
                all_w.append(w)
            covered.add(c.node_idx)
        if len(covered) < len(self.ir_graph.nodes):
            raise NoFeasiblePlanError(f"Uncertified IR nodes: {sorted(set(range(len(self.ir_graph.nodes))) - covered)}")
        for i, nd in enumerate(self.ir_graph.nodes):
            if nd.numerics not in _ALLOWED_NODE_NUMERICS[num]:
                raise NoFeasiblePlanError(f"Node {i} numerics {nd.numerics.value} violates {num.value}")
            if nd.effects.collective is not None and len(set(nd.effects.collective.group_ranks)) != len(nd.effects.collective.group_ranks):
                raise NoFeasiblePlanError(f"Node {i} collective has duplicate group_ranks")
            ce = nd.attrs.get("codec_expr")
            if isinstance(ce, CodecExpr):
                best_op = best_hw_operand_for_codec(ce, arch)
                if best_op != HwOperand.F32 and not arch.supports_mma(best_op):
                    raise NoFeasiblePlanError(f"Node {i} codec {ce.label()!r} requires unsupported operand {best_op.value} on {arch.sku_id!r}")
            hw_op = nd.attrs.get("hw_operand")
            if isinstance(hw_op, HwOperand) and hw_op != HwOperand.F32 and not arch.supports_mma(hw_op):
                raise NoFeasiblePlanError(f"Node {i} requires unsupported HwOperand {hw_op.value} on {arch.sku_id!r}")
        if num == NumericsContract.TRUTH_RELATIVE_REFINEMENT:
            provs = [v.provenance for v in self.ir_graph.values.values() if v.provenance is not None]
            if not any(w.kind == "truth_relative_refinement" for w in all_w) or not any(p.is_fp32_true for p in provs) or any(p.has_bf16_downcast for p in provs):
                raise NoFeasiblePlanError("TRUTH_RELATIVE_REFINEMENT requires witness and clean FP32 provenance")

    def to_solved_tile_graph(
        self, node: str | NodeArch | None = None, *, candidate_states: tuple[EdgeReprState, ...] | list[EdgeReprState] | None = None,
        input_names: tuple[str, ...] | list[str] | None = None, output_names: tuple[str, ...] | list[str] | None = None,
        memory_budget_bytes: int | None = None, enforce_weight_basis: bool = True, run_egraph: bool = True,
        state_pairs: tuple[tuple[str, str], ...] = (), persistent_ports: tuple[PersistentStatePort, ...] = (),
        pinned_edge_states: dict[str, EdgeReprState] | None = None,
    ) -> SolvedTileGraph:
        from .codec_algebra import resolve_target_node
        from .graph_lowering_dp import compile_to_solved_tile_graph

        return compile_to_solved_tile_graph(self.ir_graph, resolve_target_node(self.target if node is None else node), candidate_states=candidate_states, input_names=input_names, output_names=output_names, memory_budget_bytes=memory_budget_bytes, enforce_weight_basis=enforce_weight_basis, run_egraph=run_egraph, state_pairs=state_pairs, persistent_ports=persistent_ports, pinned_edge_states=pinned_edge_states)


def build_compiled_op_plan(op_kind: str, target: str, contract: WorkloadContract, profile_id: str, ir_graph: MeshIRGraph, workspace_plan: ScopedWorkspacePlan, witnesses: tuple[EquivalenceWitness, ...] = (), digest: str = "", *, certificates: tuple[LoweringCertificate, ...] | None = None) -> CompiledOpPlan:
    if len(ir_graph.preds) != len(ir_graph.nodes):
        ir_graph.build_partial_order()
    ew = tuple(witnesses)
    ec = tuple(certificates) if certificates is not None else tuple(nd.cert if nd.cert is not None else LoweringCertificate(idx, ew, uniform_barrier_ok=True, alignment_ok=True, workspace_scope_id=workspace_plan.scope_id) for idx, nd in enumerate(ir_graph.nodes) if nd.cert is not None or ew)
    plan = CompiledOpPlan(op_kind, target, contract, profile_id, ir_graph, workspace_plan, ew, digest or "", ec)
    plan.verify()
    return plan


__all__ = ["CompiledOpPlan", "EntrypointKind", "ScopedWorkspaceOwner", "ScopedWorkspacePlan", "WorkspaceSlotSpec", "build_compiled_op_plan"]
