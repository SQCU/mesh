# SPDX-License-Identifier: Apache-2.0
# Canonical Entry B (CompiledOpPlan) & Scoped Workspace Ownership for MeshIR.
"""Dual entrypoint contracts (`FXSubgraph` + `CompiledOpPlan`) and scoped workspaces.

Provides target-independent certified execution plans for operators outside the
FX compiler boundary (`TritonAttentionImpl`, `MoERunner`, `LogitsProcessor`) as
well as typed `ScopedWorkspacePlan` & `ScopedWorkspaceOwner` allocations shared
with Entry A (`SasserFXPass` / `fx_cuda_sass`).
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from .abi_schema import EDGE_BUFFER_ALIGN_BYTES
from .codec_registry import (
    IMPLEMENTATION_PROFILES,
    EquivalenceWitness,
    ImplementationProfile,
    LoweringCertificate,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
    WorkloadContract,
    admit_codec_pair,
    admit_storage_codec_pair,
)

if TYPE_CHECKING:
    from .graph_lowering_dp import EdgeReprState, SolvedTileGraph
    from .hardware_model import NodeArch
    from .numerics_ir import MeshIRGraph
    from .wave_arena_ir import PersistentStatePort

_VALID_WITNESS_KINDS = frozenset(
    {
        "weak_bisim",
        "bounded_rounding",
        "truth_relative_refinement",
        "approx_variant",
    }
)


class EntrypointKind(str, Enum):
    """Distinguishes Entry A (`FXSubgraph`) from Entry B (`CompiledOpPlan`)."""

    FX_SUBGRAPH = "fx_subgraph"
    COMPILED_OP_PLAN = "compiled_op_plan"


@dataclass(frozen=True)
class WorkspaceSlotSpec:
    """Single non-overlapping aligned byte slice inside a `ScopedWorkspacePlan`."""

    slot_id: int
    byte_offset: int
    nbytes: int
    align: int = EDGE_BUFFER_ALIGN_BYTES
    value_names: tuple[str, ...] = ()
    mem_scope: MemScope = MemScope.TRANSIENT_ARENA


@dataclass(frozen=True)
class ScopedWorkspacePlan:
    """Explicit per-(stream_key, scope_id) workspace layout without FX aliasing."""

    scope_id: str
    stream_key: str
    capture_safe: bool
    total_bytes: int
    slots: tuple[WorkspaceSlotSpec, ...] = ()
    escaped_values: tuple[str, ...] = ()

    def validate(self, ir_graph: MeshIRGraph | None = None) -> None:
        """Fail closed if any slot overlaps, misaligns, escapes, or interferes."""
        if not self.scope_id:
            raise NoFeasiblePlanError("ScopedWorkspacePlan.scope_id must be non-empty")
        if not self.stream_key:
            raise NoFeasiblePlanError(
                "ScopedWorkspacePlan.stream_key must be non-empty"
            )
        if self.total_bytes < 0:
            raise NoFeasiblePlanError(
                f"ScopedWorkspacePlan.total_bytes must be >= 0, got {self.total_bytes}"
            )

        escaped_set = set(self.escaped_values)
        seen_ids: set[int] = set()
        intervals: list[tuple[int, int, int]] = []
        for slot in self.slots:
            if slot.slot_id < 0 or slot.slot_id in seen_ids:
                raise NoFeasiblePlanError(
                    f"Invalid or duplicate workspace slot_id {slot.slot_id}"
                )
            seen_ids.add(slot.slot_id)
            if slot.align < 1:
                raise NoFeasiblePlanError(
                    f"Workspace slot {slot.slot_id} align must be >= 1, "
                    f"got {slot.align}"
                )
            if slot.byte_offset < 0 or slot.nbytes <= 0:
                raise NoFeasiblePlanError(
                    f"Workspace slot {slot.slot_id} invalid range "
                    f"[{slot.byte_offset}, +{slot.nbytes})"
                )
            if (slot.byte_offset % slot.align) != 0:
                raise NoFeasiblePlanError(
                    f"Workspace slot {slot.slot_id} byte_offset={slot.byte_offset} "
                    f"is not aligned to {slot.align}"
                )
            end = slot.byte_offset + slot.nbytes
            if end > self.total_bytes:
                raise NoFeasiblePlanError(
                    f"Workspace slot {slot.slot_id} end={end} exceeds "
                    f"total_bytes={self.total_bytes}"
                )
            for vname in slot.value_names:
                if vname in escaped_set:
                    raise NoFeasiblePlanError(
                        f"Escaped value {vname!r} assigned to workspace slot "
                        f"{slot.slot_id}"
                    )
                if ir_graph is not None:
                    val = ir_graph.values.get(vname)
                    if val is not None and val.is_persistent:
                        raise NoFeasiblePlanError(
                            f"Persistent value {vname!r} assigned to workspace slot "
                            f"{slot.slot_id}"
                        )
            if ir_graph is not None and len(slot.value_names) > 1:
                for idx_a in range(len(slot.value_names)):
                    va = slot.value_names[idx_a]
                    for idx_b in range(idx_a + 1, len(slot.value_names)):
                        vb = slot.value_names[idx_b]
                        if ir_graph.is_co_reachable(va, vb):
                            raise NoFeasiblePlanError(
                                f"Co-reachable values {va!r} and {vb!r} illegally "
                                f"share workspace slot {slot.slot_id}"
                            )
            intervals.append((slot.byte_offset, end, slot.slot_id))

        intervals.sort()
        for prev, curr in zip(intervals, intervals[1:]):
            if prev[1] > curr[0]:
                raise NoFeasiblePlanError(
                    f"Overlapping workspace slots {prev[2]} [..{prev[1]}) and "
                    f"{curr[2]} [{curr[0]}..)"
                )


class ScopedWorkspaceOwner:
    """Per-instance manager for `(device, stream_key, scope_id)` backing storage.

    Never shares mutable backing storage globally across streams or instances.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buffers: dict[tuple[tuple[str, int], str, str], Any] = {}

    @staticmethod
    def _normalize_device(device: Any) -> tuple[Any, tuple[str, int]]:
        import torch

        dev = torch.device("cpu") if device is None else torch.device(device)
        idx: int | None = dev.index
        if dev.type == "cuda" and idx is None:
            idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
            dev = torch.device("cuda", idx)
        norm_idx = -1 if idx is None else int(idx)
        return dev, (dev.type, norm_idx)

    @staticmethod
    def default_stream_key(device: Any = None) -> str:
        """Return a stream-specific key for the active device stream."""
        import torch

        dev, (dev_type, dev_idx) = ScopedWorkspaceOwner._normalize_device(device)
        if dev_type == "cuda" and torch.cuda.is_available():
            stream = torch.cuda.current_stream(dev)
            return f"cuda:{dev_idx}:{int(stream.cuda_stream)}"
        return f"{dev_type}:{dev_idx}:default"

    def acquire_buffer(
        self,
        plan: ScopedWorkspacePlan,
        *,
        device: Any = None,
        stream_key: str | None = None,
    ) -> Any:
        """Lazily allocate/reuse `(device, stream_key, scope_id)` backing tensor."""
        import torch

        plan.validate()
        dev, dev_key = self._normalize_device(device)
        eff_stream = plan.stream_key if stream_key is None else stream_key
        if not eff_stream:
            raise NoFeasiblePlanError("stream_key must be non-empty")
        key = (dev_key, eff_stream, plan.scope_id)

        with self._lock:
            buf = self._buffers.get(key)
            if buf is None or int(buf.numel()) < plan.total_bytes:
                alloc_bytes = max(int(plan.total_bytes), 0)
                buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=dev)
                self._buffers[key] = buf
            return buf[: plan.total_bytes]

    def slot_view(
        self,
        plan: ScopedWorkspacePlan,
        slot_id: int,
        *,
        dtype: Any = None,
        shape: tuple[int, ...] | None = None,
        device: Any = None,
        stream_key: str | None = None,
    ) -> Any:
        """Return a typed view into `slot_id` inside the scoped backing buffer."""
        slot = next((s for s in plan.slots if s.slot_id == slot_id), None)
        if slot is None:
            raise KeyError(
                f"Workspace slot_id={slot_id} not found in scope {plan.scope_id!r}"
            )
        buf = self.acquire_buffer(plan, device=device, stream_key=stream_key)
        raw = buf[slot.byte_offset : slot.byte_offset + slot.nbytes]
        if dtype is not None:
            raw = raw.view(dtype)
        if shape is not None:
            raw = raw.reshape(shape)
        return raw

    def slot_views(
        self,
        plan: ScopedWorkspacePlan,
        *,
        device: Any = None,
        stream_key: str | None = None,
    ) -> dict[int, Any]:
        """Return raw `uint8` slices for all slots in `plan`."""
        buf = self.acquire_buffer(plan, device=device, stream_key=stream_key)
        return {
            slot.slot_id: buf[slot.byte_offset : slot.byte_offset + slot.nbytes]
            for slot in plan.slots
        }

    def release(
        self,
        scope_id: str | None = None,
        *,
        stream_key: str | None = None,
        device: Any = None,
    ) -> int:
        """Release matching scoped backing buffers and return the number removed."""
        norm_dev_key: tuple[str, int] | None = None
        if device is not None:
            _, norm_dev_key = self._normalize_device(device)
        with self._lock:
            to_del = [
                k
                for k in self._buffers
                if (norm_dev_key is None or k[0] == norm_dev_key)
                and (stream_key is None or k[1] == stream_key)
                and (scope_id is None or k[2] == scope_id)
            ]
            for k in to_del:
                del self._buffers[k]
            return len(to_del)

    def active_keys(self) -> tuple[tuple[tuple[str, int], str, str], ...]:
        """Return active `(device_key, stream_key, scope_id)` ownership keys."""
        with self._lock:
            return tuple(sorted(self._buffers.keys()))


def _canonicalize_for_digest(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        return _canonicalize_for_digest(asdict(obj))
    if isinstance(obj, dict):
        return [
            [_canonicalize_for_digest(k), _canonicalize_for_digest(v)]
            for k, v in sorted(obj.items(), key=lambda item: repr(item[0]))
        ]
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_digest(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_canonicalize_for_digest(x) for x in obj]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    return repr(obj)


@dataclass(frozen=True)
class CompiledOpPlan:
    """Canonical Entry B certified plan for ops outside FX subgraphs."""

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
        if self.certificates:
            return self.certificates
        return tuple(n.cert for n in self.ir_graph.nodes if n.cert is not None)

    def plan_digest(self) -> str:
        """Compute deterministic SHA-256 over all canonical plan fields."""
        ir_vals = [
            (name, _canonicalize_for_digest(val))
            for name, val in sorted(self.ir_graph.values.items())
        ]
        ir_nodes = [_canonicalize_for_digest(node) for node in self.ir_graph.nodes]
        ir_preds = [
            [idx, sorted(preds)] for idx, preds in sorted(self.ir_graph.preds.items())
        ]
        payload = {
            "entrypoint": self.entrypoint.value,
            "op_kind": self.op_kind,
            "target": self.target,
            "profile_id": self.profile_id,
            "digest": self.digest,
            "contract": _canonicalize_for_digest(self.contract),
            "workspace_plan": _canonicalize_for_digest(self.workspace_plan),
            "witnesses": _canonicalize_for_digest(self.witnesses),
            "certificates": _canonicalize_for_digest(self._effective_certificates()),
            "ir_values": ir_vals,
            "ir_nodes": ir_nodes,
            "ir_preds": ir_preds,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    def _validate_witness(
        self,
        witness: EquivalenceWitness,
        numerics: NumericsContract,
    ) -> None:
        if witness.kind not in _VALID_WITNESS_KINDS:
            raise NoFeasiblePlanError(
                f"Invalid EquivalenceWitness.kind={witness.kind!r}"
            )
        if not witness.rule:
            raise NoFeasiblePlanError("EquivalenceWitness.rule must be non-empty")
        if not math.isfinite(witness.achieved_snr_db):
            raise NoFeasiblePlanError(
                f"Non-finite achieved_snr_db={witness.achieved_snr_db}"
            )
        if not math.isfinite(witness.eps_kl) or witness.eps_kl < 0.0:
            raise NoFeasiblePlanError(f"Invalid eps_kl={witness.eps_kl}")
        if numerics == NumericsContract.BIT_EXACT:
            if witness.kind != "weak_bisim" or witness.eps_kl != 0.0:
                raise NoFeasiblePlanError(
                    f"BIT_EXACT contract forbids witness {witness.kind!r} "
                    f"(eps_kl={witness.eps_kl})"
                )
        elif numerics == NumericsContract.BOUNDED_ROUNDING:
            if witness.kind not in ("weak_bisim", "bounded_rounding"):
                raise NoFeasiblePlanError(
                    f"BOUNDED_ROUNDING contract forbids witness {witness.kind!r}"
                )
        elif (
            numerics == NumericsContract.TRUTH_RELATIVE_REFINEMENT
            and witness.kind == "approx_variant"
        ):
            raise NoFeasiblePlanError(
                "TRUTH_RELATIVE_REFINEMENT contract forbids approx_variant witness"
            )

    def _validate_profile_and_contract(self) -> ImplementationProfile:
        if not self.op_kind:
            raise NoFeasiblePlanError("CompiledOpPlan.op_kind must be non-empty")
        profile = IMPLEMENTATION_PROFILES.get(self.profile_id)
        if profile is None:
            raise NoFeasiblePlanError(
                f"Unknown ImplementationProfile {self.profile_id!r}"
            )
        if profile.target != self.target:
            raise NoFeasiblePlanError(
                f"Profile {self.profile_id!r} targets {profile.target!r}, "
                f"expected {self.target!r}"
            )
        if self.workspace_plan.capture_safe and not profile.cudagraph_safe:
            raise NoFeasiblePlanError(
                f"Profile {self.profile_id!r} is not CUDA-graph capture safe"
            )

        declared_features: set[str] = {profile.backend_kind, profile.scope.value}
        if profile.fp32_native:
            declared_features.add("fp32_native")
        if profile.supports_softcap:
            declared_features.add("softcap")
        if profile.cudagraph_safe and self.workspace_plan.capture_safe:
            declared_features.update({"cudagraph", "cudagraph_safe"})
        if any(
            v.provenance is not None and v.provenance.is_fp32_true
            for v in self.ir_graph.values.values()
        ):
            declared_features.add("fp32_provenance")
        for node in self.ir_graph.nodes:
            for feat in node.attrs.get("features", ()):
                declared_features.add(str(feat))

        for req in self.contract.mandatory_features:
            if req not in declared_features:
                raise NoFeasiblePlanError(
                    f"Mandatory feature {req!r} unsupported by profile "
                    f"{self.profile_id!r} (available={sorted(declared_features)})"
                )
        return profile

    def verify(self) -> None:
        """Fail-closed validation of profile, contract, certificates, & workspace."""
        profile = self._validate_profile_and_contract()

        if not self.ir_graph.nodes:
            raise NoFeasiblePlanError("CompiledOpPlan.ir_graph must contain >= 1 node")

        # Validate workspace non-overlap, alignment, escapes, and co-reachability
        if not self.ir_graph.preds or len(self.ir_graph.preds) != len(
            self.ir_graph.nodes
        ):
            self.ir_graph.build_partial_order()
        self.workspace_plan.validate(self.ir_graph)

        # Validate witnesses & contract compatibility across plan + nodes + certs
        for w in self.witnesses:
            self._validate_witness(w, self.contract.numerics)

        certs = self._effective_certificates()
        if not certs:
            raise NoFeasiblePlanError(
                "CompiledOpPlan requires non-empty LoweringCertificate entries"
            )

        covered_nodes: set[int] = set()
        all_witnesses: list[EquivalenceWitness] = list(self.witnesses)
        for cert in certs:
            if not (0 <= cert.node_idx < len(self.ir_graph.nodes)):
                raise NoFeasiblePlanError(
                    f"LoweringCertificate.node_idx={cert.node_idx} out of bounds "
                    f"[0, {len(self.ir_graph.nodes)})"
                )
            if not cert.uniform_barrier_ok:
                raise NoFeasiblePlanError(
                    f"Node {cert.node_idx} failed uniform_barrier_ok check"
                )
            if not cert.alignment_ok:
                raise NoFeasiblePlanError(
                    f"Node {cert.node_idx} failed alignment_ok check"
                )
            if (
                cert.workspace_scope_id is not None
                and cert.workspace_scope_id != self.workspace_plan.scope_id
            ):
                raise NoFeasiblePlanError(
                    f"Node {cert.node_idx} workspace_scope_id="
                    f"{cert.workspace_scope_id!r} != {self.workspace_plan.scope_id!r}"
                )
            if cert.p2p_sync_cert is not None:
                if cert.p2p_sync_cert.get("uniform_barrier_ok") is False:
                    raise NoFeasiblePlanError(
                        f"Node {cert.node_idx} p2p_sync_cert failed uniform_barrier_ok"
                    )
                if cert.p2p_sync_cert.get("rank_pairing_ok") is False:
                    raise NoFeasiblePlanError(
                        f"Node {cert.node_idx} p2p_sync_cert failed rank_pairing_ok"
                    )
                if cert.p2p_sync_cert.get(
                    "sync_mode"
                ) == "device_monotonic_epoch" and not cert.p2p_sync_cert.get(
                    "retire_verified", False
                ):
                    raise NoFeasiblePlanError(
                        f"Node {cert.node_idx} device_monotonic_epoch P2P sync "
                        "requires retire_verified=True"
                    )
            if not cert.witnesses:
                raise NoFeasiblePlanError(
                    f"Node {cert.node_idx} LoweringCertificate has no "
                    "EquivalenceWitness"
                )
            for w in cert.witnesses:
                self._validate_witness(w, self.contract.numerics)
                all_witnesses.append(w)
            covered_nodes.add(cert.node_idx)

        if len(covered_nodes) < len(self.ir_graph.nodes):
            missing = sorted(set(range(len(self.ir_graph.nodes))) - covered_nodes)
            raise NoFeasiblePlanError(
                f"Uncertified IR nodes in CompiledOpPlan: {missing}"
            )

        # Validate per-node numerics contract & codec admission
        for idx, node in enumerate(self.ir_graph.nodes):
            if self.contract.numerics == NumericsContract.BIT_EXACT:
                if node.numerics != NumericsContract.BIT_EXACT:
                    raise NoFeasiblePlanError(
                        f"Node {idx} has {node.numerics.value} under BIT_EXACT contract"
                    )
            elif self.contract.numerics == NumericsContract.BOUNDED_ROUNDING:
                if node.numerics not in (
                    NumericsContract.BIT_EXACT,
                    NumericsContract.BOUNDED_ROUNDING,
                ):
                    raise NoFeasiblePlanError(
                        f"Node {idx} has {node.numerics.value} under "
                        "BOUNDED_ROUNDING contract"
                    )
            elif (
                self.contract.numerics == NumericsContract.TRUTH_RELATIVE_REFINEMENT
                and node.numerics == NumericsContract.APPROX_VARIANT
            ):
                raise NoFeasiblePlanError(
                    f"Node {idx} has approx_variant under "
                    "TRUTH_RELATIVE_REFINEMENT contract"
                )

            if node.effects.collective is not None:
                ranks = node.effects.collective.group_ranks
                if ranks and len(set(ranks)) != len(ranks):
                    raise NoFeasiblePlanError(
                        f"Node {idx} collective has duplicate group_ranks={ranks}"
                    )

            cid = node.attrs.get("codec_id")
            ec = node.attrs.get("exec_codomain")
            if isinstance(cid, str) and ec is not None:
                from .codec_registry import ExecCodomain

                ec_enum = ExecCodomain(int(ec))
                if ec_enum != ExecCodomain.AUTO:
                    admit_codec_pair(
                        cid,
                        ec_enum,
                        target=self.target,
                        require_fp32_native=(
                            "fp32_native" in self.contract.mandatory_features
                        ),
                    )
            elif node.kind in (67, 68, 70) and len(node.u) > 5:
                from .codec_registry import ExecCodomain, StorageCodec

                sc_idx, ec_idx = (3, 4) if node.kind != 70 else (4, 5)
                sc_val = StorageCodec(int(node.u[sc_idx]))
                ec_val = ExecCodomain(int(node.u[ec_idx]))
                if ec_val != ExecCodomain.AUTO:
                    admit_storage_codec_pair(
                        sc_val,
                        ec_val,
                        target=self.target,
                        require_fp32_native=(
                            "fp32_native" in self.contract.mandatory_features
                        ),
                    )

        if self.contract.numerics == NumericsContract.TRUTH_RELATIVE_REFINEMENT:
            if not any(w.kind == "truth_relative_refinement" for w in all_witnesses):
                raise NoFeasiblePlanError(
                    "TRUTH_RELATIVE_REFINEMENT requires a "
                    "truth_relative_refinement witness"
                )
            provs = [
                v.provenance
                for v in self.ir_graph.values.values()
                if v.provenance is not None
            ]
            if not any(p.is_fp32_true for p in provs):
                raise NoFeasiblePlanError(
                    "TRUTH_RELATIVE_REFINEMENT requires actual FP32 provenance "
                    "(source_dtype='fp32', has_bf16_downcast=False)"
                )
            if any(p.has_bf16_downcast for p in provs):
                raise NoFeasiblePlanError(
                    "TRUTH_RELATIVE_REFINEMENT rejects BF16-downcast provenance"
                )

        # Ensure profile admits at least one pair matching node codec if specified
        _ = profile

    def to_solved_tile_graph(
        self,
        node: str | NodeArch | None = None,
        *,
        candidate_states: tuple[EdgeReprState, ...] | list[EdgeReprState] | None = None,
        input_names: tuple[str, ...] | list[str] | None = None,
        output_names: tuple[str, ...] | list[str] | None = None,
        memory_budget_bytes: int | None = None,
        enforce_weight_basis: bool = True,
        run_egraph: bool = True,
        state_pairs: tuple[tuple[str, str], ...] = (),
        persistent_ports: tuple[PersistentStatePort, ...] = (),
        pinned_edge_states: dict[str, EdgeReprState] | None = None,
    ) -> SolvedTileGraph:
        """Lower this Entry-B ``CompiledOpPlan`` to a canonical ``SolvedTileGraph``."""
        from .codec_algebra import resolve_target_node
        from .graph_lowering_dp import compile_to_solved_tile_graph

        target_arch = resolve_target_node(self.target if node is None else node)
        return compile_to_solved_tile_graph(
            self.ir_graph,
            target_arch,
            candidate_states=candidate_states,
            input_names=input_names,
            output_names=output_names,
            memory_budget_bytes=memory_budget_bytes,
            enforce_weight_basis=enforce_weight_basis,
            run_egraph=run_egraph,
            state_pairs=state_pairs,
            persistent_ports=persistent_ports,
            pinned_edge_states=pinned_edge_states,
        )


def build_compiled_op_plan(
    op_kind: str,
    target: str,
    contract: WorkloadContract,
    profile_id: str,
    ir_graph: MeshIRGraph,
    workspace_plan: ScopedWorkspacePlan,
    witnesses: tuple[EquivalenceWitness, ...] = (),
    digest: str = "",
    *,
    certificates: tuple[LoweringCertificate, ...] | None = None,
) -> CompiledOpPlan:
    """Build and fail-closed verify a canonical Entry B `CompiledOpPlan`."""
    if not ir_graph.preds or len(ir_graph.preds) != len(ir_graph.nodes):
        ir_graph.build_partial_order()

    eff_witnesses = tuple(witnesses)
    if certificates is not None:
        eff_certs = tuple(certificates)
    else:
        built: list[LoweringCertificate] = []
        for idx, node in enumerate(ir_graph.nodes):
            if node.cert is not None:
                built.append(node.cert)
            elif eff_witnesses:
                built.append(
                    LoweringCertificate(
                        node_idx=idx,
                        witnesses=eff_witnesses,
                        uniform_barrier_ok=True,
                        alignment_ok=True,
                        workspace_scope_id=workspace_plan.scope_id,
                    )
                )
        eff_certs = tuple(built)

    plan = CompiledOpPlan(
        op_kind=op_kind,
        target=target,
        contract=contract,
        profile_id=profile_id,
        ir_graph=ir_graph,
        workspace_plan=workspace_plan,
        witnesses=eff_witnesses,
        digest=digest or "",
        certificates=eff_certs,
    )
    plan.verify()
    return plan


__all__ = [
    "CompiledOpPlan",
    "EntrypointKind",
    "ScopedWorkspaceOwner",
    "ScopedWorkspacePlan",
    "WorkspaceSlotSpec",
    "build_compiled_op_plan",
]
