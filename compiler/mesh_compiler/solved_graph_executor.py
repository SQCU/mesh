# SPDX-License-Identifier: Apache-2.0
"""Shared backend-agnostic execution substrate over ``SolvedTileGraph``."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, replace
from functools import cached_property
import math
from typing import Any, TypeVar

import torch

from .abi_schema import align_up_bytes
from .algebra import ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL, TransferOp
from .basis_gauge_types import check_tile_transfer_edge, verify_solved_sync_edges
from .codec_algebra import CodecExpr, parse_codec_expr, unwrap_codec_transforms
from .fabric_flow_ir import (
    DEFAULT_TRANSFER_CODEC, CrossingEpilogueFusion, DagExecutionSchedule, MemorySpace,
    OpConcurrencyPlan, Placement, TileTransferEdge,
)
from .graph_lowering_dp import SolvedTileGraph, SolvedTileOp, solve_dag_execution_schedule
from .numerics_ir import COLLECTIVE_ALIASES as _IR_COLLECTIVE_ALIASES
from .solver_dispatch import IndirectGridSpec, extract_indirect_grid_spec
from .solver_ledger import SCOPE_EXECUTION_BACKEND
from .tile_monoid_ir import TileMonoidProgram

ARENA_ALIGN_BYTES = 256
_EXPLICIT_INDIRECT_KEYS = frozenset({"indirect_grid_spec", "indirect_grid_edge", "indirect_edge"})
_ExecT = TypeVar("_ExecT", bound="BaseSolvedGraphExecutor")


def is_transfer_solved_op(op: SolvedTileOp) -> bool:
    if op.tile_program is None:
        raise TypeError(f"SolvedTileOp {op.op_id!r} missing required tile_program")
    return isinstance(op.tile_program.op, TransferOp)

CODOMAIN_TO_TORCH: dict[str, torch.dtype] = {
    **dict.fromkeys(("f32", "fp32"), torch.float32), **dict.fromkeys(("i32", "int32", "u32"), torch.int32),
    **dict.fromkeys(("i64", "int64"), torch.int64), **dict.fromkeys(("bf16", "bfloat16"), torch.bfloat16),
    **dict.fromkeys(("f16", "fp16", "mpp_f16"), torch.float16), **dict.fromkeys(("i16", "int16"), torch.int16), "bool": torch.bool,
    **dict.fromkeys(("i8", "int8", "int8_sym", "mpp_i8", "had_int8"), torch.int8),
    **dict.fromkeys(("u8", "uint8", "raw_u8", "zero", "i6", "int6", "had_int6", "had6_pk", "fp8", "fp8_e4m3", "mxfp8", "had_fp8", "i4", "int4", "had_int4", "fp4", "nvfp4", "nvfp4_e2m1"), torch.uint8),
}
_SUB_BYTE_PACKED_CODOMAINS: frozenset[str] = frozenset({
    "i4", "int4", "had_int4", "fp4", "nvfp4", "nvfp4_e2m1", "i6", "int6", "had_int6", "had6_pk",
})
TORCH_DTYPE_BYTES: dict[torch.dtype, int] = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2, torch.int64: 8, torch.int32: 4, torch.int16: 2, torch.int8: 1, torch.uint8: 1, torch.bool: 1}
COLLECTIVE_ALIASES: dict[str, str] = {
    **{k: v[1] for k, v in _IR_COLLECTIVE_ALIASES.items()},
    "ar": "allreduce", "ag": "allgather", "rs": "reducescatter", "a2a": "all_to_all",
    "ring_fetch": "p2p", "weight_ring_fetch": "p2p",
}
MONOID_TO_SPEC: dict[str, tuple[str, int]] = {
    **dict.fromkeys(("c0_sum", "c0_add", "sum", "add"), ("c0_sum", ALG_C0_COMM)), **dict.fromkeys(("c0_max", "max"), ("c0_max", ALG_C0_COMM)),
    **dict.fromkeys(("c0_min", "min"), ("c0_min", ALG_C0_COMM)), **dict.fromkeys(("c1_online_softmax", "online_softmax", "lse"), ("c1_online_softmax", ALG_C1_LIFTED)),
    **dict.fromkeys(("c2_affine_scan", "affine_scan"), ("c2_affine_scan", ALG_C2_INTERVAL)), **dict.fromkeys(("overwrite", "none"), ("overwrite", ALG_C0_COMM)),
}

@contextmanager
def allow_frontend(reason: str) -> Iterator[None]:
    from .eager_guard import allow_compiler_frontend
    with allow_compiler_frontend(reason): yield

def align_up(val: int, align: int = ARENA_ALIGN_BYTES) -> int: return align_up_bytes(int(val), int(align))
def ceil_div(a: int, b: int) -> int: return max(1, (int(a) + max(1, int(b)) - 1) // max(1, int(b)))

def bind_cdll_symbols(
    lib: ctypes.CDLL,
    specs: Mapping[str, tuple[Sequence[Any], Any]] | Sequence[tuple[str, Sequence[Any], Any, bool]],
) -> ctypes.CDLL:
    """Bind ``argtypes`` and ``restype`` for C FFI symbols (mapping=optional-if-missing; sequence allows required/optional)."""
    if isinstance(specs, Mapping):
        for sym, (at, rt) in specs.items():
            if hasattr(lib, sym):
                fn = getattr(lib, sym); fn.argtypes, fn.restype = list(at), rt
    else:
        for sym, at, rt, opt in specs:
            if not opt or hasattr(lib, sym):
                fn = getattr(lib, sym); fn.argtypes, fn.restype = list(at), rt
    return lib

def auto_pack_weights(solved: Any, param_tensors: Mapping[str, torch.Tensor] | None, packed_weights: Any = None) -> Any:
    """Auto-pack ``CodecExpr`` weight streams once when not pre-supplied by the caller."""
    if packed_weights is not None or not param_tensors:
        return packed_weights
    if (
        any(
            isinstance(getattr(op.tile_program, "weight_codec", None), CodecExpr)
            or isinstance(dict(getattr(op, "attrs", ()) or ()).get("weight_codec"), CodecExpr)
            for op in getattr(solved, "ops", ())
        )
        or (getattr(solved, "solver_ledger", None) is not None and bool(solved.solver_ledger.get("shared_weight_frame_variants", "graph")))
        or any(
            w not in param_tensors or (w in getattr(solved, "edges", {}) and solved.edges[w].state.is_fwht64)
            for w in getattr(solved, "weight_edges", ())
        )
    ):
        from .codec_optimizer import pack_weights_for_solved_graph
        return pack_weights_for_solved_graph(solved, param_tensors)
    return None

def torch_dtype_nbytes(dt: torch.dtype) -> int:
    if (sz := TORCH_DTYPE_BYTES.get(dt)) is not None: return sz
    with allow_frontend("executor_dtype_size"): return int(torch.empty((), dtype=dt).element_size())

def codomain_to_torch_dtype(codomain: str, *, codec_label: str = "") -> torch.dtype:
    if (dt := CODOMAIN_TO_TORCH.get(str(codomain).strip().lower()) or (CODOMAIN_TO_TORCH.get(str(codec_label).strip().lower()) if codec_label else None)) is None:
        raise ValueError(f"Unknown codomain={codomain!r} / codec_label={codec_label!r}; refusing silent dtype fallback")
    return dt

def edge_torch_dtype(state: Any) -> torch.dtype: return codomain_to_torch_dtype(str(getattr(state, "exec_codomain", "")), codec_label=str(getattr(state, "codec_label", "")))

def merge_param_tensors(param_tensors: Mapping[str, torch.Tensor] | None, packed_weights: Any, *, packed_overrides_param: bool = True) -> dict[str, torch.Tensor]:
    merged, packed = dict[str, torch.Tensor](), (getattr(packed_weights, "packed_tensors", None) if packed_weights is not None else None)
    for src in ((param_tensors, packed) if packed_overrides_param else (packed, param_tensors)):
        if isinstance(src, Mapping): merged.update(src)
    return merged

def resolve_bundle_kwargs(bundle: Any, kwargs: Mapping[str, Any], *, node_kw: str) -> dict[str, Any]:
    from .codec_algebra import resolve_target_node
    kw = {**kwargs}
    kw.setdefault("packed_weights", getattr(bundle, "packed_weights", None))
    if node_kw not in kw and getattr(bundle, "node_sku", None): kw[node_kw] = resolve_target_node(bundle.node_sku)
    return kw

def validate_solved_graph(solved: SolvedTileGraph, *, input_names: Sequence[str] | None = None, output_names: Sequence[str] | None = None) -> SolvedTileGraph:
    def _chk(names: Sequence[str], label: str) -> tuple[str, ...]:
        tup = tuple(str(nm) for nm in names)
        if miss := [nm for nm in tup if nm not in solved.edges]: raise KeyError(f"Explicit {label} not in SolvedTileGraph.edges: {miss!r}")
        return tup
    if input_names is not None: solved = replace(solved, input_edges=_chk(input_names, "input_names"))
    if output_names is not None: solved = replace(solved, output_edges=_chk(output_names, "output_names"))
    return solved

def validate_error_certificate(solved: Any, min_snr_db: float) -> None:
    if (ec := getattr(solved, "error_certificate", None)) is not None and (rel := float(getattr(ec, "rel_rmse_bound", 0.0) or 0.0)) > (cap := 10.0 ** (-float(min_snr_db) / 20.0)):
        raise ValueError(f"SolvedTileGraph error_certificate rel_rmse_bound={rel:.6g} (est_snr={-20.0 * math.log10(rel):.2f} dB) violates min_snr_db={min_snr_db:.2f} dB (max_rel_rmse={cap:.6g})")

def validate_sample_inputs(sample_inputs: Sequence[torch.Tensor], user_input_names: Sequence[str], edges: Mapping[str, Any]) -> None:
    samples = tuple(sample_inputs)
    if len(samples) != len(user_input_names):
        raise ValueError(f"sample_inputs count mismatch: expected {len(user_input_names)} ({list(user_input_names)}), got {len(samples)}")
    for nm, t in zip(user_input_names, samples):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"sample_input for {nm!r} must be a torch.Tensor, got {type(t).__name__}")
        if (e := edges.get(nm)) is not None and (exp := tuple(int(d) for d in getattr(e, "shape", ()) or ())) and tuple(int(d) for d in t.shape) != exp:
            raise ValueError(f"sample_input shape mismatch for {nm!r}: expected {exp}, got {tuple(t.shape)}")

@contextmanager
def open_execution_receipt(solved: Any, consumer_name: str, *, world_size: int = 1, acknowledge_single_rank: bool = False) -> Iterator[Any]:
    if (ledger := getattr(solved, "solver_ledger", None)) is None:
        yield None
        return
    with ledger.discharge_scope(scope=SCOPE_EXECUTION_BACKEND, consumer_name=consumer_name) as receipt:
        for key in ("fabric_topology", "dma_caps"):
            if acknowledge_single_rank and world_size == 1:
                if receipt.has(key, "graph"):
                    receipt.acknowledge(key, "graph", reason="world_size==1 single-rank execution")
            else:
                receipt.consume_optional(key, "graph")
        yield receipt

def discharge_transfer_receipt(receipt: Any, op_id: str, *, world_size: int, local_reason: str = "world_size==1 local blit") -> tuple[Any, Any]:
    if receipt is None: return None, None
    if world_size == 1:
        for k in ("crossing_transport", "collective_execution", "chained_transfer", "direct_ring_publish", "mixed_stratum_tp_plan", "stage_participant_subset", "wire_codec"):
            if receipt.has(k, op_id): receipt.acknowledge(k, op_id, reason=local_reason)
        return None, None
    cex, wc = receipt.consume("collective_execution", op_id), receipt.consume("wire_codec", op_id)
    xport = receipt.consume_optional("crossing_transport", op_id)
    dr_pub = receipt.consume_optional("direct_ring_publish", op_id)
    ch_tx = receipt.consume_optional("chained_transfer", op_id)
    sp_plan = receipt.consume_optional("mixed_stratum_tp_plan", op_id)
    sub_plan = receipt.consume_optional("stage_participant_subset", op_id)
    if cex is not None:
        # Attach all discharged solver properties via typed dataclass fields on
        # CollectiveExecutionPlan so zero discharged receipts are silently dropped.
        if hasattr(cex, "discharged_crossing_transport"):
            cex = replace(
                cex,
                discharged_crossing_transport=xport if xport is not None else cex.discharged_crossing_transport,
                discharged_direct_ring_publish=dr_pub if dr_pub is not None else cex.discharged_direct_ring_publish,
                discharged_chained_transfer=ch_tx if ch_tx is not None else cex.discharged_chained_transfer,
                discharged_mixed_stratum_tp_plan=sp_plan if sp_plan is not None else cex.discharged_mixed_stratum_tp_plan,
                discharged_stage_participant_subset=sub_plan if sub_plan is not None else cex.discharged_stage_participant_subset,
            )
    return cex, wc


def apply_discharged_transfer_plans(
    cex: Any, *, rank: int, world_size: int, total_rows: int = 0, row_bytes: int = 0,
) -> tuple[Any, frozenset[int] | None]:
    """Apply discharged `mixed_stratum_tp_plan` and `stage_participant_subset` onto `cex`.

    Maps participant node IDs explicitly via ``cex.participants`` (never assuming node_id == rank),
    preserves per-stratum subgroup collective plans & wire codecs, and returns
    ``(updated_cex, active_participant_ranks_or_None)`` so inactive ranks skip peer TX/RX cleanly.
    """
    if cex is None:
        return None, None
    sp_plan = getattr(cex, "discharged_mixed_stratum_tp_plan", None)
    sub_plan = getattr(cex, "discharged_stage_participant_subset", None)
    cex_parts = tuple(int(x) for x in (getattr(cex, "participants", None) or ()))
    node_to_rank: dict[int, int] = {nid: idx for idx, nid in enumerate(cex_parts)}

    def _resolve_participant_rank(pid: int) -> int:
        p = int(pid)
        if cex_parts:
            if p in node_to_rank:
                return node_to_rank[p]
            return -1
        return p if 0 <= p < world_size else -1

    active_ranks: frozenset[int] | None = None
    if sub_plan is not None:
        if hasattr(sub_plan, "contributors_mask") and int(getattr(sub_plan, "contributors_mask", 0) or 0) > 0:
            cmask = int(getattr(sub_plan, "contributors_mask"))
            active_ranks = frozenset(r for r in range(max(1, world_size)) if (cmask & (1 << r)) != 0)
        elif hasattr(sub_plan, "active_participants") and tuple(getattr(sub_plan, "active_participants", None) or ()):
            ap = tuple(int(x) for x in getattr(sub_plan, "active_participants"))
            mapped = tuple(_resolve_participant_rank(x) for x in ap)
            active_ranks = frozenset(r for r in mapped if 0 <= r < world_size)
        elif isinstance(sub_plan, Mapping):
            raw_r = sub_plan.get("ranks") or sub_plan.get("participants") or sub_plan.get("active_ranks")
            if raw_r is None and sub_plan:
                union_r: set[int] = set()
                for v in sub_plan.values():
                    if isinstance(v, (tuple, list, set, frozenset)):
                        union_r.update(int(x) for x in v)
                if union_r:
                    active_ranks = frozenset(union_r)
            elif isinstance(raw_r, (tuple, list, set, frozenset)):
                active_ranks = frozenset(int(x) for x in raw_r)
        elif hasattr(sub_plan, "ranks") and getattr(sub_plan, "ranks", None) is not None:
            active_ranks = frozenset(int(x) for x in getattr(sub_plan, "ranks"))
        elif isinstance(sub_plan, (tuple, list, set, frozenset)):
            active_ranks = frozenset(int(x) for x in sub_plan)

    stages = tuple(getattr(cex, "stages", ()) or ())
    if not stages or (sp_plan is None and active_ranks is None):
        return cex, active_ranks
    eff_row_b = max(1, int(row_bytes or getattr(cex, "row_bytes", 0) or 1))
    # Derive per-rank row counts / shard bytes AND subgroup collective plan from StratumPlacementPlan
    sp_row_counts: tuple[int, ...] = ()
    sp_row_offsets: tuple[int, ...] = ()
    sp_shard_bytes: tuple[int, ...] = ()
    subgroup_ranks: frozenset[int] | None = None
    subgroup_wire_codec: str | None = None
    subgroup_cex: Any = None
    stratum_leader_ranks: tuple[int, ...] = ()
    if sp_plan is not None and world_size > 0:
        asgns = tuple(getattr(sp_plan, "assignments", None) or ())
        if asgns and bool(getattr(sp_plan, "use_partitioned", True)):
            r_w = [0.0] * world_size
            leaders: list[int] = []
            for asgn in asgns:
                kw = float(max(1, int(getattr(asgn, "k_width", 1) or 1)))
                ps = tuple(int(p) for p in (getattr(asgn, "participants", None) or ()))
                resolved_rs = tuple(r for r in (_resolve_participant_rank(p) for p in ps) if 0 <= r < world_size)
                if not resolved_rs:
                    continue
                leaders.append(resolved_rs[0])
                if rank in resolved_rs:
                    subgroup_ranks = frozenset(resolved_rs)
                    wc_a = getattr(asgn, "wire_codec", None)
                    if isinstance(wc_a, str) and wc_a.strip():
                        subgroup_wire_codec = wc_a.strip().lower()
                    if getattr(asgn, "collective_plan", None) is not None:
                        subgroup_cex = getattr(asgn, "collective_plan")
                per_r = kw / float(len(resolved_rs))
                for ri in resolved_rs:
                    r_w[ri] += per_r
            stratum_leader_ranks = tuple(dict.fromkeys(leaders))
            wsum = sum(r_w)
            if total_rows > 0 and wsum > 0.0:
                cnts = [int(round(total_rows * (w / wsum))) for w in r_w]
                diff = int(total_rows) - sum(cnts)
                if diff != 0:
                    idx_max = max(range(len(cnts)), key=lambda i: cnts[i])
                    cnts[idx_max] = max(0, cnts[idx_max] + diff)
                sp_row_counts = tuple(cnts)
        elif hasattr(sp_plan, "rank_row_counts") and tuple(getattr(sp_plan, "rank_row_counts", None) or ()):
            sp_row_counts = tuple(int(c) for c in getattr(sp_plan, "rank_row_counts"))
        elif hasattr(sp_plan, "rank_fractions") and tuple(getattr(sp_plan, "rank_fractions", None) or ()) and total_rows > 0:
            fracs = tuple(max(0.0, float(f)) for f in getattr(sp_plan, "rank_fractions"))
            fsum = sum(fracs)
            if len(fracs) == world_size and fsum > 0.0:
                cnts = [int(round(total_rows * (f / fsum))) for f in fracs]
                diff = int(total_rows) - sum(cnts)
                if diff != 0:
                    idx_max = max(range(len(cnts)), key=lambda i: cnts[i])
                    cnts[idx_max] = max(0, cnts[idx_max] + diff)
                sp_row_counts = tuple(cnts)
    if not sp_row_counts and sub_plan is not None and hasattr(sub_plan, "rank_shard_counts"):
        sub_rc = tuple(int(c) for c in (getattr(sub_plan, "rank_shard_counts", None) or ()))
        if len(sub_rc) == world_size and sum(sub_rc) > 0:
            sp_row_counts = sub_rc
    if sp_row_counts and len(sp_row_counts) == world_size:
        acc = 0
        offs: list[int] = []
        for c in sp_row_counts:
            offs.append(acc)
            acc += c
        sp_row_offsets = tuple(offs)
        sp_shard_bytes = tuple(c * eff_row_b for c in sp_row_counts)

    # Effective per-rank participant set: intersect active_ranks with stratum subgroup_ranks when partitioned
    eff_stage_ranks: frozenset[int] | None = active_ranks
    if subgroup_ranks is not None:
        eff_stage_ranks = (subgroup_ranks & active_ranks) if active_ranks is not None else subgroup_ranks
    # If subgroup_cex has solved stages for this stratum, remap its local ranks -> global ranks;
    # singleton strata have no intra-stratum subgroup stage but still emit the cross-stratum leader merge.
    base_stages = stages
    remapped_sg: list[Any] | None = None
    if subgroup_cex is not None and tuple(getattr(subgroup_cex, "stages", ()) or ()):
        sg_parts = tuple(int(x) for x in (getattr(subgroup_cex, "participants", None) or ()))
        sg_local_to_global = [_resolve_participant_rank(nid) for nid in sg_parts]
        if sg_local_to_global and all(0 <= gr < world_size for gr in sg_local_to_global):
            remapped_sg = []
            for st_s in subgroup_cex.stages:
                raw_fs = tuple(getattr(st_s, "flow_slices", ()) or ())
                new_fs = tuple(
                    replace(
                        fl,
                        src_rank=sg_local_to_global[int(fl.src_rank)],
                        dst_rank=sg_local_to_global[int(fl.dst_rank)],
                        path_ranks=tuple(sg_local_to_global[int(pr)] for pr in fl.path_ranks if 0 <= int(pr) < len(sg_local_to_global)),
                    )
                    for fl in raw_fs
                    if 0 <= int(fl.src_rank) < len(sg_local_to_global) and 0 <= int(fl.dst_rank) < len(sg_local_to_global)
                )
                sg_pm = sum(1 << gr for gr in sg_local_to_global)
                remapped_sg.append(replace(
                    st_s,
                    peer_mask=sg_pm,
                    flow_slices=new_fs,
                    wire_codec=subgroup_wire_codec or st_s.wire_codec,
                    dst_is_final=(len(stratum_leader_ranks) <= 1),
                ))
    elif subgroup_ranks is not None and len(subgroup_ranks) == 1 and len(stratum_leader_ranks) > 1:
        remapped_sg = []
    if remapped_sg is not None:
        # Append cross-stratum leader merge stage identically for ALL stratum leaders (multi-rank & singleton)
        if len(stratum_leader_ranks) > 1 and rank in stratum_leader_ranks and stages:
            lead_mask = sum(1 << r for r in stratum_leader_ranks if active_ranks is None or r in active_ranks)
            lead_flows = tuple(
                fl for fl in (getattr(stages[-1], "flow_slices", ()) or ())
                if int(fl.src_rank) in stratum_leader_ranks and int(fl.dst_rank) in stratum_leader_ranks
            )
            remapped_sg.append(replace(
                stages[-1],
                stage_idx=max(1, len(stages)),
                src_stage_idx=(len(remapped_sg) - 1) if remapped_sg else -1,
                role="stratum_leader_merge",
                peer_mask=lead_mask,
                flow_slices=lead_flows,
                dst_is_final=True,
            ))
        base_stages = tuple(remapped_sg)

    new_stages = []
    changed = base_stages is not stages
    for st in base_stages:
        upd: dict[str, Any] = {}
        existing_rc = tuple(int(c) for c in (getattr(st, "rank_row_counts", None) or ()))
        if sp_row_counts and (not existing_rc or (len(set(existing_rc)) <= 1 and len(set(sp_row_counts)) > 1)):
            upd["rank_row_counts"] = sp_row_counts
            upd["rank_row_offsets"] = sp_row_offsets
            existing_sb = tuple(int(b) for b in (getattr(st, "rank_shard_bytes", None) or ()))
            if not existing_sb or (len(set(existing_sb)) <= 1 and len(set(sp_shard_bytes)) > 1):
                upd["rank_shard_bytes"] = sp_shard_bytes
        if subgroup_wire_codec and getattr(st, "role", "") != "stratum_leader_merge" and getattr(st, "wire_codec", "") != subgroup_wire_codec:
            upd["wire_codec"] = subgroup_wire_codec
        filter_ranks = active_ranks if getattr(st, "role", "") == "stratum_leader_merge" else eff_stage_ranks
        if filter_ranks is not None:
            raw_flows = tuple(getattr(st, "flow_slices", ()) or ())
            if raw_flows:
                filt_flows = tuple(
                    fl for fl in raw_flows
                    if int(getattr(fl, "src_rank", -1)) in filter_ranks and int(getattr(fl, "dst_rank", -1)) in filter_ranks
                )
                if len(filt_flows) != len(raw_flows):
                    upd["flow_slices"] = filt_flows
            pm = int(getattr(st, "peer_mask", 0) or 0)
            active_mask = sum(1 << r for r in filter_ranks if 0 <= r < 64)
            if pm and (pm & ~active_mask):
                upd["peer_mask"] = pm & active_mask
        if upd:
            changed = True
            new_stages.append(replace(st, **upd))
        else:
            new_stages.append(st)
    if not changed:
        return cex, active_ranks
    upd_cex_kw: dict[str, Any] = {"stages": tuple(new_stages)}
    if subgroup_wire_codec and len(stratum_leader_ranks) <= 1:
        upd_cex_kw["wire_codec"] = subgroup_wire_codec
    if sp_row_counts:
        upd_cex_kw["rank_row_counts"] = sp_row_counts
    return replace(cex, **upd_cex_kw), active_ranks


def inject_outer_fission_metadata(solved: SolvedTileGraph) -> SolvedTileGraph:
    """Propagate solved `OuterAxisFissionPlan` (`stage_transfer_ids`, `epoch_bounds`) AND consumer
    transfer `quotient_plan` / `direct_ring_publish` metadata directly onto producer/consumer
    `TileMonoidProgram.metadata`.

    Ensures outer-axis cache-bounded fission epochs (translated into exact tile-space
    `fission_m_bounds`), consumer release quotients (`quotient_gm`, `quotient_gn`), and fused
    group-publish doorbells actually drive emitted AIR/CUDA `invert_sigma` traversals.
    """
    sched = getattr(solved, "execution_schedule", None)
    fp = getattr(sched, "fission_plan", None) if sched is not None else None
    ledger = getattr(solved, "solver_ledger", None)
    if fp is None and ledger is not None:
        fp = ledger.get("outer_fission_plan", "graph")

    # Map edge -> producer op_id and op_id -> consumer op_ids
    edge_prod: dict[str, str] = {}
    for op in solved.ops:
        for oe in op.out_edges:
            edge_prod[oe] = op.op_id

    # 1. Determine exact fission target ops from fp.stage_transfer_ids (producers + consumers of those transfers)
    fission_enabled = fp is not None and bool(getattr(fp, "enabled", False))
    n_ep = max(1, int(getattr(fp, "fission_factor", None) or getattr(fp, "num_chunks", 1) or 1)) if fission_enabled else 1
    raw_eb_attr = getattr(fp, "epoch_bounds", None) if fission_enabled else None
    raw_row_bounds: tuple[tuple[int, int], ...] = (
        tuple((int(b[0]), int(b[1])) for b in raw_eb_attr if len(b) >= 2)
        if raw_eb_attr else ()
    )
    if fission_enabled and not raw_row_bounds and n_ep > 1 and tuple(getattr(fp, "slice_extents", None) or ()):
        cur_e = 0
        bnds_tmp: list[tuple[int, int]] = []
        for sz_e in getattr(fp, "slice_extents"):
            bnds_tmp.append((cur_e, cur_e + int(sz_e)))
            cur_e += int(sz_e)
        raw_row_bounds = tuple(bnds_tmp)
    fission_outer_ext = int(getattr(fp, "outer_extent", 0) or 0) if fission_enabled else 0
    stage_tx_raw = getattr(fp, "stage_transfer_ids", None) if fission_enabled else None
    stage_tx_ids = frozenset(str(tid) for tid in stage_tx_raw) if stage_tx_raw else frozenset()
    fission_targets: set[str] = set()
    if fission_enabled and (n_ep > 1 or raw_row_bounds):
        if stage_tx_ids:
            tx_out_edges: set[str] = set()
            for op in solved.ops:
                if op.op_id in stage_tx_ids:
                    fission_targets.add(op.op_id)
                    tx_out_edges.update(op.out_edges)
                    for ie in op.in_edges:
                        if ie in edge_prod:
                            fission_targets.add(edge_prod[ie])
                    if ledger is not None and isinstance(dr_pid := ledger.get("direct_ring_publish", op.op_id), str):
                        fission_targets.add(dr_pid)
            for op in solved.ops:
                if any(ie in tx_out_edges for ie in op.in_edges):
                    fission_targets.add(op.op_id)
        else:
            # When no stage_transfer_ids are specified, match only ops sharing fp.outer_extent
            for op in solved.ops:
                if op.tile_program is not None and (fission_outer_ext <= 0 or int(op.tile_program.m) == fission_outer_ext):
                    fission_targets.add(op.op_id)

    # 2. Propagate transfer quotient_plan (gm, gn) & direct_ring_publish doorbell flag to producer ops
    prod_quotient_meta: dict[str, dict[str, Any]] = {}
    if ledger is not None:
        for op in solved.ops:
            if not is_transfer_solved_op(op):
                continue
            cex = ledger.get("collective_execution", op.op_id)
            qp = getattr(cex, "quotient_plan", None) if cex is not None else None
            cex_sts = getattr(cex, "stages", None) if cex is not None else None
            if qp is None and cex_sts:
                qp = getattr(cex_sts[0], "quotient_plan", None)
            dr_pid = ledger.get("direct_ring_publish", op.op_id)
            prod_id: str | None = dr_pid if isinstance(dr_pid, str) else None
            if prod_id is None and op.in_edges:
                prod_id = edge_prod.get(op.in_edges[0])
            if prod_id is not None and qp is not None:
                pm = prod_quotient_meta.setdefault(prod_id, {})
                pm["quotient_gm"] = max(1, int(getattr(qp, "gm", 1) or 1))
                pm["quotient_gn"] = max(1, int(getattr(qp, "gn", 1) or 1))
                pm["quotient_total_groups"] = max(1, int(getattr(qp, "total_groups", 1) or 1))
                pm["quotient_axis_mode"] = str(getattr(qp, "axis_mode", "row"))
                rag_exts = tuple(int(e) for e in (getattr(qp, "ragged_group_extents", ()) or ()) if int(e) > 0)
                if rag_exts:
                    pm["quotient_ragged_extents"] = rag_exts
                if isinstance(dr_pid, str) and dr_pid == prod_id and int(getattr(qp, "total_groups", 1) or 1) > 1:
                    pm["emit_group_publish_doorbell"] = True

    if not fission_targets and not prod_quotient_meta:
        return solved

    def _rows_to_tile_bounds(row_bnds: tuple[tuple[int, int], ...], bm: int, m_tiles: int) -> tuple[tuple[int, int], ...]:
        if not row_bnds:
            return ()
        eff_bm = max(1, int(bm))
        mt = max(1, int(m_tiles))
        # If bounds are already in tile space (last hi == mt and mt < raw extent), preserve directly
        if row_bnds[-1][1] == mt:
            return tuple((max(0, lo), min(mt, hi)) for lo, hi in row_bnds if hi > lo)
        out_tb: list[tuple[int, int]] = []
        prev_hi = 0
        for idx, (rlo, rhi) in enumerate(row_bnds):
            t_lo = prev_hi
            t_hi = mt if (idx + 1 == len(row_bnds)) else min(mt, max(t_lo + 1, (int(rhi) + eff_bm - 1) // eff_bm))
            if t_hi > t_lo:
                out_tb.append((t_lo, t_hi))
                prev_hi = t_hi
        if prev_hi < mt and out_tb:
            out_tb[-1] = (out_tb[-1][0], mt)
        return tuple(out_tb)

    def _ragged_extents_to_tile_extents(rag_exts: tuple[int, ...], bm: int, m_rows: int, m_tiles: int) -> tuple[int, ...]:
        if not rag_exts:
            return ()
        mt = max(1, int(m_tiles))
        if sum(rag_exts) == mt:
            return rag_exts
        eff_bm = max(1, int(bm))
        if sum(rag_exts) == int(m_rows):
            if all((e % eff_bm) == 0 and (e // eff_bm) > 0 for e in rag_exts) and sum(e // eff_bm for e in rag_exts) == mt:
                return tuple(e // eff_bm for e in rag_exts)
            acc_r = 0
            prev_t = 0
            out_te: list[int] = []
            for idx, re_i in enumerate(rag_exts):
                acc_r += re_i
                t_hi = mt if (idx + 1 == len(rag_exts)) else min(mt, max(prev_t + 1, (acc_r + eff_bm - 1) // eff_bm))
                if t_hi > prev_t:
                    out_te.append(t_hi - prev_t)
                    prev_t = t_hi
            if prev_t < mt and out_te:
                out_te[-1] += mt - prev_t
            return tuple(out_te)
        return ()

    changed = False
    new_ops: list[SolvedTileOp] = []
    for op in solved.ops:
        if op.tile_program is None:
            new_ops.append(op)
            continue
        md = dict(op.tile_program.metadata)
        op_changed = False
        bm_op = max(1, int(getattr(op.plan, "bm", 0) or getattr(op.plan, "tile_m", 0) or getattr(op.tile_program, "tile_m", 0) or 64))
        m_rows_op = max(1, int(op.tile_program.m))
        mt_op = max(1, (m_rows_op + bm_op - 1) // bm_op)
        if op.op_id in fission_targets:
            tile_bnds = _rows_to_tile_bounds(raw_row_bounds, bm_op, mt_op)
            eff_n_ep = len(tile_bnds) if tile_bnds else n_ep
            if eff_n_ep >= 2:
                if int(md.get("fission_epochs", 1) or 1) != eff_n_ep:
                    md["fission_epochs"] = eff_n_ep
                    op_changed = True
                if raw_row_bounds and tuple(md.get("fission_row_bounds", ()) or ()) != raw_row_bounds:
                    md["fission_row_bounds"] = raw_row_bounds
                    op_changed = True
                if tile_bnds and tuple(md.get("fission_m_bounds", ()) or ()) != tile_bnds:
                    md["fission_m_bounds"] = tile_bnds
                    op_changed = True
        if op.op_id in prod_quotient_meta:
            pm_op = dict(prod_quotient_meta[op.op_id])
            raw_rag = tuple(int(e) for e in (pm_op.pop("quotient_ragged_extents", ()) or ()) if int(e) > 0)
            if raw_rag:
                rag_tile_exts = _ragged_extents_to_tile_extents(raw_rag, bm_op, m_rows_op, mt_op)
                if rag_tile_exts:
                    pm_op["quotient_m_extents"] = rag_tile_exts
                    pm_op["quotient_gm"] = len(rag_tile_exts)
            for k_q, v_q in pm_op.items():
                if md.get(k_q) != v_q:
                    md[k_q] = v_q
                    op_changed = True
        if op_changed:
            new_ops.append(replace(op, tile_program=replace(op.tile_program, metadata=tuple(md.items()))))
            changed = True
        else:
            new_ops.append(op)
    return replace(solved, ops=tuple(new_ops)) if changed else solved

def resolve_op_prog(op: SolvedTileOp) -> TileMonoidProgram:
    if (prog := op.tile_program) is None: raise ValueError(f"SolvedTileOp {op.op_id!r} missing pre-lifted TileMonoidProgram")
    if not op.fused_epilogue_ops: return prog
    raw = dict(prog.metadata).get("epilogue_op_kinds")
    existing: Sequence[Any] = raw if isinstance(raw, (tuple, list)) else ((raw,) if raw else ())
    seen: set[str] = set()
    merged = [item for item in (*existing, *op.fused_epilogue_ops) if (norm := str(getattr(item, "expr_kind", item) or "").strip().lower()) and norm not in seen and not seen.add(norm)]  # type: ignore[func-returns-value]
    return replace(prog, metadata=tuple((k, v) for k, v in prog.metadata if k != "epilogue_op_kinds") + (("epilogue_op_kinds", tuple(merged)),))

def resolve_edge_bytes(name: str, edges: Mapping[str, Any], param_tensors: Mapping[str, torch.Tensor] | None = None, *, packed_weights: Any = None, min_bytes: int = 16, default_bytes: int = ARENA_ALIGN_BYTES, prefer_param_bytes: bool = False) -> int:
    t, e = (param_tensors.get(name) if param_tensors else None), edges.get(name)
    eb = int(getattr(e, "nbytes", getattr(e, "num_elems", 1) * 2)) if e is not None else 0
    if t is not None:
        tb, entries = int(t.numel() * t.element_size()), (getattr(packed_weights, "entries", None) if packed_weights is not None else None)
        return max(min_bytes, tb) if (prefer_param_bytes or (isinstance(entries, Mapping) and name in entries and bool(getattr(entries[name], "stream_offsets", ())))) else max(min_bytes, eb, tb)
    return default_bytes if e is None else max(min_bytes, eb)

def resolve_op_io_edges(op: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return tuple(str(e) for e in (getattr(op, "in_edges", ()) or ())), tuple(str(e) for e in (getattr(op, "out_edges", ()) or ()))

def resolve_weight_stream_map(op: Any, packed_weights: Any) -> tuple[str | None, dict[str, tuple[int, int]]]:
    in_e, _ = resolve_op_io_edges(op)
    if packed_weights is None or len(in_e) < 2: return None, {}
    weight = dict(getattr(op, "attrs", ()) or ()).get("permutation_weight_edge", in_e[1])
    pw = getattr(packed_weights, "entries", {}).get(weight)
    return weight, {str(nm): (int(off), int(sz)) for nm, off, sz in (getattr(pw, "stream_offsets", ()) or ())}

def resolve_indirect_grid_binding(op: Any, prog: Any = None) -> tuple[IndirectGridSpec | None, bool]:
    attrs, eff_prog = getattr(op, "attrs", None), (prog if prog is not None else getattr(op, "tile_program", None))
    keys = {str(k) for k, _ in (attrs or ())} | ({str(k) for k, _ in (eff_prog.metadata or ())} if eff_prog is not None else set())
    return extract_indirect_grid_spec(attrs, eff_prog), bool(keys & _EXPLICIT_INDIRECT_KEYS)

def extract_transfer_edge(op: Any) -> Any:
    attrs, orig_attrs, tp = dict(getattr(op, "attrs", ()) or ()), getattr(getattr(op, "orig_ir_node", None), "attrs", None), getattr(op, "tile_program", None)
    oa, tp_meta = (orig_attrs if isinstance(orig_attrs, Mapping) else {}), (dict(getattr(tp, "metadata", ()) or ()) if tp is not None else {})
    if (te := attrs.get("transfer_edge") or oa.get("transfer_edge") or tp_meta.get("transfer_edge")) is not None: return te
    if tp is None or str(getattr(op, "op_kind", "")).strip().lower() != "transfer": return None
    fs = getattr(tp, "fabric_schedule", None)
    return (fs.edges[0] if (fs is not None and getattr(fs, "edges", None)) else None) or getattr(tp, "collective_spec", None) or attrs.get("collective_kind") or oa.get("collective_kind") or tp_meta.get("collective_kind")

def resolve_transfer_rows_cols(op: Any, solved: Any, tx: Any = None) -> tuple[int, int]:
    rows, cols = (int(getattr(tx, "num_rows", getattr(tx, "rows", 0)) or 0), int(getattr(tx, "row_elems", getattr(tx, "cols", 0)) or 0)) if tx is not None else (0, 0)
    if rows > 0 and cols > 0: return rows, cols
    in_e, out_e = resolve_op_io_edges(op)
    edges = getattr(solved, "edges", None) or {}
    se = edges.get(in_e[0]) if in_e else (edges.get(out_e[0]) if out_e else None)
    sh = tuple(int(d) for d in getattr(se, "shape", ()) or ()) if se is not None else ()
    if len(sh) >= 2: return rows or max(1, math.prod(sh[:-1])), cols or max(1, sh[-1])
    if se is not None: return rows or 1, cols or max(1, sh[0] if sh else int(getattr(se, "num_elems", 1)))
    tp = getattr(op, "tile_program", None)
    return rows or max(1, int(getattr(tp, "m", 1))), cols or max(1, int(getattr(tp, "n", 1)))

def extract_transfer_spec(op: SolvedTileOp, solved: SolvedTileGraph, *, rank: int = 0, world_size: int = 1) -> tuple[str, str, CodecExpr, TileTransferEdge]:
    orig = op.orig_ir_node
    merged = {**(dict(op.tile_program.metadata) if op.tile_program else {}), **(dict(orig.attrs) if (orig is not None and isinstance(getattr(orig, "attrs", None), Mapping)) else {}), **dict(op.attrs)}
    raw_te = merged.get("transfer_edge")
    raw_ck = merged.get("collective_kind") or (merged.get("collective") if isinstance(merged.get("collective"), str) else None) or (raw_te if isinstance(raw_te, str) else None)
    if raw_ck and str(raw_ck).strip():
        if (ckind := COLLECTIVE_ALIASES.get(str(raw_ck).strip().lower())) is None:
            raise ValueError(f"Unknown collective kind {raw_ck!r} for {op.op_id!r}")
    else:
        ckind = "allreduce"
    raw_m = merged.get("monoid_kind", merged.get("monoid")) or (getattr(op.tile_program.fold.monoid, "combine_kind", None) if op.tile_program else None)
    raw_m = getattr(raw_m, "value", raw_m) if raw_m is not None else None
    if raw_m and str(raw_m).strip():
        if (mspec := MONOID_TO_SPEC.get(str(raw_m).strip().lower())) is None:
            raise ValueError(f"Unknown transfer monoid {raw_m!r} for {op.op_id!r}")
        mkind, alg_cls = mspec
    else:
        mkind, alg_cls = ("c0_sum", ALG_C0_COMM) if ckind in ("allreduce", "reducescatter") else ("overwrite", ALG_C0_COMM)
    if isinstance(merged.get("alg_class"), int) and not isinstance(merged.get("alg_class"), bool):
        alg_cls = int(merged["alg_class"])
    solved_wc = solved.solver_ledger.get("wire_codec", op.op_id) if getattr(solved, "solver_ledger", None) is not None else None
    wc_expr, raw_wc = merged.get("wire_codec_expr", merged.get("codec_expr")), (solved_wc if solved_wc is not None else merged.get("wire_codec"))
    cexpr: CodecExpr = (
        parse_codec_expr(raw_wc)
        if isinstance(raw_wc, str) and raw_wc.strip()
        else (wc_expr if isinstance(wc_expr, CodecExpr) else (raw_wc if isinstance(raw_wc, CodecExpr) else DEFAULT_TRANSFER_CODEC))
    )
    src_fw, dst_fw = bool(op.in_state.is_fwht64 or merged.get("src_fwht64", False)), bool(op.out_state.is_fwht64 or merged.get("dst_fwht64", False))
    is_ortho = any(b.is_hadamard for b in unwrap_codec_transforms(cexpr).ortho_bases)
    hom, (n_rows, row_e) = (is_ortho and mkind in ("overwrite", "c0_sum", "c1_online_softmax", "c2_affine_scan")), resolve_transfer_rows_cols(op, solved)
    edge = raw_te if isinstance(raw_te, TileTransferEdge) else TileTransferEdge(edge_id=f"{op.op_id}_{ckind}_r{rank}_w{world_size}", src=Placement(node_id=rank, device_id=0, space=MemorySpace.UNIFIED), dst=Placement(node_id=(rank + 1) % world_size if world_size > 1 else rank, device_id=0, space=MemorySpace.UNIFIED), num_rows=n_rows, row_elems=row_e, codec=cexpr, monoid_kind=mkind, alg_class=alg_cls, src_basis="had64" if src_fw else "identity", dst_basis="had64" if dst_fw else "identity", skip_encode_fwht=src_fw and hom, skip_decode_fwht=dst_fw and hom)
    check_tile_transfer_edge(edge)
    return ckind, mkind, cexpr, edge

@dataclass(frozen=True)
class TransferPlanLookup:
    fused_producer_map: dict[str, str]
    chained_transfer_map: dict[str, str]
    chain_pub_ops: frozenset[str]

def build_transfer_plan_lookup(solved: SolvedTileGraph, *, world_size: int = 1, rank: int = 0) -> TransferPlanLookup:
    del rank
    fused_prod, chained = dict[str, str](), dict[str, str]()
    if world_size <= 1:
        return TransferPlanLookup(fused_prod, chained, frozenset())
    out_set, ops_by_id = set(solved.output_edges), {op.op_id: op for op in solved.ops}
    for op in solved.ops:
        if not is_transfer_solved_op(op): continue
        if isinstance(pid := solved.solver_ledger.get("direct_ring_publish", op.op_id), str) and pid in ops_by_id:
            pop = ops_by_id[pid]
            if pop.out_edges and pop.out_edges[0] not in out_set and pop.tile_program is not None:
                fused_prod[op.op_id] = pid
        if isinstance(cid := solved.solver_ledger.get("chained_transfer", op.op_id), str) and cid in ops_by_id:
            chained[op.op_id] = cid
    return TransferPlanLookup(fused_prod, chained, frozenset(chained.values()))


def resolve_compiled_schedule(solved: SolvedTileGraph, receipt: Any = None, *, node_arch: Any = None, world_size: int = 1) -> DagExecutionSchedule:
    if receipt is not None:
        fission_p = receipt.consume("outer_fission_plan", "graph") if receipt.has("outer_fission_plan", "graph") else None
        lower_p = receipt.consume("execution_lowering_plan", "graph") if receipt.has("execution_lowering_plan", "graph") else None
        if receipt.has("dag_execution_schedule", "graph"):
            sched = receipt.consume("dag_execution_schedule", "graph")
            if isinstance(sched, DagExecutionSchedule):
                # Reconcile discharged fission & lowering plans fail-closed: conflicting plans raise
                if fission_p is not None and sched.fission_plan is not None and fission_p != sched.fission_plan:
                    raise ValueError(
                        f"Conflicting discharged outer_fission_plan vs execution_schedule.fission_plan: "
                        f"{fission_p!r} != {sched.fission_plan!r}"
                    )
                if lower_p is not None and sched.lowering_plan is not None and lower_p != sched.lowering_plan:
                    raise ValueError(
                        f"Conflicting discharged execution_lowering_plan vs execution_schedule.lowering_plan: "
                        f"{lower_p!r} != {sched.lowering_plan!r}"
                    )
                upd_f = fission_p if (fission_p is not None and sched.fission_plan is None) else sched.fission_plan
                upd_l = lower_p if (lower_p is not None and sched.lowering_plan is None) else sched.lowering_plan
                if upd_f is not sched.fission_plan or upd_l is not sched.lowering_plan:
                    return replace(sched, fission_plan=upd_f, lowering_plan=upd_l)
                return sched
        if solved.ops:
            raise ValueError("SolvedTileGraph missing required SolverLedger property ('dag_execution_schedule', 'graph')")
    if isinstance(sched := getattr(solved, "execution_schedule", None), DagExecutionSchedule):
        return sched
    if not solved.ops:
        return DagExecutionSchedule({}, {}, {}, 0, None, 0.0)
    raise ValueError("SolvedTileGraph missing compiled execution_schedule; compile via compile_to_solved_tile_graph")

@dataclass(frozen=True)
class OutputEdgeLayout:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int

@dataclass(frozen=True)
class GraphMemoryLayout:
    program_id: str | None
    prog_offsets: dict[str, int]
    persistent_offsets: dict[str, int]
    slab_offsets: dict[str, int]
    total_bytes: int
    ports: tuple[Any, ...]
    port_sizes: dict[str, int]
    writeback_pairs: tuple[tuple[str, str, int], ...]
    user_input_names: tuple[str, ...]
    output_layouts: tuple[OutputEdgeLayout, ...]
    scratch_spec_by_id: dict[str, Any]
    scratch_by_step: dict[int, dict[str, str]]

    def resolve_scratch_id(self, op: Any, purpose: str, *, step_idx: int | None = None) -> str | None:
        for sid in getattr(op, "scratch_ids", ()) or ():
            if ((sp := self.scratch_spec_by_id.get(str(sid))) is not None and str(sp.purpose) == purpose) or str(sid).endswith(f"_{purpose}"): return str(sid)
        if step_idx is not None and purpose in self.scratch_by_step.get(step_idx, {}): return self.scratch_by_step[step_idx][purpose]
        return can if (can := f"__scratch_{getattr(op, 'op_id', '')}_{purpose}") in self.scratch_spec_by_id else None

    def resolve_persistent_port_offset(self, port: Any) -> int:
        pid = str(port.port_id)
        off = self.persistent_offsets.get(pid, self.prog_offsets.get(port.in_edge, self.prog_offsets.get(port.out_edge, -1)))
        if off < 0:
            raise KeyError(f"Persistent state port {pid!r} (in={port.in_edge!r}, out={port.out_edge!r}) missing from page_table_plan.persistent_offsets; refusing to collapse to offset 0")
        return int(off)

def prepare_graph_memory_layout(solved: Any, *, param_tensors: Mapping[str, torch.Tensor], packed_weights: Any = None, page_table_plan: Any = None, program_id: str | None = None, min_edge_bytes: int = 16, prefer_param_bytes: bool = False, missing_codomain_exc: type[Exception] = ValueError) -> GraphMemoryLayout:
    edges: Mapping[str, Any] = getattr(solved, "edges", None) or {}
    ports, eff_pid = tuple(getattr(solved, "persistent_state_ports", ()) or ()), program_id
    eff_pt = page_table_plan if page_table_plan is not None else getattr(solved, "page_table_plan", None)
    if eff_pt is None:
        raise ValueError("SolvedTileGraph missing global page_table_plan (private arenas are prohibited)")
    coop_pt = getattr(eff_pt, "page_table", eff_pt)
    prog_off, pers_off, slab_off = dict[str, int](), dict[str, int](), dict[str, int]()
    if isinstance(raw_pbo := getattr(coop_pt, "program_buffer_offsets", None), Mapping) and raw_pbo:
        pids = tuple(getattr(coop_pt, "program_ids", None) or tuple(raw_pbo.keys()))
        if eff_pid is None:
            if len(pids) != 1: raise ValueError(f"program_id required for multi-program page_table_plan (program_ids={pids!r})")
            eff_pid = str(pids[0])
        if eff_pid not in raw_pbo: raise KeyError(f"program_id {eff_pid!r} not found in page_table_plan.program_buffer_offsets (available: {sorted(raw_pbo.keys())!r})")
        prog_off.update({str(k): int(v) for k, v in raw_pbo[eff_pid].items()})
    if isinstance(raw_pers := getattr(coop_pt, "persistent_offsets", None), Mapping): pers_off.update({str(k): int(v) for k, v in raw_pers.items()})
    if isinstance(raw_slabs := (getattr(eff_pt, "slab_offsets", None) or getattr(coop_pt, "slab_offsets", None)), Mapping):
        slab_off.update({str(k): int(v) for k, v in raw_slabs.items()})
        for k, v in slab_off.items(): prog_off.setdefault(k, v)
    total_bytes = int(getattr(eff_pt, "total_page_table_bytes", 0) or getattr(coop_pt, "total_page_table_bytes", 0))
    eb = lambda nm: resolve_edge_bytes(nm, edges, param_tensors, packed_weights=packed_weights, min_bytes=min_edge_bytes, prefer_param_bytes=prefer_param_bytes)  # noqa: E731
    port_sizes, wb_pairs = dict[str, int](), list[tuple[str, str, int]]()
    for p in ports:
        pid, in_e, out_e = str(p.port_id), edges.get(p.in_edge), edges.get(p.out_edge)
        in_b, out_b = (eb(p.in_edge) if in_e is not None else 0), (eb(p.out_edge) if out_e is not None else 0)
        port_sizes[pid] = max(int(getattr(p, "size_bytes", 0)), in_b, out_b, ARENA_ALIGN_BYTES)
        if in_e is not None and out_e is not None and p.in_edge != p.out_edge:
            wb_pairs.append((str(p.out_edge), str(p.in_edge), min(int(getattr(in_e, "nbytes", in_b)), int(getattr(out_e, "nbytes", out_b)))))
    port_ins = {str(p.in_edge) for p in ports}
    user_inputs = tuple(str(nm) for nm in (getattr(solved, "input_edges", ()) or ()) if nm not in param_tensors and str(nm) not in port_ins)
    out_layouts: list[OutputEdgeLayout] = []
    for nm in (getattr(solved, "output_edges", ()) or ()):
        e = edges.get(nm)
        if (st := getattr(e, "state", None) if e is not None else None) is None or not getattr(st, "exec_codomain", None):
            raise missing_codomain_exc(f"Output edge {nm!r} missing solved PhysicalEdgeRepr.exec_codomain")
        dt = edge_torch_dtype(st)
        e_nb = eb(str(nm))
        raw_sh = tuple(int(d) for d in getattr(e, "shape", ()) or ()) if e is not None else ()
        cod_l = str(getattr(st, "exec_codomain", "")).strip().lower()
        lbl_l = str(getattr(st, "codec_label", "")).strip().lower()
        if dt == torch.uint8 and (cod_l in _SUB_BYTE_PACKED_CODOMAINS or lbl_l in _SUB_BYTE_PACKED_CODOMAINS):
            out_sh: tuple[int, ...] = (int(e_nb),)
        else:
            out_sh = raw_sh
            req_nb = (math.prod(out_sh) if out_sh else 1) * torch_dtype_nbytes(dt)
            if req_nb > int(e_nb):
                raise ValueError(
                    f"Output edge {nm!r} shape={out_sh} dtype={dt} requires {req_nb} bytes "
                    f"but solved edge nbytes={e_nb} (codomain={cod_l!r})"
                )
        out_layouts.append(OutputEdgeLayout(str(nm), out_sh, dt, e_nb))
    sc_by_id, sc_by_step = dict[str, Any](), dict[int, dict[str, str]]()
    for sp in getattr(solved, "scratch_specs", ()) or ():
        sc_by_id[str(sp.scratch_id)] = sp
        sc_by_step.setdefault(int(sp.op_step), {})[str(sp.purpose)] = str(sp.scratch_id)
    return GraphMemoryLayout(eff_pid, prog_off, pers_off, slab_off, total_bytes, ports, port_sizes, tuple(wb_pairs), user_inputs, tuple(out_layouts), sc_by_id, sc_by_step)

class BaseSolvedGraphExecutor:
    """Shared validation and factory helpers for flat ``SolvedTileGraph`` executors."""
    _bundle_node_kw: str = "node_arch"
    def _bind_waterfilling(self, receipt):
        self._online_problem = receipt.consume_optional("activation_waterfilling", "graph") if receipt is not None else None
        self._online_table = receipt.consume_optional("activation_breakpoint_table", "graph") if receipt is not None else None

    @cached_property
    def activation_breakpoint_table(self):
        if self._online_table is not None:
            return self._online_table
        if self._online_problem is not None:
            return self._online_problem.solve()
        from .graph_lowering_dp import ActivationWaterfilling
        return ActivationWaterfilling.standalone(self.solved_tile_graph, self.node_arch).solve()

    @cached_property
    def waterfilling_table_bytes(self):
        from .codec_micro_ir import pack_waterfilling_breakpoint_table
        table = self.activation_breakpoint_table
        return pack_waterfilling_breakpoint_table(table) if table is not None else b""

    @staticmethod
    def _validate_rank_world(rank: int, world_size: int) -> tuple[int, int]:
        eff_ws, eff_rank = int(world_size), int(rank)
        if eff_ws < 1 or not (0 <= eff_rank < eff_ws): raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        return eff_ws, eff_rank
    @staticmethod
    def _resolve_node_arch(graph_or_solved: Any, node_arch: Any, *, label: str) -> Any:
        if node_arch is not None:
            return node_arch
        if isinstance(sku := getattr(graph_or_solved, "node_sku", None), str) and sku.strip():
            from .hardware_model import get_node_arch
            return get_node_arch(sku.strip())
        raise ValueError(f"{label} requires an explicit node_arch operand (or SolvedTileGraph.node_sku)")
    @classmethod
    def from_solved_tile_graph(cls: type[_ExecT], solved: Any, **kwargs: Any) -> _ExecT: return cls(solved, **kwargs)  # type: ignore[call-arg]
    @classmethod
    def from_whole_model_bundle(cls: type[_ExecT], bundle: Any, **kwargs: Any) -> _ExecT: return cls(bundle.solved_graph, **resolve_bundle_kwargs(bundle, kwargs, node_kw=cls._bundle_node_kw))  # type: ignore[call-arg]

__all__ = [
    "ARENA_ALIGN_BYTES", "BaseSolvedGraphExecutor", "CODOMAIN_TO_TORCH", "COLLECTIVE_ALIASES", "GraphMemoryLayout", "MONOID_TO_SPEC",
    "OutputEdgeLayout", "SCOPE_EXECUTION_BACKEND", "TORCH_DTYPE_BYTES", "TransferPlanLookup",
    "align_up", "allow_frontend", "auto_pack_weights", "bind_cdll_symbols", "build_transfer_plan_lookup", "ceil_div", "check_tile_transfer_edge", "codomain_to_torch_dtype",
    "discharge_transfer_receipt", "edge_torch_dtype", "extract_transfer_edge", "extract_transfer_spec", "is_transfer_solved_op", "merge_param_tensors",
    "open_execution_receipt", "prepare_graph_memory_layout", "resolve_bundle_kwargs", "resolve_compiled_schedule",
    "resolve_edge_bytes", "resolve_indirect_grid_binding",
    "resolve_op_io_edges", "resolve_op_prog", "resolve_transfer_rows_cols", "resolve_weight_stream_map", "torch_dtype_nbytes",
    "validate_error_certificate", "validate_sample_inputs", "validate_solved_graph", "verify_solved_sync_edges",
]
