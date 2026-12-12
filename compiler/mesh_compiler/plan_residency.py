"""Source-scoped snapshots of the declarative inputs to physical planning."""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from enum import Enum
from functools import cache
from itertools import count
import marshal
import sys
from types import MappingProxyType

from .hardware_model import air_capability_fingerprint
from .solver_ledger import SolverLedger


_measurement_ids = count()


def measurement_snapshot(fn):
    """Assign an immutable calibration closure a process-local identity."""
    fn._mesh_measurement_id = next(_measurement_ids)
    return fn


class _DynamicOperand(Exception):
    pass


@cache
def _record_fields(cls):
    return tuple(f.name for f in fields(cls))


def _record(value):
    t = type(value)
    if value is None or t in (bool, int, float, complex, str, bytes):
        return value
    tag = (t.__module__, t.__qualname__)
    if callable(value) and hasattr(value, "_mesh_measurement_id"):
        return tag, value._mesh_measurement_id
    if isinstance(value, Enum):
        return (tag, value.name, _record(value.value))
    if t in (tuple, list, set, frozenset):
        return (tag, tuple(map(_record, value)))
    if t in (dict, MappingProxyType):
        return (tag, tuple((_record(k), _record(v)) for k, v in value.items()))
    if t is SolverLedger:
        return (tag, _record(value.items()), _record(value._remaps), _record(value._history))
    if is_dataclass(t) and not isinstance(value, type):
        return (tag, tuple(_record(getattr(value, k)) for k in _record_fields(t)))
    if t.__module__ == "torch":
        torch = sys.modules.get("torch")
        if torch is not None and t in (torch.dtype, torch.device, torch.layout, torch.memory_format):
            return tag, str(value)
    raise _DynamicOperand


def _snapshot(graph, node, weights, options):
    try:
        data = (air_capability_fingerprint(node), graph.nodes, graph.values, graph.metadata, graph.preds, graph._non_collective_preds,
                graph.solver_ledger, graph.pass_log, graph.source_program is not None, node, weights, options)
        return marshal.dumps(_record(data), 2)
    except (_DynamicOperand, RecursionError):
        return None


def _fork(plan, source):
    table = plan.page_table_plan
    table = replace(table, program_buffer_offsets={k: dict(v) for k, v in table.program_buffer_offsets.items()},
                    scratch_offsets=dict(table.scratch_offsets), persistent_offsets=dict(table.persistent_offsets), slab_offsets=dict(table.slab_offsets))
    dp = replace(plan.dp_plan, choices=dict(plan.dp_plan.choices))
    duals = plan.timing_duals_summary
    if duals is not None:
        duals = {key: dict(row) for key, row in duals.items()}
    return replace(plan, source_graph=source, timing_duals_summary=duals, edges=dict(plan.edges), scratch_offsets=dict(plan.scratch_offsets),
                   dp_plan=dp, page_table_plan=table,
                   scalar_specialization=_fork(plan.scalar_specialization, source) if plan.scalar_specialization else None)


def solve_resident(graph, node, weights, options, solve):
    key = _snapshot(graph, node, weights, options)
    if key is None:
        return solve(graph, node, weights, options)
    hit = getattr(graph, "_resident_plan", None)
    if hit is not None and hit[0] == key:
        return _fork(hit[1], graph)
    plan = solve(graph, node, weights, options)
    if plan.source_graph is graph:
        graph._resident_plan = key, _fork(plan, None)
    return plan
