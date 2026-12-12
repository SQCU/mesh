"""Higher-order conservation and linear-discharge ledger for compiler solver properties.

Every upstream solver decision (tile plan, crossing transport plan, collective execution plan,
multipath routing, wire codec / edge representation, fabric topology, DMA capabilities,
timing duals, acyclic phase schedule, error certificate, or any future axis) is recorded as an
immutable ``SolverProperty`` inside a sealed ``SolverLedger`` carried by every IR container
(``CodedIR -> MeshIRGraph -> SolvedTileGraph -> LoweredSolvedGraph -> Backend``).

Two domain-agnostic structural laws make silent property loss or silent backend ignoring
impossible by construction:

1. **Monotone Conservation (``assert_preserves``):**
   Every IR transformation ``A -> B`` must preserve every ``(domain, target_id)`` key in
   ``A.solver_ledger`` unless explicitly remapped across a node rename/fusion (``remap``) or
   explicitly superseded by a refined property with provenance (``refine``). Dropping any key
   raises ``SolverPropertyLostError`` immediately at compile time.

2. **Linear Obligation Discharge (``LedgerReceipt`` / ``discharge_scope``):**
   Each consuming compiler stage opens a ``LedgerReceipt`` for its ``consumer_scope``
   (e.g. ``"execution_backend"``). Every property in that scope must be explicitly consumed via
   ``receipt.consume(domain, target_id)``; reading an absent required property raises
   ``MissingSolverPropertyError``, and exiting the scope with any unconsumed property raises
   ``SolverPropertyIgnoredError``.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

PropertyKey = tuple[str, str]

class LedgerScope(StrEnum):
    LOWERING = "lowering"
    EXECUTION_BACKEND = "execution_backend"
    VERIFICATION = "verification"
    ADVISORY = "advisory"


SCOPE_LOWERING = LedgerScope.LOWERING
SCOPE_EXECUTION_BACKEND = LedgerScope.EXECUTION_BACKEND
SCOPE_VERIFICATION = LedgerScope.VERIFICATION
SCOPE_ADVISORY = LedgerScope.ADVISORY
VALID_CONSUMER_SCOPES = frozenset(LedgerScope)

_LEDGER_SEAL = object()


class SolverPropertyError(RuntimeError):
    """Base error for violations of solver-property conservation or discharge."""


class SolverPropertyLostError(SolverPropertyError):
    """Raised when an IR boundary drops a solver property without explicit remap/retirement."""


class SolverPropertyIgnoredError(SolverPropertyError):
    """Raised when a consuming stage finishes without discharging every property in its scope."""


class MissingSolverPropertyError(SolverPropertyError):
    """Raised when a consumer requests a required solver property absent from the ledger."""


@dataclass(frozen=True)
class SolverProperty:
    domain: str
    target_id: str
    value: Any
    producer: str
    consumer_scope: LedgerScope = SCOPE_EXECUTION_BACKEND
    derived_from: tuple[PropertyKey, ...] = ()
    supersedes: tuple[PropertyKey, ...] = ()

    def __post_init__(self) -> None:
        if not self.domain or not isinstance(self.domain, str):
            raise ValueError(f"SolverProperty.domain must be a non-empty str, got {self.domain!r}")
        if not isinstance(self.target_id, str) or not self.target_id:
            raise ValueError(f"SolverProperty.target_id must be a non-empty str, got {self.target_id!r}")
        if not self.producer or not isinstance(self.producer, str):
            raise ValueError(f"SolverProperty.producer must be a non-empty str, got {self.producer!r}")
        object.__setattr__(self, "consumer_scope", LedgerScope(self.consumer_scope))

    @property
    def key(self) -> PropertyKey:
        return (self.domain, self.target_id)


class LedgerReceipt:
    """Linear obligation tracker ensuring a consumer discharges every property in its scope."""

    __slots__ = ("_ledger", "_scope", "_consumer_name", "_obligations", "_consumed", "_closed")

    def __init__(
        self,
        ledger: SolverLedger,
        *,
        scope: LedgerScope,
        consumer_name: str,
        domains: frozenset[str] | None = None,
    ) -> None:
        if scope not in VALID_CONSUMER_SCOPES:
            raise ValueError(f"Invalid consumer scope {scope!r}")
        self._ledger = ledger
        self._scope = LedgerScope(scope)
        self._consumer_name = str(consumer_name)
        self._obligations: frozenset[PropertyKey] = frozenset(
            k for k, prop in ledger._entries.items()
            if prop.consumer_scope == scope and (domains is None or prop.domain in domains)
        )
        self._consumed: set[PropertyKey] = set()
        self._closed = False

    @property
    def scope(self) -> LedgerScope:
        return self._scope

    @property
    def consumer_name(self) -> str:
        return self._consumer_name

    @property
    def obligations(self) -> frozenset[PropertyKey]:
        return self._obligations

    @property
    def remaining(self) -> frozenset[PropertyKey]:
        return self._obligations - self._consumed

    def has(self, domain: str, target_id: str) -> bool:
        return (domain, target_id) in self._ledger._entries

    def consume(self, domain: str, target_id: str) -> Any:
        key = (str(domain), str(target_id))
        prop = self._ledger._entries.get(key)
        if prop is None:
            raise MissingSolverPropertyError(
                f"{self._consumer_name}: required solver property {key!r} is missing from SolverLedger "
                f"(available in domain {domain!r}: {sorted(k[1] for k in self._ledger._entries if k[0] == domain)})"
            )
        self._consumed.add(key)
        return prop.value

    def consume_optional(self, domain: str, target_id: str, default: Any = None) -> Any:
        key = (str(domain), str(target_id))
        prop = self._ledger._entries.get(key)
        if prop is None:
            return default
        self._consumed.add(key)
        return prop.value

    def consume_domain(self, domain: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for (d, tid), prop in self._ledger._entries.items():
            if d == domain:
                self._consumed.add((d, tid))
                out[tid] = prop.value
        return out

    def acknowledge(self, domain: str, target_id: str, *, reason: str) -> None:
        if not reason or not isinstance(reason, str):
            raise ValueError("acknowledge() requires a non-empty reason")
        key = (str(domain), str(target_id))
        if key in self._ledger._entries:
            self._consumed.add(key)

    def verify_all_discharged(self) -> None:
        self._closed = True
        unconsumed = sorted(self._obligations - self._consumed)
        if unconsumed:
            details = ", ".join(
                f"{k!r} (producer={self._ledger._entries[k].producer})" for k in unconsumed
            )
            raise SolverPropertyIgnoredError(
                f"{self._consumer_name} finished without discharging {len(unconsumed)} "
                f"solver propert{'y' if len(unconsumed) == 1 else 'ies'} in scope={self._scope!r}: {details}"
            )


class SolverLedger:
    """Immutable, monotone-preserving collection of upstream solver properties."""

    __slots__ = ("_seal", "_entries", "_remaps", "_history")

    def __init__(
        self,
        *,
        _seal: Any = None,
        entries: Mapping[PropertyKey, SolverProperty] | None = None,
        remaps: Mapping[PropertyKey, tuple[PropertyKey, str]] | None = None,
        history: tuple[str, ...] = (),
    ) -> None:
        if _seal is not _LEDGER_SEAL:
            raise PermissionError("Construct SolverLedger via SolverLedger.empty() or SolverLedger.from_properties()")
        self._seal = _seal
        self._entries: Mapping[PropertyKey, SolverProperty] = MappingProxyType(dict(entries or {}))
        self._remaps: Mapping[PropertyKey, tuple[PropertyKey, str]] = MappingProxyType(dict(remaps or {}))
        self._history: tuple[str, ...] = tuple(history)

    @classmethod
    def empty(cls) -> SolverLedger:
        return cls(_seal=_LEDGER_SEAL)

    @classmethod
    def from_properties(
        cls,
        properties: Sequence[SolverProperty],
        *,
        origin: str = "",
    ) -> SolverLedger:
        ent: dict[PropertyKey, SolverProperty] = {}
        for p in properties:
            if not isinstance(p, SolverProperty):
                raise TypeError(f"Expected SolverProperty, got {type(p).__name__}")
            if p.key in ent and ent[p.key].value is not p.value and ent[p.key].value != p.value:
                raise SolverPropertyError(f"Conflicting duplicate property {p.key!r} in from_properties()")
            ent[p.key] = p
        hist = (origin,) if origin else ()
        return cls(_seal=_LEDGER_SEAL, entries=ent, history=hist)

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def keys(self) -> tuple[PropertyKey, ...]:
        return tuple(self._entries.keys())

    def domains(self) -> frozenset[str]:
        return frozenset(k[0] for k in self._entries)

    def items(self) -> tuple[tuple[PropertyKey, SolverProperty], ...]:
        return tuple(self._entries.items())

    def get_property(self, domain: str, target_id: str) -> SolverProperty | None:
        return self._entries.get((str(domain), str(target_id)))

    def get(self, domain: str, target_id: str, default: Any = None) -> Any:
        prop = self._entries.get((str(domain), str(target_id)))
        return default if prop is None else prop.value

    def require(self, domain: str, target_id: str, *, consumer: str = "caller") -> Any:
        prop = self._entries.get((str(domain), str(target_id)))
        if prop is None:
            raise MissingSolverPropertyError(f"{consumer}: missing required solver property {(domain, target_id)!r}")
        return prop.value

    def domain_map(self, domain: str) -> dict[str, Any]:
        return {tid: prop.value for (d, tid), prop in self._entries.items() if d == domain}

    def with_property(
        self,
        domain: str,
        target_id: str,
        value: Any,
        *,
        producer: str,
        consumer_scope: LedgerScope = SCOPE_EXECUTION_BACKEND,
        derived_from: Sequence[PropertyKey] = (),
        supersedes: Sequence[PropertyKey] = (),
        allow_refine: bool = False,
    ) -> SolverLedger:
        prop = SolverProperty(
            domain=domain,
            target_id=target_id,
            value=value,
            producer=producer,
            consumer_scope=consumer_scope,
            derived_from=tuple(derived_from),
            supersedes=tuple(supersedes),
        )
        ent = dict(self._entries)
        rem = dict(self._remaps)
        if prop.key in ent and not allow_refine:
            prev = ent[prop.key]
            if prev.value is not value and prev.value != value:
                raise SolverPropertyError(
                    f"Cannot silently overwrite solver property {prop.key!r} "
                    f"(previous producer={prev.producer!r}, new producer={producer!r}); "
                    "pass allow_refine=True with explicit derived_from provenance."
                )
        if prop.key in ent and allow_refine and not prop.derived_from:
            prop = SolverProperty(
                domain=prop.domain,
                target_id=prop.target_id,
                value=prop.value,
                producer=prop.producer,
                consumer_scope=prop.consumer_scope,
                derived_from=(prop.key,),
                supersedes=prop.supersedes,
            )
        ent[prop.key] = prop
        for sup_k in prop.supersedes:
            if sup_k != prop.key and sup_k in ent:
                ent.pop(sup_k, None)
                rem[sup_k] = (prop.key, f"superseded by {producer}")
        return SolverLedger(
            _seal=_LEDGER_SEAL,
            entries=ent,
            remaps=rem,
            history=self._history + (f"+{prop.domain}:{prop.target_id}@{producer}",),
        )

    def with_properties(
        self,
        properties: Sequence[SolverProperty],
        *,
        allow_refine: bool = False,
    ) -> SolverLedger:
        if not properties:
            return self
        ent = dict(self._entries)
        rem = dict(self._remaps)
        hist = list(self._history)
        for prop in properties:
            if not isinstance(prop, SolverProperty):
                raise TypeError(f"Expected SolverProperty, got {type(prop).__name__}")
            if prop.key in ent and not allow_refine:
                prev = ent[prop.key]
                if prev.value is not prop.value and prev.value != prop.value:
                    raise SolverPropertyError(
                        f"Cannot silently overwrite solver property {prop.key!r} "
                        f"(previous producer={prev.producer!r}, new producer={prop.producer!r}); "
                        "pass allow_refine=True with explicit derived_from provenance."
                    )
            if prop.key in ent and allow_refine and not prop.derived_from:
                prop = SolverProperty(
                    domain=prop.domain,
                    target_id=prop.target_id,
                    value=prop.value,
                    producer=prop.producer,
                    consumer_scope=prop.consumer_scope,
                    derived_from=(prop.key,),
                    supersedes=prop.supersedes,
                )
            ent[prop.key] = prop
            for sup_k in prop.supersedes:
                if sup_k != prop.key and sup_k in ent:
                    ent.pop(sup_k, None)
                    rem[sup_k] = (prop.key, f"superseded by {prop.producer}")
            hist.append(f"+{prop.domain}:{prop.target_id}@{prop.producer}")
        return SolverLedger(_seal=_LEDGER_SEAL, entries=ent, remaps=rem, history=tuple(hist))

    def remap_target(
        self,
        old_target_id: str,
        new_target_id: str,
        *,
        reason: str,
        domains: frozenset[str] | None = None,
    ) -> SolverLedger:
        """Explicitly preserve all solver properties attached to ``old_target_id`` under ``new_target_id``."""
        if old_target_id == new_target_id:
            return self
        if not reason:
            raise ValueError("remap_target requires a non-empty reason")
        ent = dict(self._entries)
        rem = dict(self._remaps)
        moved: list[str] = []
        for (d, tid), prop in list(self._entries.items()):
            if tid != old_target_id:
                continue
            if domains is not None and d not in domains:
                continue
            new_key = (d, new_target_id)
            ent.pop((d, tid), None)
            ent[new_key] = SolverProperty(
                domain=d,
                target_id=new_target_id,
                value=prop.value,
                producer=prop.producer,
                consumer_scope=prop.consumer_scope,
                derived_from=tuple(dict.fromkeys((*prop.derived_from, (d, tid)))),
                supersedes=tuple(dict.fromkeys((*prop.supersedes, (d, tid)))),
            )
            rem[(d, tid)] = (new_key, reason)
            moved.append(f"{d}:{tid}->{new_target_id}")
        if not moved:
            return self
        return SolverLedger(
            _seal=_LEDGER_SEAL,
            entries=ent,
            remaps=rem,
            history=self._history + (f"remap({old_target_id}->{new_target_id}:{reason})",),
        )

    def merge(self, other: SolverLedger, *, allow_refine: bool = False) -> SolverLedger:
        """Monotonically merge another ledger into this one without losing any entry from either."""
        if not other._entries and not other._remaps:
            return self
        if not self._entries and not self._remaps:
            return other
        cur = self
        for prop in other._entries.values():
            cur = cur.with_property(
                prop.domain,
                prop.target_id,
                prop.value,
                producer=prop.producer,
                consumer_scope=prop.consumer_scope,
                derived_from=prop.derived_from,
                supersedes=prop.supersedes,
                allow_refine=allow_refine,
            )
        if other._remaps:
            rem = dict(cur._remaps)
            rem.update(other._remaps)
            cur = SolverLedger(_seal=_LEDGER_SEAL, entries=cur._entries, remaps=rem, history=cur._history)
        return cur

    def _resolve_live_key(self, key: PropertyKey) -> PropertyKey | None:
        cur = key
        seen: set[PropertyKey] = set()
        while cur not in self._entries:
            if cur in seen or cur not in self._remaps:
                return None
            seen.add(cur)
            cur = self._remaps[cur][0]
        return cur

    def assert_preserves(self, parent: SolverLedger | None, *, pass_name: str) -> None:
        """Verify monotone conservation: every property in ``parent`` survives in ``self``."""
        if parent is None or not parent._entries:
            return
        if not isinstance(parent, SolverLedger) or getattr(parent, "_seal", None) is not _LEDGER_SEAL:
            raise TypeError(f"{pass_name}: expected sealed SolverLedger, got {type(parent).__name__}")
        lost: list[str] = []
        for key, p_prop in parent._entries.items():
            live_k = self._resolve_live_key(key)
            if live_k is None:
                lost.append(f"{key!r} (producer={p_prop.producer}, scope={p_prop.consumer_scope})")
        if lost:
            raise SolverPropertyLostError(
                f"IR boundary {pass_name!r} silently dropped {len(lost)} solver "
                f"propert{'y' if len(lost) == 1 else 'ies'}: {', '.join(lost)}"
            )

    def open_receipt(
        self,
        *,
        scope: LedgerScope = SCOPE_EXECUTION_BACKEND,
        consumer_name: str = "backend",
        domains: frozenset[str] | None = None,
    ) -> LedgerReceipt:
        return LedgerReceipt(self, scope=scope, consumer_name=consumer_name, domains=domains)

    @contextmanager
    def discharge_scope(
        self,
        *,
        scope: LedgerScope = SCOPE_EXECUTION_BACKEND,
        consumer_name: str = "backend",
        domains: frozenset[str] | None = None,
    ) -> Iterator[LedgerReceipt]:
        receipt = self.open_receipt(scope=scope, consumer_name=consumer_name, domains=domains)
        yield receipt
        receipt.verify_all_discharged()

    def to_summary_dict(self) -> dict[str, Any]:
        by_dom: dict[str, list[str]] = {}
        for d, tid in sorted(self._entries):
            by_dom.setdefault(d, []).append(tid)
        return {
            "count": len(self._entries),
            "domains": by_dom,
            "remaps": {f"{k[0]}:{k[1]}": f"{v[0][0]}:{v[0][1]} ({v[1]})" for k, v in self._remaps.items()},
        }


EMPTY_SOLVER_LEDGER: SolverLedger = SolverLedger.empty()


def require_solver_ledger(obj: Any, *, context: str = "") -> SolverLedger:
    if not isinstance(obj, SolverLedger) or getattr(obj, "_seal", None) is not _LEDGER_SEAL:
        raise PermissionError(f"{context or 'IR boundary'} requires a sealed SolverLedger, got {type(obj).__name__}")
    return obj


__all__ = [
    "LedgerScope",
    "EMPTY_SOLVER_LEDGER",
    "LedgerReceipt",
    "MissingSolverPropertyError",
    "PropertyKey",
    "SCOPE_ADVISORY",
    "SCOPE_EXECUTION_BACKEND",
    "SCOPE_LOWERING",
    "SCOPE_VERIFICATION",
    "SolverLedger",
    "SolverProperty",
    "SolverPropertyError",
    "SolverPropertyIgnoredError",
    "SolverPropertyLostError",
    "VALID_CONSUMER_SCOPES",
    "require_solver_ledger",
]
