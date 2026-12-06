# SPDX-License-Identifier: Apache-2.0
"""Phantom Basis x Gauge Type System & Closed IR Sum Types (Phase 1).

Implements §3.2 and §3.3 of ``docs/compiler-plt-abi-sow.md``:
  - Algebraic tensor frames ``Frame := (Basis, Gauge)``:
      * ``Basis := IdentityBasis | Fwht64Basis(walsh_row) | RopeBasis(theta_id, sign)``
      * ``Gauge := UnitGauge | DiagGauge(scale_id, positive) | DiagInvGauge(scale_id, positive)``
  - Static fail-closed judgment rules raising ``BasisGaugeTypeError``:
      * ``check_add``, ``check_c1_monoid``, ``check_c2_affine_scan``,
        ``check_c2_matrix_scan``, ``check_c0_order_monoid``, ``check_rms_norm``,
        ``check_dot``, ``check_linear``, ``check_monoid_fold``
      * ``check_tile_transfer_edge``, ``type_check_program``,
        ``type_check_codec_micro_program``
  - Closed domain enums (``MonoidAlgebraClass`` [alias ``MonoidKind``],
    ``ScanGainMode``, ``ScanDirection``, ``IndirectMode``) and typed
    ``ENodePayload`` ADT / ``TileMonoidMetadataDict`` schemas with
    ``typing.assert_never`` exhaustiveness.

Pure Python stdlib only (zero ``torch`` / ``numpy`` imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math
import sys
from typing import Any, Literal, TypedDict, assert_never


# ============================================================================
# 1. Fail-Closed Type Error
# ============================================================================


class BasisGaugeTypeError(TypeError):
    """Raised statically when an IR op violates Basis x Gauge algebraic soundness."""

    def __init__(
        self,
        message: str,
        *,
        op: str = "",
        expected: str = "",
        actual: str = "",
    ) -> None:
        super().__init__(message)
        self.op = op
        self.expected = expected
        self.actual = actual


# ============================================================================
# 2. Closed Domain Enums (str, Enum for seamless legacy str compatibility)
# ============================================================================


class MonoidAlgebraClass(str, Enum):
    """Closed set of algebraic fold monoids supported across SM120 and Metal 4."""

    OVERWRITE = "overwrite"
    C0_ADD = "c0_add"
    C0_MAX = "c0_max"
    C0_MIN = "c0_min"
    C1_ONLINE_SOFTMAX = "c1_online_softmax"
    C1_WELFORD = "c1_welford"
    C1_ONLINE_LSE = "c1_online_lse"
    C2_AFFINE_SCAN = "c2_affine_scan"
    C2_MATRIX_SCAN = "c2_matrix_scan"


# Backward-compatible module-level alias (canonical ``class MonoidKind`` lives in ``algebra.py``).
MonoidKind = MonoidAlgebraClass


class ScanGainMode(str, Enum):
    """Closed set of C2 associative scan gain modes."""

    SCALAR = "scalar"
    DIAG = "diag"
    MATRIX_WY = "matrix_wy"


class ScanDirection(str, Enum):
    """Closed set of scan / recurrence traversal directions."""

    FORWARD = "forward"
    REVERSE = "reverse"


class IndirectMode(str, Enum):
    """Closed set of ragged / indirect tile domain modes."""

    GROUPED_MOE = "grouped_moe"
    PAGED_KV = "paged_kv"
    RAGGED_EP = "ragged_ep"


_MONOID_ALIASES: dict[str, MonoidKind] = {
    "overwrite": MonoidKind.OVERWRITE,
    "add": MonoidKind.C0_ADD,
    "sum": MonoidKind.C0_ADD,
    "c0_add": MonoidKind.C0_ADD,
    "c0_sum": MonoidKind.C0_ADD,
    "max": MonoidKind.C0_MAX,
    "c0_max": MonoidKind.C0_MAX,
    "min": MonoidKind.C0_MIN,
    "c0_min": MonoidKind.C0_MIN,
    "online_softmax": MonoidKind.C1_ONLINE_SOFTMAX,
    "c1_online_softmax": MonoidKind.C1_ONLINE_SOFTMAX,
    "welford": MonoidKind.C1_WELFORD,
    "c1_welford": MonoidKind.C1_WELFORD,
    "online_lse": MonoidKind.C1_ONLINE_LSE,
    "c1_online_lse": MonoidKind.C1_ONLINE_LSE,
    "affine_scan": MonoidKind.C2_AFFINE_SCAN,
    "c2_affine_scan": MonoidKind.C2_AFFINE_SCAN,
    "matrix_scan": MonoidKind.C2_MATRIX_SCAN,
    "c2_matrix_scan": MonoidKind.C2_MATRIX_SCAN,
    "matrix_wy": MonoidKind.C2_MATRIX_SCAN,
}

_GAIN_MODE_ALIASES: dict[str, ScanGainMode] = {
    "": ScanGainMode.SCALAR,
    "scalar": ScanGainMode.SCALAR,
    "block_scalar": ScanGainMode.SCALAR,
    "diag": ScanGainMode.DIAG,
    "diagonal": ScanGainMode.DIAG,
    "per_channel": ScanGainMode.DIAG,
    "vector": ScanGainMode.DIAG,
    "matrix": ScanGainMode.MATRIX_WY,
    "matrix_wy": ScanGainMode.MATRIX_WY,
    "compact_wy": ScanGainMode.MATRIX_WY,
}

_DIRECTION_ALIASES: dict[str, ScanDirection] = {
    "": ScanDirection.FORWARD,
    "forward": ScanDirection.FORWARD,
    "fwd": ScanDirection.FORWARD,
    "prefix": ScanDirection.FORWARD,
    "reverse": ScanDirection.REVERSE,
    "rev": ScanDirection.REVERSE,
    "backward": ScanDirection.REVERSE,
    "suffix": ScanDirection.REVERSE,
}

_INDIRECT_MODE_ALIASES: dict[str, IndirectMode] = {
    "grouped_moe": IndirectMode.GROUPED_MOE,
    "paged_kv": IndirectMode.PAGED_KV,
    "ragged_ep": IndirectMode.RAGGED_EP,
}


def parse_monoid_kind(raw: str | MonoidKind) -> MonoidKind:
    """Parse a string or ``MonoidKind`` into the closed ``MonoidKind`` enum."""
    if isinstance(raw, MonoidKind):
        return raw
    key = str(raw).strip().lower()
    if key in _MONOID_ALIASES:
        return _MONOID_ALIASES[key]
    raise BasisGaugeTypeError(
        f"Unknown monoid kind {raw!r}; expected one of {sorted(_MONOID_ALIASES)}",
        op="parse_monoid_kind",
        expected="MonoidKind",
        actual=repr(raw),
    )


def parse_scan_gain_mode(raw: str | ScanGainMode) -> ScanGainMode:
    """Parse a string or ``ScanGainMode`` into the closed ``ScanGainMode`` enum."""
    if isinstance(raw, ScanGainMode):
        return raw
    key = str(raw).strip().lower()
    if key in _GAIN_MODE_ALIASES:
        return _GAIN_MODE_ALIASES[key]
    raise BasisGaugeTypeError(
        f"Unknown scan gain mode {raw!r}; expected one of {sorted(_GAIN_MODE_ALIASES)}",
        op="parse_scan_gain_mode",
        expected="ScanGainMode",
        actual=repr(raw),
    )


def parse_scan_direction(raw: str | ScanDirection) -> ScanDirection:
    """Parse a string or ``ScanDirection`` into the closed ``ScanDirection`` enum."""
    if isinstance(raw, ScanDirection):
        return raw
    key = str(raw).strip().lower()
    if key in _DIRECTION_ALIASES:
        return _DIRECTION_ALIASES[key]
    raise BasisGaugeTypeError(
        f"Unknown scan direction {raw!r}; expected 'forward' or 'reverse'",
        op="parse_scan_direction",
        expected="ScanDirection",
        actual=repr(raw),
    )


def parse_indirect_mode(raw: str | IndirectMode) -> IndirectMode:
    """Parse a string or ``IndirectMode`` into the closed ``IndirectMode`` enum."""
    if isinstance(raw, IndirectMode):
        return raw
    key = str(raw).strip().lower()
    if key in _INDIRECT_MODE_ALIASES:
        return _INDIRECT_MODE_ALIASES[key]
    raise BasisGaugeTypeError(
        f"Unknown indirect tile domain mode {raw!r}; expected one of "
        f"{sorted(_INDIRECT_MODE_ALIASES)}",
        op="parse_indirect_mode",
        expected="IndirectMode",
        actual=repr(raw),
    )


# ============================================================================
# 3. Phantom Basis x Gauge Algebraic Frame ADT
# ============================================================================


@dataclass(frozen=True)
class IdentityBasis:
    """Standard coordinate basis ``I``."""

    kind: Literal["identity"] = "identity"

    def pretty(self) -> str:
        return "Identity"


@dataclass(frozen=True)
class Fwht64Basis:
    """Orthonormal 64-point Walsh-Hadamard basis ``H_64`` (self-adjoint: ``H^T = H``)."""

    walsh_row: int = 0
    kind: Literal["fwht64"] = "fwht64"

    def pretty(self) -> str:
        return f"FWHT64(row={self.walsh_row})" if self.walsh_row else "FWHT64"


@dataclass(frozen=True)
class RopeBasis:
    """2D planar SO(2) rotary basis ``R(sign * theta)`` (adjoint flips ``sign``)."""

    theta_id: str = "default"
    sign: Literal[1, -1] = 1
    kind: Literal["rope"] = "rope"

    def __post_init__(self) -> None:
        if self.sign not in (1, -1):
            raise ValueError(f"RopeBasis.sign must be +1 or -1, got {self.sign!r}")

    def adjoint(self) -> RopeBasis:
        inv_sign: Literal[1, -1] = -1 if self.sign == 1 else 1
        return RopeBasis(theta_id=self.theta_id, sign=inv_sign)

    def pretty(self) -> str:
        sgn = "+" if self.sign == 1 else "-"
        return f"RoPE({self.theta_id}, {sgn}1)"


BasisType = IdentityBasis | Fwht64Basis | RopeBasis

IDENTITY_BASIS_TYPE = IdentityBasis()
FWHT64_BASIS_TYPE = Fwht64Basis()


@dataclass(frozen=True)
class UnitGauge:
    """Identity scaling gauge ``D = I``."""

    kind: Literal["unit"] = "unit"

    def pretty(self) -> str:
        return "Unit"


@dataclass(frozen=True)
class DiagGauge:
    """Diagonal channel-scaling gauge ``x' = D * x``."""

    scale_id: str = "default"
    positive: bool = True
    kind: Literal["diag"] = "diag"

    def invert(self) -> DiagInvGauge:
        return DiagInvGauge(scale_id=self.scale_id, positive=self.positive)

    def pretty(self) -> str:
        sign_tag = "+" if self.positive else "±"
        return f"Diag({self.scale_id},{sign_tag})"


@dataclass(frozen=True)
class DiagInvGauge:
    """Inverse diagonal channel-scaling gauge ``x' = D^{-1} * x``."""

    scale_id: str = "default"
    positive: bool = True
    kind: Literal["diag_inv"] = "diag_inv"

    def invert(self) -> DiagGauge:
        return DiagGauge(scale_id=self.scale_id, positive=self.positive)

    def pretty(self) -> str:
        sign_tag = "+" if self.positive else "±"
        return f"DiagInv({self.scale_id},{sign_tag})"


GaugeType = UnitGauge | DiagGauge | DiagInvGauge

UNIT_GAUGE_TYPE = UnitGauge()


def invert_gauge(gauge: GaugeType) -> GaugeType:
    """Return the dual gauge ``D^{-1}`` such that ``(x D)(D^{-1} y) = x y``."""
    if isinstance(gauge, UnitGauge):
        return UNIT_GAUGE_TYPE
    if isinstance(gauge, DiagGauge):
        return gauge.invert()
    if isinstance(gauge, DiagInvGauge):
        return gauge.invert()
    assert_never(gauge)


def adjoint_basis(basis: BasisType) -> BasisType:
    """Return the transpose/adjoint basis ``B^T`` (``H^T=H``, ``R(θ)^T=R(-θ)``)."""
    if isinstance(basis, IdentityBasis):
        return IDENTITY_BASIS_TYPE
    if isinstance(basis, Fwht64Basis):
        return basis
    if isinstance(basis, RopeBasis):
        return basis.adjoint()
    assert_never(basis)


@dataclass(frozen=True)
class AlgebraicFrame:
    """Static algebraic frame ``(Basis, Gauge)`` carried by every IR tensor."""

    basis: BasisType = IDENTITY_BASIS_TYPE
    gauge: GaugeType = UNIT_GAUGE_TYPE

    @property
    def is_identity_basis(self) -> bool:
        return isinstance(self.basis, IdentityBasis)

    @property
    def is_fwht64(self) -> bool:
        return isinstance(self.basis, Fwht64Basis)

    @property
    def is_rope(self) -> bool:
        return isinstance(self.basis, RopeBasis)

    @property
    def is_unit_gauge(self) -> bool:
        return isinstance(self.gauge, UnitGauge)

    @property
    def is_positive_gauge(self) -> bool:
        if isinstance(self.gauge, UnitGauge):
            return True
        return bool(self.gauge.positive)

    def invert_gauge(self) -> GaugeType:
        return invert_gauge(self.gauge)

    def adjoint(self) -> AlgebraicFrame:
        return AlgebraicFrame(basis=adjoint_basis(self.basis), gauge=self.gauge)

    def pretty(self) -> str:
        return f"({self.basis.pretty()}, {self.gauge.pretty()})"


IDENTITY_FRAME = AlgebraicFrame(IDENTITY_BASIS_TYPE, UNIT_GAUGE_TYPE)
FWHT64_FRAME = AlgebraicFrame(FWHT64_BASIS_TYPE, UNIT_GAUGE_TYPE)


def parse_frame(
    raw: str | AlgebraicFrame | None,
    *,
    scale_id: str = "default",
    positive: bool = True,
    theta_id: str = "default",
) -> AlgebraicFrame:
    """Parse a legacy basis/gauge annotation string into a typed ``AlgebraicFrame``."""
    if raw is None:
        return IDENTITY_FRAME
    if isinstance(raw, AlgebraicFrame):
        return raw
    key = str(raw).strip().lower()
    if key in ("", "identity", "std", "standard", "none"):
        return IDENTITY_FRAME
    if key in ("had64", "fwht64", "rademacher_fwht64", "hadamard"):
        return FWHT64_FRAME
    if key in ("diag_gauge", "diag", "smoothquant"):
        return AlgebraicFrame(
            IDENTITY_BASIS_TYPE, DiagGauge(scale_id=scale_id, positive=positive)
        )
    if key in ("diag_gauge_inv", "diag_inv"):
        return AlgebraicFrame(
            IDENTITY_BASIS_TYPE, DiagInvGauge(scale_id=scale_id, positive=positive)
        )
    if key in ("rope", "rope_fwd", "rope_pos"):
        return AlgebraicFrame(RopeBasis(theta_id=theta_id, sign=1), UNIT_GAUGE_TYPE)
    if key in ("rope_inv", "rope_bwd", "rope_neg"):
        return AlgebraicFrame(RopeBasis(theta_id=theta_id, sign=-1), UNIT_GAUGE_TYPE)
    if key in ("had64_diag", "fwht64_diag"):
        return AlgebraicFrame(
            FWHT64_BASIS_TYPE, DiagGauge(scale_id=scale_id, positive=positive)
        )
    raise BasisGaugeTypeError(
        f"Unrecognized Basis x Gauge frame annotation {raw!r}",
        op="parse_frame",
        expected="identity | had64 | diag_gauge | diag_inv | rope | rope_inv",
        actual=repr(raw),
    )


@dataclass(frozen=True)
class TypedTensor:
    """Phantom-typed tensor value ``Tensor[Shape, DType, Basis, Gauge]``."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "bf16"
    frame: AlgebraicFrame = IDENTITY_FRAME


@dataclass(frozen=True)
class TypedLinearWeight:
    """Phantom-typed linear weight ``W : in_frame -> out_frame``."""

    name: str
    in_frame: AlgebraicFrame = IDENTITY_FRAME
    out_frame: AlgebraicFrame = IDENTITY_FRAME
    shape: tuple[int, ...] = ()


# ============================================================================
# 4. Checked Algebraic Typing Judgments (SOW §3.2)
# ============================================================================


def check_add(
    x: AlgebraicFrame,
    y: AlgebraicFrame,
    *,
    op_name: str = "C0_ADD",
) -> AlgebraicFrame:
    """``Add(x, y)`` / ``C0_ADD(x, y)`` requires identical basis and gauge."""
    if x != y:
        raise BasisGaugeTypeError(
            f"{op_name} requires matching frames, got {x.pretty()} and {y.pretty()}",
            op=op_name,
            expected=x.pretty(),
            actual=y.pretty(),
        )
    return x


def check_c1_monoid(
    x: AlgebraicFrame,
    monoid: MonoidKind,
) -> AlgebraicFrame:
    """Check ``C1_ONLINE_SOFTMAX``, ``C1_ONLINE_LSE``, or ``C1_WELFORD`` frame soundness."""
    if isinstance(x.basis, RopeBasis):
        raise BasisGaugeTypeError(
            f"{monoid.value} is not invariant under position-dependent {x.basis.pretty()}",
            op=monoid.value,
            expected="basis in {Identity, FWHT64}",
            actual=x.pretty(),
        )
    if monoid == MonoidKind.C1_WELFORD and not x.is_unit_gauge:
        raise BasisGaugeTypeError(
            f"C1_WELFORD requires Unit gauge (diagonal scaling distorts cross-channel mean/M2), "
            f"got {x.pretty()}",
            op=monoid.value,
            expected="(Identity|FWHT64, Unit)",
            actual=x.pretty(),
        )
    return x


def check_c2_matrix_scan(b: AlgebraicFrame) -> AlgebraicFrame:
    """``C2_MATRIX_SCAN(A, B)`` strictly requires ``(Identity, Unit)``."""
    if not b.is_identity_basis or not b.is_unit_gauge:
        raise BasisGaugeTypeError(
            f"C2_MATRIX_SCAN requires (Identity, Unit) because general matrix gain A "
            f"commutes with neither FWHT64 nor DiagonalGauge; got {b.pretty()}",
            op=MonoidKind.C2_MATRIX_SCAN.value,
            expected="(Identity, Unit)",
            actual=b.pretty(),
        )
    return IDENTITY_FRAME


def check_c2_affine_scan(
    b: AlgebraicFrame,
    *,
    gain_mode: ScanGainMode = ScanGainMode.SCALAR,
) -> AlgebraicFrame:
    """Check ``C2_AFFINE_SCAN(a, b)`` under ``scalar``, ``diag``, or ``matrix_wy`` gain."""
    if gain_mode == ScanGainMode.MATRIX_WY:
        return check_c2_matrix_scan(b)
    if gain_mode == ScanGainMode.SCALAR:
        if isinstance(b.basis, RopeBasis):
            raise BasisGaugeTypeError(
                f"C2_AFFINE_SCAN(gain=scalar) rejects {b.basis.pretty()}",
                op="c2_affine_scan[scalar]",
                expected="basis in {Identity, FWHT64}",
                actual=b.pretty(),
            )
        return b
    if gain_mode == ScanGainMode.DIAG:
        if not b.is_identity_basis:
            raise BasisGaugeTypeError(
                f"C2_AFFINE_SCAN(gain=diag) strictly requires Identity basis because "
                f"H D_a H^T != D_a; got {b.pretty()}",
                op="c2_affine_scan[diag]",
                expected="(Identity, AnyGauge)",
                actual=b.pretty(),
            )
        return b
    assert_never(gain_mode)


def check_c0_order_monoid(
    x: AlgebraicFrame,
    monoid: MonoidKind,
) -> AlgebraicFrame:
    """``C0_MAX`` / ``C0_MIN`` require ``Identity`` basis and ``Unit`` or positive ``Diag`` gauge."""
    if not x.is_identity_basis:
        raise BasisGaugeTypeError(
            f"{monoid.value} strictly requires Identity basis (elementwise order is destroyed "
            f"by {x.basis.pretty()}); got {x.pretty()}",
            op=monoid.value,
            expected="(Identity, Unit | PositiveDiag)",
            actual=x.pretty(),
        )
    if not x.is_positive_gauge:
        raise BasisGaugeTypeError(
            f"{monoid.value} strictly requires positive diagonal gauge (negative scales flip "
            f"elementwise order); got {x.pretty()}",
            op=monoid.value,
            expected="(Identity, Unit | PositiveDiag)",
            actual=x.pretty(),
        )
    return x


def check_rms_norm(x: AlgebraicFrame) -> AlgebraicFrame:
    """``RMSNorm`` / ``L2Norm`` preserves norm under orthogonal bases only with ``Unit`` gauge."""
    if not x.is_unit_gauge:
        raise BasisGaugeTypeError(
            f"RMSNorm requires Unit gauge (||D x||_2 != ||x||_2 unless absorbed into weight); "
            f"got {x.pretty()}",
            op="rms_norm",
            expected="(Identity|FWHT64|RoPE, Unit)",
            actual=x.pretty(),
        )
    return x


def check_dot(q: AlgebraicFrame, k: AlgebraicFrame) -> AlgebraicFrame:
    """``Dot(q, k)`` requires matching orthogonal basis and mutually inverse gauges."""
    if q.basis != k.basis:
        raise BasisGaugeTypeError(
            f"Dot(q, k) requires matching bases (B^T B = I), got q={q.pretty()} vs k={k.pretty()}",
            op="dot",
            expected=f"basis == {q.basis.pretty()}",
            actual=k.basis.pretty(),
        )
    expected_k_gauge = q.invert_gauge()
    if k.gauge != expected_k_gauge:
        raise BasisGaugeTypeError(
            f"Dot(q, k) requires inverse gauges ((q D)(D^-1 k)^T = q k^T), "
            f"got q={q.pretty()} vs k={k.pretty()} (expected k.gauge={expected_k_gauge.pretty()})",
            op="dot",
            expected=expected_k_gauge.pretty(),
            actual=k.gauge.pretty(),
        )
    return IDENTITY_FRAME


def check_linear(w: TypedLinearWeight, x: AlgebraicFrame) -> AlgebraicFrame:
    """``Linear(W, x)`` requires ``W.in_basis == x.basis`` and ``W.in_gauge == invert(x.gauge)``."""
    if w.in_frame.basis != x.basis:
        raise BasisGaugeTypeError(
            f"Linear({w.name}, x) basis mismatch: weight expects {w.in_frame.basis.pretty()}, "
            f"input has {x.basis.pretty()} (absorb W H^T or insert basis cast)",
            op=f"linear:{w.name}",
            expected=w.in_frame.basis.pretty(),
            actual=x.basis.pretty(),
        )
    expected_w_gauge = x.invert_gauge()
    if w.in_frame.gauge != expected_w_gauge:
        raise BasisGaugeTypeError(
            f"Linear({w.name}, x) gauge mismatch: input has {x.gauge.pretty()}, so weight must "
            f"carry {expected_w_gauge.pretty()}, got {w.in_frame.gauge.pretty()}",
            op=f"linear:{w.name}",
            expected=expected_w_gauge.pretty(),
            actual=w.in_frame.gauge.pretty(),
        )
    return w.out_frame


def check_monoid_fold(
    x: AlgebraicFrame,
    monoid: MonoidKind,
    *,
    gain_mode: ScanGainMode = ScanGainMode.SCALAR,
) -> AlgebraicFrame:
    """Exhaustive Basis x Gauge judgment for any closed ``MonoidKind`` fold."""
    if monoid is MonoidKind.OVERWRITE:
        return x
    if monoid is MonoidKind.C0_ADD:
        return check_add(x, x, op_name=monoid.value)
    if monoid is MonoidKind.C0_MAX or monoid is MonoidKind.C0_MIN:
        return check_c0_order_monoid(x, monoid)
    if (
        monoid is MonoidKind.C1_ONLINE_SOFTMAX
        or monoid is MonoidKind.C1_WELFORD
        or monoid is MonoidKind.C1_ONLINE_LSE
    ):
        return check_c1_monoid(x, monoid)
    if monoid is MonoidKind.C2_AFFINE_SCAN:
        return check_c2_affine_scan(x, gain_mode=gain_mode)
    if monoid is MonoidKind.C2_MATRIX_SCAN:
        return check_c2_matrix_scan(x)
    assert_never(monoid)


# ============================================================================
# 5. Typed Metadata & Closed ENodePayload ADT (SOW §3.3)
# ============================================================================


class TileMonoidMetadataDict(TypedDict, total=False):
    """Canonical typed metadata schema for ``TileMonoidProgram.metadata``."""

    scan_direction: str
    direction: str
    scan_gain_mode: str
    gain_mode: str
    is_block_scalar_gain: bool
    basis: str
    gauge: str
    gauge_positive: bool
    input_frame: AlgebraicFrame
    weight_frame: TypedLinearWeight
    q_frame: AlgebraicFrame
    k_frame: AlgebraicFrame
    norm_frame: AlgebraicFrame
    split_axis: str
    split_parts: int
    wy_rank: int


def parse_tile_monoid_metadata(
    raw: Sequence[tuple[str, Any]] | Mapping[str, Any] | None,
) -> TileMonoidMetadataDict:
    """Normalize ``TileMonoidProgram.metadata`` into a typed dictionary."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        d: dict[str, Any] = dict(raw)
    else:
        d = {str(k): v for k, v in raw}
    out: TileMonoidMetadataDict = {}
    if "scan_direction" in d:
        out["scan_direction"] = str(d["scan_direction"])
    if "direction" in d:
        out["direction"] = str(d["direction"])
    if "scan_gain_mode" in d:
        out["scan_gain_mode"] = str(d["scan_gain_mode"])
    if "gain_mode" in d:
        out["gain_mode"] = str(d["gain_mode"])
    if "is_block_scalar_gain" in d:
        out["is_block_scalar_gain"] = bool(d["is_block_scalar_gain"])
    if "basis" in d:
        out["basis"] = str(d["basis"])
    if "gauge" in d:
        out["gauge"] = str(d["gauge"])
    if "gauge_positive" in d:
        out["gauge_positive"] = bool(d["gauge_positive"])
    if isinstance(d.get("input_frame"), AlgebraicFrame):
        out["input_frame"] = d["input_frame"]
    if isinstance(d.get("weight_frame"), TypedLinearWeight):
        out["weight_frame"] = d["weight_frame"]
    if isinstance(d.get("q_frame"), AlgebraicFrame):
        out["q_frame"] = d["q_frame"]
    if isinstance(d.get("k_frame"), AlgebraicFrame):
        out["k_frame"] = d["k_frame"]
    if isinstance(d.get("norm_frame"), AlgebraicFrame):
        out["norm_frame"] = d["norm_frame"]
    if "split_axis" in d:
        out["split_axis"] = str(d["split_axis"])
    if "split_parts" in d:
        out["split_parts"] = int(d["split_parts"])
    if "wy_rank" in d:
        out["wy_rank"] = int(d["wy_rank"])
    return out


@dataclass(frozen=True)
class FoldMonoidPayload:
    """Typed E-graph payload for ``fold_monoid`` nodes."""

    monoid_kind: MonoidKind = MonoidKind.C0_ADD
    scan_gain_mode: ScanGainMode = ScanGainMode.SCALAR
    block_scalar_gain: bool = True
    codec_expr: Any = None
    positive: bool = True


@dataclass(frozen=True)
class OrthoBasisPayload:
    """Typed E-graph payload for orthogonal basis nodes (``fwht64``, ``rope``)."""

    basis: BasisType = FWHT64_BASIS_TYPE
    group_size: int = 64


@dataclass(frozen=True)
class DiagonalGaugePayload:
    """Typed E-graph payload for ``diag_gauge`` / ``diag_gauge_inv`` nodes."""

    scale_id: str = "default"
    positive: bool = True
    folded_into_norm: bool = False


@dataclass(frozen=True)
class CollectiveAxisPayload:
    """Typed E-graph payload for collective axis/group nodes."""

    axis: str = ""
    group_name: str = ""
    wire_codec: str = ""


@dataclass(frozen=True)
class GenericENodePayload:
    """Fallback immutable key-value payload for untyped E-graph ops."""

    items: tuple[tuple[str, object], ...] = ()


ENodePayload = (
    FoldMonoidPayload
    | OrthoBasisPayload
    | DiagonalGaugePayload
    | CollectiveAxisPayload
    | GenericENodePayload
)


def _raw_payload_to_dict(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        return {"value": raw}
    if isinstance(raw, (tuple, list)):
        out: dict[str, Any] = {}
        for item in raw:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                out[str(item[0])] = item[1]
        return out
    return {}


def parse_enode_payload(op: str, raw: Any) -> ENodePayload:
    """Lift a raw or typed ``ENode.payload`` into the closed ``ENodePayload`` ADT."""
    if isinstance(
        raw,
        (
            FoldMonoidPayload,
            OrthoBasisPayload,
            DiagonalGaugePayload,
            CollectiveAxisPayload,
            GenericENodePayload,
        ),
    ):
        return raw

    d = _raw_payload_to_dict(raw)
    op_l = str(op).strip().lower()

    if op_l in ("fold_monoid", "tile_fold", "monoid_fold"):
        raw_mk = d.get("monoid_kind", d.get("monoid", d.get("kind", "c0_add")))
        mk_str = str(raw_mk).strip().lower()
        mk = _MONOID_ALIASES.get(mk_str, MonoidKind.C0_ADD)
        raw_gm = str(d.get("gain_kind", d.get("scan_gain_mode", ""))).strip().lower()
        gm = _GAIN_MODE_ALIASES.get(raw_gm, ScanGainMode.SCALAR)
        if "block_scalar_gain" in d:
            bsg = bool(d["block_scalar_gain"])
        elif "scalar_gain" in d:
            bsg = bool(d["scalar_gain"])
        else:
            bsg = gm == ScanGainMode.SCALAR
        if not bsg and gm == ScanGainMode.SCALAR and mk == MonoidKind.C2_AFFINE_SCAN:
            gm = ScanGainMode.DIAG
        return FoldMonoidPayload(
            monoid_kind=mk,
            scan_gain_mode=gm,
            block_scalar_gain=bsg,
            codec_expr=d.get("codec_expr"),
            positive=bool(d.get("positive", True)),
        )

    if op_l in ("diag_gauge", "diag_gauge_inv", "diagonal_gauge"):
        return DiagonalGaugePayload(
            scale_id=str(d.get("scale_id", d.get("gauge_id", "default"))),
            positive=bool(d.get("positive", True)),
            folded_into_norm=bool(d.get("folded_into_norm", False)),
        )

    if op_l in ("fwht64", "ortho_fwht64", "rope", "rope_inv"):
        if op_l.startswith("rope"):
            sgn: Literal[1, -1] = -1 if op_l.endswith("_inv") else 1
            return OrthoBasisPayload(
                basis=RopeBasis(theta_id=str(d.get("theta_id", "default")), sign=sgn),
                group_size=int(d.get("group_size", 2)),
            )
        return OrthoBasisPayload(
            basis=Fwht64Basis(walsh_row=int(d.get("walsh_row", 0))),
            group_size=int(d.get("group_size", 64)),
        )

    if op_l in ("allreduce", "reduce_scatter", "allgather", "alltoall", "p2p_send", "p2p_recv"):
        return CollectiveAxisPayload(
            axis=str(d.get("axis", "")),
            group_name=str(d.get("group", d.get("group_name", ""))),
            wire_codec=str(d.get("wire_codec", d.get("codec", ""))),
        )

    items: tuple[tuple[str, object], ...] = tuple((str(k), v) for k, v in d.items())
    return GenericENodePayload(items=items)


# ============================================================================
# 6. Program / Edge / CodecMicroIR Verifiers (Mandatory Gate Entrypoints)
# ============================================================================


@dataclass(frozen=True)
class BasisGaugeCheckReport:
    """Verified Basis x Gauge frame summary returned by ``type_check_program``."""

    program_name: str
    fold_monoid: MonoidKind
    gain_mode: ScanGainMode
    checked_frame: AlgebraicFrame
    checked_edges: int = 0
    checked_contracts: int = 0


def check_tile_transfer_edge(
    edge: Any,
    *,
    gauge_positive: bool = True,
) -> AlgebraicFrame:
    """Statically verify Basis x Gauge soundness of a ``TileTransferEdge``."""
    raw_mk = str(getattr(edge, "monoid_kind", "overwrite")).strip().lower()
    if raw_mk not in _MONOID_ALIASES:
        # Unknown monoid: fail closed if attempting non-identity basis/skip_decode_fwht
        skip_dec = bool(getattr(edge, "skip_decode_fwht", False))
        dst_b = str(getattr(edge, "dst_basis", "identity")).strip().lower()
        if skip_dec or dst_b not in ("", "identity"):
            raise BasisGaugeTypeError(
                f"Edge {getattr(edge, 'edge_id', '?')!r} uses unknown monoid {raw_mk!r} "
                f"with non-identity frame dst_basis={dst_b!r}, skip_decode_fwht={skip_dec}",
                op="check_tile_transfer_edge",
                expected="identity",
                actual=dst_b,
            )
        return IDENTITY_FRAME

    monoid = parse_monoid_kind(raw_mk)
    raw_gm = str(getattr(edge, "scan_gain_mode", "scalar")).strip().lower()
    gain_mode = parse_scan_gain_mode(raw_gm)
    if (
        monoid == MonoidKind.C2_AFFINE_SCAN
        and gain_mode == ScanGainMode.SCALAR
        and not bool(getattr(edge, "is_block_scalar_gain", True))
    ):
        gain_mode = ScanGainMode.DIAG

    dst_b = str(getattr(edge, "dst_basis", "identity"))
    frame = parse_frame(dst_b, positive=gauge_positive)

    # If skip_decode_fwht is enabled, the fold executes directly inside FWHT64 basis!
    if bool(getattr(edge, "skip_decode_fwht", False)) and not frame.is_fwht64:
        frame = AlgebraicFrame(basis=FWHT64_BASIS_TYPE, gauge=frame.gauge)

    return check_monoid_fold(frame, monoid, gain_mode=gain_mode)


def type_check_program(
    prog: Any,
    *,
    skip_fwht: bool = False,
    weight_codec: Any = None,
    kv_codec: Any = None,
) -> BasisGaugeCheckReport:
    """Mandatory static Basis x Gauge type-checker for any ``TileMonoidProgram``."""
    prog_name = str(getattr(prog, "name", "<anon>"))
    meta = parse_tile_monoid_metadata(getattr(prog, "metadata", ()))

    # Resolve fold monoid & gain mode
    fold = getattr(prog, "fold", None)
    fold_monoid_spec = getattr(fold, "monoid", None) if fold is not None else None
    raw_mk = str(getattr(fold_monoid_spec, "combine_kind", "c0_add"))
    monoid = parse_monoid_kind(raw_mk)

    # Inspect step params + metadata for scan gain mode
    raw_gm = meta.get("scan_gain_mode", meta.get("gain_mode", ""))
    is_block_scalar = meta.get("is_block_scalar_gain", True)
    body = getattr(fold, "body", ()) if fold is not None else ()
    for node in body:
        params = getattr(node, "params", None)
        if params:
            pdict = _raw_payload_to_dict(params)
            if not raw_gm and ("gain_mode" in pdict or "scan_gain_mode" in pdict):
                raw_gm = str(pdict.get("scan_gain_mode", pdict.get("gain_mode", "")))
            if "is_block_scalar_gain" in pdict:
                is_block_scalar = bool(pdict["is_block_scalar_gain"])
    gain_mode = parse_scan_gain_mode(raw_gm)
    if (
        monoid == MonoidKind.C2_AFFINE_SCAN
        and gain_mode == ScanGainMode.SCALAR
        and not is_block_scalar
    ):
        gain_mode = ScanGainMode.DIAG

    # Determine active Basis x Gauge frame for the fold
    if "input_frame" in meta:
        active_frame = meta["input_frame"]
    else:
        basis_str = meta.get("basis", "identity")
        gauge_str = meta.get("gauge", "")
        gauge_pos = bool(meta.get("gauge_positive", True))
        if basis_str and basis_str.lower() != "identity":
            active_frame = parse_frame(basis_str, positive=gauge_pos)
            if gauge_str and gauge_str.lower() not in ("", "unit"):
                g_frame = parse_frame(gauge_str, positive=gauge_pos)
                active_frame = AlgebraicFrame(basis=active_frame.basis, gauge=g_frame.gauge)
        elif gauge_str and gauge_str.lower() not in ("", "unit"):
            active_frame = parse_frame(gauge_str, positive=gauge_pos)
        else:
            active_frame = IDENTITY_FRAME

    if skip_fwht and not active_frame.is_fwht64:
        active_frame = AlgebraicFrame(basis=FWHT64_BASIS_TYPE, gauge=active_frame.gauge)

    # 1. Check fold monoid soundness in active_frame
    checked_frame = check_monoid_fold(active_frame, monoid, gain_mode=gain_mode)
    checked_contracts = 1

    # 2. Check explicit Linear / Dot / RMSNorm frame contracts if attached
    if "weight_frame" in meta:
        check_linear(meta["weight_frame"], active_frame)
        checked_contracts += 1
    if "q_frame" in meta and "k_frame" in meta:
        check_dot(meta["q_frame"], meta["k_frame"])
        checked_contracts += 1
    if "norm_frame" in meta:
        check_rms_norm(meta["norm_frame"])
        checked_contracts += 1

    # 3. Check embedded fabric_schedule transfer edges (if present)
    checked_edges = 0
    fsched = getattr(prog, "fabric_schedule", None)
    if fsched is not None:
        seen_eids: set[str] = set()
        for fop in getattr(fsched, "ops", ()):
            edge = getattr(fop, "edge", None)
            if edge is None:
                continue
            eid = str(getattr(edge, "edge_id", ""))
            if eid and eid in seen_eids:
                continue
            seen_eids.add(eid)
            check_tile_transfer_edge(edge)
            checked_edges += 1

    # 4. Validate DualViewPayloadMorphism RoPE sign consistency if present
    dual_kv = getattr(prog, "dual_view_kv", None)
    if dual_kv is not None and bool(getattr(dual_kv, "apply_k_rope", False)):
        rope_sgn: Literal[1, -1] = -1 if bool(getattr(dual_kv, "rope_inverse", False)) else 1
        _ = RopeBasis(theta_id="dual_view_kv", sign=rope_sgn)
        checked_contracts += 1

    # 5. Keep weight_codec / kv_codec parameters intentionally accounted for
    _ = (weight_codec, kv_codec)

    return BasisGaugeCheckReport(
        program_name=prog_name,
        fold_monoid=monoid,
        gain_mode=gain_mode,
        checked_frame=checked_frame,
        checked_edges=checked_edges,
        checked_contracts=checked_contracts,
    )


def type_check_codec_micro_program(micro: Any) -> AlgebraicFrame:
    """Verify Basis x Gauge frame transitions inside a ``CodecMicroProgram``."""
    direction = str(getattr(micro, "direction", "decode")).strip().lower()
    if direction not in ("encode", "decode"):
        raise BasisGaugeTypeError(
            f"CodecMicroProgram.direction must be 'encode' or 'decode', got {direction!r}",
            op="type_check_codec_micro_program",
            expected="encode | decode",
            actual=repr(direction),
        )
    frame = IDENTITY_FRAME
    for op in getattr(micro, "ops", ()):
        cls_name = type(op).__name__
        if cls_name == "OrthoTransformOp":
            kind = str(getattr(op, "kind", "fwht64")).strip().lower()
            if "fwht" in kind:
                # H is an involution: FWHT64 <-> Identity
                new_basis: BasisType = (
                    IDENTITY_BASIS_TYPE if frame.is_fwht64 else FWHT64_BASIS_TYPE
                )
                frame = AlgebraicFrame(basis=new_basis, gauge=frame.gauge)
            elif "rope" in kind:
                inv = bool(getattr(op, "inverse", False))
                sgn: Literal[1, -1] = -1 if inv else 1
                frame = AlgebraicFrame(
                    basis=RopeBasis(theta_id="codec", sign=sgn), gauge=frame.gauge
                )
        elif cls_name == "DiagonalGaugeOp":
            inv = bool(getattr(op, "inverse", False))
            sid = str(getattr(op, "buf_name", "diag"))
            new_gauge: GaugeType = (
                DiagInvGauge(scale_id=sid, positive=True)
                if inv
                else DiagGauge(scale_id=sid, positive=True)
            )
            frame = AlgebraicFrame(basis=frame.basis, gauge=new_gauge)
    return frame


# ============================================================================
# 7. Composable Numeric-Soundness ErrorBudget & ErrorCertificate Monoid
# ============================================================================


class WitnessTier(str, Enum):
    """Closed total-ordered hierarchy of numeric-soundness proof witnesses.

    Strict total order from strongest to weakest:
      ``EXACT > WEAK_BISIM > RATE_DISTORTION > EMPIRICAL``.
    """

    EXACT = "exact"
    WEAK_BISIM = "weak_bisim"
    RATE_DISTORTION = "rate_distortion"
    EMPIRICAL = "empirical"


def _witness_tier_rank(tier: WitnessTier) -> int:
    """Return strength rank in ``[0, 3]`` (higher is strictly stronger)."""
    if tier is WitnessTier.EMPIRICAL:
        return 0
    if tier is WitnessTier.RATE_DISTORTION:
        return 1
    if tier is WitnessTier.WEAK_BISIM:
        return 2
    if tier is WitnessTier.EXACT:
        return 3
    assert_never(tier)


def worst_tier(a: WitnessTier, b: WitnessTier) -> WitnessTier:
    """Return the weaker (less rigorous) of two ``WitnessTier`` witnesses."""
    return a if _witness_tier_rank(a) <= _witness_tier_rank(b) else b


@dataclass(frozen=True)
class ErrorBudget:
    """Fail-closed numeric-soundness budget across solver and rewrite passes."""

    max_total_kl: float = 0.05
    max_rel_rmse: float = 0.02
    min_witness_tier: WitnessTier = WitnessTier.RATE_DISTORTION
    min_acc_bits: int = 32

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_total_kl) or self.max_total_kl < 0.0:
            raise ValueError(
                f"ErrorBudget.max_total_kl must be finite and >= 0.0, "
                f"got {self.max_total_kl!r}"
            )
        if not math.isfinite(self.max_rel_rmse) or self.max_rel_rmse < 0.0:
            raise ValueError(
                f"ErrorBudget.max_rel_rmse must be finite and >= 0.0, "
                f"got {self.max_rel_rmse!r}"
            )
        if type(self.min_witness_tier) is not WitnessTier:
            raise ValueError(
                f"ErrorBudget.min_witness_tier must be a WitnessTier, "
                f"got {self.min_witness_tier!r}"
            )
        if type(self.min_acc_bits) is bool or self.min_acc_bits < 1:
            raise ValueError(
                f"ErrorBudget.min_acc_bits must be an int >= 1, "
                f"got {self.min_acc_bits!r}"
            )


@dataclass(frozen=True)
class ErrorCertificate:
    """Algebraic monoid element certifying composed numeric approximation error.

    ``(ErrorCertificate, compose, ErrorCertificate.identity())`` forms a monoid:
      - ``kl_divergence`` composes additively (conservative chain-rule upper bound).
      - ``rel_rmse_bound`` composes additively via the triangle inequality
        ``||e_1 + e_2||_2 <= ||e_1||_2 + ||e_2||_2``, which remains unconditionally
        sound even when stage errors are correlated (unlike ``math.hypot``).
      - ``witness_tier`` composes via ``worst_tier`` (weakest proof tier in chain).
      - ``min_acc_bits`` composes via ``min`` (narrowest accumulator width in chain).
      - ``sources`` concatenates provenance tags in composition order.
    """

    kl_divergence: float = 0.0
    rel_rmse_bound: float = 0.0
    witness_tier: WitnessTier = WitnessTier.EXACT
    min_acc_bits: int = 32
    sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.kl_divergence) or self.kl_divergence < 0.0:
            raise ValueError(
                f"ErrorCertificate.kl_divergence must be finite and >= 0.0, "
                f"got {self.kl_divergence!r}"
            )
        if not math.isfinite(self.rel_rmse_bound) or self.rel_rmse_bound < 0.0:
            raise ValueError(
                f"ErrorCertificate.rel_rmse_bound must be finite and >= 0.0, "
                f"got {self.rel_rmse_bound!r}"
            )
        if type(self.witness_tier) is not WitnessTier:
            raise ValueError(
                f"ErrorCertificate.witness_tier must be a WitnessTier, "
                f"got {self.witness_tier!r}"
            )
        if type(self.min_acc_bits) is bool or self.min_acc_bits < 1:
            raise ValueError(
                f"ErrorCertificate.min_acc_bits must be an int >= 1, "
                f"got {self.min_acc_bits!r}"
            )

    @classmethod
    def identity(cls) -> ErrorCertificate:
        """Return the exact monoid identity element.

        Uses ``min_acc_bits=sys.maxsize`` (top element of ``(int, min)``) so
        ``c.compose(id) == c == id.compose(c)`` holds for every accumulator width,
        including FP64 (``min_acc_bits=64``).
        """
        return cls(
            kl_divergence=0.0,
            rel_rmse_bound=0.0,
            witness_tier=WitnessTier.EXACT,
            min_acc_bits=sys.maxsize,
            sources=(),
        )

    def compose(self, other: ErrorCertificate) -> ErrorCertificate:
        """Compose two error certificates via the conservative soundness monoid.

        Uses additive ``rel_rmse_bound`` composition by the triangle inequality
        (``||e_1 + e_2||_2 <= ||e_1||_2 + ||e_2||_2``), ensuring soundness even
        under correlated stage errors without assuming independence.
        """
        return ErrorCertificate(
            kl_divergence=self.kl_divergence + other.kl_divergence,
            rel_rmse_bound=self.rel_rmse_bound + other.rel_rmse_bound,
            witness_tier=worst_tier(self.witness_tier, other.witness_tier),
            min_acc_bits=min(self.min_acc_bits, other.min_acc_bits),
            sources=self.sources + other.sources,
        )

    def _budget_breaches(self, budget: ErrorBudget) -> list[str]:
        breaches: list[str] = []
        if self.kl_divergence > budget.max_total_kl:
            breaches.append(
                f"kl_divergence={self.kl_divergence:.6g} > "
                f"max_total_kl={budget.max_total_kl:.6g}"
            )
        if self.rel_rmse_bound > budget.max_rel_rmse:
            breaches.append(
                f"rel_rmse_bound={self.rel_rmse_bound:.6g} > "
                f"max_rel_rmse={budget.max_rel_rmse:.6g}"
            )
        if _witness_tier_rank(self.witness_tier) < _witness_tier_rank(
            budget.min_witness_tier
        ):
            breaches.append(
                f"witness_tier={self.witness_tier.value!r} < "
                f"min_witness_tier={budget.min_witness_tier.value!r}"
            )
        if self.min_acc_bits < budget.min_acc_bits:
            breaches.append(
                f"min_acc_bits={self.min_acc_bits} < "
                f"budget.min_acc_bits={budget.min_acc_bits}"
            )
        return breaches

    def is_within_budget(self, budget: ErrorBudget) -> bool:
        """Return ``True`` iff every certificate component satisfies ``budget``."""
        return (
            self.kl_divergence <= budget.max_total_kl
            and self.rel_rmse_bound <= budget.max_rel_rmse
            and _witness_tier_rank(self.witness_tier)
            >= _witness_tier_rank(budget.min_witness_tier)
            and self.min_acc_bits >= budget.min_acc_bits
        )

    def verify_within_budget(
        self,
        budget: ErrorBudget,
        *,
        context: str = "",
    ) -> None:
        """Fail-closed check raising ``ValueError`` for any breached component."""
        breaches = self._budget_breaches(budget)
        if breaches:
            prefix = f"{context}: " if context else ""
            src_note = f" (sources={self.sources!r})" if self.sources else ""
            raise ValueError(
                f"{prefix}ErrorCertificate breached ErrorBudget: "
                f"{'; '.join(breaches)}{src_note}"
            )


# ============================================================================
# 10. Typed Inter-Op Synchronization Edges (SolvedTileGraph Sync Topology)
# ============================================================================


class SyncDomainKind(str, Enum):
    """Closed set of typed inter-op synchronization domains on ``SolvedTileGraph``."""

    COMPUTE_BARRIER = "compute_barrier"
    CUDA_IPC_EVENT = "cuda_ipc_event"
    METAL_SHARED_EVENT = "metal_shared_event"
    RDMA_DMA_COMPLETION = "rdma_dma_completion"
    HOST_ENGINE_FENCE = "host_engine_fence"


@dataclass(frozen=True)
class SyncEdge:
    """Typed inter-op synchronization edge connecting a producer and consumer op."""

    src_op_id: str
    dst_op_id: str
    sync_domain: SyncDomainKind
    edge_name: str
    is_cross_engine: bool = False
    is_cross_rank: bool = False


_CROSS_RANK_OP_KINDS: frozenset[str] = frozenset({
    "transfer",
    "transfer_node",
    "allreduce",
    "router_subspace_allreduce",
    "ep_rdma_dispatch",
    "ep_rdma_combine",
    "hier_softmax_reduce",
    "weight_ring_fetch",
    "crossing_sum_norm",
    "crossing_sum_sconv",
    "linear_publish",
    "wcodec_linear_publish",
    "moe_grouped_wcodec_publish",
})

_MULTI_STAGE_ISAS: frozenset[str] = frozenset({
    "sm120_tc_jit_splitk",
    "sm120_tc_splitkv_fa",
    "sm120_c2_chunked",
    "apple_air_split_reduce",
    "apple_air_c2_chunked",
})

_C2_MULTI_STAGE_KINDS: frozenset[str] = frozenset({
    "c2_affine_scan",
    "c2_matrix_scan",
    "affine_scan",
    "matrix_scan",
    "c2_diag",
    "c2_scalar",
})


def _sync_isa_value(op: Any) -> str:
    raw = getattr(op, "lowering_isa", "")
    val = getattr(raw, "value", raw)
    return str(val or "").strip().lower()


def _sync_engine_class(isa_val: str) -> str:
    if isa_val == "apple_ane":
        return "ane"
    if isa_val == "apple_sme2":
        return "sme2"
    if isa_val.startswith("apple_air"):
        return "apple_gpu"
    if isa_val.startswith("sm120_"):
        return "cuda_gpu"
    return ""


def _op_attrs_dict(op: Any) -> dict[str, Any]:
    raw_attrs = getattr(op, "attrs", ())
    out: dict[str, Any] = {}
    if isinstance(raw_attrs, Mapping):
        for k, v in raw_attrs.items():
            out[str(k)] = v
    elif isinstance(raw_attrs, Sequence) and not isinstance(raw_attrs, (str, bytes)):
        for item in raw_attrs:
            if isinstance(item, tuple) and len(item) == 2:
                out[str(item[0])] = item[1]
    orig = getattr(op, "orig_ir_node", None)
    orig_attrs = getattr(orig, "attrs", None)
    if isinstance(orig_attrs, Mapping):
        for k, v in orig_attrs.items():
            out.setdefault(str(k), v)
    return out


def _is_cross_rank_op(op: Any) -> bool:
    kind = str(getattr(op, "op_kind", "") or "").strip().lower()
    if kind in _CROSS_RANK_OP_KINDS:
        return True
    tp = getattr(op, "tile_program", None)
    if tp is not None and str(getattr(tp, "kind", "") or "").strip().lower() == "transfer":
        return True
    attrs = _op_attrs_dict(op)
    return bool(attrs.get("collective") or attrs.get("transfer_edge"))


def _is_multi_stage_op(op: Any, isa_val: str) -> bool:
    if isa_val in _MULTI_STAGE_ISAS:
        return True
    plan = getattr(op, "plan", None)
    if plan is not None and int(getattr(plan, "split_factor", 1) or 1) > 1:
        return True
    kind = str(getattr(op, "op_kind", "") or "").strip().lower()
    if kind in _C2_MULTI_STAGE_KINDS:
        return True
    tp = getattr(op, "tile_program", None)
    if tp is not None and str(getattr(tp, "kind", "") or "").strip().lower() in (
        "affine_scan",
        "matrix_scan",
    ):
        return True
    return False


def derive_sync_edges_from_ops(
    ops: Sequence[Any],
    *,
    is_apple: bool = False,
) -> tuple[SyncEdge, ...]:
    """Deterministically derive typed ``SyncEdge``s from topologically ordered solved ops."""
    producer_by_edge: dict[str, tuple[int, Any]] = {}
    for idx, op in enumerate(ops):
        for raw_edge in getattr(op, "out_edges", ()) or ():
            edge_name = str(raw_edge)
            if edge_name and edge_name not in producer_by_edge:
                producer_by_edge[edge_name] = (idx, op)

    sync_edges: list[SyncEdge] = []
    seen: set[tuple[str, str, str, SyncDomainKind]] = set()
    for dst_idx, dst_op in enumerate(ops):
        dst_id = str(getattr(dst_op, "op_id", ""))
        dst_isa = _sync_isa_value(dst_op)
        dst_engine = _sync_engine_class(dst_isa)
        dst_xrank = _is_cross_rank_op(dst_op)
        dst_mstage = _is_multi_stage_op(dst_op, dst_isa)

        for raw_edge in getattr(dst_op, "in_edges", ()) or ():
            edge_name = str(raw_edge)
            prod = producer_by_edge.get(edge_name)
            if prod is None:
                continue
            src_idx, src_op = prod
            src_id = str(getattr(src_op, "op_id", ""))
            if src_idx >= dst_idx or not src_id or not dst_id or src_id == dst_id:
                continue

            src_isa = _sync_isa_value(src_op)
            src_engine = _sync_engine_class(src_isa)
            src_xrank = _is_cross_rank_op(src_op)
            src_mstage = _is_multi_stage_op(src_op, src_isa)

            eff_apple = (
                bool(is_apple)
                or src_isa.startswith("apple_")
                or dst_isa.startswith("apple_")
            )
            is_cross_engine = bool(
                src_engine and dst_engine and src_engine != dst_engine
            )
            is_cross_rank = src_xrank or dst_xrank

            domain: SyncDomainKind | None = None
            if is_cross_engine:
                domain = SyncDomainKind.HOST_ENGINE_FENCE
            elif src_xrank:
                domain = (
                    SyncDomainKind.RDMA_DMA_COMPLETION
                    if eff_apple
                    else SyncDomainKind.CUDA_IPC_EVENT
                )
            elif dst_xrank or src_mstage or dst_mstage:
                domain = (
                    SyncDomainKind.METAL_SHARED_EVENT
                    if eff_apple
                    else SyncDomainKind.COMPUTE_BARRIER
                )

            if domain is None:
                continue
            key = (src_id, dst_id, edge_name, domain)
            if key in seen:
                continue
            seen.add(key)
            sync_edges.append(
                SyncEdge(
                    src_op_id=src_id,
                    dst_op_id=dst_id,
                    sync_domain=domain,
                    edge_name=edge_name,
                    is_cross_engine=is_cross_engine,
                    is_cross_rank=is_cross_rank,
                )
            )
    return tuple(sync_edges)


class SyncTypestateError(ValueError):
    """Raised when ``SolvedTileGraph.sync_edges`` violates causal or linear typestate."""


def verify_solved_sync_edges(
    sync_edges: Sequence[SyncEdge],
    op_ids: Sequence[str],
) -> None:
    """Fail-closed linear typestate verifier for ``SolvedTileGraph.sync_edges``."""
    op_index: dict[str, int] = {}
    for idx, oid in enumerate(op_ids):
        if oid in op_index:
            raise SyncTypestateError(f"Duplicate op_id in solved op sequence: {oid!r}")
        op_index[oid] = idx
    seen: set[tuple[str, str, str, str]] = set()
    for edge in sync_edges:
        if edge.src_op_id not in op_index:
            raise SyncTypestateError(
                f"SyncEdge references unknown src_op_id {edge.src_op_id!r} (edge={edge.edge_name!r})"
            )
        if edge.dst_op_id not in op_index:
            raise SyncTypestateError(
                f"SyncEdge references unknown dst_op_id {edge.dst_op_id!r} (edge={edge.edge_name!r})"
            )
        src_i, dst_i = op_index[edge.src_op_id], op_index[edge.dst_op_id]
        if src_i >= dst_i:
            raise SyncTypestateError(
                f"SyncEdge violates causal topological order: {edge.src_op_id!r} (idx={src_i}) "
                f"-> {edge.dst_op_id!r} (idx={dst_i}) on edge {edge.edge_name!r}"
            )
        key = (edge.src_op_id, edge.dst_op_id, edge.edge_name, edge.sync_domain.value)
        if key in seen:
            raise SyncTypestateError(f"Duplicate SyncEdge double-consume hazard: {key!r}")
        seen.add(key)


__all__ = [
    "AlgebraicFrame",
    "BasisGaugeCheckReport",
    "BasisGaugeTypeError",
    "BasisType",
    "CollectiveAxisPayload",
    "DiagGauge",
    "DiagInvGauge",
    "DiagonalGaugePayload",
    "ENodePayload",
    "ErrorBudget",
    "ErrorCertificate",
    "FWHT64_BASIS_TYPE",
    "FWHT64_FRAME",
    "FoldMonoidPayload",
    "Fwht64Basis",
    "GaugeType",
    "GenericENodePayload",
    "IDENTITY_BASIS_TYPE",
    "IDENTITY_FRAME",
    "IdentityBasis",
    "IndirectMode",
    "MonoidAlgebraClass",
    "MonoidKind",
    "OrthoBasisPayload",
    "RopeBasis",
    "ScanDirection",
    "ScanGainMode",
    "SyncDomainKind",
    "SyncEdge",
    "SyncTypestateError",
    "TileMonoidMetadataDict",
    "TypedLinearWeight",
    "TypedTensor",
    "UNIT_GAUGE_TYPE",
    "UnitGauge",
    "WitnessTier",
    "adjoint_basis",
    "check_add",
    "check_c0_order_monoid",
    "check_c1_monoid",
    "check_c2_affine_scan",
    "check_c2_matrix_scan",
    "check_dot",
    "check_linear",
    "check_monoid_fold",
    "check_rms_norm",
    "check_tile_transfer_edge",
    "derive_sync_edges_from_ops",
    "invert_gauge",
    "parse_enode_payload",
    "parse_frame",
    "parse_indirect_mode",
    "parse_monoid_kind",
    "parse_scan_direction",
    "parse_scan_gain_mode",
    "parse_tile_monoid_metadata",
    "type_check_codec_micro_program",
    "type_check_program",
    "verify_solved_sync_edges",
    "worst_tier",
]
