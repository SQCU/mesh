# SPDX-License-Identifier: Apache-2.0
"""Algebraic hardware tile geometry and KV slot byte layout for MeshIR.

Solves head-dimension and K-dimension layout algebraically for every positive
integer multiple of the AOT hardware tile quantum (``MESH_TILE_QUANTUM = 64``)
rather than hardcoding finite head-dimension whitelists or byte tables.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .hardware_model import (
    HwOperand,
    M5_ULTRA_NODE,
    NODE_REGISTRY,
    NodeArch,
    RTX_5090_NODE,
    get_node_arch,
)

MESH_TILE_QUANTUM: int = 64
_SUPPORTED_KV_BITS: tuple[int, ...] = (4, 6, 8, 16)

ROPE_LAYOUT_PROPORTIONAL_NEOX: str = "proportional_neox"
ROPE_LAYOUT_CONTIGUOUS_NEOX: str = "contiguous_neox"
ROPE_LAYOUT_INTERLEAVED: str = "interleaved"

ROPE_LAYOUT_TO_CODE: dict[str, int] = {
    ROPE_LAYOUT_PROPORTIONAL_NEOX: 0,
    ROPE_LAYOUT_CONTIGUOUS_NEOX: 1,
    ROPE_LAYOUT_INTERLEAVED: 2,
}
ROPE_CODE_TO_LAYOUT: dict[int, str] = {
    code: name for name, code in ROPE_LAYOUT_TO_CODE.items()
}
_ROPE_LAYOUT_ALIASES: dict[str, str] = {
    "proportional_neox": ROPE_LAYOUT_PROPORTIONAL_NEOX,
    "proportional": ROPE_LAYOUT_PROPORTIONAL_NEOX,
    "gemma4_neox": ROPE_LAYOUT_PROPORTIONAL_NEOX,
    "contiguous_neox": ROPE_LAYOUT_CONTIGUOUS_NEOX,
    "neox": ROPE_LAYOUT_CONTIGUOUS_NEOX,
    "interleaved": ROPE_LAYOUT_INTERLEAVED,
    "gptj": ROPE_LAYOUT_INTERLEAVED,
    "gpt_j": ROPE_LAYOUT_INTERLEAVED,
}


def normalize_rope_layout(layout: str | int | None) -> str:
    """Normalize a RoPE layout name or integer code to its canonical identifier.

    Args:
        layout: Canonical layout string, accepted alias, integer code
            (``0=proportional_neox``, ``1=contiguous_neox``, ``2=interleaved``),
            or ``None`` (defaults to ``"proportional_neox"``).

    Returns:
        Canonical RoPE layout string.

    Raises:
        ValueError: If ``layout`` is not a recognized RoPE layout.
    """
    if layout is None:
        return ROPE_LAYOUT_PROPORTIONAL_NEOX
    if isinstance(layout, bool):
        raise ValueError(f"Unsupported rope_layout={layout!r}")
    if isinstance(layout, int):
        if layout not in ROPE_CODE_TO_LAYOUT:
            raise ValueError(
                f"Unsupported rope_layout code={layout!r}; expected one of "
                f"{sorted(ROPE_CODE_TO_LAYOUT)}"
            )
        return ROPE_CODE_TO_LAYOUT[layout]
    if isinstance(layout, str):
        key = layout.strip().lower().replace("-", "_")
        if key in _ROPE_LAYOUT_ALIASES:
            return _ROPE_LAYOUT_ALIASES[key]
    raise ValueError(
        f"Unsupported rope_layout={layout!r}; expected one of "
        f"{tuple(ROPE_LAYOUT_TO_CODE)}"
    )


@dataclass(frozen=True)
class HardwareTileAlgebra:
    """Hardware MMA, warp, cacheline, and FWHT tile geometry for a target.

    Attributes:
        target: Canonical compiler target identifier.
        mma_m: Hardware MMA tile M dimension.
        mma_n: Hardware MMA tile N dimension.
        mma_k_bf16: Hardware MMA tile K dimension for BF16/FP16 operands.
        mma_k_fp8: Hardware MMA tile K dimension for FP8/INT8 operands.
        mma_k_nvfp4: Hardware MMA tile K dimension for NVFP4/E2M1 operands.
        warp_size: Execution lanes per warp / simdgroup.
        fwht_quantum: Minimum algebraic tile multiple (exact LCM of MMA K,
            cacheline alignment, and warp-register FWHT-64).
        cacheline_bytes: Hardware L2/memory transaction cacheline size in bytes.
        max_grid_y: Maximum grid Y launch dimension on the target.
    """

    target: str
    mma_m: int
    mma_n: int
    mma_k_bf16: int
    mma_k_fp8: int
    mma_k_nvfp4: int
    warp_size: int
    fwht_quantum: int
    cacheline_bytes: int
    max_grid_y: int

    @classmethod
    def from_node_arch(cls, target: str | NodeArch) -> HardwareTileAlgebra:
        """Derive ``HardwareTileAlgebra`` directly from a declarative ``NodeArch``."""
        node = get_node_arch(target)
        cu = node.primary_cu
        m_bf16 = cu.mma_for(HwOperand.BF16) or cu.mma_for(HwOperand.F16)
        m_fp8 = cu.mma_for(HwOperand.FP8) or cu.mma_for(HwOperand.I8) or m_bf16
        m_fp4 = cu.mma_for(HwOperand.FP4) or m_fp8 or m_bf16
        return cls(
            target=node.sku_id,
            mma_m=m_bf16.tile_m if m_bf16 else 8,
            mma_n=m_bf16.tile_n if m_bf16 else 8,
            mma_k_bf16=m_bf16.tile_k if m_bf16 else 8,
            mma_k_fp8=m_fp8.tile_k if m_fp8 else 8,
            mma_k_nvfp4=m_fp4.tile_k if m_fp4 else 8,
            warp_size=cu.warp_size,
            fwht_quantum=node.fwht_quantum,
            cacheline_bytes=cu.cacheline_bytes,
            max_grid_y=node.max_grid_dims[1],
        )


SM120_TILE_ALGEBRA = HardwareTileAlgebra.from_node_arch(RTX_5090_NODE)

AS5_METAL4_TILE_ALGEBRA = HardwareTileAlgebra(
    target="as5_metal4",
    mma_m=8,
    mma_n=8,
    mma_k_bf16=8,
    mma_k_fp8=8,
    mma_k_nvfp4=8,
    warp_size=M5_ULTRA_NODE.primary_cu.warp_size,
    fwht_quantum=M5_ULTRA_NODE.fwht_quantum,
    cacheline_bytes=M5_ULTRA_NODE.primary_cu.cacheline_bytes,
    max_grid_y=M5_ULTRA_NODE.max_grid_dims[1],
)


def _check_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def is_tile_multiple(dim: int, quantum: int = MESH_TILE_QUANTUM) -> bool:
    """Return True iff ``dim`` is a positive multiple of ``quantum``.

    Args:
        dim: Dimension to test (e.g. ``head_dim`` or ``k_dim``).
        quantum: Positive hardware tile quantum (default: 64).

    Returns:
        True when ``dim > 0``, ``quantum > 0``, and ``dim % quantum == 0``.
    """
    if (
        isinstance(dim, bool)
        or not isinstance(dim, int)
        or isinstance(quantum, bool)
        or not isinstance(quantum, int)
    ):
        return False
    return quantum > 0 and dim > 0 and (dim % quantum) == 0


def require_tile_multiple(
    dim: int,
    quantum: int = MESH_TILE_QUANTUM,
    *,
    name: str = "head_dim",
) -> int:
    """Validate that ``dim`` is a positive multiple of ``quantum``.

    Args:
        dim: Dimension to validate.
        quantum: Positive hardware tile quantum (default: 64).
        name: Dimension name for diagnostic error messages.

    Returns:
        Number of tile blocks ``dim // quantum``.

    Raises:
        ValueError: If ``quantum <= 0``, ``dim <= 0``, or ``dim % quantum != 0``.
    """
    q = _check_positive_int(quantum, name="quantum")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or (dim % q) != 0:
        raise ValueError(f"{name}={dim!r} must be a positive multiple of {q}")
    return dim // q


def kv_half_data_bytes(
    head_dim: int,
    bits: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return packed payload bytes for one KV vector (K or V) of ``head_dim``.

    Args:
        head_dim: Head dimension (positive multiple of ``quantum``).
        bits: Quantized element width in ``{4, 6, 8, 16}``.
        quantum: Tile block size in elements (default: 64).

    Returns:
        Exact packed payload byte count (``32/48/64/128 * n_blocks`` at Q=64).

    Raises:
        ValueError: On non-multiple ``head_dim`` or unsupported ``bits``.
    """
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if isinstance(bits, bool) or bits not in _SUPPORTED_KV_BITS:
        raise ValueError(
            f"Unsupported KV bits={bits!r}; supported={_SUPPORTED_KV_BITS}"
        )
    if (quantum * bits) % 8 != 0:
        raise ValueError(
            f"quantum={quantum} with bits={bits} is not byte-aligned per block"
        )
    return ((quantum * bits) // 8) * n_blocks


def kv_half_scale_bytes(
    head_dim: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return FP16 scale trailer bytes (one ``__half`` per block) for one KV vector.

    Args:
        head_dim: Head dimension (positive multiple of ``quantum``).
        quantum: Tile block size in elements (default: 64).

    Returns:
        Exact scale trailer byte count (``2 * n_blocks``).
    """
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    return 2 * n_blocks


def kv_half_bytes(
    head_dim: int,
    bits: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return total packed data + FP16 scale bytes for one KV vector.

    At ``quantum=64``: ``34 * n_blocks`` for 4-bit (136 B at ``head_dim=256``),
    ``50 * n_blocks`` for 6-bit (200 B at ``head_dim=256``, 400 B at 512).

    Args:
        head_dim: Head dimension (positive multiple of ``quantum``).
        bits: Quantized element width in ``{4, 6, 8, 16}``.
        quantum: Tile block size in elements (default: 64).

    Returns:
        Total byte footprint of one quantized KV vector.
    """
    return kv_half_data_bytes(head_dim, bits, quantum=quantum) + kv_half_scale_bytes(
        head_dim, quantum=quantum
    )


def sw_had_slot_bytes(
    head_dim: int,
    k_bits: int,
    v_bits: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return per-(token, kv_head) bytes for sliding-window Hadamard K+V slots.

    At ``head_dim=256, quantum=64``:
      - ``(4, 4)`` -> 272 B
      - ``(6, 4)`` -> 336 B
      - ``(6, 6)`` -> 400 B

    Args:
        head_dim: Head dimension (positive multiple of ``quantum``).
        k_bits: Key quantization width in ``{4, 6, 8, 16}``.
        v_bits: Value quantization width in ``{4, 6, 8, 16}``.
        quantum: Tile block size in elements (default: 64).

    Returns:
        Combined K + V slot byte footprint.
    """
    return kv_half_bytes(head_dim, k_bits, quantum=quantum) + kv_half_bytes(
        head_dim, v_bits, quantum=quantum
    )


def keqv_had6_slot_bytes(
    head_dim: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return per-(token, kv_head) bytes for single-vector ``keqv_had6`` slots.

    At ``head_dim=512, quantum=64``: exact 400 B.

    Args:
        head_dim: Head dimension (positive multiple of ``quantum``).
        quantum: Tile block size in elements (default: 64).

    Returns:
        Slot byte footprint for ``keqv_had6``.
    """
    return kv_half_bytes(head_dim, 6, quantum=quantum)


@dataclass(frozen=True)
class FractionalRoPEGeometry:
    """Exact block-level rotary/NoPE tile geometry for fractional RoPE.

    Attributes:
        head_dim: Total head dimension (positive multiple of ``quantum``).
        rotary_dim: Even rotary dimension in ``[0, head_dim]``.
        rope_layout: Canonical RoPE pairing layout string.
        rope_layout_code: Integer ABI code (0/1/2) for ``rope_layout``.
        quantum: Hardware tile block quantum (default: 64).
        n_blocks: Total ``quantum``-element blocks (``head_dim // quantum``).
        rotary_block_mask: Bitmask of blocks overlapping any rotary dimension.
        n_rotary_blocks: Number of rotary blocks (popcount of mask).
        n_nope_blocks: Number of pure non-rotary blocks.
        rotary_block_indices: Sorted block indices with at least one rotary dim.
        nope_block_indices: Sorted block indices with zero rotary dims.
        keqv_bs46_bytes: Per-(token, kv_head) byte size for ``keqv_bs46``.
        keqv_had6_bytes: Per-(token, kv_head) byte size for ``keqv_had6``.
    """

    head_dim: int
    rotary_dim: int
    rope_layout: str
    rope_layout_code: int
    quantum: int
    n_blocks: int
    rotary_block_mask: int
    n_rotary_blocks: int
    n_nope_blocks: int
    rotary_block_indices: tuple[int, ...]
    nope_block_indices: tuple[int, ...]
    keqv_bs46_bytes: int
    keqv_had6_bytes: int

    def is_rotary_dim(self, d: int) -> bool:
        """Return True iff head dimension index ``d`` receives RoPE rotation."""
        if d < 0 or d >= self.head_dim or self.rotary_dim <= 0:
            return False
        if self.rope_layout == ROPE_LAYOUT_PROPORTIONAL_NEOX:
            half_rot = self.rotary_dim // 2
            half_hd = self.head_dim // 2
            return d < half_rot or (half_hd <= d < half_hd + half_rot)
        return d < self.rotary_dim


def fractional_rope_geometry(
    head_dim: int,
    rotary_dim: int,
    rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> FractionalRoPEGeometry:
    """Compute exact rotary/NoPE tile block geometry for fractional RoPE.

    Supports full RoPE (``rotary_dim == head_dim``), NoPE (``rotary_dim == 0``),
    and arbitrary even sub-quantum fractional RoPE (e.g. ``rotary_dim=32`` on
    ``head_dim=128``) across all three canonical layouts.

    Args:
        head_dim: Total head dimension (positive multiple of ``quantum``).
        rotary_dim: Even rotary dimension in ``[0, head_dim]``.
        rope_layout: Canonical layout string or ABI code (0/1/2).
        quantum: Hardware tile quantum (default: 64).

    Returns:
        Frozen ``FractionalRoPEGeometry`` describing block masks and slot bytes.

    Raises:
        ValueError: On invalid ``head_dim``, ``rotary_dim``, or ``rope_layout``.
    """
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if (
        isinstance(rotary_dim, bool)
        or not isinstance(rotary_dim, int)
        or rotary_dim < 0
        or rotary_dim > head_dim
        or (rotary_dim % 2) != 0
    ):
        raise ValueError(
            f"rotary_dim={rotary_dim!r} must be an even integer in [0, {head_dim}]"
        )
    layout = normalize_rope_layout(rope_layout)
    layout_code = ROPE_LAYOUT_TO_CODE[layout]

    mask = 0
    if rotary_dim > 0:
        if layout == ROPE_LAYOUT_PROPORTIONAL_NEOX:
            half_rot = rotary_dim // 2
            half_hd = head_dim // 2
            for b in range(0, (half_rot - 1) // quantum + 1):
                mask |= 1 << b
            for b in range(
                half_hd // quantum, (half_hd + half_rot - 1) // quantum + 1
            ):
                mask |= 1 << b
        else:
            for b in range(0, (rotary_dim - 1) // quantum + 1):
                mask |= 1 << b

    rot_indices = tuple(b for b in range(n_blocks) if (mask >> b) & 1)
    nope_indices = tuple(b for b in range(n_blocks) if not ((mask >> b) & 1))
    n_rot = len(rot_indices)
    n_nope = len(nope_indices)
    block_6b = kv_half_bytes(quantum, 6, quantum=quantum)
    block_4b = kv_half_bytes(quantum, 4, quantum=quantum)
    return FractionalRoPEGeometry(
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope_layout=layout,
        rope_layout_code=layout_code,
        quantum=quantum,
        n_blocks=n_blocks,
        rotary_block_mask=mask,
        n_rotary_blocks=n_rot,
        n_nope_blocks=n_nope,
        rotary_block_indices=rot_indices,
        nope_block_indices=nope_indices,
        keqv_bs46_bytes=block_6b * n_rot + block_4b * n_nope,
        keqv_had6_bytes=block_6b * n_blocks,
    )


def keqv_bs46_slot_bytes(
    head_dim: int,
    rotary_dim: int,
    *,
    rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return per-(token, kv_head) bytes for block-split 4b/6b ``keqv_bs46`` slots.

    Rotary-overlapping blocks use 6-bit Hadamard (``50 B/block`` at Q=64) and
    pure non-rotary blocks use 4-bit Hadamard (``34 B/block`` at Q=64).
    At ``head_dim=512, rotary_dim=128, rope_layout="proportional_neox"``:
    ``50 * 2 + 34 * 6 = 304 B``.

    Args:
        head_dim: Total head dimension (positive multiple of ``quantum``).
        rotary_dim: Even rotary dimension in ``[0, head_dim]`` (supports
            sub-quantum fractional values such as ``32`` on ``128``).
        rope_layout: RoPE pairing layout (default: ``"proportional_neox"``).
        quantum: Tile block size in elements (default: 64).

    Returns:
        Slot byte footprint for ``keqv_bs46``.

    Raises:
        ValueError: If ``head_dim``, ``rotary_dim``, or ``rope_layout`` is invalid.
    """
    return fractional_rope_geometry(
        head_dim, rotary_dim, rope_layout, quantum=quantum
    ).keqv_bs46_bytes


def kv_slot_bytes(
    codec_id: str,
    head_dim: int,
    *,
    rotary_dim: int | None = None,
    rope_layout: str | int = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return exact per-(token, kv_head) slot bytes for any canonical KV codec.

    Args:
        codec_id: Canonical or short KV codec name (``sw_had4``, ``sw_had6``,
            ``sw_k6v4``, ``keqv_had6``, ``keqv_bs46``, ``keqv_kalomaze``,
            ``keqv_fp8``, ``keqv_bf16``, ``fp8``, ``bf16``, or ``*_v1`` forms).
        head_dim: Head dimension (positive multiple of ``quantum``).
        rotary_dim: Optional rotary dimension for ``keqv_bs46``. When omitted,
            defaults to ``head_dim // 4`` if that is a positive multiple of
            ``quantum``, otherwise ``quantum``.
        rope_layout: RoPE pairing layout for ``keqv_bs46`` (default:
            ``"proportional_neox"``).
        quantum: Tile block size in elements (default: 64).

    Returns:
        Exact slot byte count for ``(codec_id, head_dim)``.

    Raises:
        ValueError: On unsupported ``codec_id`` or invalid dimensions.
    """
    n_blocks = require_tile_multiple(head_dim, quantum, name="head_dim")
    if codec_id in ("sw_had4", "sw_had4_v1"):
        return sw_had_slot_bytes(head_dim, 4, 4, quantum=quantum)
    if codec_id in ("sw_had6", "sw_had6_v1"):
        return sw_had_slot_bytes(head_dim, 6, 6, quantum=quantum)
    if codec_id in ("sw_k6v4", "sw_k6v4_v1"):
        return sw_had_slot_bytes(head_dim, 6, 4, quantum=quantum)
    if codec_id in ("keqv_had6", "keqv_had6_v1"):
        return keqv_had6_slot_bytes(head_dim, quantum=quantum)
    if codec_id in ("keqv_bs46", "keqv_bs46_v1"):
        if rotary_dim is None:
            quarter = head_dim // 4
            eff_rot = quarter if (quarter > 0 and (quarter % quantum) == 0) else quantum
        else:
            eff_rot = rotary_dim
        return keqv_bs46_slot_bytes(
            head_dim, eff_rot, rope_layout=rope_layout, quantum=quantum
        )
    if codec_id in ("keqv_kalomaze", "keqv_kalomaze_v1"):
        # 4-bit Kalomaze/RVQ payload + 1-byte per-block header/scale (33 B/blk at Q=64).
        return kv_half_data_bytes(head_dim, 4, quantum=quantum) + n_blocks
    if codec_id == "keqv_fp8":
        return head_dim
    if codec_id == "keqv_bf16":
        return 2 * head_dim
    if codec_id == "fp8":
        return 2 * head_dim
    if codec_id == "bf16":
        return 4 * head_dim
    raise ValueError(f"Unsupported KV codec_id={codec_id!r}")


def emit_tile_algebra_c_header() -> str:
    """Emit a self-contained C/C++/CUDA/Metal header for hardware tile algebra.

    Returns:
        Complete text of ``rdma/mesh_tile_algebra.h``.
    """
    q = MESH_TILE_QUANTUM
    b4_data = kv_half_data_bytes(q, 4, quantum=q)
    b6_data = kv_half_data_bytes(q, 6, quantum=q)
    b8_data = kv_half_data_bytes(q, 8, quantum=q)
    b16_data = kv_half_data_bytes(q, 16, quantum=q)
    b_scale = kv_half_scale_bytes(q, quantum=q)
    b4_tot = kv_half_bytes(q, 4, quantum=q)
    b6_tot = kv_half_bytes(q, 6, quantum=q)
    sm = SM120_TILE_ALGEBRA
    as5 = AS5_METAL4_TILE_ALGEBRA
    r_prop = ROPE_LAYOUT_TO_CODE[ROPE_LAYOUT_PROPORTIONAL_NEOX]
    r_cont = ROPE_LAYOUT_TO_CODE[ROPE_LAYOUT_CONTIGUOUS_NEOX]
    r_intl = ROPE_LAYOUT_TO_CODE[ROPE_LAYOUT_INTERLEAVED]
    return (
        "#pragma once\n"
        "/* Auto-generated by mesh_compiler.tile_algebra."
        "emit_tile_algebra_c_header().\n"
        " * Do not edit by hand; regenerate from tile_algebra.py.\n"
        " */\n"
        "\n"
        "#if !defined(__METAL_VERSION__)\n"
        "#include <stdint.h>\n"
        "#endif\n"
        "\n"
        "#if defined(__CUDACC__)\n"
        "#define MESH_TILE_FN __host__ __device__ static inline constexpr\n"
        "#elif defined(__cplusplus) && !defined(__METAL_VERSION__)\n"
        "#define MESH_TILE_FN static inline constexpr\n"
        "#else\n"
        "#define MESH_TILE_FN static inline\n"
        "#endif\n"
        "\n"
        f"#define MESH_TILE_QUANTUM {q}\n"
        f"#define MESH_TILE_WARP_SIZE {sm.warp_size}\n"
        f"#define MESH_TILE_CACHELINE_BYTES {sm.cacheline_bytes}\n"
        "\n"
        f"#define MESH_ROPE_PROPORTIONAL_NEOX {r_prop}\n"
        f"#define MESH_ROPE_CONTIGUOUS_NEOX {r_cont}\n"
        f"#define MESH_ROPE_INTERLEAVED {r_intl}\n"
        "\n"
        f"#define MESH_SM120_MMA_M {sm.mma_m}\n"
        f"#define MESH_SM120_MMA_N {sm.mma_n}\n"
        f"#define MESH_SM120_MMA_K_BF16 {sm.mma_k_bf16}\n"
        f"#define MESH_SM120_MMA_K_FP8 {sm.mma_k_fp8}\n"
        f"#define MESH_SM120_MMA_K_NVFP4 {sm.mma_k_nvfp4}\n"
        f"#define MESH_SM120_MAX_GRID_Y {sm.max_grid_y}u\n"
        "\n"
        f"#define MESH_AS5_MMA_M {as5.mma_m}\n"
        f"#define MESH_AS5_MMA_N {as5.mma_n}\n"
        f"#define MESH_AS5_MMA_K {as5.mma_k_bf16}\n"
        f"#define MESH_AS5_MAX_GRID_Y 0x{as5.max_grid_y:08X}u\n"
        "\n"
        "MESH_TILE_FN int mesh_is_tile_multiple(int dim) {\n"
        "  return (dim > 0 && (dim % MESH_TILE_QUANTUM) == 0) ? 1 : 0;\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_popcount64(uint64_t x) {\n"
        "  x = x - ((x >> 1) & 0x5555555555555555ULL);\n"
        "  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);\n"
        "  x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;\n"
        "  return (int)((x * 0x0101010101010101ULL) >> 56);\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_kv_half_data_bytes(int head_dim, int bits) {\n"
        "  return !mesh_is_tile_multiple(head_dim)\n"
        "             ? 0\n"
        f"             : ((bits == 4)    ? ({b4_data} * "
        "(head_dim / MESH_TILE_QUANTUM))\n"
        f"                : (bits == 6)  ? ({b6_data} * "
        "(head_dim / MESH_TILE_QUANTUM))\n"
        f"                : (bits == 8)  ? ({b8_data} * "
        "(head_dim / MESH_TILE_QUANTUM))\n"
        f"                : (bits == 16) ? ({b16_data} * "
        "(head_dim / MESH_TILE_QUANTUM))\n"
        "                               : 0);\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_kv_half_scale_bytes(int head_dim) {\n"
        "  return mesh_is_tile_multiple(head_dim)\n"
        f"             ? ({b_scale} * (head_dim / MESH_TILE_QUANTUM))\n"
        "             : 0;\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_kv_half_bytes(int head_dim, int bits) {\n"
        "  return (mesh_kv_half_data_bytes(head_dim, bits) > 0)\n"
        "             ? (mesh_kv_half_data_bytes(head_dim, bits) +\n"
        "                mesh_kv_half_scale_bytes(head_dim))\n"
        "             : 0;\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_sw_had_slot_bytes(\n"
        "    int head_dim, int k_bits, int v_bits) {\n"
        "  return (mesh_kv_half_bytes(head_dim, k_bits) > 0 &&\n"
        "          mesh_kv_half_bytes(head_dim, v_bits) > 0)\n"
        "             ? (mesh_kv_half_bytes(head_dim, k_bits) +\n"
        "                mesh_kv_half_bytes(head_dim, v_bits))\n"
        "             : 0;\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_keqv_had6_slot_bytes(int head_dim) {\n"
        "  return mesh_kv_half_bytes(head_dim, 6);\n"
        "}\n"
        "\n"
        "MESH_TILE_FN uint64_t mesh_rope_block_mask(\n"
        "    int head_dim, int rotary_dim, int rope_layout) {\n"
        "  if (!mesh_is_tile_multiple(head_dim) || rotary_dim < 0 ||\n"
        "      rotary_dim > head_dim || (rotary_dim % 2) != 0) {\n"
        "    return 0ULL;\n"
        "  }\n"
        "  int n_blocks = head_dim / MESH_TILE_QUANTUM;\n"
        "  if (n_blocks <= 0 || n_blocks > 64 || rotary_dim == 0) {\n"
        "    return 0ULL;\n"
        "  }\n"
        "  uint64_t mask = 0ULL;\n"
        "  if (rope_layout == MESH_ROPE_PROPORTIONAL_NEOX) {\n"
        "    int half_rot = rotary_dim / 2;\n"
        "    int half_hd = head_dim / 2;\n"
        "    int b0_hi = (half_rot - 1) / MESH_TILE_QUANTUM;\n"
        "    int b1_lo = half_hd / MESH_TILE_QUANTUM;\n"
        "    int b1_hi = (half_hd + half_rot - 1) / MESH_TILE_QUANTUM;\n"
        "    for (int b = 0; b <= b0_hi; ++b) {\n"
        "      mask |= (1ULL << b);\n"
        "    }\n"
        "    for (int b = b1_lo; b <= b1_hi; ++b) {\n"
        "      mask |= (1ULL << b);\n"
        "    }\n"
        "    return mask;\n"
        "  }\n"
        "  if (rope_layout == MESH_ROPE_CONTIGUOUS_NEOX ||\n"
        "      rope_layout == MESH_ROPE_INTERLEAVED) {\n"
        "    int b_hi = (rotary_dim - 1) / MESH_TILE_QUANTUM;\n"
        "    for (int b = 0; b <= b_hi; ++b) {\n"
        "      mask |= (1ULL << b);\n"
        "    }\n"
        "    return mask;\n"
        "  }\n"
        "  return 0ULL;\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_keqv_bs46_slot_bytes_ex(\n"
        "    int head_dim, int rotary_dim, int rope_layout) {\n"
        "  if (!mesh_is_tile_multiple(head_dim) || rotary_dim < 0 ||\n"
        "      rotary_dim > head_dim || (rotary_dim % 2) != 0) {\n"
        "    return 0;\n"
        "  }\n"
        "  if (rope_layout != MESH_ROPE_PROPORTIONAL_NEOX &&\n"
        "      rope_layout != MESH_ROPE_CONTIGUOUS_NEOX &&\n"
        "      rope_layout != MESH_ROPE_INTERLEAVED) {\n"
        "    return 0;\n"
        "  }\n"
        "  int n_blocks = head_dim / MESH_TILE_QUANTUM;\n"
        "  if (n_blocks <= 0 || n_blocks > 64) {\n"
        "    return 0;\n"
        "  }\n"
        "  int n_rot = mesh_popcount64(\n"
        "      mesh_rope_block_mask(head_dim, rotary_dim, rope_layout));\n"
        "  int n_nope = n_blocks - n_rot;\n"
        f"  return ({b6_tot} * n_rot) + ({b4_tot} * n_nope);\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_keqv_bs46_slot_bytes(int head_dim, int rotary_dim) {\n"
        "  return mesh_keqv_bs46_slot_bytes_ex(\n"
        "      head_dim, rotary_dim, MESH_ROPE_PROPORTIONAL_NEOX);\n"
        "}\n"
        "\n"
        "MESH_TILE_FN int mesh_is_rotary_dim(\n"
        "    int d, int head_dim, int rotary_dim, int rope_layout) {\n"
        "  if (d < 0 || d >= head_dim || head_dim <= 0 || rotary_dim <= 0 ||\n"
        "      rotary_dim > head_dim || (rotary_dim % 2) != 0) {\n"
        "    return 0;\n"
        "  }\n"
        "  if (rope_layout == MESH_ROPE_PROPORTIONAL_NEOX) {\n"
        "    int half_rot = rotary_dim / 2;\n"
        "    int half_hd = head_dim / 2;\n"
        "    return ((d < half_rot) ||\n"
        "            (d >= half_hd && d < (half_hd + half_rot)))\n"
        "               ? 1\n"
        "               : 0;\n"
        "  }\n"
        "  if (rope_layout == MESH_ROPE_CONTIGUOUS_NEOX ||\n"
        "      rope_layout == MESH_ROPE_INTERLEAVED) {\n"
        "    return (d < rotary_dim) ? 1 : 0;\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )


@dataclass(frozen=True)
class MatmulTileFactorization:
    """Target-derived algebraic tile factorization for any matmul-flavored IR node."""

    target: str
    op_family: str
    m_valid: int | str
    n_valid: int | str
    k_valid: int | str
    tile_m: int
    tile_n: int
    tile_k: int
    n_aligned: int | str
    k_aligned: int | str
    n_tiles_n: int | None
    n_tiles_k: int | None
    pad_n: int
    pad_k: int
    is_exact_multiple: bool
    zero_pad_bisim_eps_kl: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize factorization for IR node attributes and ClusterPlan bundles."""
        return {
            "target": self.target,
            "op_family": self.op_family,
            "m_valid": self.m_valid,
            "n_valid": self.n_valid,
            "k_valid": self.k_valid,
            "tile_m": self.tile_m,
            "tile_n": self.tile_n,
            "tile_k": self.tile_k,
            "n_aligned": self.n_aligned,
            "k_aligned": self.k_aligned,
            "n_tiles_n": self.n_tiles_n,
            "n_tiles_k": self.n_tiles_k,
            "pad_n": self.pad_n,
            "pad_k": self.pad_k,
            "is_exact_multiple": self.is_exact_multiple,
            "zero_pad_bisim_eps_kl": self.zero_pad_bisim_eps_kl,
        }


def tile_algebra_for_target(target_hint: Any) -> HardwareTileAlgebra:
    """Resolve ``HardwareTileAlgebra`` from a ``NodeArch``, SKU name, registry, or mesh hint."""
    if isinstance(target_hint, HardwareTileAlgebra):
        return target_hint
    if isinstance(target_hint, NodeArch):
        return HardwareTileAlgebra.from_node_arch(target_hint)
    if isinstance(target_hint, str):
        key = target_hint.strip().lower().replace("-", "_")
        if key in NODE_REGISTRY and key not in ("as5_metal4",):
            return HardwareTileAlgebra.from_node_arch(NODE_REGISTRY[key])
    if isinstance(target_hint, (tuple, list)) and target_hint:
        first_name = str(getattr(target_hint[0], "name", target_hint[0])).lower()
        if any(tok in first_name for tok in ("sm120", "rtx5090", "cutlass", "cublas")):
            return SM120_TILE_ALGEBRA
        return AS5_METAL4_TILE_ALGEBRA
    hint = str(target_hint or "").lower()
    if any(tok in hint for tok in ("sm120", "rtx5090", "cuda", "nvlink", "pcie")):
        return SM120_TILE_ALGEBRA
    if any(tok in hint for tok in ("as5", "m5", "m4", "metal", "mps", "tb5", "rdma")):
        return AS5_METAL4_TILE_ALGEBRA
    return SM120_TILE_ALGEBRA


def tile_quantum_for_op(
    algebra: HardwareTileAlgebra,
    *,
    op_family: str,
    dtype_or_codec: str | int | None = None,
) -> tuple[int, int, int]:
    """Return ``(tile_m, tile_n, tile_k)`` purely from hardware algebra + codec."""
    fam = op_family.lower()
    codec_s = "" if dtype_or_codec is None else str(dtype_or_codec).lower()
    if (
        fam in ("wcodec_linear", "block_split_linear", "moe_routed", "kv_store")
        or any(
            tok in codec_s
            for tok in (
                "had",
                "fwht",
                "nvfp4",
                "fp4",
                "bs46",
                "block_split",
                "k6v4",
                "kalomaze",
                "sel2",
                "wcodec",
                "lt8",
            )
        )
        or (isinstance(dtype_or_codec, int) and dtype_or_codec > 0)
    ):
        return algebra.mma_m, algebra.mma_n, algebra.fwht_quantum
    if fam == "attention":
        if any(tok in codec_s for tok in ("had", "bs46", "k6v4", "kalomaze")):
            return algebra.mma_m, algebra.mma_n, algebra.fwht_quantum
        return algebra.mma_m, algebra.mma_n, algebra.mma_k_bf16
    if any(tok in codec_s for tok in ("fp8", "mxfp8", "e4m3", "int8")):
        return algebra.mma_m, algebra.mma_n, algebra.mma_k_fp8
    return algebra.mma_m, algebra.mma_n, algebra.mma_k_bf16


def _align_dim(dim: int | str, quantum: int) -> tuple[int | str, int | None, int]:
    if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0:
        aligned = ((dim + quantum - 1) // quantum) * quantum
        return aligned, aligned // quantum, aligned - dim
    return dim, None, 0


def factorize_matmul_dims(
    algebra: HardwareTileAlgebra,
    *,
    m: int | str,
    n: int | str,
    k: int | str,
    op_family: str = "linear",
    dtype_or_codec: str | int | None = None,
) -> MatmulTileFactorization:
    """Factorize arbitrary ``(M, N, K)`` onto ``algebra``'s tensor-core tile quanta."""
    tile_m, tile_n, tile_k = tile_quantum_for_op(
        algebra, op_family=op_family, dtype_or_codec=dtype_or_codec
    )
    n_aligned, n_tiles_n, pad_n = _align_dim(n, tile_n)
    k_aligned, n_tiles_k, pad_k = _align_dim(k, tile_k)
    return MatmulTileFactorization(
        target=algebra.target,
        op_family=op_family,
        m_valid=m,
        n_valid=n,
        k_valid=k,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        n_aligned=n_aligned,
        k_aligned=k_aligned,
        n_tiles_n=n_tiles_n,
        n_tiles_k=n_tiles_k,
        pad_n=pad_n,
        pad_k=pad_k,
        is_exact_multiple=(pad_n == 0 and pad_k == 0),
        zero_pad_bisim_eps_kl=0.0,
    )


def tile_algebraify_typed_graph(
    graph: Any,
    algebra: HardwareTileAlgebra,
) -> tuple[Any, dict[str, Any]]:
    """Annotate all matmul-flavored nodes in a ``TypedLayerGraph`` with tile algebra."""
    from .placement_ir import OpAlgebraicKind

    kind_to_family = {
        OpAlgebraicKind.CONTRACTION: "linear",
        OpAlgebraicKind.MOE_BLOCK: "moe_routed",
        OpAlgebraicKind.PAGED_ATTENTION: "attention",
        OpAlgebraicKind.KV_STORE_SEAL: "kv_store",
    }
    new_nodes = []
    node_factors: dict[str, dict[str, Any]] = {}
    padded_count = 0

    for node in graph.nodes:
        fam = kind_to_family.get(node.op_kind)
        if fam is None:
            new_nodes.append(node)
            continue
        in_shape = node.in_types[0].shape if node.in_types else ("B", "H")
        out_shape = node.out_type.shape
        m_dim: int | str = in_shape[0] if in_shape else "B"
        k_dim: int | str = in_shape[-1] if in_shape else "H"
        n_dim: int | str = out_shape[-1] if out_shape else "H"
        codec_hint = (
            node.attrs.get("weight_codec")
            or node.attrs.get("kv_codec")
            or node.attrs.get("wire_codec")
            or node.attrs.get("codec")
        )
        factor = factorize_matmul_dims(
            algebra,
            m=m_dim,
            n=n_dim,
            k=k_dim,
            op_family=fam,
            dtype_or_codec=codec_hint,
        )
        fdict = factor.to_dict()
        node_factors[node.name] = fdict
        if not factor.is_exact_multiple:
            padded_count += 1
        updated_attrs = dict(node.attrs)
        updated_attrs["tile_factorization"] = fdict
        new_nodes.append(replace(node, attrs=updated_attrs))

    updated_graph = replace(graph, nodes=tuple(new_nodes))
    summary = {
        "target": algebra.target,
        "quantum": algebra.fwht_quantum,
        "factorized_nodes": len(node_factors),
        "padded_nodes": padded_count,
        "nodes": node_factors,
    }
    return updated_graph, summary


__all__ = [
    "AS5_METAL4_TILE_ALGEBRA",
    "MESH_TILE_QUANTUM",
    "ROPE_CODE_TO_LAYOUT",
    "ROPE_LAYOUT_CONTIGUOUS_NEOX",
    "ROPE_LAYOUT_INTERLEAVED",
    "ROPE_LAYOUT_PROPORTIONAL_NEOX",
    "ROPE_LAYOUT_TO_CODE",
    "SM120_TILE_ALGEBRA",
    "FractionalRoPEGeometry",
    "HardwareTileAlgebra",
    "MatmulTileFactorization",
    "emit_tile_algebra_c_header",
    "factorize_matmul_dims",
    "fractional_rope_geometry",
    "is_tile_multiple",
    "keqv_bs46_slot_bytes",
    "keqv_had6_slot_bytes",
    "kv_half_bytes",
    "kv_half_data_bytes",
    "kv_half_scale_bytes",
    "kv_slot_bytes",
    "normalize_rope_layout",
    "require_tile_multiple",
    "sw_had_slot_bytes",
    "tile_algebra_for_target",
    "tile_algebraify_typed_graph",
    "tile_quantum_for_op",
]
