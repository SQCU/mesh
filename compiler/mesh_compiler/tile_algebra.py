# SPDX-License-Identifier: Apache-2.0
"""Algebraic hardware tile geometry and KV slot byte layout for MeshIR.

Solves head-dimension and K-dimension layout algebraically for every positive
integer multiple of the AOT hardware tile quantum (``MESH_TILE_QUANTUM = 64``)
rather than hardcoding finite head-dimension whitelists or byte tables.
"""

from __future__ import annotations

from dataclasses import dataclass

MESH_TILE_QUANTUM: int = 64
_SUPPORTED_KV_BITS: tuple[int, ...] = (4, 6, 8, 16)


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


SM120_TILE_ALGEBRA = HardwareTileAlgebra(
    target="sm120_rtx5090",
    mma_m=16,
    mma_n=8,
    mma_k_bf16=16,
    mma_k_fp8=32,
    mma_k_nvfp4=64,
    warp_size=32,
    fwht_quantum=MESH_TILE_QUANTUM,
    cacheline_bytes=128,
    max_grid_y=65535,
)

AS5_METAL4_TILE_ALGEBRA = HardwareTileAlgebra(
    target="as5_metal4",
    mma_m=8,
    mma_n=8,
    mma_k_bf16=8,
    mma_k_fp8=8,
    mma_k_nvfp4=8,
    warp_size=32,
    fwht_quantum=MESH_TILE_QUANTUM,
    cacheline_bytes=128,
    max_grid_y=0xFFFFFFFF,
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


def keqv_bs46_slot_bytes(
    head_dim: int,
    rotary_dim: int,
    *,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return per-(token, kv_head) bytes for block-split 4b/6b ``keqv_bs46`` slots.

    Rotary prefix blocks use 6-bit Hadamard (``50 B/block`` at Q=64) and
    non-rotary tail blocks use 4-bit Hadamard (``34 B/block`` at Q=64).
    At ``head_dim=512, rotary_dim=128``: ``50 * 2 + 34 * 6 = 304 B``.

    Args:
        head_dim: Total head dimension (positive multiple of ``quantum``).
        rotary_dim: Rotary prefix dimension in ``[0, head_dim]`` and multiple
            of ``quantum``.
        quantum: Tile block size in elements (default: 64).

    Returns:
        Slot byte footprint for ``keqv_bs46``.

    Raises:
        ValueError: If ``head_dim`` or ``rotary_dim`` violates alignment or bounds.
    """
    n_total = require_tile_multiple(head_dim, quantum, name="head_dim")
    if (
        isinstance(rotary_dim, bool)
        or not isinstance(rotary_dim, int)
        or rotary_dim < 0
        or rotary_dim > head_dim
        or (rotary_dim % quantum) != 0
    ):
        raise ValueError(
            f"rotary_dim={rotary_dim!r} must be in [0, {head_dim}] "
            f"and a multiple of {quantum}"
        )
    n_rot = rotary_dim // quantum
    n_nonrot = n_total - n_rot
    block_6b = kv_half_bytes(quantum, 6, quantum=quantum)
    block_4b = kv_half_bytes(quantum, 4, quantum=quantum)
    return block_6b * n_rot + block_4b * n_nonrot


def kv_slot_bytes(
    codec_id: str,
    head_dim: int,
    *,
    rotary_dim: int | None = None,
    quantum: int = MESH_TILE_QUANTUM,
) -> int:
    """Return exact per-(token, kv_head) slot bytes for any canonical KV codec.

    Args:
        codec_id: Canonical or short KV codec name (``sw_had4``, ``sw_had6``,
            ``sw_k6v4``, ``keqv_had6``, ``keqv_bs46``, ``keqv_kalomaze``,
            ``keqv_fp8``, ``keqv_bf16``, ``fp8``, ``bf16``, or ``*_v1`` forms).
        head_dim: Head dimension (positive multiple of ``quantum``).
        rotary_dim: Optional rotary prefix dimension for ``keqv_bs46``. When
            omitted, defaults to ``head_dim // 4`` if that is a positive
            multiple of ``quantum``, otherwise ``quantum``.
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
        return keqv_bs46_slot_bytes(head_dim, eff_rot, quantum=quantum)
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
        "MESH_TILE_FN int mesh_keqv_bs46_slot_bytes(int head_dim, int rotary_dim) {\n"
        "  return (mesh_is_tile_multiple(head_dim) && rotary_dim >= 0 &&\n"
        "          rotary_dim <= head_dim && (rotary_dim % MESH_TILE_QUANTUM) == 0)\n"
        f"             ? ({b6_tot} * (rotary_dim / MESH_TILE_QUANTUM) +\n"
        f"                {b4_tot} * ((head_dim - rotary_dim) / MESH_TILE_QUANTUM))\n"
        "             : 0;\n"
        "}\n"
    )


__all__ = [
    "AS5_METAL4_TILE_ALGEBRA",
    "HardwareTileAlgebra",
    "MESH_TILE_QUANTUM",
    "SM120_TILE_ALGEBRA",
    "emit_tile_algebra_c_header",
    "is_tile_multiple",
    "keqv_bs46_slot_bytes",
    "keqv_had6_slot_bytes",
    "kv_half_bytes",
    "kv_half_data_bytes",
    "kv_half_scale_bytes",
    "kv_slot_bytes",
    "require_tile_multiple",
    "sw_had_slot_bytes",
]
