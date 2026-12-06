# SPDX-License-Identifier: Apache-2.0
"""Declarative Compute Capability Model (CU -> Die -> Node -> ClusterGraph)
and closed-form functional cost/feasibility evaluators.

See ``design/compute-capability-model.md``.

Fundamental invariant:
  - Tables describe physical hardware (nodes and links), NEVER algorithms.
  - Node capabilities (``NodeArch``) are compact, declarative, JSON-serializable
    hardware descriptors (trivially extensible to new accelerators without
    writing brittle dynamic SDK introspection parsers).
  - Inter-node connections (``ClusterGraph.topology``) are runtime-evaluable
    between calls (no dynamic topology control/data flow inside a single
    kernel execution).
  - Every codec throughput, local kernel roofline, GEMV-vs-MMA crossover,
    register/SRAM tiling bound, split-K occupancy factor, inter-die balance,
    and graph-cut collective cost is a pure closed-form function taking
    ``NodeArch`` / ``ClusterGraph`` and hardware-independent ``CodecStructure``
    as operands.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations
from typing import Any

from .topology import DirectedLink, TopologyGraph


class HwOperand(str, Enum):
    """Native hardware execution operand types supported by matrix/vector units."""

    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    I8 = "i8"
    FP8 = "fp8"
    FP4 = "fp4"


@dataclass(frozen=True)
class MmaUnitSpec:
    """Native matrix-multiply-accumulate unit geometry and throughput per CU."""

    operand: HwOperand
    tile_m: int
    tile_n: int
    tile_k: int
    ops_per_cycle: float
    accum_operand: HwOperand = HwOperand.F32

    def to_dict(self) -> dict[str, Any]:
        return {
            "operand": self.operand.value,
            "tile_m": self.tile_m,
            "tile_n": self.tile_n,
            "tile_k": self.tile_k,
            "ops_per_cycle": self.ops_per_cycle,
            "accum_operand": self.accum_operand.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MmaUnitSpec:
        return cls(
            operand=HwOperand(data["operand"]),
            tile_m=int(data["tile_m"]),
            tile_n=int(data["tile_n"]),
            tile_k=int(data["tile_k"]),
            ops_per_cycle=float(data["ops_per_cycle"]),
            accum_operand=HwOperand(data.get("accum_operand", "f32")),
        )


@dataclass(frozen=True)
class ComputeUnitArch:
    """Level 0 microarchitecture: one GPU Core / SM / CU.

    Supplies every physical parameter required by register-spill algebras,
    SRAM/cache bin-packing, occupancy solvers, and tile algebra.
    """

    reg_file_bytes: int
    max_regs_per_thread: int
    reg_alloc_granularity: int
    sram_bytes: int
    reserved_sram_bytes: int
    sram_banks: int
    sram_bank_width_bytes: int
    sram_bw_bytes_per_cycle: float
    l1_bytes: int
    cacheline_bytes: int
    sector_bytes: int
    warp_size: int
    warp_schedulers: int
    max_warps_per_cu: int
    max_threads_per_tg: int
    max_resident_tgs_per_cu: int
    alu_f32_ops_per_cycle: float
    alu_int_ops_per_cycle: float
    sfu_ops_per_cycle: float
    mma_units: tuple[MmaUnitSpec, ...]
    reg_word_bytes: int = 4
    uniform_reg_count: int = 64

    @property
    def usable_sram_bytes(self) -> int:
        return max(0, self.sram_bytes - self.reserved_sram_bytes)

    @property
    def reg_file_words(self) -> int:
        return self.reg_file_bytes // max(1, self.reg_word_bytes)

    def mma_for(self, operand: HwOperand) -> MmaUnitSpec | None:
        for spec in self.mma_units:
            if spec.operand == operand:
                return spec
        return None

    def sram_per_cta(self, ctas_per_cu: int = 1) -> int:
        c = max(1, int(ctas_per_cu))
        raw = self.sram_bytes // c
        return max(0, raw - self.reserved_sram_bytes)

    def max_regs_per_thread_for(self, warps_per_cta: int, ctas_per_cu: int = 1) -> int:
        threads = max(1, int(warps_per_cta) * self.warp_size * max(1, int(ctas_per_cu)))
        raw = min(self.max_regs_per_thread, self.reg_file_words // threads)
        gran = max(1, self.reg_alloc_granularity)
        return (raw // gran) * gran

    def to_dict(self) -> dict[str, Any]:
        return {
            "reg_file_bytes": self.reg_file_bytes,
            "reg_word_bytes": self.reg_word_bytes,
            "max_regs_per_thread": self.max_regs_per_thread,
            "reg_alloc_granularity": self.reg_alloc_granularity,
            "uniform_reg_count": self.uniform_reg_count,
            "sram_bytes": self.sram_bytes,
            "reserved_sram_bytes": self.reserved_sram_bytes,
            "sram_banks": self.sram_banks,
            "sram_bank_width_bytes": self.sram_bank_width_bytes,
            "sram_bw_bytes_per_cycle": self.sram_bw_bytes_per_cycle,
            "l1_bytes": self.l1_bytes,
            "cacheline_bytes": self.cacheline_bytes,
            "sector_bytes": self.sector_bytes,
            "warp_size": self.warp_size,
            "warp_schedulers": self.warp_schedulers,
            "max_warps_per_cu": self.max_warps_per_cu,
            "max_threads_per_tg": self.max_threads_per_tg,
            "max_resident_tgs_per_cu": self.max_resident_tgs_per_cu,
            "alu_f32_ops_per_cycle": self.alu_f32_ops_per_cycle,
            "alu_int_ops_per_cycle": self.alu_int_ops_per_cycle,
            "sfu_ops_per_cycle": self.sfu_ops_per_cycle,
            "mma_units": [m.to_dict() for m in self.mma_units],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComputeUnitArch:
        return cls(
            reg_file_bytes=int(data["reg_file_bytes"]),
            reg_word_bytes=int(data.get("reg_word_bytes", 4)),
            max_regs_per_thread=int(data["max_regs_per_thread"]),
            reg_alloc_granularity=int(data["reg_alloc_granularity"]),
            uniform_reg_count=int(data.get("uniform_reg_count", 64)),
            sram_bytes=int(data["sram_bytes"]),
            reserved_sram_bytes=int(data["reserved_sram_bytes"]),
            sram_banks=int(data["sram_banks"]),
            sram_bank_width_bytes=int(data["sram_bank_width_bytes"]),
            sram_bw_bytes_per_cycle=float(data["sram_bw_bytes_per_cycle"]),
            l1_bytes=int(data["l1_bytes"]),
            cacheline_bytes=int(data["cacheline_bytes"]),
            sector_bytes=int(data["sector_bytes"]),
            warp_size=int(data["warp_size"]),
            warp_schedulers=int(data["warp_schedulers"]),
            max_warps_per_cu=int(data["max_warps_per_cu"]),
            max_threads_per_tg=int(data["max_threads_per_tg"]),
            max_resident_tgs_per_cu=int(data["max_resident_tgs_per_cu"]),
            alu_f32_ops_per_cycle=float(data["alu_f32_ops_per_cycle"]),
            alu_int_ops_per_cycle=float(data["alu_int_ops_per_cycle"]),
            sfu_ops_per_cycle=float(data["sfu_ops_per_cycle"]),
            mma_units=tuple(MmaUnitSpec.from_dict(m) for m in data["mma_units"]),
        )


@dataclass(frozen=True)
class DieArch:
    """Level 1 microarchitecture: one physical silicon die."""

    cu: ComputeUnitArch
    cus_per_die: int
    subdivisions: int
    l2_partitions: int
    l2_bytes: int
    l2_bw_gbs: float
    coherence_line_bytes: int
    dram_bytes: int
    dram_bw_gbs: float
    clock_ghz: float
    memory_model: str = "unified_zero_copy"  # "unified_zero_copy" | "discrete_dma"
    host_dma_bw_gbs: float = 0.0

    @property
    def alu_f32_tflops(self) -> float:
        return self.cus_per_die * self.cu.alu_f32_ops_per_cycle * self.clock_ghz * 1e-3

    @property
    def alu_int_tops(self) -> float:
        return self.cus_per_die * self.cu.alu_int_ops_per_cycle * self.clock_ghz * 1e-3

    def mma_tflops(self, operand: HwOperand) -> float:
        spec = self.cu.mma_for(operand)
        if spec is None:
            return 0.0
        return self.cus_per_die * spec.ops_per_cycle * self.clock_ghz * 1e-3

    def supports_operand(self, operand: HwOperand) -> bool:
        return self.cu.mma_for(operand) is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cu": self.cu.to_dict(),
            "cus_per_die": self.cus_per_die,
            "subdivisions": self.subdivisions,
            "l2_partitions": self.l2_partitions,
            "l2_bytes": self.l2_bytes,
            "l2_bw_gbs": self.l2_bw_gbs,
            "coherence_line_bytes": self.coherence_line_bytes,
            "dram_bytes": self.dram_bytes,
            "dram_bw_gbs": self.dram_bw_gbs,
            "clock_ghz": self.clock_ghz,
            "memory_model": self.memory_model,
            "host_dma_bw_gbs": self.host_dma_bw_gbs,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DieArch:
        return cls(
            cu=ComputeUnitArch.from_dict(data["cu"]),
            cus_per_die=int(data["cus_per_die"]),
            subdivisions=int(data["subdivisions"]),
            l2_partitions=int(data["l2_partitions"]),
            l2_bytes=int(data["l2_bytes"]),
            l2_bw_gbs=float(data["l2_bw_gbs"]),
            coherence_line_bytes=int(data["coherence_line_bytes"]),
            dram_bytes=int(data["dram_bytes"]),
            dram_bw_gbs=float(data["dram_bw_gbs"]),
            clock_ghz=float(data["clock_ghz"]),
            memory_model=str(data.get("memory_model", "unified_zero_copy")),
            host_dma_bw_gbs=float(data.get("host_dma_bw_gbs", 0.0)),
        )


@dataclass(frozen=True)
class NodeArch:
    """Level 2 microarchitecture: one physical accelerator package / node."""

    sku_id: str
    backend: str  # "as5_metal4" | "cuda_sm120" | "rocm_cdna" | ...
    dies: tuple[DieArch, ...]
    inter_die_links: tuple[DirectedLink, ...] = ()
    inter_die_coherence_penalty_us: float = 0.0
    inter_die_bw_efficiency: float = 0.85
    launch_alpha_us: float = 2.0
    mem_bw_efficiency: float = 0.86
    max_grid_dims: tuple[int, int, int] = (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
    fwht_quantum: int = 64

    def __post_init__(self) -> None:
        if not self.dies:
            raise ValueError(f"NodeArch {self.sku_id!r} must contain at least one die")

    @property
    def num_dies(self) -> int:
        return len(self.dies)

    @property
    def primary_die(self) -> DieArch:
        return self.dies[0]

    @property
    def primary_cu(self) -> ComputeUnitArch:
        return self.dies[0].cu

    @property
    def total_cus(self) -> int:
        return sum(d.cus_per_die for d in self.dies)

    @property
    def total_dram_bytes(self) -> int:
        return sum(d.dram_bytes for d in self.dies)

    @property
    def total_dram_bw_gbs(self) -> float:
        return sum(d.dram_bw_gbs for d in self.dies)

    @property
    def total_l2_bytes(self) -> int:
        return sum(d.l2_bytes for d in self.dies)

    @property
    def alu_f32_tflops(self) -> float:
        return sum(d.alu_f32_tflops for d in self.dies)

    @property
    def alu_int_tops(self) -> float:
        return sum(d.alu_int_tops for d in self.dies)

    @property
    def inter_die_bw_gbs(self) -> float:
        if not self.inter_die_links:
            return math.inf
        return min(lk.rate_gbs for lk in self.inter_die_links) * self.inter_die_bw_efficiency

    @property
    def memory_model(self) -> str:
        return self.primary_die.memory_model

    @property
    def supported_mma_operands(self) -> tuple[HwOperand, ...]:
        return tuple(m.operand for m in self.primary_cu.mma_units)

    def mma_tflops(self, operand: HwOperand) -> float:
        return sum(d.mma_tflops(operand) for d in self.dies)

    def supports_mma(self, operand: HwOperand) -> bool:
        return self.mma_tflops(operand) > 0.0

    def best_mma_operand(self, candidates: Sequence[HwOperand]) -> HwOperand | None:
        supported = [op for op in candidates if self.supports_mma(op)]
        if not supported:
            return None
        return max(supported, key=lambda op: self.mma_tflops(op))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "backend": self.backend,
            "dies": [d.to_dict() for d in self.dies],
            "inter_die_links": [
                {
                    "src": lk.src,
                    "dst": lk.dst,
                    "cables": lk.cables,
                    "rate_gbs": lk.rate_gbs,
                    "latency_us": lk.latency_us,
                }
                for lk in self.inter_die_links
            ],
            "inter_die_coherence_penalty_us": self.inter_die_coherence_penalty_us,
            "inter_die_bw_efficiency": self.inter_die_bw_efficiency,
            "launch_alpha_us": self.launch_alpha_us,
            "mem_bw_efficiency": self.mem_bw_efficiency,
            "max_grid_dims": list(self.max_grid_dims),
            "fwht_quantum": self.fwht_quantum,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeArch:
        links = tuple(
            DirectedLink(
                lk["src"],
                lk["dst"],
                int(lk["cables"]),
                float(lk["rate_gbs"]),
                float(lk["latency_us"]),
            )
            for lk in data.get("inter_die_links", ())
        )
        grid = data.get("max_grid_dims", (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF))
        return cls(
            sku_id=str(data["sku_id"]),
            backend=str(data["backend"]),
            dies=tuple(DieArch.from_dict(d) for d in data["dies"]),
            inter_die_links=links,
            inter_die_coherence_penalty_us=float(
                data.get("inter_die_coherence_penalty_us", 0.0)
            ),
            inter_die_bw_efficiency=float(data.get("inter_die_bw_efficiency", 0.85)),
            launch_alpha_us=float(data.get("launch_alpha_us", 2.0)),
            mem_bw_efficiency=float(data.get("mem_bw_efficiency", 0.86)),
            max_grid_dims=(int(grid[0]), int(grid[1]), int(grid[2])),
            fwht_quantum=int(data.get("fwht_quantum", 64)),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> NodeArch:
        return cls.from_dict(json.loads(text))


# ---------------------------------------------------------------------------
# Declarative Hardware Node Registry (nodes ONLY — zero algorithm tables!)
# ---------------------------------------------------------------------------

_M4_PRO_CU = ComputeUnitArch(
    reg_file_bytes=256 * 1024,
    max_regs_per_thread=256,
    reg_alloc_granularity=8,
    sram_bytes=32 * 1024,
    reserved_sram_bytes=0,
    sram_banks=32,
    sram_bank_width_bytes=4,
    sram_bw_bytes_per_cycle=128.0,
    l1_bytes=32 * 1024,
    cacheline_bytes=128,
    sector_bytes=64,
    warp_size=32,
    warp_schedulers=4,
    max_warps_per_cu=32,
    max_threads_per_tg=1024,
    max_resident_tgs_per_cu=16,
    alu_f32_ops_per_cycle=288.0,   # ~9.2 TFLOP/s across 20 CUs @ 1.6 GHz
    alu_int_ops_per_cycle=288.0,
    sfu_ops_per_cycle=64.0,
    mma_units=(
        # Apple9 GPU (M4 Pro): SIMD matrix BF16/F16 only — NO NAX I8 / FP4!
        MmaUnitSpec(HwOperand.F16, 8, 8, 8, 576.0),
        MmaUnitSpec(HwOperand.BF16, 8, 8, 8, 576.0),
    ),
)

_M5_NAX_CU = ComputeUnitArch(
    reg_file_bytes=256 * 1024,
    max_regs_per_thread=256,
    reg_alloc_granularity=8,
    sram_bytes=32 * 1024,
    reserved_sram_bytes=0,
    sram_banks=32,
    sram_bank_width_bytes=4,
    sram_bw_bytes_per_cycle=128.0,
    l1_bytes=32 * 1024,
    cacheline_bytes=128,
    sector_bytes=64,
    warp_size=32,
    warp_schedulers=4,
    max_warps_per_cu=48,
    max_threads_per_tg=1024,
    max_resident_tgs_per_cu=24,
    alu_f32_ops_per_cycle=336.0,   # ~21.5 TFLOP/s per 40-CU die @ 1.6 GHz
    alu_int_ops_per_cycle=336.0,
    sfu_ops_per_cycle=64.0,
    mma_units=(
        # Apple10 GPU (M5): Metal 4 MPP NAX native F16/BF16 & I8 (no native FP4).
        MmaUnitSpec(HwOperand.F16, 16, 16, 8, 843.75),    # 54.0 TFLOP/s per 40-CU die
        MmaUnitSpec(HwOperand.BF16, 16, 16, 8, 843.75),
        MmaUnitSpec(HwOperand.I8, 16, 16, 16, 1437.5),    # 92.0 TOPS per 40-CU die
    ),
)

_SM120_CU = ComputeUnitArch(
    reg_file_bytes=256 * 1024,    # 65,536 x 32-bit registers per SM
    max_regs_per_thread=255,
    reg_alloc_granularity=8,
    sram_bytes=100 * 1024,        # 100 KB configurable SMEM on Blackwell sm_120a
    reserved_sram_bytes=1024,     # SM120_RESERVED_SMEM_BYTES
    sram_banks=32,
    sram_bank_width_bytes=4,
    sram_bw_bytes_per_cycle=128.0,
    l1_bytes=28 * 1024,
    cacheline_bytes=128,
    sector_bytes=32,
    warp_size=32,
    warp_schedulers=4,
    max_warps_per_cu=48,
    max_threads_per_tg=1024,
    max_resident_tgs_per_cu=24,
    alu_f32_ops_per_cycle=256.0,  # 170 SMs * 128 CUDA cores * 2 FMA * 2.41 GHz = 104.88 TFLOP/s
    alu_int_ops_per_cycle=256.0,
    sfu_ops_per_cycle=32.0,
    mma_units=(
        MmaUnitSpec(HwOperand.F16, 16, 8, 16, 512.0),     # ~209.8 TFLOP/s
        MmaUnitSpec(HwOperand.BF16, 16, 8, 16, 512.0),
        MmaUnitSpec(HwOperand.I8, 16, 8, 32, 1024.0),     # ~419.5 TOPS
        MmaUnitSpec(HwOperand.FP8, 16, 8, 32, 1024.0),    # ~419.5 TFLOP/s
        MmaUnitSpec(HwOperand.FP4, 16, 8, 64, 2540.0),    # ~1040.6 TFLOP/s
    ),
)

M4_PRO_NODE = NodeArch(
    sku_id="m4_pro",
    backend="as5_metal4",
    dies=(
        DieArch(
            cu=_M4_PRO_CU,
            cus_per_die=20,
            subdivisions=2,
            l2_partitions=2,
            l2_bytes=24 * 1024 * 1024,
            l2_bw_gbs=900.0,
            coherence_line_bytes=128,
            dram_bytes=48 * 1024**3,
            dram_bw_gbs=273.0,
            clock_ghz=1.60,
            memory_model="unified_zero_copy",
            host_dma_bw_gbs=273.0,
        ),
    ),
    launch_alpha_us=2.4,
    mem_bw_efficiency=0.84,
)

M5_MAX_NODE = NodeArch(
    sku_id="m5_max",
    backend="as5_metal4",
    dies=(
        DieArch(
            cu=_M5_NAX_CU,
            cus_per_die=40,
            subdivisions=4,
            l2_partitions=4,
            l2_bytes=48 * 1024 * 1024,
            l2_bw_gbs=1800.0,
            coherence_line_bytes=128,
            dram_bytes=128 * 1024**3,
            dram_bw_gbs=546.0,
            clock_ghz=1.60,
            memory_model="unified_zero_copy",
            host_dma_bw_gbs=546.0,
        ),
    ),
    launch_alpha_us=2.2,
    mem_bw_efficiency=0.86,
)

_M5_ULTRA_DIE = DieArch(
    cu=_M5_NAX_CU,
    cus_per_die=40,
    subdivisions=4,
    l2_partitions=4,
    l2_bytes=48 * 1024 * 1024,
    l2_bw_gbs=1800.0,
    coherence_line_bytes=128,
    dram_bytes=128 * 1024**3,  # 256 GB package across 2 dies (512 GB variant overrides dram_bytes)
    dram_bw_gbs=400.0,         # 800 GB/s aggregate across 2 dies
    clock_ghz=1.60,
    memory_model="unified_zero_copy",
    host_dma_bw_gbs=400.0,
)

M5_ULTRA_NODE = NodeArch(
    sku_id="m5_ultra",
    backend="as5_metal4",
    dies=(_M5_ULTRA_DIE, _M5_ULTRA_DIE),
    inter_die_links=(
        DirectedLink(0, 1, 1, 1250.0, 0.15),
        DirectedLink(1, 0, 1, 1250.0, 0.15),
    ),
    inter_die_coherence_penalty_us=0.25,
    inter_die_bw_efficiency=0.85,
    launch_alpha_us=2.0,
    mem_bw_efficiency=0.88,
)

RTX_5090_NODE = NodeArch(
    sku_id="sm120_rtx5090",
    backend="cuda_sm120",
    dies=(
        DieArch(
            cu=_SM120_CU,
            cus_per_die=170,
            subdivisions=11,       # 11 GPCs on GB202
            l2_partitions=2,       # Dual L2 cache partition crossbar
            l2_bytes=96 * 1024 * 1024,
            l2_bw_gbs=6500.0,
            coherence_line_bytes=128,
            dram_bytes=32 * 1024**3,
            dram_bw_gbs=1792.0,
            clock_ghz=2.41,
            memory_model="discrete_dma",
            host_dma_bw_gbs=50.0,  # PCIe Gen5 x16
        ),
    ),
    launch_alpha_us=2.0,
    mem_bw_efficiency=0.90,
    max_grid_dims=(0x7FFFFFFF, 65535, 65535),
)

_M6_NAX_CU = ComputeUnitArch(
    reg_file_bytes=256 * 1024,
    max_regs_per_thread=256,
    reg_alloc_granularity=8,
    sram_bytes=32 * 1024,
    reserved_sram_bytes=0,
    sram_banks=32,
    sram_bank_width_bytes=4,
    sram_bw_bytes_per_cycle=128.0,
    l1_bytes=32 * 1024,
    cacheline_bytes=128,
    sector_bytes=64,
    warp_size=32,
    warp_schedulers=4,
    max_warps_per_cu=48,
    max_threads_per_tg=1024,
    max_resident_tgs_per_cu=24,
    alu_f32_ops_per_cycle=336.0,
    alu_int_ops_per_cycle=336.0,
    sfu_ops_per_cycle=64.0,
    mma_units=(
        # Measured live 2026-12-04 on m6v3 (Mac18,5, applegpu_g18g, 12 CUs @ 1.62 GHz):
        #   BF16/FP16 peak = 20.04 TFLOP/s (1.670 TFLOP/s/CU -> 1030.86 ops/cycle/CU)
        #   INT8 NAX (nax_i8_2x) ~= 34.15 TOPS (2.846 TOPS/CU -> 1756.7 ops/cycle/CU)
        MmaUnitSpec(HwOperand.F16, 16, 16, 8, 1030.86),
        MmaUnitSpec(HwOperand.BF16, 16, 16, 8, 1030.86),
        MmaUnitSpec(HwOperand.I8, 16, 16, 16, 1756.7),
    ),
)

M6_NODE = NodeArch(
    sku_id="apple_m6",
    backend="as5_metal4",
    dies=(
        DieArch(
            cu=_M6_NAX_CU,
            cus_per_die=12,
            subdivisions=2,
            l2_partitions=2,
            l2_bytes=16 * 1024 * 1024,
            l2_bw_gbs=600.0,
            coherence_line_bytes=128,
            dram_bytes=16 * 1024**3,
            dram_bw_gbs=142.0,
            clock_ghz=1.62,
            memory_model="unified_zero_copy",
            host_dma_bw_gbs=142.0,
        ),
    ),
    launch_alpha_us=2.2,
    mem_bw_efficiency=0.85,
)

NODE_REGISTRY: dict[str, NodeArch] = {
    "m4_pro": M4_PRO_NODE,
    "m5_max": M5_MAX_NODE,
    "m5_ultra": M5_ULTRA_NODE,
    "apple_m6": M6_NODE,
    "m6": M6_NODE,
    "sm120_rtx5090": RTX_5090_NODE,
    "rtx5090": RTX_5090_NODE,
    "as5_metal4": M5_ULTRA_NODE,
}


def get_node_arch(sku_id: str | NodeArch) -> NodeArch:
    """Resolve a canonical hardware SKU name (or pass through a ``NodeArch``)."""
    if isinstance(sku_id, NodeArch):
        return sku_id
    key = sku_id.strip().lower().replace("-", "_")
    if key not in NODE_REGISTRY:
        raise KeyError(
            f"Unknown hardware SKU {sku_id!r}; registered={sorted(NODE_REGISTRY)}"
        )
    return NODE_REGISTRY[key]


def register_node_arch(arch: NodeArch) -> None:
    """Register a declarative accelerator SKU without modifying compiler code."""
    NODE_REGISTRY[arch.sku_id.strip().lower().replace("-", "_")] = arch


_MODEL_TO_NODE_ARCH: dict[str, NodeArch] = {
    "mac17,15": M5_ULTRA_NODE,
    "mac17,5": M5_MAX_NODE,
    "mac17,6": M5_MAX_NODE,
    "mac17,7": M5_MAX_NODE,
    "mac16,10": M4_PRO_NODE,
    "mac16,11": M4_PRO_NODE,
    "mac16,12": M4_PRO_NODE,
    "mac16,13": M4_PRO_NODE,
    "mac18,5": M6_NODE,
    "rtx 5090": RTX_5090_NODE,
    "rtx_5090": RTX_5090_NODE,
    "rtx5090": RTX_5090_NODE,
    "sm120": RTX_5090_NODE,
    "sm_120": RTX_5090_NODE,
    "sm120a": RTX_5090_NODE,
    "sm_120a": RTX_5090_NODE,
    "sm120_rtx5090": RTX_5090_NODE,
    "gb202": RTX_5090_NODE,
}


def resolve_node_arch_from_model(
    model: str,
    fallback: NodeArch | None = None,
) -> NodeArch:
    """Resolve a hardware model identifier from ``/mesh0`` ``nodes[].model``."""
    key = model.strip().lower() if isinstance(model, str) else ""
    if key in _MODEL_TO_NODE_ARCH:
        return _MODEL_TO_NODE_ARCH[key]
    norm = key.replace("-", "_")
    if norm in _MODEL_TO_NODE_ARCH:
        return _MODEL_TO_NODE_ARCH[norm]
    if key.startswith("mac18,"):
        return M6_NODE
    if any(
        tok in key
        for tok in ("rtx 5090", "rtx_5090", "rtx-5090", "rtx5090", "sm120", "sm_120", "gb202")
    ):
        return RTX_5090_NODE
    if fallback is not None:
        return fallback
    raise KeyError(
        f"Unknown hardware model {model!r}; known={sorted(_MODEL_TO_NODE_ARCH)}"
    )


def load_node_registry_json(payload: str) -> dict[str, NodeArch]:
    """Load one or more declarative ``NodeArch`` entries from JSON."""
    raw = json.loads(payload)
    entries = raw if isinstance(raw, list) else raw.get("nodes", [raw])
    loaded: dict[str, NodeArch] = {}
    for item in entries:
        arch = NodeArch.from_dict(item)
        register_node_arch(arch)
        loaded[arch.sku_id] = arch
    return loaded


# ---------------------------------------------------------------------------
# Hardware-Independent Structural Codec Model (ZERO hardware speeds!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CodecStructure:
    """Hardware-independent bit-layout and algorithmic work counts of a codec.

    Contains ZERO target-specific TFLOP/s or GB/s numbers. Every runtime speed
    is derived functionally by combining ``CodecStructure`` with ``NodeArch``.
    """

    bpe_payload: float
    block_elems: int = 64
    k_align: int = 64
    header_bytes_fixed: float = 0.0
    basis_ops_per_elem: float = 0.0
    unpack_ops_by_operand: tuple[tuple[HwOperand, float], ...] = (
        (HwOperand.BF16, 0.0),
    )
    pack_ops_per_elem: float = 0.0
    sram_lut_bytes: int = 0
    requires_aot: bool = False
    supports_had_passthrough: bool = False
    in_switch_op: int | None = None
    # Structural bandwidth efficiency of packed loads/stores (e.g. bit-packed 6b
    # or outlier metadata gather vs coalesced 128B transactions).
    load_efficiency: float = 1.0
    store_efficiency: float = 1.0
    # Optional software/algorithmic encode ceiling for AOT/k-means/ANS encoders
    # expressed in ALU ops per element (e.g. k-means VQ search ~15,000 ops/elem).

    def unpack_ops(self, operand: HwOperand) -> float | None:
        for op, cost in self.unpack_ops_by_operand:
            if op == operand:
                return cost
        return None

    def supported_operands(self) -> tuple[HwOperand, ...]:
        return tuple(op for op, _ in self.unpack_ops_by_operand)

    def min_unpack_ops(self) -> float:
        if not self.unpack_ops_by_operand:
            return 0.0
        return min(cost for _, cost in self.unpack_ops_by_operand)


# ---------------------------------------------------------------------------
# Level 3: Heterogeneous Runtime-Evaluable ClusterGraph = (V, E)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClusterGraph:
    """Heterogeneous cluster graph binding each rank to its ``NodeArch`` and
    runtime-evaluable ``TopologyGraph`` links.

    Links are evaluated between calls (never mid-kernel). Updating links after a
    cable failure yields a new ``ClusterGraph`` whose feasibility and cut plans
    re-derive cleanly for the next call.
    """

    nodes: tuple[tuple[Any, NodeArch], ...]
    topology: TopologyGraph

    def __post_init__(self) -> None:
        node_ids = tuple(nid for nid, _ in self.nodes)
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("Duplicate node IDs in ClusterGraph")
        missing = [nid for nid in node_ids if nid not in self.topology.nodes]
        if missing:
            raise ValueError(f"Nodes {missing} absent from TopologyGraph")

    @property
    def node_ids(self) -> tuple[Any, ...]:
        return tuple(nid for nid, _ in self.nodes)

    @property
    def node_map(self) -> dict[Any, NodeArch]:
        return dict(self.nodes)

    @property
    def world_size(self) -> int:
        return len(self.nodes)

    def node_arch(self, node_id: Any) -> NodeArch:
        return self.node_map[node_id]

    @property
    def is_homogeneous(self) -> bool:
        skus = {arch.sku_id for _, arch in self.nodes}
        return len(skus) <= 1

    def with_updated_links(self, links: Sequence[DirectedLink]) -> ClusterGraph:
        """Return a new ``ClusterGraph`` for a live runtime topology update."""
        topo = TopologyGraph(self.node_ids, list(links))
        return ClusterGraph(self.nodes, topo)

    @classmethod
    def from_live_topology(
        cls,
        topology: TopologyGraph,
        node_skus: Mapping[Any, str | NodeArch] | None = None,
        *,
        default_sku: str | NodeArch = "m5_ultra",
    ) -> ClusterGraph:
        """Bind a live runtime ``TopologyGraph`` (e.g. from ``/mesh0`` ``mesh_map``) to declarative ``NodeArch``s."""
        sku_map = node_skus or {}
        nodes = tuple(
            (nid, get_node_arch(sku_map.get(nid, sku_map.get(str(nid), default_sku))))
            for nid in topology.nodes
        )
        return cls(nodes=nodes, topology=topology)

    @classmethod
    def from_flat_bridge(
        cls,
        bridge: Any,
        node_skus: Mapping[Any, str | NodeArch] | None = None,
        *,
        default_sku: str | NodeArch = "m5_ultra",
    ) -> tuple[int, ClusterGraph]:
        """Snapshot live ``mesh_map`` + atomic ``map_serial`` from a ``FlatBridge`` into a ``ClusterGraph``."""
        serial, topo = bridge.live_topology()
        return int(serial), cls.from_live_topology(topo, node_skus, default_sku=default_sku)

    def is_connected(self, subgroup: Sequence[Any] | None = None) -> bool:
        """Fail-closed check that every pair in ``subgroup`` has a directed path."""
        ids = tuple(self.node_ids if subgroup is None else subgroup)
        if len(ids) <= 1:
            return True
        dist = self.topology.hop_distances()
        return all((u, v) in dist for u in ids for v in ids if u != v)

    def induced_subgraph(self, subgroup: Sequence[Any]) -> ClusterGraph:
        sub = tuple(subgroup)
        sub_set = set(sub)
        sub_links = [
            lk for lk in self.topology.links if lk.src in sub_set and lk.dst in sub_set
        ]
        nmap = self.node_map
        return ClusterGraph(
            tuple((nid, nmap[nid]) for nid in sub),
            TopologyGraph(sub, sub_links),
        )

    def cut_capacity_gbs(self, left: Sequence[Any], right: Sequence[Any]) -> float:
        return self.topology.max_flow(left, right)

    def subgroup_diameter_us(self, subgroup: Sequence[Any] | None = None) -> float:
        """Worst-case shortest-path one-way propagation latency inside ``subgroup``."""
        ids = tuple(self.node_ids if subgroup is None else subgroup)
        if len(ids) <= 1:
            return 0.0
        delay: dict[tuple[Any, Any], float] = {(u, u): 0.0 for u in self.topology.nodes}
        for lk in self.topology.links:
            pair = (lk.src, lk.dst)
            delay[pair] = min(delay.get(pair, math.inf), lk.latency_us)
        for k in self.topology.nodes:
            for u in self.topology.nodes:
                d_uk = delay.get((u, k), math.inf)
                if not math.isfinite(d_uk):
                    continue
                for v in self.topology.nodes:
                    d_kv = delay.get((k, v), math.inf)
                    if d_uk + d_kv < delay.get((u, v), math.inf):
                        delay[(u, v)] = d_uk + d_kv
        return max(delay.get((u, v), math.inf) for u in ids for v in ids if u != v)

    def discover_tight_subgroups(
        self, *, min_ratio_over_cut: float = 1.5
    ) -> tuple[tuple[Any, ...], ...]:
        """Discover high-bandwidth tight subgroups purely from the weighted graph.

        Uses exact agglomerative clustering on pairwise directional capacity:
        merges pairs whose direct link rate exceeds the global min-bisection per
        rank by ``min_ratio_over_cut``. Automatically discovers ``(A, B)`` and
        ``(C, D)`` on the 5-node TB5 graph and ``(0, 1)`` / ``(2, 3)`` on 2x2
        RTX 5090 (``ws-1`` / ``ws-2``) without any hardcoded mesh axes.
        """
        ids = self.node_ids
        if len(ids) <= 2:
            return (ids,)
        # Compute pairwise symmetric direct capacity.
        direct: dict[tuple[Any, Any], float] = {}
        for u in ids:
            for v in ids:
                if u == v:
                    continue
                lk_uv = self.topology.adj.get(u, {}).get(v)
                lk_vu = self.topology.adj.get(v, {}).get(u)
                if lk_uv is not None and lk_vu is not None:
                    direct[(u, v)] = min(lk_uv.rate_gbs, lk_vu.rate_gbs)
        if not direct:
            return tuple((u,) for u in ids)
        vals = sorted(set(direct.values()))
        if len(vals) == 1:
            return (ids,)
        # Natural spectral gap between fast intra-group links and thin cross-cuts.
        best_gap = 1.0
        threshold = vals[-1] + 1.0
        for lo, hi in zip(vals, vals[1:]):
            ratio = hi / max(lo, 1e-9)
            if ratio >= min_ratio_over_cut and ratio > best_gap:
                best_gap = ratio
                threshold = 0.5 * (lo + hi)
        if best_gap < min_ratio_over_cut:
            return (ids,)
        # Connected components over fast edges (>= threshold).
        seen: set[Any] = set()
        groups: list[tuple[Any, ...]] = []
        for u in ids:
            if u in seen:
                continue
            comp: list[Any] = []
            stack = [u]
            seen.add(u)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in ids:
                    if nxt not in seen and direct.get((cur, nxt), 0.0) >= threshold:
                        seen.add(nxt)
                        stack.append(nxt)
            groups.append(tuple(sorted(comp, key=lambda x: ids.index(x))))
        return tuple(groups)

    @classmethod
    def from_runtime_links(
        cls,
        node_skus: Mapping[Any, str | NodeArch],
        links: Sequence[DirectedLink],
    ) -> ClusterGraph:
        nodes = tuple((nid, get_node_arch(sku)) for nid, sku in node_skus.items())
        topo = TopologyGraph(tuple(nid for nid, _ in nodes), list(links))
        return cls(nodes, topo)

    @classmethod
    def desk_mixed_apple(cls) -> ClusterGraph:
        """Adjacent desk deployment: M5 Ultra + M5 Max + M4 Pro over TB5."""
        links = [
            DirectedLink("m5_ultra", "m5_max", 2, 19.0, 1.5),
            DirectedLink("m5_max", "m5_ultra", 2, 19.0, 1.5),
            DirectedLink("m5_ultra", "m4_pro", 1, 9.0, 1.5),
            DirectedLink("m4_pro", "m5_ultra", 1, 9.0, 1.5),
            DirectedLink("m5_max", "m4_pro", 1, 9.0, 1.5),
            DirectedLink("m4_pro", "m5_max", 1, 9.0, 1.5),
        ]
        return cls.from_runtime_links(
            {"m5_ultra": M5_ULTRA_NODE, "m5_max": M5_MAX_NODE, "m4_pro": M4_PRO_NODE},
            links,
        )

    @classmethod
    def cluster_5node_tb5(cls) -> ClusterGraph:
        """Measured 5-node Apple Silicon TB5 cluster: 4x M5 Ultra (A..D) + M4 Pro (M)."""
        topo = TopologyGraph.cluster_5node()
        nodes = (
            ("A", M5_ULTRA_NODE),
            ("B", M5_ULTRA_NODE),
            ("C", M5_ULTRA_NODE),
            ("D", M5_ULTRA_NODE),
            ("M", M4_PRO_NODE),
        )
        return cls(nodes, topo)

    @classmethod
    def rtx5090_ws_cluster(
        cls,
        nodes: int = 2,
        gpus_per_node: int = 2,
        *,
        pcie_gbs: float = 50.0,
        pcie_latency_us: float = 3.5,
        fabric_gbs: float = 3.04,
        fabric_latency_us: float = 12.0,
    ) -> ClusterGraph:
        """Canonical ws-1 / ws-2 RTX 5090 cluster (PCIe Gen5 + SM120-Fabric)."""
        topo = TopologyGraph.rtx5090_cluster(
            nodes=nodes,
            gpus_per_node=gpus_per_node,
            pcie_gbs=pcie_gbs,
            pcie_latency_us=pcie_latency_us,
            fabric_gbs=fabric_gbs,
            fabric_latency_us=fabric_latency_us,
        )
        return cls(tuple((r, RTX_5090_NODE) for r in topo.nodes), topo)


# ---------------------------------------------------------------------------
# Closed-Form Functionals over (NodeArch, ClusterGraph, CodecStructure)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LocalKernelCost:
    """Derived roofline + microarch cost for one linear op on one ``NodeArch``."""

    time_us: float
    eff_tflops: float
    eff_bw_gbs: float
    phys_bw_gbs: float
    chosen_operand: HwOperand | None
    use_mma: bool
    bottleneck: str  # "mem" | "unpack" | "mma" | "inter_die"
    active_dies: int
    t_mem_us: float
    t_unpack_us: float
    t_mma_us: float
    t_basis_us: float
    t_inter_die_us: float


@dataclass(frozen=True)
class TilingFeasibility:
    """Derived CTA/threadgroup tiling & occupancy bounds from ``ComputeUnitArch``."""

    sram_per_cta_bytes: int
    max_regs_per_thread: int
    max_k_in_sram: int
    max_unroll: int
    resident_ctas_per_cu: int
    recommended_warps_per_cta: int
    recommended_sg_per_tg: int
    target_grid_tgs_min: int


@dataclass(frozen=True)
class CutCommCost:
    """Derived collective communication cost on a concrete subgraph of ``ClusterGraph``."""

    time_us: float
    wire_us: float
    enc_us: float
    dec_us: float
    latency_us: float
    bottleneck_gbs: float
    wire_bytes: float
    enc_gbs_min: float
    dec_gbs_min: float


def derive_codec_bw(
    node: NodeArch,
    codec: CodecStructure,
    *,
    basis_hoisted: bool = False,
) -> tuple[float, float]:
    """Derive ``(enc_gbs, dec_gbs)`` in BF16-equivalent GB/s from ``NodeArch`` + ``CodecStructure``.

    Encoders/decoders read/write BF16 (2 B/elem) and packed storage (bpe/8 B/elem)
    while executing ``pack_ops`` / ``unpack_ops`` + optional ``basis_ops`` ALU ops.
    """
    if codec.bpe_payload >= 16.0 and codec.basis_ops_per_elem == 0.0 and codec.pack_ops_per_elem == 0.0:
        return (0.0, 0.0)

    bw_sustained = node.total_dram_bw_gbs * node.mem_bw_efficiency
    ratio = codec.bpe_payload / 16.0
    traffic_mult = 1.0 + ratio
    alu_gops_s = node.alu_f32_tflops * 1e3  # 1 TFLOP/s = 1000 GFLOP/s
    basis = 0.0 if basis_hoisted else codec.basis_ops_per_elem

    # Encode: read BF16 (2 B), execute pack + basis ops, write packed payload.
    enc_mem_gbs = (bw_sustained / traffic_mult) * codec.store_efficiency
    enc_ops = max(1e-6, codec.pack_ops_per_elem + basis)
    # 2 bytes of BF16 per element -> alu_gops_s * 2 / enc_ops GB/s of BF16 input.
    enc_alu_gbs = (alu_gops_s * 2.0) / enc_ops
    enc_gbs = min(enc_mem_gbs, enc_alu_gbs)

    # Decode: read packed payload, execute unpack + basis ops, write/consume BF16.
    dec_mem_gbs = (bw_sustained / max(ratio, 0.125)) * codec.load_efficiency
    dec_ops = max(1e-6, codec.min_unpack_ops() + basis)
    dec_alu_gbs = (alu_gops_s * 2.0) / dec_ops
    dec_gbs = min(dec_mem_gbs, dec_alu_gbs)
    return (round(enc_gbs, 2), round(dec_gbs, 2))


def derive_active_die_bw(
    node: NodeArch,
    grid_tgs: int | None,
    *,
    shared_cross_die_bytes: float = 0.0,
) -> tuple[float, float, int]:
    """Model multi-die utilization and inter-die fabric traffic (e.g. M5 Ultra UltraFusion).

    Returns ``(effective_dram_bw_gbs, inter_die_us, active_dies)``.
    """
    n_dies = node.num_dies
    agg_bw = node.total_dram_bw_gbs * node.mem_bw_efficiency
    if n_dies <= 1 or grid_tgs is None:
        return (agg_bw, 0.0, n_dies)

    cus_per_die = max(1, node.primary_die.cus_per_die)
    # Half a die's CUs is enough to saturate that die's memory channels.
    sat_per_die = max(1, cus_per_die // 2)
    eff_dies = min(float(n_dies), max(1.0, float(grid_tgs) / float(sat_per_die)))
    active_dies = min(n_dies, max(1, int(math.ceil(eff_dies))))
    eff_bw = agg_bw * (eff_dies / float(n_dies))

    inter_die_us = 0.0
    if active_dies > 1 and shared_cross_die_bytes > 0.0 and math.isfinite(node.inter_die_bw_gbs):
        inter_die_us = (
            node.inter_die_coherence_penalty_us
            + (shared_cross_die_bytes / (node.inter_die_bw_gbs * 1e9)) * 1e6
        )
    return (eff_bw, inter_die_us, active_dies)


def derive_local_linear_cost(
    node: NodeArch,
    codec: CodecStructure,
    m: int,
    n: int,
    k: int,
    *,
    act_bpe: float = 16.0,
    operand: HwOperand | None = None,
    force_simd_gemv: bool = False,
    basis_hoisted: bool = True,
    grid_tgs: int | None = None,
) -> LocalKernelCost:
    """Closed-form roofline + microarch cost for ``[M, K] @ [N, K]^T`` on ``node``.

    Evaluates memory wall, register/SRAM unpack wall, matrix-unit wall (with
    exact ``ceil(M / tile_m) * tile_m`` padding overhead), unhoisted basis
    transform wall, and inter-die UltraFusion traffic.
    """
    if m <= 0 or n <= 0 or k <= 0:
        return LocalKernelCost(0.0, 0.0, 0.0, 0.0, operand, False, "mem", node.num_dies, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Choose best feasible execution path on this node (MMA vs SIMD GEMV).
    candidates: list[tuple[HwOperand | None, bool, float, int]] = []
    if not force_simd_gemv:
        for op, unpack_ops in codec.unpack_ops_by_operand:
            if operand is not None and op != operand:
                continue
            mma_spec = node.primary_cu.mma_for(op)
            if mma_spec is not None:
                candidates.append((op, True, unpack_ops, mma_spec.tile_m))
    # SIMD FMA GEMV is always available on every node (uses vector ALU).
    simd_unpack = codec.unpack_ops(HwOperand.BF16)
    if simd_unpack is None:
        simd_unpack = codec.min_unpack_ops()
    if force_simd_gemv or operand is None or not candidates:
        candidates.append((None, False, simd_unpack, 1))

    w_bytes = float(n) * float(k) * (codec.bpe_payload / 8.0)
    a_bytes = float(m) * float(k) * (act_bpe / 8.0)
    o_bytes = float(m) * float(n) * 2.0
    total_phys_bytes = w_bytes + a_bytes + o_bytes
    bf16_equiv_bytes = float(n) * float(k) * 2.0 + float(m) * float(k) * 2.0 + o_bytes
    flops = 2.0 * float(m) * float(n) * float(k)

    # Default threadgroup estimate if caller did not specify launch grid.
    est_tgs = grid_tgs if grid_tgs is not None else max(1, (n + 63) // 64) * max(1, (m + 15) // 16)
    # Activation matrix X is shared across dies when running a multi-die package.
    cross_die_bytes = a_bytes if node.num_dies > 1 else 0.0
    eff_bw_raw, t_inter_die_us, active_dies = derive_active_die_bw(
        node, est_tgs, shared_cross_die_bytes=cross_die_bytes
    )
    eff_bw_gbs_mem = eff_bw_raw * codec.load_efficiency
    t_mem_us = (total_phys_bytes / (eff_bw_gbs_mem * 1e9)) * 1e6

    # Unhoisted basis transform on activations X (drops to 0 when hoisted in IR!).
    t_basis_us = 0.0
    if not basis_hoisted and codec.basis_ops_per_elem > 0.0:
        basis_flops = float(m) * float(k) * codec.basis_ops_per_elem
        t_basis_us = max(
            (basis_flops / (node.alu_f32_tflops * 1e12)) * 1e6,
            (2.0 * a_bytes / (eff_bw_raw * 1e9)) * 1e6,
        )

    best: LocalKernelCost | None = None
    # Register-file bound on simultaneous M-rows a SIMD-GEMV kernel can hold live
    # without spilling/re-streaming weights (derived from CU register file & warps).
    cu = node.primary_cu
    gemv_m_reg_cap = max(
        1,
        min(
            8,
            cu.max_regs_per_thread_for(4, 2) // 16,
        ),
    )
    for cand_op, use_mma, unpack_ops, tile_m in candidates:
        t_unpack_us = (
            (float(n) * float(k) * unpack_ops / (node.alu_f32_tflops * 1e12)) * 1e6
            if unpack_ops > 0.0
            else 0.0
        )
        if use_mma and cand_op is not None:
            m_padded = ((m + tile_m - 1) // tile_m) * tile_m
            padded_flops = 2.0 * float(m_padded) * float(n) * float(k)
            peak_tf = node.mma_tflops(cand_op)
            t_mma_us = (padded_flops / (peak_tf * 1e12)) * 1e6
            # Occupancy derating when NAX TSN=32 spawns fewer than 2 TGs/CU (e.g. N=2304 -> 72 TGs < 80 CUs).
            nax_tgs = max(1, (n + 31) // 32) * max(1, (m + tile_m - 1) // tile_m)
            occ_eff = min(1.0, float(nax_tgs) / max(1.0, float(node.total_cus) * 2.0))
            eff_bw_mma = eff_bw_gbs_mem * max(0.35, occ_eff)
            t_mem_cand = (total_phys_bytes / (eff_bw_mma * 1e9)) * 1e6
        else:
            # Exceeding live-accumulator register capacity forces extra weight passes.
            weight_passes = (m + gemv_m_reg_cap - 1) // gemv_m_reg_cap
            gemv_phys_bytes = w_bytes * float(weight_passes) + a_bytes + o_bytes
            gemv_tgs = max(1, (n + 3) // 4)
            occ_eff = min(1.0, float(gemv_tgs) / max(1.0, float(node.total_cus) * 2.0))
            eff_bw_gemv = eff_bw_gbs_mem * max(0.35, occ_eff)
            t_mem_cand = (gemv_phys_bytes / (eff_bw_gemv * 1e9)) * 1e6
            t_mma_us = (flops / (node.alu_f32_tflops * 1e12)) * 1e6

        body = max(t_mem_cand, t_unpack_us, t_mma_us)
        total_us = node.launch_alpha_us + body + t_basis_us + t_inter_die_us
        if t_inter_die_us > body:
            bneck = "inter_die"
        elif t_mem_cand >= t_unpack_us and t_mem_cand >= t_mma_us:
            bneck = "mem"
        elif t_unpack_us >= t_mma_us:
            bneck = "unpack"
        else:
            bneck = "mma"

        cost = LocalKernelCost(
            time_us=total_us,
            eff_tflops=(flops / (total_us * 1e6)) if total_us > 0 else 0.0,
            eff_bw_gbs=(bf16_equiv_bytes / (total_us * 1e3)) if total_us > 0 else 0.0,
            phys_bw_gbs=(total_phys_bytes / (total_us * 1e3)) if total_us > 0 else 0.0,
            chosen_operand=cand_op,
            use_mma=use_mma,
            bottleneck=bneck,
            active_dies=active_dies,
            t_mem_us=t_mem_cand,
            t_unpack_us=t_unpack_us,
            t_mma_us=t_mma_us,
            t_basis_us=t_basis_us,
            t_inter_die_us=t_inter_die_us,
        )
        if best is None or cost.time_us < best.time_us:
            best = cost

    assert best is not None
    return best


def derive_gemv_mma_crossover_m(
    node: NodeArch,
    codec: CodecStructure,
    n: int,
    k: int,
    *,
    max_m: int = 32,
    basis_hoisted: bool = True,
) -> int:
    """Analytically derive the smallest ``M`` where MMA beats SIMD-GEMV on ``node``.

    Replaces contradictory hardcoded ``M <= 4`` vs ``M <= 8`` thresholds across
    ``mesh-wcodec.h``, ``mesh-graph.mm``, and ``fx_metal.py``.
    """
    for m in range(1, max_m + 1):
        c_mma = derive_local_linear_cost(
            node, codec, m, n, k, force_simd_gemv=False, basis_hoisted=basis_hoisted
        )
        c_gemv = derive_local_linear_cost(
            node, codec, m, n, k, force_simd_gemv=True, basis_hoisted=basis_hoisted
        )
        if c_mma.use_mma and c_mma.time_us < c_gemv.time_us:
            return m
    return max_m + 1


def derive_tiling_and_occupancy(
    node: NodeArch,
    *,
    elem_bytes: int = 2,
    regs_per_thread_base: int = 40,
    regs_per_unroll: int = 12,
    warps_per_cta: int = 8,
    min_ctas_per_cu: int = 1,
    max_unroll: int = 8,
    alignment: int = 64,
    n_output: int | None = None,
) -> TilingFeasibility:
    """Derive SMEM K-cap, register-bounded unroll, and warp/simdgroup sizing from ``ComputeUnitArch``.

    Replaces hardcoded ``BLOCK_SPLIT_SASS_MAX_K = 4096``, ``MOE_SASS_MAX_DIM = 4096``,
    ``GLUE_MAX_H = 8192``, ``tg_rot[4096]``, and ``sg_tg = (N <= 8192) ? 2 : 4``.
    """
    cu = node.primary_cu
    eff_warps = min(warps_per_cta, cu.max_threads_per_tg // cu.warp_size)
    sram_cta = cu.sram_per_cta(min_ctas_per_cu)
    max_regs = cu.max_regs_per_thread_for(eff_warps, min_ctas_per_cu)

    # Max unroll bounded by both register file and SMEM row budget.
    if regs_per_unroll > 0:
        reg_unroll = max(1, (max_regs - regs_per_thread_base) // regs_per_unroll)
    else:
        reg_unroll = max_unroll
    eff_unroll = max(1, min(max_unroll, reg_unroll))

    # Max K that fits `eff_unroll` rows in CTA SRAM (aligned to `alignment`).
    max_k_raw = sram_cta // max(1, eff_unroll * elem_bytes)
    max_k = (max_k_raw // alignment) * alignment

    # Target minimum TGs to saturate all dies & CUs (2 waves/CU).
    target_tgs = 2 * node.total_cus

    # Derive simdgroups/warps per TG for GEMV so grid >= target_tgs across all dies.
    rec_sg = 4
    if n_output is not None and n_output > 0:
        # Each simdgroup handles 2 rows; keep total TGs >= target_tgs to saturate all dies.
        for candidate_sg in (4, 2, 1):
            tgs = (n_output + candidate_sg * 2 - 1) // (candidate_sg * 2)
            if tgs >= target_tgs or candidate_sg == 1:
                rec_sg = candidate_sg
                break

    # Actual achievable CTAs/CU given regs and warps.
    regs_used = min(cu.max_regs_per_thread, regs_per_thread_base + eff_unroll * regs_per_unroll)
    by_regs = cu.reg_file_words // max(1, regs_used * eff_warps * cu.warp_size)
    by_warps = cu.max_warps_per_cu // max(1, eff_warps)
    resident = max(1, min(cu.max_resident_tgs_per_cu, by_regs, by_warps))

    return TilingFeasibility(
        sram_per_cta_bytes=sram_cta,
        max_regs_per_thread=max_regs,
        max_k_in_sram=max_k,
        max_unroll=eff_unroll,
        resident_ctas_per_cu=resident,
        recommended_warps_per_cta=eff_warps,
        recommended_sg_per_tg=rec_sg,
        target_grid_tgs_min=target_tgs,
    )


def _prev_pow2(v: int) -> int:
    if v <= 1:
        return 1
    return 1 << (v.bit_length() - 1)


def _next_pow2(v: int) -> int:
    if v <= 1:
        return 1
    return 1 << (v - 1).bit_length()


def derive_split_k(
    node: NodeArch,
    *,
    base_ctas: int,
    seq_len: int,
    tile_k: int = 16,
    max_splits: int = 64,
    target_waves: int = 3,
    min_seq_for_split: int = 512,
) -> int:
    """Occupancy-driven power-of-2 split-K derived from ``node.total_cus``.

    Replaces the hardcoded 6-branch ``170``-SM ladder in ``select_keqv_num_splits``
    and generalizes identically to M4 Pro (20), M5 Max (40), M5 Ultra (2x40),
    RTX 5090 (170), and any future accelerator.
    """
    if base_ctas <= 0 or seq_len <= min_seq_for_split or max_splits <= 1:
        return 1
    target_ctas = target_waves * node.total_cus
    if base_ctas >= target_ctas:
        return 1
    desired = _next_pow2((target_ctas + base_ctas - 1) // base_ctas)
    tile_cap = _prev_pow2(max(1, (seq_len + tile_k - 1) // tile_k))
    budget_cap = _prev_pow2(max_splits)
    return max(1, min(desired, tile_cap, budget_cap))


def derive_cut_comm_cost(
    cluster: ClusterGraph,
    subgroup: Sequence[Any],
    n_elems: int,
    wire_codec: CodecStructure,
    *,
    op_kind: str = "allreduce",
    slack_us: float = 0.0,
    pipelined: bool = False,
    shares: Mapping[Any, float] | None = None,
    basis_hoisted: bool = False,
    dma_caps: DmaDriverCaps | None = None,
) -> CutCommCost:
    """Evaluate collective communication cost on the true induced subgraph ``G|_subgroup``.

    Uses:
      - Exact min-bisection / bottleneck flow of ``G|_subgroup``,
      - Exact shortest-path diameter latency of ``G|_subgroup``,
      - Slowest participating node's derived ``derive_codec_bw(node, wire_codec)``,
      - Largest participating share pricing for irregular collectives (R7).
    """
    sub = tuple(subgroup)
    p = len(sub)
    if p <= 1 or n_elems <= 0:
        return CutCommCost(0.0, 0.0, 0.0, 0.0, 0.0, math.inf, 0.0, math.inf, math.inf)

    sub_graph = cluster.induced_subgraph(sub)
    if not sub_graph.is_connected(sub):
        return CutCommCost(math.inf, math.inf, 0.0, 0.0, math.inf, 0.0, 0.0, 0.0, 0.0)

    # Ring/tree collective traffic factor on p ranks.
    if op_kind == "allreduce":
        vol_factor = 2.0 * (p - 1) / float(p)
    elif op_kind in ("allgather", "reduce_scatter", "alltoall"):
        vol_factor = (p - 1) / float(p)
    else:
        vol_factor = 1.0

    # Irregular share multiplier (R7: collectives wait on the largest share).
    if shares is not None:
        sub_shares = [float(shares[u]) for u in sub if u in shares]
        tot_s = sum(sub_shares)
        if tot_s > 0.0:
            max_s = max(sub_shares) / tot_s
            vol_factor *= max(1.0, max_s * float(p))

    bf16_bytes = float(n_elems) * 2.0
    wire_bytes = (
        wire_codec.header_bytes_fixed
        + bf16_bytes * (wire_codec.bpe_payload / 16.0)
    ) * vol_factor

    eff_caps = dma_caps if dma_caps is not None else DmaDriverCaps.from_live_mesh0()
    bottleneck_gbs = sub_graph.topology.bottleneck_rate_gbs(sub)
    diam_us = sub_graph.subgroup_diameter_us(sub)
    hop_us = max(diam_us, float(eff_caps.hop_alpha_us))
    page_b = max(1, int(eff_caps.page_bytes))
    n_pages = max(1, int(math.ceil(wire_bytes / float(page_b))))
    bulk_pushes = max(
        1,
        (n_pages + max(1, int(eff_caps.bulk_stride_pages)) - 1)
        // max(1, int(eff_caps.bulk_stride_pages)),
    )
    db_us = float(1 + bulk_pushes) * float(eff_caps.doorbell_alpha_us)
    max_launch_us = max(cluster.node_arch(u).launch_alpha_us for u in sub)
    latency_us = max_launch_us + hop_us + db_us
    wire_us = (wire_bytes / (max(bottleneck_gbs, 1e-6) * 1e9)) * 1e6

    enc_rates: list[float] = []
    dec_rates: list[float] = []
    for u in sub:
        ebw, dbw = derive_codec_bw(
            cluster.node_arch(u), wire_codec, basis_hoisted=basis_hoisted
        )
        if ebw > 0.0:
            enc_rates.append(ebw)
        if dbw > 0.0:
            dec_rates.append(dbw)

    enc_gbs_min = min(enc_rates) if enc_rates else 0.0
    dec_gbs_min = min(dec_rates) if dec_rates else 0.0

    enc_us = ((bf16_bytes / (enc_gbs_min * 1e9)) * 1e6) if enc_gbs_min > 0.0 else 0.0
    dec_us = ((bf16_bytes / (dec_gbs_min * 1e9)) * 1e6) if dec_gbs_min > 0.0 else 0.0
    exposed_enc = max(0.0, enc_us - slack_us)
    if pipelined:
        total_us = latency_us + exposed_enc + max(wire_us, dec_us)
    else:
        total_us = latency_us + exposed_enc + wire_us + dec_us

    return CutCommCost(
        time_us=total_us,
        wire_us=wire_us,
        enc_us=enc_us,
        dec_us=dec_us,
        latency_us=latency_us,
        bottleneck_gbs=bottleneck_gbs,
        wire_bytes=wire_bytes,
        enc_gbs_min=enc_gbs_min,
        dec_gbs_min=dec_gbs_min,
    )


def derive_heterogeneous_shares(
    cluster: ClusterGraph,
    subgroup: Sequence[Any],
    codec_per_node: Mapping[Any, CodecStructure] | CodecStructure,
    *,
    m: int,
    n_total: int,
    k: int,
    total_resident_bytes: float = 0.0,
    vram_headroom_frac: float = 0.85,
) -> dict[Any, float]:
    """Derive memory-bounded heterogeneous shares balancing ``max_v T_local(v)``.

    Implements R5/R9 from ``design/heterogeneity.md``: share is proportional to
    each node's effective throughput on its assigned codec, clamped by each
    node's physical ``total_dram_bytes`` cap, and re-solved over uncapped ranks.
    """
    sub = tuple(subgroup)
    if not sub:
        return {}
    if len(sub) == 1:
        return {sub[0]: 1.0}

    # Estimate relative speed of each rank at equal probe share.
    probe_n = max(64, n_total // len(sub))
    speeds: dict[Any, float] = {}
    caps: dict[Any, float] = {}
    for u in sub:
        node = cluster.node_arch(u)
        c = codec_per_node[u] if isinstance(codec_per_node, Mapping) else codec_per_node
        cost = derive_local_linear_cost(node, c, m, probe_n, k)
        speeds[u] = 1.0 / max(cost.time_us, 1e-6)
        if total_resident_bytes > 0.0:
            max_share = (node.total_dram_bytes * vram_headroom_frac) / total_resident_bytes
            caps[u] = min(1.0, max(0.0, max_share))
        else:
            caps[u] = 1.0

    # Bitran-Hax water-filling under upper capacity bounds (R9).
    fixed: dict[Any, float] = {}
    free = list(sub)
    rem = 1.0
    while free:
        tot_spd = sum(speeds[u] for u in free)
        if tot_spd <= 0.0:
            for u in free:
                fixed[u] = rem / len(free)
            break
        clamped = False
        for u in list(free):
            cand = rem * (speeds[u] / tot_spd)
            if cand > caps[u] + 1e-12:
                fixed[u] = caps[u]
                rem = max(0.0, rem - caps[u])
                free.remove(u)
                clamped = True
        if not clamped:
            for u in free:
                fixed[u] = rem * (speeds[u] / tot_spd)
            break
    tot = sum(fixed.values())
    if tot > 0.0:
        return {u: fixed[u] / tot for u in sub}
    return {u: 1.0 / len(sub) for u in sub}


def calibrate_node_arch_from_points(
    arch: NodeArch,
    points: Any,
    *,
    bytes_per_unit: float,
    min_eff: float = 0.25,
    max_eff: float = 1.0,
) -> NodeArch:
    """Calibrate ``NodeArch.mem_bw_efficiency`` from live measured ``allocate.Points`` evidence.

    Accepts either an ``rdma/allocate.py`` ``Points`` Kalman posterior (reading ``.at``
    means ``{units: [seconds, var]}``) or a sequence of ``(units, seconds)`` tuples.
    Computes observed slope bandwidth across measured extents (or throughput at the
    largest extent when a single point is observed) and returns a new immutable ``NodeArch``.
    """
    if hasattr(points, "at") and isinstance(points.at, dict):
        pairs = sorted(
            (float(u), float(mv[0]))
            for u, mv in points.at.items()
            if float(u) > 0.0 and float(mv[0]) > 0.0
        )
    else:
        pairs = sorted(
            (float(u), float(t))
            for u, t in (points or ())
            if float(u) > 0.0 and float(t) > 0.0
        )
    if not pairs or bytes_per_unit <= 0.0:
        return arch

    # Prefer marginal slope (Δbytes / Δt) when >= 2 distinct extents exist (cancels fixed launch α),
    # otherwise use total throughput at the largest observed extent.
    if len(pairs) >= 2 and (pairs[-1][0] - pairs[0][0]) > 0.0 and (pairs[-1][1] - pairs[0][1]) > 0.0:
        obs_bw_gbs = ((pairs[-1][0] - pairs[0][0]) * float(bytes_per_unit)) / ((pairs[-1][1] - pairs[0][1]) * 1e9)
    else:
        u_max, t_max = pairs[-1]
        obs_bw_gbs = (u_max * float(bytes_per_unit)) / (t_max * 1e9)

    peak_bw = max(arch.total_dram_bw_gbs, 1e-6)
    new_eff = max(float(min_eff), min(float(max_eff), obs_bw_gbs / peak_bw))
    return NodeArch(
        sku_id=arch.sku_id,
        backend=arch.backend,
        dies=arch.dies,
        inter_die_links=arch.inter_die_links,
        inter_die_coherence_penalty_us=arch.inter_die_coherence_penalty_us,
        inter_die_bw_efficiency=arch.inter_die_bw_efficiency,
        launch_alpha_us=arch.launch_alpha_us,
        mem_bw_efficiency=round(new_eff, 4),
        max_grid_dims=arch.max_grid_dims,
        fwht_quantum=arch.fwht_quantum,
    )


def rebalance_cluster_from_observations(
    cluster: ClusterGraph,
    measured_points: Mapping[Any, Any],
    codec_per_node: Mapping[Any, CodecStructure] | CodecStructure,
    *,
    bytes_per_unit: float,
    m: int,
    n_total: int,
    k: int,
    subgroup: Sequence[Any] | None = None,
    grain: int = 64,
    total_resident_bytes: float = 0.0,
    vram_headroom_frac: float = 0.85,
) -> tuple[ClusterGraph, dict[Any, float], list[int]]:
    """Close the feedback loop from measured ``allocate.Points`` -> calibrated ``ClusterGraph`` -> quantized shares.

    1. Calibrates every observed rank's ``NodeArch.mem_bw_efficiency`` from measured stretch evidence.
    2. Re-derives memory-bounded heterogeneous shares via ``derive_heterogeneous_shares``.
    3. Quantizes exact integer tile counts summing to ``n_total`` at ``grain`` under R9 DRAM caps.
    """
    sub = tuple(cluster.node_ids if subgroup is None else subgroup)
    cal_nodes = tuple(
        (
            nid,
            calibrate_node_arch_from_points(
                arch, measured_points[nid], bytes_per_unit=bytes_per_unit
            )
            if nid in measured_points
            else arch,
        )
        for nid, arch in cluster.nodes
    )
    cal_cluster = ClusterGraph(nodes=cal_nodes, topology=cluster.topology)
    shares = derive_heterogeneous_shares(
        cal_cluster,
        sub,
        codec_per_node,
        m=m,
        n_total=n_total,
        k=k,
        total_resident_bytes=total_resident_bytes,
        vram_headroom_frac=vram_headroom_frac,
    )
    g = max(1, int(grain))
    total_grains = int(n_total) // g
    caps_g: list[int] = []
    for u in sub:
        if total_resident_bytes > 0.0:
            max_f = min(1.0, (cal_cluster.node_arch(u).total_dram_bytes * vram_headroom_frac) / total_resident_bytes)
            caps_g.append(max(0, int(math.floor(max_f * total_grains))))
        else:
            caps_g.append(total_grains)

    # Largest-remainder integer quantization respecting per-rank DRAM caps.
    raw_g = [shares[u] * total_grains for u in sub]
    alloc_g = [min(caps_g[i], int(math.floor(raw_g[i]))) for i in range(len(sub))]
    rem = total_grains - sum(alloc_g)
    order = sorted(range(len(sub)), key=lambda i: raw_g[i] - alloc_g[i], reverse=True)
    for i in order:
        if rem <= 0:
            break
        if alloc_g[i] < caps_g[i]:
            alloc_g[i] += 1
            rem -= 1
    while rem > 0:
        added = False
        for i in range(len(sub)):
            if rem > 0 and alloc_g[i] < caps_g[i]:
                alloc_g[i] += 1
                rem -= 1
                added = True
        if not added:
            break
    units = [c * g for c in alloc_g]
    return cal_cluster, shares, units


# ---------------------------------------------------------------------------
# Parametric AOT DMA/Tile/Transport Capability Model & Exact DP/Flow Solvers
# ---------------------------------------------------------------------------

TRANSPORT_DB_GATHER: int = 1
TRANSPORT_DIRECT_RING: int = 2

TILE_PLAN_16X16_KS2: int = 1
TILE_PLAN_32X32_KS4: int = 2
TILE_PLAN_64X64_DB: int = 3


@dataclass(frozen=True)
class TransportProfile:
    """Declarative capability profile for one physical or kernel transport driver."""

    name: str
    kind: str
    rate_gbs: float
    latency_us: float
    doorbell_alpha_us: float = 0.015
    lane_wr_depth: int = 254
    max_qp: int = 9
    max_wr_bytes: int = 33554432
    zero_copy: bool = True
    gpu_ring: bool = True
    cpu_dram_amplification: float = 1.0
    bandwidth_bps: int = 0
    hop_alpha_us: float = 0.0
    db_gather_alpha_us: float = 8.0
    fdx_rate_gbs: float = 0.0

    @property
    def eff_hop_alpha_us(self) -> float:
        return float(self.hop_alpha_us) if self.hop_alpha_us > 0.0 else float(self.latency_us)

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> TransportProfile:
        return cls(
            name=str(name),
            kind=str(data.get("kind", "point_to_point")),
            rate_gbs=float(data["rate_gbs"]),
            latency_us=float(data["latency_us"]),
            doorbell_alpha_us=float(data.get("doorbell_alpha_us", 0.015)),
            lane_wr_depth=int(data.get("lane_wr_depth", 254)),
            max_qp=int(data.get("max_qp", 0)),
            max_wr_bytes=int(data.get("max_wr_bytes", 1048576)),
            zero_copy=bool(data.get("zero_copy", False)),
            gpu_ring=bool(data.get("gpu_ring", False)),
            cpu_dram_amplification=float(data.get("cpu_dram_amplification", 1.0)),
            bandwidth_bps=int(data.get("bandwidth_bps", 0)),
            hop_alpha_us=float(data.get("hop_alpha_us", 0.0)),
            db_gather_alpha_us=float(data.get("db_gather_alpha_us", 8.0)),
            fdx_rate_gbs=float(data.get("fdx_rate_gbs", 0.0)),
        )


FLEET_TRANSPORT_PROFILES: dict[str, TransportProfile] = {
    "tb5_direct_nhi": TransportProfile(
        name="tb5_direct_nhi",
        kind="point_to_point_el0_nhi",
        rate_gbs=9.48,
        latency_us=2.35,
        doorbell_alpha_us=0.015,
        lane_wr_depth=254,
        max_qp=9,
        max_wr_bytes=33554432,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=80_000_000_000,
        hop_alpha_us=2.35,
        db_gather_alpha_us=2.0,
    ),
    "tb5_ibv": TransportProfile(
        name="tb5_ibv",
        kind="point_to_point_rdma",
        rate_gbs=9.48,
        latency_us=4.40,
        doorbell_alpha_us=0.190,
        lane_wr_depth=256,
        max_qp=11,
        max_wr_bytes=33554432,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=80_000_000_000,
        hop_alpha_us=4.40,
        db_gather_alpha_us=8.0,
    ),
    "tb4_direct_nhi": TransportProfile(
        name="tb4_direct_nhi",
        kind="point_to_point_el0_nhi",
        rate_gbs=4.74,
        latency_us=2.60,
        doorbell_alpha_us=0.015,
        lane_wr_depth=254,
        max_qp=9,
        max_wr_bytes=33554432,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=40_000_000_000,
        hop_alpha_us=2.60,
        db_gather_alpha_us=2.0,
        fdx_rate_gbs=8.94,
    ),
    "tb4_ibv": TransportProfile(
        name="tb4_ibv",
        kind="point_to_point_rdma",
        rate_gbs=4.74,
        latency_us=4.92,
        doorbell_alpha_us=0.190,
        lane_wr_depth=256,
        max_qp=11,
        max_wr_bytes=33554432,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=40_000_000_000,
        hop_alpha_us=4.92,
        db_gather_alpha_us=8.0,
    ),
    "cx_ib_100g": TransportProfile(
        name="cx_ib_100g",
        kind="infiniband_rdma",
        rate_gbs=11.8,
        latency_us=1.50,
        doorbell_alpha_us=0.050,
        lane_wr_depth=512,
        max_qp=256,
        max_wr_bytes=134217728,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=100_000_000_000,
        hop_alpha_us=1.50,
        db_gather_alpha_us=2.5,
    ),
    "cx_ib_200g": TransportProfile(
        name="cx_ib_200g",
        kind="infiniband_rdma",
        rate_gbs=23.6,
        latency_us=1.20,
        doorbell_alpha_us=0.040,
        lane_wr_depth=512,
        max_qp=256,
        max_wr_bytes=134217728,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=200_000_000_000,
        hop_alpha_us=1.20,
        db_gather_alpha_us=2.0,
    ),
    "cx_ib_400g": TransportProfile(
        name="cx_ib_400g",
        kind="infiniband_rdma",
        rate_gbs=47.2,
        latency_us=1.10,
        doorbell_alpha_us=0.035,
        lane_wr_depth=512,
        max_qp=256,
        max_wr_bytes=134217728,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=400_000_000_000,
        hop_alpha_us=1.10,
        db_gather_alpha_us=1.8,
    ),
    "roce_25g": TransportProfile(
        name="roce_25g",
        kind="roce_rdma",
        rate_gbs=2.95,
        latency_us=3.50,
        doorbell_alpha_us=0.080,
        lane_wr_depth=512,
        max_qp=128,
        max_wr_bytes=134217728,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=25_000_000_000,
        hop_alpha_us=3.50,
        db_gather_alpha_us=5.0,
    ),
    "roce_100g": TransportProfile(
        name="roce_100g",
        kind="roce_rdma",
        rate_gbs=11.6,
        latency_us=2.40,
        doorbell_alpha_us=0.060,
        lane_wr_depth=512,
        max_qp=256,
        max_wr_bytes=134217728,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=100_000_000_000,
        hop_alpha_us=2.40,
        db_gather_alpha_us=3.5,
    ),
    "pcie5_p2p": TransportProfile(
        name="pcie5_p2p",
        kind="pcie_p2p",
        rate_gbs=50.0,
        latency_us=1.0,
        doorbell_alpha_us=0.010,
        lane_wr_depth=512,
        max_qp=256,
        max_wr_bytes=134217728,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=512_000_000_000,
        hop_alpha_us=1.0,
        db_gather_alpha_us=1.5,
    ),
    "nvlink": TransportProfile(
        name="nvlink",
        kind="nvlink",
        rate_gbs=450.0,
        latency_us=0.6,
        doorbell_alpha_us=0.005,
        lane_wr_depth=512,
        max_qp=256,
        max_wr_bytes=134217728,
        zero_copy=True,
        gpu_ring=True,
        cpu_dram_amplification=1.0,
        bandwidth_bps=3_600_000_000_000,
        hop_alpha_us=0.6,
        db_gather_alpha_us=1.0,
    ),
    "tb_ip_mtu9000": TransportProfile(
        name="tb_ip_mtu9000",
        kind="point_to_point_ip",
        rate_gbs=4.514,
        latency_us=44.3,
        doorbell_alpha_us=12.0,
        lane_wr_depth=256,
        max_qp=0,
        max_wr_bytes=1048576,
        zero_copy=False,
        gpu_ring=False,
        cpu_dram_amplification=2.0,
        bandwidth_bps=40_000_000_000,
        hop_alpha_us=44.3,
        db_gather_alpha_us=48.0,
    ),
    "eth_1g_switch": TransportProfile(
        name="eth_1g_switch",
        kind="port_capacitated_switch",
        rate_gbs=0.118,
        latency_us=294.0,
        doorbell_alpha_us=40.0,
        lane_wr_depth=128,
        max_qp=0,
        max_wr_bytes=1048576,
        zero_copy=False,
        gpu_ring=False,
        cpu_dram_amplification=2.0,
        bandwidth_bps=1_000_000_000,
        hop_alpha_us=294.0,
        db_gather_alpha_us=120.0,
    ),
    "wifi_en1": TransportProfile(
        name="wifi_en1",
        kind="shared_wireless_medium",
        rate_gbs=0.009,
        latency_us=5619.0,
        doorbell_alpha_us=250.0,
        lane_wr_depth=64,
        max_qp=0,
        max_wr_bytes=65536,
        zero_copy=False,
        gpu_ring=False,
        cpu_dram_amplification=2.0,
        bandwidth_bps=100_000_000,
        hop_alpha_us=5619.0,
        db_gather_alpha_us=1000.0,
    ),
}


def resolve_transport_profile(
    bandwidth_bps: int | float,
    transport: str = "ibv",
    *,
    name: str | None = None,
) -> TransportProfile:
    """Resolve deterministic calibrated fleet ``TransportProfile`` from name or (transport, bandwidth_bps)."""
    if name:
        n_raw = str(name).strip()
        n_key = n_raw.lower().replace("-", "_")
        if n_raw in FLEET_TRANSPORT_PROFILES:
            return FLEET_TRANSPORT_PROFILES[n_raw]
        if n_key in FLEET_TRANSPORT_PROFILES:
            return FLEET_TRANSPORT_PROFILES[n_key]

    tr_raw = str(transport or "ibv").strip().lower()
    tr_key = tr_raw.replace("-", "_")
    if tr_raw in FLEET_TRANSPORT_PROFILES:
        return FLEET_TRANSPORT_PROFILES[tr_raw]
    if tr_key in FLEET_TRANSPORT_PROFILES:
        return FLEET_TRANSPORT_PROFILES[tr_key]

    bw = float(bandwidth_bps)
    nom_rate_gbs = max(0.05, (bw / 8e9) * 0.948)
    bw_int = max(0, int(round(bw)))

    if tr_key in ("nvlink", "nvswitch", "nv_link"):
        return FLEET_TRANSPORT_PROFILES["nvlink"]

    if tr_key in ("pcie", "pcie5", "pcie_p2p", "pcie5_p2p", "p2p"):
        return FLEET_TRANSPORT_PROFILES["pcie5_p2p"]

    if tr_key in ("wifi", "wlan", "en1"):
        return FLEET_TRANSPORT_PROFILES["wifi_en1"]

    if tr_key in ("roce", "rocev2", "roce_v2"):
        if bw >= 75e9:
            return FLEET_TRANSPORT_PROFILES["roce_100g"]
        if bw >= 20e9:
            return FLEET_TRANSPORT_PROFILES["roce_25g"]
        return TransportProfile(
            name=f"roce_{max(1, int(round(bw / 1e9)))}g",
            kind="roce_rdma",
            rate_gbs=nom_rate_gbs,
            latency_us=4.0,
            doorbell_alpha_us=0.090,
            lane_wr_depth=512,
            max_qp=128,
            max_wr_bytes=134217728,
            zero_copy=True,
            gpu_ring=True,
            cpu_dram_amplification=1.0,
            bandwidth_bps=bw_int,
            hop_alpha_us=4.0,
            db_gather_alpha_us=6.0,
        )

    if tr_key in ("ib", "infiniband", "connectx", "cx", "mlx", "mlx5", "rdma"):
        if bw >= 300e9:
            return FLEET_TRANSPORT_PROFILES["cx_ib_400g"]
        if bw >= 150e9:
            return FLEET_TRANSPORT_PROFILES["cx_ib_200g"]
        if bw >= 90e9:
            return FLEET_TRANSPORT_PROFILES["cx_ib_100g"]
        if tr_key == "rdma":
            if bw >= 60e9:
                return FLEET_TRANSPORT_PROFILES["tb5_ibv"]
            if bw >= 20e9:
                return FLEET_TRANSPORT_PROFILES["tb4_ibv"]
        return TransportProfile(
            name=f"cx_ib_{max(1, int(round(bw / 1e9)))}g",
            kind="infiniband_rdma",
            rate_gbs=nom_rate_gbs,
            latency_us=1.80,
            doorbell_alpha_us=0.060,
            lane_wr_depth=512,
            max_qp=256,
            max_wr_bytes=134217728,
            zero_copy=True,
            gpu_ring=True,
            cpu_dram_amplification=1.0,
            bandwidth_bps=bw_int,
            hop_alpha_us=1.80,
            db_gather_alpha_us=3.0,
        )

    if tr_key in ("direct_nhi", "nhi", "el0_nhi"):
        if bw >= 60e9:
            return FLEET_TRANSPORT_PROFILES["tb5_direct_nhi"]
        if bw >= 20e9:
            return FLEET_TRANSPORT_PROFILES["tb4_direct_nhi"]
        return TransportProfile(
            name=f"direct_nhi_{max(1, int(round(bw / 1e9)))}g",
            kind="point_to_point_el0_nhi",
            rate_gbs=nom_rate_gbs,
            latency_us=3.0,
            doorbell_alpha_us=0.015,
            lane_wr_depth=254,
            max_qp=9,
            max_wr_bytes=33554432,
            zero_copy=True,
            gpu_ring=True,
            cpu_dram_amplification=1.0,
            bandwidth_bps=bw_int,
            hop_alpha_us=3.0,
            db_gather_alpha_us=2.5,
        )

    if tr_key in ("tb_ip", "tb4_ip", "tb5_ip", "tb4_ip_mtu9000", "ip"):
        if bw <= 0.0 or (20e9 <= bw < 60e9):
            return FLEET_TRANSPORT_PROFILES["tb_ip_mtu9000"]
        if bw >= 60e9:
            return TransportProfile(
                name="tb5_ip_mtu9000",
                kind="point_to_point_ip",
                rate_gbs=nom_rate_gbs,
                latency_us=44.3,
                doorbell_alpha_us=12.0,
                lane_wr_depth=256,
                max_qp=0,
                max_wr_bytes=1048576,
                zero_copy=False,
                gpu_ring=False,
                cpu_dram_amplification=2.0,
                bandwidth_bps=bw_int,
                hop_alpha_us=44.3,
                db_gather_alpha_us=48.0,
            )

    if tr_key in ("eth", "ethernet", "switch", "tcp"):
        if 0.0 < bw <= 1.5e9:
            return FLEET_TRANSPORT_PROFILES["eth_1g_switch"]
        lat = 25.0 if bw >= 10e9 else 294.0
        db_a = 12.0 if bw >= 10e9 else 40.0
        dbg_a = 48.0 if bw >= 10e9 else 120.0
        return TransportProfile(
            name=f"eth_{max(1, int(round(bw / 1e9)))}g",
            kind="port_capacitated_switch",
            rate_gbs=nom_rate_gbs,
            latency_us=lat,
            doorbell_alpha_us=db_a,
            lane_wr_depth=128,
            max_qp=0,
            max_wr_bytes=1048576,
            zero_copy=False,
            gpu_ring=False,
            cpu_dram_amplification=2.0,
            bandwidth_bps=bw_int,
            hop_alpha_us=lat,
            db_gather_alpha_us=dbg_a,
        )

    if bw >= 300e9:
        return FLEET_TRANSPORT_PROFILES["cx_ib_400g"]
    if bw >= 150e9:
        return FLEET_TRANSPORT_PROFILES["cx_ib_200g"]
    if bw >= 90e9:
        return FLEET_TRANSPORT_PROFILES["cx_ib_100g"]
    if bw >= 60e9:
        return FLEET_TRANSPORT_PROFILES["tb5_ibv"]
    if bw >= 20e9:
        return FLEET_TRANSPORT_PROFILES["tb4_ibv"]
    return TransportProfile(
        name=f"{tr_key or 'eth'}_{max(1, int(round(bw / 1e9)))}g",
        kind="point_to_point_ip",
        rate_gbs=nom_rate_gbs,
        latency_us=12.0,
        doorbell_alpha_us=0.250,
        lane_wr_depth=256,
        max_qp=0,
        max_wr_bytes=1048576,
        zero_copy=False,
        gpu_ring=False,
        cpu_dram_amplification=2.0,
        bandwidth_bps=bw_int,
        hop_alpha_us=12.0,
        db_gather_alpha_us=12.0,
    )


@dataclass(frozen=True)
class DmaDriverCaps:
    """Declarative RDMA/DMA switch driver capability record mirroring
    ``rdma/mesh-caps.h:struct mesh_dma_caps`` verbatim.
    """

    page_bytes: int = 4096
    bulk_stride_pages: int = 8
    direct_ring_slots: int = 1024
    gpu_ring_slots: int = 1024
    gen_slots: int = 4
    desc_flush_entries: int = 240
    max_wrs_per_desc: int = 24
    lane_wr_depth: int = 254
    max_row_strips: int = 16
    hop_alpha_us: float = 2.90
    doorbell_alpha_us: float = 0.015
    db_gather_alpha_us: float = 2.0

    @classmethod
    def from_transport_profiles(
        cls,
        profiles: Sequence[TransportProfile],
        *,
        structural: DmaDriverCaps | None = None,
    ) -> DmaDriverCaps:
        base = structural if structural is not None else cls()
        profs = tuple(profiles)
        if not profs:
            return cls(
                page_bytes=int(base.page_bytes),
                bulk_stride_pages=int(base.bulk_stride_pages),
                direct_ring_slots=int(base.direct_ring_slots),
                gpu_ring_slots=int(base.gpu_ring_slots),
                gen_slots=int(base.gen_slots),
                desc_flush_entries=int(base.desc_flush_entries),
                max_wrs_per_desc=int(base.max_wrs_per_desc),
                lane_wr_depth=int(base.lane_wr_depth),
                max_row_strips=int(base.max_row_strips),
                hop_alpha_us=float(base.hop_alpha_us),
                doorbell_alpha_us=float(base.doorbell_alpha_us),
                db_gather_alpha_us=float(base.db_gather_alpha_us),
            )
        return cls(
            page_bytes=int(base.page_bytes),
            bulk_stride_pages=int(base.bulk_stride_pages),
            direct_ring_slots=int(base.direct_ring_slots),
            gpu_ring_slots=int(base.gpu_ring_slots),
            gen_slots=int(base.gen_slots),
            desc_flush_entries=int(base.desc_flush_entries),
            max_wrs_per_desc=int(base.max_wrs_per_desc),
            lane_wr_depth=min(max(1, int(p.lane_wr_depth)) for p in profs),
            max_row_strips=int(base.max_row_strips),
            hop_alpha_us=max(max(0.05, float(p.eff_hop_alpha_us)) for p in profs),
            doorbell_alpha_us=max(max(0.001, float(p.doorbell_alpha_us)) for p in profs),
            db_gather_alpha_us=max(max(0.5, float(p.db_gather_alpha_us)) for p in profs),
        )

    @classmethod
    def from_mesh_stat(cls, stat: Mapping[str, Any]) -> DmaDriverCaps:
        dc = stat.get("dma_caps")
        structural = cls.from_dict(dc) if (isinstance(dc, Mapping) and dc) else cls()

        m = stat.get("map")
        raw_links = m.get("links") if isinstance(m, Mapping) else None
        if isinstance(raw_links, Sequence) and raw_links:
            has_transport_tag = any(
                isinstance(e, Sequence)
                and not isinstance(e, (str, bytes))
                and len(e) >= 4
                and e[3] is not None
                for e in raw_links
            )
            if has_transport_tag:
                link_profiles: list[TransportProfile] = []
                for e in raw_links:
                    if not isinstance(e, Sequence) or isinstance(e, (str, bytes)) or len(e) < 3:
                        continue
                    bps_raw = e[2]
                    bps = float(bps_raw) if (bps_raw is not None and float(bps_raw) > 0.0) else 40e9
                    tr = str(e[3]) if (len(e) >= 4 and e[3] is not None) else "ibv"
                    link_profiles.append(resolve_transport_profile(bps, tr))
                if link_profiles:
                    return cls.from_transport_profiles(link_profiles, structural=structural)

        peers = stat.get("peers")
        if isinstance(peers, Sequence) and peers:
            peer_dicts = [p for p in peers if isinstance(p, Mapping)]
            paired_peers = [p for p in peer_dicts if p.get("phase") in (None, "PAIRED")]
            active_peers = paired_peers if paired_peers else peer_dicts
            peer_profiles: list[TransportProfile] = []
            for p in active_peers:
                peer_tr = p.get("transport")
                bw = p.get("bandwidth")
                if peer_tr is None and bw is None:
                    continue
                bps = float(bw) if (bw is not None and float(bw) > 0.0) else 40e9
                peer_profiles.append(resolve_transport_profile(bps, str(peer_tr or "ibv")))
            if peer_profiles:
                return cls.from_transport_profiles(peer_profiles, structural=structural)

        return structural

    @classmethod
    def from_transport_profile(cls, prof: TransportProfile) -> DmaDriverCaps:
        return cls.from_transport_profiles((prof,))

    @classmethod
    def from_live_mesh0(cls, *, force_refresh: bool = False) -> DmaDriverCaps:
        global _LIVE_DMA_CAPS_CACHE
        import time as _time
        now_t = _time.monotonic()
        if not force_refresh and _LIVE_DMA_CAPS_CACHE is not None:
            cached_t, cached_caps = _LIVE_DMA_CAPS_CACHE
            if (now_t - cached_t) < 2.0:
                return cached_caps
        caps = cls()
        try:
            from .bridge import probe_live_mesh0_stat
            data = probe_live_mesh0_stat()
        except ImportError:
            data = None
        if isinstance(data, Mapping) and data.get("up"):
            caps = cls.from_mesh_stat(data)
        _LIVE_DMA_CAPS_CACHE = (now_t, caps)
        return caps

    @classmethod
    def default_mesh0(cls) -> DmaDriverCaps:
        return cls.from_live_mesh0()

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_bytes": int(self.page_bytes),
            "bulk_stride_pages": int(self.bulk_stride_pages),
            "direct_ring_slots": int(self.direct_ring_slots),
            "gpu_ring_slots": int(self.gpu_ring_slots),
            "gen_slots": int(self.gen_slots),
            "desc_flush_entries": int(self.desc_flush_entries),
            "max_wrs_per_desc": int(self.max_wrs_per_desc),
            "lane_wr_depth": int(self.lane_wr_depth),
            "max_row_strips": int(self.max_row_strips),
            "hop_alpha_us": float(self.hop_alpha_us),
            "doorbell_alpha_us": float(self.doorbell_alpha_us),
            "db_gather_alpha_us": float(self.db_gather_alpha_us),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DmaDriverCaps:
        return cls(
            page_bytes=int(data.get("page_bytes", 4096)),
            bulk_stride_pages=int(data.get("bulk_stride_pages", 8)),
            direct_ring_slots=int(data.get("direct_ring_slots", 1024)),
            gpu_ring_slots=int(data.get("gpu_ring_slots", 1024)),
            gen_slots=int(data.get("gen_slots", 4)),
            desc_flush_entries=int(data.get("desc_flush_entries", 240)),
            max_wrs_per_desc=int(data.get("max_wrs_per_desc", 24)),
            lane_wr_depth=int(data.get("lane_wr_depth", 254)),
            max_row_strips=int(data.get("max_row_strips", 16)),
            hop_alpha_us=float(data.get("hop_alpha_us", 2.90)),
            doorbell_alpha_us=float(data.get("doorbell_alpha_us", 0.015)),
            db_gather_alpha_us=float(data.get("db_gather_alpha_us", 2.0)),
        )


_LIVE_DMA_CAPS_CACHE: tuple[float, DmaDriverCaps] | None = None


@dataclass(frozen=True)
class TilePlan:
    """AOT-solved discrete NAX tile geometry & residency certificate."""

    tile_plan_id: int  # 1=16x16_ks2, 2=32x32_ks4, 3=64x64_db
    tile_m: int
    tile_n: int
    split_k: int
    n_sg: int
    sram_bytes: int
    est_us: float


_NAX_TILE_GEOMETRIES: tuple[tuple[int, int, int, int, int], ...] = (
    (TILE_PLAN_16X16_KS2, 16, 16, 2, 2),
    (TILE_PLAN_32X32_KS4, 32, 32, 4, 4),
    (TILE_PLAN_64X64_DB, 64, 64, 1, 4),
)


def solve_tile_plan(
    node: NodeArch,
    M: int,
    N: int,
    K: int,
    bpe: float = 2.0,
) -> TilePlan:
    """Closed-form discrete DP over hardware-legal NAX geometries on ``NodeArch``.

    Minimizes exact SRAM-bounded residency + wave count + NAX/DRAM/unpack roofline
    + K-loop synchronization & split-K reduction latency with zero magic ``M`` cutoffs.
    """
    m_v = max(1, int(M))
    n_v = max(1, int(N))
    k_v = max(1, int(K))
    bpe_v = max(0.0, float(bpe))

    cu = node.primary_cu
    k_step = max(1, int(node.fwht_quantum))
    n_cores = max(1, int(node.total_cus))
    clock_ghz = max(0.1, float(node.primary_die.clock_ghz))
    mma_spec = (
        cu.mma_for(HwOperand.I8)
        or cu.mma_for(HwOperand.BF16)
        or cu.mma_for(HwOperand.F16)
        or cu.mma_units[0]
    )
    cu_mma_ops_per_us = float(mma_spec.ops_per_cycle) * clock_ghz * 1e3
    cu_alu_ops_per_us = float(cu.alu_f32_ops_per_cycle) * clock_ghz * 1e3
    sram_bytes_per_us = float(cu.sram_bw_bytes_per_cycle) * clock_ghz * 1e3
    dram_bw_gbs = max(1e-6, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency))
    l2_bw_gbs = max(dram_bw_gbs, float(sum(d.l2_bw_gbs for d in node.dies)))

    w_tot = float(n_v) * float(k_v) * (bpe_v / 8.0)
    x_tot = float(m_v) * float(k_v)
    y_tot = float(m_v) * float(n_v) * 2.0
    l2_hit = min(1.0, float(node.total_l2_bytes) / max(w_tot + x_tot, 1.0))
    eff_mem_bw_gbs = l2_hit * l2_bw_gbs + (1.0 - l2_hit) * dram_bw_gbs
    cu_mem_bytes_per_us = (eff_mem_bw_gbs * 1e3) / float(n_cores)
    t_cold_dram = (w_tot + x_tot + y_tot) / (dram_bw_gbs * 1e3)

    barrier_us = 64.0 / (clock_ghz * 1e3)
    hide_target = max(1.0, float(cu.warp_schedulers) / 2.0)
    n_k_steps = (k_v + k_step - 1) // k_step

    best: TilePlan | None = None
    for plan_id, tm, tn, ks, n_sg in _NAX_TILE_GEOMETRIES:
        stages = 2 if ks == 1 else ks
        red_bytes = (ks * tm * tn * 4) if ks > 1 else 0
        sram_bytes = stages * tn * k_step + red_bytes + 64 + (tm + tn) * 4
        if sram_bytes > cu.usable_sram_bytes:
            continue
        if ks > 1 and k_v < ks * k_step:
            continue

        sram_res = cu.usable_sram_bytes // max(1, sram_bytes)
        warp_res = cu.max_warps_per_cu // max(1, n_sg)
        w_res = max(1, min(cu.max_resident_tgs_per_cu, sram_res, warp_res))

        grid_m = (m_v + tm - 1) // tm
        grid_n = (n_v + tn - 1) // tn
        total_tgs = grid_m * grid_n
        tgs_per_cu = (total_tgs + n_cores - 1) // n_cores
        occ_tgs_cu = min(float(w_res), float(total_tgs) / float(n_cores))

        sched_eff = min(
            1.0,
            (max(1.0, occ_tgs_cu) * float(n_sg)) / float(max(1, cu.warp_schedulers)),
        )
        pipe_eff = min(1.0, (occ_tgs_cu * float(ks)) / hide_target)
        cu_eff = sched_eff * (0.55 + 0.45 * pipe_eff)

        t_mma_tile = (2.0 * float(tm) * float(tn) * float(k_v)) / max(cu_mma_ops_per_us * cu_eff, 1e-6)
        t_unpack_tile = (float(tn) * float(k_v) * (4.0 + bpe_v)) / max(cu_alu_ops_per_us * cu_eff, 1e-6)
        tile_mem_bytes = float(tm) * float(k_v) + float(tn) * float(k_v) * (bpe_v / 8.0) + float(tm) * float(tn) * 2.0
        t_dram_tile = tile_mem_bytes / max(cu_mem_bytes_per_us * cu_eff, 1e-6)

        if ks == 1:
            t_body = max(t_mma_tile, t_dram_tile, t_unpack_tile)
            t_sync = (float(n_k_steps) * barrier_us) / max(1.0, occ_tgs_cu)
            t_ks_red = 0.0
        else:
            t_body = max(t_mma_tile, t_dram_tile) + t_unpack_tile
            t_sync = barrier_us / max(1.0, occ_tgs_cu)
            t_ks_red = (
                (2.0 * float(ks) * float(tm) * float(tn) * 4.0) / max(sram_bytes_per_us, 1e-6)
                + (float(ks) * float(tm) * float(tn)) / max(cu_alu_ops_per_us, 1e-6)
            )

        est_us = float(node.launch_alpha_us) + max(
            float(tgs_per_cu) * (t_body + t_sync + t_ks_red),
            t_cold_dram,
        )
        cand = TilePlan(
            tile_plan_id=plan_id,
            tile_m=tm,
            tile_n=tn,
            split_k=ks,
            n_sg=n_sg,
            sram_bytes=sram_bytes,
            est_us=round(est_us, 4),
        )
        if best is None or cand.est_us < best.est_us - 1e-9 or (
            abs(cand.est_us - best.est_us) <= 1e-9 and cand.tile_plan_id > best.tile_plan_id
        ):
            best = cand

    if best is None:
        raise ValueError(
            f"No SRAM-feasible NAX tile geometry for node={node.sku_id!r} "
            f"(usable_sram={cu.usable_sram_bytes}, M={M}, N={N}, K={K})"
        )
    return best


@dataclass(frozen=True)
class CrossingLinkSummary:
    """Pure link-graph metrics extracted from ``ClusterGraph`` for one crossing source."""

    src_rank: Any
    peer_ranks: tuple[Any, ...]
    n_peers: int
    min_hop: int
    max_hop: int
    n_relayed_peers: int
    n_direct_ports: int
    min_hop_bw_gbs: float
    mp_bw_gbs: float
    extra_mp_hops: int
    db_gather_bw_gbs: float


@dataclass(frozen=True)
class CrossingSpec:
    """Declarative input specification for one collective crossing in a compiled graph."""

    crossing_id: int
    pages_per_frame: int
    grid_x: int
    compute_us: float
    link_summary: CrossingLinkSummary
    allow_direct_ring: bool = True
    allow_strips: bool = True


@dataclass(frozen=True)
class CrossingTransportPlan:
    """AOT-solved, certificate-verified transport plan for one graph crossing."""

    crossing_id: int
    transport_mode: int  # 1=DB_GATHER, 2=DIRECT_RING
    strip_count: int
    multipath: int
    est_us: float
    ring_slots_used: int
    certificate_ok: bool


def _resolve_cluster_node(cluster: ClusterGraph, rank_or_node: Any) -> Any:
    if rank_or_node in cluster.topology.nodes:
        return rank_or_node
    if isinstance(rank_or_node, int) and 0 <= rank_or_node < len(cluster.node_ids):
        return cluster.node_ids[rank_or_node]
    raise KeyError(f"Node/rank {rank_or_node!r} not found in ClusterGraph {cluster.node_ids}")


def _shortest_path_bottleneck_bw(topo: TopologyGraph, src: Any, dst: Any, target_hop: int) -> float:
    """Maximum bottleneck bandwidth among all shortest paths of exact length ``target_hop``."""
    if src == dst or target_hop <= 0:
        return math.inf
    if target_hop == 1:
        lk = topo.adj.get(src, {}).get(dst)
        return float(lk.rate_gbs) if lk is not None else 0.0
    dist_from_src = topo.hop_distances()
    best_bw: dict[Any, float] = {src: math.inf}
    layer: set[Any] = {src}
    for d in range(target_hop):
        nxt_layer: set[Any] = set()
        for u in layer:
            u_bw = best_bw[u]
            for v, lk in topo.adj.get(u, {}).items():
                if dist_from_src.get((src, v)) == d + 1:
                    cand = min(u_bw, float(lk.rate_gbs))
                    if cand > best_bw.get(v, 0.0):
                        best_bw[v] = cand
                    nxt_layer.add(v)
        layer = nxt_layer
    return best_bw.get(dst, 0.0)


def _min_alt_hop_without_direct(topo: TopologyGraph, src: Any, dst: Any) -> int | None:
    """Shortest hop distance from ``src`` to ``dst`` excluding direct edge ``(src, dst)``."""
    from collections import deque

    seen = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        du = seen[u]
        for v in topo.adj.get(u, {}):
            if u == src and v == dst:
                continue
            if v == dst:
                return du + 1
            if v not in seen:
                seen[v] = du + 1
                q.append(v)
    return None


def extract_link_summary_from_cluster(
    cluster: ClusterGraph,
    src_rank: int | Any,
    peer_ranks: Sequence[int | Any],
) -> CrossingLinkSummary:
    """Extract exact hop, relay, port, min-hop BW, and disjoint-path max-flow summary."""
    topo = cluster.topology
    src = _resolve_cluster_node(cluster, src_rank)
    peers = tuple(
        dict.fromkeys(
            _resolve_cluster_node(cluster, p)
            for p in peer_ranks
            if _resolve_cluster_node(cluster, p) != src
        )
    )
    if not peers:
        return CrossingLinkSummary(
            src_rank=src,
            peer_ranks=(),
            n_peers=0,
            min_hop=0,
            max_hop=0,
            n_relayed_peers=0,
            n_direct_ports=1,
            min_hop_bw_gbs=math.inf,
            mp_bw_gbs=math.inf,
            extra_mp_hops=0,
            db_gather_bw_gbs=math.inf,
        )

    dist = topo.hop_distances()
    peer_hops: list[int] = []
    minhop_bws: list[float] = []
    mp_bws: list[float] = []
    extra_hops_list: list[int] = []
    direct_cables_list: list[int] = []
    relayed = 0

    for p in peers:
        h = dist.get((src, p))
        if h is None:
            raise ValueError(f"Peer {p!r} is unreachable from {src!r} in ClusterGraph")
        peer_hops.append(h)
        lk = topo.adj.get(src, {}).get(p)
        mf = float(topo.max_flow([src], [p]))
        if lk is not None and h == 1:
            cables = max(1, int(lk.cables))
            direct_cables_list.append(cables)
            single_bw = float(lk.rate_gbs) / float(cables)
            if cables >= 2:
                # Single-cable min-hop vs parallel multi-cable direct striping (0 extra hops)
                minhop_bws.append(single_bw)
                if mf > float(lk.rate_gbs) + 1e-6:
                    alt_h = _min_alt_hop_without_direct(topo, src, p)
                    mp_bws.append(mf)
                    extra_hops_list.append(max(1, (alt_h - 1)) if alt_h is not None else 1)
                else:
                    mp_bws.append(float(lk.rate_gbs))
                    extra_hops_list.append(0)
            else:
                minhop_bws.append(float(lk.rate_gbs))
                if mf > float(lk.rate_gbs) + 1e-6:
                    alt_h = _min_alt_hop_without_direct(topo, src, p)
                    mp_bws.append(mf)
                    extra_hops_list.append(max(1, (alt_h - 1)) if alt_h is not None else 1)
                else:
                    mp_bws.append(float(lk.rate_gbs))
                    extra_hops_list.append(0)
        else:
            relayed += 1
            sp_bw = _shortest_path_bottleneck_bw(topo, src, p, h)
            minhop_bws.append(max(sp_bw, 1e-6))
            mp_bws.append(max(mf, sp_bw, 1e-6))
            # Disjoint relay paths at the same shortest hop length add 0 extra hops; longer add 1.
            extra_hops_list.append(0 if mf <= sp_bw + 1e-6 else 1)

    egress_cap = max(1e-6, float(topo.egress_capacity(src)))
    # Multi-peer multicast/gather splits source egress or saturates peer bottleneck cut.
    min_hop_bw = min(min(minhop_bws), egress_cap)
    mp_bw = min(min(mp_bws), egress_cap)
    sub = (src, *peers)
    db_bw = max(1e-6, min(egress_cap, float(topo.bottleneck_rate_gbs(sub))))
    n_direct_ports = (
        sum(direct_cables_list)
        if (direct_cables_list and relayed == 0)
        else max(1, sum(int(lk.cables) for lk in topo.adj.get(src, {}).values()))
    )
    return CrossingLinkSummary(
        src_rank=src,
        peer_ranks=peers,
        n_peers=len(peers),
        min_hop=min(peer_hops),
        max_hop=max(peer_hops),
        n_relayed_peers=relayed,
        n_direct_ports=max(1, n_direct_ports),
        min_hop_bw_gbs=round(min_hop_bw, 4),
        mp_bw_gbs=round(mp_bw, 4),
        extra_mp_hops=max(extra_hops_list) if extra_hops_list else 0,
        db_gather_bw_gbs=round(db_bw, 4),
    )


def solve_multipath_flow(
    caps: DmaDriverCaps,
    strip_pages: int,
    min_hop: int,
    min_hop_bw_gbs: float,
    mp_bw_gbs: float,
    extra_mp_hops: int,
) -> tuple[int, float]:
    """Exact multi-commodity flow comparison deciding ``multipath ∈ {0, 1}``.

    Selects ``multipath = 1`` iff ``T_mp(B_s, G) < T_minhop(B_s, G)``.
    Zero ``unique_bulk8 >= 8`` thresholds.
    """
    b_strip = float(max(1, int(strip_pages))) * float(caps.page_bytes)
    h_min = max(0, int(min_hop))
    dh = max(0, int(extra_mp_hops))
    bw_mh = max(1e-6, float(min_hop_bw_gbs))
    bw_mp = max(1e-6, float(mp_bw_gbs))

    t_minhop = float(h_min) * float(caps.hop_alpha_us) + b_strip / (bw_mh * 1e3)
    t_mp = float(h_min + dh) * float(caps.hop_alpha_us) + b_strip / (bw_mp * 1e3)
    if bw_mp > bw_mh + 1e-9 and t_mp < t_minhop - 1e-9:
        return (1, round(t_mp, 4))
    return (0, round(t_minhop, 4))


def _coerce_crossing_spec(item: CrossingSpec | Mapping[str, Any], default_idx: int) -> CrossingSpec:
    if isinstance(item, CrossingSpec):
        return item
    cid = int(item.get("crossing_id", default_idx))
    ppf = max(1, int(item["pages_per_frame"]))
    grid_x = max(1, int(item.get("grid_x", 1)))
    compute_us = max(0.0, float(item.get("compute_us", 0.0)))
    ls = item.get("link_summary")
    if ls is None:
        if "cluster" in item:
            ls = extract_link_summary_from_cluster(
                item["cluster"],
                item.get("src_rank", 0),
                item.get("peer_ranks", ()),
            )
        else:
            n_peers = max(1, int(item.get("n_peers", 1)))
            max_hop = max(1, int(item.get("max_hop", 1)))
            min_hop = max(1, int(item.get("min_hop", 1)))
            n_relayed = int(item.get("n_relayed_peers", 0 if max_hop <= 1 else 1))
            n_ports = max(1, int(item.get("n_direct_ports", 1)))
            mh_bw = float(item.get("min_hop_bw_gbs", 10.0))
            mp_bw = float(item.get("mp_bw_gbs", mh_bw))
            extra_h = int(item.get("extra_mp_hops", 0))
            db_bw = float(item.get("db_gather_bw_gbs", mp_bw))
            ls = CrossingLinkSummary(
                src_rank=item.get("src_rank", 0),
                peer_ranks=tuple(item.get("peer_ranks", tuple(range(1, n_peers + 1)))),
                n_peers=n_peers,
                min_hop=min_hop,
                max_hop=max_hop,
                n_relayed_peers=n_relayed,
                n_direct_ports=n_ports,
                min_hop_bw_gbs=mh_bw,
                mp_bw_gbs=mp_bw,
                extra_mp_hops=extra_h,
                db_gather_bw_gbs=db_bw,
            )
    return CrossingSpec(
        crossing_id=cid,
        pages_per_frame=ppf,
        grid_x=grid_x,
        compute_us=compute_us,
        link_summary=ls,
        allow_direct_ring=bool(item.get("allow_direct_ring", True)),
        allow_strips=bool(item.get("allow_strips", True)),
    )


def _check_single_crossing_direct_ring(
    spec: CrossingSpec,
    strip_count: int,
    caps: DmaDriverCaps,
) -> tuple[bool, tuple[str, ...]]:
    """Verify per-crossing credit and divisibility certificates for ``DIRECT_RING``."""
    reasons: list[str] = []
    s_c = int(strip_count)
    ppf = int(spec.pages_per_frame)
    gx = int(spec.grid_x)
    link = spec.link_summary
    bulk = max(1, int(caps.bulk_stride_pages))

    if not spec.allow_direct_ring:
        reasons.append(f"crossing[{spec.crossing_id}]: direct_ring disallowed by spec")
    if s_c < 1 or s_c > int(caps.max_row_strips):
        reasons.append(
            f"crossing[{spec.crossing_id}]: strip_count={s_c} outside [1, {caps.max_row_strips}]"
        )
    if s_c > 1:
        if not spec.allow_strips:
            reasons.append(f"crossing[{spec.crossing_id}]: strips disallowed by spec")
        if (gx % s_c) != 0:
            reasons.append(f"crossing[{spec.crossing_id}]: grid_x={gx} not divisible by S_c={s_c}")
        if (ppf % s_c) != 0:
            reasons.append(f"crossing[{spec.crossing_id}]: pages_per_frame={ppf} not divisible by S_c={s_c}")
        elif ((ppf // s_c) % bulk) != 0:
            reasons.append(
                f"crossing[{spec.crossing_id}]: strip_pages={ppf // s_c} not divisible by bulk_stride={bulk}"
            )

    # Certificate 2: Send-Lane Credit & Acyclic Direct-Chain Certificate.
    # Direct-clique (max_hop <= 1) requires each single strip push to fit within per-port
    # lane_wr_depth; non-clique (max_hop > 1) requires total in-flight WRs across peers to
    # fit strictly inside the non-blocking multi-gen relay window.
    strip_pages = max(1, ppf // max(1, s_c))
    total_wrs_per_strip = max(1, int(link.n_peers)) * ((strip_pages + bulk - 1) // bulk)
    if link.max_hop > 1:
        credit_window = int(caps.lane_wr_depth) // max(
            1, int(caps.gen_slots) * max(1, int(link.n_relayed_peers))
        )
        wrs_per_peer_frame = (ppf + bulk - 1) // bulk
        total_wrs_in_flight = max(1, int(link.n_peers)) * wrs_per_peer_frame
        if total_wrs_per_strip > credit_window or total_wrs_in_flight > credit_window:
            reasons.append(
                f"crossing[{spec.crossing_id}]: relay WR credit exceeded "
                f"(wrs_strip={total_wrs_per_strip}, wrs_frame={total_wrs_in_flight} > limit={credit_window})"
            )
    else:
        ports = max(1, int(link.n_direct_ports))
        wrs_per_port = (total_wrs_per_strip + ports - 1) // ports
        if wrs_per_port > int(caps.lane_wr_depth):
            reasons.append(
                f"crossing[{spec.crossing_id}]: direct-port WR depth exceeded "
                f"(wrs_per_port={wrs_per_port} > lane_wr_depth={caps.lane_wr_depth})"
            )

    return (len(reasons) == 0, tuple(reasons))


def verify_crossing_plan(
    plans: CrossingTransportPlan | Sequence[CrossingTransportPlan],
    crossings_spec: CrossingSpec | Mapping[str, Any] | Sequence[CrossingSpec | Mapping[str, Any]],
    caps: DmaDriverCaps | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Fail-closed verifier checking ALL 3 formal crossing transport certificates:

    1. Global ring-slot conservation: ``gen_slots * sum(S_c for DIRECT_RING) < direct_ring_slots``.
    2. Per-crossing send-lane credit & acyclic relay certificate.
    3. Per-crossing exact ``grid_x``, ``pages_per_frame``, and ``bulk_stride`` divisibility.
    """
    eff_caps = caps if caps is not None else DmaDriverCaps.from_live_mesh0()
    plan_list = (plans,) if isinstance(plans, CrossingTransportPlan) else tuple(plans)
    spec_raw = (
        (crossings_spec,)
        if isinstance(crossings_spec, (CrossingSpec, Mapping))
        else tuple(crossings_spec)
    )
    if len(plan_list) != len(spec_raw):
        return (False, (f"plan count {len(plan_list)} != crossing spec count {len(spec_raw)}",))

    specs = tuple(_coerce_crossing_spec(s, idx) for idx, s in enumerate(spec_raw))
    violations: list[str] = []
    total_direct_strips = 0

    for pl, sp in zip(plan_list, specs):
        if pl.transport_mode == TRANSPORT_DB_GATHER:
            if pl.strip_count != 1:
                violations.append(
                    f"crossing[{sp.crossing_id}]: DB_GATHER requires strip_count=1, got {pl.strip_count}"
                )
            if pl.ring_slots_used != 0:
                violations.append(
                    f"crossing[{sp.crossing_id}]: DB_GATHER requires ring_slots_used=0, got {pl.ring_slots_used}"
                )
        elif pl.transport_mode == TRANSPORT_DIRECT_RING:
            ok_c, reasons = _check_single_crossing_direct_ring(sp, pl.strip_count, eff_caps)
            if not ok_c:
                violations.extend(reasons)
            total_direct_strips += int(pl.strip_count)
        else:
            violations.append(
                f"crossing[{sp.crossing_id}]: unknown transport_mode={pl.transport_mode}"
            )

    eff_ring_slots = (
        min(int(eff_caps.direct_ring_slots), int(eff_caps.gpu_ring_slots))
        if int(eff_caps.gpu_ring_slots) > 0
        else int(eff_caps.direct_ring_slots)
    )
    total_ring_slots = int(eff_caps.gen_slots) * total_direct_strips
    if total_ring_slots >= eff_ring_slots:
        violations.append(
            f"ring_slot_conservation violated: gen_slots*sum(S_c)={total_ring_slots} "
            f">= eff_ring_slots={eff_ring_slots}"
        )

    return (len(violations) == 0, tuple(violations))


def solve_graph_transport_plan(
    crossings_spec: Sequence[CrossingSpec | Mapping[str, Any]],
    caps: DmaDriverCaps | None = None,
) -> tuple[CrossingTransportPlan, ...]:
    """Exact 1D Knapsack DP across all graph crossings under shared ring-slot capacity
    ``R_budget = (caps.direct_ring_slots - 1) // caps.gen_slots``.

    Jointly selects ``(transport_mode, strip_count, multipath)`` per crossing subject
    to all 3 formal certificates (ring-slot conservation, send-lane credit acyclicity,
    and exact tile/Bulk8 divisibility).
    """
    eff_caps = caps if caps is not None else DmaDriverCaps.from_live_mesh0()
    specs = tuple(_coerce_crossing_spec(s, idx) for idx, s in enumerate(crossings_spec))
    if not specs:
        return ()

    eff_ring_slots = (
        min(int(eff_caps.direct_ring_slots), int(eff_caps.gpu_ring_slots))
        if int(eff_caps.gpu_ring_slots) > 0
        else int(eff_caps.direct_ring_slots)
    )
    r_budget = max(0, (eff_ring_slots - 1) // max(1, int(eff_caps.gen_slots)))
    bulk = max(1, int(eff_caps.bulk_stride_pages))

    # Build feasible (cost_r, est_us, CrossingTransportPlan) menu for each crossing.
    menus: list[list[tuple[int, float, CrossingTransportPlan]]] = []
    for sp in specs:
        link = sp.link_summary
        ppf = int(sp.pages_per_frame)
        c_us = float(sp.compute_us)
        opts: list[tuple[int, float, CrossingTransportPlan]] = []

        # Option 0: DB_GATHER (always credit-safe, 0 direct-ring slots).
        db_mp, _ = solve_multipath_flow(
            eff_caps,
            ppf,
            link.min_hop,
            link.min_hop_bw_gbs,
            link.mp_bw_gbs,
            link.extra_mp_hops,
        )
        t_wire_db = (
            float(link.max_hop) * float(eff_caps.hop_alpha_us)
            + (float(ppf) * float(eff_caps.page_bytes)) / (max(1e-6, float(link.db_gather_bw_gbs)) * 1e3)
        )
        t_db = c_us + t_wire_db + float(eff_caps.db_gather_alpha_us)
        opts.append(
            (
                0,
                t_db,
                CrossingTransportPlan(
                    crossing_id=sp.crossing_id,
                    transport_mode=TRANSPORT_DB_GATHER,
                    strip_count=1,
                    multipath=db_mp,
                    est_us=round(t_db, 4),
                    ring_slots_used=0,
                    certificate_ok=True,
                ),
            )
        )

        # Direct-ring options over all certificate-passing strip counts S_c in 1..max_row_strips.
        max_s = min(int(eff_caps.max_row_strips), r_budget) if sp.allow_strips else min(1, r_budget)
        k_ports = max(1, int(link.n_direct_ports))
        n_peers_eff = max(1, int(link.n_peers))
        cables_per_peer = max(1, k_ports // n_peers_eff)
        for s_c in range(1, max_s + 1):
            ok_c, _ = _check_single_crossing_direct_ring(sp, s_c, eff_caps)
            if not ok_c:
                continue
            strip_pages = max(1, ppf // s_c)
            n_bulk8_strip = max(1, strip_pages // bulk)
            k_eff_peer = min(cables_per_peer, n_bulk8_strip)
            if k_eff_peer < cables_per_peer and link.extra_mp_hops == 0:
                eff_mp_bw = float(link.mp_bw_gbs) * (float(k_eff_peer) / float(cables_per_peer))
                eff_mh_bw = min(float(link.min_hop_bw_gbs), eff_mp_bw)
            else:
                eff_mp_bw = float(link.mp_bw_gbs)
                eff_mh_bw = float(link.min_hop_bw_gbs)

            mp, _ = solve_multipath_flow(
                eff_caps,
                strip_pages,
                link.min_hop,
                eff_mh_bw,
                eff_mp_bw,
                link.extra_mp_hops,
            )
            eff_bw = eff_mp_bw if mp else eff_mh_bw
            eff_hops = int(link.min_hop) + (int(link.extra_mp_hops) if mp else 0)
            t_wire = (
                float(eff_hops) * float(eff_caps.hop_alpha_us)
                + (float(ppf) * float(eff_caps.page_bytes)) / (max(1e-6, eff_bw) * 1e3)
            )
            # Each strip pushes active local port rings + 1 tail completion ring.
            active_port_pushes = min(k_ports, n_peers_eff * n_bulk8_strip)
            db_pushes = active_port_pushes + 1
            overlap = (float(s_c - 1) / float(s_c)) * min(c_us, t_wire)
            t_dir = c_us + t_wire + float(s_c * db_pushes) * float(eff_caps.doorbell_alpha_us) - overlap
            opts.append(
                (
                    s_c,
                    t_dir,
                    CrossingTransportPlan(
                        crossing_id=sp.crossing_id,
                        transport_mode=TRANSPORT_DIRECT_RING,
                        strip_count=s_c,
                        multipath=mp,
                        est_us=round(t_dir, 4),
                        ring_slots_used=int(eff_caps.gen_slots) * s_c,
                        certificate_ok=True,
                    ),
                )
            )
        menus.append(opts)

    # Exact 1D Knapsack DP over r in [0, r_budget].
    # Lexicographic objective (n_db_fallbacks, total_est_us) prefers TRANSPORT_DIRECT_RING
    # unilaterally on /mesh0 whenever certificate-valid and within ring-slot capacity.
    n_cross = len(specs)
    dp_fb: list[int] = [n_cross + 1] * (r_budget + 1)
    dp_us: list[float] = [math.inf] * (r_budget + 1)
    dp_fb[0] = 0
    dp_us[0] = 0.0
    back: list[list[tuple[int, CrossingTransportPlan] | None]] = []

    for i in range(n_cross):
        ndp_fb: list[int] = [n_cross + 1] * (r_budget + 1)
        ndp_us: list[float] = [math.inf] * (r_budget + 1)
        b_row: list[tuple[int, CrossingTransportPlan] | None] = [None] * (r_budget + 1)
        opts = menus[i]
        for r_prev in range(r_budget + 1):
            base_cost = dp_us[r_prev]
            if not math.isfinite(base_cost):
                continue
            base_fb = dp_fb[r_prev]
            for cost_r, est_us, pl in opts:
                r_new = r_prev + cost_r
                if r_new > r_budget:
                    continue
                cand_fb = base_fb + (1 if pl.transport_mode == TRANSPORT_DB_GATHER else 0)
                cand_cost = base_cost + est_us
                if cand_fb < ndp_fb[r_new] or (
                    cand_fb == ndp_fb[r_new] and cand_cost < ndp_us[r_new] - 1e-9
                ):
                    ndp_fb[r_new] = cand_fb
                    ndp_us[r_new] = cand_cost
                    b_row[r_new] = (r_prev, pl)
        dp_fb = ndp_fb
        dp_us = ndp_us
        back.append(b_row)

    best_r = 0
    best_fb = n_cross + 1
    best_total = math.inf
    for r in range(r_budget + 1):
        if dp_fb[r] < best_fb or (dp_fb[r] == best_fb and dp_us[r] < best_total - 1e-9):
            best_fb = dp_fb[r]
            best_total = dp_us[r]
            best_r = r

    chosen: list[CrossingTransportPlan] = []
    cur_r = best_r
    for i in range(n_cross - 1, -1, -1):
        step = back[i][cur_r]
        assert step is not None
        prev_r, pl = step
        chosen.append(pl)
        cur_r = prev_r
    chosen.reverse()

    ok_all, viols = verify_crossing_plan(chosen, specs, eff_caps)
    if not ok_all:
        raise ValueError(f"Crossing transport certificate violation: {viols}")
    return tuple(chosen)


@dataclass(frozen=True)
class TransportEdgeCap:
    """One directed physical point-to-point transport edge with explicit driver capability."""

    src: str
    dst: str
    transport: str
    rate_gbs: float
    latency_us: float
    dram_amplification: float = 1.0


@dataclass(frozen=True)
class SwitchedDomainCap:
    """Non-uniform port-capacitated switched Ethernet / L2 fabric domain.

    Modeled exactly as a virtual switch node ``switch_id`` with per-member
    ingress/egress port capacity ``port_rate_gbs`` and one-way transit ``latency_us``.
    """

    switch_id: str
    transport: str
    port_rate_gbs: float
    latency_us: float
    members: tuple[str, ...]
    dram_amplification: float = 2.0


@dataclass(frozen=True)
class MultiTransportFlowPlan:
    """Primal-dual certified multi-transport cut flow solution at message size ``msg_bytes``."""

    msg_bytes: int
    sources: tuple[str, ...]
    sinks: tuple[str, ...]
    makespan_us: float
    effective_bw_gbs: float
    bytes_by_transport: tuple[tuple[str, float], ...]
    rate_by_transport_gbs: tuple[tuple[str, float], ...]
    dual_cut_nodes: tuple[str, ...]
    dual_cut_capacity_bytes: float
    duality_gap_bytes: float
    switch_utilized: bool
    certificate_ok: bool


@dataclass(frozen=True)
class HeterogeneousStratumPlan:
    """AOT-solved multi-transport stratum assignment for a partially degraded fleet."""

    msg_bytes: int
    fast_rdma_nodes: tuple[str, ...]
    degraded_nodes: tuple[str, ...]
    rdma_ring_allreduce_us: float
    all12_tb4_only_makespan_us: float
    all12_with_switch_makespan_us: float
    switch_speedup_pct: float
    degraded_cut_tb4_only_us: float
    degraded_cut_with_switch_us: float
    degraded_cut_switch_gain_gbs: float
    recommended_mode: str  # "split_tp_rdma_pp_degraded" | "joint_12node_multitransport"
    node_compute_shares: tuple[tuple[str, float], ...]
    flow_certificate_ok: bool


@dataclass(frozen=True)
class HeterogeneousFabricGraph:
    """Declarative heterogeneous multi-transport cluster loaded from a capability file."""

    fleet_id: str
    nodes: tuple[tuple[str, NodeArch], ...]
    node_meta: Mapping[str, Mapping[str, Any]]
    transport_profiles: Mapping[str, TransportProfile]
    p2p_edges: tuple[TransportEdgeCap, ...]
    switched_domains: tuple[SwitchedDomainCap, ...]

    @classmethod
    def from_capability_file(
        cls,
        path: str,
        *,
        rdma_active: bool = True,
        include_switches: bool = True,
    ) -> HeterogeneousFabricGraph:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        profiles = {
            k: TransportProfile.from_dict(k, v)
            for k, v in raw["transport_profiles"].items()
        }
        node_entries: list[tuple[str, NodeArch]] = []
        meta_map: dict[str, dict[str, Any]] = {}
        for nd in raw["nodes"]:
            nid = str(nd["id"])
            sku = str(nd.get("sku", "apple_m6"))
            node_entries.append((nid, get_node_arch(sku)))
            meta_map[nid] = dict(nd)

        edges: list[TransportEdgeCap] = []
        for e in raw["tb4_physical_edges"]:
            u, v = str(e["u"]), str(e["v"])
            tr_name = (
                "tb4_rdma"
                if (rdma_active and bool(e.get("rdma_eligible", False)))
                else "tb4_ip_mtu9000"
            )
            prof = profiles[tr_name]
            edges.append(
                TransportEdgeCap(
                    src=u,
                    dst=v,
                    transport=tr_name,
                    rate_gbs=prof.rate_gbs,
                    latency_us=prof.latency_us,
                    dram_amplification=prof.cpu_dram_amplification,
                )
            )
            edges.append(
                TransportEdgeCap(
                    src=v,
                    dst=u,
                    transport=tr_name,
                    rate_gbs=prof.rate_gbs,
                    latency_us=prof.latency_us,
                    dram_amplification=prof.cpu_dram_amplification,
                )
            )

        switches: list[SwitchedDomainCap] = []
        if include_switches:
            for sw in raw.get("switched_domains", ()):
                tr_name = str(sw["transport"])
                prof = profiles[tr_name]
                switches.append(
                    SwitchedDomainCap(
                        switch_id=str(sw["id"]),
                        transport=tr_name,
                        port_rate_gbs=float(sw.get("port_rate_gbs", prof.rate_gbs)),
                        latency_us=float(sw.get("latency_us", prof.latency_us)),
                        members=tuple(str(m) for m in sw["members"]),
                        dram_amplification=prof.cpu_dram_amplification,
                    )
                )

        return cls(
            fleet_id=str(raw.get("fleet_id", "heterogeneous-fabric")),
            nodes=tuple(node_entries),
            node_meta=meta_map,
            transport_profiles=profiles,
            p2p_edges=tuple(edges),
            switched_domains=tuple(switches),
        )

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(nid for nid, _ in self.nodes)

    def rdma_nodes(self) -> tuple[str, ...]:
        return tuple(
            nid for nid in self.node_ids if bool(self.node_meta[nid].get("rdma_capable", False))
        )

    def degraded_nodes(self) -> tuple[str, ...]:
        return tuple(
            nid for nid in self.node_ids if not bool(self.node_meta[nid].get("rdma_capable", False))
        )

    def to_topology_graph(
        self,
        subset: Sequence[str] | None = None,
        *,
        allowed_transports: Sequence[str] | None = None,
    ) -> TopologyGraph:
        ids = tuple(self.node_ids if subset is None else subset)
        id_set = set(ids)
        allow = set(allowed_transports) if allowed_transports is not None else None
        links: list[DirectedLink] = []
        for e in self.p2p_edges:
            if e.src in id_set and e.dst in id_set:
                if allow is None or e.transport in allow:
                    links.append(DirectedLink(e.src, e.dst, 1, e.rate_gbs, e.latency_us))
        return TopologyGraph(ids, links)


def _edmonds_karp_bytes(
    vertices: Sequence[str],
    arcs: Sequence[tuple[str, str, float, str]],
    sources: Sequence[str],
    sinks: Sequence[str],
) -> tuple[float, dict[str, float], tuple[str, ...], float]:
    """Exact Edmonds-Karp max-flow + dual min-cut certificate over multi-transport arcs.

    Returns ``(total_flow, flow_by_transport, reachable_cut_S, dual_cut_cap)``.
    """
    from collections import deque

    S_NODE, T_NODE = "__SUPER_S__", "__SUPER_T__"
    adj: dict[str, list[list[Any]]] = {v: [] for v in vertices}
    adj[S_NODE] = []
    adj[T_NODE] = []

    def add_arc(u: str, v: str, cap: float, tag: str) -> None:
        if cap <= 0.0:
            return
        fwd = [v, cap, len(adj[v]), tag, cap]
        rev = [u, 0.0, len(adj[u]), "", 0.0]
        adj[u].append(fwd)
        adj[v].append(rev)

    inf_cap = sum(max(0.0, c) for _, _, c, _ in arcs) + 1.0
    for s in sources:
        if s in adj:
            add_arc(S_NODE, s, inf_cap, "")
    for t in sinks:
        if t in adj:
            add_arc(t, T_NODE, inf_cap, "")
    for u, v, cap, tag in arcs:
        if u in adj and v in adj and cap > 0.0:
            add_arc(u, v, cap, tag)

    total_flow = 0.0
    while True:
        parent: dict[str, tuple[str, int] | None] = {S_NODE: None}
        q = deque([S_NODE])
        while q and T_NODE not in parent:
            u = q.popleft()
            for idx, edge in enumerate(adj[u]):
                v, rem_cap = edge[0], edge[1]
                if v not in parent and rem_cap > 1e-9:
                    parent[v] = (u, idx)
                    q.append(v)
        if T_NODE not in parent:
            break
        aug = math.inf
        cur = T_NODE
        while cur != S_NODE:
            prev, idx = parent[cur]  # type: ignore[misc]
            aug = min(aug, adj[prev][idx][1])
            cur = prev
        cur = T_NODE
        while cur != S_NODE:
            prev, idx = parent[cur]  # type: ignore[misc]
            e_fwd = adj[prev][idx]
            e_rev = adj[cur][e_fwd[2]]
            e_fwd[1] -= aug
            e_rev[1] += aug
            cur = prev
        total_flow += aug

    # Residual reachability from S_NODE yields the exact dual min-cut (S*, T*).
    vis: set[str] = {S_NODE}
    q = deque([S_NODE])
    while q:
        u = q.popleft()
        for edge in adj[u]:
            if edge[1] > 1e-9 and edge[0] not in vis:
                vis.add(edge[0])
                q.append(edge[0])

    dual_cut_cap = 0.0
    flow_by_tr: dict[str, float] = {}
    for u in vis:
        for edge in adj[u]:
            v, rem_cap, _rev, tag, orig_cap = edge
            if orig_cap > 0.0 and v not in vis:
                dual_cut_cap += orig_cap
                if tag:
                    used = max(0.0, orig_cap - rem_cap)
                    flow_by_tr[tag] = flow_by_tr.get(tag, 0.0) + used

    cut_nodes = tuple(sorted(n for n in vis if n not in (S_NODE, T_NODE)))
    return total_flow, flow_by_tr, cut_nodes, dual_cut_cap


def solve_multitransport_flow_lp(
    fabric: HeterogeneousFabricGraph,
    sources: Sequence[str],
    sinks: Sequence[str],
    msg_bytes: int,
    *,
    include_switches: bool = True,
) -> MultiTransportFlowPlan:
    """Exact latency-coupled multi-transport makespan LP over ``HeterogeneousFabricGraph``.

    Solves ``min T`` subject to ``MaxFlow_G(e -> c_e * max(0, T - alpha_e)) >= msg_bytes``
    where ``G`` explicitly models both dedicated point-to-point links (``TB4_RDMA``,
    degraded ``TB4_IP``) and port-capacitated switched Ethernet domains (``u -> sw -> v``).
    Returns both the primal transport split and the dual saturated min-cut certificate.
    """
    src_t = tuple(sources)
    dst_t = tuple(sinks)
    b_req = float(max(0, int(msg_bytes)))
    if not src_t or not dst_t or b_req <= 0.0:
        return MultiTransportFlowPlan(
            msg_bytes=int(msg_bytes),
            sources=src_t,
            sinks=dst_t,
            makespan_us=0.0,
            effective_bw_gbs=math.inf,
            bytes_by_transport=(),
            rate_by_transport_gbs=(),
            dual_cut_nodes=src_t,
            dual_cut_capacity_bytes=0.0,
            duality_gap_bytes=0.0,
            switch_utilized=False,
            certificate_ok=True,
        )

    switches = fabric.switched_domains if include_switches else ()
    vertices = list(fabric.node_ids) + [sw.switch_id for sw in switches]

    def build_arcs(t_us: float) -> list[tuple[str, str, float, str]]:
        arcs: list[tuple[str, str, float, str]] = []
        for e in fabric.p2p_edges:
            avail_us = max(0.0, t_us - e.latency_us)
            if avail_us > 0.0:
                # rate_gbs * 1e3 = bytes/us
                cap_bytes = e.rate_gbs * 1e3 * avail_us
                arcs.append((e.src, e.dst, cap_bytes, e.transport))
        for sw in switches:
            avail_us = max(0.0, t_us - sw.latency_us)
            if avail_us > 0.0:
                cap_bytes = sw.port_rate_gbs * 1e3 * avail_us
                for m in sw.members:
                    arcs.append((m, sw.switch_id, cap_bytes, sw.transport))
                    arcs.append((sw.switch_id, m, cap_bytes, sw.transport))
        return arcs

    # Establish strict upper bound T_hi where F(T_hi) >= msg_bytes.
    all_lats = [e.latency_us for e in fabric.p2p_edges] + [sw.latency_us for sw in switches]
    lo = min(all_lats) if all_lats else 0.0
    hi = max(all_lats) + 1.0 if all_lats else 1.0
    while True:
        f_hi, _, _, _ = _edmonds_karp_bytes(vertices, build_arcs(hi), src_t, dst_t)
        if f_hi >= b_req:
            break
        hi *= 2.0
        if hi > 1e11:
            return MultiTransportFlowPlan(
                msg_bytes=int(msg_bytes),
                sources=src_t,
                sinks=dst_t,
                makespan_us=math.inf,
                effective_bw_gbs=0.0,
                bytes_by_transport=(),
                rate_by_transport_gbs=(),
                dual_cut_nodes=src_t,
                dual_cut_capacity_bytes=0.0,
                duality_gap_bytes=math.inf,
                switch_utilized=False,
                certificate_ok=False,
            )

    # Exact monotone bisection to 1e-9 us precision on concave F(T).
    for _ in range(72):
        mid = 0.5 * (lo + hi)
        f_mid, _, _, _ = _edmonds_karp_bytes(vertices, build_arcs(mid), src_t, dst_t)
        if f_mid >= b_req:
            hi = mid
        else:
            lo = mid

    t_star = hi
    f_star, by_tr, cut_nodes, dual_cap = _edmonds_karp_bytes(
        vertices, build_arcs(t_star), src_t, dst_t
    )
    # Normalize slight floating excess (f_star >= b_req within 1e-7) back to exact b_req
    scale = (b_req / f_star) if f_star > 0.0 else 0.0
    bytes_tr = tuple(
        sorted((k, round(v * scale, 2)) for k, v in by_tr.items() if v * scale > 1e-3)
    )
    rates_tr = tuple(
        sorted(
            (k, round((v * scale) / max(t_star * 1e3, 1e-9), 4))
            for k, v in by_tr.items()
            if v * scale > 1e-3
        )
    )
    sw_transports = {sw.transport for sw in switches}
    sw_used = any(k in sw_transports and v > 1.0 for k, v in bytes_tr)
    gap = abs(f_star - dual_cap)
    cert_ok = (f_star + 1e-3 >= b_req) and (gap <= max(1.0, 1e-6 * max(f_star, 1.0)))
    return MultiTransportFlowPlan(
        msg_bytes=int(msg_bytes),
        sources=src_t,
        sinks=dst_t,
        makespan_us=round(t_star, 4),
        effective_bw_gbs=round(b_req / max(t_star * 1e3, 1e-9), 4),
        bytes_by_transport=bytes_tr,
        rate_by_transport_gbs=rates_tr,
        dual_cut_nodes=cut_nodes,
        dual_cut_capacity_bytes=round(dual_cap, 2),
        duality_gap_bytes=round(gap, 6),
        switch_utilized=sw_used,
        certificate_ok=cert_ok,
    )


def solve_heterogeneous_stratum_partition(
    fabric: HeterogeneousFabricGraph,
    msg_bytes: int,
    *,
    local_compute_us: float = 0.0,
) -> HeterogeneousStratumPlan:
    """Exact polytopic evaluation of a partially degraded multi-transport fleet.

    Evaluates:
      1. Pure-RDMA fast subgraph (e.g., 9-node M6 Hamiltonian ring) makespan,
      2. Full 12-node degraded-cut makespan (degraded nodes vs RDMA nodes) WITH vs
         WITHOUT non-uniform switched Ethernet (``en0``),
      3. Worst balanced bisection cut across all 12 nodes WITH vs WITHOUT ``en0``,
      4. Effective-capacity + DRAM-amplification weighted compute shares across all 12 nodes.
    """
    fast_nodes = fabric.rdma_nodes()
    deg_nodes = fabric.degraded_nodes()
    all_nodes = fabric.node_ids
    n_all = len(all_nodes)

    # 1. Pure-RDMA subgraph ring AllReduce makespan:
    #    Ring of k nodes moves 2 * (k-1)/k * msg_bytes across bottleneck RDMA edge + 2*(k-1)*alpha.
    k_fast = len(fast_nodes)
    rdma_prof = fabric.transport_profiles["tb4_rdma"]
    if k_fast > 1:
        rdma_topo = fabric.to_topology_graph(fast_nodes, allowed_transports=("tb4_rdma",))
        bn_rdma = rdma_topo.bottleneck_rate_gbs(fast_nodes)
        rdma_ar_us = (
            2.0 * (k_fast - 1) * rdma_prof.latency_us
            + (2.0 * (k_fast - 1) / k_fast) * float(msg_bytes) / max(bn_rdma * 1e3, 1e-9)
        )
    else:
        rdma_ar_us = 0.0

    # 2. Degraded-vs-RDMA cut LP (exact primal-dual makespan with vs without en0 switch).
    if deg_nodes and fast_nodes:
        cut_no_sw = solve_multitransport_flow_lp(
            fabric, deg_nodes, fast_nodes, msg_bytes, include_switches=False
        )
        cut_with_sw = solve_multitransport_flow_lp(
            fabric, deg_nodes, fast_nodes, msg_bytes, include_switches=True
        )
    else:
        cut_no_sw = solve_multitransport_flow_lp(
            fabric, all_nodes[: n_all // 2], all_nodes[n_all // 2 :], msg_bytes, include_switches=False
        )
        cut_with_sw = solve_multitransport_flow_lp(
            fabric, all_nodes[: n_all // 2], all_nodes[n_all // 2 :], msg_bytes, include_switches=True
        )

    # 3. Exact AllReduce makespan across ALL 12 nodes:
    #    Every node u in V (including each degraded node) MUST egress its shard AND
    #    receive the reduced shard (factor 2 * (N-1)/N * msg_bytes), and every cut
    #    (degraded-vs-fast, worst balanced bisection) must satisfy capacity + latency.
    half = n_all // 2
    fixed = all_nodes[0]
    rest = all_nodes[1:]
    worst_cut_pair: tuple[tuple[str, ...], tuple[str, ...]] | None = None
    min_ss_cap = math.inf
    ss_arcs_no_sw = [(e.src, e.dst, e.rate_gbs, e.transport) for e in fabric.p2p_edges]
    for comb in combinations(rest, half - 1):
        left = (fixed, *comb)
        left_set = set(left)
        right = tuple(x for x in all_nodes if x not in left_set)
        cap, _, _, _ = _edmonds_karp_bytes(list(all_nodes), ss_arcs_no_sw, left, right)
        if cap < min_ss_cap:
            min_ss_cap = cap
            worst_cut_pair = (left, right)

    assert worst_cut_pair is not None
    # Exact AllReduce cut volume across (L, R): 2 * |L|*|R|/N * msg_bytes (reduce-scatter + all-gather).
    bis_bytes = max(1, int(round((2.0 * half * (n_all - half) / max(1, n_all)) * float(msg_bytes))))
    bis_no_sw = solve_multitransport_flow_lp(
        fabric, worst_cut_pair[0], worst_cut_pair[1], bis_bytes, include_switches=False
    )
    bis_with_sw = solve_multitransport_flow_lp(
        fabric, worst_cut_pair[0], worst_cut_pair[1], bis_bytes, include_switches=True
    )

    # Degraded-vs-RDMA cut (exact AllReduce crossing volume = 2 * |deg|*|fast|/N * msg_bytes).
    deg_cut_bytes = (
        max(1, int(round((2.0 * len(deg_nodes) * len(fast_nodes) / max(1, n_all)) * float(msg_bytes))))
        if (deg_nodes and fast_nodes)
        else bis_bytes
    )
    deg_ar_no_sw = (
        solve_multitransport_flow_lp(fabric, deg_nodes, fast_nodes, deg_cut_bytes, include_switches=False)
        if (deg_nodes and fast_nodes)
        else bis_no_sw
    )
    deg_ar_with_sw = (
        solve_multitransport_flow_lp(fabric, deg_nodes, fast_nodes, deg_cut_bytes, include_switches=True)
        if (deg_nodes and fast_nodes)
        else bis_with_sw
    )

    # Per-node egress/ingress constraint (2 phases: reduce-scatter + all-gather, each (N-1)/N * B).
    node_phase_bytes = max(1, int(round(((n_all - 1) / max(1, n_all)) * float(msg_bytes))))
    max_node_no_sw_us = 0.0
    max_node_with_sw_us = 0.0
    node_certs_ok = True
    for u in all_nodes:
        others = tuple(v for v in all_nodes if v != u)
        pn = solve_multitransport_flow_lp(fabric, (u,), others, node_phase_bytes, include_switches=False)
        ps = solve_multitransport_flow_lp(fabric, (u,), others, node_phase_bytes, include_switches=True)
        node_certs_ok = node_certs_ok and pn.certificate_ok and ps.certificate_ok
        # 2x for reduce-scatter + all-gather across node u's incident links
        max_node_no_sw_us = max(max_node_no_sw_us, 2.0 * pn.makespan_us)
        max_node_with_sw_us = max(max_node_with_sw_us, 2.0 * ps.makespan_us)

    # Multi-hop diameter latency floor (at least 2*diam_lat for scatter+gather across graph).
    worst_no_sw_us = max(bis_no_sw.makespan_us, deg_ar_no_sw.makespan_us, max_node_no_sw_us)
    worst_with_sw_us = max(bis_with_sw.makespan_us, deg_ar_with_sw.makespan_us, max_node_with_sw_us)

    # Also evaluate exact 1-hop acyclic direct-ring makespan on the 9-node RDMA subgraph
    # (beats flat ring latency at small B!).
    from .topology import solve_acyclic_direct_phases

    if k_fast > 1:
        idx_of: dict[object, int] = {nid: i for i, nid in enumerate(fast_nodes)}
        rdma_int_topo = TopologyGraph(
            range(k_fast),
            [
                DirectedLink(
                    idx_of[lk.src],
                    idx_of[lk.dst],
                    lk.cables,
                    lk.rate_gbs,
                    lk.latency_us,
                )
                for lk in rdma_topo.links
                if lk.src in idx_of and lk.dst in idx_of
            ],
        )
        sched_fast = solve_acyclic_direct_phases(
            rdma_int_topo, tuple(range(k_fast)), msg_bytes=int(msg_bytes)
        )
        if sched_fast.covers_all_pairs and math.isfinite(sched_fast.est_reduce_us):
            rdma_ar_us = min(rdma_ar_us, float(sched_fast.est_reduce_us))

    sw_gain_gbs = max(0.0, cut_with_sw.effective_bw_gbs - cut_no_sw.effective_bw_gbs)
    sw_speedup_pct = (
        100.0 * (worst_no_sw_us - worst_with_sw_us) / max(worst_no_sw_us, 1e-9)
        if worst_no_sw_us > 0.0
        else 0.0
    )

    # 4. Optimal stratum choice (pure objective comparison, zero magic byte thresholds):
    #    Compare work-rate (throughput per step across active nodes):
    #    joint 12-node step time vs 9-node RDMA-only step time scaled by 12/9 compute ratio.
    t_joint_12 = float(local_compute_us) + worst_with_sw_us
    t_rdma_9_scaled = (float(n_all) / max(1.0, float(k_fast))) * (
        float(local_compute_us) + rdma_ar_us
    )
    rec_mode = (
        "joint_12node_multitransport"
        if t_joint_12 <= t_rdma_9_scaled
        else "split_tp_rdma_pp_degraded"
    )

    # 5. Effective per-node compute shares combining DRAM BW, socket-copy DRAM tax, and egress cap.
    raw_weights: list[tuple[str, float]] = []
    for nid, arch in fabric.nodes:
        out_edges = [e for e in fabric.p2p_edges if e.src == nid]
        egress = sum(e.rate_gbs for e in out_edges)
        avg_amp = (
            sum(e.rate_gbs * e.dram_amplification for e in out_edges) / max(egress, 1e-9)
            if out_edges
            else 1.0
        )
        for sw in fabric.switched_domains:
            if nid in sw.members:
                egress += sw.port_rate_gbs
        # Net DRAM available for compute after full-duplex wire amplification tax:
        eff_dram = max(1.0, arch.total_dram_bw_gbs * arch.mem_bw_efficiency - 2.0 * egress * (avg_amp - 1.0))
        # Latency-attenuated egress weight at msg_bytes:
        min_lat = min((e.latency_us for e in out_edges), default=1.0)
        eff_egress = float(msg_bytes) / max(
            min_lat * 1e3 + float(msg_bytes) / max(egress, 1e-9), 1e-9
        )
        raw_weights.append((nid, math.sqrt(eff_dram * max(eff_egress, 1e-6))))
    tot_w = sum(w for _, w in raw_weights) or 1.0
    shares = tuple((nid, round(w / tot_w, 5)) for nid, w in raw_weights)

    return HeterogeneousStratumPlan(
        msg_bytes=int(msg_bytes),
        fast_rdma_nodes=fast_nodes,
        degraded_nodes=deg_nodes,
        rdma_ring_allreduce_us=round(rdma_ar_us, 4),
        all12_tb4_only_makespan_us=round(worst_no_sw_us, 4),
        all12_with_switch_makespan_us=round(worst_with_sw_us, 4),
        switch_speedup_pct=round(sw_speedup_pct, 4),
        degraded_cut_tb4_only_us=cut_no_sw.makespan_us,
        degraded_cut_with_switch_us=cut_with_sw.makespan_us,
        degraded_cut_switch_gain_gbs=round(sw_gain_gbs, 4),
        recommended_mode=rec_mode,
        node_compute_shares=shares,
        flow_certificate_ok=(
            cut_no_sw.certificate_ok
            and cut_with_sw.certificate_ok
            and bis_no_sw.certificate_ok
            and bis_with_sw.certificate_ok
            and node_certs_ok
        ),
    )


__all__ = [
    "ClusterGraph",
    "CodecStructure",
    "ComputeUnitArch",
    "CrossingLinkSummary",
    "CrossingSpec",
    "CrossingTransportPlan",
    "CutCommCost",
    "DieArch",
    "DmaDriverCaps",
    "FLEET_TRANSPORT_PROFILES",
    "HeterogeneousFabricGraph",
    "HeterogeneousStratumPlan",
    "HwOperand",
    "LocalKernelCost",
    "M4_PRO_NODE",
    "M5_MAX_NODE",
    "M5_ULTRA_NODE",
    "M6_NODE",
    "MmaUnitSpec",
    "MultiTransportFlowPlan",
    "NODE_REGISTRY",
    "NodeArch",
    "RTX_5090_NODE",
    "SwitchedDomainCap",
    "TILE_PLAN_16X16_KS2",
    "TILE_PLAN_32X32_KS4",
    "TILE_PLAN_64X64_DB",
    "TRANSPORT_DB_GATHER",
    "TRANSPORT_DIRECT_RING",
    "TilePlan",
    "TilingFeasibility",
    "TransportEdgeCap",
    "TransportProfile",
    "calibrate_node_arch_from_points",
    "derive_active_die_bw",
    "derive_codec_bw",
    "derive_cut_comm_cost",
    "derive_gemv_mma_crossover_m",
    "derive_heterogeneous_shares",
    "derive_local_linear_cost",
    "derive_split_k",
    "derive_tiling_and_occupancy",
    "extract_link_summary_from_cluster",
    "get_node_arch",
    "load_node_registry_json",
    "rebalance_cluster_from_observations",
    "register_node_arch",
    "resolve_node_arch_from_model",
    "resolve_transport_profile",
    "solve_graph_transport_plan",
    "solve_heterogeneous_stratum_partition",
    "solve_multipath_flow",
    "solve_multitransport_flow_lp",
    "solve_tile_plan",
    "verify_crossing_plan",
]
