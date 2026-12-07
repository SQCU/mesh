# SPDX-License-Identifier: Apache-2.0
"""Declarative Compute, AIR Capability & Interconnect Model (CU -> Die -> Node -> ClusterGraph)
and closed-form roofline, tiling, and transport solvers.
"""

from __future__ import annotations

import glob, hashlib, json, math, os, re, subprocess, sys, time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

from .topology import DirectedLink, TopologyGraph

def _to_json_val(v: Any) -> Any:
    if isinstance(v, Enum): return v.value
    if hasattr(v, "to_dict"): return v.to_dict()
    if isinstance(v, DirectedLink): return {"src": v.src, "dst": v.dst, "cables": v.cables, "rate_gbs": v.rate_gbs, "latency_us": v.latency_us}
    return [_to_json_val(x) for x in v] if isinstance(v, (tuple, list)) else v

def _dc_to_dict(obj: Any) -> dict[str, Any]:
    return {f.name: _to_json_val(getattr(obj, f.name)) for f in fields(obj)}

def _dc_from_dict(cls: type, data: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> Any:
    casts: dict[str, Any] = {
        "operand": HwOperand, "accum_operand": HwOperand, "cu": ComputeUnitArch.from_dict,
        "mma_units": lambda v: tuple(MmaUnitSpec.from_dict(m) for m in v), "dies": lambda v: tuple(DieArch.from_dict(d) for d in v),
        "inter_die_links": lambda v: tuple(DirectedLink(lk["src"], lk["dst"], int(lk["cables"]), float(lk["rate_gbs"]), float(lk["latency_us"])) for lk in v),
        "max_grid_dims": lambda v: (int(v[0]), int(v[1]), int(v[2])), "engines": lambda v: tuple(EngineSpec.from_dict(e) for e in v),
        "handoff_matrix": lambda v: tuple(EngineHandoffSpec.from_dict(h) for h in v), "direct_doorbell_targets": lambda v: tuple(str(x) for x in v),
        "die_fabric": DieFabricCaps.from_dict, "die_dma_affinity": lambda v: tuple(int(x) for x in v),
    }
    return cls(**{f.name: (extra[f.name] if extra and f.name in extra else (casts[f.name](data[f.name]) if f.name in casts else data[f.name])) for f in fields(cls) if (extra and f.name in extra) or f.name in data})

class HwOperand(str, Enum):
    F32, F16, BF16, I8, FP8, FP4 = "f32", "f16", "bf16", "i8", "fp8", "fp4"

@dataclass(frozen=True)
class MmaUnitSpec:
    operand: HwOperand; tile_m: int; tile_n: int; tile_k: int; ops_per_cycle: float
    accum_operand: HwOperand = HwOperand.F32; acc_bits: int = 32; supports_tg_operand: bool = True
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MmaUnitSpec: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class ComputeUnitArch:
    reg_file_bytes: int; max_regs_per_thread: int; reg_alloc_granularity: int
    sram_bytes: int; reserved_sram_bytes: int; sram_banks: int; sram_bank_width_bytes: int; sram_bw_bytes_per_cycle: float
    l1_bytes: int; cacheline_bytes: int; sector_bytes: int
    warp_size: int; warp_schedulers: int; max_warps_per_cu: int; max_threads_per_tg: int; max_resident_tgs_per_cu: int
    alu_f32_ops_per_cycle: float; alu_int_ops_per_cycle: float; sfu_ops_per_cycle: float
    mma_units: tuple[MmaUnitSpec, ...]
    reg_word_bytes: int = 4; uniform_reg_count: int = 64; clock_ghz: float = 1.60
    sram_latency_cycles: int = 4; l1_latency_ns: float = 12.0; mma_latency_cycles: int = 16; barrier_latency_cycles: int = 32
    supports_hw_oob_zero: bool = False
    to_dict = _dc_to_dict
    usable_sram_bytes = property(lambda self: max(0, self.sram_bytes - self.reserved_sram_bytes))
    reg_file_words = property(lambda self: self.reg_file_bytes // max(1, self.reg_word_bytes))
    def mma_for(self, operand: HwOperand) -> MmaUnitSpec | None: return next((s for s in self.mma_units if s.operand == operand), None)
    def sram_per_cta(self, ctas_per_cu: int = 1) -> int: return max(0, (self.sram_bytes // max(1, int(ctas_per_cu))) - self.reserved_sram_bytes)
    def max_regs_per_thread_for(self, warps_per_cta: int, ctas_per_cu: int = 1) -> int:
        threads, gran = max(1, int(warps_per_cta) * self.warp_size * max(1, int(ctas_per_cu))), max(1, self.reg_alloc_granularity)
        return (min(self.max_regs_per_thread, self.reg_file_words // threads) // gran) * gran
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComputeUnitArch: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class DieArch:
    cu: ComputeUnitArch; cus_per_die: int; subdivisions: int; l2_partitions: int; l2_bytes: int; l2_bw_gbs: float
    coherence_line_bytes: int; dram_bytes: int; dram_bw_gbs: float; clock_ghz: float
    memory_model: str = "unified_zero_copy"; host_dma_bw_gbs: float = 0.0; l2_latency_ns: float = 28.0
    slc_bytes: int = 0; slc_bw_gbs: float = 0.0; slc_latency_ns: float = 42.0; dram_latency_ns: float = 95.0
    p_cores: int = 0; e_cores: int = 0; cpu_clock_ghz: float = 4.0
    cpu_l1d_bytes: int = 131072; cpu_l1d_latency_ns: float = 1.0; cpu_l2_bytes: int = 16777216; cpu_l2_latency_ns: float = 5.0
    sme_units: int = 0; sme_svl_bytes: int = 64; sme_za_bytes: int = 4096
    sme_mopa_bf16_ops_per_cycle: float = 0.0; sme_mopa_i8_ops_per_cycle: float = 0.0
    ane_cores: int = 0; ane_clock_ghz: float = 1.5; ane_sram_bytes: int = 0; ane_macs_per_core_per_cycle: float = 0.0
    to_dict = _dc_to_dict
    alu_f32_tflops = property(lambda self: self.cus_per_die * self.cu.alu_f32_ops_per_cycle * self.clock_ghz * 1e-3)
    alu_int_tops = property(lambda self: self.cus_per_die * self.cu.alu_int_ops_per_cycle * self.clock_ghz * 1e-3)
    sme_bf16_tflops = property(lambda self: self.sme_units * self.sme_mopa_bf16_ops_per_cycle * self.cpu_clock_ghz * 1e-3)
    sme_i8_tops = property(lambda self: self.sme_units * self.sme_mopa_i8_ops_per_cycle * self.cpu_clock_ghz * 1e-3)
    ane_fp16_tflops = property(lambda self: self.ane_cores * self.ane_macs_per_core_per_cycle * self.ane_clock_ghz * 1e-3)
    ane_i8_tops = property(lambda self: 2.0 * self.ane_fp16_tflops)
    def mma_tflops(self, operand: HwOperand) -> float: return 0.0 if (s := self.cu.mma_for(operand)) is None else self.cus_per_die * s.ops_per_cycle * self.clock_ghz * 1e-3
    def supports_operand(self, operand: HwOperand) -> bool: return self.cu.mma_for(operand) is not None
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DieArch: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class EngineSpec:
    engine_id: str; peak_fp16_tflops: float; peak_i8_tops: float; dram_bw_eff: float; launch_alpha_us: float; direct_doorbell_targets: tuple[str, ...] = ()
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineSpec: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class EngineHandoffSpec:
    src_engine: str; dst_engine: str; alpha_us: float; bw_gbs: float = math.inf; sync_domain: str = "compute_barrier"
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineHandoffSpec: return _dc_from_dict(cls, data)

def isa_engine_id(isa: Any) -> str:
    v = str(getattr(isa, "value", isa) or "").strip().lower()
    return "ane" if "ane" in v else ("sme2" if ("sme2" in v or "sme" in v) else "gpu")

@dataclass(frozen=True)
class DieFabricCaps:
    coherence_domains: int = 1
    pub_atomic_order: int = 0
    pub_atomic_scope: int = 2
    pub_fence_all_warps: bool = False
    cross_die_fence_us: float = 0.0
    die_dma_affinity: tuple[int, ...] = (0,)
    supports_tile_die_swizzle: bool = False
    max_dbo_microbatches: int = 1
    to_dict = _dc_to_dict
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DieFabricCaps: return _dc_from_dict(cls, data)

@dataclass(frozen=True)
class InterDieSyncContract:
    pub_atomic_order: int = 0
    pub_atomic_scope: int = 2
    pub_fence_all_warps: bool = False
    dbo_microbatches: int = 1
    die_strip_partition: int = 1
    t_inter_die_us: float = 0.0

@dataclass(frozen=True)
class NodeArch:
    sku_id: str; backend: str; dies: tuple[DieArch, ...]
    inter_die_links: tuple[DirectedLink, ...] = (); inter_die_coherence_penalty_us: float = 0.0; inter_die_bw_efficiency: float = 0.85
    launch_alpha_us: float = 2.0; mem_bw_efficiency: float = 0.86
    max_grid_dims: tuple[int, int, int] = (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF); fwht_quantum: int = 64
    direct_doorbell_edges: tuple[tuple[str, str], ...] = (("gpu", "gpu"), ("gpu", "dma_nhi"), ("dma_nhi", "gpu"))
    os_dispatch_trap_us: float = 140.0; engines: tuple[EngineSpec, ...] = (); handoff_matrix: tuple[EngineHandoffSpec, ...] = ()
    die_fabric: DieFabricCaps = DieFabricCaps()
    to_dict = _dc_to_dict
    def __post_init__(self) -> None:
        if not self.dies: raise ValueError(f"NodeArch {self.sku_id!r} must contain at least one die")
    num_dies = property(lambda self: len(self.dies))
    primary_die = property(lambda self: self.dies[0])
    primary_cu = property(lambda self: self.dies[0].cu)
    total_cus = property(lambda self: sum(d.cus_per_die for d in self.dies))
    total_dram_bytes = property(lambda self: sum(d.dram_bytes for d in self.dies))
    total_dram_bw_gbs = property(lambda self: sum(d.dram_bw_gbs for d in self.dies))
    total_l2_bytes = property(lambda self: sum(d.l2_bytes for d in self.dies))
    alu_f32_tflops = property(lambda self: sum(d.alu_f32_tflops for d in self.dies))
    alu_int_tops = property(lambda self: sum(d.alu_int_tops for d in self.dies))
    inter_die_bw_gbs = property(lambda self: math.inf if not self.inter_die_links else min(lk.rate_gbs for lk in self.inter_die_links) * self.inter_die_bw_efficiency)
    memory_model = property(lambda self: self.primary_die.memory_model)
    supported_mma_operands = property(lambda self: tuple(m.operand for m in self.primary_cu.mma_units))
    def mma_tflops(self, operand: HwOperand) -> float: return sum(d.mma_tflops(operand) for d in self.dies)
    def supports_mma(self, operand: HwOperand) -> bool: return self.mma_tflops(operand) > 0.0
    def best_mma_operand(self, candidates: Sequence[HwOperand]) -> HwOperand | None:
        return max(sup, key=self.mma_tflops) if (sup := [op for op in candidates if self.supports_mma(op)]) else None
    def engine_spec(self, engine_id: str) -> EngineSpec | None:
        eid = str(engine_id).strip().lower()
        if (explicit := next((e for e in self.engines if e.engine_id == eid), None)) is not None: return explicit
        if eid == "gpu":
            f16 = self.mma_tflops(HwOperand.BF16) or self.mma_tflops(HwOperand.F16) or self.alu_f32_tflops
            return EngineSpec("gpu", f16, self.mma_tflops(HwOperand.I8) or f16, self.mem_bw_efficiency, self.launch_alpha_us, tuple(d for s, d in self.direct_doorbell_edges if s == "gpu"))
        if eid == "ane" and (f16 := sum(d.ane_fp16_tflops for d in self.dies)) > 0.0:
            return EngineSpec("ane", f16, sum(d.ane_i8_tops for d in self.dies), 0.55, self.os_dispatch_trap_us * 0.75, ("ane",))
        if eid == "sme2" and (f16 := sum(d.sme_bf16_tflops for d in self.dies)) > 0.0:
            return EngineSpec("sme2", f16, sum(d.sme_i8_tops for d in self.dies), 0.45, self.primary_die.cpu_l2_latency_ns * 1e-3 + 4.0, ("sme2",))
        return None
    def engine_supports_doorbell(self, src_engine: str, dst_engine: str) -> bool:
        s, d = str(src_engine).strip().lower(), str(dst_engine).strip().lower()
        return (s == d) or ((s, d) in self.direct_doorbell_edges)
    def engine_handoff_us(self, src_engine: str, dst_engine: str, nbytes: int = 0) -> float:
        s, d = str(src_engine).strip().lower(), str(dst_engine).strip().lower()
        if s == d: return float(self.primary_cu.barrier_latency_cycles) / (max(0.5, float(self.primary_die.clock_ghz)) * 1e3)
        if (s, d) in self.direct_doorbell_edges: return float(self.primary_die.dram_latency_ns) * 1e-3
        return float(self.os_dispatch_trap_us) + float(self.primary_die.dram_latency_ns) * 2e-3 + ((float(nbytes) / (max(1.0, self.total_dram_bw_gbs) * 1e3)) if nbytes > 0 else 0.0)
    def to_json(self) -> str: return json.dumps(self.to_dict(), indent=2, sort_keys=True)
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeArch: return _dc_from_dict(cls, data)
    @classmethod
    def from_json(cls, text: str) -> NodeArch: return cls.from_dict(json.loads(text))

# Calibrated Silicon Registry (Apple Silicon M4/M5/M6 + NVIDIA SM120)
_M4_PRO_CU = ComputeUnitArch(
    256 * 1024, 256, 8, 32 * 1024, 0, 32, 4, 128.0, 32 * 1024, 128, 64, 32, 4, 32, 1024, 16,
    256.0, 256.0, 64.0, (MmaUnitSpec(HwOperand.F16, 8, 8, 8, 512.0), MmaUnitSpec(HwOperand.BF16, 8, 8, 8, 512.0)),
)
_M5_NAX_CU = replace(
    _M4_PRO_CU, max_warps_per_cu=48, max_resident_tgs_per_cu=24,
    mma_units=(MmaUnitSpec(HwOperand.F16, 16, 16, 8, 1024.0), MmaUnitSpec(HwOperand.BF16, 16, 16, 8, 1024.0), MmaUnitSpec(HwOperand.I8, 16, 16, 16, 2048.0)),
)
_M6_NAX_CU = replace(_M5_NAX_CU, reg_file_bytes=128 * 1024, max_warps_per_cu=32, max_resident_tgs_per_cu=16, clock_ghz=1.62, mma_latency_cycles=18)
_SM120_CU = ComputeUnitArch(
    256 * 1024, 255, 8, 100 * 1024, 1024, 32, 4, 128.0, 28 * 1024, 128, 32, 32, 4, 48, 1024, 24, 256.0, 256.0, 32.0,
    (MmaUnitSpec(HwOperand.F16, 16, 8, 16, 512.0), MmaUnitSpec(HwOperand.BF16, 16, 8, 16, 512.0), MmaUnitSpec(HwOperand.I8, 16, 8, 32, 1024.0), MmaUnitSpec(HwOperand.FP8, 16, 8, 32, 1024.0), MmaUnitSpec(HwOperand.FP4, 16, 8, 64, 2048.0)),
    clock_ghz=2.41, sram_latency_cycles=23, l1_latency_ns=15.0, mma_latency_cycles=16, barrier_latency_cycles=20, supports_hw_oob_zero=True,
)

def _apple_die(cu: ComputeUnitArch, cus: int, sub: int, l2_mb: int, l2_bw: float, dram_gb: int, dram_bw: float, clk: float, l2_lat: float, slc_bw: float, slc_lat: float, dram_lat: float, p_c: int, e_c: int, cpu_clk: float, sme: int, ane_clk: float = 1.5) -> DieArch:
    return DieArch(cu, cus, sub, sub, l2_mb * 1024**2, l2_bw, 128, dram_gb * 1024**3, dram_bw, clk, "unified_zero_copy", dram_bw, l2_latency_ns=l2_lat, slc_bytes=l2_mb * 1024**2, slc_bw_gbs=slc_bw, slc_latency_ns=slc_lat, dram_latency_ns=dram_lat, p_cores=p_c, e_cores=e_c, cpu_clock_ghz=cpu_clk, sme_units=sme, sme_mopa_bf16_ops_per_cycle=512.0, sme_mopa_i8_ops_per_cycle=1024.0, ane_cores=16, ane_clock_ghz=ane_clk, ane_sram_bytes=32 * 1024**2, ane_macs_per_core_per_cycle=512.0)

M4_PRO_NODE = NodeArch("m4_pro", "as5_metal4", (_apple_die(_M4_PRO_CU, 20, 2, 24, 1024.0, 48, 273.0, 1.60, 24.0, 900.0, 38.0, 90.0, 10, 4, 4.4, 2),), launch_alpha_us=2.4, mem_bw_efficiency=0.84)
M5_MAX_NODE = NodeArch("m5_max", "as5_metal4", (_apple_die(_M5_NAX_CU, 40, 4, 48, 2048.0, 128, 546.0, 1.60, 26.0, 1800.0, 42.0, 95.0, 12, 4, 4.5, 2),), launch_alpha_us=2.2, mem_bw_efficiency=0.86)
_M5_ULTRA_DIE = replace(M5_MAX_NODE.dies[0], dram_bw_gbs=400.0, host_dma_bw_gbs=400.0)
_DUAL_DIE_ULTRAFUSION = DieFabricCaps(
    coherence_domains=2, pub_atomic_order=4, pub_atomic_scope=3, pub_fence_all_warps=True,
    cross_die_fence_us=0.25, die_dma_affinity=(0, 1), supports_tile_die_swizzle=False, max_dbo_microbatches=2,
)
M5_ULTRA_NODE = NodeArch("m5_ultra", "as5_metal4", (_M5_ULTRA_DIE, _M5_ULTRA_DIE), (DirectedLink(0, 1, 1, 1250.0, 0.15), DirectedLink(1, 0, 1, 1250.0, 0.15)), 0.25, 0.85, 2.0, 0.88, die_fabric=_DUAL_DIE_ULTRAFUSION)
M6_NODE = NodeArch("apple_m6", "as5_metal4", (_apple_die(_M6_NAX_CU, 12, 2, 16, 622.0, 16, 142.0, 1.62, 22.0, 600.0, 36.0, 90.0, 4, 6, 4.6, 1, 1.6),), launch_alpha_us=2.2, mem_bw_efficiency=0.85)
RTX_5090_NODE = NodeArch("sm120_rtx5090", "cuda_sm120", (DieArch(_SM120_CU, 170, 11, 2, 96 * 1024**2, 6500.0, 128, 32 * 1024**3, 1792.0, 2.41, "discrete_dma", 50.0, l2_latency_ns=32.0, dram_latency_ns=130.0),), launch_alpha_us=2.0, mem_bw_efficiency=0.90, max_grid_dims=(0x7FFFFFFF, 65535, 65535), direct_doorbell_edges=(("gpu", "gpu"), ("gpu", "dma_ipc"), ("dma_ipc", "gpu")))
_B300_CU = ComputeUnitArch(
    256 * 1024, 255, 8, 228 * 1024, 1024, 32, 4, 128.0, 28 * 1024, 128, 32, 32, 4, 64, 1024, 32, 256.0, 256.0, 32.0,
    (MmaUnitSpec(HwOperand.F16, 16, 8, 16, 2048.0), MmaUnitSpec(HwOperand.BF16, 16, 8, 16, 2048.0), MmaUnitSpec(HwOperand.I8, 16, 8, 32, 4096.0), MmaUnitSpec(HwOperand.FP8, 16, 8, 32, 4096.0), MmaUnitSpec(HwOperand.FP4, 16, 8, 64, 8192.0)),
    clock_ghz=2.10, sram_latency_cycles=22, l1_latency_ns=14.0, mma_latency_cycles=16, barrier_latency_cycles=20, supports_hw_oob_zero=True,
)
_B300_DIE = DieArch(_B300_CU, 74, 8, 2, 64 * 1024**2, 12000.0, 128, 144 * 1024**3, 4000.0, 2.10, "discrete_dma", 900.0, l2_latency_ns=28.0, dram_latency_ns=120.0)
_DUAL_DIE_NVHBI = DieFabricCaps(
    coherence_domains=2, pub_atomic_order=4, pub_atomic_scope=3, pub_fence_all_warps=True,
    cross_die_fence_us=0.18, die_dma_affinity=(0, 1), supports_tile_die_swizzle=True, max_dbo_microbatches=2,
)
B300_NODE = NodeArch("sm103_b300", "cuda_sm103", (_B300_DIE, _B300_DIE), (DirectedLink(0, 1, 1, 5000.0, 0.12), DirectedLink(1, 0, 1, 5000.0, 0.12)), 0.18, 0.88, 2.0, 0.90, max_grid_dims=(0x7FFFFFFF, 65535, 65535), direct_doorbell_edges=(("gpu", "gpu"), ("gpu", "dma_ipc"), ("dma_ipc", "gpu")), die_fabric=_DUAL_DIE_NVHBI)

NODE_REGISTRY: dict[str, NodeArch] = {
    "m4_pro": M4_PRO_NODE, "m5_max": M5_MAX_NODE, "m5_ultra": M5_ULTRA_NODE,
    "apple_m6": M6_NODE, "m6": M6_NODE, "sm120_rtx5090": RTX_5090_NODE, "rtx5090": RTX_5090_NODE,
    "sm103_b300": B300_NODE, "b300": B300_NODE, "as5_metal4": M5_ULTRA_NODE,
}
_MODEL_TO_NODE_ARCH: dict[str, NodeArch] = {
    "mac17,15": M5_ULTRA_NODE, "mac17,5": M5_MAX_NODE, "mac17,6": M5_MAX_NODE, "mac17,7": M5_MAX_NODE,
    "mac16,10": M4_PRO_NODE, "mac16,11": M4_PRO_NODE, "mac16,12": M4_PRO_NODE, "mac16,13": M4_PRO_NODE, "mac18,5": M6_NODE,
    **{k: RTX_5090_NODE for k in ("rtx 5090", "rtx_5090", "rtx5090", "sm120", "sm_120", "sm120a", "sm_120a", "gb202")},
    **{k: B300_NODE for k in ("b300", "sm103", "sm_103", "sm103_b300", "gb300", "blackwell_ultra")},
}

def get_node_arch(sku_id: str | NodeArch) -> NodeArch:
    if isinstance(sku_id, NodeArch): return sku_id
    if (key := sku_id.strip().lower().replace("-", "_")) not in NODE_REGISTRY:
        raise KeyError(f"Unknown hardware SKU {sku_id!r}; registered={sorted(NODE_REGISTRY)}")
    return NODE_REGISTRY[key]

def register_node_arch(arch: NodeArch) -> None:
    NODE_REGISTRY[arch.sku_id.strip().lower().replace("-", "_")] = arch

def resolve_node_arch_from_model(model: str, fallback: NodeArch | None = None) -> NodeArch:
    key = model.strip().lower() if isinstance(model, str) else ""
    for cand in (key, key.replace("-", "_")):
        if cand in _MODEL_TO_NODE_ARCH: return _MODEL_TO_NODE_ARCH[cand]
    if key.startswith("mac18,"): return M6_NODE
    if any(t in key for t in ("rtx 5090", "rtx_5090", "rtx-5090", "rtx5090", "sm120", "sm_120", "gb202")): return RTX_5090_NODE
    if fallback is not None: return fallback
    raise KeyError(f"Unknown hardware model {model!r}; known={sorted(_MODEL_TO_NODE_ARCH)}")

def load_node_registry_json(payload: str) -> dict[str, NodeArch]:
    raw = json.loads(payload)
    loaded: dict[str, NodeArch] = {}
    for item in (raw if isinstance(raw, list) else raw.get("nodes", [raw])):
        arch = NodeArch.from_dict(item); register_node_arch(arch); loaded[arch.sku_id] = arch
    return loaded

# Apple Silicon AIR64 Target Capability & Toolchain (folded from air_target)
DEFAULT_CAPABILITIES_PATH = Path(__file__).resolve().parents[2] / "etc" / "air-capabilities.json"

@dataclass(frozen=True)
class AirToolchain:
    developer_dir: str; tool_dir: str; air_as: str; air_opt: str; metallib: str; air_validate: str | None
    @property
    def toolchain_hash(self) -> str:
        h = hashlib.sha256()
        for p in (self.air_as, self.air_opt, self.metallib, self.air_validate or ""):
            h.update(p.encode("utf-8"))
            try: st = os.stat(p); h.update(f":{st.st_size}:{st.st_mtime_ns}".encode("ascii"))
            except OSError: pass
            h.update(b"\x00")
        return h.hexdigest()[:16]

@dataclass(frozen=True)
class AirCapability:
    key: str; os_product_version: str; os_build_version: str; apple_silicon_capability: str
    gpu_arch: str; gpu_cores: int; abi_version: int
    air_version: tuple[int, int, int]; metal_language_version: tuple[int, int, int]; sdk_version: tuple[int, int]
    target_triple: str; datalayout: str; dtype_codes: dict[str, int]; tensor_dtype_codes: dict[str, int]
    features: dict[str, bool]; sme_units: int = 2; ane_cores: int = 16
    def has_feature(self, name: str) -> bool: return bool(self.features.get(name, False))

def _cmd_out(cmd: list[str], *, timeout: float = 2.0, env: dict[str, str] | None = None) -> str:
    try: return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout, env=env).strip()
    except (OSError, subprocess.SubprocessError): return ""

@lru_cache(maxsize=1)
def _host_p_cores() -> int: return int(r) if (r := _cmd_out(["sysctl", "-n", "hw.perflevel0.physicalcpu"])).isdigit() else 0
@lru_cache(maxsize=1)
def _sp_displays() -> str: return _cmd_out(["system_profiler", "SPDisplaysDataType"], timeout=5.0)
@lru_cache(maxsize=1)
def detect_host_sme_units() -> int: return max(1, p // 4) if (p := _host_p_cores()) > 0 else 0
@lru_cache(maxsize=1)
def detect_host_ane_cores() -> int: return 32 if (p := _host_p_cores()) >= 16 else (16 if p > 0 else 0)
@lru_cache(maxsize=1)
def detect_host_gpu_cores() -> int: return int(m.group(1)) if (m := re.search(r"Total Number of Cores:\s*(\d+)", _sp_displays())) else 0
@lru_cache(maxsize=1)
def detect_host_identity() -> tuple[str, str, str]:
    m = re.search(r"Chipset Model:\s*(.+)", _sp_displays())
    return _cmd_out(["sw_vers", "-productVersion"]), _cmd_out(["sw_vers", "-buildVersion"]), (m.group(1).strip() if m else "")

def query_host_wired_headroom_bytes(resident_weight_bytes: int, *, mesh0_arena_bytes: int = 2 * 1024**3, safety_margin_bytes: int = 0) -> int | None:
    if sys.platform != "darwin": return None
    for key, extra in (("iogpu.wired_lwm_mb", int(safety_margin_bytes)), ("iogpu.wired_limit_mb", int(safety_margin_bytes) + 2 * 1024**3)):
        if (raw := _cmd_out(["sysctl", "-n", key], timeout=1.0)).isdigit() and int(raw) > 0:
            return max(0, int(raw) * 1024 * 1024 - int(resident_weight_bytes) - int(mesh0_arena_bytes) - extra)
    return None

def load_capabilities_db(path: Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CAPABILITIES_PATH, "r", encoding="utf-8") as f: return json.load(f)

def _build_air_capability(key: str, rec: dict[str, Any], *, gpu_cores: int | None = None, sme_units: int | None = None, ane_cores: int | None = None) -> AirCapability:
    abi, av, mv, sv = rec["tensorops_abi"], rec["air_version"], rec["metal_language_version"], rec["sdk_version"]
    return AirCapability(
        key, str(rec["os_product_version"]), str(rec["os_build_version"]), str(rec["apple_silicon_capability"]), str(rec["gpu_arch"]),
        int(gpu_cores) if gpu_cores is not None else int(rec.get("gpu_cores", 80)), int(abi.get("version", 2)),
        (int(av[0]), int(av[1]), int(av[2])), (int(mv[0]), int(mv[1]), int(mv[2])), (int(sv[0]), int(sv[1])),
        str(rec["target_triple"]), str(rec["datalayout"]), {str(k): int(v) for k, v in abi["dtype_codes"].items()},
        {str(k): int(v) for k, v in abi["tensor_dtype_codes"].items()}, {str(k): bool(v) for k, v in abi["features"].items()},
        int(sme_units) if sme_units is not None else int(rec.get("sme_units", 2)), int(ane_cores) if ane_cores is not None else int(rec.get("ane_cores", 16)),
    )

def air_capability_for_node(node: NodeArch, *, config_path: Path | None = None) -> AirCapability:
    if not str(node.backend).strip().lower().startswith(("as", "metal", "apple")):
        raise ValueError(f"air_capability_for_node requires an Apple Silicon NodeArch, got backend={node.backend!r} sku_id={node.sku_id!r}")
    db = load_capabilities_db(config_path)
    aliases, caps = db.get("silicon_aliases", {}), db.get("capabilities", {})
    norm_sku = str(aliases.get(node.sku_id, str(node.sku_id).strip().lower().replace("-", "_"))).strip().lower().replace("-", "_")
    cands, sil_gen = (norm_sku, f"apple_{norm_sku}", norm_sku.removeprefix("apple_")), norm_sku.removeprefix("apple_").split("_")[0]
    match = next(((ck, r) for ck, r in caps.items() if (cs := str(r.get("apple_silicon_capability", "")).strip().lower()) in cands or cs.removeprefix("apple_") in cands), None) or next(((ck, r) for ck, r in caps.items() if sil_gen and str(r.get("apple_silicon_capability", "")).strip().lower().removeprefix("apple_").split("_")[0] == sil_gen), None)
    if match is None: raise ValueError(f"No AirCapability entry for Apple Silicon NodeArch sku_id={node.sku_id!r}")
    mk, mr, nc = match[0], match[1], max(1, int(node.total_cus))
    return _build_air_capability(mk if nc == int(mr.get("gpu_cores", 0)) else f"{mk}@{norm_sku}:{nc}cu", mr, gpu_cores=nc)

def resolve_air_capability(*, os_product_version: str | None = None, os_build_version: str | None = None, silicon_capability: str | None = None, config_path: Path | None = None) -> AirCapability | None:
    db = load_capabilities_db(config_path)
    aliases, caps = db.get("silicon_aliases", {}), db.get("capabilities", {})
    if os_product_version is None or os_build_version is None or silicon_capability is None:
        dv, dbld, dgpu = detect_host_identity()
        os_product_version, os_build_version = os_product_version or dv, os_build_version or dbld
        silicon_capability = silicon_capability or aliases.get(dgpu, dgpu.lower().replace(" ", "_"))
    else:
        silicon_capability = aliases.get(silicon_capability, silicon_capability)
    key = f"{os_product_version}:{os_build_version}:{silicon_capability}"
    rec, live_cores = caps.get(key), 0
    if rec is None:
        os_maj, sil_gen = (os_product_version or "").split(".")[0], "_".join((silicon_capability or "").split("_")[:2])
        for ck, crec in caps.items():
            if os_maj and str(crec.get("os_product_version", "")).split(".")[0] == os_maj and sil_gen and "_".join(str(crec.get("apple_silicon_capability", "")).split("_")[:2]) == sil_gen:
                rec, key, live_cores = crec, f"{key}~{ck}", detect_host_gpu_cores(); break
    if rec is None: return None
    return _build_air_capability(key, rec, gpu_cores=live_cores or int(rec.get("gpu_cores", 80)), sme_units=(detect_host_sme_units() if live_cores else 0) or int(rec.get("sme_units", 2)), ane_cores=(detect_host_ane_cores() if live_cores else 0) or int(rec.get("ane_cores", 16)))

@lru_cache(maxsize=4)
def find_air_toolchain(developer_dir: str | None = None) -> AirToolchain | None:
    env_dd = os.environ.get("MESH_AIR_DEVELOPER_DIR") or os.environ.get("DEVELOPER_DIR")
    for dd in dict.fromkeys(d for d in (developer_dir, env_dd, *sorted(glob.glob("/Applications/Xcode*.app/Contents/Developer"), reverse=True), "") if d is not None):
        env = os.environ.copy()
        if dd: env["DEVELOPER_DIR"] = dd
        else: env.pop("DEVELOPER_DIR", None)
        if not (mp := _cmd_out(["xcrun", "--find", "metal"], timeout=5.0, env=env)): continue
        tdir = os.path.dirname(mp)
        tools = tuple(os.path.join(tdir, t) for t in ("air-as", "air-opt", "metallib", "air-validate"))
        if all(os.path.isfile(t) for t in tools[:3]):
            return AirToolchain(dd, tdir, tools[0], tools[1], tools[2], tools[3] if os.path.isfile(tools[3]) else None)
    return None

def air_toolchain_hash(tc: AirToolchain | None = None) -> str:
    return resolved.toolchain_hash if (resolved := tc or find_air_toolchain()) is not None else "no-air-toolchain"

# Hardware-Independent CodecStructure & Heterogeneous ClusterGraph
@dataclass(frozen=True)
class CodecStructure:
    bpe_payload: float; block_elems: int = 64; k_align: int = 64; basis_ops_per_elem: float = 0.0
    unpack_ops_by_operand: tuple[tuple[HwOperand, float], ...] = ((HwOperand.BF16, 0.0),)
    pack_ops_per_elem: float = 0.0; header_bytes_fixed: float = 0.0; sram_lut_bytes: int = 0
    requires_aot: bool = False; supports_had_passthrough: bool = False; in_switch_op: int | None = None
    load_efficiency: float = 1.0; store_efficiency: float = 1.0
    macs_per_hw_op: float = 1.0; acc_guard_k: int = 0; active_fraction: float = 1.0
    def unpack_ops(self, operand: HwOperand) -> float | None: return next((c for o, c in self.unpack_ops_by_operand if o == operand), None)
    def supported_operands(self) -> tuple[HwOperand, ...]: return tuple(o for o, _ in self.unpack_ops_by_operand)
    def min_unpack_ops(self) -> float: return min((c for _, c in self.unpack_ops_by_operand), default=0.0)

@dataclass(frozen=True)
class ClusterGraph:
    nodes: tuple[tuple[Any, NodeArch], ...]; topology: TopologyGraph
    def __post_init__(self) -> None:
        ids = tuple(nid for nid, _ in self.nodes)
        if len(ids) != len(set(ids)): raise ValueError("Duplicate node IDs in ClusterGraph")
        if (missing := [nid for nid in ids if nid not in self.topology.nodes]): raise ValueError(f"Nodes {missing} absent from TopologyGraph")
    node_ids = property(lambda self: tuple(nid for nid, _ in self.nodes))
    node_map = property(lambda self: dict(self.nodes))
    world_size = property(lambda self: len(self.nodes))
    is_homogeneous = property(lambda self: len({arch.sku_id for _, arch in self.nodes}) <= 1)
    def node_arch(self, node_id: Any) -> NodeArch: return self.node_map[node_id]
    def with_updated_links(self, links: Sequence[DirectedLink]) -> ClusterGraph: return ClusterGraph(self.nodes, TopologyGraph(self.node_ids, list(links)))
    def is_connected(self, subgroup: Sequence[Any] | None = None) -> bool:
        ids = tuple(self.node_ids if subgroup is None else subgroup)
        dist = self.topology.hop_distances() if len(ids) > 1 else {}
        return len(ids) <= 1 or all((u, v) in dist for u in ids for v in ids if u != v)
    def induced_subgraph(self, subgroup: Sequence[Any]) -> ClusterGraph:
        sub, sset, nmap = tuple(subgroup), set(subgroup), self.node_map
        return ClusterGraph(tuple((nid, nmap[nid]) for nid in sub), TopologyGraph(sub, [lk for lk in self.topology.links if lk.src in sset and lk.dst in sset]))
    def cut_capacity_gbs(self, left: Sequence[Any], right: Sequence[Any]) -> float: return self.topology.max_flow(left, right)
    def subgroup_diameter_us(self, subgroup: Sequence[Any] | None = None) -> float:
        ids = tuple(self.node_ids if subgroup is None else subgroup)
        if len(ids) <= 1: return 0.0
        delay: dict[tuple[Any, Any], float] = {(u, u): 0.0 for u in self.topology.nodes}
        for lk in self.topology.links: delay[(lk.src, lk.dst)] = min(delay.get((lk.src, lk.dst), math.inf), lk.latency_us)
        for k in self.topology.nodes:
            for u in self.topology.nodes:
                if math.isfinite(d_uk := delay.get((u, k), math.inf)):
                    for v in self.topology.nodes: delay[(u, v)] = min(delay.get((u, v), math.inf), d_uk + delay.get((k, v), math.inf))
        return max(delay.get((u, v), math.inf) for u in ids for v in ids if u != v)
    def discover_tight_subgroups(self, *, min_ratio_over_cut: float = 1.5) -> tuple[tuple[Any, ...], ...]:
        ids = self.node_ids
        if len(ids) <= 2: return (ids,)
        direct = {(u, v): min(self.topology.adj[u][v].rate_gbs, self.topology.adj[v][u].rate_gbs) for u in ids for v in ids if u != v and v in self.topology.adj.get(u, {}) and u in self.topology.adj.get(v, {})}
        if not direct: return tuple((u,) for u in ids)
        vals = sorted(set(direct.values()))
        if not (gaps := [(hi / max(lo, 1e-9), 0.5 * (lo + hi)) for lo, hi in zip(vals, vals[1:]) if hi / max(lo, 1e-9) >= min_ratio_over_cut]): return (ids,)
        thresh, seen, groups = max(gaps)[1], set(), []
        for u in ids:
            if u not in seen:
                comp, stack = [], [u]; seen.add(u)
                while stack:
                    cur = stack.pop(); comp.append(cur)
                    for nxt in ids:
                        if nxt not in seen and direct.get((cur, nxt), 0.0) >= thresh: seen.add(nxt); stack.append(nxt)
                groups.append(tuple(sorted(comp, key=ids.index)))
        return tuple(groups)
    @classmethod
    def from_live_topology(cls, topology: TopologyGraph, node_skus: Mapping[Any, str | NodeArch] | None = None, *, default_sku: str | NodeArch = "m5_ultra") -> ClusterGraph:
        sm = node_skus or {}
        return cls(tuple((nid, get_node_arch(sm.get(nid, sm.get(str(nid), default_sku)))) for nid in topology.nodes), topology)
    @classmethod
    def from_flat_bridge(cls, bridge: Any, node_skus: Mapping[Any, str | NodeArch] | None = None, *, default_sku: str | NodeArch = "m5_ultra") -> tuple[int, ClusterGraph]:
        serial, topo = bridge.live_topology()
        return int(serial), cls.from_live_topology(topo, node_skus, default_sku=default_sku)
    @classmethod
    def from_runtime_links(cls, node_skus: Mapping[Any, str | NodeArch], links: Sequence[DirectedLink]) -> ClusterGraph:
        nodes = tuple((nid, get_node_arch(sku)) for nid, sku in node_skus.items())
        return cls(nodes, TopologyGraph(tuple(nid for nid, _ in nodes), list(links)))
    @classmethod
    def desk_mixed_apple(cls) -> ClusterGraph:
        return cls.from_runtime_links({"m5_ultra": M5_ULTRA_NODE, "m5_max": M5_MAX_NODE, "m4_pro": M4_PRO_NODE}, [DirectedLink("m5_ultra", "m5_max", 2, 19.0, 1.5), DirectedLink("m5_max", "m5_ultra", 2, 19.0, 1.5), DirectedLink("m5_ultra", "m4_pro", 1, 9.0, 1.5), DirectedLink("m4_pro", "m5_ultra", 1, 9.0, 1.5), DirectedLink("m5_max", "m4_pro", 1, 9.0, 1.5), DirectedLink("m4_pro", "m5_max", 1, 9.0, 1.5)])
    @classmethod
    def cluster_5node_tb5(cls) -> ClusterGraph:
        return cls((("A", M5_ULTRA_NODE), ("B", M5_ULTRA_NODE), ("C", M5_ULTRA_NODE), ("D", M5_ULTRA_NODE), ("M", M4_PRO_NODE)), TopologyGraph.cluster_5node())
    @classmethod
    def rtx5090_ws_cluster(cls, nodes: int = 2, gpus_per_node: int = 2, *, pcie_gbs: float = 50.0, pcie_latency_us: float = 3.5, fabric_gbs: float = 3.04, fabric_latency_us: float = 12.0) -> ClusterGraph:
        topo = TopologyGraph.rtx5090_cluster(nodes=nodes, gpus_per_node=gpus_per_node, pcie_gbs=pcie_gbs, pcie_latency_us=pcie_latency_us, fabric_gbs=fabric_gbs, fabric_latency_us=fabric_latency_us)
        return cls(tuple((r, RTX_5090_NODE) for r in topo.nodes), topo)

# Closed-Form Roofline, Occupancy, Cut-Comm & Share Estimators
@dataclass(frozen=True)
class LocalKernelCost:
    time_us: float; eff_tflops: float; eff_bw_gbs: float; phys_bw_gbs: float
    chosen_operand: HwOperand | None; use_mma: bool; bottleneck: str; active_dies: int
    t_mem_us: float; t_unpack_us: float; t_mma_us: float; t_basis_us: float; t_inter_die_us: float

@dataclass(frozen=True)
class TilingFeasibility:
    sram_per_cta_bytes: int; max_regs_per_thread: int; max_k_in_sram: int; max_unroll: int
    resident_ctas_per_cu: int; recommended_warps_per_cta: int; recommended_sg_per_tg: int; target_grid_tgs_min: int

@dataclass(frozen=True)
class CutCommCost:
    time_us: float; wire_us: float; enc_us: float; dec_us: float; latency_us: float
    bottleneck_gbs: float; wire_bytes: float; enc_gbs_min: float; dec_gbs_min: float

def derive_codec_bw(node: NodeArch, codec: CodecStructure, *, basis_hoisted: bool = False) -> tuple[float, float]:
    if codec.bpe_payload >= 16.0 and codec.basis_ops_per_elem == 0.0 and codec.pack_ops_per_elem == 0.0: return (0.0, 0.0)
    bw, ratio, alu_gops, basis = node.total_dram_bw_gbs * node.mem_bw_efficiency, codec.bpe_payload / 16.0, node.alu_f32_tflops * 1e3, (0.0 if basis_hoisted else codec.basis_ops_per_elem)
    enc = min((bw / (1.0 + ratio)) * codec.store_efficiency, (alu_gops * 2.0) / max(1e-6, codec.pack_ops_per_elem + basis))
    dec = min((bw / max(ratio, 0.125)) * codec.load_efficiency, (alu_gops * 2.0) / max(1e-6, codec.min_unpack_ops() + basis))
    return (round(enc, 2), round(dec, 2))

def solve_inter_die_overlap(
    node: NodeArch,
    *,
    t_comp_us: float,
    cross_die_bytes: float,
    grid_tgs: int,
    sram_bytes: int = 0,
    reg_pressure: float = 0.0,
    spans_domains: bool = True,
) -> InterDieSyncContract:
    df = node.die_fabric
    doms = max(1, int(df.coherence_domains))
    if doms <= 1 or not spans_domains or grid_tgs <= 0:
        return InterDieSyncContract(0, 2, False, 1, 1, 0.0)
    bw = float(node.inter_die_bw_gbs)
    t_xfer = ((float(cross_die_bytes) / (bw * 1e9)) * 1e6) if (cross_die_bytes > 0.0 and math.isfinite(bw) and bw > 0.0) else 0.0
    fence_us = max(float(df.cross_die_fence_us), float(node.inter_die_coherence_penalty_us))
    die_part = min(doms, max(1, int(grid_tgs)))
    if df.supports_tile_die_swizzle and die_part >= doms and (grid_tgs % doms) == 0 and cross_die_bytes <= 0.0:
        return InterDieSyncContract(0, 2, False, 1, die_part, 0.0)
    max_p = max(1, int(df.max_dbo_microbatches))
    sram_lim = max(1, int(node.primary_cu.usable_sram_bytes))
    wave_sw = float(node.primary_cu.barrier_latency_cycles) / (max(0.5, float(node.primary_die.clock_ghz)) * 1e3)
    best_p, best_extra = 1, t_xfer + fence_us
    tc = max(0.0, float(t_comp_us))
    for p in range(2, max_p + 1):
        if grid_tgs < p * doms or (sram_bytes * p) > sram_lim or reg_pressure > 0.80:
            continue
        pipe_us = max(tc + float(p - 1) * wave_sw, (tc / float(p)) + (t_xfer / float(p)) + fence_us)
        extra = max(0.0, pipe_us - tc)
        if extra < best_extra - 1e-6:
            best_p, best_extra = p, extra
    return InterDieSyncContract(
        pub_atomic_order=int(df.pub_atomic_order),
        pub_atomic_scope=int(df.pub_atomic_scope),
        pub_fence_all_warps=bool(df.pub_fence_all_warps),
        dbo_microbatches=best_p,
        die_strip_partition=die_part,
        t_inter_die_us=round(best_extra, 4),
    )

def derive_active_die_bw(node: NodeArch, grid_tgs: int | None, *, shared_cross_die_bytes: float = 0.0) -> tuple[float, float, int]:
    n_dies, agg_bw = node.num_dies, node.total_dram_bw_gbs * node.mem_bw_efficiency
    if n_dies <= 1 or grid_tgs is None: return (agg_bw, 0.0, n_dies)
    eff_dies = min(float(n_dies), max(1.0, float(grid_tgs) / float(max(1, node.primary_die.cus_per_die // 2))))
    active = min(n_dies, max(1, int(math.ceil(eff_dies))))
    inter = (node.inter_die_coherence_penalty_us + (shared_cross_die_bytes / (node.inter_die_bw_gbs * 1e9)) * 1e6) if (active > 1 and shared_cross_die_bytes > 0.0 and math.isfinite(node.inter_die_bw_gbs)) else 0.0
    return (agg_bw * (eff_dies / float(n_dies)), inter, active)

def derive_local_linear_cost(
    node: NodeArch, codec: CodecStructure, m: int, n: int, k: int, *, act_bpe: float = 16.0,
    operand: HwOperand | None = None, force_simd_gemv: bool = False, basis_hoisted: bool = True, grid_tgs: int | None = None,
) -> LocalKernelCost:
    if m <= 0 or n <= 0 or k <= 0:
        return LocalKernelCost(0.0, 0.0, 0.0, 0.0, operand, False, "mem", node.num_dies, 0.0, 0.0, 0.0, 0.0, 0.0)
    cands: list[tuple[HwOperand | None, bool, float, int]] = []
    if not force_simd_gemv:
        for op, uops in codec.unpack_ops_by_operand:
            if (operand is None or op == operand) and (spec := node.primary_cu.mma_for(op)) is not None:
                cands.append((op, True, uops, spec.tile_m))
    simd_u = codec.unpack_ops(HwOperand.BF16)
    if force_simd_gemv or operand is None or not cands:
        cands.append((None, False, codec.min_unpack_ops() if simd_u is None else simd_u, 1))
    w_b, a_b, o_b = float(n) * float(k) * (codec.bpe_payload / 8.0), float(m) * float(k) * (act_bpe / 8.0), float(m) * float(n) * 2.0
    phys_b, bf16_b, flops = w_b + a_b + o_b, float(n) * float(k) * 2.0 + float(m) * float(k) * 2.0 + o_b, 2.0 * float(m) * float(n) * float(k)
    est_tgs = grid_tgs if grid_tgs is not None else max(1, (n + 63) // 64) * max(1, (m + 15) // 16)
    eff_bw_raw, _t_inter_raw, active_dies = derive_active_die_bw(node, est_tgs, shared_cross_die_bytes=a_b if node.die_fabric.coherence_domains > 1 else 0.0)
    eff_bw_mem = eff_bw_raw * codec.load_efficiency
    t_basis = max((float(m) * float(k) * codec.basis_ops_per_elem / (node.alu_f32_tflops * 1e12)) * 1e6, (2.0 * a_b / (eff_bw_raw * 1e9)) * 1e6) if (not basis_hoisted and codec.basis_ops_per_elem > 0.0) else 0.0
    gemv_cap = max(1, min(8, node.primary_cu.max_regs_per_thread_for(4, 2) // 16))
    compute_scale = max(1e-6, float(codec.macs_per_hw_op)) / max(1e-6, float(codec.active_fraction))
    best: LocalKernelCost | None = None
    for cand_op, use_mma, uops, tile_m in cands:
        t_unpack = (float(n) * float(k) * uops / (node.alu_f32_tflops * 1e12)) * 1e6 if uops > 0.0 else 0.0
        if use_mma and cand_op is not None:
            t_mma = (2.0 * float(((m + tile_m - 1) // tile_m) * tile_m) * float(n) * float(k) / (node.mma_tflops(cand_op) * compute_scale * 1e12)) * 1e6
            occ = min(1.0, float(max(1, (n + 31) // 32) * max(1, (m + tile_m - 1) // tile_m)) / max(1.0, float(node.total_cus) * 2.0))
            t_mem = (phys_b / (eff_bw_mem * max(0.35, occ) * 1e9)) * 1e6
        else:
            occ = min(1.0, float(max(1, (n + 3) // 4)) / max(1.0, float(node.total_cus) * 2.0))
            t_mem = ((w_b * float((m + gemv_cap - 1) // gemv_cap) + a_b + o_b) / (eff_bw_mem * max(0.35, occ) * 1e9)) * 1e6
            t_mma = (flops / (node.alu_f32_tflops * compute_scale * 1e12)) * 1e6
        body = max(t_mem, t_unpack, t_mma)
        t_inter = solve_inter_die_overlap(node, t_comp_us=body, cross_die_bytes=a_b if active_dies > 1 else 0.0, grid_tgs=est_tgs, spans_domains=active_dies > 1).t_inter_die_us
        total = node.launch_alpha_us + body + t_basis + t_inter
        bneck = "inter_die" if t_inter > body else ("mem" if t_mem >= t_unpack and t_mem >= t_mma else ("unpack" if t_unpack >= t_mma else "mma"))
        cost = LocalKernelCost(total, flops / (total * 1e6) if total > 0 else 0.0, bf16_b / (total * 1e3) if total > 0 else 0.0, phys_b / (total * 1e3) if total > 0 else 0.0, cand_op, use_mma, bneck, active_dies, t_mem, t_unpack, t_mma, t_basis, t_inter)
        if best is None or cost.time_us < best.time_us: best = cost
    assert best is not None
    return best

def derive_gemv_mma_crossover_m(node: NodeArch, codec: CodecStructure, n: int, k: int, *, max_m: int = 32, basis_hoisted: bool = True) -> int:
    for m in range(1, max_m + 1):
        c_mma = derive_local_linear_cost(node, codec, m, n, k, force_simd_gemv=False, basis_hoisted=basis_hoisted)
        if c_mma.use_mma and c_mma.time_us < derive_local_linear_cost(node, codec, m, n, k, force_simd_gemv=True, basis_hoisted=basis_hoisted).time_us: return m
    return max_m + 1

def derive_tiling_and_occupancy(
    node: NodeArch, *, elem_bytes: int = 2, regs_per_thread_base: int = 40, regs_per_unroll: int = 12,
    warps_per_cta: int = 8, min_ctas_per_cu: int = 1, max_unroll: int = 8, alignment: int = 64, n_output: int | None = None,
) -> TilingFeasibility:
    cu = node.primary_cu
    eff_w = min(warps_per_cta, cu.max_threads_per_tg // cu.warp_size)
    sram_cta, max_regs = cu.sram_per_cta(min_ctas_per_cu), cu.max_regs_per_thread_for(eff_w, min_ctas_per_cu)
    eff_u = max(1, min(max_unroll, max(1, (max_regs - regs_per_thread_base) // regs_per_unroll) if regs_per_unroll > 0 else max_unroll))
    max_k, target_tgs = ((sram_cta // max(1, eff_u * elem_bytes)) // alignment) * alignment, 2 * node.total_cus
    rec_sg = next((sg for sg in (4, 2, 1) if n_output is None or n_output <= 0 or (n_output + sg * 2 - 1) // (sg * 2) >= target_tgs or sg == 1), 4)
    regs_used = min(cu.max_regs_per_thread, regs_per_thread_base + eff_u * regs_per_unroll)
    res = max(1, min(cu.max_resident_tgs_per_cu, cu.reg_file_words // max(1, regs_used * eff_w * cu.warp_size), cu.max_warps_per_cu // max(1, eff_w)))
    return TilingFeasibility(sram_cta, max_regs, max_k, eff_u, res, eff_w, rec_sg, target_tgs)

def derive_split_k(node: NodeArch, *, base_ctas: int, seq_len: int, tile_k: int = 16, max_splits: int = 64, target_waves: int = 3, min_seq_for_split: int = 512) -> int:
    if base_ctas <= 0 or seq_len <= min_seq_for_split or max_splits <= 1 or base_ctas >= target_waves * node.total_cus: return 1
    desired = 1 << ((target_waves * node.total_cus + base_ctas - 1) // base_ctas - 1).bit_length()
    return max(1, min(desired, 1 << (max(1, (seq_len + tile_k - 1) // tile_k).bit_length() - 1), 1 << (max_splits.bit_length() - 1)))

def derive_cut_comm_cost(
    cluster: ClusterGraph, subgroup: Sequence[Any], n_elems: int, wire_codec: CodecStructure, *,
    op_kind: str = "allreduce", slack_us: float = 0.0, pipelined: bool = False,
    shares: Mapping[Any, float] | None = None, basis_hoisted: bool = False, dma_caps: DmaDriverCaps | None = None,
) -> CutCommCost:
    sub, p = tuple(subgroup), len(subgroup)
    if p <= 1 or n_elems <= 0: return CutCommCost(0.0, 0.0, 0.0, 0.0, 0.0, math.inf, 0.0, math.inf, math.inf)
    sg = cluster.induced_subgraph(sub)
    if not sg.is_connected(sub): return CutCommCost(math.inf, math.inf, 0.0, 0.0, math.inf, 0.0, 0.0, 0.0, 0.0)
    vf = 2.0 * (p - 1) / float(p) if op_kind == "allreduce" else ((p - 1) / float(p) if op_kind in ("allgather", "reduce_scatter", "alltoall") else 1.0)
    if shares is not None and sum(ss := [float(shares[u]) for u in sub if u in shares]) > 0.0: vf *= max(1.0, (max(ss) / sum(ss)) * float(p))
    bf16_b = float(n_elems) * 2.0
    wire_b = (wire_codec.header_bytes_fixed + bf16_b * (wire_codec.bpe_payload / 16.0)) * vf
    caps = dma_caps if dma_caps is not None else DmaDriverCaps.from_live_mesh0()
    bn_gbs = sg.topology.bottleneck_rate_gbs(sub)
    n_pages, stride = max(1, int(math.ceil(wire_b / float(max(1, int(caps.page_bytes)))))), max(1, int(caps.bulk_stride_pages))
    lat_us = max(cluster.node_arch(u).launch_alpha_us for u in sub) + max(sg.subgroup_diameter_us(sub), float(caps.hop_alpha_us)) + float(1 + max(1, (n_pages + stride - 1) // stride)) * float(caps.doorbell_alpha_us)
    wire_us = (wire_b / (max(bn_gbs, 1e-6) * 1e9)) * 1e6
    bws = [derive_codec_bw(cluster.node_arch(u), wire_codec, basis_hoisted=basis_hoisted) for u in sub]
    e_min, d_min = min((eb for eb, _ in bws if eb > 0.0), default=0.0), min((db for _, db in bws if db > 0.0), default=0.0)
    enc_us, dec_us = ((bf16_b / (e_min * 1e9)) * 1e6 if e_min > 0.0 else 0.0), ((bf16_b / (d_min * 1e9)) * 1e6 if d_min > 0.0 else 0.0)
    return CutCommCost(lat_us + max(0.0, enc_us - slack_us) + (max(wire_us, dec_us) if pipelined else (wire_us + dec_us)), wire_us, enc_us, dec_us, lat_us, bn_gbs, wire_b, e_min, d_min)

def derive_heterogeneous_shares(
    cluster: ClusterGraph, subgroup: Sequence[Any], codec_per_node: Mapping[Any, CodecStructure] | CodecStructure, *,
    m: int, n_total: int, k: int, total_resident_bytes: float = 0.0, vram_headroom_frac: float = 0.85,
) -> dict[Any, float]:
    sub = tuple(subgroup)
    if len(sub) <= 1: return {sub[0]: 1.0} if sub else {}
    probe_n = max(64, n_total // len(sub))
    speeds = {u: 1.0 / max(derive_local_linear_cost(cluster.node_arch(u), codec_per_node[u] if isinstance(codec_per_node, Mapping) else codec_per_node, m, probe_n, k).time_us, 1e-6) for u in sub}
    caps = {u: (min(1.0, max(0.0, (cluster.node_arch(u).total_dram_bytes * vram_headroom_frac) / total_resident_bytes)) if total_resident_bytes > 0.0 else 1.0) for u in sub}
    fixed: dict[Any, float] = {}
    free, rem = list(sub), 1.0
    while free:
        if (tot_s := sum(speeds[u] for u in free)) <= 0.0: fixed.update({u: rem / len(free) for u in free}); break
        if not (over := [u for u in free if rem * (speeds[u] / tot_s) > caps[u] + 1e-12]): fixed.update({u: rem * (speeds[u] / tot_s) for u in free}); break
        for u in over: fixed[u] = caps[u]; rem = max(0.0, rem - caps[u]); free.remove(u)
    tot = sum(fixed.values())
    return {u: fixed[u] / tot for u in sub} if tot > 0.0 else {u: 1.0 / len(sub) for u in sub}

def calibrate_node_arch_from_points(arch: NodeArch, points: Any, *, bytes_per_unit: float, min_eff: float = 0.25, max_eff: float = 1.0) -> NodeArch:
    raw_it = ((u, mv[0]) for u, mv in points.at.items()) if (hasattr(points, "at") and isinstance(points.at, dict)) else (points or ())
    pairs = sorted((float(u), float(t)) for u, t in raw_it if float(u) > 0.0 and float(t) > 0.0)
    if not pairs or bytes_per_unit <= 0.0: return arch
    obs = (((pairs[-1][0] - pairs[0][0]) * float(bytes_per_unit)) / ((pairs[-1][1] - pairs[0][1]) * 1e9)) if (len(pairs) >= 2 and pairs[-1][0] > pairs[0][0] and pairs[-1][1] > pairs[0][1]) else ((pairs[-1][0] * float(bytes_per_unit)) / (pairs[-1][1] * 1e9))
    return replace(arch, mem_bw_efficiency=round(max(float(min_eff), min(float(max_eff), obs / max(arch.total_dram_bw_gbs, 1e-6))), 4))

def rebalance_cluster_from_observations(
    cluster: ClusterGraph, measured_points: Mapping[Any, Any], codec_per_node: Mapping[Any, CodecStructure] | CodecStructure, *,
    bytes_per_unit: float, m: int, n_total: int, k: int, subgroup: Sequence[Any] | None = None,
    grain: int = 64, total_resident_bytes: float = 0.0, vram_headroom_frac: float = 0.85,
) -> tuple[ClusterGraph, dict[Any, float], list[int]]:
    sub = tuple(cluster.node_ids if subgroup is None else subgroup)
    cal = ClusterGraph(tuple((nid, calibrate_node_arch_from_points(arch, measured_points[nid], bytes_per_unit=bytes_per_unit) if nid in measured_points else arch) for nid, arch in cluster.nodes), cluster.topology)
    shares = derive_heterogeneous_shares(cal, sub, codec_per_node, m=m, n_total=n_total, k=k, total_resident_bytes=total_resident_bytes, vram_headroom_frac=vram_headroom_frac)
    g, tot_g = max(1, int(grain)), int(n_total) // max(1, int(grain))
    caps_g = [max(0, int(math.floor(min(1.0, (cal.node_arch(u).total_dram_bytes * vram_headroom_frac) / total_resident_bytes) * tot_g))) if total_resident_bytes > 0.0 else tot_g for u in sub]
    raw_g = [shares[u] * tot_g for u in sub]
    alloc_g = [min(caps_g[i], int(math.floor(raw_g[i]))) for i in range(len(sub))]
    rem = tot_g - sum(alloc_g)
    for i in sorted(range(len(sub)), key=lambda idx: raw_g[idx] - alloc_g[idx], reverse=True):
        if rem > 0 and alloc_g[i] < caps_g[i]: alloc_g[i] += 1; rem -= 1
    while rem > 0 and any(alloc_g[i] < caps_g[i] for i in range(len(sub))):
        for i in range(len(sub)):
            if rem > 0 and alloc_g[i] < caps_g[i]: alloc_g[i] += 1; rem -= 1
    return cal, shares, [c * g for c in alloc_g]

# Interconnect Capability Solver Tables & Crossing Transport Verifier
TRANSPORT_DB_GATHER, TRANSPORT_DIRECT_RING = 1, 2
TILE_PLAN_16X16_KS2, TILE_PLAN_32X32_KS4, TILE_PLAN_64X64_DB = 1, 2, 3

@dataclass(frozen=True)
class LinkTransportProfile:
    link_gen: str; transport: str; bandwidth_bps: int; effective_bw_gbs: float; hop_alpha_us: float; post_alpha_us: float; lane_wr_depth: int; db_gather_alpha_us: float
    rate_gbs = property(lambda self: self.effective_bw_gbs)
    doorbell_alpha_us = property(lambda self: self.post_alpha_us)
    eff_hop_alpha_us = property(lambda self: self.hop_alpha_us)

@dataclass(frozen=True)
class TransportProfile:
    name: str; kind: str; rate_gbs: float; latency_us: float; doorbell_alpha_us: float = 0.015; lane_wr_depth: int = 254; max_qp: int = 9; max_wr_bytes: int = 33554432
    zero_copy: bool = True; gpu_ring: bool = True; cpu_dram_amplification: float = 1.0; bandwidth_bps: int = 0; hop_alpha_us: float = 0.0; db_gather_alpha_us: float = 8.0; fdx_rate_gbs: float = 0.0
    eff_hop_alpha_us = property(lambda self: float(self.hop_alpha_us) if self.hop_alpha_us > 0.0 else float(self.latency_us))
    effective_bw_gbs = property(lambda self: float(self.rate_gbs))
    post_alpha_us = property(lambda self: float(self.doorbell_alpha_us))
    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> TransportProfile: return _dc_from_dict(cls, data, extra={"name": str(name)})

FLEET_TRANSPORT_PROFILES: dict[str, TransportProfile] = {p.name: p for p in (
    TransportProfile("tb5_direct_nhi", "point_to_point_el0_nhi", 9.48, 2.35, 0.015, 254, 9, 33554432, True, True, 1.0, 80_000_000_000, 2.35, 2.0),
    TransportProfile("tb5_ibv", "point_to_point_rdma", 9.48, 4.40, 0.190, 256, 11, 33554432, True, True, 1.0, 80_000_000_000, 4.40, 8.0),
    TransportProfile("tb4_direct_nhi", "point_to_point_el0_nhi", 4.74, 2.60, 0.015, 254, 9, 33554432, True, True, 1.0, 40_000_000_000, 2.60, 2.0, 8.94),
    TransportProfile("tb4_ibv", "point_to_point_rdma", 4.74, 4.92, 0.190, 256, 11, 33554432, True, True, 1.0, 40_000_000_000, 4.92, 8.0),
    TransportProfile("cx_ib_100g", "infiniband_rdma", 11.8, 1.50, 0.050, 512, 256, 134217728, True, True, 1.0, 100_000_000_000, 1.50, 2.5),
    TransportProfile("cx_ib_200g", "infiniband_rdma", 23.6, 1.20, 0.040, 512, 256, 134217728, True, True, 1.0, 200_000_000_000, 1.20, 2.0),
    TransportProfile("cx_ib_400g", "infiniband_rdma", 47.2, 1.10, 0.035, 512, 256, 134217728, True, True, 1.0, 400_000_000_000, 1.10, 1.8),
    TransportProfile("roce_25g", "roce_rdma", 2.95, 3.50, 0.080, 512, 128, 134217728, True, True, 1.0, 25_000_000_000, 3.50, 5.0),
    TransportProfile("roce_100g", "roce_rdma", 11.6, 2.40, 0.060, 512, 256, 134217728, True, True, 1.0, 100_000_000_000, 2.40, 3.5),
    TransportProfile("pcie5_p2p", "pcie_p2p", 50.0, 1.0, 0.010, 512, 256, 134217728, True, True, 1.0, 512_000_000_000, 1.0, 1.5),
    TransportProfile("nvlink", "nvlink", 450.0, 0.6, 0.005, 512, 256, 134217728, True, True, 1.0, 3_600_000_000_000, 0.6, 1.0),
    TransportProfile("tb_ip_mtu9000", "point_to_point_ip", 4.514, 44.3, 12.0, 256, 0, 1048576, False, False, 2.0, 40_000_000_000, 44.3, 48.0),
    TransportProfile("eth_1g_switch", "port_capacitated_switch", 0.118, 294.0, 40.0, 128, 0, 1048576, False, False, 2.0, 1_000_000_000, 294.0, 120.0),
    TransportProfile("wifi_en1", "shared_wireless_medium", 0.009, 5619.0, 250.0, 64, 0, 65536, False, False, 2.0, 100_000_000, 5619.0, 1000.0),
)}
_CALIBRATED_LINK_PROFILES: dict[tuple[str, str], LinkTransportProfile] = {
    ("tb4", "ibv"): LinkTransportProfile("tb4", "ibv", 40_000_000_000, 4.74, 4.92, 0.190, 256, 8.0),
    ("tb4", "direct-nhi"): LinkTransportProfile("tb4", "direct-nhi", 40_000_000_000, 4.74, 2.60, 0.015, 254, 2.0),
    ("tb5", "ibv"): LinkTransportProfile("tb5", "ibv", 80_000_000_000, 9.48, 4.40, 0.190, 256, 8.0),
    ("tb5", "direct-nhi"): LinkTransportProfile("tb5", "direct-nhi", 80_000_000_000, 9.48, 2.35, 0.015, 254, 2.0),
}
_DIRECT_PROFILE_ALIASES: dict[str, str] = {
    "nvlink": "nvlink", "nvswitch": "nvlink", "nv_link": "nvlink", "pcie": "pcie5_p2p", "pcie5": "pcie5_p2p",
    "pcie_p2p": "pcie5_p2p", "pcie5_p2p": "pcie5_p2p", "p2p": "pcie5_p2p", "wifi": "wifi_en1", "wlan": "wifi_en1", "en1": "wifi_en1",
}

def resolve_transport_profile(bandwidth_bps: int | float, transport: str = "ibv", *, name: str | None = None) -> TransportProfile:
    for cand in (name, transport):
        if cand:
            raw, key = str(cand).strip(), str(cand).strip().lower().replace("-", "_")
            if raw in FLEET_TRANSPORT_PROFILES: return FLEET_TRANSPORT_PROFILES[raw]
            if key in FLEET_TRANSPORT_PROFILES: return FLEET_TRANSPORT_PROFILES[key]
    tr_key = str(transport or "ibv").strip().lower().replace("-", "_")
    if tr_key in _DIRECT_PROFILE_ALIASES: return FLEET_TRANSPORT_PROFILES[_DIRECT_PROFILE_ALIASES[tr_key]]
    bw, bw_i = float(bandwidth_bps), max(0, int(round(float(bandwidth_bps))))
    nom_gbs, g_lbl = max(0.05, (bw / 8e9) * 0.948), max(1, int(round(bw / 1e9)))
    if tr_key in ("roce", "rocev2", "roce_v2"):
        return FLEET_TRANSPORT_PROFILES["roce_100g"] if bw >= 75e9 else (FLEET_TRANSPORT_PROFILES["roce_25g"] if bw >= 20e9 else TransportProfile(f"roce_{g_lbl}g", "roce_rdma", nom_gbs, 4.0, 0.090, 512, 128, 134217728, True, True, 1.0, bw_i, 4.0, 6.0))
    if tr_key in ("ib", "infiniband", "connectx", "cx", "mlx", "mlx5", "rdma"):
        for thr, k in ((300e9, "cx_ib_400g"), (150e9, "cx_ib_200g"), (90e9, "cx_ib_100g")):
            if bw >= thr: return FLEET_TRANSPORT_PROFILES[k]
        if tr_key == "rdma" and bw >= 20e9: return FLEET_TRANSPORT_PROFILES["tb5_ibv" if bw >= 60e9 else "tb4_ibv"]
        return TransportProfile(f"cx_ib_{g_lbl}g", "infiniband_rdma", nom_gbs, 1.80, 0.060, 512, 256, 134217728, True, True, 1.0, bw_i, 1.80, 3.0)
    if tr_key in ("direct_nhi", "nhi", "el0_nhi"):
        return FLEET_TRANSPORT_PROFILES["tb5_direct_nhi"] if bw >= 60e9 else (FLEET_TRANSPORT_PROFILES["tb4_direct_nhi"] if bw >= 20e9 else TransportProfile(f"direct_nhi_{g_lbl}g", "point_to_point_el0_nhi", nom_gbs, 3.0, 0.015, 254, 9, 33554432, True, True, 1.0, bw_i, 3.0, 2.5))
    if tr_key in ("tb_ip", "tb4_ip", "tb5_ip", "tb4_ip_mtu9000", "ip"):
        if bw <= 0.0 or (20e9 <= bw < 60e9): return FLEET_TRANSPORT_PROFILES["tb_ip_mtu9000"]
        if bw >= 60e9: return TransportProfile("tb5_ip_mtu9000", "point_to_point_ip", nom_gbs, 44.3, 12.0, 256, 0, 1048576, False, False, 2.0, bw_i, 44.3, 48.0)
    if tr_key in ("eth", "ethernet", "switch", "tcp"):
        if 0.0 < bw <= 1.5e9: return FLEET_TRANSPORT_PROFILES["eth_1g_switch"]
        lat, db_a, dbg_a = (25.0, 12.0, 48.0) if bw >= 10e9 else (294.0, 40.0, 120.0)
        return TransportProfile(f"eth_{g_lbl}g", "port_capacitated_switch", nom_gbs, lat, db_a, 128, 0, 1048576, False, False, 2.0, bw_i, lat, dbg_a)
    for thr, k in ((300e9, "cx_ib_400g"), (150e9, "cx_ib_200g"), (90e9, "cx_ib_100g"), (60e9, "tb5_ibv"), (20e9, "tb4_ibv")):
        if bw >= thr: return FLEET_TRANSPORT_PROFILES[k]
    return TransportProfile(f"{tr_key or 'eth'}_{g_lbl}g", "point_to_point_ip", nom_gbs, 12.0, 0.250, 256, 0, 1048576, False, False, 2.0, bw_i, 12.0, 12.0)

def resolve_link_transport_profile(bandwidth_bps: int | float, transport: str = "ibv") -> LinkTransportProfile:
    tr_tag, bw = ("direct-nhi" if str(transport or "ibv").strip().lower().replace("_", "-") in ("direct-nhi", "nhi", "el0-nhi", "tb4-direct-nhi", "tb5-direct-nhi") else "ibv"), float(bandwidth_bps)
    if bw >= 60e9: return _CALIBRATED_LINK_PROFILES[("tb5", tr_tag)]
    if bw >= 20e9: return _CALIBRATED_LINK_PROFILES[("tb4", tr_tag)]
    tp = resolve_transport_profile(bw, transport)
    return LinkTransportProfile("eth", tr_tag, max(0, int(round(bw))), tp.rate_gbs, tp.eff_hop_alpha_us, tp.doorbell_alpha_us, tp.lane_wr_depth, tp.db_gather_alpha_us)

@dataclass(frozen=True)
class DmaDriverCaps:
    page_bytes: int = 4096; bulk_stride_pages: int = 8; direct_ring_slots: int = 1024; gpu_ring_slots: int = 1024
    gen_slots: int = 4; desc_flush_entries: int = 240; max_wrs_per_desc: int = 24; lane_wr_depth: int = 254
    max_row_strips: int = 16; hop_alpha_us: float = 2.90; doorbell_alpha_us: float = 0.015; db_gather_alpha_us: float = 2.0
    to_dict = _dc_to_dict
    @classmethod
    def from_transport_profiles(cls, profiles: Sequence[TransportProfile | LinkTransportProfile], *, structural: DmaDriverCaps | None = None) -> DmaDriverCaps:
        base, profs = structural if structural is not None else cls(), tuple(profiles)
        if not profs: return replace(base)
        return replace(base, lane_wr_depth=min(max(1, int(p.lane_wr_depth)) for p in profs), hop_alpha_us=max(max(0.05, float(p.eff_hop_alpha_us)) for p in profs), doorbell_alpha_us=max(max(0.001, float(p.doorbell_alpha_us)) for p in profs), db_gather_alpha_us=max(max(0.5, float(p.db_gather_alpha_us)) for p in profs))
    @classmethod
    def from_link_profiles(cls, profiles: Sequence[LinkTransportProfile | TransportProfile], *, structural: DmaDriverCaps | None = None) -> DmaDriverCaps: return cls.from_transport_profiles(profiles, structural=structural)
    @classmethod
    def from_mesh_stat(cls, stat: Mapping[str, Any]) -> DmaDriverCaps:
        dc = stat.get("dma_caps")
        structural = cls.from_dict(dc) if (isinstance(dc, Mapping) and dc) else cls()
        raw_links = stat.get("map", {}).get("links") if isinstance(stat.get("map"), Mapping) else None
        if isinstance(raw_links, Sequence) and any(isinstance(e, Sequence) and not isinstance(e, (str, bytes)) and len(e) >= 4 and e[3] is not None for e in raw_links):
            if (profs := [resolve_transport_profile(float(e[2]) if (e[2] is not None and float(e[2]) > 0.0) else 40e9, str(e[3]) if (len(e) >= 4 and e[3] is not None) else "ibv") for e in raw_links if isinstance(e, Sequence) and not isinstance(e, (str, bytes)) and len(e) >= 3]):
                return cls.from_transport_profiles(profs, structural=structural)
        if isinstance(peers := stat.get("peers"), Sequence):
            pdicts = [p for p in peers if isinstance(p, Mapping)]
            active = [p for p in pdicts if p.get("phase") in (None, "PAIRED")] or pdicts
            if (pprofs := [resolve_transport_profile(float(p["bandwidth"]) if (p.get("bandwidth") is not None and float(p["bandwidth"]) > 0.0) else 40e9, str(p.get("transport") or "ibv")) for p in active if p.get("transport") is not None or p.get("bandwidth") is not None]):
                return cls.from_transport_profiles(pprofs, structural=structural)
        return structural
    @classmethod
    def from_transport_profile(cls, prof: TransportProfile | LinkTransportProfile) -> DmaDriverCaps: return cls.from_transport_profiles((prof,))
    @classmethod
    def from_live_mesh0(cls, *, force_refresh: bool = False) -> DmaDriverCaps:
        global _LIVE_DMA_CAPS_CACHE
        now_t = time.monotonic()
        if not force_refresh and _LIVE_DMA_CAPS_CACHE is not None and (now_t - _LIVE_DMA_CAPS_CACHE[0]) < 2.0: return _LIVE_DMA_CAPS_CACHE[1]
        caps = cls()
        try:
            from .bridge import probe_live_mesh0_stat
            data = probe_live_mesh0_stat()
        except ImportError:
            data = None
        if isinstance(data, Mapping) and data.get("up"): caps = cls.from_mesh_stat(data)
        _LIVE_DMA_CAPS_CACHE = (now_t, caps)
        return caps
    @classmethod
    def default_mesh0(cls) -> DmaDriverCaps: return cls.from_live_mesh0()
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DmaDriverCaps: return _dc_from_dict(cls, data)

_LIVE_DMA_CAPS_CACHE: tuple[float, DmaDriverCaps] | None = None

@dataclass(frozen=True)
class TilePlan:
    tile_plan_id: int; tile_m: int; tile_n: int; split_k: int; n_sg: int; sram_bytes: int; est_us: float

@dataclass(frozen=True)
class CrossingLinkSummary:
    src_rank: Any; peer_ranks: tuple[Any, ...]; n_peers: int; min_hop: int; max_hop: int
    n_relayed_peers: int; n_direct_ports: int; min_hop_bw_gbs: float; mp_bw_gbs: float; extra_mp_hops: int; db_gather_bw_gbs: float

@dataclass(frozen=True)
class CrossingSpec:
    crossing_id: int; pages_per_frame: int; grid_x: int; compute_us: float; link_summary: CrossingLinkSummary; allow_direct_ring: bool = True; allow_strips: bool = True

@dataclass(frozen=True)
class CrossingTransportPlan:
    crossing_id: int; transport_mode: int; strip_count: int; multipath: int; est_us: float; ring_slots_used: int; certificate_ok: bool

def _resolve_cluster_node(cluster: ClusterGraph, rank_or_node: Any) -> Any:
    if rank_or_node in cluster.topology.nodes: return rank_or_node
    if isinstance(rank_or_node, int) and 0 <= rank_or_node < len(cluster.node_ids): return cluster.node_ids[rank_or_node]
    raise KeyError(f"Node/rank {rank_or_node!r} not found in ClusterGraph {cluster.node_ids}")

def _shortest_path_bottleneck_bw(topo: TopologyGraph, src: Any, dst: Any, target_hop: int) -> float:
    if src == dst or target_hop <= 0: return math.inf
    if target_hop == 1: return float(lk.rate_gbs) if (lk := topo.adj.get(src, {}).get(dst)) is not None else 0.0
    dist, best_bw, layer = topo.hop_distances(), {src: math.inf}, {src}
    for d in range(target_hop):
        nxt: set[Any] = set()
        for u in layer:
            for v, lk in topo.adj.get(u, {}).items():
                if dist.get((src, v)) == d + 1: best_bw[v] = max(best_bw.get(v, 0.0), min(best_bw[u], float(lk.rate_gbs))); nxt.add(v)
        layer = nxt
    return best_bw.get(dst, 0.0)

def _min_alt_hop_without_direct(topo: TopologyGraph, src: Any, dst: Any) -> int | None:
    seen, q = {src: 0}, deque([src])
    while q:
        u = q.popleft()
        for v in topo.adj.get(u, {}):
            if u == src and v == dst: continue
            if v == dst: return seen[u] + 1
            if v not in seen: seen[v] = seen[u] + 1; q.append(v)
    return None

def extract_link_summary_from_cluster(cluster: ClusterGraph, src_rank: int | Any, peer_ranks: Sequence[int | Any]) -> CrossingLinkSummary:
    topo, src = cluster.topology, _resolve_cluster_node(cluster, src_rank)
    peers = tuple(dict.fromkeys(_resolve_cluster_node(cluster, p) for p in peer_ranks if _resolve_cluster_node(cluster, p) != src))
    if not peers: return CrossingLinkSummary(src, (), 0, 0, 0, 0, 1, math.inf, math.inf, 0, math.inf)
    dist, hops, mh_bws, mp_bws, ex_hops, dcables, relayed = topo.hop_distances(), [], [], [], [], [], 0
    for p in peers:
        if (h := dist.get((src, p))) is None: raise ValueError(f"Peer {p!r} unreachable from {src!r}")
        hops.append(h)
        lk, mf = topo.adj.get(src, {}).get(p), float(topo.max_flow([src], [p]))
        if lk is not None and h == 1:
            cables = max(1, int(lk.cables)); dcables.append(cables)
            mh_bws.append(float(lk.rate_gbs) / float(cables) if cables >= 2 else float(lk.rate_gbs))
            if mf > float(lk.rate_gbs) + 1e-6:
                alt = _min_alt_hop_without_direct(topo, src, p); mp_bws.append(mf); ex_hops.append(max(1, alt - 1) if alt is not None else 1)
            else:
                mp_bws.append(float(lk.rate_gbs)); ex_hops.append(0)
        else:
            relayed += 1; sp_bw = _shortest_path_bottleneck_bw(topo, src, p, h)
            mh_bws.append(max(sp_bw, 1e-6)); mp_bws.append(max(mf, sp_bw, 1e-6)); ex_hops.append(0 if mf <= sp_bw + 1e-6 else 1)
    egress = max(1e-6, float(topo.egress_capacity(src)))
    n_ports = sum(dcables) if (dcables and relayed == 0) else max(1, sum(int(lk.cables) for lk in topo.adj.get(src, {}).values()))
    return CrossingLinkSummary(src, peers, len(peers), min(hops), max(hops), relayed, max(1, n_ports), round(min(min(mh_bws), egress), 4), round(min(min(mp_bws), egress), 4), max(ex_hops, default=0), round(max(1e-6, min(egress, float(topo.bottleneck_rate_gbs((src, *peers))))), 4))

def solve_multipath_flow(caps: DmaDriverCaps, strip_pages: int, min_hop: int, min_hop_bw_gbs: float, mp_bw_gbs: float, extra_mp_hops: int) -> tuple[int, float]:
    b_s, h_min, dh = float(max(1, int(strip_pages))) * float(caps.page_bytes), max(0, int(min_hop)), max(0, int(extra_mp_hops))
    bw_mh, bw_mp = max(1e-6, float(min_hop_bw_gbs)), max(1e-6, float(mp_bw_gbs))
    t_mh, t_mp = float(h_min) * float(caps.hop_alpha_us) + b_s / (bw_mh * 1e3), float(h_min + dh) * float(caps.hop_alpha_us) + b_s / (bw_mp * 1e3)
    return (1, round(t_mp, 4)) if (bw_mp > bw_mh + 1e-9 and t_mp < t_mh - 1e-9) else (0, round(t_mh, 4))

def _coerce_crossing_spec(item: CrossingSpec | Mapping[str, Any], default_idx: int) -> CrossingSpec:
    if isinstance(item, CrossingSpec): return item
    if (ls := item.get("link_summary")) is None:
        if "cluster" in item: ls = extract_link_summary_from_cluster(item["cluster"], item.get("src_rank", 0), item.get("peer_ranks", ()))
        else:
            n_p, max_h, mh_bw = max(1, int(item.get("n_peers", 1))), max(1, int(item.get("max_hop", 1))), float(item.get("min_hop_bw_gbs", 10.0))
            mp_bw = float(item.get("mp_bw_gbs", mh_bw))
            ls = CrossingLinkSummary(item.get("src_rank", 0), tuple(item.get("peer_ranks", tuple(range(1, n_p + 1)))), n_p, max(1, int(item.get("min_hop", 1))), max_h, int(item.get("n_relayed_peers", 0 if max_h <= 1 else 1)), max(1, int(item.get("n_direct_ports", 1))), mh_bw, mp_bw, int(item.get("extra_mp_hops", 0)), float(item.get("db_gather_bw_gbs", mp_bw)))
    return CrossingSpec(int(item.get("crossing_id", default_idx)), max(1, int(item["pages_per_frame"])), max(1, int(item.get("grid_x", 1))), max(0.0, float(item.get("compute_us", 0.0))), ls, bool(item.get("allow_direct_ring", True)), bool(item.get("allow_strips", True)))

def verify_crossing_plan(
    plans: CrossingTransportPlan | Sequence[CrossingTransportPlan],
    crossings_spec: CrossingSpec | Mapping[str, Any] | Sequence[CrossingSpec | Mapping[str, Any]],
    caps: DmaDriverCaps | None = None,
) -> tuple[bool, tuple[str, ...]]:
    eff = caps if caps is not None else DmaDriverCaps.from_live_mesh0()
    plist = (plans,) if isinstance(plans, CrossingTransportPlan) else tuple(plans)
    sraw = (crossings_spec,) if isinstance(crossings_spec, (CrossingSpec, Mapping)) else tuple(crossings_spec)
    if len(plist) != len(sraw): return (False, (f"plan count {len(plist)} != spec count {len(sraw)}",))
    specs, viols, tot_strips, bulk = tuple(_coerce_crossing_spec(s, i) for i, s in enumerate(sraw)), [], 0, max(1, int(eff.bulk_stride_pages))
    for pl, sp in zip(plist, specs):
        if pl.transport_mode == TRANSPORT_DB_GATHER:
            if pl.strip_count != 1 or pl.ring_slots_used != 0: viols.append(f"crossing[{sp.crossing_id}]: DB_GATHER requires strip_count=1 and ring_slots_used=0")
        elif pl.transport_mode == TRANSPORT_DIRECT_RING:
            s_c, ppf, gx, link = int(pl.strip_count), int(sp.pages_per_frame), int(sp.grid_x), sp.link_summary
            if not sp.allow_direct_ring: viols.append(f"crossing[{sp.crossing_id}]: direct_ring disallowed")
            if s_c < 1 or s_c > int(eff.max_row_strips): viols.append(f"crossing[{sp.crossing_id}]: strip_count={s_c} outside [1, {eff.max_row_strips}]")
            if s_c > 1 and (not sp.allow_strips or gx % s_c != 0 or ppf % s_c != 0 or (ppf // s_c) % bulk != 0): viols.append(f"crossing[{sp.crossing_id}]: strip divisibility/allow check failed for S={s_c}")
            strip_wrs = max(1, int(link.n_peers)) * ((max(1, ppf // max(1, s_c)) + bulk - 1) // bulk)
            if link.max_hop > 1:
                win = int(eff.lane_wr_depth) // max(1, int(eff.gen_slots) * max(1, int(link.n_relayed_peers)))
                if max(strip_wrs, max(1, int(link.n_peers)) * ((ppf + bulk - 1) // bulk)) > win: viols.append(f"crossing[{sp.crossing_id}]: relay WR credit exceeded (> {win})")
            elif (strip_wrs + max(1, int(link.n_direct_ports)) - 1) // max(1, int(link.n_direct_ports)) > int(eff.lane_wr_depth):
                viols.append(f"crossing[{sp.crossing_id}]: direct-port WR depth exceeded (> {eff.lane_wr_depth})")
            tot_strips += s_c
        else:
            viols.append(f"crossing[{sp.crossing_id}]: unknown transport_mode={pl.transport_mode}")
    eff_slots = min(int(eff.direct_ring_slots), int(eff.gpu_ring_slots)) if int(eff.gpu_ring_slots) > 0 else int(eff.direct_ring_slots)
    if int(eff.gen_slots) * tot_strips >= eff_slots: viols.append(f"ring_slot_conservation violated: {int(eff.gen_slots) * tot_strips} >= {eff_slots}")
    return (not viols, tuple(viols))

__all__ = [
    "AirCapability", "AirToolchain", "ClusterGraph", "CodecStructure", "ComputeUnitArch", "CrossingLinkSummary",
    "CrossingSpec", "CrossingTransportPlan", "CutCommCost", "DEFAULT_CAPABILITIES_PATH", "DieArch", "DmaDriverCaps",
    "EngineHandoffSpec", "EngineSpec", "FLEET_TRANSPORT_PROFILES", "HwOperand", "LinkTransportProfile",
    "LocalKernelCost", "M4_PRO_NODE", "M5_MAX_NODE", "M5_ULTRA_NODE", "M6_NODE", "MmaUnitSpec", "NODE_REGISTRY",
    "NodeArch", "RTX_5090_NODE", "TILE_PLAN_16X16_KS2", "TILE_PLAN_32X32_KS4", "TILE_PLAN_64X64_DB",
    "TRANSPORT_DB_GATHER", "TRANSPORT_DIRECT_RING", "TilePlan", "TilingFeasibility", "TransportProfile",
    "air_capability_for_node", "air_toolchain_hash", "calibrate_node_arch_from_points", "derive_active_die_bw",
    "derive_codec_bw", "derive_cut_comm_cost", "derive_gemv_mma_crossover_m", "derive_heterogeneous_shares",
    "derive_local_linear_cost", "derive_split_k", "derive_tiling_and_occupancy", "detect_host_ane_cores",
    "detect_host_gpu_cores", "detect_host_identity", "detect_host_sme_units", "extract_link_summary_from_cluster",
    "find_air_toolchain", "get_node_arch", "isa_engine_id", "load_capabilities_db", "load_node_registry_json",
    "query_host_wired_headroom_bytes", "rebalance_cluster_from_observations", "register_node_arch",
    "resolve_air_capability", "resolve_link_transport_profile", "resolve_node_arch_from_model",
    "resolve_transport_profile", "solve_multipath_flow", "verify_crossing_plan",
]
